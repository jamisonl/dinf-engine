//! Safe, bounded safetensors reader for Whisper checkpoints (F16, BF16, and F32).
//!
//! Reads headers up front and streams individual tensors on demand, mirroring
//! `diffusion::weights` without executing pickle or remote code.

use std::collections::BTreeMap;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail, ensure};
use candle_core::{DType, Device, Shape, Tensor};
use candle_nn::{Init, VarBuilder, var_builder::SimpleBackend};
use serde::Deserialize;

const MAX_METADATA_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Deserialize)]
struct TensorMetadata {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

struct WeightEntry {
    file: Arc<Mutex<File>>,
    dtype: DType,
    shape: Vec<usize>,
    offset: u64,
    bytes: usize,
}

struct WhisperWeights {
    tensors: HashMap<String, WeightEntry>,
}

/// Read a bounded JSON file from disk.
pub(crate) fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    ensure!(
        file.metadata()?.len() <= MAX_METADATA_BYTES,
        "oversized Whisper metadata file {}",
        path.display()
    );
    let mut bytes = Vec::new();
    file.take(MAX_METADATA_BYTES + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= MAX_METADATA_BYTES,
        "oversized Whisper metadata file {}",
        path.display()
    );
    serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))
}

/// Load `model.safetensors` from `model_dir` into a `VarBuilder` targeting `compute_dtype`.
pub(crate) fn load_safetensors(
    model_dir: &Path,
    compute_dtype: DType,
    device: &Device,
) -> Result<VarBuilder<'static>> {
    ensure!(
        matches!(compute_dtype, DType::F16 | DType::BF16 | DType::F32),
        "unsupported Whisper compute dtype {compute_dtype:?}"
    );
    let path = model_dir.join("model.safetensors");
    let mut file = File::open(&path).with_context(|| format!("open {}", path.display()))?;
    let file_len = file.metadata()?.len();
    ensure!(file_len >= 8, "truncated Whisper safetensors file");

    let mut length = [0_u8; 8];
    file.read_exact(&mut length)?;
    let header_len = u64::from_le_bytes(length);
    ensure!(
        header_len > 0
            && header_len <= MAX_METADATA_BYTES
            && header_len <= file_len.saturating_sub(8),
        "invalid Whisper safetensors header length"
    );

    let mut header = vec![0_u8; header_len as usize];
    file.read_exact(&mut header)?;
    let raw: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(&header).context("parse Whisper safetensors header")?;

    let file = Arc::new(Mutex::new(file));
    let data_start = 8 + header_len;
    let mut tensors = HashMap::new();
    let mut ranges = Vec::new();

    for (key, value) in raw {
        if key == "__metadata__" {
            continue;
        }
        let meta: TensorMetadata = serde_json::from_value(value)
            .with_context(|| format!("parse safetensors entry {key}"))?;
        let tensor_dtype = match meta.dtype.as_str() {
            "F16" => DType::F16,
            "BF16" => DType::BF16,
            "F32" => DType::F32,
            other => bail!("unsupported Whisper tensor dtype {other} for {key}"),
        };
        let elements = meta
            .shape
            .iter()
            .try_fold(1_usize, |acc, &dim| acc.checked_mul(dim))
            .context("Whisper tensor element count overflow")?;
        let bytes = elements
            .checked_mul(tensor_dtype.size_in_bytes())
            .context("Whisper tensor byte size overflow")?;
        let [start, end] = meta.data_offsets;
        ensure!(
            end >= start && end - start == bytes as u64 && end <= file_len - data_start,
            "invalid safetensors byte range for {key}"
        );
        ranges.push((start, end));
        let previous = tensors.insert(
            key.clone(),
            WeightEntry {
                file: file.clone(),
                dtype: tensor_dtype,
                shape: meta.shape,
                offset: data_start + start,
                bytes,
            },
        );
        ensure!(previous.is_none(), "duplicate Whisper tensor {key}");
    }

    ensure!(
        !tensors.is_empty(),
        "Whisper safetensors contains no tensors"
    );
    ranges.sort_unstable();
    let mut cursor = 0_u64;
    for (start, end) in ranges {
        ensure!(
            start == cursor,
            "non-contiguous or overlapping Whisper safetensors payload"
        );
        cursor = end;
    }
    ensure!(
        cursor == file_len - data_start,
        "unindexed trailing bytes in Whisper safetensors payload"
    );

    Ok(VarBuilder::from_backend(
        Box::new(WhisperWeights { tensors }),
        compute_dtype,
        device.clone(),
    ))
}

impl SimpleBackend for WhisperWeights {
    fn get(
        &self,
        shape: Shape,
        name: &str,
        _: Init,
        dtype: DType,
        device: &Device,
    ) -> candle_core::Result<Tensor> {
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| candle_core::Error::CannotFindTensor { path: name.into() })?;
        if shape.dims() != entry.shape {
            candle_core::bail!(
                "unexpected shape for Whisper tensor {name}: expected {:?}, found {:?}",
                shape.dims(),
                entry.shape
            );
        }
        self.get_unchecked(name, dtype, device)
    }

    fn get_unchecked(
        &self,
        name: &str,
        dtype: DType,
        device: &Device,
    ) -> candle_core::Result<Tensor> {
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| candle_core::Error::CannotFindTensor { path: name.into() })?;
        let mut bytes = vec![0_u8; entry.bytes];
        {
            let mut file = entry
                .file
                .lock()
                .map_err(|_| candle_core::Error::Msg("Whisper tensor file lock poisoned".into()))?;
            file.seek(SeekFrom::Start(entry.offset))?;
            file.read_exact(&mut bytes)?;
        }
        let tensor = Tensor::from_raw_buffer(&bytes, entry.dtype, &entry.shape, device)?;
        if tensor.dtype() == dtype {
            Ok(tensor)
        } else {
            tensor.to_dtype(dtype)
        }
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }
}
