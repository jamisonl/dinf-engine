//! Fused CUDA cast-and-append of one key/value pair into a preallocated F16
//! cache.
//!
//! The portable path casts K and V to F16 and copies each into its cache
//! allocation. Using Candle's `InplaceOp2` per destination acquires an
//! exclusive mutable storage lock and passes a `CudaViewMut` so `cudarc`
//! tracks write events while still eliminating both cast temporaries and
//! intermediate copy passes.

use std::sync::OnceLock;

use candle_core::backend::BackendStorage;
use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
use candle_core::cuda_backend::cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};
use candle_core::cuda_backend::{CudaStorageSlice, WrapErr};
use candle_core::{CpuStorage, CudaStorage, DType, InplaceOp2, Layout, Storage, Tensor};

const BLOCK_THREADS: usize = 256;
const CUDA_MODULE_NAME: &str = "dinf_kv_cast_append_v2";
const CUDA_KERNEL_NAME: &str = "dinf_kv_cast_append_f32_f16";

// Source is `[rows, incoming, dim]`; destination is `[rows, capacity, dim]`.
const CUDA_SOURCE: &str = r#"
#include <cuda_fp16.h>

extern "C" __global__ void dinf_kv_cast_append_f32_f16(
    const float *source,
    __half *destination,
    long long rows,
    long long incoming,
    long long dim,
    long long capacity,
    long long start) {
    const long long index = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    const long long row_elems = incoming * dim;
    const long long total = rows * row_elems;
    if (index < total) {
        const long long row = index / row_elems;
        destination[(row * capacity + start) * dim + index % row_elems] =
            __float2half(source[index]);
    }
}
"#;

static PTX: OnceLock<std::result::Result<String, String>> = OnceLock::new();
static FAST_PATH_LOGGED: OnceLock<()> = OnceLock::new();

fn ptx() -> Option<&'static str> {
    PTX.get_or_init(|| {
        let mut include_paths = Vec::new();
        let mut push = |include: std::path::PathBuf| {
            if include.join("cuda_fp16.h").is_file() {
                let include = include.to_string_lossy().into_owned();
                if !include_paths.contains(&include) {
                    include_paths.push(include);
                }
            }
        };
        for variable in ["CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"] {
            if let Some(root) = std::env::var_os(variable) {
                let root = std::path::PathBuf::from(root);
                push(root.clone());
                push(root.join("include"));
            }
        }
        for candidate in ["/usr/local/cuda/include", "/opt/cuda/include"] {
            push(std::path::PathBuf::from(candidate));
        }
        if include_paths.is_empty() {
            return Err(
                "CUDA toolkit include directory containing cuda_fp16.h was not found".into(),
            );
        }
        compile_ptx_with_opts(
            CUDA_SOURCE,
            CompileOptions {
                include_paths,
                name: Some("kv_cast_append.cu".to_string()),
                use_fast_math: Some(false),
                ..Default::default()
            },
        )
        .map(|ptx| ptx.to_src())
        .map_err(|error| error.to_string())
    })
    .as_ref()
    .ok()
    .map(String::as_str)
}

struct CastAppend {
    ptx: &'static str,
    destination_shape: [usize; 4],
    source_shape: [usize; 4],
    source_elements: usize,
    destination_elements: usize,
    blocks: u32,
    rows: i64,
    incoming: i64,
    dim: i64,
    capacity: i64,
    start: i64,
}

impl CastAppend {
    fn plan(
        destination: &Tensor,
        source: &Tensor,
        start: usize,
        ptx: &'static str,
    ) -> Option<Self> {
        if !destination.is_contiguous()
            || !source.is_contiguous()
            || destination.dtype() != DType::F16
            || source.dtype() != DType::F32
        {
            return None;
        }
        let (dst_batch, dst_heads, capacity, dst_dim) = destination.dims4().ok()?;
        let (src_batch, src_heads, incoming, src_dim) = source.dims4().ok()?;
        if (src_batch, src_heads, src_dim) != (dst_batch, dst_heads, dst_dim)
            || start.checked_add(incoming).is_none_or(|end| end > capacity)
        {
            return None;
        }
        let rows = src_batch.checked_mul(src_heads)?;
        let source_elements = rows.checked_mul(incoming)?.checked_mul(src_dim)?;
        let destination_elements = rows.checked_mul(capacity)?.checked_mul(dst_dim)?;
        if source_elements == 0
            || destination_elements == 0
            || destination_elements > i64::MAX as usize
        {
            return None;
        }
        let blocks = source_elements.div_ceil(BLOCK_THREADS);
        if blocks == 0 || blocks > i32::MAX as usize {
            return None;
        }
        Some(Self {
            ptx,
            destination_shape: [dst_batch, dst_heads, capacity, dst_dim],
            source_shape: [src_batch, src_heads, incoming, src_dim],
            source_elements,
            destination_elements,
            blocks: u32::try_from(blocks).ok()?,
            rows: i64::try_from(rows).ok()?,
            incoming: i64::try_from(incoming).ok()?,
            dim: i64::try_from(src_dim).ok()?,
            capacity: i64::try_from(capacity).ok()?,
            start: i64::try_from(start).ok()?,
        })
    }
}

impl InplaceOp2 for CastAppend {
    fn name(&self) -> &'static str {
        "dinf-cuda-kv-cast-append"
    }

    fn cpu_fwd(
        &self,
        _destination: &mut CpuStorage,
        _destination_layout: &Layout,
        _source: &CpuStorage,
        _source_layout: &Layout,
    ) -> candle_core::Result<()> {
        candle_core::bail!("CUDA KV append cannot run on CPU storage")
    }

    fn cuda_fwd(
        &self,
        destination: &mut CudaStorage,
        destination_layout: &Layout,
        source: &CudaStorage,
        source_layout: &Layout,
    ) -> candle_core::Result<()> {
        if destination.dtype() != DType::F16
            || source.dtype() != DType::F32
            || !destination_layout.is_contiguous()
            || !source_layout.is_contiguous()
            || destination_layout.shape().dims() != self.destination_shape
            || source_layout.shape().dims() != self.source_shape
        {
            candle_core::bail!("CUDA KV append tensor metadata changed after validation")
        }
        if destination.device().id() != source.device().id() {
            candle_core::bail!("CUDA KV append tensors are on different devices")
        }
        let device = destination.device().clone();
        let src_slice = source.as_cuda_slice::<f32>()?;
        let CudaStorageSlice::F16(dst_slice) = &mut destination.slice else {
            candle_core::bail!("CUDA KV append destination storage is not F16")
        };
        let src_start = source_layout.start_offset();
        let dst_start = destination_layout.start_offset();
        let src_end = src_start
            .checked_add(self.source_elements)
            .filter(|end| *end <= src_slice.len())
            .ok_or_else(|| {
                candle_core::Error::Msg("CUDA KV append source span exceeds storage".into())
            })?;
        let dst_end = dst_start
            .checked_add(self.destination_elements)
            .filter(|end| *end <= dst_slice.len())
            .ok_or_else(|| {
                candle_core::Error::Msg("CUDA KV append destination span exceeds storage".into())
            })?;
        let src_view = src_slice.slice(src_start..src_end);
        let mut dst_view = dst_slice.slice_mut(dst_start..dst_end);
        let function =
            device.get_or_load_custom_func(CUDA_KERNEL_NAME, CUDA_MODULE_NAME, self.ptx)?;
        let mut builder = function.builder();
        builder
            .arg(&src_view)
            .arg(&mut dst_view)
            .arg(&self.rows)
            .arg(&self.incoming)
            .arg(&self.dim)
            .arg(&self.capacity)
            .arg(&self.start);
        // SAFETY: Dtypes, shapes, devices, non-aliasing, and exact view spans
        // were checked above. Candle holds an exclusive mutable lock on
        // `destination`, and `cudarc` tracks writes via `&mut CudaViewMut`.
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (self.blocks, 1, 1),
                block_dim: (BLOCK_THREADS as u32, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .w()?;
        Ok(())
    }
}

fn cuda_storage_id(tensor: &Tensor) -> Option<usize> {
    let (storage, _) = tensor.storage_and_layout();
    match &*storage {
        Storage::Cuda(storage) => Some(std::ptr::from_ref(storage) as usize),
        _ => None,
    }
}

/// Round F32 `k` and `v` (`[batch, heads, incoming, dim]`) to F16 and write
/// them at sequence offset `start` of the contiguous F16 caches
/// (`[batch, heads, capacity, dim]`). Returns `false` without writing when
/// the tensors are outside this kernel's geometry; the caller must have
/// checked that `start + incoming` fits the capacity.
pub(super) fn try_cast_append_pair(
    k_cache: &Tensor,
    v_cache: &Tensor,
    k: &Tensor,
    v: &Tensor,
    start: usize,
) -> anyhow::Result<bool> {
    let device = k.device();
    let tensors = [k_cache, v_cache, k, v];
    if !device.is_cuda()
        || tensors
            .iter()
            .any(|tensor| !tensor.device().same_device(device) || !tensor.is_contiguous())
        || k.dtype() != DType::F32
        || v.dtype() != DType::F32
        || k_cache.dtype() != DType::F16
        || v_cache.dtype() != DType::F16
    {
        return Ok(false);
    }
    let Some(ptx) = ptx() else {
        return Ok(false);
    };
    let Some(k_op) = CastAppend::plan(k_cache, k, start, ptx) else {
        return Ok(false);
    };
    let Some(v_op) = CastAppend::plan(v_cache, v, start, ptx) else {
        return Ok(false);
    };
    if k_op.source_shape[..3] != v_op.source_shape[..3]
        || k_op.destination_shape[..3] != v_op.destination_shape[..3]
    {
        return Ok(false);
    }
    let (Some(ck_id), Some(cv_id), Some(k_id), Some(v_id)) = (
        cuda_storage_id(k_cache),
        cuda_storage_id(v_cache),
        cuda_storage_id(k),
        cuda_storage_id(v),
    ) else {
        return Ok(false);
    };
    // Reject any aliasing between destinations or between a destination and a
    // source before taking Candle's exclusive write lock via `inplace_op2`.
    if ck_id == cv_id || ck_id == k_id || ck_id == v_id || cv_id == k_id || cv_id == v_id {
        return Ok(false);
    }

    // Use one in-place operation per destination so Candle holds an exclusive
    // mutable guard and `cudarc` records write events on both caches.
    k_cache.inplace_op2(k, &k_op)?;
    v_cache.inplace_op2(v, &v_op)?;
    FAST_PATH_LOGGED.get_or_init(|| {
        tracing::info!("CUDA fused F16 KV cast and append enabled");
    });
    Ok(true)
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Tensor};

    use super::try_cast_append_pair;

    #[test]
    fn cast_append_matches_cast_and_slice_set() -> anyhow::Result<()> {
        let Some(device) = crate::test_cuda_device() else {
            return Ok(());
        };
        let (batch, heads, capacity, incoming, start) = (2, 3, 9, 2, 4);
        let (k_dim, v_dim) = (40, 24);
        let values = |elements: usize, multiplier: usize| -> Vec<f32> {
            (0..elements)
                .map(|index| ((index * multiplier % 1009) as f32 - 500.0) / 373.0)
                .collect()
        };
        let cache = |dim: usize, multiplier| -> candle_core::Result<Tensor> {
            Tensor::from_vec(
                values(batch * heads * capacity * dim, multiplier),
                (batch, heads, capacity, dim),
                &device,
            )?
            .to_dtype(DType::F16)
        };
        let source = |dim: usize, multiplier| {
            Tensor::from_vec(
                values(batch * heads * incoming * dim, multiplier),
                (batch, heads, incoming, dim),
                &device,
            )
        };
        let (k, v) = (source(k_dim, 17)?, source(v_dim, 23)?);
        let (k_cache, v_cache) = (cache(k_dim, 29)?, cache(v_dim, 31)?);
        let (k_expected, v_expected) = (cache(k_dim, 29)?, cache(v_dim, 31)?);
        k_expected.slice_set(&k.to_dtype(DType::F16)?, 2, start)?;
        v_expected.slice_set(&v.to_dtype(DType::F16)?, 2, start)?;

        assert!(try_cast_append_pair(&k_cache, &v_cache, &k, &v, start)?);
        let bits = |tensor: &Tensor| -> anyhow::Result<Vec<u16>> {
            Ok(tensor
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<half::f16>()?
                .into_iter()
                .map(half::f16::to_bits)
                .collect())
        };
        assert_eq!(bits(&k_cache)?, bits(&k_expected)?);
        assert_eq!(bits(&v_cache)?, bits(&v_expected)?);
        // Out-of-range appends are declined, not written.
        assert!(!try_cast_append_pair(
            &k_cache,
            &v_cache,
            &k,
            &v,
            capacity - 1
        )?);
        Ok(())
    }
}
