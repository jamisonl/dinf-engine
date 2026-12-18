//! Disk-backed KV prompt-cache persistence for any supported model architecture.
//!
//! A prompt's cached state has two parts. Attention keys and values grow by
//! one row per token and never change once written, so they are stored once,
//! in fixed-size blocks of tokens that later saves extend. Everything else
//! (recurrent and sliding-window state, draft state, last-token logits) is a
//! snapshot of one position and is stored as a checkpoint.
//!
//! Files in `<root>/<model_key>/`:
//!
//! - `store.json`: the block size and the tensor layouts seen so far.
//! - `blk_<index>_<prefix>.bin`: the key/value rows of one block of tokens.
//! - `ckp_<position>_<kind>_<prefix>.json` and `.bin`: the state at one
//!   position, with the rows that follow the last whole block.
//!
//! `<prefix>` is a digest of the scope, the tensor layout, and every token and
//! image up to that point, so a block or checkpoint is only found by a prompt
//! that starts with exactly that content. A prompt that diverges from a stored
//! one still reuses every block before the change and resumes from the last
//! checkpoint at or before it. A model whose whole state is attention rows
//! needs no checkpoint and resumes at any block boundary.
//!
//! Off by default: [`set_disk_kv_cache_limit_bytes`] turns it on. The root is
//! the folder given to [`set_disk_kv_cache_dir`], else `dinf-engine/kv-cache`
//! in the user's cache folder (`~/Library/Caches` on macOS, `$XDG_CACHE_HOME`
//! or `~/.cache` elsewhere, `%LOCALAPPDATA%` on Windows).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, RwLock, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use half::f16;
use half::vec::HalfBitsVecExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::architectures::deepseek41::DeepSeek41Cache;
use crate::architectures::dflash2::DFlash2Cache;
use crate::architectures::dspark::DSparkCache;
use crate::architectures::inkling2_loop::Inkling2Cache;
use crate::architectures::qwen4_mtp::Qwen4MtpCache;
use crate::architectures::qwen4exp::{QsaExportedTensors, Qwen4Cache, Qwen4ExportedLayer};
use crate::architectures::speculative_draft::SpeculativeCache;
use crate::architectures::{
    DeltaNetCache, ImageSpanKey, KvCache, LayerCache, Mamba2Cache, MropePositionIds,
    PreallocatedKvCache, copy_persistent_tensor,
};
use crate::prompt_cache::PromptCacheInventoryEntry;

const FORMAT_VERSION: u32 = 4;
const MANIFEST_FILE: &str = "store.json";
const MANIFEST_LOCK_FILE: &str = "store.lock";
const BLOCK_TRAILER_MAGIC: [u8; 8] = *b"DINFKB04";
const FALLBACK_MAX_DISK_BYTES: u64 = 16 * 1024 * 1024 * 1024;
const AUTO_MIN_DISK_BYTES: u64 = 4 * 1024 * 1024 * 1024;
const AUTO_MAX_DISK_BYTES: u64 = 64 * 1024 * 1024 * 1024;
const AUTO_MIN_FREE_BYTES: u64 = 8 * 1024 * 1024 * 1024;
const DEFAULT_MIN_TOKENS: usize = 4_096;

/// Blocks hold about this many bytes, so a slow model with large rows gets
/// finer resume points than a fast one with small rows.
const TARGET_BLOCK_BYTES: u64 = 16 * 1024 * 1024;
const MIN_BLOCK_TOKENS: usize = 64;
const MAX_BLOCK_TOKENS: usize = 1_024;

/// Spacing of the checkpoints taken while a long prompt is processed. It grows
/// with the size of the fixed state so checkpoints stay near 30% of the rows.
const MIN_CHECKPOINT_INTERVAL: usize = 4_096;
const MAX_CHECKPOINT_INTERVAL: usize = 65_536;
/// A checkpoint up to this size is written at every turn. A larger one waits
/// until the prompt has grown by an eighth of the checkpoint interval.
const SMALL_CHECKPOINT_BYTES: u64 = 16 * 1024 * 1024;
const TURN_CHECKPOINTS_KEPT: usize = 2;
const MAX_LAYOUTS: usize = 8;
/// Saves are dropped while this much is still waiting for the writer thread.
const MAX_PENDING_WRITE_BYTES: u64 = 4 * 1024 * 1024 * 1024;
const STALE_TEMP_FILE: Duration = Duration::from_secs(3_600);

/// Counts checkpoints written and removed, so a caller can tell that the set
/// of stored prefixes may have changed.
static STORE_REVISION: AtomicU64 = AtomicU64::new(0);

/// Rate of the most recent restore, in MiB per second. Zero until one ran.
static RESTORE_MIB_PER_S: AtomicU64 = AtomicU64::new(0);

/// Whether prompt state is also kept on disk.
pub fn disk_kv_cache_enabled() -> bool {
    enabled()
}

/// Rate of the most recent restore from disk, in MiB per second. Zero until
/// this process has restored something.
pub fn disk_kv_cache_restore_mib_per_s() -> u32 {
    u32::try_from(RESTORE_MIB_PER_S.load(Ordering::Relaxed)).unwrap_or(u32::MAX)
}

/// Changes whenever a checkpoint is written or removed.
pub(crate) fn store_revision() -> u64 {
    STORE_REVISION.load(Ordering::Relaxed)
}

/// Configured disk KV cache byte limit:
/// `-1` = automatic (scaled from drive capacity), `0` = disabled, `> 0` = explicit byte cap.
/// Off until [`set_disk_kv_cache_limit_bytes`] turns it on.
static CONFIGURED_LIMIT_BYTES: AtomicI64 = AtomicI64::new(0);

/// Folder set by [`set_disk_kv_cache_dir`], if any.
static CONFIGURED_DIR: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Sets the process-wide folder for disk KV cache snapshots. `None` restores
/// the default (the user's cache folder).
pub fn set_disk_kv_cache_dir(dir: Option<PathBuf>) {
    *CONFIGURED_DIR.lock().unwrap_or_else(|e| e.into_inner()) = dir;
}

/// Sets the process-wide disk KV cache limit in bytes. The cache is off until
/// this is called. `None` turns it on with the automatic drive-scaled limit;
/// `Some(0)` turns it off.
pub fn set_disk_kv_cache_limit_bytes(limit: Option<u64>) {
    let encoded = match limit {
        None => -1,
        Some(bytes) => i64::try_from(bytes).unwrap_or(i64::MAX),
    };
    CONFIGURED_LIMIT_BYTES.store(encoded, Ordering::Relaxed);
}

/// Computes an appropriate automatic disk KV cache limit in bytes from drive
/// capacity (`total_bytes`, `available_bytes`): 5% of total drive size clamped
/// to `[4 GiB, 64 GiB]` (rounded to whole GiB), and never more than 25% of
/// currently free space (0 if under 8 GiB free).
pub fn automatic_disk_kv_cache_limit_bytes(total_bytes: u64, available_bytes: u64) -> u64 {
    if total_bytes == 0 {
        return FALLBACK_MAX_DISK_BYTES;
    }
    if available_bytes < AUTO_MIN_FREE_BYTES {
        return 0;
    }
    let gib = 1024 * 1024 * 1024u64;
    let five_pct = (total_bytes / 20).clamp(AUTO_MIN_DISK_BYTES, AUTO_MAX_DISK_BYTES);
    let safe_cap = available_bytes / 4;
    let capped = five_pct.min(safe_cap);
    (capped / gib) * gib
}

/// Queries the filesystem backing `dir` (or the home folder) and returns the
/// automatic disk KV cache byte limit for this machine.
pub fn default_disk_kv_cache_limit_bytes(dir: Option<&Path>) -> u64 {
    let probe = dir
        .map(Path::to_path_buf)
        .or_else(|| std::env::var_os("HOME").map(PathBuf::from))
        .or_else(|| std::env::var_os("USERPROFILE").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."));
    let existing = existing_ancestor(&probe);
    match (fs4::total_space(&existing), fs4::available_space(&existing)) {
        (Ok(total), Ok(available)) => automatic_disk_kv_cache_limit_bytes(total, available),
        _ => FALLBACK_MAX_DISK_BYTES,
    }
}

/// The nearest folder at or above `path` that exists, since the cache folder
/// may not have been created yet.
fn existing_ancestor(path: &Path) -> PathBuf {
    let mut cur = path.to_path_buf();
    while !cur.exists() {
        if !cur.pop() {
            return path.to_path_buf();
        }
    }
    cur
}

pub(crate) fn enabled() -> bool {
    CONFIGURED_LIMIT_BYTES.load(Ordering::Relaxed) != 0
}

pub(crate) fn min_tokens() -> usize {
    DEFAULT_MIN_TOKENS
}

pub(crate) fn max_disk_bytes() -> u64 {
    let configured = CONFIGURED_LIMIT_BYTES.load(Ordering::Relaxed);
    if configured >= 0 {
        return configured as u64;
    }
    default_disk_kv_cache_limit_bytes(cache_root().as_deref())
}

pub(crate) fn cache_dir(model_key: &str) -> Option<PathBuf> {
    if !enabled() {
        return None;
    }
    let root = cache_root()?;
    let safe_key: String = model_key
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    Some(root.join(safe_key))
}

fn cache_root() -> Option<PathBuf> {
    let configured = CONFIGURED_DIR
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    if let Some(dir) = configured {
        return Some(dir);
    }
    Some(user_cache_dir()?.join("dinf-engine").join("kv-cache"))
}

/// The user's cache folder for this platform.
fn user_cache_dir() -> Option<PathBuf> {
    let non_empty = |name: &str| {
        std::env::var_os(name)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    if cfg!(windows) {
        return non_empty("LOCALAPPDATA");
    }
    let home = non_empty("HOME");
    if cfg!(target_os = "macos") {
        return Some(home?.join("Library").join("Caches"));
    }
    non_empty("XDG_CACHE_HOME")
        .filter(|p| p.is_absolute())
        .or_else(|| Some(home?.join(".cache")))
}

// ===== Tensor layout =====

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
enum RowDType {
    #[default]
    F16,
    F32,
}

impl RowDType {
    fn elem_bytes(self) -> usize {
        match self {
            Self::F16 => size_of::<f16>(),
            Self::F32 => size_of::<f32>(),
        }
    }

    fn candle_dtype(self) -> DType {
        match self {
            Self::F16 => DType::F16,
            Self::F32 => DType::F32,
        }
    }
}

fn is_default_row_dtype(dtype: &RowDType) -> bool {
    *dtype == RowDType::F16
}

fn default_row_ratio() -> usize {
    1
}

fn is_default_row_ratio(ratio: &usize) -> bool {
    *ratio == 1
}

/// One key, value, or compressed-row tensor shaped
/// `[1, heads, tokens / ratio, head_dim]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
struct RowShape {
    heads: usize,
    head_dim: usize,
    #[serde(default, skip_serializing_if = "is_default_row_dtype")]
    dtype: RowDType,
    #[serde(
        default = "default_row_ratio",
        skip_serializing_if = "is_default_row_ratio"
    )]
    ratio: usize,
}

impl RowShape {
    fn f16(heads: usize, head_dim: usize) -> Self {
        Self {
            heads,
            head_dim,
            dtype: RowDType::F16,
            ratio: 1,
        }
    }

    fn f32_strided(heads: usize, head_dim: usize, ratio: usize) -> Self {
        Self {
            heads,
            head_dim,
            dtype: RowDType::F32,
            ratio,
        }
    }

    fn checked_values_per_row(self) -> Option<usize> {
        if self.heads == 0 || self.head_dim == 0 || !matches!(self.ratio, 1 | 2) {
            return None;
        }
        self.heads.checked_mul(self.head_dim)
    }

    fn checked_row_bytes(self) -> Option<usize> {
        self.checked_values_per_row()?
            .checked_mul(self.dtype.elem_bytes())
    }

    fn checked_bytes_per_token(self) -> Option<u64> {
        let row_bytes = self.checked_row_bytes()?;
        if !row_bytes.is_multiple_of(self.ratio) {
            return None;
        }
        u64::try_from(row_bytes / self.ratio).ok()
    }

    fn rows_for_tokens(self, tokens: usize) -> usize {
        tokens / self.ratio
    }

    fn checked_bytes_for_tokens(self, tokens: usize) -> Option<usize> {
        self.checked_row_bytes()?
            .checked_mul(self.rows_for_tokens(tokens))
    }

    fn bytes_for_tokens(self, tokens: usize) -> usize {
        self.rows_for_tokens(tokens) * self.heads * self.head_dim * self.dtype.elem_bytes()
    }

    fn bytes_per_token(self) -> u64 {
        ((self.heads * self.head_dim * self.dtype.elem_bytes()) / self.ratio) as u64
    }
}

/// How one key/value pair is stored. `Rows` holds a row for every token of
/// the prompt and goes into blocks. Anything else (a sliding window, another
/// dtype) is `Fixed` and goes into checkpoints whole.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
enum KvLayout {
    Rows { k: RowShape, v: RowShape },
    Fixed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct VisitLayout {
    kv: Option<KvLayout>,
    conv: [bool; 4],
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct QsaDiskLayout {
    kv: KvLayout,
    kpool: usize,
}

impl QsaDiskLayout {
    fn push_slots(&self, out: &mut Vec<Slot>) {
        self.kv.push_slots(out);
        if self.kpool > 0 {
            out.extend([Slot::Fixed, Slot::Fixed]);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
enum Qwen4DiskLayerLayout {
    DeltaNet { held: bool },
    Qsa { held: Option<QsaDiskLayout> },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Qwen4DiskPleLayout {
    has_conv: bool,
    keep_prev: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
enum LayerLayout {
    Attention(KvLayout),
    DeltaNet,
    Mamba2,
    Inkling2(Vec<VisitLayout>),
    Qwen4 {
        layers: Vec<Qwen4DiskLayerLayout>,
        ple_states: Vec<Option<Qwen4DiskPleLayout>>,
    },
    DeepSeek41,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
enum DraftLayout {
    DSpark {
        layers: Vec<Option<KvLayout>>,
        f_rnn: bool,
    },
    DFlash2 {
        layers: Vec<Option<KvLayout>>,
    },
    Qwen4Mtp {
        qsa: Option<QsaDiskLayout>,
        has_pending_h: bool,
    },
}

/// Which tensors a snapshot holds and how each is stored. The layout is part
/// of every prefix digest, so files written under one layout are never read
/// under another.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct Layout {
    layers: Vec<Option<LayerLayout>>,
    draft: Option<DraftLayout>,
}

#[derive(Debug, Clone, Copy)]
enum Slot {
    Rows(RowShape),
    Fixed,
}

/// Every tensor of a layout in stored order: the target model's first, then
/// the draft's. [`collect`], [`assemble`] and this walk must agree.
struct Slots {
    all: Vec<Slot>,
    target: usize,
}

impl Slots {
    fn slice(&self, with_draft: bool) -> &[Slot] {
        if with_draft {
            &self.all
        } else {
            &self.all[..self.target]
        }
    }

    fn rows(&self, with_draft: bool) -> Vec<RowShape> {
        self.slice(with_draft)
            .iter()
            .filter_map(|slot| match slot {
                Slot::Rows(shape) => Some(*shape),
                Slot::Fixed => None,
            })
            .collect()
    }

    fn fixed(&self, with_draft: bool) -> usize {
        self.slice(with_draft)
            .iter()
            .filter(|slot| matches!(slot, Slot::Fixed))
            .count()
    }
}

impl KvLayout {
    fn push_slots(&self, out: &mut Vec<Slot>) {
        match self {
            KvLayout::Rows { k, v } => out.extend([Slot::Rows(*k), Slot::Rows(*v)]),
            KvLayout::Fixed => out.extend([Slot::Fixed, Slot::Fixed]),
        }
    }
}

impl Layout {
    fn id(&self) -> Result<String> {
        let json = serde_json::to_vec(self)?;
        Ok(hex(&Sha256::digest(&json)[..16]))
    }

    fn slots(&self) -> Slots {
        let mut all = Vec::new();
        for layer in self.layers.iter().flatten() {
            match layer {
                LayerLayout::Attention(kv) => kv.push_slots(&mut all),
                LayerLayout::DeltaNet | LayerLayout::Mamba2 => {
                    all.extend([Slot::Fixed, Slot::Fixed]);
                }
                LayerLayout::Inkling2(visits) => {
                    for visit in visits {
                        if let Some(kv) = &visit.kv {
                            kv.push_slots(&mut all);
                        }
                        all.extend(visit.conv.iter().filter(|held| **held).map(|_| Slot::Fixed));
                    }
                }
                LayerLayout::Qwen4 { layers, ple_states } => {
                    for layer in layers {
                        match layer {
                            Qwen4DiskLayerLayout::DeltaNet { held: true } => {
                                all.extend([Slot::Fixed, Slot::Fixed]);
                            }
                            Qwen4DiskLayerLayout::DeltaNet { held: false } => {}
                            Qwen4DiskLayerLayout::Qsa { held: Some(qsa) } => {
                                qsa.push_slots(&mut all);
                            }
                            Qwen4DiskLayerLayout::Qsa { held: None } => {}
                        }
                    }
                    for ple in ple_states.iter().flatten() {
                        if ple.has_conv {
                            all.push(Slot::Fixed);
                        }
                    }
                }
                LayerLayout::DeepSeek41 => {
                    // 4 compressed owners (ratios 2, 2, 2, 1), each with (kv [512], index [128]) F32.
                    for ratio in [2usize, 2, 2, 1] {
                        all.push(Slot::Rows(RowShape::f32_strided(1, 512, ratio)));
                        all.push(Slot::Rows(RowShape::f32_strided(1, 128, ratio)));
                    }
                    // 40 sliding raw windows + 3 pending pairs (6 slots) + 1 Engram history tensor.
                    all.extend(std::iter::repeat_n(Slot::Fixed, 40 + 6 + 1));
                }
            }
        }
        let target = all.len();
        match &self.draft {
            Some(DraftLayout::DSpark { layers, f_rnn }) => {
                for kv in layers.iter().flatten() {
                    kv.push_slots(&mut all);
                }
                if *f_rnn {
                    all.push(Slot::Fixed);
                }
            }
            Some(DraftLayout::DFlash2 { layers }) => {
                for kv in layers.iter().flatten() {
                    kv.push_slots(&mut all);
                }
            }
            Some(DraftLayout::Qwen4Mtp { qsa, has_pending_h }) => {
                if let Some(qsa) = qsa {
                    qsa.push_slots(&mut all);
                }
                if *has_pending_h {
                    all.push(Slot::Fixed);
                }
            }
            None => {}
        }
        Slots { all, target }
    }
}

fn live_kv_tensors(kv: &KvCache) -> Option<Result<(Tensor, Tensor)>> {
    match kv {
        KvCache::F16 { k, v } => Some(Ok((k.clone(), v.clone()))),
        KvCache::PreallocatedF16(cache) => Some(cache.active_f16()),
        KvCache::Quantized(_) => None,
    }
}

fn supports_layer(layer: &LayerCache) -> bool {
    match layer {
        LayerCache::Attention(kv) => !matches!(kv, KvCache::Quantized(_)),
        LayerCache::DeltaNet(_)
        | LayerCache::Mamba2(_)
        | LayerCache::Inkling2(_)
        | LayerCache::Qwen4(_)
        | LayerCache::DeepSeek41(_) => true,
        LayerCache::DeepSeek4(_) => false,
    }
}

fn manifest_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

struct ManifestLockGuard {
    // Drop the OS file lock before releasing the in-process mutex.
    file: File,
    _in_process: MutexGuard<'static, ()>,
}

impl Drop for ManifestLockGuard {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

fn lock_manifest(dir: &Path) -> Result<ManifestLockGuard> {
    let in_process = manifest_lock().lock().unwrap_or_else(|e| e.into_inner());
    fs::create_dir_all(dir)?;
    let lock_path = dir.join(MANIFEST_LOCK_FILE);
    let file = File::options()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&lock_path)
        .with_context(|| {
            format!(
                "could not open disk KV manifest lock {}",
                lock_path.display()
            )
        })?;
    file.lock()
        .with_context(|| format!("could not lock disk KV manifest {}", lock_path.display()))?;
    Ok(ManifestLockGuard {
        file,
        _in_process: in_process,
    })
}

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

#[derive(Clone, Copy)]
struct Crc32Hasher {
    state: u32,
}

impl Crc32Hasher {
    fn new() -> Self {
        Self { state: !0u32 }
    }

    fn update(&mut self, bytes: &[u8]) {
        let mut crc = self.state;
        for &byte in bytes {
            let idx = ((crc ^ u32::from(byte)) & 0xff) as usize;
            crc = (crc >> 8) ^ CRC32_TABLE[idx];
        }
        self.state = crc;
    }

    fn finalize(self) -> u32 {
        !self.state
    }
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut hasher = Crc32Hasher::new();
    hasher.update(bytes);
    hasher.finalize()
}

struct CrcWriter<'a, W> {
    inner: &'a mut W,
    hasher: Crc32Hasher,
}

impl<'a, W> CrcWriter<'a, W> {
    fn new(inner: &'a mut W) -> Self {
        Self {
            inner,
            hasher: Crc32Hasher::new(),
        }
    }

    fn finalize(self) -> u32 {
        self.hasher.finalize()
    }
}

impl<W: Write> Write for CrcWriter<'_, W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let written = self.inner.write(buf)?;
        self.hasher.update(&buf[..written]);
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

fn block_trailer_bytes(slot_count: usize) -> u64 {
    (slot_count as u64) * 4 + 4 + BLOCK_TRAILER_MAGIC.len() as u64
}

fn write_block_trailer(writer: &mut impl Write, slot_crcs: &[u32]) -> Result<()> {
    let mut trailer = Vec::with_capacity(block_trailer_bytes(slot_crcs.len()) as usize);
    for &slot_crc in slot_crcs {
        trailer.extend_from_slice(&slot_crc.to_le_bytes());
    }
    let mut trailer_hasher = Crc32Hasher::new();
    trailer_hasher.update(&trailer);
    trailer_hasher.update(&BLOCK_TRAILER_MAGIC);
    trailer.extend_from_slice(&trailer_hasher.finalize().to_le_bytes());
    trailer.extend_from_slice(&BLOCK_TRAILER_MAGIC);
    writer.write_all(&trailer)?;
    Ok(())
}

fn parse_block_trailer(trailer: &[u8], slot_count: usize, name: &str) -> Result<Vec<u32>> {
    let expected_len = usize::try_from(block_trailer_bytes(slot_count))
        .context("disk KV block trailer length overflow")?;
    anyhow::ensure!(
        trailer.len() == expected_len,
        "disk KV block {name} trailer has unexpected length"
    );
    let crc_bytes_len = slot_count * 4;
    let crc_bytes = &trailer[..crc_bytes_len];
    let stored_trailer_crc = u32::from_le_bytes([
        trailer[crc_bytes_len],
        trailer[crc_bytes_len + 1],
        trailer[crc_bytes_len + 2],
        trailer[crc_bytes_len + 3],
    ]);
    let magic = &trailer[crc_bytes_len + 4..];
    anyhow::ensure!(
        magic == BLOCK_TRAILER_MAGIC,
        "disk KV block {name} has invalid trailer magic"
    );
    let mut hasher = Crc32Hasher::new();
    hasher.update(crc_bytes);
    hasher.update(magic);
    let computed_trailer_crc = hasher.finalize();
    anyhow::ensure!(
        computed_trailer_crc == stored_trailer_crc,
        "disk KV block {name} trailer checksum mismatch"
    );
    Ok(crc_bytes
        .chunks_exact(4)
        .map(|quad| u32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]))
        .collect())
}

fn hash_file_handle_fingerprint(hasher: &mut Sha256, file: &mut File) -> Option<()> {
    const WINDOW_BYTES: usize = 64 * 1024;
    const WINDOWS: u64 = 5;
    let len = file.metadata().ok()?.len();
    hasher.update(len.to_le_bytes());
    let read_at = |file: &mut File, offset: u64, buf: &mut [u8]| -> Option<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            file.read_exact_at(buf, offset).ok()
        }
        #[cfg(not(unix))]
        {
            file.seek(SeekFrom::Start(offset)).ok()?;
            file.read_exact(buf).ok()
        }
    };
    if len <= WINDOW_BYTES as u64 * WINDOWS {
        let mut buf = vec![0u8; len as usize];
        if !buf.is_empty() {
            read_at(file, 0, &mut buf)?;
            hasher.update(&buf);
        }
    } else {
        let max_start = len - WINDOW_BYTES as u64;
        let offsets = [
            0,
            max_start / 4,
            max_start / 2,
            (max_start / 4) * 3,
            max_start,
        ];
        let mut buf = vec![0u8; WINDOW_BYTES];
        for offset in offsets {
            read_at(file, offset, &mut buf)?;
            hasher.update(offset.to_le_bytes());
            hasher.update(&buf);
        }
    }
    Some(())
}

fn hash_file_fingerprint(hasher: &mut Sha256, path: &Path) -> Option<()> {
    let mut file = File::open(path).ok()?;
    hash_file_handle_fingerprint(hasher, &mut file)
}

fn finish_fingerprint_hex(hasher: Sha256) -> String {
    let digest: [u8; 32] = hasher.finalize().into();
    let mut hex = String::with_capacity(16);
    for byte in &digest[..8] {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

/// Content fingerprint of an already-opened single-file model descriptor using
/// the exact same size + five 64 KiB window algorithm as [`file_fingerprint`],
/// without reopening any filesystem path.
pub(crate) fn file_handle_fingerprint(file: &mut File) -> Option<String> {
    let mut hasher = Sha256::new();
    hash_file_handle_fingerprint(&mut hasher, file)?;
    Some(finish_fingerprint_hex(hasher))
}

/// Fast content fingerprint of a model, draft, or vision-projector file (size +
/// up to five 64 KiB windows across the file — and across every discovered
/// shard when `path` is shard 1 of a split GGUF), used to isolate KV and image
/// caches across quantizations and weight revisions without reading gigabytes
/// on startup.
pub fn file_fingerprint(path: &Path) -> Option<String> {
    let shards = crate::gguf_loader::discover_shard_paths(path)
        .ok()
        .filter(|paths| !paths.is_empty())
        .unwrap_or_else(|| vec![path.to_path_buf()]);
    let mut hasher = Sha256::new();
    if shards.len() == 1 {
        hash_file_fingerprint(&mut hasher, &shards[0])?;
    } else {
        hasher.update(b"dinf-sharded-file-v1");
        hasher.update((shards.len() as u64).to_le_bytes());
        for shard in &shards {
            hash_file_fingerprint(&mut hasher, shard)?;
        }
    }
    Some(finish_fingerprint_hex(hasher))
}

fn classify_kv(k: &Tensor, v: &Tensor, position: usize, sliding: bool) -> KvLayout {
    if sliding {
        return KvLayout::Fixed;
    }
    let row_shape = |tensor: &Tensor| match tensor.dims4() {
        Ok((1, heads, tokens, head_dim))
            if tokens == position && tensor.dtype() == DType::F16 && heads * head_dim > 0 =>
        {
            Some(RowShape::f16(heads, head_dim))
        }
        _ => None,
    };
    match (row_shape(k), row_shape(v)) {
        (Some(k), Some(v)) => KvLayout::Rows { k, v },
        _ => KvLayout::Fixed,
    }
}

fn push_kv(
    tensors: &mut Vec<Tensor>,
    pair: (Tensor, Tensor),
    position: usize,
    sliding: bool,
) -> KvLayout {
    let layout = classify_kv(&pair.0, &pair.1, position, sliding);
    tensors.extend([pair.0, pair.1]);
    layout
}

fn empty_f16_placeholder() -> Result<Tensor> {
    Tensor::zeros((0, 0), DType::F16, &Device::Cpu).map_err(Into::into)
}

fn empty_f32_placeholder() -> Result<Tensor> {
    Tensor::zeros((0, 0), DType::F32, &Device::Cpu).map_err(Into::into)
}

fn push_qsa_exported(
    tensors: &mut Vec<Tensor>,
    exported: QsaExportedTensors,
    position: usize,
    sliding: bool,
) -> Result<QsaDiskLayout> {
    let kv = push_kv(tensors, exported.kv, position, sliding);
    if exported.kpool > 0 {
        tensors.push(match exported.idx_pooled_k {
            Some(t) => t,
            None => empty_f16_placeholder()?,
        });
        tensors.push(match exported.idx_tail_k {
            Some(t) => t,
            None => empty_f16_placeholder()?,
        });
    }
    Ok(QsaDiskLayout {
        kv,
        kpool: exported.kpool,
    })
}

fn take_qsa(
    qsa: &QsaDiskLayout,
    tensors: &mut impl Iterator<Item = Result<Tensor>>,
) -> Result<QsaExportedTensors> {
    let kv = take_kv(tensors)?;
    let (idx_pooled_k, idx_tail_k) = if qsa.kpool > 0 {
        (Some(take(tensors)?), Some(take(tensors)?))
    } else {
        (None, None)
    };
    Ok(QsaExportedTensors {
        kpool: qsa.kpool,
        kv,
        idx_pooled_k,
        idx_tail_k,
    })
}

/// The layout of a live state and its tensors in stored order.
fn collect(
    cache: &[Option<LayerCache>],
    draft: Option<&SpeculativeCache>,
    position: usize,
    sliding_layers: &[bool],
    sliding_draft_layers: &[bool],
) -> Result<(Layout, Vec<Tensor>)> {
    let mut tensors = Vec::new();
    let mut layers = Vec::with_capacity(cache.len());
    for (layer_idx, slot) in cache.iter().enumerate() {
        let layer = match slot {
            None => None,
            Some(LayerCache::Attention(kv)) => {
                let pair = live_kv_tensors(kv)
                    .context("quantized KV cache is not supported on disk")??;
                let sliding = sliding_layers.get(layer_idx).copied().unwrap_or(false);
                Some(LayerLayout::Attention(push_kv(
                    &mut tensors,
                    pair,
                    position,
                    sliding,
                )))
            }
            Some(LayerCache::DeltaNet(cache)) => {
                tensors.extend([cache.conv_state.clone(), cache.recurrent_state.clone()]);
                Some(LayerLayout::DeltaNet)
            }
            Some(LayerCache::Mamba2(cache)) => {
                tensors.extend([cache.conv_state.clone(), cache.ssm_state.clone()]);
                Some(LayerLayout::Mamba2)
            }
            Some(LayerCache::Inkling2(cache)) => {
                let (cache_position, visits) = cache.export_tensors()?;
                anyhow::ensure!(
                    cache_position == position,
                    "Inkling 2 cache position does not match the prompt"
                );
                let mut layouts = Vec::with_capacity(visits.len());
                for (visit_idx, (kv, conv)) in visits.into_iter().enumerate() {
                    let sliding = sliding_layers.get(visit_idx).copied().unwrap_or(false);
                    let kv = kv.map(|pair| push_kv(&mut tensors, pair, position, sliding));
                    let held = [0, 1, 2, 3].map(|slot| conv[slot].is_some());
                    tensors.extend(conv.into_iter().flatten());
                    layouts.push(VisitLayout { kv, conv: held });
                }
                Some(LayerLayout::Inkling2(layouts))
            }
            Some(LayerCache::Qwen4(cache)) => {
                let (cache_position, exported_layers, exported_ple) = cache.export_tensors()?;
                anyhow::ensure!(
                    cache_position == position,
                    "Qwen4 cache position {cache_position} does not match the prompt {position}"
                );
                let mut layer_layouts = Vec::with_capacity(exported_layers.len());
                for (q_idx, q_layer) in exported_layers.into_iter().enumerate() {
                    match q_layer {
                        Qwen4ExportedLayer::DeltaNet(Some((conv, rec))) => {
                            tensors.extend([conv, rec]);
                            layer_layouts.push(Qwen4DiskLayerLayout::DeltaNet { held: true });
                        }
                        Qwen4ExportedLayer::DeltaNet(None) => {
                            layer_layouts.push(Qwen4DiskLayerLayout::DeltaNet { held: false });
                        }
                        Qwen4ExportedLayer::Qsa(Some(exported)) => {
                            let sliding = sliding_layers.get(q_idx).copied().unwrap_or(false);
                            let layout =
                                push_qsa_exported(&mut tensors, exported, position, sliding)?;
                            layer_layouts.push(Qwen4DiskLayerLayout::Qsa { held: Some(layout) });
                        }
                        Qwen4ExportedLayer::Qsa(None) => {
                            layer_layouts.push(Qwen4DiskLayerLayout::Qsa { held: None });
                        }
                    }
                }
                let mut ple_layouts = Vec::with_capacity(exported_ple.len());
                for ple in exported_ple {
                    ple_layouts.push(match ple {
                        Some((conv, keep_prev)) => {
                            let has_conv = conv.is_some();
                            if let Some(conv_t) = conv {
                                tensors.push(conv_t);
                            }
                            Some(Qwen4DiskPleLayout {
                                has_conv,
                                keep_prev,
                            })
                        }
                        None => None,
                    });
                }
                Some(LayerLayout::Qwen4 {
                    layers: layer_layouts,
                    ple_states: ple_layouts,
                })
            }
            Some(LayerCache::DeepSeek41(cache)) => {
                let exported = cache.export_tensors()?;
                anyhow::ensure!(
                    exported.position == position,
                    "DeepSeek41 cache position {} does not match the prompt {position}",
                    exported.position
                );
                for (kv, index) in exported.compressed_rows {
                    tensors.push(kv);
                    tensors.push(index);
                }
                tensors.extend(exported.raw);
                for pair in exported.pending {
                    match pair {
                        Some((pkv, pidx)) => {
                            tensors.push(pkv);
                            tensors.push(pidx);
                        }
                        None => {
                            tensors.push(empty_f32_placeholder()?);
                            tensors.push(empty_f32_placeholder()?);
                        }
                    }
                }
                let history_vals: Vec<f32> = exported
                    .history_tail
                    .iter()
                    .map(|&id| (id + 1) as f32)
                    .collect();
                tensors.push(Tensor::from_vec(history_vals, 3, &Device::Cpu)?);
                Some(LayerLayout::DeepSeek41)
            }
            Some(LayerCache::DeepSeek4(_)) => {
                anyhow::bail!("unsupported layer cache for disk persistence")
            }
        };
        layers.push(layer);
    }
    let draft = match draft {
        None => None,
        Some(SpeculativeCache::DSpark(cache)) => {
            let (next_position, pairs, f_rnn) = cache.export_tensors()?;
            anyhow::ensure!(
                next_position == position,
                "draft cache position does not match the prompt"
            );
            let layers = pairs
                .into_iter()
                .enumerate()
                .map(|(idx, pair)| {
                    let sliding = sliding_draft_layers.get(idx).copied().unwrap_or(false);
                    pair.map(|pair| push_kv(&mut tensors, pair, position, sliding))
                })
                .collect();
            let held = f_rnn.is_some();
            tensors.extend(f_rnn);
            Some(DraftLayout::DSpark {
                layers,
                f_rnn: held,
            })
        }
        Some(SpeculativeCache::DFlash2(cache)) => {
            let (next_position, pairs) = cache.export_tensors();
            anyhow::ensure!(
                next_position == position,
                "draft cache position does not match the prompt"
            );
            let layers = pairs
                .into_iter()
                .enumerate()
                .map(|(idx, pair)| {
                    let sliding = sliding_draft_layers.get(idx).copied().unwrap_or(false);
                    pair.map(|pair| push_kv(&mut tensors, pair, position, sliding))
                })
                .collect();
            Some(DraftLayout::DFlash2 { layers })
        }
        Some(SpeculativeCache::Qwen4Mtp(cache)) => {
            let (next_position, qsa_exported, pending_h) = cache.export_tensors()?;
            anyhow::ensure!(
                next_position == position,
                "Qwen4 MTP draft cache position {next_position} does not match the prompt {position}"
            );
            let qsa = match qsa_exported {
                Some(exported) => {
                    let sliding = sliding_draft_layers.first().copied().unwrap_or(false);
                    Some(push_qsa_exported(
                        &mut tensors,
                        exported,
                        position,
                        sliding,
                    )?)
                }
                None => None,
            };
            let has_pending_h = pending_h.is_some();
            if let Some(h) = pending_h {
                tensors.push(h);
            }
            Some(DraftLayout::Qwen4Mtp { qsa, has_pending_h })
        }
    };
    Ok((Layout { layers, draft }, tensors))
}

fn take(tensors: &mut impl Iterator<Item = Result<Tensor>>) -> Result<Tensor> {
    tensors
        .next()
        .context("disk KV snapshot is missing a tensor")?
}

fn take_kv(tensors: &mut impl Iterator<Item = Result<Tensor>>) -> Result<(Tensor, Tensor)> {
    Ok((take(tensors)?, take(tensors)?))
}

/// Rebuilds a state at `position` from tensors in stored order.
///
/// Consumes tensors lazily so only one layer's staging upload is resident on
/// the accelerator at a time instead of staging all layers simultaneously.
fn assemble(
    layout: &Layout,
    position: usize,
    tokens: &[u32],
    mrope_positions: Option<&MropePositionIds>,
    with_draft: bool,
    mut tensors: impl Iterator<Item = Result<Tensor>>,
) -> Result<(Vec<Option<LayerCache>>, Option<SpeculativeCache>)> {
    let tensors = &mut tensors;
    let mut cache = Vec::with_capacity(layout.layers.len());
    for layer in &layout.layers {
        cache.push(match layer {
            None => None,
            Some(LayerLayout::Attention(_)) => {
                let (k, v) = take_kv(tensors)?;
                // `PreallocatedKvCache::from_f16` copies into exact private
                // aligned storage and synchronizes Metal per layer; avoid an
                // extra intermediate `copy_persistent_tensor` copy.
                Some(LayerCache::Attention(KvCache::PreallocatedF16(
                    PreallocatedKvCache::from_f16(k, v)?,
                )))
            }
            Some(LayerLayout::DeltaNet) => Some(LayerCache::DeltaNet(DeltaNetCache {
                conv_state: copy_persistent_tensor(&take(tensors)?)?,
                recurrent_state: copy_persistent_tensor(&take(tensors)?)?,
                speculative_state: None,
                state_owner: std::sync::Arc::new(()),
            })),
            Some(LayerLayout::Mamba2) => Some(LayerCache::Mamba2(Mamba2Cache {
                conv_state: copy_persistent_tensor(&take(tensors)?)?,
                ssm_state: copy_persistent_tensor(&take(tensors)?)?,
            })),
            Some(LayerLayout::Inkling2(visits)) => {
                let mut restored = Vec::with_capacity(visits.len());
                for visit in visits {
                    let kv = match visit.kv {
                        Some(_) => Some(take_kv(tensors)?),
                        None => None,
                    };
                    let mut conv: [Option<Tensor>; 4] = [None, None, None, None];
                    for (slot, held) in conv.iter_mut().zip(visit.conv) {
                        if held {
                            *slot = Some(take(tensors)?);
                        }
                    }
                    restored.push((kv, conv));
                }
                Some(LayerCache::Inkling2(Box::new(
                    Inkling2Cache::import_tensors(position, restored)?,
                )))
            }
            Some(LayerLayout::Qwen4 { layers, ple_states }) => {
                let mut restored_layers = Vec::with_capacity(layers.len());
                for q_layer in layers {
                    match q_layer {
                        Qwen4DiskLayerLayout::DeltaNet { held: true } => {
                            restored_layers.push(Qwen4ExportedLayer::DeltaNet(Some((
                                take(tensors)?,
                                take(tensors)?,
                            ))));
                        }
                        Qwen4DiskLayerLayout::DeltaNet { held: false } => {
                            restored_layers.push(Qwen4ExportedLayer::DeltaNet(None));
                        }
                        Qwen4DiskLayerLayout::Qsa { held: Some(qsa) } => {
                            restored_layers
                                .push(Qwen4ExportedLayer::Qsa(Some(take_qsa(qsa, tensors)?)));
                        }
                        Qwen4DiskLayerLayout::Qsa { held: None } => {
                            restored_layers.push(Qwen4ExportedLayer::Qsa(None));
                        }
                    }
                }
                let mut restored_ple = Vec::with_capacity(ple_states.len());
                for ple in ple_states {
                    restored_ple.push(match ple {
                        Some(info) => {
                            let conv = info.has_conv.then(|| take(tensors)).transpose()?;
                            Some((conv, info.keep_prev))
                        }
                        None => None,
                    });
                }
                Some(LayerCache::Qwen4(Box::new(Qwen4Cache::import_tensors(
                    position,
                    tokens,
                    restored_layers,
                    restored_ple,
                    mrope_positions,
                )?)))
            }
            Some(LayerLayout::DeepSeek41) => {
                let compressed_rows = [
                    (take(tensors)?, take(tensors)?),
                    (take(tensors)?, take(tensors)?),
                    (take(tensors)?, take(tensors)?),
                    (take(tensors)?, take(tensors)?),
                ];
                let mut raw = Vec::with_capacity(40);
                for _ in 0..40 {
                    raw.push(take(tensors)?);
                }
                let mut take_pending = || -> Result<Option<(Tensor, Tensor)>> {
                    let pkv = take(tensors)?;
                    let pidx = take(tensors)?;
                    if pkv.elem_count() == 0 && pidx.elem_count() == 0 {
                        Ok(None)
                    } else {
                        Ok(Some((pkv, pidx)))
                    }
                };
                let pending = [take_pending()?, take_pending()?, take_pending()?];
                let hist_vals = take(tensors)?.to_vec1::<f32>()?;
                anyhow::ensure!(
                    hist_vals.len() == 3,
                    "invalid restored DeepSeek41 history length"
                );
                let mut history_tail = [0i32; 3];
                for (dst, &v) in history_tail.iter_mut().zip(&hist_vals) {
                    anyhow::ensure!(
                        v.is_finite()
                            && v.fract() == 0.0
                            && (0.0
                                ..=crate::architectures::deepseek41::engram::COMPRESSED_VOCAB_SIZE
                                    as f32)
                                .contains(&v),
                        "invalid restored DeepSeek41 history element {v}"
                    );
                    *dst = (v as i32) - 1;
                }
                Some(LayerCache::DeepSeek41(Box::new(
                    DeepSeek41Cache::import_tensors(
                        position,
                        raw,
                        compressed_rows,
                        pending,
                        history_tail,
                    )?,
                )))
            }
        });
    }
    let draft = match (&layout.draft, with_draft) {
        (Some(DraftLayout::DSpark { layers, f_rnn }), true) => {
            let layers = layers
                .iter()
                .map(|kv| kv.as_ref().map(|_| take_kv(tensors)).transpose())
                .collect::<Result<Vec<_>>>()?;
            let f_rnn = f_rnn.then(|| take(tensors)).transpose()?;
            Some(SpeculativeCache::DSpark(DSparkCache::import_tensors(
                position, layers, f_rnn,
            )?))
        }
        (Some(DraftLayout::DFlash2 { layers }), true) => {
            let layers = layers
                .iter()
                .map(|kv| kv.as_ref().map(|_| take_kv(tensors)).transpose())
                .collect::<Result<Vec<_>>>()?;
            Some(SpeculativeCache::DFlash2(DFlash2Cache::import_tensors(
                position, layers,
            )?))
        }
        (Some(DraftLayout::Qwen4Mtp { qsa, has_pending_h }), true) => {
            let qsa = qsa
                .as_ref()
                .map(|layout| take_qsa(layout, tensors))
                .transpose()?;
            let pending_h = has_pending_h.then(|| take(tensors)).transpose()?;
            Some(SpeculativeCache::Qwen4Mtp(Box::new(
                Qwen4MtpCache::import_tensors(position, qsa, pending_h, mrope_positions)?,
            )))
        }
        _ => None,
    };
    anyhow::ensure!(
        tensors.next().is_none(),
        "disk KV snapshot holds an unexpected tensor"
    );
    Ok((cache, draft))
}

// ===== Prefix digests and file names =====

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

const MROPE_POSITION_SENTINEL: [u8; 4] = [0xff, 0xff, 0xff, 0xfe];

/// Digests of a prompt's prefixes. The digest at `position` covers the scope,
/// the layout, the first `position` tokens, every image starting before
/// `position`, and any non-identity 3-axis M-RoPE coordinates before `position`.
struct Chain {
    digests: HashMap<usize, String>,
}

impl Chain {
    fn new(
        layout_id: &str,
        block_tokens: usize,
        scope: &str,
        tokens: &[u32],
        image_keys: &[ImageSpanKey],
        mrope_positions: Option<&MropePositionIds>,
        positions: impl IntoIterator<Item = usize>,
    ) -> Self {
        let positions: BTreeSet<usize> = positions
            .into_iter()
            .filter(|position| *position <= tokens.len())
            .collect();
        let mut sha = Sha256::new();
        sha.update(b"dinf-engine/kv-store\0");
        sha.update(FORMAT_VERSION.to_le_bytes());
        sha.update((block_tokens as u64).to_le_bytes());
        for part in [layout_id, scope] {
            sha.update((part.len() as u64).to_le_bytes());
            sha.update(part.as_bytes());
        }
        let mut bytes = Vec::new();
        let mut feed = |sha: &mut Sha256, range: std::ops::Range<usize>| {
            bytes.clear();
            let axes = mrope_positions
                .filter(|pos| pos.len() >= range.end)
                .map(MropePositionIds::axes);
            for (idx, token) in range.clone().zip(&tokens[range]) {
                bytes.extend_from_slice(&token.to_le_bytes());
                if let Some([temporal, height, width]) = axes {
                    let (t, h, w) = (temporal[idx], height[idx], width[idx]);
                    let expected = u32::try_from(idx).ok();
                    if expected != Some(t) || expected != Some(h) || expected != Some(w) {
                        bytes.extend_from_slice(&MROPE_POSITION_SENTINEL);
                        bytes.extend_from_slice(&(idx as u64).to_le_bytes());
                        bytes.extend_from_slice(&t.to_le_bytes());
                        bytes.extend_from_slice(&h.to_le_bytes());
                        bytes.extend_from_slice(&w.to_le_bytes());
                    }
                }
            }
            sha.update(&bytes);
        };
        let mut digests = HashMap::with_capacity(positions.len());
        let mut cursor = 0usize;
        let mut image = 0usize;
        for position in positions {
            while let Some(key) = image_keys.get(image)
                && key.start < position
            {
                let start = key.start.max(cursor);
                feed(&mut sha, cursor..start);
                cursor = start;
                sha.update([0xff; 4]);
                sha.update((key.start as u64).to_le_bytes());
                sha.update((key.len as u64).to_le_bytes());
                sha.update(key.digest);
                image += 1;
            }
            feed(&mut sha, cursor..position);
            cursor = position;
            digests.insert(position, hex(&sha.clone().finalize()[..16]));
        }
        Self { digests }
    }

    fn at(&self, position: usize) -> &str {
        self.digests.get(&position).map_or("", String::as_str)
    }
}

/// Where a checkpoint came from, which decides how long it is kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CheckpointKind {
    /// The end of a request's reusable prompt. Only the newest few are kept.
    Turn,
    /// The end of a prefix shared by many prompts, such as system and tools.
    Shared,
    /// A regular position passed while processing a long prompt.
    Grid,
}

impl CheckpointKind {
    fn tag(self) -> char {
        match self {
            CheckpointKind::Turn => 't',
            CheckpointKind::Shared => 's',
            CheckpointKind::Grid => 'g',
        }
    }

    fn from_tag(tag: &str) -> Option<Self> {
        match tag {
            "t" => Some(CheckpointKind::Turn),
            "s" => Some(CheckpointKind::Shared),
            "g" => Some(CheckpointKind::Grid),
            _ => None,
        }
    }

    fn rank(self) -> u8 {
        match self {
            CheckpointKind::Grid => 0,
            CheckpointKind::Turn => 1,
            CheckpointKind::Shared => 2,
        }
    }
}

fn block_name(index: usize, digest: &str) -> String {
    format!("blk_{index:07}_{digest}.bin")
}

fn checkpoint_stem(position: usize, kind: CheckpointKind, digest: &str) -> String {
    format!("ckp_{position:09}_{}_{digest}", kind.tag())
}

fn parse_block(name: &str) -> Option<usize> {
    let mut parts = name.strip_prefix("blk_")?.strip_suffix(".bin")?.split('_');
    let index = parts.next()?.parse().ok()?;
    (parts.next().is_some() && parts.next().is_none()).then_some(index)
}

struct StoredCheckpoint {
    position: usize,
    kind: CheckpointKind,
    digest: String,
    stem: String,
}

fn parse_checkpoint_stem(stem: &str) -> Option<StoredCheckpoint> {
    let mut parts = stem.strip_prefix("ckp_")?.split('_');
    let position = parts.next()?.parse().ok()?;
    let kind = CheckpointKind::from_tag(parts.next()?)?;
    let digest = parts.next()?.to_owned();
    parts.next().is_none().then(|| StoredCheckpoint {
        position,
        kind,
        digest,
        stem: stem.to_owned(),
    })
}

fn is_legacy_snapshot(name: &str) -> bool {
    name.starts_with("kv_")
        && [".bin", ".meta.json", ".bin.tmp", ".meta.json.tmp"]
            .iter()
            .any(|suffix| name.ends_with(suffix))
}

#[derive(Debug, Clone, Copy)]
struct FileInfo {
    size: u64,
    modified: SystemTime,
}

fn list_dir(dir: &Path) -> HashMap<String, FileInfo> {
    let mut files = HashMap::new();
    let Ok(entries) = fs::read_dir(dir) else {
        return files;
    };
    for entry in entries.flatten() {
        let (Ok(name), Ok(metadata)) = (entry.file_name().into_string(), entry.metadata()) else {
            continue;
        };
        if metadata.is_file() {
            files.insert(
                name,
                FileInfo {
                    size: metadata.len(),
                    modified: metadata.modified().unwrap_or(UNIX_EPOCH),
                },
            );
        }
    }
    files
}

/// File names only: the save and restore paths run on the inference thread
/// and a large store holds thousands of blocks.
fn list_names(dir: &Path) -> HashSet<String> {
    let Ok(entries) = fs::read_dir(dir) else {
        return HashSet::new();
    };
    entries
        .flatten()
        .filter_map(|entry| entry.file_name().into_string().ok())
        .collect()
}

/// Checkpoints in `names` with both of their files.
fn stored_checkpoints(names: &HashSet<String>) -> Vec<StoredCheckpoint> {
    names
        .iter()
        .filter_map(|name| parse_checkpoint_stem(name.strip_suffix(".json")?))
        .filter(|checkpoint| names.contains(&format!("{}.bin", checkpoint.stem)))
        .collect()
}

// ===== Manifest =====

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ManifestLayout {
    id: String,
    layout: Layout,
    row_bytes_per_token: u64,
    checkpoint_interval: usize,
    fixed_cache_allocation_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Manifest {
    version: u32,
    block_tokens: usize,
    layouts: Vec<ManifestLayout>,
}

impl Manifest {
    fn load(dir: &Path) -> Option<Self> {
        let raw = fs::read(dir.join(MANIFEST_FILE)).ok()?;
        let manifest: Manifest = serde_json::from_slice(&raw).ok()?;
        if manifest.version != FORMAT_VERSION
            || !(MIN_BLOCK_TOKENS..=MAX_BLOCK_TOKENS).contains(&manifest.block_tokens)
        {
            return None;
        }
        for record in &manifest.layouts {
            if record.checkpoint_interval == 0 {
                return None;
            }
            let row_bytes =
                record
                    .layout
                    .slots()
                    .rows(true)
                    .into_iter()
                    .try_fold(0u64, |acc, shape| {
                        if !manifest.block_tokens.is_multiple_of(shape.ratio) {
                            return None;
                        }
                        acc.checked_add(shape.checked_bytes_per_token()?)
                    })?;
            if row_bytes != record.row_bytes_per_token {
                return None;
            }
        }
        Some(manifest)
    }

    fn store(&self, dir: &Path) -> Result<()> {
        fs::create_dir_all(dir)?;
        let json = serde_json::to_vec(self)?;
        write_atomic(dir, MANIFEST_FILE, |writer| Ok(writer.write_all(&json)?))
    }
}

fn block_tokens_for(row_bytes_per_token: u64) -> usize {
    let tokens = (TARGET_BLOCK_BYTES / row_bytes_per_token.max(1)).max(1);
    // Round down to a power of two so checkpoint intervals are whole blocks.
    let tokens = 1usize << tokens.ilog2();
    tokens.clamp(MIN_BLOCK_TOKENS, MAX_BLOCK_TOKENS)
}

fn checkpoint_interval_for(row_bytes_per_token: u64, fixed_bytes: u64) -> usize {
    // Pure-attention layouts need no checkpoints; only flush incremental blocks
    // coarsely during long prefills so we avoid per-4K directory scans and
    // O(N^2) prefix re-hashing.
    if fixed_bytes == 0 {
        return 16_384;
    }
    let tokens = fixed_bytes.saturating_mul(10) / row_bytes_per_token.max(1).saturating_mul(3);
    let tokens = usize::try_from(tokens)
        .unwrap_or(MAX_CHECKPOINT_INTERVAL)
        .clamp(MIN_CHECKPOINT_INTERVAL, MAX_CHECKPOINT_INTERVAL);
    // The nearest power of two, so every checkpoint lands on a block boundary.
    let above = tokens.next_power_of_two();
    if tokens < above / 4 * 3 {
        above / 2
    } else {
        above
    }
}

fn intervals() -> &'static Mutex<HashMap<(PathBuf, bool), usize>> {
    static INTERVALS: OnceLock<Mutex<HashMap<(PathBuf, bool), usize>>> = OnceLock::new();
    INTERVALS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// How many tokens apart checkpoints are taken while a prompt is processed.
pub(crate) fn checkpoint_interval(dir: &Path, has_draft: bool) -> usize {
    let key = (dir.to_path_buf(), has_draft);
    if let Some(interval) = intervals().lock().unwrap().get(&key) {
        return *interval;
    }
    let Some(interval) = Manifest::load(dir).and_then(|manifest| {
        manifest
            .layouts
            .iter()
            .rev()
            .find(|l| l.layout.draft.is_some() == has_draft)
            .map(|l| l.checkpoint_interval)
    }) else {
        // Nothing has been saved for this layout mode yet, so the size of its
        // fixed state is unknown. Stop at the first chance: that save records
        // this layout's own spacing, which applies from then on.
        return MIN_CHECKPOINT_INTERVAL;
    };
    intervals().lock().unwrap().insert(key, interval);
    interval
}

// ===== Tensor bytes =====

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TensorDesc {
    dtype: String,
    shape: Vec<usize>,
    offset: u64,
    byte_len: u64,
}

/// A private CPU copy holding only the tensor's own elements.
fn cpu_copy(tensor: &Tensor) -> Result<Tensor> {
    if tensor.elem_count() == 0 {
        return Tensor::zeros(tensor.dims(), tensor.dtype(), &Device::Cpu).map_err(Into::into);
    }
    // A view of a large device buffer would otherwise be read back whole, and
    // a CPU tensor would share storage that the live cache may later rewrite
    // while the writer thread is still reading it.
    let compact = if tensor.is_contiguous() && !tensor.device().is_cpu() {
        tensor.clone()
    } else {
        tensor.force_contiguous()?
    };
    Ok(compact.to_device(&Device::Cpu)?)
}

fn tensor_bytes(tensor: &Tensor) -> u64 {
    (tensor.elem_count() * tensor.dtype().size_in_bytes()) as u64
}

fn with_f16<R>(tensor: &Tensor, read: impl FnOnce(&[f16]) -> R) -> Result<R> {
    let (storage, layout) = tensor.storage_and_layout();
    let candle_core::Storage::Cpu(candle_core::CpuStorage::F16(values)) = &*storage else {
        anyhow::bail!("KV rows must be f16 on the CPU");
    };
    let (start, end) = layout
        .contiguous_offsets()
        .context("KV rows must be contiguous")?;
    Ok(read(&values[start..end]))
}

fn write_f16(
    writer: &mut impl Write,
    values: &[f16],
    scratch: &mut Vec<u8>,
    crc: &mut Crc32Hasher,
) -> Result<()> {
    for chunk in values.chunks(1 << 16) {
        scratch.clear();
        for value in chunk {
            scratch.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        crc.update(scratch);
        writer.write_all(scratch)?;
    }
    Ok(())
}

fn with_f32<R>(tensor: &Tensor, read: impl FnOnce(&[f32]) -> R) -> Result<R> {
    let (storage, layout) = tensor.storage_and_layout();
    let candle_core::Storage::Cpu(candle_core::CpuStorage::F32(values)) = &*storage else {
        anyhow::bail!("KV rows must be f32 on the CPU");
    };
    let (start, end) = layout
        .contiguous_offsets()
        .context("KV rows must be contiguous")?;
    Ok(read(&values[start..end]))
}

fn write_f32(
    writer: &mut impl Write,
    values: &[f32],
    scratch: &mut Vec<u8>,
    crc: &mut Crc32Hasher,
) -> Result<()> {
    for chunk in values.chunks(1 << 15) {
        scratch.clear();
        for value in chunk {
            scratch.extend_from_slice(&value.to_le_bytes());
        }
        crc.update(scratch);
        writer.write_all(scratch)?;
    }
    Ok(())
}

fn encode_tensor(tensor: &Tensor, writer: &mut impl Write, offset: &mut u64) -> Result<TensorDesc> {
    let shape = tensor.dims().to_vec();
    let elems = tensor.elem_count();
    let (dtype, bytes) = match tensor.dtype() {
        DType::F16 => {
            let mut bytes = Vec::with_capacity(elems * 2);
            if elems > 0 {
                for value in tensor.flatten_all()?.to_vec1::<f16>()? {
                    bytes.extend_from_slice(&value.to_bits().to_le_bytes());
                }
            }
            ("f16", bytes)
        }
        DType::BF16 => {
            let mut bytes = Vec::with_capacity(elems * 2);
            if elems > 0 {
                for value in tensor.flatten_all()?.to_vec1::<half::bf16>()? {
                    bytes.extend_from_slice(&value.to_bits().to_le_bytes());
                }
            }
            ("bf16", bytes)
        }
        DType::F32 => {
            let mut bytes = Vec::with_capacity(elems * 4);
            if elems > 0 {
                for value in tensor.flatten_all()?.to_vec1::<f32>()? {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
            ("f32", bytes)
        }
        other => anyhow::bail!("unsupported disk KV cache tensor dtype: {other:?}"),
    };
    writer.write_all(&bytes)?;
    let desc = TensorDesc {
        dtype: dtype.to_owned(),
        shape,
        offset: *offset,
        byte_len: bytes.len() as u64,
    };
    *offset += desc.byte_len;
    Ok(desc)
}

fn blob_range(blob: &[u8], offset: u64, len: u64) -> Result<&[u8]> {
    let start = usize::try_from(offset).context("tensor offset overflow")?;
    let len = usize::try_from(len).context("tensor length overflow")?;
    start
        .checked_add(len)
        .and_then(|end| blob.get(start..end))
        .context("disk KV cache checkpoint is truncated")
}

fn decode_tensor(blob: &[u8], desc: &TensorDesc, device: &Device) -> Result<Tensor> {
    let bytes = blob_range(blob, desc.offset, desc.byte_len)?;
    let elements = desc
        .shape
        .iter()
        .try_fold(1usize, |count, dim| count.checked_mul(*dim))
        .context("tensor shape overflow")?;
    let shape = desc.shape.as_slice();
    if elements == 0 {
        anyhow::ensure!(
            bytes.is_empty(),
            "empty disk KV tensor has non-zero payload"
        );
        let dtype = match desc.dtype.as_str() {
            "f16" => DType::F16,
            "bf16" => DType::BF16,
            "f32" => DType::F32,
            other => anyhow::bail!("unsupported disk KV cache tensor dtype: {other}"),
        };
        return Tensor::zeros(shape, dtype, &Device::Cpu).map_err(Into::into);
    }
    let pairs = || bytes.chunks_exact(2).map(|pair| [pair[0], pair[1]]);
    match desc.dtype.as_str() {
        "f16" => {
            let expected = elements
                .checked_mul(2)
                .context("f16 byte length overflow")?;
            anyhow::ensure!(bytes.len() == expected, "invalid f16 byte length");
            let values = pairs()
                .map(|pair| f16::from_bits(u16::from_le_bytes(pair)))
                .collect();
            Ok(Tensor::from_vec::<_, f16>(values, shape, device)?)
        }
        "bf16" => {
            let expected = elements
                .checked_mul(2)
                .context("bf16 byte length overflow")?;
            anyhow::ensure!(bytes.len() == expected, "invalid bf16 byte length");
            let values = pairs()
                .map(|pair| half::bf16::from_bits(u16::from_le_bytes(pair)))
                .collect();
            Ok(Tensor::from_vec::<_, half::bf16>(values, shape, device)?)
        }
        "f32" => {
            let expected = elements
                .checked_mul(4)
                .context("f32 byte length overflow")?;
            anyhow::ensure!(bytes.len() == expected, "invalid f32 byte length");
            let values = bytes
                .chunks_exact(4)
                .map(|quad| f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]))
                .collect();
            Ok(Tensor::from_vec::<_, f32>(values, shape, device)?)
        }
        other => anyhow::bail!("unsupported disk KV cache tensor dtype: {other}"),
    }
}

// ===== Writer thread =====

type Job = Box<dyn FnOnce() + Send>;

static PENDING_WRITE_BYTES: AtomicU64 = AtomicU64::new(0);

/// Files a queued save will write, so the next save does not write them again.
fn in_flight() -> &'static Mutex<HashSet<PathBuf>> {
    static FILES: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();
    FILES.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Coordinates foreground snapshot restores (shared read guards) against
/// background pruning, superseded-checkpoint deletion, and scope purges
/// (exclusive write guards), so active `load_snapshot_inner` / `RowStream`
/// readers never see blocks or checkpoints unlinked mid-restore.
fn restore_gc_lock() -> &'static RwLock<()> {
    static LOCK: OnceLock<RwLock<()>> = OnceLock::new();
    LOCK.get_or_init(|| RwLock::new(()))
}

static WRITER: OnceLock<Option<mpsc::Sender<Job>>> = OnceLock::new();

/// One thread writes, deletes and re-dates files, in the order requested.
fn writer() -> Option<&'static mpsc::Sender<Job>> {
    WRITER
        .get_or_init(|| {
            let (sender, receiver) = mpsc::channel::<Job>();
            std::thread::Builder::new()
                .name("dinf-kv-disk-save".into())
                .spawn(move || {
                    for job in receiver {
                        job();
                    }
                })
                .map_err(|error| {
                    tracing::warn!(%error, "Could not spawn disk KV cache writer thread");
                })
                .ok()
                .map(|_| sender)
        })
        .as_ref()
}

fn submit(job: impl FnOnce() + Send + 'static) -> bool {
    writer().is_some_and(|sender| sender.send(Box::new(job)).is_ok())
}

/// Monotonic revision bumped whenever disk checkpoints are written, superseded,
/// or pruned. Workers fold this into heartbeat revisions so background writes
/// wake the coordinator promptly.
pub fn disk_kv_cache_store_revision() -> u64 {
    store_revision()
}

/// Block until all previously queued disk KV cache writes have finished.
/// Does not spawn a background thread if no disk writes were ever queued.
pub fn flush_disk_kv_cache() {
    let Some(Some(sender)) = WRITER.get() else {
        return;
    };
    let (done, wait) = mpsc::channel();
    if sender
        .send(Box::new(move || {
            let _ = done.send(());
        }))
        .is_ok()
    {
        let _ = wait.recv();
    }
}

#[cfg(test)]
fn wait_for_writes() {
    flush_disk_kv_cache();
}

// ===== Save =====

/// A caller-supplied name for one prefix of a stored prompt and the number of
/// tokens that prefix covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub(crate) struct StoredPrefixTag {
    pub(crate) tag: u64,
    pub(crate) tokens: usize,
}

/// A live state to persist, positioned right after `tokens`.
pub(crate) struct SnapshotSource<'a> {
    pub(crate) scope: &'a str,
    pub(crate) draft: bool,
    pub(crate) tokens: &'a [u32],
    pub(crate) image_keys: &'a [ImageSpanKey],
    pub(crate) mrope_positions: Option<&'a MropePositionIds>,
    pub(crate) mrope_decode_delta: Option<i64>,
    pub(crate) cache: &'a [Option<LayerCache>],
    pub(crate) speculative: Option<&'a SpeculativeCache>,
    /// Per-layer (or per-Inkling2-visit) sliding-window flags; sliding layers
    /// are always stored as fixed checkpoint state so layout IDs never flip
    /// across the window boundary.
    pub(crate) sliding_layers: &'a [bool],
    /// Per-draft-layer sliding-window flags.
    pub(crate) sliding_draft_layers: &'a [bool],
    /// Names for prefixes of `tokens`, kept with a checkpoint written here.
    pub(crate) prefix_tags: &'a [StoredPrefixTag],
    pub(crate) logits: Option<&'a Tensor>,
    pub(crate) has_embedded_prompt: bool,
    pub(crate) fixed_cache_allocation_tokens: usize,
    pub(crate) kind: CheckpointKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CheckpointMeta {
    version: u32,
    layout: String,
    position: usize,
    has_embedded_prompt: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    mrope_decode_delta: Option<i64>,
    fixed_cache_allocation_tokens: usize,
    /// Tensors that do not grow with the prompt, in stored order.
    fixed: Vec<TensorDesc>,
    /// Rows after the last whole block, for every row tensor in stored order.
    tail_tokens: usize,
    tail_offset: u64,
    logits: Option<TensorDesc>,
    bin_bytes: u64,
    #[serde(default)]
    bin_crc32: u32,
    saved_at_unix_secs: u64,
    /// The scope the state was saved under, persisted on every checkpoint so
    /// scope purges remove untagged checkpoints as well as tagged ones.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scope: Option<String>,
    /// Caller-supplied names for prefixes of the stored prompt.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    prefix_tags: Vec<StoredPrefixTag>,
    /// First and last row-block filenames required to restore this checkpoint,
    /// kept alongside `blocks` for compatibility with older v4 metadata.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    first_block: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_block: Option<String>,
    /// All row-block filenames (`blk_0`..`blk_{whole_blocks-1}`) required to
    /// restore this checkpoint. Used to detect missing middle blocks during
    /// save, prune, inventory scans, and full scope purges.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    blocks: Vec<String>,
}

impl CheckpointMeta {
    fn required_blocks(&self) -> Vec<&str> {
        if !self.blocks.is_empty() {
            return self.blocks.iter().map(String::as_str).collect();
        }
        let mut out = Vec::new();
        if let Some(first) = self.first_block.as_deref() {
            out.push(first);
        }
        if let Some(last) = self.last_block.as_deref()
            && !out.contains(&last)
        {
            out.push(last);
        }
        out
    }
}

/// A contiguous range of rows copied to the CPU, one tensor per row slot.
struct RowRun {
    start: usize,
    tokens: usize,
    tensors: Vec<Tensor>,
}

struct CheckpointWrite {
    stem: String,
    meta: CheckpointMeta,
    fixed: Vec<Tensor>,
    logits: Option<Tensor>,
}

struct SaveJob {
    dir: PathBuf,
    max_bytes: u64,
    block_tokens: usize,
    shapes: Vec<RowShape>,
    runs: Vec<RowRun>,
    /// Missing blocks as `(index, file name)`.
    blocks: Vec<(usize, String)>,
    checkpoint: Option<CheckpointWrite>,
    /// Older checkpoints this save replaces.
    superseded: Vec<String>,
    /// Every file of this prompt's chain, re-dated together.
    chain: Vec<String>,
    position: usize,
    kind: CheckpointKind,
    extract: Duration,
}

static NEXT_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_temp_path(dir: &Path, name: &str) -> PathBuf {
    let pid = std::process::id();
    let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    dir.join(format!("{name}.{pid}.{seq}.tmp"))
}

fn write_atomic(
    dir: &Path,
    name: &str,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
) -> Result<()> {
    let tmp = unique_temp_path(dir, name);
    let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, File::create(&tmp)?);
    let written = write(&mut writer).and_then(|()| {
        writer.flush()?;
        writer.get_ref().sync_all()?;
        Ok(())
    });
    drop(writer);
    if let Err(error) = written {
        let _ = fs::remove_file(&tmp);
        return Err(error);
    }
    if let Err(error) = fs::rename(&tmp, dir.join(name)) {
        let _ = fs::remove_file(&tmp);
        return Err(error.into());
    }
    Ok(())
}

fn write_rows(
    writer: &mut impl Write,
    runs: &[RowRun],
    shapes: &[RowShape],
    start: usize,
    tokens: usize,
    scratch: &mut Vec<u8>,
) -> Result<Vec<u32>> {
    let run = runs
        .iter()
        .find(|run| run.start <= start && start + tokens <= run.start + run.tokens)
        .context("KV rows for this block were not copied")?;
    let mut slot_crcs = Vec::with_capacity(shapes.len());
    for (shape, tensor) in shapes.iter().zip(&run.tensors) {
        let run_row_start = run.start / shape.ratio;
        let run_rows = (run.start + run.tokens) / shape.ratio - run_row_start;
        let slice_row_start = start / shape.ratio;
        let slice_rows = (start + tokens) / shape.ratio - slice_row_start;
        if slice_rows == 0 {
            slot_crcs.push(0);
            continue;
        }
        let head_len = run_rows * shape.head_dim;
        let row_offset = slice_row_start - run_row_start;
        let slot_crc = match shape.dtype {
            RowDType::F16 => with_f16(tensor, |values| -> Result<u32> {
                anyhow::ensure!(
                    values.len() == shape.heads * head_len,
                    "KV rows have an unexpected size"
                );
                let mut crc = Crc32Hasher::new();
                for head in 0..shape.heads {
                    let from = head * head_len + row_offset * shape.head_dim;
                    write_f16(
                        writer,
                        &values[from..from + slice_rows * shape.head_dim],
                        scratch,
                        &mut crc,
                    )?;
                }
                Ok(crc.finalize())
            })??,
            RowDType::F32 => with_f32(tensor, |values| -> Result<u32> {
                anyhow::ensure!(
                    values.len() == shape.heads * head_len,
                    "KV rows have an unexpected size"
                );
                let mut crc = Crc32Hasher::new();
                for head in 0..shape.heads {
                    let from = head * head_len + row_offset * shape.head_dim;
                    write_f32(
                        writer,
                        &values[from..from + slice_rows * shape.head_dim],
                        scratch,
                        &mut crc,
                    )?;
                }
                Ok(crc.finalize())
            })??,
        };
        slot_crcs.push(slot_crc);
    }
    Ok(slot_crcs)
}

fn set_modified(dir: &Path, names: &[String], time: SystemTime) {
    for name in names {
        if let Ok(file) = File::options().write(true).open(dir.join(name)) {
            let _ = file.set_modified(time);
        }
    }
}

impl SaveJob {
    fn file_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.blocks.iter().map(|(_, name)| name.clone()).collect();
        if let Some(checkpoint) = &self.checkpoint {
            names.push(format!("{}.bin", checkpoint.stem));
            names.push(format!("{}.json", checkpoint.stem));
        }
        names
    }

    fn write(&mut self) -> Result<(u64, u64, bool)> {
        fs::create_dir_all(&self.dir)?;
        let mut scratch = Vec::new();
        let mut block_bytes = 0u64;
        for (index, name) in &self.blocks {
            write_atomic(&self.dir, name, |writer| {
                let slot_crcs = write_rows(
                    writer,
                    &self.runs,
                    &self.shapes,
                    index * self.block_tokens,
                    self.block_tokens,
                    &mut scratch,
                )?;
                write_block_trailer(writer, &slot_crcs)
            })?;
            block_bytes += self.shapes.iter().map(|s| s.bytes_per_token()).sum::<u64>()
                * self.block_tokens as u64
                + block_trailer_bytes(self.shapes.len());
        }
        let mut checkpoint_bytes = 0u64;
        let mut wrote_checkpoint = false;
        if let Some(checkpoint) = &mut self.checkpoint {
            let meta = &mut checkpoint.meta;
            // Verify every prerequisite block exists on disk before writing the
            // checkpoint so an earlier failed SaveJob can never leave a
            // checkpoint stranded with missing middle blocks.
            let missing_block = meta
                .required_blocks()
                .into_iter()
                .find(|block| !self.dir.join(block).is_file())
                .map(str::to_owned);
            if let Some(missing) = missing_block {
                tracing::warn!(
                    tokens = self.position,
                    missing_block = %missing,
                    "Skipped writing disk KV checkpoint: prerequisite block missing on disk"
                );
            } else {
                let mut offset = 0u64;
                let mut bin_crc32 = 0u32;
                write_atomic(&self.dir, &format!("{}.bin", checkpoint.stem), |writer| {
                    let mut crc_writer = CrcWriter::new(writer);
                    for tensor in &checkpoint.fixed {
                        meta.fixed
                            .push(encode_tensor(tensor, &mut crc_writer, &mut offset)?);
                    }
                    meta.tail_offset = offset;
                    if meta.tail_tokens > 0 {
                        write_rows(
                            &mut crc_writer,
                            &self.runs,
                            &self.shapes,
                            meta.position - meta.tail_tokens,
                            meta.tail_tokens,
                            &mut scratch,
                        )?;
                        offset += self
                            .shapes
                            .iter()
                            .map(|s| s.bytes_for_tokens(meta.tail_tokens) as u64)
                            .sum::<u64>();
                    }
                    if let Some(logits) = &checkpoint.logits {
                        meta.logits = Some(encode_tensor(logits, &mut crc_writer, &mut offset)?);
                    }
                    bin_crc32 = crc_writer.finalize();
                    Ok(())
                })?;
                meta.bin_bytes = offset;
                meta.bin_crc32 = bin_crc32;
                checkpoint_bytes = offset;
                let json = serde_json::to_vec(meta)?;
                // The description is written last: a checkpoint without one is ignored.
                write_atomic(&self.dir, &format!("{}.json", checkpoint.stem), |writer| {
                    Ok(writer.write_all(&json)?)
                })?;
                wrote_checkpoint = true;
            }
        }
        if wrote_checkpoint && !self.superseded.is_empty() {
            let _gc_guard = restore_gc_lock().write().unwrap_or_else(|e| e.into_inner());
            for stem in &self.superseded {
                let _ = fs::remove_file(self.dir.join(format!("{stem}.json")));
                let _ = fs::remove_file(self.dir.join(format!("{stem}.bin")));
            }
        }
        Ok((block_bytes, checkpoint_bytes, wrote_checkpoint))
    }

    fn run(mut self, pending_bytes: u64) {
        let started = Instant::now();
        let result = self.write();
        let names = self.file_names();
        {
            let mut files = in_flight().lock().unwrap();
            for name in &names {
                files.remove(&self.dir.join(name));
            }
        }
        PENDING_WRITE_BYTES.fetch_sub(pending_bytes, Ordering::Relaxed);
        match result {
            Ok((block_bytes, checkpoint_bytes, wrote_checkpoint)) => {
                if wrote_checkpoint {
                    STORE_REVISION.fetch_add(1, Ordering::Relaxed);
                }
                // One date for the whole chain: pruning removes the oldest
                // files first and, among equals, those furthest into a prompt.
                self.chain.extend(names);
                set_modified(&self.dir, &self.chain, SystemTime::now());
                let managed_root =
                    cache_root().filter(|root| self.dir.parent() == Some(root.as_path()));
                if let Some(root) = managed_root {
                    prune_root(&root, self.max_bytes, Some((&self.dir, self.block_tokens)));
                } else {
                    prune(&self.dir, self.max_bytes, self.block_tokens);
                }
                tracing::info!(
                    tokens = self.position,
                    kind = ?self.kind,
                    new_blocks = self.blocks.len(),
                    block_mb = block_bytes / (1024 * 1024),
                    checkpoint_mb = checkpoint_bytes / (1024 * 1024),
                    copy_ms = self.extract.as_millis() as u64,
                    save_ms = started.elapsed().as_millis() as u64,
                    "Saved KV snapshot to disk"
                );
            }
            Err(error) => {
                {
                    let _gc_guard = restore_gc_lock().write().unwrap_or_else(|e| e.into_inner());
                    for name in &names {
                        let _ = fs::remove_file(self.dir.join(name));
                    }
                }
                tracing::warn!(%error, "Failed to persist KV snapshot to disk");
            }
        }
    }
}

/// Persists what `source` adds to the store: the blocks not yet on disk and,
/// when due, a checkpoint at its position. Copies the needed tensors to the
/// CPU before returning; a background thread writes the files.
pub(crate) fn save_snapshot(dir: &Path, max_bytes: u64, source: SnapshotSource<'_>) -> Result<()> {
    let started = Instant::now();
    let position = source.tokens.len();
    if max_bytes == 0 || position == 0 || !source.cache.iter().flatten().all(supports_layer) {
        return Ok(());
    }
    if let Some(mrope) = source.mrope_positions {
        anyhow::ensure!(
            mrope.len() == position,
            "disk KV cache M-RoPE schedule length {} != token count {position}",
            mrope.len()
        );
    }
    anyhow::ensure!(
        !source
            .image_keys
            .iter()
            .any(|key| key.start < position && position < key.start.saturating_add(key.len)),
        "disk KV cache snapshot at {position} ends inside an image span"
    );
    let draft = source.speculative.filter(|_| source.draft);
    let (layout, tensors) = collect(
        source.cache,
        draft,
        position,
        source.sliding_layers,
        source.sliding_draft_layers,
    )?;
    let slots = layout.slots();
    anyhow::ensure!(
        slots.all.len() == tensors.len(),
        "disk KV snapshot layout does not match its tensors"
    );
    let shapes = slots.rows(true);
    let row_bytes: u64 = shapes.iter().map(|shape| shape.bytes_per_token()).sum();
    if row_bytes == 0 {
        // Nothing grows with the prompt, so there is nothing to append.
        return Ok(());
    }
    let (mut rows, mut fixed) = (Vec::new(), Vec::new());
    for (slot, tensor) in slots.all.iter().zip(tensors) {
        match slot {
            Slot::Rows(_) => rows.push(tensor),
            Slot::Fixed => fixed.push(tensor),
        }
    }
    let fixed_bytes: u64 = fixed.iter().map(tensor_bytes).sum();
    let layout_id = layout.id()?;

    let (block_tokens, interval) = {
        let _guard = lock_manifest(dir)?;
        let mut manifest = Manifest::load(dir).unwrap_or_else(|| Manifest {
            version: FORMAT_VERSION,
            block_tokens: block_tokens_for(row_bytes),
            layouts: Vec::new(),
        });
        let interval = match manifest.layouts.iter().find(|known| known.id == layout_id) {
            Some(known) => known.checkpoint_interval,
            None => {
                if manifest.layouts.len() >= MAX_LAYOUTS {
                    // Evict layouts that no longer have live checkpoints on
                    // disk; if all slots are still occupied, retire the oldest
                    // layout so future saves never stall permanently.
                    let referenced: HashSet<String> = stored_checkpoints(&list_names(dir))
                        .into_iter()
                        .filter_map(|checkpoint| {
                            let raw =
                                fs::read(dir.join(format!("{}.json", checkpoint.stem))).ok()?;
                            let meta = serde_json::from_slice::<CheckpointMeta>(&raw).ok()?;
                            Some(meta.layout)
                        })
                        .collect();
                    manifest
                        .layouts
                        .retain(|known| referenced.contains(&known.id));
                    if manifest.layouts.len() >= MAX_LAYOUTS {
                        let drop_count = manifest.layouts.len() - (MAX_LAYOUTS - 1);
                        manifest.layouts.drain(..drop_count);
                    }
                }
                let has_draft = layout.draft.is_some();
                let interval = checkpoint_interval_for(row_bytes, fixed_bytes);
                manifest.layouts.push(ManifestLayout {
                    id: layout_id.clone(),
                    layout,
                    row_bytes_per_token: row_bytes,
                    checkpoint_interval: interval,
                    fixed_cache_allocation_tokens: source.fixed_cache_allocation_tokens,
                });
                manifest.store(dir)?;
                intervals()
                    .lock()
                    .unwrap()
                    .insert((dir.to_path_buf(), has_draft), interval);
                interval
            }
        };
        (manifest.block_tokens, interval)
    };
    let block_bytes = block_tokens as u64 * row_bytes + block_trailer_bytes(shapes.len());
    let whole_blocks = position / block_tokens;
    let tail_tokens = position % block_tokens;

    let on_disk_listing = list_names(dir);
    let mut listing = on_disk_listing.clone();
    for path in in_flight().lock().unwrap().iter() {
        if path.parent() == Some(dir)
            && let Some(name) = path.file_name().and_then(|name| name.to_str())
        {
            listing.insert(name.to_owned());
        }
    }
    let stored: Vec<StoredCheckpoint> = stored_checkpoints(&listing)
        .into_iter()
        .filter(|checkpoint| checkpoint.position <= position)
        .collect();
    let chain = Chain::new(
        &layout_id,
        block_tokens,
        source.scope,
        source.tokens,
        source.image_keys,
        source.mrope_positions,
        (1..=whole_blocks)
            .map(|block| block * block_tokens)
            .chain(stored.iter().map(|checkpoint| checkpoint.position))
            .chain([position]),
    );
    let mut chain_files = Vec::new();
    let mut missing = Vec::new();
    for index in 0..whole_blocks {
        let name = block_name(index, chain.at((index + 1) * block_tokens));
        if listing.contains(&name) {
            chain_files.push(name);
        } else {
            missing.push((index, name));
        }
    }
    let on_chain: Vec<&StoredCheckpoint> = stored
        .iter()
        .filter(|checkpoint| chain.at(checkpoint.position) == checkpoint.digest)
        .collect();
    for checkpoint in &on_chain {
        chain_files.push(format!("{}.json", checkpoint.stem));
        chain_files.push(format!("{}.bin", checkpoint.stem));
    }

    let logits = source
        .logits
        .filter(|_| source.kind != CheckpointKind::Grid);
    let mut prefix_tags: Vec<StoredPrefixTag> = source
        .prefix_tags
        .iter()
        .copied()
        .filter(|tag| tag.tokens > 0 && tag.tokens <= position)
        .collect();
    let tail_bytes: u64 = shapes
        .iter()
        .map(|s| s.bytes_for_tokens(tail_tokens) as u64)
        .sum();
    let checkpoint_bytes = fixed_bytes + tail_bytes + logits.map_or(0, tensor_bytes);
    let same_position: Vec<(&StoredCheckpoint, Option<CheckpointMeta>)> = on_chain
        .iter()
        .copied()
        .filter(|checkpoint| checkpoint.position == position)
        .map(|checkpoint| {
            let meta = if on_disk_listing.contains(&format!("{}.json", checkpoint.stem)) {
                read_checkpoint_meta(dir, checkpoint, &layout_id, block_tokens)
            } else {
                None
            };
            (checkpoint, meta)
        })
        .collect();
    let already_satisfied = same_position.iter().any(|(checkpoint, meta)| {
        if checkpoint.kind.rank() < source.kind.rank() {
            return false;
        }
        match meta {
            Some(meta) => {
                if logits.is_some() && meta.logits.is_none() {
                    return false;
                }
                if meta.mrope_decode_delta != source.mrope_decode_delta {
                    return false;
                }
                if !prefix_tags.is_empty()
                    && (meta.scope.as_deref() != Some(source.scope)
                        || !prefix_tags.iter().all(|tag| meta.prefix_tags.contains(tag)))
                {
                    return false;
                }
                true
            }
            None => {
                let in_flight_only =
                    !on_disk_listing.contains(&format!("{}.json", checkpoint.stem));
                in_flight_only && logits.is_none() && prefix_tags.is_empty()
            }
        }
    });
    let nearest_turn = on_chain
        .iter()
        .filter(|checkpoint| {
            checkpoint.kind == CheckpointKind::Turn && checkpoint.position < position
        })
        .map(|checkpoint| checkpoint.position)
        .max();
    // A prompt larger than the whole store keeps only the part that fits.
    // Anything further would be pruned right after it was written.
    let held_checkpoint_count = on_chain
        .iter()
        .filter(|checkpoint| {
            !(checkpoint.position == position && checkpoint.kind.rank() <= source.kind.rank())
        })
        .count();
    let held_checkpoint_bytes = held_checkpoint_count as u64 * fixed_bytes;
    let room_blocks = max_bytes.saturating_sub(held_checkpoint_bytes) / block_bytes;
    missing.retain(|(index, _)| (*index as u64) < room_blocks);
    let fits = (whole_blocks as u64 * block_bytes)
        .saturating_add(held_checkpoint_bytes)
        .saturating_add(checkpoint_bytes)
        <= max_bytes;
    let write_checkpoint = fits
        && !already_satisfied
        && match source.kind {
            // Rows alone can be resumed at any block; only fixed state needs these.
            CheckpointKind::Grid => fixed_bytes > 0,
            CheckpointKind::Shared => true,
            CheckpointKind::Turn => {
                checkpoint_bytes <= SMALL_CHECKPOINT_BYTES
                    || nearest_turn.is_none_or(|prev| position - prev >= interval / 8)
            }
        };
    if missing.is_empty() && !write_checkpoint {
        return Ok(());
    }
    let new_bytes = missing.len() as u64 * block_bytes
        + if write_checkpoint {
            checkpoint_bytes
        } else {
            0
        };
    if PENDING_WRITE_BYTES.load(Ordering::Relaxed) + new_bytes > MAX_PENDING_WRITE_BYTES {
        tracing::warn!(
            tokens = position,
            "Skipped a disk KV snapshot: earlier ones are still being written"
        );
        return Ok(());
    }

    // Copy each run of missing rows once, joined with the tail when adjacent.
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for (index, _) in &missing {
        let (start, end) = (index * block_tokens, (index + 1) * block_tokens);
        match ranges.last_mut() {
            Some(last) if last.1 == start => last.1 = end,
            _ => ranges.push((start, end)),
        }
    }
    if write_checkpoint && tail_tokens > 0 {
        let start = whole_blocks * block_tokens;
        match ranges.last_mut() {
            Some(last) if last.1 == start => last.1 = position,
            _ => ranges.push((start, position)),
        }
    }
    let runs = ranges
        .into_iter()
        .map(|(start, end)| {
            let tensors = rows
                .iter()
                .zip(&shapes)
                .map(|(tensor, shape)| {
                    let row_start = start / shape.ratio;
                    let row_end = end / shape.ratio;
                    let row_count = row_end - row_start;
                    if row_count == 0 {
                        Ok(Tensor::zeros(
                            (1, shape.heads, 0, shape.head_dim),
                            shape.dtype.candle_dtype(),
                            &Device::Cpu,
                        )?)
                    } else {
                        cpu_copy(&tensor.narrow(2, row_start, row_count)?)
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(RowRun {
                start,
                tokens: end - start,
                tensors,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let mut superseded = Vec::new();
    let checkpoint = if write_checkpoint {
        // Preserve previously recorded same-scope tags when upgrading or
        // refreshing a checkpoint at `position`, and retire strictly weaker
        // checkpoints at `position` unless they hold logits this write lacks.
        for (existing, meta) in &same_position {
            if let Some(meta) = meta
                && meta.scope.as_deref() == Some(source.scope)
            {
                for tag in &meta.prefix_tags {
                    if tag.tokens > 0 && tag.tokens <= position && !prefix_tags.contains(tag) {
                        prefix_tags.push(*tag);
                    }
                }
            }
            if existing.kind.rank() < source.kind.rank() {
                let existing_has_needed_logits =
                    logits.is_none() && meta.as_ref().is_some_and(|m| m.logits.is_some());
                if !existing_has_needed_logits {
                    superseded.push(existing.stem.clone());
                }
            }
        }
        if source.kind == CheckpointKind::Turn {
            let mut turns: Vec<&&StoredCheckpoint> = on_chain
                .iter()
                .filter(|checkpoint| {
                    checkpoint.kind == CheckpointKind::Turn && checkpoint.position != position
                })
                .collect();
            turns.sort_by_key(|checkpoint| std::cmp::Reverse(checkpoint.position));
            superseded.extend(
                turns
                    .into_iter()
                    .skip(TURN_CHECKPOINTS_KEPT - 1)
                    .map(|checkpoint| checkpoint.stem.clone()),
            );
        }
        Some(CheckpointWrite {
            stem: checkpoint_stem(position, source.kind, chain.at(position)),
            meta: CheckpointMeta {
                version: FORMAT_VERSION,
                layout: layout_id,
                position,
                has_embedded_prompt: source.has_embedded_prompt,
                mrope_decode_delta: source.mrope_decode_delta,
                fixed_cache_allocation_tokens: source.fixed_cache_allocation_tokens,
                fixed: Vec::with_capacity(fixed.len()),
                tail_tokens,
                tail_offset: 0,
                logits: None,
                bin_bytes: 0,
                bin_crc32: 0,
                saved_at_unix_secs: SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_or(0, |elapsed| elapsed.as_secs()),
                scope: Some(source.scope.to_owned()),
                prefix_tags,
                first_block: (whole_blocks > 0).then(|| block_name(0, chain.at(block_tokens))),
                last_block: (whole_blocks > 0)
                    .then(|| block_name(whole_blocks - 1, chain.at(whole_blocks * block_tokens))),
                blocks: (0..whole_blocks)
                    .map(|index| block_name(index, chain.at((index + 1) * block_tokens)))
                    .collect(),
            },
            fixed: fixed.iter().map(cpu_copy).collect::<Result<_>>()?,
            logits: logits.map(cpu_copy).transpose()?,
        })
    } else {
        None
    };
    chain_files.retain(|name| {
        !superseded
            .iter()
            .any(|stem| name.strip_prefix(stem.as_str()).is_some())
    });

    let job = SaveJob {
        dir: dir.to_path_buf(),
        max_bytes,
        block_tokens,
        shapes,
        runs,
        blocks: missing,
        checkpoint,
        superseded,
        chain: chain_files,
        position,
        kind: source.kind,
        extract: started.elapsed(),
    };
    let names = job.file_names();
    in_flight()
        .lock()
        .unwrap()
        .extend(names.iter().map(|name| dir.join(name)));
    PENDING_WRITE_BYTES.fetch_add(new_bytes, Ordering::Relaxed);
    if !submit(move || job.run(new_bytes)) {
        // No writer thread: the job was dropped without running.
        let mut files = in_flight().lock().unwrap();
        for name in &names {
            files.remove(&dir.join(name));
        }
        PENDING_WRITE_BYTES.fetch_sub(new_bytes, Ordering::Relaxed);
    }
    Ok(())
}

/// Removes files of the format this store replaced and abandoned temporary
/// files, then the least recently used files until the folder fits `max_bytes`.
fn prune(dir: &Path, max_bytes: u64, block_tokens: usize) {
    prune_dirs(&[(dir.to_path_buf(), block_tokens)], max_bytes);
}

/// Enforces `max_bytes` globally across all model subdirectories under `root`.
fn prune_root(root: &Path, max_bytes: u64, current: Option<(&Path, usize)>) {
    let mut dirs: Vec<(PathBuf, usize)> = Vec::new();
    let mut seen: HashSet<PathBuf> = HashSet::new();
    if let Some((cur_dir, cur_block_tokens)) = current {
        let owned = cur_dir.to_path_buf();
        seen.insert(owned.clone());
        dirs.push((owned, cur_block_tokens));
    }
    if let Ok(entries) = fs::read_dir(root) {
        for entry in entries.flatten() {
            let path = entry.path();
            if seen.contains(&path) {
                continue;
            }
            if entry.metadata().is_ok_and(|meta| meta.is_dir()) {
                let block_tokens = Manifest::load(&path)
                    .map_or(MIN_BLOCK_TOKENS, |manifest| manifest.block_tokens);
                seen.insert(path.clone());
                dirs.push((path, block_tokens));
            }
        }
    }
    prune_dirs(&dirs, max_bytes);
}

fn prune_dirs(dirs: &[(PathBuf, usize)], max_bytes: u64) {
    let _gc_guard = restore_gc_lock().write().unwrap_or_else(|e| e.into_inner());
    struct Item {
        dir: PathBuf,
        modified: SystemTime,
        position: usize,
        size: u64,
        is_checkpoint: bool,
        stem: Option<String>,
        names: Vec<String>,
    }
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum OrphanKind {
        Live,
        Orphaned,
        EvictedLayout,
    }
    let now = SystemTime::now();
    let mut blocks: Vec<Item> = Vec::new();
    let mut live_blocks_by_dir: HashMap<PathBuf, HashSet<String>> = HashMap::new();
    let mut active_layouts_by_dir: HashMap<PathBuf, HashSet<String>> = HashMap::new();
    let mut checkpoints: HashMap<(PathBuf, String), Item> = HashMap::new();
    let mut total = 0u64;
    let (mut legacy_files, mut legacy_bytes) = (0usize, 0u64);
    for (dir, block_tokens) in dirs {
        let live_blocks = live_blocks_by_dir.entry(dir.clone()).or_default();
        let layouts = Manifest::load(dir)
            .map(|manifest| {
                manifest
                    .layouts
                    .into_iter()
                    .map(|record| record.id)
                    .collect::<HashSet<String>>()
            })
            .unwrap_or_default();
        active_layouts_by_dir.insert(dir.clone(), layouts);
        for (name, info) in list_dir(dir) {
            if is_legacy_snapshot(&name) {
                if fs::remove_file(dir.join(&name)).is_ok() {
                    legacy_files += 1;
                    legacy_bytes += info.size;
                }
                continue;
            }
            if name == MANIFEST_LOCK_FILE {
                continue;
            }
            if name.ends_with(".tmp") {
                if now
                    .duration_since(info.modified)
                    .is_ok_and(|age| age > STALE_TEMP_FILE)
                {
                    let _ = fs::remove_file(dir.join(&name));
                } else {
                    total = total.saturating_add(info.size);
                }
                continue;
            }
            total = total.saturating_add(info.size);
            if let Some(index) = parse_block(&name) {
                live_blocks.insert(name.clone());
                blocks.push(Item {
                    dir: dir.clone(),
                    modified: info.modified,
                    position: (index + 1).saturating_mul(*block_tokens),
                    size: info.size,
                    is_checkpoint: false,
                    stem: None,
                    names: vec![name],
                });
            } else if let Some(checkpoint) = name
                .strip_suffix(".json")
                .or_else(|| name.strip_suffix(".bin"))
                .and_then(parse_checkpoint_stem)
            {
                let stem = checkpoint.stem.clone();
                let item = checkpoints
                    .entry((dir.clone(), checkpoint.stem))
                    .or_insert(Item {
                        dir: dir.clone(),
                        modified: info.modified,
                        position: checkpoint.position,
                        size: 0,
                        is_checkpoint: true,
                        stem: Some(stem),
                        names: Vec::new(),
                    });
                item.modified = item.modified.max(info.modified);
                item.size = item.size.saturating_add(info.size);
                item.names.push(name);
            }
        }
    }
    if legacy_files > 0 {
        tracing::info!(
            files = legacy_files,
            freed_mb = legacy_bytes / (1024 * 1024),
            "Removed disk KV snapshots in the previous format"
        );
    }
    // Checkpoints that are unreadable/corrupt, stranded without `.json`/`.bin`,
    // belong to a layout evicted from `store.json`, or are missing required
    // blocks are unusable; sweep them before LRU pruning valid files.
    let mut in_flight_by_dir: HashMap<PathBuf, HashSet<String>> = HashMap::new();
    for path in in_flight().lock().unwrap().iter() {
        if let (Some(parent), Some(name)) = (
            path.parent(),
            path.file_name().and_then(|name| name.to_str()),
        ) {
            in_flight_by_dir
                .entry(parent.to_path_buf())
                .or_default()
                .insert(name.to_owned());
        }
    }
    let is_in_flight = |dir: &Path, name: &str| -> bool {
        in_flight_by_dir
            .get(dir)
            .is_some_and(|pending| pending.contains(name))
    };
    let classify_checkpoint = |dir: &Path,
                               stem: &str,
                               live_by_dir: &HashMap<PathBuf, HashSet<String>>|
     -> (OrphanKind, Vec<String>) {
        let json_name = format!("{stem}.json");
        let bin_name = format!("{stem}.bin");
        if is_in_flight(dir, &json_name) || is_in_flight(dir, &bin_name) {
            return (OrphanKind::Live, Vec::new());
        }
        let Ok(raw) = fs::read(dir.join(&json_name)) else {
            return (OrphanKind::Orphaned, Vec::new());
        };
        let Ok(meta) = serde_json::from_slice::<CheckpointMeta>(&raw) else {
            return (OrphanKind::Orphaned, Vec::new());
        };
        if meta.version != FORMAT_VERSION {
            return (OrphanKind::Orphaned, Vec::new());
        }
        let bin_len = fs::metadata(dir.join(&bin_name)).ok().map(|m| m.len());
        if bin_len != Some(meta.bin_bytes) {
            return (OrphanKind::Orphaned, Vec::new());
        }
        let layout_active = active_layouts_by_dir
            .get(dir)
            .is_some_and(|layouts| layouts.contains(&meta.layout));
        if !layout_active {
            let evicted_blocks = meta
                .required_blocks()
                .into_iter()
                .map(str::to_owned)
                .collect();
            return (OrphanKind::EvictedLayout, evicted_blocks);
        }
        let live = live_by_dir.get(dir);
        let pending = in_flight_by_dir.get(dir);
        let missing_block = meta.required_blocks().into_iter().any(|block| {
            !live.is_some_and(|set| set.contains(block))
                && !pending.is_some_and(|set| set.contains(block))
        });
        if missing_block {
            (OrphanKind::Orphaned, Vec::new())
        } else {
            (OrphanKind::Live, Vec::new())
        }
    };
    let mut deleted_any = false;
    let mut evicted_layout_blocks: HashSet<(PathBuf, String)> = HashSet::new();
    checkpoints.retain(|(dir, stem), item| {
        let (status, blocks_to_reclaim) = classify_checkpoint(dir, stem, &live_blocks_by_dir);
        if status != OrphanKind::Live {
            if status == OrphanKind::EvictedLayout {
                for block in blocks_to_reclaim {
                    evicted_layout_blocks.insert((dir.clone(), block));
                }
            }
            for name in &item.names {
                let _ = fs::remove_file(dir.join(name));
            }
            total = total.saturating_sub(item.size);
            deleted_any = true;
            false
        } else {
            true
        }
    });
    if !evicted_layout_blocks.is_empty() {
        blocks.retain(|item| {
            let should_delete = item.names.iter().all(|name| {
                evicted_layout_blocks.contains(&(item.dir.clone(), name.clone()))
                    && !is_in_flight(&item.dir, name)
            });
            if should_delete {
                for name in &item.names {
                    if let Some(live) = live_blocks_by_dir.get_mut(&item.dir) {
                        live.remove(name);
                    }
                    let _ = fs::remove_file(item.dir.join(name));
                }
                total = total.saturating_sub(item.size);
                deleted_any = true;
                false
            } else {
                true
            }
        });
    }
    if total > max_bytes {
        let mut items: Vec<Item> = blocks
            .into_iter()
            .chain(checkpoints.into_values())
            .collect();
        // A block is only usable with every block before it, so among files of
        // the same age the ones furthest into a prompt go first; delete
        // checkpoints before same-position blocks so blocks never strand them.
        items.sort_by(|a, b| {
            a.modified
                .cmp(&b.modified)
                .then(b.position.cmp(&a.position))
                .then(b.is_checkpoint.cmp(&a.is_checkpoint))
        });
        let mut remaining_checkpoints: Vec<Item> = Vec::new();
        let mut deleted_block_dirs: HashSet<PathBuf> = HashSet::new();
        for item in items {
            if total <= max_bytes || item.names.iter().any(|name| is_in_flight(&item.dir, name)) {
                if item.is_checkpoint {
                    remaining_checkpoints.push(item);
                }
                continue;
            }
            for name in &item.names {
                if !item.is_checkpoint {
                    if let Some(live) = live_blocks_by_dir.get_mut(&item.dir) {
                        live.remove(name);
                    }
                    deleted_block_dirs.insert(item.dir.clone());
                }
                let _ = fs::remove_file(item.dir.join(name));
            }
            total = total.saturating_sub(item.size);
            deleted_any = true;
        }
        if !deleted_block_dirs.is_empty() {
            for item in remaining_checkpoints {
                if deleted_block_dirs.contains(&item.dir)
                    && let Some(stem) = item.stem.as_deref()
                    && classify_checkpoint(&item.dir, stem, &live_blocks_by_dir).0
                        != OrphanKind::Live
                {
                    for name in &item.names {
                        let _ = fs::remove_file(item.dir.join(name));
                    }
                    deleted_any = true;
                }
            }
        }
    }
    if deleted_any {
        STORE_REVISION.fetch_add(1, Ordering::Relaxed);
    }
}

/// Remove every persisted checkpoint and all its row blocks owned by `scope`
/// from `dir`.
pub(crate) fn purge_scope(dir: &Path, scope: &str) {
    flush_disk_kv_cache();
    let _gc_guard = restore_gc_lock().write().unwrap_or_else(|e| e.into_inner());
    let names = list_names(dir);
    let mut removed = false;
    for checkpoint in stored_checkpoints(&names) {
        let json_path = dir.join(format!("{}.json", checkpoint.stem));
        let Ok(raw) = fs::read(&json_path) else {
            continue;
        };
        let Ok(meta) = serde_json::from_slice::<CheckpointMeta>(&raw) else {
            continue;
        };
        if meta.scope.as_deref() == Some(scope) {
            let _ = fs::remove_file(&json_path);
            let _ = fs::remove_file(dir.join(format!("{}.bin", checkpoint.stem)));
            for block in meta.required_blocks() {
                let _ = fs::remove_file(dir.join(block));
            }
            removed = true;
        }
    }
    if removed {
        STORE_REVISION.fetch_add(1, Ordering::Relaxed);
    }
}

// ===== Restore =====

/// A state restored from disk, positioned right after `reused` tokens.
pub(crate) struct RestoredDiskSnapshot {
    pub(crate) cache: Vec<Option<LayerCache>>,
    pub(crate) speculative_cache: Option<SpeculativeCache>,
    /// Logits of the last reused token, present only for a stored turn end.
    pub(crate) logits: Option<Tensor>,
    pub(crate) reused: usize,
    pub(crate) has_embedded_prompt: bool,
    pub(crate) mrope_decode_delta: Option<i64>,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fixed_cache_allocation_tokens: usize,
}

/// Phase passed to the disk-restore admission callback so candidate selection
/// stays non-destructive and RAM eviction happens only after checkpoint CRCs
/// and block trailers have been verified.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RestoreAdmitPhase {
    /// Non-destructive check used while selecting the longest fitting candidate.
    Check,
    /// Final admission right before allocating accelerator tensors (may evict
    /// unpinned idle RAM prompt snapshots).
    Commit,
}

struct ResumePoint<'a> {
    record: &'a ManifestLayout,
    position: usize,
    fixed_slots: usize,
    blocks: Vec<String>,
    checkpoint: Option<(String, CheckpointMeta)>,
}

fn read_checkpoint_meta(
    dir: &Path,
    checkpoint: &StoredCheckpoint,
    layout_id: &str,
    block_tokens: usize,
) -> Option<CheckpointMeta> {
    let raw = fs::read(dir.join(format!("{}.json", checkpoint.stem))).ok()?;
    let meta: CheckpointMeta = serde_json::from_slice(&raw).ok()?;
    let bin_len = fs::metadata(dir.join(format!("{}.bin", checkpoint.stem)))
        .ok()?
        .len();
    (meta.version == FORMAT_VERSION
        && meta.layout == layout_id
        && meta.position == checkpoint.position
        && meta.tail_tokens == checkpoint.position % block_tokens
        && meta.bin_bytes == bin_len)
        .then_some(meta)
}

/// Streams row tensors out of `blocks` and `tail` one tensor slot at a time so
/// unified-memory hosts only materialize one layer's CPU buffer while restoring
/// a snapshot into private accelerator KV storage.
struct RowStream<'a> {
    dir: &'a Path,
    blocks: &'a [String],
    #[cfg(unix)]
    open_blocks: Vec<Option<File>>,
    block_slot_crcs: Vec<Vec<u32>>,
    slot_index: usize,
    block_tokens: usize,
    position: usize,
    tail: &'a [u8],
    tail_tokens: usize,
    block_offset: u64,
    tail_offset: usize,
}

impl<'a> RowStream<'a> {
    #[cfg(unix)]
    const MAX_CACHED_BLOCK_HANDLES: usize = 64;

    fn new(
        dir: &'a Path,
        blocks: &'a [String],
        block_tokens: usize,
        all_shapes: &[RowShape],
        active_shapes: &[RowShape],
        position: usize,
        tail: &'a [u8],
    ) -> Result<Self> {
        let whole_tokens = blocks
            .len()
            .checked_mul(block_tokens)
            .context("disk KV cache block token count overflow")?;
        let tail_tokens = position
            .checked_sub(whole_tokens)
            .context("disk KV cache block count exceeds position")?;
        let total_block_bytes = all_shapes.iter().try_fold(0u64, |acc, shape| {
            if !block_tokens.is_multiple_of(shape.ratio) {
                return None;
            }
            let slot_bytes = shape.checked_bytes_for_tokens(block_tokens)?;
            acc.checked_add(u64::try_from(slot_bytes).ok()?)
        });
        let total_block_bytes = total_block_bytes.context("disk KV cache block size overflow")?;
        let trailer_bytes = block_trailer_bytes(all_shapes.len());
        let expected_block_file_bytes = total_block_bytes
            .checked_add(trailer_bytes)
            .context("disk KV cache block file size overflow")?;
        let total_tail_bytes = active_shapes.iter().try_fold(0usize, |acc, shape| {
            let slot_bytes = shape.checked_bytes_for_tokens(tail_tokens)?;
            acc.checked_add(slot_bytes)
        });
        let total_tail_bytes = total_tail_bytes.context("disk KV cache tail size overflow")?;
        anyhow::ensure!(
            tail.len() >= total_tail_bytes,
            "disk KV cache rows are truncated"
        );
        let trailer_len = usize::try_from(trailer_bytes)
            .context("disk KV cache block trailer length overflow")?;
        let mut trailer_buf = vec![0u8; trailer_len];
        let mut block_slot_crcs = Vec::with_capacity(blocks.len());
        #[cfg(unix)]
        let mut open_blocks = Vec::with_capacity(blocks.len());
        #[cfg(unix)]
        let cache_handles = blocks.len() <= Self::MAX_CACHED_BLOCK_HANDLES;
        for name in blocks {
            let path = dir.join(name);
            #[cfg_attr(unix, allow(unused_mut))]
            let mut file = File::open(&path)
                .with_context(|| format!("could not read disk KV block {name}"))?;
            let len = file
                .metadata()
                .with_context(|| format!("could not inspect disk KV block {name}"))?
                .len();
            anyhow::ensure!(
                len == expected_block_file_bytes,
                "disk KV block {name} has unexpected length {len} (expected {expected_block_file_bytes})"
            );
            #[cfg(unix)]
            {
                use std::os::unix::fs::FileExt;
                file.read_exact_at(&mut trailer_buf, total_block_bytes)
                    .with_context(|| format!("could not read disk KV block {name} trailer"))?;
            }
            #[cfg(not(unix))]
            {
                file.seek(SeekFrom::Start(total_block_bytes))
                    .with_context(|| format!("could not seek disk KV block {name} trailer"))?;
                file.read_exact(&mut trailer_buf)
                    .with_context(|| format!("could not read disk KV block {name} trailer"))?;
            }
            let slot_crcs = parse_block_trailer(&trailer_buf, all_shapes.len(), name)?;
            block_slot_crcs.push(slot_crcs);
            #[cfg(unix)]
            open_blocks.push(cache_handles.then_some(file));
        }
        Ok(Self {
            dir,
            blocks,
            #[cfg(unix)]
            open_blocks,
            block_slot_crcs,
            slot_index: 0,
            block_tokens,
            position,
            tail,
            tail_tokens,
            block_offset: 0,
            tail_offset: 0,
        })
    }

    fn decode_parts_u16(bytes: &[u8], parts: Vec<&mut [u16]>) -> Result<()> {
        let mut bytes = bytes;
        for part in parts {
            let byte_len = part
                .len()
                .checked_mul(2)
                .context("disk KV cache row length overflow")?;
            let (head, rest) = bytes
                .split_at_checked(byte_len)
                .context("disk KV cache rows are truncated")?;
            for (value, pair) in part.iter_mut().zip(head.chunks_exact(2)) {
                *value = u16::from_le_bytes([pair[0], pair[1]]);
            }
            bytes = rest;
        }
        Ok(())
    }

    fn decode_parts_f32(bytes: &[u8], parts: Vec<&mut [f32]>) -> Result<()> {
        let mut bytes = bytes;
        for part in parts {
            let byte_len = part
                .len()
                .checked_mul(4)
                .context("disk KV cache row length overflow")?;
            let (head, rest) = bytes
                .split_at_checked(byte_len)
                .context("disk KV cache rows are truncated")?;
            for (value, quad) in part.iter_mut().zip(head.chunks_exact(4)) {
                *value = f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]);
            }
            bytes = rest;
        }
        Ok(())
    }

    fn read_block_slice(&self, block_idx: usize, offset: u64, buf: &mut [u8]) -> Result<()> {
        let name = &self.blocks[block_idx];
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            if let Some(file) = self.open_blocks[block_idx].as_ref() {
                file.read_exact_at(buf, offset)
                    .with_context(|| format!("could not read disk KV block {name}"))?;
            } else {
                let file = File::open(self.dir.join(name))
                    .with_context(|| format!("could not read disk KV block {name}"))?;
                file.read_exact_at(buf, offset)
                    .with_context(|| format!("could not read disk KV block {name}"))?;
            }
        }
        #[cfg(not(unix))]
        {
            let mut file = File::open(self.dir.join(name))
                .with_context(|| format!("could not read disk KV block {name}"))?;
            file.seek(SeekFrom::Start(offset))
                .with_context(|| format!("could not read disk KV block {name}"))?;
            file.read_exact(buf)
                .with_context(|| format!("could not read disk KV block {name}"))?;
        }
        Ok(())
    }

    fn next_typed_slot<T, F>(&mut self, shape: RowShape, decode_parts: F) -> Result<Vec<T>>
    where
        T: Copy + Default + Send,
        F: Fn(&[u8], Vec<&mut [T]>) -> Result<()> + Sync,
    {
        let values_per_row = shape
            .checked_values_per_row()
            .context("disk KV cache row shape is invalid")?;
        let row_bytes = shape
            .checked_row_bytes()
            .context("disk KV cache row byte width overflow")?;
        anyhow::ensure!(
            self.block_tokens > 0
                && self.block_tokens.is_multiple_of(shape.ratio)
                && self.position > 0,
            "disk KV cache geometry must be non-empty"
        );
        let slot_idx = self.slot_index;
        self.slot_index += 1;
        let block_rows = shape.rows_for_tokens(self.block_tokens);
        let tail_rows = shape.rows_for_tokens(self.tail_tokens);
        let total_rows = shape.rows_for_tokens(self.position);
        let slot_block_bytes = row_bytes
            .checked_mul(block_rows)
            .context("disk KV cache block slot size overflow")?;
        let slot_tail_bytes = row_bytes
            .checked_mul(tail_rows)
            .context("disk KV cache tail slot size overflow")?;
        let block_offset = self.block_offset;
        let tail_offset = self.tail_offset;
        self.block_offset = self
            .block_offset
            .checked_add(u64::try_from(slot_block_bytes).context("block slot size overflow")?)
            .context("disk KV cache block offset overflow")?;
        self.tail_offset = self
            .tail_offset
            .checked_add(slot_tail_bytes)
            .context("disk KV cache tail offset overflow")?;

        if total_rows == 0 {
            return Ok(Vec::new());
        }
        let total_values = values_per_row
            .checked_mul(total_rows)
            .context("disk KV cache slot value count overflow")?;
        let mut values = vec![T::default(); total_values];
        let mut per_block: Vec<Vec<&mut [T]>> = self
            .blocks
            .iter()
            .map(|_| Vec::with_capacity(shape.heads))
            .collect();
        let mut tail_parts = Vec::with_capacity(shape.heads);
        let head_row_elems = total_rows
            .checked_mul(shape.head_dim)
            .context("disk KV cache head row overflow")?;
        let block_head_elems = block_rows
            .checked_mul(shape.head_dim)
            .context("disk KV cache block head chunk overflow")?;
        let whole_elems = self
            .blocks
            .len()
            .checked_mul(block_head_elems)
            .context("disk KV cache whole block element count overflow")?;
        anyhow::ensure!(
            head_row_elems > 0 && block_head_elems > 0 && whole_elems <= head_row_elems,
            "disk KV cache head chunk layout is invalid"
        );
        for head in values.chunks_mut(head_row_elems) {
            let (whole, rest) = head.split_at_mut(whole_elems);
            for (parts, chunk) in per_block.iter_mut().zip(whole.chunks_mut(block_head_elems)) {
                parts.push(chunk);
            }
            tail_parts.push(rest);
        }

        if !self.blocks.is_empty() && slot_block_bytes > 0 {
            let queue = Mutex::new(per_block.into_iter().enumerate());
            let failure: Mutex<Option<anyhow::Error>> = Mutex::new(None);
            let threads = std::thread::available_parallelism()
                .map_or(4, |count| count.get())
                .clamp(1, 8)
                .min(self.blocks.len());
            let reader = &*self;
            let decode_ref = &decode_parts;
            std::thread::scope(|scope| {
                for _ in 0..threads {
                    scope.spawn(|| {
                        let mut bytes = vec![0u8; slot_block_bytes];
                        loop {
                            let Some((block_idx, parts)) = queue.lock().unwrap().next() else {
                                break;
                            };
                            if failure.lock().unwrap().is_some() {
                                break;
                            }
                            let read = reader
                                .read_block_slice(block_idx, block_offset, &mut bytes)
                                .and_then(|()| {
                                    let expected_crc = *reader
                                        .block_slot_crcs
                                        .get(block_idx)
                                        .and_then(|crcs| crcs.get(slot_idx))
                                        .context("disk KV block slot checksum missing")?;
                                    let actual_crc = crc32(&bytes);
                                    anyhow::ensure!(
                                        actual_crc == expected_crc,
                                        "disk KV block {} slot {slot_idx} checksum mismatch",
                                        reader.blocks[block_idx]
                                    );
                                    decode_ref(&bytes, parts)
                                });
                            if let Err(error) = read {
                                failure.lock().unwrap().get_or_insert(error);
                                break;
                            }
                        }
                    });
                }
            });
            if let Some(error) = failure.into_inner().unwrap() {
                return Err(error);
            }
        }
        if slot_tail_bytes > 0 {
            let slice = self
                .tail
                .get(tail_offset..tail_offset + slot_tail_bytes)
                .context("disk KV cache rows are truncated")?;
            decode_parts(slice, tail_parts)?;
        }
        Ok(values)
    }

    fn next_tensor(&mut self, shape: RowShape, device: &Device) -> Result<Tensor> {
        let total_rows = shape.rows_for_tokens(self.position);
        let target_shape = (1, shape.heads, total_rows, shape.head_dim);
        match shape.dtype {
            RowDType::F16 => {
                let bits = self.next_typed_slot(shape, Self::decode_parts_u16)?;
                if total_rows == 0 {
                    Ok(Tensor::zeros(target_shape, DType::F16, &Device::Cpu)?)
                } else {
                    Ok(Tensor::from_vec::<_, f16>(
                        bits.reinterpret_into(),
                        target_shape,
                        device,
                    )?)
                }
            }
            RowDType::F32 => {
                let values = self.next_typed_slot(shape, Self::decode_parts_f32)?;
                if total_rows == 0 {
                    Ok(Tensor::zeros(target_shape, DType::F32, &Device::Cpu)?)
                } else {
                    Ok(Tensor::from_vec::<_, f32>(values, target_shape, device)?)
                }
            }
        }
    }
}

/// Sorted ascending `(position, fixed_cache_allocation_tokens)` pairs stored on
/// disk that can resume `(scope, tokens)`. Used by split pipelines to filter
/// disk proposals against local KV headroom before `CACHE_PROPOSE`.
pub(crate) fn available_resume_candidates(
    dir: &Path,
    scope: &str,
    tokens: &[u32],
    image_keys: &[ImageSpanKey],
    mrope_positions: Option<&MropePositionIds>,
    draft: bool,
    require_logits_at_end: bool,
) -> Vec<(usize, usize)> {
    if tokens.is_empty() || mrope_positions.is_some_and(|pos| pos.len() < tokens.len()) {
        return Vec::new();
    }
    let Some(manifest) = Manifest::load(dir) else {
        return Vec::new();
    };
    let listing = list_names(dir);
    let block_tokens = manifest.block_tokens;
    let stored: Vec<StoredCheckpoint> = stored_checkpoints(&listing)
        .into_iter()
        .filter(|checkpoint| checkpoint.position > 0 && checkpoint.position <= tokens.len())
        .collect();
    let inside_image = |position: usize| {
        image_keys
            .iter()
            .any(|key| key.start < position && position < key.start.saturating_add(key.len))
    };
    let mut positions: BTreeMap<usize, usize> = BTreeMap::new();
    let record_candidate = |map: &mut BTreeMap<usize, usize>, pos: usize, fixed_slots: usize| {
        map.entry(pos)
            .and_modify(|existing| *existing = (*existing).min(fixed_slots))
            .or_insert(fixed_slots);
    };
    for record in &manifest.layouts {
        if draft && record.layout.draft.is_none() {
            continue;
        }
        let slots = record.layout.slots();
        let chain = Chain::new(
            &record.id,
            block_tokens,
            scope,
            tokens,
            image_keys,
            mrope_positions,
            (1..=tokens.len() / block_tokens)
                .map(|block| block * block_tokens)
                .chain(stored.iter().map(|checkpoint| checkpoint.position)),
        );
        let mut whole_blocks = 0usize;
        for index in 0..tokens.len() / block_tokens {
            let name = block_name(index, chain.at((index + 1) * block_tokens));
            if !listing.contains(&name) {
                break;
            }
            whole_blocks += 1;
        }
        for checkpoint in &stored {
            if chain.at(checkpoint.position) != checkpoint.digest
                || checkpoint.position / block_tokens > whole_blocks
                || inside_image(checkpoint.position)
            {
                continue;
            }
            let Some(meta) = read_checkpoint_meta(dir, checkpoint, &record.id, block_tokens) else {
                continue;
            };
            if require_logits_at_end && checkpoint.position == tokens.len() && meta.logits.is_none()
            {
                continue;
            }
            record_candidate(
                &mut positions,
                checkpoint.position,
                meta.fixed_cache_allocation_tokens,
            );
        }
        if slots.fixed(draft) == 0 {
            for block in 1..=whole_blocks {
                let pos = block * block_tokens;
                if require_logits_at_end && pos >= tokens.len() {
                    continue;
                }
                if !inside_image(pos) {
                    record_candidate(&mut positions, pos, record.fixed_cache_allocation_tokens);
                }
            }
        }
    }
    positions.into_iter().collect()
}

/// Sorted ascending prompt positions stored on disk that can resume `(scope, tokens)`.
#[cfg(test)]
pub(crate) fn available_resume_positions(
    dir: &Path,
    scope: &str,
    tokens: &[u32],
    image_keys: &[ImageSpanKey],
    draft: bool,
    require_logits_at_end: bool,
) -> Vec<usize> {
    available_resume_candidates(
        dir,
        scope,
        tokens,
        image_keys,
        None,
        draft,
        require_logits_at_end,
    )
    .into_iter()
    .map(|(pos, _)| pos)
    .collect()
}

/// Finds the stored state that covers the longest prefix of `tokens` and
/// loads it. The result can stop short of a stored snapshot's end when the
/// prompt diverges from it.
#[cfg(test)]
pub(crate) fn load_best_snapshot(
    dir: &Path,
    scope: &str,
    tokens: &[u32],
    image_keys: &[ImageSpanKey],
    draft: bool,
    device: &Device,
) -> Result<Option<RestoredDiskSnapshot>> {
    load_best_snapshot_admitted(
        dir,
        scope,
        tokens,
        image_keys,
        None,
        draft,
        1,
        true,
        device,
        |_, _, _| true,
    )
}

#[cfg(test)]
pub(crate) fn load_best_snapshot_with_mrope(
    dir: &Path,
    scope: &str,
    tokens: &[u32],
    image_keys: &[ImageSpanKey],
    mrope_positions: Option<&MropePositionIds>,
    draft: bool,
    device: &Device,
) -> Result<Option<RestoredDiskSnapshot>> {
    load_best_snapshot_admitted(
        dir,
        scope,
        tokens,
        image_keys,
        mrope_positions,
        draft,
        1,
        true,
        device,
        |_, _, _| true,
    )
}

/// [`load_best_snapshot`] gated by `min_position` (minimum reused tokens before
/// hashing/admitting) and two-phase `admit(reused_tokens, fixed_slots, phase)`:
/// `Check` filters candidates non-destructively so shorter fitting checkpoints
/// or block boundaries are tried, and `Commit` runs only after checkpoint CRCs
/// and block headers/trailers validate, right before accelerator allocation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_best_snapshot_admitted(
    dir: &Path,
    scope: &str,
    tokens: &[u32],
    image_keys: &[ImageSpanKey],
    mrope_positions: Option<&MropePositionIds>,
    draft: bool,
    min_position: usize,
    require_logits_at_end: bool,
    device: &Device,
    admit: impl FnMut(usize, usize, RestoreAdmitPhase) -> bool,
) -> Result<Option<RestoredDiskSnapshot>> {
    load_snapshot_inner(
        dir,
        scope,
        tokens,
        image_keys,
        mrope_positions,
        draft,
        min_position,
        None,
        require_logits_at_end,
        device,
        admit,
    )
}

/// Loads the stored state at the exact position `target_position`, for
/// coordinated multi-worker split pipeline restores.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_snapshot_at(
    dir: &Path,
    scope: &str,
    tokens: &[u32],
    image_keys: &[ImageSpanKey],
    draft: bool,
    target_position: usize,
    require_logits_at_end: bool,
    device: &Device,
) -> Result<Option<RestoredDiskSnapshot>> {
    load_snapshot_at_admitted(
        dir,
        scope,
        tokens,
        image_keys,
        None,
        draft,
        target_position,
        require_logits_at_end,
        device,
        |_, _, _| true,
    )
}

/// [`load_snapshot_at`] gated by two-phase `admit(reused_tokens, fixed_slots, phase)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_snapshot_at_admitted(
    dir: &Path,
    scope: &str,
    tokens: &[u32],
    image_keys: &[ImageSpanKey],
    mrope_positions: Option<&MropePositionIds>,
    draft: bool,
    target_position: usize,
    require_logits_at_end: bool,
    device: &Device,
    admit: impl FnMut(usize, usize, RestoreAdmitPhase) -> bool,
) -> Result<Option<RestoredDiskSnapshot>> {
    if target_position == 0 || target_position > tokens.len() {
        return Ok(None);
    }
    load_snapshot_inner(
        dir,
        scope,
        tokens,
        image_keys,
        mrope_positions,
        draft,
        target_position,
        Some(target_position),
        require_logits_at_end,
        device,
        admit,
    )
}

#[allow(clippy::too_many_arguments)]
fn load_snapshot_inner(
    dir: &Path,
    scope: &str,
    tokens: &[u32],
    image_keys: &[ImageSpanKey],
    mrope_positions: Option<&MropePositionIds>,
    draft: bool,
    min_position: usize,
    exact_position: Option<usize>,
    require_logits_at_end: bool,
    device: &Device,
    mut admit: impl FnMut(usize, usize, RestoreAdmitPhase) -> bool,
) -> Result<Option<RestoredDiskSnapshot>> {
    let started = Instant::now();
    let min_position = min_position.max(1);
    if tokens.len() < min_position {
        return Ok(None);
    }
    if let Some(mrope) = mrope_positions {
        anyhow::ensure!(
            mrope.len() >= tokens.len(),
            "disk KV cache M-RoPE schedule length {} < token count {}",
            mrope.len(),
            tokens.len()
        );
    }
    let restore_guard = restore_gc_lock().read().unwrap_or_else(|e| e.into_inner());
    let Some(manifest) = Manifest::load(dir) else {
        return Ok(None);
    };
    let listing = list_names(dir);
    let block_tokens = manifest.block_tokens;
    let mut stored: Vec<StoredCheckpoint> = stored_checkpoints(&listing)
        .into_iter()
        .filter(|checkpoint| {
            checkpoint.position >= min_position
                && checkpoint.position <= tokens.len()
                && exact_position.is_none_or(|target| checkpoint.position == target)
        })
        .collect();
    let min_block_index = min_position.div_ceil(block_tokens.max(1)).saturating_sub(1);
    let has_block_at_or_above_min = listing
        .iter()
        .filter_map(|name| parse_block(name))
        .any(|index| index >= min_block_index);
    if stored.is_empty() && !has_block_at_or_above_min {
        return Ok(None);
    }
    stored.sort_by_key(|checkpoint| {
        (
            std::cmp::Reverse(checkpoint.position),
            std::cmp::Reverse(checkpoint.kind.rank()),
        )
    });
    // A state that ends inside an image cannot be matched against its digest.
    let inside_image = |position: usize| {
        image_keys
            .iter()
            .any(|key| key.start < position && position < key.start.saturating_add(key.len))
    };
    let fixed_slots_for = |record: &ManifestLayout, meta: Option<&CheckpointMeta>| -> usize {
        let slots = record.layout.slots();
        // Keep the fixed-slot count identical between `admit()` and the returned
        // snapshot, and do not charge draft-only fixed state when restoring plain
        // (`draft == false`) from a drafted layout whose target has no fixed state.
        if !draft && record.layout.draft.is_some() && slots.fixed(false) == 0 {
            0
        } else {
            meta.map_or(record.fixed_cache_allocation_tokens, |m| {
                m.fixed_cache_allocation_tokens
            })
        }
    };

    let mut best: Option<ResumePoint<'_>> = None;
    let mut saw_unadmitted_candidate = false;
    for record in &manifest.layouts {
        if draft && record.layout.draft.is_none() {
            continue;
        }
        let slots = record.layout.slots();
        if stored.is_empty() && (slots.fixed(draft) > 0 || !has_block_at_or_above_min) {
            continue;
        }
        let chain = Chain::new(
            &record.id,
            block_tokens,
            scope,
            tokens,
            image_keys,
            mrope_positions,
            (1..=tokens.len() / block_tokens)
                .map(|block| block * block_tokens)
                .chain(stored.iter().map(|checkpoint| checkpoint.position)),
        );
        let mut blocks = Vec::new();
        for index in 0..tokens.len() / block_tokens {
            let name = block_name(index, chain.at((index + 1) * block_tokens));
            if !listing.contains(&name) {
                break;
            }
            blocks.push(name);
        }
        type MatchedCheckpoint = (usize, usize, Option<(String, CheckpointMeta)>);
        let mut found: Option<MatchedCheckpoint> = None;
        for checkpoint in &stored {
            if best
                .as_ref()
                .is_some_and(|b| b.position >= checkpoint.position)
            {
                break;
            }
            if chain.at(checkpoint.position) != checkpoint.digest
                || checkpoint.position / block_tokens > blocks.len()
                || inside_image(checkpoint.position)
            {
                continue;
            }
            let Some(meta) = read_checkpoint_meta(dir, checkpoint, &record.id, block_tokens) else {
                continue;
            };
            // Ending exactly at the prompt leaves nothing to compute the
            // next token from, unless the logits were stored too (or the caller
            // is a non-tail pipeline stage that does not produce logits).
            if require_logits_at_end && checkpoint.position == tokens.len() && meta.logits.is_none()
            {
                continue;
            }
            let fixed_slots = fixed_slots_for(record, Some(&meta));
            if !admit(checkpoint.position, fixed_slots, RestoreAdmitPhase::Check) {
                saw_unadmitted_candidate = true;
                continue;
            }
            found = Some((
                checkpoint.position,
                fixed_slots,
                Some((checkpoint.stem.clone(), meta)),
            ));
            break;
        }
        if slots.fixed(draft) == 0 {
            // All of this state is rows: any block boundary is a full state.
            let fixed_slots = fixed_slots_for(record, None);
            let mut position = match exact_position {
                Some(target) => {
                    if target.is_multiple_of(block_tokens)
                        && target <= blocks.len() * block_tokens
                        && (!require_logits_at_end || target < tokens.len())
                        && !inside_image(target)
                    {
                        target
                    } else {
                        0
                    }
                }
                None => {
                    let mut position = blocks.len() * block_tokens;
                    if require_logits_at_end && position >= tokens.len() {
                        position = (tokens.len() - 1) / block_tokens * block_tokens;
                    }
                    position
                }
            };
            if require_logits_at_end && position >= tokens.len() {
                position = 0;
            }
            let floor = min_position
                .max(found.as_ref().map_or(0, |(at, _, _)| at.saturating_add(1)))
                .max(best.as_ref().map_or(0, |b| b.position.saturating_add(1)));
            while position >= floor {
                if !inside_image(position) {
                    if admit(position, fixed_slots, RestoreAdmitPhase::Check) {
                        found = Some((position, fixed_slots, None));
                        break;
                    }
                    saw_unadmitted_candidate = true;
                }
                if exact_position.is_some() || position < block_tokens {
                    break;
                }
                position -= block_tokens;
            }
        }
        if let Some((position, fixed_slots, checkpoint)) = found
            && best.as_ref().is_none_or(|best| best.position < position)
        {
            blocks.truncate(position / block_tokens);
            best = Some(ResumePoint {
                record,
                position,
                fixed_slots,
                blocks,
                checkpoint,
            });
        }
    }
    let Some(ResumePoint {
        record,
        position,
        fixed_slots,
        blocks,
        checkpoint,
    }) = best
    else {
        if saw_unadmitted_candidate {
            tracing::info!(
                prompt_tokens = tokens.len(),
                "Skipping disk KV restore: all matching snapshots exceed available KV budget"
            );
        }
        return Ok(None);
    };

    let slots = record.layout.slots();
    let all_shapes = slots.rows(true);
    let shapes = slots.rows(draft);
    // Validate checkpoint bytes/CRC32 and open/validate all block files and
    // trailers BEFORE calling `RestoreAdmitPhase::Commit`, so damaged files on
    // disk never evict valid unpinned RAM prompt cache entries.
    let blob = match &checkpoint {
        Some((stem, meta)) => {
            let blob = fs::read(dir.join(format!("{stem}.bin")))?;
            anyhow::ensure!(
                blob.len() as u64 == meta.bin_bytes,
                "disk KV cache checkpoint is truncated"
            );
            let actual_crc = crc32(&blob);
            anyhow::ensure!(
                actual_crc == meta.bin_crc32,
                "disk KV cache checkpoint {stem} checksum mismatch"
            );
            blob
        }
        None => Vec::new(),
    };
    let tail = match &checkpoint {
        Some((_, meta)) if meta.tail_tokens > 0 => {
            let tail_bytes = all_shapes
                .iter()
                .try_fold(0u64, |acc, shape| {
                    let bytes = shape.checked_bytes_for_tokens(meta.tail_tokens)?;
                    acc.checked_add(u64::try_from(bytes).ok()?)
                })
                .context("disk KV cache tail byte length overflow")?;
            blob_range(&blob, meta.tail_offset, tail_bytes)?
        }
        _ => &[],
    };
    let mut row_stream = RowStream::new(
        dir,
        &blocks,
        block_tokens,
        &all_shapes,
        &shapes,
        position,
        tail,
    )?;
    if !admit(position, fixed_slots, RestoreAdmitPhase::Commit) {
        tracing::info!(
            reused_prompt_tokens = position,
            fixed_slots,
            "Skipping disk KV restore: snapshot exceeds available KV budget"
        );
        return Ok(None);
    }
    let mut row_shapes = shapes.iter();
    let fixed_descs = checkpoint
        .as_ref()
        .map_or(&[][..], |(_, meta)| meta.fixed.as_slice());
    let mut fixed = fixed_descs.iter();
    let lazy_tensors = slots.slice(draft).iter().map(|slot| match slot {
        Slot::Rows(_) => {
            let shape = *row_shapes
                .next()
                .context("disk KV cache rows are missing")?;
            row_stream.next_tensor(shape, device)
        }
        Slot::Fixed => decode_tensor(
            &blob,
            fixed
                .next()
                .context("disk KV cache checkpoint is missing a tensor")?,
            device,
        ),
    });
    let (cache, speculative_cache) = assemble(
        &record.layout,
        position,
        tokens,
        mrope_positions,
        draft,
        lazy_tensors,
    )?;
    let logits = checkpoint
        .as_ref()
        .and_then(|(_, meta)| meta.logits.as_ref())
        .map(|desc| decode_tensor(&blob, desc, device))
        .transpose()?;
    drop(row_stream);
    drop(restore_guard);

    let mut used = blocks;
    if let Some((stem, _)) = &checkpoint {
        used.extend([format!("{stem}.json"), format!("{stem}.bin")]);
    }
    let restored_bytes = (position as u64)
        .saturating_mul(record.row_bytes_per_token)
        .saturating_add(blob.len() as u64);
    let reused_mb = restored_bytes / (1024 * 1024);
    let touched = dir.to_path_buf();
    submit(move || set_modified(&touched, &used, SystemTime::now()));
    let micros = started.elapsed().as_micros().max(1) as u64;
    RESTORE_MIB_PER_S.store(
        (restored_bytes.saturating_mul(1_000_000) / micros / (1024 * 1024)).max(1),
        Ordering::Relaxed,
    );
    tracing::info!(
        reused_prompt_tokens = position,
        prompt_tokens = tokens.len(),
        from_checkpoint = checkpoint.is_some(),
        blob_mb = reused_mb,
        load_ms = started.elapsed().as_millis() as u64,
        "Disk KV cache hit"
    );
    let has_embedded_prompt = checkpoint.as_ref().map_or_else(
        || image_keys.iter().any(|key| key.start < position),
        |(_, meta)| meta.has_embedded_prompt,
    );
    let mrope_decode_delta = match &checkpoint {
        Some((_, meta)) => meta.mrope_decode_delta,
        None => match mrope_positions {
            Some(pos) if has_embedded_prompt || !pos.is_identity_prefix(position) => {
                Some(pos.slice(0, position)?.decode_delta(position)?)
            }
            _ => None,
        },
    };
    Ok(Some(RestoredDiskSnapshot {
        cache,
        speculative_cache,
        logits,
        reused: position,
        has_embedded_prompt,
        mrope_decode_delta,
        fixed_cache_allocation_tokens: fixed_slots,
    }))
}

/// Every prefix tag stored with the checkpoints in `dir`, newest first and at
/// most `max_entries`, with the largest token count seen for each scope and
/// tag. Reads the checkpoint descriptions only, never the stored state.
pub fn disk_prompt_cache_inventory(
    dir: &Path,
    max_entries: usize,
) -> Vec<PromptCacheInventoryEntry> {
    let Some(manifest) = Manifest::load(dir) else {
        return Vec::new();
    };
    let names = list_names(dir);
    let mut found: Vec<(u64, PromptCacheInventoryEntry)> = Vec::new();
    for checkpoint in stored_checkpoints(&names) {
        let Ok(raw) = fs::read(dir.join(format!("{}.json", checkpoint.stem))) else {
            continue;
        };
        let Ok(meta) = serde_json::from_slice::<CheckpointMeta>(&raw) else {
            continue;
        };
        let (Some(scope), Some(known)) = (
            meta.scope.as_ref(),
            manifest
                .layouts
                .iter()
                .find(|known| known.id == meta.layout),
        ) else {
            continue;
        };
        if scope.starts_with(crate::RESERVED_PROMPT_SCOPE_PREFIX) {
            continue;
        }
        if meta.version != FORMAT_VERSION || meta.position != checkpoint.position {
            continue;
        }
        // Skip checkpoints whose row blocks (including any middle block) were
        // pruned or whose binary payload was truncated so the coordinator never
        // routes to an un-restorable hit.
        if meta
            .required_blocks()
            .into_iter()
            .any(|block| !names.contains(block))
        {
            continue;
        }
        let Ok(bin_meta) = fs::metadata(dir.join(format!("{}.bin", checkpoint.stem))) else {
            continue;
        };
        if bin_meta.len() != meta.bin_bytes {
            continue;
        }
        for tag in meta.prefix_tags {
            if tag.tokens == 0 || tag.tokens > meta.position {
                continue;
            }
            found.push((
                meta.saved_at_unix_secs,
                PromptCacheInventoryEntry {
                    scope: scope.clone(),
                    tag: tag.tag,
                    tokens: tag.tokens,
                    on_disk: true,
                    has_draft: known.layout.draft.is_some(),
                },
            ));
        }
    }
    found.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.tokens.cmp(&a.1.tokens)));
    crate::prompt_cache::merge_prompt_cache_inventory(
        Vec::new(),
        found.into_iter().map(|(_, entry)| entry).collect(),
        max_entries,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    /// A `[1, heads, tokens, 4]` tensor whose every value in row `t` is
    /// `t % 500 + tag` (exact in f16), so a restored row can be traced to the
    /// token it was saved for.
    fn rows(tokens: usize, heads: usize, tag: f32) -> Tensor {
        let mut values = Vec::with_capacity(heads * tokens * 4);
        for _ in 0..heads {
            for token in 0..tokens {
                values.extend([f16::from_f32((token % 500) as f32 + tag); 4]);
            }
        }
        Tensor::from_vec(values, (1, heads, tokens, 4), &Device::Cpu).unwrap()
    }

    fn row_values(tensor: &Tensor) -> Vec<f32> {
        tensor
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap()
    }

    fn attention(tokens: usize) -> Vec<Option<LayerCache>> {
        (0..2)
            .map(|layer| {
                Some(LayerCache::Attention(KvCache::F16 {
                    k: rows(tokens, 2, layer as f32 * 0.25),
                    v: rows(tokens, 2, layer as f32 * 0.25 + 0.5),
                }))
            })
            .collect()
    }

    fn source<'a>(
        scope: &'a str,
        tokens: &'a [u32],
        cache: &'a [Option<LayerCache>],
        logits: Option<&'a Tensor>,
        kind: CheckpointKind,
    ) -> SnapshotSource<'a> {
        SnapshotSource {
            scope,
            draft: false,
            tokens,
            image_keys: &[],
            mrope_positions: None,
            mrope_decode_delta: None,
            cache,
            speculative: None,
            sliding_layers: &[],
            sliding_draft_layers: &[],
            prefix_tags: &[],
            logits,
            has_embedded_prompt: false,
            fixed_cache_allocation_tokens: 0,
            kind,
        }
    }

    fn block_files(dir: &Path) -> usize {
        list_dir(dir)
            .keys()
            .filter(|name| parse_block(name).is_some())
            .count()
    }

    #[test]
    fn attention_rows_are_appended_and_resume_at_any_block() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let dir = dir.path();
        let cpu = Device::Cpu;
        let tokens: Vec<u32> = (0..5000).collect();
        let logits = Tensor::from_vec(vec![0.1f32, 0.2, 0.9], (1, 3), &cpu)?;

        let cache = attention(3000);
        save_snapshot(
            dir,
            GIB,
            source(
                "a",
                &tokens[..3000],
                &cache,
                Some(&logits),
                CheckpointKind::Turn,
            ),
        )?;
        wait_for_writes();
        assert_eq!(block_files(dir), 2);

        let exact = load_best_snapshot(dir, "a", &tokens[..3000], &[], false, &cpu)?.unwrap();
        assert_eq!(exact.reused, 3000);
        assert_eq!(row_values(&exact.logits.unwrap()), vec![0.1f32, 0.2, 0.9]);
        let longer = load_best_snapshot(dir, "a", &tokens, &[], false, &cpu)?.unwrap();
        assert_eq!(longer.reused, 3000);
        assert!(load_best_snapshot(dir, "b", &tokens, &[], false, &cpu)?.is_none());
        assert!(load_best_snapshot(dir, "a", &tokens, &[], true, &cpu)?.is_none());

        // The next turn stores only the blocks it adds.
        let cache = attention(5000);
        save_snapshot(
            dir,
            GIB,
            source("a", &tokens, &cache, None, CheckpointKind::Turn),
        )?;
        wait_for_writes();
        assert_eq!(block_files(dir), 4);

        // A prompt that changes at token 2500 keeps the two blocks before it.
        let mut changed = tokens.clone();
        changed[2500] = 9_999_999;
        let cut = load_best_snapshot(dir, "a", &changed, &[], false, &cpu)?.unwrap();
        assert_eq!(cut.reused, 2048);
        assert!(cut.logits.is_none());
        let Some(LayerCache::Attention(KvCache::PreallocatedF16(layer))) = &cut.cache[1] else {
            panic!("restored layer is not a preallocated attention cache");
        };
        let (k, v) = layer.active_f16()?;
        assert_eq!(k.dims(), [1, 2, 2048, 4]);
        let (k, v) = (row_values(&k), row_values(&v));
        // Head 1, token 2047: the last row of the second block.
        assert_eq!(k[(2048 + 2047) * 4], 47.25);
        assert_eq!(v[(2048 + 2047) * 4 + 3], 47.75);
        assert_eq!(k[1024 * 4], 24.25);
        Ok(())
    }

    #[test]
    fn fixed_state_resumes_from_the_last_checkpoint_before_a_change() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let dir = dir.path();
        let cpu = Device::Cpu;
        let tokens: Vec<u32> = (0..4000).collect();
        // One visit holds every row, one holds a seven-row window; the
        // convolution state and the draft's recurrent state are tagged with
        // the position they were saved at.
        let state = |position: usize| -> Result<(Vec<Option<LayerCache>>, SpeculativeCache)> {
            let conv = Tensor::from_vec(vec![position as f32; 6], (3, 2), &cpu)?;
            let window = rows(7, 2, position as f32);
            let inkling = Inkling2Cache::import_tensors(
                position,
                vec![
                    (
                        Some((rows(position, 2, 0.0), rows(position, 2, 0.5))),
                        [Some(conv), None, None, None],
                    ),
                    (Some((window.clone(), window)), [None, None, None, None]),
                ],
            )?;
            let draft = SpeculativeCache::DSpark(DSparkCache::import_tensors(
                position,
                vec![Some((rows(position, 1, 0.75), rows(position, 1, 0.75)))],
                Some(Tensor::from_vec(vec![position as f32; 4], (1, 4), &cpu)?),
            )?);
            Ok((vec![Some(LayerCache::Inkling2(Box::new(inkling)))], draft))
        };
        let image = |digest: u8| ImageSpanKey {
            start: 2100,
            len: 50,
            digest: [digest; 32],
        };
        let logits = Tensor::from_vec(vec![0.5f32; 3], (1, 3), &cpu)?;

        let (cache, draft) = state(2048)?;
        save_snapshot(
            dir,
            GIB,
            SnapshotSource {
                draft: true,
                speculative: Some(&draft),
                ..source("a", &tokens[..2048], &cache, None, CheckpointKind::Grid)
            },
        )?;
        let (cache, draft) = state(3000)?;
        let images = [image(7)];
        save_snapshot(
            dir,
            GIB,
            SnapshotSource {
                draft: true,
                speculative: Some(&draft),
                image_keys: &images,
                has_embedded_prompt: true,
                ..source(
                    "a",
                    &tokens[..3000],
                    &cache,
                    Some(&logits),
                    CheckpointKind::Turn,
                )
            },
        )?;
        wait_for_writes();

        let conv_of = |restored: &RestoredDiskSnapshot| -> Result<f32> {
            let Some(LayerCache::Inkling2(cache)) = &restored.cache[0] else {
                panic!("restored layer is not an Inkling 2 cache");
            };
            let (_, visits) = cache.export_tensors()?;
            Ok(row_values(visits[0].1[0].as_ref().unwrap())[0])
        };
        let full = load_best_snapshot(dir, "a", &tokens, &images, true, &cpu)?.unwrap();
        assert_eq!(full.reused, 3000);
        assert!(full.has_embedded_prompt);
        assert_eq!(conv_of(&full)?, 3000.0);
        assert!(matches!(
            full.speculative_cache,
            Some(SpeculativeCache::DSpark(_))
        ));

        // Another image at the same place: only the state before it is valid.
        let other = [image(9)];
        let cut = load_best_snapshot(dir, "a", &tokens, &other, true, &cpu)?.unwrap();
        assert_eq!(cut.reused, 2048);
        assert!(!cut.has_embedded_prompt);
        assert_eq!(conv_of(&cut)?, 2048.0);
        let Some(SpeculativeCache::DSpark(draft)) = &cut.speculative_cache else {
            panic!("restored draft state is missing");
        };
        let (position, layers, f_rnn) = draft.export_tensors()?;
        assert_eq!(position, 2048);
        assert_eq!(layers[0].as_ref().unwrap().0.dims(), [1, 1, 2048, 4]);
        assert_eq!(row_values(&f_rnn.unwrap())[0], 2048.0);

        // Without the draft, the same files restore the target model alone.
        let plain = load_best_snapshot(dir, "a", &tokens, &images, false, &cpu)?.unwrap();
        assert_eq!(plain.reused, 3000);
        assert!(plain.speculative_cache.is_none());
        Ok(())
    }

    #[test]
    fn pruning_removes_old_format_files_and_the_far_end_of_the_oldest_prompt() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let dir = dir.path();
        let cpu = Device::Cpu;
        let tokens: Vec<u32> = (0..4096).collect();
        let cache = attention(4096);
        save_snapshot(
            dir,
            GIB,
            source("old", &tokens, &cache, None, CheckpointKind::Turn),
        )?;
        wait_for_writes();
        let old_files: Vec<String> = list_dir(dir).into_keys().collect();
        set_modified(
            dir,
            &old_files,
            SystemTime::now() - Duration::from_secs(3_600),
        );
        let cache = attention(2048);
        save_snapshot(
            dir,
            GIB,
            source("new", &tokens[..2048], &cache, None, CheckpointKind::Turn),
        )?;
        wait_for_writes();
        fs::write(dir.join("kv_0123456789abcdef_4096.bin"), [0u8; 64])?;
        fs::write(dir.join("kv_0123456789abcdef_4096.meta.json"), b"{}")?;
        assert_eq!(block_files(dir), 6);

        // Room for four of the six blocks.
        let block_bytes = 1024 * 2 * 2 * 2 * 4 * 2;
        prune(dir, 4 * block_bytes + block_bytes / 2, 1024);
        let files = list_dir(dir);
        assert!(!files.keys().any(|name| is_legacy_snapshot(name)));
        assert_eq!(block_files(dir), 4);
        let new = load_best_snapshot(dir, "new", &tokens, &[], false, &cpu)?.unwrap();
        assert_eq!(new.reused, 2048);
        let old = load_best_snapshot(dir, "old", &tokens, &[], false, &cpu)?.unwrap();
        assert_eq!(old.reused, 2048);
        Ok(())
    }

    #[test]
    fn a_prompt_larger_than_the_store_keeps_only_the_part_that_fits() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let dir = dir.path();
        let cpu = Device::Cpu;
        let tokens: Vec<u32> = (0..4096).collect();
        let cache = attention(4096);
        // Four blocks of rows, room for two and a half.
        let block_bytes = 1024 * 2 * 2 * 2 * 4 * 2;
        let limit = 2 * block_bytes + block_bytes / 2;
        for _ in 0..2 {
            save_snapshot(
                dir,
                limit,
                source("a", &tokens, &cache, None, CheckpointKind::Turn),
            )?;
            wait_for_writes();
            // Nothing past the limit is written, so nothing is pruned either.
            assert_eq!(block_files(dir), 2);
            assert!(stored_checkpoints(&list_names(dir)).is_empty());
        }
        let head = load_best_snapshot(dir, "a", &tokens, &[], false, &cpu)?.unwrap();
        assert_eq!(head.reused, 2048);
        Ok(())
    }

    #[test]
    fn prefix_tags_are_stored_with_checkpoints_and_listed_without_the_prompt() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let dir = dir.path();
        let tokens: Vec<u32> = (0..5000).collect();
        let tag = |tag, tokens| StoredPrefixTag { tag, tokens };

        // A tag past the saved position names a prefix this state does not hold.
        let tags = [tag(11, 1500), tag(12, 3000), tag(13, 3500)];
        let cache = attention(3000);
        save_snapshot(
            dir,
            GIB,
            SnapshotSource {
                prefix_tags: &tags,
                ..source("a", &tokens[..3000], &cache, None, CheckpointKind::Turn)
            },
        )?;
        wait_for_writes();
        let revision = store_revision();
        let listed = disk_prompt_cache_inventory(dir, 512);
        let entry = |tag, tokens| PromptCacheInventoryEntry {
            scope: "a".into(),
            tag,
            tokens,
            on_disk: true,
            has_draft: false,
        };
        assert_eq!(listed.len(), 2);
        assert!(listed.contains(&entry(11, 1500)) && listed.contains(&entry(12, 3000)));
        let stored = stored_checkpoints(&list_names(dir));
        let meta: CheckpointMeta =
            serde_json::from_slice(&fs::read(dir.join(format!("{}.json", stored[0].stem)))?)?;
        assert_eq!(meta.scope.as_deref(), Some("a"));
        assert_eq!(meta.prefix_tags, [tag(11, 1500), tag(12, 3000)]);

        // The next turn names the old prompt again and itself. Each scope and
        // tag is listed once, and a write changes the revision.
        let tags = [tag(12, 3000), tag(14, 5000)];
        let cache = attention(5000);
        save_snapshot(
            dir,
            GIB,
            SnapshotSource {
                prefix_tags: &tags,
                ..source("a", &tokens, &cache, None, CheckpointKind::Turn)
            },
        )?;
        wait_for_writes();
        assert_ne!(store_revision(), revision);
        let listed = disk_prompt_cache_inventory(dir, 512);
        assert_eq!(listed.len(), 3);
        for expected in [entry(11, 1500), entry(12, 3000), entry(14, 5000)] {
            assert!(listed.contains(&expected));
        }
        assert_eq!(disk_prompt_cache_inventory(dir, 1).len(), 1);

        // Untagged saves list nothing and store no scope.
        let other = tempfile::tempdir()?;
        save_snapshot(
            other.path(),
            GIB,
            source(
                "a",
                &tokens[..3000],
                &attention(3000),
                None,
                CheckpointKind::Turn,
            ),
        )?;
        wait_for_writes();
        assert!(disk_prompt_cache_inventory(other.path(), 512).is_empty());
        Ok(())
    }

    #[test]
    fn a_checkpoint_written_before_prefix_tags_still_loads() -> Result<()> {
        let old = r#"{"version":3,"layout":"0123456789abcdef0123456789abcdef","position":3000,
            "has_embedded_prompt":false,"fixed_cache_allocation_tokens":0,"fixed":[],
            "tail_tokens":952,"tail_offset":0,"logits":null,"bin_bytes":60928,
            "saved_at_unix_secs":1795673954}"#;
        let meta: CheckpointMeta = serde_json::from_str(old)?;
        assert_eq!((meta.position, meta.tail_tokens), (3000, 952));
        assert!(meta.scope.is_none() && meta.prefix_tags.is_empty());
        // Written back, it is still in the old form.
        let wire = serde_json::to_value(&meta)?;
        assert!(wire.get("scope").is_none() && wire.get("prefix_tags").is_none());
        Ok(())
    }

    #[test]
    fn automatic_limit_scales_with_drive_size_and_free_space() {
        let gib = GIB;
        assert_eq!(
            automatic_disk_kv_cache_limit_bytes(256 * gib, 150 * gib),
            12 * gib
        );
        assert_eq!(
            automatic_disk_kv_cache_limit_bytes(512 * gib, 300 * gib),
            25 * gib
        );
        assert_eq!(
            automatic_disk_kv_cache_limit_bytes(1024 * gib, 600 * gib),
            51 * gib
        );
        assert_eq!(
            automatic_disk_kv_cache_limit_bytes(4096 * gib, 2000 * gib),
            64 * gib
        );
        assert_eq!(
            automatic_disk_kv_cache_limit_bytes(2048 * gib, 16 * gib),
            4 * gib
        );
        assert_eq!(automatic_disk_kv_cache_limit_bytes(2048 * gib, 4 * gib), 0);
    }

    #[test]
    fn sliding_window_layer_keeps_stable_layout_across_window_boundary() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let dir = dir.path();
        let cpu = Device::Cpu;
        let tokens: Vec<u32> = (0..5000).collect();
        let sliding_mask = [false, true];
        let window = 3000usize;

        // Position 2048 < window: layer 1 still holds all 2048 rows, yet must
        // stay classified as Fixed because it is a sliding-window layer.
        let short_cache = vec![
            Some(LayerCache::Attention(KvCache::F16 {
                k: rows(2048, 2, 0.0),
                v: rows(2048, 2, 0.5),
            })),
            Some(LayerCache::Attention(KvCache::F16 {
                k: rows(2048, 2, 1.0),
                v: rows(2048, 2, 1.5),
            })),
        ];
        save_snapshot(
            dir,
            GIB,
            SnapshotSource {
                sliding_layers: &sliding_mask,
                ..source(
                    "a",
                    &tokens[..2048],
                    &short_cache,
                    None,
                    CheckpointKind::Grid,
                )
            },
        )?;
        wait_for_writes();

        // Position 4096 > window: layer 1 is trimmed to `window` rows. Must
        // reuse the same layout_id and append blocks onto the existing chain.
        let long_cache = vec![
            Some(LayerCache::Attention(KvCache::F16 {
                k: rows(4096, 2, 0.0),
                v: rows(4096, 2, 0.5),
            })),
            Some(LayerCache::Attention(KvCache::F16 {
                k: rows(window, 2, 1.0),
                v: rows(window, 2, 1.5),
            })),
        ];
        save_snapshot(
            dir,
            GIB,
            SnapshotSource {
                sliding_layers: &sliding_mask,
                ..source(
                    "a",
                    &tokens[..4096],
                    &long_cache,
                    None,
                    CheckpointKind::Turn,
                )
            },
        )?;
        wait_for_writes();

        let manifest = Manifest::load(dir).expect("manifest exists");
        assert_eq!(manifest.layouts.len(), 1);
        assert_eq!(block_files(dir), 4);

        // Diverging at token 3000 resumes from the 2048 grid checkpoint.
        let mut changed = tokens.clone();
        changed[3000] = 9_999_999;
        let cut = load_best_snapshot(dir, "a", &changed, &[], false, &cpu)?.unwrap();
        assert_eq!(cut.reused, 2048);
        Ok(())
    }

    #[test]
    fn file_fingerprint_distinguishes_edited_files() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let a = dir.path().join("a.gguf");
        let b = dir.path().join("b.gguf");
        let c = dir.path().join("c.gguf");
        let d = dir.path().join("d.gguf");
        let mut data = vec![0x42u8; 600 * 1024];
        fs::write(&a, &data)?;
        // Edit near the header.
        data[16] ^= 0xff;
        fs::write(&b, &data)?;
        // Restore header, edit near the middle.
        data[16] ^= 0xff;
        let mid = data.len() / 2;
        data[mid] ^= 0xff;
        fs::write(&c, &data)?;
        // Restore middle, edit near the tail.
        data[mid] ^= 0xff;
        let last = data.len() - 16;
        data[last] ^= 0xff;
        fs::write(&d, &data)?;

        let fp_a = file_fingerprint(&a).expect("fp a");
        let fp_b = file_fingerprint(&b).expect("fp b");
        let fp_c = file_fingerprint(&c).expect("fp c");
        let fp_d = file_fingerprint(&d).expect("fp d");
        assert_eq!(fp_a.len(), 16);
        assert_ne!(fp_a, fp_b);
        assert_ne!(fp_a, fp_c);
        assert_ne!(fp_a, fp_d);
        assert_ne!(fp_b, fp_c);
        assert_ne!(fp_c, fp_d);
        Ok(())
    }

    #[test]
    fn pure_attention_uses_coarse_checkpoint_interval() {
        assert_eq!(checkpoint_interval_for(40_000, 0), 16_384);
        assert!(checkpoint_interval_for(40_000, 172 * 1024 * 1024) >= 16_384);
    }

    #[test]
    fn truncated_latest_checkpoint_falls_back_to_earlier_checkpoint() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let dir = dir.path();
        let cpu = Device::Cpu;
        let tokens: Vec<u32> = (0..4000).collect();
        let sliding_mask = [false, true];
        let state = |position: usize| {
            vec![
                Some(LayerCache::Attention(KvCache::F16 {
                    k: rows(position, 2, 0.0),
                    v: rows(position, 2, 0.5),
                })),
                Some(LayerCache::Attention(KvCache::F16 {
                    k: rows(16, 2, position as f32),
                    v: rows(16, 2, position as f32 + 0.5),
                })),
            ]
        };
        let s1 = state(2048);
        save_snapshot(
            dir,
            GIB,
            SnapshotSource {
                sliding_layers: &sliding_mask,
                ..source("a", &tokens[..2048], &s1, None, CheckpointKind::Grid)
            },
        )?;
        let s2 = state(3000);
        save_snapshot(
            dir,
            GIB,
            SnapshotSource {
                sliding_layers: &sliding_mask,
                ..source("a", &tokens[..3000], &s2, None, CheckpointKind::Turn)
            },
        )?;
        wait_for_writes();

        // Corrupt (truncate) the 3000 checkpoint's binary payload.
        let latest_bin = list_names(dir)
            .into_iter()
            .find(|name| name.starts_with("ckp_000003000_") && name.ends_with(".bin"))
            .expect("3000 checkpoint exists");
        fs::write(dir.join(&latest_bin), [0u8; 4])?;

        // Restore must skip the truncated 3000 checkpoint and resume at 2048.
        let restored = load_best_snapshot(dir, "a", &tokens, &[], false, &cpu)?.unwrap();
        assert_eq!(restored.reused, 2048);
        Ok(())
    }

    #[test]
    fn inventory_skips_checkpoints_whose_blocks_were_pruned_or_truncated() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let dir = dir.path();
        let tokens: Vec<u32> = (0..3000).collect();
        let cache = attention(3000);
        let tags = [StoredPrefixTag {
            tag: 42,
            tokens: 3000,
        }];
        save_snapshot(
            dir,
            GIB,
            SnapshotSource {
                prefix_tags: &tags,
                ..source("s_user", &tokens, &cache, None, CheckpointKind::Turn)
            },
        )?;
        wait_for_writes();
        assert_eq!(disk_prompt_cache_inventory(dir, 16).len(), 1);

        // Removing the far-end block makes the checkpoint un-restorable, so
        // inventory must immediately stop advertising it.
        let last_blk = list_names(dir)
            .into_iter()
            .find(|name| name.starts_with("blk_0000001_"))
            .expect("second block exists");
        fs::remove_file(dir.join(last_blk))?;
        assert!(disk_prompt_cache_inventory(dir, 16).is_empty());
        Ok(())
    }

    #[test]
    fn available_resume_positions_and_exact_restore_work_without_logits() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let dir = dir.path();
        let cpu = Device::Cpu;
        let tokens: Vec<u32> = (0..3000).collect();
        let cache = attention(3000);
        // Non-tail split stage saves with logits = None.
        save_snapshot(
            dir,
            GIB,
            source("s_head", &tokens, &cache, None, CheckpointKind::Turn),
        )?;
        wait_for_writes();

        // Tail (require_logits_at_end = true) cannot resume at 3000 without logits,
        // only at block boundaries 1024 and 2048.
        assert_eq!(
            available_resume_positions(dir, "s_head", &tokens, &[], false, true),
            vec![1024, 2048]
        );
        // Head/Middle (require_logits_at_end = false) can resume at 1024, 2048, or 3000.
        assert_eq!(
            available_resume_positions(dir, "s_head", &tokens, &[], false, false),
            vec![1024, 2048, 3000]
        );
        let exact = load_snapshot_at(dir, "s_head", &tokens, &[], false, 3000, false, &cpu)?
            .expect("exact non-tail restore succeeds");
        assert_eq!(exact.reused, 3000);
        let cut = load_snapshot_at(dir, "s_head", &tokens, &[], false, 1024, false, &cpu)?
            .expect("exact block restore succeeds");
        assert_eq!(cut.reused, 1024);
        Ok(())
    }

    #[test]
    fn prune_sweeps_orphaned_checkpoints_and_reserved_scope_is_hidden_and_purged() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let dir = dir.path();
        let tokens: Vec<u32> = (0..3000).collect();
        let cache = attention(3000);
        let tags = [StoredPrefixTag {
            tag: 99,
            tokens: 3000,
        }];
        save_snapshot(
            dir,
            GIB,
            SnapshotSource {
                prefix_tags: &tags,
                ..source(
                    "reserved:private",
                    &tokens,
                    &cache,
                    None,
                    CheckpointKind::Turn,
                )
            },
        )?;
        wait_for_writes();
        // Reserved scopes must never appear in disk inventory.
        assert!(disk_prompt_cache_inventory(dir, 16).is_empty());
        assert_eq!(stored_checkpoints(&list_names(dir)).len(), 1);
        purge_scope(dir, "reserved:private");
        assert!(stored_checkpoints(&list_names(dir)).is_empty());
        assert!(
            available_resume_positions(dir, "reserved:private", &tokens, &[], false, false)
                .is_empty()
        );
        assert!(
            load_snapshot_at(
                dir,
                "reserved:private",
                &tokens,
                &[],
                false,
                tokens.len(),
                false,
                &Device::Cpu,
            )?
            .is_none()
        );

        // Save a regular checkpoint, delete its last block, and verify prune()
        // sweeps the orphaned checkpoint even when total bytes <= max_bytes.
        save_snapshot(
            dir,
            GIB,
            SnapshotSource {
                prefix_tags: &tags,
                ..source("public_user", &tokens, &cache, None, CheckpointKind::Turn)
            },
        )?;
        wait_for_writes();
        assert_eq!(stored_checkpoints(&list_names(dir)).len(), 1);
        let blocks: Vec<String> = list_names(dir)
            .into_iter()
            .filter(|name| name.starts_with("blk_0000001_"))
            .collect();
        assert_eq!(blocks.len(), 1);
        fs::remove_file(dir.join(&blocks[0]))?;
        let block_tokens = Manifest::load(dir).unwrap().block_tokens;
        prune(dir, GIB, block_tokens);
        assert!(stored_checkpoints(&list_names(dir)).is_empty());
        Ok(())
    }

    #[test]
    fn crc32_matches_ieee_standard_test_vector() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0x0000_0000);
    }

    #[test]
    fn bit_flip_or_padding_in_disk_block_or_checkpoint_is_rejected() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let dir = dir.path();
        let cpu = Device::Cpu;
        let tokens: Vec<u32> = (0..3000).collect();
        let sliding_mask = [false, true];
        let cache = vec![
            Some(LayerCache::Attention(KvCache::F16 {
                k: rows(3000, 2, 0.0),
                v: rows(3000, 2, 0.5),
            })),
            Some(LayerCache::Attention(KvCache::F16 {
                k: rows(16, 2, 3.0),
                v: rows(16, 2, 3.5),
            })),
        ];
        let logits = Tensor::from_vec(vec![0.25f32, -0.5, 1.0], (1, 3), &cpu)?;
        save_snapshot(
            dir,
            GIB,
            SnapshotSource {
                sliding_layers: &sliding_mask,
                ..source("a", &tokens, &cache, Some(&logits), CheckpointKind::Turn)
            },
        )?;
        wait_for_writes();

        // No temporary files should remain after atomic writes.
        assert!(
            !list_names(dir).iter().any(|name| name.ends_with(".tmp")),
            "atomic write left temporary files behind"
        );
        assert!(load_best_snapshot(dir, "a", &tokens, &[], false, &cpu)?.is_some());

        // 1. Single-bit flip in checkpoint .bin payload must fail checksum verification.
        let ckp_bin = list_names(dir)
            .into_iter()
            .find(|name| name.starts_with("ckp_") && name.ends_with(".bin"))
            .expect("checkpoint bin exists");
        let ckp_path = dir.join(&ckp_bin);
        let original_ckp = fs::read(&ckp_path)?;
        let mut flipped_ckp = original_ckp.clone();
        flipped_ckp[0] ^= 0x01;
        fs::write(&ckp_path, &flipped_ckp)?;
        let err = load_best_snapshot(dir, "a", &tokens, &[], false, &cpu)
            .err()
            .expect("bit-flipped checkpoint must fail");
        assert!(err.to_string().contains("checksum mismatch"), "{err}");
        fs::write(&ckp_path, &original_ckp)?;

        // 2. Single-bit flip in block .bin row payload must fail slot checksum verification.
        let blk_name = list_names(dir)
            .into_iter()
            .find(|name| name.starts_with("blk_0000000_"))
            .expect("first block exists");
        let blk_path = dir.join(&blk_name);
        let original_blk = fs::read(&blk_path)?;
        let mut flipped_blk = original_blk.clone();
        flipped_blk[17] ^= 0x80;
        fs::write(&blk_path, &flipped_blk)?;
        let err = load_best_snapshot(dir, "a", &tokens, &[], false, &cpu)
            .err()
            .expect("bit-flipped block payload must fail");
        assert!(err.to_string().contains("checksum mismatch"), "{err}");

        // 3. Single-bit flip in block trailer must fail trailer verification.
        let mut flipped_trailer = original_blk.clone();
        let trailer_byte = flipped_trailer.len() - 10;
        flipped_trailer[trailer_byte] ^= 0x01;
        fs::write(&blk_path, &flipped_trailer)?;
        let err = load_best_snapshot(dir, "a", &tokens, &[], false, &cpu)
            .err()
            .expect("corrupted block trailer must fail");
        assert!(err.to_string().contains("checksum mismatch"), "{err}");

        // 4. Oversized / padded block file must be rejected by exact length check.
        let mut padded_blk = original_blk.clone();
        padded_blk.push(0u8);
        fs::write(&blk_path, &padded_blk)?;
        let err = load_best_snapshot(dir, "a", &tokens, &[], false, &cpu)
            .err()
            .expect("padded block file must fail");
        assert!(err.to_string().contains("unexpected length"), "{err}");

        // Restoring original block recovers cleanly.
        fs::write(&blk_path, &original_blk)?;
        assert_eq!(
            load_best_snapshot(dir, "a", &tokens, &[], false, &cpu)?
                .unwrap()
                .reused,
            3000
        );
        Ok(())
    }

    #[test]
    fn concurrent_manifest_saves_preserve_all_layouts_and_interval_keys() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let dir_path = dir.path().to_path_buf();
        let tokens: Vec<u32> = (0..2048).collect();
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for heads in 1usize..=4 {
                let dir_ref = dir_path.clone();
                let tokens_ref = tokens.clone();
                handles.push(scope.spawn(move || -> Result<()> {
                    let cache = vec![Some(LayerCache::Attention(KvCache::F16 {
                        k: rows(2048, heads, 0.0),
                        v: rows(2048, heads, 0.5),
                    }))];
                    // Pass draft=true with speculative=None to also verify C1 interval key normalization.
                    save_snapshot(
                        &dir_ref,
                        GIB,
                        SnapshotSource {
                            draft: true,
                            speculative: None,
                            ..source("user", &tokens_ref, &cache, None, CheckpointKind::Turn)
                        },
                    )
                }));
            }
            for handle in handles {
                handle.join().unwrap()?;
            }
            Ok::<(), anyhow::Error>(())
        })?;
        wait_for_writes();
        let manifest = Manifest::load(&dir_path).expect("manifest loads cleanly");
        assert_eq!(manifest.layouts.len(), 4);
        assert!(manifest.layouts.iter().all(|l| l.layout.draft.is_none()));
        assert_eq!(checkpoint_interval(&dir_path, false), 16_384);
        Ok(())
    }

    #[test]
    fn same_position_checkpoint_upgrades_kind_logits_and_tags_cleanly() -> Result<()> {
        use std::sync::Arc;
        let dir = tempfile::tempdir()?;
        let cpu = Device::Cpu;
        let tokens: Vec<u32> = (0..5_120).collect();
        let pos = 4_096usize;
        let cache = vec![
            Some(LayerCache::Attention(KvCache::F16 {
                k: rows(pos, 1, 0.0),
                v: rows(pos, 1, 0.5),
            })),
            Some(LayerCache::DeltaNet(DeltaNetCache {
                conv_state: Tensor::zeros((1, 4, 4), DType::F32, &cpu)?,
                recurrent_state: Tensor::zeros((1, 2, 4, 4), DType::F32, &cpu)?,
                state_owner: Arc::new(()),
                speculative_state: None,
            })),
        ];
        let logits = Tensor::new(&[0.25f32, 0.75], &cpu)?;
        let turn_tag = StoredPrefixTag {
            tag: 0x1111_2222_3333_4444u64,
            tokens: pos,
        };
        let shared_tag = StoredPrefixTag {
            tag: 0x5555_6666_7777_8888u64,
            tokens: pos,
        };

        // 1. Write a Grid checkpoint at 4096 (no logits, no tags).
        save_snapshot(
            dir.path(),
            GIB,
            SnapshotSource {
                ..source("alice", &tokens[..pos], &cache, None, CheckpointKind::Grid)
            },
        )?;
        wait_for_writes();
        assert!(
            load_best_snapshot(dir.path(), "alice", &tokens[..pos], &[], false, &cpu)?.is_none(),
            "Grid checkpoint at exact end has no logits"
        );

        // 2. Write a Turn checkpoint with logits and prefix_tag at the SAME position 4096.
        save_snapshot(
            dir.path(),
            GIB,
            SnapshotSource {
                prefix_tags: &[turn_tag],
                ..source(
                    "alice",
                    &tokens[..pos],
                    &cache,
                    Some(&logits),
                    CheckpointKind::Turn,
                )
            },
        )?;
        wait_for_writes();
        let restored = load_best_snapshot(dir.path(), "alice", &tokens[..pos], &[], false, &cpu)?
            .expect("Turn checkpoint must upgrade Grid at 4096");
        assert_eq!(restored.reused, pos);
        assert!(restored.logits.is_some());
        let inv = disk_prompt_cache_inventory(dir.path(), 16);
        assert!(inv.iter().any(|entry| entry.tag == turn_tag.tag));
        // The weaker Grid checkpoint at 4096 was retired.
        let names = list_names(dir.path());
        assert!(
            !names.iter().any(|n| n.starts_with("ckp_000004096_g_")),
            "Grid checkpoint should be superseded by Turn: {names:?}"
        );

        // 3. Upgrade Turn -> Shared at the SAME position 4096 with an additional tag,
        // then write newer Turn checkpoints to trigger TURN_CHECKPOINTS_KEPT turnover.
        save_snapshot(
            dir.path(),
            GIB,
            SnapshotSource {
                prefix_tags: &[shared_tag],
                ..source(
                    "alice",
                    &tokens[..pos],
                    &cache,
                    Some(&logits),
                    CheckpointKind::Shared,
                )
            },
        )?;
        wait_for_writes();
        for extra in [pos + 64, pos + 128, pos + 192] {
            let longer_cache = vec![
                Some(LayerCache::Attention(KvCache::F16 {
                    k: rows(extra, 1, 0.0),
                    v: rows(extra, 1, 0.5),
                })),
                Some(LayerCache::DeltaNet(DeltaNetCache {
                    conv_state: Tensor::zeros((1, 4, 4), DType::F32, &cpu)?,
                    recurrent_state: Tensor::zeros((1, 2, 4, 4), DType::F32, &cpu)?,
                    state_owner: Arc::new(()),
                    speculative_state: None,
                })),
            ];
            save_snapshot(
                dir.path(),
                GIB,
                SnapshotSource {
                    ..source(
                        "alice",
                        &tokens[..extra],
                        &longer_cache,
                        Some(&logits),
                        CheckpointKind::Turn,
                    )
                },
            )?;
            wait_for_writes();
        }
        // The Shared checkpoint at 4096 must survive Turn turnover and preserve both tags.
        let shared_restored =
            load_best_snapshot(dir.path(), "alice", &tokens[..pos], &[], false, &cpu)?
                .expect("Shared checkpoint at 4096 must survive Turn turnover");
        assert_eq!(shared_restored.reused, pos);
        assert!(shared_restored.logits.is_some());
        let inv = disk_prompt_cache_inventory(dir.path(), 16);
        assert!(inv.iter().any(|entry| entry.tag == turn_tag.tag));
        assert!(inv.iter().any(|entry| entry.tag == shared_tag.tag));
        Ok(())
    }

    #[test]
    fn file_fingerprint_hashes_all_gguf_shards() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let shard1 = dir.path().join("model-00001-of-00002.gguf");
        let shard2 = dir.path().join("model-00002-of-00002.gguf");
        fs::write(&shard1, vec![0xAAu8; 1024])?;
        // Missing shard 2 fails closed rather than fingerprinting only shard 1.
        assert!(file_fingerprint(&shard1).is_none());

        fs::write(&shard2, vec![0xBBu8; 1024])?;
        let fp_initial = file_fingerprint(&shard1).expect("both shards present");
        assert_eq!(file_fingerprint(&shard1), Some(fp_initial.clone()));

        // Modifying ONLY shard 2 must change the model fingerprint.
        fs::write(&shard2, vec![0xCCu8; 1024])?;
        let fp_edited_shard2 = file_fingerprint(&shard1).expect("edited shard 2");
        assert_ne!(fp_initial, fp_edited_shard2);
        Ok(())
    }

    #[test]
    fn missing_middle_block_hides_inventory_prunes_checkpoint_and_blocks_stranded_save()
    -> Result<()> {
        let dir = tempfile::tempdir()?;
        let dir = dir.path();
        let cpu = Device::Cpu;
        let tokens: Vec<u32> = (0..3_200).collect();
        let cache = attention(tokens.len());
        let logits = Tensor::from_vec(vec![0.1f32, 0.2, 0.9], (1, 3), &cpu)?;
        let tag = StoredPrefixTag {
            tag: 0xABCD_EF01_2345_6789u64,
            tokens: tokens.len(),
        };

        // 3200 tokens = 3 whole blocks (blk_0, blk_1, blk_2) + 128 tail tokens.
        save_snapshot(
            dir,
            GIB,
            SnapshotSource {
                prefix_tags: &[tag],
                ..source(
                    "alice",
                    &tokens,
                    &cache,
                    Some(&logits),
                    CheckpointKind::Turn,
                )
            },
        )?;
        wait_for_writes();
        assert_eq!(block_files(dir), 3);
        assert_eq!(disk_prompt_cache_inventory(dir, 16).len(), 1);

        // Delete the middle block (blk_1) while keeping blk_0 and blk_2 intact.
        let middle_block = list_dir(dir)
            .keys()
            .find(|name| parse_block(name) == Some(1))
            .cloned()
            .expect("blk_1 exists");
        fs::remove_file(dir.join(&middle_block))?;

        // 1. Inventory must hide checkpoints missing any required middle block.
        assert!(
            disk_prompt_cache_inventory(dir, 16).is_empty(),
            "checkpoint with missing middle block must not be advertised"
        );

        // 2. A queued SaveJob whose prerequisite middle block is missing on disk
        // must skip writing a stranded checkpoint.
        let manifest = Manifest::load(dir).expect("manifest exists");
        let existing_ckp_stem = list_dir(dir)
            .keys()
            .find_map(|name| {
                name.strip_suffix(".json")
                    .and_then(parse_checkpoint_stem)
                    .map(|c| c.stem)
            })
            .expect("original checkpoint exists");
        let existing_meta: CheckpointMeta =
            serde_json::from_slice(&fs::read(dir.join(format!("{existing_ckp_stem}.json")))?)?;
        let stranded_stem = "ckp_000003200_t_stranded".to_string();
        let mut stranded_job = SaveJob {
            dir: dir.to_path_buf(),
            max_bytes: GIB,
            block_tokens: manifest.block_tokens,
            shapes: Vec::new(),
            runs: Vec::new(),
            blocks: Vec::new(),
            checkpoint: Some(CheckpointWrite {
                stem: stranded_stem.clone(),
                meta: existing_meta,
                fixed: Vec::new(),
                logits: None,
            }),
            superseded: vec![existing_ckp_stem.clone()],
            chain: Vec::new(),
            position: tokens.len(),
            kind: CheckpointKind::Turn,
            extract: Duration::ZERO,
        };
        let (_, checkpoint_bytes, wrote_checkpoint) = stranded_job.write()?;
        assert!(!wrote_checkpoint);
        assert_eq!(checkpoint_bytes, 0);
        assert!(!dir.join(format!("{stranded_stem}.json")).exists());
        assert!(!dir.join(format!("{stranded_stem}.bin")).exists());

        // 3. Pruning sweeps the orphaned checkpoint whose middle block is gone.
        prune(dir, GIB, 0);
        assert!(
            !dir.join(format!("{existing_ckp_stem}.json")).exists(),
            "orphaned checkpoint with missing middle block must be pruned"
        );
        assert!(!dir.join(format!("{existing_ckp_stem}.bin")).exists());
        Ok(())
    }

    #[test]
    fn prune_root_enforces_global_byte_cap_across_multiple_model_subdirs() -> Result<()> {
        let root = tempfile::tempdir()?;
        let model_a = root.path().join("model_a");
        let model_b = root.path().join("model_b");
        let tokens_a: Vec<u32> = (0..2_500).collect();
        let tokens_b: Vec<u32> = (10_000..12_500).collect();
        let cache = attention(2_500);

        save_snapshot(
            &model_a,
            GIB,
            source("alice", &tokens_a, &cache, None, CheckpointKind::Turn),
        )?;
        wait_for_writes();
        // Backdate model_a so global pruning evicts model_a before model_b.
        let older = SystemTime::now() - Duration::from_secs(120);
        let a_names: Vec<String> = list_dir(&model_a).into_keys().collect();
        set_modified(&model_a, &a_names, older);

        save_snapshot(
            &model_b,
            GIB,
            source("bob", &tokens_b, &cache, None, CheckpointKind::Turn),
        )?;
        wait_for_writes();

        let bytes_a: u64 = list_dir(&model_a).values().map(|f| f.size).sum();
        let bytes_b: u64 = list_dir(&model_b).values().map(|f| f.size).sum();
        assert!(bytes_a > 0 && bytes_b > 0);

        // Cap below combined total (bytes_a + bytes_b) but above bytes_b alone.
        let global_cap = bytes_b + bytes_a / 2;
        prune_root(root.path(), global_cap, Some((&model_b, 0)));

        let after_a: u64 = list_dir(&model_a).values().map(|f| f.size).sum();
        let after_b: u64 = list_dir(&model_b).values().map(|f| f.size).sum();
        assert!(
            after_a + after_b <= global_cap,
            "combined bytes ({} + {}) must not exceed global cap {global_cap}",
            after_a,
            after_b
        );
        assert_eq!(after_b, bytes_b, "newer model_b should remain intact");
        assert!(after_a < bytes_a, "older model_a should be pruned first");
        Ok(())
    }

    #[test]
    fn purge_scope_removes_untagged_checkpoints_and_all_middle_blocks() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let dir = dir.path();
        let cpu = Device::Cpu;
        let tokens_a: Vec<u32> = (0..3_200).collect();
        let tokens_b: Vec<u32> = (10_000..13_200).collect();
        let cache = attention(3_200);
        let logits = Tensor::from_vec(vec![0.1f32, 0.9], (1, 2), &cpu)?;

        // Save with EMPTY prefix_tags (untagged) across 3 blocks + checkpoint.
        save_snapshot(
            dir,
            GIB,
            source(
                "alice",
                &tokens_a,
                &cache,
                Some(&logits),
                CheckpointKind::Turn,
            ),
        )?;
        save_snapshot(
            dir,
            GIB,
            source(
                "bob",
                &tokens_b,
                &cache,
                Some(&logits),
                CheckpointKind::Turn,
            ),
        )?;
        wait_for_writes();
        assert_eq!(block_files(dir), 6);

        purge_scope(dir, "alice");
        assert_eq!(
            block_files(dir),
            3,
            "all 3 blocks of untagged scope 'alice' (including middle block) must be removed"
        );
        assert!(load_best_snapshot(dir, "alice", &tokens_a, &[], false, &cpu)?.is_none());
        let bob = load_best_snapshot(dir, "bob", &tokens_b, &[], false, &cpu)?
            .expect("peer scope 'bob' must remain intact");
        assert_eq!(bob.reused, tokens_b.len());
        Ok(())
    }

    #[test]
    fn corrupted_manifest_zero_dim_or_overflow_returns_none_without_panicking() -> Result<()> {
        let cpu = Device::Cpu;
        let tokens: Vec<u32> = (0..2_048).collect();
        assert!(RowShape::f16(0, 64).checked_values_per_row().is_none());
        assert!(RowShape::f16(2, 0).checked_values_per_row().is_none());
        assert!(
            RowShape::f16(usize::MAX, 2)
                .checked_bytes_per_token()
                .is_none()
        );

        let corrupt_manifests = [
            // head_dim == 0
            serde_json::json!({
                "version": FORMAT_VERSION,
                "block_tokens": 1024,
                "layouts": [{
                    "id": "l0",
                    "layout": {
                        "layers": [{ "Attention": { "k": { "heads": 2, "head_dim": 0 }, "v": { "heads": 2, "head_dim": 4 } } }],
                        "draft": null
                    },
                    "row_bytes_per_token": 16,
                    "checkpoint_interval": 1024,
                    "fixed_cache_allocation_tokens": 0
                }]
            }),
            // heads == 0
            serde_json::json!({
                "version": FORMAT_VERSION,
                "block_tokens": 1024,
                "layouts": [{
                    "id": "l0",
                    "layout": {
                        "layers": [{ "Attention": { "k": { "heads": 0, "head_dim": 4 }, "v": { "heads": 2, "head_dim": 4 } } }],
                        "draft": null
                    },
                    "row_bytes_per_token": 16,
                    "checkpoint_interval": 1024,
                    "fixed_cache_allocation_tokens": 0
                }]
            }),
            // checkpoint_interval == 0
            serde_json::json!({
                "version": FORMAT_VERSION,
                "block_tokens": 1024,
                "layouts": [{
                    "id": "l0",
                    "layout": {
                        "layers": [{ "Attention": { "k": { "heads": 2, "head_dim": 4 }, "v": { "heads": 2, "head_dim": 4 } } }],
                        "draft": null
                    },
                    "row_bytes_per_token": 32,
                    "checkpoint_interval": 0,
                    "fixed_cache_allocation_tokens": 0
                }]
            }),
            // row_bytes_per_token mismatch / overflow
            serde_json::json!({
                "version": FORMAT_VERSION,
                "block_tokens": 1024,
                "layouts": [{
                    "id": "l0",
                    "layout": {
                        "layers": [{ "Attention": { "k": { "heads": 2, "head_dim": 4 }, "v": { "heads": 2, "head_dim": 4 } } }],
                        "draft": null
                    },
                    "row_bytes_per_token": 999999,
                    "checkpoint_interval": 1024,
                    "fixed_cache_allocation_tokens": 0
                }]
            }),
        ];

        for (idx, payload) in corrupt_manifests.into_iter().enumerate() {
            let dir = tempfile::tempdir()?;
            fs::write(dir.path().join("store.json"), serde_json::to_vec(&payload)?)?;
            assert!(
                Manifest::load(dir.path()).is_none(),
                "corrupt manifest case {idx} must be rejected cleanly"
            );
            assert!(
                load_best_snapshot(dir.path(), "alice", &tokens, &[], false, &cpu)?.is_none(),
                "corrupt manifest case {idx} must fall back to None without panicking"
            );
        }
        Ok(())
    }

    #[test]
    fn disk_restore_admit_and_snapshot_fixed_slots_agree_for_block_and_plain_from_draft()
    -> Result<()> {
        let dir = tempfile::tempdir()?;
        let dir = dir.path();
        let cpu = Device::Cpu;
        let tokens: Vec<u32> = (0..3_000).collect();
        let cache = attention(tokens.len());
        let draft = SpeculativeCache::DSpark(DSparkCache::import_tensors(
            tokens.len(),
            vec![Some((
                rows(tokens.len(), 1, 0.25),
                rows(tokens.len(), 1, 0.5),
            ))],
            Some(Tensor::from_vec(vec![1.0f32; 4], (1, 4), &cpu)?),
        )?);
        let logits = Tensor::from_vec(vec![0.1f32, 0.9], (1, 2), &cpu)?;

        save_snapshot(
            dir,
            GIB,
            SnapshotSource {
                draft: true,
                speculative: Some(&draft),
                fixed_cache_allocation_tokens: 12,
                ..source(
                    "alice",
                    &tokens,
                    &cache,
                    Some(&logits),
                    CheckpointKind::Turn,
                )
            },
        )?;
        wait_for_writes();

        // 1. Drafted restore charges 12 fixed slots in both admit() and RestoredDiskSnapshot.
        let mut admitted_draft = None;
        let restored_draft = load_best_snapshot_admitted(
            dir,
            "alice",
            &tokens,
            &[],
            None,
            true,
            1,
            true,
            &cpu,
            |pos, fixed, phase| {
                if phase == RestoreAdmitPhase::Commit {
                    admitted_draft = Some((pos, fixed));
                }
                true
            },
        )?
        .expect("drafted turn restore succeeds");
        assert_eq!(admitted_draft, Some((tokens.len(), 12)));
        assert_eq!(restored_draft.fixed_cache_allocation_tokens, 12);
        assert!(restored_draft.speculative_cache.is_some());

        // 2. Plain restore (draft = false) from a drafted layout on pure-attention target
        // discards draft state and charges 0 fixed slots in both admit() and RestoredDiskSnapshot.
        let mut admitted_plain = None;
        let restored_plain = load_best_snapshot_admitted(
            dir,
            "alice",
            &tokens,
            &[],
            None,
            false,
            1,
            true,
            &cpu,
            |pos, fixed, phase| {
                if phase == RestoreAdmitPhase::Commit {
                    admitted_plain = Some((pos, fixed));
                }
                true
            },
        )?
        .expect("plain restore from drafted turn succeeds");
        assert_eq!(admitted_plain, Some((tokens.len(), 0)));
        assert_eq!(restored_plain.fixed_cache_allocation_tokens, 0);
        assert!(restored_plain.speculative_cache.is_none());

        // 3. Plain block-boundary restore (checkpoint = None) also agrees: 0 in admit() and snapshot.
        let mut divergent = tokens.clone();
        divergent[2_500] = 9_999_999;
        let mut admitted_block = None;
        let restored_block = load_best_snapshot_admitted(
            dir,
            "alice",
            &divergent,
            &[],
            None,
            false,
            1,
            true,
            &cpu,
            |pos, fixed, phase| {
                if phase == RestoreAdmitPhase::Commit {
                    admitted_block = Some((pos, fixed));
                }
                true
            },
        )?
        .expect("block boundary restore succeeds");
        assert_eq!(admitted_block, Some((2_048, 0)));
        assert_eq!(restored_block.fixed_cache_allocation_tokens, 0);

        // 4. When min_position exceeds every qualifying disk snapshot (e.g. RAM already
        // holds an equal or fresher prefix), load_best_snapshot_admitted skips hashing and
        // never invokes admit().
        let mut longer_prompt = tokens.clone();
        longer_prompt.extend(10_000..11_024);
        let mut admit_called = false;
        assert!(
            load_best_snapshot_admitted(
                dir,
                "alice",
                &longer_prompt,
                &[],
                None,
                true,
                tokens.len() + 512,
                true,
                &cpu,
                |_, _, _| {
                    admit_called = true;
                    true
                },
            )?
            .is_none()
        );
        assert!(!admit_called);
        assert!(
            load_best_snapshot_admitted(
                dir,
                "alice",
                &divergent,
                &[],
                None,
                false,
                2_049,
                true,
                &cpu,
                |_, _, _| {
                    admit_called = true;
                    true
                },
            )?
            .is_none()
        );
        assert!(!admit_called);
        Ok(())
    }

    #[test]
    fn mrope_coordinates_bind_post_image_checkpoints_while_reusing_v4_text_prefixes() -> Result<()>
    {
        let dir = tempfile::tempdir()?;
        let dir = dir.path();
        let cpu = Device::Cpu;
        let tokens: Vec<u32> = (0..3_200).collect();

        // 1. Pre-image pure-text v4 checkpoint saved without M-RoPE (`mrope_positions = None`).
        let pre_image_len = 2_048usize;
        let pre_cache = attention(pre_image_len);
        save_snapshot(
            dir,
            GIB,
            source(
                "alice",
                &tokens[..pre_image_len],
                &pre_cache,
                None,
                CheckpointKind::Grid,
            ),
        )?;
        wait_for_writes();
        assert_eq!(block_files(dir), 2);

        // Build an M-RoPE schedule: identity on [0..2100), 2x2 image at [2100..2104), shifted text after.
        let total = 3_000usize;
        let mut t = Vec::with_capacity(total);
        let mut h = Vec::with_capacity(total);
        let mut w = Vec::with_capacity(total);
        for i in 0..2_100u32 {
            t.push(i);
            h.push(i);
            w.push(i);
        }
        // 2x2 grid at base 2100.
        t.extend_from_slice(&[2_100, 2_100, 2_100, 2_100]);
        h.extend_from_slice(&[2_100, 2_100, 2_101, 2_101]);
        w.extend_from_slice(&[2_100, 2_101, 2_100, 2_101]);
        for offset in 0..(total - 2_104) as u32 {
            let coord = 2_102 + offset;
            t.push(coord);
            h.push(coord);
            w.push(coord);
        }
        let mrope = MropePositionIds::new(t.clone(), h.clone(), w.clone())?;
        let images = [ImageSpanKey {
            start: 2_100,
            len: 4,
            digest: [0x5Au8; 32],
        }];

        // An M-RoPE prompt starting with the same identity prefix hits the v4 pre-image checkpoint.
        let pre_hit = load_best_snapshot_with_mrope(
            dir,
            "alice",
            &tokens[..total],
            &images,
            Some(&mrope),
            false,
            &cpu,
        )?
        .expect("M-RoPE prompt must hit existing v4 pre-image checkpoint");
        assert_eq!(pre_hit.reused, 2_048);
        assert!(!pre_hit.has_embedded_prompt);
        assert_eq!(pre_hit.mrope_decode_delta, None);

        // 2. Save post-image M-RoPE turn checkpoint: pre-image blocks (0, 1) are reused, not rewritten!
        let logits = Tensor::from_vec(vec![0.25f32, 0.75], (1, 2), &cpu)?;
        let post_cache = attention(total);
        let delta = mrope.decode_delta(total)?;
        assert_eq!(delta, -2);
        save_snapshot(
            dir,
            GIB,
            SnapshotSource {
                image_keys: &images,
                mrope_positions: Some(&mrope),
                mrope_decode_delta: Some(delta),
                has_embedded_prompt: true,
                ..source(
                    "alice",
                    &tokens[..total],
                    &post_cache,
                    Some(&logits),
                    CheckpointKind::Turn,
                )
            },
        )?;
        wait_for_writes();
        // Pure-attention writes block 2 (covering 2048..3072? 3000 has 2 whole blocks of 1024 -> wait: 2048..3000 is tail!).
        // Check exact hit restores logits, embedded flag, and decode delta.
        let exact = load_best_snapshot_with_mrope(
            dir,
            "alice",
            &tokens[..total],
            &images,
            Some(&mrope),
            false,
            &cpu,
        )?
        .expect("M-RoPE turn checkpoint must restore");
        assert_eq!(exact.reused, total);
        assert!(exact.has_embedded_prompt);
        assert_eq!(exact.mrope_decode_delta, Some(-2));
        assert_eq!(row_values(&exact.logits.unwrap()), vec![0.25f32, 0.75]);

        // Longer prompt (extension after turn end) also restores the 3000-token checkpoint.
        let mut ext_t = t.clone();
        let mut ext_h = h.clone();
        let mut ext_w = w.clone();
        for p in 3_000..3_200 {
            let coord = (i64::from(p) + delta) as u32;
            ext_t.push(coord);
            ext_h.push(coord);
            ext_w.push(coord);
        }
        let ext_mrope = MropePositionIds::new(ext_t, ext_h, ext_w)?;
        let longer = load_best_snapshot_with_mrope(
            dir,
            "alice",
            &tokens,
            &images,
            Some(&ext_mrope),
            false,
            &cpu,
        )?
        .expect("longer prompt extends M-RoPE checkpoint");
        assert_eq!(longer.reused, total);
        assert_eq!(longer.mrope_decode_delta, Some(-2));

        // Mismatched M-RoPE grid coordinates (identical tokens & image digest) must NOT match past image;
        // falls back strictly before image (2048).
        let mut alt_w = w.clone();
        alt_w[2_101] = 999;
        let bad_mrope = MropePositionIds::new(t, h, alt_w)?;
        let cut_mrope = load_best_snapshot_with_mrope(
            dir,
            "alice",
            &tokens[..total],
            &images,
            Some(&bad_mrope),
            false,
            &cpu,
        )?
        .expect("mismatched M-RoPE falls back to pre-image checkpoint");
        assert_eq!(cut_mrope.reused, 2_048);
        assert!(!cut_mrope.has_embedded_prompt);
        assert_eq!(cut_mrope.mrope_decode_delta, None);

        // Plain 1D query (`mrope_positions = None`) must NOT reuse the post-image M-RoPE checkpoint.
        let cut_plain = load_best_snapshot_with_mrope(
            dir,
            "alice",
            &tokens[..total],
            &images,
            None,
            false,
            &cpu,
        )?
        .expect("plain 1D query falls back before image");
        assert_eq!(cut_plain.reused, 2_048);
        assert_eq!(cut_plain.mrope_decode_delta, None);

        // Backward-compat JSON test: old v4 CheckpointMeta without `mrope_decode_delta` deserializes as None
        // and omits it on re-serialization.
        let legacy_json = r#"{"version":4,"layout":"0123456789abcdef0123456789abcdef","position":2048,
            "has_embedded_prompt":false,"fixed_cache_allocation_tokens":0,"fixed":[],
            "tail_tokens":0,"tail_offset":0,"logits":null,"bin_bytes":0,"bin_crc32":0,
            "saved_at_unix_secs":1795673954}"#;
        let legacy_meta: CheckpointMeta = serde_json::from_str(legacy_json)?;
        assert_eq!(legacy_meta.mrope_decode_delta, None);
        let wire = serde_json::to_value(&legacy_meta)?;
        assert!(wire.get("mrope_decode_delta").is_none());

        // Block-only pure-attention restore past image derives `mrope_decode_delta` from schedule.
        let cut_tokens_len = 3_200usize;
        let full_block_cache = attention(3_200);
        let mut full_t = Vec::with_capacity(cut_tokens_len);
        let mut full_h = Vec::with_capacity(cut_tokens_len);
        let mut full_w = Vec::with_capacity(cut_tokens_len);
        for i in 0..100u32 {
            full_t.push(i);
            full_h.push(i);
            full_w.push(i);
        }
        full_t.extend_from_slice(&[100, 100, 100, 100]);
        full_h.extend_from_slice(&[100, 100, 101, 101]);
        full_w.extend_from_slice(&[100, 101, 100, 101]);
        for offset in 0..(cut_tokens_len - 104) as u32 {
            let c = 102 + offset;
            full_t.push(c);
            full_h.push(c);
            full_w.push(c);
        }
        let block_dir = tempfile::tempdir()?;
        let block_mrope = MropePositionIds::new(full_t, full_h, full_w)?;
        let block_img = [ImageSpanKey {
            start: 100,
            len: 4,
            digest: [0x77u8; 32],
        }];
        save_snapshot(
            block_dir.path(),
            GIB,
            SnapshotSource {
                image_keys: &block_img,
                mrope_positions: Some(&block_mrope),
                mrope_decode_delta: Some(block_mrope.decode_delta(cut_tokens_len)?),
                has_embedded_prompt: true,
                ..source(
                    "alice",
                    &tokens[..cut_tokens_len],
                    &full_block_cache,
                    None,
                    CheckpointKind::Grid,
                )
            },
        )?;
        wait_for_writes();
        let mut divergent = tokens.clone();
        divergent[3_100] = 9_999_999;
        let block_hit = load_best_snapshot_with_mrope(
            block_dir.path(),
            "alice",
            &divergent,
            &block_img,
            Some(&block_mrope),
            false,
            &cpu,
        )?
        .expect("block-only post-image M-RoPE restore succeeds");
        assert_eq!(block_hit.reused, 3_072);
        assert!(block_hit.has_embedded_prompt);
        assert_eq!(block_hit.mrope_decode_delta, Some(-2));
        Ok(())
    }

    #[test]
    fn load_best_snapshot_admitted_falls_back_to_shorter_fitting_checkpoint_and_block() -> Result<()>
    {
        let dir = tempfile::tempdir()?;
        let dir = dir.path();
        let cpu = Device::Cpu;
        let tokens: Vec<u32> = (0..3_200).collect();

        // 1. Pure-attention store with 3 blocks (1024, 2048, 3072) and a Turn checkpoint at 3200.
        let cache = attention(3_200);
        let logits = Tensor::from_vec(vec![0.1f32, 0.9], (1, 2), &cpu)?;
        save_snapshot(
            dir,
            GIB,
            source(
                "alice",
                &tokens,
                &cache,
                Some(&logits),
                CheckpointKind::Turn,
            ),
        )?;
        wait_for_writes();

        // When budget only admits <= 2048 tokens, candidate selection must fall
        // back to the 2048-token block boundary instead of returning None, and
        // Commit must be invoked once for the winning 2048-token snapshot.
        let mut commits = Vec::new();
        let restored = load_best_snapshot_admitted(
            dir,
            "alice",
            &tokens,
            &[],
            None,
            false,
            1,
            true,
            &cpu,
            |pos, _fixed, phase| {
                if phase == RestoreAdmitPhase::Commit {
                    commits.push(pos);
                }
                pos <= 2_048
            },
        )?
        .expect("must fall back to shorter fitting block boundary");
        assert_eq!(restored.reused, 2_048);
        assert_eq!(commits, vec![2_048]);

        // 2. Fixed-state store with two checkpoints (1200 and 3000): when budget
        // only admits <= 2000 tokens, must fall back to the 1200-token checkpoint.
        let fixed_dir = tempfile::tempdir()?;
        let fixed_dir = fixed_dir.path();
        let sliding = [false, true];
        let cache_1200 = vec![
            Some(LayerCache::Attention(KvCache::F16 {
                k: rows(1_200, 2, 0.0),
                v: rows(1_200, 2, 0.5),
            })),
            Some(LayerCache::Attention(KvCache::F16 {
                k: rows(16, 2, 3.0),
                v: rows(16, 2, 3.5),
            })),
        ];
        save_snapshot(
            fixed_dir,
            GIB,
            SnapshotSource {
                sliding_layers: &sliding,
                ..source(
                    "alice",
                    &tokens[..1_200],
                    &cache_1200,
                    Some(&logits),
                    CheckpointKind::Shared,
                )
            },
        )?;
        wait_for_writes();
        let cache_3000 = vec![
            Some(LayerCache::Attention(KvCache::F16 {
                k: rows(3_000, 2, 0.0),
                v: rows(3_000, 2, 0.5),
            })),
            Some(LayerCache::Attention(KvCache::F16 {
                k: rows(16, 2, 3.0),
                v: rows(16, 2, 3.5),
            })),
        ];
        save_snapshot(
            fixed_dir,
            GIB,
            SnapshotSource {
                sliding_layers: &sliding,
                ..source(
                    "alice",
                    &tokens[..3_000],
                    &cache_3000,
                    Some(&logits),
                    CheckpointKind::Turn,
                )
            },
        )?;
        wait_for_writes();

        let mut fixed_commits = Vec::new();
        let shorter_ckp = load_best_snapshot_admitted(
            fixed_dir,
            "alice",
            &tokens[..3_000],
            &[],
            None,
            false,
            1,
            true,
            &cpu,
            |pos, _fixed, phase| {
                if phase == RestoreAdmitPhase::Commit {
                    fixed_commits.push(pos);
                }
                pos <= 2_000
            },
        )?
        .expect("must fall back to shorter fitting checkpoint");
        assert_eq!(shorter_ckp.reused, 1_200);
        assert_eq!(fixed_commits, vec![1_200]);

        // 3. Corrupting the 3000-token checkpoint `.bin` CRC32 must fail BEFORE
        // calling `RestoreAdmitPhase::Commit`.
        let ckp_3000_bin = list_names(fixed_dir)
            .into_iter()
            .find(|n| n.starts_with("ckp_000003000_") && n.ends_with(".bin"))
            .expect("3000 checkpoint bin exists");
        let ckp_path = fixed_dir.join(&ckp_3000_bin);
        let mut raw = fs::read(&ckp_path)?;
        raw[0] ^= 0x01;
        fs::write(&ckp_path, &raw)?;
        let mut commit_called_on_corrupt = false;
        let err = load_best_snapshot_admitted(
            fixed_dir,
            "alice",
            &tokens[..3_000],
            &[],
            None,
            false,
            1,
            true,
            &cpu,
            |_pos, _fixed, phase| {
                if phase == RestoreAdmitPhase::Commit {
                    commit_called_on_corrupt = true;
                }
                true
            },
        );
        assert!(err.is_err());
        assert!(
            !commit_called_on_corrupt,
            "RestoreAdmitPhase::Commit must never run before checkpoint CRC validation"
        );
        Ok(())
    }

    #[test]
    fn prune_sweeps_corrupt_json_stranded_bin_and_evicted_max_layouts() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let dir = dir.path();
        let tokens: Vec<u32> = (0..1_200).collect();

        // Save MAX_LAYOUTS + 1 distinct layouts so the oldest layout (heads = 1)
        // is evicted from `store.json`.
        let mut oldest_layout_files: Vec<String> = Vec::new();
        for heads in 1usize..=(MAX_LAYOUTS + 1) {
            let cache = vec![Some(LayerCache::Attention(KvCache::F16 {
                k: rows(1_200, heads, heads as f32),
                v: rows(1_200, heads, heads as f32 + 0.5),
            }))];
            save_snapshot(
                dir,
                GIB,
                source("alice", &tokens, &cache, None, CheckpointKind::Turn),
            )?;
            wait_for_writes();
            if heads == 1 {
                oldest_layout_files = list_names(dir)
                    .into_iter()
                    .filter(|n| n.starts_with("ckp_") || n.starts_with("blk_"))
                    .collect();
                assert!(
                    !oldest_layout_files.is_empty(),
                    "first layout wrote checkpoint and block"
                );
            }
        }
        // The oldest layout was evicted from manifest.layouts and its files must
        // have been swept as orphaned by prune().
        let manifest = Manifest::load(dir).expect("manifest exists");
        assert_eq!(manifest.layouts.len(), MAX_LAYOUTS);
        let remaining_after_evict = list_names(dir);
        for old_file in &oldest_layout_files {
            assert!(
                !remaining_after_evict.contains(old_file),
                "evicted MAX_LAYOUTS file {old_file} must be cleaned up by prune()"
            );
        }

        // Plant a stranded `.bin` (missing `.json`) and a corrupt `.json` (+ `.bin`)
        // that are NEWER than valid snapshots, and prune with a tight cap equal to
        // the valid snapshots' size. Both corrupt/stranded entries must be swept
        // without evicting any valid older snapshot.
        let valid_before: Vec<String> = list_names(dir).into_iter().collect();
        let valid_bytes: u64 = list_dir(dir)
            .iter()
            .filter(|(name, _)| name.as_str() != MANIFEST_LOCK_FILE)
            .map(|(_, info)| info.size)
            .sum();

        let stranded_bin = dir.join("ckp_000001200_t_deadbeef00000001.bin");
        fs::write(&stranded_bin, vec![0xAAu8; 64 * 1024])?;

        let corrupt_json = dir.join("ckp_000001200_t_deadbeef00000002.json");
        let corrupt_bin = dir.join("ckp_000001200_t_deadbeef00000002.bin");
        fs::write(&corrupt_json, b"{not valid json")?;
        fs::write(&corrupt_bin, vec![0xBBu8; 64 * 1024])?;

        prune(dir, valid_bytes, manifest.block_tokens);
        assert!(
            !stranded_bin.exists(),
            "stranded .bin lacking .json must be swept as orphaned"
        );
        assert!(
            !corrupt_json.exists() && !corrupt_bin.exists(),
            "corrupt unparseable .json and its .bin must be swept as orphaned"
        );
        let after = list_names(dir);
        for valid_name in &valid_before {
            if valid_name != MANIFEST_LOCK_FILE {
                assert!(
                    after.contains(valid_name),
                    "valid older file {valid_name} must not be evicted by newer corrupt checkpoints"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn concurrent_prune_waits_for_active_restore() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let dir = dir.path();
        let cpu = Device::Cpu;
        let tokens: Vec<u32> = (0..2_500).collect();
        let cache = attention(2_500);
        let logits = Tensor::from_vec(vec![0.3f32, 0.7], (1, 2), &cpu)?;
        save_snapshot(
            dir,
            GIB,
            source(
                "alice",
                &tokens,
                &cache,
                Some(&logits),
                CheckpointKind::Turn,
            ),
        )?;
        wait_for_writes();
        let block_tokens = Manifest::load(dir).unwrap().block_tokens;

        // Spawn a background pruner requesting `max_bytes = 0` right as the
        // foreground restore passes `RestoreAdmitPhase::Commit` (mid-restore).
        // Because `load_snapshot_inner` holds the shared restore lock until
        // `RowStream` finishes reading blocks, the pruner must wait and the
        // active restore must succeed cleanly.
        let (entered_tx, entered_rx) = mpsc::channel();
        let (prune_done_tx, prune_done_rx) = mpsc::channel();
        let dir_owned = dir.to_path_buf();
        std::thread::scope(|scope| -> Result<()> {
            let pruner = scope.spawn(move || {
                entered_rx.recv().unwrap();
                prune(&dir_owned, 0, block_tokens);
                prune_done_tx.send(()).unwrap();
            });
            let restored = load_best_snapshot_admitted(
                dir,
                "alice",
                &tokens,
                &[],
                None,
                false,
                1,
                true,
                &cpu,
                |_pos, _fixed, phase| {
                    if phase == RestoreAdmitPhase::Commit {
                        let _ = entered_tx.send(());
                        // Give the pruner time to attempt to enter `prune_dirs`.
                        std::thread::sleep(Duration::from_millis(25));
                        assert!(
                            prune_done_rx.try_recv().is_err(),
                            "prune_dirs must wait while an active restore holds the restore lock"
                        );
                    }
                    true
                },
            )?
            .expect("active restore must succeed despite concurrent prune(max_bytes = 0)");
            assert_eq!(restored.reused, tokens.len());
            pruner.join().unwrap();
            assert!(prune_done_rx.recv().is_ok());
            Ok(())
        })?;
        Ok(())
    }
}
