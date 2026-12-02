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

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use half::f16;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::architectures::dflash2::DFlash2Cache;
use crate::architectures::dspark::DSparkCache;
use crate::architectures::inkling2_loop::Inkling2Cache;
use crate::architectures::speculative_draft::SpeculativeCache;
use crate::architectures::{
    DeltaNetCache, ImageSpanKey, KvCache, LayerCache, Mamba2Cache, PreallocatedKvCache,
    copy_persistent_tensor,
};
use crate::prompt_cache::PromptCacheInventoryEntry;

const FORMAT_VERSION: u32 = 3;
const MANIFEST_FILE: &str = "store.json";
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

/// One key or value tensor shaped `[1, heads, tokens, head_dim]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
struct RowShape {
    heads: usize,
    head_dim: usize,
}

impl RowShape {
    fn values_per_token(self) -> usize {
        self.heads * self.head_dim
    }

    fn bytes_per_token(self) -> u64 {
        (self.values_per_token() * size_of::<f16>()) as u64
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
enum LayerLayout {
    Attention(KvLayout),
    DeltaNet,
    Mamba2,
    Inkling2(Vec<VisitLayout>),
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
            }
        }
        let target = all.len();
        let draft_layers = match &self.draft {
            Some(DraftLayout::DSpark { layers, .. } | DraftLayout::DFlash2 { layers }) => {
                layers.as_slice()
            }
            None => &[],
        };
        for kv in draft_layers.iter().flatten() {
            kv.push_slots(&mut all);
        }
        if matches!(&self.draft, Some(DraftLayout::DSpark { f_rnn: true, .. })) {
            all.push(Slot::Fixed);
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
        LayerCache::DeltaNet(_) | LayerCache::Mamba2(_) | LayerCache::Inkling2(_) => true,
        LayerCache::DeepSeek4(_) | LayerCache::DeepSeek41(_) => false,
    }
}

fn manifest_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

/// Fast content fingerprint of a model or draft GGUF file (size + up to five
/// 64 KiB windows across the file), used to isolate disk KV caches across
/// quantizations and weight revisions without reading gigabytes on startup.
pub(crate) fn file_fingerprint(path: &Path) -> Option<String> {
    const WINDOW_BYTES: usize = 64 * 1024;
    const WINDOWS: u64 = 5;
    let mut file = File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    let mut hasher = Sha256::new();
    hasher.update(len.to_le_bytes());
    if len <= WINDOW_BYTES as u64 * WINDOWS {
        let mut buf = vec![0u8; len as usize];
        if !buf.is_empty() {
            file.read_exact(&mut buf).ok()?;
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
            file.seek(SeekFrom::Start(offset)).ok()?;
            file.read_exact(&mut buf).ok()?;
            hasher.update(offset.to_le_bytes());
            hasher.update(&buf);
        }
    }
    let digest: [u8; 32] = hasher.finalize().into();
    let mut hex = String::with_capacity(16);
    for byte in &digest[..8] {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    Some(hex)
}

fn classify_kv(k: &Tensor, v: &Tensor, position: usize, sliding: bool) -> KvLayout {
    if sliding {
        return KvLayout::Fixed;
    }
    let row_shape = |tensor: &Tensor| match tensor.dims4() {
        Ok((1, heads, tokens, head_dim))
            if tokens == position && tensor.dtype() == DType::F16 && heads * head_dim > 0 =>
        {
            Some(RowShape { heads, head_dim })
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
            Some(LayerCache::DeepSeek4(_) | LayerCache::DeepSeek41(_)) => {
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

/// Digests of a prompt's prefixes. The digest at `position` covers the scope,
/// the layout, the first `position` tokens and every image starting before
/// `position`.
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
            for token in &tokens[range] {
                bytes.extend_from_slice(&token.to_le_bytes());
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
        (manifest.version == FORMAT_VERSION
            && (MIN_BLOCK_TOKENS..=MAX_BLOCK_TOKENS).contains(&manifest.block_tokens))
        .then_some(manifest)
    }

    fn store(&self, dir: &Path) -> Result<()> {
        fs::create_dir_all(dir)?;
        let tmp = dir.join(format!("{MANIFEST_FILE}.tmp"));
        fs::write(&tmp, serde_json::to_vec(self)?)?;
        fs::rename(&tmp, dir.join(MANIFEST_FILE))?;
        Ok(())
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

fn write_f16(writer: &mut impl Write, values: &[f16], scratch: &mut Vec<u8>) -> Result<()> {
    for chunk in values.chunks(1 << 16) {
        scratch.clear();
        for value in chunk {
            scratch.extend_from_slice(&value.to_bits().to_le_bytes());
        }
        writer.write_all(scratch)?;
    }
    Ok(())
}

fn encode_tensor(tensor: &Tensor, writer: &mut impl Write, offset: &mut u64) -> Result<TensorDesc> {
    let shape = tensor.dims().to_vec();
    let flat = tensor.flatten_all()?;
    let (dtype, bytes) = match tensor.dtype() {
        DType::F16 => {
            let mut bytes = Vec::with_capacity(flat.elem_count() * 2);
            for value in flat.to_vec1::<f16>()? {
                bytes.extend_from_slice(&value.to_bits().to_le_bytes());
            }
            ("f16", bytes)
        }
        DType::BF16 => {
            let mut bytes = Vec::with_capacity(flat.elem_count() * 2);
            for value in flat.to_vec1::<half::bf16>()? {
                bytes.extend_from_slice(&value.to_bits().to_le_bytes());
            }
            ("bf16", bytes)
        }
        DType::F32 => {
            let mut bytes = Vec::with_capacity(flat.elem_count() * 4);
            for value in flat.to_vec1::<f32>()? {
                bytes.extend_from_slice(&value.to_le_bytes());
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
    let pairs = || bytes.chunks_exact(2).map(|pair| [pair[0], pair[1]]);
    match desc.dtype.as_str() {
        "f16" => {
            anyhow::ensure!(bytes.len() == elements * 2, "invalid f16 byte length");
            let values = pairs()
                .map(|pair| f16::from_bits(u16::from_le_bytes(pair)))
                .collect();
            Ok(Tensor::from_vec::<_, f16>(values, shape, device)?)
        }
        "bf16" => {
            anyhow::ensure!(bytes.len() == elements * 2, "invalid bf16 byte length");
            let values = pairs()
                .map(|pair| half::bf16::from_bits(u16::from_le_bytes(pair)))
                .collect();
            Ok(Tensor::from_vec::<_, half::bf16>(values, shape, device)?)
        }
        "f32" => {
            anyhow::ensure!(bytes.len() == elements * 4, "invalid f32 byte length");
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
    fixed_cache_allocation_tokens: usize,
    /// Tensors that do not grow with the prompt, in stored order.
    fixed: Vec<TensorDesc>,
    /// Rows after the last whole block, for every row tensor in stored order.
    tail_tokens: usize,
    tail_offset: u64,
    logits: Option<TensorDesc>,
    bin_bytes: u64,
    saved_at_unix_secs: u64,
    /// The scope the state was saved under, kept only alongside prefix tags
    /// so they can be listed without the prompt. Checkpoints written before
    /// tags were stored have neither.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scope: Option<String>,
    /// Caller-supplied names for prefixes of the stored prompt.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    prefix_tags: Vec<StoredPrefixTag>,
    /// First and last row-block filenames required to restore this checkpoint,
    /// checked by inventory scans so pruned chains are never advertised.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    first_block: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    last_block: Option<String>,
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

fn write_atomic(
    dir: &Path,
    name: &str,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
) -> Result<()> {
    let tmp = dir.join(format!("{name}.tmp"));
    let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, File::create(&tmp)?);
    let written = write(&mut writer).and_then(|()| Ok(writer.flush()?));
    drop(writer);
    if let Err(error) = written {
        let _ = fs::remove_file(&tmp);
        return Err(error);
    }
    fs::rename(&tmp, dir.join(name))?;
    Ok(())
}

fn write_rows(
    writer: &mut impl Write,
    runs: &[RowRun],
    shapes: &[RowShape],
    start: usize,
    tokens: usize,
    scratch: &mut Vec<u8>,
) -> Result<()> {
    let run = runs
        .iter()
        .find(|run| run.start <= start && start + tokens <= run.start + run.tokens)
        .context("KV rows for this block were not copied")?;
    for (shape, tensor) in shapes.iter().zip(&run.tensors) {
        with_f16(tensor, |values| {
            let head_len = run.tokens * shape.head_dim;
            anyhow::ensure!(
                values.len() == shape.heads * head_len,
                "KV rows have an unexpected size"
            );
            for head in 0..shape.heads {
                let from = head * head_len + (start - run.start) * shape.head_dim;
                write_f16(
                    writer,
                    &values[from..from + tokens * shape.head_dim],
                    scratch,
                )?;
            }
            Ok(())
        })??;
    }
    Ok(())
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

    fn write(&mut self) -> Result<(u64, u64)> {
        fs::create_dir_all(&self.dir)?;
        let mut scratch = Vec::new();
        let mut block_bytes = 0u64;
        for (index, name) in &self.blocks {
            write_atomic(&self.dir, name, |writer| {
                write_rows(
                    writer,
                    &self.runs,
                    &self.shapes,
                    index * self.block_tokens,
                    self.block_tokens,
                    &mut scratch,
                )
            })?;
            block_bytes += self.shapes.iter().map(|s| s.bytes_per_token()).sum::<u64>()
                * self.block_tokens as u64;
        }
        let mut checkpoint_bytes = 0u64;
        if let Some(checkpoint) = &mut self.checkpoint {
            let meta = &mut checkpoint.meta;
            let mut offset = 0u64;
            write_atomic(&self.dir, &format!("{}.bin", checkpoint.stem), |writer| {
                for tensor in &checkpoint.fixed {
                    meta.fixed.push(encode_tensor(tensor, writer, &mut offset)?);
                }
                meta.tail_offset = offset;
                if meta.tail_tokens > 0 {
                    write_rows(
                        writer,
                        &self.runs,
                        &self.shapes,
                        meta.position - meta.tail_tokens,
                        meta.tail_tokens,
                        &mut scratch,
                    )?;
                    offset += self.shapes.iter().map(|s| s.bytes_per_token()).sum::<u64>()
                        * meta.tail_tokens as u64;
                }
                if let Some(logits) = &checkpoint.logits {
                    meta.logits = Some(encode_tensor(logits, writer, &mut offset)?);
                }
                Ok(())
            })?;
            meta.bin_bytes = offset;
            checkpoint_bytes = offset;
            let json = serde_json::to_vec(meta)?;
            // The description is written last: a checkpoint without one is ignored.
            write_atomic(&self.dir, &format!("{}.json", checkpoint.stem), |writer| {
                Ok(writer.write_all(&json)?)
            })?;
        }
        for stem in &self.superseded {
            let _ = fs::remove_file(self.dir.join(format!("{stem}.json")));
            let _ = fs::remove_file(self.dir.join(format!("{stem}.bin")));
        }
        Ok((block_bytes, checkpoint_bytes))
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
            Ok((block_bytes, checkpoint_bytes)) => {
                if self.checkpoint.is_some() || !self.superseded.is_empty() {
                    STORE_REVISION.fetch_add(1, Ordering::Relaxed);
                }
                // One date for the whole chain: pruning removes the oldest
                // files first and, among equals, those furthest into a prompt.
                self.chain.extend(names);
                set_modified(&self.dir, &self.chain, SystemTime::now());
                prune(&self.dir, self.max_bytes, self.block_tokens);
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
                for name in &names {
                    let _ = fs::remove_file(self.dir.join(name));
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
        let _guard = manifest_lock().lock().unwrap_or_else(|e| e.into_inner());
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
                    .insert((dir.to_path_buf(), source.draft), interval);
                interval
            }
        };
        (manifest.block_tokens, interval)
    };
    let block_bytes = block_tokens as u64 * row_bytes;
    let whole_blocks = position / block_tokens;
    let tail_tokens = position % block_tokens;

    let mut listing = list_names(dir);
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
    let checkpoint_bytes =
        fixed_bytes + tail_tokens as u64 * row_bytes + logits.map_or(0, tensor_bytes);
    let nearest = on_chain.iter().map(|checkpoint| checkpoint.position).max();
    let nearest_turn = on_chain
        .iter()
        .filter(|checkpoint| checkpoint.kind == CheckpointKind::Turn)
        .map(|checkpoint| checkpoint.position)
        .max();
    // A prompt larger than the whole store keeps only the part that fits.
    // Anything further would be pruned right after it was written.
    let held_checkpoint_bytes = on_chain.len() as u64 * fixed_bytes;
    let room_blocks = max_bytes.saturating_sub(held_checkpoint_bytes) / block_bytes;
    missing.retain(|(index, _)| (*index as u64) < room_blocks);
    let fits = (whole_blocks as u64 * block_bytes)
        .saturating_add(held_checkpoint_bytes)
        .saturating_add(checkpoint_bytes)
        <= max_bytes;
    let write_checkpoint = fits
        && nearest != Some(position)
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
                .map(|tensor| cpu_copy(&tensor.narrow(2, start, end - start)?))
                .collect::<Result<Vec<_>>>()?;
            Ok(RowRun {
                start,
                tokens: end - start,
                tensors,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let prefix_tags: Vec<StoredPrefixTag> = source
        .prefix_tags
        .iter()
        .copied()
        .filter(|tag| tag.tokens > 0 && tag.tokens <= position)
        .collect();
    let mut superseded = Vec::new();
    let checkpoint = if write_checkpoint {
        if source.kind == CheckpointKind::Turn {
            let mut turns: Vec<&&StoredCheckpoint> = on_chain
                .iter()
                .filter(|checkpoint| checkpoint.kind == CheckpointKind::Turn)
                .collect();
            turns.sort_by_key(|checkpoint| std::cmp::Reverse(checkpoint.position));
            superseded = turns
                .into_iter()
                .skip(TURN_CHECKPOINTS_KEPT - 1)
                .map(|checkpoint| checkpoint.stem.clone())
                .collect();
        }
        Some(CheckpointWrite {
            stem: checkpoint_stem(position, source.kind, chain.at(position)),
            meta: CheckpointMeta {
                version: FORMAT_VERSION,
                layout: layout_id,
                position,
                has_embedded_prompt: source.has_embedded_prompt,
                fixed_cache_allocation_tokens: source.fixed_cache_allocation_tokens,
                fixed: Vec::with_capacity(fixed.len()),
                tail_tokens,
                tail_offset: 0,
                logits: None,
                bin_bytes: 0,
                saved_at_unix_secs: SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map_or(0, |elapsed| elapsed.as_secs()),
                scope: (!prefix_tags.is_empty()).then(|| source.scope.to_owned()),
                prefix_tags,
                first_block: (whole_blocks > 0).then(|| block_name(0, chain.at(block_tokens))),
                last_block: (whole_blocks > 0)
                    .then(|| block_name(whole_blocks - 1, chain.at(whole_blocks * block_tokens))),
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
    struct Item {
        modified: SystemTime,
        position: usize,
        size: u64,
        is_checkpoint: bool,
        stem: Option<String>,
        names: Vec<String>,
    }
    let now = SystemTime::now();
    let mut blocks = Vec::new();
    let mut live_blocks: HashSet<String> = HashSet::new();
    let mut checkpoints: HashMap<String, Item> = HashMap::new();
    let mut total = 0u64;
    let (mut legacy_files, mut legacy_bytes) = (0usize, 0u64);
    for (name, info) in list_dir(dir) {
        if is_legacy_snapshot(&name) {
            if fs::remove_file(dir.join(&name)).is_ok() {
                legacy_files += 1;
                legacy_bytes += info.size;
            }
            continue;
        }
        if name.ends_with(".tmp") {
            if now
                .duration_since(info.modified)
                .is_ok_and(|age| age > STALE_TEMP_FILE)
            {
                let _ = fs::remove_file(dir.join(&name));
            } else {
                total += info.size;
            }
            continue;
        }
        total += info.size;
        if let Some(index) = parse_block(&name) {
            live_blocks.insert(name.clone());
            blocks.push(Item {
                modified: info.modified,
                position: (index + 1) * block_tokens,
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
            let item = checkpoints.entry(checkpoint.stem).or_insert(Item {
                modified: info.modified,
                position: checkpoint.position,
                size: 0,
                is_checkpoint: true,
                stem: Some(stem),
                names: Vec::new(),
            });
            item.modified = item.modified.max(info.modified);
            item.size += info.size;
            item.names.push(name);
        }
    }
    if legacy_files > 0 {
        tracing::info!(
            files = legacy_files,
            freed_mb = legacy_bytes / (1024 * 1024),
            "Removed disk KV snapshots in the previous format"
        );
    }
    // Checkpoints whose required blocks are already gone are unusable; remove
    // them before pruning valid files so stranded blobs never waste space.
    let in_flight_names: HashSet<String> = in_flight()
        .lock()
        .unwrap()
        .iter()
        .filter(|path| path.parent() == Some(dir))
        .filter_map(|path| path.file_name()?.to_str().map(str::to_owned))
        .collect();
    let is_orphaned = |stem: &str, live: &HashSet<String>| -> bool {
        let Ok(raw) = fs::read(dir.join(format!("{stem}.json"))) else {
            return false;
        };
        let Ok(meta) = serde_json::from_slice::<CheckpointMeta>(&raw) else {
            return false;
        };
        let block_missing = |block: &Option<String>| {
            block
                .as_ref()
                .is_some_and(|b| !live.contains(b) && !in_flight_names.contains(b))
        };
        block_missing(&meta.first_block) || block_missing(&meta.last_block)
    };
    let mut deleted_any = false;
    checkpoints.retain(|stem, item| {
        if is_orphaned(stem, &live_blocks) {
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
        let mut deleted_block = false;
        for item in items {
            if total <= max_bytes {
                if item.is_checkpoint {
                    remaining_checkpoints.push(item);
                }
                continue;
            }
            for name in &item.names {
                if !item.is_checkpoint {
                    live_blocks.remove(name);
                    deleted_block = true;
                }
                let _ = fs::remove_file(dir.join(name));
            }
            total = total.saturating_sub(item.size);
            deleted_any = true;
        }
        if deleted_block {
            for item in remaining_checkpoints {
                if let Some(stem) = item.stem.as_deref()
                    && is_orphaned(stem, &live_blocks)
                {
                    for name in &item.names {
                        let _ = fs::remove_file(dir.join(name));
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

/// Remove every persisted checkpoint owned by `scope` from `dir`.
pub(crate) fn purge_scope(dir: &Path, scope: &str) {
    flush_disk_kv_cache();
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
            if let Some(first_block) = meta.first_block.as_deref() {
                let _ = fs::remove_file(dir.join(first_block));
            }
            if let Some(last_block) = meta.last_block.as_deref() {
                let _ = fs::remove_file(dir.join(last_block));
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
    pub(crate) fixed_cache_allocation_tokens: usize,
}

struct ResumePoint<'a> {
    record: &'a ManifestLayout,
    position: usize,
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
        shapes: &[RowShape],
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
        let total_block_bytes = shapes.iter().try_fold(0u64, |acc, shape| {
            let slot_bytes = shape
                .values_per_token()
                .checked_mul(2)?
                .checked_mul(block_tokens)?;
            acc.checked_add(u64::try_from(slot_bytes).ok()?)
        });
        let total_block_bytes = total_block_bytes.context("disk KV cache block size overflow")?;
        let total_tail_bytes = shapes.iter().try_fold(0usize, |acc, shape| {
            let slot_bytes = shape
                .values_per_token()
                .checked_mul(2)?
                .checked_mul(tail_tokens)?;
            acc.checked_add(slot_bytes)
        });
        let total_tail_bytes = total_tail_bytes.context("disk KV cache tail size overflow")?;
        anyhow::ensure!(
            tail.len() >= total_tail_bytes,
            "disk KV cache rows are truncated"
        );
        #[cfg(unix)]
        let mut open_blocks = Vec::with_capacity(blocks.len());
        #[cfg(unix)]
        let cache_handles = blocks.len() <= Self::MAX_CACHED_BLOCK_HANDLES;
        for name in blocks {
            let path = dir.join(name);
            #[cfg(unix)]
            if cache_handles {
                let file = File::open(&path)
                    .with_context(|| format!("could not read disk KV block {name}"))?;
                let len = file
                    .metadata()
                    .with_context(|| format!("could not inspect disk KV block {name}"))?
                    .len();
                anyhow::ensure!(len >= total_block_bytes, "disk KV cache rows are truncated");
                open_blocks.push(Some(file));
                continue;
            }
            let len = fs::metadata(&path)
                .with_context(|| format!("could not read disk KV block {name}"))?
                .len();
            anyhow::ensure!(len >= total_block_bytes, "disk KV cache rows are truncated");
            #[cfg(unix)]
            open_blocks.push(None);
        }
        Ok(Self {
            dir,
            blocks,
            #[cfg(unix)]
            open_blocks,
            block_tokens,
            position,
            tail,
            tail_tokens,
            block_offset: 0,
            tail_offset: 0,
        })
    }

    fn decode_parts(bytes: &[u8], parts: Vec<&mut [u16]>) -> Result<()> {
        let mut bytes = bytes;
        for part in parts {
            let (head, rest) = bytes
                .split_at_checked(part.len() * 2)
                .context("disk KV cache rows are truncated")?;
            for (value, pair) in part.iter_mut().zip(head.chunks_exact(2)) {
                *value = u16::from_le_bytes([pair[0], pair[1]]);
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

    fn next_slot(&mut self, shape: RowShape) -> Result<Vec<u16>> {
        let slot_block_bytes = shape.values_per_token() * 2 * self.block_tokens;
        let slot_tail_bytes = shape.values_per_token() * 2 * self.tail_tokens;
        let block_offset = self.block_offset;
        let tail_offset = self.tail_offset;
        self.block_offset = self
            .block_offset
            .checked_add(slot_block_bytes as u64)
            .context("disk KV cache block offset overflow")?;
        self.tail_offset = self
            .tail_offset
            .checked_add(slot_tail_bytes)
            .context("disk KV cache tail offset overflow")?;

        let mut values = vec![0u16; shape.values_per_token() * self.position];
        let mut per_block: Vec<Vec<&mut [u16]>> = self
            .blocks
            .iter()
            .map(|_| Vec::with_capacity(shape.heads))
            .collect();
        let mut tail_parts = Vec::with_capacity(shape.heads);
        let whole_elems = self.blocks.len() * self.block_tokens * shape.head_dim;
        for head in values.chunks_mut(self.position * shape.head_dim) {
            let (whole, rest) = head.split_at_mut(whole_elems);
            for (parts, chunk) in per_block
                .iter_mut()
                .zip(whole.chunks_mut(self.block_tokens * shape.head_dim))
            {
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
                                .and_then(|()| Self::decode_parts(&bytes, parts));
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
            Self::decode_parts(slice, tail_parts)?;
        }
        Ok(values)
    }
}

/// Sorted ascending prompt positions stored on disk that can resume `(scope, tokens)`.
/// Used by multi-worker split pipelines to intersect cuttable positions across stages.
pub(crate) fn available_resume_positions(
    dir: &Path,
    scope: &str,
    tokens: &[u32],
    image_keys: &[ImageSpanKey],
    draft: bool,
    require_logits_at_end: bool,
) -> Vec<usize> {
    if tokens.is_empty() {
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
    let mut positions = BTreeSet::new();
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
            positions.insert(checkpoint.position);
        }
        if slots.fixed(draft) == 0 {
            for block in 1..=whole_blocks {
                let pos = block * block_tokens;
                if require_logits_at_end && pos >= tokens.len() {
                    continue;
                }
                if !inside_image(pos) {
                    positions.insert(pos);
                }
            }
        }
    }
    positions.into_iter().collect()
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
    load_best_snapshot_admitted(dir, scope, tokens, image_keys, draft, device, |_, _| true)
}

/// [`load_best_snapshot`] gated by `admit(reused_tokens, fixed_slots)` before
/// any KV block bytes are read from disk or allocated on the accelerator.
pub(crate) fn load_best_snapshot_admitted(
    dir: &Path,
    scope: &str,
    tokens: &[u32],
    image_keys: &[ImageSpanKey],
    draft: bool,
    device: &Device,
    admit: impl FnMut(usize, usize) -> bool,
) -> Result<Option<RestoredDiskSnapshot>> {
    load_snapshot_inner(
        dir, scope, tokens, image_keys, draft, None, true, device, admit,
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
        draft,
        target_position,
        require_logits_at_end,
        device,
        |_, _| true,
    )
}

/// [`load_snapshot_at`] gated by `admit(reused_tokens, fixed_slots)` before
/// reading KV blocks or allocating accelerator memory.
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_snapshot_at_admitted(
    dir: &Path,
    scope: &str,
    tokens: &[u32],
    image_keys: &[ImageSpanKey],
    draft: bool,
    target_position: usize,
    require_logits_at_end: bool,
    device: &Device,
    admit: impl FnMut(usize, usize) -> bool,
) -> Result<Option<RestoredDiskSnapshot>> {
    if target_position == 0 || target_position > tokens.len() {
        return Ok(None);
    }
    load_snapshot_inner(
        dir,
        scope,
        tokens,
        image_keys,
        draft,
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
    draft: bool,
    exact_position: Option<usize>,
    require_logits_at_end: bool,
    device: &Device,
    mut admit: impl FnMut(usize, usize) -> bool,
) -> Result<Option<RestoredDiskSnapshot>> {
    use half::vec::HalfBitsVecExt;

    let started = Instant::now();
    if tokens.is_empty() {
        return Ok(None);
    }
    let Some(manifest) = Manifest::load(dir) else {
        return Ok(None);
    };
    let listing = list_names(dir);
    let block_tokens = manifest.block_tokens;
    let mut stored: Vec<StoredCheckpoint> = stored_checkpoints(&listing)
        .into_iter()
        .filter(|checkpoint| {
            checkpoint.position > 0
                && checkpoint.position <= tokens.len()
                && exact_position.is_none_or(|target| checkpoint.position == target)
        })
        .collect();
    stored.sort_by_key(|checkpoint| std::cmp::Reverse(checkpoint.position));
    // A state that ends inside an image cannot be matched against its digest.
    let inside_image = |position: usize| {
        image_keys
            .iter()
            .any(|key| key.start < position && position < key.start.saturating_add(key.len))
    };

    let mut best: Option<ResumePoint<'_>> = None;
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
        let mut found: Option<(usize, Option<(String, CheckpointMeta)>)> = None;
        for checkpoint in &stored {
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
            found = Some((checkpoint.position, Some((checkpoint.stem.clone(), meta))));
            break;
        }
        if slots.fixed(draft) == 0 {
            // All of this state is rows: any block boundary is a full state.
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
                    while position > 0 && inside_image(position) {
                        position -= block_tokens;
                    }
                    position
                }
            };
            if require_logits_at_end && position >= tokens.len() {
                position = 0;
            }
            if position > 0 && found.as_ref().is_none_or(|(at, _)| *at < position) {
                found = Some((position, None));
            }
        }
        if let Some((position, checkpoint)) = found
            && best.as_ref().is_none_or(|best| best.position < position)
        {
            blocks.truncate(position / block_tokens);
            best = Some(ResumePoint {
                record,
                position,
                blocks,
                checkpoint,
            });
        }
    }
    let Some(ResumePoint {
        record,
        position,
        blocks,
        checkpoint,
    }) = best
    else {
        return Ok(None);
    };

    let fixed_slots = checkpoint
        .as_ref()
        .map_or(0, |(_, meta)| meta.fixed_cache_allocation_tokens);
    if !admit(position, fixed_slots) {
        tracing::info!(
            reused_prompt_tokens = position,
            fixed_slots,
            "Skipping disk KV restore: snapshot exceeds available KV budget"
        );
        return Ok(None);
    }

    let slots = record.layout.slots();
    let shapes = slots.rows(draft);
    let blob = match &checkpoint {
        Some((stem, meta)) => {
            let blob = fs::read(dir.join(format!("{stem}.bin")))?;
            anyhow::ensure!(
                blob.len() as u64 == meta.bin_bytes,
                "disk KV cache checkpoint is truncated"
            );
            blob
        }
        None => Vec::new(),
    };
    let tail = match &checkpoint {
        Some((_, meta)) if meta.tail_tokens > 0 => blob_range(
            &blob,
            meta.tail_offset,
            record.row_bytes_per_token * meta.tail_tokens as u64,
        )?,
        _ => &[],
    };
    let mut row_stream = RowStream::new(dir, &blocks, block_tokens, &shapes, position, tail)?;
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
            let bits = row_stream.next_slot(shape)?;
            Ok(Tensor::from_vec::<_, f16>(
                bits.reinterpret_into(),
                (1, shape.heads, position, shape.head_dim),
                device,
            )?)
        }
        Slot::Fixed => decode_tensor(
            &blob,
            fixed
                .next()
                .context("disk KV cache checkpoint is missing a tensor")?,
            device,
        ),
    });
    let (cache, speculative_cache) = assemble(&record.layout, position, draft, lazy_tensors)?;
    let logits = checkpoint
        .as_ref()
        .and_then(|(_, meta)| meta.logits.as_ref())
        .map(|desc| decode_tensor(&blob, desc, device))
        .transpose()?;

    let mut used = blocks;
    if let Some((stem, _)) = &checkpoint {
        used.extend([format!("{stem}.json"), format!("{stem}.bin")]);
    }
    let reused_mb =
        (position as u64 * record.row_bytes_per_token + blob.len() as u64) / (1024 * 1024);
    let touched = dir.to_path_buf();
    submit(move || set_modified(&touched, &used, SystemTime::now()));
    let restored_bytes = position as u64 * record.row_bytes_per_token + blob.len() as u64;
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
    Ok(Some(RestoredDiskSnapshot {
        cache,
        speculative_cache,
        logits,
        reused: position,
        has_embedded_prompt: checkpoint.as_ref().map_or_else(
            || image_keys.iter().any(|key| key.start < position),
            |(_, meta)| meta.has_embedded_prompt,
        ),
        fixed_cache_allocation_tokens: checkpoint
            .as_ref()
            .map_or(record.fixed_cache_allocation_tokens, |(_, meta)| {
                meta.fixed_cache_allocation_tokens
            }),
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
            meta.scope,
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
        // Skip checkpoints whose row blocks were pruned or whose binary payload
        // was truncated so the coordinator never routes to an un-restorable hit.
        if meta
            .first_block
            .as_ref()
            .is_some_and(|block| !names.contains(block))
            || meta
                .last_block
                .as_ref()
                .is_some_and(|block| !names.contains(block))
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
}
