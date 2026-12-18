//! Bounded, packed Maya-XS expert triplets; no whole-bank or CPU weight cache.
//!
//! The graph MUST hold one whole-forward mutex across preparation AND execution
//! (`ModelArchitecture::forward` is `&self + Send + Sync`). A lookup-only mutex
//! is unsafe. Keep every selected Arc alive until GPU completion. Outstanding
//! Arcs remain charged and cannot be evicted; preparation refuses an impossible
//! union before disk I/O. Drop prior selections after synchronizing, then prepare
//! the next union. This module also synchronizes before eviction and, critically,
//! AFTER dropping victims and BEFORE uploads: Candle pools dropped buffers.
//!
//! Use the returned packed matmuls, not the generic indexed MoE dispatcher (which
//! cannot consume IQ1_S). The caller performs scalar-ordered expert accumulation
//! in F32, as in V4 `grouped_experts_forward`. This is not a model integration.
//!
//! Production uses exactly the raw loader's 72 GiB reservation. Every individual
//! GPU buffer is charged rounded up to 16 KiB. Temporary triplets are reserved
//! before the first read, never partially published, and remain charged until
//! dropped buffers have been synchronized/pruned, even if cleanup fails.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use anyhow::{Context, Result, ensure};
use candle_core::{Device, Tensor};

use crate::architectures::deepseek4_qmatmul::DeepSeek4QMatMul;
use crate::deepseek4_gguf::{
    DEEPSEEK41_EXPERT_CACHE_BYTES, DeepSeek4DType, MAX_SOURCE_READ_BYTES, RawGgufSource, RawTensor,
    deepseek41_expert_cache_budget,
};

const ALLOCATION_GRANULE: u64 = 16 * 1024;
const MAX_IO_WORKERS: usize = 12;
const MAX_COALESCED_EXPERTS: usize = 4;
const MIN_PARALLEL_IO_BYTES: usize = 256 * 1024;
const MAX_SELECTED: usize = 384;
const MAX_LAYERS: usize = 40;
const KEY_CAPACITY: usize = MAX_LAYERS * MAX_SELECTED;
const NO_SLOT: usize = usize::MAX;
const DECODE_FREQ_WEIGHT: u16 = 32;
const PREFILL_DEFAULT_FREQ_WEIGHT: u16 = 8;
const FREQ_AGE_THRESHOLD: u16 = 32_768;

// IQ1_S has 50 bytes per 256 values. Round each production matrix separately,
// exactly as geometry()/rounded_charge() do, not the combined packed triplet.
const PRODUCTION_MATRIX_BYTES: u64 = 2304 * 5120 / 256 * 50;
const PRODUCTION_TRIPLET_CHARGE: u64 =
    3 * PRODUCTION_MATRIX_BYTES.div_ceil(ALLOCATION_GRANULE) * ALLOCATION_GRANULE;
const MODEL_HOST_VECTOR_BYTES: u64 = super::engram::VOCAB_SIZE as u64
    * std::mem::size_of::<u32>() as u64
    + 40 * 384 * std::mem::size_of::<f32>() as u64;
const EXPERT_HOST_SLOT_BYTES: u64 = 4096;
const MODEL_HOST_FIXED_BYTES: u64 = 16 * 1024 * 1024;

/// Conservative retained MODEL-HOST allowance, separate from the source header.
///
/// Includes the independent Engram token_map (517,120 B) and forty router bias
/// Vecs (61,440 B), once. Before eviction, the stable-slot LRU fallibly reserves
/// at most min(40 * 384, budget / minimum triplet charge + 384) slots. Production
/// uses its exact triplet charge; bounded synthetic geometry uses 3 * 16 KiB.
/// Each 4 KiB slot allowance includes Slot (Entry, two links and an Option tag),
/// `Arc<ExpertTriplet>` (three QMatMuls), three `Arc<RawTensor>` values, their rank-two
/// shape Vecs and Tensor host allocations. Vacant slots reuse their next link
/// as the free list, with no separate allocation. Tests size these objects,
/// retaining >= 3 KiB/slot for allocator rounding and indirect Candle metadata.
///
/// The existing 16 MiB fixed allowance also covers the 40 * 384 usize dense
/// index (122,880 B on 64-bit hosts), three <= 384 preparation Vecs, a 384-bool
/// request-membership array, and the LRU headers. It still covers the forty-layer
/// Vec and output Linear objects, small Engram arrays and RoPE state.
/// weights::validate_source and Attention::load bound resident Tensor/RawTensor
/// host objects below 64 per layer plus three global objects. At 4 KiB/object
/// these use < 11 MiB; size assertions include all directly sized bookkeeping.
/// No disk bank/table payload or whole-weights CPU cache is included. Opaque
/// Metal driver state is not measured here; the existing 10% + 512 MiB runtime
/// reserve remains separate and unchanged.
///
/// Derived from the same reservation used by ExpertCache::new and the profile,
/// so a future cache-budget increase cannot silently outgrow this allowance.
pub const DEEPSEEK41_MODEL_HOST_BYTES: u64 = model_host_bytes(DEEPSEEK41_EXPERT_CACHE_BYTES);

pub(crate) const fn model_host_bytes(cache_bytes: u64) -> u64 {
    let slots = cache_bytes / PRODUCTION_TRIPLET_CHARGE + MAX_SELECTED as u64;
    MODEL_HOST_VECTOR_BYTES + MODEL_HOST_FIXED_BYTES + slots * EXPERT_HOST_SLOT_BYTES
}

/// Both coordinates are necessary: expert numbers are local to each layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertKey {
    /// Transformer layer number.
    pub layer: usize,
    /// Expert index within that layer.
    pub expert: usize,
}

/// An indivisible packed gate/up/down lease. Matmuls cannot escape independently.
pub struct ExpertTriplet {
    gate: DeepSeek4QMatMul,
    up: DeepSeek4QMatMul,
    down: DeepSeek4QMatMul,
    #[cfg(target_os = "macos")]
    slot: Option<MetalExpertSlot>,
}

impl ExpertTriplet {
    /// Packed gate projection; keep the owning Arc through GPU completion.
    pub fn gate(&self) -> &DeepSeek4QMatMul {
        &self.gate
    }

    /// Packed up projection; keep the owning Arc through GPU completion.
    pub fn up(&self) -> &DeepSeek4QMatMul {
        &self.up
    }

    /// Packed down projection; keep the owning Arc through GPU completion.
    pub fn down(&self) -> &DeepSeek4QMatMul {
        &self.down
    }
}

/// Deduplicated selection in first-requested order, pinning the complete union.
/// Cloning an Arc prolongs its charge; dropping this selection alone need not
/// make its entries evictable. No independent packed buffer handles are exposed.
pub struct SelectedExperts {
    entries: Vec<(ExpertKey, Arc<ExpertTriplet>)>,
}

impl SelectedExperts {
    /// Iterate the requested union; callers may retain individual Arc leases.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &(ExpertKey, Arc<ExpertTriplet>)> {
        self.entries.iter()
    }

    /// Find a selected layer-local expert without another cache lookup.
    pub fn get(&self, expert: usize) -> Option<&Arc<ExpertTriplet>> {
        self.entries
            .iter()
            .find(|(key, _)| key.expert == expert)
            .map(|(_, entry)| entry)
    }

    /// Merge another disjoint selection (e.g., exact streamed misses) into
    /// this leased set so both hits and misses stay pinned until GPU completion.
    #[cfg(target_os = "macos")]
    pub(crate) fn merge(&mut self, other: SelectedExperts) {
        self.entries.extend(other.entries);
    }
}

/// Qualification counters, not per-token product logging. Hits/misses count
/// distinct requested keys after budget validation, including failed uploads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    /// Resident + reserved in-flight + dropped-but-not-yet-pruned buffers.
    pub charged_bytes: u64,
    /// Fully published resident entries (including externally leased entries).
    pub entries: usize,
    /// Reserved charge for the currently staged union.
    pub in_flight_bytes: u64,
    /// Dropped buffer charge awaiting a successful device synchronization.
    pub retired_bytes: u64,
    /// Distinct resident key lookups.
    pub hits: u64,
    /// Distinct absent key lookups.
    pub misses: u64,
    /// Fully published triplets removed from the LRU.
    pub evictions: u64,
}

struct Entry {
    key: ExpertKey,
    weights: Arc<ExpertTriplet>,
    charge: u64,
}

/// Indices, rather than addresses, remain stable when the slot Vec reallocates.
/// A vacant slot's `next` is its free-list link; occupied slots form the exact
/// oldest-to-newest doubly linked list. NO_SLOT cannot be a bounded valid index.
struct Slot {
    entry: Option<Entry>,
    prev: usize,
    next: usize,
}

struct ExpertLru {
    slots: Vec<Slot>,
    index: Vec<usize>,
    freq: Vec<u16>,
    layer_counts: [u16; MAX_LAYERS],
    oldest: usize,
    newest: usize,
    free: usize,
    len: usize,
}

impl ExpertLru {
    fn new() -> Self {
        Self {
            slots: Vec::new(),
            index: Vec::new(),
            freq: Vec::new(),
            layer_counts: [0; MAX_LAYERS],
            oldest: NO_SLOT,
            newest: NO_SLOT,
            free: NO_SLOT,
            len: 0,
        }
    }

    fn len(&self) -> usize {
        self.len
    }

    fn lookup(&self, key: ExpertKey) -> usize {
        // prepare validates both coordinates before every production lookup.
        debug_assert!(key.layer < MAX_LAYERS && key.expert < MAX_SELECTED);
        self.index
            .get(key.layer * MAX_SELECTED + key.expert)
            .copied()
            .unwrap_or(NO_SLOT)
    }

    fn iter(&self) -> impl Iterator<Item = &Entry> {
        let mut next = self.oldest;
        std::iter::from_fn(move || {
            if next == NO_SLOT {
                return None;
            }
            let slot = &self.slots[next];
            next = slot.next;
            Some(slot.entry.as_ref().expect("occupied LRU link"))
        })
    }

    fn reserve(&mut self, misses: usize, budget: u64, production: bool) -> Result<()> {
        let minimum = if production {
            PRODUCTION_TRIPLET_CHARGE
        } else {
            3 * ALLOCATION_GRANULE
        };
        let limit = (budget / minimum)
            .saturating_add(MAX_SELECTED as u64)
            .min(KEY_CAPACITY as u64) as usize;
        let needed = self
            .len
            .checked_add(misses)
            .context("expert slot count overflow")?;
        ensure!(needed <= limit, "expert slot capacity exceeded");
        if self.index.is_empty() && needed != 0 {
            self.index.try_reserve_exact(KEY_CAPACITY)?;
            self.index.resize(KEY_CAPACITY, NO_SLOT);
            self.freq.try_reserve_exact(KEY_CAPACITY)?;
            self.freq.resize(KEY_CAPACITY, 0);
        }
        if needed > self.slots.len() {
            self.slots.try_reserve_exact(needed - self.slots.len())?;
            while self.slots.len() < needed {
                let slot = self.slots.len();
                self.slots.push(Slot {
                    entry: None,
                    prev: NO_SLOT,
                    next: self.free,
                });
                self.free = slot;
            }
        }
        Ok(())
    }

    fn unlink(&mut self, index: usize) {
        let (prev, next) = (self.slots[index].prev, self.slots[index].next);
        if prev == NO_SLOT {
            self.oldest = next;
        } else {
            self.slots[prev].next = next;
        }
        if next == NO_SLOT {
            self.newest = prev;
        } else {
            self.slots[next].prev = prev;
        }
    }

    fn append(&mut self, index: usize) {
        self.slots[index].prev = self.newest;
        self.slots[index].next = NO_SLOT;
        if self.newest == NO_SLOT {
            self.oldest = index;
        } else {
            self.slots[self.newest].next = index;
        }
        self.newest = index;
    }

    fn insert(&mut self, entry: Entry) {
        let key = entry.key;
        debug_assert_eq!(self.lookup(key), NO_SLOT);
        let index = self.free;
        self.free = self.slots[index].next;
        self.slots[index].entry = Some(entry);
        self.index[key.layer * MAX_SELECTED + key.expert] = index;
        self.layer_counts[key.layer] += 1;
        self.append(index);
        self.len += 1;
    }

    fn remove(&mut self, index: usize) -> Entry {
        self.unlink(index);
        let entry = self.slots[index].entry.take().expect("occupied victim");
        self.index[entry.key.layer * MAX_SELECTED + entry.key.expert] = NO_SLOT;
        self.layer_counts[entry.key.layer] -= 1;
        self.slots[index].prev = NO_SLOT;
        self.slots[index].next = self.free;
        self.free = index;
        self.len -= 1;
        entry
    }

    fn freq(&self, key: ExpertKey) -> u16 {
        self.freq
            .get(key.layer * MAX_SELECTED + key.expert)
            .copied()
            .unwrap_or(0)
    }

    fn record_use(&mut self, key: ExpertKey, weight: u16) {
        if self.freq.is_empty() || weight == 0 {
            return;
        }
        let base = key.layer * MAX_SELECTED;
        let updated = self.freq[base + key.expert].saturating_add(weight);
        self.freq[base + key.expert] = updated;
        if updated >= FREQ_AGE_THRESHOLD {
            for v in &mut self.freq[base..base + MAX_SELECTED] {
                *v >>= 1;
            }
        }
    }

    fn touch(&mut self, index: usize) {
        if index != self.newest {
            self.unlink(index);
            self.append(index);
        }
    }

    #[cfg(test)]
    fn assert_integrity(&self, budget: u64, production: bool) {
        let minimum = if production {
            PRODUCTION_TRIPLET_CHARGE
        } else {
            3 * ALLOCATION_GRANULE
        };
        let limit = (budget / minimum)
            .saturating_add(MAX_SELECTED as u64)
            .min(KEY_CAPACITY as u64) as usize;
        assert!(self.slots.capacity() <= limit);
        assert!(self.index.capacity() <= KEY_CAPACITY);
        assert!(self.index.is_empty() || self.index.len() == KEY_CAPACITY);
        assert!(self.freq.capacity() <= KEY_CAPACITY);
        assert!(self.freq.is_empty() || self.freq.len() == KEY_CAPACITY);
        let mut seen = vec![false; self.slots.len()];
        let mut expected_counts = [0u16; MAX_LAYERS];
        let (mut prev, mut cursor, mut count) = (NO_SLOT, self.oldest, 0);
        while cursor != NO_SLOT {
            assert!(cursor < self.slots.len());
            assert!(!seen[cursor], "occupied list cycle");
            seen[cursor] = true;
            let slot = &self.slots[cursor];
            assert_eq!(slot.prev, prev);
            let entry = slot.entry.as_ref().expect("vacant occupied link");
            assert!(entry.key.layer < MAX_LAYERS && entry.key.expert < MAX_SELECTED);
            assert_eq!(self.lookup(entry.key), cursor);
            expected_counts[entry.key.layer] += 1;
            prev = cursor;
            cursor = slot.next;
            count += 1;
        }
        assert_eq!(prev, self.newest);
        assert_eq!(count, self.len);
        assert_eq!(self.layer_counts, expected_counts);
        cursor = self.free;
        while cursor != NO_SLOT {
            assert!(cursor < self.slots.len());
            assert!(!seen[cursor], "free-list cycle or occupied free slot");
            seen[cursor] = true;
            let slot = &self.slots[cursor];
            assert!(slot.entry.is_none());
            assert_eq!(slot.prev, NO_SLOT);
            cursor = slot.next;
        }
        assert!(seen.into_iter().all(|v| v), "unreachable stable slot");
        for (key_index, &slot) in self.index.iter().enumerate() {
            if slot == NO_SLOT {
                continue;
            }
            let key = self.slots[slot]
                .entry
                .as_ref()
                .expect("dense index points to free slot")
                .key;
            assert_eq!(key.layer * MAX_SELECTED + key.expert, key_index);
        }
    }
}

struct Geometry {
    names: [String; 3],
    experts: usize,
    ffn: usize,
    hidden: usize,
    lengths: [usize; 3],
    dtypes: [DeepSeek4DType; 3],
    charge: u64,
}

impl Geometry {
    fn shapes(&self) -> [[usize; 2]; 3] {
        [
            [self.ffn, self.hidden],
            [self.ffn, self.hidden],
            [self.hidden, self.ffn],
        ]
    }
}

/// Bounded, host-staged expert prefetch plan for one upcoming layer (CPU tests).
#[cfg(test)]
pub(crate) struct PrefetchPlan {
    source: Arc<RawGgufSource>,
    layer: usize,
    geometry: Geometry,
    experts: Vec<usize>,
}

/// Host-staged packed expert bytes (CPU tests).
#[cfg(test)]
pub(crate) struct PrefetchedLayer {
    layer: usize,
    by_expert: Vec<Option<[Vec<u8>; 3]>>,
}

#[cfg(test)]
impl PrefetchedLayer {
    pub(crate) fn empty(layer: usize) -> Self {
        Self {
            layer,
            by_expert: Vec::new(),
        }
    }

    fn take(&mut self, layer: usize, expert: usize) -> Option<[Vec<u8>; 3]> {
        if self.layer != layer {
            return None;
        }
        self.by_expert.get_mut(expert).and_then(Option::take)
    }
}

#[cfg(test)]
impl PrefetchPlan {
    pub(crate) fn execute(self, cancel: &AtomicBool) -> Result<PrefetchedLayer> {
        if self.experts.is_empty() || cancel.load(Ordering::Relaxed) {
            return Ok(PrefetchedLayer::empty(self.layer));
        }
        self.source.check_expert_identities(true)?;
        let shapes = self.geometry.shapes();
        let runs = build_coalesced_runs(&self.experts, &self.geometry.lengths);
        let workers = MAX_IO_WORKERS.min(runs.len());
        let next = AtomicUsize::new(0);
        let failed = AtomicBool::new(false);
        let chunks = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    scope.spawn(|| -> Result<Vec<(usize, usize, Vec<u8>)>> {
                        let mut scratch = Vec::new();
                        let mut local = Vec::new();
                        while !failed.load(Ordering::Relaxed) && !cancel.load(Ordering::Relaxed) {
                            let idx = next.fetch_add(1, Ordering::Relaxed);
                            if idx >= runs.len() {
                                break;
                            }
                            let (part, start_pos, count) = runs[idx];
                            let start_expert = self.experts[start_pos];
                            let (shape, dtype, slice_len) =
                                match self.source.read_expert_run_bytes_unchecked(
                                    &self.geometry.names[part],
                                    start_expert,
                                    count,
                                    &mut scratch,
                                ) {
                                    Ok(meta) => meta,
                                    Err(err) => {
                                        failed.store(true, Ordering::Relaxed);
                                        return Err(err);
                                    }
                                };
                            if dtype != self.geometry.dtypes[part]
                                || shape.as_slice() != shapes[part]
                                || slice_len != self.geometry.lengths[part]
                            {
                                failed.store(true, Ordering::Relaxed);
                                anyhow::bail!("expert slice changed geometry");
                            }
                            for k in 0..count {
                                let lo = k * slice_len;
                                let hi = lo + slice_len;
                                local.push((start_expert + k, part, scratch[lo..hi].to_vec()));
                            }
                        }
                        Ok(local)
                    })
                })
                .collect();
            let mut out = Vec::with_capacity(workers);
            let mut first_err: Option<anyhow::Error> = None;
            for handle in handles {
                match handle.join() {
                    Ok(Ok(part)) => {
                        if first_err.is_none() {
                            out.push(part);
                        }
                    }
                    Ok(Err(err)) => {
                        if first_err.is_none() {
                            first_err = Some(err);
                        }
                    }
                    Err(_) => {
                        if first_err.is_none() {
                            first_err = Some(anyhow::anyhow!("expert prefetch worker panicked"));
                        }
                    }
                }
            }
            match first_err {
                Some(err) => Err(err),
                None => Ok(out),
            }
        })?;
        if cancel.load(Ordering::Relaxed) {
            return Ok(PrefetchedLayer::empty(self.layer));
        }
        self.source.check_expert_identities(false)?;
        let mut assembled: Vec<[Option<Vec<u8>>; 3]> = (0..self.geometry.experts)
            .map(|_| [None, None, None])
            .collect();
        for (expert, part, bytes) in chunks.into_iter().flatten() {
            assembled[expert][part] = Some(bytes);
        }
        let mut by_expert: Vec<Option<[Vec<u8>; 3]>> = vec![None; self.geometry.experts];
        for &expert in &self.experts {
            let [gate, up, down] = std::mem::take(&mut assembled[expert]);
            if let (Some(g), Some(u), Some(d)) = (gate, up, down) {
                by_expert[expert] = Some([g, u, d]);
            }
        }
        Ok(PrefetchedLayer {
            layer: self.layer,
            by_expert,
        })
    }
}

/// Maximum experts packed into one unpooled Metal slab buffer. Packing 64
/// triplets per slab shrinks the 72 GiB cache from ~32,640 Metal allocations to
/// ~170 residency-set entries, eliminating ~19 ms/commit driver overhead.
#[cfg(target_os = "macos")]
const METAL_SLAB_MAX_SLOTS: usize = 64;

#[cfg(target_os = "macos")]
fn metal_slot_layout(lengths: [usize; 3]) -> Result<([usize; 3], usize)> {
    let align16 = |n: usize| -> Result<usize> {
        ensure!(n > 0, "empty expert matrix slice");
        Ok(n.checked_add(15)
            .context("expert slab alignment overflow")?
            & !15)
    };
    let a0 = align16(lengths[0])?;
    let a1 = align16(lengths[1])?;
    let a2 = align16(lengths[2])?;
    let off1 = a0;
    let off2 = off1
        .checked_add(a1)
        .context("expert slab offset overflow")?;
    let stride = off2
        .checked_add(a2)
        .context("expert slab stride overflow")?;
    Ok(([0, off1, off2], stride))
}

/// Non-`Clone` affine ownership token for one disjoint expert slot
/// `[offset .. offset + stride)` inside an unpooled, residency-registered
/// `StorageModeShared` Metal slab buffer.
#[cfg(target_os = "macos")]
struct MetalExpertSlot {
    buffer: Arc<candle_metal_kernels::metal::Buffer>,
    slab_slots: usize,
    offset: usize,
    lengths: [usize; 3],
    part_offsets: [usize; 3],
    stride: usize,
    charge: u64,
}

#[cfg(target_os = "macos")]
impl MetalExpertSlot {
    fn slab_key(&self) -> usize {
        Arc::as_ptr(&self.buffer) as usize
    }

    fn matches_geometry(&self, geometry: &Geometry) -> bool {
        self.lengths == geometry.lengths && self.charge == geometry.charge
    }

    fn is_valid(&self) -> bool {
        self.slab_slots > 0
            && self.slab_slots <= METAL_SLAB_MAX_SLOTS
            && !self.buffer.contents().is_null()
            && self
                .offset
                .checked_add(self.stride)
                .is_some_and(|end| end <= self.buffer.length())
    }
}

/// Zero-copy async prefetch plan backed by exclusively owned, already-resident
/// recycled Metal slab slots (on steady-state warm layers) or fresh slab
/// buffers (during initial cold fill).
#[cfg(target_os = "macos")]
pub(crate) struct MetalPrefetchPlan {
    source: Arc<RawGgufSource>,
    device: Device,
    layer: usize,
    geometry: Geometry,
    experts: Vec<usize>,
    recycled: Vec<MetalExpertSlot>,
    reserved_bytes: u64,
}

/// Outcome returned by [`MetalPrefetchPlan::execute`] that MUST be handed back
/// to [`ExpertCache::prepare_weighted_with_metal_prefetch`] or
/// [`ExpertCache::abort_metal_prefetch`] so `in_flight_bytes` and slab slot
/// ownership stay exact.
#[cfg(target_os = "macos")]
pub(crate) struct MetalPrefetchResult {
    layer: usize,
    ready: Vec<(usize, MetalExpertSlot)>,
    spare: Vec<MetalExpertSlot>,
    reserved_bytes: u64,
    error: Option<anyhow::Error>,
}

#[cfg(target_os = "macos")]
impl MetalPrefetchPlan {
    pub(crate) fn reserved_bytes(&self) -> u64 {
        self.reserved_bytes
    }

    /// Stream all exact missing experts for the current layer in one
    /// continuous parallel `preadv` sweep (no 16-expert batch barrier bubbles),
    /// overlapping SSD reads with GPU execution of shared FFN + resident hits.
    pub(crate) fn execute_exact(self, cancel: &AtomicBool) -> MetalPrefetchResult {
        let MetalPrefetchPlan {
            source,
            device,
            layer,
            geometry,
            experts,
            mut recycled,
            reserved_bytes,
        } = self;
        if experts.is_empty() || cancel.load(Ordering::Relaxed) {
            return MetalPrefetchResult {
                layer,
                ready: Vec::new(),
                spare: recycled,
                reserved_bytes,
                error: None,
            };
        }
        let rec_count = recycled.len().min(experts.len());
        let mut spare_tail = recycled.split_off(rec_count);
        let mut recycled_targets: Vec<(usize, MetalExpertSlot)> =
            experts[..rec_count].iter().copied().zip(recycled).collect();
        let fresh_experts: Vec<usize> = experts[rec_count..].to_vec();

        let mut ready: Vec<(usize, MetalExpertSlot)> = Vec::with_capacity(experts.len());
        let mut error: Option<anyhow::Error> = None;

        if let Err(err) = source.check_expert_identities(true) {
            error = Some(err);
        }
        if error.is_none() && !recycled_targets.is_empty() {
            if let Err(err) =
                fill_metal_slots_preadv(&source, &geometry, &mut recycled_targets, Some(cancel))
            {
                spare_tail.extend(recycled_targets.into_iter().map(|(_, s)| s));
                error = Some(err);
            } else if cancel.load(Ordering::Relaxed) {
                spare_tail.extend(recycled_targets.into_iter().map(|(_, s)| s));
            } else {
                ready.append(&mut recycled_targets);
            }
        }
        if error.is_none() && !fresh_experts.is_empty() && !cancel.load(Ordering::Relaxed) {
            match load_fresh_metal_slots_parallel(
                &source,
                &device,
                &geometry,
                &fresh_experts,
                Some(cancel),
            ) {
                Ok(fresh) => {
                    if cancel.load(Ordering::Relaxed) {
                        spare_tail.extend(fresh.into_iter().map(|(_, s)| s));
                    } else {
                        ready.extend(fresh);
                    }
                }
                Err(err) => {
                    error = Some(err);
                }
            }
        }
        if error.is_none()
            && !cancel.load(Ordering::Relaxed)
            && !ready.is_empty()
            && let Err(err) = source.check_expert_identities(false)
        {
            error = Some(err);
        }

        if error.is_some() || cancel.load(Ordering::Relaxed) {
            spare_tail.extend(ready.into_iter().map(|(_, s)| s));
            return MetalPrefetchResult {
                layer,
                ready: Vec::new(),
                spare: spare_tail,
                reserved_bytes,
                error,
            };
        }
        MetalPrefetchResult {
            layer,
            ready,
            spare: spare_tail,
            reserved_bytes,
            error: None,
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn execute(self, cancel: &AtomicBool) -> MetalPrefetchResult {
        static NO_STOP: AtomicBool = AtomicBool::new(false);
        self.execute_until_stop(cancel, &NO_STOP)
    }

    /// Stream missing experts in small complete-triplet batches so callers can
    /// set `stop` the moment the next layer's actual router selections arrive,
    /// keeping every already-loaded batch in `ready` and returning unread slots
    /// in `spare` for zero-alloc reuse without wasting post-router SSD I/O.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn execute_until_stop(
        self,
        cancel: &AtomicBool,
        stop: &AtomicBool,
    ) -> MetalPrefetchResult {
        const PREFETCH_BATCH_EXPERTS: usize = 16;
        let MetalPrefetchPlan {
            source,
            device,
            layer,
            geometry,
            experts,
            mut recycled,
            reserved_bytes,
        } = self;
        if experts.is_empty() || cancel.load(Ordering::Relaxed) || stop.load(Ordering::Relaxed) {
            return MetalPrefetchResult {
                layer,
                ready: Vec::new(),
                spare: recycled,
                reserved_bytes,
                error: None,
            };
        }
        let rec_count = recycled.len().min(experts.len());
        let mut spare_tail = recycled.split_off(rec_count);
        let mut recycled_targets: Vec<(usize, MetalExpertSlot)> =
            experts[..rec_count].iter().copied().zip(recycled).collect();
        let fresh_experts: Vec<usize> = experts[rec_count..].to_vec();

        let mut ready: Vec<(usize, MetalExpertSlot)> = Vec::with_capacity(experts.len());
        let mut error: Option<anyhow::Error> = None;

        if let Err(err) = source.check_expert_identities(true) {
            error = Some(err);
        }
        if error.is_none() && !recycled_targets.is_empty() {
            let mut rest = recycled_targets;
            recycled_targets = Vec::new();
            while !rest.is_empty() {
                if cancel.load(Ordering::Relaxed) || stop.load(Ordering::Relaxed) {
                    spare_tail.extend(rest.into_iter().map(|(_, s)| s));
                    break;
                }
                let take = rest.len().min(PREFETCH_BATCH_EXPERTS);
                let tail = rest.split_off(take);
                let mut batch = rest;
                rest = tail;
                if let Err(err) =
                    fill_metal_slots_preadv(&source, &geometry, &mut batch, Some(cancel))
                {
                    spare_tail.extend(batch.into_iter().map(|(_, s)| s));
                    spare_tail.extend(rest.into_iter().map(|(_, s)| s));
                    error = Some(err);
                    break;
                } else if cancel.load(Ordering::Relaxed) {
                    spare_tail.extend(batch.into_iter().map(|(_, s)| s));
                    spare_tail.extend(rest.into_iter().map(|(_, s)| s));
                    break;
                } else {
                    ready.append(&mut batch);
                }
            }
        }
        if error.is_none()
            && !fresh_experts.is_empty()
            && !cancel.load(Ordering::Relaxed)
            && !stop.load(Ordering::Relaxed)
        {
            for chunk in fresh_experts.chunks(PREFETCH_BATCH_EXPERTS) {
                if cancel.load(Ordering::Relaxed) || stop.load(Ordering::Relaxed) {
                    break;
                }
                match load_fresh_metal_slots_parallel(
                    &source,
                    &device,
                    &geometry,
                    chunk,
                    Some(cancel),
                ) {
                    Ok(fresh) => {
                        if cancel.load(Ordering::Relaxed) {
                            spare_tail.extend(fresh.into_iter().map(|(_, s)| s));
                            break;
                        } else {
                            ready.extend(fresh);
                        }
                    }
                    Err(err) => {
                        error = Some(err);
                        break;
                    }
                }
            }
        }
        if error.is_none()
            && !cancel.load(Ordering::Relaxed)
            && !ready.is_empty()
            && let Err(err) = source.check_expert_identities(false)
        {
            error = Some(err);
        }

        if error.is_some() || cancel.load(Ordering::Relaxed) {
            spare_tail.extend(recycled_targets.into_iter().map(|(_, s)| s));
            spare_tail.extend(ready.into_iter().map(|(_, s)| s));
            return MetalPrefetchResult {
                layer,
                ready: Vec::new(),
                spare: spare_tail,
                reserved_bytes,
                error,
            };
        }
        MetalPrefetchResult {
            layer,
            ready,
            spare: spare_tail,
            reserved_bytes,
            error: None,
        }
    }
}

#[cfg(target_os = "macos")]
type RecycledArg = Vec<MetalExpertSlot>;
#[cfg(not(target_os = "macos"))]
type RecycledArg = ();

#[cfg(target_os = "macos")]
fn extract_recyclable_metal_slot_from_weights(
    weights: Arc<ExpertTriplet>,
) -> Option<MetalExpertSlot> {
    let triplet = Arc::try_unwrap(weights).ok()?;
    let slot = triplet.slot?;
    // Drop the three narrow views before returning the exclusive slot token;
    // callers synchronize the GPU before overwriting `[offset .. offset + stride)`.
    drop((triplet.gate, triplet.up, triplet.down));
    slot.is_valid().then_some(slot)
}

#[cfg(target_os = "macos")]
fn extract_recyclable_metal_slot(entry: Entry) -> Option<MetalExpertSlot> {
    extract_recyclable_metal_slot_from_weights(entry.weights)
}

#[cfg(target_os = "macos")]
fn wrap_metal_slot_parts(
    device: &Device,
    geometry: &Geometry,
    slot: &MetalExpertSlot,
) -> Result<[DeepSeek4QMatMul; 3]> {
    ensure!(
        slot.is_valid() && slot.lengths == geometry.lengths,
        "Metal slab slot failed geometry/bounds precondition"
    );
    let metal = device.as_metal_device()?;
    let shapes = geometry.shapes();
    let base_len = slot.buffer.length();
    let base_storage = candle_core::MetalStorage::new(
        Arc::clone(&slot.buffer),
        metal.clone(),
        base_len,
        candle_core::DType::U8,
    );
    let base_tensor = Tensor::from((
        candle_core::Storage::Metal(base_storage),
        candle_core::Shape::from(base_len),
    ));
    let mut out: [Option<DeepSeek4QMatMul>; 3] = [None, None, None];
    for part in 0..3 {
        let start = slot.offset + slot.part_offsets[part];
        let len = slot.lengths[part];
        let slice = base_tensor.narrow(0, start, len)?;
        let raw = RawTensor::new(shapes[part].to_vec(), geometry.dtypes[part], slice)?;
        out[part] = Some(DeepSeek4QMatMul::new(Arc::new(raw))?);
    }
    let [Some(gate), Some(up), Some(down)] = out else {
        unreachable!()
    };
    Ok([gate, up, down])
}

#[cfg(target_os = "macos")]
fn wrap_metal_slot(
    device: &Device,
    geometry: &Geometry,
    slot: MetalExpertSlot,
) -> std::result::Result<Arc<ExpertTriplet>, (anyhow::Error, MetalExpertSlot)> {
    match wrap_metal_slot_parts(device, geometry, &slot) {
        Ok([gate, up, down]) => Ok(Arc::new(ExpertTriplet {
            gate,
            up,
            down,
            slot: Some(slot),
        })),
        Err(err) => Err((err, slot)),
    }
}

#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
struct RawMutSlice {
    ptr: *mut u8,
    len: usize,
}

#[cfg(target_os = "macos")]
unsafe impl Send for RawMutSlice {}

/// Zero-copy parallel `preadv` straight into disjoint, GPU-idle
/// `StorageModeShared` Metal slab slots. Caller MUST check source identities
/// before and after calling this function.
#[cfg(target_os = "macos")]
fn fill_metal_slots_preadv(
    source: &RawGgufSource,
    geometry: &Geometry,
    targets: &mut [(usize, MetalExpertSlot)],
    cancel: Option<&AtomicBool>,
) -> Result<()> {
    if targets.is_empty() {
        return Ok(());
    }
    targets.sort_unstable_by_key(|&(expert, _)| expert);
    let sorted_experts: Vec<usize> = targets.iter().map(|&(e, _)| e).collect();
    let shapes = geometry.shapes();

    // Verify bounds and pairwise disjointness across all target slab slots
    // before any worker thread writes through `buffer.contents()`.
    let mut spans: Vec<(usize, usize, usize)> = Vec::with_capacity(targets.len());
    for (_, slot) in targets.iter() {
        ensure!(
            slot.is_valid() && slot.lengths == geometry.lengths,
            "Metal slab slot failed exclusive-write precondition"
        );
        let base = slot.buffer.contents() as usize;
        let start = base
            .checked_add(slot.offset)
            .context("Metal slab pointer overflow")?;
        let end = start
            .checked_add(slot.stride)
            .context("Metal slab end pointer overflow")?;
        spans.push((base, start, end));
    }
    spans.sort_unstable();
    for pair in spans.windows(2) {
        ensure!(
            pair[0].0 != pair[1].0 || pair[0].2 <= pair[1].1,
            "overlapping Metal slab slot ranges detected"
        );
    }

    struct RunTask {
        part: usize,
        start_expert: usize,
        slices: Vec<RawMutSlice>,
    }
    let runs = build_coalesced_runs(&sorted_experts, &geometry.lengths);
    let mut tasks: Vec<Option<RunTask>> = Vec::with_capacity(runs.len());
    for (part, start_pos, count) in runs {
        let mut slices = Vec::with_capacity(count);
        for k in 0..count {
            let slot = &targets[start_pos + k].1;
            // SAFETY: `slot.offset + slot.part_offsets[part] + slot.lengths[part] <= slot.offset + slot.stride <= slot.buffer.length()`
            // was checked above, and `targets` outlives the scoped worker threads.
            let ptr = unsafe {
                slot.buffer
                    .contents()
                    .add(slot.offset + slot.part_offsets[part])
            };
            slices.push(RawMutSlice {
                ptr,
                len: slot.lengths[part],
            });
        }
        tasks.push(Some(RunTask {
            part,
            start_expert: sorted_experts[start_pos],
            slices,
        }));
    }

    let workers = MAX_IO_WORKERS.min(tasks.len());
    let task_queue = std::sync::Mutex::new(tasks);
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| -> Result<()> {
                    while !failed.load(Ordering::Relaxed)
                        && !cancel.is_some_and(|c| c.load(Ordering::Relaxed))
                    {
                        let idx = next.fetch_add(1, Ordering::Relaxed);
                        let task = {
                            let mut guard = task_queue.lock().unwrap();
                            if idx >= guard.len() {
                                break;
                            }
                            guard[idx].take()
                        };
                        let Some(task) = task else {
                            continue;
                        };
                        let slice_len = geometry.lengths[task.part];
                        let res = {
                            let mut slices: Vec<&mut [u8]> = Vec::with_capacity(task.slices.len());
                            for raw in &task.slices {
                                // SAFETY: pairwise disjointness across all slots and parts was
                                // verified above, all backing slabs live in `targets` for the
                                // entire scope, and the GPU was synchronized after eviction.
                                let slice =
                                    unsafe { std::slice::from_raw_parts_mut(raw.ptr, raw.len) };
                                slices.push(slice);
                            }
                            source.read_expert_run_into_slices_unchecked(
                                &geometry.names[task.part],
                                task.start_expert,
                                &mut slices,
                            )
                        };
                        let (shape, dtype, read_slice_len) = match res {
                            Ok(meta) => meta,
                            Err(err) => {
                                failed.store(true, Ordering::Relaxed);
                                return Err(err);
                            }
                        };
                        if dtype != geometry.dtypes[task.part]
                            || shape.as_slice() != shapes[task.part]
                            || read_slice_len != slice_len
                        {
                            failed.store(true, Ordering::Relaxed);
                            anyhow::bail!("expert slice changed geometry");
                        }
                    }
                    Ok(())
                })
            })
            .collect();
        let mut first_err: Option<anyhow::Error> = None;
        for handle in handles {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(err)) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(anyhow::anyhow!("expert preadv worker panicked"));
                    }
                }
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    })
}

/// Parallel zero-copy read directly into freshly allocated unpooled,
/// residency-registered `StorageModeShared` Metal slab buffers (up to 64
/// triplets per slab). Caller MUST verify source identities before and after.
#[cfg(target_os = "macos")]
fn load_fresh_metal_slots_parallel(
    source: &RawGgufSource,
    device: &Device,
    geometry: &Geometry,
    experts: &[usize],
    cancel: Option<&AtomicBool>,
) -> Result<Vec<(usize, MetalExpertSlot)>> {
    use super::profile::{self, Detail};
    if experts.is_empty() || cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Ok(Vec::new());
    }
    let metal = device.as_metal_device()?;
    let (part_offsets, stride) = metal_slot_layout(geometry.lengths)?;
    ensure!(
        (stride as u64) <= geometry.charge,
        "expert slab stride exceeds charged reservation"
    );
    let options = objc2_metal::MTLResourceOptions(
        objc2_metal::MTLResourceOptions::StorageModeShared.0
            | objc2_metal::MTLResourceOptions::HazardTrackingModeUntracked.0,
    );
    let mut targets = Vec::with_capacity(experts.len());
    let mut new_slabs: Vec<Arc<candle_metal_kernels::metal::Buffer>> =
        Vec::with_capacity(experts.len().div_ceil(METAL_SLAB_MAX_SLOTS));
    {
        let _upload = profile::detail(Detail::ExpertUpload);
        for chunk in experts.chunks(METAL_SLAB_MAX_SLOTS) {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Ok(Vec::new());
            }
            let slab_slots = chunk.len();
            let slab_bytes = stride
                .checked_mul(slab_slots)
                .context("expert slab byte size overflow")?;
            let slab = Arc::new(
                metal
                    .device()
                    .new_buffer(slab_bytes, options)
                    .map_err(candle_core::Error::wrap)?,
            );
            ensure!(
                slab.length() >= slab_bytes && !slab.contents().is_null(),
                "allocated Metal expert slab has unexpected length or null pointer"
            );
            for (slot_idx, &expert) in chunk.iter().enumerate() {
                targets.push((
                    expert,
                    MetalExpertSlot {
                        buffer: Arc::clone(&slab),
                        slab_slots,
                        offset: slot_idx * stride,
                        lengths: geometry.lengths,
                        part_offsets,
                        stride,
                        charge: geometry.charge,
                    },
                ));
            }
            new_slabs.push(slab);
        }
    }
    fill_metal_slots_preadv(source, geometry, &mut targets, cancel)?;
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Ok(Vec::new());
    }
    if !new_slabs.is_empty() {
        let _upload = profile::detail(Detail::ExpertUpload);
        metal.register_buffers(new_slabs.iter().map(Arc::as_ref));
    }
    Ok(targets)
}

/// Group ascending unique expert IDs into contiguous runs per matrix bank,
/// bounded by `MAX_COALESCED_EXPERTS` and `MAX_SOURCE_READ_BYTES`.
fn build_coalesced_runs(
    sorted_experts: &[usize],
    lengths: &[usize; 3],
) -> Vec<(usize, usize, usize)> {
    let mut runs = Vec::with_capacity(sorted_experts.len() * 3);
    for (part, &slice_len) in lengths.iter().enumerate() {
        let max_run = (MAX_SOURCE_READ_BYTES / slice_len.max(1)).clamp(1, MAX_COALESCED_EXPERTS);
        let mut pos = 0;
        while pos < sorted_experts.len() {
            let start = sorted_experts[pos];
            let mut count = 1;
            while count < max_run
                && pos + count < sorted_experts.len()
                && sorted_experts[pos + count] == start + count
            {
                count += 1;
            }
            runs.push((part, pos, count));
            pos += count;
        }
    }
    runs
}

/// Single-device cache. Only preparation needs `&mut self`; the graph must still
/// serialize entire forwards, not just calls to this cache. Both key coordinates
/// are bounded (40 layers, 384 experts); synthetic layers may use smaller banks
/// and different geometry/charges. No growing HashMap or wrapping clock.
pub struct ExpertCache {
    source: Arc<RawGgufSource>,
    device: Device,
    budget: u64,
    production_geometry: bool,
    entries: ExpertLru,
    resident_bytes: u64,
    in_flight_bytes: u64,
    retired_bytes: u64,
    #[cfg(target_os = "macos")]
    free_slots: Vec<MetalExpertSlot>,
    #[cfg(target_os = "macos")]
    free_slot_bytes: u64,
    /// Set whenever any Metal slab slot is evicted from `entries` and cleared
    /// only after `device.synchronize()` succeeds, guaranteeing GPU-idle
    /// exclusivity before overwriting recycled or free slab slots.
    #[cfg(target_os = "macos")]
    evicted_slots_need_sync: bool,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl ExpertCache {
    /// Construct the production Metal cache with the exact loader reservation.
    /// This reserves a ledger limit, not an eager 72 GiB allocation. The graph
    /// owns one cache for this source/device; no backend or dispatch is selected.
    pub(crate) fn new(source: Arc<RawGgufSource>, device: Device) -> Result<Self> {
        ensure!(device.is_metal(), "native Maya expert cache requires Metal");
        let budget = deepseek41_expert_cache_budget(&device);
        Ok(Self::with_limit(source, device, budget, true))
    }

    fn with_limit(
        source: Arc<RawGgufSource>,
        device: Device,
        budget: u64,
        production_geometry: bool,
    ) -> Self {
        Self {
            source,
            device,
            budget,
            production_geometry,
            entries: ExpertLru::new(),
            resident_bytes: 0,
            in_flight_bytes: 0,
            retired_bytes: 0,
            #[cfg(target_os = "macos")]
            free_slots: Vec::new(),
            #[cfg(target_os = "macos")]
            free_slot_bytes: 0,
            #[cfg(target_os = "macos")]
            evicted_slots_need_sync: false,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    fn free_slot_bytes_u64(&self) -> u64 {
        #[cfg(target_os = "macos")]
        {
            self.free_slot_bytes
        }
        #[cfg(not(target_os = "macos"))]
        {
            0
        }
    }

    #[cfg(target_os = "macos")]
    fn reclaim_free_slot(&mut self, slot: MetalExpertSlot) {
        let key = slot.slab_key();
        let slab_slots = slot.slab_slots;
        self.free_slot_bytes += slot.charge;
        self.free_slots.push(slot);
        let vacant = self
            .free_slots
            .iter()
            .filter(|s| s.slab_key() == key)
            .count();
        if vacant == slab_slots {
            let strong = self
                .free_slots
                .iter()
                .find(|s| s.slab_key() == key)
                .map(|s| Arc::strong_count(&s.buffer))
                .unwrap_or(0);
            if strong == slab_slots {
                let mut retired = Vec::with_capacity(slab_slots);
                let mut slab_charge = 0u64;
                let mut i = 0;
                while i < self.free_slots.len() {
                    if self.free_slots[i].slab_key() == key {
                        let s = self.free_slots.swap_remove(i);
                        self.free_slot_bytes -= s.charge;
                        slab_charge += s.charge;
                        retired.push(s);
                    } else {
                        i += 1;
                    }
                }
                drop(retired);
                self.retired_bytes += slab_charge;
            }
        }
    }

    #[cfg(target_os = "macos")]
    fn take_free_slots(&mut self, geometry: &Geometry, limit: usize) -> Vec<MetalExpertSlot> {
        let mut out = Vec::with_capacity(self.free_slots.len().min(limit));
        let mut i = 0;
        while i < self.free_slots.len() && out.len() < limit {
            if self.free_slots[i].matches_geometry(geometry) {
                let slot = self.free_slots.swap_remove(i);
                self.free_slot_bytes = self.free_slot_bytes.saturating_sub(slot.charge);
                out.push(slot);
            } else {
                i += 1;
            }
        }
        out
    }

    /// Evict an entire Metal slab (all resident entries sharing `slot_idx`'s
    /// backing `MTLBuffer` plus any vacant sibling slots in `self.free_slots`)
    /// when every slot of that slab is evictable and none is currently checked
    /// out in `in_use_slabs`. Returns `true` iff the whole slab was retired,
    /// guaranteeing strict reduction in `resident_bytes + free_slot_bytes`.
    #[cfg(target_os = "macos")]
    fn try_evict_slab_of_entry(
        &mut self,
        slot_idx: usize,
        evictable: &impl Fn(&Entry) -> bool,
        in_use_slabs: &std::collections::HashSet<usize>,
    ) -> bool {
        let Some((target_key, slab_slots)) = self.entries.slots[slot_idx]
            .entry
            .as_ref()
            .and_then(|e| e.weights.slot.as_ref())
            .map(|s| (s.slab_key(), s.slab_slots))
        else {
            return false;
        };
        if in_use_slabs.contains(&target_key) {
            return false;
        }
        let free_in_slab = self
            .free_slots
            .iter()
            .filter(|s| s.slab_key() == target_key)
            .count();
        let mut resident_indices = Vec::with_capacity(slab_slots.saturating_sub(free_in_slab));
        let mut cursor = self.entries.oldest;
        while cursor != NO_SLOT {
            let lru_slot = &self.entries.slots[cursor];
            let entry = lru_slot.entry.as_ref().expect("occupied LRU link");
            if entry
                .weights
                .slot
                .as_ref()
                .is_some_and(|s| s.slab_key() == target_key)
            {
                if !evictable(entry) {
                    return false;
                }
                resident_indices.push(cursor);
            }
            cursor = lru_slot.next;
        }
        if resident_indices.len() + free_in_slab != slab_slots {
            return false;
        }
        let mut retired = Vec::with_capacity(slab_slots);
        let mut slab_charge = 0u64;
        for idx in resident_indices {
            let entry = self.entries.remove(idx);
            let charge = entry.charge;
            self.resident_bytes -= charge;
            self.evictions = self.evictions.saturating_add(1);
            super::profile::cache_events(0, 0, 1);
            if let Some(slot) = extract_recyclable_metal_slot(entry) {
                slab_charge += slot.charge;
                retired.push(slot);
            } else {
                // Defensive: `evictable` verified `Arc::strong_count == 1`, so
                // `extract_recyclable_metal_slot` must succeed for slab entries.
                self.retired_bytes += charge;
            }
        }
        let mut i = 0;
        while i < self.free_slots.len() {
            if self.free_slots[i].slab_key() == target_key {
                let s = self.free_slots.swap_remove(i);
                self.free_slot_bytes -= s.charge;
                slab_charge += s.charge;
                retired.push(s);
            } else {
                i += 1;
            }
        }
        debug_assert_eq!(retired.len(), slab_slots);
        debug_assert!(
            retired
                .first()
                .is_none_or(|s| Arc::strong_count(&s.buffer) == retired.len())
        );
        drop(retired);
        self.retired_bytes += slab_charge;
        self.evicted_slots_need_sync = true;
        true
    }

    /// Scan `self.entries` for a completely evictable whole Metal slab (not in
    /// `in_use_slabs`) or an evictable non-slab entry, and retire it to reduce
    /// `resident_bytes + free_slot_bytes`. Prefers mismatched-geometry slabs,
    /// then slabs with over-quota entries, then oldest LRU order.
    #[cfg(target_os = "macos")]
    fn find_and_evict_any_slab_or_nonslab(
        &mut self,
        evictable: &impl Fn(&Entry) -> bool,
        over_quota_threshold: Option<usize>,
        require_over_quota: bool,
        geometry: &Geometry,
        in_use_slabs: &std::collections::HashSet<usize>,
    ) -> bool {
        struct SlabScan {
            slab_slots: usize,
            matching_geometry: bool,
            all_evictable: bool,
            has_over_quota: bool,
            oldest_rank: usize,
            first_slot_idx: usize,
            resident_count: usize,
            free_count: usize,
        }
        let mut slabs: std::collections::HashMap<usize, SlabScan> =
            std::collections::HashMap::new();
        let mut nonslab_victim: Option<(bool, usize)> = None;
        let mut rank = 0usize;
        let mut cursor = self.entries.oldest;
        while cursor != NO_SLOT {
            let lru_slot = &self.entries.slots[cursor];
            let entry = lru_slot.entry.as_ref().expect("occupied LRU link");
            let is_evictable = evictable(entry);
            let is_over_quota = over_quota_threshold.is_some_and(|q| {
                q > 0 && (self.entries.layer_counts[entry.key.layer] as usize) > q
            });
            if let Some(slot) = entry.weights.slot.as_ref() {
                let key = slot.slab_key();
                let scan = slabs.entry(key).or_insert_with(|| SlabScan {
                    slab_slots: slot.slab_slots,
                    matching_geometry: slot.matches_geometry(geometry),
                    all_evictable: true,
                    has_over_quota: false,
                    oldest_rank: rank,
                    first_slot_idx: cursor,
                    resident_count: 0,
                    free_count: 0,
                });
                scan.resident_count += 1;
                scan.all_evictable &= is_evictable;
                scan.has_over_quota |= is_over_quota;
            } else if is_evictable && (!require_over_quota || is_over_quota) {
                match nonslab_victim {
                    None => nonslab_victim = Some((is_over_quota, cursor)),
                    Some((best_oq, _)) if is_over_quota && !best_oq => {
                        nonslab_victim = Some((true, cursor));
                    }
                    _ => {}
                }
            }
            rank += 1;
            cursor = lru_slot.next;
        }
        for s in &self.free_slots {
            if let Some(scan) = slabs.get_mut(&s.slab_key()) {
                scan.free_count += 1;
            }
        }
        let best_slab = slabs
            .into_iter()
            .filter(|(key, scan)| {
                scan.all_evictable
                    && !in_use_slabs.contains(key)
                    && scan.resident_count + scan.free_count == scan.slab_slots
                    && (!require_over_quota || scan.has_over_quota)
            })
            .min_by_key(|(_, scan)| {
                (
                    scan.matching_geometry, // false (mismatched) before true (matching)
                    !scan.has_over_quota,   // over-quota slabs before under-quota slabs
                    scan.oldest_rank,
                )
            })
            .map(|(_, scan)| scan.first_slot_idx);
        if let Some(first_slot_idx) = best_slab {
            return self.try_evict_slab_of_entry(first_slot_idx, evictable, in_use_slabs);
        }
        if let Some((_, idx)) = nonslab_victim {
            let entry = self.entries.remove(idx);
            self.resident_bytes -= entry.charge;
            self.retired_bytes += entry.charge;
            self.evictions = self.evictions.saturating_add(1);
            super::profile::cache_events(0, 0, 1);
            drop(entry);
            return true;
        }
        false
    }

    #[cfg(target_os = "macos")]
    fn find_matching_evictable_victim(
        &self,
        layer: usize,
        requested: &[bool; MAX_SELECTED],
        per_layer_quota: usize,
        geometry: &Geometry,
        over_quota_only: bool,
    ) -> Option<usize> {
        let evictable = |entry: &Entry| {
            !(entry.key.layer == layer && requested[entry.key.expert])
                && Arc::strong_count(&entry.weights) == 1
                && entry
                    .weights
                    .slot
                    .as_ref()
                    .is_some_and(|s| s.matches_geometry(geometry))
        };
        if per_layer_quota > 0 {
            let mut layers: Vec<(usize, u16)> = (0..MAX_LAYERS)
                .filter(|&ov| {
                    ov != layer && (self.entries.layer_counts[ov] as usize) > per_layer_quota
                })
                .map(|ov| (ov, self.entries.layer_counts[ov]))
                .collect();
            layers.sort_unstable_by_key(|b| std::cmp::Reverse(b.1));
            for (ov, _) in layers {
                if let Some(victim) = self.coldest_evictable_in_layer(ov, &evictable) {
                    return Some(victim);
                }
            }
        }
        if over_quota_only {
            return None;
        }
        let mut cursor = self.entries.oldest;
        while cursor != NO_SLOT {
            let slot = &self.entries.slots[cursor];
            let entry = slot.entry.as_ref().expect("occupied victim candidate");
            if evictable(entry) {
                return Some(cursor);
            }
            cursor = slot.next;
        }
        None
    }

    /// Snapshot the exact conservative ledger, including failed-cleanup charge.
    pub fn stats(&self) -> CacheStats {
        CacheStats {
            charged_bytes: self.resident_bytes
                + self.in_flight_bytes
                + self.retired_bytes
                + self.free_slot_bytes_u64(),
            entries: self.entries.len(),
            in_flight_bytes: self.in_flight_bytes,
            retired_bytes: self.retired_bytes,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
        }
    }

    fn geometry(&self, layer: usize) -> Result<Geometry> {
        ensure!(layer < MAX_LAYERS, "expert layer outside bounded cache");
        let names =
            ["gate", "up", "down"].map(|part| format!("blk.{layer}.ffn_{part}_exps.weight"));
        let [gate, up, down] = names.each_ref().map(|name| {
            self.source
                .content()
                .tensor_infos
                .get(name)
                .with_context(|| format!("missing expert bank {name}"))
        });
        let infos = [gate?, up?, down?];
        let coder = self.source.is_coder();
        let flash_1214 = self.source.is_1214_q2ks();
        ensure!(
            infos.iter().all(|info| info.shape.len() == 3
                && if flash_1214 {
                    info.dtype == DeepSeek4DType::Q2K
                } else if coder {
                    matches!(
                        info.dtype,
                        DeepSeek4DType::IQ1M
                            | DeepSeek4DType::IQ2XXS
                            | DeepSeek4DType::IQ2XS
                            | DeepSeek4DType::Q2K
                    )
                } else {
                    info.dtype == DeepSeek4DType::IQ1S
                }),
            "unsupported rank-3 expert banks"
        );
        let (experts, ffn, hidden) = (infos[0].shape[0], infos[0].shape[1], infos[0].shape[2]);
        ensure!(
            experts > 0 && experts <= MAX_SELECTED && ffn > 0 && hidden > 0,
            "invalid expert bank geometry"
        );
        ensure!(
            infos[1].shape == [experts, ffn, hidden] && infos[2].shape == [experts, hidden, ffn],
            "gate/up/down expert bank shape/count mismatch"
        );
        if self.production_geometry {
            let expected_experts = if coder && !flash_1214 { 192 } else { 384 };
            ensure!(
                (experts, ffn, hidden) == (expected_experts, 2304, 5120),
                "unsupported Maya expert geometry"
            );
        }
        // Validate row block alignment, each complete bank count, and each
        // single-expert I/O bound BEFORE reading any of the three matrices.
        let mut lengths = [0; 3];
        let mut charge = 0u64;
        for (index, info) in infos.iter().enumerate() {
            let length = info
                .dtype
                .byte_len(info.shape[2])?
                .checked_mul(info.shape[1])
                .context("expert matrix length overflow")?;
            ensure!(
                length <= MAX_SOURCE_READ_BYTES,
                "expert exceeds bounded source I/O"
            );
            ensure!(
                length.checked_mul(experts) == Some(info.byte_len()?),
                "expert bank byte count mismatch"
            );
            lengths[index] = length;
            charge = charge
                .checked_add(rounded_charge(length)?)
                .context("expert charge overflow")?;
        }
        Ok(Geometry {
            names,
            experts,
            ffn,
            hidden,
            lengths,
            dtypes: infos.map(|info| info.dtype),
            charge,
        })
    }

    /// Plan a bounded, host-staged disk prefetch of currently missing experts
    /// for `layer`, capped at `max_experts` (CPU tests).
    #[cfg(test)]
    pub(crate) fn plan_layer_prefetch(
        &self,
        layer: usize,
        max_experts: usize,
    ) -> Result<Option<PrefetchPlan>> {
        if layer >= MAX_LAYERS || max_experts == 0 {
            return Ok(None);
        }
        let geometry = self.geometry(layer)?;
        let mut missing = Vec::with_capacity(geometry.experts.min(max_experts));
        for expert in 0..geometry.experts {
            if self.entries.lookup(ExpertKey { layer, expert }) == NO_SLOT {
                missing.push(expert);
                if missing.len() >= max_experts {
                    break;
                }
            }
        }
        if missing.is_empty() {
            return Ok(None);
        }
        Ok(Some(PrefetchPlan {
            source: Arc::clone(&self.source),
            layer,
            geometry,
            experts: missing,
        }))
    }

    /// Begin a zero-copy async Metal prefetch for `next_layer` while the GPU
    /// is idle (right after router readback). Reclaims over-quota evicted
    /// victims' `MTLBuffer`s directly (avoiding `MTLDevice::newBuffer` and
    /// `MTLResidencySet::commit()` churn) and charges their reservation under
    /// `in_flight_bytes` inside `self.budget`.
    #[cfg(target_os = "macos")]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn begin_metal_prefetch(
        &mut self,
        next_layer: usize,
        max_experts: usize,
    ) -> Result<Option<MetalPrefetchPlan>> {
        use super::profile::{self, Detail};
        if next_layer >= MAX_LAYERS
            || max_experts == 0
            || !self.device.is_metal()
            || self.in_flight_bytes != 0
        {
            return Ok(None);
        }
        let geometry = self.geometry(next_layer)?;
        let mut missing = Vec::with_capacity(geometry.experts.min(max_experts));
        for expert in 0..geometry.experts {
            if self.entries.lookup(ExpertKey {
                layer: next_layer,
                expert,
            }) == NO_SLOT
            {
                missing.push(expert);
                if missing.len() >= max_experts {
                    break;
                }
            }
        }
        if missing.is_empty() {
            return Ok(None);
        }
        self.synchronize_retired()?;
        let bookkeeping = profile::detail(Detail::ExpertBookkeeping);
        let quota = self.per_layer_quota(&geometry);
        let mut recycled = self.take_free_slots(&geometry, missing.len());
        if quota > 0 {
            let requested_none = [false; MAX_SELECTED];
            let evictable_other_layer = |entry: &Entry| {
                entry.key.layer != next_layer && Arc::strong_count(&entry.weights) == 1
            };
            loop {
                let used_bytes = self.resident_bytes + self.free_slot_bytes + self.in_flight_bytes;
                let avail_slots =
                    (self.budget.saturating_sub(used_bytes) / geometry.charge) as usize;
                // `avail_slots` already covers both the slots taken into `recycled`
                // (no longer counted in `resident_bytes` or `free_slot_bytes`) and
                // any headroom for fresh slabs.
                if avail_slots >= missing.len() {
                    break;
                }
                if recycled.len() < missing.len()
                    && let Some(victim) = self.find_matching_evictable_victim(
                        next_layer,
                        &requested_none,
                        quota,
                        &geometry,
                        true,
                    )
                {
                    let entry = self.entries.remove(victim);
                    let charge = entry.charge;
                    self.resident_bytes -= charge;
                    self.evictions = self.evictions.saturating_add(1);
                    profile::cache_events(0, 0, 1);
                    if let Some(slot) = extract_recyclable_metal_slot(entry) {
                        self.evicted_slots_need_sync = true;
                        recycled.push(slot);
                    } else {
                        self.retired_bytes += charge;
                    }
                    continue;
                }
                let in_use_slabs: std::collections::HashSet<usize> =
                    recycled.iter().map(MetalExpertSlot::slab_key).collect();
                if !self.find_and_evict_any_slab_or_nonslab(
                    &evictable_other_layer,
                    Some(quota),
                    true,
                    &geometry,
                    &in_use_slabs,
                ) {
                    break;
                }
            }
        }
        drop(bookkeeping);
        if let Err(err) = self.synchronize_retired() {
            for slot in recycled {
                self.reclaim_free_slot(slot);
            }
            return Err(err);
        }
        let avail_bytes = self
            .budget
            .saturating_sub(self.resident_bytes + self.free_slot_bytes + self.in_flight_bytes);
        let max_actual = (avail_bytes / geometry.charge) as usize;
        let actual = missing.len().min(max_actual);
        if actual == 0 {
            for slot in recycled {
                self.reclaim_free_slot(slot);
            }
            self.synchronize_retired()?;
            return Ok(None);
        }
        missing.truncate(actual);
        if recycled.len() > actual {
            for slot in recycled.split_off(actual) {
                self.reclaim_free_slot(slot);
            }
            self.synchronize_retired()?;
        }
        let reserved_bytes = geometry
            .charge
            .checked_mul(actual as u64)
            .context("prefetch reservation overflow")?;
        self.in_flight_bytes = self
            .in_flight_bytes
            .checked_add(reserved_bytes)
            .context("prefetch in_flight_bytes overflow")?;
        debug_assert!(self.stats().charged_bytes <= self.budget);
        Ok(Some(MetalPrefetchPlan {
            source: Arc::clone(&self.source),
            device: self.device.clone(),
            layer: next_layer,
            geometry,
            experts: missing,
            recycled,
            reserved_bytes,
        }))
    }

    /// Reconcile an unused or cancelled [`MetalPrefetchResult`] on early exit.
    #[cfg(target_os = "macos")]
    pub(crate) fn abort_metal_prefetch(&mut self, result: MetalPrefetchResult) -> Result<()> {
        debug_assert!(self.in_flight_bytes >= result.reserved_bytes);
        self.in_flight_bytes = self.in_flight_bytes.saturating_sub(result.reserved_bytes);
        for (_, slot) in result.ready {
            self.reclaim_free_slot(slot);
        }
        for slot in result.spare {
            self.reclaim_free_slot(slot);
        }
        self.synchronize_retired()
    }

    /// Reconcile an unexecuted [`MetalPrefetchPlan`] when an error occurs
    /// before handing it to a background worker.
    #[cfg(target_os = "macos")]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn abort_metal_prefetch_plan(&mut self, plan: MetalPrefetchPlan) -> Result<()> {
        debug_assert!(self.in_flight_bytes >= plan.reserved_bytes);
        self.in_flight_bytes = self.in_flight_bytes.saturating_sub(plan.reserved_bytes);
        for slot in plan.recycled {
            self.reclaim_free_slot(slot);
        }
        self.synchronize_retired()
    }

    /// Reconcile ledger state after a prefetch worker thread panics, releasing
    /// `in_flight_bytes` and conservatively syncing any buffers dropped during
    /// unwind.
    #[cfg(target_os = "macos")]
    pub(crate) fn abort_panicked_metal_prefetch(&mut self, reserved_bytes: u64) -> Result<()> {
        debug_assert!(self.in_flight_bytes >= reserved_bytes);
        self.in_flight_bytes = self.in_flight_bytes.saturating_sub(reserved_bytes);
        self.retired_bytes = self.retired_bytes.saturating_add(reserved_bytes);
        self.evicted_slots_need_sync = true;
        self.synchronize_retired()
    }

    /// Commit a completed [`MetalPrefetchResult`] for `layer` and prepare the
    /// requested weighted route union. On warm passes, all missing experts are
    /// already populated inside resident slab slots and publish with zero
    /// disk reads, zero buffer allocations, and zero residency commits.
    #[cfg(target_os = "macos")]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn prepare_weighted_with_metal_prefetch(
        &mut self,
        layer: usize,
        experts_with_counts: &[(usize, u16)],
        prefetched: Option<MetalPrefetchResult>,
    ) -> Result<SelectedExperts> {
        let mut experts = Vec::with_capacity(experts_with_counts.len().min(MAX_SELECTED));
        let mut weights = [0u16; MAX_SELECTED];
        for &(expert, count) in experts_with_counts {
            experts.push(expert);
            if expert < MAX_SELECTED {
                weights[expert] = weights[expert].saturating_add(count);
            }
        }
        let mut prefetched_ready: Vec<(usize, MetalExpertSlot)> = Vec::new();
        if let Some(outcome) = prefetched {
            debug_assert!(self.in_flight_bytes >= outcome.reserved_bytes);
            self.in_flight_bytes = self.in_flight_bytes.saturating_sub(outcome.reserved_bytes);
            if let Some(err) = outcome.error {
                for (_, slot) in outcome.ready {
                    self.reclaim_free_slot(slot);
                }
                for slot in outcome.spare {
                    self.reclaim_free_slot(slot);
                }
                if let Err(cleanup) = self.synchronize_retired() {
                    return Err(err.context(format!("expert prefetch cleanup failed: {cleanup:#}")));
                }
                return Err(err);
            }
            for slot in outcome.spare {
                self.reclaim_free_slot(slot);
            }
            if outcome.layer == layer && !outcome.ready.is_empty() {
                if let Err(err) = self.source.check_expert_identities(false) {
                    for (_, slot) in outcome.ready {
                        self.reclaim_free_slot(slot);
                    }
                    if let Err(cleanup) = self.synchronize_retired() {
                        return Err(
                            err.context(format!("expert prefetch cleanup failed: {cleanup:#}"))
                        );
                    }
                    return Err(err);
                }
                prefetched_ready = outcome.ready;
            } else {
                for (_, slot) in outcome.ready {
                    self.reclaim_free_slot(slot);
                }
            }
        }
        self.prepare_inner_with_recycled(
            layer,
            &experts,
            &weights,
            prefetched_ready,
            |source, device, geometry, missing, recycled, staged| {
                load_missing_experts(source, device, geometry, missing, recycled, staged)
            },
        )
    }

    /// Pin every already-resident expert in `experts_with_counts` immediately
    /// (returning their [`SelectedExperts`] lease with zero disk I/O) and
    /// prepare a [`MetalPrefetchPlan`] for the exact missing experts of `layer`.
    ///
    /// Callers can immediately launch GPU execution of the shared expert and
    /// all resident hit experts while a background thread streams the exact
    /// misses via [`MetalPrefetchPlan::execute_exact`], then publish them with
    /// [`Self::commit_exact_metal_misses`]. Zero speculative bytes are read.
    #[cfg(target_os = "macos")]
    pub(crate) fn begin_exact_metal_misses(
        &mut self,
        layer: usize,
        experts_with_counts: &[(usize, u16)],
    ) -> Result<(SelectedExperts, Option<MetalPrefetchPlan>)> {
        use super::profile::{self, Detail};
        ensure!(
            self.device.is_metal(),
            "begin_exact_metal_misses requires Metal"
        );
        ensure!(
            self.in_flight_bytes == 0,
            "cannot overlap exact misses while another Metal prefetch is in flight"
        );
        let bookkeeping = profile::detail(Detail::ExpertBookkeeping);
        let geometry = self.geometry(layer)?;
        let mut keys = Vec::new();
        keys.try_reserve_exact(experts_with_counts.len().min(MAX_SELECTED))?;
        let mut requested = [false; MAX_SELECTED];
        let mut weights = [0u16; MAX_SELECTED];
        for &(expert, count) in experts_with_counts {
            ensure!(expert < geometry.experts, "expert ID outside bank");
            weights[expert] = weights[expert].saturating_add(count);
            if !requested[expert] {
                requested[expert] = true;
                keys.push(ExpertKey { layer, expert });
            }
        }
        let mut hit_keys = Vec::with_capacity(keys.len());
        let mut miss_keys = Vec::new();
        for &key in &keys {
            if self.entries.lookup(key) != NO_SLOT {
                hit_keys.push(key);
            } else {
                miss_keys.push(key);
            }
        }
        let misses = miss_keys.len();
        let missing_charge = geometry
            .charge
            .checked_mul(misses as u64)
            .context("expert union charge overflow")?;
        if self
            .resident_bytes
            .checked_add(self.free_slot_bytes)
            .and_then(|n| n.checked_add(self.in_flight_bytes))
            .and_then(|n| n.checked_add(missing_charge))
            .is_none_or(|n| n > self.budget)
        {
            let mut pinned_nonslab = 0u64;
            let mut pinned_slabs: std::collections::HashMap<usize, (usize, u64, bool, usize)> =
                std::collections::HashMap::new();
            for entry in self.entries.iter() {
                let is_pinned = (entry.key.layer == layer && requested[entry.key.expert])
                    || Arc::strong_count(&entry.weights) > 1;
                if !is_pinned {
                    continue;
                }
                if let Some(slot) = entry.weights.slot.as_ref() {
                    let rec = pinned_slabs.entry(slot.slab_key()).or_insert((
                        slot.slab_slots,
                        slot.charge,
                        slot.matches_geometry(&geometry),
                        0,
                    ));
                    rec.3 += 1;
                    continue;
                }
                pinned_nonslab = pinned_nonslab
                    .checked_add(entry.charge)
                    .context("pinned expert charge overflow")?;
            }
            let mut min_required = pinned_nonslab
                .checked_add(self.in_flight_bytes)
                .context("pinned expert charge overflow")?;
            let mut reusable_in_pinned_slabs = 0usize;
            for (_key, (slab_slots, charge, matching, pinned_count)) in pinned_slabs {
                let slab_bytes = charge
                    .checked_mul(slab_slots as u64)
                    .context("pinned slab charge overflow")?;
                min_required = min_required
                    .checked_add(slab_bytes)
                    .context("pinned expert charge overflow")?;
                if matching {
                    reusable_in_pinned_slabs += slab_slots.saturating_sub(pinned_count);
                }
            }
            let extra_misses = misses.saturating_sub(reusable_in_pinned_slabs);
            let extra_missing_charge = geometry
                .charge
                .checked_mul(extra_misses as u64)
                .context("expert union charge overflow")?;
            ensure!(
                min_required
                    .checked_add(extra_missing_charge)
                    .is_some_and(|n| n <= self.budget),
                "expert cache budget insufficient for requested union and outstanding leases"
            );
        }

        self.entries
            .reserve(misses, self.budget, self.production_geometry)?;
        drop(bookkeeping);
        self.synchronize_retired()?;

        let bookkeeping = profile::detail(Detail::ExpertBookkeeping);
        // Pin and touch all hits before any eviction so every hit has
        // Arc::strong_count >= 2 and cannot be evicted.
        let mut hit_selected = Vec::with_capacity(hit_keys.len());
        for &key in &hit_keys {
            let idx = self.entries.lookup(key);
            let entry = self.entries.slots[idx]
                .entry
                .as_ref()
                .expect("resident hit expert");
            hit_selected.push((key, Arc::clone(&entry.weights)));
            self.entries.record_use(key, weights[key.expert]);
            self.entries.touch(idx);
        }
        if misses == 0 {
            let hit_count = hit_keys.len() as u64;
            self.hits = self.hits.saturating_add(hit_count);
            profile::cache_events(hit_count, 0, 0);
            debug_assert!(self.stats().charged_bytes <= self.budget);
            drop(bookkeeping);
            return Ok((
                SelectedExperts {
                    entries: hit_selected,
                },
                None,
            ));
        }

        let per_layer_quota = self.per_layer_quota(&geometry);
        let mut recycled = self.take_free_slots(&geometry, misses);
        while self.resident_bytes + self.free_slot_bytes + self.in_flight_bytes + missing_charge
            > self.budget
        {
            let evictable = |entry: &Entry| {
                !(entry.key.layer == layer && requested[entry.key.expert])
                    && Arc::strong_count(&entry.weights) == 1
            };
            let in_use_slabs: std::collections::HashSet<usize> =
                recycled.iter().map(MetalExpertSlot::slab_key).collect();
            let mut made_progress = false;
            if let Some(victim) = self.find_eviction_victim(layer, &requested, per_layer_quota) {
                let slot_meta = self.entries.slots[victim]
                    .entry
                    .as_ref()
                    .expect("occupied victim")
                    .weights
                    .slot
                    .as_ref()
                    .map(|s| s.matches_geometry(&geometry));
                match slot_meta {
                    None => {
                        let entry = self.entries.remove(victim);
                        self.resident_bytes -= entry.charge;
                        self.retired_bytes += entry.charge;
                        self.evictions = self.evictions.saturating_add(1);
                        profile::cache_events(0, 0, 1);
                        drop(entry);
                        made_progress = true;
                    }
                    Some(true) if recycled.len() < misses => {
                        let entry = self.entries.remove(victim);
                        let charge = entry.charge;
                        self.resident_bytes -= charge;
                        self.evictions = self.evictions.saturating_add(1);
                        profile::cache_events(0, 0, 1);
                        if let Some(slot) = extract_recyclable_metal_slot(entry) {
                            self.evicted_slots_need_sync = true;
                            recycled.push(slot);
                        } else {
                            self.retired_bytes += charge;
                        }
                        made_progress = true;
                    }
                    Some(_) => {
                        if self.try_evict_slab_of_entry(victim, &evictable, &in_use_slabs)
                            || self.find_and_evict_any_slab_or_nonslab(
                                &evictable,
                                Some(per_layer_quota),
                                false,
                                &geometry,
                                &in_use_slabs,
                            )
                        {
                            made_progress = true;
                        } else if recycled.len() < misses
                            && let Some(match_victim) = self.find_matching_evictable_victim(
                                layer,
                                &requested,
                                per_layer_quota,
                                &geometry,
                                false,
                            )
                        {
                            let entry = self.entries.remove(match_victim);
                            let charge = entry.charge;
                            self.resident_bytes -= charge;
                            self.evictions = self.evictions.saturating_add(1);
                            profile::cache_events(0, 0, 1);
                            if let Some(slot) = extract_recyclable_metal_slot(entry) {
                                self.evicted_slots_need_sync = true;
                                recycled.push(slot);
                            } else {
                                self.retired_bytes += charge;
                            }
                            made_progress = true;
                        }
                    }
                }
            }
            if !made_progress {
                drop(bookkeeping);
                for slot in recycled {
                    self.reclaim_free_slot(slot);
                }
                let err = anyhow::anyhow!("expert leases changed during exact-miss preparation");
                return Err(match self.synchronize_retired() {
                    Ok(()) => err,
                    Err(cleanup) => {
                        err.context(format!("expert eviction cleanup failed: {cleanup:#}"))
                    }
                });
            }
        }
        drop(bookkeeping);
        // Synchronize evicted slots BEFORE spawning background SSD writes
        // (typically a ~10us no-op because router readback just drained the GPU).
        if let Err(err) = self.synchronize_retired() {
            for slot in recycled {
                self.reclaim_free_slot(slot);
            }
            return Err(err);
        }
        let hit_count = hit_keys.len() as u64;
        let miss_count = misses as u64;
        self.hits = self.hits.saturating_add(hit_count);
        self.misses = self.misses.saturating_add(miss_count);
        profile::cache_events(hit_count, miss_count, 0);
        self.in_flight_bytes = self
            .in_flight_bytes
            .checked_add(missing_charge)
            .context("exact-miss in_flight_bytes overflow")?;
        debug_assert!(self.stats().charged_bytes <= self.budget);
        let plan = MetalPrefetchPlan {
            source: Arc::clone(&self.source),
            device: self.device.clone(),
            layer,
            geometry,
            experts: miss_keys.into_iter().map(|k| k.expert).collect(),
            recycled,
            reserved_bytes: missing_charge,
        };
        Ok((
            SelectedExperts {
                entries: hit_selected,
            },
            Some(plan),
        ))
    }

    /// Publish the populated [`MetalPrefetchResult`] produced by
    /// [`MetalPrefetchPlan::execute_exact`] into the LRU cache with zero disk
    /// reads, zero buffer allocations, and zero GPU synchronization.
    #[cfg(target_os = "macos")]
    pub(crate) fn commit_exact_metal_misses(
        &mut self,
        layer: usize,
        experts_with_counts: &[(usize, u16)],
        outcome: MetalPrefetchResult,
    ) -> Result<SelectedExperts> {
        use super::profile::{self, Detail};
        debug_assert!(self.in_flight_bytes >= outcome.reserved_bytes);
        self.in_flight_bytes = self.in_flight_bytes.saturating_sub(outcome.reserved_bytes);
        for slot in outcome.spare {
            self.reclaim_free_slot(slot);
        }
        if let Some(err) = outcome.error {
            for (_, slot) in outcome.ready {
                self.reclaim_free_slot(slot);
            }
            if let Err(cleanup) = self.synchronize_retired() {
                return Err(err.context(format!("exact-miss cleanup failed: {cleanup:#}")));
            }
            return Err(err);
        }
        if outcome.layer != layer {
            for (_, slot) in outcome.ready {
                self.reclaim_free_slot(slot);
            }
            self.synchronize_retired()?;
            anyhow::bail!(
                "exact-miss outcome layer {} does not match expected layer {layer}",
                outcome.layer
            );
        }
        let geometry = match self.geometry(layer) {
            Ok(g) => g,
            Err(err) => {
                for (_, slot) in outcome.ready {
                    self.reclaim_free_slot(slot);
                }
                let _ = self.synchronize_retired();
                return Err(err);
            }
        };
        if !outcome.ready.is_empty()
            && let Err(err) = self.source.check_expert_identities(false)
        {
            for (_, slot) in outcome.ready {
                self.reclaim_free_slot(slot);
            }
            if let Err(cleanup) = self.synchronize_retired() {
                return Err(err.context(format!("exact-miss cleanup failed: {cleanup:#}")));
            }
            return Err(err);
        }
        let mut weights = [0u16; MAX_SELECTED];
        for &(expert, count) in experts_with_counts {
            if expert < MAX_SELECTED {
                weights[expert] = weights[expert].saturating_add(count);
            }
        }
        let bookkeeping = profile::detail(Detail::ExpertBookkeeping);
        let mut staged: Vec<Entry> = Vec::with_capacity(outcome.ready.len());
        let mut ready_iter = outcome.ready.into_iter();
        let mut wrap_err: Option<anyhow::Error> = None;
        while let Some((expert, slot)) = ready_iter.next() {
            let key = ExpertKey { layer, expert };
            if self.entries.lookup(key) != NO_SLOT || !slot.matches_geometry(&geometry) {
                self.reclaim_free_slot(slot);
                continue;
            }
            match wrap_metal_slot(&self.device, &geometry, slot) {
                Ok(w) => staged.push(Entry {
                    key,
                    weights: w,
                    charge: geometry.charge,
                }),
                Err((err, failing_slot)) => {
                    self.reclaim_free_slot(failing_slot);
                    for (_, s) in ready_iter {
                        self.reclaim_free_slot(s);
                    }
                    wrap_err = Some(err);
                    break;
                }
            }
        }
        if let Some(err) = wrap_err {
            drop(bookkeeping);
            for entry in staged.drain(..) {
                if let Some(slot) = extract_recyclable_metal_slot(entry) {
                    self.reclaim_free_slot(slot);
                } else {
                    self.retired_bytes += geometry.charge;
                }
            }
            if let Err(cleanup) = self.synchronize_retired() {
                return Err(err.context(format!("exact-miss wrap cleanup failed: {cleanup:#}")));
            }
            return Err(err);
        }
        let mut selected = Vec::with_capacity(staged.len());
        let mut added_bytes = 0u64;
        for entry in staged {
            let key = entry.key;
            let arc = Arc::clone(&entry.weights);
            added_bytes += entry.charge;
            self.entries.insert(entry);
            let idx = self.entries.lookup(key);
            self.entries.record_use(key, weights[key.expert]);
            self.entries.touch(idx);
            selected.push((key, arc));
        }
        self.resident_bytes += added_bytes;
        debug_assert!(self.stats().charged_bytes <= self.budget);
        drop(bookkeeping);
        Ok(SelectedExperts { entries: selected })
    }

    /// Atomically prepare up to 384 distinct experts in one layer. Repeated IDs
    /// are deduplicated. The requested union and every outstanding Arc lease are
    /// pinned across all misses. Insufficient capacity/invalid IDs fail before
    /// source I/O and do not mutate the cache. On a read/upload error no new
    /// entries are published; valid old entries may remain or have been evicted.
    pub fn prepare(&mut self, layer: usize, experts: &[usize]) -> Result<SelectedExperts> {
        let default_weight = if experts.len() <= 16 {
            DECODE_FREQ_WEIGHT
        } else {
            PREFILL_DEFAULT_FREQ_WEIGHT
        };
        let mut weights = [0u16; MAX_SELECTED];
        for &expert in experts {
            if expert < MAX_SELECTED {
                weights[expert] = default_weight;
            }
        }
        self.prepare_inner_with_recycled(
            layer,
            experts,
            &weights,
            #[cfg(target_os = "macos")]
            Vec::new(),
            #[cfg(not(target_os = "macos"))]
            (),
            |source, device, geometry, missing, recycled, staged| {
                load_missing_experts(source, device, geometry, missing, recycled, staged)
            },
        )
    }

    /// Prepare experts with per-expert route counts and optional host-staged
    /// prefetched bytes (CPU tests).
    #[cfg(test)]
    pub(crate) fn prepare_weighted(
        &mut self,
        layer: usize,
        experts_with_counts: &[(usize, u16)],
        prefetched: Option<&mut PrefetchedLayer>,
    ) -> Result<SelectedExperts> {
        let mut experts = Vec::with_capacity(experts_with_counts.len().min(MAX_SELECTED));
        let mut weights = [0u16; MAX_SELECTED];
        for &(expert, count) in experts_with_counts {
            experts.push(expert);
            if expert < MAX_SELECTED {
                weights[expert] = weights[expert].saturating_add(count);
            }
        }
        self.prepare_inner_with_recycled(
            layer,
            &experts,
            &weights,
            #[cfg(target_os = "macos")]
            Vec::new(),
            #[cfg(not(target_os = "macos"))]
            (),
            |source, device, geometry, missing, _recycled, staged| {
                load_missing_experts_host_prefetched(
                    source, device, geometry, missing, prefetched, staged,
                )
            },
        )
    }

    #[cfg(test)]
    fn prepare_with(
        &mut self,
        layer: usize,
        experts: &[usize],
        mut read: impl FnMut(&RawGgufSource, &str, usize, &Device) -> Result<RawTensor>,
    ) -> Result<SelectedExperts> {
        let weights = [1u16; MAX_SELECTED];
        self.prepare_inner_with_recycled(
            layer,
            experts,
            &weights,
            #[cfg(target_os = "macos")]
            Vec::new(),
            #[cfg(not(target_os = "macos"))]
            (),
            |source, device, geometry, missing, _recycled, staged| {
                for &key in missing {
                    let mut matrix =
                        |index: usize, shape: [usize; 2]| -> Result<DeepSeek4QMatMul> {
                            let raw = read(source, &geometry.names[index], key.expert, device)?;
                            ensure!(
                                raw.dtype() == geometry.dtypes[index]
                                    && raw.shape() == shape
                                    && raw.byte_len() == geometry.lengths[index],
                                "expert slice changed geometry"
                            );
                            DeepSeek4QMatMul::new(Arc::new(raw))
                        };
                    let weights = ExpertTriplet {
                        gate: matrix(0, [geometry.ffn, geometry.hidden])?,
                        up: matrix(1, [geometry.ffn, geometry.hidden])?,
                        down: matrix(2, [geometry.hidden, geometry.ffn])?,
                        #[cfg(target_os = "macos")]
                        slot: None,
                    };
                    staged.push(Entry {
                        key,
                        weights: Arc::new(weights),
                        charge: geometry.charge,
                    });
                }
                Ok(())
            },
        )
    }

    #[cfg(target_os = "macos")]
    fn reclaim_prefetched_and_sync(
        &mut self,
        prefetched: Vec<(usize, MetalExpertSlot)>,
        err: anyhow::Error,
    ) -> anyhow::Error {
        for (_, slot) in prefetched {
            self.reclaim_free_slot(slot);
        }
        match self.synchronize_retired() {
            Ok(()) => err,
            Err(cleanup) => err.context(format!("expert prefetch cleanup failed: {cleanup:#}")),
        }
    }

    fn prepare_inner_with_recycled(
        &mut self,
        layer: usize,
        experts: &[usize],
        weights: &[u16; MAX_SELECTED],
        #[cfg(target_os = "macos")] mut prefetched_ready: Vec<(usize, MetalExpertSlot)>,
        #[cfg(not(target_os = "macos"))] _prefetched_ready: (),
        load: impl FnOnce(
            &RawGgufSource,
            &Device,
            &Geometry,
            &[ExpertKey],
            &mut RecycledArg,
            &mut Vec<Entry>,
        ) -> Result<()>,
    ) -> Result<SelectedExperts> {
        use super::profile::{self, Detail};
        type ValidationOutput = (
            Geometry,
            Vec<ExpertKey>,
            [bool; MAX_SELECTED],
            Vec<ExpertKey>,
            u64,
            Vec<(ExpertKey, Arc<ExpertTriplet>)>,
            Vec<Entry>,
        );
        let validation = (|| -> Result<ValidationOutput> {
            let bookkeeping = profile::detail(Detail::ExpertBookkeeping);
            let geometry = self.geometry(layer)?;
            let mut keys = Vec::new();
            keys.try_reserve_exact(experts.len().min(MAX_SELECTED))?;
            let mut requested = [false; MAX_SELECTED];
            for &expert in experts {
                ensure!(expert < geometry.experts, "expert ID outside bank");
                let key = ExpertKey { layer, expert };
                if !requested[expert] {
                    requested[expert] = true;
                    keys.push(key);
                }
            }
            let mut missing_keys = Vec::new();
            missing_keys.try_reserve_exact(keys.len())?;
            for &key in &keys {
                if self.entries.lookup(key) == NO_SLOT {
                    missing_keys.push(key);
                }
            }
            let misses = missing_keys.len();
            let missing_charge = geometry
                .charge
                .checked_mul(misses as u64)
                .context("expert union charge overflow")?;
            // Only skip the full pinned-union scan when ALL residents, free
            // slots, in-flight reservations, and misses fit in budget.
            if self
                .resident_bytes
                .checked_add(self.free_slot_bytes_u64())
                .and_then(|n| n.checked_add(self.in_flight_bytes))
                .and_then(|n| n.checked_add(missing_charge))
                .is_none_or(|n| n > self.budget)
            {
                let mut pinned_nonslab = 0u64;
                #[cfg(target_os = "macos")]
                let mut pinned_slabs: std::collections::HashMap<
                    usize,
                    (usize, u64, bool, usize),
                > = std::collections::HashMap::new();
                for entry in self.entries.iter() {
                    let is_pinned = (entry.key.layer == layer && requested[entry.key.expert])
                        || Arc::strong_count(&entry.weights) > 1;
                    if !is_pinned {
                        continue;
                    }
                    #[cfg(target_os = "macos")]
                    if let Some(slot) = entry.weights.slot.as_ref() {
                        let rec = pinned_slabs.entry(slot.slab_key()).or_insert((
                            slot.slab_slots,
                            slot.charge,
                            slot.matches_geometry(&geometry),
                            0,
                        ));
                        rec.3 += 1;
                        continue;
                    }
                    pinned_nonslab = pinned_nonslab
                        .checked_add(entry.charge)
                        .context("pinned expert charge overflow")?;
                }
                let mut min_required = pinned_nonslab
                    .checked_add(self.in_flight_bytes)
                    .context("pinned expert charge overflow")?;
                #[cfg(target_os = "macos")]
                let extra_misses = {
                    let mut reusable_in_pinned_slabs = 0usize;
                    for (_key, (slab_slots, charge, matching, pinned_count)) in pinned_slabs {
                        let slab_bytes = charge
                            .checked_mul(slab_slots as u64)
                            .context("pinned slab charge overflow")?;
                        min_required = min_required
                            .checked_add(slab_bytes)
                            .context("pinned expert charge overflow")?;
                        if matching {
                            reusable_in_pinned_slabs += slab_slots.saturating_sub(pinned_count);
                        }
                    }
                    misses.saturating_sub(reusable_in_pinned_slabs)
                };
                #[cfg(not(target_os = "macos"))]
                let extra_misses = misses;
                let extra_missing_charge = geometry
                    .charge
                    .checked_mul(extra_misses as u64)
                    .context("expert union charge overflow")?;
                ensure!(
                    min_required
                        .checked_add(extra_missing_charge)
                        .is_some_and(|n| n <= self.budget),
                    "expert cache budget insufficient for requested union and outstanding leases"
                );
            }

            let mut selected = Vec::new();
            selected.try_reserve_exact(keys.len())?;
            let mut staged = Vec::new();
            staged.try_reserve_exact(misses)?;
            // Every later slot/index/link operation is allocation-free. Reserve
            // before eviction/I/O, including slots needed by the complete staging.
            self.entries
                .reserve(misses, self.budget, self.production_geometry)?;
            drop(bookkeeping);
            // Any previous failed cleanup is retried before touching the LRU.
            self.synchronize_retired()?;
            Ok((
                geometry,
                keys,
                requested,
                missing_keys,
                missing_charge,
                selected,
                staged,
            ))
        })();
        let (geometry, keys, requested, missing_keys, missing_charge, mut selected, mut staged) =
            match validation {
                Ok(v) => v,
                Err(err) => {
                    #[cfg(target_os = "macos")]
                    {
                        return Err(self.reclaim_prefetched_and_sync(prefetched_ready, err));
                    }
                    #[cfg(not(target_os = "macos"))]
                    return Err(err);
                }
            };

        let misses = missing_keys.len();
        let bookkeeping = profile::detail(Detail::ExpertBookkeeping);
        let per_layer_quota = self.per_layer_quota(&geometry);

        #[cfg(target_os = "macos")]
        let mut prefetched_hits: Vec<(ExpertKey, MetalExpertSlot)> = Vec::new();
        #[cfg(target_os = "macos")]
        let disk_missing_keys: Vec<ExpertKey>;
        #[cfg(target_os = "macos")]
        let mut recycled: RecycledArg = Vec::new();

        #[cfg(not(target_os = "macos"))]
        let disk_missing_keys = missing_keys;
        #[cfg(not(target_os = "macos"))]
        let mut recycled: RecycledArg = ();

        #[cfg(target_os = "macos")]
        {
            if !prefetched_ready.is_empty() {
                let mut is_missing = [false; MAX_SELECTED];
                for &key in &missing_keys {
                    is_missing[key.expert] = true;
                }
                let mut have_prefetched = [false; MAX_SELECTED];
                prefetched_hits.reserve(prefetched_ready.len().min(misses));
                for (expert, slot) in prefetched_ready.drain(..) {
                    if expert < MAX_SELECTED
                        && is_missing[expert]
                        && !have_prefetched[expert]
                        && slot.matches_geometry(&geometry)
                    {
                        have_prefetched[expert] = true;
                        prefetched_hits.push((ExpertKey { layer, expert }, slot));
                    } else {
                        self.reclaim_free_slot(slot);
                    }
                }
                disk_missing_keys = missing_keys
                    .iter()
                    .copied()
                    .filter(|key| !have_prefetched[key.expert])
                    .collect();
            } else {
                disk_missing_keys = missing_keys;
            }
            if !disk_missing_keys.is_empty() && !self.free_slots.is_empty() {
                recycled = self.take_free_slots(&geometry, disk_missing_keys.len());
            }
        }

        while self.resident_bytes
            + self.free_slot_bytes_u64()
            + self.in_flight_bytes
            + missing_charge
            > self.budget
        {
            #[cfg(target_os = "macos")]
            if self.device.is_metal() {
                let evictable = |entry: &Entry| {
                    !(entry.key.layer == layer && requested[entry.key.expert])
                        && Arc::strong_count(&entry.weights) == 1
                };
                let in_use_slabs: std::collections::HashSet<usize> = prefetched_hits
                    .iter()
                    .map(|(_, s)| s.slab_key())
                    .chain(recycled.iter().map(MetalExpertSlot::slab_key))
                    .collect();
                let mut made_progress = false;
                if let Some(victim) = self.find_eviction_victim(layer, &requested, per_layer_quota)
                {
                    let slot_meta = self.entries.slots[victim]
                        .entry
                        .as_ref()
                        .expect("occupied victim")
                        .weights
                        .slot
                        .as_ref()
                        .map(|s| s.matches_geometry(&geometry));
                    match slot_meta {
                        None => {
                            let entry = self.entries.remove(victim);
                            self.resident_bytes -= entry.charge;
                            self.retired_bytes += entry.charge;
                            self.evictions = self.evictions.saturating_add(1);
                            profile::cache_events(0, 0, 1);
                            drop(entry);
                            made_progress = true;
                        }
                        Some(true) if recycled.len() < disk_missing_keys.len() => {
                            let entry = self.entries.remove(victim);
                            let charge = entry.charge;
                            self.resident_bytes -= charge;
                            self.evictions = self.evictions.saturating_add(1);
                            profile::cache_events(0, 0, 1);
                            if let Some(slot) = extract_recyclable_metal_slot(entry) {
                                self.evicted_slots_need_sync = true;
                                recycled.push(slot);
                            } else {
                                self.retired_bytes += charge;
                            }
                            made_progress = true;
                        }
                        Some(_) => {
                            if self.try_evict_slab_of_entry(victim, &evictable, &in_use_slabs)
                                || self.find_and_evict_any_slab_or_nonslab(
                                    &evictable,
                                    Some(per_layer_quota),
                                    false,
                                    &geometry,
                                    &in_use_slabs,
                                )
                            {
                                made_progress = true;
                            } else if recycled.len() < disk_missing_keys.len()
                                && let Some(match_victim) = self.find_matching_evictable_victim(
                                    layer,
                                    &requested,
                                    per_layer_quota,
                                    &geometry,
                                    false,
                                )
                            {
                                let entry = self.entries.remove(match_victim);
                                let charge = entry.charge;
                                self.resident_bytes -= charge;
                                self.evictions = self.evictions.saturating_add(1);
                                profile::cache_events(0, 0, 1);
                                if let Some(slot) = extract_recyclable_metal_slot(entry) {
                                    self.evicted_slots_need_sync = true;
                                    recycled.push(slot);
                                } else {
                                    self.retired_bytes += charge;
                                }
                                made_progress = true;
                            }
                        }
                    }
                }
                if !made_progress {
                    drop(bookkeeping);
                    for (_, slot) in prefetched_hits {
                        self.reclaim_free_slot(slot);
                    }
                    for slot in recycled {
                        self.reclaim_free_slot(slot);
                    }
                    let err = anyhow::anyhow!("expert leases changed during preparation");
                    return Err(match self.synchronize_retired() {
                        Ok(()) => err,
                        Err(cleanup) => {
                            err.context(format!("expert eviction cleanup failed: {cleanup:#}"))
                        }
                    });
                }
                continue;
            }
            let victim = self
                .find_eviction_victim(layer, &requested, per_layer_quota)
                .context("expert leases changed during preparation")?;
            let entry = self.entries.remove(victim);
            self.resident_bytes -= entry.charge;
            self.retired_bytes += entry.charge;
            self.evictions = self.evictions.saturating_add(1);
            profile::cache_events(0, 0, 1);
            drop(entry);
        }
        drop(bookkeeping);
        // A pre-eviction wait is NOT sufficient: this wait happens after
        // victims were removed/dropped so both Candle's pool prune AND
        // recycled slab slot exclusivity against in-flight GPU work are guaranteed.
        if let Err(err) = self.synchronize_retired() {
            #[cfg(target_os = "macos")]
            {
                for (_, slot) in prefetched_hits {
                    self.reclaim_free_slot(slot);
                }
                for slot in recycled {
                    self.reclaim_free_slot(slot);
                }
            }
            return Err(err);
        }
        let hit_count = (keys.len() - misses) as u64;
        let miss_count = misses as u64;
        self.hits = self.hits.saturating_add(hit_count);
        self.misses = self.misses.saturating_add(miss_count);
        profile::cache_events(hit_count, miss_count, 0);
        self.in_flight_bytes = self
            .in_flight_bytes
            .checked_add(missing_charge)
            .context("expert in_flight_bytes overflow")?;

        let mut load_err: Option<anyhow::Error> = None;
        #[cfg(target_os = "macos")]
        {
            let mut pf_iter = prefetched_hits.into_iter();
            while let Some((key, slot)) = pf_iter.next() {
                match wrap_metal_slot(&self.device, &geometry, slot) {
                    Ok(weights) => staged.push(Entry {
                        key,
                        weights,
                        charge: geometry.charge,
                    }),
                    Err((err, failing_slot)) => {
                        recycled.push(failing_slot);
                        recycled.extend(pf_iter.map(|(_, s)| s));
                        load_err = Some(err);
                        break;
                    }
                }
            }
        }
        if load_err.is_none()
            && !disk_missing_keys.is_empty()
            && let Err(err) = load(
                &self.source,
                &self.device,
                &geometry,
                &disk_missing_keys,
                &mut recycled,
                &mut staged,
            )
        {
            load_err = Some(err);
        }
        if let Some(error) = load_err {
            #[cfg(target_os = "macos")]
            let recovered_bytes = {
                for entry in staged.drain(..) {
                    if let Some(slot) = extract_recyclable_metal_slot(entry) {
                        recycled.push(slot);
                    }
                }
                let mut bytes = 0u64;
                for slot in recycled {
                    bytes = bytes.saturating_add(slot.charge);
                    self.reclaim_free_slot(slot);
                }
                bytes
            };
            #[cfg(not(target_os = "macos"))]
            let recovered_bytes = 0u64;
            drop(staged); // Includes every complete non-slab temporary from earlier misses.
            self.in_flight_bytes = self.in_flight_bytes.saturating_sub(missing_charge);
            self.retired_bytes += missing_charge.saturating_sub(recovered_bytes);
            if let Err(cleanup) = self.synchronize_retired() {
                // Keep the conservative reservation until a later successful
                // wait. Never upload over an unpruned failed temporary.
                return Err(error.context(format!("expert cleanup failed: {cleanup:#}")));
            }
            return Err(error);
        }
        #[cfg(target_os = "macos")]
        for slot in recycled {
            self.reclaim_free_slot(slot);
        }
        let bookkeeping = profile::detail(Detail::ExpertBookkeeping);
        for entry in staged {
            self.entries.insert(entry);
        }
        self.resident_bytes += missing_charge;
        self.in_flight_bytes = self.in_flight_bytes.saturating_sub(missing_charge);
        for key in keys {
            let index = self.entries.lookup(key);
            let entry = self.entries.slots[index]
                .entry
                .as_ref()
                .expect("prepared expert");
            selected.push((key, Arc::clone(&entry.weights)));
            self.entries.record_use(key, weights[key.expert]);
            self.entries.touch(index);
        }
        debug_assert!(self.stats().charged_bytes <= self.budget);
        drop(bookkeeping);
        Ok(SelectedExperts { entries: selected })
    }

    fn per_layer_quota(&self, geometry: &Geometry) -> usize {
        if !self.production_geometry {
            return 0;
        }
        Self::per_layer_quota_for_budget(self.budget, geometry.charge, geometry.experts)
    }

    /// Balanced per-layer hot-expert quota when the full 40-layer model
    /// exceeds the cache budget. Reserves one full active leased layer (with
    /// exact current-layer miss overlap, no second full layer is prefetched
    /// simultaneously) plus a small decode cushion.
    fn per_layer_quota_for_budget(budget: u64, triplet_charge: u64, experts: usize) -> usize {
        if triplet_charge == 0 || experts == 0 {
            return 0;
        }
        let max_triplets = (budget / triplet_charge) as usize;
        let total_triplets = MAX_LAYERS.saturating_mul(experts);
        if max_triplets >= total_triplets || max_triplets <= experts {
            return 0;
        }
        let shared = max_triplets - experts;
        (shared / (MAX_LAYERS - 1)).saturating_sub(1).min(experts)
    }

    fn coldest_evictable_in_layer(
        &self,
        ov: usize,
        evictable: &impl Fn(&Entry) -> bool,
    ) -> Option<usize> {
        if self.entries.index.is_empty() {
            return None;
        }
        let base = ov * MAX_SELECTED;
        let mut best: Option<(usize, u16)> = None;
        for expert in 0..MAX_SELECTED {
            let slot_idx = self.entries.index[base + expert];
            if slot_idx == NO_SLOT {
                continue;
            }
            let entry = self.entries.slots[slot_idx]
                .entry
                .as_ref()
                .expect("occupied indexed slot");
            if !evictable(entry) {
                continue;
            }
            let freq = self.entries.freq(entry.key);
            if best.is_none_or(|(_, best_freq)| freq < best_freq) {
                best = Some((slot_idx, freq));
                if freq == 0 {
                    break;
                }
            }
        }
        best.map(|(slot_idx, _)| slot_idx)
    }

    fn find_over_quota_victim(
        &self,
        layer: usize,
        requested: &[bool; MAX_SELECTED],
        per_layer_quota: usize,
    ) -> Option<usize> {
        if per_layer_quota == 0 {
            return None;
        }
        let evictable = |entry: &Entry| {
            !(entry.key.layer == layer && requested[entry.key.expert])
                && Arc::strong_count(&entry.weights) == 1
        };
        let mut best_layer: Option<(usize, u16)> = None;
        for ov in 0..MAX_LAYERS {
            if ov == layer {
                continue;
            }
            let count = self.entries.layer_counts[ov];
            if (count as usize) > per_layer_quota
                && best_layer.is_none_or(|(_, best_count)| count > best_count)
            {
                best_layer = Some((ov, count));
            }
        }
        if let Some((ov, _)) = best_layer {
            if let Some(victim) = self.coldest_evictable_in_layer(ov, &evictable) {
                return Some(victim);
            }
            for other in 0..MAX_LAYERS {
                if other == layer || other == ov {
                    continue;
                }
                if (self.entries.layer_counts[other] as usize) > per_layer_quota
                    && let Some(victim) = self.coldest_evictable_in_layer(other, &evictable)
                {
                    return Some(victim);
                }
            }
        }
        None
    }

    fn find_eviction_victim(
        &self,
        layer: usize,
        requested: &[bool; MAX_SELECTED],
        per_layer_quota: usize,
    ) -> Option<usize> {
        if let Some(victim) = self.find_over_quota_victim(layer, requested, per_layer_quota) {
            return Some(victim);
        }
        let evictable = |entry: &Entry| {
            !(entry.key.layer == layer && requested[entry.key.expert])
                && Arc::strong_count(&entry.weights) == 1
        };
        // Pass 2: global oldest-first LRU fallback.
        let mut cursor = self.entries.oldest;
        while cursor != NO_SLOT {
            let slot = &self.entries.slots[cursor];
            let entry = slot.entry.as_ref().expect("occupied victim candidate");
            if evictable(entry) {
                return Some(cursor);
            }
            cursor = slot.next;
        }
        None
    }

    fn synchronize_retired(&mut self) -> Result<()> {
        #[cfg(target_os = "macos")]
        let need_sync = self.retired_bytes > 0 || self.evicted_slots_need_sync;
        #[cfg(not(target_os = "macos"))]
        let need_sync = self.retired_bytes > 0;
        if !need_sync {
            return Ok(());
        }
        let _wait = super::profile::detail(super::profile::Detail::ExpertRetirementWait);
        self.device
            .synchronize()
            .context("synchronizing/pruning expert buffers")?;
        self.retired_bytes = 0;
        #[cfg(target_os = "macos")]
        {
            self.evicted_slots_need_sync = false;
        }
        Ok(())
    }
}

fn load_missing_experts(
    source: &RawGgufSource,
    device: &Device,
    geometry: &Geometry,
    missing: &[ExpertKey],
    #[cfg(target_os = "macos")] recycled: &mut RecycledArg,
    #[cfg(not(target_os = "macos"))] _recycled: &mut RecycledArg,
    staged: &mut Vec<Entry>,
) -> Result<()> {
    use super::profile::{self, Detail};
    if missing.is_empty() {
        return Ok(());
    }
    let shapes = geometry.shapes();
    let mut assembled_triplets: Vec<Option<Arc<ExpertTriplet>>> = vec![None; missing.len()];
    let mut remaining: Vec<(usize, ExpertKey)> = Vec::new();

    #[cfg(target_os = "macos")]
    {
        let rec_count = recycled.len().min(missing.len());
        if rec_count > 0 {
            let taken: Vec<MetalExpertSlot> = recycled.drain(..rec_count).collect();
            let mut rec_targets: Vec<(usize, MetalExpertSlot)> = Vec::with_capacity(rec_count);
            let mut expert_to_miss = [usize::MAX; MAX_SELECTED];
            for ((miss_idx, &key), slot) in missing.iter().enumerate().take(rec_count).zip(taken) {
                expert_to_miss[key.expert] = miss_idx;
                rec_targets.push((key.expert, slot));
            }
            let io_res = (|| -> Result<()> {
                source.check_expert_identities(true)?;
                fill_metal_slots_preadv(source, geometry, &mut rec_targets, None)?;
                source.check_expert_identities(false)?;
                Ok(())
            })();
            if let Err(err) = io_res {
                recycled.extend(rec_targets.into_iter().map(|(_, s)| s));
                return Err(err);
            }
            let mut iter = rec_targets.into_iter();
            while let Some((expert, slot)) = iter.next() {
                match wrap_metal_slot(device, geometry, slot) {
                    Ok(triplet) => {
                        let miss_idx = expert_to_miss[expert];
                        assembled_triplets[miss_idx] = Some(triplet);
                    }
                    Err((err, failing_slot)) => {
                        recycled.push(failing_slot);
                        recycled.extend(iter.map(|(_, s)| s));
                        for triplet in assembled_triplets.into_iter().flatten() {
                            if let Some(s) = extract_recyclable_metal_slot_from_weights(triplet) {
                                recycled.push(s);
                            }
                        }
                        return Err(err);
                    }
                }
            }
        }
        for (miss_idx, &key) in missing.iter().enumerate().skip(rec_count) {
            remaining.push((miss_idx, key));
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        for (miss_idx, &key) in missing.iter().enumerate() {
            remaining.push((miss_idx, key));
        }
    }

    if !remaining.is_empty() {
        #[cfg(target_os = "macos")]
        if device.is_metal() {
            let recover_assembled =
                |assembled: &mut [Option<Arc<ExpertTriplet>>], out: &mut Vec<MetalExpertSlot>| {
                    for slot_opt in assembled.iter_mut() {
                        if let Some(triplet) = slot_opt.take()
                            && let Some(s) = extract_recyclable_metal_slot_from_weights(triplet)
                        {
                            out.push(s);
                        }
                    }
                };
            if let Err(err) = source.check_expert_identities(true) {
                recover_assembled(&mut assembled_triplets, recycled);
                return Err(err);
            }
            remaining.sort_unstable_by_key(|&(_, key)| key.expert);
            let sorted_experts: Vec<usize> = remaining.iter().map(|&(_, k)| k.expert).collect();
            let fresh = match load_fresh_metal_slots_parallel(
                source,
                device,
                geometry,
                &sorted_experts,
                None,
            ) {
                Ok(fresh) => fresh,
                Err(err) => {
                    recover_assembled(&mut assembled_triplets, recycled);
                    return Err(err);
                }
            };
            if let Err(err) = source.check_expert_identities(false) {
                recycled.extend(fresh.into_iter().map(|(_, s)| s));
                recover_assembled(&mut assembled_triplets, recycled);
                return Err(err);
            }
            let mut expert_to_miss = [usize::MAX; MAX_SELECTED];
            for &(miss_idx, key) in &remaining {
                expert_to_miss[key.expert] = miss_idx;
            }
            let mut iter = fresh.into_iter();
            while let Some((expert, slot)) = iter.next() {
                match wrap_metal_slot(device, geometry, slot) {
                    Ok(triplet) => {
                        let miss_idx = expert_to_miss[expert];
                        assembled_triplets[miss_idx] = Some(triplet);
                    }
                    Err((err, failing_slot)) => {
                        recycled.push(failing_slot);
                        recycled.extend(iter.map(|(_, s)| s));
                        recover_assembled(&mut assembled_triplets, recycled);
                        return Err(err);
                    }
                }
            }
            remaining.clear();
        }
    }

    if !remaining.is_empty() {
        let total_bytes: usize = geometry
            .lengths
            .iter()
            .sum::<usize>()
            .saturating_mul(remaining.len());
        if total_bytes < MIN_PARALLEL_IO_BYTES {
            let mut scratch = Vec::new();
            for &(miss_idx, key) in &remaining {
                let mut matrix = |index: usize| -> Result<DeepSeek4QMatMul> {
                    let raw = source.read_expert_slice_with_scratch(
                        &geometry.names[index],
                        key.expert,
                        device,
                        &mut scratch,
                    )?;
                    ensure!(
                        raw.dtype() == geometry.dtypes[index]
                            && raw.shape() == shapes[index]
                            && raw.byte_len() == geometry.lengths[index],
                        "expert slice changed geometry"
                    );
                    DeepSeek4QMatMul::new(Arc::new(raw))
                };
                assembled_triplets[miss_idx] = Some(Arc::new(ExpertTriplet {
                    gate: matrix(0)?,
                    up: matrix(1)?,
                    down: matrix(2)?,
                    #[cfg(target_os = "macos")]
                    slot: None,
                }));
            }
        } else {
            source.check_expert_identities(true)?;
            remaining.sort_unstable_by_key(|&(_, key)| key.expert);
            let sorted_experts: Vec<usize> = remaining.iter().map(|&(_, k)| k.expert).collect();
            {
                let runs = build_coalesced_runs(&sorted_experts, &geometry.lengths);
                let workers = MAX_IO_WORKERS.min(runs.len());
                let next = AtomicUsize::new(0);
                let failed = AtomicBool::new(false);
                let chunks = std::thread::scope(|scope| {
                    let handles: Vec<_> = (0..workers)
                        .map(|_| {
                            scope.spawn(|| -> Result<Vec<(usize, usize, DeepSeek4QMatMul)>> {
                                let mut scratch = Vec::new();
                                let mut local = Vec::new();
                                while !failed.load(Ordering::Relaxed) {
                                    let idx = next.fetch_add(1, Ordering::Relaxed);
                                    if idx >= runs.len() {
                                        break;
                                    }
                                    let (part, start_pos, count) = runs[idx];
                                    let start_expert = sorted_experts[start_pos];
                                    let (shape, dtype, slice_len) = match source
                                        .read_expert_run_bytes_unchecked(
                                            &geometry.names[part],
                                            start_expert,
                                            count,
                                            &mut scratch,
                                        ) {
                                        Ok(meta) => meta,
                                        Err(err) => {
                                            failed.store(true, Ordering::Relaxed);
                                            return Err(err);
                                        }
                                    };
                                    if dtype != geometry.dtypes[part]
                                        || shape.as_slice() != shapes[part]
                                        || slice_len != geometry.lengths[part]
                                    {
                                        failed.store(true, Ordering::Relaxed);
                                        anyhow::bail!("expert slice changed geometry");
                                    }
                                    for k in 0..count {
                                        let lo = k * slice_len;
                                        let hi = lo + slice_len;
                                        let (miss_idx, _) = remaining[start_pos + k];
                                        let _upload = profile::detail(Detail::ExpertUpload);
                                        let raw = match Tensor::from_slice(
                                            &scratch[lo..hi],
                                            slice_len,
                                            device,
                                        )
                                        .map_err(anyhow::Error::from)
                                        .and_then(|t| RawTensor::new(shape.clone(), dtype, t))
                                        {
                                            Ok(raw) => raw,
                                            Err(err) => {
                                                failed.store(true, Ordering::Relaxed);
                                                return Err(err);
                                            }
                                        };
                                        match DeepSeek4QMatMul::new(Arc::new(raw)) {
                                            Ok(mm) => local.push((miss_idx, part, mm)),
                                            Err(err) => {
                                                failed.store(true, Ordering::Relaxed);
                                                return Err(err);
                                            }
                                        }
                                    }
                                }
                                Ok(local)
                            })
                        })
                        .collect();
                    let mut out = Vec::with_capacity(workers);
                    let mut first_err: Option<anyhow::Error> = None;
                    for handle in handles {
                        match handle.join() {
                            Ok(Ok(part)) => {
                                if first_err.is_none() {
                                    out.push(part);
                                }
                            }
                            Ok(Err(err)) => {
                                if first_err.is_none() {
                                    first_err = Some(err);
                                }
                            }
                            Err(_) => {
                                if first_err.is_none() {
                                    first_err = Some(anyhow::anyhow!("expert I/O worker panicked"));
                                }
                            }
                        }
                    }
                    match first_err {
                        Some(err) => Err(err),
                        None => Ok(out),
                    }
                })?;
                source.check_expert_identities(false)?;
                let mut assembled_parts: Vec<[Option<DeepSeek4QMatMul>; 3]> =
                    (0..missing.len()).map(|_| [None, None, None]).collect();
                for (miss_idx, part, mm) in chunks.into_iter().flatten() {
                    assembled_parts[miss_idx][part] = Some(mm);
                }
                for &(miss_idx, _) in &remaining {
                    let [gate, up, down] = std::mem::take(&mut assembled_parts[miss_idx]);
                    assembled_triplets[miss_idx] = Some(Arc::new(ExpertTriplet {
                        gate: gate.context("missing loaded gate expert slice")?,
                        up: up.context("missing loaded up expert slice")?,
                        down: down.context("missing loaded down expert slice")?,
                        #[cfg(target_os = "macos")]
                        slot: None,
                    }));
                }
            }
        }
    }

    for (&key, weights) in missing.iter().zip(assembled_triplets) {
        staged.push(Entry {
            key,
            weights: weights.context("missing assembled expert triplet")?,
            charge: geometry.charge,
        });
    }
    Ok(())
}

#[cfg(test)]
fn load_missing_experts_host_prefetched(
    source: &RawGgufSource,
    device: &Device,
    geometry: &Geometry,
    missing: &[ExpertKey],
    mut prefetched: Option<&mut PrefetchedLayer>,
    staged: &mut Vec<Entry>,
) -> Result<()> {
    if missing.is_empty() {
        return Ok(());
    }
    let shapes = geometry.shapes();
    let mut from_prefetch: Vec<(usize, [Vec<u8>; 3])> = Vec::new();
    let mut from_disk: Vec<ExpertKey> = Vec::new();
    let mut disk_map: Vec<usize> = Vec::new();
    for (miss_idx, &key) in missing.iter().enumerate() {
        if let Some(bytes) = prefetched
            .as_deref_mut()
            .and_then(|pf| pf.take(key.layer, key.expert))
        {
            from_prefetch.push((miss_idx, bytes));
        } else {
            disk_map.push(miss_idx);
            from_disk.push(key);
        }
    }
    let mut entries: Vec<Option<Entry>> = (0..missing.len()).map(|_| None).collect();
    if !from_prefetch.is_empty() {
        source.check_expert_identities(false)?;
        for (miss_idx, bytes) in from_prefetch {
            let mut out: [Option<DeepSeek4QMatMul>; 3] = [None, None, None];
            for (part, buf) in bytes.into_iter().enumerate() {
                ensure!(
                    buf.len() == geometry.lengths[part],
                    "prefetched expert slice length mismatch"
                );
                let raw = RawTensor::new(
                    shapes[part].to_vec(),
                    geometry.dtypes[part],
                    Tensor::from_slice(&buf, buf.len(), device)?,
                )?;
                out[part] = Some(DeepSeek4QMatMul::new(Arc::new(raw))?);
            }
            let [Some(gate), Some(up), Some(down)] = out else {
                unreachable!()
            };
            entries[miss_idx] = Some(Entry {
                key: missing[miss_idx],
                weights: Arc::new(ExpertTriplet {
                    gate,
                    up,
                    down,
                    #[cfg(target_os = "macos")]
                    slot: None,
                }),
                charge: geometry.charge,
            });
        }
    }
    if !from_disk.is_empty() {
        let mut disk_staged = Vec::with_capacity(from_disk.len());
        #[cfg(target_os = "macos")]
        let mut no_recycled = Vec::new();
        #[cfg(not(target_os = "macos"))]
        let mut no_recycled = ();
        load_missing_experts(
            source,
            device,
            geometry,
            &from_disk,
            &mut no_recycled,
            &mut disk_staged,
        )?;
        for (miss_idx, entry) in disk_map.into_iter().zip(disk_staged) {
            entries[miss_idx] = Some(entry);
        }
    }
    for entry in entries {
        staged.push(entry.context("missing staged host-prefetched entry")?);
    }
    Ok(())
}

fn rounded_charge(bytes: usize) -> Result<u64> {
    let bytes = u64::try_from(bytes).context("expert buffer length exceeds u64")?;
    bytes
        .checked_add(ALLOCATION_GRANULE - 1)
        .map(|n| n / ALLOCATION_GRANULE * ALLOCATION_GRANULE)
        .context("expert buffer rounded charge overflow")
}

#[cfg(test)]
#[path = "expert_lru_cpu.rs"]
mod expert_lru_cpu;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deepseek4_gguf::fixtures;
    use std::collections::HashMap;
    use std::fs::File;
    use tempfile::NamedTempFile;

    const WIDTH: usize = 256;
    const MATRIX_BYTES: usize = WIDTH * WIDTH / 256 * 50;
    const TRIPLET_CHARGE: u64 = 3 * ALLOCATION_GRANULE;

    fn banks(layers: usize, experts: usize, ffn: usize, hidden: usize) -> NamedTempFile {
        let mut specs = Vec::new();
        let mut offset = 0;
        for layer in 0..layers {
            for part in ["gate", "up", "down"] {
                let shape = if part == "down" {
                    vec![experts, hidden, ffn]
                } else {
                    vec![experts, ffn, hidden]
                };
                let length = DeepSeek4DType::IQ1S
                    .byte_len(experts * ffn * hidden)
                    .unwrap() as u64;
                specs.push((
                    format!("blk.{layer}.ffn_{part}_exps.weight"),
                    shape,
                    19,
                    offset,
                ));
                offset += length;
            }
        }
        let specs = specs
            .iter()
            .map(|(name, shape, dtype, offset)| (name.as_str(), shape.as_slice(), *dtype, *offset))
            .collect::<Vec<_>>();
        fixtures::sparse(&HashMap::new(), &specs).0
    }

    fn source(file: &NamedTempFile) -> Result<Arc<RawGgufSource>> {
        Ok(Arc::new(RawGgufSource::new(File::open(file.path())?)?))
    }

    fn cache(file: &NamedTempFile, triplets: u64) -> Result<ExpertCache> {
        Ok(ExpertCache::with_limit(
            source(file)?,
            Device::Cpu,
            triplets * TRIPLET_CHARGE,
            false,
        ))
    }

    fn assert_ledger(cache: &ExpertCache) {
        let stats = cache.stats();
        let resident: u64 = cache.entries.iter().map(|entry| entry.charge).sum();
        assert_eq!(
            stats.charged_bytes,
            resident + stats.in_flight_bytes + stats.retired_bytes + cache.free_slot_bytes_u64()
        );
        assert!(stats.charged_bytes <= cache.budget, "{stats:?}");
        assert_eq!(stats.in_flight_bytes, 0);
        assert_eq!(stats.retired_bytes, 0);
        #[cfg(target_os = "macos")]
        {
            let free_sum: u64 = cache.free_slots.iter().map(|s| s.charge).sum();
            assert_eq!(free_sum, cache.free_slot_bytes);
            let mut slabs: HashMap<usize, (usize, usize, usize)> = HashMap::new();
            for entry in cache.entries.iter() {
                if let Some(slot) = entry.weights.slot.as_ref() {
                    let rec = slabs
                        .entry(slot.slab_key())
                        .or_insert((slot.slab_slots, 0, 0));
                    assert_eq!(rec.0, slot.slab_slots);
                    rec.1 += 1;
                }
            }
            for slot in &cache.free_slots {
                let rec = slabs
                    .entry(slot.slab_key())
                    .or_insert((slot.slab_slots, 0, 0));
                assert_eq!(rec.0, slot.slab_slots);
                rec.2 += 1;
            }
            for (slab_slots, resident_cnt, free_cnt) in slabs.into_values() {
                assert!(
                    resident_cnt > 0,
                    "completely vacant slab lingered in free_slots (free={free_cnt}/{slab_slots})"
                );
                assert_eq!(
                    resident_cnt + free_cnt,
                    slab_slots,
                    "slab slot leak detected: resident={resident_cnt} free={free_cnt} total={slab_slots}"
                );
            }
        }
    }

    #[test]
    fn host_diag_expert_selected_bytes_cache_and_identity_failure() -> Result<()> {
        if crate::test_in_subprocess(concat!(
            module_path!(),
            "::host_diag_expert_selected_bytes_cache_and_identity_failure"
        )) {
            return Ok(());
        }
        use super::super::profile::{self, Detail};
        let file = banks(1, 4, WIDTH, WIDTH);
        let mut cache = cache(&file, 2)?;
        let _guard = profile::HostGuard::enable();
        drop(cache.prepare(0, &[0, 0, 1])?);
        drop(cache.prepare(0, &[0])?);
        drop(cache.prepare(0, &[2])?);
        let snapshot = profile::host_snapshot();
        assert_eq!(snapshot.cache_events, [1, 3, 1]);
        let reads = snapshot.details[Detail::ExpertRead as usize];
        assert_eq!(reads.calls, 9);
        assert_eq!(reads.requested_bytes, 9 * MATRIX_BYTES as u64);
        assert_eq!(reads.completed_bytes, reads.requested_bytes);
        assert_eq!(
            snapshot.details[Detail::ExpertMetadataPre as usize].calls,
            9
        );
        assert_eq!(
            snapshot.details[Detail::ExpertMetadataPost as usize].calls,
            9
        );
        assert_eq!(
            snapshot.details[Detail::ExpertRetirementWait as usize].calls,
            1
        );
        assert_ledger(&cache);
        profile::reset();
        // Ordinary descriptor mutation must still reject BEFORE payload reads.
        file.as_file()
            .set_len(file.as_file().metadata()?.len() - 1)?;
        let error = cache
            .prepare(0, &[3])
            .err()
            .context("mutated source accepted")?;
        assert!(error.to_string().contains("identity"));
        let snapshot = profile::host_snapshot();
        assert_eq!(
            snapshot.details[Detail::ExpertMetadataPre as usize].calls,
            1
        );
        assert_eq!(
            snapshot.details[Detail::ExpertMetadataPost as usize].calls,
            0
        );
        assert_eq!(
            snapshot.details[Detail::ExpertRead as usize].requested_bytes,
            0
        );
        assert_eq!(snapshot.cache_events, [0, 1, 1]);
        assert_eq!(cache.stats().entries, 1);
        assert_ledger(&cache);
        Ok(())
    }

    #[test]
    fn deepseek41_host_budget_covers_production_cache_bookkeeping() -> Result<()> {
        use std::mem::size_of;

        // Descriptor-only production geometry: no bank reads or GPU allocation.
        let file = banks(1, 384, 2304, 5120);
        let cache = ExpertCache::with_limit(
            source(&file)?,
            Device::Cpu,
            DEEPSEEK41_EXPERT_CACHE_BYTES,
            true,
        );
        let geometry = cache.geometry(0)?;
        assert_eq!(geometry.charge, PRODUCTION_TRIPLET_CHARGE);
        assert_eq!(MODEL_HOST_VECTOR_BYTES, 578_560);
        let max_resident = cache.budget / geometry.charge;
        let slots = max_resident + MAX_SELECTED as u64;
        // Slot includes Entry, the Option tag and both occupied/free links.
        // Triplet includes all three QMatMuls; RawTensor its Tensor handle.
        // Add Arc control blocks and each independent rank-two shape allocation.
        let direct_slot_bytes = (size_of::<Slot>()
            + size_of::<ExpertTriplet>()
            + 2 * size_of::<usize>()
            + 3 * (size_of::<RawTensor>() + 4 * size_of::<usize>()))
            as u64;
        assert!(direct_slot_bytes * 4 <= EXPERT_HOST_SLOT_BYTES);
        let scratch_bytes = MAX_SELECTED
            * (size_of::<ExpertKey>()
                + size_of::<(ExpertKey, Arc<ExpertTriplet>)>()
                + size_of::<Entry>())
            + size_of::<[bool; MAX_SELECTED]>();
        let index_bytes = KEY_CAPACITY * (size_of::<usize>() + size_of::<u16>());
        let lru_header_bytes = size_of::<ExpertLru>();
        let bounded_slots = slots.min(KEY_CAPACITY as u64);
        let mut lru = ExpertLru::new();
        lru.reserve(MAX_SELECTED, cache.budget, true)?;
        lru.assert_integrity(cache.budget, true);
        assert_eq!(lru.index.capacity(), KEY_CAPACITY);
        assert_eq!(lru.freq.capacity(), KEY_CAPACITY);
        assert_eq!(lru.slots.capacity(), MAX_SELECTED);
        assert!(lru.slots.capacity() as u64 <= bounded_slots);
        assert_eq!(
            size_of::<Slot>(),
            size_of::<Option<Entry>>() + 2 * size_of::<usize>()
        );
        assert!(bounded_slots * direct_slot_bytes * 4 <= slots * EXPERT_HOST_SLOT_BYTES);
        let direct_model_bytes =
            size_of::<super::super::DeepSeek41Stage>() + 40 * size_of::<super::super::Layer>();
        // Conservative object count from weights::validate_source and
        // Attention::load, including dense companions.
        let resident_metadata_bytes = (40 * 64 + 3) * 4096;
        assert!(
            (scratch_bytes
                + index_bytes
                + lru_header_bytes
                + direct_model_bytes
                + resident_metadata_bytes) as u64
                + MODEL_HOST_VECTOR_BYTES
                < MODEL_HOST_FIXED_BYTES
        );
        let expected =
            MODEL_HOST_VECTOR_BYTES + MODEL_HOST_FIXED_BYTES + slots * EXPERT_HOST_SLOT_BYTES;
        assert_eq!(DEEPSEEK41_MODEL_HOST_BYTES, expected);
        assert!(expected >= MODEL_HOST_VECTOR_BYTES + slots * direct_slot_bytes * 4);
        // A larger reservation must fund every additional possible triplet,
        // even if it exceeds the original production cache/model size.
        assert_eq!(
            model_host_bytes(cache.budget + geometry.charge * 1024),
            expected + 1024 * EXPERT_HOST_SLOT_BYTES,
        );
        assert_eq!(
            model_host_bytes(cache.budget * 2),
            MODEL_HOST_VECTOR_BYTES
                + MODEL_HOST_FIXED_BYTES
                + (cache.budget * 2 / geometry.charge + MAX_SELECTED as u64)
                    * EXPERT_HOST_SLOT_BYTES,
        );
        eprintln!(
            "host allowance={expected} vectors={MODEL_HOST_VECTOR_BYTES} \
             triplet_charge={} max_resident={max_resident} slots={slots} \
             direct_slot_bytes={direct_slot_bytes} scratch_bytes={scratch_bytes} \
             index_bytes={index_bytes} lru_header_bytes={lru_header_bytes} \
             bounded_slots={bounded_slots} direct_model_bytes={direct_model_bytes} \
             resident_metadata_bytes={resident_metadata_bytes}",
            geometry.charge,
        );
        Ok(())
    }

    #[test]
    fn deepseek41_cache_hits_lru_duplicates_and_layer_keys() -> Result<()> {
        let file = banks(2, 4, WIDTH, WIDTH);
        let mut cache = cache(&file, 2)?;
        let first = cache.prepare(0, &[0, 0, 1, 0])?;
        assert_eq!(
            first.iter().map(|(key, _)| key.expert).collect::<Vec<_>>(),
            [0, 1]
        );
        let weak0 = Arc::downgrade(first.get(0).unwrap());
        let weak1 = Arc::downgrade(first.get(1).unwrap());
        drop(first);
        let hit = cache.prepare(0, &[0, 0])?;
        assert!(std::ptr::eq(
            weak0.as_ptr(),
            Arc::as_ptr(hit.get(0).unwrap())
        ));
        drop(hit);
        drop(cache.prepare(0, &[2])?); // Evicts expert 1, not the most recent hit.
        assert!(weak1.upgrade().is_none());
        assert!(weak0.upgrade().is_some());
        let other_layer = cache.prepare(1, &[0])?;
        assert_eq!(
            other_layer.iter().next().unwrap().0,
            ExpertKey {
                layer: 1,
                expert: 0
            }
        );
        assert!(!std::ptr::eq(
            weak0.as_ptr(),
            Arc::as_ptr(other_layer.get(0).unwrap())
        ));
        assert!(weak0.upgrade().is_none());
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.stats().misses, 4);
        assert_eq!(cache.stats().evictions, 2);
        assert_eq!(cache.stats().charged_bytes, 2 * TRIPLET_CHARGE);
        assert_ledger(&cache);
        eprintln!("CACHE_CPU_LRU {:?}", cache.stats());
        Ok(())
    }

    #[test]
    fn deepseek41_cache_pins_requested_union_before_all_misses() -> Result<()> {
        let file = banks(1, 4, WIDTH, WIDTH);
        let mut cache = cache(&file, 2)?;
        let old = cache.prepare(0, &[0, 1])?;
        let weak0 = Arc::downgrade(old.get(0).unwrap());
        let weak1 = Arc::downgrade(old.get(1).unwrap());
        drop(old);
        // 0 is oldest, but requested after the miss. It must never be evicted.
        let selected = cache.prepare(0, &[2, 0, 2])?;
        assert!(std::ptr::eq(
            weak0.as_ptr(),
            Arc::as_ptr(selected.get(0).unwrap())
        ));
        assert!(weak1.upgrade().is_none());
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.stats().misses, 3);
        assert_eq!(cache.stats().evictions, 1);
        assert_ledger(&cache);
        Ok(())
    }

    #[test]
    fn deepseek41_cache_insufficient_union_and_invalid_ids_before_io() -> Result<()> {
        let file = banks(1, 4, WIDTH, WIDTH);
        let mut cache = cache(&file, 2)?;
        drop(cache.prepare(0, &[0])?);
        let before = cache.stats();
        for ids in [&[0, 1, 2][..], &[0, 4], &[usize::MAX]] {
            assert!(
                cache
                    .prepare_with(0, ids, |_, _, _, _| panic!("unexpected disk I/O"))
                    .is_err()
            );
            assert_eq!(cache.stats(), before);
        }
        assert!(
            cache
                .prepare_with(99, &[0], |_, _, _, _| panic!("unexpected disk I/O"))
                .is_err()
        );
        assert_eq!(cache.stats(), before);
        let mut too_small =
            ExpertCache::with_limit(source(&file)?, Device::Cpu, TRIPLET_CHARGE - 1, false);
        assert!(
            too_small
                .prepare_with(0, &[0], |_, _, _, _| panic!("unexpected disk I/O"))
                .is_err()
        );
        assert_eq!(too_small.stats().charged_bytes, 0);
        assert_ledger(&cache);
        Ok(())
    }

    #[test]
    fn deepseek41_cache_arc_leases_refuse_then_recover() -> Result<()> {
        let file = banks(1, 4, WIDTH, WIDTH);
        let mut cache = cache(&file, 2)?;
        let selected0 = cache.prepare(0, &[0])?;
        let lease0 = Arc::clone(selected0.get(0).unwrap());
        let selected1 = cache.prepare(0, &[1])?;
        drop(selected0); // The separately cloned lease must still be counted.
        let before = cache.stats();
        assert!(
            cache
                .prepare_with(0, &[2], |_, _, _, _| {
                    panic!("leased entries must not be evicted")
                })
                .is_err()
        );
        assert_eq!(cache.stats(), before);
        drop(lease0);
        let selected2 = cache.prepare(0, &[2])?;
        assert!(cache.entries.iter().any(|entry| entry.key.expert == 1));
        assert!(cache.entries.iter().any(|entry| entry.key.expert == 2));
        assert!(!cache.entries.iter().any(|entry| entry.key.expert == 0));
        assert_eq!(cache.stats().evictions, 1);
        drop((selected1, selected2));
        assert_ledger(&cache);
        Ok(())
    }

    #[test]
    fn deepseek41_cache_read_failures_drop_partial_and_complete_staged_triplets() -> Result<()> {
        let file = banks(1, 4, WIDTH, WIDTH);
        for fail_at in 0..6 {
            let mut cache = cache(&file, 2)?;
            drop(cache.prepare(0, &[0])?);
            let mut calls = 0;
            let result = cache.prepare_with(0, &[1, 2], |source, name, expert, device| {
                let index = calls;
                calls += 1;
                if index == fail_at {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "injected expert read failure",
                    )
                    .into());
                }
                source.read_expert_slice(name, expert, device)
            });
            assert!(result.is_err());
            assert_eq!(calls, fail_at + 1);
            // Old 0 was evicted; even a fully staged expert 1 never publishes.
            assert_eq!(cache.stats().entries, 0);
            assert_eq!(cache.stats().charged_bytes, 0);
            assert_ledger(&cache);
            let recovered = cache.prepare(0, &[1, 2])?;
            assert_eq!(
                recovered
                    .iter()
                    .map(|(key, _)| key.expert)
                    .collect::<Vec<_>>(),
                [1, 2]
            );
            assert_eq!(cache.stats().charged_bytes, 2 * TRIPLET_CHARGE);
            assert_ledger(&cache);
        }
        // An error need not discard a valid, requested resident entry.
        let mut cache = cache(&file, 2)?;
        let old = cache.prepare(0, &[0])?;
        let weak = Arc::downgrade(old.get(0).unwrap());
        drop(old);
        let mut calls = 0;
        assert!(
            cache
                .prepare_with(0, &[0, 1], |source, name, expert, device| {
                    calls += 1;
                    if calls == 3 {
                        anyhow::bail!("injected down upload/read failure");
                    }
                    source.read_expert_slice(name, expert, device)
                })
                .is_err()
        );
        assert_eq!(cache.stats().entries, 1);
        assert_eq!(cache.stats().charged_bytes, TRIPLET_CHARGE);
        let recovered = cache.prepare(0, &[0])?;
        assert!(std::ptr::eq(
            weak.as_ptr(),
            Arc::as_ptr(recovered.get(0).unwrap())
        ));
        assert_ledger(&cache);
        Ok(())
    }

    #[test]
    fn deepseek41_cache_validates_three_banks_and_non_square_geometry() -> Result<()> {
        let names = [
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
        ];
        // Every fixture is a valid bounded GGUF header/payload; these are cache
        // contract errors, not malformed headers rejected by raw preflight.
        for (up, down, dtype) in [
            (vec![3, 256, 256], vec![4, 256, 256], 19),
            (vec![4, 512, 256], vec![4, 256, 256], 19),
            (vec![4, 256, 256], vec![4, 256, 512], 19),
            (vec![4, 256, 256], vec![4, 256, 256], 0),
            (vec![4, 65536], vec![4, 256, 256], 19),
        ] {
            let gate = [4, 256, 256];
            let specs = [
                (names[0], gate.as_slice(), 19, 0),
                (names[1], up.as_slice(), dtype, 262144),
                (names[2], down.as_slice(), 19, 1310720),
            ];
            let file = fixtures::sparse(&HashMap::new(), &specs).0;
            let mut cache = cache(&file, 2)?;
            assert!(
                cache
                    .prepare_with(0, &[0], |_, _, _, _| {
                        panic!("geometry validation must precede I/O")
                    })
                    .is_err()
            );
            assert_eq!(cache.stats().charged_bytes, 0);
        }
        let gate = [4, 256, 256];
        let incomplete = [
            (names[0], gate.as_slice(), 19, 0),
            (names[1], gate.as_slice(), 19, 51200),
        ];
        let file = fixtures::sparse(&HashMap::new(), &incomplete).0;
        let mut incomplete_cache = cache(&file, 2)?;
        assert!(
            incomplete_cache
                .prepare_with(0, &[0], |_, _, _, _| {
                    panic!("missing down bank must precede I/O")
                })
                .is_err()
        );
        // A valid non-square triplet preserves gate/up versus down orientation.
        let file = banks(1, 4, 512, 256);
        let mut cache = cache(&file, 2)?;
        let selected = cache.prepare(0, &[0])?;
        let weights = selected.get(0).unwrap();
        assert_eq!(
            (weights.gate().out_dim(), weights.gate().in_dim()),
            (512, 256)
        );
        assert_eq!((weights.up().out_dim(), weights.up().in_dim()), (512, 256));
        assert_eq!(
            (weights.down().out_dim(), weights.down().in_dim()),
            (256, 512)
        );
        assert_eq!(cache.stats().charged_bytes, 2 * TRIPLET_CHARGE);
        assert_ledger(&cache);
        Ok(())
    }

    #[test]
    fn deepseek41_cache_accepts_384_distinct_and_many_duplicates() -> Result<()> {
        let file = banks(1, MAX_SELECTED, WIDTH, WIDTH);
        let ids = (0..MAX_SELECTED).collect::<Vec<_>>();
        let mut cache = cache(&file, MAX_SELECTED as u64 - 1)?;
        assert!(
            cache
                .prepare_with(0, &ids, |_, _, _, _| panic!(
                    "union budget must precede I/O"
                ))
                .is_err()
        );
        cache.budget += TRIPLET_CHARGE;
        let all = cache.prepare(0, &ids)?;
        assert_eq!(
            all.iter().map(|(key, _)| key.expert).collect::<Vec<_>>(),
            ids
        );
        assert_eq!(
            cache.stats().charged_bytes,
            MAX_SELECTED as u64 * TRIPLET_CHARGE
        );
        drop(all);
        let repeats = cache.prepare(0, &[7; 2048])?;
        assert_eq!(
            repeats
                .iter()
                .map(|(key, _)| key.expert)
                .collect::<Vec<_>>(),
            [7]
        );
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.stats().misses, 384);
        assert_ledger(&cache);
        Ok(())
    }

    #[test]
    fn deepseek41_cache_production_geometry_and_per_buffer_rounding() -> Result<()> {
        let file = banks(1, 384, 2304, 5120); // Sparse ~2.65 GB, never loaded.
        let source = source(&file)?;
        let cache = ExpertCache::with_limit(
            Arc::clone(&source),
            Device::Cpu,
            DEEPSEEK41_EXPERT_CACHE_BYTES,
            true,
        );
        let geometry = cache.geometry(0)?;
        assert_eq!(geometry.lengths, [2_304_000; 3]);
        assert_eq!(geometry.lengths.iter().sum::<usize>(), 6_912_000);
        assert_eq!(geometry.lengths.iter().sum::<usize>() * 6, 41_472_000);
        assert_eq!(geometry.charge, 6_930_432);
        assert_eq!(geometry.charge * 6, 41_582_592);
        assert_eq!(cache.budget, 72 * 1024 * 1024 * 1024);
        assert_eq!(rounded_charge(1)?, ALLOCATION_GRANULE);
        assert_eq!(rounded_charge(16384)?, ALLOCATION_GRANULE);
        assert_eq!(rounded_charge(16385)?, 2 * ALLOCATION_GRANULE);
        assert!(ExpertCache::new(source, Device::Cpu).is_err());
        Ok(())
    }

    #[cfg(target_os = "macos")]
    fn scale(layer: usize, expert: usize, part: usize, row: usize) -> f32 {
        (1 + layer * 4 + expert * 2 + part + row % 4) as f32 / 256.0
    }

    #[cfg(target_os = "macos")]
    fn fill_nonzero(file: &NamedTempFile, source: &RawGgufSource) -> Result<()> {
        use std::os::unix::fs::FileExt;
        for layer in 0..2 {
            for (part, label) in ["gate", "up", "down"].iter().enumerate() {
                let name = format!("blk.{layer}.ffn_{label}_exps.weight");
                let info = &source.content().tensor_infos[&name];
                for expert in 0..4 {
                    let mut bytes = vec![0u8; MATRIX_BYTES];
                    for row in 0..WIDTH {
                        // GGML grid 0 is [-1; 8], high index 0 and delta +1/8.
                        // One block per row, so every scalar is -7/8 * d.
                        bytes[row * 50..row * 50 + 2].copy_from_slice(
                            &half::f16::from_f32(scale(layer, expert, part, row)).to_le_bytes(),
                        );
                    }
                    file.as_file().write_all_at(
                        &bytes,
                        source.content().tensor_data_offset
                            + info.offset
                            + (expert * MATRIX_BYTES) as u64,
                    )?;
                }
            }
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    fn reference(layer: usize, expert: usize, input: &[f32]) -> Vec<f32> {
        let project = |part, input: &[f32]| {
            (0..WIDTH)
                .map(|row| {
                    let weight = -0.875 * scale(layer, expert, part, row);
                    input
                        .iter()
                        .map(|&x| f64::from(x) * f64::from(weight))
                        .sum::<f64>() as f32
                })
                .collect::<Vec<_>>()
        };
        let gate = project(0, input);
        let up = project(1, input);
        let active = gate
            .iter()
            .zip(up)
            .map(|(&g, u)| (g / (1.0 + (-g).exp())) * u)
            .collect::<Vec<_>>();
        project(2, &active)
    }

    #[cfg(target_os = "macos")]
    fn expert_output(
        weights: &ExpertTriplet,
        input: &candle_core::Tensor,
    ) -> Result<candle_core::Tensor> {
        let gate = weights.gate().forward(input)?;
        let up = weights.up().forward_decode_rows(input)?;
        weights.down().forward(&(gate.silu()? * up)?)
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn deepseek41_cache_real_metal_queued_matmuls_eviction_and_physical_plateau() -> Result<()> {
        if crate::test_in_subprocess(concat!(
            module_path!(),
            "::deepseek41_cache_real_metal_queued_matmuls_eviction_and_physical_plateau"
        )) {
            return Ok(());
        }
        use candle_core::Tensor;
        let device =
            crate::test_metal_device().context("expert cache qualification requires Metal")?;
        let file = banks(2, 4, WIDTH, WIDTH);
        fill_nonzero(&file, source(&file)?.as_ref())?;
        // Capture a fresh immutable source only after writing all fixture data.
        let source = source(&file)?;
        let production = ExpertCache::new(Arc::clone(&source), device.clone())?;
        assert_eq!(production.budget, deepseek41_expert_cache_budget(&device));
        drop(production);
        let mut cache = ExpertCache::with_limit(source, device.clone(), 2 * TRIPLET_CHARGE, false);
        let host = (0..WIDTH)
            .map(|i| (i % 11) as f32 / 16.0 - 0.1875)
            .collect::<Vec<_>>();
        let input = Tensor::from_vec(host.clone(), (1, WIDTH), &device)?;
        let mut allocations = Vec::new();
        let mut comparisons = 0;
        for cycle in 0..24 {
            let layer = cycle % 2;
            let a = cycle % 4;
            let b = (a + 1) % 4;
            let selected = cache.prepare(layer, &[a, b, a])?;
            // F32 route sum, explicitly ordered. No indexed IQ1_S dispatcher.
            let first = expert_output(selected.get(a).unwrap(), &input)?.affine(0.25, 0.0)?;
            let second = expert_output(selected.get(b).unwrap(), &input)?.affine(0.75, 0.0)?;
            let queued = (&first + &second)?;
            drop((first, second));
            // Cache hits must preserve the queued work's pinned packed buffers,
            // even though zero-retirement preparation no longer waits/prunes.
            let hit = cache.prepare(layer, &[a, b])?;
            assert!(Arc::ptr_eq(selected.get(a).unwrap(), hit.get(a).unwrap()));
            let before = cache.stats();
            assert!(cache.prepare(layer, &[(a + 2) % 4]).is_err());
            assert_eq!(cache.stats(), before);
            if cycle % 2 == 0 {
                device.synchronize()?; // Preserve explicit-fence coverage.
            } else {
                // Like the next router readback: no explicit fence, and keep
                // both old leases alive until to_vec1 actually completes.
                let router = input.affine(2.0, 1.0)?.flatten_all()?.to_vec1::<f32>()?;
                assert_eq!(
                    router,
                    host.iter().map(|x| x * 2.0 + 1.0).collect::<Vec<_>>()
                );
            }
            drop((hit, selected));
            // Force both old triplets out BEFORE user readback of queued.
            let replacement = cache.prepare(layer, &[(a + 2) % 4, (a + 3) % 4])?;
            let actual = queued.flatten_all()?.to_vec1::<f32>()?;
            let ra = reference(layer, a, &host);
            let rb = reference(layer, b, &host);
            for ((actual, ra), rb) in actual.iter().zip(ra).zip(rb) {
                let expected = ra * 0.25 + rb * 0.75;
                assert!(
                    (actual - expected).abs() <= 2e-5 * expected.abs().max(1.0),
                    "cycle={cycle} actual={actual} expected={expected}"
                );
                comparisons += 1;
            }
            drop((replacement, queued));
            device.synchronize()?;
            assert_ledger(&cache);
            assert_eq!(cache.stats().charged_bytes, 2 * TRIPLET_CHARGE);
            allocations.push(device.as_metal_device()?.device().current_allocated_size());
        }
        let steady = &allocations[8..];
        assert_eq!(
            steady.iter().min(),
            steady.iter().max(),
            "physical Metal allocations must plateau, not just entry counts: {allocations:?}"
        );
        assert_eq!(
            cache.stats(),
            CacheStats {
                charged_bytes: 2 * TRIPLET_CHARGE,
                entries: 2,
                in_flight_bytes: 0,
                retired_bytes: 0,
                hits: 48,
                misses: 96,
                evictions: 94,
            }
        );
        eprintln!(
            "CACHE_REAL_METAL used=true cycles=24 comparisons={comparisons} allocated={allocations:?} ledger={:?}",
            cache.stats()
        );
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn deepseek41_cache_real_metal_partial_upload_cleanup() -> Result<()> {
        if crate::test_in_subprocess(concat!(
            module_path!(),
            "::deepseek41_cache_real_metal_partial_upload_cleanup"
        )) {
            return Ok(());
        }
        let device =
            crate::test_metal_device().context("expert cache qualification requires Metal")?;
        let file = banks(1, 4, WIDTH, WIDTH);
        let mut cache =
            ExpertCache::with_limit(source(&file)?, device.clone(), 2 * TRIPLET_CHARGE, false);
        device.synchronize()?;
        let before = device.as_metal_device()?.device().current_allocated_size();
        for fail_at in 0..6 {
            let mut calls = 0;
            assert!(
                cache
                    .prepare_with(0, &[0, 1], |source, name, expert, device| {
                        let index = calls;
                        calls += 1;
                        if index == fail_at {
                            anyhow::bail!("injected read failure after {fail_at} uploads");
                        }
                        source.read_expert_slice(name, expert, device)
                    })
                    .is_err()
            );
            assert_eq!(cache.stats().entries, 0);
            assert_eq!(cache.stats().charged_bytes, 0);
            assert_ledger(&cache);
            let after = device.as_metal_device()?.device().current_allocated_size();
            assert_eq!(
                after, before,
                "failed triplet leaked pooled Metal buffers at read {fail_at}"
            );
        }
        eprintln!(
            "CACHE_REAL_METAL_FAILURES used=true failure_points=6 retained_bytes=0 ledger={:?}",
            cache.stats()
        );
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn deepseek41_cache_real_metal_production_buffers_fit_charged_reservation() -> Result<()> {
        if crate::test_in_subprocess(concat!(
            module_path!(),
            "::deepseek41_cache_real_metal_production_buffers_fit_charged_reservation"
        )) {
            return Ok(());
        }
        let device =
            crate::test_metal_device().context("expert cache qualification requires Metal")?;
        let file = banks(1, 384, 2304, 5120);
        let mut cache = ExpertCache::with_limit(source(&file)?, device.clone(), 6_930_432, true);
        device.synchronize()?;
        let before = device.as_metal_device()?.device().current_allocated_size();
        let selected = cache.prepare(0, &[0])?;
        device.synchronize()?;
        let allocated = device.as_metal_device()?.device().current_allocated_size() - before;
        assert_eq!(cache.stats().charged_bytes, 6_930_432);
        assert!(
            allocated as u64 <= cache.stats().charged_bytes,
            "production buffers exceed charged reservation: allocated={allocated} ledger={:?}",
            cache.stats()
        );
        drop((selected, cache));
        device.synchronize()?;
        assert_eq!(
            device.as_metal_device()?.device().current_allocated_size(),
            before
        );
        Ok(())
    }

    #[test]
    fn deepseek41_cache_parallel_prepare_order_and_identity_rollback() -> Result<()> {
        // 16 experts * 3 * 12,800 B = 614,400 B > MIN_PARALLEL_IO_BYTES so the
        // multi-worker parallel path runs and must preserve deterministic order
        // and atomic rollback on source mutation.
        let file = banks(1, 32, WIDTH, WIDTH);
        let mut cache = cache(&file, 16)?;
        let req: Vec<usize> = (0..16).rev().collect();
        let selected = cache.prepare(0, &req)?;
        assert_eq!(
            selected.iter().map(|(k, _)| k.expert).collect::<Vec<_>>(),
            req
        );
        assert_eq!(cache.stats().entries, 16);
        assert_eq!(cache.stats().misses, 16);
        assert_ledger(&cache);
        drop(selected);

        // Mutate the file and request 16 fresh misses (>= MIN_PARALLEL_IO_BYTES):
        // all workers must abort cleanly without publishing partial entries.
        file.as_file()
            .set_len(file.as_file().metadata()?.len() - 1)?;
        let fresh: Vec<usize> = (16..32).collect();
        let err = cache
            .prepare(0, &fresh)
            .err()
            .context("mutated parallel prepare succeeded")?;
        assert!(err.to_string().contains("identity"), "{err:#}");
        assert_eq!(cache.stats().entries, 0);
        assert_eq!(cache.stats().charged_bytes, 0);
        assert_ledger(&cache);
        Ok(())
    }

    #[test]
    fn deepseek41_cache_balanced_hot_quota_eviction_and_prefetch() -> Result<()> {
        // Production Maya-XS (40 layers * 384 experts = 15,360 > 11,155 max
        // triplets) reserves 1 full active leased layer plus decode cushion
        // and keeps 275 hottest experts resident per layer.
        assert_eq!(
            ExpertCache::per_layer_quota_for_budget(
                DEEPSEEK41_EXPERT_CACHE_BYTES,
                PRODUCTION_TRIPLET_CHARGE,
                384
            ),
            275
        );
        // Models whose full 40-layer bank fits in the budget need no quota.
        assert_eq!(
            ExpertCache::per_layer_quota_for_budget(
                DEEPSEEK41_EXPERT_CACHE_BYTES,
                PRODUCTION_TRIPLET_CHARGE,
                192
            ),
            0
        );

        // Synthetic 3-layer cache with 4 experts/layer, quota = 2:
        // layer 0 holds 4 experts (hot: 0, 1; cold: 2, 3), layer 1 holds 2.
        // Evicting for layer 2 must trim layer 0's coldest experts first,
        // preserving hot experts 0 and 1 across all layers.
        let file = banks(3, 4, WIDTH, WIDTH);
        let mut cache = cache(&file, 8)?;
        drop(cache.prepare_weighted(0, &[(0, 100), (1, 80), (2, 5), (3, 1)], None)?);
        drop(cache.prepare_weighted(1, &[(0, 90), (1, 70)], None)?);
        let requested_none = [false; MAX_SELECTED];
        let victim = cache
            .find_eviction_victim(2, &requested_none, 2)
            .expect("over-quota coldest victim");
        assert_eq!(
            cache.entries.slots[victim].entry.as_ref().unwrap().key,
            ExpertKey {
                layer: 0,
                expert: 3
            }
        );

        // Prefetch plan + execute + consume into prepare_weighted + rollback on mutation.
        let plan = cache
            .plan_layer_prefetch(2, 4)?
            .expect("layer 2 missing experts");
        assert_eq!(plan.experts, vec![0, 1, 2, 3]);
        let cancel = AtomicBool::new(false);
        let mut prefetched = plan.execute(&cancel)?;
        let selected = cache.prepare_weighted(
            2,
            &[(3, 10), (0, 20), (1, 15), (2, 5)],
            Some(&mut prefetched),
        )?;
        assert_eq!(
            selected.iter().map(|(k, _)| k.expert).collect::<Vec<_>>(),
            vec![3, 0, 1, 2]
        );
        drop(selected);
        assert_ledger(&cache);
        cache.entries.assert_integrity(cache.budget, false);

        // Mutating the file after prefetch must still fail before publishing.
        let plan1 = cache
            .plan_layer_prefetch(1, 4)?
            .expect("layer 1 missing experts 2 and 3");
        assert_eq!(plan1.experts, vec![2, 3]);
        let mut prefetched1 = plan1.execute(&cancel)?;
        file.as_file()
            .set_len(file.as_file().metadata()?.len() - 1)?;
        let err = cache
            .prepare_weighted(1, &[(2, 1), (3, 1)], Some(&mut prefetched1))
            .err()
            .context("mutated prefetched prepare succeeded")?;
        assert!(err.to_string().contains("identity"), "{err:#}");
        assert_ledger(&cache);
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn deepseek41_cache_real_metal_recycles_buffers_and_prefetches_zero_copy() -> Result<()> {
        if crate::test_in_subprocess(concat!(
            module_path!(),
            "::deepseek41_cache_real_metal_recycles_buffers_and_prefetches_zero_copy"
        )) {
            return Ok(());
        }
        use objc2_metal::MTLBuffer as _;
        use std::io::{Seek, SeekFrom, Write};

        let device =
            crate::test_metal_device().context("expert cache qualification requires Metal")?;
        let mut file = banks(2, 4, WIDTH, WIDTH);
        // Populate distinct deterministic bytes for every expert/matrix so
        // zero-copy preadv recycling is verified bit-for-bit.
        let src0 = source(&file)?;
        for layer in 0..2 {
            for part in ["gate", "up", "down"] {
                let name = format!("blk.{layer}.ffn_{part}_exps.weight");
                let info = &src0.content().tensor_infos[&name];
                let base = src0.content().tensor_data_offset + info.offset;
                for expert in 0..4 {
                    let mut pattern = vec![0u8; MATRIX_BYTES];
                    for (i, b) in pattern.iter_mut().enumerate() {
                        *b = ((layer * 53 + expert * 17 + i * 7 + part.len() * 11) & 0xff) as u8;
                    }
                    file.as_file_mut()
                        .seek(SeekFrom::Start(base + (expert * MATRIX_BYTES) as u64))?;
                    file.as_file_mut().write_all(&pattern)?;
                }
            }
        }
        file.as_file_mut().sync_all()?;
        drop(src0);

        let src = source(&file)?;
        let mut cache =
            ExpertCache::with_limit(Arc::clone(&src), device.clone(), 2 * TRIPLET_CHARGE, false);
        device.synchronize()?;
        let before = device.as_metal_device()?.device().current_allocated_size();

        // Fill cache with layer 0 experts [0, 1] and snapshot their GPU addresses
        // (and verify both experts share one consolidated slab MTLBuffer).
        let sel0 = cache.prepare(0, &[0, 1])?;
        let gpu_addrs = |sel: &SelectedExperts| -> (Vec<u64>, Vec<u64>) {
            let mut bases = Vec::new();
            let mut addrs = Vec::new();
            for (_, w) in sel.iter() {
                for mm in [w.gate(), w.up(), w.down()] {
                    let (storage, layout) = mm.raw_bytes().storage_and_layout();
                    let candle_core::Storage::Metal(ms) = &*storage else {
                        panic!("expected Metal storage");
                    };
                    let base = ms.buffer().as_ref().gpuAddress();
                    bases.push(base);
                    addrs.push(base + layout.start_offset() as u64);
                }
            }
            bases.sort_unstable();
            bases.dedup();
            addrs.sort_unstable();
            (bases, addrs)
        };
        let (slabs_before, addrs_before) = gpu_addrs(&sel0);
        assert_eq!(
            slabs_before.len(),
            1,
            "fresh experts should share one consolidated Metal slab"
        );
        drop(sel0);
        device.synchronize()?;
        let steady_alloc = device.as_metal_device()?.device().current_allocated_size();
        assert!(steady_alloc >= before);

        // Evict [0, 1] by preparing [2, 3]: recycled slab slots must be reused
        // in place with identical GPU addresses and bit-exact payload bytes.
        let sel1 = cache.prepare(0, &[2, 3])?;
        let (slabs_after, addrs_after) = gpu_addrs(&sel1);
        assert_eq!(slabs_after, slabs_before);
        assert_eq!(
            addrs_after, addrs_before,
            "evicted Metal slab slots were not recycled in place"
        );
        for &expert in &[2usize, 3] {
            let w = sel1.get(expert).unwrap();
            for (part, mm) in [("gate", w.gate()), ("up", w.up()), ("down", w.down())] {
                let got = mm.raw_bytes().to_vec1::<u8>()?;
                let want = src
                    .read_expert_slice(
                        &format!("blk.0.ffn_{part}_exps.weight"),
                        expert,
                        &Device::Cpu,
                    )?
                    .bytes()
                    .to_vec1::<u8>()?;
                assert_eq!(
                    got, want,
                    "recycled preadv mismatch for expert {expert} {part}"
                );
            }
        }
        drop(sel1);
        device.synchronize()?;
        assert_eq!(
            device.as_metal_device()?.device().current_allocated_size(),
            steady_alloc
        );

        // Verify zero-copy async Metal prefetch path with fresh budget slot.
        let mut pf_cache =
            ExpertCache::with_limit(Arc::clone(&src), device.clone(), 4 * TRIPLET_CHARGE, false);
        let cancel = AtomicBool::new(false);
        let plan = pf_cache
            .begin_metal_prefetch(1, 2)?
            .expect("prefetch plan for layer 1");
        assert_eq!(pf_cache.stats().in_flight_bytes, 2 * TRIPLET_CHARGE);
        let outcome = plan.execute(&cancel);
        let sel_pf =
            pf_cache.prepare_weighted_with_metal_prefetch(1, &[(0, 10), (1, 20)], Some(outcome))?;
        assert_eq!(pf_cache.stats().in_flight_bytes, 0);
        // Each prefetched absent expert must be counted once as a miss, never
        // double-counted as a hit (M02 regression).
        assert_eq!(pf_cache.stats().hits, 0);
        assert_eq!(pf_cache.stats().misses, 2);
        assert_ledger(&pf_cache);
        let hit_pf = pf_cache.prepare_weighted_with_metal_prefetch(1, &[(0, 5), (1, 5)], None)?;
        assert_eq!(pf_cache.stats().hits, 2);
        assert_eq!(pf_cache.stats().misses, 2);
        drop(hit_pf);
        for &expert in &[0usize, 1] {
            let w = sel_pf.get(expert).unwrap();
            for (part, mm) in [("gate", w.gate()), ("up", w.up()), ("down", w.down())] {
                let got = mm.raw_bytes().to_vec1::<u8>()?;
                let want = src
                    .read_expert_slice(
                        &format!("blk.1.ffn_{part}_exps.weight"),
                        expert,
                        &Device::Cpu,
                    )?
                    .bytes()
                    .to_vec1::<u8>()?;
                assert_eq!(
                    got, want,
                    "prefetched mismatch for layer 1 expert {expert} {part}"
                );
            }
        }
        drop((sel_pf, pf_cache, cache));
        device.synchronize()?;
        assert_eq!(
            device.as_metal_device()?.device().current_allocated_size(),
            before
        );
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn deepseek41_cache_real_metal_mixed_quant_slab_eviction_and_prefetch_recovery() -> Result<()> {
        if crate::test_in_subprocess(concat!(
            module_path!(),
            "::deepseek41_cache_real_metal_mixed_quant_slab_eviction_and_prefetch_recovery"
        )) {
            return Ok(());
        }
        use candle_core::quantized::gguf_file::Value;
        use std::io::{Seek, SeekFrom, Write};

        let device =
            crate::test_metal_device().context("expert cache qualification requires Metal")?;
        // Single-file mixed-quant Coder fixture (layer 0 = IQ1_M, layer 1 = IQ2_XS)
        // with distinct per-expert lengths and rounded charges.
        let dim = 512usize;
        let experts_per_layer = 4usize;
        let layer_dtypes = [DeepSeek4DType::IQ1M, DeepSeek4DType::IQ2XS];
        let mut specs = Vec::new();
        let mut offset = 0u64;
        for (layer, &dtype) in layer_dtypes.iter().enumerate() {
            let length = dtype.byte_len(experts_per_layer * dim * dim)? as u64;
            for part in ["gate", "up", "down"] {
                specs.push((
                    format!("blk.{layer}.ffn_{part}_exps.weight"),
                    vec![experts_per_layer, dim, dim],
                    dtype.ggml_id(),
                    offset,
                ));
                offset += length;
            }
        }
        let mut md = HashMap::new();
        md.insert(
            "deepseek41.ple.layers".to_owned(),
            Value::Array(vec![Value::U32(1), Value::U32(14)]),
        );
        let spec_refs: Vec<(&str, &[usize], u32, u64)> = specs
            .iter()
            .map(|(n, s, d, o)| (n.as_str(), s.as_slice(), *d, *o))
            .collect();
        let mut file = fixtures::sparse(&md, &spec_refs).0;
        let src0 = source(&file)?;
        assert!(src0.is_coder());
        for (layer, &dtype) in layer_dtypes.iter().enumerate() {
            let slice_len = dtype.byte_len(dim * dim)?;
            for part in ["gate", "up", "down"] {
                let name = format!("blk.{layer}.ffn_{part}_exps.weight");
                let info = &src0.content().tensor_infos[&name];
                let base = src0.content().tensor_data_offset + info.offset;
                for expert in 0..experts_per_layer {
                    let pattern: Vec<u8> = (0..slice_len)
                        .map(|i| ((layer * 71 + expert * 29 + i * 5 + part.len()) & 0xff) as u8)
                        .collect();
                    file.as_file_mut()
                        .seek(SeekFrom::Start(base + (expert * slice_len) as u64))?;
                    file.as_file_mut().write_all(&pattern)?;
                }
            }
        }
        file.as_file_mut().sync_all()?;
        drop(src0);

        let src = source(&file)?;
        let iq1m_charge = 3 * rounded_charge(DeepSeek4DType::IQ1M.byte_len(dim * dim)?)?;
        let iq2xs_charge = 3 * rounded_charge(DeepSeek4DType::IQ2XS.byte_len(dim * dim)?)?;
        assert_ne!(iq1m_charge, iq2xs_charge);
        // Budget holds 4 IQ1_M experts (one 4-slot slab) OR 3 IQ2_XS experts,
        // NOT both simultaneously -> forces cross-geometry whole-slab eviction.
        let budget = 4 * iq1m_charge;
        assert!(budget >= 3 * iq2xs_charge && budget < 4 * iq1m_charge + iq2xs_charge);

        device.synchronize()?;
        let before_alloc = device.as_metal_device()?.device().current_allocated_size();
        let mut cache = ExpertCache::with_limit(Arc::clone(&src), device.clone(), budget, false);

        // Load all 4 IQ1_M experts into a single 4-slot slab, then hold a lease
        // on expert 0: requesting an IQ2_XS expert must fail BEFORE mutating the
        // cache because the pinned 4-slot IQ1_M slab cannot be freed.
        let leased = cache.prepare(0, &[0, 1, 2, 3])?;
        let lease0 = Arc::clone(leased.get(0).unwrap());
        drop(leased);
        let stats_before = cache.stats();
        assert!(cache.prepare(1, &[0]).is_err());
        assert_eq!(cache.stats(), stats_before);
        assert_ledger(&cache);

        // Release the lease: preparing IQ2_XS experts must cleanly retire the
        // entire 4-slot IQ1_M slab (no net-zero eviction loop, no stranded GPU
        // memory, and bit-exact loaded bytes).
        drop(lease0);
        let sel_iq2 = cache.prepare(1, &[0, 1, 2])?;
        assert_eq!(cache.stats().entries, 3);
        assert_eq!(cache.stats().charged_bytes, 3 * iq2xs_charge);
        assert_ledger(&cache);
        for &expert in &[0usize, 1, 2] {
            let w = sel_iq2.get(expert).unwrap();
            let got = w.gate().raw_bytes().to_vec1::<u8>()?;
            let want = src
                .read_expert_slice("blk.1.ffn_gate_exps.weight", expert, &Device::Cpu)?
                .bytes()
                .to_vec1::<u8>()?;
            assert_eq!(got, want);
        }
        drop(sel_iq2);

        // Switch back to IQ1_M (4 experts): must cleanly retire the 3-slot
        // IQ2_XS slab and never leave any vacant slab in free_slots.
        let sel_iq1 = cache.prepare(0, &[0, 1, 2, 3])?;
        assert_eq!(cache.stats().entries, 4);
        assert_eq!(cache.stats().charged_bytes, 4 * iq1m_charge);
        assert_ledger(&cache);
        drop(sel_iq1);

        // Verify validation failure with a completed prefetch leaves cache
        // stats untouched and frees unused prefetch slabs (M02 + H02).
        let mut pf_cache =
            ExpertCache::with_limit(Arc::clone(&src), device.clone(), 4 * iq2xs_charge, false);
        let cancel = AtomicBool::new(false);
        let plan = pf_cache
            .begin_metal_prefetch(1, 2)?
            .expect("prefetch layer 1");
        assert_eq!(pf_cache.stats().in_flight_bytes, 2 * iq2xs_charge);
        let outcome = plan.execute(&cancel);
        assert!(
            pf_cache
                .prepare_weighted_with_metal_prefetch(1, &[(99, 1)], Some(outcome))
                .is_err()
        );
        assert_eq!(pf_cache.stats().entries, 0);
        assert_eq!(pf_cache.stats().hits, 0);
        assert_eq!(pf_cache.stats().misses, 0);
        assert_ledger(&pf_cache);

        // Verify abort_metal_prefetch_plan and abort_panicked_metal_prefetch
        // restore in_flight_bytes to 0 cleanly (H02).
        let plan2 = pf_cache
            .begin_metal_prefetch(1, 2)?
            .expect("second prefetch plan");
        assert_eq!(pf_cache.stats().in_flight_bytes, 2 * iq2xs_charge);
        pf_cache.abort_metal_prefetch_plan(plan2)?;
        assert_ledger(&pf_cache);

        let plan3 = pf_cache
            .begin_metal_prefetch(1, 1)?
            .expect("third prefetch plan");
        let reserved = plan3.reserved_bytes();
        drop(plan3);
        pf_cache.abort_panicked_metal_prefetch(reserved)?;
        assert_ledger(&pf_cache);

        // Mutate the file after starting a prefetch and verify execute()
        // returns an error while releasing all reservations cleanly.
        let plan_err = pf_cache
            .begin_metal_prefetch(1, 2)?
            .expect("prefetch plan before mutation");
        file.as_file()
            .set_len(file.as_file().metadata()?.len() - 1)?;
        let err_outcome = plan_err.execute(&cancel);
        assert!(err_outcome.error.is_some());
        assert!(
            pf_cache
                .prepare_weighted_with_metal_prefetch(1, &[(0, 1), (1, 1)], Some(err_outcome))
                .is_err()
        );
        assert_ledger(&pf_cache);

        drop((pf_cache, cache));
        device.synchronize()?;
        assert_eq!(
            device.as_metal_device()?.device().current_allocated_size(),
            before_alloc,
            "mixed-quant eviction and prefetch cleanup must release all GPU slabs"
        );
        Ok(())
    }

    #[test]
    fn deepseek41_cache_q2k_384_expert_bank_prepare_and_evict() -> Result<()> {
        use candle_core::quantized::gguf_file::Value;
        use std::io::{Seek, SeekFrom, Write};

        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        let dim = 256usize;
        let experts_per_layer = 384usize;
        let dtype = DeepSeek4DType::Q2K;
        let length = dtype.byte_len(experts_per_layer * dim * dim)? as u64;
        let mut specs = Vec::new();
        let mut offset = 0u64;
        for part in ["gate", "up", "down"] {
            specs.push((
                format!("blk.0.ffn_{part}_exps.weight"),
                vec![experts_per_layer, dim, dim],
                dtype.ggml_id(),
                offset,
            ));
            offset += length;
        }
        let mut md = HashMap::new();
        md.insert(
            "deepseek41.ple.layers".to_owned(),
            Value::Array(vec![Value::U32(1), Value::U32(14)]),
        );
        let spec_refs: Vec<(&str, &[usize], u32, u64)> = specs
            .iter()
            .map(|(n, s, d, o)| (n.as_str(), s.as_slice(), *d, *o))
            .collect();
        let mut file = fixtures::sparse(&md, &spec_refs).0;
        let src0 = source(&file)?;
        let slice_len = dtype.byte_len(dim * dim)?;
        for part in ["gate", "up", "down"] {
            let name = format!("blk.0.ffn_{part}_exps.weight");
            let info = &src0.content().tensor_infos[&name];
            let base = src0.content().tensor_data_offset + info.offset;
            for &expert in &[0usize, 191, 192, 383] {
                let pattern: Vec<u8> = (0..slice_len)
                    .map(|i| ((expert * 31 + i * 7 + part.len()) & 0xff) as u8)
                    .collect();
                file.as_file_mut()
                    .seek(SeekFrom::Start(base + (expert * slice_len) as u64))?;
                file.as_file_mut().write_all(&pattern)?;
            }
        }
        file.as_file_mut().sync_all()?;
        drop(src0);

        let src = source(&file)?;
        let q2k_charge = 3 * rounded_charge(slice_len)?;
        let mut cache =
            ExpertCache::with_limit(Arc::clone(&src), device.clone(), 2 * q2k_charge, false);

        // Prepare high expert IDs (> 191, up to 383) to prove 384-expert Q2_K banks work.
        let sel1 = cache.prepare(0, &[0, 383])?;
        assert_eq!(cache.stats().entries, 2);
        assert_eq!(sel1.get(383).unwrap().gate().dtype(), DeepSeek4DType::Q2K);
        let got383 = sel1.get(383).unwrap().gate().raw_bytes().to_vec1::<u8>()?;
        let want383 = src
            .read_expert_slice("blk.0.ffn_gate_exps.weight", 383, &Device::Cpu)?
            .bytes()
            .to_vec1::<u8>()?;
        assert_eq!(got383, want383);
        drop(sel1);

        // Prepare two more experts -> triggers LRU eviction of [0, 383].
        let sel2 = cache.prepare(0, &[191, 192])?;
        assert_eq!(cache.stats().entries, 2);
        assert!(cache.stats().evictions >= 2);
        assert_ledger(&cache);
        drop(sel2);

        // Verify stop-on-route early stop preserves budget ledger and returns
        // unread slots cleanly without discarding cache invariants.
        let mut stop_cache =
            ExpertCache::with_limit(Arc::clone(&src), device.clone(), 4 * q2k_charge, false);
        let plan = stop_cache
            .begin_metal_prefetch(0, 2)?
            .expect("prefetch plan");
        let cancel = AtomicBool::new(false);
        let stop = AtomicBool::new(true);
        let outcome = plan.execute_until_stop(&cancel, &stop);
        assert!(outcome.error.is_none());
        assert!(outcome.ready.is_empty());
        let sel3 = stop_cache.prepare_weighted_with_metal_prefetch(0, &[(0, 1)], Some(outcome))?;
        assert_eq!(stop_cache.stats().entries, 1);
        assert_eq!(stop_cache.stats().in_flight_bytes, 0);
        assert_ledger(&stop_cache);
        drop(sel3);

        // Verify exact-miss overlap: expert 0 is already resident (hit),
        // experts 191 & 383 are exact misses streamed via `execute_exact`
        // and published via `commit_exact_metal_misses`.
        let (mut hits_sel, exact_plan) =
            stop_cache.begin_exact_metal_misses(0, &[(0, 5), (191, 3), (383, 7)])?;
        assert_eq!(hits_sel.iter().len(), 1);
        assert!(hits_sel.get(0).is_some());
        let exact_plan = exact_plan.expect("exact miss plan for 191 and 383");
        assert_eq!(stop_cache.stats().in_flight_bytes, 2 * q2k_charge);
        let exact_out = exact_plan.execute_exact(&cancel);
        assert!(exact_out.error.is_none());
        assert_eq!(exact_out.ready.len(), 2);
        let misses_sel =
            stop_cache.commit_exact_metal_misses(0, &[(0, 5), (191, 3), (383, 7)], exact_out)?;
        assert_eq!(misses_sel.iter().len(), 2);
        assert_eq!(
            misses_sel
                .get(383)
                .unwrap()
                .gate()
                .raw_bytes()
                .to_vec1::<u8>()?,
            want383
        );
        hits_sel.merge(misses_sel);
        assert_eq!(hits_sel.iter().len(), 3);
        assert_eq!(stop_cache.stats().entries, 3);
        assert_eq!(stop_cache.stats().in_flight_bytes, 0);
        assert_ledger(&stop_cache);
        drop(hits_sel);

        // All-hit fast path returns `None` plan with zero I/O or in-flight bytes.
        let (all_hits, no_plan) = stop_cache.begin_exact_metal_misses(0, &[(0, 1), (383, 2)])?;
        assert_eq!(all_hits.iter().len(), 2);
        assert!(no_plan.is_none());
        assert_eq!(stop_cache.stats().in_flight_bytes, 0);
        assert_ledger(&stop_cache);
        drop(all_hits);
        drop(stop_cache);

        drop(cache);
        device.synchronize()?;
        Ok(())
    }
}
