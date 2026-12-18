//! Native Candle/Metal text graph for DeepSeek V4.1 Flash ("Maya").
//!
//! Decode runs one token at a time. Prefill is tiled: the default request is
//! `profile::DEFAULT_PREFILL_TILE` rows (`profile::MAX_PREFILL_TILE` when the
//! native prefill matmul is active), and `profile::prefill_tile_plan` shrinks the
//! tile near the context frontier so retained scratch stays within the fixed
//! per-request reserve. Packed weights are never expanded into vocabulary- or
//! expert-bank-sized F32 tensors.
//!
//! Parts of this module are derived from audreyt/ds4
//! (commit 0dff39f91721bcf3472813c6d2bebf9353df2a1a); see the adjacent `NOTICE`
//! and `LICENSE-MIT` for attribution and license terms.
//!
//! # Tile ownership
//!
//! Metal pool loans can be larger than the requested power-of-two bucket. Every
//! tensor that outlives a row or layer inside a tile (row residuals, HC splits,
//! attention selections, router inputs and grouped expert outputs) is passed
//! through `cache::retain_bounded`, which keeps buffers whose backing fits
//! `fixed_state_tensor_bytes` and replaces oversized ones with an exact private
//! copy. The copy preserves values, layout and BF16 rounding points. Owners are
//! released only at the next successful router readback or at the final/error
//! GPU fence, so no extra synchronization is introduced.
//!
//! When prefill validation is enabled (`profile::set_prefill_validation_enabled`),
//! the deduplicated bytes of live tile owners are checked against the plan's
//! scratch bound minus the fixed raw/pending reserve and the active-scratch
//! allowance. Dynamic KV pages and packed weights are charged by their own
//! ledgers and are not counted again. Encoder-internal temporaries are not
//! measured, so this check is not a hardware high-water mark.
//!
//! # Attention phasing
//!
//! Tiled prefill batches the QA/KV/QB and output-B projections across rows
//! while keeping explicit BF16 rounding, last-dimension RMS norm, row-causal
//! raw/index cache publication and the eight-group output-A projection. Retained
//! attention owners cost 640 KiB + 512 KiB per row, separate from the 6 MiB
//! active scratch allowance.
//!
//! # Routed experts
//!
//! On Metal, routed IQ1_S experts for a tile are dispatched as packets
//! (`deepseek4_qmatmul::iq1_packets`) that group route occurrences sharing an
//! expert. The planner charges T*(640+512-128) KiB plus the packet carriers and
//! 16 KiB of metadata per row. Scalar decode and the shared/grouped/SIMD
//! opt-outs keep the per-row path. The Coder variant groups inputs that share a
//! packed expert while keeping each projection's scalar summation order.
//!
//! # Test-only paths
//!
//! `AttentionV2Guard` batches compressor/index projections and multi-query page
//! scoring; `EngramV2Guard` batches the 24-row Engram table reads and one
//! `[T, 6144]` projection per Engram layer and tile. Both are disabled in
//! release builds and exist so their numerics and owner accounting can be
//! tested against the default path. Their additional memory envelopes are
//! `profile::attention_v2_bytes` and `profile::engram_v2_bytes`.

mod attention;
mod cache;
pub mod engram;
pub mod experts;
pub mod math;
mod ops;
pub mod profile;
mod route_combine;
mod tile_attention;
mod weights;

pub use cache::DeepSeek41Cache;
pub use cache::{DYNAMIC_BYTES_PER_TOKEN, FIXED_CACHE_BYTES};

use super::deepseek4_qmatmul::DeepSeek4QMatMul;
use super::{LayerCache, ModelArchitecture, StageInput, StageOutput};
use crate::deepseek4_gguf::{DeepSeek4DType, RawTensor};
use crate::gguf_loader::{GgufMetadata, LayerRange, StageTensors};
use crate::turboquant::TurboQuantConfig;
use anyhow::{Context, Result, ensure};
use attention::{Attention, Selection};
use candle_core::{DType, Device, Tensor};
use experts::{ExpertCache, SelectedExperts};
use math::RMS_EPS;
use profile::Region;
use std::sync::{Arc, Mutex};
use weights::Weights;

type Linear = DeepSeek4QMatMul;

/// One router interval, never a growing per-layer/request owner list. Packed
/// leases remain charged in the unchanged 72 GiB ledger. Scalar x/grouped
/// gate-up owners retain <=160 KiB pooled backing; tiled owners are bounded by
/// the adaptive fixed-reserve plan. Narrow views share the retained backing.
/// Retire only at the EXISTING next successful router readback or final/error
/// fence. No cached model-bank copy and no extra lifetime synchronization.
#[derive(Default)]
struct MoeLeases {
    selected: Option<SelectedExperts>,
    input: Option<Tensor>,
    gate_up: Option<Tensor>,
    tile_inputs: Vec<Tensor>,
    tile_gate_up: Vec<Option<Tensor>>,
    shared_input: Option<Tensor>,
    shared_output: Option<Tensor>,
    attention: AttentionLeases,
    routed_post: RoutedPostLeases,
}

/// Packet carriers survive the same successful router readback or final/error
/// fence as selected packed weights, including across a short final tile.
#[derive(Default)]
struct RoutedPostLeases {
    tensors: Vec<Tensor>,
}

impl RoutedPostLeases {
    fn tensors(&self) -> impl Iterator<Item = &Tensor> {
        self.tensors.iter()
    }

    fn pin(&mut self, tensor: Tensor) -> Result<Tensor> {
        // Own the enqueued result BEFORE a possibly failing backing correction.
        self.tensors.push(tensor);
        let tensor = cache::retain_bounded(self.tensors.last().unwrap().clone())?;
        *self.tensors.last_mut().unwrap() = tensor.clone();
        Ok(tensor)
    }
}

#[cfg(test)]
thread_local! {
    static ROUTED_POST_BATCH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Test-only opt-in, nested/panic-safe and local to this thread.
#[cfg(test)]
struct RoutedPostBatchGuard(bool);
#[cfg(test)]
impl RoutedPostBatchGuard {
    fn set(enabled: bool) -> Self {
        Self(ROUTED_POST_BATCH.with(|v| v.replace(enabled)))
    }
}
#[cfg(test)]
impl Drop for RoutedPostBatchGuard {
    fn drop(&mut self) {
        ROUTED_POST_BATCH.with(|v| v.set(self.0));
    }
}

// Test-only override that disables packet dispatch. Release always uses it.
#[cfg(test)]
thread_local! {
    static IQ1_PACKET_BATCH: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}
#[cfg(test)]
struct Iq1PacketGuard(bool);
#[cfg(test)]
impl Iq1PacketGuard {
    fn set(enabled: bool) -> Self {
        Self(IQ1_PACKET_BATCH.with(|v| v.replace(enabled)))
    }
}
#[cfg(test)]
impl Drop for Iq1PacketGuard {
    fn drop(&mut self) {
        IQ1_PACKET_BATCH.with(|v| v.set(self.0));
    }
}

/// One selector for packet dispatch and its exact retained-byte charge.
/// Native stages are Metal-only; scalar/decode and shared/grouped/SIMD opt-outs
/// retain the original path. Test overrides never enter release policy.
#[cfg(any(test, target_os = "macos"))]
fn packet_policy(rows: usize, grouped_iq1: bool) -> bool {
    #[cfg(target_os = "macos")]
    {
        #[cfg(test)]
        if !IQ1_PACKET_BATCH.with(|v| v.get()) {
            return false;
        }
        !CODER_MODEL_ACTIVE.with(|v| v.get())
            && rows > 1
            && rows <= profile::MAX_PREFILL_TILE
            && grouped_iq1
            && Linear::iq1_simd_enabled()
            && batched_shared_enabled()
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (rows, grouped_iq1);
        false
    }
}

/// Whole-forward eligibility, shared by dispatch and the scope-based planner.
/// No native-prefill work (including compilation) may precede these opt-outs.
#[cfg(target_os = "macos")]
pub(super) fn native_prefill_policy(
    rows: usize,
    grouped: bool,
    simd: bool,
    phased: bool,
    shared: bool,
    packets: bool,
) -> bool {
    rows > 1 && grouped && simd && phased && shared && packets
}

#[cfg(target_os = "macos")]
fn native_prefill_eligible(rows: usize, grouped: bool) -> bool {
    native_prefill_policy(
        rows,
        grouped,
        Linear::iq1_simd_enabled(),
        phased_attention_enabled(),
        batched_shared_enabled(),
        packet_policy(rows.min(profile::MAX_PREFILL_TILE), grouped),
    )
}

#[cfg(all(test, target_os = "macos"))]
pub(super) fn native_prefill_policy_checks(device: &Device) -> Result<serde_json::Value> {
    struct Restore(bool, bool, bool, bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            ATTENTION_PHASED.with(|v| v.set(self.0));
            SHARED_TILE_REFERENCE.with(|v| v.set(self.1));
            IQ1_PACKET_BATCH.with(|v| v.set(self.2));
            profile::set_grouped_iq1_enabled(self.3);
        }
    }
    let _restore = Restore(
        ATTENTION_PHASED.with(|v| v.replace(true)),
        SHARED_TILE_REFERENCE.with(|v| v.replace(false)),
        IQ1_PACKET_BATCH.with(|v| v.replace(true)),
        profile::grouped_iq1_enabled(),
    );
    profile::set_grouped_iq1_enabled(true);
    let before = prefill_mm::counts();
    let _request = prefill_mm::TestScope::new(Some(true));
    let mut cases = Vec::new();
    for name in [
        "scalar_step",
        "grouped",
        "simd",
        "phased",
        "shared",
        "packet",
    ] {
        profile::set_grouped_iq1_enabled(name != "grouped");
        ATTENTION_PHASED.with(|v| v.set(name != "phased"));
        SHARED_TILE_REFERENCE.with(|v| v.set(name == "shared"));
        IQ1_PACKET_BATCH.with(|v| v.set(name != "packet"));
        let eligible = if name == "simd" {
            native_prefill_policy(128, true, false, true, true, true)
        } else {
            native_prefill_eligible(
                if name == "scalar_step" { 1 } else { 128 },
                profile::grouped_iq1_effective(),
            )
        };
        let _scope = prefill_mm::Scope::enter(device, eligible);
        ensure!(!prefill_mm::active(), "opt-out {name} activated native MM");
        let plan = profile::prefill_tile_plan(128, 64852, 128)?;
        let expected = {
            let _old = prefill_mm::TestScope::new(Some(false));
            let _scope = prefill_mm::Scope::enter(device, true);
            profile::prefill_tile_plan(128, 64852, 128)?
        };
        ensure!(
            serde_json::to_value(plan)? == serde_json::to_value(expected)?,
            "opt-out {name} planner charged native prefill"
        );
        cases.push(serde_json::json!({"control":name,"native":false,"old_plan":plan}));
    }
    profile::set_grouped_iq1_enabled(true);
    ATTENTION_PHASED.with(|v| v.set(true));
    SHARED_TILE_REFERENCE.with(|v| v.set(false));
    IQ1_PACKET_BATCH.with(|v| v.set(true));
    ensure!(
        native_prefill_eligible(128, true),
        "default controls no longer eligible"
    );
    ensure!(prefill_mm::counts() == before, "policy checks enqueued MM");
    Ok(serde_json::json!({"pass":true,"cases":cases,
        "true_controls_eligible":true,"no_dispatch":true}))
}

#[cfg(target_os = "macos")]
use super::deepseek4_qmatmul::iq1_packets;
#[cfg(target_os = "macos")]
use super::deepseek4_qmatmul::prefill_mm;

fn native_prefill_enabled() -> bool {
    #[cfg(target_os = "macos")]
    {
        prefill_mm::active()
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

#[cfg(target_os = "macos")]
fn packet_swiglu(backing: &Tensor, rows: usize, owners: &mut RoutedPostLeases) -> Result<Tensor> {
    ensure!(
        backing.dims() == [12 * rows, 2304]
            && backing.dtype() == DType::F32
            && backing.is_contiguous(),
        "packet canonical gate/up shape"
    );
    let interleaved = backing.reshape((6 * rows, 2, 2304))?;
    let gate = interleaved.narrow(1, 0, 1)?.squeeze(1)?;
    let up = interleaved.narrow(1, 1, 1)?.squeeze(1)?;
    let gate = owners.pin(gate.clamp(f64::NEG_INFINITY, 10.0)?)?;
    let up = owners.pin(up.clamp(-10.0, 10.0)?)?;
    let silu = owners.pin(candle_nn::ops::silu(&gate)?)?;
    owners.pin(silu.mul(&up)?)
}

/// Interleaved [gate0,up0,...,gate5,up5] views, NOT the first/last six rows.
/// Use the SAME Candle clamp/silu/mul operations as swiglu; no BF16 boundary.
/// Pin exposed intermediates before enqueueing their consumers. Candle still
/// implements silu itself; no replacement exp/reciprocal or fused math.
#[cfg(test)]
fn routed_post_swiglu(backing: &Tensor, owners: &mut RoutedPostLeases) -> Result<Tensor> {
    ensure!(
        backing.dims() == [12, 2304] && backing.dtype() == DType::F32 && backing.is_contiguous(),
        "routed post gate/up must be contiguous F32 [12,2304]"
    );
    let interleaved = backing.reshape((6, 2, 2304))?;
    let gate = interleaved.narrow(1, 0, 1)?.squeeze(1)?;
    let up = interleaved.narrow(1, 1, 1)?.squeeze(1)?;
    let gate = owners.pin(gate.clamp(f64::NEG_INFINITY, 10.0)?)?;
    let up = owners.pin(up.clamp(-10.0, 10.0)?)?;
    let silu = owners.pin(candle_nn::ops::silu(&gate)?)?;
    owners.pin(silu.mul(&up)?)
}
/// Phase owners share the outer router/final/error fence lifetime. Never reset
/// expert leases when beginning attention.
#[derive(Default)]
struct AttentionLeases {
    splits: Vec<math::HcSplit>,
    inputs: Vec<Tensor>,
    carriers: Vec<Tensor>,
    lows: Vec<Tensor>,
    /// Batched-path transients and tail owners; same router/error fence.
    batch: Vec<Tensor>,
    /// Aliases of immutable dynamic cache pages, already charged by KV ledger.
    index_pages: Vec<Tensor>,
    /// Exclusion owners: dynamic pages and fixed pending already charged once.
    batch_cache: Vec<Tensor>,
}

impl AttentionLeases {
    #[track_caller]
    fn pin(&mut self, tensor: Tensor) -> Result<usize> {
        let index = self.carriers.len();
        if attention_v2_enabled() || engram_v2_enabled() {
            self.batch.push(tensor.clone());
            cache::require_bounded_loan(&tensor)?;
            self.carriers.push(tensor);
        } else {
            self.carriers.push(cache::retain_bounded(tensor)?);
        }
        Ok(index)
    }
    fn tensors(&self) -> impl Iterator<Item = &Tensor> {
        self.splits
            .iter()
            .map(math::HcSplit::backing)
            .chain(self.inputs.iter())
            .chain(self.carriers.iter())
            .chain(self.lows.iter())
            .chain(self.batch.iter())
    }
}

#[cfg(test)]
thread_local! {
    static ATTENTION_PHASED: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

fn phased_attention_enabled() -> bool {
    #[cfg(test)]
    {
        ATTENTION_PHASED.with(|v| v.get())
    }
    #[cfg(not(test))]
    {
        true
    }
}

// Test-only selectors for the batched AttentionV2/EngramV2 prefill paths.
// There is no release control or user-facing flag; release builds keep both off.
#[cfg(test)]
thread_local! {
    static ATTENTION_V2: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static ENGRAM_V2: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
#[cfg(test)]
struct AttentionV2Guard {
    previous: bool,
    phased: bool,
}
#[cfg(test)]
impl AttentionV2Guard {
    fn set(enabled: bool) -> Self {
        Self {
            previous: ATTENTION_V2.with(|v| v.replace(enabled)),
            phased: ATTENTION_PHASED.with(|v| v.replace(true)),
        }
    }
}
#[cfg(test)]
impl Drop for AttentionV2Guard {
    fn drop(&mut self) {
        ATTENTION_V2.with(|v| v.set(self.previous));
        ATTENTION_PHASED.with(|v| v.set(self.phased));
    }
}
fn attention_v2_enabled() -> bool {
    #[cfg(test)]
    {
        ATTENTION_V2.with(|v| v.get())
    }
    #[cfg(not(test))]
    {
        false
    }
}
#[cfg(test)]
struct EngramV2Guard(bool);
#[cfg(test)]
impl EngramV2Guard {
    fn set(enabled: bool) -> Self {
        Self(ENGRAM_V2.with(|v| v.replace(enabled)))
    }
}
#[cfg(test)]
impl Drop for EngramV2Guard {
    fn drop(&mut self) {
        ENGRAM_V2.with(|v| v.set(self.0));
    }
}
fn engram_v2_enabled() -> bool {
    #[cfg(test)]
    {
        ENGRAM_V2.with(|v| v.get())
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Only strict tiled carriers need exact private producer outputs. Ordinary row
/// work keeps its existing allocator; this scope changes no ownership or fences.
fn bounded_prefill_producer<T>(
    device: &Device,
    enabled: bool,
    f: impl FnOnce() -> Result<T>,
) -> Result<T> {
    #[cfg(target_os = "macos")]
    let _bounded = super::deepseek4_qmatmul::BoundedPrefillScope::enter(device, enabled)?;
    #[cfg(not(target_os = "macos"))]
    let _ = (device, enabled);
    f()
}

/// Bounded to MAX_PREFILL_TILE rows; survives errors until the existing outer fence.
/// HC-pre and Selection masks are per token, never shared by rows.
struct TileRow {
    residual: Tensor,
    previous: Tensor,
    selection: Selection,
    ffn: Option<math::HcSplit>,
    input: Option<Tensor>,
}

impl TileRow {
    fn new(residual: Tensor, previous: Tensor) -> Result<Self> {
        Ok(Self {
            residual: cache::retain_bounded(residual)?,
            previous: cache::retain_bounded(previous)?,
            selection: Selection::default(),
            ffn: None,
            input: None,
        })
    }

    fn set_residual(&mut self, residual: Tensor) -> Result<()> {
        self.residual = cache::retain_bounded(residual)?;
        Ok(())
    }

    fn set_ffn(&mut self, split: math::HcSplit) -> Result<()> {
        self.ffn = Some(retain_tile_hc(split)?);
        Ok(())
    }

    fn set_input(&mut self, input: Tensor) -> Result<()> {
        self.input = Some(cache::retain_bounded(input)?);
        Ok(())
    }

    fn finish_ffn(&mut self, out: &Tensor) -> Result<()> {
        let split = self.ffn.as_ref().context("missing Maya tile HC split")?;
        let residual = cache::retain_bounded(math::hc_expand(out, &self.residual, split)?)?;
        let previous = cache::retain_bounded(split.pre().clone())?;
        self.residual = residual;
        self.previous = previous;
        self.ffn = None;
        self.input = None; // The router interval lease now owns this input.
        Ok(())
    }

    fn tensors(&self) -> impl Iterator<Item = &Tensor> {
        [&self.residual, &self.previous]
            .into_iter()
            .chain(self.ffn.iter().map(math::HcSplit::backing))
            .chain(self.input.iter())
            .chain(self.selection.tensors())
    }
}

fn retain_tile_hc(split: math::HcSplit) -> Result<math::HcSplit> {
    Ok(math::HcSplit::from_backing(cache::retain_bounded(
        split.backing().clone(),
    )?)?)
}

impl MoeLeases {
    fn tensors(&self) -> impl Iterator<Item = &Tensor> {
        self.input
            .iter()
            .chain(self.gate_up.iter())
            .chain(self.tile_inputs.iter())
            .chain(self.tile_gate_up.iter().filter_map(Option::as_ref))
            .chain(self.shared_input.iter())
            .chain(self.shared_output.iter())
            .chain(self.attention.tensors())
            .chain(self.routed_post.tensors())
    }

    fn retain_tile_inputs(&mut self, rows: &[TileRow]) -> Result<()> {
        // Bounded before cloning into the interval; aliases are counted once.
        for row in rows {
            self.tile_inputs.push(cache::retain_bounded(
                row.input
                    .as_ref()
                    .context("missing Maya tile input")?
                    .clone(),
            )?);
        }
        self.tile_gate_up.resize_with(rows.len(), || None);
        Ok(())
    }
}

fn tile_owner_bytes(rows: &[TileRow], leases: &MoeLeases) -> usize {
    // Packed expert weights and dynamic KV are charged by their existing ledgers.
    let cached = &leases.attention.batch_cache;
    cache::retained_bytes(
        rows.iter()
            .flat_map(TileRow::tensors)
            .chain(leases.tensors())
            .chain(cached.iter()),
    ) - cache::retained_bytes(cached.iter())
}

fn observe_tile_owners(
    rows: &[TileRow],
    leases: &MoeLeases,
    plan: profile::PrefillTilePlan,
) -> Result<()> {
    if !profile::prefill_validation_enabled() && !attention_v2_enabled() && !engram_v2_enabled() {
        return Ok(());
    }
    profile::record_tile_owners(tile_owner_bytes(rows, leases), plan)
}

fn route_union(routes: &[math::RouterSelection]) -> Vec<usize> {
    let mut seen = [false; 384];
    let mut union = Vec::with_capacity(routes.len() * 6);
    for route in routes {
        for &id in &route.indices {
            if !seen[id] {
                seen[id] = true;
                union.push(id);
            }
        }
    }
    union
}

#[cfg(target_os = "macos")]
fn route_counts(routes: &[math::RouterSelection]) -> Vec<(usize, u16)> {
    let mut counts = [0u16; 384];
    let mut order = Vec::with_capacity((routes.len() * 6).min(384));
    for route in routes {
        for &id in &route.indices {
            if counts[id] == 0 {
                order.push(id);
            }
            counts[id] = counts[id].saturating_add(1);
        }
    }
    order.into_iter().map(|id| (id, counts[id])).collect()
}

/// Largest tile for the Coder's tile-level layers (one lone-request prompt
/// chunk). Activations stay a few hundred MiB at this size.
const CODER_TILE_ROWS: usize = 512;
/// Maximum prompt tokens processed in a single layer-major macro-chunk
/// (`outer = layer 0..39, inner = sub-tiles`). Each layer's experts are
/// prepared once across the full macro-chunk instead of once per 512-token
/// tile, amortizing SSD reads across up to 8,192 tokens while keeping
/// inter-layer residual storage bounded (~640 MiB at 8,192 tokens).
const LAYER_MAJOR_MAX_TOKENS: usize = 8192;

#[cfg(target_os = "macos")]
struct PendingMetalPrefetch<'scope> {
    handle: std::thread::ScopedJoinHandle<'scope, experts::MetalPrefetchResult>,
    reserved_bytes: u64,
}

#[cfg(target_os = "macos")]
fn spawn_exact_metal_misses<'scope, 'env>(
    scope: &'scope std::thread::Scope<'scope, 'env>,
    plan: experts::MetalPrefetchPlan,
    cancel: &'env std::sync::atomic::AtomicBool,
) -> PendingMetalPrefetch<'scope> {
    let reserved_bytes = plan.reserved_bytes();
    PendingMetalPrefetch {
        handle: scope.spawn(move || plan.execute_exact(cancel)),
        reserved_bytes,
    }
}

#[cfg(target_os = "macos")]
fn join_exact_metal_misses(
    pending: PendingMetalPrefetch<'_>,
    experts: &mut ExpertCache,
) -> Result<experts::MetalPrefetchResult> {
    match pending.handle.join() {
        Ok(outcome) => Ok(outcome),
        Err(_) => {
            let err = anyhow::anyhow!("expert miss-loader thread panicked");
            match experts.abort_panicked_metal_prefetch(pending.reserved_bytes) {
                Ok(()) => Err(err),
                Err(cleanup) => {
                    Err(err.context(format!("expert miss-loader cleanup failed: {cleanup:#}")))
                }
            }
        }
    }
}

fn tile_routes(values: &[f32], bias: &[f32], rows: usize) -> Result<Vec<math::RouterSelection>> {
    ensure!(
        (1..=CODER_TILE_ROWS.max(profile::MAX_PREFILL_TILE)).contains(&rows)
            && matches!(bias.len(), 192 | 384)
            && values.len() == rows * bias.len(),
        "Maya tile router row mismatch"
    );
    Ok(values
        .chunks_exact(bias.len())
        .map(|v| math::router_top6(v, Some(bias)))
        .collect::<candle_core::Result<Vec<_>>>()?)
}

#[cfg(target_os = "macos")]
fn chunk_routes(values: &[f32], bias: &[f32], rows: usize) -> Result<Vec<math::RouterSelection>> {
    ensure!(
        (1..=LAYER_MAJOR_MAX_TOKENS).contains(&rows)
            && matches!(bias.len(), 192 | 384)
            && values.len() == rows * bias.len(),
        "Maya chunk router row mismatch"
    );
    Ok(values
        .chunks_exact(bias.len())
        .map(|v| math::router_top6(v, Some(bias)))
        .collect::<candle_core::Result<Vec<_>>>()?)
}

thread_local! {
    static CODER_MODEL_ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static CODER_BATCH_ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
struct CoderBatchScope(bool, bool, std::marker::PhantomData<std::rc::Rc<()>>);
impl CoderBatchScope {
    fn enter(coder: bool) -> Self {
        let previous_model = CODER_MODEL_ACTIVE.with(|v| v.replace(coder));
        let coder = coder && batched_shared_enabled();
        Self(
            previous_model,
            CODER_BATCH_ACTIVE.with(|v| v.replace(coder)),
            std::marker::PhantomData,
        )
    }
}
impl Drop for CoderBatchScope {
    fn drop(&mut self) {
        CODER_MODEL_ACTIVE.with(|v| v.set(self.0));
        CODER_BATCH_ACTIVE.with(|v| v.set(self.1));
    }
}
/// The Coder's whole-tile attention runs on Metal.
fn tile_attention_enabled(device: &Device) -> bool {
    device.is_metal()
}
fn coder_routed_batch_enabled() -> bool {
    CODER_BATCH_ACTIVE.with(|v| v.get())
}
/// The Coder's tiled expert kernels read each expert once per tile, so it
/// requests the largest tile unless an operator chose a size. The planner
/// still shrinks it near the fixed scratch reserve.
fn coder_prefill_tile() -> usize {
    match profile::prefill_tile() {
        profile::DEFAULT_PREFILL_TILE => profile::MAX_PREFILL_TILE,
        requested => requested,
    }
}

struct Hc {
    fc: Tensor,
    #[cfg(target_os = "macos")]
    fc_q8: Option<Arc<RawTensor>>,
    #[cfg(target_os = "macos")]
    fc_f16: Option<Tensor>,
    scale: Tensor,
    base: Tensor,
}
impl Hc {
    fn load(w: &Weights, p: &str, d: &Device) -> Result<Self> {
        let name = format!("{p}_fn.weight");
        let raw_fc = weights::raw(w, &name)?;
        let fc = weights::dense_hc(w, &name, d)?;
        #[cfg(target_os = "macos")]
        let fc_q8 = if d.is_metal()
            && raw_fc.dtype() == DeepSeek4DType::Q8_0
            && raw_fc.shape() == [24, 20480]
        {
            Some(Arc::clone(raw_fc))
        } else {
            None
        };
        #[cfg(target_os = "macos")]
        let fc_f16 = if d.is_metal() && fc_q8.is_none() {
            Some(fc.to_dtype(candle_core::DType::F16)?.contiguous()?)
        } else {
            None
        };
        Ok(Self {
            fc,
            #[cfg(target_os = "macos")]
            fc_q8,
            #[cfg(target_os = "macos")]
            fc_f16,
            scale: weights::dense(w, &format!("{p}_scale.weight"), d)?,
            base: weights::dense(w, &format!("{p}_base.weight"), d)?,
        })
    }
    fn split(&self, residual: &Tensor) -> Result<math::HcSplit> {
        #[cfg(target_os = "macos")]
        if let Some(fc_f16) = &self.fc_f16 {
            return Ok(math::hc_split_f16(
                residual,
                fc_f16,
                &self.scale,
                &self.base,
            )?);
        }
        Ok(math::hc_split(residual, &self.fc, &self.scale, &self.base)?)
    }
    fn split_rows(&self, residual: &Tensor) -> Result<Tensor> {
        #[cfg(target_os = "macos")]
        if let Some(fc_q8) = &self.fc_q8
            && residual.dims().len() == 3
            && residual.dims()[0] >= 9
            && residual.dims()[1] == 4
            && residual.dims()[2] == 5120
        {
            return Ok(math::hc_split_rows_q8(
                residual,
                fc_q8.bytes(),
                &self.scale,
                &self.base,
            )?);
        }
        Ok(math::hc_split_rows(
            residual,
            &self.fc,
            &self.scale,
            &self.base,
        )?)
    }
    fn split_and_collapse_rms(
        &self,
        residual: &Tensor,
        previous_pre: &Tensor,
        norm_weight: &Tensor,
        epsilon: f32,
    ) -> Result<(math::HcSplit, Tensor)> {
        #[cfg(target_os = "macos")]
        if let Some(fc_q8) = &self.fc_q8
            && residual.dims() == [4, 5120]
        {
            return Ok(math::hc_prep_q8(
                residual,
                fc_q8.bytes(),
                previous_pre,
                norm_weight,
                &self.scale,
                &self.base,
                epsilon,
            )?);
        }
        let split = self.split(residual)?;
        let x = math::hc_collapse_rms(residual, previous_pre, norm_weight, epsilon)?;
        Ok((split, x))
    }
}

struct Engram {
    table: engram::Table,
    kv: Linear,
    qnorm: Tensor,
    knorm: Tensor,
    weight: Tensor,
}
struct Layer {
    attn_hc: Hc,
    ffn_hc: Hc,
    attn_norm: Tensor,
    ffn_norm: Tensor,
    attention: Attention,
    router: Linear,
    bias: Vec<f32>,
    shared_gate: Linear,
    shared_up: Linear,
    shared_down: Linear,
    engram: Option<Engram>,
    #[cfg(target_os = "macos")]
    router_staging: Option<Arc<candle_metal_kernels::metal::Buffer>>,
}

/// Only the serialized packed weight cache is model-global mutable state.
/// Histories, rings, compression carries and absolute positions belong to slots
/// in the caller's session. The mutex spans all GPU execution and error fences.
pub struct DeepSeek41Stage {
    layers: Vec<Layer>,
    embedding: Arc<RawTensor>,
    output_norm: Tensor,
    output: Linear,
    layout: engram::Layout,
    expert_cache: Mutex<ExpertCache>,
    device: Device,
    context: usize,
    coder: bool,
}

impl DeepSeek41Stage {
    /// Public preflight, also called before the loader uploads resident tensors.
    pub fn validate_stage_config(
        md: &GgufMetadata,
        range: &LayerRange,
        turboquant: bool,
        device: &Device,
    ) -> Result<()> {
        range.validate()?;
        ensure!(
            md.architecture == "deepseek41",
            "Maya requires native deepseek41 metadata"
        );
        ensure!(
            range.is_solo() && range.total_layers == 40 && md.num_layers == 40,
            "Maya requires all 40 local layers; partial/pipeline stages are unsupported"
        );
        ensure!(
            !turboquant,
            "Maya F32 QDQ cache does not support TurboQuant"
        );
        ensure!(device.is_metal(), "Maya native inference requires Metal");
        ensure!(
            md.hidden_dim == 5120
                && md.vocab_size == 129280
                && md.num_attention_heads == 64
                && md.num_kv_heads == 1
                && md.head_dim == 512
                && md.qk_rope_head_dim == 64
                && md.q_lora_rank == 1280
                && md.output_lora_rank == 1024
                && md.output_group_count == 8
                && matches!(md.expert_count, 192 | 384)
                && md.expert_used_count == 6
                && md.expert_ffn_dim == 2304
                && md.shared_expert_count == 1
                && md.indexer_head_count == 32
                && md.indexer_head_dim == 128
                && md.indexer_top_k == 512
                && md.hyperconnection_count == 4
                && md.hyperconnection_sinkhorn_iterations == 20
                && md.sliding_window == 128
                && md.context_length > 0
                && md.context_length <= 1048576,
            "unsupported Maya production geometry"
        );
        ensure!(
            md.compress_ratios == [vec![0; 2], vec![2; 18], vec![1; 20]].concat()
                && (md.rms_norm_eps - f64::from(RMS_EPS)).abs() < 1e-26
                && md.rope_theta == 10000.
                && md.compress_rope_freq_base == 160000.
                && md.rope_scaling_factor == 16.
                && md.rope_yarn_beta_fast == 32.
                && md.rope_yarn_beta_slow == 1.
                && md.expert_weights_norm
                && md.expert_weights_scale == 1.5,
            "unsupported Maya production math/schedule"
        );
        Ok(())
    }

    pub(crate) fn validate_source(source: &crate::deepseek4_gguf::RawGgufContent) -> Result<()> {
        weights::validate_source(source)
    }

    /// Construct the full local text graph from packed weights and its owned
    /// source. Validation precedes all dense-vector decoding and cache setup.
    pub fn from_stage_tensors(
        stage: StageTensors,
        quant: Option<Arc<TurboQuantConfig>>,
    ) -> Result<Self> {
        Self::validate_stage_config(
            &stage.metadata,
            &stage.range,
            quant.is_some(),
            &stage.device,
        )?;
        ensure!(
            stage.tensors.is_empty(),
            "Maya must retain packed raw tensors"
        );
        let source = stage
            .raw_source
            .as_ref()
            .context("Maya requires its owned GGUF source descriptor")?;
        source.require_verified_native()?;
        let coder = source.is_coder();
        let source_metadata = crate::gguf_loader::parse_gguf_metadata(&source.content().metadata)?;
        Self::validate_stage_config(
            &source_metadata,
            &stage.range,
            quant.is_some(),
            &stage.device,
        )?;
        ensure!(
            source_metadata.context_length == stage.metadata.context_length,
            "Maya resident/source context mismatch"
        );
        drop(source.clone_file()?);
        Self::validate_source(source.content())?;
        // Reject mismatched source/header or foreign allocations before decoding
        // even the small dense vectors. Disk-only banks cannot enter this map.
        for (name, info) in &source.content().tensor_infos {
            if name.ends_with("_exps.weight")
                || name.ends_with(".engram_embd.weight")
                || name == "per_layer_token_embd.weight"
            {
                continue;
            }
            let raw = weights::raw(&stage.raw_tensors, name)?;
            ensure!(
                raw.shape() == info.shape
                    && raw.dtype() == info.dtype
                    && raw.bytes().device().same_device(&stage.device),
                "Maya resident/source mismatch: {name}"
            );
        }
        ensure!(
            stage
                .raw_tensors
                .keys()
                .all(|n| source.content().tensor_infos.contains_key(n)
                    && !n.ends_with("_exps.weight")
                    && !n.ends_with(".engram_embd.weight")
                    && n != "per_layer_token_embd.weight"),
            "foreign Maya resident tensor"
        );
        let layout = weights::engram_layout(source.content())?;
        let d = &stage.device;
        let w = &stage.raw_tensors;
        let mut layers = Vec::with_capacity(40);
        for l in 0..40 {
            let p = format!("blk.{l}.");
            let dense = |n: &str| weights::dense(w, &format!("{p}{n}.weight"), d);
            let linear = |n: &str| weights::linear(w, &format!("{p}{n}.weight"), d);
            let engram = if engram::LAYER_IDS.contains(&(l as u32)) {
                let name = if coder {
                    "per_layer_token_embd.weight".to_owned()
                } else {
                    format!("{p}engram_embd.weight")
                };
                let info = &source.content().tensor_infos[&name];
                let (file, identity, mut offset) = source.tensor_file(&name)?;
                let bytes = if coder {
                    let table_index = usize::from(l == 14);
                    if table_index == 1 {
                        offset = offset
                            .checked_add(u64::from(engram::TABLE_ROWS[0]) * 144)
                            .context("Coder Engram offset overflow")?;
                    }
                    u64::from(engram::TABLE_ROWS[table_index]) * 144
                } else {
                    info.byte_len()? as u64
                };
                let span = layout.table_span(l as u32, offset, bytes)?;
                let (qnorm, knorm) = if coder {
                    (
                        dense("engram_gate")?,
                        Tensor::ones((4, 5120), DType::F32, d)?,
                    )
                } else {
                    (dense("engram_q_norm")?, dense("engram_k_norm")?)
                };
                let weight = if coder {
                    qnorm.clone()
                } else {
                    qnorm.mul(&knorm)?
                };
                Some(Engram {
                    table: engram::Table::from_file(file, identity, span)?,
                    kv: linear("engram_kv")?,
                    qnorm,
                    knorm,
                    weight,
                })
            } else {
                None
            };
            let bias: Vec<f32> =
                weights::dense(w, &format!("{p}exp_probs_b.bias"), &Device::Cpu)?.to_vec1()?;
            #[cfg(target_os = "macos")]
            let router_staging = if let Ok(metal) = d.as_metal_device() {
                let bytes = bias.len().saturating_mul(std::mem::size_of::<f32>()).max(4);
                Some(
                    metal
                        .new_buffer_builder()
                        .with_size(bytes)
                        .with_label("dinf-v41-router-staging")
                        .build()?,
                )
            } else {
                None
            };
            layers.push(Layer {
                attn_hc: Hc::load(w, &format!("{p}hc_attn"), d)?,
                ffn_hc: Hc::load(w, &format!("{p}hc_ffn"), d)?,
                attn_norm: dense("attn_norm")?,
                ffn_norm: dense("ffn_norm")?,
                attention: Attention::load(w, l, d)?,
                router: linear("ffn_gate_inp")?,
                bias,
                shared_gate: linear("ffn_gate_shexp")?,
                shared_up: linear("ffn_up_shexp")?,
                shared_down: linear("ffn_down_shexp")?,
                engram,
                #[cfg(target_os = "macos")]
                router_staging,
            });
            #[cfg(all(test, target_os = "macos"))]
            crate::gguf_loader::MAYA_UPLOAD_PEAK.with(|peak| {
                peak.set(
                    peak.get().max(
                        d.as_metal_device()
                            .unwrap()
                            .device()
                            .current_allocated_size() as u64,
                    ),
                )
            });
        }
        Ok(Self {
            layers,
            embedding: Arc::clone(weights::raw(w, "token_embd.weight")?),
            output_norm: weights::dense(w, "output_norm.weight", d)?,
            output: weights::linear(w, "output.weight", d)?,
            layout,
            expert_cache: Mutex::new(ExpertCache::new(Arc::clone(source), d.clone())?),
            device: d.clone(),
            context: stage.metadata.context_length,
            coder,
        })
    }

    fn initial_residual(&self, token: usize) -> Result<Tensor> {
        let embedding = embedding_row(&self.embedding, token, 5120)?;
        Ok(embedding.broadcast_as((4, 5120))?.contiguous()?)
    }

    /// Execute one decode token for `B` independently cached sessions, batching
    /// Engram projections, Q/KV/O attention projections, MoE router/shared/routed
    /// experts (`moe_tile`), and the output head across all `B` lanes while keeping
    /// each session's `DeepSeek41Cache` and attention state strictly isolated.
    fn run_decode_batch(
        &self,
        tokens: &[u32],
        caches: &mut [&mut [Option<LayerCache>]],
        positions: &[usize],
    ) -> Result<Vec<Tensor>> {
        let batch = tokens.len();
        ensure!(
            caches.len() == batch && positions.len() == batch,
            "DeepSeek 4.1 decode batch length mismatch: tokens={batch}, caches={}, positions={}",
            caches.len(),
            positions.len()
        );
        if batch == 0 {
            return Ok(Vec::new());
        }
        if batch == 1 {
            let StageOutput::Logits(logits) = self.run(
                StageInput::Tokens(tokens.to_vec()),
                caches[0],
                1,
                positions[0],
                true,
            )?
            else {
                anyhow::bail!("DeepSeek 4.1 decode batch expected logits output");
            };
            return Ok(vec![logits]);
        }
        ensure!(
            tokens.iter().all(|&t| t < 129280),
            "invalid Maya token sequence in decode batch"
        );
        let mut candidates = Vec::with_capacity(batch);
        for (lane, (slots, &pos)) in caches.iter().zip(positions.iter()).enumerate() {
            ensure!(
                slots.len() == 40 && slots[1..].iter().all(Option::is_none),
                "Maya batch lane {lane} requires slot-zero model cache and 39 empty slots"
            );
            let candidate = match &slots[0] {
                None => DeepSeek41Cache::default(),
                Some(LayerCache::DeepSeek41(c)) => (**c).clone(),
                _ => anyhow::bail!("Maya cache type mismatch"),
            };
            candidate.validate_position(pos, 1, self.context)?;
            candidates.push(candidate);
        }

        let _coder_batch = CoderBatchScope::enter(self.coder);
        let _packed_reuse = super::deepseek4_qmatmul::PackedReuse4Scope::enter(self.coder);
        let grouped_iq1 = !self.coder && profile::grouped_iq1_effective();
        #[cfg(target_os = "macos")]
        let _native_prefill = prefill_mm::Scope::enter(
            &self.device,
            !self.coder && native_prefill_eligible(batch, grouped_iq1),
        );
        let tile_plan = profile::prefill_tile_plan(batch, 0, batch)?;
        let mut experts = self
            .expert_cache
            .lock()
            .map_err(|_| anyhow::anyhow!("Maya whole-forward mutex poisoned"))?;
        let mut leases = MoeLeases::default();
        let mut rows = Vec::with_capacity(batch);

        let mut lane_hashes = Vec::with_capacity(batch);
        for (lane, &token) in tokens.iter().enumerate() {
            lane_hashes.push(
                self.layout
                    .hash(&candidates[lane].history, &[token as i32], None)?,
            );
        }

        let result = if self.device.is_metal()
            && (2..=8).contains(&batch)
            && (self.coder || grouped_iq1)
        {
            self.run_coder_decode_batch(
                tokens,
                positions,
                &lane_hashes,
                &mut candidates,
                &mut experts,
                &mut leases,
            )
        } else {
            (|| -> Result<Vec<Tensor>> {
                for &token in tokens {
                    rows.push(TileRow::new(
                        self.initial_residual(token as usize)?,
                        initial_pre(&self.device)?,
                    )?);
                }

                for (l, layer) in self.layers.iter().enumerate() {
                    // 1. Batched Engram projection across all B lanes (if present on this layer).
                    if let Some(engram) = &layer.engram {
                        let table_index = usize::from(l == 14);
                        let mut flat = Vec::with_capacity(batch * 6144);
                        for hash in &lane_hashes {
                            let values = engram.table.read_rows(&hash.rows[0][table_index])?;
                            flat.extend(values.into_iter().flatten());
                        }
                        let input = Tensor::from_vec(flat, (batch, 6144), &self.device)?;
                        let kv_all = engram
                            .kv
                            .forward_prefill_matrix(&input)?
                            .reshape((batch, 5, 5120))?;
                        for (r, row) in rows.iter_mut().enumerate() {
                            let kv = kv_all.narrow(0, r, 1)?.reshape((5, 5120))?;
                            row.set_residual(math::engram_add(
                                &row.residual,
                                &kv,
                                &engram.qnorm,
                                &engram.knorm,
                                RMS_EPS,
                            )?)?;
                        }
                    }

                    // 2. Attention prepare + batched Q/KV projections across all B lanes.
                    let mut attn_splits = Vec::with_capacity(batch);
                    let mut attn_inputs = Vec::with_capacity(batch);
                    for row in &rows {
                        let split = retain_tile_hc(layer.attn_hc.split(&row.residual)?)?;
                        let x = math::hc_collapse(&row.residual, &row.previous)?;
                        let x =
                            math::rms_norm(&x, &layer.attn_norm, RMS_EPS)?.reshape((1, 5120))?;
                        attn_splits.push(split);
                        attn_inputs.push(x);
                    }
                    let x_all = Tensor::cat(&attn_inputs, 0)?;
                    let qa_all = layer.attention.prepare_qa(&x_all)?;
                    let kv_all = layer.attention.prepare_kv(&x_all)?;
                    let q_all = layer.attention.prepare_q(&qa_all)?;

                    // 3. Per-lane attention against each lane's own DeepSeek41Cache.
                    let mut lows = Vec::with_capacity(batch);
                    for r in 0..batch {
                        let low = layer.attention.attend_prepared(
                            &x_all.narrow(0, r, 1)?,
                            &qa_all.narrow(0, r, 1)?,
                            &kv_all.narrow(0, r, 1)?,
                            &q_all.narrow(0, r, 1)?,
                            l,
                            positions[r],
                            &mut candidates[r],
                            &mut rows[r].selection,
                            true,
                        )?;
                        lows.push(low.reshape((1, 8192))?);
                        rows[r].selection.retain_bounded()?;
                    }
                    let low_all = Tensor::cat(&lows, 0)?;

                    // 4. Batched attention output projection across all B lanes.
                    let out_all = layer.attention.project_output(&low_all)?;
                    for (r, row) in rows.iter_mut().enumerate() {
                        let out = out_all.narrow(0, r, 1)?.reshape(5120)?;
                        row.set_residual(math::hc_expand(&out, &row.residual, &attn_splits[r])?)?;
                        row.set_ffn(layer.ffn_hc.split(&row.residual)?)?;
                        let x = math::hc_collapse(&row.residual, attn_splits[r].pre())?;
                        row.set_input(
                            math::rms_norm(&x, &layer.ffn_norm, RMS_EPS)?.reshape((1, 5120))?,
                        )?;
                    }
                    drop(attn_splits);

                    // 5. Batched MoE (router + shared expert + grouped routed experts) across all B lanes.
                    layer.moe_tile(
                        &mut rows,
                        l,
                        &self.device,
                        &mut experts,
                        &mut leases,
                        grouped_iq1,
                        tile_plan,
                    )?;
                }

                // 6. Batched output head across all B lanes.
                let mut norm_rows = Vec::with_capacity(batch);
                for row in &rows {
                    let x = math::hc_collapse(&row.residual, &row.previous)?;
                    norm_rows
                        .push(math::rms_norm(&x, &self.output_norm, RMS_EPS)?.reshape((1, 5120))?);
                }
                let norm_all = Tensor::cat(&norm_rows, 0)?;
                let logits_all = self.output.forward_v41_decode(&norm_all, false)?;
                let mut per_lane = Vec::with_capacity(batch);
                for r in 0..batch {
                    per_lane.push(logits_all.narrow(0, r, 1)?.reshape(129280)?.contiguous()?);
                }
                Ok(per_lane)
            })()
        };

        // Always fence before lease release, including failures.
        let fence = self.device.synchronize();
        profile::publish_cache(|| experts.stats());
        drop(leases);
        drop(rows);
        fence.context("Maya decode batch GPU fence")?;
        let outputs = result?;

        for (lane, (mut candidate, hash)) in candidates.into_iter().zip(lane_hashes).enumerate() {
            candidate.history = hash.next_history;
            candidate.position = positions[lane] + 1;
            candidate.validate_frontier()?;
            caches[lane][0] = Some(LayerCache::DeepSeek41(Box::new(candidate)));
        }
        Ok(outputs)
    }

    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    fn run_coder_decode_batch(
        &self,
        tokens: &[u32],
        positions: &[usize],
        lane_hashes: &[engram::HashBatch],
        candidates: &mut [DeepSeek41Cache],
        experts: &mut ExpertCache,
        leases: &mut MoeLeases,
    ) -> Result<Vec<Tensor>> {
        let batch = tokens.len();
        let embeddings = tokens
            .iter()
            .map(|&t| embedding_row(&self.embedding, t as usize, 5120))
            .collect::<Result<Vec<_>>>()?;
        let mut residual = Tensor::cat(&embeddings, 0)?
            .reshape((batch, 1, 5120))?
            .broadcast_as((batch, 4, 5120))?
            .contiguous()?;
        let mut previous = initial_pre(&self.device)?
            .reshape((1, 4))?
            .broadcast_as((batch, 4))?
            .contiguous()?;
        let mut stride = 4usize;
        let mut selections: Vec<Selection> = (0..batch).map(|_| Selection::default()).collect();

        let mut tables: [Option<&engram::Table>; 2] = [None, None];
        for (l, layer) in self.layers.iter().enumerate() {
            if let Some(engram) = &layer.engram {
                tables[usize::from(l == 14)] = Some(&engram.table);
            }
        }
        let mut ids0 = Vec::with_capacity(batch * engram::COLS);
        let mut ids1 = Vec::with_capacity(batch * engram::COLS);
        for hash in lane_hashes {
            ids0.extend_from_slice(&hash.rows[0][0]);
            ids1.extend_from_slice(&hash.rows[0][1]);
        }
        let (tx0, rx0) = std::sync::mpsc::sync_channel::<Result<Vec<f32>>>(1);
        let (tx1, rx1) = std::sync::mpsc::sync_channel::<Result<Vec<f32>>>(1);

        std::thread::scope(|scope| -> Result<()> {
            let _prefetch = (tables[0].is_some() || tables[1].is_some()).then(|| {
                scope.spawn(move || {
                    if let Some(t0) = tables[0] {
                        let _ = tx0.send(t0.read_rows_flat_parallel(&ids0));
                    }
                    if let Some(t1) = tables[1] {
                        let _ = tx1.send(t1.read_rows_flat_parallel(&ids1));
                    }
                })
            });

            for (l, layer) in self.layers.iter().enumerate() {
                if let Some(engram) = &layer.engram {
                    let flat = if l == 14 {
                        rx1.recv().map_err(|_| {
                            anyhow::anyhow!("Engram table 1 batch prefetch closed")
                        })??
                    } else {
                        rx0.recv().map_err(|_| {
                            anyhow::anyhow!("Engram table 0 batch prefetch closed")
                        })??
                    };
                    let input = Tensor::from_vec(flat, (batch, 6144), &self.device)?;
                    let kv = if batch >= 5 && engram.kv.dtype() != DeepSeek4DType::Q8_0 {
                        engram.kv.forward_prefill_matrix(&input)?
                    } else {
                        engram.kv.forward_v41_decode(&input, false)?
                    }
                    .reshape((batch, 5, 5120))?;
                    let weight = engram.qnorm.mul(&engram.knorm)?;
                    residual = math::engram_add_rows(&residual, &kv, &weight, RMS_EPS)?;
                    super::profiling::mark_region(&self.device, "b_engram");
                }

                let hc = &layer.attn_hc;
                let attn_split = math::hc_split_rows(&residual, &hc.fc, &hc.scale, &hc.base)?;
                let x = math::hc_collapse_rms_rows(
                    &residual,
                    &previous,
                    stride,
                    &layer.attn_norm,
                    RMS_EPS,
                )?;
                super::profiling::mark_region(&self.device, "b_attn_prep");
                let (qa, kv) = layer.attention.prepare_qa_kv_decode_batch(&x)?;
                super::profiling::mark_region(&self.device, "b_qa_kv");
                let q = layer.attention.prepare_q_decode_batch(&qa)?;
                super::profiling::mark_region(&self.device, "b_qb");
                flush_gpu_pipeline(&self.device);

                let mut heads_list = Vec::with_capacity(batch);
                for r in 0..batch {
                    let heads = layer.attention.attend_heads(
                        &x.narrow(0, r, 1)?,
                        &qa.narrow(0, r, 1)?,
                        &kv.narrow(0, r, 1)?,
                        &q.narrow(0, r, 1)?,
                        l,
                        positions[r],
                        &mut candidates[r],
                        &mut selections[r],
                        None,
                    )?;
                    heads_list.push(heads);
                    selections[r].retain_bounded()?;
                }
                let heads = Tensor::cat(&heads_list, 0)?;
                super::profiling::mark_region(&self.device, "b_attn_cat");
                flush_gpu_pipeline(&self.device);

                let low = layer.attention.project_heads_decode_batch(&heads, batch)?;
                super::profiling::mark_region(&self.device, "b_out_a");
                let out = layer.attention.project_output_decode_batch(&low)?;
                super::profiling::mark_region(&self.device, "b_out_b");
                flush_gpu_pipeline(&self.device);

                residual = math::hc_expand_rows(&out, &residual, &attn_split)?;
                let hc = &layer.ffn_hc;
                let ffn_split = math::hc_split_rows(&residual, &hc.fc, &hc.scale, &hc.base)?;
                let x = math::hc_collapse_rms_rows(
                    &residual,
                    &attn_split,
                    24,
                    &layer.ffn_norm,
                    RMS_EPS,
                )?;
                super::profiling::mark_region(&self.device, "b_hc_mid");

                let out = layer.moe_coder_decode_batch(&x, l, experts, leases)?;
                residual = math::hc_expand_rows(&out, &residual, &ffn_split)?;
                previous = ffn_split;
                stride = 24;
                super::profiling::mark_region(&self.device, "b_ffn_post");
                flush_gpu_pipeline(&self.device);
            }
            Ok(())
        })?;

        let x =
            math::hc_collapse_rms_rows(&residual, &previous, stride, &self.output_norm, RMS_EPS)?;
        let logits_all = if batch >= 5 {
            self.output.forward_prefill_rows(&x)?
        } else {
            self.output.forward_v41_decode(&x, false)?
        };
        super::profiling::mark_region(&self.device, "b_output_head");
        let mut per_lane = Vec::with_capacity(batch);
        for r in 0..batch {
            per_lane.push(logits_all.narrow(0, r, 1)?.reshape(129280)?.contiguous()?);
        }
        Ok(per_lane)
    }

    #[cfg(not(target_os = "macos"))]
    #[allow(clippy::too_many_arguments)]
    fn run_coder_decode_batch(
        &self,
        _: &[u32],
        _: &[usize],
        _: &[engram::HashBatch],
        _: &mut [DeepSeek41Cache],
        _: &mut ExpertCache,
        _: &mut MoeLeases,
    ) -> Result<Vec<Tensor>> {
        anyhow::bail!("Coder decode batch requires Metal")
    }

    /// Causal single-sequence verification of `2..=8` tokens (`[anchor, d_1, ..., d_k]`)
    /// sharing weight-reusing batched projections + MoE on Metal and retaining
    /// O(1) rollback state for `DeepSeek41Cache::commit_speculative`.
    fn run_speculative_verify(
        &self,
        tokens: &[u32],
        slots: &mut [Option<LayerCache>],
        start: usize,
    ) -> Result<Tensor> {
        let batch = tokens.len();
        ensure!(
            (2..=8).contains(&batch) && tokens.iter().all(|&t| t < 129280),
            "Maya speculative verification requires 2..=8 valid tokens, got {batch}"
        );
        ensure!(
            slots.len() == 40 && slots[1..].iter().all(Option::is_none),
            "Maya requires slot-zero model cache and 39 empty slots"
        );
        let mut candidate = match &slots[0] {
            None => DeepSeek41Cache::default(),
            Some(LayerCache::DeepSeek41(c)) => (**c).clone(),
            _ => anyhow::bail!("Maya cache type mismatch"),
        };
        candidate.speculative_rollback = None;
        candidate.validate_position(start, batch, self.context)?;
        let pre_raw = candidate.raw.clone();

        let mut step_hashes = Vec::with_capacity(batch);
        let mut step_histories = Vec::with_capacity(batch);
        let mut cur_history = candidate.history.clone();
        for &tok in tokens {
            let hash = self.layout.hash(&cur_history, &[tok as i32], None)?;
            cur_history = hash.next_history.clone();
            step_histories.push(cur_history.clone());
            step_hashes.push(hash);
        }

        let _coder_batch = CoderBatchScope::enter(self.coder);
        let _packed_reuse = super::deepseek4_qmatmul::PackedReuse4Scope::enter(self.coder);
        let grouped_iq1 = !self.coder && profile::grouped_iq1_effective();
        let mut experts = self
            .expert_cache
            .lock()
            .map_err(|_| anyhow::anyhow!("Maya whole-forward mutex poisoned"))?;
        let mut leases = MoeLeases::default();
        let mut step_pending: [Vec<Option<(Tensor, Tensor)>>; 3] = [
            Vec::with_capacity(batch),
            Vec::with_capacity(batch),
            Vec::with_capacity(batch),
        ];

        let result = (|| -> Result<Tensor> {
            #[cfg(target_os = "macos")]
            if self.device.is_metal() {
                let embeddings = tokens
                    .iter()
                    .map(|&t| embedding_row(&self.embedding, t as usize, 5120))
                    .collect::<Result<Vec<_>>>()?;
                let mut residual = Tensor::cat(&embeddings, 0)?
                    .reshape((batch, 1, 5120))?
                    .broadcast_as((batch, 4, 5120))?
                    .contiguous()?;
                let mut previous = initial_pre(&self.device)?
                    .reshape((1, 4))?
                    .broadcast_as((batch, 4))?
                    .contiguous()?;
                let mut stride = 4usize;
                let mut selections: Vec<Selection> =
                    (0..batch).map(|_| Selection::default()).collect();

                let mut tables: [Option<&engram::Table>; 2] = [None, None];
                for (l, layer) in self.layers.iter().enumerate() {
                    if let Some(engram) = &layer.engram {
                        tables[usize::from(l == 14)] = Some(&engram.table);
                    }
                }
                let mut ids0 = Vec::with_capacity(batch * engram::COLS);
                let mut ids1 = Vec::with_capacity(batch * engram::COLS);
                for hash in &step_hashes {
                    ids0.extend_from_slice(&hash.rows[0][0]);
                    ids1.extend_from_slice(&hash.rows[0][1]);
                }
                let (tx0, rx0) = std::sync::mpsc::sync_channel::<Result<Vec<f32>>>(1);
                let (tx1, rx1) = std::sync::mpsc::sync_channel::<Result<Vec<f32>>>(1);

                std::thread::scope(|scope| -> Result<()> {
                    let _prefetch = (tables[0].is_some() || tables[1].is_some()).then(|| {
                        scope.spawn(move || {
                            if let Some(t0) = tables[0] {
                                let _ = tx0.send(t0.read_rows_flat_parallel(&ids0));
                            }
                            if let Some(t1) = tables[1] {
                                let _ = tx1.send(t1.read_rows_flat_parallel(&ids1));
                            }
                        })
                    });

                    for (l, layer) in self.layers.iter().enumerate() {
                        if let Some(engram) = &layer.engram {
                            let flat = if l == 14 {
                                rx1.recv().map_err(|_| {
                                    anyhow::anyhow!("Engram table 1 verify prefetch closed")
                                })??
                            } else {
                                rx0.recv().map_err(|_| {
                                    anyhow::anyhow!("Engram table 0 verify prefetch closed")
                                })??
                            };
                            let input = Tensor::from_vec(flat, (batch, 6144), &self.device)?;
                            let kv = if batch >= 5 && engram.kv.dtype() != DeepSeek4DType::Q8_0 {
                                engram.kv.forward_prefill_matrix(&input)?
                            } else {
                                engram.kv.forward_v41_decode(&input, false)?
                            }
                            .reshape((batch, 5, 5120))?;
                            residual =
                                math::engram_add_rows(&residual, &kv, &engram.weight, RMS_EPS)?;
                            super::profiling::mark_region(&self.device, "v_engram");
                        }

                        let hc = &layer.attn_hc;
                        let attn_split =
                            math::hc_split_rows(&residual, &hc.fc, &hc.scale, &hc.base)?;
                        let x = math::hc_collapse_rms_rows(
                            &residual,
                            &previous,
                            stride,
                            &layer.attn_norm,
                            RMS_EPS,
                        )?;
                        let (qa, kv) = layer.attention.prepare_qa_kv_decode_batch(&x)?;
                        let q = layer.attention.prepare_q_decode_batch(&qa)?;
                        flush_gpu_pipeline(&self.device);

                        let mut heads_list = Vec::with_capacity(batch);
                        for (r, selection) in selections.iter_mut().enumerate().take(batch) {
                            let heads = layer.attention.attend_heads(
                                &x.narrow(0, r, 1)?,
                                &qa.narrow(0, r, 1)?,
                                &kv.narrow(0, r, 1)?,
                                &q.narrow(0, r, 1)?,
                                l,
                                start + r,
                                &mut candidate,
                                selection,
                                None,
                            )?;
                            match l {
                                2 => step_pending[0].push(candidate.compressed[0].pending.clone()),
                                8 => step_pending[1].push(candidate.compressed[1].pending.clone()),
                                14 => step_pending[2].push(candidate.compressed[2].pending.clone()),
                                _ => {}
                            }
                            heads_list.push(heads);
                            selection.retain_bounded()?;
                        }
                        let heads = Tensor::cat(&heads_list, 0)?;
                        let low = layer.attention.project_heads_decode_batch(&heads, batch)?;
                        let out = layer.attention.project_output_decode_batch(&low)?;
                        flush_gpu_pipeline(&self.device);

                        residual = math::hc_expand_rows(&out, &residual, &attn_split)?;
                        let hc = &layer.ffn_hc;
                        let ffn_split =
                            math::hc_split_rows(&residual, &hc.fc, &hc.scale, &hc.base)?;
                        let x = math::hc_collapse_rms_rows(
                            &residual,
                            &attn_split,
                            24,
                            &layer.ffn_norm,
                            RMS_EPS,
                        )?;

                        let out = layer.moe_coder_decode_batch(&x, l, &mut experts, &mut leases)?;
                        residual = math::hc_expand_rows(&out, &residual, &ffn_split)?;
                        previous = ffn_split;
                        stride = 24;
                        flush_gpu_pipeline(&self.device);
                    }
                    Ok(())
                })?;

                let x = math::hc_collapse_rms_rows(
                    &residual,
                    &previous,
                    stride,
                    &self.output_norm,
                    RMS_EPS,
                )?;
                let logits_all = if batch >= 5 && self.output.dtype() != DeepSeek4DType::Q8_0 {
                    self.output.forward_prefill_rows(&x)?
                } else {
                    self.output.forward_v41_decode(&x, false)?
                };
                return Ok(logits_all);
            }

            // CPU / non-Metal exact sequential fallback.
            let mut per_step = Vec::with_capacity(batch);
            for (r, &token) in tokens.iter().enumerate() {
                let pos = start + r;
                let hash = &step_hashes[r];
                let mut residual = self.initial_residual(token as usize)?;
                let mut previous = initial_pre(&self.device)?;
                let mut selection = Selection::default();
                for (l, layer) in self.layers.iter().enumerate() {
                    if let Some(engram) = &layer.engram {
                        let table_index = usize::from(l == 14);
                        let values = engram.table.read_rows(&hash.rows[0][table_index])?;
                        let flat: Vec<f32> = values.into_iter().flatten().collect();
                        let input = Tensor::from_vec(flat, (1, 6144), &self.device)?;
                        let kv = engram
                            .kv
                            .forward_v41_decode(&input, false)?
                            .reshape((5, 5120))?;
                        residual =
                            math::engram_add_weighted(&residual, &kv, &engram.weight, RMS_EPS)?;
                    }
                    let (attn_split, x) = layer.attn_hc.split_and_collapse_rms(
                        &residual,
                        &previous,
                        &layer.attn_norm,
                        RMS_EPS,
                    )?;
                    let out =
                        layer
                            .attention
                            .forward(&x, l, pos, &mut candidate, &mut selection)?;
                    match l {
                        2 => step_pending[0].push(candidate.compressed[0].pending.clone()),
                        8 => step_pending[1].push(candidate.compressed[1].pending.clone()),
                        14 => step_pending[2].push(candidate.compressed[2].pending.clone()),
                        _ => {}
                    }
                    residual = math::hc_expand(&out, &residual, &attn_split)?;
                    let (ffn_split, x) = layer.ffn_hc.split_and_collapse_rms(
                        &residual,
                        attn_split.pre(),
                        &layer.ffn_norm,
                        RMS_EPS,
                    )?;
                    let out = layer.moe(
                        &x,
                        l,
                        &self.device,
                        &mut experts,
                        &mut leases,
                        grouped_iq1,
                        false,
                    )?;
                    residual = math::hc_expand(&out, &residual, &ffn_split)?;
                    previous = ffn_split.pre().clone();
                }
                let x = math::hc_collapse_rms(&residual, &previous, &self.output_norm, RMS_EPS)?;
                per_step.push(
                    self.output
                        .forward_v41_decode(&x, false)?
                        .reshape((1, 129280))?,
                );
            }
            Ok(Tensor::cat(&per_step, 0)?)
        })();

        // Always fence before lease release, including failures.
        let fence = self.device.synchronize();
        profile::publish_cache(|| experts.stats());
        drop(leases);
        fence.context("Maya speculative verification GPU fence")?;
        let logits_all = result?;

        candidate.history = step_histories
            .last()
            .expect("nonempty verify batch")
            .clone();
        candidate.position = start + batch;
        candidate.validate_frontier()?;
        candidate.speculative_rollback = Some(Box::new(cache::SpeculativeRollback {
            start_pos: start,
            total_rows: batch,
            pre_raw,
            step_pending,
            step_histories,
        }));
        slots[0] = Some(LayerCache::DeepSeek41(Box::new(candidate)));
        Ok(logits_all)
    }

    fn run(
        &self,
        input: StageInput,
        slots: &mut [Option<LayerCache>],
        seq_len: usize,
        start: usize,
        logits: bool,
    ) -> Result<StageOutput> {
        let StageInput::Tokens(tokens) = input else {
            anyhow::bail!(
                "Maya accepts scalar text Tokens only; activations/multimodal are unsupported"
            );
        };
        ensure!(
            tokens.len() == seq_len && seq_len > 0 && tokens.iter().all(|&t| t < 129280),
            "invalid Maya token sequence"
        );
        ensure!(
            slots.len() == 40 && slots[1..].iter().all(Option::is_none),
            "Maya requires slot-zero model cache and 39 empty slots"
        );
        let mut candidate = match &slots[0] {
            None => DeepSeek41Cache::default(),
            Some(LayerCache::DeepSeek41(c)) => (**c).clone(),
            _ => anyhow::bail!("Maya cache type mismatch"),
        };
        candidate.validate_position(start, seq_len, self.context)?;
        let _coder_batch = CoderBatchScope::enter(self.coder);
        let _packed_reuse = super::deepseek4_qmatmul::PackedReuse4Scope::enter(self.coder);
        let grouped_iq1 = !self.coder && profile::grouped_iq1_effective();
        #[cfg(target_os = "macos")]
        let _native_prefill = prefill_mm::Scope::enter(
            &self.device,
            !self.coder && native_prefill_eligible(seq_len, grouped_iq1),
        );
        // One snapshot covers dispatch and retained-byte charges for every tile.
        // Coder keeps scalar arithmetic in each projection, batches the router
        // readback, and groups shared expert inputs within the admitted tile.
        let requested = if self.coder {
            coder_prefill_tile()
        } else if native_prefill_enabled() {
            profile::MAX_PREFILL_TILE
        } else {
            profile::prefill_tile()
        };
        let mut tile_plan = profile::prefill_tile_plan(requested, start, seq_len)?;
        // Tile-level Coder layers read every routed expert once per tile, so
        // larger tiles cut expert traffic per token. They keep their own cap,
        // separate from the row path's planner bound; a planner-reduced or
        // operator-chosen tile is left as is.
        if self.v41_tile_enabled(seq_len, grouped_iq1)
            && requested == profile::MAX_PREFILL_TILE
            && tile_plan.effective == requested.min(seq_len)
        {
            tile_plan.effective = CODER_TILE_ROWS.min(seq_len);
            tile_plan.reason = if self.coder {
                "coder_tile_layers"
            } else {
                "v41_tile_layers"
            };
        }
        let mut experts = self
            .expert_cache
            .lock()
            .map_err(|_| anyhow::anyhow!("Maya whole-forward mutex poisoned"))?;
        let mut leases = MoeLeases::default();
        let mut tile_rows = if tile_plan.effective > 1 {
            Vec::with_capacity(tile_plan.effective)
        } else {
            Vec::new()
        };
        let result = (|| -> Result<Tensor> {
            profile::record_prefill_plan(tile_plan, seq_len);
            if tile_plan.effective > 1 {
                return self.run_tiled(
                    &tokens,
                    start,
                    logits,
                    tile_plan,
                    &mut candidate,
                    &mut experts,
                    &mut leases,
                    &mut tile_rows,
                    grouped_iq1,
                );
            }
            let mut last = None;
            for (offset, &token) in tokens.iter().enumerate() {
                let pos = start + offset;
                let stamp = profile::start(&self.device, Region::Embedding)?;
                let hash = self
                    .layout
                    .hash(&candidate.history, &[token as i32], None)?;
                let mut residual = self.initial_residual(token as usize)?;
                // HC carry is layer-local within this token, never history.
                let mut previous = initial_pre(&self.device)?;
                let mut selection = Selection::default();
                super::profiling::mark_region(&self.device, "embed");
                profile::finish(&self.device, stamp)?;
                let mut tables: [Option<&engram::Table>; 2] = [None, None];
                for (l, layer) in self.layers.iter().enumerate() {
                    if let Some(engram) = &layer.engram {
                        tables[usize::from(l == 14)] = Some(&engram.table);
                    }
                }
                let ids0 = hash.rows[0][0];
                let ids1 = hash.rows[0][1];
                let (tx0, rx0) = std::sync::mpsc::sync_channel::<Result<Vec<f32>>>(1);
                let (tx1, rx1) = std::sync::mpsc::sync_channel::<Result<Vec<f32>>>(1);
                std::thread::scope(|scope| -> Result<()> {
                    let _prefetch = (tables[0].is_some() || tables[1].is_some()).then(|| {
                        scope.spawn(move || {
                            if let Some(t0) = tables[0] {
                                let _ = tx0.send(t0.read_rows_flat_parallel(&ids0));
                            }
                            if let Some(t1) = tables[1] {
                                let _ = tx1.send(t1.read_rows_flat_parallel(&ids1));
                            }
                        })
                    });
                    for (l, layer) in self.layers.iter().enumerate() {
                        if let Some(engram) = &layer.engram {
                            let stamp = profile::start(&self.device, Region::Engram)?;
                            let flat = if l == 14 {
                                rx1.recv().map_err(|_| {
                                    anyhow::anyhow!("Engram table 1 prefetch closed")
                                })??
                            } else {
                                rx0.recv().map_err(|_| {
                                    anyhow::anyhow!("Engram table 0 prefetch closed")
                                })??
                            };
                            let projection = profile::detail(profile::Detail::EngramProjection);
                            let input = Tensor::from_vec(flat, (1, 6144), &self.device)?;
                            let kv = engram
                                .kv
                                .forward_v41_decode(&input, false)?
                                .reshape((5, 5120))?;
                            residual =
                                math::engram_add_weighted(&residual, &kv, &engram.weight, RMS_EPS)?;
                            drop(projection);
                            super::profiling::mark_region(&self.device, "engram");
                            profile::finish(&self.device, stamp)?;
                        }
                        let stamp = profile::start(&self.device, Region::AttentionPrepare)?;
                        let (attn_split, x) = layer.attn_hc.split_and_collapse_rms(
                            &residual,
                            &previous,
                            &layer.attn_norm,
                            RMS_EPS,
                        )?;
                        super::profiling::mark_region(&self.device, "attn_prep");
                        profile::finish(&self.device, stamp)?;
                        let stamp = profile::start(&self.device, Region::Attention)?;
                        let out =
                            layer
                                .attention
                                .forward(&x, l, pos, &mut candidate, &mut selection)?;
                        profile::finish(&self.device, stamp)?;
                        let stamp = profile::start(&self.device, Region::AttentionPost)?;
                        residual = math::hc_expand(&out, &residual, &attn_split)?;
                        profile::finish(&self.device, stamp)?;
                        let stamp = profile::start(&self.device, Region::FfnPrepare)?;
                        let (ffn_split, x) = layer.ffn_hc.split_and_collapse_rms(
                            &residual,
                            attn_split.pre(),
                            &layer.ffn_norm,
                            RMS_EPS,
                        )?;
                        super::profiling::mark_region(&self.device, "hc_mid");
                        profile::finish(&self.device, stamp)?;
                        let out = layer.moe(
                            &x,
                            l,
                            &self.device,
                            &mut experts,
                            &mut leases,
                            grouped_iq1,
                            false,
                        )?;
                        let stamp = profile::start(&self.device, Region::FfnPost)?;
                        residual = math::hc_expand(&out, &residual, &ffn_split)?;
                        previous = ffn_split.pre().clone();
                        super::profiling::mark_region(&self.device, "ffn_post");
                        flush_gpu_pipeline(&self.device);
                        profile::finish(&self.device, stamp)?;
                    }
                    Ok(())
                })?;
                if logits && offset + 1 == seq_len {
                    let stamp = profile::start(&self.device, Region::OutputHead)?;
                    let x =
                        math::hc_collapse_rms(&residual, &previous, &self.output_norm, RMS_EPS)?;
                    last = Some(self.output.forward_v41_decode(&x, false)?.reshape(129280)?);
                    super::profiling::mark_region(&self.device, "output_head");
                    profile::finish(&self.device, stamp)?;
                }
                candidate.history = hash.next_history;
                candidate.position = pos + 1;
            }
            Ok(match last {
                Some(x) => x,
                None => Tensor::zeros(1, DType::F32, &self.device)?,
            })
        })();
        // Always fence before lease release, including disk/math/cache failures.
        // Nothing in the caller's cache has been changed yet.
        let stamp = profile::start_unfenced(Region::FinalFence);
        let fence = self.device.synchronize();
        profile::finish_unfenced(stamp);
        profile::publish_cache(|| experts.stats());
        drop(leases);
        drop(tile_rows);
        fence.context("Maya whole-forward GPU fence")?;
        let output = result?;
        candidate.validate_frontier()?;
        if profile::prefill_validation_enabled() {
            profile::publish_frontier(candidate.frontier_report()?);
        }
        slots[0] = Some(LayerCache::DeepSeek41(Box::new(candidate)));
        Ok(StageOutput::Logits(output))
    }

    /// Tile-level V4.1 layers apply on qualified Metal devices for
    /// multi-row tiles, unless tile validation or test-only v2 paths are on.
    fn v41_tile_enabled(&self, tokens: usize, grouped_iq1: bool) -> bool {
        #[cfg(target_os = "macos")]
        {
            tokens > 1
                && tile_attention_enabled(&self.device)
                && !profile::prefill_validation_enabled()
                && !attention_v2_enabled()
                && !engram_v2_enabled()
                && batched_shared_enabled()
                && prefill_mm::packed_available(&self.device)
                && (self.coder
                    || (grouped_iq1 && Linear::iq1_simd_enabled() && phased_attention_enabled()))
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (tokens, grouped_iq1);
            false
        }
    }

    /// One Coder prompt tile through every layer with tile-level tensors:
    /// residual streams `[T,4,5120]`, HC splits `[T,24]`, and one dispatch per
    /// step instead of one per row. Each row computes what the row loop
    /// computes, with the tiled kernels' summation order, and rows never mix,
    /// so results do not depend on how a prompt is split into tiles. Leaves
    /// each row's final residual and pre gates in `rows` for the output head.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    fn coder_tile(
        &self,
        tokens: &[u32],
        base: usize,
        hash: &engram::HashBatch,
        candidate: &mut DeepSeek41Cache,
        experts: &mut ExpertCache,
        leases: &mut MoeLeases,
        rows: &mut Vec<TileRow>,
    ) -> Result<()> {
        let t = tokens.len();
        let device = &self.device;
        let mut tables: [Option<&engram::Table>; 2] = [None, None];
        for (l, layer) in self.layers.iter().enumerate() {
            if let Some(engram) = &layer.engram {
                tables[usize::from(l == 14)] = Some(&engram.table);
            }
        }
        let ids0: Vec<u32> = hash
            .rows
            .iter()
            .flat_map(|row| row[0].iter().copied())
            .collect();
        let ids1: Vec<u32> = hash
            .rows
            .iter()
            .flat_map(|row| row[1].iter().copied())
            .collect();
        let cancel_prefetch = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| -> Result<()> {
            struct CancelOnDrop<'a>(&'a std::sync::atomic::AtomicBool);
            impl Drop for CancelOnDrop<'_> {
                fn drop(&mut self) {
                    self.0.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
            let _cancel_guard = CancelOnDrop(&cancel_prefetch);

            let (tx0, rx0) = std::sync::mpsc::sync_channel::<Result<Vec<f32>>>(1);
            let (tx1, rx1) = std::sync::mpsc::sync_channel::<Result<Vec<f32>>>(1);
            let mut rx0 = Some(rx0);
            let mut rx1 = Some(rx1);
            let cancel_ref = &cancel_prefetch;

            // Overlap SSD Engram reads with GPU layers: table 0 finishes during
            // layer 0, then table 1 runs in parallel while layers 1..13 execute.
            let _prefetch = scope.spawn(move || {
                if let Some(t0) = tables[0] {
                    if cancel_ref.load(std::sync::atomic::Ordering::Relaxed) {
                        return;
                    }
                    let res = t0.read_rows_flat_parallel(&ids0);
                    let failed = res.is_err();
                    if tx0.send(res).is_err() || failed {
                        return;
                    }
                }
                if let Some(t1) = tables[1] {
                    if cancel_ref.load(std::sync::atomic::Ordering::Relaxed) {
                        return;
                    }
                    let _ = tx1.send(t1.read_rows_flat_parallel(&ids1));
                }
            });
            let mut pending_prefetch: Option<PendingMetalPrefetch<'_>> = None;
            let loop_outcome =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<()> {
                    let rx0 = rx0.take().expect("engram rx0");
                    let rx1 = rx1.take().expect("engram rx1");

                    let initial = tokens
                        .iter()
                        .map(|&token| self.initial_residual(token as usize))
                        .collect::<Result<Vec<_>>>()?;
                    let mut residual = Tensor::stack(&initial, 0)?;
                    let mut previous = initial_pre(device)?.broadcast_as((t, 4))?.contiguous()?;
                    super::profiling::mark_region(device, "tile_embed");
                    let mut stride = 4;
                    let mut selections = (0..t).map(|_| Selection::default()).collect::<Vec<_>>();
                    let mut tile_selection: [Option<tile_attention::TileSelection>; 4] =
                        std::array::from_fn(|_| None);
                    for (l, layer) in self.layers.iter().enumerate() {
                        if let Some(engram) = &layer.engram {
                            let flat = if l == 14 {
                                rx1.recv().map_err(|_| {
                                    anyhow::anyhow!("Engram table 1 prefetch closed")
                                })??
                            } else {
                                rx0.recv().map_err(|_| {
                                    anyhow::anyhow!("Engram table 0 prefetch closed")
                                })??
                            };
                            let input = Tensor::from_vec(flat, (t, 6144), device)?;
                            let kv = engram
                                .kv
                                .forward_prefill_rows_q8_k64(&input)?
                                .reshape((t, 5, 5120))?;
                            residual =
                                math::engram_add_rows(&residual, &kv, &engram.weight, RMS_EPS)?;
                            super::profiling::mark_region(device, "tile_engram");
                        }
                        let attn_split = layer.attn_hc.split_rows(&residual)?;
                        let x = math::hc_collapse_rms_rows(
                            &residual,
                            &previous,
                            stride,
                            &layer.attn_norm,
                            RMS_EPS,
                        )?;
                        super::profiling::mark_region(device, "tile_attn_prep");
                        let attention = &layer.attention;
                        let (qa, kv) = attention.prepare_qa_kv_tile(&x)?;
                        let q = attention.prepare_q_tile(&qa)?;
                        super::profiling::mark_region(device, "tile_qkv_proj");
                        flush_gpu_pipeline(device);
                        let mut pins = Vec::new();
                        let mut refs = selections.iter_mut().collect::<Vec<_>>();
                        let heads = bounded_prefill_producer(device, true, || {
                            attention.attend_tile(
                                &x,
                                &qa,
                                &kv,
                                &q,
                                l,
                                base,
                                candidate,
                                &mut refs,
                                &mut tile_selection,
                                &mut pins,
                            )
                        })?;
                        super::profiling::mark_region(device, "tile_attend");
                        let low = match attention.project_heads_f16(&heads, t)? {
                            Some(low) => low,
                            None => Tensor::cat(
                                &(0..t)
                                    .map(|r| {
                                        attention.project_heads_row(&heads.narrow(0, r * 8, 8)?)
                                    })
                                    .collect::<Result<Vec<_>>>()?,
                                0,
                            )?,
                        };
                        super::profiling::mark_region(device, "tile_out_a");
                        let out = attention.project_output_tile(&low)?;
                        super::profiling::mark_region(device, "tile_out_b");
                        flush_gpu_pipeline(device);
                        residual = math::hc_expand_rows(&out, &residual, &attn_split)?;
                        let ffn_split = layer.ffn_hc.split_rows(&residual)?;
                        // FFN collapses with this layer's attention pre, as the row loop does.
                        let x = math::hc_collapse_rms_rows(
                            &residual,
                            &attn_split,
                            24,
                            &layer.ffn_norm,
                            RMS_EPS,
                        )?;
                        super::profiling::mark_region(device, "tile_hc_mid");
                        // Compute exact routes, pin resident hits immediately, and
                        // stream ONLY the exact missing experts in parallel with
                        // GPU execution of shared FFN + resident hit experts.
                        let routes = layer.route_coder_tile(&x)?;
                        *leases = MoeLeases::default();
                        let counts = route_counts(&routes);
                        let (hits_selected, exact_plan) =
                            experts.begin_exact_metal_misses(l, &counts)?;
                        let mut is_hit = [false; 384];
                        for (key, _) in hits_selected.iter() {
                            is_hit[key.expert] = true;
                        }
                        leases.selected = Some(hits_selected);
                        leases.shared_input = Some(x.clone());
                        if let Some(plan) = exact_plan {
                            pending_prefetch =
                                Some(spawn_exact_metal_misses(scope, plan, &cancel_prefetch));
                        }
                        let shared = layer.shared_batch_tile(&x)?;
                        super::profiling::mark_region(device, "tile_shared");
                        flush_gpu_pipeline(device);
                        leases.shared_output = Some(shared.clone());

                        let num_experts = layer.bias.len();
                        let mut hit_groups: Vec<Vec<(usize, usize)>> =
                            vec![Vec::new(); num_experts];
                        let mut miss_groups: Vec<Vec<(usize, usize)>> =
                            vec![Vec::new(); num_experts];
                        let mut hit_rows = 0usize;
                        let mut miss_rows = 0usize;
                        for (token, route) in routes.iter().enumerate() {
                            let mut seen = [false; 384];
                            for (slot, &id) in route.indices.iter().enumerate() {
                                ensure!(id < num_experts && !seen[id], "invalid V4.1 expert route");
                                seen[id] = true;
                                if is_hit[id] {
                                    hit_groups[id].push((token, slot));
                                    hit_rows += 1;
                                } else {
                                    miss_groups[id].push((token, slot));
                                    miss_rows += 1;
                                }
                            }
                        }
                        let down_hits = if hit_rows > 0 {
                            let h = Layer::coder_experts_tiled_for_input(
                                &x,
                                &hit_groups,
                                leases,
                                false,
                            )?
                            .context("V4.1 tiled hit experts unavailable")?;
                            flush_gpu_pipeline(device);
                            Some(h)
                        } else {
                            None
                        };
                        if let Some(pending) = pending_prefetch.take() {
                            let outcome = join_exact_metal_misses(pending, experts)?;
                            let misses_selected =
                                experts.commit_exact_metal_misses(l, &counts, outcome)?;
                            leases
                                .selected
                                .as_mut()
                                .expect("hit selection present")
                                .merge(misses_selected);
                        }
                        let down_misses = if miss_rows > 0 {
                            let m = Layer::coder_experts_tiled_for_input(
                                &x,
                                &miss_groups,
                                leases,
                                false,
                            )?
                            .context("V4.1 tiled miss experts unavailable")?;
                            flush_gpu_pipeline(device);
                            Some(m)
                        } else {
                            None
                        };
                        super::profiling::mark_region(device, "tile_routed");
                        let mut map = vec![0u32; 6 * t];
                        let mut offset = 0usize;
                        for group in hit_groups
                            .iter()
                            .chain(miss_groups.iter())
                            .filter(|g| !g.is_empty())
                        {
                            for (r, &(token, slot)) in group.iter().enumerate() {
                                map[6 * token + slot] = (offset + r) as u32;
                            }
                            offset += group.len();
                        }
                        let weights = routes.iter().flat_map(|r| r.weights).collect::<Vec<_>>();
                        let out = match (down_hits, down_misses) {
                            (Some(h), Some(m)) => route_combine::ordered_rows_pair_add_bf16(
                                &h, &m, &map, &weights, &shared,
                            )?,
                            (Some(h), None) => {
                                route_combine::ordered_rows_add_bf16(&h, &map, &weights, &shared)?
                            }
                            (None, Some(m)) => {
                                route_combine::ordered_rows_add_bf16(&m, &map, &weights, &shared)?
                            }
                            (None, None) => anyhow::bail!("empty V4.1 routed expert batch"),
                        };
                        residual = math::hc_expand_rows(&out, &residual, &ffn_split)?;
                        previous = ffn_split;
                        stride = 24;
                        super::profiling::mark_region(device, "tile_ffn_post");
                    }
                    let previous = previous.narrow(1, 0, 4)?.contiguous()?;
                    rows.clear();
                    for r in 0..t {
                        rows.push(TileRow::new(
                            residual.get(r)?.contiguous()?,
                            previous.get(r)?.contiguous()?,
                        )?);
                    }
                    Ok(())
                }));
            drop(rx0.take());
            drop(rx1.take());
            cancel_prefetch.store(true, std::sync::atomic::Ordering::Relaxed);
            let cleanup_res = if let Some(pending) = pending_prefetch.take() {
                match pending.handle.join() {
                    Ok(outcome) => experts.abort_metal_prefetch(outcome),
                    Err(_) => experts.abort_panicked_metal_prefetch(pending.reserved_bytes),
                }
            } else {
                Ok(())
            };
            match loop_outcome {
                Ok(Ok(())) => cleanup_res,
                Ok(Err(err)) => match cleanup_res {
                    Ok(()) => Err(err),
                    Err(cleanup) => {
                        Err(err.context(format!("expert prefetch cleanup failed: {cleanup:#}")))
                    }
                },
                Err(payload) => std::panic::resume_unwind(payload),
            }
        })
    }

    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    fn v41_layer_major(
        &self,
        chunk_tokens: &[u32],
        chunk_base: usize,
        sub_tile_cap: usize,
        candidate: &mut DeepSeek41Cache,
        experts: &mut ExpertCache,
        leases: &mut MoeLeases,
        rows: &mut Vec<TileRow>,
    ) -> Result<()> {
        let device = &self.device;
        let total_rows = chunk_tokens.len();
        ensure!(total_rows >= 2, "layer-major requires multiple tokens");
        // Batch qb + attend + out_a in 1024-token tiles (2x fewer Q8_0 reads vs 512,
        // keeping [T_sub, 32768] scratch <= 128 MiB). Batch qa/kv/out_b/HC/MoE across
        // the full macro-chunk so weights are read ONCE per layer.
        let attn_sub_cap = sub_tile_cap.max(1024);
        let sub_slices: Vec<&[u32]> = chunk_tokens.chunks(attn_sub_cap).collect();
        let num_tiles = sub_slices.len();

        let mut bases = Vec::with_capacity(num_tiles);
        let mut sub_offsets = Vec::with_capacity(num_tiles);
        let mut cursor = chunk_base;
        let mut local_off = 0usize;
        for &sub in &sub_slices {
            bases.push(cursor);
            sub_offsets.push(local_off);
            cursor += sub.len();
            local_off += sub.len();
        }

        let all_ids: Vec<i32> = chunk_tokens.iter().map(|&t| t as i32).collect();
        let mut hash = self.layout.hash(
            &candidate.history,
            &all_ids[..all_ids.len().min(engram::MAX_BATCH_TOKENS)],
            None,
        )?;
        for piece in
            all_ids[all_ids.len().min(engram::MAX_BATCH_TOKENS)..].chunks(engram::MAX_BATCH_TOKENS)
        {
            let next = self.layout.hash(&hash.next_history, piece, None)?;
            hash.rows.extend(next.rows);
            hash.next_history = next.next_history;
        }
        let rolling_history = hash.next_history;
        let all_ids0: Vec<u32> = hash
            .rows
            .iter()
            .flat_map(|row| row[0].iter().copied())
            .collect();
        let all_ids1: Vec<u32> = hash
            .rows
            .iter()
            .flat_map(|row| row[1].iter().copied())
            .collect();

        let mut tables: [Option<&engram::Table>; 2] = [None, None];
        for (l, layer) in self.layers.iter().enumerate() {
            if let Some(engram) = &layer.engram {
                tables[usize::from(l == 14)] = Some(&engram.table);
            }
        }
        let cancel_prefetch = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| -> Result<()> {
            struct CancelOnDrop<'a>(&'a std::sync::atomic::AtomicBool);
            impl Drop for CancelOnDrop<'_> {
                fn drop(&mut self) {
                    self.0.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            }
            let _cancel_guard = CancelOnDrop(&cancel_prefetch);

            let (tx0, rx0) = std::sync::mpsc::sync_channel::<Result<Vec<f32>>>(1);
            let (tx1, rx1) = std::sync::mpsc::sync_channel::<Result<Vec<f32>>>(1);
            let mut rx0 = Some(rx0);
            let mut rx1 = Some(rx1);
            let cancel_ref = &cancel_prefetch;

            let _prefetch = scope.spawn(move || {
                let read_chunked = |table: &engram::Table, ids: &[u32]| -> Result<Vec<f32>> {
                    if ids.len() <= engram::MAX_BATCHED_READ_ROWS {
                        return table.read_rows_flat_parallel(ids);
                    }
                    let mut flat = Vec::with_capacity(ids.len() * engram::DIM);
                    for chunk in ids.chunks(engram::MAX_BATCHED_READ_ROWS) {
                        flat.extend_from_slice(&table.read_rows_flat_parallel(chunk)?);
                    }
                    Ok(flat)
                };
                if let Some(t0) = tables[0]
                    && !cancel_ref.load(std::sync::atomic::Ordering::Relaxed)
                {
                    let _ = tx0.send(read_chunked(t0, &all_ids0));
                }
                if let Some(t1) = tables[1]
                    && !cancel_ref.load(std::sync::atomic::Ordering::Relaxed)
                {
                    let _ = tx1.send(read_chunked(t1, &all_ids1));
                }
            });
            let mut pending_prefetch: Option<PendingMetalPrefetch<'_>> = None;
            let loop_outcome =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<()> {
                    let rx0 = rx0.take().expect("engram rx0");
                    let rx1 = rx1.take().expect("engram rx1");
                    let _relaxed = cache::RelaxedTileRetention::enter(true);
                    let _scratch =
                        super::deepseek4_qmatmul::prefill_mm::PrefillScratchScope::enter(device)?;

                    let init_pre = initial_pre(device)?;
                    let initial = chunk_tokens
                        .iter()
                        .map(|&token| self.initial_residual(token as usize))
                        .collect::<Result<Vec<_>>>()?;
                    let mut residual = Tensor::stack(&initial, 0)?;
                    let mut prev = init_pre.broadcast_as((total_rows, 4))?.contiguous()?;
                    super::profiling::mark_region(device, "tile_embed");

                    let mut stride = 4usize;
                    let mut selections_per_tile: Vec<Vec<Selection>> = sub_slices
                        .iter()
                        .map(|sub| (0..sub.len()).map(|_| Selection::default()).collect())
                        .collect();
                    let mut tile_selections: Vec<[Option<tile_attention::TileSelection>; 4]> = (0
                        ..num_tiles)
                        .map(|_| std::array::from_fn(|_| None))
                        .collect();

                    for (l, layer) in self.layers.iter().enumerate() {
                        // Release finished compressed-index selections as soon as we enter the next owner group.
                        if let Some(stale_owner) = match l {
                            8 => Some(0),
                            14 => Some(1),
                            20 => Some(2),
                            _ => None,
                        } {
                            for sel in &mut tile_selections {
                                sel[stale_owner] = None;
                            }
                        }

                        // Phase 1A: Full macro-chunk Engram + Attn HC + RMS + QA/KV (ONCE per layer).
                        if let Some(engram) = &layer.engram {
                            let flat = if l == 14 {
                                rx1.recv().map_err(|_| {
                                    anyhow::anyhow!("Engram table 1 prefetch closed")
                                })??
                            } else {
                                rx0.recv().map_err(|_| {
                                    anyhow::anyhow!("Engram table 0 prefetch closed")
                                })??
                            };
                            if total_rows <= 4096 {
                                let input = Tensor::from_vec(flat, (total_rows, 6144), device)?;
                                let kv = engram
                                    .kv
                                    .forward_prefill_rows_q8_k64(&input)?
                                    .reshape((total_rows, 5, 5120))?;
                                residual =
                                    math::engram_add_rows(&residual, &kv, &engram.weight, RMS_EPS)?;
                            } else {
                                let mut parts = Vec::with_capacity(total_rows.div_ceil(4096));
                                let mut off = 0usize;
                                while off < total_rows {
                                    let len = (total_rows - off).min(4096);
                                    let slice = &flat[off * 6144..(off + len) * 6144];
                                    let input = Tensor::from_slice(slice, (len, 6144), device)?;
                                    let kv = engram
                                        .kv
                                        .forward_prefill_rows_q8_k64(&input)?
                                        .reshape((len, 5, 5120))?;
                                    parts.push(math::engram_add_rows(
                                        &residual.narrow(0, off, len)?,
                                        &kv,
                                        &engram.weight,
                                        RMS_EPS,
                                    )?);
                                    off += len;
                                }
                                residual = Tensor::cat(&parts, 0)?;
                            }
                            super::profiling::mark_region(device, "tile_engram");
                        }
                        let attn_split = layer.attn_hc.split_rows(&residual)?;
                        let x_all = math::hc_collapse_rms_rows(
                            &residual,
                            &prev,
                            stride,
                            &layer.attn_norm,
                            RMS_EPS,
                        )?;
                        super::profiling::mark_region(device, "tile_attn_prep");
                        let attention = &layer.attention;
                        let (qa_all, kv_all) = attention.prepare_qa_kv_tile(&x_all)?;

                        // Phase 1B: Causal sub-tiles (<=1024 tokens) for qb + attend + out_a (-> F16).
                        let mut low_parts: Vec<Tensor> = Vec::with_capacity(num_tiles);
                        for ti in 0..num_tiles {
                            let t = sub_slices[ti].len();
                            let off = sub_offsets[ti];
                            let x_ti = x_all.narrow(0, off, t)?;
                            let qa_ti = qa_all.narrow(0, off, t)?;
                            let kv_ti = kv_all.narrow(0, off, t)?;
                            let q_ti = attention.prepare_q_tile(&qa_ti)?;
                            super::profiling::mark_region(device, "tile_qkv_proj");
                            if ti == 0 {
                                flush_gpu_pipeline(device);
                            }
                            let mut pins = Vec::new();
                            let mut refs = selections_per_tile[ti].iter_mut().collect::<Vec<_>>();
                            let heads = bounded_prefill_producer(device, true, || {
                                attention.attend_tile(
                                    &x_ti,
                                    &qa_ti,
                                    &kv_ti,
                                    &q_ti,
                                    l,
                                    bases[ti],
                                    candidate,
                                    &mut refs,
                                    &mut tile_selections[ti],
                                    &mut pins,
                                )
                            })?;
                            super::profiling::mark_region(device, "tile_attend");
                            let low_ti = match attention.project_heads_f16(&heads, t)? {
                                Some(low) => low,
                                None => Tensor::cat(
                                    &(0..t)
                                        .map(|r| {
                                            attention.project_heads_row(&heads.narrow(
                                                0,
                                                r * 8,
                                                8,
                                            )?)
                                        })
                                        .collect::<Result<Vec<_>>>()?,
                                    0,
                                )?,
                            };
                            super::profiling::mark_region(device, "tile_out_a");
                            low_parts.push(low_ti);
                        }
                        drop((x_all, qa_all, kv_all));

                        // Phase 1C: Full macro-chunk out_b (directly from F16) + HC expand + FFN prep (ONCE per layer).
                        let low_all = if low_parts.len() == 1 {
                            low_parts.pop().expect("non-empty low_parts")
                        } else {
                            Tensor::cat(&low_parts, 0)?
                        };
                        drop(low_parts);
                        let out_all = attention.project_output_tile(&low_all)?;
                        drop(low_all);
                        super::profiling::mark_region(device, "tile_out_b");
                        residual = math::hc_expand_rows(&out_all, &residual, &attn_split)?;
                        drop(out_all);
                        let ffn_split = layer.ffn_hc.split_rows(&residual)?;
                        let ffn_x_all = math::hc_collapse_rms_rows(
                            &residual,
                            &attn_split,
                            24,
                            &layer.ffn_norm,
                            RMS_EPS,
                        )?;
                        drop(attn_split);
                        super::profiling::mark_region(device, "tile_hc_mid");

                        // Phase 2: One router pass across the whole macro-chunk and ONE
                        // expert preparation for layer `l` (zero repeated SSD loads).
                        let logits = if let Some(w) = layer.router.dense_weights() {
                            math::dense_rows(&ffn_x_all, w)?
                        } else {
                            layer.router.forward_decode_rows(&ffn_x_all)?
                        };
                        super::profiling::mark_region(device, "tile_router");
                        let routes = match prefill_mm::route_compact(&logits, &layer.bias)? {
                            Some(routes) => routes,
                            None => chunk_routes(
                                &logits.flatten_all()?.to_vec1::<f32>()?,
                                &layer.bias,
                                total_rows,
                            )?,
                        };
                        // Router readback completed previous layer's GPU work; retire old leases.
                        *leases = MoeLeases::default();
                        let counts = route_counts(&routes);
                        let (hits_selected, exact_plan) =
                            experts.begin_exact_metal_misses(l, &counts)?;
                        let mut is_hit = [false; 384];
                        for (key, _) in hits_selected.iter() {
                            is_hit[key.expert] = true;
                        }
                        leases.selected = Some(hits_selected);
                        leases.shared_input = Some(ffn_x_all.clone());
                        if let Some(plan) = exact_plan {
                            pending_prefetch =
                                Some(spawn_exact_metal_misses(scope, plan, &cancel_prefetch));
                        }

                        // Phase 3: Full macro-chunk MoE (<=8192 rows -> <=49152 routes <= 65536).
                        // Stage A enqueues shared FFN + ALL resident hit experts immediately
                        // while SSD streams ONLY the exact missing experts in parallel.
                        let num_experts = layer.bias.len();
                        let shared = layer.shared_batch_tile(&ffn_x_all)?;
                        super::profiling::mark_region(device, "tile_shared");
                        flush_gpu_pipeline(device);

                        let mut hit_groups: Vec<Vec<(usize, usize)>> =
                            vec![Vec::new(); num_experts];
                        let mut miss_groups: Vec<Vec<(usize, usize)>> =
                            vec![Vec::new(); num_experts];
                        let mut hit_rows = 0usize;
                        let mut miss_rows = 0usize;
                        for (tok, route) in routes.iter().enumerate() {
                            let mut seen = [false; 384];
                            for (slot, &id) in route.indices.iter().enumerate() {
                                ensure!(id < num_experts && !seen[id], "invalid V4.1 expert route");
                                seen[id] = true;
                                if is_hit[id] {
                                    hit_groups[id].push((tok, slot));
                                    hit_rows += 1;
                                } else {
                                    miss_groups[id].push((tok, slot));
                                    miss_rows += 1;
                                }
                            }
                        }
                        let down_hits = if hit_rows > 0 {
                            let h = Layer::coder_experts_tiled_for_input(
                                &ffn_x_all,
                                &hit_groups,
                                leases,
                                false,
                            )?
                            .context("V4.1 layer-major tiled hit experts unavailable")?;
                            flush_gpu_pipeline(device);
                            Some(h)
                        } else {
                            None
                        };

                        // Join exact-miss SSD reader and publish into LRU (zero GPU sync).
                        if let Some(pending) = pending_prefetch.take() {
                            let outcome = join_exact_metal_misses(pending, experts)?;
                            let misses_selected =
                                experts.commit_exact_metal_misses(l, &counts, outcome)?;
                            leases
                                .selected
                                .as_mut()
                                .expect("hit selection present")
                                .merge(misses_selected);
                        }

                        // Stage B: run exact missing experts, combine in canonical slot
                        // order, and expand residual streams ONCE across the macro-chunk.
                        let down_misses = if miss_rows > 0 {
                            let m = Layer::coder_experts_tiled_for_input(
                                &ffn_x_all,
                                &miss_groups,
                                leases,
                                false,
                            )?
                            .context("V4.1 layer-major tiled miss experts unavailable")?;
                            flush_gpu_pipeline(device);
                            Some(m)
                        } else {
                            None
                        };
                        super::profiling::mark_region(device, "tile_routed");
                        let mut map = vec![0u32; 6 * total_rows];
                        let mut offset = 0usize;
                        for group in hit_groups
                            .iter()
                            .chain(miss_groups.iter())
                            .filter(|g| !g.is_empty())
                        {
                            for (r, &(tok, slot)) in group.iter().enumerate() {
                                map[6 * tok + slot] = (offset + r) as u32;
                            }
                            offset += group.len();
                        }
                        let weights = routes.iter().flat_map(|r| r.weights).collect::<Vec<_>>();
                        let batch_out = match (down_hits, down_misses) {
                            (Some(h), Some(m)) => route_combine::ordered_rows_pair_add_bf16(
                                &h, &m, &map, &weights, &shared,
                            )?,
                            (Some(h), None) => {
                                route_combine::ordered_rows_add_bf16(&h, &map, &weights, &shared)?
                            }
                            (None, Some(m)) => {
                                route_combine::ordered_rows_add_bf16(&m, &map, &weights, &shared)?
                            }
                            (None, None) => {
                                anyhow::bail!("empty V4.1 layer-major expert batch")
                            }
                        };
                        drop(shared);
                        residual = math::hc_expand_rows(&batch_out, &residual, &ffn_split)?;
                        prev = ffn_split;
                        super::profiling::mark_region(device, "tile_ffn_post");
                        stride = 24;
                    }

                    let last_pre = prev.narrow(1, 0, 4)?.get(total_rows - 1)?.contiguous()?;
                    rows.clear();
                    rows.push(TileRow::new(
                        residual.get(total_rows - 1)?.contiguous()?,
                        last_pre,
                    )?);
                    Ok(())
                }));
            drop(rx0.take());
            drop(rx1.take());
            cancel_prefetch.store(true, std::sync::atomic::Ordering::Relaxed);
            let cleanup_res = if let Some(pending) = pending_prefetch.take() {
                match pending.handle.join() {
                    Ok(outcome) => experts.abort_metal_prefetch(outcome),
                    Err(_) => experts.abort_panicked_metal_prefetch(pending.reserved_bytes),
                }
            } else {
                Ok(())
            };
            match loop_outcome {
                Ok(Ok(())) => cleanup_res,
                Ok(Err(err)) => match cleanup_res {
                    Ok(()) => Err(err),
                    Err(cleanup) => {
                        Err(err.context(format!("expert prefetch cleanup failed: {cleanup:#}")))
                    }
                },
                Err(payload) => std::panic::resume_unwind(payload),
            }
        })?;
        candidate.history = rolling_history;
        Ok(())
    }

    #[cfg(not(target_os = "macos"))]
    #[allow(clippy::too_many_arguments)]
    fn v41_layer_major(
        &self,
        _: &[u32],
        _: usize,
        _: usize,
        _: &mut DeepSeek41Cache,
        _: &mut ExpertCache,
        _: &mut MoeLeases,
        _: &mut Vec<TileRow>,
    ) -> Result<()> {
        anyhow::bail!("Layer-major V4.1 prefill requires Metal")
    }

    #[cfg(not(target_os = "macos"))]
    #[allow(clippy::too_many_arguments)]
    fn coder_tile(
        &self,
        _: &[u32],
        _: usize,
        _: &engram::HashBatch,
        _: &mut DeepSeek41Cache,
        _: &mut ExpertCache,
        _: &mut MoeLeases,
        _: &mut Vec<TileRow>,
    ) -> Result<()> {
        anyhow::bail!("Coder tile layers require Metal")
    }

    /// Read every Engram row a tile needs, for both Engram layers, across
    /// several threads before the layer loop. The table bypasses the page
    /// cache, so each row is an SSD read; issuing them concurrently instead of
    /// one at a time per token hides most of the latency. Bytes and decoding
    /// are those of `Table::read_rows`. `None` keeps per-row reads (one-token
    /// tiles).
    #[allow(clippy::type_complexity)]
    fn prefetch_engram(
        &self,
        hash: &engram::HashBatch,
    ) -> Result<Option<[Vec<Vec<[f32; engram::DIM]>>; 2]>> {
        let tokens = hash.rows.len();
        if tokens < 2 {
            return Ok(None);
        }
        let mut tables = [None, None];
        for (l, layer) in self.layers.iter().enumerate() {
            if let Some(engram) = &layer.engram {
                tables[usize::from(l == 14)] = Some(&engram.table);
            }
        }
        let [Some(first), Some(second)] = tables else {
            return Ok(None);
        };
        const THREADS: usize = 16;
        let per = tokens.div_ceil(THREADS);
        let parts = std::thread::scope(|scope| {
            let handles = (0..tokens)
                .step_by(per)
                .map(|start| {
                    let end = (start + per).min(tokens);
                    scope.spawn(move || -> Result<Vec<[Vec<[f32; engram::DIM]>; 2]>> {
                        (start..end)
                            .map(|r| {
                                Ok([
                                    first.read_rows(&hash.rows[r][0])?,
                                    second.read_rows(&hash.rows[r][1])?,
                                ])
                            })
                            .collect()
                    })
                })
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .map_err(|_| anyhow::anyhow!("Engram prefetch thread panicked"))?
                })
                .collect::<Result<Vec<_>>>()
        })?;
        let mut out = [Vec::with_capacity(tokens), Vec::with_capacity(tokens)];
        for [a, b] in parts.into_iter().flatten() {
            out[0].push(a);
            out[1].push(b);
        }
        Ok(Some(out))
    }

    // Keep each cache and owner borrow explicit through the outer GPU fence.
    #[allow(clippy::too_many_arguments)]
    fn run_tiled(
        &self,
        tokens: &[u32],
        start: usize,
        logits: bool,
        plan: profile::PrefillTilePlan,
        candidate: &mut DeepSeek41Cache,
        experts: &mut ExpertCache,
        leases: &mut MoeLeases,
        rows: &mut Vec<TileRow>,
        grouped_iq1: bool,
    ) -> Result<Tensor> {
        let tile = plan.effective;
        let _relaxed = cache::RelaxedTileRetention::enter(
            (self.coder && !profile::prefill_validation_enabled())
                || self.v41_tile_enabled(tile, grouped_iq1),
        );
        let layer_major_allowed = matches!(plan.reason, "coder_tile_layers" | "v41_tile_layers");
        if layer_major_allowed && self.v41_tile_enabled(tile, grouped_iq1) && tokens.len() > tile {
            for (macro_idx, chunk) in tokens.chunks(LAYER_MAJOR_MAX_TOKENS).enumerate() {
                let chunk_base = start + macro_idx * LAYER_MAJOR_MAX_TOKENS;
                if chunk.len() > tile {
                    self.v41_layer_major(
                        chunk, chunk_base, tile, candidate, experts, leases, rows,
                    )?;
                    candidate.position = chunk_base + chunk.len();
                } else {
                    let ids: Vec<i32> = chunk.iter().map(|&t| t as i32).collect();
                    let mut hash = self.layout.hash(
                        &candidate.history,
                        &ids[..ids.len().min(engram::MAX_BATCH_TOKENS)],
                        None,
                    )?;
                    for piece in ids[ids.len().min(engram::MAX_BATCH_TOKENS)..]
                        .chunks(engram::MAX_BATCH_TOKENS)
                    {
                        let next = self.layout.hash(&hash.next_history, piece, None)?;
                        hash.rows.extend(next.rows);
                        hash.next_history = next.next_history;
                    }
                    if self.v41_tile_enabled(chunk.len(), grouped_iq1) {
                        self.coder_tile(
                            chunk, chunk_base, &hash, candidate, experts, leases, rows,
                        )?;
                        candidate.history = hash.next_history;
                        candidate.position = chunk_base + chunk.len();
                    } else {
                        // Single-token tail after a macro-chunk.
                        let remaining = &tokens[macro_idx * LAYER_MAJOR_MAX_TOKENS..];
                        return self.run_tiled(
                            remaining,
                            chunk_base,
                            logits,
                            profile::PrefillTilePlan {
                                effective: 1,
                                ..plan
                            },
                            candidate,
                            experts,
                            leases,
                            rows,
                            grouped_iq1,
                        );
                    }
                }
            }
            if logits {
                let row = rows.last().context("missing Maya tile output row")?;
                let stamp = profile::start(&self.device, Region::OutputHead)?;
                let x = math::hc_collapse(&row.residual, &row.previous)?;
                let x = math::rms_norm(&x, &self.output_norm, RMS_EPS)?.reshape((1, 5120))?;
                let out = self.output.forward_v41_decode(&x, false)?.reshape(129280)?;
                profile::finish(&self.device, stamp)?;
                return Ok(out);
            }
            return Ok(Tensor::zeros(1, DType::F32, &self.device)?);
        }
        for (tile_index, tokens) in tokens.chunks(tile).enumerate() {
            let base = start + tile_index * tile;
            // Hash exactly in input order, with duplicates and original source
            // identity checks left in Table::read_rows. Caller state is untouched.
            let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
            // The hasher takes at most MAX_BATCH_TOKENS; its history rolls
            // token by token, so pieces carrying it give the same rows.
            let mut hash = self.layout.hash(
                &candidate.history,
                &ids[..ids.len().min(engram::MAX_BATCH_TOKENS)],
                None,
            )?;
            for piece in
                ids[ids.len().min(engram::MAX_BATCH_TOKENS)..].chunks(engram::MAX_BATCH_TOKENS)
            {
                let next = self.layout.hash(&hash.next_history, piece, None)?;
                hash.rows.extend(next.rows);
                hash.next_history = next.next_history;
            }
            if self.v41_tile_enabled(tokens.len(), grouped_iq1) {
                self.coder_tile(tokens, base, &hash, candidate, experts, leases, rows)?;
                candidate.history = hash.next_history;
                candidate.position = base + tokens.len();
                continue;
            }
            let mut engram_rows = self.prefetch_engram(&hash)?;
            rows.clear();
            for &token in tokens {
                let stamp = profile::start(&self.device, Region::Embedding)?;
                rows.push(TileRow::new(
                    self.initial_residual(token as usize)?,
                    initial_pre(&self.device)?,
                )?);
                observe_tile_owners(rows, leases, plan)?;
                profile::finish(&self.device, stamp)?;
            }
            // Each owner's per-row compressed selection, set by its refresh
            // layer and reused by its later layers within this tile.
            let mut tile_selection: [Option<tile_attention::TileSelection>; 4] =
                std::array::from_fn(|_| None);
            for (l, layer) in self.layers.iter().enumerate() {
                let phased = phased_attention_enabled() && tokens.len() > 1;
                // Each layer's raw ring and each owner's odd-pair carry advance
                // in token order. Consumers use explicit absolute prefix views.
                // Only the static lookup/projection is batched. Each original
                // row/layer still applies Engram before its HC transition.
                let batched_engram = if engram_v2_enabled() {
                    if let Some(engram) = &layer.engram {
                        let stamp = profile::start(&self.device, Region::Engram)?;
                        let table_index = usize::from(l == 14);
                        let ids: Vec<u32> = hash
                            .rows
                            .iter()
                            .flat_map(|row| row[table_index].iter().copied())
                            .collect();
                        let values = engram.table.read_rows_batched(&ids)?;
                        let projection = profile::detail(profile::Detail::EngramProjection);
                        let flat: Vec<f32> = values.into_iter().flatten().collect();
                        let input = Tensor::from_vec(flat, (tokens.len(), 6144), &self.device)?;
                        leases.attention.batch.push(input.clone());
                        cache::require_bounded_loan(&input)?;
                        let kv =
                            bounded_prefill_producer(&self.device, engram_v2_enabled(), || {
                                engram.kv.forward_prefill_matrix(&input)
                            })?;
                        leases.attention.batch.push(kv.clone());
                        cache::require_bounded_loan(&kv)?;
                        let kv = kv.reshape((tokens.len(), 5, 5120))?;
                        drop(projection);
                        profile::finish(&self.device, stamp)?;
                        Some(kv)
                    } else {
                        None
                    }
                } else {
                    None
                };
                for r in 0..rows.len() {
                    let row = &mut rows[r];
                    let pos = base + r;
                    if let Some(engram) = &layer.engram {
                        let stamp = profile::start(&self.device, Region::Engram)?;
                        let table_index = usize::from(l == 14);
                        let kv = if let Some(kv) = &batched_engram {
                            kv.narrow(0, r, 1)?.reshape((5, 5120))?
                        } else {
                            let values = match &mut engram_rows {
                                Some(rows) => std::mem::take(&mut rows[table_index][r]),
                                None => engram.table.read_rows(&hash.rows[r][table_index])?,
                            };
                            let projection = profile::detail(profile::Detail::EngramProjection);
                            let flat: Vec<f32> = values.into_iter().flatten().collect();
                            let input = Tensor::from_vec(flat, (1, 6144), &self.device)?;
                            let kv = engram.kv.forward(&input)?.reshape((5, 5120))?;
                            drop(projection);
                            kv
                        };
                        row.set_residual(math::engram_add(
                            &row.residual,
                            &kv,
                            &engram.qnorm,
                            &engram.knorm,
                            RMS_EPS,
                        )?)?;
                        profile::finish(&self.device, stamp)?;
                    }
                    let stamp = profile::start(&self.device, Region::AttentionPrepare)?;
                    let attn_split = retain_tile_hc(layer.attn_hc.split(&row.residual)?)?;
                    let x = math::hc_collapse(&row.residual, &row.previous)?;
                    let x = math::rms_norm(&x, &layer.attn_norm, RMS_EPS)?.reshape((1, 5120))?;
                    profile::finish(&self.device, stamp)?;
                    if phased {
                        // Pin each row before preparing the next. Previous expert
                        // interval remains owned until the normal router readback.
                        leases.attention.splits.push(attn_split);
                        leases.attention.inputs.push(cache::retain_bounded(x)?);
                        observe_tile_owners(rows, leases, plan)?;
                        continue;
                    }
                    let stamp = profile::start(&self.device, Region::Attention)?;
                    let out = if tokens.len() == 1 {
                        layer
                            .attention
                            .forward(&x, l, pos, candidate, &mut row.selection)?
                    } else {
                        layer
                            .attention
                            .forward_tiled(&x, l, pos, candidate, &mut row.selection)?
                    };
                    row.selection.retain_bounded()?;
                    profile::finish(&self.device, stamp)?;
                    let stamp = profile::start(&self.device, Region::AttentionPost)?;
                    row.set_residual(math::hc_expand(&out, &row.residual, &attn_split)?)?;
                    profile::finish(&self.device, stamp)?;
                    let stamp = profile::start(&self.device, Region::FfnPrepare)?;
                    row.set_ffn(layer.ffn_hc.split(&row.residual)?)?;
                    let x = math::hc_collapse(&row.residual, attn_split.pre())?;
                    row.set_input(
                        math::rms_norm(&x, &layer.ffn_norm, RMS_EPS)?.reshape((1, 5120))?,
                    )?;
                    profile::finish(&self.device, stamp)?;
                    drop(attn_split); // Active-row carrier, no longer tile-retained.
                    observe_tile_owners(rows, leases, plan)?;
                }
                if phased {
                    let a = &mut leases.attention;
                    let joined = if attention_v2_enabled() || engram_v2_enabled() {
                        cache::cat_rows(&a.inputs, &mut a.batch)?
                    } else {
                        Tensor::cat(&a.inputs, 0)?
                    };
                    let x = a.pin(joined)?;
                    let bounded = attention_v2_enabled() || engram_v2_enabled();
                    let qa = a.pin(bounded_prefill_producer(&self.device, bounded, || {
                        layer.attention.prepare_qa(&a.carriers[x])
                    })?)?;
                    let kv = a.pin(bounded_prefill_producer(&self.device, bounded, || {
                        layer.attention.prepare_kv(&a.carriers[x])
                    })?)?;
                    let q = a.pin(bounded_prefill_producer(&self.device, bounded, || {
                        layer.attention.prepare_q(&a.carriers[qa])
                    })?)?;
                    let v2 = attention_v2_enabled();
                    let scores = if v2 {
                        let a = &mut leases.attention;
                        bounded_prefill_producer(&self.device, v2, || {
                            layer.attention.prepare_index_tile(
                                &a.carriers[x],
                                &a.carriers[qa],
                                l,
                                base,
                                candidate,
                                &mut a.index_pages,
                                &mut a.batch_cache,
                                &mut a.batch,
                            )
                        })?
                    } else {
                        None
                    };
                    observe_tile_owners(rows, leases, plan)?;
                    // The Coder projects every row's heads in one output-A
                    // dispatch after the row-ordered attention loop.
                    let batch_heads = self.coder && !v2 && !engram_v2_enabled();
                    if batch_heads && tile_attention_enabled(&self.device) {
                        let a = &mut leases.attention;
                        let mut selections = rows
                            .iter_mut()
                            .map(|r| &mut r.selection)
                            .collect::<Vec<_>>();
                        let heads = bounded_prefill_producer(&self.device, true, || {
                            layer.attention.attend_tile(
                                &a.carriers[x],
                                &a.carriers[qa],
                                &a.carriers[kv],
                                &a.carriers[q],
                                l,
                                base,
                                candidate,
                                &mut selections,
                                &mut tile_selection,
                                &mut a.batch,
                            )
                        })?;
                        a.lows.push(cache::retain_bounded(heads)?);
                        observe_tile_owners(rows, leases, plan)?;
                    }
                    for r in 0..rows.len() {
                        let a = &mut leases.attention;
                        if batch_heads && tile_attention_enabled(&self.device) {
                            break;
                        }
                        if batch_heads {
                            let heads = layer.attention.attend_heads(
                                &a.carriers[x].narrow(0, r, 1)?,
                                &a.carriers[qa].narrow(0, r, 1)?,
                                &a.carriers[kv].narrow(0, r, 1)?,
                                &a.carriers[q].narrow(0, r, 1)?,
                                l,
                                base + r,
                                candidate,
                                &mut rows[r].selection,
                                None,
                            )?;
                            a.lows.push(cache::retain_bounded(heads)?);
                            rows[r].selection.retain_bounded()?;
                            observe_tile_owners(rows, leases, plan)?;
                            continue;
                        }
                        let score = scores.as_ref().map(|s| s.narrow(0, r, 1)).transpose()?;
                        let low = if v2 {
                            layer.attention.attend_published(
                                &a.carriers[x].narrow(0, r, 1)?,
                                &a.carriers[qa].narrow(0, r, 1)?,
                                &a.carriers[kv].narrow(0, r, 1)?,
                                &a.carriers[q].narrow(0, r, 1)?,
                                l,
                                base + r,
                                candidate,
                                &mut rows[r].selection,
                                score.as_ref(),
                            )?
                        } else {
                            layer.attention.attend_prepared(
                                &a.carriers[x].narrow(0, r, 1)?,
                                &a.carriers[qa].narrow(0, r, 1)?,
                                &a.carriers[kv].narrow(0, r, 1)?,
                                &a.carriers[q].narrow(0, r, 1)?,
                                l,
                                base + r,
                                candidate,
                                &mut rows[r].selection,
                                true,
                            )?
                        };
                        a.lows.push(cache::retain_bounded(low.reshape((1, 8192))?)?);
                        rows[r].selection.retain_bounded()?;
                        observe_tile_owners(rows, leases, plan)?;
                    }
                    let a = &mut leases.attention;
                    let low = if batch_heads {
                        let heads = a.pin(Tensor::cat(&a.lows, 0)?)?;
                        let low = match layer
                            .attention
                            .project_heads(&a.carriers[heads], rows.len())?
                        {
                            Some(low) => low,
                            None => {
                                let all = &a.carriers[heads];
                                let lows = (0..rows.len())
                                    .map(|t| {
                                        layer.attention.project_heads_row(&all.narrow(
                                            0,
                                            t * 8,
                                            8,
                                        )?)
                                    })
                                    .collect::<Result<Vec<_>>>()?;
                                Tensor::cat(&lows, 0)?
                            }
                        };
                        a.pin(low)?
                    } else {
                        let joined = if attention_v2_enabled() || engram_v2_enabled() {
                            cache::cat_rows(&a.lows, &mut a.batch)?
                        } else {
                            Tensor::cat(&a.lows, 0)?
                        };
                        a.pin(joined)?
                    };
                    let output = a.pin(bounded_prefill_producer(
                        &self.device,
                        attention_v2_enabled() || engram_v2_enabled(),
                        || layer.attention.project_output(&a.carriers[low]),
                    )?)?;
                    for (r, row) in rows.iter_mut().enumerate() {
                        let split = &leases.attention.splits[r];
                        let out = leases.attention.carriers[output]
                            .narrow(0, r, 1)?
                            .reshape(5120)?;
                        row.set_residual(math::hc_expand(&out, &row.residual, split)?)?;
                        row.set_ffn(layer.ffn_hc.split(&row.residual)?)?;
                        // FFN uses this row's attention pre, not previous.
                        let x = math::hc_collapse(&row.residual, split.pre())?;
                        row.set_input(
                            math::rms_norm(&x, &layer.ffn_norm, RMS_EPS)?.reshape((1, 5120))?,
                        )?;
                    }
                    observe_tile_owners(rows, leases, plan)?;
                }
                layer.moe_tile(rows, l, &self.device, experts, leases, grouped_iq1, plan)?;
            }
            let end = base + tokens.len();
            candidate.history = hash.next_history;
            candidate.position = end;
        }
        if logits {
            let row = rows.last().context("missing Maya tile output row")?;
            let stamp = profile::start(&self.device, Region::OutputHead)?;
            let x = math::hc_collapse(&row.residual, &row.previous)?;
            let x = math::rms_norm(&x, &self.output_norm, RMS_EPS)?.reshape((1, 5120))?;
            let out = self.output.forward_v41_decode(&x, false)?.reshape(129280)?;
            profile::finish(&self.device, stamp)?;
            Ok(out)
        } else {
            Ok(Tensor::zeros(1, DType::F32, &self.device)?)
        }
    }
}

fn embedding_row(embedding: &RawTensor, token: usize, width: usize) -> Result<Tensor> {
    match embedding.dtype() {
        DeepSeek4DType::Q5K => Ok(ops::embedding_q5(embedding.bytes(), token, width)?),
        DeepSeek4DType::Q8_0 => Ok(ops::embedding(embedding.bytes(), token, width)?),
        other => anyhow::bail!("unsupported DeepSeek 4.1 token_embd.weight dtype {other:?}"),
    }
}

#[cfg(test)]
fn initial_residual(bytes: &Tensor, token: usize, width: usize) -> Result<Tensor> {
    // ds4.c:42388-42395 repeats the F32 Q8 embedding without a BF16 round.
    let embedding = ops::embedding(bytes, token, width)?;
    Ok(embedding.broadcast_as((4, width))?.contiguous()?)
}

fn initial_pre(device: &Device) -> Result<Tensor> {
    Ok(Tensor::new(&[1.0f32, 0.0, 0.0, 0.0], device)?)
}

/// Non-blocking Metal command buffer commit so queued GPU kernels start
/// immediately while the CPU encodes subsequent layers or awaits host I/O.
pub(super) fn flush_gpu_pipeline(device: &Device) {
    #[cfg(target_os = "macos")]
    if !super::profiling::region_profiling_enabled()
        && let Ok(metal) = device.as_metal_device()
    {
        candle_metal_kernels::metal::arm_command_buffer_commit();
        let _ = metal.command_encoder();
    }
    #[cfg(not(target_os = "macos"))]
    let _ = device;
}

/// Commit the active Metal command buffer (if non-empty) and return a handle to
/// that committed command buffer so callers can wait specifically on it while
/// newer command buffers run concurrently on the FIFO Metal queue.
#[cfg(target_os = "macos")]
fn commit_and_capture_gpu_pipeline(
    device: &Device,
) -> Option<candle_metal_kernels::metal::CommandBuffer> {
    let metal = device.as_metal_device().ok()?;
    candle_metal_kernels::metal::arm_command_buffer_capture();
    let _ = metal.command_encoder();
    candle_metal_kernels::metal::take_captured_command_buffer()
}

/// Stage `len` contiguous `f32` elements from a Metal tensor into a host-visible
/// `StorageModeShared` buffer (via a tiny blit if private), then commit and
/// capture that specific command buffer so later work can execute on the GPU
/// concurrently while the host waits only on this command buffer.
#[cfg(target_os = "macos")]
fn stage_f32_and_capture_cb(
    tensor: &Tensor,
    staging: &Arc<candle_metal_kernels::metal::Buffer>,
    len: usize,
) -> Result<Option<(candle_metal_kernels::metal::CommandBuffer, bool)>> {
    if tensor.dtype() != candle_core::DType::F32
        || !tensor.is_contiguous()
        || tensor.elem_count() != len
    {
        return Ok(None);
    }
    let byte_len = len
        .checked_mul(std::mem::size_of::<f32>())
        .context("router staging size overflow")?;
    let (storage, layout) = tensor.storage_and_layout();
    let candle_core::Storage::Metal(ms) = &*storage else {
        return Ok(None);
    };
    let buf = ms.buffer();
    let byte_off = layout
        .start_offset()
        .checked_mul(std::mem::size_of::<f32>())
        .context("router staging offset overflow")?;
    if byte_off
        .checked_add(byte_len)
        .is_none_or(|end| end > buf.length())
    {
        return Ok(None);
    }
    let use_direct = buf.is_shared() && !buf.contents().is_null();
    if !use_direct {
        if staging.length() < byte_len || staging.contents().is_null() {
            return Ok(None);
        }
        let mut blit = tensor.device().as_metal_device()?.blit_command_encoder()?;
        blit.set_label("dinf-v41-router-readback");
        blit.copy_from_buffer(buf, byte_off, staging, 0, byte_len);
    }
    drop(storage);
    let Some(cb) = commit_and_capture_gpu_pipeline(tensor.device()) else {
        return Ok(None);
    };
    Ok(Some((cb, use_direct)))
}

/// Wait only on `cb` (leaving later committed command buffers executing on the
/// GPU) and copy `len` `f32` values from either `tensor` (when `use_direct`) or
/// `staging`.
#[cfg(target_os = "macos")]
fn finish_staged_f32_readback(
    tensor: &Tensor,
    staging: &Arc<candle_metal_kernels::metal::Buffer>,
    cb: &candle_metal_kernels::metal::CommandBuffer,
    use_direct: bool,
    len: usize,
) -> Result<Vec<f32>> {
    let byte_len = len * std::mem::size_of::<f32>();
    candle_metal_kernels::metal::wait_command_buffer(cb)
        .context("wait for Metal router command buffer")?;
    let mut out = vec![0.0f32; len];
    if use_direct {
        let (storage, layout) = tensor.storage_and_layout();
        let candle_core::Storage::Metal(ms) = &*storage else {
            anyhow::bail!("router tensor left Metal storage");
        };
        let byte_off = layout.start_offset() * std::mem::size_of::<f32>();
        // SAFETY: `cb` completed, `ms.buffer()` is StorageModeShared, and bounds
        // were checked before committing `cb`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                ms.buffer().contents().add(byte_off),
                out.as_mut_ptr().cast::<u8>(),
                byte_len,
            );
        }
    } else {
        // SAFETY: `cb` completed the blit into `staging` (StorageModeShared),
        // and `staging.length() >= byte_len` was checked before blitting.
        unsafe {
            std::ptr::copy_nonoverlapping(
                staging.contents(),
                out.as_mut_ptr().cast::<u8>(),
                byte_len,
            );
        }
    }
    Ok(out)
}

fn swiglu(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    #[cfg(target_os = "macos")]
    if let Some(out) = route_combine::swiglu(gate, up, false)? {
        return Ok(out);
    }
    let gate = gate.clamp(f64::NEG_INFINITY, 10.0)?;
    let up = up.clamp(-10.0, 10.0)?;
    Ok(candle_nn::ops::silu(&gate)?.mul(&up)?)
}

fn swiglu_shared_bf16(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    #[cfg(target_os = "macos")]
    if let Some(out) = route_combine::swiglu(gate, up, true)? {
        return Ok(out);
    }
    let gate = math::bf16(gate)?;
    let up = math::bf16(up)?;
    Ok(math::bf16(&swiglu(&gate, &up)?)?)
}

impl Layer {
    // Cache and lease borrows have distinct roles at the router readback fence.
    #[allow(clippy::too_many_arguments)]
    fn moe(
        &self,
        x: &Tensor,
        layer: usize,
        device: &Device,
        cache: &mut ExpertCache,
        leases: &mut MoeLeases,
        grouped_iq1: bool,
        bounded_tile: bool,
    ) -> Result<Tensor> {
        // On Metal single-token decode, write router logits straight into the
        // layer's shared staging buffer (or blit if non-F32) and commit that
        // command buffer, immediately submit the independent shared-expert FFN
        // behind it, and wait ONLY on the earlier router command buffer. That
        // overlaps CPU router_top6 + expert cache prepare with shared-expert GPU
        // execution and avoids blit encoders for F32 routers.
        #[cfg(target_os = "macos")]
        if !bounded_tile
            && device.is_metal()
            && !profile::is_enabled()
            && let Some(staging) = &self.router_staging
        {
            let stamp = profile::start_unfenced(Region::RouterProjectionEnqueue);
            let direct_staged = self
                .router
                .dense_weights()
                .map(|w| math::router_f32_mv_to_shared(x, w, staging))
                .transpose()?
                .unwrap_or(false);
            let fallback_logits = if direct_staged {
                None
            } else {
                Some(self.router.forward(x)?)
            };
            super::profiling::mark_region(device, "router");
            profile::finish_unfenced(stamp);

            let captured = if direct_staged {
                commit_and_capture_gpu_pipeline(device).map(|cb| (cb, false))
            } else if let Some(logits) = &fallback_logits {
                stage_f32_and_capture_cb(logits, staging, self.bias.len())?
            } else {
                None
            };
            if let Some((router_cb, use_direct)) = captured {
                let mid = match Linear::forward_v41_pair_swiglu_bf16(
                    &self.shared_gate,
                    &self.shared_up,
                    x,
                )? {
                    Some(mid) => mid,
                    None => {
                        let gate = self.shared_gate.forward(x)?;
                        let up = self.shared_up.forward(x)?;
                        swiglu_shared_bf16(&gate, &up)?
                    }
                };
                let shared = self.shared_down.forward_v41_decode(&mid, true)?;
                super::profiling::mark_region(device, "shared_ffn");
                flush_gpu_pipeline(device);

                let stamp = profile::start_unfenced(Region::RouterReadbackTop6);
                let readback = profile::detail(profile::Detail::RouterReadback);
                let values = if let Some(logits) = &fallback_logits {
                    finish_staged_f32_readback(
                        logits,
                        staging,
                        &router_cb,
                        use_direct,
                        self.bias.len(),
                    )?
                } else {
                    candle_metal_kernels::metal::wait_command_buffer(&router_cb)
                        .context("wait for Metal router command buffer")?;
                    let mut out = vec![0.0f32; self.bias.len()];
                    // SAFETY: `router_cb` completed `v41_router_f32_mv` directly
                    // into `staging` (StorageModeShared, bounds verified above).
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            staging.contents(),
                            out.as_mut_ptr().cast::<u8>(),
                            self.bias.len() * std::mem::size_of::<f32>(),
                        );
                    }
                    out
                };
                drop(readback);
                let top6 = profile::detail(profile::Detail::RouterTop6);
                let route = math::router_top6(&values, Some(&self.bias))?;
                drop(values);
                drop(top6);
                profile::finish_unfenced(stamp);

                let stamp = profile::start(device, Region::ExpertCachePrepare)?;
                // `router_cb` completed all prior layers' GPU work; old owners retire.
                *leases = MoeLeases::default();
                leases.selected = Some(cache.prepare(layer, &route.indices)?);
                leases.input = Some(x.clone());
                leases.shared_input = Some(mid);
                leases.shared_output = Some(shared.clone());
                profile::finish(device, stamp)?;

                let stamp = profile::start(device, Region::RoutedExperts)?;
                if (self.bias.len() == 192 || CODER_MODEL_ACTIVE.with(|v| v.get()) || grouped_iq1)
                    && let Some(out) = routed_v41_coder_add_bf16(leases, &route, &shared)?
                {
                    super::profiling::mark_region(device, "routed_ffn");
                    profile::finish(device, stamp)?;
                    return Ok(out);
                }
                let routed = routed_experts(leases, &route, grouped_iq1, false)?;
                super::profiling::mark_region(device, "routed_ffn");
                profile::finish(device, stamp)?;
                let stamp = profile::start(device, Region::FfnPost)?;
                let out = math::bf16(&routed.add(&shared)?)?.reshape(5120)?;
                profile::finish(device, stamp)?;
                return Ok(out);
            }
        }

        let stamp = profile::start_unfenced(Region::RouterProjectionEnqueue);
        let logits = self.router.forward(x)?;
        super::profiling::mark_region(device, "router");
        profile::finish_unfenced(stamp);

        let stamp = profile::start_unfenced(Region::RouterReadbackTop6);
        let readback = profile::detail(profile::Detail::RouterReadback);
        let values = logits.reshape(self.bias.len())?.to_vec1::<f32>()?;
        drop(readback);
        let top6 = profile::detail(profile::Detail::RouterTop6);
        let route = math::router_top6(&values, Some(&self.bias))?;
        drop(values);
        drop(top6);
        profile::finish_unfenced(stamp);
        let stamp = profile::start(device, Region::ExpertCachePrepare)?;
        // Successful readback completed preceding GPU work; old owners retire.
        *leases = MoeLeases::default();
        leases.selected = Some(cache.prepare(layer, &route.indices)?);
        leases.input = Some(if bounded_tile {
            cache::retain_bounded(x.clone())?
        } else {
            x.clone()
        }); // Pin before enqueue.
        profile::finish(device, stamp)?;
        let stamp = profile::start(device, Region::SharedExpert)?;
        let mid = match Linear::forward_v41_pair_swiglu_bf16(&self.shared_gate, &self.shared_up, x)?
        {
            Some(mid) => mid,
            None => {
                let gate = self.shared_gate.forward(x)?;
                let up = self.shared_up.forward(x)?;
                swiglu_shared_bf16(&gate, &up)?
            }
        };
        let shared = self.shared_down.forward_v41_decode(&mid, true)?;
        super::profiling::mark_region(device, "shared_ffn");
        flush_gpu_pipeline(device);
        profile::finish(device, stamp)?;
        let stamp = profile::start(device, Region::RoutedExperts)?;
        if !bounded_tile
            && (self.bias.len() == 192 || CODER_MODEL_ACTIVE.with(|v| v.get()) || grouped_iq1)
            && let Some(out) = routed_v41_coder_add_bf16(leases, &route, &shared)?
        {
            super::profiling::mark_region(device, "routed_ffn");
            profile::finish(device, stamp)?;
            return Ok(out);
        }
        let routed = routed_experts(leases, &route, grouped_iq1, bounded_tile)?;
        super::profiling::mark_region(device, "routed_ffn");
        profile::finish(device, stamp)?;
        let stamp = profile::start(device, Region::FfnPost)?;
        let out = math::bf16(&routed.add(&shared)?)?.reshape(5120)?;
        profile::finish(device, stamp)?;
        Ok(out)
    }

    fn shared_batch(&self, input: &Tensor) -> Result<Tensor> {
        let gate = self.shared_gate.forward_prefill_matrix(input)?;
        let up = self.shared_up.forward_prefill_matrix(input)?;
        let mid = swiglu_shared_bf16(&gate, &up)?;
        let down = self.shared_down.forward_prefill_matrix(&mid)?;
        cache::retain_bounded(math::bf16(&down)?)
    }

    #[cfg(target_os = "macos")]
    fn shared_batch_tile(&self, input: &Tensor) -> Result<Tensor> {
        if self.shared_down.dtype() == DeepSeek4DType::Q8_0
            && self.shared_down.in_dim().is_multiple_of(64)
            && let Some(mid_f16) = Linear::forward_prefill_pair_swiglu_bf16_f16out(
                &self.shared_gate,
                &self.shared_up,
                input,
            )?
            && let Some(down) = self.shared_down.forward_prefill_rows_bf16(&mid_f16)?
        {
            return cache::retain_bounded(down);
        }
        let mid = match Linear::forward_prefill_pair_swiglu_bf16(
            &self.shared_gate,
            &self.shared_up,
            input,
        )? {
            Some(mid) => mid,
            None => {
                let gate = self.shared_gate.forward_prefill_rows(input)?;
                let up = self.shared_up.forward_prefill_rows(input)?;
                swiglu_shared_bf16(&gate, &up)?
            }
        };
        let down = match self.shared_down.forward_prefill_rows_bf16(&mid)? {
            Some(down) => down,
            None => math::bf16(&self.shared_down.forward_prefill_rows(&mid)?)?,
        };
        cache::retain_bounded(down)
    }

    // Keep the caller's cache, leases, and tile plan explicit at this boundary.
    #[allow(clippy::too_many_arguments)]
    fn moe_tile(
        &self,
        rows: &mut [TileRow],
        layer: usize,
        device: &Device,
        cache: &mut ExpertCache,
        leases: &mut MoeLeases,
        grouped_iq1: bool,
        plan: profile::PrefillTilePlan,
    ) -> Result<()> {
        if rows.len() == 1 {
            let row = &mut rows[0];
            let out = self.moe(
                row.input.as_ref().context("missing Maya tile input")?,
                layer,
                device,
                cache,
                leases,
                grouped_iq1,
                true,
            )?;
            observe_tile_owners(rows, leases, plan)?;
            let stamp = profile::start(device, Region::FfnPost)?;
            rows[0].finish_ffn(&out)?;
            observe_tile_owners(rows, leases, plan)?;
            profile::finish(device, stamp)?;
            return Ok(());
        }
        observe_tile_owners(rows, leases, plan)?;
        let stamp = profile::start_unfenced(Region::RouterProjectionEnqueue);
        #[cfg(target_os = "macos")]
        let mut native_routes = None;
        // Retain projection inputs through router readback even without probes.
        let (_projected, joined) = if native_prefill_enabled() {
            let inputs = rows
                .iter()
                .map(|r| r.input.as_ref().context("missing native router input"))
                .collect::<Result<Vec<_>>>()?;
            let input = leases.routed_post.pin(Tensor::cat(&inputs, 0)?)?;
            let joined = leases
                .routed_post
                .pin(self.router.forward_prefill_matrix(&input)?)?;
            (Vec::new(), joined)
        } else {
            let projected = rows
                .iter()
                .map(|row| {
                    self.router
                        .forward(row.input.as_ref().context("missing Maya tile input")?)
                })
                .collect::<Result<Vec<_>>>()?;
            let joined = Tensor::cat(&projected, 0)?;
            (projected, joined)
        };
        profile::finish_unfenced(stamp);
        let stamp = profile::start_unfenced(Region::RouterReadbackTop6);
        let readback = profile::detail(profile::Detail::RouterReadback);
        let routes = {
            #[cfg(target_os = "macos")]
            if native_prefill_enabled() {
                let routed = prefill_mm::route(&joined, &self.bias)?;
                for tensor in routed.tensors() {
                    leases.routed_post.pin(tensor.clone())?;
                }
                let validated = routed.validate()?;
                let routes = validated.selections().to_vec();
                native_routes = Some(validated);
                routes
            } else {
                tile_routes(
                    &joined.flatten_all()?.to_vec1::<f32>()?,
                    &self.bias,
                    rows.len(),
                )?
            }
            #[cfg(not(target_os = "macos"))]
            {
                tile_routes(
                    &joined.flatten_all()?.to_vec1::<f32>()?,
                    &self.bias,
                    rows.len(),
                )?
            }
        };
        drop(readback);
        let top6 = profile::detail(profile::Detail::RouterTop6);
        drop(top6);
        profile::finish_unfenced(stamp);
        let stamp = profile::start(device, Region::ExpertCachePrepare)?;
        // Only this successful batched readback retires the preceding interval.
        // One lease covers the <=6*T union; no expert/cache budget changes.
        *leases = MoeLeases::default();
        leases.selected = Some(cache.prepare(layer, &route_union(&routes))?);
        leases.retain_tile_inputs(rows)?;
        observe_tile_owners(rows, leases, plan)?;
        profile::finish(device, stamp)?;
        if batched_shared_enabled() || native_prefill_enabled() {
            let stamp = profile::start(device, Region::SharedExpert)?;
            // Pin the pooled carrier BEFORE enqueue: projection failures still
            // leave this owner alive through the existing outer error fence.
            leases.shared_input =
                Some(cache::retain_bounded(Tensor::cat(&leases.tile_inputs, 0)?)?);
            leases.shared_output = Some(self.shared_batch(leases.shared_input.as_ref().unwrap())?);
            profile::finish(device, stamp)?;
            observe_tile_owners(rows, leases, plan)?;
        }
        #[cfg(target_os = "macos")]
        if let Some(routed) = native_routes {
            for tensor in routed.tensors() {
                leases.routed_post.pin(tensor.clone())?;
            }
            return self.moe_native(rows, &routed, leases, device, plan);
        }
        #[cfg(target_os = "macos")]
        {
            if packet_policy(rows.len(), grouped_iq1) {
                let packet_plan =
                    iq1_packets::Plan::new(&routes.iter().map(|r| r.indices).collect::<Vec<_>>())?;
                ensure!(
                    device.is_metal() && leases.shared_input.is_some(),
                    "packet policy requires native shared input"
                );
                #[cfg(test)]
                ensure!(
                    !ROUTED_POST_BATCH.with(|v| v.get()),
                    "packet and routed-post must not overlap"
                );
                self.moe_packet(rows, &routes, &packet_plan, leases, device, plan)?;
                return Ok(());
            }
        }
        if coder_routed_batch_enabled() {
            return self.moe_coder_batch(rows, &routes, leases, plan);
        }
        for r in 0..rows.len() {
            let route = &routes[r];
            let x = &leases.tile_inputs[r];
            let shared = if let Some(output) = &leases.shared_output {
                output.narrow(0, r, 1)?
            } else {
                let stamp = profile::start(device, Region::SharedExpert)?;
                let gate = math::bf16(&self.shared_gate.forward(x)?)?;
                let up = math::bf16(&self.shared_up.forward(x)?)?;
                let mid = math::bf16(&swiglu(&gate, &up)?)?;
                let shared = math::bf16(&self.shared_down.forward(&mid)?)?;
                profile::finish(device, stamp)?;
                shared
            };
            let stamp = profile::start(device, Region::RoutedExperts)?;
            let routed = routed_with_owners(
                x,
                leases.selected.as_ref().unwrap(),
                &mut leases.tile_gate_up[r],
                route,
                grouped_iq1,
                true,
                &mut leases.routed_post,
            )?;
            profile::finish(device, stamp)?;
            observe_tile_owners(rows, leases, plan)?;
            let stamp = profile::start(device, Region::FfnPost)?;
            let out = math::bf16(&routed.add(&shared)?)?.reshape(5120)?;
            rows[r].finish_ffn(&out)?;
            observe_tile_owners(rows, leases, plan)?;
            profile::finish(device, stamp)?;
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    fn route_coder_tile(&self, x: &Tensor) -> Result<Vec<math::RouterSelection>> {
        let t = x.dim(0)?;
        // Router scores choose experts; keep a tile-size-invariant reduction.
        let logits = if let Some(w) = self.router.dense_weights() {
            math::dense_rows(x, w)?
        } else {
            self.router.forward_decode_rows(x)?
        };
        super::profiling::mark_region(x.device(), "tile_router");
        if let Some(routes) = prefill_mm::route_compact(&logits, &self.bias)? {
            return Ok(routes);
        }
        tile_routes(&logits.flatten_all()?.to_vec1::<f32>()?, &self.bias, t)
    }

    /// Coder MoE for ragged decode batches (`2 <= B <= 8`): weight-reusing dense
    /// router, fused weight-reusing shared expert, weight-reusing batched IQ
    /// routed experts, and one ordered BF16 combine.
    #[cfg(target_os = "macos")]
    fn moe_coder_decode_batch(
        &self,
        x: &Tensor,
        layer: usize,
        cache: &mut ExpertCache,
        leases: &mut MoeLeases,
    ) -> Result<Tensor> {
        let t = x.dim(0)?;
        let logits = if let Some(w) = self.router.dense_weights() {
            math::dense_rows(x, w)?
        } else {
            self.router.forward_decode_rows(x)?
        };
        super::profiling::mark_region(x.device(), "b_router");
        let routes = tile_routes(&logits.flatten_all()?.to_vec1::<f32>()?, &self.bias, t)?;
        *leases = MoeLeases::default();
        leases.selected = Some(cache.prepare(layer, &route_union(&routes))?);
        leases.shared_input = Some(x.clone());

        let shared = if t >= 5 && self.shared_gate.dtype() != DeepSeek4DType::Q8_0 {
            let gate = self.shared_gate.forward_prefill_rows(x)?;
            let up = self.shared_up.forward_prefill_rows(x)?;
            let mid = swiglu_shared_bf16(&gate, &up)?;
            math::bf16(&self.shared_down.forward_prefill_rows(&mid)?)?
        } else {
            let mid = match Linear::forward_v41_pair_swiglu_bf16(
                &self.shared_gate,
                &self.shared_up,
                x,
            )? {
                Some(mid) => mid,
                None => {
                    let gate = self.shared_gate.forward_v41_decode(x, false)?;
                    let up = self.shared_up.forward_v41_decode(x, false)?;
                    swiglu_shared_bf16(&gate, &up)?
                }
            };
            self.shared_down.forward_v41_decode(&mid, true)?
        };
        super::profiling::mark_region(x.device(), "b_shared");
        flush_gpu_pipeline(x.device());
        leases.shared_output = Some(shared.clone());

        let num_experts = self.bias.len();
        let mut groups: Vec<Vec<(usize, usize)>> = vec![Vec::new(); num_experts];
        for (token, route) in routes.iter().enumerate() {
            let mut seen = [false; 384];
            for (slot, &id) in route.indices.iter().enumerate() {
                ensure!(id < num_experts && !seen[id], "invalid V4.1 expert route");
                seen[id] = true;
                groups[id].push((token, slot));
            }
        }
        let batched = {
            let selected = leases.selected.as_ref().context("V4.1 selected experts")?;
            let mut pairs = Vec::with_capacity(6 * t);
            let mut down_mats = Vec::with_capacity(6 * t);
            let mut tok_vecs = Vec::with_capacity(6 * t);
            let mut counts = Vec::with_capacity(6 * t);
            for (id, group) in groups.iter().enumerate().filter(|(_, g)| !g.is_empty()) {
                let expert = selected.get(id).context("missing Coder expert")?;
                pairs.push((expert.gate(), expert.up()));
                down_mats.push(expert.down());
                tok_vecs.push(group.iter().map(|&(tok, _)| tok as u32).collect::<Vec<_>>());
                counts.push(group.len() as u32);
            }
            let tok_slices = tok_vecs.iter().map(Vec::as_slice).collect::<Vec<_>>();
            if let Some(gu) =
                Linear::forward_v41_batch_experts_gate_up_swiglu(x, &pairs, &tok_slices)?
            {
                Linear::forward_v41_batch_experts_down(&gu, &down_mats, &counts)?
            } else {
                None
            }
        };
        let down = if let Some(d) = batched {
            d
        } else if let Some(d) = Self::coder_experts_tiled(&groups, leases)? {
            d
        } else {
            let selected = leases.selected.as_ref().context("V4.1 selected experts")?;
            let mut down_rows = Vec::with_capacity(6 * t);
            for (id, group) in groups.iter().enumerate().filter(|(_, g)| !g.is_empty()) {
                let expert = selected.get(id).context("missing V4.1 expert")?;
                for &(token, _) in group {
                    let row = x.narrow(0, token, 1)?;
                    let mid = swiglu(&expert.gate().forward(&row)?, &expert.up().forward(&row)?)?;
                    down_rows.push(expert.down().forward(&mid)?);
                }
            }
            Tensor::cat(&down_rows, 0)?
        };
        let mut map = vec![0u32; 6 * t];
        let mut offset = 0;
        for group in groups.iter().filter(|g| !g.is_empty()) {
            for (r, &(token, slot)) in group.iter().enumerate() {
                map[6 * token + slot] = (offset + r) as u32;
            }
            offset += group.len();
        }
        let weights = routes.iter().flat_map(|r| r.weights).collect::<Vec<_>>();
        let out = route_combine::ordered_rows_add_bf16(&down, &map, &weights, &shared)?;
        super::profiling::mark_region(x.device(), "b_routed");
        Ok(out)
    }

    // Group only inputs that name the same packed Coder expert. Each projection
    // keeps its scalar sum order; each token keeps its original six route slots.
    // All carriers and packed weights survive the next readback or error fence.
    fn moe_coder_batch(
        &self,
        rows: &mut [TileRow],
        routes: &[math::RouterSelection],
        leases: &mut MoeLeases,
        plan: profile::PrefillTilePlan,
    ) -> Result<()> {
        ensure!(
            (2..=profile::MAX_PREFILL_TILE).contains(&rows.len()) && rows.len() == routes.len(),
            "invalid Coder expert batch"
        );
        let num_experts = self.bias.len();
        let mut groups: Vec<Vec<(usize, usize)>> = vec![Vec::new(); num_experts];
        for (t, route) in routes.iter().enumerate() {
            let mut seen = [false; 384];
            for (slot, &id) in route.indices.iter().enumerate() {
                ensure!(id < num_experts && !seen[id], "invalid Coder expert route");
                seen[id] = true;
                groups[id].push((t, slot));
            }
        }
        let mut downs: Vec<[Option<Tensor>; 6]> = (0..rows.len())
            .map(|_| std::array::from_fn(|_| None))
            .collect();
        let tiled = Self::coder_experts_tiled(&groups, leases)?;
        if let Some(down) = &tiled {
            let mut offset = 0;
            for group in groups.iter().filter(|v| !v.is_empty()) {
                for (r, &(t, slot)) in group.iter().enumerate() {
                    downs[t][slot] = Some(down.narrow(0, offset + r, 1)?);
                }
                offset += group.len();
            }
        }
        let selected = leases.selected.as_ref().context("Coder selected experts")?;
        for (id, group) in groups
            .iter()
            .enumerate()
            .filter(|(_, v)| tiled.is_none() && !v.is_empty())
        {
            let expert = selected.get(id).context("missing Coder expert")?;
            let inputs = group
                .iter()
                .map(|&(t, _)| &leases.tile_inputs[t])
                .collect::<Vec<_>>();
            let input = leases.routed_post.pin(Tensor::cat(&inputs, 0)?)?;
            let gate = leases
                .routed_post
                .pin(expert.gate().forward_prefill_rows(&input)?)?;
            let up = leases
                .routed_post
                .pin(expert.up().forward_prefill_rows(&input)?)?;
            let mid = leases.routed_post.pin(swiglu(&gate, &up)?)?;
            let down = leases
                .routed_post
                .pin(expert.down().forward_prefill_rows(&mid)?)?;
            for (r, &(t, slot)) in group.iter().enumerate() {
                downs[t][slot] = Some(down.narrow(0, r, 1)?);
            }
        }
        for (t, (row, parts)) in rows.iter_mut().zip(downs).enumerate() {
            let parts = parts.map(|v| v.expect("all six Coder expert slots"));
            let routed = route_combine::ordered(&parts, &routes[t].weights)?;
            let shared = leases
                .shared_output
                .as_ref()
                .context("Coder shared output")?
                .narrow(0, t, 1)?;
            let out = math::bf16(&routed.add(&shared)?)?.reshape(5120)?;
            row.finish_ffn(&out)?;
        }
        observe_tile_owners(rows, leases, plan)
    }

    /// Every routed expert of a Coder tile in three dispatches (gate, up,
    /// down). Returns down rows grouped by expert in ID order, or `None` when
    /// the tiled kernels are unavailable; nothing is enqueued in that case.
    fn coder_experts_tiled(
        groups: &[Vec<(usize, usize)>],
        leases: &mut MoeLeases,
    ) -> Result<Option<Tensor>> {
        let Some(input) = leases.shared_input.clone() else {
            return Ok(None);
        };
        Self::coder_experts_tiled_for_input(&input, groups, leases, true)
    }

    fn coder_experts_tiled_for_input(
        input: &Tensor,
        groups: &[Vec<(usize, usize)>],
        leases: &mut MoeLeases,
        pin_intermediates: bool,
    ) -> Result<Option<Tensor>> {
        let selected = leases.selected.as_ref().context("Coder selected experts")?;
        let mut experts = Vec::new();
        let mut token_rows = Vec::new();
        let mut mid_rows = Vec::new();
        let mut offset = 0u32;
        for (id, group) in groups.iter().enumerate().filter(|(_, v)| !v.is_empty()) {
            experts.push(selected.get(id).context("missing Coder expert")?.clone());
            token_rows.push(group.iter().map(|&(t, _)| t as u32).collect::<Vec<_>>());
            mid_rows.push((offset..offset + group.len() as u32).collect::<Vec<_>>());
            offset += group.len() as u32;
        }
        let gates = experts.iter().map(|e| e.gate()).collect::<Vec<_>>();
        let ups = experts.iter().map(|e| e.up()).collect::<Vec<_>>();
        let downs = experts.iter().map(|e| e.down()).collect::<Vec<_>>();
        // Check all three before enqueueing any of them.
        let uniform = |m: &[&Linear]| {
            m.iter().all(|x| {
                x.dtype() == m[0].dtype()
                    && x.in_dim() == m[0].in_dim()
                    && x.out_dim() == m[0].out_dim()
            })
        };
        if !(uniform(&gates) && uniform(&ups) && uniform(&downs)) {
            return Ok(None);
        }
        if let Some(down) = Linear::forward_experts_prefill_q2k_mlp(
            &gates,
            &ups,
            &downs,
            &token_rows,
            input,
            !pin_intermediates,
        )? {
            return if pin_intermediates {
                Ok(Some(leases.routed_post.pin(down)?))
            } else {
                Ok(Some(down))
            };
        }
        let mid = if let Some(mid) =
            Linear::forward_experts_prefill_gu_swiglu(&gates, &ups, &token_rows, input)?
        {
            mid
        } else {
            let Some(gate) = Linear::forward_experts_prefill(&gates, &token_rows, input)? else {
                return Ok(None);
            };
            let gate = if pin_intermediates {
                leases.routed_post.pin(gate)?
            } else {
                gate
            };
            let up = Linear::forward_experts_prefill(&ups, &token_rows, input)?
                .context("Coder tiled up projection unavailable after gate")?;
            let up = if pin_intermediates {
                leases.routed_post.pin(up)?
            } else {
                up
            };
            let mid = swiglu(&gate, &up)?;
            drop((gate, up));
            mid
        };
        let mid = if pin_intermediates {
            leases.routed_post.pin(mid)?
        } else {
            mid
        };
        let down = Linear::forward_experts_prefill(&downs, &mid_rows, &mid)?
            .context("Coder tiled down projection unavailable after gate")?;
        drop(mid);
        if pin_intermediates {
            Ok(Some(leases.routed_post.pin(down)?))
        } else {
            Ok(Some(down))
        }
    }

    #[cfg(target_os = "macos")]
    fn moe_native(
        &self,
        rows: &mut [TileRow],
        routes: &prefill_mm::ValidatedRoutes,
        leases: &mut MoeLeases,
        device: &Device,
        plan: profile::PrefillTilePlan,
    ) -> Result<()> {
        let selected = leases.selected.as_ref().context("native selected leases")?;
        let select = |expert, kind| -> Result<&Linear> {
            let e = selected
                .get(expert)
                .context("native missing selected expert")?;
            Ok(match kind {
                0 => e.gate(),
                1 => e.up(),
                2 => e.down(),
                _ => unreachable!(),
            })
        };
        let gate = leases.routed_post.pin(prefill_mm::indexed(
            leases
                .shared_input
                .as_ref()
                .context("native shared input")?,
            routes,
            false,
            select,
        )?)?;
        let activation = packet_swiglu(&gate, rows.len(), &mut leases.routed_post)?;
        let down =
            leases
                .routed_post
                .pin(prefill_mm::indexed(&activation, routes, true, select)?)?;
        let combined = leases
            .routed_post
            .pin(prefill_mm::combine(&down, routes.tensors()[0])?)?;
        for (t, row) in rows.iter_mut().enumerate() {
            let shared = leases
                .shared_output
                .as_ref()
                .context("native shared output")?
                .narrow(0, t, 1)?;
            let out = math::bf16(&combined.narrow(0, t, 1)?.add(&shared)?)?.reshape(5120)?;
            row.finish_ffn(&out)?;
        }
        observe_tile_owners(rows, leases, plan)?;
        let _ = device;
        Ok(())
    }

    #[cfg(target_os = "macos")]
    fn moe_packet(
        &self,
        rows: &mut [TileRow],
        routes: &[math::RouterSelection],
        packets: &iq1_packets::Plan,
        leases: &mut MoeLeases,
        device: &Device,
        plan: profile::PrefillTilePlan,
    ) -> Result<()> {
        let selected = leases.selected.as_ref().context("packet selected leases")?;
        let select = |expert, kind| -> Result<&Linear> {
            let e = selected.get(expert).context("packet missing expert")?;
            Ok(match kind {
                0 => e.gate(),
                1 => e.up(),
                2 => e.down(),
                _ => unreachable!(),
            })
        };
        let stamp = profile::start(device, Region::RoutedExperts)?;
        let gate_up = iq1_packets::forward(
            leases
                .shared_input
                .as_ref()
                .context("packet shared input")?,
            packets,
            iq1_packets::Phase::GateUp,
            select,
        )?;
        let gate_up = leases.routed_post.pin(gate_up)?;
        let activation = packet_swiglu(&gate_up, rows.len(), &mut leases.routed_post)?;
        let down = iq1_packets::forward(&activation, packets, iq1_packets::Phase::Down, select)?;
        let down = leases.routed_post.pin(down)?;
        profile::finish(device, stamp)?;
        observe_tile_owners(rows, leases, plan)?;
        for (t, route) in routes.iter().enumerate() {
            let stamp = profile::start(device, Region::FfnPost)?;
            let downs = (0..6)
                .map(|s| down.narrow(0, 6 * t + s, 1))
                .collect::<candle_core::Result<Vec<_>>>()?;
            let downs: [Tensor; 6] = downs
                .try_into()
                .map_err(|_| anyhow::anyhow!("packet six route rows"))?;
            let routed = route_combine::ordered(&downs, &route.weights)?;
            let shared = leases
                .shared_output
                .as_ref()
                .context("packet shared output")?
                .narrow(0, t, 1)?;
            let out = math::bf16(&routed.add(&shared)?)?.reshape(5120)?;
            rows[t].finish_ffn(&out)?;
            observe_tile_owners(rows, leases, plan)?;
            profile::finish(device, stamp)?;
        }
        Ok(())
    }
}

fn routed_v41_coder_add_bf16(
    leases: &mut MoeLeases,
    route: &math::RouterSelection,
    shared: &Tensor,
) -> Result<Option<Tensor>> {
    let x = leases
        .input
        .as_ref()
        .context("missing Maya routed input owner")?;
    let selected = leases
        .selected
        .as_ref()
        .context("missing Maya selected owners")?;
    let experts = route.indices.map(|id| selected.get(id));
    if !experts.iter().all(Option::is_some) {
        return Ok(None);
    }
    let gate_up: [&Linear; 12] = std::array::from_fn(|slot| {
        let e = experts[slot / 2].unwrap();
        if slot % 2 == 0 { e.gate() } else { e.up() }
    });
    let downs_m: [&Linear; 6] = std::array::from_fn(|slot| experts[slot].unwrap().down());
    let gu_dtype = gate_up[0].dtype();
    let down_dtype = downs_m[0].dtype();
    let is_v41_iq = |d| {
        matches!(
            d,
            crate::deepseek4_gguf::DeepSeek4DType::IQ1M
                | crate::deepseek4_gguf::DeepSeek4DType::IQ2XXS
                | crate::deepseek4_gguf::DeepSeek4DType::IQ2XS
                | crate::deepseek4_gguf::DeepSeek4DType::IQ1S
                | crate::deepseek4_gguf::DeepSeek4DType::Q2K
        )
    };
    if !is_v41_iq(gu_dtype)
        || !is_v41_iq(down_dtype)
        || gate_up.iter().any(|m| m.dtype() != gu_dtype)
        || downs_m.iter().any(|m| m.dtype() != down_dtype)
    {
        return Ok(None);
    }
    let Some(mid) = Linear::forward_v41_experts_gate_up_swiglu(x, &gate_up)? else {
        return Ok(None);
    };
    super::profiling::mark_region(x.device(), "routed_gu");
    leases.gate_up = Some(mid.clone());
    if matches!(
        down_dtype,
        DeepSeek4DType::IQ1M | DeepSeek4DType::IQ1S | DeepSeek4DType::Q2K
    ) && let Some(out) =
        Linear::forward_v41_experts_down_add_bf16(&mid, &downs_m, &route.weights, shared)?
    {
        return Ok(Some(out.reshape(5120)?));
    }
    let Some(downs) = Linear::forward_v41_experts_down(&mid, &downs_m)? else {
        anyhow::bail!("grouped V4.1 expert down unavailable after gate+up");
    };
    let downs = leases.routed_post.pin(downs)?;
    const MAP: [u32; 6] = [0, 1, 2, 3, 4, 5];
    let out = route_combine::ordered_rows_add_bf16(&downs, &MAP, &route.weights, shared)?
        .reshape(5120)?;
    Ok(Some(out))
}

fn routed_experts(
    leases: &mut MoeLeases,
    route: &math::RouterSelection,
    grouped_iq1: bool,
    bounded_tile: bool,
) -> Result<Tensor> {
    let x = leases
        .input
        .as_ref()
        .context("missing Maya routed input owner")?;
    let selected = leases
        .selected
        .as_ref()
        .context("missing Maya selected owners")?;
    routed_with_owners(
        x,
        selected,
        &mut leases.gate_up,
        route,
        grouped_iq1,
        bounded_tile,
        &mut leases.routed_post,
    )
}

fn routed_with_owners(
    x: &Tensor,
    selected: &SelectedExperts,
    gate_up: &mut Option<Tensor>,
    route: &math::RouterSelection,
    grouped_iq1: bool,
    bounded_tile: bool,
    _post: &mut RoutedPostLeases,
) -> Result<Tensor> {
    if grouped_iq1 {
        let experts = route.indices.map(|id| selected.get(id));
        ensure!(
            experts.iter().all(Option::is_some),
            "missing Maya selected expert lease"
        );
        let matrices: [&Linear; 12] = std::array::from_fn(|slot| {
            let expert = experts[slot / 2].unwrap();
            if slot % 2 == 0 {
                expert.gate()
            } else {
                expert.up()
            }
        });
        // No implicit error fallback: enabled failures reach the final fence.
        let backing = Linear::forward_grouped_iq1(x, &matrices)?;
        *gate_up = Some(if bounded_tile {
            cache::retain_bounded(backing)?
        } else {
            backing
        });
    }
    #[cfg(test)]
    if bounded_tile
        && grouped_iq1
        && ROUTED_POST_BATCH.with(|v| v.get())
        && x.device().is_metal()
        && x.dtype() == DType::F32
        && x.is_contiguous()
        && x.dims() == [1, 5120]
        && route.indices.iter().all(|&id| {
            selected.get(id).is_some_and(|e| {
                e.down().dtype() == crate::deepseek4_gguf::DeepSeek4DType::IQ1S
                    && e.down().in_dim() == 2304
                    && e.down().out_dim() == 5120
            })
        })
    {
        // Sources/input/selected weights and grouped gate/up are already pinned.
        // All six rows remain in route order, including repeated expert IDs.
        let mid = routed_post_swiglu(gate_up.as_ref().context("missing grouped gate/up")?, _post)?;
        let matrices: [&Linear; 6] =
            std::array::from_fn(|slot| selected.get(route.indices[slot]).unwrap().down());
        let backing = _post.pin(Linear::forward_grouped_iq1_down(&mid, &matrices)?)?;
        let downs = (0..6)
            .map(|slot| backing.narrow(0, slot, 1))
            .collect::<candle_core::Result<Vec<_>>>()?;
        let downs: [Tensor; 6] = downs.try_into().expect("six route rows");
        return Ok(route_combine::ordered(&downs, &route.weights)?);
    }
    // Six bounded F32 outputs (120 KiB), retained in selected route order.
    let mut downs: [Option<Tensor>; 6] = std::array::from_fn(|_| None);
    for (slot, &id) in route.indices.iter().enumerate() {
        let expert = selected
            .get(id)
            .context("missing Maya selected expert lease")?;
        let (gate, up) = if let Some(backing) = gate_up.as_ref() {
            (
                backing.narrow(0, 2 * slot, 1)?,
                backing.narrow(0, 2 * slot + 1, 1)?,
            )
        } else {
            (expert.gate().forward(x)?, expert.up().forward(x)?)
        };
        let mid = swiglu(&gate, &up)?;
        downs[slot] = Some(expert.down().forward(&mid)?);
    }
    let downs = downs.map(|down| down.expect("all six fixed Maya routes produced an output"));
    Ok(route_combine::ordered(&downs, &route.weights)?)
}

impl ModelArchitecture for DeepSeek41Stage {
    fn fixed_cache_bytes(&self, rows: usize) -> Result<usize> {
        ensure!(rows == 0, "Maya speculative capture is unsupported");
        Ok(FIXED_CACHE_BYTES)
    }
    fn forward(
        &self,
        input: StageInput,
        cache: &mut [Option<LayerCache>],
        seq_len: usize,
        start_pos: usize,
    ) -> Result<StageOutput> {
        self.run(input, cache, seq_len, start_pos, true)
    }
    fn forward_prefill_cache_only(
        &self,
        input: StageInput,
        cache: &mut [Option<LayerCache>],
        seq_len: usize,
        start_pos: usize,
    ) -> Result<StageOutput> {
        self.run(input, cache, seq_len, start_pos, false)
    }
    fn supports_decode_batch(&self) -> bool {
        true
    }
    fn decode_batch_uses_packed_cache(&self) -> bool {
        false
    }
    fn forward_decode_batch(
        &self,
        tokens: &[u32],
        caches: &mut [&mut [Option<LayerCache>]],
        _batch_cache: &mut [Option<LayerCache>],
        positions: &[usize],
    ) -> Result<Vec<Tensor>> {
        self.run_decode_batch(tokens, caches, positions)
    }
    fn supports_ngram_speculative(&self) -> bool {
        self.device.is_metal()
    }
    fn forward_speculative_verify(
        &self,
        tokens: &[u32],
        cache: &mut [Option<LayerCache>],
        start_pos: usize,
    ) -> Result<Tensor> {
        self.run_speculative_verify(tokens, cache, start_pos)
    }
    fn uncontended_prefill_chunk_tokens(&self) -> usize {
        #[cfg(target_os = "macos")]
        if self.device.is_metal() && prefill_mm::packed_available(&self.device) {
            return LAYER_MAJOR_MAX_TOKENS;
        }
        512
    }
    fn family(&self) -> &str {
        "deepseek41"
    }
    fn hidden_dim(&self) -> usize {
        5120
    }
    fn layer_count(&self) -> usize {
        40
    }
    fn vocab_size(&self) -> usize {
        129280
    }
}

#[cfg(test)]
mod model_tests;

#[cfg(test)]
mod attention_v2_tests;

#[cfg(test)]
thread_local! {
    static SHARED_TILE_REFERENCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[inline]
fn batched_shared_enabled() -> bool {
    #[cfg(test)]
    if SHARED_TILE_REFERENCE.with(|reference| reference.get()) {
        return false;
    }
    true
}
