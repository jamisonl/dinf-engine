use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use candle_core::backend::BackendStorage;
use candle_core::metal_backend::DeviceId;
use candle_core::{CpuStorage, CustomOp1, DType, Layout, MetalStorage, Result, Shape, Tensor};
use candle_metal_kernels::metal::ComputePipeline;

const GREEDY_ARGMAX_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Greedy argmax over finite logits: lowest index wins ties, and any
// non-finite logit marks the result invalid. Stage one reduces one contiguous
// chunk per threadgroup; stage two merges the per-chunk winners. A single
// threadgroup scanning the whole vocabulary leaves all but one GPU core idle.
inline bool dinf_argmax_better(float value, uint index, float best, uint best_index) {
  return value > best || (value == best && index < best_index);
}

inline void dinf_argmax_simd(thread float &value, thread uint &index, thread uint &invalid) {
  for (ushort offset = 16; offset > 0; offset >>= 1) {
    const float other = simd_shuffle_down(value, offset);
    const uint other_index = simd_shuffle_down(index, offset);
    if (dinf_argmax_better(other, other_index, value, index)) {
      value = other;
      index = other_index;
    }
  }
  invalid = simd_max(invalid);
}

inline void dinf_argmax_threadgroup(
    thread float &value, thread uint &index, thread uint &invalid,
    threadgroup float *maxima, threadgroup uint *indices, threadgroup uint *flags,
    uint simd_lane, uint simd_id, uint simd_groups) {
  dinf_argmax_simd(value, index, invalid);
  if (simd_lane == 0) {
    maxima[simd_id] = value;
    indices[simd_id] = index;
    flags[simd_id] = invalid;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_id == 0) {
    value = simd_lane < simd_groups ? maxima[simd_lane] : -INFINITY;
    index = simd_lane < simd_groups ? indices[simd_lane] : 0xffffffffu;
    invalid = simd_lane < simd_groups ? flags[simd_lane] : 0;
    dinf_argmax_simd(value, index, invalid);
  }
}

kernel void dinf_greedy_argmax_partial_f32(
    device const float *logits [[buffer(0)]],
    device uint *partial [[buffer(1)]],
    constant uint &vocab [[buffer(2)]],
    constant uint &chunk [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]) {
  threadgroup float maxima[32];
  threadgroup uint indices[32];
  threadgroup uint flags[32];

  const uint begin = group * chunk;
  const uint end = min(vocab, begin + chunk);
  float value = -INFINITY;
  uint index = 0xffffffffu;
  uint invalid = 0;
  for (uint token = begin + tid; token < end; token += threads) {
    const float logit = logits[token];
    if (!isfinite(logit)) {
      invalid = 1;
      continue;
    }
    if (dinf_argmax_better(logit, token, value, index)) {
      value = logit;
      index = token;
    }
  }
  dinf_argmax_threadgroup(value, index, invalid, maxima, indices, flags,
                          simd_lane, simd_id, simd_groups);
  if (tid == 0) {
    partial[group * 3] = as_type<uint>(value);
    partial[group * 3 + 1] = index;
    partial[group * 3 + 2] = invalid;
  }
}

kernel void dinf_greedy_argmax_merge_f32(
    device const uint *partial [[buffer(0)]],
    device uint *output [[buffer(1)]],
    constant uint &groups [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]) {
  threadgroup float maxima[32];
  threadgroup uint indices[32];
  threadgroup uint flags[32];

  float value = -INFINITY;
  uint index = 0xffffffffu;
  uint invalid = 0;
  for (uint group = tid; group < groups; group += threads) {
    const float candidate = as_type<float>(partial[group * 3]);
    const uint candidate_index = partial[group * 3 + 1];
    if (dinf_argmax_better(candidate, candidate_index, value, index)) {
      value = candidate;
      index = candidate_index;
    }
    invalid |= partial[group * 3 + 2];
  }
  dinf_argmax_threadgroup(value, index, invalid, maxima, indices, flags,
                          simd_lane, simd_id, simd_groups);
  if (tid == 0) {
    output[0] = index;
    output[1] = invalid;
  }
}
"#;

static PIPELINES: OnceLock<Mutex<HashMap<DeviceId, (ComputePipeline, ComputePipeline)>>> =
    OnceLock::new();

/// The `(partial, merge)` pipelines for the two-stage argmax.
fn pipelines(device: &candle_core::MetalDevice) -> Result<(ComputePipeline, ComputePipeline)> {
    let pipelines = PIPELINES.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(pair) = pipelines.lock().unwrap().get(&device.id()) {
        return Ok(pair.clone());
    }
    let options = objc2_metal::MTLCompileOptions::new();
    #[allow(deprecated)]
    options.setFastMathEnabled(false);
    let library = device
        .metal_device()
        .new_library_with_source(GREEDY_ARGMAX_MSL, Some(&options))
        .map_err(candle_core::Error::wrap)?;
    let build = |name: &str| -> Result<ComputePipeline> {
        let function = library
            .get_function(name, None)
            .map_err(candle_core::Error::wrap)?;
        device
            .metal_device()
            .new_compute_pipeline_state_with_function(&function)
            .map_err(candle_core::Error::wrap)
    };
    let pair = (
        build("dinf_greedy_argmax_partial_f32")?,
        build("dinf_greedy_argmax_merge_f32")?,
    );
    pipelines.lock().unwrap().insert(device.id(), pair.clone());
    Ok(pair)
}

/// Threadgroups for the first argmax stage. Each covers a contiguous chunk of
/// at least `MIN_ARGMAX_CHUNK` logits, so small vocabularies use one group.
const MAX_ARGMAX_GROUPS: usize = 64;
const MIN_ARGMAX_CHUNK: usize = 2048;

fn argmax_groups(vocab: usize) -> usize {
    vocab.div_ceil(MIN_ARGMAX_CHUNK).clamp(1, MAX_ARGMAX_GROUPS)
}

struct GreedyArgmaxFinite;

const TOPK_RADIX_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

constant constexpr uint TOPK_HIST_BINS = 2048u;
constant constexpr uint TOPK_MAX_CANDIDATES = 2048u;
constant constexpr uint TOPK_META_STRIDE = 6u;

inline uint dinf_f32_to_order_u32(float val) {
  const uint u = as_type<uint>(val == 0.0f ? 0.0f : val);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

kernel void dinf_topk_zero_u32(
    device uint *hist1         [[buffer(0)]],
    device uint *hist2         [[buffer(1)]],
    device uint *meta          [[buffer(2)]],
    constant uint &batch       [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
  const uint hist_total = batch * TOPK_HIST_BINS;
  if (tid < hist_total) {
    hist1[tid] = 0u;
    hist2[tid] = 0u;
  }
  const uint meta_total = batch * TOPK_META_STRIDE;
  if (tid < meta_total) {
    const uint field = tid % TOPK_META_STRIDE;
    meta[tid] = (field == 1u || field == 4u) ? 0xffffffffu : 0u;
  }
}

kernel void dinf_topk_hist1_f32(
    device const float *logits [[buffer(0)]],
    device atomic_uint *hist1  [[buffer(1)]],
    device atomic_uint *meta   [[buffer(2)]],
    constant uint &vocab       [[buffer(3)]],
    constant uint &chunk       [[buffer(4)]],
    uint group                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint simd_lane             [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint local_hist[TOPK_HIST_BINS];
  for (uint i = tid; i < TOPK_HIST_BINS; i += 256u) {
    atomic_store_explicit(&local_hist[i], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint begin = group * chunk;
  const uint end = min(vocab, begin + chunk);
  uint invalid = 0u;
  for (uint token = begin + tid; token < end; token += 256u) {
    const float val = logits[token];
    if (!isfinite(val)) {
      invalid = 1u;
      continue;
    }
    const uint key = dinf_f32_to_order_u32(val);
    atomic_fetch_add_explicit(&local_hist[key >> 21], 1u, memory_order_relaxed);
  }
  invalid = simd_max(invalid);
  if (simd_lane == 0u && invalid != 0u) {
    atomic_store_explicit(&meta[0], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < TOPK_HIST_BINS; i += 256u) {
    const uint c = atomic_load_explicit(&local_hist[i], memory_order_relaxed);
    if (c != 0u) {
      atomic_fetch_add_explicit(&hist1[i], c, memory_order_relaxed);
    }
  }
}

kernel void dinf_topk_select1_u32(
    device const uint *hist1   [[buffer(0)]],
    device const uint *ks      [[buffer(1)]],
    device uint *meta          [[buffer(2)]],
    uint lane_idx              [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]]) {
  device uint *m = meta + lane_idx * TOPK_META_STRIDE;
  if (m[0] != 0u) {
    return;
  }
  device const uint *h = hist1 + lane_idx * TOPK_HIST_BINS;
  const uint lane_k = ks[lane_idx];
  const uint rev_base = tid * 8u;
  uint c[8];
  uint sum8 = 0u;
  for (uint j = 0u; j < 8u; ++j) {
    const uint bin = (TOPK_HIST_BINS - 1u) - (rev_base + j);
    c[j] = h[bin];
    sum8 += c[j];
  }
  const uint sg_incl = simd_prefix_inclusive_sum(sum8);
  const uint sg_excl = sg_incl - sum8;
  threadgroup uint sg_totals[8];
  if (simd_lane == 31u) {
    sg_totals[simd_id] = sg_incl;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint sg_off = 0u;
  for (uint s = 0u; s < simd_id; ++s) {
    sg_off += sg_totals[s];
  }
  uint running = sg_off + sg_excl;
  for (uint j = 0u; j < 8u; ++j) {
    const uint prev = running;
    running += c[j];
    if (prev < lane_k && running >= lane_k) {
      const uint t_bin1 = (TOPK_HIST_BINS - 1u) - (rev_base + j);
      if (running <= TOPK_MAX_CANDIDATES) {
        m[1] = t_bin1 << 11;
        m[2] = running;
        m[4] = 0xffffffffu;
      } else {
        m[1] = 0xffffffffu;
        m[2] = prev;
        m[4] = t_bin1;
        m[5] = lane_k - prev;
      }
    }
  }
}

kernel void dinf_topk_hist2_f32(
    device const float *logits [[buffer(0)]],
    device atomic_uint *hist2  [[buffer(1)]],
    device const uint *meta    [[buffer(2)]],
    constant uint &vocab       [[buffer(3)]],
    constant uint &chunk       [[buffer(4)]],
    uint group                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]) {
  const uint b1 = meta[4];
  if (b1 == 0xffffffffu) {
    return;
  }
  threadgroup atomic_uint local_hist[TOPK_HIST_BINS];
  for (uint i = tid; i < TOPK_HIST_BINS; i += 256u) {
    atomic_store_explicit(&local_hist[i], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint begin = group * chunk;
  const uint end = min(vocab, begin + chunk);
  for (uint token = begin + tid; token < end; token += 256u) {
    const float val = logits[token];
    const uint key = dinf_f32_to_order_u32(val);
    if ((key >> 21) == b1) {
      atomic_fetch_add_explicit(&local_hist[(key >> 10) & 2047u], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < TOPK_HIST_BINS; i += 256u) {
    const uint c = atomic_load_explicit(&local_hist[i], memory_order_relaxed);
    if (c != 0u) {
      atomic_fetch_add_explicit(&hist2[i], c, memory_order_relaxed);
    }
  }
}

kernel void dinf_topk_select2_u32(
    device const uint *hist2   [[buffer(0)]],
    device uint *meta          [[buffer(1)]],
    uint lane_idx              [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]]) {
  device uint *m = meta + lane_idx * TOPK_META_STRIDE;
  const uint b1 = m[4];
  if (b1 == 0xffffffffu) {
    return;
  }
  device const uint *h = hist2 + lane_idx * TOPK_HIST_BINS;
  const uint rem_k = m[5];
  const uint strict_above = m[2];
  const uint rev_base = tid * 8u;
  uint c[8];
  uint sum8 = 0u;
  for (uint j = 0u; j < 8u; ++j) {
    const uint bin = (TOPK_HIST_BINS - 1u) - (rev_base + j);
    c[j] = h[bin];
    sum8 += c[j];
  }
  const uint sg_incl = simd_prefix_inclusive_sum(sum8);
  const uint sg_excl = sg_incl - sum8;
  threadgroup uint sg_totals[8];
  if (simd_lane == 31u) {
    sg_totals[simd_id] = sg_incl;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint sg_off = 0u;
  for (uint s = 0u; s < simd_id; ++s) {
    sg_off += sg_totals[s];
  }
  uint running = sg_off + sg_excl;
  for (uint j = 0u; j < 8u; ++j) {
    const uint prev = running;
    running += c[j];
    if (prev < rem_k && running >= rem_k) {
      const uint t_bin2 = (TOPK_HIST_BINS - 1u) - (rev_base + j);
      const uint total = strict_above + running;
      m[1] = (total <= TOPK_MAX_CANDIDATES) ? ((b1 << 11) | t_bin2) : 0xffffffffu;
      m[2] = total;
    }
  }
}

kernel void dinf_topk_gather_f32(
    device const float *logits [[buffer(0)]],
    device atomic_uint *meta   [[buffer(1)]],
    device uint *out_pairs     [[buffer(2)]],
    constant uint &vocab       [[buffer(3)]],
    constant uint &chunk       [[buffer(4)]],
    uint group                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]) {
  const uint prefix22 = atomic_load_explicit(&meta[1], memory_order_relaxed);
  if (prefix22 == 0xffffffffu) {
    return;
  }
  const uint begin = group * chunk;
  const uint end = min(vocab, begin + chunk);
  for (uint token = begin + tid; token < end; token += 256u) {
    const float val = logits[token];
    const uint key = dinf_f32_to_order_u32(val);
    if ((key >> 10) >= prefix22) {
      const uint slot = atomic_fetch_add_explicit(&meta[3], 1u, memory_order_relaxed);
      if (slot < TOPK_MAX_CANDIDATES) {
        out_pairs[slot * 2u] = token;
        out_pairs[slot * 2u + 1u] = as_type<uint>(val);
      }
    }
  }
}
"#;

#[derive(Clone)]
struct TopKPipelines {
    zero: ComputePipeline,
    hist1: ComputePipeline,
    select1: ComputePipeline,
    hist2: ComputePipeline,
    select2: ComputePipeline,
    gather: ComputePipeline,
}

static TOPK_PIPELINES: OnceLock<Mutex<HashMap<DeviceId, TopKPipelines>>> = OnceLock::new();

fn topk_pipelines(device: &candle_core::MetalDevice) -> Result<TopKPipelines> {
    let cache = TOPK_PIPELINES.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(pls) = cache.lock().unwrap().get(&device.id()).cloned() {
        return Ok(pls);
    }
    let options = objc2_metal::MTLCompileOptions::new();
    #[allow(deprecated)]
    options.setFastMathEnabled(false);
    let library = device
        .metal_device()
        .new_library_with_source(TOPK_RADIX_MSL, Some(&options))
        .map_err(candle_core::Error::wrap)?;
    let build = |name: &str| -> Result<ComputePipeline> {
        let function = library
            .get_function(name, None)
            .map_err(candle_core::Error::wrap)?;
        device
            .metal_device()
            .new_compute_pipeline_state_with_function(&function)
            .map_err(candle_core::Error::wrap)
    };
    let pls = TopKPipelines {
        zero: build("dinf_topk_zero_u32")?,
        hist1: build("dinf_topk_hist1_f32")?,
        select1: build("dinf_topk_select1_u32")?,
        hist2: build("dinf_topk_hist2_f32")?,
        select2: build("dinf_topk_select2_u32")?,
        gather: build("dinf_topk_gather_f32")?,
    };
    cache.lock().unwrap().insert(device.id(), pls.clone());
    Ok(pls)
}

const TOPK_HIST_BINS: usize = 2048;
const TOPK_MAX_CANDIDATES: usize = 2048;
const TOPK_META_STRIDE: usize = 6;
const TOPK_GROUPS: usize = 32;

pub(crate) fn precompile(device: &candle_core::Device) -> anyhow::Result<()> {
    if device.is_metal() {
        let metal = device.as_metal_device()?;
        pipelines(metal)?;
        let _ = topk_pipelines(metal);
    }
    Ok(())
}

impl CustomOp1 for GreedyArgmaxFinite {
    fn name(&self) -> &'static str {
        "dinf-metal-greedy-argmax-finite"
    }

    fn cpu_fwd(&self, _storage: &CpuStorage, _layout: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("fused greedy argmax is only dispatched on Metal")
    }

    fn metal_fwd(&self, storage: &MetalStorage, layout: &Layout) -> Result<(MetalStorage, Shape)> {
        if storage.dtype() != DType::F32 || !layout.is_contiguous() {
            candle_core::bail!("fused greedy argmax requires contiguous f32 logits")
        }
        let vocab = layout.shape().elem_count();
        // Keep the strided MSL loop's final `token += threads` below uint
        // overflow even at the largest 256-thread launch.
        if vocab == 0 || vocab > u32::MAX as usize - 255 {
            candle_core::bail!("fused greedy argmax vocabulary size is unsupported")
        }
        let device = storage.device();
        let input_offset = layout
            .start_offset()
            .checked_mul(DType::F32.size_in_bytes())
            .ok_or_else(|| {
                candle_core::Error::Msg("fused greedy argmax input offset overflows usize".into())
            })?;
        let input_bytes = vocab
            .checked_mul(DType::F32.size_in_bytes())
            .and_then(|bytes| input_offset.checked_add(bytes))
            .ok_or_else(|| {
                candle_core::Error::Msg("fused greedy argmax input span overflows usize".into())
            })?;
        if input_bytes > storage.buffer().length() {
            candle_core::bail!("fused greedy argmax input span exceeds its Metal buffer")
        }
        let output = crate::architectures::inkling2_metal::alloc_scratch_buffer(
            device,
            2 * DType::U32.size_in_bytes(),
        )?;
        let groups = argmax_groups(vocab);
        let chunk = vocab.div_ceil(groups);
        let partial = crate::architectures::inkling2_metal::alloc_scratch_buffer(
            device,
            groups * 3 * DType::U32.size_in_bytes(),
        )?;
        let (partial_pipeline, merge_pipeline) = pipelines(device)?;
        if objc2_metal::MTLComputePipelineState::threadExecutionWidth(partial_pipeline.as_ref())
            != 32
            || objc2_metal::MTLComputePipelineState::threadExecutionWidth(merge_pipeline.as_ref())
                != 32
        {
            candle_core::bail!("fused greedy argmax requires a 32-lane Metal SIMD width")
        }
        let encoder = device.command_encoder()?;
        encoder.set_label("dinf-greedy-argmax-finite");
        let encoder_ref: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        let threads = |pipeline: &ComputePipeline| {
            (1usize << pipeline.max_total_threads_per_threadgroup().max(1).ilog2()).min(256)
        };
        let size = |width| objc2_metal::MTLSize {
            width,
            height: 1,
            depth: 1,
        };
        encoder_ref.set_compute_pipeline_state(&partial_pipeline);
        encoder_ref.set_input_buffer(0, Some(storage.buffer()), input_offset);
        encoder_ref.set_output_buffer(1, Some(&partial), 0);
        encoder_ref.set_bytes(2, &(vocab as u32));
        encoder_ref.set_bytes(3, &(chunk as u32));
        encoder_ref.dispatch_thread_groups(size(groups), size(threads(&partial_pipeline)));
        encoder_ref.set_compute_pipeline_state(&merge_pipeline);
        encoder_ref.set_input_buffer(0, Some(&partial), 0);
        encoder_ref.set_output_buffer(1, Some(&output), 0);
        encoder_ref.set_bytes(2, &(groups as u32));
        encoder_ref.dispatch_thread_groups(size(1), size(threads(&merge_pipeline).min(64)));
        Ok((
            MetalStorage::new(output, device.clone(), 2, DType::U32),
            Shape::from(2),
        ))
    }
}

fn greedy_argmax_deferred(logits: &Tensor) -> anyhow::Result<Tensor> {
    logits
        .apply_op1_no_bwd(&GreedyArgmaxFinite)
        .map_err(Into::into)
}

fn validate_greedy_result(result: &[u32], vocab: usize) -> anyhow::Result<u32> {
    anyhow::ensure!(result.len() == 2, "fused greedy argmax result is malformed");
    anyhow::ensure!(result[1] == 0, "logits must be finite");
    anyhow::ensure!(
        (result[0] as usize) < vocab,
        "fused greedy argmax returned an invalid token"
    );
    Ok(result[0])
}

pub(crate) fn greedy_argmax(logits: &Tensor) -> anyhow::Result<u32> {
    let result = greedy_argmax_deferred(logits)?.to_vec1::<u32>()?;
    validate_greedy_result(&result, logits.elem_count())
}

/// Enqueue one validated argmax reduction per logits view, then read back only
/// the tiny `[token, invalid]` results together. Unsupported inputs return
/// `None` before any command is encoded so callers can retain their scalar
/// sampling path without partially executing a batch.
pub(crate) fn try_greedy_argmax_batch(logits: &[Tensor]) -> anyhow::Result<Option<Vec<u32>>> {
    if logits.len() < 2 {
        return Ok(None);
    }
    let device = logits[0].device();
    if !device.is_metal()
        || logits.iter().any(|logits| {
            logits.dtype() != DType::F32
                || !logits.is_contiguous()
                || logits.elem_count() == 0
                || logits.elem_count() > u32::MAX as usize - 255
                || !device.same_device(logits.device())
        })
    {
        return Ok(None);
    }

    let vocabularies = logits.iter().map(Tensor::elem_count).collect::<Vec<_>>();
    let deferred = logits
        .iter()
        .map(greedy_argmax_deferred)
        .collect::<anyhow::Result<Vec<_>>>()?;
    let deferred_refs = deferred.iter().collect::<Vec<_>>();
    // Stack only the two-u32 reduction results, never the full vocabularies.
    // This produces one synchronization/readback for the complete batch.
    let results = Tensor::stack(&deferred_refs, 0)?.to_vec2::<u32>()?;
    anyhow::ensure!(
        results.len() == logits.len(),
        "fused greedy argmax batch result has the wrong lane count"
    );
    let tokens = results
        .iter()
        .zip(vocabularies)
        .map(|(result, vocab)| validate_greedy_result(result, vocab))
        .collect::<anyhow::Result<Vec<_>>>()?;
    Ok(Some(tokens))
}

/// Extract exact sorted top-`k` `(token_id, logit)` candidates for one or more
/// Metal F32 logits views in a single GPU synchronization without copying the
/// full vocabularies to host memory.
///
/// Validates finiteness across the complete vocabulary for every lane. Returns
/// `Ok(None)` if inputs are unsupported, or `Ok(Some(per_lane))` where each
/// `Some(candidates)` is bit-identical to CPU `streaming_top_k` and `None`
/// signals rare threshold-bin overflow (`> 2048` tied/near-tied candidates)
/// requiring scalar fallback for that lane only.
/// Per-lane top-k candidate lists from [`try_top_k_batch`]; `None` marks a lane
/// whose threshold radix bin overflowed `TOPK_MAX_CANDIDATES` and needs scalar fallback.
pub(crate) type TopKBatchRows = Vec<Option<Vec<(usize, f32)>>>;

pub(crate) fn try_top_k_batch(
    logits: &[Tensor],
    ks: &[usize],
) -> anyhow::Result<Option<TopKBatchRows>> {
    let batch = logits.len();
    if batch == 0 || batch != ks.len() {
        return Ok(None);
    }
    let first_dev = logits[0].device();
    if !first_dev.is_metal() {
        return Ok(None);
    }
    let mut spans = Vec::with_capacity(batch);
    let mut k_u32s = Vec::with_capacity(batch);
    let width = DType::F32.size_in_bytes();
    for (tensor, &k) in logits.iter().zip(ks) {
        let vocab = tensor.elem_count();
        if tensor.dtype() != DType::F32
            || !tensor.is_contiguous()
            || !first_dev.same_device(tensor.device())
            || vocab == 0
            || vocab > u32::MAX as usize - 255
            || k == 0
            || k > TOPK_MAX_CANDIDATES
        {
            return Ok(None);
        }
        let (storage, layout) = tensor.storage_and_layout();
        let candle_core::Storage::Metal(metal) = &*storage else {
            return Ok(None);
        };
        let Some(offset) = layout.start_offset().checked_mul(width) else {
            return Ok(None);
        };
        let Some(bytes) = vocab.checked_mul(width) else {
            return Ok(None);
        };
        if offset
            .checked_add(bytes)
            .is_none_or(|end| end > metal.buffer().length())
        {
            return Ok(None);
        }
        spans.push((metal.buffer().clone(), offset, vocab));
        k_u32s.push(k.min(vocab) as u32);
    }

    let device = first_dev.as_metal_device()?;
    let Ok(pls) = topk_pipelines(device) else {
        return Ok(None);
    };
    if [
        &pls.zero,
        &pls.hist1,
        &pls.select1,
        &pls.hist2,
        &pls.select2,
        &pls.gather,
    ]
    .into_iter()
    .any(|p| {
        p.max_total_threads_per_threadgroup() < 256
            || objc2_metal::MTLComputePipelineState::threadExecutionWidth(p.as_ref()) != 32
    }) {
        return Ok(None);
    }

    let u32_bytes = DType::U32.size_in_bytes();
    let hist1_buf = crate::architectures::inkling2_metal::alloc_scratch_buffer(
        device,
        batch * TOPK_HIST_BINS * u32_bytes,
    )?;
    let hist2_buf = crate::architectures::inkling2_metal::alloc_scratch_buffer(
        device,
        batch * TOPK_HIST_BINS * u32_bytes,
    )?;
    let ks_buf = device
        .new_buffer_builder()
        .with_size(batch * u32_bytes)
        .with_label("dinf-topk-ks")
        .build()?;
    let meta_bytes = batch * TOPK_META_STRIDE * u32_bytes;
    let meta_buf = device
        .new_buffer_builder()
        .with_size(meta_bytes)
        .with_label("dinf-topk-meta")
        .build()?;
    let pairs_per_lane = TOPK_MAX_CANDIDATES * 2;
    let out_bytes = batch * pairs_per_lane * u32_bytes;
    let out_buf = device
        .new_buffer_builder()
        .with_size(out_bytes)
        .with_label("dinf-topk-pairs")
        .build()?;
    if ks_buf.contents().is_null() || meta_buf.contents().is_null() || out_buf.contents().is_null()
    {
        return Ok(None);
    }
    // SAFETY: `ks_buf` is freshly allocated shared memory of at least `batch * 4` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(k_u32s.as_ptr(), ks_buf.contents().cast::<u32>(), batch);
    }

    {
        let encoder = device.command_encoder()?;
        encoder.set_label("dinf-topk-radix-batch");
        let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        let size = |width| objc2_metal::MTLSize {
            width,
            height: 1,
            depth: 1,
        };

        let zero_total = (batch * TOPK_HIST_BINS).max(batch * TOPK_META_STRIDE);
        enc.set_compute_pipeline_state(&pls.zero);
        enc.set_output_buffer(0, Some(&hist1_buf), 0);
        enc.set_output_buffer(1, Some(&hist2_buf), 0);
        enc.set_output_buffer(2, Some(&meta_buf), 0);
        enc.set_bytes(3, &(batch as u32));
        enc.dispatch_thread_groups(size(zero_total.div_ceil(256)), size(256));

        enc.set_compute_pipeline_state(&pls.hist1);
        for (lane, (buf, off, vocab)) in spans.iter().enumerate() {
            let groups = vocab.div_ceil(2048).clamp(1, TOPK_GROUPS);
            let chunk = vocab.div_ceil(groups);
            enc.set_input_buffer(0, Some(buf), *off);
            enc.set_output_buffer(1, Some(&hist1_buf), lane * TOPK_HIST_BINS * u32_bytes);
            enc.set_output_buffer(2, Some(&meta_buf), lane * TOPK_META_STRIDE * u32_bytes);
            enc.set_bytes(3, &(*vocab as u32));
            enc.set_bytes(4, &(chunk as u32));
            enc.dispatch_thread_groups(size(groups), size(256));
        }

        enc.set_compute_pipeline_state(&pls.select1);
        enc.set_input_buffer(0, Some(&hist1_buf), 0);
        enc.set_input_buffer(1, Some(&ks_buf), 0);
        enc.set_output_buffer(2, Some(&meta_buf), 0);
        enc.dispatch_thread_groups(size(batch), size(256));

        enc.set_compute_pipeline_state(&pls.hist2);
        for (lane, (buf, off, vocab)) in spans.iter().enumerate() {
            let groups = vocab.div_ceil(2048).clamp(1, TOPK_GROUPS);
            let chunk = vocab.div_ceil(groups);
            enc.set_input_buffer(0, Some(buf), *off);
            enc.set_output_buffer(1, Some(&hist2_buf), lane * TOPK_HIST_BINS * u32_bytes);
            enc.set_input_buffer(2, Some(&meta_buf), lane * TOPK_META_STRIDE * u32_bytes);
            enc.set_bytes(3, &(*vocab as u32));
            enc.set_bytes(4, &(chunk as u32));
            enc.dispatch_thread_groups(size(groups), size(256));
        }

        enc.set_compute_pipeline_state(&pls.select2);
        enc.set_input_buffer(0, Some(&hist2_buf), 0);
        enc.set_output_buffer(1, Some(&meta_buf), 0);
        enc.dispatch_thread_groups(size(batch), size(256));

        enc.set_compute_pipeline_state(&pls.gather);
        for (lane, (buf, off, vocab)) in spans.iter().enumerate() {
            let groups = vocab.div_ceil(2048).clamp(1, TOPK_GROUPS);
            let chunk = vocab.div_ceil(groups);
            enc.set_input_buffer(0, Some(buf), *off);
            enc.set_output_buffer(1, Some(&meta_buf), lane * TOPK_META_STRIDE * u32_bytes);
            enc.set_output_buffer(2, Some(&out_buf), lane * pairs_per_lane * u32_bytes);
            enc.set_bytes(3, &(*vocab as u32));
            enc.set_bytes(4, &(chunk as u32));
            enc.dispatch_thread_groups(size(groups), size(256));
        }
    }

    device.flush_and_wait_current()?;

    // SAFETY: GPU finished writing `meta_buf` and `out_buf`; both are shared host-visible
    // buffers owned exclusively by this call for at least `batch * TOPK_META_STRIDE` and `batch * pairs_per_lane` u32s.
    let meta = unsafe {
        std::slice::from_raw_parts(meta_buf.contents().cast::<u32>(), batch * TOPK_META_STRIDE)
    };
    let pairs = unsafe {
        std::slice::from_raw_parts(out_buf.contents().cast::<u32>(), batch * pairs_per_lane)
    };

    let rank = |a: &(usize, f32), b: &(usize, f32)| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    };

    let mut out = Vec::with_capacity(batch);
    for (lane, &k) in k_u32s.iter().enumerate() {
        let mbase = lane * TOPK_META_STRIDE;
        let invalid = meta[mbase];
        anyhow::ensure!(invalid == 0, "logits must be finite");
        let prefix22 = meta[mbase + 1];
        let expected = meta[mbase + 2] as usize;
        let gathered = meta[mbase + 3] as usize;
        let k = k as usize;
        if prefix22 == u32::MAX
            || gathered != expected
            || gathered < k
            || gathered > TOPK_MAX_CANDIDATES
        {
            out.push(None);
            continue;
        }
        let base = lane * pairs_per_lane;
        let mut cands = Vec::with_capacity(gathered);
        for i in 0..gathered {
            let id = pairs[base + i * 2] as usize;
            let val = f32::from_bits(pairs[base + i * 2 + 1]);
            cands.push((id, val));
        }
        cands.sort_unstable_by(rank);
        cands.truncate(k);
        out.push(Some(cands));
    }
    Ok(Some(out))
}

/// The values of an F32 Metal tensor in a host-visible buffer.
pub(crate) struct HostF32 {
    staging: std::sync::Arc<candle_metal_kernels::metal::Buffer>,
    count: usize,
}

impl HostF32 {
    pub(crate) fn values(&self) -> &[f32] {
        // SAFETY: `read_f32` checked that `staging` maps at least `count`
        // F32 values at a page-aligned address, and waited for the copy that
        // fills them. `self` holds the only handle that writes or frees the
        // buffer, so the values stay unchanged while the slice is borrowed.
        unsafe { std::slice::from_raw_parts(self.staging.contents().cast::<f32>(), self.count) }
    }
}

/// Copy a contiguous F32 Metal tensor to a host-visible buffer and wait for
/// it, so its values can be read where they are. `Tensor::to_vec1` makes the
/// same copy and then a second one into a new `Vec`. Other tensors give `None`.
pub(crate) fn read_f32(tensor: &Tensor) -> anyhow::Result<Option<HostF32>> {
    let count = tensor.elem_count();
    if !tensor.device().is_metal()
        || tensor.dtype() != DType::F32
        || !tensor.is_contiguous()
        || count == 0
    {
        return Ok(None);
    }
    let (storage, layout) = tensor.storage_and_layout();
    let candle_core::Storage::Metal(metal) = &*storage else {
        return Ok(None);
    };
    let width = DType::F32.size_in_bytes();
    let (Some(bytes), Some(offset)) = (
        count.checked_mul(width),
        layout.start_offset().checked_mul(width),
    ) else {
        anyhow::bail!("logits readback span overflows usize")
    };
    anyhow::ensure!(
        offset
            .checked_add(bytes)
            .is_some_and(|end| end <= metal.buffer().length()),
        "logits readback span exceeds its Metal buffer"
    );
    let device = metal.device();
    let staging = device
        .new_buffer_builder()
        .with_size(bytes)
        .with_label("dinf-logits-readback")
        .build()?;
    anyhow::ensure!(
        staging.length() >= bytes && !staging.contents().is_null(),
        "logits readback buffer has no host mapping"
    );
    {
        let mut blit = device.blit_command_encoder()?;
        blit.set_label("dinf-logits-readback");
        blit.copy_from_buffer(metal.buffer(), offset, &staging, 0, bytes);
    }
    device.flush_and_wait_current()?;
    Ok(Some(HostF32 { staging, count }))
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Tensor};

    use super::{greedy_argmax, try_greedy_argmax_batch, try_top_k_batch};

    #[test]
    fn metal_radix_top_k_batch_matches_cpu_reference_and_ties() -> anyhow::Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        let vocab = 248_320usize;
        let mut state = 0x517c_c1b7_2722_0a95u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut rows = Vec::new();
        let mut tensors = Vec::new();
        for lane in 0..4usize {
            let mut vals: Vec<f32> = (0..vocab)
                .map(|i| {
                    let r = ((next() % 100_000) as f32) / 5000.0 - 10.0;
                    if lane == 1 && i < 120 {
                        // Tied values near the top and negative/positive zero.
                        if i % 3 == 0 { 18.5 } else { -0.0 }
                    } else if lane == 2 {
                        // All-negative spiky logits.
                        -50.0 - r.abs() * 2.0
                    } else {
                        r
                    }
                })
                .collect();
            if lane == 2 {
                vals[123_456] = -1.25;
                vals[42] = -1.25;
                vals[248_319] = -0.5;
            }
            tensors.push(Tensor::from_vec(vals.clone(), vocab, &device)?);
            rows.push(vals);
        }
        let ks = [40usize, 40, 12, 1];
        let got =
            try_top_k_batch(&tensors, &ks)?.expect("Metal radix top-k batch must run on Metal");
        for (lane, (&k, actual)) in ks.iter().zip(got.iter()).enumerate() {
            let actual = actual
                .as_ref()
                .expect("non-degenerate vocab must not overflow candidate cap");
            let mut expected: Vec<(usize, f32)> = rows[lane].iter().copied().enumerate().collect();
            expected.sort_unstable_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            expected.truncate(k);
            assert_eq!(actual.len(), expected.len(), "lane {lane} k={k}");
            for (i, (&(aid, av), &(eid, ev))) in actual.iter().zip(expected.iter()).enumerate() {
                assert_eq!(aid, eid, "lane {lane} rank {i} id mismatch");
                assert_eq!(av, ev, "lane {lane} rank {i} value mismatch");
            }
        }

        // Non-finite logits must be rejected.
        let mut bad = vec![0.0f32; 8192];
        bad[7777] = f32::NAN;
        let bad_t = Tensor::from_vec(bad, 8192, &device)?;
        assert!(try_top_k_batch(&[bad_t], &[40]).is_err());

        // Degenerate all-equal logits (> 2048 tied in threshold bin) must cleanly return None.
        let flat = Tensor::from_vec(vec![1.0f32; 8192], 8192, &device)?;
        let flat_res = try_top_k_batch(&[flat], &[40])?.expect("Metal ran");
        assert!(flat_res[0].is_none());
        Ok(())
    }

    #[test]
    fn fused_greedy_argmax_matches_large_vocabulary_reference() -> anyhow::Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        let vocab = 248_320usize;
        let mut values = (0..vocab)
            .map(|index| ((index * 104_729 % 1_000_003) as f32 - 500_000.0) / 8192.0)
            .collect::<Vec<_>>();
        values[17] = 1000.0;
        values[200_001] = 1000.0;
        let logits = Tensor::from_vec(values, vocab, &device)?.to_dtype(DType::F32)?;
        assert_eq!(greedy_argmax(&logits)?, 17);
        Ok(())
    }

    #[test]
    fn fused_greedy_argmax_merges_chunks_in_index_order() -> anyhow::Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        let groups = super::argmax_groups(248_320);
        assert!(groups > 1, "the vocabulary must span several chunks");
        let chunk = 248_320usize.div_ceil(groups);
        for (vocab, winners, expected) in [
            // The winner sits in the final, short chunk.
            (248_320usize, vec![248_319usize], 248_319u32),
            // Equal maxima in different chunks: the lowest index wins.
            (
                248_320,
                vec![chunk * 5 + 3, chunk * 2 + 7, chunk * 40],
                (chunk * 2 + 7) as u32,
            ),
            // Chunk boundaries on both sides.
            (248_320, vec![chunk, chunk - 1], (chunk - 1) as u32),
            // Vocabularies smaller than one chunk use a single group.
            (1_000, vec![999, 400], 400),
            (1, vec![0], 0),
        ] {
            let mut values = (0..vocab)
                .map(|index| -((index % 997) as f32) / 64.0)
                .collect::<Vec<_>>();
            for &winner in &winners {
                values[winner] = 50.0;
            }
            let logits = Tensor::from_vec(values, vocab, &device)?;
            assert_eq!(
                greedy_argmax(&logits)?,
                expected,
                "vocab {vocab} winners {winners:?}"
            );
        }

        let mut values = vec![0.0f32; 248_320];
        values[3] = 9.0;
        values[247_000] = f32::NAN;
        let logits = Tensor::from_vec(values, 248_320, &device)?;
        assert!(
            greedy_argmax(&logits).is_err(),
            "a late non-finite logit must be reported"
        );
        Ok(())
    }

    #[test]
    fn fused_greedy_argmax_rejects_nonfinite_logits() -> anyhow::Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let logits = Tensor::from_vec(vec![1.0f32, invalid, 2.0], 3, &device)?;
            assert!(greedy_argmax(&logits).is_err());
        }
        Ok(())
    }

    #[test]
    fn fused_greedy_argmax_handles_small_odd_negative_offset_view() -> anyhow::Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        let storage = Tensor::from_vec(
            vec![99.0f32, -8.0, -3.0, -5.0, -3.0, -7.0, 101.0],
            7,
            &device,
        )?;
        let view = storage.narrow(0, 1, 5)?;
        anyhow::ensure!(view.is_contiguous() && view.layout().start_offset() > 0);
        assert_eq!(greedy_argmax(&view)?, 1);

        let singleton = Tensor::from_vec(vec![-42.0f32], 1, &device)?;
        assert_eq!(greedy_argmax(&singleton)?, 0);
        Ok(())
    }

    #[test]
    fn batched_greedy_matches_lane_order_ties_offsets_and_odd_vocabularies() -> anyhow::Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        let (batch, vocab, prefix, suffix) = (4usize, 1_009usize, 7usize, 11usize);
        let mut values = vec![-10_000.0f32; prefix + batch * vocab + suffix];
        let expected = [17u32, 1_008, 3, 511];
        for lane in 0..batch {
            let start = prefix + lane * vocab;
            for token in 0..vocab {
                values[start + token] = -((token + lane * 13) as f32);
            }
            values[start + expected[lane] as usize] = 1_000.0;
        }
        // A later equal maximum must not displace the lowest token ID.
        values[prefix + 900] = 1_000.0;
        let backing = Tensor::from_vec(values, prefix + batch * vocab + suffix, &device)?;
        let lanes = (0..batch)
            .map(|lane| backing.narrow(0, prefix + lane * vocab, vocab))
            .collect::<candle_core::Result<Vec<_>>>()?;
        assert!(
            lanes
                .iter()
                .all(|lane| lane.is_contiguous() && lane.layout().start_offset() > 0)
        );
        assert_eq!(
            try_greedy_argmax_batch(&lanes)?.expect("Metal batch should be supported"),
            expected
        );
        Ok(())
    }

    #[test]
    fn batched_greedy_rejects_a_nonfinite_late_lane_atomically() -> anyhow::Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let first = Tensor::from_vec(vec![1.0f32, 3.0, 2.0], 3, &device)?;
            let second = Tensor::from_vec(vec![4.0f32, invalid, 5.0], 3, &device)?;
            let error = try_greedy_argmax_batch(&[first, second])
                .and_then(|result| result.ok_or_else(|| anyhow::anyhow!("unexpected fallback")))
                .unwrap_err()
                .to_string();
            assert!(error.contains("logits must be finite"), "{error}");
        }
        Ok(())
    }

    #[test]
    fn batched_greedy_falls_back_before_encoding_mixed_inputs() -> anyhow::Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        let metal = Tensor::from_vec(vec![1.0f32, 2.0], 2, &device)?;
        let cpu = Tensor::from_vec(vec![3.0f32, 4.0], 2, &candle_core::Device::Cpu)?;
        assert!(try_greedy_argmax_batch(std::slice::from_ref(&metal))?.is_none());
        assert!(try_greedy_argmax_batch(&[metal.clone(), cpu])?.is_none());
        assert!(try_greedy_argmax_batch(&[metal.clone(), metal.to_dtype(DType::F16)?])?.is_none());
        Ok(())
    }

    #[test]
    #[ignore = "manual Metal ABBA microbenchmark"]
    fn benchmark_batched_greedy_batch2_and_batch4() -> anyhow::Result<()> {
        use std::hint::black_box;
        use std::time::{Duration, Instant};

        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        for batch in [2usize, 4] {
            let vocab = 151_936usize;
            let values = (0..batch * vocab)
                .map(|index| ((index * 104_729 % 1_000_003) as f32 - 500_000.0) / 8192.0)
                .collect::<Vec<_>>();
            let backing = Tensor::from_vec(values, (batch, vocab), &device)?;
            let lanes = (0..batch)
                .map(|lane| backing.narrow(0, lane, 1)?.squeeze(0))
                .collect::<candle_core::Result<Vec<_>>>()?;
            let expected = lanes
                .iter()
                .map(greedy_argmax)
                .collect::<anyhow::Result<Vec<_>>>()?;
            assert_eq!(
                try_greedy_argmax_batch(&lanes)?.expect("Metal batch should be supported"),
                expected
            );

            let iterations = 256usize;
            let measure = |batched: bool| -> anyhow::Result<Duration> {
                device.synchronize()?;
                let started = Instant::now();
                for _ in 0..iterations {
                    let tokens = if batched {
                        try_greedy_argmax_batch(&lanes)?.unwrap()
                    } else {
                        lanes
                            .iter()
                            .map(greedy_argmax)
                            .collect::<anyhow::Result<Vec<_>>>()?
                    };
                    black_box(tokens);
                }
                device.synchronize()?;
                Ok(started.elapsed())
            };

            measure(false)?;
            measure(true)?;
            let mut scalar = Vec::with_capacity(7);
            let mut batched = Vec::with_capacity(7);
            for round in 0usize..7 {
                if round.is_multiple_of(2) {
                    batched.push(measure(true)?);
                    scalar.push(measure(false)?);
                } else {
                    scalar.push(measure(false)?);
                    batched.push(measure(true)?);
                }
            }
            scalar.sort_unstable();
            batched.sort_unstable();
            let scalar = scalar[scalar.len() / 2];
            let batched = batched[batched.len() / 2];
            eprintln!(
                "BATCHED_GREEDY_BENCH batch={batch} iterations={iterations} scalar_ms={:.3} batched_ms={:.3} speedup={:.3}x",
                scalar.as_secs_f64() * 1_000.0,
                batched.as_secs_f64() * 1_000.0,
                scalar.as_secs_f64() / batched.as_secs_f64(),
            );
        }
        Ok(())
    }
}
