//! Single-query attention over an F16 KV cache with F32 query, accumulation
//! and output, for decode on Metal.
//!
//! The kernels are Candle's (MLX-derived) two-pass `sdpa_vector` with mixed
//! types: keys and values are read from the F16 cache directly instead of
//! widening the whole cache to F32 for every layer, and the partial outputs,
//! sums and maxima stay in F32. Half values are exact in F32, so this matches
//! running F32 SDPA on a widened cache, without the widened temporaries or a
//! device wait to release them.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use candle_core::backend::BackendStorage;
use candle_core::metal_backend::DeviceId;
use candle_core::{CpuStorage, CustomOp3, DType, Layout, MetalStorage, Result, Shape, Tensor};
use candle_metal_kernels::metal::ComputePipeline;

// Adapted from Candle's scaled_dot_product_attention.metal (MLX), MIT.
const SDPA_F16KV_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

constant constexpr int BLOCKS = 32;

template <int D>
[[kernel]] void dinf_sdpa_f16kv_pass1(
    const device float* queries [[buffer(0)]],
    const device half* keys [[buffer(1)]],
    const device half* values [[buffer(2)]],
    device float* out [[buffer(3)]],
    device float* sums [[buffer(4)]],
    device float* maxs [[buffer(5)]],
    constant int& gqa_factor [[buffer(6)]],
    constant int& N [[buffer(7)]],
    constant uint& k_head_stride [[buffer(8)]],
    constant uint& v_head_stride [[buffer(9)]],
    constant uint& k_batch_stride [[buffer(10)]],
    constant uint& v_batch_stride [[buffer(11)]],
    constant int& q_heads [[buffer(12)]],
    constant float& scale [[buffer(13)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int BN = 8;
  constexpr int BD = 32;
  constexpr int elem_per_thread = D / BD;
  constexpr int stride = BN * D;

  float q[elem_per_thread];
  float o[elem_per_thread];

  threadgroup float outputs[BN * BD];
  threadgroup float max_scores[BN];
  threadgroup float sum_exp_scores[BN];

  const ulong block_idx = ulong(tid.z);
  const ulong head_idx = ulong(tid.y);
  const ulong batch = ulong(tid.x);
  const ulong kv_head_idx = head_idx / ulong(gqa_factor);
  const ulong row = batch * ulong(q_heads) + head_idx;
  queries += row * ulong(D) + ulong(simd_lid) * ulong(elem_per_thread);
  keys += batch * ulong(k_batch_stride) + kv_head_idx * ulong(k_head_stride)
      + (block_idx * ulong(BN) + ulong(simd_gid)) * ulong(D)
      + ulong(simd_lid) * ulong(elem_per_thread);
  values += batch * ulong(v_batch_stride) + kv_head_idx * ulong(v_head_stride)
      + (block_idx * ulong(BN) + ulong(simd_gid)) * ulong(D)
      + ulong(simd_lid) * ulong(elem_per_thread);
  out += row * ulong(BLOCKS) * ulong(D) + block_idx * ulong(D)
      + ulong(simd_lid) * ulong(elem_per_thread);
  sums += row * ulong(BLOCKS) + block_idx;
  maxs += row * ulong(BLOCKS) + block_idx;

  // Keep the query's half rounding, as the widened-cache path does.
  for (int i = 0; i < elem_per_thread; i++) {
    q[i] = scale * float(half(queries[i]));
    o[i] = 0;
  }

  bool has_score = false;
  float max_score = 0.0f;
  float sum_exp_score = 0.0f;
  for (int i = int(tid.z) * BN + int(simd_gid); i < N; i += BLOCKS * BN) {
    float score = 0.0f;
    for (int j = 0; j < elem_per_thread; j++) {
      score += q[j] * float(keys[j]);
    }
    score = simd_sum(score);
    const float new_max = has_score ? max(max_score, score) : score;
    const float factor = has_score ? fast::exp(max_score - new_max) : 0.0f;
    const float exp_score = fast::exp(score - new_max);
    max_score = new_max;
    has_score = true;
    sum_exp_score = sum_exp_score * factor + exp_score;
    for (int j = 0; j < elem_per_thread; j++) {
      o[j] = o[j] * factor + exp_score * float(values[j]);
    }
    keys += ulong(BLOCKS) * ulong(stride);
    values += ulong(BLOCKS) * ulong(stride);
  }

  if (simd_lid == 0) {
    max_scores[simd_gid] = max_score;
    sum_exp_scores[simd_gid] = sum_exp_score;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float my_sum = (simd_lid < BN) ? sum_exp_scores[simd_lid] : 0.0f;
  const float my_max = (my_sum > 0.0f) ? max_scores[simd_lid] : -INFINITY;
  const float new_max = simd_max(my_max);
  const float factor = (my_sum > 0.0f) ? fast::exp(my_max - new_max) : 0.0f;
  const float total_sum = simd_sum(my_sum * factor);
  if (simd_gid == 0 && simd_lid == 0) {
    sums[0] = total_sum;
    maxs[0] = (total_sum > 0.0f) ? new_max : 0.0f;
  }
  const float sg_scale = (sum_exp_scores[simd_gid] > 0.0f)
      ? fast::exp(max_scores[simd_gid] - new_max) : 0.0f;
  for (int i = 0; i < elem_per_thread; i++) {
    outputs[simd_lid * BN + simd_gid] = o[i] * sg_scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0) {
      float output = outputs[simd_lid * BN];
      for (int j = 1; j < BN; j++) {
        output += outputs[simd_lid * BN + j];
      }
      out[i] = output;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template <int D>
[[kernel]] void dinf_sdpa_f16kv_pass2(
    const device float* partials [[buffer(0)]],
    const device float* sums [[buffer(1)]],
    const device float* maxs [[buffer(2)]],
    device float* out [[buffer(3)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int BN = 32;
  constexpr int BD = 32;
  constexpr int elem_per_thread = D / BD;

  float o[elem_per_thread];
  threadgroup float outputs[BN * BD];

  const ulong row = ulong(tid.y);
  partials += (row * ulong(BLOCKS) + ulong(simd_gid)) * ulong(D)
      + ulong(simd_lid) * ulong(elem_per_thread);
  sums += row * ulong(BLOCKS);
  maxs += row * ulong(BLOCKS);
  out += row * ulong(D) + ulong(simd_gid) * ulong(elem_per_thread);

  const float my_sum = sums[simd_lid];
  const float my_max = (my_sum > 0.0f) ? maxs[simd_lid] : -INFINITY;
  const float new_max = simd_max(my_max);
  const float factor = (my_sum > 0.0f) ? fast::exp(my_max - new_max) : 0.0f;
  const float sum_exp_score = simd_sum(my_sum * factor);
  const float inv_sum = (sum_exp_score > 0.0f) ? (1.0f / sum_exp_score) : 0.0f;

  for (int i = 0; i < elem_per_thread; i++) {
    o[i] = partials[i];
  }
  for (int i = 0; i < elem_per_thread; i++) {
    outputs[simd_lid * BD + simd_gid] = o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor) * inv_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (simd_lid == 0) {
    for (int i = 0; i < elem_per_thread; i++) {
      out[i] = o[i];
    }
  }
}

template [[host_name("dinf_sdpa_f16kv_pass1_64")]] [[kernel]] decltype(dinf_sdpa_f16kv_pass1<64>) dinf_sdpa_f16kv_pass1<64>;
template [[host_name("dinf_sdpa_f16kv_pass1_128")]] [[kernel]] decltype(dinf_sdpa_f16kv_pass1<128>) dinf_sdpa_f16kv_pass1<128>;
template [[host_name("dinf_sdpa_f16kv_pass1_256")]] [[kernel]] decltype(dinf_sdpa_f16kv_pass1<256>) dinf_sdpa_f16kv_pass1<256>;
template [[host_name("dinf_sdpa_f16kv_pass2_64")]] [[kernel]] decltype(dinf_sdpa_f16kv_pass2<64>) dinf_sdpa_f16kv_pass2<64>;
template [[host_name("dinf_sdpa_f16kv_pass2_128")]] [[kernel]] decltype(dinf_sdpa_f16kv_pass2<128>) dinf_sdpa_f16kv_pass2<128>;
template [[host_name("dinf_sdpa_f16kv_pass2_256")]] [[kernel]] decltype(dinf_sdpa_f16kv_pass2<256>) dinf_sdpa_f16kv_pass2<256>;
"#;

// Causal prefill attention over an F16 cache (flash-attention tiling on Metal 4
// tensor ops). One threadgroup handles 32 query rows of one head. Q is staged
// as half (the query rounding the widened path also applies); S = Q K^T and
// P V run on the tensor units with float accumulation. P stays in float
// (rounding it to half, as llama.cpp's flash attention does, is ~1.5x faster
// here but measurably moves routing-sensitive MoE rows). The causal bound is
// computed per row: query i of an Lq-row chunk sees keys [0, Lk - Lq + i].
const SDPA_F16KV_PREFILL_MSL: &str = r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

template <int D>
kernel void dinf_sdpa_f16kv_prefill(
    device half* queries [[buffer(0)]],
    device half* keys [[buffer(1)]],
    device half* values [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant int& gqa_factor [[buffer(4)]],
    constant int& q_len [[buffer(5)]],
    constant int& kv_len [[buffer(6)]],
    constant uint& k_head_stride [[buffer(7)]],
    constant uint& v_head_stride [[buffer(8)]],
    constant uint& k_batch_stride [[buffer(9)]],
    constant uint& v_batch_stride [[buffer(10)]],
    constant int& q_heads [[buffer(11)]],
    constant float& scale [[buffer(12)]],
    threadgroup uchar* shared [[threadgroup(0)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
  constexpr int BQ = 32;
  constexpr int BK = 32;
  constexpr int THREADS = 128;
  constexpr int ROW_THREADS = THREADS / BQ;   // 4 threads per query row
  constexpr int COLS = D / ROW_THREADS;        // output columns per thread
  constexpr int SCORES = BK / ROW_THREADS;     // scores per thread per tile

  threadgroup float* s_tile = (threadgroup float*)shared;              // [BQ][BK]
  threadgroup float* p_tile = s_tile + BQ * BK;                        // [BQ][BK]
  threadgroup float* pv_tile = p_tile + BQ * BK;                       // [BQ][D]

  const int q_start = int(group.x) * BQ;
  const int head = int(group.y);
  const int batch = int(group.z);
  const int kv_head = head / gqa_factor;
  const int offset = kv_len - q_len;
  const ulong u_batch = ulong(batch);
  const ulong u_head = ulong(head);
  const ulong u_kv_head = ulong(kv_head);
  const ulong u_q_heads = ulong(q_heads);
  const ulong u_q_len = ulong(q_len);

  // Device tensors; the tensor ops bound partial tiles by these extents.
  auto q_tensor = tensor(
      queries + ((u_batch * u_q_heads + u_head) * u_q_len) * ulong(D),
      dextents<int32_t, 2>(D, q_len), array<int, 2>({1, D}));
  auto k_tensor = tensor(
      keys + u_batch * ulong(k_batch_stride) + u_kv_head * ulong(k_head_stride),
      dextents<int32_t, 2>(D, kv_len), array<int, 2>({1, D}));
  auto v_tensor = tensor(
      values + u_batch * ulong(v_batch_stride) + u_kv_head * ulong(v_head_stride),
      dextents<int32_t, 2>(D, kv_len), array<int, 2>({1, D}));
  auto p_tensor = tensor(p_tile, dextents<int32_t, 2>(BK, BQ));
  auto s_out = tensor(s_tile, dextents<int32_t, 2>(BK, BQ));
  auto pv_out = tensor(pv_tile, dextents<int32_t, 2>(D, BQ));
  auto q_slice = q_tensor.slice(0, q_start);

  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor(BQ, BK, D, false, true, false,
          mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
      execution_simdgroups<4>> qk;
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor(BQ, D, BK, false, false, false,
          mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
      execution_simdgroups<4>> pv;

  const int row = tid / ROW_THREADS;
  const int sub = tid % ROW_THREADS;
  const int q_row = q_start + row;
  const int visible_end = min(kv_len, offset + q_row + 1);  // exclusive
  const int tile_end = min(kv_len, offset + min(q_start + BQ, q_len));
  float o[COLS];
  for (int c = 0; c < COLS; ++c) o[c] = 0.0f;
  float m = 0.0f;
  float l = 0.0f;

  for (int k_start = 0; k_start < tile_end; k_start += BK) {
    {
      auto k_slice = k_tensor.slice(0, k_start);
      auto s = qk.template get_destination_cooperative_tensor<
          decltype(q_slice), decltype(k_slice), float>();
      qk.run(q_slice, k_slice, s);
      s.store(s_out);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scores[SCORES];
    bool valid[SCORES];
    float tile_max = 0.0f;
    uint tile_any = 0u;
    for (int j = 0; j < SCORES; ++j) {
      const int col = sub * SCORES + j;
      valid[j] = (q_row < q_len) && (k_start + col < visible_end);
      const float value = valid[j] ? s_tile[row * BK + col] * scale : 0.0f;
      scores[j] = value;
      if (valid[j]) {
        tile_max = tile_any != 0u ? max(tile_max, value) : value;
        tile_any = 1u;
      }
    }
    for (ushort width = ROW_THREADS / 2; width > 0; width /= 2) {
      const float other_max = simd_shuffle_xor(tile_max, width);
      const uint other_any = simd_shuffle_xor(tile_any, width);
      if (other_any != 0u) {
        tile_max = tile_any != 0u ? max(tile_max, other_max) : other_max;
        tile_any = 1u;
      }
    }
    const bool had_valid = (l > 0.0f);
    const float new_m = tile_any != 0u ? (had_valid ? max(m, tile_max) : tile_max) : m;
    const float alpha = had_valid ? (tile_any != 0u ? exp(m - new_m) : 1.0f) : 0.0f;
    float partial = 0.0f;
    for (int j = 0; j < SCORES; ++j) {
      const float p = valid[j] ? exp(scores[j] - new_m) : 0.0f;
      partial += p;
      p_tile[row * BK + sub * SCORES + j] = p;
    }
    for (ushort width = ROW_THREADS / 2; width > 0; width /= 2) {
      partial += simd_shuffle_xor(partial, width);
    }
    l = l * alpha + partial;
    m = new_m;
    for (int c = 0; c < COLS; ++c) o[c] *= alpha;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      auto v_slice = v_tensor.slice(0, k_start);
      auto r = pv.template get_destination_cooperative_tensor<
          decltype(p_tensor), decltype(v_slice), float>();
      pv.run(p_tensor, v_slice, r);
      r.store(pv_out);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int c = 0; c < COLS; ++c) o[c] += pv_tile[row * D + sub * COLS + c];
  }

  if (q_row < q_len) {
    // Token-major output [batch, q_len, heads, D]: the caller's head-merge
    // layout becomes a view instead of a copy.
    device float* o_row =
        out + ((u_batch * u_q_len + ulong(q_row)) * u_q_heads + u_head) * ulong(D);
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    for (int c = 0; c < COLS; ++c) o_row[sub * COLS + c] = o[c] * inv;
  }
}

template [[host_name("dinf_sdpa_f16kv_prefill_64")]] kernel decltype(dinf_sdpa_f16kv_prefill<64>) dinf_sdpa_f16kv_prefill<64>;
template [[host_name("dinf_sdpa_f16kv_prefill_128")]] kernel decltype(dinf_sdpa_f16kv_prefill<128>) dinf_sdpa_f16kv_prefill<128>;
"#;

const SDPA_F16KV_GQA_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

template <int D, int GQA_TILE, int SG>
[[kernel]] void dinf_sdpa_f16kv_gqa_pass1(
    const device float* queries [[buffer(0)]],
    const device half* keys [[buffer(1)]],
    const device half* values [[buffer(2)]],
    device float* partials [[buffer(3)]],
    device float* sums [[buffer(4)]],
    device float* maxs [[buffer(5)]],
    constant uint& kv_seq [[buffer(6)]],
    constant uint& gqa_factor [[buffer(7)]],
    constant uint& q_heads [[buffer(8)]],
    constant uint& k_head_stride [[buffer(9)]],
    constant uint& v_head_stride [[buffer(10)]],
    constant uint& k_batch_stride [[buffer(11)]],
    constant uint& v_batch_stride [[buffer(12)]],
    constant uint& num_splits [[buffer(13)]],
    constant float& scale [[buffer(14)]],
    uint3 tid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  constexpr int VECS = D / 128;

  const uint split = tid.x;
  const uint q_head_base = tid.y * uint(GQA_TILE);
  const uint batch_idx = tid.z;
  const uint kv_head_idx = q_head_base / gqa_factor;
  const float scale_log2 = scale * M_LOG2E_F;

  half4 qh[GQA_TILE][VECS];
  float4 o[GQA_TILE][VECS];
  float m[GQA_TILE];
  float l[GQA_TILE];

  #pragma unroll
  for (int g = 0; g < GQA_TILE; ++g) {
    const ulong q_row = ulong(batch_idx) * ulong(q_heads) + ulong(q_head_base + uint(g));
    device const float* qp = queries + q_row * ulong(D) + ulong(lane) * 4ul;
    #pragma unroll
    for (int v = 0; v < VECS; ++v) {
      qh[g][v] = half4(float4(*(device const packed_float4*)(qp + v * 128)));
      o[g][v] = float4(0.0f);
    }
    m[g] = -INFINITY;
    l[g] = 0.0f;
  }

  const uint chunk = (kv_seq + num_splits - 1u) / num_splits;
  const uint k_begin = split * chunk;
  const uint k_end = min(kv_seq, k_begin + chunk);
  device const half* k_base = keys
      + ulong(batch_idx) * ulong(k_batch_stride)
      + ulong(kv_head_idx) * ulong(k_head_stride);
  device const half* v_base = values
      + ulong(batch_idx) * ulong(v_batch_stride)
      + ulong(kv_head_idx) * ulong(v_head_stride);

  for (uint idx = k_begin + uint(sg); idx < k_end; idx += uint(SG)) {
    device const half* kp = k_base + ulong(idx) * ulong(D) + ulong(lane) * 4ul;
    half4 kv[VECS];
    #pragma unroll
    for (int v = 0; v < VECS; ++v) {
      kv[v] = half4(*(device const packed_half4*)(kp + v * 128));
    }

    float scores[GQA_TILE];
    #pragma unroll
    for (int g = 0; g < GQA_TILE; ++g) {
      float4 acc = float4(0.0f);
      #pragma unroll
      for (int v = 0; v < VECS; ++v) {
        acc = fma(float4(qh[g][v]), float4(kv[v]), acc);
      }
      const float s = (acc.x + acc.y) + (acc.z + acc.w);
      scores[g] = simd_sum(s) * scale_log2;
    }

    device const half* vp = v_base + ulong(idx) * ulong(D) + ulong(lane) * 4ul;
    half4 vv[VECS];
    #pragma unroll
    for (int v = 0; v < VECS; ++v) {
      vv[v] = half4(*(device const packed_half4*)(vp + v * 128));
    }

    #pragma unroll
    for (int g = 0; g < GQA_TILE; ++g) {
      const float sc = scores[g];
      if (l[g] == 0.0f) {
        m[g] = sc;
        l[g] = 1.0f;
        #pragma unroll
        for (int v = 0; v < VECS; ++v) {
          o[g][v] = float4(vv[v]);
        }
      } else if (sc > m[g]) {
        const float factor = exp2(m[g] - sc);
        m[g] = sc;
        l[g] = l[g] * factor + 1.0f;
        #pragma unroll
        for (int v = 0; v < VECS; ++v) {
          o[g][v] = fma(o[g][v], factor, float4(vv[v]));
        }
      } else {
        const float w = exp2(sc - m[g]);
        l[g] += w;
        #pragma unroll
        for (int v = 0; v < VECS; ++v) {
          o[g][v] = fma(float4(vv[v]), w, o[g][v]);
        }
      }
    }
  }

  threadgroup float tg_m[SG][GQA_TILE];
  threadgroup float tg_l[SG][GQA_TILE];
  threadgroup float tg_o[SG][D];

  if (lane == 0) {
    #pragma unroll
    for (int g = 0; g < GQA_TILE; ++g) {
      tg_m[sg][g] = m[g];
      tg_l[sg][g] = l[g];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint flat_tid = uint(sg) * 32u + uint(lane);
  #pragma unroll
  for (int g = 0; g < GQA_TILE; ++g) {
    const float s_l = (lane < SG) ? tg_l[lane][g] : 0.0f;
    const float s_m = (s_l > 0.0f) ? tg_m[lane][g] : -INFINITY;
    const float split_m = simd_max(s_m);
    const float s_w = (s_l > 0.0f) ? exp2(s_m - split_m) : 0.0f;
    const float split_l = simd_sum(s_l * s_w);
    const float my_scale = (l[g] > 0.0f) ? exp2(m[g] - split_m) : 0.0f;

    #pragma unroll
    for (int v = 0; v < VECS; ++v) {
      const float4 scaled = o[g][v] * my_scale;
      const uint col = uint(v) * 128u + uint(lane) * 4u;
      tg_o[sg][col + 0u] = scaled.x;
      tg_o[sg][col + 1u] = scaled.y;
      tg_o[sg][col + 2u] = scaled.z;
      tg_o[sg][col + 3u] = scaled.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong row = ulong(batch_idx) * ulong(q_heads) + ulong(q_head_base + uint(g));
    if (num_splits == 1u) {
      const float inv = (split_l > 0.0f) ? (1.0f / split_l) : 0.0f;
      device float* out_row = partials + row * ulong(D);
      for (uint col = flat_tid; col < uint(D); col += uint(SG * 32)) {
        float sum = 0.0f;
        #pragma unroll
        for (int s = 0; s < SG; ++s) {
          sum += tg_o[s][col];
        }
        out_row[col] = sum * inv;
      }
    } else {
      if (sg == 0 && lane == 0) {
        sums[row * ulong(num_splits) + ulong(split)] = split_l;
        maxs[row * ulong(num_splits) + ulong(split)] = (split_l > 0.0f) ? split_m : 0.0f;
      }
      device float* part_row = partials + (row * ulong(num_splits) + ulong(split)) * ulong(D);
      for (uint col = flat_tid; col < uint(D); col += uint(SG * 32)) {
        float sum = 0.0f;
        #pragma unroll
        for (int s = 0; s < SG; ++s) {
          sum += tg_o[s][col];
        }
        part_row[col] = sum;
      }
    }
    if (g + 1 < GQA_TILE) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

template <int D>
[[kernel]] void dinf_sdpa_f16kv_gqa_combine(
    const device float* partials [[buffer(0)]],
    const device float* sums [[buffer(1)]],
    const device float* maxs [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& num_splits [[buffer(4)]],
    uint3 tid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  const ulong row = ulong(tid.y);
  device const float* r_sums = sums + row * ulong(num_splits);
  device const float* r_maxs = maxs + row * ulong(num_splits);
  const float my_l = (uint(lane) < num_splits) ? r_sums[lane] : 0.0f;
  const float my_m = (my_l > 0.0f) ? r_maxs[lane] : -INFINITY;
  const float total_m = simd_max(my_m);
  const float my_w = (my_l > 0.0f) ? exp2(my_m - total_m) : 0.0f;
  const float total_l = simd_sum(my_l * my_w);
  const float inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;

  device const float* r_parts = partials + row * ulong(num_splits) * ulong(D);
  device float* out_row = out + row * ulong(D);
  const uint flat_tid = uint(sg) * 32u + uint(lane);
  for (uint col = flat_tid; col < uint(D); col += 128u) {
    float acc = 0.0f;
    for (uint s = 0u; s < num_splits; ++s) {
      const float w = simd_shuffle(my_w, ushort(s));
      acc = fma(r_parts[ulong(s) * ulong(D) + ulong(col)], w, acc);
    }
    out_row[col] = acc * inv_l;
  }
}

template [[host_name("dinf_sdpa_f16kv_gqa_pass1_256_g2")]] [[kernel]] decltype(dinf_sdpa_f16kv_gqa_pass1<256, 2, 8>) dinf_sdpa_f16kv_gqa_pass1<256, 2, 8>;
template [[host_name("dinf_sdpa_f16kv_gqa_pass1_512_g2")]] [[kernel]] decltype(dinf_sdpa_f16kv_gqa_pass1<512, 2, 4>) dinf_sdpa_f16kv_gqa_pass1<512, 2, 4>;
template [[host_name("dinf_sdpa_f16kv_gqa_pass1_512_g4")]] [[kernel]] decltype(dinf_sdpa_f16kv_gqa_pass1<512, 4, 4>) dinf_sdpa_f16kv_gqa_pass1<512, 4, 4>;
template [[host_name("dinf_sdpa_f16kv_gqa_combine_256")]] [[kernel]] decltype(dinf_sdpa_f16kv_gqa_combine<256>) dinf_sdpa_f16kv_gqa_combine<256>;
template [[host_name("dinf_sdpa_f16kv_gqa_combine_512")]] [[kernel]] decltype(dinf_sdpa_f16kv_gqa_combine<512>) dinf_sdpa_f16kv_gqa_combine<512>;
"#;

const BLOCKS: usize = 32;

static PIPELINES: OnceLock<Mutex<HashMap<(DeviceId, &'static str), ComputePipeline>>> =
    OnceLock::new();

fn pipeline(device: &candle_core::MetalDevice, name: &'static str) -> Result<ComputePipeline> {
    use objc2_metal::{MTLCompileOptions, MTLMathMode};
    let cache = PIPELINES.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(pipeline) = cache.lock().unwrap().get(&(device.id(), name)) {
        return Ok(pipeline.clone());
    }
    let options = MTLCompileOptions::new();
    options.setMathMode(MTLMathMode::Safe);
    let library = device
        .metal_device()
        .new_library_with_source(SDPA_F16KV_MSL, Some(&options))
        .map_err(candle_core::Error::wrap)?;
    let function = library
        .get_function(name, None)
        .map_err(candle_core::Error::wrap)?;
    let compiled = device
        .metal_device()
        .new_compute_pipeline_state_with_function(&function)
        .map_err(candle_core::Error::wrap)?;
    let mut cache = cache.lock().unwrap();
    Ok(cache.entry((device.id(), name)).or_insert(compiled).clone())
}

fn kernel_names(head_dim: usize) -> Option<(&'static str, &'static str)> {
    match head_dim {
        64 => Some(("dinf_sdpa_f16kv_pass1_64", "dinf_sdpa_f16kv_pass2_64")),
        128 => Some(("dinf_sdpa_f16kv_pass1_128", "dinf_sdpa_f16kv_pass2_128")),
        256 => Some(("dinf_sdpa_f16kv_pass1_256", "dinf_sdpa_f16kv_pass2_256")),
        _ => None,
    }
}

/// Decode attention for one query row per sequence: `q` is `[batch, heads, 1,
/// D]` F32 or F16, `k`/`v` are `[batch, kv_heads, kv_seq, D]` F16 views of the
/// cache (rows contiguous; head and batch strides may include spare
/// capacity). Returns `[batch, heads, 1, D]` F32, or `None` when the inputs
/// do not fit this kernel.
pub(crate) fn try_decode(q: &Tensor, k: &Tensor, v: &Tensor, scale: f32) -> Result<Option<Tensor>> {
    if !q.device().is_metal()
        || !q.device().same_device(k.device())
        || !q.device().same_device(v.device())
        || k.dtype() != DType::F16
        || v.dtype() != DType::F16
        || !matches!(q.dtype(), DType::F32 | DType::F16)
        || [q, k, v].iter().any(|t| t.rank() != 4)
        || !scale.is_finite()
        || scale <= 0.0
    {
        return Ok(None);
    }
    let (batch, q_heads, q_seq, head_dim) = q.dims4()?;
    let (k_batch, kv_heads, kv_seq, k_dim) = k.dims4()?;
    if batch == 0
        || q_heads == 0
        || q_seq != 1
        || kv_seq == 0
        || k.dims4()? != v.dims4()?
        || k_batch != batch
        || k_dim != head_dim
        || kv_heads == 0
        || !q_heads.is_multiple_of(kv_heads)
        || kernel_names(head_dim).is_none()
        || i32::try_from(q_heads / kv_heads).is_err()
        || i32::try_from(kv_seq).is_err()
        || i32::try_from(q_heads).is_err()
        || u32::try_from(k.stride()[0]).is_err()
        || u32::try_from(k.stride()[1]).is_err()
        || u32::try_from(v.stride()[0]).is_err()
        || u32::try_from(v.stride()[1]).is_err()
    {
        return Ok(None);
    }
    for t in [k, v] {
        let stride = t.stride();
        if stride[3] != 1 || stride[2] != head_dim {
            return Ok(None);
        }
    }
    let q = q.to_dtype(DType::F32)?.contiguous()?;
    let output = q.apply_op3_no_bwd(
        k,
        v,
        &DecodeSdpa {
            scale,
            k_strides: [k.stride()[0], k.stride()[1]],
            v_strides: [v.stride()[0], v.stride()[1]],
        },
    )?;
    Ok(Some(output))
}

struct DecodeSdpa {
    scale: f32,
    k_strides: [usize; 2],
    v_strides: [usize; 2],
}

impl CustomOp3 for DecodeSdpa {
    fn name(&self) -> &'static str {
        "dinf-sdpa-f16kv-decode"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("F16-cache decode attention is only dispatched on Metal")
    }

    fn metal_fwd(
        &self,
        q: &MetalStorage,
        q_layout: &Layout,
        k: &MetalStorage,
        k_layout: &Layout,
        v: &MetalStorage,
        v_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let (batch, q_heads, _, head_dim) = q_layout.shape().dims4()?;
        let (_, kv_heads, kv_seq, _) = k_layout.shape().dims4()?;
        if q.dtype() != DType::F32
            || k.dtype() != DType::F16
            || v.dtype() != DType::F16
            || !q_layout.is_contiguous()
            || k_layout.stride()[..2] != self.k_strides
            || v_layout.stride()[..2] != self.v_strides
            || k_layout.stride()[2..] != [head_dim, 1]
            || v_layout.stride()[2..] != [head_dim, 1]
            || q.device().id() != k.device().id()
            || q.device().id() != v.device().id()
        {
            candle_core::bail!("F16-cache decode attention tensor metadata changed")
        }
        let (pass1_name, pass2_name) =
            kernel_names(head_dim).ok_or_else(|| candle_core::Error::Msg("head dim".into()))?;
        let to_u32 = |value: usize| {
            u32::try_from(value).map_err(|_| {
                candle_core::Error::Msg("decode attention geometry exceeds u32".into())
            })
        };
        let to_i32 = |value: usize| {
            i32::try_from(value).map_err(|_| {
                candle_core::Error::Msg("decode attention geometry exceeds i32".into())
            })
        };
        let rows = batch
            .checked_mul(q_heads)
            .ok_or_else(|| candle_core::Error::Msg("decode attention row count overflow".into()))?;
        let partial_elems = rows
            .checked_mul(BLOCKS)
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or_else(|| {
                candle_core::Error::Msg("decode attention partial buffer overflow".into())
            })?;
        let stat_elems = rows.checked_mul(BLOCKS).ok_or_else(|| {
            candle_core::Error::Msg("decode attention stats buffer overflow".into())
        })?;
        let out_elems = rows.checked_mul(head_dim).ok_or_else(|| {
            candle_core::Error::Msg("decode attention output buffer overflow".into())
        })?;
        let device = q.device();
        let partials = device
            .new_buffer_builder()
            .with_size_for(partial_elems, DType::F32)
            .with_label("dinf-sdpa-f16kv-partials")
            .build()?;
        let sums = device
            .new_buffer_builder()
            .with_size_for(stat_elems, DType::F32)
            .with_label("dinf-sdpa-f16kv-sums")
            .build()?;
        let maxs = device
            .new_buffer_builder()
            .with_size_for(stat_elems, DType::F32)
            .with_label("dinf-sdpa-f16kv-maxs")
            .build()?;
        let output = device
            .new_buffer_builder()
            .with_size_for(out_elems, DType::F32)
            .with_label("dinf-sdpa-f16kv-output")
            .build()?;
        let f16 = DType::F16.size_in_bytes();
        let q_offset_bytes = q_layout
            .start_offset()
            .checked_mul(DType::F32.size_in_bytes())
            .ok_or_else(|| candle_core::Error::Msg("decode query byte offset overflow".into()))?;
        let k_offset_bytes = k_layout
            .start_offset()
            .checked_mul(f16)
            .ok_or_else(|| candle_core::Error::Msg("decode key byte offset overflow".into()))?;
        let v_offset_bytes = v_layout
            .start_offset()
            .checked_mul(f16)
            .ok_or_else(|| candle_core::Error::Msg("decode value byte offset overflow".into()))?;
        {
            let pipeline = pipeline(device, pass1_name)?;
            let encoder = device.command_encoder()?;
            encoder.set_label("dinf-sdpa-f16kv-pass1");
            encoder.set_compute_pipeline_state(&pipeline);
            let e: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
            e.set_input_buffer(0, Some(q.buffer()), q_offset_bytes);
            e.set_input_buffer(1, Some(k.buffer()), k_offset_bytes);
            e.set_input_buffer(2, Some(v.buffer()), v_offset_bytes);
            e.set_output_buffer(3, Some(&partials), 0);
            e.set_output_buffer(4, Some(&sums), 0);
            e.set_output_buffer(5, Some(&maxs), 0);
            e.set_bytes(6, &to_i32(q_heads / kv_heads)?);
            e.set_bytes(7, &to_i32(kv_seq)?);
            e.set_bytes(8, &to_u32(self.k_strides[1])?);
            e.set_bytes(9, &to_u32(self.v_strides[1])?);
            e.set_bytes(10, &to_u32(self.k_strides[0])?);
            e.set_bytes(11, &to_u32(self.v_strides[0])?);
            e.set_bytes(12, &to_i32(q_heads)?);
            e.set_bytes(13, &self.scale);
            e.dispatch_thread_groups(
                objc2_metal::MTLSize {
                    width: batch,
                    height: q_heads,
                    depth: BLOCKS,
                },
                objc2_metal::MTLSize {
                    width: 8 * 32,
                    height: 1,
                    depth: 1,
                },
            );
        }
        {
            let pipeline = pipeline(device, pass2_name)?;
            let encoder = device.command_encoder()?;
            encoder.set_label("dinf-sdpa-f16kv-pass2");
            encoder.set_compute_pipeline_state(&pipeline);
            let e: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
            e.set_input_buffer(0, Some(&partials), 0);
            e.set_input_buffer(1, Some(&sums), 0);
            e.set_input_buffer(2, Some(&maxs), 0);
            e.set_output_buffer(3, Some(&output), 0);
            e.dispatch_thread_groups(
                objc2_metal::MTLSize {
                    width: 1,
                    height: rows,
                    depth: 1,
                },
                objc2_metal::MTLSize {
                    width: 32 * 32,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Ok((
            MetalStorage::new(output, device.clone(), out_elems, DType::F32),
            Shape::from((batch, q_heads, 1, head_dim)),
        ))
    }
}

fn gqa_pipeline(device: &candle_core::MetalDevice, name: &'static str) -> Result<ComputePipeline> {
    use objc2_metal::{MTLCompileOptions, MTLMathMode};
    static GQA_PIPELINES: OnceLock<Mutex<HashMap<(DeviceId, &'static str), ComputePipeline>>> =
        OnceLock::new();
    let cache = GQA_PIPELINES.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(pipeline) = cache.lock().unwrap().get(&(device.id(), name)) {
        return Ok(pipeline.clone());
    }
    let options = MTLCompileOptions::new();
    options.setMathMode(MTLMathMode::Safe);
    let library = device
        .metal_device()
        .new_library_with_source(SDPA_F16KV_GQA_MSL, Some(&options))
        .map_err(candle_core::Error::wrap)?;
    let function = library
        .get_function(name, None)
        .map_err(candle_core::Error::wrap)?;
    let compiled = device
        .metal_device()
        .new_compute_pipeline_state_with_function(&function)
        .map_err(candle_core::Error::wrap)?;
    let mut cache = cache.lock().unwrap();
    Ok(cache.entry((device.id(), name)).or_insert(compiled).clone())
}

fn gqa_kernel_spec(
    head_dim: usize,
    gqa: usize,
) -> Option<(&'static str, &'static str, usize, usize)> {
    match head_dim {
        256 if gqa.is_multiple_of(2) => Some((
            "dinf_sdpa_f16kv_gqa_pass1_256_g2",
            "dinf_sdpa_f16kv_gqa_combine_256",
            2,
            8,
        )),
        512 if gqa.is_multiple_of(4) => Some((
            "dinf_sdpa_f16kv_gqa_pass1_512_g4",
            "dinf_sdpa_f16kv_gqa_combine_512",
            4,
            4,
        )),
        512 if gqa.is_multiple_of(2) => Some((
            "dinf_sdpa_f16kv_gqa_pass1_512_g2",
            "dinf_sdpa_f16kv_gqa_combine_512",
            2,
            4,
        )),
        _ => None,
    }
}

/// GQA-grouped single-query decode attention over an F16 KV cache for wide
/// head dims (`D = 256` and `D = 512`), reading each KV row once per query-head
/// tile and emitting F32 `[batch, q_heads, 1, D]` directly.
pub(crate) fn try_decode_gqa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
) -> Result<Option<Tensor>> {
    if !q.device().is_metal()
        || !q.device().same_device(k.device())
        || !q.device().same_device(v.device())
        || k.dtype() != DType::F16
        || v.dtype() != DType::F16
        || !matches!(q.dtype(), DType::F32 | DType::F16)
        || [q, k, v].iter().any(|t| t.rank() != 4)
        || !scale.is_finite()
        || scale <= 0.0
    {
        return Ok(None);
    }
    let (batch, q_heads, q_seq, head_dim) = q.dims4()?;
    let (k_batch, kv_heads, kv_seq, k_dim) = k.dims4()?;
    if batch == 0
        || q_heads == 0
        || q_seq != 1
        || kv_seq == 0
        || k.dims4()? != v.dims4()?
        || k_batch != batch
        || k_dim != head_dim
        || kv_heads == 0
        || !q_heads.is_multiple_of(kv_heads)
        || gqa_kernel_spec(head_dim, q_heads / kv_heads).is_none()
        || u32::try_from(kv_seq).is_err()
        || u32::try_from(q_heads).is_err()
        || u32::try_from(k.stride()[0]).is_err()
        || u32::try_from(k.stride()[1]).is_err()
        || u32::try_from(v.stride()[0]).is_err()
        || u32::try_from(v.stride()[1]).is_err()
    {
        return Ok(None);
    }
    for t in [k, v] {
        let stride = t.stride();
        if stride[3] != 1 || stride[2] != head_dim {
            return Ok(None);
        }
    }
    let q = q.to_dtype(DType::F32)?.contiguous()?;
    let output = q.apply_op3_no_bwd(
        k,
        v,
        &DecodeSdpaGqa {
            scale,
            k_strides: [k.stride()[0], k.stride()[1]],
            v_strides: [v.stride()[0], v.stride()[1]],
        },
    )?;
    Ok(Some(output))
}

struct DecodeSdpaGqa {
    scale: f32,
    k_strides: [usize; 2],
    v_strides: [usize; 2],
}

impl CustomOp3 for DecodeSdpaGqa {
    fn name(&self) -> &'static str {
        "dinf-sdpa-f16kv-gqa-decode"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("GQA F16-cache decode attention is only dispatched on Metal")
    }

    fn metal_fwd(
        &self,
        q: &MetalStorage,
        q_layout: &Layout,
        k: &MetalStorage,
        k_layout: &Layout,
        v: &MetalStorage,
        v_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let (batch, q_heads, _, head_dim) = q_layout.shape().dims4()?;
        let (_, kv_heads, kv_seq, _) = k_layout.shape().dims4()?;
        if q.dtype() != DType::F32
            || k.dtype() != DType::F16
            || v.dtype() != DType::F16
            || !q_layout.is_contiguous()
            || k_layout.stride()[..2] != self.k_strides
            || v_layout.stride()[..2] != self.v_strides
            || k_layout.stride()[2..] != [head_dim, 1]
            || v_layout.stride()[2..] != [head_dim, 1]
            || q.device().id() != k.device().id()
            || q.device().id() != v.device().id()
        {
            candle_core::bail!("GQA F16-cache decode attention tensor metadata changed")
        }
        let gqa = q_heads / kv_heads;
        let (pass1_name, combine_name, gqa_tile, sg) = gqa_kernel_spec(head_dim, gqa)
            .ok_or_else(|| candle_core::Error::Msg("unsupported GQA decode geometry".into()))?;
        let to_u32 = |value: usize| {
            u32::try_from(value).map_err(|_| {
                candle_core::Error::Msg("GQA decode attention geometry exceeds u32".into())
            })
        };
        let keys_per_split = if head_dim == 256 { 128usize } else { 64usize };
        let num_splits = kv_seq.div_ceil(keys_per_split).clamp(1, 32);
        let rows = batch
            .checked_mul(q_heads)
            .ok_or_else(|| candle_core::Error::Msg("GQA decode row count overflow".into()))?;
        let out_elems = rows
            .checked_mul(head_dim)
            .ok_or_else(|| candle_core::Error::Msg("GQA decode output buffer overflow".into()))?;
        let device = q.device();
        let output = device
            .new_buffer_builder()
            .with_size_for(out_elems, DType::F32)
            .with_label("dinf-sdpa-f16kv-gqa-output")
            .build()?;
        let (partials, sums, maxs) = if num_splits > 1 {
            let partial_elems = out_elems
                .checked_mul(num_splits)
                .ok_or_else(|| candle_core::Error::Msg("GQA partials overflow".into()))?;
            let stat_elems = rows
                .checked_mul(num_splits)
                .ok_or_else(|| candle_core::Error::Msg("GQA stats overflow".into()))?;
            (
                Some(
                    device
                        .new_buffer_builder()
                        .with_size_for(partial_elems, DType::F32)
                        .with_label("dinf-sdpa-f16kv-gqa-partials")
                        .build()?,
                ),
                Some(
                    device
                        .new_buffer_builder()
                        .with_size_for(stat_elems, DType::F32)
                        .with_label("dinf-sdpa-f16kv-gqa-sums")
                        .build()?,
                ),
                Some(
                    device
                        .new_buffer_builder()
                        .with_size_for(stat_elems, DType::F32)
                        .with_label("dinf-sdpa-f16kv-gqa-maxs")
                        .build()?,
                ),
            )
        } else {
            (None, None, None)
        };
        let f16 = DType::F16.size_in_bytes();
        let q_offset_bytes = q_layout.start_offset() * DType::F32.size_in_bytes();
        let k_offset_bytes = k_layout.start_offset() * f16;
        let v_offset_bytes = v_layout.start_offset() * f16;
        {
            let pipeline = gqa_pipeline(device, pass1_name)?;
            let encoder = device.command_encoder()?;
            encoder.set_label("dinf-sdpa-f16kv-gqa-pass1");
            encoder.set_compute_pipeline_state(&pipeline);
            let e: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
            e.set_input_buffer(0, Some(q.buffer()), q_offset_bytes);
            e.set_input_buffer(1, Some(k.buffer()), k_offset_bytes);
            e.set_input_buffer(2, Some(v.buffer()), v_offset_bytes);
            e.set_output_buffer(3, Some(partials.as_ref().unwrap_or(&output)), 0);
            e.set_output_buffer(4, Some(sums.as_ref().unwrap_or(&output)), 0);
            e.set_output_buffer(5, Some(maxs.as_ref().unwrap_or(&output)), 0);
            e.set_bytes(6, &to_u32(kv_seq)?);
            e.set_bytes(7, &to_u32(gqa)?);
            e.set_bytes(8, &to_u32(q_heads)?);
            e.set_bytes(9, &to_u32(self.k_strides[1])?);
            e.set_bytes(10, &to_u32(self.v_strides[1])?);
            e.set_bytes(11, &to_u32(self.k_strides[0])?);
            e.set_bytes(12, &to_u32(self.v_strides[0])?);
            e.set_bytes(13, &to_u32(num_splits)?);
            e.set_bytes(14, &self.scale);
            e.dispatch_thread_groups(
                objc2_metal::MTLSize {
                    width: num_splits,
                    height: q_heads / gqa_tile,
                    depth: batch,
                },
                objc2_metal::MTLSize {
                    width: sg * 32,
                    height: 1,
                    depth: 1,
                },
            );
        }
        if let (Some(partials), Some(sums), Some(maxs)) = (&partials, &sums, &maxs) {
            let pipeline = gqa_pipeline(device, combine_name)?;
            let encoder = device.command_encoder()?;
            encoder.set_label("dinf-sdpa-f16kv-gqa-combine");
            encoder.set_compute_pipeline_state(&pipeline);
            let e: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
            e.set_input_buffer(0, Some(partials), 0);
            e.set_input_buffer(1, Some(sums), 0);
            e.set_input_buffer(2, Some(maxs), 0);
            e.set_output_buffer(3, Some(&output), 0);
            e.set_bytes(4, &to_u32(num_splits)?);
            e.dispatch_thread_groups(
                objc2_metal::MTLSize {
                    width: 1,
                    height: rows,
                    depth: 1,
                },
                objc2_metal::MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Ok((
            MetalStorage::new(output, device.clone(), out_elems, DType::F32),
            Shape::from((batch, q_heads, 1, head_dim)),
        ))
    }
}

fn prefill_pipeline(
    device: &candle_core::MetalDevice,
    name: &'static str,
) -> Result<ComputePipeline> {
    use objc2_metal::{MTLCompileOptions, MTLLanguageVersion, MTLMathMode};
    static PREFILL: OnceLock<Mutex<HashMap<(DeviceId, &'static str), ComputePipeline>>> =
        OnceLock::new();
    let cache = PREFILL.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(pipeline) = cache.lock().unwrap().get(&(device.id(), name)) {
        return Ok(pipeline.clone());
    }
    let options = MTLCompileOptions::new();
    options.setLanguageVersion(MTLLanguageVersion::Version4_0);
    options.setMathMode(MTLMathMode::Safe);
    let library = device
        .metal_device()
        .new_library_with_source(SDPA_F16KV_PREFILL_MSL, Some(&options))
        .map_err(candle_core::Error::wrap)?;
    let function = library
        .get_function(name, None)
        .map_err(candle_core::Error::wrap)?;
    let compiled = device
        .metal_device()
        .new_compute_pipeline_state_with_function(&function)
        .map_err(candle_core::Error::wrap)?;
    let mut cache = cache.lock().unwrap();
    Ok(cache.entry((device.id(), name)).or_insert(compiled).clone())
}

fn supports_tensor_prefill(device: &candle_core::MetalDevice) -> bool {
    use objc2_metal::{MTLDevice, MTLGPUFamily};
    device
        .metal_device()
        .as_ref()
        .supportsFamily(MTLGPUFamily::Metal4)
}

/// Causal attention for a prompt chunk of `q_len` rows over an F16 cache of
/// `kv_len >= q_len` rows (the chunk's own keys last). Shapes as in
/// [`try_decode`]; returns F32 `[batch, heads, q_len, D]` (a transposed view
/// of token-major storage, so merging heads needs no copy), or `None` when the
/// device or geometry is unsupported.
pub(crate) fn try_prefill(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
) -> Result<Option<Tensor>> {
    if !q.device().is_metal()
        || !q.device().same_device(k.device())
        || !q.device().same_device(v.device())
        || k.dtype() != DType::F16
        || v.dtype() != DType::F16
        || !matches!(q.dtype(), DType::F32 | DType::F16)
        || [q, k, v].iter().any(|t| t.rank() != 4)
        || !scale.is_finite()
        || scale <= 0.0
        || !supports_tensor_prefill(q.device().as_metal_device()?)
    {
        return Ok(None);
    }
    let (batch, q_heads, q_len, head_dim) = q.dims4()?;
    let (k_batch, kv_heads, kv_len, k_dim) = k.dims4()?;
    if batch == 0
        || q_heads == 0
        || q_len == 0
        || kv_len < q_len
        || k.dims4()? != v.dims4()?
        || k_batch != batch
        || k_dim != head_dim
        || kv_heads == 0
        || !q_heads.is_multiple_of(kv_heads)
        || !matches!(head_dim, 64 | 128)
        || i32::try_from(q_heads / kv_heads).is_err()
        || i32::try_from(q_len).is_err()
        || i32::try_from(kv_len).is_err()
        || i32::try_from(q_heads).is_err()
        || u32::try_from(k.stride()[0]).is_err()
        || u32::try_from(k.stride()[1]).is_err()
        || u32::try_from(v.stride()[0]).is_err()
        || u32::try_from(v.stride()[1]).is_err()
    {
        return Ok(None);
    }
    for t in [k, v] {
        let stride = t.stride();
        if stride[3] != 1 || stride[2] != head_dim {
            return Ok(None);
        }
    }
    // Q is staged as half (the rounding the widened F32 path also applies).
    let q = q.to_dtype(DType::F16)?.contiguous()?;
    let output = q.apply_op3_no_bwd(
        k,
        v,
        &PrefillSdpa {
            scale,
            k_strides: [k.stride()[0], k.stride()[1]],
            v_strides: [v.stride()[0], v.stride()[1]],
        },
    )?;
    // Stored token-major; return the [batch, heads, q_len, D] view.
    Ok(Some(output.transpose(1, 2)?))
}

struct PrefillSdpa {
    scale: f32,
    k_strides: [usize; 2],
    v_strides: [usize; 2],
}

impl CustomOp3 for PrefillSdpa {
    fn name(&self) -> &'static str {
        "dinf-sdpa-f16kv-prefill"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("F16-cache prefill attention is only dispatched on Metal")
    }

    fn metal_fwd(
        &self,
        q: &MetalStorage,
        q_layout: &Layout,
        k: &MetalStorage,
        k_layout: &Layout,
        v: &MetalStorage,
        v_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let (batch, q_heads, q_len, head_dim) = q_layout.shape().dims4()?;
        let (_, kv_heads, kv_len, _) = k_layout.shape().dims4()?;
        if q.dtype() != DType::F16
            || k.dtype() != DType::F16
            || v.dtype() != DType::F16
            || !q_layout.is_contiguous()
            || k_layout.stride()[..2] != self.k_strides
            || v_layout.stride()[..2] != self.v_strides
            || k_layout.stride()[2..] != [head_dim, 1]
            || v_layout.stride()[2..] != [head_dim, 1]
            || q.device().id() != k.device().id()
            || q.device().id() != v.device().id()
        {
            candle_core::bail!("F16-cache prefill attention tensor metadata changed")
        }
        let name = match head_dim {
            64 => "dinf_sdpa_f16kv_prefill_64",
            128 => "dinf_sdpa_f16kv_prefill_128",
            _ => candle_core::bail!("F16-cache prefill attention head dimension"),
        };
        let to_u32 = |value: usize| {
            u32::try_from(value).map_err(|_| {
                candle_core::Error::Msg("prefill attention geometry exceeds u32".into())
            })
        };
        let to_i32 = |value: usize| {
            i32::try_from(value).map_err(|_| {
                candle_core::Error::Msg("prefill attention geometry exceeds i32".into())
            })
        };
        let elements = batch
            .checked_mul(q_heads)
            .and_then(|v| v.checked_mul(q_len))
            .and_then(|v| v.checked_mul(head_dim))
            .ok_or_else(|| {
                candle_core::Error::Msg("prefill attention output buffer overflow".into())
            })?;
        let device = q.device();
        let output = device
            .new_buffer_builder()
            .with_size_for(elements, DType::F32)
            .with_label("dinf-sdpa-f16kv-prefill")
            .build()?;
        let pipeline = prefill_pipeline(device, name)?;
        let encoder = device.command_encoder()?;
        encoder.set_label("dinf-sdpa-f16kv-prefill");
        encoder.set_compute_pipeline_state(&pipeline);
        let e: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        let f16 = DType::F16.size_in_bytes();
        let q_offset_bytes = q_layout
            .start_offset()
            .checked_mul(f16)
            .ok_or_else(|| candle_core::Error::Msg("prefill query byte offset overflow".into()))?;
        let k_offset_bytes = k_layout
            .start_offset()
            .checked_mul(f16)
            .ok_or_else(|| candle_core::Error::Msg("prefill key byte offset overflow".into()))?;
        let v_offset_bytes = v_layout
            .start_offset()
            .checked_mul(f16)
            .ok_or_else(|| candle_core::Error::Msg("prefill value byte offset overflow".into()))?;
        e.set_input_buffer(0, Some(q.buffer()), q_offset_bytes);
        e.set_input_buffer(1, Some(k.buffer()), k_offset_bytes);
        e.set_input_buffer(2, Some(v.buffer()), v_offset_bytes);
        e.set_output_buffer(3, Some(&output), 0);
        e.set_bytes(4, &to_i32(q_heads / kv_heads)?);
        e.set_bytes(5, &to_i32(q_len)?);
        e.set_bytes(6, &to_i32(kv_len)?);
        e.set_bytes(7, &to_u32(self.k_strides[1])?);
        e.set_bytes(8, &to_u32(self.v_strides[1])?);
        e.set_bytes(9, &to_u32(self.k_strides[0])?);
        e.set_bytes(10, &to_u32(self.v_strides[0])?);
        e.set_bytes(11, &to_i32(q_heads)?);
        e.set_bytes(12, &self.scale);
        // Scores in float, P in half, the P V tile in float (32 query rows).
        let shared = 32 * 32 * 4 + 32 * 32 * 4 + 32 * head_dim * 4;
        e.set_threadgroup_memory_length(0, shared);
        e.dispatch_thread_groups(
            objc2_metal::MTLSize {
                width: q_len.div_ceil(32),
                height: q_heads,
                depth: batch,
            },
            objc2_metal::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        Ok((
            MetalStorage::new(output, device.clone(), elements, DType::F32),
            Shape::from((batch, q_len, q_heads, head_dim)),
        ))
    }
}

// ── Fused 8-bit quantized KV attention (TurboQuant rotated 8-bit records) ───
//
// Each packed record holds `D` unsigned bytes (`int8(q) ^ 0x80 == q + 128`,
// where `q in [-127, 127]`) followed by a little-endian `f32` L2 norm
// (`record_bytes = D + 4`). The rotated vector represented by a record is:
//   x_rot[j] = (norm >= 1e-10) ? (float(byte[j]) - 128.0) * norm * (4 / (127 * sqrt(D))) : 0.
//
// Because the per-vector scale is constant across all `D` coordinates, we keep
// keys and values packed in 8-bit device memory and dequantize directly in
// registers/threadgroup tiles without ever materializing a dense F16 KV buffer.
// Queries are rotated once before dispatch and outputs are unrotated once after.
const SDPA_Q8KV_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

constant constexpr int Q8_BLOCKS = 32;
constant constexpr float Q8_INV_QUANT_SCALE = 4.0f / 127.0f;

template <int D>
[[kernel]] void dinf_sdpa_q8kv_decode_pass1(
    const device float* queries [[buffer(0)]],
    const device uchar* keys [[buffer(1)]],
    const device uchar* values [[buffer(2)]],
    device float* out [[buffer(3)]],
    device float* sums [[buffer(4)]],
    device float* maxs [[buffer(5)]],
    constant int& gqa_factor [[buffer(6)]],
    constant int& N [[buffer(7)]],
    constant uint& k_head_stride [[buffer(8)]],
    constant uint& v_head_stride [[buffer(9)]],
    constant uint& k_batch_stride [[buffer(10)]],
    constant uint& v_batch_stride [[buffer(11)]],
    constant int& q_heads [[buffer(12)]],
    constant float& scale [[buffer(13)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int BN = 8;
  constexpr int BD = 32;
  constexpr int elem_per_thread = D / BD;
  constexpr ulong record_bytes = ulong(D + 4);
  const float inv_scale_sqrt_d = Q8_INV_QUANT_SCALE * rsqrt(float(D));

  float q[elem_per_thread];
  float o[elem_per_thread];

  threadgroup float outputs[BN * BD];
  threadgroup float max_scores[BN];
  threadgroup float sum_exp_scores[BN];

  const int block_idx = int(tid.z);
  const int head_idx = int(tid.y);
  const int batch = int(tid.x);
  const int kv_head_idx = head_idx / gqa_factor;
  const int row = batch * q_heads + head_idx;
  const int lane_off = int(simd_lid) * elem_per_thread;

  const device float* q_ptr = queries + ulong(row) * D + lane_off;
  const device uchar* k_base =
      keys + ulong(batch) * k_batch_stride + ulong(kv_head_idx) * k_head_stride;
  const device uchar* v_base =
      values + ulong(batch) * v_batch_stride + ulong(kv_head_idx) * v_head_stride;
  device float* out_ptr =
      out + (ulong(row) * Q8_BLOCKS + ulong(block_idx)) * D + lane_off;
  device float* sum_ptr = sums + ulong(row) * Q8_BLOCKS + ulong(block_idx);
  device float* max_ptr = maxs + ulong(row) * Q8_BLOCKS + ulong(block_idx);

  const float q_factor = scale * inv_scale_sqrt_d;
  for (int i = 0; i < elem_per_thread; i++) {
    q[i] = q_factor * q_ptr[i];
    o[i] = 0.0f;
  }

  float max_score = 0.0f;
  bool has_score = false;
  float sum_exp_score = 0.0f;
  for (int i = block_idx * BN + int(simd_gid); i < N; i += Q8_BLOCKS * BN) {
    const device uchar* k_rec = k_base + ulong(i) * record_bytes;
    const device uchar* v_rec = v_base + ulong(i) * record_bytes;
    const float k_norm = *reinterpret_cast<const device float*>(k_rec + D);
    const float k_scale = (isfinite(k_norm) && k_norm >= 1.0e-10f) ? k_norm : 0.0f;

    float score = 0.0f;
    if (elem_per_thread >= 4) {
      for (int j = 0; j < elem_per_thread; j += 4) {
        const uchar4 kb = *reinterpret_cast<const device uchar4*>(k_rec + lane_off + j);
        const float4 kf = float4(kb) - 128.0f;
        score += q[j] * kf.x + q[j + 1] * kf.y + q[j + 2] * kf.z + q[j + 3] * kf.w;
      }
    } else {
      const uchar2 kb = *reinterpret_cast<const device uchar2*>(k_rec + lane_off);
      const float2 kf = float2(kb) - 128.0f;
      score += q[0] * kf.x + q[1] * kf.y;
    }
    score = simd_sum(score) * k_scale;

    const float new_max = has_score ? max(max_score, score) : score;
    const float factor = has_score ? fast::exp(max_score - new_max) : 0.0f;
    const float exp_score = fast::exp(score - new_max);
    max_score = new_max;
    has_score = true;
    sum_exp_score = sum_exp_score * factor + exp_score;

    const float v_norm = *reinterpret_cast<const device float*>(v_rec + D);
    const float v_weight = (isfinite(v_norm) && v_norm >= 1.0e-10f)
        ? (exp_score * v_norm * inv_scale_sqrt_d) : 0.0f;
    if (elem_per_thread >= 4) {
      for (int j = 0; j < elem_per_thread; j += 4) {
        const uchar4 vb = *reinterpret_cast<const device uchar4*>(v_rec + lane_off + j);
        const float4 vf = float4(vb) - 128.0f;
        o[j]     = fma(v_weight, vf.x, o[j] * factor);
        o[j + 1] = fma(v_weight, vf.y, o[j + 1] * factor);
        o[j + 2] = fma(v_weight, vf.z, o[j + 2] * factor);
        o[j + 3] = fma(v_weight, vf.w, o[j + 3] * factor);
      }
    } else {
      const uchar2 vb = *reinterpret_cast<const device uchar2*>(v_rec + lane_off);
      const float2 vf = float2(vb) - 128.0f;
      o[0] = fma(v_weight, vf.x, o[0] * factor);
      o[1] = fma(v_weight, vf.y, o[1] * factor);
    }
  }

  if (simd_lid == 0) {
    max_scores[simd_gid] = max_score;
    sum_exp_scores[simd_gid] = sum_exp_score;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float my_sum = (simd_lid < BN) ? sum_exp_scores[simd_lid] : 0.0f;
  const float my_max = (my_sum > 0.0f) ? max_scores[simd_lid] : -INFINITY;
  const float new_max = simd_max(my_max);
  const float factor = (my_sum > 0.0f) ? fast::exp(my_max - new_max) : 0.0f;
  const float total_sum = simd_sum(my_sum * factor);
  if (simd_gid == 0 && simd_lid == 0) {
    sum_ptr[0] = total_sum;
    max_ptr[0] = new_max;
  }
  const float sg_scale = (sum_exp_scores[simd_gid] > 0.0f)
      ? fast::exp(max_scores[simd_gid] - new_max) : 0.0f;
  for (int i = 0; i < elem_per_thread; i++) {
    outputs[simd_lid * BN + simd_gid] = o[i] * sg_scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0) {
      float output = outputs[simd_lid * BN];
      for (int j = 1; j < BN; j++) {
        output += outputs[simd_lid * BN + j];
      }
      out_ptr[i] = output;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template <int D>
[[kernel]] void dinf_sdpa_q8kv_decode_pass2(
    const device float* partials [[buffer(0)]],
    const device float* sums [[buffer(1)]],
    const device float* maxs [[buffer(2)]],
    device float* out [[buffer(3)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int BN = 32;
  constexpr int BD = 32;
  constexpr int elem_per_thread = D / BD;

  float o[elem_per_thread];
  threadgroup float outputs[BN * BD];

  const ulong row = ulong(tid.y);
  partials += (row * Q8_BLOCKS + ulong(simd_gid)) * D + ulong(simd_lid) * elem_per_thread;
  sums += row * Q8_BLOCKS;
  maxs += row * Q8_BLOCKS;
  out += row * D + ulong(simd_gid) * elem_per_thread;

  const float my_sum = sums[simd_lid];
  const float my_max = (my_sum > 0.0f) ? maxs[simd_lid] : -INFINITY;
  const float new_max = simd_max(my_max);
  const float factor = (my_sum > 0.0f) ? fast::exp(my_max - new_max) : 0.0f;
  const float sum_exp_score = simd_sum(my_sum * factor);
  const float inv_sum = (sum_exp_score > 0.0f) ? (1.0f / sum_exp_score) : 0.0f;

  for (int i = 0; i < elem_per_thread; i++) {
    o[i] = partials[i];
  }
  for (int i = 0; i < elem_per_thread; i++) {
    outputs[simd_lid * BD + simd_gid] = o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor) * inv_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (simd_lid == 0) {
    for (int i = 0; i < elem_per_thread; i++) {
      out[i] = o[i];
    }
  }
}

struct Q8PrefillParams {
  uint q_len;
  uint kv_len;
  uint q_heads;
  uint gqa_factor;
  uint k_head_stride;
  uint v_head_stride;
  uint k_batch_stride;
  uint v_batch_stride;
  uint causal;
  uint splits;
  float scale;
};

// Tiled causal/non-causal flash attention over packed 8-bit KV records using
// standard Metal simdgroup_float8x8 matrix operations (no dense F16 KV buffer).
// Supports both large prefill chunks (splits == 1) and small speculative
// verification passes over long caches (splits > 1, merged by the companion
// merge kernel).
template <int D>
[[kernel]] void dinf_sdpa_q8kv_prefill(
    const device float* queries [[buffer(0)]],
    const device uchar* keys [[buffer(1)]],
    const device uchar* values [[buffer(2)]],
    device float* out [[buffer(3)]],
    device float2* row_stats [[buffer(4)]],
    constant Q8PrefillParams& p [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]],
    ushort simd_gid [[simdgroup_index_in_threadgroup]]) {
  constexpr int BQ = 32;
  constexpr int BK = 32;
  constexpr int KC = 32;
  constexpr int KT_STRIDE = 33;  // +1 float padding avoids shared bank conflicts
  constexpr int ROW_THREADS = 8; // 256 threads / 32 query rows
  constexpr int CHUNKS = D / KC;
  constexpr int COLS = D / ROW_THREADS; // 4 floats per chunk
  constexpr ulong record_bytes = ulong(D + 4);
  const float inv_scale_sqrt_d = Q8_INV_QUANT_SCALE * rsqrt(float(D));

  // Shared memory footprint: ~12.4 KiB independent of head_dim D.
  // `tile_a` holds Q[32,32] during QK^T and V[32,32] during PV.
  // `tile_b` holds K^T[32,33] during QK^T and PV[32,32] during PV.
  // `s_tile` holds S[32,32] after QK^T and scaled P[32,32] during PV.
  threadgroup float tile_a[BQ * KC];
  threadgroup float tile_b[KC * KT_STRIDE];
  threadgroup float s_tile[BQ * BK];
  threadgroup float k_scales[BK];
  threadgroup float v_scales[BK];

  const int splits = int(p.splits);
  const int q_tile = int(group.x) / splits;
  const int split = int(group.x) % splits;
  const int q_start = q_tile * BQ;
  const int head = int(group.y);
  const int batch = int(group.z);
  const int kv_head = head / int(p.gqa_factor);
  const int q_len = int(p.q_len);
  const int kv_len = int(p.kv_len);
  const int offset = kv_len - q_len;

  const ulong head_row_base = (ulong(batch) * p.q_heads + ulong(head)) * p.q_len;
  const device float* q_head = queries + head_row_base * D;
  const device uchar* k_head =
      keys + ulong(batch) * p.k_batch_stride + ulong(kv_head) * p.k_head_stride;
  const device uchar* v_head =
      values + ulong(batch) * p.v_batch_stride + ulong(kv_head) * p.v_head_stride;

  const int row = int(tid) / ROW_THREADS;
  const int sub = int(tid) % ROW_THREADS;
  const int q_row = q_start + row;
  const int visible_end = p.causal != 0u ? min(kv_len, offset + q_row + 1) : kv_len;
  const int tile_end =
      p.causal != 0u ? min(kv_len, offset + min(q_start + BQ, q_len)) : kv_len;

  const int total_blocks = (tile_end + BK - 1) / BK;
  const int per_split = (total_blocks + splits - 1) / splits;
  const int kb_begin = split * per_split * BK;
  const int kb_end = min(tile_end, kb_begin + per_split * BK);

  // 8 simdgroups cover the 32x32 tile as a 4x2 grid of 8x16 blocks.
  const int sg_m = (int(simd_gid) >> 1) * 8;
  const int sg_n = (int(simd_gid) & 1) * 16;

  float o[COLS];
  for (int c = 0; c < COLS; ++c) {
    o[c] = 0.0f;
  }
  float m = 0.0f;
  float l = 0.0f;

  const float k_factor = p.scale * inv_scale_sqrt_d;
  const int c4 = sub * 4;

  for (int kb = kb_begin; kb < kb_end; kb += BK) {
    // Load per-key and per-value scales for this 32-token tile once.
    if (tid < BK) {
      const int k_idx = kb + int(tid);
      if (k_idx < tile_end) {
        const float kn =
            *reinterpret_cast<const device float*>(k_head + ulong(k_idx) * record_bytes + D);
        const float vn =
            *reinterpret_cast<const device float*>(v_head + ulong(k_idx) * record_bytes + D);
        k_scales[tid] = (isfinite(kn) && kn >= 1.0e-10f) ? (kn * k_factor) : 0.0f;
        v_scales[tid] = (isfinite(vn) && vn >= 1.0e-10f) ? (vn * inv_scale_sqrt_d) : 0.0f;
      } else {
        k_scales[tid] = 0.0f;
        v_scales[tid] = 0.0f;
      }
    }

    // Phase 1: S = Q * K_int^T accumulated across D in 32-wide chunks.
    simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (int ch = 0; ch < CHUNKS; ++ch) {
      const int dc = ch * KC;
      // Load Q[q_start + row, dc + c4 .. +4] using packed_float4 (4-byte
      // aligned) so contiguous F32 query views with arbitrary start_offset stay
      // free of 16-byte alignment UB.
      if (q_row < q_len) {
        const float4 qv = float4(*reinterpret_cast<const device packed_float4*>(
            q_head + ulong(q_row) * D + dc + c4));
        tile_a[row * KC + c4 + 0] = qv.x;
        tile_a[row * KC + c4 + 1] = qv.y;
        tile_a[row * KC + c4 + 2] = qv.z;
        tile_a[row * KC + c4 + 3] = qv.w;
      } else {
        tile_a[row * KC + c4 + 0] = 0.0f;
        tile_a[row * KC + c4 + 1] = 0.0f;
        tile_a[row * KC + c4 + 2] = 0.0f;
        tile_a[row * KC + c4 + 3] = 0.0f;
      }

      // Load K_int[kb + row, dc + c4 .. +4] transposed into tile_b[d_local, k_local].
      const int k_idx = kb + row;
      if (k_idx < tile_end) {
        const uchar4 kb4 = *reinterpret_cast<const device uchar4*>(
            k_head + ulong(k_idx) * record_bytes + dc + c4);
        const float4 kf = float4(kb4) - 128.0f;
        tile_b[(c4 + 0) * KT_STRIDE + row] = kf.x;
        tile_b[(c4 + 1) * KT_STRIDE + row] = kf.y;
        tile_b[(c4 + 2) * KT_STRIDE + row] = kf.z;
        tile_b[(c4 + 3) * KT_STRIDE + row] = kf.w;
      } else {
        tile_b[(c4 + 0) * KT_STRIDE + row] = 0.0f;
        tile_b[(c4 + 1) * KT_STRIDE + row] = 0.0f;
        tile_b[(c4 + 2) * KT_STRIDE + row] = 0.0f;
        tile_b[(c4 + 3) * KT_STRIDE + row] = 0.0f;
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (int inner = 0; inner < KC; inner += 8) {
        simdgroup_float8x8 q_mat, k0, k1;
        simdgroup_load(q_mat, tile_a + sg_m * KC + inner, KC);
        simdgroup_load(k0, tile_b + inner * KT_STRIDE + sg_n, KT_STRIDE);
        simdgroup_load(k1, tile_b + inner * KT_STRIDE + sg_n + 8, KT_STRIDE);
        simdgroup_multiply_accumulate(s0, q_mat, k0, s0);
        simdgroup_multiply_accumulate(s1, q_mat, k1, s1);
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(s0, s_tile + sg_m * BK + sg_n, BK);
    simdgroup_store(s1, s_tile + sg_m * BK + sg_n + 8, BK);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Online softmax over the 32 keys; fold v_scales into P in place.
    float scores[4];
    bool valid[4];
    float tile_max = 0.0f;
    uint tile_any = 0u;
    for (int j = 0; j < 4; ++j) {
      const int col = c4 + j;
      valid[j] = (q_row < q_len) && (kb + col < visible_end);
      const float val = valid[j] ? (s_tile[row * BK + col] * k_scales[col]) : 0.0f;
      scores[j] = val;
      if (valid[j]) {
        tile_max = tile_any != 0u ? max(tile_max, val) : val;
        tile_any = 1u;
      }
    }
    for (ushort width = 4; width > 0; width >>= 1) {
      const float other_max = simd_shuffle_xor(tile_max, width);
      const uint other_any = simd_shuffle_xor(tile_any, width);
      if (other_any != 0u) {
        tile_max = tile_any != 0u ? max(tile_max, other_max) : other_max;
        tile_any = 1u;
      }
    }

    const bool had_valid = (l > 0.0f);
    const float new_m = tile_any != 0u ? (had_valid ? max(m, tile_max) : tile_max) : m;
    const float alpha = had_valid ? (tile_any != 0u ? exp(m - new_m) : 1.0f) : 0.0f;
    float partial = 0.0f;
    for (int j = 0; j < 4; ++j) {
      const int col = c4 + j;
      const float prob = valid[j] ? exp(scores[j] - new_m) : 0.0f;
      partial += prob;
      s_tile[row * BK + col] = prob * v_scales[col];
    }
    partial += simd_shuffle_xor(partial, 4);
    partial += simd_shuffle_xor(partial, 2);
    partial += simd_shuffle_xor(partial, 1);

    l = l * alpha + partial;
    m = new_m;
    for (int c = 0; c < COLS; ++c) {
      o[c] *= alpha;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 3: O += P_scaled * V_int across D in 32-wide column chunks.
    for (int ch = 0; ch < CHUNKS; ++ch) {
      const int dc = ch * KC;
      const int v_idx = kb + row;
      if (v_idx < tile_end) {
        const uchar4 vb4 = *reinterpret_cast<const device uchar4*>(
            v_head + ulong(v_idx) * record_bytes + dc + c4);
        const float4 vf = float4(vb4) - 128.0f;
        tile_a[row * KC + c4 + 0] = vf.x;
        tile_a[row * KC + c4 + 1] = vf.y;
        tile_a[row * KC + c4 + 2] = vf.z;
        tile_a[row * KC + c4 + 3] = vf.w;
      } else {
        tile_a[row * KC + c4 + 0] = 0.0f;
        tile_a[row * KC + c4 + 1] = 0.0f;
        tile_a[row * KC + c4 + 2] = 0.0f;
        tile_a[row * KC + c4 + 3] = 0.0f;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8>(0.0f);
      simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8>(0.0f);
      for (int inner = 0; inner < BK; inner += 8) {
        simdgroup_float8x8 p_mat, v0, v1;
        simdgroup_load(p_mat, s_tile + sg_m * BK + inner, BK);
        simdgroup_load(v0, tile_a + inner * KC + sg_n, KC);
        simdgroup_load(v1, tile_a + inner * KC + sg_n + 8, KC);
        simdgroup_multiply_accumulate(acc0, p_mat, v0, acc0);
        simdgroup_multiply_accumulate(acc1, p_mat, v1, acc1);
      }
      simdgroup_store(acc0, tile_b + sg_m * KC + sg_n, KC);
      simdgroup_store(acc1, tile_b + sg_m * KC + sg_n + 8, KC);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int o_base = ch * 4;
      o[o_base + 0] += tile_b[row * KC + c4 + 0];
      o[o_base + 1] += tile_b[row * KC + c4 + 1];
      o[o_base + 2] += tile_b[row * KC + c4 + 2];
      o[o_base + 3] += tile_b[row * KC + c4 + 3];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (q_row < q_len) {
    const ulong global_row = head_row_base + ulong(q_row);
    if (splits > 1) {
      device float* o_row = out + (global_row * ulong(splits) + ulong(split)) * D;
      for (int ch = 0; ch < CHUNKS; ++ch) {
        const int col = ch * KC + c4;
        const int o_base = ch * 4;
        o_row[col + 0] = o[o_base + 0];
        o_row[col + 1] = o[o_base + 1];
        o_row[col + 2] = o[o_base + 2];
        o_row[col + 3] = o[o_base + 3];
      }
      if (sub == 0) {
        row_stats[global_row * ulong(splits) + ulong(split)] = float2(m, l);
      }
    } else {
      device float* o_row = out + global_row * D;
      const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
      for (int ch = 0; ch < CHUNKS; ++ch) {
        const int col = ch * KC + c4;
        const int o_base = ch * 4;
        o_row[col + 0] = o[o_base + 0] * inv_l;
        o_row[col + 1] = o[o_base + 1] * inv_l;
        o_row[col + 2] = o[o_base + 2] * inv_l;
        o_row[col + 3] = o[o_base + 3] * inv_l;
      }
    }
  }
}

[[kernel]] void dinf_sdpa_q8kv_prefill_merge(
    const device float* partials [[buffer(0)]],
    const device float2* row_stats [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& elements [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant uint& splits [[buffer(5)]],
    uint index [[thread_position_in_grid]]) {
  if (index >= elements) {
    return;
  }
  const ulong row = ulong(index) / ulong(dim);
  const ulong d = ulong(index) % ulong(dim);
  const device float2* stats = row_stats + row * ulong(splits);
  float row_max = 0.0f;
  bool has_row_max = false;
  for (uint s = 0; s < splits; ++s) {
    if (stats[s].y > 0.0f) {
      row_max = has_row_max ? max(row_max, stats[s].x) : stats[s].x;
      has_row_max = true;
    }
  }
  float sum = 0.0f;
  float value = 0.0f;
  const device float* partial = partials + row * ulong(splits) * ulong(dim) + d;
  for (uint s = 0; s < splits; ++s) {
    if (stats[s].y > 0.0f) {
      const float weight = exp(stats[s].x - row_max);
      sum += weight * stats[s].y;
      value += weight * partial[ulong(s) * ulong(dim)];
    }
  }
  out[index] = sum > 0.0f ? (value / sum) : 0.0f;
}

template [[host_name("dinf_sdpa_q8kv_decode_pass1_64")]] [[kernel]] decltype(dinf_sdpa_q8kv_decode_pass1<64>) dinf_sdpa_q8kv_decode_pass1<64>;
template [[host_name("dinf_sdpa_q8kv_decode_pass1_128")]] [[kernel]] decltype(dinf_sdpa_q8kv_decode_pass1<128>) dinf_sdpa_q8kv_decode_pass1<128>;
template [[host_name("dinf_sdpa_q8kv_decode_pass1_256")]] [[kernel]] decltype(dinf_sdpa_q8kv_decode_pass1<256>) dinf_sdpa_q8kv_decode_pass1<256>;
template [[host_name("dinf_sdpa_q8kv_decode_pass1_512")]] [[kernel]] decltype(dinf_sdpa_q8kv_decode_pass1<512>) dinf_sdpa_q8kv_decode_pass1<512>;

template [[host_name("dinf_sdpa_q8kv_decode_pass2_64")]] [[kernel]] decltype(dinf_sdpa_q8kv_decode_pass2<64>) dinf_sdpa_q8kv_decode_pass2<64>;
template [[host_name("dinf_sdpa_q8kv_decode_pass2_128")]] [[kernel]] decltype(dinf_sdpa_q8kv_decode_pass2<128>) dinf_sdpa_q8kv_decode_pass2<128>;
template [[host_name("dinf_sdpa_q8kv_decode_pass2_256")]] [[kernel]] decltype(dinf_sdpa_q8kv_decode_pass2<256>) dinf_sdpa_q8kv_decode_pass2<256>;
template [[host_name("dinf_sdpa_q8kv_decode_pass2_512")]] [[kernel]] decltype(dinf_sdpa_q8kv_decode_pass2<512>) dinf_sdpa_q8kv_decode_pass2<512>;

template [[host_name("dinf_sdpa_q8kv_prefill_64")]] [[kernel]] decltype(dinf_sdpa_q8kv_prefill<64>) dinf_sdpa_q8kv_prefill<64>;
template [[host_name("dinf_sdpa_q8kv_prefill_128")]] [[kernel]] decltype(dinf_sdpa_q8kv_prefill<128>) dinf_sdpa_q8kv_prefill<128>;
template [[host_name("dinf_sdpa_q8kv_prefill_256")]] [[kernel]] decltype(dinf_sdpa_q8kv_prefill<256>) dinf_sdpa_q8kv_prefill<256>;
template [[host_name("dinf_sdpa_q8kv_prefill_512")]] [[kernel]] decltype(dinf_sdpa_q8kv_prefill<512>) dinf_sdpa_q8kv_prefill<512>;
"#;

static Q8_PIPELINES: OnceLock<Mutex<HashMap<(DeviceId, &'static str), ComputePipeline>>> =
    OnceLock::new();

// Attention over packed 8-bit KV records on Metal 4 tensor operations. The
// matrix units read the records' unsigned bytes in place: a record is `D`
// bytes holding `value + 128` and then its F32 norm, so each product is
// corrected by 128 times the other operand's row sum. Queries are half, as
// for an F16 cache; scores and value weights stay F32. Tiling, the two passes
// over the keys, packing of the query heads that share a key/value head and
// key splits follow `flash_attention_metal.rs`.
const SDPA_Q8KV_TENSOR_MSL: &str = r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

struct Q8TensorParams {
    uint q_len;
    uint kv_len;
    uint q_heads;
    uint gqa_factor;
    uint k_head_stride;
    uint v_head_stride;
    uint k_batch_stride;
    uint v_batch_stride;
    uint causal;
    uint splits;
    float scale;
    // Query heads that share one tile's rows: 1, or `gqa_factor` when packed.
    uint pack;
};

constant constexpr int Q8T_BQ = 32;
constant constexpr int Q8T_BK = 64;
constant constexpr int Q8T_PARTS = 8;
constant constexpr int Q8T_COLS = Q8T_BK / Q8T_PARTS;
constant constexpr float Q8T_MASKED = -1.0e30f;
constant constexpr float Q8T_INV_QUANT_SCALE = 4.0f / 127.0f;

// Loads the block's key and value scales and leaves its raw scores
// (query times unsigned key bytes) in `s_data`.
#define Q8T_SCORES(kb)                                                          \
    {                                                                           \
        if (tid < Q8T_BK) {                                                     \
            const int key = (kb) + int(tid);                                    \
            float kn = 0.0f;                                                    \
            float vn = 0.0f;                                                    \
            if (key < kv_len) {                                                 \
                kn = *reinterpret_cast<const device float *>(                   \
                    kh + ulong(key) * RECORD + D);                              \
                vn = *reinterpret_cast<const device float *>(                   \
                    vh + ulong(key) * RECORD + D);                              \
            }                                                                   \
            k_scale[tid] = (isfinite(kn) && kn >= 1.0e-10f) ? kn * k_factor : 0.0f; \
            v_scale[tid] = (isfinite(vn) && vn >= 1.0e-10f) ? vn * v_factor : 0.0f; \
        }                                                                       \
        for (ushort i = 0; i < scores.get_capacity(); ++i) {                    \
            scores[i] = 0.0f;                                                   \
        }                                                                       \
        for (int kc = 0; kc < D; kc += KC) {                                    \
            auto q_slice = q_t.slice(kc, q_start);                              \
            auto k_slice = k_t.slice(kc, (kb));                                 \
            qk.run(q_slice, k_slice, scores);                                   \
        }                                                                       \
        scores.store(s_t);                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                        \
    }

template <int D>
kernel void dinf_sdpa_q8kv_tensor(
    device half *q [[buffer(0)]],
    device uchar *k [[buffer(1)]],
    device uchar *v [[buffer(2)]],
    device float *o [[buffer(3)]],
    device float2 *row_stats [[buffer(4)]],
    constant Q8TensorParams &p [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int RECORD = D + 4;
    // Head dimensions one product covers at a time.
    constexpr int KC = D < 256 ? D : 256;
    threadgroup float s_data[Q8T_BQ * Q8T_BK];
    threadgroup float p_data[Q8T_BQ * Q8T_BK];
    threadgroup float k_scale[Q8T_BK];
    threadgroup float v_scale[Q8T_BK];

    // Rows are the `pack` query heads' queries in order: row r is query
    // r % q_len of head first_head + r / q_len.
    const int q_len = int(p.q_len);
    const int kv_len = int(p.kv_len);
    const int rows = int(p.pack) * q_len;
    const int q_start = int(group.x / p.splits) * Q8T_BQ;
    const uint split = group.x % p.splits;
    const uint first_head = group.y * p.pack;
    const uint batch = group.z;
    const uint kv_head = first_head / p.gqa_factor;
    const ulong first_row = (ulong(batch) * p.q_heads + first_head) * p.q_len;
    device half *qh = q + first_row * D;
    device uchar *kh = k + ulong(batch) * p.k_batch_stride + ulong(kv_head) * p.k_head_stride;
    device uchar *vh = v + ulong(batch) * p.v_batch_stride + ulong(kv_head) * p.v_head_stride;
    // With splits, each row keeps one D-wide partial per split.
    device float *oh = o + (first_row * p.splits + split) * D;
    const float v_factor = Q8T_INV_QUANT_SCALE * rsqrt(float(D));
    const float k_factor = p.scale * v_factor;

    auto q_t = tensor(qh, dextents<int32_t, 2>(D, rows), array<int, 2>({1, D}));
    auto k_t = tensor(kh, dextents<int32_t, 2>(D, kv_len), array<int, 2>({1, RECORD}));
    auto v_t = tensor(vh, dextents<int32_t, 2>(D, kv_len), array<int, 2>({1, RECORD}));
    auto s_t = tensor(s_data, dextents<int32_t, 2>(Q8T_BK, Q8T_BQ));
    auto p_t = tensor(p_data, dextents<int32_t, 2>(Q8T_BK, Q8T_BQ));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            Q8T_BQ, Q8T_BK, KC, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<8>> qk;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            Q8T_BQ, D, Q8T_BK, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<8>> pv;
    auto scores = qk.template get_destination_cooperative_tensor<decltype(q_t), decltype(k_t), float>();
    auto output = pv.template get_destination_cooperative_tensor<decltype(p_t), decltype(v_t), float>();
    for (ushort i = 0; i < output.get_capacity(); ++i) {
        output[i] = 0.0f;
    }

    const int row = tid / Q8T_PARTS;
    const int part = tid % Q8T_PARTS;
    const bool row_valid = q_start + row < rows;
    const int offset = kv_len - q_len;
    const int position = offset + (q_start + row) % q_len;
    const bool causal = p.causal != 0u;

    // 128 times the row's query sum: what the unsigned key bytes add to a
    // raw score. A row's eight threads share one SIMD group.
    float q_bias = 0.0f;
    if (row_valid) {
        const device half *q_row = qh + ulong(q_start + row) * D;
        for (int d = part; d < D; d += Q8T_PARTS) {
            q_bias += float(q_row[d]);
        }
    }
    for (ushort step = 1; step < Q8T_PARTS; step <<= 1) {
        q_bias += simd_shuffle_xor(q_bias, step);
    }
    q_bias *= 128.0f;

    // Keys this tile can see, in whole blocks. A tile spanning two heads
    // holds every query position.
    const int last_row = min(q_start + Q8T_BQ, rows) - 1;
    const bool one_head = q_start / q_len == last_row / q_len;
    const int last_position = offset + (one_head ? last_row % q_len : q_len - 1);
    const int tile_end = causal ? min(kv_len, last_position + 1) : kv_len;
    // This split's share of the tile's blocks.
    const int blocks = (tile_end + Q8T_BK - 1) / Q8T_BK;
    const int per_split = (blocks + int(p.splits) - 1) / int(p.splits);
    const int kb_begin = int(split) * per_split * Q8T_BK;
    const int kb_end = min(tile_end, kb_begin + per_split * Q8T_BK);

    float row_max = Q8T_MASKED;
    float row_sum = 0.0f;
    for (int kb = kb_begin; kb < kb_end; kb += Q8T_BK) {
        Q8T_SCORES(kb);
        float values[Q8T_COLS];
        bool valid[Q8T_COLS];
        float block_max = Q8T_MASKED;
        for (int c = 0; c < Q8T_COLS; ++c) {
            const int col = part * Q8T_COLS + c;
            const int key = kb + col;
            valid[c] = row_valid && key < kv_len && (!causal || key <= position);
            values[c] = valid[c]
                ? (s_data[row * Q8T_BK + col] - q_bias) * k_scale[col]
                : Q8T_MASKED;
            block_max = max(block_max, values[c]);
        }
        for (ushort step = 1; step < Q8T_PARTS; step <<= 1) {
            block_max = max(block_max, simd_shuffle_xor(block_max, step));
        }
        const float new_max = max(row_max, block_max);
        float block_sum = 0.0f;
        for (int c = 0; c < Q8T_COLS; ++c) {
            block_sum += valid[c] ? exp(values[c] - new_max) : 0.0f;
        }
        for (ushort step = 1; step < Q8T_PARTS; step <<= 1) {
            block_sum += simd_shuffle_xor(block_sum, step);
        }
        row_sum = row_sum * exp(row_max - new_max) + block_sum;
        row_max = new_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Sum of the row's value weights: what the unsigned value bytes add to
    // each output element, per 128.
    float weight_sum = 0.0f;
    for (int kb = kb_begin; kb < kb_end; kb += Q8T_BK) {
        Q8T_SCORES(kb);
        for (int c = 0; c < Q8T_COLS; ++c) {
            const int col = part * Q8T_COLS + c;
            const int key = kb + col;
            const bool valid = row_valid && key < kv_len && (!causal || key <= position);
            const float weight = valid
                ? exp((s_data[row * Q8T_BK + col] - q_bias) * k_scale[col] - row_max)
                    * v_scale[col]
                : 0.0f;
            p_data[row * Q8T_BK + col] = weight;
            weight_sum += weight;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto v_slice = v_t.slice(0, kb);
        pv.run(p_t, v_slice, output);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (ushort step = 1; step < Q8T_PARTS; step <<= 1) {
        weight_sum += simd_shuffle_xor(weight_sum, step);
    }

    const int o_row_stride = int(p.splits) * D;
    auto o_t = tensor(oh, dextents<int32_t, 2>(D, rows), array<int, 2>({1, o_row_stride}));
    auto o_slice = o_t.slice(0, q_start);
    output.store(o_slice);
    threadgroup_barrier(mem_flags::mem_device);
    if (!row_valid) {
        return;
    }
    // The merge kernel divides split partials by their weighted sums.
    const float norm = p.splits > 1 ? 1.0f : (row_sum > 0.0f ? 1.0f / row_sum : 0.0f);
    const float v_bias = 128.0f * weight_sum;
    device float *o_row = oh + ulong(q_start + row) * o_row_stride;
    for (int d = part; d < D; d += Q8T_PARTS) {
        o_row[d] = (o_row[d] - v_bias) * norm;
    }
    if (p.splits > 1 && part == 0) {
        row_stats[(first_row + ulong(q_start + row)) * p.splits + split] =
            float2(row_max, row_sum);
    }
}

template [[host_name("dinf_sdpa_q8kv_tensor_64")]] kernel decltype(dinf_sdpa_q8kv_tensor<64>) dinf_sdpa_q8kv_tensor<64>;
template [[host_name("dinf_sdpa_q8kv_tensor_128")]] kernel decltype(dinf_sdpa_q8kv_tensor<128>) dinf_sdpa_q8kv_tensor<128>;
template [[host_name("dinf_sdpa_q8kv_tensor_256")]] kernel decltype(dinf_sdpa_q8kv_tensor<256>) dinf_sdpa_q8kv_tensor<256>;
template [[host_name("dinf_sdpa_q8kv_tensor_512")]] kernel decltype(dinf_sdpa_q8kv_tensor<512>) dinf_sdpa_q8kv_tensor<512>;
"#;

fn q8_tensor_pipeline(
    device: &candle_core::MetalDevice,
    name: &'static str,
) -> Result<ComputePipeline> {
    use objc2_metal::{MTLCompileOptions, MTLLanguageVersion, MTLMathMode};
    static TENSOR: OnceLock<Mutex<HashMap<(DeviceId, &'static str), ComputePipeline>>> =
        OnceLock::new();
    let cache = TENSOR.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(pipeline) = cache.lock().unwrap().get(&(device.id(), name)) {
        return Ok(pipeline.clone());
    }
    let options = MTLCompileOptions::new();
    options.setLanguageVersion(MTLLanguageVersion::Version4_0);
    options.setMathMode(MTLMathMode::Safe);
    let library = device
        .metal_device()
        .new_library_with_source(SDPA_Q8KV_TENSOR_MSL, Some(&options))
        .map_err(candle_core::Error::wrap)?;
    let function = library
        .get_function(name, None)
        .map_err(candle_core::Error::wrap)?;
    let compiled = device
        .metal_device()
        .new_compute_pipeline_state_with_function(&function)
        .map_err(candle_core::Error::wrap)?;
    let mut cache = cache.lock().unwrap();
    Ok(cache.entry((device.id(), name)).or_insert(compiled).clone())
}

/// The tensor-operation kernel for `head_dim`, where the device has one.
fn q8_tensor_kernel_name(
    device: &candle_core::MetalDevice,
    head_dim: usize,
) -> Option<&'static str> {
    if !supports_tensor_prefill(device) {
        return None;
    }
    match head_dim {
        64 => Some("dinf_sdpa_q8kv_tensor_64"),
        128 => Some("dinf_sdpa_q8kv_tensor_128"),
        256 => Some("dinf_sdpa_q8kv_tensor_256"),
        512 => Some("dinf_sdpa_q8kv_tensor_512"),
        _ => None,
    }
}

/// Threadgroups worth filling the GPU with before a tensor-kernel tile's
/// keys are split, and the fewest key blocks one split covers.
const Q8_TENSOR_TARGET_GROUPS: usize = 256;
const Q8_TENSOR_MIN_SPLIT_BLOCKS: usize = 4;
/// Keys per block in the tensor kernel (`Q8T_BK`).
const Q8_TENSOR_KEY_BLOCK: usize = 64;

fn q8_tensor_splits(tile_groups: usize, kv_len: usize) -> usize {
    if tile_groups >= Q8_TENSOR_TARGET_GROUPS {
        return 1;
    }
    Q8_TENSOR_TARGET_GROUPS
        .div_ceil(tile_groups)
        .min(kv_len.div_ceil(Q8_TENSOR_KEY_BLOCK) / Q8_TENSOR_MIN_SPLIT_BLOCKS)
        .max(1)
}

fn q8_pipeline(device: &candle_core::MetalDevice, name: &'static str) -> Result<ComputePipeline> {
    use objc2_metal::{MTLCompileOptions, MTLMathMode};
    let cache = Q8_PIPELINES.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(pipeline) = cache.lock().unwrap().get(&(device.id(), name)) {
        return Ok(pipeline.clone());
    }
    let options = MTLCompileOptions::new();
    options.setMathMode(MTLMathMode::Safe);
    let library = device
        .metal_device()
        .new_library_with_source(SDPA_Q8KV_MSL, Some(&options))
        .map_err(candle_core::Error::wrap)?;
    let function = library
        .get_function(name, None)
        .map_err(candle_core::Error::wrap)?;
    let compiled = device
        .metal_device()
        .new_compute_pipeline_state_with_function(&function)
        .map_err(candle_core::Error::wrap)?;
    let mut cache = cache.lock().unwrap();
    Ok(cache.entry((device.id(), name)).or_insert(compiled).clone())
}

fn supports_simdgroup_matrix(device: &candle_core::MetalDevice) -> bool {
    use objc2_metal::{MTLDevice, MTLGPUFamily};
    device
        .metal_device()
        .as_ref()
        .supportsFamily(MTLGPUFamily::Apple7)
}

fn q8_decode_kernel_names(head_dim: usize) -> Option<(&'static str, &'static str)> {
    match head_dim {
        64 => Some((
            "dinf_sdpa_q8kv_decode_pass1_64",
            "dinf_sdpa_q8kv_decode_pass2_64",
        )),
        128 => Some((
            "dinf_sdpa_q8kv_decode_pass1_128",
            "dinf_sdpa_q8kv_decode_pass2_128",
        )),
        256 => Some((
            "dinf_sdpa_q8kv_decode_pass1_256",
            "dinf_sdpa_q8kv_decode_pass2_256",
        )),
        512 => Some((
            "dinf_sdpa_q8kv_decode_pass1_512",
            "dinf_sdpa_q8kv_decode_pass2_512",
        )),
        _ => None,
    }
}

fn q8_prefill_kernel_name(head_dim: usize) -> Option<&'static str> {
    match head_dim {
        64 => Some("dinf_sdpa_q8kv_prefill_64"),
        128 => Some("dinf_sdpa_q8kv_prefill_128"),
        256 => Some("dinf_sdpa_q8kv_prefill_256"),
        512 => Some("dinf_sdpa_q8kv_prefill_512"),
        _ => None,
    }
}

/// Whether `head_dim` has fused 8-bit KV Metal SDPA kernels.
pub(crate) fn supports_q8_head_dim(head_dim: usize) -> bool {
    q8_decode_kernel_names(head_dim).is_some()
}

/// Whether `device` can dispatch fused 8-bit KV Metal SDPA for `(head_dim, q_len)`.
pub(crate) fn supports_q8_sdpa(
    device: &candle_core::Device,
    head_dim: usize,
    q_len: usize,
) -> Result<bool> {
    if !device.is_metal() || q_len == 0 || !supports_q8_head_dim(head_dim) {
        return Ok(false);
    }
    if q_len == 1 {
        Ok(true)
    } else {
        Ok(supports_simdgroup_matrix(device.as_metal_device()?))
    }
}

/// Precompile fused 8-bit KV Metal SDPA pipelines for `head_dim`.
pub(crate) fn precompile_q8(device: &candle_core::Device, head_dim: usize) -> anyhow::Result<()> {
    if !device.is_metal() {
        return Ok(());
    }
    let metal = device.as_metal_device()?;
    if let Some((pass1, pass2)) = q8_decode_kernel_names(head_dim) {
        let _ = q8_pipeline(metal, pass1)?;
        let _ = q8_pipeline(metal, pass2)?;
    }
    if supports_simdgroup_matrix(metal)
        && let Some(prefill) = q8_prefill_kernel_name(head_dim)
    {
        let _ = q8_pipeline(metal, prefill)?;
        let _ = q8_pipeline(metal, "dinf_sdpa_q8kv_prefill_merge")?;
    }
    if let Some(tensor) = q8_tensor_kernel_name(metal, head_dim) {
        let _ = q8_tensor_pipeline(metal, tensor)?;
    }
    Ok(())
}

fn q8_prefill_splits(tile_groups: usize, kv_len: usize) -> usize {
    const TARGET_GROUPS: usize = 96;
    const MIN_BLOCKS_PER_SPLIT: usize = 4;
    if tile_groups >= TARGET_GROUPS {
        return 1;
    }
    let blocks = kv_len.div_ceil(32);
    TARGET_GROUPS
        .div_ceil(tile_groups)
        .min(blocks / MIN_BLOCKS_PER_SPLIT)
        .clamp(1, 32)
}

fn validate_q8_packed_views(
    k_packed: &Tensor,
    v_packed: &Tensor,
    batch: usize,
    head_dim: usize,
) -> Result<Option<(usize, usize)>> {
    if k_packed.dtype() != DType::U8
        || v_packed.dtype() != DType::U8
        || k_packed.rank() != 4
        || v_packed.rank() != 4
    {
        return Ok(None);
    }
    let (k_batch, kv_heads, kv_seq, k_rec) = k_packed.dims4()?;
    let record_bytes = head_dim + 4;
    if k_packed.dims4()? != v_packed.dims4()?
        || k_batch != batch
        || kv_heads == 0
        || kv_seq == 0
        || k_rec != record_bytes
    {
        return Ok(None);
    }
    for t in [k_packed, v_packed] {
        let stride = t.stride();
        if stride[3] != 1
            || stride[2] != record_bytes
            || stride[1] < kv_seq.saturating_mul(record_bytes)
            || !stride[1].is_multiple_of(4)
            || !stride[0].is_multiple_of(4)
            || !t.layout().start_offset().is_multiple_of(4)
        {
            return Ok(None);
        }
    }
    Ok(Some((kv_heads, kv_seq)))
}

/// Unified fused 8-bit KV Metal SDPA dispatcher for rotated TurboQuant 8-bit
/// caches: routes `q_len == 1` to the split-K decode kernel and `q_len > 1`
/// (including speculative verification `q_len <= 16` and tiled causal prefill)
/// to the simdgroup-matrix flash-attention kernel.
///
/// `q` must already be rotated into TurboQuant's orthogonal WHT basis with
/// shape `[batch, q_heads, q_len, head_dim]` (F32 or F16). `k_packed` and
/// `v_packed` are zero-copy `[batch, kv_heads, kv_seq, head_dim + 4]` U8 views
/// of the quantized cache. Returns `[batch, q_heads, q_len, head_dim]` F32 in
/// the rotated basis, allocating zero dense KV buffers.
pub(crate) fn try_q8_sdpa(
    q: &Tensor,
    k_packed: &Tensor,
    v_packed: &Tensor,
    head_dim: usize,
    causal: bool,
    scale: f32,
) -> Result<Option<Tensor>> {
    if q.rank() != 4 {
        return Ok(None);
    }
    if q.dim(2)? == 1 {
        try_q8_decode(q, k_packed, v_packed, head_dim, scale)
    } else {
        try_q8_prefill(q, k_packed, v_packed, head_dim, causal, scale)
    }
}

/// Single-query decode attention directly over packed 8-bit KV records on
/// Metal, with zero dense F16 KV materialization.
pub(crate) fn try_q8_decode(
    q: &Tensor,
    k_packed: &Tensor,
    v_packed: &Tensor,
    head_dim: usize,
    scale: f32,
) -> Result<Option<Tensor>> {
    if !q.device().is_metal()
        || !q.device().same_device(k_packed.device())
        || !q.device().same_device(v_packed.device())
        || !matches!(q.dtype(), DType::F32 | DType::F16)
        || q.rank() != 4
        || !scale.is_finite()
        || scale <= 0.0
        || q8_decode_kernel_names(head_dim).is_none()
    {
        return Ok(None);
    }
    let (batch, q_heads, q_seq, q_dim) = q.dims4()?;
    if batch == 0 || q_heads == 0 || q_seq != 1 || q_dim != head_dim {
        return Ok(None);
    }
    let Some((kv_heads, _kv_seq)) = validate_q8_packed_views(k_packed, v_packed, batch, head_dim)?
    else {
        return Ok(None);
    };
    if !q_heads.is_multiple_of(kv_heads) {
        return Ok(None);
    }
    let q = q.to_dtype(DType::F32)?.contiguous()?;
    let output = q.apply_op3_no_bwd(
        k_packed,
        v_packed,
        &Q8DecodeSdpa {
            scale,
            head_dim,
            k_strides: [k_packed.stride()[0], k_packed.stride()[1]],
            v_strides: [v_packed.stride()[0], v_packed.stride()[1]],
        },
    )?;
    Ok(Some(output))
}

struct Q8DecodeSdpa {
    scale: f32,
    head_dim: usize,
    k_strides: [usize; 2],
    v_strides: [usize; 2],
}

impl CustomOp3 for Q8DecodeSdpa {
    fn name(&self) -> &'static str {
        "dinf-sdpa-q8kv-decode"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("Q8-cache decode attention is only dispatched on Metal")
    }

    fn metal_fwd(
        &self,
        q: &MetalStorage,
        q_layout: &Layout,
        k: &MetalStorage,
        k_layout: &Layout,
        v: &MetalStorage,
        v_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let (batch, q_heads, q_seq, head_dim) = q_layout.shape().dims4()?;
        let (_, kv_heads, kv_seq, record_bytes) = k_layout.shape().dims4()?;
        if q.dtype() != DType::F32
            || k.dtype() != DType::U8
            || v.dtype() != DType::U8
            || q_seq != 1
            || head_dim != self.head_dim
            || record_bytes != head_dim + 4
            || !q_layout.is_contiguous()
            || k_layout.stride()[..2] != self.k_strides
            || v_layout.stride()[..2] != self.v_strides
            || k_layout.stride()[2..] != [record_bytes, 1]
            || v_layout.stride()[2..] != [record_bytes, 1]
            || !k_layout.start_offset().is_multiple_of(4)
            || !v_layout.start_offset().is_multiple_of(4)
            || q.device().id() != k.device().id()
            || q.device().id() != v.device().id()
        {
            candle_core::bail!("Q8-cache decode attention tensor metadata changed")
        }
        let (pass1_name, pass2_name) = q8_decode_kernel_names(head_dim)
            .ok_or_else(|| candle_core::Error::Msg("Q8 decode head dim".into()))?;
        let to_u32 = |value: usize| {
            u32::try_from(value).map_err(|_| {
                candle_core::Error::Msg("Q8 decode attention geometry exceeds u32".into())
            })
        };
        let rows = batch * q_heads;
        let device = q.device();
        let partials = device
            .new_buffer_builder()
            .with_size_for(rows * BLOCKS * head_dim, DType::F32)
            .with_label("dinf-sdpa-q8kv-partials")
            .build()?;
        let sums = device
            .new_buffer_builder()
            .with_size_for(rows * BLOCKS, DType::F32)
            .with_label("dinf-sdpa-q8kv-sums")
            .build()?;
        let maxs = device
            .new_buffer_builder()
            .with_size_for(rows * BLOCKS, DType::F32)
            .with_label("dinf-sdpa-q8kv-maxs")
            .build()?;
        let output = device
            .new_buffer_builder()
            .with_size_for(rows * head_dim, DType::F32)
            .with_label("dinf-sdpa-q8kv-output")
            .build()?;
        {
            let pipeline = q8_pipeline(device, pass1_name)?;
            let encoder = device.command_encoder()?;
            encoder.set_label("dinf-sdpa-q8kv-decode-pass1");
            encoder.set_compute_pipeline_state(&pipeline);
            let e: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
            e.set_input_buffer(
                0,
                Some(q.buffer()),
                q_layout.start_offset() * DType::F32.size_in_bytes(),
            );
            e.set_input_buffer(1, Some(k.buffer()), k_layout.start_offset());
            e.set_input_buffer(2, Some(v.buffer()), v_layout.start_offset());
            e.set_output_buffer(3, Some(&partials), 0);
            e.set_output_buffer(4, Some(&sums), 0);
            e.set_output_buffer(5, Some(&maxs), 0);
            e.set_bytes(6, &(to_u32(q_heads / kv_heads)? as i32));
            e.set_bytes(7, &(to_u32(kv_seq)? as i32));
            e.set_bytes(8, &to_u32(self.k_strides[1])?);
            e.set_bytes(9, &to_u32(self.v_strides[1])?);
            e.set_bytes(10, &to_u32(self.k_strides[0])?);
            e.set_bytes(11, &to_u32(self.v_strides[0])?);
            e.set_bytes(12, &(to_u32(q_heads)? as i32));
            e.set_bytes(13, &self.scale);
            e.dispatch_thread_groups(
                objc2_metal::MTLSize {
                    width: batch,
                    height: q_heads,
                    depth: BLOCKS,
                },
                objc2_metal::MTLSize {
                    width: 8 * 32,
                    height: 1,
                    depth: 1,
                },
            );
        }
        {
            let pipeline = q8_pipeline(device, pass2_name)?;
            let encoder = device.command_encoder()?;
            encoder.set_label("dinf-sdpa-q8kv-decode-pass2");
            encoder.set_compute_pipeline_state(&pipeline);
            let e: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
            e.set_input_buffer(0, Some(&partials), 0);
            e.set_input_buffer(1, Some(&sums), 0);
            e.set_input_buffer(2, Some(&maxs), 0);
            e.set_output_buffer(3, Some(&output), 0);
            e.dispatch_thread_groups(
                objc2_metal::MTLSize {
                    width: 1,
                    height: rows,
                    depth: 1,
                },
                objc2_metal::MTLSize {
                    width: 32 * 32,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Ok((
            MetalStorage::new(output, device.clone(), rows * head_dim, DType::F32),
            Shape::from((batch, q_heads, 1, head_dim)),
        ))
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Q8PrefillParams {
    q_len: u32,
    kv_len: u32,
    q_heads: u32,
    gqa_factor: u32,
    k_head_stride: u32,
    v_head_stride: u32,
    k_batch_stride: u32,
    v_batch_stride: u32,
    causal: u32,
    splits: u32,
    scale: f32,
    /// Read by the tensor kernel alone, whose struct ends with it.
    pack: u32,
}

/// Tiled causal or non-causal attention directly over packed 8-bit KV records
/// on Metal, handling both small speculative verification passes (`q_len <= 16`)
/// via automatic KV splitting and full chunked prefill (`q_len > 16`) in a
/// single pass with zero dense F16 KV materialization.
pub(crate) fn try_q8_prefill(
    q: &Tensor,
    k_packed: &Tensor,
    v_packed: &Tensor,
    head_dim: usize,
    causal: bool,
    scale: f32,
) -> Result<Option<Tensor>> {
    if !q.device().is_metal()
        || !q.device().same_device(k_packed.device())
        || !q.device().same_device(v_packed.device())
        || !matches!(q.dtype(), DType::F32 | DType::F16)
        || q.rank() != 4
        || !scale.is_finite()
        || scale <= 0.0
        || q8_prefill_kernel_name(head_dim).is_none()
        || !supports_simdgroup_matrix(q.device().as_metal_device()?)
    {
        return Ok(None);
    }
    let (batch, q_heads, q_len, q_dim) = q.dims4()?;
    if batch == 0 || q_heads == 0 || q_len == 0 || q_dim != head_dim {
        return Ok(None);
    }
    let Some((kv_heads, kv_seq)) = validate_q8_packed_views(k_packed, v_packed, batch, head_dim)?
    else {
        return Ok(None);
    };
    if !q_heads.is_multiple_of(kv_heads) || (causal && kv_seq < q_len) {
        return Ok(None);
    }
    // The tensor kernel takes half queries, as attention over an F16 cache
    // does; the matrix units run them about twice as fast as F32.
    let q_dtype = if q8_tensor_kernel_name(q.device().as_metal_device()?, head_dim).is_some() {
        DType::F16
    } else {
        DType::F32
    };
    let q = q.to_dtype(q_dtype)?.contiguous()?;
    let output = q.apply_op3_no_bwd(
        k_packed,
        v_packed,
        &Q8PrefillSdpa {
            scale,
            head_dim,
            causal,
            k_strides: [k_packed.stride()[0], k_packed.stride()[1]],
            v_strides: [v_packed.stride()[0], v_packed.stride()[1]],
        },
    )?;
    Ok(Some(output))
}

struct Q8PrefillSdpa {
    scale: f32,
    head_dim: usize,
    causal: bool,
    k_strides: [usize; 2],
    v_strides: [usize; 2],
}

impl CustomOp3 for Q8PrefillSdpa {
    fn name(&self) -> &'static str {
        "dinf-sdpa-q8kv-prefill"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("Q8-cache prefill attention is only dispatched on Metal")
    }

    fn metal_fwd(
        &self,
        q: &MetalStorage,
        q_layout: &Layout,
        k: &MetalStorage,
        k_layout: &Layout,
        v: &MetalStorage,
        v_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let (batch, q_heads, q_len, head_dim) = q_layout.shape().dims4()?;
        let (_, kv_heads, kv_seq, record_bytes) = k_layout.shape().dims4()?;
        let q_dtype = if q8_tensor_kernel_name(q.device(), head_dim).is_some() {
            DType::F16
        } else {
            DType::F32
        };
        if q.dtype() != q_dtype
            || k.dtype() != DType::U8
            || v.dtype() != DType::U8
            || head_dim != self.head_dim
            || record_bytes != head_dim + 4
            || !q_layout.is_contiguous()
            || k_layout.stride()[..2] != self.k_strides
            || v_layout.stride()[..2] != self.v_strides
            || k_layout.stride()[2..] != [record_bytes, 1]
            || v_layout.stride()[2..] != [record_bytes, 1]
            || !k_layout.start_offset().is_multiple_of(4)
            || !v_layout.start_offset().is_multiple_of(4)
            || (self.causal && kv_seq < q_len)
            || q.device().id() != k.device().id()
            || q.device().id() != v.device().id()
        {
            candle_core::bail!("Q8-cache prefill attention tensor metadata changed")
        }
        let kernel_name = q8_prefill_kernel_name(head_dim)
            .ok_or_else(|| candle_core::Error::Msg("Q8 prefill head dim".into()))?;
        let to_u32 = |value: usize| {
            u32::try_from(value).map_err(|_| {
                candle_core::Error::Msg("Q8 prefill attention geometry exceeds u32".into())
            })
        };

        let device = q.device();
        let gqa = q_heads / kv_heads;
        let tensor_kernel = q8_tensor_kernel_name(device, head_dim);
        // Too few queries to fill a tile: with the tensor kernel, the heads
        // sharing a key/value head fill it together.
        let pack = if tensor_kernel.is_some() && q_len < 32 {
            gqa
        } else {
            1
        };
        let q_tiles = (pack * q_len).div_ceil(32);
        let tile_groups = q_tiles * (q_heads / pack) * batch;
        let splits = if tensor_kernel.is_some() {
            q8_tensor_splits(tile_groups, kv_seq)
        } else {
            q8_prefill_splits(tile_groups, kv_seq)
        };
        let rows = batch * q_heads * q_len;
        let elements = rows * head_dim;
        let elements_u32 = to_u32(elements)?;

        let params = Q8PrefillParams {
            q_len: to_u32(q_len)?,
            kv_len: to_u32(kv_seq)?,
            q_heads: to_u32(q_heads)?,
            gqa_factor: to_u32(gqa)?,
            k_head_stride: to_u32(self.k_strides[1])?,
            v_head_stride: to_u32(self.v_strides[1])?,
            k_batch_stride: to_u32(self.k_strides[0])?,
            v_batch_stride: to_u32(self.v_strides[0])?,
            causal: u32::from(self.causal),
            splits: to_u32(splits)?,
            scale: self.scale,
            pack: to_u32(pack)?,
        };

        let output = device
            .new_buffer_builder()
            .with_size_for(elements, DType::F32)
            .with_label("dinf-sdpa-q8kv-prefill")
            .build()?;
        let (partials, row_stats) = if splits > 1 {
            let partial_elems = elements * splits;
            // Large Split-K prefill partial buffers (e.g. 9 MiB) would round up
            // to the next power-of-two bucket (16 MiB) in Candle's shared pool;
            // allocate an exact-size private GPU buffer instead while keeping
            // small decode/verify scratch pooled.
            let partials = if partial_elems * DType::F32.size_in_bytes() > 4 * 1024 * 1024 {
                device.new_private_buffer(
                    partial_elems,
                    DType::F32,
                    "dinf-sdpa-q8kv-prefill-partials",
                )?
            } else {
                device
                    .new_buffer_builder()
                    .with_size_for(partial_elems, DType::F32)
                    .with_label("dinf-sdpa-q8kv-prefill-partials")
                    .build()?
            };
            let row_stats = device
                .new_buffer_builder()
                .with_size_for(rows * splits * 2, DType::F32)
                .with_label("dinf-sdpa-q8kv-prefill-stats")
                .build()?;
            (Some(partials), Some(row_stats))
        } else {
            (None, None)
        };

        {
            let pipeline = match tensor_kernel {
                Some(name) => q8_tensor_pipeline(device, name)?,
                None => q8_pipeline(device, kernel_name)?,
            };
            let encoder = device.command_encoder()?;
            encoder.set_label("dinf-sdpa-q8kv-prefill");
            encoder.set_compute_pipeline_state(&pipeline);
            let e: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
            e.set_input_buffer(
                0,
                Some(q.buffer()),
                q_layout.start_offset() * q_dtype.size_in_bytes(),
            );
            e.set_input_buffer(1, Some(k.buffer()), k_layout.start_offset());
            e.set_input_buffer(2, Some(v.buffer()), v_layout.start_offset());
            e.set_output_buffer(3, Some(partials.as_ref().unwrap_or(&output)), 0);
            e.set_output_buffer(4, Some(row_stats.as_ref().unwrap_or(&output)), 0);
            e.set_bytes(5, &params);
            e.dispatch_thread_groups(
                objc2_metal::MTLSize {
                    width: q_tiles * splits,
                    height: q_heads / pack,
                    depth: batch,
                },
                objc2_metal::MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
        }

        if let (Some(partials), Some(row_stats)) = (&partials, &row_stats) {
            let merge = q8_pipeline(device, "dinf_sdpa_q8kv_prefill_merge")?;
            let encoder = device.command_encoder()?;
            encoder.set_label("dinf-sdpa-q8kv-prefill-merge");
            encoder.set_compute_pipeline_state(&merge);
            let e: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
            e.set_input_buffer(0, Some(partials), 0);
            e.set_input_buffer(1, Some(row_stats), 0);
            e.set_output_buffer(2, Some(&output), 0);
            e.set_bytes(3, &elements_u32);
            e.set_bytes(4, &(head_dim as u32));
            e.set_bytes(5, &(splits as u32));
            e.dispatch_thread_groups(
                objc2_metal::MTLSize {
                    width: elements.div_ceil(256),
                    height: 1,
                    depth: 1,
                },
                objc2_metal::MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
        }

        Ok((
            MetalStorage::new(output, device.clone(), elements, DType::F32),
            Shape::from((batch, q_heads, q_len, head_dim)),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn decode_matches_widened_f32_sdpa_with_cache_capacity() -> anyhow::Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        for (batch, heads, kv_heads, keys, dim) in [
            (1, 32, 4, 1, 128),
            (1, 32, 4, 700, 128),
            (2, 8, 2, 1500, 64),
            (1, 16, 16, 3000, 256),
        ] {
            let capacity = keys + 9;
            let values = |len: usize, salt: f32| {
                (0..len)
                    .map(|i| (i as f32 * 0.37 + salt).sin() * 2.0)
                    .collect::<Vec<f32>>()
            };
            let q = Tensor::from_vec(
                values(batch * heads * dim, 0.1),
                (batch, heads, 1, dim),
                &device,
            )?;
            let kc = Tensor::from_vec(
                values(batch * kv_heads * capacity * dim, 0.5),
                (batch, kv_heads, capacity, dim),
                &Device::Cpu,
            )?
            .to_dtype(DType::F16)?
            .to_device(&device)?;
            let vc = Tensor::from_vec(
                values(batch * kv_heads * capacity * dim, 0.9),
                (batch, kv_heads, capacity, dim),
                &Device::Cpu,
            )?
            .to_dtype(DType::F16)?
            .to_device(&device)?;
            let k = kc.narrow(2, 0, keys)?;
            let v = vc.narrow(2, 0, keys)?;
            let scale = 1.0 / (dim as f32).sqrt();
            let actual = try_decode(&q, &k, &v, scale)?.expect("supported decode geometry");
            let expected = candle_nn::ops::sdpa(
                &q.to_dtype(DType::F16)?.to_dtype(DType::F32)?,
                &k.to_dtype(DType::F32)?,
                &v.to_dtype(DType::F32)?,
                None,
                false,
                scale,
                1.0,
            )?;
            let diff = (actual - expected)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            assert!(
                diff <= 2e-5,
                "batch={batch} heads={heads} keys={keys} dim={dim}: max abs {diff}"
            );
        }
        Ok(())
    }

    #[test]
    fn prefill_matches_masked_f32_sdpa_for_cached_chunks() -> anyhow::Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        // (batch, heads, kv_heads, q_len, kv_len, dim): partial tiles, whole
        // prompts and chunks that start partway through the cache.
        for (batch, heads, kv_heads, q_len, kv_len, dim) in [
            (1, 32, 4, 1, 1, 128),
            (1, 32, 4, 17, 17, 128),
            (1, 32, 4, 128, 700, 128),
            (2, 8, 2, 45, 99, 64),
            (1, 16, 16, 512, 1024, 128),
        ] {
            let capacity = kv_len + 5;
            let values = |len: usize, salt: f32| {
                (0..len)
                    .map(|i| (i as f32 * 0.37 + salt).sin() * 2.0)
                    .collect::<Vec<f32>>()
            };
            let q = Tensor::from_vec(
                values(batch * heads * q_len * dim, 0.1),
                (batch, heads, q_len, dim),
                &device,
            )?;
            let cache = |salt| -> anyhow::Result<Tensor> {
                Ok(Tensor::from_vec(
                    values(batch * kv_heads * capacity * dim, salt),
                    (batch, kv_heads, capacity, dim),
                    &Device::Cpu,
                )?
                .to_dtype(DType::F16)?
                .to_device(&device)?
                .narrow(2, 0, kv_len)?)
            };
            let (k, v) = (cache(0.5)?, cache(0.9)?);
            let scale = 1.0 / (dim as f32).sqrt();
            let actual = try_prefill(&q, &k, &v, scale)?.expect("supported prefill geometry");
            let offset = kv_len - q_len;
            let mask = (0..q_len * kv_len)
                .map(|i| {
                    if i % kv_len <= offset + i / kv_len {
                        0.0
                    } else {
                        f32::NEG_INFINITY
                    }
                })
                .collect::<Vec<f32>>();
            let mask = Tensor::from_vec(mask, (1, 1, q_len, kv_len), &device)?
                .broadcast_as((batch, heads, q_len, kv_len))?;
            let n_rep = heads / kv_heads;
            let widen = |t: &Tensor| -> anyhow::Result<Tensor> {
                let t = t.to_dtype(DType::F32)?;
                let (b, h, l, d) = t.dims4()?;
                Ok(t.unsqueeze(2)?
                    .expand((b, h, n_rep, l, d))?
                    .reshape((b, h * n_rep, l, d))?)
            };
            let qr = q.to_dtype(DType::F16)?.to_dtype(DType::F32)?;
            let scores = (qr.matmul(&widen(&k)?.t()?)? * f64::from(scale))?.broadcast_add(&mask)?;
            let expected = candle_nn::ops::softmax_last_dim(&scores)?.matmul(&widen(&v)?)?;
            let diff = (actual - &expected)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            let peak = expected.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
            assert!(
                diff <= 2e-3 * peak.max(1.0),
                "batch={batch} heads={heads} q={q_len} kv={kv_len} dim={dim}: max abs {diff}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "manual Metal timing"]
    fn bench_prefill_attention() -> anyhow::Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        for kv_len in [512, 2048, 8192] {
            let (heads, kv_heads, q_len, dim) = (32, 4, 512, 128);
            let q = Tensor::randn(0f32, 1.0, (1, heads, q_len, dim), &device)?;
            let k = Tensor::randn(0f32, 1.0, (1, kv_heads, kv_len, dim), &device)?
                .to_dtype(DType::F16)?;
            let v = Tensor::randn(0f32, 1.0, (1, kv_heads, kv_len, dim), &device)?
                .to_dtype(DType::F16)?;
            for _ in 0..3 {
                try_prefill(&q, &k, &v, 0.088)?;
            }
            device.synchronize()?;
            let start = std::time::Instant::now();
            for _ in 0..20 {
                try_prefill(&q, &k, &v, 0.088)?;
            }
            device.synchronize()?;
            let ms = start.elapsed().as_secs_f64() * 1e3 / 20.0;
            let visible = (kv_len - q_len) as f64 + q_len as f64 / 2.0;
            let flops = 4.0 * q_len as f64 * visible * dim as f64 * heads as f64;
            println!(
                "prefill attention q={q_len} kv={kv_len}: {ms:.3} ms, {:.1} TFLOPS",
                flops / ms / 1e9
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "manual Metal timing"]
    fn bench_q8_prefill_attention() -> anyhow::Result<()> {
        use crate::turboquant::{QuantizedKvCache, TurboQuantConfig};
        use std::sync::Arc;

        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        let (heads, kv_heads, dim) = (24, 4, 256);
        let scale = 1.0 / (dim as f32).sqrt();
        for kv_len in [8192, 32768, 98304] {
            let mut cache =
                QuantizedKvCache::new(Arc::new(TurboQuantConfig::new(8, dim, 711)), kv_heads);
            for _ in 0..kv_len / 8192 {
                let k = Tensor::randn(0f32, 1.0, (1, kv_heads, 8192, dim), &device)?;
                let v = Tensor::randn(0f32, 1.0, (1, kv_heads, 8192, dim), &device)?;
                cache.append_packed_metal(&k, &v)?;
            }
            // A prompt chunk, then a speculative verification pass.
            for q_len in [256, 8] {
                let q = Tensor::randn(0f32, 1.0, (1, heads, q_len, dim), &device)?;
                for _ in 0..2 {
                    cache.try_attend_metal(&q, true, scale)?;
                }
                device.synchronize()?;
                let runs = 8;
                let start = std::time::Instant::now();
                for _ in 0..runs {
                    cache.try_attend_metal(&q, true, scale)?;
                }
                device.synchronize()?;
                let ms = start.elapsed().as_secs_f64() * 1e3 / runs as f64;
                let visible = (kv_len - q_len) as f64 + q_len as f64 / 2.0;
                let flops = 4.0 * q_len as f64 * visible * dim as f64 * heads as f64;
                println!(
                    "q8 attention q={q_len} kv={kv_len}: {ms:.3} ms, {:.1} TFLOPS",
                    flops / ms / 1e9
                );
            }
        }
        Ok(())
    }

    fn cosine_and_max_abs(actual: &[f32], expected: &[f32]) -> (f64, f32) {
        assert_eq!(actual.len(), expected.len());
        let mut dot = 0.0f64;
        let mut norm_a = 0.0f64;
        let mut norm_b = 0.0f64;
        let mut max_abs = 0.0f32;
        for (&a, &b) in actual.iter().zip(expected.iter()) {
            assert!(a.is_finite(), "non-finite actual value {a}");
            assert!(b.is_finite(), "non-finite expected value {b}");
            dot += f64::from(a) * f64::from(b);
            norm_a += f64::from(a) * f64::from(a);
            norm_b += f64::from(b) * f64::from(b);
            max_abs = max_abs.max((a - b).abs());
        }
        let cos = if norm_a > 0.0 && norm_b > 0.0 {
            dot / (norm_a.sqrt() * norm_b.sqrt())
        } else {
            1.0
        };
        (cos, max_abs)
    }

    fn q8_test_tensor(
        shape: (usize, usize, usize, usize),
        salt: f32,
        device: &Device,
    ) -> anyhow::Result<Tensor> {
        let count = shape.0 * shape.1 * shape.2 * shape.3;
        let values: Vec<f32> = (0..count)
            .map(|i| {
                let x = i as f32;
                (x * 0.173 + salt).sin() * 0.8 + (x * 0.041 + salt * 1.7).cos() * 0.5
            })
            .collect();
        Ok(Tensor::from_vec(values, shape, device)?)
    }

    /// Smallest growth of the device's allocated bytes over a few runs of
    /// `run`, with the last run's result. The counter is device-wide and
    /// tests on other threads allocate while a run is measured, so one
    /// reading can include their buffers; an allocation `run` itself makes
    /// shows up in every reading.
    fn min_allocation_growth<T>(
        device: &Device,
        mut run: impl FnMut() -> anyhow::Result<T>,
    ) -> anyhow::Result<(usize, T)> {
        let metal = device.as_metal_device()?;
        let mut best: Option<(usize, T)> = None;
        for _ in 0..8 {
            // Release the previous run's result before the next reading.
            let previous = best.take().map(|(growth, _)| growth);
            device.synchronize()?;
            let before = metal.metal_device().current_allocated_size();
            let result = run()?;
            let after = metal.metal_device().current_allocated_size();
            let growth = after.saturating_sub(before);
            best = Some((previous.map_or(growth, |p| p.min(growth)), result));
            if growth == 0 {
                break;
            }
        }
        Ok(best.expect("at least one run"))
    }

    fn f32_reference_sdpa(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        causal: bool,
        scale: f32,
    ) -> anyhow::Result<Tensor> {
        let (batch, q_heads, q_len, _) = q.dims4()?;
        let (_, kv_heads, kv_len, _) = k.dims4()?;
        let n_rep = q_heads / kv_heads;
        let repeat = |t: &Tensor| -> anyhow::Result<Tensor> {
            let t = t.to_dtype(DType::F32)?;
            if n_rep == 1 {
                return Ok(t);
            }
            let (b, h, l, d) = t.dims4()?;
            Ok(t.unsqueeze(2)?
                .expand((b, h, n_rep, l, d))?
                .reshape((b, h * n_rep, l, d))?)
        };
        let qf = q.to_dtype(DType::F32)?;
        let kf = repeat(k)?;
        let vf = repeat(v)?;
        let scores = (qf.matmul(&kf.t()?)? * f64::from(scale))?;
        let scores = if causal && q_len > 1 {
            let offset = kv_len - q_len;
            let mask = (0..q_len * kv_len)
                .map(|i| {
                    if i % kv_len <= offset + i / kv_len {
                        0.0f32
                    } else {
                        f32::NEG_INFINITY
                    }
                })
                .collect::<Vec<f32>>();
            let mask = Tensor::from_vec(mask, (1, 1, q_len, kv_len), q.device())?
                .broadcast_as((batch, q_heads, q_len, kv_len))?;
            scores.broadcast_add(&mask)?
        } else {
            scores
        };
        Ok(candle_nn::ops::softmax_last_dim(&scores)?.matmul(&vf)?)
    }

    #[test]
    fn q8_decode_matches_dense_f16_sdpa_and_avoids_dense_kv_allocation() -> anyhow::Result<()> {
        use crate::turboquant::{QuantizedKvCache, TurboQuantConfig};
        use std::sync::Arc;

        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };

        // GQA 24:4 head_dim=256 across seq_len = 1, 17, 128, 1024, 4096,
        // plus general head dimensions 64, 128, 512.
        for (q_heads, kv_heads, seq_len, head_dim) in [
            (24, 4, 1, 256),
            (24, 4, 17, 256),
            (24, 4, 128, 256),
            (24, 4, 1024, 256),
            (24, 4, 4096, 256),
            (8, 2, 129, 64),
            (16, 4, 257, 128),
            (8, 2, 65, 512),
        ] {
            let scale = 1.0 / (head_dim as f32).sqrt();
            let q = q8_test_tensor((1, q_heads, 1, head_dim), 0.13, &device)?;
            let k = q8_test_tensor((1, kv_heads, seq_len, head_dim), 0.51, &device)?;
            let v = q8_test_tensor((1, kv_heads, seq_len, head_dim), 0.97, &device)?;

            let config = Arc::new(TurboQuantConfig::new(8, head_dim, 711));
            let mut cache = QuantizedKvCache::new(config, kv_heads);
            cache.append_packed_metal(&k, &v)?;

            // Verify zero dense F16 KV allocation on the largest sequence.
            if seq_len == 4096 && head_dim == 256 {
                let (delta, actual_probe) = min_allocation_growth(&device, || {
                    Ok(cache
                        .try_attend_metal(&q, false, scale)?
                        .expect("supported Q8 decode geometry"))
                })?;
                let dense_f16_kv_bytes =
                    2 * kv_heads * seq_len * head_dim * DType::F16.size_in_bytes();
                assert!(
                    delta < dense_f16_kv_bytes / 4,
                    "Q8 decode allocated {delta} bytes (dense F16 KV would be {dense_f16_kv_bytes})"
                );
                println!(
                    "q8_decode alloc probe seq={seq_len} d={head_dim}: delta={delta} B vs dense_f16_kv={dense_f16_kv_bytes} B"
                );
                drop(actual_probe);
                device.synchronize()?;
            }

            let actual = cache
                .try_attend_metal(&q, false, scale)?
                .expect("supported Q8 decode geometry");
            let actual_vec = actual.flatten_all()?.to_vec1::<f32>()?;

            // 1. Exact kernel parity against F32 SDPA over the cache's dequantized TQ8 K/V.
            let (tq_k, tq_v) = cache.update(&k.narrow(2, 0, 1)?, &v.narrow(2, 0, 1)?)?;
            cache.discard_newest(1)?;
            let tq_ref = f32_reference_sdpa(
                &q,
                &tq_k.narrow(2, 0, seq_len)?,
                &tq_v.narrow(2, 0, seq_len)?,
                false,
                scale,
            )?
            .flatten_all()?
            .to_vec1::<f32>()?;
            let (tq_cos, tq_max_abs) = cosine_and_max_abs(&actual_vec, &tq_ref);
            assert!(
                tq_max_abs <= 1e-4 && tq_cos >= 0.999_999,
                "Q8 decode kernel parity drift (h={q_heads}/{kv_heads} s={seq_len} d={head_dim}): max_abs={tq_max_abs:.6} cos={tq_cos:.8}"
            );

            // 2. Accuracy against dense F16 SDPA on the original unquantized K/V.
            let k_f16 = k.to_dtype(DType::F16)?;
            let v_f16 = v.to_dtype(DType::F16)?;
            let f16_ref = if head_dim <= 256 {
                try_decode(&q, &k_f16, &v_f16, scale)?.expect("supported F16 decode geometry")
            } else {
                f32_reference_sdpa(&q, &k_f16, &v_f16, false, scale)?
            }
            .flatten_all()?
            .to_vec1::<f32>()?;
            let (f16_cos, f16_max_abs) = cosine_and_max_abs(&actual_vec, &f16_ref);
            println!(
                "q8_decode h={q_heads}/{kv_heads} s={seq_len} d={head_dim}: tq_parity(max={tq_max_abs:.2e}, cos={tq_cos:.7}) vs_f16(max={f16_max_abs:.5}, cos={f16_cos:.6})"
            );
            assert!(
                f16_cos >= 0.999 && f16_max_abs <= 0.05,
                "Q8 decode vs F16 SDPA (h={q_heads}/{kv_heads} s={seq_len} d={head_dim}): max_abs={f16_max_abs:.6} cos={f16_cos:.8}"
            );
        }

        // Also test non-zero start offset after evict_oldest.
        let (q_heads, kv_heads, head_dim) = (24, 4, 256);
        let scale = 1.0 / (head_dim as f32).sqrt();
        let config = Arc::new(TurboQuantConfig::new(8, head_dim, 711));
        let mut cache = QuantizedKvCache::new(config, kv_heads);
        let k = q8_test_tensor((1, kv_heads, 90, head_dim), 0.31, &device)?;
        let v = q8_test_tensor((1, kv_heads, 90, head_dim), 0.77, &device)?;
        let q = q8_test_tensor((1, q_heads, 1, head_dim), 0.19, &device)?;
        cache.append_packed_metal(&k, &v)?;
        cache.evict_oldest(17);
        let actual = cache
            .try_attend_metal(&q, false, scale)?
            .expect("supported offset Q8 decode")
            .flatten_all()?
            .to_vec1::<f32>()?;
        let expected = try_decode(
            &q,
            &k.narrow(2, 17, 73)?.to_dtype(DType::F16)?,
            &v.narrow(2, 17, 73)?.to_dtype(DType::F16)?,
            scale,
        )?
        .expect("supported F16 decode")
        .flatten_all()?
        .to_vec1::<f32>()?;
        let (cos, max_abs) = cosine_and_max_abs(&actual, &expected);
        assert!(
            cos >= 0.999 && max_abs <= 0.05,
            "offset Q8 decode vs F16: max_abs={max_abs:.6} cos={cos:.8}"
        );
        Ok(())
    }

    #[test]
    fn q8_prefill_and_verify_match_dense_f16_sdpa_causal() -> anyhow::Result<()> {
        use crate::turboquant::{QuantizedKvCache, TurboQuantConfig};
        use std::sync::Arc;

        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };

        // (q_heads, kv_heads, q_len, kv_len, head_dim, causal):
        // Covers seq_len = 1, 17, 128, 1024, 4096 (causal prefill, chunked
        // causal prefill, speculative verify q_len <= 16 hitting Split-K,
        // non-causal multi-query, and general head dimensions 64/128/256/512).
        for (q_heads, kv_heads, q_len, kv_len, head_dim, causal) in [
            (24, 4, 1, 1, 256, true),
            (24, 4, 8, 17, 256, true),
            (24, 4, 17, 17, 256, true),
            (24, 4, 8, 128, 256, true),
            (24, 4, 128, 128, 256, true),
            (24, 4, 8, 1024, 256, true),
            (24, 4, 16, 1024, 256, true),
            (24, 4, 128, 1024, 256, true),
            (24, 4, 8, 4096, 256, true),
            (24, 4, 128, 4096, 256, true),
            (24, 4, 37, 128, 256, false),
            (8, 2, 45, 99, 64, true),
            (16, 4, 37, 260, 128, true),
            // Causal split-K shape where early query tiles have splits with zero visible keys.
            (8, 2, 256, 287, 128, true),
            (8, 2, 17, 128, 512, true),
        ] {
            let scale = 1.0 / (head_dim as f32).sqrt();
            let q = q8_test_tensor((1, q_heads, q_len, head_dim), 0.17, &device)?;
            let k = q8_test_tensor((1, kv_heads, kv_len, head_dim), 0.43, &device)?;
            let v = q8_test_tensor((1, kv_heads, kv_len, head_dim), 0.89, &device)?;

            let config = Arc::new(TurboQuantConfig::new(8, head_dim, 711));
            let mut cache = QuantizedKvCache::new(config, kv_heads);
            if kv_len > q_len {
                cache.append_packed_metal(
                    &k.narrow(2, 0, kv_len - q_len)?,
                    &v.narrow(2, 0, kv_len - q_len)?,
                )?;
            }

            // Probe zero dense-KV peak allocation on the 4096-token cases.
            if kv_len == 4096 && head_dim == 256 {
                cache.append_packed_metal(
                    &k.narrow(2, kv_len - q_len, q_len)?,
                    &v.narrow(2, kv_len - q_len, q_len)?,
                )?;
                let (delta, actual) = min_allocation_growth(&device, || {
                    Ok(cache
                        .try_attend_metal(&q, causal, scale)?
                        .expect("supported Q8 prefill geometry"))
                })?;
                let dense_f16_kv_bytes =
                    2 * kv_heads * kv_len * head_dim * DType::F16.size_in_bytes();
                let output_bytes = q_heads * q_len * head_dim * DType::F32.size_in_bytes();
                // Allow Q rotation + output + small Split-K partials, never a dense KV buffer.
                assert!(
                    delta < dense_f16_kv_bytes / 2 + output_bytes * 4,
                    "Q8 prefill (q={q_len}, kv={kv_len}) allocated {delta} bytes vs dense KV {dense_f16_kv_bytes}"
                );
                let actual_vec = actual.flatten_all()?.to_vec1::<f32>()?;
                let expected = f32_reference_sdpa(
                    &q,
                    &k.to_dtype(DType::F16)?,
                    &v.to_dtype(DType::F16)?,
                    causal,
                    scale,
                )?
                .flatten_all()?
                .to_vec1::<f32>()?;
                let (f16_cos, f16_max_abs) = cosine_and_max_abs(&actual_vec, &expected);
                println!(
                    "q8_prefill q={q_len} kv={kv_len} d={head_dim}: delta={delta} B vs dense_f16_kv={dense_f16_kv_bytes} B, vs_f16(max={f16_max_abs:.5}, cos={f16_cos:.6})"
                );
                assert!(
                    f16_cos >= 0.999 && f16_max_abs <= 0.05,
                    "Q8 prefill vs F16 (q={q_len} kv={kv_len} d={head_dim}): max_abs={f16_max_abs:.6} cos={f16_cos:.8}"
                );
                continue;
            }

            let actual = if q_len == 1 {
                // Exercise try_q8_prefill directly for q_len=1 as well.
                cache.append_packed_metal(&k, &v)?;
                let (pk, pv, signs) = cache.packed_metal_kv()?;
                let q_rot = crate::turboquant_metal::rotate_attention(&q, &signs, false)?;
                let out_rot = try_q8_prefill(&q_rot, &pk, &pv, head_dim, causal, scale)?
                    .expect("supported Q8 prefill geometry");
                crate::turboquant_metal::rotate_attention(&out_rot, &signs, true)?
            } else {
                cache
                    .try_append_and_attend_metal(
                        &q,
                        &k.narrow(2, kv_len - q_len, q_len)?,
                        &v.narrow(2, kv_len - q_len, q_len)?,
                        causal,
                        scale,
                    )?
                    .expect("supported Q8 prefill geometry")
            };
            let actual_vec = actual.flatten_all()?.to_vec1::<f32>()?;

            // 1. Exact kernel parity against F32 SDPA over the cache's dequantized TQ8 K/V.
            let (tq_k, tq_v) = cache.update(&k.narrow(2, 0, 1)?, &v.narrow(2, 0, 1)?)?;
            cache.discard_newest(1)?;
            let tq_ref = f32_reference_sdpa(
                &q,
                &tq_k.narrow(2, 0, kv_len)?,
                &tq_v.narrow(2, 0, kv_len)?,
                causal,
                scale,
            )?
            .flatten_all()?
            .to_vec1::<f32>()?;
            let (tq_cos, tq_max_abs) = cosine_and_max_abs(&actual_vec, &tq_ref);
            // The tensor kernel rounds queries to half, which moves an
            // output by up to a few 1e-4 against this F32-query reference.
            assert!(
                tq_max_abs <= 5e-4 && tq_cos >= 0.999_999,
                "Q8 prefill kernel parity drift (h={q_heads}/{kv_heads} q={q_len} kv={kv_len} d={head_dim} causal={causal}): max_abs={tq_max_abs:.6} cos={tq_cos:.8}"
            );

            // 2. Accuracy against dense F16 SDPA on the original unquantized K/V.
            let f16_ref = f32_reference_sdpa(
                &q,
                &k.to_dtype(DType::F16)?,
                &v.to_dtype(DType::F16)?,
                causal,
                scale,
            )?
            .flatten_all()?
            .to_vec1::<f32>()?;
            let (f16_cos, f16_max_abs) = cosine_and_max_abs(&actual_vec, &f16_ref);
            println!(
                "q8_prefill h={q_heads}/{kv_heads} q={q_len} kv={kv_len} d={head_dim} causal={causal}: tq_parity(max={tq_max_abs:.2e}, cos={tq_cos:.7}) vs_f16(max={f16_max_abs:.5}, cos={f16_cos:.6})"
            );
            assert!(
                f16_cos >= 0.999 && f16_max_abs <= 0.05,
                "Q8 prefill vs F16 SDPA (h={q_heads}/{kv_heads} q={q_len} kv={kv_len} d={head_dim} causal={causal}): max_abs={f16_max_abs:.6} cos={f16_cos:.8}"
            );
        }

        // Full 4096-token causal prefill processed in 128-token chunks (matching
        // production chunked prefill) compared against exact F16 causal attention
        // on the final chunk.
        let (q_heads, kv_heads, head_dim) = (24, 4, 256);
        let scale = 1.0 / (head_dim as f32).sqrt();
        let total_seq = 4096;
        let chunk = 128;
        let k_all = q8_test_tensor((1, kv_heads, total_seq, head_dim), 0.29, &device)?;
        let v_all = q8_test_tensor((1, kv_heads, total_seq, head_dim), 0.67, &device)?;
        let q_last = q8_test_tensor((1, q_heads, chunk, head_dim), 0.11, &device)?;
        let mut cache =
            QuantizedKvCache::new(Arc::new(TurboQuantConfig::new(8, head_dim, 711)), kv_heads);
        for start in (0..total_seq - chunk).step_by(chunk) {
            cache.append_packed_metal(
                &k_all.narrow(2, start, chunk)?,
                &v_all.narrow(2, start, chunk)?,
            )?;
        }
        let actual_last = cache
            .try_append_and_attend_metal(
                &q_last,
                &k_all.narrow(2, total_seq - chunk, chunk)?,
                &v_all.narrow(2, total_seq - chunk, chunk)?,
                true,
                scale,
            )?
            .expect("chunked 4096 prefill")
            .flatten_all()?
            .to_vec1::<f32>()?;
        let expected_last = f32_reference_sdpa(
            &q_last,
            &k_all.to_dtype(DType::F16)?,
            &v_all.to_dtype(DType::F16)?,
            true,
            scale,
        )?
        .flatten_all()?
        .to_vec1::<f32>()?;
        let (cos, max_abs) = cosine_and_max_abs(&actual_last, &expected_last);
        assert!(
            cos >= 0.999 && max_abs <= 0.05,
            "chunked 4096 Q8 prefill vs F16: max_abs={max_abs:.6} cos={cos:.8}"
        );

        // Cover non-4-aligned contiguous F32 query views (`start_offset % 4 != 0`)
        // for both decode and prefill, verifying packed_float4 loads have no UB.
        for q_len in [1usize, 17usize] {
            let (q_heads, kv_heads, kv_len, head_dim) = (24, 4, 64, 256);
            let scale = 1.0 / (head_dim as f32).sqrt();
            let elems = q_heads * q_len * head_dim;
            let prefix = 3usize; // start_offset % 4 == 3 (12 bytes, not 16-byte aligned)
            let mut backing_vals = vec![77.0f32; prefix];
            backing_vals.extend((0..elems).map(|i| (i as f32 * 0.13 + 0.21).sin() * 0.7));
            backing_vals.extend([88.0f32; 5]);
            let q_backing = Tensor::from_vec(backing_vals, (prefix + elems + 5,), &device)?;
            let q_unaligned = q_backing
                .narrow(0, prefix, elems)?
                .reshape((1, q_heads, q_len, head_dim))?;
            assert!(q_unaligned.is_contiguous());
            assert_eq!(q_unaligned.layout().start_offset() % 4, 3);

            let k = q8_test_tensor((1, kv_heads, kv_len, head_dim), 0.37, &device)?;
            let v = q8_test_tensor((1, kv_heads, kv_len, head_dim), 0.73, &device)?;
            let mut cache =
                QuantizedKvCache::new(Arc::new(TurboQuantConfig::new(8, head_dim, 711)), kv_heads);
            cache.append_packed_metal(&k, &v)?;
            let (pk, pv, signs) = cache.packed_metal_kv()?;
            let q_aligned = q_unaligned.force_contiguous()?;
            let expected = try_q8_sdpa(&q_aligned, &pk, &pv, head_dim, q_len > 1, scale)?
                .expect("aligned Q8 SDPA")
                .flatten_all()?
                .to_vec1::<f32>()?;
            let actual = try_q8_sdpa(&q_unaligned, &pk, &pv, head_dim, q_len > 1, scale)?
                .expect("unaligned Q8 SDPA")
                .flatten_all()?
                .to_vec1::<f32>()?;
            let (cos, max_abs) = cosine_and_max_abs(&actual, &expected);
            assert!(
                max_abs <= 1e-6 && cos >= 0.999_999,
                "unaligned F32 query view (q_len={q_len}) diverged: max_abs={max_abs:.2e} cos={cos:.8}"
            );
            drop(signs);
        }
        Ok(())
    }

    #[test]
    fn metal_sdpa_prefill_msl_avoids_neg_inf_sentinel_comparisons() {
        for source in [SDPA_F16KV_PREFILL_MSL, SDPA_Q8KV_MSL] {
            assert!(
                !source.contains("== -INFINITY"),
                "Metal SDPA kernel must track validity explicitly instead of comparing against -INFINITY"
            );
        }
    }

    #[test]
    fn metal_f16kv_sdpa_avoids_magic_sentinel_and_32bit_offsets() -> anyhow::Result<()> {
        assert!(
            !SDPA_F16KV_MSL.contains("-1e9"),
            "F16 KV decode SDPA must not use a -1e9 sentinel for softmax max"
        );
        assert!(SDPA_F16KV_MSL.contains("if (simd_gid == 0 && simd_lid == 0)"));
        assert!(SDPA_F16KV_MSL.contains("sum_exp_score > 0.0f"));
        assert!(SDPA_F16KV_MSL.contains("const ulong row ="));
        assert!(SDPA_F16KV_PREFILL_MSL.contains("const ulong u_batch ="));
        assert!(SDPA_F16KV_PREFILL_MSL.contains("u_batch * ulong(k_batch_stride)"));

        // CPU inputs cleanly decline Metal fast paths.
        let q = Tensor::zeros((1, 2, 1, 64), DType::F32, &Device::Cpu)?;
        let k = Tensor::zeros((1, 2, 4, 64), DType::F16, &Device::Cpu)?;
        let v = Tensor::zeros((1, 2, 4, 64), DType::F16, &Device::Cpu)?;
        assert!(try_decode(&q, &k, &v, 0.125)?.is_none());
        assert!(try_prefill(&q, &k, &v, 0.125)?.is_none());

        // On Metal, verify decode handles very large negative scores (< -1e9) accurately.
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        let q_big = Tensor::full(10_000.0f32, (1, 1, 1, 64), &device)?;
        let k_neg = Tensor::full(-2_000.0f32, (1, 1, 4, 64), &device)?.to_dtype(DType::F16)?;
        let v_vals = Tensor::from_vec(
            (0..4 * 64)
                .map(|i| ((i % 13) as f32 - 6.0) * 0.25)
                .collect::<Vec<_>>(),
            (1, 1, 4, 64),
            &device,
        )?
        .to_dtype(DType::F16)?;
        let out = try_decode(&q_big, &k_neg, &v_vals, 1.0)?
            .expect("Metal F16 decode runs on large negative scores")
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert!(
            out.iter().all(|v| v.is_finite()),
            "large negative scores must produce finite output"
        );
        Ok(())
    }

    #[test]
    fn metal_f16kv_gqa_decode_matches_reference_for_256_and_512() -> anyhow::Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        for &(batch, q_heads, kv_heads, kv_seq, head_dim, scale) in &[
            (1usize, 32, 16, 64, 256, 1.0f32),
            (1, 32, 16, 1024, 256, 1.0f32),
            (2, 8, 4, 317, 256, 0.0625f32),
            (1, 32, 4, 48, 512, 1.0f32),
            (1, 32, 4, 1537, 512, 1.0f32),
            (1, 8, 4, 513, 512, 0.044f32),
        ] {
            let q = Tensor::from_vec(
                (0..batch * q_heads * head_dim)
                    .map(|i| ((i * 7 % 97) as f32 - 48.0) * 0.025)
                    .collect::<Vec<_>>(),
                (batch, q_heads, 1, head_dim),
                &device,
            )?;
            let cap = kv_seq + 19;
            let k = Tensor::from_vec(
                (0..batch * kv_heads * cap * head_dim)
                    .map(|i| ((i * 13 % 89) as f32 - 44.0) * 0.02)
                    .collect::<Vec<_>>(),
                (batch, kv_heads, cap, head_dim),
                &device,
            )?
            .to_dtype(DType::F16)?
            .narrow(2, 0, kv_seq)?;
            let v = Tensor::from_vec(
                (0..batch * kv_heads * cap * head_dim)
                    .map(|i| ((i * 11 % 83) as f32 - 41.0) * 0.02)
                    .collect::<Vec<_>>(),
                (batch, kv_heads, cap, head_dim),
                &device,
            )?
            .to_dtype(DType::F16)?
            .narrow(2, 0, kv_seq)?;
            let expected = f32_reference_sdpa(
                &q.to_dtype(DType::F16)?.to_dtype(DType::F32)?,
                &k,
                &v,
                false,
                scale,
            )?
            .flatten_all()?
            .to_vec1::<f32>()?;
            let actual = try_decode_gqa(&q, &k, &v, scale)?
                .expect("GQA F16 decode should dispatch")
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(actual.len(), expected.len());
            let max_abs = actual
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_abs < 5e-4,
                "GQA F16 decode drifted for ({batch},{q_heads},{kv_heads},{kv_seq},{head_dim}): max_abs={max_abs}"
            );
        }
        Ok(())
    }
}
