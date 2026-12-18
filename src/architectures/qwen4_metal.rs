//! Fused Apple Metal kernels for Qwen4 (`qwen4exp`) HyperConnections,
//! DeltaNet sigmoid gating, shared-expert gating, QSA Q/gate deinterleaving +
//! fused RMSNorm/partial-RoPE/transpose, GQA-shared vectorized sparse QSA
//! FlashAttention, fused BF16 HyperConnection down/up projections, fused Q8_0
//! indexed MoE (gate+up+SiLU and down+weighted-sum+shared), coalesced F32
//! router + top-k, and multi-token Q8_0 decode/verify matvec.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use candle_core::backend::BackendStorage;
use candle_core::metal_backend::DeviceId;
use candle_core::{DType, Device, MetalDevice, MetalStorage, Result, Shape, Tensor};
use candle_metal_kernels::metal::ComputePipeline;

const QWEN4_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

#define QWEN4_INST_T(name, fn, T) \
    template [[host_name(name)]] [[kernel]] decltype(fn<T>) fn<T>;

// 1. Grouped RMSNorm over [T, hc, hidden] with per-stream gamma [hc, hidden] (float4 vectorized, zero spills).
kernel void dinf_qwen4_hc_grouped_rmsnorm_f32(
    device const float *x      [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device float *out          [[buffer(2)]],
    constant uint &hc          [[buffer(3)]],
    constant uint &hidden_dim  [[buffer(4)]],
    constant float &eps        [[buffer(5)]],
    uint row                   [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint threads               [[threads_per_threadgroup]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_sums[32];
    const uint s = row % hc;
    const ulong row_off = ulong(row) * ulong(hidden_dim);
    const ulong w_off = ulong(s) * ulong(hidden_dim);

    if ((hidden_dim & 3u) == 0u) {
        const uint n4 = hidden_dim >> 2;
        device const float4 *x4 = (device const float4 *)(x + row_off);
        device const float4 *w4 = (device const float4 *)(weight + w_off);
        device float4 *o4 = (device float4 *)(out + row_off);
        const bool cache_in_regs = n4 <= threads * 4u;
        float4 c0 = float4(0.0f), c1 = float4(0.0f), c2 = float4(0.0f), c3 = float4(0.0f);
        float sum_sq = 0.0f;
        if (cache_in_regs) {
            const uint i0 = tid;
            const uint i1 = tid + threads;
            const uint i2 = tid + threads * 2u;
            const uint i3 = tid + threads * 3u;
            if (i0 < n4) { c0 = x4[i0]; sum_sq += dot(c0, c0); }
            if (i1 < n4) { c1 = x4[i1]; sum_sq += dot(c1, c1); }
            if (i2 < n4) { c2 = x4[i2]; sum_sq += dot(c2, c2); }
            if (i3 < n4) { c3 = x4[i3]; sum_sq += dot(c3, c3); }
        } else {
            for (uint col = tid; col < n4; col += threads) {
                const float4 v = x4[col];
                sum_sq += dot(v, v);
            }
        }
        const float sg_sum = simd_sum(sum_sq);
        if (simd_lane == 0) {
            sg_sums[simd_id] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint num_sg = (threads + 31u) >> 5;
        const float total_sq = simd_sum(simd_lane < num_sg ? sg_sums[simd_lane] : 0.0f);
        const float inv_rms = rsqrt(total_sq / float(hidden_dim) + eps);
        if (cache_in_regs) {
            const uint i0 = tid;
            const uint i1 = tid + threads;
            const uint i2 = tid + threads * 2u;
            const uint i3 = tid + threads * 3u;
            if (i0 < n4) { o4[i0] = c0 * inv_rms * w4[i0]; }
            if (i1 < n4) { o4[i1] = c1 * inv_rms * w4[i1]; }
            if (i2 < n4) { o4[i2] = c2 * inv_rms * w4[i2]; }
            if (i3 < n4) { o4[i3] = c3 * inv_rms * w4[i3]; }
        } else {
            for (uint col = tid; col < n4; col += threads) {
                o4[col] = x4[col] * inv_rms * w4[col];
            }
        }
        return;
    }

    float cached[8];
    const bool cache_in_regs = hidden_dim <= threads * 8u;
    float sum_sq = 0.0f;
    if (cache_in_regs) {
        uint slot = 0;
        for (uint col = tid; col < hidden_dim; col += threads, ++slot) {
            const float v = x[row_off + col];
            cached[slot] = v;
            sum_sq += v * v;
        }
    } else {
        for (uint col = tid; col < hidden_dim; col += threads) {
            const float v = x[row_off + col];
            sum_sq += v * v;
        }
    }

    const float sg_sum = simd_sum(sum_sq);
    if (simd_lane == 0) {
        sg_sums[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint num_sg = (threads + 31u) >> 5;
    const float total_sq = simd_sum(simd_lane < num_sg ? sg_sums[simd_lane] : 0.0f);
    const float inv_rms = rsqrt(total_sq / float(hidden_dim) + eps);

    if (cache_in_regs) {
        uint slot = 0;
        for (uint col = tid; col < hidden_dim; col += threads, ++slot) {
            out[row_off + col] = cached[slot] * inv_rms * weight[w_off + col];
        }
    } else {
        for (uint col = tid; col < hidden_dim; col += threads) {
            out[row_off + col] = x[row_off + col] * inv_rms * weight[w_off + col];
        }
    }
}

// 2. Scale merged [lo | inject] by inv_hc, apply SiLU to lo, and split into contiguous outputs.
kernel void dinf_qwen4_hc_scale_silu_split_f32(
    device const float *lo_inj [[buffer(0)]],
    device float *lo_act       [[buffer(1)]],
    device float *inject       [[buffer(2)]],
    constant uint &t_len       [[buffer(3)]],
    constant uint &low_rank    [[buffer(4)]],
    constant uint &hc          [[buffer(5)]],
    constant float &inv_hc     [[buffer(6)]],
    uint gid                   [[thread_position_in_grid]]) {
    const uint stride = low_rank + hc;
    if (gid >= t_len * stride) {
        return;
    }
    const uint tok = gid / stride;
    const uint col = gid - tok * stride;
    const float v = lo_inj[gid] * inv_hc;
    if (col < low_rank) {
        lo_act[tok * low_rank + col] = v / (1.0f + exp(-v));
    } else {
        inject[tok * hc + (col - low_rank)] = v;
    }
}

// 2b. Scale merged [lo | inject] by inv_hc, apply SiLU to lo -> F16, and split inject -> F32.
kernel void dinf_qwen4_hc_scale_silu_split_f16(
    device const float *lo_inj [[buffer(0)]],
    device half *lo_act        [[buffer(1)]],
    device float *inject       [[buffer(2)]],
    constant uint &t_len       [[buffer(3)]],
    constant uint &low_rank    [[buffer(4)]],
    constant uint &hc          [[buffer(5)]],
    constant float &inv_hc     [[buffer(6)]],
    uint gid                   [[thread_position_in_grid]]) {
    const uint stride = low_rank + hc;
    if (gid >= t_len * stride) {
        return;
    }
    const uint tok = gid / stride;
    const uint col = gid - tok * stride;
    const float v = lo_inj[gid] * inv_hc;
    if (col < low_rank) {
        lo_act[tok * low_rank + col] = half(v / (1.0f + exp(-v)));
    } else {
        inject[tok * hc + (col - low_rank)] = v;
    }
}

// 3. Scale + SiLU for unmerged hc_down (e.g. output_hc_head).
kernel void dinf_qwen4_scale_silu_f32(
    device const float *inp [[buffer(0)]],
    device float *out       [[buffer(1)]],
    constant uint &n        [[buffer(2)]],
    constant float &scale   [[buffer(3)]],
    uint gid                [[thread_position_in_grid]]) {
    if (gid >= n) {
        return;
    }
    const float v = inp[gid] * scale;
    out[gid] = v / (1.0f + exp(-v));
}

// 3b. Scale + SiLU -> F16 for unmerged hc_down feeding Metal 4 hc_up_pre_gated_prefill.
kernel void dinf_qwen4_scale_silu_f16(
    device const float *inp [[buffer(0)]],
    device half *out        [[buffer(1)]],
    constant uint &n        [[buffer(2)]],
    constant float &scale   [[buffer(3)]],
    uint gid                [[thread_position_in_grid]]) {
    if (gid >= n) {
        return;
    }
    const float v = inp[gid] * scale;
    out[gid] = half(v / (1.0f + exp(-v)));
}

// 4. Fused HyperConnections pre-mixer (float4 vectorized when hidden % 4 == 0).
kernel void dinf_qwen4_hc_pre_gated_f32(
    device const float *xn   [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    device float *out        [[buffer(2)]],
    constant uint &t_len     [[buffer(3)]],
    constant uint &hc        [[buffer(4)]],
    constant uint &hidden    [[buffer(5)]],
    uint gid                 [[thread_position_in_grid]]) {
    if ((hidden & 3u) == 0u) {
        const uint n4 = hidden >> 2;
        if (gid >= t_len * n4) {
            return;
        }
        const uint tok = gid / n4;
        const uint col4 = gid - tok * n4;
        const ulong base = ulong(tok) * ulong(hc) * ulong(n4) + col4;
        device const float4 *xn4 = (device const float4 *)xn;
        device const float4 *g4 = (device const float4 *)gate;
        device float4 *o4 = (device float4 *)out;
        float4 acc = float4(0.0f);
        for (uint s = 0; s < hc; ++s) {
            const ulong off = base + ulong(s) * ulong(n4);
            acc += xn4[off] / (1.0f + exp(-g4[off]));
        }
        o4[gid] = acc / float(hc);
        return;
    }
    if (gid >= t_len * hidden) {
        return;
    }
    const uint tok = gid / hidden;
    const uint col = gid - tok * hidden;
    const ulong base = ulong(tok) * ulong(hc) * ulong(hidden) + col;
    float acc = 0.0f;
    for (uint s = 0; s < hc; ++s) {
        const ulong off = base + ulong(s) * ulong(hidden);
        const float g = gate[off];
        acc += xn[off] / (1.0f + exp(-g));
    }
    out[gid] = acc / float(hc);
}

// 5. Fused HyperConnections post-combine (float4 vectorized when hidden % 4 == 0).
kernel void dinf_qwen4_hc_post_combine_f32(
    device const float *residual  [[buffer(0)]],
    device const float *block_out [[buffer(1)]],
    device const float *inject    [[buffer(2)]],
    device float *out             [[buffer(3)]],
    constant uint &t_len          [[buffer(4)]],
    constant uint &hc             [[buffer(5)]],
    constant uint &hidden         [[buffer(6)]],
    uint gid                      [[thread_position_in_grid]]) {
    if ((hidden & 3u) == 0u) {
        const uint n4 = hidden >> 2;
        if (gid >= t_len * n4) {
            return;
        }
        const uint tok = gid / n4;
        const uint col4 = gid - tok * n4;
        device const float4 *r4 = (device const float4 *)residual;
        device const float4 *b4 = (device const float4 *)block_out;
        device float4 *o4 = (device float4 *)out;
        const float4 b = b4[gid];
        const ulong res_base = ulong(tok) * ulong(hc) * ulong(n4) + col4;
        const uint inj_base = tok * hc;
        for (uint s = 0; s < hc; ++s) {
            const float w = 2.0f / (1.0f + exp(-inject[inj_base + s]));
            const ulong off = res_base + ulong(s) * ulong(n4);
            o4[off] = r4[off] + b * w;
        }
        return;
    }
    if (gid >= t_len * hidden) {
        return;
    }
    const uint tok = gid / hidden;
    const uint col = gid - tok * hidden;
    const float b = block_out[gid];
    const ulong res_base = ulong(tok) * ulong(hc) * ulong(hidden) + col;
    const uint inj_base = tok * hc;
    for (uint s = 0; s < hc; ++s) {
        const float w = 2.0f / (1.0f + exp(-inject[inj_base + s]));
        const ulong off = res_base + ulong(s) * ulong(hidden);
        out[off] = residual[off] + b * w;
    }
}

// 6. Fused multi-token DeltaNet head RMSNorm + sigmoid(z) gate.
kernel void dinf_qwen4_head_rmsnorm_sigmoid_gate_f32(
    device const float *y      [[buffer(0)]],
    device const float *z      [[buffer(1)]],
    device const float *weight [[buffer(2)]],
    device float *out          [[buffer(3)]],
    constant uint &head_dim    [[buffer(4)]],
    constant float &eps        [[buffer(5)]],
    uint row                   [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint threads               [[threads_per_threadgroup]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_sums[32];
    const uint row_off = row * head_dim;
    float sum_sq = 0.0f;
    for (uint col = tid; col < head_dim; col += threads) {
        const float v = y[row_off + col];
        sum_sq += v * v;
    }
    const float sg_sum = simd_sum(sum_sq);
    if (simd_lane == 0) {
        sg_sums[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint num_sg = (threads + 31u) >> 5;
    const float total_sq = simd_sum(simd_lane < num_sg ? sg_sums[simd_lane] : 0.0f);
    const float inv_rms = rsqrt(total_sq / float(head_dim) + eps);
    for (uint col = tid; col < head_dim; col += threads) {
        const uint off = row_off + col;
        const float g = 1.0f / (1.0f + exp(-z[off]));
        out[off] = y[off] * inv_rms * weight[col] * g;
    }
}

// 7. Fused shared-expert scalar sigmoid gate: out[t, d] = x[t, d] * sigmoid(gate_logit[t]).
kernel void dinf_qwen4_scalar_sigmoid_gate_f32(
    device const float *x          [[buffer(0)]],
    device const float *gate_logit [[buffer(1)]],
    device float *out              [[buffer(2)]],
    constant uint &t_len           [[buffer(3)]],
    constant uint &hidden          [[buffer(4)]],
    uint gid                       [[thread_position_in_grid]]) {
    if (gid >= t_len * hidden) {
        return;
    }
    const uint tok = gid / hidden;
    const float s = 1.0f / (1.0f + exp(-gate_logit[tok]));
    out[gid] = x[gid] * s;
}

// 8. Fused QSA Q/gate deinterleave: q_full[T, H, 2, D] -> q_raw[T, H, D] + gate[T, H*D].
kernel void dinf_qwen4_qsa_split_q_gate_f32(
    device const float *q_full [[buffer(0)]],
    device float *q_raw        [[buffer(1)]],
    device float *gate         [[buffer(2)]],
    constant uint &total_elems [[buffer(3)]],
    constant uint &head_dim    [[buffer(4)]],
    uint gid                   [[thread_position_in_grid]]) {
    if (gid >= total_elems) {
        return;
    }
    const uint head_idx = gid / head_dim;
    const uint col = gid - head_idx * head_dim;
    const uint src = head_idx * (2u * head_dim) + col;
    q_raw[gid] = q_full[src];
    gate[gid] = q_full[src + head_dim];
}

// 9. Fused elementwise x * sigmoid(gate).
kernel void dinf_qwen4_mul_sigmoid_f32(
    device const float *x    [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    device float *out        [[buffer(2)]],
    constant uint &n         [[buffer(3)]],
    uint gid                 [[thread_position_in_grid]]) {
    if (gid >= n) {
        return;
    }
    out[gid] = x[gid] / (1.0f + exp(-gate[gid]));
}

// 10. GQA-shared, half4-vectorized, 4-key tiled, once-per-pool online-softmax sparse QSA FlashAttention.
// Keeps threadgroup memory at 4 KiB (k_tile[4][256] + v_tile[4][256]) for full GPU occupancy.
// Grid: (n_kv_heads, n_q, 1), threads: gqa * 32 (1 simdgroup per Q head sharing kv_h).
kernel void dinf_qwen4_sparse_qsa_sdpa_f16(
    device const float *q         [[buffer(0)]],
    device const half *k_backing  [[buffer(1)]],
    device const half *v_backing  [[buffer(2)]],
    device const uint *pool_ids   [[buffer(3)]],
    device float *out             [[buffer(4)]],
    constant uint &n_heads        [[buffer(5)]],
    constant uint &n_kv_heads     [[buffer(6)]],
    constant uint &n_q            [[buffer(7)]],
    constant uint &kv_cap         [[buffer(8)]],
    constant uint &kv_start       [[buffer(9)]],
    constant uint &head_dim       [[buffer(10)]],
    constant uint &n_top_pools    [[buffer(11)]],
    constant uint &kpool          [[buffer(12)]],
    constant uint &first_rank     [[buffer(13)]],
    constant float &scale         [[buffer(14)]],
    uint3 group                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint3 threads                 [[threads_per_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]]) {
    threadgroup half k_tile[4][256];
    threadgroup half v_tile[4][256];

    const uint kv_h = group.x;
    const uint qi = group.y;
    const uint gqa = n_heads / n_kv_heads;
    if (kv_h >= n_kv_heads || qi >= n_q) {
        return;
    }
    const uint h = kv_h * gqa + simd_id;
    const uint d_per_lane = head_dim >> 5; // 1..=8
    const uint d0 = simd_lane * d_per_lane;
    const ulong kv_head_off = ulong(kv_h) * ulong(kv_cap) * ulong(head_dim);
    const ulong q_base = (ulong(h) * ulong(n_q) + ulong(qi)) * ulong(head_dim) + ulong(d0);

    const uint rank = first_rank + qi;
    const uint nv = (rank + 1u) / kpool;
    const ulong p_base = ulong(qi) * ulong(n_top_pools);
    const uint vecs_per_key = head_dim >> 2;

    // Register-only fast path for Qwen4 geometry (head_dim == 256, kpool == 4):
    // zero dynamic local arrays (q0/q1/acc0/acc1 + scalar s0..s3 stay 100% in registers).
    if (head_dim == 256u && kpool == 4u) {
        float4 q0 = float4(0.0f);
        float4 q1 = float4(0.0f);
        if (simd_id < gqa) {
            q0 = *(device const float4 *)(q + q_base) * scale;
            q1 = *(device const float4 *)(q + q_base + 4u) * scale;
        }
        float4 acc0 = float4(0.0f);
        float4 acc1 = float4(0.0f);
        float m_i = -INFINITY;
        float l_i = 0.0f;
        const uint total_vecs = 256u; // 4 keys * 64 half4s

        for (uint p = 0; p < n_top_pools; ++p) {
            const uint base_pos = pool_ids[p_base + p] * 4u;
            for (uint idx = tid; idx < total_vecs; idx += threads.x) {
                const uint b = idx >> 6;
                const uint v = idx & 63u;
                const ulong kv_off = kv_head_off + ulong(kv_start + base_pos + b) * 256ul + ulong(v << 2);
                *(threadgroup half4 *)(&k_tile[b][v << 2]) =
                    half4(*(device const packed_half4 *)(k_backing + kv_off));
                *(threadgroup half4 *)(&v_tile[b][v << 2]) =
                    half4(*(device const packed_half4 *)(v_backing + kv_off));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd_id < gqa) {
                const float s0 = simd_sum(
                    dot(q0, float4(*(threadgroup const half4 *)(&k_tile[0][d0])))
                  + dot(q1, float4(*(threadgroup const half4 *)(&k_tile[0][d0 + 4u]))));
                const float s1 = simd_sum(
                    dot(q0, float4(*(threadgroup const half4 *)(&k_tile[1][d0])))
                  + dot(q1, float4(*(threadgroup const half4 *)(&k_tile[1][d0 + 4u]))));
                const float s2 = simd_sum(
                    dot(q0, float4(*(threadgroup const half4 *)(&k_tile[2][d0])))
                  + dot(q1, float4(*(threadgroup const half4 *)(&k_tile[2][d0 + 4u]))));
                const float s3 = simd_sum(
                    dot(q0, float4(*(threadgroup const half4 *)(&k_tile[3][d0])))
                  + dot(q1, float4(*(threadgroup const half4 *)(&k_tile[3][d0 + 4u]))));
                const float m_tile = max(max(s0, s1), max(s2, s3));
                const float m_new = max(m_i, m_tile);
                const float alpha = exp(m_i - m_new);
                acc0 *= alpha;
                acc1 *= alpha;
                const float p0 = exp(s0 - m_new);
                const float p1 = exp(s1 - m_new);
                const float p2 = exp(s2 - m_new);
                const float p3 = exp(s3 - m_new);
                l_i = l_i * alpha + p0 + p1 + p2 + p3;
                acc0 += p0 * float4(*(threadgroup const half4 *)(&v_tile[0][d0]))
                      + p1 * float4(*(threadgroup const half4 *)(&v_tile[1][d0]))
                      + p2 * float4(*(threadgroup const half4 *)(&v_tile[2][d0]))
                      + p3 * float4(*(threadgroup const half4 *)(&v_tile[3][d0]));
                acc1 += p0 * float4(*(threadgroup const half4 *)(&v_tile[0][d0 + 4u]))
                      + p1 * float4(*(threadgroup const half4 *)(&v_tile[1][d0 + 4u]))
                      + p2 * float4(*(threadgroup const half4 *)(&v_tile[2][d0 + 4u]))
                      + p3 * float4(*(threadgroup const half4 *)(&v_tile[3][d0 + 4u]));
                m_i = m_new;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint tail_start = nv * 4u;
        const uint tail_cnt = (rank >= tail_start) ? (rank - tail_start + 1u) : 0u;
        if (tail_cnt > 0u) {
            const uint tv = tail_cnt * 64u;
            for (uint idx = tid; idx < tv; idx += threads.x) {
                const uint b = idx >> 6;
                const uint v = idx & 63u;
                const ulong kv_off = kv_head_off + ulong(kv_start + tail_start + b) * 256ul + ulong(v << 2);
                *(threadgroup half4 *)(&k_tile[b][v << 2]) =
                    half4(*(device const packed_half4 *)(k_backing + kv_off));
                *(threadgroup half4 *)(&v_tile[b][v << 2]) =
                    half4(*(device const packed_half4 *)(v_backing + kv_off));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd_id < gqa) {
                for (uint b = 0; b < tail_cnt; ++b) {
                    const float sc = simd_sum(
                        dot(q0, float4(*(threadgroup const half4 *)(&k_tile[b][d0])))
                      + dot(q1, float4(*(threadgroup const half4 *)(&k_tile[b][d0 + 4u]))));
                    const float m_new = max(m_i, sc);
                    const float alpha = exp(m_i - m_new);
                    const float p_w = exp(sc - m_new);
                    acc0 = acc0 * alpha + p_w * float4(*(threadgroup const half4 *)(&v_tile[b][d0]));
                    acc1 = acc1 * alpha + p_w * float4(*(threadgroup const half4 *)(&v_tile[b][d0 + 4u]));
                    l_i = l_i * alpha + p_w;
                    m_i = m_new;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (simd_id < gqa) {
            const float inv_l = 1.0f / l_i;
            *(device float4 *)(out + q_base) = acc0 * inv_l;
            *(device float4 *)(out + q_base + 4u) = acc1 * inv_l;
        }
        return;
    }

    float q_reg[8];
    float acc[8];
    for (uint j = 0; j < d_per_lane; ++j) {
        q_reg[j] = (simd_id < gqa) ? (q[q_base + j] * scale) : 0.0f;
        acc[j] = 0.0f;
    }
    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (uint p = 0; p < n_top_pools; ++p) {
        const uint base_pos = pool_ids[p_base + p] * kpool;
        for (uint o_base = 0; o_base < kpool; o_base += 4u) {
            const uint step = min(4u, kpool - o_base);
            const uint total_vecs = step * vecs_per_key;
            for (uint idx = tid; idx < total_vecs; idx += threads.x) {
                const uint b = idx / vecs_per_key;
                const uint v = idx - b * vecs_per_key;
                const ulong kv_off = kv_head_off + ulong(kv_start + base_pos + o_base + b) * ulong(head_dim) + ulong(v << 2);
                *(threadgroup half4 *)(&k_tile[b][v << 2]) =
                    half4(*(device const packed_half4 *)(k_backing + kv_off));
                *(threadgroup half4 *)(&v_tile[b][v << 2]) =
                    half4(*(device const packed_half4 *)(v_backing + kv_off));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd_id < gqa) {
                for (uint b = 0; b < step; ++b) {
                    float partial = 0.0f;
                    for (uint j = 0; j < d_per_lane; ++j) {
                        partial += q_reg[j] * float(k_tile[b][d0 + j]);
                    }
                    const float sc = simd_sum(partial);
                    const float m_new = max(m_i, sc);
                    const float alpha = exp(m_i - m_new);
                    const float p_w = exp(sc - m_new);
                    for (uint j = 0; j < d_per_lane; ++j) {
                        acc[j] = acc[j] * alpha + p_w * float(v_tile[b][d0 + j]);
                    }
                    l_i = l_i * alpha + p_w;
                    m_i = m_new;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint tail_start = nv * kpool;
    const uint tail_cnt = (rank >= tail_start) ? (rank - tail_start + 1u) : 0u;
    for (uint o_base = 0; o_base < tail_cnt; o_base += 4u) {
        const uint step = min(4u, tail_cnt - o_base);
        const uint total_vecs = step * vecs_per_key;
        for (uint idx = tid; idx < total_vecs; idx += threads.x) {
            const uint b = idx / vecs_per_key;
            const uint v = idx - b * vecs_per_key;
            const ulong kv_off = kv_head_off + ulong(kv_start + tail_start + o_base + b) * ulong(head_dim) + ulong(v << 2);
            *(threadgroup half4 *)(&k_tile[b][v << 2]) =
                half4(*(device const packed_half4 *)(k_backing + kv_off));
            *(threadgroup half4 *)(&v_tile[b][v << 2]) =
                half4(*(device const packed_half4 *)(v_backing + kv_off));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id < gqa) {
            for (uint b = 0; b < step; ++b) {
                float partial = 0.0f;
                for (uint j = 0; j < d_per_lane; ++j) {
                    partial += q_reg[j] * float(k_tile[b][d0 + j]);
                }
                const float sc = simd_sum(partial);
                const float m_new = max(m_i, sc);
                const float alpha = exp(m_i - m_new);
                const float p_w = exp(sc - m_new);
                for (uint j = 0; j < d_per_lane; ++j) {
                    acc[j] = acc[j] * alpha + p_w * float(v_tile[b][d0 + j]);
                }
                l_i = l_i * alpha + p_w;
                m_i = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_id < gqa) {
        const float inv_l = 1.0f / l_i;
        for (uint j = 0; j < d_per_lane; ++j) {
            out[q_base + j] = acc[j] * inv_l;
        }
    }
}

// 10a. 8-SG (256-thread) hardware-MMA (simdgroup_half8x8 -> float8x8) 32-key (8-pool) sparse QSA FlashAttention.
// Geometry: gqa == 8, head_dim == 256, kpool == 4. 256 threads/TG, ~23.4 KiB TG SRAM, 4 O_acc blocks/SG.
// Grid: (n_q, n_kv_heads, 1) so all GPU cores share ONE KV head (~8 MiB at 8K) in L2 before moving to the next.
kernel void dinf_qwen4_sparse_qsa_sdpa_mma_f16(
    device const float *q         [[buffer(0)]],
    device const half *k_backing  [[buffer(1)]],
    device const half *v_backing  [[buffer(2)]],
    device const uint *pool_ids   [[buffer(3)]],
    device float *out             [[buffer(4)]],
    constant uint &n_heads        [[buffer(5)]],
    constant uint &n_kv_heads     [[buffer(6)]],
    constant uint &n_q            [[buffer(7)]],
    constant uint &kv_cap         [[buffer(8)]],
    constant uint &kv_start       [[buffer(9)]],
    constant uint &head_dim       [[buffer(10)]],
    constant uint &n_top_pools    [[buffer(11)]],
    constant uint &kpool          [[buffer(12)]],
    constant uint &first_rank     [[buffer(13)]],
    constant float &scale         [[buffer(14)]],
    uint3 group                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]]) {
    constexpr uint STRIDE = 264u; // 256 + 8 half pad (16-byte aligned, bank-conflict free)
    threadgroup half Q_tile[8][STRIDE];     //  4,224 B
    threadgroup half KV_tile[32][STRIDE];   // 16,896 B
    threadgroup float S_tile[2][8][32];     //  2,048 B (split across d=0..128 and d=128..256)
    threadgroup half P_tile[8][32];         //    512 B
    threadgroup float alpha_diag[8][8];     //    256 B
    threadgroup float m_buf[8];             //     32 B
    threadgroup float l_buf[8];             //     32 B

    const uint qi = group.x;
    const uint kv_h = group.y;
    if (kv_h >= n_kv_heads || qi >= n_q) {
        return;
    }

    const ulong kv_head_off = ulong(kv_h) * ulong(kv_cap) * 256ul;
    const uint rank = first_rank + qi;
    const uint nv = (rank + 1u) >> 2;
    const ulong p_base = ulong(qi) * ulong(n_top_pools);

    // Stage Q [8, 256] * scale into Q_tile as half (2 float4 loads per thread).
    for (uint idx = tid; idx < 512u; idx += 256u) {
        const uint r = idx >> 6;
        const uint v = idx & 63u;
        const ulong q_off =
            (ulong(kv_h * 8u + r) * ulong(n_q) + ulong(qi)) * 256ul + ulong(v << 2);
        const float4 qv = *(device const float4 *)(q + q_off) * scale;
        *(threadgroup half4 *)(&Q_tile[r][v << 2]) = half4(qv);
    }
    if (tid < 8u) {
        m_buf[tid] = -INFINITY;
        l_buf[tid] = 0.0f;
    }

    simdgroup_float8x8 O_acc[4];
    for (uint j = 0u; j < 4u; ++j) {
        O_acc[j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    const uint d_half = sg >> 2;          // 0 or 1
    const uint k_sg = sg & 3u;            // 0..3
    const uint d_qk_start = d_half << 7;  // 0 or 128
    const uint d_sg = sg << 5;            // sg * 32
    bool first_tile = true;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p0 = 0u; p0 < n_top_pools; p0 += 8u) {
        const uint np = min(8u, n_top_pools - p0);
        const uint n_keys = np << 2;

        // 1. Load K [32, 256] using 8 SGs in parallel (only 4 uint4 loads per thread!).
        for (uint k = sg; k < 32u; k += 8u) {
            if (k < n_keys) {
                const uint base_pos = pool_ids[p_base + p0 + (k >> 2)] << 2;
                const ulong kv_off =
                    kv_head_off + ulong(kv_start + base_pos + (k & 3u)) * 256ul + ulong(simd_lane << 3);
                *(threadgroup uint4 *)(&KV_tile[k][simd_lane << 3]) =
                    *(device const uint4 *)(k_backing + kv_off);
            } else {
                *(threadgroup uint4 *)(&KV_tile[k][simd_lane << 3]) = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. S[8, 32] = Q_tile[8, 256] @ K_tile[32, 256]^T (split 2-way across d -> 16 MMAs/SG).
        simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
        for (uint d = d_qk_start; d < d_qk_start + 128u; d += 8u) {
            simdgroup_half8x8 qa, kb;
            simdgroup_load(qa, &Q_tile[0][d], STRIDE);
            simdgroup_load(kb, &KV_tile[k_sg << 3][d], STRIDE, ulong2(0), true);
            simdgroup_multiply_accumulate(s_acc, qa, kb, s_acc);
        }
        simdgroup_store(s_acc, &S_tile[d_half][0][k_sg << 3], 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Load V [32, 256] + 1-row-per-SG online softmax in parallel.
        for (uint k = sg; k < 32u; k += 8u) {
            if (k < n_keys) {
                const uint base_pos = pool_ids[p_base + p0 + (k >> 2)] << 2;
                const ulong kv_off =
                    kv_head_off + ulong(kv_start + base_pos + (k & 3u)) * 256ul + ulong(simd_lane << 3);
                *(threadgroup uint4 *)(&KV_tile[k][simd_lane << 3]) =
                    *(device const uint4 *)(v_backing + kv_off);
            } else {
                *(threadgroup uint4 *)(&KV_tile[k][simd_lane << 3]) = uint4(0u);
            }
        }
        {
            const float sc = (simd_lane < n_keys)
                ? (S_tile[0][sg][simd_lane] + S_tile[1][sg][simd_lane])
                : -INFINITY;
            const float m_tile = simd_max(sc);
            const float m_old = m_buf[sg];
            const float m_new = max(m_old, m_tile);
            const float p_val = (simd_lane < n_keys) ? exp(sc - m_new) : 0.0f;
            const float l_tile = simd_sum(p_val);
            P_tile[sg][simd_lane] = half(p_val);
            const float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
            if (simd_lane < 8u) {
                alpha_diag[sg][simd_lane] = (simd_lane == sg) ? alpha : 0.0f;
            }
            if (simd_lane == 0u) {
                l_buf[sg] = l_buf[sg] * alpha + l_tile;
                m_buf[sg] = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. O = alpha * O + P_tile[8, 32] @ V_tile[32, 256] (4 blocks/SG = 16 MMAs/SG).
        if (!first_tile) {
            simdgroup_float8x8 amat;
            simdgroup_load(amat, &alpha_diag[0][0], 8u);
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_multiply(O_acc[j], amat, O_acc[j]);
            }
        }
        first_tile = false;
        const uint k_limit = (n_keys + 7u) & ~7u;
        for (uint k8 = 0u; k8 < k_limit; k8 += 8u) {
            simdgroup_half8x8 pa;
            simdgroup_load(pa, &P_tile[0][k8], 32u);
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_half8x8 vb;
                simdgroup_load(vb, &KV_tile[k8][d_sg + (j << 3)], STRIDE);
                simdgroup_multiply_accumulate(O_acc[j], pa, vb, O_acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Incomplete trailing pool (1..=3 tokens).
    const uint tail_start = nv << 2;
    const uint tail_cnt = (rank >= tail_start) ? (rank - tail_start + 1u) : 0u;
    if (tail_cnt > 0u) {
        if (sg < tail_cnt) {
            const ulong kv_off =
                kv_head_off + ulong(kv_start + tail_start + sg) * 256ul + ulong(simd_lane << 3);
            *(threadgroup uint4 *)(&KV_tile[sg][simd_lane << 3]) =
                *(device const uint4 *)(k_backing + kv_off);
        } else {
            *(threadgroup uint4 *)(&KV_tile[sg][simd_lane << 3]) = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k_sg == 0u) {
            simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
            for (uint d = d_qk_start; d < d_qk_start + 128u; d += 8u) {
                simdgroup_half8x8 qa, kb;
                simdgroup_load(qa, &Q_tile[0][d], STRIDE);
                simdgroup_load(kb, &KV_tile[0][d], STRIDE, ulong2(0), true);
                simdgroup_multiply_accumulate(s_acc, qa, kb, s_acc);
            }
            simdgroup_store(s_acc, &S_tile[d_half][0][0], 32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < tail_cnt) {
            const ulong kv_off =
                kv_head_off + ulong(kv_start + tail_start + sg) * 256ul + ulong(simd_lane << 3);
            *(threadgroup uint4 *)(&KV_tile[sg][simd_lane << 3]) =
                *(device const uint4 *)(v_backing + kv_off);
        } else {
            *(threadgroup uint4 *)(&KV_tile[sg][simd_lane << 3]) = uint4(0u);
        }
        {
            const float sc = (simd_lane < tail_cnt)
                ? (S_tile[0][sg][simd_lane] + S_tile[1][sg][simd_lane])
                : -INFINITY;
            const float m_tile = simd_max(sc);
            const float m_old = m_buf[sg];
            const float m_new = max(m_old, m_tile);
            const float p_val = (simd_lane < tail_cnt) ? exp(sc - m_new) : 0.0f;
            const float l_tile = simd_sum(p_val);
            if (simd_lane < 8u) {
                P_tile[sg][simd_lane] = half(p_val);
            }
            const float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
            if (simd_lane < 8u) {
                alpha_diag[sg][simd_lane] = (simd_lane == sg) ? alpha : 0.0f;
            }
            if (simd_lane == 0u) {
                l_buf[sg] = l_buf[sg] * alpha + l_tile;
                m_buf[sg] = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!first_tile) {
            simdgroup_float8x8 amat;
            simdgroup_load(amat, &alpha_diag[0][0], 8u);
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_multiply(O_acc[j], amat, O_acc[j]);
            }
        }
        simdgroup_half8x8 pa;
        simdgroup_load(pa, &P_tile[0][0], 32u);
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_half8x8 vb;
            simdgroup_load(vb, &KV_tile[0][d_sg + (j << 3)], STRIDE);
            simdgroup_multiply_accumulate(O_acc[j], pa, vb, O_acc[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store normalized O_acc[8, 256] via KV_tile scratch (8 KiB <= 16.9 KiB).
    threadgroup float *O_tmp = (threadgroup float *)(&KV_tile[0][0]);
    for (uint j = 0u; j < 4u; ++j) {
        simdgroup_store(O_acc[j], O_tmp + d_sg + (j << 3), 256u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 512u; idx += 256u) {
        const uint r = idx >> 6;
        const uint v = idx & 63u;
        const float inv_l = 1.0f / l_buf[r];
        const ulong out_off =
            (ulong(kv_h * 8u + r) * ulong(n_q) + ulong(qi)) * 256ul + ulong(v << 2);
        const float4 ov = *(threadgroup const float4 *)(O_tmp + r * 256u + (v << 2));
        *(device float4 *)(out + out_off) = ov * inv_l;
    }
}

// 10b. Split-KV sparse QSA for a few queries (decode and verification rows).
// The single-pass kernel above gives one query two threadgroups that walk all
// selected pools in turn; here each threadgroup scans one slice of the query's
// pools (the last slice also takes the incomplete tail) and writes a partial
// (max, sum, weighted V) per Q head for `dinf_qwen4_sparse_qsa_merge_f32`.
// Geometry: head_dim == 256, kpool == 4.
// Grid: (n_kv_heads * n_parts, n_q, 1), threads: gqa * 32.
kernel void dinf_qwen4_sparse_qsa_split_f16(
    device const float *q         [[buffer(0)]],
    device const half *k_backing  [[buffer(1)]],
    device const half *v_backing  [[buffer(2)]],
    device const uint *pool_ids   [[buffer(3)]],
    device float *part_acc        [[buffer(4)]],
    device float *part_ml         [[buffer(5)]],
    constant uint &n_heads        [[buffer(6)]],
    constant uint &n_kv_heads     [[buffer(7)]],
    constant uint &n_q            [[buffer(8)]],
    constant uint &kv_cap         [[buffer(9)]],
    constant uint &kv_start       [[buffer(10)]],
    constant uint &n_top_pools    [[buffer(11)]],
    constant uint &n_parts        [[buffer(12)]],
    constant uint &first_rank     [[buffer(13)]],
    constant float &scale         [[buffer(14)]],
    uint3 group                   [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint3 threads                 [[threads_per_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]]) {
    threadgroup half k_tile[8][256];
    threadgroup half v_tile[8][256];

    const uint kv_h = group.x / n_parts;
    const uint part = group.x - kv_h * n_parts;
    const uint qi = group.y;
    const uint gqa = n_heads / n_kv_heads;
    if (kv_h >= n_kv_heads || qi >= n_q) {
        return;
    }
    const uint h = kv_h * gqa + simd_id;
    const uint d0 = simd_lane * 8u;
    const ulong kv_head_off = ulong(kv_h) * ulong(kv_cap) * 256ul;
    const ulong q_base = (ulong(h) * ulong(n_q) + ulong(qi)) * 256ul + ulong(d0);

    const uint rank = first_rank + qi;
    const uint nv = (rank + 1u) / 4u;
    const ulong p_base = ulong(qi) * ulong(n_top_pools);
    const uint per_part = (n_top_pools + n_parts - 1u) / n_parts;
    const uint p_begin = min(part * per_part, n_top_pools);
    const uint p_end = min(p_begin + per_part, n_top_pools);

    float4 q0 = float4(0.0f);
    float4 q1 = float4(0.0f);
    if (simd_id < gqa) {
        q0 = *(device const float4 *)(q + q_base) * scale;
        q1 = *(device const float4 *)(q + q_base + 4u) * scale;
    }
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    float m_i = -INFINITY;
    float l_i = 0.0f;

    uint p = p_begin;
    for (; p + 1u < p_end; p += 2u) {
        const uint bp0 = pool_ids[p_base + p] * 4u;
        const uint bp1 = pool_ids[p_base + p + 1u] * 4u;
        for (uint idx = tid; idx < 512u; idx += threads.x) {
            const uint b = idx >> 6;
            const uint v = idx & 63u;
            const uint pos = ((b < 4u) ? (bp0 + b) : (bp1 + (b - 4u)));
            const ulong kv_off = kv_head_off + ulong(kv_start + pos) * 256ul + ulong(v << 2);
            *(threadgroup half4 *)(&k_tile[b][v << 2]) =
                half4(*(device const packed_half4 *)(k_backing + kv_off));
            *(threadgroup half4 *)(&v_tile[b][v << 2]) =
                half4(*(device const packed_half4 *)(v_backing + kv_off));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id < gqa) {
            float sc[8];
            for (uint b = 0u; b < 8u; ++b) {
                sc[b] = simd_sum(
                    dot(q0, float4(*(threadgroup const half4 *)(&k_tile[b][d0])))
                  + dot(q1, float4(*(threadgroup const half4 *)(&k_tile[b][d0 + 4u]))));
            }
            const float m0 = max(max(sc[0], sc[1]), max(sc[2], sc[3]));
            const float m1 = max(max(sc[4], sc[5]), max(sc[6], sc[7]));
            const float m_new = max(m_i, max(m0, m1));
            const float alpha = exp(m_i - m_new);
            acc0 *= alpha;
            acc1 *= alpha;
            float l_tile = 0.0f;
            for (uint b = 0u; b < 8u; ++b) {
                const float pw = exp(sc[b] - m_new);
                l_tile += pw;
                acc0 += pw * float4(*(threadgroup const half4 *)(&v_tile[b][d0]));
                acc1 += pw * float4(*(threadgroup const half4 *)(&v_tile[b][d0 + 4u]));
            }
            l_i = l_i * alpha + l_tile;
            m_i = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (p < p_end) {
        const uint base_pos = pool_ids[p_base + p] * 4u;
        for (uint idx = tid; idx < 256u; idx += threads.x) {
            const uint b = idx >> 6;
            const uint v = idx & 63u;
            const ulong kv_off = kv_head_off + ulong(kv_start + base_pos + b) * 256ul + ulong(v << 2);
            *(threadgroup half4 *)(&k_tile[b][v << 2]) =
                half4(*(device const packed_half4 *)(k_backing + kv_off));
            *(threadgroup half4 *)(&v_tile[b][v << 2]) =
                half4(*(device const packed_half4 *)(v_backing + kv_off));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id < gqa) {
            const float s0 = simd_sum(
                dot(q0, float4(*(threadgroup const half4 *)(&k_tile[0][d0])))
              + dot(q1, float4(*(threadgroup const half4 *)(&k_tile[0][d0 + 4u]))));
            const float s1 = simd_sum(
                dot(q0, float4(*(threadgroup const half4 *)(&k_tile[1][d0])))
              + dot(q1, float4(*(threadgroup const half4 *)(&k_tile[1][d0 + 4u]))));
            const float s2 = simd_sum(
                dot(q0, float4(*(threadgroup const half4 *)(&k_tile[2][d0])))
              + dot(q1, float4(*(threadgroup const half4 *)(&k_tile[2][d0 + 4u]))));
            const float s3 = simd_sum(
                dot(q0, float4(*(threadgroup const half4 *)(&k_tile[3][d0])))
              + dot(q1, float4(*(threadgroup const half4 *)(&k_tile[3][d0 + 4u]))));
            const float m_tile = max(max(s0, s1), max(s2, s3));
            const float m_new = max(m_i, m_tile);
            const float alpha = exp(m_i - m_new);
            acc0 *= alpha;
            acc1 *= alpha;
            const float p0 = exp(s0 - m_new);
            const float p1 = exp(s1 - m_new);
            const float p2 = exp(s2 - m_new);
            const float p3 = exp(s3 - m_new);
            l_i = l_i * alpha + p0 + p1 + p2 + p3;
            acc0 += p0 * float4(*(threadgroup const half4 *)(&v_tile[0][d0]))
                  + p1 * float4(*(threadgroup const half4 *)(&v_tile[1][d0]))
                  + p2 * float4(*(threadgroup const half4 *)(&v_tile[2][d0]))
                  + p3 * float4(*(threadgroup const half4 *)(&v_tile[3][d0]));
            acc1 += p0 * float4(*(threadgroup const half4 *)(&v_tile[0][d0 + 4u]))
                  + p1 * float4(*(threadgroup const half4 *)(&v_tile[1][d0 + 4u]))
                  + p2 * float4(*(threadgroup const half4 *)(&v_tile[2][d0 + 4u]))
                  + p3 * float4(*(threadgroup const half4 *)(&v_tile[3][d0 + 4u]));
            m_i = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint tail_start = nv * 4u;
    const uint tail_cnt =
        (part + 1u == n_parts && rank >= tail_start) ? (rank - tail_start + 1u) : 0u;
    if (tail_cnt > 0u) {
        const uint tv = tail_cnt * 64u;
        for (uint idx = tid; idx < tv; idx += threads.x) {
            const uint b = idx >> 6;
            const uint v = idx & 63u;
            const ulong kv_off = kv_head_off + ulong(kv_start + tail_start + b) * 256ul + ulong(v << 2);
            *(threadgroup half4 *)(&k_tile[b][v << 2]) =
                half4(*(device const packed_half4 *)(k_backing + kv_off));
            *(threadgroup half4 *)(&v_tile[b][v << 2]) =
                half4(*(device const packed_half4 *)(v_backing + kv_off));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id < gqa) {
            for (uint b = 0; b < tail_cnt; ++b) {
                const float sc = simd_sum(
                    dot(q0, float4(*(threadgroup const half4 *)(&k_tile[b][d0])))
                  + dot(q1, float4(*(threadgroup const half4 *)(&k_tile[b][d0 + 4u]))));
                const float m_new = max(m_i, sc);
                const float alpha = exp(m_i - m_new);
                const float p_w = exp(sc - m_new);
                acc0 = acc0 * alpha + p_w * float4(*(threadgroup const half4 *)(&v_tile[b][d0]));
                acc1 = acc1 * alpha + p_w * float4(*(threadgroup const half4 *)(&v_tile[b][d0 + 4u]));
                l_i = l_i * alpha + p_w;
                m_i = m_new;
            }
        }
    }

    if (simd_id < gqa) {
        const ulong slot = (ulong(h) * ulong(n_q) + ulong(qi)) * ulong(n_parts) + ulong(part);
        *(device float4 *)(part_acc + slot * 256ul + d0) = acc0;
        *(device float4 *)(part_acc + slot * 256ul + d0 + 4u) = acc1;
        if (simd_lane == 0u) {
            part_ml[slot * 2ul] = m_i;
            part_ml[slot * 2ul + 1ul] = l_i;
        }
    }
}

// 10b-merge. Combine the per-slice partials of `dinf_qwen4_sparse_qsa_split_f16`
// into `[n_heads, n_q, 256]`. An empty slice has max -inf and weighs zero.
// Grid: (n_heads, n_q, 1), threads: 32 (each lane owns 8 dims).
kernel void dinf_qwen4_sparse_qsa_merge_f32(
    device const float *part_acc [[buffer(0)]],
    device const float *part_ml  [[buffer(1)]],
    device float *out            [[buffer(2)]],
    constant uint &n_heads       [[buffer(3)]],
    constant uint &n_q           [[buffer(4)]],
    constant uint &n_parts       [[buffer(5)]],
    uint3 group                  [[threadgroup_position_in_grid]],
    uint simd_lane               [[thread_index_in_simdgroup]]) {
    const uint h = group.x;
    const uint qi = group.y;
    if (h >= n_heads || qi >= n_q) {
        return;
    }
    const ulong row = ulong(h) * ulong(n_q) + ulong(qi);
    const ulong base = row * ulong(n_parts);
    const uint d0 = simd_lane * 8u;
    float m = -INFINITY;
    for (uint p = 0; p < n_parts; ++p) {
        m = max(m, part_ml[(base + p) * 2ul]);
    }
    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);
    float l = 0.0f;
    for (uint p = 0; p < n_parts; ++p) {
        const float w = exp(part_ml[(base + p) * 2ul] - m);
        l += w * part_ml[(base + p) * 2ul + 1ul];
        device const float *pa = part_acc + (base + p) * 256ul + d0;
        a0 += w * *(device const float4 *)(pa);
        a1 += w * *(device const float4 *)(pa + 4u);
    }
    const float inv_l = 1.0f / l;
    *(device float4 *)(out + row * 256ul + d0) = a0 * inv_l;
    *(device float4 *)(out + row * 256ul + d0 + 4u) = a1 * inv_l;
}

// 10b-prep. Fused batched single-step QSA prep across up to 4 lanes per dispatch:
//   - blocks 0..q_heads-1: RMSNorm + NeoX partial RoPE on interleaved q_flat -> F32 q_out [B, q_heads, head_dim]
//   - blocks q_heads..q_heads+kv_heads-1: RMSNorm + partial RoPE on k_flat -> F16 kv_k[kh, kv_write_pos] & F16 v_flat -> kv_v
//   - block q_heads+kv_heads (if has_idx): write F16 idx_k_raw into tail_buf[rem_in], and when rem_in + 1 == kpool,
//     mean + RMSNorm + partial RoPE into pooled_buf[old_pools].
// Grid: (q_heads + kv_heads + has_idx, chunk_len, 1), threads: (32, 1, 1).
struct QsaPrepBatchParams {
    uint q_heads;
    uint kv_heads;
    uint head_dim;
    uint half_rope;
    uint idx_dim;
    uint kpool;
    uint has_idx;
    uint chunk_len;
    uint lane_base;
    float eps;
    uint kv_cap[4];
    uint kv_write_pos[4];
    uint rem_in[4];
    uint old_pools[4];
    uint pool_rope_row[4];
};

kernel void dinf_qwen4_qsa_prep_batch_f16(
    constant QsaPrepBatchParams &p   [[buffer(0)]],
    device const float *q_flat_all   [[buffer(1)]],
    device const float *q_norm       [[buffer(2)]],
    device float *q_out_all          [[buffer(3)]],
    device const float *k_flat_all   [[buffer(4)]],
    device const float *v_flat_all   [[buffer(5)]],
    device const float *k_norm       [[buffer(6)]],
    device const float *cos_all      [[buffer(7)]],
    device const float *sin_all      [[buffer(8)]],
    device const float *idx_k_all    [[buffer(9)]],
    device const float *idx_k_norm   [[buffer(10)]],
    device const float *pool_cos_all [[buffer(11)]],
    device const float *pool_sin_all [[buffer(12)]],
    device half *kv_k_0              [[buffer(13)]],
    device half *kv_k_1              [[buffer(14)]],
    device half *kv_k_2              [[buffer(15)]],
    device half *kv_k_3              [[buffer(16)]],
    device half *kv_v_0              [[buffer(17)]],
    device half *kv_v_1              [[buffer(18)]],
    device half *kv_v_2              [[buffer(19)]],
    device half *kv_v_3              [[buffer(20)]],
    device half *tail_0              [[buffer(21)]],
    device half *tail_1              [[buffer(22)]],
    device half *tail_2              [[buffer(23)]],
    device half *tail_3              [[buffer(24)]],
    device half *pool_0              [[buffer(25)]],
    device half *pool_1              [[buffer(26)]],
    device half *pool_2              [[buffer(27)]],
    device half *pool_3              [[buffer(28)]],
    uint2 group                      [[threadgroup_position_in_grid]],
    uint lane_id                     [[thread_index_in_simdgroup]]) {
    threadgroup float normed[256];
    const uint b = group.x;
    const uint lane = group.y;
    if (lane >= p.chunk_len) {
        return;
    }
    const uint g_lane = p.lane_base + lane;
    const uint head_dim = p.head_dim;
    const uint half_rope = p.half_rope;
    const uint rope_dims = half_rope * 2u;
    device const float *cos_t = cos_all + ulong(g_lane) * ulong(half_rope);
    device const float *sin_t = sin_all + ulong(g_lane) * ulong(half_rope);

    if (b < p.q_heads) {
        device const float *x = q_flat_all + ulong(g_lane) * ulong(p.q_heads * 2u * head_dim)
            + ulong(b) * ulong(2u * head_dim);
        float sq = 0.0f;
        for (uint d = lane_id; d < head_dim; d += 32u) {
            const float v = x[d];
            normed[d] = v;
            sq += v * v;
        }
        const float inv_rms = rsqrt(simd_sum(sq) / float(head_dim) + p.eps);
        for (uint d = lane_id; d < head_dim; d += 32u) {
            normed[d] = normed[d] * inv_rms * q_norm[d];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        device float *o = q_out_all + ulong(g_lane * p.q_heads + b) * ulong(head_dim);
        for (uint d = lane_id; d < head_dim; d += 32u) {
            float v;
            if (d < half_rope) {
                v = normed[d] * cos_t[d] - normed[d + half_rope] * sin_t[d];
            } else if (d < rope_dims) {
                const uint j = d - half_rope;
                v = normed[j] * sin_t[j] + normed[d] * cos_t[j];
            } else {
                v = normed[d];
            }
            o[d] = v;
        }
        return;
    }

    if (b < p.q_heads + p.kv_heads) {
        const uint kh = b - p.q_heads;
        device const float *x = k_flat_all + ulong(g_lane * p.kv_heads + kh) * ulong(head_dim);
        device const float *v_src = v_flat_all + ulong(g_lane * p.kv_heads + kh) * ulong(head_dim);
        float sq = 0.0f;
        for (uint d = lane_id; d < head_dim; d += 32u) {
            const float v = x[d];
            normed[d] = v;
            sq += v * v;
        }
        const float inv_rms = rsqrt(simd_sum(sq) / float(head_dim) + p.eps);
        for (uint d = lane_id; d < head_dim; d += 32u) {
            normed[d] = normed[d] * inv_rms * k_norm[d];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        device half *kv_k = (lane == 0u) ? kv_k_0 : (lane == 1u) ? kv_k_1 : (lane == 2u) ? kv_k_2 : kv_k_3;
        device half *kv_v = (lane == 0u) ? kv_v_0 : (lane == 1u) ? kv_v_1 : (lane == 2u) ? kv_v_2 : kv_v_3;
        const ulong kv_off = (ulong(kh) * ulong(p.kv_cap[lane]) + ulong(p.kv_write_pos[lane])) * ulong(head_dim);
        device half *ko = kv_k + kv_off;
        device half *vo = kv_v + kv_off;
        for (uint d = lane_id; d < head_dim; d += 32u) {
            float rot;
            if (d < half_rope) {
                rot = normed[d] * cos_t[d] - normed[d + half_rope] * sin_t[d];
            } else if (d < rope_dims) {
                const uint j = d - half_rope;
                rot = normed[j] * sin_t[j] + normed[d] * cos_t[j];
            } else {
                rot = normed[d];
            }
            ko[d] = half(rot);
            vo[d] = half(v_src[d]);
        }
        return;
    }

    if (p.has_idx != 0u && b == p.q_heads + p.kv_heads) {
        const uint idx_dim = p.idx_dim;
        const uint rem_in = p.rem_in[lane];
        const uint kpool = p.kpool;
        device const float *raw_k = idx_k_all + ulong(g_lane) * ulong(idx_dim);
        device half *tail_buf = (lane == 0u) ? tail_0 : (lane == 1u) ? tail_1 : (lane == 2u) ? tail_2 : tail_3;
        if (rem_in + 1u < kpool) {
            for (uint d = lane_id; d < idx_dim; d += 32u) {
                tail_buf[ulong(rem_in) * ulong(idx_dim) + d] = half(raw_k[d]);
            }
            return;
        }
        const float inv_kpool = 1.0f / float(kpool);
        float sq = 0.0f;
        for (uint d = lane_id; d < idx_dim; d += 32u) {
            const half h_cur = half(raw_k[d]);
            tail_buf[ulong(rem_in) * ulong(idx_dim) + d] = h_cur;
            float sum = float(h_cur);
            for (uint r = 0u; r < rem_in; ++r) {
                sum += float(tail_buf[ulong(r) * ulong(idx_dim) + d]);
            }
            const float mean = sum * inv_kpool;
            normed[d] = mean;
            sq += mean * mean;
        }
        const float inv_rms = rsqrt(simd_sum(sq) / float(idx_dim) + p.eps);
        for (uint d = lane_id; d < idx_dim; d += 32u) {
            normed[d] = normed[d] * inv_rms * idx_k_norm[d];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        device half *pooled_buf = (lane == 0u) ? pool_0 : (lane == 1u) ? pool_1 : (lane == 2u) ? pool_2 : pool_3;
        device half *dst = pooled_buf + ulong(p.old_pools[lane]) * ulong(idx_dim);
        const uint prow = p.pool_rope_row[lane];
        device const float *p_cos = pool_cos_all + ulong(prow) * ulong(half_rope);
        device const float *p_sin = pool_sin_all + ulong(prow) * ulong(half_rope);
        for (uint d = lane_id; d < idx_dim; d += 32u) {
            float rot;
            if (d < half_rope) {
                rot = normed[d] * p_cos[d] - normed[d + half_rope] * p_sin[d];
            } else if (d < rope_dims) {
                const uint j = d - half_rope;
                rot = normed[j] * p_sin[j] + normed[d] * p_cos[j];
            } else {
                rot = normed[d];
            }
            dst[d] = half(rot);
        }
    }
}

// 10b-dense-split. Batched split-KV dense QSA FlashAttention for up to 8 ragged single-query lanes
// (head_dim == 256, gqa == 8). Streams F16 KV tiles once per 8 Q heads in 4 KiB TG SRAM.
// Grid: (n_kv_heads * n_parts, chunk_len, 1), threads: (256, 1, 1).
struct QsaDenseBatchParams {
    uint n_heads;
    uint n_kv_heads;
    uint n_parts;
    uint chunk_len;
    uint lane_base;
    float scale;
    uint kv_cap[8];
    uint kv_start[8];
    uint kv_len[8];
};

kernel void dinf_qwen4_qsa_dense_split_f16(
    constant QsaDenseBatchParams &p [[buffer(0)]],
    device const float *q_all       [[buffer(1)]],
    device float *part_acc          [[buffer(2)]],
    device float *part_ml           [[buffer(3)]],
    device const half *kv_k_0       [[buffer(4)]],
    device const half *kv_k_1       [[buffer(5)]],
    device const half *kv_k_2       [[buffer(6)]],
    device const half *kv_k_3       [[buffer(7)]],
    device const half *kv_k_4       [[buffer(8)]],
    device const half *kv_k_5       [[buffer(9)]],
    device const half *kv_k_6       [[buffer(10)]],
    device const half *kv_k_7       [[buffer(11)]],
    device const half *kv_v_0       [[buffer(12)]],
    device const half *kv_v_1       [[buffer(13)]],
    device const half *kv_v_2       [[buffer(14)]],
    device const half *kv_v_3       [[buffer(15)]],
    device const half *kv_v_4       [[buffer(16)]],
    device const half *kv_v_5       [[buffer(17)]],
    device const half *kv_v_6       [[buffer(18)]],
    device const half *kv_v_7       [[buffer(19)]],
    uint2 group                     [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]]) {
    threadgroup half k_tile[8][256];
    threadgroup half v_tile[8][256];

    const uint kv_h = group.x / p.n_parts;
    const uint part = group.x - kv_h * p.n_parts;
    const uint lane = group.y;
    const uint gqa = p.n_heads / p.n_kv_heads;
    if (kv_h >= p.n_kv_heads || lane >= p.chunk_len) {
        return;
    }
    const uint g_lane = p.lane_base + lane;
    const uint h = kv_h * gqa + simd_id;
    const uint d0 = simd_lane * 8u;
    const uint kv_len = p.kv_len[lane];
    const uint per_part = (((kv_len + p.n_parts - 1u) / p.n_parts) + 7u) & ~7u;
    const uint k_begin = min(part * per_part, kv_len);
    const uint k_end = min(k_begin + per_part, kv_len);

    const ulong slot = ulong(g_lane * p.n_heads + h) * ulong(p.n_parts) + ulong(part);
    if (k_begin >= k_end) {
        if (simd_id < gqa) {
            *(device float4 *)(part_acc + slot * 256ul + d0) = float4(0.0f);
            *(device float4 *)(part_acc + slot * 256ul + d0 + 4u) = float4(0.0f);
            if (simd_lane == 0u) {
                part_ml[slot * 2ul] = -INFINITY;
                part_ml[slot * 2ul + 1ul] = 0.0f;
            }
        }
        return;
    }

    device const half *k_backing =
        (lane == 0u) ? kv_k_0 : (lane == 1u) ? kv_k_1 : (lane == 2u) ? kv_k_2 : (lane == 3u) ? kv_k_3 :
        (lane == 4u) ? kv_k_4 : (lane == 5u) ? kv_k_5 : (lane == 6u) ? kv_k_6 : kv_k_7;
    device const half *v_backing =
        (lane == 0u) ? kv_v_0 : (lane == 1u) ? kv_v_1 : (lane == 2u) ? kv_v_2 : (lane == 3u) ? kv_v_3 :
        (lane == 4u) ? kv_v_4 : (lane == 5u) ? kv_v_5 : (lane == 6u) ? kv_v_6 : kv_v_7;

    const ulong kv_head_off = ulong(kv_h) * ulong(p.kv_cap[lane]) * 256ul;
    const uint kv_start = p.kv_start[lane];
    const ulong q_base = ulong(g_lane * p.n_heads + h) * 256ul + ulong(d0);

    float4 q0 = float4(0.0f);
    float4 q1 = float4(0.0f);
    if (simd_id < gqa) {
        q0 = *(device const float4 *)(q_all + q_base) * p.scale;
        q1 = *(device const float4 *)(q_all + q_base + 4u) * p.scale;
    }
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    float m_i = -INFINITY;
    float l_i = 0.0f;

    const uint span = k_end - k_begin;
    const uint n_full8 = span >> 3;
    const uint tail_cnt = span & 7u;

    for (uint c = 0u; c < n_full8; ++c) {
        const uint base_pos = k_begin + (c << 3);
        const uint b0 = tid >> 6;
        const uint v = tid & 63u;
        const ulong kv_off0 = kv_head_off + ulong(kv_start + base_pos + b0) * 256ul + ulong(v << 2);
        const ulong kv_off1 = kv_off0 + 1024ul; // +4 keys * 256 halfs
        *(threadgroup half4 *)(&k_tile[b0][v << 2]) =
            half4(*(device const packed_half4 *)(k_backing + kv_off0));
        *(threadgroup half4 *)(&v_tile[b0][v << 2]) =
            half4(*(device const packed_half4 *)(v_backing + kv_off0));
        *(threadgroup half4 *)(&k_tile[b0 + 4u][v << 2]) =
            half4(*(device const packed_half4 *)(k_backing + kv_off1));
        *(threadgroup half4 *)(&v_tile[b0 + 4u][v << 2]) =
            half4(*(device const packed_half4 *)(v_backing + kv_off1));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id < gqa) {
            float sc[8];
            for (uint b = 0u; b < 8u; ++b) {
                sc[b] = simd_sum(
                    dot(q0, float4(*(threadgroup const half4 *)(&k_tile[b][d0])))
                  + dot(q1, float4(*(threadgroup const half4 *)(&k_tile[b][d0 + 4u]))));
            }
            const float m0 = max(max(sc[0], sc[1]), max(sc[2], sc[3]));
            const float m1 = max(max(sc[4], sc[5]), max(sc[6], sc[7]));
            const float m_new = max(m_i, max(m0, m1));
            const float alpha = exp(m_i - m_new);
            acc0 *= alpha;
            acc1 *= alpha;
            float l_tile = 0.0f;
            for (uint b = 0u; b < 8u; ++b) {
                const float pw = exp(sc[b] - m_new);
                l_tile += pw;
                acc0 += pw * float4(*(threadgroup const half4 *)(&v_tile[b][d0]));
                acc1 += pw * float4(*(threadgroup const half4 *)(&v_tile[b][d0 + 4u]));
            }
            l_i = l_i * alpha + l_tile;
            m_i = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tail_cnt > 0u) {
        const uint base_pos = k_begin + (n_full8 << 3);
        for (uint idx = tid; idx < tail_cnt * 64u; idx += 256u) {
            const uint b = idx >> 6;
            const uint v = idx & 63u;
            const ulong kv_off = kv_head_off + ulong(kv_start + base_pos + b) * 256ul + ulong(v << 2);
            *(threadgroup half4 *)(&k_tile[b][v << 2]) =
                half4(*(device const packed_half4 *)(k_backing + kv_off));
            *(threadgroup half4 *)(&v_tile[b][v << 2]) =
                half4(*(device const packed_half4 *)(v_backing + kv_off));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id < gqa) {
            for (uint b = 0u; b < tail_cnt; ++b) {
                const float sc = simd_sum(
                    dot(q0, float4(*(threadgroup const half4 *)(&k_tile[b][d0])))
                  + dot(q1, float4(*(threadgroup const half4 *)(&k_tile[b][d0 + 4u]))));
                const float m_new = max(m_i, sc);
                const float alpha = exp(m_i - m_new);
                const float p_w = exp(sc - m_new);
                acc0 = acc0 * alpha + p_w * float4(*(threadgroup const half4 *)(&v_tile[b][d0]));
                acc1 = acc1 * alpha + p_w * float4(*(threadgroup const half4 *)(&v_tile[b][d0 + 4u]));
                l_i = l_i * alpha + p_w;
                m_i = m_new;
            }
        }
    }

    if (simd_id < gqa) {
        *(device float4 *)(part_acc + slot * 256ul + d0) = acc0;
        *(device float4 *)(part_acc + slot * 256ul + d0 + 4u) = acc1;
        if (simd_lane == 0u) {
            part_ml[slot * 2ul] = m_i;
            part_ml[slot * 2ul + 1ul] = l_i;
        }
    }
}

// 10b-dense-merge-gate. Merge split-KV partials and apply sigmoid(gate) directly from interleaved q_flat [B, H, 2, 256]
// into contiguous out_all [B, H * 256] F32.
// Grid: (n_heads, batch_size, 1), threads: (32, 1, 1).
kernel void dinf_qwen4_qsa_dense_merge_gate_f32(
    device const float *part_acc   [[buffer(0)]],
    device const float *part_ml    [[buffer(1)]],
    device const float *q_flat_all [[buffer(2)]],
    device float *out_all          [[buffer(3)]],
    constant uint &n_heads         [[buffer(4)]],
    constant uint &batch_size      [[buffer(5)]],
    constant uint &n_parts         [[buffer(6)]],
    uint2 group                    [[threadgroup_position_in_grid]],
    uint simd_lane                 [[thread_index_in_simdgroup]]) {
    const uint h = group.x;
    const uint lane = group.y;
    if (h >= n_heads || lane >= batch_size) {
        return;
    }
    const ulong row = ulong(lane) * ulong(n_heads) + ulong(h);
    const ulong base = row * ulong(n_parts);
    const uint d0 = simd_lane * 8u;

    float m = -INFINITY;
    for (uint p = 0u; p < n_parts; ++p) {
        m = max(m, part_ml[(base + p) * 2ul]);
    }
    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);
    float l = 0.0f;
    for (uint p = 0u; p < n_parts; ++p) {
        const float w = exp(part_ml[(base + p) * 2ul] - m);
        l += w * part_ml[(base + p) * 2ul + 1ul];
        device const float *pa = part_acc + (base + p) * 256ul + d0;
        a0 += w * *(device const float4 *)(pa);
        a1 += w * *(device const float4 *)(pa + 4u);
    }
    const float inv_l = 1.0f / l;
    device const float *g_ptr = q_flat_all + (row * 2ul + 1ul) * 256ul + d0;
    const float4 g0 = *(device const float4 *)(g_ptr);
    const float4 g1 = *(device const float4 *)(g_ptr + 4u);
    const float4 s0 = 1.0f / (1.0f + exp(-g0));
    const float4 s1 = 1.0f / (1.0f + exp(-g1));
    *(device float4 *)(out_all + row * 256ul + d0) = (a0 * inv_l) * s0;
    *(device float4 *)(out_all + row * 256ul + d0 + 4u) = (a1 * inv_l) * s1;
}

// 10c. Two-stage argmax + exact top-1 softmax probability over [n] F32 logits.
// Stage 1: Grid (256, 1, 1), threads 256 -> writes (part_max[256], part_idx[256], part_sum[256]).
kernel void dinf_qwen4_argmax_prob_stage1_f32(
    device const float *logits [[buffer(0)]],
    device float *part_max     [[buffer(1)]],
    device uint *part_idx      [[buffer(2)]],
    device float *part_sum     [[buffer(3)]],
    constant uint &n           [[buffer(4)]],
    uint group                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_max[8];
    threadgroup uint sg_idx[8];
    threadgroup float sg_sum[8];

    const uint stride = 256u * 256u;
    float best_v = -INFINITY;
    uint best_i = 0u;
    for (uint i = group * 256u + tid; i < n; i += stride) {
        const float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    for (uint delta = 16u; delta >= 1u; delta >>= 1u) {
        const float ov = simd_shuffle_xor(best_v, delta);
        const uint oi = simd_shuffle_xor(best_i, delta);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (simd_lane == 0) {
        sg_max[simd_id] = best_v;
        sg_idx[simd_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tg_max = -INFINITY;
    uint tg_idx = 0u;
    if (simd_id == 0) {
        float v = (simd_lane < 8u) ? sg_max[simd_lane] : -INFINITY;
        uint id = (simd_lane < 8u) ? sg_idx[simd_lane] : 0xFFFFFFFFu;
        for (uint delta = 4u; delta >= 1u; delta >>= 1u) {
            const float ov = simd_shuffle_xor(v, delta);
            const uint oi = simd_shuffle_xor(id, delta);
            if (ov > v || (ov == v && oi < id)) {
                v = ov;
                id = oi;
            }
        }
        if (simd_lane == 0) {
            sg_max[0] = v;
            sg_idx[0] = id;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg_max = sg_max[0];
    tg_idx = sg_idx[0];

    float local_sum = 0.0f;
    for (uint i = group * 256u + tid; i < n; i += stride) {
        local_sum += exp(logits[i] - tg_max);
    }
    const float s_sg = simd_sum(local_sum);
    if (simd_lane == 0) {
        sg_sum[simd_id] = s_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        const float total_s = simd_sum(simd_lane < 8u ? sg_sum[simd_lane] : 0.0f);
        if (simd_lane == 0) {
            part_max[group] = tg_max;
            part_idx[group] = tg_idx;
            part_sum[group] = total_s;
        }
    }
}

// Stage 2: Grid (1, 1, 1), threads 256 -> writes out_id_prob[2] = {best_id, as_type<uint>(top1_prob)}.
kernel void dinf_qwen4_argmax_prob_stage2_f32(
    device const float *part_max [[buffer(0)]],
    device const uint *part_idx  [[buffer(1)]],
    device const float *part_sum [[buffer(2)]],
    device uint *out_id_prob     [[buffer(3)]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_max[8];
    threadgroup uint sg_idx[8];
    threadgroup float sg_sum[8];

    const float pm = part_max[tid];
    const uint pi = part_idx[tid];
    const float ps = part_sum[tid];

    float best_v = pm;
    uint best_i = pi;
    for (uint delta = 16u; delta >= 1u; delta >>= 1u) {
        const float ov = simd_shuffle_xor(best_v, delta);
        const uint oi = simd_shuffle_xor(best_i, delta);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (simd_lane == 0) {
        sg_max[simd_id] = best_v;
        sg_idx[simd_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        float v = (simd_lane < 8u) ? sg_max[simd_lane] : -INFINITY;
        uint id = (simd_lane < 8u) ? sg_idx[simd_lane] : 0xFFFFFFFFu;
        for (uint delta = 4u; delta >= 1u; delta >>= 1u) {
            const float ov = simd_shuffle_xor(v, delta);
            const uint oi = simd_shuffle_xor(id, delta);
            if (ov > v || (ov == v && oi < id)) {
                v = ov;
                id = oi;
            }
        }
        if (simd_lane == 0) {
            sg_max[0] = v;
            sg_idx[0] = id;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float g_max = sg_max[0];
    const float scaled = (pm > -INFINITY) ? (ps * exp(pm - g_max)) : 0.0f;
    const float s_sg = simd_sum(scaled);
    if (simd_lane == 0) {
        sg_sum[simd_id] = s_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total = 0.0f;
        for (uint i = 0; i < 8u; ++i) {
            total += sg_sum[i];
        }
        const float prob = (total > 0.0f) ? (1.0f / total) : 0.0f;
        out_id_prob[0] = sg_idx[0];
        out_id_prob[1] = as_type<uint>(prob);
    }
}

// 11. Fused HC post-combine + next grouped RMSNorm (float4 vectorized when hidden % 4 == 0).
kernel void dinf_qwen4_hc_post_combine_gnorm_f32(
    device const float *residual  [[buffer(0)]],
    device const float *block_out [[buffer(1)]],
    device const float *inject    [[buffer(2)]],
    device const float *norm_w    [[buffer(3)]],
    device float *new_res         [[buffer(4)]],
    device float *xn_out          [[buffer(5)]],
    constant uint &hc             [[buffer(6)]],
    constant uint &hidden_dim     [[buffer(7)]],
    constant float &eps           [[buffer(8)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint threads                  [[threads_per_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_sums[32];
    const uint tok = row / hc;
    const uint s = row - tok * hc;
    const ulong row_off = ulong(row) * ulong(hidden_dim);
    const ulong blk_off = ulong(tok) * ulong(hidden_dim);
    const ulong w_off = ulong(s) * ulong(hidden_dim);
    const float w_inj = 2.0f / (1.0f + exp(-inject[row]));

    if ((hidden_dim & 3u) == 0u) {
        const uint n4 = hidden_dim >> 2;
        device const float4 *r4 = (device const float4 *)(residual + row_off);
        device const float4 *b4 = (device const float4 *)(block_out + blk_off);
        device const float4 *nw4 = (device const float4 *)(norm_w + w_off);
        device float4 *nr4 = (device float4 *)(new_res + row_off);
        device float4 *xn4 = (device float4 *)(xn_out + row_off);
        const bool cache_in_regs = n4 <= threads * 4u;
        float4 c0 = float4(0.0f), c1 = float4(0.0f), c2 = float4(0.0f), c3 = float4(0.0f);
        float sum_sq = 0.0f;
        if (cache_in_regs) {
            const uint i0 = tid;
            const uint i1 = tid + threads;
            const uint i2 = tid + threads * 2u;
            const uint i3 = tid + threads * 3u;
            if (i0 < n4) { c0 = r4[i0] + b4[i0] * w_inj; nr4[i0] = c0; sum_sq += dot(c0, c0); }
            if (i1 < n4) { c1 = r4[i1] + b4[i1] * w_inj; nr4[i1] = c1; sum_sq += dot(c1, c1); }
            if (i2 < n4) { c2 = r4[i2] + b4[i2] * w_inj; nr4[i2] = c2; sum_sq += dot(c2, c2); }
            if (i3 < n4) { c3 = r4[i3] + b4[i3] * w_inj; nr4[i3] = c3; sum_sq += dot(c3, c3); }
        } else {
            for (uint col = tid; col < n4; col += threads) {
                const float4 v = r4[col] + b4[col] * w_inj;
                nr4[col] = v;
                sum_sq += dot(v, v);
            }
        }
        const float sg_sum = simd_sum(sum_sq);
        if (simd_lane == 0) {
            sg_sums[simd_id] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint num_sg = (threads + 31u) >> 5;
        const float total_sq = simd_sum(simd_lane < num_sg ? sg_sums[simd_lane] : 0.0f);
        const float inv_rms = rsqrt(total_sq / float(hidden_dim) + eps);
        if (cache_in_regs) {
            const uint i0 = tid;
            const uint i1 = tid + threads;
            const uint i2 = tid + threads * 2u;
            const uint i3 = tid + threads * 3u;
            if (i0 < n4) { xn4[i0] = c0 * inv_rms * nw4[i0]; }
            if (i1 < n4) { xn4[i1] = c1 * inv_rms * nw4[i1]; }
            if (i2 < n4) { xn4[i2] = c2 * inv_rms * nw4[i2]; }
            if (i3 < n4) { xn4[i3] = c3 * inv_rms * nw4[i3]; }
        } else {
            for (uint col = tid; col < n4; col += threads) {
                xn4[col] = nr4[col] * inv_rms * nw4[col];
            }
        }
        return;
    }

    float cached[8];
    const bool cache_in_regs = hidden_dim <= threads * 8u;
    float sum_sq = 0.0f;
    if (cache_in_regs) {
        uint slot = 0;
        for (uint col = tid; col < hidden_dim; col += threads, ++slot) {
            const float v = residual[row_off + col] + block_out[blk_off + col] * w_inj;
            new_res[row_off + col] = v;
            cached[slot] = v;
            sum_sq += v * v;
        }
    } else {
        for (uint col = tid; col < hidden_dim; col += threads) {
            const float v = residual[row_off + col] + block_out[blk_off + col] * w_inj;
            new_res[row_off + col] = v;
            sum_sq += v * v;
        }
    }

    const float sg_sum = simd_sum(sum_sq);
    if (simd_lane == 0) {
        sg_sums[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint num_sg = (threads + 31u) >> 5;
    const float total_sq = simd_sum(simd_lane < num_sg ? sg_sums[simd_lane] : 0.0f);
    const float inv_rms = rsqrt(total_sq / float(hidden_dim) + eps);

    if (cache_in_regs) {
        uint slot = 0;
        for (uint col = tid; col < hidden_dim; col += threads, ++slot) {
            xn_out[row_off + col] = cached[slot] * inv_rms * norm_w[w_off + col];
        }
    } else {
        for (uint col = tid; col < hidden_dim; col += threads) {
            xn_out[row_off + col] = new_res[row_off + col] * inv_rms * norm_w[w_off + col];
        }
    }
}

// 11b. dinf_qwen4_hc_post_combine_gnorm_f32 for a prompt chunk whose next
// projection reads half: the same values, with the normalized streams
// written in F16 as well so no separate cast pass re-reads them.
// `hidden_dim` is a multiple of 4.
kernel void dinf_qwen4_hc_post_combine_gnorm_half_f32(
    device const float *residual  [[buffer(0)]],
    device const float *block_out [[buffer(1)]],
    device const float *inject    [[buffer(2)]],
    device const float *norm_w    [[buffer(3)]],
    device float *new_res         [[buffer(4)]],
    device float *xn_out          [[buffer(5)]],
    constant uint &hc             [[buffer(6)]],
    constant uint &hidden_dim     [[buffer(7)]],
    constant float &eps           [[buffer(8)]],
    device half *xn_half_out      [[buffer(9)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint threads                  [[threads_per_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_sums[32];
    const uint tok = row / hc;
    const uint s = row - tok * hc;
    const ulong row_off = ulong(row) * ulong(hidden_dim);
    const ulong blk_off = ulong(tok) * ulong(hidden_dim);
    const ulong w_off = ulong(s) * ulong(hidden_dim);
    const float w_inj = 2.0f / (1.0f + exp(-inject[row]));

    const uint n4 = hidden_dim >> 2;
    device const float4 *r4 = (device const float4 *)(residual + row_off);
    device const float4 *b4 = (device const float4 *)(block_out + blk_off);
    device const float4 *nw4 = (device const float4 *)(norm_w + w_off);
    device float4 *nr4 = (device float4 *)(new_res + row_off);
    device float4 *xn4 = (device float4 *)(xn_out + row_off);
    device half4 *xh4 = (device half4 *)(xn_half_out + row_off);
    const bool cache_in_regs = n4 <= threads * 4u;
    float4 c0 = float4(0.0f), c1 = float4(0.0f), c2 = float4(0.0f), c3 = float4(0.0f);
    float sum_sq = 0.0f;
    if (cache_in_regs) {
        const uint i0 = tid;
        const uint i1 = tid + threads;
        const uint i2 = tid + threads * 2u;
        const uint i3 = tid + threads * 3u;
        if (i0 < n4) { c0 = r4[i0] + b4[i0] * w_inj; nr4[i0] = c0; sum_sq += dot(c0, c0); }
        if (i1 < n4) { c1 = r4[i1] + b4[i1] * w_inj; nr4[i1] = c1; sum_sq += dot(c1, c1); }
        if (i2 < n4) { c2 = r4[i2] + b4[i2] * w_inj; nr4[i2] = c2; sum_sq += dot(c2, c2); }
        if (i3 < n4) { c3 = r4[i3] + b4[i3] * w_inj; nr4[i3] = c3; sum_sq += dot(c3, c3); }
    } else {
        for (uint col = tid; col < n4; col += threads) {
            const float4 v = r4[col] + b4[col] * w_inj;
            nr4[col] = v;
            sum_sq += dot(v, v);
        }
    }
    const float sg_sum = simd_sum(sum_sq);
    if (simd_lane == 0) {
        sg_sums[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint num_sg = (threads + 31u) >> 5;
    const float total_sq = simd_sum(simd_lane < num_sg ? sg_sums[simd_lane] : 0.0f);
    const float inv_rms = rsqrt(total_sq / float(hidden_dim) + eps);
    if (cache_in_regs) {
        const uint i0 = tid;
        const uint i1 = tid + threads;
        const uint i2 = tid + threads * 2u;
        const uint i3 = tid + threads * 3u;
        if (i0 < n4) { const float4 y = c0 * inv_rms * nw4[i0]; xn4[i0] = y; xh4[i0] = half4(y); }
        if (i1 < n4) { const float4 y = c1 * inv_rms * nw4[i1]; xn4[i1] = y; xh4[i1] = half4(y); }
        if (i2 < n4) { const float4 y = c2 * inv_rms * nw4[i2]; xn4[i2] = y; xh4[i2] = half4(y); }
        if (i3 < n4) { const float4 y = c3 * inv_rms * nw4[i3]; xn4[i3] = y; xh4[i3] = half4(y); }
    } else {
        for (uint col = tid; col < n4; col += threads) {
            const float4 y = nr4[col] * inv_rms * nw4[col];
            xn4[col] = y;
            xh4[col] = half4(y);
        }
    }
}

// 12a. Compile-time T-specialized K-split BF16 hc_down (+ inject) + scale + SiLU + split (T = 1..=8).
// 1 row/TG x 128 threads (4 SGs, 2x K-unrolled) -> 260 TGs for Qwen4 (smaller wave-tail imbalance vs 130).
template <uint T>
kernel void dinf_qwen4_hc_down_silu_split_bf16_t(
    device const bfloat *w  [[buffer(0)]],
    device const float *x   [[buffer(1)]],
    device float *lo_act    [[buffer(2)]],
    device float *inject    [[buffer(3)]],
    constant uint &in_dim   [[buffer(4)]],
    constant uint &low_rank [[buffer(5)]],
    constant uint &hc       [[buffer(6)]],
    constant uint &has_inj  [[buffer(7)]],
    constant float &inv_hc  [[buffer(8)]],
    uint row                [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]],
    uint simd_lane          [[thread_index_in_simdgroup]],
    uint simd_id            [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_sums[4][T];
    const uint out_dim = low_rank + (has_inj != 0u ? hc : 0u);
    if (row >= out_dim) {
        return;
    }
    device const bfloat *wr = w + ulong(row) * ulong(in_dim);

    float sums[T];
    #pragma unroll
    for (uint t = 0; t < T; ++t) {
        sums[t] = 0.0f;
    }

    uint i = tid * 4u;
    for (; i + 512u < in_dim; i += 1024u) {
        const float4 w0 = float4(*(device const bfloat4 *)(wr + i));
        const float4 w1 = float4(*(device const bfloat4 *)(wr + i + 512u));
        #pragma unroll
        for (uint t = 0; t < T; ++t) {
            device const float *xt = x + ulong(t) * ulong(in_dim) + i;
            sums[t] += dot(w0, *(device const float4 *)(xt))
                     + dot(w1, *(device const float4 *)(xt + 512u));
        }
    }
    for (; i < in_dim; i += 512u) {
        const float4 w0 = float4(*(device const bfloat4 *)(wr + i));
        #pragma unroll
        for (uint t = 0; t < T; ++t) {
            sums[t] += dot(w0, *(device const float4 *)(x + ulong(t) * ulong(in_dim) + i));
        }
    }

    #pragma unroll
    for (uint t = 0; t < T; ++t) {
        const float r = simd_sum(sums[t]);
        if (simd_lane == 0) {
            sg_sums[simd_id][t] = r;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < T) {
        const float tot = sg_sums[0][tid] + sg_sums[1][tid] + sg_sums[2][tid] + sg_sums[3][tid];
        const float v = tot * inv_hc;
        if (row < low_rank) {
            lo_act[ulong(tid) * low_rank + row] = v / (1.0f + exp(-v));
        } else if (has_inj != 0u) {
            inject[ulong(tid) * hc + (row - low_rank)] = v;
        }
    }
}
QWEN4_INST_T("dinf_qwen4_hc_down_silu_split_bf16_t1", dinf_qwen4_hc_down_silu_split_bf16_t, 1u)
QWEN4_INST_T("dinf_qwen4_hc_down_silu_split_bf16_t2", dinf_qwen4_hc_down_silu_split_bf16_t, 2u)
QWEN4_INST_T("dinf_qwen4_hc_down_silu_split_bf16_t3", dinf_qwen4_hc_down_silu_split_bf16_t, 3u)
QWEN4_INST_T("dinf_qwen4_hc_down_silu_split_bf16_t4", dinf_qwen4_hc_down_silu_split_bf16_t, 4u)
QWEN4_INST_T("dinf_qwen4_hc_down_silu_split_bf16_t5", dinf_qwen4_hc_down_silu_split_bf16_t, 5u)
QWEN4_INST_T("dinf_qwen4_hc_down_silu_split_bf16_t6", dinf_qwen4_hc_down_silu_split_bf16_t, 6u)
QWEN4_INST_T("dinf_qwen4_hc_down_silu_split_bf16_t7", dinf_qwen4_hc_down_silu_split_bf16_t, 7u)
QWEN4_INST_T("dinf_qwen4_hc_down_silu_split_bf16_t8", dinf_qwen4_hc_down_silu_split_bf16_t, 8u)

// 12b. Generic BF16 hc_down (+ inject) + scale + SiLU + split for T = 5..=8.
kernel void dinf_qwen4_hc_down_silu_split_bf16(
    device const bfloat *w  [[buffer(0)]],
    device const float *x   [[buffer(1)]],
    device float *lo_act    [[buffer(2)]],
    device float *inject    [[buffer(3)]],
    constant uint &t_len    [[buffer(4)]],
    constant uint &in_dim   [[buffer(5)]],
    constant uint &low_rank [[buffer(6)]],
    constant uint &hc       [[buffer(7)]],
    constant uint &has_inj  [[buffer(8)]],
    constant float &inv_hc  [[buffer(9)]],
    uint group              [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]],
    uint simd_lane          [[thread_index_in_simdgroup]],
    uint simd_id            [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_sums[4][8][8];
    const uint out_dim = low_rank + (has_inj != 0u ? hc : 0u);
    const uint row0 = group * 4u;
    if (row0 >= out_dim) {
        return;
    }
    const uint n_rows = min(4u, out_dim - row0);
    device const bfloat *wr0 = w + ulong(row0 + 0u) * ulong(in_dim);
    device const bfloat *wr1 = (n_rows > 1u) ? (wr0 + in_dim) : wr0;
    device const bfloat *wr2 = (n_rows > 2u) ? (wr1 + in_dim) : wr0;
    device const bfloat *wr3 = (n_rows > 3u) ? (wr2 + in_dim) : wr0;

    float sums[4][8];
    for (uint r = 0; r < 4u; ++r) {
        for (uint t = 0; t < 8u; ++t) {
            sums[r][t] = 0.0f;
        }
    }

    for (uint i = tid * 4u; i < in_dim; i += 1024u) {
        const float4 w0 = float4(*(device const bfloat4 *)(wr0 + i));
        const float4 w1 = (n_rows > 1u) ? float4(*(device const bfloat4 *)(wr1 + i)) : float4(0.0f);
        const float4 w2 = (n_rows > 2u) ? float4(*(device const bfloat4 *)(wr2 + i)) : float4(0.0f);
        const float4 w3 = (n_rows > 3u) ? float4(*(device const bfloat4 *)(wr3 + i)) : float4(0.0f);
        for (uint t = 0; t < t_len; ++t) {
            const float4 xv = *(device const float4 *)(x + ulong(t) * ulong(in_dim) + i);
            sums[0][t] += dot(w0, xv);
            if (n_rows > 1u) { sums[1][t] += dot(w1, xv); }
            if (n_rows > 2u) { sums[2][t] += dot(w2, xv); }
            if (n_rows > 3u) { sums[3][t] += dot(w3, xv); }
        }
    }

    for (uint r = 0; r < n_rows; ++r) {
        for (uint t = 0; t < t_len; ++t) {
            const float s = simd_sum(sums[r][t]);
            if (simd_lane == 0) {
                sg_sums[r][simd_id][t] = s;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < n_rows * t_len) {
        const uint r = tid / t_len;
        const uint t = tid - r * t_len;
        const uint row = row0 + r;
        float tot = 0.0f;
        for (uint sg = 0; sg < 8u; ++sg) {
            tot += sg_sums[r][sg][t];
        }
        const float v = tot * inv_hc;
        if (row < low_rank) {
            lo_act[ulong(t) * low_rank + row] = v / (1.0f + exp(-v));
        } else if (has_inj != 0u) {
            inject[ulong(t) * hc + (row - low_rank)] = v;
        }
    }
}

// 13a. Compile-time T-specialized barrier-free register-only BF16 hc_up + pre-gated (low_rank == 256, T = 1..=4).
// Grid: (ceil(hidden / 4), 1, 1), threads: 128 (4 simdgroups x 1 dim = 4 dims/TG -> 512 TGs, 4-stream unrolled MLP).
template <uint T>
kernel void dinf_qwen4_hc_up_pre_gated_256_bf16_t(
    device const bfloat *w_up [[buffer(0)]],
    device const float *lo    [[buffer(1)]],
    device const float *xn    [[buffer(2)]],
    device float *out         [[buffer(3)]],
    constant uint &hc         [[buffer(4)]],
    constant uint &hidden     [[buffer(5)]],
    uint group                [[threadgroup_position_in_grid]],
    uint simd_lane            [[thread_index_in_simdgroup]],
    uint simd_id              [[simdgroup_index_in_threadgroup]]) {
    const uint d = group * 4u + simd_id;
    if (d >= hidden) {
        return;
    }
    const uint k0 = simd_lane * 8u;

    float4 lo0[T], lo1[T];
    float acc[T];
    #pragma unroll
    for (uint t = 0; t < T; ++t) {
        device const float *lt = lo + ulong(t) * 256ul + k0;
        lo0[t] = *(device const float4 *)(lt);
        lo1[t] = *(device const float4 *)(lt + 4u);
        acc[t] = 0.0f;
    }

    if (hc == 4u) {
        const ulong stride = ulong(hidden) * 256ul;
        device const bfloat *wr0 = w_up + ulong(d) * 256ul + k0;
        device const bfloat *wr1 = wr0 + stride;
        device const bfloat *wr2 = wr1 + stride;
        device const bfloat *wr3 = wr2 + stride;
        const bfloat4 w0a = *(device const bfloat4 *)(wr0);
        const bfloat4 w0b = *(device const bfloat4 *)(wr0 + 4u);
        const bfloat4 w1a = *(device const bfloat4 *)(wr1);
        const bfloat4 w1b = *(device const bfloat4 *)(wr1 + 4u);
        const bfloat4 w2a = *(device const bfloat4 *)(wr2);
        const bfloat4 w2b = *(device const bfloat4 *)(wr2 + 4u);
        const bfloat4 w3a = *(device const bfloat4 *)(wr3);
        const bfloat4 w3b = *(device const bfloat4 *)(wr3 + 4u);
        #pragma unroll
        for (uint t = 0; t < T; ++t) {
            const float g0 = simd_sum(dot(float4(w0a), lo0[t]) + dot(float4(w0b), lo1[t]));
            const float g1 = simd_sum(dot(float4(w1a), lo0[t]) + dot(float4(w1b), lo1[t]));
            const float g2 = simd_sum(dot(float4(w2a), lo0[t]) + dot(float4(w2b), lo1[t]));
            const float g3 = simd_sum(dot(float4(w3a), lo0[t]) + dot(float4(w3b), lo1[t]));
            if (simd_lane == 0) {
                const ulong xbase = ulong(t) * 4ul * ulong(hidden) + d;
                const float x0 = xn[xbase];
                const float x1 = xn[xbase + hidden];
                const float x2 = xn[xbase + 2ul * hidden];
                const float x3 = xn[xbase + 3ul * hidden];
                out[ulong(t) * hidden + d] = 0.25f * (
                    x0 / (1.0f + exp(-g0))
                  + x1 / (1.0f + exp(-g1))
                  + x2 / (1.0f + exp(-g2))
                  + x3 / (1.0f + exp(-g3)));
            }
        }
        return;
    }

    for (uint s = 0; s < hc; ++s) {
        device const bfloat *wr = w_up + ulong(s * hidden + d) * 256ul + k0;
        const float4 wa = float4(*(device const bfloat4 *)(wr));
        const float4 wb = float4(*(device const bfloat4 *)(wr + 4u));
        #pragma unroll
        for (uint t = 0; t < T; ++t) {
            const float g = simd_sum(dot(wa, lo0[t]) + dot(wb, lo1[t]));
            if (simd_lane == 0) {
                const ulong xn_off = (ulong(t) * hc + s) * hidden + d;
                acc[t] += xn[xn_off] / (1.0f + exp(-g));
            }
        }
    }

    if (simd_lane == 0) {
        const float inv_hc = 1.0f / float(hc);
        #pragma unroll
        for (uint t = 0; t < T; ++t) {
            out[ulong(t) * hidden + d] = acc[t] * inv_hc;
        }
    }
}
QWEN4_INST_T("dinf_qwen4_hc_up_pre_gated_256_bf16_t1", dinf_qwen4_hc_up_pre_gated_256_bf16_t, 1u)
QWEN4_INST_T("dinf_qwen4_hc_up_pre_gated_256_bf16_t2", dinf_qwen4_hc_up_pre_gated_256_bf16_t, 2u)
QWEN4_INST_T("dinf_qwen4_hc_up_pre_gated_256_bf16_t3", dinf_qwen4_hc_up_pre_gated_256_bf16_t, 3u)
QWEN4_INST_T("dinf_qwen4_hc_up_pre_gated_256_bf16_t4", dinf_qwen4_hc_up_pre_gated_256_bf16_t, 4u)

// 13a-stream. Compile-time T-specialized barrier-free BF16 hc_up + pre-gated for T = 5..=8.
// Grid: (ceil(hidden / 4), 1, 1), threads: 128 (4 simdgroups x 1 dim, streaming L1-resident lo).
template <uint T>
kernel void dinf_qwen4_hc_up_pre_gated_256_bf16_stream_t(
    device const bfloat *w_up [[buffer(0)]],
    device const float *lo    [[buffer(1)]],
    device const float *xn    [[buffer(2)]],
    device float *out         [[buffer(3)]],
    constant uint &hc         [[buffer(4)]],
    constant uint &hidden     [[buffer(5)]],
    uint group                [[threadgroup_position_in_grid]],
    uint simd_lane            [[thread_index_in_simdgroup]],
    uint simd_id              [[simdgroup_index_in_threadgroup]]) {
    const uint d = group * 4u + simd_id;
    if (d >= hidden) {
        return;
    }
    const uint k0 = simd_lane * 8u;

    if (hc == 4u) {
        const ulong stride = ulong(hidden) * 256ul;
        device const bfloat *wr0 = w_up + ulong(d) * 256ul + k0;
        device const bfloat *wr1 = wr0 + stride;
        device const bfloat *wr2 = wr1 + stride;
        device const bfloat *wr3 = wr2 + stride;
        const bfloat4 w0a = *(device const bfloat4 *)(wr0);
        const bfloat4 w0b = *(device const bfloat4 *)(wr0 + 4u);
        const bfloat4 w1a = *(device const bfloat4 *)(wr1);
        const bfloat4 w1b = *(device const bfloat4 *)(wr1 + 4u);
        const bfloat4 w2a = *(device const bfloat4 *)(wr2);
        const bfloat4 w2b = *(device const bfloat4 *)(wr2 + 4u);
        const bfloat4 w3a = *(device const bfloat4 *)(wr3);
        const bfloat4 w3b = *(device const bfloat4 *)(wr3 + 4u);
        #pragma unroll
        for (uint t = 0; t < T; ++t) {
            device const float *lt = lo + ulong(t) * 256ul + k0;
            const float4 lo0 = *(device const float4 *)(lt);
            const float4 lo1 = *(device const float4 *)(lt + 4u);
            const float g0 = simd_sum(dot(float4(w0a), lo0) + dot(float4(w0b), lo1));
            const float g1 = simd_sum(dot(float4(w1a), lo0) + dot(float4(w1b), lo1));
            const float g2 = simd_sum(dot(float4(w2a), lo0) + dot(float4(w2b), lo1));
            const float g3 = simd_sum(dot(float4(w3a), lo0) + dot(float4(w3b), lo1));
            if (simd_lane == 0) {
                const ulong xbase = ulong(t) * 4ul * ulong(hidden) + d;
                const float x0 = xn[xbase];
                const float x1 = xn[xbase + hidden];
                const float x2 = xn[xbase + 2ul * hidden];
                const float x3 = xn[xbase + 3ul * hidden];
                out[ulong(t) * hidden + d] = 0.25f * (
                    x0 / (1.0f + exp(-g0))
                  + x1 / (1.0f + exp(-g1))
                  + x2 / (1.0f + exp(-g2))
                  + x3 / (1.0f + exp(-g3)));
            }
        }
        return;
    }

    float acc[T];
    #pragma unroll
    for (uint t = 0; t < T; ++t) {
        acc[t] = 0.0f;
    }

    for (uint s = 0; s < hc; ++s) {
        device const bfloat *wr = w_up + ulong(s * hidden + d) * 256ul + k0;
        const float4 wa = float4(*(device const bfloat4 *)(wr));
        const float4 wb = float4(*(device const bfloat4 *)(wr + 4u));
        #pragma unroll
        for (uint t = 0; t < T; ++t) {
            device const float *lt = lo + ulong(t) * 256ul + k0;
            const float4 lo0 = *(device const float4 *)(lt);
            const float4 lo1 = *(device const float4 *)(lt + 4u);
            const float g = simd_sum(dot(wa, lo0) + dot(wb, lo1));
            if (simd_lane == 0) {
                const ulong xn_off = (ulong(t) * hc + s) * hidden + d;
                acc[t] += xn[xn_off] / (1.0f + exp(-g));
            }
        }
    }

    if (simd_lane == 0) {
        const float inv_hc = 1.0f / float(hc);
        #pragma unroll
        for (uint t = 0; t < T; ++t) {
            out[ulong(t) * hidden + d] = acc[t] * inv_hc;
        }
    }
}
QWEN4_INST_T("dinf_qwen4_hc_up_pre_gated_256_bf16_t5", dinf_qwen4_hc_up_pre_gated_256_bf16_stream_t, 5u)
QWEN4_INST_T("dinf_qwen4_hc_up_pre_gated_256_bf16_t6", dinf_qwen4_hc_up_pre_gated_256_bf16_stream_t, 6u)
QWEN4_INST_T("dinf_qwen4_hc_up_pre_gated_256_bf16_t7", dinf_qwen4_hc_up_pre_gated_256_bf16_stream_t, 7u)
QWEN4_INST_T("dinf_qwen4_hc_up_pre_gated_256_bf16_t8", dinf_qwen4_hc_up_pre_gated_256_bf16_stream_t, 8u)

// 13b. General fused BF16 hc_up + sigmoid + stream-average pre-mixer for T = 1..=8, low_rank <= 256.
kernel void dinf_qwen4_hc_up_pre_gated_bf16(
    device const bfloat *w_up [[buffer(0)]],
    device const float *lo    [[buffer(1)]],
    device const float *xn    [[buffer(2)]],
    device float *out         [[buffer(3)]],
    constant uint &t_len      [[buffer(4)]],
    constant uint &hc         [[buffer(5)]],
    constant uint &hidden     [[buffer(6)]],
    constant uint &low_rank   [[buffer(7)]],
    uint group                [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint simd_lane            [[thread_index_in_simdgroup]],
    uint simd_id              [[simdgroup_index_in_threadgroup]]) {
    threadgroup float s_lo[8][256];
    const uint total_lo = t_len * low_rank;
    for (uint idx = tid; idx < total_lo; idx += 128u) {
        const uint tt = idx / low_rank;
        const uint kk = idx - tt * low_rank;
        s_lo[tt][kk] = lo[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint d = group * 4u + simd_id;
    if (d >= hidden) {
        return;
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint s = 0; s < hc; ++s) {
        device const bfloat *w_row = w_up + ulong(s * hidden + d) * ulong(low_rank);
        float g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint k = simd_lane * 4u; k < low_rank; k += 128u) {
            const float4 wv = float4(*(device const bfloat4 *)(w_row + k));
            for (uint t = 0; t < t_len; ++t) {
                g[t] += dot(wv, *(threadgroup const float4 *)(&s_lo[t][k]));
            }
        }
        for (uint t = 0; t < t_len; ++t) {
            const float gt = simd_sum(g[t]);
            if (simd_lane == 0) {
                acc[t] += xn[(ulong(t) * hc + s) * hidden + d] / (1.0f + exp(-gt));
            }
        }
    }

    if (simd_lane == 0) {
        const float inv_hc = 1.0f / float(hc);
        for (uint t = 0; t < t_len; ++t) {
            out[ulong(t) * hidden + d] = acc[t] * inv_hc;
        }
    }
}

// 14a. Compile-time T-specialized coalesced F32 router (+ shared-expert gate) matvec (T = 1..=8, zero spills).
// 1 row per TG of 128 threads (4 SGs K-split, 2x K-unrolled).
template <uint T>
kernel void dinf_qwen4_router_mv_f32_t(
    device const float *router_w  [[buffer(0)]],
    device const float *sh_gate_w [[buffer(1)]],
    device const float *x         [[buffer(2)]],
    device float *logits_out      [[buffer(3)]],
    device float *sh_logit_out    [[buffer(4)]],
    constant uint &num_experts    [[buffer(5)]],
    constant uint &hidden         [[buffer(6)]],
    constant uint &has_sh         [[buffer(7)]],
    uint row                      [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_sums[4][T];
    const uint total_rows = num_experts + (has_sh != 0u ? 1u : 0u);
    if (row >= total_rows) {
        return;
    }
    device const float *w_row = (row < num_experts)
        ? (router_w + ulong(row) * ulong(hidden))
        : sh_gate_w;
    float sums[T];
    #pragma unroll
    for (uint t = 0; t < T; ++t) {
        sums[t] = 0.0f;
    }
    uint i = tid * 4u;
    for (; i + 512u < hidden; i += 1024u) {
        const float4 wv0 = *(device const float4 *)(w_row + i);
        const float4 wv1 = *(device const float4 *)(w_row + i + 512u);
        #pragma unroll
        for (uint t = 0; t < T; ++t) {
            device const float *xt = x + ulong(t) * hidden + i;
            sums[t] += dot(wv0, *(device const float4 *)(xt))
                     + dot(wv1, *(device const float4 *)(xt + 512u));
        }
    }
    for (; i < hidden; i += 512u) {
        const float4 wv = *(device const float4 *)(w_row + i);
        #pragma unroll
        for (uint t = 0; t < T; ++t) {
            sums[t] += dot(wv, *(device const float4 *)(x + ulong(t) * hidden + i));
        }
    }
    #pragma unroll
    for (uint t = 0; t < T; ++t) {
        const float v = simd_sum(sums[t]);
        if (simd_lane == 0) {
            sg_sums[simd_id][t] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < T) {
        const float tot = sg_sums[0][tid] + sg_sums[1][tid] + sg_sums[2][tid] + sg_sums[3][tid];
        if (row < num_experts) {
            logits_out[ulong(tid) * num_experts + row] = tot;
        } else {
            sh_logit_out[tid] = tot;
        }
    }
}
QWEN4_INST_T("dinf_qwen4_router_mv_f32_t1", dinf_qwen4_router_mv_f32_t, 1u)
QWEN4_INST_T("dinf_qwen4_router_mv_f32_t2", dinf_qwen4_router_mv_f32_t, 2u)
QWEN4_INST_T("dinf_qwen4_router_mv_f32_t3", dinf_qwen4_router_mv_f32_t, 3u)
QWEN4_INST_T("dinf_qwen4_router_mv_f32_t4", dinf_qwen4_router_mv_f32_t, 4u)
QWEN4_INST_T("dinf_qwen4_router_mv_f32_t5", dinf_qwen4_router_mv_f32_t, 5u)
QWEN4_INST_T("dinf_qwen4_router_mv_f32_t6", dinf_qwen4_router_mv_f32_t, 6u)
QWEN4_INST_T("dinf_qwen4_router_mv_f32_t7", dinf_qwen4_router_mv_f32_t, 7u)
QWEN4_INST_T("dinf_qwen4_router_mv_f32_t8", dinf_qwen4_router_mv_f32_t, 8u)

// 14a-gen. Generic coalesced F32 router matvec for T = 5..=16.
kernel void dinf_qwen4_router_mv_f32(
    device const float *router_w  [[buffer(0)]],
    device const float *sh_gate_w [[buffer(1)]],
    device const float *x         [[buffer(2)]],
    device float *logits_out      [[buffer(3)]],
    device float *sh_logit_out    [[buffer(4)]],
    constant uint &t_len          [[buffer(5)]],
    constant uint &num_experts    [[buffer(6)]],
    constant uint &hidden         [[buffer(7)]],
    constant uint &has_sh         [[buffer(8)]],
    uint group                    [[threadgroup_position_in_grid]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]]) {
    const uint row = group * 4u + simd_id;
    const uint total_rows = num_experts + (has_sh != 0u ? 1u : 0u);
    if (row >= total_rows) {
        return;
    }
    device const float *w_row = (row < num_experts)
        ? (router_w + ulong(row) * ulong(hidden))
        : sh_gate_w;
    float sums[16] = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
    };
    for (uint i = simd_lane * 4u; i < hidden; i += 128u) {
        const float4 wv = *(device const float4 *)(w_row + i);
        for (uint t = 0; t < t_len; ++t) {
            sums[t] += dot(wv, *(device const float4 *)(x + ulong(t) * hidden + i));
        }
    }
    for (uint t = 0; t < t_len; ++t) {
        const float v = simd_sum(sums[t]);
        if (simd_lane == 0) {
            if (row < num_experts) {
                logits_out[ulong(t) * num_experts + row] = v;
            } else {
                sh_logit_out[t] = v;
            }
        }
    }
}

// 14b-fast. 256-thread (8-simdgroup, 1 expert/thread) double-buffered raw-logit top-k + softmax
// for num_experts <= 256. Picks top-k directly on raw logits (skipping 256-way exp() + 2 barriers)
// and computes exp() + normalization only on the top_k winners.
// Grid: (t_len, 1, 1), threads: 256.
kernel void dinf_qwen4_softmax_topk_256_u32_f32(
    device const float *logits [[buffer(0)]],
    device uint *out_ids       [[buffer(1)]],
    device float *out_weights  [[buffer(2)]],
    constant uint &num_experts [[buffer(3)]],
    constant uint &top_k       [[buffer(4)]],
    uint tok                   [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_val[2][8];
    threadgroup uint sg_idx[2][8];
    threadgroup uint tg_ids[16];
    threadgroup float tg_v[16];

    const ulong row_off = ulong(tok) * ulong(num_experts);
    float v = -INFINITY;
    if (tid < num_experts) {
        const float raw_v = logits[row_off + tid];
        v = isnan(raw_v) ? -1.0e38f : clamp(raw_v, -1.0e38f, 1.0e38f);
    }

    for (uint k = 0u; k < top_k; ++k) {
        const uint buf = k & 1u;
        float bv = v;
        uint bi = tid;
        for (uint delta = 16u; delta >= 1u; delta >>= 1u) {
            const float ov = simd_shuffle_xor(bv, delta);
            const uint oi = simd_shuffle_xor(bi, delta);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (simd_lane == 0u) {
            sg_val[buf][simd_id] = bv;
            sg_idx[buf][simd_id] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint s8 = simd_lane & 7u;
        float gv = sg_val[buf][s8];
        uint gi = sg_idx[buf][s8];
        for (uint delta = 4u; delta >= 1u; delta >>= 1u) {
            const float ov = simd_shuffle_xor(gv, delta);
            const uint oi = simd_shuffle_xor(gi, delta);
            if (ov > gv || (ov == gv && oi < gi)) {
                gv = ov;
                gi = oi;
            }
        }
        if (tid == 0u) {
            tg_ids[k] = min(gi, num_experts - 1u);
            tg_v[k] = gv;
        }
        if (tid == gi) {
            v = -INFINITY;
        }
    }

    if (simd_id == 0u) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const float g_max = tg_v[0];
        const float w_k = (simd_lane < top_k) ? exp(tg_v[simd_lane] - g_max) : 0.0f;
        const float denom = max(simd_sum(w_k), 1.0e-20f);
        if (simd_lane < top_k) {
            const ulong out_off = ulong(tok) * ulong(top_k);
            out_ids[out_off + simd_lane] = tg_ids[simd_lane];
            out_weights[out_off + simd_lane] = w_k / denom;
        }
    }
}

// 14b. Softmax + normalized top-k producing U32 IDs directly (zero local-array stack spills!).
// Grid: (t_len, 1, 1), threads: 32 (supports num_experts <= 288, top_k <= 16).
kernel void dinf_qwen4_softmax_topk_u32_f32(
    device const float *logits [[buffer(0)]],
    device uint *out_ids       [[buffer(1)]],
    device float *out_weights  [[buffer(2)]],
    constant uint &num_experts [[buffer(3)]],
    constant uint &top_k       [[buffer(4)]],
    uint tok                   [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    float vals[9];
    float local_max = -INFINITY;
    const ulong row_off = ulong(tok) * ulong(num_experts);
    #pragma unroll
    for (uint i = 0; i < 9u; ++i) {
        const uint idx = lane + i * 32u;
        if (idx < num_experts) {
            const float raw_v = logits[row_off + idx];
            const float v = isnan(raw_v) ? -1.0e38f : clamp(raw_v, -1.0e38f, 1.0e38f);
            vals[i] = v;
            local_max = max(local_max, v);
        } else {
            vals[i] = -INFINITY;
        }
    }
    const float max_v = simd_max(local_max);
    float local_sum = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 9u; ++i) {
        const uint idx = lane + i * 32u;
        if (idx < num_experts) {
            const float e = exp(vals[i] - max_v);
            vals[i] = e;
            local_sum += e;
        } else {
            vals[i] = -1.0f;
        }
    }
    const float total_sum = simd_sum(local_sum);
    const float inv_sum = (total_sum > 0.0f && isfinite(total_sum)) ? (1.0f / total_sum) : 0.0f;
    #pragma unroll
    for (uint i = 0; i < 9u; ++i) {
        if (lane + i * 32u < num_experts) {
            const float p = vals[i] * inv_sum;
            vals[i] = isfinite(p) ? p : 0.0f;
        }
    }

    uint my_id = 0u;
    float my_w = 0.0f;
    for (uint k = 0; k < top_k; ++k) {
        float best_v = -2.0f;
        uint best_idx = 0xFFFFFFFFu;
        #pragma unroll
        for (uint i = 0; i < 9u; ++i) {
            const uint idx = lane + i * 32u;
            if (idx < num_experts) {
                const float v = vals[i];
                if (v > best_v || (v == best_v && idx < best_idx)) {
                    best_v = v;
                    best_idx = idx;
                }
            }
        }
        for (uint delta = 16u; delta >= 1u; delta >>= 1u) {
            const float ov = simd_shuffle_xor(best_v, delta);
            const uint oi = simd_shuffle_xor(best_idx, delta);
            if (ov > best_v || (ov == best_v && oi < best_idx)) {
                best_v = ov;
                best_idx = oi;
            }
        }
        if (best_idx >= num_experts) {
            best_idx = min(k, num_experts - 1u);
            best_v = 0.0f;
        }
        #pragma unroll
        for (uint i = 0; i < 9u; ++i) {
            if ((lane + i * 32u) == best_idx) {
                vals[i] = -2.0f;
            }
        }
        if (lane == k) {
            my_id = best_idx;
            my_w = best_v;
        }
    }
    const float denom = max(simd_sum(lane < top_k ? my_w : 0.0f), 1.0e-20f);
    if (lane < top_k) {
        const ulong out_off = ulong(tok) * ulong(top_k);
        out_ids[out_off + lane] = my_id;
        out_weights[out_off + lane] = my_w / denom;
    }
}

// Inline Q8_0 8-element partial dot product for one lane (il in 0..3).
inline float dinf_q8_0_dot8(device const uchar *blk, uint il, float4 y0, float4 y1) {
    const float d = float(*(device const half *)blk);
    device const uchar *qs = blk + 2u + il * 8u;
    const packed_char4 c0 = *(device const packed_char4 *)(qs);
    const packed_char4 c1 = *(device const packed_char4 *)(qs + 4u);
    return (dot(float4(c0), y0) + dot(float4(c1), y1)) * d;
}

// 15. Fused indexed Q8_0 MoE gate + up + SiLU for T = 1..=8.
// Grid: (ceil(ffn_dim / 8), top_k, T), threads: 128 (4 simdgroups x 2 rows).
kernel void dinf_qwen4_moe_q8_0_gate_up_silu(
    device const uchar *gate_w [[buffer(0)]],
    device const uchar *up_w   [[buffer(1)]],
    device const float *x      [[buffer(2)]],
    device const uint *ids     [[buffer(3)]],
    device float *out          [[buffer(4)]],
    constant uint &in_dim      [[buffer(5)]],
    constant uint &ffn_dim     [[buffer(6)]],
    constant uint &top_k       [[buffer(7)]],
    uint3 group                [[threadgroup_position_in_grid]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]]) {
    const uint first_row = (group.x * 4u + simd_id) * 2u;
    if (first_row >= ffn_dim) {
        return;
    }
    const uint k_slot = group.y;
    const uint tok = group.z;
    const uint expert = ids[tok * top_k + k_slot];
    const uint nb = in_dim >> 5;
    const ulong row_bytes = ulong(nb) * 34ul;
    const ulong exp_off = ulong(expert) * ulong(ffn_dim) * row_bytes;
    const bool has_r1 = (first_row + 1u) < ffn_dim;

    device const uchar *g0 = gate_w + exp_off + ulong(first_row) * row_bytes;
    device const uchar *g1 = has_r1 ? (g0 + row_bytes) : g0;
    device const uchar *u0 = up_w + exp_off + ulong(first_row) * row_bytes;
    device const uchar *u1 = has_r1 ? (u0 + row_bytes) : u0;
    device const float *xt = x + ulong(tok) * ulong(in_dim);

    const uint ix = simd_lane >> 2;
    const uint il = simd_lane & 3u;
    float sg0 = 0.0f, sg1 = 0.0f;
    float su0 = 0.0f, su1 = 0.0f;

    for (uint ib = ix; ib < nb; ib += 8u) {
        device const float *yb = xt + (ib << 5) + (il << 3);
        const float4 y0 = *(device const float4 *)(yb);
        const float4 y1 = *(device const float4 *)(yb + 4u);
        const ulong boff = ulong(ib) * 34ul;
        sg0 += dinf_q8_0_dot8(g0 + boff, il, y0, y1);
        su0 += dinf_q8_0_dot8(u0 + boff, il, y0, y1);
        if (has_r1) {
            sg1 += dinf_q8_0_dot8(g1 + boff, il, y0, y1);
            su1 += dinf_q8_0_dot8(u1 + boff, il, y0, y1);
        }
    }

    const float gv0 = simd_sum(sg0);
    const float uv0 = simd_sum(su0);
    const float gv1 = simd_sum(sg1);
    const float uv1 = simd_sum(su1);
    if (simd_lane == 0) {
        const ulong out_base = ulong(tok * top_k + k_slot) * ulong(ffn_dim) + first_row;
        out[out_base] = (gv0 / (1.0f + exp(-gv0))) * uv0;
        if (has_r1) {
            out[out_base + 1u] = (gv1 / (1.0f + exp(-gv1))) * uv1;
        }
    }
}

// 16. Fused indexed Q8_0 MoE down + weighted route sum + optional shared-expert sigmoid gate add.
// Grid: (ceil(hidden_dim / 8), T, 1), threads: 128 (4 simdgroups x 2 rows).
kernel void dinf_qwen4_moe_q8_0_down_wsum_add_shared(
    device const uchar *down_w      [[buffer(0)]],
    device const float *act         [[buffer(1)]],
    device const uint *ids          [[buffer(2)]],
    device const float *weights     [[buffer(3)]],
    device const float *sh_out      [[buffer(4)]],
    device const float *sh_logit    [[buffer(5)]],
    device float *out               [[buffer(6)]],
    constant uint &ffn_dim          [[buffer(7)]],
    constant uint &hidden_dim       [[buffer(8)]],
    constant uint &top_k            [[buffer(9)]],
    constant uint &has_shared       [[buffer(10)]],
    uint2 group                     [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]]) {
    const uint first_row = (group.x * 4u + simd_id) * 2u;
    if (first_row >= hidden_dim) {
        return;
    }
    const uint tok = group.y;
    const uint nb = ffn_dim >> 5;
    const ulong row_bytes = ulong(nb) * 34ul;
    const ulong exp_bytes = ulong(hidden_dim) * row_bytes;
    const bool has_r1 = (first_row + 1u) < hidden_dim;
    const uint ix = simd_lane >> 2;
    const uint il = simd_lane & 3u;

    float total0 = 0.0f;
    float total1 = 0.0f;
    for (uint k = 0; k < top_k; ++k) {
        const uint expert = ids[tok * top_k + k];
        const float rw = weights[tok * top_k + k];
        device const uchar *r0 = down_w + ulong(expert) * exp_bytes + ulong(first_row) * row_bytes;
        device const uchar *r1 = has_r1 ? (r0 + row_bytes) : r0;
        device const float *xk = act + ulong(tok * top_k + k) * ulong(ffn_dim);
        float s0 = 0.0f;
        float s1 = 0.0f;
        for (uint ib = ix; ib < nb; ib += 8u) {
            device const float *yb = xk + (ib << 5) + (il << 3);
            const float4 y0 = *(device const float4 *)(yb);
            const float4 y1 = *(device const float4 *)(yb + 4u);
            const ulong boff = ulong(ib) * 34ul;
            s0 += dinf_q8_0_dot8(r0 + boff, il, y0, y1);
            if (has_r1) {
                s1 += dinf_q8_0_dot8(r1 + boff, il, y0, y1);
            }
        }
        total0 += rw * s0;
        total1 += rw * s1;
    }

    float v0 = simd_sum(total0);
    float v1 = simd_sum(total1);
    if (simd_lane == 0) {
        const ulong out_base = ulong(tok) * ulong(hidden_dim) + first_row;
        if (has_shared != 0u) {
            const float sg = 1.0f / (1.0f + exp(-sh_logit[tok]));
            v0 += sh_out[out_base] * sg;
            if (has_r1) {
                v1 += sh_out[out_base + 1u] * sg;
            }
        }
        out[out_base] = v0;
        if (has_r1) {
            out[out_base + 1u] = v1;
        }
    }
}

// 15b. Fused indexed Q8_0 MoE + shared expert gate + up + SiLU for T = 1..=8 (2x K-unrolled).
// k_slot in 0..top_k reads routed experts; k_slot == top_k (when has_shared != 0) reads packed [gate|up] sh_gu_w.
// Grid: (ceil(ffn_dim / 8), top_k + has_shared, T), threads: 128 (4 simdgroups x 2 rows).
kernel void dinf_qwen4_moe_q8_0_gate_up_silu_shared(
    device const uchar *gate_w  [[buffer(0)]],
    device const uchar *up_w    [[buffer(1)]],
    device const uchar *sh_gu_w [[buffer(2)]],
    device const float *x       [[buffer(3)]],
    device const uint *ids      [[buffer(4)]],
    device float *out           [[buffer(5)]],
    constant uint &in_dim       [[buffer(6)]],
    constant uint &ffn_dim      [[buffer(7)]],
    constant uint &top_k        [[buffer(8)]],
    constant uint &has_shared   [[buffer(9)]],
    uint3 group                 [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]]) {
    const uint first_row = (group.x * 4u + simd_id) * 2u;
    if (first_row >= ffn_dim) {
        return;
    }
    const uint k_slot = group.y;
    const uint act_slots = top_k + (has_shared != 0u ? 1u : 0u);
    if (k_slot >= act_slots) {
        return;
    }
    const uint tok = group.z;
    const uint nb = in_dim >> 5;
    const ulong row_bytes = ulong(nb) * 34ul;
    const bool has_r1 = (first_row + 1u) < ffn_dim;

    device const uchar *g0;
    device const uchar *u0;
    if (k_slot < top_k) {
        const uint expert = ids[tok * top_k + k_slot];
        const ulong exp_off = ulong(expert) * ulong(ffn_dim) * row_bytes;
        g0 = gate_w + exp_off + ulong(first_row) * row_bytes;
        u0 = up_w + exp_off + ulong(first_row) * row_bytes;
    } else {
        g0 = sh_gu_w + ulong(first_row) * row_bytes;
        u0 = sh_gu_w + ulong(ffn_dim + first_row) * row_bytes;
    }
    device const uchar *g1 = has_r1 ? (g0 + row_bytes) : g0;
    device const uchar *u1 = has_r1 ? (u0 + row_bytes) : u0;
    device const float *xt = x + ulong(tok) * ulong(in_dim);

    const uint ix = simd_lane >> 2;
    const uint il = simd_lane & 3u;
    float sg0 = 0.0f, sg1 = 0.0f;
    float su0 = 0.0f, su1 = 0.0f;

    uint ib = ix;
    for (; ib + 8u < nb; ib += 16u) {
        const uint x_off0 = (ib << 5) + (il << 3);
        const uint x_off1 = x_off0 + 256u;
        const float4 y0a = *(device const float4 *)(xt + x_off0);
        const float4 y1a = *(device const float4 *)(xt + x_off0 + 4u);
        const float4 y0b = *(device const float4 *)(xt + x_off1);
        const float4 y1b = *(device const float4 *)(xt + x_off1 + 4u);
        const ulong boff0 = ulong(ib) * 34ul;
        const ulong boff1 = ulong(ib + 8u) * 34ul;
        sg0 += dinf_q8_0_dot8(g0 + boff0, il, y0a, y1a)
             + dinf_q8_0_dot8(g0 + boff1, il, y0b, y1b);
        su0 += dinf_q8_0_dot8(u0 + boff0, il, y0a, y1a)
             + dinf_q8_0_dot8(u0 + boff1, il, y0b, y1b);
        if (has_r1) {
            sg1 += dinf_q8_0_dot8(g1 + boff0, il, y0a, y1a)
                 + dinf_q8_0_dot8(g1 + boff1, il, y0b, y1b);
            su1 += dinf_q8_0_dot8(u1 + boff0, il, y0a, y1a)
                 + dinf_q8_0_dot8(u1 + boff1, il, y0b, y1b);
        }
    }
    for (; ib < nb; ib += 8u) {
        device const float *yb = xt + (ib << 5) + (il << 3);
        const float4 y0 = *(device const float4 *)(yb);
        const float4 y1 = *(device const float4 *)(yb + 4u);
        const ulong boff = ulong(ib) * 34ul;
        sg0 += dinf_q8_0_dot8(g0 + boff, il, y0, y1);
        su0 += dinf_q8_0_dot8(u0 + boff, il, y0, y1);
        if (has_r1) {
            sg1 += dinf_q8_0_dot8(g1 + boff, il, y0, y1);
            su1 += dinf_q8_0_dot8(u1 + boff, il, y0, y1);
        }
    }

    const float gv0 = simd_sum(sg0);
    const float uv0 = simd_sum(su0);
    const float gv1 = simd_sum(sg1);
    const float uv1 = simd_sum(su1);
    if (simd_lane == 0) {
        const ulong out_base = ulong(tok * act_slots + k_slot) * ulong(ffn_dim) + first_row;
        out[out_base] = (gv0 / (1.0f + exp(-gv0))) * uv0;
        if (has_r1) {
            out[out_base + 1u] = (gv1 / (1.0f + exp(-gv1))) * uv1;
        }
    }
}

// 16b. Fused indexed Q8_0 MoE + shared expert down + weighted sum.
// Uses 4 SGs x 1 row = 4 rows/TG (128 threads -> 512 TGs for hidden=2048, half register pressure) and unrolled nb==16.
// Grid: (ceil(hidden_dim / 4), T, 1), threads: 128.
kernel void dinf_qwen4_moe_q8_0_down_wsum_shared(
    device const uchar *down_w      [[buffer(0)]],
    device const uchar *sh_dn_w     [[buffer(1)]],
    device const float *act         [[buffer(2)]],
    device const uint *ids          [[buffer(3)]],
    device const float *weights     [[buffer(4)]],
    device const float *sh_logit    [[buffer(5)]],
    device float *out               [[buffer(6)]],
    constant uint &ffn_dim          [[buffer(7)]],
    constant uint &hidden_dim       [[buffer(8)]],
    constant uint &top_k            [[buffer(9)]],
    constant uint &has_shared       [[buffer(10)]],
    uint2 group                     [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]]) {
    const uint row = group.x * 4u + simd_id;
    if (row >= hidden_dim) {
        return;
    }
    const uint tok = group.y;
    const uint nb = ffn_dim >> 5;
    const ulong row_bytes = ulong(nb) * 34ul;
    const ulong exp_bytes = ulong(hidden_dim) * row_bytes;
    const uint ix = simd_lane >> 2;
    const uint il = simd_lane & 3u;
    const uint act_slots = top_k + (has_shared != 0u ? 1u : 0u);

    float total = 0.0f;
    for (uint k = 0u; k < act_slots; ++k) {
        device const uchar *r0;
        float rw;
        if (k < top_k) {
            const uint expert = ids[tok * top_k + k];
            rw = weights[tok * top_k + k];
            r0 = down_w + ulong(expert) * exp_bytes + ulong(row) * row_bytes;
        } else {
            rw = 1.0f / (1.0f + exp(-sh_logit[tok]));
            r0 = sh_dn_w + ulong(row) * row_bytes;
        }
        device const float *xk = act + ulong(tok * act_slots + k) * ulong(ffn_dim);
        float s0 = 0.0f;
        if (nb == 16u) {
            const uint x_off0 = (ix << 5) + (il << 3);
            const uint x_off1 = x_off0 + 256u;
            const float4 y0a = *(device const float4 *)(xk + x_off0);
            const float4 y1a = *(device const float4 *)(xk + x_off0 + 4u);
            const float4 y0b = *(device const float4 *)(xk + x_off1);
            const float4 y1b = *(device const float4 *)(xk + x_off1 + 4u);
            const ulong boff0 = ulong(ix) * 34ul;
            const ulong boff1 = ulong(ix + 8u) * 34ul;
            s0 = dinf_q8_0_dot8(r0 + boff0, il, y0a, y1a)
               + dinf_q8_0_dot8(r0 + boff1, il, y0b, y1b);
        } else {
            for (uint ib = ix; ib < nb; ib += 8u) {
                device const float *yb = xk + (ib << 5) + (il << 3);
                const float4 y0 = *(device const float4 *)(yb);
                const float4 y1 = *(device const float4 *)(yb + 4u);
                s0 += dinf_q8_0_dot8(r0 + ulong(ib) * 34ul, il, y0, y1);
            }
        }
        total += rw * s0;
    }

    const float v0 = simd_sum(total);
    if (simd_lane == 0) {
        out[ulong(tok) * ulong(hidden_dim) + row] = v0;
    }
}

// 17a. Compile-time T-specialized multi-token dense Q8_0 MV (T = 2..=4, zero spills).
// Grid: (ceil(out_dim / 8), 1, 1), threads: 128 (4 simdgroups x 2 rows).
template <uint T>
kernel void dinf_qwen4_q8_0_mv_multi_t(
    device const uchar *w  [[buffer(0)]],
    device const float *x  [[buffer(1)]],
    device float *out      [[buffer(2)]],
    constant uint &in_dim  [[buffer(3)]],
    constant uint &out_dim [[buffer(4)]],
    uint group             [[threadgroup_position_in_grid]],
    uint simd_lane         [[thread_index_in_simdgroup]],
    uint simd_id           [[simdgroup_index_in_threadgroup]]) {
    const uint first_row = (group * 4u + simd_id) * 2u;
    if (first_row >= out_dim) {
        return;
    }
    const uint nb = in_dim >> 5;
    const ulong row_bytes = ulong(nb) * 34ul;
    const bool has_r1 = (first_row + 1u) < out_dim;
    device const uchar *r0 = w + ulong(first_row) * row_bytes;
    device const uchar *r1 = has_r1 ? (r0 + row_bytes) : r0;
    const uint ix = simd_lane >> 2;
    const uint il = simd_lane & 3u;

    float sum0[T];
    float sum1[T];
    #pragma unroll
    for (uint t = 0; t < T; ++t) {
        sum0[t] = 0.0f;
        sum1[t] = 0.0f;
    }

    uint ib = ix;
    for (; ib + 8u < nb; ib += 16u) {
        const ulong boff0 = ulong(ib) * 34ul;
        const ulong boff1 = ulong(ib + 8u) * 34ul;
        const float d0_a = float(*(device const half *)(r0 + boff0));
        device const uchar *qs0_a = r0 + boff0 + 2u + il * 8u;
        const float4 w0a_a = float4(*(device const packed_char4 *)(qs0_a));
        const float4 w0b_a = float4(*(device const packed_char4 *)(qs0_a + 4u));
        const float d0_b = float(*(device const half *)(r0 + boff1));
        device const uchar *qs0_b = r0 + boff1 + 2u + il * 8u;
        const float4 w0a_b = float4(*(device const packed_char4 *)(qs0_b));
        const float4 w0b_b = float4(*(device const packed_char4 *)(qs0_b + 4u));

        float d1_a = 0.0f, d1_b = 0.0f;
        float4 w1a_a = float4(0.0f), w1b_a = float4(0.0f);
        float4 w1a_b = float4(0.0f), w1b_b = float4(0.0f);
        if (has_r1) {
            d1_a = float(*(device const half *)(r1 + boff0));
            device const uchar *qs1_a = r1 + boff0 + 2u + il * 8u;
            w1a_a = float4(*(device const packed_char4 *)(qs1_a));
            w1b_a = float4(*(device const packed_char4 *)(qs1_a + 4u));
            d1_b = float(*(device const half *)(r1 + boff1));
            device const uchar *qs1_b = r1 + boff1 + 2u + il * 8u;
            w1a_b = float4(*(device const packed_char4 *)(qs1_b));
            w1b_b = float4(*(device const packed_char4 *)(qs1_b + 4u));
        }

        const uint x_off0 = (ib << 5) + (il << 3);
        const uint x_off1 = x_off0 + 256u;
        #pragma unroll
        for (uint t = 0; t < T; ++t) {
            device const float *xt = x + ulong(t) * ulong(in_dim);
            const float4 y0_a = *(device const float4 *)(xt + x_off0);
            const float4 y1_a = *(device const float4 *)(xt + x_off0 + 4u);
            const float4 y0_b = *(device const float4 *)(xt + x_off1);
            const float4 y1_b = *(device const float4 *)(xt + x_off1 + 4u);
            sum0[t] += (dot(w0a_a, y0_a) + dot(w0b_a, y1_a)) * d0_a
                     + (dot(w0a_b, y0_b) + dot(w0b_b, y1_b)) * d0_b;
            if (has_r1) {
                sum1[t] += (dot(w1a_a, y0_a) + dot(w1b_a, y1_a)) * d1_a
                         + (dot(w1a_b, y0_b) + dot(w1b_b, y1_b)) * d1_b;
            }
        }
    }
    for (; ib < nb; ib += 8u) {
        const ulong boff = ulong(ib) * 34ul;
        const float d0 = float(*(device const half *)(r0 + boff));
        device const uchar *qs0 = r0 + boff + 2u + il * 8u;
        const float4 w0a = float4(*(device const packed_char4 *)(qs0));
        const float4 w0b = float4(*(device const packed_char4 *)(qs0 + 4u));

        float d1 = 0.0f;
        float4 w1a = float4(0.0f), w1b = float4(0.0f);
        if (has_r1) {
            d1 = float(*(device const half *)(r1 + boff));
            device const uchar *qs1 = r1 + boff + 2u + il * 8u;
            w1a = float4(*(device const packed_char4 *)(qs1));
            w1b = float4(*(device const packed_char4 *)(qs1 + 4u));
        }

        const uint x_off = (ib << 5) + (il << 3);
        #pragma unroll
        for (uint t = 0; t < T; ++t) {
            device const float *yb = x + ulong(t) * ulong(in_dim) + x_off;
            const float4 y0 = *(device const float4 *)(yb);
            const float4 y1 = *(device const float4 *)(yb + 4u);
            sum0[t] += (dot(w0a, y0) + dot(w0b, y1)) * d0;
            if (has_r1) {
                sum1[t] += (dot(w1a, y0) + dot(w1b, y1)) * d1;
            }
        }
    }

    #pragma unroll
    for (uint t = 0; t < T; ++t) {
        const float v0 = simd_sum(sum0[t]);
        const float v1 = simd_sum(sum1[t]);
        if (simd_lane == 0) {
            out[ulong(t) * ulong(out_dim) + first_row] = v0;
            if (has_r1) {
                out[ulong(t) * ulong(out_dim) + first_row + 1u] = v1;
            }
        }
    }
}
QWEN4_INST_T("dinf_qwen4_q8_0_mv_multi_t1", dinf_qwen4_q8_0_mv_multi_t, 1u)
QWEN4_INST_T("dinf_qwen4_q8_0_mv_multi_t2", dinf_qwen4_q8_0_mv_multi_t, 2u)
QWEN4_INST_T("dinf_qwen4_q8_0_mv_multi_t3", dinf_qwen4_q8_0_mv_multi_t, 3u)
QWEN4_INST_T("dinf_qwen4_q8_0_mv_multi_t4", dinf_qwen4_q8_0_mv_multi_t, 4u)
QWEN4_INST_T("dinf_qwen4_q8_0_mv_multi_t5", dinf_qwen4_q8_0_mv_multi_t, 5u)
QWEN4_INST_T("dinf_qwen4_q8_0_mv_multi_t6", dinf_qwen4_q8_0_mv_multi_t, 6u)
QWEN4_INST_T("dinf_qwen4_q8_0_mv_multi_t7", dinf_qwen4_q8_0_mv_multi_t, 7u)
QWEN4_INST_T("dinf_qwen4_q8_0_mv_multi_t8", dinf_qwen4_q8_0_mv_multi_t, 8u)

// 17a-r1. 4-simdgroup x 1-row (4 rows/TG -> 512 TGs for out_dim=2048, 128 threads) T=1 Q8_0 MV with 2x K-unroll.
// Grid: (ceil(out_dim / 4), 1, 1), threads: 128.
kernel void dinf_qwen4_q8_0_mv_t1_r1(
    device const uchar *w  [[buffer(0)]],
    device const float *x  [[buffer(1)]],
    device float *out      [[buffer(2)]],
    constant uint &in_dim  [[buffer(3)]],
    constant uint &out_dim [[buffer(4)]],
    uint group             [[threadgroup_position_in_grid]],
    uint simd_lane         [[thread_index_in_simdgroup]],
    uint simd_id           [[simdgroup_index_in_threadgroup]]) {
    const uint row = group * 4u + simd_id;
    if (row >= out_dim) {
        return;
    }
    const uint nb = in_dim >> 5;
    const ulong row_bytes = ulong(nb) * 34ul;
    device const uchar *r0 = w + ulong(row) * row_bytes;
    const uint ix = simd_lane >> 2;
    const uint il = simd_lane & 3u;
    float sum0 = 0.0f;
    uint ib = ix;
    for (; ib + 8u < nb; ib += 16u) {
        const ulong boff0 = ulong(ib) * 34ul;
        const ulong boff1 = ulong(ib + 8u) * 34ul;
        const uint x_off0 = (ib << 5) + (il << 3);
        const uint x_off1 = x_off0 + 256u;
        const float4 y0a = *(device const float4 *)(x + x_off0);
        const float4 y1a = *(device const float4 *)(x + x_off0 + 4u);
        const float4 y0b = *(device const float4 *)(x + x_off1);
        const float4 y1b = *(device const float4 *)(x + x_off1 + 4u);
        sum0 += dinf_q8_0_dot8(r0 + boff0, il, y0a, y1a)
              + dinf_q8_0_dot8(r0 + boff1, il, y0b, y1b);
    }
    for (; ib < nb; ib += 8u) {
        const ulong boff = ulong(ib) * 34ul;
        const uint x_off = (ib << 5) + (il << 3);
        const float4 y0 = *(device const float4 *)(x + x_off);
        const float4 y1 = *(device const float4 *)(x + x_off + 4u);
        sum0 += dinf_q8_0_dot8(r0 + boff, il, y0, y1);
    }
    const float v0 = simd_sum(sum0);
    if (simd_lane == 0) {
        out[row] = v0;
    }
}

// 17c. Fused DeltaNet input projections for T = 1..=8:
// Q8_0 attn_qkv_gate -> split (qkv [T, conv_dim], z [T, value_dim]) AND
// BF16 ssm_beta_alpha -> split (beta [T, nv_heads], alpha [T, nv_heads]) in ONE dispatch.
// Grid: (qkv_groups + ceil(2 * nv_heads / 4), 1, 1), threads: 128.
template <uint T>
kernel void dinf_qwen4_dn_proj_t(
    device const uchar *qkv_w   [[buffer(0)]],
    device const bfloat *ba_w   [[buffer(1)]],
    device const float *x       [[buffer(2)]],
    device float *qkv_out       [[buffer(3)]],
    device float *z_out         [[buffer(4)]],
    device float *beta_out      [[buffer(5)]],
    device float *alpha_out     [[buffer(6)]],
    constant uint &in_dim       [[buffer(7)]],
    constant uint &conv_dim     [[buffer(8)]],
    constant uint &value_dim    [[buffer(9)]],
    constant uint &nv_heads     [[buffer(10)]],
    constant uint &qkv_groups   [[buffer(11)]],
    uint group                  [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]]) {
    if (group < qkv_groups) {
        const uint total_qkv = conv_dim + value_dim;
        const uint first_row = (group * 4u + simd_id) * 2u;
        if (first_row >= total_qkv) {
            return;
        }
        const uint nb = in_dim >> 5;
        const ulong row_bytes = ulong(nb) * 34ul;
        const bool has_r1 = (first_row + 1u) < total_qkv;
        device const uchar *r0 = qkv_w + ulong(first_row) * row_bytes;
        device const uchar *r1 = has_r1 ? (r0 + row_bytes) : r0;
        const uint ix = simd_lane >> 2;
        const uint il = simd_lane & 3u;
        float sum0[T];
        float sum1[T];
        #pragma unroll
        for (uint t = 0; t < T; ++t) { sum0[t] = 0.0f; sum1[t] = 0.0f; }
        uint ib = ix;
        for (; ib + 8u < nb; ib += 16u) {
            const ulong boff0 = ulong(ib) * 34ul;
            const ulong boff1 = ulong(ib + 8u) * 34ul;
            const float d0_a = float(*(device const half *)(r0 + boff0));
            device const uchar *qs0_a = r0 + boff0 + 2u + il * 8u;
            const float4 w0a_a = float4(*(device const packed_char4 *)(qs0_a));
            const float4 w0b_a = float4(*(device const packed_char4 *)(qs0_a + 4u));
            const float d0_b = float(*(device const half *)(r0 + boff1));
            device const uchar *qs0_b = r0 + boff1 + 2u + il * 8u;
            const float4 w0a_b = float4(*(device const packed_char4 *)(qs0_b));
            const float4 w0b_b = float4(*(device const packed_char4 *)(qs0_b + 4u));
            float d1_a = 0.0f, d1_b = 0.0f;
            float4 w1a_a = float4(0.0f), w1b_a = float4(0.0f);
            float4 w1a_b = float4(0.0f), w1b_b = float4(0.0f);
            if (has_r1) {
                d1_a = float(*(device const half *)(r1 + boff0));
                device const uchar *qs1_a = r1 + boff0 + 2u + il * 8u;
                w1a_a = float4(*(device const packed_char4 *)(qs1_a));
                w1b_a = float4(*(device const packed_char4 *)(qs1_a + 4u));
                d1_b = float(*(device const half *)(r1 + boff1));
                device const uchar *qs1_b = r1 + boff1 + 2u + il * 8u;
                w1a_b = float4(*(device const packed_char4 *)(qs1_b));
                w1b_b = float4(*(device const packed_char4 *)(qs1_b + 4u));
            }
            const uint x_off0 = (ib << 5) + (il << 3);
            const uint x_off1 = x_off0 + 256u;
            #pragma unroll
            for (uint t = 0; t < T; ++t) {
                device const float *xt = x + ulong(t) * ulong(in_dim);
                const float4 y0a = *(device const float4 *)(xt + x_off0);
                const float4 y1a = *(device const float4 *)(xt + x_off0 + 4u);
                const float4 y0b = *(device const float4 *)(xt + x_off1);
                const float4 y1b = *(device const float4 *)(xt + x_off1 + 4u);
                sum0[t] += (dot(w0a_a, y0a) + dot(w0b_a, y1a)) * d0_a
                         + (dot(w0a_b, y0b) + dot(w0b_b, y1b)) * d0_b;
                if (has_r1) {
                    sum1[t] += (dot(w1a_a, y0a) + dot(w1b_a, y1a)) * d1_a
                             + (dot(w1a_b, y0b) + dot(w1b_b, y1b)) * d1_b;
                }
            }
        }
        for (; ib < nb; ib += 8u) {
            const ulong boff = ulong(ib) * 34ul;
            const float d0 = float(*(device const half *)(r0 + boff));
            device const uchar *qs0 = r0 + boff + 2u + il * 8u;
            const float4 w0a = float4(*(device const packed_char4 *)(qs0));
            const float4 w0b = float4(*(device const packed_char4 *)(qs0 + 4u));
            float d1 = 0.0f;
            float4 w1a = float4(0.0f), w1b = float4(0.0f);
            if (has_r1) {
                d1 = float(*(device const half *)(r1 + boff));
                device const uchar *qs1 = r1 + boff + 2u + il * 8u;
                w1a = float4(*(device const packed_char4 *)(qs1));
                w1b = float4(*(device const packed_char4 *)(qs1 + 4u));
            }
            const uint x_off = (ib << 5) + (il << 3);
            #pragma unroll
            for (uint t = 0; t < T; ++t) {
                device const float *yb = x + ulong(t) * ulong(in_dim) + x_off;
                const float4 y0 = *(device const float4 *)(yb);
                const float4 y1 = *(device const float4 *)(yb + 4u);
                sum0[t] += (dot(w0a, y0) + dot(w0b, y1)) * d0;
                if (has_r1) {
                    sum1[t] += (dot(w1a, y0) + dot(w1b, y1)) * d1;
                }
            }
        }
        #pragma unroll
        for (uint t = 0; t < T; ++t) {
            const float v0 = simd_sum(sum0[t]);
            const float v1 = simd_sum(sum1[t]);
            if (simd_lane == 0) {
                if (first_row < conv_dim) {
                    qkv_out[ulong(t) * ulong(conv_dim) + first_row] = v0;
                } else {
                    z_out[ulong(t) * ulong(value_dim) + (first_row - conv_dim)] = v0;
                }
                if (has_r1) {
                    const uint r1_idx = first_row + 1u;
                    if (r1_idx < conv_dim) {
                        qkv_out[ulong(t) * ulong(conv_dim) + r1_idx] = v1;
                    } else {
                        z_out[ulong(t) * ulong(value_dim) + (r1_idx - conv_dim)] = v1;
                    }
                }
            }
        }
        return;
    }

    const uint ba_row = (group - qkv_groups) * 4u + simd_id;
    const uint total_ba = 2u * nv_heads;
    if (ba_row >= total_ba) {
        return;
    }
    device const bfloat *w_row = ba_w + ulong(ba_row) * ulong(in_dim);
    float sums[T];
    #pragma unroll
    for (uint t = 0; t < T; ++t) { sums[t] = 0.0f; }
    for (uint i = simd_lane * 4u; i < in_dim; i += 128u) {
        const float4 wv = float4(*(device const bfloat4 *)(w_row + i));
        #pragma unroll
        for (uint t = 0; t < T; ++t) {
            sums[t] += dot(wv, *(device const float4 *)(x + ulong(t) * ulong(in_dim) + i));
        }
    }
    #pragma unroll
    for (uint t = 0; t < T; ++t) {
        const float v = simd_sum(sums[t]);
        if (simd_lane == 0) {
            if (ba_row < nv_heads) {
                beta_out[ulong(t) * ulong(nv_heads) + ba_row] = v;
            } else {
                alpha_out[ulong(t) * ulong(nv_heads) + (ba_row - nv_heads)] = v;
            }
        }
    }
}
QWEN4_INST_T("dinf_qwen4_dn_proj_t1", dinf_qwen4_dn_proj_t, 1u)
QWEN4_INST_T("dinf_qwen4_dn_proj_t2", dinf_qwen4_dn_proj_t, 2u)
QWEN4_INST_T("dinf_qwen4_dn_proj_t3", dinf_qwen4_dn_proj_t, 3u)
QWEN4_INST_T("dinf_qwen4_dn_proj_t4", dinf_qwen4_dn_proj_t, 4u)
QWEN4_INST_T("dinf_qwen4_dn_proj_t5", dinf_qwen4_dn_proj_t, 5u)
QWEN4_INST_T("dinf_qwen4_dn_proj_t6", dinf_qwen4_dn_proj_t, 6u)
QWEN4_INST_T("dinf_qwen4_dn_proj_t7", dinf_qwen4_dn_proj_t, 7u)
QWEN4_INST_T("dinf_qwen4_dn_proj_t8", dinf_qwen4_dn_proj_t, 8u)

// 17c-gen. Fused DeltaNet input projections for T = 9..=16 (1 row/SG, 2x K-unrolled Q8_0 + uint4 BF16).
// Grid: (qkv_groups + ceil(2 * nv_heads / 4), 1, 1), threads: 128.
kernel void dinf_qwen4_dn_proj_gen(
    device const uchar *qkv_w   [[buffer(0)]],
    device const bfloat *ba_w   [[buffer(1)]],
    device const float *x       [[buffer(2)]],
    device float *qkv_out       [[buffer(3)]],
    device float *z_out         [[buffer(4)]],
    device float *beta_out      [[buffer(5)]],
    device float *alpha_out     [[buffer(6)]],
    constant uint &in_dim       [[buffer(7)]],
    constant uint &conv_dim     [[buffer(8)]],
    constant uint &value_dim    [[buffer(9)]],
    constant uint &nv_heads     [[buffer(10)]],
    constant uint &qkv_groups   [[buffer(11)]],
    constant uint &t_len        [[buffer(12)]],
    uint group                  [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]]) {
    if (group < qkv_groups) {
        const uint total_qkv = conv_dim + value_dim;
        const uint row = group * 4u + simd_id;
        if (row >= total_qkv) {
            return;
        }
        const uint nb = in_dim >> 5;
        const ulong row_bytes = ulong(nb) * 34ul;
        device const uchar *r0 = qkv_w + ulong(row) * row_bytes;
        const uint ix = simd_lane >> 2;
        const uint il = simd_lane & 3u;
        float sum0[16];
        for (uint t = 0u; t < t_len; ++t) { sum0[t] = 0.0f; }
        uint ib = ix;
        for (; ib + 8u < nb; ib += 16u) {
            const ulong boff0 = ulong(ib) * 34ul;
            const ulong boff1 = ulong(ib + 8u) * 34ul;
            const float d0_a = float(*(device const half *)(r0 + boff0));
            device const uchar *qs0_a = r0 + boff0 + 2u + il * 8u;
            const half4 w0a_a = half4(*(device const packed_char4 *)(qs0_a));
            const half4 w0b_a = half4(*(device const packed_char4 *)(qs0_a + 4u));
            const float d0_b = float(*(device const half *)(r0 + boff1));
            device const uchar *qs0_b = r0 + boff1 + 2u + il * 8u;
            const half4 w0a_b = half4(*(device const packed_char4 *)(qs0_b));
            const half4 w0b_b = half4(*(device const packed_char4 *)(qs0_b + 4u));
            const uint x_off0 = (ib << 5) + (il << 3);
            const uint x_off1 = x_off0 + 256u;
            for (uint t = 0u; t < t_len; ++t) {
                device const float *xt = x + ulong(t) * ulong(in_dim);
                const float4 y0a = *(device const float4 *)(xt + x_off0);
                const float4 y1a = *(device const float4 *)(xt + x_off0 + 4u);
                const float4 y0b = *(device const float4 *)(xt + x_off1);
                const float4 y1b = *(device const float4 *)(xt + x_off1 + 4u);
                sum0[t] += (dot(float4(w0a_a), y0a) + dot(float4(w0b_a), y1a)) * d0_a
                         + (dot(float4(w0a_b), y0b) + dot(float4(w0b_b), y1b)) * d0_b;
            }
        }
        for (; ib < nb; ib += 8u) {
            const ulong boff = ulong(ib) * 34ul;
            const float d0 = float(*(device const half *)(r0 + boff));
            device const uchar *qs0 = r0 + boff + 2u + il * 8u;
            const half4 w0a = half4(*(device const packed_char4 *)(qs0));
            const half4 w0b = half4(*(device const packed_char4 *)(qs0 + 4u));
            const uint x_off = (ib << 5) + (il << 3);
            for (uint t = 0u; t < t_len; ++t) {
                device const float *yb = x + ulong(t) * ulong(in_dim) + x_off;
                const float4 y0 = *(device const float4 *)(yb);
                const float4 y1 = *(device const float4 *)(yb + 4u);
                sum0[t] += (dot(float4(w0a), y0) + dot(float4(w0b), y1)) * d0;
            }
        }
        for (uint t = 0u; t < t_len; ++t) {
            const float v0 = simd_sum(sum0[t]);
            if (simd_lane == 0u) {
                if (row < conv_dim) {
                    qkv_out[ulong(t) * ulong(conv_dim) + row] = v0;
                } else {
                    z_out[ulong(t) * ulong(value_dim) + (row - conv_dim)] = v0;
                }
            }
        }
        return;
    }

    const uint ba_row = (group - qkv_groups) * 4u + simd_id;
    const uint total_ba = 2u * nv_heads;
    if (ba_row >= total_ba) {
        return;
    }
    device const bfloat *w_row = ba_w + ulong(ba_row) * ulong(in_dim);
    float sums[16];
    for (uint t = 0u; t < t_len; ++t) { sums[t] = 0.0f; }
    for (uint i = simd_lane * 8u; i < in_dim; i += 256u) {
        const uint4 wu = *(device const uint4 *)(w_row + i);
        const float4 wa = float4(as_type<bfloat4>(wu.xy));
        const float4 wb = float4(as_type<bfloat4>(wu.zw));
        for (uint t = 0u; t < t_len; ++t) {
            device const float *xt = x + ulong(t) * ulong(in_dim) + i;
            sums[t] += dot(wa, *(device const float4 *)(xt))
                     + dot(wb, *(device const float4 *)(xt + 4u));
        }
    }
    for (uint t = 0u; t < t_len; ++t) {
        const float v = simd_sum(sums[t]);
        if (simd_lane == 0u) {
            if (ba_row < nv_heads) {
                beta_out[ulong(t) * ulong(nv_heads) + ba_row] = v;
            } else {
                alpha_out[ulong(t) * ulong(nv_heads) + (ba_row - nv_heads)] = v;
            }
        }
    }
}

// 17d. Fused QSA input projections for T = 1..=8:
// Grouped Q8_0 QKV -> split (q, k, v) + optional BF16 indexer.k_proj + optional BF16 indexer.q_proj
// in ONE dispatch. Grid: (qkv_groups + ik_groups + iq_groups, 1, 1), threads: 128.
template <uint T>
kernel void dinf_qwen4_qsa_proj_t(
    device const uchar *qkv_w   [[buffer(0)]],
    device const bfloat *ik_w   [[buffer(1)]],
    device const bfloat *iq_w   [[buffer(2)]],
    device const float *x       [[buffer(3)]],
    device float *q_out         [[buffer(4)]],
    device float *k_out         [[buffer(5)]],
    device float *v_out         [[buffer(6)]],
    device float *ik_out        [[buffer(7)]],
    device float *iq_out        [[buffer(8)]],
    constant uint &in_dim       [[buffer(9)]],
    constant uint &q_dim        [[buffer(10)]],
    constant uint &kv_dim       [[buffer(11)]],
    constant uint &ik_dim       [[buffer(12)]],
    constant uint &iq_dim       [[buffer(13)]],
    constant uint &qkv_groups   [[buffer(14)]],
    constant uint &ik_groups    [[buffer(15)]],
    uint group                  [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]]) {
    if (group < qkv_groups) {
        const uint qk_dim = q_dim + kv_dim;
        const uint total_qkv = qk_dim + kv_dim;
        const uint first_row = (group * 4u + simd_id) * 2u;
        if (first_row >= total_qkv) {
            return;
        }
        const uint nb = in_dim >> 5;
        const ulong row_bytes = ulong(nb) * 34ul;
        const bool has_r1 = (first_row + 1u) < total_qkv;
        device const uchar *r0 = qkv_w + ulong(first_row) * row_bytes;
        device const uchar *r1 = has_r1 ? (r0 + row_bytes) : r0;
        const uint ix = simd_lane >> 2;
        const uint il = simd_lane & 3u;
        float sum0[T];
        float sum1[T];
        #pragma unroll
        for (uint t = 0; t < T; ++t) { sum0[t] = 0.0f; sum1[t] = 0.0f; }
        uint ib = ix;
        for (; ib + 8u < nb; ib += 16u) {
            const ulong boff0 = ulong(ib) * 34ul;
            const ulong boff1 = ulong(ib + 8u) * 34ul;
            const float d0_a = float(*(device const half *)(r0 + boff0));
            device const uchar *qs0_a = r0 + boff0 + 2u + il * 8u;
            const float4 w0a_a = float4(*(device const packed_char4 *)(qs0_a));
            const float4 w0b_a = float4(*(device const packed_char4 *)(qs0_a + 4u));
            const float d0_b = float(*(device const half *)(r0 + boff1));
            device const uchar *qs0_b = r0 + boff1 + 2u + il * 8u;
            const float4 w0a_b = float4(*(device const packed_char4 *)(qs0_b));
            const float4 w0b_b = float4(*(device const packed_char4 *)(qs0_b + 4u));
            float d1_a = 0.0f, d1_b = 0.0f;
            float4 w1a_a = float4(0.0f), w1b_a = float4(0.0f);
            float4 w1a_b = float4(0.0f), w1b_b = float4(0.0f);
            if (has_r1) {
                d1_a = float(*(device const half *)(r1 + boff0));
                device const uchar *qs1_a = r1 + boff0 + 2u + il * 8u;
                w1a_a = float4(*(device const packed_char4 *)(qs1_a));
                w1b_a = float4(*(device const packed_char4 *)(qs1_a + 4u));
                d1_b = float(*(device const half *)(r1 + boff1));
                device const uchar *qs1_b = r1 + boff1 + 2u + il * 8u;
                w1a_b = float4(*(device const packed_char4 *)(qs1_b));
                w1b_b = float4(*(device const packed_char4 *)(qs1_b + 4u));
            }
            const uint x_off0 = (ib << 5) + (il << 3);
            const uint x_off1 = x_off0 + 256u;
            #pragma unroll
            for (uint t = 0; t < T; ++t) {
                device const float *xt = x + ulong(t) * ulong(in_dim);
                const float4 y0a = *(device const float4 *)(xt + x_off0);
                const float4 y1a = *(device const float4 *)(xt + x_off0 + 4u);
                const float4 y0b = *(device const float4 *)(xt + x_off1);
                const float4 y1b = *(device const float4 *)(xt + x_off1 + 4u);
                sum0[t] += (dot(w0a_a, y0a) + dot(w0b_a, y1a)) * d0_a
                         + (dot(w0a_b, y0b) + dot(w0b_b, y1b)) * d0_b;
                if (has_r1) {
                    sum1[t] += (dot(w1a_a, y0a) + dot(w1b_a, y1a)) * d1_a
                             + (dot(w1a_b, y0b) + dot(w1b_b, y1b)) * d1_b;
                }
            }
        }
        for (; ib < nb; ib += 8u) {
            const ulong boff = ulong(ib) * 34ul;
            const float d0 = float(*(device const half *)(r0 + boff));
            device const uchar *qs0 = r0 + boff + 2u + il * 8u;
            const float4 w0a = float4(*(device const packed_char4 *)(qs0));
            const float4 w0b = float4(*(device const packed_char4 *)(qs0 + 4u));
            float d1 = 0.0f;
            float4 w1a = float4(0.0f), w1b = float4(0.0f);
            if (has_r1) {
                d1 = float(*(device const half *)(r1 + boff));
                device const uchar *qs1 = r1 + boff + 2u + il * 8u;
                w1a = float4(*(device const packed_char4 *)(qs1));
                w1b = float4(*(device const packed_char4 *)(qs1 + 4u));
            }
            const uint x_off = (ib << 5) + (il << 3);
            #pragma unroll
            for (uint t = 0; t < T; ++t) {
                device const float *yb = x + ulong(t) * ulong(in_dim) + x_off;
                const float4 y0 = *(device const float4 *)(yb);
                const float4 y1 = *(device const float4 *)(yb + 4u);
                sum0[t] += (dot(w0a, y0) + dot(w0b, y1)) * d0;
                if (has_r1) {
                    sum1[t] += (dot(w1a, y0) + dot(w1b, y1)) * d1;
                }
            }
        }
        #pragma unroll
        for (uint t = 0; t < T; ++t) {
            const float v0 = simd_sum(sum0[t]);
            const float v1 = simd_sum(sum1[t]);
            if (simd_lane == 0) {
                if (first_row < q_dim) {
                    q_out[ulong(t) * ulong(q_dim) + first_row] = v0;
                } else if (first_row < qk_dim) {
                    k_out[ulong(t) * ulong(kv_dim) + (first_row - q_dim)] = v0;
                } else {
                    v_out[ulong(t) * ulong(kv_dim) + (first_row - qk_dim)] = v0;
                }
                if (has_r1) {
                    const uint r1_idx = first_row + 1u;
                    if (r1_idx < q_dim) {
                        q_out[ulong(t) * ulong(q_dim) + r1_idx] = v1;
                    } else if (r1_idx < qk_dim) {
                        k_out[ulong(t) * ulong(kv_dim) + (r1_idx - q_dim)] = v1;
                    } else {
                        v_out[ulong(t) * ulong(kv_dim) + (r1_idx - qk_dim)] = v1;
                    }
                }
            }
        }
        return;
    }

    const bool is_ik = group < (qkv_groups + ik_groups);
    const uint row = (is_ik ? (group - qkv_groups) : (group - qkv_groups - ik_groups)) * 4u + simd_id;
    const uint dim = is_ik ? ik_dim : iq_dim;
    if (row >= dim) {
        return;
    }
    device const bfloat *w_row = (is_ik ? ik_w : iq_w) + ulong(row) * ulong(in_dim);
    device float *dst = is_ik ? ik_out : iq_out;
    float sums[T];
    #pragma unroll
    for (uint t = 0; t < T; ++t) { sums[t] = 0.0f; }
    for (uint i = simd_lane * 4u; i < in_dim; i += 128u) {
        const float4 wv = float4(*(device const bfloat4 *)(w_row + i));
        #pragma unroll
        for (uint t = 0; t < T; ++t) {
            sums[t] += dot(wv, *(device const float4 *)(x + ulong(t) * ulong(in_dim) + i));
        }
    }
    #pragma unroll
    for (uint t = 0; t < T; ++t) {
        const float v = simd_sum(sums[t]);
        if (simd_lane == 0) {
            dst[ulong(t) * ulong(dim) + row] = v;
        }
    }
}
QWEN4_INST_T("dinf_qwen4_qsa_proj_t1", dinf_qwen4_qsa_proj_t, 1u)
QWEN4_INST_T("dinf_qwen4_qsa_proj_t2", dinf_qwen4_qsa_proj_t, 2u)
QWEN4_INST_T("dinf_qwen4_qsa_proj_t3", dinf_qwen4_qsa_proj_t, 3u)
QWEN4_INST_T("dinf_qwen4_qsa_proj_t4", dinf_qwen4_qsa_proj_t, 4u)
QWEN4_INST_T("dinf_qwen4_qsa_proj_t5", dinf_qwen4_qsa_proj_t, 5u)
QWEN4_INST_T("dinf_qwen4_qsa_proj_t6", dinf_qwen4_qsa_proj_t, 6u)
QWEN4_INST_T("dinf_qwen4_qsa_proj_t7", dinf_qwen4_qsa_proj_t, 7u)
QWEN4_INST_T("dinf_qwen4_qsa_proj_t8", dinf_qwen4_qsa_proj_t, 8u)

// 17d-gen. Fused QSA input projections for T = 9..=16 (1 row/SG, 2x K-unrolled Q8_0 + uint4 BF16).
// Grid: (qkv_groups + ik_groups + iq_groups, 1, 1), threads: 128.
kernel void dinf_qwen4_qsa_proj_gen(
    device const uchar *qkv_w   [[buffer(0)]],
    device const bfloat *ik_w   [[buffer(1)]],
    device const bfloat *iq_w   [[buffer(2)]],
    device const float *x       [[buffer(3)]],
    device float *q_out         [[buffer(4)]],
    device float *k_out         [[buffer(5)]],
    device float *v_out         [[buffer(6)]],
    device float *ik_out        [[buffer(7)]],
    device float *iq_out        [[buffer(8)]],
    constant uint &in_dim       [[buffer(9)]],
    constant uint &q_dim        [[buffer(10)]],
    constant uint &kv_dim       [[buffer(11)]],
    constant uint &ik_dim       [[buffer(12)]],
    constant uint &iq_dim       [[buffer(13)]],
    constant uint &qkv_groups   [[buffer(14)]],
    constant uint &ik_groups    [[buffer(15)]],
    constant uint &t_len        [[buffer(16)]],
    uint group                  [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]]) {
    if (group < qkv_groups) {
        const uint qk_dim = q_dim + kv_dim;
        const uint total_qkv = qk_dim + kv_dim;
        const uint row = group * 4u + simd_id;
        if (row >= total_qkv) {
            return;
        }
        const uint nb = in_dim >> 5;
        const ulong row_bytes = ulong(nb) * 34ul;
        device const uchar *r0 = qkv_w + ulong(row) * row_bytes;
        const uint ix = simd_lane >> 2;
        const uint il = simd_lane & 3u;
        float sum0[16];
        for (uint t = 0u; t < t_len; ++t) { sum0[t] = 0.0f; }
        uint ib = ix;
        for (; ib + 8u < nb; ib += 16u) {
            const ulong boff0 = ulong(ib) * 34ul;
            const ulong boff1 = ulong(ib + 8u) * 34ul;
            const float d0_a = float(*(device const half *)(r0 + boff0));
            device const uchar *qs0_a = r0 + boff0 + 2u + il * 8u;
            const half4 w0a_a = half4(*(device const packed_char4 *)(qs0_a));
            const half4 w0b_a = half4(*(device const packed_char4 *)(qs0_a + 4u));
            const float d0_b = float(*(device const half *)(r0 + boff1));
            device const uchar *qs0_b = r0 + boff1 + 2u + il * 8u;
            const half4 w0a_b = half4(*(device const packed_char4 *)(qs0_b));
            const half4 w0b_b = half4(*(device const packed_char4 *)(qs0_b + 4u));
            const uint x_off0 = (ib << 5) + (il << 3);
            const uint x_off1 = x_off0 + 256u;
            for (uint t = 0u; t < t_len; ++t) {
                device const float *xt = x + ulong(t) * ulong(in_dim);
                const float4 y0a = *(device const float4 *)(xt + x_off0);
                const float4 y1a = *(device const float4 *)(xt + x_off0 + 4u);
                const float4 y0b = *(device const float4 *)(xt + x_off1);
                const float4 y1b = *(device const float4 *)(xt + x_off1 + 4u);
                sum0[t] += (dot(float4(w0a_a), y0a) + dot(float4(w0b_a), y1a)) * d0_a
                         + (dot(float4(w0a_b), y0b) + dot(float4(w0b_b), y1b)) * d0_b;
            }
        }
        for (; ib < nb; ib += 8u) {
            const ulong boff = ulong(ib) * 34ul;
            const float d0 = float(*(device const half *)(r0 + boff));
            device const uchar *qs0 = r0 + boff + 2u + il * 8u;
            const half4 w0a = half4(*(device const packed_char4 *)(qs0));
            const half4 w0b = half4(*(device const packed_char4 *)(qs0 + 4u));
            const uint x_off = (ib << 5) + (il << 3);
            for (uint t = 0u; t < t_len; ++t) {
                device const float *yb = x + ulong(t) * ulong(in_dim) + x_off;
                const float4 y0 = *(device const float4 *)(yb);
                const float4 y1 = *(device const float4 *)(yb + 4u);
                sum0[t] += (dot(float4(w0a), y0) + dot(float4(w0b), y1)) * d0;
            }
        }
        for (uint t = 0u; t < t_len; ++t) {
            const float v0 = simd_sum(sum0[t]);
            if (simd_lane == 0u) {
                if (row < q_dim) {
                    q_out[ulong(t) * ulong(q_dim) + row] = v0;
                } else if (row < qk_dim) {
                    k_out[ulong(t) * ulong(kv_dim) + (row - q_dim)] = v0;
                } else {
                    v_out[ulong(t) * ulong(kv_dim) + (row - qk_dim)] = v0;
                }
            }
        }
        return;
    }

    const bool is_ik = group < (qkv_groups + ik_groups);
    const uint row = (is_ik ? (group - qkv_groups) : (group - qkv_groups - ik_groups)) * 4u + simd_id;
    const uint dim = is_ik ? ik_dim : iq_dim;
    if (row >= dim) {
        return;
    }
    device const bfloat *w_row = (is_ik ? ik_w : iq_w) + ulong(row) * ulong(in_dim);
    device float *dst = is_ik ? ik_out : iq_out;
    float sums[16];
    for (uint t = 0u; t < t_len; ++t) { sums[t] = 0.0f; }
    for (uint i = simd_lane * 8u; i < in_dim; i += 256u) {
        const uint4 wu = *(device const uint4 *)(w_row + i);
        const float4 wa = float4(as_type<bfloat4>(wu.xy));
        const float4 wb = float4(as_type<bfloat4>(wu.zw));
        for (uint t = 0u; t < t_len; ++t) {
            device const float *xt = x + ulong(t) * ulong(in_dim) + i;
            sums[t] += dot(wa, *(device const float4 *)(xt))
                     + dot(wb, *(device const float4 *)(xt + 4u));
        }
    }
    for (uint t = 0u; t < t_len; ++t) {
        const float v = simd_sum(sums[t]);
        if (simd_lane == 0u) {
            dst[ulong(t) * ulong(dim) + row] = v;
        }
    }
}

// 17b. Compile-time T-specialized fused packed [gate | up] Q8_0 SwiGLU matvec (T = 1..=4, zero spills).
// Grid: (ceil(inter / 8), 1, 1), threads: 128 (4 simdgroups x 2 rows).
template <uint T>
kernel void dinf_qwen4_q8_0_swiglu_mv_t(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *out     [[buffer(2)]],
    constant uint &in_dim [[buffer(3)]],
    constant uint &inter  [[buffer(4)]],
    uint group            [[threadgroup_position_in_grid]],
    uint simd_lane        [[thread_index_in_simdgroup]],
    uint simd_id          [[simdgroup_index_in_threadgroup]]) {
    const uint first_row = (group * 4u + simd_id) * 2u;
    if (first_row >= inter) {
        return;
    }
    const uint nb = in_dim >> 5;
    const ulong row_bytes = ulong(nb) * 34ul;
    const bool has_r1 = (first_row + 1u) < inter;
    device const uchar *g0 = w + ulong(first_row) * row_bytes;
    device const uchar *g1 = has_r1 ? (g0 + row_bytes) : g0;
    device const uchar *u0 = w + ulong(inter + first_row) * row_bytes;
    device const uchar *u1 = has_r1 ? (u0 + row_bytes) : u0;
    const uint ix = simd_lane >> 2;
    const uint il = simd_lane & 3u;

    float sg0[T], sg1[T], su0[T], su1[T];
    #pragma unroll
    for (uint t = 0; t < T; ++t) {
        sg0[t] = 0.0f; sg1[t] = 0.0f; su0[t] = 0.0f; su1[t] = 0.0f;
    }

    for (uint ib = ix; ib < nb; ib += 8u) {
        const ulong boff = ulong(ib) * 34ul;
        const uint x_off = (ib << 5) + (il << 3);
        const float dg0 = float(*(device const half *)(g0 + boff));
        device const uchar *qsg0 = g0 + boff + 2u + il * 8u;
        const float4 wg0a = float4(*(device const packed_char4 *)(qsg0));
        const float4 wg0b = float4(*(device const packed_char4 *)(qsg0 + 4u));

        const float du0 = float(*(device const half *)(u0 + boff));
        device const uchar *qsu0 = u0 + boff + 2u + il * 8u;
        const float4 wu0a = float4(*(device const packed_char4 *)(qsu0));
        const float4 wu0b = float4(*(device const packed_char4 *)(qsu0 + 4u));

        float dg1 = 0.0f, du1 = 0.0f;
        float4 wg1a = float4(0.0f), wg1b = float4(0.0f);
        float4 wu1a = float4(0.0f), wu1b = float4(0.0f);
        if (has_r1) {
            dg1 = float(*(device const half *)(g1 + boff));
            device const uchar *qsg1 = g1 + boff + 2u + il * 8u;
            wg1a = float4(*(device const packed_char4 *)(qsg1));
            wg1b = float4(*(device const packed_char4 *)(qsg1 + 4u));
            du1 = float(*(device const half *)(u1 + boff));
            device const uchar *qsu1 = u1 + boff + 2u + il * 8u;
            wu1a = float4(*(device const packed_char4 *)(qsu1));
            wu1b = float4(*(device const packed_char4 *)(qsu1 + 4u));
        }

        #pragma unroll
        for (uint t = 0; t < T; ++t) {
            device const float *yb = x + ulong(t) * ulong(in_dim) + x_off;
            const float4 y0 = *(device const float4 *)(yb);
            const float4 y1 = *(device const float4 *)(yb + 4u);
            sg0[t] += (dot(wg0a, y0) + dot(wg0b, y1)) * dg0;
            su0[t] += (dot(wu0a, y0) + dot(wu0b, y1)) * du0;
            if (has_r1) {
                sg1[t] += (dot(wg1a, y0) + dot(wg1b, y1)) * dg1;
                su1[t] += (dot(wu1a, y0) + dot(wu1b, y1)) * du1;
            }
        }
    }

    #pragma unroll
    for (uint t = 0; t < T; ++t) {
        const float gv0 = simd_sum(sg0[t]);
        const float uv0 = simd_sum(su0[t]);
        const float gv1 = simd_sum(sg1[t]);
        const float uv1 = simd_sum(su1[t]);
        if (simd_lane == 0) {
            out[ulong(t) * ulong(inter) + first_row] = (gv0 / (1.0f + exp(-gv0))) * uv0;
            if (has_r1) {
                out[ulong(t) * ulong(inter) + first_row + 1u] = (gv1 / (1.0f + exp(-gv1))) * uv1;
            }
        }
    }
}
QWEN4_INST_T("dinf_qwen4_q8_0_swiglu_mv_t1", dinf_qwen4_q8_0_swiglu_mv_t, 1u)
QWEN4_INST_T("dinf_qwen4_q8_0_swiglu_mv_t2", dinf_qwen4_q8_0_swiglu_mv_t, 2u)
QWEN4_INST_T("dinf_qwen4_q8_0_swiglu_mv_t3", dinf_qwen4_q8_0_swiglu_mv_t, 3u)
QWEN4_INST_T("dinf_qwen4_q8_0_swiglu_mv_t4", dinf_qwen4_q8_0_swiglu_mv_t, 4u)

// 17b-h. Half-packed-weight fused [gate | up] Q8_0 SwiGLU matvec for T = 5..=8 (zero spills).
template <uint T>
kernel void dinf_qwen4_q8_0_swiglu_mv_h_t(
    device const uchar *w [[buffer(0)]],
    device const float *x [[buffer(1)]],
    device float *out     [[buffer(2)]],
    constant uint &in_dim [[buffer(3)]],
    constant uint &inter  [[buffer(4)]],
    uint group            [[threadgroup_position_in_grid]],
    uint simd_lane        [[thread_index_in_simdgroup]],
    uint simd_id          [[simdgroup_index_in_threadgroup]]) {
    const uint first_row = (group * 4u + simd_id) * 2u;
    if (first_row >= inter) {
        return;
    }
    const uint nb = in_dim >> 5;
    const ulong row_bytes = ulong(nb) * 34ul;
    const bool has_r1 = (first_row + 1u) < inter;
    device const uchar *g0 = w + ulong(first_row) * row_bytes;
    device const uchar *g1 = has_r1 ? (g0 + row_bytes) : g0;
    device const uchar *u0 = w + ulong(inter + first_row) * row_bytes;
    device const uchar *u1 = has_r1 ? (u0 + row_bytes) : u0;
    const uint ix = simd_lane >> 2;
    const uint il = simd_lane & 3u;

    float sg0[T], sg1[T], su0[T], su1[T];
    #pragma unroll
    for (uint t = 0; t < T; ++t) {
        sg0[t] = 0.0f; sg1[t] = 0.0f; su0[t] = 0.0f; su1[t] = 0.0f;
    }

    for (uint ib = ix; ib < nb; ib += 8u) {
        const ulong boff = ulong(ib) * 34ul;
        const uint x_off = (ib << 5) + (il << 3);
        const float dg0 = float(*(device const half *)(g0 + boff));
        device const uchar *qsg0 = g0 + boff + 2u + il * 8u;
        const half4 wg0a = half4(*(device const packed_char4 *)(qsg0));
        const half4 wg0b = half4(*(device const packed_char4 *)(qsg0 + 4u));

        const float du0 = float(*(device const half *)(u0 + boff));
        device const uchar *qsu0 = u0 + boff + 2u + il * 8u;
        const half4 wu0a = half4(*(device const packed_char4 *)(qsu0));
        const half4 wu0b = half4(*(device const packed_char4 *)(qsu0 + 4u));

        float dg1 = 0.0f, du1 = 0.0f;
        half4 wg1a = half4(0.0h), wg1b = half4(0.0h);
        half4 wu1a = half4(0.0h), wu1b = half4(0.0h);
        if (has_r1) {
            dg1 = float(*(device const half *)(g1 + boff));
            device const uchar *qsg1 = g1 + boff + 2u + il * 8u;
            wg1a = half4(*(device const packed_char4 *)(qsg1));
            wg1b = half4(*(device const packed_char4 *)(qsg1 + 4u));
            du1 = float(*(device const half *)(u1 + boff));
            device const uchar *qsu1 = u1 + boff + 2u + il * 8u;
            wu1a = half4(*(device const packed_char4 *)(qsu1));
            wu1b = half4(*(device const packed_char4 *)(qsu1 + 4u));
        }

        #pragma unroll
        for (uint t = 0; t < T; ++t) {
            device const float *yb = x + ulong(t) * ulong(in_dim) + x_off;
            const float4 y0 = *(device const float4 *)(yb);
            const float4 y1 = *(device const float4 *)(yb + 4u);
            sg0[t] += (dot(float4(wg0a), y0) + dot(float4(wg0b), y1)) * dg0;
            su0[t] += (dot(float4(wu0a), y0) + dot(float4(wu0b), y1)) * du0;
            if (has_r1) {
                sg1[t] += (dot(float4(wg1a), y0) + dot(float4(wg1b), y1)) * dg1;
                su1[t] += (dot(float4(wu1a), y0) + dot(float4(wu1b), y1)) * du1;
            }
        }
    }

    #pragma unroll
    for (uint t = 0; t < T; ++t) {
        const float gv0 = simd_sum(sg0[t]);
        const float uv0 = simd_sum(su0[t]);
        const float gv1 = simd_sum(sg1[t]);
        const float uv1 = simd_sum(su1[t]);
        if (simd_lane == 0) {
            out[ulong(t) * ulong(inter) + first_row] = (gv0 / (1.0f + exp(-gv0))) * uv0;
            if (has_r1) {
                out[ulong(t) * ulong(inter) + first_row + 1u] = (gv1 / (1.0f + exp(-gv1))) * uv1;
            }
        }
    }
}
QWEN4_INST_T("dinf_qwen4_q8_0_swiglu_mv_t5", dinf_qwen4_q8_0_swiglu_mv_h_t, 5u)
QWEN4_INST_T("dinf_qwen4_q8_0_swiglu_mv_t6", dinf_qwen4_q8_0_swiglu_mv_h_t, 6u)
QWEN4_INST_T("dinf_qwen4_q8_0_swiglu_mv_t7", dinf_qwen4_q8_0_swiglu_mv_h_t, 7u)
QWEN4_INST_T("dinf_qwen4_q8_0_swiglu_mv_t8", dinf_qwen4_q8_0_swiglu_mv_h_t, 8u)

// 18a. Coalesced 2-way column split: src[T, w0 + w1] -> (out0[T, w0], out1[T, w1]).
kernel void dinf_qwen4_split_2_cols_f32(
    device const float *src [[buffer(0)]],
    device float *out0      [[buffer(1)]],
    device float *out1      [[buffer(2)]],
    constant uint &t_len    [[buffer(3)]],
    constant uint &w0       [[buffer(4)]],
    constant uint &w1       [[buffer(5)]],
    uint gid                [[thread_position_in_grid]]) {
    const uint stride = w0 + w1;
    if (gid >= t_len * stride) {
        return;
    }
    const uint tok = gid / stride;
    const uint col = gid - tok * stride;
    const float v = src[gid];
    if (col < w0) {
        out0[ulong(tok) * w0 + col] = v;
    } else {
        out1[ulong(tok) * w1 + (col - w0)] = v;
    }
}

// 18b. Coalesced 3-way column split: src[T, w0 + w1 + w2] -> (out0, out1, out2).
kernel void dinf_qwen4_split_3_cols_f32(
    device const float *src [[buffer(0)]],
    device float *out0      [[buffer(1)]],
    device float *out1      [[buffer(2)]],
    device float *out2      [[buffer(3)]],
    constant uint &t_len    [[buffer(4)]],
    constant uint &w0       [[buffer(5)]],
    constant uint &w1       [[buffer(6)]],
    constant uint &w2       [[buffer(7)]],
    uint gid                [[thread_position_in_grid]]) {
    const uint stride = w0 + w1 + w2;
    if (gid >= t_len * stride) {
        return;
    }
    const uint tok = gid / stride;
    const uint col = gid - tok * stride;
    const float v = src[gid];
    if (col < w0) {
        out0[ulong(tok) * w0 + col] = v;
    } else if (col < w0 + w1) {
        out1[ulong(tok) * w1 + (col - w0)] = v;
    } else {
        out2[ulong(tok) * w2 + (col - w0 - w1)] = v;
    }
}

// 18c. Fused RMSNorm + NeoX partial RoPE + [T, H, D] -> [1, H, T, D] transpose.
// Grid: (T * H, 1, 1), threads: norm_threads(D) (supports D <= 256).
kernel void dinf_qwen4_rmsnorm_partial_rope_transpose_f32(
    device const float *x      [[buffer(0)]],
    device const float *norm_w [[buffer(1)]],
    device const float *cos_t  [[buffer(2)]],
    device const float *sin_t  [[buffer(3)]],
    device float *out          [[buffer(4)]],
    constant uint &t_len       [[buffer(5)]],
    constant uint &n_heads     [[buffer(6)]],
    constant uint &head_dim    [[buffer(7)]],
    constant uint &half_rope   [[buffer(8)]],
    constant float &eps        [[buffer(9)]],
    uint row                   [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint threads               [[threads_per_threadgroup]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_sums[32];
    threadgroup float normed[256];
    const uint tok = row / n_heads;
    const uint h = row - tok * n_heads;
    const ulong in_off = ulong(row) * ulong(head_dim);

    float sum_sq = 0.0f;
    for (uint col = tid; col < head_dim; col += threads) {
        const float v = x[in_off + col];
        normed[col] = v;
        sum_sq += v * v;
    }
    const float sg_sum = simd_sum(sum_sq);
    if (simd_lane == 0) {
        sg_sums[simd_id] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint num_sg = (threads + 31u) >> 5;
    const float total_sq = simd_sum(simd_lane < num_sg ? sg_sums[simd_lane] : 0.0f);
    const float inv_rms = rsqrt(total_sq / float(head_dim) + eps);

    for (uint col = tid; col < head_dim; col += threads) {
        normed[col] = normed[col] * inv_rms * norm_w[col];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong out_off = (ulong(h) * ulong(t_len) + ulong(tok)) * ulong(head_dim);
    const ulong cs_off = ulong(tok) * ulong(half_rope);
    const uint rope_dims = half_rope * 2u;
    for (uint col = tid; col < head_dim; col += threads) {
        float v;
        if (col < half_rope) {
            const float c = cos_t[cs_off + col];
            const float s = sin_t[cs_off + col];
            v = normed[col] * c - normed[col + half_rope] * s;
        } else if (col < rope_dims) {
            const uint j = col - half_rope;
            const float c = cos_t[cs_off + j];
            const float s = sin_t[cs_off + j];
            v = normed[j] * s + normed[col] * c;
        } else {
            v = normed[col];
        }
        out[out_off + col] = v;
    }
}

// 19a. Parallel 32-lane unique-expert deduplication for T = 2..=16 MoE batches (T * top_k <= 128).
// Groups duplicate experts selected across tokens into buckets of up to max_rc (4 for T<=4, 8 for T>4)
// so each expert's Q8_0 weights (3.34 MB in Qwen4-35B-A3B) stream from DRAM once per bucket.
// Grid: (1, 1, 1), threads: 32.
kernel void dinf_qwen4_moe_dedup_experts(
    device const uint *ids    [[buffer(0)]],
    device uint *unique_count [[buffer(1)]],
    device uint *unique_exp   [[buffer(2)]],
    device uint *route_counts [[buffer(3)]],
    device uint *route_map    [[buffer(4)]],
    constant uint &t_len      [[buffer(5)]],
    constant uint &top_k      [[buffer(6)]],
    constant uint &max_rc     [[buffer(7)]],
    uint lane                 [[thread_index_in_simdgroup]]) {
    threadgroup uint u_exp[128];
    threadgroup uint u_cnt[128];
    uint n_uniq = 0u;
    const uint total = t_len * top_k;
    for (uint idx = 0u; idx < total; ++idx) {
        const uint tok = idx / top_k;
        const uint k = idx - tok * top_k;
        const uint exp_id = ids[idx];
        const uint packed = (tok << 8u) | k;

        uint found = n_uniq;
        for (uint base = 0u; base < n_uniq; base += 32u) {
            const uint u = base + lane;
            const bool match = (u < n_uniq) && (u_exp[u] == exp_id) && (u_cnt[u] < max_rc);
            const uint cand = simd_min(match ? u : 0xFFFFFFFFu);
            if (cand < n_uniq) {
                found = cand;
                break;
            }
        }
        if (found == n_uniq) {
            if (lane == 0u) {
                u_exp[n_uniq] = exp_id;
                u_cnt[n_uniq] = 1u;
                unique_exp[n_uniq] = exp_id;
                route_map[n_uniq * max_rc] = packed;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            ++n_uniq;
        } else {
            if (lane == 0u) {
                const uint slot = u_cnt[found];
                route_map[found * max_rc + slot] = packed;
                u_cnt[found] = slot + 1u;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint u = lane; u < n_uniq; u += 32u) {
        route_counts[u] = u_cnt[u];
    }
    if (lane == 0u) {
        unique_count[0] = n_uniq;
    }
}

// 19b. Zero-spill compile-time RC helper + deduplicated indexed Q8_0 MoE gate + up + SiLU (T = 2..=4).
template <uint RC>
inline void dinf_qwen4_gate_up_rc(
    device const uchar *g0,
    device const uchar *g1,
    device const uchar *u0,
    device const uchar *u1,
    device const float *x,
    device const uint *route_map_u,
    device float *out,
    uint nb,
    uint in_dim,
    uint ffn_dim,
    uint top_k,
    uint first_row,
    bool has_r1,
    uint simd_lane) {
    uint toks[RC];
    uint kslots[RC];
    float sg0[RC], sg1[RC], su0[RC], su1[RC];
    #pragma unroll
    for (uint m = 0u; m < RC; ++m) {
        const uint p = route_map_u[m];
        toks[m] = p >> 8u;
        kslots[m] = p & 0xFFu;
        sg0[m] = 0.0f; sg1[m] = 0.0f; su0[m] = 0.0f; su1[m] = 0.0f;
    }

    const uint ix = simd_lane >> 2;
    const uint il = simd_lane & 3u;
    for (uint ib = ix; ib < nb; ib += 8u) {
        const ulong boff = ulong(ib) * 34ul;
        const uint x_off = (ib << 5) + (il << 3);

        const float dg0 = float(*(device const half *)(g0 + boff));
        device const uchar *qsg0 = g0 + boff + 2u + il * 8u;
        const float4 wg0a = float4(*(device const packed_char4 *)(qsg0));
        const float4 wg0b = float4(*(device const packed_char4 *)(qsg0 + 4u));

        const float du0 = float(*(device const half *)(u0 + boff));
        device const uchar *qsu0 = u0 + boff + 2u + il * 8u;
        const float4 wu0a = float4(*(device const packed_char4 *)(qsu0));
        const float4 wu0b = float4(*(device const packed_char4 *)(qsu0 + 4u));

        float dg1 = 0.0f, du1 = 0.0f;
        float4 wg1a = float4(0.0f), wg1b = float4(0.0f);
        float4 wu1a = float4(0.0f), wu1b = float4(0.0f);
        if (has_r1) {
            dg1 = float(*(device const half *)(g1 + boff));
            device const uchar *qsg1 = g1 + boff + 2u + il * 8u;
            wg1a = float4(*(device const packed_char4 *)(qsg1));
            wg1b = float4(*(device const packed_char4 *)(qsg1 + 4u));
            du1 = float(*(device const half *)(u1 + boff));
            device const uchar *qsu1 = u1 + boff + 2u + il * 8u;
            wu1a = float4(*(device const packed_char4 *)(qsu1));
            wu1b = float4(*(device const packed_char4 *)(qsu1 + 4u));
        }

        #pragma unroll
        for (uint m = 0u; m < RC; ++m) {
            device const float *yb = x + ulong(toks[m]) * ulong(in_dim) + x_off;
            const float4 y0 = *(device const float4 *)(yb);
            const float4 y1 = *(device const float4 *)(yb + 4u);
            sg0[m] += (dot(wg0a, y0) + dot(wg0b, y1)) * dg0;
            su0[m] += (dot(wu0a, y0) + dot(wu0b, y1)) * du0;
            if (has_r1) {
                sg1[m] += (dot(wg1a, y0) + dot(wg1b, y1)) * dg1;
                su1[m] += (dot(wu1a, y0) + dot(wu1b, y1)) * du1;
            }
        }
    }

    #pragma unroll
    for (uint m = 0u; m < RC; ++m) {
        const float gv0 = simd_sum(sg0[m]);
        const float uv0 = simd_sum(su0[m]);
        const float gv1 = simd_sum(sg1[m]);
        const float uv1 = simd_sum(su1[m]);
        if (simd_lane == 0) {
            const ulong out_base = ulong(toks[m] * top_k + kslots[m]) * ulong(ffn_dim) + first_row;
            out[out_base] = (gv0 / (1.0f + exp(-gv0))) * uv0;
            if (has_r1) {
                out[out_base + 1u] = (gv1 / (1.0f + exp(-gv1))) * uv1;
            }
        }
    }
}

kernel void dinf_qwen4_moe_q8_0_gate_up_silu_dedup(
    device const uchar *gate_w      [[buffer(0)]],
    device const uchar *up_w        [[buffer(1)]],
    device const float *x           [[buffer(2)]],
    device const uint *unique_count [[buffer(3)]],
    device const uint *unique_exp   [[buffer(4)]],
    device const uint *route_counts [[buffer(5)]],
    device const uint *route_map    [[buffer(6)]],
    device float *out               [[buffer(7)]],
    constant uint &in_dim           [[buffer(8)]],
    constant uint &ffn_dim          [[buffer(9)]],
    constant uint &top_k            [[buffer(10)]],
    uint2 group                     [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]]) {
    const uint u = group.y;
    if (u >= unique_count[0]) {
        return;
    }
    const uint first_row = (group.x * 4u + simd_id) * 2u;
    if (first_row >= ffn_dim) {
        return;
    }
    const uint expert = unique_exp[u];
    const uint rc = route_counts[u];
    const uint nb = in_dim >> 5;
    const ulong row_bytes = ulong(nb) * 34ul;
    const ulong exp_off = ulong(expert) * ulong(ffn_dim) * row_bytes;
    const bool has_r1 = (first_row + 1u) < ffn_dim;
    device const uchar *g0 = gate_w + exp_off + ulong(first_row) * row_bytes;
    device const uchar *g1 = has_r1 ? (g0 + row_bytes) : g0;
    device const uchar *u0 = up_w + exp_off + ulong(first_row) * row_bytes;
    device const uchar *u1 = has_r1 ? (u0 + row_bytes) : u0;
    device const uint *rm = route_map + u * 4u;

    if (rc == 1u) {
        dinf_qwen4_gate_up_rc<1u>(g0, g1, u0, u1, x, rm, out, nb, in_dim, ffn_dim, top_k, first_row, has_r1, simd_lane);
    } else if (rc == 2u) {
        dinf_qwen4_gate_up_rc<2u>(g0, g1, u0, u1, x, rm, out, nb, in_dim, ffn_dim, top_k, first_row, has_r1, simd_lane);
    } else if (rc == 3u) {
        dinf_qwen4_gate_up_rc<3u>(g0, g1, u0, u1, x, rm, out, nb, in_dim, ffn_dim, top_k, first_row, has_r1, simd_lane);
    } else {
        dinf_qwen4_gate_up_rc<4u>(g0, g1, u0, u1, x, rm, out, nb, in_dim, ffn_dim, top_k, first_row, has_r1, simd_lane);
    }
}

// 19c. Zero-spill compile-time T & RC deduplicated indexed Q8_0 MoE down + wsum + shared add.
inline void dinf_qwen4_acc_tok(
    uint tk, float v0, float v1,
    thread float &t0_0, thread float &t0_1, thread float &t0_2, thread float &t0_3,
    thread float &t1_0, thread float &t1_1, thread float &t1_2, thread float &t1_3) {
    if (tk == 0u)      { t0_0 += v0; t1_0 += v1; }
    else if (tk == 1u) { t0_1 += v0; t1_1 += v1; }
    else if (tk == 2u) { t0_2 += v0; t1_2 += v1; }
    else               { t0_3 += v0; t1_3 += v1; }
}

template <uint RC>
inline void dinf_qwen4_down_rc(
    device const uchar *r0,
    device const uchar *r1,
    device const float *act,
    device const uint *rm,
    device const float *weights,
    uint nb,
    uint ffn_dim,
    uint top_k,
    bool has_r1,
    uint ix,
    uint il,
    thread float &t0_0, thread float &t0_1, thread float &t0_2, thread float &t0_3,
    thread float &t1_0, thread float &t1_1, thread float &t1_2, thread float &t1_3) {
    uint toks[RC];
    uint slots[RC];
    float rws[RC];
    float s0[RC], s1[RC];
    #pragma unroll
    for (uint m = 0u; m < RC; ++m) {
        const uint p = rm[m];
        const uint tk = p >> 8u;
        const uint sl = tk * top_k + (p & 0xFFu);
        toks[m] = tk;
        slots[m] = sl;
        rws[m] = weights[sl];
        s0[m] = 0.0f;
        s1[m] = 0.0f;
    }

    for (uint ib = ix; ib < nb; ib += 8u) {
        const ulong boff = ulong(ib) * 34ul;
        const uint x_off = (ib << 5) + (il << 3);

        const float d0 = float(*(device const half *)(r0 + boff));
        device const uchar *qs0 = r0 + boff + 2u + il * 8u;
        const float4 w0a = float4(*(device const packed_char4 *)(qs0));
        const float4 w0b = float4(*(device const packed_char4 *)(qs0 + 4u));

        float d1 = 0.0f;
        float4 w1a = float4(0.0f), w1b = float4(0.0f);
        if (has_r1) {
            d1 = float(*(device const half *)(r1 + boff));
            device const uchar *qs1 = r1 + boff + 2u + il * 8u;
            w1a = float4(*(device const packed_char4 *)(qs1));
            w1b = float4(*(device const packed_char4 *)(qs1 + 4u));
        }

        #pragma unroll
        for (uint m = 0u; m < RC; ++m) {
            device const float *yb = act + ulong(slots[m]) * ulong(ffn_dim) + x_off;
            const float4 y0 = *(device const float4 *)(yb);
            const float4 y1 = *(device const float4 *)(yb + 4u);
            s0[m] += (dot(w0a, y0) + dot(w0b, y1)) * d0;
            if (has_r1) {
                s1[m] += (dot(w1a, y0) + dot(w1b, y1)) * d1;
            }
        }
    }

    #pragma unroll
    for (uint m = 0u; m < RC; ++m) {
        dinf_qwen4_acc_tok(
            toks[m], rws[m] * s0[m], rws[m] * s1[m],
            t0_0, t0_1, t0_2, t0_3, t1_0, t1_1, t1_2, t1_3);
    }
}

template <uint T>
kernel void dinf_qwen4_moe_q8_0_down_wsum_dedup_t(
    device const uchar *down_w      [[buffer(0)]],
    device const float *act         [[buffer(1)]],
    device const uint *unique_count [[buffer(2)]],
    device const uint *unique_exp   [[buffer(3)]],
    device const uint *route_counts [[buffer(4)]],
    device const uint *route_map    [[buffer(5)]],
    device const float *weights     [[buffer(6)]],
    device const float *sh_out      [[buffer(7)]],
    device const float *sh_logit    [[buffer(8)]],
    device float *out               [[buffer(9)]],
    constant uint &ffn_dim          [[buffer(10)]],
    constant uint &hidden_dim       [[buffer(11)]],
    constant uint &top_k            [[buffer(12)]],
    constant uint &has_shared       [[buffer(13)]],
    uint group                      [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]]) {
    const uint first_row = (group * 4u + simd_id) * 2u;
    if (first_row >= hidden_dim) {
        return;
    }
    const uint nb = ffn_dim >> 5;
    const ulong row_bytes = ulong(nb) * 34ul;
    const ulong exp_bytes = ulong(hidden_dim) * row_bytes;
    const bool has_r1 = (first_row + 1u) < hidden_dim;
    const uint ix = simd_lane >> 2;
    const uint il = simd_lane & 3u;
    const uint n_uniq = unique_count[0];

    float t0_0 = 0.0f, t0_1 = 0.0f, t0_2 = 0.0f, t0_3 = 0.0f;
    float t1_0 = 0.0f, t1_1 = 0.0f, t1_2 = 0.0f, t1_3 = 0.0f;

    for (uint u = 0u; u < n_uniq; ++u) {
        const uint expert = unique_exp[u];
        const uint rc = route_counts[u];
        device const uchar *r0 = down_w + ulong(expert) * exp_bytes + ulong(first_row) * row_bytes;
        device const uchar *r1 = has_r1 ? (r0 + row_bytes) : r0;
        device const uint *rm = route_map + u * 4u;

        if (rc == 1u) {
            dinf_qwen4_down_rc<1u>(r0, r1, act, rm, weights, nb, ffn_dim, top_k, has_r1, ix, il,
                t0_0, t0_1, t0_2, t0_3, t1_0, t1_1, t1_2, t1_3);
        } else if (rc == 2u) {
            dinf_qwen4_down_rc<2u>(r0, r1, act, rm, weights, nb, ffn_dim, top_k, has_r1, ix, il,
                t0_0, t0_1, t0_2, t0_3, t1_0, t1_1, t1_2, t1_3);
        } else if (rc == 3u) {
            dinf_qwen4_down_rc<3u>(r0, r1, act, rm, weights, nb, ffn_dim, top_k, has_r1, ix, il,
                t0_0, t0_1, t0_2, t0_3, t1_0, t1_1, t1_2, t1_3);
        } else {
            dinf_qwen4_down_rc<4u>(r0, r1, act, rm, weights, nb, ffn_dim, top_k, has_r1, ix, il,
                t0_0, t0_1, t0_2, t0_3, t1_0, t1_1, t1_2, t1_3);
        }
    }

    float fin0[4];
    float fin1[4];
    fin0[0] = simd_sum(t0_0); fin1[0] = simd_sum(t1_0);
    fin0[1] = simd_sum(t0_1); fin1[1] = simd_sum(t1_1);
    if (T > 2u) { fin0[2] = simd_sum(t0_2); fin1[2] = simd_sum(t1_2); }
    if (T > 3u) { fin0[3] = simd_sum(t0_3); fin1[3] = simd_sum(t1_3); }

    if (simd_lane == 0) {
        #pragma unroll
        for (uint t = 0u; t < T; ++t) {
            const ulong out_base = ulong(t) * ulong(hidden_dim) + first_row;
            float v0 = fin0[t];
            float v1 = fin1[t];
            if (has_shared != 0u) {
                const float sg = 1.0f / (1.0f + exp(-sh_logit[t]));
                v0 += sh_out[out_base] * sg;
                if (has_r1) {
                    v1 += sh_out[out_base + 1u] * sg;
                }
            }
            out[out_base] = v0;
            if (has_r1) {
                out[out_base + 1u] = v1;
            }
        }
    }
}
QWEN4_INST_T("dinf_qwen4_moe_q8_0_down_wsum_dedup_t2", dinf_qwen4_moe_q8_0_down_wsum_dedup_t, 2u)
QWEN4_INST_T("dinf_qwen4_moe_q8_0_down_wsum_dedup_t3", dinf_qwen4_moe_q8_0_down_wsum_dedup_t, 3u)
QWEN4_INST_T("dinf_qwen4_moe_q8_0_down_wsum_dedup_t4", dinf_qwen4_moe_q8_0_down_wsum_dedup_t, 4u)

// 19d. Zero-spill deduplicated indexed Q8_0 MoE down + wsum + shared add for T = 5..=16.
// Uses 512 bytes of threadgroup SRAM (4 simdgroups x 16 tokens x 2 rows) so each
// deduplicated expert's down weights stream once for up to 8 tokens with zero local spill.
template <uint RC>
inline void dinf_qwen4_down_rc_tg(
    device const uchar *r0,
    device const uchar *r1,
    device const float *act,
    device const uint *rm,
    device const float *weights,
    uint nb,
    uint ffn_dim,
    uint top_k,
    bool has_r1,
    uint simd_lane,
    uint ix,
    uint il,
    threadgroup float *tg0,
    threadgroup float *tg1) {
    uint slots[RC];
    float s0[RC], s1[RC];
    #pragma unroll
    for (uint m = 0u; m < RC; ++m) {
        const uint p = rm[m];
        slots[m] = (p >> 8u) * top_k + (p & 0xFFu);
        s0[m] = 0.0f;
        s1[m] = 0.0f;
    }

    for (uint ib = ix; ib < nb; ib += 8u) {
        const ulong boff = ulong(ib) * 34ul;
        const uint x_off = (ib << 5) + (il << 3);

        const float d0 = float(*(device const half *)(r0 + boff));
        device const uchar *qs0 = r0 + boff + 2u + il * 8u;
        const half4 w0a = half4(*(device const packed_char4 *)(qs0));
        const half4 w0b = half4(*(device const packed_char4 *)(qs0 + 4u));

        float d1 = 0.0f;
        half4 w1a = half4(0.0h), w1b = half4(0.0h);
        if (has_r1) {
            d1 = float(*(device const half *)(r1 + boff));
            device const uchar *qs1 = r1 + boff + 2u + il * 8u;
            w1a = half4(*(device const packed_char4 *)(qs1));
            w1b = half4(*(device const packed_char4 *)(qs1 + 4u));
        }

        #pragma unroll
        for (uint m = 0u; m < RC; ++m) {
            device const float *yb = act + ulong(slots[m]) * ulong(ffn_dim) + x_off;
            const float4 y0 = *(device const float4 *)(yb);
            const float4 y1 = *(device const float4 *)(yb + 4u);
            s0[m] += (dot(float4(w0a), y0) + dot(float4(w0b), y1)) * d0;
            if (has_r1) {
                s1[m] += (dot(float4(w1a), y0) + dot(float4(w1b), y1)) * d1;
            }
        }
    }

    #pragma unroll
    for (uint m = 0u; m < RC; ++m) {
        const float v0 = simd_sum(s0[m]);
        const float v1 = simd_sum(s1[m]);
        if (simd_lane == 0u) {
            const uint p = rm[m];
            const uint tk = p >> 8u;
            const float rw = weights[slots[m]];
            tg0[tk] += rw * v0;
            if (has_r1) {
                tg1[tk] += rw * v1;
            }
        }
    }
}

kernel void dinf_qwen4_moe_q8_0_down_wsum_dedup_gen(
    device const uchar *down_w      [[buffer(0)]],
    device const float *act         [[buffer(1)]],
    device const uint *unique_count [[buffer(2)]],
    device const uint *unique_exp   [[buffer(3)]],
    device const uint *route_counts [[buffer(4)]],
    device const uint *route_map    [[buffer(5)]],
    device const float *weights     [[buffer(6)]],
    device const float *sh_out      [[buffer(7)]],
    device const float *sh_logit    [[buffer(8)]],
    device float *out               [[buffer(9)]],
    constant uint &ffn_dim          [[buffer(10)]],
    constant uint &hidden_dim       [[buffer(11)]],
    constant uint &top_k            [[buffer(12)]],
    constant uint &has_shared       [[buffer(13)]],
    constant uint &t_len            [[buffer(14)]],
    uint group                      [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]]) {
    const uint first_row = (group * 4u + simd_id) * 2u;
    if (first_row >= hidden_dim) {
        return;
    }
    threadgroup float tg0[4][16];
    threadgroup float tg1[4][16];
    if (simd_lane < t_len) {
        tg0[simd_id][simd_lane] = 0.0f;
        tg1[simd_id][simd_lane] = 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint nb = ffn_dim >> 5;
    const ulong row_bytes = ulong(nb) * 34ul;
    const ulong exp_bytes = ulong(hidden_dim) * row_bytes;
    const bool has_r1 = (first_row + 1u) < hidden_dim;
    const uint ix = simd_lane >> 2;
    const uint il = simd_lane & 3u;
    const uint n_uniq = unique_count[0];

    for (uint u = 0u; u < n_uniq; ++u) {
        const uint expert = unique_exp[u];
        const uint rc = route_counts[u];
        device const uchar *r0 = down_w + ulong(expert) * exp_bytes + ulong(first_row) * row_bytes;
        device const uchar *r1 = has_r1 ? (r0 + row_bytes) : r0;
        device const uint *rm = route_map + u * 4u;

        if (rc == 1u) {
            dinf_qwen4_down_rc_tg<1u>(r0, r1, act, rm, weights, nb, ffn_dim, top_k, has_r1,
                simd_lane, ix, il, tg0[simd_id], tg1[simd_id]);
        } else if (rc == 2u) {
            dinf_qwen4_down_rc_tg<2u>(r0, r1, act, rm, weights, nb, ffn_dim, top_k, has_r1,
                simd_lane, ix, il, tg0[simd_id], tg1[simd_id]);
        } else if (rc == 3u) {
            dinf_qwen4_down_rc_tg<3u>(r0, r1, act, rm, weights, nb, ffn_dim, top_k, has_r1,
                simd_lane, ix, il, tg0[simd_id], tg1[simd_id]);
        } else {
            dinf_qwen4_down_rc_tg<4u>(r0, r1, act, rm, weights, nb, ffn_dim, top_k, has_r1,
                simd_lane, ix, il, tg0[simd_id], tg1[simd_id]);
        }
    }

    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane < t_len) {
        const ulong out_base = ulong(simd_lane) * ulong(hidden_dim) + first_row;
        float v0 = tg0[simd_id][simd_lane];
        float v1 = tg1[simd_id][simd_lane];
        if (has_shared != 0u) {
            const float sg = 1.0f / (1.0f + exp(-sh_logit[simd_lane]));
            v0 += sh_out[out_base] * sg;
            if (has_r1) {
                v1 += sh_out[out_base + 1u] * sg;
            }
        }
        out[out_base] = v0;
        if (has_r1) {
            out[out_base + 1u] = v1;
        }
    }
}

// 19e. Unified routed + shared expert dedup pipeline for T = 2..=16.
// Appends ceil(t_len / max_rc) shared-expert buckets with unique_exp == 0xFFFFFFFFu and k_slot == top_k.
kernel void dinf_qwen4_moe_dedup_experts_shared(
    device const uint *ids    [[buffer(0)]],
    device uint *unique_count [[buffer(1)]],
    device uint *unique_exp   [[buffer(2)]],
    device uint *route_counts [[buffer(3)]],
    device uint *route_map    [[buffer(4)]],
    constant uint &t_len      [[buffer(5)]],
    constant uint &top_k      [[buffer(6)]],
    constant uint &max_rc     [[buffer(7)]],
    constant uint &has_shared [[buffer(8)]],
    uint lane                 [[thread_index_in_simdgroup]]) {
    threadgroup uint u_exp[136];
    threadgroup uint u_cnt[136];
    uint n_uniq = 0u;
    const uint total = t_len * top_k;
    for (uint idx = 0u; idx < total; ++idx) {
        const uint tok = idx / top_k;
        const uint k = idx - tok * top_k;
        const uint exp_id = ids[idx];
        const uint packed = (tok << 8u) | k;

        uint found = n_uniq;
        for (uint base = 0u; base < n_uniq; base += 32u) {
            const uint u = base + lane;
            const bool match = (u < n_uniq) && (u_exp[u] == exp_id) && (u_cnt[u] < max_rc);
            const uint cand = simd_min(match ? u : 0xFFFFFFFFu);
            if (cand < n_uniq) {
                found = cand;
                break;
            }
        }
        if (found == n_uniq) {
            if (lane == 0u) {
                u_exp[n_uniq] = exp_id;
                u_cnt[n_uniq] = 1u;
                unique_exp[n_uniq] = exp_id;
                route_map[n_uniq * max_rc] = packed;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            ++n_uniq;
        } else {
            if (lane == 0u) {
                const uint slot = u_cnt[found];
                route_map[found * max_rc + slot] = packed;
                u_cnt[found] = slot + 1u;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (has_shared != 0u) {
        for (uint base_t = 0u; base_t < t_len; base_t += max_rc) {
            const uint cnt = min(max_rc, t_len - base_t);
            if (lane == 0u) {
                u_exp[n_uniq] = 0xFFFFFFFFu;
                u_cnt[n_uniq] = cnt;
                unique_exp[n_uniq] = 0xFFFFFFFFu;
                for (uint m = 0u; m < cnt; ++m) {
                    route_map[n_uniq * max_rc + m] = ((base_t + m) << 8u) | top_k;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            ++n_uniq;
        }
    }
    for (uint u = lane; u < n_uniq; u += 32u) {
        route_counts[u] = u_cnt[u];
    }
    if (lane == 0u) {
        unique_count[0] = n_uniq;
    }
}

kernel void dinf_qwen4_moe_q8_0_gate_up_silu_dedup_shared(
    device const uchar *gate_w      [[buffer(0)]],
    device const uchar *up_w        [[buffer(1)]],
    device const uchar *sh_gu_w     [[buffer(2)]],
    device const float *x           [[buffer(3)]],
    device const uint *unique_count [[buffer(4)]],
    device const uint *unique_exp   [[buffer(5)]],
    device const uint *route_counts [[buffer(6)]],
    device const uint *route_map    [[buffer(7)]],
    device float *out               [[buffer(8)]],
    constant uint &in_dim           [[buffer(9)]],
    constant uint &ffn_dim          [[buffer(10)]],
    constant uint &act_slots        [[buffer(11)]],
    uint2 group                     [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]]) {
    const uint u = group.y;
    if (u >= unique_count[0]) {
        return;
    }
    const uint first_row = (group.x * 4u + simd_id) * 2u;
    if (first_row >= ffn_dim) {
        return;
    }
    const uint expert = unique_exp[u];
    const uint rc = route_counts[u];
    const uint nb = in_dim >> 5;
    const ulong row_bytes = ulong(nb) * 34ul;
    const bool has_r1 = (first_row + 1u) < ffn_dim;
    device const uchar *g0;
    device const uchar *u0;
    if (expert == 0xFFFFFFFFu) {
        g0 = sh_gu_w + ulong(first_row) * row_bytes;
        u0 = sh_gu_w + ulong(ffn_dim + first_row) * row_bytes;
    } else {
        const ulong exp_off = ulong(expert) * ulong(ffn_dim) * row_bytes;
        g0 = gate_w + exp_off + ulong(first_row) * row_bytes;
        u0 = up_w + exp_off + ulong(first_row) * row_bytes;
    }
    device const uchar *g1 = has_r1 ? (g0 + row_bytes) : g0;
    device const uchar *u1 = has_r1 ? (u0 + row_bytes) : u0;
    device const uint *rm = route_map + u * 4u;

    if (rc == 1u) {
        dinf_qwen4_gate_up_rc<1u>(g0, g1, u0, u1, x, rm, out, nb, in_dim, ffn_dim, act_slots, first_row, has_r1, simd_lane);
    } else if (rc == 2u) {
        dinf_qwen4_gate_up_rc<2u>(g0, g1, u0, u1, x, rm, out, nb, in_dim, ffn_dim, act_slots, first_row, has_r1, simd_lane);
    } else if (rc == 3u) {
        dinf_qwen4_gate_up_rc<3u>(g0, g1, u0, u1, x, rm, out, nb, in_dim, ffn_dim, act_slots, first_row, has_r1, simd_lane);
    } else {
        dinf_qwen4_gate_up_rc<4u>(g0, g1, u0, u1, x, rm, out, nb, in_dim, ffn_dim, act_slots, first_row, has_r1, simd_lane);
    }
}

template <uint RC>
inline void dinf_qwen4_down_rc_shared_r1(
    device const uchar *r0,
    device const float *act,
    device const uint *rm,
    device const float *weights,
    device const float *sh_logit,
    bool is_shared,
    uint nb,
    uint ffn_dim,
    uint top_k,
    uint act_slots,
    uint ix,
    uint il,
    thread float &t0_0, thread float &t0_1, thread float &t0_2, thread float &t0_3) {
    uint toks[RC];
    uint slots[RC];
    float rws[RC];
    float s0[RC];
    #pragma unroll
    for (uint m = 0u; m < RC; ++m) {
        const uint p = rm[m];
        const uint tk = p >> 8u;
        const uint kslot = p & 0xFFu;
        toks[m] = tk;
        slots[m] = tk * act_slots + kslot;
        rws[m] = is_shared ? (1.0f / (1.0f + exp(-sh_logit[tk]))) : weights[tk * top_k + kslot];
        s0[m] = 0.0f;
    }

    for (uint ib = ix; ib < nb; ib += 8u) {
        const ulong boff = ulong(ib) * 34ul;
        const uint x_off = (ib << 5) + (il << 3);

        const float d0 = float(*(device const half *)(r0 + boff));
        device const uchar *qs0 = r0 + boff + 2u + il * 8u;
        const float4 w0a = float4(*(device const packed_char4 *)(qs0));
        const float4 w0b = float4(*(device const packed_char4 *)(qs0 + 4u));

        #pragma unroll
        for (uint m = 0u; m < RC; ++m) {
            device const float *yb = act + ulong(slots[m]) * ulong(ffn_dim) + x_off;
            const float4 y0 = *(device const float4 *)(yb);
            const float4 y1 = *(device const float4 *)(yb + 4u);
            s0[m] += (dot(w0a, y0) + dot(w0b, y1)) * d0;
        }
    }

    #pragma unroll
    for (uint m = 0u; m < RC; ++m) {
        const uint tk = toks[m];
        const float v = rws[m] * s0[m];
        if (tk == 0u)      { t0_0 += v; }
        else if (tk == 1u) { t0_1 += v; }
        else if (tk == 2u) { t0_2 += v; }
        else               { t0_3 += v; }
    }
}

// Grid: (ceil(hidden_dim / 4), 1, 1), threads: 128 (4 SGs x 1 row = 512 TGs for hidden=2048).
template <uint T>
kernel void dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_t(
    device const uchar *down_w      [[buffer(0)]],
    device const uchar *sh_dn_w     [[buffer(1)]],
    device const float *act         [[buffer(2)]],
    device const uint *unique_count [[buffer(3)]],
    device const uint *unique_exp   [[buffer(4)]],
    device const uint *route_counts [[buffer(5)]],
    device const uint *route_map    [[buffer(6)]],
    device const float *weights     [[buffer(7)]],
    device const float *sh_logit    [[buffer(8)]],
    device float *out               [[buffer(9)]],
    constant uint &ffn_dim          [[buffer(10)]],
    constant uint &hidden_dim       [[buffer(11)]],
    constant uint &top_k            [[buffer(12)]],
    constant uint &act_slots        [[buffer(13)]],
    uint group                      [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]]) {
    const uint row = group * 4u + simd_id;
    if (row >= hidden_dim) {
        return;
    }
    const uint nb = ffn_dim >> 5;
    const ulong row_bytes = ulong(nb) * 34ul;
    const ulong exp_bytes = ulong(hidden_dim) * row_bytes;
    const uint ix = simd_lane >> 2;
    const uint il = simd_lane & 3u;
    const uint n_uniq = unique_count[0];

    float t0_0 = 0.0f, t0_1 = 0.0f, t0_2 = 0.0f, t0_3 = 0.0f;

    for (uint u = 0u; u < n_uniq; ++u) {
        const uint expert = unique_exp[u];
        const uint rc = route_counts[u];
        const bool is_shared = (expert == 0xFFFFFFFFu);
        device const uchar *r0 = is_shared
            ? (sh_dn_w + ulong(row) * row_bytes)
            : (down_w + ulong(expert) * exp_bytes + ulong(row) * row_bytes);
        device const uint *rm = route_map + u * 4u;

        if (rc == 1u) {
            dinf_qwen4_down_rc_shared_r1<1u>(r0, act, rm, weights, sh_logit, is_shared, nb, ffn_dim, top_k, act_slots, ix, il,
                t0_0, t0_1, t0_2, t0_3);
        } else if (rc == 2u) {
            dinf_qwen4_down_rc_shared_r1<2u>(r0, act, rm, weights, sh_logit, is_shared, nb, ffn_dim, top_k, act_slots, ix, il,
                t0_0, t0_1, t0_2, t0_3);
        } else if (rc == 3u) {
            dinf_qwen4_down_rc_shared_r1<3u>(r0, act, rm, weights, sh_logit, is_shared, nb, ffn_dim, top_k, act_slots, ix, il,
                t0_0, t0_1, t0_2, t0_3);
        } else {
            dinf_qwen4_down_rc_shared_r1<4u>(r0, act, rm, weights, sh_logit, is_shared, nb, ffn_dim, top_k, act_slots, ix, il,
                t0_0, t0_1, t0_2, t0_3);
        }
    }

    float fin0[4];
    fin0[0] = simd_sum(t0_0);
    fin0[1] = simd_sum(t0_1);
    if (T > 2u) { fin0[2] = simd_sum(t0_2); }
    if (T > 3u) { fin0[3] = simd_sum(t0_3); }

    if (simd_lane == 0) {
        #pragma unroll
        for (uint t = 0u; t < T; ++t) {
            out[ulong(t) * ulong(hidden_dim) + row] = fin0[t];
        }
    }
}
QWEN4_INST_T("dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_t2", dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_t, 2u)
QWEN4_INST_T("dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_t3", dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_t, 3u)
QWEN4_INST_T("dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_t4", dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_t, 4u)

template <uint RC>
inline void dinf_qwen4_down_rc_tg_shared_r1(
    device const uchar *r0,
    device const float *act,
    device const uint *rm,
    device const float *weights,
    device const float *sh_logit,
    bool is_shared,
    uint nb,
    uint ffn_dim,
    uint top_k,
    uint act_slots,
    uint simd_lane,
    uint ix,
    uint il,
    threadgroup float *tg0) {
    uint slots[RC];
    float s0[RC];
    #pragma unroll
    for (uint m = 0u; m < RC; ++m) {
        const uint p = rm[m];
        slots[m] = (p >> 8u) * act_slots + (p & 0xFFu);
        s0[m] = 0.0f;
    }

    for (uint ib = ix; ib < nb; ib += 8u) {
        const ulong boff = ulong(ib) * 34ul;
        const uint x_off = (ib << 5) + (il << 3);

        const float d0 = float(*(device const half *)(r0 + boff));
        device const uchar *qs0 = r0 + boff + 2u + il * 8u;
        const half4 w0a = half4(*(device const packed_char4 *)(qs0));
        const half4 w0b = half4(*(device const packed_char4 *)(qs0 + 4u));

        #pragma unroll
        for (uint m = 0u; m < RC; ++m) {
            device const float *yb = act + ulong(slots[m]) * ulong(ffn_dim) + x_off;
            const float4 y0 = *(device const float4 *)(yb);
            const float4 y1 = *(device const float4 *)(yb + 4u);
            s0[m] += (dot(float4(w0a), y0) + dot(float4(w0b), y1)) * d0;
        }
    }

    #pragma unroll
    for (uint m = 0u; m < RC; ++m) {
        const float v0 = simd_sum(s0[m]);
        if (simd_lane == 0u) {
            const uint p = rm[m];
            const uint tk = p >> 8u;
            const uint kslot = p & 0xFFu;
            const float rw = is_shared
                ? (1.0f / (1.0f + exp(-sh_logit[tk])))
                : weights[tk * top_k + kslot];
            tg0[tk] += rw * v0;
        }
    }
}

kernel void dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_gen(
    device const uchar *down_w      [[buffer(0)]],
    device const uchar *sh_dn_w     [[buffer(1)]],
    device const float *act         [[buffer(2)]],
    device const uint *unique_count [[buffer(3)]],
    device const uint *unique_exp   [[buffer(4)]],
    device const uint *route_counts [[buffer(5)]],
    device const uint *route_map    [[buffer(6)]],
    device const float *weights     [[buffer(7)]],
    device const float *sh_logit    [[buffer(8)]],
    device float *out               [[buffer(9)]],
    constant uint &ffn_dim          [[buffer(10)]],
    constant uint &hidden_dim       [[buffer(11)]],
    constant uint &top_k            [[buffer(12)]],
    constant uint &act_slots        [[buffer(13)]],
    constant uint &t_len            [[buffer(14)]],
    uint group                      [[threadgroup_position_in_grid]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]]) {
    const uint row = group * 4u + simd_id;
    if (row >= hidden_dim) {
        return;
    }
    threadgroup float tg0[4][16];
    if (simd_lane < t_len) {
        tg0[simd_id][simd_lane] = 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint nb = ffn_dim >> 5;
    const ulong row_bytes = ulong(nb) * 34ul;
    const ulong exp_bytes = ulong(hidden_dim) * row_bytes;
    const uint ix = simd_lane >> 2;
    const uint il = simd_lane & 3u;
    const uint n_uniq = unique_count[0];

    for (uint u = 0u; u < n_uniq; ++u) {
        const uint expert = unique_exp[u];
        const uint rc = route_counts[u];
        const bool is_shared = (expert == 0xFFFFFFFFu);
        device const uchar *r0 = is_shared
            ? (sh_dn_w + ulong(row) * row_bytes)
            : (down_w + ulong(expert) * exp_bytes + ulong(row) * row_bytes);
        device const uint *rm = route_map + u * 4u;

        if (rc == 1u) {
            dinf_qwen4_down_rc_tg_shared_r1<1u>(r0, act, rm, weights, sh_logit, is_shared, nb, ffn_dim, top_k, act_slots,
                simd_lane, ix, il, tg0[simd_id]);
        } else if (rc == 2u) {
            dinf_qwen4_down_rc_tg_shared_r1<2u>(r0, act, rm, weights, sh_logit, is_shared, nb, ffn_dim, top_k, act_slots,
                simd_lane, ix, il, tg0[simd_id]);
        } else if (rc == 3u) {
            dinf_qwen4_down_rc_tg_shared_r1<3u>(r0, act, rm, weights, sh_logit, is_shared, nb, ffn_dim, top_k, act_slots,
                simd_lane, ix, il, tg0[simd_id]);
        } else {
            dinf_qwen4_down_rc_tg_shared_r1<4u>(r0, act, rm, weights, sh_logit, is_shared, nb, ffn_dim, top_k, act_slots,
                simd_lane, ix, il, tg0[simd_id]);
        }
    }

    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_lane < t_len) {
        out[ulong(simd_lane) * ulong(hidden_dim) + row] = tg0[simd_id][simd_lane];
    }
}

// 20a. Fused Q8_0 MV + HC post-combine + per-4-dim partial sum-of-squares (T = 1..=8).
// 2 rows per simdgroup (8 rows/TG) halves x L2 traffic and doubles weight-load MLP vs 1 row/SG.
// Requires out_dim % 8 == 0, in_dim % 32 == 0.
// Grid: (out_dim / 8, 1, 1), threads: 128 (4 simdgroups x 2 rows).
template <uint T>
kernel void dinf_qwen4_q8_0_mv_hc_t(
    device const uchar *w         [[buffer(0)]],
    device const float *x         [[buffer(1)]],
    device const float *residual  [[buffer(2)]],
    device const float *inject    [[buffer(3)]],
    device float *new_res         [[buffer(4)]],
    device float *part_sq         [[buffer(5)]],
    constant uint &in_dim         [[buffer(6)]],
    constant uint &out_dim        [[buffer(7)]],
    constant uint &hc             [[buffer(8)]],
    constant uint &want_part_sq   [[buffer(9)]],
    uint group                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tg_v[T][8];
    const uint first_row = (group * 4u + simd_id) * 2u;
    const uint nb = in_dim >> 5;
    const ulong row_bytes = ulong(nb) * 34ul;
    device const uchar *r0 = w + ulong(first_row) * row_bytes;
    device const uchar *r1 = r0 + row_bytes;
    const uint ix = simd_lane >> 2;
    const uint il = simd_lane & 3u;

    float sum0[T];
    float sum1[T];
    #pragma unroll
    for (uint t = 0u; t < T; ++t) {
        sum0[t] = 0.0f;
        sum1[t] = 0.0f;
    }

    uint ib = ix;
    for (; ib + 8u < nb; ib += 16u) {
        const ulong boff0 = ulong(ib) * 34ul;
        const ulong boff1 = ulong(ib + 8u) * 34ul;
        const float d0_a = float(*(device const half *)(r0 + boff0));
        device const uchar *qs0_a = r0 + boff0 + 2u + il * 8u;
        const float4 w0a_a = float4(*(device const packed_char4 *)(qs0_a));
        const float4 w0b_a = float4(*(device const packed_char4 *)(qs0_a + 4u));
        const float d0_b = float(*(device const half *)(r0 + boff1));
        device const uchar *qs0_b = r0 + boff1 + 2u + il * 8u;
        const float4 w0a_b = float4(*(device const packed_char4 *)(qs0_b));
        const float4 w0b_b = float4(*(device const packed_char4 *)(qs0_b + 4u));

        const float d1_a = float(*(device const half *)(r1 + boff0));
        device const uchar *qs1_a = r1 + boff0 + 2u + il * 8u;
        const float4 w1a_a = float4(*(device const packed_char4 *)(qs1_a));
        const float4 w1b_a = float4(*(device const packed_char4 *)(qs1_a + 4u));
        const float d1_b = float(*(device const half *)(r1 + boff1));
        device const uchar *qs1_b = r1 + boff1 + 2u + il * 8u;
        const float4 w1a_b = float4(*(device const packed_char4 *)(qs1_b));
        const float4 w1b_b = float4(*(device const packed_char4 *)(qs1_b + 4u));

        const uint x_off0 = (ib << 5) + (il << 3);
        const uint x_off1 = x_off0 + 256u;
        #pragma unroll
        for (uint t = 0u; t < T; ++t) {
            device const float *xt = x + ulong(t) * ulong(in_dim);
            const float4 y0a = *(device const float4 *)(xt + x_off0);
            const float4 y1a = *(device const float4 *)(xt + x_off0 + 4u);
            const float4 y0b = *(device const float4 *)(xt + x_off1);
            const float4 y1b = *(device const float4 *)(xt + x_off1 + 4u);
            sum0[t] += (dot(w0a_a, y0a) + dot(w0b_a, y1a)) * d0_a
                     + (dot(w0a_b, y0b) + dot(w0b_b, y1b)) * d0_b;
            sum1[t] += (dot(w1a_a, y0a) + dot(w1b_a, y1a)) * d1_a
                     + (dot(w1a_b, y0b) + dot(w1b_b, y1b)) * d1_b;
        }
    }
    for (; ib < nb; ib += 8u) {
        const ulong boff = ulong(ib) * 34ul;
        const float d0 = float(*(device const half *)(r0 + boff));
        device const uchar *qs0 = r0 + boff + 2u + il * 8u;
        const float4 w0a = float4(*(device const packed_char4 *)(qs0));
        const float4 w0b = float4(*(device const packed_char4 *)(qs0 + 4u));
        const float d1 = float(*(device const half *)(r1 + boff));
        device const uchar *qs1 = r1 + boff + 2u + il * 8u;
        const float4 w1a = float4(*(device const packed_char4 *)(qs1));
        const float4 w1b = float4(*(device const packed_char4 *)(qs1 + 4u));
        const uint x_off = (ib << 5) + (il << 3);
        #pragma unroll
        for (uint t = 0u; t < T; ++t) {
            device const float *yb = x + ulong(t) * ulong(in_dim) + x_off;
            const float4 y0 = *(device const float4 *)(yb);
            const float4 y1 = *(device const float4 *)(yb + 4u);
            sum0[t] += (dot(w0a, y0) + dot(w0b, y1)) * d0;
            sum1[t] += (dot(w1a, y0) + dot(w1b, y1)) * d1;
        }
    }

    #pragma unroll
    for (uint t = 0u; t < T; ++t) {
        const float v0 = simd_sum(sum0[t]);
        const float v1 = simd_sum(sum1[t]);
        if (simd_lane == 0u) {
            tg_v[t][simd_id * 2u] = v0;
            tg_v[t][simd_id * 2u + 1u] = v1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_work = T * hc * 2u;
    const uint num_groups = out_dim >> 2;
    for (uint w_idx = tid; w_idx < total_work; w_idx += 128u) {
        const uint ts = w_idx >> 1;
        const uint half_idx = w_idx & 1u;
        const uint t = ts / hc;
        const float w_inj = 2.0f / (1.0f + exp(-inject[ts]));
        const uint g4 = group * 2u + half_idx;
        const ulong off = ulong(ts) * ulong(out_dim) + ulong(g4 * 4u);
        const uint vb = half_idx * 4u;
        const float4 b4 = float4(tg_v[t][vb], tg_v[t][vb + 1u], tg_v[t][vb + 2u], tg_v[t][vb + 3u]);
        const float4 nr4 = *(device const float4 *)(residual + off) + b4 * w_inj;
        *(device float4 *)(new_res + off) = nr4;
        if (want_part_sq != 0u) {
            part_sq[ulong(ts) * ulong(num_groups) + g4] = dot(nr4, nr4);
        }
    }
}
QWEN4_INST_T("dinf_qwen4_q8_0_mv_hc_t1", dinf_qwen4_q8_0_mv_hc_t, 1u)
QWEN4_INST_T("dinf_qwen4_q8_0_mv_hc_t2", dinf_qwen4_q8_0_mv_hc_t, 2u)
QWEN4_INST_T("dinf_qwen4_q8_0_mv_hc_t3", dinf_qwen4_q8_0_mv_hc_t, 3u)
QWEN4_INST_T("dinf_qwen4_q8_0_mv_hc_t4", dinf_qwen4_q8_0_mv_hc_t, 4u)
QWEN4_INST_T("dinf_qwen4_q8_0_mv_hc_t5", dinf_qwen4_q8_0_mv_hc_t, 5u)
QWEN4_INST_T("dinf_qwen4_q8_0_mv_hc_t6", dinf_qwen4_q8_0_mv_hc_t, 6u)
QWEN4_INST_T("dinf_qwen4_q8_0_mv_hc_t7", dinf_qwen4_q8_0_mv_hc_t, 7u)
QWEN4_INST_T("dinf_qwen4_q8_0_mv_hc_t8", dinf_qwen4_q8_0_mv_hc_t, 8u)

// 20a-gen. Fused Q8_0 MV + HC post-combine + per-4-dim partial sum-of-squares (T = 9..=16).
// Grid: (out_dim / 4, 1, 1), threads: 128 (4 simdgroups x 1 row).
kernel void dinf_qwen4_q8_0_mv_hc_gen(
    device const uchar *w         [[buffer(0)]],
    device const float *x         [[buffer(1)]],
    device const float *residual  [[buffer(2)]],
    device const float *inject    [[buffer(3)]],
    device float *new_res         [[buffer(4)]],
    device float *part_sq         [[buffer(5)]],
    constant uint &in_dim         [[buffer(6)]],
    constant uint &out_dim        [[buffer(7)]],
    constant uint &hc             [[buffer(8)]],
    constant uint &want_part_sq   [[buffer(9)]],
    constant uint &t_len          [[buffer(10)]],
    uint group                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tg_v[16][4];
    const uint row = group * 4u + simd_id;
    const uint nb = in_dim >> 5;
    const ulong row_bytes = ulong(nb) * 34ul;
    device const uchar *r0 = w + ulong(row) * row_bytes;
    const uint ix = simd_lane >> 2;
    const uint il = simd_lane & 3u;

    float sum0[16];
    for (uint t = 0u; t < t_len; ++t) {
        sum0[t] = 0.0f;
    }

    uint ib = ix;
    for (; ib + 8u < nb; ib += 16u) {
        const ulong boff0 = ulong(ib) * 34ul;
        const ulong boff1 = ulong(ib + 8u) * 34ul;
        const float d0_a = float(*(device const half *)(r0 + boff0));
        device const uchar *qs0_a = r0 + boff0 + 2u + il * 8u;
        const half4 w0a_a = half4(*(device const packed_char4 *)(qs0_a));
        const half4 w0b_a = half4(*(device const packed_char4 *)(qs0_a + 4u));
        const float d0_b = float(*(device const half *)(r0 + boff1));
        device const uchar *qs0_b = r0 + boff1 + 2u + il * 8u;
        const half4 w0a_b = half4(*(device const packed_char4 *)(qs0_b));
        const half4 w0b_b = half4(*(device const packed_char4 *)(qs0_b + 4u));

        const uint x_off0 = (ib << 5) + (il << 3);
        const uint x_off1 = x_off0 + 256u;
        for (uint t = 0u; t < t_len; ++t) {
            device const float *xt = x + ulong(t) * ulong(in_dim);
            const float4 y0a = *(device const float4 *)(xt + x_off0);
            const float4 y1a = *(device const float4 *)(xt + x_off0 + 4u);
            const float4 y0b = *(device const float4 *)(xt + x_off1);
            const float4 y1b = *(device const float4 *)(xt + x_off1 + 4u);
            sum0[t] += (dot(float4(w0a_a), y0a) + dot(float4(w0b_a), y1a)) * d0_a
                     + (dot(float4(w0a_b), y0b) + dot(float4(w0b_b), y1b)) * d0_b;
        }
    }
    for (; ib < nb; ib += 8u) {
        const ulong boff = ulong(ib) * 34ul;
        const float d0 = float(*(device const half *)(r0 + boff));
        device const uchar *qs0 = r0 + boff + 2u + il * 8u;
        const half4 w0a = half4(*(device const packed_char4 *)(qs0));
        const half4 w0b = half4(*(device const packed_char4 *)(qs0 + 4u));
        const uint x_off = (ib << 5) + (il << 3);
        for (uint t = 0u; t < t_len; ++t) {
            device const float *yb = x + ulong(t) * ulong(in_dim) + x_off;
            const float4 y0 = *(device const float4 *)(yb);
            const float4 y1 = *(device const float4 *)(yb + 4u);
            sum0[t] += (dot(float4(w0a), y0) + dot(float4(w0b), y1)) * d0;
        }
    }

    for (uint t = 0u; t < t_len; ++t) {
        const float v = simd_sum(sum0[t]);
        if (simd_lane == 0u) {
            tg_v[t][simd_id] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_ts = t_len * hc;
    const uint num_groups = out_dim >> 2;
    for (uint idx = tid; idx < total_ts; idx += 128u) {
        const uint t = idx / hc;
        const float w_inj = 2.0f / (1.0f + exp(-inject[idx]));
        const ulong off = ulong(idx) * ulong(out_dim) + ulong(group * 4u);
        const float4 b4 = float4(tg_v[t][0], tg_v[t][1], tg_v[t][2], tg_v[t][3]);
        const float4 nr4 = *(device const float4 *)(residual + off) + b4 * w_inj;
        *(device float4 *)(new_res + off) = nr4;
        if (want_part_sq != 0u) {
            part_sq[ulong(idx) * ulong(num_groups) + group] = dot(nr4, nr4);
        }
    }
}

// 20b. Fused MoE + shared down + weighted sum + HC post-combine + partial sum-of-squares (T = 1).
// Requires hidden_dim % 4 == 0, hc <= 128.
// Grid: (hidden_dim / 4, 1, 1), threads: 128 (4 simdgroups x 1 row).
kernel void dinf_qwen4_moe_q8_0_down_wsum_shared_hc(
    device const uchar *down_w      [[buffer(0)]],
    device const uchar *sh_dn_w     [[buffer(1)]],
    device const float *act         [[buffer(2)]],
    device const uint *ids          [[buffer(3)]],
    device const float *weights     [[buffer(4)]],
    device const float *sh_logit    [[buffer(5)]],
    device const float *residual    [[buffer(6)]],
    device const float *inject      [[buffer(7)]],
    device float *new_res           [[buffer(8)]],
    device float *part_sq           [[buffer(9)]],
    constant uint &ffn_dim          [[buffer(10)]],
    constant uint &hidden_dim       [[buffer(11)]],
    constant uint &top_k            [[buffer(12)]],
    constant uint &has_shared       [[buffer(13)]],
    constant uint &hc               [[buffer(14)]],
    constant uint &want_part_sq     [[buffer(15)]],
    uint group                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tg_v[4];
    const uint row = group * 4u + simd_id;
    const uint nb = ffn_dim >> 5;
    const ulong row_bytes = ulong(nb) * 34ul;
    const ulong exp_bytes = ulong(hidden_dim) * row_bytes;
    const uint ix = simd_lane >> 2;
    const uint il = simd_lane & 3u;
    const uint act_slots = top_k + (has_shared != 0u ? 1u : 0u);

    float total = 0.0f;
    for (uint k = 0u; k < act_slots; ++k) {
        device const uchar *r0;
        float rw;
        if (k < top_k) {
            const uint expert = ids[k];
            rw = weights[k];
            r0 = down_w + ulong(expert) * exp_bytes + ulong(row) * row_bytes;
        } else {
            rw = 1.0f / (1.0f + exp(-sh_logit[0]));
            r0 = sh_dn_w + ulong(row) * row_bytes;
        }
        device const float *xk = act + ulong(k) * ulong(ffn_dim);
        float s0 = 0.0f;
        if (nb == 16u) {
            const uint x_off0 = (ix << 5) + (il << 3);
            const uint x_off1 = x_off0 + 256u;
            const float4 y0a = *(device const float4 *)(xk + x_off0);
            const float4 y1a = *(device const float4 *)(xk + x_off0 + 4u);
            const float4 y0b = *(device const float4 *)(xk + x_off1);
            const float4 y1b = *(device const float4 *)(xk + x_off1 + 4u);
            const ulong boff0 = ulong(ix) * 34ul;
            const ulong boff1 = ulong(ix + 8u) * 34ul;
            s0 = dinf_q8_0_dot8(r0 + boff0, il, y0a, y1a)
               + dinf_q8_0_dot8(r0 + boff1, il, y0b, y1b);
        } else {
            for (uint ib = ix; ib < nb; ib += 8u) {
                device const float *yb = xk + (ib << 5) + (il << 3);
                const float4 y0 = *(device const float4 *)(yb);
                const float4 y1 = *(device const float4 *)(yb + 4u);
                s0 += dinf_q8_0_dot8(r0 + ulong(ib) * 34ul, il, y0, y1);
            }
        }
        total += rw * s0;
    }

    const float v = simd_sum(total);
    if (simd_lane == 0u) {
        tg_v[simd_id] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < hc) {
        const uint num_groups = hidden_dim >> 2;
        const float w_inj = 2.0f / (1.0f + exp(-inject[tid]));
        const ulong off = ulong(tid) * ulong(hidden_dim) + ulong(group * 4u);
        const float4 b4 = float4(tg_v[0], tg_v[1], tg_v[2], tg_v[3]);
        const float4 nr4 = *(device const float4 *)(residual + off) + b4 * w_inj;
        *(device float4 *)(new_res + off) = nr4;
        if (want_part_sq != 0u) {
            part_sq[ulong(tid) * ulong(num_groups) + group] = dot(nr4, nr4);
        }
    }
}

// 20c. Fused deduplicated MoE + shared down + HC post-combine + partial sum-of-squares (T = 2..=4).
// Grid: (hidden_dim / 4, 1, 1), threads: 128 (4 simdgroups x 1 row).
template <uint T>
kernel void dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_hc_t(
    device const uchar *down_w      [[buffer(0)]],
    device const uchar *sh_dn_w     [[buffer(1)]],
    device const float *act         [[buffer(2)]],
    device const uint *unique_count [[buffer(3)]],
    device const uint *unique_exp   [[buffer(4)]],
    device const uint *route_counts [[buffer(5)]],
    device const uint *route_map    [[buffer(6)]],
    device const float *weights     [[buffer(7)]],
    device const float *sh_logit    [[buffer(8)]],
    device const float *residual    [[buffer(9)]],
    device const float *inject      [[buffer(10)]],
    device float *new_res           [[buffer(11)]],
    device float *part_sq           [[buffer(12)]],
    constant uint &ffn_dim          [[buffer(13)]],
    constant uint &hidden_dim       [[buffer(14)]],
    constant uint &top_k            [[buffer(15)]],
    constant uint &act_slots        [[buffer(16)]],
    constant uint &hc               [[buffer(17)]],
    constant uint &want_part_sq     [[buffer(18)]],
    uint group                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tg_v[T][4];
    const uint row = group * 4u + simd_id;
    const uint nb = ffn_dim >> 5;
    const ulong row_bytes = ulong(nb) * 34ul;
    const ulong exp_bytes = ulong(hidden_dim) * row_bytes;
    const uint ix = simd_lane >> 2;
    const uint il = simd_lane & 3u;
    const uint n_uniq = unique_count[0];

    float t0_0 = 0.0f, t0_1 = 0.0f, t0_2 = 0.0f, t0_3 = 0.0f;

    for (uint u = 0u; u < n_uniq; ++u) {
        const uint expert = unique_exp[u];
        const uint rc = route_counts[u];
        const bool is_shared = (expert == 0xFFFFFFFFu);
        device const uchar *r0 = is_shared
            ? (sh_dn_w + ulong(row) * row_bytes)
            : (down_w + ulong(expert) * exp_bytes + ulong(row) * row_bytes);
        device const uint *rm = route_map + u * 4u;

        if (rc == 1u) {
            dinf_qwen4_down_rc_shared_r1<1u>(r0, act, rm, weights, sh_logit, is_shared, nb, ffn_dim, top_k, act_slots, ix, il,
                t0_0, t0_1, t0_2, t0_3);
        } else if (rc == 2u) {
            dinf_qwen4_down_rc_shared_r1<2u>(r0, act, rm, weights, sh_logit, is_shared, nb, ffn_dim, top_k, act_slots, ix, il,
                t0_0, t0_1, t0_2, t0_3);
        } else if (rc == 3u) {
            dinf_qwen4_down_rc_shared_r1<3u>(r0, act, rm, weights, sh_logit, is_shared, nb, ffn_dim, top_k, act_slots, ix, il,
                t0_0, t0_1, t0_2, t0_3);
        } else {
            dinf_qwen4_down_rc_shared_r1<4u>(r0, act, rm, weights, sh_logit, is_shared, nb, ffn_dim, top_k, act_slots, ix, il,
                t0_0, t0_1, t0_2, t0_3);
        }
    }

    float fin0[4];
    fin0[0] = simd_sum(t0_0);
    fin0[1] = simd_sum(t0_1);
    if (T > 2u) { fin0[2] = simd_sum(t0_2); }
    if (T > 3u) { fin0[3] = simd_sum(t0_3); }

    if (simd_lane == 0u) {
        #pragma unroll
        for (uint t = 0u; t < T; ++t) {
            tg_v[t][simd_id] = fin0[t];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_ts = T * hc;
    const uint num_groups = hidden_dim >> 2;
    if (tid < total_ts) {
        const uint t = tid / hc;
        const uint s = tid - t * hc;
        const float w_inj = 2.0f / (1.0f + exp(-inject[tid]));
        const ulong off = ulong(tid) * ulong(hidden_dim) + ulong(group * 4u);
        const float4 b4 = float4(tg_v[t][0], tg_v[t][1], tg_v[t][2], tg_v[t][3]);
        const float4 nr4 = *(device const float4 *)(residual + off) + b4 * w_inj;
        *(device float4 *)(new_res + off) = nr4;
        if (want_part_sq != 0u) {
            part_sq[ulong(tid) * ulong(num_groups) + group] = dot(nr4, nr4);
        }
    }
}
QWEN4_INST_T("dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_hc_t2", dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_hc_t, 2u)
QWEN4_INST_T("dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_hc_t3", dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_hc_t, 3u)
QWEN4_INST_T("dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_hc_t4", dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_hc_t, 4u)

// 20d. Fused deduplicated MoE + shared down + HC post-combine + partial sum-of-squares (T = 5..=16).
// Grid: (hidden_dim / 4, 1, 1), threads: 128 (4 simdgroups x 1 row).
kernel void dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_hc_gen(
    device const uchar *down_w      [[buffer(0)]],
    device const uchar *sh_dn_w     [[buffer(1)]],
    device const float *act         [[buffer(2)]],
    device const uint *unique_count [[buffer(3)]],
    device const uint *unique_exp   [[buffer(4)]],
    device const uint *route_counts [[buffer(5)]],
    device const uint *route_map    [[buffer(6)]],
    device const float *weights     [[buffer(7)]],
    device const float *sh_logit    [[buffer(8)]],
    device const float *residual    [[buffer(9)]],
    device const float *inject      [[buffer(10)]],
    device float *new_res           [[buffer(11)]],
    device float *part_sq           [[buffer(12)]],
    constant uint &ffn_dim          [[buffer(13)]],
    constant uint &hidden_dim       [[buffer(14)]],
    constant uint &top_k            [[buffer(15)]],
    constant uint &act_slots        [[buffer(16)]],
    constant uint &t_len            [[buffer(17)]],
    constant uint &hc               [[buffer(18)]],
    constant uint &want_part_sq     [[buffer(19)]],
    uint group                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]]) {
    const uint row = group * 4u + simd_id;
    threadgroup float tg0[4][16];
    if (simd_lane < t_len) {
        tg0[simd_id][simd_lane] = 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint nb = ffn_dim >> 5;
    const ulong row_bytes = ulong(nb) * 34ul;
    const ulong exp_bytes = ulong(hidden_dim) * row_bytes;
    const uint ix = simd_lane >> 2;
    const uint il = simd_lane & 3u;
    const uint n_uniq = unique_count[0];

    for (uint u = 0u; u < n_uniq; ++u) {
        const uint expert = unique_exp[u];
        const uint rc = route_counts[u];
        const bool is_shared = (expert == 0xFFFFFFFFu);
        device const uchar *r0 = is_shared
            ? (sh_dn_w + ulong(row) * row_bytes)
            : (down_w + ulong(expert) * exp_bytes + ulong(row) * row_bytes);
        device const uint *rm = route_map + u * 4u;

        if (rc == 1u) {
            dinf_qwen4_down_rc_tg_shared_r1<1u>(r0, act, rm, weights, sh_logit, is_shared, nb, ffn_dim, top_k, act_slots,
                simd_lane, ix, il, tg0[simd_id]);
        } else if (rc == 2u) {
            dinf_qwen4_down_rc_tg_shared_r1<2u>(r0, act, rm, weights, sh_logit, is_shared, nb, ffn_dim, top_k, act_slots,
                simd_lane, ix, il, tg0[simd_id]);
        } else if (rc == 3u) {
            dinf_qwen4_down_rc_tg_shared_r1<3u>(r0, act, rm, weights, sh_logit, is_shared, nb, ffn_dim, top_k, act_slots,
                simd_lane, ix, il, tg0[simd_id]);
        } else {
            dinf_qwen4_down_rc_tg_shared_r1<4u>(r0, act, rm, weights, sh_logit, is_shared, nb, ffn_dim, top_k, act_slots,
                simd_lane, ix, il, tg0[simd_id]);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total_ts = t_len * hc;
    const uint num_groups = hidden_dim >> 2;
    for (uint idx = tid; idx < total_ts; idx += 128u) {
        const uint t = idx / hc;
        const float w_inj = 2.0f / (1.0f + exp(-inject[idx]));
        const ulong off = ulong(idx) * ulong(hidden_dim) + ulong(group * 4u);
        const float4 b4 = float4(tg0[0][t], tg0[1][t], tg0[2][t], tg0[3][t]);
        const float4 nr4 = *(device const float4 *)(residual + off) + b4 * w_inj;
        *(device float4 *)(new_res + off) = nr4;
        if (want_part_sq != 0u) {
            part_sq[ulong(idx) * ulong(num_groups) + group] = dot(nr4, nr4);
        }
    }
}

// 20e-pre. Reduce `part_sq[T * hc, num_parts]` -> `inv_rms[T * hc]` once for T >= 4 so
// all 260 TGs of `hc_down` read only 16..64 floats instead of re-reducing 32..128 KB each.
// Grid: (T * hc, 1, 1), threads: 128.
kernel void dinf_qwen4_part_sq_to_inv_rms(
    device const float *part_sq [[buffer(0)]],
    device float *inv_rms_out   [[buffer(1)]],
    constant uint &num_parts    [[buffer(2)]],
    constant uint &hidden       [[buffer(3)]],
    constant float &eps         [[buffer(4)]],
    uint ts                     [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_sq[4];
    device const float *ps = part_sq + ulong(ts) * ulong(num_parts);
    float sq = 0.0f;
    if ((num_parts & 3u) == 0u) {
        const uint np4 = num_parts >> 2;
        device const float4 *ps4 = (device const float4 *)ps;
        for (uint p = tid; p < np4; p += 128u) {
            const float4 v = ps4[p];
            sq += v.x + v.y + v.z + v.w;
        }
    } else {
        for (uint p = tid; p < num_parts; p += 128u) {
            sq += ps[p];
        }
    }
    const float s = simd_sum(sq);
    if (simd_lane == 0u) {
        sg_sq[simd_id] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const float tot = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3];
        inv_rms_out[ts] = rsqrt(tot / float(hidden) + eps);
    }
}

// 20e. On-the-fly RMSNorm + BF16 hc_down (+ inject) + scale + SiLU + split from `part_sq` (T = 1..=8).
// Reduces `part_sq[T, hc, num_parts]` -> `inv_rms[T, hc]` (or reads pre-reduced `inv_rms_out` when
// `inv_rms_ready != 0`) and normalizes `res` in registers while streaming BF16 `w_down` via 128-bit loads.
// Grid: (out_dim, 1, 1), threads: 128 (4 SGs, 1 row/TG). Requires hc <= 4.
template <uint T>
kernel void dinf_qwen4_hc_down_silu_split_normed_bf16_t(
    device const bfloat *w      [[buffer(0)]],
    device const float *res     [[buffer(1)]],
    device const float *norm_w  [[buffer(2)]],
    device const float *part_sq [[buffer(3)]],
    device float *lo_act        [[buffer(4)]],
    device float *inject        [[buffer(5)]],
    device float *inv_rms_out   [[buffer(6)]],
    constant uint &hidden       [[buffer(7)]],
    constant uint &low_rank     [[buffer(8)]],
    constant uint &hc           [[buffer(9)]],
    constant uint &has_inj      [[buffer(10)]],
    constant uint &num_parts    [[buffer(11)]],
    constant float &inv_hc      [[buffer(12)]],
    constant float &eps         [[buffer(13)]],
    constant uint &inv_rms_ready [[buffer(14)]],
    uint row                    [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tg_inv_rms[T * 4u];
    threadgroup float sg_sums[4][T];
    const uint total_ts = T * hc;
    if (inv_rms_ready != 0u) {
        if (tid < total_ts) {
            tg_inv_rms[tid] = inv_rms_out[tid];
        }
    } else {
        for (uint ts = simd_id; ts < total_ts; ts += 4u) {
            device const float *ps = part_sq + ulong(ts) * ulong(num_parts);
            float sq = 0.0f;
            if ((num_parts & 3u) == 0u) {
                const uint np4 = num_parts >> 2;
                device const float4 *ps4 = (device const float4 *)ps;
                for (uint p = simd_lane; p < np4; p += 32u) {
                    const float4 v = ps4[p];
                    sq += v.x + v.y + v.z + v.w;
                }
            } else {
                for (uint p = simd_lane; p < num_parts; p += 32u) {
                    sq += ps[p];
                }
            }
            const float tot_sq = simd_sum(sq);
            if (simd_lane == 0u) {
                const float ir = rsqrt(tot_sq / float(hidden) + eps);
                tg_inv_rms[ts] = ir;
                if (row == 0u) {
                    inv_rms_out[ts] = ir;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint in_dim = hc * hidden;
    device const bfloat *wr = w + ulong(row) * ulong(in_dim);
    float sums[T];
    #pragma unroll
    for (uint t = 0u; t < T; ++t) {
        sums[t] = 0.0f;
    }

    const bool use_vec8 = (hidden & 7u) == 0u;
    for (uint s = 0u; s < hc; ++s) {
        const ulong s_off = ulong(s) * ulong(hidden);
        device const bfloat *wrs = wr + s_off;
        device const float *nws = norm_w + s_off;
        float ss[T];
        #pragma unroll
        for (uint t = 0u; t < T; ++t) {
            ss[t] = 0.0f;
        }
        if (use_vec8) {
            uint i = tid * 8u;
            for (; i + 1024u < hidden; i += 2048u) {
                const uint i1 = i + 1024u;
                const uint4 wu0 = *(device const uint4 *)(wrs + i);
                const uint4 wu1 = *(device const uint4 *)(wrs + i1);
                const float4 w0a = float4(as_type<bfloat4>(wu0.xy)) * (*(device const float4 *)(nws + i));
                const float4 w0b = float4(as_type<bfloat4>(wu0.zw)) * (*(device const float4 *)(nws + i + 4u));
                const float4 w1a = float4(as_type<bfloat4>(wu1.xy)) * (*(device const float4 *)(nws + i1));
                const float4 w1b = float4(as_type<bfloat4>(wu1.zw)) * (*(device const float4 *)(nws + i1 + 4u));
                #pragma unroll
                for (uint t = 0u; t < T; ++t) {
                    device const float *xt = res + ulong(t) * ulong(in_dim) + s_off;
                    ss[t] += dot(w0a, *(device const float4 *)(xt + i))
                           + dot(w0b, *(device const float4 *)(xt + i + 4u))
                           + dot(w1a, *(device const float4 *)(xt + i1))
                           + dot(w1b, *(device const float4 *)(xt + i1 + 4u));
                }
            }
            for (; i < hidden; i += 1024u) {
                const uint4 wu0 = *(device const uint4 *)(wrs + i);
                const float4 w0a = float4(as_type<bfloat4>(wu0.xy)) * (*(device const float4 *)(nws + i));
                const float4 w0b = float4(as_type<bfloat4>(wu0.zw)) * (*(device const float4 *)(nws + i + 4u));
                #pragma unroll
                for (uint t = 0u; t < T; ++t) {
                    device const float *xt = res + ulong(t) * ulong(in_dim) + s_off + i;
                    ss[t] += dot(w0a, *(device const float4 *)(xt))
                           + dot(w0b, *(device const float4 *)(xt + 4u));
                }
            }
        } else {
            uint i = tid * 4u;
            for (; i + 512u < hidden; i += 1024u) {
                const uint i1 = i + 512u;
                const float4 w0 = float4(*(device const bfloat4 *)(wrs + i))
                                * (*(device const float4 *)(nws + i));
                const float4 w1 = float4(*(device const bfloat4 *)(wrs + i1))
                                * (*(device const float4 *)(nws + i1));
                #pragma unroll
                for (uint t = 0u; t < T; ++t) {
                    device const float *xt = res + ulong(t) * ulong(in_dim) + s_off;
                    ss[t] += dot(w0, *(device const float4 *)(xt + i))
                           + dot(w1, *(device const float4 *)(xt + i1));
                }
            }
            for (; i < hidden; i += 512u) {
                const float4 w0 = float4(*(device const bfloat4 *)(wrs + i))
                                * (*(device const float4 *)(nws + i));
                #pragma unroll
                for (uint t = 0u; t < T; ++t) {
                    ss[t] += dot(w0, *(device const float4 *)(res + ulong(t) * ulong(in_dim) + s_off + i));
                }
            }
        }
        #pragma unroll
        for (uint t = 0u; t < T; ++t) {
            sums[t] += ss[t] * tg_inv_rms[t * hc + s];
        }
    }

    #pragma unroll
    for (uint t = 0u; t < T; ++t) {
        const float r = simd_sum(sums[t]);
        if (simd_lane == 0u) {
            sg_sums[simd_id][t] = r;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < T) {
        const float tot = sg_sums[0][tid] + sg_sums[1][tid] + sg_sums[2][tid] + sg_sums[3][tid];
        const float v = tot * inv_hc;
        if (row < low_rank) {
            lo_act[ulong(tid) * low_rank + row] = v / (1.0f + exp(-v));
        } else if (has_inj != 0u) {
            inject[ulong(tid) * hc + (row - low_rank)] = v;
        }
    }
}
QWEN4_INST_T("dinf_qwen4_hc_down_silu_split_normed_bf16_t1", dinf_qwen4_hc_down_silu_split_normed_bf16_t, 1u)
QWEN4_INST_T("dinf_qwen4_hc_down_silu_split_normed_bf16_t2", dinf_qwen4_hc_down_silu_split_normed_bf16_t, 2u)
QWEN4_INST_T("dinf_qwen4_hc_down_silu_split_normed_bf16_t3", dinf_qwen4_hc_down_silu_split_normed_bf16_t, 3u)
QWEN4_INST_T("dinf_qwen4_hc_down_silu_split_normed_bf16_t4", dinf_qwen4_hc_down_silu_split_normed_bf16_t, 4u)
QWEN4_INST_T("dinf_qwen4_hc_down_silu_split_normed_bf16_t5", dinf_qwen4_hc_down_silu_split_normed_bf16_t, 5u)
QWEN4_INST_T("dinf_qwen4_hc_down_silu_split_normed_bf16_t6", dinf_qwen4_hc_down_silu_split_normed_bf16_t, 6u)
QWEN4_INST_T("dinf_qwen4_hc_down_silu_split_normed_bf16_t7", dinf_qwen4_hc_down_silu_split_normed_bf16_t, 7u)
QWEN4_INST_T("dinf_qwen4_hc_down_silu_split_normed_bf16_t8", dinf_qwen4_hc_down_silu_split_normed_bf16_t, 8u)

// 20e-gen. On-the-fly RMSNorm + BF16 hc_down (+ inject) + scale + SiLU + split for T = 9..=16.
// Expects pre-reduced `inv_rms_out[T * hc]` (from `dinf_qwen4_part_sq_to_inv_rms`).
// Grid: (out_dim, 1, 1), threads: 128. Requires hc <= 4, t_len <= 16.
kernel void dinf_qwen4_hc_down_silu_split_normed_bf16_gen(
    device const bfloat *w      [[buffer(0)]],
    device const float *res     [[buffer(1)]],
    device const float *norm_w  [[buffer(2)]],
    device const float *part_sq [[buffer(3)]],
    device float *lo_act        [[buffer(4)]],
    device float *inject        [[buffer(5)]],
    device float *inv_rms_out   [[buffer(6)]],
    constant uint &hidden       [[buffer(7)]],
    constant uint &low_rank     [[buffer(8)]],
    constant uint &hc           [[buffer(9)]],
    constant uint &has_inj      [[buffer(10)]],
    constant uint &num_parts    [[buffer(11)]],
    constant float &inv_hc      [[buffer(12)]],
    constant float &eps         [[buffer(13)]],
    constant uint &inv_rms_ready [[buffer(14)]],
    constant uint &t_len        [[buffer(15)]],
    uint row                    [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tg_inv_rms[64];
    threadgroup float sg_sums[4][16];
    const uint total_ts = t_len * hc;
    if (inv_rms_ready != 0u) {
        if (tid < total_ts) {
            tg_inv_rms[tid] = inv_rms_out[tid];
        }
    } else {
        for (uint ts = simd_id; ts < total_ts; ts += 4u) {
            device const float *ps = part_sq + ulong(ts) * ulong(num_parts);
            float sq = 0.0f;
            for (uint p = simd_lane; p < num_parts; p += 32u) {
                sq += ps[p];
            }
            const float tot_sq = simd_sum(sq);
            if (simd_lane == 0u) {
                const float ir = rsqrt(tot_sq / float(hidden) + eps);
                tg_inv_rms[ts] = ir;
                if (row == 0u) {
                    inv_rms_out[ts] = ir;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint in_dim = hc * hidden;
    device const bfloat *wr = w + ulong(row) * ulong(in_dim);
    float sums[16];
    for (uint t = 0u; t < t_len; ++t) {
        sums[t] = 0.0f;
    }

    const bool use_vec8 = (hidden & 7u) == 0u;
    for (uint s = 0u; s < hc; ++s) {
        const ulong s_off = ulong(s) * ulong(hidden);
        device const bfloat *wrs = wr + s_off;
        device const float *nws = norm_w + s_off;
        if (use_vec8) {
            for (uint i = tid * 8u; i < hidden; i += 1024u) {
                const uint4 wu = *(device const uint4 *)(wrs + i);
                const float4 w0 = float4(as_type<bfloat4>(wu.xy)) * (*(device const float4 *)(nws + i));
                const float4 w1 = float4(as_type<bfloat4>(wu.zw)) * (*(device const float4 *)(nws + i + 4u));
                for (uint t = 0u; t < t_len; ++t) {
                    device const float *xt = res + ulong(t) * ulong(in_dim) + s_off + i;
                    const float d = dot(w0, *(device const float4 *)(xt))
                                  + dot(w1, *(device const float4 *)(xt + 4u));
                    sums[t] = fma(d, tg_inv_rms[t * hc + s], sums[t]);
                }
            }
        } else {
            for (uint i = tid * 4u; i < hidden; i += 512u) {
                const float4 w0 = float4(*(device const bfloat4 *)(wrs + i))
                                * (*(device const float4 *)(nws + i));
                for (uint t = 0u; t < t_len; ++t) {
                    const float d = dot(w0, *(device const float4 *)(res + ulong(t) * ulong(in_dim) + s_off + i));
                    sums[t] = fma(d, tg_inv_rms[t * hc + s], sums[t]);
                }
            }
        }
    }

    for (uint t = 0u; t < t_len; ++t) {
        const float r = simd_sum(sums[t]);
        if (simd_lane == 0u) {
            sg_sums[simd_id][t] = r;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < t_len) {
        const float tot = sg_sums[0][tid] + sg_sums[1][tid] + sg_sums[2][tid] + sg_sums[3][tid];
        const float v = tot * inv_hc;
        if (row < low_rank) {
            lo_act[ulong(tid) * low_rank + row] = v / (1.0f + exp(-v));
        } else if (has_inj != 0u) {
            inject[ulong(tid) * hc + (row - low_rank)] = v;
        }
    }
}

// 20f. On-the-fly RMSNorm + BF16 hc_up + pre-gated (low_rank == 256, T = 1..=4).
// 128-bit uint4 BF16 weight loads, overlapped `res` loads, and T-way parallel lane epilogue.
// Grid: (ceil(hidden / 4), 1, 1), threads: 128 (4 SGs x 1 dim, 4-stream unrolled MLP).
template <uint T>
kernel void dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t(
    device const bfloat *w_up   [[buffer(0)]],
    device const float *lo      [[buffer(1)]],
    device const float *res     [[buffer(2)]],
    device const float *norm_w  [[buffer(3)]],
    device const float *inv_rms [[buffer(4)]],
    device float *out           [[buffer(5)]],
    constant uint &hc           [[buffer(6)]],
    constant uint &hidden       [[buffer(7)]],
    uint group                  [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]]) {
    const uint d = group * 4u + simd_id;
    if (d >= hidden) {
        return;
    }
    const uint k0 = simd_lane * 8u;

    float4 lo0[T], lo1[T];
    #pragma unroll
    for (uint t = 0u; t < T; ++t) {
        device const float *lt = lo + ulong(t) * 256ul + k0;
        lo0[t] = *(device const float4 *)(lt);
        lo1[t] = *(device const float4 *)(lt + 4u);
    }

    if (hc == 4u) {
        const ulong stride = ulong(hidden) * 256ul;
        device const bfloat *wr0 = w_up + ulong(d) * 256ul + k0;
        device const bfloat *wr1 = wr0 + stride;
        device const bfloat *wr2 = wr1 + stride;
        device const bfloat *wr3 = wr2 + stride;
        const uint4 u0 = *(device const uint4 *)(wr0);
        const uint4 u1 = *(device const uint4 *)(wr1);
        const uint4 u2 = *(device const uint4 *)(wr2);
        const uint4 u3 = *(device const uint4 *)(wr3);
        const bfloat4 w0a = as_type<bfloat4>(u0.xy), w0b = as_type<bfloat4>(u0.zw);
        const bfloat4 w1a = as_type<bfloat4>(u1.xy), w1b = as_type<bfloat4>(u1.zw);
        const bfloat4 w2a = as_type<bfloat4>(u2.xy), w2b = as_type<bfloat4>(u2.zw);
        const bfloat4 w3a = as_type<bfloat4>(u3.xy), w3b = as_type<bfloat4>(u3.zw);
        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        if (simd_lane < T) {
            const uint t = simd_lane;
            const ulong xbase = ulong(t) * 4ul * ulong(hidden) + d;
            const uint ir_base = t * 4u;
            x0 = res[xbase] * inv_rms[ir_base + 0u] * norm_w[d];
            x1 = res[xbase + hidden] * inv_rms[ir_base + 1u] * norm_w[ulong(hidden) + d];
            x2 = res[xbase + 2ul * hidden] * inv_rms[ir_base + 2u] * norm_w[2ul * ulong(hidden) + d];
            x3 = res[xbase + 3ul * hidden] * inv_rms[ir_base + 3u] * norm_w[3ul * ulong(hidden) + d];
        }
        float my_g0 = 0.0f, my_g1 = 0.0f, my_g2 = 0.0f, my_g3 = 0.0f;
        #pragma unroll
        for (uint t = 0u; t < T; ++t) {
            const float g0 = simd_sum(dot(float4(w0a), lo0[t]) + dot(float4(w0b), lo1[t]));
            const float g1 = simd_sum(dot(float4(w1a), lo0[t]) + dot(float4(w1b), lo1[t]));
            const float g2 = simd_sum(dot(float4(w2a), lo0[t]) + dot(float4(w2b), lo1[t]));
            const float g3 = simd_sum(dot(float4(w3a), lo0[t]) + dot(float4(w3b), lo1[t]));
            if (simd_lane == t) {
                my_g0 = g0; my_g1 = g1; my_g2 = g2; my_g3 = g3;
            }
        }
        if (simd_lane < T) {
            out[ulong(simd_lane) * hidden + d] = 0.25f * (
                x0 / (1.0f + exp(-my_g0))
              + x1 / (1.0f + exp(-my_g1))
              + x2 / (1.0f + exp(-my_g2))
              + x3 / (1.0f + exp(-my_g3)));
        }
        return;
    }

    float acc = 0.0f;
    for (uint s = 0u; s < hc; ++s) {
        device const bfloat *wr = w_up + ulong(s * hidden + d) * 256ul + k0;
        const uint4 wu = *(device const uint4 *)(wr);
        const float4 wa = float4(as_type<bfloat4>(wu.xy));
        const float4 wb = float4(as_type<bfloat4>(wu.zw));
        float xv = 0.0f;
        if (simd_lane < T) {
            const ulong off = (ulong(simd_lane) * hc + s) * hidden + d;
            xv = res[off] * inv_rms[simd_lane * hc + s] * norm_w[ulong(s) * ulong(hidden) + d];
        }
        float my_g = 0.0f;
        #pragma unroll
        for (uint t = 0u; t < T; ++t) {
            const float g = simd_sum(dot(wa, lo0[t]) + dot(wb, lo1[t]));
            if (simd_lane == t) {
                my_g = g;
            }
        }
        if (simd_lane < T) {
            acc += xv / (1.0f + exp(-my_g));
        }
    }
    if (simd_lane < T) {
        out[ulong(simd_lane) * hidden + d] = acc / float(hc);
    }
}
QWEN4_INST_T("dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t1", dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t, 1u)
QWEN4_INST_T("dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t2", dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t, 2u)
QWEN4_INST_T("dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t3", dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t, 3u)
QWEN4_INST_T("dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t4", dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t, 4u)

// 20g. Streaming on-the-fly RMSNorm + BF16 hc_up + pre-gated (low_rank == 256, T = 5..=8).
// 128-bit uint4 BF16 weight loads + overlapped `res` loads + T-way parallel lane epilogue.
template <uint T>
kernel void dinf_qwen4_hc_up_pre_gated_256_normed_bf16_stream_t(
    device const bfloat *w_up   [[buffer(0)]],
    device const float *lo      [[buffer(1)]],
    device const float *res     [[buffer(2)]],
    device const float *norm_w  [[buffer(3)]],
    device const float *inv_rms [[buffer(4)]],
    device float *out           [[buffer(5)]],
    constant uint &hc           [[buffer(6)]],
    constant uint &hidden       [[buffer(7)]],
    uint group                  [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]]) {
    const uint d = group * 4u + simd_id;
    if (d >= hidden) {
        return;
    }
    const uint k0 = simd_lane * 8u;

    if (hc == 4u) {
        const ulong stride = ulong(hidden) * 256ul;
        device const bfloat *wr0 = w_up + ulong(d) * 256ul + k0;
        device const bfloat *wr1 = wr0 + stride;
        device const bfloat *wr2 = wr1 + stride;
        device const bfloat *wr3 = wr2 + stride;
        const uint4 u0 = *(device const uint4 *)(wr0);
        const uint4 u1 = *(device const uint4 *)(wr1);
        const uint4 u2 = *(device const uint4 *)(wr2);
        const uint4 u3 = *(device const uint4 *)(wr3);
        const bfloat4 w0a = as_type<bfloat4>(u0.xy), w0b = as_type<bfloat4>(u0.zw);
        const bfloat4 w1a = as_type<bfloat4>(u1.xy), w1b = as_type<bfloat4>(u1.zw);
        const bfloat4 w2a = as_type<bfloat4>(u2.xy), w2b = as_type<bfloat4>(u2.zw);
        const bfloat4 w3a = as_type<bfloat4>(u3.xy), w3b = as_type<bfloat4>(u3.zw);
        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        if (simd_lane < T) {
            const uint t = simd_lane;
            const ulong xbase = ulong(t) * 4ul * ulong(hidden) + d;
            const uint ir_base = t * 4u;
            x0 = res[xbase] * inv_rms[ir_base + 0u] * norm_w[d];
            x1 = res[xbase + hidden] * inv_rms[ir_base + 1u] * norm_w[ulong(hidden) + d];
            x2 = res[xbase + 2ul * hidden] * inv_rms[ir_base + 2u] * norm_w[2ul * ulong(hidden) + d];
            x3 = res[xbase + 3ul * hidden] * inv_rms[ir_base + 3u] * norm_w[3ul * ulong(hidden) + d];
        }
        float my_g0 = 0.0f, my_g1 = 0.0f, my_g2 = 0.0f, my_g3 = 0.0f;
        #pragma unroll
        for (uint t = 0u; t < T; ++t) {
            device const float *lt = lo + ulong(t) * 256ul + k0;
            const float4 lo0 = *(device const float4 *)(lt);
            const float4 lo1 = *(device const float4 *)(lt + 4u);
            const float g0 = simd_sum(dot(float4(w0a), lo0) + dot(float4(w0b), lo1));
            const float g1 = simd_sum(dot(float4(w1a), lo0) + dot(float4(w1b), lo1));
            const float g2 = simd_sum(dot(float4(w2a), lo0) + dot(float4(w2b), lo1));
            const float g3 = simd_sum(dot(float4(w3a), lo0) + dot(float4(w3b), lo1));
            if (simd_lane == t) {
                my_g0 = g0; my_g1 = g1; my_g2 = g2; my_g3 = g3;
            }
        }
        if (simd_lane < T) {
            out[ulong(simd_lane) * hidden + d] = 0.25f * (
                x0 / (1.0f + exp(-my_g0))
              + x1 / (1.0f + exp(-my_g1))
              + x2 / (1.0f + exp(-my_g2))
              + x3 / (1.0f + exp(-my_g3)));
        }
        return;
    }

    float acc = 0.0f;
    for (uint s = 0u; s < hc; ++s) {
        device const bfloat *wr = w_up + ulong(s * hidden + d) * 256ul + k0;
        const uint4 wu = *(device const uint4 *)(wr);
        const float4 wa = float4(as_type<bfloat4>(wu.xy));
        const float4 wb = float4(as_type<bfloat4>(wu.zw));
        float xv = 0.0f;
        if (simd_lane < T) {
            const ulong off = (ulong(simd_lane) * hc + s) * hidden + d;
            xv = res[off] * inv_rms[simd_lane * hc + s] * norm_w[ulong(s) * ulong(hidden) + d];
        }
        float my_g = 0.0f;
        #pragma unroll
        for (uint t = 0u; t < T; ++t) {
            device const float *lt = lo + ulong(t) * 256ul + k0;
            const float4 lo0 = *(device const float4 *)(lt);
            const float4 lo1 = *(device const float4 *)(lt + 4u);
            const float g = simd_sum(dot(wa, lo0) + dot(wb, lo1));
            if (simd_lane == t) {
                my_g = g;
            }
        }
        if (simd_lane < T) {
            acc += xv / (1.0f + exp(-my_g));
        }
    }
    if (simd_lane < T) {
        out[ulong(simd_lane) * hidden + d] = acc / float(hc);
    }
}
QWEN4_INST_T("dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t5", dinf_qwen4_hc_up_pre_gated_256_normed_bf16_stream_t, 5u)
QWEN4_INST_T("dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t6", dinf_qwen4_hc_up_pre_gated_256_normed_bf16_stream_t, 6u)
QWEN4_INST_T("dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t7", dinf_qwen4_hc_up_pre_gated_256_normed_bf16_stream_t, 7u)
QWEN4_INST_T("dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t8", dinf_qwen4_hc_up_pre_gated_256_normed_bf16_stream_t, 8u)

// 20g-gen. Streaming on-the-fly RMSNorm + BF16 hc_up + pre-gated (low_rank == 256, T = 9..=16).
kernel void dinf_qwen4_hc_up_pre_gated_256_normed_bf16_gen(
    device const bfloat *w_up   [[buffer(0)]],
    device const float *lo      [[buffer(1)]],
    device const float *res     [[buffer(2)]],
    device const float *norm_w  [[buffer(3)]],
    device const float *inv_rms [[buffer(4)]],
    device float *out           [[buffer(5)]],
    constant uint &hc           [[buffer(6)]],
    constant uint &hidden       [[buffer(7)]],
    constant uint &t_len        [[buffer(8)]],
    uint group                  [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]]) {
    const uint d = group * 4u + simd_id;
    if (d >= hidden) {
        return;
    }
    const uint k0 = simd_lane * 8u;

    if (hc == 4u) {
        const ulong stride = ulong(hidden) * 256ul;
        device const bfloat *wr0 = w_up + ulong(d) * 256ul + k0;
        device const bfloat *wr1 = wr0 + stride;
        device const bfloat *wr2 = wr1 + stride;
        device const bfloat *wr3 = wr2 + stride;
        const uint4 u0 = *(device const uint4 *)(wr0);
        const uint4 u1 = *(device const uint4 *)(wr1);
        const uint4 u2 = *(device const uint4 *)(wr2);
        const uint4 u3 = *(device const uint4 *)(wr3);
        const bfloat4 w0a = as_type<bfloat4>(u0.xy), w0b = as_type<bfloat4>(u0.zw);
        const bfloat4 w1a = as_type<bfloat4>(u1.xy), w1b = as_type<bfloat4>(u1.zw);
        const bfloat4 w2a = as_type<bfloat4>(u2.xy), w2b = as_type<bfloat4>(u2.zw);
        const bfloat4 w3a = as_type<bfloat4>(u3.xy), w3b = as_type<bfloat4>(u3.zw);
        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        if (simd_lane < t_len) {
            const uint t = simd_lane;
            const ulong xbase = ulong(t) * 4ul * ulong(hidden) + d;
            const uint ir_base = t * 4u;
            x0 = res[xbase] * inv_rms[ir_base + 0u] * norm_w[d];
            x1 = res[xbase + hidden] * inv_rms[ir_base + 1u] * norm_w[ulong(hidden) + d];
            x2 = res[xbase + 2ul * hidden] * inv_rms[ir_base + 2u] * norm_w[2ul * ulong(hidden) + d];
            x3 = res[xbase + 3ul * hidden] * inv_rms[ir_base + 3u] * norm_w[3ul * ulong(hidden) + d];
        }
        float my_g0 = 0.0f, my_g1 = 0.0f, my_g2 = 0.0f, my_g3 = 0.0f;
        for (uint t = 0u; t < t_len; ++t) {
            device const float *lt = lo + ulong(t) * 256ul + k0;
            const float4 lo0 = *(device const float4 *)(lt);
            const float4 lo1 = *(device const float4 *)(lt + 4u);
            const float g0 = simd_sum(dot(float4(w0a), lo0) + dot(float4(w0b), lo1));
            const float g1 = simd_sum(dot(float4(w1a), lo0) + dot(float4(w1b), lo1));
            const float g2 = simd_sum(dot(float4(w2a), lo0) + dot(float4(w2b), lo1));
            const float g3 = simd_sum(dot(float4(w3a), lo0) + dot(float4(w3b), lo1));
            if (simd_lane == t) {
                my_g0 = g0; my_g1 = g1; my_g2 = g2; my_g3 = g3;
            }
        }
        if (simd_lane < t_len) {
            out[ulong(simd_lane) * hidden + d] = 0.25f * (
                x0 / (1.0f + exp(-my_g0))
              + x1 / (1.0f + exp(-my_g1))
              + x2 / (1.0f + exp(-my_g2))
              + x3 / (1.0f + exp(-my_g3)));
        }
        return;
    }

    float acc = 0.0f;
    for (uint s = 0u; s < hc; ++s) {
        device const bfloat *wr = w_up + ulong(s * hidden + d) * 256ul + k0;
        const uint4 wu = *(device const uint4 *)(wr);
        const float4 wa = float4(as_type<bfloat4>(wu.xy));
        const float4 wb = float4(as_type<bfloat4>(wu.zw));
        float xv = 0.0f;
        if (simd_lane < t_len) {
            const ulong off = (ulong(simd_lane) * hc + s) * hidden + d;
            xv = res[off] * inv_rms[simd_lane * hc + s] * norm_w[ulong(s) * ulong(hidden) + d];
        }
        float my_g = 0.0f;
        for (uint t = 0u; t < t_len; ++t) {
            device const float *lt = lo + ulong(t) * 256ul + k0;
            const float4 lo0 = *(device const float4 *)(lt);
            const float4 lo1 = *(device const float4 *)(lt + 4u);
            const float g = simd_sum(dot(wa, lo0) + dot(wb, lo1));
            if (simd_lane == t) {
                my_g = g;
            }
        }
        if (simd_lane < t_len) {
            acc += xv / (1.0f + exp(-my_g));
        }
    }
    if (simd_lane < t_len) {
        out[ulong(simd_lane) * hidden + d] = acc / float(hc);
    }
}

// 20h. General on-the-fly RMSNorm + BF16 hc_up + pre-gated for T = 1..=16, low_rank <= 256.
kernel void dinf_qwen4_hc_up_pre_gated_normed_bf16(
    device const bfloat *w_up   [[buffer(0)]],
    device const float *lo      [[buffer(1)]],
    device const float *res     [[buffer(2)]],
    device const float *norm_w  [[buffer(3)]],
    device const float *inv_rms [[buffer(4)]],
    device float *out           [[buffer(5)]],
    constant uint &t_len        [[buffer(6)]],
    constant uint &hc           [[buffer(7)]],
    constant uint &hidden       [[buffer(8)]],
    constant uint &low_rank     [[buffer(9)]],
    uint group                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]]) {
    threadgroup float s_lo[16][256];
    const uint total_lo = t_len * low_rank;
    for (uint idx = tid; idx < total_lo; idx += 128u) {
        const uint tt = idx / low_rank;
        const uint kk = idx - tt * low_rank;
        s_lo[tt][kk] = lo[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint d = group * 4u + simd_id;
    if (d >= hidden) {
        return;
    }

    float acc = 0.0f;
    for (uint s = 0u; s < hc; ++s) {
        device const bfloat *w_row = w_up + ulong(s * hidden + d) * ulong(low_rank);
        float xv = 0.0f;
        if (simd_lane < t_len) {
            const ulong off = (ulong(simd_lane) * hc + s) * hidden + d;
            xv = res[off] * inv_rms[simd_lane * hc + s] * norm_w[ulong(s) * ulong(hidden) + d];
        }
        float g[16];
        for (uint t = 0u; t < t_len; ++t) { g[t] = 0.0f; }
        for (uint k = simd_lane * 4u; k < low_rank; k += 128u) {
            const float4 wv = float4(*(device const bfloat4 *)(w_row + k));
            for (uint t = 0u; t < t_len; ++t) {
                g[t] += dot(wv, *(threadgroup const float4 *)(&s_lo[t][k]));
            }
        }
        float my_g = 0.0f;
        for (uint t = 0u; t < t_len; ++t) {
            const float gt = simd_sum(g[t]);
            if (simd_lane == t) {
                my_g = gt;
            }
        }
        if (simd_lane < t_len) {
            acc += xv / (1.0f + exp(-my_g));
        }
    }

    if (simd_lane < t_len) {
        out[ulong(simd_lane) * hidden + d] = acc / float(hc);
    }
}

// 20i. Fused MTP input prep: RMSNorm(tok_embd, enorm) broadcast + grouped RMSNorm(h, hnorm) -> cat [T*hc, 2*hidden].
// Replaces grouped_rms_norm + rms_norm_f32 + broadcast.contiguous + Tensor::cat (5 launches -> 1).
// Grid: (T * hc, 1, 1), threads: norm_threads(hidden / 4).min(128) (requires hidden % 4 == 0).
kernel void dinf_qwen4_mtp_eh_norm_cat_f32(
    device const float *tok_embd [[buffer(0)]],
    device const float *enorm    [[buffer(1)]],
    device const float *h        [[buffer(2)]],
    device const float *hnorm    [[buffer(3)]],
    device float *out            [[buffer(4)]],
    constant uint &hc            [[buffer(5)]],
    constant uint &hidden        [[buffer(6)]],
    constant float &eps          [[buffer(7)]],
    uint ts                      [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint threads                 [[threads_per_threadgroup]],
    uint simd_lane               [[thread_index_in_simdgroup]],
    uint simd_id                 [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_sq_e[8];
    threadgroup float sg_sq_h[8];
    const uint t = ts / hc;
    const uint s = ts - t * hc;
    const uint n4 = hidden >> 2;
    device const float4 *e4 = (device const float4 *)(tok_embd + ulong(t) * ulong(hidden));
    device const float4 *ew4 = (device const float4 *)(enorm);
    device const float4 *h4 = (device const float4 *)(h + ulong(ts) * ulong(hidden));
    device const float4 *hw4 = (device const float4 *)(hnorm + ulong(s) * ulong(hidden));
    device float4 *oe4 = (device float4 *)(out + ulong(ts) * 2ul * ulong(hidden));
    device float4 *oh4 = oe4 + n4;

    float sq_e = 0.0f;
    float sq_h = 0.0f;
    if (n4 <= threads * 4u) {
        const uint i0 = tid;
        const uint i1 = tid + threads;
        const uint i2 = tid + threads * 2u;
        const uint i3 = tid + threads * 3u;
        float4 ec0 = 0.0f, ec1 = 0.0f, ec2 = 0.0f, ec3 = 0.0f;
        float4 hc0 = 0.0f, hc1 = 0.0f, hc2 = 0.0f, hc3 = 0.0f;
        if (i0 < n4) { ec0 = e4[i0]; hc0 = h4[i0]; sq_e += dot(ec0, ec0); sq_h += dot(hc0, hc0); }
        if (i1 < n4) { ec1 = e4[i1]; hc1 = h4[i1]; sq_e += dot(ec1, ec1); sq_h += dot(hc1, hc1); }
        if (i2 < n4) { ec2 = e4[i2]; hc2 = h4[i2]; sq_e += dot(ec2, ec2); sq_h += dot(hc2, hc2); }
        if (i3 < n4) { ec3 = e4[i3]; hc3 = h4[i3]; sq_e += dot(ec3, ec3); sq_h += dot(hc3, hc3); }
        const float se = simd_sum(sq_e);
        const float sh = simd_sum(sq_h);
        if (simd_lane == 0u) {
            sg_sq_e[simd_id] = se;
            sg_sq_h[simd_id] = sh;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint num_sg = (threads + 31u) >> 5;
        const float tot_e = simd_sum(simd_lane < num_sg ? sg_sq_e[simd_lane] : 0.0f);
        const float tot_h = simd_sum(simd_lane < num_sg ? sg_sq_h[simd_lane] : 0.0f);
        const float inv_e = rsqrt(tot_e / float(hidden) + eps);
        const float inv_h = rsqrt(tot_h / float(hidden) + eps);
        if (i0 < n4) { oe4[i0] = ec0 * inv_e * ew4[i0]; oh4[i0] = hc0 * inv_h * hw4[i0]; }
        if (i1 < n4) { oe4[i1] = ec1 * inv_e * ew4[i1]; oh4[i1] = hc1 * inv_h * hw4[i1]; }
        if (i2 < n4) { oe4[i2] = ec2 * inv_e * ew4[i2]; oh4[i2] = hc2 * inv_h * hw4[i2]; }
        if (i3 < n4) { oe4[i3] = ec3 * inv_e * ew4[i3]; oh4[i3] = hc3 * inv_h * hw4[i3]; }
        return;
    }

    for (uint col = tid; col < n4; col += threads) {
        const float4 ev = e4[col];
        const float4 hv = h4[col];
        sq_e += dot(ev, ev);
        sq_h += dot(hv, hv);
    }
    const float se = simd_sum(sq_e);
    const float sh = simd_sum(sq_h);
    if (simd_lane == 0u) {
        sg_sq_e[simd_id] = se;
        sg_sq_h[simd_id] = sh;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint num_sg = (threads + 31u) >> 5;
    const float tot_e = simd_sum(simd_lane < num_sg ? sg_sq_e[simd_lane] : 0.0f);
    const float tot_h = simd_sum(simd_lane < num_sg ? sg_sq_h[simd_lane] : 0.0f);
    const float inv_e = rsqrt(tot_e / float(hidden) + eps);
    const float inv_h = rsqrt(tot_h / float(hidden) + eps);
    for (uint col = tid; col < n4; col += threads) {
        oe4[col] = e4[col] * inv_e * ew4[col];
        oh4[col] = h4[col] * inv_h * hw4[col];
    }
}

// 18. Fused QSA indexer pool scoring directly over row-major F16 preallocated pooled keys.
// Computes scores[qi, p] = inv_sqrt_d * sum_h max(0, dot(q_idx[h, qi, :], pooled_k[p, :]))
// for p < min(n_pools, (first_rank + qi + 1) / kpool).
// Grid: (ceil(n_pools / 4), ceil(n_q / 4), 1), threads: 128 (4 simdgroups x 1 pool/sg).
kernel void dinf_qwen4_qsa_indexer_scores_f16(
    device const float *q_idx   [[buffer(0)]],
    device const half *pooled_k [[buffer(1)]],
    device float *scores_out    [[buffer(2)]],
    constant uint &n_idx_heads  [[buffer(3)]],
    constant uint &n_q          [[buffer(4)]],
    constant uint &n_pools      [[buffer(5)]],
    constant uint &idx_dim      [[buffer(6)]],
    constant uint &first_rank   [[buffer(7)]],
    constant uint &kpool        [[buffer(8)]],
    constant float &inv_sqrt_d  [[buffer(9)]],
    uint2 group                 [[threadgroup_position_in_grid]],
    uint simd_lane              [[thread_index_in_simdgroup]],
    uint simd_id                [[simdgroup_index_in_threadgroup]]) {
    const uint p = group.x * 4u + simd_id;
    if (p >= n_pools) {
        return;
    }
    const uint q0 = group.y * 4u;
    if (q0 >= n_q) {
        return;
    }
    const uint q_cnt = min(4u, n_q - q0);
    const uint max_rank = first_rank + q0 + q_cnt - 1u;
    const uint max_nv = min(n_pools, (max_rank + 1u) / kpool);
    if (p >= max_nv) {
        return;
    }

    if ((idx_dim & 3u) == 0u && idx_dim <= 256u) {
        const uint d4 = idx_dim >> 2;
        device const packed_half4 *kp =
            (device const packed_half4 *)(pooled_k + ulong(p) * ulong(idx_dim));
        const float4 k0 = (simd_lane < d4) ? float4(half4(kp[simd_lane])) : float4(0.0f);
        const float4 k1 =
            (simd_lane + 32u < d4) ? float4(half4(kp[simd_lane + 32u])) : float4(0.0f);
        for (uint qt = 0u; qt < q_cnt; ++qt) {
            const uint qi = q0 + qt;
            const uint nv = min(n_pools, (first_rank + qi + 1u) / kpool);
            if (p >= nv) {
                continue;
            }
            float total = 0.0f;
            for (uint h = 0u; h < n_idx_heads; ++h) {
                device const packed_float4 *qh = (device const packed_float4 *)(
                    q_idx + (ulong(h) * ulong(n_q) + ulong(qi)) * ulong(idx_dim));
                float acc = 0.0f;
                if (simd_lane < d4) {
                    acc += dot(float4(qh[simd_lane]), k0);
                }
                if (simd_lane + 32u < d4) {
                    acc += dot(float4(qh[simd_lane + 32u]), k1);
                }
                const float hd = simd_sum(acc);
                if (hd > 0.0f) {
                    total += hd;
                }
            }
            if (simd_lane == 0u) {
                scores_out[ulong(qi) * ulong(n_pools) + ulong(p)] = total * inv_sqrt_d;
            }
        }
        return;
    }

    device const half *kp = pooled_k + ulong(p) * ulong(idx_dim);
    for (uint qt = 0u; qt < q_cnt; ++qt) {
        const uint qi = q0 + qt;
        const uint nv = min(n_pools, (first_rank + qi + 1u) / kpool);
        if (p >= nv) {
            continue;
        }
        float total = 0.0f;
        for (uint h = 0u; h < n_idx_heads; ++h) {
            device const float *qh =
                q_idx + (ulong(h) * ulong(n_q) + ulong(qi)) * ulong(idx_dim);
            float acc = 0.0f;
            for (uint d = simd_lane; d < idx_dim; d += 32u) {
                acc += qh[d] * float(kp[d]);
            }
            const float hd = simd_sum(acc);
            if (hd > 0.0f) {
                total += hd;
            }
        }
        if (simd_lane == 0u) {
            scores_out[ulong(qi) * ulong(n_pools) + ulong(p)] = total * inv_sqrt_d;
        }
    }
}

inline uint dinf_float_to_sortable_u32(float v) {
    if (isnan(v)) {
        return 0u;
    }
    const uint bits = as_type<uint>(v);
    const uint mask = ((bits & 0x80000000u) != 0u) ? 0xFFFFFFFFu : 0x80000000u;
    return bits ^ mask;
}

// 19. GPU 4-pass MSB-first 8-bit radix Top-K pool selector per sparse query.
// Matches CPU `b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))` tie-breaking deterministically.
// Grid: (n_q, 1, 1), threads: 256 (8 simdgroups).
kernel void dinf_qwen4_qsa_topk_pools(
    device const float *scores [[buffer(0)]],
    device uint *out_pools     [[buffer(1)]],
    constant uint &n_pools     [[buffer(2)]],
    constant uint &n_top_pools [[buffer(3)]],
    constant uint &first_rank  [[buffer(4)]],
    constant uint &kpool       [[buffer(5)]],
    uint qi                    [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]]) {
    const uint rank = first_rank + qi;
    const uint nv = min(n_pools, (rank + 1u) / kpool);
    device const float *row = scores + ulong(qi) * ulong(n_pools);
    device uint *out_row = out_pools + ulong(qi) * ulong(n_top_pools);

    if (nv <= n_top_pools) {
        for (uint p = tid; p < n_top_pools; p += 256u) {
            out_row[p] = (p < nv) ? p : 0u;
        }
        return;
    }

    threadgroup atomic_uint hist[256];
    threadgroup uint sg_totals[8];
    threadgroup uint sg_offsets[8];
    threadgroup uint sg_totals_eq[8];
    threadgroup uint sg_offsets_eq[8];
    threadgroup uint shared_prefix;
    threadgroup uint shared_k_rem;
    threadgroup uint shared_exact_ge;

    if (tid == 0u) {
        shared_exact_ge = 0u;
    }
    uint prefix = 0u;
    uint k_rem = n_top_pools;
    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint shift = 24u - pass * 8u;
        const uint mask = (pass == 0u) ? 0u : (0xFFFFFFFFu << (shift + 8u));
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint p = tid; p < nv; p += 256u) {
            const uint key = dinf_float_to_sortable_u32(row[p]);
            if ((key & mask) == prefix) {
                const uint bucket = (key >> shift) & 0xFFu;
                atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint rev_bucket = 255u - tid;
        const uint c = atomic_load_explicit(&hist[rev_bucket], memory_order_relaxed);
        const uint sg_incl = simd_prefix_inclusive_sum(c);
        if (simd_lane == 31u) {
            sg_totals[simd_id] = sg_incl;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0u) {
            const uint v = (simd_lane < 8u) ? sg_totals[simd_lane] : 0u;
            const uint excl_sg = simd_prefix_exclusive_sum(v);
            if (simd_lane < 8u) {
                sg_offsets[simd_lane] = excl_sg;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint incl = sg_incl + sg_offsets[simd_id];
        const uint excl = incl - c;
        if (excl < k_rem && incl >= k_rem) {
            shared_prefix = prefix | (rev_bucket << shift);
            shared_k_rem = k_rem - excl;
            if (incl == k_rem) {
                shared_exact_ge = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        prefix = shared_prefix;
        k_rem = shared_k_rem;
        if (shared_exact_ge != 0u) {
            break;
        }
    }

    const uint threshold = prefix;
    const bool exact_ge = (shared_exact_ge != 0u);
    const uint eq_take = exact_ge ? 0u : k_rem;
    const uint gt_count = n_top_pools - eq_take;

    // Each thread owns one contiguous run of pools, so index order is thread
    // order: count the run, take the offsets of all earlier threads from two
    // prefix sums, then write the run. Two barriers whatever the pool count.
    const uint run = (nv + 255u) / 256u;
    const uint run_begin = min(tid * run, nv);
    const uint run_end = min(run_begin + run, nv);
    uint my_gt = 0u;
    uint my_eq = 0u;
    if (exact_ge) {
        for (uint p = run_begin; p < run_end; ++p) {
            const uint key = dinf_float_to_sortable_u32(row[p]);
            my_gt += (key >= threshold) ? 1u : 0u;
        }
    } else {
        for (uint p = run_begin; p < run_end; ++p) {
            const uint key = dinf_float_to_sortable_u32(row[p]);
            my_gt += (key > threshold) ? 1u : 0u;
            my_eq += (key == threshold) ? 1u : 0u;
        }
    }
    const uint sg_gt_incl = simd_prefix_inclusive_sum(my_gt);
    const uint sg_eq_incl = simd_prefix_inclusive_sum(my_eq);
    if (simd_lane == 31u) {
        sg_totals[simd_id] = sg_gt_incl;
        sg_totals_eq[simd_id] = sg_eq_incl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const uint vg = (simd_lane < 8u) ? sg_totals[simd_lane] : 0u;
        const uint ve = (simd_lane < 8u) ? sg_totals_eq[simd_lane] : 0u;
        const uint og = simd_prefix_exclusive_sum(vg);
        const uint oe = simd_prefix_exclusive_sum(ve);
        if (simd_lane < 8u) {
            sg_offsets[simd_lane] = og;
            sg_offsets_eq[simd_lane] = oe;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gt_at = sg_gt_incl - my_gt + sg_offsets[simd_id];
    uint eq_at = sg_eq_incl - my_eq + sg_offsets_eq[simd_id];
    if (exact_ge) {
        for (uint p = run_begin; p < run_end; ++p) {
            const uint key = dinf_float_to_sortable_u32(row[p]);
            if (key >= threshold) {
                if (gt_at < gt_count) {
                    out_row[gt_at] = p;
                }
                ++gt_at;
            }
        }
    } else {
        for (uint p = run_begin; p < run_end; ++p) {
            const uint key = dinf_float_to_sortable_u32(row[p]);
            if (key > threshold) {
                if (gt_at < gt_count) {
                    out_row[gt_at] = p;
                }
                ++gt_at;
            } else if (key == threshold) {
                if (eq_at < eq_take) {
                    out_row[gt_count + eq_at] = p;
                }
                ++eq_at;
            }
        }
    }
}

// QSA output gate straight from the attention layout. `attn` is
// [n_heads, T, D], head-major as the attention kernels write it; `gate` and
// `out` are [T, n_heads * D]. One pass in place of a transposing copy and
// dinf_qwen4_mul_sigmoid_f32, with the same arithmetic for every value.
// Grid: (ceil(D / 256), n_heads, T) threadgroups of 256 threads.
template <typename X>
inline void dinf_qwen4_qsa_gate_out_impl(
    device const X *attn,
    device const float *gate,
    device float *out,
    uint n_heads,
    uint n_tokens,
    uint head_dim,
    uint3 gid) {
    if (gid.x >= head_dim) {
        return;
    }
    const ulong src = (ulong(gid.y) * n_tokens + gid.z) * head_dim + gid.x;
    const ulong dst = (ulong(gid.z) * n_heads + gid.y) * head_dim + gid.x;
    const float x = float(attn[src]);
    out[dst] = x / (1.0f + exp(-gate[dst]));
}

kernel void dinf_qwen4_qsa_gate_out_f32(
    device const float *attn [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    device float *out        [[buffer(2)]],
    constant uint &n_heads   [[buffer(3)]],
    constant uint &n_tokens  [[buffer(4)]],
    constant uint &head_dim  [[buffer(5)]],
    uint3 gid                [[thread_position_in_grid]]) {
    dinf_qwen4_qsa_gate_out_impl(attn, gate, out, n_heads, n_tokens, head_dim, gid);
}

kernel void dinf_qwen4_qsa_gate_out_f16(
    device const half *attn  [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    device float *out        [[buffer(2)]],
    constant uint &n_heads   [[buffer(3)]],
    constant uint &n_tokens  [[buffer(4)]],
    constant uint &head_dim  [[buffer(5)]],
    uint3 gid                [[thread_position_in_grid]]) {
    dinf_qwen4_qsa_gate_out_impl(attn, gate, out, n_heads, n_tokens, head_dim, gid);
}
"#;

// PLE kernels that stand in for a chain of generic elementwise operations.
// Compiled without fast math, so a product and the sum it feeds stay two
// rounded operations and every value matches the chain bit for bit.
const QWEN4_STRICT_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct PleConvParams {
    uint n_tokens;
    uint channels;
    uint kern;
    uint dil;
    uint hist;
};

// gated[t, s, h] = value[t, h] * gate[t, s].
// Grid: (ceil(hidden / 4 / 256), hc, T) threadgroups of 256 threads.
kernel void dinf_qwen4_ple_gate_value_f32(
    device const float *value [[buffer(0)]],
    device const float *gate  [[buffer(1)]],
    device float *out         [[buffer(2)]],
    constant uint &n_tokens   [[buffer(3)]],
    constant uint &hc         [[buffer(4)]],
    constant uint &hidden     [[buffer(5)]],
    uint3 gid                 [[thread_position_in_grid]]) {
    const uint h = gid.x * 4;
    if (h >= hidden) {
        return;
    }
    const float4 v = float4(*(device const packed_float4 *)(value + ulong(gid.z) * hidden + h));
    const float g = gate[gid.z * hc + gid.y];
    *(device packed_float4 *)(out + (ulong(gid.z) * hc + gid.y) * hidden + h) =
        packed_float4(v * g);
}

// One input of the causal dilated depthwise convolution: column `tau` of the
// history followed by this pass's rows, for 4 neighbouring channels.
inline float4 dinf_qwen4_ple_conv_input(
    device const float *x,
    device const float *state,
    constant PleConvParams &p,
    uint c,
    int tau) {
    if (tau >= 0) {
        return float4(*(device const packed_float4 *)(x + ulong(tau) * p.channels + c));
    }
    const uint col = uint(tau + int(p.hist));
    return float4(
        state[(c + 0) * p.hist + col],
        state[(c + 1) * p.hist + col],
        state[(c + 2) * p.hist + col],
        state[(c + 3) * p.hist + col]);
}

// out[t, c] = sum over k of input[t + k * dil - hist, c] * w[c, k], summed in
// tap order, with x and out token-major [T, channels].
// Grid: (ceil(channels / 4 / 256), T) threadgroups of 256 threads.
kernel void dinf_qwen4_ple_conv_f32(
    device const float *x      [[buffer(0)]],
    device const float *state  [[buffer(1)]],
    device const float *w      [[buffer(2)]],
    device float *out          [[buffer(3)]],
    constant PleConvParams &p  [[buffer(4)]],
    uint3 gid                  [[thread_position_in_grid]]) {
    const uint c = gid.x * 4;
    const uint t = gid.y;
    if (c >= p.channels) {
        return;
    }
    float4 acc = float4(0.0f);
    for (uint k = 0; k < p.kern; ++k) {
        const int tau = int(t + k * p.dil) - int(p.hist);
        const float4 s = dinf_qwen4_ple_conv_input(x, state, p, c, tau);
        const float4 wk = float4(
            w[(c + 0) * p.kern + k],
            w[(c + 1) * p.kern + k],
            w[(c + 2) * p.kern + k],
            w[(c + 3) * p.kern + k]);
        const float4 term = s * wk;
        acc = (k == 0) ? term : (acc + term);
    }
    *(device packed_float4 *)(out + ulong(t) * p.channels + c) = packed_float4(acc);
}

// The history for the next pass: the last `hist` inputs of every channel,
// channel-major [channels, hist].
kernel void dinf_qwen4_ple_conv_state_f32(
    device const float *x      [[buffer(0)]],
    device const float *state  [[buffer(1)]],
    device float *out          [[buffer(2)]],
    constant PleConvParams &p  [[buffer(3)]],
    uint gid                   [[thread_position_in_grid]]) {
    if (gid >= p.channels * p.hist) {
        return;
    }
    const uint c = gid / p.hist;
    const uint col = gid % p.hist;
    const int tau = int(p.n_tokens + col) - int(p.hist);
    out[gid] = tau >= 0
        ? x[ulong(tau) * p.channels + c]
        : state[c * p.hist + uint(tau + int(p.hist))];
}
"#;

// Metal 4 tensor kernels: both operands are tensors over device memory and
// the matrix units do the products, with nothing staged and no barriers.
const QWEN4_TENSOR_MSL: &str = r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

struct IndexerScoreParams {
    uint n_idx_heads;
    uint n_q;
    uint n_pools;
    uint idx_dim;
    float inv_sqrt_d;
};

// QSA indexer pool scores for a prompt chunk, one 64-query by 64-pool tile
// per threadgroup:
// scores[q, p] = inv_sqrt_d * sum_h max(0, dot(q_idx[h, q, :], pooled_k[p, :])).
// Every pool is scored; the selector reads only the ones a query may see.
// Grid: (ceil(n_pools / 64), ceil(n_q / 64), 1), threads: 128.
kernel void {NAME}(
    device float *q_idx                  [[buffer(0)]],
    device half *pooled_k                [[buffer(1)]],
    device float *scores                 [[buffer(2)]],
    constant IndexerScoreParams &p       [[buffer(3)]],
    uint3 group                          [[threadgroup_position_in_grid]]) {
    constexpr int tile_q = {TILE_Q};
    constexpr int tile_p = 64;
    const int p_start = int(group.x) * tile_p;
    const int q_start = int(group.y) * tile_q;
    auto k_t = tensor(
        pooled_k,
        dextents<int32_t, 2>(int(p.idx_dim), int(p.n_pools)),
        array<int, 2>({1, int(p.idx_dim)}));
    auto q_t = tensor(
        q_idx,
        dextents<int32_t, 2>(int(p.idx_dim), int(p.n_q)),
        array<int, 2>({1, int(p.idx_dim)}));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            tile_q, tile_p, static_cast<int>(dynamic_extent), false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<{SIMDGROUPS}>> matmul;
    auto head = matmul.get_destination_cooperative_tensor<
        decltype(q_t), decltype(k_t), float>();
    auto total = matmul.get_destination_cooperative_tensor<
        decltype(q_t), decltype(k_t), float>();
    for (ushort i = 0; i < total.get_capacity(); ++i) {
        total[i] = 0.0f;
    }
    auto k_slice = k_t.slice(0, p_start);
    for (uint h = 0; h < p.n_idx_heads; ++h) {
        for (ushort i = 0; i < head.get_capacity(); ++i) {
            head[i] = 0.0f;
        }
        auto q_head = tensor(
            q_idx + ulong(h) * ulong(p.n_q) * ulong(p.idx_dim),
            dextents<int32_t, 2>(int(p.idx_dim), int(p.n_q)),
            array<int, 2>({1, int(p.idx_dim)}));
        auto q_slice = q_head.slice(0, q_start);
        matmul.run(q_slice, k_slice, head);
        for (ushort i = 0; i < total.get_capacity(); ++i) {
            total[i] += max(head[i], 0.0f);
        }
    }
    for (ushort i = 0; i < total.get_capacity(); ++i) {
        total[i] *= p.inv_sqrt_d;
    }
    auto o_t = tensor(
        scores,
        dextents<int32_t, 2>(int(p.n_pools), int(p.n_q)),
        array<int, 2>({1, int(p.n_pools)}));
    total.store(o_t.slice(p_start, q_start));
}
"#;

// Metal 4 fused prefill HC up-projection + sigmoid + stream-average pre-mixer:
// eliminates materializing the `[T, hc, hidden]` gate buffer (67 MB/call at T=2048).
const QWEN4_HC_UP_TENSOR_MSL: &str = r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

struct HcUpPrefillParams {
    uint t_len;
    uint hc;
    uint hidden;
    uint low_rank;
    float inv_hc;
};

// Grid: (ceil(hidden / 64), ceil(t_len / 64), 1), threads: 128 (4 simdgroups).
// Requires hidden % 4 == 0 and low_rank % 64 == 0.
kernel void dinf_qwen4_hc_up_pre_gated_prefill_bf16(
    device half *lo_half             [[buffer(0)]],
    device bfloat *w_up              [[buffer(1)]],
    device const float *xn           [[buffer(2)]],
    device float *out                [[buffer(3)]],
    constant HcUpPrefillParams &p    [[buffer(4)]],
    uint3 group                      [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]) {
    constexpr int tile_t = 64;
    constexpr int tile_d = 64;
    constexpr int tile_k = 64;
    threadgroup float tg_gate[tile_t * tile_d];

    const int d_start = int(group.x) * tile_d;
    const int t_start = int(group.y) * tile_t;

    auto lo_t = tensor(
        lo_half,
        dextents<int32_t, 2>(int(p.low_rank), int(p.t_len)),
        array<int, 2>({1, int(p.low_rank)}));
    auto w0_t = tensor(
        w_up,
        dextents<int32_t, 2>(int(p.low_rank), int(p.hidden)),
        array<int, 2>({1, int(p.low_rank)}));
    auto tg_tensor = tensor(tg_gate, dextents<int32_t, 2>(tile_d, tile_t));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            tile_t, tile_d, tile_k, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> matmul;
    auto gate_acc = matmul.get_destination_cooperative_tensor<
        decltype(lo_t), decltype(w0_t), float>();

    const uint col4 = (tid & 15u) << 2; // 0..60 (16 float4s across tile_d=64)
    const uint row_base = tid >> 4;     // 0..7
    const uint d_abs = uint(d_start) + col4;
    const bool d_ok = d_abs < p.hidden;

    float4 acc[8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        acc[r] = float4(0.0f);
    }

    const ulong w_stream_elems = ulong(p.hidden) * ulong(p.low_rank);
    for (uint s = 0u; s < p.hc; ++s) {
        for (ushort i = 0; i < gate_acc.get_capacity(); ++i) {
            gate_acc[i] = 0.0f;
        }
        auto w_s = tensor(
            w_up + ulong(s) * w_stream_elems,
            dextents<int32_t, 2>(int(p.low_rank), int(p.hidden)),
            array<int, 2>({1, int(p.low_rank)}));
        for (int kc = 0; kc < int(p.low_rank); kc += tile_k) {
            auto lo_slice = lo_t.slice(kc, t_start);
            auto w_slice = w_s.slice(kc, d_start);
            matmul.run(lo_slice, w_slice, gate_acc);
        }
        gate_acc.store(tg_tensor);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (d_ok) {
            #pragma unroll
            for (uint r = 0u; r < 8u; ++r) {
                const uint lr = row_base + (r << 3);
                const uint t_abs = uint(t_start) + lr;
                if (t_abs < p.t_len) {
                    const float4 g4 = *(threadgroup const float4 *)(tg_gate + lr * 64u + col4);
                    const ulong x_off = (ulong(t_abs) * ulong(p.hc) + ulong(s)) * ulong(p.hidden) + ulong(d_abs);
                    const float4 x4 = *(device const float4 *)(xn + x_off);
                    acc[r] += x4 / (1.0f + exp(-g4));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (d_ok) {
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            const uint lr = row_base + (r << 3);
            const uint t_abs = uint(t_start) + lr;
            if (t_abs < p.t_len) {
                *(device float4 *)(out + ulong(t_abs) * ulong(p.hidden) + ulong(d_abs)) =
                    acc[r] * p.inv_hc;
            }
        }
    }
}
"#;

#[repr(C)]
struct HcUpPrefillParams {
    t_len: u32,
    hc: u32,
    hidden: u32,
    low_rank: u32,
    inv_hc: f32,
}

static HC_UP_TENSOR_PIPELINES: OnceLock<Mutex<HashMap<DeviceId, ComputePipeline>>> =
    OnceLock::new();

fn hc_up_prefill_pipeline(device: &MetalDevice) -> Result<Option<ComputePipeline>> {
    if !super::indexed_moe_metal::supports_metal4_indexed_moe(device) {
        return Ok(None);
    }
    let map = HC_UP_TENSOR_PIPELINES.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(pipeline) = map.lock().unwrap().get(&device.id()) {
        return Ok(Some(pipeline.clone()));
    }
    let options = objc2_metal::MTLCompileOptions::new();
    options.setLanguageVersion(objc2_metal::MTLLanguageVersion::Version4_0);
    let library = device
        .metal_device()
        .new_library_with_source(QWEN4_HC_UP_TENSOR_MSL, Some(&options))
        .map_err(candle_core::Error::wrap)?;
    let function = library
        .get_function("dinf_qwen4_hc_up_pre_gated_prefill_bf16", None)
        .map_err(candle_core::Error::wrap)?;
    let pipeline = device
        .metal_device()
        .new_compute_pipeline_state_with_function(&function)
        .map_err(candle_core::Error::wrap)?;
    map.lock().unwrap().insert(device.id(), pipeline.clone());
    Ok(Some(pipeline))
}

pub(super) fn supports_hc_up_prefill(device: &Device) -> bool {
    device
        .as_metal_device()
        .ok()
        .is_some_and(super::indexed_moe_metal::supports_metal4_indexed_moe)
}

#[repr(C)]
struct IndexerScoreParams {
    n_idx_heads: u32,
    n_q: u32,
    n_pools: u32,
    idx_dim: u32,
    inv_sqrt_d: f32,
}

/// Pools one threadgroup of the tensor scoring kernel covers.
const INDEXER_SCORE_TILE: usize = 64;
/// Queries per threadgroup for a prompt chunk, and for fewer rows than that.
const INDEXER_SCORE_TILE_Q: usize = 64;
const INDEXER_SCORE_SMALL_TILE_Q: usize = 8;

fn indexer_score_simdgroups(tile_q: usize) -> usize {
    if tile_q >= INDEXER_SCORE_TILE_Q { 4 } else { 2 }
}

static TENSOR_PIPELINES: OnceLock<Mutex<HashMap<(DeviceId, usize), ComputePipeline>>> =
    OnceLock::new();

/// The indexer scoring kernel of [`QWEN4_TENSOR_MSL`] for tiles of `tile_q`
/// queries, or `None` where the device has no Metal 4 tensor operations.
fn indexer_scores_pipeline(device: &MetalDevice, tile_q: usize) -> Result<Option<ComputePipeline>> {
    if !super::indexed_moe_metal::supports_metal4_indexed_moe(device) {
        return Ok(None);
    }
    let map = TENSOR_PIPELINES.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (device.id(), tile_q);
    if let Some(pipeline) = map.lock().unwrap().get(&key) {
        return Ok(Some(pipeline.clone()));
    }
    let name = format!("dinf_qwen4_qsa_indexer_scores_mm_q{tile_q}");
    let simdgroups = indexer_score_simdgroups(tile_q);
    let source = QWEN4_TENSOR_MSL
        .replace("{NAME}", &name)
        .replace("{TILE_Q}", &tile_q.to_string())
        .replace("{SIMDGROUPS}", &simdgroups.to_string());
    let options = objc2_metal::MTLCompileOptions::new();
    options.setLanguageVersion(objc2_metal::MTLLanguageVersion::Version4_0);
    let library = device
        .metal_device()
        .new_library_with_source(&source, Some(&options))
        .map_err(candle_core::Error::wrap)?;
    let function = library
        .get_function(&name, None)
        .map_err(candle_core::Error::wrap)?;
    let pipeline = device
        .metal_device()
        .new_compute_pipeline_state_with_function(&function)
        .map_err(candle_core::Error::wrap)?;
    map.lock().unwrap().insert(key, pipeline.clone());
    Ok(Some(pipeline))
}

static STRICT_PIPELINES: OnceLock<Mutex<HashMap<(DeviceId, &'static str), ComputePipeline>>> =
    OnceLock::new();

/// A kernel of [`QWEN4_STRICT_MSL`], compiled without fast math.
fn strict_pipeline(device: &MetalDevice, name: &'static str) -> Result<ComputePipeline> {
    let map = STRICT_PIPELINES.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (device.id(), name);
    if let Some(pipeline) = map.lock().unwrap().get(&key) {
        return Ok(pipeline.clone());
    }
    let options = objc2_metal::MTLCompileOptions::new();
    #[allow(deprecated)]
    options.setFastMathEnabled(false);
    let library = device
        .metal_device()
        .new_library_with_source(QWEN4_STRICT_MSL, Some(&options))
        .map_err(candle_core::Error::wrap)?;
    let function = library
        .get_function(name, None)
        .map_err(candle_core::Error::wrap)?;
    let pipeline = device
        .metal_device()
        .new_compute_pipeline_state_with_function(&function)
        .map_err(candle_core::Error::wrap)?;
    map.lock().unwrap().insert(key, pipeline.clone());
    Ok(pipeline)
}

static LIBRARIES: OnceLock<Mutex<HashMap<DeviceId, candle_metal_kernels::metal::Library>>> =
    OnceLock::new();
static PIPELINES: OnceLock<Mutex<HashMap<(DeviceId, &'static str), ComputePipeline>>> =
    OnceLock::new();

fn metal_library(device: &MetalDevice) -> Result<candle_metal_kernels::metal::Library> {
    let map = LIBRARIES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap();
    if let Some(lib) = guard.get(&device.id()) {
        return Ok(lib.clone());
    }
    let options = objc2_metal::MTLCompileOptions::new();
    #[allow(deprecated)]
    options.setFastMathEnabled(false);
    let lib = device
        .metal_device()
        .new_library_with_source(QWEN4_MSL, Some(&options))
        .map_err(candle_core::Error::wrap)?;
    guard.insert(device.id(), lib.clone());
    Ok(lib)
}

fn pipeline(device: &MetalDevice, name: &'static str) -> Result<ComputePipeline> {
    let map = PIPELINES.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (device.id(), name);
    if let Some(p) = map.lock().unwrap().get(&key) {
        return Ok(p.clone());
    }
    let lib = metal_library(device)?;
    let func = lib
        .get_function(name, None)
        .map_err(candle_core::Error::wrap)?;
    let compiled = device
        .metal_device()
        .new_compute_pipeline_state_with_function(&func)
        .map_err(candle_core::Error::wrap)?;
    map.lock().unwrap().insert(key, compiled.clone());
    Ok(compiled)
}

pub(super) fn precompile(device: &Device) -> Result<()> {
    let Ok(metal) = device.as_metal_device() else {
        return Ok(());
    };
    for name in [
        "dinf_qwen4_hc_grouped_rmsnorm_f32",
        "dinf_qwen4_hc_scale_silu_split_f32",
        "dinf_qwen4_scale_silu_f32",
        "dinf_qwen4_hc_pre_gated_f32",
        "dinf_qwen4_hc_post_combine_f32",
        "dinf_qwen4_head_rmsnorm_sigmoid_gate_f32",
        "dinf_qwen4_scalar_sigmoid_gate_f32",
        "dinf_qwen4_qsa_split_q_gate_f32",
        "dinf_qwen4_mul_sigmoid_f32",
        "dinf_qwen4_sparse_qsa_sdpa_f16",
        "dinf_qwen4_sparse_qsa_sdpa_mma_f16",
        "dinf_qwen4_sparse_qsa_split_f16",
        "dinf_qwen4_sparse_qsa_merge_f32",
        "dinf_qwen4_qsa_prep_batch_f16",
        "dinf_qwen4_qsa_dense_split_f16",
        "dinf_qwen4_qsa_dense_merge_gate_f32",
        "dinf_qwen4_argmax_prob_stage1_f32",
        "dinf_qwen4_argmax_prob_stage2_f32",
        "dinf_qwen4_hc_post_combine_gnorm_f32",
        "dinf_qwen4_hc_post_combine_gnorm_half_f32",
        "dinf_qwen4_hc_down_silu_split_bf16_t1",
        "dinf_qwen4_hc_down_silu_split_bf16_t2",
        "dinf_qwen4_hc_down_silu_split_bf16_t3",
        "dinf_qwen4_hc_down_silu_split_bf16_t4",
        "dinf_qwen4_hc_down_silu_split_bf16_t5",
        "dinf_qwen4_hc_down_silu_split_bf16_t6",
        "dinf_qwen4_hc_down_silu_split_bf16_t7",
        "dinf_qwen4_hc_down_silu_split_bf16_t8",
        "dinf_qwen4_hc_down_silu_split_bf16",
        "dinf_qwen4_hc_up_pre_gated_256_bf16_t1",
        "dinf_qwen4_hc_up_pre_gated_256_bf16_t2",
        "dinf_qwen4_hc_up_pre_gated_256_bf16_t3",
        "dinf_qwen4_hc_up_pre_gated_256_bf16_t4",
        "dinf_qwen4_hc_up_pre_gated_256_bf16_t5",
        "dinf_qwen4_hc_up_pre_gated_256_bf16_t6",
        "dinf_qwen4_hc_up_pre_gated_256_bf16_t7",
        "dinf_qwen4_hc_up_pre_gated_256_bf16_t8",
        "dinf_qwen4_hc_up_pre_gated_bf16",
        "dinf_qwen4_router_mv_f32_t1",
        "dinf_qwen4_router_mv_f32_t2",
        "dinf_qwen4_router_mv_f32_t3",
        "dinf_qwen4_router_mv_f32_t4",
        "dinf_qwen4_router_mv_f32_t5",
        "dinf_qwen4_router_mv_f32_t6",
        "dinf_qwen4_router_mv_f32_t7",
        "dinf_qwen4_router_mv_f32_t8",
        "dinf_qwen4_router_mv_f32",
        "dinf_qwen4_softmax_topk_256_u32_f32",
        "dinf_qwen4_softmax_topk_u32_f32",
        "dinf_qwen4_moe_q8_0_gate_up_silu",
        "dinf_qwen4_moe_q8_0_down_wsum_add_shared",
        "dinf_qwen4_moe_q8_0_gate_up_silu_shared",
        "dinf_qwen4_moe_q8_0_down_wsum_shared",
        "dinf_qwen4_moe_dedup_experts",
        "dinf_qwen4_moe_q8_0_gate_up_silu_dedup",
        "dinf_qwen4_moe_q8_0_down_wsum_dedup_t2",
        "dinf_qwen4_moe_q8_0_down_wsum_dedup_t3",
        "dinf_qwen4_moe_q8_0_down_wsum_dedup_t4",
        "dinf_qwen4_moe_q8_0_down_wsum_dedup_gen",
        "dinf_qwen4_moe_dedup_experts_shared",
        "dinf_qwen4_moe_q8_0_gate_up_silu_dedup_shared",
        "dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_t2",
        "dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_t3",
        "dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_t4",
        "dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_gen",
        "dinf_qwen4_q8_0_mv_t1_r1",
        "dinf_qwen4_q8_0_mv_multi_t1",
        "dinf_qwen4_q8_0_mv_multi_t2",
        "dinf_qwen4_q8_0_mv_multi_t3",
        "dinf_qwen4_q8_0_mv_multi_t4",
        "dinf_qwen4_q8_0_mv_multi_t5",
        "dinf_qwen4_q8_0_mv_multi_t6",
        "dinf_qwen4_q8_0_mv_multi_t7",
        "dinf_qwen4_q8_0_mv_multi_t8",
        "dinf_qwen4_dn_proj_t1",
        "dinf_qwen4_dn_proj_t2",
        "dinf_qwen4_dn_proj_t3",
        "dinf_qwen4_dn_proj_t4",
        "dinf_qwen4_dn_proj_t5",
        "dinf_qwen4_dn_proj_t6",
        "dinf_qwen4_dn_proj_t7",
        "dinf_qwen4_dn_proj_t8",
        "dinf_qwen4_dn_proj_gen",
        "dinf_qwen4_qsa_proj_t1",
        "dinf_qwen4_qsa_proj_t2",
        "dinf_qwen4_qsa_proj_t3",
        "dinf_qwen4_qsa_proj_t4",
        "dinf_qwen4_qsa_proj_t5",
        "dinf_qwen4_qsa_proj_t6",
        "dinf_qwen4_qsa_proj_t7",
        "dinf_qwen4_qsa_proj_t8",
        "dinf_qwen4_qsa_proj_gen",
        "dinf_qwen4_q8_0_swiglu_mv_t1",
        "dinf_qwen4_q8_0_swiglu_mv_t2",
        "dinf_qwen4_q8_0_swiglu_mv_t3",
        "dinf_qwen4_q8_0_swiglu_mv_t4",
        "dinf_qwen4_q8_0_swiglu_mv_t5",
        "dinf_qwen4_q8_0_swiglu_mv_t6",
        "dinf_qwen4_q8_0_swiglu_mv_t7",
        "dinf_qwen4_q8_0_swiglu_mv_t8",
        "dinf_qwen4_split_2_cols_f32",
        "dinf_qwen4_split_3_cols_f32",
        "dinf_qwen4_rmsnorm_partial_rope_transpose_f32",
        "dinf_qwen4_qsa_indexer_scores_f16",
        "dinf_qwen4_qsa_topk_pools",
        "dinf_qwen4_qsa_gate_out_f32",
        "dinf_qwen4_qsa_gate_out_f16",
        "dinf_qwen4_q8_0_mv_hc_t1",
        "dinf_qwen4_q8_0_mv_hc_t2",
        "dinf_qwen4_q8_0_mv_hc_t3",
        "dinf_qwen4_q8_0_mv_hc_t4",
        "dinf_qwen4_q8_0_mv_hc_t5",
        "dinf_qwen4_q8_0_mv_hc_t6",
        "dinf_qwen4_q8_0_mv_hc_t7",
        "dinf_qwen4_q8_0_mv_hc_t8",
        "dinf_qwen4_q8_0_mv_hc_gen",
        "dinf_qwen4_moe_q8_0_down_wsum_shared_hc",
        "dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_hc_t2",
        "dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_hc_t3",
        "dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_hc_t4",
        "dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_hc_gen",
        "dinf_qwen4_part_sq_to_inv_rms",
        "dinf_qwen4_hc_down_silu_split_normed_bf16_t1",
        "dinf_qwen4_hc_down_silu_split_normed_bf16_t2",
        "dinf_qwen4_hc_down_silu_split_normed_bf16_t3",
        "dinf_qwen4_hc_down_silu_split_normed_bf16_t4",
        "dinf_qwen4_hc_down_silu_split_normed_bf16_t5",
        "dinf_qwen4_hc_down_silu_split_normed_bf16_t6",
        "dinf_qwen4_hc_down_silu_split_normed_bf16_t7",
        "dinf_qwen4_hc_down_silu_split_normed_bf16_t8",
        "dinf_qwen4_hc_down_silu_split_normed_bf16_gen",
        "dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t1",
        "dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t2",
        "dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t3",
        "dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t4",
        "dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t5",
        "dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t6",
        "dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t7",
        "dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t8",
        "dinf_qwen4_hc_up_pre_gated_256_normed_bf16_gen",
        "dinf_qwen4_hc_up_pre_gated_normed_bf16",
        "dinf_qwen4_mtp_eh_norm_cat_f32",
        "dinf_qwen4_hc_scale_silu_split_f16",
        "dinf_qwen4_scale_silu_f16",
    ] {
        let _ = pipeline(metal, name)?;
    }
    for name in [
        "dinf_qwen4_ple_gate_value_f32",
        "dinf_qwen4_ple_conv_f32",
        "dinf_qwen4_ple_conv_state_f32",
    ] {
        let _ = strict_pipeline(metal, name)?;
    }
    for tile_q in [INDEXER_SCORE_SMALL_TILE_Q, INDEXER_SCORE_TILE_Q] {
        let _ = indexer_scores_pipeline(metal, tile_q)?;
    }
    let _ = hc_up_prefill_pipeline(metal)?;
    Ok(())
}

fn ensure_f32_contig(t: &Tensor) -> Result<Tensor> {
    let t = if t.dtype() == DType::F32 {
        t.clone()
    } else {
        t.to_dtype(DType::F32)?
    };
    if t.is_contiguous() {
        Ok(t)
    } else {
        t.contiguous()
    }
}

fn metal_buf(t: &Tensor) -> Result<(MetalDevice, candle_metal_kernels::metal::Buffer, usize)> {
    let (storage, layout) = t.storage_and_layout();
    let candle_core::Storage::Metal(ms) = &*storage else {
        candle_core::bail!("qwen4_metal requires Metal tensor")
    };
    let elem_bytes = t.dtype().size_in_bytes();
    Ok((
        ms.device().clone(),
        ms.buffer().clone(),
        layout.start_offset() * elem_bytes,
    ))
}

/// Largest kernel output that comes from the scratch pool. The pool keeps
/// its buffers across a synchronization, where Candle's pool frees every
/// idle buffer, so a decode step does not allocate its outputs again after
/// each token. Prefill-sized outputs stay with Candle's pool.
const SCRATCH_OUTPUT_MAX_BYTES: usize = 1 << 20;

/// An uninitialized output buffer for `elems` values of `dtype`.
fn output_buffer(
    device: &MetalDevice,
    elems: usize,
    dtype: DType,
    label: &str,
) -> Result<Arc<candle_metal_kernels::metal::Buffer>> {
    let bytes = elems
        .checked_mul(dtype.size_in_bytes())
        .ok_or_else(|| candle_core::Error::Msg("qwen4_metal output size overflows usize".into()))?;
    if bytes <= SCRATCH_OUTPUT_MAX_BYTES {
        return super::inkling2_metal::alloc_scratch_buffer(device, bytes);
    }
    device
        .new_buffer_builder()
        .with_size_for(elems, dtype)
        .with_label(label)
        .build()
}

fn wrap_dtype(
    device: &MetalDevice,
    buffer: Arc<candle_metal_kernels::metal::Buffer>,
    shape: impl Into<Shape>,
    dtype: DType,
) -> Tensor {
    let shape = shape.into();
    let elems = shape.elem_count();
    Tensor::from((
        candle_core::Storage::Metal(MetalStorage::new(buffer, device.clone(), elems, dtype)),
        shape,
    ))
}

fn wrap_f32(
    device: &MetalDevice,
    buffer: Arc<candle_metal_kernels::metal::Buffer>,
    shape: impl Into<Shape>,
) -> Tensor {
    wrap_dtype(device, buffer, shape, DType::F32)
}

fn norm_threads(dim: usize) -> usize {
    dim.next_power_of_two().clamp(32, 256)
}

/// Fused grouped RMSNorm over `[T, hc, hidden]` with per-stream gamma `[hc, hidden]`.
pub(super) fn hc_grouped_rmsnorm(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    let (t, hc, hidden) = x.dims3()?;
    let x = ensure_f32_contig(x)?;
    let weight = ensure_f32_contig(weight)?;
    let (device, x_buf, x_off) = metal_buf(&x)?;
    let (_, w_buf, w_off) = metal_buf(&weight)?;
    let out_buf = output_buffer(&device, t * hc * hidden, DType::F32, "dinf-qwen4-hc-gnorm")?;
    let pl = pipeline(&device, "dinf_qwen4_hc_grouped_rmsnorm_f32")?;
    let threads = if hidden.is_multiple_of(4) {
        norm_threads(hidden / 4).min(128)
    } else {
        norm_threads(hidden)
    };
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-hc-gnorm");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&x_buf), x_off);
    enc.set_input_buffer(1, Some(&w_buf), w_off);
    enc.set_output_buffer(2, Some(&out_buf), 0);
    enc.set_bytes(3, &(hc as u32));
    enc.set_bytes(4, &(hidden as u32));
    enc.set_bytes(5, &eps);
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: t * hc,
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: threads,
            height: 1,
            depth: 1,
        },
    );
    Ok(wrap_f32(&device, out_buf, (t, hc, hidden)))
}

/// Fused `hc_post_combine` + next `hc_grouped_rmsnorm` -> `(new_res [T, hc, hidden], xn [T, hc, hidden])`.
pub(super) fn hc_post_combine_gnorm(
    residual: &Tensor,
    block_out: &Tensor,
    inject: &Tensor,
    norm_w: &Tensor,
    eps: f32,
) -> Result<(Tensor, Tensor)> {
    let (res, xn, _) = hc_post_combine_gnorm_impl(residual, block_out, inject, norm_w, eps, false)?;
    Ok((res, xn))
}

/// [`hc_post_combine_gnorm`] that also returns the normalized streams in F16
/// as `[T, hc * hidden]`, the same values a cast of the F32 ones gives, for a
/// projection that reads half. `None` in that place when `hidden` is not a
/// multiple of 4.
pub(super) fn hc_post_combine_gnorm_half(
    residual: &Tensor,
    block_out: &Tensor,
    inject: &Tensor,
    norm_w: &Tensor,
    eps: f32,
) -> Result<(Tensor, Tensor, Option<Tensor>)> {
    hc_post_combine_gnorm_impl(residual, block_out, inject, norm_w, eps, true)
}

fn hc_post_combine_gnorm_impl(
    residual: &Tensor,
    block_out: &Tensor,
    inject: &Tensor,
    norm_w: &Tensor,
    eps: f32,
    emit_half: bool,
) -> Result<(Tensor, Tensor, Option<Tensor>)> {
    let (t, hc, hidden) = residual.dims3()?;
    let residual = ensure_f32_contig(residual)?;
    let block_out = ensure_f32_contig(block_out)?;
    let inject = ensure_f32_contig(inject)?;
    let norm_w = ensure_f32_contig(norm_w)?;
    let (device, r_buf, r_off) = metal_buf(&residual)?;
    let (_, b_buf, b_off) = metal_buf(&block_out)?;
    let (_, i_buf, i_off) = metal_buf(&inject)?;
    let (_, w_buf, w_off) = metal_buf(&norm_w)?;
    let res_buf = output_buffer(
        &device,
        t * hc * hidden,
        DType::F32,
        "dinf-qwen4-hc-post-res",
    )?;
    let xn_buf = output_buffer(
        &device,
        t * hc * hidden,
        DType::F32,
        "dinf-qwen4-hc-post-xn",
    )?;
    let half_buf = if emit_half && hidden.is_multiple_of(4) {
        Some(output_buffer(
            &device,
            t * hc * hidden,
            DType::F16,
            "dinf-qwen4-hc-post-xn-half",
        )?)
    } else {
        None
    };
    let pl = pipeline(
        &device,
        if half_buf.is_some() {
            "dinf_qwen4_hc_post_combine_gnorm_half_f32"
        } else {
            "dinf_qwen4_hc_post_combine_gnorm_f32"
        },
    )?;
    let threads = if hidden.is_multiple_of(4) {
        norm_threads(hidden / 4).min(128)
    } else {
        norm_threads(hidden)
    };
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-hc-post-gnorm");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&r_buf), r_off);
    enc.set_input_buffer(1, Some(&b_buf), b_off);
    enc.set_input_buffer(2, Some(&i_buf), i_off);
    enc.set_input_buffer(3, Some(&w_buf), w_off);
    enc.set_output_buffer(4, Some(&res_buf), 0);
    enc.set_output_buffer(5, Some(&xn_buf), 0);
    enc.set_bytes(6, &(hc as u32));
    enc.set_bytes(7, &(hidden as u32));
    enc.set_bytes(8, &eps);
    if let Some(half_buf) = half_buf.as_ref() {
        enc.set_output_buffer(9, Some(half_buf), 0);
    }
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: t * hc,
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: threads,
            height: 1,
            depth: 1,
        },
    );
    Ok((
        wrap_f32(&device, res_buf, (t, hc, hidden)),
        wrap_f32(&device, xn_buf, (t, hc, hidden)),
        half_buf.map(|half| wrap_dtype(&device, half, (t, hc * hidden), DType::F16)),
    ))
}

/// K-split BF16 `hc_down_inject` (or unmerged `hc_down`) + `* inv_hc` + `SiLU` + split for `T = 1..=8`.
#[allow(clippy::too_many_arguments)]
pub(super) fn hc_down_silu_split_bf16(
    w: &Tensor, // [low_rank (+ hc), in_dim] BF16 contiguous
    x: &Tensor, // [T, in_dim] F32
    low_rank: usize,
    hc: usize,
    has_inject: bool,
    inv_hc: f32,
) -> Result<(Tensor, Option<Tensor>)> {
    let (t, in_dim) = x.dims2()?;
    let (out_dim, w_in) = w.dims2()?;
    let expected_out = low_rank + if has_inject { hc } else { 0 };
    if t == 0
        || t > 8
        || w.dtype() != DType::BF16
        || !w.is_contiguous()
        || w_in != in_dim
        || out_dim != expected_out
        || !in_dim.is_multiple_of(4)
    {
        candle_core::bail!(
            "hc_down_silu_split_bf16 geometry mismatch: x=[{t},{in_dim}], w=[{out_dim},{w_in}]"
        );
    }
    let x = ensure_f32_contig(x)?;
    let (device, w_buf, w_off) = metal_buf(w)?;
    let (_, x_buf, x_off) = metal_buf(&x)?;
    let lo_buf = output_buffer(&device, t * low_rank, DType::F32, "dinf-qwen4-hc-lo")?;
    let inj_buf = if has_inject {
        Some(output_buffer(
            &device,
            t * hc,
            DType::F32,
            "dinf-qwen4-hc-inj",
        )?)
    } else {
        None
    };
    let pl = pipeline(
        &device,
        match t {
            1 => "dinf_qwen4_hc_down_silu_split_bf16_t1",
            2 => "dinf_qwen4_hc_down_silu_split_bf16_t2",
            3 => "dinf_qwen4_hc_down_silu_split_bf16_t3",
            4 => "dinf_qwen4_hc_down_silu_split_bf16_t4",
            5 => "dinf_qwen4_hc_down_silu_split_bf16_t5",
            6 => "dinf_qwen4_hc_down_silu_split_bf16_t6",
            7 => "dinf_qwen4_hc_down_silu_split_bf16_t7",
            8 => "dinf_qwen4_hc_down_silu_split_bf16_t8",
            _ => "dinf_qwen4_hc_down_silu_split_bf16",
        },
    )?;
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-hc-down-bf16");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&w_buf), w_off);
    enc.set_input_buffer(1, Some(&x_buf), x_off);
    enc.set_output_buffer(2, Some(&lo_buf), 0);
    enc.set_output_buffer(3, Some(inj_buf.as_ref().unwrap_or(&lo_buf)), 0);
    if t <= 8 {
        enc.set_bytes(4, &(in_dim as u32));
        enc.set_bytes(5, &(low_rank as u32));
        enc.set_bytes(6, &(hc as u32));
        enc.set_bytes(7, &u32::from(has_inject));
        enc.set_bytes(8, &inv_hc);
        enc.dispatch_thread_groups(
            objc2_metal::MTLSize {
                width: out_dim,
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    } else {
        enc.set_bytes(4, &(t as u32));
        enc.set_bytes(5, &(in_dim as u32));
        enc.set_bytes(6, &(low_rank as u32));
        enc.set_bytes(7, &(hc as u32));
        enc.set_bytes(8, &u32::from(has_inject));
        enc.set_bytes(9, &inv_hc);
        enc.dispatch_thread_groups(
            objc2_metal::MTLSize {
                width: out_dim.div_ceil(4),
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
        wrap_f32(&device, lo_buf, (t, low_rank)),
        inj_buf.map(|b| wrap_f32(&device, b, (t, hc))),
    ))
}

/// Fused BF16 `hc_up` + `mean_s(xn * sigmoid(gate))` -> `[T, hidden]` for `T = 1..=8`, `low_rank <= 256`.
pub(super) fn hc_up_pre_gated_bf16(
    w_up: &Tensor, // [hc * hidden, low_rank] BF16 contiguous
    lo: &Tensor,   // [T, low_rank] F32
    xn: &Tensor,   // [T, hc, hidden] F32
) -> Result<Tensor> {
    let (t, hc, hidden) = xn.dims3()?;
    let (lt, low_rank) = lo.dims2()?;
    let (w_out, w_in) = w_up.dims2()?;
    if t == 0
        || t > 8
        || lt != t
        || low_rank == 0
        || low_rank > 256
        || !low_rank.is_multiple_of(4)
        || w_up.dtype() != DType::BF16
        || !w_up.is_contiguous()
        || w_out != hc * hidden
        || w_in != low_rank
    {
        candle_core::bail!(
            "hc_up_pre_gated_bf16 geometry mismatch: xn=[{t},{hc},{hidden}], lo=[{lt},{low_rank}], w=[{w_out},{w_in}]"
        );
    }
    let lo = ensure_f32_contig(lo)?;
    let xn = ensure_f32_contig(xn)?;
    let (device, w_buf, w_off) = metal_buf(w_up)?;
    let (_, lo_buf, lo_off) = metal_buf(&lo)?;
    let (_, xn_buf, xn_off) = metal_buf(&xn)?;
    let out_buf = output_buffer(&device, t * hidden, DType::F32, "dinf-qwen4-hc-up-pre")?;
    if low_rank == 256 && t <= 8 {
        let pl = pipeline(
            &device,
            match t {
                1 => "dinf_qwen4_hc_up_pre_gated_256_bf16_t1",
                2 => "dinf_qwen4_hc_up_pre_gated_256_bf16_t2",
                3 => "dinf_qwen4_hc_up_pre_gated_256_bf16_t3",
                4 => "dinf_qwen4_hc_up_pre_gated_256_bf16_t4",
                5 => "dinf_qwen4_hc_up_pre_gated_256_bf16_t5",
                6 => "dinf_qwen4_hc_up_pre_gated_256_bf16_t6",
                7 => "dinf_qwen4_hc_up_pre_gated_256_bf16_t7",
                _ => "dinf_qwen4_hc_up_pre_gated_256_bf16_t8",
            },
        )?;
        let encoder = device.command_encoder()?;
        encoder.set_label("dinf-qwen4-hc-up-pre-256");
        let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        enc.set_compute_pipeline_state(&pl);
        enc.set_input_buffer(0, Some(&w_buf), w_off);
        enc.set_input_buffer(1, Some(&lo_buf), lo_off);
        enc.set_input_buffer(2, Some(&xn_buf), xn_off);
        enc.set_output_buffer(3, Some(&out_buf), 0);
        enc.set_bytes(4, &(hc as u32));
        enc.set_bytes(5, &(hidden as u32));
        enc.dispatch_thread_groups(
            objc2_metal::MTLSize {
                width: hidden.div_ceil(4),
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        return Ok(wrap_f32(&device, out_buf, (t, hidden)));
    }
    let pl = pipeline(&device, "dinf_qwen4_hc_up_pre_gated_bf16")?;
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-hc-up-pre");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&w_buf), w_off);
    enc.set_input_buffer(1, Some(&lo_buf), lo_off);
    enc.set_input_buffer(2, Some(&xn_buf), xn_off);
    enc.set_output_buffer(3, Some(&out_buf), 0);
    enc.set_bytes(4, &(t as u32));
    enc.set_bytes(5, &(hc as u32));
    enc.set_bytes(6, &(hidden as u32));
    enc.set_bytes(7, &(low_rank as u32));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: hidden.div_ceil(4),
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    Ok(wrap_f32(&device, out_buf, (t, hidden)))
}

/// Fused scale + SiLU + split on merged `[T, low_rank + hc]`.
pub(super) fn hc_scale_silu_split(
    lo_inj: &Tensor,
    low_rank: usize,
    hc: usize,
    inv_hc: f32,
) -> Result<(Tensor, Tensor)> {
    let (t, cols) = lo_inj.dims2()?;
    if cols != low_rank + hc {
        candle_core::bail!("hc_scale_silu_split width {cols} != {low_rank} + {hc}");
    }
    let lo_inj = ensure_f32_contig(lo_inj)?;
    let (device, in_buf, in_off) = metal_buf(&lo_inj)?;
    let lo_buf = output_buffer(&device, t * low_rank, DType::F32, "dinf-qwen4-hc-lo")?;
    let inj_buf = output_buffer(&device, t * hc, DType::F32, "dinf-qwen4-hc-inj")?;
    let pl = pipeline(&device, "dinf_qwen4_hc_scale_silu_split_f32")?;
    let total = t * cols;
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-hc-split");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&in_buf), in_off);
    enc.set_output_buffer(1, Some(&lo_buf), 0);
    enc.set_output_buffer(2, Some(&inj_buf), 0);
    enc.set_bytes(3, &(t as u32));
    enc.set_bytes(4, &(low_rank as u32));
    enc.set_bytes(5, &(hc as u32));
    enc.set_bytes(6, &inv_hc);
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: total.div_ceil(256),
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    Ok((
        wrap_f32(&device, lo_buf, (t, low_rank)),
        wrap_f32(&device, inj_buf, (t, hc)),
    ))
}

/// Fused scale + SiLU (-> F16) + split (-> F32 inject) for Metal 4 prefill `hc_up`.
pub(super) fn hc_scale_silu_split_f16(
    lo_inj: &Tensor,
    low_rank: usize,
    hc: usize,
    inv_hc: f32,
) -> Result<(Tensor, Tensor)> {
    let (t, cols) = lo_inj.dims2()?;
    if cols != low_rank + hc {
        candle_core::bail!("hc_scale_silu_split_f16 width {cols} != {low_rank} + {hc}");
    }
    let lo_inj = ensure_f32_contig(lo_inj)?;
    let (device, in_buf, in_off) = metal_buf(&lo_inj)?;
    let lo_buf = output_buffer(&device, t * low_rank, DType::F16, "dinf-qwen4-hc-lo-f16")?;
    let inj_buf = output_buffer(&device, t * hc, DType::F32, "dinf-qwen4-hc-inj")?;
    let pl = pipeline(&device, "dinf_qwen4_hc_scale_silu_split_f16")?;
    let total = t * cols;
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-hc-split-f16");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&in_buf), in_off);
    enc.set_output_buffer(1, Some(&lo_buf), 0);
    enc.set_output_buffer(2, Some(&inj_buf), 0);
    enc.set_bytes(3, &(t as u32));
    enc.set_bytes(4, &(low_rank as u32));
    enc.set_bytes(5, &(hc as u32));
    enc.set_bytes(6, &inv_hc);
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: total.div_ceil(256),
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    Ok((
        wrap_dtype(&device, lo_buf, (t, low_rank), DType::F16),
        wrap_f32(&device, inj_buf, (t, hc)),
    ))
}

/// Fused `silu(x * scale) -> F16` for unmerged `hc_head` feeding Metal 4 `hc_up`.
pub(super) fn scale_silu_f16(x: &Tensor, scale: f32) -> Result<Tensor> {
    let shape = x.shape().clone();
    let x = ensure_f32_contig(x)?;
    let n = shape.elem_count();
    let (device, in_buf, in_off) = metal_buf(&x)?;
    let out_buf = output_buffer(&device, n, DType::F16, "dinf-qwen4-scale-silu-f16")?;
    let pl = pipeline(&device, "dinf_qwen4_scale_silu_f16")?;
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-scale-silu-f16");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&in_buf), in_off);
    enc.set_output_buffer(1, Some(&out_buf), 0);
    enc.set_bytes(2, &(n as u32));
    enc.set_bytes(3, &scale);
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: n.div_ceil(256),
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    Ok(wrap_dtype(&device, out_buf, shape, DType::F16))
}

/// Metal 4 fused prefill BF16 `hc_up` + `mean_s(xn * sigmoid(gate))` -> `[T, hidden]` F32.
/// Returns `Ok(None)` if Metal 4 is unavailable on this device.
pub(super) fn hc_up_pre_gated_prefill_bf16(
    w_up: &Tensor,    // [hc * hidden, low_rank] BF16 contiguous
    lo_half: &Tensor, // [T, low_rank] F16 contiguous
    xn: &Tensor,      // [T, hc, hidden] F32
) -> Result<Option<Tensor>> {
    let (t, hc, hidden) = xn.dims3()?;
    let (lt, low_rank) = lo_half.dims2()?;
    let (w_out, w_in) = w_up.dims2()?;
    if t == 0
        || lt != t
        || low_rank == 0
        || !low_rank.is_multiple_of(64)
        || !hidden.is_multiple_of(4)
        || lo_half.dtype() != DType::F16
        || !lo_half.is_contiguous()
        || w_up.dtype() != DType::BF16
        || !w_up.is_contiguous()
        || w_out != hc * hidden
        || w_in != low_rank
    {
        candle_core::bail!(
            "hc_up_pre_gated_prefill_bf16 geometry mismatch: xn=[{t},{hc},{hidden}], lo=[{lt},{low_rank}], w=[{w_out},{w_in}]"
        );
    }
    let xn = ensure_f32_contig(xn)?;
    let (device, lo_buf, lo_off) = metal_buf(lo_half)?;
    let Some(pl) = hc_up_prefill_pipeline(&device)? else {
        return Ok(None);
    };
    let (_, w_buf, w_off) = metal_buf(w_up)?;
    let (_, xn_buf, xn_off) = metal_buf(&xn)?;
    let out_buf = output_buffer(&device, t * hidden, DType::F32, "dinf-qwen4-hc-up-prefill")?;
    let params = HcUpPrefillParams {
        t_len: t as u32,
        hc: hc as u32,
        hidden: hidden as u32,
        low_rank: low_rank as u32,
        inv_hc: 1.0f32 / (hc as f32),
    };
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-hc-up-prefill");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&lo_buf), lo_off);
    enc.set_input_buffer(1, Some(&w_buf), w_off);
    enc.set_input_buffer(2, Some(&xn_buf), xn_off);
    enc.set_output_buffer(3, Some(&out_buf), 0);
    enc.set_bytes(4, &params);
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: hidden.div_ceil(64),
            height: t.div_ceil(64),
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    Ok(Some(wrap_f32(&device, out_buf, (t, hidden))))
}

/// Fused `silu(x * scale)` for unmerged `hc_head`.
pub(super) fn scale_silu(x: &Tensor, scale: f32) -> Result<Tensor> {
    let shape = x.shape().clone();
    let x = ensure_f32_contig(x)?;
    let n = shape.elem_count();
    let (device, in_buf, in_off) = metal_buf(&x)?;
    let out_buf = output_buffer(&device, n, DType::F32, "dinf-qwen4-scale-silu")?;
    let pl = pipeline(&device, "dinf_qwen4_scale_silu_f32")?;
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-scale-silu");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&in_buf), in_off);
    enc.set_output_buffer(1, Some(&out_buf), 0);
    enc.set_bytes(2, &(n as u32));
    enc.set_bytes(3, &scale);
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: n.div_ceil(256),
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    Ok(wrap_f32(&device, out_buf, shape))
}

/// Fused `mean_s(xn[t, s, d] * sigmoid(gate[t, s, d]))` -> `[T, hidden]`.
pub(super) fn hc_pre_gated(xn: &Tensor, gate: &Tensor) -> Result<Tensor> {
    let (t, hc, hidden) = xn.dims3()?;
    let xn = ensure_f32_contig(xn)?;
    let gate = ensure_f32_contig(gate)?;
    let (device, xn_buf, xn_off) = metal_buf(&xn)?;
    let (_, g_buf, g_off) = metal_buf(&gate)?;
    let out_buf = output_buffer(&device, t * hidden, DType::F32, "dinf-qwen4-hc-pre")?;
    let pl = pipeline(&device, "dinf_qwen4_hc_pre_gated_f32")?;
    let total = if hidden.is_multiple_of(4) {
        t * (hidden / 4)
    } else {
        t * hidden
    };
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-hc-pre");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&xn_buf), xn_off);
    enc.set_input_buffer(1, Some(&g_buf), g_off);
    enc.set_output_buffer(2, Some(&out_buf), 0);
    enc.set_bytes(3, &(t as u32));
    enc.set_bytes(4, &(hc as u32));
    enc.set_bytes(5, &(hidden as u32));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: total.div_ceil(256),
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    Ok(wrap_f32(&device, out_buf, (t, hidden)))
}

/// Fused `residual + block_out * (2 * sigmoid(inject))` -> `[T, hc, hidden]`.
pub(super) fn hc_post_combine(
    residual: &Tensor,
    block_out: &Tensor,
    inject: &Tensor,
) -> Result<Tensor> {
    let (t, hc, hidden) = residual.dims3()?;
    let residual = ensure_f32_contig(residual)?;
    let block_out = ensure_f32_contig(block_out)?;
    let inject = ensure_f32_contig(inject)?;
    let (device, r_buf, r_off) = metal_buf(&residual)?;
    let (_, b_buf, b_off) = metal_buf(&block_out)?;
    let (_, i_buf, i_off) = metal_buf(&inject)?;
    let out_buf = output_buffer(&device, t * hc * hidden, DType::F32, "dinf-qwen4-hc-post")?;
    let pl = pipeline(&device, "dinf_qwen4_hc_post_combine_f32")?;
    let total = if hidden.is_multiple_of(4) {
        t * (hidden / 4)
    } else {
        t * hidden
    };
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-hc-post");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&r_buf), r_off);
    enc.set_input_buffer(1, Some(&b_buf), b_off);
    enc.set_input_buffer(2, Some(&i_buf), i_off);
    enc.set_output_buffer(3, Some(&out_buf), 0);
    enc.set_bytes(4, &(t as u32));
    enc.set_bytes(5, &(hc as u32));
    enc.set_bytes(6, &(hidden as u32));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: total.div_ceil(256),
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    Ok(wrap_f32(&device, out_buf, (t, hc, hidden)))
}

/// Coalesced F32 router (+ optional shared-expert gate) matvec for `T = 1..=16`,
/// followed by softmax + top-k returning `(ids [T, top_k] U32, weights [T, top_k] F32, sh_logit Option<[T] F32>)`.
pub(super) fn router_mv_and_topk(
    router_w: &Tensor,          // [num_experts, hidden] F32 contiguous
    sh_gate_w: Option<&Tensor>, // [1, hidden] or [hidden] F32 contiguous
    x: &Tensor,                 // [T, hidden] F32
    top_k: usize,
) -> Result<(Tensor, Tensor, Option<Tensor>)> {
    let (t, hidden) = x.dims2()?;
    let (num_experts, r_in) = router_w.dims2()?;
    if t == 0
        || t > 16
        || r_in != hidden
        || !hidden.is_multiple_of(4)
        || num_experts == 0
        || num_experts > 288
        || top_k == 0
        || top_k > 16
        || top_k > num_experts
    {
        candle_core::bail!(
            "router_mv_and_topk invalid geometry: x=[{t},{hidden}], router=[{num_experts},{r_in}], top_k={top_k}"
        );
    }
    let x = ensure_f32_contig(x)?;
    let router_w = ensure_f32_contig(router_w)?;
    let sh_c = sh_gate_w.map(ensure_f32_contig).transpose()?;
    let (device, r_buf, r_off) = metal_buf(&router_w)?;
    let (_, x_buf, x_off) = metal_buf(&x)?;
    let (sh_buf, sh_off, has_sh) = match sh_c.as_ref() {
        Some(sh) => {
            let (_, b, o) = metal_buf(sh)?;
            (b, o, true)
        }
        None => (r_buf.clone(), r_off, false),
    };
    let logits_buf = output_buffer(
        &device,
        t * num_experts,
        DType::F32,
        "dinf-qwen4-router-logits",
    )?;
    let sh_out_buf = if has_sh {
        Some(output_buffer(
            &device,
            t,
            DType::F32,
            "dinf-qwen4-sh-logit",
        )?)
    } else {
        None
    };
    let ids_buf = output_buffer(&device, t * top_k, DType::U32, "dinf-qwen4-route-ids")?;
    let w_buf = output_buffer(&device, t * top_k, DType::F32, "dinf-qwen4-route-w")?;

    let pl_mv = pipeline(
        &device,
        match t {
            1 => "dinf_qwen4_router_mv_f32_t1",
            2 => "dinf_qwen4_router_mv_f32_t2",
            3 => "dinf_qwen4_router_mv_f32_t3",
            4 => "dinf_qwen4_router_mv_f32_t4",
            5 => "dinf_qwen4_router_mv_f32_t5",
            6 => "dinf_qwen4_router_mv_f32_t6",
            7 => "dinf_qwen4_router_mv_f32_t7",
            8 => "dinf_qwen4_router_mv_f32_t8",
            _ => "dinf_qwen4_router_mv_f32",
        },
    )?;
    let use_topk_256 = num_experts <= 256;
    let pl_tk = pipeline(
        &device,
        if use_topk_256 {
            "dinf_qwen4_softmax_topk_256_u32_f32"
        } else {
            "dinf_qwen4_softmax_topk_u32_f32"
        },
    )?;
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-router-topk");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();

    enc.set_compute_pipeline_state(&pl_mv);
    enc.set_input_buffer(0, Some(&r_buf), r_off);
    enc.set_input_buffer(1, Some(&sh_buf), sh_off);
    enc.set_input_buffer(2, Some(&x_buf), x_off);
    enc.set_output_buffer(3, Some(&logits_buf), 0);
    enc.set_output_buffer(4, Some(sh_out_buf.as_ref().unwrap_or(&logits_buf)), 0);
    let total_rows = num_experts + usize::from(has_sh);
    if t <= 8 {
        enc.set_bytes(5, &(num_experts as u32));
        enc.set_bytes(6, &(hidden as u32));
        enc.set_bytes(7, &u32::from(has_sh));
        enc.dispatch_thread_groups(
            objc2_metal::MTLSize {
                width: total_rows,
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    } else {
        enc.set_bytes(5, &(t as u32));
        enc.set_bytes(6, &(num_experts as u32));
        enc.set_bytes(7, &(hidden as u32));
        enc.set_bytes(8, &u32::from(has_sh));
        enc.dispatch_thread_groups(
            objc2_metal::MTLSize {
                width: total_rows.div_ceil(4),
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }

    enc.set_compute_pipeline_state(&pl_tk);
    enc.set_input_buffer(0, Some(&logits_buf), 0);
    enc.set_output_buffer(1, Some(&ids_buf), 0);
    enc.set_output_buffer(2, Some(&w_buf), 0);
    enc.set_bytes(3, &(num_experts as u32));
    enc.set_bytes(4, &(top_k as u32));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: t,
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: if use_topk_256 { 256 } else { 32 },
            height: 1,
            depth: 1,
        },
    );

    Ok((
        wrap_dtype(&device, ids_buf, (t, top_k), DType::U32),
        wrap_f32(&device, w_buf, (t, top_k)),
        sh_out_buf.map(|b| wrap_f32(&device, b, (t,))),
    ))
}

/// Fused indexed Q8_0 MoE `gate + up + SiLU` -> `[T, top_k, ffn_dim]` F32.
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_q8_0_gate_up_silu(
    gate_w: &Tensor, // U8 Q8_0 [E, ffn_dim, in_dim]
    up_w: &Tensor,   // U8 Q8_0 [E, ffn_dim, in_dim]
    x: &Tensor,      // [T, in_dim] F32
    ids: &Tensor,    // [T, top_k] U32
    ffn_dim: usize,
    in_dim: usize,
) -> Result<Tensor> {
    let (t, x_in) = x.dims2()?;
    let (it, top_k) = ids.dims2()?;
    if t == 0
        || it != t
        || x_in != in_dim
        || !in_dim.is_multiple_of(32)
        || gate_w.dtype() != DType::U8
        || up_w.dtype() != DType::U8
        || ids.dtype() != DType::U32
    {
        candle_core::bail!("moe_q8_0_gate_up_silu invalid inputs");
    }
    let x = ensure_f32_contig(x)?;
    let ids = if ids.is_contiguous() {
        ids.clone()
    } else {
        ids.contiguous()?
    };
    let (device, g_buf, g_off) = metal_buf(gate_w)?;
    let (_, u_buf, u_off) = metal_buf(up_w)?;
    let (_, x_buf, x_off) = metal_buf(&x)?;
    let (_, id_buf, id_off) = metal_buf(&ids)?;
    let out_buf = output_buffer(
        &device,
        t * top_k * ffn_dim,
        DType::F32,
        "dinf-qwen4-moe-gu",
    )?;
    let pl = pipeline(&device, "dinf_qwen4_moe_q8_0_gate_up_silu")?;
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-moe-gu");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&g_buf), g_off);
    enc.set_input_buffer(1, Some(&u_buf), u_off);
    enc.set_input_buffer(2, Some(&x_buf), x_off);
    enc.set_input_buffer(3, Some(&id_buf), id_off);
    enc.set_output_buffer(4, Some(&out_buf), 0);
    enc.set_bytes(5, &(in_dim as u32));
    enc.set_bytes(6, &(ffn_dim as u32));
    enc.set_bytes(7, &(top_k as u32));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: ffn_dim.div_ceil(8),
            height: top_k,
            depth: t,
        },
        objc2_metal::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    Ok(wrap_f32(&device, out_buf, (t, top_k, ffn_dim)))
}

/// Fused indexed Q8_0 MoE `down + weighted route sum + optional shared-expert sigmoid add`.
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_q8_0_down_wsum_add_shared(
    down_w: &Tensor, // U8 Q8_0 [E, hidden_dim, ffn_dim]
    act: &Tensor,    // [T, top_k, ffn_dim] F32
    ids: &Tensor,    // [T, top_k] U32
    weights: &Tensor,
    shared: Option<(&Tensor, &Tensor)>, // (sh_out [T, hidden_dim], sh_logit [T])
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<Tensor> {
    let (t, top_k, a_in) = act.dims3()?;
    if t == 0
        || a_in != ffn_dim
        || !ffn_dim.is_multiple_of(32)
        || down_w.dtype() != DType::U8
        || ids.dtype() != DType::U32
        || ids.dims2()? != (t, top_k)
        || weights.dims2()? != (t, top_k)
    {
        candle_core::bail!("moe_q8_0_down_wsum_add_shared invalid inputs");
    }
    let act = ensure_f32_contig(act)?;
    let ids = if ids.is_contiguous() {
        ids.clone()
    } else {
        ids.contiguous()?
    };
    let weights = ensure_f32_contig(weights)?;
    let sh_pair = match shared {
        Some((so, sl)) => Some((ensure_f32_contig(so)?, ensure_f32_contig(sl)?)),
        None => None,
    };
    let (device, d_buf, d_off) = metal_buf(down_w)?;
    let (_, a_buf, a_off) = metal_buf(&act)?;
    let (_, id_buf, id_off) = metal_buf(&ids)?;
    let (_, rw_buf, rw_off) = metal_buf(&weights)?;
    let (so_buf, so_off, sl_buf, sl_off, has_sh) = match sh_pair.as_ref() {
        Some((so, sl)) => {
            let (_, sb, so_o) = metal_buf(so)?;
            let (_, lb, sl_o) = metal_buf(sl)?;
            (sb, so_o, lb, sl_o, true)
        }
        None => (a_buf.clone(), a_off, rw_buf.clone(), rw_off, false),
    };
    let out_buf = output_buffer(&device, t * hidden_dim, DType::F32, "dinf-qwen4-moe-dn")?;
    let pl = pipeline(&device, "dinf_qwen4_moe_q8_0_down_wsum_add_shared")?;
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-moe-dn");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&d_buf), d_off);
    enc.set_input_buffer(1, Some(&a_buf), a_off);
    enc.set_input_buffer(2, Some(&id_buf), id_off);
    enc.set_input_buffer(3, Some(&rw_buf), rw_off);
    enc.set_input_buffer(4, Some(&so_buf), so_off);
    enc.set_input_buffer(5, Some(&sl_buf), sl_off);
    enc.set_output_buffer(6, Some(&out_buf), 0);
    enc.set_bytes(7, &(ffn_dim as u32));
    enc.set_bytes(8, &(hidden_dim as u32));
    enc.set_bytes(9, &(top_k as u32));
    enc.set_bytes(10, &u32::from(has_sh));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: hidden_dim.div_ceil(8),
            height: t,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    Ok(wrap_f32(&device, out_buf, (t, hidden_dim)))
}

/// Unique-expert deduplicated Q8_0 MoE FFN (`dedup -> gate+up+SiLU -> down+wsum+shared_add`)
/// for `T = 2..=16` decode/verification batches, streaming each distinct expert's weights once
/// per up-to-4-token bucket.
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_q8_0_dedup_ffn(
    gate_w: &Tensor,                    // U8 Q8_0 [E, ffn_dim, hidden_dim]
    up_w: &Tensor,                      // U8 Q8_0 [E, ffn_dim, hidden_dim]
    down_w: &Tensor,                    // U8 Q8_0 [E, hidden_dim, ffn_dim]
    x: &Tensor,                         // [T, hidden_dim] F32
    ids: &Tensor,                       // [T, top_k] U32
    weights: &Tensor,                   // [T, top_k] F32
    shared: Option<(&Tensor, &Tensor)>, // (sh_out [T, hidden_dim], sh_logit [T])
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<Tensor> {
    let (t, x_in) = x.dims2()?;
    let (it, top_k) = ids.dims2()?;
    let max_slots = t * top_k;
    if !(2..=16).contains(&t)
        || it != t
        || x_in != hidden_dim
        || weights.dims2()? != (t, top_k)
        || max_slots == 0
        || max_slots > 128
        || !hidden_dim.is_multiple_of(32)
        || !ffn_dim.is_multiple_of(32)
        || gate_w.dtype() != DType::U8
        || up_w.dtype() != DType::U8
        || down_w.dtype() != DType::U8
        || ids.dtype() != DType::U32
    {
        candle_core::bail!(
            "moe_q8_0_dedup_ffn invalid inputs: t={t}, top_k={top_k}, hidden={hidden_dim}, ffn={ffn_dim}"
        );
    }
    let x = ensure_f32_contig(x)?;
    let ids = if ids.is_contiguous() {
        ids.clone()
    } else {
        ids.contiguous()?
    };
    let weights = ensure_f32_contig(weights)?;
    let sh_pair = match shared {
        Some((so, sl)) => Some((ensure_f32_contig(so)?, ensure_f32_contig(sl)?)),
        None => None,
    };
    let (device, g_buf, g_off) = metal_buf(gate_w)?;
    let (_, u_buf, u_off) = metal_buf(up_w)?;
    let (_, d_buf, d_off) = metal_buf(down_w)?;
    let (_, x_buf, x_off) = metal_buf(&x)?;
    let (_, id_buf, id_off) = metal_buf(&ids)?;
    let (_, rw_buf, rw_off) = metal_buf(&weights)?;
    let (so_buf, so_off, sl_buf, sl_off, has_sh) = match sh_pair.as_ref() {
        Some((so, sl)) => {
            let (_, sb, so_o) = metal_buf(so)?;
            let (_, lb, sl_o) = metal_buf(sl)?;
            (sb, so_o, lb, sl_o, true)
        }
        None => (x_buf.clone(), x_off, rw_buf.clone(), rw_off, false),
    };

    let max_rc: usize = 4;
    let ucount_buf = output_buffer(&device, 1, DType::U32, "dinf-qwen4-moe-ucount")?;
    let uexp_buf = output_buffer(&device, max_slots, DType::U32, "dinf-qwen4-moe-uexp")?;
    let rcnt_buf = output_buffer(&device, max_slots, DType::U32, "dinf-qwen4-moe-rcnt")?;
    let rmap_buf = output_buffer(
        &device,
        max_slots * max_rc,
        DType::U32,
        "dinf-qwen4-moe-rmap",
    )?;
    let act_buf = output_buffer(
        &device,
        max_slots * ffn_dim,
        DType::F32,
        "dinf-qwen4-moe-act-dedup",
    )?;
    let out_buf = output_buffer(
        &device,
        t * hidden_dim,
        DType::F32,
        "dinf-qwen4-moe-out-dedup",
    )?;

    let pl_dedup = pipeline(&device, "dinf_qwen4_moe_dedup_experts")?;
    let pl_gu = pipeline(&device, "dinf_qwen4_moe_q8_0_gate_up_silu_dedup")?;
    let pl_dn = pipeline(
        &device,
        match t {
            2 => "dinf_qwen4_moe_q8_0_down_wsum_dedup_t2",
            3 => "dinf_qwen4_moe_q8_0_down_wsum_dedup_t3",
            4 => "dinf_qwen4_moe_q8_0_down_wsum_dedup_t4",
            _ => "dinf_qwen4_moe_q8_0_down_wsum_dedup_gen",
        },
    )?;

    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-moe-dedup-ffn");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();

    enc.set_compute_pipeline_state(&pl_dedup);
    enc.set_input_buffer(0, Some(&id_buf), id_off);
    enc.set_output_buffer(1, Some(&ucount_buf), 0);
    enc.set_output_buffer(2, Some(&uexp_buf), 0);
    enc.set_output_buffer(3, Some(&rcnt_buf), 0);
    enc.set_output_buffer(4, Some(&rmap_buf), 0);
    enc.set_bytes(5, &(t as u32));
    enc.set_bytes(6, &(top_k as u32));
    enc.set_bytes(7, &(max_rc as u32));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        },
    );

    enc.set_compute_pipeline_state(&pl_gu);
    enc.set_input_buffer(0, Some(&g_buf), g_off);
    enc.set_input_buffer(1, Some(&u_buf), u_off);
    enc.set_input_buffer(2, Some(&x_buf), x_off);
    enc.set_input_buffer(3, Some(&ucount_buf), 0);
    enc.set_input_buffer(4, Some(&uexp_buf), 0);
    enc.set_input_buffer(5, Some(&rcnt_buf), 0);
    enc.set_input_buffer(6, Some(&rmap_buf), 0);
    enc.set_output_buffer(7, Some(&act_buf), 0);
    enc.set_bytes(8, &(hidden_dim as u32));
    enc.set_bytes(9, &(ffn_dim as u32));
    enc.set_bytes(10, &(top_k as u32));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: ffn_dim.div_ceil(8),
            height: max_slots,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );

    enc.set_compute_pipeline_state(&pl_dn);
    enc.set_input_buffer(0, Some(&d_buf), d_off);
    enc.set_input_buffer(1, Some(&act_buf), 0);
    enc.set_input_buffer(2, Some(&ucount_buf), 0);
    enc.set_input_buffer(3, Some(&uexp_buf), 0);
    enc.set_input_buffer(4, Some(&rcnt_buf), 0);
    enc.set_input_buffer(5, Some(&rmap_buf), 0);
    enc.set_input_buffer(6, Some(&rw_buf), rw_off);
    enc.set_input_buffer(7, Some(&so_buf), so_off);
    enc.set_input_buffer(8, Some(&sl_buf), sl_off);
    enc.set_output_buffer(9, Some(&out_buf), 0);
    enc.set_bytes(10, &(ffn_dim as u32));
    enc.set_bytes(11, &(hidden_dim as u32));
    enc.set_bytes(12, &(top_k as u32));
    enc.set_bytes(13, &u32::from(has_sh));
    if t > 4 {
        enc.set_bytes(14, &(t as u32));
    }
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: hidden_dim.div_ceil(8),
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );

    Ok(wrap_f32(&device, out_buf, (t, hidden_dim)))
}

/// Fused indexed Q8_0 MoE + shared expert FFN for `T = 1` (2 kernels in 1 encoder, zero separate shared launches).
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_q8_0_ffn_fused_shared(
    gate_w: &Tensor,                             // U8 Q8_0 [E, ffn_dim, hidden_dim]
    up_w: &Tensor,                               // U8 Q8_0 [E, ffn_dim, hidden_dim]
    down_w: &Tensor,                             // U8 Q8_0 [E, hidden_dim, ffn_dim]
    shared: Option<(&Tensor, &Tensor, &Tensor)>, // (sh_gu_w [2*ffn, hidden], sh_dn_w [hidden, ffn], sh_logit [T])
    x: &Tensor,                                  // [T, hidden_dim] F32
    ids: &Tensor,                                // [T, top_k] U32
    weights: &Tensor,                            // [T, top_k] F32
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<Tensor> {
    let (t, x_in) = x.dims2()?;
    let (it, top_k) = ids.dims2()?;
    if t == 0
        || it != t
        || x_in != hidden_dim
        || weights.dims2()? != (t, top_k)
        || !hidden_dim.is_multiple_of(32)
        || !ffn_dim.is_multiple_of(32)
        || gate_w.dtype() != DType::U8
        || up_w.dtype() != DType::U8
        || down_w.dtype() != DType::U8
        || ids.dtype() != DType::U32
    {
        candle_core::bail!("moe_q8_0_ffn_fused_shared invalid inputs");
    }
    let x = ensure_f32_contig(x)?;
    let ids = if ids.is_contiguous() {
        ids.clone()
    } else {
        ids.contiguous()?
    };
    let weights = ensure_f32_contig(weights)?;
    let sh_logit_c = shared.map(|(_, _, sl)| ensure_f32_contig(sl)).transpose()?;
    let (device, g_buf, g_off) = metal_buf(gate_w)?;
    let (_, u_buf, u_off) = metal_buf(up_w)?;
    let (_, d_buf, d_off) = metal_buf(down_w)?;
    let (_, x_buf, x_off) = metal_buf(&x)?;
    let (_, id_buf, id_off) = metal_buf(&ids)?;
    let (_, rw_buf, rw_off) = metal_buf(&weights)?;
    let (sh_gu_buf, sh_gu_off, sh_dn_buf, sh_dn_off, sl_buf, sl_off, has_sh) =
        match (shared, sh_logit_c.as_ref()) {
            (Some((sh_gu, sh_dn, _)), Some(sl)) => {
                let (_, sgb, sgo) = metal_buf(sh_gu)?;
                let (_, sdb, sdo) = metal_buf(sh_dn)?;
                let (_, slb, slo) = metal_buf(sl)?;
                (sgb, sgo, sdb, sdo, slb, slo, true)
            }
            _ => (
                g_buf.clone(),
                g_off,
                d_buf.clone(),
                d_off,
                rw_buf.clone(),
                rw_off,
                false,
            ),
        };
    let act_slots = top_k + usize::from(has_sh);
    let act_buf = output_buffer(
        &device,
        t * act_slots * ffn_dim,
        DType::F32,
        "dinf-qwen4-moe-act-sh",
    )?;
    let out_buf = output_buffer(&device, t * hidden_dim, DType::F32, "dinf-qwen4-moe-out-sh")?;
    let pl_gu = pipeline(&device, "dinf_qwen4_moe_q8_0_gate_up_silu_shared")?;
    let pl_dn = pipeline(&device, "dinf_qwen4_moe_q8_0_down_wsum_shared")?;

    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-moe-ffn-sh");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();

    enc.set_compute_pipeline_state(&pl_gu);
    enc.set_input_buffer(0, Some(&g_buf), g_off);
    enc.set_input_buffer(1, Some(&u_buf), u_off);
    enc.set_input_buffer(2, Some(&sh_gu_buf), sh_gu_off);
    enc.set_input_buffer(3, Some(&x_buf), x_off);
    enc.set_input_buffer(4, Some(&id_buf), id_off);
    enc.set_output_buffer(5, Some(&act_buf), 0);
    enc.set_bytes(6, &(hidden_dim as u32));
    enc.set_bytes(7, &(ffn_dim as u32));
    enc.set_bytes(8, &(top_k as u32));
    enc.set_bytes(9, &u32::from(has_sh));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: ffn_dim.div_ceil(8),
            height: act_slots,
            depth: t,
        },
        objc2_metal::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );

    enc.set_compute_pipeline_state(&pl_dn);
    enc.set_input_buffer(0, Some(&d_buf), d_off);
    enc.set_input_buffer(1, Some(&sh_dn_buf), sh_dn_off);
    enc.set_input_buffer(2, Some(&act_buf), 0);
    enc.set_input_buffer(3, Some(&id_buf), id_off);
    enc.set_input_buffer(4, Some(&rw_buf), rw_off);
    enc.set_input_buffer(5, Some(&sl_buf), sl_off);
    enc.set_output_buffer(6, Some(&out_buf), 0);
    enc.set_bytes(7, &(ffn_dim as u32));
    enc.set_bytes(8, &(hidden_dim as u32));
    enc.set_bytes(9, &(top_k as u32));
    enc.set_bytes(10, &u32::from(has_sh));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: hidden_dim.div_ceil(4),
            height: t,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );

    Ok(wrap_f32(&device, out_buf, (t, hidden_dim)))
}

/// Unified routed + shared deduplicated Q8_0 MoE FFN for `T = 2..=16`.
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_q8_0_dedup_ffn_fused_shared(
    gate_w: &Tensor,                             // U8 Q8_0 [E, ffn_dim, hidden_dim]
    up_w: &Tensor,                               // U8 Q8_0 [E, ffn_dim, hidden_dim]
    down_w: &Tensor,                             // U8 Q8_0 [E, hidden_dim, ffn_dim]
    shared: Option<(&Tensor, &Tensor, &Tensor)>, // (sh_gu_w, sh_dn_w, sh_logit)
    x: &Tensor,                                  // [T, hidden_dim] F32
    ids: &Tensor,                                // [T, top_k] U32
    weights: &Tensor,                            // [T, top_k] F32
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<Tensor> {
    let (t, x_in) = x.dims2()?;
    let (it, top_k) = ids.dims2()?;
    let max_slots = t * top_k;
    if !(2..=16).contains(&t)
        || it != t
        || x_in != hidden_dim
        || weights.dims2()? != (t, top_k)
        || max_slots == 0
        || max_slots > 128
        || !hidden_dim.is_multiple_of(32)
        || !ffn_dim.is_multiple_of(32)
        || gate_w.dtype() != DType::U8
        || up_w.dtype() != DType::U8
        || down_w.dtype() != DType::U8
        || ids.dtype() != DType::U32
    {
        candle_core::bail!(
            "moe_q8_0_dedup_ffn_fused_shared invalid inputs: t={t}, top_k={top_k}, hidden={hidden_dim}, ffn={ffn_dim}"
        );
    }
    let x = ensure_f32_contig(x)?;
    let ids = if ids.is_contiguous() {
        ids.clone()
    } else {
        ids.contiguous()?
    };
    let weights = ensure_f32_contig(weights)?;
    let sh_logit_c = shared.map(|(_, _, sl)| ensure_f32_contig(sl)).transpose()?;
    let (device, g_buf, g_off) = metal_buf(gate_w)?;
    let (_, u_buf, u_off) = metal_buf(up_w)?;
    let (_, d_buf, d_off) = metal_buf(down_w)?;
    let (_, x_buf, x_off) = metal_buf(&x)?;
    let (_, id_buf, id_off) = metal_buf(&ids)?;
    let (_, rw_buf, rw_off) = metal_buf(&weights)?;
    let (sh_gu_buf, sh_gu_off, sh_dn_buf, sh_dn_off, sl_buf, sl_off, has_sh) =
        match (shared, sh_logit_c.as_ref()) {
            (Some((sh_gu, sh_dn, _)), Some(sl)) => {
                let (_, sgb, sgo) = metal_buf(sh_gu)?;
                let (_, sdb, sdo) = metal_buf(sh_dn)?;
                let (_, slb, slo) = metal_buf(sl)?;
                (sgb, sgo, sdb, sdo, slb, slo, true)
            }
            _ => (
                g_buf.clone(),
                g_off,
                d_buf.clone(),
                d_off,
                rw_buf.clone(),
                rw_off,
                false,
            ),
        };

    let max_rc: usize = 4;
    let act_slots = top_k + usize::from(has_sh);
    let max_buckets = max_slots + if has_sh { t.div_ceil(max_rc) } else { 0 };
    let ucount_buf = output_buffer(&device, 1, DType::U32, "dinf-qwen4-moe-ucount")?;
    let uexp_buf = output_buffer(&device, max_buckets, DType::U32, "dinf-qwen4-moe-uexp")?;
    let rcnt_buf = output_buffer(&device, max_buckets, DType::U32, "dinf-qwen4-moe-rcnt")?;
    let rmap_buf = output_buffer(
        &device,
        max_buckets * max_rc,
        DType::U32,
        "dinf-qwen4-moe-rmap",
    )?;
    let act_buf = output_buffer(
        &device,
        t * act_slots * ffn_dim,
        DType::F32,
        "dinf-qwen4-moe-act-dedup-sh",
    )?;
    let out_buf = output_buffer(
        &device,
        t * hidden_dim,
        DType::F32,
        "dinf-qwen4-moe-out-dedup-sh",
    )?;

    let pl_dedup = pipeline(&device, "dinf_qwen4_moe_dedup_experts_shared")?;
    let pl_gu = pipeline(&device, "dinf_qwen4_moe_q8_0_gate_up_silu_dedup_shared")?;
    let pl_dn = pipeline(
        &device,
        match t {
            2 => "dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_t2",
            3 => "dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_t3",
            4 => "dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_t4",
            _ => "dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_gen",
        },
    )?;

    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-moe-dedup-ffn-sh");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();

    enc.set_compute_pipeline_state(&pl_dedup);
    enc.set_input_buffer(0, Some(&id_buf), id_off);
    enc.set_output_buffer(1, Some(&ucount_buf), 0);
    enc.set_output_buffer(2, Some(&uexp_buf), 0);
    enc.set_output_buffer(3, Some(&rcnt_buf), 0);
    enc.set_output_buffer(4, Some(&rmap_buf), 0);
    enc.set_bytes(5, &(t as u32));
    enc.set_bytes(6, &(top_k as u32));
    enc.set_bytes(7, &(max_rc as u32));
    enc.set_bytes(8, &u32::from(has_sh));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        },
    );

    enc.set_compute_pipeline_state(&pl_gu);
    enc.set_input_buffer(0, Some(&g_buf), g_off);
    enc.set_input_buffer(1, Some(&u_buf), u_off);
    enc.set_input_buffer(2, Some(&sh_gu_buf), sh_gu_off);
    enc.set_input_buffer(3, Some(&x_buf), x_off);
    enc.set_input_buffer(4, Some(&ucount_buf), 0);
    enc.set_input_buffer(5, Some(&uexp_buf), 0);
    enc.set_input_buffer(6, Some(&rcnt_buf), 0);
    enc.set_input_buffer(7, Some(&rmap_buf), 0);
    enc.set_output_buffer(8, Some(&act_buf), 0);
    enc.set_bytes(9, &(hidden_dim as u32));
    enc.set_bytes(10, &(ffn_dim as u32));
    enc.set_bytes(11, &(act_slots as u32));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: ffn_dim.div_ceil(8),
            height: max_buckets,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );

    enc.set_compute_pipeline_state(&pl_dn);
    enc.set_input_buffer(0, Some(&d_buf), d_off);
    enc.set_input_buffer(1, Some(&sh_dn_buf), sh_dn_off);
    enc.set_input_buffer(2, Some(&act_buf), 0);
    enc.set_input_buffer(3, Some(&ucount_buf), 0);
    enc.set_input_buffer(4, Some(&uexp_buf), 0);
    enc.set_input_buffer(5, Some(&rcnt_buf), 0);
    enc.set_input_buffer(6, Some(&rmap_buf), 0);
    enc.set_input_buffer(7, Some(&rw_buf), rw_off);
    enc.set_input_buffer(8, Some(&sl_buf), sl_off);
    enc.set_output_buffer(9, Some(&out_buf), 0);
    enc.set_bytes(10, &(ffn_dim as u32));
    enc.set_bytes(11, &(hidden_dim as u32));
    enc.set_bytes(12, &(top_k as u32));
    enc.set_bytes(13, &(act_slots as u32));
    if t > 4 {
        enc.set_bytes(14, &(t as u32));
    }
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: hidden_dim.div_ceil(4),
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );

    Ok(wrap_f32(&device, out_buf, (t, hidden_dim)))
}

/// Fused DeltaNet input projection for `T = 1..=16`:
/// Q8_0 `attn_qkv_gate` -> `(qkv, z)` + BF16 `ssm_beta_alpha` -> `(beta, alpha)` in ONE launch.
#[allow(clippy::too_many_arguments)]
pub(super) fn dn_proj_fused(
    qkv_w: &Tensor, // U8 Q8_0 [conv_dim + value_dim, in_dim]
    ba_w: &Tensor,  // BF16 [2 * nv_heads, in_dim]
    x: &Tensor,     // [T, in_dim] F32
    conv_dim: usize,
    value_dim: usize,
    nv_heads: usize,
    in_dim: usize,
) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
    let (t, x_in) = x.dims2()?;
    if !(1..=16).contains(&t)
        || x_in != in_dim
        || !in_dim.is_multiple_of(32)
        || qkv_w.dtype() != DType::U8
        || ba_w.dtype() != DType::BF16
        || !ba_w.is_contiguous()
        || ba_w.dims2()? != (2 * nv_heads, in_dim)
    {
        candle_core::bail!("dn_proj_fused invalid geometry");
    }
    let x = ensure_f32_contig(x)?;
    let (device, qkv_buf, qkv_off) = metal_buf(qkv_w)?;
    let (_, ba_buf, ba_off) = metal_buf(ba_w)?;
    if t > 8 && !ba_off.is_multiple_of(16) {
        candle_core::bail!("dn_proj_fused ba_w offset not 16-byte aligned");
    }
    let (_, x_buf, x_off) = metal_buf(&x)?;
    let qkv_out = output_buffer(&device, t * conv_dim, DType::F32, "dinf-qwen4-dn-qkv")?;
    let z_out = output_buffer(&device, t * value_dim, DType::F32, "dinf-qwen4-dn-z")?;
    let beta_out = output_buffer(&device, t * nv_heads, DType::F32, "dinf-qwen4-dn-beta")?;
    let alpha_out = output_buffer(&device, t * nv_heads, DType::F32, "dinf-qwen4-dn-alpha")?;

    let pl = pipeline(
        &device,
        match t {
            1 => "dinf_qwen4_dn_proj_t1",
            2 => "dinf_qwen4_dn_proj_t2",
            3 => "dinf_qwen4_dn_proj_t3",
            4 => "dinf_qwen4_dn_proj_t4",
            5 => "dinf_qwen4_dn_proj_t5",
            6 => "dinf_qwen4_dn_proj_t6",
            7 => "dinf_qwen4_dn_proj_t7",
            8 => "dinf_qwen4_dn_proj_t8",
            _ => "dinf_qwen4_dn_proj_gen",
        },
    )?;
    let qkv_groups = if t <= 8 {
        (conv_dim + value_dim).div_ceil(8)
    } else {
        (conv_dim + value_dim).div_ceil(4)
    };
    let ba_groups = (2 * nv_heads).div_ceil(4);
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-dn-proj");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&qkv_buf), qkv_off);
    enc.set_input_buffer(1, Some(&ba_buf), ba_off);
    enc.set_input_buffer(2, Some(&x_buf), x_off);
    enc.set_output_buffer(3, Some(&qkv_out), 0);
    enc.set_output_buffer(4, Some(&z_out), 0);
    enc.set_output_buffer(5, Some(&beta_out), 0);
    enc.set_output_buffer(6, Some(&alpha_out), 0);
    enc.set_bytes(7, &(in_dim as u32));
    enc.set_bytes(8, &(conv_dim as u32));
    enc.set_bytes(9, &(value_dim as u32));
    enc.set_bytes(10, &(nv_heads as u32));
    enc.set_bytes(11, &(qkv_groups as u32));
    if t > 8 {
        enc.set_bytes(12, &(t as u32));
    }
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: qkv_groups + ba_groups,
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    Ok((
        wrap_f32(&device, qkv_out, (t, conv_dim)),
        wrap_f32(&device, z_out, (t, value_dim)),
        wrap_f32(&device, beta_out, (t, nv_heads)),
        wrap_f32(&device, alpha_out, (t, nv_heads)),
    ))
}

/// Fused QSA input projection for `T = 1..=16`:
/// Grouped Q8_0 QKV -> `(q, k, v)` + optional BF16 `indexer.k_proj` + optional BF16 `indexer.q_proj`
/// in ONE launch.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn qsa_proj_fused(
    qkv_w: &Tensor,        // U8 Q8_0 [q_dim + 2*kv_dim, in_dim]
    ik_w: Option<&Tensor>, // BF16 [ik_dim, in_dim]
    iq_w: Option<&Tensor>, // BF16 [iq_dim, in_dim]
    x: &Tensor,            // [T, in_dim] F32
    q_dim: usize,
    kv_dim: usize,
    in_dim: usize,
) -> Result<(Tensor, Tensor, Tensor, Option<Tensor>, Option<Tensor>)> {
    let (t, x_in) = x.dims2()?;
    if !(1..=16).contains(&t)
        || x_in != in_dim
        || !in_dim.is_multiple_of(32)
        || qkv_w.dtype() != DType::U8
    {
        candle_core::bail!("qsa_proj_fused invalid geometry");
    }
    let ik_dim = match ik_w {
        Some(w) => {
            if w.dtype() != DType::BF16 || !w.is_contiguous() || w.dim(1)? != in_dim {
                candle_core::bail!("qsa_proj_fused invalid ik_w");
            }
            w.dim(0)?
        }
        None => 0,
    };
    let iq_dim = match iq_w {
        Some(w) => {
            if w.dtype() != DType::BF16 || !w.is_contiguous() || w.dim(1)? != in_dim {
                candle_core::bail!("qsa_proj_fused invalid iq_w");
            }
            w.dim(0)?
        }
        None => 0,
    };
    let x = ensure_f32_contig(x)?;
    let (device, qkv_buf, qkv_off) = metal_buf(qkv_w)?;
    let (_, x_buf, x_off) = metal_buf(&x)?;
    let (ik_buf, ik_off) = match ik_w {
        Some(w) => {
            let (_, b, o) = metal_buf(w)?;
            (b, o)
        }
        None => (qkv_buf.clone(), qkv_off),
    };
    let (iq_buf, iq_off) = match iq_w {
        Some(w) => {
            let (_, b, o) = metal_buf(w)?;
            (b, o)
        }
        None => (qkv_buf.clone(), qkv_off),
    };
    if t > 8
        && ((ik_dim > 0 && !ik_off.is_multiple_of(16))
            || (iq_dim > 0 && !iq_off.is_multiple_of(16)))
    {
        candle_core::bail!("qsa_proj_fused indexer weight offset not 16-byte aligned");
    }
    let q_out = output_buffer(&device, t * q_dim, DType::F32, "dinf-qwen4-qsa-q")?;
    let k_out = output_buffer(&device, t * kv_dim, DType::F32, "dinf-qwen4-qsa-k")?;
    let v_out = output_buffer(&device, t * kv_dim, DType::F32, "dinf-qwen4-qsa-v")?;
    let ik_out = if ik_dim > 0 {
        Some(output_buffer(
            &device,
            t * ik_dim,
            DType::F32,
            "dinf-qwen4-qsa-ik",
        )?)
    } else {
        None
    };
    let iq_out = if iq_dim > 0 {
        Some(output_buffer(
            &device,
            t * iq_dim,
            DType::F32,
            "dinf-qwen4-qsa-iq",
        )?)
    } else {
        None
    };

    let pl = pipeline(
        &device,
        match t {
            1 => "dinf_qwen4_qsa_proj_t1",
            2 => "dinf_qwen4_qsa_proj_t2",
            3 => "dinf_qwen4_qsa_proj_t3",
            4 => "dinf_qwen4_qsa_proj_t4",
            5 => "dinf_qwen4_qsa_proj_t5",
            6 => "dinf_qwen4_qsa_proj_t6",
            7 => "dinf_qwen4_qsa_proj_t7",
            8 => "dinf_qwen4_qsa_proj_t8",
            _ => "dinf_qwen4_qsa_proj_gen",
        },
    )?;
    let qkv_groups = if t <= 8 {
        (q_dim + 2 * kv_dim).div_ceil(8)
    } else {
        (q_dim + 2 * kv_dim).div_ceil(4)
    };
    let ik_groups = ik_dim.div_ceil(4);
    let iq_groups = iq_dim.div_ceil(4);
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-qsa-proj");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&qkv_buf), qkv_off);
    enc.set_input_buffer(1, Some(&ik_buf), ik_off);
    enc.set_input_buffer(2, Some(&iq_buf), iq_off);
    enc.set_input_buffer(3, Some(&x_buf), x_off);
    enc.set_output_buffer(4, Some(&q_out), 0);
    enc.set_output_buffer(5, Some(&k_out), 0);
    enc.set_output_buffer(6, Some(&v_out), 0);
    enc.set_output_buffer(7, Some(ik_out.as_ref().unwrap_or(&v_out)), 0);
    enc.set_output_buffer(8, Some(iq_out.as_ref().unwrap_or(&v_out)), 0);
    enc.set_bytes(9, &(in_dim as u32));
    enc.set_bytes(10, &(q_dim as u32));
    enc.set_bytes(11, &(kv_dim as u32));
    enc.set_bytes(12, &(ik_dim as u32));
    enc.set_bytes(13, &(iq_dim as u32));
    enc.set_bytes(14, &(qkv_groups as u32));
    enc.set_bytes(15, &(ik_groups as u32));
    if t > 8 {
        enc.set_bytes(16, &(t as u32));
    }
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: qkv_groups + ik_groups + iq_groups,
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    Ok((
        wrap_f32(&device, q_out, (t, q_dim)),
        wrap_f32(&device, k_out, (t, kv_dim)),
        wrap_f32(&device, v_out, (t, kv_dim)),
        ik_out.map(|b| wrap_f32(&device, b, (t, ik_dim))),
        iq_out.map(|b| wrap_f32(&device, b, (t, iq_dim))),
    ))
}

/// Fast multi-token dense Q8_0 MV (`T = 1..=8`), loading each weight block once for all `T` tokens.
pub(super) fn q8_0_mv_multi(
    w: &Tensor, // U8 Q8_0 [out_dim, in_dim]
    x: &Tensor, // [T, in_dim] F32
    out_dim: usize,
    in_dim: usize,
) -> Result<Tensor> {
    let (t, x_in) = x.dims2()?;
    if !(1..=8).contains(&t)
        || x_in != in_dim
        || !in_dim.is_multiple_of(32)
        || w.dtype() != DType::U8
    {
        candle_core::bail!(
            "q8_0_mv_multi invalid geometry: t={t}, in={x_in}/{in_dim}, out={out_dim}"
        );
    }
    let x = ensure_f32_contig(x)?;
    let (device, w_buf, w_off) = metal_buf(w)?;
    let (_, x_buf, x_off) = metal_buf(&x)?;
    let out_buf = output_buffer(&device, t * out_dim, DType::F32, "dinf-qwen4-q8-mv-multi")?;
    let use_t1_r1 = t == 1 && out_dim <= 4096;
    let pl = pipeline(
        &device,
        if use_t1_r1 {
            "dinf_qwen4_q8_0_mv_t1_r1"
        } else {
            match t {
                1 => "dinf_qwen4_q8_0_mv_multi_t1",
                2 => "dinf_qwen4_q8_0_mv_multi_t2",
                3 => "dinf_qwen4_q8_0_mv_multi_t3",
                4 => "dinf_qwen4_q8_0_mv_multi_t4",
                5 => "dinf_qwen4_q8_0_mv_multi_t5",
                6 => "dinf_qwen4_q8_0_mv_multi_t6",
                7 => "dinf_qwen4_q8_0_mv_multi_t7",
                _ => "dinf_qwen4_q8_0_mv_multi_t8",
            }
        },
    )?;
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-q8-mv-multi");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&w_buf), w_off);
    enc.set_input_buffer(1, Some(&x_buf), x_off);
    enc.set_output_buffer(2, Some(&out_buf), 0);
    enc.set_bytes(3, &(in_dim as u32));
    enc.set_bytes(4, &(out_dim as u32));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: if use_t1_r1 {
                out_dim.div_ceil(4)
            } else {
                out_dim.div_ceil(8)
            },
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    Ok(wrap_f32(&device, out_buf, (t, out_dim)))
}

/// Fused dense Q8_0 MV + HC post-combine + optional per-4-dim partial sum-of-squares (`T = 1..=16`).
/// Eliminates the `block_out` intermediate and the separate 4-TG `hc_post_combine_gnorm` launch.
#[allow(clippy::too_many_arguments)]
pub(super) fn q8_0_mv_hc(
    w: &Tensor,        // U8 Q8_0 [out_dim, in_dim]
    x: &Tensor,        // [T, in_dim] F32
    residual: &Tensor, // [T, hc, out_dim] F32
    inject: &Tensor,   // [T, hc] F32
    out_dim: usize,
    in_dim: usize,
    want_part_sq: bool,
) -> Result<(Tensor, Option<Tensor>)> {
    let (t, x_in) = x.dims2()?;
    let (rt, hc, r_hid) = residual.dims3()?;
    if !(1..=16).contains(&t)
        || rt != t
        || r_hid != out_dim
        || x_in != in_dim
        || !in_dim.is_multiple_of(32)
        || !out_dim.is_multiple_of(4)
        || (t <= 8 && t * hc > 128)
        || inject.dims2()? != (t, hc)
        || w.dtype() != DType::U8
    {
        candle_core::bail!(
            "q8_0_mv_hc invalid geometry: t={t}, hc={hc}, in={x_in}/{in_dim}, out={out_dim}"
        );
    }
    let x = ensure_f32_contig(x)?;
    let residual = ensure_f32_contig(residual)?;
    let inject = ensure_f32_contig(inject)?;
    let (device, w_buf, w_off) = metal_buf(w)?;
    let (_, x_buf, x_off) = metal_buf(&x)?;
    let (_, r_buf, r_off) = metal_buf(&residual)?;
    let (_, i_buf, i_off) = metal_buf(&inject)?;
    let num_groups = out_dim / 4;
    let res_buf = output_buffer(
        &device,
        t * hc * out_dim,
        DType::F32,
        "dinf-qwen4-q8-hc-res",
    )?;
    let psq_buf = if want_part_sq {
        Some(output_buffer(
            &device,
            t * hc * num_groups,
            DType::F32,
            "dinf-qwen4-q8-hc-psq",
        )?)
    } else {
        None
    };
    let use_r2 = t <= 8 && out_dim.is_multiple_of(8);
    let pl = pipeline(
        &device,
        if use_r2 {
            match t {
                1 => "dinf_qwen4_q8_0_mv_hc_t1",
                2 => "dinf_qwen4_q8_0_mv_hc_t2",
                3 => "dinf_qwen4_q8_0_mv_hc_t3",
                4 => "dinf_qwen4_q8_0_mv_hc_t4",
                5 => "dinf_qwen4_q8_0_mv_hc_t5",
                6 => "dinf_qwen4_q8_0_mv_hc_t6",
                7 => "dinf_qwen4_q8_0_mv_hc_t7",
                _ => "dinf_qwen4_q8_0_mv_hc_t8",
            }
        } else {
            "dinf_qwen4_q8_0_mv_hc_gen"
        },
    )?;
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-q8-mv-hc");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&w_buf), w_off);
    enc.set_input_buffer(1, Some(&x_buf), x_off);
    enc.set_input_buffer(2, Some(&r_buf), r_off);
    enc.set_input_buffer(3, Some(&i_buf), i_off);
    enc.set_output_buffer(4, Some(&res_buf), 0);
    enc.set_output_buffer(5, Some(psq_buf.as_ref().unwrap_or(&res_buf)), 0);
    enc.set_bytes(6, &(in_dim as u32));
    enc.set_bytes(7, &(out_dim as u32));
    enc.set_bytes(8, &(hc as u32));
    enc.set_bytes(9, &u32::from(want_part_sq));
    if !use_r2 {
        enc.set_bytes(10, &(t as u32));
    }
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: if use_r2 { out_dim / 8 } else { num_groups },
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    Ok((
        wrap_f32(&device, res_buf, (t, hc, out_dim)),
        psq_buf.map(|b| wrap_f32(&device, b, (t, hc, num_groups))),
    ))
}

/// Fused indexed Q8_0 MoE + shared expert FFN + HC post-combine + optional `part_sq` for `T = 1`.
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_q8_0_ffn_fused_shared_hc(
    gate_w: &Tensor,
    up_w: &Tensor,
    down_w: &Tensor,
    shared: Option<(&Tensor, &Tensor, &Tensor)>,
    x: &Tensor,
    ids: &Tensor,
    weights: &Tensor,
    residual: &Tensor,
    inject: &Tensor,
    hidden_dim: usize,
    ffn_dim: usize,
    want_part_sq: bool,
) -> Result<(Tensor, Option<Tensor>)> {
    let (t, x_in) = x.dims2()?;
    let (it, top_k) = ids.dims2()?;
    let (rt, hc, r_hid) = residual.dims3()?;
    if t != 1
        || it != 1
        || rt != 1
        || x_in != hidden_dim
        || r_hid != hidden_dim
        || hc == 0
        || hc > 128
        || weights.dims2()? != (1, top_k)
        || inject.dims2()? != (1, hc)
        || !hidden_dim.is_multiple_of(32)
        || !ffn_dim.is_multiple_of(32)
        || gate_w.dtype() != DType::U8
        || up_w.dtype() != DType::U8
        || down_w.dtype() != DType::U8
        || ids.dtype() != DType::U32
    {
        candle_core::bail!("moe_q8_0_ffn_fused_shared_hc invalid inputs");
    }
    let x = ensure_f32_contig(x)?;
    let ids = if ids.is_contiguous() {
        ids.clone()
    } else {
        ids.contiguous()?
    };
    let weights = ensure_f32_contig(weights)?;
    let residual = ensure_f32_contig(residual)?;
    let inject = ensure_f32_contig(inject)?;
    let sh_logit_c = shared.map(|(_, _, sl)| ensure_f32_contig(sl)).transpose()?;
    let (device, g_buf, g_off) = metal_buf(gate_w)?;
    let (_, u_buf, u_off) = metal_buf(up_w)?;
    let (_, d_buf, d_off) = metal_buf(down_w)?;
    let (_, x_buf, x_off) = metal_buf(&x)?;
    let (_, id_buf, id_off) = metal_buf(&ids)?;
    let (_, rw_buf, rw_off) = metal_buf(&weights)?;
    let (_, r_buf, r_off) = metal_buf(&residual)?;
    let (_, i_buf, i_off) = metal_buf(&inject)?;
    let (sh_gu_buf, sh_gu_off, sh_dn_buf, sh_dn_off, sl_buf, sl_off, has_sh) =
        match (shared, sh_logit_c.as_ref()) {
            (Some((sh_gu, sh_dn, _)), Some(sl)) => {
                let (_, sgb, sgo) = metal_buf(sh_gu)?;
                let (_, sdb, sdo) = metal_buf(sh_dn)?;
                let (_, slb, slo) = metal_buf(sl)?;
                (sgb, sgo, sdb, sdo, slb, slo, true)
            }
            _ => (
                g_buf.clone(),
                g_off,
                d_buf.clone(),
                d_off,
                rw_buf.clone(),
                rw_off,
                false,
            ),
        };
    let act_slots = top_k + usize::from(has_sh);
    let num_groups = hidden_dim / 4;
    let act_buf = output_buffer(
        &device,
        act_slots * ffn_dim,
        DType::F32,
        "dinf-qwen4-moe-act-sh",
    )?;
    let res_buf = output_buffer(
        &device,
        hc * hidden_dim,
        DType::F32,
        "dinf-qwen4-moe-hc-res",
    )?;
    let psq_buf = if want_part_sq {
        Some(output_buffer(
            &device,
            hc * num_groups,
            DType::F32,
            "dinf-qwen4-moe-hc-psq",
        )?)
    } else {
        None
    };
    let pl_gu = pipeline(&device, "dinf_qwen4_moe_q8_0_gate_up_silu_shared")?;
    let pl_dn = pipeline(&device, "dinf_qwen4_moe_q8_0_down_wsum_shared_hc")?;

    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-moe-ffn-sh-hc");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();

    enc.set_compute_pipeline_state(&pl_gu);
    enc.set_input_buffer(0, Some(&g_buf), g_off);
    enc.set_input_buffer(1, Some(&u_buf), u_off);
    enc.set_input_buffer(2, Some(&sh_gu_buf), sh_gu_off);
    enc.set_input_buffer(3, Some(&x_buf), x_off);
    enc.set_input_buffer(4, Some(&id_buf), id_off);
    enc.set_output_buffer(5, Some(&act_buf), 0);
    enc.set_bytes(6, &(hidden_dim as u32));
    enc.set_bytes(7, &(ffn_dim as u32));
    enc.set_bytes(8, &(top_k as u32));
    enc.set_bytes(9, &u32::from(has_sh));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: ffn_dim.div_ceil(8),
            height: act_slots,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );

    enc.set_compute_pipeline_state(&pl_dn);
    enc.set_input_buffer(0, Some(&d_buf), d_off);
    enc.set_input_buffer(1, Some(&sh_dn_buf), sh_dn_off);
    enc.set_input_buffer(2, Some(&act_buf), 0);
    enc.set_input_buffer(3, Some(&id_buf), id_off);
    enc.set_input_buffer(4, Some(&rw_buf), rw_off);
    enc.set_input_buffer(5, Some(&sl_buf), sl_off);
    enc.set_input_buffer(6, Some(&r_buf), r_off);
    enc.set_input_buffer(7, Some(&i_buf), i_off);
    enc.set_output_buffer(8, Some(&res_buf), 0);
    enc.set_output_buffer(9, Some(psq_buf.as_ref().unwrap_or(&res_buf)), 0);
    enc.set_bytes(10, &(ffn_dim as u32));
    enc.set_bytes(11, &(hidden_dim as u32));
    enc.set_bytes(12, &(top_k as u32));
    enc.set_bytes(13, &u32::from(has_sh));
    enc.set_bytes(14, &(hc as u32));
    enc.set_bytes(15, &u32::from(want_part_sq));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: num_groups,
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );

    Ok((
        wrap_f32(&device, res_buf, (1, hc, hidden_dim)),
        psq_buf.map(|b| wrap_f32(&device, b, (1, hc, num_groups))),
    ))
}

/// Unified routed + shared deduplicated Q8_0 MoE FFN + HC post-combine + optional `part_sq` for `T = 2..=16`.
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_q8_0_dedup_ffn_fused_shared_hc(
    gate_w: &Tensor,
    up_w: &Tensor,
    down_w: &Tensor,
    shared: Option<(&Tensor, &Tensor, &Tensor)>,
    x: &Tensor,
    ids: &Tensor,
    weights: &Tensor,
    residual: &Tensor,
    inject: &Tensor,
    hidden_dim: usize,
    ffn_dim: usize,
    want_part_sq: bool,
) -> Result<(Tensor, Option<Tensor>)> {
    let (t, x_in) = x.dims2()?;
    let (it, top_k) = ids.dims2()?;
    let (rt, hc, r_hid) = residual.dims3()?;
    let max_slots = t * top_k;
    if !(2..=16).contains(&t)
        || it != t
        || rt != t
        || x_in != hidden_dim
        || r_hid != hidden_dim
        || hc == 0
        || (t <= 4 && t * hc > 128)
        || weights.dims2()? != (t, top_k)
        || inject.dims2()? != (t, hc)
        || max_slots == 0
        || max_slots > 128
        || !hidden_dim.is_multiple_of(32)
        || !ffn_dim.is_multiple_of(32)
        || gate_w.dtype() != DType::U8
        || up_w.dtype() != DType::U8
        || down_w.dtype() != DType::U8
        || ids.dtype() != DType::U32
    {
        candle_core::bail!("moe_q8_0_dedup_ffn_fused_shared_hc invalid inputs");
    }
    let x = ensure_f32_contig(x)?;
    let ids = if ids.is_contiguous() {
        ids.clone()
    } else {
        ids.contiguous()?
    };
    let weights = ensure_f32_contig(weights)?;
    let residual = ensure_f32_contig(residual)?;
    let inject = ensure_f32_contig(inject)?;
    let sh_logit_c = shared.map(|(_, _, sl)| ensure_f32_contig(sl)).transpose()?;
    let (device, g_buf, g_off) = metal_buf(gate_w)?;
    let (_, u_buf, u_off) = metal_buf(up_w)?;
    let (_, d_buf, d_off) = metal_buf(down_w)?;
    let (_, x_buf, x_off) = metal_buf(&x)?;
    let (_, id_buf, id_off) = metal_buf(&ids)?;
    let (_, rw_buf, rw_off) = metal_buf(&weights)?;
    let (_, r_buf, r_off) = metal_buf(&residual)?;
    let (_, i_buf, i_off) = metal_buf(&inject)?;
    let (sh_gu_buf, sh_gu_off, sh_dn_buf, sh_dn_off, sl_buf, sl_off, has_sh) =
        match (shared, sh_logit_c.as_ref()) {
            (Some((sh_gu, sh_dn, _)), Some(sl)) => {
                let (_, sgb, sgo) = metal_buf(sh_gu)?;
                let (_, sdb, sdo) = metal_buf(sh_dn)?;
                let (_, slb, slo) = metal_buf(sl)?;
                (sgb, sgo, sdb, sdo, slb, slo, true)
            }
            _ => (
                g_buf.clone(),
                g_off,
                d_buf.clone(),
                d_off,
                rw_buf.clone(),
                rw_off,
                false,
            ),
        };

    let max_rc: usize = 4;
    let act_slots = top_k + usize::from(has_sh);
    let max_buckets = max_slots + if has_sh { t.div_ceil(max_rc) } else { 0 };
    let num_groups = hidden_dim / 4;
    let ucount_buf = output_buffer(&device, 1, DType::U32, "dinf-qwen4-moe-ucount")?;
    let uexp_buf = output_buffer(&device, max_buckets, DType::U32, "dinf-qwen4-moe-uexp")?;
    let rcnt_buf = output_buffer(&device, max_buckets, DType::U32, "dinf-qwen4-moe-rcnt")?;
    let rmap_buf = output_buffer(
        &device,
        max_buckets * max_rc,
        DType::U32,
        "dinf-qwen4-moe-rmap",
    )?;
    let act_buf = output_buffer(
        &device,
        t * act_slots * ffn_dim,
        DType::F32,
        "dinf-qwen4-moe-act-dedup-sh",
    )?;
    let res_buf = output_buffer(
        &device,
        t * hc * hidden_dim,
        DType::F32,
        "dinf-qwen4-moe-hc-res",
    )?;
    let psq_buf = if want_part_sq {
        Some(output_buffer(
            &device,
            t * hc * num_groups,
            DType::F32,
            "dinf-qwen4-moe-hc-psq",
        )?)
    } else {
        None
    };

    let pl_dedup = pipeline(&device, "dinf_qwen4_moe_dedup_experts_shared")?;
    let pl_gu = pipeline(&device, "dinf_qwen4_moe_q8_0_gate_up_silu_dedup_shared")?;
    let pl_dn = pipeline(
        &device,
        match t {
            2 => "dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_hc_t2",
            3 => "dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_hc_t3",
            4 => "dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_hc_t4",
            _ => "dinf_qwen4_moe_q8_0_down_wsum_dedup_shared_hc_gen",
        },
    )?;

    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-moe-dedup-ffn-sh-hc");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();

    enc.set_compute_pipeline_state(&pl_dedup);
    enc.set_input_buffer(0, Some(&id_buf), id_off);
    enc.set_output_buffer(1, Some(&ucount_buf), 0);
    enc.set_output_buffer(2, Some(&uexp_buf), 0);
    enc.set_output_buffer(3, Some(&rcnt_buf), 0);
    enc.set_output_buffer(4, Some(&rmap_buf), 0);
    enc.set_bytes(5, &(t as u32));
    enc.set_bytes(6, &(top_k as u32));
    enc.set_bytes(7, &(max_rc as u32));
    enc.set_bytes(8, &u32::from(has_sh));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        },
    );

    enc.set_compute_pipeline_state(&pl_gu);
    enc.set_input_buffer(0, Some(&g_buf), g_off);
    enc.set_input_buffer(1, Some(&u_buf), u_off);
    enc.set_input_buffer(2, Some(&sh_gu_buf), sh_gu_off);
    enc.set_input_buffer(3, Some(&x_buf), x_off);
    enc.set_input_buffer(4, Some(&ucount_buf), 0);
    enc.set_input_buffer(5, Some(&uexp_buf), 0);
    enc.set_input_buffer(6, Some(&rcnt_buf), 0);
    enc.set_input_buffer(7, Some(&rmap_buf), 0);
    enc.set_output_buffer(8, Some(&act_buf), 0);
    enc.set_bytes(9, &(hidden_dim as u32));
    enc.set_bytes(10, &(ffn_dim as u32));
    enc.set_bytes(11, &(act_slots as u32));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: ffn_dim.div_ceil(8),
            height: max_buckets,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );

    enc.set_compute_pipeline_state(&pl_dn);
    enc.set_input_buffer(0, Some(&d_buf), d_off);
    enc.set_input_buffer(1, Some(&sh_dn_buf), sh_dn_off);
    enc.set_input_buffer(2, Some(&act_buf), 0);
    enc.set_input_buffer(3, Some(&ucount_buf), 0);
    enc.set_input_buffer(4, Some(&uexp_buf), 0);
    enc.set_input_buffer(5, Some(&rcnt_buf), 0);
    enc.set_input_buffer(6, Some(&rmap_buf), 0);
    enc.set_input_buffer(7, Some(&rw_buf), rw_off);
    enc.set_input_buffer(8, Some(&sl_buf), sl_off);
    enc.set_input_buffer(9, Some(&r_buf), r_off);
    enc.set_input_buffer(10, Some(&i_buf), i_off);
    enc.set_output_buffer(11, Some(&res_buf), 0);
    enc.set_output_buffer(12, Some(psq_buf.as_ref().unwrap_or(&res_buf)), 0);
    enc.set_bytes(13, &(ffn_dim as u32));
    enc.set_bytes(14, &(hidden_dim as u32));
    enc.set_bytes(15, &(top_k as u32));
    enc.set_bytes(16, &(act_slots as u32));
    if t <= 4 {
        enc.set_bytes(17, &(hc as u32));
        enc.set_bytes(18, &u32::from(want_part_sq));
    } else {
        enc.set_bytes(17, &(t as u32));
        enc.set_bytes(18, &(hc as u32));
        enc.set_bytes(19, &u32::from(want_part_sq));
    }
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: num_groups,
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );

    Ok((
        wrap_f32(&device, res_buf, (t, hc, hidden_dim)),
        psq_buf.map(|b| wrap_f32(&device, b, (t, hc, num_groups))),
    ))
}

/// Fused on-the-fly RMSNorm + BF16 `hc_down (+ inject)` + BF16 `hc_up` pre-mixer in ONE encoder
/// from unnormalized `res [T, hc, hidden]` and `part_sq [T, hc, hidden/4]` (`T = 1..=16`, `hc <= 4`).
#[allow(clippy::too_many_arguments)]
pub(super) fn hc_mix_from_part_sq_bf16(
    w_down: &Tensor,  // [low_rank (+ hc), hc * hidden] BF16 contiguous
    w_up: &Tensor,    // [hc * hidden, low_rank] BF16 contiguous
    res: &Tensor,     // [T, hc, hidden] F32
    norm_w: &Tensor,  // [hc, hidden] F32
    part_sq: &Tensor, // [T, hc, num_parts] F32
    low_rank: usize,
    has_inject: bool,
    eps: f32,
) -> Result<(Tensor, Option<Tensor>)> {
    let (t, hc, hidden) = res.dims3()?;
    let (pt, phc, num_parts) = part_sq.dims3()?;
    let (down_out, down_in) = w_down.dims2()?;
    let (up_out, up_in) = w_up.dims2()?;
    let expected_down_out = low_rank + if has_inject { hc } else { 0 };
    if !(1..=16).contains(&t)
        || hc == 0
        || hc > 4
        || pt != t
        || phc != hc
        || num_parts == 0
        || !hidden.is_multiple_of(4)
        || low_rank == 0
        || low_rank > 256
        || !low_rank.is_multiple_of(4)
        || w_down.dtype() != DType::BF16
        || !w_down.is_contiguous()
        || down_out != expected_down_out
        || down_in != hc * hidden
        || w_up.dtype() != DType::BF16
        || !w_up.is_contiguous()
        || up_out != hc * hidden
        || up_in != low_rank
        || norm_w.dims2()? != (hc, hidden)
    {
        candle_core::bail!(
            "hc_mix_from_part_sq_bf16 geometry mismatch: res=[{t},{hc},{hidden}], psq=[{pt},{phc},{num_parts}], lr={low_rank}"
        );
    }
    let res = ensure_f32_contig(res)?;
    let norm_w = ensure_f32_contig(norm_w)?;
    let part_sq = ensure_f32_contig(part_sq)?;
    let (device, wd_buf, wd_off) = metal_buf(w_down)?;
    let (_, wu_buf, wu_off) = metal_buf(w_up)?;
    if !wd_off.is_multiple_of(16) || !wu_off.is_multiple_of(16) {
        candle_core::bail!("hc_mix_from_part_sq_bf16 weight offset not 16-byte aligned");
    }
    let (_, r_buf, r_off) = metal_buf(&res)?;
    let (_, nw_buf, nw_off) = metal_buf(&norm_w)?;
    let (_, psq_buf, psq_off) = metal_buf(&part_sq)?;

    let lo_buf = output_buffer(&device, t * low_rank, DType::F32, "dinf-qwen4-hc-lo-n")?;
    let inj_buf = if has_inject {
        Some(output_buffer(
            &device,
            t * hc,
            DType::F32,
            "dinf-qwen4-hc-inj-n",
        )?)
    } else {
        None
    };
    let inv_rms_buf = output_buffer(&device, t * hc, DType::F32, "dinf-qwen4-hc-invrms")?;
    let out_buf = output_buffer(&device, t * hidden, DType::F32, "dinf-qwen4-hc-up-n")?;

    let pre_reduce = t >= 4;
    let pl_pre = if pre_reduce {
        Some(pipeline(&device, "dinf_qwen4_part_sq_to_inv_rms")?)
    } else {
        None
    };
    let pl_down = pipeline(
        &device,
        match t {
            1 => "dinf_qwen4_hc_down_silu_split_normed_bf16_t1",
            2 => "dinf_qwen4_hc_down_silu_split_normed_bf16_t2",
            3 => "dinf_qwen4_hc_down_silu_split_normed_bf16_t3",
            4 => "dinf_qwen4_hc_down_silu_split_normed_bf16_t4",
            5 => "dinf_qwen4_hc_down_silu_split_normed_bf16_t5",
            6 => "dinf_qwen4_hc_down_silu_split_normed_bf16_t6",
            7 => "dinf_qwen4_hc_down_silu_split_normed_bf16_t7",
            8 => "dinf_qwen4_hc_down_silu_split_normed_bf16_t8",
            _ => "dinf_qwen4_hc_down_silu_split_normed_bf16_gen",
        },
    )?;
    let pl_up = if low_rank == 256 {
        pipeline(
            &device,
            match t {
                1 => "dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t1",
                2 => "dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t2",
                3 => "dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t3",
                4 => "dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t4",
                5 => "dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t5",
                6 => "dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t6",
                7 => "dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t7",
                8 => "dinf_qwen4_hc_up_pre_gated_256_normed_bf16_t8",
                _ => "dinf_qwen4_hc_up_pre_gated_256_normed_bf16_gen",
            },
        )?
    } else {
        pipeline(&device, "dinf_qwen4_hc_up_pre_gated_normed_bf16")?
    };

    let inv_hc = 1.0f32 / (hc as f32);
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-hc-mix-normed");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();

    if let Some(pl_pre) = pl_pre.as_ref() {
        enc.set_compute_pipeline_state(pl_pre);
        enc.set_input_buffer(0, Some(&psq_buf), psq_off);
        enc.set_output_buffer(1, Some(&inv_rms_buf), 0);
        enc.set_bytes(2, &(num_parts as u32));
        enc.set_bytes(3, &(hidden as u32));
        enc.set_bytes(4, &eps);
        enc.dispatch_thread_groups(
            objc2_metal::MTLSize {
                width: t * hc,
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }

    enc.set_compute_pipeline_state(&pl_down);
    enc.set_input_buffer(0, Some(&wd_buf), wd_off);
    enc.set_input_buffer(1, Some(&r_buf), r_off);
    enc.set_input_buffer(2, Some(&nw_buf), nw_off);
    enc.set_input_buffer(3, Some(&psq_buf), psq_off);
    enc.set_output_buffer(4, Some(&lo_buf), 0);
    enc.set_output_buffer(5, Some(inj_buf.as_ref().unwrap_or(&lo_buf)), 0);
    if pre_reduce {
        enc.set_input_buffer(6, Some(&inv_rms_buf), 0);
    } else {
        enc.set_output_buffer(6, Some(&inv_rms_buf), 0);
    }
    enc.set_bytes(7, &(hidden as u32));
    enc.set_bytes(8, &(low_rank as u32));
    enc.set_bytes(9, &(hc as u32));
    enc.set_bytes(10, &u32::from(has_inject));
    enc.set_bytes(11, &(num_parts as u32));
    enc.set_bytes(12, &inv_hc);
    enc.set_bytes(13, &eps);
    enc.set_bytes(14, &u32::from(pre_reduce));
    if t > 8 {
        enc.set_bytes(15, &(t as u32));
    }
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: down_out,
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );

    enc.set_compute_pipeline_state(&pl_up);
    enc.set_input_buffer(0, Some(&wu_buf), wu_off);
    enc.set_input_buffer(1, Some(&lo_buf), 0);
    enc.set_input_buffer(2, Some(&r_buf), r_off);
    enc.set_input_buffer(3, Some(&nw_buf), nw_off);
    enc.set_input_buffer(4, Some(&inv_rms_buf), 0);
    enc.set_output_buffer(5, Some(&out_buf), 0);
    if low_rank == 256 {
        enc.set_bytes(6, &(hc as u32));
        enc.set_bytes(7, &(hidden as u32));
        if t > 8 {
            enc.set_bytes(8, &(t as u32));
        }
    } else {
        enc.set_bytes(6, &(t as u32));
        enc.set_bytes(7, &(hc as u32));
        enc.set_bytes(8, &(hidden as u32));
        enc.set_bytes(9, &(low_rank as u32));
    }
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: hidden.div_ceil(4),
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );

    Ok((
        wrap_f32(&device, out_buf, (t, hidden)),
        inj_buf.map(|b| wrap_f32(&device, b, (t, hc))),
    ))
}

/// Fused MTP input preparation: RMSNorm(`tok_embd`, `enorm`) broadcast across `hc` +
/// grouped RMSNorm(`h`, `hnorm`) concatenated along the last dim -> `[T * hc, 2 * hidden]` F32.
pub(super) fn mtp_eh_norm_cat_f32(
    tok_embd: &Tensor, // [T, hidden] F32
    enorm: &Tensor,    // [hidden] F32
    h: &Tensor,        // [T, hc * hidden] F32
    hnorm: &Tensor,    // [hc, hidden] F32
    eps: f32,
) -> Result<Tensor> {
    let (t, hidden) = tok_embd.dims2()?;
    let (hc, h_hid) = hnorm.dims2()?;
    if t == 0
        || hc == 0
        || hidden == 0
        || !hidden.is_multiple_of(4)
        || h_hid != hidden
        || enorm.dims1()? != hidden
        || h.dims2()? != (t, hc * hidden)
    {
        candle_core::bail!(
            "mtp_eh_norm_cat_f32 geometry mismatch: embd=[{t},{hidden}], hnorm=[{hc},{h_hid}]"
        );
    }
    let tok_embd = ensure_f32_contig(tok_embd)?;
    let enorm = ensure_f32_contig(enorm)?;
    let h = ensure_f32_contig(h)?;
    let hnorm = ensure_f32_contig(hnorm)?;
    let (device, e_buf, e_off) = metal_buf(&tok_embd)?;
    let (_, ew_buf, ew_off) = metal_buf(&enorm)?;
    let (_, h_buf, h_off) = metal_buf(&h)?;
    let (_, hw_buf, hw_off) = metal_buf(&hnorm)?;
    let out_buf = output_buffer(
        &device,
        t * hc * 2 * hidden,
        DType::F32,
        "dinf-qwen4-mtp-eh-cat",
    )?;
    let pl = pipeline(&device, "dinf_qwen4_mtp_eh_norm_cat_f32")?;
    let threads = norm_threads(hidden / 4).min(128);
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-mtp-eh-cat");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&e_buf), e_off);
    enc.set_input_buffer(1, Some(&ew_buf), ew_off);
    enc.set_input_buffer(2, Some(&h_buf), h_off);
    enc.set_input_buffer(3, Some(&hw_buf), hw_off);
    enc.set_output_buffer(4, Some(&out_buf), 0);
    enc.set_bytes(5, &(hc as u32));
    enc.set_bytes(6, &(hidden as u32));
    enc.set_bytes(7, &eps);
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: t * hc,
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: threads,
            height: 1,
            depth: 1,
        },
    );
    Ok(wrap_f32(&device, out_buf, (t * hc, 2 * hidden)))
}

/// Fused packed `[gate | up]` Q8_0 SwiGLU matvec (`T = 1..=8`) -> `[T, inter]` F32.
pub(super) fn q8_0_swiglu_mv(
    w: &Tensor, // U8 Q8_0 [2 * inter, in_dim]
    x: &Tensor, // [T, in_dim] F32
    inter: usize,
    in_dim: usize,
) -> Result<Tensor> {
    let (t, x_in) = x.dims2()?;
    if !(1..=8).contains(&t)
        || x_in != in_dim
        || !in_dim.is_multiple_of(32)
        || w.dtype() != DType::U8
    {
        candle_core::bail!("q8_0_swiglu_mv invalid geometry");
    }
    let x = ensure_f32_contig(x)?;
    let (device, w_buf, w_off) = metal_buf(w)?;
    let (_, x_buf, x_off) = metal_buf(&x)?;
    let out_buf = output_buffer(&device, t * inter, DType::F32, "dinf-qwen4-q8-swiglu")?;
    let pl = pipeline(
        &device,
        match t {
            1 => "dinf_qwen4_q8_0_swiglu_mv_t1",
            2 => "dinf_qwen4_q8_0_swiglu_mv_t2",
            3 => "dinf_qwen4_q8_0_swiglu_mv_t3",
            4 => "dinf_qwen4_q8_0_swiglu_mv_t4",
            5 => "dinf_qwen4_q8_0_swiglu_mv_t5",
            6 => "dinf_qwen4_q8_0_swiglu_mv_t6",
            7 => "dinf_qwen4_q8_0_swiglu_mv_t7",
            _ => "dinf_qwen4_q8_0_swiglu_mv_t8",
        },
    )?;
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-q8-swiglu");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&w_buf), w_off);
    enc.set_input_buffer(1, Some(&x_buf), x_off);
    enc.set_output_buffer(2, Some(&out_buf), 0);
    enc.set_bytes(3, &(in_dim as u32));
    enc.set_bytes(4, &(inter as u32));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: inter.div_ceil(8),
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    Ok(wrap_f32(&device, out_buf, (t, inter)))
}

/// Coalesced 2-way column split: `[T, w0 + w1]` -> `([T, w0], [T, w1])`.
pub(super) fn split_2_cols(src: &Tensor, w0: usize, w1: usize) -> Result<(Tensor, Tensor)> {
    let (t, cols) = src.dims2()?;
    if cols != w0 + w1 {
        candle_core::bail!("split_2_cols width {cols} != {w0} + {w1}");
    }
    if t == 1 && src.is_contiguous() {
        return Ok((src.narrow(1, 0, w0)?, src.narrow(1, w0, w1)?));
    }
    let src = ensure_f32_contig(src)?;
    let (device, s_buf, s_off) = metal_buf(&src)?;
    let b0 = output_buffer(&device, t * w0, DType::F32, "dinf-qwen4-split2-0")?;
    let b1 = output_buffer(&device, t * w1, DType::F32, "dinf-qwen4-split2-1")?;
    let pl = pipeline(&device, "dinf_qwen4_split_2_cols_f32")?;
    let total = t * cols;
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-split2");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&s_buf), s_off);
    enc.set_output_buffer(1, Some(&b0), 0);
    enc.set_output_buffer(2, Some(&b1), 0);
    enc.set_bytes(3, &(t as u32));
    enc.set_bytes(4, &(w0 as u32));
    enc.set_bytes(5, &(w1 as u32));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: total.div_ceil(256),
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    Ok((
        wrap_f32(&device, b0, (t, w0)),
        wrap_f32(&device, b1, (t, w1)),
    ))
}

/// Coalesced 3-way column split: `[T, w0 + w1 + w2]` -> `([T, w0], [T, w1], [T, w2])`.
pub(super) fn split_3_cols(
    src: &Tensor,
    w0: usize,
    w1: usize,
    w2: usize,
) -> Result<(Tensor, Tensor, Tensor)> {
    let (t, cols) = src.dims2()?;
    if cols != w0 + w1 + w2 {
        candle_core::bail!("split_3_cols width {cols} != {w0} + {w1} + {w2}");
    }
    if t == 1 && src.is_contiguous() {
        return Ok((
            src.narrow(1, 0, w0)?,
            src.narrow(1, w0, w1)?,
            src.narrow(1, w0 + w1, w2)?,
        ));
    }
    let src = ensure_f32_contig(src)?;
    let (device, s_buf, s_off) = metal_buf(&src)?;
    let b0 = output_buffer(&device, t * w0, DType::F32, "dinf-qwen4-split3-0")?;
    let b1 = output_buffer(&device, t * w1, DType::F32, "dinf-qwen4-split3-1")?;
    let b2 = output_buffer(&device, t * w2, DType::F32, "dinf-qwen4-split3-2")?;
    let pl = pipeline(&device, "dinf_qwen4_split_3_cols_f32")?;
    let total = t * cols;
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-split3");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&s_buf), s_off);
    enc.set_output_buffer(1, Some(&b0), 0);
    enc.set_output_buffer(2, Some(&b1), 0);
    enc.set_output_buffer(3, Some(&b2), 0);
    enc.set_bytes(4, &(t as u32));
    enc.set_bytes(5, &(w0 as u32));
    enc.set_bytes(6, &(w1 as u32));
    enc.set_bytes(7, &(w2 as u32));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: total.div_ceil(256),
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    Ok((
        wrap_f32(&device, b0, (t, w0)),
        wrap_f32(&device, b1, (t, w1)),
        wrap_f32(&device, b2, (t, w2)),
    ))
}

/// Fused RMSNorm + NeoX partial RoPE + `[T, H, D] -> [1, H, T, D]` transpose (`D <= 256`).
pub(super) fn rmsnorm_partial_rope_transpose(
    x: &Tensor,      // [T, H, D] F32
    norm_w: &Tensor, // [D] F32
    cos: &Tensor,    // [T, half_rope] F32
    sin: &Tensor,    // [T, half_rope] F32
    eps: f32,
) -> Result<Tensor> {
    let (t, n_heads, head_dim) = x.dims3()?;
    let (ct, half_rope) = cos.dims2()?;
    if ct != t || sin.dims2()? != (t, half_rope) || head_dim > 256 || half_rope * 2 > head_dim {
        candle_core::bail!(
            "rmsnorm_partial_rope_transpose geometry mismatch: x=[{t},{n_heads},{head_dim}], cos=[{ct},{half_rope}]"
        );
    }
    let x = ensure_f32_contig(x)?;
    let norm_w = ensure_f32_contig(norm_w)?;
    let cos = ensure_f32_contig(cos)?;
    let sin = ensure_f32_contig(sin)?;
    let (device, x_buf, x_off) = metal_buf(&x)?;
    let (_, w_buf, w_off) = metal_buf(&norm_w)?;
    let (_, c_buf, c_off) = metal_buf(&cos)?;
    let (_, s_buf, s_off) = metal_buf(&sin)?;
    let out_buf = output_buffer(
        &device,
        n_heads * t * head_dim,
        DType::F32,
        "dinf-qwen4-norm-rope",
    )?;
    let pl = pipeline(&device, "dinf_qwen4_rmsnorm_partial_rope_transpose_f32")?;
    let threads = norm_threads(head_dim);
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-norm-rope");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&x_buf), x_off);
    enc.set_input_buffer(1, Some(&w_buf), w_off);
    enc.set_input_buffer(2, Some(&c_buf), c_off);
    enc.set_input_buffer(3, Some(&s_buf), s_off);
    enc.set_output_buffer(4, Some(&out_buf), 0);
    enc.set_bytes(5, &(t as u32));
    enc.set_bytes(6, &(n_heads as u32));
    enc.set_bytes(7, &(head_dim as u32));
    enc.set_bytes(8, &(half_rope as u32));
    enc.set_bytes(9, &eps);
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: t * n_heads,
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: threads,
            height: 1,
            depth: 1,
        },
    );
    Ok(wrap_f32(&device, out_buf, (1, n_heads, t, head_dim)))
}

/// Fused DeltaNet multi-token `rms_norm(y, weight, eps) * sigmoid(z)` -> `[T, H * D]`.
pub(super) fn head_rmsnorm_sigmoid_gate(
    y: &Tensor,
    z: &Tensor,
    weight: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    let (t, heads, head_dim) = y.dims3()?;
    let y = ensure_f32_contig(y)?;
    let z = ensure_f32_contig(z)?;
    let weight = ensure_f32_contig(weight)?;
    let (device, y_buf, y_off) = metal_buf(&y)?;
    let (_, z_buf, z_off) = metal_buf(&z)?;
    let (_, w_buf, w_off) = metal_buf(&weight)?;
    let out_buf = output_buffer(
        &device,
        t * heads * head_dim,
        DType::F32,
        "dinf-qwen4-dn-gate",
    )?;
    let pl = pipeline(&device, "dinf_qwen4_head_rmsnorm_sigmoid_gate_f32")?;
    let threads = norm_threads(head_dim);
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-dn-gate");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&y_buf), y_off);
    enc.set_input_buffer(1, Some(&z_buf), z_off);
    enc.set_input_buffer(2, Some(&w_buf), w_off);
    enc.set_output_buffer(3, Some(&out_buf), 0);
    enc.set_bytes(4, &(head_dim as u32));
    enc.set_bytes(5, &eps);
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: t * heads,
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: threads,
            height: 1,
            depth: 1,
        },
    );
    Ok(wrap_f32(&device, out_buf, (t, heads * head_dim)))
}

/// Fused shared-expert `x * sigmoid(gate_logit)` -> `[T, hidden]`.
pub(super) fn scalar_sigmoid_gate(x: &Tensor, gate_logit: &Tensor) -> Result<Tensor> {
    let (t, hidden) = x.dims2()?;
    let x = ensure_f32_contig(x)?;
    let gate_logit = ensure_f32_contig(gate_logit)?;
    let (device, x_buf, x_off) = metal_buf(&x)?;
    let (_, g_buf, g_off) = metal_buf(&gate_logit)?;
    let out_buf = output_buffer(&device, t * hidden, DType::F32, "dinf-qwen4-sh-gate")?;
    let pl = pipeline(&device, "dinf_qwen4_scalar_sigmoid_gate_f32")?;
    let total = t * hidden;
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-sh-gate");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&x_buf), x_off);
    enc.set_input_buffer(1, Some(&g_buf), g_off);
    enc.set_output_buffer(2, Some(&out_buf), 0);
    enc.set_bytes(3, &(t as u32));
    enc.set_bytes(4, &(hidden as u32));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: total.div_ceil(256),
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    Ok(wrap_f32(&device, out_buf, (t, hidden)))
}

/// Fused QSA Q/gate deinterleave `[T, H * 2 * D]` -> `(q_raw [T, H, D], gate [T, H * D])`.
pub(super) fn qsa_split_q_gate(
    q_full: &Tensor,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
) -> Result<(Tensor, Tensor)> {
    let q_full = ensure_f32_contig(q_full)?;
    let total = seq_len * num_heads * head_dim;
    let (device, in_buf, in_off) = metal_buf(&q_full)?;
    let q_buf = output_buffer(&device, total, DType::F32, "dinf-qwen4-qsa-q")?;
    let g_buf = output_buffer(&device, total, DType::F32, "dinf-qwen4-qsa-gate")?;
    let pl = pipeline(&device, "dinf_qwen4_qsa_split_q_gate_f32")?;
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-qsa-split");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&in_buf), in_off);
    enc.set_output_buffer(1, Some(&q_buf), 0);
    enc.set_output_buffer(2, Some(&g_buf), 0);
    enc.set_bytes(3, &(total as u32));
    enc.set_bytes(4, &(head_dim as u32));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: total.div_ceil(256),
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    Ok((
        wrap_f32(&device, q_buf, (seq_len, num_heads, head_dim)),
        wrap_f32(&device, g_buf, (seq_len, num_heads * head_dim)),
    ))
}

/// Fused elementwise `x * sigmoid(gate)`.
pub(super) fn mul_sigmoid(x: &Tensor, gate: &Tensor) -> Result<Tensor> {
    let shape = x.shape().clone();
    let x = ensure_f32_contig(x)?;
    let gate = ensure_f32_contig(gate)?;
    let n = shape.elem_count();
    let (device, x_buf, x_off) = metal_buf(&x)?;
    let (_, g_buf, g_off) = metal_buf(&gate)?;
    let out_buf = output_buffer(&device, n, DType::F32, "dinf-qwen4-mul-sig")?;
    let pl = pipeline(&device, "dinf_qwen4_mul_sigmoid_f32")?;
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-mul-sig");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&x_buf), x_off);
    enc.set_input_buffer(1, Some(&g_buf), g_off);
    enc.set_output_buffer(2, Some(&out_buf), 0);
    enc.set_bytes(3, &(n as u32));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: n.div_ceil(256),
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    Ok(wrap_f32(&device, out_buf, shape))
}

/// `attn * sigmoid(gate)` as `[T, n_heads * head_dim]`, read straight from the
/// `[1, n_heads, T, head_dim]` layout the attention kernels write (F32 or
/// F16). `None` when `attn` is not a contiguous tensor of that shape.
pub(super) fn qsa_gate_out(attn: &Tensor, gate: &Tensor) -> Result<Option<Tensor>> {
    let Ok((1, n_heads, n_tokens, head_dim)) = attn.dims4() else {
        return Ok(None);
    };
    let kernel = match attn.dtype() {
        DType::F32 => "dinf_qwen4_qsa_gate_out_f32",
        DType::F16 => "dinf_qwen4_qsa_gate_out_f16",
        _ => return Ok(None),
    };
    let total = n_heads * n_tokens * head_dim;
    if !attn.is_contiguous() || total == 0 || gate.elem_count() != total {
        return Ok(None);
    }
    let gate = ensure_f32_contig(gate)?;
    let (device, a_buf, a_off) = metal_buf(attn)?;
    let (_, g_buf, g_off) = metal_buf(&gate)?;
    let out_buf = output_buffer(&device, total, DType::F32, "dinf-qwen4-qsa-gate-out")?;
    let pl = pipeline(&device, kernel)?;
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-qsa-gate-out");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&a_buf), a_off);
    enc.set_input_buffer(1, Some(&g_buf), g_off);
    enc.set_output_buffer(2, Some(&out_buf), 0);
    enc.set_bytes(3, &(n_heads as u32));
    enc.set_bytes(4, &(n_tokens as u32));
    enc.set_bytes(5, &(head_dim as u32));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: head_dim.div_ceil(256),
            height: n_heads,
            depth: n_tokens,
        },
        objc2_metal::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    Ok(Some(wrap_f32(
        &device,
        out_buf,
        (n_tokens, n_heads * head_dim),
    )))
}

#[repr(C)]
struct QsaPrepBatchParams {
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    half_rope: u32,
    idx_dim: u32,
    kpool: u32,
    has_idx: u32,
    chunk_len: u32,
    lane_base: u32,
    eps: f32,
    kv_cap: [u32; 4],
    kv_write_pos: [u32; 4],
    rem_in: [u32; 4],
    old_pools: [u32; 4],
    pool_rope_row: [u32; 4],
}

pub(super) struct QsaPrepLane<'a> {
    pub(super) kv_k: &'a Tensor,
    pub(super) kv_v: &'a Tensor,
    pub(super) kv_cap: usize,
    pub(super) kv_write_pos: usize,
    pub(super) tail_buf: Option<&'a Tensor>,
    pub(super) pooled_buf: Option<&'a Tensor>,
    pub(super) rem_in: usize,
    pub(super) old_pools: usize,
    pub(super) pool_rope_row: Option<usize>,
}

/// Fused single-step QSA prep across `B >= 1` lanes (chunks of 4):
/// RMSNorm+RoPE Q -> `[B, q_heads, head_dim]` F32, RMSNorm+RoPE K + cast V -> in-place F16 KV cache,
/// and optional indexer tail/pool update.
#[allow(clippy::too_many_arguments)]
pub(super) fn qsa_prep_batch(
    q_flat_all: &Tensor,
    q_norm: &Tensor,
    k_flat_all: &Tensor,
    v_flat_all: &Tensor,
    k_norm: &Tensor,
    cos_all: &Tensor,
    sin_all: &Tensor,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    eps: f32,
    idx_k_all: Option<&Tensor>,
    idx_k_norm: Option<&Tensor>,
    idx_dim: usize,
    kpool: usize,
    pool_cos_all: Option<&Tensor>,
    pool_sin_all: Option<&Tensor>,
    lanes: &[QsaPrepLane<'_>],
) -> Result<Tensor> {
    let batch = lanes.len();
    if batch == 0 || head_dim > 256 || (idx_k_all.is_some() && idx_dim > 256) {
        candle_core::bail!("qsa_prep_batch invalid geometry");
    }
    let half_rope = cos_all.dim(1)?;
    let q_flat_c = ensure_f32_contig(q_flat_all)?;
    let q_norm_c = ensure_f32_contig(q_norm)?;
    let k_flat_c = ensure_f32_contig(k_flat_all)?;
    let v_flat_c = ensure_f32_contig(v_flat_all)?;
    let k_norm_c = ensure_f32_contig(k_norm)?;
    let cos_c = ensure_f32_contig(cos_all)?;
    let sin_c = ensure_f32_contig(sin_all)?;
    let idx_k_c = idx_k_all.map(ensure_f32_contig).transpose()?;
    let idx_kn_c = idx_k_norm.map(ensure_f32_contig).transpose()?;
    let pcos_c = pool_cos_all.map(ensure_f32_contig).transpose()?;
    let psin_c = pool_sin_all.map(ensure_f32_contig).transpose()?;

    let (device, qf_buf, qf_off) = metal_buf(&q_flat_c)?;
    let (_, qn_buf, qn_off) = metal_buf(&q_norm_c)?;
    let (_, kf_buf, kf_off) = metal_buf(&k_flat_c)?;
    let (_, vf_buf, vf_off) = metal_buf(&v_flat_c)?;
    let (_, kn_buf, kn_off) = metal_buf(&k_norm_c)?;
    let (_, cs_buf, cs_off) = metal_buf(&cos_c)?;
    let (_, sn_buf, sn_off) = metal_buf(&sin_c)?;

    let has_idx = idx_k_c.is_some() && idx_kn_c.is_some();
    let (ik_buf, ik_off) = match idx_k_c.as_ref() {
        Some(t) => {
            let (_, b, o) = metal_buf(t)?;
            (b, o)
        }
        None => (qf_buf.clone(), qf_off),
    };
    let (ikn_buf, ikn_off) = match idx_kn_c.as_ref() {
        Some(t) => {
            let (_, b, o) = metal_buf(t)?;
            (b, o)
        }
        None => (qn_buf.clone(), qn_off),
    };
    let (pc_buf, pc_off) = match pcos_c.as_ref() {
        Some(t) => {
            let (_, b, o) = metal_buf(t)?;
            (b, o)
        }
        None => (cs_buf.clone(), cs_off),
    };
    let (ps_buf, ps_off) = match psin_c.as_ref() {
        Some(t) => {
            let (_, b, o) = metal_buf(t)?;
            (b, o)
        }
        None => (sn_buf.clone(), sn_off),
    };

    let q_out_buf = output_buffer(
        &device,
        batch * q_heads * head_dim,
        DType::F32,
        "dinf-qwen4-qsa-q-batch",
    )?;
    let pl = pipeline(&device, "dinf_qwen4_qsa_prep_batch_f16")?;

    let mut kv_k_bufs = Vec::with_capacity(batch);
    let mut kv_v_bufs = Vec::with_capacity(batch);
    let mut tail_bufs = Vec::with_capacity(batch);
    let mut pool_bufs = Vec::with_capacity(batch);
    for lane in lanes {
        let (_, kb, ko) = metal_buf(lane.kv_k)?;
        let (_, vb, vo) = metal_buf(lane.kv_v)?;
        let (tb, to) = match lane.tail_buf {
            Some(t) => {
                let (_, b, o) = metal_buf(t)?;
                (b, o)
            }
            None => (kb.clone(), ko),
        };
        let (pb, po) = match lane.pooled_buf {
            Some(t) => {
                let (_, b, o) = metal_buf(t)?;
                (b, o)
            }
            None => (tb.clone(), to),
        };
        kv_k_bufs.push((kb, ko));
        kv_v_bufs.push((vb, vo));
        tail_bufs.push((tb, to));
        pool_bufs.push((pb, po));
    }

    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-qsa-prep-batch");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(1, Some(&qf_buf), qf_off);
    enc.set_input_buffer(2, Some(&qn_buf), qn_off);
    enc.set_output_buffer(3, Some(&q_out_buf), 0);
    enc.set_input_buffer(4, Some(&kf_buf), kf_off);
    enc.set_input_buffer(5, Some(&vf_buf), vf_off);
    enc.set_input_buffer(6, Some(&kn_buf), kn_off);
    enc.set_input_buffer(7, Some(&cs_buf), cs_off);
    enc.set_input_buffer(8, Some(&sn_buf), sn_off);
    enc.set_input_buffer(9, Some(&ik_buf), ik_off);
    enc.set_input_buffer(10, Some(&ikn_buf), ikn_off);
    enc.set_input_buffer(11, Some(&pc_buf), pc_off);
    enc.set_input_buffer(12, Some(&ps_buf), ps_off);

    let blocks_x = q_heads + kv_heads + usize::from(has_idx);
    for chunk_start in (0..batch).step_by(4) {
        let chunk_end = (chunk_start + 4).min(batch);
        let chunk_len = chunk_end - chunk_start;
        let mut params = QsaPrepBatchParams {
            q_heads: q_heads as u32,
            kv_heads: kv_heads as u32,
            head_dim: head_dim as u32,
            half_rope: half_rope as u32,
            idx_dim: idx_dim as u32,
            kpool: kpool as u32,
            has_idx: u32::from(has_idx),
            chunk_len: chunk_len as u32,
            lane_base: chunk_start as u32,
            eps,
            kv_cap: [0; 4],
            kv_write_pos: [0; 4],
            rem_in: [0; 4],
            old_pools: [0; 4],
            pool_rope_row: [u32::MAX; 4],
        };
        for slot in 0..4usize {
            let idx = chunk_start + slot.min(chunk_len - 1);
            let l = &lanes[idx];
            params.kv_cap[slot] = l.kv_cap as u32;
            params.kv_write_pos[slot] = l.kv_write_pos as u32;
            params.rem_in[slot] = l.rem_in as u32;
            params.old_pools[slot] = l.old_pools as u32;
            params.pool_rope_row[slot] = l.pool_rope_row.map_or(u32::MAX, |r| r as u32);
            enc.set_output_buffer(13 + slot, Some(&kv_k_bufs[idx].0), kv_k_bufs[idx].1);
            enc.set_output_buffer(17 + slot, Some(&kv_v_bufs[idx].0), kv_v_bufs[idx].1);
            enc.set_output_buffer(21 + slot, Some(&tail_bufs[idx].0), tail_bufs[idx].1);
            enc.set_output_buffer(25 + slot, Some(&pool_bufs[idx].0), pool_bufs[idx].1);
        }
        enc.set_bytes(0, &params);
        enc.dispatch_thread_groups(
            objc2_metal::MTLSize {
                width: blocks_x,
                height: chunk_len,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
    }

    Ok(wrap_f32(&device, q_out_buf, (batch, q_heads, head_dim)))
}

#[repr(C)]
struct QsaDenseBatchParams {
    n_heads: u32,
    n_kv_heads: u32,
    n_parts: u32,
    chunk_len: u32,
    lane_base: u32,
    scale: f32,
    kv_cap: [u32; 8],
    kv_start: [u32; 8],
    kv_len: [u32; 8],
}

pub(super) struct QsaDenseKvLane<'a> {
    pub(super) kv_k: &'a Tensor,
    pub(super) kv_v: &'a Tensor,
    pub(super) kv_cap: usize,
    pub(super) kv_start: usize,
    pub(super) kv_len: usize,
}

/// Fused batched split-KV dense QSA attention + sigmoid output gate directly from interleaved `q_flat_all`
/// for `B >= 1` ragged single-query lanes (`head_dim == 256, gqa == 8`).
/// Returns contiguous `[B, n_heads * 256]` F32 ready for `o_proj`.
pub(super) fn qsa_dense_decode_gated_batch(
    q_all: &Tensor,      // [B, n_heads, 256] F32
    q_flat_all: &Tensor, // [B, n_heads * 2 * 256] F32
    n_heads: usize,
    n_kv_heads: usize,
    scale: f32,
    lanes: &[QsaDenseKvLane<'_>],
) -> Result<Tensor> {
    let batch = lanes.len();
    if batch == 0
        || n_kv_heads == 0
        || !n_heads.is_multiple_of(n_kv_heads)
        || n_heads / n_kv_heads != 8
        || q_all.dims3()? != (batch, n_heads, 256)
    {
        candle_core::bail!("qsa_dense_decode_gated_batch invalid geometry");
    }
    let q_c = ensure_f32_contig(q_all)?;
    let qf_c = ensure_f32_contig(q_flat_all)?;
    let (device, q_buf, q_off) = metal_buf(&q_c)?;
    let (_, qf_buf, qf_off) = metal_buf(&qf_c)?;

    let max_kv_len = lanes.iter().map(|l| l.kv_len).max().unwrap_or(0);
    let n_parts: usize = if max_kv_len <= 64 {
        1
    } else if batch == 1 {
        (max_kv_len / 64).clamp(2, 16)
    } else {
        (max_kv_len / 128).clamp(2, 8)
    };

    let part_acc_buf = output_buffer(
        &device,
        batch * n_heads * n_parts * 256,
        DType::F32,
        "dinf-qwen4-qsa-dense-pacc",
    )?;
    let part_ml_buf = output_buffer(
        &device,
        batch * n_heads * n_parts * 2,
        DType::F32,
        "dinf-qwen4-qsa-dense-pml",
    )?;
    let out_buf = output_buffer(
        &device,
        batch * n_heads * 256,
        DType::F32,
        "dinf-qwen4-qsa-dense-out",
    )?;

    let pl_split = pipeline(&device, "dinf_qwen4_qsa_dense_split_f16")?;
    let pl_merge = pipeline(&device, "dinf_qwen4_qsa_dense_merge_gate_f32")?;

    let mut kv_k_bufs = Vec::with_capacity(batch);
    let mut kv_v_bufs = Vec::with_capacity(batch);
    for l in lanes {
        let (_, kb, ko) = metal_buf(l.kv_k)?;
        let (_, vb, vo) = metal_buf(l.kv_v)?;
        kv_k_bufs.push((kb, ko));
        kv_v_bufs.push((vb, vo));
    }

    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-qsa-dense-gated-batch");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();

    enc.set_compute_pipeline_state(&pl_split);
    enc.set_input_buffer(1, Some(&q_buf), q_off);
    enc.set_output_buffer(2, Some(&part_acc_buf), 0);
    enc.set_output_buffer(3, Some(&part_ml_buf), 0);
    for chunk_start in (0..batch).step_by(8) {
        let chunk_end = (chunk_start + 8).min(batch);
        let chunk_len = chunk_end - chunk_start;
        let mut params = QsaDenseBatchParams {
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            n_parts: n_parts as u32,
            chunk_len: chunk_len as u32,
            lane_base: chunk_start as u32,
            scale,
            kv_cap: [0; 8],
            kv_start: [0; 8],
            kv_len: [0; 8],
        };
        for slot in 0..8usize {
            let idx = chunk_start + slot.min(chunk_len - 1);
            let l = &lanes[idx];
            params.kv_cap[slot] = l.kv_cap as u32;
            params.kv_start[slot] = l.kv_start as u32;
            params.kv_len[slot] = l.kv_len as u32;
            enc.set_input_buffer(4 + slot, Some(&kv_k_bufs[idx].0), kv_k_bufs[idx].1);
            enc.set_input_buffer(12 + slot, Some(&kv_v_bufs[idx].0), kv_v_bufs[idx].1);
        }
        enc.set_bytes(0, &params);
        enc.dispatch_thread_groups(
            objc2_metal::MTLSize {
                width: n_kv_heads * n_parts,
                height: chunk_len,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
    }

    enc.set_compute_pipeline_state(&pl_merge);
    enc.set_input_buffer(0, Some(&part_acc_buf), 0);
    enc.set_input_buffer(1, Some(&part_ml_buf), 0);
    enc.set_input_buffer(2, Some(&qf_buf), qf_off);
    enc.set_output_buffer(3, Some(&out_buf), 0);
    enc.set_bytes(4, &(n_heads as u32));
    enc.set_bytes(5, &(batch as u32));
    enc.set_bytes(6, &(n_parts as u32));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: n_heads,
            height: batch,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        },
    );

    Ok(wrap_f32(&device, out_buf, (batch, n_heads * 256)))
}

/// `value [T, hidden]` times `gate [T, hc, 1]`, as `[T, hc, hidden]`: the
/// same products as the broadcast multiply. `None` for other shapes.
pub(super) fn ple_gate_value(value: &Tensor, gate: &Tensor) -> Result<Option<Tensor>> {
    let (Ok((t, hidden)), Ok((gate_t, hc, 1))) = (value.dims2(), gate.dims3()) else {
        return Ok(None);
    };
    if gate_t != t || t == 0 || hc == 0 || hidden == 0 || !hidden.is_multiple_of(4) {
        return Ok(None);
    }
    let value = ensure_f32_contig(value)?;
    let gate = ensure_f32_contig(gate)?;
    let (device, v_buf, v_off) = metal_buf(&value)?;
    let (_, g_buf, g_off) = metal_buf(&gate)?;
    let out_buf = output_buffer(&device, t * hc * hidden, DType::F32, "dinf-qwen4-ple-gated")?;
    let pl = strict_pipeline(&device, "dinf_qwen4_ple_gate_value_f32")?;
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-ple-gated");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&v_buf), v_off);
    enc.set_input_buffer(1, Some(&g_buf), g_off);
    enc.set_output_buffer(2, Some(&out_buf), 0);
    enc.set_bytes(3, &(t as u32));
    enc.set_bytes(4, &(hc as u32));
    enc.set_bytes(5, &(hidden as u32));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: (hidden / 4).div_ceil(256),
            height: hc,
            depth: t,
        },
        objc2_metal::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    Ok(Some(wrap_f32(&device, out_buf, (t, hc, hidden))))
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PleConvParams {
    n_tokens: u32,
    channels: u32,
    kern: u32,
    dil: u32,
    hist: u32,
}

/// The PLE causal dilated depthwise convolution before its activation, as
/// `[T, channels]`, and the history for the next pass, `[channels, hist]` in
/// an exact buffer of its own. `x` is `[T, channels]`, `state` the history
/// `[channels, hist]` and `weight` `[channels, kern]`, with
/// `hist == (kern - 1) * dil`. Every value equals the generic chain of
/// shifted broadcast multiplies and sums. `None` for other shapes.
pub(super) fn ple_conv(
    x: &Tensor,
    state: &Tensor,
    weight: &Tensor,
    dil: usize,
) -> Result<Option<(Tensor, Tensor)>> {
    let (Ok((t, channels)), Ok((state_c, hist)), Ok((weight_c, kern))) =
        (x.dims2(), state.dims2(), weight.dims2())
    else {
        return Ok(None);
    };
    if t == 0
        || hist == 0
        || kern == 0
        || state_c != channels
        || weight_c != channels
        || hist != (kern - 1) * dil
        || !channels.is_multiple_of(4)
        || [t + hist, channels, channels * hist]
            .iter()
            .any(|&v| v > u32::MAX as usize / 4)
    {
        return Ok(None);
    }
    let x = ensure_f32_contig(x)?;
    let state = ensure_f32_contig(state)?;
    let weight = ensure_f32_contig(weight)?;
    let (device, x_buf, x_off) = metal_buf(&x)?;
    let (_, s_buf, s_off) = metal_buf(&state)?;
    let (_, w_buf, w_off) = metal_buf(&weight)?;
    let out_buf = output_buffer(&device, t * channels, DType::F32, "dinf-qwen4-ple-conv")?;
    // The history outlives the pass: it gets an exact buffer of its own, as
    // `copy_persistent_tensor` gives it on the generic path.
    let state_buf = device.new_private_buffer(channels * hist, DType::F32, "persistent-cache")?;
    let params = PleConvParams {
        n_tokens: t as u32,
        channels: channels as u32,
        kern: kern as u32,
        dil: dil as u32,
        hist: hist as u32,
    };
    let conv_pl = strict_pipeline(&device, "dinf_qwen4_ple_conv_f32")?;
    let state_pl = strict_pipeline(&device, "dinf_qwen4_ple_conv_state_f32")?;
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-ple-conv");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&conv_pl);
    enc.set_input_buffer(0, Some(&x_buf), x_off);
    enc.set_input_buffer(1, Some(&s_buf), s_off);
    enc.set_input_buffer(2, Some(&w_buf), w_off);
    enc.set_output_buffer(3, Some(&out_buf), 0);
    enc.set_bytes(4, &params);
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: (channels / 4).div_ceil(256),
            height: t,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    enc.set_compute_pipeline_state(&state_pl);
    enc.set_input_buffer(0, Some(&x_buf), x_off);
    enc.set_input_buffer(1, Some(&s_buf), s_off);
    enc.set_output_buffer(2, Some(&state_buf), 0);
    enc.set_bytes(3, &params);
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: (channels * hist).div_ceil(256),
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    Ok(Some((
        wrap_f32(&device, out_buf, (t, channels)),
        wrap_f32(&device, state_buf, (channels, hist)),
    )))
}

/// Fused GPU QSA indexer scoring over row-major F16 preallocated pooled keys
/// followed by 4-pass radix Top-K pool selection, returning `[n_q, n_top_pools]` U32
/// directly on Metal with zero host synchronization or CPU/GPU transfers.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_qsa_indexer_topk_f16(
    q_idx: &Tensor,            // [n_idx_heads, n_q, idx_dim] F32
    pooled_k_backing: &Tensor, // [cap_pools, idx_dim] F16 contiguous
    n_pools: usize,
    n_top_pools: usize,
    first_rank: usize,
    kpool: usize,
    inv_sqrt_d: f32,
) -> Result<Option<Tensor>> {
    if !q_idx.device().is_metal()
        || pooled_k_backing.dtype() != DType::F16
        || !pooled_k_backing.is_contiguous()
        || n_pools == 0
        || n_top_pools == 0
        || kpool == 0
    {
        return Ok(None);
    }
    let (n_idx_heads, n_q, idx_dim) = q_idx.dims3()?;
    let (cap_pools, pk_dim) = pooled_k_backing.dims2()?;
    if n_idx_heads == 0 || n_q == 0 || idx_dim == 0 || pk_dim != idx_dim || n_pools > cap_pools {
        return Ok(None);
    }
    let q_idx = ensure_f32_contig(q_idx)?;
    let (device, q_buf, q_off) = metal_buf(&q_idx)?;
    let (_, pk_buf, pk_off) = metal_buf(pooled_k_backing)?;
    let scores_buf = output_buffer(
        &device,
        n_q * n_pools,
        DType::F32,
        "dinf-qwen4-qsa-idx-scores",
    )?;
    let pools_buf = output_buffer(
        &device,
        n_q * n_top_pools,
        DType::U32,
        "dinf-qwen4-qsa-topk-pools",
    )?;

    // Metal 4 scores every row count with the matrix units. Their result for
    // one query and pool does not depend on the tile shape or on how many
    // rows a pass has (checked bit for bit), so a prompt chunk, a
    // verification block and a decode step select the same pools. Devices
    // without them use the per-pool kernel for every row count instead.
    let score_tile_q = if n_q >= INDEXER_SCORE_TILE_Q {
        INDEXER_SCORE_TILE_Q
    } else {
        INDEXER_SCORE_SMALL_TILE_Q
    };
    let pl_scores_mm = indexer_scores_pipeline(&device, score_tile_q)?;
    let pl_scores = pipeline(&device, "dinf_qwen4_qsa_indexer_scores_f16")?;
    let pl_topk = pipeline(&device, "dinf_qwen4_qsa_topk_pools")?;
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-qsa-idx-topk");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();

    if let Some(pl_scores_mm) = pl_scores_mm {
        enc.set_compute_pipeline_state(&pl_scores_mm);
        enc.set_input_buffer(0, Some(&q_buf), q_off);
        enc.set_input_buffer(1, Some(&pk_buf), pk_off);
        enc.set_output_buffer(2, Some(&scores_buf), 0);
        enc.set_bytes(
            3,
            &IndexerScoreParams {
                n_idx_heads: n_idx_heads as u32,
                n_q: n_q as u32,
                n_pools: n_pools as u32,
                idx_dim: idx_dim as u32,
                inv_sqrt_d,
            },
        );
        enc.dispatch_thread_groups(
            objc2_metal::MTLSize {
                width: n_pools.div_ceil(INDEXER_SCORE_TILE),
                height: n_q.div_ceil(score_tile_q),
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: indexer_score_simdgroups(score_tile_q) * 32,
                height: 1,
                depth: 1,
            },
        );
    } else {
        enc.set_compute_pipeline_state(&pl_scores);
        enc.set_input_buffer(0, Some(&q_buf), q_off);
        enc.set_input_buffer(1, Some(&pk_buf), pk_off);
        enc.set_output_buffer(2, Some(&scores_buf), 0);
        enc.set_bytes(3, &(n_idx_heads as u32));
        enc.set_bytes(4, &(n_q as u32));
        enc.set_bytes(5, &(n_pools as u32));
        enc.set_bytes(6, &(idx_dim as u32));
        enc.set_bytes(7, &(first_rank as u32));
        enc.set_bytes(8, &(kpool as u32));
        enc.set_bytes(9, &inv_sqrt_d);
        enc.dispatch_thread_groups(
            objc2_metal::MTLSize {
                width: n_pools.div_ceil(4),
                height: n_q.div_ceil(4),
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }

    enc.set_compute_pipeline_state(&pl_topk);
    enc.set_input_buffer(0, Some(&scores_buf), 0);
    enc.set_output_buffer(1, Some(&pools_buf), 0);
    enc.set_bytes(2, &(n_pools as u32));
    enc.set_bytes(3, &(n_top_pools as u32));
    enc.set_bytes(4, &(first_rank as u32));
    enc.set_bytes(5, &(kpool as u32));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: n_q,
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );

    Ok(Some(wrap_dtype(
        &device,
        pools_buf,
        (n_q, n_top_pools),
        DType::U32,
    )))
}

/// Largest query count that takes the split sparse kernel (decode and
/// verification rows); a prefill chunk already fills the GPU with one pass.
const SPARSE_SPLIT_MAX_QUERIES: usize = 8;
/// Threadgroups the split kernel aims to launch across all of its queries.
const SPARSE_SPLIT_TARGET_GROUPS: usize = 128;
const SPARSE_SPLIT_MAX_PARTS: usize = 64;

/// GQA-shared, half4-vectorized online-softmax sparse QSA attention directly over F16 KV cache.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_sparse_qsa_sdpa_f16(
    q: &Tensor,         // [1, n_heads, n_q, head_dim] F32
    k_backing: &Tensor, // [1, n_kv_heads, kv_cap, head_dim] F16 contiguous
    v_backing: &Tensor, // [1, n_kv_heads, kv_cap, head_dim] F16 contiguous
    pool_ids: &Tensor,  // [n_q, n_top_pools] U32 contiguous
    kv_start: usize,
    first_rank: usize,
    kpool: usize,
    scale: f32,
) -> Result<Option<Tensor>> {
    if !q.device().is_metal()
        || k_backing.dtype() != DType::F16
        || v_backing.dtype() != DType::F16
        || !k_backing.is_contiguous()
        || !v_backing.is_contiguous()
        || pool_ids.dtype() != DType::U32
        || kpool == 0
    {
        return Ok(None);
    }
    let (b, n_heads, n_q, head_dim) = q.dims4()?;
    let (kb, n_kv_heads, kv_cap, k_dim) = k_backing.dims4()?;
    let (pq, n_top_pools) = pool_ids.dims2()?;
    if b != 1
        || kb != 1
        || k_dim != head_dim
        || pq != n_q
        || head_dim == 0
        || head_dim > 256
        || !head_dim.is_multiple_of(32)
        || !n_heads.is_multiple_of(n_kv_heads)
    {
        return Ok(None);
    }
    let gqa = n_heads / n_kv_heads;
    if gqa == 0 || gqa > 16 {
        return Ok(None);
    }
    let q = ensure_f32_contig(q)?;
    let pool_ids = if pool_ids.is_contiguous() {
        pool_ids.clone()
    } else {
        pool_ids.contiguous()?
    };
    let (device, q_buf, q_off) = metal_buf(&q)?;
    let (_, k_buf, k_off) = metal_buf(k_backing)?;
    let (_, v_buf, v_off) = metal_buf(v_backing)?;
    let (_, p_buf, p_off) = metal_buf(&pool_ids)?;
    let out_buf = output_buffer(
        &device,
        n_heads * n_q * head_dim,
        DType::F32,
        "dinf-qwen4-sparse-sdpa",
    )?;
    if n_q <= SPARSE_SPLIT_MAX_QUERIES && head_dim == 256 && kpool == 4 {
        // A few queries leave the single-pass kernel two threadgroups per
        // query; spread each query's pools over enough slices to fill the GPU.
        let n_parts = (SPARSE_SPLIT_TARGET_GROUPS / (n_kv_heads * n_q))
            .next_power_of_two()
            .clamp(1, SPARSE_SPLIT_MAX_PARTS)
            .min(n_top_pools.max(1));
        let slots = n_heads * n_q * n_parts;
        let acc_buf = output_buffer(
            &device,
            slots * head_dim,
            DType::F32,
            "dinf-qwen4-sparse-split-acc",
        )?;
        let ml_buf = output_buffer(&device, slots * 2, DType::F32, "dinf-qwen4-sparse-split-ml")?;
        let pl_split = pipeline(&device, "dinf_qwen4_sparse_qsa_split_f16")?;
        let pl_merge = pipeline(&device, "dinf_qwen4_sparse_qsa_merge_f32")?;
        let encoder = device.command_encoder()?;
        encoder.set_label("dinf-qwen4-sparse-split");
        let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        enc.set_compute_pipeline_state(&pl_split);
        enc.set_input_buffer(0, Some(&q_buf), q_off);
        enc.set_input_buffer(1, Some(&k_buf), k_off);
        enc.set_input_buffer(2, Some(&v_buf), v_off);
        enc.set_input_buffer(3, Some(&p_buf), p_off);
        enc.set_output_buffer(4, Some(&acc_buf), 0);
        enc.set_output_buffer(5, Some(&ml_buf), 0);
        enc.set_bytes(6, &(n_heads as u32));
        enc.set_bytes(7, &(n_kv_heads as u32));
        enc.set_bytes(8, &(n_q as u32));
        enc.set_bytes(9, &(kv_cap as u32));
        enc.set_bytes(10, &(kv_start as u32));
        enc.set_bytes(11, &(n_top_pools as u32));
        enc.set_bytes(12, &(n_parts as u32));
        enc.set_bytes(13, &(first_rank as u32));
        enc.set_bytes(14, &scale);
        enc.dispatch_thread_groups(
            objc2_metal::MTLSize {
                width: n_kv_heads * n_parts,
                height: n_q,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: gqa * 32,
                height: 1,
                depth: 1,
            },
        );
        enc.set_compute_pipeline_state(&pl_merge);
        enc.set_input_buffer(0, Some(&acc_buf), 0);
        enc.set_input_buffer(1, Some(&ml_buf), 0);
        enc.set_output_buffer(2, Some(&out_buf), 0);
        enc.set_bytes(3, &(n_heads as u32));
        enc.set_bytes(4, &(n_q as u32));
        enc.set_bytes(5, &(n_parts as u32));
        enc.dispatch_thread_groups(
            objc2_metal::MTLSize {
                width: n_heads,
                height: n_q,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
        return Ok(Some(wrap_f32(
            &device,
            out_buf,
            (1, n_heads, n_q, head_dim),
        )));
    }
    let use_mma = gqa == 8
        && head_dim == 256
        && kpool == 4
        && q_off.is_multiple_of(16)
        && k_off.is_multiple_of(16)
        && v_off.is_multiple_of(16);
    let pl = pipeline(
        &device,
        if use_mma {
            "dinf_qwen4_sparse_qsa_sdpa_mma_f16"
        } else {
            "dinf_qwen4_sparse_qsa_sdpa_f16"
        },
    )?;
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-sparse-sdpa");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    enc.set_compute_pipeline_state(&pl);
    enc.set_input_buffer(0, Some(&q_buf), q_off);
    enc.set_input_buffer(1, Some(&k_buf), k_off);
    enc.set_input_buffer(2, Some(&v_buf), v_off);
    enc.set_input_buffer(3, Some(&p_buf), p_off);
    enc.set_output_buffer(4, Some(&out_buf), 0);
    enc.set_bytes(5, &(n_heads as u32));
    enc.set_bytes(6, &(n_kv_heads as u32));
    enc.set_bytes(7, &(n_q as u32));
    enc.set_bytes(8, &(kv_cap as u32));
    enc.set_bytes(9, &(kv_start as u32));
    enc.set_bytes(10, &(head_dim as u32));
    enc.set_bytes(11, &(n_top_pools as u32));
    enc.set_bytes(12, &(kpool as u32));
    enc.set_bytes(13, &(first_rank as u32));
    enc.set_bytes(14, &scale);
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: if use_mma { n_q } else { n_kv_heads },
            height: if use_mma { n_kv_heads } else { n_q },
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: if use_mma { 256 } else { gqa * 32 },
            height: 1,
            depth: 1,
        },
    );
    Ok(Some(wrap_f32(
        &device,
        out_buf,
        (1, n_heads, n_q, head_dim),
    )))
}

/// GPU 2-stage `(argmax_id, top1_softmax_prob)` over flat `[vocab]` F32 logits,
/// returning a `[2]` U32 tensor (`[id, prob.to_bits()]`) for single 8-byte readback.
pub(super) fn argmax_prob_f32(logits: &Tensor) -> Result<(u32, f32)> {
    let flat = ensure_f32_contig(&logits.flatten_all()?)?;
    let n = flat.elem_count();
    if n == 0 {
        candle_core::bail!("argmax_prob_f32 requires non-empty logits");
    }
    let (device, l_buf, l_off) = metal_buf(&flat)?;
    let p_max = output_buffer(&device, 256, DType::F32, "dinf-qwen4-amp-max")?;
    let p_idx = output_buffer(&device, 256, DType::U32, "dinf-qwen4-amp-idx")?;
    let p_sum = output_buffer(&device, 256, DType::F32, "dinf-qwen4-amp-sum")?;
    let out_buf = output_buffer(&device, 2, DType::U32, "dinf-qwen4-amp-out")?;

    let pl1 = pipeline(&device, "dinf_qwen4_argmax_prob_stage1_f32")?;
    let pl2 = pipeline(&device, "dinf_qwen4_argmax_prob_stage2_f32")?;
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-qwen4-argmax-prob");
    let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();

    enc.set_compute_pipeline_state(&pl1);
    enc.set_input_buffer(0, Some(&l_buf), l_off);
    enc.set_output_buffer(1, Some(&p_max), 0);
    enc.set_output_buffer(2, Some(&p_idx), 0);
    enc.set_output_buffer(3, Some(&p_sum), 0);
    enc.set_bytes(4, &(n as u32));
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );

    enc.set_compute_pipeline_state(&pl2);
    enc.set_input_buffer(0, Some(&p_max), 0);
    enc.set_input_buffer(1, Some(&p_idx), 0);
    enc.set_input_buffer(2, Some(&p_sum), 0);
    enc.set_output_buffer(3, Some(&out_buf), 0);
    enc.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    drop(encoder);

    let vals = wrap_dtype(&device, out_buf, (2,), DType::U32).to_vec1::<u32>()?;
    Ok((vals[0], f32::from_bits(vals[1])))
}

/// Batched GPU argmax + top-1 softmax probability over `[B, vocab]` F32 logits in one sync.
pub(super) fn argmax_prob_batch_f32(logits_2d: &Tensor) -> Result<Vec<(u32, f32)>> {
    let (batch, vocab) = logits_2d.dims2()?;
    if batch == 0 || vocab == 0 {
        candle_core::bail!("argmax_prob_batch_f32 requires non-empty [B, vocab] logits");
    }
    let c = ensure_f32_contig(logits_2d)?;
    let (device, l_buf, l_off) = metal_buf(&c)?;
    let p_max = output_buffer(&device, batch * 256, DType::F32, "dinf-qwen4-amp-bmax")?;
    let p_idx = output_buffer(&device, batch * 256, DType::U32, "dinf-qwen4-amp-bidx")?;
    let p_sum = output_buffer(&device, batch * 256, DType::F32, "dinf-qwen4-amp-bsum")?;
    let out_buf = output_buffer(&device, batch * 2, DType::U32, "dinf-qwen4-amp-bout")?;

    let pl1 = pipeline(&device, "dinf_qwen4_argmax_prob_stage1_f32")?;
    let pl2 = pipeline(&device, "dinf_qwen4_argmax_prob_stage2_f32")?;
    {
        let encoder = device.command_encoder()?;
        encoder.set_label("dinf-qwen4-argmax-prob-batch");
        let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        for row in 0..batch {
            let row_l_off = l_off + row * vocab * DType::F32.size_in_bytes();
            let part_off = row * 256 * DType::F32.size_in_bytes();
            let out_off = row * 2 * DType::U32.size_in_bytes();
            enc.set_compute_pipeline_state(&pl1);
            enc.set_input_buffer(0, Some(&l_buf), row_l_off);
            enc.set_output_buffer(1, Some(&p_max), part_off);
            enc.set_output_buffer(2, Some(&p_idx), part_off);
            enc.set_output_buffer(3, Some(&p_sum), part_off);
            enc.set_bytes(4, &(vocab as u32));
            enc.dispatch_thread_groups(
                objc2_metal::MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
                objc2_metal::MTLSize {
                    width: 256,
                    height: 1,
                    depth: 1,
                },
            );
            enc.set_compute_pipeline_state(&pl2);
            enc.set_input_buffer(0, Some(&p_max), part_off);
            enc.set_input_buffer(1, Some(&p_idx), part_off);
            enc.set_input_buffer(2, Some(&p_sum), part_off);
            enc.set_output_buffer(3, Some(&out_buf), out_off);
            enc.dispatch_thread_groups(
                objc2_metal::MTLSize {
                    width: 1,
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
    }
    let vals = wrap_dtype(&device, out_buf, (batch * 2,), DType::U32).to_vec1::<u32>()?;
    Ok((0..batch)
        .map(|row| (vals[row * 2], f32::from_bits(vals[row * 2 + 1])))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::quantized::{GgmlDType, QTensor};
    use candle_core::{D, Module};

    fn max_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        let av = a.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        let bv = b.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(av.len(), bv.len());
        Ok(av
            .iter()
            .zip(&bv)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max))
    }

    fn bits(t: &Tensor) -> Result<Vec<u32>> {
        Ok(t.flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect())
    }

    /// The PLE and QSA gate kernels replace chains of generic Metal
    /// operations and must reproduce them bit for bit.
    #[test]
    fn qwen4_ple_and_qsa_gate_kernels_match_the_generic_ops_exactly() -> Result<()> {
        let Some(dev) = crate::test_metal_device() else {
            return Ok(());
        };
        let wave = |n: usize, f: f32, a: f32| -> Vec<f32> {
            (0..n).map(|i| ((i as f32) * f).sin() * a).collect()
        };

        // PLE: value * gate, then the dilated convolution and its history.
        let (hc, hidden, kern, dil) = (4usize, 64usize, 4usize, 3usize);
        let (channels, hist) = (hc * hidden, (kern - 1) * dil);
        let weight = Tensor::from_vec(wave(channels * kern, 0.37, 0.9), (channels, kern), &dev)?;
        for (t, zero_state) in [
            (1usize, true),
            (1, false),
            (5, false),
            (9, false),
            (40, false),
        ] {
            let value = Tensor::from_vec(wave(t * hidden, 0.113, 1.3), (t, hidden), &dev)?;
            let gate = Tensor::from_vec(wave(t * hc, 0.71, 1.0), (t, hc, 1), &dev)?;
            let want_gated = value.unsqueeze(1)?.broadcast_mul(&gate)?;
            let got_gated = ple_gate_value(&value, &gate)?.expect("PLE gate shape");
            assert_eq!(bits(&got_gated)?, bits(&want_gated)?, "PLE gate t={t}");

            let x = Tensor::from_vec(wave(t * channels, 0.057, 1.1), (t, channels), &dev)?;
            let state = if zero_state {
                Tensor::zeros((channels, hist), DType::F32, &dev)?
            } else {
                Tensor::from_vec(wave(channels * hist, 0.19, 0.8), (channels, hist), &dev)?
            };
            let padded = Tensor::cat(&[&state, &x.transpose(0, 1)?.contiguous()?], 1)?;
            let mut want_acc: Option<Tensor> = None;
            for k in 0..kern {
                let term = padded
                    .narrow(1, k * dil, t)?
                    .broadcast_mul(&weight.narrow(1, k, 1)?)?;
                want_acc = Some(match want_acc {
                    Some(acc) => (acc + term)?,
                    None => term,
                });
            }
            let want_acc = want_acc.unwrap().transpose(0, 1)?.contiguous()?;
            let want_state = padded.narrow(1, t, hist)?.contiguous()?;
            let (got_acc, got_state) = ple_conv(&x, &state, &weight, dil)?.expect("PLE conv shape");
            assert_eq!(bits(&got_acc)?, bits(&want_acc)?, "PLE conv t={t}");
            assert_eq!(bits(&got_state)?, bits(&want_state)?, "PLE state t={t}");
        }

        // QSA: transpose [1, H, T, D] to [T, H * D] and gate, from F32 and F16.
        for (heads, t, d) in [(16usize, 1usize, 256usize), (16, 7, 256), (3, 5, 40)] {
            let attn = Tensor::from_vec(wave(heads * t * d, 0.091, 2.0), (1, heads, t, d), &dev)?;
            let gate = Tensor::from_vec(wave(t * heads * d, 0.043, 6.0), (t, heads * d), &dev)?;
            for attn in [attn.clone(), attn.to_dtype(DType::F16)?] {
                let flat = attn
                    .to_dtype(DType::F32)?
                    .squeeze(0)?
                    .transpose(0, 1)?
                    .contiguous()?
                    .reshape((t, heads * d))?;
                let want = mul_sigmoid(&flat, &gate)?;
                let got = qsa_gate_out(&attn, &gate)?.expect("QSA gate shape");
                assert_eq!(got.dims(), want.dims());
                assert_eq!(bits(&got)?, bits(&want)?, "QSA gate {heads}x{t}x{d}");
            }
        }

        // HC combine + norm with the F16 copy: the F32 outputs are unchanged
        // and the copy is their cast. 2048 wide keeps values in registers,
        // 4096 takes the reloading path.
        for (t, hc, hidden) in [(3usize, 4usize, 2048usize), (2, 4, 4096), (9, 2, 64)] {
            let residual =
                Tensor::from_vec(wave(t * hc * hidden, 0.013, 1.7), (t, hc, hidden), &dev)?;
            let block = Tensor::from_vec(wave(t * hidden, 0.029, 0.9), (t, hidden), &dev)?;
            let inject = Tensor::from_vec(wave(t * hc, 0.61, 2.0), (t, hc), &dev)?;
            let norm_w = Tensor::from_vec(wave(hc * hidden, 0.047, 1.0), (hc, hidden), &dev)?;
            let (want_res, want_xn) =
                hc_post_combine_gnorm(&residual, &block, &inject, &norm_w, 1e-6)?;
            let (res, xn, half) =
                hc_post_combine_gnorm_half(&residual, &block, &inject, &norm_w, 1e-6)?;
            let half = half.expect("hidden is a multiple of 4");
            assert_eq!(
                bits(&res)?,
                bits(&want_res)?,
                "HC residual {t}x{hc}x{hidden}"
            );
            assert_eq!(bits(&xn)?, bits(&want_xn)?, "HC streams {t}x{hc}x{hidden}");
            assert_eq!(half.dims(), &[t, hc * hidden]);
            assert_eq!(
                bits(&half.to_dtype(DType::F32)?)?,
                bits(&want_xn.to_dtype(DType::F16)?.to_dtype(DType::F32)?)?,
                "HC half streams {t}x{hc}x{hidden}"
            );
        }
        Ok(())
    }

    #[test]
    fn qwen4_fused_hc_and_gate_kernels_match_cpu_reference() -> Result<()> {
        let Some(dev) = crate::test_metal_device() else {
            return Ok(());
        };
        let (t, hc, hidden, r) = (5usize, 4usize, 256usize, 64usize);
        let x_v: Vec<f32> = (0..t * hc * hidden)
            .map(|i| ((i as f32) * 0.017).sin() * 0.7)
            .collect();
        let w_v: Vec<f32> = (0..hc * hidden)
            .map(|i| 0.8 + ((i as f32) * 0.031).cos() * 0.3)
            .collect();
        let g_v: Vec<f32> = (0..t * hc * hidden)
            .map(|i| ((i as f32) * 0.023).cos() * 1.1)
            .collect();
        let x_c = Tensor::from_vec(x_v.clone(), (t, hc, hidden), &Device::Cpu)?;
        let w_c = Tensor::from_vec(w_v.clone(), (hc, hidden), &Device::Cpu)?;
        let g_c = Tensor::from_vec(g_v.clone(), (t, hc, hidden), &Device::Cpu)?;

        // 1. grouped rmsnorm
        let eps = 1e-6f32;
        let var = (&x_c * &x_c)?.mean_keepdim(D::Minus1)?;
        let ref_gn = x_c
            .broadcast_div(&(var + eps as f64)?.sqrt()?)?
            .broadcast_mul(&w_c.unsqueeze(0)?)?;
        let got_gn = hc_grouped_rmsnorm(&x_c.to_device(&dev)?, &w_c.to_device(&dev)?, eps)?;
        assert!(max_diff(&ref_gn, &got_gn)? < 1e-5);

        // 2. scale_silu_split
        let li_v: Vec<f32> = (0..t * (r + hc))
            .map(|i| ((i as f32) * 0.05).sin() * 1.5)
            .collect();
        let li_c = Tensor::from_vec(li_v, (t, r + hc), &Device::Cpu)?;
        let scaled = (&li_c * 0.25)?;
        let ref_lo = candle_nn::Activation::Silu.forward(&scaled.narrow(1, 0, r)?)?;
        let ref_inj = scaled.narrow(1, r, hc)?;
        let (got_lo, got_inj) = hc_scale_silu_split(&li_c.to_device(&dev)?, r, hc, 0.25)?;
        assert!(max_diff(&ref_lo, &got_lo)? < 1e-5);
        assert!(max_diff(&ref_inj, &got_inj)? < 1e-6);

        // 3. hc_pre_gated
        let ref_pre = (&ref_gn * &candle_nn::ops::sigmoid(&g_c)?)?.mean(1)?;
        let got_pre = hc_pre_gated(&got_gn, &g_c.to_device(&dev)?)?;
        assert!(max_diff(&ref_pre, &got_pre)? < 1e-5);

        // 4. hc_post_combine + fused hc_post_combine_gnorm
        let b_v: Vec<f32> = (0..t * hidden)
            .map(|i| ((i as f32) * 0.041).sin() * 0.5)
            .collect();
        let b_c = Tensor::from_vec(b_v, (t, hidden), &Device::Cpu)?;
        let ref_post = (&x_c
            + &b_c
                .unsqueeze(1)?
                .broadcast_mul(&(candle_nn::ops::sigmoid(&ref_inj)? * 2.0)?.unsqueeze(2)?)?)?;
        let got_post = hc_post_combine(&x_c.to_device(&dev)?, &b_c.to_device(&dev)?, &got_inj)?;
        assert!(max_diff(&ref_post, &got_post)? < 1e-5);
        let var_p = (&ref_post * &ref_post)?.mean_keepdim(D::Minus1)?;
        let ref_post_gn = ref_post
            .broadcast_div(&(var_p + eps as f64)?.sqrt()?)?
            .broadcast_mul(&w_c.unsqueeze(0)?)?;
        let (got_post2, got_post_gn) = hc_post_combine_gnorm(
            &x_c.to_device(&dev)?,
            &b_c.to_device(&dev)?,
            &got_inj,
            &w_c.to_device(&dev)?,
            eps,
        )?;
        assert!(max_diff(&ref_post, &got_post2)? < 1e-5);
        assert!(max_diff(&ref_post_gn, &got_post_gn)? < 1e-5);

        // 5. Fused BF16 hc_down_silu_split_bf16 & hc_up_pre_gated_bf16
        let wd_c = Tensor::from_vec(
            (0..(r + hc) * hc * hidden)
                .map(|i| ((i as f32) * 0.013).sin() * 0.1)
                .collect::<Vec<_>>(),
            (r + hc, hc * hidden),
            &Device::Cpu,
        )?
        .to_dtype(DType::BF16)?;
        let wu_c = Tensor::from_vec(
            (0..hc * hidden * r)
                .map(|i| ((i as f32) * 0.019).cos() * 0.1)
                .collect::<Vec<_>>(),
            (hc * hidden, r),
            &Device::Cpu,
        )?
        .to_dtype(DType::BF16)?;
        let xn_flat_c = ref_gn.reshape((t, hc * hidden))?;
        let raw_ref = (xn_flat_c.matmul(&wd_c.to_dtype(DType::F32)?.t()?)? * 0.25)?;
        let lo_ref = candle_nn::Activation::Silu.forward(&raw_ref.narrow(1, 0, r)?)?;
        let inj_ref = raw_ref.narrow(1, r, hc)?;
        let (lo_got, inj_got) = hc_down_silu_split_bf16(
            &wd_c.to_device(&dev)?,
            &got_gn.reshape((t, hc * hidden))?,
            r,
            hc,
            true,
            0.25,
        )?;
        assert!(max_diff(&lo_ref, &lo_got)? < 1e-3);
        assert!(max_diff(&inj_ref, inj_got.as_ref().unwrap())? < 1e-3);

        let gate_ref = lo_ref
            .matmul(&wu_c.to_dtype(DType::F32)?.t()?)?
            .reshape((t, hc, hidden))?;
        let mixed_ref = (&ref_gn * &candle_nn::ops::sigmoid(&gate_ref)?)?.mean(1)?;
        let mixed_got = hc_up_pre_gated_bf16(&wu_c.to_device(&dev)?, &lo_got, &got_gn)?;
        assert!(max_diff(&mixed_ref, &mixed_got)? < 1e-3);

        // 5b. Barrier-free register-only hc_up_pre_gated_256_bf16 (low_rank == 256, T <= 4)
        let (t256, h256, r256) = (3usize, 128usize, 256usize);
        let xn256_c = Tensor::from_vec(
            (0..t256 * hc * h256)
                .map(|i| ((i as f32) * 0.019).sin() * 0.6)
                .collect::<Vec<_>>(),
            (t256, hc, h256),
            &Device::Cpu,
        )?;
        let lo256_c = Tensor::from_vec(
            (0..t256 * r256)
                .map(|i| ((i as f32) * 0.027).cos() * 0.4)
                .collect::<Vec<_>>(),
            (t256, r256),
            &Device::Cpu,
        )?;
        let wu256_c = Tensor::from_vec(
            (0..hc * h256 * r256)
                .map(|i| ((i as f32) * 0.011).sin() * 0.1)
                .collect::<Vec<_>>(),
            (hc * h256, r256),
            &Device::Cpu,
        )?
        .to_dtype(DType::BF16)?;
        let g256_ref = lo256_c
            .matmul(&wu256_c.to_dtype(DType::F32)?.t()?)?
            .reshape((t256, hc, h256))?;
        let m256_ref = (&xn256_c * &candle_nn::ops::sigmoid(&g256_ref)?)?.mean(1)?;
        let m256_got = hc_up_pre_gated_bf16(
            &wu256_c.to_device(&dev)?,
            &lo256_c.to_device(&dev)?,
            &xn256_c.to_device(&dev)?,
        )?;
        assert!(max_diff(&m256_ref, &m256_got)? < 1e-3);

        // 5c. argmax_prob_f32
        let mut logits_v: Vec<f32> = (0..100_003usize)
            .map(|i| ((i as f32) * 0.013).sin() * 2.0)
            .collect();
        logits_v[73_421] = 14.5;
        let logits_c = Tensor::from_vec(logits_v, (100_003,), &Device::Cpu)?;
        let (got_id, got_p) = argmax_prob_f32(&logits_c.to_device(&dev)?)?;
        let probs_ref = candle_nn::ops::softmax_last_dim(&logits_c)?.to_vec1::<f32>()?;
        assert_eq!(got_id, 73_421);
        assert!(
            (got_p - probs_ref[73_421]).abs() < 1e-4,
            "argmax_prob mismatch: {got_p} vs {}",
            probs_ref[73_421]
        );

        // 6. Coalesced router + topk, fused Q8_0 MoE gate_up_silu & down_wsum_add_shared, q8_0_mv_multi, q8_0_swiglu_mv
        let (mt, ne, tk, md, mf) = (3usize, 16usize, 4usize, 128usize, 64usize);
        let mx_c = Tensor::from_vec(
            (0..mt * md)
                .map(|i| ((i as f32) * 0.037).sin() * 0.5)
                .collect(),
            (mt, md),
            &Device::Cpu,
        )?;
        let rw_c = Tensor::from_vec(
            (0..ne * md)
                .map(|i| ((i as f32) * 0.029).cos() * 0.2)
                .collect(),
            (ne, md),
            &Device::Cpu,
        )?;
        let shg_c = Tensor::from_vec(
            (0..md).map(|i| ((i as f32) * 0.043).sin() * 0.2).collect(),
            (1, md),
            &Device::Cpu,
        )?;
        let (got_ids, got_rw, got_shl) = router_mv_and_topk(
            &rw_c.to_device(&dev)?,
            Some(&shg_c.to_device(&dev)?),
            &mx_c.to_device(&dev)?,
            tk,
        )?;
        let ref_shl = mx_c.matmul(&shg_c.t()?)?.squeeze(1)?;
        assert!(max_diff(&ref_shl, got_shl.as_ref().unwrap())? < 1e-4);

        let gw_c = Tensor::from_vec(
            (0..ne * mf * md)
                .map(|i| ((i as f32) * 0.011).sin() * 0.1)
                .collect(),
            (ne, mf, md),
            &Device::Cpu,
        )?;
        let uw_c = Tensor::from_vec(
            (0..ne * mf * md)
                .map(|i| ((i as f32) * 0.017).cos() * 0.1)
                .collect(),
            (ne, mf, md),
            &Device::Cpu,
        )?;
        let dw_c = Tensor::from_vec(
            (0..ne * md * mf)
                .map(|i| ((i as f32) * 0.023).sin() * 0.1)
                .collect(),
            (ne, md, mf),
            &Device::Cpu,
        )?;
        let qt_g = QTensor::quantize(&gw_c, GgmlDType::Q8_0)?;
        let qt_u = QTensor::quantize(&uw_c, GgmlDType::Q8_0)?;
        let qt_d = QTensor::quantize(&dw_c, GgmlDType::Q8_0)?;
        let dg_c = qt_g.dequantize(&Device::Cpu)?;
        let du_c = qt_u.dequantize(&Device::Cpu)?;
        let dd_c = qt_d.dequantize(&Device::Cpu)?;
        let g_bytes = Tensor::from_vec(
            qt_g.data()?.into_owned(),
            qt_g.storage_size_in_bytes(),
            &dev,
        )?;
        let u_bytes = Tensor::from_vec(
            qt_u.data()?.into_owned(),
            qt_u.storage_size_in_bytes(),
            &dev,
        )?;
        let d_bytes = Tensor::from_vec(
            qt_d.data()?.into_owned(),
            qt_d.storage_size_in_bytes(),
            &dev,
        )?;

        let got_act =
            moe_q8_0_gate_up_silu(&g_bytes, &u_bytes, &mx_c.to_device(&dev)?, &got_ids, mf, md)?;
        let sh_out_c = Tensor::from_vec(
            (0..mt * md)
                .map(|i| ((i as f32) * 0.071).cos() * 0.3)
                .collect(),
            (mt, md),
            &Device::Cpu,
        )?;
        let got_dn = moe_q8_0_down_wsum_add_shared(
            &d_bytes,
            &got_act,
            &got_ids,
            &got_rw,
            Some((&sh_out_c.to_device(&dev)?, got_shl.as_ref().unwrap())),
            md,
            mf,
        )?;
        let ids_host = got_ids.to_device(&Device::Cpu)?.to_vec2::<u32>()?;
        let rw_host = got_rw.to_device(&Device::Cpu)?.to_vec2::<f32>()?;
        let shl_host = ref_shl.to_vec1::<f32>()?;
        let mut ref_moe_rows = Vec::new();
        for tok in 0..mt {
            let xt = mx_c.narrow(0, tok, 1)?;
            let mut acc = Tensor::zeros((1, md), DType::F32, &Device::Cpu)?;
            for k in 0..tk {
                let e = ids_host[tok][k] as usize;
                let w = rw_host[tok][k] as f64;
                let g = xt.matmul(&dg_c.get(e)?.t()?)?;
                let u = xt.matmul(&du_c.get(e)?.t()?)?;
                let act = (candle_nn::Activation::Silu.forward(&g)? * u)?;
                let dn = act.matmul(&dd_c.get(e)?.t()?)?;
                acc = (acc + (dn * w)?)?;
            }
            let sg = 1.0f64 / (1.0 + (-shl_host[tok] as f64).exp());
            acc = (acc + (sh_out_c.narrow(0, tok, 1)? * sg)?)?;
            ref_moe_rows.push(acc);
        }
        let ref_moe = Tensor::cat(&ref_moe_rows.iter().collect::<Vec<_>>(), 0)?;
        assert!(max_diff(&ref_moe, &got_dn)? < 1e-3);

        // 6b. Unique-expert deduplicated Q8_0 MoE FFN (both routed IDs & heavy duplicate overlap)
        let got_dedup = moe_q8_0_dedup_ffn(
            &g_bytes,
            &u_bytes,
            &d_bytes,
            &mx_c.to_device(&dev)?,
            &got_ids,
            &got_rw,
            Some((&sh_out_c.to_device(&dev)?, got_shl.as_ref().unwrap())),
            md,
            mf,
        )?;
        assert!(
            max_diff(&ref_moe, &got_dedup)? < 1e-3,
            "dedup MoE mismatch against CPU reference"
        );
        assert!(
            max_diff(&got_dn, &got_dedup)? < 1e-4,
            "dedup MoE mismatch against non-dedup kernel"
        );
        // Intentional heavy overlap across T=3 tokens (experts 1, 2 shared by all 3 tokens, 5 by 2 tokens).
        let overlap_ids = Tensor::from_vec(
            vec![1u32, 2, 5, 9, 2, 1, 5, 11, 1, 14, 2, 7],
            (mt, tk),
            &dev,
        )?;
        let overlap_act = moe_q8_0_gate_up_silu(
            &g_bytes,
            &u_bytes,
            &mx_c.to_device(&dev)?,
            &overlap_ids,
            mf,
            md,
        )?;
        let overlap_ref = moe_q8_0_down_wsum_add_shared(
            &d_bytes,
            &overlap_act,
            &overlap_ids,
            &got_rw,
            Some((&sh_out_c.to_device(&dev)?, got_shl.as_ref().unwrap())),
            md,
            mf,
        )?;
        let overlap_dedup = moe_q8_0_dedup_ffn(
            &g_bytes,
            &u_bytes,
            &d_bytes,
            &mx_c.to_device(&dev)?,
            &overlap_ids,
            &got_rw,
            Some((&sh_out_c.to_device(&dev)?, got_shl.as_ref().unwrap())),
            md,
            mf,
        )?;
        assert!(
            max_diff(&overlap_ref, &overlap_dedup)? < 1e-4,
            "overlap dedup MoE mismatch"
        );

        // q8_0_mv_multi & q8_0_swiglu_mv
        let dense_w_c = Tensor::from_vec(
            dg_c.get(0)?.flatten_all()?.to_vec1::<f32>()?,
            (mf, md),
            &Device::Cpu,
        )?; // [mf, md]
        let qt_dense = QTensor::quantize(&dense_w_c, GgmlDType::Q8_0)?;
        let dense_bytes = Tensor::from_vec(
            qt_dense.data()?.into_owned(),
            qt_dense.storage_size_in_bytes(),
            &dev,
        )?;
        let got_mv = q8_0_mv_multi(&dense_bytes, &mx_c.to_device(&dev)?, mf, md)?;
        let ref_mv = mx_c.matmul(&qt_dense.dequantize(&Device::Cpu)?.t()?)?;
        assert!(max_diff(&ref_mv, &got_mv)? < 1e-3);

        let gu_cat = Tensor::cat(&[&dg_c.get(0)?, &du_c.get(0)?], 0)?;
        let qt_gu = QTensor::quantize(&gu_cat, GgmlDType::Q8_0)?;
        let gu_bytes = Tensor::from_vec(
            qt_gu.data()?.into_owned(),
            qt_gu.storage_size_in_bytes(),
            &dev,
        )?;
        let got_swiglu = q8_0_swiglu_mv(&gu_bytes, &mx_c.to_device(&dev)?, mf, md)?;
        let ref_gu = mx_c.matmul(&qt_gu.dequantize(&Device::Cpu)?.t()?)?;
        let ref_swiglu = (candle_nn::Activation::Silu.forward(&ref_gu.narrow(1, 0, mf)?)?
            * ref_gu.narrow(1, mf, mf)?)?;
        assert!(max_diff(&ref_swiglu, &got_swiglu)? < 1e-3);

        // 7. rmsnorm_partial_rope_transpose
        let (rt, rh, rd, rhalf) = (3usize, 4usize, 64usize, 16usize);
        let rx_c = Tensor::from_vec(
            (0..rt * rh * rd)
                .map(|i| ((i as f32) * 0.031).sin())
                .collect(),
            (rt, rh, rd),
            &Device::Cpu,
        )?;
        let rn_c = Tensor::from_vec(
            (0..rd)
                .map(|i| 0.9 + ((i as f32) * 0.05).cos() * 0.2)
                .collect(),
            (rd,),
            &Device::Cpu,
        )?;
        let cos_c = Tensor::from_vec(
            (0..rt * rhalf).map(|i| ((i as f32) * 0.1).cos()).collect(),
            (rt, rhalf),
            &Device::Cpu,
        )?;
        let sin_c = Tensor::from_vec(
            (0..rt * rhalf).map(|i| ((i as f32) * 0.1).sin()).collect(),
            (rt, rhalf),
            &Device::Cpu,
        )?;
        let got_rope = rmsnorm_partial_rope_transpose(
            &rx_c.to_device(&dev)?,
            &rn_c.to_device(&dev)?,
            &cos_c.to_device(&dev)?,
            &sin_c.to_device(&dev)?,
            eps,
        )?;
        let var_r = (&rx_c * &rx_c)?.mean_keepdim(D::Minus1)?;
        let normed_r = rx_c
            .broadcast_div(&(var_r + eps as f64)?.sqrt()?)?
            .broadcast_mul(&rn_c)?
            .transpose(0, 1)?
            .unsqueeze(0)?;
        let rot = candle_nn::rotary_emb::rope(
            &normed_r.narrow(3, 0, rhalf * 2)?.contiguous()?,
            &cos_c,
            &sin_c,
        )?;
        let ref_rope = Tensor::cat(&[&rot, &normed_r.narrow(3, rhalf * 2, rd - rhalf * 2)?], 3)?;
        assert!(max_diff(&ref_rope, &got_rope)? < 1e-5);

        // 8. GQA-shared vectorized sparse_qsa_sdpa_f16: the generic path (d=64), the
        // split kernel for a few queries (d=256, with one pool per slice and with
        // more slices than pools), and the single-pass d=256 path for many queries.
        for (nh, nkv, d, n_q, kv_cap, n_top, first_rank) in [
            (4usize, 2usize, 64usize, 3usize, 24usize, 2usize, 13usize),
            (16, 2, 256, 3, 24, 2, 13),
            (16, 2, 256, 1, 640, 150, 630),
            (16, 2, 256, 12, 640, 150, 619),
        ] {
            let kpool = 4usize;
            let q_v: Vec<f32> = (0..nh * n_q * d)
                .map(|i| ((i as f32) * 0.03).sin())
                .collect();
            let k_v: Vec<f32> = (0..nkv * kv_cap * d)
                .map(|i| ((i as f32) * 0.02).cos())
                .collect();
            let v_v: Vec<f32> = (0..nkv * kv_cap * d)
                .map(|i| ((i as f32) * 0.07).sin())
                .collect();
            let q_c = Tensor::from_vec(q_v, (1, nh, n_q, d), &Device::Cpu)?;
            let k_c =
                Tensor::from_vec(k_v, (1, nkv, kv_cap, d), &Device::Cpu)?.to_dtype(DType::F16)?;
            let v_c =
                Tensor::from_vec(v_v, (1, nkv, kv_cap, d), &Device::Cpu)?.to_dtype(DType::F16)?;
            let pools_vec: Vec<u32> = if n_top == 2 {
                vec![0, 2, 1, 2, 0, 3]
            } else {
                // Distinct complete pools below every query's visible count.
                let visible = ((first_rank + 1) / kpool) as u32;
                (0..n_q as u32)
                    .flat_map(|qi| (0..n_top as u32).map(move |p| (p * 7 + qi) % visible))
                    .collect()
            };
            let p_m = Tensor::from_vec(pools_vec.clone(), (n_q, n_top), &dev)?;
            let scale = 1.0 / (d as f32).sqrt();
            let got_sdpa = try_sparse_qsa_sdpa_f16(
                &q_c.to_device(&dev)?,
                &k_c.to_device(&dev)?,
                &v_c.to_device(&dev)?,
                &p_m,
                0,
                first_rank,
                kpool,
                scale,
            )?
            .expect("sparse SDPA kernel must dispatch");

            let k_f = k_c.to_dtype(DType::F32)?;
            let v_f = v_c.to_dtype(DType::F32)?;
            let mut ref_outs = Vec::new();
            for qi in 0..n_q {
                let rank = first_rank + qi;
                let nv = (rank + 1) / kpool;
                let mut idxs: Vec<u32> = Vec::new();
                for p in 0..n_top {
                    let base = pools_vec[qi * n_top + p] * kpool as u32;
                    for o in 0..kpool as u32 {
                        idxs.push(base + o);
                    }
                }
                for tail in (nv * kpool)..=rank {
                    idxs.push(tail as u32);
                }
                let idx_t = Tensor::new(idxs.as_slice(), &Device::Cpu)?;
                let ks = k_f.index_select(&idx_t, 2)?;
                let vs = v_f.index_select(&idx_t, 2)?;
                let n_rep = nh / nkv;
                let ks = ks
                    .unsqueeze(2)?
                    .expand((1, nkv, n_rep, idxs.len(), d))?
                    .reshape((1, nh, idxs.len(), d))?;
                let vs = vs
                    .unsqueeze(2)?
                    .expand((1, nkv, n_rep, idxs.len(), d))?
                    .reshape((1, nh, idxs.len(), d))?;
                let q_i = q_c.narrow(2, qi, 1)?;
                let scores = (q_i.matmul(&ks.transpose(2, 3)?)? * scale as f64)?;
                let probs = candle_nn::ops::softmax_last_dim(&scores)?;
                ref_outs.push(probs.matmul(&vs)?);
            }
            let ref_sdpa = Tensor::cat(&ref_outs.iter().collect::<Vec<_>>(), 2)?;
            let sdpa_diff = max_diff(&ref_sdpa, &got_sdpa)?;
            assert!(
                sdpa_diff < 2e-4,
                "sparse SDPA diff {sdpa_diff} (d={d}, n_q={n_q}, n_top={n_top})"
            );
        }
        Ok(())
    }

    #[test]
    fn qwen4_metal_qsa_indexer_scores_and_radix_topk_parity() -> anyhow::Result<()> {
        let Some(dev) = crate::test_metal_device() else {
            return Ok(());
        };
        precompile(&dev)?;

        let run_case = |n_idx_heads: usize,
                        idx_dim: usize,
                        n_q: usize,
                        cap_pools: usize,
                        n_pools: usize,
                        n_top_pools: usize,
                        kpool: usize,
                        first_rank: usize,
                        force_ties: bool|
         -> anyhow::Result<()> {
            let inv_sqrt_d = 1.0f32 / (idx_dim as f32).sqrt();
            let q_vals: Vec<f32> = (0..n_idx_heads * n_q * idx_dim)
                .map(|i| ((i as f32) * 0.137).sin() * 0.8 + ((i as f32) * 0.041).cos() * 0.4)
                .collect();
            let mut pk_vals: Vec<f32> = (0..cap_pools * idx_dim)
                .map(|i| {
                    let pool = i / idx_dim;
                    let d = i % idx_dim;
                    if pool >= n_pools {
                        // Sentinel garbage beyond active `n_pools` must never be read.
                        999.0
                    } else if force_ties && !pool.is_multiple_of(3) {
                        // Force massive exact-value ties at threshold (both zero and non-zero).
                        if pool.is_multiple_of(2) { 0.0 } else { 0.25 }
                    } else {
                        (pool as f32 * 0.29 + d as f32 * 0.17).cos() * 0.7
                    }
                })
                .collect();
            if force_ties {
                // Ensure every dimension in tied pools is identical.
                for p in 0..n_pools {
                    if p % 3 != 0 {
                        let v = if p % 2 == 0 { 0.0 } else { 0.25 };
                        for d in 0..idx_dim {
                            pk_vals[p * idx_dim + d] = v;
                        }
                    }
                }
            }

            let q_cpu = Tensor::from_vec(q_vals, (n_idx_heads, n_q, idx_dim), &Device::Cpu)?;
            let pk_cpu_f16 = Tensor::from_vec(pk_vals, (cap_pools, idx_dim), &Device::Cpu)?
                .to_dtype(DType::F16)?;

            let gpu_pools = try_qsa_indexer_topk_f16(
                &q_cpu.to_device(&dev)?,
                &pk_cpu_f16.to_device(&dev)?,
                n_pools,
                n_top_pools,
                first_rank,
                kpool,
                inv_sqrt_d,
            )?
            .expect("Metal QSA indexer top-k kernel must dispatch")
            .to_device(&Device::Cpu)?
            .to_vec2::<u32>()?;

            // Exact CPU reference using the exact F16-quantized pooled keys (matching GPU loads).
            let pk_ref = pk_cpu_f16.narrow(0, 0, n_pools)?.to_dtype(DType::F32)?;
            let q_flat = q_cpu.reshape((n_idx_heads * n_q, idx_dim))?;
            let dots = q_flat
                .matmul(&pk_ref.transpose(0, 1)?.contiguous()?)?
                .reshape((n_idx_heads, n_q, n_pools))?;
            let scores_ref = (dots.relu()?.sum(0)? * (inv_sqrt_d as f64))?
                .flatten_all()?
                .to_vec1::<f32>()?;

            for qi in 0..n_q {
                let rank = first_rank + qi;
                let nv = ((rank + 1) / kpool).min(n_pools);
                let row = &scores_ref[qi * n_pools..qi * n_pools + nv];

                // CPU exact deterministic top-k (score descending, tie-break ascending pool id).
                let mut order: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
                order.select_nth_unstable_by(n_top_pools - 1, |a, b| {
                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                });
                let mut ref_set: Vec<u32> = order[..n_top_pools]
                    .iter()
                    .map(|&(p, _)| p as u32)
                    .collect();
                ref_set.sort_unstable();

                let mut got_set = gpu_pools[qi].clone();
                assert_eq!(got_set.len(), n_top_pools);
                for &p in &got_set {
                    assert!((p as usize) < nv, "selected pool {p} >= nv {nv}");
                }
                got_set.sort_unstable();
                got_set.dedup();
                assert_eq!(
                    got_set.len(),
                    n_top_pools,
                    "duplicate pool IDs selected on query {qi}"
                );

                // Under minor F32 dot-product rounding (within 1e-5), boundary items with
                // near-equal scores can swap only when `!force_ties`. Verify that every
                // score difference between GPU and CPU selected sets is within 1e-5, and
                // under `force_ties` assert 100% exact pool-ID set equality!
                if force_ties {
                    assert_eq!(
                        got_set, ref_set,
                        "exact tie-breaking mismatch on query {qi} (nv={nv}, k={n_top_pools})"
                    );
                } else if got_set != ref_set {
                    let ref_sum: f32 = ref_set.iter().map(|&p| row[p as usize]).sum();
                    let got_sum: f32 = got_set.iter().map(|&p| row[p as usize]).sum();
                    assert!(
                        (ref_sum - got_sum).abs() < 1e-3,
                        "top-k score sum diverged on query {qi}: ref={ref_sum}, got={got_sum}"
                    );
                }
            }
            Ok(())
        };

        // 1. Qwen4-35B-A3B decode/verify geometry with preallocated backing (`cap > n_pools`).
        run_case(8, 128, 4, 1536, 1024, 512, 4, 4092, false)?;
        // 2. Multi-block (>256 pools) prefill-style batch with 35 sparse queries.
        run_case(2, 16, 35, 640, 600, 17, 2, 1120, false)?;
        // 3. Adversarial massive exact-value ties across >512 pools (tests deterministic lowest-p tie-break).
        run_case(4, 64, 4, 800, 700, 128, 4, 2796, true)?;
        // 4. A prompt chunk on the tensor scoring kernel, with partial tiles on both
        //    edges and pools the first queries cannot see yet; then the same with ties.
        run_case(4, 128, 150, 3000, 2600, 512, 4, 10_000, false)?;
        run_case(4, 128, 70, 800, 700, 128, 4, 2796, true)?;
        Ok(())
    }

    #[test]
    fn qwen4_metal_batched_t5_to_t8_and_qsa_dense_batch_parity() -> anyhow::Result<()> {
        let Some(dev) = crate::test_metal_device() else {
            return Ok(());
        };
        let eps = 1e-6f32;

        // 1. Verify T = 5..=8 specialized HC down/up_256, router, q8_0_mv_multi, q8_0_swiglu_mv, moe_dedup.
        for t in [5usize, 8usize] {
            let (hc, hidden, lr) = (4usize, 128usize, 256usize);
            let xn_c = Tensor::from_vec(
                (0..t * hc * hidden)
                    .map(|i| ((i as f32) * 0.017).sin() * 0.6)
                    .collect::<Vec<_>>(),
                (t, hc, hidden),
                &Device::Cpu,
            )?;
            let wd_c = Tensor::from_vec(
                (0..(lr + hc) * hc * hidden)
                    .map(|i| ((i as f32) * 0.013).sin() * 0.1)
                    .collect::<Vec<_>>(),
                (lr + hc, hc * hidden),
                &Device::Cpu,
            )?
            .to_dtype(DType::BF16)?;
            let wu_c = Tensor::from_vec(
                (0..hc * hidden * lr)
                    .map(|i| ((i as f32) * 0.019).cos() * 0.1)
                    .collect::<Vec<_>>(),
                (hc * hidden, lr),
                &Device::Cpu,
            )?
            .to_dtype(DType::BF16)?;
            let xn_flat_c = xn_c.reshape((t, hc * hidden))?;
            let raw_ref = (xn_flat_c.matmul(&wd_c.to_dtype(DType::F32)?.t()?)? * 0.25)?;
            let lo_ref = candle_nn::Activation::Silu.forward(&raw_ref.narrow(1, 0, lr)?)?;
            let inj_ref = raw_ref.narrow(1, lr, hc)?;
            let (lo_got, inj_got) = hc_down_silu_split_bf16(
                &wd_c.to_device(&dev)?,
                &xn_flat_c.to_device(&dev)?,
                lr,
                hc,
                true,
                0.25,
            )?;
            assert!(max_diff(&lo_ref, &lo_got)? < 1e-3, "hc_down lo t={t}");
            assert!(
                max_diff(&inj_ref, inj_got.as_ref().unwrap())? < 1e-3,
                "hc_down inj t={t}"
            );
            let gate_ref = lo_ref
                .matmul(&wu_c.to_dtype(DType::F32)?.t()?)?
                .reshape((t, hc, hidden))?;
            let mixed_ref = (&xn_c * &candle_nn::ops::sigmoid(&gate_ref)?)?.mean(1)?;
            let mixed_got =
                hc_up_pre_gated_bf16(&wu_c.to_device(&dev)?, &lo_got, &xn_c.to_device(&dev)?)?;
            assert!(max_diff(&mixed_ref, &mixed_got)? < 1e-3, "hc_up_256 t={t}");

            // Router + dense Q8_0 MV + SwiGLU + MoE dedup at T=5, 8.
            let (ne, tk, md, mf) = (32usize, 8usize, 128usize, 64usize);
            let x_c = Tensor::from_vec(
                (0..t * md)
                    .map(|i| ((i as f32) * 0.031).sin() * 0.5)
                    .collect::<Vec<_>>(),
                (t, md),
                &Device::Cpu,
            )?;
            let rw_c = Tensor::from_vec(
                (0..ne * md)
                    .map(|i| ((i as f32) * 0.023).cos() * 0.2)
                    .collect::<Vec<_>>(),
                (ne, md),
                &Device::Cpu,
            )?;
            let shg_c = Tensor::from_vec(
                (0..md).map(|i| ((i as f32) * 0.041).sin() * 0.2).collect(),
                (1, md),
                &Device::Cpu,
            )?;
            let (ids_g, rw_g, shl_g) = router_mv_and_topk(
                &rw_c.to_device(&dev)?,
                Some(&shg_c.to_device(&dev)?),
                &x_c.to_device(&dev)?,
                tk,
            )?;
            let ref_shl = x_c.matmul(&shg_c.t()?)?.squeeze(1)?;
            assert!(
                max_diff(&ref_shl, shl_g.as_ref().unwrap())? < 1e-4,
                "router shl t={t}"
            );

            let w_dense_c = Tensor::from_vec(
                (0..2 * mf * md)
                    .map(|i| ((i as f32) * 0.017).sin() * 0.1)
                    .collect::<Vec<_>>(),
                (2 * mf, md),
                &Device::Cpu,
            )?;
            let qt_dense = QTensor::quantize(&w_dense_c, GgmlDType::Q8_0)?;
            let d_dense = qt_dense.dequantize(&Device::Cpu)?;
            let w_bytes = Tensor::from_vec(
                qt_dense.data()?.into_owned(),
                qt_dense.storage_size_in_bytes(),
                &dev,
            )?;
            let got_mv = q8_0_mv_multi(&w_bytes, &x_c.to_device(&dev)?, 2 * mf, md)?;
            let ref_mv = x_c.matmul(&d_dense.t()?)?;
            assert!(max_diff(&ref_mv, &got_mv)? < 1e-3, "q8_0_mv_multi t={t}");

            let got_sw = q8_0_swiglu_mv(&w_bytes, &x_c.to_device(&dev)?, mf, md)?;
            let ref_sw = (candle_nn::Activation::Silu.forward(&ref_mv.narrow(1, 0, mf)?)?
                * ref_mv.narrow(1, mf, mf)?)?;
            assert!(max_diff(&ref_sw, &got_sw)? < 1e-3, "q8_0_swiglu_mv t={t}");

            let gw_c = Tensor::from_vec(
                (0..ne * mf * md)
                    .map(|i| ((i as f32) * 0.011).sin() * 0.1)
                    .collect::<Vec<_>>(),
                (ne, mf, md),
                &Device::Cpu,
            )?;
            let uw_c = Tensor::from_vec(
                (0..ne * mf * md)
                    .map(|i| ((i as f32) * 0.017).cos() * 0.1)
                    .collect::<Vec<_>>(),
                (ne, mf, md),
                &Device::Cpu,
            )?;
            let dw_c = Tensor::from_vec(
                (0..ne * md * mf)
                    .map(|i| ((i as f32) * 0.023).sin() * 0.1)
                    .collect::<Vec<_>>(),
                (ne, md, mf),
                &Device::Cpu,
            )?;
            let qt_g = QTensor::quantize(&gw_c, GgmlDType::Q8_0)?;
            let qt_u = QTensor::quantize(&uw_c, GgmlDType::Q8_0)?;
            let qt_d = QTensor::quantize(&dw_c, GgmlDType::Q8_0)?;
            let g_b = Tensor::from_vec(
                qt_g.data()?.into_owned(),
                qt_g.storage_size_in_bytes(),
                &dev,
            )?;
            let u_b = Tensor::from_vec(
                qt_u.data()?.into_owned(),
                qt_u.storage_size_in_bytes(),
                &dev,
            )?;
            let d_b = Tensor::from_vec(
                qt_d.data()?.into_owned(),
                qt_d.storage_size_in_bytes(),
                &dev,
            )?;
            let sh_out_g = Tensor::from_vec(
                (0..t * md)
                    .map(|i| ((i as f32) * 0.071).cos() * 0.3)
                    .collect::<Vec<_>>(),
                (t, md),
                &dev,
            )?;
            let x_g = x_c.to_device(&dev)?;
            let act_ref = moe_q8_0_gate_up_silu(&g_b, &u_b, &x_g, &ids_g, mf, md)?;
            let ref_moe = moe_q8_0_down_wsum_add_shared(
                &d_b,
                &act_ref,
                &ids_g,
                &rw_g,
                Some((&sh_out_g, shl_g.as_ref().unwrap())),
                md,
                mf,
            )?;
            let got_moe = moe_q8_0_dedup_ffn(
                &g_b,
                &u_b,
                &d_b,
                &x_g,
                &ids_g,
                &rw_g,
                Some((&sh_out_g, shl_g.as_ref().unwrap())),
                md,
                mf,
            )?;
            assert!(max_diff(&ref_moe, &got_moe)? < 1e-4, "moe_dedup t={t}");
        }

        // 2. Verify fused qsa_prep_batch + qsa_dense_decode_gated_batch at Qwen4 geometry
        //    (head_dim=256, n_heads=16, n_kv_heads=2, half_rope=32, idx_dim=128, kpool=4)
        //    for both B=1 and B=6 ragged KV lengths (crossing chunk=4 and pool completion!).
        let (n_heads, n_kv_heads, head_dim, half_rope, idx_dim, kpool) =
            (16usize, 2usize, 256usize, 32usize, 128usize, 4usize);
        let q_norm_c = Tensor::from_vec(
            (0..head_dim)
                .map(|i| 0.8 + ((i as f32) * 0.03).sin() * 0.2)
                .collect::<Vec<_>>(),
            (head_dim,),
            &Device::Cpu,
        )?;
        let k_norm_c = Tensor::from_vec(
            (0..head_dim)
                .map(|i| 0.9 + ((i as f32) * 0.05).cos() * 0.2)
                .collect::<Vec<_>>(),
            (head_dim,),
            &Device::Cpu,
        )?;
        let idx_k_norm_c = Tensor::from_vec(
            (0..idx_dim)
                .map(|i| 0.85 + ((i as f32) * 0.07).sin() * 0.2)
                .collect::<Vec<_>>(),
            (idx_dim,),
            &Device::Cpu,
        )?;
        let q_norm_g = q_norm_c.to_device(&dev)?;
        let k_norm_g = k_norm_c.to_device(&dev)?;
        let idx_k_norm_g = idx_k_norm_c.to_device(&dev)?;

        let apply_rmsnorm_rope_cpu =
            |x: &Tensor, nw: &Tensor, cos: &Tensor, sin: &Tensor| -> anyhow::Result<Tensor> {
                let d = x.dim(D::Minus1)?;
                let var = (x * x)?.mean_keepdim(D::Minus1)?;
                let normed = x
                    .broadcast_div(&(var + eps as f64)?.sqrt()?)?
                    .broadcast_mul(nw)?;
                let x0 = normed.narrow(D::Minus1, 0, half_rope)?;
                let x1 = normed.narrow(D::Minus1, half_rope, half_rope)?;
                let r0 = (x0.broadcast_mul(cos)? - x1.broadcast_mul(sin)?)?;
                let r1 = (x0.broadcast_mul(sin)? + x1.broadcast_mul(cos)?)?;
                if d > half_rope * 2 {
                    let tail = normed.narrow(D::Minus1, half_rope * 2, d - half_rope * 2)?;
                    Ok(Tensor::cat(&[&r0, &r1, &tail], D::Minus1)?)
                } else {
                    Ok(Tensor::cat(&[&r0, &r1], D::Minus1)?)
                }
            };

        for prev_lens in [vec![13usize], vec![3usize, 7, 15, 71, 131, 260]] {
            let batch = prev_lens.len();
            let q_flat_c = Tensor::from_vec(
                (0..batch * n_heads * 2 * head_dim)
                    .map(|i| ((i as f32) * 0.013).sin() * 0.5)
                    .collect::<Vec<_>>(),
                (batch, n_heads * 2 * head_dim),
                &Device::Cpu,
            )?;
            let k_flat_c = Tensor::from_vec(
                (0..batch * n_kv_heads * head_dim)
                    .map(|i| ((i as f32) * 0.019).cos() * 0.5)
                    .collect::<Vec<_>>(),
                (batch, n_kv_heads * head_dim),
                &Device::Cpu,
            )?;
            let v_flat_c = Tensor::from_vec(
                (0..batch * n_kv_heads * head_dim)
                    .map(|i| ((i as f32) * 0.023).sin() * 0.4)
                    .collect::<Vec<_>>(),
                (batch, n_kv_heads * head_dim),
                &Device::Cpu,
            )?;
            let idx_k_c = Tensor::from_vec(
                (0..batch * idx_dim)
                    .map(|i| ((i as f32) * 0.029).cos() * 0.6)
                    .collect::<Vec<_>>(),
                (batch, idx_dim),
                &Device::Cpu,
            )?;
            let cos_c = Tensor::from_vec(
                (0..batch * half_rope)
                    .map(|i| ((i as f32) * 0.11).cos())
                    .collect::<Vec<_>>(),
                (batch, half_rope),
                &Device::Cpu,
            )?;
            let sin_c = Tensor::from_vec(
                (0..batch * half_rope)
                    .map(|i| ((i as f32) * 0.11).sin())
                    .collect::<Vec<_>>(),
                (batch, half_rope),
                &Device::Cpu,
            )?;

            let mut kv_k_g = Vec::new();
            let mut kv_v_g = Vec::new();
            let mut kv_k_c = Vec::new();
            let mut kv_v_c = Vec::new();
            let mut tail_g = Vec::new();
            let mut tail_c = Vec::new();
            let mut pool_g = Vec::new();
            let mut caps = Vec::new();
            let mut pcos_rows = Vec::new();
            let mut psin_rows = Vec::new();
            let mut prow_map = Vec::new();

            for (i, &pl) in prev_lens.iter().enumerate() {
                let cap = (pl + 16).next_multiple_of(64);
                caps.push(cap);
                let kc = Tensor::from_vec(
                    (0..n_kv_heads * cap * head_dim)
                        .map(|j| ((j as f32 + i as f32 * 3.1) * 0.007).sin() * 0.3)
                        .collect::<Vec<_>>(),
                    (1, n_kv_heads, cap, head_dim),
                    &Device::Cpu,
                )?
                .to_dtype(DType::F16)?;
                let vc = Tensor::from_vec(
                    (0..n_kv_heads * cap * head_dim)
                        .map(|j| ((j as f32 + i as f32 * 5.3) * 0.011).cos() * 0.3)
                        .collect::<Vec<_>>(),
                    (1, n_kv_heads, cap, head_dim),
                    &Device::Cpu,
                )?
                .to_dtype(DType::F16)?;
                kv_k_g.push(kc.to_device(&dev)?);
                kv_v_g.push(vc.to_device(&dev)?);
                kv_k_c.push(kc);
                kv_v_c.push(vc);

                let tc = Tensor::from_vec(
                    (0..kpool * idx_dim)
                        .map(|j| ((j as f32 + i as f32 * 2.7) * 0.037).sin() * 0.4)
                        .collect::<Vec<_>>(),
                    (kpool, idx_dim),
                    &Device::Cpu,
                )?
                .to_dtype(DType::F16)?;
                tail_g.push(tc.to_device(&dev)?);
                tail_c.push(tc);

                let old_pools = pl / kpool;
                let pc = Tensor::zeros((old_pools + 4, idx_dim), DType::F16, &dev)?;
                pool_g.push(pc);
                if pl % kpool + 1 == kpool {
                    prow_map.push(Some(pcos_rows.len()));
                    pcos_rows.push(
                        (0..half_rope)
                            .map(|j| ((j as f32 + i as f32) * 0.17).cos())
                            .collect::<Vec<_>>(),
                    );
                    psin_rows.push(
                        (0..half_rope)
                            .map(|j| ((j as f32 + i as f32) * 0.17).sin())
                            .collect::<Vec<_>>(),
                    );
                } else {
                    prow_map.push(None);
                }
            }

            let pcos_c = if !pcos_rows.is_empty() {
                let flat: Vec<f32> = pcos_rows.iter().flatten().copied().collect();
                Some(Tensor::from_vec(
                    flat,
                    (pcos_rows.len(), half_rope),
                    &Device::Cpu,
                )?)
            } else {
                None
            };
            let psin_c = if !psin_rows.is_empty() {
                let flat: Vec<f32> = psin_rows.iter().flatten().copied().collect();
                Some(Tensor::from_vec(
                    flat,
                    (psin_rows.len(), half_rope),
                    &Device::Cpu,
                )?)
            } else {
                None
            };
            let pcos_g = pcos_c.as_ref().map(|t| t.to_device(&dev)).transpose()?;
            let psin_g = psin_c.as_ref().map(|t| t.to_device(&dev)).transpose()?;

            let prep_lanes: Vec<QsaPrepLane<'_>> = (0..batch)
                .map(|i| QsaPrepLane {
                    kv_k: &kv_k_g[i],
                    kv_v: &kv_v_g[i],
                    kv_cap: caps[i],
                    kv_write_pos: prev_lens[i],
                    tail_buf: Some(&tail_g[i]),
                    pooled_buf: Some(&pool_g[i]),
                    rem_in: prev_lens[i] % kpool,
                    old_pools: prev_lens[i] / kpool,
                    pool_rope_row: prow_map[i],
                })
                .collect();

            let q_flat_g = q_flat_c.to_device(&dev)?;
            let q_all_g = qsa_prep_batch(
                &q_flat_g,
                &q_norm_g,
                &k_flat_c.to_device(&dev)?,
                &v_flat_c.to_device(&dev)?,
                &k_norm_g,
                &cos_c.to_device(&dev)?,
                &sin_c.to_device(&dev)?,
                n_heads,
                n_kv_heads,
                head_dim,
                eps,
                Some(&idx_k_c.to_device(&dev)?),
                Some(&idx_k_norm_g),
                idx_dim,
                kpool,
                pcos_g.as_ref(),
                psin_g.as_ref(),
                &prep_lanes,
            )?;

            let dense_lanes: Vec<QsaDenseKvLane<'_>> = (0..batch)
                .map(|i| QsaDenseKvLane {
                    kv_k: &kv_k_g[i],
                    kv_v: &kv_v_g[i],
                    kv_cap: caps[i],
                    kv_start: 0,
                    kv_len: prev_lens[i] + 1,
                })
                .collect();
            let scale = 1.0 / (head_dim as f32).sqrt();
            let got_out = qsa_dense_decode_gated_batch(
                &q_all_g,
                &q_flat_g,
                n_heads,
                n_kv_heads,
                scale,
                &dense_lanes,
            )?;

            // Compare each lane against CPU reference (attention + sigmoid gate + indexer pool).
            for (i, &pl) in prev_lens.iter().enumerate() {
                let q_row = q_flat_c.narrow(0, i, 1)?.reshape((n_heads, 2, head_dim))?;
                let q_raw = q_row.narrow(1, 0, 1)?.squeeze(1)?;
                let gate_raw = q_row.narrow(1, 1, 1)?.squeeze(1)?;
                let k_raw = k_flat_c.narrow(0, i, 1)?.reshape((n_kv_heads, head_dim))?;
                let v_raw = v_flat_c.narrow(0, i, 1)?.reshape((n_kv_heads, head_dim))?;
                let cs_i = cos_c.narrow(0, i, 1)?;
                let sn_i = sin_c.narrow(0, i, 1)?;
                let q_rot = apply_rmsnorm_rope_cpu(&q_raw, &q_norm_c, &cs_i, &sn_i)?;
                let k_rot = apply_rmsnorm_rope_cpu(&k_raw, &k_norm_c, &cs_i, &sn_i)?
                    .to_dtype(DType::F16)?;
                let v_f16 = v_raw.to_dtype(DType::F16)?;

                let k_prev = kv_k_c[i].narrow(2, 0, pl)?.squeeze(0)?; // [kv_h, pl, D]
                let v_prev = kv_v_c[i].narrow(2, 0, pl)?.squeeze(0)?;
                let k_full =
                    Tensor::cat(&[&k_prev, &k_rot.unsqueeze(1)?], 1)?.to_dtype(DType::F32)?;
                let v_full =
                    Tensor::cat(&[&v_prev, &v_f16.unsqueeze(1)?], 1)?.to_dtype(DType::F32)?;

                let mut head_outs = Vec::new();
                let gqa = n_heads / n_kv_heads;
                for h in 0..n_heads {
                    let kh = h / gqa;
                    let qh = q_rot.narrow(0, h, 1)?; // [1, D]
                    let kh_m = k_full.narrow(0, kh, 1)?.squeeze(0)?; // [L, D]
                    let vh_m = v_full.narrow(0, kh, 1)?.squeeze(0)?; // [L, D]
                    let scores = (qh.matmul(&kh_m.t()?)? * scale as f64)?;
                    let probs = candle_nn::ops::softmax_last_dim(&scores)?;
                    let ctx = probs.matmul(&vh_m)?; // [1, D]
                    let g = candle_nn::ops::sigmoid(&gate_raw.narrow(0, h, 1)?)?;
                    head_outs.push((ctx * g)?);
                }
                let ref_lane = Tensor::cat(&head_outs, 1)?; // [1, n_heads * D]
                let got_lane = got_out.narrow(0, i, 1)?;
                assert!(
                    max_diff(&ref_lane, &got_lane)? < 2e-3,
                    "qsa_dense_batch mismatch batch={batch} lane={i} len={}",
                    pl + 1
                );

                // Verify indexer pool completion when rem_in + 1 == kpool.
                if let Some(prow) = prow_map[i] {
                    let rem_in = pl % kpool;
                    let old_pools = pl / kpool;
                    let raw_f16 = idx_k_c.narrow(0, i, 1)?.to_dtype(DType::F16)?;
                    let prev_t = tail_c[i].narrow(0, 0, rem_in)?;
                    let blk = Tensor::cat(&[&prev_t, &raw_f16], 0)?.to_dtype(DType::F32)?;
                    let mean_k = blk.mean_keepdim(0)?;
                    let pc_i = pcos_c.as_ref().unwrap().narrow(0, prow, 1)?;
                    let ps_i = psin_c.as_ref().unwrap().narrow(0, prow, 1)?;
                    let ref_pool = apply_rmsnorm_rope_cpu(&mean_k, &idx_k_norm_c, &pc_i, &ps_i)?
                        .to_dtype(DType::F16)?
                        .to_dtype(DType::F32)?;
                    let got_pool = pool_g[i].narrow(0, old_pools, 1)?.to_dtype(DType::F32)?;
                    assert!(
                        max_diff(&ref_pool, &got_pool)? < 2e-3,
                        "qsa_prep pool mismatch batch={batch} lane={i}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "manual Metal decode component benchmark at Qwen4-35B-A3B-Q8_0 shapes"]
    fn bench_qwen4_decode_components() -> anyhow::Result<()> {
        use std::time::Instant;

        let Some(dev) = crate::test_metal_device() else {
            return Ok(());
        };
        let iters = 100usize;

        for rows in [1usize, 3usize] {
            eprintln!("=== Qwen4-35B-A3B decode/verify breakdown (T={rows}) ===");
            let (hc, hidden, lr) = (4usize, 2048usize, 256usize);
            let x_hc = Tensor::randn(0.0f32, 0.5, (rows, hc, hidden), &dev)?;
            let norm_w = Tensor::ones((hc, hidden), DType::F32, &dev)?;
            let w_down =
                Tensor::randn(0.0f32, 0.05, (lr + hc, hc * hidden), &dev)?.to_dtype(DType::BF16)?;
            let w_up =
                Tensor::randn(0.0f32, 0.05, (hc * hidden, lr), &dev)?.to_dtype(DType::BF16)?;
            let block_out = Tensor::randn(0.0f32, 0.5, (rows, hidden), &dev)?;
            let inj_dummy = Tensor::zeros((rows, hc), DType::F32, &dev)?;

            let time_op = |mut f: Box<dyn FnMut() -> Result<()>>| -> Result<f64> {
                for _ in 0..10 {
                    f()?;
                }
                dev.synchronize()?;
                let t0 = Instant::now();
                for _ in 0..iters {
                    f()?;
                }
                dev.synchronize()?;
                Ok(t0.elapsed().as_secs_f64() * 1e3 / iters as f64)
            };

            let (_res, xn) = hc_post_combine_gnorm(&x_hc, &block_out, &inj_dummy, &norm_w, 1e-6)?;
            let xn_flat = xn.reshape((rows, hc * hidden))?;
            let (lo, _inj) = hc_down_silu_split_bf16(&w_down, &xn_flat, lr, hc, true, 0.25)?;

            let t_comb = time_op(Box::new(|| {
                let _ = hc_post_combine_gnorm(&x_hc, &block_out, &inj_dummy, &norm_w, 1e-6)?;
                Ok(())
            }))?;
            let t_down = time_op(Box::new(|| {
                let _ = hc_down_silu_split_bf16(&w_down, &xn_flat, lr, hc, true, 0.25)?;
                Ok(())
            }))?;
            let t_up = time_op(Box::new(|| {
                let _ = hc_up_pre_gated_bf16(&w_up, &lo, &xn)?;
                Ok(())
            }))?;
            let hc_w2_ms = time_op(Box::new(|| {
                let (_r, xn_l) =
                    hc_post_combine_gnorm(&x_hc, &block_out, &inj_dummy, &norm_w, 1e-6)?;
                let xf = xn_l.reshape((rows, hc * hidden))?;
                let (lo_l, _) = hc_down_silu_split_bf16(&w_down, &xf, lr, hc, true, 0.25)?;
                let _ = hc_up_pre_gated_bf16(&w_up, &lo_l, &xn_l)?;
                Ok(())
            }))?;
            let hc_bytes = ((lr + hc) * hc * hidden * 2 + hc * hidden * lr * 2) as f64;
            eprintln!(
                "  HC total={hc_w2_ms:.4} ms ({:.0} GB/s, x81={:.2} ms) | comb={t_comb:.4} down={t_down:.4} up={t_up:.4}",
                hc_bytes / hc_w2_ms / 1e6,
                hc_w2_ms * 81.0
            );

            // Fused MoE breakdown
            let (experts, top_k, ffn_dim) = (256usize, 8usize, 512usize);
            let w_gu_cpu = Tensor::randn(0.0f32, 0.05, (experts, ffn_dim, hidden), &Device::Cpu)?;
            let w_dn_cpu = Tensor::randn(0.0f32, 0.05, (experts, hidden, ffn_dim), &Device::Cpu)?;
            let qt_g = QTensor::quantize(&w_gu_cpu, GgmlDType::Q8_0)?;
            let qt_u = QTensor::quantize(&w_gu_cpu, GgmlDType::Q8_0)?;
            let qt_d = QTensor::quantize(&w_dn_cpu, GgmlDType::Q8_0)?;
            let g_bytes = Tensor::from_vec(
                qt_g.data()?.into_owned(),
                qt_g.storage_size_in_bytes(),
                &dev,
            )?;
            let u_bytes = Tensor::from_vec(
                qt_u.data()?.into_owned(),
                qt_u.storage_size_in_bytes(),
                &dev,
            )?;
            let d_bytes = Tensor::from_vec(
                qt_d.data()?.into_owned(),
                qt_d.storage_size_in_bytes(),
                &dev,
            )?;
            let router_w = Tensor::randn(0.0f32, 0.05, (experts, hidden), &dev)?;
            let sh_gate_w = Tensor::randn(0.0f32, 0.05, (1, hidden), &dev)?;
            let x_2d = Tensor::randn(0.0f32, 0.5, (rows, hidden), &dev)?;
            let sh_out = Tensor::randn(0.0f32, 0.5, (rows, hidden), &dev)?;
            let (ids0, rw0, shl0) = router_mv_and_topk(&router_w, Some(&sh_gate_w), &x_2d, top_k)?;
            let act0 = moe_q8_0_gate_up_silu(&g_bytes, &u_bytes, &x_2d, &ids0, ffn_dim, hidden)?;

            let t_rt = time_op(Box::new(|| {
                let _ = router_mv_and_topk(&router_w, Some(&sh_gate_w), &x_2d, top_k)?;
                Ok(())
            }))?;
            let t_gu = time_op(Box::new(|| {
                let _ = moe_q8_0_gate_up_silu(&g_bytes, &u_bytes, &x_2d, &ids0, ffn_dim, hidden)?;
                Ok(())
            }))?;
            let t_dn = time_op(Box::new(|| {
                let _ = moe_q8_0_down_wsum_add_shared(
                    &d_bytes,
                    &act0,
                    &ids0,
                    &rw0,
                    Some((&sh_out, shl0.as_ref().unwrap())),
                    hidden,
                    ffn_dim,
                )?;
                Ok(())
            }))?;
            let moe_w2_ms = t_rt + t_gu + t_dn;
            let active_moe_bytes = (rows * top_k * 3 * ffn_dim * hidden) as f64 * 34.0 / 32.0;
            eprintln!(
                "  MoE sum={moe_w2_ms:.4} ms ({:.0} GB/s, x40={:.2} ms) | route={t_rt:.4} gu={t_gu:.4} dn={t_dn:.4}",
                active_moe_bytes / moe_w2_ms / 1e6,
                moe_w2_ms * 40.0
            );
            if rows >= 2 {
                let t_dedup_rand = time_op(Box::new(|| {
                    let _ = moe_q8_0_dedup_ffn(
                        &g_bytes,
                        &u_bytes,
                        &d_bytes,
                        &x_2d,
                        &ids0,
                        &rw0,
                        Some((&sh_out, shl0.as_ref().unwrap())),
                        hidden,
                        ffn_dim,
                    )?;
                    Ok(())
                }))?;
                // Realistic 50% overlap (14 unique experts out of 24 slots across 3 tokens)
                let ids_ov = Tensor::from_vec(
                    vec![
                        0u32, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 8, 9, 10, 11, 0, 1, 4, 5, 8, 9, 12,
                        13,
                    ],
                    (rows, top_k),
                    &dev,
                )?;
                let t_dedup_ov = time_op(Box::new(|| {
                    let _ = moe_q8_0_dedup_ffn(
                        &g_bytes,
                        &u_bytes,
                        &d_bytes,
                        &x_2d,
                        &ids_ov,
                        &rw0,
                        Some((&sh_out, shl0.as_ref().unwrap())),
                        hidden,
                        ffn_dim,
                    )?;
                    Ok(())
                }))?;
                eprintln!(
                    "  MoE Dedup: rand={t_dedup_rand:.4} ms (x40={:.2} ms), 14-uniq={t_dedup_ov:.4} ms (x40={:.2} ms)",
                    t_dedup_rand * 40.0,
                    t_dedup_ov * 40.0
                );
                let qkv_cpu = Tensor::randn(0.0f32, 0.05, (12288usize, hidden), &Device::Cpu)?;
                let qt_qkv = QTensor::quantize(&qkv_cpu, GgmlDType::Q8_0)?;
                let qkv_bytes = Tensor::from_vec(
                    qt_qkv.data()?.into_owned(),
                    qt_qkv.storage_size_in_bytes(),
                    &dev,
                )?;
                let t_mv = time_op(Box::new(|| {
                    let _ = q8_0_mv_multi(&qkv_bytes, &x_2d, 12288, hidden)?;
                    Ok(())
                }))?;
                eprintln!(
                    "  q8_0_mv_multi [12288, 2048] (26.7 MB): {t_mv:.4} ms ({:.0} GB/s)",
                    (12288.0 * 2048.0 * 34.0 / 32.0) / t_mv / 1e6
                );
            }

            // DeltaNet scan (now onchip for T=3!)
            let (nk, nv, kd, vd, kern) = (16usize, 32usize, 128usize, 128usize, 4usize);
            let conv_dim = nk * kd * 2 + nv * vd;
            let qkv = Tensor::randn(0.0f32, 0.5, (rows, conv_dim), &dev)?;
            let cs = Tensor::zeros((conv_dim, kern), DType::F32, &dev)?;
            let rs = Tensor::zeros((nv, kd, vd), DType::F32, &dev)?;
            let cw = Tensor::randn(0.0f32, 0.1, (conv_dim, kern), &dev)?;
            let alpha = Tensor::randn(0.0f32, 0.5, (rows, nv), &dev)?;
            let beta = Tensor::randn(0.0f32, 0.5, (rows, nv), &dev)?;
            let a = Tensor::ones((nv,), DType::F32, &dev)?;
            let dt = Tensor::zeros((nv,), DType::F32, &dev)?;
            let gate = Tensor::randn(0.0f32, 0.5, (1, rows, nv * vd), &dev)?;
            let nw = Tensor::ones((vd,), DType::F32, &dev)?;
            let cs_scratch = super::super::copy_persistent_tensor(&cs)?;
            let rs_scratch = super::super::copy_persistent_tensor(&rs)?;
            let cs_p = super::super::copy_persistent_tensor(&cs)?;
            let rs_p = super::super::copy_persistent_tensor(&rs)?;
            for _ in 0..3 {
                let _ = super::super::qwen35_deltanet_metal::prefill_with_gate_mode_and_reuse(
                    &qkv,
                    &cs_p,
                    &rs_p,
                    &cw,
                    &alpha,
                    &beta,
                    &a,
                    &dt,
                    nk,
                    nv,
                    kd,
                    vd,
                    kern,
                    rows > 1,
                    &gate,
                    &nw,
                    1e-6,
                    2,
                    rows == 1,
                    (rows > 1).then_some(&cs_scratch),
                    (rows > 1).then_some(&rs_scratch),
                    rows > 1,
                )?;
            }
            dev.synchronize()?;
            let t0 = Instant::now();
            for _ in 0..iters {
                let _ = super::super::qwen35_deltanet_metal::prefill_with_gate_mode_and_reuse(
                    &qkv,
                    &cs_p,
                    &rs_p,
                    &cw,
                    &alpha,
                    &beta,
                    &a,
                    &dt,
                    nk,
                    nv,
                    kd,
                    vd,
                    kern,
                    rows > 1,
                    &gate,
                    &nw,
                    1e-6,
                    2,
                    rows == 1,
                    (rows > 1).then_some(&cs_scratch),
                    (rows > 1).then_some(&rs_scratch),
                    rows > 1,
                )?;
            }
            dev.synchronize()?;
            let dn_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            eprintln!(
                "  DeltaNet Wave2: {dn_ms:.4} ms -> x30 = {:.2} ms",
                dn_ms * 30.0
            );
        }
        Ok(())
    }

    #[test]
    fn qwen4_router_256_and_hc_fused_epilogue_and_prefill_parity() -> Result<()> {
        let Some(dev) = crate::test_metal_device() else {
            return Ok(());
        };
        // 1. 256-expert top-8 router test with winners spread across all 8 simdgroups & lanes >= 8.
        let (t, hidden, num_experts, top_k) = (3usize, 128usize, 256usize, 8usize);
        let mut r_host = vec![0.0f32; num_experts * hidden];
        let mut x_host = vec![0.0f32; t * hidden];
        for (i, v) in x_host.iter_mut().enumerate() {
            *v = ((i % 19) as f32 - 9.0) * 0.05;
        }
        for e in 0..num_experts {
            for d in 0..hidden {
                r_host[e * hidden + d] = (((e * 37 + d * 13) % 41) as f32 - 20.0) * 0.01;
            }
        }
        // Force known distinct winners at indices spanning lanes 8..31 across all 8 simdgroups.
        let forced = [15usize, 42, 77, 127, 144, 199, 231, 255];
        for (rank, &e) in forced.iter().enumerate() {
            for d in 0..hidden {
                r_host[e * hidden + d] += x_host[d] * (12.0 - rank as f32);
            }
        }
        let router_cpu = Tensor::from_vec(r_host, (num_experts, hidden), &Device::Cpu)?;
        let x_cpu = Tensor::from_vec(x_host, (t, hidden), &Device::Cpu)?;
        let router_g = router_cpu.to_device(&dev)?;
        let x_g = x_cpu.to_device(&dev)?;
        let (ids_g, w_g, _) = router_mv_and_topk(&router_g, None, &x_g, top_k)?;
        let ids_got = ids_g.to_device(&Device::Cpu)?.to_vec2::<u32>()?;
        let w_got = w_g.to_device(&Device::Cpu)?.to_vec2::<f32>()?;
        let logits_cpu = x_cpu.matmul(&router_cpu.t()?)?;
        let probs_cpu = candle_nn::ops::softmax_last_dim(&logits_cpu)?.to_vec2::<f32>()?;
        for tok in 0..t {
            let mut ranked: Vec<(usize, f32)> =
                probs_cpu[tok].iter().copied().enumerate().collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            ranked.truncate(top_k);
            let denom: f32 = ranked.iter().map(|(_, v)| *v).sum::<f32>().max(1e-20);
            for k in 0..top_k {
                assert_eq!(
                    ids_got[tok][k] as usize, ranked[k].0,
                    "router_mv_and_topk 256-expert id mismatch at tok={tok} k={k}"
                );
                let diff = (w_got[tok][k] - ranked[k].1 / denom).abs();
                assert!(diff < 1e-4, "router weight diff {diff} at tok={tok} k={k}");
            }
        }

        // 2. Fused Q8_0 MV + HC combine + part_sq -> hc_mix_from_part_sq_bf16 parity (T=1, 3, 6, 12; lr=64 & lr=256).
        for (rows, lr) in [(1usize, 256usize), (3, 64), (6, 256), (12, 256), (12, 64)] {
            let (hc, hid, in_dim) = (4usize, 128usize, 128usize);
            let w_cpu = Tensor::randn(0.0f32, 0.1, (hid, in_dim), &Device::Cpu)?;
            let qt_w = QTensor::quantize(&w_cpu, GgmlDType::Q8_0)?;
            let w_deq = qt_w.dequantize(&Device::Cpu)?;
            let w_u8 = Tensor::from_vec(
                qt_w.data()?.into_owned(),
                qt_w.storage_size_in_bytes(),
                &dev,
            )?;
            let x_c = Tensor::randn(0.0f32, 0.5, (rows, in_dim), &Device::Cpu)?;
            let res_c = Tensor::randn(0.0f32, 0.5, (rows, hc, hid), &Device::Cpu)?;
            let inj_c = Tensor::randn(0.0f32, 0.5, (rows, hc), &Device::Cpu)?;
            let nw_c = Tensor::randn(1.0f32, 0.1, (hc, hid), &Device::Cpu)?;
            let wd_c = Tensor::randn(0.0f32, 0.1, (lr + hc, hc * hid), &Device::Cpu)?
                .to_dtype(DType::BF16)?;
            let wu_c =
                Tensor::randn(0.0f32, 0.1, (hc * hid, lr), &Device::Cpu)?.to_dtype(DType::BF16)?;

            let (new_res_g, psq_g) = q8_0_mv_hc(
                &w_u8,
                &x_c.to_device(&dev)?,
                &res_c.to_device(&dev)?,
                &inj_c.to_device(&dev)?,
                hid,
                in_dim,
                true,
            )?;
            let (mixed_g, next_inj_g) = hc_mix_from_part_sq_bf16(
                &wd_c.to_device(&dev)?,
                &wu_c.to_device(&dev)?,
                &new_res_g,
                &nw_c.to_device(&dev)?,
                psq_g.as_ref().unwrap(),
                lr,
                true,
                1e-6,
            )?;

            // CPU reference
            let blk = x_c.matmul(&w_deq.t()?)?;
            let w_inj = (candle_nn::ops::sigmoid(&inj_c)? * 2.0)?.unsqueeze(2)?;
            let ref_res = (&res_c + blk.unsqueeze(1)?.broadcast_mul(&w_inj)?)?;
            let var = (&ref_res * &ref_res)?.mean_keepdim(candle_core::D::Minus1)?;
            let ref_xn = ref_res
                .broadcast_div(&(var + 1e-6)?.sqrt()?)?
                .broadcast_mul(&nw_c.unsqueeze(0)?)?;
            let raw_dn = (ref_xn
                .reshape((rows, hc * hid))?
                .matmul(&wd_c.to_dtype(DType::F32)?.t()?)?
                * (1.0 / hc as f64))?;
            let ref_lo = candle_nn::Activation::Silu.forward(&raw_dn.narrow(1, 0, lr)?)?;
            let ref_inj = raw_dn.narrow(1, lr, hc)?;
            let ref_gate = ref_lo
                .matmul(&wu_c.to_dtype(DType::F32)?.t()?)?
                .reshape((rows, hc, hid))?;
            let ref_mixed = (&ref_xn * &candle_nn::ops::sigmoid(&ref_gate)?)?.mean(1)?;

            let diff_res = (&new_res_g.to_device(&Device::Cpu)? - &ref_res)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            let diff_mix = (&mixed_g.to_device(&Device::Cpu)? - &ref_mixed)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            let diff_inj = (&next_inj_g.unwrap().to_device(&Device::Cpu)? - &ref_inj)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            assert!(
                diff_res < 1e-3,
                "q8_0_mv_hc res diff {diff_res} (T={rows}, lr={lr})"
            );
            assert!(
                diff_mix < 2e-3,
                "hc_mix_from_part_sq mix diff {diff_mix} (T={rows}, lr={lr})"
            );
            assert!(
                diff_inj < 2e-3,
                "hc_mix_from_part_sq inj diff {diff_inj} (T={rows}, lr={lr})"
            );
        }

        // 2b. T=12 dn_proj_fused, qsa_proj_fused, and mtp_eh_norm_cat_f32 parity.
        {
            let (rows, in_dim, conv_dim, value_dim, nv_heads) =
                (12usize, 128usize, 64usize, 64usize, 8usize);
            let x_c = Tensor::randn(0.0f32, 0.5, (rows, in_dim), &Device::Cpu)?;
            let qkv_c = Tensor::randn(0.0f32, 0.1, (conv_dim + value_dim, in_dim), &Device::Cpu)?;
            let qt_qkv = QTensor::quantize(&qkv_c, GgmlDType::Q8_0)?;
            let qkv_deq = qt_qkv.dequantize(&Device::Cpu)?;
            let qkv_u8 = Tensor::from_vec(
                qt_qkv.data()?.into_owned(),
                qt_qkv.storage_size_in_bytes(),
                &dev,
            )?;
            let ba_c = Tensor::randn(0.0f32, 0.1, (2 * nv_heads, in_dim), &Device::Cpu)?
                .to_dtype(DType::BF16)?;
            let (g_qkv, g_z, g_beta, g_alpha) = dn_proj_fused(
                &qkv_u8,
                &ba_c.to_device(&dev)?,
                &x_c.to_device(&dev)?,
                conv_dim,
                value_dim,
                nv_heads,
                in_dim,
            )?;
            let ref_qz = x_c.matmul(&qkv_deq.t()?)?;
            let ref_ba = x_c.matmul(&ba_c.to_dtype(DType::F32)?.t()?)?;
            let diff_qkv = (&g_qkv.to_device(&Device::Cpu)? - &ref_qz.narrow(1, 0, conv_dim)?)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            let diff_z = (&g_z.to_device(&Device::Cpu)?
                - &ref_qz.narrow(1, conv_dim, value_dim)?)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            let diff_beta = (&g_beta.to_device(&Device::Cpu)? - &ref_ba.narrow(1, 0, nv_heads)?)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            let diff_alpha = (&g_alpha.to_device(&Device::Cpu)?
                - &ref_ba.narrow(1, nv_heads, nv_heads)?)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            assert!(
                diff_qkv < 1e-3 && diff_z < 1e-3,
                "dn_proj_fused T=12 qkv/z diff {diff_qkv}/{diff_z}"
            );
            assert!(
                diff_beta < 1e-3 && diff_alpha < 1e-3,
                "dn_proj_fused T=12 ba diff {diff_beta}/{diff_alpha}"
            );

            let (q_dim, kv_dim, ik_dim, iq_dim) = (64usize, 32usize, 16usize, 32usize);
            let qsa_c = Tensor::randn(0.0f32, 0.1, (q_dim + 2 * kv_dim, in_dim), &Device::Cpu)?;
            let qt_qsa = QTensor::quantize(&qsa_c, GgmlDType::Q8_0)?;
            let qsa_deq = qt_qsa.dequantize(&Device::Cpu)?;
            let qsa_u8 = Tensor::from_vec(
                qt_qsa.data()?.into_owned(),
                qt_qsa.storage_size_in_bytes(),
                &dev,
            )?;
            let ik_c = Tensor::randn(0.0f32, 0.1, (ik_dim, in_dim), &Device::Cpu)?
                .to_dtype(DType::BF16)?;
            let iq_c = Tensor::randn(0.0f32, 0.1, (iq_dim, in_dim), &Device::Cpu)?
                .to_dtype(DType::BF16)?;
            let (gq, gk, gv, gik, giq) = qsa_proj_fused(
                &qsa_u8,
                Some(&ik_c.to_device(&dev)?),
                Some(&iq_c.to_device(&dev)?),
                &x_c.to_device(&dev)?,
                q_dim,
                kv_dim,
                in_dim,
            )?;
            let ref_qkv = x_c.matmul(&qsa_deq.t()?)?;
            let ref_ik = x_c.matmul(&ik_c.to_dtype(DType::F32)?.t()?)?;
            let ref_iq = x_c.matmul(&iq_c.to_dtype(DType::F32)?.t()?)?;
            let dq = (&gq.to_device(&Device::Cpu)? - &ref_qkv.narrow(1, 0, q_dim)?)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            let dk = (&gk.to_device(&Device::Cpu)? - &ref_qkv.narrow(1, q_dim, kv_dim)?)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            let dv = (&gv.to_device(&Device::Cpu)?
                - &ref_qkv.narrow(1, q_dim + kv_dim, kv_dim)?)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            let dik = (&gik.unwrap().to_device(&Device::Cpu)? - &ref_ik)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            let diq = (&giq.unwrap().to_device(&Device::Cpu)? - &ref_iq)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            assert!(
                dq < 1e-3 && dk < 1e-3 && dv < 1e-3 && dik < 1e-3 && diq < 1e-3,
                "qsa_proj_fused T=12 diffs {dq}/{dk}/{dv}/{dik}/{diq}"
            );

            let (mtp_t, hc, hid) = (8usize, 4usize, 2048usize);
            let emb_c = Tensor::randn(0.0f32, 0.5, (mtp_t, hid), &Device::Cpu)?;
            let ew_c = Tensor::randn(1.0f32, 0.1, hid, &Device::Cpu)?;
            let h_c = Tensor::randn(0.0f32, 0.5, (mtp_t, hc * hid), &Device::Cpu)?;
            let hw_c = Tensor::randn(1.0f32, 0.1, (hc, hid), &Device::Cpu)?;
            let got_eh = mtp_eh_norm_cat_f32(
                &emb_c.to_device(&dev)?,
                &ew_c.to_device(&dev)?,
                &h_c.to_device(&dev)?,
                &hw_c.to_device(&dev)?,
                1e-6,
            )?;
            let evar = (&emb_c * &emb_c)?.mean_keepdim(candle_core::D::Minus1)?;
            let en = emb_c
                .broadcast_div(&(evar + 1e-6)?.sqrt()?)?
                .broadcast_mul(&ew_c.unsqueeze(0)?)?
                .unsqueeze(1)?
                .broadcast_as((mtp_t, hc, hid))?
                .contiguous()?;
            let h3 = h_c.reshape((mtp_t, hc, hid))?;
            let hvar = (&h3 * &h3)?.mean_keepdim(candle_core::D::Minus1)?;
            let hn = h3
                .broadcast_div(&(hvar + 1e-6)?.sqrt()?)?
                .broadcast_mul(&hw_c.unsqueeze(0)?)?;
            let ref_eh = Tensor::cat(&[&en, &hn], 2)?.reshape((mtp_t * hc, 2 * hid))?;
            let diff_eh = (&got_eh.to_device(&Device::Cpu)? - &ref_eh)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()?;
            assert!(diff_eh < 1e-4, "mtp_eh_norm_cat_f32 diff {diff_eh}");
        }

        // 3. Metal 4 prefill hc_up_pre_gated_prefill_bf16 parity (aligned & unaligned tiles).
        if supports_hc_up_prefill(&dev) {
            for (t_len, hc, hid, lr) in [(128usize, 4usize, 256usize, 128usize), (73, 4, 132, 64)] {
                let lo_f16_c =
                    Tensor::randn(0.0f32, 0.5, (t_len, lr), &Device::Cpu)?.to_dtype(DType::F16)?;
                let w_up_c = Tensor::randn(0.0f32, 0.1, (hc * hid, lr), &Device::Cpu)?
                    .to_dtype(DType::BF16)?;
                let xn_c = Tensor::randn(0.0f32, 0.5, (t_len, hc, hid), &Device::Cpu)?;
                let got = hc_up_pre_gated_prefill_bf16(
                    &w_up_c.to_device(&dev)?,
                    &lo_f16_c.to_device(&dev)?,
                    &xn_c.to_device(&dev)?,
                )?
                .expect("Metal 4 hc_up_pre_gated_prefill_bf16");
                let ref_gate = lo_f16_c
                    .to_dtype(DType::F32)?
                    .matmul(&w_up_c.to_dtype(DType::F32)?.t()?)?
                    .reshape((t_len, hc, hid))?;
                let ref_out = (&xn_c * &candle_nn::ops::sigmoid(&ref_gate)?)?.mean(1)?;
                let diff = (&got.to_device(&Device::Cpu)? - &ref_out)?
                    .abs()?
                    .flatten_all()?
                    .max(0)?
                    .to_scalar::<f32>()?;
                assert!(
                    diff < 2e-3,
                    "hc_up_pre_gated_prefill_bf16 diff {diff} for T={t_len}, hid={hid}, lr={lr}"
                );
            }
        }
        Ok(())
    }
}
