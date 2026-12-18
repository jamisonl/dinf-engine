//! Inkling 2 prompt attention on Metal 4 tensor operations.
//!
//! This is `flash_attention_metal.rs`'s two-pass tile kernel (32 queries by
//! 32 keys, scores recomputed in the second pass) with Inkling's additions:
//! every score gains the per-query, per-head bias for its key's distance,
//! read from a table whose last bias column covers every distance past the
//! relative extent, and a per-query sink logit with a zero value seeds the
//! first split's softmax maximum and sum. Positions are relative to the
//! first cached key, so a trimmed sliding-window cache works unchanged.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use candle_core::backend::BackendStorage;
use candle_core::metal_backend::DeviceId;
use candle_core::{
    CpuStorage, CustomOp3, DType, Layout, MetalStorage, Result, Shape, Storage, Tensor,
};
use candle_metal_kernels::metal::{ComputePipeline, Library};
use objc2_metal::{MTLCompileOptions, MTLLanguageVersion};

const INKLING_FLASH_MSL: &str = r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

struct InklingFlashParams {
    uint q_seq;
    uint kv_seq;
    uint q_offset;
    uint window;
    uint gqa;
    uint q_head;
    uint q_row;
    uint k_head;
    uint k_row;
    uint v_head;
    uint v_row;
    uint heads;
    uint splits;
    uint extent;
    uint bias_stride;
};

constant constexpr int IBQ = 32;
constant constexpr int IBK = 32;
constant constexpr int IKC = 64;
constant constexpr int IPARTS = 8;
constant constexpr int ICOLS = IBK / IPARTS;
constant constexpr float IMASKED = -1.0e30f;

#define INKLING_SCORES(kb)                                                      \
    {                                                                           \
        for (ushort i = 0; i < scores.get_capacity(); ++i) {                    \
            scores[i] = 0.0f;                                                   \
        }                                                                       \
        for (int kc = 0; kc < D; kc += IKC) {                                   \
            auto q_slice = q_t.slice(kc, q_start);                              \
            auto k_slice = k_t.slice(kc, (kb));                                 \
            qk.run(q_slice, k_slice, scores);                                   \
        }                                                                       \
        scores.store(s_t);                                                      \
        threadgroup_barrier(mem_flags::mem_threadgroup);                        \
    }

template <int D, typename BiasT>
kernel void inkling_flash_attention(
    device half *q [[buffer(0)]],
    device half *k [[buffer(1)]],
    device half *v [[buffer(2)]],
    device float *o [[buffer(3)]],
    constant InklingFlashParams &p [[buffer(4)]],
    device float2 *row_stats [[buffer(5)]],
    device const BiasT *bias [[buffer(6)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_data[IBQ * IBK];
    threadgroup half p_data[IBQ * IBK];
    threadgroup float row_alpha[IBQ];
    threadgroup uint any_rescale[2];

    const int rows = int(p.q_seq);
    const uint gqa_idx = group.x % p.gqa;
    const uint tile_split = group.x / p.gqa;
    const int q_start = int(tile_split / p.splits) * IBQ;
    const uint split = tile_split % p.splits;
    const uint kv_head = group.y;
    const uint head = kv_head * p.gqa + gqa_idx;
    const ulong first_row = ulong(head) * p.q_seq;
    device half *qh = q + ulong(head) * p.q_head;
    device half *kh = k + ulong(kv_head) * p.k_head;
    device half *vh = v + ulong(kv_head) * p.v_head;
    device float *oh = o + (first_row * p.splits + split) * D;

    auto q_t = tensor(qh, dextents<int32_t, 2>(D, rows), array<int, 2>({1, int(p.q_row)}));
    auto k_t = tensor(kh, dextents<int32_t, 2>(D, int(p.kv_seq)), array<int, 2>({1, int(p.k_row)}));
    auto v_t = tensor(vh, dextents<int32_t, 2>(D, int(p.kv_seq)), array<int, 2>({1, int(p.v_row)}));
    auto s_t = tensor(s_data, dextents<int32_t, 2>(IBK, IBQ));
    auto p_t = tensor(p_data, dextents<int32_t, 2>(IBK, IBQ));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            IBQ, IBK, IKC, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<8>> qk;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            IBQ, D, IBK, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<8>> pv;
    auto scores = qk.template get_destination_cooperative_tensor<decltype(q_t), decltype(k_t), float>();
    auto output = pv.template get_destination_cooperative_tensor<decltype(p_t), decltype(v_t), float>();
    for (ushort i = 0; i < output.get_capacity(); ++i) {
        output[i] = 0.0f;
    }

    const int row = tid / IPARTS;
    const int part = tid % IPARTS;
    const int query = q_start + row;
    const bool row_valid = query < rows;
    const int position = int(p.q_offset) + query;
    device const BiasT *row_bias =
        bias + (ulong(min(query, rows - 1)) * p.heads + head) * p.bias_stride;
    const int extent = int(p.extent);

    const int last_row = min(q_start + IBQ, rows) - 1;
    const int first_position = int(p.q_offset) + q_start;
    const int last_position = int(p.q_offset) + last_row;
    int tile_begin = 0;
    if (p.window != 0) {
        tile_begin = max(0, first_position - int(p.window) + 1) / IBK * IBK;
    }
    const int tile_end = min(int(p.kv_seq), last_position + 1);
    const int blocks = max(0, tile_end - tile_begin + IBK - 1) / IBK;
    const int per_split = (blocks + int(p.splits) - 1) / int(p.splits);
    const int kb_begin = tile_begin + int(split) * per_split * IBK;
    const int kb_end = min(tile_end, kb_begin + per_split * IBK);

    // The sink joins the first split as a logit whose value is zero.
    float row_max = IMASKED;
    float row_sum = 0.0f;
    if (split == 0 && row_valid) {
        row_max = float(row_bias[extent + 1]);
        row_sum = 1.0f;
    }
    if (tid == 0) {
        any_rescale[0] = 0u;
        any_rescale[1] = 0u;
    }
    for (int kb = kb_begin, rbuf = 0; kb < kb_end; kb += IBK, rbuf ^= 1) {
        INKLING_SCORES(kb);
        float values[ICOLS];
        bool valid[ICOLS];
        float block_max = IMASKED;
        for (int c = 0; c < ICOLS; ++c) {
            const int col = part * ICOLS + c;
            const int key = kb + col;
            valid[c] = row_valid && key < int(p.kv_seq) && key <= position
                && (p.window == 0 || key + int(p.window) > position);
            values[c] = valid[c]
                ? s_data[row * IBK + col] + float(row_bias[min(position - key, extent)])
                : IMASKED;
            block_max = max(block_max, values[c]);
        }
        for (ushort offset = 1; offset < IPARTS; offset <<= 1) {
            block_max = max(block_max, simd_shuffle_xor(block_max, offset));
        }
        const float new_max = max(row_max, block_max);
        const float alpha = row_sum > 0.0f ? exp(row_max - new_max) : 0.0f;
        if (part == 0) {
            row_alpha[row] = alpha;
            if (alpha != 1.0f) {
                any_rescale[rbuf] = 1u;
            }
        }
        if (tid == 0) {
            any_rescale[rbuf ^ 1] = 0u;
        }
        float block_sum = 0.0f;
        for (int c = 0; c < ICOLS; ++c) {
            const float probability = valid[c] ? exp(values[c] - new_max) : 0.0f;
            block_sum += probability;
            p_data[row * IBK + part * ICOLS + c] = half(probability);
        }
        for (ushort offset = 1; offset < IPARTS; offset <<= 1) {
            block_sum += simd_shuffle_xor(block_sum, offset);
        }
        row_sum = row_sum * alpha + block_sum;
        row_max = new_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (any_rescale[rbuf] != 0u) {
            for (ushort i = 0; i < output.get_capacity(); ++i) {
                if (output.is_valid_element(i)) {
                    const auto at = output.get_multidimensional_index(i);
                    output[i] *= row_alpha[int(at[1])];
                }
            }
        }
        auto v_slice = v_t.slice(0, kb);
        pv.run(p_t, v_slice, output);
    }
    const float inv_sum = row_sum > 0.0f ? 1.0f / row_sum : 0.0f;

    const int o_row_stride = int(p.splits) * D;
    auto o_t = tensor(oh, dextents<int32_t, 2>(D, rows), array<int, 2>({1, o_row_stride}));
    auto o_slice = o_t.slice(0, q_start);
    output.store(o_slice);
    if (p.splits > 1) {
        if (row_valid && part == 0) {
            row_stats[(first_row + ulong(query)) * p.splits + split] = float2(row_max, row_sum);
        }
        return;
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (row_valid) {
        device float *o_row = oh + ulong(query) * o_row_stride;
        for (int d = part; d < D; d += IPARTS) {
            o_row[d] *= inv_sum;
        }
    }
}

template [[host_name("inkling_flash_attention_128")]] kernel decltype(inkling_flash_attention<128, float>) inkling_flash_attention<128, float>;
template [[host_name("inkling_flash_attention_128_f16")]] kernel decltype(inkling_flash_attention<128, half>) inkling_flash_attention<128, half>;

kernel void inkling_flash_attention_merge(
    device const float *partials [[buffer(0)]],
    device const float2 *row_stats [[buffer(1)]],
    device float *o [[buffer(2)]],
    constant uint &elements [[buffer(3)]],
    constant uint &dim [[buffer(4)]],
    constant uint &splits [[buffer(5)]],
    uint index [[thread_position_in_grid]]) {
    if (index >= elements) {
        return;
    }
    const uint row = index / dim;
    const uint d = index % dim;
    device const float2 *stats = row_stats + ulong(row) * splits;
    float row_max = IMASKED;
    for (uint s = 0; s < splits; ++s) {
        row_max = max(row_max, stats[s].x);
    }
    float sum = 0.0f;
    float value = 0.0f;
    device const float *partial = partials + ulong(row) * splits * dim + d;
    for (uint s = 0; s < splits; ++s) {
        const float weight = stats[s].y > 0.0f ? exp(stats[s].x - row_max) : 0.0f;
        sum += weight * stats[s].y;
        value += weight * partial[ulong(s) * dim];
    }
    o[index] = sum > 0.0f ? value / sum : 0.0f;
}

struct InklingFlashRelParams {
    uint q_seq;
    uint kv_seq;
    uint q_offset;
    uint window;
    uint gqa;
    uint q_head;
    uint q_row;
    uint k_head;
    uint k_row;
    uint v_head;
    uint v_row;
    uint heads;
    uint splits;
    uint extent;
    uint far_zero;
    uint gate_stride;
};

// FlashAttention with on-the-fly relative bias (rel[q, h, R] . basis_t[dist, R])
// and fused sigmoid(gate) + transpose to [q_seq, heads * D] OutT.
// Uses 32x64 Q/K tiles (12 KiB shared scratch), hoisted rel query vectors,
// exp2 online softmax, interior-tile fast path, and direct cooperative-tensor stores.
template <int D, int R, typename OutT, bool OUT_F16>
kernel void inkling_flash_attention_rel(
    device half *q [[buffer(0)]],
    device half *k [[buffer(1)]],
    device half *v [[buffer(2)]],
    device float *partials [[buffer(3)]],
    constant InklingFlashRelParams &p [[buffer(4)]],
    device float2 *row_stats [[buffer(5)]],
    device const half *rel [[buffer(6)]],
    device const float *sinks [[buffer(7)]],
    device const half *basis_t [[buffer(8)]],
    device const float *gate [[buffer(9)]],
    device OutT *out_gated [[buffer(10)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int REL_IBK = 64;
    constexpr int REL_ICOLS = REL_IBK / IPARTS;
    threadgroup float s_data[IBQ * REL_IBK];
    threadgroup half p_data[IBQ * REL_IBK];
    threadgroup float row_alpha[IBQ];
    threadgroup uint any_rescale[2];

    const int rows = int(p.q_seq);
    const uint gqa_idx = group.x % p.gqa;
    const uint tile_split = group.x / p.gqa;
    const int q_start = int(tile_split / p.splits) * IBQ;
    const uint split = tile_split % p.splits;
    const uint kv_head = group.y;
    const uint head = kv_head * p.gqa + gqa_idx;
    const ulong first_row = ulong(head) * p.q_seq;
    device half *qh = q + ulong(head) * p.q_head;
    device half *kh = k + ulong(kv_head) * p.k_head;
    device half *vh = v + ulong(kv_head) * p.v_head;

    auto q_t = tensor(qh, dextents<int32_t, 2>(D, rows), array<int, 2>({1, int(p.q_row)}));
    auto k_t = tensor(kh, dextents<int32_t, 2>(D, int(p.kv_seq)), array<int, 2>({1, int(p.k_row)}));
    auto v_t = tensor(vh, dextents<int32_t, 2>(D, int(p.kv_seq)), array<int, 2>({1, int(p.v_row)}));
    auto s_t = tensor(s_data, dextents<int32_t, 2>(REL_IBK, IBQ));
    auto p_t = tensor(p_data, dextents<int32_t, 2>(REL_IBK, IBQ));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            IBQ, REL_IBK, D, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<8>> qk;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            IBQ, D, REL_IBK, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<8>> pv;
    auto scores = qk.template get_destination_cooperative_tensor<decltype(q_t), decltype(k_t), float>();
    auto output = pv.template get_destination_cooperative_tensor<decltype(p_t), decltype(v_t), float>();
    for (ushort i = 0; i < output.get_capacity(); ++i) {
        output[i] = 0.0f;
    }

    const int row = tid / IPARTS;
    const int part = tid % IPARTS;
    const int query = q_start + row;
    const bool row_valid = query < rows;
    const int position = int(p.q_offset) + query;
    const int extent = int(p.extent);

    if (tid == 0) {
        any_rescale[0] = 0u;
        any_rescale[1] = 0u;
    }

    half4 rq[R / 4];
    if (row_valid) {
        device const half *rptr = rel + (ulong(query) * p.heads + head) * R;
        #pragma unroll
        for (int i = 0; i < R / 4; ++i) {
            rq[i] = *(device const half4 *)(rptr + i * 4);
        }
    }

    const int last_row = min(q_start + IBQ, rows) - 1;
    const int first_position = int(p.q_offset) + q_start;
    const int last_position = int(p.q_offset) + last_row;
    int tile_begin = 0;
    if (p.window != 0) {
        tile_begin = max(0, first_position - int(p.window) + 1) / REL_IBK * REL_IBK;
    }
    const int tile_end = min(int(p.kv_seq), last_position + 1);
    const int blocks = max(0, tile_end - tile_begin + REL_IBK - 1) / REL_IBK;
    const int per_split = (blocks + int(p.splits) - 1) / int(p.splits);
    const int kb_begin = tile_begin + int(split) * per_split * REL_IBK;
    const int kb_end = min(tile_end, kb_begin + per_split * REL_IBK);

    float row_max = IMASKED;
    float row_sum = 0.0f;
    if (split == 0 && row_valid) {
        row_max = sinks[ulong(query) * p.heads + head] * M_LOG2E_F;
        row_sum = 1.0f;
    }
    auto q_slice = q_t.slice(0, q_start);
    for (int kb = kb_begin, rbuf = 0; kb < kb_end; kb += REL_IBK, rbuf ^= 1) {
        for (ushort i = 0; i < scores.get_capacity(); ++i) {
            scores[i] = 0.0f;
        }
        auto k_slice = k_t.slice(0, kb);
        qk.run(q_slice, k_slice, scores);
        scores.store(s_t);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float values[REL_ICOLS];
        bool valid[REL_ICOLS];
        float block_max = IMASKED;
        const bool tile_has_near =
            (p.far_zero == 0u) || (max(0, first_position - (kb + REL_IBK - 1)) < extent);
        const bool tile_all_valid = (q_start + IBQ <= rows)
            && (kb + REL_IBK <= int(p.kv_seq))
            && (kb + REL_IBK - 1 <= first_position)
            && (p.window == 0 || (last_position - kb) < int(p.window));
        if (tile_all_valid && !tile_has_near) {
            threadgroup const float *srow = s_data + row * REL_IBK + part * REL_ICOLS;
            #pragma unroll
            for (int c = 0; c < REL_ICOLS; ++c) {
                valid[c] = true;
                values[c] = srow[c] * M_LOG2E_F;
                block_max = max(block_max, values[c]);
            }
        } else {
            threadgroup const float *srow = s_data + row * REL_IBK + part * REL_ICOLS;
            #pragma unroll
            for (int c = 0; c < REL_ICOLS; ++c) {
                const int col = part * REL_ICOLS + c;
                const int key = kb + col;
                valid[c] = tile_all_valid || (row_valid && key < int(p.kv_seq) && key <= position
                    && (p.window == 0 || key + int(p.window) > position));
                float bval = 0.0f;
                if (valid[c] && tile_has_near) {
                    const int dist = position - key;
                    if (p.far_zero == 0u || dist < extent) {
                        if constexpr (R == 16) {
                            const ulong boff = ulong(min(dist, extent)) * 16;
                            const uint4 b0 = *(device const uint4 *)(basis_t + boff);
                            const uint4 b1 = *(device const uint4 *)(basis_t + boff + 8);
                            const half acc = dot(rq[0], as_type<half4>(b0.xy))
                                           + dot(rq[1], as_type<half4>(b0.zw))
                                           + dot(rq[2], as_type<half4>(b1.xy))
                                           + dot(rq[3], as_type<half4>(b1.zw));
                            bval = float(acc);
                        } else {
                            device const half4 *bc =
                                (device const half4 *)(basis_t + ulong(min(dist, extent)) * R);
                            half acc = dot(rq[0], bc[0]);
                            #pragma unroll
                            for (int i = 1; i < R / 4; ++i) {
                                acc += dot(rq[i], bc[i]);
                            }
                            bval = float(acc);
                        }
                    }
                }
                values[c] = valid[c] ? (srow[c] + bval) * M_LOG2E_F : IMASKED;
                block_max = max(block_max, values[c]);
            }
        }
        for (ushort offset = 1; offset < IPARTS; offset <<= 1) {
            block_max = max(block_max, simd_shuffle_xor(block_max, offset));
        }
        const float new_max = max(row_max, block_max);
        const float alpha = row_sum > 0.0f ? exp2(row_max - new_max) : 0.0f;
        if (part == 0) {
            row_alpha[row] = alpha;
            if (alpha != 1.0f) {
                any_rescale[rbuf] = 1u;
            }
        }
        if (tid == 0) {
            any_rescale[rbuf ^ 1] = 0u;
        }
        float block_sum = 0.0f;
        threadgroup half *prow = p_data + row * REL_IBK + part * REL_ICOLS;
        if (tile_all_valid) {
            #pragma unroll
            for (int c = 0; c < REL_ICOLS; ++c) {
                const float probability = exp2(values[c] - new_max);
                block_sum += probability;
                prow[c] = half(probability);
            }
        } else {
            #pragma unroll
            for (int c = 0; c < REL_ICOLS; ++c) {
                const float probability = valid[c] ? exp2(values[c] - new_max) : 0.0f;
                block_sum += probability;
                prow[c] = half(probability);
            }
        }
        for (ushort offset = 1; offset < IPARTS; offset <<= 1) {
            block_sum += simd_shuffle_xor(block_sum, offset);
        }
        row_sum = row_sum * alpha + block_sum;
        row_max = new_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (any_rescale[rbuf] != 0u) {
            for (ushort i = 0; i < output.get_capacity(); ++i) {
                if (output.is_valid_element(i)) {
                    const auto at = output.get_multidimensional_index(i);
                    output[i] *= row_alpha[int(at[1])];
                }
            }
        }
        auto v_slice = v_t.slice(0, kb);
        pv.run(p_t, v_slice, output);
    }

    if (p.splits > 1) {
        const int o_row_stride = int(p.splits) * D;
        device float *oh = partials + (first_row * p.splits + split) * D;
        auto o_t = tensor(oh, dextents<int32_t, 2>(D, rows), array<int, 2>({1, o_row_stride}));
        output.store(o_t.slice(0, q_start));
        if (row_valid && part == 0) {
            row_stats[(first_row + ulong(query)) * p.splits + split] =
                float2(row_sum > 0.0f ? (row_max * M_LN2_F) : IMASKED, row_sum);
        }
        return;
    }

    const float inv_sum = row_sum > 0.0f ? 1.0f / row_sum : 0.0f;
    if (part == 0) {
        row_alpha[row] = inv_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto out_t = tensor(
        out_gated,
        dextents<int32_t, 2>(int(p.heads) * D, rows),
        array<int, 2>({1, int(p.heads) * D}));
    if constexpr (!OUT_F16) {
        for (ushort i = 0; i < output.get_capacity(); ++i) {
            if (output.is_valid_element(i)) {
                const auto at = output.get_multidimensional_index(i);
                const int r = int(at[1]);
                const int d = int(at[0]);
                const int q_idx = q_start + r;
                if (q_idx < rows) {
                    const float g = gate[ulong(q_idx) * p.gate_stride + head * D + d];
                    output[i] *= row_alpha[r] / (1.0f + exp(-g));
                }
            }
        }
        output.store(out_t.slice(int(head) * D, q_start));
    } else {
        auto out_h = pv.template get_destination_cooperative_tensor<decltype(p_t), decltype(v_t), half>();
        for (ushort i = 0; i < output.get_capacity(); ++i) {
            if (output.is_valid_element(i)) {
                const auto at = output.get_multidimensional_index(i);
                const int r = int(at[1]);
                const int d = int(at[0]);
                const int q_idx = q_start + r;
                if (q_idx < rows) {
                    const float g = gate[ulong(q_idx) * p.gate_stride + head * D + d];
                    out_h[i] = half(output[i] * row_alpha[r] / (1.0f + exp(-g)));
                } else {
                    out_h[i] = 0.0h;
                }
            }
        }
        out_h.store(out_t.slice(int(head) * D, q_start));
    }
}

template [[host_name("inkling_flash_attention_rel_128_16_f16")]]
kernel decltype(inkling_flash_attention_rel<128, 16, half, true>)
inkling_flash_attention_rel<128, 16, half, true>;
template [[host_name("inkling_flash_attention_rel_128_16_f32")]]
kernel decltype(inkling_flash_attention_rel<128, 16, float, false>)
inkling_flash_attention_rel<128, 16, float, false>;
template [[host_name("inkling_flash_attention_rel_128_32_f16")]]
kernel decltype(inkling_flash_attention_rel<128, 32, half, true>)
inkling_flash_attention_rel<128, 32, half, true>;
template [[host_name("inkling_flash_attention_rel_128_32_f32")]]
kernel decltype(inkling_flash_attention_rel<128, 32, float, false>)
inkling_flash_attention_rel<128, 32, float, false>;

struct InklingFlashMergeGatedParams {
    uint q_seq;
    uint heads;
    uint dim;
    uint splits;
    uint gate_stride;
};

template <typename OutT>
kernel void inkling_flash_attention_merge_gated(
    device const float *partials [[buffer(0)]],
    device const float2 *row_stats [[buffer(1)]],
    device const float *gate [[buffer(2)]],
    device OutT *o [[buffer(3)]],
    constant InklingFlashMergeGatedParams &p [[buffer(4)]],
    uint index [[thread_position_in_grid]]) {
    const uint width = p.heads * p.dim;
    const uint total = p.q_seq * width;
    if (index >= total) {
        return;
    }
    const uint token = index / width;
    const uint col = index % width;
    const uint head = col / p.dim;
    const uint d = col % p.dim;
    const ulong row = ulong(head) * p.q_seq + token;
    device const float2 *stats = row_stats + row * p.splits;
    float row_max = IMASKED;
    for (uint s = 0; s < p.splits; ++s) {
        row_max = max(row_max, stats[s].x);
    }
    float sum = 0.0f;
    float value = 0.0f;
    device const float *partial = partials + row * p.splits * p.dim + d;
    for (uint s = 0; s < p.splits; ++s) {
        const float weight = stats[s].y > 0.0f ? exp(stats[s].x - row_max) : 0.0f;
        sum += weight * stats[s].y;
        value += weight * partial[ulong(s) * p.dim];
    }
    const float attended = sum > 0.0f ? value / sum : 0.0f;
    const float g = gate[ulong(token) * p.gate_stride + col];
    o[index] = OutT(attended / (1.0f + exp(-g)));
}

template [[host_name("inkling_flash_attention_merge_gated_f16")]]
kernel decltype(inkling_flash_attention_merge_gated<half>)
inkling_flash_attention_merge_gated<half>;
template [[host_name("inkling_flash_attention_merge_gated_f32")]]
kernel decltype(inkling_flash_attention_merge_gated<float>)
inkling_flash_attention_merge_gated<float>;
"#;

const QUERY_TILE: usize = 32;
const THREADS: usize = 256;
/// Threadgroups worth filling the GPU with before keys are split.
const TARGET_THREADGROUPS: usize = 512;
/// Fewest key blocks one split covers.
const MIN_SPLIT_BLOCKS: usize = 4;

#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    q_seq: u32,
    kv_seq: u32,
    q_offset: u32,
    window: u32,
    gqa: u32,
    q_head: u32,
    q_row: u32,
    k_head: u32,
    k_row: u32,
    v_head: u32,
    v_row: u32,
    heads: u32,
    splits: u32,
    extent: u32,
    bias_stride: u32,
}

type PipelineKey = (DeviceId, &'static str);
static LIBRARIES: OnceLock<Mutex<HashMap<DeviceId, Library>>> = OnceLock::new();
static PIPELINES: OnceLock<Mutex<HashMap<PipelineKey, ComputePipeline>>> = OnceLock::new();

fn library(device: &candle_core::MetalDevice) -> Result<Library> {
    let libraries = LIBRARIES.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(lib) = libraries.lock().unwrap().get(&device.id()) {
        return Ok(lib.clone());
    }
    let options = MTLCompileOptions::new();
    options.setLanguageVersion(MTLLanguageVersion::Version4_0);
    let lib = device
        .metal_device()
        .new_library_with_source(INKLING_FLASH_MSL, Some(&options))
        .map_err(candle_core::Error::wrap)?;
    libraries.lock().unwrap().insert(device.id(), lib.clone());
    Ok(lib)
}

fn pipeline(device: &candle_core::MetalDevice, name: &'static str) -> Result<ComputePipeline> {
    let pipelines = PIPELINES.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (device.id(), name);
    if let Some(pipeline) = pipelines.lock().unwrap().get(&key) {
        return Ok(pipeline.clone());
    }
    let function = library(device)?
        .get_function(name, None)
        .map_err(candle_core::Error::wrap)?;
    let pipeline = device
        .metal_device()
        .new_compute_pipeline_state_with_function(&function)
        .map_err(candle_core::Error::wrap)?;
    pipelines.lock().unwrap().insert(key, pipeline.clone());
    Ok(pipeline)
}

/// Compile the relative-bias prompt attention pipelines ahead of the first
/// prompt so compilation never stalls the first prefill.
pub(super) fn precompile(device: &candle_core::MetalDevice) -> Result<()> {
    if !super::indexed_moe_metal::supports_metal4_indexed_moe(device) {
        return Ok(());
    }
    for name in [
        "inkling_flash_attention_rel_128_16_f16",
        "inkling_flash_attention_rel_128_16_f32",
        "inkling_flash_attention_merge_gated_f16",
        "inkling_flash_attention_merge_gated_f32",
    ] {
        pipeline(device, name)?;
    }
    Ok(())
}

fn narrow(value: usize, what: &str) -> Result<u32> {
    u32::try_from(value).map_err(|_| {
        candle_core::Error::Msg(format!("Inkling 2 flash attention {what} exceeds u32"))
    })
}

struct InklingFlash {
    /// `[q_seq, heads, extent + 2]` F32: the bias by distance, then the sink.
    bias: Tensor,
    extent: usize,
    window: usize,
    q_offset: usize,
}

impl CustomOp3 for InklingFlash {
    fn name(&self) -> &'static str {
        "inkling2-flash-attention"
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
        candle_core::bail!("Inkling 2 flash attention is only dispatched on Metal")
    }

    fn metal_fwd(
        &self,
        q: &MetalStorage,
        ql: &Layout,
        k: &MetalStorage,
        kl: &Layout,
        v: &MetalStorage,
        vl: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let (q_seq, heads, dim) = ql.shape().dims3()?;
        let (batch, kv_heads, kv_seq, k_dim) = kl.shape().dims4()?;
        let q_stride = ql.stride();
        let k_stride = kl.stride();
        let v_stride = vl.stride();
        if [q.dtype(), k.dtype(), v.dtype()] != [DType::F16; 3]
            || batch != 1
            || kl.shape() != vl.shape()
            || dim != 128
            || k_dim != dim
            || kv_heads == 0
            || heads % kv_heads != 0
            || q_seq > kv_seq
            || q_stride[2] != 1
            || k_stride[3] != 1
            || v_stride[3] != 1
            || self.bias.dims() != [q_seq, heads, self.extent + 2]
            || (self.bias.dtype() != DType::F32 && self.bias.dtype() != DType::F16)
            || !self.bias.is_contiguous()
        {
            candle_core::bail!("Inkling 2 flash attention geometry differs")
        }
        let tiles = q_seq.div_ceil(QUERY_TILE);
        let tile_groups = tiles * heads;
        let visible = match self.window {
            0 => kv_seq,
            window => kv_seq.min(window + q_seq),
        };
        let splits = if tile_groups >= TARGET_THREADGROUPS {
            1
        } else {
            TARGET_THREADGROUPS
                .div_ceil(tile_groups)
                .min(visible.div_ceil(QUERY_TILE) / MIN_SPLIT_BLOCKS)
                .max(1)
        };
        let params = Params {
            q_seq: narrow(q_seq, "queries")?,
            kv_seq: narrow(kv_seq, "keys")?,
            q_offset: narrow(self.q_offset, "query offset")?,
            window: narrow(self.window, "window")?,
            gqa: narrow(heads / kv_heads, "group")?,
            q_head: narrow(q_stride[1], "query head stride")?,
            q_row: narrow(q_stride[0], "query row stride")?,
            k_head: narrow(k_stride[1], "key head stride")?,
            k_row: narrow(k_stride[2], "key row stride")?,
            v_head: narrow(v_stride[1], "value head stride")?,
            v_row: narrow(v_stride[2], "value row stride")?,
            heads: narrow(heads, "heads")?,
            splits: narrow(splits, "splits")?,
            extent: narrow(self.extent, "extent")?,
            bias_stride: narrow(self.extent + 2, "bias row")?,
        };
        let (bias_storage, bias_layout) = self.bias.storage_and_layout();
        let Storage::Metal(bias_storage) = &*bias_storage else {
            candle_core::bail!("Inkling 2 flash attention bias must be on Metal")
        };
        let device = q.device();
        if bias_storage.device().id() != device.id() {
            candle_core::bail!("Inkling 2 flash attention tensors are on different devices")
        }
        let elements = heads * q_seq * dim;
        let output = device
            .new_buffer_builder()
            .with_size_for(elements, DType::F32)
            .with_label("inkling2-flash-attention")
            .build()?;
        let (partials, row_stats) = if splits > 1 {
            (
                Some(
                    device
                        .new_buffer_builder()
                        .with_size_for(elements * splits, DType::F32)
                        .with_label("inkling2-flash-partials")
                        .build()?,
                ),
                Some(
                    device
                        .new_buffer_builder()
                        .with_size_for(elements / dim * splits * 2, DType::F32)
                        .with_label("inkling2-flash-row-stats")
                        .build()?,
                ),
            )
        } else {
            (None, None)
        };
        let bias_f16 = self.bias.dtype() == DType::F16;
        let attention = pipeline(
            device,
            if bias_f16 {
                "inkling_flash_attention_128_f16"
            } else {
                "inkling_flash_attention_128"
            },
        )?;
        {
            let encoder = device.command_encoder()?;
            encoder.set_label("inkling2-flash-attention");
            encoder.set_compute_pipeline_state(&attention);
            let e: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
            let half = DType::F16.size_in_bytes();
            e.set_input_buffer(0, Some(q.buffer()), ql.start_offset() * half);
            e.set_input_buffer(1, Some(k.buffer()), kl.start_offset() * half);
            e.set_input_buffer(2, Some(v.buffer()), vl.start_offset() * half);
            e.set_output_buffer(3, Some(partials.as_ref().unwrap_or(&output)), 0);
            e.set_bytes(4, &params);
            e.set_output_buffer(5, Some(row_stats.as_ref().unwrap_or(&output)), 0);
            e.set_input_buffer(
                6,
                Some(bias_storage.buffer()),
                bias_layout.start_offset() * self.bias.dtype().size_in_bytes(),
            );
            let gqa = heads / kv_heads;
            e.dispatch_thread_groups(
                objc2_metal::MTLSize {
                    width: tiles * splits * gqa,
                    height: kv_heads,
                    depth: 1,
                },
                objc2_metal::MTLSize {
                    width: THREADS,
                    height: 1,
                    depth: 1,
                },
            );
        }
        if let (Some(partials), Some(row_stats)) = (&partials, &row_stats) {
            let merge = pipeline(device, "inkling_flash_attention_merge")?;
            let encoder = device.command_encoder()?;
            encoder.set_label("inkling2-flash-attention-merge");
            encoder.set_compute_pipeline_state(&merge);
            let e: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
            e.set_input_buffer(0, Some(partials), 0);
            e.set_input_buffer(1, Some(row_stats), 0);
            e.set_output_buffer(2, Some(&output), 0);
            e.set_bytes(3, &narrow(elements, "elements")?);
            e.set_bytes(4, &narrow(dim, "head width")?);
            e.set_bytes(5, &narrow(splits, "splits")?);
            e.dispatch_thread_groups(
                objc2_metal::MTLSize {
                    width: elements.div_ceil(THREADS),
                    height: 1,
                    depth: 1,
                },
                objc2_metal::MTLSize {
                    width: THREADS,
                    height: 1,
                    depth: 1,
                },
            );
        }
        Ok((
            MetalStorage::new(output, device.clone(), elements, DType::F32),
            Shape::from((heads, q_seq, dim)),
        ))
    }
}

/// Prompt attention for `q` `[q_seq, heads, 128]` (F16, already scaled)
/// over the `[1, kv_heads, keys, 128]` F16 cache views `k` and `v`, whose
/// first key is `q_offset` positions before the first query. `bias` is
/// `[q_seq, heads, extent + 2]` F32: the bias by distance (column `extent`
/// for every longer distance) and the sink. Returns `[heads, q_seq, 128]`
/// F32, or `None` where these kernels do not run.
pub(super) fn try_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    bias: &Tensor,
    extent: usize,
    window: Option<usize>,
    q_offset: usize,
) -> anyhow::Result<Option<Tensor>> {
    let (q_seq, _, dim) = q.dims3()?;
    if dim != 128
        || q_seq < 2
        || !super::tensor_qmatmul_metal::supports_tensor_batch_attention(q.device())?
    {
        return Ok(None);
    }
    Ok(Some(q.apply_op3_no_bwd(
        k,
        v,
        &InklingFlash {
            bias: bias.contiguous()?,
            extent,
            window: window.unwrap_or(0),
            q_offset,
        },
    )?))
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RelParams {
    q_seq: u32,
    kv_seq: u32,
    q_offset: u32,
    window: u32,
    gqa: u32,
    q_head: u32,
    q_row: u32,
    k_head: u32,
    k_row: u32,
    v_head: u32,
    v_row: u32,
    heads: u32,
    splits: u32,
    extent: u32,
    far_zero: u32,
    gate_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MergeGatedParams {
    q_seq: u32,
    heads: u32,
    dim: u32,
    splits: u32,
    gate_stride: u32,
}

/// Prompt attention with on-the-fly relative bias (`rel` `[q_seq, heads, R]`
/// F16 dotted with pre-transposed `basis_t` `[extent + 1, R]` F16) and fused
/// `sigmoid(gate)` + transpose to `[q_seq, heads * 128]` (F16 if `output_f16`,
/// else F32). `gate` may be a strided row slice (`stride[1] == 1`). Set
/// `far_zero = true` when row `extent` of `basis_t` is all zeros so distant
/// tiles skip bias evaluation entirely.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_attention_rel_gated(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    rel: &Tensor,
    sinks: &Tensor,
    basis_t: &Tensor,
    gate: &Tensor,
    extent: usize,
    window: Option<usize>,
    q_offset: usize,
    far_zero: bool,
    output_f16: bool,
) -> anyhow::Result<Option<Tensor>> {
    let (q_seq, heads, dim) = q.dims3()?;
    if dim != 128
        || q_seq < 2
        || !super::tensor_qmatmul_metal::supports_tensor_batch_attention(q.device())?
    {
        return Ok(None);
    }
    let (batch, kv_heads, kv_seq, k_dim) = k.dims4()?;
    let (basis_rows, basis_cols) = basis_t.dims2()?;
    let rel_padded = rel.dim(2)?;
    let (q_storage, ql) = q.storage_and_layout();
    let (k_storage, kl) = k.storage_and_layout();
    let (v_storage, vl) = v.storage_and_layout();
    let (rel_storage, rel_l) = rel.storage_and_layout();
    let (sinks_storage, sinks_l) = sinks.storage_and_layout();
    let (basis_storage, basis_l) = basis_t.storage_and_layout();
    let (gate_storage, gate_l) = gate.storage_and_layout();
    let (
        Storage::Metal(q_s),
        Storage::Metal(k_s),
        Storage::Metal(v_s),
        Storage::Metal(rel_s),
        Storage::Metal(sinks_s),
        Storage::Metal(basis_s),
        Storage::Metal(gate_s),
    ) = (
        &*q_storage,
        &*k_storage,
        &*v_storage,
        &*rel_storage,
        &*sinks_storage,
        &*basis_storage,
        &*gate_storage,
    )
    else {
        return Ok(None);
    };
    let q_stride = ql.stride();
    let k_stride = kl.stride();
    let v_stride = vl.stride();
    let gate_stride = gate_l.stride();
    if [
        q_s.dtype(),
        k_s.dtype(),
        v_s.dtype(),
        rel_s.dtype(),
        basis_s.dtype(),
    ] != [DType::F16; 5]
        || [sinks_s.dtype(), gate_s.dtype()] != [DType::F32; 2]
        || batch != 1
        || kl.shape() != vl.shape()
        || k_dim != dim
        || kv_heads == 0
        || !heads.is_multiple_of(kv_heads)
        || q_seq > kv_seq
        || q_stride[2] != 1
        || k_stride[3] != 1
        || v_stride[3] != 1
        || rel.dims() != [q_seq, heads, rel_padded]
        || (rel_padded != 16 && rel_padded != 32)
        || basis_rows != extent + 1
        || basis_cols != rel_padded
        || sinks.dims() != [q_seq, heads]
        || gate.dims() != [q_seq, heads * dim]
        || gate_stride.len() != 2
        || gate_stride[1] != 1
        || !rel.is_contiguous()
        || !sinks.is_contiguous()
        || !basis_t.is_contiguous()
    {
        return Ok(None);
    }
    let device = q_s.device();
    let window_u = window.unwrap_or(0);
    let tiles = q_seq.div_ceil(QUERY_TILE);
    let tile_groups = tiles * heads;
    let visible = match window_u {
        0 => kv_seq,
        w => kv_seq.min(w + q_seq),
    };
    let splits = if tile_groups >= TARGET_THREADGROUPS {
        1
    } else {
        TARGET_THREADGROUPS
            .div_ceil(tile_groups)
            .min(visible.div_ceil(64) / MIN_SPLIT_BLOCKS)
            .max(1)
    };
    let params = RelParams {
        q_seq: narrow(q_seq, "queries")?,
        kv_seq: narrow(kv_seq, "keys")?,
        q_offset: narrow(q_offset, "query offset")?,
        window: narrow(window_u, "window")?,
        gqa: narrow(heads / kv_heads, "group")?,
        q_head: narrow(q_stride[1], "query head stride")?,
        q_row: narrow(q_stride[0], "query row stride")?,
        k_head: narrow(k_stride[1], "key head stride")?,
        k_row: narrow(k_stride[2], "key row stride")?,
        v_head: narrow(v_stride[1], "value head stride")?,
        v_row: narrow(v_stride[2], "value row stride")?,
        heads: narrow(heads, "heads")?,
        splits: narrow(splits, "splits")?,
        extent: narrow(extent, "extent")?,
        far_zero: u32::from(far_zero),
        gate_stride: narrow(gate_stride[0], "gate row stride")?,
    };
    let out_dtype = if output_f16 { DType::F16 } else { DType::F32 };
    let elements = q_seq * heads * dim;
    let output =
        super::inkling2_metal::alloc_scratch_buffer(device, elements * out_dtype.size_in_bytes())?;
    let (partials, row_stats) = if splits > 1 {
        (
            Some(super::inkling2_metal::alloc_scratch_buffer(
                device,
                elements * splits * DType::F32.size_in_bytes(),
            )?),
            Some(super::inkling2_metal::alloc_scratch_buffer(
                device,
                (elements / dim) * splits * 2 * DType::F32.size_in_bytes(),
            )?),
        )
    } else {
        (None, None)
    };
    let kernel_name = match (rel_padded == 16, output_f16) {
        (true, true) => "inkling_flash_attention_rel_128_16_f16",
        (true, false) => "inkling_flash_attention_rel_128_16_f32",
        (false, true) => "inkling_flash_attention_rel_128_32_f16",
        (false, false) => "inkling_flash_attention_rel_128_32_f32",
    };
    let attention = pipeline(device, kernel_name)?;
    let half = DType::F16.size_in_bytes();
    let f32b = DType::F32.size_in_bytes();
    {
        let encoder = device.command_encoder()?;
        encoder.set_label("inkling2-flash-attention-rel");
        encoder.set_compute_pipeline_state(&attention);
        let e: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        e.set_input_buffer(0, Some(q_s.buffer()), ql.start_offset() * half);
        e.set_input_buffer(1, Some(k_s.buffer()), kl.start_offset() * half);
        e.set_input_buffer(2, Some(v_s.buffer()), vl.start_offset() * half);
        if let (Some(partials), Some(row_stats)) = (&partials, &row_stats) {
            e.set_output_buffer(3, Some(partials), 0);
            e.set_output_buffer(5, Some(row_stats), 0);
            e.set_input_buffer(10, Some(q_s.buffer()), 0);
        } else {
            e.set_input_buffer(3, Some(q_s.buffer()), 0);
            e.set_input_buffer(5, Some(q_s.buffer()), 0);
            e.set_output_buffer(10, Some(&output), 0);
        }
        e.set_bytes(4, &params);
        e.set_input_buffer(6, Some(rel_s.buffer()), rel_l.start_offset() * half);
        e.set_input_buffer(7, Some(sinks_s.buffer()), sinks_l.start_offset() * f32b);
        e.set_input_buffer(8, Some(basis_s.buffer()), basis_l.start_offset() * half);
        e.set_input_buffer(9, Some(gate_s.buffer()), gate_l.start_offset() * f32b);
        let gqa = heads / kv_heads;
        e.dispatch_thread_groups(
            objc2_metal::MTLSize {
                width: tiles * splits * gqa,
                height: kv_heads,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: THREADS,
                height: 1,
                depth: 1,
            },
        );
    }
    if let (Some(partials), Some(row_stats)) = (&partials, &row_stats) {
        let merge = pipeline(
            device,
            if output_f16 {
                "inkling_flash_attention_merge_gated_f16"
            } else {
                "inkling_flash_attention_merge_gated_f32"
            },
        )?;
        let merge_params = MergeGatedParams {
            q_seq: narrow(q_seq, "queries")?,
            heads: narrow(heads, "heads")?,
            dim: narrow(dim, "head width")?,
            splits: narrow(splits, "splits")?,
            gate_stride: narrow(gate_stride[0], "gate row stride")?,
        };
        let encoder = device.command_encoder()?;
        encoder.set_label("inkling2-flash-attention-merge-gated");
        encoder.set_compute_pipeline_state(&merge);
        let e: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        e.set_input_buffer(0, Some(partials), 0);
        e.set_input_buffer(1, Some(row_stats), 0);
        e.set_input_buffer(2, Some(gate_s.buffer()), gate_l.start_offset() * f32b);
        e.set_output_buffer(3, Some(&output), 0);
        e.set_bytes(4, &merge_params);
        e.dispatch_thread_groups(
            objc2_metal::MTLSize {
                width: elements.div_ceil(THREADS),
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: THREADS,
                height: 1,
                depth: 1,
            },
        );
    }
    Ok(Some(Tensor::from((
        Storage::Metal(MetalStorage::new(
            output,
            device.clone(),
            elements,
            out_dtype,
        )),
        Shape::from((q_seq, heads * dim)),
    ))))
}
