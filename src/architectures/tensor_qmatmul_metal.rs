use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use candle_core::backend::BackendStorage;
use candle_core::metal_backend::DeviceId;
use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{
    CpuStorage, CustomOp2, CustomOp3, D, DType, Device, Layout, MetalStorage, Result, Shape, Tensor,
};
use candle_metal_kernels::metal::ComputePipeline;
use objc2_metal::{MTLCompileOptions, MTLDevice, MTLGPUFamily, MTLLanguageVersion};

// Metal 4 tensor geometry and K-quant dequantizers are adapted from llama.cpp's
// ggml Metal backend: https://github.com/ggml-org/llama.cpp
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// The exact-width verification layouts are adapted from MTPLX by Youssof
// Altoukhi (Apache-2.0): https://github.com/youssofal/mtplx
const TENSOR_QMATMUL_MSL: &str = r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)
#define QK_K 256
#define K_SCALE_SIZE 12

typedef struct {
    half d;
    uint8_t qs[16];
} block_q4_0;

typedef struct {
    half d;
    half m;
    uint8_t qh[4];
    uint8_t qs[16];
} block_q5_1;

typedef struct {
    half d;
    int8_t qs[32];
} block_q8_0;

typedef struct {
    union {
        struct { half d; half dmin; };
        half2 dm;
    };
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qs[QK_K/2];
} block_q4_K;

typedef struct {
    union {
        struct { half d; half dmin; };
        half2 dm;
    };
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qh[QK_K/8];
    uint8_t qs[QK_K/2];
} block_q5_K;

typedef struct {
    uint8_t ql[QK_K/2];
    uint8_t qh[QK_K/4];
    int8_t scales[QK_K/16];
    half d;
} block_q6_K;

void dequantize_q4_0(device const block_q4_0 *xb, short il, thread half4x4 &reg) {
    const half d = xb->d;
    FOR_UNROLL (short i = 0; i < 16; ++i) {
        const short q = il == 0 ? (xb->qs[i] & 0x0F) : (xb->qs[i] >> 4);
        reg[i / 4][i % 4] = d * half(q - 8);
    }
}

void dequantize_q5_1(device const block_q5_1 *xb, short il, thread half4x4 &reg) {
    device const uint16_t *qs = ((device const uint16_t *)xb + 4);
    const float d = xb->d;
    const float m = xb->m;
    const ushort mask = il ? 0x00F0 : 0x000F;
    const uint32_t qh = *((device const uint32_t *)xb->qh);
    const int x_mv = il ? 4 : 0;
    const int gh_mv = il ? 12 : 0;
    const int gh_bk = il ? 0 : 4;
    FOR_UNROLL (int i = 0; i < 8; ++i) {
        const uint8_t xh_0 = ((qh >> (gh_mv + 2 * i)) << gh_bk) & 0x10;
        const uint8_t xh_1 = ((qh >> (gh_mv + 2 * i + 1)) << gh_bk) & 0x10;
        const int32_t x0 = (((qs[i] & mask) >> x_mv) | xh_0);
        const int32_t x1 = ((((qs[i] >> 8) & mask) >> x_mv) | xh_1);
        reg[i / 2][2 * (i % 2)] = d * x0 + m;
        reg[i / 2][2 * (i % 2) + 1] = d * x1 + m;
    }
}

void dequantize_q8_0(device const block_q8_0 *xb, short il, thread half4x4 &reg) {
    const half d = xb->d;
    FOR_UNROLL (int i = 0; i < 16; ++i) {
        reg[i / 4][i % 4] = xb->qs[i + 16 * il] * d;
    }
}

void dequantize_q8_0_pair(
    device const block_q8_0 *xb,
    short,
    thread half4x4 &low,
    thread half4x4 &high) {
    // Q8_0 blocks are 2-byte aligned: load 4 signed bytes via packed_char4.
    const half d = xb->d;
    device const int8_t *qs = xb->qs;
    FOR_UNROLL (short j = 0; j < 4; ++j) {
        low[j] = half4(char4(*(device const packed_char4 *)(qs + 4 * j))) * d;
        high[j] = half4(char4(*(device const packed_char4 *)(qs + 16 + 4 * j))) * d;
    }
}

static inline uchar2 get_scale_min_k4(int j, int k, device const uchar *q) {
    return j < 4
        ? uchar2{uchar(q[j + k] & 63), uchar(q[j + 4 + k] & 63)}
        : uchar2{
            uchar((q[j + 4 + k] & 0xF) | ((q[j - 4 + k] & 0xC0) >> 2)),
            uchar((q[j + 4 + k] >> 4) | ((q[j + k] & 0xC0) >> 2))
        };
}

void dequantize_q4_K(device const block_q4_K *xb, short il, thread half4x4 &reg) {
    device const uchar *q = xb->qs;
    short is = (il / 4) * 2;
    q = q + (il / 4) * 32 + 16 * (il & 1);
    il = il & 3;
    const uchar2 sc = get_scale_min_k4(is, il / 2, xb->scales);
    const float d = il < 2 ? xb->d : xb->d / 16.h;
    const float min_value = xb->dmin;
    const float dl = d * sc[0];
    const float ml = min_value * sc[1];
    const ushort mask = il < 2 ? 0x0F : 0xF0;
    FOR_UNROLL (int i = 0; i < 16; ++i) {
        reg[i / 4][i % 4] = dl * (q[i] & mask) - ml;
    }
}

// Decode both 16-value halves of one Q4_K sub-block together. Verification
// and bounded prefill can share its scale and minimum calculations.
void dequantize_q4_K_pair(
    device const block_q4_K *xb,
    short il,
    thread half4x4 &low,
    thread half4x4 &high) {
    device const uchar *q = xb->qs + (il / 4) * 32;
    const short local = il & 3;
    const short is = (il / 4) * 2;
    const uchar2 sc = get_scale_min_k4(is, local / 2, xb->scales);
    const float d = local < 2 ? xb->d : xb->d / 16.h;
    const float dl = d * sc[0];
    const float ml = float(xb->dmin) * sc[1];
    // Two 16-byte loads instead of 32 byte loads; qs is 16-byte aligned.
    const uint4 packed_low = ((device const uint4 *)q)[0];
    const uint4 packed_high = ((device const uint4 *)q)[1];
    // Keep the masked high-nibble value (16 * q) so results match
    // dequantize_q4_K bit for bit, including its half-precision d / 16.
    const uint mask = local < 2 ? 0x0F : 0xF0;
    const uint4 shifts = uint4(0, 8, 16, 24);
    FOR_UNROLL (short word = 0; word < 4; ++word) {
        const uint4 lo = (uint4(packed_low[word]) >> shifts) & mask;
        const uint4 hi = (uint4(packed_high[word]) >> shifts) & mask;
        low[word] = half4(dl * float4(lo) - ml);
        high[word] = half4(dl * float4(hi) - ml);
    }
}

void dequantize_q5_K(device const block_q5_K *xb, short il, thread half4x4 &reg) {
    device const uint8_t *q = xb->qs;
    device const uint8_t *qh = xb->qh;
    short is = (il / 4) * 2;
    q = q + 32 * (il / 4) + 16 * (il & 1);
    qh = qh + 16 * (il & 1);
    const uint8_t ul = 1 << (il / 2);
    il = il & 3;
    const uchar2 sc = get_scale_min_k4(is, il / 2, xb->scales);
    const float d = il < 2 ? xb->d : xb->d / 16.f;
    const float min_value = xb->dmin;
    const float dl = d * sc[0];
    const float ml = min_value * sc[1];
    const ushort mask = il < 2 ? 0x0F : 0xF0;
    const float qh_value = il < 2 ? 16.f : 256.f;
    FOR_UNROLL (int i = 0; i < 16; ++i) {
        reg[i / 4][i % 4] = dl * ((q[i] & mask) + (qh[i] & ul ? qh_value : 0)) - ml;
    }
}

// Two consecutive 16-value Q5_K sub-blocks (il even) decoded together with
// 16-byte vector loads; block_q5_K is 176 bytes (16-byte aligned), with qh at
// +16 and qs at +48. Arithmetic matches dequantize_q5_K exactly.
void dequantize_q5_K_pair(
    device const block_q5_K *xb,
    short il,
    thread half4x4 &low,
    thread half4x4 &high) {
    device const uint4 *q = (device const uint4 *)(xb->qs + 32 * (il / 4));
    device const uint4 *qh = (device const uint4 *)xb->qh;
    const short local = il & 3;
    const short is = (il / 4) * 2;
    const uchar ul = uchar(1u << (il / 2));
    const uchar2 sc = get_scale_min_k4(is, local / 2, xb->scales);
    const float d = local < 2 ? float(xb->d) : float(xb->d) / 16.f;
    const float dl = d * sc[0];
    const float ml = float(xb->dmin) * sc[1];
    const uchar mask = local < 2 ? 0x0Fu : 0xF0u;
    const float qh_value = local < 2 ? 16.f : 256.f;
    const uint4 q_lo = q[0];
    const uint4 q_hi = q[1];
    const uint4 h_lo = qh[0];
    const uint4 h_hi = qh[1];
    FOR_UNROLL (short word = 0; word < 4; ++word) {
        const uchar4 ql_b = as_type<uchar4>(q_lo[word]);
        const uchar4 hl_b = as_type<uchar4>(h_lo[word]);
        const uchar4 qh_b = as_type<uchar4>(q_hi[word]);
        const uchar4 hh_b = as_type<uchar4>(h_hi[word]);
        const float4 lo_v = float4(ql_b & uchar4(mask))
            + select(float4(0.0f), float4(qh_value), (hl_b & uchar4(ul)) != uchar4(0));
        const float4 hi_v = float4(qh_b & uchar4(mask))
            + select(float4(0.0f), float4(qh_value), (hh_b & uchar4(ul)) != uchar4(0));
        low[word] = half4(dl * lo_v - ml);
        high[word] = half4(dl * hi_v - ml);
    }
}

void dequantize_q6_K(device const block_q6_K *xb, short il, thread half4x4 &reg) {
    const half d_all = xb->d;
    device const uint8_t *ql = xb->ql;
    device const uint8_t *qh = xb->qh;
    device const int8_t *scales = xb->scales;
    ql = ql + 64 * (il / 8) + 32 * ((il / 2) & 1) + 16 * (il & 1);
    qh = qh + 32 * (il / 8) + 16 * (il & 1);
    const float sc = scales[(il % 2) + 2 * (il / 2)];
    il = (il / 2) & 3;
    const uint16_t kmask1 = il > 1 ? (il > 2 ? 192 : 48) : (il > 0 ? 12 : 3);
    const uint16_t kmask2 = il > 1 ? 0xF0 : 0x0F;
    const float coef = il > 1 ? 1.f / 16.f : 1.f;
    const float ml = d_all * sc * 32.f;
    const float dl = d_all * sc * coef;
    FOR_UNROLL (int i = 0; i < 16; ++i) {
        const half q = il & 1
            ? ((ql[i] & kmask2) | ((qh[i] & kmask1) << 2))
            : ((ql[i] & kmask2) | ((qh[i] & kmask1) << 4));
        reg[i / 4][i % 4] = dl * q - ml;
    }
}

// Two consecutive 16-value Q6_K groups for the K32 split kernels.
// `il` is even, so both groups share one 32-byte ql and qh span and the
// bit selection; Q6_K blocks are 2-byte aligned, so load ushorts. The
// arithmetic matches dequantize_q6_K exactly.
void dequantize_q6_K_pair(
    device const block_q6_K *xb,
    short il,
    thread half4x4 &low,
    thread half4x4 &high) {
    const half d_all = xb->d;
    device const ushort *ql = (device const ushort *)(xb->ql + 64 * (il / 8) + 32 * ((il / 2) & 1));
    device const ushort *qh = (device const ushort *)(xb->qh + 32 * (il / 8));
    const float sc_low = xb->scales[2 * (il / 2)];
    const float sc_high = xb->scales[1 + 2 * (il / 2)];
    const short group = (il / 2) & 3;
    const ushort kmask1 = group > 1 ? (group > 2 ? 192 : 48) : (group > 0 ? 12 : 3);
    const ushort kmask2 = group > 1 ? 0xF0 : 0x0F;
    const ushort shift = group & 1 ? 2 : 4;
    const float coef = group > 1 ? 1.f / 16.f : 1.f;
    const float ml_low = d_all * sc_low * 32.f;
    const float dl_low = d_all * sc_low * coef;
    const float ml_high = d_all * sc_high * 32.f;
    const float dl_high = d_all * sc_high * coef;
    FOR_UNROLL (short pair = 0; pair < 16; ++pair) {
        const ushort l = ql[pair];
        const ushort h = qh[pair];
        FOR_UNROLL (short byte = 0; byte < 2; ++byte) {
            const ushort lb = (l >> (8 * byte)) & 0xFF;
            const ushort hb = (h >> (8 * byte)) & 0xFF;
            const half q = (lb & kmask2) | ((hb & kmask1) << shift);
            const short i = 2 * pair + byte;
            if (i < 16) {
                low[i / 4][i % 4] = dl_low * q - ml_low;
            } else {
                high[(i - 16) / 4][(i - 16) % 4] = dl_high * q - ml_high;
            }
        }
    }
}

// Two rows per SIMD group for scalar Q6_K. Two SIMD groups therefore emit
// four rows per threadgroup while sharing the same input working set.
kernel void dinf_scalar_q6k_r2_sg2(
    device const block_q6_K *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint &k_dim [[buffer(3)]],
    constant uint &out_dim [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd_group [[simdgroup_index_in_threadgroup]]) {
    constexpr ushort output_rows = 2;
    constexpr uchar mask1 = 0x03;
    constexpr uchar mask2 = 0x0C;
    constexpr uchar mask3 = 0x30;
    constexpr uchar mask4 = 0xC0;
    const uint blocks_per_row = k_dim / QK_K;
    const uint first_row = (group.x * 2 + simd_group) * output_rows;
    const ushort thread_pair = lane / 2;
    const ushort block_parity = lane % 2;
    const ushort input_half = thread_pair / 8;
    const ushort local = thread_pair % 8;
    const ushort local4 = 4 * local;
    const ushort scale_index = 8 * input_half + local4 / 16;
    const ushort input_offset = 128 * input_half + local4;
    const ushort low_offset = 64 * input_half + local4;
    const ushort high_offset = 32 * input_half + local4;
    float sums[output_rows] = {0.0f};
    float input_values[16];

    for (uint block_index = block_parity; block_index < blocks_per_row; block_index += 2) {
        device const float *input_block = input + block_index * QK_K + input_offset;
        FOR_UNROLL (ushort i = 0; i < 4; ++i) {
            input_values[4 * i] = input_block[i];
            input_values[4 * i + 1] = input_block[i + 32];
            input_values[4 * i + 2] = input_block[i + 64];
            input_values[4 * i + 3] = input_block[i + 96];
        }
        FOR_UNROLL (ushort row = 0; row < output_rows; ++row) {
            if (first_row + row < out_dim) {
                device const block_q6_K *weight =
                    weights + ulong(first_row + row) * ulong(blocks_per_row) + ulong(block_index);
                device const uchar *low1 = weight->ql + low_offset;
                device const uchar *low2 = low1 + 32;
                device const uchar *high = weight->qh + high_offset;
                device const int8_t *scales = weight->scales + scale_index;
                float4 dot = 0.0f;
                FOR_UNROLL (ushort i = 0; i < 4; ++i) {
                    dot[0] += input_values[4 * i]
                        * (int8_t((low1[i] & 0xF) | ((high[i] & mask1) << 4)) - 32);
                    dot[1] += input_values[4 * i + 1]
                        * (int8_t((low2[i] & 0xF) | ((high[i] & mask2) << 2)) - 32);
                    dot[2] += input_values[4 * i + 2]
                        * (int8_t((low1[i] >> 4) | (high[i] & mask3)) - 32);
                    dot[3] += input_values[4 * i + 3]
                        * (int8_t((low2[i] >> 4) | ((high[i] & mask4) >> 2)) - 32);
                }
                sums[row] += float(weight->d)
                    * (dot[0] * scales[0] + dot[1] * scales[2]
                        + dot[2] * scales[4] + dot[3] * scales[6]);
            }
        }
    }

    FOR_UNROLL (ushort row = 0; row < output_rows; ++row) {
        const float total = simd_sum(sums[row]);
        if (lane == 0 && first_row + row < out_dim) {
            output[first_row + row] = total;
        }
    }
}

// Single-token Q6_K projection with a residual epilogue. This uses the same
// row mapping and accumulation order as dinf_scalar_q6k_r2_sg2, then adds the
// corresponding residual element before storing. Qwen3.5 uses this for every
// dense FFN down projection, avoiding a second allocation and dispatch.
kernel void dinf_scalar_q6k_residual_r2_sg2(
    device const block_q6_K *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device const float *residual [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant uint &k_dim [[buffer(4)]],
    constant uint &out_dim [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd_group [[simdgroup_index_in_threadgroup]]) {
    constexpr ushort output_rows = 2;
    constexpr uchar mask1 = 0x03;
    constexpr uchar mask2 = 0x0C;
    constexpr uchar mask3 = 0x30;
    constexpr uchar mask4 = 0xC0;
    const uint blocks_per_row = k_dim / QK_K;
    const uint first_row = (group.x * 2 + simd_group) * output_rows;
    const ushort thread_pair = lane / 2;
    const ushort block_parity = lane % 2;
    const ushort input_half = thread_pair / 8;
    const ushort local = thread_pair % 8;
    const ushort local4 = 4 * local;
    const ushort scale_index = 8 * input_half + local4 / 16;
    const ushort input_offset = 128 * input_half + local4;
    const ushort low_offset = 64 * input_half + local4;
    const ushort high_offset = 32 * input_half + local4;
    float sums[output_rows] = {0.0f};
    float input_values[16];

    for (uint block_index = block_parity; block_index < blocks_per_row; block_index += 2) {
        device const float *input_block = input + block_index * QK_K + input_offset;
        FOR_UNROLL (ushort i = 0; i < 4; ++i) {
            input_values[4 * i] = input_block[i];
            input_values[4 * i + 1] = input_block[i + 32];
            input_values[4 * i + 2] = input_block[i + 64];
            input_values[4 * i + 3] = input_block[i + 96];
        }
        FOR_UNROLL (ushort row = 0; row < output_rows; ++row) {
            if (first_row + row < out_dim) {
                device const block_q6_K *weight =
                    weights + ulong(first_row + row) * ulong(blocks_per_row) + ulong(block_index);
                device const uchar *low1 = weight->ql + low_offset;
                device const uchar *low2 = low1 + 32;
                device const uchar *high = weight->qh + high_offset;
                device const int8_t *scales = weight->scales + scale_index;
                float4 dot = 0.0f;
                FOR_UNROLL (ushort i = 0; i < 4; ++i) {
                    dot[0] += input_values[4 * i]
                        * (int8_t((low1[i] & 0xF) | ((high[i] & mask1) << 4)) - 32);
                    dot[1] += input_values[4 * i + 1]
                        * (int8_t((low2[i] & 0xF) | ((high[i] & mask2) << 2)) - 32);
                    dot[2] += input_values[4 * i + 2]
                        * (int8_t((low1[i] >> 4) | (high[i] & mask3)) - 32);
                    dot[3] += input_values[4 * i + 3]
                        * (int8_t((low2[i] >> 4) | ((high[i] & mask4) >> 2)) - 32);
                }
                sums[row] += float(weight->d)
                    * (dot[0] * scales[0] + dot[1] * scales[2]
                        + dot[2] * scales[4] + dot[3] * scales[6]);
            }
        }
    }

    FOR_UNROLL (ushort row = 0; row < output_rows; ++row) {
        const float total = simd_sum(sums[row]);
        if (lane == 0 && first_row + row < out_dim) {
            output[first_row + row] = total + residual[first_row + row];
        }
    }
}

// Single-token Q8_0 projection with a residual epilogue. The row mapping and
// accumulation order match Candle's kernel_mul_mv_q8_0_f32 exactly, while the
// final store folds in the DeltaNet residual.
kernel void dinf_scalar_q8_0_residual_r4_sg2(
    device const block_q8_0 *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device const float *residual [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant uint &k_dim [[buffer(4)]],
    constant uint &out_dim [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd_group [[simdgroup_index_in_threadgroup]]) {
    constexpr ushort output_rows = 4;
    constexpr ushort values_per_lane = 8;
    const uint blocks_per_row = k_dim / 32;
    const uint first_row = (group.x * 2 + simd_group) * output_rows;
    const ushort block_start = lane / 4;
    const ushort quant_offset = values_per_lane * (lane % 4);
    device const float *input_block =
        input + block_start * 32 + quant_offset;
    float sums[output_rows] = {0.0f};

    for (uint block = block_start; block < blocks_per_row; block += 8) {
        float input_values[values_per_lane];
        FOR_UNROLL (ushort index = 0; index < values_per_lane; ++index) {
            input_values[index] = input_block[index];
        }
        FOR_UNROLL (ushort row = 0; row < output_rows; ++row) {
            if (first_row + row < out_dim) {
                device const block_q8_0 *weight =
                    weights + ulong(first_row + row) * ulong(blocks_per_row) + ulong(block);
                device const int8_t *quants = weight->qs + quant_offset;
                float block_sum = 0.0f;
                FOR_UNROLL (ushort index = 0; index < values_per_lane; ++index) {
                    block_sum += quants[index] * input_values[index];
                }
                sums[row] += block_sum * float(weight->d);
            }
        }
        input_block += values_per_lane * 32;
    }

    FOR_UNROLL (ushort row = 0; row < output_rows; ++row) {
        const float total = simd_sum(sums[row]);
        if (lane == 0 && first_row + row < out_dim) {
            output[first_row + row] = total + residual[first_row + row];
        }
    }
}

// Qwen3.5 SwiGLU decode packs equal-width Q6_K gate/up matrices row-wise.
// Compute both projections for each intermediate row while the input values
// are live in registers, then apply SiLU and write only the activated value.
// This removes one quantized dispatch and the two full gate/up output buffers.
kernel void dinf_scalar_q6k_swiglu_r2_sg2(
    device const block_q6_K *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint &k_dim [[buffer(3)]],
    constant uint &intermediate_dim [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd_group [[simdgroup_index_in_threadgroup]]) {
    constexpr ushort output_rows = 2;
    constexpr uchar mask1 = 0x03;
    constexpr uchar mask2 = 0x0C;
    constexpr uchar mask3 = 0x30;
    constexpr uchar mask4 = 0xC0;
    const uint blocks_per_row = k_dim / QK_K;
    const uint first_row = (group.x * 2 + simd_group) * output_rows;
    const ushort thread_pair = lane / 2;
    const ushort block_parity = lane % 2;
    const ushort input_half = thread_pair / 8;
    const ushort local = thread_pair % 8;
    const ushort local4 = 4 * local;
    const ushort scale_index = 8 * input_half + local4 / 16;
    const ushort input_offset = 128 * input_half + local4;
    const ushort low_offset = 64 * input_half + local4;
    const ushort high_offset = 32 * input_half + local4;
    float gate_sums[output_rows] = {0.0f};
    float up_sums[output_rows] = {0.0f};
    float input_values[16];

    for (uint block_index = block_parity; block_index < blocks_per_row; block_index += 2) {
        device const float *input_block = input + block_index * QK_K + input_offset;
        FOR_UNROLL (ushort i = 0; i < 4; ++i) {
            input_values[4 * i] = input_block[i];
            input_values[4 * i + 1] = input_block[i + 32];
            input_values[4 * i + 2] = input_block[i + 64];
            input_values[4 * i + 3] = input_block[i + 96];
        }
        FOR_UNROLL (ushort row = 0; row < output_rows; ++row) {
            const uint output_row = first_row + row;
            if (output_row < intermediate_dim) {
                FOR_UNROLL (ushort projection = 0; projection < 2; ++projection) {
                    const uint weight_row = output_row + projection * intermediate_dim;
                    device const block_q6_K *weight =
                        weights + ulong(weight_row) * ulong(blocks_per_row) + ulong(block_index);
                    device const uchar *low1 = weight->ql + low_offset;
                    device const uchar *low2 = low1 + 32;
                    device const uchar *high = weight->qh + high_offset;
                    device const int8_t *scales = weight->scales + scale_index;
                    float4 dot = 0.0f;
                    FOR_UNROLL (ushort i = 0; i < 4; ++i) {
                        dot[0] += input_values[4 * i]
                            * (int8_t((low1[i] & 0xF) | ((high[i] & mask1) << 4)) - 32);
                        dot[1] += input_values[4 * i + 1]
                            * (int8_t((low2[i] & 0xF) | ((high[i] & mask2) << 2)) - 32);
                        dot[2] += input_values[4 * i + 2]
                            * (int8_t((low1[i] >> 4) | (high[i] & mask3)) - 32);
                        dot[3] += input_values[4 * i + 3]
                            * (int8_t((low2[i] >> 4) | ((high[i] & mask4) >> 2)) - 32);
                    }
                    const float partial = float(weight->d)
                        * (dot[0] * scales[0] + dot[1] * scales[2]
                            + dot[2] * scales[4] + dot[3] * scales[6]);
                    if (projection == 0) {
                        gate_sums[row] += partial;
                    } else {
                        up_sums[row] += partial;
                    }
                }
            }
        }
    }

    FOR_UNROLL (ushort row = 0; row < output_rows; ++row) {
        const float gate = simd_sum(gate_sums[row]);
        const float up = simd_sum(up_sums[row]);
        if (lane == 0 && first_row + row < intermediate_dim) {
            output[first_row + row] = (gate / (1.0f + exp(-gate))) * up;
        }
    }
}

static inline float dinf_q4k_block_dot(
    device const block_q4_K *blk,
    ushort iq,
    ushort ir,
    thread const float (&yl)[16],
    thread const float (&yh)[16],
    float4 sumy) {
    device const uint16_t *sc = (device const uint16_t *)blk->scales + iq;
    uint16_t sc16[4];
    sc16[0] = sc[0] & 0x3f3fu;
    sc16[1] = sc[2] & 0x3f3fu;
    sc16[2] = ((sc[4] >> 0) & 0x0f0fu) | ((sc[0] & 0xc0c0u) >> 2);
    sc16[3] = ((sc[4] >> 4) & 0x0f0fu) | ((sc[2] & 0xc0c0u) >> 2);
    thread const uchar *sc8 = (thread const uchar *)sc16;

    device const uint16_t *q1p = (device const uint16_t *)blk->qs + 16 * iq + 4 * ir;
    const ushort4 q1 = ushort4(*(device const packed_ushort4 *)q1p);
    const ushort4 q2 = ushort4(*(device const packed_ushort4 *)(q1p + 32));

    float4 acc1 = 0.0f;
    float4 acc2 = 0.0f;
    FOR_UNROLL (ushort i = 0; i < 4; ++i) {
        const ushort idx = i * 2;
        const ushort w1 = q1[i];
        acc1[0] += yl[idx + 0] * float(w1 & 0x000Fu);
        acc1[1] += yl[idx + 1] * float(w1 & 0x0F00u);
        acc1[2] += yl[idx + 8] * float(w1 & 0x00F0u);
        acc1[3] += yl[idx + 9] * float(w1 & 0xF000u);
        const ushort w2 = q2[i];
        acc2[0] += yh[idx + 0] * float(w2 & 0x000Fu);
        acc2[1] += yh[idx + 1] * float(w2 & 0x0F00u);
        acc2[2] += yh[idx + 8] * float(w2 & 0x00F0u);
        acc2[3] += yh[idx + 9] * float(w2 & 0xF000u);
    }
    return float(blk->d) * (
        (acc1[0] + (1.0f / 256.0f) * acc1[1]) * float(sc8[0])
        + (acc1[2] + (1.0f / 256.0f) * acc1[3]) * float(sc8[1]) * (1.0f / 16.0f)
        + (acc2[0] + (1.0f / 256.0f) * acc2[1]) * float(sc8[4])
        + (acc2[2] + (1.0f / 256.0f) * acc2[3]) * float(sc8[5]) * (1.0f / 16.0f)
    ) - float(blk->dmin) * (
        sumy[0] * float(sc8[2])
        + sumy[1] * float(sc8[3])
        + sumy[2] * float(sc8[6])
        + sumy[3] * float(sc8[7])
    );
}

// Four SIMD groups per threadgroup, two rows per SIMD group (eight rows/TG)
// for single-token Q4_K decode. Matches Candle's Q4_K reduction order while
// increasing warp occupancy and using vectorized 64-bit quant/float4 loads.
kernel void dinf_scalar_q4k_r2_sg4(
    device const block_q4_K *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint &k_dim [[buffer(3)]],
    constant uint &out_dim [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd_group [[simdgroup_index_in_threadgroup]]) {
    constexpr ushort output_rows = 2;
    const uint blocks_per_row = k_dim / QK_K;
    const uint first_row = (group.x * 4u + simd_group) * output_rows;
    const uint token = group.y;
    const ushort ix = lane >> 3;
    const ushort it = lane & 7;
    const ushort iq = it >> 2;
    const ushort ir = it & 3;
    device const float *y4 = input + ulong(token) * ulong(k_dim) + ix * QK_K + 64 * iq + 8 * ir;
    float sums[output_rows] = {0.0f};
    float yl[16];
    float yh[16];

    for (uint ib = ix; ib < blocks_per_row; ib += 4) {
        const float4 y0 = float4(*(device const packed_float4 *)(y4 + 0));
        const float4 y1 = float4(*(device const packed_float4 *)(y4 + 4));
        const float4 y2 = float4(*(device const packed_float4 *)(y4 + 32));
        const float4 y3 = float4(*(device const packed_float4 *)(y4 + 36));
        const float4 y4h = float4(*(device const packed_float4 *)(y4 + 128));
        const float4 y5h = float4(*(device const packed_float4 *)(y4 + 132));
        const float4 y6h = float4(*(device const packed_float4 *)(y4 + 160));
        const float4 y7h = float4(*(device const packed_float4 *)(y4 + 164));
        yl[0] = y0.x; yl[1] = y0.y; yl[2] = y0.z; yl[3] = y0.w;
        yl[4] = y1.x; yl[5] = y1.y; yl[6] = y1.z; yl[7] = y1.w;
        yl[8] = y2.x; yl[9] = y2.y; yl[10] = y2.z; yl[11] = y2.w;
        yl[12] = y3.x; yl[13] = y3.y; yl[14] = y3.z; yl[15] = y3.w;
        yh[0] = y4h.x; yh[1] = y4h.y; yh[2] = y4h.z; yh[3] = y4h.w;
        yh[4] = y5h.x; yh[5] = y5h.y; yh[6] = y5h.z; yh[7] = y5h.w;
        yh[8] = y6h.x; yh[9] = y6h.y; yh[10] = y6h.z; yh[11] = y6h.w;
        yh[12] = y7h.x; yh[13] = y7h.y; yh[14] = y7h.z; yh[15] = y7h.w;
        float4 sumy = 0.0f;
        FOR_UNROLL (ushort i = 0; i < 8; ++i) {
            sumy[0] += yl[i];
            sumy[1] += yl[i + 8];
            sumy[2] += yh[i];
            sumy[3] += yh[i + 8];
        }

        FOR_UNROLL (ushort row = 0; row < output_rows; ++row) {
            if (first_row + row < out_dim) {
                device const block_q4_K *blk =
                    weights + ulong(first_row + row) * ulong(blocks_per_row) + ulong(ib);
                sums[row] += dinf_q4k_block_dot(blk, iq, ir, yl, yh, sumy);
            }
        }
        y4 += 4 * QK_K;
    }

    FOR_UNROLL (ushort row = 0; row < output_rows; ++row) {
        const float total = simd_sum(sums[row]);
        if (lane == 0 && first_row + row < out_dim) {
            output[ulong(token) * ulong(out_dim) + first_row + row] = total;
        }
    }
}

static inline float dinf_new_gelu(float x) {
    if (x > 5.0f) {
        return x;
    }
    const float x_cube = (x * x) * x;
    const float alpha = x + 0.044715f * x_cube;
    const float beta = float(M_2_SQRTPI_F * M_SQRT1_2_F) * alpha;
    return 0.5f * x * (1.0f + precise::tanh(beta));
}

// Fused single-token Q4_K gate+up+activation (SwiGLU or NewGeGLU) decode:
// four SIMD groups x two intermediate rows (eight outputs/TG) reusing each
// input vector across both gate and up rows, eliminating the separate
// elementwise activation dispatch and buffer.
template<bool is_gelu, ushort output_rows = 2>
kernel void dinf_scalar_q4k_gated_r2_sg4(
    device const block_q4_K *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint &k_dim [[buffer(3)]],
    constant uint &intermediate_dim [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd_group [[simdgroup_index_in_threadgroup]]) {
    const uint blocks_per_row = k_dim / QK_K;
    const uint first_row = (group.x * 4u + simd_group) * output_rows;
    const ushort ix = lane >> 3;
    const ushort it = lane & 7;
    const ushort iq = it >> 2;
    const ushort ir = it & 3;
    device const float *y4 = input + ix * QK_K + 64 * iq + 8 * ir;
    float gate_sums[output_rows] = {0.0f};
    float up_sums[output_rows] = {0.0f};
    float yl[16];
    float yh[16];

    for (uint ib = ix; ib < blocks_per_row; ib += 4) {
        const float4 y0 = float4(*(device const packed_float4 *)(y4 + 0));
        const float4 y1 = float4(*(device const packed_float4 *)(y4 + 4));
        const float4 y2 = float4(*(device const packed_float4 *)(y4 + 32));
        const float4 y3 = float4(*(device const packed_float4 *)(y4 + 36));
        const float4 y4h = float4(*(device const packed_float4 *)(y4 + 128));
        const float4 y5h = float4(*(device const packed_float4 *)(y4 + 132));
        const float4 y6h = float4(*(device const packed_float4 *)(y4 + 160));
        const float4 y7h = float4(*(device const packed_float4 *)(y4 + 164));
        yl[0] = y0.x; yl[1] = y0.y; yl[2] = y0.z; yl[3] = y0.w;
        yl[4] = y1.x; yl[5] = y1.y; yl[6] = y1.z; yl[7] = y1.w;
        yl[8] = y2.x; yl[9] = y2.y; yl[10] = y2.z; yl[11] = y2.w;
        yl[12] = y3.x; yl[13] = y3.y; yl[14] = y3.z; yl[15] = y3.w;
        yh[0] = y4h.x; yh[1] = y4h.y; yh[2] = y4h.z; yh[3] = y4h.w;
        yh[4] = y5h.x; yh[5] = y5h.y; yh[6] = y5h.z; yh[7] = y5h.w;
        yh[8] = y6h.x; yh[9] = y6h.y; yh[10] = y6h.z; yh[11] = y6h.w;
        yh[12] = y7h.x; yh[13] = y7h.y; yh[14] = y7h.z; yh[15] = y7h.w;
        float4 sumy = 0.0f;
        FOR_UNROLL (ushort i = 0; i < 8; ++i) {
            sumy[0] += yl[i];
            sumy[1] += yl[i + 8];
            sumy[2] += yh[i];
            sumy[3] += yh[i + 8];
        }

        FOR_UNROLL (ushort row = 0; row < output_rows; ++row) {
            const uint output_row = first_row + row;
            if (output_row < intermediate_dim) {
                device const block_q4_K *gate_blk =
                    weights + ulong(output_row) * ulong(blocks_per_row) + ulong(ib);
                device const block_q4_K *up_blk =
                    weights + ulong(output_row + intermediate_dim) * ulong(blocks_per_row) + ulong(ib);
                gate_sums[row] += dinf_q4k_block_dot(gate_blk, iq, ir, yl, yh, sumy);
                up_sums[row] += dinf_q4k_block_dot(up_blk, iq, ir, yl, yh, sumy);
            }
        }
        y4 += 4 * QK_K;
    }

    FOR_UNROLL (ushort row = 0; row < output_rows; ++row) {
        const float gate = simd_sum(gate_sums[row]);
        const float up = simd_sum(up_sums[row]);
        if (lane == 0 && first_row + row < intermediate_dim) {
            const float activated = is_gelu
                ? dinf_new_gelu(gate)
                : (gate / (1.0f + exp(-gate)));
            output[first_row + row] = activated * up;
        }
    }
}

template [[host_name("dinf_scalar_q4k_swiglu_r2_sg4")]] kernel decltype(dinf_scalar_q4k_gated_r2_sg4<false, 2>) dinf_scalar_q4k_gated_r2_sg4<false, 2>;
template [[host_name("dinf_scalar_q4k_geglu_r1_sg4")]] kernel decltype(dinf_scalar_q4k_gated_r2_sg4<true, 1>) dinf_scalar_q4k_gated_r2_sg4<true, 1>;

// Coalesced multi-token (B = 2..=8) scalar matvec kernels for Q4_K, Q5_K, and
// Q6_K. All 32 lanes of a SIMD group read consecutive blocks of the same weight
// row (full DRAM coalescing), dequantize once into registers, and reuse the
// decoded weights across all tokens in the batch without threadgroup staging.
static inline void dinf_q4k_unpack_lane32(
    device const block_q4_K *blk,
    ushort iq,
    ushort ir,
    thread float4 (&w)[8]) {
    device const uint16_t *sc = (device const uint16_t *)blk->scales + iq;
    uint16_t sc16[4];
    sc16[0] = sc[0] & 0x3f3fu;
    sc16[1] = sc[2] & 0x3f3fu;
    sc16[2] = ((sc[4] >> 0) & 0x0f0fu) | ((sc[0] & 0xc0c0u) >> 2);
    sc16[3] = ((sc[4] >> 4) & 0x0f0fu) | ((sc[2] & 0xc0c0u) >> 2);
    thread const uchar *sc8 = (thread const uchar *)sc16;

    device const uchar *qp = blk->qs + 32 * iq + 8 * ir;
    const uchar4 q1a = uchar4(*(device const packed_uchar4 *)(qp + 0));
    const uchar4 q1b = uchar4(*(device const packed_uchar4 *)(qp + 4));
    const uchar4 q2a = uchar4(*(device const packed_uchar4 *)(qp + 64));
    const uchar4 q2b = uchar4(*(device const packed_uchar4 *)(qp + 68));

    const float d = float(blk->d);
    const float dmin = float(blk->dmin);
    const float s0 = d * float(sc8[0]);
    const float m0 = dmin * float(sc8[2]);
    const float s1 = d * float(sc8[1]);
    const float m1 = dmin * float(sc8[3]);
    const float s2 = d * float(sc8[4]);
    const float m2 = dmin * float(sc8[6]);
    const float s3 = d * float(sc8[5]);
    const float m3 = dmin * float(sc8[7]);

    w[0] = fma(s0, float4(q1a & uchar4(0x0F)), -m0);
    w[1] = fma(s0, float4(q1b & uchar4(0x0F)), -m0);
    w[2] = fma(s1, float4(q1a >> 4), -m1);
    w[3] = fma(s1, float4(q1b >> 4), -m1);
    w[4] = fma(s2, float4(q2a & uchar4(0x0F)), -m2);
    w[5] = fma(s2, float4(q2b & uchar4(0x0F)), -m2);
    w[6] = fma(s3, float4(q2a >> 4), -m3);
    w[7] = fma(s3, float4(q2b >> 4), -m3);
}

static inline void dinf_q5k_unpack_lane32(
    device const block_q5_K *blk,
    ushort iq,
    ushort ir,
    thread float4 (&w)[8]) {
    device const uint16_t *sc = (device const uint16_t *)blk->scales + iq;
    uint16_t sc16[4];
    sc16[0] = sc[0] & 0x3f3fu;
    sc16[1] = sc[2] & 0x3f3fu;
    sc16[2] = ((sc[4] >> 0) & 0x0f0fu) | ((sc[0] & 0xc0c0u) >> 2);
    sc16[3] = ((sc[4] >> 4) & 0x0f0fu) | ((sc[2] & 0xc0c0u) >> 2);
    thread const uchar *sc8 = (thread const uchar *)sc16;

    device const uchar *qp = blk->qs + 32 * iq + 8 * ir;
    const uchar4 q1a = uchar4(*(device const packed_uchar4 *)(qp + 0));
    const uchar4 q1b = uchar4(*(device const packed_uchar4 *)(qp + 4));
    const uchar4 q2a = uchar4(*(device const packed_uchar4 *)(qp + 64));
    const uchar4 q2b = uchar4(*(device const packed_uchar4 *)(qp + 68));

    device const uchar *hp = blk->qh + 8 * ir;
    const uchar4 ha = uchar4(*(device const packed_uchar4 *)(hp + 0));
    const uchar4 hb = uchar4(*(device const packed_uchar4 *)(hp + 4));
    const ushort sh = 2u * iq;

    const uchar4 q0a = (q1a & uchar4(0x0F)) | (((ha >> (sh + 0u)) & uchar4(1)) << 4);
    const uchar4 q0b = (q1b & uchar4(0x0F)) | (((hb >> (sh + 0u)) & uchar4(1)) << 4);
    const uchar4 q1ha = (q1a >> 4) | (((ha >> (sh + 1u)) & uchar4(1)) << 4);
    const uchar4 q1hb = (q1b >> 4) | (((hb >> (sh + 1u)) & uchar4(1)) << 4);
    const uchar4 q2la = (q2a & uchar4(0x0F)) | (((ha >> (sh + 4u)) & uchar4(1)) << 4);
    const uchar4 q2lb = (q2b & uchar4(0x0F)) | (((hb >> (sh + 4u)) & uchar4(1)) << 4);
    const uchar4 q2ha = (q2a >> 4) | (((ha >> (sh + 5u)) & uchar4(1)) << 4);
    const uchar4 q2hb = (q2b >> 4) | (((hb >> (sh + 5u)) & uchar4(1)) << 4);

    const float d = float(blk->d);
    const float dmin = float(blk->dmin);
    const float s0 = d * float(sc8[0]);
    const float m0 = dmin * float(sc8[2]);
    const float s1 = d * float(sc8[1]);
    const float m1 = dmin * float(sc8[3]);
    const float s2 = d * float(sc8[4]);
    const float m2 = dmin * float(sc8[6]);
    const float s3 = d * float(sc8[5]);
    const float m3 = dmin * float(sc8[7]);

    w[0] = fma(s0, float4(q0a), -m0);
    w[1] = fma(s0, float4(q0b), -m0);
    w[2] = fma(s1, float4(q1ha), -m1);
    w[3] = fma(s1, float4(q1hb), -m1);
    w[4] = fma(s2, float4(q2la), -m2);
    w[5] = fma(s2, float4(q2lb), -m2);
    w[6] = fma(s3, float4(q2ha), -m3);
    w[7] = fma(s3, float4(q2hb), -m3);
}

template<typename block_q, void (*unpack_lane32)(device const block_q *, ushort, ushort, thread float4 (&)[8]), ushort MAX_TOKENS>
kernel void dinf_scalar_q45k_batch_r1_sg4(
    device const block_q *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint &k_dim [[buffer(3)]],
    constant uint &out_dim [[buffer(4)]],
    constant uint &tokens [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd_group [[simdgroup_index_in_threadgroup]]) {
    const uint row = group.x * 4u + simd_group;
    if (row >= out_dim) {
        return;
    }
    const uint blocks_per_row = k_dim / QK_K;
    const ushort ix = lane >> 3;
    const ushort it = lane & 7;
    const ushort iq = it >> 2;
    const ushort ir = it & 3;
    const uint in_lane_off = ix * QK_K + 64 * iq + 8 * ir;
    device const block_q *row_weights = weights + ulong(row) * ulong(blocks_per_row);

    float sums[MAX_TOKENS];
    FOR_UNROLL (ushort t = 0; t < MAX_TOKENS; ++t) {
        sums[t] = 0.0f;
    }

    for (uint ib = ix; ib < blocks_per_row; ib += 4) {
        float4 w[8];
        unpack_lane32(row_weights + ib, iq, ir, w);
        device const float *y_base = input + ulong(ib - ix) * ulong(QK_K) + ulong(in_lane_off);
        FOR_UNROLL (ushort t = 0; t < MAX_TOKENS; ++t) {
            if (t < tokens) {
                device const float *yt = y_base + ulong(t) * ulong(k_dim);
                float4 acc = 0.0f;
                acc = fma(w[0], float4(*(device const packed_float4 *)(yt + 0)), acc);
                acc = fma(w[1], float4(*(device const packed_float4 *)(yt + 4)), acc);
                acc = fma(w[2], float4(*(device const packed_float4 *)(yt + 32)), acc);
                acc = fma(w[3], float4(*(device const packed_float4 *)(yt + 36)), acc);
                acc = fma(w[4], float4(*(device const packed_float4 *)(yt + 128)), acc);
                acc = fma(w[5], float4(*(device const packed_float4 *)(yt + 132)), acc);
                acc = fma(w[6], float4(*(device const packed_float4 *)(yt + 160)), acc);
                acc = fma(w[7], float4(*(device const packed_float4 *)(yt + 164)), acc);
                sums[t] += (acc.x + acc.y) + (acc.z + acc.w);
            }
        }
    }

    FOR_UNROLL (ushort t = 0; t < MAX_TOKENS; ++t) {
        if (t < tokens) {
            const float total = simd_sum(sums[t]);
            if (lane == 0) {
                output[ulong(t) * ulong(out_dim) + ulong(row)] = total;
            }
        }
    }
}

template<ushort MAX_TOKENS>
kernel void dinf_scalar_q6k_batch_r1_sg4(
    device const block_q6_K *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint &k_dim [[buffer(3)]],
    constant uint &out_dim [[buffer(4)]],
    constant uint &tokens [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd_group [[simdgroup_index_in_threadgroup]]) {
    const uint row = group.x * 4u + simd_group;
    const uint token_base = group.y * uint(MAX_TOKENS);
    if (row >= out_dim || token_base >= tokens) {
        return;
    }
    const uint blocks_per_row = k_dim / QK_K;
    const ushort thread_pair = lane / 2;
    const ushort block_parity = lane % 2;
    const ushort input_half = thread_pair / 8;
    const ushort local = thread_pair % 8;
    const ushort local4 = 4 * local;
    const ushort scale_index = 8 * input_half + local4 / 16;
    const ushort input_offset = 128 * input_half + local4;
    const ushort low_offset = 64 * input_half + local4;
    const ushort high_offset = 32 * input_half + local4;
    device const block_q6_K *row_weights = weights + ulong(row) * ulong(blocks_per_row);

    float sums[MAX_TOKENS];
    FOR_UNROLL (ushort t = 0; t < MAX_TOKENS; ++t) {
        sums[t] = 0.0f;
    }

    for (uint ib = block_parity; ib < blocks_per_row; ib += 2) {
        device const block_q6_K *weight = row_weights + ib;
        const uchar4 l1 = uchar4(*(device const packed_uchar4 *)(weight->ql + low_offset));
        const uchar4 l2 = uchar4(*(device const packed_uchar4 *)(weight->ql + low_offset + 32));
        const uchar4 hi = uchar4(*(device const packed_uchar4 *)(weight->qh + high_offset));
        device const int8_t *sc = weight->scales + scale_index;
        const float d = float(weight->d);
        const float4 w0 = (float4((l1 & uchar4(0x0F)) | ((hi & uchar4(0x03)) << 4)) - 32.0f) * (d * float(sc[0]));
        const float4 w1 = (float4((l2 & uchar4(0x0F)) | ((hi & uchar4(0x0C)) << 2)) - 32.0f) * (d * float(sc[2]));
        const float4 w2 = (float4((l1 >> 4) | (hi & uchar4(0x30))) - 32.0f) * (d * float(sc[4]));
        const float4 w3 = (float4((l2 >> 4) | ((hi & uchar4(0xC0)) >> 2)) - 32.0f) * (d * float(sc[6]));

        device const float *y_base = input + ulong(ib) * ulong(QK_K) + ulong(input_offset);
        FOR_UNROLL (ushort t = 0; t < MAX_TOKENS; ++t) {
            const uint tok = token_base + uint(t);
            if (tok < tokens) {
                device const float *yt = y_base + ulong(tok) * ulong(k_dim);
                float4 acc = 0.0f;
                acc = fma(w0, float4(*(device const packed_float4 *)(yt + 0)), acc);
                acc = fma(w1, float4(*(device const packed_float4 *)(yt + 32)), acc);
                acc = fma(w2, float4(*(device const packed_float4 *)(yt + 64)), acc);
                acc = fma(w3, float4(*(device const packed_float4 *)(yt + 96)), acc);
                sums[t] += (acc.x + acc.y) + (acc.z + acc.w);
            }
        }
    }

    FOR_UNROLL (ushort t = 0; t < MAX_TOKENS; ++t) {
        const uint tok = token_base + uint(t);
        if (tok < tokens) {
            const float total = simd_sum(sums[t]);
            if (lane == 0) {
                output[ulong(tok) * ulong(out_dim) + ulong(row)] = total;
            }
        }
    }
}

template<bool is_gelu, ushort MAX_TOKENS>
kernel void dinf_scalar_q4k_gated_batch_r1_sg4(
    device const block_q4_K *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint &k_dim [[buffer(3)]],
    constant uint &intermediate_dim [[buffer(4)]],
    constant uint &tokens [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd_group [[simdgroup_index_in_threadgroup]]) {
    const uint row = group.x * 4u + simd_group;
    if (row >= intermediate_dim) {
        return;
    }
    const uint blocks_per_row = k_dim / QK_K;
    const ushort ix = lane >> 3;
    const ushort it = lane & 7;
    const ushort iq = it >> 2;
    const ushort ir = it & 3;
    const uint in_lane_off = ix * QK_K + 64 * iq + 8 * ir;
    device const block_q4_K *gate_weights = weights + ulong(row) * ulong(blocks_per_row);
    device const block_q4_K *up_weights =
        weights + ulong(row + intermediate_dim) * ulong(blocks_per_row);

    float gate_sums[MAX_TOKENS];
    float up_sums[MAX_TOKENS];
    FOR_UNROLL (ushort t = 0; t < MAX_TOKENS; ++t) {
        gate_sums[t] = 0.0f;
        up_sums[t] = 0.0f;
    }

    for (uint ib = ix; ib < blocks_per_row; ib += 4) {
        device const float *y_base = input + ulong(ib - ix) * ulong(QK_K) + ulong(in_lane_off);
        float4 w[8];
        dinf_q4k_unpack_lane32(gate_weights + ib, iq, ir, w);
        FOR_UNROLL (ushort t = 0; t < MAX_TOKENS; ++t) {
            if (t < tokens) {
                device const float *yt = y_base + ulong(t) * ulong(k_dim);
                float4 acc = 0.0f;
                acc = fma(w[0], float4(*(device const packed_float4 *)(yt + 0)), acc);
                acc = fma(w[1], float4(*(device const packed_float4 *)(yt + 4)), acc);
                acc = fma(w[2], float4(*(device const packed_float4 *)(yt + 32)), acc);
                acc = fma(w[3], float4(*(device const packed_float4 *)(yt + 36)), acc);
                acc = fma(w[4], float4(*(device const packed_float4 *)(yt + 128)), acc);
                acc = fma(w[5], float4(*(device const packed_float4 *)(yt + 132)), acc);
                acc = fma(w[6], float4(*(device const packed_float4 *)(yt + 160)), acc);
                acc = fma(w[7], float4(*(device const packed_float4 *)(yt + 164)), acc);
                gate_sums[t] += (acc.x + acc.y) + (acc.z + acc.w);
            }
        }
        dinf_q4k_unpack_lane32(up_weights + ib, iq, ir, w);
        FOR_UNROLL (ushort t = 0; t < MAX_TOKENS; ++t) {
            if (t < tokens) {
                device const float *yt = y_base + ulong(t) * ulong(k_dim);
                float4 acc = 0.0f;
                acc = fma(w[0], float4(*(device const packed_float4 *)(yt + 0)), acc);
                acc = fma(w[1], float4(*(device const packed_float4 *)(yt + 4)), acc);
                acc = fma(w[2], float4(*(device const packed_float4 *)(yt + 32)), acc);
                acc = fma(w[3], float4(*(device const packed_float4 *)(yt + 36)), acc);
                acc = fma(w[4], float4(*(device const packed_float4 *)(yt + 128)), acc);
                acc = fma(w[5], float4(*(device const packed_float4 *)(yt + 132)), acc);
                acc = fma(w[6], float4(*(device const packed_float4 *)(yt + 160)), acc);
                acc = fma(w[7], float4(*(device const packed_float4 *)(yt + 164)), acc);
                up_sums[t] += (acc.x + acc.y) + (acc.z + acc.w);
            }
        }
    }

    FOR_UNROLL (ushort t = 0; t < MAX_TOKENS; ++t) {
        if (t < tokens) {
            const float gate = simd_sum(gate_sums[t]);
            const float up = simd_sum(up_sums[t]);
            if (lane == 0) {
                const float activated = is_gelu
                    ? dinf_new_gelu(gate)
                    : (gate / (1.0f + exp(-gate)));
                output[ulong(t) * ulong(intermediate_dim) + ulong(row)] = activated * up;
            }
        }
    }
}

typedef decltype(dinf_scalar_q45k_batch_r1_sg4<block_q4_K, dinf_q4k_unpack_lane32, 2>) scalar_q4k_batch_2_fn;
template [[host_name("dinf_scalar_q4k_batch_r1_sg4_2")]] kernel scalar_q4k_batch_2_fn dinf_scalar_q45k_batch_r1_sg4<block_q4_K, dinf_q4k_unpack_lane32, 2>;

typedef decltype(dinf_scalar_q45k_batch_r1_sg4<block_q5_K, dinf_q5k_unpack_lane32, 2>) scalar_q5k_batch_2_fn;
template [[host_name("dinf_scalar_q5k_batch_r1_sg4_2")]] kernel scalar_q5k_batch_2_fn dinf_scalar_q45k_batch_r1_sg4<block_q5_K, dinf_q5k_unpack_lane32, 2>;

template [[host_name("dinf_scalar_q6k_r1_sg4")]] kernel decltype(dinf_scalar_q6k_batch_r1_sg4<1>) dinf_scalar_q6k_batch_r1_sg4<1>;
template [[host_name("dinf_scalar_q6k_batch_r1_sg4_2")]] kernel decltype(dinf_scalar_q6k_batch_r1_sg4<2>) dinf_scalar_q6k_batch_r1_sg4<2>;

template [[host_name("dinf_scalar_q4k_swiglu_batch_r1_sg4_2")]] kernel decltype(dinf_scalar_q4k_gated_batch_r1_sg4<false, 2>) dinf_scalar_q4k_gated_batch_r1_sg4<false, 2>;
template [[host_name("dinf_scalar_q4k_geglu_batch_r1_sg4_2")]] kernel decltype(dinf_scalar_q4k_gated_batch_r1_sg4<true, 2>) dinf_scalar_q4k_gated_batch_r1_sg4<true, 2>;

// BF16 rows read as 32-value blocks: each weight widened to f32 exactly,
// then rounded to half (exact for magnitudes from 2^-14 up).
typedef struct {
    ushort v[32];
} block_bf16_rows;

void dequantize_bf16_rows(device const block_bf16_rows *xb, short il, thread half4x4 &reg) {
    device const ushort4 *q = (device const ushort4 *)(xb->v + 16 * il);
    FOR_UNROLL (short i = 0; i < 4; ++i) {
        const uint4 bits = uint4(q[i]) << 16;
        reg[i] = half4(as_type<float4>(bits));
    }
}

template<
    typename block_q,
    short nl,
    short tile_tokens,
    void (*dequantize)(device const block_q *, short, thread half4x4 &),
    short weight_steps = 1,
    void (*dequantize_pair)(device const block_q *, short, thread half4x4 &, thread half4x4 &) = nullptr>
kernel void dinf_tensor_qmatmul(
    device const uchar *weights [[buffer(0)]],
    device float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint &k_dim [[buffer(3)]],
    constant uint &out_dim [[buffer(4)]],
    constant uint &tokens [[buffer(5)]],
    constant uint &weight_row_bytes [[buffer(6)]],
    constant uint &relu_squared_epilogue [[buffer(7)]],
    threadgroup half *shared [[threadgroup(0)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort thread_index [[thread_index_in_threadgroup]]) {
    constexpr int tile_rows = 64;
    constexpr int tile_k = 32;
    constexpr int k_chunks = 2;

    const int row_start = group.y * tile_rows;
    const int token_start = group.x * tile_tokens;
    auto weight_tile = tensor(shared, dextents<int32_t, 2>(tile_k, tile_rows));
    auto input_tensor = tensor(
        input,
        dextents<int32_t, 2>(int(k_dim), int(tokens)),
        array<int, 2>({1, int(k_dim)}));

    // Q8_0 needs strict float-input precision. Relaxed MPP matmul on M5
    // exceeds its F64-reference error bound even with a float destination.
    // Q8_0 prefill tiles use dinf_tensor_qmatmul_half_input instead.
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            tile_tokens,
            tile_rows,
            tile_k,
            false,
            true,
            !is_same<block_q, block_q8_0>::value,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> matmul;
    auto destination = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor),
        decltype(weight_tile),
        float>();

    // Stage several weight tiles with one pair of barriers, but retain the
    // original 32-value matmul calls in order. A wider matmul would change
    // the reduction. Each tile also keeps the original shared-memory stride.
    for (int loop_k = 0; loop_k < int(k_dim); loop_k += tile_k * weight_steps) {
        const int row = thread_index / k_chunks;
        const int k_chunk = thread_index % k_chunks;
        if constexpr (dequantize_pair != nullptr) {
            FOR_UNROLL (short step = k_chunk; step < weight_steps; step += k_chunks) {
                const int k_pos = loop_k + step * tile_k;
                const int shared_base = step * tile_rows * tile_k + row * tile_k;
                if (row_start + row < int(out_dim)) {
                    device const block_q *row_ptr =
                        (device const block_q *)(weights + ulong(weight_row_bytes) * ulong(row_start + row));
                    half4x4 low, high;
                    dequantize_pair(row_ptr + k_pos / (16 * nl), (k_pos / 16) % nl, low, high);
                    FOR_UNROLL (short i = 0; i < 16; ++i) {
                        shared[shared_base + i] = low[i / 4][i % 4];
                        shared[shared_base + 16 + i] = high[i / 4][i % 4];
                    }
                } else {
                    FOR_UNROLL (short i = 0; i < tile_k; ++i) {
                        shared[shared_base + i] = 0.h;
                    }
                }
            }
        } else {
            FOR_UNROLL (short step = 0; step < weight_steps; ++step) {
                const int k_pos = loop_k + step * tile_k + k_chunk * 16;
                const int shared_base = step * tile_rows * tile_k + row * tile_k + k_chunk * 16;
                if (row_start + row < int(out_dim)) {
                    const int block_index = k_pos / (16 * nl);
                    const short il = (k_pos / 16) % nl;
                    device const block_q *row_ptr =
                        (device const block_q *)(weights + ulong(weight_row_bytes) * ulong(row_start + row));
                    half4x4 values;
                    dequantize(row_ptr + block_index, il, values);
                    FOR_UNROLL (short i = 0; i < 16; ++i) {
                        shared[shared_base + i] = values[i / 4][i % 4];
                    }
                } else {
                    FOR_UNROLL (short i = 0; i < 16; ++i) {
                        shared[shared_base + i] = 0.h;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short step = 0; step < weight_steps; ++step) {
            auto input_slice = input_tensor.slice(loop_k + step * tile_k, token_start);
            auto step_tile = tensor(shared + step * tile_rows * tile_k,
                dextents<int32_t, 2>(tile_k, tile_rows));
            auto weight_slice = step_tile.slice(0, 0);
            matmul.run(input_slice, weight_slice, destination);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (relu_squared_epilogue != 0) {
        FOR_UNROLL (ushort i = 0; i < destination.get_capacity(); ++i) {
            if (destination.is_valid_element(i)) {
                const float value = max(destination[i], 0.0f);
                destination[i] = value * value;
            }
        }
    }

    auto output_tensor = tensor(
        output,
        dextents<int32_t, 2>(int(out_dim), int(tokens)),
        array<int, 2>({1, int(out_dim)}));
    destination.store(output_tensor.slice(row_start, token_start));
}


// Q8_0 prefill tile with half activations, following llama.cpp's
// kernel_mul_mm: weights and activations are both rounded to half and the
// matmul is strict, so products of the half operands accumulate in float.
// The host converts the activations to half once with dinf_cast_f32_f16.
// Relaxed MPP precision on float input is about as fast but has roughly 3x
// the error of half-rounded activations.
kernel void dinf_cast_f32_f16(
    device const float4 *src [[buffer(0)]],
    device half4 *dst [[buffer(1)]],
    constant uint &count4 [[buffer(2)]],
    uint index [[thread_position_in_grid]]) {
    if (index < count4) {
        dst[index] = half4(src[index]);
    }
}

template<
    typename block_q,
    short nl,
    short tile_tokens,
    void (*dequantize)(device const block_q *, short, thread half4x4 &)>
kernel void dinf_tensor_qmatmul_half_input(
    device const uchar *weights [[buffer(0)]],
    device half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint &k_dim [[buffer(3)]],
    constant uint &out_dim [[buffer(4)]],
    constant uint &tokens [[buffer(5)]],
    constant uint &weight_row_bytes [[buffer(6)]],
    constant uint &relu_squared_epilogue [[buffer(7)]],
    threadgroup half *shared [[threadgroup(0)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort thread_index [[thread_index_in_threadgroup]]) {
    constexpr int tile_rows = 64;
    constexpr int tile_k = 32;
    constexpr int k_chunks = 2;

    const int row_start = group.y * tile_rows;
    const int token_start = group.x * tile_tokens;
    auto weight_tile = tensor(shared, dextents<int32_t, 2>(tile_k, tile_rows));
    auto input_tensor = tensor(
        input,
        dextents<int32_t, 2>(int(k_dim), int(tokens)),
        array<int, 2>({1, int(k_dim)}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            tile_tokens,
            tile_rows,
            tile_k,
            false,
            true,
            false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> matmul;
    auto destination = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor),
        decltype(weight_tile),
        float>();

    const int row = thread_index / k_chunks;
    const int k_chunk = thread_index % k_chunks;
    device const block_q *row_ptr =
        (device const block_q *)(weights + ulong(weight_row_bytes) * ulong(row_start + row));
    for (int loop_k = 0; loop_k < int(k_dim); loop_k += tile_k) {
        const int k_pos = loop_k + k_chunk * 16;
        const int shared_base = row * tile_k + k_chunk * 16;
        if (row_start + row < int(out_dim)) {
            half4x4 values;
            dequantize(row_ptr + k_pos / (16 * nl), (k_pos / 16) % nl, values);
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                *(threadgroup half4 *)(shared + shared_base + 4 * i) = values[i];
            }
        } else {
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                *(threadgroup half4 *)(shared + shared_base + 4 * i) = half4(0.h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto input_slice = input_tensor.slice(loop_k, token_start);
        matmul.run(input_slice, weight_tile, destination);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (relu_squared_epilogue != 0) {
        FOR_UNROLL (ushort i = 0; i < destination.get_capacity(); ++i) {
            if (destination.is_valid_element(i)) {
                const float value = max(destination[i], 0.0f);
                destination[i] = value * value;
            }
        }
    }

    auto output_tensor = tensor(
        output,
        dextents<int32_t, 2>(int(out_dim), int(tokens)),
        array<int, 2>({1, int(out_dim)}));
    destination.store(output_tensor.slice(row_start, token_start));
}

// Helper for Q4_K 64-K prefill tiles: unpack one 64-value pair from a
// preloaded block header into 16 half4 slots (8 low-nibble + 8 high-nibble).
static inline void q4k_unpack_pair_to_shared(
    device const block_q4_K *block,
    short pair,
    int sub,
    float d,
    float d16,
    float dmin,
    uint sc_lo,
    uint sc_mid,
    uint sc_hi,
    threadgroup half4 *tile_row) {
    const uint4 packed = ((device const uint4 *)(block->qs + pair * 32))[sub];
    uint sc0, m0, sc1, m1;
    if (pair == 0) {
        sc0 = sc_lo & 63u;
        m0 = sc_mid & 63u;
        sc1 = (sc_lo >> 8) & 63u;
        m1 = (sc_mid >> 8) & 63u;
    } else if (pair == 1) {
        sc0 = (sc_lo >> 16) & 63u;
        m0 = (sc_mid >> 16) & 63u;
        sc1 = (sc_lo >> 24) & 63u;
        m1 = (sc_mid >> 24) & 63u;
    } else if (pair == 2) {
        sc0 = (sc_hi & 0x0Fu) | ((sc_lo >> 2) & 0x30u);
        m0 = ((sc_hi >> 4) & 0x0Fu) | ((sc_mid >> 2) & 0x30u);
        sc1 = ((sc_hi >> 8) & 0x0Fu) | ((sc_lo >> 10) & 0x30u);
        m1 = ((sc_hi >> 12) & 0x0Fu) | ((sc_mid >> 10) & 0x30u);
    } else {
        sc0 = ((sc_hi >> 16) & 0x0Fu) | ((sc_lo >> 18) & 0x30u);
        m0 = ((sc_hi >> 20) & 0x0Fu) | ((sc_mid >> 18) & 0x30u);
        sc1 = ((sc_hi >> 24) & 0x0Fu) | ((sc_lo >> 26) & 0x30u);
        m1 = ((sc_hi >> 28) & 0x0Fu) | ((sc_mid >> 26) & 0x30u);
    }
    const float dl_low = d * float(sc0);
    const float ml_low = dmin * float(m0);
    const float dl_high = d16 * float(sc1);
    const float ml_high = dmin * float(m1);
    FOR_UNROLL (short word = 0; word < 4; ++word) {
        const uchar4 bytes = as_type<uchar4>(packed[word]);
        tile_row[sub * 4 + word] =
            half4(dl_low * float4(bytes & uchar4(0x0F)) - ml_low);
        tile_row[8 + sub * 4 + word] =
            half4(dl_high * float4(bytes & uchar4(0xF0)) - ml_high);
    }
}

// Q4_K prefill tile with half-staged activations and 64-value K steps.
// Two threads per output row each load one 16-byte uint4 slice of qs once
// and unpack both its low and high nibbles, halving qs loads and barriers.
// Unrolling the 4 pairs of each QK_K=256 block loads the 16-byte header once
// per 256 K values and unpacks bit-exact nibbles via uchar4.
template<short tile_tokens>
kernel void dinf_tensor_qmatmul_q4k_k64_half(
    device const uchar *weights [[buffer(0)]],
    device half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint &k_dim [[buffer(3)]],
    constant uint &out_dim [[buffer(4)]],
    constant uint &tokens [[buffer(5)]],
    constant uint &weight_row_bytes [[buffer(6)]],
    constant uint &relu_squared_epilogue [[buffer(7)]],
    threadgroup half *shared [[threadgroup(0)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort thread_index [[thread_index_in_threadgroup]]) {
    constexpr int tile_rows = 64;
    constexpr int tile_k = 64;

    const int row_start = int(group.y) * tile_rows;
    const int token_start = int(group.x) * tile_tokens;
    device half *batch_input = input + ulong(group.z) * ulong(tokens) * ulong(k_dim);
    device float *batch_output = output + ulong(group.z) * ulong(tokens) * ulong(out_dim);
    auto weight_tile0 = tensor(shared, dextents<int32_t, 2>(tile_k, tile_rows));
    auto weight_tile1 = tensor(shared + tile_rows * tile_k, dextents<int32_t, 2>(tile_k, tile_rows));
    auto input_tensor = tensor(
        batch_input,
        dextents<int32_t, 2>(int(k_dim), int(tokens)),
        array<int, 2>({1, int(k_dim)}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            tile_tokens,
            tile_rows,
            tile_k,
            false,
            true,
            false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> matmul;
    auto destination = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor),
        decltype(weight_tile0),
        float>();

    const int row = int(thread_index >> 1);
    const int sub = int(thread_index & 1);
    const bool valid_row = row_start + row < int(out_dim);
    device const block_q4_K *row_ptr = (device const block_q4_K *)(
        weights + ulong(weight_row_bytes) * ulong(valid_row ? row_start + row : 0));
    threadgroup half4 *tile_row0 = (threadgroup half4 *)(shared + row * tile_k);
    threadgroup half4 *tile_row1 = (threadgroup half4 *)(shared + (tile_rows + row) * tile_k);

    if (!valid_row) {
        FOR_UNROLL (short word = 0; word < 4; ++word) {
            tile_row0[sub * 4 + word] = half4(0.h);
            tile_row0[8 + sub * 4 + word] = half4(0.h);
            tile_row1[sub * 4 + word] = half4(0.h);
            tile_row1[8 + sub * 4 + word] = half4(0.h);
        }
    }

    const int num_blocks = int(k_dim) / QK_K;
    if (num_blocks > 0) {
        float d = 0.0f;
        float d16 = 0.0f;
        float dmin = 0.0f;
        uint sc_lo = 0;
        uint sc_mid = 0;
        uint sc_hi = 0;
        if (valid_row) {
            const uint4 hdr = *(device const uint4 *)row_ptr;
            const half2 dm = as_type<half2>(hdr.x);
            d = dm.x;
            d16 = dm.x / 16.h;
            dmin = float(dm.y);
            sc_lo = hdr.y;
            sc_mid = hdr.z;
            sc_hi = hdr.w;
            q4k_unpack_pair_to_shared(
                row_ptr, 0, sub, d, d16, dmin, sc_lo, sc_mid, sc_hi, tile_row0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int blk = 0; blk < num_blocks; ++blk) {
            device const block_q4_K *block = row_ptr + blk;
            auto slice0 = input_tensor.slice(blk * QK_K + 0 * tile_k, token_start);
            matmul.run(slice0, weight_tile0, destination);
            if (valid_row) {
                q4k_unpack_pair_to_shared(
                    block, 1, sub, d, d16, dmin, sc_lo, sc_mid, sc_hi, tile_row1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto slice1 = input_tensor.slice(blk * QK_K + 1 * tile_k, token_start);
            matmul.run(slice1, weight_tile1, destination);
            if (valid_row) {
                q4k_unpack_pair_to_shared(
                    block, 2, sub, d, d16, dmin, sc_lo, sc_mid, sc_hi, tile_row0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto slice2 = input_tensor.slice(blk * QK_K + 2 * tile_k, token_start);
            matmul.run(slice2, weight_tile0, destination);
            if (valid_row) {
                q4k_unpack_pair_to_shared(
                    block, 3, sub, d, d16, dmin, sc_lo, sc_mid, sc_hi, tile_row1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto slice3 = input_tensor.slice(blk * QK_K + 3 * tile_k, token_start);
            matmul.run(slice3, weight_tile1, destination);
            if (blk + 1 < num_blocks) {
                device const block_q4_K *next_block = row_ptr + (blk + 1);
                if (valid_row) {
                    const uint4 hdr = *(device const uint4 *)next_block;
                    const half2 dm = as_type<half2>(hdr.x);
                    d = dm.x;
                    d16 = dm.x / 16.h;
                    dmin = float(dm.y);
                    sc_lo = hdr.y;
                    sc_mid = hdr.z;
                    sc_hi = hdr.w;
                    q4k_unpack_pair_to_shared(
                        next_block, 0, sub, d, d16, dmin, sc_lo, sc_mid, sc_hi, tile_row0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (relu_squared_epilogue != 0) {
        FOR_UNROLL (ushort i = 0; i < destination.get_capacity(); ++i) {
            if (destination.is_valid_element(i)) {
                const float value = max(destination[i], 0.0f);
                destination[i] = value * value;
            }
        }
    }

    auto output_tensor = tensor(
        batch_output,
        dextents<int32_t, 2>(int(out_dim), int(tokens)),
        array<int, 2>({1, int(out_dim)}));
    destination.store(output_tensor.slice(row_start, token_start));
}

// Fused Q4_K [gate; up] + SwiGLU -> F16 prefill tile.
// Loads 32 gate rows and 32 up rows into a single 64x64 weight tile (8 KiB)
// so each K-step executes one full-width matmul2d(tile_tokens, 64, 64), then
// stages 32-token strips through the same 8 KiB shared scratch to emit
// coalesced half4(act(gate) * up) directly for downstream down_proj.
template<short tile_tokens, bool is_gelu = false>
kernel void dinf_tensor_qmatmul_q4k_swiglu_half(
    device const uchar *weights [[buffer(0)]],
    device half *input [[buffer(1)]],
    device half *output [[buffer(2)]],
    constant uint &k_dim [[buffer(3)]],
    constant uint &intermediate_dim [[buffer(4)]],
    constant uint &tokens [[buffer(5)]],
    constant uint &weight_row_bytes [[buffer(6)]],
    threadgroup half *shared [[threadgroup(0)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort thread_index [[thread_index_in_threadgroup]]) {
    constexpr int tile_n = 32;
    constexpr int tile_rows = 64;
    constexpr int tile_k = 64;

    const int row_start = int(group.y) * tile_n;
    const int token_start = int(group.x) * tile_tokens;
    device half *batch_input = input + ulong(group.z) * ulong(tokens) * ulong(k_dim);
    device half *batch_output = output + ulong(group.z) * ulong(tokens) * ulong(intermediate_dim);
    auto weight_tile0 = tensor(shared, dextents<int32_t, 2>(tile_k, tile_rows));
    auto weight_tile1 = tensor(shared + tile_rows * tile_k, dextents<int32_t, 2>(tile_k, tile_rows));
    auto input_tensor = tensor(
        batch_input,
        dextents<int32_t, 2>(int(k_dim), int(tokens)),
        array<int, 2>({1, int(k_dim)}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            tile_tokens,
            tile_rows,
            tile_k,
            false,
            true,
            false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> matmul;
    auto destination = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor),
        decltype(weight_tile0),
        float>();
    FOR_UNROLL (ushort i = 0; i < destination.get_capacity(); ++i) {
        destination[i] = 0.0f;
    }

    const int is_up = int(thread_index >> 6);
    const int local_row = int((thread_index & 63) >> 1);
    const int sub = int(thread_index & 1);
    const bool valid_row = row_start + local_row < int(intermediate_dim);
    const int weight_row = (is_up ? int(intermediate_dim) : 0) + row_start + local_row;
    device const block_q4_K *row_ptr = (device const block_q4_K *)(
        weights + ulong(weight_row_bytes) * ulong(valid_row ? weight_row : 0));
    const int shared_row = is_up * tile_n + local_row;
    threadgroup half4 *tile_row0 = (threadgroup half4 *)(shared + shared_row * tile_k);
    threadgroup half4 *tile_row1 =
        (threadgroup half4 *)(shared + (tile_rows + shared_row) * tile_k);

    if (!valid_row) {
        FOR_UNROLL (short word = 0; word < 4; ++word) {
            tile_row0[sub * 4 + word] = half4(0.h);
            tile_row0[8 + sub * 4 + word] = half4(0.h);
            tile_row1[sub * 4 + word] = half4(0.h);
            tile_row1[8 + sub * 4 + word] = half4(0.h);
        }
    }

    const int num_blocks = int(k_dim) / QK_K;
    if (num_blocks > 0) {
        float d = 0.0f;
        float d16 = 0.0f;
        float dmin = 0.0f;
        uint sc_lo = 0;
        uint sc_mid = 0;
        uint sc_hi = 0;
        if (valid_row) {
            const uint4 hdr = *(device const uint4 *)row_ptr;
            const half2 dm = as_type<half2>(hdr.x);
            d = dm.x;
            d16 = dm.x / 16.h;
            dmin = float(dm.y);
            sc_lo = hdr.y;
            sc_mid = hdr.z;
            sc_hi = hdr.w;
            q4k_unpack_pair_to_shared(
                row_ptr, 0, sub, d, d16, dmin, sc_lo, sc_mid, sc_hi, tile_row0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int blk = 0; blk < num_blocks; ++blk) {
            device const block_q4_K *block = row_ptr + blk;
            auto slice0 = input_tensor.slice(blk * QK_K + 0 * tile_k, token_start);
            matmul.run(slice0, weight_tile0, destination);
            if (valid_row) {
                q4k_unpack_pair_to_shared(
                    block, 1, sub, d, d16, dmin, sc_lo, sc_mid, sc_hi, tile_row1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto slice1 = input_tensor.slice(blk * QK_K + 1 * tile_k, token_start);
            matmul.run(slice1, weight_tile1, destination);
            if (valid_row) {
                q4k_unpack_pair_to_shared(
                    block, 2, sub, d, d16, dmin, sc_lo, sc_mid, sc_hi, tile_row0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto slice2 = input_tensor.slice(blk * QK_K + 2 * tile_k, token_start);
            matmul.run(slice2, weight_tile0, destination);
            if (valid_row) {
                q4k_unpack_pair_to_shared(
                    block, 3, sub, d, d16, dmin, sc_lo, sc_mid, sc_hi, tile_row1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto slice3 = input_tensor.slice(blk * QK_K + 3 * tile_k, token_start);
            matmul.run(slice3, weight_tile1, destination);
            if (blk + 1 < num_blocks) {
                device const block_q4_K *next_block = row_ptr + (blk + 1);
                if (valid_row) {
                    const uint4 hdr = *(device const uint4 *)next_block;
                    const half2 dm = as_type<half2>(hdr.x);
                    d = dm.x;
                    d16 = dm.x / 16.h;
                    dmin = float(dm.y);
                    sc_lo = hdr.y;
                    sc_mid = hdr.z;
                    sc_hi = hdr.w;
                    q4k_unpack_pair_to_shared(
                        next_block, 0, sub, d, d16, dmin, sc_lo, sc_mid, sc_hi, tile_row0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int strip_tokens = (tile_tokens < 64) ? tile_tokens : 64;
    threadgroup float *f_shared = (threadgroup float *)shared;
    for (int ts = 0; ts < int(tile_tokens); ts += strip_tokens) {
        if (token_start + ts >= int(tokens)) {
            break;
        }
        FOR_UNROLL (ushort i = 0; i < destination.get_capacity(); ++i) {
            if (!destination.is_valid_element(i)) {
                continue;
            }
            const auto at = destination.get_multidimensional_index(i);
            const int lt = int(at[1]) - ts;
            if (lt >= 0 && lt < strip_tokens) {
                f_shared[lt * tile_rows + int(at[0])] = destination[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx4 = thread_index; idx4 < uint(strip_tokens) * 8; idx4 += 128) {
            const uint lt = idx4 >> 3;
            const uint lc4 = (idx4 & 7) << 2;
            const int t = token_start + ts + int(lt);
            const int r = row_start + int(lc4);
            if (t < int(tokens)) {
                if (r + 3 < int(intermediate_dim)) {
                    threadgroup const float *rp = f_shared + lt * tile_rows + lc4;
                    const float4 g = float4(rp[0], rp[1], rp[2], rp[3]);
                    const float4 u = float4(rp[tile_n + 0], rp[tile_n + 1], rp[tile_n + 2], rp[tile_n + 3]);
                    const float4 act = is_gelu
                        ? float4(
                              dinf_new_gelu(g.x),
                              dinf_new_gelu(g.y),
                              dinf_new_gelu(g.z),
                              dinf_new_gelu(g.w)) * u
                        : (g / (1.0f + exp(-g))) * u;
                    *(device packed_half4 *)(
                        batch_output + ulong(t) * ulong(intermediate_dim) + ulong(r)) =
                        packed_half4(half(act.x), half(act.y), half(act.z), half(act.w));
                } else {
                    for (uint j = 0; j < 4; ++j) {
                        if (r + int(j) < int(intermediate_dim)) {
                            const float g = f_shared[lt * tile_rows + lc4 + j];
                            const float u = f_shared[lt * tile_rows + tile_n + lc4 + j];
                            const float act = is_gelu
                                ? dinf_new_gelu(g) * u
                                : (g / (1.0f + exp(-g))) * u;
                            batch_output[ulong(t) * ulong(intermediate_dim) + ulong(r + int(j))] =
                                half(act);
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}


// Paired 64-K prefill tile with half-staged activations for Q8_0 and Q6_K.
// Two threads per output row each decode 32 values with vectorized pair loads.
template<
    typename block_q,
    short nl,
    short tile_tokens,
    void (*dequantize_pair)(
        device const block_q *,
        short,
        thread half4x4 &,
        thread half4x4 &)>
kernel void dinf_tensor_qmatmul_pair_k64_half(
    device const uchar *weights [[buffer(0)]],
    device half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint &k_dim [[buffer(3)]],
    constant uint &out_dim [[buffer(4)]],
    constant uint &tokens [[buffer(5)]],
    constant uint &weight_row_bytes [[buffer(6)]],
    constant uint &relu_squared_epilogue [[buffer(7)]],
    threadgroup half *shared [[threadgroup(0)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort thread_index [[thread_index_in_threadgroup]]) {
    constexpr int tile_rows = 64;
    constexpr int tile_k = 64;

    const int row_start = int(group.y) * tile_rows;
    const int token_start = int(group.x) * tile_tokens;
    device half *batch_input = input + ulong(group.z) * ulong(tokens) * ulong(k_dim);
    device float *batch_output = output + ulong(group.z) * ulong(tokens) * ulong(out_dim);
    auto weight_tile0 = tensor(shared, dextents<int32_t, 2>(tile_k, tile_rows));
    auto weight_tile1 = tensor(shared + tile_rows * tile_k, dextents<int32_t, 2>(tile_k, tile_rows));
    auto input_tensor = tensor(
        batch_input,
        dextents<int32_t, 2>(int(k_dim), int(tokens)),
        array<int, 2>({1, int(k_dim)}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            tile_tokens,
            tile_rows,
            tile_k,
            false,
            true,
            false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> matmul;
    auto destination = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor),
        decltype(weight_tile0),
        float>();

    const int row = int(thread_index >> 1);
    const int sub = int(thread_index & 1);
    const bool valid_row = row_start + row < int(out_dim);
    device const block_q *row_ptr = (device const block_q *)(
        weights + ulong(weight_row_bytes) * ulong(valid_row ? row_start + row : 0));
    threadgroup half4 *tile_row0 = (threadgroup half4 *)(shared + row * tile_k + sub * 32);
    threadgroup half4 *tile_row1 =
        (threadgroup half4 *)(shared + (tile_rows + row) * tile_k + sub * 32);

    if (!valid_row) {
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            tile_row0[i] = half4(0.h);
            tile_row1[i] = half4(0.h);
        }
    }

    if (int(k_dim) > 0) {
        if (valid_row) {
            const int k_pos = sub * 32;
            const int block_index = k_pos / (16 * int(nl));
            const short il = short((k_pos / 16) % int(nl));
            half4x4 low;
            half4x4 high;
            dequantize_pair(row_ptr + block_index, il, low, high);
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                tile_row0[i] = low[i];
                tile_row0[4 + i] = high[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int loop_k = 0; loop_k < int(k_dim); loop_k += 2 * tile_k) {
            auto slice0 = input_tensor.slice(loop_k, token_start);
            matmul.run(slice0, weight_tile0, destination);
            const int k1 = loop_k + tile_k;
            if (k1 < int(k_dim)) {
                if (valid_row) {
                    const int k_pos = k1 + sub * 32;
                    const int block_index = k_pos / (16 * int(nl));
                    const short il = short((k_pos / 16) % int(nl));
                    half4x4 low;
                    half4x4 high;
                    dequantize_pair(row_ptr + block_index, il, low, high);
                    FOR_UNROLL (short i = 0; i < 4; ++i) {
                        tile_row1[i] = low[i];
                        tile_row1[4 + i] = high[i];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto slice1 = input_tensor.slice(k1, token_start);
                matmul.run(slice1, weight_tile1, destination);
                const int k2 = k1 + tile_k;
                if (k2 < int(k_dim)) {
                    if (valid_row) {
                        const int k_pos = k2 + sub * 32;
                        const int block_index = k_pos / (16 * int(nl));
                        const short il = short((k_pos / 16) % int(nl));
                        half4x4 low;
                        half4x4 high;
                        dequantize_pair(row_ptr + block_index, il, low, high);
                        FOR_UNROLL (short i = 0; i < 4; ++i) {
                            tile_row0[i] = low[i];
                            tile_row0[4 + i] = high[i];
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    if (relu_squared_epilogue != 0) {
        FOR_UNROLL (ushort i = 0; i < destination.get_capacity(); ++i) {
            if (destination.is_valid_element(i)) {
                const float value = max(destination[i], 0.0f);
                destination[i] = value * value;
            }
        }
    }

    auto output_tensor = tensor(
        batch_output,
        dextents<int32_t, 2>(int(out_dim), int(tokens)),
        array<int, 2>({1, int(out_dim)}));
    destination.store(output_tensor.slice(row_start, token_start));
}

// Grouped-output variant of dinf_tensor_qmatmul_pair_k64_half. Writes each
// logical output group directly into its own contiguous [tokens, group_width]
// plane within the output buffer, using hardware cooperative_tensor stores for
// tiles wholly inside one group and per-element routing only on boundary tiles.
template<
    typename block_q,
    short nl,
    short tile_tokens,
    void (*dequantize_pair)(
        device const block_q *,
        short,
        thread half4x4 &,
        thread half4x4 &)>
kernel void dinf_tensor_qmatmul_pair_k64_half_grouped(
    device const uchar *weights [[buffer(0)]],
    device half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint &k_dim [[buffer(3)]],
    constant uint &out_dim [[buffer(4)]],
    constant uint &tokens [[buffer(5)]],
    constant uint &weight_row_bytes [[buffer(6)]],
    constant uint &relu_squared_epilogue [[buffer(7)]],
    constant uint *group_starts [[buffer(8)]],
    constant uint &group_count [[buffer(9)]],
    threadgroup half *shared [[threadgroup(0)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort thread_index [[thread_index_in_threadgroup]]) {
    constexpr int tile_rows = 64;
    constexpr int tile_k = 64;

    const int row_start = int(group.y) * tile_rows;
    const int token_start = int(group.x) * tile_tokens;
    device half *batch_input = input + ulong(group.z) * ulong(tokens) * ulong(k_dim);
    device float *batch_output = output + ulong(group.z) * ulong(tokens) * ulong(out_dim);
    auto weight_tile0 = tensor(shared, dextents<int32_t, 2>(tile_k, tile_rows));
    auto weight_tile1 = tensor(shared + tile_rows * tile_k, dextents<int32_t, 2>(tile_k, tile_rows));
    auto input_tensor = tensor(
        batch_input,
        dextents<int32_t, 2>(int(k_dim), int(tokens)),
        array<int, 2>({1, int(k_dim)}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            tile_tokens,
            tile_rows,
            tile_k,
            false,
            true,
            false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> matmul;
    auto destination = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor),
        decltype(weight_tile0),
        float>();

    const int row = int(thread_index >> 1);
    const int sub = int(thread_index & 1);
    const bool valid_row = row_start + row < int(out_dim);
    device const block_q *row_ptr = (device const block_q *)(
        weights + ulong(weight_row_bytes) * ulong(valid_row ? row_start + row : 0));
    threadgroup half4 *tile_row0 = (threadgroup half4 *)(shared + row * tile_k + sub * 32);
    threadgroup half4 *tile_row1 =
        (threadgroup half4 *)(shared + (tile_rows + row) * tile_k + sub * 32);

    if (!valid_row) {
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            tile_row0[i] = half4(0.h);
            tile_row1[i] = half4(0.h);
        }
    }

    if (int(k_dim) > 0) {
        if (valid_row) {
            const int k_pos = sub * 32;
            const int block_index = k_pos / (16 * int(nl));
            const short il = short((k_pos / 16) % int(nl));
            half4x4 low;
            half4x4 high;
            dequantize_pair(row_ptr + block_index, il, low, high);
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                tile_row0[i] = low[i];
                tile_row0[4 + i] = high[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int loop_k = 0; loop_k < int(k_dim); loop_k += 2 * tile_k) {
            auto slice0 = input_tensor.slice(loop_k, token_start);
            matmul.run(slice0, weight_tile0, destination);
            const int k1 = loop_k + tile_k;
            if (k1 < int(k_dim)) {
                if (valid_row) {
                    const int k_pos = k1 + sub * 32;
                    const int block_index = k_pos / (16 * int(nl));
                    const short il = short((k_pos / 16) % int(nl));
                    half4x4 low;
                    half4x4 high;
                    dequantize_pair(row_ptr + block_index, il, low, high);
                    FOR_UNROLL (short i = 0; i < 4; ++i) {
                        tile_row1[i] = low[i];
                        tile_row1[4 + i] = high[i];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto slice1 = input_tensor.slice(k1, token_start);
                matmul.run(slice1, weight_tile1, destination);
                const int k2 = k1 + tile_k;
                if (k2 < int(k_dim)) {
                    if (valid_row) {
                        const int k_pos = k2 + sub * 32;
                        const int block_index = k_pos / (16 * int(nl));
                        const short il = short((k_pos / 16) % int(nl));
                        half4x4 low;
                        half4x4 high;
                        dequantize_pair(row_ptr + block_index, il, low, high);
                        FOR_UNROLL (short i = 0; i < 4; ++i) {
                            tile_row0[i] = low[i];
                            tile_row0[4 + i] = high[i];
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    if (relu_squared_epilogue != 0) {
        FOR_UNROLL (ushort i = 0; i < destination.get_capacity(); ++i) {
            if (destination.is_valid_element(i)) {
                const float value = max(destination[i], 0.0f);
                destination[i] = value * value;
            }
        }
    }

    const uint tile_end = min(uint(row_start + tile_rows), out_dim);
    uint single_group = group_count;
    FOR_UNROLL (uint g = 0; g < 4; ++g) {
        if (g < group_count
            && uint(row_start) >= group_starts[g]
            && tile_end <= group_starts[g + 1]) {
            single_group = g;
        }
    }
    if (single_group < group_count) {
        const uint g_start = group_starts[single_group];
        const uint g_width = group_starts[single_group + 1] - g_start;
        device float *group_out = batch_output + ulong(g_start) * ulong(tokens);
        auto group_tensor = tensor(
            group_out,
            dextents<int32_t, 2>(int(g_width), int(tokens)),
            array<int, 2>({1, int(g_width)}));
        destination.store(group_tensor.slice(row_start - int(g_start), token_start));
    } else {
        FOR_UNROLL (ushort i = 0; i < destination.get_capacity(); ++i) {
            if (!destination.is_valid_element(i)) {
                continue;
            }
            const auto at = destination.get_multidimensional_index(i);
            const uint out_row = uint(row_start) + uint(at[0]);
            const uint out_tok = uint(token_start) + uint(at[1]);
            if (out_row < out_dim && out_tok < tokens) {
                uint g = 0;
                FOR_UNROLL (short index = 1; index < 4; ++index) {
                    g += uint(uint(index) < group_count && out_row >= group_starts[index]);
                }
                const uint g_start = group_starts[g];
                const uint g_width = group_starts[g + 1] - g_start;
                const ulong idx = ulong(g_start) * ulong(tokens)
                    + ulong(out_tok) * ulong(g_width)
                    + ulong(out_row - g_start);
                batch_output[idx] = destination[i];
            }
        }
    }
}


// Exact-width speculative verification kernels. The split-K and
// multi-simdgroup layouts follow MTPLX/oMLX's skinny quantized-matmul work,
// adapted here for GGML Q4_K blocks and f32 activations.
template<
    typename block_q,
    short nl,
    void (*dequantize)(device const block_q *, short, thread half4x4 &),
    short m_rows,
    short k_parts>
kernel void dinf_tensor_qmatmul_verify_ksplit(
    device const uchar *weights [[buffer(0)]],
    device float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint &k_dim [[buffer(3)]],
    constant uint &out_dim [[buffer(4)]],
    constant uint &tokens [[buffer(5)]],
    constant uint &weight_row_bytes [[buffer(6)]],
    constant uint &relu_squared_epilogue [[buffer(7)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort simdgroup_index [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    constexpr short rows_per_tile = 4;
    constexpr short chunk_width = 16;
    constexpr short accumulator_count = rows_per_tile * m_rows;

    const int row_start = int(group.x) * rows_per_tile;
    const int chunk_count = int(k_dim) / chunk_width;
    const int chunks_per_part = (chunk_count + int(k_parts) - 1) / int(k_parts);
    const int chunk_begin = int(simdgroup_index) * chunks_per_part;
    const int chunk_end = min(chunk_count, chunk_begin + chunks_per_part);

    float accumulators[accumulator_count];
    FOR_UNROLL (short index = 0; index < accumulator_count; ++index) {
        accumulators[index] = 0.0f;
    }

    for (int chunk = chunk_begin + int(lane); chunk < chunk_end; chunk += 32) {
        const int k_base = chunk * chunk_width;
        const int block_index = chunk / int(nl);
        const short il = short(chunk % int(nl));
        half4x4 quantized[rows_per_tile];

        FOR_UNROLL (short output_row = 0; output_row < rows_per_tile; ++output_row) {
            const int row = row_start + int(output_row);
            if (row < int(out_dim)) {
                device const block_q *row_ptr =
                    (device const block_q *)(weights + ulong(weight_row_bytes) * ulong(row));
                dequantize(row_ptr + block_index, il, quantized[output_row]);
            } else {
                FOR_UNROLL (short k = 0; k < chunk_width; ++k) {
                    quantized[output_row][k / 4][k % 4] = 0.h;
                }
            }
        }

        FOR_UNROLL (short input_row = 0; input_row < m_rows; ++input_row) {
            FOR_UNROLL (short k = 0; k < chunk_width; ++k) {
                const float value = input[int(input_row) * int(k_dim) + k_base + int(k)];
                FOR_UNROLL (short output_row = 0; output_row < rows_per_tile; ++output_row) {
                    accumulators[output_row * m_rows + input_row] +=
                        value * float(quantized[output_row][k / 4][k % 4]);
                }
            }
        }
    }

    FOR_UNROLL (short index = 0; index < accumulator_count; ++index) {
        accumulators[index] = simd_sum(accumulators[index]);
    }

    threadgroup float partials[k_parts * accumulator_count];
    if (lane < accumulator_count) {
        partials[int(simdgroup_index) * accumulator_count + int(lane)] =
            accumulators[int(lane)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simdgroup_index == 0 && lane < accumulator_count) {
        float value = 0.0f;
        FOR_UNROLL (short part = 0; part < k_parts; ++part) {
            value += partials[part * accumulator_count + int(lane)];
        }
        const int output_row = int(lane) / int(m_rows);
        const int input_row = int(lane) - output_row * int(m_rows);
        if (row_start + output_row < int(out_dim) && input_row < int(tokens)) {
            if (relu_squared_epilogue != 0) {
                value = max(value, 0.0f);
                value *= value;
            }
            output[input_row * int(out_dim) + row_start + output_row] = value;
        }
    }
}

template<
    typename block_q,
    short nl,
    void (*dequantize)(device const block_q *, short, thread half4x4 &),
    short m_rows,
    short simdgroups>
kernel void dinf_tensor_qmatmul_verify_msg(
    device const uchar *weights [[buffer(0)]],
    device float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint &k_dim [[buffer(3)]],
    constant uint &out_dim [[buffer(4)]],
    constant uint &tokens [[buffer(5)]],
    constant uint &weight_row_bytes [[buffer(6)]],
    constant uint &relu_squared_epilogue [[buffer(7)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort simdgroup_index [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    constexpr short rows_per_simdgroup = 4;
    constexpr short chunk_width = 16;
    constexpr short accumulator_count = rows_per_simdgroup * m_rows;

    const int row_start =
        (int(group.x) * int(simdgroups) + int(simdgroup_index)) * rows_per_simdgroup;
    if (row_start >= int(out_dim)) {
        return;
    }

    float accumulators[accumulator_count];
    FOR_UNROLL (short index = 0; index < accumulator_count; ++index) {
        accumulators[index] = 0.0f;
    }

    const int chunk_count = int(k_dim) / chunk_width;
    for (int chunk = int(lane); chunk < chunk_count; chunk += 32) {
        const int k_base = chunk * chunk_width;
        const int block_index = chunk / int(nl);
        const short il = short(chunk % int(nl));
        half4x4 quantized[rows_per_simdgroup];

        FOR_UNROLL (short output_row = 0; output_row < rows_per_simdgroup; ++output_row) {
            const int row = row_start + int(output_row);
            if (row < int(out_dim)) {
                device const block_q *row_ptr =
                    (device const block_q *)(weights + ulong(weight_row_bytes) * ulong(row));
                dequantize(row_ptr + block_index, il, quantized[output_row]);
            } else {
                FOR_UNROLL (short k = 0; k < chunk_width; ++k) {
                    quantized[output_row][k / 4][k % 4] = 0.h;
                }
            }
        }

        FOR_UNROLL (short input_row = 0; input_row < m_rows; ++input_row) {
            FOR_UNROLL (short k = 0; k < chunk_width; ++k) {
                const float value = input[int(input_row) * int(k_dim) + k_base + int(k)];
                FOR_UNROLL (short output_row = 0; output_row < rows_per_simdgroup; ++output_row) {
                    accumulators[output_row * m_rows + input_row] +=
                        value * float(quantized[output_row][k / 4][k % 4]);
                }
            }
        }
    }

    FOR_UNROLL (short index = 0; index < accumulator_count; ++index) {
        accumulators[index] = simd_sum(accumulators[index]);
    }

    if (lane < accumulator_count) {
        const int output_row = int(lane) / int(m_rows);
        const int input_row = int(lane) - output_row * int(m_rows);
        if (row_start + output_row < int(out_dim) && input_row < int(tokens)) {
            float value = accumulators[int(lane)];
            if (relu_squared_epilogue != 0) {
                value = max(value, 0.0f);
                value *= value;
            }
            output[input_row * int(out_dim) + row_start + output_row] = value;
        }
    }
}

inline uint dinf_ksplit_output_index(
    uint token,
    uint row,
    uint out_dim,
    uint tokens,
    constant uint *group_starts,
    uint group_count) {
    if (group_count == 0) {
        return token * out_dim + row;
    }
    uint group = 0;
    FOR_UNROLL (short index = 1; index < 4; ++index) {
        group += uint(uint(index) < group_count && row >= group_starts[index]);
    }
    const uint start = group_starts[group];
    const uint width = group_starts[group + 1] - start;
    return start * tokens + token * width + row - start;
}

// Small verification batches do not expose enough output-row work to fill an
// M5-class GPU. Split K across eight simdgroups, then reduce their partials.
template<
    typename block_q,
    short nl,
    void (*dequantize)(device const block_q *, short, thread half4x4 &),
    short tile_tokens>
kernel void dinf_tensor_qmatmul_ksplit(
    device const uchar *weights [[buffer(0)]],
    device float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint &k_dim [[buffer(3)]],
    constant uint &out_dim [[buffer(4)]],
    constant uint &tokens [[buffer(5)]],
    constant uint &weight_row_bytes [[buffer(6)]],
    constant uint &relu_squared_epilogue [[buffer(7)]],
    constant uint *group_starts [[buffer(8)]],
    constant uint &group_count [[buffer(9)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort thread_index [[thread_index_in_threadgroup]],
    ushort simdgroup_index [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int tile_rows = 32;
    constexpr int tile_k = 16;
    constexpr int simdgroups = 8;
    threadgroup half weight_tiles[simdgroups][tile_k * tile_rows];
    threadgroup float partials[simdgroups][tile_tokens * tile_rows];

    const int row_start = int(group.x) * tile_rows;
    const int token_start = int(group.y) * tile_tokens;
    const int k_chunk = int(k_dim) / simdgroups;
    const int k_begin = int(simdgroup_index) * k_chunk;
    const int k_end = k_begin + k_chunk;
    auto input_tensor = tensor(
        input,
        dextents<int32_t, 2>(int(k_dim), int(tokens)),
        array<int, 2>({1, int(k_dim)}));
    auto weight_tile = tensor(
        weight_tiles[simdgroup_index],
        dextents<int32_t, 2>(tile_k, tile_rows));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            tile_tokens,
            tile_rows,
            tile_k,
            false,
            true,
            !is_same<block_q, block_q8_0>::value,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> matmul;
    auto destination = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor),
        decltype(weight_tile),
        float>();

    for (int loop_k = k_begin; loop_k < k_end; loop_k += tile_k) {
        const int row = int(lane);
        if (row_start + row < int(out_dim)) {
            const int block_index = loop_k / (tile_k * int(nl));
            const short il = short((loop_k / tile_k) % int(nl));
            device const block_q *row_ptr =
                (device const block_q *)(weights + ulong(weight_row_bytes) * ulong(row_start + row));
            half4x4 values;
            dequantize(row_ptr + block_index, il, values);
            FOR_UNROLL (short i = 0; i < tile_k; ++i) {
                weight_tiles[simdgroup_index][row * tile_k + i] =
                    values[i / 4][i % 4];
            }
        } else {
            FOR_UNROLL (short i = 0; i < tile_k; ++i) {
                weight_tiles[simdgroup_index][row * tile_k + i] = 0.h;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto input_slice = input_tensor.slice(loop_k, token_start);
        auto weight_slice = weight_tile.slice(0, 0);
        matmul.run(input_slice, weight_slice, destination);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto partial_tensor = tensor(
        partials[simdgroup_index],
        dextents<int32_t, 2>(tile_rows, tile_tokens),
        array<int, 2>({1, tile_rows}));
    destination.store(partial_tensor.slice(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int index = int(thread_index);
         index < tile_tokens * tile_rows;
         index += simdgroups * 32) {
        const int local_token = index / tile_rows;
        const int token = token_start + local_token;
        const int row = index - local_token * tile_rows;
        if (token < int(tokens) && row_start + row < int(out_dim)) {
            float value = 0.0f;
            FOR_UNROLL (short part = 0; part < simdgroups; ++part) {
                value += partials[part][index];
            }
            if (relu_squared_epilogue != 0) {
                value = max(value, 0.0f);
                value *= value;
            }
            const uint output_index = dinf_ksplit_output_index(
                uint(token), uint(row_start + row), out_dim, tokens, group_starts, group_count);
            output[output_index] = value;
        }
    }
}

template<
    typename block_q,
    short nl,
    void (*dequantize_pair)(
        device const block_q *,
        short,
        thread half4x4 &,
        thread half4x4 &),
    short tile_tokens,
    short split_parts,
    typename input_t = float>
kernel void dinf_tensor_qmatmul_ksplit_k32(
    device const uchar *weights [[buffer(0)]],
    device input_t *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint &k_dim [[buffer(3)]],
    constant uint &out_dim [[buffer(4)]],
    constant uint &tokens [[buffer(5)]],
    constant uint &weight_row_bytes [[buffer(6)]],
    constant uint &relu_squared_epilogue [[buffer(7)]],
    constant uint *group_starts [[buffer(8)]],
    constant uint &group_count [[buffer(9)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort thread_index [[thread_index_in_threadgroup]],
    ushort simdgroup_index [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int tile_rows = 32;
    constexpr int tile_k = 32;
    constexpr int simdgroups = split_parts;
    threadgroup half weight_tiles[simdgroups][tile_k * tile_rows];
    static_assert(simdgroups * tile_tokens * tile_rows * sizeof(float)
        <= sizeof(weight_tiles), "partials must fit in the weight tiles");
    threadgroup float (*partials)[tile_tokens * tile_rows] =
        (threadgroup float (*)[tile_tokens * tile_rows])&weight_tiles[0][0];

    const int row_start = int(group.x) * tile_rows;
    const int token_start = int(group.y) * tile_tokens;
    const int k_chunk = int(k_dim) / simdgroups;
    const int k_begin = int(simdgroup_index) * k_chunk;
    const int k_end = k_begin + k_chunk;
    auto input_tensor = tensor(
        input,
        dextents<int32_t, 2>(int(k_dim), int(tokens)),
        array<int, 2>({1, int(k_dim)}));
    auto weight_tile = tensor(
        weight_tiles[simdgroup_index],
        dextents<int32_t, 2>(tile_k, tile_rows));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            tile_tokens,
            tile_rows,
            tile_k,
            false,
            true,
            !is_same<block_q, block_q8_0>::value && !is_same<input_t, half>::value,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> matmul;
    auto destination = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor),
        decltype(weight_tile),
        float>();

    for (int loop_k = k_begin; loop_k < k_end; loop_k += tile_k) {
        const int row = int(lane);
        if (row_start + row < int(out_dim)) {
            const int block_index = loop_k / (16 * int(nl));
            const short il = short((loop_k / 16) % int(nl));
            device const block_q *row_ptr =
                (device const block_q *)(weights + ulong(weight_row_bytes) * ulong(row_start + row));
            half4x4 low;
            half4x4 high;
            dequantize_pair(row_ptr + block_index, il, low, high);
            threadgroup half4 *tile_row =
                (threadgroup half4 *)(weight_tiles[simdgroup_index] + row * tile_k);
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                tile_row[i] = low[i];
                tile_row[4 + i] = high[i];
            }
        } else {
            FOR_UNROLL (short i = 0; i < tile_k; ++i) {
                weight_tiles[simdgroup_index][row * tile_k + i] = 0.h;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto input_slice = input_tensor.slice(loop_k, token_start);
        auto weight_slice = weight_tile.slice(0, 0);
        matmul.run(input_slice, weight_slice, destination);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto partial_tensor = tensor(
        partials[simdgroup_index],
        dextents<int32_t, 2>(tile_rows, tile_tokens),
        array<int, 2>({1, tile_rows}));
    destination.store(partial_tensor.slice(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int index = int(thread_index);
         index < tile_tokens * tile_rows;
         index += simdgroups * 32) {
        const int local_token = index / tile_rows;
        const int token = token_start + local_token;
        const int row = index - local_token * tile_rows;
        if (token < int(tokens) && row_start + row < int(out_dim)) {
            float value = 0.0f;
            FOR_UNROLL (short part = 0; part < simdgroups; ++part) {
                value += partials[part][index];
            }
            if (relu_squared_epilogue != 0) {
                value = max(value, 0.0f);
                value *= value;
            }
            const uint output_index = dinf_ksplit_output_index(
                uint(token), uint(row_start + row), out_dim, tokens, group_starts, group_count);
            output[output_index] = value;
        }
    }
}

// Q4_K narrow-batch K-split with 64-value steps. The low and high nibbles of
// one 32-byte qs slice are adjacent 32-value sub-blocks, so each lane loads
// that slice once per step instead of once per nibble.
template<short tile_tokens, short split_parts, typename input_t>
kernel void dinf_tensor_qmatmul_q4k_ksplit_k64(
    device const uchar *weights [[buffer(0)]],
    device input_t *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint &k_dim [[buffer(3)]],
    constant uint &out_dim [[buffer(4)]],
    constant uint &tokens [[buffer(5)]],
    constant uint &weight_row_bytes [[buffer(6)]],
    constant uint &relu_squared_epilogue [[buffer(7)]],
    constant uint *group_starts [[buffer(8)]],
    constant uint &group_count [[buffer(9)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort thread_index [[thread_index_in_threadgroup]],
    ushort simdgroup_index [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int tile_rows = 32;
    constexpr int tile_k = 64;
    constexpr int simdgroups = split_parts;
    // Partials reuse the weight tiles after the K loop, which keeps
    // threadgroup memory low enough for more resident threadgroups.
    threadgroup half weight_tiles[simdgroups][tile_k * tile_rows];
    static_assert(simdgroups * tile_tokens * tile_rows * sizeof(float)
        <= sizeof(weight_tiles), "partials must fit in the weight tiles");
    threadgroup float (*partials)[tile_tokens * tile_rows] =
        (threadgroup float (*)[tile_tokens * tile_rows])&weight_tiles[0][0];

    const int row_start = int(group.x) * tile_rows;
    const int token_start = int(group.y) * tile_tokens;
    const int k_chunk = int(k_dim) / simdgroups;
    const int k_begin = int(simdgroup_index) * k_chunk;
    const int k_end = k_begin + k_chunk;
    auto input_tensor = tensor(
        input,
        dextents<int32_t, 2>(int(k_dim), int(tokens)),
        array<int, 2>({1, int(k_dim)}));
    auto weight_tile = tensor(
        weight_tiles[simdgroup_index],
        dextents<int32_t, 2>(tile_k, tile_rows));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            tile_tokens,
            tile_rows,
            tile_k,
            false,
            true,
            !is_same<input_t, half>::value,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> matmul;
    auto destination = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor),
        decltype(weight_tile),
        float>();

    const int row = int(lane);
    const bool valid_row = row_start + row < int(out_dim);
    device const block_q4_K *row_ptr = (device const block_q4_K *)(
        weights + ulong(weight_row_bytes) * ulong(valid_row ? row_start + row : 0));
    threadgroup half4 *tile_row =
        (threadgroup half4 *)(weight_tiles[simdgroup_index] + row * tile_k);
    if (!valid_row) {
        FOR_UNROLL (short i = 0; i < tile_k / 4; ++i) {
            tile_row[i] = half4(0.h);
        }
    }

    for (int loop_k = k_begin; loop_k < k_end; loop_k += tile_k) {
        if (valid_row) {
            device const block_q4_K *block = row_ptr + loop_k / QK_K;
            const short pair = short((loop_k % QK_K) / 64);
            device const uint4 *q = (device const uint4 *)(block->qs + pair * 32);
            const uint4 packed[2] = {q[0], q[1]};
            const uchar2 sc_low = get_scale_min_k4(pair * 2, 0, block->scales);
            const uchar2 sc_high = get_scale_min_k4(pair * 2, 1, block->scales);
            const float d = block->d;
            const float d16 = block->d / 16.h;
            const float dl_low = d * sc_low[0];
            const float ml_low = float(block->dmin) * sc_low[1];
            const float dl_high = d16 * sc_high[0];
            const float ml_high = float(block->dmin) * sc_high[1];
            FOR_UNROLL (short half_index = 0; half_index < 2; ++half_index) {
                FOR_UNROLL (short word = 0; word < 4; ++word) {
                    const uchar4 bytes = as_type<uchar4>(packed[half_index][word]);
                    tile_row[half_index * 4 + word] =
                        half4(dl_low * float4(bytes & uchar4(0x0F)) - ml_low);
                    tile_row[8 + half_index * 4 + word] =
                        half4(dl_high * float4(bytes & uchar4(0xF0)) - ml_high);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto input_slice = input_tensor.slice(loop_k, token_start);
        auto weight_slice = weight_tile.slice(0, 0);
        matmul.run(input_slice, weight_slice, destination);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto partial_tensor = tensor(
        partials[simdgroup_index],
        dextents<int32_t, 2>(tile_rows, tile_tokens),
        array<int, 2>({1, tile_rows}));
    destination.store(partial_tensor.slice(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int index = int(thread_index);
         index < tile_tokens * tile_rows;
         index += simdgroups * 32) {
        const int local_token = index / tile_rows;
        const int token = token_start + local_token;
        const int out_row = index - local_token * tile_rows;
        if (token < int(tokens) && row_start + out_row < int(out_dim)) {
            float value = 0.0f;
            FOR_UNROLL (short part = 0; part < simdgroups; ++part) {
                value += partials[part][index];
            }
            if (relu_squared_epilogue != 0) {
                value = max(value, 0.0f);
                value *= value;
            }
            const uint output_index = dinf_ksplit_output_index(
                uint(token), uint(row_start + out_row), out_dim, tokens, group_starts, group_count);
            output[output_index] = value;
        }
    }
}

// Fused Q4_K narrow-batch (B = 3..=8) K-split gate+up+activation (SwiGLU or
// NewGeGLU). Reuses each half-staged input tile across both gate and up rows
// and eliminates the separate elementwise activation launch and buffer.
template<bool is_gelu, short tile_tokens, short split_parts>
kernel void dinf_tensor_qmatmul_q4k_gated_ksplit_k64(
    device const uchar *weights [[buffer(0)]],
    device half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant uint &k_dim [[buffer(3)]],
    constant uint &intermediate_dim [[buffer(4)]],
    constant uint &tokens [[buffer(5)]],
    constant uint &weight_row_bytes [[buffer(6)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort thread_index [[thread_index_in_threadgroup]],
    ushort simdgroup_index [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int tile_rows = 32;
    constexpr int tile_k = 64;
    constexpr int simdgroups = split_parts;
    threadgroup float shared_raw[simdgroups * (tile_k * tile_rows / 2)];
    static_assert(2 * simdgroups * tile_tokens * tile_rows * sizeof(float)
        <= sizeof(shared_raw), "gate and up partials must fit in weight tiles");
    threadgroup half (*weight_tiles)[tile_k * tile_rows] =
        (threadgroup half (*)[tile_k * tile_rows])shared_raw;
    threadgroup float (*gate_partials)[tile_tokens * tile_rows] =
        (threadgroup float (*)[tile_tokens * tile_rows])shared_raw;
    threadgroup float (*up_partials)[tile_tokens * tile_rows] = gate_partials + simdgroups;

    const int row_start = int(group.x) * tile_rows;
    const int token_start = int(group.y) * tile_tokens;
    const int k_chunk = int(k_dim) / simdgroups;
    const int k_begin = int(simdgroup_index) * k_chunk;
    const int k_end = k_begin + k_chunk;
    auto input_tensor = tensor(
        input,
        dextents<int32_t, 2>(int(k_dim), int(tokens)),
        array<int, 2>({1, int(k_dim)}));
    auto weight_tile = tensor(
        weight_tiles[simdgroup_index],
        dextents<int32_t, 2>(tile_k, tile_rows));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            tile_tokens,
            tile_rows,
            tile_k,
            false,
            true,
            false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> matmul;
    auto gate_dest = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor),
        decltype(weight_tile),
        float>();
    auto up_dest = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor),
        decltype(weight_tile),
        float>();

    const int row = int(lane);
    const bool valid_row = row_start + row < int(intermediate_dim);
    device const block_q4_K *gate_row_ptr = (device const block_q4_K *)(
        weights + ulong(weight_row_bytes) * ulong(valid_row ? row_start + row : 0));
    device const block_q4_K *up_row_ptr = (device const block_q4_K *)(
        weights + ulong(weight_row_bytes) * ulong(valid_row ? row_start + row + int(intermediate_dim) : 0));
    threadgroup half4 *tile_row =
        (threadgroup half4 *)(weight_tiles[simdgroup_index] + row * tile_k);
    if (!valid_row) {
        FOR_UNROLL (short i = 0; i < tile_k / 4; ++i) {
            tile_row[i] = half4(0.h);
        }
    }

    for (int loop_k = k_begin; loop_k < k_end; loop_k += tile_k) {
        const short pair = short((loop_k % QK_K) / 64);
        const int blk_idx = loop_k / QK_K;
        if (valid_row) {
            device const block_q4_K *block = gate_row_ptr + blk_idx;
            device const uint4 *q = (device const uint4 *)(block->qs + pair * 32);
            const uint4 packed[2] = {q[0], q[1]};
            const uchar2 sc_low = get_scale_min_k4(pair * 2, 0, block->scales);
            const uchar2 sc_high = get_scale_min_k4(pair * 2, 1, block->scales);
            const float d = block->d;
            const float d16 = block->d / 16.h;
            const float dl_low = d * sc_low[0];
            const float ml_low = float(block->dmin) * sc_low[1];
            const float dl_high = d16 * sc_high[0];
            const float ml_high = float(block->dmin) * sc_high[1];
            FOR_UNROLL (short half_index = 0; half_index < 2; ++half_index) {
                FOR_UNROLL (short word = 0; word < 4; ++word) {
                    const uchar4 bytes = as_type<uchar4>(packed[half_index][word]);
                    tile_row[half_index * 4 + word] =
                        half4(dl_low * float4(bytes & uchar4(0x0F)) - ml_low);
                    tile_row[8 + half_index * 4 + word] =
                        half4(dl_high * float4(bytes & uchar4(0xF0)) - ml_high);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto input_slice = input_tensor.slice(loop_k, token_start);
        auto weight_slice = weight_tile.slice(0, 0);
        matmul.run(input_slice, weight_slice, gate_dest);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_row) {
            device const block_q4_K *block = up_row_ptr + blk_idx;
            device const uint4 *q = (device const uint4 *)(block->qs + pair * 32);
            const uint4 packed[2] = {q[0], q[1]};
            const uchar2 sc_low = get_scale_min_k4(pair * 2, 0, block->scales);
            const uchar2 sc_high = get_scale_min_k4(pair * 2, 1, block->scales);
            const float d = block->d;
            const float d16 = block->d / 16.h;
            const float dl_low = d * sc_low[0];
            const float ml_low = float(block->dmin) * sc_low[1];
            const float dl_high = d16 * sc_high[0];
            const float ml_high = float(block->dmin) * sc_high[1];
            FOR_UNROLL (short half_index = 0; half_index < 2; ++half_index) {
                FOR_UNROLL (short word = 0; word < 4; ++word) {
                    const uchar4 bytes = as_type<uchar4>(packed[half_index][word]);
                    tile_row[half_index * 4 + word] =
                        half4(dl_low * float4(bytes & uchar4(0x0F)) - ml_low);
                    tile_row[8 + half_index * 4 + word] =
                        half4(dl_high * float4(bytes & uchar4(0xF0)) - ml_high);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        matmul.run(input_slice, weight_slice, up_dest);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto gate_partial_tensor = tensor(
        gate_partials[simdgroup_index],
        dextents<int32_t, 2>(tile_rows, tile_tokens),
        array<int, 2>({1, tile_rows}));
    auto up_partial_tensor = tensor(
        up_partials[simdgroup_index],
        dextents<int32_t, 2>(tile_rows, tile_tokens),
        array<int, 2>({1, tile_rows}));
    gate_dest.store(gate_partial_tensor.slice(0, 0));
    up_dest.store(up_partial_tensor.slice(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int index = int(thread_index);
         index < tile_tokens * tile_rows;
         index += simdgroups * 32) {
        const int local_token = index / tile_rows;
        const int token = token_start + local_token;
        const int out_row = index - local_token * tile_rows;
        if (token < int(tokens) && row_start + out_row < int(intermediate_dim)) {
            float gate = 0.0f;
            float up = 0.0f;
            FOR_UNROLL (short part = 0; part < simdgroups; ++part) {
                gate += gate_partials[part][index];
                up += up_partials[part][index];
            }
            const float activated = is_gelu
                ? dinf_new_gelu(gate)
                : (gate / (1.0f + exp(-gate)));
            output[ulong(token) * ulong(intermediate_dim) + ulong(row_start + out_row)] =
                activated * up;
        }
    }
}

typedef decltype(dinf_tensor_qmatmul_q4k_ksplit_k64<8, 4, half>) q4k_ksplit_k64_t8_h_fn;
typedef decltype(dinf_tensor_qmatmul_q4k_ksplit_k64<16, 4, half>) q4k_ksplit_k64_t16_h_fn;
template [[host_name("dinf_tensor_qmatmul_q4k_ksplit_k64_t8_h")]] kernel q4k_ksplit_k64_t8_h_fn dinf_tensor_qmatmul_q4k_ksplit_k64<8, 4, half>;
template [[host_name("dinf_tensor_qmatmul_q4k_ksplit_k64_t16_h")]] kernel q4k_ksplit_k64_t16_h_fn dinf_tensor_qmatmul_q4k_ksplit_k64<16, 4, half>;
template [[host_name("dinf_tensor_qmatmul_q4k_swiglu_ksplit_k64_t8_h")]] kernel decltype(dinf_tensor_qmatmul_q4k_gated_ksplit_k64<false, 8, 4>) dinf_tensor_qmatmul_q4k_gated_ksplit_k64<false, 8, 4>;
template [[host_name("dinf_tensor_qmatmul_q4k_geglu_ksplit_k64_t8_h")]] kernel decltype(dinf_tensor_qmatmul_q4k_gated_ksplit_k64<true, 8, 4>) dinf_tensor_qmatmul_q4k_gated_ksplit_k64<true, 8, 4>;

typedef decltype(dinf_tensor_qmatmul_ksplit<block_q4_K, 16, dequantize_q4_K, 16>) q4k_ksplit_t16_fn;
typedef decltype(dinf_tensor_qmatmul_ksplit_k32<block_q4_K, 16, dequantize_q4_K_pair, 16, 4>) q4k_ksplit_k32_t16_fn;
typedef decltype(dinf_tensor_qmatmul_ksplit<block_q8_0, 2, dequantize_q8_0, 8>) q8_0_ksplit_t8_fn;
typedef decltype(dinf_tensor_qmatmul_ksplit_k32<block_q8_0, 2, dequantize_q8_0_pair, 8, 8>) q8_0_ksplit_k32_t8_fn;
typedef decltype(dinf_tensor_qmatmul_ksplit<block_q6_K, 16, dequantize_q6_K, 8>) q6k_ksplit_t8_fn;
typedef decltype(dinf_tensor_qmatmul_verify_ksplit<block_q4_K, 16, dequantize_q4_K, 3, 2>) q4k_verify_ks_m3_fn;
typedef decltype(dinf_tensor_qmatmul_verify_ksplit<block_q4_K, 16, dequantize_q4_K, 4, 2>) q4k_verify_ks_m4_fn;
typedef decltype(dinf_tensor_qmatmul_verify_ksplit<block_q4_K, 16, dequantize_q4_K, 5, 2>) q4k_verify_ks_m5_fn;
typedef decltype(dinf_tensor_qmatmul_verify_ksplit<block_q4_K, 16, dequantize_q4_K, 6, 2>) q4k_verify_ks_m6_fn;
typedef decltype(dinf_tensor_qmatmul_verify_ksplit<block_q4_K, 16, dequantize_q4_K, 7, 2>) q4k_verify_ks_m7_fn;
typedef decltype(dinf_tensor_qmatmul_verify_ksplit<block_q4_K, 16, dequantize_q4_K, 8, 2>) q4k_verify_ks_m8_fn;
typedef decltype(dinf_tensor_qmatmul_verify_msg<block_q4_K, 16, dequantize_q4_K, 3, 8>) q4k_verify_msg_m3_fn;
typedef decltype(dinf_tensor_qmatmul_verify_msg<block_q4_K, 16, dequantize_q4_K, 4, 8>) q4k_verify_msg_m4_fn;
typedef decltype(dinf_tensor_qmatmul_verify_msg<block_q4_K, 16, dequantize_q4_K, 5, 8>) q4k_verify_msg_m5_fn;
typedef decltype(dinf_tensor_qmatmul_verify_msg<block_q4_K, 16, dequantize_q4_K, 6, 8>) q4k_verify_msg_m6_fn;
typedef decltype(dinf_tensor_qmatmul_verify_msg<block_q4_K, 16, dequantize_q4_K, 7, 8>) q4k_verify_msg_m7_fn;
typedef decltype(dinf_tensor_qmatmul_verify_msg<block_q4_K, 16, dequantize_q4_K, 8, 8>) q4k_verify_msg_m8_fn;
typedef decltype(dinf_tensor_qmatmul<block_q4_K, 16, 8, dequantize_q4_K>) q4k_t8_fn;
typedef decltype(dinf_tensor_qmatmul<block_q4_0, 2, 8, dequantize_q4_0>) q4_0_t8_fn;
typedef decltype(dinf_tensor_qmatmul<block_q5_1, 2, 8, dequantize_q5_1>) q5_1_t8_fn;
typedef decltype(dinf_tensor_qmatmul<block_q8_0, 2, 8, dequantize_q8_0>) q8_0_t8_fn;
typedef decltype(dinf_tensor_qmatmul<block_q5_K, 16, 8, dequantize_q5_K>) q5k_t8_fn;
typedef decltype(dinf_tensor_qmatmul<block_q6_K, 16, 8, dequantize_q6_K>) q6k_t8_fn;
typedef decltype(dinf_tensor_qmatmul<block_q4_K, 16, 16, dequantize_q4_K>) q4k_t16_fn;
typedef decltype(dinf_tensor_qmatmul<block_q4_0, 2, 16, dequantize_q4_0>) q4_0_t16_fn;
typedef decltype(dinf_tensor_qmatmul<block_q5_1, 2, 16, dequantize_q5_1>) q5_1_t16_fn;
typedef decltype(dinf_tensor_qmatmul<block_q8_0, 2, 16, dequantize_q8_0>) q8_0_t16_fn;
typedef decltype(dinf_tensor_qmatmul<block_q5_K, 16, 16, dequantize_q5_K>) q5k_t16_fn;
typedef decltype(dinf_tensor_qmatmul<block_q6_K, 16, 16, dequantize_q6_K>) q6k_t16_fn;
typedef decltype(dinf_tensor_qmatmul<block_q4_K, 16, 32, dequantize_q4_K>) q4k_t32_fn;
typedef decltype(dinf_tensor_qmatmul<block_q4_0, 2, 32, dequantize_q4_0>) q4_0_t32_fn;
typedef decltype(dinf_tensor_qmatmul<block_q5_1, 2, 32, dequantize_q5_1>) q5_1_t32_fn;
typedef decltype(dinf_tensor_qmatmul<block_q8_0, 2, 32, dequantize_q8_0>) q8_0_t32_fn;
typedef decltype(dinf_tensor_qmatmul<block_q5_K, 16, 32, dequantize_q5_K>) q5k_t32_fn;
typedef decltype(dinf_tensor_qmatmul<block_q6_K, 16, 32, dequantize_q6_K>) q6k_t32_fn;
typedef decltype(dinf_tensor_qmatmul<block_q4_K, 16, 64, dequantize_q4_K>) q4k_t64_fn;
typedef decltype(dinf_tensor_qmatmul<block_q4_0, 2, 64, dequantize_q4_0>) q4_0_t64_fn;
typedef decltype(dinf_tensor_qmatmul<block_q5_1, 2, 64, dequantize_q5_1>) q5_1_t64_fn;
typedef decltype(dinf_tensor_qmatmul<block_q8_0, 2, 64, dequantize_q8_0>) q8_0_t64_fn;
typedef decltype(dinf_tensor_qmatmul<block_q5_K, 16, 64, dequantize_q5_K>) q5k_t64_fn;
typedef decltype(dinf_tensor_qmatmul<block_q6_K, 16, 64, dequantize_q6_K>) q6k_t64_fn;
typedef decltype(dinf_tensor_qmatmul<block_q4_K, 16, 128, dequantize_q4_K>) q4k_t128_fn;
typedef decltype(dinf_tensor_qmatmul<block_q4_0, 2, 128, dequantize_q4_0>) q4_0_t128_fn;
typedef decltype(dinf_tensor_qmatmul<block_q5_1, 2, 128, dequantize_q5_1>) q5_1_t128_fn;
typedef decltype(dinf_tensor_qmatmul<block_q8_0, 2, 128, dequantize_q8_0>) q8_0_t128_fn;
typedef decltype(dinf_tensor_qmatmul<block_q5_K, 16, 128, dequantize_q5_K>) q5k_t128_fn;
typedef decltype(dinf_tensor_qmatmul<block_q6_K, 16, 128, dequantize_q6_K>) q6k_t128_fn;
typedef decltype(dinf_tensor_qmatmul<block_q4_K, 16, 64, dequantize_q4_K, 4, dequantize_q4_K_pair>) q4k_t64_w4_fn;

template [[host_name("dinf_tensor_qmatmul_q4k_t64_w4")]] kernel q4k_t64_w4_fn dinf_tensor_qmatmul<block_q4_K, 16, 64, dequantize_q4_K, 4, dequantize_q4_K_pair>;

template [[host_name("dinf_tensor_qmatmul_q4k_ksplit_t16")]] kernel q4k_ksplit_t16_fn dinf_tensor_qmatmul_ksplit<block_q4_K, 16, dequantize_q4_K, 16>;
template [[host_name("dinf_tensor_qmatmul_q4k_ksplit_k32_t16")]] kernel q4k_ksplit_k32_t16_fn dinf_tensor_qmatmul_ksplit_k32<block_q4_K, 16, dequantize_q4_K_pair, 16, 4>;
typedef decltype(dinf_tensor_qmatmul_ksplit_k32<block_q5_K, 16, dequantize_q5_K_pair, 8, 8, half>) q5k_ksplit_k32_t8_h_fn;
template [[host_name("dinf_tensor_qmatmul_q5k_ksplit_k32_t8_h")]] kernel q5k_ksplit_k32_t8_h_fn dinf_tensor_qmatmul_ksplit_k32<block_q5_K, 16, dequantize_q5_K_pair, 8, 8, half>;
typedef decltype(dinf_tensor_qmatmul_ksplit_k32<block_q6_K, 16, dequantize_q6_K_pair, 8, 8, half>) q6k_ksplit_k32_t8_h_fn;
template [[host_name("dinf_tensor_qmatmul_q6k_ksplit_k32_t8_h")]] kernel q6k_ksplit_k32_t8_h_fn dinf_tensor_qmatmul_ksplit_k32<block_q6_K, 16, dequantize_q6_K_pair, 8, 8, half>;
template [[host_name("dinf_tensor_qmatmul_q8_0_ksplit_t8")]] kernel q8_0_ksplit_t8_fn dinf_tensor_qmatmul_ksplit<block_q8_0, 2, dequantize_q8_0, 8>;
template [[host_name("dinf_tensor_qmatmul_q8_0_ksplit_k32_t8")]] kernel q8_0_ksplit_k32_t8_fn dinf_tensor_qmatmul_ksplit_k32<block_q8_0, 2, dequantize_q8_0_pair, 8, 8>;
template [[host_name("dinf_tensor_qmatmul_q6k_ksplit_t8")]] kernel q6k_ksplit_t8_fn dinf_tensor_qmatmul_ksplit<block_q6_K, 16, dequantize_q6_K, 8>;
template [[host_name("dinf_tensor_qmatmul_q4k_verify_ks_m3")]] kernel q4k_verify_ks_m3_fn dinf_tensor_qmatmul_verify_ksplit<block_q4_K, 16, dequantize_q4_K, 3, 2>;
template [[host_name("dinf_tensor_qmatmul_q4k_verify_ks_m4")]] kernel q4k_verify_ks_m4_fn dinf_tensor_qmatmul_verify_ksplit<block_q4_K, 16, dequantize_q4_K, 4, 2>;
template [[host_name("dinf_tensor_qmatmul_q4k_verify_ks_m5")]] kernel q4k_verify_ks_m5_fn dinf_tensor_qmatmul_verify_ksplit<block_q4_K, 16, dequantize_q4_K, 5, 2>;
template [[host_name("dinf_tensor_qmatmul_q4k_verify_ks_m6")]] kernel q4k_verify_ks_m6_fn dinf_tensor_qmatmul_verify_ksplit<block_q4_K, 16, dequantize_q4_K, 6, 2>;
template [[host_name("dinf_tensor_qmatmul_q4k_verify_ks_m7")]] kernel q4k_verify_ks_m7_fn dinf_tensor_qmatmul_verify_ksplit<block_q4_K, 16, dequantize_q4_K, 7, 2>;
template [[host_name("dinf_tensor_qmatmul_q4k_verify_ks_m8")]] kernel q4k_verify_ks_m8_fn dinf_tensor_qmatmul_verify_ksplit<block_q4_K, 16, dequantize_q4_K, 8, 2>;
template [[host_name("dinf_tensor_qmatmul_q4k_verify_msg_m3")]] kernel q4k_verify_msg_m3_fn dinf_tensor_qmatmul_verify_msg<block_q4_K, 16, dequantize_q4_K, 3, 8>;
template [[host_name("dinf_tensor_qmatmul_q4k_verify_msg_m4")]] kernel q4k_verify_msg_m4_fn dinf_tensor_qmatmul_verify_msg<block_q4_K, 16, dequantize_q4_K, 4, 8>;
template [[host_name("dinf_tensor_qmatmul_q4k_verify_msg_m5")]] kernel q4k_verify_msg_m5_fn dinf_tensor_qmatmul_verify_msg<block_q4_K, 16, dequantize_q4_K, 5, 8>;
template [[host_name("dinf_tensor_qmatmul_q4k_verify_msg_m6")]] kernel q4k_verify_msg_m6_fn dinf_tensor_qmatmul_verify_msg<block_q4_K, 16, dequantize_q4_K, 6, 8>;
template [[host_name("dinf_tensor_qmatmul_q4k_verify_msg_m7")]] kernel q4k_verify_msg_m7_fn dinf_tensor_qmatmul_verify_msg<block_q4_K, 16, dequantize_q4_K, 7, 8>;
template [[host_name("dinf_tensor_qmatmul_q4k_verify_msg_m8")]] kernel q4k_verify_msg_m8_fn dinf_tensor_qmatmul_verify_msg<block_q4_K, 16, dequantize_q4_K, 8, 8>;
template [[host_name("dinf_tensor_qmatmul_q4k_t8")]] kernel q4k_t8_fn dinf_tensor_qmatmul<block_q4_K, 16, 8, dequantize_q4_K>;
template [[host_name("dinf_tensor_qmatmul_q4_0_t8")]] kernel q4_0_t8_fn dinf_tensor_qmatmul<block_q4_0, 2, 8, dequantize_q4_0>;
template [[host_name("dinf_tensor_qmatmul_q5_1_t8")]] kernel q5_1_t8_fn dinf_tensor_qmatmul<block_q5_1, 2, 8, dequantize_q5_1>;
template [[host_name("dinf_tensor_qmatmul_q8_0_t8")]] kernel q8_0_t8_fn dinf_tensor_qmatmul<block_q8_0, 2, 8, dequantize_q8_0>;
template [[host_name("dinf_tensor_qmatmul_q5k_t8")]] kernel q5k_t8_fn dinf_tensor_qmatmul<block_q5_K, 16, 8, dequantize_q5_K>;
template [[host_name("dinf_tensor_qmatmul_q6k_t8")]] kernel q6k_t8_fn dinf_tensor_qmatmul<block_q6_K, 16, 8, dequantize_q6_K>;
template [[host_name("dinf_tensor_qmatmul_q4k_t16")]] kernel q4k_t16_fn dinf_tensor_qmatmul<block_q4_K, 16, 16, dequantize_q4_K>;
template [[host_name("dinf_tensor_qmatmul_q4_0_t16")]] kernel q4_0_t16_fn dinf_tensor_qmatmul<block_q4_0, 2, 16, dequantize_q4_0>;
template [[host_name("dinf_tensor_qmatmul_q5_1_t16")]] kernel q5_1_t16_fn dinf_tensor_qmatmul<block_q5_1, 2, 16, dequantize_q5_1>;
template [[host_name("dinf_tensor_qmatmul_q8_0_t16")]] kernel q8_0_t16_fn dinf_tensor_qmatmul<block_q8_0, 2, 16, dequantize_q8_0>;
template [[host_name("dinf_tensor_qmatmul_q5k_t16")]] kernel q5k_t16_fn dinf_tensor_qmatmul<block_q5_K, 16, 16, dequantize_q5_K>;
template [[host_name("dinf_tensor_qmatmul_q6k_t16")]] kernel q6k_t16_fn dinf_tensor_qmatmul<block_q6_K, 16, 16, dequantize_q6_K>;
template [[host_name("dinf_tensor_qmatmul_q4k_t32")]] kernel q4k_t32_fn dinf_tensor_qmatmul<block_q4_K, 16, 32, dequantize_q4_K>;
template [[host_name("dinf_tensor_qmatmul_q4_0_t32")]] kernel q4_0_t32_fn dinf_tensor_qmatmul<block_q4_0, 2, 32, dequantize_q4_0>;
template [[host_name("dinf_tensor_qmatmul_q5_1_t32")]] kernel q5_1_t32_fn dinf_tensor_qmatmul<block_q5_1, 2, 32, dequantize_q5_1>;
template [[host_name("dinf_tensor_qmatmul_q8_0_t32")]] kernel q8_0_t32_fn dinf_tensor_qmatmul<block_q8_0, 2, 32, dequantize_q8_0>;
template [[host_name("dinf_tensor_qmatmul_q5k_t32")]] kernel q5k_t32_fn dinf_tensor_qmatmul<block_q5_K, 16, 32, dequantize_q5_K>;
template [[host_name("dinf_tensor_qmatmul_q6k_t32")]] kernel q6k_t32_fn dinf_tensor_qmatmul<block_q6_K, 16, 32, dequantize_q6_K>;
template [[host_name("dinf_tensor_qmatmul_q4k_t64")]] kernel q4k_t64_fn dinf_tensor_qmatmul<block_q4_K, 16, 64, dequantize_q4_K>;
template [[host_name("dinf_tensor_qmatmul_q4_0_t64")]] kernel q4_0_t64_fn dinf_tensor_qmatmul<block_q4_0, 2, 64, dequantize_q4_0>;
template [[host_name("dinf_tensor_qmatmul_q5_1_t64")]] kernel q5_1_t64_fn dinf_tensor_qmatmul<block_q5_1, 2, 64, dequantize_q5_1>;
template [[host_name("dinf_tensor_qmatmul_q8_0_t64")]] kernel q8_0_t64_fn dinf_tensor_qmatmul<block_q8_0, 2, 64, dequantize_q8_0>;
template [[host_name("dinf_tensor_qmatmul_q5k_t64")]] kernel q5k_t64_fn dinf_tensor_qmatmul<block_q5_K, 16, 64, dequantize_q5_K>;
template [[host_name("dinf_tensor_qmatmul_q6k_t64")]] kernel q6k_t64_fn dinf_tensor_qmatmul<block_q6_K, 16, 64, dequantize_q6_K>;
template [[host_name("dinf_tensor_qmatmul_q4k_t128")]] kernel q4k_t128_fn dinf_tensor_qmatmul<block_q4_K, 16, 128, dequantize_q4_K>;
template [[host_name("dinf_tensor_qmatmul_q4_0_t128")]] kernel q4_0_t128_fn dinf_tensor_qmatmul<block_q4_0, 2, 128, dequantize_q4_0>;
template [[host_name("dinf_tensor_qmatmul_q5_1_t128")]] kernel q5_1_t128_fn dinf_tensor_qmatmul<block_q5_1, 2, 128, dequantize_q5_1>;
template [[host_name("dinf_tensor_qmatmul_q8_0_t128")]] kernel q8_0_t128_fn dinf_tensor_qmatmul<block_q8_0, 2, 128, dequantize_q8_0>;
template [[host_name("dinf_tensor_qmatmul_q5k_t128")]] kernel q5k_t128_fn dinf_tensor_qmatmul<block_q5_K, 16, 128, dequantize_q5_K>;
template [[host_name("dinf_tensor_qmatmul_q6k_t128")]] kernel q6k_t128_fn dinf_tensor_qmatmul<block_q6_K, 16, 128, dequantize_q6_K>;
typedef decltype(dinf_tensor_qmatmul_half_input<block_q8_0, 2, 64, dequantize_q8_0>) q8_0_h64_fn;
typedef decltype(dinf_tensor_qmatmul_half_input<block_q8_0, 2, 128, dequantize_q8_0>) q8_0_h128_fn;
template [[host_name("dinf_tensor_qmatmul_q8_0_h64")]] kernel q8_0_h64_fn dinf_tensor_qmatmul_half_input<block_q8_0, 2, 64, dequantize_q8_0>;
// Narrow tiles of the same kernel: per-row results match the wide tiles, so
// prompt batches of any size agree (see dispatch_tensor_qmatmul).
template [[host_name("dinf_tensor_qmatmul_q8_0_h8")]] kernel decltype(dinf_tensor_qmatmul_half_input<block_q8_0, 2, 8, dequantize_q8_0>) dinf_tensor_qmatmul_half_input<block_q8_0, 2, 8, dequantize_q8_0>;
template [[host_name("dinf_tensor_qmatmul_q8_0_h16")]] kernel decltype(dinf_tensor_qmatmul_half_input<block_q8_0, 2, 16, dequantize_q8_0>) dinf_tensor_qmatmul_half_input<block_q8_0, 2, 16, dequantize_q8_0>;
template [[host_name("dinf_tensor_qmatmul_q8_0_h32")]] kernel decltype(dinf_tensor_qmatmul_half_input<block_q8_0, 2, 32, dequantize_q8_0>) dinf_tensor_qmatmul_half_input<block_q8_0, 2, 32, dequantize_q8_0>;
template [[host_name("dinf_tensor_qmatmul_q8_0_h128")]] kernel q8_0_h128_fn dinf_tensor_qmatmul_half_input<block_q8_0, 2, 128, dequantize_q8_0>;

template [[host_name("dinf_tensor_qmatmul_q4k_k64_h32")]] kernel decltype(dinf_tensor_qmatmul_q4k_k64_half<32>) dinf_tensor_qmatmul_q4k_k64_half<32>;
template [[host_name("dinf_tensor_qmatmul_q4k_k64_h64")]] kernel decltype(dinf_tensor_qmatmul_q4k_k64_half<64>) dinf_tensor_qmatmul_q4k_k64_half<64>;
template [[host_name("dinf_tensor_qmatmul_q4k_k64_h128")]] kernel decltype(dinf_tensor_qmatmul_q4k_k64_half<128>) dinf_tensor_qmatmul_q4k_k64_half<128>;

template [[host_name("dinf_tensor_qmatmul_q4k_swiglu_k64_h32")]] kernel decltype(dinf_tensor_qmatmul_q4k_swiglu_half<32, false>) dinf_tensor_qmatmul_q4k_swiglu_half<32, false>;
template [[host_name("dinf_tensor_qmatmul_q4k_swiglu_k64_h64")]] kernel decltype(dinf_tensor_qmatmul_q4k_swiglu_half<64, false>) dinf_tensor_qmatmul_q4k_swiglu_half<64, false>;
template [[host_name("dinf_tensor_qmatmul_q4k_swiglu_k64_h128")]] kernel decltype(dinf_tensor_qmatmul_q4k_swiglu_half<128, false>) dinf_tensor_qmatmul_q4k_swiglu_half<128, false>;

template [[host_name("dinf_tensor_qmatmul_q4k_geglu_k64_h32")]] kernel decltype(dinf_tensor_qmatmul_q4k_swiglu_half<32, true>) dinf_tensor_qmatmul_q4k_swiglu_half<32, true>;
template [[host_name("dinf_tensor_qmatmul_q4k_geglu_k64_h64")]] kernel decltype(dinf_tensor_qmatmul_q4k_swiglu_half<64, true>) dinf_tensor_qmatmul_q4k_swiglu_half<64, true>;
template [[host_name("dinf_tensor_qmatmul_q4k_geglu_k64_h128")]] kernel decltype(dinf_tensor_qmatmul_q4k_swiglu_half<128, true>) dinf_tensor_qmatmul_q4k_swiglu_half<128, true>;

template [[host_name("dinf_tensor_qmatmul_q8_0_k64_h8")]] kernel decltype(dinf_tensor_qmatmul_pair_k64_half<block_q8_0, 2, 8, dequantize_q8_0_pair>) dinf_tensor_qmatmul_pair_k64_half<block_q8_0, 2, 8, dequantize_q8_0_pair>;
template [[host_name("dinf_tensor_qmatmul_q8_0_k64_h16")]] kernel decltype(dinf_tensor_qmatmul_pair_k64_half<block_q8_0, 2, 16, dequantize_q8_0_pair>) dinf_tensor_qmatmul_pair_k64_half<block_q8_0, 2, 16, dequantize_q8_0_pair>;
template [[host_name("dinf_tensor_qmatmul_q8_0_k64_h32")]] kernel decltype(dinf_tensor_qmatmul_pair_k64_half<block_q8_0, 2, 32, dequantize_q8_0_pair>) dinf_tensor_qmatmul_pair_k64_half<block_q8_0, 2, 32, dequantize_q8_0_pair>;
template [[host_name("dinf_tensor_qmatmul_q8_0_k64_h64")]] kernel decltype(dinf_tensor_qmatmul_pair_k64_half<block_q8_0, 2, 64, dequantize_q8_0_pair>) dinf_tensor_qmatmul_pair_k64_half<block_q8_0, 2, 64, dequantize_q8_0_pair>;
template [[host_name("dinf_tensor_qmatmul_q8_0_k64_h128")]] kernel decltype(dinf_tensor_qmatmul_pair_k64_half<block_q8_0, 2, 128, dequantize_q8_0_pair>) dinf_tensor_qmatmul_pair_k64_half<block_q8_0, 2, 128, dequantize_q8_0_pair>;

template [[host_name("dinf_tensor_qmatmul_q8_0_k64_g_h8")]] kernel decltype(dinf_tensor_qmatmul_pair_k64_half_grouped<block_q8_0, 2, 8, dequantize_q8_0_pair>) dinf_tensor_qmatmul_pair_k64_half_grouped<block_q8_0, 2, 8, dequantize_q8_0_pair>;
template [[host_name("dinf_tensor_qmatmul_q8_0_k64_g_h16")]] kernel decltype(dinf_tensor_qmatmul_pair_k64_half_grouped<block_q8_0, 2, 16, dequantize_q8_0_pair>) dinf_tensor_qmatmul_pair_k64_half_grouped<block_q8_0, 2, 16, dequantize_q8_0_pair>;
template [[host_name("dinf_tensor_qmatmul_q8_0_k64_g_h32")]] kernel decltype(dinf_tensor_qmatmul_pair_k64_half_grouped<block_q8_0, 2, 32, dequantize_q8_0_pair>) dinf_tensor_qmatmul_pair_k64_half_grouped<block_q8_0, 2, 32, dequantize_q8_0_pair>;
template [[host_name("dinf_tensor_qmatmul_q8_0_k64_g_h64")]] kernel decltype(dinf_tensor_qmatmul_pair_k64_half_grouped<block_q8_0, 2, 64, dequantize_q8_0_pair>) dinf_tensor_qmatmul_pair_k64_half_grouped<block_q8_0, 2, 64, dequantize_q8_0_pair>;
template [[host_name("dinf_tensor_qmatmul_q8_0_k64_g_h128")]] kernel decltype(dinf_tensor_qmatmul_pair_k64_half_grouped<block_q8_0, 2, 128, dequantize_q8_0_pair>) dinf_tensor_qmatmul_pair_k64_half_grouped<block_q8_0, 2, 128, dequantize_q8_0_pair>;

template [[host_name("dinf_tensor_qmatmul_q5k_k64_h32")]] kernel decltype(dinf_tensor_qmatmul_pair_k64_half<block_q5_K, 16, 32, dequantize_q5_K_pair>) dinf_tensor_qmatmul_pair_k64_half<block_q5_K, 16, 32, dequantize_q5_K_pair>;
template [[host_name("dinf_tensor_qmatmul_q5k_k64_h64")]] kernel decltype(dinf_tensor_qmatmul_pair_k64_half<block_q5_K, 16, 64, dequantize_q5_K_pair>) dinf_tensor_qmatmul_pair_k64_half<block_q5_K, 16, 64, dequantize_q5_K_pair>;
template [[host_name("dinf_tensor_qmatmul_q5k_k64_h128")]] kernel decltype(dinf_tensor_qmatmul_pair_k64_half<block_q5_K, 16, 128, dequantize_q5_K_pair>) dinf_tensor_qmatmul_pair_k64_half<block_q5_K, 16, 128, dequantize_q5_K_pair>;

template [[host_name("dinf_tensor_qmatmul_q6k_k64_h32")]] kernel decltype(dinf_tensor_qmatmul_pair_k64_half<block_q6_K, 16, 32, dequantize_q6_K_pair>) dinf_tensor_qmatmul_pair_k64_half<block_q6_K, 16, 32, dequantize_q6_K_pair>;
template [[host_name("dinf_tensor_qmatmul_q6k_k64_h64")]] kernel decltype(dinf_tensor_qmatmul_pair_k64_half<block_q6_K, 16, 64, dequantize_q6_K_pair>) dinf_tensor_qmatmul_pair_k64_half<block_q6_K, 16, 64, dequantize_q6_K_pair>;
template [[host_name("dinf_tensor_qmatmul_q6k_k64_h128")]] kernel decltype(dinf_tensor_qmatmul_pair_k64_half<block_q6_K, 16, 128, dequantize_q6_K_pair>) dinf_tensor_qmatmul_pair_k64_half<block_q6_K, 16, 128, dequantize_q6_K_pair>;

template [[host_name("dinf_tensor_qmatmul_bf16_h128")]] kernel decltype(dinf_tensor_qmatmul_half_input<block_bf16_rows, 2, 128, dequantize_bf16_rows>) dinf_tensor_qmatmul_half_input<block_bf16_rows, 2, 128, dequantize_bf16_rows>;
"#;

type PipelineCache = HashMap<(DeviceId, &'static str), Option<ComputePipeline>>;

static PIPELINES: OnceLock<Mutex<PipelineCache>> = OnceLock::new();
const VERIFY_TILE_TOKENS: usize = 8;
const TINY_TILE_TOKENS: usize = 16;
const SMALL_TILE_TOKENS: usize = 32;
const MEDIUM_TILE_TOKENS: usize = 64;
const LARGE_TILE_TOKENS: usize = 128;
const MIN_TENSOR_TOKENS: usize = 8;
const MIN_Q4K_VERIFY_TOKENS: usize = 3;
const MAX_Q4K_VERIFY_TOKENS: usize = 6;
const MIN_Q4K_KSPLIT_TOKENS: usize = 7;
const Q4K_VERIFY_MIN_OUT: usize = 4096;
const Q4K_VERIFY_MSG_MIN_OUT: usize = 100_000;
const Q8_KSPLIT_MIN_OUT: usize = 512;
const Q6_KSPLIT_MIN_OUT: usize = 512;
const Q6_KSPLIT_MAX_OUT: usize = 8192;
const Q4K_VERIFY_K_PARTS: usize = 2;
const Q4K_VERIFY_MSG_SIMDGROUPS: usize = 8;

// Shared draft verification sends full eight-row tiles. The F32 Q4 verifier,
// which has no multi-block kernel, must never be asked to take one.
const _: () = assert!(MAX_Q4K_VERIFY_TOKENS < VERIFY_TILE_TOKENS);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MetalTensorProfile {
    Default,
    PreM5,
}

impl MetalTensorProfile {
    fn from_device_name(name: &str) -> Self {
        if matches!(apple_soc_generation(name), Some(1..=4)) {
            Self::PreM5
        } else {
            Self::Default
        }
    }

    fn uses_tensor_batch(self, tokens: usize) -> bool {
        // Pre-M5 Apple GPUs implement Metal 4 tensor operations without the
        // per-GPU-core Neural Accelerators introduced with M5. The tensor
        // kernels still win for narrow DFlash verification batches, but lose
        // decisively to Candle's legacy quantized GEMM for longer prompts.
        self != Self::PreM5 || tokens <= VERIFY_TILE_TOKENS
    }

    fn preferred_speculative_block_size(self, maximum: usize) -> usize {
        if self == Self::PreM5 {
            maximum.min(7)
        } else {
            maximum
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::PreM5 => "pre-m5-hybrid",
        }
    }
}

fn apple_soc_generation(name: &str) -> Option<u8> {
    let generation = name.strip_prefix("Apple M")?.split_whitespace().next()?;
    generation.parse().ok()
}

fn metal_tensor_profile(device: &Device) -> Result<MetalTensorProfile> {
    if !device.is_metal() {
        return Ok(MetalTensorProfile::Default);
    }
    let device = device.as_metal_device()?;
    Ok(MetalTensorProfile::from_device_name(
        &device.metal_device().as_ref().name().to_string(),
    ))
}

fn active_pre_m5_tensor_profile(device: &Device) -> Result<bool> {
    Ok(supports_metal_tensor(device)? && uses_pre_m5_decode_profile(device)?)
}

fn uses_pre_m5_decode_profile(device: &Device) -> Result<bool> {
    Ok(device.is_metal() && metal_tensor_profile(device)? == MetalTensorProfile::PreM5)
}

pub(super) fn preferred_speculative_block_size(device: &Device, maximum: usize) -> Result<usize> {
    if active_pre_m5_tensor_profile(device)? {
        Ok(MetalTensorProfile::PreM5.preferred_speculative_block_size(maximum))
    } else {
        Ok(maximum)
    }
}

fn q4k_verify_kernel_name(tokens: usize, msg: bool) -> Option<&'static str> {
    match (tokens, msg) {
        (3, false) => Some("dinf_tensor_qmatmul_q4k_verify_ks_m3"),
        (4, false) => Some("dinf_tensor_qmatmul_q4k_verify_ks_m4"),
        (5, false) => Some("dinf_tensor_qmatmul_q4k_verify_ks_m5"),
        (6, false) => Some("dinf_tensor_qmatmul_q4k_verify_ks_m6"),
        (3, true) => Some("dinf_tensor_qmatmul_q4k_verify_msg_m3"),
        (4, true) => Some("dinf_tensor_qmatmul_q4k_verify_msg_m4"),
        (5, true) => Some("dinf_tensor_qmatmul_q4k_verify_msg_m5"),
        (6, true) => Some("dinf_tensor_qmatmul_q4k_verify_msg_m6"),
        _ => None,
    }
}

fn tile_tokens(tokens: usize) -> usize {
    match tokens {
        ..=VERIFY_TILE_TOKENS => VERIFY_TILE_TOKENS,
        9..=TINY_TILE_TOKENS => TINY_TILE_TOKENS,
        17..=SMALL_TILE_TOKENS => SMALL_TILE_TOKENS,
        33..=MEDIUM_TILE_TOKENS => MEDIUM_TILE_TOKENS,
        _ => LARGE_TILE_TOKENS,
    }
}

fn kernel_name(dtype: GgmlDType, tile_tokens: usize) -> Result<&'static str> {
    match (dtype, tile_tokens) {
        (GgmlDType::Q4_0, VERIFY_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q4_0_t8"),
        (GgmlDType::Q5_1, VERIFY_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q5_1_t8"),
        (GgmlDType::Q8_0, VERIFY_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q8_0_t8"),
        (GgmlDType::Q4K, VERIFY_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q4k_t8"),
        (GgmlDType::Q5K, VERIFY_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q5k_t8"),
        (GgmlDType::Q6K, VERIFY_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q6k_t8"),
        (GgmlDType::Q4_0, TINY_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q4_0_t16"),
        (GgmlDType::Q5_1, TINY_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q5_1_t16"),
        (GgmlDType::Q8_0, TINY_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q8_0_t16"),
        (GgmlDType::Q4K, TINY_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q4k_t16"),
        (GgmlDType::Q5K, TINY_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q5k_t16"),
        (GgmlDType::Q6K, TINY_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q6k_t16"),
        (GgmlDType::Q4_0, SMALL_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q4_0_t32"),
        (GgmlDType::Q5_1, SMALL_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q5_1_t32"),
        (GgmlDType::Q8_0, SMALL_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q8_0_t32"),
        (GgmlDType::Q4K, SMALL_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q4k_t32"),
        (GgmlDType::Q5K, SMALL_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q5k_t32"),
        (GgmlDType::Q6K, SMALL_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q6k_t32"),
        (GgmlDType::Q4_0, MEDIUM_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q4_0_t64"),
        (GgmlDType::Q5_1, MEDIUM_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q5_1_t64"),
        (GgmlDType::Q8_0, MEDIUM_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q8_0_t64"),
        (GgmlDType::Q4K, MEDIUM_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q4k_t64"),
        (GgmlDType::Q5K, MEDIUM_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q5k_t64"),
        (GgmlDType::Q6K, MEDIUM_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q6k_t64"),
        (GgmlDType::Q4_0, LARGE_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q4_0_t128"),
        (GgmlDType::Q5_1, LARGE_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q5_1_t128"),
        (GgmlDType::Q8_0, LARGE_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q8_0_t128"),
        (GgmlDType::Q4K, LARGE_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q4k_t128"),
        (GgmlDType::Q5K, LARGE_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q5k_t128"),
        (GgmlDType::Q6K, LARGE_TILE_TOKENS) => Ok("dinf_tensor_qmatmul_q6k_t128"),
        (_, tile_tokens)
            if !matches!(
                tile_tokens,
                VERIFY_TILE_TOKENS
                    | TINY_TILE_TOKENS
                    | SMALL_TILE_TOKENS
                    | MEDIUM_TILE_TOKENS
                    | LARGE_TILE_TOKENS
            ) =>
        {
            candle_core::bail!("unsupported Metal tensor token tile {tile_tokens}")
        }
        (other, _) => {
            candle_core::bail!("Metal tensor quantized matmul does not support {other:?}")
        }
    }
}

fn pipeline(
    device: &candle_core::MetalDevice,
    dtype: GgmlDType,
    tile_tokens: usize,
) -> Result<Option<ComputePipeline>> {
    let name = kernel_name(dtype, tile_tokens)?;
    named_pipeline(device, name)
}

fn named_pipeline(
    device: &candle_core::MetalDevice,
    name: &'static str,
) -> Result<Option<ComputePipeline>> {
    let key = (device.id(), name);
    let pipelines = PIPELINES.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(pipeline) = pipelines.lock().unwrap().get(&key) {
        return Ok(pipeline.clone());
    }
    let compiled = (|| -> Result<ComputePipeline> {
        let options = MTLCompileOptions::new();
        options.setLanguageVersion(MTLLanguageVersion::Version4_0);
        let library = device
            .metal_device()
            .new_library_with_source(TENSOR_QMATMUL_MSL, Some(&options))
            .map_err(candle_core::Error::wrap)?;
        let function = library
            .get_function(name, None)
            .map_err(candle_core::Error::wrap)?;
        device
            .metal_device()
            .new_compute_pipeline_state_with_function(&function)
            .map_err(candle_core::Error::wrap)
    })();
    match compiled {
        Ok(pipeline) => {
            pipelines
                .lock()
                .unwrap()
                .insert(key, Some(pipeline.clone()));
            Ok(Some(pipeline))
        }
        Err(error) => {
            tracing::warn!(
                kernel = name,
                %error,
                "Metal 4 tensor matmul unavailable; using Candle"
            );
            pipelines.lock().unwrap().insert(key, None);
            Ok(None)
        }
    }
}

fn supports_metal_tensor(device: &Device) -> Result<bool> {
    if !device.is_metal() {
        return Ok(false);
    }
    let device = device.as_metal_device()?;
    Ok(device
        .metal_device()
        .as_ref()
        .supportsFamily(MTLGPUFamily::Metal4))
}

/// Tensor-operation attention pays off only with the per-core Neural
/// Accelerators introduced with M5.
pub(crate) fn supports_tensor_batch_attention(device: &Device) -> Result<bool> {
    Ok(supports_metal_tensor(device)?
        && metal_tensor_profile(device)? == MetalTensorProfile::Default)
}

pub(crate) fn supports_metal_tensor_qmatmul(device: &Device) -> Result<bool> {
    supports_metal_tensor(device)
}

#[derive(Clone)]
pub(crate) struct MetalTensorQMatMul {
    weights: Tensor,
    dtype: GgmlDType,
    out_dim: usize,
    in_dim: usize,
    output_groups: Option<Arc<[usize]>>,
    profile: MetalTensorProfile,
    prefill_weight_reuse: bool,
}

impl MetalTensorQMatMul {
    /// Raw Q4_0 Metal weight buffer `(weights_u8, out_dim, in_dim)` when this
    /// projection is Q4_0, for single-token fused matvec paths.
    pub(super) fn q4_0_weights(&self) -> Option<(&Tensor, usize, usize)> {
        if self.dtype == GgmlDType::Q4_0 {
            Some((&self.weights, self.out_dim, self.in_dim))
        } else {
            None
        }
    }

    /// Raw Q8_0 Metal weight buffer `(weights_u8, out_dim, in_dim)` when this
    /// projection is Q8_0, for single-token fused matvec + softcap paths.
    pub(super) fn q8_0_weights(&self) -> Option<(&Tensor, usize, usize)> {
        if self.dtype == GgmlDType::Q8_0 {
            Some((&self.weights, self.out_dim, self.in_dim))
        } else {
            None
        }
    }

    /// Decode independent rows with the scalar F32 reduction in one GPU
    /// dispatch. Small generic GEMMs round through half and waste tile work.
    pub(super) fn forward_decode_rows(&self, input: &Tensor) -> Result<Tensor> {
        // Pre-M5's Q6 single-row override uses a different reduction. Preserve
        // it per row instead of silently switching math when requests join.
        if self.profile == MetalTensorProfile::PreM5
            && self.dtype == GgmlDType::Q6K
            && matches!(input.rank(), 2 | 3)
            && (input.rank() == 2 || input.dim(0)? == 1)
            && input.dim(D::Minus2)? > 1
        {
            let outputs = (0..input.dim(D::Minus2)?)
                .map(|row| self.forward(&input.narrow(D::Minus2, row, 1)?))
                .collect::<Result<Vec<_>>>()?;
            return Tensor::cat(&outputs, D::Minus2);
        }
        self.weights.apply_op2_no_bwd(
            &input.contiguous()?,
            &TensorQMatMul {
                dtype: self.dtype,
                out_dim: self.out_dim,
                in_dim: self.in_dim,
                preferred_tile_tokens: None,
                relu_squared_epilogue: false,
                output_groups: None,
                profile: self.profile,
                prefill_weight_reuse: self.prefill_weight_reuse,
                decode_rows: true,
            },
        )
    }

    pub(super) fn try_from_qtensor(packed: Arc<QTensor>, device: &Device) -> Result<Option<Self>> {
        let profile = metal_tensor_profile(device)?;
        let validation_tile = if profile == MetalTensorProfile::PreM5 {
            VERIFY_TILE_TOKENS
        } else {
            LARGE_TILE_TOKENS
        };
        if !supports_metal_tensor(device)? || kernel_name(packed.dtype(), validation_tile).is_err()
        {
            return Ok(None);
        }
        if pipeline(device.as_metal_device()?, packed.dtype(), validation_tile)?.is_none() {
            return Ok(None);
        }
        if packed.dtype() == GgmlDType::Q4K {
            let _ = named_pipeline(
                device.as_metal_device()?,
                "dinf_tensor_qmatmul_q4k_ksplit_k32_t16",
            )?;
            let _ = named_pipeline(
                device.as_metal_device()?,
                "dinf_tensor_qmatmul_q4k_ksplit_t16",
            )?;
        }
        if packed.dtype() == GgmlDType::Q8_0 {
            let _ = named_pipeline(
                device.as_metal_device()?,
                "dinf_tensor_qmatmul_q8_0_ksplit_k32_t8",
            )?;
        }
        if profile == MetalTensorProfile::PreM5 && packed.dtype() == GgmlDType::Q6K {
            let _ = named_pipeline(device.as_metal_device()?, "dinf_scalar_q6k_r2_sg2")?;
        }
        let (out_dim, in_dim) = packed.shape().dims2()?;
        if profile == MetalTensorProfile::PreM5
            && packed.dtype() == GgmlDType::Q8_0
            && in_dim == 4096
            && matches!(out_dim, 2560 | 4096)
        {
            let _ = named_pipeline(
                device.as_metal_device()?,
                "dinf_scalar_q8_0_residual_r4_sg2",
            )?;
        }
        if !in_dim.is_multiple_of(packed.dtype().block_size()) {
            return Ok(None);
        }
        let expected = out_dim * in_dim / packed.dtype().block_size() * packed.dtype().type_size();
        let weights = match crate::gguf_loader::tensor_source::with_bytes(&packed, |raw| {
            (raw.len() == expected)
                .then(|| Tensor::from_raw_buffer(raw, DType::U8, &[raw.len()], device))
        }) {
            Some(Some(weights)) => weights?,
            _ => {
                let raw = packed.data()?.into_owned();
                if raw.len() != expected {
                    candle_core::bail!(
                        "packed tensor storage has {} bytes, expected {expected}",
                        raw.len()
                    )
                }
                let raw_len = raw.len();
                Tensor::from_vec(raw, raw_len, device)?
            }
        };
        let dtype = packed.dtype();
        Ok(Some(Self {
            weights,
            dtype,
            out_dim,
            in_dim,
            output_groups: None,
            profile,
            prefill_weight_reuse: true,
        }))
    }

    /// Wrap packed GGML rows that are already resident on `device` (for
    /// example a native kernel's copy) without copying them.
    pub(super) fn try_from_raw(
        weights: &Tensor,
        dtype: GgmlDType,
        out_dim: usize,
        in_dim: usize,
        device: &Device,
    ) -> Result<Option<Self>> {
        let profile = metal_tensor_profile(device)?;
        if !supports_metal_tensor(device)?
            || kernel_name(dtype, LARGE_TILE_TOKENS).is_err()
            || pipeline(device.as_metal_device()?, dtype, LARGE_TILE_TOKENS)?.is_none()
            || !in_dim.is_multiple_of(dtype.block_size())
            || weights.dtype() != DType::U8
            || !weights.is_contiguous()
            || !weights.device().same_device(device)
            || weights.elem_count() != out_dim * in_dim / dtype.block_size() * dtype.type_size()
        {
            return Ok(None);
        }
        Ok(Some(Self {
            weights: weights.clone(),
            dtype,
            out_dim,
            in_dim,
            output_groups: None,
            profile,
            prefill_weight_reuse: true,
        }))
    }

    pub(super) fn try_from_qtensors(
        packed: &[Arc<QTensor>],
        device: &Device,
    ) -> Result<Option<Self>> {
        let Some(first) = packed.first() else {
            return Ok(None);
        };
        let profile = metal_tensor_profile(device)?;
        let validation_tile = if profile == MetalTensorProfile::PreM5 {
            VERIFY_TILE_TOKENS
        } else {
            LARGE_TILE_TOKENS
        };
        let dtype = first.dtype();
        if packed.len() < 2
            || !supports_metal_tensor(device)?
            || kernel_name(dtype, validation_tile).is_err()
            || packed.iter().any(|tensor| tensor.dtype() != dtype)
        {
            return Ok(None);
        }
        if pipeline(device.as_metal_device()?, dtype, validation_tile)?.is_none() {
            return Ok(None);
        }
        if dtype == GgmlDType::Q4K {
            let _ = named_pipeline(
                device.as_metal_device()?,
                "dinf_tensor_qmatmul_q4k_ksplit_k32_t16",
            )?;
            let _ = named_pipeline(
                device.as_metal_device()?,
                "dinf_tensor_qmatmul_q4k_ksplit_t16",
            )?;
        }
        if dtype == GgmlDType::Q8_0 {
            let _ = named_pipeline(
                device.as_metal_device()?,
                "dinf_tensor_qmatmul_q8_0_ksplit_k32_t8",
            )?;
        }
        if profile == MetalTensorProfile::PreM5 && dtype == GgmlDType::Q6K {
            let _ = named_pipeline(device.as_metal_device()?, "dinf_scalar_q6k_r2_sg2")?;
        }

        let mut in_dim = None;
        let mut out_dim = 0usize;
        let mut expected_bytes = 0usize;
        let mut output_groups = Vec::with_capacity(packed.len());
        for tensor in packed {
            let (tensor_out, tensor_in) = tensor.shape().dims2()?;
            if in_dim.is_some_and(|width| width != tensor_in)
                || !tensor_in.is_multiple_of(dtype.block_size())
            {
                return Ok(None);
            }
            in_dim = Some(tensor_in);
            out_dim = out_dim
                .checked_add(tensor_out)
                .ok_or_else(|| candle_core::Error::Msg("grouped output width overflow".into()))?;
            output_groups.push(tensor_out);
            expected_bytes = expected_bytes
                .checked_add(tensor_out * tensor_in / dtype.block_size() * dtype.type_size())
                .ok_or_else(|| candle_core::Error::Msg("grouped weight size overflow".into()))?;
        }
        let in_dim = in_dim.unwrap();
        let weights = match grouped_from_tensor_source(packed, expected_bytes, device)? {
            Some(weights) => weights,
            None => {
                let mut raw = Vec::with_capacity(expected_bytes);
                for tensor in packed {
                    let bytes = tensor.data()?;
                    raw.extend_from_slice(bytes.as_ref());
                }
                if raw.len() != expected_bytes {
                    candle_core::bail!(
                        "grouped packed tensor storage has {} bytes, expected {expected_bytes}",
                        raw.len()
                    )
                }
                let raw_len = raw.len();
                Tensor::from_vec(raw, raw_len, device)?
            }
        };
        Ok(Some(Self {
            weights,
            dtype,
            out_dim,
            in_dim,
            output_groups: Some(output_groups.into()),
            profile,
            prefill_weight_reuse: true,
        }))
    }

    pub(super) fn profile_label(&self) -> &'static str {
        self.profile.label()
    }

    pub(super) fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.forward_with_tile(input, None)
    }

    pub(super) fn forward_verify_groups(&self, input: &Tensor) -> Result<Option<Vec<Tensor>>> {
        if SPECULATIVE_VERIFY.get() {
            return self.forward_groups(input);
        }
        self.forward_prefill_groups(input)
    }

    /// Run a grouped Q8_0 prompt projection directly into contiguous per-group
    /// planes using the same half-activation tensor GEMM as ungrouped prefill,
    /// avoiding post-GEMM narrow/contiguous copies while keeping prompt outputs
    /// chunk-size invariant.
    pub(super) fn forward_prefill_groups(&self, input: &Tensor) -> Result<Option<Vec<Tensor>>> {
        let Some(groups) = self.output_groups.as_deref() else {
            return Ok(None);
        };
        self.forward_prefill_planes(input, groups)
    }

    /// [`Self::forward_prefill_groups`] with the output rows cut into `groups`
    /// consecutive widths, for weights that were loaded as one matrix too.
    pub(super) fn forward_prefill_planes(
        &self,
        input: &Tensor,
        groups: &[usize],
    ) -> Result<Option<Vec<Tensor>>> {
        if self.profile != MetalTensorProfile::Default
            || self.dtype != GgmlDType::Q8_0
            || !self.in_dim.is_multiple_of(64)
            || !input.device().is_metal()
            || input.dtype() != DType::F32
            || input.rank() != 3
            || !(2..=4).contains(&groups.len())
            || groups.iter().sum::<usize>() != self.out_dim
        {
            return Ok(None);
        }
        let (batch, tokens, in_dim) = input.dims3()?;
        if batch != 1 || tokens < 2 || in_dim != self.in_dim {
            return Ok(None);
        }
        let device = input.device().as_metal_device()?;
        if grouped_q8_half_input_pipeline(device, tile_tokens(tokens))?.is_none() {
            return Ok(None);
        }
        let output = self.weights.apply_op2_no_bwd(
            &input.contiguous()?,
            &TensorQMatMul {
                dtype: self.dtype,
                out_dim: self.out_dim,
                in_dim: self.in_dim,
                preferred_tile_tokens: None,
                relu_squared_epilogue: false,
                output_groups: Some(groups.into()),
                profile: self.profile,
                prefill_weight_reuse: self.prefill_weight_reuse,
                decode_rows: false,
            },
        )?;
        let output = output.flatten_all()?;
        let mut offset = 0usize;
        let mut tensors = Vec::with_capacity(groups.len());
        for &width in groups {
            let elements = tokens * width;
            tensors.push(
                output
                    .narrow(0, offset, elements)?
                    .reshape((1, tokens, width))?,
            );
            offset += elements;
        }
        Ok(Some(tensors))
    }

    pub(super) fn forward_groups(&self, input: &Tensor) -> Result<Option<Vec<Tensor>>> {
        let Some(groups) = self.output_groups.as_deref() else {
            return Ok(None);
        };
        if input.rank() == 3 && input.dims3()?.1 != VERIFY_TILE_TOKENS {
            return self.forward_prefill_groups(input);
        }
        if self.profile == MetalTensorProfile::PreM5
            || self.dtype != GgmlDType::Q8_0
            || self.out_dim < Q8_KSPLIT_MIN_OUT
            || !self.in_dim.is_multiple_of(8 * 16)
            || !input.device().is_metal()
            || input.dtype() != DType::F32
            || input.rank() != 3
            || input.dims3()?.0 != 1
            || input.dims3()?.1 != VERIFY_TILE_TOKENS
            || !(2..=4).contains(&groups.len())
            || groups.iter().sum::<usize>() != self.out_dim
        {
            return Ok(None);
        }
        let kernel = if self.in_dim.is_multiple_of(8 * 32) {
            "dinf_tensor_qmatmul_q8_0_ksplit_k32_t8"
        } else {
            "dinf_tensor_qmatmul_q8_0_ksplit_t8"
        };
        if named_pipeline(input.device().as_metal_device()?, kernel)?.is_none() {
            return Ok(None);
        }
        let output = self.weights.apply_op2_no_bwd(
            &input.contiguous()?,
            &TensorQMatMul {
                dtype: self.dtype,
                out_dim: self.out_dim,
                in_dim: self.in_dim,
                preferred_tile_tokens: None,
                relu_squared_epilogue: false,
                output_groups: self.output_groups.clone(),
                profile: self.profile,
                prefill_weight_reuse: self.prefill_weight_reuse,
                decode_rows: false,
            },
        )?;
        let output = output.flatten_all()?;
        let mut offset = 0usize;
        let mut tensors = Vec::with_capacity(groups.len());
        for &width in groups {
            let elements = VERIFY_TILE_TOKENS * width;
            tensors.push(output.narrow(0, offset, elements)?.reshape((
                1,
                VERIFY_TILE_TOKENS,
                width,
            ))?);
            offset += elements;
        }
        Ok(Some(tensors))
    }

    /// Run one packed homogeneous projection for a single decode token and
    /// return zero-copy views for its logical output groups.
    pub(super) fn forward_single_token_groups(
        &self,
        input: &Tensor,
    ) -> Result<Option<Vec<Tensor>>> {
        let Some(groups) = self.output_groups.as_deref() else {
            return Ok(None);
        };
        let input_dims = input.dims();
        let tokens = input_dims
            .get(input_dims.len().saturating_sub(2))
            .copied()
            .unwrap_or(0);
        let batch = input_dims[..input_dims.len().saturating_sub(2)]
            .iter()
            .product::<usize>();
        if tokens != 1
            || batch != 1
            || !matches!(input.rank(), 2 | 3)
            || groups.iter().sum::<usize>() != self.out_dim
        {
            return Ok(None);
        }

        let output = self.forward(input)?.flatten_all()?;
        let mut offset = 0usize;
        let mut outputs = Vec::with_capacity(groups.len());
        for &width in groups {
            let mut shape = input_dims.to_vec();
            *shape.last_mut().unwrap() = width;
            outputs.push(
                output
                    .narrow(0, offset, width)?
                    .reshape(Shape::from(shape))?,
            );
            offset += width;
        }
        Ok(Some(outputs))
    }

    /// Fuse equal-width packed Q4_K (all Metal GPUs) or Q6_K (pre-M5) gate/up
    /// projections with SwiGLU for a single decode token.
    pub(super) fn forward_swiglu(&self, input: &Tensor) -> Result<Option<Tensor>> {
        self.forward_scalar_gated(input, false)
    }

    /// Fuse equal-width packed Q4_K gate/up projections with NewGeGLU for a
    /// single decode token.
    pub(super) fn forward_geglu(&self, input: &Tensor) -> Result<Option<Tensor>> {
        self.forward_scalar_gated(input, true)
    }

    fn forward_scalar_gated(&self, input: &Tensor, is_gelu: bool) -> Result<Option<Tensor>> {
        let Some(groups) = self.output_groups.as_deref() else {
            return Ok(None);
        };
        let dims = input.dims();
        let tokens = dims.get(dims.len().saturating_sub(2)).copied().unwrap_or(0);
        let batch = dims[..dims.len().saturating_sub(2)]
            .iter()
            .product::<usize>();
        let supported_dtype = match self.dtype {
            GgmlDType::Q4K => true,
            GgmlDType::Q6K => !is_gelu && self.profile == MetalTensorProfile::PreM5 && tokens == 1,
            _ => false,
        };
        let valid_tokens = tokens == 1
            || (self.dtype == GgmlDType::Q4K
                && self.profile == MetalTensorProfile::Default
                && (2..=8).contains(&tokens));
        if !supported_dtype
            || !self.in_dim.is_multiple_of(self.dtype.block_size())
            || groups.len() != 2
            || groups[0] != groups[1]
            || groups[0] * 2 != self.out_dim
            || !valid_tokens
            || batch != 1
            || !matches!(input.rank(), 2 | 3)
            || !input.device().is_metal()
            || input.dtype() != DType::F32
        {
            return Ok(None);
        }
        let kernel = match (self.dtype, is_gelu, tokens) {
            (GgmlDType::Q4K, false, 1) => "dinf_scalar_q4k_swiglu_r2_sg4",
            (GgmlDType::Q4K, true, 1) => "dinf_scalar_q4k_geglu_r1_sg4",
            (GgmlDType::Q4K, false, 2) => "dinf_scalar_q4k_swiglu_batch_r1_sg4_2",
            (GgmlDType::Q4K, false, 3..=8) => "dinf_tensor_qmatmul_q4k_swiglu_ksplit_k64_t8_h",
            (GgmlDType::Q4K, true, 2) => "dinf_scalar_q4k_geglu_batch_r1_sg4_2",
            (GgmlDType::Q4K, true, 3..=8) => "dinf_tensor_qmatmul_q4k_geglu_ksplit_k64_t8_h",
            (GgmlDType::Q6K, false, 1) => "dinf_scalar_q6k_swiglu_r2_sg2",
            _ => unreachable!(),
        };
        if named_pipeline(input.device().as_metal_device()?, kernel)?.is_none() {
            return Ok(None);
        }
        let output = self.weights.apply_op2_no_bwd(
            &input.contiguous()?,
            &FusedScalarSwiGlu {
                dtype: self.dtype,
                in_dim: self.in_dim,
                intermediate_dim: groups[0],
                is_gelu,
            },
        )?;
        Ok(Some(output))
    }

    /// Fuse equal-width packed Q4_K `[gate; up]` prefill projections with
    /// SwiGLU directly into F16 activations for a downstream half-input
    /// `down_proj` on Metal 4 Apple Silicon GPUs.
    pub(super) fn forward_swiglu_half(&self, input: &Tensor) -> Result<Option<Tensor>> {
        self.forward_gated_half(input, false)
    }

    /// Fuse equal-width packed Q4_K `[gate; up]` prefill projections with
    /// NewGeGLU directly into F16 activations for a downstream half-input
    /// `down_proj`.
    pub(super) fn forward_geglu_half(&self, input: &Tensor) -> Result<Option<Tensor>> {
        self.forward_gated_half(input, true)
    }

    fn forward_gated_half(&self, input: &Tensor, is_gelu: bool) -> Result<Option<Tensor>> {
        let Some(groups) = self.output_groups.as_deref() else {
            return Ok(None);
        };
        if self.profile != MetalTensorProfile::Default
            || self.dtype != GgmlDType::Q4K
            || !self.in_dim.is_multiple_of(GgmlDType::Q4K.block_size())
            || groups.len() != 2
            || groups[0] != groups[1]
            || groups[0] * 2 != self.out_dim
            || !input.device().is_metal()
            || input.dtype() != DType::F32
            || input.rank() != 3
        {
            return Ok(None);
        }
        let (batch, tokens, in_dim) = input.dims3()?;
        if batch != 1 || tokens < SMALL_TILE_TOKENS || in_dim != self.in_dim {
            return Ok(None);
        }
        let tile_tokens = tile_tokens(tokens);
        let kernel = match (tile_tokens, is_gelu) {
            (SMALL_TILE_TOKENS, false) => "dinf_tensor_qmatmul_q4k_swiglu_k64_h32",
            (MEDIUM_TILE_TOKENS, false) => "dinf_tensor_qmatmul_q4k_swiglu_k64_h64",
            (LARGE_TILE_TOKENS, false) => "dinf_tensor_qmatmul_q4k_swiglu_k64_h128",
            (SMALL_TILE_TOKENS, true) => "dinf_tensor_qmatmul_q4k_geglu_k64_h32",
            (MEDIUM_TILE_TOKENS, true) => "dinf_tensor_qmatmul_q4k_geglu_k64_h64",
            (LARGE_TILE_TOKENS, true) => "dinf_tensor_qmatmul_q4k_geglu_k64_h128",
            _ => return Ok(None),
        };
        if named_pipeline(input.device().as_metal_device()?, kernel)?.is_none()
            || named_pipeline(input.device().as_metal_device()?, "dinf_cast_f32_f16")?.is_none()
        {
            return Ok(None);
        }
        let output = self.weights.apply_op2_no_bwd(
            &input.contiguous()?,
            &FusedPrefillQ4kSwiGluHalf {
                in_dim: self.in_dim,
                intermediate_dim: groups[0],
                tile_tokens,
                kernel,
            },
        )?;
        Ok(Some(output))
    }

    /// True if `forward_half_input` can consume pre-cast F16 activations
    /// directly without an intermediate `dinf_cast_f32_f16` pass.
    pub(super) fn supports_half_input(&self, tokens: usize) -> bool {
        self.profile == MetalTensorProfile::Default
            && self.output_groups.is_none()
            && tokens >= SMALL_TILE_TOKENS
            && self.in_dim.is_multiple_of(64)
            && matches!(
                self.dtype,
                GgmlDType::Q4K | GgmlDType::Q5K | GgmlDType::Q6K | GgmlDType::Q8_0
            )
    }

    /// Run a half-input prefill projection directly from F16 activations
    /// (such as the output of `forward_swiglu_half`) into F32 outputs.
    pub(super) fn forward_half_input(&self, input: &Tensor) -> Result<Option<Tensor>> {
        if !input.device().is_metal() || input.dtype() != DType::F16 || input.rank() != 3 {
            return Ok(None);
        }
        let (batch, tokens, in_dim) = input.dims3()?;
        if batch != 1 || in_dim != self.in_dim || !self.supports_half_input(tokens) {
            return Ok(None);
        }
        let tile_tokens = tile_tokens(tokens);
        if half_input_pipeline(
            input.device().as_metal_device()?,
            self.dtype,
            self.in_dim,
            tile_tokens,
            false,
        )?
        .is_none()
        {
            return Ok(None);
        }
        let output = self.weights.apply_op2_no_bwd(
            &input.contiguous()?,
            &HalfInputTensorQMatMul {
                dtype: self.dtype,
                out_dim: self.out_dim,
                in_dim: self.in_dim,
                tile_tokens,
            },
        )?;
        Ok(Some(output))
    }

    /// Fuse a single-token Q6_K projection with the following residual add on
    /// pre-M5 Apple GPUs. Unsupported shapes retain the ordinary matmul/add
    /// path so this optimization never changes model compatibility.
    pub(super) fn forward_residual(
        &self,
        input: &Tensor,
        residual: &Tensor,
    ) -> Result<Option<Tensor>> {
        let input_dims = input.dims();
        let residual_dims = residual.dims();
        let tokens = input_dims
            .get(input_dims.len().saturating_sub(2))
            .copied()
            .unwrap_or(0);
        let batch = input_dims[..input_dims.len().saturating_sub(2)]
            .iter()
            .product::<usize>();
        if self.profile != MetalTensorProfile::PreM5
            || self.dtype != GgmlDType::Q6K
            || self.output_groups.is_some()
            || tokens != 1
            || batch != 1
            || !matches!(input.rank(), 2 | 3)
            || residual.rank() != input.rank()
            || input_dims.last().copied() != Some(self.in_dim)
            || residual_dims.last().copied() != Some(self.out_dim)
            || input_dims[..input_dims.len().saturating_sub(1)]
                != residual_dims[..residual_dims.len().saturating_sub(1)]
            || !input.device().is_metal()
            || !residual.device().is_metal()
            || input.dtype() != DType::F32
            || residual.dtype() != DType::F32
        {
            return Ok(None);
        }
        if named_pipeline(
            input.device().as_metal_device()?,
            "dinf_scalar_q6k_residual_r2_sg2",
        )?
        .is_none()
        {
            return Ok(None);
        }
        let input = input.contiguous()?;
        let residual = residual.contiguous()?;
        let output = self.weights.apply_op3_no_bwd(
            &input,
            &residual,
            &FusedQ6KResidual {
                in_dim: self.in_dim,
                out_dim: self.out_dim,
            },
        )?;
        Ok(Some(output))
    }

    /// Fuse the Q8_0 DeltaNet output projection with its residual add during
    /// single-token decode. The following RMSNorm remains a separate kernel;
    /// this path is retained only when the combined end-to-end sequence wins.
    pub(super) fn forward_qwen35_ssm_residual(
        &self,
        input: &Tensor,
        residual: &Tensor,
    ) -> Result<Option<Tensor>> {
        let input_dims = input.dims();
        let residual_dims = residual.dims();
        let tokens = input_dims
            .get(input_dims.len().saturating_sub(2))
            .copied()
            .unwrap_or(0);
        let batch = input_dims[..input_dims.len().saturating_sub(2)]
            .iter()
            .product::<usize>();
        if self.profile != MetalTensorProfile::PreM5
            || self.dtype != GgmlDType::Q8_0
            || self.output_groups.is_some()
            || self.in_dim != 4096
            || !matches!(self.out_dim, 2560 | 4096)
            || tokens != 1
            || batch != 1
            || !matches!(input.rank(), 2 | 3)
            || residual.rank() != input.rank()
            || input_dims.last().copied() != Some(self.in_dim)
            || residual_dims.last().copied() != Some(self.out_dim)
            || input_dims[..input_dims.len().saturating_sub(1)]
                != residual_dims[..residual_dims.len().saturating_sub(1)]
            || !input.device().is_metal()
            || !residual.device().is_metal()
            || input.dtype() != DType::F32
            || residual.dtype() != DType::F32
        {
            return Ok(None);
        }
        if named_pipeline(
            input.device().as_metal_device()?,
            "dinf_scalar_q8_0_residual_r4_sg2",
        )?
        .is_none()
        {
            return Ok(None);
        }
        let input = input.contiguous()?;
        let residual = residual.contiguous()?;
        let output = self.weights.apply_op3_no_bwd(
            &input,
            &residual,
            &FusedQ8Residual {
                in_dim: self.in_dim,
                out_dim: self.out_dim,
            },
        )?;
        Ok(Some(output))
    }

    pub(super) fn forward_relu_squared(&self, input: &Tensor) -> Result<Tensor> {
        let dims = input.dims();
        let tokens = dims.get(dims.len().saturating_sub(2)).copied().unwrap_or(0);
        let batch = dims[..dims.len().saturating_sub(2)]
            .iter()
            .product::<usize>();
        if input.rank() == 3
            && batch == 1
            && self.profile.uses_tensor_batch(tokens)
            && (tokens >= MIN_TENSOR_TOKENS
                || (self.dtype == GgmlDType::Q4K
                    && (tokens >= MIN_Q4K_KSPLIT_TOKENS
                        || ((MIN_Q4K_VERIFY_TOKENS..=MAX_Q4K_VERIFY_TOKENS).contains(&tokens)
                            && self.out_dim >= Q4K_VERIFY_MIN_OUT))))
        {
            match self.forward_with_tile_and_epilogue(input, None, true) {
                Ok(output) => return Ok(output),
                Err(error) => {
                    tracing::debug!(
                        %error,
                        "fused ReLU-squared Metal matmul unavailable; using unfused fallback"
                    );
                }
            }
        }

        let output = self.forward(input)?;
        let relu = output.relu()?;
        &relu * &relu
    }

    pub(super) fn forward_with_tile(
        &self,
        input: &Tensor,
        preferred_tile_tokens: Option<usize>,
    ) -> Result<Tensor> {
        self.forward_with_tile_and_epilogue(input, preferred_tile_tokens, false)
    }

    fn forward_with_tile_and_epilogue(
        &self,
        input: &Tensor,
        preferred_tile_tokens: Option<usize>,
        relu_squared_epilogue: bool,
    ) -> Result<Tensor> {
        if preferred_tile_tokens.is_some_and(|tile| {
            !matches!(
                tile,
                VERIFY_TILE_TOKENS
                    | TINY_TILE_TOKENS
                    | SMALL_TILE_TOKENS
                    | MEDIUM_TILE_TOKENS
                    | LARGE_TILE_TOKENS
            )
        }) {
            candle_core::bail!("unsupported preferred Metal tensor token tile")
        }
        if !input.device().is_metal()
            || input.dtype() != DType::F32
            || !matches!(input.rank(), 2 | 3)
        {
            candle_core::bail!(
                "Metal tensor quantized matmul requires a rank-2 or rank-3 Metal f32 input"
            )
        }
        self.weights.apply_op2_no_bwd(
            &input.contiguous()?,
            &TensorQMatMul {
                dtype: self.dtype,
                out_dim: self.out_dim,
                in_dim: self.in_dim,
                preferred_tile_tokens,
                relu_squared_epilogue,
                output_groups: None,
                profile: self.profile,
                prefill_weight_reuse: self.prefill_weight_reuse,
                decode_rows: false,
            },
        )
    }
}

struct FusedScalarSwiGlu {
    dtype: GgmlDType,
    in_dim: usize,
    intermediate_dim: usize,
    is_gelu: bool,
}

impl CustomOp2 for FusedScalarSwiGlu {
    fn name(&self) -> &'static str {
        match (self.dtype, self.is_gelu) {
            (GgmlDType::Q4K, false) => "dinf-scalar-q4k-swiglu",
            (GgmlDType::Q4K, true) => "dinf-scalar-q4k-geglu",
            _ => "dinf-pre-m5-q6k-swiglu",
        }
    }

    fn cpu_fwd(
        &self,
        _weights: &CpuStorage,
        _weights_layout: &Layout,
        _input: &CpuStorage,
        _input_layout: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("fused quantized SwiGLU is only dispatched on Metal")
    }

    fn metal_fwd(
        &self,
        weights: &MetalStorage,
        weights_layout: &Layout,
        input: &MetalStorage,
        input_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        if weights.dtype() != DType::U8
            || input.dtype() != DType::F32
            || !weights_layout.is_contiguous()
            || !input_layout.is_contiguous()
            || !matches!(input_layout.dims().len(), 2 | 3)
        {
            candle_core::bail!("fused quantized SwiGLU requires contiguous u8/f32 inputs")
        }
        let input_dims = input_layout.dims();
        let tokens = input_dims[input_dims.len() - 2];
        if !(1..=8).contains(&tokens)
            || input_dims[input_dims.len() - 1] != self.in_dim
            || input_dims[..input_dims.len() - 2].iter().product::<usize>() != 1
        {
            candle_core::bail!("fused quantized SwiGLU input geometry differs")
        }
        let expected_weights = 2 * self.intermediate_dim * self.in_dim / self.dtype.block_size()
            * self.dtype.type_size();
        if weights_layout.shape().elem_count() != expected_weights
            || weights_layout.start_offset() != 0
            || weights.device().id() != input.device().id()
        {
            candle_core::bail!("fused quantized SwiGLU weight geometry differs")
        }
        if self.in_dim > u32::MAX as usize || self.intermediate_dim > u32::MAX as usize {
            candle_core::bail!("fused quantized SwiGLU geometry exceeds u32")
        }
        let mut output_dims = input_dims.to_vec();
        *output_dims.last_mut().unwrap() = self.intermediate_dim;
        let output_shape = Shape::from(output_dims);
        let output_elements = output_shape.elem_count();
        let device = input.device();
        if self.dtype == GgmlDType::Q4K && (3..=8).contains(&tokens) {
            let kernel = if self.is_gelu {
                "dinf_tensor_qmatmul_q4k_geglu_ksplit_k64_t8_h"
            } else {
                "dinf_tensor_qmatmul_q4k_swiglu_ksplit_k64_t8_h"
            };
            let label = if self.is_gelu {
                "dinf-ksplit-q4k-geglu"
            } else {
                "dinf-ksplit-q4k-swiglu"
            };
            let output = device
                .new_buffer_builder()
                .with_size_for(output_elements, DType::F32)
                .with_label(label)
                .build()?;
            let pipeline = named_pipeline(device, kernel)?
                .ok_or_else(|| candle_core::Error::Msg(format!("{label} unavailable")))?;
            let half_buffer =
                cast_input_to_half(device, input, input_layout, tokens * self.in_dim)?;
            let weight_row_bytes =
                self.in_dim / GgmlDType::Q4K.block_size() * GgmlDType::Q4K.type_size();
            let encoder = device.command_encoder()?;
            encoder.set_label(label);
            encoder.set_compute_pipeline_state(&pipeline);
            let e: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
            e.set_input_buffer(0, Some(weights.buffer()), 0);
            e.set_input_buffer(1, Some(&half_buffer), 0);
            e.set_output_buffer(2, Some(&output), 0);
            e.set_bytes(3, &(self.in_dim as u32));
            e.set_bytes(4, &(self.intermediate_dim as u32));
            e.set_bytes(5, &(tokens as u32));
            e.set_bytes(6, &(weight_row_bytes as u32));
            e.dispatch_thread_groups(
                objc2_metal::MTLSize {
                    width: self.intermediate_dim.div_ceil(32),
                    height: 1,
                    depth: 1,
                },
                objc2_metal::MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
            return Ok((
                MetalStorage::new(output, device.clone(), output_elements, DType::F32),
                output_shape,
            ));
        }
        let (kernel, label, rows_per_group, threads, pass_tokens) =
            match (self.dtype, self.is_gelu, tokens) {
                (GgmlDType::Q4K, false, 1) => (
                    "dinf_scalar_q4k_swiglu_r2_sg4",
                    "dinf-scalar-q4k-swiglu",
                    8usize,
                    128usize,
                    false,
                ),
                (GgmlDType::Q4K, true, 1) => (
                    "dinf_scalar_q4k_geglu_r1_sg4",
                    "dinf-scalar-q4k-geglu",
                    4usize,
                    128usize,
                    false,
                ),
                (GgmlDType::Q4K, false, 2) => (
                    "dinf_scalar_q4k_swiglu_batch_r1_sg4_2",
                    "dinf-scalar-q4k-swiglu-batch",
                    4usize,
                    128usize,
                    true,
                ),
                (GgmlDType::Q4K, true, 2) => (
                    "dinf_scalar_q4k_geglu_batch_r1_sg4_2",
                    "dinf-scalar-q4k-geglu-batch",
                    4usize,
                    128usize,
                    true,
                ),
                (GgmlDType::Q6K, false, 1) => (
                    "dinf_scalar_q6k_swiglu_r2_sg2",
                    "dinf-pre-m5-q6k-swiglu",
                    4usize,
                    64usize,
                    false,
                ),
                (other, _, _) => candle_core::bail!("unsupported fused gated dtype {other:?}"),
            };
        let output = device
            .new_buffer_builder()
            .with_size_for(output_elements, DType::F32)
            .with_label(label)
            .build()?;
        let pipeline = named_pipeline(device, kernel)?
            .ok_or_else(|| candle_core::Error::Msg(format!("{label} unavailable")))?;
        let encoder = device.command_encoder()?;
        encoder.set_label(label);
        encoder.set_compute_pipeline_state(&pipeline);
        let encoder_ref: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        encoder_ref.set_input_buffer(0, Some(weights.buffer()), 0);
        encoder_ref.set_input_buffer(
            1,
            Some(input.buffer()),
            input_layout.start_offset() * DType::F32.size_in_bytes(),
        );
        encoder_ref.set_output_buffer(2, Some(&output), 0);
        encoder_ref.set_bytes(3, &(self.in_dim as u32));
        encoder_ref.set_bytes(4, &(self.intermediate_dim as u32));
        if pass_tokens {
            encoder_ref.set_bytes(5, &(tokens as u32));
        }
        encoder_ref.dispatch_thread_groups(
            objc2_metal::MTLSize {
                width: self.intermediate_dim.div_ceil(rows_per_group),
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
            MetalStorage::new(output, device.clone(), output_elements, DType::F32),
            output_shape,
        ))
    }
}

struct FusedPrefillQ4kSwiGluHalf {
    in_dim: usize,
    intermediate_dim: usize,
    tile_tokens: usize,
    kernel: &'static str,
}

impl CustomOp2 for FusedPrefillQ4kSwiGluHalf {
    fn name(&self) -> &'static str {
        "dinf-prefill-q4k-swiglu-half"
    }

    fn cpu_fwd(
        &self,
        _weights: &CpuStorage,
        _weights_layout: &Layout,
        _input: &CpuStorage,
        _input_layout: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("fused prefill Q4_K SwiGLU is only dispatched on Metal")
    }

    fn metal_fwd(
        &self,
        weights: &MetalStorage,
        weights_layout: &Layout,
        input: &MetalStorage,
        input_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        if weights.dtype() != DType::U8
            || input.dtype() != DType::F32
            || !weights_layout.is_contiguous()
            || !input_layout.is_contiguous()
            || input_layout.dims().len() != 3
        {
            candle_core::bail!("fused prefill Q4_K SwiGLU requires contiguous u8/f32 inputs")
        }
        let dims = input_layout.dims();
        let (batch, tokens, in_dim) = (dims[0], dims[1], dims[2]);
        if batch != 1 || tokens == 0 || in_dim != self.in_dim {
            candle_core::bail!("fused prefill Q4_K SwiGLU input geometry differs")
        }
        let weight_row_bytes =
            self.in_dim / GgmlDType::Q4K.block_size() * GgmlDType::Q4K.type_size();
        let expected_weights = 2 * self.intermediate_dim * weight_row_bytes;
        if weights_layout.shape().elem_count() != expected_weights
            || weights_layout.start_offset() != 0
            || weights.device().id() != input.device().id()
        {
            candle_core::bail!("fused prefill Q4_K SwiGLU weight geometry differs")
        }
        if self.in_dim > u32::MAX as usize
            || self.intermediate_dim > u32::MAX as usize
            || tokens > u32::MAX as usize
        {
            candle_core::bail!("fused prefill Q4_K SwiGLU geometry exceeds u32")
        }
        let device = input.device();
        let pipeline = named_pipeline(device, self.kernel)?
            .ok_or_else(|| candle_core::Error::Msg(format!("{} unavailable", self.kernel)))?;
        let half_buffer = cast_input_to_half(device, input, input_layout, batch * tokens * in_dim)?;
        let output_shape = Shape::from((batch, tokens, self.intermediate_dim));
        let output_elements = output_shape.elem_count();
        let output =
            device.new_buffer(output_elements, DType::F16, "dinf-prefill-q4k-swiglu-f16")?;
        let encoder = device.command_encoder()?;
        encoder.set_label("dinf-prefill-q4k-swiglu-f16");
        encoder.set_compute_pipeline_state(&pipeline);
        let encoder_ref: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        encoder_ref.set_input_buffer(0, Some(weights.buffer()), 0);
        encoder_ref.set_input_buffer(1, Some(&half_buffer), 0);
        encoder_ref.set_output_buffer(2, Some(&output), 0);
        encoder_ref.set_bytes(3, &(self.in_dim as u32));
        encoder_ref.set_bytes(4, &(self.intermediate_dim as u32));
        encoder_ref.set_bytes(5, &(tokens as u32));
        encoder_ref.set_bytes(6, &(weight_row_bytes as u32));
        encoder_ref.set_threadgroup_memory_length(0, 2 * 64 * 64 * DType::F16.size_in_bytes());
        encoder_ref.dispatch_thread_groups(
            objc2_metal::MTLSize {
                width: tokens.div_ceil(self.tile_tokens),
                height: self.intermediate_dim.div_ceil(32),
                depth: batch,
            },
            objc2_metal::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        Ok((
            MetalStorage::new(output, device.clone(), output_elements, DType::F16),
            output_shape,
        ))
    }
}

struct HalfInputTensorQMatMul {
    dtype: GgmlDType,
    out_dim: usize,
    in_dim: usize,
    tile_tokens: usize,
}

impl CustomOp2 for HalfInputTensorQMatMul {
    fn name(&self) -> &'static str {
        "dinf-metal4-half-input-qmatmul"
    }

    fn cpu_fwd(
        &self,
        _weights: &CpuStorage,
        _weights_layout: &Layout,
        _input: &CpuStorage,
        _input_layout: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("half-input quantized matmul is only dispatched on Metal")
    }

    fn metal_fwd(
        &self,
        weights: &MetalStorage,
        weights_layout: &Layout,
        input: &MetalStorage,
        input_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        if weights.dtype() != DType::U8
            || input.dtype() != DType::F16
            || !weights_layout.is_contiguous()
            || !input_layout.is_contiguous()
            || input_layout.dims().len() != 3
        {
            candle_core::bail!("half-input quantized matmul requires contiguous u8/f16 inputs")
        }
        let dims = input_layout.dims();
        let (batch, tokens, in_dim) = (dims[0], dims[1], dims[2]);
        if batch != 1 || tokens == 0 || in_dim != self.in_dim {
            candle_core::bail!("half-input quantized matmul input geometry differs")
        }
        let expected_weights =
            self.out_dim * self.in_dim / self.dtype.block_size() * self.dtype.type_size();
        if weights_layout.shape().elem_count() != expected_weights
            || weights_layout.start_offset() != 0
            || weights.device().id() != input.device().id()
        {
            candle_core::bail!("half-input quantized matmul weight geometry differs")
        }
        let device = input.device();
        let output_shape = Shape::from((batch, tokens, self.out_dim));
        let output_elements = output_shape.elem_count();
        let output = device.new_buffer(output_elements, DType::F32, "dinf-metal4-half-in-out")?;
        if !dispatch_tensor_pipeline(
            self.dtype,
            self.in_dim,
            self.out_dim,
            batch,
            tokens,
            self.tile_tokens,
            false,
            false,
            false,
            None,
            weights,
            input,
            input_layout,
            &output,
        )? {
            candle_core::bail!("half-input quantized matmul pipeline unavailable")
        }
        Ok((
            MetalStorage::new(output, device.clone(), output_elements, DType::F32),
            output_shape,
        ))
    }
}

struct FusedQ6KResidual {
    in_dim: usize,
    out_dim: usize,
}

impl CustomOp3 for FusedQ6KResidual {
    fn name(&self) -> &'static str {
        "dinf-pre-m5-q6k-residual"
    }

    fn cpu_fwd(
        &self,
        _weights: &CpuStorage,
        _weights_layout: &Layout,
        _input: &CpuStorage,
        _input_layout: &Layout,
        _residual: &CpuStorage,
        _residual_layout: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("fused Q6_K residual projection is only dispatched on Metal")
    }

    fn metal_fwd(
        &self,
        weights: &MetalStorage,
        weights_layout: &Layout,
        input: &MetalStorage,
        input_layout: &Layout,
        residual: &MetalStorage,
        residual_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        if weights.dtype() != DType::U8
            || input.dtype() != DType::F32
            || residual.dtype() != DType::F32
            || !weights_layout.is_contiguous()
            || !input_layout.is_contiguous()
            || !residual_layout.is_contiguous()
            || !matches!(input_layout.dims().len(), 2 | 3)
            || residual_layout.dims().len() != input_layout.dims().len()
        {
            candle_core::bail!("fused Q6_K residual projection requires contiguous u8/f32 inputs")
        }
        let input_dims = input_layout.dims();
        let mut output_dims = input_dims.to_vec();
        *output_dims.last_mut().unwrap() = self.out_dim;
        if input_dims[input_dims.len() - 2] != 1
            || input_dims[input_dims.len() - 1] != self.in_dim
            || input_dims[..input_dims.len() - 2].iter().product::<usize>() != 1
            || residual_layout.dims() != output_dims.as_slice()
        {
            candle_core::bail!("fused Q6_K residual projection input geometry differs")
        }
        let expected_weights = self
            .out_dim
            .checked_mul(self.in_dim)
            .and_then(|elements| elements.checked_div(GgmlDType::Q6K.block_size()))
            .and_then(|blocks| blocks.checked_mul(GgmlDType::Q6K.type_size()))
            .ok_or_else(|| {
                candle_core::Error::Msg("fused Q6_K residual weight size overflow".into())
            })?;
        if weights_layout.shape().elem_count() != expected_weights
            || weights_layout.start_offset() != 0
            || weights.device().id() != input.device().id()
            || weights.device().id() != residual.device().id()
        {
            candle_core::bail!("fused Q6_K residual projection weight geometry differs")
        }
        if !self.in_dim.is_multiple_of(GgmlDType::Q6K.block_size())
            || self.in_dim > u32::MAX as usize
            || self.out_dim > u32::MAX as usize
        {
            candle_core::bail!("fused Q6_K residual projection geometry exceeds kernel limits")
        }

        let output_shape = Shape::from(output_dims);
        let output_elements = output_shape.elem_count();
        let device = input.device();
        let output = device
            .new_buffer_builder()
            .with_size_for(output_elements, DType::F32)
            .with_label("dinf-pre-m5-q6k-residual")
            .build()?;
        let pipeline = named_pipeline(device, "dinf_scalar_q6k_residual_r2_sg2")?
            .ok_or_else(|| candle_core::Error::Msg("fused Q6_K residual unavailable".into()))?;
        let encoder = device.command_encoder()?;
        encoder.set_label("dinf-pre-m5-q6k-residual");
        encoder.set_compute_pipeline_state(&pipeline);
        let encoder_ref: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        encoder_ref.set_input_buffer(0, Some(weights.buffer()), 0);
        encoder_ref.set_input_buffer(
            1,
            Some(input.buffer()),
            input_layout.start_offset() * DType::F32.size_in_bytes(),
        );
        encoder_ref.set_input_buffer(
            2,
            Some(residual.buffer()),
            residual_layout.start_offset() * DType::F32.size_in_bytes(),
        );
        encoder_ref.set_output_buffer(3, Some(&output), 0);
        encoder_ref.set_bytes(4, &(self.in_dim as u32));
        encoder_ref.set_bytes(5, &(self.out_dim as u32));
        encoder_ref.dispatch_thread_groups(
            objc2_metal::MTLSize {
                width: self.out_dim.div_ceil(4),
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            },
        );
        Ok((
            MetalStorage::new(output, device.clone(), output_elements, DType::F32),
            output_shape,
        ))
    }
}

struct FusedQ8Residual {
    in_dim: usize,
    out_dim: usize,
}

impl CustomOp3 for FusedQ8Residual {
    fn name(&self) -> &'static str {
        "dinf-pre-m5-q8-ssm-residual"
    }

    fn cpu_fwd(
        &self,
        _weights: &CpuStorage,
        _weights_layout: &Layout,
        _input: &CpuStorage,
        _input_layout: &Layout,
        _residual: &CpuStorage,
        _residual_layout: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("fused Q8_0 SSM residual projection is only dispatched on Metal")
    }

    fn metal_fwd(
        &self,
        weights: &MetalStorage,
        weights_layout: &Layout,
        input: &MetalStorage,
        input_layout: &Layout,
        residual: &MetalStorage,
        residual_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        if weights.dtype() != DType::U8
            || input.dtype() != DType::F32
            || residual.dtype() != DType::F32
            || !weights_layout.is_contiguous()
            || !input_layout.is_contiguous()
            || !residual_layout.is_contiguous()
            || !matches!(input_layout.dims().len(), 2 | 3)
            || residual_layout.dims().len() != input_layout.dims().len()
        {
            candle_core::bail!(
                "fused Q8_0 SSM residual projection requires contiguous u8/f32 inputs"
            )
        }
        let input_dims = input_layout.dims();
        let mut output_dims = input_dims.to_vec();
        *output_dims.last_mut().unwrap() = self.out_dim;
        if input_dims[input_dims.len() - 2] != 1
            || input_dims[input_dims.len() - 1] != self.in_dim
            || input_dims[..input_dims.len() - 2].iter().product::<usize>() != 1
            || residual_layout.dims() != output_dims.as_slice()
        {
            candle_core::bail!("fused Q8_0 SSM residual projection input geometry differs")
        }
        let expected_weights = self
            .out_dim
            .checked_mul(self.in_dim)
            .and_then(|elements| elements.checked_div(GgmlDType::Q8_0.block_size()))
            .and_then(|blocks| blocks.checked_mul(GgmlDType::Q8_0.type_size()))
            .ok_or_else(|| {
                candle_core::Error::Msg("fused Q8_0 SSM residual weight size overflow".into())
            })?;
        if weights_layout.shape().elem_count() != expected_weights
            || weights_layout.start_offset() != 0
            || weights.device().id() != input.device().id()
            || weights.device().id() != residual.device().id()
        {
            candle_core::bail!("fused Q8_0 SSM residual projection weight geometry differs")
        }
        if !self.in_dim.is_multiple_of(GgmlDType::Q8_0.block_size())
            || self.in_dim > u32::MAX as usize
            || self.out_dim > u32::MAX as usize
        {
            candle_core::bail!("fused Q8_0 SSM residual projection geometry exceeds kernel limits")
        }

        let output_shape = Shape::from(output_dims);
        let output_elements = output_shape.elem_count();
        let device = input.device();
        let output = device
            .new_buffer_builder()
            .with_size_for(output_elements, DType::F32)
            .with_label("dinf-pre-m5-q8-ssm-residual")
            .build()?;
        let pipeline = named_pipeline(device, "dinf_scalar_q8_0_residual_r4_sg2")?
            .ok_or_else(|| candle_core::Error::Msg("fused Q8_0 SSM residual unavailable".into()))?;
        let encoder = device.command_encoder()?;
        encoder.set_label("dinf-pre-m5-q8-ssm-residual");
        encoder.set_compute_pipeline_state(&pipeline);
        let encoder_ref: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        encoder_ref.set_input_buffer(0, Some(weights.buffer()), 0);
        encoder_ref.set_input_buffer(
            1,
            Some(input.buffer()),
            input_layout.start_offset() * DType::F32.size_in_bytes(),
        );
        encoder_ref.set_input_buffer(
            2,
            Some(residual.buffer()),
            residual_layout.start_offset() * DType::F32.size_in_bytes(),
        );
        encoder_ref.set_output_buffer(3, Some(&output), 0);
        encoder_ref.set_bytes(4, &(self.in_dim as u32));
        encoder_ref.set_bytes(5, &(self.out_dim as u32));
        encoder_ref.dispatch_thread_groups(
            objc2_metal::MTLSize {
                width: self.out_dim.div_ceil(8),
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 64,
                height: 1,
                depth: 1,
            },
        );
        Ok((
            MetalStorage::new(output, device.clone(), output_elements, DType::F32),
            output_shape,
        ))
    }
}

struct TensorQMatMul {
    dtype: GgmlDType,
    out_dim: usize,
    in_dim: usize,
    preferred_tile_tokens: Option<usize>,
    prefill_weight_reuse: bool,
    relu_squared_epilogue: bool,
    output_groups: Option<Arc<[usize]>>,
    profile: MetalTensorProfile,
    decode_rows: bool,
}

impl CustomOp2 for TensorQMatMul {
    fn name(&self) -> &'static str {
        "dinf-metal4-tensor-qmatmul"
    }

    fn cpu_fwd(
        &self,
        _weights: &CpuStorage,
        _weights_layout: &Layout,
        _input: &CpuStorage,
        _input_layout: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("Metal tensor quantized matmul is only dispatched on Metal")
    }

    fn metal_fwd(
        &self,
        weights: &MetalStorage,
        weights_layout: &Layout,
        input: &MetalStorage,
        input_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        if weights.dtype() != DType::U8
            || input.dtype() != DType::F32
            || !weights_layout.is_contiguous()
            || !input_layout.is_contiguous()
        {
            candle_core::bail!("Metal tensor quantized matmul requires contiguous u8/f32 inputs")
        }
        let input_dims = input_layout.dims();
        if !matches!(input_dims.len(), 2 | 3) {
            candle_core::bail!("Metal tensor quantized matmul input geometry differs")
        }
        let tokens = input_dims[input_dims.len() - 2];
        let in_dim = input_dims[input_dims.len() - 1];
        let batch = input_dims[..input_dims.len() - 2].iter().product::<usize>();
        if in_dim != self.in_dim {
            candle_core::bail!("Metal tensor quantized matmul input geometry differs")
        }
        let expected =
            self.out_dim * self.in_dim / self.dtype.block_size() * self.dtype.type_size();
        if weights_layout.shape().elem_count() != expected || weights_layout.start_offset() != 0 {
            candle_core::bail!("Metal tensor quantized matmul weight geometry differs")
        }
        if weights.device().id() != input.device().id() {
            candle_core::bail!("Metal tensor quantized matmul inputs are on different devices")
        }

        let mut output_dims = input_dims.to_vec();
        *output_dims.last_mut().unwrap() = self.out_dim;
        let output_shape = Shape::from(output_dims);
        let output_elements = output_shape.elem_count();
        let device = input.device();
        let output = device
            .new_buffer_builder()
            .with_size_for(output_elements, DType::F32)
            .with_label("dinf-metal4-tensor-qmatmul")
            .build()?;
        // Pre-M5 GPUs verify draft blocks fastest with the few-row kernels:
        // each weight is read once for all rows. They write `[rows, out_dim]`,
        // not the group-major layout of `output_groups`.
        if self.profile == MetalTensorProfile::PreM5
            && self.output_groups.is_none()
            && !self.decode_rows
            && !self.relu_squared_epilogue
            && super::few_row_mma_metal::dispatch(
                self.dtype,
                self.in_dim,
                self.out_dim,
                batch * tokens,
                weights,
                input,
                input_layout,
                &output,
            )?
        {
            return Ok((
                MetalStorage::new(output, device.clone(), output_elements, DType::F32),
                output_shape,
            ));
        }
        // Prompt batches on pre-M5 GPUs: the steel-layout tiled kernel,
        // which skips bounds checks on whole tiles.
        if self.profile == MetalTensorProfile::PreM5
            && self.output_groups.is_none()
            && !self.decode_rows
            && !self.relu_squared_epilogue
            && super::few_row_mma_metal::dispatch_mm(
                self.dtype,
                self.in_dim,
                self.out_dim,
                batch * tokens,
                weights,
                input,
                input_layout,
                &output,
            )?
        {
            return Ok((
                MetalStorage::new(output, device.clone(), output_elements, DType::F32),
                output_shape,
            ));
        }
        let tensor_dispatched = !self.decode_rows
            && dispatch_tensor_qmatmul(
                self.dtype,
                self.in_dim,
                self.out_dim,
                batch,
                tokens,
                input_dims.len(),
                self.preferred_tile_tokens,
                self.relu_squared_epilogue,
                self.output_groups.as_deref(),
                self.profile,
                self.prefill_weight_reuse,
                weights,
                input,
                input_layout,
                &output,
            )?;
        if !tensor_dispatched {
            if self.relu_squared_epilogue {
                candle_core::bail!(
                    "fused Metal tensor quantized matmul epilogue requires tensor dispatch"
                )
            }
            dispatch_legacy_qmatmul(
                self.dtype,
                self.in_dim,
                self.out_dim,
                batch,
                tokens,
                self.profile,
                weights,
                input,
                input_layout,
                &output,
                &output_shape,
                self.decode_rows,
            )?;
        }
        Ok((
            MetalStorage::new(output, device.clone(), output_elements, DType::F32),
            output_shape,
        ))
    }
}

/// Concatenate grouped weights from the stage loader's file (see
/// [`crate::gguf_loader::tensor_source`]). The pieces are joined in an
/// anonymous mapping, which returns to the OS when dropped, so the upload
/// leaves no freed heap behind. `None` when any piece was not recorded or has
/// an unexpected size.
fn grouped_from_tensor_source(
    packed: &[Arc<QTensor>],
    expected_bytes: usize,
    device: &Device,
) -> Result<Option<Tensor>> {
    use crate::gguf_loader::tensor_source;
    if expected_bytes == 0 || !packed.iter().all(tensor_source::contains) {
        return Ok(None);
    }
    let mut joined =
        memmap2::MmapMut::map_anon(expected_bytes).map_err(candle_core::Error::wrap)?;
    let mut offset = 0usize;
    for tensor in packed {
        let copied = tensor_source::with_bytes(tensor, |raw| {
            let end = offset.checked_add(raw.len())?;
            joined.get_mut(offset..end)?.copy_from_slice(raw);
            Some(end)
        })
        .flatten();
        match copied {
            Some(end) => offset = end,
            None => return Ok(None),
        }
    }
    if offset != expected_bytes {
        return Ok(None);
    }
    Tensor::from_raw_buffer(&joined, DType::U8, &[expected_bytes], device).map(Some)
}

thread_local! {
    static SPECULATIVE_VERIFY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f` as a speculative target verification pass. Its Q8_0 batches keep
/// the verification kernels (K-split for eight-token blocks) rather than the
/// prompt-consistent half-activation path, which is slower for them.
pub(crate) fn with_speculative_verify<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            SPECULATIVE_VERIFY.set(self.0);
        }
    }
    let _restore = Restore(SPECULATIVE_VERIFY.replace(true));
    f()
}

#[allow(clippy::too_many_arguments)]
fn dispatch_tensor_qmatmul(
    dtype: GgmlDType,
    in_dim: usize,
    out_dim: usize,
    batch: usize,
    tokens: usize,
    input_rank: usize,
    preferred_tile_tokens: Option<usize>,
    relu_squared_epilogue: bool,
    output_groups: Option<&[usize]>,
    profile: MetalTensorProfile,
    prefill_weight_reuse: bool,
    weights: &MetalStorage,
    input: &MetalStorage,
    input_layout: &Layout,
    output: &candle_metal_kernels::metal::Buffer,
) -> Result<bool> {
    if input_rank != 3 || batch != 1 {
        return Ok(false);
    }
    if !profile.uses_tensor_batch(tokens) {
        return Ok(false);
    }
    if in_dim > u32::MAX as usize || out_dim > u32::MAX as usize || tokens > u32::MAX as usize {
        candle_core::bail!("Metal tensor quantized matmul geometry exceeds u32")
    }
    // A shared DFlash pass retains the per-block reduction and precision.
    // Extra token tiles change only the dispatch grid, not the dot product.
    let verify_batch = preferred_tile_tokens == Some(VERIFY_TILE_TOKENS)
        && tokens > VERIFY_TILE_TOKENS
        && tokens.is_multiple_of(VERIFY_TILE_TOKENS);
    let kernel_tokens = if verify_batch {
        VERIFY_TILE_TOKENS
    } else {
        tokens
    };
    // Q8_0 prompt batches use the half-activation kernel at every size, so a
    // prompt gives the same per-row results however it is chunked; the narrow
    // float and K-split kernels round differently. Explicit tiles (DFlash
    // verification) keep their kernels, and single tokens keep decode's.
    if dtype == GgmlDType::Q8_0
        && preferred_tile_tokens.is_none()
        && !SPECULATIVE_VERIFY.get()
        && profile == MetalTensorProfile::Default
        && tokens >= 2
        && dispatch_tensor_pipeline(
            dtype,
            in_dim,
            out_dim,
            batch,
            tokens,
            tile_tokens(tokens),
            relu_squared_epilogue,
            false,
            true,
            output_groups,
            weights,
            input,
            input_layout,
            output,
        )?
    {
        return Ok(true);
    }
    if dtype == GgmlDType::Q4K
        && profile == MetalTensorProfile::PreM5
        && (MIN_Q4K_VERIFY_TOKENS..=MAX_Q4K_VERIFY_TOKENS).contains(&tokens)
        && out_dim >= Q4K_VERIFY_MIN_OUT
        && in_dim.is_multiple_of(GgmlDType::Q4K.block_size())
        && dispatch_q4k_verify(
            in_dim,
            out_dim,
            tokens,
            relu_squared_epilogue,
            weights,
            input,
            input_layout,
            output,
        )?
    {
        return Ok(true);
    }
    // Coalesced two-token scalar matvec for B = 2 decode: reads each quantized
    // weight row consecutively across all 32 lanes without threadgroup staging,
    // beating 8-token tensor-core K-split where 6/8 columns are padded.
    if profile == MetalTensorProfile::Default
        && preferred_tile_tokens.is_none()
        && !SPECULATIVE_VERIFY.get()
        && !relu_squared_epilogue
        && output_groups.is_none()
        && tokens == 2
        && in_dim.is_multiple_of(256)
        && let Some(kernel) = match dtype {
            GgmlDType::Q4K => Some("dinf_scalar_q4k_batch_r1_sg4_2"),
            GgmlDType::Q5K => Some("dinf_scalar_q5k_batch_r1_sg4_2"),
            GgmlDType::Q6K => Some("dinf_scalar_q6k_batch_r1_sg4_2"),
            _ => None,
        }
        && let Some(pipeline) = named_pipeline(input.device(), kernel)?
    {
        let device = input.device();
        let encoder = device.command_encoder()?;
        encoder.set_label("dinf-scalar-batch-qmatmul");
        encoder.set_compute_pipeline_state(&pipeline);
        let e: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        e.set_input_buffer(0, Some(weights.buffer()), 0);
        e.set_input_buffer(
            1,
            Some(input.buffer()),
            input_layout.start_offset() * DType::F32.size_in_bytes(),
        );
        e.set_output_buffer(2, Some(output), 0);
        e.set_bytes(3, &(in_dim as u32));
        e.set_bytes(4, &(out_dim as u32));
        e.set_bytes(5, &(tokens as u32));
        e.dispatch_thread_groups(
            objc2_metal::MTLSize {
                width: out_dim.div_ceil(4),
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        return Ok(true);
    }
    let min_q4k_ksplit_tokens = if profile == MetalTensorProfile::Default {
        2
    } else {
        MIN_Q4K_KSPLIT_TOKENS
    };
    if dtype == GgmlDType::Q4K
        && (min_q4k_ksplit_tokens..=TINY_TILE_TOKENS).contains(&kernel_tokens)
        && in_dim.is_multiple_of(4 * 64)
        && {
            // Narrow batches are bound by the tensor matmul and dequantisation,
            // not bandwidth. Half-staged activations with a strict matmul (as
            // llama.cpp does) and 64-value steps that reuse each qs load are
            // faster than the float-input K32 kernels below. On M5-class GPUs
            // this also beats the scalar m=3..6 verifier by ~3-4x on draft
            // commit projections (`fc` and `kv`).
            let kernel = if kernel_tokens <= VERIFY_TILE_TOKENS {
                "dinf_tensor_qmatmul_q4k_ksplit_k64_t8_h"
            } else {
                "dinf_tensor_qmatmul_q4k_ksplit_k64_t16_h"
            };
            dispatch_ksplit_staged(
                GgmlDType::Q4K,
                kernel,
                4,
                true,
                in_dim,
                out_dim,
                tokens,
                relu_squared_epilogue,
                None,
                weights,
                input,
                input_layout,
                output,
            )?
        }
    {
        return Ok(true);
    }
    if dtype == GgmlDType::Q4K
        && (MIN_Q4K_KSPLIT_TOKENS..=TINY_TILE_TOKENS).contains(&kernel_tokens)
        && in_dim.is_multiple_of(8 * 32)
        && dispatch_ksplit_parts(
            GgmlDType::Q4K,
            "dinf_tensor_qmatmul_q4k_ksplit_k32_t16",
            4,
            in_dim,
            out_dim,
            tokens,
            relu_squared_epilogue,
            None,
            weights,
            input,
            input_layout,
            output,
        )?
    {
        return Ok(true);
    }
    if dtype == GgmlDType::Q4K
        && (MIN_Q4K_KSPLIT_TOKENS..=TINY_TILE_TOKENS).contains(&kernel_tokens)
        && in_dim.is_multiple_of(8 * 16)
        && dispatch_ksplit(
            GgmlDType::Q4K,
            "dinf_tensor_qmatmul_q4k_ksplit_t16",
            in_dim,
            out_dim,
            tokens,
            relu_squared_epilogue,
            None,
            weights,
            input,
            input_layout,
            output,
        )?
    {
        return Ok(true);
    }
    let q8_ksplit_tokens = kernel_tokens == VERIFY_TILE_TOKENS
        || (profile == MetalTensorProfile::Default
            && (2..=VERIFY_TILE_TOKENS).contains(&kernel_tokens));
    if dtype == GgmlDType::Q8_0
        && q8_ksplit_tokens
        && out_dim >= Q8_KSPLIT_MIN_OUT
        && in_dim.is_multiple_of(8 * 32)
        && dispatch_ksplit(
            GgmlDType::Q8_0,
            "dinf_tensor_qmatmul_q8_0_ksplit_k32_t8",
            in_dim,
            out_dim,
            tokens,
            relu_squared_epilogue,
            output_groups,
            weights,
            input,
            input_layout,
            output,
        )?
    {
        return Ok(true);
    }
    if dtype == GgmlDType::Q8_0
        && q8_ksplit_tokens
        && out_dim >= Q8_KSPLIT_MIN_OUT
        && in_dim.is_multiple_of(8 * 16)
        && dispatch_ksplit(
            GgmlDType::Q8_0,
            "dinf_tensor_qmatmul_q8_0_ksplit_t8",
            in_dim,
            out_dim,
            tokens,
            relu_squared_epilogue,
            output_groups,
            weights,
            input,
            input_layout,
            output,
        )?
    {
        return Ok(true);
    }
    // Q5_K narrow/batched decode rows: half-staged activations with 16 KiB
    // aliased-partials 32-row K-split.
    if dtype == GgmlDType::Q5K
        && profile == MetalTensorProfile::Default
        && (2..=VERIFY_TILE_TOKENS).contains(&kernel_tokens)
        && in_dim.is_multiple_of(8 * 32)
        && dispatch_ksplit_staged(
            GgmlDType::Q5K,
            "dinf_tensor_qmatmul_q5k_ksplit_k32_t8_h",
            8,
            true,
            in_dim,
            out_dim,
            tokens,
            relu_squared_epilogue,
            None,
            weights,
            input,
            input_layout,
            output,
        )?
    {
        return Ok(true);
    }
    // Q6_K verify and batched decode rows, including the vocabulary head:
    // half-staged activations with 16 KiB aliased-partials 32-row K-split.
    let min_q6k_ksplit_tokens = if profile == MetalTensorProfile::Default {
        2
    } else {
        6
    };
    if dtype == GgmlDType::Q6K
        && (min_q6k_ksplit_tokens..=VERIFY_TILE_TOKENS).contains(&kernel_tokens)
        && in_dim.is_multiple_of(8 * 32)
        && dispatch_ksplit_staged(
            GgmlDType::Q6K,
            "dinf_tensor_qmatmul_q6k_ksplit_k32_t8_h",
            8,
            true,
            in_dim,
            out_dim,
            tokens,
            relu_squared_epilogue,
            None,
            weights,
            input,
            input_layout,
            output,
        )?
    {
        return Ok(true);
    }
    if dtype == GgmlDType::Q6K
        && kernel_tokens == VERIFY_TILE_TOKENS
        && (Q6_KSPLIT_MIN_OUT..=Q6_KSPLIT_MAX_OUT).contains(&out_dim)
        && in_dim.is_multiple_of(8 * 16)
        && dispatch_ksplit(
            GgmlDType::Q6K,
            "dinf_tensor_qmatmul_q6k_ksplit_t8",
            in_dim,
            out_dim,
            tokens,
            relu_squared_epilogue,
            None,
            weights,
            input,
            input_layout,
            output,
        )?
    {
        return Ok(true);
    }
    if output_groups.is_some() {
        return Ok(false);
    }
    if tokens < MIN_TENSOR_TOKENS {
        return Ok(false);
    }
    let tile_tokens = preferred_tile_tokens.unwrap_or_else(|| tile_tokens(tokens));
    dispatch_tensor_pipeline(
        dtype,
        in_dim,
        out_dim,
        batch,
        tokens,
        tile_tokens,
        relu_squared_epilogue,
        prefill_weight_reuse,
        false,
        None,
        weights,
        input,
        input_layout,
        output,
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_tensor_pipeline(
    dtype: GgmlDType,
    in_dim: usize,
    out_dim: usize,
    batch: usize,
    tokens: usize,
    tile_tokens: usize,
    relu_squared_epilogue: bool,
    prefill_weight_reuse: bool,
    narrow_half_tiles: bool,
    output_groups: Option<&[usize]>,
    weights: &MetalStorage,
    input: &MetalStorage,
    input_layout: &Layout,
    output: &candle_metal_kernels::metal::Buffer,
) -> Result<bool> {
    let device = input.device();
    let half_input = if output_groups.is_some() {
        if dtype != GgmlDType::Q8_0 || !in_dim.is_multiple_of(64) {
            return Ok(false);
        }
        grouped_q8_half_input_pipeline(device, tile_tokens)?.map(|pipeline| (pipeline, 64))
    } else {
        half_input_pipeline(device, dtype, in_dim, tile_tokens, narrow_half_tiles)?
    };
    if output_groups.is_some() && half_input.is_none() {
        return Ok(false);
    }
    let mut reuse = half_input.is_none()
        && prefill_weight_reuse
        && use_prefill_weight_reuse(dtype, tokens, tile_tokens);
    let staged = if reuse {
        named_pipeline(device, "dinf_tensor_qmatmul_q4k_t64_w4")?
    } else {
        None
    };
    let (pipeline, shared_k_elements) = if let Some((half_pipeline, tile_k)) = half_input.clone() {
        reuse = false;
        (Some(half_pipeline), tile_k)
    } else if let Some(staged) = staged {
        (Some(staged), 32 * 4)
    } else {
        reuse = false;
        (pipeline(device, dtype, tile_tokens)?, 32)
    };
    let Some(pipeline) = pipeline else {
        return Ok(false);
    };
    let half_buffer = if half_input.is_some() && input.dtype() == DType::F32 {
        Some(cast_input_to_half(
            device,
            input,
            input_layout,
            batch * tokens * in_dim,
        )?)
    } else {
        None
    };
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-metal4-tensor-qmatmul");
    encoder.set_compute_pipeline_state(&pipeline);
    let encoder_ref: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    encoder_ref.set_input_buffer(0, Some(weights.buffer()), 0);
    if let Some(half_buffer) = half_buffer.as_ref() {
        encoder_ref.set_input_buffer(1, Some(half_buffer), 0);
    } else {
        encoder_ref.set_input_buffer(
            1,
            Some(input.buffer()),
            input_layout.start_offset() * input.dtype().size_in_bytes(),
        );
    }
    encoder_ref.set_output_buffer(2, Some(output), 0);
    encoder_ref.set_bytes(3, &(in_dim as u32));
    encoder_ref.set_bytes(4, &(out_dim as u32));
    encoder_ref.set_bytes(5, &(tokens as u32));
    let weight_row_bytes = in_dim / dtype.block_size() * dtype.type_size();
    encoder_ref.set_bytes(6, &(weight_row_bytes as u32));
    encoder_ref.set_bytes(7, &u32::from(relu_squared_epilogue));
    if let Some(groups) = output_groups {
        if !(2..=4).contains(&groups.len()) || groups.iter().sum::<usize>() != out_dim {
            candle_core::bail!("grouped Metal Q8 output geometry differs")
        }
        let mut group_starts = [0u32; 5];
        let mut start = 0usize;
        for (index, &width) in groups.iter().enumerate() {
            group_starts[index] = start as u32;
            start += width;
        }
        group_starts[groups.len()] = start as u32;
        encoder_ref.set_bytes(8, &group_starts);
        encoder_ref.set_bytes(9, &(groups.len() as u32));
    }
    let _ = reuse;
    let tg_buffers = if half_input.is_some() && shared_k_elements == 64 {
        2
    } else {
        1
    };
    encoder_ref.set_threadgroup_memory_length(
        0,
        tg_buffers * 64 * shared_k_elements * DType::F16.size_in_bytes(),
    );
    encoder_ref.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: tokens.div_ceil(tile_tokens),
            height: out_dim.div_ceil(64),
            depth: batch,
        },
        objc2_metal::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    Ok(true)
}

/// Convert contiguous f32 activations to a pooled half buffer.
fn cast_input_to_half(
    device: &candle_core::MetalDevice,
    input: &MetalStorage,
    input_layout: &Layout,
    count: usize,
) -> Result<Arc<candle_metal_kernels::metal::Buffer>> {
    if !count.is_multiple_of(4) {
        candle_core::bail!("half activation staging requires a multiple of four values");
    }
    let Some(pipeline) = named_pipeline(device, "dinf_cast_f32_f16")? else {
        candle_core::bail!("dinf_cast_f32_f16 is unavailable");
    };
    let output = device.new_buffer(count, DType::F16, "dinf-metal4-half-activations")?;
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-metal4-half-activations");
    encoder.set_compute_pipeline_state(&pipeline);
    let encoder_ref: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    encoder_ref.set_input_buffer(
        0,
        Some(input.buffer()),
        input_layout.start_offset() * DType::F32.size_in_bytes(),
    );
    encoder_ref.set_output_buffer(1, Some(&output), 0);
    let count4 = count / 4;
    encoder_ref.set_bytes(2, &(count4 as u32));
    encoder_ref.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: count4.div_ceil(256),
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    Ok(output)
}

/// Grouped-output Q8_0 prefill tiles with half-staged activations and 64-K
/// vectorized weight unpacking.
fn grouped_q8_half_input_pipeline(
    device: &candle_core::MetalDevice,
    tile_tokens: usize,
) -> Result<Option<ComputePipeline>> {
    let name = match tile_tokens {
        VERIFY_TILE_TOKENS => "dinf_tensor_qmatmul_q8_0_k64_g_h8",
        TINY_TILE_TOKENS => "dinf_tensor_qmatmul_q8_0_k64_g_h16",
        SMALL_TILE_TOKENS => "dinf_tensor_qmatmul_q8_0_k64_g_h32",
        MEDIUM_TILE_TOKENS => "dinf_tensor_qmatmul_q8_0_k64_g_h64",
        LARGE_TILE_TOKENS => "dinf_tensor_qmatmul_q8_0_k64_g_h128",
        _ => return Ok(None),
    };
    named_pipeline(device, name)
}

/// Prefill tiles with half-staged activations and 64-K vectorized weight
/// unpacking where `in_dim` is 64-aligned; Q8_0 falls back to 32-K when not.
fn half_input_pipeline(
    device: &candle_core::MetalDevice,
    dtype: GgmlDType,
    in_dim: usize,
    tile_tokens: usize,
    narrow_tiles: bool,
) -> Result<Option<(ComputePipeline, usize)>> {
    let k64 = in_dim.is_multiple_of(64);
    let (name, shared_k) = match (dtype, tile_tokens) {
        (GgmlDType::Q4K, SMALL_TILE_TOKENS) if k64 => ("dinf_tensor_qmatmul_q4k_k64_h32", 64),
        (GgmlDType::Q4K, MEDIUM_TILE_TOKENS) if k64 => ("dinf_tensor_qmatmul_q4k_k64_h64", 64),
        (GgmlDType::Q4K, LARGE_TILE_TOKENS) if k64 => ("dinf_tensor_qmatmul_q4k_k64_h128", 64),
        (GgmlDType::Q5K, SMALL_TILE_TOKENS) if k64 => ("dinf_tensor_qmatmul_q5k_k64_h32", 64),
        (GgmlDType::Q5K, MEDIUM_TILE_TOKENS) if k64 => ("dinf_tensor_qmatmul_q5k_k64_h64", 64),
        (GgmlDType::Q5K, LARGE_TILE_TOKENS) if k64 => ("dinf_tensor_qmatmul_q5k_k64_h128", 64),
        (GgmlDType::Q6K, SMALL_TILE_TOKENS) if k64 => ("dinf_tensor_qmatmul_q6k_k64_h32", 64),
        (GgmlDType::Q6K, MEDIUM_TILE_TOKENS) if k64 => ("dinf_tensor_qmatmul_q6k_k64_h64", 64),
        (GgmlDType::Q6K, LARGE_TILE_TOKENS) if k64 => ("dinf_tensor_qmatmul_q6k_k64_h128", 64),
        (GgmlDType::Q8_0, VERIFY_TILE_TOKENS) if narrow_tiles && k64 => {
            ("dinf_tensor_qmatmul_q8_0_k64_h8", 64)
        }
        (GgmlDType::Q8_0, TINY_TILE_TOKENS) if narrow_tiles && k64 => {
            ("dinf_tensor_qmatmul_q8_0_k64_h16", 64)
        }
        (GgmlDType::Q8_0, SMALL_TILE_TOKENS) if narrow_tiles && k64 => {
            ("dinf_tensor_qmatmul_q8_0_k64_h32", 64)
        }
        (GgmlDType::Q8_0, MEDIUM_TILE_TOKENS) if k64 => ("dinf_tensor_qmatmul_q8_0_k64_h64", 64),
        (GgmlDType::Q8_0, LARGE_TILE_TOKENS) if k64 => ("dinf_tensor_qmatmul_q8_0_k64_h128", 64),
        (GgmlDType::Q8_0, VERIFY_TILE_TOKENS) if narrow_tiles => {
            ("dinf_tensor_qmatmul_q8_0_h8", 32)
        }
        (GgmlDType::Q8_0, TINY_TILE_TOKENS) if narrow_tiles => ("dinf_tensor_qmatmul_q8_0_h16", 32),
        (GgmlDType::Q8_0, SMALL_TILE_TOKENS) if narrow_tiles => {
            ("dinf_tensor_qmatmul_q8_0_h32", 32)
        }
        (GgmlDType::Q8_0, MEDIUM_TILE_TOKENS) => ("dinf_tensor_qmatmul_q8_0_h64", 32),
        (GgmlDType::Q8_0, LARGE_TILE_TOKENS) => ("dinf_tensor_qmatmul_q8_0_h128", 32),
        _ => return Ok(None),
    };
    Ok(named_pipeline(device, name)?.map(|pipeline| (pipeline, shared_k)))
}

fn use_prefill_weight_reuse(dtype: GgmlDType, tokens: usize, tile_tokens: usize) -> bool {
    // Measured on M5 Qwen's bounded prompt passes. A 192-row down projection
    // regressed; do not extend this to larger prompts or eight-row draft tiles.
    dtype == GgmlDType::Q4K && tile_tokens == 64 && (64..=128).contains(&tokens)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_q4k_verify(
    in_dim: usize,
    out_dim: usize,
    tokens: usize,
    relu_squared_epilogue: bool,
    weights: &MetalStorage,
    input: &MetalStorage,
    input_layout: &Layout,
    output: &candle_metal_kernels::metal::Buffer,
) -> Result<bool> {
    let msg = out_dim >= Q4K_VERIFY_MSG_MIN_OUT;
    let name = q4k_verify_kernel_name(tokens, msg);
    let Some(name) = name else {
        return Ok(false);
    };
    let device = input.device();
    let Some(pipeline) = named_pipeline(device, name)? else {
        return Ok(false);
    };
    let encoder = device.command_encoder()?;
    encoder.set_label(if msg {
        "dinf-metal4-q4k-verify-msg"
    } else {
        "dinf-metal4-q4k-verify-ksplit"
    });
    encoder.set_compute_pipeline_state(&pipeline);
    let encoder_ref: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    encoder_ref.set_input_buffer(0, Some(weights.buffer()), 0);
    encoder_ref.set_input_buffer(
        1,
        Some(input.buffer()),
        input_layout.start_offset() * DType::F32.size_in_bytes(),
    );
    encoder_ref.set_output_buffer(2, Some(output), 0);
    encoder_ref.set_bytes(3, &(in_dim as u32));
    encoder_ref.set_bytes(4, &(out_dim as u32));
    encoder_ref.set_bytes(5, &(tokens as u32));
    let weight_row_bytes = in_dim / GgmlDType::Q4K.block_size() * GgmlDType::Q4K.type_size();
    encoder_ref.set_bytes(6, &(weight_row_bytes as u32));
    encoder_ref.set_bytes(7, &u32::from(relu_squared_epilogue));
    let (rows_per_threadgroup, simdgroups) = if msg {
        (4 * Q4K_VERIFY_MSG_SIMDGROUPS, Q4K_VERIFY_MSG_SIMDGROUPS)
    } else {
        (4, Q4K_VERIFY_K_PARTS)
    };
    encoder_ref.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: out_dim.div_ceil(rows_per_threadgroup),
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: simdgroups * 32,
            height: 1,
            depth: 1,
        },
    );
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_ksplit(
    dtype: GgmlDType,
    kernel: &'static str,
    in_dim: usize,
    out_dim: usize,
    tokens: usize,
    relu_squared_epilogue: bool,
    output_groups: Option<&[usize]>,
    weights: &MetalStorage,
    input: &MetalStorage,
    input_layout: &Layout,
    output: &candle_metal_kernels::metal::Buffer,
) -> Result<bool> {
    dispatch_ksplit_parts(
        dtype,
        kernel,
        8,
        in_dim,
        out_dim,
        tokens,
        relu_squared_epilogue,
        output_groups,
        weights,
        input,
        input_layout,
        output,
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_ksplit_parts(
    dtype: GgmlDType,
    kernel: &'static str,
    split_parts: usize,
    in_dim: usize,
    out_dim: usize,
    tokens: usize,
    relu_squared_epilogue: bool,
    output_groups: Option<&[usize]>,
    weights: &MetalStorage,
    input: &MetalStorage,
    input_layout: &Layout,
    output: &candle_metal_kernels::metal::Buffer,
) -> Result<bool> {
    dispatch_ksplit_staged(
        dtype,
        kernel,
        split_parts,
        false,
        in_dim,
        out_dim,
        tokens,
        relu_squared_epilogue,
        output_groups,
        weights,
        input,
        input_layout,
        output,
    )
}

/// K-split dispatch; `half_input` stages the activations through half first
/// for kernels instantiated with half input, as llama.cpp does.
#[allow(clippy::too_many_arguments)]
fn dispatch_ksplit_staged(
    dtype: GgmlDType,
    kernel: &'static str,
    split_parts: usize,
    half_input: bool,
    in_dim: usize,
    out_dim: usize,
    tokens: usize,
    relu_squared_epilogue: bool,
    output_groups: Option<&[usize]>,
    weights: &MetalStorage,
    input: &MetalStorage,
    input_layout: &Layout,
    output: &candle_metal_kernels::metal::Buffer,
) -> Result<bool> {
    let device = input.device();
    let Some(pipeline) = named_pipeline(device, kernel)? else {
        return Ok(false);
    };
    let staged = if half_input {
        Some(cast_input_to_half(
            device,
            input,
            input_layout,
            tokens * in_dim,
        )?)
    } else {
        None
    };
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-metal4-ksplit");
    encoder.set_compute_pipeline_state(&pipeline);
    let encoder_ref: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    encoder_ref.set_input_buffer(0, Some(weights.buffer()), 0);
    if let Some(staged) = staged.as_ref() {
        encoder_ref.set_input_buffer(1, Some(staged), 0);
    } else {
        encoder_ref.set_input_buffer(
            1,
            Some(input.buffer()),
            input_layout.start_offset() * DType::F32.size_in_bytes(),
        );
    }
    encoder_ref.set_output_buffer(2, Some(output), 0);
    encoder_ref.set_bytes(3, &(in_dim as u32));
    encoder_ref.set_bytes(4, &(out_dim as u32));
    encoder_ref.set_bytes(5, &(tokens as u32));
    let weight_row_bytes = in_dim / dtype.block_size() * dtype.type_size();
    encoder_ref.set_bytes(6, &(weight_row_bytes as u32));
    encoder_ref.set_bytes(7, &u32::from(relu_squared_epilogue));
    let mut group_starts = [0u32; 5];
    let group_count = output_groups.map_or(0, |groups| groups.len());
    if let Some(groups) = output_groups {
        if !(2..=4).contains(&groups.len()) || groups.iter().sum::<usize>() != out_dim {
            candle_core::bail!("grouped Metal Q8 output geometry differs")
        }
        let mut start = 0usize;
        for (index, &width) in groups.iter().enumerate() {
            group_starts[index] = start as u32;
            start += width;
        }
        group_starts[groups.len()] = start as u32;
    }
    encoder_ref.set_bytes(8, &group_starts);
    encoder_ref.set_bytes(9, &(group_count as u32));
    let tile = if kernel.ends_with("t16") || kernel.ends_with("t16_h") {
        TINY_TILE_TOKENS
    } else {
        VERIFY_TILE_TOKENS
    };
    encoder_ref.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: out_dim.div_ceil(32),
            height: tokens.div_ceil(tile),
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: split_parts * 32,
            height: 1,
            depth: 1,
        },
    );
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_pre_m5_scalar_q6_r2(
    in_dim: usize,
    out_dim: usize,
    weights: &MetalStorage,
    input: &MetalStorage,
    input_layout: &Layout,
    output: &candle_metal_kernels::metal::Buffer,
) -> Result<bool> {
    if !in_dim.is_multiple_of(GgmlDType::Q6K.block_size()) {
        return Ok(false);
    }
    let device = input.device();
    let Some(pipeline) = named_pipeline(device, "dinf_scalar_q6k_r2_sg2")? else {
        return Ok(false);
    };
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-scalar-q6k-r2-sg2");
    encoder.set_compute_pipeline_state(&pipeline);
    let encoder_ref: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    encoder_ref.set_input_buffer(0, Some(weights.buffer()), 0);
    encoder_ref.set_input_buffer(
        1,
        Some(input.buffer()),
        input_layout.start_offset() * DType::F32.size_in_bytes(),
    );
    encoder_ref.set_output_buffer(2, Some(output), 0);
    encoder_ref.set_bytes(3, &(in_dim as u32));
    encoder_ref.set_bytes(4, &(out_dim as u32));
    encoder_ref.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: out_dim.div_ceil(4),
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 64,
            height: 1,
            depth: 1,
        },
    );
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_scalar_q4k_r2_sg4(
    in_dim: usize,
    out_dim: usize,
    rows: usize,
    weights: &MetalStorage,
    input: &MetalStorage,
    input_layout: &Layout,
    output: &candle_metal_kernels::metal::Buffer,
) -> Result<bool> {
    if rows == 0
        || !in_dim.is_multiple_of(GgmlDType::Q4K.block_size())
        || in_dim > u32::MAX as usize
        || out_dim > u32::MAX as usize
    {
        return Ok(false);
    }
    let device = input.device();
    let Some(pipeline) = named_pipeline(device, "dinf_scalar_q4k_r2_sg4")? else {
        return Ok(false);
    };
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-scalar-q4k-r2-sg4");
    encoder.set_compute_pipeline_state(&pipeline);
    let encoder_ref: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    encoder_ref.set_input_buffer(0, Some(weights.buffer()), 0);
    encoder_ref.set_input_buffer(
        1,
        Some(input.buffer()),
        input_layout.start_offset() * DType::F32.size_in_bytes(),
    );
    encoder_ref.set_output_buffer(2, Some(output), 0);
    encoder_ref.set_bytes(3, &(in_dim as u32));
    encoder_ref.set_bytes(4, &(out_dim as u32));
    encoder_ref.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: out_dim.div_ceil(8),
            height: rows,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_legacy_qmatmul(
    dtype: GgmlDType,
    in_dim: usize,
    out_dim: usize,
    batch: usize,
    tokens: usize,
    profile: MetalTensorProfile,
    weights: &MetalStorage,
    input: &MetalStorage,
    input_layout: &Layout,
    output: &candle_metal_kernels::metal::Buffer,
    output_shape: &Shape,
    decode_rows: bool,
) -> Result<()> {
    let packed_ratio = dtype.type_size() as f32 / dtype.block_size() as f32;
    let kernel_dtype = match dtype {
        GgmlDType::Q4_0 => candle_metal_kernels::GgmlDType::Q4_0,
        GgmlDType::Q5_1 => candle_metal_kernels::GgmlDType::Q5_1,
        GgmlDType::Q8_0 => candle_metal_kernels::GgmlDType::Q8_0,
        GgmlDType::Q4K => candle_metal_kernels::GgmlDType::Q4K,
        GgmlDType::Q5K => candle_metal_kernels::GgmlDType::Q5K,
        GgmlDType::Q6K => candle_metal_kernels::GgmlDType::Q6K,
        _ => unreachable!("unsupported Metal tensor quantization"),
    };
    let device = input.device();
    if dtype == GgmlDType::Q4K
        && (tokens == 1 || decode_rows)
        && batch == 1
        && dispatch_scalar_q4k_r2_sg4(
            in_dim,
            out_dim,
            tokens,
            weights,
            input,
            input_layout,
            output,
        )?
    {
        return Ok(());
    }
    if profile == MetalTensorProfile::Default
        && dtype == GgmlDType::Q6K
        && (tokens == 1 || decode_rows)
        && (batch == 1 || decode_rows)
        && in_dim.is_multiple_of(GgmlDType::Q6K.block_size())
        && in_dim <= u32::MAX as usize
        && out_dim <= u32::MAX as usize
        && let Some(total_rows) = batch.checked_mul(tokens)
        && total_rows > 0
        && total_rows <= u32::MAX as usize
        && let (kernel, tile_tokens, label) = if total_rows == 1 {
            ("dinf_scalar_q6k_r1_sg4", 1usize, "dinf-scalar-q6k-r1-sg4")
        } else {
            (
                "dinf_scalar_q6k_batch_r1_sg4_2",
                2usize,
                "dinf-scalar-q6k-batch-r1-sg4-2",
            )
        }
        && let Some(pipeline) = named_pipeline(device, kernel)?
    {
        let encoder = device.command_encoder()?;
        encoder.set_label(label);
        encoder.set_compute_pipeline_state(&pipeline);
        let e: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        e.set_input_buffer(0, Some(weights.buffer()), 0);
        e.set_input_buffer(
            1,
            Some(input.buffer()),
            input_layout.start_offset() * DType::F32.size_in_bytes(),
        );
        e.set_output_buffer(2, Some(output), 0);
        e.set_bytes(3, &(in_dim as u32));
        e.set_bytes(4, &(out_dim as u32));
        e.set_bytes(5, &(total_rows as u32));
        e.dispatch_thread_groups(
            objc2_metal::MTLSize {
                width: out_dim.div_ceil(4),
                height: total_rows.div_ceil(tile_tokens),
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        return Ok(());
    }
    if profile == MetalTensorProfile::PreM5
        && dtype == GgmlDType::Q6K
        && tokens == 1
        && batch == 1
        && dispatch_pre_m5_scalar_q6_r2(in_dim, out_dim, weights, input, input_layout, output)?
    {
        return Ok(());
    }
    let encoder = device.command_encoder()?;
    if tokens == 1 || decode_rows {
        for batch_index in 0..batch {
            candle_metal_kernels::call_quantized_matmul_mv_t(
                device.device(),
                &encoder,
                device.kernels(),
                kernel_dtype,
                (1, tokens, out_dim, in_dim),
                input.buffer(),
                (input_layout.start_offset() + batch_index * tokens * in_dim)
                    * DType::F32.size_in_bytes(),
                weights.buffer(),
                batch_index * tokens * out_dim * DType::F32.size_in_bytes(),
                output,
            )
            .map_err(candle_core::MetalError::from)?;
        }
    } else {
        let weight_shape = vec![1, 1, out_dim, in_dim];
        let weight_layout = Layout::contiguous(weight_shape.clone());
        let weight_stride = weight_layout
            .stride()
            .iter()
            .map(|stride| (*stride as f32 * packed_ratio) as usize)
            .collect::<Vec<_>>();
        let input_dims = input_layout.dims();
        let input_shape = [vec![1; 4 - input_dims.len()], input_dims.to_vec()].concat();
        let input_stride = Layout::contiguous(input_shape.clone())
            .stride()
            .iter()
            .map(|stride| stride * DType::F32.size_in_bytes())
            .collect::<Vec<_>>();
        candle_metal_kernels::call_quantized_matmul_mm_t(
            device.device(),
            &encoder,
            device.kernels(),
            kernel_dtype,
            &weight_shape,
            &weight_stride,
            weights.buffer(),
            &input_shape,
            &input_stride,
            input.buffer(),
            input_layout.start_offset() * DType::F32.size_in_bytes(),
            output_shape.dims(),
            0,
            output,
        )
        .map_err(candle_core::MetalError::from)?;
    }
    Ok(())
}

/// Prompt rows staged in half for [`bf16_prefill_matmul_half`].
pub(super) struct HalfRows {
    buffer: Arc<candle_metal_kernels::metal::Buffer>,
    rows: usize,
    width: usize,
}

/// `input` `[rows, in]` F32 or F16 on a Metal 4 device as half rows, or `None` for
/// what the BF16 prompt kernels do not take.
pub(super) fn bf16_prefill_half(input: &Tensor) -> Result<Option<HalfRows>> {
    let device = input.device();
    if !supports_metal_tensor(device)?
        || (input.dtype() != DType::F32 && input.dtype() != DType::F16)
        || input.rank() != 2
    {
        return Ok(None);
    }
    let (rows, width) = input.dims2()?;
    if !width.is_multiple_of(32) || rows == 0 {
        return Ok(None);
    }
    let metal = device.as_metal_device()?;
    let input = input.contiguous()?;
    let (storage, layout) = input.storage_and_layout();
    let candle_core::Storage::Metal(storage) = &*storage else {
        return Ok(None);
    };
    let buffer = if input.dtype() == DType::F16 && layout.start_offset() == 0 {
        Arc::new(storage.buffer().clone())
    } else if input.dtype() == DType::F32 {
        cast_input_to_half(metal, storage, layout, rows * width)?
    } else {
        return Ok(None);
    };
    Ok(Some(HalfRows {
        buffer,
        rows,
        width,
    }))
}

/// `input` `[rows, in]` F32 through BF16 `weight` `[out, in]` on the Metal 4
/// matrix units, as F32 `[rows, out]`, with the activations in half. `None`
/// without Metal 4 or for shapes it does not take.
pub(super) fn bf16_prefill_matmul(input: &Tensor, weight: &Tensor) -> Result<Option<Tensor>> {
    if weight.dtype() != DType::BF16 || !weight.is_contiguous() {
        return Ok(None);
    }
    match bf16_prefill_half(input)? {
        Some(half) => bf16_prefill_matmul_half(&half, weight),
        None => Ok(None),
    }
}

/// [`bf16_prefill_matmul`] of rows already staged in half. The matrix units
/// read the BF16 weights from device memory as they are; without that
/// kernel, the half-input tile kernel the Q8_0 prompts use stages each row
/// in half (exact for magnitudes from 2^-14 up).
pub(super) fn bf16_prefill_matmul_half(half: &HalfRows, weight: &Tensor) -> Result<Option<Tensor>> {
    let device = weight.device();
    if !supports_metal_tensor(device)? || weight.dtype() != DType::BF16 || !weight.is_contiguous() {
        return Ok(None);
    }
    let (rows, in_dim) = (half.rows, half.width);
    let (out_dim, width) = weight.dims2()?;
    if width != in_dim {
        return Ok(None);
    }
    let metal = device.as_metal_device()?;
    if let Some(output) = super::inkling2_tensor_metal::try_half_rows_times_bf16_transposed(
        &half.buffer,
        rows,
        weight,
    )? {
        return Ok(Some(output));
    }
    let Some(pipeline) = named_pipeline(metal, "dinf_tensor_qmatmul_bf16_h128")? else {
        return Ok(None);
    };
    let (weight_storage, weight_layout) = weight.storage_and_layout();
    let candle_core::Storage::Metal(weight_storage) = &*weight_storage else {
        return Ok(None);
    };
    let half = &half.buffer;
    let output = metal
        .new_buffer_builder()
        .with_size_for(rows * out_dim, DType::F32)
        .with_label("dinf-bf16-prefill")
        .build()?;
    {
        let encoder = metal.command_encoder()?;
        encoder.set_label("dinf-bf16-prefill");
        encoder.set_compute_pipeline_state(&pipeline);
        let encoder_ref: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        encoder_ref.set_input_buffer(
            0,
            Some(weight_storage.buffer()),
            weight_layout.start_offset() * DType::BF16.size_in_bytes(),
        );
        encoder_ref.set_input_buffer(1, Some(half), 0);
        encoder_ref.set_output_buffer(2, Some(&output), 0);
        encoder_ref.set_bytes(3, &(in_dim as u32));
        encoder_ref.set_bytes(4, &(out_dim as u32));
        encoder_ref.set_bytes(5, &(rows as u32));
        encoder_ref.set_bytes(6, &((in_dim * 2) as u32));
        encoder_ref.set_bytes(7, &0u32);
        encoder_ref.set_threadgroup_memory_length(0, 64 * 32 * DType::F16.size_in_bytes());
        encoder_ref.dispatch_thread_groups(
            objc2_metal::MTLSize {
                width: rows.div_ceil(LARGE_TILE_TOKENS),
                height: out_dim.div_ceil(64),
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }
    Ok(Some(Tensor::from((
        candle_core::Storage::Metal(MetalStorage::new(
            output,
            metal.clone(),
            rows * out_dim,
            DType::F32,
        )),
        Shape::from((rows, out_dim)),
    ))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Module;
    use candle_core::quantized::QMatMul as CandleQMatMul;

    #[test]
    fn prefill_weight_reuse_stays_on_bounded_q4k_tiles() {
        for tokens in [1, 8, 16, 32, 63, 129, 192, 256] {
            assert!(!use_prefill_weight_reuse(GgmlDType::Q4K, tokens, 64));
        }
        for tokens in [64, 65, 96, 127, 128] {
            assert!(use_prefill_weight_reuse(GgmlDType::Q4K, tokens, 64));
            for tile in [8, 16, 32, 128] {
                assert!(!use_prefill_weight_reuse(GgmlDType::Q4K, tokens, tile));
            }
            for dtype in [
                GgmlDType::Q4_0,
                GgmlDType::Q5K,
                GgmlDType::Q6K,
                GgmlDType::Q8_0,
            ] {
                assert!(!use_prefill_weight_reuse(dtype, tokens, 64));
            }
        }
        assert!(!MetalTensorProfile::PreM5.uses_tensor_batch(128));
    }

    #[test]
    fn prefill_weight_reuse_matches_original_with_tails_offsets_and_epilogue() -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        if !supports_metal_tensor(&device)? {
            return Ok(());
        }
        assert!(
            named_pipeline(device.as_metal_device()?, "dinf_tensor_qmatmul_q4k_t64_w4")?.is_some()
        );
        for in_dim in [256, 768, 5120] {
            let out_dim = 70; // A partial output tile, unlike the real FFN shapes.
            let weights = Tensor::from_vec(
                (0..out_dim * in_dim)
                    .map(|i| (i as f32 * 0.0137).sin() * 0.2 + (i as f32 * 0.0031).cos() * 0.05)
                    .collect::<Vec<_>>(),
                (out_dim, in_dim),
                &Device::Cpu,
            )?;
            let packed = Arc::new(QTensor::quantize(&weights, GgmlDType::Q4K)?);
            let mut projection = MetalTensorQMatMul::try_from_qtensor(packed, &device)?.unwrap();
            // Exercise the tensor kernel even on pre-M5 test hosts. Production
            // retains their legacy prefill path.
            projection.profile = MetalTensorProfile::Default;
            for tokens in [64, 65, 96, 127, 128] {
                let input = Tensor::from_vec(
                    (0..(tokens + 2) * in_dim)
                        .map(|i| (i as f32 * 0.021).cos() * 0.4)
                        .collect::<Vec<_>>(),
                    (1, tokens + 2, in_dim),
                    &device,
                )?
                .narrow(1, 1, tokens)?;
                for epilogue in [false, true] {
                    projection.prefill_weight_reuse = false;
                    let expected = projection
                        .forward_with_tile_and_epilogue(&input, Some(64), epilogue)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    projection.prefill_weight_reuse = true;
                    let actual = projection
                        .forward_with_tile_and_epilogue(&input, Some(64), epilogue)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    assert!(actual.iter().all(|v| v.is_finite()));
                    assert_eq!(
                        actual, expected,
                        "in={in_dim} tokens={tokens} epilogue={epilogue}"
                    );
                }
            }
        }
        Ok(())
    }

    /// Opt-in decode vs eight-row verify cost per projection on real weights.
    #[test]
    #[ignore = "set DINF_BENCH_QWEN_GGUF to a local Qwen GGUF"]
    fn bench_qwen_verify_projections() -> Result<()> {
        let device = Device::new_metal(0)?;
        let path = std::env::var("DINF_BENCH_QWEN_GGUF")
            .map_err(|error| candle_core::Error::Msg(error.to_string()))?;
        let mut file = std::fs::File::open(path)?;
        let content = candle_core::quantized::gguf_file::Content::read(&mut file)?;
        let names = std::env::var("DINF_BENCH_TENSORS").unwrap_or_else(|_| {
            "blk.0.attn_qkv.weight,blk.0.attn_gate.weight,blk.0.ssm_out.weight,\
             blk.0.ffn_gate.weight+blk.0.ffn_up.weight,blk.0.ffn_down.weight,\
             blk.1.ffn_down.weight,blk.3.attn_q.weight,blk.3.attn_output.weight"
                .into()
        });
        for group in names.split(',') {
            let packed = group
                .split('+')
                .map(|name| content.tensor(&mut file, name, &Device::Cpu).map(Arc::new))
                .collect::<Result<Vec<_>>>()?;
            let bytes: usize = packed.iter().map(|t| t.storage_size_in_bytes()).sum();
            let projection = if packed.len() == 1 {
                MetalTensorQMatMul::try_from_qtensor(Arc::clone(&packed[0]), &device)?
            } else {
                MetalTensorQMatMul::try_from_qtensors(&packed, &device)?
            }
            .expect("Metal tensor matmul required");
            let mut line = format!("{group} {:?} {:.1}MB", projection.dtype, bytes as f64 / 1e6);
            for tokens in [1usize, 8] {
                let input = Tensor::from_vec(
                    (0..tokens * projection.in_dim)
                        .map(|i| (i as f32 * 0.021).sin() * 0.4)
                        .collect::<Vec<_>>(),
                    (1, tokens, projection.in_dim),
                    &device,
                )?;
                let mut times = Vec::new();
                for _ in 0..7 {
                    device.synchronize()?;
                    let start = std::time::Instant::now();
                    for _ in 0..50 {
                        let _output = projection.forward(&input)?;
                    }
                    device.synchronize()?;
                    times.push(start.elapsed().as_secs_f64() * 1000.0 / 50.0);
                }
                times.sort_by(f64::total_cmp);
                let ms = times[times.len() / 2];
                line += &format!("  t{tokens} {ms:.4}ms {:.0}GB/s", bytes as f64 / ms / 1e6);
            }
            eprintln!("verify_bench {line}");
        }
        Ok(())
    }

    /// Opt-in, real-weight tile comparison. Stop other GPU work before running.
    #[test]
    #[ignore = "set DINF_BENCH_QWEN_GGUF to a local Qwen GGUF"]
    fn bench_qwen_prefill_tiles() -> Result<()> {
        let device = Device::new_metal(0)?;
        assert_eq!(
            metal_tensor_profile(&device)?,
            MetalTensorProfile::Default,
            "this benchmark measures the M5 tensor-prefill path"
        );
        let path = std::env::var("DINF_BENCH_QWEN_GGUF")
            .map_err(|error| candle_core::Error::Msg(error.to_string()))?;
        let mut file = std::fs::File::open(path)?;
        let content = candle_core::quantized::gguf_file::Content::read(&mut file)?;
        for names in [
            vec!["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"],
            vec!["blk.0.ffn_down.weight"],
        ] {
            let packed = names
                .iter()
                .map(|name| content.tensor(&mut file, name, &Device::Cpu).map(Arc::new))
                .collect::<Result<Vec<_>>>()?;
            let mut projection = if packed.len() == 1 {
                MetalTensorQMatMul::try_from_qtensor(Arc::clone(&packed[0]), &device)?
            } else {
                MetalTensorQMatMul::try_from_qtensors(&packed, &device)?
            }
            .expect("Metal tensor matmul required");
            let variants = [(32, false), (64, false), (128, false), (64, true)];
            for tokens in [64, 128, 192, 256] {
                let input = Tensor::from_vec(
                    (0..tokens * projection.in_dim)
                        .map(|i| (i as f32 * 0.021).sin() * 0.4)
                        .collect::<Vec<_>>(),
                    (1, tokens, projection.in_dim),
                    &device,
                )?;
                projection.prefill_weight_reuse = false;
                let reference = projection
                    .forward_with_tile(&input, Some(64))?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let mut runs = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
                for repeat in 0..7 {
                    for offset in 0..variants.len() {
                        let slot = (repeat + offset) % variants.len();
                        let (tile, reuse) = variants[slot];
                        projection.prefill_weight_reuse = reuse;
                        let actual = projection
                            .forward_with_tile(&input, Some(tile))?
                            .flatten_all()?
                            .to_vec1::<f32>()?;
                        let diff = reference
                            .iter()
                            .zip(&actual)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0f32, f32::max);
                        assert!(actual.iter().chain(&reference).all(|v| v.is_finite()));
                        assert_eq!(actual.len(), reference.len());
                        assert_eq!(
                            diff, 0.0,
                            "{names:?} tokens={tokens} tile={tile} reuse={reuse}"
                        );
                        if repeat == 0 {
                            eprintln!(
                                "tile_check {names:?} {:?} tokens={tokens} tile={tile} reuse={reuse} max_abs={diff}",
                                projection.dtype
                            );
                        }
                        device.synchronize()?;
                        let start = std::time::Instant::now();
                        for _ in 0..20 {
                            let _output = projection.forward_with_tile(&input, Some(tile))?;
                        }
                        device.synchronize()?;
                        runs[slot].push(start.elapsed().as_secs_f64() * 1000.0 / 20.0);
                    }
                }
                for ((tile, reuse), mut times) in variants.into_iter().zip(runs) {
                    times.sort_by(f64::total_cmp);
                    eprintln!(
                        "tile_bench {names:?} {:?} tokens={tokens} tile={tile} reuse={reuse} median_ms={:.4} runs_ms={times:?}",
                        projection.dtype,
                        times[times.len() / 2]
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn independent_decode_rows_match_scalar_f32_with_offsets() -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        if !supports_metal_tensor(&device)? {
            return Ok(());
        }
        for dtype in [GgmlDType::Q4K, GgmlDType::Q6K, GgmlDType::Q8_0] {
            let source = Tensor::from_vec(
                (0..520 * 512)
                    .map(|i| (i as f32 * 0.0137).sin() * 0.2)
                    .collect::<Vec<_>>(),
                (520, 512),
                &Device::Cpu,
            )?;
            let packed = Arc::new(QTensor::quantize(&source, dtype)?);
            let projection = MetalTensorQMatMul::try_from_qtensor(packed, &device)?.unwrap();
            let input = Tensor::from_vec(
                (0..9 * 512)
                    .map(|i| (i as f32 * 0.021).cos() * 0.4)
                    .collect::<Vec<_>>(),
                (1, 9, 512),
                &device,
            )?;
            for rows in [2, 3, 4, 8] {
                let input = input.narrow(1, 1, rows)?;
                let actual = projection.forward_decode_rows(&input)?;
                for row in 0..rows {
                    let expected = projection.forward(&input.narrow(1, row, 1)?)?;
                    let actual = actual.narrow(1, row, 1)?.flatten_all()?.to_vec1::<f32>()?;
                    let expected = expected.flatten_all()?.to_vec1::<f32>()?;
                    for (&a, &b) in actual.iter().zip(&expected) {
                        assert!(a.is_finite() && b.is_finite());
                        assert!(
                            (a - b).abs() < 2e-5,
                            "{dtype:?}: rows {rows}, lane {row}: {a} != {b}"
                        );
                    }
                }
            }
            assert!(
                projection
                    .forward_decode_rows(&Tensor::zeros((1, 2, 256), DType::F32, &device)?)
                    .is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn apple_soc_generation_parses_m1_without_matching_m10() {
        assert_eq!(apple_soc_generation("Apple M1"), Some(1));
        assert_eq!(apple_soc_generation("Apple M1 Pro"), Some(1));
        assert_eq!(apple_soc_generation("Apple M1 Max"), Some(1));
        assert_eq!(apple_soc_generation("Apple M5"), Some(5));
        assert_eq!(apple_soc_generation("Apple M10 Pro"), Some(10));
        assert_eq!(apple_soc_generation("AMD Radeon Pro"), None);
    }

    fn f64_qmatmul_reference(
        dequantized: &[Vec<f32>],
        input: &[f32],
        tokens: usize,
        in_dim: usize,
    ) -> Vec<f64> {
        let out_dim = dequantized.len();
        let mut reference = vec![0f64; tokens * out_dim];
        for token in 0..tokens {
            for (row, weights) in dequantized.iter().enumerate() {
                let mut sum = 0f64;
                for column in 0..in_dim {
                    sum += f64::from(input[token * in_dim + column]) * f64::from(weights[column]);
                }
                reference[token * out_dim + row] = sum;
            }
        }
        reference
    }

    fn assert_f64_qmatmul_contract(actual: &[f32], reference: &[f64], label: &str) {
        assert_eq!(
            actual.len(),
            reference.len(),
            "{label}: output length differs"
        );
        let mut max_abs = 0f64;
        let mut squared_error = 0f64;
        let mut squared_reference = 0f64;
        for (&actual, &reference) in actual.iter().zip(reference) {
            assert!(
                actual.is_finite() && reference.is_finite(),
                "{label}: non-finite output"
            );
            let error = f64::from(actual) - reference;
            max_abs = max_abs.max(error.abs());
            squared_error += error * error;
            squared_reference += reference * reference;
        }
        let relative_l2 = (squared_error / squared_reference.max(f64::EPSILON)).sqrt();
        // Metal 4 stages quantized weights through half before the strict
        // float-input accumulation. Keep the contract independent of another
        // GPU reduction order: this bound is against the dequantized F64 dot
        // product, with margin over the observed Q8_0 worst case (~9.6e-4).
        assert!(
            max_abs <= 2e-3 && relative_l2 <= 1e-4,
            "{label}: max_abs={max_abs:.6e}, relative_l2={relative_l2:.6e}"
        );
    }

    #[test]
    fn q8_tensor_paths_preserve_float_input_precision() -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        if !supports_metal_tensor(&device)? {
            return Ok(());
        }
        // Cover ordinary tensor tiles, K32 split verification, and the K16
        // fallback selected when K is divisible by 128 but not 256. Test both
        // one verification block and four blocks in a shared dispatch.
        for (out_dim, in_dim, kernel) in [
            (520, 512, "dinf_tensor_qmatmul_q8_0_t8"),
            (8448, 512, "dinf_tensor_qmatmul_q8_0_ksplit_k32_t8"),
            (8448, 384, "dinf_tensor_qmatmul_q8_0_ksplit_t8"),
        ] {
            assert!(named_pipeline(device.as_metal_device()?, kernel)?.is_some());
            let source = Tensor::from_vec(
                (0..out_dim * in_dim)
                    .map(|i| (i as f32 * 0.0137).sin() * 0.2)
                    .collect::<Vec<_>>(),
                (out_dim, in_dim),
                &Device::Cpu,
            )?;
            let packed = Arc::new(QTensor::quantize(&source, GgmlDType::Q8_0)?);
            let reference_weights = packed.dequantize(&Device::Cpu)?.to_vec2::<f32>()?;
            let mut projection = MetalTensorQMatMul::try_from_qtensor(packed, &device)?.unwrap();
            // Exercise these kernels on pre-M5 hosts too, regardless of the
            // production policy for longer batches on those devices.
            projection.profile = MetalTensorProfile::Default;
            for tokens in [8, 32] {
                let values = (0..(tokens + 1) * in_dim)
                    .map(|i| (i as f32 * 0.021).cos() * 0.4)
                    .collect::<Vec<_>>();
                let input = Tensor::from_vec(values.clone(), (1, tokens + 1, in_dim), &device)?
                    .narrow(1, 1, tokens)?;
                let actual = projection
                    .forward_with_tile(&input, Some(VERIFY_TILE_TOKENS))?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let reference =
                    f64_qmatmul_reference(&reference_weights, &values[in_dim..], tokens, in_dim);
                assert_f64_qmatmul_contract(
                    &actual,
                    &reference,
                    &format!("Q8_0 {kernel} tokens={tokens}"),
                );
            }
        }
        Ok(())
    }

    #[test]
    fn q8_prefill_tiles_match_half_staged_reference() -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        if !supports_metal_tensor(&device)? {
            return Ok(());
        }
        // Prefill tiles stage both operands in half, as llama.cpp's
        // kernel_mul_mm does. Compare against an F64 dot product of the
        // half-rounded weights and activations, so only the float
        // accumulation order may differ.
        let (out_dim, in_dim) = (200, 4096);
        let source = Tensor::from_vec(
            (0..out_dim * in_dim)
                .map(|i| (i as f32 * 0.0137).sin() * 0.2)
                .collect::<Vec<_>>(),
            (out_dim, in_dim),
            &Device::Cpu,
        )?;
        let packed = Arc::new(QTensor::quantize(&source, GgmlDType::Q8_0)?);
        let half_weights = packed
            .dequantize(&Device::Cpu)?
            .to_vec2::<f32>()?
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|w| half::f16::from_f32(w).to_f32())
                    .collect()
            })
            .collect::<Vec<Vec<f32>>>();
        let mut projection = MetalTensorQMatMul::try_from_qtensor(packed, &device)?.unwrap();
        projection.profile = MetalTensorProfile::Default;
        for (tokens, tile) in [(70, MEDIUM_TILE_TOKENS), (129, LARGE_TILE_TOKENS)] {
            let values = (0..tokens * in_dim)
                .map(|i| (i as f32 * 0.021).cos() * 0.4 + (i % 7) as f32 * 1e-3)
                .collect::<Vec<_>>();
            let input = Tensor::from_vec(values.clone(), (1, tokens, in_dim), &device)?;
            let actual = projection
                .forward_with_tile(&input, Some(tile))?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let half_values = values
                .iter()
                .map(|&v| half::f16::from_f32(v).to_f32())
                .collect::<Vec<_>>();
            let reference = f64_qmatmul_reference(&half_weights, &half_values, tokens, in_dim);
            let (mut max_abs, mut squared_error, mut squared_reference) = (0f64, 0f64, 0f64);
            for (&actual, &reference) in actual.iter().zip(&reference) {
                assert!(actual.is_finite());
                let error = f64::from(actual) - reference;
                max_abs = max_abs.max(error.abs());
                squared_error += error * error;
                squared_reference += reference * reference;
            }
            let relative_l2 = (squared_error / squared_reference).sqrt();
            eprintln!("Q8_0 prefill tile={tile}: max_abs={max_abs:e}, relative_l2={relative_l2:e}");
            assert!(
                max_abs <= 1e-4 && relative_l2 <= 1e-6,
                "Q8_0 prefill tile={tile}: max_abs={max_abs:e}, relative_l2={relative_l2:e}"
            );
        }
        Ok(())
    }

    /// Q8_0 prompt batches of any size give the same per-row results, so a
    /// prompt's output does not depend on how it is chunked.
    #[test]
    fn q8_0_prompt_rows_do_not_depend_on_batch_size() -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        if !supports_metal_tensor(&device)?
            || metal_tensor_profile(&device)? != MetalTensorProfile::Default
        {
            return Ok(());
        }
        let (width, in_dim, tokens) = (520usize, 512usize, 150usize);
        let source = Tensor::from_vec(
            (0..width * in_dim)
                .map(|i| (i as f32 * 0.0137).sin() * 0.2)
                .collect::<Vec<_>>(),
            (width, in_dim),
            &Device::Cpu,
        )?;
        let packed = Arc::new(QTensor::quantize(&source, GgmlDType::Q8_0)?);
        let projection = MetalTensorQMatMul::try_from_qtensor(packed, &device)?.unwrap();
        let input = Tensor::from_vec(
            (0..tokens * in_dim)
                .map(|i| (i as f32 * 0.021).cos() * 0.4)
                .collect::<Vec<_>>(),
            (1, tokens, in_dim),
            &device,
        )?;
        let whole = projection
            .forward(&input)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for chunk in [2usize, 7, 8, 9, 16, 31, 33, 64, 100] {
            let mut start = 0;
            while start < tokens {
                let len = chunk.min(tokens - start);
                let part = projection
                    .forward(&input.narrow(1, start, len)?)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                assert_eq!(
                    part.as_slice(),
                    &whole[start * width..(start + len) * width],
                    "chunk {chunk} at token {start}"
                );
                start += len;
            }
        }
        Ok(())
    }

    #[test]
    fn shared_verification_tiles_match_separate_blocks() -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        if !supports_metal_tensor(&device)? {
            return Ok(());
        }
        for dtype in [GgmlDType::Q4K, GgmlDType::Q6K, GgmlDType::Q8_0] {
            for width in [520, 8448] {
                let source = Tensor::from_vec(
                    (0..width * 512)
                        .map(|i| (i as f32 * 0.0137).sin() * 0.2)
                        .collect::<Vec<_>>(),
                    (width, 512),
                    &Device::Cpu,
                )?;
                let packed = Arc::new(QTensor::quantize(&source, dtype)?);
                let reference_weights = if dtype == GgmlDType::Q8_0 && width == 8448 {
                    Some(packed.dequantize(&Device::Cpu)?.to_vec2::<f32>()?)
                } else {
                    None
                };
                let mut projection =
                    MetalTensorQMatMul::try_from_qtensor(Arc::clone(&packed), &device)?.unwrap();
                let production_profile = projection.profile;
                let input_values = (0..33 * 512)
                    .map(|i| (i as f32 * 0.021).cos() * 0.4)
                    .collect::<Vec<_>>();
                let input = Tensor::from_vec(input_values.clone(), (1, 33, 512), &device)?;
                if production_profile == MetalTensorProfile::PreM5
                    && dtype == GgmlDType::Q8_0
                    && width == 8448
                {
                    // Preserve the actual M1-M4 production split as a
                    // separate contract: long batches use legacy GEMM while
                    // each eight-token verification block uses Metal 4.
                    // These reductions are not required to be bitwise equal,
                    // but both must stay within the independent F64 bound.
                    let production_input = input.narrow(1, 1, 4 * 8)?;
                    let production_shared = projection
                        .forward_with_tile(&production_input, Some(8))?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    let mut production_separate = Vec::with_capacity(production_shared.len());
                    for lane in 0..4 {
                        production_separate.extend(
                            projection
                                .forward(&production_input.narrow(1, lane * 8, 8)?)?
                                .flatten_all()?
                                .to_vec1::<f32>()?,
                        );
                    }
                    let Some(dequantized) = reference_weights.as_deref() else {
                        unreachable!("Q8_0 production reference weights must be present");
                    };
                    let reference = f64_qmatmul_reference(
                        dequantized,
                        &input_values[512..(512 + 4 * 8 * 512)],
                        4 * 8,
                        512,
                    );
                    assert_f64_qmatmul_contract(
                        &production_shared,
                        &reference,
                        "Q8_0 pre-M5 shared legacy path",
                    );
                    assert_f64_qmatmul_contract(
                        &production_separate,
                        &reference,
                        "Q8_0 pre-M5 separate Metal 4 path",
                    );
                }
                // This test exercises the Metal 4 tiled kernels themselves.
                // Pre-M5 production intentionally routes batches over eight
                // tokens through Candle's legacy GEMM, so comparing that
                // fallback to the tensor kernel would conflate two valid
                // reduction paths (and is what made the old assertion fail on
                // M1). The fallback has its own parity coverage below.
                projection.profile = MetalTensorProfile::Default;
                // Each block is verified on its own with the same explicit
                // tile. Ordinary Q8_0 prompt batches use the half-activation
                // kernel instead, so they agree with each other at every
                // size rather than with verification blocks.
                for lanes in [2, 3, 4] {
                    let input = input.narrow(1, 1, lanes * 8)?;
                    let shared = projection.forward_with_tile(&input, Some(8))?;
                    let shared_values = shared.flatten_all()?.to_vec1::<f32>()?;
                    let mut separate_values = Vec::with_capacity(shared_values.len());
                    for lane in 0..lanes {
                        let separate = projection
                            .forward_with_tile(&input.narrow(1, lane * 8, 8)?, Some(8))?
                            .flatten_all()?
                            .to_vec1::<f32>()?;
                        let shared = shared
                            .narrow(1, lane * 8, 8)?
                            .flatten_all()?
                            .to_vec1::<f32>()?;
                        for (a, b) in shared.iter().zip(&separate) {
                            assert!(
                                a.is_finite() && b.is_finite() && (a - b).abs() < 2e-5,
                                "{dtype:?} width={width} lanes={lanes} lane={lane}: {a} != {b}"
                            );
                        }
                        separate_values.extend(separate);
                    }
                    if lanes == 4 {
                        let Some(dequantized) = reference_weights.as_deref() else {
                            continue;
                        };
                        let reference = f64_qmatmul_reference(
                            dequantized,
                            &input_values[512..(512 + lanes * 8 * 512)],
                            lanes * 8,
                            512,
                        );
                        assert_f64_qmatmul_contract(
                            &shared_values,
                            &reference,
                            &format!("Q8_0 shared width={width} lanes={lanes}"),
                        );
                        assert_f64_qmatmul_contract(
                            &separate_values,
                            &reference,
                            &format!("Q8_0 separate width={width} lanes={lanes}"),
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn pre_m5_profile_keeps_narrow_tensor_batches_and_uses_seven_token_blocks() {
        for name in ["Apple M1 Pro", "Apple M2 Max", "Apple M3", "Apple M4 Ultra"] {
            let profile = MetalTensorProfile::from_device_name(name);
            assert_eq!(profile, MetalTensorProfile::PreM5);
            assert!(profile.uses_tensor_batch(7));
            assert!(profile.uses_tensor_batch(8));
            assert!(!profile.uses_tensor_batch(9));
            assert!(!profile.uses_tensor_batch(128));
            assert_eq!(profile.preferred_speculative_block_size(8), 7);
            assert_eq!(profile.preferred_speculative_block_size(6), 6);
        }

        let m5 = MetalTensorProfile::from_device_name("Apple M5 Max");
        assert_eq!(m5, MetalTensorProfile::Default);
        assert!(m5.uses_tensor_batch(128));
        assert_eq!(m5.preferred_speculative_block_size(8), 8);
    }

    #[test]
    fn pre_m5_scalar_q6k_matches_candle() -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        if !supports_metal_tensor(&device)?
            || metal_tensor_profile(&device)? != MetalTensorProfile::PreM5
        {
            return Ok(());
        }

        for (in_dim, out_dim) in [(256, 67), (512, 1024), (768, 1023)] {
            let weights = (0..out_dim * in_dim)
                .map(|index| {
                    let x = index as f32;
                    (x * 0.0137).sin() * 0.2 + (x * 0.0031).cos() * 0.05
                })
                .collect::<Vec<_>>();
            let weights =
                Tensor::from_vec(weights, (out_dim, in_dim), &Device::Cpu)?.to_device(&device)?;
            let packed = Arc::new(QTensor::quantize(&weights, GgmlDType::Q6K)?);
            let candle = CandleQMatMul::from_arc(Arc::clone(&packed))?;
            let optimized = MetalTensorQMatMul::try_from_qtensor(packed, &device)?
                .expect("pre-M5 Metal Q6_K matmul should be available");
            let input = (0..in_dim)
                .map(|index| {
                    let x = index as f32;
                    (x * 0.021).sin() * 0.4 - (x * 0.007).cos() * 0.1
                })
                .collect::<Vec<_>>();
            let input = Tensor::from_vec(input, (1, 1, in_dim), &device)?;

            let expected = candle.forward(&input)?.flatten_all()?.to_vec1::<f32>()?;
            let actual = optimized.forward(&input)?.flatten_all()?.to_vec1::<f32>()?;
            let mut max_abs = 0f32;
            let mut squared_error = 0f64;
            let mut squared_reference = 0f64;
            for (actual, expected) in actual.iter().zip(&expected) {
                let error = (actual - expected).abs();
                max_abs = max_abs.max(error);
                squared_error += f64::from(error).powi(2);
                squared_reference += f64::from(*expected).powi(2);
            }
            let relative_rmse = (squared_error / squared_reference.max(f64::EPSILON)).sqrt();
            assert!(
                max_abs < 2e-5,
                "Q6_K {out_dim}x{in_dim} maximum error {max_abs} is too high"
            );
            assert!(
                relative_rmse < 1e-6,
                "Q6_K {out_dim}x{in_dim} relative RMSE {relative_rmse} is too high"
            );
        }
        Ok(())
    }

    #[test]
    fn pre_m5_decode_rows_keep_scalar_q6_override() -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        if !supports_metal_tensor(&device)? {
            return Ok(());
        }
        let weights = Tensor::from_vec(
            (0..67 * 512)
                .map(|i| (i as f32 * 0.0137).sin() * 0.2)
                .collect::<Vec<_>>(),
            (67, 512),
            &Device::Cpu,
        )?;
        let packed = Arc::new(QTensor::quantize(&weights, GgmlDType::Q6K)?);
        let mut projection = MetalTensorQMatMul::try_from_qtensor(packed, &device)?.unwrap();
        // Exercise the policy and kernel on M5 too; it does not require an
        // older host to check the independent-row fallback's exact math.
        projection.profile = MetalTensorProfile::PreM5;
        let input = Tensor::from_vec(
            (0..5 * 512)
                .map(|i| (i as f32 * 0.021).cos() * 0.4)
                .collect::<Vec<_>>(),
            (1, 5, 512),
            &device,
        )?
        .narrow(1, 1, 4)?;
        for input in [input.clone(), input.squeeze(0)?] {
            let actual = projection.forward_decode_rows(&input)?;
            for row in 0..4 {
                let expected = projection.forward(&input.narrow(D::Minus2, row, 1)?)?;
                let bits = |x: Tensor| -> Result<Vec<u32>> {
                    Ok(x.flatten_all()?
                        .to_vec1::<f32>()?
                        .into_iter()
                        .map(f32::to_bits)
                        .collect())
                };
                assert_eq!(bits(actual.narrow(D::Minus2, row, 1)?)?, bits(expected)?);
            }
        }
        Ok(())
    }

    #[test]
    fn qwen35_q6k_ffn_down_residual_matches_unfused_at_real_geometry() -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        if !supports_metal_tensor(&device)?
            || metal_tensor_profile(&device)? != MetalTensorProfile::PreM5
        {
            return Ok(());
        }

        // Exact Qwen3.5-4B FFN down-projection geometry.
        let in_dim = 9216;
        let out_dim = 2560;
        let weights = (0..out_dim * in_dim)
            .map(|index| {
                let row = index / in_dim;
                let column = index % in_dim;
                let mixed = (row * 131 + column * 17) % 4093;
                (mixed as f32 - 2046.0) * (0.000_019 + (row % 7) as f32 * 0.000_001)
            })
            .collect::<Vec<_>>();
        let weights = Tensor::from_vec(weights, (out_dim, in_dim), &Device::Cpu)?;
        let packed = Arc::new(QTensor::quantize(&weights, GgmlDType::Q6K)?);
        let projection = MetalTensorQMatMul::try_from_qtensor(packed, &device)?
            .expect("pre-M5 Metal Q6_K matmul should be available");

        // Narrow the leading dimension so both input bindings exercise a
        // non-zero contiguous buffer offset.
        let input = (0..2 * in_dim)
            .map(|index| {
                let x = index as f32;
                (x * 0.013).sin() * 0.31 - (x * 0.0037).cos() * 0.07
            })
            .collect::<Vec<_>>();
        let input = Tensor::from_vec(input, (2, 1, in_dim), &device)?.narrow(0, 1, 1)?;
        let residual = (0..2 * out_dim)
            .map(|index| match index % 11 {
                0 => 1_000.0,
                1 => -1_000.0,
                2 => f32::EPSILON,
                3 => -f32::EPSILON,
                _ => ((index as f32) * 0.017).sin() * 0.9,
            })
            .collect::<Vec<_>>();
        let residual = Tensor::from_vec(residual, (2, 1, out_dim), &device)?.narrow(0, 1, 1)?;

        let projected = projection.forward(&input)?;
        let expected = (&projected + &residual)?.flatten_all()?.to_vec1::<f32>()?;
        let actual = projection
            .forward_residual(&input, &residual)?
            .expect("real Qwen3.5 FFN geometry should use the fused residual epilogue")
            .flatten_all()?
            .to_vec1::<f32>()?;
        let max_abs = expected
            .iter()
            .zip(&actual)
            .map(|(expected, actual)| (expected - actual).abs())
            .fold(0f32, f32::max);
        eprintln!("real Qwen3.5 FFN fused residual max_abs={max_abs:.8}");
        assert!(actual.iter().all(|value| value.is_finite()));
        assert!(
            max_abs < 2e-5,
            "fused Q6_K FFN residual differs by {max_abs}"
        );
        Ok(())
    }

    #[test]
    fn qwen35_q8_ssm_residual_matches_unfused_at_real_geometries() -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        if !supports_metal_tensor(&device)?
            || metal_tensor_profile(&device)? != MetalTensorProfile::PreM5
        {
            return Ok(());
        }

        let in_dim = 4096;
        for out_dim in [2560usize, 4096usize] {
            let weights = (0..out_dim * in_dim)
                .map(|index| {
                    let row = index / in_dim;
                    let column = index % in_dim;
                    let mixed = (row * 131 + column * 17) % 4093;
                    (mixed as f32 - 2046.0) * (0.000_019 + (row % 7) as f32 * 0.000_001)
                })
                .collect::<Vec<_>>();
            let weights = Tensor::from_vec(weights, (out_dim, in_dim), &Device::Cpu)?;
            let packed = Arc::new(QTensor::quantize(&weights, GgmlDType::Q8_0)?);
            let projection = MetalTensorQMatMul::try_from_qtensor(packed, &device)?
                .expect("pre-M5 Metal Q8_0 matmul should be available");

            for rank3 in [false, true] {
                let input = (0..2 * in_dim)
                    .map(|index| {
                        let x = index as f32;
                        (x * 0.013).sin() * 0.31 - (x * 0.0037).cos() * 0.07
                    })
                    .collect::<Vec<_>>();
                let input = Tensor::from_vec(input, (2, 1, in_dim), &device)?.narrow(0, 1, 1)?;
                let residual = (0..2 * out_dim)
                    .map(|index| match index % 11 {
                        0 => 1_000.0,
                        1 => -1_000.0,
                        2 => f32::EPSILON,
                        3 => -f32::EPSILON,
                        _ => ((index as f32) * 0.017).sin() * 0.9,
                    })
                    .collect::<Vec<_>>();
                let residual =
                    Tensor::from_vec(residual, (2, 1, out_dim), &device)?.narrow(0, 1, 1)?;
                let input = if rank3 { input } else { input.squeeze(0)? };
                let residual = if rank3 {
                    residual
                } else {
                    residual.squeeze(0)?
                };

                let norm_weight = Tensor::from_vec(
                    (0..out_dim)
                        .map(|index| 0.75 + (index % 17) as f32 * 0.015)
                        .collect::<Vec<_>>(),
                    out_dim,
                    &device,
                )?;
                let projected = projection.forward(&input)?;
                let (expected_residual, expected_norm) =
                    crate::architectures::fused_norm_metal::try_fused_add_rms_norm(
                        &residual,
                        &projected,
                        &norm_weight,
                        1e-6,
                    )?
                    .expect("real Qwen3.5 SSM shape should use fused add/RMSNorm");
                let actual_residual = projection
                    .forward_qwen35_ssm_residual(&input, &residual)?
                    .expect("real Qwen3.5 SSM geometry should use the fused residual epilogue");
                let actual_norm = crate::architectures::fused_norm_metal::try_fused_rms_norm(
                    &actual_residual,
                    &norm_weight,
                    1e-6,
                )?
                .expect("real Qwen3.5 SSM shape should use fused RMSNorm");
                let expected = expected_residual.flatten_all()?.to_vec1::<f32>()?;
                let actual = actual_residual.flatten_all()?.to_vec1::<f32>()?;
                let max_abs = expected
                    .iter()
                    .zip(&actual)
                    .map(|(expected, actual)| (expected - actual).abs())
                    .fold(0f32, f32::max);
                eprintln!(
                    "real Qwen3.5 Q8 SSM fused residual {out_dim} rank3={rank3} max_abs={max_abs:.8}"
                );
                assert!(actual.iter().all(|value| value.is_finite()));
                assert!(
                    max_abs < 2e-5,
                    "fused Q8_0 SSM residual differs by {max_abs}"
                );
                let expected_norm = expected_norm.flatten_all()?.to_vec1::<f32>()?;
                let actual_norm = actual_norm.flatten_all()?.to_vec1::<f32>()?;
                let norm_max_abs = expected_norm
                    .iter()
                    .zip(&actual_norm)
                    .map(|(expected, actual)| (expected - actual).abs())
                    .fold(0f32, f32::max);
                assert!(
                    norm_max_abs < 2e-5,
                    "fused Q8_0 SSM residual/RMSNorm differs by {norm_max_abs}"
                );
            }

            let multi_token = Tensor::zeros((1, 2, in_dim), DType::F32, &device)?;
            let multi_residual = Tensor::zeros((1, 2, out_dim), DType::F32, &device)?;
            assert!(
                projection
                    .forward_qwen35_ssm_residual(&multi_token, &multi_residual)?
                    .is_none(),
                "fused Q8_0 SSM residual accepted multi-token input"
            );
        }
        Ok(())
    }

    fn compare_qwen35_single_token_groups(
        device: &Device,
        dtype: GgmlDType,
        in_dim: usize,
        group_widths: &[usize],
    ) -> Result<()> {
        let mut row_base = 0usize;
        let mut packed = Vec::with_capacity(group_widths.len());
        for &out_dim in group_widths {
            let weights = (0..out_dim * in_dim)
                .map(|index| {
                    let row = row_base + index / in_dim;
                    let column = index % in_dim;
                    let mixed = (row * 131 + column * 17) % 4093;
                    (mixed as f32 - 2046.0) * (0.000_019 + (row % 7) as f32 * 0.000_001)
                })
                .collect::<Vec<_>>();
            let weights = Tensor::from_vec(weights, (out_dim, in_dim), &Device::Cpu)?;
            packed.push(Arc::new(QTensor::quantize(&weights, dtype)?));
            row_base += out_dim;
        }
        let mut separate = packed
            .iter()
            .map(|weights| MetalTensorQMatMul::try_from_qtensor(Arc::clone(weights), device))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .map(|projection| projection.expect("single projection should be available"))
            .collect::<Vec<_>>();
        let mut grouped = MetalTensorQMatMul::try_from_qtensors(&packed, device)?
            .expect("grouped projection should be available");

        let input = (0..2 * in_dim)
            .map(|index| {
                let x = index as f32;
                (x * 0.013).sin() * 0.31 - (x * 0.0037).cos() * 0.07
            })
            .collect::<Vec<_>>();
        let input = Tensor::from_vec(input, (2, 1, in_dim), device)?.narrow(0, 1, 1)?;
        let compare = |profile: MetalTensorProfile,
                       separate: &[MetalTensorQMatMul],
                       grouped: &MetalTensorQMatMul|
         -> Result<()> {
            let expected = separate
                .iter()
                .map(|projection| projection.forward(&input))
                .collect::<Result<Vec<_>>>()?;
            let actual = grouped
                .forward_single_token_groups(&input)?
                .expect("single-token grouped output should be available");
            assert_eq!(actual.len(), expected.len());
            for (group, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(actual.shape(), expected.shape());
                let actual = actual.flatten_all()?.to_vec1::<f32>()?;
                let expected = expected.flatten_all()?.to_vec1::<f32>()?;
                let max_abs = actual
                    .iter()
                    .zip(&expected)
                    .map(|(actual, expected)| (actual - expected).abs())
                    .fold(0f32, f32::max);
                eprintln!(
                    "{dtype:?} {} grouped projection {group} max_abs={max_abs:.8}",
                    profile.label()
                );
                assert!(actual.iter().all(|value| value.is_finite()));
                assert!(
                    max_abs < 2e-5,
                    "{dtype:?} {} grouped projection {group} differs by {max_abs}",
                    profile.label()
                );
            }
            Ok(())
        };

        let native_profile = grouped.profile;
        compare(native_profile, &separate, &grouped)?;
        // Pre-M5 and Default select different tile/dispatch policies. Force
        // the latter on older hosts so exact production geometry exercises
        // both supported profiles without allocating a second weight set.
        if native_profile != MetalTensorProfile::Default {
            for projection in &mut separate {
                projection.profile = MetalTensorProfile::Default;
            }
            grouped.profile = MetalTensorProfile::Default;
            compare(MetalTensorProfile::Default, &separate, &grouped)?;
        }
        Ok(())
    }

    #[test]
    fn qwen35_homogeneous_grouped_decode_matches_separate_at_real_geometry() -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        if !supports_metal_tensor(&device)? {
            return Ok(());
        }

        // DeltaNet QKV/gate, DeltaNet alpha/beta, and attention Q/K/V.
        compare_qwen35_single_token_groups(&device, GgmlDType::Q6K, 2560, &[8192, 4096])?;
        compare_qwen35_single_token_groups(&device, GgmlDType::Q8_0, 2560, &[32, 32])?;
        compare_qwen35_single_token_groups(&device, GgmlDType::Q6K, 2560, &[8192, 1024, 1024])
    }

    fn compare_with_candle(dtype: GgmlDType, tokens: usize, out_dim: usize) -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        if !supports_metal_tensor(&device)? {
            return Ok(());
        }

        let in_dim = 512;
        let weights = (0..out_dim * in_dim)
            .map(|index| {
                let x = index as f32;
                (x * 0.0137).sin() * 0.2 + (x * 0.0031).cos() * 0.05
            })
            .collect::<Vec<_>>();
        let weights =
            Tensor::from_vec(weights, (out_dim, in_dim), &Device::Cpu)?.to_device(&device)?;
        let packed = Arc::new(QTensor::quantize(&weights, dtype)?);
        let candle = CandleQMatMul::from_arc(Arc::clone(&packed))?;
        let tensor = MetalTensorQMatMul::try_from_qtensor(packed, &device)?
            .expect("Metal 4 tensor matmul should support this dtype");

        let input = (0..tokens * in_dim)
            .map(|index| {
                let x = index as f32;
                (x * 0.021).sin() * 0.4 - (x * 0.007).cos() * 0.1
            })
            .collect::<Vec<_>>();
        let input = Tensor::from_vec(input, (1, tokens, in_dim), &device)?;
        let expected = candle.forward(&input)?.flatten_all()?.to_vec1::<f32>()?;
        let actual = tensor.forward(&input)?.flatten_all()?.to_vec1::<f32>()?;

        let mut max_abs = 0f32;
        let mut squared_error = 0f64;
        let mut squared_reference = 0f64;
        for (expected, actual) in expected.iter().zip(&actual) {
            let error = (expected - actual).abs();
            max_abs = max_abs.max(error);
            squared_error += f64::from(error).powi(2);
            squared_reference += f64::from(*expected).powi(2);
        }
        let relative_rmse = (squared_error / squared_reference.max(f64::EPSILON)).sqrt();
        eprintln!(
            "{dtype:?} tokens={tokens} out={out_dim}: max_abs={max_abs:.6}, relative_rmse={relative_rmse:.6}"
        );
        assert!(actual.iter().all(|value| value.is_finite()));
        assert!(
            relative_rmse < 0.005,
            "{dtype:?} tensor matmul relative RMSE {relative_rmse} is too high"
        );
        Ok(())
    }

    fn compare_fused_relu_squared(tokens: usize) -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        if !supports_metal_tensor(&device)? {
            return Ok(());
        }

        let in_dim = 512;
        let out_dim = 70;
        let weights = (0..out_dim * in_dim)
            .map(|index| {
                let x = index as f32;
                (x * 0.0137).sin() * 0.2 + (x * 0.0031).cos() * 0.05
            })
            .collect::<Vec<_>>();
        let weights =
            Tensor::from_vec(weights, (out_dim, in_dim), &Device::Cpu)?.to_device(&device)?;
        let packed = Arc::new(QTensor::quantize(&weights, GgmlDType::Q5_1)?);
        let tensor = MetalTensorQMatMul::try_from_qtensor(packed, &device)?
            .expect("Metal 4 tensor matmul should support Q5_1");
        let input = (0..tokens * in_dim)
            .map(|index| {
                let x = index as f32;
                (x * 0.021).sin() * 0.4 - (x * 0.007).cos() * 0.1
            })
            .collect::<Vec<_>>();
        let input = Tensor::from_vec(input, (1, tokens, in_dim), &device)?;

        let output = tensor.forward(&input)?;
        let relu = output.relu()?;
        let expected = (&relu * &relu)?.flatten_all()?.to_vec1::<f32>()?;
        let actual = tensor
            .forward_relu_squared(&input)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let max_abs = expected
            .iter()
            .zip(&actual)
            .map(|(expected, actual)| (expected - actual).abs())
            .fold(0f32, f32::max);
        eprintln!("Q5_1 fused ReLU-squared tokens={tokens}: max_abs={max_abs:.8}");
        assert!(actual.iter().all(|value| value.is_finite()));
        assert!(max_abs < 1e-5, "fused ReLU-squared differs by {max_abs}");
        Ok(())
    }

    fn compare_grouped_q8_with_separate(tokens: usize) -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        if !supports_metal_tensor(&device)? {
            return Ok(());
        }

        let in_dim = 512;
        let out_dims = [512, 256, 32, 32];
        let mut packed = Vec::with_capacity(out_dims.len());
        let mut expected = Vec::with_capacity(out_dims.len());
        let mut row_base = 0usize;
        for out_dim in out_dims {
            let weights = (0..out_dim * in_dim)
                .map(|index| {
                    let x = (row_base * in_dim + index) as f32;
                    (x * 0.0137).sin() * 0.2 + (x * 0.0031).cos() * 0.05
                })
                .collect::<Vec<_>>();
            let weights =
                Tensor::from_vec(weights, (out_dim, in_dim), &Device::Cpu)?.to_device(&device)?;
            let tensor = Arc::new(QTensor::quantize(&weights, GgmlDType::Q8_0)?);
            packed.push(Arc::clone(&tensor));
            expected.push(CandleQMatMul::from_arc(tensor)?);
            row_base += out_dim;
        }

        let input = (0..tokens * in_dim)
            .map(|index| {
                let x = index as f32;
                (x * 0.021).sin() * 0.4 - (x * 0.007).cos() * 0.1
            })
            .collect::<Vec<_>>();
        let input = Tensor::from_vec(input, (1, tokens, in_dim), &device)?;
        let expected = expected
            .iter()
            .map(|projection| projection.forward(&input))
            .collect::<Result<Vec<_>>>()?;
        let expected_refs = expected.iter().collect::<Vec<_>>();
        let expected = Tensor::cat(&expected_refs, 2)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let grouped = MetalTensorQMatMul::try_from_qtensors(&packed, &device)?
            .expect("Metal grouped tensor matmul should support Q8_0");
        let actual = grouped
            .forward_groups(&input)?
            .expect("Metal grouped output should support an eight-token Q8_0 input");
        let actual_refs = actual.iter().collect::<Vec<_>>();
        let actual = Tensor::cat(&actual_refs, 2)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let mut squared_error = 0f64;
        let mut squared_reference = 0f64;
        for (expected, actual) in expected.iter().zip(&actual) {
            squared_error += f64::from((expected - actual).abs()).powi(2);
            squared_reference += f64::from(*expected).powi(2);
        }
        let relative_rmse = (squared_error / squared_reference.max(f64::EPSILON)).sqrt();
        eprintln!("grouped Q8_0 tokens={tokens}: relative_rmse={relative_rmse:.6}");
        assert!(actual.iter().all(|value| value.is_finite()));
        assert!(
            relative_rmse < 0.005,
            "grouped Q8_0 relative RMSE {relative_rmse} is too high"
        );
        Ok(())
    }
    #[test]
    fn metal4_q4_0_matches_candle_with_partial_tiles() -> Result<()> {
        compare_with_candle(GgmlDType::Q4_0, 8, 70)?;
        compare_with_candle(GgmlDType::Q4_0, 17, 70)?;
        compare_with_candle(GgmlDType::Q4_0, 33, 70)?;
        compare_with_candle(GgmlDType::Q4_0, 129, 70)
    }

    #[test]
    fn metal4_q5_1_matches_candle_with_partial_tiles() -> Result<()> {
        compare_with_candle(GgmlDType::Q5_1, 8, 70)?;
        compare_with_candle(GgmlDType::Q5_1, 17, 70)?;
        compare_with_candle(GgmlDType::Q5_1, 33, 70)?;
        compare_with_candle(GgmlDType::Q5_1, 129, 70)
    }

    #[test]
    fn metal4_q8_0_matches_candle_with_partial_tiles() -> Result<()> {
        compare_with_candle(GgmlDType::Q8_0, 8, Q8_KSPLIT_MIN_OUT)?;
        compare_with_candle(GgmlDType::Q8_0, 8, 70)?;
        compare_with_candle(GgmlDType::Q8_0, 17, 70)?;
        compare_with_candle(GgmlDType::Q8_0, 33, 70)?;
        compare_with_candle(GgmlDType::Q8_0, 129, 70)
    }

    #[test]
    fn metal4_grouped_q8_0_matches_separate_projections() -> Result<()> {
        compare_grouped_q8_with_separate(8)
    }

    #[test]
    fn metal4_grouped_q8_0_prefill_matches_ungrouped_and_separate() -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        if !supports_metal_tensor(&device)? {
            return Ok(());
        }
        // Mirrors Qwen3.5 DeltaNet geometry: two 64-aligned groups plus two
        // 48-row groups that straddle a 64-row tile boundary.
        let in_dim = 512;
        let out_dims = [128, 64, 48, 48];
        let mut packed = Vec::with_capacity(out_dims.len());
        let mut separate = Vec::with_capacity(out_dims.len());
        let mut row_base = 0usize;
        for out_dim in out_dims {
            let weights = (0..out_dim * in_dim)
                .map(|index| {
                    let x = (row_base * in_dim + index) as f32;
                    (x * 0.0137).sin() * 0.2 + (x * 0.0031).cos() * 0.05
                })
                .collect::<Vec<_>>();
            let weights =
                Tensor::from_vec(weights, (out_dim, in_dim), &Device::Cpu)?.to_device(&device)?;
            let tensor = Arc::new(QTensor::quantize(&weights, GgmlDType::Q8_0)?);
            packed.push(Arc::clone(&tensor));
            separate.push(CandleQMatMul::from_arc(tensor)?);
            row_base += out_dim;
        }
        let grouped = MetalTensorQMatMul::try_from_qtensors(&packed, &device)?
            .expect("Metal grouped tensor matmul should support Q8_0");
        for tokens in [5usize, 17, 64, 129, 257] {
            let input = (0..tokens * in_dim)
                .map(|index| {
                    let x = index as f32;
                    (x * 0.021).sin() * 0.4 - (x * 0.007).cos() * 0.1
                })
                .collect::<Vec<_>>();
            let input = Tensor::from_vec(input, (1, tokens, in_dim), &device)?;
            let ungrouped = grouped.forward(&input)?.flatten_all()?.to_vec1::<f32>()?;
            let actual_parts = grouped
                .forward_prefill_groups(&input)?
                .expect("grouped Q8_0 prefill should be active on M5");
            assert_eq!(actual_parts.len(), out_dims.len());
            let mut max_diff_ungrouped = 0f32;
            let actual_refs = actual_parts.iter().collect::<Vec<_>>();
            let actual = Tensor::cat(&actual_refs, 2)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            for (u, a) in ungrouped.iter().zip(&actual) {
                max_diff_ungrouped = max_diff_ungrouped.max((u - a).abs());
            }
            assert!(
                max_diff_ungrouped <= 1e-6,
                "grouped Q8_0 prefill diverged from ungrouped at tokens={tokens}: max_diff={max_diff_ungrouped}"
            );
            let expected = separate
                .iter()
                .map(|p| p.forward(&input))
                .collect::<Result<Vec<_>>>()?;
            let expected_refs = expected.iter().collect::<Vec<_>>();
            let expected = Tensor::cat(&expected_refs, 2)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let mut squared_error = 0f64;
            let mut squared_reference = 0f64;
            for (e, a) in expected.iter().zip(&actual) {
                squared_error += f64::from((e - a).abs()).powi(2);
                squared_reference += f64::from(*e).powi(2);
            }
            let relative_rmse = (squared_error / squared_reference.max(f64::EPSILON)).sqrt();
            assert!(
                relative_rmse < 0.005,
                "grouped Q8_0 prefill tokens={tokens} relative RMSE {relative_rmse} is too high"
            );
        }
        Ok(())
    }

    #[test]
    fn metal4_q4k_matches_candle_with_partial_tiles() -> Result<()> {
        compare_with_candle(GgmlDType::Q4K, 3, Q4K_VERIFY_MIN_OUT)?;
        compare_with_candle(GgmlDType::Q4K, 5, Q4K_VERIFY_MIN_OUT)?;
        compare_with_candle(GgmlDType::Q4K, 8, Q4K_VERIFY_MIN_OUT)?;
        compare_with_candle(GgmlDType::Q4K, 7, 70)?;
        compare_with_candle(GgmlDType::Q4K, 8, 70)?;
        compare_with_candle(GgmlDType::Q4K, 16, 70)?;
        compare_with_candle(GgmlDType::Q4K, 17, 70)?;
        compare_with_candle(GgmlDType::Q4K, 32, 70)?;
        compare_with_candle(GgmlDType::Q4K, 33, 70)?;
        compare_with_candle(GgmlDType::Q4K, 64, 70)?;
        compare_with_candle(GgmlDType::Q4K, 129, 70)
    }

    #[test]
    fn metal4_q5k_matches_candle_with_partial_tiles() -> Result<()> {
        compare_with_candle(GgmlDType::Q5K, 8, 70)?;
        compare_with_candle(GgmlDType::Q5K, 17, 70)?;
        compare_with_candle(GgmlDType::Q5K, 33, 70)?;
        compare_with_candle(GgmlDType::Q5K, 129, 70)
    }

    #[test]
    fn metal4_q6k_matches_candle_with_partial_tiles() -> Result<()> {
        compare_with_candle(GgmlDType::Q6K, 8, Q6_KSPLIT_MIN_OUT)?;
        compare_with_candle(GgmlDType::Q6K, 8, 70)?;
        compare_with_candle(GgmlDType::Q6K, 17, 70)?;
        compare_with_candle(GgmlDType::Q6K, 33, 70)?;
        compare_with_candle(GgmlDType::Q6K, 129, 70)
    }

    #[test]
    fn metal4_q5_1_fused_relu_squared_matches_unfused() -> Result<()> {
        compare_fused_relu_squared(1)?;
        compare_fused_relu_squared(8)?;
        compare_fused_relu_squared(17)?;
        compare_fused_relu_squared(33)?;
        compare_fused_relu_squared(129)
    }

    #[test]
    fn raw_buffer_legacy_paths_match_candle() -> Result<()> {
        compare_with_candle(GgmlDType::Q4_0, 1, 70)?;
        compare_with_candle(GgmlDType::Q5_1, 1, 70)?;
        compare_with_candle(GgmlDType::Q8_0, MIN_TENSOR_TOKENS - 1, 70)?;
        compare_with_candle(GgmlDType::Q4K, 1, 70)?;
        compare_with_candle(GgmlDType::Q6K, MIN_TENSOR_TOKENS - 1, 70)
    }

    #[test]
    fn fused_q4k_swiglu_decode_matches_separate_at_partial_and_aligned_widths() -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        if !supports_metal_tensor(&device)? {
            return Ok(());
        }
        let in_dim = 512usize;
        for intermediate_dim in [70usize, 128] {
            let make_qt = |seed: usize| -> Result<Arc<QTensor>> {
                let data = (0..intermediate_dim * in_dim)
                    .map(|i| (((i + seed * 37) as f32) * 0.013).sin() * 0.35)
                    .collect::<Vec<_>>();
                let tensor = Tensor::from_vec(data, (intermediate_dim, in_dim), &Device::Cpu)?;
                Ok(Arc::new(QTensor::quantize_onto(
                    &tensor,
                    GgmlDType::Q4K,
                    &device,
                )?))
            };
            let gate_qt = make_qt(1)?;
            let up_qt = make_qt(2)?;
            let gate_ref = candle_core::quantized::QMatMul::from_arc(Arc::clone(&gate_qt))?;
            let up_ref = candle_core::quantized::QMatMul::from_arc(Arc::clone(&up_qt))?;
            let grouped = MetalTensorQMatMul::try_from_qtensors(&[gate_qt, up_qt], &device)?
                .expect("Q4_K grouped projection supported");
            let input = Tensor::from_vec(
                (0..in_dim)
                    .map(|i| (i as f32 * 0.019).cos() * 0.5)
                    .collect::<Vec<_>>(),
                (1, 1, in_dim),
                &device,
            )?;
            let g = gate_ref.forward(&input)?;
            let u = up_ref.forward(&input)?;
            let expected = (candle_nn::ops::silu(&g)? * u)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let actual = grouped
                .forward_swiglu(&input)?
                .expect("fused Q4_K SwiGLU should dispatch")
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(actual.len(), expected.len());
            let max_diff = actual
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "Q4_K fused SwiGLU drifted for width={intermediate_dim}: max_diff={max_diff}"
            );
        }
        Ok(())
    }

    #[test]
    fn fused_q4k_prefill_swiglu_half_matches_separate_with_down_proj() -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        if !supports_metal_tensor(&device)?
            || metal_tensor_profile(&device)? != MetalTensorProfile::Default
        {
            return Ok(());
        }
        let in_dim = 512usize;
        let out_dim = 128usize;
        for intermediate_dim in [70usize, 128] {
            let make_qt =
                |rows: usize, cols: usize, seed: usize, dtype: GgmlDType| -> Result<Arc<QTensor>> {
                    let data = (0..rows * cols)
                        .map(|i| (((i + seed * 37) as f32) * 0.013).sin() * 0.25)
                        .collect::<Vec<_>>();
                    let tensor = Tensor::from_vec(data, (rows, cols), &Device::Cpu)?;
                    Ok(Arc::new(QTensor::quantize_onto(&tensor, dtype, &device)?))
                };
            let gate_qt = make_qt(intermediate_dim, in_dim, 1, GgmlDType::Q4K)?;
            let up_qt = make_qt(intermediate_dim, in_dim, 2, GgmlDType::Q4K)?;
            let grouped = MetalTensorQMatMul::try_from_qtensors(&[gate_qt, up_qt], &device)?
                .expect("Q4_K grouped projection supported");
            for tokens in [33usize, 64, 129, 256, 257] {
                let input = Tensor::from_vec(
                    (0..tokens * in_dim)
                        .map(|i| (i as f32 * 0.017).cos() * 0.4)
                        .collect::<Vec<_>>(),
                    (1, tokens, in_dim),
                    &device,
                )?;
                let gate_up = grouped.forward(&input)?;
                let expected_f32 = crate::architectures::indexed_moe_metal::fused_swiglu(&gate_up)?;
                let expected_f16 = expected_f32
                    .to_dtype(DType::F16)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let actual_f16 = grouped
                    .forward_swiglu_half(&input)?
                    .expect("fused prefill Q4_K SwiGLU-half should dispatch");
                assert_eq!(actual_f16.dtype(), DType::F16);
                let actual = actual_f16
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let max_diff = actual
                    .iter()
                    .zip(&expected_f16)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 5e-3,
                    "prefill Q4_K SwiGLU-half drifted (width={intermediate_dim}, tokens={tokens}): max_diff={max_diff}"
                );
                if intermediate_dim == 128 {
                    for down_dtype in [GgmlDType::Q4K, GgmlDType::Q6K] {
                        let down_qt = make_qt(out_dim, 256, 3, down_dtype)?;
                        let down = MetalTensorQMatMul::try_from_qtensor(down_qt, &device)?
                            .expect("down projection supported");
                        let wide_in = Tensor::from_vec(
                            (0..tokens * 256)
                                .map(|i| (i as f32 * 0.011).sin() * 0.3)
                                .collect::<Vec<_>>(),
                            (1, tokens, 256),
                            &device,
                        )?;
                        let expected_down =
                            down.forward(&wide_in)?.flatten_all()?.to_vec1::<f32>()?;
                        let actual_down = down
                            .forward_half_input(&wide_in.to_dtype(DType::F16)?)?
                            .expect("half-input down_proj should dispatch")
                            .flatten_all()?
                            .to_vec1::<f32>()?;
                        let down_diff = actual_down
                            .iter()
                            .zip(&expected_down)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            down_diff < 1e-4,
                            "half-input down_proj {down_dtype:?} tokens={tokens} drifted: {down_diff}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn fused_q4k_geglu_decode_and_prefill_half_match_reference() -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        if !supports_metal_tensor(&device)? {
            return Ok(());
        }
        let in_dim = 512usize;
        for intermediate_dim in [70usize, 128] {
            let make_qt = |seed: usize| -> Result<Arc<QTensor>> {
                let data = (0..intermediate_dim * in_dim)
                    .map(|i| (((i + seed * 37) as f32) * 0.013).sin() * 0.35)
                    .collect::<Vec<_>>();
                let tensor = Tensor::from_vec(data, (intermediate_dim, in_dim), &Device::Cpu)?;
                Ok(Arc::new(QTensor::quantize_onto(
                    &tensor,
                    GgmlDType::Q4K,
                    &device,
                )?))
            };
            let gate_qt = make_qt(1)?;
            let up_qt = make_qt(2)?;
            let gate_ref = candle_core::quantized::QMatMul::from_arc(Arc::clone(&gate_qt))?;
            let up_ref = candle_core::quantized::QMatMul::from_arc(Arc::clone(&up_qt))?;
            let grouped = MetalTensorQMatMul::try_from_qtensors(&[gate_qt, up_qt], &device)?
                .expect("Q4_K grouped projection supported");

            // Decode M=1
            let input_1 = Tensor::from_vec(
                (0..in_dim)
                    .map(|i| (i as f32 * 0.019).cos() * 0.5)
                    .collect::<Vec<_>>(),
                (1, 1, in_dim),
                &device,
            )?;
            let g = gate_ref.forward(&input_1)?;
            let u = up_ref.forward(&input_1)?;
            let expected = (candle_core::Module::forward(&candle_nn::Activation::NewGelu, &g)?
                * u)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let actual = grouped
                .forward_geglu(&input_1)?
                .expect("fused Q4_K GeGLU decode should dispatch")
                .flatten_all()?
                .to_vec1::<f32>()?;
            let max_diff = actual
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "Q4_K fused GeGLU decode drifted for width={intermediate_dim}: max_diff={max_diff}"
            );

            // Prefill half output (M >= 32)
            if metal_tensor_profile(&device)? == MetalTensorProfile::Default {
                for tokens in [33usize, 129] {
                    let input = Tensor::from_vec(
                        (0..tokens * in_dim)
                            .map(|i| (i as f32 * 0.017).cos() * 0.4)
                            .collect::<Vec<_>>(),
                        (1, tokens, in_dim),
                        &device,
                    )?;
                    let gate_up = grouped.forward(&input)?;
                    let expected_f16 =
                        crate::architectures::indexed_moe_metal::fused_geglu(&gate_up)?
                            .to_dtype(DType::F16)?
                            .to_dtype(DType::F32)?
                            .flatten_all()?
                            .to_vec1::<f32>()?;
                    let actual_f16 = grouped
                        .forward_geglu_half(&input)?
                        .expect("fused prefill Q4_K GeGLU-half should dispatch");
                    assert_eq!(actual_f16.dtype(), DType::F16);
                    let actual = actual_f16
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    let max_diff = actual
                        .iter()
                        .zip(&expected_f16)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_diff < 5e-3,
                        "prefill Q4_K GeGLU-half drifted (width={intermediate_dim}, tokens={tokens}): max_diff={max_diff}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn q5k_pair_k64_half_matches_qmatmul() -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        if !supports_metal_tensor(&device)?
            || metal_tensor_profile(&device)? != MetalTensorProfile::Default
        {
            return Ok(());
        }
        let in_dim = 512usize;
        for out_dim in [70usize, 128] {
            let weights_f32 = Tensor::from_vec(
                (0..out_dim * in_dim)
                    .map(|i| (i as f32 * 0.017).sin() * 0.3)
                    .collect::<Vec<_>>(),
                (out_dim, in_dim),
                &Device::Cpu,
            )?;
            let qt = Arc::new(QTensor::quantize_onto(
                &weights_f32,
                GgmlDType::Q5K,
                &device,
            )?);
            let reference = candle_core::quantized::QMatMul::from_arc(Arc::clone(&qt))?;
            let matmul = MetalTensorQMatMul::try_from_qtensor(qt, &device)?
                .expect("Q5_K Metal tensor matmul supported");
            for tokens in [33usize, 64, 129] {
                let input = Tensor::from_vec(
                    (0..tokens * in_dim)
                        .map(|i| (i as f32 * 0.013).cos() * 0.4)
                        .collect::<Vec<_>>(),
                    (1, tokens, in_dim),
                    &device,
                )?;
                let expected = reference.forward(&input)?.flatten_all()?.to_vec1::<f32>()?;
                let actual = matmul.forward(&input)?.flatten_all()?.to_vec1::<f32>()?;
                let max_diff = actual
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 5e-3,
                    "Q5_K k64_half drifted (out={out_dim}, tokens={tokens}): max_diff={max_diff}"
                );
                let actual_half = matmul
                    .forward_half_input(&input.to_dtype(DType::F16)?)?
                    .expect("Q5_K half-input should dispatch")
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let half_diff = actual_half
                    .iter()
                    .zip(&actual)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    half_diff < 1e-5,
                    "Q5_K forward_half_input differed from forward: {half_diff}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn ksplit_batched_decode_q4k_q5k_q6k_matches_candle() -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        if !supports_metal_tensor(&device)?
            || metal_tensor_profile(&device)? != MetalTensorProfile::Default
        {
            return Ok(());
        }
        let in_dim = 512usize;
        let out_dim = 95usize;
        for dtype in [GgmlDType::Q4K, GgmlDType::Q5K, GgmlDType::Q6K] {
            let weights_f32 = Tensor::from_vec(
                (0..out_dim * in_dim)
                    .map(|i| (i as f32 * 0.015).sin() * 0.3)
                    .collect::<Vec<_>>(),
                (out_dim, in_dim),
                &Device::Cpu,
            )?;
            let qt = Arc::new(QTensor::quantize_onto(&weights_f32, dtype, &device)?);
            let reference = candle_core::quantized::QMatMul::from_arc(Arc::clone(&qt))?;
            let matmul = MetalTensorQMatMul::try_from_qtensor(qt, &device)?
                .expect("Metal tensor matmul supported");
            for tokens in [1usize, 2, 3, 4, 5, 8] {
                let input = Tensor::from_vec(
                    (0..tokens * in_dim)
                        .map(|i| (i as f32 * 0.021).cos() * 0.4)
                        .collect::<Vec<_>>(),
                    (1, tokens, in_dim),
                    &device,
                )?;
                let expected = reference.forward(&input)?.flatten_all()?.to_vec1::<f32>()?;
                let actual = matmul.forward(&input)?.flatten_all()?.to_vec1::<f32>()?;
                let max_diff = actual
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 5e-3,
                    "batched {dtype:?} tokens={tokens} drifted: max_diff={max_diff}"
                );
            }
        }
        // Fused Q4_K GeGLU batched decode for tokens = 2, 3, 4, 8.
        let gate_f32 = Tensor::from_vec(
            (0..out_dim * in_dim)
                .map(|i| (i as f32 * 0.019).sin() * 0.3)
                .collect::<Vec<_>>(),
            (out_dim, in_dim),
            &Device::Cpu,
        )?;
        let up_f32 = Tensor::from_vec(
            (0..out_dim * in_dim)
                .map(|i| (i as f32 * 0.023).cos() * 0.3)
                .collect::<Vec<_>>(),
            (out_dim, in_dim),
            &Device::Cpu,
        )?;
        let gate_qt = Arc::new(QTensor::quantize_onto(&gate_f32, GgmlDType::Q4K, &device)?);
        let up_qt = Arc::new(QTensor::quantize_onto(&up_f32, GgmlDType::Q4K, &device)?);
        let gate_deq = gate_qt.dequantize(&device)?;
        let up_deq = up_qt.dequantize(&device)?;
        let grouped = MetalTensorQMatMul::try_from_qtensors(&[gate_qt, up_qt], &device)?
            .expect("grouped Q4K matmul");
        for tokens in [2usize, 3, 4, 8] {
            let input = Tensor::from_vec(
                (0..tokens * in_dim)
                    .map(|i| (i as f32 * 0.071).sin() * 0.4)
                    .collect::<Vec<_>>(),
                (1, tokens, in_dim),
                &device,
            )?;
            let flat_in = input.squeeze(0)?;
            let gate_exp = flat_in.matmul(&gate_deq.t()?)?;
            let up_exp = flat_in.matmul(&up_deq.t()?)?;
            let expected_f32 = (gate_exp.gelu()? * up_exp)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let actual = grouped
                .forward_geglu(&input)?
                .expect("batched Q4K GeGLU should dispatch")
                .flatten_all()?
                .to_vec1::<f32>()?;
            let max_diff_f32 = actual
                .iter()
                .zip(&expected_f32)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let f32_tol = if tokens == 2 { 1e-3 } else { 2e-2 };
            assert!(
                max_diff_f32 < f32_tol,
                "batched Q4K GeGLU tokens={tokens} drifted vs f32: max_diff={max_diff_f32}"
            );
            if tokens >= 3 {
                let gate_up = grouped.forward(&input)?;
                let expected_ksplit =
                    crate::architectures::indexed_moe_metal::fused_geglu(&gate_up)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                let max_diff_ks = actual
                    .iter()
                    .zip(&expected_ksplit)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff_ks < 1e-4,
                    "batched Q4K GeGLU tokens={tokens} drifted vs unfused ksplit: max_diff={max_diff_ks}"
                );
            }
        }
        Ok(())
    }
}
