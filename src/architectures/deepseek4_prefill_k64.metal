// High-throughput Apple10 / Metal 4 K=64 double-buffered prefill kernels for
// DeepSeek V4.1 (Q8_0 dense/grouped/pair-SwiGLU and Q2_K multi-bucket routed MoE).
// Reads device half activations directly via metal_tensor (zero activation SMEM),
// overlaps weight dequantization with matmul2d(tile_m, 64, 64) across two 8 KiB
// threadgroup buffers (16 KiB total, 1 barrier per K=64), and unrolls full
// QK_K=256 Q2_K blocks so scales/d/dmin/qs are loaded once per 256 K values.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

struct dinf_k64_block_q8_0 {
    half d;
    int8_t qs[32];
};

struct dinf_k64_block_q2_K {
    uint8_t scales[16];
    uint8_t qs[64];
    half d;
    half dmin;
};

struct dinf_k64_dense_args {
    uint k_dim;
    uint out_dim;
    uint tokens;
    uint row_bytes;
    uint out_stride;
    uint groups;
};

struct dinf_k64_gather_args {
    uint total_routes;
    uint k_dim;
};

struct dinf_k64_grouped_cast_args {
    uint tokens;
    uint groups;
    uint k4;
};

struct dinf_k64_expert_ptr {
    device const uchar *w;
};

struct dinf_k64_expert_tile {
    uint expert;
    uint base;
    uint valid;
    uint pad;
};

struct dinf_k64_moe_args {
    uint k_dim;
    uint out_dim;
    uint row_bytes;
    uint num_tiles;
};

static inline float dinf_k64_bf16(float x) {
    return float(bfloat(x));
}

static inline float dinf_k64_swiglu(float g, float u) {
    const float gc = g > 10.0f ? 10.0f : g;
    const float uc = clamp(u, -10.0f, 10.0f);
    return (gc / (1.0f + exp(-gc))) * uc;
}

static inline float dinf_k64_swiglu_bf16(float g, float u) {
    const float gb = dinf_k64_bf16(g);
    const float ub = dinf_k64_bf16(u);
    return dinf_k64_bf16(dinf_k64_swiglu(gb, ub));
}

// -----------------------------------------------------------------------------
// Activation cast / transpose-cast / sorted-gather helpers (F32 -> device half)
// -----------------------------------------------------------------------------

kernel void dinf_k64_cast_f32_f16(
    device const float4 *src [[buffer(0)]],
    device half4 *dst [[buffer(1)]],
    constant uint &count4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid < count4) {
        dst[gid] = half4(src[gid]);
    }
}

// [tokens, groups, k] F32 -> [groups, tokens, k] F16 so each group is contiguous.
kernel void dinf_k64_transpose_cast_grouped_f32_f16(
    device const float4 *src [[buffer(0)]],
    device half4 *dst [[buffer(1)]],
    constant dinf_k64_grouped_cast_args &p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) {
    const uint c = gid.x;
    const uint t = gid.y;
    const uint g = gid.z;
    if (c >= p.k4 || t >= p.tokens || g >= p.groups) {
        return;
    }
    const ulong src_idx = (ulong(t) * p.groups + g) * p.k4 + c;
    const ulong dst_idx = (ulong(g) * p.tokens + t) * p.k4 + c;
    dst[dst_idx] = half4(src[src_idx]);
}

// Gather input[rows[r], :] (F32) -> dst[r, :] (F16), 8 values per thread.
kernel void dinf_k64_gather_f32_f16(
    device const float *src [[buffer(0)]],
    device const uint *rows [[buffer(1)]],
    device half *dst [[buffer(2)]],
    constant dinf_k64_gather_args &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x * 8u;
    const uint r = gid.y;
    if (r >= p.total_routes || col >= p.k_dim) {
        return;
    }
    const uint src_row = rows[r];
    device const float *sp = src + ulong(src_row) * p.k_dim + col;
    device half *dp = dst + ulong(r) * p.k_dim + col;
    *(device packed_half4 *)(dp) = half4(*(device const packed_float4 *)(sp));
    *(device packed_half4 *)(dp + 4) = half4(*(device const packed_float4 *)(sp + 4));
}

// -----------------------------------------------------------------------------
// Q8_0 K=64 double-buffered dense / grouped projection
// OUT_MODE: 0 = F32, 1 = BF16-rounded F32, 2 = BF16-rounded F16
// -----------------------------------------------------------------------------

static inline void dinf_k64_q8_unpack_block(
    device const dinf_k64_block_q8_0 *blk,
    threadgroup half4 *dst_h4) {
    const half4 d = half4(blk->d);
    device const ushort *qs = (device const ushort *)blk->qs;
    #pragma unroll
    for (short c = 0; c < 4; ++c) {
        const ushort4 w = *(device const packed_ushort4 *)(qs + 4 * c);
        dst_h4[2 * c + 0] = half4(as_type<char4>(w.xy)) * d;
        dst_h4[2 * c + 1] = half4(as_type<char4>(w.zw)) * d;
    }
}

template <int TILE_M, int OUT_MODE, typename OutScalar>
kernel void dinf_k64_q8_dense(
    device const uchar *weights [[buffer(0)]],
    device half *input [[buffer(1)]],
    device OutScalar *output [[buffer(2)]],
    constant dinf_k64_dense_args &a [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TILE_N = 64;
    constexpr int TILE_K = 64;
    threadgroup half shared[2 * TILE_N * TILE_K];

    const uint g = group.z;
    const int token_start = int(group.x) * TILE_M;
    const int row_start = int(group.y) * TILE_N;
    if (g >= a.groups || token_start >= int(a.tokens) || row_start >= int(a.out_dim)) {
        return;
    }

    device half *g_input = input + ulong(g) * ulong(a.tokens) * ulong(a.k_dim);
    device const uchar *g_weights = weights + ulong(g) * ulong(a.out_dim) * ulong(a.row_bytes);

    auto weight_tile0 = tensor(shared, dextents<int32_t, 2>(TILE_K, TILE_N));
    auto weight_tile1 = tensor(shared + TILE_N * TILE_K, dextents<int32_t, 2>(TILE_K, TILE_N));
    auto input_tensor = tensor(
        g_input,
        dextents<int32_t, 2>(int(a.k_dim), int(a.tokens)),
        array<int, 2>({1, int(a.k_dim)}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, TILE_N, TILE_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> matmul;
    auto acc = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor), decltype(weight_tile0), float>();
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        acc[i] = 0.0f;
    }

    const int row = int(tid >> 1u);
    const int sub = int(tid & 1u);
    const bool valid_row = (row_start + row) < int(a.out_dim);
    device const dinf_k64_block_q8_0 *row_ptr = (device const dinf_k64_block_q8_0 *)(
        g_weights + ulong(a.row_bytes) * ulong(valid_row ? (row_start + row) : 0));
    threadgroup half4 *dst0 = (threadgroup half4 *)(shared + row * TILE_K + sub * 32);
    threadgroup half4 *dst1 = (threadgroup half4 *)(shared + (TILE_N + row) * TILE_K + sub * 32);

    if (!valid_row) {
        #pragma unroll
        for (short c = 0; c < 8; ++c) {
            dst0[c] = half4(0.h);
            dst1[c] = half4(0.h);
        }
    }

    const int num_steps = int(a.k_dim) / TILE_K;
    if (num_steps > 0) {
        if (valid_row) {
            dinf_k64_q8_unpack_block(row_ptr + sub, dst0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int step = 0; step < num_steps; ++step) {
            auto in_slice = input_tensor.slice(step * TILE_K, token_start);
            if ((step & 1) == 0) {
                matmul.run(in_slice, weight_tile0, acc);
                if (step + 1 < num_steps) {
                    if (valid_row) {
                        dinf_k64_q8_unpack_block(row_ptr + (step + 1) * 2 + sub, dst1);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                matmul.run(in_slice, weight_tile1, acc);
                if (step + 1 < num_steps) {
                    if (valid_row) {
                        dinf_k64_q8_unpack_block(row_ptr + (step + 1) * 2 + sub, dst0);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    auto out_tensor = tensor(
        output + ulong(g) * ulong(a.out_dim),
        dextents<int32_t, 2>(int(a.out_dim), int(a.tokens)),
        array<int, 2>({1, int(a.out_stride)}));
    if constexpr (OUT_MODE == 0) {
        acc.store(out_tensor.slice(row_start, token_start));
    } else if constexpr (OUT_MODE == 1) {
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            acc[i] = float(bfloat(acc[i]));
        }
        acc.store(out_tensor.slice(row_start, token_start));
    } else {
        auto out_h = matmul.template get_destination_cooperative_tensor<
            decltype(input_tensor), decltype(weight_tile0), half>();
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            out_h[i] = half(float(bfloat(acc[i])));
        }
        out_h.store(out_tensor.slice(row_start, token_start));
    }
}

typedef decltype(dinf_k64_q8_dense<64, 0, float>) dinf_k64_q8_dense_f32_fn;
typedef decltype(dinf_k64_q8_dense<64, 2, half>) dinf_k64_q8_dense_f16_fn;

template [[host_name("dinf_k64_q8_dense_m16")]] kernel dinf_k64_q8_dense_f32_fn
    dinf_k64_q8_dense<16, 0, float>;
template [[host_name("dinf_k64_q8_dense_m32")]] kernel dinf_k64_q8_dense_f32_fn
    dinf_k64_q8_dense<32, 0, float>;
template [[host_name("dinf_k64_q8_dense_m64")]] kernel dinf_k64_q8_dense_f32_fn
    dinf_k64_q8_dense<64, 0, float>;

template [[host_name("dinf_k64_q8_dense_bf16_m16")]] kernel dinf_k64_q8_dense_f32_fn
    dinf_k64_q8_dense<16, 1, float>;
template [[host_name("dinf_k64_q8_dense_bf16_m32")]] kernel dinf_k64_q8_dense_f32_fn
    dinf_k64_q8_dense<32, 1, float>;
template [[host_name("dinf_k64_q8_dense_bf16_m64")]] kernel dinf_k64_q8_dense_f32_fn
    dinf_k64_q8_dense<64, 1, float>;

template [[host_name("dinf_k64_q8_dense_bf16_f16out_m16")]] kernel dinf_k64_q8_dense_f16_fn
    dinf_k64_q8_dense<16, 2, half>;
template [[host_name("dinf_k64_q8_dense_bf16_f16out_m32")]] kernel dinf_k64_q8_dense_f16_fn
    dinf_k64_q8_dense<32, 2, half>;
template [[host_name("dinf_k64_q8_dense_bf16_f16out_m64")]] kernel dinf_k64_q8_dense_f16_fn
    dinf_k64_q8_dense<64, 2, half>;

// 128x64 Q8_0 dense/grouped tile (2 runs of 64 tokens sharing one 64x64
// double-buffered weight tile): halves weight reads, dequant ALU, and barriers.
template <int OUT_MODE, typename OutScalar>
kernel void dinf_k64_q8_dense_m128(
    device const uchar *weights [[buffer(0)]],
    device half *input [[buffer(1)]],
    device OutScalar *output [[buffer(2)]],
    constant dinf_k64_dense_args &a [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TILE_N = 64;
    constexpr int TILE_K = 64;
    threadgroup half shared[2 * TILE_N * TILE_K];

    const uint g = group.z;
    const int token_start = int(group.x) * 128;
    const int row_start = int(group.y) * TILE_N;
    if (g >= a.groups || token_start >= int(a.tokens) || row_start >= int(a.out_dim)) {
        return;
    }
    const bool has_hi = (token_start + 64) < int(a.tokens);

    device half *g_input = input + ulong(g) * ulong(a.tokens) * ulong(a.k_dim);
    device const uchar *g_weights = weights + ulong(g) * ulong(a.out_dim) * ulong(a.row_bytes);

    auto weight_tile0 = tensor(shared, dextents<int32_t, 2>(TILE_K, TILE_N));
    auto weight_tile1 = tensor(shared + TILE_N * TILE_K, dextents<int32_t, 2>(TILE_K, TILE_N));
    auto input_tensor = tensor(
        g_input,
        dextents<int32_t, 2>(int(a.k_dim), int(a.tokens)),
        array<int, 2>({1, int(a.k_dim)}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            64, TILE_N, TILE_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> matmul;
    auto acc0 = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor), decltype(weight_tile0), float>();
    auto acc1 = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor), decltype(weight_tile0), float>();
    #pragma unroll
    for (ushort i = 0; i < acc0.get_capacity(); ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
    }

    const int row = int(tid >> 1u);
    const int sub = int(tid & 1u);
    const bool valid_row = (row_start + row) < int(a.out_dim);
    device const dinf_k64_block_q8_0 *row_ptr = (device const dinf_k64_block_q8_0 *)(
        g_weights + ulong(a.row_bytes) * ulong(valid_row ? (row_start + row) : 0));
    threadgroup half4 *dst0 = (threadgroup half4 *)(shared + row * TILE_K + sub * 32);
    threadgroup half4 *dst1 = (threadgroup half4 *)(shared + (TILE_N + row) * TILE_K + sub * 32);

    if (!valid_row) {
        #pragma unroll
        for (short c = 0; c < 8; ++c) {
            dst0[c] = half4(0.h);
            dst1[c] = half4(0.h);
        }
    }

    const int num_steps = int(a.k_dim) / TILE_K;
    if (num_steps > 0) {
        if (valid_row) {
            dinf_k64_q8_unpack_block(row_ptr + sub, dst0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int step = 0; step < num_steps; ++step) {
            const int koff = step * TILE_K;
            auto s0 = input_tensor.slice(koff, token_start);
            if ((step & 1) == 0) {
                matmul.run(s0, weight_tile0, acc0);
                if (has_hi) {
                    auto s1 = input_tensor.slice(koff, token_start + 64);
                    matmul.run(s1, weight_tile0, acc1);
                }
                if (step + 1 < num_steps) {
                    if (valid_row) {
                        dinf_k64_q8_unpack_block(row_ptr + (step + 1) * 2 + sub, dst1);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                matmul.run(s0, weight_tile1, acc0);
                if (has_hi) {
                    auto s1 = input_tensor.slice(koff, token_start + 64);
                    matmul.run(s1, weight_tile1, acc1);
                }
                if (step + 1 < num_steps) {
                    if (valid_row) {
                        dinf_k64_q8_unpack_block(row_ptr + (step + 1) * 2 + sub, dst0);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    auto out_tensor = tensor(
        output + ulong(g) * ulong(a.out_dim),
        dextents<int32_t, 2>(int(a.out_dim), int(a.tokens)),
        array<int, 2>({1, int(a.out_stride)}));
    if constexpr (OUT_MODE == 0) {
        acc0.store(out_tensor.slice(row_start, token_start));
        if (has_hi) acc1.store(out_tensor.slice(row_start, token_start + 64));
    } else if constexpr (OUT_MODE == 1) {
        #pragma unroll
        for (ushort i = 0; i < acc0.get_capacity(); ++i) {
            acc0[i] = float(bfloat(acc0[i]));
        }
        acc0.store(out_tensor.slice(row_start, token_start));
        if (has_hi) {
            #pragma unroll
            for (ushort i = 0; i < acc1.get_capacity(); ++i) {
                acc1[i] = float(bfloat(acc1[i]));
            }
            acc1.store(out_tensor.slice(row_start, token_start + 64));
        }
    } else {
        auto out_h = matmul.template get_destination_cooperative_tensor<
            decltype(input_tensor), decltype(weight_tile0), half>();
        #pragma unroll
        for (ushort i = 0; i < acc0.get_capacity(); ++i) {
            out_h[i] = half(float(bfloat(acc0[i])));
        }
        out_h.store(out_tensor.slice(row_start, token_start));
        if (has_hi) {
            #pragma unroll
            for (ushort i = 0; i < acc1.get_capacity(); ++i) {
                out_h[i] = half(float(bfloat(acc1[i])));
            }
            out_h.store(out_tensor.slice(row_start, token_start + 64));
        }
    }
}

template [[host_name("dinf_k64_q8_dense_m128")]] kernel dinf_k64_q8_dense_f32_fn
    dinf_k64_q8_dense_m128<0, float>;
template [[host_name("dinf_k64_q8_dense_bf16_m128")]] kernel dinf_k64_q8_dense_f32_fn
    dinf_k64_q8_dense_m128<1, float>;
template [[host_name("dinf_k64_q8_dense_bf16_f16out_m128")]] kernel dinf_k64_q8_dense_f16_fn
    dinf_k64_q8_dense_m128<2, half>;

// -----------------------------------------------------------------------------
// Paired Q8_0 [gate; up] + BF16 clamped SwiGLU (32 gate + 32 up stacked -> 64x64)
// -----------------------------------------------------------------------------

template <int TILE_M, bool HALF_OUT, typename OutScalar>
kernel void dinf_k64_q8_pair_swiglu_bf16(
    device const uchar *w_gate [[buffer(0)]],
    device half *input [[buffer(1)]],
    device OutScalar *output [[buffer(2)]],
    device const uchar *w_up [[buffer(3)]],
    constant dinf_k64_dense_args &a [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TILE_N = 32;
    constexpr int MAT_N = 64;
    constexpr int TILE_K = 64;
    threadgroup half shared[2 * MAT_N * TILE_K]; // 16 KiB

    const int token_start = int(group.x) * TILE_M;
    const int row_start = int(group.y) * TILE_N;
    if (token_start >= int(a.tokens) || row_start >= int(a.out_dim)) {
        return;
    }

    auto weight_tile0 = tensor(shared, dextents<int32_t, 2>(TILE_K, MAT_N));
    auto weight_tile1 = tensor(shared + MAT_N * TILE_K, dextents<int32_t, 2>(TILE_K, MAT_N));
    auto input_tensor = tensor(
        input,
        dextents<int32_t, 2>(int(a.k_dim), int(a.tokens)),
        array<int, 2>({1, int(a.k_dim)}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            TILE_M, MAT_N, TILE_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> matmul;
    auto acc = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor), decltype(weight_tile0), float>();
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        acc[i] = 0.0f;
    }

    const int is_up = int(tid >> 6u);
    const int local_row = int((tid & 63u) >> 1u);
    const int sub = int(tid & 1u);
    const bool valid_row = (row_start + local_row) < int(a.out_dim);
    device const uchar *w_base = is_up ? w_up : w_gate;
    device const dinf_k64_block_q8_0 *row_ptr = (device const dinf_k64_block_q8_0 *)(
        w_base + ulong(a.row_bytes) * ulong(valid_row ? (row_start + local_row) : 0));
    const int shared_row = is_up * TILE_N + local_row;
    threadgroup half4 *dst0 = (threadgroup half4 *)(shared + shared_row * TILE_K + sub * 32);
    threadgroup half4 *dst1 = (threadgroup half4 *)(shared + (MAT_N + shared_row) * TILE_K + sub * 32);

    if (!valid_row) {
        #pragma unroll
        for (short c = 0; c < 8; ++c) {
            dst0[c] = half4(0.h);
            dst1[c] = half4(0.h);
        }
    }

    const int num_steps = int(a.k_dim) / TILE_K;
    if (num_steps > 0) {
        if (valid_row) {
            dinf_k64_q8_unpack_block(row_ptr + sub, dst0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int step = 0; step < num_steps; ++step) {
            auto in_slice = input_tensor.slice(step * TILE_K, token_start);
            if ((step & 1) == 0) {
                matmul.run(in_slice, weight_tile0, acc);
                if (step + 1 < num_steps) {
                    if (valid_row) {
                        dinf_k64_q8_unpack_block(row_ptr + (step + 1) * 2 + sub, dst1);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                matmul.run(in_slice, weight_tile1, acc);
                if (step + 1 < num_steps) {
                    if (valid_row) {
                        dinf_k64_q8_unpack_block(row_ptr + (step + 1) * 2 + sub, dst0);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    // Reuse 16 KiB shared memory (4096 floats = 64 x 64) for SwiGLU epilogue.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *s_out = (threadgroup float *)shared;
    auto s_tensor = tensor(s_out, dextents<int32_t, 2>(MAT_N, TILE_M));
    acc.store(s_tensor);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int valid_m = min(TILE_M, int(a.tokens) - token_start);
    const int valid_n = min(TILE_N, int(a.out_dim) - row_start);
    if (valid_n == TILE_N && (a.out_dim & 3u) == 0u) {
        const int total_vec = valid_m * (TILE_N / 4);
        for (int idx = int(tid); idx < total_vec; idx += 128) {
            const int t_local = idx >> 3;
            const int r = (idx & 7) << 2;
            const float4 gv = *(threadgroup const float4 *)(s_out + t_local * MAT_N + r);
            const float4 uv = *(threadgroup const float4 *)(s_out + t_local * MAT_N + TILE_N + r);
            const float4 ov = float4(
                dinf_k64_swiglu_bf16(gv.x, uv.x),
                dinf_k64_swiglu_bf16(gv.y, uv.y),
                dinf_k64_swiglu_bf16(gv.z, uv.z),
                dinf_k64_swiglu_bf16(gv.w, uv.w));
            device OutScalar *dp = output + ulong(token_start + t_local) * a.out_dim + row_start + r;
            if constexpr (HALF_OUT) {
                *(device half4 *)dp = half4(ov);
            } else {
                *(device float4 *)dp = ov;
            }
        }
    } else {
        const int total_el = valid_m * TILE_N;
        for (int idx = int(tid); idx < total_el; idx += 128) {
            const int t_local = idx >> 5;
            const int r = idx & 31;
            if (r >= valid_n) continue;
            const float g = s_out[t_local * MAT_N + r];
            const float u = s_out[t_local * MAT_N + TILE_N + r];
            output[ulong(token_start + t_local) * a.out_dim + row_start + r] =
                OutScalar(dinf_k64_swiglu_bf16(g, u));
        }
    }
}

typedef decltype(dinf_k64_q8_pair_swiglu_bf16<64, false, float>) dinf_k64_q8_pair_f32_fn;
typedef decltype(dinf_k64_q8_pair_swiglu_bf16<64, true, half>) dinf_k64_q8_pair_f16_fn;

template [[host_name("dinf_k64_q8_pair_swiglu_bf16_m16")]] kernel dinf_k64_q8_pair_f32_fn
    dinf_k64_q8_pair_swiglu_bf16<16, false, float>;
template [[host_name("dinf_k64_q8_pair_swiglu_bf16_m32")]] kernel dinf_k64_q8_pair_f32_fn
    dinf_k64_q8_pair_swiglu_bf16<32, false, float>;
template [[host_name("dinf_k64_q8_pair_swiglu_bf16_m64")]] kernel dinf_k64_q8_pair_f32_fn
    dinf_k64_q8_pair_swiglu_bf16<64, false, float>;

template [[host_name("dinf_k64_q8_pair_swiglu_bf16_f16out_m16")]] kernel dinf_k64_q8_pair_f16_fn
    dinf_k64_q8_pair_swiglu_bf16<16, true, half>;
template [[host_name("dinf_k64_q8_pair_swiglu_bf16_f16out_m32")]] kernel dinf_k64_q8_pair_f16_fn
    dinf_k64_q8_pair_swiglu_bf16<32, true, half>;
template [[host_name("dinf_k64_q8_pair_swiglu_bf16_f16out_m64")]] kernel dinf_k64_q8_pair_f16_fn
    dinf_k64_q8_pair_swiglu_bf16<64, true, half>;

template <bool HALF_OUT, typename OutScalar>
kernel void dinf_k64_q8_pair_swiglu_bf16_m128(
    device const uchar *w_gate [[buffer(0)]],
    device half *input [[buffer(1)]],
    device OutScalar *output [[buffer(2)]],
    device const uchar *w_up [[buffer(3)]],
    constant dinf_k64_dense_args &a [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int TILE_N = 32;
    constexpr int MAT_N = 64;
    constexpr int TILE_K = 64;
    threadgroup half shared[2 * MAT_N * TILE_K]; // 16 KiB

    const int token_start = int(group.x) * 128;
    const int row_start = int(group.y) * TILE_N;
    if (token_start >= int(a.tokens) || row_start >= int(a.out_dim)) {
        return;
    }
    const bool has_hi = (token_start + 64) < int(a.tokens);

    auto weight_tile0 = tensor(shared, dextents<int32_t, 2>(TILE_K, MAT_N));
    auto weight_tile1 = tensor(shared + MAT_N * TILE_K, dextents<int32_t, 2>(TILE_K, MAT_N));
    auto input_tensor = tensor(
        input,
        dextents<int32_t, 2>(int(a.k_dim), int(a.tokens)),
        array<int, 2>({1, int(a.k_dim)}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            64, MAT_N, TILE_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> matmul;
    auto acc0 = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor), decltype(weight_tile0), float>();
    auto acc1 = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor), decltype(weight_tile0), float>();
    #pragma unroll
    for (ushort i = 0; i < acc0.get_capacity(); ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
    }

    const int is_up = int(tid >> 6u);
    const int local_row = int((tid & 63u) >> 1u);
    const int sub = int(tid & 1u);
    const bool valid_row = (row_start + local_row) < int(a.out_dim);
    device const uchar *w_base = is_up ? w_up : w_gate;
    device const dinf_k64_block_q8_0 *row_ptr = (device const dinf_k64_block_q8_0 *)(
        w_base + ulong(a.row_bytes) * ulong(valid_row ? (row_start + local_row) : 0));
    const int shared_row = is_up * TILE_N + local_row;
    threadgroup half4 *dst0 = (threadgroup half4 *)(shared + shared_row * TILE_K + sub * 32);
    threadgroup half4 *dst1 = (threadgroup half4 *)(shared + (MAT_N + shared_row) * TILE_K + sub * 32);

    if (!valid_row) {
        #pragma unroll
        for (short c = 0; c < 8; ++c) {
            dst0[c] = half4(0.h);
            dst1[c] = half4(0.h);
        }
    }

    const int num_steps = int(a.k_dim) / TILE_K;
    if (num_steps > 0) {
        if (valid_row) {
            dinf_k64_q8_unpack_block(row_ptr + sub, dst0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int step = 0; step < num_steps; ++step) {
            const int koff = step * TILE_K;
            auto s0 = input_tensor.slice(koff, token_start);
            if ((step & 1) == 0) {
                matmul.run(s0, weight_tile0, acc0);
                if (has_hi) {
                    auto s1 = input_tensor.slice(koff, token_start + 64);
                    matmul.run(s1, weight_tile0, acc1);
                }
                if (step + 1 < num_steps) {
                    if (valid_row) {
                        dinf_k64_q8_unpack_block(row_ptr + (step + 1) * 2 + sub, dst1);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                matmul.run(s0, weight_tile1, acc0);
                if (has_hi) {
                    auto s1 = input_tensor.slice(koff, token_start + 64);
                    matmul.run(s1, weight_tile1, acc1);
                }
                if (step + 1 < num_steps) {
                    if (valid_row) {
                        dinf_k64_q8_unpack_block(row_ptr + (step + 1) * 2 + sub, dst0);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    threadgroup float *s_out = (threadgroup float *)shared;
    auto s_tensor = tensor(s_out, dextents<int32_t, 2>(MAT_N, 64));
    const int valid_n = min(TILE_N, int(a.out_dim) - row_start);
    for (int run = 0; run < (has_hi ? 2 : 1); ++run) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (run == 0) acc0.store(s_tensor); else acc1.store(s_tensor);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int t_base = token_start + run * 64;
        const int valid_m = min(64, int(a.tokens) - t_base);
        if (valid_n == TILE_N && (a.out_dim & 3u) == 0u) {
            const int total_vec = valid_m * (TILE_N / 4);
            for (int idx = int(tid); idx < total_vec; idx += 128) {
                const int t_local = idx >> 3;
                const int r = (idx & 7) << 2;
                const float4 gv = *(threadgroup const float4 *)(s_out + t_local * MAT_N + r);
                const float4 uv = *(threadgroup const float4 *)(s_out + t_local * MAT_N + TILE_N + r);
                const float4 ov = float4(
                    dinf_k64_swiglu_bf16(gv.x, uv.x),
                    dinf_k64_swiglu_bf16(gv.y, uv.y),
                    dinf_k64_swiglu_bf16(gv.z, uv.z),
                    dinf_k64_swiglu_bf16(gv.w, uv.w));
                device OutScalar *dp = output + ulong(t_base + t_local) * a.out_dim + row_start + r;
                if (HALF_OUT) {
                    *(device half4 *)dp = half4(ov);
                } else {
                    *(device float4 *)dp = ov;
                }
            }
        } else {
            const int total_el = valid_m * TILE_N;
            for (int idx = int(tid); idx < total_el; idx += 128) {
                const int t_local = idx >> 5;
                const int r = idx & 31;
                if (r >= valid_n) continue;
                const float g = s_out[t_local * MAT_N + r];
                const float u = s_out[t_local * MAT_N + TILE_N + r];
                output[ulong(t_base + t_local) * a.out_dim + row_start + r] =
                    OutScalar(dinf_k64_swiglu_bf16(g, u));
            }
        }
    }
}

template [[host_name("dinf_k64_q8_pair_swiglu_bf16_m128")]] kernel dinf_k64_q8_pair_f32_fn
    dinf_k64_q8_pair_swiglu_bf16_m128<false, float>;
template [[host_name("dinf_k64_q8_pair_swiglu_bf16_f16out_m128")]] kernel dinf_k64_q8_pair_f16_fn
    dinf_k64_q8_pair_swiglu_bf16_m128<true, half>;

// -----------------------------------------------------------------------------
// Q2_K K=64 double-buffered super-block (QK_K=256) unpacker
// Loads scales(16B), dm(4B), and qs(16B per half128 per thread) ONCE per block.
// -----------------------------------------------------------------------------

static inline void dinf_k64_q2k_unpack_pair16(
    uint4 qw,
    uint shift_a,
    uint shift_b,
    uint sc_word,
    int sub,
    float d,
    float dmin,
    threadgroup half4 *dst_row_h4) {
    const uint sc_shift = uint(sub) * 8u;
    const uint sc_a = (sc_word >> sc_shift) & 0xffu;
    const uint sc_b = (sc_word >> (sc_shift + 16u)) & 0xffu;
    const half4 vdl_a = half4(d * float(sc_a & 0x0Fu));
    const half4 vml_a = half4(-(dmin * float(sc_a >> 4u)));
    const half4 vdl_b = half4(d * float(sc_b & 0x0Fu));
    const half4 vml_b = half4(-(dmin * float(sc_b >> 4u)));

    const uint4 qa = (qw >> shift_a) & uint4(0x03030303u);
    const uint4 qb = (qw >> shift_b) & uint4(0x03030303u);

    threadgroup half4 *da = dst_row_h4 + sub * 4;
    threadgroup half4 *db = dst_row_h4 + 8 + sub * 4;
    da[0] = fma(half4(as_type<uchar4>(qa.x)), vdl_a, vml_a);
    da[1] = fma(half4(as_type<uchar4>(qa.y)), vdl_a, vml_a);
    da[2] = fma(half4(as_type<uchar4>(qa.z)), vdl_a, vml_a);
    da[3] = fma(half4(as_type<uchar4>(qa.w)), vdl_a, vml_a);
    db[0] = fma(half4(as_type<uchar4>(qb.x)), vdl_b, vml_b);
    db[1] = fma(half4(as_type<uchar4>(qb.y)), vdl_b, vml_b);
    db[2] = fma(half4(as_type<uchar4>(qb.z)), vdl_b, vml_b);
    db[3] = fma(half4(as_type<uchar4>(qb.w)), vdl_b, vml_b);
}

// -----------------------------------------------------------------------------
// Q2_K multi-bucket sorted routed-expert DOWN projection
// Buckets:
//   b16  : 1 x 16        (count 5..=16)
//   b32  : 1 x 32        (count 17..=32)
//   b96  : 1 x 64 + 1x32 (count 33..=96)
//   b192 : 3 x 64        (count 97..=192)
// Separate templates per run count guarantee zero phantom cooperative tensor
// register reservations on Apple10.
// -----------------------------------------------------------------------------

#define DINF_Q2K_DOWN_PROLOGUE(SUB_M, TAIL_M) \
    constexpr int TILE_N = 64; \
    constexpr int TILE_K = 64; \
    threadgroup half shared[2 * TILE_N * TILE_K]; \
    if (group.x >= a.num_tiles) return; \
    const dinf_k64_expert_tile tile = tiles[group.x]; \
    const int row_start = int(group.y) * TILE_N; \
    if (tile.valid == 0u || row_start >= int(a.out_dim)) return; \
    auto weight_tile0 = tensor(shared, dextents<int32_t, 2>(TILE_K, TILE_N)); \
    auto weight_tile1 = tensor(shared + TILE_N * TILE_K, dextents<int32_t, 2>(TILE_K, TILE_N)); \
    auto input_tensor = tensor( \
        input + ulong(tile.base) * a.k_dim, \
        dextents<int32_t, 2>(int(a.k_dim), int(tile.valid)), \
        array<int, 2>({1, int(a.k_dim)})); \
    mpp::tensor_ops::matmul2d< \
        mpp::tensor_ops::matmul2d_descriptor( \
            SUB_M, TILE_N, TILE_K, false, true, false, \
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), \
        execution_simdgroups<4>> matmul; \
    const int row = int(tid >> 1u); \
    const int sub = int(tid & 1u); \
    const bool valid_row = (row_start + row) < int(a.out_dim); \
    device const uchar *w_base = ptrs[tile.expert].w; \
    device const dinf_k64_block_q2_K *row_ptr = (device const dinf_k64_block_q2_K *)( \
        w_base + ulong(a.row_bytes) * ulong(valid_row ? (row_start + row) : 0)); \
    threadgroup half4 *tile_row0 = (threadgroup half4 *)(shared + row * TILE_K); \
    threadgroup half4 *tile_row1 = (threadgroup half4 *)(shared + (TILE_N + row) * TILE_K); \
    if (!valid_row) { \
        for (short i = 0; i < 4; ++i) { \
            tile_row0[sub * 4 + i] = half4(0.h); \
            tile_row0[8 + sub * 4 + i] = half4(0.h); \
            tile_row1[sub * 4 + i] = half4(0.h); \
            tile_row1[8 + sub * 4 + i] = half4(0.h); \
        } \
    }

#define DINF_Q2K_KLOOP(RUN_STEP) \
    const int num_blocks = int(a.k_dim) / 256; \
    if (num_blocks > 0) { \
        uint4 sc_all = uint4(0u); \
        uint4 qw = uint4(0u); \
        float d = 0.0f, dmin = 0.0f; \
        if (valid_row) { \
            sc_all = *(device const packed_uint4 *)(row_ptr->scales); \
            const half2 dm = *(device const packed_half2 *)(&row_ptr->d); \
            d = float(dm.x); \
            dmin = float(dm.y); \
            qw = *(device const packed_uint4 *)(row_ptr->qs + sub * 16); \
            dinf_k64_q2k_unpack_pair16(qw, 0u, 2u, sc_all.x, sub, d, dmin, tile_row0); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (int blk = 0; blk < num_blocks; ++blk) { \
            device const dinf_k64_block_q2_K *block = row_ptr + blk; \
            const int kb = blk * 256; \
            RUN_STEP(kb + 0, weight_tile0); \
            if (valid_row) { \
                dinf_k64_q2k_unpack_pair16(qw, 4u, 6u, sc_all.y, sub, d, dmin, tile_row1); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            RUN_STEP(kb + 64, weight_tile1); \
            if (valid_row) { \
                qw = *(device const packed_uint4 *)(block->qs + 32 + sub * 16); \
                dinf_k64_q2k_unpack_pair16(qw, 0u, 2u, sc_all.z, sub, d, dmin, tile_row0); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            RUN_STEP(kb + 128, weight_tile0); \
            if (valid_row) { \
                dinf_k64_q2k_unpack_pair16(qw, 4u, 6u, sc_all.w, sub, d, dmin, tile_row1); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            RUN_STEP(kb + 192, weight_tile1); \
            if (blk + 1 < num_blocks) { \
                device const dinf_k64_block_q2_K *next_blk = row_ptr + (blk + 1); \
                if (valid_row) { \
                    sc_all = *(device const packed_uint4 *)(next_blk->scales); \
                    const half2 dm = *(device const packed_half2 *)(&next_blk->d); \
                    d = float(dm.x); \
                    dmin = float(dm.y); \
                    qw = *(device const packed_uint4 *)(next_blk->qs + sub * 16); \
                    dinf_k64_q2k_unpack_pair16(qw, 0u, 2u, sc_all.x, sub, d, dmin, tile_row0); \
                } \
                threadgroup_barrier(mem_flags::mem_threadgroup); \
            } \
        } \
    }

template <int SUB_M, bool OUT_BF16, typename OutScalar>
kernel void dinf_k64_q2k_down_1run(
    device const dinf_k64_expert_ptr *ptrs [[buffer(0)]],
    device half *input [[buffer(1)]],
    device OutScalar *output [[buffer(2)]],
    device const dinf_k64_expert_tile *tiles [[buffer(3)]],
    constant dinf_k64_moe_args &a [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    DINF_Q2K_DOWN_PROLOGUE(SUB_M, 0)
    auto acc0 = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor), decltype(weight_tile0), float>();
    #pragma unroll
    for (ushort i = 0; i < acc0.get_capacity(); ++i) acc0[i] = 0.0f;

    #define RUN_1(KOFF, WT) { auto _s0 = input_tensor.slice((KOFF), 0); matmul.run(_s0, (WT), acc0); }
    DINF_Q2K_KLOOP(RUN_1)
    #undef RUN_1

    auto out_tensor = tensor(
        output + ulong(tile.base) * a.out_dim,
        dextents<int32_t, 2>(int(a.out_dim), int(tile.valid)),
        array<int, 2>({1, int(a.out_dim)}));
    if constexpr (OUT_BF16) {
        auto out_bf = matmul.template get_destination_cooperative_tensor<
            decltype(input_tensor), decltype(weight_tile0), bfloat>();
        #pragma unroll
        for (ushort i = 0; i < acc0.get_capacity(); ++i) out_bf[i] = bfloat(acc0[i]);
        out_bf.store(out_tensor.slice(row_start, 0));
    } else {
        acc0.store(out_tensor.slice(row_start, 0));
    }
}

template <bool OUT_BF16, typename OutScalar>
kernel void dinf_k64_q2k_down_b96_impl(
    device const dinf_k64_expert_ptr *ptrs [[buffer(0)]],
    device half *input [[buffer(1)]],
    device OutScalar *output [[buffer(2)]],
    device const dinf_k64_expert_tile *tiles [[buffer(3)]],
    constant dinf_k64_moe_args &a [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    DINF_Q2K_DOWN_PROLOGUE(64, 32)
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            32, TILE_N, TILE_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> matmul_tail;
    auto acc0 = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor), decltype(weight_tile0), float>();
    auto acc_t = matmul_tail.template get_destination_cooperative_tensor<
        decltype(input_tensor), decltype(weight_tile0), float>();
    #pragma unroll
    for (ushort i = 0; i < acc0.get_capacity(); ++i) acc0[i] = 0.0f;
    #pragma unroll
    for (ushort i = 0; i < acc_t.get_capacity(); ++i) acc_t[i] = 0.0f;

    #define RUN_B96(KOFF, WT) \
        { auto _s0 = input_tensor.slice((KOFF), 0); matmul.run(_s0, (WT), acc0); } \
        if (int(tile.valid) > 64) { auto _st = input_tensor.slice((KOFF), 64); matmul_tail.run(_st, (WT), acc_t); }
    DINF_Q2K_KLOOP(RUN_B96)
    #undef RUN_B96

    auto out_tensor = tensor(
        output + ulong(tile.base) * a.out_dim,
        dextents<int32_t, 2>(int(a.out_dim), int(tile.valid)),
        array<int, 2>({1, int(a.out_dim)}));
    if constexpr (OUT_BF16) {
        auto out_bf = matmul.template get_destination_cooperative_tensor<
            decltype(input_tensor), decltype(weight_tile0), bfloat>();
        #pragma unroll
        for (ushort i = 0; i < acc0.get_capacity(); ++i) out_bf[i] = bfloat(acc0[i]);
        out_bf.store(out_tensor.slice(row_start, 0));
        if (int(tile.valid) > 64) {
            auto out_bf_t = matmul_tail.template get_destination_cooperative_tensor<
                decltype(input_tensor), decltype(weight_tile0), bfloat>();
            #pragma unroll
            for (ushort i = 0; i < acc_t.get_capacity(); ++i) out_bf_t[i] = bfloat(acc_t[i]);
            out_bf_t.store(out_tensor.slice(row_start, 64));
        }
    } else {
        acc0.store(out_tensor.slice(row_start, 0));
        if (int(tile.valid) > 64) acc_t.store(out_tensor.slice(row_start, 64));
    }
}

template <bool OUT_BF16, typename OutScalar>
kernel void dinf_k64_q2k_down_b192_impl(
    device const dinf_k64_expert_ptr *ptrs [[buffer(0)]],
    device half *input [[buffer(1)]],
    device OutScalar *output [[buffer(2)]],
    device const dinf_k64_expert_tile *tiles [[buffer(3)]],
    constant dinf_k64_moe_args &a [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    DINF_Q2K_DOWN_PROLOGUE(64, 0)
    auto acc0 = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor), decltype(weight_tile0), float>();
    auto acc1 = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor), decltype(weight_tile0), float>();
    auto acc2 = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor), decltype(weight_tile0), float>();
    #pragma unroll
    for (ushort i = 0; i < acc0.get_capacity(); ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
        acc2[i] = 0.0f;
    }

    #define RUN_B192(KOFF, WT) \
        { auto _s0 = input_tensor.slice((KOFF), 0); matmul.run(_s0, (WT), acc0); } \
        if (int(tile.valid) > 64) { auto _s1 = input_tensor.slice((KOFF), 64); matmul.run(_s1, (WT), acc1); } \
        if (int(tile.valid) > 128) { auto _s2 = input_tensor.slice((KOFF), 128); matmul.run(_s2, (WT), acc2); }
    DINF_Q2K_KLOOP(RUN_B192)
    #undef RUN_B192

    auto out_tensor = tensor(
        output + ulong(tile.base) * a.out_dim,
        dextents<int32_t, 2>(int(a.out_dim), int(tile.valid)),
        array<int, 2>({1, int(a.out_dim)}));
    if constexpr (OUT_BF16) {
        auto out_bf = matmul.template get_destination_cooperative_tensor<
            decltype(input_tensor), decltype(weight_tile0), bfloat>();
        #pragma unroll
        for (ushort i = 0; i < acc0.get_capacity(); ++i) out_bf[i] = bfloat(acc0[i]);
        out_bf.store(out_tensor.slice(row_start, 0));
        if (int(tile.valid) > 64) {
            #pragma unroll
            for (ushort i = 0; i < acc1.get_capacity(); ++i) out_bf[i] = bfloat(acc1[i]);
            out_bf.store(out_tensor.slice(row_start, 64));
        }
        if (int(tile.valid) > 128) {
            #pragma unroll
            for (ushort i = 0; i < acc2.get_capacity(); ++i) out_bf[i] = bfloat(acc2[i]);
            out_bf.store(out_tensor.slice(row_start, 128));
        }
    } else {
        acc0.store(out_tensor.slice(row_start, 0));
        if (int(tile.valid) > 64) acc1.store(out_tensor.slice(row_start, 64));
        if (int(tile.valid) > 128) acc2.store(out_tensor.slice(row_start, 128));
    }
}

template <bool OUT_BF16, typename OutScalar>
kernel void dinf_k64_q2k_down_b128_impl(
    device const dinf_k64_expert_ptr *ptrs [[buffer(0)]],
    device half *input [[buffer(1)]],
    device OutScalar *output [[buffer(2)]],
    device const dinf_k64_expert_tile *tiles [[buffer(3)]],
    constant dinf_k64_moe_args &a [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    DINF_Q2K_DOWN_PROLOGUE(64, 0)
    auto acc0 = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor), decltype(weight_tile0), float>();
    auto acc1 = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor), decltype(weight_tile0), float>();
    #pragma unroll
    for (ushort i = 0; i < acc0.get_capacity(); ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
    }

    #define RUN_B128(KOFF, WT) \
        { auto _s0 = input_tensor.slice((KOFF), 0); matmul.run(_s0, (WT), acc0); } \
        if (int(tile.valid) > 64) { auto _s1 = input_tensor.slice((KOFF), 64); matmul.run(_s1, (WT), acc1); }
    DINF_Q2K_KLOOP(RUN_B128)
    #undef RUN_B128

    auto out_tensor = tensor(
        output + ulong(tile.base) * a.out_dim,
        dextents<int32_t, 2>(int(a.out_dim), int(tile.valid)),
        array<int, 2>({1, int(a.out_dim)}));
    if constexpr (OUT_BF16) {
        auto out_bf = matmul.template get_destination_cooperative_tensor<
            decltype(input_tensor), decltype(weight_tile0), bfloat>();
        #pragma unroll
        for (ushort i = 0; i < acc0.get_capacity(); ++i) out_bf[i] = bfloat(acc0[i]);
        out_bf.store(out_tensor.slice(row_start, 0));
        if (int(tile.valid) > 64) {
            #pragma unroll
            for (ushort i = 0; i < acc1.get_capacity(); ++i) out_bf[i] = bfloat(acc1[i]);
            out_bf.store(out_tensor.slice(row_start, 64));
        }
    } else {
        acc0.store(out_tensor.slice(row_start, 0));
        if (int(tile.valid) > 64) acc1.store(out_tensor.slice(row_start, 64));
    }
}

typedef decltype(dinf_k64_q2k_down_1run<16, false, float>) dinf_k64_q2k_down_f32_fn;
typedef decltype(dinf_k64_q2k_down_1run<16, true, bfloat>) dinf_k64_q2k_down_bf16_fn;

template [[host_name("dinf_k64_q2k_down_b16")]] kernel dinf_k64_q2k_down_f32_fn
    dinf_k64_q2k_down_1run<16, false, float>;
template [[host_name("dinf_k64_q2k_down_b32")]] kernel dinf_k64_q2k_down_f32_fn
    dinf_k64_q2k_down_1run<32, false, float>;
template [[host_name("dinf_k64_q2k_down_b64")]] kernel dinf_k64_q2k_down_f32_fn
    dinf_k64_q2k_down_1run<64, false, float>;
template [[host_name("dinf_k64_q2k_down_b128")]] kernel dinf_k64_q2k_down_f32_fn
    dinf_k64_q2k_down_b128_impl<false, float>;
template [[host_name("dinf_k64_q2k_down_b192")]] kernel dinf_k64_q2k_down_f32_fn
    dinf_k64_q2k_down_b192_impl<false, float>;

template [[host_name("dinf_k64_q2k_down_bf16_b16")]] kernel dinf_k64_q2k_down_bf16_fn
    dinf_k64_q2k_down_1run<16, true, bfloat>;
template [[host_name("dinf_k64_q2k_down_bf16_b32")]] kernel dinf_k64_q2k_down_bf16_fn
    dinf_k64_q2k_down_1run<32, true, bfloat>;
template [[host_name("dinf_k64_q2k_down_bf16_b64")]] kernel dinf_k64_q2k_down_bf16_fn
    dinf_k64_q2k_down_1run<64, true, bfloat>;
template [[host_name("dinf_k64_q2k_down_bf16_b128")]] kernel dinf_k64_q2k_down_bf16_fn
    dinf_k64_q2k_down_b128_impl<true, bfloat>;
template [[host_name("dinf_k64_q2k_down_bf16_b192")]] kernel dinf_k64_q2k_down_bf16_fn
    dinf_k64_q2k_down_b192_impl<true, bfloat>;

// -----------------------------------------------------------------------------
// Q2_K multi-bucket sorted routed-expert [gate; up] + clamped SwiGLU
// Stacks 32 gate rows + 32 up rows into one 64x64 weight tile per K=64 step.
// HALF_OUT: false -> float, true -> half (for direct F16 down input!)
// -----------------------------------------------------------------------------

template <bool HALF_OUT, typename OutScalar>
static inline void dinf_k64_emit_swiglu_run(
    threadgroup const float *s_out,
    device OutScalar *output,
    ulong out_row_base,
    int valid_run,
    int row_start,
    uint out_dim,
    ushort tid) {
    constexpr int TILE_N = 32;
    constexpr int MAT_N = 64;
    const int valid_n = min(TILE_N, int(out_dim) - row_start);
    if (valid_n == TILE_N && (out_dim & 3u) == 0u) {
        const int total_vec = valid_run * (TILE_N / 4);
        for (int idx = int(tid); idx < total_vec; idx += 128) {
            const int r_local = idx >> 3;
            const int col = (idx & 7) << 2;
            const float4 gv = *(threadgroup const float4 *)(s_out + r_local * MAT_N + col);
            const float4 uv = *(threadgroup const float4 *)(s_out + r_local * MAT_N + TILE_N + col);
            const float4 ov = float4(
                dinf_k64_swiglu(gv.x, uv.x),
                dinf_k64_swiglu(gv.y, uv.y),
                dinf_k64_swiglu(gv.z, uv.z),
                dinf_k64_swiglu(gv.w, uv.w));
            device OutScalar *dp = output + (out_row_base + ulong(r_local)) * out_dim + row_start + col;
            if constexpr (HALF_OUT) {
                *(device half4 *)dp = half4(ov);
            } else {
                *(device float4 *)dp = ov;
            }
        }
    } else {
        const int total_el = valid_run * TILE_N;
        for (int idx = int(tid); idx < total_el; idx += 128) {
            const int r_local = idx >> 5;
            const int col = idx & 31;
            if (col >= valid_n) continue;
            const float g = s_out[r_local * MAT_N + col];
            const float u = s_out[r_local * MAT_N + TILE_N + col];
            output[(out_row_base + ulong(r_local)) * out_dim + row_start + col] =
                OutScalar(dinf_k64_swiglu(g, u));
        }
    }
}

#define DINF_Q2K_PAIR_PROLOGUE(SUB_M) \
    constexpr int TILE_N = 32; \
    constexpr int MAT_N = 64; \
    constexpr int TILE_K = 64; \
    threadgroup half shared[2 * MAT_N * TILE_K]; \
    if (group.x >= a.num_tiles) return; \
    const dinf_k64_expert_tile tile = tiles[group.x]; \
    const int row_start = int(group.y) * TILE_N; \
    if (tile.valid == 0u || row_start >= int(a.out_dim)) return; \
    auto weight_tile0 = tensor(shared, dextents<int32_t, 2>(TILE_K, MAT_N)); \
    auto weight_tile1 = tensor(shared + MAT_N * TILE_K, dextents<int32_t, 2>(TILE_K, MAT_N)); \
    auto input_tensor = tensor( \
        input + ulong(tile.base) * a.k_dim, \
        dextents<int32_t, 2>(int(a.k_dim), int(tile.valid)), \
        array<int, 2>({1, int(a.k_dim)})); \
    mpp::tensor_ops::matmul2d< \
        mpp::tensor_ops::matmul2d_descriptor( \
            SUB_M, MAT_N, TILE_K, false, true, false, \
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), \
        execution_simdgroups<4>> matmul; \
    const int is_up = int(tid >> 6u); \
    const int local_row = int((tid & 63u) >> 1u); \
    const int sub = int(tid & 1u); \
    const bool valid_row = (row_start + local_row) < int(a.out_dim); \
    device const uchar *w_base = ptrs[2u * tile.expert + uint(is_up)].w; \
    device const dinf_k64_block_q2_K *row_ptr = (device const dinf_k64_block_q2_K *)( \
        w_base + ulong(a.row_bytes) * ulong(valid_row ? (row_start + local_row) : 0)); \
    const int shared_row = is_up * TILE_N + local_row; \
    threadgroup half4 *tile_row0 = (threadgroup half4 *)(shared + shared_row * TILE_K); \
    threadgroup half4 *tile_row1 = (threadgroup half4 *)(shared + (MAT_N + shared_row) * TILE_K); \
    if (!valid_row) { \
        for (short i = 0; i < 4; ++i) { \
            tile_row0[sub * 4 + i] = half4(0.h); \
            tile_row0[8 + sub * 4 + i] = half4(0.h); \
            tile_row1[sub * 4 + i] = half4(0.h); \
            tile_row1[8 + sub * 4 + i] = half4(0.h); \
        } \
    }

template <int SUB_M, bool HALF_OUT, typename OutScalar>
kernel void dinf_k64_q2k_pair_1run(
    device const dinf_k64_expert_ptr *ptrs [[buffer(0)]],
    device half *input [[buffer(1)]],
    device OutScalar *output [[buffer(2)]],
    device const dinf_k64_expert_tile *tiles [[buffer(3)]],
    constant dinf_k64_moe_args &a [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    DINF_Q2K_PAIR_PROLOGUE(SUB_M)
    auto acc0 = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor), decltype(weight_tile0), float>();
    #pragma unroll
    for (ushort i = 0; i < acc0.get_capacity(); ++i) acc0[i] = 0.0f;

    #define RUN_P1(KOFF, WT) { auto _s0 = input_tensor.slice((KOFF), 0); matmul.run(_s0, (WT), acc0); }
    DINF_Q2K_KLOOP(RUN_P1)
    #undef RUN_P1

    threadgroup float *s_out = (threadgroup float *)shared;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto s_tensor = tensor(s_out, dextents<int32_t, 2>(MAT_N, SUB_M));
    acc0.store(s_tensor);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dinf_k64_emit_swiglu_run<HALF_OUT>(
        s_out, output, ulong(tile.base), min(int(tile.valid), SUB_M), row_start, a.out_dim, tid);
}

template <bool HALF_OUT, typename OutScalar>
kernel void dinf_k64_q2k_pair_b96_impl(
    device const dinf_k64_expert_ptr *ptrs [[buffer(0)]],
    device half *input [[buffer(1)]],
    device OutScalar *output [[buffer(2)]],
    device const dinf_k64_expert_tile *tiles [[buffer(3)]],
    constant dinf_k64_moe_args &a [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    DINF_Q2K_PAIR_PROLOGUE(64)
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            32, MAT_N, TILE_K, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> matmul_tail;
    auto acc0 = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor), decltype(weight_tile0), float>();
    auto acc_t = matmul_tail.template get_destination_cooperative_tensor<
        decltype(input_tensor), decltype(weight_tile0), float>();
    #pragma unroll
    for (ushort i = 0; i < acc0.get_capacity(); ++i) acc0[i] = 0.0f;
    #pragma unroll
    for (ushort i = 0; i < acc_t.get_capacity(); ++i) acc_t[i] = 0.0f;

    #define RUN_PB96(KOFF, WT) \
        { auto _s0 = input_tensor.slice((KOFF), 0); matmul.run(_s0, (WT), acc0); } \
        if (int(tile.valid) > 64) { auto _st = input_tensor.slice((KOFF), 64); matmul_tail.run(_st, (WT), acc_t); }
    DINF_Q2K_KLOOP(RUN_PB96)
    #undef RUN_PB96

    threadgroup float *s_out = (threadgroup float *)shared;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto s_tensor = tensor(s_out, dextents<int32_t, 2>(MAT_N, 64));
    acc0.store(s_tensor);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dinf_k64_emit_swiglu_run<HALF_OUT>(
        s_out, output, ulong(tile.base), min(int(tile.valid), 64), row_start, a.out_dim, tid);
    if (int(tile.valid) > 64) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto s_tail = tensor(s_out, dextents<int32_t, 2>(MAT_N, 32));
        acc_t.store(s_tail);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dinf_k64_emit_swiglu_run<HALF_OUT>(
            s_out, output, ulong(tile.base) + 64, min(int(tile.valid) - 64, 32), row_start, a.out_dim, tid);
    }
}

template <bool HALF_OUT, typename OutScalar>
kernel void dinf_k64_q2k_pair_b192_impl(
    device const dinf_k64_expert_ptr *ptrs [[buffer(0)]],
    device half *input [[buffer(1)]],
    device OutScalar *output [[buffer(2)]],
    device const dinf_k64_expert_tile *tiles [[buffer(3)]],
    constant dinf_k64_moe_args &a [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    DINF_Q2K_PAIR_PROLOGUE(64)
    auto acc0 = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor), decltype(weight_tile0), float>();
    auto acc1 = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor), decltype(weight_tile0), float>();
    auto acc2 = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor), decltype(weight_tile0), float>();
    #pragma unroll
    for (ushort i = 0; i < acc0.get_capacity(); ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
        acc2[i] = 0.0f;
    }

    #define RUN_PB192(KOFF, WT) \
        { auto _s0 = input_tensor.slice((KOFF), 0); matmul.run(_s0, (WT), acc0); } \
        if (int(tile.valid) > 64) { auto _s1 = input_tensor.slice((KOFF), 64); matmul.run(_s1, (WT), acc1); } \
        if (int(tile.valid) > 128) { auto _s2 = input_tensor.slice((KOFF), 128); matmul.run(_s2, (WT), acc2); }
    DINF_Q2K_KLOOP(RUN_PB192)
    #undef RUN_PB192

    threadgroup float *s_out = (threadgroup float *)shared;
    auto s_tensor = tensor(s_out, dextents<int32_t, 2>(MAT_N, 64));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    acc0.store(s_tensor);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dinf_k64_emit_swiglu_run<HALF_OUT>(
        s_out, output, ulong(tile.base), min(int(tile.valid), 64), row_start, a.out_dim, tid);
    if (int(tile.valid) > 64) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(s_tensor);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dinf_k64_emit_swiglu_run<HALF_OUT>(
            s_out, output, ulong(tile.base) + 64, min(int(tile.valid) - 64, 64), row_start, a.out_dim, tid);
    }
    if (int(tile.valid) > 128) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc2.store(s_tensor);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dinf_k64_emit_swiglu_run<HALF_OUT>(
            s_out, output, ulong(tile.base) + 128, min(int(tile.valid) - 128, 64), row_start, a.out_dim, tid);
    }
}

template <bool HALF_OUT, typename OutScalar>
kernel void dinf_k64_q2k_pair_b128_impl(
    device const dinf_k64_expert_ptr *ptrs [[buffer(0)]],
    device half *input [[buffer(1)]],
    device OutScalar *output [[buffer(2)]],
    device const dinf_k64_expert_tile *tiles [[buffer(3)]],
    constant dinf_k64_moe_args &a [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    DINF_Q2K_PAIR_PROLOGUE(64)
    auto acc0 = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor), decltype(weight_tile0), float>();
    auto acc1 = matmul.template get_destination_cooperative_tensor<
        decltype(input_tensor), decltype(weight_tile0), float>();
    #pragma unroll
    for (ushort i = 0; i < acc0.get_capacity(); ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
    }

    #define RUN_PB128(KOFF, WT) \
        { auto _s0 = input_tensor.slice((KOFF), 0); matmul.run(_s0, (WT), acc0); } \
        if (int(tile.valid) > 64) { auto _s1 = input_tensor.slice((KOFF), 64); matmul.run(_s1, (WT), acc1); }
    DINF_Q2K_KLOOP(RUN_PB128)
    #undef RUN_PB128

    threadgroup float *s_out = (threadgroup float *)shared;
    auto s_tensor = tensor(s_out, dextents<int32_t, 2>(MAT_N, 64));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    acc0.store(s_tensor);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dinf_k64_emit_swiglu_run<HALF_OUT>(
        s_out, output, ulong(tile.base), min(int(tile.valid), 64), row_start, a.out_dim, tid);
    if (int(tile.valid) > 64) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc1.store(s_tensor);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dinf_k64_emit_swiglu_run<HALF_OUT>(
            s_out, output, ulong(tile.base) + 64, min(int(tile.valid) - 64, 64), row_start, a.out_dim, tid);
    }
}

typedef decltype(dinf_k64_q2k_pair_1run<16, false, float>) dinf_k64_q2k_pair_f32_fn;
typedef decltype(dinf_k64_q2k_pair_1run<16, true, half>) dinf_k64_q2k_pair_f16_fn;

template [[host_name("dinf_k64_q2k_pair_b16")]] kernel dinf_k64_q2k_pair_f32_fn
    dinf_k64_q2k_pair_1run<16, false, float>;
template [[host_name("dinf_k64_q2k_pair_b32")]] kernel dinf_k64_q2k_pair_f32_fn
    dinf_k64_q2k_pair_1run<32, false, float>;
template [[host_name("dinf_k64_q2k_pair_b64")]] kernel dinf_k64_q2k_pair_f32_fn
    dinf_k64_q2k_pair_1run<64, false, float>;
template [[host_name("dinf_k64_q2k_pair_b128")]] kernel dinf_k64_q2k_pair_f32_fn
    dinf_k64_q2k_pair_b128_impl<false, float>;
template [[host_name("dinf_k64_q2k_pair_b192")]] kernel dinf_k64_q2k_pair_f32_fn
    dinf_k64_q2k_pair_b192_impl<false, float>;

template [[host_name("dinf_k64_q2k_pair_f16out_b16")]] kernel dinf_k64_q2k_pair_f16_fn
    dinf_k64_q2k_pair_1run<16, true, half>;
template [[host_name("dinf_k64_q2k_pair_f16out_b32")]] kernel dinf_k64_q2k_pair_f16_fn
    dinf_k64_q2k_pair_1run<32, true, half>;
template [[host_name("dinf_k64_q2k_pair_f16out_b64")]] kernel dinf_k64_q2k_pair_f16_fn
    dinf_k64_q2k_pair_1run<64, true, half>;
template [[host_name("dinf_k64_q2k_pair_f16out_b128")]] kernel dinf_k64_q2k_pair_f16_fn
    dinf_k64_q2k_pair_b128_impl<true, half>;
template [[host_name("dinf_k64_q2k_pair_f16out_b192")]] kernel dinf_k64_q2k_pair_f16_fn
    dinf_k64_q2k_pair_b192_impl<true, half>;

// -----------------------------------------------------------------------------
// Fast streaming vector kernels for tiny cold experts (1 <= count <= 4).
// 8 lanes/row x 4 rows/SG x 4 SG/TG = 16 rows/TG, 100% lane efficiency for
// any K % 256 == 0, zero SMEM, zero barriers, streams each Q2_K block ONCE.
// -----------------------------------------------------------------------------

static inline float dinf_k64_q2k_hq32_dot_f16(
    float4 dl_s,
    float4 ml_s,
    float d,
    float dmin,
    uint qx,
    uint qy,
    device const half *yb) {
    const float4 ones = float4(1.0f);
    float4 p, sumy;
    {
        const float4 ya = float4(*(device const packed_half4 *)(yb + 0u));
        const float4 y_b = float4(*(device const packed_half4 *)(yb + 4u));
        sumy.x = dot(ya + y_b, ones);
        p.x = dot(ya, float4(as_type<uchar4>(qx & 0x03030303u)))
            + dot(y_b, float4(as_type<uchar4>(qy & 0x03030303u)));
    }
    {
        const float4 ya = float4(*(device const packed_half4 *)(yb + 32u));
        const float4 y_b = float4(*(device const packed_half4 *)(yb + 36u));
        sumy.y = dot(ya + y_b, ones);
        p.y = dot(ya, float4(as_type<uchar4>((qx >> 2u) & 0x03030303u)))
            + dot(y_b, float4(as_type<uchar4>((qy >> 2u) & 0x03030303u)));
    }
    {
        const float4 ya = float4(*(device const packed_half4 *)(yb + 64u));
        const float4 y_b = float4(*(device const packed_half4 *)(yb + 68u));
        sumy.z = dot(ya + y_b, ones);
        p.z = dot(ya, float4(as_type<uchar4>((qx >> 4u) & 0x03030303u)))
            + dot(y_b, float4(as_type<uchar4>((qy >> 4u) & 0x03030303u)));
    }
    {
        const float4 ya = float4(*(device const packed_half4 *)(yb + 96u));
        const float4 y_b = float4(*(device const packed_half4 *)(yb + 100u));
        sumy.w = dot(ya + y_b, ones);
        p.w = dot(ya, float4(as_type<uchar4>((qx >> 6u) & 0x03030303u)))
            + dot(y_b, float4(as_type<uchar4>((qy >> 6u) & 0x03030303u)));
    }
    return fma(d, dot(dl_s, p), -dmin * dot(ml_s, sumy));
}

template <typename OutScalar>
kernel void dinf_k64_q2k_down_tiny(
    device const dinf_k64_expert_ptr *ptrs [[buffer(0)]],
    device const half *input [[buffer(1)]],
    device OutScalar *output [[buffer(2)]],
    device const dinf_k64_expert_tile *tiles [[buffer(3)]],
    constant dinf_k64_moe_args &a [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    if (group.y >= a.num_tiles) return;
    const dinf_k64_expert_tile tile = tiles[group.y];
    const uint sub_row = uint(lane) >> 3u;
    const uint iq = uint(lane) & 7u;
    const uint row = (group.x * 4u + uint(sg)) * 4u + sub_row;
    if (tile.valid == 0u || row >= a.out_dim) return;

    device const dinf_k64_block_q2_K *wrow = (device const dinf_k64_block_q2_K *)(
        ptrs[tile.expert].w + ulong(row) * a.row_bytes);
    const uint half128 = iq >> 2u;
    const uint is_odd16 = (iq >> 1u) & 1u;
    const uint lo_hi8 = iq & 1u;
    const uint q_off = 32u * half128 + 16u * is_odd16 + 8u * lo_hi8;
    const uint y_sub = half128 * 128u + is_odd16 * 16u + lo_hi8 * 8u;
    const uint nb = a.k_dim / 256u;
    const uint count = tile.valid; // 1..=4

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint ibl = 0u; ibl < nb; ++ibl) {
        device const dinf_k64_block_q2_K *xr = wrow + ibl;
        const uint2 sc8 = *(device const packed_uint2 *)(xr->scales + 8u * half128);
        const uint2 qv = *(device const packed_uint2 *)(xr->qs + q_off);
        const half2 dm = *(device const packed_half2 *)(&xr->d);
        const uchar4 sl = as_type<uchar4>(sc8.x);
        const uchar4 sh = as_type<uchar4>(sc8.y);
        const uchar4 sc4 = is_odd16
            ? uchar4(sl.y, sl.w, sh.y, sh.w)
            : uchar4(sl.x, sl.z, sh.x, sh.z);
        const float4 dl_s = float4(sc4 & uchar4(0x0Fu));
        const float4 ml_s = float4(sc4 >> uchar4(4u));
        const float d = float(dm.x);
        const float dmin = float(dm.y);
        const ulong blk_y = ulong(ibl) * 256u + y_sub;
        for (uint c = 0u; c < count; ++c) {
            device const half *yb = input + ulong(tile.base + c) * a.k_dim + blk_y;
            acc[c] += dinf_k64_q2k_hq32_dot_f16(dl_s, ml_s, d, dmin, qv.x, qv.y, yb);
        }
    }
    for (uint c = 0u; c < count; ++c) {
        float v = acc[c];
        v += simd_shuffle_xor(v, 4u);
        v += simd_shuffle_xor(v, 2u);
        v += simd_shuffle_xor(v, 1u);
        if (iq == 0u) {
            output[ulong(tile.base + c) * a.out_dim + row] = OutScalar(v);
        }
    }
}

template <typename OutScalar>
kernel void dinf_k64_q2k_pair_tiny(
    device const dinf_k64_expert_ptr *ptrs [[buffer(0)]],
    device const half *input [[buffer(1)]],
    device OutScalar *output [[buffer(2)]],
    device const dinf_k64_expert_tile *tiles [[buffer(3)]],
    constant dinf_k64_moe_args &a [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    if (group.y >= a.num_tiles) return;
    const dinf_k64_expert_tile tile = tiles[group.y];
    const uint sub_row = uint(lane) >> 3u;
    const uint iq = uint(lane) & 7u;
    const uint row = (group.x * 4u + uint(sg)) * 4u + sub_row;
    if (tile.valid == 0u || row >= a.out_dim) return;

    device const dinf_k64_block_q2_K *grow = (device const dinf_k64_block_q2_K *)(
        ptrs[2u * tile.expert].w + ulong(row) * a.row_bytes);
    device const dinf_k64_block_q2_K *urow = (device const dinf_k64_block_q2_K *)(
        ptrs[2u * tile.expert + 1u].w + ulong(row) * a.row_bytes);
    const uint half128 = iq >> 2u;
    const uint is_odd16 = (iq >> 1u) & 1u;
    const uint lo_hi8 = iq & 1u;
    const uint q_off = 32u * half128 + 16u * is_odd16 + 8u * lo_hi8;
    const uint y_sub = half128 * 128u + is_odd16 * 16u + lo_hi8 * 8u;
    const uint nb = a.k_dim / 256u;
    const uint count = tile.valid; // 1..=4

    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint ibl = 0u; ibl < nb; ++ibl) {
        device const dinf_k64_block_q2_K *xg = grow + ibl;
        device const dinf_k64_block_q2_K *xu = urow + ibl;
        const uint2 g_sc8 = *(device const packed_uint2 *)(xg->scales + 8u * half128);
        const uint2 g_qv = *(device const packed_uint2 *)(xg->qs + q_off);
        const half2 g_dm = *(device const packed_half2 *)(&xg->d);
        const uint2 u_sc8 = *(device const packed_uint2 *)(xu->scales + 8u * half128);
        const uint2 u_qv = *(device const packed_uint2 *)(xu->qs + q_off);
        const half2 u_dm = *(device const packed_half2 *)(&xu->d);

        const uchar4 g_sl = as_type<uchar4>(g_sc8.x);
        const uchar4 g_sh = as_type<uchar4>(g_sc8.y);
        const uchar4 g_sc4 = is_odd16
            ? uchar4(g_sl.y, g_sl.w, g_sh.y, g_sh.w)
            : uchar4(g_sl.x, g_sl.z, g_sh.x, g_sh.z);
        const float4 g_dl = float4(g_sc4 & uchar4(0x0Fu));
        const float4 g_ml = float4(g_sc4 >> uchar4(4u));

        const uchar4 u_sl = as_type<uchar4>(u_sc8.x);
        const uchar4 u_sh = as_type<uchar4>(u_sc8.y);
        const uchar4 u_sc4 = is_odd16
            ? uchar4(u_sl.y, u_sl.w, u_sh.y, u_sh.w)
            : uchar4(u_sl.x, u_sl.z, u_sh.x, u_sh.z);
        const float4 u_dl = float4(u_sc4 & uchar4(0x0Fu));
        const float4 u_ml = float4(u_sc4 >> uchar4(4u));

        const ulong blk_y = ulong(ibl) * 256u + y_sub;
        const float4 ones = float4(1.0f);
        for (uint c = 0u; c < count; ++c) {
            device const half *yb = input + ulong(tile.base + c) * a.k_dim + blk_y;
            float4 gp, up, sumy;
            {
                const float4 ya = float4(*(device const packed_half4 *)(yb + 0u));
                const float4 y_b = float4(*(device const packed_half4 *)(yb + 4u));
                sumy.x = dot(ya + y_b, ones);
                gp.x = dot(ya, float4(as_type<uchar4>(g_qv.x & 0x03030303u)))
                     + dot(y_b, float4(as_type<uchar4>(g_qv.y & 0x03030303u)));
                up.x = dot(ya, float4(as_type<uchar4>(u_qv.x & 0x03030303u)))
                     + dot(y_b, float4(as_type<uchar4>(u_qv.y & 0x03030303u)));
            }
            {
                const float4 ya = float4(*(device const packed_half4 *)(yb + 32u));
                const float4 y_b = float4(*(device const packed_half4 *)(yb + 36u));
                sumy.y = dot(ya + y_b, ones);
                gp.y = dot(ya, float4(as_type<uchar4>((g_qv.x >> 2u) & 0x03030303u)))
                     + dot(y_b, float4(as_type<uchar4>((g_qv.y >> 2u) & 0x03030303u)));
                up.y = dot(ya, float4(as_type<uchar4>((u_qv.x >> 2u) & 0x03030303u)))
                     + dot(y_b, float4(as_type<uchar4>((u_qv.y >> 2u) & 0x03030303u)));
            }
            {
                const float4 ya = float4(*(device const packed_half4 *)(yb + 64u));
                const float4 y_b = float4(*(device const packed_half4 *)(yb + 68u));
                sumy.z = dot(ya + y_b, ones);
                gp.z = dot(ya, float4(as_type<uchar4>((g_qv.x >> 4u) & 0x03030303u)))
                     + dot(y_b, float4(as_type<uchar4>((g_qv.y >> 4u) & 0x03030303u)));
                up.z = dot(ya, float4(as_type<uchar4>((u_qv.x >> 4u) & 0x03030303u)))
                     + dot(y_b, float4(as_type<uchar4>((u_qv.y >> 4u) & 0x03030303u)));
            }
            {
                const float4 ya = float4(*(device const packed_half4 *)(yb + 96u));
                const float4 y_b = float4(*(device const packed_half4 *)(yb + 100u));
                sumy.w = dot(ya + y_b, ones);
                gp.w = dot(ya, float4(as_type<uchar4>((g_qv.x >> 6u) & 0x03030303u)))
                     + dot(y_b, float4(as_type<uchar4>((g_qv.y >> 6u) & 0x03030303u)));
                up.w = dot(ya, float4(as_type<uchar4>((u_qv.x >> 6u) & 0x03030303u)))
                     + dot(y_b, float4(as_type<uchar4>((u_qv.y >> 6u) & 0x03030303u)));
            }
            ag[c] += fma(float(g_dm.x), dot(g_dl, gp), -float(g_dm.y) * dot(g_ml, sumy));
            au[c] += fma(float(u_dm.x), dot(u_dl, up), -float(u_dm.y) * dot(u_ml, sumy));
        }
    }
    for (uint c = 0u; c < count; ++c) {
        float vg = ag[c];
        float vu = au[c];
        vg += simd_shuffle_xor(vg, 4u);
        vg += simd_shuffle_xor(vg, 2u);
        vg += simd_shuffle_xor(vg, 1u);
        vu += simd_shuffle_xor(vu, 4u);
        vu += simd_shuffle_xor(vu, 2u);
        vu += simd_shuffle_xor(vu, 1u);
        if (iq == 0u) {
            output[ulong(tile.base + c) * a.out_dim + row] = OutScalar(dinf_k64_swiglu(vg, vu));
        }
    }
}

typedef decltype(dinf_k64_q2k_down_tiny<float>) dinf_k64_q2k_down_tiny_f32_fn;
typedef decltype(dinf_k64_q2k_down_tiny<bfloat>) dinf_k64_q2k_down_tiny_bf16_fn;
typedef decltype(dinf_k64_q2k_pair_tiny<float>) dinf_k64_q2k_pair_tiny_f32_fn;
typedef decltype(dinf_k64_q2k_pair_tiny<half>) dinf_k64_q2k_pair_tiny_f16_fn;

template [[host_name("dinf_k64_q2k_down_tiny")]] kernel dinf_k64_q2k_down_tiny_f32_fn
    dinf_k64_q2k_down_tiny<float>;
template [[host_name("dinf_k64_q2k_down_tiny_bf16")]] kernel dinf_k64_q2k_down_tiny_bf16_fn
    dinf_k64_q2k_down_tiny<bfloat>;
template [[host_name("dinf_k64_q2k_pair_tiny")]] kernel dinf_k64_q2k_pair_tiny_f32_fn
    dinf_k64_q2k_pair_tiny<float>;
template [[host_name("dinf_k64_q2k_pair_f16out_tiny")]] kernel dinf_k64_q2k_pair_tiny_f16_fn
    dinf_k64_q2k_pair_tiny<half>;
