use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, OnceLock};

use candle_core::backend::BackendStorage;
use candle_core::metal_backend::DeviceId;
use candle_core::{
    CpuStorage, CustomOp2, CustomOp3, DType, Device, Layout, MetalStorage, Result, Shape, Storage,
    Tensor,
};
use candle_metal_kernels::metal::ComputePipeline;
use objc2_metal::{MTLComputePipelineState, MTLDevice, MTLGPUFamily};

const DELTANET_MSL: &str = concat!(
    include_str!("activation.metal"),
    r#"
#include <metal_stdlib>
using namespace metal;



kernel void qwen35_deltanet_step_f32(
    device const float *state     [[buffer(0)]],
    device const float *q         [[buffer(1)]],
    device const float *k         [[buffer(2)]],
    device const float *v         [[buffer(3)]],
    device const float *beta_raw  [[buffer(4)]],
    device const float *alpha_raw [[buffer(5)]],
    device const float *a         [[buffer(6)]],
    device const float *dt_bias   [[buffer(7)]],
    device float *output          [[buffer(8)]],
    constant uint &n_heads        [[buffer(9)]],
    constant uint &key_dim        [[buffer(10)]],
    constant uint &value_dim      [[buffer(11)]],
    uint gid [[thread_position_in_grid]]) {
    const uint y_elements = n_heads * value_dim;
    if (gid >= y_elements) {
        return;
    }

    const uint head = gid / value_dim;
    const uint value = gid - head * value_dim;
    const uint qk_offset = head * key_dim;
    const uint state_offset = head * key_dim * value_dim + value;

    const float beta = 1.0f / (1.0f + exp(-beta_raw[head]));
    const float dt_input = alpha_raw[head] + dt_bias[head];
    const float dt = dinf_softplus(dt_input);
    const float decay = exp(a[head] * dt);

    float retrieved = 0.0f;
    for (uint d = 0; d < key_dim; ++d) {
        const uint state_index = state_offset + d * value_dim;
        retrieved += decay * state[state_index] * k[qk_offset + d];
    }

    const float delta = beta * (v[gid] - retrieved);
    float y = 0.0f;
    for (uint d = 0; d < key_dim; ++d) {
        const uint state_index = state_offset + d * value_dim;
        const float next =
            decay * state[state_index] + k[qk_offset + d] * delta;
        output[state_index] = next;
        y += next * q[qk_offset + d];
    }
    output[n_heads * key_dim * value_dim + gid] = y;
}

kernel void qwen35_conv_scan_f32(
    device const float *input       [[buffer(0)]],
    device const float *state       [[buffer(1)]],
    device const float *weight      [[buffer(2)]],
    device float *output            [[buffer(3)]],
    constant uint &seq_len          [[buffer(4)]],
    constant uint &conv_dim         [[buffer(5)]],
    constant uint &kernel_size      [[buffer(6)]],
    device float *state_out         [[buffer(7)]],
    uint channel [[thread_position_in_grid]]) {
    if (channel >= conv_dim) {
        return;
    }

    float history[8];
    for (uint k = 0; k < kernel_size; ++k) {
        history[k] = state[channel * kernel_size + k];
    }

    for (uint token = 0; token < seq_len; ++token) {
        for (uint k = 1; k < kernel_size; ++k) {
            history[k - 1] = history[k];
        }
        history[kernel_size - 1] = input[token * conv_dim + channel];

        float value = 0.0f;
        for (uint k = 0; k < kernel_size; ++k) {
            value += history[k] * weight[channel * kernel_size + k];
        }
        output[token * conv_dim + channel] = value / (1.0f + exp(-value));
    }

    const uint state_offset = channel * kernel_size;
    for (uint k = 0; k < kernel_size; ++k) {
        state_out[state_offset + k] = history[k];
    }
}

// Parallel 2D causal 1D convolution for prompt prefill: every (token, channel)
// is independent, replacing the O(seq_len) sequential loop per channel with
// coalesced 64-channel threadgroups and writing final conv_state on the last
// token row.
kernel void qwen35_conv_scan_2d_f32(
    device const float *input       [[buffer(0)]],
    device const float *state       [[buffer(1)]],
    device const float *weight      [[buffer(2)]],
    device float *output            [[buffer(3)]],
    constant uint &seq_len          [[buffer(4)]],
    constant uint &conv_dim         [[buffer(5)]],
    constant uint &kernel_size      [[buffer(6)]],
    device float *state_out         [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint channel = gid.x;
    const uint token = gid.y;
    if (channel >= conv_dim || token >= seq_len) {
        return;
    }
    const uint w_off = channel * kernel_size;
    const bool write_state = (token + 1 == seq_len);
    float value = 0.0f;
    for (uint k = 0; k < kernel_size; ++k) {
        const int src = int(token) + int(k) - int(kernel_size - 1);
        const float x = src < 0
            ? state[w_off + uint(int(kernel_size) + src)]
            : input[ulong(src) * ulong(conv_dim) + ulong(channel)];
        value += x * weight[w_off + k];
        if (write_state) {
            state_out[w_off + k] = x;
        }
    }
    output[ulong(token) * ulong(conv_dim) + ulong(channel)] =
        value / (1.0f + exp(-value));
}

// Coalesced 8-token-per-thread 2D causal 1D convolution specialized for kernel_size == 4.
// Reuses the 4-tap weight vector in registers across 8 tokens and streams a sliding
// 3-element register window so each token performs ~1.375 input loads instead of 4.
kernel void qwen35_conv_scan_2d_k4_f32(
    device const float *input       [[buffer(0)]],
    device const float *state       [[buffer(1)]],
    device const float *weight      [[buffer(2)]],
    device float *output            [[buffer(3)]],
    constant uint &seq_len          [[buffer(4)]],
    constant uint &conv_dim         [[buffer(5)]],
    constant uint &kernel_size      [[buffer(6)]],
    device float *state_out         [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint channel = gid.x;
    const uint t0 = gid.y * 8u;
    if (channel >= conv_dim || t0 >= seq_len) {
        return;
    }
    const uint w_off = channel * 4u;
    const float4 w = float4(*(device const packed_float4 *)(weight + w_off));

    float h0, h1, h2;
    if (t0 == 0u) {
        const float4 s = float4(*(device const packed_float4 *)(state + w_off));
        h0 = s.y;
        h1 = s.z;
        h2 = s.w;
    } else {
        const int i0 = int(t0) - 3;
        const int i1 = int(t0) - 2;
        const int i2 = int(t0) - 1;
        h0 = (i0 < 0) ? state[w_off + uint(4 + i0)]
                      : input[ulong(i0) * ulong(conv_dim) + ulong(channel)];
        h1 = (i1 < 0) ? state[w_off + uint(4 + i1)]
                      : input[ulong(i1) * ulong(conv_dim) + ulong(channel)];
        h2 = (i2 < 0) ? state[w_off + uint(4 + i2)]
                      : input[ulong(i2) * ulong(conv_dim) + ulong(channel)];
    }

    const uint t_end = min(t0 + 8u, seq_len);
    for (uint t = t0; t < t_end; ++t) {
        const ulong off = ulong(t) * ulong(conv_dim) + ulong(channel);
        const float h3 = input[off];
        const float value = ((h0 * w.x + h1 * w.y) + h2 * w.z) + h3 * w.w;
        output[off] = value / (1.0f + exp(-value));
        if (t + 1u == seq_len) {
            *(device packed_float4 *)(state_out + w_off) = packed_float4(h0, h1, h2, h3);
        }
        h0 = h1;
        h1 = h2;
        h2 = h3;
    }
}

kernel void qwen35_conv_replay_f32(
    device const float *initial_state [[buffer(0)]],
    device const float *conv_inputs   [[buffer(1)]],
    device float *state_out           [[buffer(2)]],
    constant uint &conv_dim           [[buffer(3)]],
    constant uint &kernel_size        [[buffer(4)]],
    constant uint &replay_len         [[buffer(5)]],
    uint channel [[thread_position_in_grid]]) {
    if (channel >= conv_dim) {
        return;
    }
    const uint state_offset = channel * kernel_size;
    for (uint col = 0; col < kernel_size; ++col) {
        const uint src = replay_len + col;
        const float value = src < kernel_size
            ? initial_state[state_offset + src]
            : conv_inputs[(src - kernel_size) * conv_dim + channel];
        state_out[state_offset + col] = value;
    }
}

kernel void qwen35_deltanet_decode_fused_f32(
    device const float *state       [[buffer(0)]],
    device const float *qkv         [[buffer(1)]],
    device const float *conv_state  [[buffer(2)]],
    device const float *conv_weight [[buffer(3)]],
    device const float *alpha_raw  [[buffer(4)]],
    device const float *beta_raw   [[buffer(5)]],
    device const float *a           [[buffer(6)]],
    device const float *dt_bias     [[buffer(7)]],
    device float *state_out         [[buffer(8)]],
    constant uint &n_k_heads        [[buffer(9)]],
    constant uint &n_v_heads        [[buffer(10)]],
    constant uint &key_dim          [[buffer(11)]],
    constant uint &value_dim        [[buffer(12)]],
    constant uint &kernel_size      [[buffer(13)]],
    device const float *gate        [[buffer(14)]],
    device const float *norm_weight [[buffer(15)]],
    constant float &norm_eps        [[buffer(16)]],
    constant uint &fuse_gate        [[buffer(17)]],
    device float *y_out             [[buffer(18)]],
    device float *conv_out          [[buffer(19)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
    threadgroup float q_values[256];
    threadgroup float k_values[256];
    threadgroup float q_sums[256];
    threadgroup float k_sums[256];
    threadgroup float y_values[256];
    threadgroup float head_terms[4];

    if (head >= n_v_heads) {
        return;
    }

    const uint total_key_dim = n_k_heads * key_dim;
    const uint total_value_dim = n_v_heads * value_dim;
    const uint conv_dim = total_key_dim * 2 + total_value_dim;
    const uint qk_head = head % n_k_heads;

    float q_sum = 0.0f;
    float k_sum = 0.0f;
    if (tid < key_dim) {
        const uint q_channel = qk_head * key_dim + tid;
        const uint k_channel = total_key_dim + q_channel;
        float q_history[8];
        float k_history[8];
        for (uint index = 0; index < kernel_size; ++index) {
            q_history[index] = conv_state[q_channel * kernel_size + index];
            k_history[index] = conv_state[k_channel * kernel_size + index];
        }
        for (uint index = 1; index < kernel_size; ++index) {
            q_history[index - 1] = q_history[index];
            k_history[index - 1] = k_history[index];
        }
        q_history[kernel_size - 1] = qkv[q_channel];
        k_history[kernel_size - 1] = qkv[k_channel];

        float q_value = 0.0f;
        float k_value = 0.0f;
        for (uint index = 0; index < kernel_size; ++index) {
            q_value += q_history[index]
                * conv_weight[q_channel * kernel_size + index];
            k_value += k_history[index]
                * conv_weight[k_channel * kernel_size + index];
        }
        q_value = q_value / (1.0f + exp(-q_value));
        k_value = k_value / (1.0f + exp(-k_value));
        q_values[tid] = q_value;
        k_values[tid] = k_value;
        q_sum = q_value * q_value;
        k_sum = k_value * k_value;

        // The tiled GQA order maps the first n_k_heads value heads one-to-one
        // with key heads. Those groups own the shared Q/K convolution state.
        if (head < n_k_heads) {
            for (uint index = 0; index < kernel_size; ++index) {
                conv_out[q_channel * kernel_size + index] =
                    q_history[index];
                conv_out[k_channel * kernel_size + index] =
                    k_history[index];
            }
        }
    }

    float v_value = 0.0f;
    if (tid < value_dim) {
        const uint v_channel = 2 * total_key_dim + head * value_dim + tid;
        float v_history[8];
        for (uint index = 0; index < kernel_size; ++index) {
            v_history[index] = conv_state[v_channel * kernel_size + index];
        }
        for (uint index = 1; index < kernel_size; ++index) {
            v_history[index - 1] = v_history[index];
        }
        v_history[kernel_size - 1] = qkv[v_channel];
        for (uint index = 0; index < kernel_size; ++index) {
            v_value += v_history[index]
                * conv_weight[v_channel * kernel_size + index];
            conv_out[v_channel * kernel_size + index] =
                v_history[index];
        }
        v_value = v_value / (1.0f + exp(-v_value));
    }

    q_sums[tid] = q_sum;
    k_sums[tid] = k_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = threads >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            q_sums[tid] += q_sums[tid + stride];
            k_sums[tid] += k_sums[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        head_terms[0] = rsqrt(q_sums[0] + 1.0e-12f) * rsqrt(float(key_dim));
        head_terms[1] = rsqrt(k_sums[0] + 1.0e-12f);
        head_terms[2] = 1.0f / (1.0f + exp(-beta_raw[head]));
        const float dt_input = alpha_raw[head] + dt_bias[head];
        const float dt = dinf_softplus(dt_input);
        head_terms[3] = exp(a[head] * dt);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < key_dim) {
        q_values[tid] *= head_terms[0];
        k_values[tid] *= head_terms[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < value_dim) {
        const uint state_offset = head * key_dim * value_dim + tid;

        float retrieved = 0.0f;
        for (uint column = 0; column < key_dim; ++column) {
            const uint state_index = state_offset + column * value_dim;
            retrieved += head_terms[3] * state[state_index] * k_values[column];
        }

        const float delta = head_terms[2] * (v_value - retrieved);
        float y = 0.0f;
        for (uint column = 0; column < key_dim; ++column) {
            const uint state_index = state_offset + column * value_dim;
            const float next = head_terms[3] * state[state_index]
                + k_values[column] * delta;
            state_out[state_index] = next;
            y += next * q_values[column];
        }
        y_values[tid] = y;
    }

    if (fuse_gate == 0) {
        if (tid < value_dim) {
            y_out[head * value_dim + tid] = y_values[tid];
        }
        return;
    }

    // The fused epilogue is enabled only for value_dim=128 with 128 threads.
    // Match dinf_head_rmsnorm_silu_gate_f32's 64-lane reduction order exactly.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64) {
        float sum_sq = 0.0f;
        for (uint column = tid; column < 128; column += 64) {
            const float value = y_values[column];
            sum_sq += value * value;
        }
        q_sums[tid] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) {
            q_sums[tid] += q_sums[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < value_dim) {
        const uint offset = head * value_dim + tid;
        const float gate_value = gate[offset];
        const float inv_rms = rsqrt(q_sums[0] / 128.0f + norm_eps);
        const float gate_act = (fuse_gate == 2)
            ? (1.0f / (1.0f + exp(-gate_value)))
            : (gate_value / (1.0f + exp(-gate_value)));
        y_out[offset] = gate_act * y_values[tid] * inv_rms * norm_weight[tid];
    }
}

// Specialization of qwen35_deltanet_decode_fused_f32 for 128x128 heads.
// SPLIT thread slices share each value column: slice j owns key rows
// [j * 128 / SPLIT, (j + 1) * 128 / SPLIT), keeps them in registers, and the
// slices combine their partial dot products through threadgroup memory. The
// generic kernel runs one thread per column over all 128 rows twice, which
// leaves the GPU latency bound with only one threadgroup per head.
constant constexpr uint DELTANET_DECODE_SPLIT = 16;

kernel void qwen35_deltanet_decode_fused_128_f32(
    device const float *state       [[buffer(0)]],
    device const float *qkv         [[buffer(1)]],
    device const float *conv_state  [[buffer(2)]],
    device const float *conv_weight [[buffer(3)]],
    device const float *alpha_raw  [[buffer(4)]],
    device const float *beta_raw   [[buffer(5)]],
    device const float *a           [[buffer(6)]],
    device const float *dt_bias     [[buffer(7)]],
    device float *state_out         [[buffer(8)]],
    constant uint &n_k_heads        [[buffer(9)]],
    constant uint &n_v_heads        [[buffer(10)]],
    constant uint &key_dim_arg      [[buffer(11)]],
    constant uint &value_dim_arg    [[buffer(12)]],
    constant uint &kernel_size      [[buffer(13)]],
    device const float *gate        [[buffer(14)]],
    device const float *norm_weight [[buffer(15)]],
    constant float &norm_eps        [[buffer(16)]],
    constant uint &fuse_gate        [[buffer(17)]],
    device float *y_out             [[buffer(18)]],
    device float *conv_out          [[buffer(19)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = 128;
    constexpr uint SPLIT = DELTANET_DECODE_SPLIT;
    constexpr uint CHUNK = D / SPLIT;
    threadgroup float q_values[D];
    threadgroup float k_values[D];
    threadgroup float v_values[D];
    threadgroup float4 partial[SPLIT][32];
    threadgroup float norm_sums[8];

    if (head >= n_v_heads) {
        return;
    }

    const uint total_key_dim = n_k_heads * D;
    const uint qk_head = head % n_k_heads;

    if (tid < D) {
        const uint q_channel = qk_head * D + tid;
        const uint k_channel = total_key_dim + q_channel;
        const uint v_channel = 2u * total_key_dim + head * D + tid;
        float q_value = 0.0f;
        float k_value = 0.0f;
        float v_value = 0.0f;
        if (kernel_size == 4u) {
            const float4 qs = float4(*(device const packed_float4 *)(conv_state + q_channel * 4u));
            const float4 ks = float4(*(device const packed_float4 *)(conv_state + k_channel * 4u));
            const float4 vs = float4(*(device const packed_float4 *)(conv_state + v_channel * 4u));
            const float4 qh = float4(qs.y, qs.z, qs.w, qkv[q_channel]);
            const float4 kh = float4(ks.y, ks.z, ks.w, qkv[k_channel]);
            const float4 vh = float4(vs.y, vs.z, vs.w, qkv[v_channel]);
            const float4 qw = float4(*(device const packed_float4 *)(conv_weight + q_channel * 4u));
            const float4 kw = float4(*(device const packed_float4 *)(conv_weight + k_channel * 4u));
            const float4 vw = float4(*(device const packed_float4 *)(conv_weight + v_channel * 4u));
            q_value = ((qh.x * qw.x + qh.y * qw.y) + qh.z * qw.z) + qh.w * qw.w;
            k_value = ((kh.x * kw.x + kh.y * kw.y) + kh.z * kw.z) + kh.w * kw.w;
            v_value = ((vh.x * vw.x + vh.y * vw.y) + vh.z * vw.z) + vh.w * vw.w;
            *(device packed_float4 *)(conv_out + v_channel * 4u) =
                packed_float4(vh.x, vh.y, vh.z, vh.w);
            if (head < n_k_heads) {
                *(device packed_float4 *)(conv_out + q_channel * 4u) =
                    packed_float4(qh.x, qh.y, qh.z, qh.w);
                *(device packed_float4 *)(conv_out + k_channel * 4u) =
                    packed_float4(kh.x, kh.y, kh.z, kh.w);
            }
        } else {
            float q_history[8];
            float k_history[8];
            float v_history[8];
            for (uint index = 0; index < kernel_size; ++index) {
                q_history[index] = conv_state[q_channel * kernel_size + index];
                k_history[index] = conv_state[k_channel * kernel_size + index];
                v_history[index] = conv_state[v_channel * kernel_size + index];
            }
            for (uint index = 1; index < kernel_size; ++index) {
                q_history[index - 1] = q_history[index];
                k_history[index - 1] = k_history[index];
                v_history[index - 1] = v_history[index];
            }
            q_history[kernel_size - 1] = qkv[q_channel];
            k_history[kernel_size - 1] = qkv[k_channel];
            v_history[kernel_size - 1] = qkv[v_channel];

            for (uint index = 0; index < kernel_size; ++index) {
                q_value += q_history[index] * conv_weight[q_channel * kernel_size + index];
                k_value += k_history[index] * conv_weight[k_channel * kernel_size + index];
                v_value += v_history[index] * conv_weight[v_channel * kernel_size + index];
                conv_out[v_channel * kernel_size + index] = v_history[index];
            }
            if (head < n_k_heads) {
                for (uint index = 0; index < kernel_size; ++index) {
                    conv_out[q_channel * kernel_size + index] = q_history[index];
                    conv_out[k_channel * kernel_size + index] = k_history[index];
                }
            }
        }
        q_value = q_value / (1.0f + exp(-q_value));
        k_value = k_value / (1.0f + exp(-k_value));
        q_values[tid] = q_value;
        k_values[tid] = k_value;
        v_values[tid] = v_value / (1.0f + exp(-v_value));

        const float q_sum = simd_sum(q_value * q_value);
        const float k_sum = simd_sum(k_value * k_value);
        if (simd_lane == 0) {
            norm_sums[simd_id] = q_sum;
            norm_sums[4 + simd_id] = k_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_scale_s = 0.0f;
    float k_scale_s = 0.0f;
    float beta_s = 0.0f;
    float decay_s = 0.0f;
    if (simd_lane == 0) {
        const float q_sum = (norm_sums[0] + norm_sums[1]) + (norm_sums[2] + norm_sums[3]);
        const float k_sum = (norm_sums[4] + norm_sums[5]) + (norm_sums[6] + norm_sums[7]);
        q_scale_s = rsqrt(q_sum + 1.0e-12f) * rsqrt(float(D));
        k_scale_s = rsqrt(k_sum + 1.0e-12f);
        beta_s = 1.0f / (1.0f + exp(-beta_raw[head]));
        const float dt_input = alpha_raw[head] + dt_bias[head];
        const float dt = dinf_softplus(dt_input);
        decay_s = exp(a[head] * dt);
    }
    const float q_scale = simd_shuffle(q_scale_s, 0);
    const float k_scale = simd_shuffle(k_scale_s, 0);
    const float beta = simd_shuffle(beta_s, 0);
    const float decay = simd_shuffle(decay_s, 0);

    // 16 simdgroups x 32 lanes = 512 threads: each simdgroup covers 8 key rows
    // (halving per-thread register state to 32 floats) and all 128 value columns via float4.
    const uint col4 = simd_lane;
    const uint col = col4 * 4u;
    const uint slice = simd_id;
    const uint row0 = slice * CHUNK;
    const uint base = head * D * D + row0 * D + col;

    float4 rows[CHUNK];
    float4 retrieved_part = float4(0.0f);
    for (uint row = 0; row < CHUNK; ++row) {
        const float4 ds =
            float4(*(device const packed_float4 *)(state + base + row * D)) * decay;
        rows[row] = ds;
        retrieved_part += ds * (k_values[row0 + row] * k_scale);
    }
    partial[slice][col4] = retrieved_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 retrieved = partial[0][col4];
    for (uint part = 1; part < SPLIT; ++part) {
        retrieved += partial[part][col4];
    }
    const float4 v4 = float4(
        v_values[col + 0u], v_values[col + 1u], v_values[col + 2u], v_values[col + 3u]);
    const float4 delta = beta * (v4 - retrieved);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 y_part = float4(0.0f);
    for (uint row = 0; row < CHUNK; ++row) {
        const float4 next = rows[row] + (k_values[row0 + row] * k_scale) * delta;
        *(device packed_float4 *)(state_out + base + row * D) =
            packed_float4(next.x, next.y, next.z, next.w);
        y_part += next * (q_values[row0 + row] * q_scale);
    }
    partial[slice][col4] = y_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        float4 yv = partial[0][col4];
        for (uint part = 1; part < SPLIT; ++part) {
            yv += partial[part][col4];
        }
        const uint offset = head * D + col;
        if (fuse_gate == 0u) {
            *(device packed_float4 *)(y_out + offset) =
                packed_float4(yv.x, yv.y, yv.z, yv.w);
            return;
        }
        const float sum_sq = simd_sum(
            yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w);
        const float inv_rms = rsqrt(sum_sq / 128.0f + norm_eps);
        const float4 gv = float4(*(device const packed_float4 *)(gate + offset));
        const float4 wv = float4(*(device const packed_float4 *)(norm_weight + col));
        const float4 sig_g = 1.0f / (1.0f + exp(-gv));
        const float4 gate_act = (fuse_gate == 2u) ? sig_g : (gv * sig_g);
        const float4 res = gate_act * yv * inv_rms * wv;
        *(device packed_float4 *)(y_out + offset) =
            packed_float4(res.x, res.y, res.z, res.w);
    }
}

struct DeltaNetBatchParams {
    uint n_k_heads;
    uint n_v_heads;
    uint kernel_size;
    uint fuse_gate;
    float norm_eps;
    uint chunk_len;
    uint lane_base;
    uint _pad;
};

// Batched single-step 128x128 DeltaNet decode across up to 4 lanes per dispatch.
// Eliminates per-lane narrow().contiguous() copies, separate launches, and Tensor::cat.
// Grid: (n_v_heads, chunk_len, 1), threads: (256, 1, 1).
kernel void qwen35_deltanet_decode_batch_128_f32(
    constant DeltaNetBatchParams &p [[buffer(0)]],
    device const float *qkv_all     [[buffer(1)]],
    device const float *conv_weight [[buffer(2)]],
    device const float *alpha_all   [[buffer(3)]],
    device const float *beta_all    [[buffer(4)]],
    device const float *a           [[buffer(5)]],
    device const float *dt_bias     [[buffer(6)]],
    device const float *gate_all    [[buffer(7)]],
    device const float *norm_weight [[buffer(8)]],
    device float *y_out_all         [[buffer(9)]],
    device const float *st_in_0     [[buffer(10)]],
    device const float *st_in_1     [[buffer(11)]],
    device const float *st_in_2     [[buffer(12)]],
    device const float *st_in_3     [[buffer(13)]],
    device float *st_out_0          [[buffer(14)]],
    device float *st_out_1          [[buffer(15)]],
    device float *st_out_2          [[buffer(16)]],
    device float *st_out_3          [[buffer(17)]],
    device const float *cv_in_0     [[buffer(18)]],
    device const float *cv_in_1     [[buffer(19)]],
    device const float *cv_in_2     [[buffer(20)]],
    device const float *cv_in_3     [[buffer(21)]],
    device float *cv_out_0          [[buffer(22)]],
    device float *cv_out_1          [[buffer(23)]],
    device float *cv_out_2          [[buffer(24)]],
    device float *cv_out_3          [[buffer(25)]],
    uint2 group                     [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint simd_lane                  [[thread_index_in_simdgroup]],
    uint simd_id                    [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = 128;
    constexpr uint SPLIT = DELTANET_DECODE_SPLIT;
    constexpr uint CHUNK = D / SPLIT;
    threadgroup float q_values[D];
    threadgroup float k_values[D];
    threadgroup float v_values[D];
    threadgroup float4 partial[SPLIT][32];
    threadgroup float norm_sums[8];

    const uint head = group.x;
    const uint lane = group.y;
    if (head >= p.n_v_heads || lane >= p.chunk_len) {
        return;
    }

    device const float *state = (lane == 0u) ? st_in_0 : (lane == 1u) ? st_in_1 : (lane == 2u) ? st_in_2 : st_in_3;
    device float *state_out   = (lane == 0u) ? st_out_0 : (lane == 1u) ? st_out_1 : (lane == 2u) ? st_out_2 : st_out_3;
    device const float *conv_state = (lane == 0u) ? cv_in_0 : (lane == 1u) ? cv_in_1 : (lane == 2u) ? cv_in_2 : cv_in_3;
    device float *conv_out    = (lane == 0u) ? cv_out_0 : (lane == 1u) ? cv_out_1 : (lane == 2u) ? cv_out_2 : cv_out_3;

    const uint n_k_heads = p.n_k_heads;
    const uint n_v_heads = p.n_v_heads;
    const uint kernel_size = p.kernel_size;
    const uint total_key_dim = n_k_heads * D;
    const uint total_value_dim = n_v_heads * D;
    const uint conv_dim = total_key_dim * 2u + total_value_dim;
    const uint g_lane = p.lane_base + lane;

    device const float *qkv = qkv_all + ulong(g_lane) * ulong(conv_dim);
    device const float *alpha_raw = alpha_all + ulong(g_lane) * ulong(n_v_heads);
    device const float *beta_raw = beta_all + ulong(g_lane) * ulong(n_v_heads);
    device const float *gate = gate_all + ulong(g_lane) * ulong(total_value_dim);
    device float *y_out = y_out_all + ulong(g_lane) * ulong(total_value_dim);

    const uint qk_head = head % n_k_heads;

    if (tid < D) {
        const uint q_channel = qk_head * D + tid;
        const uint k_channel = total_key_dim + q_channel;
        const uint v_channel = 2u * total_key_dim + head * D + tid;
        float q_value = 0.0f;
        float k_value = 0.0f;
        float v_value = 0.0f;
        if (kernel_size == 4u) {
            const float4 qs = float4(*(device const packed_float4 *)(conv_state + q_channel * 4u));
            const float4 ks = float4(*(device const packed_float4 *)(conv_state + k_channel * 4u));
            const float4 vs = float4(*(device const packed_float4 *)(conv_state + v_channel * 4u));
            const float4 qh = float4(qs.y, qs.z, qs.w, qkv[q_channel]);
            const float4 kh = float4(ks.y, ks.z, ks.w, qkv[k_channel]);
            const float4 vh = float4(vs.y, vs.z, vs.w, qkv[v_channel]);
            const float4 qw = float4(*(device const packed_float4 *)(conv_weight + q_channel * 4u));
            const float4 kw = float4(*(device const packed_float4 *)(conv_weight + k_channel * 4u));
            const float4 vw = float4(*(device const packed_float4 *)(conv_weight + v_channel * 4u));
            q_value = ((qh.x * qw.x + qh.y * qw.y) + qh.z * qw.z) + qh.w * qw.w;
            k_value = ((kh.x * kw.x + kh.y * kw.y) + kh.z * kw.z) + kh.w * kw.w;
            v_value = ((vh.x * vw.x + vh.y * vw.y) + vh.z * vw.z) + vh.w * vw.w;
            *(device packed_float4 *)(conv_out + v_channel * 4u) =
                packed_float4(vh.x, vh.y, vh.z, vh.w);
            if (head < n_k_heads) {
                *(device packed_float4 *)(conv_out + q_channel * 4u) =
                    packed_float4(qh.x, qh.y, qh.z, qh.w);
                *(device packed_float4 *)(conv_out + k_channel * 4u) =
                    packed_float4(kh.x, kh.y, kh.z, kh.w);
            }
        } else {
            float q_history[8];
            float k_history[8];
            float v_history[8];
            for (uint index = 0; index < kernel_size; ++index) {
                q_history[index] = conv_state[q_channel * kernel_size + index];
                k_history[index] = conv_state[k_channel * kernel_size + index];
                v_history[index] = conv_state[v_channel * kernel_size + index];
            }
            for (uint index = 1; index < kernel_size; ++index) {
                q_history[index - 1] = q_history[index];
                k_history[index - 1] = k_history[index];
                v_history[index - 1] = v_history[index];
            }
            q_history[kernel_size - 1] = qkv[q_channel];
            k_history[kernel_size - 1] = qkv[k_channel];
            v_history[kernel_size - 1] = qkv[v_channel];

            for (uint index = 0; index < kernel_size; ++index) {
                q_value += q_history[index] * conv_weight[q_channel * kernel_size + index];
                k_value += k_history[index] * conv_weight[k_channel * kernel_size + index];
                v_value += v_history[index] * conv_weight[v_channel * kernel_size + index];
                conv_out[v_channel * kernel_size + index] = v_history[index];
            }
            if (head < n_k_heads) {
                for (uint index = 0; index < kernel_size; ++index) {
                    conv_out[q_channel * kernel_size + index] = q_history[index];
                    conv_out[k_channel * kernel_size + index] = k_history[index];
                }
            }
        }
        q_value = q_value / (1.0f + exp(-q_value));
        k_value = k_value / (1.0f + exp(-k_value));
        q_values[tid] = q_value;
        k_values[tid] = k_value;
        v_values[tid] = v_value / (1.0f + exp(-v_value));

        const float q_sum = simd_sum(q_value * q_value);
        const float k_sum = simd_sum(k_value * k_value);
        if (simd_lane == 0) {
            norm_sums[simd_id] = q_sum;
            norm_sums[4 + simd_id] = k_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q_scale_s = 0.0f;
    float k_scale_s = 0.0f;
    float beta_s = 0.0f;
    float decay_s = 0.0f;
    if (simd_lane == 0) {
        const float q_sum = (norm_sums[0] + norm_sums[1]) + (norm_sums[2] + norm_sums[3]);
        const float k_sum = (norm_sums[4] + norm_sums[5]) + (norm_sums[6] + norm_sums[7]);
        q_scale_s = rsqrt(q_sum + 1.0e-12f) * rsqrt(float(D));
        k_scale_s = rsqrt(k_sum + 1.0e-12f);
        beta_s = 1.0f / (1.0f + exp(-beta_raw[head]));
        const float dt_input = alpha_raw[head] + dt_bias[head];
        const float dt = dinf_softplus(dt_input);
        decay_s = exp(a[head] * dt);
    }
    const float q_scale = simd_shuffle(q_scale_s, 0);
    const float k_scale = simd_shuffle(k_scale_s, 0);
    const float beta = simd_shuffle(beta_s, 0);
    const float decay = simd_shuffle(decay_s, 0);

    const uint col4 = simd_lane;
    const uint col = col4 * 4u;
    const uint slice = simd_id;
    const uint row0 = slice * CHUNK;
    const uint base = head * D * D + row0 * D + col;

    float4 rows[CHUNK];
    float4 retrieved_part = float4(0.0f);
    for (uint row = 0; row < CHUNK; ++row) {
        const float4 ds =
            float4(*(device const packed_float4 *)(state + base + row * D)) * decay;
        rows[row] = ds;
        retrieved_part += ds * (k_values[row0 + row] * k_scale);
    }
    partial[slice][col4] = retrieved_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 retrieved = partial[0][col4];
    for (uint part = 1; part < SPLIT; ++part) {
        retrieved += partial[part][col4];
    }
    const float4 v4 = float4(
        v_values[col + 0u], v_values[col + 1u], v_values[col + 2u], v_values[col + 3u]);
    const float4 delta = beta * (v4 - retrieved);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 y_part = float4(0.0f);
    for (uint row = 0; row < CHUNK; ++row) {
        const float4 next = rows[row] + (k_values[row0 + row] * k_scale) * delta;
        *(device packed_float4 *)(state_out + base + row * D) =
            packed_float4(next.x, next.y, next.z, next.w);
        y_part += next * (q_values[row0 + row] * q_scale);
    }
    partial[slice][col4] = y_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        float4 yv = partial[0][col4];
        for (uint part = 1; part < SPLIT; ++part) {
            yv += partial[part][col4];
        }
        const uint offset = head * D + col;
        if (p.fuse_gate == 0u) {
            *(device packed_float4 *)(y_out + offset) =
                packed_float4(yv.x, yv.y, yv.z, yv.w);
            return;
        }
        const float sum_sq = simd_sum(
            yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w);
        const float inv_rms = rsqrt(sum_sq / 128.0f + p.norm_eps);
        const float4 gv = float4(*(device const packed_float4 *)(gate + offset));
        const float4 wv = float4(*(device const packed_float4 *)(norm_weight + col));
        const float4 sig_g = 1.0f / (1.0f + exp(-gv));
        const float4 gate_act = (p.fuse_gate == 2u) ? sig_g : (gv * sig_g);
        const float4 res = gate_act * yv * inv_rms * wv;
        *(device packed_float4 *)(y_out + offset) =
            packed_float4(res.x, res.y, res.z, res.w);
    }
}


kernel void qwen35_deltanet_prefill_f32(
    device const float *state       [[buffer(0)]],
    device const float *conv        [[buffer(1)]],
    device const float *alpha_raw   [[buffer(2)]],
    device const float *beta_raw    [[buffer(3)]],
    device const float *a           [[buffer(4)]],
    device const float *dt_bias     [[buffer(5)]],
    device float *y_out             [[buffer(6)]],
    constant uint &seq_len          [[buffer(7)]],
    constant uint &n_k_heads        [[buffer(8)]],
    constant uint &n_v_heads        [[buffer(9)]],
    constant uint &key_dim          [[buffer(10)]],
    constant uint &value_dim        [[buffer(11)]],
    constant uint &record_replay    [[buffer(12)]],
    device float *state_out         [[buffer(13)]],
    device float *keys_out          [[buffer(14)]],
    device float *deltas_out        [[buffer(15)]],
    device float *decays_out        [[buffer(16)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
    threadgroup float q_values[256];
    threadgroup float k_values[256];
    threadgroup float q_sums[256];
    threadgroup float k_sums[256];

    if (head >= n_v_heads) {
        return;
    }

    const uint total_key_dim = n_k_heads * key_dim;
    const uint total_value_dim = n_v_heads * value_dim;
    const uint conv_dim = total_key_dim * 2 + total_value_dim;
    const uint qk_head = head % n_k_heads;

    for (uint token = 0; token < seq_len; ++token) {
        float q_sum = 0.0f;
        float k_sum = 0.0f;
        for (uint column = tid; column < key_dim; column += threads) {
            const uint q_offset = token * conv_dim + qk_head * key_dim + column;
            const float q = conv[q_offset];
            const float k = conv[q_offset + total_key_dim];
            q_values[column] = q;
            k_values[column] = k;
            q_sum += q * q;
            k_sum += k * k;
        }
        q_sums[tid] = q_sum;
        k_sums[tid] = k_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = threads >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                q_sums[tid] += q_sums[tid + stride];
                k_sums[tid] += k_sums[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float q_scale = rsqrt(q_sums[0] + 1.0e-12f) * rsqrt(float(key_dim));
        const float k_scale = rsqrt(k_sums[0] + 1.0e-12f);
        const uint gate_offset = token * n_v_heads + head;
        const float beta = 1.0f / (1.0f + exp(-beta_raw[gate_offset]));
        const float dt_input = alpha_raw[gate_offset] + dt_bias[head];
        const float dt = dinf_softplus(dt_input);
        const float decay = exp(a[head] * dt);

        if (record_replay != 0) {
            for (uint column = tid; column < key_dim; column += threads) {
                keys_out[gate_offset * key_dim + column] = k_values[column] * k_scale;
            }
            if (tid == 0) {
                decays_out[gate_offset] = decay;
            }
        }

        for (uint value = tid; value < value_dim; value += threads) {
            const uint head_state_offset = head * key_dim * value_dim + value;
            float retrieved = 0.0f;
            for (uint column = 0; column < key_dim; ++column) {
                const uint state_index = head_state_offset + column * value_dim;
                const float previous = token == 0
                    ? state[state_index]
                    : state_out[state_index];
                retrieved += decay * previous * (k_values[column] * k_scale);
            }

            const uint value_offset = token * conv_dim + 2 * total_key_dim
                + head * value_dim + value;
            const float delta = beta * (conv[value_offset] - retrieved);
            float y = 0.0f;
            for (uint column = 0; column < key_dim; ++column) {
                const uint state_index = head_state_offset + column * value_dim;
                const float previous = token == 0
                    ? state[state_index]
                    : state_out[state_index];
                const float k = k_values[column] * k_scale;
                const float next = decay * previous + k * delta;
                state_out[state_index] = next;
                y += next * (q_values[column] * q_scale);
            }
            y_out[token * total_value_dim + head * value_dim + value] = y;
            if (record_replay != 0) {
                deltas_out[gate_offset * value_dim + value] = delta;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}


kernel void qwen35_deltanet_replay_f32(
    device const float *state  [[buffer(0)]],
    device const float *keys   [[buffer(1)]],
    device const float *deltas [[buffer(2)]],
    device const float *decays [[buffer(3)]],
    device float *output       [[buffer(4)]],
    constant uint &rows        [[buffer(5)]],
    constant uint &n_heads     [[buffer(6)]],
    constant uint &key_dim     [[buffer(7)]],
    constant uint &value_dim   [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    const uint state_elements = n_heads * key_dim * value_dim;
    if (gid >= state_elements) {
        return;
    }
    const uint head_stride = key_dim * value_dim;
    const uint head = gid / head_stride;
    const uint head_index = gid - head * head_stride;
    const uint key = head_index / value_dim;
    const uint value = head_index - key * value_dim;
    float next = state[gid];
    for (uint row = 0; row < rows; ++row) {
        next = decays[row * n_heads + head] * next
            + keys[(row * n_heads + head) * key_dim + key]
                * deltas[(row * n_heads + head) * value_dim + value];
    }
    output[gid] = next;
}

kernel void qwen35_deltanet_replay_vec4_f32(
    device const float *state  [[buffer(0)]],
    device const float *keys   [[buffer(1)]],
    device const float *deltas [[buffer(2)]],
    device const float *decays [[buffer(3)]],
    device float *output       [[buffer(4)]],
    constant uint &rows        [[buffer(5)]],
    constant uint &n_heads     [[buffer(6)]],
    constant uint &key_dim     [[buffer(7)]],
    constant uint &value_dim   [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    const uint value_dim4 = value_dim >> 2;
    const uint vec_elements = n_heads * key_dim * value_dim4;
    if (gid >= vec_elements) {
        return;
    }
    const uint head_stride = key_dim * value_dim4;
    const uint head = gid / head_stride;
    const uint head_index = gid - head * head_stride;
    const uint key = head_index / value_dim4;
    const uint val_offset = (head_index - key * value_dim4) << 2;
    const uint state_offset = gid << 2;
    float4 next = float4(*(device const packed_float4 *)(state + state_offset));
    for (uint row = 0; row < rows; ++row) {
        const uint rh = row * n_heads + head;
        const float d = decays[rh];
        const float kv = keys[rh * key_dim + key];
        const float4 dv = float4(*(device const packed_float4 *)(
            deltas + rh * value_dim + val_offset));
        next = d * next + kv * dv;
    }
    *(device packed_float4 *)(output + state_offset) = packed_float4(next);
}
"#,
);

const ONCHIP_PREFILL_MSL: &str = concat!(
    include_str!("activation.metal"),
    r#"
#include <metal_stdlib>
using namespace metal;



// Model-shape specialization for Qwen3.5's 128-dimensional key/value heads,
// following llama.cpp's kernel_gated_delta_net: one SIMD group owns one value
// row of the recurrent state and keeps its 128 key entries in registers
// (four per lane). Each token needs only SIMD reductions, no threadgroup
// barriers. Unlike llama.cpp, the q/k L2 normalization and the beta/decay
// gates are fused here; every SIMD group recomputes them for its token.
kernel void qwen35_deltanet_prefill_onchip_128_f32(
    device const float *state       [[buffer(0)]],
    device const float *conv        [[buffer(1)]],
    device const float *alpha_raw   [[buffer(2)]],
    device const float *beta_raw    [[buffer(3)]],
    device const float *a           [[buffer(4)]],
    device const float *dt_bias     [[buffer(5)]],
    device float *y_out             [[buffer(6)]],
    constant uint &seq_len          [[buffer(7)]],
    constant uint &n_k_heads        [[buffer(8)]],
    constant uint &n_v_heads        [[buffer(9)]],
    constant uint &key_dim          [[buffer(10)]],
    constant uint &value_dim        [[buffer(11)]],
    constant uint &record_replay    [[buffer(12)]],
    device float *state_out         [[buffer(13)]],
    device float *keys_out          [[buffer(14)]],
    device float *deltas_out        [[buffer(15)]],
    device float *decays_out        [[buffer(16)]],
    uint group [[threadgroup_position_in_grid]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    constexpr uint Threads = 128;
    constexpr uint RowsPerGroup = Threads / 32;
    constexpr uint GroupsPerHead = 128 / RowsPerGroup;

    if (threads != Threads || key_dim != 128 || value_dim != 128) {
        return;
    }

    const uint head = group / GroupsPerHead;
    const uint value_base = (group % GroupsPerHead) * RowsPerGroup;
    const uint value = value_base + simdgroup;
    if (head >= n_v_heads) {
        return;
    }

    const uint total_key_dim = n_k_heads * key_dim;
    const uint total_value_dim = n_v_heads * value_dim;
    const uint conv_dim = total_key_dim * 2 + total_value_dim;
    const uint qk_head = head % n_k_heads;
    const uint key0 = lane * 4;
    const uint tid = simdgroup * 32 + lane;

    // Coalesced float4 tile load into threadgroup scratch (2 KiB) so 4
    // simdgroups share 16-byte loads instead of 4x stride-512B scalar loads.
    const uint state_head_offset = head * key_dim * value_dim;
    threadgroup float st[128][4];
    const float4 init_v = float4(*(device const packed_float4 *)(
        state + state_head_offset + tid * value_dim + value_base));
    st[tid][0] = init_v.x;
    st[tid][1] = init_v.y;
    st[tid][2] = init_v.z;
    st[tid][3] = init_v.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s[4] = {
        st[key0 + 0][simdgroup],
        st[key0 + 1][simdgroup],
        st[key0 + 2][simdgroup],
        st[key0 + 3][simdgroup],
    };

    for (uint token = 0; token < seq_len; ++token) {
        const uint q_offset = token * conv_dim + qk_head * key_dim + key0;
        const float4 q = float4(*(device const packed_float4 *)(conv + q_offset));
        const float4 k = float4(
            *(device const packed_float4 *)(conv + q_offset + total_key_dim));
        const float q_sum = simd_sum(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
        const float k_sum = simd_sum(k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w);
        const float q_scale = rsqrt(q_sum + 1.0e-12f) * rsqrt(float(key_dim));
        const float k_scale = rsqrt(k_sum + 1.0e-12f);
        const uint gate_offset = token * n_v_heads + head;
        const float beta = 1.0f / (1.0f + exp(-beta_raw[gate_offset]));
        const float dt = dinf_softplus(alpha_raw[gate_offset] + dt_bias[head]);
        const float decay = exp(a[head] * dt);
        const float kk[4] = {k.x * k_scale, k.y * k_scale, k.z * k_scale, k.w * k_scale};
        const float qq[4] = {q.x * q_scale, q.y * q_scale, q.z * q_scale, q.w * q_scale};

        if (record_replay != 0 && value == 0) {
            for (uint j = 0; j < 4; ++j) {
                keys_out[gate_offset * key_dim + key0 + j] = kk[j];
            }
            if (lane == 0) {
                decays_out[gate_offset] = decay;
            }
        }

        float retrieved = 0.0f;
        for (uint j = 0; j < 4; ++j) {
            retrieved += decay * s[j] * kk[j];
        }
        retrieved = simd_sum(retrieved);
        const float v = conv[token * conv_dim + 2 * total_key_dim
            + head * value_dim + value];
        const float delta = beta * (v - retrieved);
        float y = 0.0f;
        for (uint j = 0; j < 4; ++j) {
            s[j] = decay * s[j] + kk[j] * delta;
            y += s[j] * qq[j];
        }
        y = simd_sum(y);
        if (lane == 0) {
            y_out[token * total_value_dim + head * value_dim + value] = y;
            if (record_replay != 0) {
                deltas_out[gate_offset * value_dim + value] = delta;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    st[key0 + 0][simdgroup] = s[0];
    st[key0 + 1][simdgroup] = s[1];
    st[key0 + 2][simdgroup] = s[2];
    st[key0 + 3][simdgroup] = s[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    *(device packed_float4 *)(
        state_out + state_head_offset + tid * value_dim + value_base) =
        packed_float4(st[tid][0], st[tid][1], st[tid][2], st[tid][3]);
}

// The kernel above, split in two so the sequential token loop carries only
// the state update. The prep kernel computes every token's normalized q and
// k and its beta and decay in parallel, with the same expressions in the same
// order (the scan's outputs are bit-identical). The scan then loads each
// token's inputs one token ahead.
//
// prep layout: [token][q | k] (2 * n_k_heads * 128 per token), then beta
// [token][v head], then decay [token][v head].
kernel void qwen35_deltanet_prefill_prep_128_f32(
    device const float *conv        [[buffer(0)]],
    device const float *alpha_raw   [[buffer(1)]],
    device const float *beta_raw    [[buffer(2)]],
    device const float *a           [[buffer(3)]],
    device const float *dt_bias     [[buffer(4)]],
    device float *prep              [[buffer(5)]],
    constant uint &seq_len          [[buffer(6)]],
    constant uint &n_k_heads        [[buffer(7)]],
    constant uint &n_v_heads        [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint key_dim = 128;
    const uint token = group / n_k_heads;
    const uint k_head = group % n_k_heads;
    if (token >= seq_len) {
        return;
    }
    const uint total_key_dim = n_k_heads * key_dim;
    const uint conv_dim = total_key_dim * 2 + n_v_heads * 128;
    const uint key0 = lane * 4;

    const uint q_offset = token * conv_dim + k_head * key_dim + key0;
    const float4 q = float4(*(device const packed_float4 *)(conv + q_offset));
    const float4 k = float4(
        *(device const packed_float4 *)(conv + q_offset + total_key_dim));
    const float q_sum = simd_sum(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    const float k_sum = simd_sum(k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w);
    const float q_scale = rsqrt(q_sum + 1.0e-12f) * rsqrt(float(key_dim));
    const float k_scale = rsqrt(k_sum + 1.0e-12f);
    const uint out = token * 2 * total_key_dim + k_head * key_dim + key0;
    *(device packed_float4 *)(prep + out) =
        packed_float4(q.x * q_scale, q.y * q_scale, q.z * q_scale, q.w * q_scale);
    *(device packed_float4 *)(prep + out + total_key_dim) =
        packed_float4(k.x * k_scale, k.y * k_scale, k.z * k_scale, k.w * k_scale);

    // gates of the value heads that read this key head (head % n_k_heads)
    const uint heads_per_key = n_v_heads / n_k_heads;
    if (lane < heads_per_key) {
        const uint head = k_head + lane * n_k_heads;
        const uint gate_offset = token * n_v_heads + head;
        const uint gates = seq_len * 2 * total_key_dim;
        prep[gates + gate_offset] = 1.0f / (1.0f + exp(-beta_raw[gate_offset]));
        const float dt = dinf_softplus(alpha_raw[gate_offset] + dt_bias[head]);
        prep[gates + seq_len * n_v_heads + gate_offset] = exp(a[head] * dt);
    }
}

kernel void qwen35_deltanet_prefill_onchip_prepped_128_f32(
    device const float *state       [[buffer(0)]],
    device const float *conv        [[buffer(1)]],
    device const float *prep        [[buffer(2)]],
    device float *y_out             [[buffer(3)]],
    constant uint &seq_len          [[buffer(4)]],
    constant uint &n_k_heads        [[buffer(5)]],
    constant uint &n_v_heads        [[buffer(6)]],
    constant uint &record_replay    [[buffer(7)]],
    device float *state_out         [[buffer(8)]],
    device float *keys_out          [[buffer(9)]],
    device float *deltas_out        [[buffer(10)]],
    device float *decays_out        [[buffer(11)]],
    uint group [[threadgroup_position_in_grid]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    constexpr uint Threads = 128;
    constexpr uint RowsPerGroup = Threads / 32;
    constexpr uint GroupsPerHead = 128 / RowsPerGroup;
    constexpr uint key_dim = 128;
    constexpr uint value_dim = 128;

    if (threads != Threads) {
        return;
    }

    const uint head = group / GroupsPerHead;
    const uint value_base = (group % GroupsPerHead) * RowsPerGroup;
    const uint value = value_base + simdgroup;
    if (head >= n_v_heads) {
        return;
    }

    const uint total_key_dim = n_k_heads * key_dim;
    const uint total_value_dim = n_v_heads * value_dim;
    const uint conv_dim = total_key_dim * 2 + total_value_dim;
    const uint qk_head = head % n_k_heads;
    const uint key0 = lane * 4;
    const uint tid = simdgroup * 32 + lane;
    const uint gates = seq_len * 2 * total_key_dim;

    const uint state_head_offset = head * key_dim * value_dim;
    threadgroup float st[128][4];
    const float4 init_v = float4(*(device const packed_float4 *)(
        state + state_head_offset + tid * value_dim + value_base));
    st[tid][0] = init_v.x;
    st[tid][1] = init_v.y;
    st[tid][2] = init_v.z;
    st[tid][3] = init_v.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s[4] = {
        st[key0 + 0][simdgroup],
        st[key0 + 1][simdgroup],
        st[key0 + 2][simdgroup],
        st[key0 + 3][simdgroup],
    };

    float4 qn, kn;
    float v, beta, decay;
    auto load = [&](uint token) {
        const uint qk = token * 2 * total_key_dim + qk_head * key_dim + key0;
        qn = float4(*(device const packed_float4 *)(prep + qk));
        kn = float4(*(device const packed_float4 *)(prep + qk + total_key_dim));
        v = conv[token * conv_dim + 2 * total_key_dim + head * value_dim + value];
        beta = prep[gates + token * n_v_heads + head];
        decay = prep[gates + seq_len * n_v_heads + token * n_v_heads + head];
    };
    load(0);

    for (uint token = 0; token < seq_len; ++token) {
        const float kk[4] = {kn.x, kn.y, kn.z, kn.w};
        const float qq[4] = {qn.x, qn.y, qn.z, qn.w};
        const float tv = v;
        const float tbeta = beta;
        const float tdecay = decay;
        if (token + 1 < seq_len) {
            load(token + 1);
        }
        const uint gate_offset = token * n_v_heads + head;

        if (record_replay != 0 && value == 0) {
            for (uint j = 0; j < 4; ++j) {
                keys_out[gate_offset * key_dim + key0 + j] = kk[j];
            }
            if (lane == 0) {
                decays_out[gate_offset] = tdecay;
            }
        }

        float retrieved = 0.0f;
        for (uint j = 0; j < 4; ++j) {
            retrieved += tdecay * s[j] * kk[j];
        }
        retrieved = simd_sum(retrieved);
        const float delta = tbeta * (tv - retrieved);
        float y = 0.0f;
        for (uint j = 0; j < 4; ++j) {
            s[j] = tdecay * s[j] + kk[j] * delta;
            y += s[j] * qq[j];
        }
        y = simd_sum(y);
        if (lane == 0) {
            y_out[token * total_value_dim + head * value_dim + value] = y;
            if (record_replay != 0) {
                deltas_out[gate_offset * value_dim + value] = delta;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    st[key0 + 0][simdgroup] = s[0];
    st[key0 + 1][simdgroup] = s[1];
    st[key0 + 2][simdgroup] = s[2];
    st[key0 + 3][simdgroup] = s[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    *(device packed_float4 *)(
        state_out + state_head_offset + tid * value_dim + value_base) =
        packed_float4(st[tid][0], st[tid][1], st[tid][2], st[tid][3]);
}
"#,
);

static DELTANET_PREFILL_PREP_PIPELINE: PipelineCache = OnceLock::new();
static DELTANET_PREPPED_SCAN_PIPELINE: PipelineCache = OnceLock::new();

// Chunkwise WY parallel Gated-DeltaNet prefill (chunk size C=32, D=128, FP32
// simdgroup_float8x8). Keeps threadgroup memory <= 8.5 KiB per TG (3 TGs/core
// on Apple Silicon) and inverts (I + A) in 3 block-doubling steps (8->16->32)
// with 4 threadgroup barriers instead of a serial row loop.
const WY_PREFILL_MSL: &str = concat!(
    include_str!("activation.metal"),
    r#"
#include <metal_stdlib>
using namespace metal;

kernel void qwen35_deltanet_wy_conv_qk_norm_k4_32_f32(
    device const float *qkv         [[buffer(0)]],
    device const float *conv_state  [[buffer(1)]],
    device const float *conv_weight [[buffer(2)]],
    device float *qk_norm           [[buffer(3)]],
    device float *conv_state_out    [[buffer(4)]],
    constant uint &seq_len          [[buffer(5)]],
    constant uint &n_k_heads        [[buffer(6)]],
    constant uint &n_v_heads        [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint C = 32;
    constexpr uint D = 128;
    const uint chunk = group / n_k_heads;
    const uint k_head = group % n_k_heads;
    const uint total_key_dim = n_k_heads * D;
    const uint conv_dim = total_key_dim * 2u + n_v_heads * D;
    const uint key0 = lane * 4u;
    const ulong base_out = ulong(chunk * n_k_heads + k_head) * (2ul * C * D);
    const uint t0 = chunk * C + sg * 8u;

    if (t0 >= seq_len) {
        for (uint dt = 0; dt < 8u; ++dt) {
            const ulong dst_q = base_out + ulong(sg * 8u + dt) * D + key0;
            const ulong dst_k = dst_q + ulong(C * D);
            *(device packed_float4 *)(qk_norm + dst_q) = packed_float4(0.0f);
            *(device packed_float4 *)(qk_norm + dst_k) = packed_float4(0.0f);
        }
        return;
    }

    const uint q_ch = k_head * D + key0;
    const uint k_ch = total_key_dim + q_ch;

    const float4 qw0 = float4(*(device const packed_float4 *)(conv_weight + (q_ch + 0u) * 4u));
    const float4 qw1 = float4(*(device const packed_float4 *)(conv_weight + (q_ch + 1u) * 4u));
    const float4 qw2 = float4(*(device const packed_float4 *)(conv_weight + (q_ch + 2u) * 4u));
    const float4 qw3 = float4(*(device const packed_float4 *)(conv_weight + (q_ch + 3u) * 4u));
    const float4 kw0 = float4(*(device const packed_float4 *)(conv_weight + (k_ch + 0u) * 4u));
    const float4 kw1 = float4(*(device const packed_float4 *)(conv_weight + (k_ch + 1u) * 4u));
    const float4 kw2 = float4(*(device const packed_float4 *)(conv_weight + (k_ch + 2u) * 4u));
    const float4 kw3 = float4(*(device const packed_float4 *)(conv_weight + (k_ch + 3u) * 4u));

    float4 qh0, qh1, qh2;
    float4 kh0, kh1, kh2;
    if (t0 == 0u) {
        const float4 qs0 = float4(*(device const packed_float4 *)(conv_state + (q_ch + 0u) * 4u));
        const float4 qs1 = float4(*(device const packed_float4 *)(conv_state + (q_ch + 1u) * 4u));
        const float4 qs2 = float4(*(device const packed_float4 *)(conv_state + (q_ch + 2u) * 4u));
        const float4 qs3 = float4(*(device const packed_float4 *)(conv_state + (q_ch + 3u) * 4u));
        qh0 = float4(qs0.y, qs1.y, qs2.y, qs3.y);
        qh1 = float4(qs0.z, qs1.z, qs2.z, qs3.z);
        qh2 = float4(qs0.w, qs1.w, qs2.w, qs3.w);
        const float4 ks0 = float4(*(device const packed_float4 *)(conv_state + (k_ch + 0u) * 4u));
        const float4 ks1 = float4(*(device const packed_float4 *)(conv_state + (k_ch + 1u) * 4u));
        const float4 ks2 = float4(*(device const packed_float4 *)(conv_state + (k_ch + 2u) * 4u));
        const float4 ks3 = float4(*(device const packed_float4 *)(conv_state + (k_ch + 3u) * 4u));
        kh0 = float4(ks0.y, ks1.y, ks2.y, ks3.y);
        kh1 = float4(ks0.z, ks1.z, ks2.z, ks3.z);
        kh2 = float4(ks0.w, ks1.w, ks2.w, ks3.w);
    } else {
        // t0 = chunk * 32 + sg * 8 is always >= 8 when non-zero.
        const ulong r0 = ulong(t0 - 3u) * conv_dim;
        const ulong r1 = ulong(t0 - 2u) * conv_dim;
        const ulong r2 = ulong(t0 - 1u) * conv_dim;
        qh0 = float4(*(device const packed_float4 *)(qkv + r0 + q_ch));
        qh1 = float4(*(device const packed_float4 *)(qkv + r1 + q_ch));
        qh2 = float4(*(device const packed_float4 *)(qkv + r2 + q_ch));
        kh0 = float4(*(device const packed_float4 *)(qkv + r0 + k_ch));
        kh1 = float4(*(device const packed_float4 *)(qkv + r1 + k_ch));
        kh2 = float4(*(device const packed_float4 *)(qkv + r2 + k_ch));
    }

    const float q_inv_sqrt_d = rsqrt(float(D));
    for (uint dt = 0; dt < 8u; ++dt) {
        const uint tok = t0 + dt;
        const ulong dst_q = base_out + ulong(sg * 8u + dt) * D + key0;
        const ulong dst_k = dst_q + ulong(C * D);
        if (tok < seq_len) {
            const ulong row = ulong(tok) * conv_dim;
            const float4 qh3 = float4(*(device const packed_float4 *)(qkv + row + q_ch));
            const float4 kh3 = float4(*(device const packed_float4 *)(qkv + row + k_ch));
            float4 qv = float4(
                ((qh0.x * qw0.x + qh1.x * qw0.y) + qh2.x * qw0.z) + qh3.x * qw0.w,
                ((qh0.y * qw1.x + qh1.y * qw1.y) + qh2.y * qw1.z) + qh3.y * qw1.w,
                ((qh0.z * qw2.x + qh1.z * qw2.y) + qh2.z * qw2.z) + qh3.z * qw2.w,
                ((qh0.w * qw3.x + qh1.w * qw3.y) + qh2.w * qw3.z) + qh3.w * qw3.w);
            float4 kv = float4(
                ((kh0.x * kw0.x + kh1.x * kw0.y) + kh2.x * kw0.z) + kh3.x * kw0.w,
                ((kh0.y * kw1.x + kh1.y * kw1.y) + kh2.y * kw1.z) + kh3.y * kw1.w,
                ((kh0.z * kw2.x + kh1.z * kw2.y) + kh2.z * kw2.z) + kh3.z * kw2.w,
                ((kh0.w * kw3.x + kh1.w * kw3.y) + kh2.w * kw3.z) + kh3.w * kw3.w);
            if (tok + 1u == seq_len) {
                *(device packed_float4 *)(conv_state_out + (q_ch + 0u) * 4u) =
                    packed_float4(qh0.x, qh1.x, qh2.x, qh3.x);
                *(device packed_float4 *)(conv_state_out + (q_ch + 1u) * 4u) =
                    packed_float4(qh0.y, qh1.y, qh2.y, qh3.y);
                *(device packed_float4 *)(conv_state_out + (q_ch + 2u) * 4u) =
                    packed_float4(qh0.z, qh1.z, qh2.z, qh3.z);
                *(device packed_float4 *)(conv_state_out + (q_ch + 3u) * 4u) =
                    packed_float4(qh0.w, qh1.w, qh2.w, qh3.w);
                *(device packed_float4 *)(conv_state_out + (k_ch + 0u) * 4u) =
                    packed_float4(kh0.x, kh1.x, kh2.x, kh3.x);
                *(device packed_float4 *)(conv_state_out + (k_ch + 1u) * 4u) =
                    packed_float4(kh0.y, kh1.y, kh2.y, kh3.y);
                *(device packed_float4 *)(conv_state_out + (k_ch + 2u) * 4u) =
                    packed_float4(kh0.z, kh1.z, kh2.z, kh3.z);
                *(device packed_float4 *)(conv_state_out + (k_ch + 3u) * 4u) =
                    packed_float4(kh0.w, kh1.w, kh2.w, kh3.w);
            }
            qh0 = qh1; qh1 = qh2; qh2 = qh3;
            kh0 = kh1; kh1 = kh2; kh2 = kh3;

            qv = qv / (1.0f + exp(-qv));
            kv = kv / (1.0f + exp(-kv));
            const float q_sum = simd_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
            const float k_sum = simd_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
            const float q_scale = rsqrt(q_sum + 1.0e-12f) * q_inv_sqrt_d;
            const float k_scale = rsqrt(k_sum + 1.0e-12f);
            *(device packed_float4 *)(qk_norm + dst_q) =
                packed_float4(qv.x * q_scale, qv.y * q_scale, qv.z * q_scale, qv.w * q_scale);
            *(device packed_float4 *)(qk_norm + dst_k) =
                packed_float4(kv.x * k_scale, kv.y * k_scale, kv.z * k_scale, kv.w * k_scale);
        } else {
            *(device packed_float4 *)(qk_norm + dst_q) = packed_float4(0.0f);
            *(device packed_float4 *)(qk_norm + dst_k) = packed_float4(0.0f);
        }
    }
}

kernel void qwen35_conv_scan_v_2d_k4_f32(
    device const float *input       [[buffer(0)]],
    device const float *state       [[buffer(1)]],
    device const float *weight      [[buffer(2)]],
    device float *v_out             [[buffer(3)]],
    constant uint &seq_len          [[buffer(4)]],
    constant uint &conv_dim         [[buffer(5)]],
    constant uint &v_offset         [[buffer(6)]],
    constant uint &v_dim            [[buffer(7)]],
    device float *state_out         [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint v_ch = gid.x;
    const uint t0 = gid.y * 8u;
    if (v_ch >= v_dim || t0 >= seq_len) {
        return;
    }
    const uint channel = v_offset + v_ch;
    const uint w_off = channel * 4u;
    const float4 w = float4(*(device const packed_float4 *)(weight + w_off));

    float h0, h1, h2;
    if (t0 == 0u) {
        const float4 s = float4(*(device const packed_float4 *)(state + w_off));
        h0 = s.y;
        h1 = s.z;
        h2 = s.w;
    } else {
        h0 = input[ulong(t0 - 3u) * ulong(conv_dim) + ulong(channel)];
        h1 = input[ulong(t0 - 2u) * ulong(conv_dim) + ulong(channel)];
        h2 = input[ulong(t0 - 1u) * ulong(conv_dim) + ulong(channel)];
    }

    const uint t_end = min(t0 + 8u, seq_len);
    for (uint t = t0; t < t_end; ++t) {
        const float h3 = input[ulong(t) * ulong(conv_dim) + ulong(channel)];
        const float value = ((h0 * w.x + h1 * w.y) + h2 * w.z) + h3 * w.w;
        v_out[ulong(t) * ulong(v_dim) + ulong(v_ch)] = value / (1.0f + exp(-value));
        if (t + 1u == seq_len) {
            *(device packed_float4 *)(state_out + w_off) = packed_float4(h0, h1, h2, h3);
        }
        h0 = h1;
        h1 = h2;
        h2 = h3;
    }
}

kernel void qwen35_deltanet_wy_qk_norm_32_f32(
    device const float *conv        [[buffer(0)]],
    device float *qk_norm           [[buffer(1)]],
    constant uint &seq_len          [[buffer(2)]],
    constant uint &n_k_heads        [[buffer(3)]],
    constant uint &n_v_heads        [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint C = 32;
    constexpr uint D = 128;
    const uint chunk = group / n_k_heads;
    const uint k_head = group % n_k_heads;
    const uint total_key_dim = n_k_heads * D;
    const uint conv_dim = total_key_dim * 2 + n_v_heads * D;
    const uint key0 = lane * 4;
    const ulong base_out = ulong(chunk * n_k_heads + k_head) * (2ul * C * D);
    const float q_inv_sqrt_d = rsqrt(float(D));

    for (uint t = sg; t < C; t += 4) {
        const uint tok = chunk * C + t;
        const ulong dst_q = base_out + ulong(t) * D + key0;
        const ulong dst_k = dst_q + ulong(C * D);
        if (tok < seq_len) {
            const ulong src = ulong(tok) * conv_dim + k_head * D + key0;
            const float4 q = float4(*(device const packed_float4 *)(conv + src));
            const float4 k = float4(*(device const packed_float4 *)(conv + src + total_key_dim));
            const float q_sum = simd_sum(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
            const float k_sum = simd_sum(k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w);
            const float q_scale = rsqrt(q_sum + 1.0e-12f) * q_inv_sqrt_d;
            const float k_scale = rsqrt(k_sum + 1.0e-12f);
            *(device packed_float4 *)(qk_norm + dst_q) =
                packed_float4(q.x * q_scale, q.y * q_scale, q.z * q_scale, q.w * q_scale);
            *(device packed_float4 *)(qk_norm + dst_k) =
                packed_float4(k.x * k_scale, k.y * k_scale, k.z * k_scale, k.w * k_scale);
        } else {
            *(device packed_float4 *)(qk_norm + dst_q) = packed_float4(0.0f);
            *(device packed_float4 *)(qk_norm + dst_k) = packed_float4(0.0f);
        }
    }
}

kernel void qwen35_deltanet_wy_prep_32_f32(
    device const float *conv        [[buffer(0)]],
    device const float *qk_norm     [[buffer(1)]],
    device const float *alpha_raw   [[buffer(2)]],
    device const float *beta_raw    [[buffer(3)]],
    device const float *a           [[buffer(4)]],
    device const float *dt_bias     [[buffer(5)]],
    device float *g_cum             [[buffer(6)]],
    device float *wu_w              [[buffer(7)]],
    device float *wu_u              [[buffer(8)]],
    constant uint &seq_len          [[buffer(9)]],
    constant uint &n_k_heads        [[buffer(10)]],
    constant uint &n_v_heads        [[buffer(11)]],
    constant uint &v_row_stride     [[buffer(12)]],
    constant uint &v_col_offset     [[buffer(13)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint C = 32;
    constexpr uint D = 128;
    constexpr uint S_STRIDE = 36;
    const uint chunk = group / n_v_heads;
    const uint head = group % n_v_heads;
    const uint qk_head = head % n_k_heads;
    const uint clen = min(C, seq_len - chunk * C);
    const uint total_key_dim = n_k_heads * D;
    const uint conv_dim = total_key_dim * 2 + n_v_heads * D;

    threadgroup float M[C][S_STRIDE];
    threadgroup float scratch[C][S_STRIDE];
    threadgroup float g_buf[C];
    threadgroup float beta_buf[C];

    if (sg == 0) {
        float g_val = 0.0f;
        if (lane < clen) {
            const uint tok = chunk * C + lane;
            const uint goff = tok * n_v_heads + head;
            beta_buf[lane] = 1.0f / (1.0f + exp(-beta_raw[goff]));
            const float dt = dinf_softplus(alpha_raw[goff] + dt_bias[head]);
            g_val = a[head] * dt;
        } else {
            beta_buf[lane] = 0.0f;
        }
        const float ps = simd_prefix_inclusive_sum(g_val);
        g_buf[lane] = ps;
        g_cum[(ulong(chunk) * n_v_heads + head) * C + lane] = ps;
    }

    device const float *K_ptr =
        qk_norm + ((ulong(chunk) * n_k_heads + qk_head) * 2ul + 1ul) * (C * D);

    // M = K @ K^T (lower triangle needed for A[r, c] with c < r).
    simdgroup_float8x8 acc[4];
    for (uint c = 0; c < 4; ++c) {
        acc[c] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    const uint row_base = sg * 8;
    for (uint k_strip = 0; k_strip < D; k_strip += 32) {
        for (uint i = tid; i < C * 8; i += 128) {
            const uint r = i >> 3;
            const uint c4 = (i & 7) << 2;
            const float4 v = float4(*(device const packed_float4 *)(K_ptr + r * D + k_strip + c4));
            scratch[r][c4 + 0] = v.x;
            scratch[r][c4 + 1] = v.y;
            scratch[r][c4 + 2] = v.z;
            scratch[r][c4 + 3] = v.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 ka;
            simdgroup_load(ka, &scratch[row_base][kk], S_STRIDE);
            for (uint cb = 0; cb <= sg; ++cb) {
                simdgroup_float8x8 kb;
                simdgroup_load(kb, &scratch[cb * 8][kk], S_STRIDE, ulong2(0), true);
                simdgroup_multiply_accumulate(acc[cb], ka, kb, acc[cb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint cb = 0; cb <= sg; ++cb) {
        simdgroup_store(acc[cb], &M[row_base][cb * 8], S_STRIDE);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Build A[r, c] = beta[r] * exp(G[r] - G[c]) * (K[r] . K[c]) for c < r.
    for (uint idx = tid; idx < C * C; idx += 128) {
        const uint r = idx >> 5;
        const uint c = idx & 31;
        if (c < r && r < clen) {
            M[r][c] = beta_buf[r] * exp(g_buf[r] - g_buf[c]) * M[r][c];
        } else if (c == r) {
            M[r][c] = 1.0f;
        } else {
            M[r][c] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Invert unit lower-triangular (I + A) in 3 block-doubling steps:
    // 1. Invert each 8x8 diagonal block independently (one simdgroup per block).
    {
        const uint b = sg * 8;
        for (uint r = 1; r < 8; ++r) {
            const float a_rc = (lane < r) ? M[b + r][b + lane] : 0.0f;
            float val = -a_rc;
            for (uint k = 1; k < r; ++k) {
                const float a_rk = simd_shuffle(a_rc, k);
                if (lane < k) {
                    val -= a_rk * M[b + k][b + lane];
                }
            }
            if (lane < r) {
                M[b + r][b + lane] = val;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Merge to two 16x16 blocks: T10 = -T11 @ A10 @ T00, T32 = -T33 @ A32 @ T22.
    if (sg == 0 || sg == 1) {
        const uint b0 = sg * 16;
        const uint b1 = b0 + 8;
        simdgroup_float8x8 t00, t11, a10, tmp;
        simdgroup_load(t00, &M[b0][b0], S_STRIDE);
        simdgroup_load(t11, &M[b1][b1], S_STRIDE);
        simdgroup_load(a10, &M[b1][b0], S_STRIDE);
        simdgroup_multiply(tmp, a10, t00);
        simdgroup_store(tmp, &scratch[0][sg * 8], S_STRIDE);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 64; i += 32) {
            scratch[i >> 3][sg * 8 + (i & 7)] = -scratch[i >> 3][sg * 8 + (i & 7)];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_load(tmp, &scratch[0][sg * 8], S_STRIDE);
        simdgroup_multiply(a10, t11, tmp);
        simdgroup_store(a10, &M[b1][b0], S_STRIDE);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Merge to full 32x32: T_lo = -T_bot @ A_lo @ T_top (4 SGs, one 8x8 block each).
    {
        const uint br = sg >> 1;
        const uint bc = sg & 1;
        simdgroup_float8x8 a0, a1, t0, t1, tmp;
        simdgroup_load(a0, &M[16 + br * 8][0], S_STRIDE);
        simdgroup_load(a1, &M[16 + br * 8][8], S_STRIDE);
        simdgroup_load(t0, &M[0][bc * 8], S_STRIDE);
        simdgroup_load(t1, &M[8][bc * 8], S_STRIDE);
        simdgroup_multiply(tmp, a0, t0);
        simdgroup_multiply_accumulate(tmp, a1, t1, tmp);
        simdgroup_store(tmp, &scratch[br * 8][bc * 8], S_STRIDE);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < 16 * 16; i += 128) {
        const uint r = i >> 4;
        const uint c = i & 15;
        scratch[r][c] = -scratch[r][c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint br = sg >> 1;
        const uint bc = sg & 1;
        simdgroup_float8x8 tb0, tb1, n0, n1, res;
        simdgroup_load(tb0, &M[16 + br * 8][16], S_STRIDE);
        simdgroup_load(tb1, &M[16 + br * 8][24], S_STRIDE);
        simdgroup_load(n0, &scratch[0][bc * 8], S_STRIDE);
        simdgroup_load(n1, &scratch[8][bc * 8], S_STRIDE);
        simdgroup_multiply(res, tb0, n0);
        simdgroup_multiply_accumulate(res, tb1, n1, res);
        simdgroup_store(res, &M[16 + br * 8][bc * 8], S_STRIDE);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *W_out = wu_w + (ulong(chunk) * n_v_heads + head) * (C * D);
    device float *U_out = wu_u + (ulong(chunk) * n_v_heads + head) * (C * D);

    // W = T @ (beta * exp(G) * K) and U = T @ (beta * V), 32 output cols per strip.
    for (uint col_strip = 0; col_strip < D; col_strip += 32) {
        for (uint i = tid; i < C * 8; i += 128) {
            const uint r = i >> 3;
            const uint c4 = (i & 7) << 2;
            if (r < clen) {
                const float scale = beta_buf[r] * exp(g_buf[r]);
                const float4 kv =
                    float4(*(device const packed_float4 *)(K_ptr + r * D + col_strip + c4));
                scratch[r][c4 + 0] = kv.x * scale;
                scratch[r][c4 + 1] = kv.y * scale;
                scratch[r][c4 + 2] = kv.z * scale;
                scratch[r][c4 + 3] = kv.w * scale;
            } else {
                scratch[r][c4 + 0] = 0.0f;
                scratch[r][c4 + 1] = 0.0f;
                scratch[r][c4 + 2] = 0.0f;
                scratch[r][c4 + 3] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 w_acc[4];
        for (uint cb = 0; cb < 4; ++cb) {
            w_acc[cb] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
        for (uint kk = 0; kk <= row_base; kk += 8) {
            simdgroup_float8x8 ta;
            simdgroup_load(ta, &M[row_base][kk], S_STRIDE);
            for (uint cb = 0; cb < 4; ++cb) {
                simdgroup_float8x8 tb;
                simdgroup_load(tb, &scratch[kk][cb * 8], S_STRIDE);
                simdgroup_multiply_accumulate(w_acc[cb], ta, tb, w_acc[cb]);
            }
        }
        for (uint cb = 0; cb < 4; ++cb) {
            simdgroup_store(w_acc[cb], W_out + row_base * D + col_strip + cb * 8, D);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < C * 8; i += 128) {
            const uint r = i >> 3;
            const uint c4 = (i & 7) << 2;
            if (r < clen) {
                const float scale = beta_buf[r];
                const ulong v_off = ulong(chunk * C + r) * ulong(v_row_stride)
                    + ulong(v_col_offset) + head * D + col_strip + c4;
                const float4 vv = float4(*(device const packed_float4 *)(conv + v_off));
                scratch[r][c4 + 0] = vv.x * scale;
                scratch[r][c4 + 1] = vv.y * scale;
                scratch[r][c4 + 2] = vv.z * scale;
                scratch[r][c4 + 3] = vv.w * scale;
            } else {
                scratch[r][c4 + 0] = 0.0f;
                scratch[r][c4 + 1] = 0.0f;
                scratch[r][c4 + 2] = 0.0f;
                scratch[r][c4 + 3] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 u_acc[4];
        for (uint cb = 0; cb < 4; ++cb) {
            u_acc[cb] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
        for (uint kk = 0; kk <= row_base; kk += 8) {
            simdgroup_float8x8 ta;
            simdgroup_load(ta, &M[row_base][kk], S_STRIDE);
            for (uint cb = 0; cb < 4; ++cb) {
                simdgroup_float8x8 tb;
                simdgroup_load(tb, &scratch[kk][cb * 8], S_STRIDE);
                simdgroup_multiply_accumulate(u_acc[cb], ta, tb, u_acc[cb]);
            }
        }
        for (uint cb = 0; cb < 4; ++cb) {
            simdgroup_store(u_acc[cb], U_out + row_base * D + col_strip + cb * 8, D);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 64-TG (2 TGs/head, V_TILE=64, 8 SGs = 256 threads/TG, 13.5 KB SRAM) chunkwise WY state scan.
// Keeps SRAM <= 16 KB for 2-TG/core occupancy so all 64 TGs schedule in fewer waves,
// halves W/Q/K global loads vs 4 TGs/head, and groups GQA heads sharing Q/K for L2 reuse.
kernel void qwen35_deltanet_wy_state_32_f32(
    device const float *state       [[buffer(0)]],
    device const float *qk_norm     [[buffer(1)]],
    device const float *g_cum       [[buffer(2)]],
    device const float *wu_w        [[buffer(3)]],
    device float *wu_u              [[buffer(4)]],
    device float *y_out             [[buffer(5)]],
    device float *state_out         [[buffer(6)]],
    constant uint &seq_len          [[buffer(7)]],
    constant uint &n_k_heads        [[buffer(8)]],
    constant uint &n_v_heads        [[buffer(9)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint C = 32;
    constexpr uint D = 128;
    constexpr uint A_STRIDE = 36;
    constexpr uint B_STRIDE = 68;
    const uint heads_per_key = n_v_heads / n_k_heads;
    const uint tg_per_k = heads_per_key * 2u;
    const uint qk_head = group / tg_per_k;
    const uint rem = group - qk_head * tg_per_k;
    const uint head = qk_head + (rem >> 1) * n_k_heads;
    const uint v_base = (rem & 1u) * 64u;
    const uint v_sg = v_base + sg * 8u;
    const uint total_value_dim = n_v_heads * D;
    const uint num_chunks = (seq_len + C - 1u) / C;

    // Each simdgroup keeps its [128, 8] slice of S resident in registers.
    simdgroup_float8x8 S[16];
    const ulong state_head_off = ulong(head) * (D * D);
    for (uint kb = 0; kb < 16; ++kb) {
        simdgroup_load(S[kb], state + state_head_off + (kb * 8u) * D + v_sg, D);
    }

    threadgroup float A_tg[C][A_STRIDE];
    threadgroup float B_tg[C][B_STRIDE];
    threadgroup float eg_buf[C];
    threadgroup float eg_end_buf[C];
    threadgroup float diag[8][8];

    const uint ar = tid >> 3;
    const uint ac4 = (tid & 7u) << 2;

    for (uint c = 0; c < num_chunks; ++c) {
        const uint clen = min(C, seq_len - c * C);
        if (sg == 0) {
            const float g_val = g_cum[(ulong(c) * n_v_heads + head) * C + lane];
            const float g_end = simd_shuffle(g_val, clen - 1u);
            eg_buf[lane] = (lane < clen) ? exp(g_val) : 0.0f;
            eg_end_buf[lane] = (lane < clen) ? exp(g_end - g_val) : 0.0f;
            const float e_end = exp(g_end);
            if (lane < 8u) {
                for (uint dc = 0; dc < 8u; ++dc) {
                    diag[lane][dc] = (lane == dc) ? e_end : 0.0f;
                }
            }
        }

        const ulong ch_off = (ulong(c) * n_v_heads + head) * (C * D);
        device const float *W_ptr = wu_w + ch_off;
        device float *U_ptr = wu_u + ch_off;
        const ulong qk_off = (ulong(c) * n_k_heads + qk_head) * (2ul * C * D);
        device const float *Q_ptr = qk_norm + qk_off;
        device const float *K_ptr = Q_ptr + (C * D);

        // 1. V_new = U - W @ S (256 threads load [32, 32] in 1 float4/thread).
        simdgroup_float8x8 ws[4];
        for (uint t8 = 0; t8 < 4; ++t8) {
            ws[t8] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
        for (uint k_strip = 0; k_strip < D; k_strip += 32u) {
            const float4 wv =
                float4(*(device const packed_float4 *)(W_ptr + ar * D + k_strip + ac4));
            A_tg[ar][ac4 + 0u] = wv.x;
            A_tg[ar][ac4 + 1u] = wv.y;
            A_tg[ar][ac4 + 2u] = wv.z;
            A_tg[ar][ac4 + 3u] = wv.w;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kb = 0; kb < 4; ++kb) {
                const uint s_idx = (k_strip >> 3) + kb;
                for (uint t8 = 0; t8 < 4; ++t8) {
                    simdgroup_float8x8 wm;
                    simdgroup_load(wm, &A_tg[t8 * 8u][kb * 8u], A_STRIDE);
                    simdgroup_multiply_accumulate(ws[t8], wm, S[s_idx], ws[t8]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint t8 = 0; t8 < 4; ++t8) {
            simdgroup_store(ws[t8], &B_tg[t8 * 8u][sg * 8u], B_STRIDE);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < C * 16u; i += 256u) {
            const uint r = i >> 4;
            const uint c4 = (i & 15u) << 2;
            if (r < clen) {
                const float4 uv =
                    float4(*(device const packed_float4 *)(U_ptr + r * D + v_base + c4));
                const float4 vn = float4(
                    uv.x - B_tg[r][c4 + 0u],
                    uv.y - B_tg[r][c4 + 1u],
                    uv.z - B_tg[r][c4 + 2u],
                    uv.w - B_tg[r][c4 + 3u]);
                B_tg[r][c4 + 0u] = vn.x;
                B_tg[r][c4 + 1u] = vn.y;
                B_tg[r][c4 + 2u] = vn.z;
                B_tg[r][c4 + 3u] = vn.w;
                *(device packed_float4 *)(U_ptr + r * D + v_base + c4) =
                    packed_float4(vn.x, vn.y, vn.z, vn.w);
            } else {
                B_tg[r][c4 + 0u] = 0.0f;
                B_tg[r][c4 + 1u] = 0.0f;
                B_tg[r][c4 + 2u] = 0.0f;
                B_tg[r][c4 + 3u] = 0.0f;
                *(device packed_float4 *)(U_ptr + r * D + v_base + c4) = packed_float4(0.0f);
            }
        }
        // Overlap k_strip=0 of Q*eg into A_tg before the barrier.
        if (ar < clen) {
            const float eg = eg_buf[ar];
            const float4 qv = float4(*(device const packed_float4 *)(Q_ptr + ar * D + ac4));
            A_tg[ar][ac4 + 0u] = qv.x * eg;
            A_tg[ar][ac4 + 1u] = qv.y * eg;
            A_tg[ar][ac4 + 2u] = qv.z * eg;
            A_tg[ar][ac4 + 3u] = qv.w * eg;
        } else {
            A_tg[ar][ac4 + 0u] = 0.0f;
            A_tg[ar][ac4 + 1u] = 0.0f;
            A_tg[ar][ac4 + 2u] = 0.0f;
            A_tg[ar][ac4 + 3u] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. O_inter = (Q * exp(G)) @ S.
        simdgroup_float8x8 oi[4];
        for (uint t8 = 0; t8 < 4; ++t8) {
            oi[t8] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
        for (uint k_strip = 0; k_strip < D; k_strip += 32u) {
            if (k_strip > 0u) {
                if (ar < clen) {
                    const float eg = eg_buf[ar];
                    const float4 qv =
                        float4(*(device const packed_float4 *)(Q_ptr + ar * D + k_strip + ac4));
                    A_tg[ar][ac4 + 0u] = qv.x * eg;
                    A_tg[ar][ac4 + 1u] = qv.y * eg;
                    A_tg[ar][ac4 + 2u] = qv.z * eg;
                    A_tg[ar][ac4 + 3u] = qv.w * eg;
                } else {
                    A_tg[ar][ac4 + 0u] = 0.0f;
                    A_tg[ar][ac4 + 1u] = 0.0f;
                    A_tg[ar][ac4 + 2u] = 0.0f;
                    A_tg[ar][ac4 + 3u] = 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint kb = 0; kb < 4; ++kb) {
                const uint s_idx = (k_strip >> 3) + kb;
                for (uint t8 = 0; t8 < 4; ++t8) {
                    simdgroup_float8x8 qm;
                    simdgroup_load(qm, &A_tg[t8 * 8u][kb * 8u], A_STRIDE);
                    simdgroup_multiply_accumulate(oi[t8], qm, S[s_idx], oi[t8]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (clen == C) {
            for (uint t8 = 0; t8 < 4; ++t8) {
                const ulong y_off =
                    ulong(c * C + t8 * 8u) * total_value_dim + head * D + v_sg;
                simdgroup_store(oi[t8], y_out + y_off, total_value_dim);
            }
        } else {
            for (uint half_v = 0; half_v < 2; ++half_v) {
                if ((sg >> 2) == half_v) {
                    for (uint t8 = 0; t8 < 4; ++t8) {
                        simdgroup_store(oi[t8], &A_tg[t8 * 8u][(sg & 3u) * 8u], A_STRIDE);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (ar < clen) {
                    const ulong y_off = ulong(c * C + ar) * total_value_dim
                        + head * D + v_base + half_v * 32u + ac4;
                    *(device packed_float4 *)(y_out + y_off) = packed_float4(
                        A_tg[ar][ac4 + 0u], A_tg[ar][ac4 + 1u],
                        A_tg[ar][ac4 + 2u], A_tg[ar][ac4 + 3u]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // 3. S = exp(G_end) * S + (K * exp(G_end - G))^T @ V_new.
        simdgroup_float8x8 dmat;
        simdgroup_load(dmat, &diag[0][0], 8);
        for (uint kb = 0; kb < 16; ++kb) {
            simdgroup_multiply(S[kb], S[kb], dmat);
        }
        for (uint k_strip = 0; k_strip < D; k_strip += 32u) {
            if (ar < clen) {
                const float eg = eg_end_buf[ar];
                const float4 kv =
                    float4(*(device const packed_float4 *)(K_ptr + ar * D + k_strip + ac4));
                A_tg[ar][ac4 + 0u] = kv.x * eg;
                A_tg[ar][ac4 + 1u] = kv.y * eg;
                A_tg[ar][ac4 + 2u] = kv.z * eg;
                A_tg[ar][ac4 + 3u] = kv.w * eg;
            } else {
                A_tg[ar][ac4 + 0u] = 0.0f;
                A_tg[ar][ac4 + 1u] = 0.0f;
                A_tg[ar][ac4 + 2u] = 0.0f;
                A_tg[ar][ac4 + 3u] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint t8 = 0; t8 < 4; ++t8) {
                simdgroup_float8x8 vn_mat;
                simdgroup_load(vn_mat, &B_tg[t8 * 8u][sg * 8u], B_STRIDE);
                for (uint kb = 0; kb < 4; ++kb) {
                    simdgroup_float8x8 kt_mat;
                    simdgroup_load(kt_mat, &A_tg[t8 * 8u][kb * 8u], A_STRIDE, ulong2(0), true);
                    simdgroup_multiply_accumulate(
                        S[(k_strip >> 3) + kb], kt_mat, vn_mat, S[(k_strip >> 3) + kb]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint kb = 0; kb < 16; ++kb) {
        simdgroup_store(S[kb], state_out + state_head_off + (kb * 8u) * D + v_sg, D);
    }
}

kernel void qwen35_deltanet_wy_intra_32_f32(
    device const float *qk_norm     [[buffer(0)]],
    device const float *g_cum       [[buffer(1)]],
    device const float *v_new       [[buffer(2)]],
    device float *y_out             [[buffer(3)]],
    constant uint &seq_len          [[buffer(4)]],
    constant uint &n_k_heads        [[buffer(5)]],
    constant uint &n_v_heads        [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint C = 32;
    constexpr uint D = 128;
    constexpr uint S_STRIDE = 36;
    const uint chunk = group / n_v_heads;
    const uint head = group % n_v_heads;
    const uint qk_head = head % n_k_heads;
    const uint clen = min(C, seq_len - chunk * C);
    const uint total_value_dim = n_v_heads * D;

    threadgroup float P[C][S_STRIDE];
    threadgroup float scratch[C][S_STRIDE];
    threadgroup float g_buf[C];

    if (tid < C) {
        g_buf[tid] = g_cum[(ulong(chunk) * n_v_heads + head) * C + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong qk_off = (ulong(chunk) * n_k_heads + qk_head) * (2ul * C * D);
    device const float *Q_ptr = qk_norm + qk_off;
    device const float *K_ptr = Q_ptr + (C * D);
    device const float *VN_ptr = v_new + (ulong(chunk) * n_v_heads + head) * (C * D);

    // P = Q @ K^T (lower triangle + diagonal: c <= r), reusing P as K staging tile.
    simdgroup_float8x8 acc[4];
    for (uint c = 0; c < 4; ++c) {
        acc[c] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    const uint row_base = sg * 8;
    for (uint k_strip = 0; k_strip < D; k_strip += 32) {
        for (uint i = tid; i < C * 8; i += 128) {
            const uint r = i >> 3;
            const uint c4 = (i & 7) << 2;
            const float4 qv = float4(*(device const packed_float4 *)(Q_ptr + r * D + k_strip + c4));
            const float4 kv = float4(*(device const packed_float4 *)(K_ptr + r * D + k_strip + c4));
            scratch[r][c4 + 0] = qv.x;
            scratch[r][c4 + 1] = qv.y;
            scratch[r][c4 + 2] = qv.z;
            scratch[r][c4 + 3] = qv.w;
            P[r][c4 + 0] = kv.x;
            P[r][c4 + 1] = kv.y;
            P[r][c4 + 2] = kv.z;
            P[r][c4 + 3] = kv.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 qa;
            simdgroup_load(qa, &scratch[row_base][kk], S_STRIDE);
            for (uint cb = 0; cb <= sg; ++cb) {
                simdgroup_float8x8 kb;
                simdgroup_load(kb, &P[cb * 8][kk], S_STRIDE, ulong2(0), true);
                simdgroup_multiply_accumulate(acc[cb], qa, kb, acc[cb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint cb = 0; cb <= sg; ++cb) {
        simdgroup_store(acc[cb], &P[row_base][cb * 8], S_STRIDE);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < C * C; idx += 128) {
        const uint r = idx >> 5;
        const uint c = idx & 31;
        if (c <= r && r < clen) {
            P[r][c] = exp(g_buf[r] - g_buf[c]) * P[r][c];
        } else {
            P[r][c] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // y_out += P @ V_new (lower-triangular P, 32 columns per strip).
    for (uint col_strip = 0; col_strip < D; col_strip += 32) {
        for (uint i = tid; i < C * 8; i += 128) {
            const uint r = i >> 3;
            const uint c4 = (i & 7) << 2;
            const float4 vv =
                float4(*(device const packed_float4 *)(VN_ptr + r * D + col_strip + c4));
            scratch[r][c4 + 0] = vv.x;
            scratch[r][c4 + 1] = vv.y;
            scratch[r][c4 + 2] = vv.z;
            scratch[r][c4 + 3] = vv.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 o_acc[4];
        for (uint cb = 0; cb < 4; ++cb) {
            o_acc[cb] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
        for (uint kk = 0; kk <= row_base; kk += 8) {
            simdgroup_float8x8 pa;
            simdgroup_load(pa, &P[row_base][kk], S_STRIDE);
            for (uint cb = 0; cb < 4; ++cb) {
                simdgroup_float8x8 vb;
                simdgroup_load(vb, &scratch[kk][cb * 8], S_STRIDE);
                simdgroup_multiply_accumulate(o_acc[cb], pa, vb, o_acc[cb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint cb = 0; cb < 4; ++cb) {
            simdgroup_store(o_acc[cb], &scratch[row_base][cb * 8], S_STRIDE);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < C * 8; i += 128) {
            const uint r = i >> 3;
            const uint c4 = (i & 7) << 2;
            if (r < clen) {
                const ulong y_off =
                    ulong(chunk * C + r) * total_value_dim + head * D + col_strip + c4;
                const float4 prev = float4(*(device const packed_float4 *)(y_out + y_off));
                *(device packed_float4 *)(y_out + y_off) = packed_float4(
                    prev.x + scratch[r][c4 + 0],
                    prev.y + scratch[r][c4 + 1],
                    prev.z + scratch[r][c4 + 2],
                    prev.w + scratch[r][c4 + 3]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Fused intra-chunk WY output + per-head RMSNorm + SiLU/Sigmoid(gate) -> F16.
// Keeps combined y = O_inter + P @ V_new in registers (float4 y_reg[8]) so y_out
// is read-only and never written/re-read through DRAM.
kernel void qwen35_deltanet_wy_intra_32_gated_f16(
    device const float *qk_norm     [[buffer(0)]],
    device const float *g_cum       [[buffer(1)]],
    device const float *v_new       [[buffer(2)]],
    device const float *y_out       [[buffer(3)]],
    device const float *gate        [[buffer(4)]],
    device const float *norm_weight [[buffer(5)]],
    device half *gated_f16_out      [[buffer(6)]],
    constant uint &seq_len          [[buffer(7)]],
    constant uint &n_k_heads        [[buffer(8)]],
    constant uint &n_v_heads        [[buffer(9)]],
    constant float &norm_eps        [[buffer(10)]],
    constant uint &gate_mode        [[buffer(11)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint C = 32;
    constexpr uint D = 128;
    constexpr uint S_STRIDE = 36;
    const uint chunk = group / n_v_heads;
    const uint head = group % n_v_heads;
    const uint qk_head = head % n_k_heads;
    const uint clen = min(C, seq_len - chunk * C);
    const uint total_value_dim = n_v_heads * D;

    threadgroup float P[C][S_STRIDE];
    threadgroup float scratch[C][S_STRIDE];
    threadgroup float g_buf[C];
    threadgroup float sum_sq[C];

    if (tid < C) {
        g_buf[tid] = g_cum[(ulong(chunk) * n_v_heads + head) * C + tid];
        sum_sq[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong qk_off = (ulong(chunk) * n_k_heads + qk_head) * (2ul * C * D);
    device const float *Q_ptr = qk_norm + qk_off;
    device const float *K_ptr = Q_ptr + (C * D);
    device const float *VN_ptr = v_new + (ulong(chunk) * n_v_heads + head) * (C * D);

    // P = Q @ K^T (lower triangle + diagonal: c <= r), reusing P as K staging tile.
    simdgroup_float8x8 acc[4];
    for (uint c = 0; c < 4; ++c) {
        acc[c] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    const uint row_base = sg * 8;
    for (uint k_strip = 0; k_strip < D; k_strip += 32) {
        for (uint i = tid; i < C * 8; i += 128) {
            const uint r = i >> 3;
            const uint c4 = (i & 7) << 2;
            const float4 qv = float4(*(device const packed_float4 *)(Q_ptr + r * D + k_strip + c4));
            const float4 kv = float4(*(device const packed_float4 *)(K_ptr + r * D + k_strip + c4));
            scratch[r][c4 + 0] = qv.x;
            scratch[r][c4 + 1] = qv.y;
            scratch[r][c4 + 2] = qv.z;
            scratch[r][c4 + 3] = qv.w;
            P[r][c4 + 0] = kv.x;
            P[r][c4 + 1] = kv.y;
            P[r][c4 + 2] = kv.z;
            P[r][c4 + 3] = kv.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 qa;
            simdgroup_load(qa, &scratch[row_base][kk], S_STRIDE);
            for (uint cb = 0; cb <= sg; ++cb) {
                simdgroup_float8x8 kb;
                simdgroup_load(kb, &P[cb * 8][kk], S_STRIDE, ulong2(0), true);
                simdgroup_multiply_accumulate(acc[cb], qa, kb, acc[cb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint cb = 0; cb <= sg; ++cb) {
        simdgroup_store(acc[cb], &P[row_base][cb * 8], S_STRIDE);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < C * C; idx += 128) {
        const uint r = idx >> 5;
        const uint c = idx & 31;
        if (c <= r && r < clen) {
            P[r][c] = exp(g_buf[r] - g_buf[c]) * P[r][c];
        } else {
            P[r][c] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Combine y = O_inter + P @ V_new across 4 strips in registers while accumulating row sum_sq.
    float4 y_reg[8];
    for (uint strip = 0; strip < 4; ++strip) {
        const uint col_strip = strip * 32u;
        for (uint i = tid; i < C * 8; i += 128) {
            const uint r = i >> 3;
            const uint c4 = (i & 7) << 2;
            const float4 vv =
                float4(*(device const packed_float4 *)(VN_ptr + r * D + col_strip + c4));
            scratch[r][c4 + 0] = vv.x;
            scratch[r][c4 + 1] = vv.y;
            scratch[r][c4 + 2] = vv.z;
            scratch[r][c4 + 3] = vv.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 o_acc[4];
        for (uint cb = 0; cb < 4; ++cb) {
            o_acc[cb] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
        for (uint kk = 0; kk <= row_base; kk += 8) {
            simdgroup_float8x8 pa;
            simdgroup_load(pa, &P[row_base][kk], S_STRIDE);
            for (uint cb = 0; cb < 4; ++cb) {
                simdgroup_float8x8 vb;
                simdgroup_load(vb, &scratch[kk][cb * 8], S_STRIDE);
                simdgroup_multiply_accumulate(o_acc[cb], pa, vb, o_acc[cb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint cb = 0; cb < 4; ++cb) {
            simdgroup_store(o_acc[cb], &scratch[row_base][cb * 8], S_STRIDE);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint rep = 0; rep < 2; ++rep) {
            const uint i = tid + rep * 128u;
            const uint r = i >> 3;
            const uint c4 = (i & 7) << 2;
            float sq = 0.0f;
            float4 yv = float4(0.0f);
            if (r < clen) {
                const ulong y_off =
                    ulong(chunk * C + r) * total_value_dim + head * D + col_strip + c4;
                const float4 prev = float4(*(device const packed_float4 *)(y_out + y_off));
                yv = float4(
                    prev.x + scratch[r][c4 + 0],
                    prev.y + scratch[r][c4 + 1],
                    prev.z + scratch[r][c4 + 2],
                    prev.w + scratch[r][c4 + 3]);
                sq = yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w;
            }
            y_reg[strip * 2u + rep] = yv;
            sq += simd_shuffle_xor(sq, 4);
            sq += simd_shuffle_xor(sq, 2);
            sq += simd_shuffle_xor(sq, 1);
            if ((lane & 7) == 0 && r < clen) {
                sum_sq[r] += sq;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < clen) {
        sum_sq[tid] = rsqrt(sum_sq[tid] / float(D) + norm_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint rep = 0; rep < 2; ++rep) {
        const uint i = tid + rep * 128u;
        const uint r = i >> 3;
        const uint c4 = (i & 7) << 2;
        if (r < clen) {
            const float inv_rms = sum_sq[r];
            const ulong row_off = ulong(chunk * C + r) * total_value_dim + head * D;
            for (uint strip = 0; strip < 4; ++strip) {
                const uint col = strip * 32u + c4;
                const ulong off = row_off + col;
                const float4 yv = y_reg[strip * 2u + rep];
                const float4 gv = float4(*(device const packed_float4 *)(gate + off));
                const float4 wv = float4(*(device const packed_float4 *)(norm_weight + col));
                const float4 sig_g = 1.0f / (1.0f + exp(-gv));
                const float4 act_g = (gate_mode == 2u) ? sig_g : (gv * sig_g);
                const float4 res = (yv * inv_rms) * wv * act_g;
                *(device packed_half4 *)(gated_f16_out + off) =
                    packed_half4(half(res.x), half(res.y), half(res.z), half(res.w));
            }
        }
    }
}
"#,
);

static WY_CONV_QK_NORM_K4_PIPELINE: PipelineCache = OnceLock::new();
static WY_CONV_V_K4_PIPELINE: PipelineCache = OnceLock::new();
static WY_QK_NORM_PIPELINE: PipelineCache = OnceLock::new();
static WY_PREP_PIPELINE: PipelineCache = OnceLock::new();
static WY_STATE_PIPELINE: PipelineCache = OnceLock::new();
static WY_INTRA_PIPELINE: PipelineCache = OnceLock::new();
static WY_INTRA_GATED_F16_PIPELINE: PipelineCache = OnceLock::new();

fn wy_conv_k4_pipelines(
    device: &candle_core::MetalDevice,
) -> Option<(ComputePipeline, ComputePipeline)> {
    let qk = named_pipeline_from_source(
        device,
        "qwen35_deltanet_wy_conv_qk_norm_k4_32_f32",
        &WY_CONV_QK_NORM_K4_PIPELINE,
        WY_PREFILL_MSL,
    )
    .ok()?;
    let v = named_pipeline_from_source(
        device,
        "qwen35_conv_scan_v_2d_k4_f32",
        &WY_CONV_V_K4_PIPELINE,
        WY_PREFILL_MSL,
    )
    .ok()?;
    (qk.max_total_threads_per_threadgroup() >= 128 && v.max_total_threads_per_threadgroup() >= 128)
        .then_some((qk, v))
}

type WyPipelines = (
    ComputePipeline,
    ComputePipeline,
    ComputePipeline,
    ComputePipeline,
    ComputePipeline,
);

fn wy_prefill_pipelines(device: &candle_core::MetalDevice) -> Option<WyPipelines> {
    if !device
        .metal_device()
        .as_ref()
        .supportsFamily(MTLGPUFamily::Apple7)
    {
        return None;
    }
    let max_tg_mem = device.metal_device().as_ref().maxThreadgroupMemoryLength();
    let qk = named_pipeline_from_source(
        device,
        "qwen35_deltanet_wy_qk_norm_32_f32",
        &WY_QK_NORM_PIPELINE,
        WY_PREFILL_MSL,
    )
    .ok()?;
    let prep = named_pipeline_from_source(
        device,
        "qwen35_deltanet_wy_prep_32_f32",
        &WY_PREP_PIPELINE,
        WY_PREFILL_MSL,
    )
    .ok()?;
    let state = named_pipeline_from_source(
        device,
        "qwen35_deltanet_wy_state_32_f32",
        &WY_STATE_PIPELINE,
        WY_PREFILL_MSL,
    )
    .ok()?;
    let intra = named_pipeline_from_source(
        device,
        "qwen35_deltanet_wy_intra_32_f32",
        &WY_INTRA_PIPELINE,
        WY_PREFILL_MSL,
    )
    .ok()?;
    let intra_gated_f16 = named_pipeline_from_source(
        device,
        "qwen35_deltanet_wy_intra_32_gated_f16",
        &WY_INTRA_GATED_F16_PIPELINE,
        WY_PREFILL_MSL,
    )
    .ok()?;
    if [&qk, &prep, &state, &intra, &intra_gated_f16]
        .iter()
        .all(|p| {
            p.max_total_threads_per_threadgroup() >= 128
                && p.as_ref().staticThreadgroupMemoryLength() <= max_tg_mem
        })
        && state.max_total_threads_per_threadgroup() >= 256
    {
        Some((qk, prep, state, intra, intra_gated_f16))
    } else {
        None
    }
}

/// The prep and scan pipelines of the split on-chip prefill, when available.
fn prepped_prefill_pipelines(
    device: &candle_core::MetalDevice,
) -> Option<(ComputePipeline, ComputePipeline)> {
    let prep = named_pipeline_from_source(
        device,
        "qwen35_deltanet_prefill_prep_128_f32",
        &DELTANET_PREFILL_PREP_PIPELINE,
        ONCHIP_PREFILL_MSL,
    )
    .ok()?;
    let scan = named_pipeline_from_source(
        device,
        "qwen35_deltanet_prefill_onchip_prepped_128_f32",
        &DELTANET_PREPPED_SCAN_PIPELINE,
        ONCHIP_PREFILL_MSL,
    )
    .ok()?;
    (scan.max_total_threads_per_threadgroup() >= 128).then_some((prep, scan))
}

type PipelineCache = OnceLock<Mutex<HashMap<DeviceId, ComputePipeline>>>;

static DELTANET_PIPELINE: PipelineCache = OnceLock::new();
static FUSED_DECODE_PIPELINE: PipelineCache = OnceLock::new();
static FUSED_DECODE_128_PIPELINE: PipelineCache = OnceLock::new();
static BATCH_DECODE_128_PIPELINE: PipelineCache = OnceLock::new();
static CONV_SCAN_PIPELINE: PipelineCache = OnceLock::new();
static CONV_SCAN_2D_PIPELINE: PipelineCache = OnceLock::new();
static CONV_SCAN_2D_K4_PIPELINE: PipelineCache = OnceLock::new();
static CONV_REPLAY_PIPELINE: PipelineCache = OnceLock::new();
static DELTANET_PREFILL_PIPELINE: PipelineCache = OnceLock::new();
static DELTANET_ONCHIP_PREFILL_PIPELINE: PipelineCache = OnceLock::new();
static DELTANET_ONCHIP_PREFILL_FALLBACK: OnceLock<Mutex<HashSet<DeviceId>>> = OnceLock::new();
static DELTANET_REPLAY_PIPELINE: PipelineCache = OnceLock::new();
static DELTANET_REPLAY_VEC4_PIPELINE: PipelineCache = OnceLock::new();

fn pipeline(device: &candle_core::MetalDevice) -> Result<ComputePipeline> {
    named_pipeline_from_source(
        device,
        "qwen35_deltanet_step_f32",
        &DELTANET_PIPELINE,
        DELTANET_MSL,
    )
}

fn named_pipeline(
    device: &candle_core::MetalDevice,
    name: &str,
    slot: &PipelineCache,
) -> Result<ComputePipeline> {
    named_pipeline_from_source(device, name, slot, DELTANET_MSL)
}

fn named_pipeline_from_source(
    device: &candle_core::MetalDevice,
    name: &str,
    slot: &PipelineCache,
    source: &str,
) -> Result<ComputePipeline> {
    let pipelines = slot.get_or_init(|| Mutex::new(HashMap::new()));
    let device_id = device.id();
    if let Some(pipeline) = pipelines.lock().unwrap().get(&device_id).cloned() {
        return Ok(pipeline);
    }

    let library = device
        .metal_device()
        .new_library_with_source(source, None)
        .map_err(candle_core::Error::wrap)?;
    let function = library
        .get_function(name, None)
        .map_err(candle_core::Error::wrap)?;
    let pipeline = device
        .metal_device()
        .new_compute_pipeline_state_with_function(&function)
        .map_err(candle_core::Error::wrap)?;
    let mut pipelines = pipelines.lock().unwrap();
    Ok(pipelines.entry(device_id).or_insert(pipeline).clone())
}

fn onchip_prefill_pipeline(device: &candle_core::MetalDevice) -> Result<Option<ComputePipeline>> {
    let fallback_devices =
        DELTANET_ONCHIP_PREFILL_FALLBACK.get_or_init(|| Mutex::new(HashSet::new()));
    onchip_prefill_pipeline_with_cache(device, &DELTANET_ONCHIP_PREFILL_PIPELINE, fallback_devices)
}

fn onchip_prefill_pipeline_with_cache(
    device: &candle_core::MetalDevice,
    pipeline_slot: &PipelineCache,
    fallback_devices: &Mutex<HashSet<DeviceId>>,
) -> Result<Option<ComputePipeline>> {
    let device_id = device.id();
    if fallback_devices.lock().unwrap().contains(&device_id) {
        return Ok(None);
    }
    match named_pipeline_from_source(
        device,
        "qwen35_deltanet_prefill_onchip_128_f32",
        pipeline_slot,
        ONCHIP_PREFILL_MSL,
    ) {
        Ok(pipeline)
            if pipeline.max_total_threads_per_threadgroup() >= 128
                && pipeline.as_ref().staticThreadgroupMemoryLength()
                    <= device.metal_device().as_ref().maxThreadgroupMemoryLength() =>
        {
            Ok(Some(pipeline))
        }
        Ok(pipeline) => {
            fallback_devices.lock().unwrap().insert(device_id);
            tracing::warn!(
                max_threads = pipeline.max_total_threads_per_threadgroup(),
                scratch_bytes = pipeline.as_ref().staticThreadgroupMemoryLength(),
                max_scratch_bytes = device.metal_device().as_ref().maxThreadgroupMemoryLength(),
                "Qwen3.5 on-chip DeltaNet prefill disabled: Metal threadgroup limits are too small"
            );
            Ok(None)
        }
        Err(error) => {
            fallback_devices.lock().unwrap().insert(device_id);
            tracing::warn!(
                error = %error,
                "Qwen3.5 on-chip DeltaNet prefill unavailable; using generic Metal scan"
            );
            Ok(None)
        }
    }
}

pub(super) fn precompile(device: &Device) -> anyhow::Result<()> {
    if device.is_metal() {
        let device = device.as_metal_device()?;
        pipeline(device)?;
        named_pipeline(
            device,
            "qwen35_deltanet_decode_fused_f32",
            &FUSED_DECODE_PIPELINE,
        )?;
        named_pipeline(
            device,
            "qwen35_deltanet_decode_fused_128_f32",
            &FUSED_DECODE_128_PIPELINE,
        )?;
        named_pipeline(
            device,
            "qwen35_deltanet_decode_batch_128_f32",
            &BATCH_DECODE_128_PIPELINE,
        )?;
        named_pipeline(device, "qwen35_conv_scan_f32", &CONV_SCAN_PIPELINE)?;
        named_pipeline(device, "qwen35_conv_scan_2d_f32", &CONV_SCAN_2D_PIPELINE)?;
        named_pipeline(
            device,
            "qwen35_conv_scan_2d_k4_f32",
            &CONV_SCAN_2D_K4_PIPELINE,
        )?;
        named_pipeline(device, "qwen35_conv_replay_f32", &CONV_REPLAY_PIPELINE)?;
        named_pipeline(
            device,
            "qwen35_deltanet_prefill_f32",
            &DELTANET_PREFILL_PIPELINE,
        )?;
        // The model-shape specialization is best effort.  Its compile failure
        // must never prevent the generic Metal scan from being used.
        let _ = onchip_prefill_pipeline(device)?;
        let _ = wy_prefill_pipelines(device);
        let _ = wy_conv_k4_pipelines(device);
        named_pipeline(
            device,
            "qwen35_deltanet_replay_f32",
            &DELTANET_REPLAY_PIPELINE,
        )?;
        named_pipeline(
            device,
            "qwen35_deltanet_replay_vec4_f32",
            &DELTANET_REPLAY_VEC4_PIPELINE,
        )?;
    }
    Ok(())
}

struct ConvScan<'a> {
    weight: &'a Tensor,
    seq_len: usize,
    conv_dim: usize,
    kernel_size: usize,
    reuse_state_output: Option<std::sync::Arc<candle_metal_kernels::metal::Buffer>>,
    state_output: Mutex<Option<MetalStorage>>,
}

impl CustomOp2 for ConvScan<'_> {
    fn name(&self) -> &'static str {
        "qwen35-conv-scan"
    }

    fn cpu_fwd(
        &self,
        _input: &CpuStorage,
        _input_layout: &Layout,
        _state: &CpuStorage,
        _state_layout: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("qwen35-conv-scan is only dispatched on Metal")
    }

    fn metal_fwd(
        &self,
        input: &MetalStorage,
        input_layout: &Layout,
        state: &MetalStorage,
        state_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        for (name, storage, layout, expected) in [
            ("input", input, input_layout, self.seq_len * self.conv_dim),
            (
                "state",
                state,
                state_layout,
                self.conv_dim * self.kernel_size,
            ),
        ] {
            if storage.dtype() != DType::F32
                || !layout.is_contiguous()
                || layout.shape().elem_count() != expected
            {
                candle_core::bail!(
                    "{name} must be contiguous f32 with {expected} elements for Qwen3.5 conv scan"
                )
            }
        }
        let (weight_guard, weight_layout) = self.weight.storage_and_layout();
        let weight = metal_storage("weight", &weight_guard, weight_layout)?;
        if weight_layout.shape().elem_count() != self.conv_dim * self.kernel_size {
            candle_core::bail!("invalid Qwen3.5 conv weight shape")
        }

        let conv_elements = self.seq_len * self.conv_dim;
        let state_elements = self.conv_dim * self.kernel_size;
        let device = input.device();
        let output = device
            .new_buffer_builder()
            .with_size_for(conv_elements, DType::F32)
            .with_label("qwen35-conv-scan")
            .build()?;
        let state_output = match &self.reuse_state_output {
            Some(buf) => std::sync::Arc::clone(buf),
            None => device.new_private_buffer(state_elements, DType::F32, "qwen35-conv-state")?,
        };
        let use_2d_k4 = self.seq_len >= 16 && self.kernel_size == 4;
        let use_2d = self.seq_len >= 16;
        let pipeline = if use_2d_k4 {
            named_pipeline(
                device,
                "qwen35_conv_scan_2d_k4_f32",
                &CONV_SCAN_2D_K4_PIPELINE,
            )?
        } else if use_2d {
            named_pipeline(device, "qwen35_conv_scan_2d_f32", &CONV_SCAN_2D_PIPELINE)?
        } else {
            named_pipeline(device, "qwen35_conv_scan_f32", &CONV_SCAN_PIPELINE)?
        };
        let encoder = device.command_encoder()?;
        encoder.set_label("qwen35-conv-scan");
        encoder.set_compute_pipeline_state(&pipeline);
        let encoder_ref: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        let offset = |layout: &Layout| layout.start_offset() * DType::F32.size_in_bytes();
        encoder_ref.set_input_buffer(0, Some(input.buffer()), offset(input_layout));
        encoder_ref.set_input_buffer(1, Some(state.buffer()), offset(state_layout));
        encoder_ref.set_input_buffer(2, Some(weight.buffer()), offset(weight_layout));
        encoder_ref.set_output_buffer(3, Some(&output), 0);
        encoder_ref.set_bytes(4, &(self.seq_len as u32));
        encoder_ref.set_bytes(5, &(self.conv_dim as u32));
        encoder_ref.set_bytes(6, &(self.kernel_size as u32));
        encoder_ref.set_output_buffer(7, Some(&state_output), 0);
        if use_2d_k4 {
            let t_blocks = self.seq_len.div_ceil(8);
            encoder_ref.dispatch_threads(
                objc2_metal::MTLSize {
                    width: self.conv_dim,
                    height: t_blocks,
                    depth: 1,
                },
                objc2_metal::MTLSize {
                    width: self.conv_dim.min(64),
                    height: t_blocks.min(2),
                    depth: 1,
                },
            );
        } else if use_2d {
            encoder_ref.dispatch_threads(
                objc2_metal::MTLSize {
                    width: self.conv_dim,
                    height: self.seq_len,
                    depth: 1,
                },
                objc2_metal::MTLSize {
                    width: self.conv_dim.min(64),
                    height: self.seq_len.min(2),
                    depth: 1,
                },
            );
        } else {
            encoder_ref.dispatch_threads(
                objc2_metal::MTLSize {
                    width: self.conv_dim,
                    height: 1,
                    depth: 1,
                },
                candle_metal_kernels::utils::get_block_dims(self.conv_dim.min(256), 1, 1),
            );
        }
        drop(encoder);
        if super::profiling::region_profiling_enabled() {
            candle_metal_kernels::metal::arm_region_flush("q4.dn.conv");
            let _ = device.command_encoder();
        }

        *self
            .state_output
            .lock()
            .unwrap_or_else(|error| error.into_inner()) = Some(MetalStorage::new(
            state_output,
            device.clone(),
            state_elements,
            DType::F32,
        ));
        Ok((
            MetalStorage::new(output, device.clone(), conv_elements, DType::F32),
            Shape::from((self.seq_len, self.conv_dim)),
        ))
    }
}

type PrefillSideOutputs = (
    MetalStorage,
    Option<(MetalStorage, MetalStorage, MetalStorage)>,
    bool,
);

struct FusedWyConvK4<'a> {
    conv_state: &'a Tensor,
    conv_weight: &'a Tensor,
    reuse_conv_output: Option<std::sync::Arc<candle_metal_kernels::metal::Buffer>>,
}

struct DeltaNetPrefill<'a> {
    beta_raw: &'a Tensor,
    a: &'a Tensor,
    dt_bias: &'a Tensor,
    gate: Option<&'a Tensor>,
    norm_weight: Option<&'a Tensor>,
    norm_eps: f32,
    gate_mode: u32,
    seq_len: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    key_dim: usize,
    value_dim: usize,
    record_replay: bool,
    pool_replay_terms: bool,
    onchip_state: bool,
    reuse_state_output: Option<std::sync::Arc<candle_metal_kernels::metal::Buffer>>,
    /// When set, `conv` input to `metal_fwd` is raw `qkv` and the WY path runs
    /// fused `conv_v + wy_conv_qk_norm_k4` directly (skipping the 67 MB `conv`
    /// materialization and writing `conv_state_output` in place).
    fused_conv: Option<FusedWyConvK4<'a>>,
    conv_state_output: Mutex<Option<MetalStorage>>,
    side_outputs: Mutex<Option<PrefillSideOutputs>>,
}

impl CustomOp3 for DeltaNetPrefill<'_> {
    fn name(&self) -> &'static str {
        "qwen35-deltanet-prefill"
    }

    fn cpu_fwd(
        &self,
        _state: &CpuStorage,
        _state_layout: &Layout,
        _conv: &CpuStorage,
        _conv_layout: &Layout,
        _alpha_raw: &CpuStorage,
        _alpha_layout: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("qwen35-deltanet-prefill is only dispatched on Metal")
    }

    fn metal_fwd(
        &self,
        state: &MetalStorage,
        state_layout: &Layout,
        conv: &MetalStorage,
        conv_layout: &Layout,
        alpha_raw: &MetalStorage,
        alpha_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let total_key_dim = self.n_k_heads * self.key_dim;
        let total_value_dim = self.n_v_heads * self.value_dim;
        let conv_dim = total_key_dim * 2 + total_value_dim;
        let state_elements = self.n_v_heads * self.key_dim * self.value_dim;
        for (name, storage, layout, expected) in [
            ("state", state, state_layout, state_elements),
            ("conv", conv, conv_layout, self.seq_len * conv_dim),
            (
                "alpha_raw",
                alpha_raw,
                alpha_layout,
                self.seq_len * self.n_v_heads,
            ),
        ] {
            if storage.dtype() != DType::F32
                || !layout.is_contiguous()
                || layout.shape().elem_count() != expected
            {
                candle_core::bail!(
                    "{name} must be contiguous f32 with {expected} elements for Qwen3.5 prefill"
                )
            }
        }

        let (beta_guard, beta_layout) = self.beta_raw.storage_and_layout();
        let (a_guard, a_layout) = self.a.storage_and_layout();
        let (dt_guard, dt_layout) = self.dt_bias.storage_and_layout();
        let beta = metal_storage("beta_raw", &beta_guard, beta_layout)?;
        let a = metal_storage("a", &a_guard, a_layout)?;
        let dt = metal_storage("dt_bias", &dt_guard, dt_layout)?;
        if beta_layout.shape().elem_count() != self.seq_len * self.n_v_heads
            || a_layout.shape().elem_count() != self.n_v_heads
            || dt_layout.shape().elem_count() != self.n_v_heads
        {
            candle_core::bail!("invalid Qwen3.5 prefill gate shape")
        }

        let y_elements = self.seq_len * total_value_dim;
        let device = state.device();
        let y_output = device
            .new_buffer_builder()
            .with_size_for(y_elements, DType::F32)
            .with_label("qwen35-deltanet-prefill-y")
            .build()?;
        let state_output = match &self.reuse_state_output {
            Some(buf) => std::sync::Arc::clone(buf),
            None => {
                device.new_private_buffer(state_elements, DType::F32, "qwen35-deltanet-state")?
            }
        };
        let key_elements = self.seq_len * self.n_v_heads * self.key_dim;
        let delta_elements = self.seq_len * self.n_v_heads * self.value_dim;
        let decay_elements = self.seq_len * self.n_v_heads;
        let replay_buffers = if self.record_replay {
            if self.pool_replay_terms {
                Some((
                    device
                        .new_buffer_builder()
                        .with_size_for(key_elements, DType::F32)
                        .with_label("qwen35-deltanet-keys")
                        .build()?,
                    device
                        .new_buffer_builder()
                        .with_size_for(delta_elements, DType::F32)
                        .with_label("qwen35-deltanet-deltas")
                        .build()?,
                    device
                        .new_buffer_builder()
                        .with_size_for(decay_elements, DType::F32)
                        .with_label("qwen35-deltanet-decays")
                        .build()?,
                ))
            } else {
                Some((
                    device.new_private_buffer(key_elements, DType::F32, "qwen35-deltanet-keys")?,
                    device.new_private_buffer(
                        delta_elements,
                        DType::F32,
                        "qwen35-deltanet-deltas",
                    )?,
                    device.new_private_buffer(
                        decay_elements,
                        DType::F32,
                        "qwen35-deltanet-decays",
                    )?,
                ))
            }
        } else {
            None
        };
        let (keys_buf, deltas_buf, decays_buf) = match replay_buffers.as_ref() {
            Some((keys, deltas, decays)) => (keys, deltas, decays),
            None => (&y_output, &y_output, &y_output),
        };
        let requested_onchip = self.onchip_state && self.key_dim == 128 && self.value_dim == 128;
        let (pipeline, onchip) = if requested_onchip {
            if let Some(pipeline) = onchip_prefill_pipeline(device)? {
                (pipeline, true)
            } else {
                (
                    named_pipeline(
                        device,
                        "qwen35_deltanet_prefill_f32",
                        &DELTANET_PREFILL_PIPELINE,
                    )?,
                    false,
                )
            }
        } else {
            (
                named_pipeline(
                    device,
                    "qwen35_deltanet_prefill_f32",
                    &DELTANET_PREFILL_PIPELINE,
                )?,
                false,
            )
        };
        // Chunkwise WY parallel prefill for prompt chunks >= 64 tokens (without
        // replay recording): uses FP32 simdgroup_float8x8 matrix units with
        // 32-token chunks (<= 8.5 KiB TG mem, 3 TGs/core) and O(seq_len / 32)
        // register-resident state steps.
        let prep_offset = |layout: &Layout| layout.start_offset() * DType::F32.size_in_bytes();
        let heads_per_key = self.n_v_heads / self.n_k_heads.max(1);
        let mut fused_gated_f16_buf = None;
        if onchip
            && !self.record_replay
            && self.seq_len >= 64
            && self.n_k_heads > 0
            && self.n_v_heads.is_multiple_of(self.n_k_heads)
            && let Some((
                qk_pipeline,
                prep_pipeline,
                state_pipeline,
                intra_pipeline,
                intra_gated_f16_pipeline,
            )) = wy_prefill_pipelines(device)
        {
            const CHUNK: usize = 32;
            let num_chunks = self.seq_len.div_ceil(CHUNK);
            let qk_norm = device
                .new_buffer_builder()
                .with_size_for(num_chunks * self.n_k_heads * 2 * CHUNK * 128, DType::F32)
                .with_label("qwen35-deltanet-wy-qk")
                .build()?;
            let g_cum = device
                .new_buffer_builder()
                .with_size_for(num_chunks * self.n_v_heads * CHUNK, DType::F32)
                .with_label("qwen35-deltanet-wy-g")
                .build()?;
            let wu_w = device
                .new_buffer_builder()
                .with_size_for(num_chunks * self.n_v_heads * CHUNK * 128, DType::F32)
                .with_label("qwen35-deltanet-wy-w")
                .build()?;
            let wu_u = device
                .new_buffer_builder()
                .with_size_for(num_chunks * self.n_v_heads * CHUNK * 128, DType::F32)
                .with_label("qwen35-deltanet-wy-u")
                .build()?;

            let profile_wy = super::profiling::region_profiling_enabled();
            let mut encoder = device.command_encoder()?;
            encoder.set_label("qwen35-deltanet-wy-prefill");
            let conv_v_buf;
            let (v_buf_ref, v_buf_off, v_row_stride, v_col_offset) = if let Some(fc) =
                self.fused_conv.as_ref()
                && let Some((conv_qk_pipeline, conv_v_pipeline)) = wy_conv_k4_pipelines(device)
            {
                let (cs_guard, cs_layout) = fc.conv_state.storage_and_layout();
                let (cw_guard, cw_layout) = fc.conv_weight.storage_and_layout();
                let cs_storage = metal_storage("conv_state", &cs_guard, cs_layout)?;
                let cw_storage = metal_storage("conv_weight", &cw_guard, cw_layout)?;
                let conv_state_elements = conv_dim * 4;
                if cs_layout.shape().elem_count() != conv_state_elements
                    || cw_layout.shape().elem_count() != conv_state_elements
                {
                    candle_core::bail!("invalid Qwen3.5 fused WY conv shape")
                }
                let conv_state_out = match &fc.reuse_conv_output {
                    Some(buf) => std::sync::Arc::clone(buf),
                    None => device.new_private_buffer(
                        conv_state_elements,
                        DType::F32,
                        "qwen35-conv-state",
                    )?,
                };
                conv_v_buf = device
                    .new_buffer_builder()
                    .with_size_for(self.seq_len * total_value_dim, DType::F32)
                    .with_label("qwen35-deltanet-wy-conv-v")
                    .build()?;
                {
                    let e: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
                    let t_blocks = self.seq_len.div_ceil(8);
                    e.set_compute_pipeline_state(&conv_v_pipeline);
                    e.set_input_buffer(0, Some(conv.buffer()), prep_offset(conv_layout));
                    e.set_input_buffer(1, Some(cs_storage.buffer()), prep_offset(cs_layout));
                    e.set_input_buffer(2, Some(cw_storage.buffer()), prep_offset(cw_layout));
                    e.set_output_buffer(3, Some(&conv_v_buf), 0);
                    e.set_bytes(4, &(self.seq_len as u32));
                    e.set_bytes(5, &(conv_dim as u32));
                    e.set_bytes(6, &((2 * total_key_dim) as u32));
                    e.set_bytes(7, &(total_value_dim as u32));
                    e.set_output_buffer(8, Some(&conv_state_out), 0);
                    e.dispatch_threads(
                        objc2_metal::MTLSize {
                            width: total_value_dim,
                            height: t_blocks,
                            depth: 1,
                        },
                        objc2_metal::MTLSize {
                            width: total_value_dim.min(64),
                            height: t_blocks.min(2),
                            depth: 1,
                        },
                    );
                }
                if profile_wy {
                    drop(encoder);
                    candle_metal_kernels::metal::arm_region_flush("q4.dn.conv_v");
                    let _ = device.command_encoder();
                    encoder = device.command_encoder()?;
                    encoder.set_label("qwen35-deltanet-wy-conv-qk");
                }
                {
                    let e: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
                    e.set_compute_pipeline_state(&conv_qk_pipeline);
                    e.set_input_buffer(0, Some(conv.buffer()), prep_offset(conv_layout));
                    e.set_input_buffer(1, Some(cs_storage.buffer()), prep_offset(cs_layout));
                    e.set_input_buffer(2, Some(cw_storage.buffer()), prep_offset(cw_layout));
                    e.set_output_buffer(3, Some(&qk_norm), 0);
                    e.set_output_buffer(4, Some(&conv_state_out), 0);
                    e.set_bytes(5, &(self.seq_len as u32));
                    e.set_bytes(6, &(self.n_k_heads as u32));
                    e.set_bytes(7, &(self.n_v_heads as u32));
                    e.dispatch_thread_groups(
                        objc2_metal::MTLSize {
                            width: num_chunks * self.n_k_heads,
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
                if profile_wy {
                    drop(encoder);
                    candle_metal_kernels::metal::arm_region_flush("q4.dn.conv_qk");
                    let _ = device.command_encoder();
                    encoder = device.command_encoder()?;
                    encoder.set_label("qwen35-deltanet-wy-prep");
                }
                *self
                    .conv_state_output
                    .lock()
                    .unwrap_or_else(|error| error.into_inner()) = Some(MetalStorage::new(
                    conv_state_out,
                    device.clone(),
                    conv_state_elements,
                    DType::F32,
                ));
                (conv_v_buf.as_ref(), 0usize, total_value_dim as u32, 0u32)
            } else {
                {
                    let e: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
                    e.set_compute_pipeline_state(&qk_pipeline);
                    e.set_input_buffer(0, Some(conv.buffer()), prep_offset(conv_layout));
                    e.set_output_buffer(1, Some(&qk_norm), 0);
                    e.set_bytes(2, &(self.seq_len as u32));
                    e.set_bytes(3, &(self.n_k_heads as u32));
                    e.set_bytes(4, &(self.n_v_heads as u32));
                    e.dispatch_thread_groups(
                        objc2_metal::MTLSize {
                            width: num_chunks * self.n_k_heads,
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
                if profile_wy {
                    drop(encoder);
                    candle_metal_kernels::metal::arm_region_flush("q4.dn.wy_qk");
                    let _ = device.command_encoder();
                    encoder = device.command_encoder()?;
                    encoder.set_label("qwen35-deltanet-wy-prep");
                }
                (
                    conv.buffer(),
                    prep_offset(conv_layout),
                    conv_dim as u32,
                    (2 * total_key_dim) as u32,
                )
            };
            {
                let e: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
                e.set_compute_pipeline_state(&prep_pipeline);
                e.set_input_buffer(0, Some(v_buf_ref), v_buf_off);
                e.set_input_buffer(1, Some(&qk_norm), 0);
                e.set_input_buffer(2, Some(alpha_raw.buffer()), prep_offset(alpha_layout));
                e.set_input_buffer(3, Some(beta.buffer()), prep_offset(beta_layout));
                e.set_input_buffer(4, Some(a.buffer()), prep_offset(a_layout));
                e.set_input_buffer(5, Some(dt.buffer()), prep_offset(dt_layout));
                e.set_output_buffer(6, Some(&g_cum), 0);
                e.set_output_buffer(7, Some(&wu_w), 0);
                e.set_output_buffer(8, Some(&wu_u), 0);
                e.set_bytes(9, &(self.seq_len as u32));
                e.set_bytes(10, &(self.n_k_heads as u32));
                e.set_bytes(11, &(self.n_v_heads as u32));
                e.set_bytes(12, &v_row_stride);
                e.set_bytes(13, &v_col_offset);
                e.dispatch_thread_groups(
                    objc2_metal::MTLSize {
                        width: num_chunks * self.n_v_heads,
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
            if profile_wy {
                drop(encoder);
                candle_metal_kernels::metal::arm_region_flush("q4.dn.wy_prep");
                let _ = device.command_encoder();
                encoder = device.command_encoder()?;
                encoder.set_label("qwen35-deltanet-wy-state");
            }
            {
                let e: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
                e.set_compute_pipeline_state(&state_pipeline);
                e.set_input_buffer(0, Some(state.buffer()), prep_offset(state_layout));
                e.set_input_buffer(1, Some(&qk_norm), 0);
                e.set_input_buffer(2, Some(&g_cum), 0);
                e.set_input_buffer(3, Some(&wu_w), 0);
                e.set_output_buffer(4, Some(&wu_u), 0);
                e.set_output_buffer(5, Some(&y_output), 0);
                e.set_output_buffer(6, Some(&state_output), 0);
                e.set_bytes(7, &(self.seq_len as u32));
                e.set_bytes(8, &(self.n_k_heads as u32));
                e.set_bytes(9, &(self.n_v_heads as u32));
                e.dispatch_thread_groups(
                    objc2_metal::MTLSize {
                        width: self.n_v_heads * 2,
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
            if profile_wy {
                drop(encoder);
                candle_metal_kernels::metal::arm_region_flush("q4.dn.wy_state");
                let _ = device.command_encoder();
                encoder = device.command_encoder()?;
                encoder.set_label("qwen35-deltanet-wy-intra");
            }
            {
                let e: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
                if let (Some(gate_tensor), Some(norm_tensor)) = (self.gate, self.norm_weight) {
                    let (gate_guard, gate_layout) = gate_tensor.storage_and_layout();
                    let (norm_guard, norm_layout) = norm_tensor.storage_and_layout();
                    let gate_storage = metal_storage("gate", &gate_guard, gate_layout)?;
                    let norm_storage = metal_storage("norm_weight", &norm_guard, norm_layout)?;
                    if gate_layout.shape().elem_count() != y_elements
                        || norm_layout.shape().elem_count() != self.value_dim
                    {
                        candle_core::bail!("invalid Qwen3.5 WY fused gate shape")
                    }
                    let gated_f16 = device
                        .new_buffer_builder()
                        .with_size_for(y_elements, DType::F16)
                        .with_label("qwen35-deltanet-wy-gated-f16")
                        .build()?;
                    e.set_compute_pipeline_state(&intra_gated_f16_pipeline);
                    e.set_input_buffer(0, Some(&qk_norm), 0);
                    e.set_input_buffer(1, Some(&g_cum), 0);
                    e.set_input_buffer(2, Some(&wu_u), 0);
                    e.set_input_buffer(3, Some(&y_output), 0);
                    e.set_input_buffer(4, Some(gate_storage.buffer()), prep_offset(gate_layout));
                    e.set_input_buffer(5, Some(norm_storage.buffer()), prep_offset(norm_layout));
                    e.set_output_buffer(6, Some(&gated_f16), 0);
                    e.set_bytes(7, &(self.seq_len as u32));
                    e.set_bytes(8, &(self.n_k_heads as u32));
                    e.set_bytes(9, &(self.n_v_heads as u32));
                    e.set_bytes(10, &self.norm_eps);
                    e.set_bytes(11, &self.gate_mode);
                    e.dispatch_thread_groups(
                        objc2_metal::MTLSize {
                            width: num_chunks * self.n_v_heads,
                            height: 1,
                            depth: 1,
                        },
                        objc2_metal::MTLSize {
                            width: 128,
                            height: 1,
                            depth: 1,
                        },
                    );
                    fused_gated_f16_buf = Some(gated_f16);
                } else {
                    e.set_compute_pipeline_state(&intra_pipeline);
                    e.set_input_buffer(0, Some(&qk_norm), 0);
                    e.set_input_buffer(1, Some(&g_cum), 0);
                    e.set_input_buffer(2, Some(&wu_u), 0);
                    e.set_output_buffer(3, Some(&y_output), 0);
                    e.set_bytes(4, &(self.seq_len as u32));
                    e.set_bytes(5, &(self.n_k_heads as u32));
                    e.set_bytes(6, &(self.n_v_heads as u32));
                    e.dispatch_thread_groups(
                        objc2_metal::MTLSize {
                            width: num_chunks * self.n_v_heads,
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
            }
            drop(encoder);
            if profile_wy {
                candle_metal_kernels::metal::arm_region_flush("q4.dn.wy_intra");
                let _ = device.command_encoder();
            }
        } else if onchip
            && self.seq_len >= 7
            && self.n_k_heads > 0
            && self.n_v_heads.is_multiple_of(self.n_k_heads)
            && heads_per_key <= 32
            && let Some((prep_pipeline, scan_pipeline)) = prepped_prefill_pipelines(device)
        {
            let prep_elements = self.seq_len * (2 * total_key_dim + 2 * self.n_v_heads);
            let prep = device
                .new_buffer_builder()
                .with_size_for(prep_elements, DType::F32)
                .with_label("qwen35-deltanet-prefill-prep")
                .build()?;
            let encoder = device.command_encoder()?;
            encoder.set_label("qwen35-deltanet-prefill");
            let e: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
            e.set_compute_pipeline_state(&prep_pipeline);
            e.set_input_buffer(0, Some(conv.buffer()), prep_offset(conv_layout));
            e.set_input_buffer(1, Some(alpha_raw.buffer()), prep_offset(alpha_layout));
            e.set_input_buffer(2, Some(beta.buffer()), prep_offset(beta_layout));
            e.set_input_buffer(3, Some(a.buffer()), prep_offset(a_layout));
            e.set_input_buffer(4, Some(dt.buffer()), prep_offset(dt_layout));
            e.set_output_buffer(5, Some(&prep), 0);
            e.set_bytes(6, &(self.seq_len as u32));
            e.set_bytes(7, &(self.n_k_heads as u32));
            e.set_bytes(8, &(self.n_v_heads as u32));
            e.dispatch_thread_groups(
                objc2_metal::MTLSize {
                    width: self.seq_len * self.n_k_heads,
                    height: 1,
                    depth: 1,
                },
                objc2_metal::MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );
            e.set_compute_pipeline_state(&scan_pipeline);
            e.set_input_buffer(0, Some(state.buffer()), prep_offset(state_layout));
            e.set_input_buffer(1, Some(conv.buffer()), prep_offset(conv_layout));
            e.set_input_buffer(2, Some(&prep), 0);
            e.set_output_buffer(3, Some(&y_output), 0);
            e.set_bytes(4, &(self.seq_len as u32));
            e.set_bytes(5, &(self.n_k_heads as u32));
            e.set_bytes(6, &(self.n_v_heads as u32));
            e.set_bytes(7, &(self.record_replay as u32));
            e.set_output_buffer(8, Some(&state_output), 0);
            e.set_output_buffer(9, Some(keys_buf), 0);
            e.set_output_buffer(10, Some(deltas_buf), 0);
            e.set_output_buffer(11, Some(decays_buf), 0);
            e.dispatch_thread_groups(
                objc2_metal::MTLSize {
                    width: self.n_v_heads * 32,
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
            let encoder = device.command_encoder()?;
            encoder.set_label("qwen35-deltanet-prefill");
            encoder.set_compute_pipeline_state(&pipeline);
            let encoder_ref: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
            let offset = |layout: &Layout| layout.start_offset() * DType::F32.size_in_bytes();
            encoder_ref.set_input_buffer(0, Some(state.buffer()), offset(state_layout));
            encoder_ref.set_input_buffer(1, Some(conv.buffer()), offset(conv_layout));
            encoder_ref.set_input_buffer(2, Some(alpha_raw.buffer()), offset(alpha_layout));
            encoder_ref.set_input_buffer(3, Some(beta.buffer()), offset(beta_layout));
            encoder_ref.set_input_buffer(4, Some(a.buffer()), offset(a_layout));
            encoder_ref.set_input_buffer(5, Some(dt.buffer()), offset(dt_layout));
            encoder_ref.set_output_buffer(6, Some(&y_output), 0);
            encoder_ref.set_bytes(7, &(self.seq_len as u32));
            encoder_ref.set_bytes(8, &(self.n_k_heads as u32));
            encoder_ref.set_bytes(9, &(self.n_v_heads as u32));
            encoder_ref.set_bytes(10, &(self.key_dim as u32));
            encoder_ref.set_bytes(11, &(self.value_dim as u32));
            encoder_ref.set_bytes(12, &(self.record_replay as u32));
            encoder_ref.set_output_buffer(13, Some(&state_output), 0);
            encoder_ref.set_output_buffer(14, Some(keys_buf), 0);
            encoder_ref.set_output_buffer(15, Some(deltas_buf), 0);
            encoder_ref.set_output_buffer(16, Some(decays_buf), 0);
            let max_threads = pipeline.max_total_threads_per_threadgroup().max(1);
            let max_power_of_two = 1usize << max_threads.ilog2();
            let threads = self
                .key_dim
                .max(self.value_dim)
                .next_power_of_two()
                .min(256)
                .min(max_power_of_two);
            encoder_ref.dispatch_thread_groups(
                objc2_metal::MTLSize {
                    width: if onchip {
                        self.n_v_heads * 32
                    } else {
                        self.n_v_heads
                    },
                    height: 1,
                    depth: 1,
                },
                objc2_metal::MTLSize {
                    width: threads,
                    height: 1,
                    depth: 1,
                },
            );
        }

        let replay_storages = replay_buffers.map(|(keys, deltas, decays)| {
            (
                MetalStorage::new(keys, device.clone(), key_elements, DType::F32),
                MetalStorage::new(deltas, device.clone(), delta_elements, DType::F32),
                MetalStorage::new(decays, device.clone(), decay_elements, DType::F32),
            )
        });
        let (out_storage, output_gated) = match fused_gated_f16_buf {
            Some(gated_f16) => (
                MetalStorage::new(gated_f16, device.clone(), y_elements, DType::F16),
                true,
            ),
            None => (
                MetalStorage::new(y_output, device.clone(), y_elements, DType::F32),
                false,
            ),
        };
        *self
            .side_outputs
            .lock()
            .unwrap_or_else(|error| error.into_inner()) =
            Some((out_storage, replay_storages, output_gated));
        Ok((
            MetalStorage::new(state_output, device.clone(), state_elements, DType::F32),
            Shape::from((self.n_v_heads, self.key_dim, self.value_dim)),
        ))
    }
}

struct FusedDecode<'a> {
    conv_weight: &'a Tensor,
    alpha_raw: &'a Tensor,
    beta_raw: &'a Tensor,
    a: &'a Tensor,
    dt_bias: &'a Tensor,
    gate: &'a Tensor,
    norm_weight: &'a Tensor,
    norm_eps: f32,
    // `0` = no gate epilogue, `1` = `silu(z)` (Qwen3.5), `2` = `sigmoid(z)` (Qwen4).
    fuse_gate: u32,
    n_k_heads: usize,
    n_v_heads: usize,
    key_dim: usize,
    value_dim: usize,
    kernel_size: usize,
    /// Use `qwen35_deltanet_decode_fused_128_f32`; requires 128x128 heads.
    specialized: bool,
    /// Reuse `state`'s exact private buffer in place when uniquely owned by
    /// the caller, avoiding a fresh multi-MiB private allocation per token.
    in_place_state: bool,
    /// An exact-size private buffer the caller owns alone, to receive the
    /// next convolution state instead of a new allocation. Never the buffer
    /// the current convolution state is read from.
    reuse_conv_output: Option<std::sync::Arc<candle_metal_kernels::metal::Buffer>>,
    /// The step output and next convolution state. The op itself returns the
    /// next recurrent state; these two ride along so every result owns its
    /// own buffer and no persistent state is a view into a larger one.
    side_outputs: Mutex<Option<(MetalStorage, MetalStorage)>>,
}

impl CustomOp3 for FusedDecode<'_> {
    fn name(&self) -> &'static str {
        "qwen35-deltanet-fused-decode"
    }

    fn cpu_fwd(
        &self,
        _state: &CpuStorage,
        _state_layout: &Layout,
        _qkv: &CpuStorage,
        _qkv_layout: &Layout,
        _conv_state: &CpuStorage,
        _conv_state_layout: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("qwen35-deltanet-fused-decode is only dispatched on Metal")
    }

    fn metal_fwd(
        &self,
        state: &MetalStorage,
        state_layout: &Layout,
        qkv: &MetalStorage,
        qkv_layout: &Layout,
        conv_state: &MetalStorage,
        conv_state_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let total_key_dim = self.n_k_heads * self.key_dim;
        let total_value_dim = self.n_v_heads * self.value_dim;
        let conv_dim = total_key_dim * 2 + total_value_dim;
        let state_elements = self.n_v_heads * self.key_dim * self.value_dim;
        for (name, storage, layout, expected) in [
            ("state", state, state_layout, state_elements),
            ("qkv", qkv, qkv_layout, conv_dim),
            (
                "conv_state",
                conv_state,
                conv_state_layout,
                conv_dim * self.kernel_size,
            ),
        ] {
            if storage.dtype() != DType::F32
                || !layout.is_contiguous()
                || layout.shape().elem_count() != expected
            {
                candle_core::bail!(
                    "{name} must be contiguous f32 with {expected} elements for Qwen3.5 fused decode"
                )
            }
            if storage.device().id() != state.device().id() {
                candle_core::bail!("Qwen3.5 fused decode tensors are on different devices")
            }
        }

        let (weight_guard, weight_layout) = self.conv_weight.storage_and_layout();
        let (alpha_guard, alpha_layout) = self.alpha_raw.storage_and_layout();
        let (beta_guard, beta_layout) = self.beta_raw.storage_and_layout();
        let (a_guard, a_layout) = self.a.storage_and_layout();
        let (dt_guard, dt_layout) = self.dt_bias.storage_and_layout();
        let weight = metal_storage("conv_weight", &weight_guard, weight_layout)?;
        let alpha = metal_storage("alpha_raw", &alpha_guard, alpha_layout)?;
        let beta = metal_storage("beta_raw", &beta_guard, beta_layout)?;
        let a = metal_storage("a", &a_guard, a_layout)?;
        let dt = metal_storage("dt_bias", &dt_guard, dt_layout)?;
        for storage in [weight, alpha, beta, a, dt] {
            if storage.device().id() != state.device().id() {
                candle_core::bail!("Qwen3.5 fused decode tensors are on different devices")
            }
        }
        if weight_layout.shape().elem_count() != conv_dim * self.kernel_size
            || alpha_layout.shape().elem_count() != self.n_v_heads
            || beta_layout.shape().elem_count() != self.n_v_heads
            || a_layout.shape().elem_count() != self.n_v_heads
            || dt_layout.shape().elem_count() != self.n_v_heads
        {
            candle_core::bail!("invalid Qwen3.5 fused decode tensor shape")
        }
        if self.fuse_gate != 0
            && (self.key_dim != 128
                || self.value_dim != 128
                || !self.norm_eps.is_finite()
                || self.norm_eps < 0.0)
        {
            candle_core::bail!("unsupported Qwen3.5 fused decode gate geometry")
        }

        let y_elements = total_value_dim;
        let conv_state_elements = conv_dim * self.kernel_size;
        let device = state.device();
        // Both states persist across tokens, so each gets an exact-size
        // private buffer: the pool would round them up to a power of two and
        // a shared buffer would pin the step output for the request lifetime.
        let state_output = if self.in_place_state
            && state_layout.start_offset() == 0
            && state.buffer().length() == state_elements * DType::F32.size_in_bytes()
        {
            std::sync::Arc::new(state.buffer().clone())
        } else {
            device.new_private_buffer(state_elements, DType::F32, "qwen35-deltanet-state")?
        };
        let conv_output = match &self.reuse_conv_output {
            Some(buffer) => std::sync::Arc::clone(buffer),
            None => device.new_private_buffer(
                conv_state_elements,
                DType::F32,
                "qwen35-deltanet-conv",
            )?,
        };
        // The step output lives for one layer; the scratch pool keeps its
        // buffer across the token's synchronization.
        let y_output = super::inkling2_metal::alloc_scratch_buffer(
            device,
            y_elements * DType::F32.size_in_bytes(),
        )?;
        if self.specialized && (self.key_dim != 128 || self.value_dim != 128) {
            candle_core::bail!("Qwen3.5 specialized fused decode requires 128x128 heads")
        }
        let pipeline = match self.specialized {
            true => named_pipeline(
                device,
                "qwen35_deltanet_decode_fused_128_f32",
                &FUSED_DECODE_128_PIPELINE,
            )?,
            false => named_pipeline(
                device,
                "qwen35_deltanet_decode_fused_f32",
                &FUSED_DECODE_PIPELINE,
            )?,
        };
        let encoder = device.command_encoder()?;
        encoder.set_label("qwen35-deltanet-fused-decode");
        encoder.set_compute_pipeline_state(&pipeline);
        let encoder_ref: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        let offset = |layout: &Layout| layout.start_offset() * DType::F32.size_in_bytes();
        encoder_ref.set_input_buffer(0, Some(state.buffer()), offset(state_layout));
        encoder_ref.set_input_buffer(1, Some(qkv.buffer()), offset(qkv_layout));
        encoder_ref.set_input_buffer(2, Some(conv_state.buffer()), offset(conv_state_layout));
        encoder_ref.set_input_buffer(3, Some(weight.buffer()), offset(weight_layout));
        encoder_ref.set_input_buffer(4, Some(alpha.buffer()), offset(alpha_layout));
        encoder_ref.set_input_buffer(5, Some(beta.buffer()), offset(beta_layout));
        encoder_ref.set_input_buffer(6, Some(a.buffer()), offset(a_layout));
        encoder_ref.set_input_buffer(7, Some(dt.buffer()), offset(dt_layout));
        encoder_ref.set_output_buffer(8, Some(&state_output), 0);
        encoder_ref.set_output_buffer(18, Some(&y_output), 0);
        encoder_ref.set_output_buffer(19, Some(&conv_output), 0);
        encoder_ref.set_bytes(9, &(self.n_k_heads as u32));
        encoder_ref.set_bytes(10, &(self.n_v_heads as u32));
        encoder_ref.set_bytes(11, &(self.key_dim as u32));
        encoder_ref.set_bytes(12, &(self.value_dim as u32));
        encoder_ref.set_bytes(13, &(self.kernel_size as u32));
        if self.fuse_gate != 0 {
            let (gate_guard, gate_layout) = self.gate.storage_and_layout();
            let (norm_guard, norm_layout) = self.norm_weight.storage_and_layout();
            let gate = metal_storage("gate", &gate_guard, gate_layout)?;
            let norm = metal_storage("norm_weight", &norm_guard, norm_layout)?;
            if gate.device().id() != state.device().id()
                || norm.device().id() != state.device().id()
            {
                candle_core::bail!("Qwen3.5 fused decode tensors are on different devices")
            }
            if gate_layout.shape().elem_count() != total_value_dim
                || norm_layout.shape().elem_count() != self.value_dim
            {
                candle_core::bail!("invalid Qwen3.5 fused decode gate shape")
            }
            encoder_ref.set_input_buffer(14, Some(gate.buffer()), offset(gate_layout));
            encoder_ref.set_input_buffer(15, Some(norm.buffer()), offset(norm_layout));
        } else {
            // The kernel never reads these bindings when the epilogue is off.
            encoder_ref.set_input_buffer(14, Some(state.buffer()), offset(state_layout));
            encoder_ref.set_input_buffer(15, Some(state.buffer()), offset(state_layout));
        }
        encoder_ref.set_bytes(16, &self.norm_eps);
        encoder_ref.set_bytes(17, &self.fuse_gate);
        let max_threads = pipeline.max_total_threads_per_threadgroup().max(1);
        let max_power_of_two = 1usize << max_threads.ilog2();
        let threads = if self.specialized {
            let threads = FUSED_DECODE_128_THREADS;
            if threads > max_threads {
                candle_core::bail!(
                    "Qwen3.5 fused decode needs {threads} Metal threads, pipeline allows {max_threads}"
                )
            }
            threads
        } else {
            self.key_dim
                .max(self.value_dim)
                .next_power_of_two()
                .min(256)
                .min(max_power_of_two)
        };
        if self.fuse_gate != 0 && !self.specialized && threads != 128 {
            candle_core::bail!("Qwen3.5 fused decode gate requires exactly 128 Metal threads")
        }
        encoder_ref.dispatch_thread_groups(
            objc2_metal::MTLSize {
                width: self.n_v_heads,
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: threads,
                height: 1,
                depth: 1,
            },
        );

        *self
            .side_outputs
            .lock()
            .unwrap_or_else(|error| error.into_inner()) = Some((
            MetalStorage::new(y_output, device.clone(), y_elements, DType::F32),
            MetalStorage::new(conv_output, device.clone(), conv_state_elements, DType::F32),
        ));
        Ok((
            MetalStorage::new(state_output, device.clone(), state_elements, DType::F32),
            Shape::from((self.n_v_heads, self.key_dim, self.value_dim)),
        ))
    }
}

/// Threads per head in `qwen35_deltanet_decode_fused_128_f32`: 32 float4 value
/// columns times `DELTANET_DECODE_SPLIT` key-row slices.
const FUSED_DECODE_128_THREADS: usize = 512;

/// Whether decode can use the 128x128 specialization.
fn fused_decode_128_supported(key_dim: usize, value_dim: usize) -> bool {
    key_dim == 128 && value_dim == 128
}

#[allow(clippy::too_many_arguments)]
fn fused_decode(
    qkv: &Tensor,
    conv_state: &Tensor,
    recurrent_state: &Tensor,
    conv_weight: &Tensor,
    alpha_raw: &Tensor,
    beta_raw: &Tensor,
    a: &Tensor,
    dt_bias: &Tensor,
    gate: &Tensor,
    norm_weight: &Tensor,
    norm_eps: f32,
    // `0` = no gate epilogue, `1` = `silu(z)` (Qwen3.5), `2` = `sigmoid(z)` (Qwen4).
    fuse_gate: u32,
    n_k_heads: usize,
    n_v_heads: usize,
    key_dim: usize,
    value_dim: usize,
    kernel_size: usize,
    specialized: bool,
    in_place_state: bool,
    reuse_conv_state: Option<&Tensor>,
) -> anyhow::Result<(Tensor, Tensor, Tensor)> {
    let total_key_dim = n_k_heads * key_dim;
    let total_value_dim = n_v_heads * value_dim;
    let conv_dim = total_key_dim * 2 + total_value_dim;
    use anyhow::Context as _;

    let reuse_conv_output = reuse_conv_state
        .and_then(|target| reusable_private_f32_buffer(target, conv_state, conv_dim * kernel_size));
    let op = FusedDecode {
        conv_weight,
        alpha_raw,
        beta_raw,
        a,
        dt_bias,
        gate,
        norm_weight,
        norm_eps,
        fuse_gate,
        n_k_heads,
        n_v_heads,
        key_dim,
        value_dim,
        kernel_size,
        specialized,
        in_place_state,
        reuse_conv_output,
        side_outputs: Mutex::new(None),
    };
    let recurrent_state = recurrent_state.apply_op3_no_bwd(qkv, conv_state, &op)?;
    let (recurrent_output, conv_state) = op
        .side_outputs
        .into_inner()
        .unwrap_or_else(|error| error.into_inner())
        .context("Qwen3.5 fused decode produced no step output")?;
    let recurrent_output = Tensor::from((
        Storage::Metal(recurrent_output),
        Shape::from((1, n_v_heads, value_dim)),
    ));
    let conv_state = Tensor::from((
        Storage::Metal(conv_state),
        Shape::from((conv_dim, kernel_size)),
    ));
    Ok((recurrent_output, conv_state, recurrent_state))
}

#[repr(C)]
struct DeltaNetBatchParams {
    n_k_heads: u32,
    n_v_heads: u32,
    kernel_size: u32,
    fuse_gate: u32,
    norm_eps: f32,
    chunk_len: u32,
    lane_base: u32,
    _pad: u32,
}

pub(super) struct DeltaNetBatchLane<'a> {
    pub(super) conv_state: &'a Tensor,
    pub(super) rec_state: &'a Tensor,
    pub(super) in_place_state: bool,
    pub(super) reuse_conv_state: Option<&'a Tensor>,
}

/// Batched single-step 128x128 DeltaNet decode across `B` lanes in chunks of 4.
/// Returns `(y_out [B, n_v_heads * 128] F32, Vec<(conv_out, rec_out)>)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn decode_batch_128(
    qkv_all: &Tensor,
    z_all: &Tensor,
    alpha_all: &Tensor,
    beta_all: &Tensor,
    conv_weight: &Tensor,
    a: &Tensor,
    dt_bias: &Tensor,
    norm_weight: &Tensor,
    n_k_heads: usize,
    n_v_heads: usize,
    kernel_size: usize,
    norm_eps: f32,
    fuse_gate: u32,
    lanes: &[DeltaNetBatchLane<'_>],
) -> anyhow::Result<(Tensor, Vec<(Tensor, Tensor)>)> {
    let batch = lanes.len();
    anyhow::ensure!(
        batch > 0,
        "DeltaNet batched decode requires at least 1 lane"
    );
    anyhow::ensure!(
        (1..=8).contains(&kernel_size)
            && n_k_heads > 0
            && n_v_heads > 0
            && n_v_heads.is_multiple_of(n_k_heads),
        "DeltaNet batched decode invalid geometry"
    );
    const D: usize = 128;
    let total_key_dim = n_k_heads * D;
    let total_value_dim = n_v_heads * D;
    let conv_dim = total_key_dim * 2 + total_value_dim;
    let state_elements = n_v_heads * D * D;
    let conv_state_elements = conv_dim * kernel_size;

    let qkv_c = qkv_all.contiguous()?;
    let z_c = z_all.contiguous()?;
    let alpha_c = alpha_all.contiguous()?;
    let beta_c = beta_all.contiguous()?;
    let cw_c = conv_weight.contiguous()?;
    let a_c = a.contiguous()?;
    let dt_c = dt_bias.contiguous()?;
    let nw_c = norm_weight.contiguous()?;

    let device = qkv_c.device().as_metal_device()?;
    let pl = named_pipeline(
        device,
        "qwen35_deltanet_decode_batch_128_f32",
        &BATCH_DECODE_128_PIPELINE,
    )?;
    anyhow::ensure!(
        pl.max_total_threads_per_threadgroup() >= FUSED_DECODE_128_THREADS,
        "DeltaNet batched decode needs {} threads",
        FUSED_DECODE_128_THREADS
    );

    let extract_buf = |name: &str,
                       t: &Tensor,
                       expected: usize|
     -> anyhow::Result<(candle_metal_kernels::metal::Buffer, usize)> {
        let (storage, layout) = t.storage_and_layout();
        let ms = metal_storage(name, &storage, layout)?;
        anyhow::ensure!(
            ms.dtype() == DType::F32
                && layout.is_contiguous()
                && layout.shape().elem_count() == expected,
            "{name} must be contiguous F32 with {expected} elements"
        );
        Ok((
            ms.buffer().clone(),
            layout.start_offset() * DType::F32.size_in_bytes(),
        ))
    };

    let (qkv_buf, qkv_off) = extract_buf("qkv_all", &qkv_c, batch * conv_dim)?;
    let (z_buf, z_off) = extract_buf("z_all", &z_c, batch * total_value_dim)?;
    let (alpha_buf, alpha_off) = extract_buf("alpha_all", &alpha_c, batch * n_v_heads)?;
    let (beta_buf, beta_off) = extract_buf("beta_all", &beta_c, batch * n_v_heads)?;
    let (cw_buf, cw_off) = extract_buf("conv_weight", &cw_c, conv_state_elements)?;
    let (a_buf, a_off) = extract_buf("a", &a_c, n_v_heads)?;
    let (dt_buf, dt_off) = extract_buf("dt_bias", &dt_c, n_v_heads)?;
    let (nw_buf, nw_off) = extract_buf("norm_weight", &nw_c, D)?;

    let y_elements = batch * total_value_dim;
    let y_output = super::inkling2_metal::alloc_scratch_buffer(
        device,
        y_elements * DType::F32.size_in_bytes(),
    )?;

    struct ResolvedLane {
        st_in: candle_metal_kernels::metal::Buffer,
        st_in_off: usize,
        st_out: std::sync::Arc<candle_metal_kernels::metal::Buffer>,
        cv_in: candle_metal_kernels::metal::Buffer,
        cv_in_off: usize,
        cv_out: std::sync::Arc<candle_metal_kernels::metal::Buffer>,
    }

    let mut resolved = Vec::with_capacity(batch);
    for lane in lanes {
        let (st_in, st_in_off) = extract_buf("rec_state", lane.rec_state, state_elements)?;
        let (cv_in, cv_in_off) = extract_buf("conv_state", lane.conv_state, conv_state_elements)?;
        let st_out = if lane.in_place_state
            && st_in_off == 0
            && st_in.length() == state_elements * DType::F32.size_in_bytes()
        {
            std::sync::Arc::new(st_in.clone())
        } else {
            device.new_private_buffer(state_elements, DType::F32, "qwen35-deltanet-state")?
        };
        let cv_out = match lane.reuse_conv_state.and_then(|target| {
            reusable_private_f32_buffer(target, lane.conv_state, conv_state_elements)
        }) {
            Some(buf) => buf,
            None => device.new_private_buffer(
                conv_state_elements,
                DType::F32,
                "qwen35-deltanet-conv",
            )?,
        };
        resolved.push(ResolvedLane {
            st_in,
            st_in_off,
            st_out,
            cv_in,
            cv_in_off,
            cv_out,
        });
    }

    {
        let encoder = device.command_encoder()?;
        encoder.set_label("qwen35-deltanet-decode-batch");
        encoder.set_compute_pipeline_state(&pl);
        let enc: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        enc.set_input_buffer(1, Some(&qkv_buf), qkv_off);
        enc.set_input_buffer(2, Some(&cw_buf), cw_off);
        enc.set_input_buffer(3, Some(&alpha_buf), alpha_off);
        enc.set_input_buffer(4, Some(&beta_buf), beta_off);
        enc.set_input_buffer(5, Some(&a_buf), a_off);
        enc.set_input_buffer(6, Some(&dt_buf), dt_off);
        enc.set_input_buffer(7, Some(&z_buf), z_off);
        enc.set_input_buffer(8, Some(&nw_buf), nw_off);
        enc.set_output_buffer(9, Some(&y_output), 0);

        for chunk_start in (0..batch).step_by(4) {
            let chunk_end = (chunk_start + 4).min(batch);
            let chunk_len = chunk_end - chunk_start;
            let params = DeltaNetBatchParams {
                n_k_heads: n_k_heads as u32,
                n_v_heads: n_v_heads as u32,
                kernel_size: kernel_size as u32,
                fuse_gate,
                norm_eps,
                chunk_len: chunk_len as u32,
                lane_base: chunk_start as u32,
                _pad: 0,
            };
            enc.set_bytes(0, &params);
            for slot in 0..4usize {
                let r = &resolved[chunk_start + slot.min(chunk_len - 1)];
                enc.set_input_buffer(10 + slot, Some(&r.st_in), r.st_in_off);
                enc.set_output_buffer(14 + slot, Some(&r.st_out), 0);
                enc.set_input_buffer(18 + slot, Some(&r.cv_in), r.cv_in_off);
                enc.set_output_buffer(22 + slot, Some(&r.cv_out), 0);
            }
            enc.dispatch_thread_groups(
                objc2_metal::MTLSize {
                    width: n_v_heads,
                    height: chunk_len,
                    depth: 1,
                },
                objc2_metal::MTLSize {
                    width: FUSED_DECODE_128_THREADS,
                    height: 1,
                    depth: 1,
                },
            );
        }
    }

    let y_tensor = Tensor::from((
        Storage::Metal(MetalStorage::new(
            y_output,
            device.clone(),
            y_elements,
            DType::F32,
        )),
        Shape::from((batch, total_value_dim)),
    ));
    let out_states = resolved
        .into_iter()
        .map(|r| {
            let cv = Tensor::from((
                Storage::Metal(MetalStorage::new(
                    r.cv_out,
                    device.clone(),
                    conv_state_elements,
                    DType::F32,
                )),
                Shape::from((conv_dim, kernel_size)),
            ));
            let st = Tensor::from((
                Storage::Metal(MetalStorage::new(
                    r.st_out,
                    device.clone(),
                    state_elements,
                    DType::F32,
                )),
                Shape::from((n_v_heads, D, D)),
            ));
            (cv, st)
        })
        .collect();
    Ok((y_tensor, out_states))
}

#[allow(clippy::too_many_arguments)]
pub(super) struct DeltaNetReplayTerms {
    pub(super) keys: Tensor,
    pub(super) deltas: Tensor,
    pub(super) decays: Tensor,
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn prefill(
    qkv: &Tensor,
    conv_state: &Tensor,
    recurrent_state: &Tensor,
    conv_weight: &Tensor,
    alpha_raw: &Tensor,
    beta_raw: &Tensor,
    a: &Tensor,
    dt_bias: &Tensor,
    n_k_heads: usize,
    n_v_heads: usize,
    key_dim: usize,
    value_dim: usize,
    kernel_size: usize,
    record_replay: bool,
    gate: &Tensor,
    norm_weight: &Tensor,
    norm_eps: f32,
    fuse_gate: bool,
) -> anyhow::Result<(Tensor, Tensor, Tensor, Option<DeltaNetReplayTerms>, bool)> {
    prefill_with_in_place(
        qkv,
        conv_state,
        recurrent_state,
        conv_weight,
        alpha_raw,
        beta_raw,
        a,
        dt_bias,
        n_k_heads,
        n_v_heads,
        key_dim,
        value_dim,
        kernel_size,
        record_replay,
        gate,
        norm_weight,
        norm_eps,
        fuse_gate,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prefill_with_in_place(
    qkv: &Tensor,
    conv_state: &Tensor,
    recurrent_state: &Tensor,
    conv_weight: &Tensor,
    alpha_raw: &Tensor,
    beta_raw: &Tensor,
    a: &Tensor,
    dt_bias: &Tensor,
    n_k_heads: usize,
    n_v_heads: usize,
    key_dim: usize,
    value_dim: usize,
    kernel_size: usize,
    record_replay: bool,
    gate: &Tensor,
    norm_weight: &Tensor,
    norm_eps: f32,
    fuse_gate: bool,
    in_place_state: bool,
) -> anyhow::Result<(Tensor, Tensor, Tensor, Option<DeltaNetReplayTerms>, bool)> {
    prefill_with_gate_mode(
        qkv,
        conv_state,
        recurrent_state,
        conv_weight,
        alpha_raw,
        beta_raw,
        a,
        dt_bias,
        n_k_heads,
        n_v_heads,
        key_dim,
        value_dim,
        kernel_size,
        record_replay,
        gate,
        norm_weight,
        norm_eps,
        u32::from(fuse_gate),
        in_place_state,
    )
}

/// Like [`prefill_with_in_place`], with explicit `gate_mode` (`0` = none,
/// `1` = `silu(z)` for Qwen3.5, `2` = `sigmoid(z)` for Qwen4 single-token decode).
#[allow(clippy::too_many_arguments)]
pub(super) fn prefill_with_gate_mode(
    qkv: &Tensor,
    conv_state: &Tensor,
    recurrent_state: &Tensor,
    conv_weight: &Tensor,
    alpha_raw: &Tensor,
    beta_raw: &Tensor,
    a: &Tensor,
    dt_bias: &Tensor,
    n_k_heads: usize,
    n_v_heads: usize,
    key_dim: usize,
    value_dim: usize,
    kernel_size: usize,
    record_replay: bool,
    gate: &Tensor,
    norm_weight: &Tensor,
    norm_eps: f32,
    gate_mode: u32,
    in_place_state: bool,
) -> anyhow::Result<(Tensor, Tensor, Tensor, Option<DeltaNetReplayTerms>, bool)> {
    prefill_with_gate_mode_and_reuse(
        qkv,
        conv_state,
        recurrent_state,
        conv_weight,
        alpha_raw,
        beta_raw,
        a,
        dt_bias,
        n_k_heads,
        n_v_heads,
        key_dim,
        value_dim,
        kernel_size,
        record_replay,
        gate,
        norm_weight,
        norm_eps,
        gate_mode,
        in_place_state,
        None,
        None,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prefill_with_gate_mode_and_reuse(
    qkv: &Tensor,
    conv_state: &Tensor,
    recurrent_state: &Tensor,
    conv_weight: &Tensor,
    alpha_raw: &Tensor,
    beta_raw: &Tensor,
    a: &Tensor,
    dt_bias: &Tensor,
    n_k_heads: usize,
    n_v_heads: usize,
    key_dim: usize,
    value_dim: usize,
    kernel_size: usize,
    record_replay: bool,
    gate: &Tensor,
    norm_weight: &Tensor,
    norm_eps: f32,
    gate_mode: u32,
    in_place_state: bool,
    reuse_conv_state: Option<&Tensor>,
    reuse_rec_state: Option<&Tensor>,
    pool_replay_terms: bool,
) -> anyhow::Result<(Tensor, Tensor, Tensor, Option<DeltaNetReplayTerms>, bool)> {
    let (seq_len, conv_dim) = qkv.dims2()?;
    anyhow::ensure!(seq_len > 0, "Qwen3.5 Metal scan requires a token");
    anyhow::ensure!(
        (1..=8).contains(&kernel_size),
        "Qwen3.5 conv kernel exceeds Metal limit"
    );
    anyhow::ensure!(n_k_heads > 0, "Qwen3.5 Metal scan requires key heads");
    anyhow::ensure!(
        n_v_heads > 0 && n_v_heads.is_multiple_of(n_k_heads),
        "Qwen3.5 Metal scan requires tiled value heads"
    );
    anyhow::ensure!(
        (1..=256).contains(&key_dim),
        "Qwen3.5 key head exceeds Metal limit"
    );
    anyhow::ensure!(
        (1..=256).contains(&value_dim),
        "Qwen3.5 value head exceeds Metal limit"
    );
    if seq_len == 1 {
        anyhow::ensure!(
            !record_replay,
            "Qwen3.5 replay recording needs a multi-token block"
        );
        let active_mode = if gate_mode != 0 && key_dim == 128 && value_dim == 128 {
            gate_mode
        } else {
            0
        };
        let (output, conv_state, recurrent_state) = fused_decode(
            qkv,
            conv_state,
            recurrent_state,
            conv_weight,
            alpha_raw,
            beta_raw,
            a,
            dt_bias,
            gate,
            norm_weight,
            norm_eps,
            active_mode,
            n_k_heads,
            n_v_heads,
            key_dim,
            value_dim,
            kernel_size,
            fused_decode_128_supported(key_dim, value_dim),
            in_place_state,
            reuse_conv_state,
        )?;
        return Ok((output, conv_state, recurrent_state, None, active_mode != 0));
    }
    let fuse_gate = gate_mode != 0;
    use anyhow::Context as _;
    let reuse_conv_buf = reuse_conv_state
        .and_then(|target| reusable_private_f32_buffer(target, conv_state, conv_dim * kernel_size));
    let can_fuse_conv_wy = !record_replay
        && seq_len >= 64
        && key_dim == 128
        && value_dim == 128
        && kernel_size == 4
        && n_k_heads > 0
        && n_v_heads.is_multiple_of(n_k_heads)
        && qkv.device().as_metal_device().ok().is_some_and(|d| {
            onchip_prefill_pipeline(d).ok().flatten().is_some()
                && wy_prefill_pipelines(d).is_some()
                && wy_conv_k4_pipelines(d).is_some()
        });

    let (conv_or_qkv, separate_conv_state) = if can_fuse_conv_wy {
        (qkv.clone(), None)
    } else {
        let conv_op = ConvScan {
            weight: conv_weight,
            seq_len,
            conv_dim,
            kernel_size,
            reuse_state_output: reuse_conv_buf.clone(),
            state_output: Mutex::new(None),
        };
        let conv = qkv.apply_op2_no_bwd(conv_state, &conv_op)?;
        let next_conv_storage = conv_op
            .state_output
            .into_inner()
            .unwrap_or_else(|error| error.into_inner())
            .context("Qwen3.5 conv scan produced no state output")?;
        (
            conv,
            Some(Tensor::from((
                Storage::Metal(next_conv_storage),
                Shape::from((conv_dim, kernel_size)),
            ))),
        )
    };

    let fuse_wy_gate =
        fuse_gate && !record_replay && seq_len >= 64 && key_dim == 128 && value_dim == 128;
    let reuse_rec_buf = reuse_rec_state.and_then(|target| {
        reusable_private_f32_buffer(target, recurrent_state, n_v_heads * key_dim * value_dim)
    });
    let prefill_op = DeltaNetPrefill {
        beta_raw,
        a,
        dt_bias,
        gate: fuse_wy_gate.then_some(gate),
        norm_weight: fuse_wy_gate.then_some(norm_weight),
        norm_eps,
        gate_mode: if fuse_wy_gate { gate_mode } else { 0 },
        seq_len,
        n_k_heads,
        n_v_heads,
        key_dim,
        value_dim,
        record_replay,
        pool_replay_terms,
        // Use the 1,024-TG on-chip state kernel for all multi-token blocks
        // (>= 2); 2..=6 run the single-dispatch on-chip kernel without prep,
        // 7..63 use the prepped 2-kernel scan, and >= 64 use WY chunked prefill.
        onchip_state: seq_len >= 2,
        reuse_state_output: reuse_rec_buf,
        fused_conv: can_fuse_conv_wy.then_some(FusedWyConvK4 {
            conv_state,
            conv_weight,
            reuse_conv_output: reuse_conv_buf,
        }),
        conv_state_output: Mutex::new(None),
        side_outputs: Mutex::new(None),
    };
    let next_recurrent_state =
        recurrent_state.apply_op3_no_bwd(&conv_or_qkv, alpha_raw, &prefill_op)?;
    let next_conv_state = match separate_conv_state {
        Some(cs) => cs,
        None => {
            let next_conv_storage = prefill_op
                .conv_state_output
                .into_inner()
                .unwrap_or_else(|error| error.into_inner())
                .context("Qwen3.5 fused WY conv produced no state output")?;
            Tensor::from((
                Storage::Metal(next_conv_storage),
                Shape::from((conv_dim, kernel_size)),
            ))
        }
    };
    let (y_storage, replay_storages, output_gated) = prefill_op
        .side_outputs
        .into_inner()
        .unwrap_or_else(|error| error.into_inner())
        .context("Qwen3.5 prefill produced no step output")?;
    let recurrent_output = Tensor::from((
        Storage::Metal(y_storage),
        Shape::from((seq_len, n_v_heads, value_dim)),
    ));
    let replay = replay_storages.map(|(keys, deltas, decays)| DeltaNetReplayTerms {
        keys: Tensor::from((
            Storage::Metal(keys),
            Shape::from((seq_len, n_v_heads, key_dim)),
        )),
        deltas: Tensor::from((
            Storage::Metal(deltas),
            Shape::from((seq_len, n_v_heads, value_dim)),
        )),
        decays: Tensor::from((Storage::Metal(decays), Shape::from((seq_len, n_v_heads)))),
    });
    Ok((
        recurrent_output,
        next_conv_state,
        next_recurrent_state,
        replay,
        output_gated,
    ))
}

struct DeltaNetReplay<'a> {
    decays: &'a Tensor,
    rows: usize,
    tape_rows: usize,
    n_heads: usize,
    key_dim: usize,
    value_dim: usize,
    reuse_output: Option<std::sync::Arc<candle_metal_kernels::metal::Buffer>>,
}

impl CustomOp3 for DeltaNetReplay<'_> {
    fn name(&self) -> &'static str {
        "qwen35-deltanet-replay"
    }

    fn cpu_fwd(
        &self,
        _state: &CpuStorage,
        _state_layout: &Layout,
        _keys: &CpuStorage,
        _keys_layout: &Layout,
        _deltas: &CpuStorage,
        _deltas_layout: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("qwen35-deltanet-replay is only dispatched on Metal")
    }

    fn metal_fwd(
        &self,
        state: &MetalStorage,
        state_layout: &Layout,
        keys: &MetalStorage,
        keys_layout: &Layout,
        deltas: &MetalStorage,
        deltas_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let state_elements = self.n_heads * self.key_dim * self.value_dim;
        for (name, storage, layout, expected) in [
            ("state", state, state_layout, state_elements),
            (
                "keys",
                keys,
                keys_layout,
                self.tape_rows * self.n_heads * self.key_dim,
            ),
            (
                "deltas",
                deltas,
                deltas_layout,
                self.tape_rows * self.n_heads * self.value_dim,
            ),
        ] {
            if storage.dtype() != DType::F32
                || !layout.is_contiguous()
                || layout.shape().elem_count() != expected
            {
                candle_core::bail!(
                    "{name} must be contiguous f32 with {expected} elements for Qwen3.5 replay"
                )
            }
            if storage.device().id() != state.device().id() {
                candle_core::bail!("Qwen3.5 replay tensors are on different devices")
            }
        }
        let (decays_guard, decays_layout) = self.decays.storage_and_layout();
        let decays = metal_storage("decays", &decays_guard, decays_layout)?;
        if decays.dtype() != DType::F32
            || !decays_layout.is_contiguous()
            || decays_layout.shape().elem_count() != self.tape_rows * self.n_heads
            || decays.device().id() != state.device().id()
        {
            candle_core::bail!("invalid Qwen3.5 replay decay tensor")
        }

        let device = state.device();
        // Reuse the uniquely-owned tentative private buffer when provided so
        // speculative commit avoids allocating 48 x 3 MiB private buffers per pass.
        let output = match &self.reuse_output {
            Some(buf) => std::sync::Arc::clone(buf),
            None => {
                device.new_private_buffer(state_elements, DType::F32, "qwen35-deltanet-replay")?
            }
        };
        let vec4 = self.value_dim.is_multiple_of(4);
        let pipeline = if vec4 {
            named_pipeline(
                device,
                "qwen35_deltanet_replay_vec4_f32",
                &DELTANET_REPLAY_VEC4_PIPELINE,
            )?
        } else {
            named_pipeline(
                device,
                "qwen35_deltanet_replay_f32",
                &DELTANET_REPLAY_PIPELINE,
            )?
        };
        let encoder = device.command_encoder()?;
        encoder.set_label("qwen35-deltanet-replay");
        encoder.set_compute_pipeline_state(&pipeline);
        let encoder_ref: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        let offset = |layout: &Layout| layout.start_offset() * DType::F32.size_in_bytes();
        encoder_ref.set_input_buffer(0, Some(state.buffer()), offset(state_layout));
        encoder_ref.set_input_buffer(1, Some(keys.buffer()), offset(keys_layout));
        encoder_ref.set_input_buffer(2, Some(deltas.buffer()), offset(deltas_layout));
        encoder_ref.set_input_buffer(3, Some(decays.buffer()), offset(decays_layout));
        encoder_ref.set_output_buffer(4, Some(&output), 0);
        encoder_ref.set_bytes(5, &(self.rows as u32));
        encoder_ref.set_bytes(6, &(self.n_heads as u32));
        encoder_ref.set_bytes(7, &(self.key_dim as u32));
        encoder_ref.set_bytes(8, &(self.value_dim as u32));
        let dispatch_width = if vec4 {
            state_elements / 4
        } else {
            state_elements
        };
        encoder_ref.dispatch_threads(
            objc2_metal::MTLSize {
                width: dispatch_width,
                height: 1,
                depth: 1,
            },
            candle_metal_kernels::utils::get_block_dims(dispatch_width.min(256), 1, 1),
        );
        Ok((
            MetalStorage::new(output, device.clone(), state_elements, DType::F32),
            Shape::from((self.n_heads, self.key_dim, self.value_dim)),
        ))
    }
}

struct ConvReplay {
    conv_dim: usize,
    kernel_size: usize,
    tape_rows: usize,
    replay_len: usize,
    reuse_output: Option<std::sync::Arc<candle_metal_kernels::metal::Buffer>>,
}

impl CustomOp2 for ConvReplay {
    fn name(&self) -> &'static str {
        "qwen35-conv-replay"
    }

    fn cpu_fwd(
        &self,
        _initial_state: &CpuStorage,
        _initial_layout: &Layout,
        _conv_inputs: &CpuStorage,
        _inputs_layout: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("qwen35-conv-replay is only dispatched on Metal")
    }

    fn metal_fwd(
        &self,
        initial_state: &MetalStorage,
        initial_layout: &Layout,
        conv_inputs: &MetalStorage,
        inputs_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let state_elements = self.conv_dim * self.kernel_size;
        let input_elements = self.tape_rows * self.conv_dim;
        for (name, storage, layout, expected) in [
            (
                "initial_conv_state",
                initial_state,
                initial_layout,
                state_elements,
            ),
            ("conv_inputs", conv_inputs, inputs_layout, input_elements),
        ] {
            if storage.dtype() != DType::F32
                || !layout.is_contiguous()
                || layout.shape().elem_count() != expected
            {
                candle_core::bail!(
                    "{name} must be contiguous f32 with {expected} elements for Qwen3.5 conv replay"
                )
            }
            if storage.device().id() != initial_state.device().id() {
                candle_core::bail!("Qwen3.5 conv replay tensors are on different devices")
            }
        }
        let device = initial_state.device();
        let output = match &self.reuse_output {
            Some(buf) => std::sync::Arc::clone(buf),
            None => device.new_private_buffer(state_elements, DType::F32, "qwen35-conv-replay")?,
        };
        let pipeline = named_pipeline(device, "qwen35_conv_replay_f32", &CONV_REPLAY_PIPELINE)?;
        let encoder = device.command_encoder()?;
        encoder.set_label("qwen35-conv-replay");
        encoder.set_compute_pipeline_state(&pipeline);
        let encoder_ref: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        let offset = |layout: &Layout| layout.start_offset() * DType::F32.size_in_bytes();
        encoder_ref.set_input_buffer(0, Some(initial_state.buffer()), offset(initial_layout));
        encoder_ref.set_input_buffer(1, Some(conv_inputs.buffer()), offset(inputs_layout));
        encoder_ref.set_output_buffer(2, Some(&output), 0);
        encoder_ref.set_bytes(3, &(self.conv_dim as u32));
        encoder_ref.set_bytes(4, &(self.kernel_size as u32));
        encoder_ref.set_bytes(5, &(self.replay_len as u32));
        encoder_ref.dispatch_threads(
            objc2_metal::MTLSize {
                width: self.conv_dim,
                height: 1,
                depth: 1,
            },
            candle_metal_kernels::utils::get_block_dims(self.conv_dim.min(256), 1, 1),
        );
        Ok((
            MetalStorage::new(output, device.clone(), state_elements, DType::F32),
            Shape::from((self.conv_dim, self.kernel_size)),
        ))
    }
}

fn reusable_private_f32_buffer(
    target: &Tensor,
    initial: &Tensor,
    expected_elements: usize,
) -> Option<std::sync::Arc<candle_metal_kernels::metal::Buffer>> {
    if !target.device().same_device(initial.device()) || target.dtype() != DType::F32 {
        return None;
    }
    let (target_storage, target_layout) = target.storage_and_layout();
    let (initial_storage, _) = initial.storage_and_layout();
    let (candle_core::Storage::Metal(target_metal), candle_core::Storage::Metal(initial_metal)) =
        (&*target_storage, &*initial_storage)
    else {
        return None;
    };
    let expected_bytes = expected_elements.checked_mul(DType::F32.size_in_bytes())?;
    if !target_layout.is_contiguous()
        || target_layout.start_offset() != 0
        || target_metal.buffer().length() != expected_bytes
        || std::ptr::eq(
            std::ptr::from_ref(target_metal.buffer().as_ref()) as *const (),
            std::ptr::from_ref(initial_metal.buffer().as_ref()) as *const (),
        )
    {
        return None;
    }
    Some(std::sync::Arc::new(target_metal.buffer().clone()))
}

pub(super) fn replay_conv_with_output(
    initial_conv_state: &Tensor,
    conv_inputs: &Tensor,
    replay_len: usize,
    reuse_target: Option<&Tensor>,
) -> anyhow::Result<Tensor> {
    let (conv_dim, kernel_size) = initial_conv_state.dims2()?;
    let (tape_rows, input_dim) = conv_inputs.dims2()?;
    anyhow::ensure!(
        conv_dim == input_dim && (1..=tape_rows).contains(&replay_len),
        "Qwen3.5 conv replay geometry mismatch"
    );
    let reuse_output = reuse_target.and_then(|target| {
        reusable_private_f32_buffer(target, initial_conv_state, conv_dim * kernel_size)
    });
    initial_conv_state
        .apply_op2_no_bwd(
            conv_inputs,
            &ConvReplay {
                conv_dim,
                kernel_size,
                tape_rows,
                replay_len,
                reuse_output,
            },
        )
        .map_err(Into::into)
}

#[cfg(test)]
pub(super) fn replay(
    state: &Tensor,
    keys: &Tensor,
    deltas: &Tensor,
    decays: &Tensor,
    rows: usize,
) -> anyhow::Result<Tensor> {
    replay_with_output(state, keys, deltas, decays, rows, None)
}

pub(super) fn replay_with_output(
    state: &Tensor,
    keys: &Tensor,
    deltas: &Tensor,
    decays: &Tensor,
    rows: usize,
    reuse_target: Option<&Tensor>,
) -> anyhow::Result<Tensor> {
    let (tape_rows, n_heads, key_dim) = keys.dims3()?;
    let (delta_rows, delta_heads, value_dim) = deltas.dims3()?;
    anyhow::ensure!(
        state.dims3()? == (n_heads, key_dim, value_dim)
            && decays.dims2()? == (tape_rows, n_heads)
            && (delta_rows, delta_heads) == (tape_rows, n_heads),
        "Qwen3.5 replay tensor shapes differ"
    );
    anyhow::ensure!(
        (1..=tape_rows).contains(&rows),
        "Qwen3.5 replay row count is out of range"
    );
    let reuse_output = reuse_target.and_then(|target| {
        reusable_private_f32_buffer(target, state, n_heads * key_dim * value_dim)
    });
    state
        .apply_op3_no_bwd(
            keys,
            deltas,
            &DeltaNetReplay {
                decays,
                rows,
                tape_rows,
                n_heads,
                key_dim,
                value_dim,
                reuse_output,
            },
        )
        .map_err(Into::into)
}

struct DeltaNetStep<'a> {
    v: &'a Tensor,
    beta_raw: &'a Tensor,
    alpha_raw: &'a Tensor,
    a: &'a Tensor,
    dt_bias: &'a Tensor,
    n_heads: usize,
    key_dim: usize,
    value_dim: usize,
}

impl CustomOp3 for DeltaNetStep<'_> {
    fn name(&self) -> &'static str {
        "qwen35-deltanet-step"
    }

    fn cpu_fwd(
        &self,
        _state: &CpuStorage,
        _state_layout: &Layout,
        _q: &CpuStorage,
        _q_layout: &Layout,
        _k: &CpuStorage,
        _k_layout: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("qwen35-deltanet-step is only dispatched on Metal")
    }

    fn metal_fwd(
        &self,
        state: &MetalStorage,
        state_layout: &Layout,
        q: &MetalStorage,
        q_layout: &Layout,
        k: &MetalStorage,
        k_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        for (name, storage, layout) in [
            ("state", state, state_layout),
            ("q", q, q_layout),
            ("k", k, k_layout),
        ] {
            if storage.dtype() != DType::F32 || !layout.is_contiguous() {
                candle_core::bail!("{name} must be contiguous f32 for Qwen3.5 DeltaNet")
            }
        }

        let (v_guard, v_layout) = self.v.storage_and_layout();
        let (beta_guard, beta_layout) = self.beta_raw.storage_and_layout();
        let (alpha_guard, alpha_layout) = self.alpha_raw.storage_and_layout();
        let (a_guard, a_layout) = self.a.storage_and_layout();
        let (dt_guard, dt_layout) = self.dt_bias.storage_and_layout();
        let v = metal_storage("v", &v_guard, v_layout)?;
        let beta = metal_storage("beta_raw", &beta_guard, beta_layout)?;
        let alpha = metal_storage("alpha_raw", &alpha_guard, alpha_layout)?;
        let a = metal_storage("a", &a_guard, a_layout)?;
        let dt = metal_storage("dt_bias", &dt_guard, dt_layout)?;

        let state_elements = self.n_heads * self.key_dim * self.value_dim;
        let y_elements = self.n_heads * self.value_dim;
        let output_elements = state_elements + y_elements;
        let device = state.device();
        let output = device
            .new_buffer_builder()
            .with_size_for(output_elements, DType::F32)
            .with_label("qwen35-deltanet-step")
            .build()?;
        let pipeline = pipeline(device)?;
        let encoder = device.command_encoder()?;
        encoder.set_label("qwen35-deltanet-step");
        encoder.set_compute_pipeline_state(&pipeline);
        let encoder_ref: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        let offset = |layout: &Layout| layout.start_offset() * DType::F32.size_in_bytes();
        encoder_ref.set_input_buffer(0, Some(state.buffer()), offset(state_layout));
        encoder_ref.set_input_buffer(1, Some(q.buffer()), offset(q_layout));
        encoder_ref.set_input_buffer(2, Some(k.buffer()), offset(k_layout));
        encoder_ref.set_input_buffer(3, Some(v.buffer()), offset(v_layout));
        encoder_ref.set_input_buffer(4, Some(beta.buffer()), offset(beta_layout));
        encoder_ref.set_input_buffer(5, Some(alpha.buffer()), offset(alpha_layout));
        encoder_ref.set_input_buffer(6, Some(a.buffer()), offset(a_layout));
        encoder_ref.set_input_buffer(7, Some(dt.buffer()), offset(dt_layout));
        encoder_ref.set_output_buffer(8, Some(&output), 0);
        encoder_ref.set_bytes(9, &(self.n_heads as u32));
        encoder_ref.set_bytes(10, &(self.key_dim as u32));
        encoder_ref.set_bytes(11, &(self.value_dim as u32));
        let grid = objc2_metal::MTLSize {
            width: y_elements,
            height: 1,
            depth: 1,
        };
        let group = candle_metal_kernels::utils::get_block_dims(y_elements.min(256), 1, 1);
        encoder_ref.dispatch_threads(grid, group);

        Ok((
            MetalStorage::new(output, device.clone(), output_elements, DType::F32),
            Shape::from(output_elements),
        ))
    }
}

fn metal_storage<'a>(
    name: &str,
    storage: &'a Storage,
    layout: &Layout,
) -> Result<&'a MetalStorage> {
    let storage = match storage {
        Storage::Metal(storage) => storage,
        _ => candle_core::bail!("{name} is not on Metal"),
    };
    if storage.dtype() != DType::F32 || !layout.is_contiguous() {
        candle_core::bail!("{name} must be contiguous f32 for Qwen3.5 DeltaNet")
    }
    Ok(storage)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn step(
    state: &Tensor,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    beta_raw: &Tensor,
    alpha_raw: &Tensor,
    a: &Tensor,
    dt_bias: &Tensor,
) -> anyhow::Result<(Tensor, Tensor)> {
    let (n_heads, key_dim, value_dim) = state.dims3()?;
    let op = DeltaNetStep {
        v,
        beta_raw,
        alpha_raw,
        a,
        dt_bias,
        n_heads,
        key_dim,
        value_dim,
    };
    let packed = state.apply_op3_no_bwd(q, k, &op)?;
    let state_elements = n_heads * key_dim * value_dim;
    let y_elements = n_heads * value_dim;
    let next_state = packed
        .narrow(0, 0, state_elements)?
        .reshape((n_heads, key_dim, value_dim))?;
    let y = packed
        .narrow(0, state_elements, y_elements)?
        .reshape((n_heads, value_dim))?;
    Ok((y, next_state))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen_pipeline_cache_is_scoped_to_device_id() -> anyhow::Result<()> {
        let Some(first) = crate::test_metal_device() else {
            return Ok(());
        };
        let second = Device::new_metal(0)?;
        let first_id = first.as_metal_device()?.id();
        let second_id = second.as_metal_device()?.id();
        assert_ne!(first_id, second_id);

        let cache = OnceLock::new();
        named_pipeline_from_source(
            first.as_metal_device()?,
            "qwen35_deltanet_step_f32",
            &cache,
            DELTANET_MSL,
        )?;
        named_pipeline_from_source(
            second.as_metal_device()?,
            "qwen35_deltanet_step_f32",
            &cache,
            DELTANET_MSL,
        )?;
        named_pipeline_from_source(
            first.as_metal_device()?,
            "qwen35_deltanet_step_f32",
            &cache,
            DELTANET_MSL,
        )?;

        let pipelines = cache.get().expect("cache initialized").lock().unwrap();
        assert_eq!(pipelines.len(), 2);
        assert!(pipelines.contains_key(&first_id));
        assert!(pipelines.contains_key(&second_id));
        drop(pipelines);

        let fallback = Mutex::new(HashSet::from([first_id]));
        let fallback_cache = OnceLock::new();
        assert!(
            onchip_prefill_pipeline_with_cache(
                first.as_metal_device()?,
                &fallback_cache,
                &fallback,
            )?
            .is_none()
        );
        assert!(!fallback.lock().unwrap().contains(&second_id));

        // A fallback caused by the first device must not suppress compilation
        // on the second device. If this device cannot compile the specialized
        // kernel, the helper records only that device's own failure.
        let second_result = onchip_prefill_pipeline_with_cache(
            second.as_metal_device()?,
            &fallback_cache,
            &fallback,
        )?;
        if second_result.is_some() {
            assert!(!fallback.lock().unwrap().contains(&second_id));
        } else {
            assert!(fallback.lock().unwrap().contains(&second_id));
        }
        Ok(())
    }

    fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label} length");
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= tolerance,
                "{label}[{index}]: got {actual}, expected {expected}"
            );
        }
    }

    #[test]
    fn metal_step_matches_scalar_reference() -> anyhow::Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        let (n_heads, key_dim, value_dim) = (2, 4, 3);
        let state_values: Vec<f32> = (0..n_heads * key_dim * value_dim)
            .map(|i| (i as f32 + 1.0) * 0.01)
            .collect();
        let q_values: Vec<f32> = vec![0.2, -0.1, 0.3, 0.4, -0.2, 0.5, 0.1, -0.3];
        let k_values: Vec<f32> = vec![0.4, 0.2, -0.3, 0.1, 0.3, -0.4, 0.2, 0.5];
        let v_values: Vec<f32> = vec![0.7, -0.2, 0.4, -0.1, 0.8, 0.3];
        let beta_values: Vec<f32> = vec![0.2, -0.3];
        let alpha_values: Vec<f32> = vec![0.1, 0.4];
        let a_values: Vec<f32> = vec![-0.7, -1.2];
        let dt_values: Vec<f32> = vec![0.05, -0.1];

        let state = Tensor::from_vec(state_values.clone(), (n_heads, key_dim, value_dim), &device)?;
        let q = Tensor::from_vec(q_values.clone(), (n_heads, key_dim), &device)?;
        let k = Tensor::from_vec(k_values.clone(), (n_heads, key_dim), &device)?;
        let v = Tensor::from_vec(v_values.clone(), (n_heads, value_dim), &device)?;
        let beta = Tensor::from_vec(beta_values.clone(), n_heads, &device)?;
        let alpha = Tensor::from_vec(alpha_values.clone(), n_heads, &device)?;
        let a = Tensor::from_vec(a_values.clone(), n_heads, &device)?;
        let dt = Tensor::from_vec(dt_values.clone(), n_heads, &device)?;

        let (actual_y, actual_state) = step(&state, &q, &k, &v, &beta, &alpha, &a, &dt)?;
        let actual_y = actual_y.flatten_all()?.to_vec1::<f32>()?;
        let actual_state = actual_state.flatten_all()?.to_vec1::<f32>()?;

        let mut expected_y = vec![0.0f32; n_heads * value_dim];
        let mut expected_state = vec![0.0f32; state_values.len()];
        for head in 0..n_heads {
            let beta = 1.0 / (1.0 + (-beta_values[head]).exp());
            let dt_input = alpha_values[head] + dt_values[head];
            let softplus = if dt_input <= 20.0 {
                dt_input.exp().ln_1p()
            } else {
                dt_input
            };
            let decay = (a_values[head] * softplus).exp();
            for value in 0..value_dim {
                let mut retrieved = 0.0;
                for d in 0..key_dim {
                    let state_index = (head * key_dim + d) * value_dim + value;
                    let k_value = k_values[head * key_dim + d];
                    retrieved += decay * state_values[state_index] * k_value;
                }
                let y_index = head * value_dim + value;
                let delta = beta * (v_values[y_index] - retrieved);
                for d in 0..key_dim {
                    let state_index = (head * key_dim + d) * value_dim + value;
                    expected_state[state_index] =
                        decay * state_values[state_index] + k_values[head * key_dim + d] * delta;
                    expected_y[y_index] +=
                        expected_state[state_index] * q_values[head * key_dim + d];
                }
            }
        }

        for (index, (actual, expected)) in actual_y.iter().zip(&expected_y).enumerate() {
            assert!(
                (actual - expected).abs() < 1e-4,
                "output {index}: got {actual}, expected {expected}"
            );
        }
        for (index, (actual, expected)) in actual_state.iter().zip(&expected_state).enumerate() {
            assert!(
                (actual - expected).abs() < 1e-4,
                "state {index}: got {actual}, expected {expected}"
            );
        }
        Ok(())
    }

    #[test]
    fn metal_prefill_matches_scalar_reference() -> anyhow::Result<()> {
        assert_metal_scan_matches_scalar_reference(3)
    }

    #[test]
    fn metal_fused_decode_matches_scalar_reference() -> anyhow::Result<()> {
        assert_metal_scan_matches_scalar_reference(1)
    }

    #[test]
    fn metal_fused_decode_gate_matches_existing_epilogue_at_model_geometry() -> anyhow::Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        let (n_k_heads, n_v_heads, key_dim, value_dim, kernel_size) =
            (16usize, 32usize, 128usize, 128usize, 4usize);
        let total_key_dim = n_k_heads * key_dim;
        let total_value_dim = n_v_heads * value_dim;
        let conv_dim = total_key_dim * 2 + total_value_dim;
        let values = |len: usize, modulus: usize, scale: f32| {
            (0..len)
                .map(|index| ((index % modulus) as f32 - (modulus / 2) as f32) * scale)
                .collect::<Vec<_>>()
        };

        let qkv = Tensor::from_vec(values(conv_dim, 31, 0.015), (1, conv_dim), &device)?;
        let conv_state = Tensor::from_vec(
            values(conv_dim * kernel_size, 17, 0.004),
            (conv_dim, kernel_size),
            &device,
        )?;
        let recurrent_state = Tensor::from_vec(
            values(n_v_heads * key_dim * value_dim, 29, 0.0005),
            (n_v_heads, key_dim, value_dim),
            &device,
        )?;
        let conv_weight = Tensor::from_vec(
            values(conv_dim * kernel_size, 11, 0.025),
            (conv_dim, kernel_size),
            &device,
        )?;
        let adversarial = [-30.0f32, -20.0, -1.0, 0.0, 1.0, 20.0, 30.0, 80.0];
        let alpha = Tensor::from_vec(
            (0..n_v_heads)
                .map(|head| adversarial[head % adversarial.len()])
                .collect::<Vec<_>>(),
            (1, n_v_heads),
            &device,
        )?;
        let beta = Tensor::from_vec(
            (0..n_v_heads)
                .map(|head| adversarial[(head + 3) % adversarial.len()])
                .collect::<Vec<_>>(),
            (1, n_v_heads),
            &device,
        )?;
        let a = Tensor::from_vec(
            (0..n_v_heads)
                .map(|head| -0.15 - (head % 7) as f32 * 0.08)
                .collect::<Vec<_>>(),
            n_v_heads,
            &device,
        )?;
        let dt_bias = Tensor::from_vec(values(n_v_heads, 9, 0.02), n_v_heads, &device)?;
        let gate_values = (0..total_value_dim)
            .map(|index| {
                if index.is_multiple_of(97) {
                    adversarial[(index / 97) % adversarial.len()]
                } else {
                    ((index % 37) as f32 - 18.0) * 0.08
                }
            })
            .collect::<Vec<_>>();
        let norm_values = (0..value_dim)
            .map(|column| 0.7 + (column % 13) as f32 * 0.025)
            .collect::<Vec<_>>();
        let mut padded_gate = vec![123.0f32; 5];
        padded_gate.extend_from_slice(&gate_values);
        let gate = Tensor::from_vec(padded_gate, total_value_dim + 5, &device)?
            .narrow(0, 5, total_value_dim)?
            .reshape((1, 1, total_value_dim))?;
        let mut padded_norm = vec![-123.0f32; 3];
        padded_norm.extend_from_slice(&norm_values);
        let norm_weight =
            Tensor::from_vec(padded_norm, value_dim + 3, &device)?.narrow(0, 3, value_dim)?;
        let eps = 1e-6f32;

        let (raw, raw_conv, raw_state, replay, raw_is_gated) = prefill(
            &qkv,
            &conv_state,
            &recurrent_state,
            &conv_weight,
            &alpha,
            &beta,
            &a,
            &dt_bias,
            n_k_heads,
            n_v_heads,
            key_dim,
            value_dim,
            kernel_size,
            false,
            &gate,
            &norm_weight,
            eps,
            false,
        )?;
        assert!(replay.is_none());
        assert!(!raw_is_gated);
        let expected = crate::architectures::fused_norm_metal::try_fused_head_rms_norm_silu_gate(
            &raw,
            &gate,
            &norm_weight,
            1,
            n_v_heads,
            value_dim,
            eps,
        )?
        .expect("model geometry must use the existing fused gate reference");

        // Keep only the outputs alive before synchronization. This exercises
        // the command buffer's ownership of every newly fused input buffer.
        let (actual, actual_conv, actual_state) = {
            let mut padded_gate = vec![321.0f32; 7];
            padded_gate.extend_from_slice(&gate_values);
            let actual_gate = Tensor::from_vec(padded_gate, total_value_dim + 7, &device)?
                .narrow(0, 7, total_value_dim)?
                .reshape((1, 1, total_value_dim))?;
            let mut padded_norm = vec![-321.0f32; 2];
            padded_norm.extend_from_slice(&norm_values);
            let actual_norm =
                Tensor::from_vec(padded_norm, value_dim + 2, &device)?.narrow(0, 2, value_dim)?;
            let (output, conv, state, replay, output_is_gated) = prefill(
                &qkv,
                &conv_state,
                &recurrent_state,
                &conv_weight,
                &alpha,
                &beta,
                &a,
                &dt_bias,
                n_k_heads,
                n_v_heads,
                key_dim,
                value_dim,
                kernel_size,
                false,
                &actual_gate,
                &actual_norm,
                eps,
                true,
            )?;
            assert!(replay.is_none());
            assert!(output_is_gated);
            (output, conv, state)
        };
        device.synchronize()?;

        assert_close(
            &actual.flatten_all()?.to_vec1::<f32>()?,
            &expected.flatten_all()?.to_vec1::<f32>()?,
            2e-6,
            "gated_output",
        );
        assert_close(
            &actual_conv.flatten_all()?.to_vec1::<f32>()?,
            &raw_conv.flatten_all()?.to_vec1::<f32>()?,
            0.0,
            "conv_state",
        );
        assert_close(
            &actual_state.flatten_all()?.to_vec1::<f32>()?,
            &raw_state.flatten_all()?.to_vec1::<f32>()?,
            0.0,
            "recurrent_state",
        );

        Ok(())
    }

    #[test]
    fn specialized_fused_decode_matches_generic_kernel_at_model_geometry() -> anyhow::Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        let (n_k_heads, n_v_heads, key_dim, value_dim, kernel_size) =
            (16usize, 48usize, 128usize, 128usize, 4usize);
        let total_key_dim = n_k_heads * key_dim;
        let total_value_dim = n_v_heads * value_dim;
        let conv_dim = total_key_dim * 2 + total_value_dim;
        let values = |len: usize, modulus: usize, scale: f32| {
            (0..len)
                .map(|index| ((index % modulus) as f32 - (modulus / 2) as f32) * scale)
                .collect::<Vec<_>>()
        };
        let qkv = Tensor::from_vec(values(conv_dim, 31, 0.015), conv_dim, &device)?;
        let conv_state = Tensor::from_vec(
            values(conv_dim * kernel_size, 17, 0.004),
            (conv_dim, kernel_size),
            &device,
        )?;
        let recurrent_state = Tensor::from_vec(
            values(n_v_heads * key_dim * value_dim, 29, 0.0005),
            (n_v_heads, key_dim, value_dim),
            &device,
        )?;
        let conv_weight = Tensor::from_vec(
            values(conv_dim * kernel_size, 11, 0.025),
            (conv_dim, kernel_size),
            &device,
        )?;
        let adversarial = [-30.0f32, -20.0, -1.0, 0.0, 1.0, 20.0, 30.0, 80.0];
        let per_head = |shift: usize| {
            (0..n_v_heads)
                .map(|head| adversarial[(head + shift) % adversarial.len()])
                .collect::<Vec<_>>()
        };
        let alpha = Tensor::from_vec(per_head(0), n_v_heads, &device)?;
        let beta = Tensor::from_vec(per_head(3), n_v_heads, &device)?;
        let a = Tensor::from_vec(
            (0..n_v_heads)
                .map(|head| -0.15 - (head % 7) as f32 * 0.08)
                .collect::<Vec<_>>(),
            n_v_heads,
            &device,
        )?;
        let dt_bias = Tensor::from_vec(values(n_v_heads, 9, 0.02), n_v_heads, &device)?;
        let gate = Tensor::from_vec(values(total_value_dim, 37, 0.08), total_value_dim, &device)?;
        let norm_weight = Tensor::from_vec(
            (0..value_dim)
                .map(|column| 0.7 + (column % 13) as f32 * 0.025)
                .collect::<Vec<_>>(),
            value_dim,
            &device,
        )?;

        for fuse_gate in [0u32, 1u32, 2u32] {
            let run = |specialized: bool| -> anyhow::Result<Vec<f32>> {
                let (output, conv, state) = fused_decode(
                    &qkv,
                    &conv_state,
                    &recurrent_state,
                    &conv_weight,
                    &alpha,
                    &beta,
                    &a,
                    &dt_bias,
                    &gate,
                    &norm_weight,
                    1e-6,
                    fuse_gate,
                    n_k_heads,
                    n_v_heads,
                    key_dim,
                    value_dim,
                    kernel_size,
                    specialized,
                    false,
                    None,
                )?;
                let mut packed = state.flatten_all()?.to_vec1::<f32>()?;
                packed.extend(output.flatten_all()?.to_vec1::<f32>()?);
                packed.extend(conv.flatten_all()?.to_vec1::<f32>()?);
                Ok(packed)
            };
            let expected = run(false)?;
            let actual = run(true)?;
            let state_elements = n_v_heads * key_dim * value_dim;
            let (expected_state, expected_rest) = expected.split_at(state_elements);
            let (actual_state, actual_rest) = actual.split_at(state_elements);
            let (expected_y, expected_conv) = expected_rest.split_at(total_value_dim);
            let (actual_y, actual_conv) = actual_rest.split_at(total_value_dim);
            // Only the summation order of the two key-row dot products differs.
            assert_close(actual_state, expected_state, 1e-6, "recurrent_state");
            assert_close(actual_y, expected_y, 1e-5, "output");
            assert_close(actual_conv, expected_conv, 0.0, "conv_state");
        }
        Ok(())
    }

    /// Single-token decode must hand back each persistent state in its own
    /// exact-size buffer, so the per-token compaction pass has nothing to
    /// copy, and must match the multi-token scan kernel.
    #[test]
    fn fused_decode_states_own_exact_buffers_and_match_scan() -> anyhow::Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        let (n_k_heads, n_v_heads, key_dim, value_dim, kernel_size) =
            (16usize, 48usize, 128usize, 128usize, 4usize);
        let total_value_dim = n_v_heads * value_dim;
        let conv_dim = n_k_heads * key_dim * 2 + total_value_dim;
        let state_elements = n_v_heads * key_dim * value_dim;
        let values = |len: usize, modulus: usize, scale: f32| {
            (0..len)
                .map(|index| ((index % modulus) as f32 - (modulus / 2) as f32) * scale)
                .collect::<Vec<_>>()
        };
        let qkv = Tensor::from_vec(values(2 * conv_dim, 31, 0.015), (2, conv_dim), &device)?;
        let conv_state = Tensor::from_vec(
            values(conv_dim * kernel_size, 17, 0.004),
            (conv_dim, kernel_size),
            &device,
        )?;
        let recurrent_state = Tensor::from_vec(
            values(state_elements, 29, 0.0005),
            (n_v_heads, key_dim, value_dim),
            &device,
        )?;
        let conv_weight = Tensor::from_vec(
            values(conv_dim * kernel_size, 11, 0.025),
            (conv_dim, kernel_size),
            &device,
        )?;
        let alpha = Tensor::from_vec(values(2 * n_v_heads, 7, 0.3), (2, n_v_heads), &device)?;
        let beta = Tensor::from_vec(values(2 * n_v_heads, 5, 0.4), (2, n_v_heads), &device)?;
        let a = Tensor::from_vec(
            (0..n_v_heads)
                .map(|head| -0.15 - (head % 7) as f32 * 0.08)
                .collect::<Vec<_>>(),
            n_v_heads,
            &device,
        )?;
        let dt_bias = Tensor::from_vec(values(n_v_heads, 9, 0.02), n_v_heads, &device)?;
        let gate = Tensor::zeros((1, 1, total_value_dim), DType::F32, &device)?;
        let norm_weight = Tensor::ones(value_dim, DType::F32, &device)?;
        let scan = |qkv: &Tensor, conv: &Tensor, state: &Tensor, alpha: &Tensor, beta: &Tensor| {
            prefill(
                qkv,
                conv,
                state,
                &conv_weight,
                alpha,
                beta,
                &a,
                &dt_bias,
                n_k_heads,
                n_v_heads,
                key_dim,
                value_dim,
                kernel_size,
                false,
                &gate,
                &norm_weight,
                1e-6,
                false,
            )
        };
        let buffer = |tensor: &Tensor| -> anyhow::Result<(usize, usize, usize)> {
            let (storage, layout) = tensor.storage_and_layout();
            let Storage::Metal(storage) = &*storage else {
                anyhow::bail!("state left Metal");
            };
            Ok((
                std::ptr::from_ref(storage.buffer()) as usize,
                storage.buffer().length(),
                layout.start_offset(),
            ))
        };

        let (expected_output, expected_conv, expected_state, _, _) =
            scan(&qkv, &conv_state, &recurrent_state, &alpha, &beta)?;
        let mut conv = conv_state.clone();
        let mut state = recurrent_state.clone();
        let mut outputs = Vec::new();
        for token in 0..2 {
            let (output, next_conv, next_state, replay, gated) = scan(
                &qkv.narrow(0, token, 1)?.contiguous()?,
                &conv,
                &state,
                &alpha.narrow(0, token, 1)?.contiguous()?,
                &beta.narrow(0, token, 1)?.contiguous()?,
            )?;
            assert!(replay.is_none() && !gated);
            let (state_buffer, state_bytes, state_offset) = buffer(&next_state)?;
            let (conv_buffer, conv_bytes, conv_offset) = buffer(&next_conv)?;
            let (output_buffer, _, _) = buffer(&output)?;
            assert_eq!(state_bytes, state_elements * size_of::<f32>());
            assert_eq!(conv_bytes, conv_dim * kernel_size * size_of::<f32>());
            assert_eq!((state_offset, conv_offset), (0, 0));
            assert!(state_buffer != conv_buffer && state_buffer != output_buffer);
            assert!(conv_buffer != output_buffer);
            assert_ne!(
                state_buffer,
                buffer(&state)?.0,
                "decode must not write in place"
            );

            // The per-token compaction pass must keep these buffers as-is.
            let mut cache =
                crate::architectures::LayerCache::DeltaNet(crate::architectures::DeltaNetCache {
                    conv_state: next_conv,
                    recurrent_state: next_state,
                    speculative_state: None,
                    state_owner: std::sync::Arc::new(()),
                });
            crate::architectures::compact_fixed_layer_cache(&mut cache)?;
            let crate::architectures::LayerCache::DeltaNet(cache) = cache else {
                unreachable!()
            };
            assert_eq!(buffer(&cache.recurrent_state)?.0, state_buffer);
            assert_eq!(buffer(&cache.conv_state)?.0, conv_buffer);
            assert_eq!(
                crate::architectures::live_layer_cache_bytes(
                    &crate::architectures::LayerCache::DeltaNet(
                        crate::architectures::DeltaNetCache {
                            conv_state: cache.conv_state.clone(),
                            recurrent_state: cache.recurrent_state.clone(),
                            speculative_state: None,
                            state_owner: std::sync::Arc::new(()),
                        }
                    )
                )?,
                state_bytes + conv_bytes
            );
            conv = cache.conv_state;
            state = cache.recurrent_state;
            outputs.push(output);
        }
        device.synchronize()?;

        // The scan and decode kernels sum the same terms in different orders.
        assert_close(
            &Tensor::cat(&outputs, 0)?.flatten_all()?.to_vec1::<f32>()?,
            &expected_output.flatten_all()?.to_vec1::<f32>()?,
            2e-5,
            "output",
        );
        assert_close(
            &state.flatten_all()?.to_vec1::<f32>()?,
            &expected_state.flatten_all()?.to_vec1::<f32>()?,
            2e-6,
            "recurrent_state",
        );
        assert_close(
            &conv.flatten_all()?.to_vec1::<f32>()?,
            &expected_conv.flatten_all()?.to_vec1::<f32>()?,
            0.0,
            "conv_state",
        );
        // The original inputs stay untouched for any rollback checkpoint.
        assert_eq!(
            recurrent_state.flatten_all()?.to_vec1::<f32>()?,
            values(state_elements, 29, 0.0005)
        );
        Ok(())
    }

    #[test]
    fn metal_decode_batch_128_matches_single_lane_fused_decode() -> anyhow::Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        let (batch, n_k_heads, n_v_heads, key_dim, value_dim, kernel_size) =
            (6usize, 16usize, 32usize, 128usize, 128usize, 4usize);
        let total_value_dim = n_v_heads * value_dim;
        let conv_dim = n_k_heads * key_dim * 2 + total_value_dim;
        let state_elements = n_v_heads * key_dim * value_dim;
        let values = |len: usize, modulus: usize, scale: f32, offset: usize| {
            (0..len)
                .map(|i| ((((i + offset) % modulus) as f32) - (modulus / 2) as f32) * scale)
                .collect::<Vec<_>>()
        };
        let qkv_all = Tensor::from_vec(
            values(batch * conv_dim, 31, 0.015, 3),
            (batch, conv_dim),
            &device,
        )?;
        let z_all = Tensor::from_vec(
            values(batch * total_value_dim, 23, 0.02, 7),
            (batch, total_value_dim),
            &device,
        )?;
        let alpha_all = Tensor::from_vec(
            values(batch * n_v_heads, 7, 0.3, 1),
            (batch, n_v_heads),
            &device,
        )?;
        let beta_all = Tensor::from_vec(
            values(batch * n_v_heads, 5, 0.4, 2),
            (batch, n_v_heads),
            &device,
        )?;
        let conv_weight = Tensor::from_vec(
            values(conv_dim * kernel_size, 11, 0.025, 5),
            (conv_dim, kernel_size),
            &device,
        )?;
        let a = Tensor::from_vec(
            (0..n_v_heads)
                .map(|h| -0.15 - (h % 7) as f32 * 0.08)
                .collect::<Vec<_>>(),
            n_v_heads,
            &device,
        )?;
        let dt_bias = Tensor::from_vec(values(n_v_heads, 9, 0.02, 4), n_v_heads, &device)?;
        let norm_weight = Tensor::from_vec(
            (0..value_dim)
                .map(|i| 0.9 + (i % 5) as f32 * 0.05)
                .collect::<Vec<_>>(),
            value_dim,
            &device,
        )?;

        let mut convs_ref = Vec::new();
        let mut recs_ref = Vec::new();
        let mut convs_bat = Vec::new();
        let mut recs_bat = Vec::new();
        for lane in 0..batch {
            let cs = Tensor::from_vec(
                values(conv_dim * kernel_size, 17, 0.004, lane * 13),
                (conv_dim, kernel_size),
                &device,
            )?;
            let rs = Tensor::from_vec(
                values(state_elements, 29, 0.0005, lane * 19),
                (n_v_heads, key_dim, value_dim),
                &device,
            )?;
            convs_ref.push(cs.clone());
            recs_ref.push(rs.clone());
            convs_bat.push(cs.force_contiguous()?);
            recs_bat.push(rs.force_contiguous()?);
        }

        let mut ref_outs = Vec::new();
        let mut ref_convs = Vec::new();
        let mut ref_recs = Vec::new();
        for lane in 0..batch {
            let (out, cs, rs, _, gated) = prefill_with_gate_mode_and_reuse(
                &qkv_all.narrow(0, lane, 1)?.contiguous()?,
                &convs_ref[lane],
                &recs_ref[lane],
                &conv_weight,
                &alpha_all.narrow(0, lane, 1)?.contiguous()?,
                &beta_all.narrow(0, lane, 1)?.contiguous()?,
                &a,
                &dt_bias,
                n_k_heads,
                n_v_heads,
                key_dim,
                value_dim,
                kernel_size,
                false,
                &z_all.narrow(0, lane, 1)?.contiguous()?.unsqueeze(0)?,
                &norm_weight,
                1e-6,
                2,
                false,
                None,
                None,
                false,
            )?;
            assert!(gated);
            ref_outs.push(out.reshape((1, total_value_dim))?);
            ref_convs.push(cs);
            ref_recs.push(rs);
        }
        let ref_y = Tensor::cat(&ref_outs, 0)?;

        let lane_specs: Vec<DeltaNetBatchLane<'_>> = (0..batch)
            .map(|lane| DeltaNetBatchLane {
                conv_state: &convs_bat[lane],
                rec_state: &recs_bat[lane],
                in_place_state: lane % 2 == 0,
                reuse_conv_state: None,
            })
            .collect();
        let (got_y, got_states) = decode_batch_128(
            &qkv_all,
            &z_all,
            &alpha_all,
            &beta_all,
            &conv_weight,
            &a,
            &dt_bias,
            &norm_weight,
            n_k_heads,
            n_v_heads,
            kernel_size,
            1e-6,
            2,
            &lane_specs,
        )?;
        assert_close(
            &got_y.flatten_all()?.to_vec1::<f32>()?,
            &ref_y.flatten_all()?.to_vec1::<f32>()?,
            1e-6,
            "batched y_out",
        );
        for lane in 0..batch {
            assert_close(
                &got_states[lane].0.flatten_all()?.to_vec1::<f32>()?,
                &ref_convs[lane].flatten_all()?.to_vec1::<f32>()?,
                0.0,
                "batched conv_state",
            );
            assert_close(
                &got_states[lane].1.flatten_all()?.to_vec1::<f32>()?,
                &ref_recs[lane].flatten_all()?.to_vec1::<f32>()?,
                1e-6,
                "batched rec_state",
            );
        }
        Ok(())
    }

    fn assert_metal_scan_matches_scalar_reference(seq_len: usize) -> anyhow::Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        let (n_k_heads, n_v_heads, key_dim, value_dim, kernel_size) = (2, 4, 4, 3, 3);
        let total_key_dim = n_k_heads * key_dim;
        let total_value_dim = n_v_heads * value_dim;
        let conv_dim = total_key_dim * 2 + total_value_dim;

        let qkv_values = (0..seq_len * conv_dim)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.03)
            .collect::<Vec<_>>();
        let conv_state_values = (0..conv_dim * kernel_size)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.01)
            .collect::<Vec<_>>();
        let conv_weight_values = (0..conv_dim * kernel_size)
            .map(|i| match i % kernel_size {
                0 => 0.2,
                1 => -0.1,
                _ => 0.3,
            })
            .collect::<Vec<_>>();
        let recurrent_state_values = (0..n_v_heads * key_dim * value_dim)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.005)
            .collect::<Vec<_>>();
        let alpha_values = if seq_len == 1 {
            vec![-30.0, -20.0, 20.0, 30.0]
        } else {
            (0..seq_len * n_v_heads)
                .map(|i| ((i % 5) as f32 - 2.0) * 0.1)
                .collect::<Vec<_>>()
        };
        let beta_values = if seq_len == 1 {
            vec![-30.0, -1.0, 1.0, 30.0]
        } else {
            (0..seq_len * n_v_heads)
                .map(|i| ((i % 7) as f32 - 3.0) * 0.08)
                .collect::<Vec<_>>()
        };
        let gate_values = (0..seq_len * total_value_dim)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.04)
            .collect::<Vec<_>>();
        let norm_values = (0..value_dim)
            .map(|i| 0.8 + i as f32 * 0.03)
            .collect::<Vec<_>>();
        let a_values = vec![-0.7, -0.9, -1.1, -1.3];
        let dt_values = vec![0.05, -0.1, 0.15, 0.0];

        let qkv = Tensor::from_vec(qkv_values.clone(), (seq_len, conv_dim), &device)?;
        let conv_state =
            Tensor::from_vec(conv_state_values.clone(), (conv_dim, kernel_size), &device)?;
        let recurrent_state = Tensor::from_vec(
            recurrent_state_values.clone(),
            (n_v_heads, key_dim, value_dim),
            &device,
        )?;
        let conv_weight =
            Tensor::from_vec(conv_weight_values.clone(), (conv_dim, kernel_size), &device)?;
        let alpha = Tensor::from_vec(alpha_values.clone(), (seq_len, n_v_heads), &device)?;
        let beta = Tensor::from_vec(beta_values.clone(), (seq_len, n_v_heads), &device)?;
        let gate = Tensor::from_vec(gate_values, (1, seq_len, total_value_dim), &device)?;
        let norm_weight = Tensor::from_vec(norm_values, value_dim, &device)?;
        let a = Tensor::from_vec(a_values.clone(), n_v_heads, &device)?;
        let dt = Tensor::from_vec(dt_values.clone(), n_v_heads, &device)?;

        let record_replay = seq_len > 1;
        let (
            actual_output,
            actual_conv_state,
            actual_recurrent_state,
            replay_terms,
            output_is_gated,
        ) = prefill(
            &qkv,
            &conv_state,
            &recurrent_state,
            &conv_weight,
            &alpha,
            &beta,
            &a,
            &dt,
            n_k_heads,
            n_v_heads,
            key_dim,
            value_dim,
            kernel_size,
            record_replay,
            &gate,
            &norm_weight,
            1e-6,
            false,
        )?;
        assert!(!output_is_gated);
        if let Some(replay_terms) = replay_terms.as_ref() {
            assert_eq!(replay_terms.keys.dims(), &[seq_len, n_v_heads, key_dim]);
            assert_eq!(replay_terms.deltas.dims(), &[seq_len, n_v_heads, value_dim]);
            assert_eq!(replay_terms.decays.dims(), &[seq_len, n_v_heads]);
            for tensor in [
                &replay_terms.keys,
                &replay_terms.deltas,
                &replay_terms.decays,
            ] {
                let (storage, layout) = tensor.storage_and_layout();
                let Storage::Metal(storage) = &*storage else {
                    panic!("replay terms must use Metal");
                };
                assert_eq!(layout.start_offset(), 0);
                assert_eq!(
                    storage.buffer().length(),
                    tensor.elem_count() * DType::F32.size_in_bytes()
                );
            }
        } else {
            assert!(!record_replay);
        }

        let mut histories = conv_state_values
            .chunks_exact(kernel_size)
            .map(<[f32]>::to_vec)
            .collect::<Vec<_>>();
        let mut conv_values = vec![0.0f32; seq_len * conv_dim];
        for token in 0..seq_len {
            for channel in 0..conv_dim {
                histories[channel].rotate_left(1);
                histories[channel][kernel_size - 1] = qkv_values[token * conv_dim + channel];
                let value = histories[channel]
                    .iter()
                    .zip(&conv_weight_values[channel * kernel_size..(channel + 1) * kernel_size])
                    .map(|(value, weight)| value * weight)
                    .sum::<f32>();
                conv_values[token * conv_dim + channel] = value / (1.0 + (-value).exp());
            }
        }

        let mut expected_state = recurrent_state_values;
        let mut expected_output = vec![0.0f32; seq_len * total_value_dim];
        let mut expected_snapshots = Vec::with_capacity(seq_len * expected_state.len());
        for token in 0..seq_len {
            for head in 0..n_v_heads {
                let qk_head = head % n_k_heads;
                let q = (0..key_dim)
                    .map(|column| conv_values[token * conv_dim + qk_head * key_dim + column])
                    .collect::<Vec<_>>();
                let k = (0..key_dim)
                    .map(|column| {
                        conv_values[token * conv_dim + total_key_dim + qk_head * key_dim + column]
                    })
                    .collect::<Vec<_>>();
                let q_scale = 1.0
                    / ((q.iter().map(|value| value * value).sum::<f32>() + 1e-12).sqrt()
                        * (key_dim as f32).sqrt());
                let k_scale =
                    1.0 / (k.iter().map(|value| value * value).sum::<f32>() + 1e-12).sqrt();
                let gate_index = token * n_v_heads + head;
                let beta = 1.0 / (1.0 + (-beta_values[gate_index]).exp());
                let dt_input = alpha_values[gate_index] + dt_values[head];
                let softplus = if dt_input <= 20.0 {
                    dt_input.exp().ln_1p()
                } else {
                    dt_input
                };
                let decay = (a_values[head] * softplus).exp();

                for value in 0..value_dim {
                    let mut retrieved = 0.0f32;
                    for (column, k_value) in k.iter().enumerate() {
                        let state_index = (head * key_dim + column) * value_dim + value;
                        retrieved += decay * expected_state[state_index] * k_value * k_scale;
                    }
                    let v = conv_values
                        [token * conv_dim + 2 * total_key_dim + head * value_dim + value];
                    let delta = beta * (v - retrieved);
                    let mut y = 0.0f32;
                    for (column, (k_value, q_value)) in k.iter().zip(&q).enumerate() {
                        let state_index = (head * key_dim + column) * value_dim + value;
                        let next = decay * expected_state[state_index] + k_value * k_scale * delta;
                        expected_state[state_index] = next;
                        y += next * q_value * q_scale;
                    }
                    expected_output[token * total_value_dim + head * value_dim + value] = y;
                }
            }
            expected_snapshots.extend_from_slice(&expected_state);
        }
        let expected_conv_state = histories.into_iter().flatten().collect::<Vec<_>>();

        assert_close(
            &actual_output.flatten_all()?.to_vec1::<f32>()?,
            &expected_output,
            2e-5,
            "output",
        );
        assert_close(
            &actual_conv_state.flatten_all()?.to_vec1::<f32>()?,
            &expected_conv_state,
            2e-6,
            "conv_state",
        );
        assert_close(
            &actual_recurrent_state.flatten_all()?.to_vec1::<f32>()?,
            &expected_state,
            2e-5,
            "recurrent_state",
        );
        if let Some(replay_terms) = replay_terms {
            for rows in 1..=seq_len {
                let replayed = replay(
                    &recurrent_state,
                    &replay_terms.keys,
                    &replay_terms.deltas,
                    &replay_terms.decays,
                    rows,
                )?;
                let start = (rows - 1) * expected_state.len();
                assert_close(
                    &replayed.flatten_all()?.to_vec1::<f32>()?,
                    &expected_snapshots[start..start + expected_state.len()],
                    2e-5,
                    "recurrent_replay",
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod onchip_tests;
