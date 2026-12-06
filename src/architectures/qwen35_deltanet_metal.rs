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
constant constexpr uint DELTANET_DECODE_SPLIT = 4;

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
    threadgroup float partial[SPLIT * D];
    threadgroup float y_values[D];
    threadgroup float norm_sums[8];
    threadgroup float head_terms[4];

    if (head >= n_v_heads) {
        return;
    }

    const uint total_key_dim = n_k_heads * D;
    const uint total_value_dim = n_v_heads * D;
    const uint qk_head = head % n_k_heads;

    if (tid < D) {
        const uint q_channel = qk_head * D + tid;
        const uint k_channel = total_key_dim + q_channel;
        const uint v_channel = 2 * total_key_dim + head * D + tid;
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

        float q_value = 0.0f;
        float k_value = 0.0f;
        float v_value = 0.0f;
        for (uint index = 0; index < kernel_size; ++index) {
            q_value += q_history[index] * conv_weight[q_channel * kernel_size + index];
            k_value += k_history[index] * conv_weight[k_channel * kernel_size + index];
            v_value += v_history[index] * conv_weight[v_channel * kernel_size + index];
            conv_out[v_channel * kernel_size + index] = v_history[index];
        }
        q_value = q_value / (1.0f + exp(-q_value));
        k_value = k_value / (1.0f + exp(-k_value));
        q_values[tid] = q_value;
        k_values[tid] = k_value;
        v_values[tid] = v_value / (1.0f + exp(-v_value));

        // The tiled GQA order maps the first n_k_heads value heads one-to-one
        // with key heads. Those groups own the shared Q/K convolution state.
        if (head < n_k_heads) {
            for (uint index = 0; index < kernel_size; ++index) {
                conv_out[q_channel * kernel_size + index] = q_history[index];
                conv_out[k_channel * kernel_size + index] = k_history[index];
            }
        }
        const float q_sum = simd_sum(q_value * q_value);
        const float k_sum = simd_sum(k_value * k_value);
        if (simd_lane == 0) {
            norm_sums[simd_id] = q_sum;
            norm_sums[4 + simd_id] = k_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        const float q_sum = (norm_sums[0] + norm_sums[1]) + (norm_sums[2] + norm_sums[3]);
        const float k_sum = (norm_sums[4] + norm_sums[5]) + (norm_sums[6] + norm_sums[7]);
        head_terms[0] = rsqrt(q_sum + 1.0e-12f) * rsqrt(float(D));
        head_terms[1] = rsqrt(k_sum + 1.0e-12f);
        head_terms[2] = 1.0f / (1.0f + exp(-beta_raw[head]));
        const float dt_input = alpha_raw[head] + dt_bias[head];
        const float dt = dinf_softplus(dt_input);
        head_terms[3] = exp(a[head] * dt);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint column = tid % D;
    const uint slice = tid / D;
    const uint row0 = slice * CHUNK;
    const uint base = head * D * D + row0 * D + column;
    const float decay = head_terms[3];
    const float k_scale = head_terms[1];
    const float q_scale = head_terms[0];

    float rows[CHUNK];
    float retrieved_part = 0.0f;
    for (uint row = 0; row < CHUNK; ++row) {
        rows[row] = state[base + row * D];
        retrieved_part += decay * rows[row] * (k_values[row0 + row] * k_scale);
    }
    partial[slice * D + column] = retrieved_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float retrieved = 0.0f;
    for (uint part = 0; part < SPLIT; ++part) {
        retrieved += partial[part * D + column];
    }
    const float delta = head_terms[2] * (v_values[column] - retrieved);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y_part = 0.0f;
    for (uint row = 0; row < CHUNK; ++row) {
        const float next = decay * rows[row] + (k_values[row0 + row] * k_scale) * delta;
        state_out[base + row * D] = next;
        y_part += next * (q_values[row0 + row] * q_scale);
    }
    partial[slice * D + column] = y_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < D) {
        float y = 0.0f;
        for (uint part = 0; part < SPLIT; ++part) {
            y += partial[part * D + tid];
        }
        y_values[tid] = y;
    }

    if (fuse_gate == 0) {
        if (tid < D) {
            y_out[head * D + tid] = y_values[tid];
        }
        return;
    }

    // Match dinf_head_rmsnorm_silu_gate_f32's 64-lane reduction order exactly.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64) {
        float sum_sq = 0.0f;
        for (uint index = tid; index < 128; index += 64) {
            const float value = y_values[index];
            sum_sq += value * value;
        }
        partial[tid] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < D) {
        const uint offset = head * D + tid;
        const float gate_value = gate[offset];
        const float inv_rms = rsqrt(partial[0] / 128.0f + norm_eps);
        const float gate_act = (fuse_gate == 2)
            ? (1.0f / (1.0f + exp(-gate_value)))
            : (gate_value / (1.0f + exp(-gate_value)));
        y_out[offset] = gate_act * y_values[tid] * inv_rms * norm_weight[tid];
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
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint C = 32;
    constexpr uint D = 128;
    const uint chunk = group / n_v_heads;
    const uint head = group % n_v_heads;
    const uint qk_head = head % n_k_heads;
    const uint clen = min(C, seq_len - chunk * C);
    const uint total_key_dim = n_k_heads * D;
    const uint conv_dim = total_key_dim * 2 + n_v_heads * D;

    threadgroup float M[C][C];
    threadgroup float scratch[C][32];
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
            simdgroup_load(ka, &scratch[row_base][kk], 32);
            for (uint cb = 0; cb <= sg; ++cb) {
                simdgroup_float8x8 kb;
                simdgroup_load(kb, &scratch[cb * 8][kk], 32, ulong2(0), true);
                simdgroup_multiply_accumulate(acc[cb], ka, kb, acc[cb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint cb = 0; cb <= sg; ++cb) {
        simdgroup_store(acc[cb], &M[row_base][cb * 8], C);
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
        simdgroup_load(t00, &M[b0][b0], C);
        simdgroup_load(t11, &M[b1][b1], C);
        simdgroup_load(a10, &M[b1][b0], C);
        simdgroup_multiply(tmp, a10, t00);
        simdgroup_store(tmp, &scratch[0][sg * 8], 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 64; i += 32) {
            scratch[i >> 3][sg * 8 + (i & 7)] = -scratch[i >> 3][sg * 8 + (i & 7)];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_load(tmp, &scratch[0][sg * 8], 32);
        simdgroup_multiply(a10, t11, tmp);
        simdgroup_store(a10, &M[b1][b0], C);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Merge to full 32x32: T_lo = -T_bot @ A_lo @ T_top (4 SGs, one 8x8 block each).
    {
        const uint br = sg >> 1;
        const uint bc = sg & 1;
        simdgroup_float8x8 a0, a1, t0, t1, tmp;
        simdgroup_load(a0, &M[16 + br * 8][0], C);
        simdgroup_load(a1, &M[16 + br * 8][8], C);
        simdgroup_load(t0, &M[0][bc * 8], C);
        simdgroup_load(t1, &M[8][bc * 8], C);
        simdgroup_multiply(tmp, a0, t0);
        simdgroup_multiply_accumulate(tmp, a1, t1, tmp);
        simdgroup_store(tmp, &scratch[br * 8][bc * 8], 32);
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
        simdgroup_load(tb0, &M[16 + br * 8][16], C);
        simdgroup_load(tb1, &M[16 + br * 8][24], C);
        simdgroup_load(n0, &scratch[0][bc * 8], 32);
        simdgroup_load(n1, &scratch[8][bc * 8], 32);
        simdgroup_multiply(res, tb0, n0);
        simdgroup_multiply_accumulate(res, tb1, n1, res);
        simdgroup_store(res, &M[16 + br * 8][bc * 8], C);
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
            simdgroup_load(ta, &M[row_base][kk], C);
            for (uint cb = 0; cb < 4; ++cb) {
                simdgroup_float8x8 tb;
                simdgroup_load(tb, &scratch[kk][cb * 8], 32);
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
                const ulong v_off = ulong(chunk * C + r) * conv_dim
                    + 2 * total_key_dim + head * D + col_strip + c4;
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
            simdgroup_load(ta, &M[row_base][kk], C);
            for (uint cb = 0; cb < 4; ++cb) {
                simdgroup_float8x8 tb;
                simdgroup_load(tb, &scratch[kk][cb * 8], 32);
                simdgroup_multiply_accumulate(u_acc[cb], ta, tb, u_acc[cb]);
            }
        }
        for (uint cb = 0; cb < 4; ++cb) {
            simdgroup_store(u_acc[cb], U_out + row_base * D + col_strip + cb * 8, D);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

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
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint C = 32;
    constexpr uint D = 128;
    const uint head = group >> 2;
    const uint v_base = (group & 3) * 32;
    const uint v_sg = v_base + sg * 8;
    const uint qk_head = head % n_k_heads;
    const uint total_value_dim = n_v_heads * D;
    const uint num_chunks = (seq_len + C - 1) / C;

    // Each simdgroup keeps its [128, 8] slice of S resident in registers.
    simdgroup_float8x8 S[16];
    const ulong state_head_off = ulong(head) * (D * D);
    for (uint kb = 0; kb < 16; ++kb) {
        simdgroup_load(S[kb], state + state_head_off + (kb * 8) * D + v_sg, D);
    }

    threadgroup float A_tg[C][32];
    threadgroup float B_tg[C][32];
    threadgroup float g_buf[C];
    threadgroup float eg_buf[C];
    threadgroup float eg_end_buf[C];
    threadgroup float diag[8][8];

    for (uint c = 0; c < num_chunks; ++c) {
        const uint clen = min(C, seq_len - c * C);
        if (tid < C) {
            g_buf[tid] = g_cum[(ulong(c) * n_v_heads + head) * C + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float g_end = g_buf[clen - 1];
        if (tid < C) {
            eg_buf[tid] = (tid < clen) ? exp(g_buf[tid]) : 0.0f;
            eg_end_buf[tid] = (tid < clen) ? exp(g_end - g_buf[tid]) : 0.0f;
        }
        if (tid < 64) {
            const uint dr = tid >> 3;
            const uint dc = tid & 7;
            diag[dr][dc] = (dr == dc) ? exp(g_end) : 0.0f;
        }

        const ulong ch_off = (ulong(c) * n_v_heads + head) * (C * D);
        device const float *W_ptr = wu_w + ch_off;
        device float *U_ptr = wu_u + ch_off;
        const ulong qk_off = (ulong(c) * n_k_heads + qk_head) * (2ul * C * D);
        device const float *Q_ptr = qk_norm + qk_off;
        device const float *K_ptr = Q_ptr + (C * D);

        // 1. V_new = U - W @ S (overwrite wu_u in place and keep slice in B_tg).
        simdgroup_float8x8 ws[4];
        for (uint t8 = 0; t8 < 4; ++t8) {
            ws[t8] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
        for (uint k_strip = 0; k_strip < D; k_strip += 32) {
            for (uint i = tid; i < C * 8; i += 128) {
                const uint r = i >> 3;
                const uint c4 = (i & 7) << 2;
                const float4 wv =
                    float4(*(device const packed_float4 *)(W_ptr + r * D + k_strip + c4));
                A_tg[r][c4 + 0] = wv.x;
                A_tg[r][c4 + 1] = wv.y;
                A_tg[r][c4 + 2] = wv.z;
                A_tg[r][c4 + 3] = wv.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kb = 0; kb < 4; ++kb) {
                const uint s_idx = (k_strip >> 3) + kb;
                for (uint t8 = 0; t8 < 4; ++t8) {
                    simdgroup_float8x8 wm;
                    simdgroup_load(wm, &A_tg[t8 * 8][kb * 8], 32);
                    simdgroup_multiply_accumulate(ws[t8], wm, S[s_idx], ws[t8]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint t8 = 0; t8 < 4; ++t8) {
            simdgroup_store(ws[t8], &B_tg[t8 * 8][sg * 8], 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < C * 8; i += 128) {
            const uint r = i >> 3;
            const uint c4 = (i & 7) << 2;
            if (r < clen) {
                const float4 uv =
                    float4(*(device const packed_float4 *)(U_ptr + r * D + v_base + c4));
                const float4 vn = float4(
                    uv.x - B_tg[r][c4 + 0],
                    uv.y - B_tg[r][c4 + 1],
                    uv.z - B_tg[r][c4 + 2],
                    uv.w - B_tg[r][c4 + 3]);
                B_tg[r][c4 + 0] = vn.x;
                B_tg[r][c4 + 1] = vn.y;
                B_tg[r][c4 + 2] = vn.z;
                B_tg[r][c4 + 3] = vn.w;
                *(device packed_float4 *)(U_ptr + r * D + v_base + c4) =
                    packed_float4(vn.x, vn.y, vn.z, vn.w);
            } else {
                B_tg[r][c4 + 0] = 0.0f;
                B_tg[r][c4 + 1] = 0.0f;
                B_tg[r][c4 + 2] = 0.0f;
                B_tg[r][c4 + 3] = 0.0f;
                *(device packed_float4 *)(U_ptr + r * D + v_base + c4) = packed_float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. O_inter = (Q * exp(G)) @ S (write to y_out).
        simdgroup_float8x8 oi[4];
        for (uint t8 = 0; t8 < 4; ++t8) {
            oi[t8] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
        for (uint k_strip = 0; k_strip < D; k_strip += 32) {
            for (uint i = tid; i < C * 8; i += 128) {
                const uint r = i >> 3;
                const uint c4 = (i & 7) << 2;
                if (r < clen) {
                    const float eg = eg_buf[r];
                    const float4 qv =
                        float4(*(device const packed_float4 *)(Q_ptr + r * D + k_strip + c4));
                    A_tg[r][c4 + 0] = qv.x * eg;
                    A_tg[r][c4 + 1] = qv.y * eg;
                    A_tg[r][c4 + 2] = qv.z * eg;
                    A_tg[r][c4 + 3] = qv.w * eg;
                } else {
                    A_tg[r][c4 + 0] = 0.0f;
                    A_tg[r][c4 + 1] = 0.0f;
                    A_tg[r][c4 + 2] = 0.0f;
                    A_tg[r][c4 + 3] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kb = 0; kb < 4; ++kb) {
                const uint s_idx = (k_strip >> 3) + kb;
                for (uint t8 = 0; t8 < 4; ++t8) {
                    simdgroup_float8x8 qm;
                    simdgroup_load(qm, &A_tg[t8 * 8][kb * 8], 32);
                    simdgroup_multiply_accumulate(oi[t8], qm, S[s_idx], oi[t8]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint t8 = 0; t8 < 4; ++t8) {
            simdgroup_store(oi[t8], &A_tg[t8 * 8][sg * 8], 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < C * 8; i += 128) {
            const uint r = i >> 3;
            const uint c4 = (i & 7) << 2;
            if (r < clen) {
                const ulong y_off =
                    ulong(c * C + r) * total_value_dim + head * D + v_base + c4;
                *(device packed_float4 *)(y_out + y_off) = packed_float4(
                    A_tg[r][c4 + 0], A_tg[r][c4 + 1], A_tg[r][c4 + 2], A_tg[r][c4 + 3]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. S = exp(G_end) * S + (K * exp(G_end - G))^T @ V_new.
        simdgroup_float8x8 dmat;
        simdgroup_load(dmat, &diag[0][0], 8);
        for (uint kb = 0; kb < 16; ++kb) {
            simdgroup_multiply(S[kb], S[kb], dmat);
        }
        for (uint k_strip = 0; k_strip < D; k_strip += 32) {
            for (uint i = tid; i < C * 8; i += 128) {
                const uint r = i >> 3;
                const uint c4 = (i & 7) << 2;
                if (r < clen) {
                    const float eg = eg_end_buf[r];
                    const float4 kv =
                        float4(*(device const packed_float4 *)(K_ptr + r * D + k_strip + c4));
                    A_tg[r][c4 + 0] = kv.x * eg;
                    A_tg[r][c4 + 1] = kv.y * eg;
                    A_tg[r][c4 + 2] = kv.z * eg;
                    A_tg[r][c4 + 3] = kv.w * eg;
                } else {
                    A_tg[r][c4 + 0] = 0.0f;
                    A_tg[r][c4 + 1] = 0.0f;
                    A_tg[r][c4 + 2] = 0.0f;
                    A_tg[r][c4 + 3] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint t8 = 0; t8 < 4; ++t8) {
                simdgroup_float8x8 vn_mat;
                simdgroup_load(vn_mat, &B_tg[t8 * 8][sg * 8], 32);
                for (uint kb = 0; kb < 4; ++kb) {
                    simdgroup_float8x8 kt_mat;
                    simdgroup_load(kt_mat, &A_tg[t8 * 8][kb * 8], 32, ulong2(0), true);
                    simdgroup_multiply_accumulate(
                        S[(k_strip >> 3) + kb], kt_mat, vn_mat, S[(k_strip >> 3) + kb]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint kb = 0; kb < 16; ++kb) {
        simdgroup_store(S[kb], state_out + state_head_off + (kb * 8) * D + v_sg, D);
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
    const uint chunk = group / n_v_heads;
    const uint head = group % n_v_heads;
    const uint qk_head = head % n_k_heads;
    const uint clen = min(C, seq_len - chunk * C);
    const uint total_value_dim = n_v_heads * D;

    threadgroup float P[C][C];
    threadgroup float scratch[C][32];
    threadgroup float g_buf[C];

    if (tid < C) {
        g_buf[tid] = g_cum[(ulong(chunk) * n_v_heads + head) * C + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong qk_off = (ulong(chunk) * n_k_heads + qk_head) * (2ul * C * D);
    device const float *Q_ptr = qk_norm + qk_off;
    device const float *K_ptr = Q_ptr + (C * D);
    device const float *VN_ptr = v_new + (ulong(chunk) * n_v_heads + head) * (C * D);

    // P = Q @ K^T (lower triangle + diagonal: c <= r).
    simdgroup_float8x8 acc[4];
    for (uint c = 0; c < 4; ++c) {
        acc[c] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    const uint row_base = sg * 8;
    for (uint k_strip = 0; k_strip < D; k_strip += 16) {
        for (uint i = tid; i < C * 4; i += 128) {
            const uint r = i >> 2;
            const uint c4 = (i & 3) << 2;
            const float4 qv = float4(*(device const packed_float4 *)(Q_ptr + r * D + k_strip + c4));
            const float4 kv = float4(*(device const packed_float4 *)(K_ptr + r * D + k_strip + c4));
            scratch[r][c4 + 0] = qv.x;
            scratch[r][c4 + 1] = qv.y;
            scratch[r][c4 + 2] = qv.z;
            scratch[r][c4 + 3] = qv.w;
            scratch[r][16 + c4 + 0] = kv.x;
            scratch[r][16 + c4 + 1] = kv.y;
            scratch[r][16 + c4 + 2] = kv.z;
            scratch[r][16 + c4 + 3] = kv.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 16; kk += 8) {
            simdgroup_float8x8 qa;
            simdgroup_load(qa, &scratch[row_base][kk], 32);
            for (uint cb = 0; cb <= sg; ++cb) {
                simdgroup_float8x8 kb;
                simdgroup_load(kb, &scratch[cb * 8][16 + kk], 32, ulong2(0), true);
                simdgroup_multiply_accumulate(acc[cb], qa, kb, acc[cb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint cb = 0; cb <= sg; ++cb) {
        simdgroup_store(acc[cb], &P[row_base][cb * 8], C);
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
            simdgroup_load(pa, &P[row_base][kk], C);
            for (uint cb = 0; cb < 4; ++cb) {
                simdgroup_float8x8 vb;
                simdgroup_load(vb, &scratch[kk][cb * 8], 32);
                simdgroup_multiply_accumulate(o_acc[cb], pa, vb, o_acc[cb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint cb = 0; cb < 4; ++cb) {
            simdgroup_store(o_acc[cb], &scratch[row_base][cb * 8], 32);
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
// Eliminates the standalone head RMSNorm/gate dispatch and the downstream
// F32->F16 activation staging pass before out_proj.
kernel void qwen35_deltanet_wy_intra_32_gated_f16(
    device const float *qk_norm     [[buffer(0)]],
    device const float *g_cum       [[buffer(1)]],
    device const float *v_new       [[buffer(2)]],
    device float *y_out             [[buffer(3)]],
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
    const uint chunk = group / n_v_heads;
    const uint head = group % n_v_heads;
    const uint qk_head = head % n_k_heads;
    const uint clen = min(C, seq_len - chunk * C);
    const uint total_value_dim = n_v_heads * D;

    threadgroup float P[C][C];
    threadgroup float scratch[C][32];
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

    // P = Q @ K^T (lower triangle + diagonal: c <= r).
    simdgroup_float8x8 acc[4];
    for (uint c = 0; c < 4; ++c) {
        acc[c] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    const uint row_base = sg * 8;
    for (uint k_strip = 0; k_strip < D; k_strip += 16) {
        for (uint i = tid; i < C * 4; i += 128) {
            const uint r = i >> 2;
            const uint c4 = (i & 3) << 2;
            const float4 qv = float4(*(device const packed_float4 *)(Q_ptr + r * D + k_strip + c4));
            const float4 kv = float4(*(device const packed_float4 *)(K_ptr + r * D + k_strip + c4));
            scratch[r][c4 + 0] = qv.x;
            scratch[r][c4 + 1] = qv.y;
            scratch[r][c4 + 2] = qv.z;
            scratch[r][c4 + 3] = qv.w;
            scratch[r][16 + c4 + 0] = kv.x;
            scratch[r][16 + c4 + 1] = kv.y;
            scratch[r][16 + c4 + 2] = kv.z;
            scratch[r][16 + c4 + 3] = kv.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 16; kk += 8) {
            simdgroup_float8x8 qa;
            simdgroup_load(qa, &scratch[row_base][kk], 32);
            for (uint cb = 0; cb <= sg; ++cb) {
                simdgroup_float8x8 kb;
                simdgroup_load(kb, &scratch[cb * 8][16 + kk], 32, ulong2(0), true);
                simdgroup_multiply_accumulate(acc[cb], qa, kb, acc[cb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint cb = 0; cb <= sg; ++cb) {
        simdgroup_store(acc[cb], &P[row_base][cb * 8], C);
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

    // Combine y = O_inter + P @ V_new across 4 strips while accumulating row sum_sq.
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
            simdgroup_load(pa, &P[row_base][kk], C);
            for (uint cb = 0; cb < 4; ++cb) {
                simdgroup_float8x8 vb;
                simdgroup_load(vb, &scratch[kk][cb * 8], 32);
                simdgroup_multiply_accumulate(o_acc[cb], pa, vb, o_acc[cb]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint cb = 0; cb < 4; ++cb) {
            simdgroup_store(o_acc[cb], &scratch[row_base][cb * 8], 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < C * 8; i += 128) {
            const uint r = i >> 3;
            const uint c4 = (i & 7) << 2;
            float sq = 0.0f;
            if (r < clen) {
                const ulong y_off =
                    ulong(chunk * C + r) * total_value_dim + head * D + col_strip + c4;
                const float4 prev = float4(*(device const packed_float4 *)(y_out + y_off));
                const float4 yv = float4(
                    prev.x + scratch[r][c4 + 0],
                    prev.y + scratch[r][c4 + 1],
                    prev.z + scratch[r][c4 + 2],
                    prev.w + scratch[r][c4 + 3]);
                *(device packed_float4 *)(y_out + y_off) =
                    packed_float4(yv.x, yv.y, yv.z, yv.w);
                sq = yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w;
            }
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

    for (uint i = tid; i < C * 32; i += 128) {
        const uint r = i >> 5;
        const uint c4 = (i & 31) << 2;
        if (r < clen) {
            const ulong off = ulong(chunk * C + r) * total_value_dim + head * D + c4;
            const float4 yv = float4(*(device const packed_float4 *)(y_out + off));
            const float4 gv = float4(*(device const packed_float4 *)(gate + off));
            const float4 wv = float4(*(device const packed_float4 *)(norm_weight + c4));
            const float4 sig_g = 1.0f / (1.0f + exp(-gv));
            const float4 act_g = (gate_mode == 2u) ? sig_g : (gv * sig_g);
            const float4 res = (yv * sum_sq[r]) * wv * act_g;
            *(device packed_half4 *)(gated_f16_out + off) =
                packed_half4(half(res.x), half(res.y), half(res.z), half(res.w));
        }
    }
}
"#,
);

static WY_QK_NORM_PIPELINE: PipelineCache = OnceLock::new();
static WY_PREP_PIPELINE: PipelineCache = OnceLock::new();
static WY_STATE_PIPELINE: PipelineCache = OnceLock::new();
static WY_INTRA_PIPELINE: PipelineCache = OnceLock::new();
static WY_INTRA_GATED_F16_PIPELINE: PipelineCache = OnceLock::new();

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
static CONV_SCAN_PIPELINE: PipelineCache = OnceLock::new();
static CONV_SCAN_2D_PIPELINE: PipelineCache = OnceLock::new();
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
        named_pipeline(device, "qwen35_conv_scan_f32", &CONV_SCAN_PIPELINE)?;
        named_pipeline(device, "qwen35_conv_scan_2d_f32", &CONV_SCAN_2D_PIPELINE)?;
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
        let use_2d = self.seq_len >= 16;
        let pipeline = if use_2d {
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
        if use_2d {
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

            let encoder = device.command_encoder()?;
            encoder.set_label("qwen35-deltanet-wy-prefill");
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

            e.set_compute_pipeline_state(&prep_pipeline);
            e.set_input_buffer(0, Some(conv.buffer()), prep_offset(conv_layout));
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
                    width: self.n_v_heads * 4,
                    height: 1,
                    depth: 1,
                },
                objc2_metal::MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );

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
                e.set_output_buffer(3, Some(&y_output), 0);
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

/// Threads per head in `qwen35_deltanet_decode_fused_128_f32`: 128 value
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
    let conv_op = ConvScan {
        weight: conv_weight,
        seq_len,
        conv_dim,
        kernel_size,
        reuse_state_output: reuse_conv_buf,
        state_output: Mutex::new(None),
    };
    let conv = qkv.apply_op2_no_bwd(conv_state, &conv_op)?;
    let next_conv_storage = conv_op
        .state_output
        .into_inner()
        .unwrap_or_else(|error| error.into_inner())
        .context("Qwen3.5 conv scan produced no state output")?;
    let next_conv_state = Tensor::from((
        Storage::Metal(next_conv_storage),
        Shape::from((conv_dim, kernel_size)),
    ));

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
        side_outputs: Mutex::new(None),
    };
    let next_recurrent_state = recurrent_state.apply_op3_no_bwd(&conv, alpha_raw, &prefill_op)?;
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
