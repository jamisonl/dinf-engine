#include <metal_stdlib>
using namespace metal;

// Adapted from audreyt/ds4 0dff39f91721bcf3472813c6d2bebf9353df2a1a:
// metal/dsv41.metal:9-20,115-156,265-295 (BF16, RoPE, QDQ, Engram),
// metal/dsv4_kv.metal:58-106 (nearest-even E4M3FN/E2M1), and
// metal/dsv4_hc.metal:141-202,707-750 (Sinkhorn/expansion).
// Norm: metal/norm.metal:47-81, ds4_metal.m:5643-5649.
// Stable HC gates: metal/dsv4_hc.metal:100-104,513,530,1404,1407;
// DS4_METAL_HC_STABLE defaults ON in ds4_metal.m:6927,6954.
// See NOTICE and LICENSE-MIT. Out-of-place F32 carriers; no half conversions.
struct Args {
    uint width, rows, mode, position, inverse, round_all;
    float eps;
    float frequencies[32];
    // RoPE only: row r uses position + (r / rows_per_position) * position_step.
    uint rows_per_position, position_step;
};

static inline float bf16(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7f800000u) != 0x7f800000u)
        bits += 0x7fffu + ((bits >> 16u) & 1u);
    return as_type<float>(bits & 0xffff0000u);
}

static inline float pow2ceil(float x) {
    const uint bits = as_type<uint>(x);
    return as_type<float>((bits & 0x7f800000u) +
                         ((bits & 0x7fffffu) ? 0x800000u : 0u));
}

static inline float e4m3_value(uint code) {
    const uint exponent = code >> 3u, mantissa = code & 7u;
    return exponent == 0u ? float(mantissa) * 0.001953125f
        : (1.0f + float(mantissa) * 0.125f) * as_type<float>((exponent + 120u) << 23u);
}

static inline float e4m3(float x) {
    const float ax = min(abs(x), 448.0f);
    uint lo = 0u, hi = 126u;
    while (lo < hi) {
        const uint mid = (lo + hi + 1u) >> 1u;
        if (e4m3_value(mid) <= ax) lo = mid;
        else hi = mid - 1u;
    }
    if (lo < 126u) {
        const float a = ax - e4m3_value(lo);
        const float b = abs(ax - e4m3_value(lo + 1u));
        if (b < a || (a == b && (lo & 1u))) ++lo;
    }
    return e4m3_value(lo);
}

constant float e2_values[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
constant float e2_mid[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
static inline float e2m1(float x) {
    uint code = 0u;
    for (uint i = 0u; i < 7u; ++i)
        if (x > e2_mid[i] || (x == e2_mid[i] && (i & 1u))) code = i + 1u;
    return e2_values[code];
}

kernel void v41_bf16(
        device const float *a [[buffer(0)]],
        device const float *b [[buffer(1)]],
        device const float *c [[buffer(2)]],
        device float *y [[buffer(3)]],
        constant Args &args [[buffer(4)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid < args.width * args.rows) y[gid] = bf16(a[gid]);
}

kernel void v41_rms(
        device const float *a [[buffer(0)]],
        device const float *weight [[buffer(1)]],
        device const float *c [[buffer(2)]],
        device float *y [[buffer(3)]],
        constant Args &args [[buffer(4)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint threads [[threads_per_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[32];
    const ulong offset = ulong(row) * args.width;
    float sum = 0.0f;
    for (uint i = tid; i < args.width / 4u; i += threads) {
        const ulong j = offset + 4u * i;
        // Scalar loads also support contiguous views not aligned to float4.
        const float4 x = float4(a[j], a[j + 1u], a[j + 2u], a[j + 3u]);
        sum += dot(x, x);
    }
    if (tid < args.width % 4u) {
        const float x = a[offset + args.width / 4u * 4u + tid];
        sum += x * x;
    }
    sum = simd_sum(sum);
    if (lane == 0) partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < ((threads + 31u) >> 5u) ? partial[lane] : 0.0f);
    const float scale = 1.0f / sqrt(sum / float(args.width) + args.eps);
    for (uint i = tid; i < args.width; i += threads) {
        const float v = a[offset + i] * scale;
        y[offset + i] = args.mode ? bf16(v * weight[i]) : v;
    }
}

kernel void v41_quantize(
        device const float *a [[buffer(0)]],
        device const float *b [[buffer(1)]],
        device const float *c [[buffer(2)]],
        device float *y [[buffer(3)]],
        constant Args &args [[buffer(4)]],
        uint group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint block = args.mode == 3u ? 16u : 32u;
    const uint blocks = (args.width + block - 1u) / block;
    const uint row = group / blocks;
    const uint col = (group % blocks) * block + lane;
    const bool valid = lane < block && col < args.width;
    const ulong i = ulong(row) * args.width + col;
    const float value = valid ? bf16(a[i]) : 0.0f;
    const float amax = simd_max(abs(value));
    float scale;
    if (args.mode == 1u) scale = pow2ceil(max(amax, 1.0e-4f) * (1.0f / 448.0f));
    else if (args.mode == 2u) scale = pow2ceil(max(amax, 7.052966104933725e-38f) * (1.0f / 6.0f));
    else scale = e4m3(max(amax, 0.01171875f) / 6.0f);
    const float q = args.mode == 1u ? e4m3(abs(value) / scale) : e2m1(abs(value) / scale);
    if (valid) y[i] = bf16(copysign(q, value) * scale);
}

kernel void v41_rope(
        device const float *a [[buffer(0)]],
        device const float *b [[buffer(1)]],
        device const float *c [[buffer(2)]],
        device float *y [[buffer(3)]],
        constant Args &args [[buffer(4)]],
        uint row [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    const ulong offset = ulong(row) * args.width;
    for (uint i = lane; i < args.width - 64u; i += 32u)
        y[offset + i] = args.round_all ? bf16(a[offset + i]) : a[offset + i];
    const uint position = args.position +
        (args.rows_per_position ? row / args.rows_per_position : 0u) * args.position_step;
    const float theta = float(position) * args.frequencies[lane];
    const float co = precise::cos(theta);
    const float si = args.inverse ? -precise::sin(theta) : precise::sin(theta);
    const ulong i = offset + args.width - 64u + 2u * lane;
    const float re = args.round_all ? bf16(a[i]) : a[i];
    const float im = args.round_all ? bf16(a[i + 1u]) : a[i + 1u];
    y[i] = bf16(fma(re, co, -(im * si)));
    y[i + 1u] = bf16(fma(im, co, re * si));
}

kernel void v41_hc_split(
        device const float *mix [[buffer(0)]],
        device const float *scale [[buffer(1)]],
        device const float *base [[buffer(2)]],
        device float *y [[buffer(3)]],
        constant Args &args [[buffer(4)]],
        uint group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    // 16-lane parallel Sinkhorn (row = lane >> 2, col = lane & 3) + 4-lane pre/post.
    mix += 24u * group;
    y += 24u * group;
    constexpr float eps = 1.0e-6f;
    if (lane < 4u) {
        const float pre_z = fma(mix[lane], scale[0], base[lane]);
        const float post_z = fma(mix[4u + lane], scale[1], base[4u + lane]);
        y[lane] = 0.5f * precise::tanh(0.5f * pre_z) + 0.5f + eps;
        y[4u + lane] = 1.0f + precise::tanh(0.5f * post_z);
    }
    const bool active = lane < 16u;
    float v = active ? fma(mix[8u + lane], scale[2], base[8u + lane]) : 0.0f;
    float pk = max(v, simd_shuffle_xor(v, 1u));
    pk = max(pk, simd_shuffle_xor(pk, 2u));
    v = active ? exp(v - pk) : 0.0f;
    float rs = v + simd_shuffle_xor(v, 1u);
    rs += simd_shuffle_xor(rs, 2u);
    v = active ? (v / rs + eps) : 0.0f;
    for (uint iteration = 0u; iteration < 20u; ++iteration) {
        if (iteration != 0u) {
            float s = v + simd_shuffle_xor(v, 1u);
            s += simd_shuffle_xor(s, 2u);
            v = active ? (v / (s + eps)) : 0.0f;
        }
        float c = v + simd_shuffle_xor(v, 4u);
        c += simd_shuffle_xor(c, 8u);
        v = active ? (v / (c + eps)) : 0.0f;
    }
    if (active) {
        y[8u + lane] = v;
    }
}

kernel void v41_collapse(
        device const float *residual [[buffer(0)]],
        device const float *pre [[buffer(1)]],
        device const float *c [[buffer(2)]],
        device float *y [[buffer(3)]],
        constant Args &args [[buffer(4)]],
        uint gid [[thread_position_in_grid]]) {
    // Rows of [4,width] residuals; mode is the pre stride (0 means 4).
    if (gid >= args.width * args.rows) return;
    const uint row = gid / args.width, i = gid % args.width;
    const uint stride = args.mode ? args.mode : 4u;
    device const float *r = residual + ulong(row) * 4u * args.width;
    float sum = 0.0f;
    for (uint stream = 0; stream < 4; ++stream)
        sum = fma(r[stream * args.width + i], pre[row * stride + stream], sum);
    y[gid] = bf16(sum);
}

kernel void v41_expand(
        device const float *block [[buffer(0)]],
        device const float *residual [[buffer(1)]],
        device const float *split [[buffer(2)]],
        device float *y [[buffer(3)]],
        constant Args &args [[buffer(4)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.width * args.rows) return;
    const uint row = gid / args.width, i = gid % args.width;
    const ulong r = ulong(row) * 4u * args.width;
    device const float *sp = split + 24u * row;
    for (uint dest = 0; dest < 4; ++dest) {
        float sum = block[ulong(row) * args.width + i] * sp[4 + dest];
        // Split's contiguous rows are source streams (GGML ne0=destination).
        for (uint src = 0; src < 4; ++src)
            sum = fma(sp[8 + 4 * src + dest], residual[r + src * args.width + i], sum);
        y[r + dest * args.width + i] = bf16(sum);
    }
}

// Vectorized float4 multi-row HC expand for prefill (rows >= 8, width % 4 == 0).
// Reads block and all 4 residual streams once per 4 elements via 128-bit loads.
kernel void v41_expand_rows(
        device const float *block [[buffer(0)]],
        device const float *residual [[buffer(1)]],
        device const float *split [[buffer(2)]],
        device float *y [[buffer(3)]],
        constant Args &args [[buffer(4)]],
        uint gid [[thread_position_in_grid]]) {
    const uint w4 = args.width >> 2u;
    if (gid >= w4 * args.rows) return;
    const uint row = gid / w4, i4 = (gid % w4) << 2u;
    const ulong r = ulong(row) * 4u * args.width + i4;
    device const float *sp = split + 24u * row;
    const float4 blk = *(device const float4 *)(block + ulong(row) * args.width + i4);
    const float4 r0 = *(device const float4 *)(residual + r);
    const float4 r1 = *(device const float4 *)(residual + r + args.width);
    const float4 r2 = *(device const float4 *)(residual + r + 2u * args.width);
    const float4 r3 = *(device const float4 *)(residual + r + 3u * args.width);
    #pragma unroll
    for (uint dest = 0u; dest < 4u; ++dest) {
        float4 sum = blk * sp[4u + dest];
        sum = fma(float4(sp[8u + dest]), r0, sum);
        sum = fma(float4(sp[12u + dest]), r1, sum);
        sum = fma(float4(sp[16u + dest]), r2, sum);
        sum = fma(float4(sp[20u + dest]), r3, sum);
        *(device float4 *)(y + r + dest * args.width) =
            float4(bf16(sum.x), bf16(sum.y), bf16(sum.z), bf16(sum.w));
    }
}

// Fused RMS + 16-row tiled HC mix: y[row, o] = (a[row] / rms(a[row])) . fc[o].
// Each threadgroup processes up to 16 rows simultaneously, sharing a[16][128]
// in threadgroup memory across all 8 SIMD groups (3 outputs/SG = 24 outputs)
// while reading fc once per 16 rows. Each row's reduction order is fixed and
// independent of total row count (tile-size invariant).
kernel void v41_hc_mix(
        device const float *a [[buffer(0)]],
        device const float *fc [[buffer(1)]],
        device const float *c [[buffer(2)]],
        device float *y [[buffer(3)]],
        constant Args &args [[buffer(4)]],
        uint group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint RT = 16u;
    threadgroup float sa[RT][128];
    threadgroup float inv_rms[RT];

    const uint row0 = group * RT;
    if (row0 >= args.rows) return;
    const uint nr = min(RT, args.rows - row0);
    const uint o0 = sg, o1 = sg + 8u, o2 = sg + 16u;
    device const float *f0p = fc + ulong(o0) * args.width;
    device const float *f1p = fc + ulong(o1) * args.width;
    device const float *f2p = fc + ulong(o2) * args.width;

    float s0[RT], s1[RT], s2[RT], sq[RT];
    #pragma unroll
    for (uint r = 0; r < RT; ++r) {
        s0[r] = 0.0f; s1[r] = 0.0f; s2[r] = 0.0f; sq[r] = 0.0f;
    }

    const uint load_r0 = tid / 32u;      // 0..7
    const uint load_c = (tid % 32u) * 4u; // 0, 4, ..., 124
    const uint lane_c = lane * 4u;

    for (uint k0 = 0; k0 < args.width; k0 += 128u) {
        // Cooperatively load up to 16 rows x 128 floats (8 floats per thread).
        const uint col = k0 + load_c;
        for (uint rr = load_r0; rr < RT; rr += 8u) {
            if (rr < nr) {
                device const float *ap = a + ulong(row0 + rr) * args.width + col;
                sa[rr][load_c + 0u] = col + 0u < args.width ? ap[0] : 0.0f;
                sa[rr][load_c + 1u] = col + 1u < args.width ? ap[1] : 0.0f;
                sa[rr][load_c + 2u] = col + 2u < args.width ? ap[2] : 0.0f;
                sa[rr][load_c + 3u] = col + 3u < args.width ? ap[3] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint fk = k0 + lane_c;
        const float4 w0 = fk + 3u < args.width
            ? float4(f0p[fk], f0p[fk + 1u], f0p[fk + 2u], f0p[fk + 3u])
            : float4(
                fk + 0u < args.width ? f0p[fk + 0u] : 0.0f,
                fk + 1u < args.width ? f0p[fk + 1u] : 0.0f,
                fk + 2u < args.width ? f0p[fk + 2u] : 0.0f,
                0.0f);
        const float4 w1 = fk + 3u < args.width
            ? float4(f1p[fk], f1p[fk + 1u], f1p[fk + 2u], f1p[fk + 3u])
            : float4(
                fk + 0u < args.width ? f1p[fk + 0u] : 0.0f,
                fk + 1u < args.width ? f1p[fk + 1u] : 0.0f,
                fk + 2u < args.width ? f1p[fk + 2u] : 0.0f,
                0.0f);
        const float4 w2 = fk + 3u < args.width
            ? float4(f2p[fk], f2p[fk + 1u], f2p[fk + 2u], f2p[fk + 3u])
            : float4(
                fk + 0u < args.width ? f2p[fk + 0u] : 0.0f,
                fk + 1u < args.width ? f2p[fk + 1u] : 0.0f,
                fk + 2u < args.width ? f2p[fk + 2u] : 0.0f,
                0.0f);

        #pragma unroll
        for (uint r = 0; r < RT; ++r) {
            if (r < nr) {
                const float4 av = float4(
                    sa[r][lane_c + 0u],
                    sa[r][lane_c + 1u],
                    sa[r][lane_c + 2u],
                    sa[r][lane_c + 3u]);
                s0[r] = fma(av.x, w0.x, fma(av.y, w0.y, fma(av.z, w0.z, fma(av.w, w0.w, s0[r]))));
                s1[r] = fma(av.x, w1.x, fma(av.y, w1.y, fma(av.z, w1.z, fma(av.w, w1.w, s1[r]))));
                s2[r] = fma(av.x, w2.x, fma(av.y, w2.y, fma(av.z, w2.z, fma(av.w, w2.w, s2[r]))));
                if (args.mode != 0u && sg == 0u) {
                    sq[r] = fma(av.x, av.x, fma(av.y, av.y, fma(av.z, av.z, fma(av.w, av.w, sq[r]))));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (args.mode != 0u) {
        if (sg == 0u) {
            #pragma unroll
            for (uint r = 0; r < RT; ++r) {
                if (r < nr) {
                    const float sum2 = simd_sum(sq[r]);
                    if (lane == 0u) inv_rms[r] = 1.0f / sqrt(sum2 / float(args.width) + args.eps);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint r = 0; r < RT; ++r) {
        if (r < nr) {
            const float scale = args.mode != 0u ? inv_rms[r] : 1.0f;
            const float v0 = simd_sum(s0[r]) * scale;
            const float v1 = simd_sum(s1[r]) * scale;
            const float v2 = simd_sum(s2[r]) * scale;
            if (lane == 0u) {
                device float *out = y + 24u * (row0 + r);
                out[o0] = v0;
                out[o1] = v1;
                out[o2] = v2;
            }
        }
    }
}

kernel void v41_engram(
        device const float *residual [[buffer(0)]],
        device const float *kv [[buffer(1)]],
        device const float *weight [[buffer(2)]],
        device float *y [[buffer(3)]],
        constant Args &args [[buffer(4)]],
        uint group [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint threads [[threads_per_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    // Groups are (row, stream) for rows of [4,width] residuals and [5,width] kv.
    const uint row = group / 4u, stream = group % 4u;
    const ulong offset = ulong(group) * args.width;
    kv += ulong(row) * 5u * args.width;
    threadgroup float p_h2[8];
    threadgroup float p_k2[8];
    threadgroup float p_dot[8];
    const uint nsg = threads >> 5u;

    if ((args.width & 3u) == 0u && args.width <= threads * 20u) {
        const uint w4 = args.width >> 2u;
        float4 loc_h[5];
        float h2 = 0.0f, k2 = 0.0f, dp = 0.0f;
        #pragma unroll
        for (uint u = 0u; u < 5u; ++u) {
            const uint i4 = tid + u * threads;
            if (i4 < w4) {
                const uint j = i4 << 2u;
                const float4 h = *(device const float4 *)(residual + offset + j);
                const float4 kr = *(device const float4 *)(kv + ulong(stream) * args.width + j);
                const float4 k = float4(bf16(kr.x), bf16(kr.y), bf16(kr.z), bf16(kr.w));
                const float4 w = *(device const float4 *)(weight + ulong(stream) * args.width + j);
                loc_h[u] = h;
                h2 += dot(h, h);
                k2 += dot(k, k);
                dp += dot(h * w, k);
            }
        }
        h2 = simd_sum(h2);
        k2 = simd_sum(k2);
        dp = simd_sum(dp);
        if (lane == 0u) {
            p_h2[sg] = h2;
            p_k2[sg] = k2;
            p_dot[sg] = dp;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        h2 = simd_sum(lane < nsg ? p_h2[lane] : 0.0f);
        k2 = simd_sum(lane < nsg ? p_k2[lane] : 0.0f);
        dp = simd_sum(lane < nsg ? p_dot[lane] : 0.0f);
        dp = dp * rsqrt(h2 / float(args.width) + args.eps) *
            rsqrt(k2 / float(args.width) + args.eps) * rsqrt(float(args.width));
        const float gate = 1.0f / (1.0f + exp(-copysign(sqrt(max(abs(dp), 1.0e-6f)), dp)));
        const float4 vg = float4(gate);
        #pragma unroll
        for (uint u = 0u; u < 5u; ++u) {
            const uint i4 = tid + u * threads;
            if (i4 < w4) {
                const uint j = i4 << 2u;
                const float4 vr = *(device const float4 *)(kv + 4u * ulong(args.width) + j);
                const float4 v = float4(bf16(vr.x), bf16(vr.y), bf16(vr.z), bf16(vr.w));
                const float4 out = fma(vg, v, loc_h[u]);
                *(device float4 *)(y + offset + j) =
                    float4(bf16(out.x), bf16(out.y), bf16(out.z), bf16(out.w));
            }
        }
        return;
    }

    float h2 = 0.0f, k2 = 0.0f, dp = 0.0f;
    for (uint i = tid; i < args.width; i += threads) {
        const float h = residual[offset + i], k = bf16(kv[stream * args.width + i]);
        h2 += h * h;
        k2 += k * k;
        dp += (h * weight[stream * args.width + i]) * k;
    }
    h2 = simd_sum(h2);
    k2 = simd_sum(k2);
    dp = simd_sum(dp);
    if (lane == 0u) {
        p_h2[sg] = h2;
        p_k2[sg] = k2;
        p_dot[sg] = dp;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    h2 = simd_sum(lane < nsg ? p_h2[lane] : 0.0f);
    k2 = simd_sum(lane < nsg ? p_k2[lane] : 0.0f);
    dp = simd_sum(lane < nsg ? p_dot[lane] : 0.0f);
    dp = dp * rsqrt(h2 / float(args.width) + args.eps) *
        rsqrt(k2 / float(args.width) + args.eps) * rsqrt(float(args.width));
    const float gate = 1.0f / (1.0f + exp(-copysign(sqrt(max(abs(dp), 1.0e-6f)), dp)));
    for (uint i = tid; i < args.width; i += threads)
        y[offset + i] = bf16(fma(gate, bf16(kv[4u * args.width + i]), residual[offset + i]));
}

// Batched two-row channelwise pooling for Compressor::publish_many:
// a = kv [2*rows, width], b = gate [2*rows, width] -> y [rows, width].
kernel void v41_pool_pairs(
        device const float *kv [[buffer(0)]],
        device const float *gate [[buffer(1)]],
        device const float *c [[buffer(2)]],
        device float *y [[buffer(3)]],
        constant Args &args [[buffer(4)]],
        uint gid [[thread_position_in_grid]]) {
    const uint total = args.rows * args.width;
    if (gid >= total) return;
    const uint pair = gid / args.width;
    const uint col = gid % args.width;
    const ulong i0 = ulong(2u * pair) * args.width + col;
    const ulong i1 = i0 + args.width;
    const float a = kv[i0], b = kv[i1];
    const float sa = gate[i0], sb = gate[i1];
    const float peak = max(sa, sb);
    const float ea = exp(sa - peak);
    const float eb = exp(sb - peak);
    y[gid] = bf16((a * ea + b * eb) / (ea + eb));
}

// Tile-size-invariant dense F32 matmul: a [rows, width] @ b [out_dim, width]^T -> y [rows, out_dim].
// Each threadgroup computes 16 output columns across up to 32 input rows, reading
// weight rows once per 32 tokens with fixed per-lane FMA reduction order.
kernel void v41_dense_rows(
        device const float *a [[buffer(0)]],
        device const float *b [[buffer(1)]],
        device const float *c [[buffer(2)]],
        device float *y [[buffer(3)]],
        constant Args &args [[buffer(4)]],
        uint group [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint RT = 32u;
    constexpr uint OUT_TG = 16u;
    const uint out_dim = args.mode;
    const uint out_blocks = (out_dim + OUT_TG - 1u) / OUT_TG;
    const uint row_tile = group / out_blocks;
    const uint out_block = group % out_blocks;
    const uint row0 = row_tile * RT;
    if (row0 >= args.rows) return;
    const uint nr = min(RT, args.rows - row0);
    const uint o0 = out_block * OUT_TG + uint(sg) * 2u;
    const uint o1 = o0 + 1u;
    const bool v0 = o0 < out_dim;
    const bool v1 = o1 < out_dim;
    device const float *w0p = v0 ? b + ulong(o0) * args.width : b;
    device const float *w1p = v1 ? b + ulong(o1) * args.width : b;

    threadgroup float sa[RT][128];
    float s0[RT];
    float s1[RT];
    #pragma unroll
    for (uint r = 0u; r < RT; ++r) {
        s0[r] = 0.0f;
        s1[r] = 0.0f;
    }

    const uint load_row_base = tid >> 5u;
    const uint load_col = (tid & 31u) * 4u;
    const uint lane_c = uint(lane) * 4u;

    for (uint k0 = 0u; k0 < args.width; k0 += 128u) {
        const uint gc = k0 + load_col;
        #pragma unroll
        for (uint step = 0u; step < 4u; ++step) {
            const uint r = load_row_base + step * 8u;
            if (r < nr) {
                device const float *ap = a + ulong(row0 + r) * args.width + gc;
                if (gc + 3u < args.width) {
                    *(threadgroup float4 *)(&sa[r][load_col]) = *(device const float4 *)ap;
                } else {
                    sa[r][load_col + 0u] = gc + 0u < args.width ? ap[0] : 0.0f;
                    sa[r][load_col + 1u] = gc + 1u < args.width ? ap[1] : 0.0f;
                    sa[r][load_col + 2u] = gc + 2u < args.width ? ap[2] : 0.0f;
                    sa[r][load_col + 3u] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint fk = k0 + lane_c;
        float4 w0 = float4(0.0f), w1 = float4(0.0f);
        if (fk + 3u < args.width) {
            if (v0) w0 = *(device const float4 *)(w0p + fk);
            if (v1) w1 = *(device const float4 *)(w1p + fk);
        } else {
            if (v0) w0 = float4(
                fk + 0u < args.width ? w0p[fk + 0u] : 0.0f,
                fk + 1u < args.width ? w0p[fk + 1u] : 0.0f,
                fk + 2u < args.width ? w0p[fk + 2u] : 0.0f, 0.0f);
            if (v1) w1 = float4(
                fk + 0u < args.width ? w1p[fk + 0u] : 0.0f,
                fk + 1u < args.width ? w1p[fk + 1u] : 0.0f,
                fk + 2u < args.width ? w1p[fk + 2u] : 0.0f, 0.0f);
        }

        #pragma unroll
        for (uint r = 0u; r < RT; ++r) {
            if (r < nr) {
                const float4 av = float4(
                    sa[r][lane_c + 0u],
                    sa[r][lane_c + 1u],
                    sa[r][lane_c + 2u],
                    sa[r][lane_c + 3u]);
                if (v0) s0[r] = fma(av.x, w0.x, fma(av.y, w0.y, fma(av.z, w0.z, fma(av.w, w0.w, s0[r]))));
                if (v1) s1[r] = fma(av.x, w1.x, fma(av.y, w1.y, fma(av.z, w1.z, fma(av.w, w1.w, s1[r]))));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint r = 0u; r < RT; ++r) {
        if (r < nr) {
            if (v0) {
                const float res0 = simd_sum(s0[r]);
                if (lane == 0u) y[ulong(row0 + r) * out_dim + o0] = res0;
            }
            if (v1) {
                const float res1 = simd_sum(s1[r]);
                if (lane == 0u) y[ulong(row0 + r) * out_dim + o1] = res1;
            }
        }
    }
}

// Single-row fused plain-RMS + HC mix: a [1, width], b [24, width] -> y [24].
// 24 threadgroups of 256 threads (1 TG per output row) saturate memory bandwidth
// on the 24 x 20480 fc matrix while eliminating the 80 KB RMS intermediate.
kernel void v41_hc_mix_single(
        device const float *a [[buffer(0)]],
        device const float *fc [[buffer(1)]],
        device const float *c [[buffer(2)]],
        device float *y [[buffer(3)]],
        constant Args &args [[buffer(4)]],
        uint o [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    if (o >= 24u) return;
    threadgroup float p_dot[8];
    threadgroup float p_sq[8];
    device const float *w = fc + ulong(o) * args.width;
    float s_dot = 0.0f;
    float s_sq = 0.0f;
    const uint n4 = args.width / 4u;
    for (uint i = tid; i < n4; i += 256u) {
        const uint j = i * 4u;
        const float4 av = float4(a[j], a[j + 1u], a[j + 2u], a[j + 3u]);
        const float4 wv = float4(w[j], w[j + 1u], w[j + 2u], w[j + 3u]);
        s_dot = fma(av.x, wv.x, fma(av.y, wv.y, fma(av.z, wv.z, fma(av.w, wv.w, s_dot))));
        s_sq = fma(av.x, av.x, fma(av.y, av.y, fma(av.z, av.z, fma(av.w, av.w, s_sq))));
    }
    const uint rem = n4 * 4u + tid;
    if (rem < args.width) {
        const float av = a[rem];
        s_dot = fma(av, w[rem], s_dot);
        s_sq = fma(av, av, s_sq);
    }
    s_dot = simd_sum(s_dot);
    s_sq = simd_sum(s_sq);
    if (lane == 0u) {
        p_dot[sg] = s_dot;
        p_sq[sg] = s_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float vd = lane < 8u ? p_dot[lane] : 0.0f;
        const float vs = lane < 8u ? p_sq[lane] : 0.0f;
        const float tot_dot = simd_sum(vd);
        const float tot_sq = simd_sum(vs);
        if (lane == 0u) {
            y[o] = tot_dot / sqrt(tot_sq / float(args.width) + args.eps);
        }
    }
}

// Few-row (2 <= rows <= 8) fused plain-RMS + HC mix: a [rows, width],
// fc [24, width] -> y [rows, 24]. Launches 24 threadgroups (1 per output col)
// so fc weights are read once in parallel across GPU cores with unrolled
// register accumulators (zero stack spills).
template <uint N_TOK>
kernel void v41_hc_mix_batch(
        device const float *a [[buffer(0)]],
        device const float *fc [[buffer(1)]],
        device const float *c [[buffer(2)]],
        device float *y [[buffer(3)]],
        constant Args &args [[buffer(4)]],
        uint o [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    if (o >= 24u) return;
    threadgroup float p_dot[N_TOK][8];
    threadgroup float p_sq[N_TOK][8];
    device const float *w = fc + ulong(o) * args.width;
    float s_dot[N_TOK];
    float s_sq[N_TOK];
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        s_dot[t] = 0.0f;
        s_sq[t] = 0.0f;
    }
    const uint n4 = args.width / 4u;
    for (uint i = tid; i < n4; i += 256u) {
        const uint j = i * 4u;
        const float4 wv = float4(w[j], w[j + 1u], w[j + 2u], w[j + 3u]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            const uint tt = min(t, args.rows - 1u);
            device const float *ap = a + ulong(tt) * args.width + j;
            const float4 av = float4(ap[0], ap[1], ap[2], ap[3]);
            s_dot[t] = fma(av.x, wv.x, fma(av.y, wv.y, fma(av.z, wv.z, fma(av.w, wv.w, s_dot[t]))));
            s_sq[t] = fma(av.x, av.x, fma(av.y, av.y, fma(av.z, av.z, fma(av.w, av.w, s_sq[t]))));
        }
    }
    const uint rem = n4 * 4u + tid;
    if (rem < args.width) {
        const float wv = w[rem];
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            const uint tt = min(t, args.rows - 1u);
            const float av = a[ulong(tt) * args.width + rem];
            s_dot[t] = fma(av, wv, s_dot[t]);
            s_sq[t] = fma(av, av, s_sq[t]);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        const float vd = simd_sum(s_dot[t]);
        const float vs = simd_sum(s_sq[t]);
        if (lane == 0u) {
            p_dot[t][sg] = vd;
            p_sq[t][sg] = vs;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            const float vd = lane < 8u ? p_dot[t][lane] : 0.0f;
            const float vs = lane < 8u ? p_sq[t][lane] : 0.0f;
            const float tot_dot = simd_sum(vd);
            const float tot_sq = simd_sum(vs);
            if (lane == 0u && t < args.rows) {
                y[ulong(t) * 24u + o] = tot_dot / sqrt(tot_sq / float(args.width) + args.eps);
            }
        }
    }
}

typedef decltype(v41_hc_mix_batch<2u>) v41_hc_mix_batch_fn;
template [[host_name("v41_hc_mix_batch2")]] kernel v41_hc_mix_batch_fn v41_hc_mix_batch<2u>;
template [[host_name("v41_hc_mix_batch4")]] kernel v41_hc_mix_batch_fn v41_hc_mix_batch<4u>;
template [[host_name("v41_hc_mix_batch8")]] kernel v41_hc_mix_batch_fn v41_hc_mix_batch<8u>;

// Few-row (2 <= rows <= 8) dense F32 matmul: a [rows, width] @ weight [out_dim, width]^T.
// Uses 1 SIMD group per output row (4 SGs = 128 threads/TG, zero SMEM, zero barriers)
// with the exact same 32-lane float4 reduction tree as v41_dense_rows so outputs are
// bitwise identical across all batch/tile sizes.
template <uint N_TOK>
kernel void v41_dense_batch(
        device const float *a [[buffer(0)]],
        device const float *weight [[buffer(1)]],
        device const float *c [[buffer(2)]],
        device float *y [[buffer(3)]],
        constant Args &args [[buffer(4)]],
        uint group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint out_dim = args.mode;
    const uint o = group * 4u + uint(sg);
    if (o >= out_dim) return;
    device const float *w = weight + ulong(o) * args.width;
    const uint lane_c = uint(lane) * 4u;
    float sum[N_TOK];
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        sum[t] = 0.0f;
    }
    for (uint k0 = 0u; k0 < args.width; k0 += 128u) {
        const uint fk = k0 + lane_c;
        float4 wv = float4(0.0f);
        if (fk + 3u < args.width) {
            wv = float4(w[fk], w[fk + 1u], w[fk + 2u], w[fk + 3u]);
        } else {
            wv = float4(
                fk + 0u < args.width ? w[fk + 0u] : 0.0f,
                fk + 1u < args.width ? w[fk + 1u] : 0.0f,
                fk + 2u < args.width ? w[fk + 2u] : 0.0f,
                0.0f);
        }
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            const uint tt = min(t, args.rows - 1u);
            device const float *ap = a + ulong(tt) * args.width + fk;
            float4 av;
            if (fk + 3u < args.width) {
                av = float4(ap[0], ap[1], ap[2], ap[3]);
            } else {
                av = float4(
                    fk + 0u < args.width ? ap[0] : 0.0f,
                    fk + 1u < args.width ? ap[1] : 0.0f,
                    fk + 2u < args.width ? ap[2] : 0.0f,
                    0.0f);
            }
            sum[t] = fma(av.x, wv.x, fma(av.y, wv.y, fma(av.z, wv.z, fma(av.w, wv.w, sum[t]))));
        }
    }
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        const float tot = simd_sum(sum[t]);
        if (lane == 0u && t < args.rows) {
            y[ulong(t) * out_dim + o] = tot;
        }
    }
}

typedef decltype(v41_dense_batch<2u>) v41_dense_batch_fn;
template [[host_name("v41_dense_batch2")]] kernel v41_dense_batch_fn v41_dense_batch<2u>;
template [[host_name("v41_dense_batch4")]] kernel v41_dense_batch_fn v41_dense_batch<4u>;
template [[host_name("v41_dense_batch8")]] kernel v41_dense_batch_fn v41_dense_batch<8u>;

// Fused HC collapse (with BF16 boundary) + weighted BF16 RMS norm.
// residual [rows, 4, width], pre [rows, stride], weight [width] -> y [rows, width].
// Matches rms_norm(hc_collapse(residual, pre), weight, eps) in one dispatch.
kernel void v41_collapse_rms(
        device const float *residual [[buffer(0)]],
        device const float *pre [[buffer(1)]],
        device const float *weight [[buffer(2)]],
        device float *y [[buffer(3)]],
        constant Args &args [[buffer(4)]],
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint threads [[threads_per_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[32];
    const uint stride = args.mode ? args.mode : 4u;
    device const float *r = residual + ulong(row) * 4u * args.width;
    const float p0 = pre[row * stride + 0u];
    const float p1 = pre[row * stride + 1u];
    const float p2 = pre[row * stride + 2u];
    const float p3 = pre[row * stride + 3u];

    if ((args.width & 3u) == 0u) {
        const uint w4 = args.width >> 2u;
        float4 local4[4];
        float sum = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const uint i4 = tid + k * threads;
            if (i4 < w4) {
                const uint j = i4 << 2u;
                float4 c = *(device const float4 *)(r + j) * p0;
                c = fma(*(device const float4 *)(r + args.width + j), float4(p1), c);
                c = fma(*(device const float4 *)(r + 2u * args.width + j), float4(p2), c);
                c = fma(*(device const float4 *)(r + 3u * args.width + j), float4(p3), c);
                const float4 v = float4(bf16(c.x), bf16(c.y), bf16(c.z), bf16(c.w));
                local4[k] = v;
                sum += dot(v, v);
            }
        }
        for (uint i4 = tid + 4u * threads; i4 < w4; i4 += threads) {
            const uint j = i4 << 2u;
            float4 c = *(device const float4 *)(r + j) * p0;
            c = fma(*(device const float4 *)(r + args.width + j), float4(p1), c);
            c = fma(*(device const float4 *)(r + 2u * args.width + j), float4(p2), c);
            c = fma(*(device const float4 *)(r + 3u * args.width + j), float4(p3), c);
            const float4 v = float4(bf16(c.x), bf16(c.y), bf16(c.z), bf16(c.w));
            sum += dot(v, v);
        }
        sum = simd_sum(sum);
        if (lane == 0u) partial[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum = simd_sum(lane < ((threads + 31u) >> 5u) ? partial[lane] : 0.0f);
        const float scale = 1.0f / sqrt(sum / float(args.width) + args.eps);
        const ulong out_off = ulong(row) * args.width;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const uint i4 = tid + k * threads;
            if (i4 < w4) {
                const uint j = i4 << 2u;
                const float4 wv = *(device const float4 *)(weight + j);
                const float4 out = (local4[k] * scale) * wv;
                *(device float4 *)(y + out_off + j) = float4(bf16(out.x), bf16(out.y), bf16(out.z), bf16(out.w));
            }
        }
        for (uint i4 = tid + 4u * threads; i4 < w4; i4 += threads) {
            const uint j = i4 << 2u;
            float4 c = *(device const float4 *)(r + j) * p0;
            c = fma(*(device const float4 *)(r + args.width + j), float4(p1), c);
            c = fma(*(device const float4 *)(r + 2u * args.width + j), float4(p2), c);
            c = fma(*(device const float4 *)(r + 3u * args.width + j), float4(p3), c);
            const float4 v = float4(bf16(c.x), bf16(c.y), bf16(c.z), bf16(c.w));
            const float4 wv = *(device const float4 *)(weight + j);
            const float4 out = (v * scale) * wv;
            *(device float4 *)(y + out_off + j) = float4(bf16(out.x), bf16(out.y), bf16(out.z), bf16(out.w));
        }
        return;
    }

    float local[8];
    float sum = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint i = tid + k * threads;
        if (i < args.width) {
            float c = fma(r[i], p0, 0.0f);
            c = fma(r[args.width + i], p1, c);
            c = fma(r[2u * args.width + i], p2, c);
            c = fma(r[3u * args.width + i], p3, c);
            const float v = bf16(c);
            local[k] = v;
            sum = fma(v, v, sum);
        }
    }
    for (uint i = tid + 8u * threads; i < args.width; i += threads) {
        float c = fma(r[i], p0, 0.0f);
        c = fma(r[args.width + i], p1, c);
        c = fma(r[2u * args.width + i], p2, c);
        c = fma(r[3u * args.width + i], p3, c);
        const float v = bf16(c);
        sum = fma(v, v, sum);
    }
    sum = simd_sum(sum);
    if (lane == 0u) partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < ((threads + 31u) >> 5u) ? partial[lane] : 0.0f);
    const float scale = 1.0f / sqrt(sum / float(args.width) + args.eps);

    const ulong out_off = ulong(row) * args.width;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint i = tid + k * threads;
        if (i < args.width) {
            y[out_off + i] = bf16((local[k] * scale) * weight[i]);
        }
    }
    for (uint i = tid + 8u * threads; i < args.width; i += threads) {
        float c = fma(r[i], p0, 0.0f);
        c = fma(r[args.width + i], p1, c);
        c = fma(r[2u * args.width + i], p2, c);
        c = fma(r[3u * args.width + i], p3, c);
        const float v = bf16(c);
        y[out_off + i] = bf16((v * scale) * weight[i]);
    }
}

// Fused scale + sink softmax: scores [rows, width], sinks [rows] -> probs [rows, width].
// One SIMD group (32 threads) per head row. Replaces affine + cat + softmax + narrow + contiguous.
kernel void v41_sink_softmax(
        device const float *scores [[buffer(0)]],
        device const float *sinks [[buffer(1)]],
        device const float *c [[buffer(2)]],
        device float *probs [[buffer(3)]],
        constant Args &args [[buffer(4)]],
        uint row [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint n = args.width;
    const float scale = args.eps;
    const ulong off = ulong(row) * n;
    const float sink = sinks[row];
    float m = sink;
    for (uint i = lane; i < n; i += 32u) {
        m = max(m, scores[off + i] * scale);
    }
    m = simd_max(m);
    float sum = 0.0f;
    for (uint i = lane; i < n; i += 32u) {
        const float e = exp(scores[off + i] * scale - m);
        probs[off + i] = e;
        sum += e;
    }
    sum = simd_sum(sum) + exp(sink - m);
    const float inv = 1.0f / sum;
    for (uint i = lane; i < n; i += 32u) {
        probs[off + i] *= inv;
    }
}

// Paired weighted RMSNorm + BF16 rounding over two adjacent segments
// input [rows, w0 + w1] -> segment-major output [rows * w0] followed by [rows * w1],
// so callers get contiguous [rows, w0] and [rows, w1] views with zero copies.
kernel void v41_rms_pair(
        device const float *a [[buffer(0)]],
        device const float *weight0 [[buffer(1)]],
        device const float *weight1 [[buffer(2)]],
        device float *y [[buffer(3)]],
        constant Args &args [[buffer(4)]],
        uint group [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint threads [[threads_per_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[32];
    const uint row = group >> 1u;
    const bool is_second = (group & 1u) != 0u;
    const uint w0 = args.width;
    const uint w1 = args.position;
    const uint w = is_second ? w1 : w0;
    const ulong in_off = ulong(row) * (w0 + w1) + (is_second ? w0 : 0u);
    const ulong out_off = is_second
        ? (ulong(args.rows) * w0 + ulong(row) * w1)
        : (ulong(row) * w0);
    device const float *weight = is_second ? weight1 : weight0;

    if ((w & 3u) == 0u && w <= threads * 8u) {
        const uint w4 = w >> 2u;
        float4 loc[2];
        float sum = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 2u; ++k) {
            const uint i4 = tid + k * threads;
            if (i4 < w4) {
                const ulong j = in_off + (ulong(i4) << 2u);
                const float4 x = float4(a[j], a[j + 1u], a[j + 2u], a[j + 3u]);
                loc[k] = x;
                sum += dot(x, x);
            }
        }
        sum = simd_sum(sum);
        if (lane == 0) partial[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum = simd_sum(lane < ((threads + 31u) >> 5u) ? partial[lane] : 0.0f);
        const float scale = 1.0f / sqrt(sum / float(w) + args.eps);
        #pragma unroll
        for (uint k = 0u; k < 2u; ++k) {
            const uint i4 = tid + k * threads;
            if (i4 < w4) {
                const uint c = i4 << 2u;
                const float4 wv = *(device const float4 *)(weight + c);
                const float4 out = (loc[k] * scale) * wv;
                const ulong oj = out_off + c;
                y[oj + 0u] = bf16(out.x);
                y[oj + 1u] = bf16(out.y);
                y[oj + 2u] = bf16(out.z);
                y[oj + 3u] = bf16(out.w);
            }
        }
        return;
    }

    float sum = 0.0f;
    for (uint i = tid; i < w / 4u; i += threads) {
        const ulong j = in_off + 4u * i;
        const float4 x = float4(a[j], a[j + 1u], a[j + 2u], a[j + 3u]);
        sum += dot(x, x);
    }
    if (tid < w % 4u) {
        const float x = a[in_off + (w / 4u) * 4u + tid];
        sum += x * x;
    }
    sum = simd_sum(sum);
    if (lane == 0) partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < ((threads + 31u) >> 5u) ? partial[lane] : 0.0f);
    const float scale = 1.0f / sqrt(sum / float(w) + args.eps);
    for (uint i = tid; i < w; i += threads) {
        y[out_off + i] = bf16((a[in_off + i] * scale) * weight[i]);
    }
}

// Fused decode attention heads + sink softmax + BF16 + inverse tail RoPE.
// q [64, 512], values [N, 512], sinks [64] -> y [64, 512] BF16.
// 64 threadgroups (1 head/TG) x 4 simdgroups (128 threads/TG) split keys N
// across simdgroups with zero barriers in the K loop and one merge barrier.
kernel void v41_decode_heads_rope_bf16(
        device const float *q [[buffer(0)]],
        device const float *values [[buffer(1)]],
        device const float *sinks [[buffer(2)]],
        device float *y [[buffer(3)]],
        constant Args &args [[buffer(4)]],
        uint head [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint n = args.width;
    const float scale = args.eps;
    const uint c0 = uint(lane) * 4u;
    const uint c1 = c0 + 128u;
    const uint c2 = c0 + 256u;
    const uint c3 = c0 + 384u;

    device const float *qp = q + ulong(head) * 512u;
    const float4 q0 = *(device const float4 *)(qp + c0);
    const float4 q1 = *(device const float4 *)(qp + c1);
    const float4 q2 = *(device const float4 *)(qp + c2);
    float4 q3 = *(device const float4 *)(qp + c3);
    // Fuse forward tail RoPE on Q (cols 448..511, lanes 16..31) in registers.
    if (c3 >= 448u) {
        const uint p0 = (c3 - 448u) >> 1u;
        const uint p1 = p0 + 1u;
        const float t0 = float(args.position) * args.frequencies[p0];
        const float co0 = precise::cos(t0);
        const float si0 = precise::sin(t0);
        const float re0 = q3.x, im0 = q3.y;
        q3.x = bf16(fma(re0, co0, -(im0 * si0)));
        q3.y = bf16(fma(im0, co0, re0 * si0));
        const float t1 = float(args.position) * args.frequencies[p1];
        const float co1 = precise::cos(t1);
        const float si1 = precise::sin(t1);
        const float re1 = q3.z, im1 = q3.w;
        q3.z = bf16(fma(re1, co1, -(im1 * si1)));
        q3.w = bf16(fma(im1, co1, re1 * si1));
    }
    float m = (sg == 0u) ? sinks[head] : -INFINITY;
    float l = (sg == 0u) ? 1.0f : 0.0f;
    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);
    float4 o2 = float4(0.0f);
    float4 o3 = float4(0.0f);

    for (uint k = uint(sg); k < n; k += 4u) {
        device const float *vp = values + ulong(k) * 512u;
        const float4 v0 = *(device const float4 *)(vp + c0);
        const float4 v1 = *(device const float4 *)(vp + c1);
        const float4 v2 = *(device const float4 *)(vp + c2);
        const float4 v3 = *(device const float4 *)(vp + c3);
        const float score = simd_sum(
            dot(q0, v0) + dot(q1, v1) + dot(q2, v2) + dot(q3, v3)) * scale;
        // `score`, `m`, and `l` are uniform across all 32 lanes of this simdgroup.
        if (score > m) {
            const float alpha = (l > 0.0f) ? exp(m - score) : 0.0f;
            l = fma(l, alpha, 1.0f);
            m = score;
            o0 = fma(o0, float4(alpha), v0);
            o1 = fma(o1, float4(alpha), v1);
            o2 = fma(o2, float4(alpha), v2);
            o3 = fma(o3, float4(alpha), v3);
        } else {
            const float p = exp(score - m);
            l += p;
            o0 = fma(float4(p), v0, o0);
            o1 = fma(float4(p), v1, o1);
            o2 = fma(float4(p), v2, o2);
            o3 = fma(float4(p), v3, o3);
        }
    }

    threadgroup float tg_o[4 * 512];
    threadgroup float tg_m[4];
    threadgroup float tg_l[4];
    const uint sg_base = uint(sg) * 512u;
    *(threadgroup float4 *)(tg_o + sg_base + c0) = o0;
    *(threadgroup float4 *)(tg_o + sg_base + c1) = o1;
    *(threadgroup float4 *)(tg_o + sg_base + c2) = o2;
    *(threadgroup float4 *)(tg_o + sg_base + c3) = o3;
    if (lane == 0u) {
        tg_m[sg] = m;
        tg_l[sg] = l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float M = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
    const float w0 = (tg_l[0] > 0.0f) ? exp(tg_m[0] - M) : 0.0f;
    const float w1 = (tg_l[1] > 0.0f) ? exp(tg_m[1] - M) : 0.0f;
    const float w2 = (tg_l[2] > 0.0f) ? exp(tg_m[2] - M) : 0.0f;
    const float w3 = (tg_l[3] > 0.0f) ? exp(tg_m[3] - M) : 0.0f;
    const float inv_L = 1.0f / (w0 * tg_l[0] + w1 * tg_l[1] + w2 * tg_l[2] + w3 * tg_l[3]);

    const uint col = tid * 4u;
    const float4 sum = (w0 * *(threadgroup const float4 *)(tg_o + 0u * 512u + col)
                      + w1 * *(threadgroup const float4 *)(tg_o + 1u * 512u + col)
                      + w2 * *(threadgroup const float4 *)(tg_o + 2u * 512u + col)
                      + w3 * *(threadgroup const float4 *)(tg_o + 3u * 512u + col)) * inv_L;
    float4 r = float4(bf16(sum.x), bf16(sum.y), bf16(sum.z), bf16(sum.w));
    if (col >= 448u) {
        const uint p0 = (col - 448u) >> 1u;
        const uint p1 = p0 + 1u;
        const float t0 = float(args.position) * args.frequencies[p0];
        const float co0 = precise::cos(t0);
        const float si0 = -precise::sin(t0);
        const float re0 = r.x;
        const float im0 = r.y;
        r.x = bf16(fma(re0, co0, -(im0 * si0)));
        r.y = bf16(fma(im0, co0, re0 * si0));
        const float t1 = float(args.position) * args.frequencies[p1];
        const float co1 = precise::cos(t1);
        const float si1 = -precise::sin(t1);
        const float re1 = r.z;
        const float im1 = r.w;
        r.z = bf16(fma(re1, co1, -(im1 * si1)));
        r.w = bf16(fma(im1, co1, re1 * si1));
    }
    *(device float4 *)(y + ulong(head) * 512u + col) = r;
}

// Fast F32 single-token router matvec writing directly to a host-visible
// StorageModeShared buffer: x [1, width], w [out_dim, width] -> y [out_dim].
// 1 row/TG x 4 simdgroups (128 threads/TG) = 384 TGs / 1536 SGs -> saturates DRAM.
kernel void v41_router_f32_mv(
        device const float *x [[buffer(0)]],
        device const float *w [[buffer(1)]],
        device float *y [[buffer(2)]],
        constant uint2 &geom [[buffer(3)]], // (width, out_dim)
        uint row [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint width = geom.x;
    const uint out_dim = geom.y;
    if (row >= out_dim) {
        return;
    }
    device const float *wr = w + ulong(row) * width;
    const uint n4 = width >> 2u;
    float s = 0.0f;
    for (uint i = tid; i < n4; i += 128u) {
        const uint j = i << 2u;
        s += dot(*(device const float4 *)(x + j), *(device const float4 *)(wr + j));
    }
    s = simd_sum(s);
    threadgroup float partial[4];
    if (lane == 0u) partial[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        y[row] = (partial[0] + partial[1]) + (partial[2] + partial[3]);
    }
}

// Single-row fused plain-RMS + HC mix with F16 weights (2x less DRAM traffic).
// a [1, width] F32, fc [24, width] F16 -> y [24] F32.
kernel void v41_hc_mix_single_f16(
        device const float *a [[buffer(0)]],
        device const half *fc [[buffer(1)]],
        device float *y [[buffer(2)]],
        constant uint &width [[buffer(3)]],
        constant float &eps [[buffer(4)]],
        uint o [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    if (o >= 24u) return;
    threadgroup float p_dot[8];
    threadgroup float p_sq[8];
    device const half *w = fc + ulong(o) * width;
    float s_dot = 0.0f;
    float s_sq = 0.0f;
    const uint n4 = width >> 2u;
    for (uint i = tid; i < n4; i += 256u) {
        const uint j = i << 2u;
        const float4 av = *(device const float4 *)(a + j);
        const float4 wv = float4(*(device const half4 *)(w + j));
        s_dot += dot(av, wv);
        s_sq += dot(av, av);
    }
    s_dot = simd_sum(s_dot);
    s_sq = simd_sum(s_sq);
    if (lane == 0u) {
        p_dot[sg] = s_dot;
        p_sq[sg] = s_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float vd = lane < 8u ? p_dot[lane] : 0.0f;
        const float vs = lane < 8u ? p_sq[lane] : 0.0f;
        const float tot_dot = simd_sum(vd);
        const float tot_sq = simd_sum(vs);
        if (lane == 0u) {
            y[o] = tot_dot / sqrt(tot_sq / float(width) + eps);
        }
    }
}

struct v41_block_q8_0 {
    half d;
    int8_t qs[32];
};

// Fused Q8_0 HC mix (24 outputs x 5 K-splits = 120 TGs) + parallel collapse_rms (TG 120).
// residual [4, 5120], fc_q8 [24, 20480] Q8_0, pre [4], norm_w [5120]
// -> partials [25, 5] (rows 0..23 dots, row 24 sum_sq), x_out [1, 5120].
kernel void v41_hc_mix_q8_k5_collapse(
        device const float *residual [[buffer(0)]],
        device const uchar *fc_q8 [[buffer(1)]],
        device const float *pre [[buffer(2)]],
        device const float *norm_w [[buffer(3)]],
        device float *partials [[buffer(4)]],
        device float *x_out [[buffer(5)]],
        constant float &eps [[buffer(6)]],
        uint tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    if (tg == 120u) {
        threadgroup float p_sum[8];
        const float p0 = pre[0];
        const float p1 = pre[1];
        const float p2 = pre[2];
        const float p3 = pre[3];
        float4 local4[5];
        float sum = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 5u; ++k) {
            const uint j = (tid + k * 256u) << 2u;
            float4 c = *(device const float4 *)(residual + j) * p0;
            c = fma(*(device const float4 *)(residual + 5120u + j), float4(p1), c);
            c = fma(*(device const float4 *)(residual + 10240u + j), float4(p2), c);
            c = fma(*(device const float4 *)(residual + 15360u + j), float4(p3), c);
            const float4 v = float4(bf16(c.x), bf16(c.y), bf16(c.z), bf16(c.w));
            local4[k] = v;
            sum += dot(v, v);
        }
        sum = simd_sum(sum);
        if (lane == 0u) p_sum[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float total = simd_sum(lane < 8u ? p_sum[lane] : 0.0f);
        const float scale = 1.0f / sqrt(total / 5120.0f + eps);
        #pragma unroll
        for (uint k = 0u; k < 5u; ++k) {
            const uint j = (tid + k * 256u) << 2u;
            const float4 wv = *(device const float4 *)(norm_w + j);
            const float4 out = (local4[k] * scale) * wv;
            *(device float4 *)(x_out + j) = float4(bf16(out.x), bf16(out.y), bf16(out.z), bf16(out.w));
        }
        return;
    }

    const uint o = tg / 5u;
    const uint ks = tg % 5u;
    if (o >= 24u) return;
    // 20480 / 32 = 640 Q8_0 blocks/row, 640 * 34 = 21760 bytes/row.
    device const v41_block_q8_0 *wrow =
        (device const v41_block_q8_0 *)(fc_q8 + ulong(o) * 21760u);
    const uint ix = uint(lane) >> 2u;
    const uint il = uint(lane) & 3u;
    const uint ib_base = ks * 128u + uint(sg) * 16u + ix;

    float s_dot = 0.0f;
    float s_sq = 0.0f;
    #pragma unroll
    for (uint iter = 0u; iter < 2u; ++iter) {
        const uint ib = ib_base + iter * 8u;
        device const float *yp = residual + ulong(ib) * 32u + il * 8u;
        const float4 y0 = *(device const float4 *)(yp);
        const float4 y1 = *(device const float4 *)(yp + 4u);
        device const int8_t *qs = wrow[ib].qs + il * 8u;
        s_dot += (dot(y0, float4(*(device const packed_char4 *)(qs))) +
                  dot(y1, float4(*(device const packed_char4 *)(qs + 4u)))) * float(wrow[ib].d);
        if (o == 0u) {
            s_sq += dot(y0, y0) + dot(y1, y1);
        }
    }
    s_dot = simd_sum(s_dot);
    threadgroup float p_dot[8];
    threadgroup float p_sq[8];
    if (lane == 0u) {
        p_dot[sg] = s_dot;
    }
    if (o == 0u) {
        s_sq = simd_sum(s_sq);
        if (lane == 0u) {
            p_sq[sg] = s_sq;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot_dot = simd_sum(lane < 8u ? p_dot[lane] : 0.0f);
        if (lane == 0u) {
            partials[o * 5u + ks] = tot_dot;
        }
        if (o == 0u) {
            const float tot_sq = simd_sum(lane < 8u ? p_sq[lane] : 0.0f);
            if (lane == 0u) {
                partials[120u + ks] = tot_sq;
            }
        }
    }
}

// Reduce 5 K-splits from v41_hc_mix_q8_k5_collapse + apply 16-lane parallel Sinkhorn.
kernel void v41_hc_split_reduce_k5(
        device const float *partials [[buffer(0)]],
        device const float *scale [[buffer(1)]],
        device const float *base [[buffer(2)]],
        device float *y [[buffer(3)]],
        constant float &eps [[buffer(4)]],
        uint lane [[thread_index_in_simdgroup]]) {
    constexpr float hc_eps = 1.0e-6f;
    const float sq = (partials[120u] + partials[121u]) + (partials[122u] + partials[123u]) + partials[124u];
    const float inv_rms = 1.0f / sqrt(sq / 20480.0f + eps);
    if (lane < 4u) {
        device const float *p_pre = partials + lane * 5u;
        const float m_pre = ((p_pre[0] + p_pre[1]) + (p_pre[2] + p_pre[3]) + p_pre[4]) * inv_rms;
        const float pre_z = fma(m_pre, scale[0], base[lane]);
        y[lane] = 0.5f * precise::tanh(0.5f * pre_z) + 0.5f + hc_eps;

        device const float *p_post = partials + (4u + lane) * 5u;
        const float m_post = ((p_post[0] + p_post[1]) + (p_post[2] + p_post[3]) + p_post[4]) * inv_rms;
        const float post_z = fma(m_post, scale[1], base[4u + lane]);
        y[4u + lane] = 1.0f + precise::tanh(0.5f * post_z);
    }
    const bool active = lane < 16u;
    float v = 0.0f;
    if (active) {
        device const float *p_comb = partials + (8u + lane) * 5u;
        const float m_comb = ((p_comb[0] + p_comb[1]) + (p_comb[2] + p_comb[3]) + p_comb[4]) * inv_rms;
        v = fma(m_comb, scale[2], base[8u + lane]);
    }
    float pk = max(v, simd_shuffle_xor(v, 1u));
    pk = max(pk, simd_shuffle_xor(pk, 2u));
    v = active ? exp(v - pk) : 0.0f;
    float rs = v + simd_shuffle_xor(v, 1u);
    rs += simd_shuffle_xor(rs, 2u);
    v = active ? (v / rs + hc_eps) : 0.0f;
    for (uint iteration = 0u; iteration < 20u; ++iteration) {
        if (iteration != 0u) {
            float s = v + simd_shuffle_xor(v, 1u);
            s += simd_shuffle_xor(s, 2u);
            v = active ? (v / (s + hc_eps)) : 0.0f;
        }
        float c = v + simd_shuffle_xor(v, 4u);
        c += simd_shuffle_xor(c, 8u);
        v = active ? (v / (c + hc_eps)) : 0.0f;
    }
    if (active) {
        y[8u + lane] = v;
    }
}

struct AppendRawArgs {
    uint keep_rows;
    uint src_start;
    uint position;
    uint _pad;
    float frequencies[32];
};

// Fused raw KV forward tail RoPE + RawKvFp8E8M0 QDQ + sliding-window ring append.
// Replaces v41_rope + v41_quantize + Tensor::cat (4 dispatches -> 1 dispatch).
kernel void v41_append_raw_rope_qdq(
        device const uint *prev_raw [[buffer(0)]],
        device const float *kv [[buffer(1)]],
        device uint *out_raw [[buffer(2)]],
        constant AppendRawArgs &args [[buffer(3)]],
        uint tg [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    if (tg < args.keep_rows) {
        const uint col = tid * 4u;
        *(device uint4 *)(out_raw + ulong(tg) * 512u + col) =
            *(device const uint4 *)(prev_raw + ulong(args.src_start + tg) * 512u + col);
        return;
    }
    if (tg != args.keep_rows) {
        return;
    }
    device float *dst = (device float *)(out_raw + ulong(args.keep_rows) * 512u);
    for (uint blk = uint(sg); blk < 16u; blk += 4u) {
        const uint col = blk * 32u + uint(lane);
        float value;
        if (blk < 14u) {
            value = bf16(kv[col]);
        } else {
            const uint pair = (col - 448u) >> 1u;
            const uint base = 448u + pair * 2u;
            const float re = kv[base];
            const float im = kv[base + 1u];
            const float theta = float(args.position) * args.frequencies[pair];
            const float co = precise::cos(theta);
            const float si = precise::sin(theta);
            const float rotated = ((col & 1u) == 0u)
                ? fma(re, co, -(im * si))
                : fma(im, co, re * si);
            value = bf16(rotated);
        }
        const float amax = simd_max(abs(value));
        const float scale = pow2ceil(max(amax, 1.0e-4f) * (1.0f / 448.0f));
        const float q = e4m3(abs(value) / scale);
        dst[col] = bf16(copysign(q, value) * scale);
    }
}

struct DecodeHeadsDirectArgs {
    uint raw_rows;
    uint sel_rows;
    uint visible;
    uint num_pages;
    uint k_splits;
    uint position;
    float scale;
    uint _pad;
    float frequencies[32];
};

static inline device const float *v41_select_page24(
        uint page,
        device const float *p0,  device const float *p1,
        device const float *p2,  device const float *p3,
        device const float *p4,  device const float *p5,
        device const float *p6,  device const float *p7,
        device const float *p8,  device const float *p9,
        device const float *p10, device const float *p11,
        device const float *p12, device const float *p13,
        device const float *p14, device const float *p15,
        device const float *p16, device const float *p17,
        device const float *p18, device const float *p19,
        device const float *p20, device const float *p21,
        device const float *p22, device const float *p23) {
    switch (page) {
        case 1u:  return p1;
        case 2u:  return p2;
        case 3u:  return p3;
        case 4u:  return p4;
        case 5u:  return p5;
        case 6u:  return p6;
        case 7u:  return p7;
        case 8u:  return p8;
        case 9u:  return p9;
        case 10u: return p10;
        case 11u: return p11;
        case 12u: return p12;
        case 13u: return p13;
        case 14u: return p14;
        case 15u: return p15;
        case 16u: return p16;
        case 17u: return p17;
        case 18u: return p18;
        case 19u: return p19;
        case 20u: return p20;
        case 21u: return p21;
        case 22u: return p22;
        case 23u: return p23;
        default:  return p0;
    }
}

// Pass 1 of 8-head shared-tg_v direct-page Flash-Decoding.
// Grid: (8 head_groups, k_splits) x 256 threads (8 simdgroups = 8 heads/TG).
// Cooperatively loads 4 KV rows directly from `raw` + 256-row compressed pages
// into 8 KiB threadgroup memory (zero gather_with_raw copy, 8x less L2 traffic).
kernel void v41_decode_heads_split_direct(
        device const float *q [[buffer(0)]],
        device const float *raw [[buffer(1)]],
        device const float *ids [[buffer(2)]],
        device float *part_o [[buffer(3)]],
        device float2 *part_ml [[buffer(4)]],
        constant DecodeHeadsDirectArgs &args [[buffer(5)]],
        device const float *p0  [[buffer(6)]],
        device const float *p1  [[buffer(7)]],
        device const float *p2  [[buffer(8)]],
        device const float *p3  [[buffer(9)]],
        device const float *p4  [[buffer(10)]],
        device const float *p5  [[buffer(11)]],
        device const float *p6  [[buffer(12)]],
        device const float *p7  [[buffer(13)]],
        device const float *p8  [[buffer(14)]],
        device const float *p9  [[buffer(15)]],
        device const float *p10 [[buffer(16)]],
        device const float *p11 [[buffer(17)]],
        device const float *p12 [[buffer(18)]],
        device const float *p13 [[buffer(19)]],
        device const float *p14 [[buffer(20)]],
        device const float *p15 [[buffer(21)]],
        device const float *p16 [[buffer(22)]],
        device const float *p17 [[buffer(23)]],
        device const float *p18 [[buffer(24)]],
        device const float *p19 [[buffer(25)]],
        device const float *p20 [[buffer(26)]],
        device const float *p21 [[buffer(27)]],
        device const float *p22 [[buffer(28)]],
        device const float *p23 [[buffer(29)]],
        uint2 group [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint head = group.x * 8u + uint(sg);
    const uint ks = group.y;
    const uint total_n = args.raw_rows + args.sel_rows;
    const uint chunk_n = (total_n + args.k_splits - 1u) / args.k_splits;
    const uint k_start = ks * chunk_n;
    const uint k_end = min(k_start + chunk_n, total_n);

    const uint out_idx = head * args.k_splits + ks;
    if (k_start >= k_end) {
        if (lane == 0u) {
            part_ml[out_idx] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    const uint c0 = uint(lane) * 4u;
    const uint c1 = c0 + 128u;
    const uint c2 = c0 + 256u;
    const uint c3 = c0 + 384u;

    device const float *qp = q + ulong(head) * 512u;
    const float4 q0 = *(device const float4 *)(qp + c0);
    const float4 q1 = *(device const float4 *)(qp + c1);
    const float4 q2 = *(device const float4 *)(qp + c2);
    float4 q3 = *(device const float4 *)(qp + c3);
    if (c3 >= 448u) {
        const uint pair0 = (c3 - 448u) >> 1u;
        const uint pair1 = pair0 + 1u;
        const float t0 = float(args.position) * args.frequencies[pair0];
        const float co0 = precise::cos(t0);
        const float si0 = precise::sin(t0);
        const float re0 = q3.x, im0 = q3.y;
        q3.x = bf16(fma(re0, co0, -(im0 * si0)));
        q3.y = bf16(fma(im0, co0, re0 * si0));
        const float t1 = float(args.position) * args.frequencies[pair1];
        const float co1 = precise::cos(t1);
        const float si1 = precise::sin(t1);
        const float re1 = q3.z, im1 = q3.w;
        q3.z = bf16(fma(re1, co1, -(im1 * si1)));
        q3.w = bf16(fma(im1, co1, re1 * si1));
    }

    float m = -INFINITY;
    float l = 0.0f;
    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);
    float4 o2 = float4(0.0f);
    float4 o3 = float4(0.0f);

    threadgroup float tg_v[4][512];
    const uint u = tid >> 6u;       // 0..3 (4 rows loaded in parallel)
    const uint col0 = (tid & 63u) * 8u; // 0, 8, ..., 504 (2 float4s per thread)

    for (uint k_base = k_start; k_base < k_end; k_base += 4u) {
        const uint k = k_base + u;
        if (k < k_end) {
            if (k < args.raw_rows) {
                device const float *src = raw + ulong(k) * 512u + col0;
                *(threadgroup float4 *)(tg_v[u] + col0) = *(device const float4 *)(src);
                *(threadgroup float4 *)(tg_v[u] + col0 + 4u) = *(device const float4 *)(src + 4u);
            } else {
                const float sel_f = ids[k - args.raw_rows];
                bool valid = isfinite(sel_f) && sel_f >= 0.0f && sel_f < float(args.visible);
                if (valid) {
                    const uint id = uint(sel_f);
                    const uint page = id >> 8u;
                    if (id < args.visible && page < args.num_pages) {
                        device const float *pg = v41_select_page24(
                            page, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11,
                            p12, p13, p14, p15, p16, p17, p18, p19, p20, p21, p22, p23);
                        device const float *src = pg + ulong(id & 255u) * 512u + col0;
                        *(threadgroup float4 *)(tg_v[u] + col0) = *(device const float4 *)(src);
                        *(threadgroup float4 *)(tg_v[u] + col0 + 4u) = *(device const float4 *)(src + 4u);
                    } else {
                        *(threadgroup float4 *)(tg_v[u] + col0) = float4(0.0f);
                        *(threadgroup float4 *)(tg_v[u] + col0 + 4u) = float4(0.0f);
                    }
                } else {
                    *(threadgroup float4 *)(tg_v[u] + col0) = float4(0.0f);
                    *(threadgroup float4 *)(tg_v[u] + col0 + 4u) = float4(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_valid = min(4u, k_end - k_base);
        for (uint j = 0u; j < n_valid; ++j) {
            const float4 v0 = *(threadgroup const float4 *)(tg_v[j] + c0);
            const float4 v1 = *(threadgroup const float4 *)(tg_v[j] + c1);
            const float4 v2 = *(threadgroup const float4 *)(tg_v[j] + c2);
            const float4 v3 = *(threadgroup const float4 *)(tg_v[j] + c3);
            const float score = simd_sum(
                dot(q0, v0) + dot(q1, v1) + dot(q2, v2) + dot(q3, v3)) * args.scale;
            if (score > m) {
                const float alpha = (l > 0.0f) ? exp2(m - score) : 0.0f;
                l = fma(l, alpha, 1.0f);
                m = score;
                o0 = fma(o0, float4(alpha), v0);
                o1 = fma(o1, float4(alpha), v1);
                o2 = fma(o2, float4(alpha), v2);
                o3 = fma(o3, float4(alpha), v3);
            } else {
                const float p = exp2(score - m);
                l += p;
                o0 = fma(float4(p), v0, o0);
                o1 = fma(float4(p), v1, o1);
                o2 = fma(float4(p), v2, o2);
                o3 = fma(float4(p), v3, o3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float *po = part_o + ulong(out_idx) * 512u;
    *(device float4 *)(po + c0) = o0;
    *(device float4 *)(po + c1) = o1;
    *(device float4 *)(po + c2) = o2;
    *(device float4 *)(po + c3) = o3;
    if (lane == 0u) {
        part_ml[out_idx] = float2(m, l);
    }
}

// Fused forward tail RoPE + IndexQkFp4E8M0 QDQ for [rows, 128] indexer Q.
// 1 TG per row x 128 threads (4 simdgroups = 4 x 32-element blocks).
kernel void v41_rope_qdq_index_q(
        device const float *a [[buffer(0)]],
        device float *y [[buffer(1)]],
        constant AppendRawArgs &args [[buffer(2)]],
        uint row [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const ulong row_off = ulong(row) * 128u;
    const uint col = uint(sg) * 32u + uint(lane);
    float value;
    if (sg < 2u) {
        value = bf16(a[row_off + col]);
    } else {
        const uint pair = (col - 64u) >> 1u;
        const ulong base = row_off + 64u + pair * 2u;
        const float re = a[base];
        const float im = a[base + 1u];
        const float theta = float(args.position) * args.frequencies[pair];
        const float co = precise::cos(theta);
        const float si = precise::sin(theta);
        const float rotated = ((col & 1u) == 0u)
            ? fma(re, co, -(im * si))
            : fma(im, co, re * si);
        value = bf16(rotated);
    }
    const float amax = simd_max(abs(value));
    const float scale = pow2ceil(max(amax, 7.052966104933725e-38f) * (1.0f / 6.0f));
    const float q = e2m1(abs(value) / scale);
    y[row_off + col] = bf16(copysign(q, value) * scale);
}

// Pass 2: merge K-splits + attention sink + BF16 + inverse tail RoPE.
// Grid: 64 TGs (1 head/TG) x 128 threads (1 float4/thread -> 512 dims).
kernel void v41_decode_heads_merge_rope_bf16(
        device const float *part_o [[buffer(0)]],
        device const float2 *part_ml [[buffer(1)]],
        device const float *sinks [[buffer(2)]],
        device float *y [[buffer(3)]],
        constant DecodeHeadsDirectArgs &args [[buffer(4)]],
        uint head [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]) {
    const uint k_splits = args.k_splits;
    const uint base_idx = head * k_splits;
    const float sink = sinks[head] * 1.4426950408889634f;
    float M = sink;
    float2 ml[16];
    for (uint ks = 0u; ks < k_splits; ++ks) {
        ml[ks] = part_ml[base_idx + ks];
        if (ml[ks].y > 0.0f) {
            M = max(M, ml[ks].x);
        }
    }
    const uint col = tid * 4u;
    float L = exp2(sink - M);
    float4 sum = float4(0.0f);
    for (uint ks = 0u; ks < k_splits; ++ks) {
        if (ml[ks].y > 0.0f) {
            const float w = exp2(ml[ks].x - M);
            L = fma(w, ml[ks].y, L);
            sum = fma(
                float4(w),
                *(device const float4 *)(part_o + ulong(base_idx + ks) * 512u + col),
                sum);
        }
    }
    sum *= (1.0f / L);
    float4 r = float4(bf16(sum.x), bf16(sum.y), bf16(sum.z), bf16(sum.w));
    if (col >= 448u) {
        const uint p0 = (col - 448u) >> 1u;
        const uint p1 = p0 + 1u;
        const float t0 = float(args.position) * args.frequencies[p0];
        const float co0 = precise::cos(t0);
        const float si0 = -precise::sin(t0);
        const float re0 = r.x;
        const float im0 = r.y;
        r.x = bf16(fma(re0, co0, -(im0 * si0)));
        r.y = bf16(fma(im0, co0, re0 * si0));
        const float t1 = float(args.position) * args.frequencies[p1];
        const float co1 = precise::cos(t1);
        const float si1 = -precise::sin(t1);
        const float re1 = r.z;
        const float im1 = r.w;
        r.z = bf16(fma(re1, co1, -(im1 * si1)));
        r.w = bf16(fma(im1, co1, re1 * si1));
    }
    *(device float4 *)(y + ulong(head) * 512u + col) = r;
}

// Fused multi-row Q8_0 HC mix + RMS + 16-lane parallel Sinkhorn for prefill.
// RT = 8 rows per TG x 256 threads (8 SGs = 3 outputs/SG -> all 24 outputs),
// reading native Q8_0 hc_*_fn weights (522 KB, L2-resident) with float4 input loads,
// then 1 row/SG runs the exact 16-lane Sinkhorn with zero intermediate mix buffer.
kernel void v41_hc_split_q8_rows(
        device const float *a [[buffer(0)]],        // [rows, 20480]
        device const uchar *fc_q8 [[buffer(1)]],    // [24, 640 * 34] Q8_0
        device const float *scale [[buffer(2)]],    // [3]
        device const float *base [[buffer(3)]],     // [24]
        device float *y [[buffer(4)]],              // [rows, 24]
        constant Args &args [[buffer(5)]],          // rows, width=20480, eps
        uint group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint RT = 8u;
    constexpr uint BLOCKS_PER_ROW = 640u; // 20480 / 32
    constexpr uint ROW_BYTES = BLOCKS_PER_ROW * 34u;
    threadgroup float sa[RT][128];
    threadgroup float inv_rms[RT];
    threadgroup float smix[RT][24];

    const uint row0 = group * RT;
    if (row0 >= args.rows) return;
    const uint nr = min(RT, args.rows - row0);
    const uint o0 = uint(sg), o1 = uint(sg) + 8u, o2 = uint(sg) + 16u;
    device const uchar *f0p = fc_q8 + ulong(o0) * ROW_BYTES;
    device const uchar *f1p = fc_q8 + ulong(o1) * ROW_BYTES;
    device const uchar *f2p = fc_q8 + ulong(o2) * ROW_BYTES;

    float s0[RT], s1[RT], s2[RT], sq[RT];
    #pragma unroll
    for (uint r = 0u; r < RT; ++r) {
        s0[r] = 0.0f; s1[r] = 0.0f; s2[r] = 0.0f; sq[r] = 0.0f;
    }

    const uint load_r = tid >> 5u;          // 0..7
    const uint load_c = (tid & 31u) << 2u;  // 0, 4, ..., 124
    const uint lane_c = uint(lane) << 2u;
    const uint lane_blk = uint(lane) >> 3u; // 0..3
    const uint lane_qoff = (uint(lane) & 7u) << 2u; // 0, 4, ..., 28

    for (uint k0 = 0u; k0 < 20480u; k0 += 128u) {
        if (load_r < nr) {
            *(threadgroup float4 *)(&sa[load_r][load_c]) =
                *(device const float4 *)(a + ulong(row0 + load_r) * 20480u + k0 + load_c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint bidx = (k0 >> 5u) + lane_blk;
        const ulong boff = ulong(bidx) * 34u;
        const half d0 = *(device const half *)(f0p + boff);
        const half d1 = *(device const half *)(f1p + boff);
        const half d2 = *(device const half *)(f2p + boff);
        const float4 w0 = float4(*(device const packed_char4 *)(f0p + boff + 2u + lane_qoff)) * float(d0);
        const float4 w1 = float4(*(device const packed_char4 *)(f1p + boff + 2u + lane_qoff)) * float(d1);
        const float4 w2 = float4(*(device const packed_char4 *)(f2p + boff + 2u + lane_qoff)) * float(d2);

        #pragma unroll
        for (uint r = 0u; r < RT; ++r) {
            if (r < nr) {
                const float4 av = *(threadgroup const float4 *)(&sa[r][lane_c]);
                s0[r] = fma(av.x, w0.x, fma(av.y, w0.y, fma(av.z, w0.z, fma(av.w, w0.w, s0[r]))));
                s1[r] = fma(av.x, w1.x, fma(av.y, w1.y, fma(av.z, w1.z, fma(av.w, w1.w, s1[r]))));
                s2[r] = fma(av.x, w2.x, fma(av.y, w2.y, fma(av.z, w2.z, fma(av.w, w2.w, s2[r]))));
                if (sg == 0u) {
                    sq[r] = fma(av.x, av.x, fma(av.y, av.y, fma(av.z, av.z, fma(av.w, av.w, sq[r]))));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg == 0u) {
        #pragma unroll
        for (uint r = 0u; r < RT; ++r) {
            if (r < nr) {
                const float sum_sq = simd_sum(sq[r]);
                if (lane == 0u) {
                    inv_rms[r] = rsqrt(sum_sq * (1.0f / 20480.0f) + args.eps);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint r = 0u; r < RT; ++r) {
        if (r < nr) {
            const float ir = inv_rms[r];
            const float v0 = simd_sum(s0[r]) * ir;
            const float v1 = simd_sum(s1[r]) * ir;
            const float v2 = simd_sum(s2[r]) * ir;
            if (lane == 0u) {
                smix[r][o0] = v0;
                smix[r][o1] = v1;
                smix[r][o2] = v2;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1 SG per row (sg = 0..7) executes the exact 16-lane parallel Sinkhorn.
    if (uint(sg) < nr) {
        threadgroup const float *mix = smix[sg];
        device float *out = y + ulong(row0 + uint(sg)) * 24u;
        constexpr float sink_eps = 1.0e-6f;
        if (lane < 4u) {
            const float pre_z = fma(mix[lane], scale[0], base[lane]);
            const float post_z = fma(mix[4u + lane], scale[1], base[4u + lane]);
            out[lane] = 0.5f * precise::tanh(0.5f * pre_z) + 0.5f + sink_eps;
            out[4u + lane] = 1.0f + precise::tanh(0.5f * post_z);
        }
        const bool active = lane < 16u;
        float v = active ? fma(mix[8u + lane], scale[2], base[8u + lane]) : 0.0f;
        float pk = max(v, simd_shuffle_xor(v, 1u));
        pk = max(pk, simd_shuffle_xor(pk, 2u));
        v = active ? exp(v - pk) : 0.0f;
        float rs = v + simd_shuffle_xor(v, 1u);
        rs += simd_shuffle_xor(rs, 2u);
        v = active ? (v / rs + sink_eps) : 0.0f;
        for (uint iteration = 0u; iteration < 20u; ++iteration) {
            if (iteration != 0u) {
                float s = v + simd_shuffle_xor(v, 1u);
                s += simd_shuffle_xor(s, 2u);
                v = active ? (v / (s + sink_eps)) : 0.0f;
            }
            float c = v + simd_shuffle_xor(v, 4u);
            c += simd_shuffle_xor(c, 8u);
            v = active ? (v / (c + sink_eps)) : 0.0f;
        }
        if (active) {
            out[8u + lane] = v;
        }
    }
}
