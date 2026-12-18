// Fast V4.1 decode matvec kernels (Q5_K single, grouped, and paired gate+up SwiGLU).
// Compiled into the deepseek4_qmatmul Metal library alongside quantized.metal.

static inline float dinf_v41_bf16(float x) {
    return float(bfloat(x));
}

static inline float dinf_v41_q5k_block_dot(
        device const block_q5_K * xb,
        uint q_offset,
        uint l0,
        uint iq,
        uint8_t hm1,
        uint8_t hm2,
        uint8_t hm3,
        uint8_t hm4,
        float4 y1a0, float4 y1a1,
        float4 y1b0, float4 y1b1,
        float4 y2a0, float4 y2a1,
        float4 y2b0, float4 y2b1,
        float4 sumy) {
    device const uint8_t * q1 = xb->qs + q_offset;
    device const uint8_t * q2 = q1 + 64;
    device const uint8_t * qh = xb->qh + l0;
    device const uint16_t * sc = (device const uint16_t *)xb->scales + iq;

    const uint16_t s01 = sc[0] & 0x3f3fu;
    const uint16_t m01 = sc[2] & 0x3f3fu;
    const uint16_t s45 = (sc[4] & 0x0f0fu) | ((sc[0] & 0xc0c0u) >> 2);
    const uint16_t m45 = ((sc[4] >> 4) & 0x0f0fu) | ((sc[2] & 0xc0c0u) >> 2);

    const uchar4 q1_0 = *(device const packed_uchar4 *)(q1);
    const uchar4 q1_1 = *(device const packed_uchar4 *)(q1 + 4);
    const uchar4 q2_0 = *(device const packed_uchar4 *)(q2);
    const uchar4 q2_1 = *(device const packed_uchar4 *)(q2 + 4);
    const uchar4 qh_0 = *(device const packed_uchar4 *)(qh);
    const uchar4 qh_1 = *(device const packed_uchar4 *)(qh + 4);

    const uchar4 v1a0 = (q1_0 & 0x0Fu) | select(uchar4(0), uchar4(16), (qh_0 & hm1) != uchar4(0));
    const uchar4 v1a1 = (q1_1 & 0x0Fu) | select(uchar4(0), uchar4(16), (qh_1 & hm1) != uchar4(0));
    const uchar4 v1b0 = (q1_0 >> 4u)   | select(uchar4(0), uchar4(16), (qh_0 & hm2) != uchar4(0));
    const uchar4 v1b1 = (q1_1 >> 4u)   | select(uchar4(0), uchar4(16), (qh_1 & hm2) != uchar4(0));
    const uchar4 v2a0 = (q2_0 & 0x0Fu) | select(uchar4(0), uchar4(16), (qh_0 & hm3) != uchar4(0));
    const uchar4 v2a1 = (q2_1 & 0x0Fu) | select(uchar4(0), uchar4(16), (qh_1 & hm3) != uchar4(0));
    const uchar4 v2b0 = (q2_0 >> 4u)   | select(uchar4(0), uchar4(16), (qh_0 & hm4) != uchar4(0));
    const uchar4 v2b1 = (q2_1 >> 4u)   | select(uchar4(0), uchar4(16), (qh_1 & hm4) != uchar4(0));

    const float a0 = dot(y1a0, float4(v1a0)) + dot(y1a1, float4(v1a1));
    const float a1 = dot(y1b0, float4(v1b0)) + dot(y1b1, float4(v1b1));
    const float a2 = dot(y2a0, float4(v2a0)) + dot(y2a1, float4(v2a1));
    const float a3 = dot(y2b0, float4(v2b0)) + dot(y2b1, float4(v2b1));

    const float dall = float(xb->d);
    const float dmin = float(xb->dmin);
    return dall * (float(s01 & 0xffu) * a0 +
                   float(s01 >> 8u)   * a1 +
                   float(s45 & 0xffu) * a2 +
                   float(s45 >> 8u)   * a3) -
           dmin * (sumy.x * float(m01 & 0xffu) +
                   sumy.y * float(m01 >> 8u) +
                   sumy.z * float(m45 & 0xffu) +
                   sumy.w * float(m45 >> 8u));
}

template <bool ROUND_BF16>
kernel void dinf_v41_q5k_mv(
        device const uchar * weights [[buffer(0)]],
        device const float * input [[buffer(1)]],
        device float * output [[buffer(2)]],
        constant uint & k_dim [[buffer(3)]],
        constant uint & out_dim [[buffer(4)]],
        constant uint & total_rows [[buffer(5)]],
        constant uint & weight_row_bytes [[buffer(6)]],
        uint2 group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint first_row = (group.x * 2u + uint(sg)) * 2u;
    const uint token = group.y;
    if (first_row >= out_dim || token >= total_rows) {
        return;
    }
    const bool has_row1 = (first_row + 1u) < out_dim;
    const uint nb = k_dim / 256u;

    const uint tid = uint(lane) >> 2u;
    const uint ix  = uint(lane) & 3u;
    const uint iq  = tid >> 2u;
    const uint ir  = tid & 3u;
    const uint l0  = 8u * ir;
    const uint q_offset = 32u * iq + l0;
    const uint y_offset = 64u * iq + l0;
    const uint8_t hm1 = 1u << (2u * iq);
    const uint8_t hm2 = hm1 << 1u;
    const uint8_t hm3 = hm1 << 4u;
    const uint8_t hm4 = hm2 << 4u;

    device const block_q5_K * x0 =
        (device const block_q5_K *)(weights + size_t(first_row) * weight_row_bytes);
    device const block_q5_K * x1 =
        has_row1 ? (device const block_q5_K *)(weights + size_t(first_row + 1u) * weight_row_bytes)
                 : x0;
    device const float * yy = input + size_t(token) * k_dim + y_offset;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (uint i = ix; i < nb; i += 4u) {
        device const float * y1 = yy + size_t(i) * 256u;
        device const float * y2 = y1 + 128u;
        const float4 y1a0 = float4(y1[0],  y1[1],  y1[2],  y1[3]);
        const float4 y1a1 = float4(y1[4],  y1[5],  y1[6],  y1[7]);
        const float4 y1b0 = float4(y1[32], y1[33], y1[34], y1[35]);
        const float4 y1b1 = float4(y1[36], y1[37], y1[38], y1[39]);
        const float4 y2a0 = float4(y2[0],  y2[1],  y2[2],  y2[3]);
        const float4 y2a1 = float4(y2[4],  y2[5],  y2[6],  y2[7]);
        const float4 y2b0 = float4(y2[32], y2[33], y2[34], y2[35]);
        const float4 y2b1 = float4(y2[36], y2[37], y2[38], y2[39]);
        const float4 ones = float4(1.0f);
        const float4 sumy = float4(
            dot(y1a0 + y1a1, ones),
            dot(y1b0 + y1b1, ones),
            dot(y2a0 + y2a1, ones),
            dot(y2b0 + y2b1, ones));

        sum0 += dinf_v41_q5k_block_dot(
            x0 + i, q_offset, l0, iq, hm1, hm2, hm3, hm4,
            y1a0, y1a1, y1b0, y1b1, y2a0, y2a1, y2b0, y2b1, sumy);
        if (has_row1) {
            sum1 += dinf_v41_q5k_block_dot(
                x1 + i, q_offset, l0, iq, hm1, hm2, hm3, hm4,
                y1a0, y1a1, y1b0, y1b1, y2a0, y2a1, y2b0, y2b1, sumy);
        }
    }

    sum0 = simd_sum(sum0);
    if (has_row1) {
        sum1 = simd_sum(sum1);
    }
    if (lane == 0u) {
        device float * dst = output + size_t(token) * out_dim + first_row;
        dst[0] = ROUND_BF16 ? dinf_v41_bf16(sum0) : sum0;
        if (has_row1) {
            dst[1] = ROUND_BF16 ? dinf_v41_bf16(sum1) : sum1;
        }
    }
}

typedef decltype(dinf_v41_q5k_mv<false>) dinf_v41_q5k_mv_fn;
template [[host_name("dinf_v41_q5k_mv")]] kernel dinf_v41_q5k_mv_fn
    dinf_v41_q5k_mv<false>;
template [[host_name("dinf_v41_q5k_mv_bf16")]] kernel dinf_v41_q5k_mv_fn
    dinf_v41_q5k_mv<true>;

// 16-lanes-per-block (2 blocks/step) Q5_K dot helper for nb % 4 != 0 (e.g., nb = 5, 9).
// Uses half the y registers (16 vs 32) and boosts lane utilization from 62.5%/75% to 83%/90%.
static inline float dinf_v41_q5k_block_dot_b2(
        device const block_q5_K * xb,
        uint q_offset,
        uint l0,
        uint iq,
        uint8_t hm1,
        uint8_t hm2,
        uint8_t hm3,
        uint8_t hm4,
        float4 y1a, float4 y1b,
        float4 y2a, float4 y2b,
        float4 sumy) {
    device const uint8_t * q1 = xb->qs + q_offset;
    device const uint8_t * q2 = q1 + 64;
    device const uint8_t * qh = xb->qh + l0;
    device const uint16_t * sc = (device const uint16_t *)xb->scales + iq;

    const uint16_t s01 = sc[0] & 0x3f3fu;
    const uint16_t m01 = sc[2] & 0x3f3fu;
    const uint16_t s45 = (sc[4] & 0x0f0fu) | ((sc[0] & 0xc0c0u) >> 2);
    const uint16_t m45 = ((sc[4] >> 4) & 0x0f0fu) | ((sc[2] & 0xc0c0u) >> 2);

    const uchar4 q1_0 = *(device const packed_uchar4 *)(q1);
    const uchar4 q2_0 = *(device const packed_uchar4 *)(q2);
    const uchar4 qh_0 = *(device const packed_uchar4 *)(qh);

    const uchar4 v1a = (q1_0 & 0x0Fu) | select(uchar4(0), uchar4(16), (qh_0 & hm1) != uchar4(0));
    const uchar4 v1b = (q1_0 >> 4u)   | select(uchar4(0), uchar4(16), (qh_0 & hm2) != uchar4(0));
    const uchar4 v2a = (q2_0 & 0x0Fu) | select(uchar4(0), uchar4(16), (qh_0 & hm3) != uchar4(0));
    const uchar4 v2b = (q2_0 >> 4u)   | select(uchar4(0), uchar4(16), (qh_0 & hm4) != uchar4(0));

    const float a0 = dot(y1a, float4(v1a));
    const float a1 = dot(y1b, float4(v1b));
    const float a2 = dot(y2a, float4(v2a));
    const float a3 = dot(y2b, float4(v2b));

    const float dall = float(xb->d);
    const float dmin = float(xb->dmin);
    return dall * (float(s01 & 0xffu) * a0 +
                   float(s01 >> 8u)   * a1 +
                   float(s45 & 0xffu) * a2 +
                   float(s45 >> 8u)   * a3) -
           dmin * (sumy.x * float(m01 & 0xffu) +
                   sumy.y * float(m01 >> 8u) +
                   sumy.z * float(m45 & 0xffu) +
                   sumy.w * float(m45 >> 8u));
}

template <bool ROUND_BF16>
kernel void dinf_v41_q5k_mv_b2(
        device const uchar * weights [[buffer(0)]],
        device const float * input [[buffer(1)]],
        device float * output [[buffer(2)]],
        constant uint & k_dim [[buffer(3)]],
        constant uint & out_dim [[buffer(4)]],
        constant uint & total_rows [[buffer(5)]],
        constant uint & weight_row_bytes [[buffer(6)]],
        uint2 group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint first_row = (group.x * 2u + uint(sg)) * 2u;
    const uint token = group.y;
    if (first_row >= out_dim || token >= total_rows) {
        return;
    }
    const bool has_row1 = (first_row + 1u) < out_dim;
    const uint nb = k_dim / 256u;

    const uint tid = uint(lane) >> 1u;
    const uint ix  = uint(lane) & 1u;
    const uint iq  = tid >> 3u;
    const uint ir  = tid & 7u;
    const uint l0  = 4u * ir;
    const uint q_offset = 32u * iq + l0;
    const uint y_offset = 64u * iq + l0;
    const uint8_t hm1 = 1u << (2u * iq);
    const uint8_t hm2 = hm1 << 1u;
    const uint8_t hm3 = hm1 << 4u;
    const uint8_t hm4 = hm2 << 4u;

    device const block_q5_K * x0 =
        (device const block_q5_K *)(weights + size_t(first_row) * weight_row_bytes);
    device const block_q5_K * x1 =
        has_row1 ? (device const block_q5_K *)(weights + size_t(first_row + 1u) * weight_row_bytes)
                 : x0;
    device const float * yy = input + size_t(token) * k_dim + y_offset;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (uint i = ix; i < nb; i += 2u) {
        device const float * y1 = yy + size_t(i) * 256u;
        device const float * y2 = y1 + 128u;
        const float4 y1a = float4(y1[0],  y1[1],  y1[2],  y1[3]);
        const float4 y1b = float4(y1[32], y1[33], y1[34], y1[35]);
        const float4 y2a = float4(y2[0],  y2[1],  y2[2],  y2[3]);
        const float4 y2b = float4(y2[32], y2[33], y2[34], y2[35]);
        const float4 ones = float4(1.0f);
        const float4 sumy = float4(
            dot(y1a, ones), dot(y1b, ones), dot(y2a, ones), dot(y2b, ones));

        sum0 += dinf_v41_q5k_block_dot_b2(
            x0 + i, q_offset, l0, iq, hm1, hm2, hm3, hm4,
            y1a, y1b, y2a, y2b, sumy);
        if (has_row1) {
            sum1 += dinf_v41_q5k_block_dot_b2(
                x1 + i, q_offset, l0, iq, hm1, hm2, hm3, hm4,
                y1a, y1b, y2a, y2b, sumy);
        }
    }

    sum0 = simd_sum(sum0);
    if (has_row1) {
        sum1 = simd_sum(sum1);
    }
    if (lane == 0u) {
        device float * dst = output + size_t(token) * out_dim + first_row;
        dst[0] = ROUND_BF16 ? dinf_v41_bf16(sum0) : sum0;
        if (has_row1) {
            dst[1] = ROUND_BF16 ? dinf_v41_bf16(sum1) : sum1;
        }
    }
}

typedef decltype(dinf_v41_q5k_mv_b2<false>) dinf_v41_q5k_mv_b2_fn;
template [[host_name("dinf_v41_q5k_mv_b2")]] kernel dinf_v41_q5k_mv_b2_fn
    dinf_v41_q5k_mv_b2<false>;
template [[host_name("dinf_v41_q5k_mv_b2_bf16")]] kernel dinf_v41_q5k_mv_b2_fn
    dinf_v41_q5k_mv_b2<true>;

// Single-dispatch grouped Q5_K matvec: input [groups, k_dim] -> output [1, out_dim].
// Requires rows_per_group to be even so every 2-row pair shares one input group.
template <bool ROUND_BF16>
kernel void dinf_v41_q5k_grouped_mv(
        device const uchar * weights [[buffer(0)]],
        device const float * input [[buffer(1)]],
        device float * output [[buffer(2)]],
        constant uint & k_dim [[buffer(3)]],
        constant uint & out_dim [[buffer(4)]],
        constant uint & rows_per_group [[buffer(5)]],
        constant uint & weight_row_bytes [[buffer(6)]],
        uint group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint first_row = (group * 2u + uint(sg)) * 2u;
    if (first_row >= out_dim) {
        return;
    }
    const uint g = first_row / rows_per_group;
    const uint nb = k_dim / 256u;

    const uint tid = uint(lane) >> 2u;
    const uint ix  = uint(lane) & 3u;
    const uint iq  = tid >> 2u;
    const uint ir  = tid & 3u;
    const uint l0  = 8u * ir;
    const uint q_offset = 32u * iq + l0;
    const uint y_offset = 64u * iq + l0;
    const uint8_t hm1 = 1u << (2u * iq);
    const uint8_t hm2 = hm1 << 1u;
    const uint8_t hm3 = hm1 << 4u;
    const uint8_t hm4 = hm2 << 4u;

    device const block_q5_K * x0 =
        (device const block_q5_K *)(weights + size_t(first_row) * weight_row_bytes);
    device const block_q5_K * x1 =
        (device const block_q5_K *)(weights + size_t(first_row + 1u) * weight_row_bytes);
    device const float * yy = input + size_t(g) * k_dim + y_offset;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (uint i = ix; i < nb; i += 4u) {
        device const float * y1 = yy + size_t(i) * 256u;
        device const float * y2 = y1 + 128u;
        const float4 y1a0 = float4(y1[0],  y1[1],  y1[2],  y1[3]);
        const float4 y1a1 = float4(y1[4],  y1[5],  y1[6],  y1[7]);
        const float4 y1b0 = float4(y1[32], y1[33], y1[34], y1[35]);
        const float4 y1b1 = float4(y1[36], y1[37], y1[38], y1[39]);
        const float4 y2a0 = float4(y2[0],  y2[1],  y2[2],  y2[3]);
        const float4 y2a1 = float4(y2[4],  y2[5],  y2[6],  y2[7]);
        const float4 y2b0 = float4(y2[32], y2[33], y2[34], y2[35]);
        const float4 y2b1 = float4(y2[36], y2[37], y2[38], y2[39]);
        const float4 ones = float4(1.0f);
        const float4 sumy = float4(
            dot(y1a0 + y1a1, ones),
            dot(y1b0 + y1b1, ones),
            dot(y2a0 + y2a1, ones),
            dot(y2b0 + y2b1, ones));

        sum0 += dinf_v41_q5k_block_dot(
            x0 + i, q_offset, l0, iq, hm1, hm2, hm3, hm4,
            y1a0, y1a1, y1b0, y1b1, y2a0, y2a1, y2b0, y2b1, sumy);
        sum1 += dinf_v41_q5k_block_dot(
            x1 + i, q_offset, l0, iq, hm1, hm2, hm3, hm4,
            y1a0, y1a1, y1b0, y1b1, y2a0, y2a1, y2b0, y2b1, sumy);
    }

    sum0 = simd_sum(sum0);
    sum1 = simd_sum(sum1);
    if (lane == 0u) {
        output[first_row]      = ROUND_BF16 ? dinf_v41_bf16(sum0) : sum0;
        output[first_row + 1u] = ROUND_BF16 ? dinf_v41_bf16(sum1) : sum1;
    }
}

typedef decltype(dinf_v41_q5k_grouped_mv<false>) dinf_v41_q5k_grouped_mv_fn;
template [[host_name("dinf_v41_q5k_grouped_mv")]] kernel dinf_v41_q5k_grouped_mv_fn
    dinf_v41_q5k_grouped_mv<false>;
template [[host_name("dinf_v41_q5k_grouped_mv_bf16")]] kernel dinf_v41_q5k_grouped_mv_fn
    dinf_v41_q5k_grouped_mv<true>;

// Fused paired Q5_K gate + up + BF16 clamped SwiGLU (shared expert decode).
// Shares input loads across 1 gate row and 1 up row per SIMD group (2 rows/TG -> 1152 TGs).
kernel void dinf_v41_q5k_pair_swiglu_bf16(
        device const uchar * w_gate [[buffer(0)]],
        device const uchar * w_up [[buffer(1)]],
        device const float * input [[buffer(2)]],
        device float * output [[buffer(3)]],
        constant uint4 & geom [[buffer(4)]],   // (k_dim, out_dim, row_bytes, unused)
        constant float4 & bounds [[buffer(5)]], // (-inf, 10, -10, 10)
        uint group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint k_dim = geom.x;
    const uint out_dim = geom.y;
    const uint weight_row_bytes = geom.z;
    const uint row = group * 2u + uint(sg);
    if (row >= out_dim) {
        return;
    }
    const uint nb = k_dim / 256u;

    const uint tid = uint(lane) >> 2u;
    const uint ix  = uint(lane) & 3u;
    const uint iq  = tid >> 2u;
    const uint ir  = tid & 3u;
    const uint l0  = 8u * ir;
    const uint q_offset = 32u * iq + l0;
    const uint y_offset = 64u * iq + l0;
    const uint8_t hm1 = 1u << (2u * iq);
    const uint8_t hm2 = hm1 << 1u;
    const uint8_t hm3 = hm1 << 4u;
    const uint8_t hm4 = hm2 << 4u;

    device const block_q5_K * g0 =
        (device const block_q5_K *)(w_gate + size_t(row) * weight_row_bytes);
    device const block_q5_K * u0 =
        (device const block_q5_K *)(w_up + size_t(row) * weight_row_bytes);
    device const float * yy = input + y_offset;

    float sg0 = 0.0f;
    float su0 = 0.0f;

    for (uint i = ix; i < nb; i += 4u) {
        device const float * y1 = yy + size_t(i) * 256u;
        device const float * y2 = y1 + 128u;
        const float4 y1a0 = float4(y1[0],  y1[1],  y1[2],  y1[3]);
        const float4 y1a1 = float4(y1[4],  y1[5],  y1[6],  y1[7]);
        const float4 y1b0 = float4(y1[32], y1[33], y1[34], y1[35]);
        const float4 y1b1 = float4(y1[36], y1[37], y1[38], y1[39]);
        const float4 y2a0 = float4(y2[0],  y2[1],  y2[2],  y2[3]);
        const float4 y2a1 = float4(y2[4],  y2[5],  y2[6],  y2[7]);
        const float4 y2b0 = float4(y2[32], y2[33], y2[34], y2[35]);
        const float4 y2b1 = float4(y2[36], y2[37], y2[38], y2[39]);
        const float4 ones = float4(1.0f);
        const float4 sumy = float4(
            dot(y1a0 + y1a1, ones),
            dot(y1b0 + y1b1, ones),
            dot(y2a0 + y2a1, ones),
            dot(y2b0 + y2b1, ones));

        sg0 += dinf_v41_q5k_block_dot(
            g0 + i, q_offset, l0, iq, hm1, hm2, hm3, hm4,
            y1a0, y1a1, y1b0, y1b1, y2a0, y2a1, y2b0, y2b1, sumy);
        su0 += dinf_v41_q5k_block_dot(
            u0 + i, q_offset, l0, iq, hm1, hm2, hm3, hm4,
            y1a0, y1a1, y1b0, y1b1, y2a0, y2a1, y2b0, y2b1, sumy);
    }

    sg0 = simd_sum(sg0);
    su0 = simd_sum(su0);
    if (lane == 0u) {
        const float g_0 = dinf_v41_bf16(sg0);
        const float u_0 = dinf_v41_bf16(su0);
        const float gc0 = min(max(g_0, bounds.x), bounds.y);
        const float uc0 = min(max(u_0, bounds.z), bounds.w);
        output[row] = dinf_v41_bf16((gc0 / (1.0f + exp(-gc0))) * uc0);
    }
}

// -----------------------------------------------------------------------------
// Fast grouped multi-row routed-expert decode kernels (IQ1_M, IQ2_XXS, IQ2_XS).
// 16-element sub-blocks per lane (half register pressure, 90-100% lane efficiency)
// and NSG = 4 (128 threads/TG, halving LUT load cost for IQ2 formats).
// 1 dispatch for all 6 experts' gate + up + clamped SwiGLU -> [6, out_dim].
// 1 dispatch for all 6 experts' down -> [6, out_dim].
// -----------------------------------------------------------------------------

static inline float dinf_v41_iq1m_sub16_dot(
        device const block_iq1_m * xr,
        uint il,
        float4 y0, float4 y1, float4 y2, float4 y3,
        float2 sumy) {
    const uint ib32 = il >> 1u;
    const uint half16 = il & 1u;
    device const uint16_t * sc = (device const uint16_t *)xr->scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12u) | ((sc[1] >> 8u) & 0x00f0u) |
                ((sc[2] >> 4u) & 0x0f00u) | (sc[3] & 0xf000u);

    device const uint8_t * qs = xr->qs + 4u * ib32 + 2u * half16;
    const uint8_t h = xr->qh[2u * ib32 + half16];

    const uchar4 g1 = as_type<uchar4>(iq1s_grid_gpu[uint(qs[0]) | ((uint(h) << 8u) & 0x700u)]);
    const uchar4 g2 = as_type<uchar4>(iq1s_grid_gpu[uint(qs[1]) | ((uint(h) << 4u) & 0x700u)]);

    const float s = dot(y0, float4(g1 & 0x0Fu)) + dot(y1, float4(g1 >> 4u))
                  + dot(y2, float4(g2 & 0x0Fu)) + dot(y3, float4(g2 >> 4u));
    const float delta = sumy.x * ((h & 0x08u) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA))
                      + sumy.y * ((h & 0x80u) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA));
    const float ls = float(2u * ((sc[ib32 >> 1u] >> (6u * (ib32 & 1u) + 3u * half16)) & 7u) + 1u);
    return float(scale.f16) * ls * (s + delta);
}

static inline float dinf_v41_iq2xxs_sub16_dot(
        device const block_iq2_xxs * xr,
        uint il,
        float4 y0, float4 y1, float4 y2, float4 y3) {
    const uint ib32 = il >> 1u;
    const uint half16 = il & 1u;
    device const uint16_t * q2 = xr->qs + 4u * ib32;
    const uint16_t qg = q2[half16];
    const uint32_t aux_s = as_type<uint32_t>(*(device const packed_uchar4 *)(q2 + 2));
    const float dl = float(xr->d) * (0.5f + float(aux_s >> 28u));

    const uchar4 m_lo = uchar4(1u, 2u, 4u, 8u);
    const uchar4 m_hi = uchar4(16u, 32u, 64u, 128u);

    const uint64_t g0 = iq2xxs_grid[qg & 0xffu];
    const uint64_t g1 = iq2xxs_grid[qg >> 8u];
    const uint shift = 14u * half16;
    const uint8_t s0 = ksigns_iq2xs[(aux_s >> shift) & 127u];
    const uint8_t s1 = ksigns_iq2xs[(aux_s >> (shift + 7u)) & 127u];

    const float sum =
        dot(select(y0, -y0, (uchar4(s0) & m_lo) != uchar4(0)), float4(as_type<uchar4>(uint(g0)))) +
        dot(select(y1, -y1, (uchar4(s0) & m_hi) != uchar4(0)), float4(as_type<uchar4>(uint(g0 >> 32u)))) +
        dot(select(y2, -y2, (uchar4(s1) & m_lo) != uchar4(0)), float4(as_type<uchar4>(uint(g1)))) +
        dot(select(y3, -y3, (uchar4(s1) & m_hi) != uchar4(0)), float4(as_type<uchar4>(uint(g1 >> 32u))));
    return dl * sum;
}

static inline float dinf_v41_iq2xs_sub16_dot(
        device const block_iq2_xs * xr,
        uint il,
        float4 y0, float4 y1, float4 y2, float4 y3) {
    const uint ib32 = il >> 1u;
    const uint half16 = il & 1u;
    device const uint16_t * q2 = xr->qs + 4u * ib32 + 2u * half16;
    const float dl = float(xr->d) * (0.5f + float((xr->scales[ib32] >> (4u * half16)) & 0xfu));

    const uchar4 m_lo = uchar4(1u, 2u, 4u, 8u);
    const uchar4 m_hi = uchar4(16u, 32u, 64u, 128u);

    const uint16_t qv0 = q2[0], qv1 = q2[1];
    const uint64_t g0 = iq2xs_grid[qv0 & 511u];
    const uint8_t s0 = ksigns_iq2xs[qv0 >> 9u];
    const uint64_t g1 = iq2xs_grid[qv1 & 511u];
    const uint8_t s1 = ksigns_iq2xs[qv1 >> 9u];

    const float sum =
        dot(select(y0, -y0, (uchar4(s0) & m_lo) != uchar4(0)), float4(as_type<uchar4>(uint(g0)))) +
        dot(select(y1, -y1, (uchar4(s0) & m_hi) != uchar4(0)), float4(as_type<uchar4>(uint(g0 >> 32u)))) +
        dot(select(y2, -y2, (uchar4(s1) & m_lo) != uchar4(0)), float4(as_type<uchar4>(uint(g1)))) +
        dot(select(y3, -y3, (uchar4(s1) & m_hi) != uchar4(0)), float4(as_type<uchar4>(uint(g1 >> 32u))));
    return dl * sum;
}

static inline float dinf_v41_iq1s_sub16_dot(
        device const block_iq1_s * xr,
        uint il,
        float4 y0, float4 y1, float4 y2, float4 y3,
        float sumy16) {
    const uint ib32 = il >> 1u;
    const uint half16 = il & 1u;
    const uint16_t qh = xr->qh[ib32];
    const float dl = float(xr->d) * float(2u * ((qh >> 12u) & 7u) + 1u);
    const float delta = (qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
    device const uint8_t * qs = xr->qs + 4u * ib32 + 2u * half16;
    const uint16_t h = qh >> (6u * half16);

    const uchar4 g1 = as_type<uchar4>(iq1s_grid_gpu[uint(qs[0]) | ((uint(h) << 8u) & 0x700u)]);
    const uchar4 g2 = as_type<uchar4>(iq1s_grid_gpu[uint(qs[1]) | ((uint(h) << 5u) & 0x700u)]);

    const float s = dot(y0, float4(g1 & 0x0Fu)) + dot(y1, float4(g1 >> 4u))
                  + dot(y2, float4(g2 & 0x0Fu)) + dot(y3, float4(g2 >> 4u));
    return dl * (s + delta * sumy16);
}

static inline float dinf_v41_q2k_sub16_dot(
        device const block_q2_K * xr,
        uint il,
        float4 y0, float4 y1, float4 y2, float4 y3,
        float sumy16) {
    const uint8_t sc = xr->scales[il];
    const float dl = float(xr->d) * float(sc & 0x0Fu);
    const float ml = float(xr->dmin) * float(sc >> 4u);
    device const uint8_t * q = xr->qs + 32u * (il >> 3u) + 16u * (il & 1u);
    const uint shift = 2u * ((il >> 1u) & 3u);
    const uchar4 q0 = (*(device const packed_uchar4 *)(q + 0u)  >> shift) & uchar4(3u);
    const uchar4 q1 = (*(device const packed_uchar4 *)(q + 4u)  >> shift) & uchar4(3u);
    const uchar4 q2 = (*(device const packed_uchar4 *)(q + 8u)  >> shift) & uchar4(3u);
    const uchar4 q3 = (*(device const packed_uchar4 *)(q + 12u) >> shift) & uchar4(3u);
    const float s = dot(y0, float4(q0)) + dot(y1, float4(q1))
                  + dot(y2, float4(q2)) + dot(y3, float4(q3));
    return dl * s - ml * sumy16;
}

// Vectorized 32-element half-quad Q2_K dot streaming 2 float4 activations at a
// time (8 live FP32 regs instead of 32) with full FP32 precision.
static inline float dinf_v41_q2k_hq32_dot_f32(
        device const block_q2_K * xr,
        uint half128,
        uint is_odd16,
        uint q_off,
        device const float * yb) {
    const uint2 sc8 = *(device const packed_uint2 *)(xr->scales + 8u * half128);
    const uint2 qv = *(device const packed_uint2 *)(xr->qs + q_off);
    const half2 dm = *(device const packed_half2 *)(&xr->d);
    const uchar4 sl = as_type<uchar4>(sc8.x);
    const uchar4 sh = as_type<uchar4>(sc8.y);
    const uchar4 sc4 = is_odd16
        ? uchar4(sl.y, sl.w, sh.y, sh.w)
        : uchar4(sl.x, sl.z, sh.x, sh.z);
    const uint qx = qv.x;
    const uint qy = qv.y;
    const float4 ones = float4(1.0f);

    float4 p, sumy;
    {
        const float4 ya = *(device const float4 *)(yb + 0u);
        const float4 y_b = *(device const float4 *)(yb + 4u);
        sumy.x = dot(ya + y_b, ones);
        p.x = dot(ya, float4(as_type<uchar4>(qx & 0x03030303u)))
            + dot(y_b, float4(as_type<uchar4>(qy & 0x03030303u)));
    }
    {
        const float4 ya = *(device const float4 *)(yb + 32u);
        const float4 y_b = *(device const float4 *)(yb + 36u);
        sumy.y = dot(ya + y_b, ones);
        p.y = dot(ya, float4(as_type<uchar4>((qx >> 2u) & 0x03030303u)))
            + dot(y_b, float4(as_type<uchar4>((qy >> 2u) & 0x03030303u)));
    }
    {
        const float4 ya = *(device const float4 *)(yb + 64u);
        const float4 y_b = *(device const float4 *)(yb + 68u);
        sumy.z = dot(ya + y_b, ones);
        p.z = dot(ya, float4(as_type<uchar4>((qx >> 4u) & 0x03030303u)))
            + dot(y_b, float4(as_type<uchar4>((qy >> 4u) & 0x03030303u)));
    }
    {
        const float4 ya = *(device const float4 *)(yb + 96u);
        const float4 y_b = *(device const float4 *)(yb + 100u);
        sumy.w = dot(ya + y_b, ones);
        p.w = dot(ya, float4(as_type<uchar4>((qx >> 6u) & 0x03030303u)))
            + dot(y_b, float4(as_type<uchar4>((qy >> 6u) & 0x03030303u)));
    }

    const float4 dl_s = float4(sc4 & uchar4(0x0Fu));
    const float4 ml_s = float4(sc4 >> uchar4(4u));
    return fma(float(dm.x), dot(dl_s, p), -float(dm.y) * dot(ml_s, sumy));
}

static inline float2 dinf_v41_q2k_hq32_dot_pair_f32(
        device const block_q2_K * xg,
        device const block_q2_K * xu,
        uint half128,
        uint is_odd16,
        uint q_off,
        device const float * yb) {
    // Issue both gate and up device loads upfront to overlap DRAM latency,
    // streaming only 2 float4 activation vectors at a time for low reg pressure.
    const uint2 g_sc8 = *(device const packed_uint2 *)(xg->scales + 8u * half128);
    const uint2 g_qv = *(device const packed_uint2 *)(xg->qs + q_off);
    const half2 g_dm = *(device const packed_half2 *)(&xg->d);

    const uint2 u_sc8 = *(device const packed_uint2 *)(xu->scales + 8u * half128);
    const uint2 u_qv = *(device const packed_uint2 *)(xu->qs + q_off);
    const half2 u_dm = *(device const packed_half2 *)(&xu->d);

    const float4 ones = float4(1.0f);
    float4 gp, up, sumy;
    {
        const float4 ya = *(device const float4 *)(yb + 0u);
        const float4 y_b = *(device const float4 *)(yb + 4u);
        sumy.x = dot(ya + y_b, ones);
        gp.x = dot(ya, float4(as_type<uchar4>(g_qv.x & 0x03030303u)))
             + dot(y_b, float4(as_type<uchar4>(g_qv.y & 0x03030303u)));
        up.x = dot(ya, float4(as_type<uchar4>(u_qv.x & 0x03030303u)))
             + dot(y_b, float4(as_type<uchar4>(u_qv.y & 0x03030303u)));
    }
    {
        const float4 ya = *(device const float4 *)(yb + 32u);
        const float4 y_b = *(device const float4 *)(yb + 36u);
        sumy.y = dot(ya + y_b, ones);
        gp.y = dot(ya, float4(as_type<uchar4>((g_qv.x >> 2u) & 0x03030303u)))
             + dot(y_b, float4(as_type<uchar4>((g_qv.y >> 2u) & 0x03030303u)));
        up.y = dot(ya, float4(as_type<uchar4>((u_qv.x >> 2u) & 0x03030303u)))
             + dot(y_b, float4(as_type<uchar4>((u_qv.y >> 2u) & 0x03030303u)));
    }
    {
        const float4 ya = *(device const float4 *)(yb + 64u);
        const float4 y_b = *(device const float4 *)(yb + 68u);
        sumy.z = dot(ya + y_b, ones);
        gp.z = dot(ya, float4(as_type<uchar4>((g_qv.x >> 4u) & 0x03030303u)))
             + dot(y_b, float4(as_type<uchar4>((g_qv.y >> 4u) & 0x03030303u)));
        up.z = dot(ya, float4(as_type<uchar4>((u_qv.x >> 4u) & 0x03030303u)))
             + dot(y_b, float4(as_type<uchar4>((u_qv.y >> 4u) & 0x03030303u)));
    }
    {
        const float4 ya = *(device const float4 *)(yb + 96u);
        const float4 y_b = *(device const float4 *)(yb + 100u);
        sumy.w = dot(ya + y_b, ones);
        gp.w = dot(ya, float4(as_type<uchar4>((g_qv.x >> 6u) & 0x03030303u)))
             + dot(y_b, float4(as_type<uchar4>((g_qv.y >> 6u) & 0x03030303u)));
        up.w = dot(ya, float4(as_type<uchar4>((u_qv.x >> 6u) & 0x03030303u)))
             + dot(y_b, float4(as_type<uchar4>((u_qv.y >> 6u) & 0x03030303u)));
    }

    const uchar4 g_sl = as_type<uchar4>(g_sc8.x);
    const uchar4 g_sh = as_type<uchar4>(g_sc8.y);
    const uchar4 g_sc4 = is_odd16
        ? uchar4(g_sl.y, g_sl.w, g_sh.y, g_sh.w)
        : uchar4(g_sl.x, g_sl.z, g_sh.x, g_sh.z);
    const float res_g = fma(
        float(g_dm.x),
        dot(float4(g_sc4 & uchar4(0x0Fu)), gp),
        -float(g_dm.y) * dot(float4(g_sc4 >> uchar4(4u)), sumy));

    const uchar4 u_sl = as_type<uchar4>(u_sc8.x);
    const uchar4 u_sh = as_type<uchar4>(u_sc8.y);
    const uchar4 u_sc4 = is_odd16
        ? uchar4(u_sl.y, u_sl.w, u_sh.y, u_sh.w)
        : uchar4(u_sl.x, u_sl.z, u_sh.x, u_sh.z);
    const float res_u = fma(
        float(u_dm.x),
        dot(float4(u_sc4 & uchar4(0x0Fu)), up),
        -float(u_dm.y) * dot(float4(u_sc4 >> uchar4(4u)), sumy));

    return float2(res_g, res_u);
}

static inline float dinf_v41_iq1s_sub16_dot_tg(
        device const block_iq1_s * xr,
        uint il,
        threadgroup const uint32_t * grid,
        float4 y0, float4 y1, float4 y2, float4 y3,
        float sumy16) {
    const uint ib32 = il >> 1u;
    const uint half16 = il & 1u;
    const uint16_t qh = xr->qh[ib32];
    const float dl = float(xr->d) * float(2u * ((qh >> 12u) & 7u) + 1u);
    const float delta = (qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
    device const uint8_t * qs = xr->qs + 4u * ib32 + 2u * half16;
    const uint16_t h = qh >> (6u * half16);

    const uchar4 g1 = as_type<uchar4>(grid[uint(qs[0]) | ((uint(h) << 8u) & 0x700u)]);
    const uchar4 g2 = as_type<uchar4>(grid[uint(qs[1]) | ((uint(h) << 5u) & 0x700u)]);

    const float s = dot(y0, float4(g1 & 0x0Fu)) + dot(y1, float4(g1 >> 4u))
                  + dot(y2, float4(g2 & 0x0Fu)) + dot(y3, float4(g2 >> 4u));
    return dl * (s + delta * sumy16);
}

static inline float dinf_v41_iq1s_sub32_dot_tg(
        device const block_iq1_s * xr,
        uint ib32,
        threadgroup const uint32_t * grid,
        float4 y0, float4 y1, float4 y2, float4 y3,
        float4 y4, float4 y5, float4 y6, float4 y7,
        float sumy32) {
    const uint16_t qh = xr->qh[ib32];
    const float dl = float(xr->d) * float(2u * ((qh >> 12u) & 7u) + 1u);
    const float delta = (qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
    const uchar4 qs = *(device const packed_uchar4 *)(xr->qs + 4u * ib32);

    const uchar4 g0 = as_type<uchar4>(grid[uint(qs[0]) | ((uint(qh) << 8u) & 0x700u)]);
    const uchar4 g1 = as_type<uchar4>(grid[uint(qs[1]) | ((uint(qh) << 5u) & 0x700u)]);
    const uchar4 g2 = as_type<uchar4>(grid[uint(qs[2]) | ((uint(qh) << 2u) & 0x700u)]);
    const uchar4 g3 = as_type<uchar4>(grid[uint(qs[3]) | ((uint(qh) >> 1u) & 0x700u)]);

    const float s = dot(y0, float4(g0 & 0x0Fu)) + dot(y1, float4(g0 >> 4u))
                  + dot(y2, float4(g1 & 0x0Fu)) + dot(y3, float4(g1 >> 4u))
                  + dot(y4, float4(g2 & 0x0Fu)) + dot(y5, float4(g2 >> 4u))
                  + dot(y6, float4(g3 & 0x0Fu)) + dot(y7, float4(g3 >> 4u));
    return dl * (s + delta * sumy32);
}

static inline float dinf_v41_iq1m_sub16_dot_tg(
        device const block_iq1_m * xr,
        uint il,
        threadgroup const uint32_t * grid,
        float4 y0, float4 y1, float4 y2, float4 y3,
        float2 sumy) {
    const uint ib32 = il >> 1u;
    const uint half16 = il & 1u;
    device const uint16_t * sc = (device const uint16_t *)xr->scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12u) | ((sc[1] >> 8u) & 0x00f0u) |
                ((sc[2] >> 4u) & 0x0f00u) | (sc[3] & 0xf000u);

    device const uint8_t * qs = xr->qs + 4u * ib32 + 2u * half16;
    const uint8_t h = xr->qh[2u * ib32 + half16];

    const uchar4 g1 = as_type<uchar4>(grid[uint(qs[0]) | ((uint(h) << 8u) & 0x700u)]);
    const uchar4 g2 = as_type<uchar4>(grid[uint(qs[1]) | ((uint(h) << 4u) & 0x700u)]);

    const float s = dot(y0, float4(g1 & 0x0Fu)) + dot(y1, float4(g1 >> 4u))
                  + dot(y2, float4(g2 & 0x0Fu)) + dot(y3, float4(g2 >> 4u));
    const float delta = sumy.x * ((h & 0x08u) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA))
                      + sumy.y * ((h & 0x80u) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA));
    const float ls = float(2u * ((sc[ib32 >> 1u] >> (6u * (ib32 & 1u) + 3u * half16)) & 7u) + 1u);
    return float(scale.f16) * ls * (s + delta);
}

static inline device const uchar * dinf_select_w12(
        uint idx,
        device const uchar * w0, device const uchar * w1,
        device const uchar * w2, device const uchar * w3,
        device const uchar * w4, device const uchar * w5,
        device const uchar * w6, device const uchar * w7,
        device const uchar * w8, device const uchar * w9,
        device const uchar * w10, device const uchar * w11) {
    switch (idx) {
        case 1u:  return w1;
        case 2u:  return w2;
        case 3u:  return w3;
        case 4u:  return w4;
        case 5u:  return w5;
        case 6u:  return w6;
        case 7u:  return w7;
        case 8u:  return w8;
        case 9u:  return w9;
        case 10u: return w10;
        case 11u: return w11;
        default:  return w0;
    }
}

static inline device const uchar * dinf_select_w6(
        uint idx,
        device const uchar * w0, device const uchar * w1,
        device const uchar * w2, device const uchar * w3,
        device const uchar * w4, device const uchar * w5) {
    switch (idx) {
        case 1u: return w1;
        case 2u: return w2;
        case 3u: return w3;
        case 4u: return w4;
        case 5u: return w5;
        default: return w0;
    }
}

// KIND: 1 = IQ2_XXS, 2 = IQ2_XS, 4 = Q2_K. NSG = 4 (128 threads/TG), N_DST = 2 (8 rows/TG).
// Zero threadgroup memory and zero barriers: constant-space LUTs hit constant L1 cache.
template <uint KIND>
kernel void dinf_v41_experts_gate_up_swiglu(
        device const uchar * w0 [[buffer(0)]],
        device const uchar * w1 [[buffer(1)]],
        device const uchar * w2 [[buffer(2)]],
        device const uchar * w3 [[buffer(3)]],
        device const uchar * w4 [[buffer(4)]],
        device const uchar * w5 [[buffer(5)]],
        device const uchar * w6 [[buffer(6)]],
        device const uchar * w7 [[buffer(7)]],
        device const uchar * w8 [[buffer(8)]],
        device const uchar * w9 [[buffer(9)]],
        device const uchar * w10 [[buffer(10)]],
        device const uchar * w11 [[buffer(11)]],
        device const float * input [[buffer(12)]],
        device float * output [[buffer(13)]],
        constant uint4 & geom [[buffer(14)]],   // (k_dim, out_dim, row_bytes, count)
        constant float4 & bounds [[buffer(15)]], // (-inf, 10, -10, 10)
        uint2 group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint k_dim = geom.x;
    const uint out_dim = geom.y;
    const uint row_bytes = geom.z;
    const uint count = geom.w;
    const uint slot = group.y;
    if (KIND == 4u) {
        // Zero-barrier NSG = 4 (128 threads/TG), N_DST = 1 (4 rows/TG -> 3456 TGs):
        // shares yb activation loads + sumy across gate & up via dinf_v41_q2k_hq32_dot_pair_f32
        // with minimal register pressure for peak occupancy and exact FP32 accumulation.
        const uint row = group.x * 4u + uint(sg);
        if (slot >= count || row >= out_dim) {
            return;
        }
        device const uchar * wg = dinf_select_w12(
            2u * slot, w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11);
        device const uchar * wu = dinf_select_w12(
            2u * slot + 1u, w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11);
        device const block_q2_K * g_row =
            (device const block_q2_K *)(wg + size_t(row) * row_bytes);
        device const block_q2_K * u_row =
            (device const block_q2_K *)(wu + size_t(row) * row_bytes);

        const uint nhq = k_dim / 32u;
        const uint iq = uint(lane) & 7u;
        const uint half128 = iq >> 2u;
        const uint is_odd16 = (iq >> 1u) & 1u;
        const uint lo_hi8 = iq & 1u;
        const uint q_off = iq << 3u;
        const uint y_sub = half128 * 128u + is_odd16 * 16u + lo_hi8 * 8u;

        float2 acc = float2(0.0f);
        for (uint ihq = uint(lane); ihq < nhq; ihq += 32u) {
            const uint ibl = ihq >> 3u;
            acc += dinf_v41_q2k_hq32_dot_pair_f32(
                g_row + ibl, u_row + ibl, half128, is_odd16, q_off,
                input + size_t(ibl) * 256u + y_sub);
        }
        const float sg0 = simd_sum(acc.x);
        const float su0 = simd_sum(acc.y);
        if (lane == 0u) {
            const float gc0 = min(max(sg0, bounds.x), bounds.y);
            const float uc0 = min(max(su0, bounds.z), bounds.w);
            output[size_t(slot) * out_dim + row] = (gc0 / (1.0f + exp(-gc0))) * uc0;
        }
        return;
    }
    const uint first_row = (group.x * 4u + uint(sg)) * 2u;
    if (slot >= count || first_row >= out_dim) {
        return;
    }
    const bool has_row1 = (first_row + 1u) < out_dim;
    device const uchar * wg = dinf_select_w12(
        2u * slot, w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11);
    device const uchar * wu = dinf_select_w12(
        2u * slot + 1u, w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11);

    float sg0 = 0.0f, sg1 = 0.0f;
    float su0 = 0.0f, su1 = 0.0f;

    device const uchar * g0_row = wg + size_t(first_row) * row_bytes;
    device const uchar * g1_row = has_row1 ? (wg + size_t(first_row + 1u) * row_bytes) : g0_row;
    device const uchar * u0_row = wu + size_t(first_row) * row_bytes;
    device const uchar * u1_row = has_row1 ? (wu + size_t(first_row + 1u) * row_bytes) : u0_row;

    {
        const uint nb16 = k_dim / 16u;
        for (uint ib16 = uint(lane); ib16 < nb16; ib16 += 32u) {
            device const float * yp = input + size_t(ib16) * 16u;
            const float4 y0 = float4(yp[0],  yp[1],  yp[2],  yp[3]);
            const float4 y1 = float4(yp[4],  yp[5],  yp[6],  yp[7]);
            const float4 y2 = float4(yp[8],  yp[9],  yp[10], yp[11]);
            const float4 y3 = float4(yp[12], yp[13], yp[14], yp[15]);
            const uint ibl = ib16 >> 4u;
            const uint il = ib16 & 15u;

            if (KIND == 1u) {
                sg0 += dinf_v41_iq2xxs_sub16_dot(((device const block_iq2_xxs *)g0_row) + ibl, il, y0, y1, y2, y3);
                su0 += dinf_v41_iq2xxs_sub16_dot(((device const block_iq2_xxs *)u0_row) + ibl, il, y0, y1, y2, y3);
                if (has_row1) {
                    sg1 += dinf_v41_iq2xxs_sub16_dot(((device const block_iq2_xxs *)g1_row) + ibl, il, y0, y1, y2, y3);
                    su1 += dinf_v41_iq2xxs_sub16_dot(((device const block_iq2_xxs *)u1_row) + ibl, il, y0, y1, y2, y3);
                }
            } else {
                sg0 += dinf_v41_iq2xs_sub16_dot(((device const block_iq2_xs *)g0_row) + ibl, il, y0, y1, y2, y3);
                su0 += dinf_v41_iq2xs_sub16_dot(((device const block_iq2_xs *)u0_row) + ibl, il, y0, y1, y2, y3);
                if (has_row1) {
                    sg1 += dinf_v41_iq2xs_sub16_dot(((device const block_iq2_xs *)g1_row) + ibl, il, y0, y1, y2, y3);
                    su1 += dinf_v41_iq2xs_sub16_dot(((device const block_iq2_xs *)u1_row) + ibl, il, y0, y1, y2, y3);
                }
            }
        }
    }

    const float post_scale = 0.25f;
    sg0 = simd_sum(sg0) * post_scale;
    su0 = simd_sum(su0) * post_scale;
    if (has_row1) {
        sg1 = simd_sum(sg1) * post_scale;
        su1 = simd_sum(su1) * post_scale;
    }
    if (lane == 0u) {
        device float * dst = output + size_t(slot) * out_dim + first_row;
        const float gc0 = min(max(sg0, bounds.x), bounds.y);
        const float uc0 = min(max(su0, bounds.z), bounds.w);
        dst[0] = (gc0 / (1.0f + exp(-gc0))) * uc0;
        if (has_row1) {
            const float gc1 = min(max(sg1, bounds.x), bounds.y);
            const float uc1 = min(max(su1, bounds.z), bounds.w);
            dst[1] = (gc1 / (1.0f + exp(-gc1))) * uc1;
        }
    }
}

// KIND: 0 = IQ1_M, 3 = IQ1_S. Stages the 8 KiB iq1s_grid_gpu LUT in threadgroup SRAM.
template <uint KIND>
kernel void dinf_v41_experts_gate_up_swiglu_iq1(
        device const uchar * w0 [[buffer(0)]],
        device const uchar * w1 [[buffer(1)]],
        device const uchar * w2 [[buffer(2)]],
        device const uchar * w3 [[buffer(3)]],
        device const uchar * w4 [[buffer(4)]],
        device const uchar * w5 [[buffer(5)]],
        device const uchar * w6 [[buffer(6)]],
        device const uchar * w7 [[buffer(7)]],
        device const uchar * w8 [[buffer(8)]],
        device const uchar * w9 [[buffer(9)]],
        device const uchar * w10 [[buffer(10)]],
        device const uchar * w11 [[buffer(11)]],
        device const float * input [[buffer(12)]],
        device float * output [[buffer(13)]],
        constant uint4 & geom [[buffer(14)]],   // (k_dim, out_dim, row_bytes, count)
        constant float4 & bounds [[buffer(15)]], // (-inf, 10, -10, 10)
        uint2 group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint k_dim = geom.x;
    const uint out_dim = geom.y;
    const uint row_bytes = geom.z;
    const uint count = geom.w;
    const uint slot = group.y;
    const uint first_row = (group.x * 4u + uint(sg)) * 2u;

    threadgroup uint32_t tg_grid[2048u];
    {
        const uint tid = uint(sg) * 32u + uint(lane);
        threadgroup uint4 * tg4 = (threadgroup uint4 *)tg_grid;
        constant uint4 * src4 = (constant uint4 *)iq1s_grid_gpu;
        #pragma unroll
        for (uint i = tid; i < 512u; i += 128u) {
            tg4[i] = src4[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (slot >= count || first_row >= out_dim) {
        return;
    }
    const bool has_row1 = (first_row + 1u) < out_dim;
    device const uchar * wg = dinf_select_w12(
        2u * slot, w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11);
    device const uchar * wu = dinf_select_w12(
        2u * slot + 1u, w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11);

    float sg0 = 0.0f, sg1 = 0.0f;
    float su0 = 0.0f, su1 = 0.0f;

    device const uchar * g0_row = wg + size_t(first_row) * row_bytes;
    device const uchar * g1_row = has_row1 ? (wg + size_t(first_row + 1u) * row_bytes) : g0_row;
    device const uchar * u0_row = wu + size_t(first_row) * row_bytes;
    device const uchar * u1_row = has_row1 ? (wu + size_t(first_row + 1u) * row_bytes) : u0_row;

    if (KIND == 3u) {
        const uint nb32 = k_dim / 32u;
        const float4 ones = float4(1.0f);
        for (uint ib = uint(lane); ib < nb32; ib += 32u) {
            device const float * yp = input + size_t(ib) * 32u;
            const float4 y0 = float4(yp[0],  yp[1],  yp[2],  yp[3]);
            const float4 y1 = float4(yp[4],  yp[5],  yp[6],  yp[7]);
            const float4 y2 = float4(yp[8],  yp[9],  yp[10], yp[11]);
            const float4 y3 = float4(yp[12], yp[13], yp[14], yp[15]);
            const float4 y4 = float4(yp[16], yp[17], yp[18], yp[19]);
            const float4 y5 = float4(yp[20], yp[21], yp[22], yp[23]);
            const float4 y6 = float4(yp[24], yp[25], yp[26], yp[27]);
            const float4 y7 = float4(yp[28], yp[29], yp[30], yp[31]);
            const float sumy32 = dot((y0 + y1) + (y2 + y3) + (y4 + y5) + (y6 + y7), ones);
            const uint ibl = ib >> 3u;
            const uint ib32 = ib & 7u;
            sg0 += dinf_v41_iq1s_sub32_dot_tg(((device const block_iq1_s *)g0_row) + ibl, ib32, tg_grid, y0, y1, y2, y3, y4, y5, y6, y7, sumy32);
            su0 += dinf_v41_iq1s_sub32_dot_tg(((device const block_iq1_s *)u0_row) + ibl, ib32, tg_grid, y0, y1, y2, y3, y4, y5, y6, y7, sumy32);
            if (has_row1) {
                sg1 += dinf_v41_iq1s_sub32_dot_tg(((device const block_iq1_s *)g1_row) + ibl, ib32, tg_grid, y0, y1, y2, y3, y4, y5, y6, y7, sumy32);
                su1 += dinf_v41_iq1s_sub32_dot_tg(((device const block_iq1_s *)u1_row) + ibl, ib32, tg_grid, y0, y1, y2, y3, y4, y5, y6, y7, sumy32);
            }
        }
    } else {
        const uint nb16 = k_dim / 16u;
        const float4 ones = float4(1.0f);
        for (uint ib16 = uint(lane); ib16 < nb16; ib16 += 32u) {
            device const float * yp = input + size_t(ib16) * 16u;
            const float4 y0 = float4(yp[0],  yp[1],  yp[2],  yp[3]);
            const float4 y1 = float4(yp[4],  yp[5],  yp[6],  yp[7]);
            const float4 y2 = float4(yp[8],  yp[9],  yp[10], yp[11]);
            const float4 y3 = float4(yp[12], yp[13], yp[14], yp[15]);
            const uint ibl = ib16 >> 4u;
            const uint il = ib16 & 15u;
            const float2 sumy = float2(dot(y0 + y1, ones), dot(y2 + y3, ones));
            sg0 += dinf_v41_iq1m_sub16_dot_tg(((device const block_iq1_m *)g0_row) + ibl, il, tg_grid, y0, y1, y2, y3, sumy);
            su0 += dinf_v41_iq1m_sub16_dot_tg(((device const block_iq1_m *)u0_row) + ibl, il, tg_grid, y0, y1, y2, y3, sumy);
            if (has_row1) {
                sg1 += dinf_v41_iq1m_sub16_dot_tg(((device const block_iq1_m *)g1_row) + ibl, il, tg_grid, y0, y1, y2, y3, sumy);
                su1 += dinf_v41_iq1m_sub16_dot_tg(((device const block_iq1_m *)u1_row) + ibl, il, tg_grid, y0, y1, y2, y3, sumy);
            }
        }
    }

    sg0 = simd_sum(sg0);
    su0 = simd_sum(su0);
    if (has_row1) {
        sg1 = simd_sum(sg1);
        su1 = simd_sum(su1);
    }
    if (lane == 0u) {
        device float * dst = output + size_t(slot) * out_dim + first_row;
        const float gc0 = min(max(sg0, bounds.x), bounds.y);
        const float uc0 = min(max(su0, bounds.z), bounds.w);
        dst[0] = (gc0 / (1.0f + exp(-gc0))) * uc0;
        if (has_row1) {
            const float gc1 = min(max(sg1, bounds.x), bounds.y);
            const float uc1 = min(max(su1, bounds.z), bounds.w);
            dst[1] = (gc1 / (1.0f + exp(-gc1))) * uc1;
        }
    }
}

typedef decltype(dinf_v41_experts_gate_up_swiglu<1u>) dinf_v41_exp_gu_fn;
typedef decltype(dinf_v41_experts_gate_up_swiglu_iq1<0u>) dinf_v41_exp_gu_iq1_fn;
template [[host_name("dinf_v41_experts_gu_swiglu_iq1m")]] kernel dinf_v41_exp_gu_iq1_fn
    dinf_v41_experts_gate_up_swiglu_iq1<0u>;
template [[host_name("dinf_v41_experts_gu_swiglu_iq2xxs")]] kernel dinf_v41_exp_gu_fn
    dinf_v41_experts_gate_up_swiglu<1u>;
template [[host_name("dinf_v41_experts_gu_swiglu_iq2xs")]] kernel dinf_v41_exp_gu_fn
    dinf_v41_experts_gate_up_swiglu<2u>;
template [[host_name("dinf_v41_experts_gu_swiglu_iq1s")]] kernel dinf_v41_exp_gu_iq1_fn
    dinf_v41_experts_gate_up_swiglu_iq1<3u>;
template [[host_name("dinf_v41_experts_gu_swiglu_q2k")]] kernel dinf_v41_exp_gu_fn
    dinf_v41_experts_gate_up_swiglu<4u>;

// NSG = 4 (128 threads/TG), N_DST = 4 (16 rows/TG). Zero SMEM, zero barriers.
template <uint KIND>
kernel void dinf_v41_experts_down(
        device const uchar * w0 [[buffer(0)]],
        device const uchar * w1 [[buffer(1)]],
        device const uchar * w2 [[buffer(2)]],
        device const uchar * w3 [[buffer(3)]],
        device const uchar * w4 [[buffer(4)]],
        device const uchar * w5 [[buffer(5)]],
        device const float * input [[buffer(6)]],
        device float * output [[buffer(7)]],
        constant uint4 & geom [[buffer(8)]], // (k_dim, out_dim, row_bytes, count)
        uint2 group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint k_dim = geom.x;
    const uint out_dim = geom.y;
    const uint row_bytes = geom.z;
    const uint count = geom.w;
    const uint slot = group.y;
    if (KIND == 4u) {
        // 8-lane-per-row FP32-exact Q2_K down:
        // NSG = 4 (128 threads/TG), 4 sub-groups/SG x 1 row = 16 rows/TG (1920 TGs).
        // All 4 sub-groups in a SIMD group broadcast the exact same y block from L1
        // with minimal registers and 100% lane efficiency for K=2304 (9 blocks).
        const uint sub_grp = uint(lane) >> 3u; // 0..3
        const uint iq = uint(lane) & 7u;       // 0..7
        const uint row = (group.x * 4u + uint(sg)) * 4u + sub_grp;
        if (slot >= count || row >= out_dim) {
            return;
        }
        device const uchar * wd = dinf_select_w6(slot, w0, w1, w2, w3, w4, w5);
        device const block_q2_K * wrow =
            (device const block_q2_K *)(wd + size_t(row) * row_bytes);
        const uint half128 = iq >> 2u;
        const uint is_odd16 = (iq >> 1u) & 1u;
        const uint lo_hi8 = iq & 1u;
        const uint q_off = iq << 3u;
        const uint y_sub = half128 * 128u + is_odd16 * 16u + lo_hi8 * 8u;
        device const float * inp = input + size_t(slot) * k_dim + y_sub;
        const uint nb = k_dim / 256u;
        float s0 = 0.0f;
        for (uint ibl = 0u; ibl < nb; ++ibl) {
            s0 += dinf_v41_q2k_hq32_dot_f32(
                wrow + ibl, half128, is_odd16, q_off, inp + size_t(ibl) * 256u);
        }
        s0 += simd_shuffle_xor(s0, 4u);
        s0 += simd_shuffle_xor(s0, 2u);
        s0 += simd_shuffle_xor(s0, 1u);
        if (iq == 0u) {
            output[size_t(slot) * out_dim + row] = s0;
        }
        return;
    }
    const uint first_row = (group.x * 4u + uint(sg)) * 4u;
    if (slot >= count || first_row >= out_dim) {
        return;
    }
    device const uchar * wd = dinf_select_w6(slot, w0, w1, w2, w3, w4, w5);
    device const float * inp = input + size_t(slot) * k_dim;
    const uint nb16 = k_dim / 16u;

    const bool v1 = (first_row + 1u) < out_dim;
    const bool v2 = (first_row + 2u) < out_dim;
    const bool v3 = (first_row + 3u) < out_dim;
    device const uchar * r0 = wd + size_t(first_row) * row_bytes;
    device const uchar * r1 = v1 ? (wd + size_t(first_row + 1u) * row_bytes) : r0;
    device const uchar * r2 = v2 ? (wd + size_t(first_row + 2u) * row_bytes) : r0;
    device const uchar * r3 = v3 ? (wd + size_t(first_row + 3u) * row_bytes) : r0;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

    for (uint ib16 = uint(lane); ib16 < nb16; ib16 += 32u) {
            device const float * yp = inp + size_t(ib16) * 16u;
            const float4 y0 = float4(yp[0],  yp[1],  yp[2],  yp[3]);
            const float4 y1 = float4(yp[4],  yp[5],  yp[6],  yp[7]);
            const float4 y2 = float4(yp[8],  yp[9],  yp[10], yp[11]);
            const float4 y3 = float4(yp[12], yp[13], yp[14], yp[15]);
            const uint ibl = ib16 >> 4u;
            const uint il = ib16 & 15u;

            if (KIND == 0u) {
                const float4 ones = float4(1.0f);
                const float2 sumy = float2(dot(y0 + y1, ones), dot(y2 + y3, ones));
                s0 += dinf_v41_iq1m_sub16_dot(((device const block_iq1_m *)r0) + ibl, il, y0, y1, y2, y3, sumy);
                if (v1) s1 += dinf_v41_iq1m_sub16_dot(((device const block_iq1_m *)r1) + ibl, il, y0, y1, y2, y3, sumy);
                if (v2) s2 += dinf_v41_iq1m_sub16_dot(((device const block_iq1_m *)r2) + ibl, il, y0, y1, y2, y3, sumy);
                if (v3) s3 += dinf_v41_iq1m_sub16_dot(((device const block_iq1_m *)r3) + ibl, il, y0, y1, y2, y3, sumy);
            } else if (KIND == 1u) {
                s0 += dinf_v41_iq2xxs_sub16_dot(((device const block_iq2_xxs *)r0) + ibl, il, y0, y1, y2, y3);
                if (v1) s1 += dinf_v41_iq2xxs_sub16_dot(((device const block_iq2_xxs *)r1) + ibl, il, y0, y1, y2, y3);
                if (v2) s2 += dinf_v41_iq2xxs_sub16_dot(((device const block_iq2_xxs *)r2) + ibl, il, y0, y1, y2, y3);
                if (v3) s3 += dinf_v41_iq2xxs_sub16_dot(((device const block_iq2_xxs *)r3) + ibl, il, y0, y1, y2, y3);
            } else if (KIND == 3u) {
                const float sumy16 = dot(y0 + y1 + y2 + y3, float4(1.0f));
                s0 += dinf_v41_iq1s_sub16_dot(((device const block_iq1_s *)r0) + ibl, il, y0, y1, y2, y3, sumy16);
                if (v1) s1 += dinf_v41_iq1s_sub16_dot(((device const block_iq1_s *)r1) + ibl, il, y0, y1, y2, y3, sumy16);
                if (v2) s2 += dinf_v41_iq1s_sub16_dot(((device const block_iq1_s *)r2) + ibl, il, y0, y1, y2, y3, sumy16);
                if (v3) s3 += dinf_v41_iq1s_sub16_dot(((device const block_iq1_s *)r3) + ibl, il, y0, y1, y2, y3, sumy16);
            } else {
                s0 += dinf_v41_iq2xs_sub16_dot(((device const block_iq2_xs *)r0) + ibl, il, y0, y1, y2, y3);
                if (v1) s1 += dinf_v41_iq2xs_sub16_dot(((device const block_iq2_xs *)r1) + ibl, il, y0, y1, y2, y3);
                if (v2) s2 += dinf_v41_iq2xs_sub16_dot(((device const block_iq2_xs *)r2) + ibl, il, y0, y1, y2, y3);
                if (v3) s3 += dinf_v41_iq2xs_sub16_dot(((device const block_iq2_xs *)r3) + ibl, il, y0, y1, y2, y3);
            }
    }

    const float post_scale = (KIND == 0u || KIND == 3u || KIND == 4u) ? 1.0f : 0.25f;
    s0 = simd_sum(s0) * post_scale;
    if (v1) s1 = simd_sum(s1) * post_scale;
    if (v2) s2 = simd_sum(s2) * post_scale;
    if (v3) s3 = simd_sum(s3) * post_scale;
    if (lane == 0u) {
        device float * dst = output + size_t(slot) * out_dim + first_row;
        dst[0] = s0;
        if (v1) dst[1] = s1;
        if (v2) dst[2] = s2;
        if (v3) dst[3] = s3;
    }
}

typedef decltype(dinf_v41_experts_down<0u>) dinf_v41_exp_down_fn;
template [[host_name("dinf_v41_experts_down_iq1m")]] kernel dinf_v41_exp_down_fn
    dinf_v41_experts_down<0u>;
template [[host_name("dinf_v41_experts_down_iq2xxs")]] kernel dinf_v41_exp_down_fn
    dinf_v41_experts_down<1u>;
template [[host_name("dinf_v41_experts_down_iq2xs")]] kernel dinf_v41_exp_down_fn
    dinf_v41_experts_down<2u>;
template [[host_name("dinf_v41_experts_down_iq1s")]] kernel dinf_v41_exp_down_fn
    dinf_v41_experts_down<3u>;
template [[host_name("dinf_v41_experts_down_q2k")]] kernel dinf_v41_exp_down_fn
    dinf_v41_experts_down<4u>;

// Fast vectorized weighted reduction of [count, out_dim] expert down rows + shared + BF16.
// For out_dim = 5120, launches 80 TGs x 32 threads (float2 per thread = 2.0 TGs/core).
kernel void dinf_v41_reduce_down_add_bf16(
        device const float * downs [[buffer(0)]],
        device const float * shared [[buffer(1)]],
        device float * output [[buffer(2)]],
        constant uint2 & geom [[buffer(3)]],  // (out_dim, count)
        constant float4 & rw0 [[buffer(4)]],
        constant float4 & rw1 [[buffer(5)]],
        uint gid [[thread_position_in_grid]]) {
    const uint out_dim = geom.x;
    const uint count = geom.y;
    const float rws[6] = { rw0.x, rw0.y, rw0.z, rw0.w, rw1.x, rw1.y };
    if ((out_dim & 1u) == 0u) {
        const uint col = gid << 1u;
        if (col >= out_dim) {
            return;
        }
        float2 sum = float2(0.0f);
        for (uint s = 0u; s < count; ++s) {
            const float2 v = *(device const float2 *)(downs + size_t(s) * out_dim + col);
            sum = fma(float2(rws[s]), v, sum);
        }
        const float2 sh = *(device const float2 *)(shared + col);
        const float2 tot = sum + sh;
        *(device float2 *)(output + col) = float2(dinf_v41_bf16(tot.x), dinf_v41_bf16(tot.y));
        return;
    }
    if (gid >= out_dim) {
        return;
    }
    float sum = 0.0f;
    for (uint s = 0u; s < count; ++s) {
        sum = fma(rws[s], downs[size_t(s) * out_dim + gid], sum);
    }
    output[gid] = dinf_v41_bf16(sum + shared[gid]);
}

// Fused routed-expert down + ordered weighted accumulate across slots + shared add + BF16.
// Eliminates the [count, out_dim] intermediate buffer and ordered_rows_add_bf16 dispatch,
// and amortizes the 8 KiB iq1s_grid_gpu threadgroup SRAM load across all 6 experts.
template <uint KIND>
kernel void dinf_v41_experts_down_add_bf16(
        device const uchar * w0 [[buffer(0)]],
        device const uchar * w1 [[buffer(1)]],
        device const uchar * w2 [[buffer(2)]],
        device const uchar * w3 [[buffer(3)]],
        device const uchar * w4 [[buffer(4)]],
        device const uchar * w5 [[buffer(5)]],
        device const float * input [[buffer(6)]],
        device const float * shared [[buffer(7)]],
        device float * output [[buffer(8)]],
        constant uint4 & geom [[buffer(9)]],      // (k_dim, out_dim, row_bytes, count)
        constant float4 & rw0 [[buffer(10)]],     // route weights [0..3]
        constant float4 & rw1 [[buffer(11)]],     // route weights [4..5, 0, 0]
        uint group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint k_dim = geom.x;
    const uint out_dim = geom.y;
    const uint row_bytes = geom.z;
    const uint count = geom.w;
    if (KIND == 4u) {
        // Fused zero-barrier 8-lane-per-row FP32-exact Q2_K down + weighted reduce + shared + BF16.
        // NSG = 2 (64 threads/TG), 4 sub-groups/SG x 1 row = 8 rows/TG (640 TGs for out_dim=5120 -> 16 TGs/core).
        // Zero scratch buffer allocation and single dispatch.
        const uint sub_grp = uint(lane) >> 3u; // 0..3
        const uint iq = uint(lane) & 7u;       // 0..7
        const uint row = (group * 2u + uint(sg)) * 4u + sub_grp;
        if (row >= out_dim) {
            return;
        }
        const uint half128 = iq >> 2u;
        const uint is_odd16 = (iq >> 1u) & 1u;
        const uint lo_hi8 = iq & 1u;
        const uint q_off = iq << 3u;
        const uint y_sub = half128 * 128u + is_odd16 * 16u + lo_hi8 * 8u;
        const uint nb = k_dim / 256u;
        const float rws[6] = { rw0.x, rw0.y, rw0.z, rw0.w, rw1.x, rw1.y };
        const size_t row_off = size_t(row) * row_bytes;
        float acc = 0.0f;
        for (uint slot = 0u; slot < count; ++slot) {
            device const uchar * wd = dinf_select_w6(slot, w0, w1, w2, w3, w4, w5);
            device const block_q2_K * wrow = (device const block_q2_K *)(wd + row_off);
            device const float * inp = input + size_t(slot) * k_dim + y_sub;
            float s0 = 0.0f;
            for (uint ibl = 0u; ibl < nb; ++ibl) {
                s0 += dinf_v41_q2k_hq32_dot_f32(
                    wrow + ibl, half128, is_odd16, q_off, inp + size_t(ibl) * 256u);
            }
            acc = fma(rws[slot], s0, acc);
        }
        acc += simd_shuffle_xor(acc, 4u);
        acc += simd_shuffle_xor(acc, 2u);
        acc += simd_shuffle_xor(acc, 1u);
        if (iq == 0u) {
            output[row] = dinf_v41_bf16(acc + shared[row]);
        }
        return;
    }
    const uint first_row = (group * 4u + uint(sg)) * 2u;

    threadgroup uint32_t tg_grid[(KIND == 0u || KIND == 3u) ? 2048u : 1u];
    if (KIND == 0u || KIND == 3u) {
        const uint tid = uint(sg) * 32u + uint(lane);
        threadgroup uint4 * tg4 = (threadgroup uint4 *)tg_grid;
        constant uint4 * src4 = (constant uint4 *)iq1s_grid_gpu;
        #pragma unroll
        for (uint i = tid; i < 512u; i += 128u) {
            tg4[i] = src4[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (first_row >= out_dim) {
        return;
    }
    const bool has_row1 = (first_row + 1u) < out_dim;
    const uint nb16 = k_dim / 16u;
    const float post_scale = (KIND == 0u || KIND == 3u || KIND == 4u) ? 1.0f : 0.25f;
    const float rws[6] = { rw0.x, rw0.y, rw0.z, rw0.w, rw1.x, rw1.y };

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint slot = 0u; slot < count; ++slot) {
            device const uchar * wd = dinf_select_w6(slot, w0, w1, w2, w3, w4, w5);
            device const float * inp = input + size_t(slot) * k_dim;
            device const uchar * r0 = wd + size_t(first_row) * row_bytes;
            device const uchar * r1 = has_row1 ? (wd + size_t(first_row + 1u) * row_bytes) : r0;
            float s0 = 0.0f, s1 = 0.0f;
            for (uint ib16 = uint(lane); ib16 < nb16; ib16 += 32u) {
                device const float * yp = inp + size_t(ib16) * 16u;
                const float4 y0 = float4(yp[0],  yp[1],  yp[2],  yp[3]);
                const float4 y1 = float4(yp[4],  yp[5],  yp[6],  yp[7]);
                const float4 y2 = float4(yp[8],  yp[9],  yp[10], yp[11]);
                const float4 y3 = float4(yp[12], yp[13], yp[14], yp[15]);
                const uint ibl = ib16 >> 4u;
                const uint il = ib16 & 15u;
                if (KIND == 0u) {
                    const float4 ones = float4(1.0f);
                    const float2 sumy = float2(dot(y0 + y1, ones), dot(y2 + y3, ones));
                    s0 += dinf_v41_iq1m_sub16_dot_tg(((device const block_iq1_m *)r0) + ibl, il, tg_grid, y0, y1, y2, y3, sumy);
                    if (has_row1) s1 += dinf_v41_iq1m_sub16_dot_tg(((device const block_iq1_m *)r1) + ibl, il, tg_grid, y0, y1, y2, y3, sumy);
                } else if (KIND == 1u) {
                    s0 += dinf_v41_iq2xxs_sub16_dot(((device const block_iq2_xxs *)r0) + ibl, il, y0, y1, y2, y3);
                    if (has_row1) s1 += dinf_v41_iq2xxs_sub16_dot(((device const block_iq2_xxs *)r1) + ibl, il, y0, y1, y2, y3);
                } else if (KIND == 3u) {
                    const float sumy16 = dot((y0 + y1) + (y2 + y3), float4(1.0f));
                    s0 += dinf_v41_iq1s_sub16_dot_tg(((device const block_iq1_s *)r0) + ibl, il, tg_grid, y0, y1, y2, y3, sumy16);
                    if (has_row1) s1 += dinf_v41_iq1s_sub16_dot_tg(((device const block_iq1_s *)r1) + ibl, il, tg_grid, y0, y1, y2, y3, sumy16);
                } else {
                    s0 += dinf_v41_iq2xs_sub16_dot(((device const block_iq2_xs *)r0) + ibl, il, y0, y1, y2, y3);
                    if (has_row1) s1 += dinf_v41_iq2xs_sub16_dot(((device const block_iq2_xs *)r1) + ibl, il, y0, y1, y2, y3);
                }
            }
            s0 = simd_sum(s0) * post_scale;
            if (has_row1) s1 = simd_sum(s1) * post_scale;
            if (lane == 0u) {
                const float w = rws[slot];
                acc0 = acc0 + (s0 * w);
                if (has_row1) acc1 = acc1 + (s1 * w);
            }
        }

    if (lane == 0u) {
        output[first_row] = dinf_v41_bf16(acc0 + shared[first_row]);
        if (has_row1) {
            output[first_row + 1u] = dinf_v41_bf16(acc1 + shared[first_row + 1u]);
        }
    }
}

typedef decltype(dinf_v41_experts_down_add_bf16<0u>) dinf_v41_exp_down_add_fn;
template [[host_name("dinf_v41_experts_down_add_bf16_iq1m")]] kernel dinf_v41_exp_down_add_fn
    dinf_v41_experts_down_add_bf16<0u>;
template [[host_name("dinf_v41_experts_down_add_bf16_iq2xxs")]] kernel dinf_v41_exp_down_add_fn
    dinf_v41_experts_down_add_bf16<1u>;
template [[host_name("dinf_v41_experts_down_add_bf16_iq2xs")]] kernel dinf_v41_exp_down_add_fn
    dinf_v41_experts_down_add_bf16<2u>;
template [[host_name("dinf_v41_experts_down_add_bf16_iq1s")]] kernel dinf_v41_exp_down_add_fn
    dinf_v41_experts_down_add_bf16<3u>;
template [[host_name("dinf_v41_experts_down_add_bf16_q2k")]] kernel dinf_v41_exp_down_add_fn
    dinf_v41_experts_down_add_bf16<4u>;

// Fused paired Q8_0 decode matvec with BF16 output rounding.
// Computes [bf16(x @ w0^T), bf16(x @ w1^T)] into one contiguous [T, out0 + out1]
// buffer with zero threadgroup memory and zero barriers (NSG=2, N_DST=2).
kernel void dinf_v41_q8_pair_bf16(
        device const uchar * w0 [[buffer(0)]],
        device const uchar * w1 [[buffer(1)]],
        device const float * input [[buffer(2)]],
        device float * output [[buffer(3)]],
        constant uint * meta [[buffer(4)]],
        uint2 group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint k_dim = meta[0];
    const uint out0 = meta[1];
    const uint out1 = meta[2];
    const uint row_bytes = meta[3];
    const uint groups0 = meta[4];
    const uint total_rows = meta[5];

    const uint token = group.y;
    const bool is_second = group.x >= groups0;
    const uint local_group = is_second ? (group.x - groups0) : group.x;
    const uint local_row0 = (local_group * 2u + uint(sg)) * 2u;
    const uint mat_out = is_second ? out1 : out0;
    if (token >= total_rows || local_row0 >= mat_out) {
        return;
    }
    const bool has_row1 = (local_row0 + 1u) < mat_out;

    device const uchar * wb = is_second ? w1 : w0;
    device const block_q8_0 * x0 =
        (device const block_q8_0 *)(wb + size_t(local_row0) * row_bytes);
    device const block_q8_0 * x1 =
        has_row1 ? (device const block_q8_0 *)(wb + size_t(local_row0 + 1u) * row_bytes) : x0;

    const uint ix = uint(lane) >> 2u;
    const uint il = uint(lane) & 3u;
    const uint nb = k_dim / 32u;
    device const float * inp = input + size_t(token) * k_dim;

    float sum0 = 0.0f, sum1 = 0.0f;
    for (uint ib = ix; ib < nb; ib += 8u) {
        device const float * yp = inp + size_t(ib) * 32u + il * 8u;
        const float4 y0 = *(device const float4 *)(yp);
        const float4 y1 = *(device const float4 *)(yp + 4);

        const ushort4 q0 = *(device const packed_ushort4 *)(x0[ib].qs + il * 8u);
        sum0 += (dot(y0, float4(as_type<char4>(q0.xy))) +
                 dot(y1, float4(as_type<char4>(q0.zw)))) * float(x0[ib].d);
        if (has_row1) {
            const ushort4 q1 = *(device const packed_ushort4 *)(x1[ib].qs + il * 8u);
            sum1 += (dot(y0, float4(as_type<char4>(q1.xy))) +
                     dot(y1, float4(as_type<char4>(q1.zw)))) * float(x1[ib].d);
        }
    }

    sum0 = simd_sum(sum0);
    if (has_row1) sum1 = simd_sum(sum1);
    if (lane == 0u) {
        const uint out_col = (is_second ? out0 : 0u) + local_row0;
        device float * dst = output + size_t(token) * (out0 + out1) + out_col;
        dst[0] = dinf_v41_bf16(sum0);
        if (has_row1) dst[1] = dinf_v41_bf16(sum1);
    }
}

// -----------------------------------------------------------------------------
// Weight-reusing few-token (2 <= T <= 8) decode batch kernels.
// Templated on N_TOK in {2, 4, 8} with compile-time unrolled token loops so
// accumulators stay 100% in registers (zero stack spills). Each quantized
// weight block is read and dequantized once across all T tokens.
// -----------------------------------------------------------------------------

template <uint N_TOK>
kernel void dinf_v41_q8_pair_batch_bf16(
        device const uchar * w0 [[buffer(0)]],
        device const uchar * w1 [[buffer(1)]],
        device const float * input [[buffer(2)]],
        device float * output [[buffer(3)]],
        constant uint * meta [[buffer(4)]],
        uint group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint k_dim = meta[0];
    const uint out0 = meta[1];
    const uint out1 = meta[2];
    const uint row_bytes = meta[3];
    const uint groups0 = meta[4];
    const uint total_rows = meta[5];

    const bool is_second = group >= groups0;
    const uint local_group = is_second ? (group - groups0) : group;
    const uint local_row = local_group * 2u + uint(sg);
    const uint mat_out = is_second ? out1 : out0;
    if (local_row >= mat_out) {
        return;
    }

    device const uchar * wb = is_second ? w1 : w0;
    device const block_q8_0 * xr =
        (device const block_q8_0 *)(wb + size_t(local_row) * row_bytes);

    const uint ix = uint(lane) >> 2u;
    const uint il = uint(lane) & 3u;
    const uint nb = k_dim / 32u;

    float sum[N_TOK];
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        sum[t] = 0.0f;
    }

    for (uint ib = ix; ib < nb; ib += 8u) {
        device const int8_t * qs = xr[ib].qs + il * 8u;
        const float d = float(xr[ib].d);
        const ushort4 qv = *(device const packed_ushort4 *)(qs);
        const float4 fw0 = float4(as_type<char4>(qv.xy)) * d;
        const float4 fw1 = float4(as_type<char4>(qv.zw)) * d;
        const size_t base_col = size_t(ib) * 32u + il * 8u;
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            const uint tt = min(t, total_rows - 1u);
            device const float * yp = input + size_t(tt) * k_dim + base_col;
            const float4 y0 = float4(yp[0], yp[1], yp[2], yp[3]);
            const float4 y1 = float4(yp[4], yp[5], yp[6], yp[7]);
            sum[t] += dot(y0, fw0) + dot(y1, fw1);
        }
    }

    const uint out_col = (is_second ? out0 : 0u) + local_row;
    const uint stride = out0 + out1;
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        const float v = simd_sum(sum[t]);
        if (lane == 0u && t < total_rows) {
            output[size_t(t) * stride + out_col] = dinf_v41_bf16(v);
        }
    }
}

typedef decltype(dinf_v41_q8_pair_batch_bf16<2u>) dinf_v41_q8_pair_batch_fn;
template [[host_name("dinf_v41_q8_pair_batch2_bf16")]] kernel dinf_v41_q8_pair_batch_fn
    dinf_v41_q8_pair_batch_bf16<2u>;
template [[host_name("dinf_v41_q8_pair_batch4_bf16")]] kernel dinf_v41_q8_pair_batch_fn
    dinf_v41_q8_pair_batch_bf16<4u>;
template [[host_name("dinf_v41_q8_pair_batch8_bf16")]] kernel dinf_v41_q8_pair_batch_fn
    dinf_v41_q8_pair_batch_bf16<8u>;

static inline void dinf_v41_q5k_decode_b2(
        device const block_q5_K * xb,
        uint q_offset,
        uint l0,
        uint iq,
        uint8_t hm1,
        uint8_t hm2,
        uint8_t hm3,
        uint8_t hm4,
        thread float4 & w1a,
        thread float4 & w1b,
        thread float4 & w2a,
        thread float4 & w2b,
        thread float4 & dm) {
    device const uint8_t * q1 = xb->qs + q_offset;
    device const uint8_t * q2 = q1 + 64;
    device const uint8_t * qh = xb->qh + l0;
    device const uint16_t * sc = (device const uint16_t *)xb->scales + iq;

    const uint16_t s01 = sc[0] & 0x3f3fu;
    const uint16_t m01 = sc[2] & 0x3f3fu;
    const uint16_t s45 = (sc[4] & 0x0f0fu) | ((sc[0] & 0xc0c0u) >> 2);
    const uint16_t m45 = ((sc[4] >> 4) & 0x0f0fu) | ((sc[2] & 0xc0c0u) >> 2);

    const uchar4 q1_0 = *(device const packed_uchar4 *)(q1);
    const uchar4 q2_0 = *(device const packed_uchar4 *)(q2);
    const uchar4 qh_0 = *(device const packed_uchar4 *)(qh);

    const uchar4 v1a = (q1_0 & 0x0Fu) | select(uchar4(0), uchar4(16), (qh_0 & hm1) != uchar4(0));
    const uchar4 v1b = (q1_0 >> 4u)   | select(uchar4(0), uchar4(16), (qh_0 & hm2) != uchar4(0));
    const uchar4 v2a = (q2_0 & 0x0Fu) | select(uchar4(0), uchar4(16), (qh_0 & hm3) != uchar4(0));
    const uchar4 v2b = (q2_0 >> 4u)   | select(uchar4(0), uchar4(16), (qh_0 & hm4) != uchar4(0));

    const float dall = float(xb->d);
    const float dmin = float(xb->dmin);
    w1a = float4(v1a) * (dall * float(s01 & 0xffu));
    w1b = float4(v1b) * (dall * float(s01 >> 8u));
    w2a = float4(v2a) * (dall * float(s45 & 0xffu));
    w2b = float4(v2b) * (dall * float(s45 >> 8u));
    dm = float4(
        dmin * float(m01 & 0xffu),
        dmin * float(m01 >> 8u),
        dmin * float(m45 & 0xffu),
        dmin * float(m45 >> 8u));
}

template <bool ROUND_BF16, uint N_TOK>
kernel void dinf_v41_q5k_mv_batch(
        device const uchar * weights [[buffer(0)]],
        device const float * input [[buffer(1)]],
        device float * output [[buffer(2)]],
        constant uint & k_dim [[buffer(3)]],
        constant uint & out_dim [[buffer(4)]],
        constant uint & total_rows [[buffer(5)]],
        constant uint & weight_row_bytes [[buffer(6)]],
        uint group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = group * 2u + uint(sg);
    if (row >= out_dim) {
        return;
    }
    const uint nb = k_dim / 256u;

    const uint tid = uint(lane) >> 1u;
    const uint ix  = uint(lane) & 1u;
    const uint iq  = tid >> 3u;
    const uint ir  = tid & 7u;
    const uint l0  = 4u * ir;
    const uint q_offset = 32u * iq + l0;
    const uint y_offset = 64u * iq + l0;
    const uint8_t hm1 = 1u << (2u * iq);
    const uint8_t hm2 = hm1 << 1u;
    const uint8_t hm3 = hm1 << 4u;
    const uint8_t hm4 = hm2 << 4u;

    device const block_q5_K * xr =
        (device const block_q5_K *)(weights + size_t(row) * weight_row_bytes);
    const float4 ones = float4(1.0f);
    float sum[N_TOK];
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        sum[t] = 0.0f;
    }

    for (uint i = ix; i < nb; i += 2u) {
        float4 w1a, w1b, w2a, w2b, dm;
        dinf_v41_q5k_decode_b2(
            xr + i, q_offset, l0, iq, hm1, hm2, hm3, hm4, w1a, w1b, w2a, w2b, dm);
        const size_t col_off = size_t(i) * 256u + y_offset;
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            const uint tt = min(t, total_rows - 1u);
            device const float * y1 = input + size_t(tt) * k_dim + col_off;
            device const float * y2 = y1 + 128u;
            const float4 y1a = float4(y1[0],  y1[1],  y1[2],  y1[3]);
            const float4 y1b = float4(y1[32], y1[33], y1[34], y1[35]);
            const float4 y2a = float4(y2[0],  y2[1],  y2[2],  y2[3]);
            const float4 y2b = float4(y2[32], y2[33], y2[34], y2[35]);
            const float4 sumy = float4(
                dot(y1a, ones), dot(y1b, ones), dot(y2a, ones), dot(y2b, ones));
            sum[t] += dot(y1a, w1a) + dot(y1b, w1b) + dot(y2a, w2a) + dot(y2b, w2b) - dot(dm, sumy);
        }
    }

    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        const float v = simd_sum(sum[t]);
        if (lane == 0u && t < total_rows) {
            output[size_t(t) * out_dim + row] = ROUND_BF16 ? dinf_v41_bf16(v) : v;
        }
    }
}

typedef decltype(dinf_v41_q5k_mv_batch<false, 2u>) dinf_v41_q5k_mv_batch_fn;
template [[host_name("dinf_v41_q5k_mv_batch2")]] kernel dinf_v41_q5k_mv_batch_fn
    dinf_v41_q5k_mv_batch<false, 2u>;
template [[host_name("dinf_v41_q5k_mv_batch2_bf16")]] kernel dinf_v41_q5k_mv_batch_fn
    dinf_v41_q5k_mv_batch<true, 2u>;
template [[host_name("dinf_v41_q5k_mv_batch4")]] kernel dinf_v41_q5k_mv_batch_fn
    dinf_v41_q5k_mv_batch<false, 4u>;
template [[host_name("dinf_v41_q5k_mv_batch4_bf16")]] kernel dinf_v41_q5k_mv_batch_fn
    dinf_v41_q5k_mv_batch<true, 4u>;
template [[host_name("dinf_v41_q5k_mv_batch8")]] kernel dinf_v41_q5k_mv_batch_fn
    dinf_v41_q5k_mv_batch<false, 8u>;
template [[host_name("dinf_v41_q5k_mv_batch8_bf16")]] kernel dinf_v41_q5k_mv_batch_fn
    dinf_v41_q5k_mv_batch<true, 8u>;

// Weight-reusing batched grouped Q5_K matvec: input [T, groups, k_dim] -> output [T, out_dim] BF16.
template <uint N_TOK>
kernel void dinf_v41_q5k_grouped_mv_batch_bf16(
        device const uchar * weights [[buffer(0)]],
        device const float * input [[buffer(1)]],
        device float * output [[buffer(2)]],
        constant uint * meta [[buffer(3)]], // (k_dim, out_dim, rows_per_group, groups, total_rows, row_bytes)
        uint group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint k_dim = meta[0];
    const uint out_dim = meta[1];
    const uint rows_per_group = meta[2];
    const uint num_groups = meta[3];
    const uint total_rows = meta[4];
    const uint weight_row_bytes = meta[5];

    const uint row = group * 2u + uint(sg);
    if (row >= out_dim) {
        return;
    }
    const uint g = row / rows_per_group;
    const uint nb = k_dim / 256u;

    const uint tid = uint(lane) >> 1u;
    const uint ix  = uint(lane) & 1u;
    const uint iq  = tid >> 3u;
    const uint ir  = tid & 7u;
    const uint l0  = 4u * ir;
    const uint q_offset = 32u * iq + l0;
    const uint y_offset = 64u * iq + l0;
    const uint8_t hm1 = 1u << (2u * iq);
    const uint8_t hm2 = hm1 << 1u;
    const uint8_t hm3 = hm1 << 4u;
    const uint8_t hm4 = hm2 << 4u;

    device const block_q5_K * xr =
        (device const block_q5_K *)(weights + size_t(row) * weight_row_bytes);
    const size_t token_stride = size_t(num_groups) * k_dim;
    const size_t group_off = size_t(g) * k_dim;
    const float4 ones = float4(1.0f);
    float sum[N_TOK];
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        sum[t] = 0.0f;
    }

    for (uint i = ix; i < nb; i += 2u) {
        float4 w1a, w1b, w2a, w2b, dm;
        dinf_v41_q5k_decode_b2(
            xr + i, q_offset, l0, iq, hm1, hm2, hm3, hm4, w1a, w1b, w2a, w2b, dm);
        const size_t col_off = group_off + size_t(i) * 256u + y_offset;
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            const uint tt = min(t, total_rows - 1u);
            device const float * y1 = input + size_t(tt) * token_stride + col_off;
            device const float * y2 = y1 + 128u;
            const float4 y1a = float4(y1[0],  y1[1],  y1[2],  y1[3]);
            const float4 y1b = float4(y1[32], y1[33], y1[34], y1[35]);
            const float4 y2a = float4(y2[0],  y2[1],  y2[2],  y2[3]);
            const float4 y2b = float4(y2[32], y2[33], y2[34], y2[35]);
            const float4 sumy = float4(
                dot(y1a, ones), dot(y1b, ones), dot(y2a, ones), dot(y2b, ones));
            sum[t] += dot(y1a, w1a) + dot(y1b, w1b) + dot(y2a, w2a) + dot(y2b, w2b) - dot(dm, sumy);
        }
    }

    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        const float v = simd_sum(sum[t]);
        if (lane == 0u && t < total_rows) {
            output[size_t(t) * out_dim + row] = dinf_v41_bf16(v);
        }
    }
}

typedef decltype(dinf_v41_q5k_grouped_mv_batch_bf16<2u>) dinf_v41_q5k_grp_batch_fn;
template [[host_name("dinf_v41_q5k_grouped_mv_batch2_bf16")]] kernel dinf_v41_q5k_grp_batch_fn
    dinf_v41_q5k_grouped_mv_batch_bf16<2u>;
template [[host_name("dinf_v41_q5k_grouped_mv_batch4_bf16")]] kernel dinf_v41_q5k_grp_batch_fn
    dinf_v41_q5k_grouped_mv_batch_bf16<4u>;
template [[host_name("dinf_v41_q5k_grouped_mv_batch8_bf16")]] kernel dinf_v41_q5k_grp_batch_fn
    dinf_v41_q5k_grouped_mv_batch_bf16<8u>;

// Weight-reusing batched paired Q5_K gate + up + BF16 SwiGLU for 2 <= T <= 8.
template <uint N_TOK>
kernel void dinf_v41_q5k_pair_swiglu_batch_bf16(
        device const uchar * w_gate [[buffer(0)]],
        device const uchar * w_up [[buffer(1)]],
        device const float * input [[buffer(2)]],
        device float * output [[buffer(3)]],
        constant uint4 & geom [[buffer(4)]],    // (k_dim, out_dim, row_bytes, total_rows)
        constant float4 & bounds [[buffer(5)]], // (-inf, 10, -10, 10)
        uint group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint k_dim = geom.x;
    const uint out_dim = geom.y;
    const uint weight_row_bytes = geom.z;
    const uint total_rows = geom.w;
    const uint row = group * 2u + uint(sg);
    if (row >= out_dim) {
        return;
    }
    const uint nb = k_dim / 256u;

    const uint tid = uint(lane) >> 1u;
    const uint ix  = uint(lane) & 1u;
    const uint iq  = tid >> 3u;
    const uint ir  = tid & 7u;
    const uint l0  = 4u * ir;
    const uint q_offset = 32u * iq + l0;
    const uint y_offset = 64u * iq + l0;
    const uint8_t hm1 = 1u << (2u * iq);
    const uint8_t hm2 = hm1 << 1u;
    const uint8_t hm3 = hm1 << 4u;
    const uint8_t hm4 = hm2 << 4u;

    device const block_q5_K * xg =
        (device const block_q5_K *)(w_gate + size_t(row) * weight_row_bytes);
    device const block_q5_K * xu =
        (device const block_q5_K *)(w_up + size_t(row) * weight_row_bytes);
    const float4 ones = float4(1.0f);
    float sum_g[N_TOK];
    float sum_u[N_TOK];
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        sum_g[t] = 0.0f;
        sum_u[t] = 0.0f;
    }

    for (uint i = ix; i < nb; i += 2u) {
        float4 w1a, w1b, w2a, w2b, dm;
        dinf_v41_q5k_decode_b2(
            xg + i, q_offset, l0, iq, hm1, hm2, hm3, hm4, w1a, w1b, w2a, w2b, dm);
        const size_t col_off = size_t(i) * 256u + y_offset;
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            const uint tt = min(t, total_rows - 1u);
            device const float * y1 = input + size_t(tt) * k_dim + col_off;
            device const float * y2 = y1 + 128u;
            const float4 y1a = float4(y1[0],  y1[1],  y1[2],  y1[3]);
            const float4 y1b = float4(y1[32], y1[33], y1[34], y1[35]);
            const float4 y2a = float4(y2[0],  y2[1],  y2[2],  y2[3]);
            const float4 y2b = float4(y2[32], y2[33], y2[34], y2[35]);
            const float4 sumy = float4(
                dot(y1a, ones), dot(y1b, ones), dot(y2a, ones), dot(y2b, ones));
            sum_g[t] += dot(y1a, w1a) + dot(y1b, w1b) + dot(y2a, w2a) + dot(y2b, w2b) - dot(dm, sumy);
        }
        dinf_v41_q5k_decode_b2(
            xu + i, q_offset, l0, iq, hm1, hm2, hm3, hm4, w1a, w1b, w2a, w2b, dm);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            const uint tt = min(t, total_rows - 1u);
            device const float * y1 = input + size_t(tt) * k_dim + col_off;
            device const float * y2 = y1 + 128u;
            const float4 y1a = float4(y1[0],  y1[1],  y1[2],  y1[3]);
            const float4 y1b = float4(y1[32], y1[33], y1[34], y1[35]);
            const float4 y2a = float4(y2[0],  y2[1],  y2[2],  y2[3]);
            const float4 y2b = float4(y2[32], y2[33], y2[34], y2[35]);
            const float4 sumy = float4(
                dot(y1a, ones), dot(y1b, ones), dot(y2a, ones), dot(y2b, ones));
            sum_u[t] += dot(y1a, w1a) + dot(y1b, w1b) + dot(y2a, w2a) + dot(y2b, w2b) - dot(dm, sumy);
        }
    }

    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        const float vg = simd_sum(sum_g[t]);
        const float vu = simd_sum(sum_u[t]);
        if (lane == 0u && t < total_rows) {
            const float g = min(max(dinf_v41_bf16(vg), bounds.x), bounds.y);
            const float u = min(max(dinf_v41_bf16(vu), bounds.z), bounds.w);
            const float sw = (g / (1.0f + exp(-g))) * u;
            output[size_t(t) * out_dim + row] = dinf_v41_bf16(sw);
        }
    }
}

typedef decltype(dinf_v41_q5k_pair_swiglu_batch_bf16<2u>) dinf_v41_q5k_pair_batch_fn;
template [[host_name("dinf_v41_q5k_pair_swiglu_batch2_bf16")]] kernel dinf_v41_q5k_pair_batch_fn
    dinf_v41_q5k_pair_swiglu_batch_bf16<2u>;
template [[host_name("dinf_v41_q5k_pair_swiglu_batch4_bf16")]] kernel dinf_v41_q5k_pair_batch_fn
    dinf_v41_q5k_pair_swiglu_batch_bf16<4u>;
template [[host_name("dinf_v41_q5k_pair_swiglu_batch8_bf16")]] kernel dinf_v41_q5k_pair_batch_fn
    dinf_v41_q5k_pair_swiglu_batch_bf16<8u>;

// -----------------------------------------------------------------------------
// Weight-reusing batched routed-expert kernels (IQ1_M, IQ2_XXS, IQ2_XS) for
// ragged decode batches B <= 8 (up to 48 active experts, 1..=8 tokens/expert).
// -----------------------------------------------------------------------------

static inline void dinf_v41_iq1m_decode16_tg(
        device const block_iq1_m * xr,
        uint il,
        threadgroup const uint32_t * grid,
        thread float4 & w0,
        thread float4 & w1,
        thread float4 & w2,
        thread float4 & w3) {
    const uint ib32 = il >> 1u;
    const uint half16 = il & 1u;
    device const uint16_t * sc = (device const uint16_t *)xr->scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12u) | ((sc[1] >> 8u) & 0x00f0u) |
                ((sc[2] >> 4u) & 0x0f00u) | (sc[3] & 0xf000u);
    device const uint8_t * qs = xr->qs + 4u * ib32 + 2u * half16;
    const uint8_t h = xr->qh[2u * ib32 + half16];
    const uchar4 g1 = as_type<uchar4>(grid[uint(qs[0]) | ((uint(h) << 8u) & 0x700u)]);
    const uchar4 g2 = as_type<uchar4>(grid[uint(qs[1]) | ((uint(h) << 4u) & 0x700u)]);
    const float dl =
        float(scale.f16) * float(2u * ((sc[ib32 >> 1u] >> (6u * (ib32 & 1u) + 3u * half16)) & 7u) + 1u);
    const float ml0 = dl * ((h & 0x08u) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA));
    const float ml1 = dl * ((h & 0x80u) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA));
    w0 = fma(float4(g1 & 0x0Fu), dl, ml0);
    w1 = fma(float4(g1 >> 4u),   dl, ml0);
    w2 = fma(float4(g2 & 0x0Fu), dl, ml1);
    w3 = fma(float4(g2 >> 4u),   dl, ml1);
}

static inline void dinf_v41_iq2xxs_decode16(
        device const block_iq2_xxs * xr,
        uint il,
        thread float4 & w0,
        thread float4 & w1,
        thread float4 & w2,
        thread float4 & w3) {
    const uint ib32 = il >> 1u;
    const uint half16 = il & 1u;
    device const uint16_t * q2 = xr->qs + 4u * ib32;
    const uint16_t qg = q2[half16];
    const uint32_t aux_s = as_type<uint32_t>(*(device const packed_uchar4 *)(q2 + 2));
    const float dl = float(xr->d) * (0.5f + float(aux_s >> 28u));
    const uchar4 m_lo = uchar4(1u, 2u, 4u, 8u);
    const uchar4 m_hi = uchar4(16u, 32u, 64u, 128u);
    const uint64_t g0 = iq2xxs_grid[qg & 0xffu];
    const uint64_t g1 = iq2xxs_grid[qg >> 8u];
    const uint shift = 14u * half16;
    const uint8_t s0 = ksigns_iq2xs[(aux_s >> shift) & 127u];
    const uint8_t s1 = ksigns_iq2xs[(aux_s >> (shift + 7u)) & 127u];
    const float4 v0 = float4(as_type<uchar4>(uint(g0))) * dl;
    const float4 v1 = float4(as_type<uchar4>(uint(g0 >> 32u))) * dl;
    const float4 v2 = float4(as_type<uchar4>(uint(g1))) * dl;
    const float4 v3 = float4(as_type<uchar4>(uint(g1 >> 32u))) * dl;
    w0 = select(v0, -v0, (uchar4(s0) & m_lo) != uchar4(0));
    w1 = select(v1, -v1, (uchar4(s0) & m_hi) != uchar4(0));
    w2 = select(v2, -v2, (uchar4(s1) & m_lo) != uchar4(0));
    w3 = select(v3, -v3, (uchar4(s1) & m_hi) != uchar4(0));
}

static inline void dinf_v41_iq2xs_decode16(
        device const block_iq2_xs * xr,
        uint il,
        thread float4 & w0,
        thread float4 & w1,
        thread float4 & w2,
        thread float4 & w3) {
    const uint ib32 = il >> 1u;
    const uint half16 = il & 1u;
    device const uint16_t * q2 = xr->qs + 4u * ib32 + 2u * half16;
    const float dl = float(xr->d) * (0.5f + float((xr->scales[ib32] >> (4u * half16)) & 0xfu));
    const uchar4 m_lo = uchar4(1u, 2u, 4u, 8u);
    const uchar4 m_hi = uchar4(16u, 32u, 64u, 128u);
    const uint16_t qv0 = q2[0], qv1 = q2[1];
    const uint64_t g0 = iq2xs_grid[qv0 & 511u];
    const uint8_t s0 = ksigns_iq2xs[qv0 >> 9u];
    const uint64_t g1 = iq2xs_grid[qv1 & 511u];
    const uint8_t s1 = ksigns_iq2xs[qv1 >> 9u];
    const float4 v0 = float4(as_type<uchar4>(uint(g0))) * dl;
    const float4 v1 = float4(as_type<uchar4>(uint(g0 >> 32u))) * dl;
    const float4 v2 = float4(as_type<uchar4>(uint(g1))) * dl;
    const float4 v3 = float4(as_type<uchar4>(uint(g1 >> 32u))) * dl;
    w0 = select(v0, -v0, (uchar4(s0) & m_lo) != uchar4(0));
    w1 = select(v1, -v1, (uchar4(s0) & m_hi) != uchar4(0));
    w2 = select(v2, -v2, (uchar4(s1) & m_lo) != uchar4(0));
    w3 = select(v3, -v3, (uchar4(s1) & m_hi) != uchar4(0));
}

static inline void dinf_v41_iq1s_decode16_tg(
        device const block_iq1_s * xr,
        uint il,
        threadgroup const uint32_t * grid,
        thread float4 & w0,
        thread float4 & w1,
        thread float4 & w2,
        thread float4 & w3) {
    const uint ib32 = il >> 1u;
    const uint half16 = il & 1u;
    const uint16_t qh = xr->qh[ib32];
    const float dl = float(xr->d) * float(2u * ((qh >> 12u) & 7u) + 1u);
    const float ml = dl * ((qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA));
    device const uint8_t * qs = xr->qs + 4u * ib32 + 2u * half16;
    const uint16_t h = qh >> (6u * half16);
    const uchar4 g1 = as_type<uchar4>(grid[uint(qs[0]) | ((uint(h) << 8u) & 0x700u)]);
    const uchar4 g2 = as_type<uchar4>(grid[uint(qs[1]) | ((uint(h) << 5u) & 0x700u)]);
    w0 = fma(float4(g1 & 0x0Fu), dl, ml);
    w1 = fma(float4(g1 >> 4u),   dl, ml);
    w2 = fma(float4(g2 & 0x0Fu), dl, ml);
    w3 = fma(float4(g2 >> 4u),   dl, ml);
}

static inline void dinf_v41_q2k_decode16(
        device const block_q2_K * xr,
        uint il,
        thread float4 & w0,
        thread float4 & w1,
        thread float4 & w2,
        thread float4 & w3) {
    const uint8_t sc = xr->scales[il];
    const float dl = float(xr->d) * float(sc & 0x0Fu);
    const float ml = float(xr->dmin) * float(sc >> 4u);
    device const uint8_t * q = xr->qs + 32u * (il >> 3u) + 16u * (il & 1u);
    const uint shift = 2u * ((il >> 1u) & 3u);
    const uchar4 q0 = (*(device const packed_uchar4 *)(q + 0u)  >> shift) & uchar4(3u);
    const uchar4 q1 = (*(device const packed_uchar4 *)(q + 4u)  >> shift) & uchar4(3u);
    const uchar4 q2 = (*(device const packed_uchar4 *)(q + 8u)  >> shift) & uchar4(3u);
    const uchar4 q3 = (*(device const packed_uchar4 *)(q + 12u) >> shift) & uchar4(3u);
    w0 = fma(float4(q0), dl, -ml);
    w1 = fma(float4(q1), dl, -ml);
    w2 = fma(float4(q2), dl, -ml);
    w3 = fma(float4(q3), dl, -ml);
}

// Zero-SMEM, zero-barrier batched gate+up+SwiGLU for IQ2_XXS / IQ2_XS / Q2_K.
template <uint KIND>
kernel void dinf_v41_batch_experts_gu_swiglu(
        constant uint64_t * w_addrs [[buffer(0)]],   // [gate_0, up_0, gate_1, up_1, ...]
        device const float * input [[buffer(1)]],    // [B, k_dim]
        device float * output [[buffer(2)]],         // [total_rows, out_dim]
        constant uint2 * group_meta [[buffer(3)]],   // [num_experts] = (offset, count)
        constant uint * token_ids [[buffer(4)]],     // [total_rows] -> token index in [0..B)
        constant uint4 & geom [[buffer(5)]],         // (k_dim, out_dim, row_bytes, num_experts)
        constant float4 & bounds [[buffer(6)]],      // (-inf, 10, -10, 10)
        uint2 group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint k_dim = geom.x;
    const uint out_dim = geom.y;
    const uint row_bytes = geom.z;
    const uint num_experts = geom.w;
    const uint exp_idx = group.y;
    const uint first_row = (group.x * 4u + uint(sg)) * 2u;
    if (exp_idx >= num_experts || first_row >= out_dim) {
        return;
    }
    const uint2 meta = group_meta[exp_idx];
    const uint offset = meta.x;
    const uint count = meta.y;
    if (count == 0u) {
        return;
    }
    const bool has_row1 = (first_row + 1u) < out_dim;
    device const uchar * wg = (device const uchar *)w_addrs[2u * exp_idx];
    device const uchar * wu = (device const uchar *)w_addrs[2u * exp_idx + 1u];
    const uint nb16 = k_dim / 16u;
    const float post_scale = (KIND == 4u) ? 1.0f : 0.25f;

    if (count == 1u) {
        device const float * inp = input + size_t(token_ids[offset]) * k_dim;
        if (KIND == 4u) {
            const uint nhq = k_dim / 32u;
            const uint iq = uint(lane) & 7u;
            const uint half128 = iq >> 2u;
            const uint is_odd16 = (iq >> 1u) & 1u;
            const uint lo_hi8 = iq & 1u;
            const uint q_off = iq << 3u;
            const uint y_sub = half128 * 128u + is_odd16 * 16u + lo_hi8 * 8u;
            const uint n_r = has_row1 ? 2u : 1u;
            for (uint dr = 0u; dr < n_r; ++dr) {
                const uint row = first_row + dr;
                device const block_q2_K * g_row =
                    (device const block_q2_K *)(wg + size_t(row) * row_bytes);
                device const block_q2_K * u_row =
                    (device const block_q2_K *)(wu + size_t(row) * row_bytes);
                float2 acc = float2(0.0f);
                for (uint ihq = uint(lane); ihq < nhq; ihq += 32u) {
                    const uint ibl = ihq >> 3u;
                    acc += dinf_v41_q2k_hq32_dot_pair_f32(
                        g_row + ibl, u_row + ibl, half128, is_odd16, q_off,
                        inp + size_t(ibl) * 256u + y_sub);
                }
                const float sg0 = simd_sum(acc.x);
                const float su0 = simd_sum(acc.y);
                if (lane == 0u) {
                    const float gc0 = min(max(sg0, bounds.x), bounds.y);
                    const float uc0 = min(max(su0, bounds.z), bounds.w);
                    output[size_t(offset) * out_dim + row] = (gc0 / (1.0f + exp(-gc0))) * uc0;
                }
            }
            return;
        }
        device const uchar * g0_row = wg + size_t(first_row) * row_bytes;
        device const uchar * g1_row = has_row1 ? (wg + size_t(first_row + 1u) * row_bytes) : g0_row;
        device const uchar * u0_row = wu + size_t(first_row) * row_bytes;
        device const uchar * u1_row = has_row1 ? (wu + size_t(first_row + 1u) * row_bytes) : u0_row;
        float sg0 = 0.0f, sg1 = 0.0f, su0 = 0.0f, su1 = 0.0f;
        for (uint ib16 = uint(lane); ib16 < nb16; ib16 += 32u) {
            device const float * yp = inp + size_t(ib16) * 16u;
            const float4 y0 = float4(yp[0],  yp[1],  yp[2],  yp[3]);
            const float4 y1 = float4(yp[4],  yp[5],  yp[6],  yp[7]);
            const float4 y2 = float4(yp[8],  yp[9],  yp[10], yp[11]);
            const float4 y3 = float4(yp[12], yp[13], yp[14], yp[15]);
            const uint ibl = ib16 >> 4u;
            const uint il = ib16 & 15u;
            if (KIND == 1u) {
                sg0 += dinf_v41_iq2xxs_sub16_dot(((device const block_iq2_xxs *)g0_row) + ibl, il, y0, y1, y2, y3);
                su0 += dinf_v41_iq2xxs_sub16_dot(((device const block_iq2_xxs *)u0_row) + ibl, il, y0, y1, y2, y3);
                if (has_row1) {
                    sg1 += dinf_v41_iq2xxs_sub16_dot(((device const block_iq2_xxs *)g1_row) + ibl, il, y0, y1, y2, y3);
                    su1 += dinf_v41_iq2xxs_sub16_dot(((device const block_iq2_xxs *)u1_row) + ibl, il, y0, y1, y2, y3);
                }
            } else if (KIND == 4u) {
                const float sumy16 = dot((y0 + y1) + (y2 + y3), float4(1.0f));
                sg0 += dinf_v41_q2k_sub16_dot(((device const block_q2_K *)g0_row) + ibl, il, y0, y1, y2, y3, sumy16);
                su0 += dinf_v41_q2k_sub16_dot(((device const block_q2_K *)u0_row) + ibl, il, y0, y1, y2, y3, sumy16);
                if (has_row1) {
                    sg1 += dinf_v41_q2k_sub16_dot(((device const block_q2_K *)g1_row) + ibl, il, y0, y1, y2, y3, sumy16);
                    su1 += dinf_v41_q2k_sub16_dot(((device const block_q2_K *)u1_row) + ibl, il, y0, y1, y2, y3, sumy16);
                }
            } else {
                sg0 += dinf_v41_iq2xs_sub16_dot(((device const block_iq2_xs *)g0_row) + ibl, il, y0, y1, y2, y3);
                su0 += dinf_v41_iq2xs_sub16_dot(((device const block_iq2_xs *)u0_row) + ibl, il, y0, y1, y2, y3);
                if (has_row1) {
                    sg1 += dinf_v41_iq2xs_sub16_dot(((device const block_iq2_xs *)g1_row) + ibl, il, y0, y1, y2, y3);
                    su1 += dinf_v41_iq2xs_sub16_dot(((device const block_iq2_xs *)u1_row) + ibl, il, y0, y1, y2, y3);
                }
            }
        }
        sg0 = simd_sum(sg0) * post_scale;
        su0 = simd_sum(su0) * post_scale;
        if (has_row1) {
            sg1 = simd_sum(sg1) * post_scale;
            su1 = simd_sum(su1) * post_scale;
        }
        if (lane == 0u) {
            device float * dst = output + size_t(offset) * out_dim + first_row;
            const float gc0 = min(max(sg0, bounds.x), bounds.y);
            const float uc0 = min(max(su0, bounds.z), bounds.w);
            dst[0] = (gc0 / (1.0f + exp(-gc0))) * uc0;
            if (has_row1) {
                const float gc1 = min(max(sg1, bounds.x), bounds.y);
                const float uc1 = min(max(su1, bounds.z), bounds.w);
                dst[1] = (gc1 / (1.0f + exp(-gc1))) * uc1;
            }
        }
        return;
    }

    const uint n_rows = has_row1 ? 2u : 1u;
    if (KIND == 4u) {
        // Vectorized hq32 weight-reusing Q2_K batch gate+up+SwiGLU for count = 2..=8:
        // loads each block_q2_K once at 64-bit width and streams 4 sub-offsets across
        // all tokens in low-register FP32 accumulators.
        const uint nhq = k_dim / 32u;
        const uint iq = uint(lane) & 7u;
        const uint half128 = iq >> 2u;
        const uint is_odd16 = (iq >> 1u) & 1u;
        const uint lo_hi8 = iq & 1u;
        const uint q_off = iq << 3u;
        const uint y_sub = half128 * 128u + is_odd16 * 16u + lo_hi8 * 8u;
        const float4 ones = float4(1.0f);

        if (count == 2u) {
            const size_t t0_off = size_t(token_ids[offset]) * k_dim + y_sub;
            const size_t t1_off = size_t(token_ids[offset + 1u]) * k_dim + y_sub;
            for (uint dr = 0u; dr < n_rows; ++dr) {
                const uint row = first_row + dr;
                device const block_q2_K * g_row =
                    (device const block_q2_K *)(wg + size_t(row) * row_bytes);
                device const block_q2_K * u_row =
                    (device const block_q2_K *)(wu + size_t(row) * row_bytes);
                float sg0 = 0.0f, sg1 = 0.0f, su0 = 0.0f, su1 = 0.0f;
                for (uint ihq = uint(lane); ihq < nhq; ihq += 32u) {
                    const uint ibl = ihq >> 3u;
                    device const block_q2_K * xg = g_row + ibl;
                    device const block_q2_K * xu = u_row + ibl;
                    const uint2 g_sc8 = *(device const packed_uint2 *)(xg->scales + 8u * half128);
                    const uint2 g_qv = *(device const packed_uint2 *)(xg->qs + q_off);
                    const half2 g_dm = *(device const packed_half2 *)(&xg->d);
                    const uint2 u_sc8 = *(device const packed_uint2 *)(xu->scales + 8u * half128);
                    const uint2 u_qv = *(device const packed_uint2 *)(xu->qs + q_off);
                    const half2 u_dm = *(device const packed_half2 *)(&xu->d);

                    const uchar4 g_sl = as_type<uchar4>(g_sc8.x);
                    const uchar4 g_sh = as_type<uchar4>(g_sc8.y);
                    const uchar4 g_sc4 = is_odd16 ? uchar4(g_sl.y, g_sl.w, g_sh.y, g_sh.w)
                                                  : uchar4(g_sl.x, g_sl.z, g_sh.x, g_sh.z);
                    const float4 g_dl = float(g_dm.x) * float4(g_sc4 & uchar4(0x0Fu));
                    const float4 g_ml = float(g_dm.y) * float4(g_sc4 >> uchar4(4u));

                    const uchar4 u_sl = as_type<uchar4>(u_sc8.x);
                    const uchar4 u_sh = as_type<uchar4>(u_sc8.y);
                    const uchar4 u_sc4 = is_odd16 ? uchar4(u_sl.y, u_sl.w, u_sh.y, u_sh.w)
                                                  : uchar4(u_sl.x, u_sl.z, u_sh.x, u_sh.z);
                    const float4 u_dl = float(u_dm.x) * float4(u_sc4 & uchar4(0x0Fu));
                    const float4 u_ml = float(u_dm.y) * float4(u_sc4 >> uchar4(4u));

                    device const float * p0 = input + t0_off + size_t(ibl) * 256u;
                    device const float * p1 = input + t1_off + size_t(ibl) * 256u;
                    #pragma unroll
                    for (uint sub = 0u; sub < 4u; ++sub) {
                        const uint sh = sub * 2u;
                        const uint y_off = sub * 32u;
                        const float4 gqa = float4(as_type<uchar4>((g_qv.x >> sh) & 0x03030303u));
                        const float4 gqb = float4(as_type<uchar4>((g_qv.y >> sh) & 0x03030303u));
                        const float4 uqa = float4(as_type<uchar4>((u_qv.x >> sh) & 0x03030303u));
                        const float4 uqb = float4(as_type<uchar4>((u_qv.y >> sh) & 0x03030303u));

                        const float4 a0 = *(device const float4 *)(p0 + y_off);
                        const float4 a1 = *(device const float4 *)(p0 + y_off + 4u);
                        const float sy0 = dot(a0 + a1, ones);
                        sg0 += fma(g_dl[sub], dot(a0, gqa) + dot(a1, gqb), -g_ml[sub] * sy0);
                        su0 += fma(u_dl[sub], dot(a0, uqa) + dot(a1, uqb), -u_ml[sub] * sy0);

                        const float4 b0 = *(device const float4 *)(p1 + y_off);
                        const float4 b1 = *(device const float4 *)(p1 + y_off + 4u);
                        const float sy1 = dot(b0 + b1, ones);
                        sg1 += fma(g_dl[sub], dot(b0, gqa) + dot(b1, gqb), -g_ml[sub] * sy1);
                        su1 += fma(u_dl[sub], dot(b0, uqa) + dot(b1, uqb), -u_ml[sub] * sy1);
                    }
                }
                sg0 = simd_sum(sg0); su0 = simd_sum(su0);
                sg1 = simd_sum(sg1); su1 = simd_sum(su1);
                if (lane == 0u) {
                    const float gc0 = min(max(sg0, bounds.x), bounds.y);
                    const float uc0 = min(max(su0, bounds.z), bounds.w);
                    output[size_t(offset) * out_dim + row] = (gc0 / (1.0f + exp(-gc0))) * uc0;
                    const float gc1 = min(max(sg1, bounds.x), bounds.y);
                    const float uc1 = min(max(su1, bounds.z), bounds.w);
                    output[size_t(offset + 1u) * out_dim + row] = (gc1 / (1.0f + exp(-gc1))) * uc1;
                }
            }
            return;
        }
        if (count <= 4u) {
            size_t t_off[4];
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                t_off[k] = size_t(token_ids[offset + min(k, count - 1u)]) * k_dim + y_sub;
            }
            for (uint dr = 0u; dr < n_rows; ++dr) {
                const uint row = first_row + dr;
                device const block_q2_K * g_row =
                    (device const block_q2_K *)(wg + size_t(row) * row_bytes);
                device const block_q2_K * u_row =
                    (device const block_q2_K *)(wu + size_t(row) * row_bytes);
                float sg_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float su_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint ihq = uint(lane); ihq < nhq; ihq += 32u) {
                    const uint ibl = ihq >> 3u;
                    device const block_q2_K * xg = g_row + ibl;
                    device const block_q2_K * xu = u_row + ibl;
                    const uint2 g_sc8 = *(device const packed_uint2 *)(xg->scales + 8u * half128);
                    const uint2 g_qv = *(device const packed_uint2 *)(xg->qs + q_off);
                    const half2 g_dm = *(device const packed_half2 *)(&xg->d);
                    const uint2 u_sc8 = *(device const packed_uint2 *)(xu->scales + 8u * half128);
                    const uint2 u_qv = *(device const packed_uint2 *)(xu->qs + q_off);
                    const half2 u_dm = *(device const packed_half2 *)(&xu->d);

                    const uchar4 g_sl = as_type<uchar4>(g_sc8.x);
                    const uchar4 g_sh = as_type<uchar4>(g_sc8.y);
                    const uchar4 g_sc4 = is_odd16 ? uchar4(g_sl.y, g_sl.w, g_sh.y, g_sh.w)
                                                  : uchar4(g_sl.x, g_sl.z, g_sh.x, g_sh.z);
                    const float4 g_dl = float(g_dm.x) * float4(g_sc4 & uchar4(0x0Fu));
                    const float4 g_ml = float(g_dm.y) * float4(g_sc4 >> uchar4(4u));

                    const uchar4 u_sl = as_type<uchar4>(u_sc8.x);
                    const uchar4 u_sh = as_type<uchar4>(u_sc8.y);
                    const uchar4 u_sc4 = is_odd16 ? uchar4(u_sl.y, u_sl.w, u_sh.y, u_sh.w)
                                                  : uchar4(u_sl.x, u_sl.z, u_sh.x, u_sh.z);
                    const float4 u_dl = float(u_dm.x) * float4(u_sc4 & uchar4(0x0Fu));
                    const float4 u_ml = float(u_dm.y) * float4(u_sc4 >> uchar4(4u));

                    const size_t blk_off = size_t(ibl) * 256u;
                    #pragma unroll
                    for (uint sub = 0u; sub < 4u; ++sub) {
                        const uint sh = sub * 2u;
                        const uint y_off = sub * 32u;
                        const float4 gqa = float4(as_type<uchar4>((g_qv.x >> sh) & 0x03030303u));
                        const float4 gqb = float4(as_type<uchar4>((g_qv.y >> sh) & 0x03030303u));
                        const float4 uqa = float4(as_type<uchar4>((u_qv.x >> sh) & 0x03030303u));
                        const float4 uqb = float4(as_type<uchar4>((u_qv.y >> sh) & 0x03030303u));
                        #pragma unroll
                        for (uint k = 0u; k < 4u; ++k) {
                            device const float * pk = input + t_off[k] + blk_off + y_off;
                            const float4 ya = *(device const float4 *)(pk);
                            const float4 yb = *(device const float4 *)(pk + 4u);
                            const float sy = dot(ya + yb, ones);
                            sg_acc[k] += fma(g_dl[sub], dot(ya, gqa) + dot(yb, gqb), -g_ml[sub] * sy);
                            su_acc[k] += fma(u_dl[sub], dot(ya, uqa) + dot(yb, uqb), -u_ml[sub] * sy);
                        }
                    }
                }
                #pragma unroll
                for (uint k = 0u; k < 4u; ++k) {
                    const float vg = simd_sum(sg_acc[k]);
                    const float vu = simd_sum(su_acc[k]);
                    if (lane == 0u && k < count) {
                        const float gc = min(max(vg, bounds.x), bounds.y);
                        const float uc = min(max(vu, bounds.z), bounds.w);
                        output[size_t(offset + k) * out_dim + row] = (gc / (1.0f + exp(-gc))) * uc;
                    }
                }
            }
            return;
        }
        {
            size_t t_off[8];
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                t_off[k] = size_t(token_ids[offset + min(k, count - 1u)]) * k_dim + y_sub;
            }
            for (uint dr = 0u; dr < n_rows; ++dr) {
                const uint row = first_row + dr;
                device const block_q2_K * g_row =
                    (device const block_q2_K *)(wg + size_t(row) * row_bytes);
                device const block_q2_K * u_row =
                    (device const block_q2_K *)(wu + size_t(row) * row_bytes);
                float sg_acc[8];
                float su_acc[8];
                #pragma unroll
                for (uint k = 0u; k < 8u; ++k) {
                    sg_acc[k] = 0.0f;
                    su_acc[k] = 0.0f;
                }
                for (uint ihq = uint(lane); ihq < nhq; ihq += 32u) {
                    const uint ibl = ihq >> 3u;
                    device const block_q2_K * xg = g_row + ibl;
                    device const block_q2_K * xu = u_row + ibl;
                    const uint2 g_sc8 = *(device const packed_uint2 *)(xg->scales + 8u * half128);
                    const uint2 g_qv = *(device const packed_uint2 *)(xg->qs + q_off);
                    const half2 g_dm = *(device const packed_half2 *)(&xg->d);
                    const uint2 u_sc8 = *(device const packed_uint2 *)(xu->scales + 8u * half128);
                    const uint2 u_qv = *(device const packed_uint2 *)(xu->qs + q_off);
                    const half2 u_dm = *(device const packed_half2 *)(&xu->d);

                    const uchar4 g_sl = as_type<uchar4>(g_sc8.x);
                    const uchar4 g_sh = as_type<uchar4>(g_sc8.y);
                    const uchar4 g_sc4 = is_odd16 ? uchar4(g_sl.y, g_sl.w, g_sh.y, g_sh.w)
                                                  : uchar4(g_sl.x, g_sl.z, g_sh.x, g_sh.z);
                    const float4 g_dl = float(g_dm.x) * float4(g_sc4 & uchar4(0x0Fu));
                    const float4 g_ml = float(g_dm.y) * float4(g_sc4 >> uchar4(4u));

                    const uchar4 u_sl = as_type<uchar4>(u_sc8.x);
                    const uchar4 u_sh = as_type<uchar4>(u_sc8.y);
                    const uchar4 u_sc4 = is_odd16 ? uchar4(u_sl.y, u_sl.w, u_sh.y, u_sh.w)
                                                  : uchar4(u_sl.x, u_sl.z, u_sh.x, u_sh.z);
                    const float4 u_dl = float(u_dm.x) * float4(u_sc4 & uchar4(0x0Fu));
                    const float4 u_ml = float(u_dm.y) * float4(u_sc4 >> uchar4(4u));

                    const size_t blk_off = size_t(ibl) * 256u;
                    #pragma unroll
                    for (uint sub = 0u; sub < 4u; ++sub) {
                        const uint sh = sub * 2u;
                        const uint y_off = sub * 32u;
                        const float4 gqa = float4(as_type<uchar4>((g_qv.x >> sh) & 0x03030303u));
                        const float4 gqb = float4(as_type<uchar4>((g_qv.y >> sh) & 0x03030303u));
                        const float4 uqa = float4(as_type<uchar4>((u_qv.x >> sh) & 0x03030303u));
                        const float4 uqb = float4(as_type<uchar4>((u_qv.y >> sh) & 0x03030303u));
                        #pragma unroll
                        for (uint k = 0u; k < 8u; ++k) {
                            device const float * pk = input + t_off[k] + blk_off + y_off;
                            const float4 ya = *(device const float4 *)(pk);
                            const float4 yb = *(device const float4 *)(pk + 4u);
                            const float sy = dot(ya + yb, ones);
                            sg_acc[k] += fma(g_dl[sub], dot(ya, gqa) + dot(yb, gqb), -g_ml[sub] * sy);
                            su_acc[k] += fma(u_dl[sub], dot(ya, uqa) + dot(yb, uqb), -u_ml[sub] * sy);
                        }
                    }
                }
                #pragma unroll
                for (uint k = 0u; k < 8u; ++k) {
                    const float vg = simd_sum(sg_acc[k]);
                    const float vu = simd_sum(su_acc[k]);
                    if (lane == 0u && k < count) {
                        const float gc = min(max(vg, bounds.x), bounds.y);
                        const float uc = min(max(vu, bounds.z), bounds.w);
                        output[size_t(offset + k) * out_dim + row] = (gc / (1.0f + exp(-gc))) * uc;
                    }
                }
            }
            return;
        }
    }
    if (count == 2u) {
        const size_t t0_off = size_t(token_ids[offset]) * k_dim;
        const size_t t1_off = size_t(token_ids[offset + 1u]) * k_dim;
        for (uint dr = 0u; dr < n_rows; ++dr) {
            const uint row = first_row + dr;
            device const uchar * gr = wg + size_t(row) * row_bytes;
            device const uchar * ur = wu + size_t(row) * row_bytes;
            float sg0 = 0.0f, sg1 = 0.0f, su0 = 0.0f, su1 = 0.0f;
            for (uint ib16 = uint(lane); ib16 < nb16; ib16 += 32u) {
                const uint ibl = ib16 >> 4u;
                const uint il = ib16 & 15u;
                float4 gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3;
                if (KIND == 1u) {
                    dinf_v41_iq2xxs_decode16(((device const block_iq2_xxs *)gr) + ibl, il, gw0, gw1, gw2, gw3);
                    dinf_v41_iq2xxs_decode16(((device const block_iq2_xxs *)ur) + ibl, il, uw0, uw1, uw2, uw3);
                } else if (KIND == 4u) {
                    dinf_v41_q2k_decode16(((device const block_q2_K *)gr) + ibl, il, gw0, gw1, gw2, gw3);
                    dinf_v41_q2k_decode16(((device const block_q2_K *)ur) + ibl, il, uw0, uw1, uw2, uw3);
                } else {
                    dinf_v41_iq2xs_decode16(((device const block_iq2_xs *)gr) + ibl, il, gw0, gw1, gw2, gw3);
                    dinf_v41_iq2xs_decode16(((device const block_iq2_xs *)ur) + ibl, il, uw0, uw1, uw2, uw3);
                }
                const size_t col_off = size_t(ib16) * 16u;
                device const float * p0 = input + t0_off + col_off;
                const float4 a0 = float4(p0[0], p0[1], p0[2], p0[3]);
                const float4 a1 = float4(p0[4], p0[5], p0[6], p0[7]);
                const float4 a2 = float4(p0[8], p0[9], p0[10], p0[11]);
                const float4 a3 = float4(p0[12], p0[13], p0[14], p0[15]);
                sg0 += dot(a0, gw0) + dot(a1, gw1) + dot(a2, gw2) + dot(a3, gw3);
                su0 += dot(a0, uw0) + dot(a1, uw1) + dot(a2, uw2) + dot(a3, uw3);
                device const float * p1 = input + t1_off + col_off;
                const float4 b0 = float4(p1[0], p1[1], p1[2], p1[3]);
                const float4 b1 = float4(p1[4], p1[5], p1[6], p1[7]);
                const float4 b2 = float4(p1[8], p1[9], p1[10], p1[11]);
                const float4 b3 = float4(p1[12], p1[13], p1[14], p1[15]);
                sg1 += dot(b0, gw0) + dot(b1, gw1) + dot(b2, gw2) + dot(b3, gw3);
                su1 += dot(b0, uw0) + dot(b1, uw1) + dot(b2, uw2) + dot(b3, uw3);
            }
            sg0 = simd_sum(sg0) * post_scale;
            su0 = simd_sum(su0) * post_scale;
            sg1 = simd_sum(sg1) * post_scale;
            su1 = simd_sum(su1) * post_scale;
            if (lane == 0u) {
                const float gc0 = min(max(sg0, bounds.x), bounds.y);
                const float uc0 = min(max(su0, bounds.z), bounds.w);
                output[size_t(offset) * out_dim + row] = (gc0 / (1.0f + exp(-gc0))) * uc0;
                const float gc1 = min(max(sg1, bounds.x), bounds.y);
                const float uc1 = min(max(su1, bounds.z), bounds.w);
                output[size_t(offset + 1u) * out_dim + row] = (gc1 / (1.0f + exp(-gc1))) * uc1;
            }
        }
        return;
    }

    if (count <= 4u) {
        for (uint dr = 0u; dr < n_rows; ++dr) {
            const uint row = first_row + dr;
            device const uchar * gr = wg + size_t(row) * row_bytes;
            device const uchar * ur = wu + size_t(row) * row_bytes;
            float sg_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float su_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint ib16 = uint(lane); ib16 < nb16; ib16 += 32u) {
                const uint ibl = ib16 >> 4u;
                const uint il = ib16 & 15u;
                float4 gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3;
                if (KIND == 1u) {
                    dinf_v41_iq2xxs_decode16(((device const block_iq2_xxs *)gr) + ibl, il, gw0, gw1, gw2, gw3);
                    dinf_v41_iq2xxs_decode16(((device const block_iq2_xxs *)ur) + ibl, il, uw0, uw1, uw2, uw3);
                } else if (KIND == 4u) {
                    dinf_v41_q2k_decode16(((device const block_q2_K *)gr) + ibl, il, gw0, gw1, gw2, gw3);
                    dinf_v41_q2k_decode16(((device const block_q2_K *)ur) + ibl, il, uw0, uw1, uw2, uw3);
                } else {
                    dinf_v41_iq2xs_decode16(((device const block_iq2_xs *)gr) + ibl, il, gw0, gw1, gw2, gw3);
                    dinf_v41_iq2xs_decode16(((device const block_iq2_xs *)ur) + ibl, il, uw0, uw1, uw2, uw3);
                }
                const size_t col_off = size_t(ib16) * 16u;
                #pragma unroll
                for (uint k = 0u; k < 4u; ++k) {
                    const uint kk = min(k, count - 1u);
                    device const float * yp = input + size_t(token_ids[offset + kk]) * k_dim + col_off;
                    const float4 y0 = float4(yp[0],  yp[1],  yp[2],  yp[3]);
                    const float4 y1 = float4(yp[4],  yp[5],  yp[6],  yp[7]);
                    const float4 y2 = float4(yp[8],  yp[9],  yp[10], yp[11]);
                    const float4 y3 = float4(yp[12], yp[13], yp[14], yp[15]);
                    sg_acc[k] += dot(y0, gw0) + dot(y1, gw1) + dot(y2, gw2) + dot(y3, gw3);
                    su_acc[k] += dot(y0, uw0) + dot(y1, uw1) + dot(y2, uw2) + dot(y3, uw3);
                }
            }
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                const float vg = simd_sum(sg_acc[k]) * post_scale;
                const float vu = simd_sum(su_acc[k]) * post_scale;
                if (lane == 0u && k < count) {
                    const float gc = min(max(vg, bounds.x), bounds.y);
                    const float uc = min(max(vu, bounds.z), bounds.w);
                    output[size_t(offset + k) * out_dim + row] = (gc / (1.0f + exp(-gc))) * uc;
                }
            }
        }
        return;
    }

    for (uint dr = 0u; dr < n_rows; ++dr) {
        const uint row = first_row + dr;
        device const uchar * gr = wg + size_t(row) * row_bytes;
        device const uchar * ur = wu + size_t(row) * row_bytes;
        float sg_acc[8];
        float su_acc[8];
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            sg_acc[k] = 0.0f;
            su_acc[k] = 0.0f;
        }
        for (uint ib16 = uint(lane); ib16 < nb16; ib16 += 32u) {
            const uint ibl = ib16 >> 4u;
            const uint il = ib16 & 15u;
            float4 gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3;
            if (KIND == 1u) {
                dinf_v41_iq2xxs_decode16(((device const block_iq2_xxs *)gr) + ibl, il, gw0, gw1, gw2, gw3);
                dinf_v41_iq2xxs_decode16(((device const block_iq2_xxs *)ur) + ibl, il, uw0, uw1, uw2, uw3);
            } else if (KIND == 4u) {
                dinf_v41_q2k_decode16(((device const block_q2_K *)gr) + ibl, il, gw0, gw1, gw2, gw3);
                dinf_v41_q2k_decode16(((device const block_q2_K *)ur) + ibl, il, uw0, uw1, uw2, uw3);
            } else {
                dinf_v41_iq2xs_decode16(((device const block_iq2_xs *)gr) + ibl, il, gw0, gw1, gw2, gw3);
                dinf_v41_iq2xs_decode16(((device const block_iq2_xs *)ur) + ibl, il, uw0, uw1, uw2, uw3);
            }
            const size_t col_off = size_t(ib16) * 16u;
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                const uint kk = min(k, count - 1u);
                device const float * yp = input + size_t(token_ids[offset + kk]) * k_dim + col_off;
                const float4 y0 = float4(yp[0],  yp[1],  yp[2],  yp[3]);
                const float4 y1 = float4(yp[4],  yp[5],  yp[6],  yp[7]);
                const float4 y2 = float4(yp[8],  yp[9],  yp[10], yp[11]);
                const float4 y3 = float4(yp[12], yp[13], yp[14], yp[15]);
                sg_acc[k] += dot(y0, gw0) + dot(y1, gw1) + dot(y2, gw2) + dot(y3, gw3);
                su_acc[k] += dot(y0, uw0) + dot(y1, uw1) + dot(y2, uw2) + dot(y3, uw3);
            }
        }
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            const float vg = simd_sum(sg_acc[k]) * post_scale;
            const float vu = simd_sum(su_acc[k]) * post_scale;
            if (lane == 0u && k < count) {
                const float gc = min(max(vg, bounds.x), bounds.y);
                const float uc = min(max(vu, bounds.z), bounds.w);
                output[size_t(offset + k) * out_dim + row] = (gc / (1.0f + exp(-gc))) * uc;
            }
        }
    }
}

// Batched gate+up+SwiGLU for IQ1_M / IQ1_S staging iq1s_grid_gpu in threadgroup SRAM.
template <uint KIND>
kernel void dinf_v41_batch_experts_gu_swiglu_iq1(
        constant uint64_t * w_addrs [[buffer(0)]],   // [gate_0, up_0, gate_1, up_1, ...]
        device const float * input [[buffer(1)]],    // [B, k_dim]
        device float * output [[buffer(2)]],         // [total_rows, out_dim]
        constant uint2 * group_meta [[buffer(3)]],   // [num_experts] = (offset, count)
        constant uint * token_ids [[buffer(4)]],     // [total_rows] -> token index in [0..B)
        constant uint4 & geom [[buffer(5)]],         // (k_dim, out_dim, row_bytes, num_experts)
        constant float4 & bounds [[buffer(6)]],      // (-inf, 10, -10, 10)
        uint2 group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint k_dim = geom.x;
    const uint out_dim = geom.y;
    const uint row_bytes = geom.z;
    const uint num_experts = geom.w;
    const uint exp_idx = group.y;
    if (exp_idx >= num_experts) {
        return;
    }
    const uint2 meta = group_meta[exp_idx];
    const uint offset = meta.x;
    const uint count = meta.y;
    if (count == 0u) {
        return;
    }
    threadgroup uint32_t tg_grid[2048u];
    {
        const uint tid = uint(sg) * 32u + uint(lane);
        threadgroup uint4 * tg4 = (threadgroup uint4 *)tg_grid;
        constant uint4 * src4 = (constant uint4 *)iq1s_grid_gpu;
        #pragma unroll
        for (uint i = tid; i < 512u; i += 128u) {
            tg4[i] = src4[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint first_row = (group.x * 4u + uint(sg)) * 2u;
    if (first_row >= out_dim) {
        return;
    }
    const bool has_row1 = (first_row + 1u) < out_dim;
    device const uchar * wg = (device const uchar *)w_addrs[2u * exp_idx];
    device const uchar * wu = (device const uchar *)w_addrs[2u * exp_idx + 1u];
    const uint nb16 = k_dim / 16u;

    if (count == 1u) {
        device const float * inp = input + size_t(token_ids[offset]) * k_dim;
        device const uchar * g0_row = wg + size_t(first_row) * row_bytes;
        device const uchar * g1_row = has_row1 ? (wg + size_t(first_row + 1u) * row_bytes) : g0_row;
        device const uchar * u0_row = wu + size_t(first_row) * row_bytes;
        device const uchar * u1_row = has_row1 ? (wu + size_t(first_row + 1u) * row_bytes) : u0_row;
        float sg0 = 0.0f, sg1 = 0.0f, su0 = 0.0f, su1 = 0.0f;
        if (KIND == 3u) {
            const uint nb32 = k_dim / 32u;
            const float4 ones = float4(1.0f);
            for (uint ib = uint(lane); ib < nb32; ib += 32u) {
                device const float * yp = inp + size_t(ib) * 32u;
                const float4 y0 = float4(yp[0],  yp[1],  yp[2],  yp[3]);
                const float4 y1 = float4(yp[4],  yp[5],  yp[6],  yp[7]);
                const float4 y2 = float4(yp[8],  yp[9],  yp[10], yp[11]);
                const float4 y3 = float4(yp[12], yp[13], yp[14], yp[15]);
                const float4 y4 = float4(yp[16], yp[17], yp[18], yp[19]);
                const float4 y5 = float4(yp[20], yp[21], yp[22], yp[23]);
                const float4 y6 = float4(yp[24], yp[25], yp[26], yp[27]);
                const float4 y7 = float4(yp[28], yp[29], yp[30], yp[31]);
                const float sumy32 = dot((y0 + y1) + (y2 + y3) + (y4 + y5) + (y6 + y7), ones);
                const uint ibl = ib >> 3u;
                const uint ib32 = ib & 7u;
                sg0 += dinf_v41_iq1s_sub32_dot_tg(((device const block_iq1_s *)g0_row) + ibl, ib32, tg_grid, y0, y1, y2, y3, y4, y5, y6, y7, sumy32);
                su0 += dinf_v41_iq1s_sub32_dot_tg(((device const block_iq1_s *)u0_row) + ibl, ib32, tg_grid, y0, y1, y2, y3, y4, y5, y6, y7, sumy32);
                if (has_row1) {
                    sg1 += dinf_v41_iq1s_sub32_dot_tg(((device const block_iq1_s *)g1_row) + ibl, ib32, tg_grid, y0, y1, y2, y3, y4, y5, y6, y7, sumy32);
                    su1 += dinf_v41_iq1s_sub32_dot_tg(((device const block_iq1_s *)u1_row) + ibl, ib32, tg_grid, y0, y1, y2, y3, y4, y5, y6, y7, sumy32);
                }
            }
        } else {
            const float4 ones = float4(1.0f);
            for (uint ib16 = uint(lane); ib16 < nb16; ib16 += 32u) {
                device const float * yp = inp + size_t(ib16) * 16u;
                const float4 y0 = float4(yp[0],  yp[1],  yp[2],  yp[3]);
                const float4 y1 = float4(yp[4],  yp[5],  yp[6],  yp[7]);
                const float4 y2 = float4(yp[8],  yp[9],  yp[10], yp[11]);
                const float4 y3 = float4(yp[12], yp[13], yp[14], yp[15]);
                const uint ibl = ib16 >> 4u;
                const uint il = ib16 & 15u;
                const float2 sumy = float2(dot(y0 + y1, ones), dot(y2 + y3, ones));
                sg0 += dinf_v41_iq1m_sub16_dot_tg(((device const block_iq1_m *)g0_row) + ibl, il, tg_grid, y0, y1, y2, y3, sumy);
                su0 += dinf_v41_iq1m_sub16_dot_tg(((device const block_iq1_m *)u0_row) + ibl, il, tg_grid, y0, y1, y2, y3, sumy);
                if (has_row1) {
                    sg1 += dinf_v41_iq1m_sub16_dot_tg(((device const block_iq1_m *)g1_row) + ibl, il, tg_grid, y0, y1, y2, y3, sumy);
                    su1 += dinf_v41_iq1m_sub16_dot_tg(((device const block_iq1_m *)u1_row) + ibl, il, tg_grid, y0, y1, y2, y3, sumy);
                }
            }
        }
        sg0 = simd_sum(sg0);
        su0 = simd_sum(su0);
        if (has_row1) {
            sg1 = simd_sum(sg1);
            su1 = simd_sum(su1);
        }
        if (lane == 0u) {
            device float * dst = output + size_t(offset) * out_dim + first_row;
            const float gc0 = min(max(sg0, bounds.x), bounds.y);
            const float uc0 = min(max(su0, bounds.z), bounds.w);
            dst[0] = (gc0 / (1.0f + exp(-gc0))) * uc0;
            if (has_row1) {
                const float gc1 = min(max(sg1, bounds.x), bounds.y);
                const float uc1 = min(max(su1, bounds.z), bounds.w);
                dst[1] = (gc1 / (1.0f + exp(-gc1))) * uc1;
            }
        }
        return;
    }

    const uint n_rows = has_row1 ? 2u : 1u;
    if (count == 2u) {
        const size_t t0_off = size_t(token_ids[offset]) * k_dim;
        const size_t t1_off = size_t(token_ids[offset + 1u]) * k_dim;
        for (uint dr = 0u; dr < n_rows; ++dr) {
            const uint row = first_row + dr;
            device const uchar * gr = wg + size_t(row) * row_bytes;
            device const uchar * ur = wu + size_t(row) * row_bytes;
            float sg0 = 0.0f, sg1 = 0.0f, su0 = 0.0f, su1 = 0.0f;
            for (uint ib16 = uint(lane); ib16 < nb16; ib16 += 32u) {
                const uint ibl = ib16 >> 4u;
                const uint il = ib16 & 15u;
                float4 gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3;
                if (KIND == 0u) {
                    dinf_v41_iq1m_decode16_tg(((device const block_iq1_m *)gr) + ibl, il, tg_grid, gw0, gw1, gw2, gw3);
                    dinf_v41_iq1m_decode16_tg(((device const block_iq1_m *)ur) + ibl, il, tg_grid, uw0, uw1, uw2, uw3);
                } else {
                    dinf_v41_iq1s_decode16_tg(((device const block_iq1_s *)gr) + ibl, il, tg_grid, gw0, gw1, gw2, gw3);
                    dinf_v41_iq1s_decode16_tg(((device const block_iq1_s *)ur) + ibl, il, tg_grid, uw0, uw1, uw2, uw3);
                }
                const size_t col_off = size_t(ib16) * 16u;
                device const float * p0 = input + t0_off + col_off;
                const float4 a0 = float4(p0[0], p0[1], p0[2], p0[3]);
                const float4 a1 = float4(p0[4], p0[5], p0[6], p0[7]);
                const float4 a2 = float4(p0[8], p0[9], p0[10], p0[11]);
                const float4 a3 = float4(p0[12], p0[13], p0[14], p0[15]);
                sg0 += dot(a0, gw0) + dot(a1, gw1) + dot(a2, gw2) + dot(a3, gw3);
                su0 += dot(a0, uw0) + dot(a1, uw1) + dot(a2, uw2) + dot(a3, uw3);
                device const float * p1 = input + t1_off + col_off;
                const float4 b0 = float4(p1[0], p1[1], p1[2], p1[3]);
                const float4 b1 = float4(p1[4], p1[5], p1[6], p1[7]);
                const float4 b2 = float4(p1[8], p1[9], p1[10], p1[11]);
                const float4 b3 = float4(p1[12], p1[13], p1[14], p1[15]);
                sg1 += dot(b0, gw0) + dot(b1, gw1) + dot(b2, gw2) + dot(b3, gw3);
                su1 += dot(b0, uw0) + dot(b1, uw1) + dot(b2, uw2) + dot(b3, uw3);
            }
            sg0 = simd_sum(sg0);
            su0 = simd_sum(su0);
            sg1 = simd_sum(sg1);
            su1 = simd_sum(su1);
            if (lane == 0u) {
                const float gc0 = min(max(sg0, bounds.x), bounds.y);
                const float uc0 = min(max(su0, bounds.z), bounds.w);
                output[size_t(offset) * out_dim + row] = (gc0 / (1.0f + exp(-gc0))) * uc0;
                const float gc1 = min(max(sg1, bounds.x), bounds.y);
                const float uc1 = min(max(su1, bounds.z), bounds.w);
                output[size_t(offset + 1u) * out_dim + row] = (gc1 / (1.0f + exp(-gc1))) * uc1;
            }
        }
        return;
    }

    if (count <= 4u) {
        for (uint dr = 0u; dr < n_rows; ++dr) {
            const uint row = first_row + dr;
            device const uchar * gr = wg + size_t(row) * row_bytes;
            device const uchar * ur = wu + size_t(row) * row_bytes;
            float sg_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float su_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint ib16 = uint(lane); ib16 < nb16; ib16 += 32u) {
                const uint ibl = ib16 >> 4u;
                const uint il = ib16 & 15u;
                float4 gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3;
                if (KIND == 0u) {
                    dinf_v41_iq1m_decode16_tg(((device const block_iq1_m *)gr) + ibl, il, tg_grid, gw0, gw1, gw2, gw3);
                    dinf_v41_iq1m_decode16_tg(((device const block_iq1_m *)ur) + ibl, il, tg_grid, uw0, uw1, uw2, uw3);
                } else {
                    dinf_v41_iq1s_decode16_tg(((device const block_iq1_s *)gr) + ibl, il, tg_grid, gw0, gw1, gw2, gw3);
                    dinf_v41_iq1s_decode16_tg(((device const block_iq1_s *)ur) + ibl, il, tg_grid, uw0, uw1, uw2, uw3);
                }
                const size_t col_off = size_t(ib16) * 16u;
                #pragma unroll
                for (uint k = 0u; k < 4u; ++k) {
                    const uint kk = min(k, count - 1u);
                    device const float * yp = input + size_t(token_ids[offset + kk]) * k_dim + col_off;
                    const float4 y0 = float4(yp[0],  yp[1],  yp[2],  yp[3]);
                    const float4 y1 = float4(yp[4],  yp[5],  yp[6],  yp[7]);
                    const float4 y2 = float4(yp[8],  yp[9],  yp[10], yp[11]);
                    const float4 y3 = float4(yp[12], yp[13], yp[14], yp[15]);
                    sg_acc[k] += dot(y0, gw0) + dot(y1, gw1) + dot(y2, gw2) + dot(y3, gw3);
                    su_acc[k] += dot(y0, uw0) + dot(y1, uw1) + dot(y2, uw2) + dot(y3, uw3);
                }
            }
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                const float vg = simd_sum(sg_acc[k]);
                const float vu = simd_sum(su_acc[k]);
                if (lane == 0u && k < count) {
                    const float gc = min(max(vg, bounds.x), bounds.y);
                    const float uc = min(max(vu, bounds.z), bounds.w);
                    output[size_t(offset + k) * out_dim + row] = (gc / (1.0f + exp(-gc))) * uc;
                }
            }
        }
        return;
    }

    for (uint dr = 0u; dr < n_rows; ++dr) {
        const uint row = first_row + dr;
        device const uchar * gr = wg + size_t(row) * row_bytes;
        device const uchar * ur = wu + size_t(row) * row_bytes;
        float sg_acc[8];
        float su_acc[8];
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            sg_acc[k] = 0.0f;
            su_acc[k] = 0.0f;
        }
        for (uint ib16 = uint(lane); ib16 < nb16; ib16 += 32u) {
            const uint ibl = ib16 >> 4u;
            const uint il = ib16 & 15u;
            float4 gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3;
            if (KIND == 0u) {
                dinf_v41_iq1m_decode16_tg(((device const block_iq1_m *)gr) + ibl, il, tg_grid, gw0, gw1, gw2, gw3);
                dinf_v41_iq1m_decode16_tg(((device const block_iq1_m *)ur) + ibl, il, tg_grid, uw0, uw1, uw2, uw3);
            } else {
                dinf_v41_iq1s_decode16_tg(((device const block_iq1_s *)gr) + ibl, il, tg_grid, gw0, gw1, gw2, gw3);
                dinf_v41_iq1s_decode16_tg(((device const block_iq1_s *)ur) + ibl, il, tg_grid, uw0, uw1, uw2, uw3);
            }
            const size_t col_off = size_t(ib16) * 16u;
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                const uint kk = min(k, count - 1u);
                device const float * yp = input + size_t(token_ids[offset + kk]) * k_dim + col_off;
                const float4 y0 = float4(yp[0],  yp[1],  yp[2],  yp[3]);
                const float4 y1 = float4(yp[4],  yp[5],  yp[6],  yp[7]);
                const float4 y2 = float4(yp[8],  yp[9],  yp[10], yp[11]);
                const float4 y3 = float4(yp[12], yp[13], yp[14], yp[15]);
                sg_acc[k] += dot(y0, gw0) + dot(y1, gw1) + dot(y2, gw2) + dot(y3, gw3);
                su_acc[k] += dot(y0, uw0) + dot(y1, uw1) + dot(y2, uw2) + dot(y3, uw3);
            }
        }
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            const float vg = simd_sum(sg_acc[k]);
            const float vu = simd_sum(su_acc[k]);
            if (lane == 0u && k < count) {
                const float gc = min(max(vg, bounds.x), bounds.y);
                const float uc = min(max(vu, bounds.z), bounds.w);
                output[size_t(offset + k) * out_dim + row] = (gc / (1.0f + exp(-gc))) * uc;
            }
        }
    }
}

typedef decltype(dinf_v41_batch_experts_gu_swiglu<1u>) dinf_v41_batch_exp_gu_fn;
typedef decltype(dinf_v41_batch_experts_gu_swiglu_iq1<0u>) dinf_v41_batch_exp_gu_iq1_fn;
template [[host_name("dinf_v41_batch_experts_gu_swiglu_iq1m")]] kernel dinf_v41_batch_exp_gu_iq1_fn
    dinf_v41_batch_experts_gu_swiglu_iq1<0u>;
template [[host_name("dinf_v41_batch_experts_gu_swiglu_iq2xxs")]] kernel dinf_v41_batch_exp_gu_fn
    dinf_v41_batch_experts_gu_swiglu<1u>;
template [[host_name("dinf_v41_batch_experts_gu_swiglu_iq2xs")]] kernel dinf_v41_batch_exp_gu_fn
    dinf_v41_batch_experts_gu_swiglu<2u>;
template [[host_name("dinf_v41_batch_experts_gu_swiglu_iq1s")]] kernel dinf_v41_batch_exp_gu_iq1_fn
    dinf_v41_batch_experts_gu_swiglu_iq1<3u>;
template [[host_name("dinf_v41_batch_experts_gu_swiglu_q2k")]] kernel dinf_v41_batch_exp_gu_fn
    dinf_v41_batch_experts_gu_swiglu<4u>;

// Zero-SMEM, zero-barrier batched down projection for IQ2_XXS / IQ2_XS / Q2_K.
template <uint KIND>
kernel void dinf_v41_batch_experts_down(
        constant uint64_t * w_addrs [[buffer(0)]], // [num_experts]
        device const float * input [[buffer(1)]],  // [total_rows, k_dim] in group order
        device float * output [[buffer(2)]],       // [total_rows, out_dim]
        constant uint2 * group_meta [[buffer(3)]], // [num_experts] = (offset, count)
        constant uint4 & geom [[buffer(4)]],       // (k_dim, out_dim, row_bytes, num_experts)
        uint2 group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint k_dim = geom.x;
    const uint out_dim = geom.y;
    const uint row_bytes = geom.z;
    const uint num_experts = geom.w;
    const uint exp_idx = group.y;
    const uint first_row = (group.x * 4u + uint(sg)) * 4u;
    if (exp_idx >= num_experts || first_row >= out_dim) {
        return;
    }
    const uint2 meta = group_meta[exp_idx];
    const uint offset = meta.x;
    const uint count = meta.y;
    if (count == 0u) {
        return;
    }
    device const uchar * wd = (device const uchar *)w_addrs[exp_idx];
    const uint nb16 = k_dim / 16u;
    const float post_scale = (KIND == 4u) ? 1.0f : 0.25f;

    const bool v1 = (first_row + 1u) < out_dim;
    const bool v2 = (first_row + 2u) < out_dim;
    const bool v3 = (first_row + 3u) < out_dim;

    if (count == 1u) {
        device const float * inp = input + size_t(offset) * k_dim;
        if (KIND == 4u) {
            const uint sub_grp = uint(lane) >> 3u; // 0..3 -> 4 rows per SIMD group
            const uint iq = uint(lane) & 7u;
            const uint row = first_row + sub_grp;
            if (row < out_dim) {
                device const block_q2_K * wrow =
                    (device const block_q2_K *)(wd + size_t(row) * row_bytes);
                const uint half128 = iq >> 2u;
                const uint is_odd16 = (iq >> 1u) & 1u;
                const uint lo_hi8 = iq & 1u;
                const uint q_off = iq << 3u;
                const uint y_sub = half128 * 128u + is_odd16 * 16u + lo_hi8 * 8u;
                device const float * inp_sub = inp + y_sub;
                const uint nb = k_dim / 256u;
                float s0 = 0.0f;
                for (uint ibl = 0u; ibl < nb; ++ibl) {
                    s0 += dinf_v41_q2k_hq32_dot_f32(
                        wrow + ibl, half128, is_odd16, q_off, inp_sub + size_t(ibl) * 256u);
                }
                s0 += simd_shuffle_xor(s0, 4u);
                s0 += simd_shuffle_xor(s0, 2u);
                s0 += simd_shuffle_xor(s0, 1u);
                if (iq == 0u) {
                    output[size_t(offset) * out_dim + row] = s0;
                }
            }
            return;
        }
        device const uchar * r0 = wd + size_t(first_row) * row_bytes;
        device const uchar * r1 = v1 ? (wd + size_t(first_row + 1u) * row_bytes) : r0;
        device const uchar * r2 = v2 ? (wd + size_t(first_row + 2u) * row_bytes) : r0;
        device const uchar * r3 = v3 ? (wd + size_t(first_row + 3u) * row_bytes) : r0;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint ib16 = uint(lane); ib16 < nb16; ib16 += 32u) {
            device const float * yp = inp + size_t(ib16) * 16u;
            const float4 y0 = float4(yp[0],  yp[1],  yp[2],  yp[3]);
            const float4 y1 = float4(yp[4],  yp[5],  yp[6],  yp[7]);
            const float4 y2 = float4(yp[8],  yp[9],  yp[10], yp[11]);
            const float4 y3 = float4(yp[12], yp[13], yp[14], yp[15]);
            const uint ibl = ib16 >> 4u;
            const uint il = ib16 & 15u;
            if (KIND == 1u) {
                s0 += dinf_v41_iq2xxs_sub16_dot(((device const block_iq2_xxs *)r0) + ibl, il, y0, y1, y2, y3);
                if (v1) s1 += dinf_v41_iq2xxs_sub16_dot(((device const block_iq2_xxs *)r1) + ibl, il, y0, y1, y2, y3);
                if (v2) s2 += dinf_v41_iq2xxs_sub16_dot(((device const block_iq2_xxs *)r2) + ibl, il, y0, y1, y2, y3);
                if (v3) s3 += dinf_v41_iq2xxs_sub16_dot(((device const block_iq2_xxs *)r3) + ibl, il, y0, y1, y2, y3);
            } else if (KIND == 4u) {
                const float sumy16 = dot((y0 + y1) + (y2 + y3), float4(1.0f));
                s0 += dinf_v41_q2k_sub16_dot(((device const block_q2_K *)r0) + ibl, il, y0, y1, y2, y3, sumy16);
                if (v1) s1 += dinf_v41_q2k_sub16_dot(((device const block_q2_K *)r1) + ibl, il, y0, y1, y2, y3, sumy16);
                if (v2) s2 += dinf_v41_q2k_sub16_dot(((device const block_q2_K *)r2) + ibl, il, y0, y1, y2, y3, sumy16);
                if (v3) s3 += dinf_v41_q2k_sub16_dot(((device const block_q2_K *)r3) + ibl, il, y0, y1, y2, y3, sumy16);
            } else {
                s0 += dinf_v41_iq2xs_sub16_dot(((device const block_iq2_xs *)r0) + ibl, il, y0, y1, y2, y3);
                if (v1) s1 += dinf_v41_iq2xs_sub16_dot(((device const block_iq2_xs *)r1) + ibl, il, y0, y1, y2, y3);
                if (v2) s2 += dinf_v41_iq2xs_sub16_dot(((device const block_iq2_xs *)r2) + ibl, il, y0, y1, y2, y3);
                if (v3) s3 += dinf_v41_iq2xs_sub16_dot(((device const block_iq2_xs *)r3) + ibl, il, y0, y1, y2, y3);
            }
        }
        s0 = simd_sum(s0) * post_scale;
        if (v1) s1 = simd_sum(s1) * post_scale;
        if (v2) s2 = simd_sum(s2) * post_scale;
        if (v3) s3 = simd_sum(s3) * post_scale;
        if (lane == 0u) {
            device float * dst = output + size_t(offset) * out_dim + first_row;
            dst[0] = s0;
            if (v1) dst[1] = s1;
            if (v2) dst[2] = s2;
            if (v3) dst[3] = s3;
        }
        return;
    }

    const uint n_rows = min(4u, out_dim - first_row);
    if (KIND == 4u) {
        // Vectorized 8-lane-per-row weight-reusing Q2_K batch down for count = 2..=8:
        // 4 sub-groups/SG handle 4 rows in parallel while broadcasting identical token vectors.
        const uint sub_grp = uint(lane) >> 3u; // 0..3 -> 4 rows per SIMD group
        const uint iq = uint(lane) & 7u;
        const uint row = first_row + sub_grp;
        if (row >= out_dim) {
            return;
        }
        device const block_q2_K * wrow =
            (device const block_q2_K *)(wd + size_t(row) * row_bytes);
        const uint half128 = iq >> 2u;
        const uint is_odd16 = (iq >> 1u) & 1u;
        const uint lo_hi8 = iq & 1u;
        const uint q_off = iq << 3u;
        const uint y_sub = half128 * 128u + is_odd16 * 16u + lo_hi8 * 8u;
        const uint nb = k_dim / 256u;
        const float4 ones = float4(1.0f);

        if (count == 2u) {
            device const float * p0 = input + size_t(offset) * k_dim + y_sub;
            device const float * p1 = input + size_t(offset + 1u) * k_dim + y_sub;
            float a0 = 0.0f, a1 = 0.0f;
            for (uint ibl = 0u; ibl < nb; ++ibl) {
                device const block_q2_K * xr = wrow + ibl;
                const uint2 sc8 = *(device const packed_uint2 *)(xr->scales + 8u * half128);
                const uint2 qv = *(device const packed_uint2 *)(xr->qs + q_off);
                const half2 dm = *(device const packed_half2 *)(&xr->d);
                const uchar4 sl = as_type<uchar4>(sc8.x);
                const uchar4 sh = as_type<uchar4>(sc8.y);
                const uchar4 sc4 = is_odd16 ? uchar4(sl.y, sl.w, sh.y, sh.w)
                                            : uchar4(sl.x, sl.z, sh.x, sh.z);
                const float4 dl = float(dm.x) * float4(sc4 & uchar4(0x0Fu));
                const float4 ml = float(dm.y) * float4(sc4 >> uchar4(4u));
                const size_t blk_off = size_t(ibl) * 256u;
                #pragma unroll
                for (uint sub = 0u; sub < 4u; ++sub) {
                    const uint shf = sub * 2u;
                    const uint y_off = sub * 32u;
                    const float4 qa = float4(as_type<uchar4>((qv.x >> shf) & 0x03030303u));
                    const float4 qb = float4(as_type<uchar4>((qv.y >> shf) & 0x03030303u));
                    const float4 x0 = *(device const float4 *)(p0 + blk_off + y_off);
                    const float4 x1 = *(device const float4 *)(p0 + blk_off + y_off + 4u);
                    a0 += fma(dl[sub], dot(x0, qa) + dot(x1, qb), -ml[sub] * dot(x0 + x1, ones));
                    const float4 z0 = *(device const float4 *)(p1 + blk_off + y_off);
                    const float4 z1 = *(device const float4 *)(p1 + blk_off + y_off + 4u);
                    a1 += fma(dl[sub], dot(z0, qa) + dot(z1, qb), -ml[sub] * dot(z0 + z1, ones));
                }
            }
            a0 += simd_shuffle_xor(a0, 4u); a0 += simd_shuffle_xor(a0, 2u); a0 += simd_shuffle_xor(a0, 1u);
            a1 += simd_shuffle_xor(a1, 4u); a1 += simd_shuffle_xor(a1, 2u); a1 += simd_shuffle_xor(a1, 1u);
            if (iq == 0u) {
                output[size_t(offset) * out_dim + row] = a0;
                output[size_t(offset + 1u) * out_dim + row] = a1;
            }
            return;
        }
        if (count <= 4u) {
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint ibl = 0u; ibl < nb; ++ibl) {
                device const block_q2_K * xr = wrow + ibl;
                const uint2 sc8 = *(device const packed_uint2 *)(xr->scales + 8u * half128);
                const uint2 qv = *(device const packed_uint2 *)(xr->qs + q_off);
                const half2 dm = *(device const packed_half2 *)(&xr->d);
                const uchar4 sl = as_type<uchar4>(sc8.x);
                const uchar4 sh = as_type<uchar4>(sc8.y);
                const uchar4 sc4 = is_odd16 ? uchar4(sl.y, sl.w, sh.y, sh.w)
                                            : uchar4(sl.x, sl.z, sh.x, sh.z);
                const float4 dl = float(dm.x) * float4(sc4 & uchar4(0x0Fu));
                const float4 ml = float(dm.y) * float4(sc4 >> uchar4(4u));
                const size_t blk_off = size_t(ibl) * 256u + y_sub;
                #pragma unroll
                for (uint sub = 0u; sub < 4u; ++sub) {
                    const uint shf = sub * 2u;
                    const uint y_off = sub * 32u;
                    const float4 qa = float4(as_type<uchar4>((qv.x >> shf) & 0x03030303u));
                    const float4 qb = float4(as_type<uchar4>((qv.y >> shf) & 0x03030303u));
                    #pragma unroll
                    for (uint k = 0u; k < 4u; ++k) {
                        const uint kk = min(k, count - 1u);
                        device const float * pk = input + size_t(offset + kk) * k_dim + blk_off + y_off;
                        const float4 ya = *(device const float4 *)(pk);
                        const float4 yb = *(device const float4 *)(pk + 4u);
                        acc[k] += fma(dl[sub], dot(ya, qa) + dot(yb, qb), -ml[sub] * dot(ya + yb, ones));
                    }
                }
            }
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                float v = acc[k];
                v += simd_shuffle_xor(v, 4u); v += simd_shuffle_xor(v, 2u); v += simd_shuffle_xor(v, 1u);
                if (iq == 0u && k < count) {
                    output[size_t(offset + k) * out_dim + row] = v;
                }
            }
            return;
        }
        {
            float acc[8];
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) { acc[k] = 0.0f; }
            for (uint ibl = 0u; ibl < nb; ++ibl) {
                device const block_q2_K * xr = wrow + ibl;
                const uint2 sc8 = *(device const packed_uint2 *)(xr->scales + 8u * half128);
                const uint2 qv = *(device const packed_uint2 *)(xr->qs + q_off);
                const half2 dm = *(device const packed_half2 *)(&xr->d);
                const uchar4 sl = as_type<uchar4>(sc8.x);
                const uchar4 sh = as_type<uchar4>(sc8.y);
                const uchar4 sc4 = is_odd16 ? uchar4(sl.y, sl.w, sh.y, sh.w)
                                            : uchar4(sl.x, sl.z, sh.x, sh.z);
                const float4 dl = float(dm.x) * float4(sc4 & uchar4(0x0Fu));
                const float4 ml = float(dm.y) * float4(sc4 >> uchar4(4u));
                const size_t blk_off = size_t(ibl) * 256u + y_sub;
                #pragma unroll
                for (uint sub = 0u; sub < 4u; ++sub) {
                    const uint shf = sub * 2u;
                    const uint y_off = sub * 32u;
                    const float4 qa = float4(as_type<uchar4>((qv.x >> shf) & 0x03030303u));
                    const float4 qb = float4(as_type<uchar4>((qv.y >> shf) & 0x03030303u));
                    #pragma unroll
                    for (uint k = 0u; k < 8u; ++k) {
                        const uint kk = min(k, count - 1u);
                        device const float * pk = input + size_t(offset + kk) * k_dim + blk_off + y_off;
                        const float4 ya = *(device const float4 *)(pk);
                        const float4 yb = *(device const float4 *)(pk + 4u);
                        acc[k] += fma(dl[sub], dot(ya, qa) + dot(yb, qb), -ml[sub] * dot(ya + yb, ones));
                    }
                }
            }
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                float v = acc[k];
                v += simd_shuffle_xor(v, 4u); v += simd_shuffle_xor(v, 2u); v += simd_shuffle_xor(v, 1u);
                if (iq == 0u && k < count) {
                    output[size_t(offset + k) * out_dim + row] = v;
                }
            }
            return;
        }
    }
    if (count == 2u) {
        const size_t t0_off = size_t(offset) * k_dim;
        const size_t t1_off = size_t(offset + 1u) * k_dim;
        for (uint dr = 0u; dr < n_rows; ++dr) {
            const uint row = first_row + dr;
            device const uchar * rr = wd + size_t(row) * row_bytes;
            float a0 = 0.0f, a1 = 0.0f;
            for (uint ib16 = uint(lane); ib16 < nb16; ib16 += 32u) {
                const uint ibl = ib16 >> 4u;
                const uint il = ib16 & 15u;
                float4 w0, w1, w2, w3;
                if (KIND == 1u) {
                    dinf_v41_iq2xxs_decode16(((device const block_iq2_xxs *)rr) + ibl, il, w0, w1, w2, w3);
                } else if (KIND == 4u) {
                    dinf_v41_q2k_decode16(((device const block_q2_K *)rr) + ibl, il, w0, w1, w2, w3);
                } else {
                    dinf_v41_iq2xs_decode16(((device const block_iq2_xs *)rr) + ibl, il, w0, w1, w2, w3);
                }
                const size_t col_off = size_t(ib16) * 16u;
                device const float * p0 = input + t0_off + col_off;
                const float4 x0 = float4(p0[0], p0[1], p0[2], p0[3]);
                const float4 x1 = float4(p0[4], p0[5], p0[6], p0[7]);
                const float4 x2 = float4(p0[8], p0[9], p0[10], p0[11]);
                const float4 x3 = float4(p0[12], p0[13], p0[14], p0[15]);
                a0 += dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
                device const float * p1 = input + t1_off + col_off;
                const float4 z0 = float4(p1[0], p1[1], p1[2], p1[3]);
                const float4 z1 = float4(p1[4], p1[5], p1[6], p1[7]);
                const float4 z2 = float4(p1[8], p1[9], p1[10], p1[11]);
                const float4 z3 = float4(p1[12], p1[13], p1[14], p1[15]);
                a1 += dot(z0, w0) + dot(z1, w1) + dot(z2, w2) + dot(z3, w3);
            }
            a0 = simd_sum(a0) * post_scale;
            a1 = simd_sum(a1) * post_scale;
            if (lane == 0u) {
                output[size_t(offset) * out_dim + row] = a0;
                output[size_t(offset + 1u) * out_dim + row] = a1;
            }
        }
        return;
    }

    if (count <= 4u) {
        for (uint dr = 0u; dr < n_rows; ++dr) {
            const uint row = first_row + dr;
            device const uchar * rr = wd + size_t(row) * row_bytes;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint ib16 = uint(lane); ib16 < nb16; ib16 += 32u) {
                const uint ibl = ib16 >> 4u;
                const uint il = ib16 & 15u;
                float4 w0, w1, w2, w3;
                if (KIND == 1u) {
                    dinf_v41_iq2xxs_decode16(((device const block_iq2_xxs *)rr) + ibl, il, w0, w1, w2, w3);
                } else if (KIND == 4u) {
                    dinf_v41_q2k_decode16(((device const block_q2_K *)rr) + ibl, il, w0, w1, w2, w3);
                } else {
                    dinf_v41_iq2xs_decode16(((device const block_iq2_xs *)rr) + ibl, il, w0, w1, w2, w3);
                }
                const size_t col_off = size_t(ib16) * 16u;
                #pragma unroll
                for (uint k = 0u; k < 4u; ++k) {
                    const uint kk = min(k, count - 1u);
                    device const float * yp = input + size_t(offset + kk) * k_dim + col_off;
                    const float4 y0 = float4(yp[0],  yp[1],  yp[2],  yp[3]);
                    const float4 y1 = float4(yp[4],  yp[5],  yp[6],  yp[7]);
                    const float4 y2 = float4(yp[8],  yp[9],  yp[10], yp[11]);
                    const float4 y3 = float4(yp[12], yp[13], yp[14], yp[15]);
                    acc[k] += dot(y0, w0) + dot(y1, w1) + dot(y2, w2) + dot(y3, w3);
                }
            }
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                const float v = simd_sum(acc[k]) * post_scale;
                if (lane == 0u && k < count) {
                    output[size_t(offset + k) * out_dim + row] = v;
                }
            }
        }
        return;
    }

    for (uint dr = 0u; dr < n_rows; ++dr) {
        const uint row = first_row + dr;
        device const uchar * rr = wd + size_t(row) * row_bytes;
        float acc[8];
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            acc[k] = 0.0f;
        }
        for (uint ib16 = uint(lane); ib16 < nb16; ib16 += 32u) {
            const uint ibl = ib16 >> 4u;
            const uint il = ib16 & 15u;
            float4 w0, w1, w2, w3;
            if (KIND == 1u) {
                dinf_v41_iq2xxs_decode16(((device const block_iq2_xxs *)rr) + ibl, il, w0, w1, w2, w3);
            } else if (KIND == 4u) {
                dinf_v41_q2k_decode16(((device const block_q2_K *)rr) + ibl, il, w0, w1, w2, w3);
            } else {
                dinf_v41_iq2xs_decode16(((device const block_iq2_xs *)rr) + ibl, il, w0, w1, w2, w3);
            }
            const size_t col_off = size_t(ib16) * 16u;
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                const uint kk = min(k, count - 1u);
                device const float * yp = input + size_t(offset + kk) * k_dim + col_off;
                const float4 y0 = float4(yp[0],  yp[1],  yp[2],  yp[3]);
                const float4 y1 = float4(yp[4],  yp[5],  yp[6],  yp[7]);
                const float4 y2 = float4(yp[8],  yp[9],  yp[10], yp[11]);
                const float4 y3 = float4(yp[12], yp[13], yp[14], yp[15]);
                acc[k] += dot(y0, w0) + dot(y1, w1) + dot(y2, w2) + dot(y3, w3);
            }
        }
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            const float v = simd_sum(acc[k]) * post_scale;
            if (lane == 0u && k < count) {
                output[size_t(offset + k) * out_dim + row] = v;
            }
        }
    }
}

// Batched down projection for IQ1_M / IQ1_S staging iq1s_grid_gpu in threadgroup SRAM.
template <uint KIND>
kernel void dinf_v41_batch_experts_down_iq1(
        constant uint64_t * w_addrs [[buffer(0)]], // [num_experts]
        device const float * input [[buffer(1)]],  // [total_rows, k_dim] in group order
        device float * output [[buffer(2)]],       // [total_rows, out_dim]
        constant uint2 * group_meta [[buffer(3)]], // [num_experts] = (offset, count)
        constant uint4 & geom [[buffer(4)]],       // (k_dim, out_dim, row_bytes, num_experts)
        uint2 group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint k_dim = geom.x;
    const uint out_dim = geom.y;
    const uint row_bytes = geom.z;
    const uint num_experts = geom.w;
    const uint exp_idx = group.y;
    if (exp_idx >= num_experts) {
        return;
    }
    const uint2 meta = group_meta[exp_idx];
    const uint offset = meta.x;
    const uint count = meta.y;
    if (count == 0u) {
        return;
    }
    threadgroup uint32_t tg_grid[2048u];
    {
        const uint tid = uint(sg) * 32u + uint(lane);
        threadgroup uint4 * tg4 = (threadgroup uint4 *)tg_grid;
        constant uint4 * src4 = (constant uint4 *)iq1s_grid_gpu;
        #pragma unroll
        for (uint i = tid; i < 512u; i += 128u) {
            tg4[i] = src4[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint first_row = (group.x * 4u + uint(sg)) * 4u;
    if (first_row >= out_dim) {
        return;
    }
    device const uchar * wd = (device const uchar *)w_addrs[exp_idx];
    const uint nb16 = k_dim / 16u;

    const bool v1 = (first_row + 1u) < out_dim;
    const bool v2 = (first_row + 2u) < out_dim;
    const bool v3 = (first_row + 3u) < out_dim;

    if (count == 1u) {
        device const float * inp = input + size_t(offset) * k_dim;
        device const uchar * r0 = wd + size_t(first_row) * row_bytes;
        device const uchar * r1 = v1 ? (wd + size_t(first_row + 1u) * row_bytes) : r0;
        device const uchar * r2 = v2 ? (wd + size_t(first_row + 2u) * row_bytes) : r0;
        device const uchar * r3 = v3 ? (wd + size_t(first_row + 3u) * row_bytes) : r0;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint ib16 = uint(lane); ib16 < nb16; ib16 += 32u) {
            device const float * yp = inp + size_t(ib16) * 16u;
            const float4 y0 = float4(yp[0],  yp[1],  yp[2],  yp[3]);
            const float4 y1 = float4(yp[4],  yp[5],  yp[6],  yp[7]);
            const float4 y2 = float4(yp[8],  yp[9],  yp[10], yp[11]);
            const float4 y3 = float4(yp[12], yp[13], yp[14], yp[15]);
            const uint ibl = ib16 >> 4u;
            const uint il = ib16 & 15u;
            if (KIND == 0u) {
                const float4 ones = float4(1.0f);
                const float2 sumy = float2(dot(y0 + y1, ones), dot(y2 + y3, ones));
                s0 += dinf_v41_iq1m_sub16_dot_tg(((device const block_iq1_m *)r0) + ibl, il, tg_grid, y0, y1, y2, y3, sumy);
                if (v1) s1 += dinf_v41_iq1m_sub16_dot_tg(((device const block_iq1_m *)r1) + ibl, il, tg_grid, y0, y1, y2, y3, sumy);
                if (v2) s2 += dinf_v41_iq1m_sub16_dot_tg(((device const block_iq1_m *)r2) + ibl, il, tg_grid, y0, y1, y2, y3, sumy);
                if (v3) s3 += dinf_v41_iq1m_sub16_dot_tg(((device const block_iq1_m *)r3) + ibl, il, tg_grid, y0, y1, y2, y3, sumy);
            } else {
                const float sumy16 = dot(y0 + y1 + y2 + y3, float4(1.0f));
                s0 += dinf_v41_iq1s_sub16_dot_tg(((device const block_iq1_s *)r0) + ibl, il, tg_grid, y0, y1, y2, y3, sumy16);
                if (v1) s1 += dinf_v41_iq1s_sub16_dot_tg(((device const block_iq1_s *)r1) + ibl, il, tg_grid, y0, y1, y2, y3, sumy16);
                if (v2) s2 += dinf_v41_iq1s_sub16_dot_tg(((device const block_iq1_s *)r2) + ibl, il, tg_grid, y0, y1, y2, y3, sumy16);
                if (v3) s3 += dinf_v41_iq1s_sub16_dot_tg(((device const block_iq1_s *)r3) + ibl, il, tg_grid, y0, y1, y2, y3, sumy16);
            }
        }
        s0 = simd_sum(s0);
        if (v1) s1 = simd_sum(s1);
        if (v2) s2 = simd_sum(s2);
        if (v3) s3 = simd_sum(s3);
        if (lane == 0u) {
            device float * dst = output + size_t(offset) * out_dim + first_row;
            dst[0] = s0;
            if (v1) dst[1] = s1;
            if (v2) dst[2] = s2;
            if (v3) dst[3] = s3;
        }
        return;
    }

    const uint n_rows = min(4u, out_dim - first_row);
    if (count == 2u) {
        const size_t t0_off = size_t(offset) * k_dim;
        const size_t t1_off = size_t(offset + 1u) * k_dim;
        for (uint dr = 0u; dr < n_rows; ++dr) {
            const uint row = first_row + dr;
            device const uchar * rr = wd + size_t(row) * row_bytes;
            float a0 = 0.0f, a1 = 0.0f;
            for (uint ib16 = uint(lane); ib16 < nb16; ib16 += 32u) {
                const uint ibl = ib16 >> 4u;
                const uint il = ib16 & 15u;
                float4 w0, w1, w2, w3;
                if (KIND == 0u) {
                    dinf_v41_iq1m_decode16_tg(((device const block_iq1_m *)rr) + ibl, il, tg_grid, w0, w1, w2, w3);
                } else {
                    dinf_v41_iq1s_decode16_tg(((device const block_iq1_s *)rr) + ibl, il, tg_grid, w0, w1, w2, w3);
                }
                const size_t col_off = size_t(ib16) * 16u;
                device const float * p0 = input + t0_off + col_off;
                const float4 x0 = float4(p0[0], p0[1], p0[2], p0[3]);
                const float4 x1 = float4(p0[4], p0[5], p0[6], p0[7]);
                const float4 x2 = float4(p0[8], p0[9], p0[10], p0[11]);
                const float4 x3 = float4(p0[12], p0[13], p0[14], p0[15]);
                a0 += dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3);
                device const float * p1 = input + t1_off + col_off;
                const float4 z0 = float4(p1[0], p1[1], p1[2], p1[3]);
                const float4 z1 = float4(p1[4], p1[5], p1[6], p1[7]);
                const float4 z2 = float4(p1[8], p1[9], p1[10], p1[11]);
                const float4 z3 = float4(p1[12], p1[13], p1[14], p1[15]);
                a1 += dot(z0, w0) + dot(z1, w1) + dot(z2, w2) + dot(z3, w3);
            }
            a0 = simd_sum(a0);
            a1 = simd_sum(a1);
            if (lane == 0u) {
                output[size_t(offset) * out_dim + row] = a0;
                output[size_t(offset + 1u) * out_dim + row] = a1;
            }
        }
        return;
    }

    if (count <= 4u) {
        for (uint dr = 0u; dr < n_rows; ++dr) {
            const uint row = first_row + dr;
            device const uchar * rr = wd + size_t(row) * row_bytes;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint ib16 = uint(lane); ib16 < nb16; ib16 += 32u) {
                const uint ibl = ib16 >> 4u;
                const uint il = ib16 & 15u;
                float4 w0, w1, w2, w3;
                if (KIND == 0u) {
                    dinf_v41_iq1m_decode16_tg(((device const block_iq1_m *)rr) + ibl, il, tg_grid, w0, w1, w2, w3);
                } else {
                    dinf_v41_iq1s_decode16_tg(((device const block_iq1_s *)rr) + ibl, il, tg_grid, w0, w1, w2, w3);
                }
                const size_t col_off = size_t(ib16) * 16u;
                #pragma unroll
                for (uint k = 0u; k < 4u; ++k) {
                    const uint kk = min(k, count - 1u);
                    device const float * yp = input + size_t(offset + kk) * k_dim + col_off;
                    const float4 y0 = float4(yp[0],  yp[1],  yp[2],  yp[3]);
                    const float4 y1 = float4(yp[4],  yp[5],  yp[6],  yp[7]);
                    const float4 y2 = float4(yp[8],  yp[9],  yp[10], yp[11]);
                    const float4 y3 = float4(yp[12], yp[13], yp[14], yp[15]);
                    acc[k] += dot(y0, w0) + dot(y1, w1) + dot(y2, w2) + dot(y3, w3);
                }
            }
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                const float v = simd_sum(acc[k]);
                if (lane == 0u && k < count) {
                    output[size_t(offset + k) * out_dim + row] = v;
                }
            }
        }
        return;
    }

    for (uint dr = 0u; dr < n_rows; ++dr) {
        const uint row = first_row + dr;
        device const uchar * rr = wd + size_t(row) * row_bytes;
        float acc[8];
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            acc[k] = 0.0f;
        }
        for (uint ib16 = uint(lane); ib16 < nb16; ib16 += 32u) {
            const uint ibl = ib16 >> 4u;
            const uint il = ib16 & 15u;
            float4 w0, w1, w2, w3;
            if (KIND == 0u) {
                dinf_v41_iq1m_decode16_tg(((device const block_iq1_m *)rr) + ibl, il, tg_grid, w0, w1, w2, w3);
            } else {
                dinf_v41_iq1s_decode16_tg(((device const block_iq1_s *)rr) + ibl, il, tg_grid, w0, w1, w2, w3);
            }
            const size_t col_off = size_t(ib16) * 16u;
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                const uint kk = min(k, count - 1u);
                device const float * yp = input + size_t(offset + kk) * k_dim + col_off;
                const float4 y0 = float4(yp[0],  yp[1],  yp[2],  yp[3]);
                const float4 y1 = float4(yp[4],  yp[5],  yp[6],  yp[7]);
                const float4 y2 = float4(yp[8],  yp[9],  yp[10], yp[11]);
                const float4 y3 = float4(yp[12], yp[13], yp[14], yp[15]);
                acc[k] += dot(y0, w0) + dot(y1, w1) + dot(y2, w2) + dot(y3, w3);
            }
        }
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            const float v = simd_sum(acc[k]);
            if (lane == 0u && k < count) {
                output[size_t(offset + k) * out_dim + row] = v;
            }
        }
    }
}

typedef decltype(dinf_v41_batch_experts_down<1u>) dinf_v41_batch_exp_down_fn;
typedef decltype(dinf_v41_batch_experts_down_iq1<0u>) dinf_v41_batch_exp_down_iq1_fn;
template [[host_name("dinf_v41_batch_experts_down_iq1m")]] kernel dinf_v41_batch_exp_down_iq1_fn
    dinf_v41_batch_experts_down_iq1<0u>;
template [[host_name("dinf_v41_batch_experts_down_iq2xxs")]] kernel dinf_v41_batch_exp_down_fn
    dinf_v41_batch_experts_down<1u>;
template [[host_name("dinf_v41_batch_experts_down_iq2xs")]] kernel dinf_v41_batch_exp_down_fn
    dinf_v41_batch_experts_down<2u>;
template [[host_name("dinf_v41_batch_experts_down_iq1s")]] kernel dinf_v41_batch_exp_down_iq1_fn
    dinf_v41_batch_experts_down_iq1<3u>;
template [[host_name("dinf_v41_batch_experts_down_q2k")]] kernel dinf_v41_batch_exp_down_fn
    dinf_v41_batch_experts_down<4u>;

// -----------------------------------------------------------------------------
// Fast zero-SMEM, zero-barrier Q8_0 decode kernels (single-token and 2..=8 batch)
// for Maya-XS resident projections: mv, grouped output-A, and paired shared SwiGLU.
// -----------------------------------------------------------------------------

template <bool ROUND_BF16>
kernel void dinf_v41_q8_mv(
        device const uchar * weights [[buffer(0)]],
        device const float * input [[buffer(1)]],
        device float * output [[buffer(2)]],
        constant uint & k_dim [[buffer(3)]],
        constant uint & out_dim [[buffer(4)]],
        constant uint & total_rows [[buffer(5)]],
        constant uint & weight_row_bytes [[buffer(6)]],
        uint2 group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint token = group.y;
    const uint ix = uint(lane) >> 2u;
    const uint il = uint(lane) & 3u;
    const uint nb = k_dim / 32u;
    device const float * inp = input + size_t(token) * k_dim;
    if (out_dim <= 8192u) {
        // N_DST = 2 (4 rows/TG) with 8-byte ushort4 weight loads for optimal occupancy on cold DRAM.
        const uint first_row = (group.x * 2u + uint(sg)) * 2u;
        if (first_row >= out_dim || token >= total_rows) {
            return;
        }
        const bool has_row1 = (first_row + 1u) < out_dim;
        device const block_q8_0 * x0 =
            (device const block_q8_0 *)(weights + size_t(first_row) * weight_row_bytes);
        device const block_q8_0 * x1 =
            has_row1 ? (device const block_q8_0 *)(weights + size_t(first_row + 1u) * weight_row_bytes) : x0;
        float s0 = 0.0f, s1 = 0.0f;
        for (uint ib = ix; ib < nb; ib += 8u) {
            device const float * yp = inp + size_t(ib) * 32u + il * 8u;
            const float4 y0 = *(device const float4 *)(yp);
            const float4 y1 = *(device const float4 *)(yp + 4);
            const ushort4 q0 = *(device const packed_ushort4 *)(x0[ib].qs + il * 8u);
            s0 += (dot(y0, float4(as_type<char4>(q0.xy))) +
                   dot(y1, float4(as_type<char4>(q0.zw)))) * float(x0[ib].d);
            if (has_row1) {
                const ushort4 q1 = *(device const packed_ushort4 *)(x1[ib].qs + il * 8u);
                s1 += (dot(y0, float4(as_type<char4>(q1.xy))) +
                       dot(y1, float4(as_type<char4>(q1.zw)))) * float(x1[ib].d);
            }
        }
        s0 = simd_sum(s0);
        if (has_row1) s1 = simd_sum(s1);
        if (lane == 0u) {
            device float * dst = output + size_t(token) * out_dim + first_row;
            dst[0] = ROUND_BF16 ? dinf_v41_bf16(s0) : s0;
            if (has_row1) dst[1] = ROUND_BF16 ? dinf_v41_bf16(s1) : s1;
        }
        return;
    }

    // N_DST = 4 (8 rows/TG) for large projections (qb 32768x1280, output_head 129280x5120):
    // 4x activation reuse + 4 concurrent DRAM row streams per SIMD group + 8-byte ushort4 loads.
    const uint first_row = (group.x * 2u + uint(sg)) * 4u;
    if (first_row >= out_dim || token >= total_rows) {
        return;
    }
    const bool v1 = (first_row + 1u) < out_dim;
    const bool v2 = (first_row + 2u) < out_dim;
    const bool v3 = (first_row + 3u) < out_dim;

    device const block_q8_0 * x0 =
        (device const block_q8_0 *)(weights + size_t(first_row) * weight_row_bytes);
    device const block_q8_0 * x1 =
        v1 ? (device const block_q8_0 *)(weights + size_t(first_row + 1u) * weight_row_bytes) : x0;
    device const block_q8_0 * x2 =
        v2 ? (device const block_q8_0 *)(weights + size_t(first_row + 2u) * weight_row_bytes) : x0;
    device const block_q8_0 * x3 =
        v3 ? (device const block_q8_0 *)(weights + size_t(first_row + 3u) * weight_row_bytes) : x0;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint ib = ix; ib < nb; ib += 8u) {
        device const float * yp = inp + size_t(ib) * 32u + il * 8u;
        const float4 y0 = *(device const float4 *)(yp);
        const float4 y1 = *(device const float4 *)(yp + 4);

        const ushort4 q0 = *(device const packed_ushort4 *)(x0[ib].qs + il * 8u);
        s0 += (dot(y0, float4(as_type<char4>(q0.xy))) +
               dot(y1, float4(as_type<char4>(q0.zw)))) * float(x0[ib].d);
        if (v1) {
            const ushort4 q1 = *(device const packed_ushort4 *)(x1[ib].qs + il * 8u);
            s1 += (dot(y0, float4(as_type<char4>(q1.xy))) +
                   dot(y1, float4(as_type<char4>(q1.zw)))) * float(x1[ib].d);
        }
        if (v2) {
            const ushort4 q2 = *(device const packed_ushort4 *)(x2[ib].qs + il * 8u);
            s2 += (dot(y0, float4(as_type<char4>(q2.xy))) +
                   dot(y1, float4(as_type<char4>(q2.zw)))) * float(x2[ib].d);
        }
        if (v3) {
            const ushort4 q3 = *(device const packed_ushort4 *)(x3[ib].qs + il * 8u);
            s3 += (dot(y0, float4(as_type<char4>(q3.xy))) +
                   dot(y1, float4(as_type<char4>(q3.zw)))) * float(x3[ib].d);
        }
    }

    s0 = simd_sum(s0);
    if (v1) s1 = simd_sum(s1);
    if (v2) s2 = simd_sum(s2);
    if (v3) s3 = simd_sum(s3);
    if (lane == 0u) {
        device float * dst = output + size_t(token) * out_dim + first_row;
        dst[0] = ROUND_BF16 ? dinf_v41_bf16(s0) : s0;
        if (v1) dst[1] = ROUND_BF16 ? dinf_v41_bf16(s1) : s1;
        if (v2) dst[2] = ROUND_BF16 ? dinf_v41_bf16(s2) : s2;
        if (v3) dst[3] = ROUND_BF16 ? dinf_v41_bf16(s3) : s3;
    }
}

typedef decltype(dinf_v41_q8_mv<false>) dinf_v41_q8_mv_fn;
template [[host_name("dinf_v41_q8_mv")]] kernel dinf_v41_q8_mv_fn dinf_v41_q8_mv<false>;
template [[host_name("dinf_v41_q8_mv_bf16")]] kernel dinf_v41_q8_mv_fn dinf_v41_q8_mv<true>;

template <bool ROUND_BF16, uint N_TOK>
kernel void dinf_v41_q8_mv_batch(
        device const uchar * weights [[buffer(0)]],
        device const float * input [[buffer(1)]],
        device float * output [[buffer(2)]],
        constant uint & k_dim [[buffer(3)]],
        constant uint & out_dim [[buffer(4)]],
        constant uint & total_rows [[buffer(5)]],
        constant uint & weight_row_bytes [[buffer(6)]],
        uint group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint ix = uint(lane) >> 2u;
    const uint il = uint(lane) & 3u;
    const uint nb = k_dim / 32u;

    if (N_TOK == 8u) {
        const uint first_row = (group * 2u + uint(sg)) * 2u;
        if (first_row >= out_dim) {
            return;
        }
        const bool has_row1 = (first_row + 1u) < out_dim;
        device const block_q8_0 * x0 =
            (device const block_q8_0 *)(weights + size_t(first_row) * weight_row_bytes);
        device const block_q8_0 * x1 =
            has_row1 ? (device const block_q8_0 *)(weights + size_t(first_row + 1u) * weight_row_bytes) : x0;

        float s0[8];
        float s1[8];
        #pragma unroll
        for (uint t = 0u; t < 8u; ++t) {
            s0[t] = 0.0f;
            s1[t] = 0.0f;
        }
        for (uint ib = ix; ib < nb; ib += 8u) {
            device const int8_t * qs0 = x0[ib].qs + il * 8u;
            const float d0 = float(x0[ib].d);
            const ushort4 q0 = *(device const packed_ushort4 *)(qs0);
            const float4 fw0a = float4(as_type<char4>(q0.xy)) * d0;
            const float4 fw0b = float4(as_type<char4>(q0.zw)) * d0;

            float4 fw1a = float4(0.0f), fw1b = float4(0.0f);
            if (has_row1) {
                device const int8_t * qs1 = x1[ib].qs + il * 8u;
                const float d1 = float(x1[ib].d);
                const ushort4 q1 = *(device const packed_ushort4 *)(qs1);
                fw1a = float4(as_type<char4>(q1.xy)) * d1;
                fw1b = float4(as_type<char4>(q1.zw)) * d1;
            }
            const size_t base_col = size_t(ib) * 32u + il * 8u;
            #pragma unroll
            for (uint t = 0u; t < 8u; ++t) {
                const uint tt = min(t, total_rows - 1u);
                device const float * yp = input + size_t(tt) * k_dim + base_col;
                const float4 y0 = float4(*(device const packed_float4 *)(yp));
                const float4 y1 = float4(*(device const packed_float4 *)(yp + 4));
                s0[t] += dot(y0, fw0a) + dot(y1, fw0b);
                if (has_row1) {
                    s1[t] += dot(y0, fw1a) + dot(y1, fw1b);
                }
            }
        }
        #pragma unroll
        for (uint t = 0u; t < 8u; ++t) {
            const float v0 = simd_sum(s0[t]);
            const float v1 = has_row1 ? simd_sum(s1[t]) : 0.0f;
            if (lane == 0u && t < total_rows) {
                device float * dst = output + size_t(t) * out_dim + first_row;
                dst[0] = ROUND_BF16 ? dinf_v41_bf16(v0) : v0;
                if (has_row1) {
                    dst[1] = ROUND_BF16 ? dinf_v41_bf16(v1) : v1;
                }
            }
        }
        return;
    }

    const uint row = group * 2u + uint(sg);
    if (row >= out_dim) {
        return;
    }
    device const block_q8_0 * xr =
        (device const block_q8_0 *)(weights + size_t(row) * weight_row_bytes);

    float sum[N_TOK];
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        sum[t] = 0.0f;
    }

    for (uint ib = ix; ib < nb; ib += 8u) {
        device const int8_t * qs = xr[ib].qs + il * 8u;
        const float d = float(xr[ib].d);
        const ushort4 qv = *(device const packed_ushort4 *)(qs);
        const float4 fw0 = float4(as_type<char4>(qv.xy)) * d;
        const float4 fw1 = float4(as_type<char4>(qv.zw)) * d;
        const size_t base_col = size_t(ib) * 32u + il * 8u;
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            const uint tt = min(t, total_rows - 1u);
            device const float * yp = input + size_t(tt) * k_dim + base_col;
            const float4 y0 = float4(*(device const packed_float4 *)(yp));
            const float4 y1 = float4(*(device const packed_float4 *)(yp + 4));
            sum[t] += dot(y0, fw0) + dot(y1, fw1);
        }
    }

    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        const float v = simd_sum(sum[t]);
        if (lane == 0u && t < total_rows) {
            output[size_t(t) * out_dim + row] = ROUND_BF16 ? dinf_v41_bf16(v) : v;
        }
    }
}

typedef decltype(dinf_v41_q8_mv_batch<false, 2u>) dinf_v41_q8_mv_batch_fn;
template [[host_name("dinf_v41_q8_mv_batch2")]] kernel dinf_v41_q8_mv_batch_fn
    dinf_v41_q8_mv_batch<false, 2u>;
template [[host_name("dinf_v41_q8_mv_batch2_bf16")]] kernel dinf_v41_q8_mv_batch_fn
    dinf_v41_q8_mv_batch<true, 2u>;
template [[host_name("dinf_v41_q8_mv_batch4")]] kernel dinf_v41_q8_mv_batch_fn
    dinf_v41_q8_mv_batch<false, 4u>;
template [[host_name("dinf_v41_q8_mv_batch4_bf16")]] kernel dinf_v41_q8_mv_batch_fn
    dinf_v41_q8_mv_batch<true, 4u>;
template [[host_name("dinf_v41_q8_mv_batch8")]] kernel dinf_v41_q8_mv_batch_fn
    dinf_v41_q8_mv_batch<false, 8u>;
template [[host_name("dinf_v41_q8_mv_batch8_bf16")]] kernel dinf_v41_q8_mv_batch_fn
    dinf_v41_q8_mv_batch<true, 8u>;

// Single-token grouped Q8_0 matvec (output-A): N_DST = 2 (4 rows/TG -> 2048 TGs)
// with 8-byte ushort4 weight loads.
kernel void dinf_v41_q8_grouped_mv_bf16(
        device const uchar * weights [[buffer(0)]],
        device const float * input [[buffer(1)]],
        device float * output [[buffer(2)]],
        constant uint & k_dim [[buffer(3)]],
        constant uint & out_dim [[buffer(4)]],
        constant uint & rows_per_group [[buffer(5)]],
        constant uint & weight_row_bytes [[buffer(6)]],
        uint group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint first_row = (group * 2u + uint(sg)) * 2u;
    if (first_row >= out_dim) {
        return;
    }
    const bool has_row1 = (first_row + 1u) < out_dim;
    const uint grp0 = first_row / rows_per_group;
    const uint grp1 = has_row1 ? ((first_row + 1u) / rows_per_group) : grp0;

    device const block_q8_0 * x0 =
        (device const block_q8_0 *)(weights + size_t(first_row) * weight_row_bytes);
    device const block_q8_0 * x1 =
        has_row1 ? (device const block_q8_0 *)(weights + size_t(first_row + 1u) * weight_row_bytes) : x0;

    const uint ix = uint(lane) >> 2u;
    const uint il = uint(lane) & 3u;
    const uint nb = k_dim / 32u;
    device const float * inp0 = input + size_t(grp0) * k_dim;
    device const float * inp1 = input + size_t(grp1) * k_dim;

    float s0 = 0.0f, s1 = 0.0f;
    if (grp0 == grp1) {
        for (uint ib = ix; ib < nb; ib += 8u) {
            device const float * yp = inp0 + size_t(ib) * 32u + il * 8u;
            const float4 y0 = *(device const float4 *)(yp);
            const float4 y1 = *(device const float4 *)(yp + 4);
            const ushort4 q0 = *(device const packed_ushort4 *)(x0[ib].qs + il * 8u);
            s0 += (dot(y0, float4(as_type<char4>(q0.xy))) +
                   dot(y1, float4(as_type<char4>(q0.zw)))) * float(x0[ib].d);
            if (has_row1) {
                const ushort4 q1 = *(device const packed_ushort4 *)(x1[ib].qs + il * 8u);
                s1 += (dot(y0, float4(as_type<char4>(q1.xy))) +
                       dot(y1, float4(as_type<char4>(q1.zw)))) * float(x1[ib].d);
            }
        }
    } else {
        for (uint ib = ix; ib < nb; ib += 8u) {
            const size_t col = size_t(ib) * 32u + il * 8u;
            const float4 y0 = *(device const float4 *)(inp0 + col);
            const float4 y1 = *(device const float4 *)(inp0 + col + 4);
            const ushort4 q0 = *(device const packed_ushort4 *)(x0[ib].qs + il * 8u);
            s0 += (dot(y0, float4(as_type<char4>(q0.xy))) +
                   dot(y1, float4(as_type<char4>(q0.zw)))) * float(x0[ib].d);
            const float4 z0 = *(device const float4 *)(inp1 + col);
            const float4 z1 = *(device const float4 *)(inp1 + col + 4);
            const ushort4 q1 = *(device const packed_ushort4 *)(x1[ib].qs + il * 8u);
            s1 += (dot(z0, float4(as_type<char4>(q1.xy))) +
                   dot(z1, float4(as_type<char4>(q1.zw)))) * float(x1[ib].d);
        }
    }

    s0 = simd_sum(s0);
    if (has_row1) s1 = simd_sum(s1);
    if (lane == 0u) {
        output[first_row] = dinf_v41_bf16(s0);
        if (has_row1) output[first_row + 1u] = dinf_v41_bf16(s1);
    }
}

template <uint N_TOK>
kernel void dinf_v41_q8_grouped_mv_batch_bf16(
        device const uchar * weights [[buffer(0)]],
        device const float * input [[buffer(1)]],
        device float * output [[buffer(2)]],
        constant uint * meta [[buffer(3)]], // (k_dim, out_dim, rows_per_group, groups, total_rows, row_bytes)
        uint group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint k_dim = meta[0];
    const uint out_dim = meta[1];
    const uint rows_per_group = meta[2];
    const uint num_groups = meta[3];
    const uint total_rows = meta[4];
    const uint weight_row_bytes = meta[5];

    const uint ix = uint(lane) >> 2u;
    const uint il = uint(lane) & 3u;
    const uint nb = k_dim / 32u;
    const size_t token_stride = size_t(num_groups) * k_dim;

    if (N_TOK == 8u) {
        const uint first_row = (group * 2u + uint(sg)) * 2u;
        if (first_row >= out_dim) {
            return;
        }
        const bool has_row1 = (first_row + 1u) < out_dim;
        const uint g = first_row / rows_per_group;
        const size_t group_off = size_t(g) * k_dim;
        device const block_q8_0 * x0 =
            (device const block_q8_0 *)(weights + size_t(first_row) * weight_row_bytes);
        device const block_q8_0 * x1 =
            has_row1 ? (device const block_q8_0 *)(weights + size_t(first_row + 1u) * weight_row_bytes) : x0;

        float s0[8];
        float s1[8];
        #pragma unroll
        for (uint t = 0u; t < 8u; ++t) {
            s0[t] = 0.0f;
            s1[t] = 0.0f;
        }
        for (uint ib = ix; ib < nb; ib += 8u) {
            device const int8_t * qs0 = x0[ib].qs + il * 8u;
            const float d0 = float(x0[ib].d);
            const ushort4 q0 = *(device const packed_ushort4 *)(qs0);
            const float4 fw0a = float4(as_type<char4>(q0.xy)) * d0;
            const float4 fw0b = float4(as_type<char4>(q0.zw)) * d0;

            float4 fw1a = float4(0.0f), fw1b = float4(0.0f);
            if (has_row1) {
                device const int8_t * qs1 = x1[ib].qs + il * 8u;
                const float d1 = float(x1[ib].d);
                const ushort4 q1 = *(device const packed_ushort4 *)(qs1);
                fw1a = float4(as_type<char4>(q1.xy)) * d1;
                fw1b = float4(as_type<char4>(q1.zw)) * d1;
            }
            const size_t col_off = group_off + size_t(ib) * 32u + il * 8u;
            #pragma unroll
            for (uint t = 0u; t < 8u; ++t) {
                const uint tt = min(t, total_rows - 1u);
                device const float * yp = input + size_t(tt) * token_stride + col_off;
                const float4 y0 = float4(*(device const packed_float4 *)(yp));
                const float4 y1 = float4(*(device const packed_float4 *)(yp + 4));
                s0[t] += dot(y0, fw0a) + dot(y1, fw0b);
                if (has_row1) {
                    s1[t] += dot(y0, fw1a) + dot(y1, fw1b);
                }
            }
        }
        #pragma unroll
        for (uint t = 0u; t < 8u; ++t) {
            const float v0 = simd_sum(s0[t]);
            const float v1 = has_row1 ? simd_sum(s1[t]) : 0.0f;
            if (lane == 0u && t < total_rows) {
                device float * dst = output + size_t(t) * out_dim + first_row;
                dst[0] = dinf_v41_bf16(v0);
                if (has_row1) {
                    dst[1] = dinf_v41_bf16(v1);
                }
            }
        }
        return;
    }

    const uint row = group * 2u + uint(sg);
    if (row >= out_dim) {
        return;
    }
    const uint g = row / rows_per_group;
    device const block_q8_0 * xr =
        (device const block_q8_0 *)(weights + size_t(row) * weight_row_bytes);
    const size_t group_off = size_t(g) * k_dim;

    float sum[N_TOK];
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        sum[t] = 0.0f;
    }

    for (uint ib = ix; ib < nb; ib += 8u) {
        device const int8_t * qs = xr[ib].qs + il * 8u;
        const float d = float(xr[ib].d);
        const ushort4 qv = *(device const packed_ushort4 *)(qs);
        const float4 fw0 = float4(as_type<char4>(qv.xy)) * d;
        const float4 fw1 = float4(as_type<char4>(qv.zw)) * d;
        const size_t col_off = group_off + size_t(ib) * 32u + il * 8u;
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            const uint tt = min(t, total_rows - 1u);
            device const float * yp = input + size_t(tt) * token_stride + col_off;
            const float4 y0 = float4(*(device const packed_float4 *)(yp));
            const float4 y1 = float4(*(device const packed_float4 *)(yp + 4));
            sum[t] += dot(y0, fw0) + dot(y1, fw1);
        }
    }

    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        const float v = simd_sum(sum[t]);
        if (lane == 0u && t < total_rows) {
            output[size_t(t) * out_dim + row] = dinf_v41_bf16(v);
        }
    }
}

typedef decltype(dinf_v41_q8_grouped_mv_batch_bf16<2u>) dinf_v41_q8_grp_batch_fn;
template [[host_name("dinf_v41_q8_grouped_mv_batch2_bf16")]] kernel dinf_v41_q8_grp_batch_fn
    dinf_v41_q8_grouped_mv_batch_bf16<2u>;
template [[host_name("dinf_v41_q8_grouped_mv_batch4_bf16")]] kernel dinf_v41_q8_grp_batch_fn
    dinf_v41_q8_grouped_mv_batch_bf16<4u>;
template [[host_name("dinf_v41_q8_grouped_mv_batch8_bf16")]] kernel dinf_v41_q8_grp_batch_fn
    dinf_v41_q8_grouped_mv_batch_bf16<8u>;

// Single-token paired Q8_0 shared gate + up + BF16 clamped SwiGLU (NSG=2, N_DST=2 -> 4 rows/SG weight reuse, 8-byte ushort4 loads).
kernel void dinf_v41_q8_pair_swiglu_bf16(
        device const uchar * w_gate [[buffer(0)]],
        device const uchar * w_up [[buffer(1)]],
        device const float * input [[buffer(2)]],
        device float * output [[buffer(3)]],
        constant uint4 & geom [[buffer(4)]],    // (k_dim, out_dim, row_bytes, total_rows)
        constant float4 & bounds [[buffer(5)]], // (-inf, 10, -10, 10)
        uint group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint k_dim = geom.x;
    const uint out_dim = geom.y;
    const uint weight_row_bytes = geom.z;
    const uint first_row = (group * 2u + uint(sg)) * 2u;
    if (first_row >= out_dim) {
        return;
    }
    const bool has_row1 = (first_row + 1u) < out_dim;

    device const block_q8_0 * g0 =
        (device const block_q8_0 *)(w_gate + size_t(first_row) * weight_row_bytes);
    device const block_q8_0 * u0 =
        (device const block_q8_0 *)(w_up + size_t(first_row) * weight_row_bytes);
    device const block_q8_0 * g1 =
        has_row1 ? (device const block_q8_0 *)(w_gate + size_t(first_row + 1u) * weight_row_bytes) : g0;
    device const block_q8_0 * u1 =
        has_row1 ? (device const block_q8_0 *)(w_up + size_t(first_row + 1u) * weight_row_bytes) : u0;

    const uint ix = uint(lane) >> 2u;
    const uint il = uint(lane) & 3u;
    const uint nb = k_dim / 32u;

    float sg0 = 0.0f, su0 = 0.0f;
    float sg1 = 0.0f, su1 = 0.0f;
    for (uint ib = ix; ib < nb; ib += 8u) {
        device const float * yp = input + size_t(ib) * 32u + il * 8u;
        const float4 y0 = *(device const float4 *)(yp);
        const float4 y1 = *(device const float4 *)(yp + 4);

        const ushort4 qg0 = *(device const packed_ushort4 *)(g0[ib].qs + il * 8u);
        sg0 += (dot(y0, float4(as_type<char4>(qg0.xy))) +
                dot(y1, float4(as_type<char4>(qg0.zw)))) * float(g0[ib].d);
        const ushort4 qu0 = *(device const packed_ushort4 *)(u0[ib].qs + il * 8u);
        su0 += (dot(y0, float4(as_type<char4>(qu0.xy))) +
                dot(y1, float4(as_type<char4>(qu0.zw)))) * float(u0[ib].d);
        if (has_row1) {
            const ushort4 qg1 = *(device const packed_ushort4 *)(g1[ib].qs + il * 8u);
            sg1 += (dot(y0, float4(as_type<char4>(qg1.xy))) +
                    dot(y1, float4(as_type<char4>(qg1.zw)))) * float(g1[ib].d);
            const ushort4 qu1 = *(device const packed_ushort4 *)(u1[ib].qs + il * 8u);
            su1 += (dot(y0, float4(as_type<char4>(qu1.xy))) +
                    dot(y1, float4(as_type<char4>(qu1.zw)))) * float(u1[ib].d);
        }
    }

    sg0 = simd_sum(sg0);
    su0 = simd_sum(su0);
    if (has_row1) {
        sg1 = simd_sum(sg1);
        su1 = simd_sum(su1);
    }
    if (lane == 0u) {
        const float gc0 = min(max(dinf_v41_bf16(sg0), bounds.x), bounds.y);
        const float uc0 = min(max(dinf_v41_bf16(su0), bounds.z), bounds.w);
        output[first_row] = dinf_v41_bf16((gc0 / (1.0f + exp(-gc0))) * uc0);
        if (has_row1) {
            const float gc1 = min(max(dinf_v41_bf16(sg1), bounds.x), bounds.y);
            const float uc1 = min(max(dinf_v41_bf16(su1), bounds.z), bounds.w);
            output[first_row + 1u] = dinf_v41_bf16((gc1 / (1.0f + exp(-gc1))) * uc1);
        }
    }
}

template <uint N_TOK>
kernel void dinf_v41_q8_pair_swiglu_batch_bf16(
        device const uchar * w_gate [[buffer(0)]],
        device const uchar * w_up [[buffer(1)]],
        device const float * input [[buffer(2)]],
        device float * output [[buffer(3)]],
        constant uint4 & geom [[buffer(4)]],    // (k_dim, out_dim, row_bytes, total_rows)
        constant float4 & bounds [[buffer(5)]], // (-inf, 10, -10, 10)
        uint group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint k_dim = geom.x;
    const uint out_dim = geom.y;
    const uint weight_row_bytes = geom.z;
    const uint total_rows = geom.w;
    const uint row = group * 2u + uint(sg);
    if (row >= out_dim) {
        return;
    }

    device const block_q8_0 * xg =
        (device const block_q8_0 *)(w_gate + size_t(row) * weight_row_bytes);
    device const block_q8_0 * xu =
        (device const block_q8_0 *)(w_up + size_t(row) * weight_row_bytes);
    const uint ix = uint(lane) >> 2u;
    const uint il = uint(lane) & 3u;
    const uint nb = k_dim / 32u;

    float sum_g[N_TOK];
    float sum_u[N_TOK];
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        sum_g[t] = 0.0f;
        sum_u[t] = 0.0f;
    }

    for (uint ib = ix; ib < nb; ib += 8u) {
        device const int8_t * qg = xg[ib].qs + il * 8u;
        const float dg = float(xg[ib].d);
        const ushort4 qg_v = *(device const packed_ushort4 *)(qg);
        const float4 gw0 = float4(as_type<char4>(qg_v.xy)) * dg;
        const float4 gw1 = float4(as_type<char4>(qg_v.zw)) * dg;

        device const int8_t * qu = xu[ib].qs + il * 8u;
        const float du = float(xu[ib].d);
        const ushort4 qu_v = *(device const packed_ushort4 *)(qu);
        const float4 uw0 = float4(as_type<char4>(qu_v.xy)) * du;
        const float4 uw1 = float4(as_type<char4>(qu_v.zw)) * du;

        const size_t base_col = size_t(ib) * 32u + il * 8u;
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            const uint tt = min(t, total_rows - 1u);
            device const float * yp = input + size_t(tt) * k_dim + base_col;
            const float4 y0 = float4(yp[0], yp[1], yp[2], yp[3]);
            const float4 y1 = float4(yp[4], yp[5], yp[6], yp[7]);
            sum_g[t] += dot(y0, gw0) + dot(y1, gw1);
            sum_u[t] += dot(y0, uw0) + dot(y1, uw1);
        }
    }

    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        const float vg = simd_sum(sum_g[t]);
        const float vu = simd_sum(sum_u[t]);
        if (lane == 0u && t < total_rows) {
            const float g = min(max(dinf_v41_bf16(vg), bounds.x), bounds.y);
            const float u = min(max(dinf_v41_bf16(vu), bounds.z), bounds.w);
            output[size_t(t) * out_dim + row] = dinf_v41_bf16((g / (1.0f + exp(-g))) * u);
        }
    }
}

typedef decltype(dinf_v41_q8_pair_swiglu_batch_bf16<2u>) dinf_v41_q8_pair_swiglu_batch_fn;
template [[host_name("dinf_v41_q8_pair_swiglu_batch2_bf16")]] kernel dinf_v41_q8_pair_swiglu_batch_fn
    dinf_v41_q8_pair_swiglu_batch_bf16<2u>;
template [[host_name("dinf_v41_q8_pair_swiglu_batch4_bf16")]] kernel dinf_v41_q8_pair_swiglu_batch_fn
    dinf_v41_q8_pair_swiglu_batch_bf16<4u>;
template [[host_name("dinf_v41_q8_pair_swiglu_batch8_bf16")]] kernel dinf_v41_q8_pair_swiglu_batch_fn
    dinf_v41_q8_pair_swiglu_batch_bf16<8u>;
