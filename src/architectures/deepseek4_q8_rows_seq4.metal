// Exact-F32 attention-prefill Q8 rows_seq4 port, audreyt/ds4
// 0dff39f91721bcf3472813c6d2bebf9353df2a1a, metal/dense.metal:505-587.
// Attribution and MIT license: deepseek41/NOTICE and LICENSE-MIT.
// Up to 8 tokens share loaded Q8 weights in registers while keeping the exact
// per-row/per-token F32 reduction tree of dinf_dsv41_q8_f32_nsg4.
kernel void dinf_dsv41_q8_f32_rows_seq4(
        device const uchar *weights [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *output [[buffer(2)]],
        constant uint &k_dim [[buffer(3)]],
        constant uint &out_dim [[buffer(4)]],
        constant uint &total_rows [[buffer(5)]],
        constant uint &weight_row_bytes [[buffer(6)]],
        uint group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[4][8][4];
    const uint groups_per_batch = (out_dim + 3u) / 4u;
    const uint row0 = (group % groups_per_batch) * 4u;
    const uint token0 = (group / groups_per_batch) * 8u;
    if (token0 >= total_rows) return;
    const uint ntok = min(8u, total_rows - token0);
    const uint ix = lane / 4u, il = lane % 4u;

    float sum[4][8];
    for (ushort r = 0; r < 4; ++r) {
        for (ushort tk = 0; tk < 8; ++tk) {
            sum[r][tk] = 0.0f;
        }
    }

    const uint nb = k_dim / 32u;
    for (uint ib = uint(sg) * 8u + ix; ib < nb; ib += 32u) {
        float ds[4];
        int8_t q[4][8];
        for (ushort r = 0; r < 4; ++r) {
            if (row0 + r < out_dim) {
                device const block_q8_0 *blocks =
                    (device const block_q8_0 *)(weights + size_t(row0 + r) * weight_row_bytes);
                device const int8_t *qs = blocks[ib].qs + il * 8u;
                ds[r] = float(blocks[ib].d);
                for (ushort i = 0; i < 8; ++i) q[r][i] = qs[i];
            }
        }
        const uint k_off = ib * 32u + il * 8u;
        for (ushort tk = 0; tk < 8; ++tk) {
            if (tk < ntok) {
                device const float *inp = input + size_t(token0 + tk) * k_dim + k_off;
                float yl[8];
                for (ushort i = 0; i < 8; ++i) yl[i] = inp[i];
                for (ushort r = 0; r < 4; ++r) {
                    if (row0 + r < out_dim) {
                        float sumq = 0.0f;
                        for (ushort i = 0; i < 8; ++i) sumq += float(q[r][i]) * yl[i];
                        sum[r][tk] += sumq * ds[r];
                    }
                }
            }
        }
    }

    for (ushort r = 0; r < 4; ++r) {
        for (ushort tk = 0; tk < 8; ++tk) {
            if (tk < ntok) {
                const float s = simd_sum(sum[r][tk]);
                if (lane == 0) partial[r][tk][sg] = s;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        for (ushort r = 0; r < 4; ++r) {
            if (row0 + r < out_dim) {
                for (ushort tk = 0; tk < 8; ++tk) {
                    if (tk < ntok) {
                        const float total = simd_sum(lane < 4u ? partial[r][tk][lane] : 0.0f);
                        if (lane == 0) output[(token0 + tk) * out_dim + row0 + r] = total;
                    }
                }
            }
        }
    }
}
