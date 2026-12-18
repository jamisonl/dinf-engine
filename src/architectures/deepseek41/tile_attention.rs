//! Whole-tile Maya attention for prompt tiles: one dispatch computes every
//! row's sink softmax over its raw window and selected compressed rows.
//!
//! Row `t` of a tile at absolute position `base + t` attends to the raw rows
//! `max(0, p - 127)..=p` (taken from an extended window holding the
//! `raw_prev` rows before the tile followed by the tile's own rows) and then
//! to its selected compressed rows, matching the row path's key order. Keys
//! double as values. Each row reads only its own keys, so results do not
//! depend on how a prompt is split into tiles. Output is BF16-rounded, as the
//! row path's `heads` returns it.
use anyhow::{Context, Result, ensure};
#[cfg_attr(not(target_os = "macos"), allow(unused_imports))]
use candle_core::{DType, Device, Tensor};

/// Most selected compressed rows per query, matching `select_scores`.
pub(super) const MAX_SELECTED: usize = 512;
/// Raw window length, matching `DeepSeek41Cache::append_raw`.
pub(super) const RAW_WINDOW: usize = 128;
const HEADS: usize = 64;
const WIDTH: usize = 512;

/// Per-row selection for one owner within a tile: `ids` holds every row's
/// selected compressed-row indices back to back (F32, as `ops::topk` returns
/// them); `rows[2 * t]` is row `t`'s offset into `ids` and `rows[2 * t + 1]`
/// its count.
#[derive(Clone)]
pub(super) struct TileSelection {
    pub ids: Option<Tensor>,
    pub rows: Vec<u32>,
}

/// `q` `[T * 64, 512]` (roped), `raw` `[raw_prev + T, 512]`, `compressed`
/// `[N, 512]` holding every row's visible prefix, `sinks` `[64]`. Returns
/// BF16 heads `[T * 64, 512]` before the inverse RoPE.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn forward(
    q: &Tensor,
    raw: &Tensor,
    raw_prev: usize,
    compressed: Option<&Tensor>,
    selection: Option<&TileSelection>,
    sinks: &Tensor,
) -> Result<Tensor> {
    forward_impl(q, raw, raw_prev, compressed, selection, sinks, None)
}

/// Fused tile attention with forward Q-RoPE folded into the Q F32->F16 cast
/// and inverse head-RoPE folded into the output epilogue. Eliminates two
/// full `[T * 64, 512]` RoPE passes on Apple10/Metal4 devices.
#[allow(clippy::too_many_arguments)]
pub(super) fn forward_with_rope(
    q: &Tensor,
    raw: &Tensor,
    raw_prev: usize,
    compressed: Option<&Tensor>,
    selection: Option<&TileSelection>,
    sinks: &Tensor,
    rope: &super::math::Rope,
    first_pos: u32,
) -> Result<Tensor> {
    forward_impl(
        q,
        raw,
        raw_prev,
        compressed,
        selection,
        sinks,
        Some((rope, first_pos)),
    )
}

fn forward_impl(
    q: &Tensor,
    raw: &Tensor,
    raw_prev: usize,
    compressed: Option<&Tensor>,
    selection: Option<&TileSelection>,
    sinks: &Tensor,
    rope: Option<(&super::math::Rope, u32)>,
) -> Result<Tensor> {
    let tokens = raw
        .dim(0)?
        .checked_sub(raw_prev)
        .context("tile attention raw window shorter than its prefix")?;
    ensure!(
        tokens > 0
            && raw_prev < RAW_WINDOW
            && q.dims() == [tokens * HEADS, WIDTH]
            && raw.dims()[1] == WIDTH
            && sinks.dims() == [HEADS],
        "invalid tile attention geometry"
    );
    if let Some(selection) = selection {
        ensure!(
            selection.rows.len() == 2 * tokens
                && compressed.is_some_and(|c| c.rank() == 2 && c.dims()[1] == WIDTH)
                && selection
                    .rows
                    .chunks_exact(2)
                    .all(|r| r[1] as usize <= MAX_SELECTED),
            "invalid tile attention selection"
        );
        let total: u32 = selection.rows.chunks_exact(2).map(|r| r[1]).sum();
        ensure!(
            selection.ids.as_ref().map_or(0, |i| i.elem_count()) >= total as usize,
            "tile attention selection ids are shorter than their counts"
        );
    }
    #[cfg(target_os = "macos")]
    if q.device().is_metal() {
        return metal::forward(q, raw, raw_prev, tokens, compressed, selection, sinks, rope);
    }
    if let Some((rope, first)) = rope {
        let q_roped = rope.apply_rows(q, first, HEADS, 1, false, false)?;
        let heads = reference(
            &q_roped, raw, raw_prev, tokens, compressed, selection, sinks,
        )?;
        return Ok(rope.apply_rows(&heads, first, HEADS, 1, true, true)?);
    }
    reference(q, raw, raw_prev, tokens, compressed, selection, sinks)
}

/// Plain F32 implementation of the same math, for CPU devices and tests.
fn reference(
    q: &Tensor,
    raw: &Tensor,
    raw_prev: usize,
    tokens: usize,
    compressed: Option<&Tensor>,
    selection: Option<&TileSelection>,
    sinks: &Tensor,
) -> Result<Tensor> {
    let device = q.device().clone();
    let q = q.flatten_all()?.to_vec1::<f32>()?;
    let raw = raw.flatten_all()?.to_vec1::<f32>()?;
    let compressed = compressed
        .map(|c| c.flatten_all()?.to_vec1::<f32>())
        .transpose()?;
    let ids = selection
        .and_then(|s| s.ids.as_ref())
        .map(|i| i.flatten_all()?.to_vec1::<f32>())
        .transpose()?
        .unwrap_or_default();
    let sinks = sinks.to_vec1::<f32>()?;
    let scale = (1.0 / (WIDTH as f64).sqrt()) as f32;
    let mut out = vec![0f32; tokens * HEADS * WIDTH];
    for t in 0..tokens {
        let end = raw_prev + t + 1;
        let start = end.saturating_sub(RAW_WINDOW);
        let mut keys: Vec<&[f32]> = (start..end)
            .map(|r| &raw[r * WIDTH..(r + 1) * WIDTH])
            .collect();
        if let Some(selection) = selection {
            let (offset, count) = (selection.rows[2 * t], selection.rows[2 * t + 1]);
            let compressed = compressed.as_ref().context("missing compressed rows")?;
            for &id in &ids[offset as usize..(offset + count) as usize] {
                let id = id as usize;
                keys.push(&compressed[id * WIDTH..(id + 1) * WIDTH]);
            }
        }
        for h in 0..HEADS {
            let query = &q[(t * HEADS + h) * WIDTH..(t * HEADS + h + 1) * WIDTH];
            let scores: Vec<f32> = keys
                .iter()
                .map(|k| query.iter().zip(*k).map(|(a, b)| a * b).sum::<f32>() * scale)
                .collect();
            let max = scores.iter().fold(sinks[h], |m, &s| m.max(s));
            let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum = exps.iter().sum::<f32>() + (sinks[h] - max).exp();
            let row = &mut out[(t * HEADS + h) * WIDTH..(t * HEADS + h + 1) * WIDTH];
            for (e, k) in exps.iter().zip(&keys) {
                for (o, v) in row.iter_mut().zip(*k) {
                    *o += e * v;
                }
            }
            for o in row.iter_mut() {
                *o = super::math::bf16_scalar(*o / sum);
            }
        }
    }
    Ok(Tensor::from_vec(out, (tokens * HEADS, WIDTH), &device)?)
}

#[cfg(target_os = "macos")]
mod metal {
    use super::*;
    use candle_core::{MetalStorage, Shape, Storage, backend::BackendStorage};
    use candle_metal_kernels::metal::{Buffer, ComputePipeline};
    use objc2_metal::{
        MTLCompileOptions, MTLComputePipelineState, MTLDevice, MTLGPUFamily, MTLLanguageVersion,
        MTLMathFloatingPointFunctions, MTLMathMode, MTLSize,
    };
    use std::collections::HashMap;
    use std::sync::{LazyLock, Mutex};

    // Metal 4 / Apple10 MPP FP16->F32 FlashAttention kernel:
    //   - Grid: (HEADS / 32 = 2, tokens, 1), 256 threads (8 SIMD groups) per TG.
    //   - BH=32, BK=64, DC=128 matching Apple10's fast MPP FlashAttention tiles.
    //   - Contiguous raw KV rows (up to 128) run directly from device memory with
    //     zero TG staging; gathered compressed rows stage [64, 128] half blocks
    //     (16 KiB) and reuse the last slice across Q*K^T and P*V.
    //   - Uses native exp2 softmax, ping-pong rescale flag, and cooperative
    //     tensor stores.
    const SOURCE_MPP: &str = r#"
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
struct TileArgs {
    uint raw_prev;
    uint raw_window;
    float scale;
    uint apply_inv_rope;
    uint first_pos;
    float frequencies[32];
};
struct QRopeCastArgs {
    uint count4;
    uint first_pos;
    float frequencies[32];
};
static inline float bf16r(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7f800000u) != 0x7f800000u)
        bits += 0x7fffu + ((bits >> 16u) & 1u);
    return as_type<float>(bits & 0xffff0000u);
}
static inline half4 f32_to_f16_clamped(float4 v) {
    return half4(clamp(v, float4(-65504.0f), float4(65504.0f)));
}

kernel void dinf_v41_cast_f32_f16_vec4(
        device const float4 *src [[buffer(0)]],
        device half4 *dst [[buffer(1)]],
        constant uint &count4 [[buffer(2)]],
        uint idx [[thread_position_in_grid]]) {
    if (idx < count4) {
        dst[idx] = f32_to_f16_clamped(src[idx]);
    }
}

// Fused forward tail-RoPE + F32->F16 conversion for Q [T * 64, 512].
kernel void dinf_v41_cast_q_rope_f16_vec4(
        device const float4 *src [[buffer(0)]],
        device half4 *dst [[buffer(1)]],
        constant QRopeCastArgs &a [[buffer(2)]],
        uint idx [[thread_position_in_grid]]) {
    if (idx >= a.count4) return;
    float4 v = src[idx];
    const uint col = (idx & 127u) << 2u;
    if (col >= 448u) {
        const uint row = idx >> 7u;
        const uint pos = a.first_pos + (row >> 6u);
        const uint p0 = (col - 448u) >> 1u;
        const uint p1 = p0 + 1u;
        const float t0 = float(pos) * a.frequencies[p0];
        const float co0 = precise::cos(t0);
        const float si0 = precise::sin(t0);
        const float re0 = v.x, im0 = v.y;
        v.x = bf16r(fma(re0, co0, -(im0 * si0)));
        v.y = bf16r(fma(im0, co0, re0 * si0));
        const float t1 = float(pos) * a.frequencies[p1];
        const float co1 = precise::cos(t1);
        const float si1 = precise::sin(t1);
        const float re1 = v.z, im1 = v.w;
        v.z = bf16r(fma(re1, co1, -(im1 * si1)));
        v.w = bf16r(fma(im1, co1, re1 * si1));
    }
    dst[idx] = f32_to_f16_clamped(v);
}

static inline void load_comp_slice(
        threadgroup half *K_tile,
        device const half *comp_half,
        threadgroup const uint *k_src,
        uint c_row_base,
        uint c_col,
        uint dc_off) {
    constexpr uint D = 512, DC = 128;
    #pragma unroll
    for (uint rp = 0; rp < 4; ++rp) {
        const uint kr = c_row_base + rp * 16u;
        const uint row_idx = k_src[kr];
        threadgroup ulong2 *dst16 = (threadgroup ulong2 *)(K_tile + kr * DC);
        if (row_idx != 0xffffffffu) {
            device const ulong2 *src16 = (device const ulong2 *)(
                comp_half + ulong(row_idx) * D + dc_off);
            dst16[c_col] = src16[c_col];
        } else {
            dst16[c_col] = ulong2(0ul);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void dinf_v41_tile_attention_mpp(
        device half *q_half [[buffer(0)]],
        device half *raw_half [[buffer(1)]],
        device const half *comp_half [[buffer(2)]],
        device const float *ids [[buffer(3)]],
        device const uint *sel [[buffer(4)]],
        device const float *sinks [[buffer(5)]],
        device float *out [[buffer(6)]],
        constant TileArgs &a [[buffer(7)]],
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr uint BH = 32, BK = 64, D = 512, DC = 128, PARTS = 8, COLS = 8;
    alignas(16) threadgroup half K_tile[BK * DC];
    threadgroup float S_tg[BH * BK];
    threadgroup half P_tg[BH * BK];
    threadgroup float alpha_tg[BH];
    threadgroup uint k_src[BK];
    threadgroup atomic_uint any_rescale[2];

    const uint t = group.y;
    const uint h0 = group.x * BH;
    const uint end = a.raw_prev + t + 1u;
    const uint start = end > a.raw_window ? end - a.raw_window : 0u;
    const uint nraw = end - start;
    const uint offset = sel[2u * t];
    const uint count = sel[2u * t + 1u];

    const uint row = tid / PARTS;  // 0..31
    const uint part = tid % PARTS; // 0..7
    const float scale_log2 = a.scale * M_LOG2E_F;
    float row_max = sinks[h0 + row] * M_LOG2E_F;
    float row_sum = 1.0f;
    if (tid == 0u) {
        atomic_store_explicit(&any_rescale[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&any_rescale[1], 0u, memory_order_relaxed);
    }

    device half *q_ptr = q_half + (ulong(t) * 64u + h0) * D;
    auto tQ = tensor(q_ptr, dextents<int32_t, 2>(int(D), int(BH)), array<int, 2>({1, int(D)}));
    auto q0 = tQ.slice(0, 0);
    auto q1 = tQ.slice(128, 0);
    auto q2 = tQ.slice(256, 0);
    auto q3 = tQ.slice(384, 0);

    auto tRaw = tensor(
        raw_half + ulong(start) * D,
        dextents<int32_t, 2>(int(D), int(nraw)),
        array<int, 2>({1, int(D)}));
    auto tK = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        K_tile, dextents<int32_t, 2>(int(DC), int(BK)));
    auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
        S_tg, dextents<int32_t, 2>(int(BK), int(BH)));
    auto tP = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        P_tg, dextents<int32_t, 2>(int(BK), int(BH)));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            int(BH), int(BK), int(DC), false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<8>> mm_qk;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            int(BH), int(DC), int(BK), false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<8>> mm_pv;

    auto o0 = mm_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tK), float>();
    auto o1 = mm_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tK), float>();
    auto o2 = mm_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tK), float>();
    auto o3 = mm_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tK), float>();
    for (ushort i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) o0[i] = 0.0f;
        if (o1.is_valid_element(i)) o1[i] = 0.0f;
        if (o2.is_valid_element(i)) o2[i] = 0.0f;
        if (o3.is_valid_element(i)) o3[i] = 0.0f;
    }

    uint rbuf = 0u;
    bool has_o = false;

    // Phase 1: Contiguous raw KV window directly from device memory (0 TG copies!).
    for (uint k0 = 0; k0 < nraw; k0 += BK, rbuf ^= 1u) {
        auto r0 = tRaw.slice(0, int(k0));
        auto r1 = tRaw.slice(128, int(k0));
        auto r2 = tRaw.slice(256, int(k0));
        auto r3 = tRaw.slice(384, int(k0));
        auto s_ct = mm_qk.template get_destination_cooperative_tensor<decltype(q0), decltype(r0), float>();
        for (ushort i = 0; i < s_ct.get_capacity(); ++i) {
            if (s_ct.is_valid_element(i)) s_ct[i] = 0.0f;
        }
        mm_qk.run(q0, r0, s_ct);
        mm_qk.run(q1, r1, s_ct);
        mm_qk.run(q2, r2, s_ct);
        mm_qk.run(q3, r3, s_ct);
        s_ct.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float vals[COLS];
        bool valid[COLS];
        float block_max = -INFINITY;
        threadgroup const float *srow = S_tg + row * BK + part * COLS;
        const bool all_valid = (k0 + BK <= nraw);
        if (all_valid) {
            #pragma unroll
            for (uint c = 0; c < COLS; ++c) {
                vals[c] = srow[c] * scale_log2;
                block_max = max(block_max, vals[c]);
            }
        } else {
            #pragma unroll
            for (uint c = 0; c < COLS; ++c) {
                const uint key = k0 + part * COLS + c;
                valid[c] = key < nraw;
                vals[c] = valid[c] ? srow[c] * scale_log2 : -INFINITY;
                block_max = max(block_max, vals[c]);
            }
        }
        block_max = max(block_max, simd_shuffle_xor(block_max, 4));
        block_max = max(block_max, simd_shuffle_xor(block_max, 2));
        block_max = max(block_max, simd_shuffle_xor(block_max, 1));
        const float new_max = max(row_max, block_max);
        const float alpha = exp2(row_max - new_max);
        if (part == 0u) {
            alpha_tg[row] = alpha;
            if (has_o && alpha != 1.0f) {
                atomic_store_explicit(&any_rescale[rbuf], 1u, memory_order_relaxed);
            }
        }
        if (tid == 0u) {
            atomic_store_explicit(&any_rescale[rbuf ^ 1u], 0u, memory_order_relaxed);
        }
        float block_sum = 0.0f;
        threadgroup half *prow = P_tg + row * BK + part * COLS;
        if (all_valid) {
            #pragma unroll
            for (uint c = 0; c < COLS; ++c) {
                const float p = exp2(vals[c] - new_max);
                block_sum += p;
                prow[c] = half(p);
            }
        } else {
            #pragma unroll
            for (uint c = 0; c < COLS; ++c) {
                const float p = valid[c] ? exp2(vals[c] - new_max) : 0.0f;
                block_sum += p;
                prow[c] = half(p);
            }
        }
        block_sum += simd_shuffle_xor(block_sum, 4);
        block_sum += simd_shuffle_xor(block_sum, 2);
        block_sum += simd_shuffle_xor(block_sum, 1);
        row_sum = row_sum * alpha + block_sum;
        row_max = new_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (has_o && atomic_load_explicit(&any_rescale[rbuf], memory_order_relaxed) != 0u) {
            for (ushort i = 0; i < o0.get_capacity(); ++i) {
                if (o0.is_valid_element(i)) o0[i] *= alpha_tg[o0.get_multidimensional_index(i)[1]];
                if (o1.is_valid_element(i)) o1[i] *= alpha_tg[o1.get_multidimensional_index(i)[1]];
                if (o2.is_valid_element(i)) o2[i] *= alpha_tg[o2.get_multidimensional_index(i)[1]];
                if (o3.is_valid_element(i)) o3[i] *= alpha_tg[o3.get_multidimensional_index(i)[1]];
            }
        }
        mm_pv.run(tP, r0, o0);
        mm_pv.run(tP, r1, o1);
        mm_pv.run(tP, r2, o2);
        mm_pv.run(tP, r3, o3);
        has_o = true;
    }

    // Phase 2: Gathered compressed KV rows staged as [64, 128] half blocks.
    const uint c_col = tid & 15u;      // 0..15 -> 16 ulong2 (128 halfs)
    const uint c_row_base = tid >> 4;  // 0..15 -> 4 passes of 16 rows = 64 rows
    for (uint c0 = 0; c0 < count; c0 += BK, rbuf ^= 1u) {
        if (tid < BK) {
            const uint cj = c0 + tid;
            k_src[tid] = cj < count ? uint(ids[offset + cj]) : 0xffffffffu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto s_ct = mm_qk.template get_destination_cooperative_tensor<decltype(q0), decltype(tK), float>();
        for (ushort i = 0; i < s_ct.get_capacity(); ++i) {
            if (s_ct.is_valid_element(i)) s_ct[i] = 0.0f;
        }

        // Accumulate Q * K^T across the 4 D-slices (0, 128, 256, 384), leaving 384 resident.
        load_comp_slice(K_tile, comp_half, k_src, c_row_base, c_col, 0u);
        mm_qk.run(q0, tK, s_ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        load_comp_slice(K_tile, comp_half, k_src, c_row_base, c_col, 128u);
        mm_qk.run(q1, tK, s_ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        load_comp_slice(K_tile, comp_half, k_src, c_row_base, c_col, 256u);
        mm_qk.run(q2, tK, s_ct);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        load_comp_slice(K_tile, comp_half, k_src, c_row_base, c_col, 384u);
        mm_qk.run(q3, tK, s_ct);
        s_ct.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float vals[COLS];
        bool valid[COLS];
        float block_max = -INFINITY;
        threadgroup const float *srow = S_tg + row * BK + part * COLS;
        const bool all_valid = (c0 + BK <= count);
        if (all_valid) {
            #pragma unroll
            for (uint c = 0; c < COLS; ++c) {
                vals[c] = srow[c] * scale_log2;
                block_max = max(block_max, vals[c]);
            }
        } else {
            #pragma unroll
            for (uint c = 0; c < COLS; ++c) {
                const uint key = c0 + part * COLS + c;
                valid[c] = key < count;
                vals[c] = valid[c] ? srow[c] * scale_log2 : -INFINITY;
                block_max = max(block_max, vals[c]);
            }
        }
        block_max = max(block_max, simd_shuffle_xor(block_max, 4));
        block_max = max(block_max, simd_shuffle_xor(block_max, 2));
        block_max = max(block_max, simd_shuffle_xor(block_max, 1));
        const float new_max = max(row_max, block_max);
        const float alpha = exp2(row_max - new_max);
        if (part == 0u) {
            alpha_tg[row] = alpha;
            if (alpha != 1.0f) {
                atomic_store_explicit(&any_rescale[rbuf], 1u, memory_order_relaxed);
            }
        }
        if (tid == 0u) {
            atomic_store_explicit(&any_rescale[rbuf ^ 1u], 0u, memory_order_relaxed);
        }
        float block_sum = 0.0f;
        threadgroup half *prow = P_tg + row * BK + part * COLS;
        if (all_valid) {
            #pragma unroll
            for (uint c = 0; c < COLS; ++c) {
                const float p = exp2(vals[c] - new_max);
                block_sum += p;
                prow[c] = half(p);
            }
        } else {
            #pragma unroll
            for (uint c = 0; c < COLS; ++c) {
                const float p = valid[c] ? exp2(vals[c] - new_max) : 0.0f;
                block_sum += p;
                prow[c] = half(p);
            }
        }
        block_sum += simd_shuffle_xor(block_sum, 4);
        block_sum += simd_shuffle_xor(block_sum, 2);
        block_sum += simd_shuffle_xor(block_sum, 1);
        row_sum = row_sum * alpha + block_sum;
        row_max = new_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (atomic_load_explicit(&any_rescale[rbuf], memory_order_relaxed) != 0u) {
            for (ushort i = 0; i < o0.get_capacity(); ++i) {
                if (o0.is_valid_element(i)) o0[i] *= alpha_tg[o0.get_multidimensional_index(i)[1]];
                if (o1.is_valid_element(i)) o1[i] *= alpha_tg[o1.get_multidimensional_index(i)[1]];
                if (o2.is_valid_element(i)) o2[i] *= alpha_tg[o2.get_multidimensional_index(i)[1]];
                if (o3.is_valid_element(i)) o3[i] *= alpha_tg[o3.get_multidimensional_index(i)[1]];
            }
        }

        // Slice 384 is already in K_tile; reload 256, 128, 0 from L1/L2.
        mm_pv.run(tP, tK, o3);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        load_comp_slice(K_tile, comp_half, k_src, c_row_base, c_col, 256u);
        mm_pv.run(tP, tK, o2);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        load_comp_slice(K_tile, comp_half, k_src, c_row_base, c_col, 128u);
        mm_pv.run(tP, tK, o1);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        load_comp_slice(K_tile, comp_half, k_src, c_row_base, c_col, 0u);
        mm_pv.run(tP, tK, o0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase 3: Final normalization, BF16 rounding, and cooperative tensor stores.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0u) {
        alpha_tg[row] = 1.0f / row_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (ushort i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) o0[i] = bf16r(o0[i] * alpha_tg[o0.get_multidimensional_index(i)[1]]);
        if (o1.is_valid_element(i)) o1[i] = bf16r(o1[i] * alpha_tg[o1.get_multidimensional_index(i)[1]]);
        if (o2.is_valid_element(i)) o2[i] = bf16r(o2[i] * alpha_tg[o2.get_multidimensional_index(i)[1]]);
        if (o3.is_valid_element(i)) o3[i] = bf16r(o3[i] * alpha_tg[o3.get_multidimensional_index(i)[1]]);
    }
    device float *out_base = out + (ulong(t) * 64u + h0) * D;
    auto tOut = tensor(out_base, dextents<int32_t, 2>(int(D), int(BH)), array<int, 2>({1, int(D)}));
    auto out0 = tOut.slice(0, 0);
    auto out1 = tOut.slice(128, 0);
    auto out2 = tOut.slice(256, 0);
    o0.store(out0);
    o1.store(out1);
    o2.store(out2);
    if (a.apply_inv_rope != 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *o3_tg = (threadgroup float *)K_tile;
        auto tO3 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
            o3_tg, dextents<int32_t, 2>(int(DC), int(BH)));
        o3.store(tO3);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint pos = a.first_pos + t;
        for (uint idx = tid; idx < BH * (DC / 4u); idx += 256u) {
            const uint r = idx >> 5u;
            const uint c4 = (idx & 31u) << 2u;
            float4 v = *(threadgroup const float4 *)(o3_tg + r * DC + c4);
            if (c4 >= 64u) {
                const uint p0 = (c4 - 64u) >> 1u;
                const uint p1 = p0 + 1u;
                const float t0 = float(pos) * a.frequencies[p0];
                const float co0 = precise::cos(t0);
                const float si0 = -precise::sin(t0);
                const float re0 = v.x, im0 = v.y;
                v.x = bf16r(fma(re0, co0, -(im0 * si0)));
                v.y = bf16r(fma(im0, co0, re0 * si0));
                const float t1 = float(pos) * a.frequencies[p1];
                const float co1 = precise::cos(t1);
                const float si1 = -precise::sin(t1);
                const float re1 = v.z, im1 = v.w;
                v.z = bf16r(fma(re1, co1, -(im1 * si1)));
                v.w = bf16r(fma(im1, co1, re1 * si1));
            }
            *(device float4 *)(out_base + ulong(r) * D + 384u + c4) = v;
        }
    } else {
        auto out3 = tOut.slice(384, 0);
        o3.store(out3);
    }
}
"#;

    // Fallback F32 kernel for pre-Metal4 / non-Apple10 GPUs.
    const SOURCE_FALLBACK: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct TileArgs { uint raw_prev; uint raw_window; float scale; };
static inline float bf16r(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7f800000u) != 0x7f800000u)
        bits += 0x7fffu + ((bits >> 16u) & 1u);
    return as_type<float>(bits & 0xffff0000u);
}
kernel void dinf_v41_tile_attention(
        device const float *q [[buffer(0)]],
        device const float *raw [[buffer(1)]],
        device const float *comp [[buffer(2)]],
        device const float *ids [[buffer(3)]],
        device const uint *sel [[buffer(4)]],
        device const float *sinks [[buffer(5)]],
        device float *out [[buffer(6)]],
        constant TileArgs &a [[buffer(7)]],
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint H = 8, D = 512, D4 = D / 4, MAXK = 640;
    threadgroup float s[H * MAXK];
    threadgroup float inv[H];
    const uint t = group.y, h0 = group.x * H;
    const uint end = a.raw_prev + t + 1;
    const uint start = end > a.raw_window ? end - a.raw_window : 0u;
    const uint nraw = end - start;
    const uint offset = sel[2 * t], count = sel[2 * t + 1];
    const uint n = nraw + count;
    device const float4 *q4 = (device const float4 *)(q + (ulong(t) * 64 + h0) * D);
    uint j = sg;
    for (; j + 8 < n; j += 16) {
        const uint j0 = j, j1 = j + 8;
        device const float4 *k0 = (device const float4 *)(
            j0 < nraw ? raw + ulong(start + j0) * D
                      : comp + ulong(uint(ids[offset + j0 - nraw])) * D);
        device const float4 *k1 = (device const float4 *)(
            j1 < nraw ? raw + ulong(start + j1) * D
                      : comp + ulong(uint(ids[offset + j1 - nraw])) * D);
        float d0[H] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float d1[H] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint c = lane; c < D4; c += 32) {
            const float4 kv0 = k0[c];
            const float4 kv1 = k1[c];
            #pragma unroll
            for (uint h = 0; h < H; ++h) {
                const float4 qv = q4[h * D4 + c];
                d0[h] = fma(qv.x, kv0.x, fma(qv.y, kv0.y, fma(qv.z, kv0.z, fma(qv.w, kv0.w, d0[h]))));
                d1[h] = fma(qv.x, kv1.x, fma(qv.y, kv1.y, fma(qv.z, kv1.z, fma(qv.w, kv1.w, d1[h]))));
            }
        }
        #pragma unroll
        for (uint h = 0; h < H; ++h) {
            const float r0 = simd_sum(d0[h]);
            const float r1 = simd_sum(d1[h]);
            if (lane == 0) {
                s[h * MAXK + j0] = r0 * a.scale;
                s[h * MAXK + j1] = r1 * a.scale;
            }
        }
    }
    if (j < n) {
        device const float4 *k0 = (device const float4 *)(
            j < nraw ? raw + ulong(start + j) * D
                     : comp + ulong(uint(ids[offset + j - nraw])) * D);
        float d0[H] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (uint c = lane; c < D4; c += 32) {
            const float4 kv0 = k0[c];
            #pragma unroll
            for (uint h = 0; h < H; ++h) {
                const float4 qv = q4[h * D4 + c];
                d0[h] = fma(qv.x, kv0.x, fma(qv.y, kv0.y, fma(qv.z, kv0.z, fma(qv.w, kv0.w, d0[h]))));
            }
        }
        #pragma unroll
        for (uint h = 0; h < H; ++h) {
            const float r0 = simd_sum(d0[h]);
            if (lane == 0) s[h * MAXK + j] = r0 * a.scale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        threadgroup float *row = s + sg * MAXK;
        const float sink = sinks[h0 + sg];
        float m = sink;
        for (uint k = lane; k < n; k += 32) m = max(m, row[k]);
        m = simd_max(m);
        float sum = 0.0f;
        for (uint k = lane; k < n; k += 32) {
            const float e = exp(row[k] - m);
            row[k] = e;
            sum += e;
        }
        sum = simd_sum(sum) + exp(sink - m);
        if (lane == 0) inv[sg] = 1.0f / sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 acc[H];
    #pragma unroll
    for (uint h = 0; h < H; ++h) acc[h] = float2(0.0f);
    for (uint k = 0; k < n; ++k) {
        device const float2 *v = (device const float2 *)(
            k < nraw ? raw + ulong(start + k) * D
                     : comp + ulong(uint(ids[offset + k - nraw])) * D);
        const float2 vv = v[tid];
        #pragma unroll
        for (uint h = 0; h < H; ++h) {
            acc[h] = fma(float2(s[h * MAXK + k]), vv, acc[h]);
        }
    }
    #pragma unroll
    for (uint h = 0; h < H; ++h) {
        device float2 *o = (device float2 *)(out + (ulong(t) * 64 + h0 + h) * D);
        const float2 r = acc[h] * inv[h];
        o[tid] = float2(bf16r(r.x), bf16r(r.y));
    }
}
"#;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct TileArgs {
        raw_prev: u32,
        raw_window: u32,
        scale: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MppTileArgs {
        raw_prev: u32,
        raw_window: u32,
        scale: f32,
        apply_inv_rope: u32,
        first_pos: u32,
        frequencies: [f32; 32],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct QRopeCastArgs {
        count4: u32,
        first_pos: u32,
        frequencies: [f32; 32],
    }

    #[derive(Clone)]
    struct PipelineEntry {
        cast: Option<ComputePipeline>,
        cast_q_rope: Option<ComputePipeline>,
        pipeline: ComputePipeline,
        heads_per_tg: usize,
        threads_per_tg: usize,
    }

    type Cache = HashMap<candle_core::metal_backend::DeviceId, PipelineEntry>;
    static PIPELINES: LazyLock<Mutex<Cache>> = LazyLock::new(|| Mutex::new(HashMap::new()));

    fn supports_mpp(device: &candle_core::MetalDevice) -> bool {
        let metal = device.metal_device().as_ref();
        metal.supportsFamily(MTLGPUFamily::Metal4) && metal.supportsFamily(MTLGPUFamily::Apple10)
    }

    fn compile_fallback(device: &candle_core::MetalDevice) -> Result<PipelineEntry> {
        let options = MTLCompileOptions::new();
        options.setMathMode(MTLMathMode::Safe);
        options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
        let library = device
            .metal_device()
            .new_library_with_source(SOURCE_FALLBACK, Some(&options))
            .map_err(|e| anyhow::anyhow!("tile attention Metal compile: {e}"))?;
        let function = library
            .get_function("dinf_v41_tile_attention", None)
            .map_err(|e| anyhow::anyhow!("tile attention function: {e}"))?;
        let p = device
            .metal_device()
            .new_compute_pipeline_state_with_function(&function)
            .map_err(|e| anyhow::anyhow!("tile attention pipeline: {e}"))?;
        ensure!(
            p.as_ref().threadExecutionWidth() == 32 && p.max_total_threads_per_threadgroup() >= 256,
            "tile attention needs 32-lane SIMD groups and 256-thread groups"
        );
        Ok(PipelineEntry {
            cast: None,
            cast_q_rope: None,
            pipeline: p,
            heads_per_tg: 8,
            threads_per_tg: 256,
        })
    }

    fn pipeline(device: &candle_core::MetalDevice) -> Result<PipelineEntry> {
        let mut cache = PIPELINES
            .lock()
            .map_err(|_| anyhow::anyhow!("tile attention pipeline cache poisoned"))?;
        if let Some(p) = cache.get(&device.id()) {
            return Ok(p.clone());
        }
        if supports_mpp(device) {
            let compiled = (|| -> Result<(ComputePipeline, ComputePipeline, ComputePipeline)> {
                let options = MTLCompileOptions::new();
                options.setLanguageVersion(MTLLanguageVersion::Version4_0);
                options.setMathMode(MTLMathMode::Safe);
                options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
                let library = device
                    .metal_device()
                    .new_library_with_source(SOURCE_MPP, Some(&options))
                    .map_err(|e| anyhow::anyhow!("tile attention MPP Metal compile: {e}"))?;
                let cast_fn = library
                    .get_function("dinf_v41_cast_f32_f16_vec4", None)
                    .map_err(|e| anyhow::anyhow!("tile attention MPP cast function: {e}"))?;
                let cast = device
                    .metal_device()
                    .new_compute_pipeline_state_with_function(&cast_fn)
                    .map_err(|e| anyhow::anyhow!("tile attention MPP cast pipeline: {e}"))?;
                let cast_q_fn = library
                    .get_function("dinf_v41_cast_q_rope_f16_vec4", None)
                    .map_err(|e| anyhow::anyhow!("tile attention MPP q-rope cast function: {e}"))?;
                let cast_q = device
                    .metal_device()
                    .new_compute_pipeline_state_with_function(&cast_q_fn)
                    .map_err(|e| anyhow::anyhow!("tile attention MPP q-rope cast pipeline: {e}"))?;
                let function = library
                    .get_function("dinf_v41_tile_attention_mpp", None)
                    .map_err(|e| anyhow::anyhow!("tile attention MPP function: {e}"))?;
                let p = device
                    .metal_device()
                    .new_compute_pipeline_state_with_function(&function)
                    .map_err(|e| anyhow::anyhow!("tile attention MPP pipeline: {e}"))?;
                ensure!(
                    p.as_ref().threadExecutionWidth() == 32
                        && p.max_total_threads_per_threadgroup() >= 256,
                    "tile attention MPP needs 32-lane SIMD groups and 256-thread groups"
                );
                Ok((cast, cast_q, p))
            })();
            match compiled {
                Ok((cast, cast_q, p)) => {
                    let entry = PipelineEntry {
                        cast: Some(cast),
                        cast_q_rope: Some(cast_q),
                        pipeline: p,
                        heads_per_tg: 32,
                        threads_per_tg: 256,
                    };
                    cache.insert(device.id(), entry.clone());
                    return Ok(entry);
                }
                Err(error) => {
                    #[cfg(test)]
                    return Err(error);
                    #[cfg(not(test))]
                    tracing::warn!(%error, "tile attention MPP unavailable; falling back to F32");
                }
            }
        }
        let entry = compile_fallback(device)?;
        cache.insert(device.id(), entry.clone());
        Ok(entry)
    }

    fn operand(t: &Tensor, device: &candle_core::MetalDevice) -> Result<(Buffer, usize)> {
        ensure!(
            t.dtype() == DType::F32 && t.is_contiguous(),
            "tile attention operands must be contiguous F32"
        );
        let (storage, layout) = t.storage_and_layout();
        let Storage::Metal(s) = &*storage else {
            anyhow::bail!("tile attention operand is not on Metal")
        };
        ensure!(
            s.device().id() == device.id(),
            "tile attention device mismatch"
        );
        let offset = layout.start_offset() * 4;
        ensure!(
            offset + t.elem_count() * 4 <= s.buffer().length(),
            "tile attention operand exceeds its buffer"
        );
        Ok((s.buffer().clone(), offset))
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn forward(
        q: &Tensor,
        raw: &Tensor,
        raw_prev: usize,
        tokens: usize,
        compressed: Option<&Tensor>,
        selection: Option<&TileSelection>,
        sinks: &Tensor,
        rope: Option<(&super::super::math::Rope, u32)>,
    ) -> Result<Tensor> {
        let Device::Metal(device) = q.device() else {
            anyhow::bail!("tile attention requires Metal")
        };
        let p = pipeline(device)?;
        if p.cast_q_rope.is_none()
            && let Some((r, first)) = rope
        {
            let q_roped = r.apply_rows(q, first, HEADS, 1, false, false)?;
            let heads = forward_with_pipeline(
                device, &p, &q_roped, raw, raw_prev, tokens, compressed, selection, sinks, None,
            )?;
            return Ok(r.apply_rows(&heads, first, HEADS, 1, true, true)?);
        }
        forward_with_pipeline(
            device, &p, q, raw, raw_prev, tokens, compressed, selection, sinks, rope,
        )
    }

    #[cfg(test)]
    pub(super) fn forward_fallback(
        q: &Tensor,
        raw: &Tensor,
        raw_prev: usize,
        tokens: usize,
        compressed: Option<&Tensor>,
        selection: Option<&TileSelection>,
        sinks: &Tensor,
    ) -> Result<Tensor> {
        let Device::Metal(device) = q.device() else {
            anyhow::bail!("tile attention requires Metal")
        };
        let p = compile_fallback(device)?;
        forward_with_pipeline(
            device, &p, q, raw, raw_prev, tokens, compressed, selection, sinks, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_pipeline(
        device: &candle_core::MetalDevice,
        p: &PipelineEntry,
        q: &Tensor,
        raw: &Tensor,
        raw_prev: usize,
        tokens: usize,
        compressed: Option<&Tensor>,
        selection: Option<&TileSelection>,
        sinks: &Tensor,
        rope: Option<(&super::super::math::Rope, u32)>,
    ) -> Result<Tensor> {
        let rows = selection
            .map(|s| s.rows.clone())
            .unwrap_or_else(|| vec![0; 2 * tokens]);
        let raw_elems = raw.elem_count();
        let comp_elems = compressed.map_or(0, |c| c.elem_count());
        let q = operand(q, device)?;
        let raw = operand(raw, device)?;
        let sinks = operand(sinks, device)?;
        // Unused bindings point at the raw window; zero counts never read them.
        let comp = compressed.map(|c| operand(c, device)).transpose()?;
        ensure!(
            q.1.is_multiple_of(16)
                && raw.1.is_multiple_of(16)
                && comp.as_ref().is_none_or(|c| c.1.is_multiple_of(16)),
            "tile attention Q/K operands must be 16-byte aligned"
        );
        let ids = selection
            .and_then(|s| s.ids.as_ref())
            .map(|i| operand(i, device))
            .transpose()?;
        let rows_bytes = std::mem::size_of_val(rows.as_slice());
        let rows_buf = if rows_bytes <= 4096 {
            None
        } else {
            Some(device.new_buffer_with_data(&rows)?)
        };
        let elements = tokens * HEADS * WIDTH;
        let output = if let Some(buf) =
            crate::architectures::deepseek4_qmatmul::prefill_mm::try_alloc_prefill_scratch(
                device,
                elements,
                DType::F32,
                "dinf-v41-tile-attention",
            )? {
            buf
        } else if crate::architectures::deepseek4_qmatmul::bounded_prefill_output(device) {
            device.new_private_buffer(elements, DType::F32, "dinf-v41-tile-attention")?
        } else {
            device
                .new_buffer_builder()
                .with_size_for(elements, DType::F32)
                .with_label("dinf-v41-tile-attention")
                .build()?
        };
        let args = TileArgs {
            raw_prev: raw_prev as u32,
            raw_window: RAW_WINDOW as u32,
            scale: (1.0 / (WIDTH as f64).sqrt()) as f32,
        };
        let mpp_args = MppTileArgs {
            raw_prev: raw_prev as u32,
            raw_window: RAW_WINDOW as u32,
            scale: (1.0 / (WIDTH as f64).sqrt()) as f32,
            apply_inv_rope: u32::from(rope.is_some()),
            first_pos: rope.map_or(0, |(_, first)| first),
            frequencies: rope.map_or([0.0; 32], |(r, _)| *r.frequencies()),
        };
        let half_bufs = if p.cast.is_some() {
            let alloc_half = |n: usize, label: &str| -> Result<std::sync::Arc<Buffer>> {
                if let Some(buf) =
                    crate::architectures::deepseek4_qmatmul::prefill_mm::try_alloc_prefill_scratch(
                        device,
                        n,
                        DType::F16,
                        label,
                    )?
                {
                    Ok(buf)
                } else if crate::architectures::deepseek4_qmatmul::bounded_prefill_output(device) {
                    Ok(device.new_private_buffer(n, DType::F16, label)?)
                } else {
                    Ok(device.new_buffer(n, DType::F16, label)?)
                }
            };
            let qh = alloc_half(elements, "dinf-v41-tile-attn-q-half")?;
            let rh = alloc_half(raw_elems, "dinf-v41-tile-attn-raw-half")?;
            let ch = if comp.is_some() && comp_elems > 0 {
                Some(alloc_half(comp_elems, "dinf-v41-tile-attn-comp-half")?)
            } else {
                None
            };
            Some((qh, rh, ch))
        } else {
            None
        };
        let encoder = device.command_encoder()?;
        let e = encoder.as_ref();
        if let (Some(cast), Some((qh, rh, ch))) = (&p.cast, &half_bufs) {
            let dispatch_cast =
                |src_buf: &Buffer, src_off: usize, dst_buf: &Buffer, elems: usize| {
                    let count4 = (elems / 4) as u32;
                    e.set_compute_pipeline_state(cast);
                    e.set_input_buffer(0, Some(src_buf), src_off);
                    e.set_output_buffer(1, Some(dst_buf), 0);
                    e.set_bytes(2, &count4);
                    e.dispatch_thread_groups(
                        MTLSize {
                            width: (count4 as usize).div_ceil(256),
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 256,
                            height: 1,
                            depth: 1,
                        },
                    );
                };
            if let (Some(cast_q), Some((r, first))) = (&p.cast_q_rope, rope) {
                let count4 = (elements / 4) as u32;
                let q_args = QRopeCastArgs {
                    count4,
                    first_pos: first,
                    frequencies: *r.frequencies(),
                };
                e.set_compute_pipeline_state(cast_q);
                e.set_input_buffer(0, Some(&q.0), q.1);
                e.set_output_buffer(1, Some(qh), 0);
                e.set_bytes(2, &q_args);
                e.dispatch_thread_groups(
                    MTLSize {
                        width: (count4 as usize).div_ceil(256),
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 256,
                        height: 1,
                        depth: 1,
                    },
                );
            } else {
                dispatch_cast(&q.0, q.1, qh, elements);
            }
            dispatch_cast(&raw.0, raw.1, rh, raw_elems);
            if let (Some(comp_op), Some(comp_h)) = (&comp, ch) {
                dispatch_cast(&comp_op.0, comp_op.1, comp_h, comp_elems);
            }
        }
        e.set_compute_pipeline_state(&p.pipeline);
        if let Some((qh, rh, ch)) = &half_bufs {
            e.set_input_buffer(0, Some(qh), 0);
            e.set_input_buffer(1, Some(rh), 0);
            let comp_h = ch.as_ref().unwrap_or(rh);
            e.set_input_buffer(2, Some(comp_h), 0);
        } else {
            e.set_input_buffer(0, Some(&q.0), q.1);
            e.set_input_buffer(1, Some(&raw.0), raw.1);
            let comp = comp.as_ref().unwrap_or(&raw);
            e.set_input_buffer(2, Some(&comp.0), comp.1);
        }
        let ids = ids.as_ref().unwrap_or(&raw);
        e.set_input_buffer(3, Some(&ids.0), ids.1);
        if let Some(buf) = &rows_buf {
            e.set_input_buffer(4, Some(buf), 0);
        } else {
            e.set_bytes_directly(4, rows_bytes, rows.as_ptr().cast());
        }
        e.set_input_buffer(5, Some(&sinks.0), sinks.1);
        e.set_output_buffer(6, Some(&output), 0);
        if half_bufs.is_some() {
            e.set_bytes(7, &mpp_args);
        } else {
            e.set_bytes(7, &args);
        }
        e.dispatch_thread_groups(
            MTLSize {
                width: HEADS / p.heads_per_tg,
                height: tokens,
                depth: 1,
            },
            MTLSize {
                width: p.threads_per_tg,
                height: 1,
                depth: 1,
            },
        );
        Ok(Tensor::from((
            Storage::Metal(MetalStorage::new(
                output,
                device.clone(),
                elements,
                DType::F32,
            )),
            Shape::from((tokens * HEADS, WIDTH)),
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(n: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 7919 + seed * 104_729) % 2003) as f32 / 1001.0 - 1.0) * scale)
            .collect()
    }

    #[test]
    fn metal_tile_attention_matches_reference() -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        for (raw_prev, tokens, selected) in
            [(0usize, 5usize, false), (127, 9, true), (40, 130, true)]
        {
            let q = values(tokens * HEADS * WIDTH, 1, 0.3);
            let raw = values((raw_prev + tokens) * WIDTH, 2, 1.0);
            let compressed = values(700 * WIDTH, 3, 1.0);
            let sinks = values(HEADS, 4, 2.0);
            let mut rows = Vec::new();
            let mut ids = Vec::new();
            for t in 0..tokens {
                let count = if selected {
                    (t * 37) % (MAX_SELECTED + 1)
                } else {
                    0
                };
                rows.extend([ids.len() as u32, count as u32]);
                ids.extend((0..count).map(|i| ((i * 13 + t * 7) % 700) as f32));
            }
            type TileInputs = (
                Tensor,
                Tensor,
                Option<Tensor>,
                Option<TileSelection>,
                Tensor,
            );
            let make_inputs = |d: &Device| -> Result<TileInputs> {
                let selection = selected
                    .then(|| -> Result<TileSelection> {
                        Ok(TileSelection {
                            ids: Some(Tensor::new(ids.as_slice(), d)?),
                            rows: rows.clone(),
                        })
                    })
                    .transpose()?;
                let comp = selected
                    .then(|| Tensor::from_vec(compressed.clone(), (700, WIDTH), d))
                    .transpose()?;
                Ok((
                    Tensor::from_vec(q.clone(), (tokens * HEADS, WIDTH), d)?,
                    Tensor::from_vec(raw.clone(), (raw_prev + tokens, WIDTH), d)?,
                    comp,
                    selection,
                    Tensor::new(sinks.as_slice(), d)?,
                ))
            };
            let (q_c, r_c, c_c, s_c, sk_c) = make_inputs(&cpu)?;
            let expected = forward(&q_c, &r_c, raw_prev, c_c.as_ref(), s_c.as_ref(), &sk_c)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            let (q_m, r_m, c_m, s_m, sk_m) = make_inputs(&device)?;
            let actual = forward(&q_m, &r_m, raw_prev, c_m.as_ref(), s_m.as_ref(), &sk_m)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            #[cfg(target_os = "macos")]
            {
                let fallback = metal::forward_fallback(
                    &q_m,
                    &r_m,
                    raw_prev,
                    tokens,
                    c_m.as_ref(),
                    s_m.as_ref(),
                    &sk_m,
                )?
                .flatten_all()?
                .to_vec1::<f32>()?;

                // Exact F32 fallback: outputs are BF16; allow one BF16 step from F32 sum order.
                for (i, (a, b)) in fallback.iter().zip(&expected).enumerate() {
                    anyhow::ensure!(
                        (a - b).abs() <= b.abs() * (1.0 / 128.0) + 1e-6,
                        "fallback raw_prev={raw_prev} tokens={tokens} element {i}: {a} vs {b}"
                    );
                }
            }

            // Default Metal path (Metal 4 MPP casts Q/K/V to F16 with F32 accumulation).
            for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
                anyhow::ensure!(
                    (a - b).abs() <= b.abs() * (1.0 / 128.0) + 3e-4,
                    "raw_prev={raw_prev} tokens={tokens} element {i}: {a} vs {b}"
                );
            }

            // Rows are independent of how many share a dispatch.
            if tokens > 3 && !selected {
                let part = forward(
                    &Tensor::from_vec(
                        q[..3 * HEADS * WIDTH].to_vec(),
                        (3 * HEADS, WIDTH),
                        &device,
                    )?,
                    &Tensor::from_vec(
                        raw[..(raw_prev + 3) * WIDTH].to_vec(),
                        (raw_prev + 3, WIDTH),
                        &device,
                    )?,
                    raw_prev,
                    None,
                    None,
                    &Tensor::new(sinks.as_slice(), &device)?,
                )?
                .flatten_all()?
                .to_vec1::<f32>()?;
                anyhow::ensure!(
                    part == actual[..part.len()],
                    "tile rows depend on tile size"
                );
            }
        }

        // Production Maya-XS inputs use FP8-E8M0 raw KV and FP4-E4M3 compressed KV
        // (both representable losslessly in FP16). Verify tight agreement with F32 reference.
        {
            use super::super::math::{self, CacheFormat};
            let (raw_prev, tokens) = (40usize, 24usize);
            let q_cpu = Tensor::from_vec(
                values(tokens * HEADS * WIDTH, 11, 0.3),
                (tokens * HEADS, WIDTH),
                &cpu,
            )?;
            let raw_cpu = math::quantize_dequantize(
                &Tensor::from_vec(
                    values((raw_prev + tokens) * WIDTH, 12, 1.0),
                    (raw_prev + tokens, WIDTH),
                    &cpu,
                )?,
                CacheFormat::RawKvFp8E8M0,
            )?;
            let comp_cpu = math::quantize_dequantize(
                &Tensor::from_vec(values(700 * WIDTH, 13, 1.0), (700, WIDTH), &cpu)?,
                CacheFormat::CompressedKvFp4E4M3,
            )?;
            let sinks_cpu = Tensor::new(values(HEADS, 14, 2.0).as_slice(), &cpu)?;
            let mut rows = Vec::new();
            let mut ids = Vec::new();
            for t in 0..tokens {
                let count = (t * 37) % (MAX_SELECTED + 1);
                rows.extend([ids.len() as u32, count as u32]);
                ids.extend((0..count).map(|i| ((i * 13 + t * 7) % 700) as f32));
            }
            let sel_cpu = TileSelection {
                ids: Some(Tensor::new(ids.as_slice(), &cpu)?),
                rows: rows.clone(),
            };
            let expected = forward(
                &q_cpu,
                &raw_cpu,
                raw_prev,
                Some(&comp_cpu),
                Some(&sel_cpu),
                &sinks_cpu,
            )?
            .flatten_all()?
            .to_vec1::<f32>()?;

            let q_m = q_cpu.to_device(&device)?;
            let raw_m = raw_cpu.to_device(&device)?;
            let comp_m = comp_cpu.to_device(&device)?;
            let sinks_m = sinks_cpu.to_device(&device)?;
            let sel_m = TileSelection {
                ids: Some(Tensor::new(ids.as_slice(), &device)?),
                rows,
            };
            let actual = forward(
                &q_m,
                &raw_m,
                raw_prev,
                Some(&comp_m),
                Some(&sel_m),
                &sinks_m,
            )?
            .flatten_all()?
            .to_vec1::<f32>()?;
            for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
                anyhow::ensure!(
                    (a - b).abs() <= b.abs() * (1.0 / 128.0) + 1e-4,
                    "quantized element {i}: {a} vs {b}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn tile_rope_matches_single_position_calls() -> Result<()> {
        let devices = std::iter::once(Device::Cpu).chain(crate::test_metal_device());
        for device in devices {
            let rope = super::super::math::Rope::for_layer(20)?;
            let (positions, heads) = (7usize, 4usize);
            let x = Tensor::from_vec(
                values(positions * heads * 512, 5, 3.0),
                (positions * heads, 512),
                &device,
            )?;
            for (step, inverse) in [(1u32, false), (2, false), (1, true)] {
                let tiled = rope
                    .apply_rows(&x, 1000, heads, step, inverse, inverse)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                for p in 0..positions {
                    let single = rope
                        .apply(
                            &x.narrow(0, p * heads, heads)?,
                            1000 + p as u32 * step,
                            inverse,
                            inverse,
                        )?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    anyhow::ensure!(
                        single == tiled[p * heads * 512..(p + 1) * heads * 512],
                        "position {p} step {step} inverse {inverse} differs"
                    );
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod row_tests {
    use super::super::math;
    use anyhow::Result;
    use candle_core::{Device, Tensor};

    fn values(n: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 7919 + seed * 104_729) % 2003) as f32 / 1001.0 - 1.0) * scale)
            .collect()
    }

    /// Tile HC/Engram ops match the single-row ops row by row (bit for bit
    /// except the HC mix, whose dot order differs from Candle's GEMV).
    #[test]
    fn tile_hc_ops_match_single_rows() -> Result<()> {
        let devices = std::iter::once(Device::Cpu).chain(crate::test_metal_device());
        for device in devices {
            let (t, w) = (5usize, 256usize);
            let residual = Tensor::from_vec(values(t * 4 * w, 1, 2.0), (t, 4, w), &device)?;
            let fc = Tensor::from_vec(values(24 * 4 * w, 2, 0.05), (24, 4 * w), &device)?;
            let scale = Tensor::new(&[0.7f32, 1.1, 0.9], &device)?;
            let base = Tensor::from_vec(values(24, 3, 0.5), 24, &device)?;
            let splits = math::hc_split_rows(&residual, &fc, &scale, &base)?;
            let block = Tensor::from_vec(values(t * w, 4, 1.0), (t, w), &device)?;
            let expanded = math::hc_expand_rows(&block, &residual, &splits)?;
            let collapsed = math::hc_collapse_rows(&residual, &splits, 24)?;
            let kv = Tensor::from_vec(values(t * 5 * w, 5, 1.0), (t, 5, w), &device)?;
            let weight = Tensor::from_vec(values(4 * w, 6, 1.0), (4, w), &device)?;
            let gated = math::engram_add_rows(&residual, &kv, &weight, 1e-6)?;
            for r in 0..t {
                let row = residual.get(r)?.contiguous()?;
                let single = math::hc_split(&row, &fc, &scale, &base)?;
                let a = single.backing().to_vec1::<f32>()?;
                let b = splits.get(r)?.to_vec1::<f32>()?;
                for (x, y) in a.iter().zip(&b) {
                    anyhow::ensure!(
                        (x - y).abs() <= 1e-4 * (1.0 + x.abs()),
                        "split row {r}: {x} vs {y}"
                    );
                }
                let split = math::HcSplit::from_backing(splits.get(r)?.contiguous()?)?;
                let one = math::hc_expand(&block.get(r)?.contiguous()?, &row, &split)?;
                anyhow::ensure!(
                    one.flatten_all()?.to_vec1::<f32>()?
                        == expanded.get(r)?.flatten_all()?.to_vec1::<f32>()?,
                    "expand row {r}"
                );
                let one = math::hc_collapse(&row, split.pre())?;
                anyhow::ensure!(
                    one.to_vec1::<f32>()? == collapsed.get(r)?.to_vec1::<f32>()?,
                    "collapse row {r}"
                );
                let one = math::engram_add(
                    &row,
                    &kv.get(r)?.contiguous()?,
                    &weight,
                    &Tensor::ones((4, w), candle_core::DType::F32, &device)?,
                    1e-6,
                )?;
                anyhow::ensure!(
                    one.flatten_all()?.to_vec1::<f32>()?
                        == gated.get(r)?.flatten_all()?.to_vec1::<f32>()?,
                    "engram row {r}"
                );
            }
            // Rows of a split are unchanged by the tile size.
            let part =
                math::hc_split_rows(&residual.narrow(0, 1, 2)?.contiguous()?, &fc, &scale, &base)?;
            anyhow::ensure!(
                part.flatten_all()?.to_vec1::<f32>()?
                    == splits.narrow(0, 1, 2)?.flatten_all()?.to_vec1::<f32>()?,
                "split rows depend on tile size"
            );
            // Tile-size-invariant dense router matmul matches standard matmul.
            let x_r = Tensor::from_vec(values(35 * 512, 7, 1.0), (35, 512), &device)?;
            let w_r = Tensor::from_vec(values(192 * 512, 8, 0.1), (192, 512), &device)?;
            let expected_r = x_r.matmul(&w_r.t()?)?.flatten_all()?.to_vec1::<f32>()?;
            let actual_r = math::dense_rows(&x_r, &w_r)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            for (i, (a, b)) in actual_r.iter().zip(&expected_r).enumerate() {
                anyhow::ensure!(
                    (a - b).abs() <= 1e-4 * (1.0 + b.abs()),
                    "dense_rows elem {i}: {a} vs {b}"
                );
            }
            let part_r = math::dense_rows(&x_r.narrow(0, 3, 5)?.contiguous()?, &w_r)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            anyhow::ensure!(
                part_r == actual_r[3 * 192..8 * 192],
                "dense_rows depends on tile size"
            );
            // Fused hc_collapse_rms matches hc_collapse + rms_norm.
            let norm_w = Tensor::from_vec(values(w, 9, 1.0), w, &device)?;
            let fused_rows = math::hc_collapse_rms_rows(&residual, &splits, 24, &norm_w, 1e-6)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let ref_rows = math::rms_norm(&collapsed, &norm_w, 1e-6)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            for (i, (a, b)) in fused_rows.iter().zip(&ref_rows).enumerate() {
                anyhow::ensure!(
                    (a - b).abs() <= b.abs() * (1.0 / 128.0) + 1e-5,
                    "collapse_rms_rows elem {i}: {a} vs {b}"
                );
            }
            let r0 = residual.get(0)?.contiguous()?;
            let s0 = math::HcSplit::from_backing(splits.get(0)?.contiguous()?)?;
            let fused_one = math::hc_collapse_rms(&r0, s0.pre(), &norm_w, 1e-6)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            anyhow::ensure!(
                fused_one == fused_rows[..w],
                "collapse_rms single row differs from rows"
            );
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_tile_attention_with_rope_matches_separate_rope() -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        let rope = math::Rope::for_layer(6)?;
        for (raw_prev, tokens, first_pos, selected) in [
            (0usize, 5usize, 0u32, false),
            (127usize, 19usize, 320u32, true),
        ] {
            let q_raw = Tensor::from_vec(
                values(tokens * super::HEADS * super::WIDTH, 11, 0.3),
                (tokens * super::HEADS, super::WIDTH),
                &device,
            )?;
            // Production Q enters `attend_tile` already BF16-rounded.
            let q = math::bf16(&q_raw)?;
            let raw = Tensor::from_vec(
                values((raw_prev + tokens) * super::WIDTH, 12, 1.0),
                (raw_prev + tokens, super::WIDTH),
                &device,
            )?;
            let comp = Tensor::from_vec(
                values(300 * super::WIDTH, 13, 1.0),
                (300, super::WIDTH),
                &device,
            )?;
            let sinks = Tensor::from_vec(values(super::HEADS, 14, 1.5), super::HEADS, &device)?;
            let sel = if selected {
                let mut rows = Vec::with_capacity(2 * tokens);
                let mut ids = Vec::new();
                for t in 0..tokens {
                    let count = (t * 17 + 7) % 80;
                    rows.extend([ids.len() as u32, count as u32]);
                    for k in 0..count {
                        ids.push(((t * 13 + k * 7) % 300) as f32);
                    }
                }
                Some(super::TileSelection {
                    ids: Some(Tensor::from_vec(ids.clone(), ids.len(), &device)?),
                    rows,
                })
            } else {
                None
            };
            let fused = super::forward_with_rope(
                &q,
                &raw,
                raw_prev,
                selected.then_some(&comp),
                sel.as_ref(),
                &sinks,
                &rope,
                first_pos,
            )?;
            let q_roped = rope.apply_rows(&q, first_pos, super::HEADS, 1, false, false)?;
            let separate = super::forward(
                &q_roped,
                &raw,
                raw_prev,
                selected.then_some(&comp),
                sel.as_ref(),
                &sinks,
            )?;
            let expected = rope.apply_rows(&separate, first_pos, super::HEADS, 1, true, true)?;
            let got_v = fused.flatten_all()?.to_vec1::<f32>()?;
            let exp_v = expected.flatten_all()?.to_vec1::<f32>()?;
            for (i, (&a, &b)) in got_v.iter().zip(&exp_v).enumerate() {
                anyhow::ensure!(
                    (a - b).abs() <= b.abs() * (1.0 / 64.0) + 1e-3,
                    "tile_attention_with_rope elem {i} (raw_prev={raw_prev}, tokens={tokens}): got={a} exp={b}"
                );
            }
        }
        device.synchronize()?;
        Ok(())
    }
}
