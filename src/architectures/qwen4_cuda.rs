//! Fused CUDA kernels for Qwen4 (`qwen4exp`).
//!
//! The CUDA counterpart of `qwen4_metal.rs`: each kernel replaces a run of
//! small tensor ops in `qwen4exp.rs`, whose plain versions stay the CPU path
//! and the reference. Activations are F32 and stay F32 through the quantized
//! products here (no Q8_1 activation rounding), so one to eight rows give the
//! same values whether they run alone or together.
//!
//! No kernel copies device memory to the host, so a decode step built from
//! them can be recorded as a CUDA graph.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{Arc, OnceLock};

use candle_core::backend::BackendStorage;
use candle_core::cuda_backend::cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchArgs, LaunchConfig, PushKernelArg,
    SyncOnDrop,
};
use candle_core::cuda_backend::cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};
use candle_core::cuda_backend::{DeviceId, WrapErr};
use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{CudaDevice, CudaStorage, DType, Layout, Result, Shape, Storage, Tensor};

const MODULE: &str = "dinf_qwen4_v11";

/// Most rows the matrix-vector kernels take; longer inputs use matrix products.
pub(super) const MATVEC_MAX_ROWS: usize = 8;
/// Most experts the routing kernel ranks (one thread per expert).
pub(super) const ROUTE_MAX_EXPERTS: usize = 256;
/// Most routes per token the routing kernel selects.
pub(super) const ROUTE_MAX_TOP_K: usize = 32;

const SOURCE: &str = r#"
#define Q4_NEG_INF __int_as_float(0xff800000)

static __device__ __forceinline__ float q4_warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, mask);
    }
    return value;
}

static __device__ __forceinline__ float q4_warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask));
    }
    return value;
}

static __device__ __forceinline__ float q4_h2f(unsigned short bits) {
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

static __device__ __forceinline__ unsigned short q4_f2h(float value) {
    unsigned short bits;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return bits;
}

static __device__ __forceinline__ float q4_half(const unsigned char *bytes) {
    const unsigned short bits = (unsigned short) bytes[0] | ((unsigned short) bytes[1] << 8);
    return q4_h2f(bits);
}

static __device__ __forceinline__ float q4_bf16(unsigned short bits) {
    return __uint_as_float((unsigned int) bits << 16);
}

static __device__ __forceinline__ float q4_sigmoid(float value) {
    return 1.0f / (1.0f + expf(-value));
}

static __device__ __forceinline__ float4 q4_load_f4(const float *p) {
    if ((((unsigned long long) p) & 15ull) == 0ull) {
        return __ldg((const float4 *) p);
    }
    return make_float4(__ldg(&p[0]), __ldg(&p[1]), __ldg(&p[2]), __ldg(&p[3]));
}

// All Q4_K (144B), Q6_K (210B), and Q8_0 (34B) blocks are at least 2-byte aligned.
static __device__ __forceinline__ unsigned int q4_u32_2b(const unsigned char *p) {
    if ((((unsigned long long) p) & 3ull) == 0ull) {
        return __ldg((const unsigned int *) p);
    }
    const unsigned short *u = (const unsigned short *) p;
    return (unsigned int) __ldg(&u[0]) | ((unsigned int) __ldg(&u[1]) << 16);
}

static __device__ __forceinline__ float q4_bf16x8_dot(uint4 p, float4 a, float4 b, float sum) {
    sum = fmaf(__uint_as_float(p.x << 16), a.x, sum);
    sum = fmaf(__uint_as_float(p.x & 0xffff0000u), a.y, sum);
    sum = fmaf(__uint_as_float(p.y << 16), a.z, sum);
    sum = fmaf(__uint_as_float(p.y & 0xffff0000u), a.w, sum);
    sum = fmaf(__uint_as_float(p.z << 16), b.x, sum);
    sum = fmaf(__uint_as_float(p.z & 0xffff0000u), b.y, sum);
    sum = fmaf(__uint_as_float(p.w << 16), b.z, sum);
    sum = fmaf(__uint_as_float(p.w & 0xffff0000u), b.w, sum);
    return sum;
}

static __device__ __forceinline__ float q4_f16x8_dot(uint4 p, float4 a, float4 b, float sum) {
    sum = fmaf(q4_h2f((unsigned short) p.x), a.x, sum);
    sum = fmaf(q4_h2f((unsigned short) (p.x >> 16)), a.y, sum);
    sum = fmaf(q4_h2f((unsigned short) p.y), a.z, sum);
    sum = fmaf(q4_h2f((unsigned short) (p.y >> 16)), a.w, sum);
    sum = fmaf(q4_h2f((unsigned short) p.z), b.x, sum);
    sum = fmaf(q4_h2f((unsigned short) (p.z >> 16)), b.y, sum);
    sum = fmaf(q4_h2f((unsigned short) p.w), b.z, sum);
    sum = fmaf(q4_h2f((unsigned short) (p.w >> 16)), b.w, sum);
    return sum;
}

// Coalesced 32-lane Q4_K superblock (256 elements = 144 bytes):
// 1 `uint4` header broadcast + 1 coalesced `uint32` quant load + 2 `float4`s of `x`.
static __device__ __forceinline__ void q4_q4k_load_x(
    const float *xr, int sb, int lane, float4 &x0, float4 &x1, float &s0, float &s1) {
    const int chunk = lane >> 3;
    const int pos = (lane & 7) * 4;
    const float *base = xr + sb * 256 + chunk * 64 + pos;
    x0 = q4_load_f4(base);
    x1 = q4_load_f4(base + 32);
    s0 = (x0.x + x0.y) + (x0.z + x0.w);
    s1 = (x1.x + x1.y) + (x1.z + x1.w);
}

static __device__ __forceinline__ float q4_q4k_dot_sb(
    const unsigned char *row, int sb, int lane, float4 x0, float4 x1, float s0, float s1) {
    const unsigned char *p = row + (long long) sb * 144;
    float d, dmin;
    unsigned int w0, w1, w2, q;
    if ((((unsigned long long) p) & 15ull) == 0ull) {
        const uint4 hdr = __ldg((const uint4 *) p);
        d = q4_h2f((unsigned short) hdr.x);
        dmin = q4_h2f((unsigned short) (hdr.x >> 16));
        w0 = hdr.y;
        w1 = hdr.z;
        w2 = hdr.w;
        q = __ldg((const unsigned int *) (p + 16 + 4 * lane));
    } else {
        const unsigned int dm = q4_u32_2b(p);
        d = q4_h2f((unsigned short) dm);
        dmin = q4_h2f((unsigned short) (dm >> 16));
        w0 = q4_u32_2b(p + 4);
        w1 = q4_u32_2b(p + 8);
        w2 = q4_u32_2b(p + 12);
        q = q4_u32_2b(p + 16 + 4 * lane);
    }
    const int chunk = lane >> 3;
    const int sh = (chunk & 1) * 16;
    unsigned int sc0, sc1, mn0, mn1;
    if (chunk < 2) {
        const unsigned int pd = w0 >> sh;
        const unsigned int pm = w1 >> sh;
        sc0 = pd & 63u;
        sc1 = (pd >> 8) & 63u;
        mn0 = pm & 63u;
        mn1 = (pm >> 8) & 63u;
    } else {
        const unsigned int p0 = w0 >> sh;
        const unsigned int p1 = w1 >> sh;
        const unsigned int p2 = w2 >> sh;
        sc0 = (p2 & 15u) | (((p0 >> 6) & 3u) << 4);
        sc1 = ((p2 >> 8) & 15u) | (((p0 >> 14) & 3u) << 4);
        mn0 = ((p2 >> 4) & 15u) | (((p1 >> 6) & 3u) << 4);
        mn1 = ((p2 >> 12) & 15u) | (((p1 >> 14) & 3u) << 4);
    }
    const float dot0 = fmaf((float) (q & 15u), x0.x,
                       fmaf((float) ((q >> 8) & 15u), x0.y,
                       fmaf((float) ((q >> 16) & 15u), x0.z,
                            (float) ((q >> 24) & 15u) * x0.w)));
    const float dot1 = fmaf((float) ((q >> 4) & 15u), x1.x,
                       fmaf((float) ((q >> 12) & 15u), x1.y,
                       fmaf((float) ((q >> 20) & 15u), x1.z,
                            (float) (q >> 28) * x1.w)));
    return d * ((float) sc0 * dot0 + (float) sc1 * dot1)
         - dmin * ((float) mn0 * s0 + (float) mn1 * s1);
}

// Coalesced 32-lane Q6_K superblock (256 elements = 210 bytes):
// ql is read linearly at p + 4 * lane across all 32 lanes.
static __device__ __forceinline__ void q4_q6k_load_x(
    const float *xr, int sb, int lane, float4 &x0, float4 &x1) {
    const int half_idx = lane >> 4;
    const int sub = (lane >> 3) & 1;
    const int pos = (lane & 7) * 4;
    const float *base = xr + sb * 256 + half_idx * 128 + sub * 32 + pos;
    x0 = q4_load_f4(base);
    x1 = q4_load_f4(xr + sb * 256 + half_idx * 128 + 64 + sub * 32 + pos);
}

static __device__ __forceinline__ float q4_q6k_dot_sb(
    const unsigned char *row, int sb, int lane, float4 x0, float4 x1) {
    const unsigned char *p = row + (long long) sb * 210;
    const int half_idx = lane >> 4;
    const int sub = (lane >> 3) & 1;
    const int pos = (lane & 7) * 4;
    const int hi16 = (lane >> 2) & 1;
    unsigned int ql4, qh4;
    if ((((unsigned long long) p) & 3ull) == 0ull) {
        ql4 = __ldg((const unsigned int *) (p + 4 * lane));
        qh4 = __ldg((const unsigned int *) (p + 128 + half_idx * 32 + pos));
    } else {
        ql4 = q4_u32_2b(p + 4 * lane);
        qh4 = q4_u32_2b(p + 128 + half_idx * 32 + pos);
    }
    const signed char *sc = (const signed char *) (p + 192);
    const float sc0 = (float) __ldg(&sc[half_idx * 8 + sub * 2 + hi16]);
    const float sc1 = (float) __ldg(&sc[half_idx * 8 + (sub + 2) * 2 + hi16]);
    const float d = q4_h2f(__ldg((const unsigned short *) (p + 208)));
    const int qh_sh0 = sub * 2;
    const int qh_sh1 = qh_sh0 + 4;

    const int q00 = (int) ((ql4 & 15u) | (((qh4 >> qh_sh0) & 3u) << 4)) - 32;
    const int q01 = (int) (((ql4 >> 8) & 15u) | ((((qh4 >> 8) >> qh_sh0) & 3u) << 4)) - 32;
    const int q02 = (int) (((ql4 >> 16) & 15u) | ((((qh4 >> 16) >> qh_sh0) & 3u) << 4)) - 32;
    const int q03 = (int) (((ql4 >> 24) & 15u) | ((((qh4 >> 24) >> qh_sh0) & 3u) << 4)) - 32;

    const int q10 = (int) (((ql4 >> 4) & 15u) | (((qh4 >> qh_sh1) & 3u) << 4)) - 32;
    const int q11 = (int) (((ql4 >> 12) & 15u) | ((((qh4 >> 8) >> qh_sh1) & 3u) << 4)) - 32;
    const int q12 = (int) (((ql4 >> 20) & 15u) | ((((qh4 >> 16) >> qh_sh1) & 3u) << 4)) - 32;
    const int q13 = (int) (((ql4 >> 28) & 15u) | ((((qh4 >> 24) >> qh_sh1) & 3u) << 4)) - 32;

    const float dot0 = fmaf((float) q00, x0.x, fmaf((float) q01, x0.y, fmaf((float) q02, x0.z, (float) q03 * x0.w)));
    const float dot1 = fmaf((float) q10, x1.x, fmaf((float) q11, x1.y, fmaf((float) q12, x1.z, (float) q13 * x1.w)));
    return d * (sc0 * dot0 + sc1 * dot1);
}

static __device__ __forceinline__ float q4_q8_0_dot_blk(
    const unsigned char *row, int blk, int part, float4 x0, float4 x1) {
    const unsigned char *p = row + (long long) blk * 34;
    const float d = q4_h2f(__ldg((const unsigned short *) p));
    const unsigned int q0 = q4_u32_2b(p + 2 + part * 8);
    const unsigned int q1 = q4_u32_2b(p + 6 + part * 8);
    float acc = 0.0f;
    acc = fmaf((float) (signed char) (q0 & 0xffu), x0.x, acc);
    acc = fmaf((float) (signed char) ((q0 >> 8) & 0xffu), x0.y, acc);
    acc = fmaf((float) (signed char) ((q0 >> 16) & 0xffu), x0.z, acc);
    acc = fmaf((float) (signed char) (q0 >> 24), x0.w, acc);
    acc = fmaf((float) (signed char) (q1 & 0xffu), x1.x, acc);
    acc = fmaf((float) (signed char) ((q1 >> 8) & 0xffu), x1.y, acc);
    acc = fmaf((float) (signed char) ((q1 >> 16) & 0xffu), x1.z, acc);
    acc = fmaf((float) (signed char) (q1 >> 24), x1.w, acc);
    return d * acc;
}

// 1-warp M-row quantized dot product (zero shared memory, zero __syncthreads,
// M-way activation register reuse for wide output matrices >= 4096 rows).
template <int M>
static __device__ __forceinline__ void q4_qrows_dot_1w(
    const float *xr, const unsigned char *w_base, long long row_bytes,
    int fmt, int cols, int valid_rows, int lane, float *acc) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
        acc[m] = 0.0f;
    }
    if (fmt == 144) {
        const int sbs = cols >> 8;
        for (int sb = 0; sb < sbs; ++sb) {
            float4 x0, x1;
            float s0, s1;
            q4_q4k_load_x(xr, sb, lane, x0, x1, s0, s1);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                if (m < valid_rows) {
                    acc[m] += q4_q4k_dot_sb(w_base + m * row_bytes, sb, lane, x0, x1, s0, s1);
                }
            }
        }
    } else if (fmt == 210) {
        const int sbs = cols >> 8;
        for (int sb = 0; sb < sbs; ++sb) {
            float4 x0, x1;
            q4_q6k_load_x(xr, sb, lane, x0, x1);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                if (m < valid_rows) {
                    acc[m] += q4_q6k_dot_sb(w_base + m * row_bytes, sb, lane, x0, x1);
                }
            }
        }
    } else {
        const int total_blks = cols >> 5;
        const int grp = lane >> 2;
        const int part = lane & 3;
        for (int base_blk = 0; base_blk < total_blks; base_blk += 8) {
            const int blk = base_blk + grp;
            if (blk < total_blks) {
                const float4 x0 = q4_load_f4(xr + blk * 32 + part * 8);
                const float4 x1 = q4_load_f4(xr + blk * 32 + part * 8 + 4);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    if (m < valid_rows) {
                        acc[m] += q4_q8_0_dot_blk(w_base + m * row_bytes, blk, part, x0, x1);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        acc[m] = q4_warp_sum(acc[m]);
    }
}

// 4-warp (128-thread) K-parallel quantized dot product: warps 0..3 stream 4
// adjacent superblocks of the same weight row simultaneously in DRAM.
template <int M>
static __device__ __forceinline__ void q4_qrows_dot_4w(
    const float *xr, const unsigned char *w_base, long long row_bytes,
    int fmt, int cols, int valid_rows, int warp_id, int lane,
    float smem[M][3], float *out_vals) {
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        acc[m] = 0.0f;
    }
    if (fmt == 144) {
        const int sbs = cols >> 8;
        for (int sb = warp_id; sb < sbs; sb += 4) {
            float4 x0, x1;
            float s0, s1;
            q4_q4k_load_x(xr, sb, lane, x0, x1, s0, s1);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                if (m < valid_rows) {
                    acc[m] += q4_q4k_dot_sb(w_base + m * row_bytes, sb, lane, x0, x1, s0, s1);
                }
            }
        }
    } else if (fmt == 210) {
        const int sbs = cols >> 8;
        for (int sb = warp_id; sb < sbs; sb += 4) {
            float4 x0, x1;
            q4_q6k_load_x(xr, sb, lane, x0, x1);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                if (m < valid_rows) {
                    acc[m] += q4_q6k_dot_sb(w_base + m * row_bytes, sb, lane, x0, x1);
                }
            }
        }
    } else {
        const int total_blks = cols >> 5;
        const int grp = lane >> 2;
        const int part = lane & 3;
        for (int base_blk = warp_id * 8; base_blk < total_blks; base_blk += 32) {
            const int blk = base_blk + grp;
            if (blk < total_blks) {
                const float4 x0 = q4_load_f4(xr + blk * 32 + part * 8);
                const float4 x1 = q4_load_f4(xr + blk * 32 + part * 8 + 4);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    if (m < valid_rows) {
                        acc[m] += q4_q8_0_dot_blk(w_base + m * row_bytes, blk, part, x0, x1);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        acc[m] = q4_warp_sum(acc[m]);
        if (warp_id > 0 && lane == 0) {
            smem[m][warp_id - 1] = acc[m];
        }
    }
    __syncthreads();
    if (warp_id == 0 && lane == 0) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            out_vals[m] = (acc[m] + smem[m][0]) + (smem[m][1] + smem[m][2]);
        }
    }
}

// 4-warp K-parallel quantized matvec (1 or 2 rows per 128-thread block).
extern "C" __global__ void q4_qmatvec(
    const float *x, long long x_stride, const unsigned char *w, float *out,
    int tokens, int rows, int cols, int fmt, long long row_bytes, int rows_per_block) {
    __shared__ float smem[2][3];
    const int tiles_per_tok = (rows + rows_per_block - 1) / rows_per_block;
    const long long block = blockIdx.x;
    if (block >= (long long) tokens * tiles_per_tok) {
        return;
    }
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long t = block / tiles_per_tok;
    const int r0 = (int) (block - t * tiles_per_tok) * rows_per_block;
    const int valid = min(rows_per_block, rows - r0);
    const float *xr = x + t * x_stride;
    const unsigned char *w_base = w + (long long) r0 * row_bytes;
    if (rows_per_block == 2) {
        float acc[2];
        q4_qrows_dot_4w<2>(xr, w_base, row_bytes, fmt, cols, valid, warp_id, lane, smem, acc);
        if (warp_id == 0 && lane == 0) {
            out[t * rows + r0] = acc[0];
            if (valid > 1) {
                out[t * rows + r0 + 1] = acc[1];
            }
        }
    } else {
        float acc[1];
        q4_qrows_dot_4w<1>(xr, w_base, row_bytes, fmt, cols, 1, warp_id, lane, smem, acc);
        if (warp_id == 0 && lane == 0) {
            out[t * rows + r0] = acc[0];
        }
    }
}

// Fused quantized matvec + BF16 side projection (e.g. DeltaNet qkv_gate + beta_alpha)
// sharing input `x` in one launch (128 threads = 4 K-parallel warps per block,
// `ba_rows` piggybacked onto CTAs `0..ba_rows-1` for zero tail wave!).
extern "C" __global__ void q4_qmatvec_ba(
    const float *x, long long x_stride,
    const unsigned char *w, float *out, int rows, int fmt, long long row_bytes,
    const unsigned short *ba_w, float *ba_out, int ba_rows,
    int tokens, int cols) {
    __shared__ float smem[3][3];
    const int q_tiles = (rows + 1) >> 1;
    const int tiles_per_tok = q_tiles > ba_rows ? q_tiles : ba_rows;
    const long long block = blockIdx.x;
    if (block >= (long long) tokens * tiles_per_tok) {
        return;
    }
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const long long t = block / tiles_per_tok;
    const int tile = (int) (block - t * tiles_per_tok);
    const float *xr = x + t * x_stride;

    const bool do_q = tile < q_tiles;
    const bool do_ba = tile < ba_rows;
    const int r0 = tile * 2;
    const int valid = do_q ? min(2, rows - r0) : 0;
    float acc0 = 0.0f, acc1 = 0.0f;
    if (do_q) {
        const unsigned char *w_base = w + (long long) r0 * row_bytes;
        if (fmt == 144) {
            const int sbs = cols >> 8;
            for (int sb = warp_id; sb < sbs; sb += 4) {
                float4 x0, x1;
                float s0, s1;
                q4_q4k_load_x(xr, sb, lane, x0, x1, s0, s1);
                acc0 += q4_q4k_dot_sb(w_base, sb, lane, x0, x1, s0, s1);
                if (valid > 1) {
                    acc1 += q4_q4k_dot_sb(w_base + row_bytes, sb, lane, x0, x1, s0, s1);
                }
            }
        } else if (fmt == 210) {
            const int sbs = cols >> 8;
            for (int sb = warp_id; sb < sbs; sb += 4) {
                float4 x0, x1;
                q4_q6k_load_x(xr, sb, lane, x0, x1);
                acc0 += q4_q6k_dot_sb(w_base, sb, lane, x0, x1);
                if (valid > 1) {
                    acc1 += q4_q6k_dot_sb(w_base + row_bytes, sb, lane, x0, x1);
                }
            }
        } else {
            const int total_blks = cols >> 5;
            const int grp = lane >> 2;
            const int part = lane & 3;
            for (int base_blk = warp_id * 8; base_blk < total_blks; base_blk += 32) {
                const int blk = base_blk + grp;
                if (blk < total_blks) {
                    const float4 x0 = q4_load_f4(xr + blk * 32 + part * 8);
                    const float4 x1 = q4_load_f4(xr + blk * 32 + part * 8 + 4);
                    acc0 += q4_q8_0_dot_blk(w_base, blk, part, x0, x1);
                    if (valid > 1) {
                        acc1 += q4_q8_0_dot_blk(w_base + row_bytes, blk, part, x0, x1);
                    }
                }
            }
        }
        acc0 = q4_warp_sum(acc0);
        if (valid > 1) {
            acc1 = q4_warp_sum(acc1);
        }
        if (warp_id > 0 && lane == 0) {
            smem[0][warp_id - 1] = acc0;
            smem[1][warp_id - 1] = acc1;
        }
    }

    float ba_sum = 0.0f;
    if (do_ba) {
        const unsigned short *row0 = ba_w + (long long) tile * cols;
        if ((cols & 7) == 0 && (((unsigned long long) row0) & 15ull) == 0ull) {
            const uint4 *w0 = (const uint4 *) row0;
            const int n8 = cols >> 3;
            for (int c = tid; c < n8; c += 128) {
                ba_sum = q4_bf16x8_dot(__ldg(&w0[c]), q4_load_f4(xr + 8 * c), q4_load_f4(xr + 8 * c + 4), ba_sum);
            }
        } else {
            for (int c = tid; c < cols; c += 128) {
                ba_sum = fmaf(q4_bf16(__ldg(&row0[c])), __ldg(&xr[c]), ba_sum);
            }
        }
        ba_sum = q4_warp_sum(ba_sum);
        if (warp_id > 0 && lane == 0) {
            smem[2][warp_id - 1] = ba_sum;
        }
    }
    __syncthreads();
    if (tid == 0) {
        if (do_q) {
            out[t * rows + r0] = (acc0 + smem[0][0]) + (smem[0][1] + smem[0][2]);
            if (valid > 1) {
                out[t * rows + r0 + 1] = (acc1 + smem[1][0]) + (smem[1][1] + smem[1][2]);
            }
        }
        if (do_ba) {
            ba_out[t * ba_rows + tile] = (ba_sum + smem[2][0]) + (smem[2][1] + smem[2][2]);
        }
    }
}

// Up to five quantized projections sharing input `x` in one launch (e.g. QSA Q, K, V, idx_k, idx_q):
// 128 threads = 4 K-parallel warps per block, 2 rows per block, Cycle-1 DRAM issue.
extern "C" __global__ void q4_qmatvec3(
    const float *x, long long x_stride,
    const unsigned char *w0, float *out0, int rows0, int fmt0, long long rb0,
    const unsigned char *w1, float *out1, int rows1, int fmt1, long long rb1,
    const unsigned char *w2, float *out2, int rows2, int fmt2, long long rb2,
    const unsigned char *w3, float *out3, int rows3, int fmt3, long long rb3,
    const unsigned char *w4, float *out4, int rows4, int fmt4, long long rb4,
    int tokens, int cols) {
    __shared__ float smem[2][3];
    const int t0 = (rows0 + 1) >> 1;
    const int t1 = (rows1 + 1) >> 1;
    const int t2 = (rows2 + 1) >> 1;
    const int t3 = (rows3 + 1) >> 1;
    const int t4 = (rows4 + 1) >> 1;
    const int tiles_per_tok = t0 + t1 + t2 + t3 + t4;
    const long long block = blockIdx.x;
    if (block >= (long long) tokens * tiles_per_tok) {
        return;
    }
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long t = block / tiles_per_tok;
    int tile = (int) (block - t * tiles_per_tok);
    const unsigned char *w;
    float *out;
    int rows, fmt;
    long long rb;
    if (tile < t0) {
        w = w0; out = out0; rows = rows0; fmt = fmt0; rb = rb0;
    } else if (tile < t0 + t1) {
        tile -= t0;
        w = w1; out = out1; rows = rows1; fmt = fmt1; rb = rb1;
    } else if (tile < t0 + t1 + t2) {
        tile -= t0 + t1;
        w = w2; out = out2; rows = rows2; fmt = fmt2; rb = rb2;
    } else if (tile < t0 + t1 + t2 + t3) {
        tile -= t0 + t1 + t2;
        w = w3; out = out3; rows = rows3; fmt = fmt3; rb = rb3;
    } else {
        tile -= t0 + t1 + t2 + t3;
        w = w4; out = out4; rows = rows4; fmt = fmt4; rb = rb4;
    }
    const int r0 = tile * 2;
    const int valid = min(2, rows - r0);
    float acc[2];
    q4_qrows_dot_4w<2>(x + t * x_stride, w + (long long) r0 * rb, rb, fmt, cols, valid, warp_id, lane, smem, acc);
    if (warp_id == 0 && lane == 0) {
        out[t * rows + r0] = acc[0];
        if (valid > 1) {
            out[t * rows + r0 + 1] = acc[1];
        }
    }
}

// 8-warp (256-thread) K-parallel F32 matvec for router rows [rows, cols]:
// When `rows >= 256` (`257 = 256 + 1`), computes 2 rows per 256-thread block
// (`128` blocks = 8 warps/SM across all 128 SMs in 1 single wave!) with block 0
// also handling any trailing odd row (`rows - 1`).
extern "C" __global__ void q4_f32_matvec(
    const float *x, long long x_stride, const float *w, float *out,
    int tokens, int rows, int cols) {
    __shared__ float smem[3][7];
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    const int n_warps = bdim >> 5;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (rows >= 256) {
        const int tiles = rows >> 1;
        const long long block = blockIdx.x;
        if (block >= (long long) tokens * tiles) {
            return;
        }
        const long long t = block / tiles;
        const int tile = (int) (block - t * tiles);
        const int r0 = tile * 2;
        const bool has_extra = ((rows & 1) != 0) && (tile == 0);
        const float *xr = x + t * x_stride;
        const float *wr0 = w + (long long) r0 * cols;
        const float *wr1 = wr0 + cols;
        const float *wr2 = has_extra ? (w + (long long) (rows - 1) * cols) : 0;
        float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f;
        if ((cols & 3) == 0 && (((unsigned long long) w) & 15ull) == 0ull) {
            const float4 *w40 = (const float4 *) wr0;
            const float4 *w41 = (const float4 *) wr1;
            const float4 *w42 = (const float4 *) wr2;
            const int n4 = cols >> 2;
            for (int c = tid; c < n4; c += bdim) {
                const float4 xv = q4_load_f4(xr + 4 * c);
                const float4 v0 = __ldg(&w40[c]);
                const float4 v1 = __ldg(&w41[c]);
                sum0 = fmaf(v0.x, xv.x, fmaf(v0.y, xv.y, fmaf(v0.z, xv.z, fmaf(v0.w, xv.w, sum0))));
                sum1 = fmaf(v1.x, xv.x, fmaf(v1.y, xv.y, fmaf(v1.z, xv.z, fmaf(v1.w, xv.w, sum1))));
                if (has_extra) {
                    const float4 v2 = __ldg(&w42[c]);
                    sum2 = fmaf(v2.x, xv.x, fmaf(v2.y, xv.y, fmaf(v2.z, xv.z, fmaf(v2.w, xv.w, sum2))));
                }
            }
        } else {
            for (int c = tid; c < cols; c += bdim) {
                const float xv = __ldg(&xr[c]);
                sum0 = fmaf(__ldg(&wr0[c]), xv, sum0);
                sum1 = fmaf(__ldg(&wr1[c]), xv, sum1);
                if (has_extra) {
                    sum2 = fmaf(__ldg(&wr2[c]), xv, sum2);
                }
            }
        }
        sum0 = q4_warp_sum(sum0);
        sum1 = q4_warp_sum(sum1);
        if (has_extra) {
            sum2 = q4_warp_sum(sum2);
        }
        if (warp_id > 0 && lane == 0) {
            smem[0][warp_id - 1] = sum0;
            smem[1][warp_id - 1] = sum1;
            if (has_extra) {
                smem[2][warp_id - 1] = sum2;
            }
        }
        __syncthreads();
        if (tid == 0) {
            for (int k = 0; k < n_warps - 1; ++k) {
                sum0 += smem[0][k];
                sum1 += smem[1][k];
                if (has_extra) {
                    sum2 += smem[2][k];
                }
            }
            out[t * rows + r0] = sum0;
            out[t * rows + r0 + 1] = sum1;
            if (has_extra) {
                out[t * rows + rows - 1] = sum2;
            }
        }
        return;
    }
    const long long block = blockIdx.x;
    if (block >= (long long) tokens * rows) {
        return;
    }
    const long long t = block / rows;
    const long long r = block - t * rows;
    const float *xr = x + t * x_stride;
    const float *wr = w + r * cols;
    float sum = 0.0f;
    if ((cols & 3) == 0 && (((unsigned long long) wr) & 15ull) == 0ull) {
        const float4 *w4 = (const float4 *) wr;
        const int n4 = cols >> 2;
        for (int c = tid; c < n4; c += 128) {
            const float4 wv = __ldg(&w4[c]);
            const float4 xv = q4_load_f4(xr + 4 * c);
            sum = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, sum))));
        }
    } else {
        for (int c = tid; c < cols; c += 128) {
            sum = fmaf(__ldg(&wr[c]), __ldg(&xr[c]), sum);
        }
    }
    sum = q4_warp_sum(sum);
    if (warp_id > 0 && lane == 0) {
        smem[0][warp_id - 1] = sum;
    }
    __syncthreads();
    if (tid == 0) {
        out[block] = (sum + smem[0][0]) + (smem[0][1] + smem[0][2]);
    }
}

// Wide BF16 matvec: 4 or 8 warps (128 or 256 threads) split K with uint4 loads.
// When `rows_per_block == 0`, runs in zero-tail-wave HC mode (`split` blocks
// per token, 256 threads = 8 warps/block = 16 warps/SM across 128 SMs).
extern "C" __global__ void q4_bf16_matvec_wide(
    const float *x, long long x_stride, const unsigned short *w, float *out, float *out2,
    int tokens, int rows, int cols, int split, int silu, float scale, int rows_per_block) {
    __shared__ float partials[2][8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bdim = blockDim.x;
    const int n_warps = bdim >> 5;
    const int n8 = cols >> 3;

    if (rows_per_block == 0) {
        const int block = blockIdx.x;
        if (block >= tokens * split) {
            return;
        }
        const int t = block / split;
        const int r0 = block - t * split;
        const int extra = rows - split;
        const bool has_inj = r0 < extra;
        const float *xr = x + (long long) t * x_stride;
        const uint4 *w0 = (const uint4 *) (w + (long long) r0 * cols);
        const uint4 *w1 = has_inj ? (const uint4 *) (w + (long long) (split + r0) * cols) : 0;
        float sum0 = 0.0f;
        float sum1 = 0.0f;
#pragma unroll 4
        for (int c = tid; c < n8; c += bdim) {
            const float4 a = q4_load_f4(xr + 8 * c);
            const float4 b = q4_load_f4(xr + 8 * c + 4);
            sum0 = q4_bf16x8_dot(__ldg(&w0[c]), a, b, sum0);
            if (has_inj) {
                sum1 = q4_bf16x8_dot(__ldg(&w1[c]), a, b, sum1);
            }
        }
        sum0 = q4_warp_sum(sum0);
        if (has_inj) {
            sum1 = q4_warp_sum(sum1);
        }
        if (lane == 0) {
            partials[0][warp] = sum0;
            if (has_inj) {
                partials[1][warp] = sum1;
            }
        }
        __syncthreads();
        if (tid == 0) {
            float s0 = 0.0f;
            float s1 = 0.0f;
            for (int k = 0; k < n_warps; ++k) {
                s0 += partials[0][k];
                if (has_inj) {
                    s1 += partials[1][k];
                }
            }
            const float v0 = s0 * scale;
            out[(long long) t * split + r0] = silu ? v0 * q4_sigmoid(v0) : v0;
            if (has_inj) {
                out2[(long long) t * extra + r0] = s1 * scale;
            }
        }
        return;
    }

    const int tiles_per_tok = (rows + rows_per_block - 1) / rows_per_block;
    const int block = blockIdx.x;
    if (block >= tokens * tiles_per_tok) {
        return;
    }
    const int t = block / tiles_per_tok;
    const int r0 = (block - t * tiles_per_tok) * rows_per_block;
    const bool has_r1 = (rows_per_block == 2) && (r0 + 1 < rows);
    const float *xr = x + (long long) t * x_stride;
    const uint4 *w0 = (const uint4 *) (w + (long long) r0 * cols);
    const uint4 *w1 = has_r1 ? (const uint4 *) (w + (long long) (r0 + 1) * cols) : 0;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (int c = tid; c < n8; c += 128) {
        const float4 a = q4_load_f4(xr + 8 * c);
        const float4 b = q4_load_f4(xr + 8 * c + 4);
        sum0 = q4_bf16x8_dot(__ldg(&w0[c]), a, b, sum0);
        if (has_r1) {
            sum1 = q4_bf16x8_dot(__ldg(&w1[c]), a, b, sum1);
        }
    }
    sum0 = q4_warp_sum(sum0);
    if (has_r1) {
        sum1 = q4_warp_sum(sum1);
    }
    if (lane == 0) {
        partials[0][warp] = sum0;
        if (has_r1) {
            partials[1][warp] = sum1;
        }
    }
    __syncthreads();
    if (tid == 0) {
        const float v0 = ((partials[0][0] + partials[0][1]) + (partials[0][2] + partials[0][3])) * scale;
        if (r0 < split) {
            out[(long long) t * split + r0] = silu ? v0 * q4_sigmoid(v0) : v0;
        } else {
            out2[(long long) t * (rows - split) + (r0 - split)] = v0;
        }
        if (has_r1) {
            const int r1 = r0 + 1;
            const float v1 = ((partials[1][0] + partials[1][1]) + (partials[1][2] + partials[1][3])) * scale;
            if (r1 < split) {
                out[(long long) t * split + r1] = silu ? v1 * q4_sigmoid(v1) : v1;
            } else {
                out2[(long long) t * (rows - split) + (r1 - split)] = v1;
            }
        }
    }
}

// sum = scale * sum_c w[r, c] x[t, c] for BF16 rows `w`, one warp per output.
extern "C" __global__ void q4_bf16_matvec(
    const float *x, long long x_stride, const unsigned short *w, float *out, float *out2,
    int tokens, int rows, int cols, int split, int silu, float scale) {
    const long long warp = (long long) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (warp >= (long long) tokens * rows) {
        return;
    }
    const long long t = warp / rows;
    const long long r = warp - t * rows;
    const float *xr = x + t * x_stride;
    const unsigned short *row = w + r * cols;
    float sum = 0.0f;
    if ((cols & 7) == 0 && (((unsigned long long) row) & 15ull) == 0ull) {
        const uint4 *w8 = (const uint4 *) row;
        const int n8 = cols >> 3;
        for (int c = lane; c < n8; c += 32) {
            const float4 a = q4_load_f4(xr + 8 * c);
            const float4 b = q4_load_f4(xr + 8 * c + 4);
            sum = q4_bf16x8_dot(__ldg(&w8[c]), a, b, sum);
        }
    } else {
        for (int c = lane; c < cols; c += 32) {
            sum = fmaf(q4_bf16(__ldg(&row[c])), __ldg(&xr[c]), sum);
        }
    }
    sum = q4_warp_sum(sum) * scale;
    if (lane == 0) {
        if (r < split) {
            out[t * split + r] = silu ? sum * q4_sigmoid(sum) : sum;
        } else {
            out2[t * (rows - split) + (r - split)] = sum;
        }
    }
}

// raw [tokens, rows] times `scale`: columns below `split` to out (SiLU),
// the others to out2.
extern "C" __global__ void q4_hc_down_post(
    const float *raw, float *out, float *out2, long long elements, int rows, int split,
    float scale) {
    const long long index = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= elements) {
        return;
    }
    const long long t = index / rows;
    const int r = (int) (index - t * rows);
    const float value = raw[index] * scale;
    if (r < split) {
        out[t * split + r] = value * q4_sigmoid(value);
    } else {
        out2[t * (rows - split) + (r - split)] = value;
    }
}

// One block per (token, stream) row of the hyper-connection residual
// [rows, hidden]. With `block` ([tokens, block_slots, hidden]), the row first
// gains (sum_slot block[t, slot]) * 2 * sigmoid(inject[row]). Register-caches
// float4 tiles when hidden <= 2048 and hidden % 4 == 0 so memory is read once.
extern "C" __global__ void q4_hc_norm(
    const float *res, const float *block, const float *inject, const float *gamma,
    float *out_res, float *out_xn, int rows, int hc, int hidden, int block_slots, float eps) {
    __shared__ float partials[32];
    const int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const int t = row / hc;
    const int s = row - t * hc;
    const float w = block ? 2.0f * q4_sigmoid(__ldg(&inject[row])) : 0.0f;

    if ((hidden & 3) == 0 && hidden <= (int) blockDim.x * 8) {
        const int n4 = hidden >> 2;
        const float4 *r4 = (const float4 *) (res + (long long) row * hidden);
        const float4 *b4 = block ? (const float4 *) (block + (long long) t * block_slots * hidden) : 0;
        float4 *or4 = out_res ? (float4 *) (out_res + (long long) row * hidden) : 0;
        float4 cached[2];
        float squares = 0.0f;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int i = (int) threadIdx.x + pass * (int) blockDim.x;
            if (i < n4) {
                float4 v = __ldg(&r4[i]);
                if (b4) {
                    float4 bsum = __ldg(&b4[i]);
                    for (int slot = 1; slot < block_slots; ++slot) {
                        const float4 bs = __ldg(&b4[(long long) slot * n4 + i]);
                        bsum.x += bs.x;
                        bsum.y += bs.y;
                        bsum.z += bs.z;
                        bsum.w += bs.w;
                    }
                    v.x = fmaf(bsum.x, w, v.x);
                    v.y = fmaf(bsum.y, w, v.y);
                    v.z = fmaf(bsum.z, w, v.z);
                    v.w = fmaf(bsum.w, w, v.w);
                }
                if (or4) {
                    or4[i] = v;
                }
                cached[pass] = v;
                squares = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, squares))));
            }
        }
        if (!out_xn) {
            return;
        }
        squares = q4_warp_sum(squares);
        const int lane = threadIdx.x & 31;
        if (lane == 0) {
            partials[threadIdx.x >> 5] = squares;
        }
        __syncthreads();
        const int warps = (int) (blockDim.x >> 5);
        float total = q4_warp_sum(lane < warps ? partials[lane] : 0.0f);
        const float inv_rms = rsqrtf(total / (float) hidden + eps);
        const float4 *g4 = (const float4 *) (gamma + (long long) s * hidden);
        float4 *ox4 = (float4 *) (out_xn + (long long) row * hidden);
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int i = (int) threadIdx.x + pass * (int) blockDim.x;
            if (i < n4) {
                const float4 gv = __ldg(&g4[i]);
                const float4 v = cached[pass];
                ox4[i] = make_float4(
                    v.x * inv_rms * gv.x,
                    v.y * inv_rms * gv.y,
                    v.z * inv_rms * gv.z,
                    v.w * inv_rms * gv.w);
            }
        }
        return;
    }

    const float *r = res + (long long) row * hidden;
    const float *b = block ? block + (long long) t * block_slots * hidden : 0;
    float squares = 0.0f;
    for (int h = threadIdx.x; h < hidden; h += blockDim.x) {
        float value = r[h];
        if (b) {
            float bsum = b[h];
            for (int slot = 1; slot < block_slots; ++slot) {
                bsum += b[(long long) slot * hidden + h];
            }
            value += bsum * w;
        }
        if (out_res) {
            out_res[(long long) row * hidden + h] = value;
        }
        squares = fmaf(value, value, squares);
    }
    if (!out_xn) {
        return;
    }
    squares = q4_warp_sum(squares);
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        partials[threadIdx.x >> 5] = squares;
    }
    __syncthreads();
    float total = 0.0f;
    for (int warp = 0; warp < (int) (blockDim.x >> 5); ++warp) {
        total += partials[warp];
    }
    const float inv_rms = rsqrtf(total / (float) hidden + eps);
    const float *g = gamma + (long long) s * hidden;
    for (int h = threadIdx.x; h < hidden; h += blockDim.x) {
        float value = r[h];
        if (b) {
            float bsum = b[h];
            for (int slot = 1; slot < block_slots; ++slot) {
                bsum += b[(long long) slot * hidden + h];
            }
            value += bsum * w;
        }
        out_xn[(long long) row * hidden + h] = value * inv_rms * g[h];
    }
}

// Fast rank=256 HC up projection + stream mix: lo[t, 0..256] fits in 2 float4s
// per lane in registers, and 1 warp computes 2 hidden outputs via uint4 loads.
extern "C" __global__ void q4_hc_up_mix_256(
    const float *lo, const unsigned short *w, const float *xn, float *out,
    int tokens, int hc, int hidden) {
    const long long warp = (long long) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int h_tiles = (hidden + 1) >> 1;
    if (warp >= (long long) tokens * h_tiles) {
        return;
    }
    const long long t = warp / h_tiles;
    const int h0 = (int) (warp - t * h_tiles) * 2;
    const bool has_h1 = h0 + 1 < hidden;
    const float *l = lo + t * 256;
    const float4 lo0 = q4_load_f4(l + 8 * lane);
    const float4 lo1 = q4_load_f4(l + 8 * lane + 4);
    float mixed0 = 0.0f;
    float mixed1 = 0.0f;
    if (hc == 4 && has_h1) {
        uint4 p0[4];
        uint4 p1[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint4 *row0 = (const uint4 *) (w + ((long long) s * hidden + h0) * 256);
            const uint4 *row1 = (const uint4 *) (w + ((long long) s * hidden + h0 + 1) * 256);
            p0[s] = __ldg(&row0[lane]);
            p1[s] = __ldg(&row1[lane]);
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float sum0 = q4_warp_sum(q4_bf16x8_dot(p0[s], lo0, lo1, 0.0f));
            const float sum1 = q4_warp_sum(q4_bf16x8_dot(p1[s], lo0, lo1, 0.0f));
            if (lane == 0) {
                const float2 xv = *(const float2 *) (&xn[(t * 4 + s) * hidden + h0]);
                mixed0 = fmaf(xv.x, q4_sigmoid(sum0), mixed0);
                mixed1 = fmaf(xv.y, q4_sigmoid(sum1), mixed1);
            }
        }
        if (lane == 0) {
            *(float2 *) (&out[t * hidden + h0]) = make_float2(mixed0 * 0.25f, mixed1 * 0.25f);
        }
        return;
    }
    for (int s = 0; s < hc; ++s) {
        const uint4 *row0 = (const uint4 *) (w + ((long long) s * hidden + h0) * 256);
        const float sum0 = q4_warp_sum(q4_bf16x8_dot(__ldg(&row0[lane]), lo0, lo1, 0.0f));
        if (lane == 0) {
            mixed0 += __ldg(&xn[(t * hc + s) * hidden + h0]) * q4_sigmoid(sum0);
        }
        if (has_h1) {
            const uint4 *row1 = (const uint4 *) (w + ((long long) s * hidden + h0 + 1) * 256);
            const float sum1 = q4_warp_sum(q4_bf16x8_dot(__ldg(&row1[lane]), lo0, lo1, 0.0f));
            if (lane == 0) {
                mixed1 += __ldg(&xn[(t * hc + s) * hidden + h0 + 1]) * q4_sigmoid(sum1);
            }
        }
    }
    if (lane == 0) {
        const float inv_hc = 1.0f / (float) hc;
        out[t * hidden + h0] = mixed0 * inv_hc;
        if (has_h1) {
            out[t * hidden + h0 + 1] = mixed1 * inv_hc;
        }
    }
}

// General HC up projection + stream mix for arbitrary rank.
extern "C" __global__ void q4_hc_up_mix(
    const float *lo, const unsigned short *w, const float *xn, float *out,
    int tokens, int hc, int hidden, int rank) {
    const long long warp = (long long) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (warp >= (long long) tokens * hidden) {
        return;
    }
    const long long t = warp / hidden;
    const long long h = warp - t * hidden;
    const float *l = lo + t * rank;
    float mixed = 0.0f;
    for (int s = 0; s < hc; ++s) {
        const unsigned short *row = w + ((long long) s * hidden + h) * rank;
        float sum = 0.0f;
        if ((rank & 7) == 0 && (((unsigned long long) row) & 15ull) == 0ull) {
            const uint4 *w8 = (const uint4 *) row;
            const int n8 = rank >> 3;
            for (int c = lane; c < n8; c += 32) {
                sum = q4_bf16x8_dot(__ldg(&w8[c]), q4_load_f4(l + 8 * c), q4_load_f4(l + 8 * c + 4), sum);
            }
        } else {
            for (int c = lane; c < rank; c += 32) {
                sum = fmaf(q4_bf16(__ldg(&row[c])), __ldg(&l[c]), sum);
            }
        }
        sum = q4_warp_sum(sum);
        mixed += __ldg(&xn[(t * hc + s) * hidden + h]) * q4_sigmoid(sum);
    }
    if (lane == 0) {
        out[warp] = mixed / (float) hc;
    }
}

// mixed[t, h] = mean_s xn[t, s, h] * sigmoid(gate[t, s, h]).
extern "C" __global__ void q4_hc_gate_mix(
    const float *gate, const float *xn, float *out, long long elements, int hc, int hidden) {
    const long long index = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= elements) {
        return;
    }
    const long long t = index / hidden;
    const long long h = index - t * hidden;
    float mixed = 0.0f;
    for (int s = 0; s < hc; ++s) {
        const long long at = (t * hc + s) * hidden + h;
        mixed += __ldg(&xn[at]) * q4_sigmoid(__ldg(&gate[at]));
    }
    out[index] = mixed / (float) hc;
}

// One block per token: softmax over the first `experts` logits of the
// token's row, the top_k by probability (ties to the lower expert) highest
// first, and their probabilities divided by their sum (added in that order,
// at least `floor`).
extern "C" __global__ void q4_route_topk(
    const float *logits, long long stride, unsigned int *ids, float *weights,
    int tokens, int experts, int top_k, float floor) {
    __shared__ float prob[256];
    __shared__ float partials[8];
    const int token = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    if (token >= tokens) {
        return;
    }
    const float *l = logits + (long long) token * stride;
    const float raw_logit = tid < experts ? l[tid] : Q4_NEG_INF;
    const float logit = isfinite(raw_logit) ? raw_logit : Q4_NEG_INF;
    float peak = q4_warp_max(logit);
    if (lane == 0) {
        partials[tid >> 5] = peak;
    }
    __syncthreads();
    peak = partials[0];
    for (int warp = 1; warp < 8; ++warp) {
        peak = fmaxf(peak, partials[warp]);
    }
    __syncthreads();
    const float e = (tid < experts && isfinite(peak)) ? expf(logit - peak) : 0.0f;
    float sum = q4_warp_sum(e);
    if (lane == 0) {
        partials[tid >> 5] = sum;
    }
    __syncthreads();
    sum = 0.0f;
    for (int warp = 0; warp < 8; ++warp) {
        sum += partials[warp];
    }
    const float raw_p = (tid < experts && isfinite(sum) && sum > 0.0f) ? (e / sum) : 0.0f;
    const float p = isfinite(raw_p) ? raw_p : 0.0f;
    prob[tid] = p;
    __syncthreads();
    if (tid < 32) {
        float p_reg[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = tid + 32 * j;
            p_reg[j] = idx < experts ? prob[idx] : -1.0f;
        }
        float sel_val = 0.0f;
        float total = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float best_p = -1.0f;
            int best_i = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int idx = tid + 32 * j;
                const float v = p_reg[j];
                if (v > best_p || (v == best_p && idx < best_i)) {
                    best_p = v;
                    best_i = idx;
                }
            }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                const float o_p = __shfl_xor_sync(0xffffffffu, best_p, mask);
                const int o_i = __shfl_xor_sync(0xffffffffu, best_i, mask);
                if (o_p > best_p || (o_p == best_p && o_i < best_i)) {
                    best_p = o_p;
                    best_i = o_i;
                }
            }
            const int safe_i = (best_i >= 0 && best_i < experts)
                ? best_i
                : (k < experts ? k : 0);
            const float safe_p = (best_i >= 0 && best_i < experts && isfinite(best_p) && best_p >= 0.0f)
                ? best_p
                : 0.0f;
            if (tid == 0) {
                ids[(long long) token * top_k + k] = (unsigned int) safe_i;
                total += safe_p;
            }
            if (tid == k) {
                sel_val = safe_p;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (tid + 32 * j == safe_i) {
                    p_reg[j] = -1.0f;
                }
            }
        }
        const float denom = fmaxf(__shfl_sync(0xffffffffu, total, 0), floor);
        if (tid < top_k) {
            weights[(long long) token * top_k + tid] = sel_val / denom;
        }
    }
}

// Fused routed + shared expert SwiGLU (`silu(gate x) * (up x)`):
// 4 K-parallel warps (128 threads/block) compute 2 `ffn` rows (`gate0, up0, gate1, up1`)
// per block (`2,304 = 18 * 128` blocks on Qwen4-35B -> exact zero tail wave!).
extern "C" __global__ void q4_moe_gate_up(
    const float *x, long long x_stride, const unsigned int *ids,
    const unsigned char *gate, const unsigned char *up, float *act,
    const unsigned char *sh_gate, const unsigned char *sh_up, float *sh_act,
    int sh_fmt, long long sh_row_bytes,
    int tokens, int top_k, int ffn, int hidden, int fmt, long long row_bytes) {
    __shared__ float smem[4][3];
    const int has_sh = sh_act != 0 ? 1 : 0;
    const int slots = top_k + has_sh;
    const int ffn_tiles = (ffn + 1) >> 1;
    const long long block = blockIdx.x;
    if (block >= (long long) tokens * slots * ffn_tiles) {
        return;
    }
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long slot_idx = block / ffn_tiles;
    const int r0 = (int) (block - slot_idx * ffn_tiles) * 2;
    const bool has_r1 = r0 + 1 < ffn;
    const long long t = slot_idx / slots;
    const int slot = (int) (slot_idx - t * slots);
    const float *xr = x + t * x_stride;

    const unsigned char *g_base;
    const unsigned char *u_base;
    int cur_fmt;
    long long cur_rb;
    float *dst;
    if (slot < top_k) {
        const long long route = t * top_k + slot;
        const long long expert = ids ? (long long) __ldg(&ids[route]) : 0ll;
        cur_fmt = fmt;
        cur_rb = row_bytes;
        const long long off = (expert * ffn + r0) * cur_rb;
        g_base = gate + off;
        u_base = up + off;
        dst = act + route * ffn + r0;
    } else {
        cur_fmt = sh_fmt;
        cur_rb = sh_row_bytes;
        const long long off = (long long) r0 * cur_rb;
        g_base = sh_gate + off;
        u_base = sh_up + off;
        dst = sh_act + t * ffn + r0;
    }

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    if (cur_fmt == 144) {
        const int sbs = hidden >> 8;
        for (int sb = warp_id; sb < sbs; sb += 4) {
            float4 x0, x1;
            float s0, s1;
            q4_q4k_load_x(xr, sb, lane, x0, x1, s0, s1);
            g0 += q4_q4k_dot_sb(g_base, sb, lane, x0, x1, s0, s1);
            u0 += q4_q4k_dot_sb(u_base, sb, lane, x0, x1, s0, s1);
            if (has_r1) {
                g1 += q4_q4k_dot_sb(g_base + cur_rb, sb, lane, x0, x1, s0, s1);
                u1 += q4_q4k_dot_sb(u_base + cur_rb, sb, lane, x0, x1, s0, s1);
            }
        }
    } else if (cur_fmt == 210) {
        const int sbs = hidden >> 8;
        for (int sb = warp_id; sb < sbs; sb += 4) {
            float4 x0, x1;
            q4_q6k_load_x(xr, sb, lane, x0, x1);
            g0 += q4_q6k_dot_sb(g_base, sb, lane, x0, x1);
            u0 += q4_q6k_dot_sb(u_base, sb, lane, x0, x1);
            if (has_r1) {
                g1 += q4_q6k_dot_sb(g_base + cur_rb, sb, lane, x0, x1);
                u1 += q4_q6k_dot_sb(u_base + cur_rb, sb, lane, x0, x1);
            }
        }
    } else {
        const int total_blks = hidden >> 5;
        const int grp = lane >> 2;
        const int part = lane & 3;
        for (int base_blk = warp_id * 8; base_blk < total_blks; base_blk += 32) {
            const int blk = base_blk + grp;
            if (blk < total_blks) {
                const float4 x0 = q4_load_f4(xr + blk * 32 + part * 8);
                const float4 x1 = q4_load_f4(xr + blk * 32 + part * 8 + 4);
                g0 += q4_q8_0_dot_blk(g_base, blk, part, x0, x1);
                u0 += q4_q8_0_dot_blk(u_base, blk, part, x0, x1);
                if (has_r1) {
                    g1 += q4_q8_0_dot_blk(g_base + cur_rb, blk, part, x0, x1);
                    u1 += q4_q8_0_dot_blk(u_base + cur_rb, blk, part, x0, x1);
                }
            }
        }
    }
    g0 = q4_warp_sum(g0);
    u0 = q4_warp_sum(u0);
    if (has_r1) {
        g1 = q4_warp_sum(g1);
        u1 = q4_warp_sum(u1);
    }
    if (warp_id > 0 && lane == 0) {
        smem[0][warp_id - 1] = g0;
        smem[1][warp_id - 1] = u0;
        smem[2][warp_id - 1] = g1;
        smem[3][warp_id - 1] = u1;
    }
    __syncthreads();
    if (warp_id == 0 && lane == 0) {
        const float fg0 = (g0 + smem[0][0]) + (smem[0][1] + smem[0][2]);
        const float fu0 = (u0 + smem[1][0]) + (smem[1][1] + smem[1][2]);
        dst[0] = fg0 * q4_sigmoid(fg0) * fu0;
        if (has_r1) {
            const float fg1 = (g1 + smem[2][0]) + (smem[2][1] + smem[2][2]);
            const float fu1 = (u1 + smem[3][0]) + (smem[3][1] + smem[3][2]);
            dst[1] = fg1 * q4_sigmoid(fg1) * fu1;
        }
    }
}

// 1-warp 4-row expert down projections (`4,608` warps packed 4 warps/CTA = `1,152 = 9 * 128` CTAs ->
// zero tail wave, 4x activation reuse in registers, zero __syncthreads, float4 store!).
extern "C" __global__ void q4_moe_down_slots(
    const float *act, const unsigned int *ids, const float *weights,
    const unsigned char *down, int fmt, long long row_bytes,
    const float *sh_act, const unsigned char *sh_down, int sh_fmt, long long sh_row_bytes,
    const float *sh_logit, long long sh_logit_stride,
    float *partials, int tokens, int top_k, int ffn, int hidden) {
    const long long warp = (long long) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int has_sh = sh_act != 0 ? 1 : 0;
    const int slots = top_k + has_sh;
    const int h_tiles = (hidden + 3) >> 2;
    if (warp >= (long long) tokens * slots * h_tiles) {
        return;
    }
    const long long slot_idx = warp / h_tiles;
    const int h0 = (int) (warp - slot_idx * h_tiles) * 4;
    const int valid = min(4, hidden - h0);
    const long long t = slot_idx / slots;
    const int slot = (int) (slot_idx - t * slots);

    const unsigned char *w_base;
    const float *a;
    int cur_fmt;
    long long cur_rb;
    float w_scale;
    if (slot < top_k) {
        const long long route = t * top_k + slot;
        const long long expert = (long long) __ldg(&ids[route]);
        cur_fmt = fmt;
        cur_rb = row_bytes;
        w_base = down + (expert * hidden + h0) * cur_rb;
        a = act + route * ffn;
        w_scale = __ldg(&weights[route]);
    } else {
        cur_fmt = sh_fmt;
        cur_rb = sh_row_bytes;
        w_base = sh_down + (long long) h0 * cur_rb;
        a = sh_act + t * ffn;
        w_scale = q4_sigmoid(__ldg(&sh_logit[t * sh_logit_stride]));
    }

    float acc[4];
    q4_qrows_dot_1w<4>(a, w_base, cur_rb, cur_fmt, ffn, valid, lane, acc);
    if (lane == 0) {
        float *dst = partials + slot_idx * hidden + h0;
        if (valid == 4 && (hidden & 3) == 0) {
            *(float4 *) dst = make_float4(
                acc[0] * w_scale, acc[1] * w_scale, acc[2] * w_scale, acc[3] * w_scale);
        } else {
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m < valid) {
                    dst[m] = acc[m] * w_scale;
                }
            }
        }
    }
}

// Sum [tokens, slots, hidden] partials in L2 into [tokens, hidden].
extern "C" __global__ void q4_moe_down_reduce(
    const float *partials, float *out, int tokens, int slots, int hidden) {
    if ((hidden & 3) == 0) {
        const int n4 = hidden >> 2;
        const long long idx = (long long) blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= (long long) tokens * n4) {
            return;
        }
        const long long t = idx / n4;
        const long long c4 = idx - t * n4;
        const float4 *src = (const float4 *) partials + t * slots * n4 + c4;
        float4 sum = __ldg(&src[0]);
        for (int s = 1; s < slots; ++s) {
            const float4 v = __ldg(&src[(long long) s * n4]);
            sum.x += v.x;
            sum.y += v.y;
            sum.z += v.z;
            sum.w += v.w;
        }
        ((float4 *) out)[idx] = sum;
        return;
    }
    const long long idx = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long) tokens * hidden) {
        return;
    }
    const long long t = idx / hidden;
    const long long h = idx - t * hidden;
    const float *src = partials + t * slots * hidden + h;
    float sum = __ldg(&src[0]);
    for (int s = 1; s < slots; ++s) {
        sum += __ldg(&src[(long long) s * hidden]);
    }
    out[idx] = sum;
}

// out[t, head, d] = y[t, head, d] / rms(y[t, head]) * norm[d] * sigmoid(z[t, head, d]):
// one warp per (token, head). z rows are `z_stride` apart.
extern "C" __global__ void q4_dn_gate(
    const float *y, const float *z, long long z_stride, const float *norm, float *out,
    int tokens, int heads, int dim, float eps) {
    const long long warp = (long long) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (warp >= (long long) tokens * heads) {
        return;
    }
    const long long t = warp / heads;
    const long long head = warp - t * heads;
    const float *yr = y + warp * dim;
    const float *zr = z + t * z_stride + head * dim;
    float squares = 0.0f;
    for (int d = lane; d < dim; d += 32) {
        const float v = __ldg(&yr[d]);
        squares = fmaf(v, v, squares);
    }
    squares = q4_warp_sum(squares);
    const float inv_rms = rsqrtf(squares / (float) dim + eps);
    for (int d = lane; d < dim; d += 32) {
        out[warp * dim + d] = __ldg(&yr[d]) * inv_rms * __ldg(&norm[d]) * q4_sigmoid(__ldg(&zr[d]));
    }
}

// One warp per (token, head): RMS norm of src[t, head * head_stride ..][0..dim]
// times gamma, then the split-half rotation of its first 2 * half elements by
// (cos, sin)[t]. Writes out[head, t, d].
extern "C" __global__ void q4_norm_rope(
    const float *src, long long src_stride, int head_stride, const float *gamma,
    const float *cos_table, const float *sin_table, float *out,
    int tokens, int heads, int dim, int half, float eps) {
    const long long warp = (long long) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (warp >= (long long) tokens * heads) {
        return;
    }
    const long long t = warp / heads;
    const long long head = warp - t * heads;
    const float *x = src + t * src_stride + head * head_stride;
    float squares = 0.0f;
    for (int d = lane; d < dim; d += 32) {
        const float v = __ldg(&x[d]);
        squares = fmaf(v, v, squares);
    }
    squares = q4_warp_sum(squares);
    const float inv_rms = rsqrtf(squares / (float) dim + eps);
    const float *c = cos_table + t * half;
    const float *s = sin_table + t * half;
    float *o = out + (head * tokens + t) * dim;
    for (int d = lane; d < dim; d += 32) {
        const float value = __ldg(&x[d]) * inv_rms * __ldg(&gamma[d]);
        if (d < half) {
            const float pair = __ldg(&x[d + half]) * inv_rms * __ldg(&gamma[d + half]);
            o[d] = value * __ldg(&c[d]) - pair * __ldg(&s[d]);
        } else if (d < 2 * half) {
            const float pair = __ldg(&x[d - half]) * inv_rms * __ldg(&gamma[d - half]);
            o[d] = value * __ldg(&c[d - half]) + pair * __ldg(&s[d - half]);
        } else {
            o[d] = value;
        }
    }
}

// out[t, head * dim + d] = attn[head, t, d] * sigmoid(gate[t, head * gate_head_stride + gate_offset + d]).
// attn is F32, or F16 when `attn_half` is set.
extern "C" __global__ void q4_attn_gate(
    const void *attn, int attn_half, const float *gate, long long gate_stride,
    int gate_head_stride, int gate_offset, float *out,
    long long elements, int tokens, int heads, int dim) {
    const long long index = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= elements) {
        return;
    }
    const long long t = index / ((long long) heads * dim);
    const long long rest = index - t * heads * dim;
    const long long head = rest / dim;
    const long long d = rest - head * dim;
    const long long at = (head * tokens + t) * dim + d;
    float value;
    if (attn_half) {
        value = q4_h2f(__ldg(&((const unsigned short *) attn)[at]));
    } else {
        value = __ldg(&((const float *) attn)[at]);
    }
    out[index] = value * q4_sigmoid(__ldg(&gate[t * gate_stride + head * gate_head_stride + gate_offset + d]));
}

// One block per query: the n_top highest-scoring pools among the query's
// Order-preserving float -> u32 key: NaN sorts lowest (0u), -0.0f maps to +0.0f,
// and all finite/infinite values map monotonically into [1u, 0xff800000u].
__device__ __forceinline__ unsigned int q4_float_to_sortable_u32(float v) {
    if (isnan(v)) {
        return 0u;
    }
    if (v == 0.0f) {
        v = 0.0f;
    }
    const unsigned int bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// first `visible` pools (ties to the lower pool), written in ascending pool
// order.
extern "C" __global__ void q4_qsa_select(
    const float *scores, long long score_stride, unsigned int *selected,
    int queries, int n_top, int kpool, long long first_rank) {
    __shared__ int partials[8];
    __shared__ int greater_count[256];
    __shared__ int equal_count[256];
    const int query = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    if (query >= queries) {
        return;
    }
    const int visible = max(0, (int) ((first_rank + query + 1) / kpool));
    const float *row = scores + (long long) query * score_stride;
    const int chunk = (visible + (int) blockDim.x - 1) / (int) blockDim.x;
    const int begin = min(tid * chunk, visible);
    const int end = min(begin + chunk, visible);
    unsigned int low = 0u;
    unsigned int high = 0xffffffffu;
    while (low < high) {
        const unsigned int diff = high - low;
        const unsigned int middle = low + (diff >> 1) + (diff & 1u);
        int count = 0;
        for (int pool = begin; pool < end; ++pool) {
            count += q4_float_to_sortable_u32(row[pool]) >= middle ? 1 : 0;
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            count += __shfl_xor_sync(0xffffffffu, count, mask);
        }
        if (lane == 0) {
            partials[tid >> 5] = count;
        }
        __syncthreads();
        count = 0;
        for (int warp = 0; warp < (int) (blockDim.x >> 5); ++warp) {
            count += partials[warp];
        }
        __syncthreads();
        if (count >= n_top) {
            low = middle;
        } else {
            high = middle - 1u;
        }
    }
    int greater = 0;
    int equal = 0;
    for (int pool = begin; pool < end; ++pool) {
        const unsigned int bits = q4_float_to_sortable_u32(row[pool]);
        greater += bits > low ? 1 : 0;
        equal += bits == low ? 1 : 0;
    }
    greater_count[tid] = greater;
    equal_count[tid] = equal;
    __syncthreads();
    int greater_before = 0;
    int equal_before = 0;
    int greater_total = 0;
    for (int other = 0; other < (int) blockDim.x; ++other) {
        if (other < tid) {
            greater_before += greater_count[other];
            equal_before += equal_count[other];
        }
        greater_total += greater_count[other];
    }
    const int equal_taken = max(0, n_top - greater_total);
    int position = greater_before + min(equal_before, equal_taken);
    int equal_seen = equal_before;
    unsigned int *out = selected + (long long) query * n_top;
    for (int pool = begin; pool < end; ++pool) {
        const unsigned int bits = q4_float_to_sortable_u32(row[pool]);
        if (bits > low) {
            if (position >= 0 && position < n_top) {
                out[position] = (unsigned int) pool;
            }
            ++position;
        } else if (bits == low) {
            if (equal_seen < equal_taken) {
                if (position >= 0 && position < n_top) {
                    out[position] = (unsigned int) pool;
                }
                ++position;
            }
            ++equal_seen;
        }
    }
}

#define Q4_SPARSE_HEADS 4
#define Q4_SPARSE_MAX_KEYS 2112

// Sparse attention for prompts: 8 lanes cooperate on each key via coalesced
// 128B uint4 F16 loads instead of scalar stride-512B loads.
extern "C" __global__ void q4_qsa_sparse_attn(
    const float *q, const unsigned short *k, const unsigned short *v,
    const unsigned int *selected, float *out,
    int queries, int heads, int kv_heads, long long capacity, int dim,
    int n_top, int kpool, long long kv_start, long long first_rank, float scale) {
    __shared__ __align__(16) float query_rows[Q4_SPARSE_HEADS][256];
    __shared__ float score[Q4_SPARSE_HEADS][Q4_SPARSE_MAX_KEYS];
    __shared__ unsigned int key_row[Q4_SPARSE_MAX_KEYS];
    __shared__ float partials[Q4_SPARSE_HEADS][8];
    const int repeat = heads / kv_heads;
    const int splits = repeat / Q4_SPARSE_HEADS;
    int block = blockIdx.x;
    const int split = block % splits;
    block /= splits;
    const int group = block % kv_heads;
    const int query = block / kv_heads;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warps = blockDim.x >> 5;
    if (query >= queries) {
        return;
    }
    const long long rank = first_rank + query;
    const long long visible = (rank + 1) / kpool;
    const int pooled_keys = n_top * kpool;
    const int keys = pooled_keys + (int) (rank + 1 - visible * kpool);
    const int head0 = group * repeat + split * Q4_SPARSE_HEADS;
#pragma unroll
    for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
        const float *source = q + ((long long) (head0 + h) * queries + query) * dim;
        for (int d = tid; d < dim; d += blockDim.x) {
            query_rows[h][d] = source[d];
        }
    }
    const unsigned int *mine = selected + (long long) query * n_top;
    for (int j = tid; j < keys; j += blockDim.x) {
        key_row[j] = j < pooled_keys
            ? mine[j / kpool] * (unsigned int) kpool + (unsigned int) (j % kpool)
            : (unsigned int) (visible * kpool) + (unsigned int) (j - pooled_keys);
    }
    __syncthreads();
    const unsigned short *keys_base = k + ((long long) group * capacity + kv_start) * dim;
    const unsigned short *values_base = v + ((long long) group * capacity + kv_start) * dim;
    float peak[Q4_SPARSE_HEADS];
#pragma unroll
    for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
        peak[h] = Q4_NEG_INF;
    }
    if ((dim & 7) == 0 && (((unsigned long long) keys_base) & 15ull) == 0ull) {
        // 8 lanes share one key: 32 keys per 256-thread block pass.
        const int sub_lane = tid & 7;
        const int key_off = tid >> 3;
        const int n8 = dim >> 3;
        for (int j_base = 0; j_base < keys; j_base += 32) {
            const int j = j_base + key_off;
            float dot[Q4_SPARSE_HEADS];
#pragma unroll
            for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
                dot[h] = 0.0f;
            }
            if (j < keys) {
                const uint4 *k8 = (const uint4 *) (keys_base + (long long) key_row[j] * dim);
                for (int c = sub_lane; c < n8; c += 8) {
                    const uint4 kv = __ldg(&k8[c]);
#pragma unroll
                    for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
                        const float4 qa = *(const float4 *) (&query_rows[h][8 * c]);
                        const float4 qb = *(const float4 *) (&query_rows[h][8 * c + 4]);
                        dot[h] = q4_f16x8_dot(kv, qa, qb, dot[h]);
                    }
                }
            }
#pragma unroll
            for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
                dot[h] += __shfl_xor_sync(0xffffffffu, dot[h], 1);
                dot[h] += __shfl_xor_sync(0xffffffffu, dot[h], 2);
                dot[h] += __shfl_xor_sync(0xffffffffu, dot[h], 4);
                if (sub_lane == 0 && j < keys) {
                    const float scaled = dot[h] * scale;
                    score[h][j] = scaled;
                    peak[h] = fmaxf(peak[h], scaled);
                }
            }
        }
    } else {
        for (int j = tid; j < keys; j += blockDim.x) {
            const unsigned short *key = keys_base + (long long) key_row[j] * dim;
            float dot[Q4_SPARSE_HEADS];
#pragma unroll
            for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
                dot[h] = 0.0f;
            }
            for (int d = 0; d < dim; ++d) {
                const float value = q4_h2f(__ldg(&key[d]));
#pragma unroll
                for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
                    dot[h] = fmaf(value, query_rows[h][d], dot[h]);
                }
            }
#pragma unroll
            for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
                const float scaled = dot[h] * scale;
                score[h][j] = scaled;
                peak[h] = fmaxf(peak[h], scaled);
            }
        }
    }
#pragma unroll
    for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
        const float reduced = q4_warp_max(peak[h]);
        if (lane == 0) {
            partials[h][tid >> 5] = reduced;
        }
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
        peak[h] = partials[h][0];
        for (int warp = 1; warp < warps; ++warp) {
            peak[h] = fmaxf(peak[h], partials[h][warp]);
        }
    }
    __syncthreads();
    float total[Q4_SPARSE_HEADS];
#pragma unroll
    for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
        total[h] = 0.0f;
    }
    for (int j = tid; j < keys; j += blockDim.x) {
#pragma unroll
        for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
            const float weight = expf(score[h][j] - peak[h]);
            score[h][j] = weight;
            total[h] += weight;
        }
    }
#pragma unroll
    for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
        const float reduced = q4_warp_sum(total[h]);
        if (lane == 0) {
            partials[h][tid >> 5] = reduced;
        }
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
        total[h] = 0.0f;
        for (int warp = 0; warp < warps; ++warp) {
            total[h] += partials[h][warp];
        }
    }
    for (int d = tid; d < dim; d += blockDim.x) {
        float sum[Q4_SPARSE_HEADS];
#pragma unroll
        for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
            sum[h] = 0.0f;
        }
        for (int j = 0; j < keys; ++j) {
            const float value = q4_h2f(__ldg(&values_base[(long long) key_row[j] * dim + d]));
#pragma unroll
            for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
                sum[h] = fmaf(score[h][j], value, sum[h]);
            }
        }
#pragma unroll
        for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
            out[((long long) (head0 + h) * queries + query) * dim + d] = sum[h] / total[h];
        }
    }
}

// scores[query, pool] = scale * sum_h relu(q_idx[h, query] . pooled[pool]):
// 8 lanes share one (query, pool) score via coalesced 128B uint4 F16 loads.
extern "C" __global__ void q4_qsa_scores(
    const float *q_idx, const unsigned short *pooled, float *scores,
    int queries, int heads, int pools, int dim, float scale) {
    if ((dim & 7) == 0 && (((unsigned long long) pooled) & 15ull) == 0ull) {
        const long long gtid = (long long) blockIdx.x * blockDim.x + threadIdx.x;
        const long long warp_base = (gtid >> 5) * 4;
        if (warp_base >= (long long) queries * pools) {
            return;
        }
        const long long subwarp = gtid >> 3;
        const int sub_lane = threadIdx.x & 7;
        const bool valid = subwarp < (long long) queries * pools;
        const long long query = valid ? (subwarp / pools) : 0ll;
        const long long pool = valid ? (subwarp - query * pools) : 0ll;
        const uint4 *k8 = (const uint4 *) (pooled + pool * dim);
        const int n8 = dim >> 3;
        float total = 0.0f;
        for (int h = 0; h < heads; ++h) {
            float dot = 0.0f;
            if (valid) {
                const float *row = q_idx + ((long long) h * queries + query) * dim;
                for (int c = sub_lane; c < n8; c += 8) {
                    dot = q4_f16x8_dot(__ldg(&k8[c]), q4_load_f4(row + 8 * c), q4_load_f4(row + 8 * c + 4), dot);
                }
            }
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            total += fmaxf(dot, 0.0f);
        }
        if (valid && sub_lane == 0) {
            scores[subwarp] = total * scale;
        }
        return;
    }
    const long long index = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= (long long) queries * pools) {
        return;
    }
    const long long query = index / pools;
    const long long pool = index - query * pools;
    const unsigned short *key = pooled + pool * dim;
    float total = 0.0f;
    for (int h = 0; h < heads; ++h) {
        const float *row = q_idx + ((long long) h * queries + query) * dim;
        float dot = 0.0f;
        for (int d = 0; d < dim; ++d) {
            dot = fmaf(row[d], q4_h2f(key[d]), dot);
        }
        total += fmaxf(dot, 0.0f);
    }
    scores[index] = total * scale;
}

#define Q4_PART_KEYS 128

// Few-query sparse attention slice: 8 lanes cooperate on each key via uint4 F16 loads.
extern "C" __global__ void q4_qsa_sparse_part(
    const float *q, const unsigned short *k, const unsigned short *v,
    const unsigned int *selected, float *parts,
    int queries, int heads, int kv_heads, long long capacity, int dim,
    int n_top, int kpool, long long kv_start, long long first_rank, float scale, int slices) {
    __shared__ __align__(16) float query_rows[Q4_SPARSE_HEADS][256];
    __shared__ float weight[Q4_SPARSE_HEADS][Q4_PART_KEYS];
    __shared__ unsigned int key_row[Q4_PART_KEYS];
    __shared__ float partials[Q4_SPARSE_HEADS][8];
    const int repeat = heads / kv_heads;
    const int splits = repeat / Q4_SPARSE_HEADS;
    const long long part = blockIdx.x;
    long long block = part;
    const int slice = (int) (block % slices);
    block /= slices;
    const int split = (int) (block % splits);
    block /= splits;
    const int group = (int) (block % kv_heads);
    const int query = (int) (block / kv_heads);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    if (query >= queries) {
        return;
    }
    const long long rank = first_rank + query;
    const long long visible = selected ? ((rank + 1) / kpool) : 0ll;
    const int pooled_keys = selected ? (n_top * kpool) : 0;
    const int keys = selected ? (pooled_keys + (int) (rank + 1 - visible * kpool)) : (int) (rank + 1);
    const int first_key = slice * Q4_PART_KEYS;
    const int count = max(0, min(keys - first_key, Q4_PART_KEYS));
    const int head0 = group * repeat + split * Q4_SPARSE_HEADS;
    float *entry = parts + part * Q4_SPARSE_HEADS * (2 + dim);
#pragma unroll
    for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
        const float *source = q + ((long long) (head0 + h) * queries + query) * dim;
        for (int d = tid; d < dim; d += blockDim.x) {
            query_rows[h][d] = source[d];
        }
    }
    const unsigned int *mine = selected ? (selected + (long long) query * n_top) : 0;
    if (tid < count) {
        const int j = first_key + tid;
        key_row[tid] = mine
            ? (j < pooled_keys
                ? mine[j / kpool] * (unsigned int) kpool + (unsigned int) (j % kpool)
                : (unsigned int) (visible * kpool) + (unsigned int) (j - pooled_keys))
            : (unsigned int) j;
    }
    __syncthreads();
    const unsigned short *keys_base = k + ((long long) group * capacity + kv_start) * dim;
    const unsigned short *values_base = v + ((long long) group * capacity + kv_start) * dim;

    if ((dim & 7) == 0 && (((unsigned long long) keys_base) & 15ull) == 0ull) {
        const int sub_lane = tid & 7;
        const int key_off = tid >> 3; // 0..31
        const int n8 = dim >> 3;
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int slot = pass * 32 + key_off;
            float dot[Q4_SPARSE_HEADS];
#pragma unroll
            for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
                dot[h] = 0.0f;
            }
            if (slot < count) {
                const uint4 *k8 = (const uint4 *) (keys_base + (long long) key_row[slot] * dim);
                for (int c = sub_lane; c < n8; c += 8) {
                    const uint4 kv = __ldg(&k8[c]);
#pragma unroll
                    for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
                        const float4 qa = *(const float4 *) (&query_rows[h][8 * c]);
                        const float4 qb = *(const float4 *) (&query_rows[h][8 * c + 4]);
                        dot[h] = q4_f16x8_dot(kv, qa, qb, dot[h]);
                    }
                }
            }
#pragma unroll
            for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
                dot[h] += __shfl_xor_sync(0xffffffffu, dot[h], 1);
                dot[h] += __shfl_xor_sync(0xffffffffu, dot[h], 2);
                dot[h] += __shfl_xor_sync(0xffffffffu, dot[h], 4);
                if (sub_lane == 0) {
                    weight[h][slot] = slot < count ? dot[h] * scale : Q4_NEG_INF;
                }
            }
        }
    } else {
        for (int slot = tid; slot < Q4_PART_KEYS; slot += blockDim.x) {
            float dot[Q4_SPARSE_HEADS];
#pragma unroll
            for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
                dot[h] = 0.0f;
            }
            if (slot < count) {
                const unsigned short *key = keys_base + (long long) key_row[slot] * dim;
                for (int d = 0; d < dim; ++d) {
                    const float value = q4_h2f(__ldg(&key[d]));
#pragma unroll
                    for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
                        dot[h] = fmaf(value, query_rows[h][d], dot[h]);
                    }
                }
            }
#pragma unroll
            for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
                weight[h][slot] = slot < count ? dot[h] * scale : Q4_NEG_INF;
            }
        }
    }
    __syncthreads();

    float score_val[Q4_SPARSE_HEADS];
    float peak[Q4_SPARSE_HEADS];
#pragma unroll
    for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
        score_val[h] = tid < count ? weight[h][tid] : Q4_NEG_INF;
        const float reduced = q4_warp_max(score_val[h]);
        if (lane == 0) {
            partials[h][tid >> 5] = reduced;
        }
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
        peak[h] = partials[h][0];
        for (int warp = 1; warp < 8; ++warp) {
            peak[h] = fmaxf(peak[h], partials[h][warp]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
        const float value = tid < count ? expf(score_val[h] - peak[h]) : 0.0f;
        if (tid < Q4_PART_KEYS) {
            weight[h][tid] = value;
        }
        const float reduced = q4_warp_sum(value);
        if (lane == 0) {
            partials[h][tid >> 5] = reduced;
        }
    }
    __syncthreads();
    if (tid == 0) {
#pragma unroll
        for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
            float total = 0.0f;
            for (int warp = 0; warp < 8; ++warp) {
                total += partials[h][warp];
            }
            entry[h * (2 + dim)] = peak[h];
            entry[h * (2 + dim) + 1] = total;
        }
    }
    if (dim <= 128 && (dim & 3) == 0 && (((unsigned long long) values_base) & 7ull) == 0ull) {
        const int warp = tid >> 5;
        const int n4 = dim >> 2;
        float4 acc_v[Q4_SPARSE_HEADS];
#pragma unroll
        for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
            acc_v[h] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if (lane < n4) {
            for (int j = warp; j < count; j += 8) {
                const uint2 vp = __ldg((const uint2 *) (values_base + (long long) key_row[j] * dim + 4 * lane));
                const float v0 = q4_h2f((unsigned short) vp.x);
                const float v1 = q4_h2f((unsigned short) (vp.x >> 16));
                const float v2 = q4_h2f((unsigned short) vp.y);
                const float v3 = q4_h2f((unsigned short) (vp.y >> 16));
#pragma unroll
                for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
                    const float wj = weight[h][j];
                    acc_v[h].x = fmaf(wj, v0, acc_v[h].x);
                    acc_v[h].y = fmaf(wj, v1, acc_v[h].y);
                    acc_v[h].z = fmaf(wj, v2, acc_v[h].z);
                    acc_v[h].w = fmaf(wj, v3, acc_v[h].w);
                }
            }
        }
        float *v_smem = &query_rows[0][0]; // 4 * 256 = 1024 floats = [8][128]
#pragma unroll
        for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
            __syncthreads();
            if (lane < n4) {
                *(float4 *) (v_smem + warp * 128 + 4 * lane) = acc_v[h];
            }
            __syncthreads();
            if (tid < dim) {
                const float s0 = (v_smem[0 * 128 + tid] + v_smem[1 * 128 + tid])
                               + (v_smem[2 * 128 + tid] + v_smem[3 * 128 + tid]);
                const float s1 = (v_smem[4 * 128 + tid] + v_smem[5 * 128 + tid])
                               + (v_smem[6 * 128 + tid] + v_smem[7 * 128 + tid]);
                entry[h * (2 + dim) + 2 + tid] = s0 + s1;
            }
        }
        return;
    }
    for (int d = tid; d < dim; d += blockDim.x) {
        float sum[Q4_SPARSE_HEADS];
#pragma unroll
        for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
            sum[h] = 0.0f;
        }
        for (int j = 0; j < count; ++j) {
            const float value = q4_h2f(__ldg(&values_base[(long long) key_row[j] * dim + d]));
#pragma unroll
            for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
                sum[h] = fmaf(weight[h][j], value, sum[h]);
            }
        }
#pragma unroll
        for (int h = 0; h < Q4_SPARSE_HEADS; ++h) {
            entry[h * (2 + dim) + 2 + d] = sum[h];
        }
    }
}

// Merge [`q4_qsa_sparse_part`]'s slices: one block per (query, head), one
// thread per output element.
extern "C" __global__ void q4_qsa_sparse_combine(
    const float *parts, float *out, int queries, int heads, int kv_heads, int dim, int slices) {
    const int repeat = heads / kv_heads;
    const int splits = repeat / Q4_SPARSE_HEADS;
    const int query = blockIdx.x / heads;
    const int head = blockIdx.x - query * heads;
    if (query >= queries) {
        return;
    }
    const int group = head / repeat;
    const int within = head - group * repeat;
    const int split = within / Q4_SPARSE_HEADS;
    const int h = within - split * Q4_SPARSE_HEADS;
    const long long first =
        (((long long) query * kv_heads + group) * splits + split) * slices;
    const int width = 2 + dim;
    float peak = Q4_NEG_INF;
    for (int slice = 0; slice < slices; ++slice) {
        const float *entry = parts + ((first + slice) * Q4_SPARSE_HEADS + h) * width;
        if (entry[1] > 0.0f) {
            peak = fmaxf(peak, entry[0]);
        }
    }
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float numerator = 0.0f;
        float denominator = 0.0f;
        for (int slice = 0; slice < slices; ++slice) {
            const float *entry = parts + ((first + slice) * Q4_SPARSE_HEADS + h) * width;
            if (entry[1] > 0.0f) {
                const float w = expf(entry[0] - peak);
                numerator = fmaf(w, entry[2 + d], numerator);
                denominator = fmaf(w, entry[1], denominator);
            }
        }
        out[((long long) head * queries + query) * dim + d] = numerator / denominator;
    }
}

// Single-token DeltaNet causal conv (kernel_size=4, head_dim=128) +
// query/key L2 normalization + gate decay/beta prep (`in_conv` and `out_conv` may alias).
// Grid: (n_k_heads + n_v_heads, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void q4_dn_conv_prep_128(
    const float *qkv, const float *in_conv, float *out_conv, const float *conv_w,
    const float *alpha_raw, const float *beta_raw, const float *a, const float *dt_bias,
    float *terms, int n_k_heads, int n_v_heads) {
    __shared__ float sq_s[2][4];
    const int b = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (b < n_k_heads) {
        const int ch_q = b * 128 + tid;
        const int ch_k = (n_k_heads + b) * 128 + tid;

        const float4 sq4 = *(const float4 *) (in_conv + ch_q * 4);
        const float4 wq4 = *(const float4 *) (conv_w + ch_q * 4);
        const float in_q = qkv[ch_q];
        *(float4 *) (out_conv + ch_q * 4) = make_float4(sq4.y, sq4.z, sq4.w, in_q);
        const float vq = fmaf(in_q, wq4.w, fmaf(sq4.w, wq4.z, fmaf(sq4.z, wq4.y, sq4.y * wq4.x)));
        const float q_val = vq * q4_sigmoid(vq);

        const float4 sk4 = *(const float4 *) (in_conv + ch_k * 4);
        const float4 wk4 = *(const float4 *) (conv_w + ch_k * 4);
        const float in_k = qkv[ch_k];
        *(float4 *) (out_conv + ch_k * 4) = make_float4(sk4.y, sk4.z, sk4.w, in_k);
        const float vk = fmaf(in_k, wk4.w, fmaf(sk4.w, wk4.z, fmaf(sk4.z, wk4.y, sk4.y * wk4.x)));
        const float k_val = vk * q4_sigmoid(vk);

        const float q_ws = q4_warp_sum(q_val * q_val);
        const float k_ws = q4_warp_sum(k_val * k_val);
        if (lane == 0) {
            sq_s[0][warp] = q_ws;
            sq_s[1][warp] = k_ws;
        }
        __syncthreads();
        const float q_sum = (sq_s[0][0] + sq_s[0][1]) + (sq_s[0][2] + sq_s[0][3]);
        const float k_sum = (sq_s[1][0] + sq_s[1][1]) + (sq_s[1][2] + sq_s[1][3]);
        const float q_scale = rsqrtf(q_sum + 1.0e-12f) * rsqrtf(128.0f);
        const float k_scale = rsqrtf(k_sum + 1.0e-12f);
        terms[b * 256 + tid] = q_val * q_scale;
        terms[b * 256 + 128 + tid] = k_val * k_scale;
    } else {
        const int vh = b - n_k_heads;
        if (vh >= n_v_heads) {
            return;
        }
        const int ch_v = (2 * n_k_heads + vh) * 128 + tid;
        const float4 sv4 = *(const float4 *) (in_conv + ch_v * 4);
        const float4 wv4 = *(const float4 *) (conv_w + ch_v * 4);
        const float in_v = qkv[ch_v];
        *(float4 *) (out_conv + ch_v * 4) = make_float4(sv4.y, sv4.z, sv4.w, in_v);
        const float vv = fmaf(in_v, wv4.w, fmaf(sv4.w, wv4.z, fmaf(sv4.z, wv4.y, sv4.y * wv4.x)));
        terms[n_k_heads * 256 + vh * 128 + tid] = vv * q4_sigmoid(vv);

        if (tid == 0) {
            const float beta = q4_sigmoid(beta_raw[vh]);
            const float dt_in = alpha_raw[vh] + dt_bias[vh];
            const float dt = dt_in <= 20.0f ? log1pf(expf(dt_in)) : dt_in;
            const float decay = expf(a[vh] * dt);
            *(float2 *) (terms + n_k_heads * 256 + n_v_heads * 128 + 2 * vh) = make_float2(beta, decay);
        }
    }
}

static __device__ __forceinline__ float q4_combine16_col(const float part[16][32], int lane) {
    float p[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] = part[i][lane] + part[i + 8][lane];
    }
    return ((p[0] + p[4]) + (p[2] + p[6])) + ((p[1] + p[5]) + (p[3] + p[7]));
}

// High-occupancy (8 warps/block across 128 blocks = 8 warps/SM) single-token
// DeltaNet recurrent state update (`in_state` and `out_state` may alias).
// Grid: (n_v_heads, 4, 1), Block: (32, 8, 1).
extern "C" __global__ void q4_dn_scan_128_inplace(
    const float *in_state, float *out_state, const float *terms, float *y_out, int n_k_heads, int n_v_heads) {
    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float part[16][32];

    const int head = blockIdx.x;
    const int qk_head = head % n_k_heads;
    const int lane = threadIdx.x; // 0..31
    const int warp = threadIdx.y; // 0..7
    const int tid = warp * 32 + lane;
    const int col = blockIdx.y * 32 + lane;
    const int row_base = warp * 16;

    if (tid < 128) {
        sq[tid] = terms[qk_head * 256 + tid];
        sk[tid] = terms[qk_head * 256 + 128 + tid];
    }
    const float2 gate = *(const float2 *) (terms + n_k_heads * 256 + n_v_heads * 128 + 2 * head);
    const float beta = gate.x;
    const float decay = gate.y;
    __syncthreads();

    const long long s_off = ((long long) head * 128 + row_base) * 128 + col;
    const float *s_in = in_state + s_off;
    float *s_out = out_state + s_off;
    float dec[16];
    float r0 = 0.0f;
    float r1 = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float d = decay * __ldg(&s_in[r * 128]);
        dec[r] = d;
        r0 = fmaf(d, sk[row_base + r], r0);
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float d = decay * __ldg(&s_in[(r + 8) * 128]);
        dec[r + 8] = d;
        r1 = fmaf(d, sk[row_base + 8 + r], r1);
    }
    part[2 * warp][lane] = r0;
    part[2 * warp + 1][lane] = r1;
    __syncthreads();

    const float retrieved = q4_combine16_col(part, lane);
    const float v_val = terms[n_k_heads * 256 + head * 128 + col];
    const float delta = beta * (v_val - retrieved);
    __syncthreads();

    float y0 = 0.0f;
    float y1 = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float nxt = fmaf(sk[row_base + r], delta, dec[r]);
        s_out[r * 128] = nxt;
        y0 = fmaf(nxt, sq[row_base + r], y0);
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float nxt = fmaf(sk[row_base + 8 + r], delta, dec[r + 8]);
        s_out[(r + 8) * 128] = nxt;
        y1 = fmaf(nxt, sq[row_base + 8 + r], y1);
    }
    part[2 * warp][lane] = y0;
    part[2 * warp + 1][lane] = y1;
    __syncthreads();

    if (warp == 0) {
        y_out[head * 128 + col] = q4_combine16_col(part, lane);
    }
}

// Single-token PLE post-projection fusion (kern=4, dil=3, hist=9, hidden<=2048;
// `in_conv` and `out_conv` may alias).
// Grid: (hc, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void q4_ple_post_1(
    const float *res_hc, const float *key_raw, const float *value,
    const float *norm_key, const float *norm_query, const float *norm_conv,
    const float *conv_w, const float *in_conv, float *out_conv, float *out,
    int hc, int hidden, float eps) {
    __shared__ float part_a[8];
    __shared__ float part_b[8];
    const int s = blockIdx.x;
    if (s >= hc) {
        return;
    }
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float r_reg[8];
    float k_reg[8];
    float r_sq = 0.0f;
    float k_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = tid + i * 256;
        if (h < hidden) {
            const float rv = __ldg(&res_hc[s * hidden + h]);
            const float kv = __ldg(&key_raw[s * hidden + h]);
            r_reg[i] = rv;
            k_reg[i] = kv;
            r_sq = fmaf(rv, rv, r_sq);
            k_sq = fmaf(kv, kv, k_sq);
        }
    }
    r_sq = q4_warp_sum(r_sq);
    k_sq = q4_warp_sum(k_sq);
    if (lane == 0) {
        part_a[warp] = r_sq;
        part_b[warp] = k_sq;
    }
    __syncthreads();
    float r_tot = 0.0f;
    float k_tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        r_tot += part_a[w];
        k_tot += part_b[w];
    }
    const float inv_r = rsqrtf(r_tot / (float) hidden + eps);
    const float inv_k = rsqrtf(k_tot / (float) hidden + eps);
    __syncthreads();

    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = tid + i * 256;
        if (h < hidden) {
            const int ch = s * hidden + h;
            const float kn = k_reg[i] * inv_k * __ldg(&norm_key[ch]);
            const float qn = r_reg[i] * inv_r * __ldg(&norm_query[ch]);
            dot = fmaf(kn, qn, dot);
        }
    }
    dot = q4_warp_sum(dot);
    if (lane == 0) {
        part_a[warp] = dot;
    }
    __syncthreads();
    float dot_tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        dot_tot += part_a[w];
    }
    dot_tot *= rsqrtf((float) hidden);
    const float mag = sqrtf(fmaxf(fabsf(dot_tot), 1.0e-6f));
    const float sgn = (dot_tot > 0.0f ? 1.0f : 0.0f) - (dot_tot < 0.0f ? 1.0f : 0.0f);
    const float gate = q4_sigmoid(sgn * mag);
    __syncthreads();

    float g_reg[8];
    float g_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = tid + i * 256;
        if (h < hidden) {
            const float gv = __ldg(&value[h]) * gate;
            g_reg[i] = gv;
            g_sq = fmaf(gv, gv, g_sq);
        }
    }
    g_sq = q4_warp_sum(g_sq);
    if (lane == 0) {
        part_a[warp] = g_sq;
    }
    __syncthreads();
    float g_tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        g_tot += part_a[w];
    }
    const float inv_g = rsqrtf(g_tot / (float) hidden + eps);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = tid + i * 256;
        if (h < hidden) {
            const int ch = s * hidden + h;
            const float x_norm = g_reg[i] * inv_g * __ldg(&norm_conv[ch]);
            const float *cs_in = in_conv + (long long) ch * 9;
            float *cs_out = out_conv + (long long) ch * 9;
            float hist[9];
#pragma unroll
            for (int c = 0; c < 9; ++c) {
                hist[c] = __ldg(&cs_in[c]);
            }
            const float4 cw = *(const float4 *) (conv_w + (long long) ch * 4);
            const float acc = fmaf(hist[0], cw.x, fmaf(hist[3], cw.y, fmaf(hist[6], cw.z, x_norm * cw.w)));
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                cs_out[c] = hist[c + 1];
            }
            cs_out[8] = x_norm;
            const float conv_out = acc * q4_sigmoid(acc);
            out[ch] = r_reg[i] + g_reg[i] + conv_out;
        }
    }
}

// Single-token QSA indexer key tail append + optional kpool block pooling
// (mean + RMSNorm + partial NeoX RoPE -> F16) in 1 warp, in-place.
extern "C" __global__ void q4_qsa_pool_step(
    const float *new_raw, unsigned short *tail_buf, unsigned short *pooled_buf,
    const float *k_norm, const float *cos_table, const float *sin_table,
    int rem_in, int kpool, int old_pools, int dim, int half, float eps) {
    __shared__ float normed[256];
    const int lane = threadIdx.x & 31;
    for (int d = lane; d < dim; d += 32) {
        tail_buf[rem_in * dim + d] = q4_f2h(__ldg(&new_raw[d]));
    }
    if (rem_in + 1 < kpool) {
        return;
    }
    __syncwarp();
    const float inv_kpool = 1.0f / (float) kpool;
    float sq = 0.0f;
    for (int d = lane; d < dim; d += 32) {
        float sum = 0.0f;
        for (int r = 0; r < kpool; ++r) {
            sum += q4_h2f(tail_buf[r * dim + d]);
        }
        const float mean = sum * inv_kpool;
        normed[d] = mean;
        sq = fmaf(mean, mean, sq);
    }
    sq = q4_warp_sum(sq);
    const float inv_rms = rsqrtf(sq / (float) dim + eps);
    for (int d = lane; d < dim; d += 32) {
        normed[d] = normed[d] * inv_rms * __ldg(&k_norm[d]);
    }
    __syncwarp();
    unsigned short *dst = pooled_buf + (long long) old_pools * dim;
    for (int d = lane; d < dim; d += 32) {
        const float value = normed[d];
        float rot;
        if (d < half) {
            rot = value * __ldg(&cos_table[d]) - normed[d + half] * __ldg(&sin_table[d]);
        } else if (d < 2 * half) {
            rot = value * __ldg(&cos_table[d - half]) + normed[d - half] * __ldg(&sin_table[d - half]);
        } else {
            rot = value;
        }
        dst[d] = q4_f2h(rot);
    }
}

// Single-token QSA prep fusion (1 warp = 32 threads per block):
// - Blocks 0 .. q_heads - 1: norm_rope(q) -> F32 `q_out`
// - Blocks q_heads .. q_heads + kv_heads - 1: norm_rope(k) -> F16 `kv_k` AND cast(v) -> F16 `kv_v`
// - Block q_heads + kv_heads (when `has_idx != 0`): `qsa_pool_step`
// - Remaining `idx_q_heads` blocks: norm_rope(q_idx) -> F32 `q_idx_out`
extern "C" __global__ void q4_qsa_prep_1(
    const float *q_flat, int q_heads, int q_head_stride, const float *q_norm, float *q_out,
    const float *k_flat, const float *v_flat, int kv_heads, const float *k_norm,
    unsigned short *kv_k, unsigned short *kv_v, long long kv_capacity, long long kv_write_pos,
    int head_dim, const float *cos_table, const float *sin_table, int half, float eps,
    int has_idx, const float *idx_k_raw, unsigned short *tail_buf, unsigned short *pooled_buf,
    const float *idx_k_norm, const float *p_cos, const float *p_sin,
    int rem_in, int kpool, int old_pools, int idx_dim,
    const float *q_idx_flat, const float *idx_q_norm, float *q_idx_out, int idx_q_heads) {
    __shared__ float normed[256];
    const int b = blockIdx.x;
    const int lane = threadIdx.x & 31;

    if (b < q_heads) {
        const float *x = q_flat + (long long) b * q_head_stride;
        float sq = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            const float v = __ldg(&x[d]);
            sq = fmaf(v, v, sq);
        }
        sq = q4_warp_sum(sq);
        const float inv_rms = rsqrtf(sq / (float) head_dim + eps);
        float *o = q_out + (long long) b * head_dim;
        for (int d = lane; d < head_dim; d += 32) {
            const float val = __ldg(&x[d]) * inv_rms * __ldg(&q_norm[d]);
            if (d < half) {
                const float pair = __ldg(&x[d + half]) * inv_rms * __ldg(&q_norm[d + half]);
                o[d] = val * __ldg(&cos_table[d]) - pair * __ldg(&sin_table[d]);
            } else if (d < 2 * half) {
                const float pair = __ldg(&x[d - half]) * inv_rms * __ldg(&q_norm[d - half]);
                o[d] = val * __ldg(&cos_table[d - half]) + pair * __ldg(&sin_table[d - half]);
            } else {
                o[d] = val;
            }
        }
        return;
    }

    if (b < q_heads + kv_heads) {
        const int kh = b - q_heads;
        const float *x = k_flat + (long long) kh * head_dim;
        const float *v_src = v_flat + (long long) kh * head_dim;
        float sq = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            const float v = __ldg(&x[d]);
            sq = fmaf(v, v, sq);
        }
        sq = q4_warp_sum(sq);
        const float inv_rms = rsqrtf(sq / (float) head_dim + eps);
        const long long kv_off = ((long long) kh * kv_capacity + kv_write_pos) * head_dim;
        unsigned short *ko = kv_k + kv_off;
        unsigned short *vo = kv_v + kv_off;
        for (int d = lane; d < head_dim; d += 32) {
            const float val = __ldg(&x[d]) * inv_rms * __ldg(&k_norm[d]);
            float rot;
            if (d < half) {
                const float pair = __ldg(&x[d + half]) * inv_rms * __ldg(&k_norm[d + half]);
                rot = val * __ldg(&cos_table[d]) - pair * __ldg(&sin_table[d]);
            } else if (d < 2 * half) {
                const float pair = __ldg(&x[d - half]) * inv_rms * __ldg(&k_norm[d - half]);
                rot = val * __ldg(&cos_table[d - half]) + pair * __ldg(&sin_table[d - half]);
            } else {
                rot = val;
            }
            ko[d] = q4_f2h(rot);
            vo[d] = q4_f2h(__ldg(&v_src[d]));
        }
        return;
    }

    if (has_idx && b == q_heads + kv_heads) {
        for (int d = lane; d < idx_dim; d += 32) {
            tail_buf[rem_in * idx_dim + d] = q4_f2h(__ldg(&idx_k_raw[d]));
        }
        if (rem_in + 1 < kpool) {
            return;
        }
        __syncwarp();
        const float inv_kpool = 1.0f / (float) kpool;
        float sq = 0.0f;
        for (int d = lane; d < idx_dim; d += 32) {
            float sum = 0.0f;
            for (int r = 0; r < kpool; ++r) {
                sum += q4_h2f(tail_buf[r * idx_dim + d]);
            }
            const float mean = sum * inv_kpool;
            normed[d] = mean;
            sq = fmaf(mean, mean, sq);
        }
        sq = q4_warp_sum(sq);
        const float inv_rms = rsqrtf(sq / (float) idx_dim + eps);
        for (int d = lane; d < idx_dim; d += 32) {
            normed[d] = normed[d] * inv_rms * __ldg(&idx_k_norm[d]);
        }
        __syncwarp();
        unsigned short *dst = pooled_buf + (long long) old_pools * idx_dim;
        for (int d = lane; d < idx_dim; d += 32) {
            const float val = normed[d];
            float rot;
            if (d < half) {
                rot = val * __ldg(&p_cos[d]) - normed[d + half] * __ldg(&p_sin[d]);
            } else if (d < 2 * half) {
                rot = val * __ldg(&p_cos[d - half]) + normed[d - half] * __ldg(&p_sin[d - half]);
            } else {
                rot = val;
            }
            dst[d] = q4_f2h(rot);
        }
        return;
    }

    const int ih = b - (q_heads + kv_heads + (has_idx ? 1 : 0));
    if (ih >= 0 && ih < idx_q_heads) {
        const float *x = q_idx_flat + (long long) ih * idx_dim;
        float sq = 0.0f;
        for (int d = lane; d < idx_dim; d += 32) {
            const float v = __ldg(&x[d]);
            sq = fmaf(v, v, sq);
        }
        sq = q4_warp_sum(sq);
        const float inv_rms = rsqrtf(sq / (float) idx_dim + eps);
        float *o = q_idx_out + (long long) ih * idx_dim;
        for (int d = lane; d < idx_dim; d += 32) {
            const float val = __ldg(&x[d]) * inv_rms * __ldg(&idx_q_norm[d]);
            if (d < half) {
                const float pair = __ldg(&x[d + half]) * inv_rms * __ldg(&idx_q_norm[d + half]);
                o[d] = val * __ldg(&cos_table[d]) - pair * __ldg(&sin_table[d]);
            } else if (d < 2 * half) {
                const float pair = __ldg(&x[d - half]) * inv_rms * __ldg(&idx_q_norm[d - half]);
                o[d] = val * __ldg(&cos_table[d - half]) + pair * __ldg(&sin_table[d - half]);
            } else {
                o[d] = val;
            }
        }
    }
}
"#;

/// Keys per block of the few-query sparse attention (`Q4_PART_KEYS`).
const SPARSE_PART_KEYS: usize = 128;
/// Query heads one sparse-attention block serves (`Q4_SPARSE_HEADS`).
const SPARSE_HEADS: usize = 4;
/// Most keys one sparse query attends (`Q4_SPARSE_MAX_KEYS`).
const SPARSE_MAX_KEYS: usize = 2112;

static PTX: OnceLock<std::result::Result<String, String>> = OnceLock::new();

fn ptx() -> Result<&'static str> {
    match PTX.get_or_init(|| {
        compile_ptx_with_opts(
            SOURCE,
            CompileOptions {
                name: Some("qwen4.cu".to_string()),
                arch: Some("compute_70"),
                use_fast_math: Some(false),
                ..Default::default()
            },
        )
        .map(|ptx| ptx.to_src())
        .map_err(|error| error.to_string())
    }) {
        Ok(ptx) => Ok(ptx.as_str()),
        Err(error) => candle_core::bail!("failed to compile the Qwen4 CUDA kernels: {error}"),
    }
}

struct CachedFunc {
    func: CudaFunction,
    stream: Arc<CudaStream>,
}

impl CachedFunc {
    #[inline]
    fn builder(&self) -> LaunchArgs<'_> {
        self.stream.launch_builder(&self.func)
    }
}

struct LoadedFuncs {
    qmatvec: CachedFunc,
    qmatvec3: CachedFunc,
    qmatvec_ba: CachedFunc,
    f32_matvec: CachedFunc,
    bf16_matvec: CachedFunc,
    bf16_matvec_wide: CachedFunc,
    hc_down_post: CachedFunc,
    hc_norm: CachedFunc,
    hc_up_mix: CachedFunc,
    hc_up_mix_256: CachedFunc,
    hc_gate_mix: CachedFunc,
    route_topk: CachedFunc,
    moe_gate_up: CachedFunc,
    moe_down_slots: CachedFunc,
    moe_down_reduce: CachedFunc,
    dn_conv_prep: CachedFunc,
    dn_scan_inplace: CachedFunc,
    dn_gate: CachedFunc,
    ple_post_1: CachedFunc,
    norm_rope: CachedFunc,
    attn_gate: CachedFunc,
    qsa_select: CachedFunc,
    qsa_sparse_attn: CachedFunc,
    qsa_scores: CachedFunc,
    qsa_sparse_part: CachedFunc,
    qsa_sparse_combine: CachedFunc,
    qsa_pool_step: CachedFunc,
    qsa_prep_1: CachedFunc,
}

impl LoadedFuncs {
    fn load(device: &CudaDevice) -> Result<Self> {
        let ptx = ptx()?;
        let stream = device.cuda_stream();
        let f = |name| -> Result<CachedFunc> {
            Ok(CachedFunc {
                func: device
                    .get_or_load_custom_func(name, MODULE, ptx)?
                    .into_cuda_function(),
                stream: Arc::clone(&stream),
            })
        };
        Ok(Self {
            qmatvec: f("q4_qmatvec")?,
            qmatvec3: f("q4_qmatvec3")?,
            qmatvec_ba: f("q4_qmatvec_ba")?,
            f32_matvec: f("q4_f32_matvec")?,
            bf16_matvec: f("q4_bf16_matvec")?,
            bf16_matvec_wide: f("q4_bf16_matvec_wide")?,
            hc_down_post: f("q4_hc_down_post")?,
            hc_norm: f("q4_hc_norm")?,
            hc_up_mix: f("q4_hc_up_mix")?,
            hc_up_mix_256: f("q4_hc_up_mix_256")?,
            hc_gate_mix: f("q4_hc_gate_mix")?,
            route_topk: f("q4_route_topk")?,
            moe_gate_up: f("q4_moe_gate_up")?,
            moe_down_slots: f("q4_moe_down_slots")?,
            moe_down_reduce: f("q4_moe_down_reduce")?,
            dn_conv_prep: f("q4_dn_conv_prep_128")?,
            dn_scan_inplace: f("q4_dn_scan_128_inplace")?,
            dn_gate: f("q4_dn_gate")?,
            ple_post_1: f("q4_ple_post_1")?,
            norm_rope: f("q4_norm_rope")?,
            attn_gate: f("q4_attn_gate")?,
            qsa_select: f("q4_qsa_select")?,
            qsa_sparse_attn: f("q4_qsa_sparse_attn")?,
            qsa_scores: f("q4_qsa_scores")?,
            qsa_sparse_part: f("q4_qsa_sparse_part")?,
            qsa_sparse_combine: f("q4_qsa_sparse_combine")?,
            qsa_pool_step: f("q4_qsa_pool_step")?,
            qsa_prep_1: f("q4_qsa_prep_1")?,
        })
    }
}

thread_local! {
    static FUNCS: RefCell<Option<(DeviceId, Rc<LoadedFuncs>)>> = const { RefCell::new(None) };
}

#[inline]
fn funcs(device: &CudaDevice) -> Result<Rc<LoadedFuncs>> {
    let id = device.id();
    let cached = FUNCS.with(|slot| {
        slot.borrow()
            .as_ref()
            .and_then(|(cached_id, f)| (*cached_id == id).then(|| Rc::clone(f)))
    });
    if let Some(f) = cached {
        return Ok(f);
    }
    let loaded = Rc::new(LoadedFuncs::load(device)?);
    FUNCS.with(|slot| *slot.borrow_mut() = Some((id, Rc::clone(&loaded))));
    Ok(loaded)
}

/// Compile the kernels and load each entry point ahead of use, so no module
/// load happens inside a captured decode step.
pub(super) fn precompile(device: &candle_core::Device) -> anyhow::Result<()> {
    if !device.is_cuda() {
        return Ok(());
    }
    let device = device.as_cuda_device()?;
    let _ = funcs(device)?;
    Ok(())
}

fn cuda_only<T>() -> Result<T> {
    candle_core::bail!("this Qwen4 kernel only runs on CUDA")
}

#[inline]
fn to_i32(value: usize, what: &str) -> Result<i32> {
    i32::try_from(value)
        .map_err(|_| candle_core::Error::Msg(format!("Qwen4 {what} exceeds the kernel range")))
}

#[inline]
fn device_of(tensor: &Tensor) -> Result<CudaDevice> {
    match tensor.device() {
        candle_core::Device::Cuda(device) => Ok(device.clone()),
        _ => cuda_only(),
    }
}

#[inline]
fn storage_addr<'a>(
    storage: &'a Storage,
    layout: &Layout,
    device: &CudaDevice,
    stream: &'a CudaStream,
) -> Result<(u64, SyncOnDrop<'a>)> {
    let Storage::Cuda(storage) = storage else {
        return cuda_only();
    };
    if device.id() != storage.device().id() {
        candle_core::bail!("Qwen4 kernel inputs are on different devices")
    }
    let (base, guard) = match storage.dtype() {
        DType::F32 => storage.as_cuda_slice::<f32>()?.device_ptr(stream),
        DType::U32 => storage.as_cuda_slice::<u32>()?.device_ptr(stream),
        DType::F16 => storage.as_cuda_slice::<half::f16>()?.device_ptr(stream),
        DType::BF16 => storage.as_cuda_slice::<half::bf16>()?.device_ptr(stream),
        DType::U8 => storage.as_cuda_slice::<u8>()?.device_ptr(stream),
        dtype => candle_core::bail!("Qwen4 kernels take no {dtype:?} inputs"),
    };
    Ok((
        base + (layout.start_offset() * storage.dtype().size_in_bytes()) as u64,
        guard,
    ))
}

#[inline]
fn output(device: &CudaDevice, elements: usize) -> Result<CudaSlice<f32>> {
    // SAFETY: every kernel here writes each element of its output.
    Ok(unsafe { device.alloc::<f32>(elements.max(1))? })
}

#[inline]
fn wrap(device: &CudaDevice, slice: CudaSlice<f32>, shape: impl Into<Shape>) -> Tensor {
    Tensor::from((
        Storage::Cuda(CudaStorage::wrap_cuda_slice(slice, device.clone())),
        shape.into(),
    ))
}

/// Allocate an uninitialized contiguous F32 CUDA tensor without recording a
/// zero-fill kernel node (for full-overwrite state buffers such as
/// [`dn_decode_step`] and [`ple_post_1`]).
pub(super) fn alloc_uninit_f32(
    shape: impl Into<Shape>,
    device: &candle_core::Device,
) -> Result<Tensor> {
    let candle_core::Device::Cuda(cuda) = device else {
        return cuda_only();
    };
    let shape = shape.into();
    let slice = output(cuda, shape.elem_count())?;
    Ok(wrap(cuda, slice, shape))
}

#[inline]
fn grid(elements: usize, per_block: usize, threads: u32) -> Result<LaunchConfig> {
    let blocks = elements.div_ceil(per_block).max(1);
    if blocks > i32::MAX as usize {
        candle_core::bail!("Qwen4 launch is too large")
    }
    Ok(LaunchConfig {
        grid_dim: (blocks as u32, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    })
}

#[inline]
fn expect(tensor: &Tensor, dtype: DType, what: &str) -> Result<()> {
    if tensor.dtype() != dtype {
        candle_core::bail!("Qwen4 {what} must be {dtype:?}, got {:?}", tensor.dtype())
    }
    Ok(())
}

/// `tensor` as contiguous F32 (itself when it already is).
#[inline]
fn dense(tensor: &Tensor, what: &str) -> Result<Tensor> {
    expect(tensor, DType::F32, what)?;
    if tensor.is_contiguous() {
        Ok(tensor.clone())
    } else {
        tensor.contiguous()
    }
}

/// The row stride (elements) of a 2-D F32 tensor whose rows are contiguous
/// but may be column slices of wider rows.
#[inline]
fn row_stride(tensor: &Tensor, what: &str) -> Result<usize> {
    let (rows, width) = tensor.dims2()?;
    let stride = tensor.stride();
    if tensor.dtype() != DType::F32 || stride[1] != 1 || (rows > 1 && stride[0] < width) {
        candle_core::bail!("Qwen4 {what} must be f32 with contiguous rows")
    }
    Ok(if rows > 1 { stride[0] } else { width })
}

/// GGUF block byte size and elements of a format the quantized kernels read.
#[inline]
fn quant_format(dtype: GgmlDType) -> Option<(i32, usize, usize)> {
    match dtype {
        GgmlDType::Q4K => Some((144, 144, 256)),
        GgmlDType::Q6K => Some((210, 210, 256)),
        GgmlDType::Q8_0 => Some((34, 34, 32)),
        _ => None,
    }
}

/// Whether the quantized kernels read `dtype` rows of `cols` elements.
pub(super) fn supports_quant(dtype: GgmlDType, cols: usize) -> bool {
    quant_format(dtype).is_some_and(|(_, _, block)| cols.is_multiple_of(block))
        && cols.is_multiple_of(32)
}

struct QuantRows {
    fmt: i32,
    row_bytes: i64,
}

#[inline]
fn quant_rows(weight: &QTensor, rows: usize, cols: usize, what: &str) -> Result<QuantRows> {
    let Some((fmt, type_size, block)) = quant_format(weight.dtype()) else {
        candle_core::bail!("Qwen4 {what} format {:?} is unsupported", weight.dtype())
    };
    if !cols.is_multiple_of(block)
        || !cols.is_multiple_of(32)
        || weight.shape().elem_count() != rows * cols
        || weight.storage_size_in_bytes() != rows * (cols / block) * type_size
    {
        candle_core::bail!("Qwen4 {what} geometry differs")
    }
    Ok(QuantRows {
        fmt,
        row_bytes: ((cols / block) * type_size) as i64,
    })
}

/// Cycle-1 4-warp K-parallel quantized matrix-vector product (zero pre-loop barrier).
#[inline]
pub(super) fn qmatvec_dp4a(x: &Tensor, weight: &QTensor) -> Result<Tensor> {
    qmatvec(x, weight)
}

/// Cycle-1 fused quantized `weight` + BF16 `ba_weight` sharing input `x` (zero tail wave).
#[inline]
pub(super) fn qmatvec_ba_dp4a(
    x: &Tensor,
    weight: &QTensor,
    ba_weight: &Tensor,
) -> Result<(Tensor, Tensor)> {
    qmatvec_ba(x, weight, ba_weight)
}

/// Two to five Cycle-1 4-warp K-parallel quantized projections sharing input `x` in ONE launch.
#[allow(clippy::type_complexity)]
pub(super) fn qmatvec5_dp4a(
    x: &Tensor,
    w0: &QTensor,
    w1: &QTensor,
    w2: Option<&QTensor>,
    w3: Option<&QTensor>,
    w4: Option<&QTensor>,
) -> Result<(
    Tensor,
    Tensor,
    Option<Tensor>,
    Option<Tensor>,
    Option<Tensor>,
)> {
    let device = device_of(x)?;
    let (tokens, cols) = x.dims2()?;
    let stride = row_stride(x, "qmatvec5 input")? as i64;
    let check_req = |w: &QTensor, tag: &str| -> Result<(usize, QuantRows)> {
        let d = w.shape().dims();
        if d.len() != 2 || d[1] != cols {
            candle_core::bail!("Qwen4 {tag} geometry differs")
        }
        Ok((d[0], quant_rows(w, d[0], cols, tag)?))
    };
    let check_opt = |w: Option<&QTensor>, tag: &str| -> Result<Option<(usize, QuantRows)>> {
        w.map(|w| check_req(w, tag)).transpose()
    };
    let (r0, q0) = check_req(w0, "qmatvec5 w0")?;
    let (r1, q1) = check_req(w1, "qmatvec5 w1")?;
    let i2 = check_opt(w2, "qmatvec5 w2")?;
    let i3 = check_opt(w3, "qmatvec5 w3")?;
    let i4 = check_opt(w4, "qmatvec5 w4")?;

    let (xs, xl) = x.storage_and_layout();
    let stream = device.cuda_stream();
    let (x_addr, _xg) = storage_addr(&xs, xl, &device, &stream)?;
    let (p0, _g0) = w0.device_ptr_with_guard(&stream)?;
    let (p1, _g1) = w1.device_ptr_with_guard(&stream)?;
    let (p0, p1) = (p0 as u64, p1 as u64);
    let null = 0u64;
    let (mut _g2, mut _g3, mut _g4) = (None, None, None);
    let (p2, r2, fmt2, rb2) = match (w2, &i2) {
        (Some(w), Some((r, q))) => {
            let (ptr, g) = w.device_ptr_with_guard(&stream)?;
            _g2 = Some(g);
            (ptr as u64, *r, q.fmt, q.row_bytes)
        }
        _ => (null, 0usize, 0i32, 0i64),
    };
    let (p3, r3, fmt3, rb3) = match (w3, &i3) {
        (Some(w), Some((r, q))) => {
            let (ptr, g) = w.device_ptr_with_guard(&stream)?;
            _g3 = Some(g);
            (ptr as u64, *r, q.fmt, q.row_bytes)
        }
        _ => (null, 0usize, 0i32, 0i64),
    };
    let (p4, r4, fmt4, rb4) = match (w4, &i4) {
        (Some(w), Some((r, q))) => {
            let (ptr, g) = w.device_ptr_with_guard(&stream)?;
            _g4 = Some(g);
            (ptr as u64, *r, q.fmt, q.row_bytes)
        }
        _ => (null, 0usize, 0i32, 0i64),
    };

    let mut out0 = output(&device, tokens * r0)?;
    let mut out1 = output(&device, tokens * r1)?;
    let mut out2 = (r2 > 0).then(|| output(&device, tokens * r2)).transpose()?;
    let mut out3 = (r3 > 0).then(|| output(&device, tokens * r3)).transpose()?;
    let mut out4 = (r4 > 0).then(|| output(&device, tokens * r4)).transpose()?;
    let f = funcs(&device)?;
    let (tokens_i, cols_i, r0_i, r1_i, r2_i, r3_i, r4_i) = (
        to_i32(tokens, "qmatvec5 tokens")?,
        to_i32(cols, "qmatvec5 cols")?,
        to_i32(r0, "qmatvec5 rows0")?,
        to_i32(r1, "qmatvec5 rows1")?,
        to_i32(r2, "qmatvec5 rows2")?,
        to_i32(r3, "qmatvec5 rows3")?,
        to_i32(r4, "qmatvec5 rows4")?,
    );
    let tiles = r0.div_ceil(2) + r1.div_ceil(2) + r2.div_ceil(2) + r3.div_ceil(2) + r4.div_ceil(2);
    let mut b = f.qmatvec3.builder();
    b.arg(&x_addr)
        .arg(&stride)
        .arg(&p0)
        .arg(&mut out0)
        .arg(&r0_i)
        .arg(&q0.fmt)
        .arg(&q0.row_bytes)
        .arg(&p1)
        .arg(&mut out1)
        .arg(&r1_i)
        .arg(&q1.fmt)
        .arg(&q1.row_bytes)
        .arg(&p2);
    match out2.as_mut() {
        Some(o) => b.arg(o),
        None => b.arg(&null),
    };
    b.arg(&r2_i).arg(&fmt2).arg(&rb2).arg(&p3);
    match out3.as_mut() {
        Some(o) => b.arg(o),
        None => b.arg(&null),
    };
    b.arg(&r3_i).arg(&fmt3).arg(&rb3).arg(&p4);
    match out4.as_mut() {
        Some(o) => b.arg(o),
        None => b.arg(&null),
    };
    b.arg(&r4_i)
        .arg(&fmt4)
        .arg(&rb4)
        .arg(&tokens_i)
        .arg(&cols_i);
    // SAFETY: shapes and byte lengths were checked; inputs are held.
    unsafe { b.launch(grid(tokens * tiles, 1, 128)?) }.w()?;
    Ok((
        wrap(&device, out0, (tokens, r0)),
        wrap(&device, out1, (tokens, r1)),
        out2.map(|o| wrap(&device, o, (tokens, r2))),
        out3.map(|o| wrap(&device, o, (tokens, r3))),
        out4.map(|o| wrap(&device, o, (tokens, r4))),
    ))
}

/// `x` `[tokens, cols]` (F32 rows, possibly slices of wider rows) times the
/// quantized `weight` `[rows, cols]` transposed: `[tokens, rows]` F32.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn qmatvec(x: &Tensor, weight: &QTensor) -> Result<Tensor> {
    let device = device_of(x)?;
    let (tokens, cols) = x.dims2()?;
    let dims = weight.shape().dims();
    if dims.len() != 2 || dims[1] != cols {
        candle_core::bail!("Qwen4 quantized product geometry differs")
    }
    let rows = dims[0];
    let quant = quant_rows(weight, rows, cols, "quantized product")?;
    let stride = row_stride(x, "product input")? as i64;
    let (xs, xl) = x.storage_and_layout();
    let stream = device.cuda_stream();
    let (x_addr, _x_guard) = storage_addr(&xs, xl, &device, &stream)?;
    let (weights, _weight_guard) = weight.device_ptr_with_guard(&stream)?;
    let weights = weights as u64;
    let mut out = output(&device, tokens * rows)?;
    let f = funcs(&device)?;
    let rows_per_block: usize = if tokens * rows >= 2048 { 2 } else { 1 };
    let tiles_per_tok = rows.div_ceil(rows_per_block);
    let (tokens_i, rows_i, cols_i, rpb_i) = (
        to_i32(tokens, "product tokens")?,
        to_i32(rows, "product rows")?,
        to_i32(cols, "product width")?,
        rows_per_block as i32,
    );
    let mut builder = f.qmatvec.builder();
    builder
        .arg(&x_addr)
        .arg(&stride)
        .arg(&weights)
        .arg(&mut out)
        .arg(&tokens_i)
        .arg(&rows_i)
        .arg(&cols_i)
        .arg(&quant.fmt)
        .arg(&quant.row_bytes)
        .arg(&rpb_i);
    // 128 threads (4 K-parallel warps) per block.
    // SAFETY: shapes and byte lengths were checked; inputs are held.
    unsafe { builder.launch(grid(tokens * tiles_per_tok, 1, 128)?) }.w()?;
    Ok(wrap(&device, out, (tokens, rows)))
}

/// Fused quantized `weight` `[rows, cols]` + BF16 `ba_weight` `[ba_rows, cols]`
/// sharing input `x` `[tokens, cols]` in one launch.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn qmatvec_ba(
    x: &Tensor,
    weight: &QTensor,
    ba_weight: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let device = device_of(x)?;
    let (tokens, cols) = x.dims2()?;
    let dims = weight.shape().dims();
    if dims.len() != 2 || dims[1] != cols {
        candle_core::bail!("Qwen4 qmatvec_ba quantized geometry differs")
    }
    let rows = dims[0];
    let ba_rows = bf16_weight(ba_weight, cols, "qmatvec_ba BF16 weight")?;
    let quant = quant_rows(weight, rows, cols, "qmatvec_ba weight")?;
    let stride = row_stride(x, "qmatvec_ba input")? as i64;
    let (xs, xl) = x.storage_and_layout();
    let (bs, bl) = ba_weight.storage_and_layout();
    let stream = device.cuda_stream();
    let (x_addr, _x_guard) = storage_addr(&xs, xl, &device, &stream)?;
    let (ba_addr, _ba_guard) = storage_addr(&bs, bl, &device, &stream)?;
    let (weights, _weight_guard) = weight.device_ptr_with_guard(&stream)?;
    let weights = weights as u64;
    let mut out = output(&device, tokens * rows)?;
    let mut ba_out = output(&device, tokens * ba_rows)?;
    let f = funcs(&device)?;
    let (tokens_i, rows_i, ba_rows_i, cols_i) = (
        to_i32(tokens, "qmatvec_ba tokens")?,
        to_i32(rows, "qmatvec_ba rows")?,
        to_i32(ba_rows, "qmatvec_ba ba_rows")?,
        to_i32(cols, "qmatvec_ba cols")?,
    );
    let tiles = rows.div_ceil(2).max(ba_rows);
    let mut builder = f.qmatvec_ba.builder();
    builder
        .arg(&x_addr)
        .arg(&stride)
        .arg(&weights)
        .arg(&mut out)
        .arg(&rows_i)
        .arg(&quant.fmt)
        .arg(&quant.row_bytes)
        .arg(&ba_addr)
        .arg(&mut ba_out)
        .arg(&ba_rows_i)
        .arg(&tokens_i)
        .arg(&cols_i);
    // SAFETY: shapes and byte lengths were checked; inputs are held.
    unsafe { builder.launch(grid(tokens * tiles, 1, 128)?) }.w()?;
    Ok((
        wrap(&device, out, (tokens, rows)),
        wrap(&device, ba_out, (tokens, ba_rows)),
    ))
}

/// Three or four quantized projections `(w0, w1, w2, optional w3)` sharing `x` `[tokens, cols]`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn qmatvec4(
    x: &Tensor,
    w0: &QTensor,
    w1: &QTensor,
    w2: &QTensor,
    w3: Option<&QTensor>,
) -> Result<(Tensor, Tensor, Tensor, Option<Tensor>)> {
    let device = device_of(x)?;
    let (tokens, cols) = x.dims2()?;
    let d0 = w0.shape().dims();
    let d1 = w1.shape().dims();
    let d2 = w2.shape().dims();
    if d0.len() != 2
        || d1.len() != 2
        || d2.len() != 2
        || d0[1] != cols
        || d1[1] != cols
        || d2[1] != cols
    {
        candle_core::bail!("Qwen4 qmatvec4 geometry differs")
    }
    let (r0, r1, r2) = (d0[0], d1[0], d2[0]);
    let q0 = quant_rows(w0, r0, cols, "qmatvec4 w0")?;
    let q1 = quant_rows(w1, r1, cols, "qmatvec4 w1")?;
    let q2 = quant_rows(w2, r2, cols, "qmatvec4 w2")?;
    let w3_info = match w3 {
        Some(w3) => {
            let d3 = w3.shape().dims();
            if d3.len() != 2 || d3[1] != cols {
                candle_core::bail!("Qwen4 qmatvec4 w3 geometry differs")
            }
            let r3 = d3[0];
            let q3 = quant_rows(w3, r3, cols, "qmatvec4 w3")?;
            Some((w3, r3, q3))
        }
        None => None,
    };
    let stride = row_stride(x, "qmatvec4 input")? as i64;
    let (xs, xl) = x.storage_and_layout();
    let stream = device.cuda_stream();
    let (x_addr, _x_guard) = storage_addr(&xs, xl, &device, &stream)?;
    let (p0, _g0) = w0.device_ptr_with_guard(&stream)?;
    let (p1, _g1) = w1.device_ptr_with_guard(&stream)?;
    let (p2, _g2) = w2.device_ptr_with_guard(&stream)?;
    let (p0, p1, p2) = (p0 as u64, p1 as u64, p2 as u64);
    let null = 0u64;
    let mut _g3 = None;
    let (p3, r3, fmt3, rb3) = match &w3_info {
        Some((w3, r3, q3)) => {
            let (ptr, guard) = w3.device_ptr_with_guard(&stream)?;
            _g3 = Some(guard);
            (ptr as u64, *r3, q3.fmt, q3.row_bytes)
        }
        None => (null, 0usize, 0i32, 0i64),
    };
    let mut out0 = output(&device, tokens * r0)?;
    let mut out1 = output(&device, tokens * r1)?;
    let mut out2 = output(&device, tokens * r2)?;
    let mut out3 = (r3 > 0).then(|| output(&device, tokens * r3)).transpose()?;
    let f = funcs(&device)?;
    let (tokens_i, cols_i, r0_i, r1_i, r2_i, r3_i) = (
        to_i32(tokens, "qmatvec4 tokens")?,
        to_i32(cols, "qmatvec4 cols")?,
        to_i32(r0, "qmatvec4 rows0")?,
        to_i32(r1, "qmatvec4 rows1")?,
        to_i32(r2, "qmatvec4 rows2")?,
        to_i32(r3, "qmatvec4 rows3")?,
    );
    let tiles = r0.div_ceil(2) + r1.div_ceil(2) + r2.div_ceil(2) + r3.div_ceil(2);
    let mut builder = f.qmatvec3.builder();
    builder
        .arg(&x_addr)
        .arg(&stride)
        .arg(&p0)
        .arg(&mut out0)
        .arg(&r0_i)
        .arg(&q0.fmt)
        .arg(&q0.row_bytes)
        .arg(&p1)
        .arg(&mut out1)
        .arg(&r1_i)
        .arg(&q1.fmt)
        .arg(&q1.row_bytes)
        .arg(&p2)
        .arg(&mut out2)
        .arg(&r2_i)
        .arg(&q2.fmt)
        .arg(&q2.row_bytes)
        .arg(&p3);
    match out3.as_mut() {
        Some(o3) => builder.arg(o3),
        None => builder.arg(&null),
    };
    let (zero_i, zero_i64) = (0i32, 0i64);
    builder
        .arg(&r3_i)
        .arg(&fmt3)
        .arg(&rb3)
        .arg(&null)
        .arg(&null)
        .arg(&zero_i)
        .arg(&zero_i)
        .arg(&zero_i64)
        .arg(&tokens_i)
        .arg(&cols_i);
    // SAFETY: shapes and byte lengths were checked; inputs are held.
    unsafe { builder.launch(grid(tokens * tiles, 1, 128)?) }.w()?;
    Ok((
        wrap(&device, out0, (tokens, r0)),
        wrap(&device, out1, (tokens, r1)),
        wrap(&device, out2, (tokens, r2)),
        out3.map(|o3| wrap(&device, o3, (tokens, r3))),
    ))
}

/// Three quantized projections `(w0, w1, w2)` sharing `x` `[tokens, cols]` in one launch.
#[allow(dead_code)]
pub(super) fn qmatvec3(
    x: &Tensor,
    w0: &QTensor,
    w1: &QTensor,
    w2: &QTensor,
) -> Result<(Tensor, Tensor, Tensor)> {
    let (o0, o1, o2, _) = qmatvec4(x, w0, w1, w2, None)?;
    Ok((o0, o1, o2))
}

/// `x` `[tokens, cols]` F32 times contiguous F32 `weight` `[rows, cols]` transposed.
pub(super) fn f32_matvec(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let device = device_of(x)?;
    let (tokens, cols) = x.dims2()?;
    let (rows, w_cols) = weight.dims2()?;
    if weight.dtype() != DType::F32 || w_cols != cols || !weight.is_contiguous() {
        candle_core::bail!("Qwen4 F32 product weight must be contiguous F32 [rows, {cols}]")
    }
    let stride = row_stride(x, "F32 product input")? as i64;
    let (xs, xl) = x.storage_and_layout();
    let (ws, wl) = weight.storage_and_layout();
    let stream = device.cuda_stream();
    let (x_addr, _x_guard) = storage_addr(&xs, xl, &device, &stream)?;
    let (w_addr, _w_guard) = storage_addr(&ws, wl, &device, &stream)?;
    let mut out = output(&device, tokens * rows)?;
    let f = funcs(&device)?;
    let (tokens_i, rows_i, cols_i) = (
        to_i32(tokens, "F32 product tokens")?,
        to_i32(rows, "F32 product rows")?,
        to_i32(cols, "F32 product cols")?,
    );
    let mut builder = f.f32_matvec.builder();
    builder
        .arg(&x_addr)
        .arg(&stride)
        .arg(&w_addr)
        .arg(&mut out)
        .arg(&tokens_i)
        .arg(&rows_i)
        .arg(&cols_i);
    let (blocks_per_tok, threads) = if rows >= 256 {
        (rows / 2, 256u32)
    } else {
        (rows, 128u32)
    };
    // SAFETY: shapes were checked; inputs are held.
    unsafe { builder.launch(grid(tokens * blocks_per_tok, 1, threads)?) }.w()?;
    Ok(wrap(&device, out, (tokens, rows)))
}

#[inline]
fn bf16_weight(weight: &Tensor, cols: usize, what: &str) -> Result<usize> {
    let (rows, weight_cols) = weight.dims2()?;
    if weight.dtype() != DType::BF16 || weight_cols != cols || !weight.is_contiguous() {
        candle_core::bail!("Qwen4 {what} must be contiguous BF16 [rows, {cols}]")
    }
    Ok(rows)
}

#[allow(clippy::too_many_arguments)]
fn bf16_matvec_launch(
    x: &Tensor,
    weight: &Tensor,
    split: usize,
    silu: bool,
    scale: f32,
) -> Result<(Tensor, Option<Tensor>)> {
    let device = device_of(x)?;
    let (tokens, cols) = x.dims2()?;
    let rows = bf16_weight(weight, cols, "BF16 product weight")?;
    if split > rows {
        candle_core::bail!("Qwen4 BF16 product split exceeds its rows")
    }
    let stride = row_stride(x, "BF16 product input")? as i64;
    let (xs, xl) = x.storage_and_layout();
    let (ws, wl) = weight.storage_and_layout();
    let stream = device.cuda_stream();
    let (x_addr, _x_guard) = storage_addr(&xs, xl, &device, &stream)?;
    let (w_addr, _w_guard) = storage_addr(&ws, wl, &device, &stream)?;
    let mut out = output(&device, tokens * split)?;
    let mut out2 = output(&device, tokens * (rows - split))?;
    let f = funcs(&device)?;
    let (tokens_i, rows_i, cols_i, split_i, silu_i) = (
        to_i32(tokens, "product tokens")?,
        to_i32(rows, "product rows")?,
        to_i32(cols, "product width")?,
        to_i32(split, "product split")?,
        i32::from(silu),
    );
    if cols.is_multiple_of(8) && cols >= 1024 && (w_addr & 15) == 0 {
        let (rpb_i, blocks) = if split >= 128 && rows > split && rows - split <= split {
            // Zero-tail-wave HC mode: `split` blocks per token, first `rows - split`
            // blocks also compute one `inject` row sharing the same `x` loads.
            (0i32, tokens * split)
        } else {
            let rows_per_block: usize = if tokens * rows >= 512 { 2 } else { 1 };
            (
                rows_per_block as i32,
                tokens * rows.div_ceil(rows_per_block),
            )
        };
        let mut builder = f.bf16_matvec_wide.builder();
        builder
            .arg(&x_addr)
            .arg(&stride)
            .arg(&w_addr)
            .arg(&mut out)
            .arg(&mut out2)
            .arg(&tokens_i)
            .arg(&rows_i)
            .arg(&cols_i)
            .arg(&split_i)
            .arg(&silu_i)
            .arg(&scale)
            .arg(&rpb_i);
        // SAFETY: shapes and 16B weight alignment were checked; inputs are held.
        unsafe { builder.launch(grid(blocks, 1, 128)?) }.w()?;
    } else {
        let mut builder = f.bf16_matvec.builder();
        builder
            .arg(&x_addr)
            .arg(&stride)
            .arg(&w_addr)
            .arg(&mut out)
            .arg(&mut out2)
            .arg(&tokens_i)
            .arg(&rows_i)
            .arg(&cols_i)
            .arg(&split_i)
            .arg(&silu_i)
            .arg(&scale);
        // SAFETY: shapes were checked; inputs are held.
        unsafe { builder.launch(grid(tokens * rows, 8, 256)?) }.w()?;
    }
    let first = wrap(&device, out, (tokens, split));
    let second = (rows > split).then(|| wrap(&device, out2, (tokens, rows - split)));
    Ok((first, second))
}

/// `x` `[tokens, cols]` F32 times BF16 `weight` `[rows, cols]` transposed.
pub(super) fn bf16_matvec(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let rows = weight.dim(0)?;
    Ok(bf16_matvec_launch(x, weight, rows, false, 1.0)?.0)
}

/// The hyper-connection down projection for a few rows: `scale * x W^T`
/// split into `silu(first rank columns)` and the remaining inject columns.
pub(super) fn hc_down(
    x: &Tensor,
    weight: &Tensor,
    rank: usize,
    scale: f32,
) -> Result<(Tensor, Option<Tensor>)> {
    bf16_matvec_launch(x, weight, rank, true, scale)
}

/// [`hc_down`]'s epilogue over an already computed product `raw` `[tokens, rows]`.
pub(super) fn hc_down_post(
    raw: &Tensor,
    rank: usize,
    scale: f32,
) -> Result<(Tensor, Option<Tensor>)> {
    let device = device_of(raw)?;
    let raw = dense(raw, "HC down product")?;
    let (tokens, rows) = raw.dims2()?;
    if rank > rows {
        candle_core::bail!("Qwen4 HC rank exceeds the down projection")
    }
    let (rs, rl) = raw.storage_and_layout();
    let stream = device.cuda_stream();
    let (r_addr, _r_guard) = storage_addr(&rs, rl, &device, &stream)?;
    let mut out = output(&device, tokens * rank)?;
    let mut out2 = output(&device, tokens * (rows - rank))?;
    let f = funcs(&device)?;
    let elements = (tokens * rows) as i64;
    let (rows_i, rank_i) = (to_i32(rows, "HC rows")?, to_i32(rank, "HC rank")?);
    let mut builder = f.hc_down_post.builder();
    builder
        .arg(&r_addr)
        .arg(&mut out)
        .arg(&mut out2)
        .arg(&elements)
        .arg(&rows_i)
        .arg(&rank_i)
        .arg(&scale);
    // SAFETY: shapes were checked; inputs are held.
    unsafe { builder.launch(grid(tokens * rows, 256, 256)?) }.w()?;
    let first = wrap(&device, out, (tokens, rank));
    let second = (rows > rank).then(|| wrap(&device, out2, (tokens, rows - rank)));
    Ok((first, second))
}

/// The hyper-connection residual update and grouped RMS norm.
///
/// `res` is `[tokens, hc, hidden]`. With `update` (`block` `[tokens, hidden]`
/// or `[tokens, slots, hidden]`, and `inject` `[tokens, hc]`), each stream
/// first gains `(sum_slot block) * 2 * sigmoid(inject)`. Returns that sum when
/// `want_res`, and its RMS norm times `gamma` `[hc, hidden]` when `gamma` is given.
pub(super) fn hc_norm(
    res: &Tensor,
    update: Option<(&Tensor, &Tensor)>,
    gamma: Option<(&Tensor, f32)>,
    want_res: bool,
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    let device = device_of(res)?;
    let res = dense(res, "HC residual")?;
    let (tokens, hc, hidden) = res.dims3()?;
    let rows = tokens * hc;
    let (update, block_slots) = match update {
        Some((block, inject)) => {
            let block = dense(block, "HC block output")?;
            let inject = dense(inject, "HC inject")?;
            let slots = match block.dims() {
                [t, h] if *t == tokens && *h == hidden => 1usize,
                [t, s, h] if *t == tokens && *s > 0 && *h == hidden => *s,
                _ => candle_core::bail!("Qwen4 HC update geometry differs"),
            };
            if inject.elem_count() != rows {
                candle_core::bail!("Qwen4 HC inject geometry differs")
            }
            (Some((block, inject)), slots)
        }
        None => (None, 1usize),
    };
    let gamma = match gamma {
        Some((gamma, eps)) => {
            let gamma = dense(gamma, "HC norm weight")?;
            if gamma.elem_count() != hc * hidden {
                candle_core::bail!("Qwen4 HC norm weight geometry differs")
            }
            Some((gamma, eps))
        }
        None => None,
    };

    let stream = device.cuda_stream();
    let (rs, rl) = res.storage_and_layout();
    let (res_addr, _res_guard) = storage_addr(&rs, rl, &device, &stream)?;
    let null = 0u64;
    let bs_hold;
    let is_hold;
    let gs_hold;
    let mut _b_guard = None;
    let mut _i_guard = None;
    let mut _g_guard = None;
    let (block_address, inject_address) = match &update {
        Some((block, inject)) => {
            bs_hold = block.storage_and_layout();
            is_hold = inject.storage_and_layout();
            let (ba, bg) = storage_addr(&bs_hold.0, bs_hold.1, &device, &stream)?;
            let (ia, ig) = storage_addr(&is_hold.0, is_hold.1, &device, &stream)?;
            _b_guard = Some(bg);
            _i_guard = Some(ig);
            (ba, ia)
        }
        None => (null, null),
    };
    let gamma_address = match &gamma {
        Some((gamma, _)) => {
            gs_hold = gamma.storage_and_layout();
            let (ga, gg) = storage_addr(&gs_hold.0, gs_hold.1, &device, &stream)?;
            _g_guard = Some(gg);
            ga
        }
        None => null,
    };
    let eps = gamma.as_ref().map_or(0.0, |(_, eps)| *eps);
    let mut out_res = want_res
        .then(|| output(&device, rows * hidden))
        .transpose()?;
    let mut out_xn = gamma
        .is_some()
        .then(|| output(&device, rows * hidden))
        .transpose()?;
    if out_res.is_none() && out_xn.is_none() {
        candle_core::bail!("Qwen4 HC norm has no output")
    }
    let f = funcs(&device)?;
    let (rows_i, hc_i, hidden_i, slots_i) = (
        to_i32(rows, "HC rows")?,
        to_i32(hc, "HC streams")?,
        to_i32(hidden, "HC width")?,
        to_i32(block_slots, "HC block slots")?,
    );
    let threads = if hidden >= 1024 && hidden.is_multiple_of(4) {
        512
    } else {
        256
    };
    let mut builder = f.hc_norm.builder();
    builder
        .arg(&res_addr)
        .arg(&block_address)
        .arg(&inject_address)
        .arg(&gamma_address);
    match out_res.as_mut() {
        Some(out) => builder.arg(out),
        None => builder.arg(&null),
    };
    match out_xn.as_mut() {
        Some(out) => builder.arg(out),
        None => builder.arg(&null),
    };
    builder
        .arg(&rows_i)
        .arg(&hc_i)
        .arg(&hidden_i)
        .arg(&slots_i)
        .arg(&eps);
    // One block per (token, stream) row.
    // SAFETY: shapes were checked; inputs are held.
    unsafe { builder.launch(grid(rows, 1, threads)?) }.w()?;
    Ok((
        out_res.map(|out| wrap(&device, out, (tokens, hc, hidden))),
        out_xn.map(|out| wrap(&device, out, (tokens, hc, hidden))),
    ))
}

/// The hyper-connection up projection and gated stream mix for a few rows:
/// `mean_s xn[t, s] * sigmoid(lo[t] W^T)[s]` with BF16 `weight`
/// `[hc * hidden, rank]`. Returns `[tokens, hidden]`.
pub(super) fn hc_up_mix(lo: &Tensor, weight: &Tensor, xn: &Tensor) -> Result<Tensor> {
    let device = device_of(lo)?;
    let lo = dense(lo, "HC low-rank activation")?;
    let xn = dense(xn, "HC normed residual")?;
    let (tokens, rank) = lo.dims2()?;
    let (xn_tokens, hc, hidden) = xn.dims3()?;
    let rows = bf16_weight(weight, rank, "HC up weight")?;
    if xn_tokens != tokens || rows != hc * hidden {
        candle_core::bail!("Qwen4 HC up geometry differs")
    }
    let (ls, ll) = lo.storage_and_layout();
    let (ws, wl) = weight.storage_and_layout();
    let (xs, xl) = xn.storage_and_layout();
    let stream = device.cuda_stream();
    let (lo_addr, _lo_guard) = storage_addr(&ls, ll, &device, &stream)?;
    let (w_addr, _w_guard) = storage_addr(&ws, wl, &device, &stream)?;
    let (xn_addr, _xn_guard) = storage_addr(&xs, xl, &device, &stream)?;
    let mut out = output(&device, tokens * hidden)?;
    let f = funcs(&device)?;
    let (tokens_i, hc_i, hidden_i, rank_i) = (
        to_i32(tokens, "HC tokens")?,
        to_i32(hc, "HC streams")?,
        to_i32(hidden, "HC width")?,
        to_i32(rank, "HC rank")?,
    );
    if rank == 256 && (w_addr & 15) == 0 {
        let mut builder = f.hc_up_mix_256.builder();
        builder
            .arg(&lo_addr)
            .arg(&w_addr)
            .arg(&xn_addr)
            .arg(&mut out)
            .arg(&tokens_i)
            .arg(&hc_i)
            .arg(&hidden_i);
        let warps = tokens * hidden.div_ceil(2);
        // SAFETY: shapes and 16B weight alignment were checked; inputs are held.
        unsafe { builder.launch(grid(warps, 4, 128)?) }.w()?;
    } else {
        let mut builder = f.hc_up_mix.builder();
        builder
            .arg(&lo_addr)
            .arg(&w_addr)
            .arg(&xn_addr)
            .arg(&mut out)
            .arg(&tokens_i)
            .arg(&hc_i)
            .arg(&hidden_i)
            .arg(&rank_i);
        // SAFETY: shapes were checked; inputs are held.
        unsafe { builder.launch(grid(tokens * hidden, 8, 256)?) }.w()?;
    }
    Ok(wrap(&device, out, (tokens, hidden)))
}

/// `mean_s xn[t, s] * sigmoid(gate[t, s])` for `gate` `[tokens, hc * hidden]`.
pub(super) fn hc_gate_mix(gate: &Tensor, xn: &Tensor) -> Result<Tensor> {
    let device = device_of(gate)?;
    let gate = dense(gate, "HC gate")?;
    let xn = dense(xn, "HC normed residual")?;
    let (tokens, hc, hidden) = xn.dims3()?;
    if gate.elem_count() != tokens * hc * hidden {
        candle_core::bail!("Qwen4 HC gate geometry differs")
    }
    let (gs, gl) = gate.storage_and_layout();
    let (xs, xl) = xn.storage_and_layout();
    let stream = device.cuda_stream();
    let (g_addr, _g_guard) = storage_addr(&gs, gl, &device, &stream)?;
    let (x_addr, _x_guard) = storage_addr(&xs, xl, &device, &stream)?;
    let mut out = output(&device, tokens * hidden)?;
    let f = funcs(&device)?;
    let elements = (tokens * hidden) as i64;
    let (hc_i, hidden_i) = (to_i32(hc, "HC streams")?, to_i32(hidden, "HC width")?);
    let mut builder = f.hc_gate_mix.builder();
    builder
        .arg(&g_addr)
        .arg(&x_addr)
        .arg(&mut out)
        .arg(&elements)
        .arg(&hc_i)
        .arg(&hidden_i);
    // SAFETY: shapes were checked; inputs are held.
    unsafe { builder.launch(grid(tokens * hidden, 256, 256)?) }.w()?;
    Ok(wrap(&device, out, (tokens, hidden)))
}

/// Softmax top-k routing over the first `experts` columns of `logits`
/// `[tokens, columns]`: U32 ids `[tokens, top_k]` (highest probability first,
/// ties to the lower expert) and their probabilities normalized to sum to one.
pub(super) fn route_topk(
    logits: &Tensor,
    experts: usize,
    top_k: usize,
    floor: f32,
) -> Result<(Tensor, Tensor)> {
    let device = device_of(logits)?;
    let logits = dense(logits, "router logits")?;
    let (tokens, columns) = logits.dims2()?;
    if experts == 0
        || experts > columns
        || experts > ROUTE_MAX_EXPERTS
        || top_k == 0
        || top_k > experts
        || top_k > ROUTE_MAX_TOP_K
    {
        candle_core::bail!("Qwen4 route geometry is outside the kernel's range")
    }
    let (ls, ll) = logits.storage_and_layout();
    let stream = device.cuda_stream();
    let (l_addr, _l_guard) = storage_addr(&ls, ll, &device, &stream)?;
    let routes = tokens * top_k;
    // SAFETY: the kernel writes every id and weight of every token.
    let mut ids = unsafe { device.alloc::<u32>(routes.max(1))? };
    let mut weights = output(&device, routes)?;
    let f = funcs(&device)?;
    let stride = columns as i64;
    let (tokens_i, experts_i, top_k_i) = (
        to_i32(tokens, "route tokens")?,
        to_i32(experts, "route experts")?,
        to_i32(top_k, "route top-k")?,
    );
    let mut builder = f.route_topk.builder();
    builder
        .arg(&l_addr)
        .arg(&stride)
        .arg(&mut ids)
        .arg(&mut weights)
        .arg(&tokens_i)
        .arg(&experts_i)
        .arg(&top_k_i)
        .arg(&floor);
    // One block per token, one thread per expert.
    // SAFETY: shapes were checked; inputs are held.
    unsafe { builder.launch(grid(tokens, 1, 256)?) }.w()?;
    let ids = Tensor::from((
        Storage::Cuda(CudaStorage::wrap_cuda_slice(ids, device.clone())),
        Shape::from((tokens, top_k)),
    ));
    Ok((ids, wrap(&device, weights, (tokens, top_k))))
}

/// SwiGLU activations of routed experts (and optional shared expert in the same launch).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn moe_gate_up_with_shared(
    x: &Tensor,
    ids: Option<&Tensor>,
    gate: &QTensor,
    up: &QTensor,
    shared: Option<(&QTensor, &QTensor)>,
    ffn: usize,
) -> Result<(Tensor, Option<Tensor>)> {
    let device = device_of(x)?;
    let (tokens, hidden) = x.dims2()?;
    let stride = row_stride(x, "expert input")? as i64;
    let top_k = match ids {
        Some(ids) => {
            expect(ids, DType::U32, "expert ids")?;
            let (id_tokens, top_k) = ids.dims2()?;
            if id_tokens != tokens || !ids.is_contiguous() {
                candle_core::bail!("Qwen4 expert id geometry differs")
            }
            top_k
        }
        None => 1,
    };
    if gate.dtype() != up.dtype() || gate.shape() != up.shape() {
        candle_core::bail!("Qwen4 expert gate and up banks differ")
    }
    let bank_rows = gate.shape().elem_count() / hidden;
    if !bank_rows.is_multiple_of(ffn) || (ids.is_none() && bank_rows != ffn) {
        candle_core::bail!("Qwen4 expert bank geometry differs")
    }
    let quant = quant_rows(gate, bank_rows, hidden, "expert gate bank")?;
    quant_rows(up, bank_rows, hidden, "expert up bank")?;

    let shared_quant = match shared {
        Some((sg, su)) => {
            if sg.dtype() != su.dtype() || sg.shape() != su.shape() {
                candle_core::bail!("Qwen4 shared expert gate and up differ")
            }
            let sq = quant_rows(sg, ffn, hidden, "shared expert gate")?;
            quant_rows(su, ffn, hidden, "shared expert up")?;
            Some((sg, su, sq))
        }
        None => None,
    };

    let stream = device.cuda_stream();
    let (xs, xl) = x.storage_and_layout();
    let (x_addr, _x_guard) = storage_addr(&xs, xl, &device, &stream)?;
    let null = 0u64;
    let ids_hold;
    let mut _ids_guard = None;
    let ids_address = match ids {
        Some(ids) => {
            ids_hold = ids.storage_and_layout();
            let (ia, ig) = storage_addr(&ids_hold.0, ids_hold.1, &device, &stream)?;
            _ids_guard = Some(ig);
            ia
        }
        None => null,
    };
    let (gate_ptr, _gate_guard) = gate.device_ptr_with_guard(&stream)?;
    let (up_ptr, _up_guard) = up.device_ptr_with_guard(&stream)?;
    let (gate_ptr, up_ptr) = (gate_ptr as u64, up_ptr as u64);

    let mut _sh_g_guard = None;
    let mut _sh_u_guard = None;
    let (sh_g_ptr, sh_u_ptr, sh_fmt, sh_rb) = match &shared_quant {
        Some((sg, su, sq)) => {
            let (gp, gg) = sg.device_ptr_with_guard(&stream)?;
            let (up_p, ug) = su.device_ptr_with_guard(&stream)?;
            _sh_g_guard = Some(gg);
            _sh_u_guard = Some(ug);
            (gp as u64, up_p as u64, sq.fmt, sq.row_bytes)
        }
        None => (null, null, 0i32, 0i64),
    };

    let outputs = tokens * top_k * ffn;
    let mut out = output(&device, outputs)?;
    let mut sh_out = shared_quant
        .is_some()
        .then(|| output(&device, tokens * ffn))
        .transpose()?;
    let f = funcs(&device)?;
    let (tokens_i, top_k_i, ffn_i, hidden_i) = (
        to_i32(tokens, "expert tokens")?,
        to_i32(top_k, "expert routes")?,
        to_i32(ffn, "expert width")?,
        to_i32(hidden, "expert input width")?,
    );
    let slots = top_k + usize::from(sh_out.is_some());
    let blocks = tokens * slots * ffn.div_ceil(2);
    let mut builder = f.moe_gate_up.builder();
    builder
        .arg(&x_addr)
        .arg(&stride)
        .arg(&ids_address)
        .arg(&gate_ptr)
        .arg(&up_ptr)
        .arg(&mut out)
        .arg(&sh_g_ptr)
        .arg(&sh_u_ptr);
    match sh_out.as_mut() {
        Some(sh) => builder.arg(sh),
        None => builder.arg(&null),
    };
    builder
        .arg(&sh_fmt)
        .arg(&sh_rb)
        .arg(&tokens_i)
        .arg(&top_k_i)
        .arg(&ffn_i)
        .arg(&hidden_i)
        .arg(&quant.fmt)
        .arg(&quant.row_bytes);
    // SAFETY: shapes and byte lengths were checked; inputs are held.
    unsafe { builder.launch(grid(blocks, 1, 128)?) }.w()?;
    Ok((
        wrap(&device, out, (tokens * top_k, ffn)),
        sh_out.map(|sh| wrap(&device, sh, (tokens, ffn))),
    ))
}

/// SwiGLU activations of routed experts: `silu(gate_e x) * (up_e x)` for the
/// expert of each route, or of the single expert of a dense `[ffn, hidden]`
/// pair when `ids` is `None`. `x` is `[tokens, hidden]`; returns
/// `[tokens * top_k, ffn]`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn moe_gate_up(
    x: &Tensor,
    ids: Option<&Tensor>,
    gate: &QTensor,
    up: &QTensor,
    ffn: usize,
) -> Result<Tensor> {
    Ok(moe_gate_up_with_shared(x, ids, gate, up, None, ffn)?.0)
}

/// The shared expert's part of [`moe_down_mix`].
pub(super) struct SharedDown<'a> {
    /// `[tokens, ffn]` SwiGLU activations of the shared expert.
    pub act: &'a Tensor,
    /// `[hidden, ffn]` quantized down projection.
    pub down: &'a QTensor,
    /// F32 rows whose column `logit_column` is the shared gate logit.
    pub logits: &'a Tensor,
    pub logit_column: usize,
}

/// Parallel expert down projections returning unreduced `[tokens, slots, hidden]`
/// partials (`slots = top_k + usize::from(shared.is_some())`), ready to be
/// reduced directly inside [`hc_norm`] with zero extra launches.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn moe_down_slots(
    act: &Tensor,
    ids: &Tensor,
    weights: &Tensor,
    down: &QTensor,
    hidden: usize,
    shared: Option<SharedDown<'_>>,
) -> Result<Tensor> {
    let device = device_of(act)?;
    let act = dense(act, "expert activations")?;
    let weights = dense(weights, "route weights")?;
    expect(ids, DType::U32, "expert ids")?;
    let (tokens, top_k) = ids.dims2()?;
    let (routes, ffn) = act.dims2()?;
    if routes != tokens * top_k || weights.elem_count() != routes || !ids.is_contiguous() {
        candle_core::bail!("Qwen4 expert down geometry differs")
    }
    let bank_rows = down.shape().elem_count() / ffn;
    if !bank_rows.is_multiple_of(hidden) || ffn > 512 {
        candle_core::bail!("Qwen4 expert down bank geometry differs")
    }
    let quant = quant_rows(down, bank_rows, ffn, "expert down bank")?;
    let shared = match shared {
        Some(shared) => {
            let shared_act = dense(shared.act, "shared expert activations")?;
            if shared_act.dims() != [tokens, ffn] {
                candle_core::bail!("Qwen4 shared expert geometry differs")
            }
            let shared_quant = quant_rows(shared.down, hidden, ffn, "shared expert down")?;
            let logits = dense(shared.logits, "shared gate logits")?;
            let (logit_tokens, columns) = logits.dims2()?;
            if logit_tokens != tokens || shared.logit_column >= columns {
                candle_core::bail!("Qwen4 shared gate geometry differs")
            }
            Some((
                shared_act,
                shared.down,
                shared_quant,
                logits,
                shared.logit_column,
                columns,
            ))
        }
        None => None,
    };

    let stream = device.cuda_stream();
    let (as_h, al_h) = act.storage_and_layout();
    let (is_h, il_h) = ids.storage_and_layout();
    let (ws_h, wl_h) = weights.storage_and_layout();
    let (act_addr, _act_g) = storage_addr(&as_h, al_h, &device, &stream)?;
    let (ids_addr, _ids_g) = storage_addr(&is_h, il_h, &device, &stream)?;
    let (w_addr, _w_g) = storage_addr(&ws_h, wl_h, &device, &stream)?;
    let (down_ptr, _down_guard) = down.device_ptr_with_guard(&stream)?;
    let down_ptr = down_ptr as u64;
    let null = 0u64;
    let sh_act_hold;
    let sh_log_hold;
    let mut _sh_down_guard = None;
    let mut _sh_act_g = None;
    let mut _sh_log_g = None;
    let (sh_act, sh_down, sh_fmt, sh_row_bytes, sh_logit, sh_stride) = match &shared {
        Some((sa, shared_down, shared_quant, sl, column, columns)) => {
            sh_act_hold = sa.storage_and_layout();
            sh_log_hold = sl.storage_and_layout();
            let (saa, sag) = storage_addr(&sh_act_hold.0, sh_act_hold.1, &device, &stream)?;
            let (sla, slg) = storage_addr(&sh_log_hold.0, sh_log_hold.1, &device, &stream)?;
            let (pointer, guard) = shared_down.device_ptr_with_guard(&stream)?;
            _sh_act_g = Some(sag);
            _sh_log_g = Some(slg);
            _sh_down_guard = Some(guard);
            (
                saa,
                pointer as u64,
                shared_quant.fmt,
                shared_quant.row_bytes,
                sla + (*column * std::mem::size_of::<f32>()) as u64,
                *columns as i64,
            )
        }
        None => (null, null, 0i32, 0i64, null, 0i64),
    };
    let slots = top_k + usize::from(shared.is_some());
    let mut partials = output(&device, tokens * slots * hidden)?;
    let f = funcs(&device)?;
    let (tokens_i, top_k_i, ffn_i, hidden_i) = (
        to_i32(tokens, "expert tokens")?,
        to_i32(top_k, "expert routes")?,
        to_i32(ffn, "expert width")?,
        to_i32(hidden, "expert output width")?,
    );
    let warps = tokens * slots * hidden.div_ceil(4);
    let mut builder = f.moe_down_slots.builder();
    builder
        .arg(&act_addr)
        .arg(&ids_addr)
        .arg(&w_addr)
        .arg(&down_ptr)
        .arg(&quant.fmt)
        .arg(&quant.row_bytes)
        .arg(&sh_act)
        .arg(&sh_down)
        .arg(&sh_fmt)
        .arg(&sh_row_bytes)
        .arg(&sh_logit)
        .arg(&sh_stride)
        .arg(&mut partials)
        .arg(&tokens_i)
        .arg(&top_k_i)
        .arg(&ffn_i)
        .arg(&hidden_i);
    // 4 warps/CTA -> `1,152 = 9 * 128` CTAs on Qwen4-35B (exact 9 CTAs/SM, zero tail wave!).
    // SAFETY: shapes and byte lengths were checked; inputs are held.
    unsafe { builder.launch(grid(warps, 4, 128)?) }.w()?;
    Ok(wrap(&device, partials, (tokens, slots, hidden)))
}

/// The routed down projections, their weighted sum, and the gated shared
/// expert: `sum_k w[t, k] * down_e(t,k) act[t, k] + sigmoid(logit[t]) * down_s act_s[t]`.
/// `act` is `[tokens * top_k, ffn]`, `down` `[experts, hidden, ffn]`; returns
/// `[tokens, hidden]`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn moe_down_mix(
    act: &Tensor,
    ids: &Tensor,
    weights: &Tensor,
    down: &QTensor,
    hidden: usize,
    shared: Option<SharedDown<'_>>,
) -> Result<Tensor> {
    let partials = moe_down_slots(act, ids, weights, down, hidden, shared)?;
    let device = device_of(&partials)?;
    let (tokens, slots, hidden) = partials.dims3()?;
    if slots == 1 {
        return partials.reshape((tokens, hidden));
    }
    let (ps, pl) = partials.storage_and_layout();
    let stream = device.cuda_stream();
    let (p_addr, _p_guard) = storage_addr(&ps, pl, &device, &stream)?;
    let mut out = output(&device, tokens * hidden)?;
    let f = funcs(&device)?;
    let (tokens_i, slots_i, hidden_i) = (
        to_i32(tokens, "reduce tokens")?,
        to_i32(slots, "reduce slots")?,
        to_i32(hidden, "reduce width")?,
    );
    let elems = if hidden.is_multiple_of(4) {
        tokens * (hidden / 4)
    } else {
        tokens * hidden
    };
    let mut builder = f.moe_down_reduce.builder();
    builder
        .arg(&p_addr)
        .arg(&mut out)
        .arg(&tokens_i)
        .arg(&slots_i)
        .arg(&hidden_i);
    // SAFETY: shapes were checked; inputs are held.
    unsafe { builder.launch(grid(elems, 256, 256)?) }.w()?;
    Ok(wrap(&device, out, (tokens, hidden)))
}

/// Cycle-1 fused routed + optional shared expert SwiGLU activations.
#[inline]
pub(super) fn moe_gate_up_with_shared_dp4a(
    x: &Tensor,
    ids: Option<&Tensor>,
    gate: &QTensor,
    up: &QTensor,
    shared: Option<(&QTensor, &QTensor)>,
    ffn: usize,
) -> Result<(Tensor, Option<Tensor>)> {
    moe_gate_up_with_shared(x, ids, gate, up, shared, ffn)
}

/// Cycle-1 2-warp K-parallel expert down projections returning `[tokens, slots, hidden]`.
#[inline]
pub(super) fn moe_down_slots_dp4a(
    act: &Tensor,
    ids: &Tensor,
    weights: &Tensor,
    down: &QTensor,
    hidden: usize,
    shared: Option<SharedDown<'_>>,
) -> Result<Tensor> {
    moe_down_slots(act, ids, weights, down, hidden, shared)
}

/// Fused `__dp4a` expert down projections + slot reduction into `[tokens, hidden]`.
pub(super) fn moe_down_mix_dp4a(
    act: &Tensor,
    ids: &Tensor,
    weights: &Tensor,
    down: &QTensor,
    hidden: usize,
    shared: Option<SharedDown<'_>>,
) -> Result<Tensor> {
    let partials = moe_down_slots_dp4a(act, ids, weights, down, hidden, shared)?;
    let device = device_of(&partials)?;
    let (tokens, slots, hidden) = partials.dims3()?;
    if slots == 1 {
        return partials.reshape((tokens, hidden));
    }
    let (ps, pl) = partials.storage_and_layout();
    let stream = device.cuda_stream();
    let (p_addr, _p_guard) = storage_addr(&ps, pl, &device, &stream)?;
    let mut out = output(&device, tokens * hidden)?;
    let f = funcs(&device)?;
    let (tokens_i, slots_i, hidden_i) = (
        to_i32(tokens, "reduce tokens")?,
        to_i32(slots, "reduce slots")?,
        to_i32(hidden, "reduce width")?,
    );
    let elems = if hidden.is_multiple_of(4) {
        tokens * (hidden / 4)
    } else {
        tokens * hidden
    };
    let mut builder = f.moe_down_reduce.builder();
    builder
        .arg(&p_addr)
        .arg(&mut out)
        .arg(&tokens_i)
        .arg(&slots_i)
        .arg(&hidden_i);
    // SAFETY: shapes were checked; inputs are held.
    unsafe { builder.launch(grid(elems, 256, 256)?) }.w()?;
    Ok(wrap(&device, out, (tokens, hidden)))
}

/// DeltaNet output gating: `rms_norm(y) * norm * sigmoid(z)` per head.
/// `y` is `[tokens, heads, dim]`, `z` `[tokens, heads * dim]` rows (possibly
/// slices of wider rows) and `norm` `[dim]`. Returns `[tokens, heads * dim]`.
pub(super) fn dn_gate(y: &Tensor, z: &Tensor, norm: &Tensor, eps: f32) -> Result<Tensor> {
    let device = device_of(y)?;
    let y = dense(y, "DeltaNet output")?;
    let norm = dense(norm, "DeltaNet norm weight")?;
    let (tokens, heads, dim) = y.dims3()?;
    let (z_tokens, z_width) = z.dims2()?;
    if z_tokens != tokens || z_width != heads * dim || norm.elem_count() != dim {
        candle_core::bail!("Qwen4 DeltaNet gate geometry differs")
    }
    let z_stride = row_stride(z, "DeltaNet gate")? as i64;
    let (ys, yl) = y.storage_and_layout();
    let (zs, zl) = z.storage_and_layout();
    let (ns, nl) = norm.storage_and_layout();
    let stream = device.cuda_stream();
    let (y_addr, _yg) = storage_addr(&ys, yl, &device, &stream)?;
    let (z_addr, _zg) = storage_addr(&zs, zl, &device, &stream)?;
    let (n_addr, _ng) = storage_addr(&ns, nl, &device, &stream)?;
    let mut out = output(&device, tokens * heads * dim)?;
    let f = funcs(&device)?;
    let (tokens_i, heads_i, dim_i) = (
        to_i32(tokens, "DeltaNet tokens")?,
        to_i32(heads, "DeltaNet heads")?,
        to_i32(dim, "DeltaNet width")?,
    );
    let mut builder = f.dn_gate.builder();
    builder
        .arg(&y_addr)
        .arg(&z_addr)
        .arg(&z_stride)
        .arg(&n_addr)
        .arg(&mut out)
        .arg(&tokens_i)
        .arg(&heads_i)
        .arg(&dim_i)
        .arg(&eps);
    // SAFETY: shapes were checked; inputs are held.
    unsafe { builder.launch(grid(tokens * heads, 8, 256)?) }.w()?;
    Ok(wrap(&device, out, (tokens, heads * dim)))
}

/// Per-head RMS norm and partial split-half RoPE.
///
/// Head `h` of token `t` is `src[t, h * head_stride ..][..dim]` (`src` is
/// `[tokens, width]` F32 rows). `cos`/`sin` are `[tokens, half]` with
/// `2 * half <= dim`. Returns `[1, heads, tokens, dim]`.
#[allow(clippy::too_many_arguments)]
pub(super) fn norm_rope(
    src: &Tensor,
    heads: usize,
    head_stride: usize,
    dim: usize,
    gamma: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    let device = device_of(src)?;
    let gamma = dense(gamma, "attention norm weight")?;
    let cos = dense(cos, "RoPE cosines")?;
    let sin = dense(sin, "RoPE sines")?;
    let (tokens, width) = src.dims2()?;
    let (cos_tokens, half) = cos.dims2()?;
    if heads == 0
        || head_stride < dim
        || (heads - 1) * head_stride + dim > width
        || gamma.elem_count() != dim
        || cos_tokens != tokens
        || sin.dims() != cos.dims()
        || 2 * half > dim
    {
        candle_core::bail!("Qwen4 norm and RoPE geometry differs")
    }
    let stride = row_stride(src, "attention projection")? as i64;
    let (ss, sl) = src.storage_and_layout();
    let (gs, gl) = gamma.storage_and_layout();
    let (cs, cl) = cos.storage_and_layout();
    let (sns, snl) = sin.storage_and_layout();
    let stream = device.cuda_stream();
    let (s_addr, _sg) = storage_addr(&ss, sl, &device, &stream)?;
    let (g_addr, _gg) = storage_addr(&gs, gl, &device, &stream)?;
    let (c_addr, _cg) = storage_addr(&cs, cl, &device, &stream)?;
    let (sn_addr, _sng) = storage_addr(&sns, snl, &device, &stream)?;
    let mut out = output(&device, tokens * heads * dim)?;
    let f = funcs(&device)?;
    let (tokens_i, heads_i, head_stride_i, dim_i, half_i) = (
        to_i32(tokens, "attention tokens")?,
        to_i32(heads, "attention heads")?,
        to_i32(head_stride, "attention head stride")?,
        to_i32(dim, "attention width")?,
        to_i32(half, "RoPE width")?,
    );
    let mut builder = f.norm_rope.builder();
    builder
        .arg(&s_addr)
        .arg(&stride)
        .arg(&head_stride_i)
        .arg(&g_addr)
        .arg(&c_addr)
        .arg(&sn_addr)
        .arg(&mut out)
        .arg(&tokens_i)
        .arg(&heads_i)
        .arg(&dim_i)
        .arg(&half_i)
        .arg(&eps);
    // SAFETY: shapes were checked; inputs are held.
    unsafe { builder.launch(grid(tokens * heads, 8, 256)?) }.w()?;
    Ok(wrap(&device, out, (1, heads, tokens, dim)))
}

/// Attention output gating and layout: `attn` `[1, heads, tokens, dim]` (F32
/// or F16) times `sigmoid` of the gate stored in `gate_rows` `[tokens, width]`
/// at `head * gate_head_stride + gate_offset`. Returns `[tokens, heads * dim]`.
pub(super) fn attn_gate(
    attn: &Tensor,
    gate_rows: &Tensor,
    gate_head_stride: usize,
    gate_offset: usize,
) -> Result<Tensor> {
    let device = device_of(attn)?;
    let attn = if attn.is_contiguous() {
        attn.clone()
    } else {
        attn.contiguous()?
    };
    let (batch, heads, tokens, dim) = attn.dims4()?;
    let attn_half = match attn.dtype() {
        DType::F32 => 0i32,
        DType::F16 => 1i32,
        dtype => candle_core::bail!("Qwen4 attention output must be f32 or f16, got {dtype:?}"),
    };
    let (gate_tokens, width) = gate_rows.dims2()?;
    if batch != 1
        || gate_tokens != tokens
        || (heads - 1) * gate_head_stride + gate_offset + dim > width
    {
        candle_core::bail!("Qwen4 attention gate geometry differs")
    }
    let gate_stride = row_stride(gate_rows, "attention gate")? as i64;
    let (as_h, al_h) = attn.storage_and_layout();
    let (gs_h, gl_h) = gate_rows.storage_and_layout();
    let stream = device.cuda_stream();
    let (a_addr, _ag) = storage_addr(&as_h, al_h, &device, &stream)?;
    let (g_addr, _gg) = storage_addr(&gs_h, gl_h, &device, &stream)?;
    let elements = tokens * heads * dim;
    let mut out = output(&device, elements)?;
    let f = funcs(&device)?;
    let elements_i = elements as i64;
    let (tokens_i, heads_i, dim_i, head_stride_i, offset_i) = (
        to_i32(tokens, "attention tokens")?,
        to_i32(heads, "attention heads")?,
        to_i32(dim, "attention width")?,
        to_i32(gate_head_stride, "attention gate stride")?,
        to_i32(gate_offset, "attention gate offset")?,
    );
    let mut builder = f.attn_gate.builder();
    builder
        .arg(&a_addr)
        .arg(&attn_half)
        .arg(&g_addr)
        .arg(&gate_stride)
        .arg(&head_stride_i)
        .arg(&offset_i)
        .arg(&mut out)
        .arg(&elements_i)
        .arg(&tokens_i)
        .arg(&heads_i)
        .arg(&dim_i);
    // SAFETY: shapes were checked; inputs are held.
    unsafe { builder.launch(grid(elements, 256, 256)?) }.w()?;
    Ok(wrap(&device, out, (tokens, heads * dim)))
}

/// Whether [`qsa_sparse`] covers this attention geometry.
pub(super) fn supports_qsa_sparse(
    heads: usize,
    kv_heads: usize,
    dim: usize,
    top_k: usize,
    kpool: usize,
) -> bool {
    kv_heads > 0
        && heads.is_multiple_of(kv_heads)
        && (heads / kv_heads).is_multiple_of(SPARSE_HEADS)
        && dim <= 256
        && kpool > 0
        && top_k >= kpool
        && (top_k / kpool) * kpool + kpool - 1 <= SPARSE_MAX_KEYS
}

/// Sparse QSA attention for queries past the dense budget, without leaving
/// the device.
#[allow(clippy::too_many_arguments)]
pub(super) fn qsa_sparse(
    q: &Tensor,
    scores: &Tensor,
    k: &Tensor,
    v: &Tensor,
    kv_start: usize,
    first_rank: usize,
    kpool: usize,
    n_top: usize,
    scale: f32,
) -> Result<Tensor> {
    let device = device_of(q)?;
    let q = dense(q, "sparse attention queries")?;
    let scores = dense(scores, "pool scores")?;
    let (batch, heads, queries, dim) = q.dims4()?;
    let (score_queries, pools) = scores.dims2()?;
    let (k_batch, kv_heads, capacity, k_dim) = k.dims4()?;
    if batch != 1
        || k_batch != 1
        || k.dims() != v.dims()
        || k_dim != dim
        || k.dtype() != DType::F16
        || v.dtype() != DType::F16
        || !k.is_contiguous()
        || !v.is_contiguous()
        || score_queries != queries
        || !supports_qsa_sparse(heads, kv_heads, dim, n_top * kpool, kpool)
    {
        candle_core::bail!("Qwen4 sparse attention geometry differs")
    }
    let last_rank = first_rank + queries - 1;
    if (first_rank + 1) / kpool <= n_top
        || (last_rank + 1) / kpool > pools
        || kv_start + last_rank >= capacity
    {
        candle_core::bail!("Qwen4 sparse attention ranks are outside the cache")
    }
    let (qs, ql) = q.storage_and_layout();
    let (scs, scl) = scores.storage_and_layout();
    let (ks, kl) = k.storage_and_layout();
    let (vs, vl) = v.storage_and_layout();
    let stream = device.cuda_stream();
    let (q_addr, _qg) = storage_addr(&qs, ql, &device, &stream)?;
    let (sc_addr, _scg) = storage_addr(&scs, scl, &device, &stream)?;
    let (k_addr, _kg) = storage_addr(&ks, kl, &device, &stream)?;
    let (v_addr, _vg) = storage_addr(&vs, vl, &device, &stream)?;
    // SAFETY: the selection kernel writes all n_top ids of every query.
    let mut selected = unsafe { device.alloc::<u32>((queries * n_top).max(1))? };
    let f = funcs(&device)?;
    let (queries_i, heads_i, kv_heads_i, dim_i, n_top_i, kpool_i) = (
        to_i32(queries, "sparse queries")?,
        to_i32(heads, "sparse heads")?,
        to_i32(kv_heads, "sparse KV heads")?,
        to_i32(dim, "sparse width")?,
        to_i32(n_top, "sparse pools")?,
        to_i32(kpool, "sparse pool size")?,
    );
    let (score_stride, first_rank_i, capacity_i, kv_start_i) = (
        pools as i64,
        first_rank as i64,
        capacity as i64,
        kv_start as i64,
    );
    {
        let mut builder = f.qsa_select.builder();
        builder
            .arg(&sc_addr)
            .arg(&score_stride)
            .arg(&mut selected)
            .arg(&queries_i)
            .arg(&n_top_i)
            .arg(&kpool_i)
            .arg(&first_rank_i);
        // SAFETY: shapes and ranks were checked; inputs are held.
        unsafe { builder.launch(grid(queries, 1, 256)?) }.w()?;
    }
    let mut out = output(&device, heads * queries * dim)?;
    if queries <= MATVEC_MAX_ROWS {
        let groups = queries * kv_heads * (heads / kv_heads / SPARSE_HEADS);
        let max_keys = n_top * kpool + kpool - 1;
        let slices = max_keys.div_ceil(SPARSE_PART_KEYS);
        let blocks = groups * slices;
        let mut parts = output(&device, blocks * SPARSE_HEADS * (2 + dim))?;
        let slices_i = to_i32(slices, "sparse slices")?;
        {
            let mut builder = f.qsa_sparse_part.builder();
            builder
                .arg(&q_addr)
                .arg(&k_addr)
                .arg(&v_addr)
                .arg(&selected)
                .arg(&mut parts)
                .arg(&queries_i)
                .arg(&heads_i)
                .arg(&kv_heads_i)
                .arg(&capacity_i)
                .arg(&dim_i)
                .arg(&n_top_i)
                .arg(&kpool_i)
                .arg(&kv_start_i)
                .arg(&first_rank_i)
                .arg(&scale)
                .arg(&slices_i);
            // SAFETY: shapes and ranks were checked; inputs are held.
            unsafe { builder.launch(grid(blocks, 1, 256)?) }.w()?;
        }
        let mut builder = f.qsa_sparse_combine.builder();
        builder
            .arg(&parts)
            .arg(&mut out)
            .arg(&queries_i)
            .arg(&heads_i)
            .arg(&kv_heads_i)
            .arg(&dim_i)
            .arg(&slices_i);
        // SAFETY: the partial buffer was sized for these blocks.
        unsafe { builder.launch(grid(queries * heads, 1, 256)?) }.w()?;
    } else {
        let mut builder = f.qsa_sparse_attn.builder();
        builder
            .arg(&q_addr)
            .arg(&k_addr)
            .arg(&v_addr)
            .arg(&selected)
            .arg(&mut out)
            .arg(&queries_i)
            .arg(&heads_i)
            .arg(&kv_heads_i)
            .arg(&capacity_i)
            .arg(&dim_i)
            .arg(&n_top_i)
            .arg(&kpool_i)
            .arg(&kv_start_i)
            .arg(&first_rank_i)
            .arg(&scale);
        let blocks = queries * kv_heads * (heads / kv_heads / SPARSE_HEADS);
        // SAFETY: shapes and ranks were checked; inputs are held.
        unsafe { builder.launch(grid(blocks, 1, 256)?) }.w()?;
    }
    Ok(wrap(&device, out, (1, heads, queries, dim)))
}

/// Indexer pool scores for a few queries: `scale * sum_h relu(q_idx[h] .
/// pooled)`. `q_idx` is `[heads, queries, dim]` F32 and `pooled`
/// `[pools, dim]` F16. Returns `[queries, pools]` F32.
pub(super) fn qsa_scores(q_idx: &Tensor, pooled: &Tensor, scale: f32) -> Result<Tensor> {
    let device = device_of(q_idx)?;
    let q_idx = dense(q_idx, "indexer queries")?;
    expect(pooled, DType::F16, "pooled indexer keys")?;
    let pooled = if pooled.is_contiguous() {
        pooled.clone()
    } else {
        pooled.contiguous()?
    };
    let (heads, queries, dim) = q_idx.dims3()?;
    let (pools, pooled_dim) = pooled.dims2()?;
    if pooled_dim != dim || pools == 0 {
        candle_core::bail!("Qwen4 indexer score geometry differs")
    }
    let (qs, ql) = q_idx.storage_and_layout();
    let (ps, pl) = pooled.storage_and_layout();
    let stream = device.cuda_stream();
    let (q_addr, _qg) = storage_addr(&qs, ql, &device, &stream)?;
    let (p_addr, _pg) = storage_addr(&ps, pl, &device, &stream)?;
    let mut out = output(&device, queries * pools)?;
    let f = funcs(&device)?;
    let (queries_i, heads_i, pools_i, dim_i) = (
        to_i32(queries, "indexer queries")?,
        to_i32(heads, "indexer heads")?,
        to_i32(pools, "indexer pools")?,
        to_i32(dim, "indexer width")?,
    );
    let threads = if dim.is_multiple_of(8) && (p_addr & 15) == 0 {
        queries * pools * 8
    } else {
        queries * pools
    };
    let mut builder = f.qsa_scores.builder();
    builder
        .arg(&q_addr)
        .arg(&p_addr)
        .arg(&mut out)
        .arg(&queries_i)
        .arg(&heads_i)
        .arg(&pools_i)
        .arg(&dim_i)
        .arg(&scale);
    // SAFETY: shapes were checked; inputs are held.
    unsafe { builder.launch(grid(threads, 256, 256)?) }.w()?;
    Ok(wrap(&device, out, (queries, pools)))
}

/// Single-token DeltaNet scan + output gate (`head_dim = 128`, `conv_kernel = 4`).
/// Reads `in_conv`/`in_rec` and writes `out_conv`/`out_rec` (which may alias `in_*`
/// when owned exclusively, or point to recycled double buffers during graph decode).
#[allow(clippy::too_many_arguments)]
pub(super) fn dn_decode_step(
    qkv: &Tensor,
    z: &Tensor,
    in_conv: &Tensor,
    out_conv: &Tensor,
    in_rec: &Tensor,
    out_rec: &Tensor,
    conv_w: &Tensor,
    alpha_raw: &Tensor,
    beta_raw: &Tensor,
    a_log: &Tensor,
    dt_bias: &Tensor,
    ssm_norm: &Tensor,
    n_k_heads: usize,
    n_v_heads: usize,
    eps: f32,
) -> Result<Tensor> {
    let device = device_of(qkv)?;
    let conv_dim = (2 * n_k_heads + n_v_heads) * 128;
    let value_dim = n_v_heads * 128;
    if n_k_heads == 0
        || n_v_heads == 0
        || !n_v_heads.is_multiple_of(n_k_heads)
        || qkv.dims() != [1, conv_dim]
        || z.dims() != [1, value_dim]
        || in_conv.dims() != [conv_dim, 4]
        || out_conv.dims() != [conv_dim, 4]
        || in_rec.dims() != [n_v_heads, 128, 128]
        || out_rec.dims() != [n_v_heads, 128, 128]
        || conv_w.dims() != [conv_dim, 4]
        || alpha_raw.elem_count() != n_v_heads
        || beta_raw.elem_count() != n_v_heads
        || a_log.elem_count() != n_v_heads
        || dt_bias.elem_count() != n_v_heads
        || ssm_norm.elem_count() != 128
        || !qkv.is_contiguous()
        || !in_conv.is_contiguous()
        || !out_conv.is_contiguous()
        || !in_rec.is_contiguous()
        || !out_rec.is_contiguous()
        || !conv_w.is_contiguous()
        || !alpha_raw.is_contiguous()
        || !beta_raw.is_contiguous()
        || !a_log.is_contiguous()
        || !dt_bias.is_contiguous()
        || !ssm_norm.is_contiguous()
    {
        candle_core::bail!("Qwen4 single-token DeltaNet decode geometry differs")
    }
    for (t, what) in [
        (qkv, "qkv"),
        (z, "z"),
        (in_conv, "in_conv"),
        (out_conv, "out_conv"),
        (in_rec, "in_rec"),
        (out_rec, "out_rec"),
        (conv_w, "conv_w"),
        (alpha_raw, "alpha"),
        (beta_raw, "beta"),
        (a_log, "a_log"),
        (dt_bias, "dt_bias"),
        (ssm_norm, "ssm_norm"),
    ] {
        expect(t, DType::F32, what)?;
    }
    let z_stride = row_stride(z, "DeltaNet gate")? as i64;
    let (qkvs, qkvl) = qkv.storage_and_layout();
    let (zs, zl) = z.storage_and_layout();
    let (icss, icsl) = in_conv.storage_and_layout();
    let (ocss, ocsl) = out_conv.storage_and_layout();
    let (irss, irsl) = in_rec.storage_and_layout();
    let (orss, orsl) = out_rec.storage_and_layout();
    let (cws, cwl) = conv_w.storage_and_layout();
    let (als, all) = alpha_raw.storage_and_layout();
    let (bes, bel) = beta_raw.storage_and_layout();
    let (as_s, as_l) = a_log.storage_and_layout();
    let (dts, dtl) = dt_bias.storage_and_layout();
    let (ns, nl) = ssm_norm.storage_and_layout();
    if (icsl.start_offset() & 3) != 0
        || (ocsl.start_offset() & 3) != 0
        || (cwl.start_offset() & 3) != 0
    {
        candle_core::bail!("Qwen4 DeltaNet conv buffers must be 16B aligned")
    }
    let stream = device.cuda_stream();
    let (qkv_a, _g0) = storage_addr(&qkvs, qkvl, &device, &stream)?;
    let (z_a, _g1) = storage_addr(&zs, zl, &device, &stream)?;
    let (ics_a, _g2) = storage_addr(&icss, icsl, &device, &stream)?;
    let (ocs_a, _g2b) = storage_addr(&ocss, ocsl, &device, &stream)?;
    let (irs_a, _g3) = storage_addr(&irss, irsl, &device, &stream)?;
    let (ors_a, _g3b) = storage_addr(&orss, orsl, &device, &stream)?;
    let (cw_a, _g4) = storage_addr(&cws, cwl, &device, &stream)?;
    let (al_a, _g5) = storage_addr(&als, all, &device, &stream)?;
    let (be_a, _g6) = storage_addr(&bes, bel, &device, &stream)?;
    let (a_a, _g7) = storage_addr(&as_s, as_l, &device, &stream)?;
    let (dt_a, _g8) = storage_addr(&dts, dtl, &device, &stream)?;
    let (n_a, _g9) = storage_addr(&ns, nl, &device, &stream)?;

    let mut terms = output(&device, n_k_heads * 256 + n_v_heads * 128 + 2 * n_v_heads)?;
    let mut y_out = output(&device, value_dim)?;
    let mut gated = output(&device, value_dim)?;
    let f = funcs(&device)?;
    let (nk_i, nv_i) = (
        to_i32(n_k_heads, "DeltaNet key heads")?,
        to_i32(n_v_heads, "DeltaNet value heads")?,
    );
    {
        let mut b = f.dn_conv_prep.builder();
        b.arg(&qkv_a)
            .arg(&ics_a)
            .arg(&ocs_a)
            .arg(&cw_a)
            .arg(&al_a)
            .arg(&be_a)
            .arg(&a_a)
            .arg(&dt_a)
            .arg(&mut terms)
            .arg(&nk_i)
            .arg(&nv_i);
        // SAFETY: shapes, alignments, and state ownership were checked.
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: ((n_k_heads + n_v_heads) as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .w()?;
    }
    {
        let mut b = f.dn_scan_inplace.builder();
        b.arg(&irs_a)
            .arg(&ors_a)
            .arg(&terms)
            .arg(&mut y_out)
            .arg(&nk_i)
            .arg(&nv_i);
        // SAFETY: `terms` was written on this stream; `out_rec` is exclusively owned.
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (n_v_heads as u32, 4, 1),
                block_dim: (32, 8, 1),
                shared_mem_bytes: 0,
            })
        }
        .w()?;
    }
    {
        let one_i = 1i32;
        let dim_i = 128i32;
        let mut b = f.dn_gate.builder();
        b.arg(&y_out)
            .arg(&z_a)
            .arg(&z_stride)
            .arg(&n_a)
            .arg(&mut gated)
            .arg(&one_i)
            .arg(&nv_i)
            .arg(&dim_i)
            .arg(&eps);
        // SAFETY: `y_out` was written on this stream; shapes were checked.
        unsafe { b.launch(grid(n_v_heads, 1, 32)?) }.w()?;
    }
    Ok(wrap(&device, gated, (1, value_dim)))
}

/// Fused single-token PLE post-projection (`kern=4, dil=3, hist=9, hidden<=2048`),
/// reading `in_conv` and writing `out_conv` (`[hc * hidden, 9]`, which may alias).
#[allow(clippy::too_many_arguments)]
pub(super) fn ple_post_1(
    res_hc: &Tensor,
    key_raw: &Tensor,
    value: &Tensor,
    norm_key: &Tensor,
    norm_query: &Tensor,
    norm_conv: &Tensor,
    conv_w: &Tensor,
    in_conv: &Tensor,
    out_conv: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    let device = device_of(res_hc)?;
    let (tokens, hc, hidden) = res_hc.dims3()?;
    let hc_dim = hc * hidden;
    if tokens != 1
        || hc == 0
        || hidden == 0
        || hidden > 2048
        || key_raw.dims() != [1, hc_dim]
        || value.dims() != [1, hidden]
        || norm_key.dims() != [hc, hidden]
        || norm_query.dims() != [hc, hidden]
        || norm_conv.dims() != [hc, hidden]
        || conv_w.dims() != [hc_dim, 4]
        || in_conv.dims() != [hc_dim, 9]
        || out_conv.dims() != [hc_dim, 9]
        || !res_hc.is_contiguous()
        || !key_raw.is_contiguous()
        || !value.is_contiguous()
        || !norm_key.is_contiguous()
        || !norm_query.is_contiguous()
        || !norm_conv.is_contiguous()
        || !conv_w.is_contiguous()
        || !in_conv.is_contiguous()
        || !out_conv.is_contiguous()
    {
        candle_core::bail!("Qwen4 single-token PLE geometry differs")
    }
    for (t, what) in [
        (res_hc, "res_hc"),
        (key_raw, "key_raw"),
        (value, "value"),
        (norm_key, "norm_key"),
        (norm_query, "norm_query"),
        (norm_conv, "norm_conv"),
        (conv_w, "conv_w"),
        (in_conv, "in_conv"),
        (out_conv, "out_conv"),
    ] {
        expect(t, DType::F32, what)?;
    }
    let (rs, rl) = res_hc.storage_and_layout();
    let (ks, kl) = key_raw.storage_and_layout();
    let (vs, vl) = value.storage_and_layout();
    let (nks, nkl) = norm_key.storage_and_layout();
    let (nqs, nql) = norm_query.storage_and_layout();
    let (ncs, ncl) = norm_conv.storage_and_layout();
    let (cws, cwl) = conv_w.storage_and_layout();
    let (icss, icsl) = in_conv.storage_and_layout();
    let (ocss, ocsl) = out_conv.storage_and_layout();
    if (cwl.start_offset() & 3) != 0 {
        candle_core::bail!("Qwen4 PLE conv weights must be 16B aligned")
    }
    let stream = device.cuda_stream();
    let (r_a, _g0) = storage_addr(&rs, rl, &device, &stream)?;
    let (k_a, _g1) = storage_addr(&ks, kl, &device, &stream)?;
    let (v_a, _g2) = storage_addr(&vs, vl, &device, &stream)?;
    let (nk_a, _g3) = storage_addr(&nks, nkl, &device, &stream)?;
    let (nq_a, _g4) = storage_addr(&nqs, nql, &device, &stream)?;
    let (nc_a, _g5) = storage_addr(&ncs, ncl, &device, &stream)?;
    let (cw_a, _g6) = storage_addr(&cws, cwl, &device, &stream)?;
    let (ics_a, _g7) = storage_addr(&icss, icsl, &device, &stream)?;
    let (ocs_a, _g7b) = storage_addr(&ocss, ocsl, &device, &stream)?;
    let mut out = output(&device, hc_dim)?;
    let f = funcs(&device)?;
    let (hc_i, hidden_i) = (to_i32(hc, "PLE streams")?, to_i32(hidden, "PLE width")?);
    let mut b = f.ple_post_1.builder();
    b.arg(&r_a)
        .arg(&k_a)
        .arg(&v_a)
        .arg(&nk_a)
        .arg(&nq_a)
        .arg(&nc_a)
        .arg(&cw_a)
        .arg(&ics_a)
        .arg(&ocs_a)
        .arg(&mut out)
        .arg(&hc_i)
        .arg(&hidden_i)
        .arg(&eps);
    // SAFETY: shapes, alignments, and out_conv ownership were checked.
    unsafe { b.launch(grid(hc, 1, 256)?) }.w()?;
    Ok(wrap(&device, out, (1, hc, hidden)))
}

/// Append one raw F32 indexer key `[1, dim]` into `tail_buf` `[kpool, dim]` F16
/// at `rem_in`, and when `rem_in + 1 == kpool` write the pooled, normed, rotated
/// F16 key into `pooled_buf` `[cap_pools, dim]` at `old_pools`.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(super) fn qsa_pool_step(
    new_raw: &Tensor,
    tail_buf: &Tensor,
    pooled_buf: &Tensor,
    k_norm: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    rem_in: usize,
    kpool: usize,
    old_pools: usize,
    eps: f32,
) -> Result<()> {
    let device = device_of(new_raw)?;
    let new_raw = dense(new_raw, "indexer raw key")?;
    let k_norm = dense(k_norm, "indexer k_norm")?;
    let cos = dense(cos, "indexer pool RoPE cos")?;
    let sin = dense(sin, "indexer pool RoPE sin")?;
    expect(tail_buf, DType::F16, "indexer tail buffer")?;
    expect(pooled_buf, DType::F16, "indexer pooled buffer")?;
    let (tokens, dim) = new_raw.dims2()?;
    let (cos_tok, half) = cos.dims2()?;
    let (cap_pools, p_dim) = pooled_buf.dims2()?;
    if tokens != 1
        || dim == 0
        || dim > 256
        || kpool == 0
        || rem_in >= kpool
        || tail_buf.dims() != [kpool, dim]
        || p_dim != dim
        || (rem_in + 1 == kpool && old_pools >= cap_pools)
        || k_norm.elem_count() != dim
        || cos_tok != 1
        || sin.dims() != cos.dims()
        || 2 * half > dim
        || !tail_buf.is_contiguous()
        || !pooled_buf.is_contiguous()
    {
        candle_core::bail!("Qwen4 indexer pool step geometry differs")
    }
    let (ns, nl) = new_raw.storage_and_layout();
    let (ts, tl) = tail_buf.storage_and_layout();
    let (ps, pl) = pooled_buf.storage_and_layout();
    let (ks, kl) = k_norm.storage_and_layout();
    let (cs, cl) = cos.storage_and_layout();
    let (sns, snl) = sin.storage_and_layout();
    let stream = device.cuda_stream();
    let (n_a, _g0) = storage_addr(&ns, nl, &device, &stream)?;
    let (t_a, _g1) = storage_addr(&ts, tl, &device, &stream)?;
    let (p_a, _g2) = storage_addr(&ps, pl, &device, &stream)?;
    let (k_a, _g3) = storage_addr(&ks, kl, &device, &stream)?;
    let (c_a, _g4) = storage_addr(&cs, cl, &device, &stream)?;
    let (sn_a, _g5) = storage_addr(&sns, snl, &device, &stream)?;
    let f = funcs(&device)?;
    let (rem_i, kpool_i, old_i, dim_i, half_i) = (
        to_i32(rem_in, "pool rem")?,
        to_i32(kpool, "pool size")?,
        to_i32(old_pools, "pool index")?,
        to_i32(dim, "pool dim")?,
        to_i32(half, "pool RoPE half")?,
    );
    let mut b = f.qsa_pool_step.builder();
    b.arg(&n_a)
        .arg(&t_a)
        .arg(&p_a)
        .arg(&k_a)
        .arg(&c_a)
        .arg(&sn_a)
        .arg(&rem_i)
        .arg(&kpool_i)
        .arg(&old_i)
        .arg(&dim_i)
        .arg(&half_i)
        .arg(&eps);
    // SAFETY: buffer capacities and exclusive ownership were checked.
    unsafe { b.launch(grid(1, 1, 32)?) }.w()?;
    Ok(())
}

/// Optional indexer parameters for [`qsa_prep_1`].
pub(super) struct QsaIdxPrep<'a> {
    pub k_raw: &'a Tensor,
    pub tail_buf: &'a Tensor,
    pub pooled_buf: &'a Tensor,
    pub k_norm: &'a Tensor,
    pub pool_cos: &'a Tensor,
    pub pool_sin: &'a Tensor,
    pub rem_in: usize,
    pub kpool: usize,
    pub old_pools: usize,
    pub q_raw_and_norm: Option<(&'a Tensor, &'a Tensor, usize)>,
}

/// Single-token QSA preparation fusion: `norm_rope(q)` -> F32 `[1, q_heads, 1, head_dim]`,
/// `norm_rope(k)` -> F16 `kv_k[..., kv_write_pos, :]`, `v` -> F16 `kv_v[..., kv_write_pos, :]`,
/// optional `qsa_pool_step(idx_k)`, and optional `norm_rope(q_idx)` -> F32 `[idx_q_heads, 1, idx_dim]`.
#[allow(clippy::too_many_arguments)]
pub(super) fn qsa_prep_1(
    q_flat: &Tensor,
    q_heads: usize,
    q_head_stride: usize,
    q_norm: &Tensor,
    k_flat: &Tensor,
    v_flat: &Tensor,
    k_norm: &Tensor,
    kv_k: &Tensor,
    kv_v: &Tensor,
    kv_write_pos: usize,
    cos: &Tensor,
    sin: &Tensor,
    eps: f32,
    idx: Option<QsaIdxPrep<'_>>,
) -> Result<(Tensor, Option<Tensor>)> {
    let device = device_of(q_flat)?;
    let q_flat = dense(q_flat, "QSA q_flat")?;
    let k_flat = dense(k_flat, "QSA k_flat")?;
    let v_flat = dense(v_flat, "QSA v_flat")?;
    let q_norm = dense(q_norm, "QSA q_norm")?;
    let k_norm = dense(k_norm, "QSA k_norm")?;
    let cos = dense(cos, "QSA RoPE cos")?;
    let sin = dense(sin, "QSA RoPE sin")?;
    expect(kv_k, DType::F16, "QSA kv_k")?;
    expect(kv_v, DType::F16, "QSA kv_v")?;
    let (kb, kv_heads, kv_capacity, head_dim) = kv_k.dims4()?;
    let (ct, half) = cos.dims2()?;
    if kb != 1
        || kv_v.dims() != kv_k.dims()
        || !kv_k.is_contiguous()
        || !kv_v.is_contiguous()
        || kv_write_pos >= kv_capacity
        || q_heads == 0
        || kv_heads == 0
        || head_dim == 0
        || q_head_stride < head_dim
        || q_flat.dims() != [1, q_heads * q_head_stride]
        || k_flat.dims() != [1, kv_heads * head_dim]
        || v_flat.dims() != [1, kv_heads * head_dim]
        || q_norm.elem_count() != head_dim
        || k_norm.elem_count() != head_dim
        || ct != 1
        || sin.dims() != cos.dims()
        || 2 * half > head_dim
    {
        candle_core::bail!("Qwen4 qsa_prep_1 geometry differs")
    }

    let idx_checked = match idx {
        Some(ip) => {
            let ik = dense(ip.k_raw, "QSA idx k_raw")?;
            let ikn = dense(ip.k_norm, "QSA idx k_norm")?;
            let pcos = dense(ip.pool_cos, "QSA idx pool_cos")?;
            let psin = dense(ip.pool_sin, "QSA idx pool_sin")?;
            expect(ip.tail_buf, DType::F16, "QSA idx tail_buf")?;
            expect(ip.pooled_buf, DType::F16, "QSA idx pooled_buf")?;
            let (ikt, idx_dim) = ik.dims2()?;
            let (cap_pools, p_dim) = ip.pooled_buf.dims2()?;
            if ikt != 1
                || idx_dim == 0
                || idx_dim > 256
                || ip.kpool == 0
                || ip.rem_in >= ip.kpool
                || ip.tail_buf.dims() != [ip.kpool, idx_dim]
                || p_dim != idx_dim
                || (ip.rem_in + 1 == ip.kpool && ip.old_pools >= cap_pools)
                || ikn.elem_count() != idx_dim
                || pcos.dims() != [1, half]
                || psin.dims() != [1, half]
                || 2 * half > idx_dim
                || !ip.tail_buf.is_contiguous()
                || !ip.pooled_buf.is_contiguous()
            {
                candle_core::bail!("Qwen4 qsa_prep_1 indexer geometry differs")
            }
            let iq_checked = match ip.q_raw_and_norm {
                Some((qr, qn, n_h)) => {
                    let qr = dense(qr, "QSA idx q_raw")?;
                    let qn = dense(qn, "QSA idx q_norm")?;
                    if n_h == 0 || qr.dims() != [1, n_h * idx_dim] || qn.elem_count() != idx_dim {
                        candle_core::bail!("Qwen4 qsa_prep_1 indexer query geometry differs")
                    }
                    Some((qr, qn, n_h))
                }
                None => None,
            };
            Some((
                ik,
                ip.tail_buf,
                ip.pooled_buf,
                ikn,
                pcos,
                psin,
                ip.rem_in,
                ip.kpool,
                ip.old_pools,
                idx_dim,
                iq_checked,
            ))
        }
        None => None,
    };

    let stream = device.cuda_stream();
    let (qs, ql) = q_flat.storage_and_layout();
    let (qns, qnl) = q_norm.storage_and_layout();
    let (ks, kl) = k_flat.storage_and_layout();
    let (vs, vl) = v_flat.storage_and_layout();
    let (kns, knl) = k_norm.storage_and_layout();
    let (kvks, kvkl) = kv_k.storage_and_layout();
    let (kvvs, kvvl) = kv_v.storage_and_layout();
    let (cs, cl) = cos.storage_and_layout();
    let (sns, snl) = sin.storage_and_layout();
    let (q_a, _g0) = storage_addr(&qs, ql, &device, &stream)?;
    let (qn_a, _g1) = storage_addr(&qns, qnl, &device, &stream)?;
    let (k_a, _g2) = storage_addr(&ks, kl, &device, &stream)?;
    let (v_a, _g3) = storage_addr(&vs, vl, &device, &stream)?;
    let (kn_a, _g4) = storage_addr(&kns, knl, &device, &stream)?;
    let (kvk_a, _g5) = storage_addr(&kvks, kvkl, &device, &stream)?;
    let (kvv_a, _g6) = storage_addr(&kvvs, kvvl, &device, &stream)?;
    let (c_a, _g7) = storage_addr(&cs, cl, &device, &stream)?;
    let (sn_a, _g8) = storage_addr(&sns, snl, &device, &stream)?;

    let null = 0u64;
    let (mut ik_h, mut tb_h, mut pb_h, mut ikn_h, mut pc_h, mut ps_h, mut iqr_h, mut iqn_h) =
        (None, None, None, None, None, None, None, None);
    let (mut _ig0, mut _ig1, mut _ig2, mut _ig3, mut _ig4, mut _ig5, mut _ig6, mut _ig7) =
        (None, None, None, None, None, None, None, None);
    let (
        has_idx_i,
        ik_a,
        tb_a,
        pb_a,
        ikn_a,
        pc_a,
        ps_a,
        rem_i,
        kpool_i,
        old_i,
        idx_dim_i,
        iqr_a,
        iqn_a,
        idx_qh_i,
        idx_dim_u,
    ) = match &idx_checked {
        Some((ik, tb, pb, ikn, pcos, psin, rem_in, kpool, old_pools, idx_dim, iq_opt)) => {
            let s0 = ik_h.insert(ik.storage_and_layout());
            let s1 = tb_h.insert(tb.storage_and_layout());
            let s2 = pb_h.insert(pb.storage_and_layout());
            let s3 = ikn_h.insert(ikn.storage_and_layout());
            let s4 = pc_h.insert(pcos.storage_and_layout());
            let s5 = ps_h.insert(psin.storage_and_layout());
            let (a0, g0) = storage_addr(&s0.0, s0.1, &device, &stream)?;
            let (a1, g1) = storage_addr(&s1.0, s1.1, &device, &stream)?;
            let (a2, g2) = storage_addr(&s2.0, s2.1, &device, &stream)?;
            let (a3, g3) = storage_addr(&s3.0, s3.1, &device, &stream)?;
            let (a4, g4) = storage_addr(&s4.0, s4.1, &device, &stream)?;
            let (a5, g5) = storage_addr(&s5.0, s5.1, &device, &stream)?;
            _ig0 = Some(g0);
            _ig1 = Some(g1);
            _ig2 = Some(g2);
            _ig3 = Some(g3);
            _ig4 = Some(g4);
            _ig5 = Some(g5);
            let (qa, qna, qnh) = match iq_opt {
                Some((qr, qn, n_h)) => {
                    let s6 = iqr_h.insert(qr.storage_and_layout());
                    let s7 = iqn_h.insert(qn.storage_and_layout());
                    let (a6, g6) = storage_addr(&s6.0, s6.1, &device, &stream)?;
                    let (a7, g7) = storage_addr(&s7.0, s7.1, &device, &stream)?;
                    _ig6 = Some(g6);
                    _ig7 = Some(g7);
                    (a6, a7, to_i32(*n_h, "QSA idx q_heads")?)
                }
                None => (null, null, 0i32),
            };
            (
                1i32,
                a0,
                a1,
                a2,
                a3,
                a4,
                a5,
                to_i32(*rem_in, "pool rem")?,
                to_i32(*kpool, "pool size")?,
                to_i32(*old_pools, "pool idx")?,
                to_i32(*idx_dim, "idx dim")?,
                qa,
                qna,
                qnh,
                *idx_dim,
            )
        }
        None => (
            0i32, null, null, null, null, null, null, 0, 0, 0, 0, null, null, 0, 0usize,
        ),
    };

    let mut q_out = output(&device, q_heads * head_dim)?;
    let mut q_idx_out = (idx_qh_i > 0)
        .then(|| output(&device, (idx_qh_i as usize) * idx_dim_u))
        .transpose()?;
    let (qh_i, qhs_i, kvh_i, hd_i, half_i) = (
        to_i32(q_heads, "QSA q_heads")?,
        to_i32(q_head_stride, "QSA q_head_stride")?,
        to_i32(kv_heads, "QSA kv_heads")?,
        to_i32(head_dim, "QSA head_dim")?,
        to_i32(half, "QSA RoPE half")?,
    );
    let (kv_cap_i, kv_pos_i) = (kv_capacity as i64, kv_write_pos as i64);
    let blocks = q_heads + kv_heads + (has_idx_i as usize) + (idx_qh_i as usize);
    let f = funcs(&device)?;
    let mut b = f.qsa_prep_1.builder();
    b.arg(&q_a)
        .arg(&qh_i)
        .arg(&qhs_i)
        .arg(&qn_a)
        .arg(&mut q_out)
        .arg(&k_a)
        .arg(&v_a)
        .arg(&kvh_i)
        .arg(&kn_a)
        .arg(&kvk_a)
        .arg(&kvv_a)
        .arg(&kv_cap_i)
        .arg(&kv_pos_i)
        .arg(&hd_i)
        .arg(&c_a)
        .arg(&sn_a)
        .arg(&half_i)
        .arg(&eps)
        .arg(&has_idx_i)
        .arg(&ik_a)
        .arg(&tb_a)
        .arg(&pb_a)
        .arg(&ikn_a)
        .arg(&pc_a)
        .arg(&ps_a)
        .arg(&rem_i)
        .arg(&kpool_i)
        .arg(&old_i)
        .arg(&idx_dim_i)
        .arg(&iqr_a)
        .arg(&iqn_a);
    match q_idx_out.as_mut() {
        Some(o) => b.arg(o),
        None => b.arg(&null),
    };
    b.arg(&idx_qh_i);
    // SAFETY: shapes, capacities, and exclusive write slots were checked; inputs are held.
    unsafe { b.launch(grid(blocks, 1, 32)?) }.w()?;
    Ok((
        wrap(&device, q_out, (1, q_heads, 1, head_dim)),
        q_idx_out.map(|o| wrap(&device, o, (idx_qh_i as usize, 1, idx_dim_u))),
    ))
}

/// Coalesced GQA causal attention for 1..=8 queries over preallocated F16 KV
/// (`[1, kv_heads, capacity, dim]` at `kv_start`, first query at `first_rank`).
pub(super) fn qsa_dense_few(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    kv_start: usize,
    first_rank: usize,
    scale: f32,
) -> Result<Tensor> {
    let device = device_of(q)?;
    let q = dense(q, "dense attention queries")?;
    let (batch, heads, queries, dim) = q.dims4()?;
    let (k_batch, kv_heads, capacity, k_dim) = k.dims4()?;
    if batch != 1
        || k_batch != 1
        || queries == 0
        || queries > MATVEC_MAX_ROWS
        || k.dims() != v.dims()
        || k_dim != dim
        || k.dtype() != DType::F16
        || v.dtype() != DType::F16
        || !k.is_contiguous()
        || !v.is_contiguous()
        || kv_heads == 0
        || !heads.is_multiple_of(kv_heads)
        || !(heads / kv_heads).is_multiple_of(SPARSE_HEADS)
        || dim > 256
        || kv_start + first_rank + queries > capacity
    {
        candle_core::bail!("Qwen4 dense few-query attention geometry differs")
    }
    let (qs, ql) = q.storage_and_layout();
    let (ks, kl) = k.storage_and_layout();
    let (vs, vl) = v.storage_and_layout();
    let stream = device.cuda_stream();
    let (q_addr, _qg) = storage_addr(&qs, ql, &device, &stream)?;
    let (k_addr, _kg) = storage_addr(&ks, kl, &device, &stream)?;
    let (v_addr, _vg) = storage_addr(&vs, vl, &device, &stream)?;
    let f = funcs(&device)?;
    let (queries_i, heads_i, kv_heads_i, dim_i) = (
        to_i32(queries, "dense queries")?,
        to_i32(heads, "dense heads")?,
        to_i32(kv_heads, "dense KV heads")?,
        to_i32(dim, "dense width")?,
    );
    let (zero_i, one_i, null_u64) = (0i32, 1i32, 0u64);
    let (first_rank_i, capacity_i, kv_start_i) =
        (first_rank as i64, capacity as i64, kv_start as i64);
    let groups = queries * kv_heads * (heads / kv_heads / SPARSE_HEADS);
    let max_keys = first_rank + queries;
    let slices = max_keys.div_ceil(SPARSE_PART_KEYS);
    let blocks = groups * slices;
    let mut parts = output(&device, blocks * SPARSE_HEADS * (2 + dim))?;
    let mut out = output(&device, heads * queries * dim)?;
    let slices_i = to_i32(slices, "dense slices")?;
    {
        let mut builder = f.qsa_sparse_part.builder();
        builder
            .arg(&q_addr)
            .arg(&k_addr)
            .arg(&v_addr)
            .arg(&null_u64)
            .arg(&mut parts)
            .arg(&queries_i)
            .arg(&heads_i)
            .arg(&kv_heads_i)
            .arg(&capacity_i)
            .arg(&dim_i)
            .arg(&zero_i)
            .arg(&one_i)
            .arg(&kv_start_i)
            .arg(&first_rank_i)
            .arg(&scale)
            .arg(&slices_i);
        // SAFETY: shapes and bounds were checked; inputs are held.
        unsafe { builder.launch(grid(blocks, 1, 256)?) }.w()?;
    }
    let mut builder = f.qsa_sparse_combine.builder();
    builder
        .arg(&parts)
        .arg(&mut out)
        .arg(&queries_i)
        .arg(&heads_i)
        .arg(&kv_heads_i)
        .arg(&dim_i)
        .arg(&slices_i);
    // SAFETY: `parts` was written above on this stream.
    unsafe { builder.launch(grid(queries * heads, 1, 256)?) }.w()?;
    Ok(wrap(&device, out, (1, heads, queries, dim)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{D, Device};

    fn values(elements: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..elements)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * scale
            })
            .collect()
    }

    fn random(shape: &[usize], seed: u64, scale: f32) -> Tensor {
        let elements = shape.iter().product();
        Tensor::from_vec(values(elements, seed, scale), shape, &Device::Cpu).unwrap()
    }

    fn max_difference(expected: &Tensor, got: &Tensor) -> f32 {
        let expected = expected.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let got = got
            .to_device(&Device::Cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(expected.len(), got.len());
        expected
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max)
    }

    /// A quantized tensor on `device` and its dequantized values.
    fn quantized(
        shape: &[usize],
        dtype: GgmlDType,
        seed: u64,
        device: &Device,
    ) -> (QTensor, Tensor) {
        let weight = random(shape, seed, 0.5);
        let packed = QTensor::quantize(&weight, dtype).unwrap();
        let reference = packed.dequantize(&Device::Cpu).unwrap();
        let data = packed.data().unwrap();
        let on_device = candle_core::quantized::ggml_file::qtensor_from_ggml(
            dtype,
            data.as_ref(),
            shape.to_vec(),
            device,
        )
        .unwrap();
        (on_device, reference)
    }

    fn sigmoid(x: &Tensor) -> Tensor {
        candle_nn::ops::sigmoid(x).unwrap()
    }

    #[test]
    fn cuda_quantized_products_match_dequantized_weights() -> anyhow::Result<()> {
        let Some(gpu) = crate::test_cuda_device() else {
            return Ok(());
        };
        precompile(&gpu)?;
        for (dtype, cols) in [
            (GgmlDType::Q4K, 768),
            (GgmlDType::Q6K, 768),
            (GgmlDType::Q8_0, 544),
        ] {
            let rows = 37;
            let (weight, reference) = quantized(&[rows, cols], dtype, 11, &gpu);
            for tokens in [1usize, 3] {
                // Rows that are slices of wider rows exercise the row stride.
                let wide = random(&[tokens, cols + 16], 12, 1.0);
                let x = wide.narrow(1, 16, cols)?;
                let expected = x.contiguous()?.matmul(&reference.t()?)?;
                let got = qmatvec(&wide.to_device(&gpu)?.narrow(1, 16, cols)?, &weight)?;
                let error = max_difference(&expected, &got);
                assert!(error < 2e-3, "{dtype:?} {tokens} tokens: {error}");
            }
        }
        Ok(())
    }

    #[test]
    fn cuda_hyper_connection_kernels_match_reference() -> anyhow::Result<()> {
        let Some(gpu) = crate::test_cuda_device() else {
            return Ok(());
        };
        precompile(&gpu)?;
        let (hc, hidden, rank) = (4usize, 96usize, 40usize);
        let eps = 1e-6f32;
        for tokens in [1usize, 5] {
            let res = random(&[tokens, hc, hidden], 21, 1.0);
            let block = random(&[tokens, hidden], 22, 1.0);
            let inject = random(&[tokens, hc], 23, 2.0);
            let gamma = random(&[hc, hidden], 24, 1.0);

            let w = (sigmoid(&inject) * 2.0)?.unsqueeze(2)?;
            let expected_res = (&res + block.unsqueeze(1)?.broadcast_mul(&w)?)?;
            let norm = |x: &Tensor| -> anyhow::Result<Tensor> {
                let var = (x * x)?.mean_keepdim(D::Minus1)?;
                Ok(x.broadcast_div(&(var + eps as f64)?.sqrt()?)?
                    .broadcast_mul(&gamma.unsqueeze(0)?)?)
            };
            let on = |t: &Tensor| t.to_device(&gpu);
            let (got_res, got_xn) = hc_norm(
                &on(&res)?,
                Some((&on(&block)?, &on(&inject)?)),
                Some((&on(&gamma)?, eps)),
                true,
            )?;
            assert!(max_difference(&expected_res, &got_res.unwrap()) < 1e-5);
            assert!(max_difference(&norm(&expected_res)?, &got_xn.unwrap()) < 1e-4);
            let (none, plain) = hc_norm(&on(&res)?, None, Some((&on(&gamma)?, eps)), false)?;
            assert!(none.is_none());
            assert!(max_difference(&norm(&res)?, &plain.unwrap()) < 1e-4);
            let (only_res, no_xn) =
                hc_norm(&on(&res)?, Some((&on(&block)?, &on(&inject)?)), None, true)?;
            assert!(no_xn.is_none());
            assert!(max_difference(&expected_res, &only_res.unwrap()) < 1e-5);

            // Down projection [rank + hc, hc * hidden] and up projection
            // [hc * hidden, rank], both BF16.
            let xn = norm(&res)?;
            let xn_flat = xn.reshape((tokens, hc * hidden))?;
            let down = random(&[rank + hc, hc * hidden], 25, 0.2).to_dtype(DType::BF16)?;
            let up = random(&[hc * hidden, rank], 26, 0.2).to_dtype(DType::BF16)?;
            let scale = 1.0 / hc as f32;
            let raw = (xn_flat.matmul(&down.to_dtype(DType::F32)?.t()?)? * scale as f64)?;
            let lo = raw.narrow(1, 0, rank)?;
            let expected_lo = (&lo * sigmoid(&lo))?;
            let expected_inject = raw.narrow(1, rank, hc)?;
            let (got_lo, got_inject) = hc_down(&on(&xn_flat)?, &on(&down)?, rank, scale)?;
            assert!(max_difference(&expected_lo, &got_lo) < 1e-4);
            assert!(max_difference(&expected_inject, &got_inject.unwrap()) < 1e-4);
            let (post_lo, post_inject) =
                hc_down_post(&on(&(raw.clone() / scale as f64)?)?, rank, scale)?;
            assert!(max_difference(&expected_lo, &post_lo) < 1e-5);
            assert!(max_difference(&expected_inject, &post_inject.unwrap()) < 1e-5);

            let gate = expected_lo
                .matmul(&up.to_dtype(DType::F32)?.t()?)?
                .reshape((tokens, hc, hidden))?;
            let expected_mix = (&xn * sigmoid(&gate))?.mean(1)?;
            let got_mix = hc_up_mix(&on(&expected_lo)?, &on(&up)?, &on(&xn)?)?;
            assert!(max_difference(&expected_mix, &got_mix) < 1e-4);
            let got_gate_mix = hc_gate_mix(&on(&gate)?, &on(&xn)?)?;
            assert!(max_difference(&expected_mix, &got_gate_mix) < 1e-5);

            let plain = bf16_matvec(&on(&xn_flat)?, &on(&down)?)?;
            assert!(max_difference(&(raw / scale as f64)?, &plain) < 1e-3);
        }
        Ok(())
    }

    #[test]
    fn cuda_route_matches_host_softmax_top_k() -> anyhow::Result<()> {
        let Some(gpu) = crate::test_cuda_device() else {
            return Ok(());
        };
        precompile(&gpu)?;
        let (tokens, experts, top_k) = (9usize, 200usize, 8usize);
        // One extra column, as the shared expert's gate logit rides along.
        let mut logits = values(tokens * (experts + 1), 31, 4.0);
        // Exact ties go to the lower expert.
        logits[5] = logits[3];
        logits[(experts + 1) + 7] = 9.0;
        logits[(experts + 1) + 2] = 9.0;
        let (ids, weights) = route_topk(
            &Tensor::from_vec(logits.clone(), (tokens, experts + 1), &gpu)?,
            experts,
            top_k,
            1e-20,
        )?;
        let ids = ids.to_device(&Device::Cpu)?.to_vec2::<u32>()?;
        let weights = weights.to_device(&Device::Cpu)?.to_vec2::<f32>()?;
        for token in 0..tokens {
            let row = &logits[token * (experts + 1)..token * (experts + 1) + experts];
            let peak = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|v| (v - peak).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let mut order: Vec<(usize, f32)> = exps.iter().map(|e| e / sum).enumerate().collect();
            order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            order.truncate(top_k);
            let total: f32 = order.iter().map(|(_, p)| *p).sum();
            for (slot, (expert, p)) in order.iter().enumerate() {
                assert_eq!(
                    ids[token][slot] as usize, *expert,
                    "token {token} slot {slot}"
                );
                let error = (weights[token][slot] - p / total).abs();
                assert!(error < 1e-5, "token {token} slot {slot}: {error}");
            }
        }
        Ok(())
    }

    #[test]
    fn cuda_expert_kernels_match_reference() -> anyhow::Result<()> {
        let Some(gpu) = crate::test_cuda_device() else {
            return Ok(());
        };
        precompile(&gpu)?;
        let (experts, hidden, ffn, top_k) = (5usize, 512usize, 256usize, 3usize);
        for (up_dtype, down_dtype) in [
            (GgmlDType::Q4K, GgmlDType::Q6K),
            (GgmlDType::Q4K, GgmlDType::Q4K),
            (GgmlDType::Q8_0, GgmlDType::Q8_0),
        ] {
            let (gate, gate_ref) = quantized(&[experts, ffn, hidden], up_dtype, 41, &gpu);
            let (up, up_ref) = quantized(&[experts, ffn, hidden], up_dtype, 42, &gpu);
            let (down, down_ref) = quantized(&[experts, hidden, ffn], down_dtype, 43, &gpu);
            let (sh_gate, sh_gate_ref) = quantized(&[ffn, hidden], up_dtype, 44, &gpu);
            let (sh_up, sh_up_ref) = quantized(&[ffn, hidden], up_dtype, 45, &gpu);
            let (sh_down, sh_down_ref) = quantized(&[hidden, ffn], down_dtype, 46, &gpu);
            for tokens in [1usize, 4] {
                let x = random(&[tokens, hidden], 47, 1.0);
                let id_values: Vec<u32> = (0..tokens * top_k)
                    .map(|i| ((i * 7 + 3) % experts) as u32)
                    .collect();
                let weight_values = values(tokens * top_k, 48, 0.5);
                let logits = random(&[tokens, 3], 49, 2.0);
                let silu_mul = |g: &Tensor, u: &Tensor| (g * sigmoid(g)).unwrap() * u;

                let mut expected_act = Vec::new();
                let mut expected_out = Vec::new();
                for t in 0..tokens {
                    let xt = x.narrow(0, t, 1)?;
                    let mut acc = Tensor::zeros((1, hidden), DType::F32, &Device::Cpu)?;
                    for k in 0..top_k {
                        let e = id_values[t * top_k + k] as usize;
                        let g = xt.matmul(&gate_ref.get(e)?.t()?)?;
                        let u = xt.matmul(&up_ref.get(e)?.t()?)?;
                        let act = silu_mul(&g, &u)?;
                        let y = act.matmul(&down_ref.get(e)?.t()?)?;
                        acc = (acc + (y * weight_values[t * top_k + k] as f64)?)?;
                        expected_act.push(act);
                    }
                    let sh_act =
                        silu_mul(&xt.matmul(&sh_gate_ref.t()?)?, &xt.matmul(&sh_up_ref.t()?)?)?;
                    let sh_out = sh_act.matmul(&sh_down_ref.t()?)?;
                    let logit = sigmoid(&logits.narrow(0, t, 1)?.narrow(1, 2, 1)?);
                    expected_out.push((acc + sh_out.broadcast_mul(&logit)?)?);
                }
                let expected_act = Tensor::cat(&expected_act, 0)?;
                let expected_out = Tensor::cat(&expected_out, 0)?;

                let x_gpu = x.to_device(&gpu)?;
                let ids = Tensor::from_vec(id_values.clone(), (tokens, top_k), &gpu)?;
                let weights = Tensor::from_vec(weight_values.clone(), (tokens, top_k), &gpu)?;
                let act = moe_gate_up(&x_gpu, Some(&ids), &gate, &up, ffn)?;
                let error = max_difference(&expected_act, &act);
                assert!(error < 5e-3, "{up_dtype:?} activations: {error}");
                let sh_act = moe_gate_up(&x_gpu, None, &sh_gate, &sh_up, ffn)?;
                let logits_gpu = logits.to_device(&gpu)?;
                let out = moe_down_mix(
                    &act,
                    &ids,
                    &weights,
                    &down,
                    hidden,
                    Some(SharedDown {
                        act: &sh_act,
                        down: &sh_down,
                        logits: &logits_gpu,
                        logit_column: 2,
                    }),
                )?;
                let error = max_difference(&expected_out, &out);
                assert!(error < 2e-2, "{down_dtype:?} output: {error}");
            }
        }
        Ok(())
    }

    #[test]
    fn cuda_attention_helpers_match_reference() -> anyhow::Result<()> {
        let Some(gpu) = crate::test_cuda_device() else {
            return Ok(());
        };
        precompile(&gpu)?;
        let eps = 1e-6f32;
        let on = |t: &Tensor| t.to_device(&gpu);
        for tokens in [1usize, 6] {
            // DeltaNet gate: z is the tail of wider rows.
            let (heads, dim) = (5usize, 48usize);
            let y = random(&[tokens, heads, dim], 51, 1.0);
            let wide = random(&[tokens, 7 + heads * dim], 52, 2.0);
            let z = wide.narrow(1, 7, heads * dim)?;
            let norm = random(&[dim], 53, 1.0);
            let var = (&y * &y)?.mean_keepdim(D::Minus1)?;
            let expected = (y
                .broadcast_div(&(var + eps as f64)?.sqrt()?)?
                .broadcast_mul(&norm)?
                * sigmoid(&z.contiguous()?.reshape((tokens, heads, dim))?))?
            .reshape((tokens, heads * dim))?;
            let got = dn_gate(
                &on(&y)?,
                &on(&wide)?.narrow(1, 7, heads * dim)?,
                &on(&norm)?,
                eps,
            )?;
            assert!(max_difference(&expected, &got) < 1e-4);

            // Query layout: [q | gate] per head; rotate the first 2 * half.
            let (q_heads, head_dim, half) = (3usize, 40usize, 8usize);
            let q_flat = random(&[tokens, q_heads * 2 * head_dim], 54, 1.0);
            let gamma = random(&[head_dim], 55, 1.0);
            let cos = random(&[tokens, half], 56, 1.0);
            let sin = random(&[tokens, half], 57, 1.0);
            let q_full = q_flat.reshape((tokens, q_heads, 2, head_dim))?;
            let q_raw = q_full.narrow(2, 0, 1)?.squeeze(2)?.contiguous()?;
            let gate = q_full.narrow(2, 1, 1)?.squeeze(2)?.contiguous()?;
            let var = (&q_raw * &q_raw)?.mean_keepdim(D::Minus1)?;
            let normed = q_raw
                .broadcast_div(&(var + eps as f64)?.sqrt()?)?
                .broadcast_mul(&gamma)?
                .transpose(0, 1)?
                .unsqueeze(0)?
                .contiguous()?;
            let rotated = candle_nn::rotary_emb::rope(
                &normed.narrow(3, 0, 2 * half)?.contiguous()?,
                &cos,
                &sin,
            )?;
            let expected = Tensor::cat(
                &[
                    &rotated,
                    &normed
                        .narrow(3, 2 * half, head_dim - 2 * half)?
                        .contiguous()?,
                ],
                3,
            )?;
            let got = norm_rope(
                &on(&q_flat)?,
                q_heads,
                2 * head_dim,
                head_dim,
                &on(&gamma)?,
                &on(&cos)?,
                &on(&sin)?,
                eps,
            )?;
            assert_eq!(got.dims(), [1, q_heads, tokens, head_dim]);
            assert!(max_difference(&expected, &got) < 1e-4);

            // Output gate from the query projection rows, F32 and F16 attention.
            let attn = random(&[1, q_heads, tokens, head_dim], 58, 1.0);
            let expected = (attn.squeeze(0)?.transpose(0, 1)?.contiguous()? * sigmoid(&gate))?
                .reshape((tokens, q_heads * head_dim))?;
            let got = attn_gate(&on(&attn)?, &on(&q_flat)?, 2 * head_dim, head_dim)?;
            assert!(max_difference(&expected, &got) < 1e-5);
            let got = attn_gate(
                &on(&attn)?.to_dtype(DType::F16)?,
                &on(&q_flat)?,
                2 * head_dim,
                head_dim,
            )?;
            assert!(max_difference(&expected, &got) < 2e-3);
        }
        Ok(())
    }

    #[test]
    fn cuda_sparse_attention_matches_reference() -> anyhow::Result<()> {
        let Some(gpu) = crate::test_cuda_device() else {
            return Ok(());
        };
        precompile(&gpu)?;
        let (heads, kv_heads, dim, kpool) = (8usize, 2usize, 64usize, 4usize);
        // The second geometry gives the few-query kernel more than one key slice.
        for (queries, n_top, capacity, first_rank) in [
            (13usize, 6usize, 96usize, 37usize),
            (3, 6, 96, 37),
            (3, 40, 256, 201),
            (11, 40, 256, 201),
        ] {
            let kv_start = 3usize;
            let pools = (first_rank + queries) / kpool;
            let scale = 1.0 / (dim as f32).sqrt();
            let q = random(&[1, heads, queries, dim], 61, 1.0);
            let k = random(&[1, kv_heads, capacity, dim], 62, 1.0).to_dtype(DType::F16)?;
            let v = random(&[1, kv_heads, capacity, dim], 63, 1.0).to_dtype(DType::F16)?;
            // Non-negative scores with repeated values, so ties decide some picks.
            let score_values: Vec<f32> = values(queries * pools, 64, 1.0)
                .into_iter()
                .map(|value| (value.abs() * 6.0).floor() / 6.0)
                .collect();
            let scores = Tensor::from_vec(score_values.clone(), (queries, pools), &Device::Cpu)?;
            let got = qsa_sparse(
                &q.to_device(&gpu)?,
                &scores.to_device(&gpu)?,
                &k.to_device(&gpu)?,
                &v.to_device(&gpu)?,
                kv_start,
                first_rank,
                kpool,
                n_top,
                scale,
            )?;
            let k32 = k.to_dtype(DType::F32)?;
            let v32 = v.to_dtype(DType::F32)?;
            let mut expected = Vec::new();
            for query in 0..queries {
                let rank = first_rank + query;
                let visible = (rank + 1) / kpool;
                let row = &score_values[query * pools..query * pools + visible];
                let mut order: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
                order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let mut rows: Vec<u32> = order[..n_top]
                    .iter()
                    .flat_map(|(pool, _)| (0..kpool).map(move |i| (pool * kpool + i) as u32))
                    .collect();
                rows.extend((visible * kpool..=rank).map(|row| row as u32));
                rows.sort_unstable();
                let index = Tensor::new(
                    rows.iter()
                        .map(|row| row + kv_start as u32)
                        .collect::<Vec<_>>(),
                    &Device::Cpu,
                )?;
                let keys = k32.index_select(&index, 2)?;
                let vals = v32.index_select(&index, 2)?;
                let repeat = heads / kv_heads;
                let expand = |t: &Tensor| -> candle_core::Result<Tensor> {
                    t.unsqueeze(2)?
                        .expand((1, kv_heads, repeat, rows.len(), dim))?
                        .reshape((1, heads, rows.len(), dim))?
                        .contiguous()
                };
                let qi = q.narrow(2, query, 1)?;
                let weights = candle_nn::ops::softmax_last_dim(
                    &(qi.matmul(&expand(&keys)?.transpose(2, 3)?)? * scale as f64)?,
                )?;
                expected.push(weights.matmul(&expand(&vals)?)?);
            }
            let expected = Tensor::cat(&expected, 2)?;
            assert_eq!(got.dims(), expected.dims());
            let error = max_difference(&expected, &got);
            assert!(error < 2e-4, "sparse attention, {queries} queries: {error}");
        }

        // Indexer scores against relu, head sum and scale on the host.
        let (idx_heads, queries, pools, idx_dim) = (4usize, 3usize, 21usize, 32usize);
        let q_idx = random(&[idx_heads, queries, idx_dim], 65, 1.0);
        let pooled = random(&[pools, idx_dim], 66, 1.0).to_dtype(DType::F16)?;
        let dots = q_idx
            .reshape((idx_heads * queries, idx_dim))?
            .matmul(&pooled.to_dtype(DType::F32)?.t()?)?
            .reshape((idx_heads, queries, pools))?;
        let expected = (dots.relu()?.sum(0)? * 0.25)?;
        let got = qsa_scores(&q_idx.to_device(&gpu)?, &pooled.to_device(&gpu)?, 0.25)?;
        assert!(max_difference(&expected, &got) < 1e-4);
        Ok(())
    }

    #[test]
    fn cuda_wave2_deltanet_ple_and_qsa_helpers_match_reference() -> anyhow::Result<()> {
        let Some(gpu) = crate::test_cuda_device() else {
            return Ok(());
        };
        precompile(&gpu)?;
        let on = |t: &Tensor| t.to_device(&gpu);

        // 1. qmatvec_ba & qmatvec4
        let (w0, r0) = quantized(&[34, 512], GgmlDType::Q4K, 71, &gpu);
        let (w1, r1) = quantized(&[18, 512], GgmlDType::Q6K, 72, &gpu);
        let (w2, r2) = quantized(&[16, 512], GgmlDType::Q8_0, 73, &gpu);
        let (w3, r3) = quantized(&[12, 512], GgmlDType::Q4K, 74, &gpu);
        let ba_w = random(&[10, 512], 75, 0.3).to_dtype(DType::BF16)?;
        let x = random(&[3, 512], 76, 1.0);
        let x_gpu = on(&x)?;
        let (qa, ba) = qmatvec_ba(&x_gpu, &w0, &on(&ba_w)?)?;
        assert!(max_difference(&x.matmul(&r0.t()?)?, &qa) < 2e-3);
        assert!(max_difference(&x.matmul(&ba_w.to_dtype(DType::F32)?.t()?)?, &ba) < 2e-3);
        let (o0, o1, o2, o3) = qmatvec4(&x_gpu, &w0, &w1, &w2, Some(&w3))?;
        assert!(max_difference(&x.matmul(&r0.t()?)?, &o0) < 2e-3);
        assert!(max_difference(&x.matmul(&r1.t()?)?, &o1) < 2e-3);
        assert!(max_difference(&x.matmul(&r2.t()?)?, &o2) < 2e-3);
        assert!(max_difference(&x.matmul(&r3.t()?)?, &o3.unwrap()) < 2e-3);

        // 2. Zero-tail-wave hc_down (split=256, rows=260, cols=1024)
        let hc_x = random(&[2, 1024], 77, 1.0);
        let hc_w = random(&[260, 1024], 78, 0.2).to_dtype(DType::BF16)?;
        let raw = (hc_x.matmul(&hc_w.to_dtype(DType::F32)?.t()?)? * 0.25)?;
        let lo_ref = (&raw.narrow(1, 0, 256)? * sigmoid(&raw.narrow(1, 0, 256)?))?;
        let inj_ref = raw.narrow(1, 256, 4)?;
        let (got_lo, got_inj) = hc_down(&on(&hc_x)?, &on(&hc_w)?, 256, 0.25)?;
        assert!(max_difference(&lo_ref, &got_lo) < 2e-4);
        assert!(max_difference(&inj_ref, &got_inj.unwrap()) < 2e-4);

        // 3. In-place DeltaNet single-token decode vs qwen35_deltanet_cuda::prefill + dn_gate
        let (nk, nv) = (2usize, 4usize);
        let conv_dim = (2 * nk + nv) * 128;
        let val_dim = nv * 128;
        let qkv = random(&[1, conv_dim], 81, 0.5);
        let z = random(&[1, val_dim], 82, 1.0);
        let cs0 = random(&[conv_dim, 4], 83, 0.4);
        let rs0 = random(&[nv, 128, 128], 84, 0.2);
        let cw = random(&[conv_dim, 4], 85, 0.3);
        let alpha = random(&[1, nv], 86, 1.0);
        let beta = random(&[1, nv], 87, 1.0);
        let a_log = (random(&[nv], 88, 0.5).abs()? * -1.0)?;
        let dt_bias = random(&[nv], 89, 0.5);
        let ssm_norm = random(&[128], 90, 1.0);
        let (y_ref, cs_ref, rs_ref) = super::super::qwen35_deltanet_cuda::prefill(
            &on(&qkv)?,
            &on(&cs0)?,
            &on(&rs0)?,
            &on(&cw)?,
            &on(&alpha)?,
            &on(&beta)?,
            &on(&a_log)?,
            &on(&dt_bias)?,
            nk,
            nv,
            128,
            128,
            4,
        )?;
        let gated_ref = dn_gate(&y_ref, &on(&z)?, &on(&ssm_norm)?, 1e-6)?;
        let cs_ip = on(&cs0)?;
        let rs_ip = on(&rs0)?;
        let gated_got = dn_decode_step(
            &on(&qkv)?,
            &on(&z)?,
            &cs_ip,
            &cs_ip,
            &rs_ip,
            &rs_ip,
            &on(&cw)?,
            &on(&alpha)?,
            &on(&beta)?,
            &on(&a_log)?,
            &on(&dt_bias)?,
            &on(&ssm_norm)?,
            nk,
            nv,
            1e-6,
        )?;
        assert!(max_difference(&cs_ref.to_device(&Device::Cpu)?, &cs_ip) < 1e-6);
        assert!(max_difference(&rs_ref.to_device(&Device::Cpu)?, &rs_ip) < 1e-5);
        assert!(max_difference(&gated_ref.to_device(&Device::Cpu)?, &gated_got) < 1e-5);
        // Also test non-aliasing out buffers (recycled double-buffer mode).
        let cs_out = Tensor::zeros((conv_dim, 4), DType::F32, &gpu)?;
        let rs_out = Tensor::zeros((nv, 128, 128), DType::F32, &gpu)?;
        let gated_db = dn_decode_step(
            &on(&qkv)?,
            &on(&z)?,
            &on(&cs0)?,
            &cs_out,
            &on(&rs0)?,
            &rs_out,
            &on(&cw)?,
            &on(&alpha)?,
            &on(&beta)?,
            &on(&a_log)?,
            &on(&dt_bias)?,
            &on(&ssm_norm)?,
            nk,
            nv,
            1e-6,
        )?;
        assert!(max_difference(&cs_ref.to_device(&Device::Cpu)?, &cs_out) < 1e-6);
        assert!(max_difference(&rs_ref.to_device(&Device::Cpu)?, &rs_out) < 1e-5);
        assert!(max_difference(&gated_ref.to_device(&Device::Cpu)?, &gated_db) < 1e-5);

        // 4. Fused PLE post-projection
        let (hc, hidden) = (4usize, 300usize);
        let eps = 1e-6f32;
        let res_hc = random(&[1, hc, hidden], 91, 1.0);
        let key_raw = random(&[1, hc * hidden], 92, 1.0);
        let val = random(&[1, hidden], 93, 1.0);
        let nk_w = random(&[hc, hidden], 94, 1.0);
        let nq_w = random(&[hc, hidden], 95, 1.0);
        let nc_w = random(&[hc, hidden], 96, 1.0);
        let ple_cw = random(&[hc * hidden, 4], 97, 0.3);
        let ple_cs0 = random(&[hc * hidden, 9], 98, 0.5);
        let gnorm = |x: &Tensor, w: &Tensor| -> anyhow::Result<Tensor> {
            let var = (x * x)?.mean_keepdim(D::Minus1)?;
            Ok(x.broadcast_div(&(var + eps as f64)?.sqrt()?)?
                .broadcast_mul(&w.unsqueeze(0)?)?)
        };
        let key = gnorm(&key_raw.reshape((1, hc, hidden))?, &nk_w)?;
        let query = gnorm(&res_hc, &nq_w)?;
        let s = ((&key * &query)?.sum_keepdim(2)? * (1.0 / (hidden as f64).sqrt()))?;
        let mag = s.abs()?.clamp(1e-6f32, f32::INFINITY)?.sqrt()?;
        let sgn = (s.gt(0.0f32)?.to_dtype(DType::F32)? - s.lt(0.0f32)?.to_dtype(DType::F32)?)?;
        let gate = sigmoid(&(&sgn * &mag)?);
        let gated = val.unsqueeze(1)?.broadcast_mul(&gate)?;
        let x_ct = gnorm(&gated, &nc_w)?
            .reshape((1, hc * hidden))?
            .transpose(0, 1)?
            .contiguous()?;
        let padded = Tensor::cat(&[&ple_cs0, &x_ct], 1)?;
        let cs_exp = padded.narrow(1, 1, 9)?.contiguous()?;
        let mut acc = (padded
            .narrow(1, 0, 1)?
            .broadcast_mul(&ple_cw.narrow(1, 0, 1)?)?)
        .add(
            &padded
                .narrow(1, 3, 1)?
                .broadcast_mul(&ple_cw.narrow(1, 1, 1)?)?,
        )?;
        acc = acc
            .add(
                &padded
                    .narrow(1, 6, 1)?
                    .broadcast_mul(&ple_cw.narrow(1, 2, 1)?)?,
            )?
            .add(
                &padded
                    .narrow(1, 9, 1)?
                    .broadcast_mul(&ple_cw.narrow(1, 3, 1)?)?,
            )?;
        let conv_out = (&acc * sigmoid(&acc))?
            .transpose(0, 1)?
            .reshape((1, hc, hidden))?;
        let ple_exp = ((&res_hc + &gated)? + &conv_out)?;
        let ple_cs_gpu = on(&ple_cs0)?;
        let ple_got = ple_post_1(
            &on(&res_hc)?,
            &on(&key_raw)?,
            &on(&val)?,
            &on(&nk_w)?,
            &on(&nq_w)?,
            &on(&nc_w)?,
            &on(&ple_cw)?,
            &ple_cs_gpu,
            &ple_cs_gpu,
            eps,
        )?;
        assert!(max_difference(&cs_exp, &ple_cs_gpu) < 1e-4);
        assert!(max_difference(&ple_exp, &ple_got) < 1e-4);

        // 5. QSA pool step + dense few-query SDPA
        let (kpool, idx_dim, half) = (4usize, 64usize, 16usize);
        let tail_buf = Tensor::zeros((kpool, idx_dim), DType::F16, &gpu)?;
        let pooled_buf = Tensor::zeros((4, idx_dim), DType::F16, &gpu)?;
        let k_norm = random(&[idx_dim], 101, 1.0);
        let cos = random(&[1, half], 102, 1.0);
        let sin = random(&[1, half], 103, 1.0);
        let mut raw_rows = Vec::new();
        for r in 0..kpool {
            let row = random(&[1, idx_dim], 110 + r as u64, 1.0);
            qsa_pool_step(
                &on(&row)?,
                &tail_buf,
                &pooled_buf,
                &on(&k_norm)?,
                &on(&cos)?,
                &on(&sin)?,
                r,
                kpool,
                1,
                eps,
            )?;
            raw_rows.push(row.to_dtype(DType::F16)?.to_dtype(DType::F32)?);
        }
        let mean = Tensor::cat(&raw_rows, 0)?.mean(0)?.unsqueeze(0)?;
        let var = (&mean * &mean)?.mean_keepdim(D::Minus1)?;
        let normed = mean
            .broadcast_div(&(var + eps as f64)?.sqrt()?)?
            .broadcast_mul(&k_norm.unsqueeze(0)?)?
            .reshape((1, 1, 1, idx_dim))?;
        let rot =
            candle_nn::rotary_emb::rope(&normed.narrow(3, 0, 2 * half)?.contiguous()?, &cos, &sin)?;
        let pool_exp = Tensor::cat(&[&rot, &normed.narrow(3, 2 * half, idx_dim - 2 * half)?], 3)?
            .reshape((1, idx_dim))?
            .to_dtype(DType::F16)?
            .to_dtype(DType::F32)?;
        assert!(max_difference(&pool_exp, &pooled_buf.narrow(0, 1, 1)?) < 2e-3);

        let (heads, kv_heads, dim, queries, first_rank, kv_start) =
            (8usize, 2usize, 64usize, 3usize, 140usize, 5usize);
        let scale = 1.0 / (dim as f32).sqrt();
        let q = random(&[1, heads, queries, dim], 121, 1.0);
        let k = random(&[1, kv_heads, 200, dim], 122, 1.0).to_dtype(DType::F16)?;
        let v = random(&[1, kv_heads, 200, dim], 123, 1.0).to_dtype(DType::F16)?;
        let got_dense = qsa_dense_few(&on(&q)?, &on(&k)?, &on(&v)?, kv_start, first_rank, scale)?;
        let mut exp_q = Vec::new();
        for qi in 0..queries {
            let len = first_rank + qi + 1;
            let ks = k
                .narrow(2, kv_start, len)?
                .to_dtype(DType::F32)?
                .unsqueeze(2)?
                .expand((1, kv_heads, heads / kv_heads, len, dim))?
                .reshape((1, heads, len, dim))?
                .contiguous()?;
            let vs = v
                .narrow(2, kv_start, len)?
                .to_dtype(DType::F32)?
                .unsqueeze(2)?
                .expand((1, kv_heads, heads / kv_heads, len, dim))?
                .reshape((1, heads, len, dim))?
                .contiguous()?;
            let w = candle_nn::ops::softmax_last_dim(
                &(q.narrow(2, qi, 1)?.matmul(&ks.transpose(2, 3)?)? * scale as f64)?,
            )?;
            exp_q.push(w.matmul(&vs)?);
        }
        assert!(max_difference(&Tensor::cat(&exp_q, 2)?, &got_dense) < 2e-4);

        // 6. Q4ActQ8 + __dp4a projections and MoE experts against dequantized reference
        for (dtype, cols) in [
            (GgmlDType::Q4K, 512usize),
            (GgmlDType::Q6K, 512usize),
            (GgmlDType::Q8_0, 544usize),
        ] {
            let (w0, r0) = quantized(&[37, cols], dtype, 131, &gpu);
            let (w1, r1) = quantized(&[19, cols], dtype, 132, &gpu);
            let (w2, r2) = quantized(&[15, cols], dtype, 133, &gpu);
            let ba = random(&[11, cols], 134, 0.3).to_dtype(DType::BF16)?;
            for t in [1usize, 4] {
                let wide = random(&[t, cols + 16], 135 + t as u64, 0.5);
                let x_cpu = wide.narrow(1, 16, cols)?.contiguous()?;
                let x_slice = on(&wide)?.narrow(1, 16, cols)?;
                let exp0 = x_cpu.matmul(&r0.t()?)?;
                let got0 = qmatvec_dp4a(&x_slice, &w0)?;
                assert!(
                    max_difference(&exp0, &got0) < 4e-2,
                    "{dtype:?} dp4a qmatvec"
                );

                let (got_q, got_ba) = qmatvec_ba_dp4a(&x_slice, &w0, &on(&ba)?)?;
                let exp_ba = x_cpu.matmul(&ba.to_dtype(DType::F32)?.t()?)?;
                assert!(
                    max_difference(&exp0, &got_q) < 4e-2,
                    "{dtype:?} dp4a qmatvec_ba"
                );
                assert!(max_difference(&exp_ba, &got_ba) < 2e-3);

                let (g0, g1, g2, g3, g4) =
                    qmatvec5_dp4a(&x_slice, &w0, &w1, Some(&w2), Some(&w1), Some(&w2))?;
                assert!(max_difference(&exp0, &g0) < 4e-2);
                assert!(max_difference(&x_cpu.matmul(&r1.t()?)?, &g1) < 4e-2);
                assert!(max_difference(&x_cpu.matmul(&r2.t()?)?, &g2.unwrap()) < 4e-2);
                assert!(max_difference(&x_cpu.matmul(&r1.t()?)?, &g3.unwrap()) < 4e-2);
                assert!(max_difference(&x_cpu.matmul(&r2.t()?)?, &g4.unwrap()) < 4e-2);
            }
        }
        // Zero-tail-wave 257-row F32 router matvec check.
        {
            let w257 = random(&[257, 512], 139, 0.3);
            let x2 = random(&[2, 512], 140, 0.5);
            let exp257 = x2.matmul(&w257.t()?)?;
            let got257 = f32_matvec(&on(&x2)?, &on(&w257)?)?;
            assert!(max_difference(&exp257, &got257) < 2e-4);
        }
        for (up_dt, dn_dt) in [
            (GgmlDType::Q4K, GgmlDType::Q6K),
            (GgmlDType::Q8_0, GgmlDType::Q8_0),
        ] {
            let (experts, hid, ffn, top_k) = (4usize, 512usize, 256usize, 2usize);
            let (gate, _) = quantized(&[experts, ffn, hid], up_dt, 141, &gpu);
            let (up, _) = quantized(&[experts, ffn, hid], up_dt, 142, &gpu);
            let (down, _) = quantized(&[experts, hid, ffn], dn_dt, 143, &gpu);
            let (sg, _) = quantized(&[ffn, hid], up_dt, 144, &gpu);
            let (su, _) = quantized(&[ffn, hid], up_dt, 145, &gpu);
            let (sd, _) = quantized(&[hid, ffn], dn_dt, 146, &gpu);
            let x_gpu = on(&random(&[2, hid], 147, 0.08))?;
            let ids = Tensor::from_vec(vec![1u32, 3, 0, 2], (2, top_k), &gpu)?;
            let rw = on(&random(&[2, top_k], 148, 0.5))?;
            let logits = on(&random(&[2, 5], 149, 1.0))?;
            let (act_ref, sh_ref) =
                moe_gate_up_with_shared(&x_gpu, Some(&ids), &gate, &up, Some((&sg, &su)), ffn)?;
            let out_ref = moe_down_mix(
                &act_ref,
                &ids,
                &rw,
                &down,
                hid,
                Some(SharedDown {
                    act: sh_ref.as_ref().unwrap(),
                    down: &sd,
                    logits: &logits,
                    logit_column: 4,
                }),
            )?;
            let (act_dp, sh_dp) = moe_gate_up_with_shared_dp4a(
                &x_gpu,
                Some(&ids),
                &gate,
                &up,
                Some((&sg, &su)),
                ffn,
            )?;
            assert!(
                max_difference(&act_ref.to_device(&Device::Cpu)?, &act_dp) < 1.5e-2,
                "{up_dt:?} dp4a moe_gate_up"
            );
            assert!(
                max_difference(
                    &sh_ref.as_ref().unwrap().to_device(&Device::Cpu)?,
                    sh_dp.as_ref().unwrap()
                ) < 1.5e-2,
                "{up_dt:?} dp4a shared gate_up"
            );
            let out_dp = moe_down_mix_dp4a(
                &act_dp,
                &ids,
                &rw,
                &down,
                hid,
                Some(SharedDown {
                    act: sh_dp.as_ref().unwrap(),
                    down: &sd,
                    logits: &logits,
                    logit_column: 4,
                }),
            )?;
            let diff = max_difference(&out_ref.to_device(&Device::Cpu)?, &out_dp);
            assert!(
                diff < 2.5e-2,
                "{up_dt:?}/{dn_dt:?} dp4a moe_down_mix: {diff}"
            );
        }
        Ok(())
    }
}
