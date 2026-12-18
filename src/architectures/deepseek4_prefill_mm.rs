//! Native llama.cpp-style prefill. Pinned core/complete MIT notice in adjacent
//! shader, revision de5122d879d00d2895c36be7e0cee94105aeeabd. No decode cutover.
//! Indexed dispatches bind <=12 checked expert/kind banks; grid.z selects the
//! inline record, not a copied packed layer. Only validated GPU route/map pairs
//! supply counts/canonical IDs. Zero/tail groups exit uniformly before barriers.
//! Component qualification uses distinct18x3 banks, counts33/31/1, and the same
//! half precision bounds for M5 tensor and portable branches. Qualified M5 default.
/*
MIT License
Copyright (c) 2023-2026 The ggml authors
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
use super::*;
use candle_core::backend::BackendStorage;
use candle_core::{DType, Device, MetalStorage, Shape, Storage};
use candle_metal_kernels::metal::{Buffer, ComputePipeline};
use objc2_metal::{
    MTLCompileOptions, MTLComputePipelineState, MTLDevice, MTLGPUFamily, MTLLanguageVersion,
    MTLMathFloatingPointFunctions, MTLMathMode, MTLResource, MTLSize,
};
use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

// One production default, shared by release and tests; no environment switch.
pub(crate) const QUALIFIED_M5_PREFILL_DEFAULT: bool = true;
thread_local! {
    static ACTIVE: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
    static OVERRIDE: std::cell::Cell<Option<bool>> = const {std::cell::Cell::new(None)};
    static COUNTS: std::cell::Cell<[u64;3]> = const {std::cell::Cell::new([0;3])};
}
#[cfg(test)]
thread_local! {static PORTABLE_TEST: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};}
pub(crate) fn active() -> bool {
    ACTIVE.with(|v| v.get())
}
pub(crate) fn requested() -> bool {
    OVERRIDE
        .with(|v| v.get())
        .unwrap_or(QUALIFIED_M5_PREFILL_DEFAULT)
}
#[cfg(test)]
pub(crate) fn counts() -> [u64; 3] {
    COUNTS.with(|v| v.get())
}
fn count(i: usize) {
    COUNTS.with(|v| {
        let mut c = v.get();
        c[i] += 1;
        v.set(c);
    });
}
pub(crate) struct Scope {
    previous: bool,
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
}
impl Scope {
    pub(crate) fn enter(device: &Device, prefill: bool) -> Self {
        let enabled = prefill
            && requested()
            && device
                .as_metal_device()
                .ok()
                .is_some_and(|d| qualified_device(d) && pipelines(d).is_ok());
        Self {
            previous: ACTIVE.with(|v| v.replace(enabled)),
            _thread: std::marker::PhantomData,
        }
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        ACTIVE.with(|v| v.set(self.previous));
    }
}
#[cfg(test)]
pub(crate) struct TestScope {
    previous: Option<bool>,
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
}
#[cfg(test)]
impl TestScope {
    // None=no override, Some(false)=explicit accepted OLD, Some(true)=candidate.
    pub(crate) fn new(value: Option<bool>) -> Self {
        Self {
            previous: OVERRIDE.with(|v| v.replace(value)),
            _thread: std::marker::PhantomData,
        }
    }
}
#[cfg(test)]
impl Drop for TestScope {
    fn drop(&mut self) {
        OVERRIDE.with(|v| v.set(self.previous));
    }
}
#[derive(Clone)]
struct Pipelines {
    iq1: ComputePipeline,
    route: ComputePipeline,
    map: ComputePipeline,
    combine: ComputePipeline,
    /// Dense V4.1 formats: Q5_K, IQ1_M, IQ2_XXS, IQ2_XS, IQ1_S, Q8_0, Q2_K.
    packed: [ComputePipeline; 7],
    /// Expert-indexed variants of `packed`, same order.
    experts: [ComputePipeline; 7],
    /// Fused BF16-rounding Q8_0 dense prefill matmul.
    q8_dense_bf16: ComputePipeline,
    /// Fused Q8_0 gate + up + BF16 clamped SwiGLU dense prefill matmul.
    q8_dense_pair_swiglu_bf16: ComputePipeline,
    /// Fused Q8_0 grouped prefill matmul with direct token-major BF16 output.
    q8_grouped_bf16: ComputePipeline,
    /// 16-row half-tile Q2_K expert prefill matmul (count <= 16).
    q2k_experts_16: ComputePipeline,
    /// Fused Q2_K routed-expert gate + up + clamped SwiGLU (32-row & 16-row).
    q2k_experts_gu_swiglu: ComputePipeline,
    q2k_experts_gu_swiglu_16: ComputePipeline,
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "Records the selected backend for test evidence.")
    )]
    tensor: bool,
}
type PipelineCache =
    HashMap<(candle_core::metal_backend::DeviceId, bool), std::result::Result<Pipelines, String>>;
static CACHE: LazyLock<Mutex<PipelineCache>> = LazyLock::new(|| Mutex::new(HashMap::new()));

#[derive(Clone)]
struct K64Pipelines {
    cast_f32_f16: ComputePipeline,
    transpose_cast_grouped_f32_f16: ComputePipeline,
    gather_f32_f16: ComputePipeline,
    /// `[m16, m32, m64, m128]`
    q8_dense: [ComputePipeline; 4],
    q8_dense_bf16: [ComputePipeline; 4],
    q8_dense_bf16_f16out: [ComputePipeline; 4],
    q8_pair_swiglu_bf16: [ComputePipeline; 4],
    q8_pair_swiglu_bf16_f16out: [ComputePipeline; 4],
    /// `[b16, b32, b64, b128, b192]`
    q2k_down: [ComputePipeline; 5],
    q2k_down_bf16: [ComputePipeline; 5],
    q2k_pair: [ComputePipeline; 5],
    q2k_pair_f16out: [ComputePipeline; 5],
    q2k_down_tiny: ComputePipeline,
    q2k_down_tiny_bf16: ComputePipeline,
    q2k_pair_tiny: ComputePipeline,
    q2k_pair_f16out_tiny: ComputePipeline,
}
type K64Cache =
    HashMap<candle_core::metal_backend::DeviceId, std::result::Result<K64Pipelines, String>>;
static K64_CACHE: LazyLock<Mutex<K64Cache>> = LazyLock::new(|| Mutex::new(HashMap::new()));

fn k64_pipelines(device: &candle_core::MetalDevice) -> Result<K64Pipelines> {
    #[cfg(test)]
    if PORTABLE_TEST.with(|v| v.get()) {
        anyhow::bail!("k64 disabled in portable test");
    }
    anyhow::ensure!(
        qualified_device(device)
            && device.metal_device().as_ref().maxThreadgroupMemoryLength() >= 16384,
        "k64 prefill requires Apple10/Metal4 with >=16 KiB threadgroup memory"
    );
    let mut cache = K64_CACHE
        .lock()
        .map_err(|_| anyhow::anyhow!("k64 prefill cache poisoned"))?;
    let result = cache.entry(device.id()).or_insert_with(|| {
        (|| -> Result<K64Pipelines> {
            let d = device.metal_device();
            let options = MTLCompileOptions::new();
            options.setLanguageVersion(MTLLanguageVersion::Version4_0);
            options.setMathMode(MTLMathMode::Fast);
            options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Fast);
            let lib = d
                .new_library_with_source(
                    include_str!("deepseek4_prefill_k64.metal"),
                    Some(&options),
                )
                .map_err(|e| anyhow::anyhow!("k64 prefill Metal compile: {e}"))?;
            let make = |name: &str, threads: usize| -> Result<ComputePipeline> {
                let f = lib
                    .get_function(name, None)
                    .map_err(|e| anyhow::anyhow!("{name}: {e}"))?;
                let p = d
                    .new_compute_pipeline_state_with_function(&f)
                    .map_err(|e| anyhow::anyhow!("{name}: {e}"))?;
                anyhow::ensure!(
                    p.as_ref().threadExecutionWidth() == 32
                        && p.max_total_threads_per_threadgroup() >= threads
                        && p.as_ref().staticThreadgroupMemoryLength()
                            <= d.as_ref().maxThreadgroupMemoryLength(),
                    "{name}: unsupported k64 geometry"
                );
                Ok(p)
            };
            Ok(K64Pipelines {
                cast_f32_f16: make("dinf_k64_cast_f32_f16", 128)?,
                transpose_cast_grouped_f32_f16: make(
                    "dinf_k64_transpose_cast_grouped_f32_f16",
                    128,
                )?,
                gather_f32_f16: make("dinf_k64_gather_f32_f16", 128)?,
                q8_dense: [
                    make("dinf_k64_q8_dense_m16", 128)?,
                    make("dinf_k64_q8_dense_m32", 128)?,
                    make("dinf_k64_q8_dense_m64", 128)?,
                    make("dinf_k64_q8_dense_m128", 128)?,
                ],
                q8_dense_bf16: [
                    make("dinf_k64_q8_dense_bf16_m16", 128)?,
                    make("dinf_k64_q8_dense_bf16_m32", 128)?,
                    make("dinf_k64_q8_dense_bf16_m64", 128)?,
                    make("dinf_k64_q8_dense_bf16_m128", 128)?,
                ],
                q8_dense_bf16_f16out: [
                    make("dinf_k64_q8_dense_bf16_f16out_m16", 128)?,
                    make("dinf_k64_q8_dense_bf16_f16out_m32", 128)?,
                    make("dinf_k64_q8_dense_bf16_f16out_m64", 128)?,
                    make("dinf_k64_q8_dense_bf16_f16out_m128", 128)?,
                ],
                q8_pair_swiglu_bf16: [
                    make("dinf_k64_q8_pair_swiglu_bf16_m16", 128)?,
                    make("dinf_k64_q8_pair_swiglu_bf16_m32", 128)?,
                    make("dinf_k64_q8_pair_swiglu_bf16_m64", 128)?,
                    make("dinf_k64_q8_pair_swiglu_bf16_m128", 128)?,
                ],
                q8_pair_swiglu_bf16_f16out: [
                    make("dinf_k64_q8_pair_swiglu_bf16_f16out_m16", 128)?,
                    make("dinf_k64_q8_pair_swiglu_bf16_f16out_m32", 128)?,
                    make("dinf_k64_q8_pair_swiglu_bf16_f16out_m64", 128)?,
                    make("dinf_k64_q8_pair_swiglu_bf16_f16out_m128", 128)?,
                ],
                q2k_down: [
                    make("dinf_k64_q2k_down_b16", 128)?,
                    make("dinf_k64_q2k_down_b32", 128)?,
                    make("dinf_k64_q2k_down_b64", 128)?,
                    make("dinf_k64_q2k_down_b128", 128)?,
                    make("dinf_k64_q2k_down_b192", 128)?,
                ],
                q2k_down_bf16: [
                    make("dinf_k64_q2k_down_bf16_b16", 128)?,
                    make("dinf_k64_q2k_down_bf16_b32", 128)?,
                    make("dinf_k64_q2k_down_bf16_b64", 128)?,
                    make("dinf_k64_q2k_down_bf16_b128", 128)?,
                    make("dinf_k64_q2k_down_bf16_b192", 128)?,
                ],
                q2k_pair: [
                    make("dinf_k64_q2k_pair_b16", 128)?,
                    make("dinf_k64_q2k_pair_b32", 128)?,
                    make("dinf_k64_q2k_pair_b64", 128)?,
                    make("dinf_k64_q2k_pair_b128", 128)?,
                    make("dinf_k64_q2k_pair_b192", 128)?,
                ],
                q2k_pair_f16out: [
                    make("dinf_k64_q2k_pair_f16out_b16", 128)?,
                    make("dinf_k64_q2k_pair_f16out_b32", 128)?,
                    make("dinf_k64_q2k_pair_f16out_b64", 128)?,
                    make("dinf_k64_q2k_pair_f16out_b128", 128)?,
                    make("dinf_k64_q2k_pair_f16out_b192", 128)?,
                ],
                q2k_down_tiny: make("dinf_k64_q2k_down_tiny", 128)?,
                q2k_down_tiny_bf16: make("dinf_k64_q2k_down_tiny_bf16", 128)?,
                q2k_pair_tiny: make("dinf_k64_q2k_pair_tiny", 128)?,
                q2k_pair_f16out_tiny: make("dinf_k64_q2k_pair_f16out_tiny", 128)?,
            })
        })()
        .map_err(|e| format!("{e:#}"))
    });
    result.clone().map_err(anyhow::Error::msg)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct K64DenseArgs {
    k_dim: u32,
    out_dim: u32,
    tokens: u32,
    row_bytes: u32,
    out_stride: u32,
    groups: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct K64GatherArgs {
    total_routes: u32,
    k_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct K64GroupedCastArgs {
    tokens: u32,
    groups: u32,
    k4: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct K64MoeArgs {
    k_dim: u32,
    out_dim: u32,
    row_bytes: u32,
    num_tiles: u32,
}

#[inline]
fn k64_m_bucket(tokens: usize, y_tiles: usize) -> (usize, usize) {
    if tokens >= 128 && tokens.div_ceil(128) * y_tiles >= 160 {
        (3, 128)
    } else if tokens >= 48 {
        (2, 64)
    } else if tokens >= 17 {
        (1, 32)
    } else {
        (0, 16)
    }
}

/// Cast contiguous 2D `[rows, k]` F32 input to F16 once (reusable across paired projections).
pub(crate) fn cast_f32_to_f16(input: &Tensor) -> Result<Option<Tensor>> {
    if !packed_requested()
        || !input.device().is_metal()
        || input.rank() != 2
        || input.dtype() != DType::F32
        || !input.is_contiguous()
    {
        return Ok(None);
    }
    let (rows, k) = input.dims2()?;
    if rows == 0 || k == 0 || !k.is_multiple_of(4) {
        return Ok(None);
    }
    let d = input.device().as_metal_device()?;
    let Ok(p) = k64_pipelines(d) else {
        return Ok(None);
    };
    let count4 = (rows * k) / 4;
    let src = operand(input, d, DType::F32, rows * k)?;
    let out = alloc_output(d, (rows, k), DType::F16)?;
    let dst = operand(&out, d, DType::F16, rows * k)?;
    let count4_u32 = count4 as u32;
    let e = d.command_encoder()?;
    let e = e.as_ref();
    e.set_compute_pipeline_state(&p.cast_f32_f16);
    e.set_input_buffer(0, Some(&src.0), src.1);
    e.set_output_buffer(1, Some(&dst.0), dst.1);
    e.set_bytes(2, &count4_u32);
    e.dispatch_thread_groups(
        MTLSize {
            width: count4.div_ceil(256),
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    Ok(Some(out))
}

fn ensure_f16_2d(
    d: &candle_core::MetalDevice,
    p: &K64Pipelines,
    input: &Tensor,
    rows: usize,
    k: usize,
) -> Result<Tensor> {
    if input.dtype() == DType::F16 {
        return Ok(input.clone());
    }
    let count4 = (rows * k) / 4;
    let src = operand(input, d, DType::F32, rows * k)?;
    let out = alloc_output(d, (rows, k), DType::F16)?;
    let dst = operand(&out, d, DType::F16, rows * k)?;
    let count4_u32 = count4 as u32;
    let e = d.command_encoder()?;
    let e = e.as_ref();
    e.set_compute_pipeline_state(&p.cast_f32_f16);
    e.set_input_buffer(0, Some(&src.0), src.1);
    e.set_output_buffer(1, Some(&dst.0), dst.1);
    e.set_bytes(2, &count4_u32);
    e.dispatch_thread_groups(
        MTLSize {
            width: count4.div_ceil(256),
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        },
    );
    Ok(out)
}

/// Split routed expert groups into the 6 K=64 buckets:
/// `(tiny_<=4, b16_5..16, b32_17..32, b64_33..64, b128_65..128, b192_129+)`.
struct Q2kBuckets {
    flat: Vec<u32>,
    is_identity: bool,
    tiny: Vec<u32>,
    b16: Vec<u32>,
    b32: Vec<u32>,
    b64: Vec<u32>,
    b128: Vec<u32>,
    b192: Vec<u32>,
}

fn build_q2k_buckets(rows: &[Vec<u32>], total: usize) -> Q2kBuckets {
    let mut flat = Vec::with_capacity(total);
    let mut is_identity = true;
    let mut tiny = Vec::new();
    let mut b16 = Vec::new();
    let mut b32 = Vec::new();
    let mut b64 = Vec::new();
    let mut b128 = Vec::new();
    let mut b192 = Vec::new();
    for (expert, r) in rows.iter().enumerate() {
        let base = flat.len() as u32;
        let count = r.len() as u32;
        if is_identity {
            for (i, &src) in r.iter().enumerate() {
                if src != base + i as u32 {
                    is_identity = false;
                    break;
                }
            }
        }
        flat.extend_from_slice(r);
        let mut done = 0u32;
        while done < count {
            let left = count - done;
            let e_u32 = expert as u32;
            if left <= 4 {
                tiny.extend([e_u32, base + done, left, 0u32]);
                done += left;
            } else if left <= 16 {
                b16.extend([e_u32, base + done, left, 0u32]);
                done += left;
            } else if left <= 32 {
                b32.extend([e_u32, base + done, left, 0u32]);
                done += left;
            } else if left <= 64 {
                b64.extend([e_u32, base + done, left, 0u32]);
                done += left;
            } else if left <= 128 {
                b128.extend([e_u32, base + done, left, 0u32]);
                done += left;
            } else {
                let take = left.min(192);
                b192.extend([e_u32, base + done, take, 0u32]);
                done += take;
            }
        }
    }
    Q2kBuckets {
        flat,
        is_identity,
        tiny,
        b16,
        b32,
        b64,
        b128,
        b192,
    }
}

fn gather_sorted_f16(
    d: &candle_core::MetalDevice,
    p: &K64Pipelines,
    input: &Tensor,
    buckets: &Q2kBuckets,
    total: usize,
    k: usize,
) -> Result<Tensor> {
    if buckets.is_identity && input.dim(0)? == total {
        return ensure_f16_2d(d, p, input, total, k);
    }
    let src = operand(input, d, DType::F32, input.dims()[0] * k)?;
    let rows_buf = d.new_buffer_with_data(&buckets.flat)?;
    let out = alloc_output(d, (total, k), DType::F16)?;
    let dst = operand(&out, d, DType::F16, total * k)?;
    let ga = K64GatherArgs {
        total_routes: total as u32,
        k_dim: k as u32,
    };
    let e = d.command_encoder()?;
    let e = e.as_ref();
    e.set_compute_pipeline_state(&p.gather_f32_f16);
    e.set_input_buffer(0, Some(&src.0), src.1);
    e.set_input_buffer(1, Some(&*rows_buf), 0);
    e.set_output_buffer(2, Some(&dst.0), dst.1);
    e.set_bytes(3, &ga);
    let cols8 = k.div_ceil(8);
    e.dispatch_thread_groups(
        MTLSize {
            width: cols8.div_ceil(32),
            height: total.div_ceil(4),
            depth: 1,
        },
        MTLSize {
            width: 32,
            height: 4,
            depth: 1,
        },
    );
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn dispatch_q2k_buckets(
    d: &candle_core::MetalDevice,
    pointers: &Buffer,
    sorted_in: &(Buffer, usize),
    out_buf: &(Buffer, usize),
    buckets: &Q2kBuckets,
    k: usize,
    m: usize,
    row_bytes: usize,
    tile_n: usize,
    tiny_pipe: &ComputePipeline,
    tile_pipes: &[ComputePipeline; 5],
) -> Result<()> {
    let tiny_buf = (!buckets.tiny.is_empty())
        .then(|| d.new_buffer_with_data(&buckets.tiny))
        .transpose()?;
    let tile_bufs: [Option<std::sync::Arc<Buffer>>; 5] = [
        (!buckets.b16.is_empty())
            .then(|| d.new_buffer_with_data(&buckets.b16))
            .transpose()?,
        (!buckets.b32.is_empty())
            .then(|| d.new_buffer_with_data(&buckets.b32))
            .transpose()?,
        (!buckets.b64.is_empty())
            .then(|| d.new_buffer_with_data(&buckets.b64))
            .transpose()?,
        (!buckets.b128.is_empty())
            .then(|| d.new_buffer_with_data(&buckets.b128))
            .transpose()?,
        (!buckets.b192.is_empty())
            .then(|| d.new_buffer_with_data(&buckets.b192))
            .transpose()?,
    ];
    let tile_counts = [
        buckets.b16.len() / 4,
        buckets.b32.len() / 4,
        buckets.b64.len() / 4,
        buckets.b128.len() / 4,
        buckets.b192.len() / 4,
    ];
    let e = d.command_encoder()?;
    let e = e.as_ref();
    e.set_output_buffer(2, Some(&out_buf.0), out_buf.1);
    if let Some(tb) = &tiny_buf {
        let ma = K64MoeArgs {
            k_dim: k as u32,
            out_dim: m as u32,
            row_bytes: row_bytes as u32,
            num_tiles: (buckets.tiny.len() / 4) as u32,
        };
        e.set_compute_pipeline_state(tiny_pipe);
        e.set_input_buffer(0, Some(pointers), 0);
        e.set_input_buffer(1, Some(&sorted_in.0), sorted_in.1);
        e.set_input_buffer(3, Some(&**tb), 0);
        e.set_bytes(4, &ma);
        e.dispatch_thread_groups(
            MTLSize {
                width: m.div_ceil(16),
                height: buckets.tiny.len() / 4,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }
    for i in 0..5 {
        if let Some(tb) = &tile_bufs[i] {
            let ma = K64MoeArgs {
                k_dim: k as u32,
                out_dim: m as u32,
                row_bytes: row_bytes as u32,
                num_tiles: tile_counts[i] as u32,
            };
            e.set_compute_pipeline_state(&tile_pipes[i]);
            e.set_input_buffer(0, Some(pointers), 0);
            e.set_input_buffer(1, Some(&sorted_in.0), sorted_in.1);
            e.set_input_buffer(3, Some(&**tb), 0);
            e.set_bytes(4, &ma);
            e.dispatch_thread_groups(
                MTLSize {
                    width: tile_counts[i],
                    height: m.div_ceil(tile_n),
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
        }
    }
    Ok(())
}
// Metal 4 requires macOS 26 (Darwin 25). Check before constructing options or
// sending newer selectors; even explicit requests cannot bypass this guard.
static METAL4_OS: LazyLock<bool> = LazyLock::new(|| {
    let mut release = [0u8; 256];
    let mut len = release.len();
    let status = unsafe {
        libc::sysctlbyname(
            c"kern.osrelease".as_ptr(),
            release.as_mut_ptr().cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    status == 0
        && std::str::from_utf8(&release[..len.min(release.len())])
            .ok()
            .and_then(|s| s.split('.').next()?.parse::<u32>().ok())
            .is_some_and(|major| major >= 25)
});
fn qualified_device(device: &candle_core::MetalDevice) -> bool {
    *METAL4_OS
        && device
            .metal_device()
            .as_ref()
            .supportsFamily(MTLGPUFamily::Apple10)
        && device.metal_device().as_ref().maxThreadgroupMemoryLength() >= 14336
}
fn pipelines(device: &candle_core::MetalDevice) -> Result<Pipelines> {
    anyhow::ensure!(
        qualified_device(device),
        "prefill requires qualified Apple10/Metal4 device"
    );
    let prefer_tensor = true;
    #[cfg(test)]
    let prefer_tensor = prefer_tensor && !PORTABLE_TEST.with(|v| v.get());
    if prefer_tensor && let Ok(p) = pipeline_variant(device, true) {
        return Ok(p);
    }
    pipeline_variant(device, false)
}
fn pipeline_variant(device: &candle_core::MetalDevice, tensor: bool) -> Result<Pipelines> {
    anyhow::ensure!(
        qualified_device(device),
        "prefill requires qualified Apple10/Metal4 device"
    );
    let mut cache = CACHE
        .lock()
        .map_err(|_| anyhow::anyhow!("prefill cache poisoned"))?;
    let result = cache.entry((device.id(), tensor)).or_insert_with(|| {
        (|| -> Result<Pipelines> {
            let d = device.metal_device();
            anyhow::ensure!(
                d.as_ref().supportsFamily(MTLGPUFamily::Apple7)
                    && d.as_ref().maxThreadgroupMemoryLength() >= 14336,
                "prefill SIMD matrix unsupported"
            );
            let options = MTLCompileOptions::new();
            options.setLanguageVersion(MTLLanguageVersion::Version4_0);
            options.setMathMode(MTLMathMode::Safe);
            options.setMathFloatingPointFunctions(MTLMathFloatingPointFunctions::Precise);
            let source = format!(
                "{}\n{}\n{}",
                if tensor {
                    "#define DINF_PREFILL_TENSOR 1"
                } else {
                    ""
                },
                super::metal::iq1_reuse_base_msl(),
                include_str!("deepseek4_prefill_mm.metal")
            );
            let lib = d
                .new_library_with_source(&source, Some(&options))
                .map_err(|e| anyhow::anyhow!("prefill Metal compile: {e}"))?;
            let make = |name: &str, threads: usize| -> Result<ComputePipeline> {
                let f = lib
                    .get_function(name, None)
                    .map_err(|e| anyhow::anyhow!("{name}: {e}"))?;
                let p = d
                    .new_compute_pipeline_state_with_function(&f)
                    .map_err(|e| anyhow::anyhow!("{name}: {e}"))?;
                anyhow::ensure!(
                    p.as_ref().threadExecutionWidth() == 32
                        && p.max_total_threads_per_threadgroup() >= threads
                        && p.as_ref().staticThreadgroupMemoryLength()
                            <= d.as_ref().maxThreadgroupMemoryLength(),
                    "{name}: unsupported geometry"
                );
                Ok(p)
            };
            Ok(Pipelines {
                iq1: make("dinf_prefill_iq1_mm", 128)?,
                route: make("dinf_prefill_route", 512)?,
                map: make("dinf_prefill_map", 128)?,
                combine: make("dinf_prefill_combine", 128)?,
                packed: [
                    make("dinf_prefill_q5k_dense", 128)?,
                    make("dinf_prefill_iq1m_dense", 128)?,
                    make("dinf_prefill_iq2xxs_dense", 128)?,
                    make("dinf_prefill_iq2xs_dense", 128)?,
                    make("dinf_prefill_iq1s_dense", 128)?,
                    make("dinf_prefill_q8_dense", 128)?,
                    make("dinf_prefill_q2k_dense", 128)?,
                ],
                experts: [
                    make("dinf_prefill_q5k_experts", 128)?,
                    make("dinf_prefill_iq1m_experts", 128)?,
                    make("dinf_prefill_iq2xxs_experts", 128)?,
                    make("dinf_prefill_iq2xs_experts", 128)?,
                    make("dinf_prefill_iq1s_experts", 128)?,
                    make("dinf_prefill_q8_experts", 128)?,
                    make("dinf_prefill_q2k_experts", 128)?,
                ],
                q8_dense_bf16: make("dinf_prefill_q8_dense_bf16", 128)?,
                q8_dense_pair_swiglu_bf16: make("dinf_prefill_q8_dense_pair_swiglu_bf16", 128)?,
                q8_grouped_bf16: make("dinf_prefill_q8_grouped_bf16", 128)?,
                q2k_experts_16: make("dinf_prefill_q2k_experts_16", 128)?,
                q2k_experts_gu_swiglu: make("dinf_prefill_q2k_experts_gu_swiglu", 128)?,
                q2k_experts_gu_swiglu_16: make("dinf_prefill_q2k_experts_gu_swiglu_16", 128)?,
                tensor,
            })
        })()
        .map_err(|e| format!("{e:#}"))
    });
    result.clone().map_err(anyhow::Error::msg)
}
fn actual(buffer: &Buffer, d: &candle_core::MetalDevice) -> bool {
    std::ptr::eq(buffer.as_ref().device().as_ref(), d.metal_device().as_ref())
}
fn operand(
    t: &Tensor,
    d: &candle_core::MetalDevice,
    dtype: DType,
    elements: usize,
) -> Result<(Buffer, usize)> {
    let (s, l) = t.storage_and_layout();
    let Storage::Metal(s) = &*s else {
        anyhow::bail!("prefill operand requires Metal")
    };
    anyhow::ensure!(
        t.dtype() == dtype
            && s.dtype() == dtype
            && s.device().id() == d.id()
            && actual(s.buffer(), d),
        "prefill operand device/dtype mismatch"
    );
    let offset = grouped_iq1_span(l, dtype, elements, s.buffer().length())?;
    anyhow::ensure!(
        dtype != DType::U8 || offset % 2 == 0,
        "prefill unaligned packed weight"
    );
    Ok((s.buffer().clone(), offset))
}
/// Allocate an output tensor for prefill kernels:
/// 1. Reuse or allocate a `StorageModePrivate` scratch buffer when an active
///    [`PrefillScratchScope`] covers the requested size.
/// 2. Otherwise allocate an exact-size `StorageModePrivate` buffer when
///    [`bounded_prefill_output`] is active or the output exceeds 64 MiB.
/// 3. Otherwise use Candle's pooled shared Metal buffer allocator.
fn alloc_output(
    d: &candle_core::MetalDevice,
    shape: (usize, usize),
    dtype: DType,
) -> Result<Tensor> {
    let elements = shape
        .0
        .checked_mul(shape.1)
        .context("prefill output overflow")?;
    let bytes = elements
        .checked_mul(dtype.size_in_bytes())
        .context("prefill output bytes overflow")?;
    let b = if let Some(cached) =
        try_alloc_prefill_scratch(d, elements, dtype, "dinf-llama-prefill")?
    {
        cached
    } else if crate::architectures::deepseek4_qmatmul::bounded_prefill_output(d)
        || bytes > 64 * 1024 * 1024
    {
        d.new_private_buffer(elements, dtype, "dinf-llama-prefill")?
    } else {
        d.new_buffer(elements, dtype, "dinf-llama-prefill")?
    };
    anyhow::ensure!(
        actual(&b, d) && b.length() >= bytes,
        "prefill output span/device"
    );
    Ok(Tensor::from((
        Storage::Metal(MetalStorage::new(b, d.clone(), elements, dtype)),
        Shape::from(shape),
    )))
}

#[cfg(test)]
fn private(d: &candle_core::MetalDevice, shape: (usize, usize), dtype: DType) -> Result<Tensor> {
    alloc_output(d, shape, dtype)
}

thread_local! {
    static PREFILL_SCRATCH: std::cell::RefCell<
        Option<(
            candle_core::metal_backend::DeviceId,
            Vec<std::sync::Arc<Buffer>>,
        )>,
    > = const { std::cell::RefCell::new(None) };
}

/// Scoped RAII scratch pool for large ephemeral `StorageModePrivate` prefill
/// activations across all layers of one macro-chunk. Survives per-layer router
/// readbacks (which sweep Candle's built-in pool) so multi-hundred-MiB MoE and
/// attention buffers are allocated once on layer 0 and reused across layers
/// `1..N` with zero kernel VM churn, then released immediately on scope exit.
pub(crate) struct PrefillScratchScope {
    previous: Option<(
        candle_core::metal_backend::DeviceId,
        Vec<std::sync::Arc<Buffer>>,
    )>,
    _nosend: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl PrefillScratchScope {
    pub(crate) fn enter(device: &candle_core::Device) -> Result<Self> {
        let next = if device.is_metal() {
            Some((device.as_metal_device()?.id(), Vec::with_capacity(24)))
        } else {
            None
        };
        let previous =
            PREFILL_SCRATCH.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), next));
        Ok(Self {
            previous,
            _nosend: std::marker::PhantomData,
        })
    }
}

impl Drop for PrefillScratchScope {
    fn drop(&mut self) {
        let prev = self.previous.take();
        PREFILL_SCRATCH.with(|cell| {
            *cell.borrow_mut() = prev;
        });
    }
}

/// Reuse or allocate a `StorageModePrivate` scratch buffer inside an active
/// [`PrefillScratchScope`] for ephemeral buffers `>= 16 MiB` (up to 64 cached
/// buffers; reuses idle buffers up to `+max(25%, 4 MiB)`, capped at
/// `bytes.next_power_of_two()` when `bounded_prefill_output` is active).
pub(crate) fn try_alloc_prefill_scratch(
    d: &candle_core::MetalDevice,
    elements: usize,
    dtype: DType,
    label: &str,
) -> Result<Option<std::sync::Arc<Buffer>>> {
    const MIN_SCRATCH_BYTES: usize = 16 * 1024 * 1024;
    const MAX_SCRATCH_BUFFERS: usize = 64;
    let bytes = elements
        .checked_mul(dtype.size_in_bytes())
        .context("prefill scratch size overflow")?;
    if bytes < MIN_SCRATCH_BYTES {
        return Ok(None);
    }
    let slack = bytes.saturating_add((bytes >> 2).max(4 * 1024 * 1024));
    let max_fit = if crate::architectures::deepseek4_qmatmul::bounded_prefill_output(d) {
        bytes
            .checked_next_power_of_two()
            .map_or(bytes, |p2| slack.min(p2))
    } else {
        slack
    };
    let mut should_insert = false;
    let hit = PREFILL_SCRATCH.with(|cell| {
        let guard = cell.borrow();
        let (dev_id, bufs) = guard.as_ref()?;
        if *dev_id != d.id() {
            return None;
        }
        let mut best: Option<(usize, usize)> = None;
        for (idx, buf) in bufs.iter().enumerate() {
            let len = buf.length();
            if len >= bytes
                && len <= max_fit
                && std::sync::Arc::strong_count(buf) == 1
                && best.is_none_or(|(_, best_len)| len < best_len)
            {
                best = Some((idx, len));
            }
        }
        if let Some((idx, _)) = best {
            return Some(std::sync::Arc::clone(&bufs[idx]));
        }
        should_insert = bufs.len() < MAX_SCRATCH_BUFFERS;
        None
    });
    if hit.is_some() {
        return Ok(hit);
    }
    if !should_insert {
        return Ok(None);
    }
    let fresh = d.new_private_buffer(elements, dtype, label)?;
    PREFILL_SCRATCH.with(|cell| {
        if let Some((dev_id, bufs)) = cell.borrow_mut().as_mut()
            && *dev_id == d.id()
            && bufs.len() < MAX_SCRATCH_BUFFERS
        {
            bufs.push(std::sync::Arc::clone(&fresh));
        }
    });
    Ok(Some(fresh))
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Args {
    k: u32,
    m: u32,
    n: u32,
    row_bytes: u32,
    mode: u32,
    expert: u32,
    kind: u32,
    stride: u32,
}
// Output registration occurs once per whole phase; re-registering for every
// expert would impose buffer-wide WAW ordering on disjoint canonical rows.
fn encode(
    e: &candle_metal_kernels::metal::ComputeCommandEncoder,
    p: &ComputePipeline,
    w: &(Buffer, usize),
    x: &(Buffer, usize),
    map: &(Buffer, usize),
    a: Args,
    n: usize,
) {
    e.set_compute_pipeline_state(p);
    e.set_input_buffer(0, Some(&w.0), w.1);
    e.set_input_buffer(1, Some(&x.0), x.1);
    e.set_input_buffer(3, Some(&map.0), map.1);
    e.set_bytes(4, &a);
    e.set_input_buffer(5, Some(&w.0), w.1);
    e.dispatch_thread_groups(
        MTLSize {
            width: (a.m as usize).div_ceil(64),
            height: n.div_ceil(32),
            depth: 1,
        },
        MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
}
pub(crate) fn dense(weights: &Tensor, input: &Tensor, k: usize, m: usize) -> Result<Tensor> {
    let d = input.device().as_metal_device()?;
    if k.is_multiple_of(64)
        && let Some(out) = dense_q8_k64(weights, input, k, m)?
    {
        count(1);
        return Ok(out);
    }
    let p = pipelines(d)?;
    anyhow::ensure!(
        input.rank() == 2
            && input.dims()[1] == k
            && (2..=8192).contains(&input.dims()[0])
            && k > 0
            && k.is_multiple_of(32)
            && m > 0
            && m <= 131072
            && k <= 65536,
        "prefill Q8 geometry"
    );
    let n = input.dims()[0];
    let x = operand(input, d, DType::F32, n * k)?;
    let w = operand(weights, d, DType::U8, m * (k / 32 * 34))?;
    let out = alloc_output(d, (n, m), DType::F32)?;
    let y = operand(&out, d, DType::F32, n * m)?;
    let a = Args {
        k: k as u32,
        m: m as u32,
        n: n as u32,
        row_bytes: (k / 32 * 34) as u32,
        mode: 0,
        expert: 0,
        kind: 0,
        stride: 0,
    };
    let e = d.command_encoder()?;
    e.as_ref().set_output_buffer(2, Some(&y.0), y.1);
    encode(e.as_ref(), &p.packed[5], &w, &x, &w, a, n);
    count(1);
    Ok(out)
}
/// Tiled prompt matmul for the packed V4.1 Coder formats. Returns `None`
/// before enqueueing anything when the device, format or geometry is not
/// supported, so callers keep their row path. Rows never interact: each
/// output element sums K in one fixed order for any row count.
pub(crate) fn dense_packed(
    weights: &Tensor,
    input: &Tensor,
    dtype: DeepSeek4DType,
    k: usize,
    m: usize,
) -> Result<Option<Tensor>> {
    let Some(index) = packed_index(dtype) else {
        return Ok(None);
    };
    if !packed_requested()
        || !input.device().is_metal()
        || input.rank() != 2
        || input.dtype() != DType::F32
        || !input.is_contiguous()
        || input.dims()[1] != k
        || !(1..=8192).contains(&input.dims()[0])
        || k == 0
        || !k.is_multiple_of(if dtype == DeepSeek4DType::Q8_0 {
            32
        } else {
            256
        })
        || k > 65536
        || m == 0
        || m > 131072
    {
        return Ok(None);
    }
    let d = input.device().as_metal_device()?;
    if !qualified_device(d) {
        return Ok(None);
    }
    let Ok(p) = pipelines(d) else {
        return Ok(None);
    };
    let row_bytes = weight_byte_len(dtype, 1, k)?;
    let n = input.dims()[0];
    let x = operand(input, d, DType::F32, n * k)?;
    let w = operand(weights, d, DType::U8, m * row_bytes)?;
    if dtype == DeepSeek4DType::Q2K && !w.1.is_multiple_of(4) {
        return Ok(None);
    }
    let out = alloc_output(d, (n, m), DType::F32)?;
    let y = operand(&out, d, DType::F32, n * m)?;
    let a = Args {
        k: k as u32,
        m: m as u32,
        n: n as u32,
        row_bytes: row_bytes as u32,
        mode: 0,
        expert: 0,
        kind: 0,
        stride: 0,
    };
    let e = d.command_encoder()?;
    e.as_ref().set_output_buffer(2, Some(&y.0), y.1);
    encode(e.as_ref(), &p.packed[index], &w, &x, &w, a, n);
    Ok(Some(out))
}

/// Fused Q8_0 tiled prompt matmul with BF16 rounding in the store epilogue.
/// Accepts either F32 or pre-cast F16 input; uses Metal 4 K=64 double-buffered
/// kernels whenever `k % 64 == 0`.
pub(crate) fn dense_q8_bf16(
    weights: &Tensor,
    input: &Tensor,
    k: usize,
    m: usize,
) -> Result<Option<Tensor>> {
    dense_q8_bf16_impl(weights, input, k, m, false)
}

/// Same as [`dense_q8_bf16`] but writes BF16-rounded `DType::F16` output
/// directly for downstream K=64 projections (`out_a -> out_b`, etc.).
#[allow(dead_code)]
pub(crate) fn dense_q8_bf16_f16out(
    weights: &Tensor,
    input: &Tensor,
    k: usize,
    m: usize,
) -> Result<Option<Tensor>> {
    dense_q8_bf16_impl(weights, input, k, m, true)
}

/// Unrounded Q8_0 K=64 dense prompt matmul (e.g. Engram KV `[25600, 6144]`).
pub(crate) fn dense_q8_k64(
    weights: &Tensor,
    input: &Tensor,
    k: usize,
    m: usize,
) -> Result<Option<Tensor>> {
    if !packed_requested()
        || !input.device().is_metal()
        || input.rank() != 2
        || !matches!(input.dtype(), DType::F32 | DType::F16)
        || !input.is_contiguous()
        || input.dims()[1] != k
        || !(1..=8192).contains(&input.dims()[0])
        || k == 0
        || !k.is_multiple_of(64)
        || k > 65536
        || m == 0
        || m > 131072
    {
        return Ok(None);
    }
    let d = input.device().as_metal_device()?;
    let Ok(p) = k64_pipelines(d) else {
        return Ok(None);
    };
    let row_bytes = weight_byte_len(DeepSeek4DType::Q8_0, 1, k)?;
    let n = input.dims()[0];
    let x_f16 = ensure_f16_2d(d, &p, input, n, k)?;
    let x = operand(&x_f16, d, DType::F16, n * k)?;
    let w = operand(weights, d, DType::U8, m * row_bytes)?;
    let out = alloc_output(d, (n, m), DType::F32)?;
    let y = operand(&out, d, DType::F32, n * m)?;
    let (mb, tile_m) = k64_m_bucket(n, m.div_ceil(64));
    let a = K64DenseArgs {
        k_dim: k as u32,
        out_dim: m as u32,
        tokens: n as u32,
        row_bytes: row_bytes as u32,
        out_stride: m as u32,
        groups: 1,
    };
    let e = d.command_encoder()?;
    let e = e.as_ref();
    e.set_compute_pipeline_state(&p.q8_dense[mb]);
    e.set_input_buffer(0, Some(&w.0), w.1);
    e.set_input_buffer(1, Some(&x.0), x.1);
    e.set_output_buffer(2, Some(&y.0), y.1);
    e.set_bytes(3, &a);
    e.dispatch_thread_groups(
        MTLSize {
            width: n.div_ceil(tile_m),
            height: m.div_ceil(64),
            depth: 1,
        },
        MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    Ok(Some(out))
}

fn dense_q8_bf16_impl(
    weights: &Tensor,
    input: &Tensor,
    k: usize,
    m: usize,
    f16_out: bool,
) -> Result<Option<Tensor>> {
    if !packed_requested()
        || !input.device().is_metal()
        || input.rank() != 2
        || !matches!(input.dtype(), DType::F32 | DType::F16)
        || !input.is_contiguous()
        || input.dims()[1] != k
        || !(1..=8192).contains(&input.dims()[0])
        || k == 0
        || !k.is_multiple_of(32)
        || k > 65536
        || m == 0
        || m > 131072
    {
        return Ok(None);
    }
    let d = input.device().as_metal_device()?;
    if !qualified_device(d) {
        return Ok(None);
    }
    let row_bytes = weight_byte_len(DeepSeek4DType::Q8_0, 1, k)?;
    let n = input.dims()[0];
    if k.is_multiple_of(64)
        && let Ok(p) = k64_pipelines(d)
    {
        let x_f16 = ensure_f16_2d(d, &p, input, n, k)?;
        let x = operand(&x_f16, d, DType::F16, n * k)?;
        let w = operand(weights, d, DType::U8, m * row_bytes)?;
        let out_dtype = if f16_out { DType::F16 } else { DType::F32 };
        let out = alloc_output(d, (n, m), out_dtype)?;
        let y = operand(&out, d, out_dtype, n * m)?;
        let (mb, tile_m) = k64_m_bucket(n, m.div_ceil(64));
        let pipe = if f16_out {
            &p.q8_dense_bf16_f16out[mb]
        } else {
            &p.q8_dense_bf16[mb]
        };
        let a = K64DenseArgs {
            k_dim: k as u32,
            out_dim: m as u32,
            tokens: n as u32,
            row_bytes: row_bytes as u32,
            out_stride: m as u32,
            groups: 1,
        };
        let e = d.command_encoder()?;
        let e = e.as_ref();
        e.set_compute_pipeline_state(pipe);
        e.set_input_buffer(0, Some(&w.0), w.1);
        e.set_input_buffer(1, Some(&x.0), x.1);
        e.set_output_buffer(2, Some(&y.0), y.1);
        e.set_bytes(3, &a);
        e.dispatch_thread_groups(
            MTLSize {
                width: n.div_ceil(tile_m),
                height: m.div_ceil(64),
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        return Ok(Some(out));
    }
    if f16_out || input.dtype() != DType::F32 {
        return Ok(None);
    }
    let Ok(p) = pipelines(d) else {
        return Ok(None);
    };
    let x = operand(input, d, DType::F32, n * k)?;
    let w = operand(weights, d, DType::U8, m * row_bytes)?;
    let out = alloc_output(d, (n, m), DType::F32)?;
    let y = operand(&out, d, DType::F32, n * m)?;
    let a = Args {
        k: k as u32,
        m: m as u32,
        n: n as u32,
        row_bytes: row_bytes as u32,
        mode: 0,
        expert: 0,
        kind: 0,
        stride: 0,
    };
    let e = d.command_encoder()?;
    e.as_ref().set_output_buffer(2, Some(&y.0), y.1);
    encode(e.as_ref(), &p.q8_dense_bf16, &w, &x, &w, a, n);
    Ok(Some(out))
}

/// Fused Q8_0 `gate` + `up` + BF16 clamped SwiGLU tiled prompt matmul.
pub(crate) fn dense_q8_pair_swiglu_bf16(
    w_gate: &Tensor,
    w_up: &Tensor,
    input: &Tensor,
    k: usize,
    m: usize,
) -> Result<Option<Tensor>> {
    dense_q8_pair_swiglu_bf16_impl(w_gate, w_up, input, k, m, false)
}

/// Same as [`dense_q8_pair_swiglu_bf16`] returning `DType::F16` directly for `shared_down`.
pub(crate) fn dense_q8_pair_swiglu_bf16_f16out(
    w_gate: &Tensor,
    w_up: &Tensor,
    input: &Tensor,
    k: usize,
    m: usize,
) -> Result<Option<Tensor>> {
    dense_q8_pair_swiglu_bf16_impl(w_gate, w_up, input, k, m, true)
}

fn dense_q8_pair_swiglu_bf16_impl(
    w_gate: &Tensor,
    w_up: &Tensor,
    input: &Tensor,
    k: usize,
    m: usize,
    f16_out: bool,
) -> Result<Option<Tensor>> {
    if !packed_requested()
        || !input.device().is_metal()
        || input.rank() != 2
        || !matches!(input.dtype(), DType::F32 | DType::F16)
        || !input.is_contiguous()
        || input.dims()[1] != k
        || !(1..=8192).contains(&input.dims()[0])
        || k == 0
        || !k.is_multiple_of(32)
        || k > 65536
        || m == 0
        || m > 131072
    {
        return Ok(None);
    }
    let d = input.device().as_metal_device()?;
    if !qualified_device(d) {
        return Ok(None);
    }
    let row_bytes = weight_byte_len(DeepSeek4DType::Q8_0, 1, k)?;
    let n = input.dims()[0];
    if k.is_multiple_of(64)
        && let Ok(p) = k64_pipelines(d)
    {
        let x_f16 = ensure_f16_2d(d, &p, input, n, k)?;
        let x = operand(&x_f16, d, DType::F16, n * k)?;
        let wg = operand(w_gate, d, DType::U8, m * row_bytes)?;
        let wu = operand(w_up, d, DType::U8, m * row_bytes)?;
        let out_dtype = if f16_out { DType::F16 } else { DType::F32 };
        let out = alloc_output(d, (n, m), out_dtype)?;
        let y = operand(&out, d, out_dtype, n * m)?;
        let (mb, tile_m) = k64_m_bucket(n, m.div_ceil(32));
        let pipe = if f16_out {
            &p.q8_pair_swiglu_bf16_f16out[mb]
        } else {
            &p.q8_pair_swiglu_bf16[mb]
        };
        let a = K64DenseArgs {
            k_dim: k as u32,
            out_dim: m as u32,
            tokens: n as u32,
            row_bytes: row_bytes as u32,
            out_stride: m as u32,
            groups: 1,
        };
        let e = d.command_encoder()?;
        let e = e.as_ref();
        e.set_compute_pipeline_state(pipe);
        e.set_input_buffer(0, Some(&wg.0), wg.1);
        e.set_input_buffer(1, Some(&x.0), x.1);
        e.set_output_buffer(2, Some(&y.0), y.1);
        e.set_input_buffer(3, Some(&wu.0), wu.1);
        e.set_bytes(4, &a);
        e.dispatch_thread_groups(
            MTLSize {
                width: n.div_ceil(tile_m),
                height: m.div_ceil(32),
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        return Ok(Some(out));
    }
    if f16_out || input.dtype() != DType::F32 {
        return Ok(None);
    }
    let Ok(p) = pipelines(d) else {
        return Ok(None);
    };
    let x = operand(input, d, DType::F32, n * k)?;
    let wg = operand(w_gate, d, DType::U8, m * row_bytes)?;
    let wu = operand(w_up, d, DType::U8, m * row_bytes)?;
    let out = alloc_output(d, (n, m), DType::F32)?;
    let y = operand(&out, d, DType::F32, n * m)?;
    let a = Args {
        k: k as u32,
        m: m as u32,
        n: n as u32,
        row_bytes: row_bytes as u32,
        mode: 0,
        expert: 0,
        kind: 0,
        stride: 0,
    };
    let e = d.command_encoder()?;
    let e = e.as_ref();
    e.set_compute_pipeline_state(&p.q8_dense_pair_swiglu_bf16);
    e.set_input_buffer(0, Some(&wg.0), wg.1);
    e.set_input_buffer(1, Some(&x.0), x.1);
    e.set_output_buffer(2, Some(&y.0), y.1);
    e.set_input_buffer(3, Some(&wu.0), wu.1);
    e.set_bytes(4, &a);
    e.dispatch_thread_groups(
        MTLSize {
            width: m.div_ceil(64),
            height: n.div_ceil(32),
            depth: 1,
        },
        MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    Ok(Some(out))
}

/// Fused Q8_0 grouped prompt projection with direct token-major BF16 output:
/// `input [tokens * groups, k]` -> `[tokens, total_out]`.
pub(crate) fn grouped_q8_bf16(
    weights: &Tensor,
    input: &Tensor,
    groups: usize,
    tokens: usize,
    k: usize,
    total_out: usize,
) -> Result<Option<Tensor>> {
    grouped_q8_bf16_impl(weights, input, groups, tokens, k, total_out, false)
}

/// Same as [`grouped_q8_bf16`] returning `DType::F16` `[tokens, total_out]` directly for `output_b`.
pub(crate) fn grouped_q8_bf16_f16out(
    weights: &Tensor,
    input: &Tensor,
    groups: usize,
    tokens: usize,
    k: usize,
    total_out: usize,
) -> Result<Option<Tensor>> {
    grouped_q8_bf16_impl(weights, input, groups, tokens, k, total_out, true)
}

fn grouped_q8_bf16_impl(
    weights: &Tensor,
    input: &Tensor,
    groups: usize,
    tokens: usize,
    k: usize,
    total_out: usize,
    f16_out: bool,
) -> Result<Option<Tensor>> {
    if !packed_requested()
        || !input.device().is_metal()
        || groups == 0
        || groups > 64
        || !(1..=8192).contains(&tokens)
        || !total_out.is_multiple_of(groups)
        || input.rank() != 2
        || input.dtype() != DType::F32
        || !input.is_contiguous()
        || input.dims() != [tokens * groups, k]
        || k == 0
        || !k.is_multiple_of(32)
        || k > 65536
        || total_out == 0
        || total_out > 131072
    {
        return Ok(None);
    }
    let d = input.device().as_metal_device()?;
    if !qualified_device(d) {
        return Ok(None);
    }
    let m_per_group = total_out / groups;
    let row_bytes = weight_byte_len(DeepSeek4DType::Q8_0, 1, k)?;
    if k.is_multiple_of(64)
        && let Ok(p) = k64_pipelines(d)
    {
        let src = operand(input, d, DType::F32, tokens * groups * k)?;
        let transposed = alloc_output(d, (groups * tokens, k), DType::F16)?;
        let x = operand(&transposed, d, DType::F16, groups * tokens * k)?;
        let w = operand(weights, d, DType::U8, total_out * row_bytes)?;
        let out_dtype = if f16_out { DType::F16 } else { DType::F32 };
        let out = alloc_output(d, (tokens, total_out), out_dtype)?;
        let y = operand(&out, d, out_dtype, tokens * total_out)?;
        let k4 = k / 4;
        let ca = K64GroupedCastArgs {
            tokens: tokens as u32,
            groups: groups as u32,
            k4: k4 as u32,
        };
        let (mb, tile_m) = k64_m_bucket(tokens, m_per_group.div_ceil(64) * groups);
        let pipe = if f16_out {
            &p.q8_dense_bf16_f16out[mb]
        } else {
            &p.q8_dense_bf16[mb]
        };
        let da = K64DenseArgs {
            k_dim: k as u32,
            out_dim: m_per_group as u32,
            tokens: tokens as u32,
            row_bytes: row_bytes as u32,
            out_stride: total_out as u32,
            groups: groups as u32,
        };
        let e = d.command_encoder()?;
        let e = e.as_ref();
        e.set_compute_pipeline_state(&p.transpose_cast_grouped_f32_f16);
        e.set_input_buffer(0, Some(&src.0), src.1);
        e.set_output_buffer(1, Some(&x.0), x.1);
        e.set_bytes(2, &ca);
        e.dispatch_thread_groups(
            MTLSize {
                width: k4.div_ceil(32),
                height: tokens.div_ceil(4),
                depth: groups,
            },
            MTLSize {
                width: 32,
                height: 4,
                depth: 1,
            },
        );
        e.set_compute_pipeline_state(pipe);
        e.set_input_buffer(0, Some(&w.0), w.1);
        e.set_input_buffer(1, Some(&x.0), x.1);
        e.set_output_buffer(2, Some(&y.0), y.1);
        e.set_bytes(3, &da);
        e.dispatch_thread_groups(
            MTLSize {
                width: tokens.div_ceil(tile_m),
                height: m_per_group.div_ceil(64),
                depth: groups,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        return Ok(Some(out));
    }
    if f16_out {
        return Ok(None);
    }
    let Ok(p) = pipelines(d) else {
        return Ok(None);
    };
    let x = operand(input, d, DType::F32, tokens * groups * k)?;
    let w = operand(weights, d, DType::U8, total_out * row_bytes)?;
    let out = alloc_output(d, (tokens, total_out), DType::F32)?;
    let y = operand(&out, d, DType::F32, tokens * total_out)?;
    let a = Args {
        k: k as u32,
        m: m_per_group as u32,
        n: tokens as u32,
        row_bytes: row_bytes as u32,
        mode: total_out as u32,
        expert: 0,
        kind: 0,
        stride: groups as u32,
    };
    let e = d.command_encoder()?;
    let e = e.as_ref();
    e.set_compute_pipeline_state(&p.q8_grouped_bf16);
    e.set_input_buffer(0, Some(&w.0), w.1);
    e.set_input_buffer(1, Some(&x.0), x.1);
    e.set_output_buffer(2, Some(&y.0), y.1);
    e.set_bytes(4, &a);
    e.dispatch_thread_groups(
        MTLSize {
            width: m_per_group.div_ceil(64),
            height: tokens.div_ceil(32),
            depth: groups,
        },
        MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    Ok(Some(out))
}
/// Whether `dense_packed` and `experts_packed` can run on this device.
pub(crate) fn packed_available(device: &Device) -> bool {
    packed_requested()
        && device
            .as_metal_device()
            .ok()
            .is_some_and(|d| qualified_device(d) && pipelines(d).is_ok())
}
fn packed_index(dtype: DeepSeek4DType) -> Option<usize> {
    match dtype {
        DeepSeek4DType::Q5K => Some(0),
        DeepSeek4DType::IQ1M => Some(1),
        DeepSeek4DType::IQ2XXS => Some(2),
        DeepSeek4DType::IQ2XS => Some(3),
        DeepSeek4DType::IQ1S => Some(4),
        DeepSeek4DType::Q8_0 => Some(5),
        DeepSeek4DType::Q2K => Some(6),
        _ => None,
    }
}
/// One dispatch for several packed experts sharing a format and shape. Group
/// `g` multiplies `weights[g]` by the `input` rows listed in `rows[g]`; output
/// rows are the groups' rows concatenated in order. Each output row equals
/// `dense_packed` of the same input row. Returns `None` before enqueueing
/// anything when unsupported. The caller keeps every weight alive until the
/// GPU finishes: the kernel reads them through a GPU address table, which the
/// command encoder does not retain. Weights are CPU-written shared buffers in
/// the device residency set, so no GPU write precedes these reads.
pub(crate) fn experts_packed(
    weights: &[&Tensor],
    rows: &[Vec<u32>],
    input: &Tensor,
    dtype: DeepSeek4DType,
    k: usize,
    m: usize,
) -> Result<Option<Tensor>> {
    let Some(index) = packed_index(dtype) else {
        return Ok(None);
    };
    let total: usize = rows.iter().map(Vec::len).sum();
    if !packed_requested()
        || weights.is_empty()
        || weights.len() != rows.len()
        || weights.len() > 65535
        || rows.iter().any(Vec::is_empty)
        || total > 65536
        || !input.device().is_metal()
        || input.rank() != 2
        || input.dtype() != DType::F32
        || !input.is_contiguous()
        || input.dims()[1] != k
        || rows
            .iter()
            .flatten()
            .any(|&r| r as usize >= input.dims()[0])
        || k == 0
        || !k.is_multiple_of(if dtype == DeepSeek4DType::Q8_0 {
            32
        } else {
            256
        })
        || k > 65536
        || m == 0
        || m > 131072
    {
        return Ok(None);
    }
    let d = input.device().as_metal_device()?;
    if !qualified_device(d) {
        return Ok(None);
    }
    let row_bytes = weight_byte_len(dtype, 1, k)?;
    let mut addresses = Vec::with_capacity(weights.len());
    for w in weights {
        let (buffer, offset) = operand(w, d, DType::U8, m * row_bytes)?;
        if dtype == DeepSeek4DType::Q2K && !offset.is_multiple_of(4) {
            return Ok(None);
        }
        use objc2_metal::MTLBuffer as _;
        addresses.push(buffer.as_ref().gpuAddress() + offset as u64);
    }
    if dtype == DeepSeek4DType::Q2K
        && let Ok(kp) = k64_pipelines(d)
    {
        let buckets = build_q2k_buckets(rows, total);
        let sorted_t = gather_sorted_f16(d, &kp, input, &buckets, total, k)?;
        let sorted_in = operand(&sorted_t, d, DType::F16, total * k)?;
        let pointers = d.new_buffer_with_data(&addresses)?;
        let out = alloc_output(d, (total, m), DType::F32)?;
        let y = operand(&out, d, DType::F32, total * m)?;
        dispatch_q2k_buckets(
            d,
            &pointers,
            &sorted_in,
            &y,
            &buckets,
            k,
            m,
            row_bytes,
            64,
            &kp.q2k_down_tiny,
            &kp.q2k_down,
        )?;
        return Ok(Some(out));
    }
    let Ok(p) = pipelines(d) else {
        return Ok(None);
    };
    let x = operand(input, d, DType::F32, input.dims()[0] * k)?;
    let mut flat = Vec::with_capacity(total);
    let mut tiles_32 = Vec::with_capacity(4 * rows.len());
    let mut tiles_16 = Vec::new();
    let split_q2k_16 = dtype == DeepSeek4DType::Q2K;
    for (expert, r) in rows.iter().enumerate() {
        let offset = flat.len() as u32;
        let count = r.len() as u32;
        if split_q2k_16 && count <= 16 {
            tiles_16.extend([expert as u32, offset, count, 0u32]);
        } else {
            let mut r1 = 0u32;
            while r1 < count {
                tiles_32.extend([expert as u32, offset, count, r1]);
                r1 += 32;
            }
        }
        flat.extend_from_slice(r);
    }
    let pointers = d.new_buffer_with_data(&addresses)?;
    let flat = d.new_buffer_with_data(&flat)?;
    let out = alloc_output(d, (total, m), DType::F32)?;
    let y = operand(&out, d, DType::F32, total * m)?;
    let a = Args {
        k: k as u32,
        m: m as u32,
        n: total as u32,
        row_bytes: row_bytes as u32,
        mode: 0,
        expert: 0,
        kind: 0,
        stride: 0,
    };
    let tiles_16_buf = (!tiles_16.is_empty())
        .then(|| d.new_buffer_with_data(&tiles_16))
        .transpose()?;
    let tiles_32_buf = (!tiles_32.is_empty())
        .then(|| d.new_buffer_with_data(&tiles_32))
        .transpose()?;
    let e = d.command_encoder()?;
    let e = e.as_ref();
    e.set_output_buffer(2, Some(&y.0), y.1);
    if let Some(t16) = &tiles_16_buf {
        e.set_compute_pipeline_state(&p.q2k_experts_16);
        e.set_input_buffer(0, Some(&*pointers), 0);
        e.set_input_buffer(1, Some(&x.0), x.1);
        e.set_input_buffer(3, Some(&*flat), 0);
        e.set_bytes(4, &a);
        e.set_input_buffer(5, Some(&**t16), 0);
        e.dispatch_thread_groups(
            MTLSize {
                width: m.div_ceil(64),
                height: tiles_16.len() / 4,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }
    if let Some(t32) = &tiles_32_buf {
        e.set_compute_pipeline_state(&p.experts[index]);
        e.set_input_buffer(0, Some(&*pointers), 0);
        e.set_input_buffer(1, Some(&x.0), x.1);
        e.set_input_buffer(3, Some(&*flat), 0);
        e.set_bytes(4, &a);
        e.set_input_buffer(5, Some(&**t32), 0);
        e.dispatch_thread_groups(
            MTLSize {
                width: m.div_ceil(64),
                height: tiles_32.len() / 4,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }
    Ok(Some(out))
}

/// Fused Q2_K routed-expert `gate` + `up` + clamped SwiGLU in one Metal pass.
/// Eliminates the `[total, m]` gate and up intermediate buffers and separate
/// SwiGLU dispatch while reading input activations once per K32 step.
pub(crate) fn experts_packed_q2k_gu_swiglu(
    gates: &[&Tensor],
    ups: &[&Tensor],
    rows: &[Vec<u32>],
    input: &Tensor,
    k: usize,
    m: usize,
) -> Result<Option<Tensor>> {
    let total: usize = rows.iter().map(Vec::len).sum();
    if !packed_requested()
        || gates.is_empty()
        || gates.len() != ups.len()
        || gates.len() != rows.len()
        || gates.len() > 65535
        || rows.iter().any(Vec::is_empty)
        || total > 65536
        || !input.device().is_metal()
        || input.rank() != 2
        || input.dtype() != DType::F32
        || !input.is_contiguous()
        || input.dims()[1] != k
        || rows
            .iter()
            .flatten()
            .any(|&r| r as usize >= input.dims()[0])
        || k == 0
        || !k.is_multiple_of(256)
        || k > 65536
        || m == 0
        || m > 131072
    {
        return Ok(None);
    }
    let d = input.device().as_metal_device()?;
    if !qualified_device(d) {
        return Ok(None);
    }
    let row_bytes = weight_byte_len(DeepSeek4DType::Q2K, 1, k)?;
    let mut addresses = Vec::with_capacity(gates.len() * 2);
    for (&wg, &wu) in gates.iter().zip(ups.iter()) {
        let (bg, og) = operand(wg, d, DType::U8, m * row_bytes)?;
        let (bu, ou) = operand(wu, d, DType::U8, m * row_bytes)?;
        if !og.is_multiple_of(4) || !ou.is_multiple_of(4) {
            return Ok(None);
        }
        use objc2_metal::MTLBuffer as _;
        addresses.push(bg.as_ref().gpuAddress() + og as u64);
        addresses.push(bu.as_ref().gpuAddress() + ou as u64);
    }
    if let Ok(kp) = k64_pipelines(d) {
        let buckets = build_q2k_buckets(rows, total);
        let sorted_t = gather_sorted_f16(d, &kp, input, &buckets, total, k)?;
        let sorted_in = operand(&sorted_t, d, DType::F16, total * k)?;
        let pointers = d.new_buffer_with_data(&addresses)?;
        let out = alloc_output(d, (total, m), DType::F32)?;
        let y = operand(&out, d, DType::F32, total * m)?;
        dispatch_q2k_buckets(
            d,
            &pointers,
            &sorted_in,
            &y,
            &buckets,
            k,
            m,
            row_bytes,
            32,
            &kp.q2k_pair_tiny,
            &kp.q2k_pair,
        )?;
        return Ok(Some(out));
    }
    let Ok(p) = pipelines(d) else {
        return Ok(None);
    };
    let x = operand(input, d, DType::F32, input.dims()[0] * k)?;
    let mut flat = Vec::with_capacity(total);
    let mut tiles_16 = Vec::new();
    let mut tiles_32 = Vec::new();
    for (expert, r) in rows.iter().enumerate() {
        let offset = flat.len() as u32;
        let count = r.len() as u32;
        if count <= 16 {
            tiles_16.extend([expert as u32, offset, count, 0u32]);
        } else {
            let mut r1 = 0u32;
            while r1 < count {
                tiles_32.extend([expert as u32, offset, count, r1]);
                r1 += 32;
            }
        }
        flat.extend_from_slice(r);
    }
    let pointers = d.new_buffer_with_data(&addresses)?;
    let flat = d.new_buffer_with_data(&flat)?;
    let out = alloc_output(d, (total, m), DType::F32)?;
    let y = operand(&out, d, DType::F32, total * m)?;
    let a = Args {
        k: k as u32,
        m: m as u32,
        n: total as u32,
        row_bytes: row_bytes as u32,
        mode: 0,
        expert: 0,
        kind: 0,
        stride: 0,
    };
    let tiles_16_buf = (!tiles_16.is_empty())
        .then(|| d.new_buffer_with_data(&tiles_16))
        .transpose()?;
    let tiles_32_buf = (!tiles_32.is_empty())
        .then(|| d.new_buffer_with_data(&tiles_32))
        .transpose()?;
    let e = d.command_encoder()?;
    let e = e.as_ref();
    e.set_output_buffer(2, Some(&y.0), y.1);
    if let Some(t16) = &tiles_16_buf {
        e.set_compute_pipeline_state(&p.q2k_experts_gu_swiglu_16);
        e.set_input_buffer(0, Some(&*pointers), 0);
        e.set_input_buffer(1, Some(&x.0), x.1);
        e.set_input_buffer(3, Some(&*flat), 0);
        e.set_bytes(4, &a);
        e.set_input_buffer(5, Some(&**t16), 0);
        e.dispatch_thread_groups(
            MTLSize {
                width: m.div_ceil(64),
                height: tiles_16.len() / 4,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }
    if let Some(t32) = &tiles_32_buf {
        e.set_compute_pipeline_state(&p.q2k_experts_gu_swiglu);
        e.set_input_buffer(0, Some(&*pointers), 0);
        e.set_input_buffer(1, Some(&x.0), x.1);
        e.set_input_buffer(3, Some(&*flat), 0);
        e.set_bytes(4, &a);
        e.set_input_buffer(5, Some(&**t32), 0);
        e.dispatch_thread_groups(
            MTLSize {
                width: m.div_ceil(64),
                height: tiles_32.len() / 4,
                depth: 1,
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
    }
    Ok(Some(out))
}

/// Fused end-to-end Q2_K routed-expert MLP (`gate+up+SwiGLU -> F16 mid -> down -> BF16/F32`):
/// gathers `input` to `F16` once, keeps `mid` in `F16` (halving intermediate traffic and
/// eliminating the second gather/cast), and writes `down` in `BF16` (when `bf16_out`) or `F32`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn experts_packed_q2k_mlp(
    gates: &[&Tensor],
    ups: &[&Tensor],
    downs: &[&Tensor],
    rows: &[Vec<u32>],
    input: &Tensor,
    hidden_dim: usize,
    inter_dim: usize,
    bf16_out: bool,
) -> Result<Option<Tensor>> {
    let total: usize = rows.iter().map(Vec::len).sum();
    if !packed_requested()
        || gates.is_empty()
        || gates.len() != ups.len()
        || gates.len() != downs.len()
        || gates.len() != rows.len()
        || gates.len() > 65535
        || rows.iter().any(Vec::is_empty)
        || total > 65536
        || !input.device().is_metal()
        || input.rank() != 2
        || input.dtype() != DType::F32
        || !input.is_contiguous()
        || input.dims()[1] != hidden_dim
        || rows
            .iter()
            .flatten()
            .any(|&r| r as usize >= input.dims()[0])
        || hidden_dim == 0
        || !hidden_dim.is_multiple_of(256)
        || inter_dim == 0
        || !inter_dim.is_multiple_of(256)
        || hidden_dim > 65536
        || inter_dim > 131072
    {
        return Ok(None);
    }
    let d = input.device().as_metal_device()?;
    let Ok(kp) = k64_pipelines(d) else {
        return Ok(None);
    };
    let gu_row_bytes = weight_byte_len(DeepSeek4DType::Q2K, 1, hidden_dim)?;
    let dn_row_bytes = weight_byte_len(DeepSeek4DType::Q2K, 1, inter_dim)?;
    let mut gu_addrs = Vec::with_capacity(gates.len() * 2);
    let mut dn_addrs = Vec::with_capacity(downs.len());
    for ((&wg, &wu), &wd) in gates.iter().zip(ups.iter()).zip(downs.iter()) {
        let (bg, og) = operand(wg, d, DType::U8, inter_dim * gu_row_bytes)?;
        let (bu, ou) = operand(wu, d, DType::U8, inter_dim * gu_row_bytes)?;
        let (bd, od) = operand(wd, d, DType::U8, hidden_dim * dn_row_bytes)?;
        if !og.is_multiple_of(4) || !ou.is_multiple_of(4) || !od.is_multiple_of(4) {
            return Ok(None);
        }
        use objc2_metal::MTLBuffer as _;
        gu_addrs.push(bg.as_ref().gpuAddress() + og as u64);
        gu_addrs.push(bu.as_ref().gpuAddress() + ou as u64);
        dn_addrs.push(bd.as_ref().gpuAddress() + od as u64);
    }
    let buckets = build_q2k_buckets(rows, total);
    let sorted_in_t = gather_sorted_f16(d, &kp, input, &buckets, total, hidden_dim)?;
    let sorted_in = operand(&sorted_in_t, d, DType::F16, total * hidden_dim)?;
    let gu_ptrs = d.new_buffer_with_data(&gu_addrs)?;
    let mid_t = alloc_output(d, (total, inter_dim), DType::F16)?;
    let mid = operand(&mid_t, d, DType::F16, total * inter_dim)?;
    dispatch_q2k_buckets(
        d,
        &gu_ptrs,
        &sorted_in,
        &mid,
        &buckets,
        hidden_dim,
        inter_dim,
        gu_row_bytes,
        32,
        &kp.q2k_pair_f16out_tiny,
        &kp.q2k_pair_f16out,
    )?;
    // Drop `sorted_in` before allocating `down` so `PrefillScratchScope` can
    // reuse its [total, hidden_dim] 16-bit buffer for BF16 `down` sequentially!
    drop(sorted_in);
    drop(sorted_in_t);

    let dn_ptrs = d.new_buffer_with_data(&dn_addrs)?;
    let out_dtype = if bf16_out { DType::BF16 } else { DType::F32 };
    let out = alloc_output(d, (total, hidden_dim), out_dtype)?;
    let y = operand(&out, d, out_dtype, total * hidden_dim)?;
    let (dn_tiny, dn_tiles) = if bf16_out {
        (&kp.q2k_down_tiny_bf16, &kp.q2k_down_bf16)
    } else {
        (&kp.q2k_down_tiny, &kp.q2k_down)
    };
    dispatch_q2k_buckets(
        d,
        &dn_ptrs,
        &mid,
        &y,
        &buckets,
        inter_dim,
        hidden_dim,
        dn_row_bytes,
        64,
        dn_tiny,
        dn_tiles,
    )?;
    Ok(Some(out))
}
/// Packed prefill matmuls are requested unless a test asks for the Coder's
/// row kernels.
fn packed_requested() -> bool {
    #[cfg(test)]
    if PACKED_TEST_DISABLED.with(|v| v.get()) {
        return false;
    }
    true
}
#[cfg(test)]
thread_local! {
    static PACKED_TEST_DISABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
/// Test-only: run `f` with the Coder's row kernels instead of tiled matmuls.
#[cfg(test)]
pub(crate) fn with_packed_disabled<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            PACKED_TEST_DISABLED.with(|v| v.set(self.0));
        }
    }
    let _restore = Restore(PACKED_TEST_DISABLED.with(|v| v.replace(true)));
    f()
}
pub(crate) struct Routes {
    compact: Tensor,
    map: Tensor,
}
/// Only route() can construct the GPU map; validation binds its compact CPU
/// selections and counts to that exact map without reading the whole map back.
pub(crate) struct ValidatedRoutes {
    compact: Tensor,
    map: Tensor,
    selections: Vec<crate::architectures::deepseek41::math::RouterSelection>,
    counts: [usize; 384],
}
impl Routes {
    pub(crate) fn tensors(&self) -> [&Tensor; 2] {
        [&self.compact, &self.map]
    }
    pub(crate) fn validate(&self) -> Result<ValidatedRoutes> {
        let records = self.compact.to_vec2::<u32>()?;
        let mut selections = Vec::with_capacity(records.len());
        let mut counts = [0; 384];
        for row in records {
            anyhow::ensure!(
                row.len() == 13 && row[12] as i32 == 0,
                "native Maya router error status"
            );
            let indices: [usize; 6] = std::array::from_fn(|s| row[s] as usize);
            let weights: [f32; 6] = std::array::from_fn(|s| f32::from_bits(row[6 + s]));
            for s in 0..6 {
                anyhow::ensure!(
                    indices[s] < 384 && !indices[..s].contains(&indices[s]),
                    "native Maya router invalid/duplicate expert"
                );
                anyhow::ensure!(
                    weights[s].is_finite(),
                    "native Maya router nonfinite weight"
                );
                counts[indices[s]] += 1;
            }
            selections
                .push(crate::architectures::deepseek41::math::RouterSelection { indices, weights });
        }
        Ok(ValidatedRoutes {
            compact: self.compact.clone(),
            map: self.map.clone(),
            selections,
            counts,
        })
    }
}
impl ValidatedRoutes {
    pub(crate) fn tensors(&self) -> [&Tensor; 2] {
        [&self.compact, &self.map]
    }
    pub(crate) fn selections(&self) -> &[crate::architectures::deepseek41::math::RouterSelection] {
        &self.selections
    }
}
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Binding {
    expert: u32,
    kind: u32,
    count: u32,
    pad: u32,
}
pub(crate) fn route(logits: &Tensor, bias: &[f32]) -> Result<Routes> {
    let d = logits.device().as_metal_device()?;
    let p = pipelines(d)?;
    anyhow::ensure!(
        logits.rank() == 2
            && logits.dims()[1] == 384
            && (2..=128).contains(&logits.dims()[0])
            && bias.len() == 384,
        "prefill router geometry"
    );
    let bias: &[f32; 384] = bias.try_into()?;
    let n = logits.dims()[0];
    let x = operand(logits, d, DType::F32, n * 384)?;
    let compact = alloc_output(d, (n, 13), DType::U32)?;
    let map = alloc_output(d, (384, 1 + 6 * n), DType::U32)?;
    let c = operand(&compact, d, DType::U32, n * 13)?;
    let ids = operand(&map, d, DType::U32, 384 * (1 + 6 * n))?;
    let e = d.command_encoder()?;
    let e = e.as_ref();
    e.set_compute_pipeline_state(&p.route);
    e.set_input_buffer(0, Some(&x.0), x.1);
    e.set_bytes(1, bias);
    e.set_output_buffer(2, Some(&c.0), c.1);
    e.dispatch_thread_groups(
        MTLSize {
            width: n,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 512,
            height: 1,
            depth: 1,
        },
    );
    e.set_compute_pipeline_state(&p.map);
    e.set_input_buffer(0, Some(&c.0), c.1);
    e.set_output_buffer(1, Some(&ids.0), ids.1);
    e.set_bytes(2, &(n as u32));
    e.dispatch_thread_groups(
        MTLSize {
            width: 3,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    count(2);
    Ok(Routes { compact, map })
}

/// GPU top-6 sqrt-softplus router for arbitrary prefill row counts (`1..=8192`,
/// 384 experts). Produces the exact bitonic sort order and F32 SIMD-tree
/// normalized weights as CPU `math::router_top6` while avoiding 400–840 ms of
/// single-threaded CPU routing and shrinking GPU-to-host readback by 30x.
pub(crate) fn route_compact(
    logits: &Tensor,
    bias: &[f32],
) -> Result<Option<Vec<crate::architectures::deepseek41::math::RouterSelection>>> {
    if !logits.device().is_metal()
        || logits.rank() != 2
        || logits.dims()[1] != 384
        || bias.len() != 384
        || logits.dims()[0] == 0
        || logits.dims()[0] > 16384
        || logits.dtype() != DType::F32
        || !logits.is_contiguous()
    {
        return Ok(None);
    }
    let d = logits.device().as_metal_device()?;
    let Ok(p) = pipelines(d) else {
        return Ok(None);
    };
    let bias_arr: &[f32; 384] = bias.try_into()?;
    let n = logits.dims()[0];
    let x = operand(logits, d, DType::F32, n * 384)?;
    let buf = d.new_buffer(n * 13, DType::U32, "dinf-prefill-route-compact")?;
    let compact = Tensor::from((
        Storage::Metal(MetalStorage::new(buf, d.clone(), n * 13, DType::U32)),
        Shape::from((n, 13)),
    ));
    let c = operand(&compact, d, DType::U32, n * 13)?;
    {
        let e = d.command_encoder()?;
        let e = e.as_ref();
        e.set_compute_pipeline_state(&p.route);
        e.set_input_buffer(0, Some(&x.0), x.1);
        e.set_bytes(1, bias_arr);
        e.set_output_buffer(2, Some(&c.0), c.1);
        e.dispatch_thread_groups(
            MTLSize {
                width: n,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 512,
                height: 1,
                depth: 1,
            },
        );
    }
    count(1);
    let raw = compact.flatten_all()?.to_vec1::<u32>()?;
    let mut out = Vec::with_capacity(n);
    for row in raw.chunks_exact(13) {
        anyhow::ensure!(
            row[12] == 0,
            "Maya GPU prefill router non-finite logit or bias"
        );
        let mut indices = [0usize; 6];
        let mut weights = [0.0f32; 6];
        for s in 0..6 {
            let id = row[s] as usize;
            anyhow::ensure!(id < 384, "Maya GPU prefill router out-of-range expert {id}");
            indices[s] = id;
            weights[s] = f32::from_bits(row[6 + s]);
        }
        out.push(crate::architectures::deepseek41::math::RouterSelection { indices, weights });
    }
    Ok(Some(out))
}
pub(crate) fn indexed<'a>(
    input: &Tensor,
    routes: &ValidatedRoutes,
    down: bool,
    mut select: impl FnMut(usize, usize) -> Result<&'a DeepSeek4QMatMul>,
) -> Result<Tensor> {
    let t = routes.selections.len();
    anyhow::ensure!((2..=128).contains(&t), "prefill indexed token count");
    let (k, m, input_rows, out_rows) = if down {
        (2304, 5120, 6 * t, 6 * t)
    } else {
        (5120, 2304, t, 12 * t)
    };
    anyhow::ensure!(
        input.dims() == [input_rows, k],
        "prefill indexed input shape"
    );
    let d = input.device().as_metal_device()?;
    let p = pipelines(d)?;
    let x = operand(input, d, DType::F32, input_rows * k)?;
    let ids = operand(&routes.map, d, DType::U32, 384 * (1 + 6 * t))?;
    let binding_count = routes.counts.iter().filter(|&&n| n > 0).count() * if down { 1 } else { 2 };
    let mut prepared = Vec::with_capacity(binding_count);
    // Validate and retain every selected packed owner/binding before any enqueue.
    for (expert, &n) in routes.counts.iter().enumerate().filter(|(_, n)| **n > 0) {
        for kind in if down { 2..3 } else { 0..2 } {
            let w = select(expert, kind)?;
            anyhow::ensure!(
                w.weights.dtype() == DeepSeek4DType::IQ1S
                    && w.weights.shape() == [m, k]
                    && w.weights.byte_len() == m * (k / 256 * 50),
                "prefill exact IQ1 expert required"
            );
            let b = operand(w.weights.bytes(), d, DType::U8, m * (k / 256 * 50))?;
            prepared.push((w.weights.clone(), b, expert, kind, n));
        }
    }
    let out = alloc_output(d, (out_rows, m), DType::F32)?;
    let y = operand(&out, d, DType::F32, out_rows * m)?;
    let e = d.command_encoder()?;
    e.as_ref().set_output_buffer(2, Some(&y.0), y.1);
    for packet in prepared.chunks(12) {
        let mut records = [Binding::default(); 12];
        for slot in 0..12 {
            let (_, w, expert, kind, n) = &packet[slot.min(packet.len() - 1)];
            records[slot] = Binding {
                expert: *expert as u32,
                kind: *kind as u32,
                count: *n as u32,
                pad: 0,
            };
            e.as_ref()
                .set_input_buffer(if slot == 0 { 0 } else { 5 + slot }, Some(&w.0), w.1);
        }
        let a = Args {
            k: k as u32,
            m: m as u32,
            n: t as u32,
            row_bytes: (k / 256 * 50) as u32,
            mode: if down { 2 } else { 1 },
            expert: 0,
            kind: 0,
            stride: (1 + 6 * t) as u32,
        };
        e.as_ref().set_compute_pipeline_state(&p.iq1);
        e.as_ref().set_input_buffer(1, Some(&x.0), x.1);
        e.as_ref().set_input_buffer(3, Some(&ids.0), ids.1);
        e.as_ref().set_bytes(4, &a);
        e.as_ref().set_bytes(5, &records);
        let maximum = packet.iter().map(|p| p.4).max().unwrap();
        e.as_ref().dispatch_thread_groups(
            MTLSize {
                width: m.div_ceil(64),
                height: maximum.div_ceil(32),
                depth: packet.len(),
            },
            MTLSize {
                width: 128,
                height: 1,
                depth: 1,
            },
        );
        count(0);
    }
    Ok(out)
}
pub(crate) fn combine(down: &Tensor, compact: &Tensor) -> Result<Tensor> {
    let d = down.device().as_metal_device()?;
    let p = pipelines(d)?;
    anyhow::ensure!(
        compact.rank() == 2 && compact.dims()[1] == 13,
        "prefill combine compact shape"
    );
    let t = compact.dims()[0];
    anyhow::ensure!(down.dims() == [6 * t, 5120], "prefill combine down shape");
    let x = operand(down, d, DType::F32, 6 * t * 5120)?;
    let c = operand(compact, d, DType::U32, 13 * t)?;
    let out = alloc_output(d, (t, 5120), DType::F32)?;
    let y = operand(&out, d, DType::F32, t * 5120)?;
    let e = d.command_encoder()?;
    let e = e.as_ref();
    e.set_compute_pipeline_state(&p.combine);
    e.set_input_buffer(0, Some(&x.0), x.1);
    e.set_input_buffer(1, Some(&c.0), c.1);
    e.set_output_buffer(2, Some(&y.0), y.1);
    e.dispatch_thread_groups(
        MTLSize {
            width: 40,
            height: t,
            depth: 1,
        },
        MTLSize {
            width: 128,
            height: 1,
            depth: 1,
        },
    );
    Ok(out)
}
/// Additional retained/source envelope, not borrowed from resident/KV/copy budgets.
pub(crate) fn carrier_bytes(t: usize) -> usize {
    // Prior/current input, router logits, compact records, maps, shared gate/up/
    // mid/down, canonical gate-up/activation/down and pooled source replacements.
    2 * (t * (5120 * 4 + 384 * 4 + 13 * 4)
        + 384 * (1 + 6 * t) * 4
        + super::iq1_packets::carrier_bytes(t).expect("bounded rows"))
        + t * 512 * 1024
}
#[cfg(test)]
#[path = "deepseek4_prefill_mm_tests.rs"]
mod tests;
