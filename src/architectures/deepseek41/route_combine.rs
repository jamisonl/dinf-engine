//! Native top-six output combine. The shared add and BF16 boundary stay outside.
//!
//! For routes 0..6: weighted = F32(fma(down, weight, +0)), then
//! sum = F32(sum + weighted), starting at +0. Never a weighted FMA or tree.
//! Weights are already F32; the old f32 -> f64 affine argument -> f32 roundtrip
//! was exact. Each volatile intermediate preserves the old dispatch's F32 store.
//! Six retained rows total 122,880 bytes; no packed weights or extra fences.
use candle_core::{CpuStorage, CustomOp1, DType, Layout, Result, Shape, Tensor};

const WIDTH: usize = 5120;
const ROUTES: usize = 6;

/// Only contiguous [1, 5120] F32 outputs on the same Metal device are accepted.
pub(super) fn ordered(downs: &[Tensor; ROUTES], weights: &[f32; ROUTES]) -> Result<Tensor> {
    for down in downs {
        if !down.device().is_metal()
            || !down.device().same_device(downs[0].device())
            || down.dtype() != DType::F32
            || down.dims() != [1, WIDTH]
            || !down.is_contiguous()
        {
            candle_core::bail!(
                "Maya route combine requires six contiguous [1,5120] F32 tensors on one Metal device"
            );
        }
    }
    downs[0].apply_op1_no_bwd(&Ordered {
        tail: std::array::from_fn(|i| &downs[i + 1]),
        weights: *weights,
    })
}

/// Fused tile combine + shared add + BF16 round, preserving exact per-slot F32
/// store boundaries before the final shared addition and BF16 rounding.
#[cfg(target_os = "macos")]
pub(super) fn ordered_rows_add_bf16(
    down: &Tensor,
    rows: &[u32],
    weights: &[f32],
    shared: &Tensor,
) -> Result<Tensor> {
    metal::forward_rows(down, None, rows, weights, Some(shared))
}

/// Fused tile combine over two disjoint `down` buffers (`down_a` for rows
/// `0..down_a.dim(0)` and `down_b` for rows `down_a.dim(0)..`) + shared add +
/// BF16 round, avoiding a multi-hundred-MiB `Tensor::cat` allocation and copy.
#[cfg(target_os = "macos")]
pub(super) fn ordered_rows_pair_add_bf16(
    down_a: &Tensor,
    down_b: &Tensor,
    rows: &[u32],
    weights: &[f32],
    shared: &Tensor,
) -> Result<Tensor> {
    metal::forward_rows(down_a, Some(down_b), rows, weights, Some(shared))
}

/// Fused clamped SwiGLU matching `silu(gate.clamp(-inf, 10.0)) * up.clamp(-10.0, 10.0)`
/// bit-for-bit on Metal using Candle's compile options.
#[cfg(target_os = "macos")]
pub(super) fn swiglu(gate: &Tensor, up: &Tensor, bf16_io: bool) -> Result<Option<Tensor>> {
    if !gate.device().is_metal()
        || !gate.device().same_device(up.device())
        || gate.dtype() != DType::F32
        || up.dtype() != DType::F32
        || gate.dims() != up.dims()
        || !gate.is_contiguous()
        || !up.is_contiguous()
        || gate.elem_count() == 0
        || gate.elem_count() > u32::MAX as usize
    {
        return Ok(None);
    }
    Ok(Some(metal::forward_swiglu(gate, up, bf16_io)?))
}

struct Ordered<'a> {
    #[cfg_attr(
        not(target_os = "macos"),
        expect(
            dead_code,
            reason = "The CPU entry rejects this operation; Metal reads the retained route tensors."
        )
    )]
    tail: [&'a Tensor; ROUTES - 1],
    #[cfg_attr(
        not(target_os = "macos"),
        expect(
            dead_code,
            reason = "The CPU entry rejects this operation; Metal reads these route weights."
        )
    )]
    weights: [f32; ROUTES],
}

impl CustomOp1 for Ordered<'_> {
    fn name(&self) -> &'static str {
        "dinf-maya-ordered-route-combine"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("Maya route combine requires Metal");
    }

    #[cfg(target_os = "macos")]
    fn metal_fwd(
        &self,
        first: &candle_core::MetalStorage,
        layout: &Layout,
    ) -> Result<(candle_core::MetalStorage, Shape)> {
        metal::forward(self, first, layout)
    }
}

#[cfg(target_os = "macos")]
mod metal {
    use super::{Ordered, ROUTES, WIDTH};
    use candle_core::backend::BackendStorage;
    use candle_core::{DType, Layout, MetalStorage, Result, Shape, Storage};
    use candle_metal_kernels::metal::ComputePipeline;
    use objc2_metal::{MTLCompileOptions, MTLMathFloatingPointFunctions, MTLMathMode, MTLSize};
    use std::collections::HashMap;
    use std::sync::{LazyLock, Mutex};

    // Match Candle affine/binary compile policy, including its exact env parser.
    // Volatile F32 intermediates and clang controls below restore the store
    // boundaries that existed between those separately compiled dispatches.
    type Key = (candle_core::metal_backend::DeviceId, &'static str);
    fn pipeline(device: &candle_core::MetalDevice) -> Result<ComputePipeline> {
        named_pipeline(device, "maya_ordered_route_combine")
    }
    fn named_pipeline(
        device: &candle_core::MetalDevice,
        name: &'static str,
    ) -> Result<ComputePipeline> {
        static PIPELINES: LazyLock<Mutex<HashMap<Key, ComputePipeline>>> =
            LazyLock::new(|| Mutex::new(HashMap::new()));
        let mut cache = PIPELINES.lock().map_err(|_| {
            candle_core::Error::Msg("Maya route combine pipeline lock poisoned".into())
        })?;
        if let Some(p) = cache.get(&(device.id(), name)) {
            return Ok(p.clone());
        }
        let options = MTLCompileOptions::new();
        let fast = std::env::var("CANDLE_METAL_ENABLE_FAST_MATH")
            .map(|v| matches!(v.as_str(), "true" | "t" | "yes" | "y" | "1"))
            .unwrap_or(true);
        options.setMathMode(if fast {
            MTLMathMode::Fast
        } else {
            MTLMathMode::Relaxed
        });
        options.setMathFloatingPointFunctions(if fast {
            MTLMathFloatingPointFunctions::Fast
        } else {
            MTLMathFloatingPointFunctions::Precise
        });
        let library = device
            .metal_device()
            .new_library_with_source(SOURCE, Some(&options))
            .map_err(candle_core::Error::wrap)?;
        let function = library
            .get_function(name, None)
            .map_err(candle_core::Error::wrap)?;
        let p = device
            .metal_device()
            .new_compute_pipeline_state_with_function(&function)
            .map_err(candle_core::Error::wrap)?;
        cache.insert((device.id(), name), p.clone());
        Ok(p)
    }

    /// Tile form of `forward`: `out[t] = ordered sum of weights[6t+s] *
    /// down[rows[6t+s]]` with the same per-element F32 store boundaries,
    /// optionally fused with `+ shared[t]` and BF16 rounding.
    pub(super) fn forward_rows(
        down: &candle_core::Tensor,
        down_b: Option<&candle_core::Tensor>,
        rows: &[u32],
        weights: &[f32],
        shared: Option<&candle_core::Tensor>,
    ) -> Result<candle_core::Tensor> {
        let tokens = rows.len() / ROUTES;
        let down_dtype = down.dtype();
        let down_is_bf16 = down_dtype == DType::BF16;
        let rows_a = down.dims().first().copied().unwrap_or(0);
        let rows_b = match down_b {
            Some(b) => {
                if b.dtype() != down_dtype
                    || !b.is_contiguous()
                    || b.rank() != 2
                    || b.dims()[1] != WIDTH
                    || !b.device().same_device(down.device())
                {
                    candle_core::bail!("invalid Maya tile route combine second down tensor");
                }
                b.dims()[0]
            }
            None => 0,
        };
        let total_down_rows = rows_a + rows_b;
        if rows.len() != tokens * ROUTES
            || weights.len() != rows.len()
            || tokens == 0
            || !matches!(down_dtype, DType::F32 | DType::BF16)
            || !down.is_contiguous()
            || down.rank() != 2
            || down.dims()[1] != WIDTH
            || rows.iter().any(|&r| r as usize >= total_down_rows)
        {
            candle_core::bail!("invalid Maya tile route combine");
        }
        if let Some(shared) = shared
            && (shared.dtype() != DType::F32
                || !shared.is_contiguous()
                || shared.dims() != [tokens, WIDTH]
                || !shared.device().same_device(down.device()))
        {
            candle_core::bail!("invalid Maya tile route combine shared tensor");
        }
        let (storage, layout) = down.storage_and_layout();
        let Storage::Metal(storage) = &*storage else {
            candle_core::bail!("Maya tile route combine requires Metal storage");
        };
        let device = storage.device();
        let elem_bytes = down_dtype.size_in_bytes();
        let offset = layout.start_offset() * elem_bytes;
        let kernel = match (down_is_bf16, down_b.is_some(), shared.is_some()) {
            (true, true, true) => "maya_ordered_route_combine_pair_bf16in_add_bf16",
            (true, false, true) => "maya_ordered_route_combine_rows_bf16in_add_bf16",
            (true, _, false) => {
                candle_core::bail!("BF16-input route combine requires shared tensor")
            }
            (false, true, true) => "maya_ordered_route_combine_pair_add_bf16",
            (false, false, true) => "maya_ordered_route_combine_rows_add_bf16",
            (false, false, false) => "maya_ordered_route_combine_rows",
            (false, true, false) => candle_core::bail!("pair route combine requires shared tensor"),
        };
        let p = named_pipeline(device, kernel)?;
        let cap = if tokens == 1 { 64 } else { 256 };
        let threads = p.max_total_threads_per_threadgroup().min(cap);
        let inline_bytes =
            std::mem::size_of_val(rows) <= 4096 && std::mem::size_of_val(weights) <= 4096;
        let rows_buf = (!inline_bytes)
            .then(|| device.new_buffer_with_data(rows))
            .transpose()?;
        let weights_buf = (!inline_bytes)
            .then(|| device.new_buffer_with_data(weights))
            .transpose()?;
        let output = if let Some(buf) =
            crate::architectures::deepseek4_qmatmul::prefill_mm::try_alloc_prefill_scratch(
                device,
                tokens * WIDTH,
                DType::F32,
                "maya-ordered-route-combine-rows",
            )
            .map_err(candle_core::Error::wrap)?
        {
            buf
        } else {
            device
                .new_buffer_builder()
                .with_size_for(tokens * WIDTH, DType::F32)
                .with_label("maya-ordered-route-combine-rows")
                .build()?
        };
        let shared_guard = shared.map(|s| s.storage_and_layout());
        let down_b_guard = down_b.map(|b| b.storage_and_layout());
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&p);
        encoder.set_input_buffer(0, Some(storage.buffer()), offset);
        if inline_bytes {
            encoder.set_bytes_directly(
                1,
                std::mem::size_of_val(rows),
                rows.as_ptr() as *const std::ffi::c_void,
            );
            encoder.set_bytes_directly(
                2,
                std::mem::size_of_val(weights),
                weights.as_ptr() as *const std::ffi::c_void,
            );
        } else {
            encoder.set_input_buffer(1, rows_buf.as_deref(), 0);
            encoder.set_input_buffer(2, weights_buf.as_deref(), 0);
        }
        encoder.set_output_buffer(3, Some(&output), 0);
        if let Some((ss, sl)) = &shared_guard {
            let Storage::Metal(ss) = &**ss else {
                candle_core::bail!("Maya tile route combine shared requires Metal storage");
            };
            encoder.set_input_buffer(4, Some(ss.buffer()), sl.start_offset() * 4);
        }
        if let Some((bs, bl)) = &down_b_guard {
            let Storage::Metal(bs) = &**bs else {
                candle_core::bail!("Maya tile route combine down_b requires Metal storage");
            };
            encoder.set_input_buffer(5, Some(bs.buffer()), bl.start_offset() * elem_bytes);
            let rows_a_u32 = rows_a as u32;
            encoder.set_bytes(6, &rows_a_u32);
        }
        let work_cols = if down_is_bf16 { WIDTH / 4 } else { WIDTH };
        encoder.dispatch_thread_groups(
            MTLSize {
                width: work_cols.div_ceil(threads),
                height: tokens,
                depth: 1,
            },
            MTLSize {
                width: threads,
                height: 1,
                depth: 1,
            },
        );
        Ok(candle_core::Tensor::from((
            Storage::Metal(MetalStorage::new(
                output,
                device.clone(),
                tokens * WIDTH,
                DType::F32,
            )),
            Shape::from((tokens, WIDTH)),
        )))
    }

    pub(super) fn forward_swiglu(
        gate: &candle_core::Tensor,
        up: &candle_core::Tensor,
        bf16_io: bool,
    ) -> Result<candle_core::Tensor> {
        let elements = gate.elem_count();
        let (gs, gl) = gate.storage_and_layout();
        let (us, ul) = up.storage_and_layout();
        let (Storage::Metal(gs), Storage::Metal(us)) = (&*gs, &*us) else {
            candle_core::bail!("Maya swiglu requires Metal storage");
        };
        let device = gs.device();
        let name = if bf16_io {
            "maya_clamped_swiglu_bf16"
        } else {
            "maya_clamped_swiglu"
        };
        let p = named_pipeline(device, name)?;
        let threads = p.max_total_threads_per_threadgroup().min(256);
        let output = if let Some(buf) =
            crate::architectures::deepseek4_qmatmul::prefill_mm::try_alloc_prefill_scratch(
                device,
                elements,
                DType::F32,
                "maya-clamped-swiglu",
            )
            .map_err(candle_core::Error::wrap)?
        {
            buf
        } else {
            device
                .new_buffer_builder()
                .with_size_for(elements, DType::F32)
                .with_label("maya-clamped-swiglu")
                .build()?
        };
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SwigluArgs {
            n: u32,
            g_min: f32,
            g_max: f32,
            u_min: f32,
            u_max: f32,
        }
        let args = SwigluArgs {
            n: elements as u32,
            g_min: f32::NEG_INFINITY,
            g_max: 10.0,
            u_min: -10.0,
            u_max: 10.0,
        };
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&p);
        encoder.set_input_buffer(0, Some(gs.buffer()), gl.start_offset() * 4);
        encoder.set_input_buffer(1, Some(us.buffer()), ul.start_offset() * 4);
        encoder.set_output_buffer(2, Some(&output), 0);
        encoder.set_bytes(3, &args);
        encoder.dispatch_thread_groups(
            MTLSize {
                width: elements.div_ceil(threads),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: threads,
                height: 1,
                depth: 1,
            },
        );
        Ok(candle_core::Tensor::from((
            Storage::Metal(MetalStorage::new(
                output,
                device.clone(),
                elements,
                DType::F32,
            )),
            gate.shape().clone(),
        )))
    }

    fn span(layout: &Layout, buffer_bytes: usize) -> Result<usize> {
        if !layout.is_contiguous() || layout.dims() != [1, WIDTH] {
            candle_core::bail!("invalid Maya route combine layout");
        }
        let offset = layout
            .start_offset()
            .checked_mul(4)
            .ok_or_else(|| candle_core::Error::Msg("Maya route combine offset overflow".into()))?;
        let end = offset
            .checked_add(WIDTH * 4)
            .ok_or_else(|| candle_core::Error::Msg("Maya route combine span overflow".into()))?;
        if end > buffer_bytes {
            candle_core::bail!("Maya route combine span outside buffer");
        }
        Ok(offset)
    }

    pub(super) fn forward(
        op: &Ordered<'_>,
        first: &MetalStorage,
        layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let guards: [_; ROUTES - 1] = std::array::from_fn(|i| op.tail[i].storage_and_layout());
        let mut inputs = [(first, layout); ROUTES];
        for (i, (storage, layout)) in guards.iter().enumerate() {
            let Storage::Metal(storage) = &**storage else {
                candle_core::bail!("Maya route combine requires Metal storage");
            };
            inputs[i + 1] = (storage, layout);
        }
        let device = first.device();
        let mut offsets = [0; ROUTES];
        // Validate every operand and span before allocating or obtaining an encoder.
        for (i, (storage, layout)) in inputs.iter().enumerate() {
            if storage.dtype() != DType::F32 || storage.device().id() != device.id() {
                candle_core::bail!("Maya route combine requires F32 on one Metal device");
            }
            offsets[i] = span(layout, storage.buffer().length())?;
        }
        let p = pipeline(device)?;
        let threads = p.max_total_threads_per_threadgroup().min(256);
        if threads == 0 {
            candle_core::bail!("Maya route combine has no Metal threads");
        }
        let output = device
            .new_buffer_builder()
            .with_size_for(WIDTH, DType::F32)
            .with_label("maya-ordered-route-combine")
            .build()?;
        let encoder = device.command_encoder()?;
        let encoder = encoder.as_ref();
        encoder.set_compute_pipeline_state(&p);
        for (i, (storage, _)) in inputs.iter().enumerate() {
            encoder.set_input_buffer(i, Some(storage.buffer()), offsets[i]);
        }
        encoder.set_bytes(6, &op.weights);
        encoder.set_output_buffer(7, Some(&output), 0);
        encoder.dispatch_thread_groups(
            MTLSize {
                width: WIDTH.div_ceil(threads),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: threads,
                height: 1,
                depth: 1,
            },
        );
        Ok((
            MetalStorage::new(output, device.clone(), WIDTH, DType::F32),
            Shape::from((1, WIDTH)),
        ))
    }

    const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
kernel void maya_ordered_route_combine_rows(
    device const float *down [[buffer(0)]],
    device const uint *rows [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device float *out [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, t = gid.y;
    if (i >= 5120) return;
    device const uint *r = rows + 6u * t;
    device const float *w = weights + 6u * t;
    volatile float sum = 0.0f;
    volatile float weighted = fma(down[ulong(r[0]) * 5120u + i], w[0], 0.0f);
    sum = sum + weighted;
    weighted = fma(down[ulong(r[1]) * 5120u + i], w[1], 0.0f);
    sum = sum + weighted;
    weighted = fma(down[ulong(r[2]) * 5120u + i], w[2], 0.0f);
    sum = sum + weighted;
    weighted = fma(down[ulong(r[3]) * 5120u + i], w[3], 0.0f);
    sum = sum + weighted;
    weighted = fma(down[ulong(r[4]) * 5120u + i], w[4], 0.0f);
    sum = sum + weighted;
    weighted = fma(down[ulong(r[5]) * 5120u + i], w[5], 0.0f);
    sum = sum + weighted;
    out[ulong(t) * 5120u + i] = sum;
}

kernel void maya_ordered_route_combine(
    device const float *d0 [[buffer(0)]],
    device const float *d1 [[buffer(1)]],
    device const float *d2 [[buffer(2)]],
    device const float *d3 [[buffer(3)]],
    device const float *d4 [[buffer(4)]],
    device const float *d5 [[buffer(5)]],
    constant float *weights [[buffer(6)]],
    device float *out [[buffer(7)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= 5120) return;
    volatile float sum = 0.0f;
    volatile float weighted = fma(d0[i], weights[0], 0.0f);
    sum = sum + weighted;
    weighted = fma(d1[i], weights[1], 0.0f);
    sum = sum + weighted;
    weighted = fma(d2[i], weights[2], 0.0f);
    sum = sum + weighted;
    weighted = fma(d3[i], weights[3], 0.0f);
    sum = sum + weighted;
    weighted = fma(d4[i], weights[4], 0.0f);
    sum = sum + weighted;
    weighted = fma(d5[i], weights[5], 0.0f);
    sum = sum + weighted;
    out[i] = sum;
}

static inline float maya_bf16_round(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7f800000u) != 0x7f800000u)
        bits += 0x7fffu + ((bits >> 16u) & 1u);
    return as_type<float>(bits & 0xffff0000u);
}

kernel void maya_ordered_route_combine_rows_add_bf16(
    device const float *down [[buffer(0)]],
    device const uint *rows [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device float *out [[buffer(3)]],
    device const float *shared [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, t = gid.y;
    if (i >= 5120) return;
    device const uint *r = rows + 6u * t;
    device const float *w = weights + 6u * t;
    volatile float sum = 0.0f;
    volatile float weighted = fma(down[ulong(r[0]) * 5120u + i], w[0], 0.0f);
    sum = sum + weighted;
    weighted = fma(down[ulong(r[1]) * 5120u + i], w[1], 0.0f);
    sum = sum + weighted;
    weighted = fma(down[ulong(r[2]) * 5120u + i], w[2], 0.0f);
    sum = sum + weighted;
    weighted = fma(down[ulong(r[3]) * 5120u + i], w[3], 0.0f);
    sum = sum + weighted;
    weighted = fma(down[ulong(r[4]) * 5120u + i], w[4], 0.0f);
    sum = sum + weighted;
    weighted = fma(down[ulong(r[5]) * 5120u + i], w[5], 0.0f);
    sum = sum + weighted;
    const ulong idx = ulong(t) * 5120u + i;
    volatile float total = sum + shared[idx];
    out[idx] = maya_bf16_round(total);
}

kernel void maya_ordered_route_combine_pair_add_bf16(
    device const float *down_a [[buffer(0)]],
    device const uint *rows [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device float *out [[buffer(3)]],
    device const float *shared [[buffer(4)]],
    device const float *down_b [[buffer(5)]],
    constant uint &rows_a [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, t = gid.y;
    if (i >= 5120) return;
    device const uint *r = rows + 6u * t;
    device const float *w = weights + 6u * t;
    volatile float sum = 0.0f;
    for (uint s = 0u; s < 6u; ++s) {
        const uint row = r[s];
        const float v = (row < rows_a)
            ? down_a[ulong(row) * 5120u + i]
            : down_b[ulong(row - rows_a) * 5120u + i];
        volatile float weighted = fma(v, w[s], 0.0f);
        sum = sum + weighted;
    }
    const ulong idx = ulong(t) * 5120u + i;
    volatile float total = sum + shared[idx];
    out[idx] = maya_bf16_round(total);
}

// Vectorized 4-wide BF16-input route combine + shared add + BF16 round:
// halves DRAM read bandwidth for routed expert `down` buffers.
kernel void maya_ordered_route_combine_rows_bf16in_add_bf16(
    device const ushort *down [[buffer(0)]],
    device const uint *rows [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device float *out [[buffer(3)]],
    device const float *shared [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x * 4u, t = gid.y;
    if (col >= 5120u) return;
    device const uint *r = rows + 6u * t;
    device const float *w = weights + 6u * t;
    float4 sum = float4(0.0f);
    for (uint s = 0u; s < 6u; ++s) {
        const bfloat4 v = as_type<bfloat4>(*(device const packed_ushort4 *)(down + ulong(r[s]) * 5120u + col));
        sum = fma(float4(v), float4(w[s]), sum);
    }
    const ulong idx = ulong(t) * 5120u + col;
    const float4 total = sum + *(device const float4 *)(shared + idx);
    *(device float4 *)(out + idx) = float4(bfloat4(total));
}

kernel void maya_ordered_route_combine_pair_bf16in_add_bf16(
    device const ushort *down_a [[buffer(0)]],
    device const uint *rows [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    device float *out [[buffer(3)]],
    device const float *shared [[buffer(4)]],
    device const ushort *down_b [[buffer(5)]],
    constant uint &rows_a [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]) {
    const uint col = gid.x * 4u, t = gid.y;
    if (col >= 5120u) return;
    device const uint *r = rows + 6u * t;
    device const float *w = weights + 6u * t;
    float4 sum = float4(0.0f);
    for (uint s = 0u; s < 6u; ++s) {
        const uint row = r[s];
        const bfloat4 v = (row < rows_a)
            ? as_type<bfloat4>(*(device const packed_ushort4 *)(down_a + ulong(row) * 5120u + col))
            : as_type<bfloat4>(*(device const packed_ushort4 *)(down_b + ulong(row - rows_a) * 5120u + col));
        sum = fma(float4(v), float4(w[s]), sum);
    }
    const ulong idx = ulong(t) * 5120u + col;
    const float4 total = sum + *(device const float4 *)(shared + idx);
    *(device float4 *)(out + idx) = float4(bfloat4(total));
}

struct SwigluArgs {
    uint n;
    float g_min, g_max, u_min, u_max;
};

// Matches Candle's four-op gate.clamp(-inf, 10) -> silu * up.clamp(-10, 10)
// bit-for-bit, including NaN/Inf/subnormal boundaries (Candle MAX/MIN order).
kernel void maya_clamped_swiglu(
    device const float *gate [[buffer(0)]],
    device const float *up [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant SwigluArgs &a [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= a.n) return;
    const float g0 = gate[i];
    const float u0 = up[i];
    volatile float g1 = g0 > a.g_min ? g0 : a.g_min;
    volatile float g = g1 < a.g_max ? g1 : a.g_max;
    volatile float u1 = u0 > a.u_min ? u0 : a.u_min;
    volatile float u = u1 < a.u_max ? u1 : a.u_max;
    volatile float s = g / (1.0f + exp(-g));
    out[i] = s * u;
}

kernel void maya_clamped_swiglu_bf16(
    device const float *gate [[buffer(0)]],
    device const float *up [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant SwigluArgs &a [[buffer(3)]],
    uint i [[thread_position_in_grid]]) {
    if (i >= a.n) return;
    const float g0 = maya_bf16_round(gate[i]);
    const float u0 = maya_bf16_round(up[i]);
    volatile float g1 = g0 > a.g_min ? g0 : a.g_min;
    volatile float g = g1 < a.g_max ? g1 : a.g_max;
    volatile float u1 = u0 > a.u_min ? u0 : a.u_min;
    volatile float u = u1 < a.u_max ? u1 : a.u_max;
    volatile float s = g / (1.0f + exp(-g));
    volatile float p = s * u;
    out[i] = maya_bf16_round(p);
}
"#;

    #[cfg(test)]
    #[test]
    fn route_combine_invalid_offsets_and_spans() {
        let layout = |offset| Layout::new(Shape::from((1, WIDTH)), vec![WIDTH, 1], offset);
        assert_eq!(span(&layout(3), (WIDTH + 3) * 4).unwrap(), 12);
        assert!(span(&layout(1), WIDTH * 4).is_err());
        assert!(span(&layout(usize::MAX), usize::MAX).is_err());
        assert!(span(&layout(usize::MAX / 4), usize::MAX).is_err());
        assert!(
            span(
                &Layout::new(Shape::from((1, WIDTH)), vec![WIDTH * 2, 2], 0),
                WIDTH * 8
            )
            .is_err()
        );
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use candle_core::Device;

    fn tensors(
        data: [Vec<f32>; ROUTES],
        device: &Device,
        offset: bool,
    ) -> Result<[Tensor; ROUTES]> {
        let rows = data
            .into_iter()
            .enumerate()
            .map(|(i, mut row)| {
                if offset {
                    let prefix = i + 1;
                    let mut backing = vec![f32::NAN; prefix];
                    backing.append(&mut row);
                    backing.push(f32::INFINITY);
                    Tensor::from_vec(backing, WIDTH + prefix + 1, device)?
                        .narrow(0, prefix, WIDTH)?
                        .reshape((1, WIDTH))
                } else {
                    Tensor::from_vec(row, (1, WIDTH), device)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        rows.try_into()
            .map_err(|_| candle_core::Error::Msg("route fixture count differs".into()))
    }

    // The unchanged production graph is the only arithmetic oracle.
    fn reference(downs: &[Tensor; ROUTES], weights: &[f32; ROUTES]) -> Result<Tensor> {
        let mut out = Tensor::zeros((1, WIDTH), DType::F32, downs[0].device())?;
        for (down, &weight) in downs.iter().zip(weights) {
            out = out.add(&down.affine(f64::from(weight), 0.0)?)?;
        }
        Ok(out)
    }

    fn bits(t: &Tensor) -> Result<Vec<u32>> {
        Ok(t.flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect())
    }

    fn exact(downs: &[Tensor; ROUTES], weights: &[f32; ROUTES]) -> Result<()> {
        let expected = bits(&reference(downs, weights)?)?;
        let actual = bits(&ordered(downs, weights)?)?;
        for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(
                a, b,
                "route combine bits differ at column {i}: actual={a:08x}, reference={b:08x}"
            );
        }
        Ok(())
    }

    #[test]
    fn route_combine_real_metal_exact_finite_and_offset_views() -> Result<()> {
        let device = Device::new_metal(0)?;
        let weights = [0.03125, 0.15625, 0.21875, 0.28125, 0.34375, 0.46875];
        let boundary = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            7.0,
            -7.0,
            20.0,
            -20.0,
            448.0,
            -448.0,
            70_000.0,
            -70_000.0,
            1.0039063,
            -1.0039063,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::from_bits(0x007fffff),
            -f32::from_bits(0x007fffff),
            f32::MAX,
            -f32::MAX,
            1.0e-30,
            -1.0e-30,
        ];
        for offset in [false, true] {
            let data = std::array::from_fn(|route| {
                (0..WIDTH)
                    .map(|i| {
                        if i < WIDTH / 2 {
                            boundary[(i + route * 7) % boundary.len()]
                        } else {
                            f32::from_bits(
                                0x3f000000 + ((i * 7919 + route * 104729) % 0x1000000) as u32,
                            ) * if (i + route) % 2 == 0 { 1.0 } else { -1.0 }
                        }
                    })
                    .collect()
            });
            exact(&tensors(data, &device, offset)?, &weights)?;
            let zeros = std::array::from_fn(|r| {
                (0..WIDTH)
                    .map(|i| if (i + r) % 2 == 0 { -0.0 } else { 0.0 })
                    .collect()
            });
            let zeros = tensors(zeros, &device, offset)?;
            exact(&zeros, &weights)?;
            exact(&zeros, &[0.0, -0.0, 0.125, 0.25, 0.5, 1.0])?;
        }
        eprintln!(
            "MAYA_ROUTE_COMBINE_METAL_EXACT: 5120-wide finite, subnormal, signed-zero, offset fixtures"
        );
        device.synchronize()
    }

    #[test]
    fn route_combine_real_metal_exact_order_and_cancellation() -> Result<()> {
        let device = Device::new_metal(0)?;
        let weights = [0.125, 0.25, 0.125, 0.25, 0.5, 0.25];
        let values = [134217728.0, 4.0, -134217728.0, 12.0, -2.0, 2.0];
        let downs = tensors(
            std::array::from_fn(|r| vec![values[r]; WIDTH]),
            &device,
            true,
        )?;
        exact(&downs, &weights)?;
        let mut reordered = downs.clone();
        reordered.swap(1, 2);
        let mut reordered_weights = weights;
        reordered_weights.swap(1, 2);
        let original = bits(&reference(&downs, &weights)?)?;
        let wrong_order = bits(&reference(&reordered, &reordered_weights)?)?;
        assert!(
            original.iter().zip(&wrong_order).all(|(a, b)| a != b),
            "fixture must distinguish route order at every column"
        );
        exact(&reordered, &reordered_weights)?;
        device.synchronize()
    }

    #[test]
    fn route_combine_real_metal_exact_nonfinite() -> Result<()> {
        let device = Device::new_metal(0)?;
        let cases = [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(0xffc01234),
            0.0,
            -0.0,
            1.0,
            -1.0,
        ];
        let downs = tensors(
            std::array::from_fn(|r| {
                (0..WIDTH)
                    .map(|i| cases[(i / 8usize.pow(r as u32) + r) % cases.len()])
                    .collect()
            }),
            &device,
            true,
        )?;
        exact(&downs, &[0.125, 0.25, 0.125, 0.25, 0.5, 0.25])?;
        exact(&downs, &[0.0, -0.0, 0.125, 0.25, 0.5, 1.0])?;
        device.synchronize()
    }

    #[test]
    fn route_combine_rejects_invalid_shape_dtype_device_and_stride() -> Result<()> {
        let device = Device::new_metal(0)?;
        let valid = Tensor::zeros((1, WIDTH), DType::F32, &device)?;
        let mut downs = std::array::from_fn(|_| valid.clone());
        for invalid in [
            Tensor::zeros(WIDTH, DType::F32, &device)?,
            Tensor::zeros((1, WIDTH - 1), DType::F32, &device)?,
            Tensor::zeros((1, WIDTH), DType::F16, &device)?,
            Tensor::zeros((1, WIDTH), DType::F32, &Device::Cpu)?,
            Tensor::zeros((WIDTH, 2), DType::F32, &device)?
                .narrow(1, 0, 1)?
                .transpose(0, 1)?,
            Tensor::zeros((1, WIDTH), DType::F32, &Device::new_metal(0)?)?,
        ] {
            downs[4] = invalid;
            assert!(ordered(&downs, &[0.25; ROUTES]).is_err());
        }
        device.synchronize()
    }

    #[test]
    fn route_combine_pair_and_gpu_route_compact_match_reference() -> Result<()> {
        let device = Device::new_metal(0)?;
        // 1. Pair route combine matches Tensor::cat + ordered_rows_add_bf16 bit-for-bit.
        let rows_a = 11usize;
        let rows_b = 13usize;
        let tokens = 4usize;
        let down_a_v: Vec<f32> = (0..rows_a * WIDTH)
            .map(|i| (((i * 29 + 7) % 101) as f32 - 50.0) / 37.0)
            .collect();
        let down_b_v: Vec<f32> = (0..rows_b * WIDTH)
            .map(|i| (((i * 31 + 13) % 97) as f32 - 48.0) / 33.0)
            .collect();
        let shared_v: Vec<f32> = (0..tokens * WIDTH)
            .map(|i| (((i * 19 + 5) % 83) as f32 - 41.0) / 29.0)
            .collect();
        let down_a = Tensor::from_vec(down_a_v, (rows_a, WIDTH), &device)?;
        let down_b = Tensor::from_vec(down_b_v, (rows_b, WIDTH), &device)?;
        let shared = Tensor::from_vec(shared_v, (tokens, WIDTH), &device)?;
        let map: Vec<u32> = (0..tokens * ROUTES)
            .map(|i| ((i * 7 + 3) % (rows_a + rows_b)) as u32)
            .collect();
        let weights: Vec<f32> = (0..tokens * ROUTES)
            .map(|i| 0.05 + ((i * 11) % 19) as f32 * 0.04)
            .collect();
        let combined = Tensor::cat(&[&down_a, &down_b], 0)?;
        let ref_out = ordered_rows_add_bf16(&combined, &map, &weights, &shared)?;
        let pair_out = ordered_rows_pair_add_bf16(&down_a, &down_b, &map, &weights, &shared)?;
        assert_eq!(bits(&pair_out)?, bits(&ref_out)?);

        // 2. GPU `prefill_mm::route_compact` vs CPU `math::router_top6` across 128 rows.
        let n = 128usize;
        let logits_v: Vec<f32> = (0..n * 384)
            .map(|i| {
                let v = (((i * 17 + 13) % 199) as f32 - 99.0) / 7.0; // [-14.1, +14.1]
                if i % 97 == 0 {
                    25.0
                } else if i % 89 == 0 {
                    -25.0
                } else {
                    v
                }
            })
            .collect();
        let bias_v: Vec<f32> = (0..384)
            .map(|i| (((i * 23 + 5) % 71) as f32 - 35.0) / 40.0)
            .collect();
        let logits_t = Tensor::from_vec(logits_v.clone(), (n, 384), &device)?;
        let gpu_routes =
            crate::architectures::deepseek4_qmatmul::prefill_mm::route_compact(&logits_t, &bias_v)
                .map_err(candle_core::Error::wrap)?
                .expect("Metal route_compact available");
        assert_eq!(gpu_routes.len(), n);
        let mut max_w_diff = 0.0f32;
        for r in 0..n {
            let cpu =
                super::super::math::router_top6(&logits_v[r * 384..(r + 1) * 384], Some(&bias_v))?;
            assert_eq!(
                gpu_routes[r].indices, cpu.indices,
                "route_compact row {r} indices mismatch: gpu={:?} cpu={:?}",
                gpu_routes[r].indices, cpu.indices
            );
            for s in 0..6 {
                let d = (gpu_routes[r].weights[s] - cpu.weights[s]).abs();
                max_w_diff = max_w_diff.max(d);
                assert!(
                    d <= 1e-6,
                    "route_compact row {r} slot {s} weight mismatch: gpu={} cpu={}",
                    gpu_routes[r].weights[s],
                    cpu.weights[s]
                );
            }
        }
        eprintln!("route_compact parity passed across {n} rows (max_w_diff={max_w_diff:e})");
        device.synchronize()
    }
}
