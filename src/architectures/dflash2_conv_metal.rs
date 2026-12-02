use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use candle_core::backend::BackendStorage;
use candle_core::metal_backend::DeviceId;
use candle_core::{CpuStorage, CustomOp3, DType, Layout, MetalStorage, Result, Shape, Tensor};
use candle_metal_kernels::metal::ComputePipeline;

const DFLASH_CONV_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void dinf_dflash_dynamic_conv_f32(
    device const float *input [[buffer(0)]],
    device const float *coefficients [[buffer(1)]],
    device const float *base [[buffer(2)]],
    device float *output [[buffer(3)]],
    constant uint &elements [[buffer(4)]],
    constant uint &seq_len [[buffer(5)]],
    constant uint &hidden_size [[buffer(6)]],
    constant uint &groups [[buffer(7)]],
    constant uint &kernel_size [[buffer(8)]],
    constant uint &group_size [[buffer(9)]],
    constant uint &side [[buffer(10)]],
    uint index [[thread_position_in_grid]]) {
  if (index >= elements) {
    return;
  }

  const uint hidden = index % hidden_size;
  const uint token_row = index / hidden_size;
  const uint position = token_row % seq_len;
  const uint batch = token_row / seq_len;
  const uint group = hidden / group_size;
  float value = 0.0f;
  for (uint tap = 0; tap < kernel_size && tap <= position; ++tap) {
    const uint coefficient_index =
        ((((batch * seq_len + position) * 2 + side) * kernel_size + tap) *
            groups) + group;
    const uint base_index = (side * kernel_size + tap) * hidden_size + hidden;
    const uint input_index =
        ((batch * seq_len + position - tap) * hidden_size) + hidden;
    value += (coefficients[coefficient_index] + base[base_index]) * input[input_index];
  }
  output[index] = value;
}

kernel void dinf_rolling_kv_append_f16(
    device const half *old_src [[buffer(0)]],
    device const half *new_src [[buffer(1)]],
    device half *output [[buffer(2)]],
    constant uint &elements [[buffer(3)]],
    constant uint &total_len [[buffer(4)]],
    constant uint &old_keep [[buffer(5)]],
    constant uint &old_start [[buffer(6)]],
    constant uint &old_head_stride [[buffer(7)]],
    constant uint &new_start [[buffer(8)]],
    constant uint &new_head_stride [[buffer(9)]],
    constant uint &head_dim [[buffer(10)]],
    uint index [[thread_position_in_grid]]) {
  if (index >= elements) {
    return;
  }
  const uint d = index % head_dim;
  const uint row = index / head_dim;
  const uint pos = row % total_len;
  const uint head = row / total_len;
  if (pos < old_keep) {
    output[index] = old_src[head * old_head_stride + (old_start + pos) * head_dim + d];
  } else {
    const uint new_pos = pos - old_keep;
    output[index] = new_src[head * new_head_stride + (new_start + new_pos) * head_dim + d];
  }
}

kernel void dinf_kv_norm_rope_f16(
    device const float *k_raw [[buffer(0)]],
    device const float *v_raw [[buffer(1)]],
    device const float *k_weight [[buffer(2)]],
    device const float *cos_table [[buffer(3)]],
    device const float *sin_table [[buffer(4)]],
    device half *out [[buffer(5)]],
    constant uint &seq_len [[buffer(6)]],
    constant uint &heads [[buffer(7)]],
    constant uint &head_dim [[buffer(8)]],
    constant uint &elements [[buffer(9)]],
    constant uint &start_pos [[buffer(10)]],
    constant float &eps [[buffer(11)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sg_sums[32];
  const uint token = row % seq_len;
  const uint lane_head = row / seq_len;
  const uint head = lane_head % heads;
  const uint lane = lane_head / heads;
  const uint source_offset = ((lane * seq_len + token) * heads + head) * head_dim;
  const uint output_offset = row * head_dim;

  float sum_sq = 0.0f;
  for (uint column = tid; column < head_dim; column += threads) {
    const float kv = k_raw[source_offset + column];
    sum_sq += kv * kv;
    out[elements + output_offset + column] = half(v_raw[source_offset + column]);
  }
  const float sg_sum = simd_sum(sum_sq);
  if (simd_lane == 0) {
    sg_sums[simd_id] = sg_sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint num_sg = (threads + 31u) >> 5;
  const float total_sq = simd_sum(simd_lane < num_sg ? sg_sums[simd_lane] : 0.0f);
  const float inv_rms = rsqrt(total_sq / float(head_dim) + eps);
  const uint half_dim = head_dim / 2;
  const uint table = (start_pos + token) * half_dim;
  for (uint column = tid; column < half_dim; column += threads) {
    const float x1 = k_raw[source_offset + column] * inv_rms * k_weight[column];
    const float x2 = k_raw[source_offset + column + half_dim] * inv_rms
        * k_weight[column + half_dim];
    const float c = cos_table[table + column];
    const float s = sin_table[table + column];
    out[output_offset + column] = half(x1 * c - x2 * s);
    out[output_offset + column + half_dim] = half(x1 * s + x2 * c);
  }
}
"#;

static PIPELINES: OnceLock<Mutex<HashMap<(DeviceId, &'static str), ComputePipeline>>> =
    OnceLock::new();

fn pipeline(device: &candle_core::MetalDevice, name: &'static str) -> Result<ComputePipeline> {
    let pipelines = PIPELINES.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (device.id(), name);
    if let Some(pipeline) = pipelines.lock().unwrap().get(&key) {
        return Ok(pipeline.clone());
    }
    let library = device
        .metal_device()
        .new_library_with_source(DFLASH_CONV_MSL, None)
        .map_err(candle_core::Error::wrap)?;
    let function = library
        .get_function(name, None)
        .map_err(candle_core::Error::wrap)?;
    let pipeline = device
        .metal_device()
        .new_compute_pipeline_state_with_function(&function)
        .map_err(candle_core::Error::wrap)?;
    pipelines.lock().unwrap().insert(key, pipeline.clone());
    Ok(pipeline)
}

struct DFlashDynamicConv {
    side: usize,
    kernel_size: usize,
    group_size: usize,
}

impl CustomOp3 for DFlashDynamicConv {
    fn name(&self) -> &'static str {
        "dinf-metal-dflash-dynamic-conv"
    }

    fn cpu_fwd(
        &self,
        _input: &CpuStorage,
        _input_layout: &Layout,
        _coefficients: &CpuStorage,
        _coefficients_layout: &Layout,
        _base: &CpuStorage,
        _base_layout: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("DFlash dynamic convolution is only dispatched on Metal")
    }

    fn metal_fwd(
        &self,
        input: &MetalStorage,
        input_layout: &Layout,
        coefficients: &MetalStorage,
        coefficients_layout: &Layout,
        base: &MetalStorage,
        base_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        if input.dtype() != DType::F32
            || coefficients.dtype() != DType::F32
            || base.dtype() != DType::F32
            || !input_layout.is_contiguous()
            || !coefficients_layout.is_contiguous()
            || !base_layout.is_contiguous()
        {
            candle_core::bail!("DFlash dynamic convolution requires contiguous f32 inputs")
        }
        if input.device().id() != coefficients.device().id()
            || input.device().id() != base.device().id()
        {
            candle_core::bail!("DFlash dynamic convolution inputs are on different devices")
        }
        let (batch, seq_len, hidden_size) = input_layout.shape().dims3()?;
        if self.side >= 2
            || self.kernel_size == 0
            || self.group_size == 0
            || !hidden_size.is_multiple_of(self.group_size)
        {
            candle_core::bail!("DFlash dynamic convolution geometry differs")
        }
        let groups = hidden_size / self.group_size;
        let coefficient_elements = batch * seq_len * 2 * self.kernel_size * groups;
        if coefficients_layout.shape().elem_count() != coefficient_elements
            || base_layout.shape().elem_count() != 2 * self.kernel_size * hidden_size
        {
            candle_core::bail!(
                "DFlash dynamic convolution coefficient shape differs: coefficients {:?} ({} elements, expected {coefficient_elements}), base {:?} ({} elements, expected {})",
                coefficients_layout.shape(),
                coefficients_layout.shape().elem_count(),
                base_layout.shape(),
                base_layout.shape().elem_count(),
                2 * self.kernel_size * hidden_size,
            )
        }
        let elements = input_layout.shape().elem_count();
        if [
            elements,
            seq_len,
            hidden_size,
            groups,
            self.kernel_size,
            self.group_size,
            self.side,
        ]
        .into_iter()
        .any(|value| value > u32::MAX as usize)
        {
            candle_core::bail!("DFlash dynamic convolution geometry exceeds u32")
        }

        let device = input.device();
        let output = device
            .new_buffer_builder()
            .with_size_for(elements, DType::F32)
            .with_label("dinf-dflash-dynamic-conv")
            .build()?;
        let pipeline = pipeline(device, "dinf_dflash_dynamic_conv_f32")?;
        let encoder = device.command_encoder()?;
        encoder.set_label("dinf-dflash-dynamic-conv");
        encoder.set_compute_pipeline_state(&pipeline);
        let encoder_ref: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
        encoder_ref.set_input_buffer(
            0,
            Some(input.buffer()),
            input_layout.start_offset() * DType::F32.size_in_bytes(),
        );
        encoder_ref.set_input_buffer(
            1,
            Some(coefficients.buffer()),
            coefficients_layout.start_offset() * DType::F32.size_in_bytes(),
        );
        encoder_ref.set_input_buffer(
            2,
            Some(base.buffer()),
            base_layout.start_offset() * DType::F32.size_in_bytes(),
        );
        encoder_ref.set_output_buffer(3, Some(&output), 0);
        encoder_ref.set_bytes(4, &(elements as u32));
        encoder_ref.set_bytes(5, &(seq_len as u32));
        encoder_ref.set_bytes(6, &(hidden_size as u32));
        encoder_ref.set_bytes(7, &(groups as u32));
        encoder_ref.set_bytes(8, &(self.kernel_size as u32));
        encoder_ref.set_bytes(9, &(self.group_size as u32));
        encoder_ref.set_bytes(10, &(self.side as u32));
        encoder_ref.dispatch_threads(
            objc2_metal::MTLSize {
                width: elements,
                height: 1,
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: pipeline.max_total_threads_per_threadgroup().min(256),
                height: 1,
                depth: 1,
            },
        );
        Ok((
            MetalStorage::new(output, device.clone(), elements, DType::F32),
            input_layout.shape().clone(),
        ))
    }
}

pub(super) fn try_dynamic_conv(
    input: &Tensor,
    coefficients: &Tensor,
    base: &Tensor,
    side: usize,
    kernel_size: usize,
    group_size: usize,
) -> Result<Option<Tensor>> {
    if !input.device().is_metal()
        || input.dtype() != DType::F32
        || coefficients.dtype() != DType::F32
        || base.dtype() != DType::F32
    {
        return Ok(None);
    }
    input
        .apply_op3_no_bwd(
            coefficients,
            base,
            &DFlashDynamicConv {
                side,
                kernel_size,
                group_size,
            },
        )
        .map(Some)
}

/// Append `new` onto an optional rolling F16 KV window of at most `keep` rows
/// directly into one exact-sized Metal private buffer (no intermediate `cat`
/// allocation or second persistent copy).
pub(super) fn try_append_rolling_kv_f16(
    old: Option<&Tensor>,
    new: &Tensor,
    keep: usize,
) -> Result<Option<Tensor>> {
    if !new.device().is_metal() || new.dtype() != DType::F16 || keep == 0 {
        return Ok(None);
    }
    let (batch, heads, incoming, head_dim) = match new.dims4() {
        Ok(dims) => dims,
        Err(_) => return Ok(None),
    };
    if batch != 1 || heads == 0 || incoming == 0 || head_dim == 0 {
        return Ok(None);
    }
    let (new_storage, new_layout) = new.storage_and_layout();
    let candle_core::Storage::Metal(new_metal) = &*new_storage else {
        return Ok(None);
    };
    let new_strides = new_layout.stride();
    if new_strides.len() != 4 || new_strides[3] != 1 || new_strides[2] != head_dim {
        return Ok(None);
    }
    let new_keep = incoming.min(keep);
    let new_start = incoming - new_keep;
    let new_head_stride = new_strides[1];

    let (old_keep, old_start, old_head_stride, old_guard) = if incoming >= keep {
        (0usize, 0usize, 0usize, None)
    } else if let Some(old_tensor) = old {
        if !old_tensor.device().same_device(new.device()) || old_tensor.dtype() != DType::F16 {
            return Ok(None);
        }
        let (ob, oh, old_len, od) = match old_tensor.dims4() {
            Ok(dims) => dims,
            Err(_) => return Ok(None),
        };
        if ob != 1 || oh != heads || od != head_dim {
            return Ok(None);
        }
        let (old_storage, old_layout) = old_tensor.storage_and_layout();
        let old_strides = old_layout.stride();
        if old_strides.len() != 4 || old_strides[3] != 1 || old_strides[2] != head_dim {
            return Ok(None);
        }
        if !matches!(&*old_storage, candle_core::Storage::Metal(_)) {
            return Ok(None);
        }
        let old_keep = old_len.min(keep.saturating_sub(new_keep));
        let old_start = old_len - old_keep;
        let old_head_stride = old_strides[1];
        (
            old_keep,
            old_start,
            old_head_stride,
            Some((old_storage, old_layout)),
        )
    } else {
        (0usize, 0usize, 0usize, None)
    };

    let total_len = old_keep + new_keep;
    let Some(elements) = heads
        .checked_mul(total_len)
        .and_then(|v| v.checked_mul(head_dim))
    else {
        return Ok(None);
    };
    if [
        elements,
        total_len,
        old_keep,
        old_start,
        old_head_stride,
        new_start,
        new_head_stride,
        head_dim,
    ]
    .into_iter()
    .any(|v| v > u32::MAX as usize)
    {
        return Ok(None);
    }

    let device = new_metal.device().clone();
    let output = device.new_private_buffer(elements, DType::F16, "dflash-rolling-kv")?;
    let pipeline = pipeline(&device, "dinf_rolling_kv_append_f16")?;
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-rolling-kv-append-f16");
    encoder.set_compute_pipeline_state(&pipeline);
    let encoder_ref: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    let elem_bytes = DType::F16.size_in_bytes();
    if let Some((ref old_storage, old_layout)) = old_guard {
        let candle_core::Storage::Metal(old_metal) = &**old_storage else {
            unreachable!();
        };
        encoder_ref.set_input_buffer(
            0,
            Some(old_metal.buffer()),
            old_layout.start_offset() * elem_bytes,
        );
    } else {
        encoder_ref.set_input_buffer(
            0,
            Some(new_metal.buffer()),
            new_layout.start_offset() * elem_bytes,
        );
    }
    encoder_ref.set_input_buffer(
        1,
        Some(new_metal.buffer()),
        new_layout.start_offset() * elem_bytes,
    );
    encoder_ref.set_output_buffer(2, Some(&output), 0);
    encoder_ref.set_bytes(3, &(elements as u32));
    encoder_ref.set_bytes(4, &(total_len as u32));
    encoder_ref.set_bytes(5, &(old_keep as u32));
    encoder_ref.set_bytes(6, &(old_start as u32));
    encoder_ref.set_bytes(7, &(old_head_stride as u32));
    encoder_ref.set_bytes(8, &(new_start as u32));
    encoder_ref.set_bytes(9, &(new_head_stride as u32));
    encoder_ref.set_bytes(10, &(head_dim as u32));
    encoder_ref.dispatch_threads(
        objc2_metal::MTLSize {
            width: elements,
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: pipeline.max_total_threads_per_threadgroup().min(256),
            height: 1,
            depth: 1,
        },
    );
    drop(encoder);
    let storage = MetalStorage::new(output, device, elements, DType::F16);
    Ok(Some(Tensor::from((
        candle_core::Storage::Metal(storage),
        Shape::from((1, heads, total_len, head_dim)),
    ))))
}

/// Fuse K head-RMSNorm + NeoX RoPE + transpose + F16 cast together with V
/// transpose + F16 cast in a single Metal dispatch, returning `(k_f16, v_f16)`
/// shaped `[batch, heads, seq_len, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_fused_kv_norm_rope_f16(
    k_raw: &Tensor,
    v_raw: &Tensor,
    k_weight: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    start_pos: usize,
    batch: usize,
    seq_len: usize,
    heads: usize,
    head_dim: usize,
    eps: f32,
) -> Result<Option<(Tensor, Tensor)>> {
    let Some(fused_dim) = heads.checked_mul(head_dim) else {
        return Ok(None);
    };
    if !k_raw.device().is_metal()
        || [k_raw, v_raw, k_weight, cos, sin].iter().any(|t| {
            t.dtype() != DType::F32 || !t.is_contiguous() || !t.device().same_device(k_raw.device())
        })
        || k_raw.dims() != [batch, seq_len, fused_dim]
        || v_raw.dims() != [batch, seq_len, fused_dim]
        || k_weight.dims() != [head_dim]
        || head_dim == 0
        || !head_dim.is_multiple_of(2)
        || cos.dims() != sin.dims()
        || cos.dims().len() != 2
        || cos.dim(1)? != head_dim / 2
        || start_pos
            .checked_add(seq_len)
            .is_none_or(|end| end > cos.dim(0).unwrap_or(0))
    {
        return Ok(None);
    }
    let Some(rows) = batch
        .checked_mul(heads)
        .and_then(|v| v.checked_mul(seq_len))
    else {
        return Ok(None);
    };
    let Some(elements) = rows.checked_mul(head_dim) else {
        return Ok(None);
    };
    let Some(total_elements) = elements.checked_mul(2) else {
        return Ok(None);
    };
    if rows == 0
        || [seq_len, heads, head_dim, elements, start_pos]
            .into_iter()
            .any(|v| v > u32::MAX as usize)
    {
        return Ok(None);
    }

    let (k_guard, k_layout) = k_raw.storage_and_layout();
    let (v_guard, v_layout) = v_raw.storage_and_layout();
    let (w_guard, w_layout) = k_weight.storage_and_layout();
    let (c_guard, c_layout) = cos.storage_and_layout();
    let (s_guard, s_layout) = sin.storage_and_layout();
    let (
        candle_core::Storage::Metal(k_metal),
        candle_core::Storage::Metal(v_metal),
        candle_core::Storage::Metal(w_metal),
        candle_core::Storage::Metal(c_metal),
        candle_core::Storage::Metal(s_metal),
    ) = (&*k_guard, &*v_guard, &*w_guard, &*c_guard, &*s_guard)
    else {
        return Ok(None);
    };

    let device = k_metal.device().clone();
    let output = device
        .new_buffer_builder()
        .with_size_for(total_elements, DType::F16)
        .with_label("dinf-kv-norm-rope-f16")
        .build()?;
    let pipeline = pipeline(&device, "dinf_kv_norm_rope_f16")?;
    let max_threads = pipeline.max_total_threads_per_threadgroup().max(1);
    let max_pow2 = 1usize << max_threads.ilog2();
    let threads = head_dim
        .div_ceil(2)
        .next_power_of_two()
        .min(max_pow2)
        .max(1);
    let encoder = device.command_encoder()?;
    encoder.set_label("dinf-kv-norm-rope-f16");
    encoder.set_compute_pipeline_state(&pipeline);
    let encoder_ref: &candle_metal_kernels::metal::ComputeCommandEncoder = encoder.as_ref();
    let f32_bytes = DType::F32.size_in_bytes();
    encoder_ref.set_input_buffer(
        0,
        Some(k_metal.buffer()),
        k_layout.start_offset() * f32_bytes,
    );
    encoder_ref.set_input_buffer(
        1,
        Some(v_metal.buffer()),
        v_layout.start_offset() * f32_bytes,
    );
    encoder_ref.set_input_buffer(
        2,
        Some(w_metal.buffer()),
        w_layout.start_offset() * f32_bytes,
    );
    encoder_ref.set_input_buffer(
        3,
        Some(c_metal.buffer()),
        c_layout.start_offset() * f32_bytes,
    );
    encoder_ref.set_input_buffer(
        4,
        Some(s_metal.buffer()),
        s_layout.start_offset() * f32_bytes,
    );
    encoder_ref.set_output_buffer(5, Some(&output), 0);
    encoder_ref.set_bytes(6, &(seq_len as u32));
    encoder_ref.set_bytes(7, &(heads as u32));
    encoder_ref.set_bytes(8, &(head_dim as u32));
    encoder_ref.set_bytes(9, &(elements as u32));
    encoder_ref.set_bytes(10, &(start_pos as u32));
    encoder_ref.set_bytes(11, &eps);
    encoder_ref.dispatch_thread_groups(
        objc2_metal::MTLSize {
            width: rows,
            height: 1,
            depth: 1,
        },
        objc2_metal::MTLSize {
            width: threads,
            height: 1,
            depth: 1,
        },
    );
    drop(encoder);
    let packed = Tensor::from((
        candle_core::Storage::Metal(MetalStorage::new(
            output,
            device,
            total_elements,
            DType::F16,
        )),
        Shape::from(total_elements),
    ));
    let k = packed
        .narrow(0, 0, elements)?
        .reshape((batch, heads, seq_len, head_dim))?;
    let v = packed
        .narrow(0, elements, elements)?
        .reshape((batch, heads, seq_len, head_dim))?;
    Ok(Some((k, v)))
}

#[cfg(test)]
mod tests {
    use candle_core::{DType, Device, Tensor};

    use super::{try_append_rolling_kv_f16, try_dynamic_conv, try_fused_kv_norm_rope_f16};

    #[test]
    fn fused_kv_norm_rope_f16_matches_separate() -> candle_core::Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        let (batch, seq_len, heads, head_dim, start_pos) = (1, 5, 4, 64, 7);
        let k_raw = Tensor::from_vec(
            (0..batch * seq_len * heads * head_dim)
                .map(|i| ((i as f32) * 0.017).sin() * 0.8)
                .collect::<Vec<_>>(),
            (batch, seq_len, heads * head_dim),
            &device,
        )?;
        let v_raw = Tensor::from_vec(
            (0..batch * seq_len * heads * head_dim)
                .map(|i| ((i as f32) * 0.023).cos() * 0.6)
                .collect::<Vec<_>>(),
            (batch, seq_len, heads * head_dim),
            &device,
        )?;
        let weight = Tensor::from_vec(
            (0..head_dim)
                .map(|i| 0.8 + (i as f32) * 0.005)
                .collect::<Vec<_>>(),
            head_dim,
            &device,
        )?;
        let cos = Tensor::from_vec(
            (0..(start_pos + seq_len + 2) * (head_dim / 2))
                .map(|i| ((i as f32) * 0.031).cos())
                .collect::<Vec<_>>(),
            (start_pos + seq_len + 2, head_dim / 2),
            &device,
        )?;
        let sin = Tensor::from_vec(
            (0..(start_pos + seq_len + 2) * (head_dim / 2))
                .map(|i| ((i as f32) * 0.031).sin())
                .collect::<Vec<_>>(),
            (start_pos + seq_len + 2, head_dim / 2),
            &device,
        )?;

        let (actual_k, actual_v) = try_fused_kv_norm_rope_f16(
            &k_raw, &v_raw, &weight, &cos, &sin, start_pos, batch, seq_len, heads, head_dim, 1e-6,
        )?
        .unwrap();
        let expected_k = super::super::fused_norm_metal::try_fused_head_rms_norm_rope(
            &k_raw, &weight, &cos, &sin, start_pos, batch, seq_len, heads, head_dim, 1e-6,
        )?
        .unwrap()
        .to_dtype(DType::F16)?;
        let expected_v = v_raw
            .reshape((batch, seq_len, heads, head_dim))?
            .transpose(1, 2)?
            .contiguous()?
            .to_dtype(DType::F16)?;

        let ak = actual_k
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let ek = expected_k
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let av = actual_v
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let ev = expected_v
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(av, ev);
        let max_k = ak
            .iter()
            .zip(&ek)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_k <= 2e-3, "fused KV norm+rope F16 drifted by {max_k}");
        Ok(())
    }

    #[test]
    fn rolling_kv_append_f16_matches_cat_with_exact_buffer() -> candle_core::Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        let heads = 2usize;
        let head_dim = 8usize;
        let old = Tensor::from_vec(
            (0..heads * 5 * head_dim)
                .map(|i| i as f32 * 0.25)
                .collect::<Vec<_>>(),
            (1, heads, 5, head_dim),
            &device,
        )?
        .to_dtype(DType::F16)?;
        let fresh_backed = Tensor::from_vec(
            (0..heads * 10 * head_dim)
                .map(|i| 100.0 + i as f32 * 0.5)
                .collect::<Vec<_>>(),
            (1, heads, 10, head_dim),
            &device,
        )?
        .to_dtype(DType::F16)?;
        // Non-contiguous dim-2 narrow slice to match rolling cache unit tests.
        let fresh = fresh_backed.narrow(2, 2, 4)?;
        let keep = 6usize;

        let actual = try_append_rolling_kv_f16(Some(&old), &fresh, keep)?.unwrap();
        let expected = Tensor::cat(&[&old, &fresh], 2)?.narrow(2, 3, keep)?;
        assert_eq!(actual.dims(), expected.dims());
        let expected_bytes = actual.elem_count() * DType::F16.size_in_bytes();
        let (storage, layout) = actual.storage_and_layout();
        assert_eq!(layout.start_offset(), 0);
        let candle_core::Storage::Metal(metal) = &*storage else {
            panic!("expected Metal storage");
        };
        assert_eq!(metal.buffer().length(), expected_bytes);
        drop(storage);

        let a = actual
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let e = expected
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(a, e);

        // Replacement when incoming >= keep with no old history.
        let replaced = try_append_rolling_kv_f16(Some(&old), &fresh, 3)?.unwrap();
        let expected_rep = fresh.narrow(2, 1, 3)?;
        assert_eq!(
            replaced
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            expected_rep
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
        );
        Ok(())
    }

    #[test]
    fn dynamic_conv_matches_cpu_reference() -> candle_core::Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        let (batch, seq_len, hidden_size, group_size, kernel_size) = (1, 5, 48, 16, 2);
        let groups = hidden_size / group_size;
        let input_values = (0..batch * seq_len * hidden_size)
            .map(|index| (index as f32 - 97.0) / 53.0)
            .collect::<Vec<_>>();
        let coefficient_values = (0..batch * seq_len * 2 * kernel_size * groups)
            .map(|index| (index as f32 - 31.0) / 101.0)
            .collect::<Vec<_>>();
        let base_values = (0..2 * kernel_size * hidden_size)
            .map(|index| (index as f32 - 7.0) / 37.0)
            .collect::<Vec<_>>();
        let input = Tensor::from_vec(input_values.clone(), (batch, seq_len, hidden_size), &device)?;
        let coefficients = Tensor::from_vec(
            coefficient_values.clone(),
            (batch, seq_len, 2 * kernel_size * groups),
            &device,
        )?;
        let base = Tensor::from_vec(base_values.clone(), (2, kernel_size, hidden_size), &device)?;

        for side in 0..2 {
            let output =
                try_dynamic_conv(&input, &coefficients, &base, side, kernel_size, group_size)?
                    .unwrap()
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
            let mut expected = vec![0.0f32; input_values.len()];
            for batch_index in 0..batch {
                for position in 0..seq_len {
                    for hidden in 0..hidden_size {
                        let group = hidden / group_size;
                        for tap in 0..kernel_size.min(position + 1) {
                            let coefficient_index =
                                ((((batch_index * seq_len + position) * 2 + side) * kernel_size
                                    + tap)
                                    * groups)
                                    + group;
                            let base_index = (side * kernel_size + tap) * hidden_size + hidden;
                            let input_index =
                                ((batch_index * seq_len + position - tap) * hidden_size) + hidden;
                            let output_index =
                                ((batch_index * seq_len + position) * hidden_size) + hidden;
                            expected[output_index] += (coefficient_values[coefficient_index]
                                + base_values[base_index])
                                * input_values[input_index];
                        }
                    }
                }
            }
            for (actual, expected) in output.iter().zip(&expected) {
                assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
            }
        }
        Ok(())
    }
}
