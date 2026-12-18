//! Qwen 4 (`qwen4exp`) hybrid multimodal MoE decoder stage.
//!
//! Architectural reference: `ggml-org/llama.cpp/src/models/qwen4exp.cpp` and
//! `llama-memory-hybrid-idx.cpp`.
//!
//! Key architectural components for Qwen4-35B-A3B (`40` trunk layers, `hidden=2048`):
//! - **HyperConnections** (`hc_count=4, hc_low_rank=256`): replaces every layer
//!   norm (including the final output norm) with 4 parallel residual streams
//!   `[T, 4, 2048]` mixed via grouped RMSNorm + low-rank SiLU gate + sigmoid
//!   stream averaging, and combined back via `2 * sigmoid(inject)`.
//! - **Per-Layer N-gram Embedding (PLE)** at layer `1`: lazy disk-backed gather
//!   from the 160M-row `per_layer_token_embd.weight` table (14–41 GB kept on
//!   disk, never loaded into RAM/VRAM), hashed on CPU with exact 64-bit
//!   multipliers and EOS window reset, gated via signed-sqrt key/query dot
//!   product, and refined by a causal dilated depthwise Conv1D (`kern=4, dil=3`).
//! - **Gated DeltaNet** (30 recurrent layers, 3 of every 4): shares Qwen3.5's
//!   linear recurrent delta-rule scan (reusing Metal/CUDA kernels) with merged
//!   `attn_qkv_gate` and `ssm_beta_alpha` (`[beta | alpha]`) projections, and
//!   uses a **`sigmoid(z)`** output gate instead of Qwen3.5's `silu(z)`.
//! - **Qwen Sparse Attention (QSA)** (10 full-attention layers, every 4th layer):
//!   Gated GQA (`16` Q heads, `2` KV heads, `head_dim=256`) with partial
//!   interleaved M-RoPE (`64` dims, `[11, 11, 10]`), plus a 4-head MQA k-pool
//!   indexer (`compress_ratio=4, budget=2048`). Below 2052 tokens all causal
//!   keys fit within the budget and run fused FlashAttention/SDPA directly;
//!   beyond 2051 tokens each query gathers only its top-512 pooled blocks plus
//!   incomplete tail (`<= 2051` keys), keeping attention `O(1)` up to 1M context.
//! - **Sparse MoE FFN** (`256` routed experts, `top_k=8`, `ffn=512`, normalized
//!   softmax routing) + sigmoid-gated shared expert (`ffn_gate_inp_shexp`).

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result};
use candle_core::quantized::k_quants::{
    BlockQ2K, BlockQ3K, BlockQ4_0, BlockQ4_1, BlockQ4K, BlockQ5_0, BlockQ5_1, BlockQ5K, BlockQ6K,
    BlockQ8_0,
};
use candle_core::quantized::{GgmlDType, GgmlType, QTensor};
use candle_core::{D, DType, Device, Module, Tensor};
use half::{bf16, f16};

#[cfg(target_os = "macos")]
use super::DeltaNetReplay;
use super::SpeculativeBatchOutput;
use super::activation::softplus;
#[cfg(any(target_os = "macos", feature = "cuda"))]
use super::indexed_moe::{IndexedMoeMatMul, indexed_moe_available, weighted_route_sum};
use super::qwen35::{Qwen35QMatMul, packed_embedding_rows, prepare_packed_embedding};
use super::{
    DeltaNetCache, DeltaNetSnapshots, DeltaNetSpeculativeState, LayerCache, ModelArchitecture,
    MropePositionIds, PreallocatedKvCache, SpeculativeSharedWeights, StageInput, StageOutput,
    copy_persistent_tensor, try_fused_f16_sdpa_native,
};
use crate::deepseek4_gguf::{DeepSeek4DType, RawGgufSource, RawTensorInfo};
use crate::gguf_loader::{
    GgufMetadata, LayerRange, Qwen4ExpMetadata, Qwen4PleMetadata, Qwen4StreamingLoader,
    StageTensors,
};
use crate::qmatmul::QMatMul;
use crate::turboquant::TurboQuantConfig;
use std::path::Path;

const PLE_TENSOR_NAME: &str = "per_layer_token_embd.weight";
const ROUTE_WEIGHT_FLOOR: f32 = 1e-20;

// ── Per-phase layer profiler (gated by `profiling::layer_profiling_enabled()`) ──

#[derive(Default)]
struct Qwen4Profile {
    calls: u64,
    tokens: u64,
    embed_ns: u64,
    ple_ns: u64,
    hc_attn_ns: u64,
    deltanet_ns: u64,
    qsa_ns: u64,
    hc_attn_combine_ns: u64,
    hc_ffn_ns: u64,
    moe_route_ns: u64,
    moe_experts_ns: u64,
    moe_shared_ns: u64,
    hc_ffn_combine_ns: u64,
    head_lm_ns: u64,
}

static QWEN4_PROFILE: std::sync::OnceLock<std::sync::Mutex<Qwen4Profile>> =
    std::sync::OnceLock::new();

#[inline]
fn profile_enabled() -> bool {
    super::profiling::layer_profiling_enabled()
}

fn profile_record(f: impl FnOnce(&mut Qwen4Profile)) {
    let lock = QWEN4_PROFILE.get_or_init(|| std::sync::Mutex::new(Qwen4Profile::default()));
    if let Ok(mut guard) = lock.lock() {
        f(&mut guard);
    }
}

/// Reset accumulated Qwen4 layer timing counters.
pub fn reset_layer_profile() {
    profile_record(|p| *p = Qwen4Profile::default());
}

/// Print accumulated Qwen4 per-phase timings collected while layer profiling is enabled.
pub fn report_layer_profile() {
    let lock = QWEN4_PROFILE.get_or_init(|| std::sync::Mutex::new(Qwen4Profile::default()));
    let Ok(p) = lock.lock() else {
        return;
    };
    if p.calls == 0 {
        return;
    }
    let c = p.calls as f64;
    let ms = |ns: u64| (ns as f64) / 1e6 / c;
    let total_ns = p.embed_ns
        + p.ple_ns
        + p.hc_attn_ns
        + p.deltanet_ns
        + p.qsa_ns
        + p.hc_attn_combine_ns
        + p.hc_ffn_ns
        + p.moe_route_ns
        + p.moe_experts_ns
        + p.moe_shared_ns
        + p.hc_ffn_combine_ns
        + p.head_lm_ns;
    eprintln!(
        "qwen4_profile (calls={}, avg_toks={:.1}, total={:.2} ms/call): embed={:.2} ple={:.2} hc_attn={:.2} deltanet={:.2} qsa={:.2} hc_acomb={:.2} hc_ffn={:.2} moe_route={:.2} moe_exp={:.2} moe_sh={:.2} hc_fcomb={:.2} head_lm={:.2}",
        p.calls,
        p.tokens as f64 / c,
        ms(total_ns),
        ms(p.embed_ns),
        ms(p.ple_ns),
        ms(p.hc_attn_ns),
        ms(p.deltanet_ns),
        ms(p.qsa_ns),
        ms(p.hc_attn_combine_ns),
        ms(p.hc_ffn_ns),
        ms(p.moe_route_ns),
        ms(p.moe_experts_ns),
        ms(p.moe_shared_ns),
        ms(p.hc_ffn_combine_ns),
        ms(p.head_lm_ns),
    );
}

#[inline]
fn sync_now(device: &Device) -> std::time::Instant {
    let _ = device.synchronize();
    std::time::Instant::now()
}

// ── Shared helpers (reused by qwen4_mtp) ────────────────────────────────────

/// Linear projection for Qwen4 trunk & MTP blocks.
///
/// Keeps BF16 structural weights (`hc_*`, `ssm_beta_alpha`, `indexer.*`) in
/// native 2-byte BF16 on Metal instead of widening them to F32, dispatching
/// `rows <= 8` through the fused BF16 matvec kernel and `rows > 8` through
/// Metal 4 BF16 prefill matmul.
pub(super) enum Qwen4Linear {
    Quant(Qwen35QMatMul),
    #[cfg(target_os = "macos")]
    MetalBf16(Tensor),
    /// Quantized rows the Qwen4 CUDA kernels read directly for a few tokens;
    /// longer inputs use `matmul`.
    #[cfg(feature = "cuda")]
    CudaQuant {
        weight: Arc<QTensor>,
        matmul: Qwen35QMatMul,
    },
    /// BF16 `[rows, cols]` kept at two bytes per weight on CUDA.
    #[cfg(feature = "cuda")]
    CudaBf16(Tensor),
}

impl Qwen4Linear {
    pub(super) fn from_qtensor(qt: Arc<QTensor>, device: &Device) -> Result<Self> {
        #[cfg(feature = "cuda")]
        if device.is_cuda() && qt.rank() == 2 {
            let dims = qt.shape().dims().to_vec();
            if qt.dtype() == GgmlDType::BF16 {
                let mut vals = Vec::with_capacity(dims[0] * dims[1]);
                {
                    let raw = qt.data()?;
                    for chunk in raw.chunks_exact(2) {
                        vals.push(bf16::from_le_bytes([chunk[0], chunk[1]]));
                    }
                }
                drop(qt);
                let tensor = Tensor::from_vec(vals, (dims[0], dims[1]), device)?;
                return Ok(Self::CudaBf16(tensor));
            }
            if qt.device().is_cuda() && super::qwen4_cuda::supports_quant(qt.dtype(), dims[1]) {
                return Ok(Self::CudaQuant {
                    weight: Arc::clone(&qt),
                    matmul: Qwen35QMatMul::from_qtensor(qt, device)?,
                });
            }
        }
        #[cfg(target_os = "macos")]
        if device.is_metal()
            && qt.dtype() == GgmlDType::BF16
            && qt.rank() == 2
            && qt.shape().dims()[1].is_multiple_of(4)
        {
            let dims = qt.shape().dims();
            let raw = qt.data()?;
            let mut vals = Vec::with_capacity(dims[0] * dims[1]);
            for chunk in raw.chunks_exact(2) {
                vals.push(bf16::from_le_bytes([chunk[0], chunk[1]]));
            }
            let tensor = Tensor::from_vec(vals, (dims[0], dims[1]), device)?;
            return Ok(Self::MetalBf16(tensor));
        }
        let qt = if device.is_metal() && qt.device().is_cpu() && qt.dtype() == GgmlDType::BF16 {
            let f32_t = qt.dequantize(device)?;
            return Ok(Self::Quant(Qwen35QMatMul::Candle(QMatMul::Tensor(f32_t))));
        } else {
            qt
        };
        Ok(Self::Quant(Qwen35QMatMul::from_qtensor(qt, device)?))
    }

    #[cfg(target_os = "macos")]
    pub(super) fn try_grouped(qts: &[Arc<QTensor>], device: &Device) -> Result<Option<Self>> {
        Ok(Qwen35QMatMul::try_grouped(qts, device)?.map(Self::Quant))
    }

    #[cfg(target_os = "macos")]
    fn metal_bf16(&self) -> Option<&Tensor> {
        match self {
            Self::MetalBf16(w) => Some(w),
            _ => None,
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_bf16(&self) -> Option<&Tensor> {
        match self {
            Self::CudaBf16(w) => Some(w),
            _ => None,
        }
    }

    #[cfg(feature = "cuda")]
    fn cuda_quant(&self) -> Option<&Arc<QTensor>> {
        match self {
            Self::CudaQuant { weight, .. } => Some(weight),
            _ => None,
        }
    }

    #[cfg(target_os = "macos")]
    fn metal_q8_0_weights(&self) -> Option<(&Tensor, usize, usize)> {
        match self {
            Self::Quant(q) => q.q8_0_weights(),
            _ => None,
        }
    }

    /// Fused dense Q8_0 matvec + HC post-combine + optional `part_sq` on Metal (`T = 1..=16`).
    #[cfg(target_os = "macos")]
    fn try_forward_hc_combine(
        &self,
        x: &Tensor,
        target: HcCombineTarget<'_>,
    ) -> Result<Option<(Tensor, Option<Tensor>)>> {
        if !x.device().is_metal() || x.rank() != 2 {
            return Ok(None);
        }
        let rows = x.dim(0)?;
        if !(1..=16).contains(&rows) {
            return Ok(None);
        }
        let Some((w, out_dim, in_dim)) = self.metal_q8_0_weights() else {
            return Ok(None);
        };
        let (rt, hc, r_hid) = target.residual.dims3()?;
        if rt != rows
            || r_hid != out_dim
            || !out_dim.is_multiple_of(4)
            || !in_dim.is_multiple_of(32)
            || (rows <= 8 && rows * hc > 128)
        {
            return Ok(None);
        }
        super::qwen4_metal::q8_0_mv_hc(
            w,
            x,
            target.residual,
            target.inject,
            out_dim,
            in_dim,
            target.want_part_sq,
        )
        .map(Some)
        .map_err(Into::into)
    }

    #[cfg(target_os = "macos")]
    fn forward_half_input(&self, x: &Tensor) -> Result<Option<Tensor>> {
        match self {
            Self::Quant(q) => q.forward_half_input(x),
            _ => Ok(None),
        }
    }

    /// `forward` of prompt rows already in F16 (`[T, in]`, the values a cast
    /// of the F32 rows gives) through BF16 weights on the matrix units,
    /// which read half. `None` for other weights and for passes short
    /// enough for the mat-vec kernels.
    #[cfg(target_os = "macos")]
    fn forward_bf16_half_rows(&self, half: &Tensor) -> Result<Option<Tensor>> {
        let Self::MetalBf16(weight) = self else {
            return Ok(None);
        };
        if half.dtype() != DType::F16
            || half.rank() != 2
            || half.dim(0)? <= super::inkling2_metal::BF16_MATVEC_MAX_ROWS
        {
            return Ok(None);
        }
        super::tensor_qmatmul_metal::bf16_prefill_matmul(half, weight).map_err(Into::into)
    }

    /// Fewest prompt rows [`Self::forward_split`] takes. Shorter passes keep
    /// the kernels `forward` picks for them (64-row tiles up to 192 rows).
    #[cfg(target_os = "macos")]
    const SPLIT_MIN_ROWS: usize = 193;

    /// `forward` of prompt rows `x` `[T, in]` with the output columns cut
    /// into `widths`, each a contiguous `[T, width]` tensor that the matmul
    /// wrote in place: the same values as `forward` followed by a column
    /// split, without the copy. `None` for passes and weights the grouped
    /// prompt kernel does not take.
    #[cfg(target_os = "macos")]
    fn forward_split(&self, x: &Tensor, widths: &[usize]) -> Result<Option<Vec<Tensor>>> {
        let Self::Quant(q) = self else {
            return Ok(None);
        };
        if !x.device().is_metal() || x.rank() != 2 || x.dim(0)? < Self::SPLIT_MIN_ROWS {
            return Ok(None);
        }
        let Some(planes) = q.forward_prefill_planes(&x.unsqueeze(0)?, widths)? else {
            return Ok(None);
        };
        let planes = planes
            .iter()
            .map(|plane| plane.squeeze(0))
            .collect::<candle_core::Result<Vec<_>>>()?;
        Ok(Some(planes))
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Quant(q) => {
                #[cfg(target_os = "macos")]
                if x.device().is_metal() && x.rank() == 2 {
                    let rows = x.dim(0)?;
                    if (1..=8).contains(&rows)
                        && let Some((w, out_dim, in_dim)) = q.q8_0_weights()
                    {
                        return super::qwen4_metal::q8_0_mv_multi(w, x, out_dim, in_dim)
                            .map_err(Into::into);
                    }
                    if rows == 2 {
                        return q.forward(&x.unsqueeze(0)?)?.squeeze(0).map_err(Into::into);
                    }
                }
                q.forward(x)
            }
            #[cfg(feature = "cuda")]
            Self::CudaQuant { weight, matmul } => {
                if x.rank() == 2
                    && x.dtype() == DType::F32
                    && x.dim(0)? <= super::qwen4_cuda::MATVEC_MAX_ROWS
                {
                    return super::qwen4_cuda::qmatvec_dp4a(x, weight).map_err(Into::into);
                }
                matmul.forward(x)
            }
            #[cfg(feature = "cuda")]
            Self::CudaBf16(weight) => {
                let x_f32 = if x.dtype() == DType::F32 {
                    x.clone()
                } else {
                    x.to_dtype(DType::F32)?
                };
                let dims = x_f32.dims().to_vec();
                let cols = *dims
                    .last()
                    .context("Qwen4 projection input has no dimensions")?;
                let rows = x_f32.elem_count() / cols.max(1);
                let flat = x_f32.reshape((rows, cols))?;
                let out = if rows <= super::qwen4_cuda::MATVEC_MAX_ROWS {
                    super::qwen4_cuda::bf16_matvec(&flat, weight)?
                } else {
                    super::inkling2_cuda::bf16_matmul(&flat.contiguous()?, weight)?
                };
                let mut out_dims = dims;
                *out_dims.last_mut().unwrap() = weight.dim(0)?;
                out.reshape(out_dims).map_err(Into::into)
            }
            #[cfg(target_os = "macos")]
            Self::MetalBf16(weight) => {
                let x_f32 = if x.dtype() == DType::F32 {
                    x.clone()
                } else {
                    x.to_dtype(DType::F32)?
                };
                let x_c =
                    if x_f32.is_contiguous() && x_f32.layout().start_offset().is_multiple_of(4) {
                        x_f32
                    } else {
                        x_f32.force_contiguous()?
                    };
                let rows = x_c.dim(0)?;
                if rows <= super::inkling2_metal::BF16_MATVEC_MAX_ROWS {
                    return super::inkling2_metal::bf16_matvec(&x_c, weight).map_err(Into::into);
                }
                if let Some(out) = super::tensor_qmatmul_metal::bf16_prefill_matmul(&x_c, weight)? {
                    return Ok(out);
                }
                x_c.to_dtype(DType::BF16)?
                    .matmul(&weight.t()?)?
                    .to_dtype(DType::F32)
                    .map_err(Into::into)
            }
        }
    }
}

pub(super) fn load_qmatmul(
    tensors: &mut HashMap<String, Arc<QTensor>>,
    name: &str,
    device: &Device,
) -> Result<Qwen4Linear> {
    let qt = tensors
        .remove(name)
        .with_context(|| format!("missing Qwen4 tensor '{name}'"))?;
    Qwen4Linear::from_qtensor(qt, device)
}

/// Ensure a persistent F32 state tensor owns exact-size private storage on Metal
/// without copying buffers that are already exact and contiguous.
fn ensure_exact_persistent_f32(tensor: Tensor) -> Result<Tensor> {
    #[cfg(target_os = "macos")]
    if tensor.device().is_metal() {
        let logical_bytes = tensor
            .elem_count()
            .checked_mul(std::mem::size_of::<f32>())
            .context("persistent Qwen4 state size overflow")?;
        let needs_copy = {
            let (storage, layout) = tensor.storage_and_layout();
            match &*storage {
                candle_core::Storage::Metal(metal) => {
                    !layout.is_contiguous()
                        || layout.start_offset() != 0
                        || metal.buffer().length() != logical_bytes
                }
                _ => true,
            }
        };
        if needs_copy {
            return copy_persistent_tensor(&tensor);
        }
        return Ok(tensor);
    }
    Ok(tensor)
}

pub(super) fn load_f32_tensor(
    tensors: &mut HashMap<String, Arc<QTensor>>,
    name: &str,
    device: &Device,
) -> Result<Tensor> {
    let qt = tensors
        .remove(name)
        .with_context(|| format!("missing Qwen4 tensor '{name}'"))?;
    qt.dequantize(device)?
        .to_dtype(DType::F32)
        .map_err(Into::into)
}

pub(super) fn rms_norm_f32(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let x_f32 = if x.dtype() == DType::F32 {
        x.clone()
    } else {
        x.to_dtype(DType::F32)?
    };
    #[cfg(feature = "cuda")]
    if x_f32.device().is_cuda() && weight.rank() == 1 {
        return candle_nn::ops::rms_norm(&x_f32.contiguous()?, weight, eps as f32)
            .map_err(Into::into);
    }
    #[cfg(target_os = "macos")]
    if weight.rank() == 1
        && let Some(result) =
            super::fused_norm_metal::try_fused_rms_norm(&x_f32, weight, eps as f32)?
    {
        return Ok(result);
    }
    let var = (&x_f32 * &x_f32)?.mean_keepdim(D::Minus1)?;
    let normed = x_f32.broadcast_div(&(var + eps)?.sqrt()?)?;
    normed.broadcast_mul(weight).map_err(Into::into)
}

/// Grouped RMSNorm over `[T, hc, hidden]` with per-stream gamma `[hc, hidden]`.
pub(super) fn grouped_rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let x_f32 = if x.dtype() == DType::F32 {
        x.clone()
    } else {
        x.to_dtype(DType::F32)?
    };
    #[cfg(target_os = "macos")]
    if x_f32.device().is_metal() {
        return super::qwen4_metal::hc_grouped_rmsnorm(&x_f32, weight, eps as f32)
            .map_err(Into::into);
    }
    #[cfg(feature = "cuda")]
    if x_f32.device().is_cuda() && x_f32.rank() == 3 {
        let (_, xn) = super::qwen4_cuda::hc_norm(&x_f32, None, Some((weight, eps as f32)), false)?;
        return xn.context("Qwen4 CUDA grouped norm returned nothing");
    }
    let var = (&x_f32 * &x_f32)?.mean_keepdim(D::Minus1)?;
    let normed = x_f32.broadcast_div(&(var + eps)?.sqrt()?)?;
    normed
        .broadcast_mul(&weight.unsqueeze(0)?)
        .map_err(Into::into)
}

fn silu_mul(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    #[cfg(target_os = "macos")]
    if gate.device().is_metal()
        && gate.dtype() == DType::F32
        && up.dtype() == DType::F32
        && gate.is_contiguous()
        && up.is_contiguous()
        && gate.shape() == up.shape()
    {
        return super::indexed_moe_metal::fused_silu_mul(gate, up).map_err(Into::into);
    }
    #[cfg(feature = "cuda")]
    if gate.device().is_cuda()
        && gate.dtype() == DType::F32
        && up.dtype() == DType::F32
        && gate.shape() == up.shape()
    {
        return super::indexed_moe_epilogue_cuda::silu_mul(gate, up);
    }
    let activated = candle_nn::Activation::Silu.forward(gate)?;
    (&activated * up).map_err(Into::into)
}

fn exact_zero_f32(shape: impl Into<candle_core::Shape>, device: &Device) -> Result<Tensor> {
    let tensor = Tensor::zeros(shape, DType::F32, device)?;
    if device.is_metal() {
        copy_persistent_tensor(&tensor)
    } else {
        Ok(tensor)
    }
}

// ── On-the-fly Partial Interleaved M-RoPE ───────────────────────────────────

/// On-the-fly partial IMRoPE configuration.
///
/// Computing `(cos, sin)` only for the active chunk's positions avoids
/// allocating multi-gigabyte `[1_048_576, 32]` tables across QSA layers.
#[derive(Clone)]
pub(super) struct ImRopeConfig {
    inv_freq: Vec<f32>,
    rope_dims: usize,
    /// Axis (`0=temporal, 1=height, 2=width`) assigned to each of the
    /// `rope_dims / 2` rotary frequencies.
    frequency_axes: Vec<usize>,
}

impl ImRopeConfig {
    pub(super) fn new(rope_dims: usize, rope_theta: f64, sections_raw: &[usize]) -> Result<Self> {
        anyhow::ensure!(
            rope_dims > 0 && rope_dims.is_multiple_of(2),
            "Qwen4 RoPE dimension must be positive and even (got {rope_dims})"
        );
        let half_dim = rope_dims / 2;
        let inv_freq = (0..half_dim)
            .map(|i| 1.0f32 / (rope_theta as f32).powf((2 * i) as f32 / rope_dims as f32))
            .collect::<Vec<_>>();

        let mut frequency_axes = vec![0usize; half_dim];
        if !sections_raw.is_empty() {
            anyhow::ensure!(
                sections_raw.len() >= 3,
                "Qwen4 M-RoPE metadata requires at least 3 sections, got {:?}",
                sections_raw
            );
            anyhow::ensure!(
                sections_raw.iter().skip(3).all(|&s| s == 0),
                "unsupported non-zero 4th Qwen4 M-RoPE section: {:?}",
                sections_raw
            );
            let sections = [sections_raw[0], sections_raw[1], sections_raw[2]];
            anyhow::ensure!(
                sections.iter().sum::<usize>() == half_dim,
                "Qwen4 M-RoPE sections {:?} do not sum to rope_dims/2 ({half_dim})",
                sections
            );
            for index in (1..sections[1].saturating_mul(3)).step_by(3) {
                anyhow::ensure!(index < half_dim, "height M-RoPE section exceeds half_dim");
                frequency_axes[index] = 1;
            }
            for index in (2..sections[2].saturating_mul(3)).step_by(3) {
                anyhow::ensure!(index < half_dim, "width M-RoPE section exceeds half_dim");
                frequency_axes[index] = 2;
            }
        }

        Ok(Self {
            inv_freq,
            rope_dims,
            frequency_axes,
        })
    }

    /// Build `[seq_len, rope_dims/2]` `(cos, sin)` tensors on `device` for
    /// 3-axis positions `positions[t] = [temporal, height, width]`.
    pub(super) fn cos_sin_for_axes(
        &self,
        positions: &[[u32; 3]],
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let seq_len = positions.len();
        let half_dim = self.inv_freq.len();
        let mut cos = Vec::with_capacity(seq_len * half_dim);
        let mut sin = Vec::with_capacity(seq_len * half_dim);
        for pos in positions {
            for (freq_idx, &inv) in self.inv_freq.iter().enumerate() {
                let axis = self.frequency_axes[freq_idx];
                let angle = (pos[axis] as f32) * inv;
                let (s, c) = angle.sin_cos();
                cos.push(c);
                sin.push(s);
            }
        }
        let cos = Tensor::from_vec(cos, (seq_len, half_dim), device)?;
        let sin = Tensor::from_vec(sin, (seq_len, half_dim), device)?;
        Ok((cos, sin))
    }

    /// Apply partial NeoX-paired IMRoPE to `x` shaped `[batch, heads, seq_len, head_dim]`.
    pub(super) fn apply(&self, x: &Tensor, positions: &[[u32; 3]]) -> Result<Tensor> {
        let (_, _, seq_len, _) = x.dims4()?;
        anyhow::ensure!(
            positions.len() == seq_len,
            "IMRoPE position count {} does not match seq_len {seq_len}",
            positions.len()
        );
        let (cos, sin) = self.cos_sin_for_axes(positions, x.device())?;
        self.apply_cached(x, &cos, &sin)
    }

    /// Apply partial NeoX-paired IMRoPE using precomputed `[seq_len, rope_dims/2]` tables.
    pub(super) fn apply_cached(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let (_, _, _, head_dim) = x.dims4()?;
        anyhow::ensure!(
            self.rope_dims <= head_dim,
            "IMRoPE dims {} exceed head_dim {head_dim}",
            self.rope_dims
        );
        if self.rope_dims == head_dim {
            return candle_nn::rotary_emb::rope(&x.contiguous()?, cos, sin).map_err(Into::into);
        }
        let x_rope = x.narrow(3, 0, self.rope_dims)?;
        let x_pass = x.narrow(3, self.rope_dims, head_dim - self.rope_dims)?;
        let rotated = candle_nn::rotary_emb::rope(&x_rope.contiguous()?, cos, sin)?;
        Tensor::cat(&[&rotated, &x_pass.contiguous()?], 3).map_err(Into::into)
    }
}

pub(super) fn resolve_axis_positions(
    start_pos: usize,
    seq_len: usize,
    positions: Option<&MropePositionIds>,
) -> Result<Vec<[u32; 3]>> {
    if let Some(pos) = positions {
        anyhow::ensure!(
            pos.len() == seq_len,
            "M-RoPE schedule length {} != seq_len {seq_len}",
            pos.len()
        );
        let t = pos.temporal();
        let h = pos.height();
        let w = pos.width();
        Ok((0..seq_len).map(|i| [t[i], h[i], w[i]]).collect())
    } else {
        (0..seq_len)
            .map(|i| {
                let p = u32::try_from(start_pos + i)
                    .map_err(|_| anyhow::anyhow!("token position exceeds u32"))?;
                Ok([p, p, p])
            })
            .collect()
    }
}

// ── HyperConnections ────────────────────────────────────────────────────────

/// Target HyperConnection residual + inject weights for fusing post-combine
/// (and optional per-4-dim partial sum-of-squares) into a block's output projection.
#[cfg(target_os = "macos")]
#[derive(Clone, Copy)]
pub(super) struct HcCombineTarget<'a> {
    pub(super) residual: &'a Tensor,
    pub(super) inject: &'a Tensor,
    pub(super) want_part_sq: bool,
}

/// Output of a trunk block: either a standard `[T, hidden]` tensor or an already
/// HC-combined `(new_res [T, hc, hidden], optional part_sq [T, hc, hidden/4])`.
pub(super) enum BlockOrHcOut {
    Dense(Tensor),
    #[cfg(target_os = "macos")]
    Combined(Tensor, Option<Tensor>),
}

/// Cached normalization state carried from a block's post-combine into the next `HcMixModule`.
enum HcPreState {
    Normed(Tensor, Option<Tensor>),
    #[cfg(target_os = "macos")]
    PartSq(Tensor),
}

enum HcDownProjection {
    Merged(Qwen4Linear),
    Separate {
        down: Qwen4Linear,
        inject: Option<Qwen4Linear>,
    },
}

pub(super) struct HcMixModule {
    norm: Tensor, // [hc, hidden] F32
    down_proj: HcDownProjection,
    up_proj: Qwen4Linear, // [hc * hidden, hc_low_rank]
    hc: usize,
    hc_low_rank: usize,
    hidden_dim: usize,
    eps: f64,
}

impl HcMixModule {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load(
        tensors: &mut HashMap<String, Arc<QTensor>>,
        norm_name: &str,
        down_inject_name: Option<&str>,
        down_name: &str,
        inject_name: Option<&str>,
        up_name: &str,
        hc: usize,
        hc_low_rank: usize,
        hidden_dim: usize,
        eps: f64,
        device: &Device,
    ) -> Result<Self> {
        let norm = load_f32_tensor(tensors, norm_name, device)?.reshape((hc, hidden_dim))?;
        let down_proj = if let Some(merged_name) = down_inject_name
            && let Some(qt) = tensors.remove(merged_name)
        {
            HcDownProjection::Merged(Qwen4Linear::from_qtensor(qt, device)?)
        } else {
            let down = load_qmatmul(tensors, down_name, device)?;
            let inject = match inject_name {
                Some(name) => Some(load_qmatmul(tensors, name, device)?),
                None => None,
            };
            HcDownProjection::Separate { down, inject }
        };
        let up_proj = load_qmatmul(tensors, up_name, device)?;
        Ok(Self {
            norm,
            down_proj,
            up_proj,
            hc,
            hc_low_rank,
            hidden_dim,
            eps,
        })
    }

    pub(super) fn norm_weight(&self) -> &Tensor {
        &self.norm
    }

    /// Whether a prompt chunk's down-projection runs on BF16 weights, whose
    /// matmul reads half activations.
    #[cfg(target_os = "macos")]
    fn down_reads_half(&self) -> bool {
        match &self.down_proj {
            HcDownProjection::Merged(proj) => proj.metal_bf16().is_some(),
            HcDownProjection::Separate { down, .. } => down.metal_bf16().is_some(),
        }
    }

    pub(super) fn eps(&self) -> f64 {
        self.eps
    }

    #[cfg(target_os = "macos")]
    pub(super) fn can_fuse_from_part_sq(&self, t: usize) -> bool {
        (1..=16).contains(&t)
            && self.hc > 0
            && self.hc <= 4
            && self.hidden_dim.is_multiple_of(4)
            && self.hc_low_rank > 0
            && self.hc_low_rank <= 256
            && self.hc_low_rank.is_multiple_of(4)
            && self.up_proj.metal_bf16().is_some()
            && match &self.down_proj {
                HcDownProjection::Merged(proj) => proj.metal_bf16().is_some(),
                HcDownProjection::Separate { down, inject: None } => down.metal_bf16().is_some(),
                HcDownProjection::Separate {
                    inject: Some(_), ..
                } => false,
            }
    }

    /// Mix unnormalized `res` (`[T, hc, hidden]`) using precomputed per-4-dim
    /// `part_sq` (`[T, hc, hidden/4]`) from the previous block's fused output epilogue.
    #[cfg(target_os = "macos")]
    pub(super) fn try_forward_from_part_sq(
        &self,
        res: &Tensor,
        part_sq: &Tensor,
    ) -> Result<Option<(Tensor, Option<Tensor>)>> {
        let (t, hc, hidden) = res.dims3()?;
        if !res.device().is_metal()
            || !self.can_fuse_from_part_sq(t)
            || hc != self.hc
            || hidden != self.hidden_dim
        {
            return Ok(None);
        }
        let Some(w_up) = self.up_proj.metal_bf16() else {
            return Ok(None);
        };
        let (w_down, has_inject) = match &self.down_proj {
            HcDownProjection::Merged(proj) => match proj.metal_bf16() {
                Some(w) => (w, true),
                None => return Ok(None),
            },
            HcDownProjection::Separate { down, inject: None } => match down.metal_bf16() {
                Some(w) => (w, false),
                None => return Ok(None),
            },
            HcDownProjection::Separate {
                inject: Some(_), ..
            } => return Ok(None),
        };
        super::qwen4_metal::hc_mix_from_part_sq_bf16(
            w_down,
            w_up,
            res,
            &self.norm,
            part_sq,
            self.hc_low_rank,
            has_inject,
            self.eps as f32,
        )
        .map(Some)
        .map_err(Into::into)
    }

    /// Mix already-normalized `xn` (`[T, hc, hidden]`) into `(mixed [T, hidden], inject Option<[T, hc]>)`.
    pub(super) fn forward_normed(&self, xn: &Tensor) -> Result<(Tensor, Option<Tensor>)> {
        self.forward_normed_half(xn, None)
    }

    /// The down-projection of the flattened streams. A prompt chunk whose
    /// normalizing kernel also wrote them in F16 (`half`) projects from
    /// that copy; the BF16 matmul would otherwise cast the F32 rows first.
    fn project_down(proj: &Qwen4Linear, xn_flat: &Tensor, half: Option<&Tensor>) -> Result<Tensor> {
        #[cfg(target_os = "macos")]
        if let Some(half) = half
            && let Some(out) = proj.forward_bf16_half_rows(half)?
        {
            return Ok(out);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = half;
        proj.forward(xn_flat)
    }

    /// [`Self::forward_normed`] with `half`, the same streams in F16 as
    /// `[T, hc * hidden]`, when the kernel that normalized them wrote it.
    pub(super) fn forward_normed_half(
        &self,
        xn: &Tensor,
        half: Option<&Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let (t, hc, hidden) = xn.dims3()?;
        anyhow::ensure!(
            hc == self.hc && hidden == self.hidden_dim,
            "HC input shape [{t}, {hc}, {hidden}] does not match hc={}, hidden={}",
            self.hc,
            self.hidden_dim
        );
        #[cfg(feature = "cuda")]
        if xn.device().is_cuda()
            && let Some(result) = self.forward_normed_cuda(xn)?
        {
            return Ok(result);
        }
        let xn_flat = xn.reshape((t, hc * hidden))?;
        let inv_hc = 1.0 / (hc as f64);
        #[cfg(target_os = "macos")]
        let use_prefill_up_f16 = xn.device().is_metal()
            && t > 8
            && self.hc_low_rank > 0
            && self.hc_low_rank.is_multiple_of(64)
            && hidden.is_multiple_of(4)
            && self.up_proj.metal_bf16().is_some()
            && super::qwen4_metal::supports_hc_up_prefill(xn.device());

        let (lo_act, inject) = match &self.down_proj {
            HcDownProjection::Merged(proj) => {
                #[cfg(target_os = "macos")]
                if xn.device().is_metal()
                    && (1..=8).contains(&t)
                    && let Some(w_bf16) = proj.metal_bf16()
                {
                    super::qwen4_metal::hc_down_silu_split_bf16(
                        w_bf16,
                        &xn_flat,
                        self.hc_low_rank,
                        hc,
                        true,
                        inv_hc as f32,
                    )?
                } else {
                    let raw = Self::project_down(proj, &xn_flat, half)?;
                    if raw.device().is_metal() {
                        let (lo_act, inject) = if use_prefill_up_f16 {
                            super::qwen4_metal::hc_scale_silu_split_f16(
                                &raw,
                                self.hc_low_rank,
                                hc,
                                inv_hc as f32,
                            )?
                        } else {
                            super::qwen4_metal::hc_scale_silu_split(
                                &raw,
                                self.hc_low_rank,
                                hc,
                                inv_hc as f32,
                            )?
                        };
                        (lo_act, Some(inject))
                    } else {
                        let lo_inj = (raw * inv_hc)?;
                        let lo = lo_inj.narrow(1, 0, self.hc_low_rank)?.contiguous()?;
                        let inject = lo_inj.narrow(1, self.hc_low_rank, hc)?.contiguous()?;
                        (candle_nn::Activation::Silu.forward(&lo)?, Some(inject))
                    }
                }
                #[cfg(not(target_os = "macos"))]
                {
                    let raw = proj.forward(&xn_flat)?;
                    let lo_inj = (raw * inv_hc)?;
                    let lo = lo_inj.narrow(1, 0, self.hc_low_rank)?.contiguous()?;
                    let inject = lo_inj.narrow(1, self.hc_low_rank, hc)?.contiguous()?;
                    (candle_nn::Activation::Silu.forward(&lo)?, Some(inject))
                }
            }
            HcDownProjection::Separate { down, inject } => {
                #[cfg(target_os = "macos")]
                let lo_act = if xn.device().is_metal()
                    && (1..=8).contains(&t)
                    && let Some(w_bf16) = down.metal_bf16()
                {
                    super::qwen4_metal::hc_down_silu_split_bf16(
                        w_bf16,
                        &xn_flat,
                        self.hc_low_rank,
                        hc,
                        false,
                        inv_hc as f32,
                    )?
                    .0
                } else {
                    let raw_lo = Self::project_down(down, &xn_flat, half)?;
                    if raw_lo.device().is_metal() {
                        if use_prefill_up_f16 {
                            super::qwen4_metal::scale_silu_f16(&raw_lo, inv_hc as f32)?
                        } else {
                            super::qwen4_metal::scale_silu(&raw_lo, inv_hc as f32)?
                        }
                    } else {
                        candle_nn::Activation::Silu.forward(&(raw_lo * inv_hc)?)?
                    }
                };
                #[cfg(not(target_os = "macos"))]
                let lo_act = {
                    let raw_lo = down.forward(&xn_flat)?;
                    candle_nn::Activation::Silu.forward(&(raw_lo * inv_hc)?)?
                };
                let inj = match inject {
                    Some(proj) => Some((Self::project_down(proj, &xn_flat, half)? * inv_hc)?),
                    None => None,
                };
                (lo_act, inj)
            }
        };

        #[cfg(target_os = "macos")]
        if use_prefill_up_f16
            && lo_act.dtype() == DType::F16
            && let Some(w_up) = self.up_proj.metal_bf16()
            && let Some(mixed) =
                super::qwen4_metal::hc_up_pre_gated_prefill_bf16(w_up, &lo_act, xn)?
        {
            return Ok((mixed, inject));
        }

        #[cfg(target_os = "macos")]
        if xn.device().is_metal()
            && (1..=8).contains(&t)
            && self.hc_low_rank <= 256
            && self.hc_low_rank.is_multiple_of(4)
            && let Some(w_up) = self.up_proj.metal_bf16()
        {
            let mixed = super::qwen4_metal::hc_up_pre_gated_bf16(w_up, &lo_act, xn)?;
            return Ok((mixed, inject));
        }

        let lo_act = if lo_act.dtype() == DType::F32 {
            lo_act
        } else {
            lo_act.to_dtype(DType::F32)?
        };
        let gate = self.up_proj.forward(&lo_act)?.reshape((t, hc, hidden))?;
        #[cfg(target_os = "macos")]
        if xn.device().is_metal() {
            let mixed = super::qwen4_metal::hc_pre_gated(xn, &gate)?;
            return Ok((mixed, inject));
        }
        let gated = (xn * &candle_nn::ops::sigmoid(&gate)?)?;
        let mixed = gated.mean(1)?; // [T, hidden]
        Ok((mixed, inject))
    }

    /// [`Self::forward_normed`] on the fused CUDA kernels: BF16 weights stay
    /// packed, a few rows take the matrix-vector kernels and longer inputs
    /// tensor-core products with fused epilogues.
    #[cfg(feature = "cuda")]
    fn forward_normed_cuda(&self, xn: &Tensor) -> Result<Option<(Tensor, Option<Tensor>)>> {
        use super::qwen4_cuda;
        let (t, hc, hidden) = xn.dims3()?;
        let Some(up_w) = self.up_proj.cuda_bf16() else {
            return Ok(None);
        };
        let (down_w, separate_inject) = match &self.down_proj {
            HcDownProjection::Merged(proj) => (proj.cuda_bf16(), None),
            HcDownProjection::Separate { down, inject } => (down.cuda_bf16(), inject.as_ref()),
        };
        let Some(down_w) = down_w else {
            return Ok(None);
        };
        let xn = xn.contiguous()?;
        let xn_flat = xn.reshape((t, hc * hidden))?;
        let inv_hc = 1.0 / (hc as f32);
        let few = t <= qwen4_cuda::MATVEC_MAX_ROWS;
        let (lo_act, mut inject) = if few {
            qwen4_cuda::hc_down(&xn_flat, down_w, self.hc_low_rank, inv_hc)?
        } else {
            let raw = super::inkling2_cuda::bf16_matmul(&xn_flat, down_w)?;
            qwen4_cuda::hc_down_post(&raw, self.hc_low_rank, inv_hc)?
        };
        if let Some(proj) = separate_inject {
            inject = Some((proj.forward(&xn_flat)? * inv_hc as f64)?);
        }
        let mixed = if few {
            qwen4_cuda::hc_up_mix(&lo_act, up_w, &xn)?
        } else {
            let gate = super::inkling2_cuda::bf16_matmul(&lo_act, up_w)?;
            qwen4_cuda::hc_gate_mix(&gate, &xn)?
        };
        Ok(Some((mixed, inject)))
    }

    /// Mix `x` (`[T, hc, hidden]`) into `(mixed [T, hidden], inject Option<[T, hc]>)`.
    pub(super) fn forward(&self, x: &Tensor) -> Result<(Tensor, Option<Tensor>)> {
        let xn = grouped_rms_norm(x, &self.norm, self.eps)?; // [T, hc, hidden]
        self.forward_normed(&xn)
    }
}

/// Scatter `block_out` (`[T, hidden]`) into every stream of `residual` (`[T, hc, hidden]`)
/// weighted by `2 * sigmoid(inject)` (`[T, hc]`).
pub(super) fn hc_combine(residual: &Tensor, block_out: &Tensor, inject: &Tensor) -> Result<Tensor> {
    #[cfg(target_os = "macos")]
    if residual.device().is_metal() {
        return super::qwen4_metal::hc_post_combine(residual, block_out, inject)
            .map_err(Into::into);
    }
    #[cfg(feature = "cuda")]
    if residual.device().is_cuda() {
        let (res, _) = super::qwen4_cuda::hc_norm(residual, Some((block_out, inject)), None, true)?;
        return res.context("Qwen4 CUDA HC combine returned nothing");
    }
    let w = (candle_nn::ops::sigmoid(inject)? * 2.0)?.unsqueeze(2)?; // [T, hc, 1]
    let scattered = block_out.unsqueeze(1)?.broadcast_mul(&w)?; // [T, hc, hidden]
    (residual + scattered).map_err(Into::into)
}

/// [`hc_combine_and_norm`] for the trunk: a Metal prompt chunk also gets the
/// normalized streams in F16 (`[T, hc * hidden]`) for the next module's
/// down-projection, written by the kernel that normalizes them.
fn hc_combine_and_norm_half(
    residual: &Tensor,
    block_out: &Tensor,
    inject: &Tensor,
    next_hc: &HcMixModule,
) -> Result<(Tensor, Tensor, Option<Tensor>)> {
    #[cfg(target_os = "macos")]
    if residual.device().is_metal()
        && residual.dim(0)? > super::inkling2_metal::BF16_MATVEC_MAX_ROWS
        && next_hc.down_reads_half()
    {
        return super::qwen4_metal::hc_post_combine_gnorm_half(
            residual,
            block_out,
            inject,
            next_hc.norm_weight(),
            next_hc.eps() as f32,
        )
        .map_err(Into::into);
    }
    let (res, xn) = hc_combine_and_norm(residual, block_out, inject, next_hc)?;
    Ok((res, xn, None))
}

/// Fused `hc_combine` + next `HcMixModule` grouped RMSNorm -> `(new_res, xn)`.
pub(super) fn hc_combine_and_norm(
    residual: &Tensor,
    block_out: &Tensor,
    inject: &Tensor,
    next_hc: &HcMixModule,
) -> Result<(Tensor, Tensor)> {
    #[cfg(target_os = "macos")]
    if residual.device().is_metal() {
        return super::qwen4_metal::hc_post_combine_gnorm(
            residual,
            block_out,
            inject,
            next_hc.norm_weight(),
            next_hc.eps() as f32,
        )
        .map_err(Into::into);
    }
    #[cfg(feature = "cuda")]
    if residual.device().is_cuda() {
        let (res, xn) = super::qwen4_cuda::hc_norm(
            residual,
            Some((block_out, inject)),
            Some((next_hc.norm_weight(), next_hc.eps() as f32)),
            true,
        )?;
        return Ok((
            res.context("Qwen4 CUDA HC combine returned nothing")?,
            xn.context("Qwen4 CUDA HC norm returned nothing")?,
        ));
    }
    let res = hc_combine(residual, block_out, inject)?;
    let xn = grouped_rms_norm(&res, next_hc.norm_weight(), next_hc.eps())?;
    Ok((res, xn))
}

// ── Per-Layer N-gram Embedding (PLE) ────────────────────────────────────────

/// Rows a long pass reads before deciding whether it is reading from disk.
const PLE_PROBE_ROWS: usize = 32;
/// Probe rows that take this long include a page-in from disk; rows already
/// in memory read and decode in a few microseconds together.
const PLE_COLD_PROBE: std::time::Duration = std::time::Duration::from_micros(20);

/// Decode `rows` of the memory-mapped PLE table (`data`, the table's bytes
/// at `table_offset` in `mmap`) into `out`, `head_dim` values a row.
///
/// The rows of a pass are scattered over a table that mostly stays on disk,
/// and reading them in turn queues one page fault behind another. Asking for
/// their pages together first lets the page-ins overlap. A decode step asks
/// for its few rows outright. A long pass (one thread's share of a prompt
/// chunk) reads [`PLE_PROBE_ROWS`] rows first and asks for the rest only
/// when those came from disk, so a prompt whose rows are in memory makes no
/// extra system calls.
#[allow(clippy::too_many_arguments)]
fn decode_mapped_ple_rows(
    mmap: &memmap2::Mmap,
    table_offset: usize,
    data: &[u8],
    rows: &[u32],
    row_bytes: usize,
    head_dim: usize,
    dtype: DeepSeek4DType,
    scale: f32,
    out: &mut [f32],
) -> Result<()> {
    let decode = |rows: &[u32], out: &mut [f32]| -> Result<()> {
        for (&row, dst) in rows.iter().zip(out.chunks_exact_mut(head_dim)) {
            let start = row as usize * row_bytes;
            dequant_ple_row_scaled(dtype, &data[start..start + row_bytes], dst, scale)?;
        }
        Ok(())
    };
    let probe = if rows.len() > PLE_PROBE_ROWS {
        PLE_PROBE_ROWS
    } else {
        0
    };
    let (probe_rows, rest_rows) = rows.split_at(probe);
    let (probe_out, rest_out) = out.split_at_mut(probe * head_dim);
    let started = std::time::Instant::now();
    decode(probe_rows, probe_out)?;
    #[cfg(unix)]
    if probe == 0 || started.elapsed() >= PLE_COLD_PROBE {
        for &row in rest_rows {
            // Advice only: a refusal leaves the plain page faults below.
            let _ = mmap.advise_range(
                memmap2::Advice::WillNeed,
                table_offset + row as usize * row_bytes,
                row_bytes,
            );
        }
    }
    #[cfg(not(unix))]
    let _ = (mmap, table_offset, started);
    decode(rest_rows, rest_out)
}

enum PleTable {
    DiskMmap {
        mmap: Arc<memmap2::Mmap>,
        offset: usize,
        byte_len: usize,
        dtype: DeepSeek4DType,
        row_bytes: usize,
        head_dim: usize,
        num_rows: usize,
        scale: f32,
    },
    Disk {
        source: Arc<RawGgufSource>,
        info: RawTensorInfo,
        row_bytes: usize,
        head_dim: usize,
        num_rows: usize,
        scale: f32,
    },
    Memory {
        tensor: Arc<QTensor>,
        head_dim: usize,
        num_rows: usize,
        scale: f32,
    },
}

fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((bits >> 3) & 0x0F) as i32;
    let mant = (bits & 0x07) as i32;
    if exp == 0 {
        sign * (mant as f32) * 2.0f32.powi(-9)
    } else if exp == 15 && mant == 7 {
        f32::NAN
    } else {
        sign * (1.0 + (mant as f32) / 8.0) * 2.0f32.powi(exp - 7)
    }
}

fn dequant_blocks_to_f32<T: GgmlType>(raw: &[u8], out: &mut [f32]) -> Result<()> {
    let block_bytes = std::mem::size_of::<T>();
    anyhow::ensure!(
        raw.len().is_multiple_of(block_bytes),
        "PLE row byte length {} is not a multiple of block size {block_bytes}",
        raw.len()
    );
    let n_blocks = raw.len() / block_bytes;
    anyhow::ensure!(
        n_blocks * T::BLCK_SIZE == out.len(),
        "PLE row element count {} does not match {} blocks × {}",
        out.len(),
        n_blocks,
        T::BLCK_SIZE
    );
    let mut blocks = vec![T::zeros(); n_blocks];
    // SAFETY: T is Candle's repr(C) GGML block struct; `blocks` has exact byte
    // capacity `n_blocks * block_bytes == raw.len()`.
    unsafe {
        std::ptr::copy_nonoverlapping(raw.as_ptr(), blocks.as_mut_ptr().cast::<u8>(), raw.len());
    }
    T::to_float(&blocks, out);
    Ok(())
}

fn dequant_ple_row(dtype: DeepSeek4DType, raw: &[u8], out: &mut [f32]) -> Result<()> {
    match dtype {
        DeepSeek4DType::F32 => {
            anyhow::ensure!(raw.len() == out.len() * 4);
            for (chunk, slot) in raw.chunks_exact(4).zip(out.iter_mut()) {
                *slot = f32::from_le_bytes(chunk.try_into().unwrap());
            }
            Ok(())
        }
        DeepSeek4DType::F16 => {
            anyhow::ensure!(raw.len() == out.len() * 2);
            for (chunk, slot) in raw.chunks_exact(2).zip(out.iter_mut()) {
                *slot = f16::from_le_bytes(chunk.try_into().unwrap()).to_f32();
            }
            Ok(())
        }
        DeepSeek4DType::BF16 => {
            anyhow::ensure!(raw.len() == out.len() * 2);
            for (chunk, slot) in raw.chunks_exact(2).zip(out.iter_mut()) {
                *slot = bf16::from_le_bytes(chunk.try_into().unwrap()).to_f32();
            }
            Ok(())
        }
        DeepSeek4DType::F8E4M3 => {
            anyhow::ensure!(raw.len() == out.len());
            for (&byte, slot) in raw.iter().zip(out.iter_mut()) {
                *slot = fp8_e4m3_to_f32(byte);
            }
            Ok(())
        }
        DeepSeek4DType::Q4_0 => dequant_blocks_to_f32::<BlockQ4_0>(raw, out),
        DeepSeek4DType::Q4_1 => dequant_blocks_to_f32::<BlockQ4_1>(raw, out),
        DeepSeek4DType::Q5_0 => dequant_blocks_to_f32::<BlockQ5_0>(raw, out),
        DeepSeek4DType::Q5_1 => dequant_blocks_to_f32::<BlockQ5_1>(raw, out),
        DeepSeek4DType::Q8_0 => dequant_blocks_to_f32::<BlockQ8_0>(raw, out),
        DeepSeek4DType::Q2K => dequant_blocks_to_f32::<BlockQ2K>(raw, out),
        DeepSeek4DType::Q3K => dequant_blocks_to_f32::<BlockQ3K>(raw, out),
        DeepSeek4DType::Q4K => dequant_blocks_to_f32::<BlockQ4K>(raw, out),
        DeepSeek4DType::Q5K => dequant_blocks_to_f32::<BlockQ5K>(raw, out),
        DeepSeek4DType::Q6K => dequant_blocks_to_f32::<BlockQ6K>(raw, out),
        other => anyhow::bail!("unsupported Qwen4 PLE table dtype {other:?}"),
    }
}

#[inline]
fn dequant_q8_0_row_scaled(raw: &[u8], out: &mut [f32], scale: f32) {
    // Fast zero-alloc Q8_0 row dequant: each block is 2-byte f16 scale + 32 i8 quants.
    for (block, dst) in raw.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32() * scale;
        let qs = &block[2..34];
        for i in 0..32 {
            dst[i] = (qs[i] as i8) as f32 * d;
        }
    }
}

fn dequant_ple_row_scaled(
    dtype: DeepSeek4DType,
    raw: &[u8],
    out: &mut [f32],
    scale: f32,
) -> Result<()> {
    if dtype == DeepSeek4DType::Q8_0 {
        anyhow::ensure!(
            raw.len() == (out.len() / 32) * 34 && out.len().is_multiple_of(32),
            "PLE Q8_0 row length mismatch"
        );
        dequant_q8_0_row_scaled(raw, out, scale);
        return Ok(());
    }
    dequant_ple_row(dtype, raw, out)?;
    if (scale - 1.0).abs() > 0.0 {
        for v in out.iter_mut() {
            *v *= scale;
        }
    }
    Ok(())
}

impl PleTable {
    fn from_stage(
        tensors: &mut HashMap<String, Arc<QTensor>>,
        raw_source: Option<&Arc<RawGgufSource>>,
        ple_meta: &Qwen4PleMetadata,
    ) -> Result<Self> {
        let scale = if let Some(scale_qt) = tensors.remove("per_layer_token_embd.scale") {
            let values = scale_qt
                .dequantize(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            anyhow::ensure!(
                values.len() == 1 && values[0].is_finite(),
                "per_layer_token_embd.scale must be one finite F32 scalar"
            );
            values[0]
        } else {
            1.0f32
        };

        let min_rows = ple_meta
            .head_offsets
            .iter()
            .zip(&ple_meta.head_vocab_sizes)
            .map(|(&off, &sz)| off.saturating_add(sz))
            .max()
            .unwrap_or(0) as usize;

        if let Some(qt) = tensors.remove(PLE_TENSOR_NAME) {
            let dims = qt.shape().dims();
            anyhow::ensure!(
                dims.len() == 2 && dims[1] == ple_meta.head_dim && dims[0] >= min_rows,
                "{PLE_TENSOR_NAME} shape {:?} incompatible with head_dim={}, min_rows={min_rows}",
                dims,
                ple_meta.head_dim
            );
            let (num_rows, head_dim) = (dims[0], dims[1]);
            return Ok(Self::Memory {
                tensor: qt,
                head_dim,
                num_rows,
                scale,
            });
        }

        let source = raw_source.context(
            "Qwen4 PLE requires either a disk RawGgufSource or resident per_layer_token_embd.weight",
        )?;
        let info = source
            .content()
            .tensor_infos
            .get(PLE_TENSOR_NAME)
            .cloned()
            .with_context(|| format!("missing {PLE_TENSOR_NAME} in RawGgufSource"))?;
        anyhow::ensure!(
            info.shape.len() == 2
                && info.shape[1] == ple_meta.head_dim
                && info.shape[0] >= min_rows,
            "{PLE_TENSOR_NAME} disk shape {:?} incompatible with head_dim={}, min_rows={min_rows}",
            info.shape,
            ple_meta.head_dim
        );
        let (num_rows, head_dim) = (info.shape[0], info.shape[1]);
        let row_bytes = info.dtype.byte_len(head_dim)?;
        if let Ok((mmap, offset, byte_len)) = source.mmap_tensor(PLE_TENSOR_NAME) {
            return Ok(Self::DiskMmap {
                mmap: Arc::new(mmap),
                offset,
                byte_len,
                dtype: info.dtype,
                row_bytes,
                head_dim,
                num_rows,
                scale,
            });
        }
        Ok(Self::Disk {
            source: Arc::clone(source),
            info,
            row_bytes,
            head_dim,
            num_rows,
            scale,
        })
    }

    fn gather_rows(&self, row_indices: &[u32], device: &Device) -> Result<Tensor> {
        let count = row_indices.len();
        match self {
            Self::DiskMmap {
                mmap,
                offset,
                byte_len,
                dtype,
                row_bytes,
                head_dim,
                num_rows,
                scale,
            } => {
                let data = &mmap[*offset..*offset + *byte_len];
                for &row_idx in row_indices {
                    anyhow::ensure!(
                        (row_idx as usize) < *num_rows,
                        "PLE row index {row_idx} out of bounds ({num_rows})"
                    );
                }
                let mut out = vec![0.0f32; count * *head_dim];
                let rb = *row_bytes;
                let hd = *head_dim;
                let dt = *dtype;
                let sc = *scale;
                let table_offset = *offset;
                if count >= 64 {
                    let threads = std::thread::available_parallelism()
                        .map_or(4, usize::from)
                        .clamp(1, 16)
                        .min(count / 16);
                    let chunk_rows = count.div_ceil(threads);
                    let first_err: std::sync::Mutex<Option<anyhow::Error>> =
                        std::sync::Mutex::new(None);
                    std::thread::scope(|scope| {
                        for (ci, out_chunk) in out.chunks_mut(chunk_rows * hd).enumerate() {
                            let start = ci * chunk_rows;
                            let end = (start + chunk_rows).min(count);
                            let idx_slice = &row_indices[start..end];
                            let err_ref = &first_err;
                            scope.spawn(move || {
                                if let Err(e) = decode_mapped_ple_rows(
                                    mmap,
                                    table_offset,
                                    data,
                                    idx_slice,
                                    rb,
                                    hd,
                                    dt,
                                    sc,
                                    out_chunk,
                                ) {
                                    let mut guard = err_ref.lock().unwrap();
                                    if guard.is_none() {
                                        *guard = Some(e);
                                    }
                                }
                            });
                        }
                    });
                    if let Some(e) = first_err.into_inner().unwrap() {
                        return Err(e);
                    }
                } else {
                    decode_mapped_ple_rows(
                        mmap,
                        table_offset,
                        data,
                        row_indices,
                        rb,
                        hd,
                        dt,
                        sc,
                        &mut out,
                    )?;
                }
                Tensor::from_vec(out, (count, hd), device).map_err(Into::into)
            }
            Self::Memory {
                tensor,
                head_dim,
                num_rows,
                scale,
            } => {
                for &idx in row_indices {
                    anyhow::ensure!(
                        (idx as usize) < *num_rows,
                        "PLE row index {idx} out of bounds ({num_rows})"
                    );
                }
                let ids = Tensor::new(row_indices, &tensor.device())?;
                let mut gathered = tensor.embedding(&ids)?.to_device(device)?;
                anyhow::ensure!(gathered.dims() == [count, *head_dim]);
                if (*scale - 1.0).abs() > 0.0 {
                    gathered = (gathered * (*scale as f64))?;
                }
                Ok(gathered)
            }
            Self::Disk {
                source,
                info,
                row_bytes,
                head_dim,
                num_rows,
                scale,
            } => {
                let mut raw_buf = vec![0u8; *row_bytes];
                let mut out = vec![0.0f32; count * *head_dim];
                for (i, &row_idx) in row_indices.iter().enumerate() {
                    let row = row_idx as usize;
                    anyhow::ensure!(
                        row < *num_rows,
                        "PLE row index {row} out of bounds ({num_rows})"
                    );
                    let offset = (row as u64)
                        .checked_mul(*row_bytes as u64)
                        .context("PLE disk byte offset overflow")?;
                    source.read_tensor_into(PLE_TENSOR_NAME, offset, &mut raw_buf)?;
                    let dst = &mut out[i * *head_dim..(i + 1) * *head_dim];
                    dequant_ple_row(info.dtype, &raw_buf, dst)?;
                    if (*scale - 1.0).abs() > 0.0 {
                        for v in dst.iter_mut() {
                            *v *= *scale;
                        }
                    }
                }
                Tensor::from_vec(out, (count, *head_dim), device).map_err(Into::into)
            }
        }
    }
}

/// Exact Qwen4 host-side n-gram hash matching `qwen4exp.cpp::llm_graph_input_qwen4exp_ple`.
pub(crate) fn compute_ple_row_indices(
    prev_tokens: &[u32],
    tokens: &[u32],
    ple: &Qwen4PleMetadata,
) -> Vec<u32> {
    let n_tokens = tokens.len();
    let n_gram = ple.ngram_size;
    let per_gram = ple.heads_per_ngram;
    let n_heads = ple.num_heads();
    let eos = ple.eos_token_id as u64;
    let mut indices = Vec::with_capacity(n_tokens * n_heads);
    let mut ctx = vec![0u64; n_gram];

    for (i, &tok) in tokens.iter().enumerate() {
        ctx[0] = tok as u64;
        let mut cut = false;
        for s in 1..n_gram {
            let pred = if cut {
                None
            } else if i >= s {
                Some(tokens[i - s] as u64)
            } else {
                let back = s - i;
                if back <= prev_tokens.len() {
                    Some(prev_tokens[prev_tokens.len() - back] as u64)
                } else {
                    None
                }
            };
            match pred {
                None => {
                    cut = true;
                    ctx[s] = eos;
                }
                Some(t) => {
                    if t == eos {
                        cut = true;
                    }
                    ctx[s] = if cut { eos } else { t };
                }
            }
        }

        for n in 2..=n_gram {
            let mut mixed = ctx[0].wrapping_mul(ple.layer_multipliers[0]);
            for (&tok, &mult) in ctx[1..n].iter().zip(&ple.layer_multipliers[1..n]) {
                mixed ^= tok.wrapping_mul(mult);
            }
            let base = (n - 2) * per_gram;
            for g in 0..per_gram {
                let h = base + g;
                let row = (mixed % (ple.head_vocab_sizes[h] as u64)) + (ple.head_offsets[h] as u64);
                indices.push(row as u32);
            }
        }
    }
    indices
}

struct PleModule {
    meta: Qwen4PleMetadata,
    table: Arc<PleTable>,
    ple_key: Qwen4Linear,
    ple_value: Qwen4Linear,
    norm_key: Tensor,      // [hc, hidden]
    norm_query: Tensor,    // [hc, hidden]
    norm_conv: Tensor,     // [hc, hidden]
    conv1d_weight: Tensor, // [hc * hidden, conv_kernel]
    eps: f64,
}

impl PleModule {
    #[allow(clippy::too_many_arguments)]
    fn load(
        tensors: &mut HashMap<String, Arc<QTensor>>,
        raw_source: Option<&Arc<RawGgufSource>>,
        shared_table: &mut Option<Arc<PleTable>>,
        meta: Qwen4PleMetadata,
        layer_idx: usize,
        hc: usize,
        hidden_dim: usize,
        eps: f64,
        device: &Device,
    ) -> Result<Self> {
        let table = match shared_table {
            Some(existing) => Arc::clone(existing),
            None => {
                let loaded = Arc::new(PleTable::from_stage(tensors, raw_source, &meta)?);
                *shared_table = Some(Arc::clone(&loaded));
                loaded
            }
        };
        let hc_dim = hc * hidden_dim;
        let ple_key = load_qmatmul(tensors, &format!("blk.{layer_idx}.ple_key.weight"), device)?;
        let ple_value = load_qmatmul(
            tensors,
            &format!("blk.{layer_idx}.ple_value.weight"),
            device,
        )?;
        let norm_key = load_f32_tensor(
            tensors,
            &format!("blk.{layer_idx}.ple_norm_key.weight"),
            device,
        )?
        .reshape((hc, hidden_dim))?;
        let norm_query = load_f32_tensor(
            tensors,
            &format!("blk.{layer_idx}.ple_norm_query.weight"),
            device,
        )?
        .reshape((hc, hidden_dim))?;
        let norm_conv = load_f32_tensor(
            tensors,
            &format!("blk.{layer_idx}.ple_norm_conv.weight"),
            device,
        )?
        .reshape((hc, hidden_dim))?;
        let conv1d_weight = load_f32_tensor(
            tensors,
            &format!("blk.{layer_idx}.ple_conv1d.weight"),
            device,
        )?
        .reshape((hc_dim, meta.conv_kernel))?;
        Ok(Self {
            meta,
            table,
            ple_key,
            ple_value,
            norm_key,
            norm_query,
            norm_conv,
            conv1d_weight,
            eps,
        })
    }

    fn conv_hist_cols(&self) -> usize {
        self.meta.conv_kernel.saturating_sub(1) * self.meta.ngram_size
    }

    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        res_hc: &Tensor,
        tokens: &[u32],
        prev_tokens: &mut Vec<u32>,
        conv_state: &mut Option<Tensor>,
        conv_owner: &mut Arc<()>,
        #[cfg_attr(not(feature = "cuda"), allow(unused_variables))] conv_retired: &mut Option<(
            Tensor,
            Arc<()>,
        )>,
        keep_rollback: bool,
    ) -> Result<(Tensor, Option<PleRollback>)> {
        let (t, hc, hidden) = res_hc.dims3()?;
        let hc_dim = hc * hidden;
        let device = res_hc.device();
        anyhow::ensure!(
            tokens.len() == t,
            "PLE token count {} != seq_len {t}",
            tokens.len()
        );

        let initial_prev = keep_rollback.then(|| prev_tokens.clone());
        let row_indices = compute_ple_row_indices(prev_tokens, tokens, &self.meta);
        let gathered = self.table.gather_rows(&row_indices, device)?;
        let emb = gathered.reshape((t, self.meta.embed_dim()))?;

        // Update rolling n-gram token history.
        let keep_prev = self.meta.ngram_size.saturating_sub(1);
        if keep_prev > 0 {
            prev_tokens.extend_from_slice(tokens);
            if prev_tokens.len() > keep_prev {
                let drop = prev_tokens.len() - keep_prev;
                prev_tokens.drain(0..drop);
            }
        }

        #[cfg(feature = "cuda")]
        if device.is_cuda()
            && t == 1
            && !keep_rollback
            && res_hc.dtype() == DType::F32
            && self.meta.conv_kernel == 4
            && self.meta.ngram_size == 3
            && hidden <= 2048
        {
            let res_c = res_hc.contiguous()?;
            let (key_raw, value) = if let (Some(pk), Some(pv)) =
                (self.ple_key.cuda_quant(), self.ple_value.cuda_quant())
            {
                let (k, v, _, _, _) =
                    super::qwen4_cuda::qmatvec5_dp4a(&emb, pk, pv, None, None, None)?;
                (k, v)
            } else {
                (
                    self.ple_key.forward(&emb)?.contiguous()?,
                    self.ple_value.forward(&emb)?.contiguous()?,
                )
            };
            let hist = self.conv_hist_cols();
            let (in_conv, out_conv, next_owner) = match conv_state.take() {
                Some(s) if s.is_contiguous() => {
                    if Arc::strong_count(conv_owner) == 1 {
                        let out = s.clone();
                        let owner = Arc::clone(conv_owner);
                        (s, out, owner)
                    } else {
                        let (out, owner) = match conv_retired.take() {
                            Some((rs, ro))
                                if Arc::strong_count(&ro) == 1
                                    && rs.dims() == s.dims()
                                    && rs.is_contiguous() =>
                            {
                                (rs, ro)
                            }
                            _ => (
                                super::qwen4_cuda::alloc_uninit_f32((hc_dim, hist), device)?,
                                Arc::new(()),
                            ),
                        };
                        let prev_owner = std::mem::replace(conv_owner, Arc::clone(&owner));
                        *conv_retired = Some((s.clone(), prev_owner));
                        (s, out, owner)
                    }
                }
                Some(s) => {
                    *conv_retired = None;
                    let s_c = copy_persistent_tensor(&s)?;
                    let out = s_c.clone();
                    let owner = Arc::new(());
                    *conv_owner = Arc::clone(&owner);
                    (s_c, out, owner)
                }
                None => {
                    *conv_retired = None;
                    let s_z = exact_zero_f32((hc_dim, hist), device)?;
                    let out = s_z.clone();
                    let owner = Arc::new(());
                    *conv_owner = Arc::clone(&owner);
                    (s_z, out, owner)
                }
            };
            let out = super::qwen4_cuda::ple_post_1(
                &res_c,
                &key_raw,
                &value,
                &self.norm_key,
                &self.norm_query,
                &self.norm_conv,
                &self.conv1d_weight,
                &in_conv,
                &out_conv,
                self.eps as f32,
            )?;
            *conv_owner = next_owner;
            *conv_state = Some(out_conv);
            return Ok((out, None));
        }

        #[cfg(feature = "cuda")]
        {
            *conv_retired = None;
        }
        *conv_owner = Arc::new(());

        let key = grouped_rms_norm(
            &self.ple_key.forward(&emb)?.reshape((t, hc, hidden))?,
            &self.norm_key,
            self.eps,
        )?;
        let value = self.ple_value.forward(&emb)?; // [T, hidden]
        let query = grouped_rms_norm(res_hc, &self.norm_query, self.eps)?;

        // Per-stream scaled dot product -> signed sqrt -> sigmoid.
        let s = ((&key * &query)?.sum_keepdim(2)? * (1.0 / (hidden as f64).sqrt()))?; // [T, hc, 1]
        let mag = s.abs()?.clamp(1e-6f32, f32::INFINITY)?.sqrt()?;
        let pos = s.gt(0.0f32)?.to_dtype(DType::F32)?;
        let neg = s.lt(0.0f32)?.to_dtype(DType::F32)?;
        let sgn = (pos - neg)?;
        let gate = candle_nn::ops::sigmoid(&(&sgn * &mag)?)?; // [T, hc, 1]

        #[cfg(target_os = "macos")]
        let fused_gated = if device.is_metal() {
            super::qwen4_metal::ple_gate_value(&value, &gate)?
        } else {
            None
        };
        #[cfg(not(target_os = "macos"))]
        let fused_gated: Option<Tensor> = None;
        let gated = match fused_gated {
            Some(gated) => gated,
            None => value.unsqueeze(1)?.broadcast_mul(&gate)?,
        }; // [T, hc, hidden]
        let normalized =
            grouped_rms_norm(&gated, &self.norm_conv, self.eps)?.reshape((t, hc_dim))?; // [T, hc_dim]

        // Causal dilated depthwise Conv1D (kern=4, dil=ngram_size=3, hist=9).
        let kern = self.meta.conv_kernel;
        let dil = self.meta.ngram_size;
        let hist = self.conv_hist_cols();

        let state = match conv_state.take() {
            Some(s) => s,
            None => exact_zero_f32((hc_dim, hist), device)?,
        };

        // Without a rollback to record, Metal runs the convolution on the
        // token-major rows as they are: one kernel in place of two
        // transposing copies, the padded concatenation and a broadcast
        // multiply and sum per tap, with the same value for every element.
        #[cfg(target_os = "macos")]
        if !keep_rollback
            && device.is_metal()
            && let Some((conv_acc, new_state)) =
                super::qwen4_metal::ple_conv(&normalized, &state, &self.conv1d_weight, dil)?
        {
            *conv_state = Some(new_state);
            let conv_out = candle_nn::Activation::Silu
                .forward(&conv_acc)?
                .reshape((t, hc, hidden))?;
            let out = ((res_hc + &gated)? + &conv_out)?;
            return Ok((out, None));
        }

        let x_ct = normalized.transpose(0, 1)?.contiguous()?; // [hc_dim, T]
        let initial_conv_state = keep_rollback.then(|| state.clone());

        let padded = Tensor::cat(&[&state, &x_ct], 1)?; // [hc_dim, hist + T]
        let new_state = copy_persistent_tensor(&padded.narrow(1, t, hist)?)?;
        *conv_state = Some(new_state);

        let mut conv_acc: Option<Tensor> = None;
        for k in 0..kern {
            let shifted = padded.narrow(1, k * dil, t)?;
            let w_k = self.conv1d_weight.narrow(1, k, 1)?;
            let term = shifted.broadcast_mul(&w_k)?;
            conv_acc = Some(match conv_acc {
                Some(acc) => (acc + term)?,
                None => term,
            });
        }
        let conv_out = candle_nn::Activation::Silu
            .forward(&conv_acc.context("PLE conv kernel must be nonzero")?)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((t, hc, hidden))?;

        let out = ((res_hc + &gated)? + &conv_out)?;
        let rollback = if keep_rollback {
            Some(PleRollback {
                initial_prev_tokens: initial_prev.unwrap_or_default(),
                pass_tokens: tokens.to_vec(),
                initial_conv_state: initial_conv_state.context("missing PLE initial conv state")?,
                pass_conv_inputs: x_ct,
                keep_prev,
                hist,
            })
        } else {
            None
        };
        Ok((out, rollback))
    }

    fn forward_batch(
        &self,
        res_hc: &Tensor,
        lane_tokens: &[&[u32]],
        lane_states: &mut [&mut PleLayerState],
        keep_rollback: bool,
    ) -> Result<Tensor> {
        let (total_t, hc, hidden) = res_hc.dims3()?;
        let hc_dim = hc * hidden;
        let device = res_hc.device();
        anyhow::ensure!(
            lane_tokens.len() == lane_states.len(),
            "PLE batch lane count mismatch"
        );
        let expected_t: usize = lane_tokens.iter().map(|t| t.len()).sum();
        anyhow::ensure!(
            expected_t == total_t,
            "PLE batch token count {expected_t} != total_t {total_t}"
        );

        let keep_prev = self.meta.ngram_size.saturating_sub(1);
        let mut initial_prevs: Vec<Option<Vec<u32>>> = Vec::with_capacity(lane_tokens.len());
        let mut all_row_indices: Vec<u32> = Vec::with_capacity(total_t * self.meta.ngram_size);
        for (tokens, state) in lane_tokens.iter().zip(lane_states.iter_mut()) {
            initial_prevs.push(keep_rollback.then(|| state.prev_tokens.clone()));
            all_row_indices.extend(compute_ple_row_indices(
                &state.prev_tokens,
                tokens,
                &self.meta,
            ));
            if keep_prev > 0 {
                state.prev_tokens.extend_from_slice(tokens);
                if state.prev_tokens.len() > keep_prev {
                    let drop = state.prev_tokens.len() - keep_prev;
                    state.prev_tokens.drain(0..drop);
                }
            }
        }

        let gathered = self.table.gather_rows(&all_row_indices, device)?;
        let emb = gathered.reshape((total_t, self.meta.embed_dim()))?;

        let key = grouped_rms_norm(
            &self.ple_key.forward(&emb)?.reshape((total_t, hc, hidden))?,
            &self.norm_key,
            self.eps,
        )?;
        let value = self.ple_value.forward(&emb)?;
        let query = grouped_rms_norm(res_hc, &self.norm_query, self.eps)?;

        let s = ((&key * &query)?.sum_keepdim(2)? * (1.0 / (hidden as f64).sqrt()))?;
        let mag = s.abs()?.clamp(1e-6f32, f32::INFINITY)?.sqrt()?;
        let pos = s.gt(0.0f32)?.to_dtype(DType::F32)?;
        let neg = s.lt(0.0f32)?.to_dtype(DType::F32)?;
        let sgn = (pos - neg)?;
        let gate = candle_nn::ops::sigmoid(&(&sgn * &mag)?)?;

        #[cfg(target_os = "macos")]
        let fused_gated = if device.is_metal() {
            super::qwen4_metal::ple_gate_value(&value, &gate)?
        } else {
            None
        };
        #[cfg(not(target_os = "macos"))]
        let fused_gated: Option<Tensor> = None;
        let gated = match fused_gated {
            Some(gated) => gated,
            None => value.unsqueeze(1)?.broadcast_mul(&gate)?,
        };
        let normalized =
            grouped_rms_norm(&gated, &self.norm_conv, self.eps)?.reshape((total_t, hc_dim))?;

        let kern = self.meta.conv_kernel;
        let dil = self.meta.ngram_size;
        let hist = self.conv_hist_cols();
        let mut conv_outs = Vec::with_capacity(lane_tokens.len());
        let mut offset = 0usize;
        for ((tokens, state), initial_prev) in lane_tokens
            .iter()
            .zip(lane_states.iter_mut())
            .zip(initial_prevs)
        {
            let lane_t = tokens.len();
            let lane_norm = normalized.narrow(0, offset, lane_t)?.contiguous()?;
            offset += lane_t;

            #[cfg(feature = "cuda")]
            {
                state.retired = None;
            }
            state.conv_owner = Arc::new(());

            let conv_state = match state.conv_state.take() {
                Some(s) => s,
                None => exact_zero_f32((hc_dim, hist), device)?,
            };

            #[cfg(target_os = "macos")]
            if !keep_rollback
                && device.is_metal()
                && let Some((conv_acc, new_state)) =
                    super::qwen4_metal::ple_conv(&lane_norm, &conv_state, &self.conv1d_weight, dil)?
            {
                state.conv_state = Some(new_state);
                state.rollback = None;
                let conv_out = candle_nn::Activation::Silu
                    .forward(&conv_acc)?
                    .reshape((lane_t, hc, hidden))?;
                conv_outs.push(conv_out);
                continue;
            }

            let x_ct = lane_norm.transpose(0, 1)?.contiguous()?;
            let initial_conv_state = keep_rollback.then(|| conv_state.clone());
            let padded = Tensor::cat(&[&conv_state, &x_ct], 1)?;
            let new_state = copy_persistent_tensor(&padded.narrow(1, lane_t, hist)?)?;
            state.conv_state = Some(new_state);

            let mut conv_acc: Option<Tensor> = None;
            for k in 0..kern {
                let shifted = padded.narrow(1, k * dil, lane_t)?;
                let w_k = self.conv1d_weight.narrow(1, k, 1)?;
                let term = shifted.broadcast_mul(&w_k)?;
                conv_acc = Some(match conv_acc {
                    Some(acc) => (acc + term)?,
                    None => term,
                });
            }
            let conv_out = candle_nn::Activation::Silu
                .forward(&conv_acc.context("PLE conv kernel must be nonzero")?)?
                .transpose(0, 1)?
                .contiguous()?
                .reshape((lane_t, hc, hidden))?;
            state.rollback = if keep_rollback {
                Some(PleRollback {
                    initial_prev_tokens: initial_prev.unwrap_or_default(),
                    pass_tokens: tokens.to_vec(),
                    initial_conv_state: initial_conv_state
                        .context("missing PLE initial conv state")?,
                    pass_conv_inputs: x_ct,
                    keep_prev,
                    hist,
                })
            } else {
                None
            };
            conv_outs.push(conv_out);
        }

        let conv_out = Tensor::cat(&conv_outs, 0)?;
        Ok(((res_hc + &gated)? + &conv_out)?)
    }
}

struct PleRollback {
    initial_prev_tokens: Vec<u32>,
    pass_tokens: Vec<u32>,
    initial_conv_state: Tensor, // [hc_dim, hist]
    pass_conv_inputs: Tensor,   // [hc_dim, R]
    keep_prev: usize,
    hist: usize,
}

// ── Gated DeltaNet Block (Sigmoid Output Gate) ──────────────────────────────

enum DeltaNetQkvGate {
    Merged(Qwen4Linear),
    Separate { qkv: Qwen4Linear, gate: Qwen4Linear },
}

enum DeltaNetBetaAlpha {
    /// Merged `[beta | alpha]` — beta occupies rows `0..num_v_heads`, alpha `num_v_heads..2*num_v_heads`.
    Merged(Qwen4Linear),
    Separate {
        beta: Qwen4Linear,
        alpha: Qwen4Linear,
    },
}

struct Qwen4DeltaNetBlock {
    qkv_gate: DeltaNetQkvGate,
    beta_alpha: DeltaNetBetaAlpha,
    conv1d_weight: Tensor, // [conv_dim, conv_kernel] F32
    a_log: Tensor,         // [num_v_heads] F32 (already -exp(A_log) in GGUF)
    dt_bias: Tensor,       // [num_v_heads] F32
    ssm_norm: Tensor,      // [value_head_dim] F32
    out_proj: Qwen4Linear,
    num_k_heads: usize,
    num_v_heads: usize,
    key_head_dim: usize,
    value_head_dim: usize,
    key_dim: usize,
    value_dim: usize,
    conv_dim: usize,
    conv_kernel: usize,
    eps: f64,
}

fn l2_normalize_last(x: &Tensor, eps: f64) -> Result<Tensor> {
    let sq = (x * x)?.sum_keepdim(D::Minus1)?;
    let norm = (sq + eps.max(1e-12))?.sqrt()?;
    x.broadcast_div(&norm).map_err(Into::into)
}

fn tile_k_heads(x: &Tensor, ratio: usize) -> Result<Tensor> {
    if ratio == 1 {
        return Ok(x.clone());
    }
    let reps: Vec<&Tensor> = (0..ratio).map(|_| x).collect();
    Tensor::cat(&reps, 0)?.contiguous().map_err(Into::into)
}

fn conv1d_step_cpu(state: &Tensor, input: &Tensor, weight: &Tensor) -> Result<(Tensor, Tensor)> {
    let (_conv_dim, kernel_size) = state.dims2()?;
    let shifted = if kernel_size > 1 {
        let old = state.narrow(1, 1, kernel_size - 1)?;
        Tensor::cat(&[&old, &input.unsqueeze(1)?], 1)?
    } else {
        input.unsqueeze(1)?
    };
    let output = (&shifted * weight)?.sum(1)?;
    Ok((output, shifted))
}

fn deltanet_conv_snapshots(
    initial_state: &Tensor,
    inputs: &Tensor,
    kernel_size: usize,
) -> Result<Tensor> {
    let (seq_len, _) = inputs.dims2()?;
    let history = Tensor::cat(&[initial_state, &inputs.transpose(0, 1)?], 1)?;
    let snapshots = (0..seq_len)
        .map(|row| history.narrow(1, row + 1, kernel_size)?.unsqueeze(0))
        .collect::<candle_core::Result<Vec<_>>>()?;
    Tensor::cat(&snapshots, 0).map_err(Into::into)
}

fn deltanet_step_cpu(
    s: &Tensor,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    beta: f32,
    g: f32,
) -> Result<(Tensor, Tensor)> {
    let decay = g.exp() as f64;
    let decayed_s = (s * decay)?;
    let k_col = k.unsqueeze(1)?;
    let retrieved = decayed_s.t()?.matmul(&k_col)?.squeeze(1)?;
    let delta = ((v - &retrieved)? * beta as f64)?;
    let update = k_col.matmul(&delta.unsqueeze(0)?)?;
    let new_s = decayed_s.add(&update)?;
    let output = new_s.t()?.matmul(&q.unsqueeze(1)?)?.squeeze(1)?;
    Ok((output, new_s))
}

impl Qwen4DeltaNetBlock {
    fn load(
        tensors: &mut HashMap<String, Arc<QTensor>>,
        layer_idx: usize,
        md: &GgufMetadata,
        device: &Device,
    ) -> Result<Self> {
        let num_k_heads = md.ssm_group_count;
        let num_v_heads = md.ssm_time_step_rank;
        let key_head_dim = md.ssm_state_size;
        let value_head_dim = md.ssm_state_size;
        let key_dim = num_k_heads * key_head_dim;
        let value_dim = num_v_heads * value_head_dim;
        let conv_dim = key_dim * 2 + value_dim;
        let conv_kernel = md.ssm_conv_kernel;

        let qkv_gate = if let Some(qt) =
            tensors.remove(&format!("blk.{layer_idx}.attn_qkv_gate.weight"))
        {
            DeltaNetQkvGate::Merged(Qwen4Linear::from_qtensor(qt, device)?)
        } else {
            DeltaNetQkvGate::Separate {
                qkv: load_qmatmul(tensors, &format!("blk.{layer_idx}.attn_qkv.weight"), device)?,
                gate: load_qmatmul(
                    tensors,
                    &format!("blk.{layer_idx}.attn_gate.weight"),
                    device,
                )?,
            }
        };

        let beta_alpha = if let Some(qt) =
            tensors.remove(&format!("blk.{layer_idx}.ssm_beta_alpha.weight"))
        {
            DeltaNetBetaAlpha::Merged(Qwen4Linear::from_qtensor(qt, device)?)
        } else {
            DeltaNetBetaAlpha::Separate {
                beta: load_qmatmul(tensors, &format!("blk.{layer_idx}.ssm_beta.weight"), device)?,
                alpha: load_qmatmul(
                    tensors,
                    &format!("blk.{layer_idx}.ssm_alpha.weight"),
                    device,
                )?,
            }
        };

        let conv1d_weight = load_f32_tensor(
            tensors,
            &format!("blk.{layer_idx}.ssm_conv1d.weight"),
            device,
        )?
        .reshape((conv_dim, conv_kernel))?;
        let a_log = load_f32_tensor(tensors, &format!("blk.{layer_idx}.ssm_a"), device)?
            .reshape((num_v_heads,))?;
        let dt_bias = load_f32_tensor(tensors, &format!("blk.{layer_idx}.ssm_dt.bias"), device)?
            .reshape((num_v_heads,))?;
        let ssm_norm =
            load_f32_tensor(tensors, &format!("blk.{layer_idx}.ssm_norm.weight"), device)?
                .reshape((value_head_dim,))?;
        let out_proj = load_qmatmul(tensors, &format!("blk.{layer_idx}.ssm_out.weight"), device)?;

        Ok(Self {
            qkv_gate,
            beta_alpha,
            conv1d_weight,
            a_log,
            dt_bias,
            ssm_norm,
            out_proj,
            num_k_heads,
            num_v_heads,
            key_head_dim,
            value_head_dim,
            key_dim,
            value_dim,
            conv_dim,
            conv_kernel,
            eps: md.rms_norm_eps,
        })
    }

    fn project_inputs(&self, cur: &Tensor) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let (seq_len, hidden) = cur.dims2()?;
        let device = cur.device();
        let _ = (seq_len, hidden);

        #[cfg(target_os = "macos")]
        if device.is_metal()
            && (1..=16).contains(&seq_len)
            && hidden.is_multiple_of(32)
            && let (DeltaNetQkvGate::Merged(qkv_proj), DeltaNetBetaAlpha::Merged(ba_proj)) =
                (&self.qkv_gate, &self.beta_alpha)
            && let (Some((qkv_w, qkv_out, qkv_in)), Some(ba_w)) =
                (qkv_proj.metal_q8_0_weights(), ba_proj.metal_bf16())
            && qkv_in == hidden
            && qkv_out == self.conv_dim + self.value_dim
            && ba_w.dims2()? == (2 * self.num_v_heads, hidden)
        {
            return super::qwen4_metal::dn_proj_fused(
                qkv_w,
                ba_w,
                cur,
                self.conv_dim,
                self.value_dim,
                self.num_v_heads,
                hidden,
            )
            .map_err(Into::into);
        }

        #[cfg(feature = "cuda")]
        let fused_qkv_ba = if device.is_cuda()
            && cur.dtype() == DType::F32
            && seq_len <= super::qwen4_cuda::MATVEC_MAX_ROWS
            && let (DeltaNetQkvGate::Merged(qkv_proj), DeltaNetBetaAlpha::Merged(ba_proj)) =
                (&self.qkv_gate, &self.beta_alpha)
            && let (Some(qw), Some(baw)) = (qkv_proj.cuda_quant(), ba_proj.cuda_bf16())
        {
            Some(super::qwen4_cuda::qmatvec_ba_dp4a(cur, qw, baw)?)
        } else {
            None
        };
        #[cfg(not(feature = "cuda"))]
        let fused_qkv_ba: Option<(Tensor, Tensor)> = None;
        let (pre_qkvz, pre_ba) = match fused_qkv_ba {
            Some((a, b)) => (Some(a), Some(b)),
            None => (None, None),
        };

        let (qkv_all, z_all) = match &self.qkv_gate {
            DeltaNetQkvGate::Merged(proj) => {
                // A prompt chunk projects straight into the two column groups.
                #[cfg(target_os = "macos")]
                let planes = proj.forward_split(cur, &[self.conv_dim, self.value_dim])?;
                #[cfg(not(target_os = "macos"))]
                let planes: Option<Vec<Tensor>> = None;
                if let Some(mut planes) = planes
                    && planes.len() == 2
                    && let (Some(z), Some(qkv)) = (planes.pop(), planes.pop())
                {
                    (qkv, z)
                } else {
                    let qkvz = match pre_qkvz {
                        Some(t) => t,
                        None => proj.forward(cur)?,
                    };
                    #[cfg(target_os = "macos")]
                    if device.is_metal() {
                        super::qwen4_metal::split_2_cols(&qkvz, self.conv_dim, self.value_dim)?
                    } else {
                        let qkv = qkvz.narrow(1, 0, self.conv_dim)?.contiguous()?;
                        let z = qkvz
                            .narrow(1, self.conv_dim, self.value_dim)?
                            .contiguous()?;
                        (qkv, z)
                    }
                    #[cfg(not(target_os = "macos"))]
                    {
                        let qkv = if seq_len == 1 && qkvz.is_contiguous() {
                            qkvz.flatten_all()?
                                .narrow(0, 0, self.conv_dim)?
                                .reshape((1, self.conv_dim))?
                        } else {
                            qkvz.narrow(1, 0, self.conv_dim)?.contiguous()?
                        };
                        let z = qkvz.narrow(1, self.conv_dim, self.value_dim)?;
                        // The CUDA gate kernel reads the gate columns in place.
                        let z = if device.is_cuda() { z } else { z.contiguous()? };
                        (qkv, z)
                    }
                }
            }
            DeltaNetQkvGate::Separate { qkv, gate } => (qkv.forward(cur)?, gate.forward(cur)?),
        };

        // Note: merged `ssm_beta_alpha.weight` places beta FIRST, alpha SECOND.
        let (beta_all, alpha_all) = match &self.beta_alpha {
            DeltaNetBetaAlpha::Merged(proj) => {
                let ba = match pre_ba {
                    Some(t) => t,
                    None => proj.forward(cur)?,
                };
                #[cfg(target_os = "macos")]
                if device.is_metal() {
                    super::qwen4_metal::split_2_cols(&ba, self.num_v_heads, self.num_v_heads)?
                } else {
                    let beta = ba.narrow(1, 0, self.num_v_heads)?.contiguous()?;
                    let alpha = ba
                        .narrow(1, self.num_v_heads, self.num_v_heads)?
                        .contiguous()?;
                    (beta, alpha)
                }
                #[cfg(not(target_os = "macos"))]
                {
                    if seq_len == 1 && ba.is_contiguous() {
                        let flat = ba.flatten_all()?;
                        let beta = flat
                            .narrow(0, 0, self.num_v_heads)?
                            .reshape((1, self.num_v_heads))?;
                        let alpha = flat
                            .narrow(0, self.num_v_heads, self.num_v_heads)?
                            .reshape((1, self.num_v_heads))?;
                        (beta, alpha)
                    } else {
                        let beta = ba.narrow(1, 0, self.num_v_heads)?.contiguous()?;
                        let alpha = ba
                            .narrow(1, self.num_v_heads, self.num_v_heads)?
                            .contiguous()?;
                        (beta, alpha)
                    }
                }
            }
            DeltaNetBetaAlpha::Separate { beta, alpha } => {
                (beta.forward(cur)?, alpha.forward(cur)?)
            }
        };

        Ok((qkv_all, z_all, beta_all, alpha_all))
    }

    fn forward_hc(
        &self,
        cur: &Tensor,
        slot: &mut Qwen4DeltaNetLayerCache,
        keep_speculative_snapshots: bool,
        #[cfg(target_os = "macos")] hc_target: Option<HcCombineTarget<'_>>,
    ) -> Result<BlockOrHcOut> {
        let device = cur.device();
        let (qkv_all, z_all, beta_all, alpha_all) = self.project_inputs(cur)?;
        super::profiling::mark_region(device, "q4.dn.proj");
        let (recurrent_output, output_gated) = self.scan_lane(
            &qkv_all,
            &z_all,
            &beta_all,
            &alpha_all,
            slot,
            keep_speculative_snapshots,
        )?;
        super::profiling::mark_region(device, "q4.dn.scan");
        let out = self.project_output_hc(
            &recurrent_output,
            &z_all,
            output_gated,
            #[cfg(target_os = "macos")]
            hc_target,
        )?;
        super::profiling::mark_region(device, "q4.dn.out");
        Ok(out)
    }

    fn forward_batch_hc(
        &self,
        cur: &Tensor,
        lane_rows: &[usize],
        lane_slots: &mut [&mut Qwen4DeltaNetLayerCache],
        keep_speculative_snapshots: bool,
        #[cfg(target_os = "macos")] hc_target: Option<HcCombineTarget<'_>>,
    ) -> Result<BlockOrHcOut> {
        anyhow::ensure!(
            lane_rows.len() == lane_slots.len(),
            "DeltaNet batch lane count mismatch"
        );
        let (qkv_all, z_all, beta_all, alpha_all) = self.project_inputs(cur)?;
        #[cfg(target_os = "macos")]
        if cur.device().is_metal()
            && !keep_speculative_snapshots
            && lane_rows.len() >= 2
            && lane_rows.iter().all(|&r| r == 1)
            && self.key_head_dim == 128
            && self.value_head_dim == 128
            && self.conv_kernel <= 8
        {
            let device = cur.device();
            struct PreparedDnLane {
                conv_state: Tensor,
                rec_state: Tensor,
                prev_owner: Option<Arc<()>>,
                in_place_state: bool,
                reuse_conv: Option<Tensor>,
                recycled_conv: Option<Tensor>,
            }
            let mut prepared = Vec::with_capacity(lane_slots.len());
            for slot in lane_slots.iter_mut() {
                let (conv_state, rec_state, prev_owner) = match slot.cache.take() {
                    Some(c) => (c.conv_state, c.recurrent_state, Some(c.state_owner)),
                    None => (
                        exact_zero_f32((self.conv_dim, self.conv_kernel), device)?,
                        exact_zero_f32(
                            (self.num_v_heads, self.key_head_dim, self.value_head_dim),
                            device,
                        )?,
                        None,
                    ),
                };
                let unique_owner = prev_owner
                    .as_ref()
                    .is_none_or(|owner| Arc::strong_count(owner) == 1);
                let in_place_state = unique_owner;
                let reuse_conv = if in_place_state {
                    let scratch_conv = slot.scratch_conv.take();
                    let _ = slot.scratch_rec.take();
                    let scratch_unique = slot
                        .scratch_owner
                        .take()
                        .is_some_and(|owner| Arc::strong_count(&owner) == 1);
                    slot.initial_owner = None;
                    if scratch_unique { scratch_conv } else { None }
                } else {
                    slot.scratch_conv = None;
                    slot.scratch_rec = None;
                    slot.scratch_owner = None;
                    slot.initial_owner = None;
                    None
                };
                let recycled_conv = in_place_state.then(|| conv_state.clone());
                prepared.push(PreparedDnLane {
                    conv_state,
                    rec_state,
                    prev_owner,
                    in_place_state,
                    reuse_conv,
                    recycled_conv,
                });
            }
            let lane_inputs: Vec<super::qwen35_deltanet_metal::DeltaNetBatchLane<'_>> = prepared
                .iter()
                .map(|p| super::qwen35_deltanet_metal::DeltaNetBatchLane {
                    conv_state: &p.conv_state,
                    rec_state: &p.rec_state,
                    in_place_state: p.in_place_state,
                    reuse_conv_state: p.reuse_conv.as_ref(),
                })
                .collect();
            let (gated_all, out_states) = super::qwen35_deltanet_metal::decode_batch_128(
                &qkv_all,
                &z_all,
                &alpha_all,
                &beta_all,
                &self.conv1d_weight,
                &self.a_log,
                &self.dt_bias,
                &self.ssm_norm,
                self.num_k_heads,
                self.num_v_heads,
                self.conv_kernel,
                self.eps as f32,
                2,
                &lane_inputs,
            )?;
            for ((slot, prep), (next_conv, next_rec)) in
                lane_slots.iter_mut().zip(prepared).zip(out_states)
            {
                let conv_state = ensure_exact_persistent_f32(next_conv)?;
                let rec_state = ensure_exact_persistent_f32(next_rec)?;
                let state_owner = if prep.in_place_state {
                    slot.initial_owner = None;
                    slot.scratch_conv = prep.recycled_conv;
                    slot.scratch_owner = Some(Arc::new(()));
                    prep.prev_owner.unwrap_or_else(|| Arc::new(()))
                } else {
                    slot.initial_owner = None;
                    Arc::new(())
                };
                slot.cache = Some(DeltaNetCache {
                    conv_state,
                    recurrent_state: rec_state,
                    speculative_state: None,
                    state_owner,
                });
            }
            return self.project_output_hc(
                &gated_all,
                &z_all,
                true,
                #[cfg(target_os = "macos")]
                hc_target,
            );
        }
        let mut lane_outs = Vec::with_capacity(lane_rows.len());
        let mut lane_gated = Vec::with_capacity(lane_rows.len());
        let mut offset = 0usize;
        for (&rows, slot) in lane_rows.iter().zip(lane_slots.iter_mut()) {
            let qkv_l = qkv_all.narrow(0, offset, rows)?.contiguous()?;
            let z_l = z_all.narrow(0, offset, rows)?.contiguous()?;
            let beta_l = beta_all.narrow(0, offset, rows)?.contiguous()?;
            let alpha_l = alpha_all.narrow(0, offset, rows)?.contiguous()?;
            let (out, gated) = self.scan_lane(
                &qkv_l,
                &z_l,
                &beta_l,
                &alpha_l,
                slot,
                keep_speculative_snapshots,
            )?;
            lane_outs.push(out);
            lane_gated.push((gated, z_l));
            offset += rows;
        }
        let all_gated = lane_gated.iter().all(|(g, _)| *g);
        let none_gated = lane_gated.iter().all(|(g, _)| !*g);
        if all_gated {
            let all_f16 = lane_outs.iter().all(|t| t.dtype() == DType::F16);
            let reshaped = lane_outs
                .into_iter()
                .map(|t| {
                    let rows = t.dim(0)?;
                    let t = if all_f16 { t } else { t.to_dtype(DType::F32)? };
                    t.reshape((rows, self.value_dim)).map_err(Into::into)
                })
                .collect::<Result<Vec<_>>>()?;
            let combined = Tensor::cat(&reshaped, 0)?;
            self.project_output_hc(
                &combined,
                &z_all,
                true,
                #[cfg(target_os = "macos")]
                hc_target,
            )
        } else if none_gated {
            let combined = Tensor::cat(&lane_outs, 0)?;
            self.project_output_hc(
                &combined,
                &z_all,
                false,
                #[cfg(target_os = "macos")]
                hc_target,
            )
        } else {
            let mut gated_rows = Vec::with_capacity(lane_outs.len());
            for (out, (is_gated, z_l)) in lane_outs.into_iter().zip(lane_gated) {
                let seq_len = out.dim(0)?;
                if is_gated {
                    gated_rows.push(
                        out.to_dtype(DType::F32)?
                            .reshape((seq_len, self.value_dim))?,
                    );
                } else {
                    gated_rows.push(self.gate_recurrent_output(&out, &z_l)?);
                }
            }
            let combined = Tensor::cat(&gated_rows, 0)?;
            #[cfg(target_os = "macos")]
            if let Some(target) = hc_target
                && let Some((new_res, psq)) =
                    self.out_proj.try_forward_hc_combine(&combined, target)?
            {
                return Ok(BlockOrHcOut::Combined(new_res, psq));
            }
            Ok(BlockOrHcOut::Dense(self.out_proj.forward(&combined)?))
        }
    }

    fn scan_lane(
        &self,
        qkv_all: &Tensor,
        z_all: &Tensor,
        beta_all: &Tensor,
        alpha_all: &Tensor,
        slot: &mut Qwen4DeltaNetLayerCache,
        keep_speculative_snapshots: bool,
    ) -> Result<(Tensor, bool)> {
        let seq_len = qkv_all.dim(0)?;
        let device = qkv_all.device();

        let (conv_state, rec_state, prev_owner) = match slot.cache.take() {
            Some(c) => (c.conv_state, c.recurrent_state, Some(c.state_owner)),
            None => (
                exact_zero_f32((self.conv_dim, self.conv_kernel), device)?,
                exact_zero_f32(
                    (self.num_v_heads, self.key_head_dim, self.value_head_dim),
                    device,
                )?,
                None,
            ),
        };
        #[cfg(any(target_os = "macos", feature = "cuda"))]
        let unique_owner = prev_owner
            .as_ref()
            .is_none_or(|owner| Arc::strong_count(owner) == 1);
        #[cfg(target_os = "macos")]
        let in_place_state = seq_len == 1 && !keep_speculative_snapshots && unique_owner;
        #[cfg(target_os = "macos")]
        let (reuse_conv, reuse_rec) = if keep_speculative_snapshots || in_place_state {
            let scratch_conv = slot.scratch_conv.take();
            let scratch_rec = slot.scratch_rec.take();
            let scratch_unique = slot
                .scratch_owner
                .take()
                .is_some_and(|owner| Arc::strong_count(&owner) == 1);
            if !scratch_unique {
                (None, None)
            } else if keep_speculative_snapshots {
                (scratch_conv, scratch_rec)
            } else {
                // A decode step updates the recurrent state in place and
                // needs only a convolution buffer to write.
                slot.initial_owner = None;
                (scratch_conv, None)
            }
        } else {
            slot.scratch_conv = None;
            slot.scratch_rec = None;
            slot.scratch_owner = None;
            slot.initial_owner = None;
            (None, None)
        };
        let initial_conv_state = keep_speculative_snapshots.then(|| conv_state.clone());
        #[cfg(target_os = "macos")]
        let initial_rec_state = keep_speculative_snapshots.then(|| rec_state.clone());
        // A decode step that owns its states alone leaves the convolution
        // state it read free; the next step writes into it, so the 30
        // recurrent layers allocate no buffer per token.
        #[cfg(target_os = "macos")]
        let recycled_conv = in_place_state.then(|| conv_state.clone());

        enum Rollback {
            Snapshots(Tensor),
            #[cfg(target_os = "macos")]
            Replay(super::qwen35_deltanet_metal::DeltaNetReplayTerms),
        }

        #[cfg(feature = "cuda")]
        let mut cuda_step_owner: Option<Arc<()>> = None;
        #[cfg(feature = "cuda")]
        let cuda_out = if device.is_cuda()
            && seq_len == 1
            && !keep_speculative_snapshots
            && self.key_head_dim == 128
            && self.value_head_dim == 128
            && self.conv_kernel == 4
            && qkv_all.dtype() == DType::F32
            && z_all.dtype() == DType::F32
            && conv_state.is_contiguous()
            && rec_state.is_contiguous()
            && (conv_state.layout().start_offset() & 3) == 0
            && (self.conv1d_weight.layout().start_offset() & 3) == 0
        {
            let (out_conv, out_rec, next_owner) = if unique_owner {
                (
                    conv_state.clone(),
                    rec_state.clone(),
                    prev_owner.as_ref().map_or_else(|| Arc::new(()), Arc::clone),
                )
            } else {
                let (oc, or, no) = match slot.retired.take() {
                    Some((rc, rr, ro))
                        if Arc::strong_count(&ro) == 1
                            && rc.dims() == conv_state.dims()
                            && rr.dims() == rec_state.dims()
                            && rc.is_contiguous()
                            && rr.is_contiguous()
                            && (rc.layout().start_offset() & 3) == 0 =>
                    {
                        (rc, rr, ro)
                    }
                    _ => (
                        super::qwen4_cuda::alloc_uninit_f32(
                            (self.conv_dim, self.conv_kernel),
                            device,
                        )?,
                        super::qwen4_cuda::alloc_uninit_f32(
                            (self.num_v_heads, self.key_head_dim, self.value_head_dim),
                            device,
                        )?,
                        Arc::new(()),
                    ),
                };
                if let Some(po) = prev_owner.as_ref() {
                    slot.retired = Some((conv_state.clone(), rec_state.clone(), Arc::clone(po)));
                }
                (oc, or, no)
            };
            let qkv = qkv_all.contiguous()?;
            let alpha = alpha_all.contiguous()?;
            let beta = beta_all.contiguous()?;
            let gated = super::qwen4_cuda::dn_decode_step(
                &qkv,
                &z_all,
                &conv_state,
                &out_conv,
                &rec_state,
                &out_rec,
                &self.conv1d_weight,
                &alpha,
                &beta,
                &self.a_log,
                &self.dt_bias,
                &self.ssm_norm,
                self.num_k_heads,
                self.num_v_heads,
                self.eps as f32,
            )?;
            cuda_step_owner = Some(next_owner);
            Some((gated, out_conv, out_rec, None, true))
        } else {
            slot.retired = None;
            if device.is_cuda()
                && super::qwen35_deltanet_cuda::supports(
                    seq_len,
                    self.conv_dim,
                    self.conv_kernel,
                    self.num_k_heads,
                    self.num_v_heads,
                    self.key_head_dim,
                    self.value_head_dim,
                )
            {
                let qkv = qkv_all.contiguous()?;
                let alpha = alpha_all.contiguous()?;
                let beta = beta_all.contiguous()?;
                let scan =
                    |qkv: &Tensor, alpha: &Tensor, beta: &Tensor, conv: &Tensor, rec: &Tensor| {
                        super::qwen35_deltanet_cuda::prefill(
                            qkv,
                            conv,
                            rec,
                            &self.conv1d_weight,
                            alpha,
                            beta,
                            &self.a_log,
                            &self.dt_bias,
                            self.num_k_heads,
                            self.num_v_heads,
                            self.key_head_dim,
                            self.value_head_dim,
                            self.conv_kernel,
                        )
                    };
                if keep_speculative_snapshots {
                    // Draft verification keeps the recurrent state after every
                    // row for rollback: scan the few rows one at a time, which
                    // matches single-token decode bit for bit.
                    let mut conv = conv_state.clone();
                    let mut rec = rec_state.clone();
                    let mut outputs = Vec::with_capacity(seq_len);
                    let mut snapshots = Vec::with_capacity(seq_len);
                    for row in 0..seq_len {
                        let (out, next_conv, next_rec) = scan(
                            &qkv.narrow(0, row, 1)?,
                            &alpha.narrow(0, row, 1)?,
                            &beta.narrow(0, row, 1)?,
                            &conv,
                            &rec,
                        )?;
                        outputs.push(out);
                        snapshots.push(next_rec.unsqueeze(0)?);
                        conv = next_conv;
                        rec = next_rec;
                    }
                    Some((
                        Tensor::cat(&outputs, 0)?,
                        conv,
                        rec,
                        Some(Rollback::Snapshots(Tensor::cat(&snapshots, 0)?)),
                        false,
                    ))
                } else {
                    let (out, cs, rs) = scan(&qkv, &alpha, &beta, &conv_state, &rec_state)?;
                    Some((out, cs, rs, None, false))
                }
            } else {
                None
            }
        };
        #[cfg(not(feature = "cuda"))]
        let cuda_out: Option<(Tensor, Tensor, Tensor, Option<Rollback>, bool)> = None;

        #[cfg(target_os = "macos")]
        let metal_out = if cuda_out.is_none()
            && device.is_metal()
            && self.conv_kernel <= 8
            && self.key_head_dim <= 256
            && (!keep_speculative_snapshots || seq_len > 1)
        {
            // Mode 2 fuses Qwen4's RMSNorm(y) * sigmoid(z) right into the single-token
            // DeltaNet Metal kernel; multi-token uses `qwen4_metal::head_rmsnorm_sigmoid_gate`.
            let gate_3d = z_all.unsqueeze(0)?;
            let (out, cs, rs, replay, gated) =
                super::qwen35_deltanet_metal::prefill_with_gate_mode_and_reuse(
                    &qkv_all.contiguous()?,
                    &conv_state,
                    &rec_state,
                    &self.conv1d_weight,
                    &alpha_all.contiguous()?,
                    &beta_all.contiguous()?,
                    &self.a_log,
                    &self.dt_bias,
                    self.num_k_heads,
                    self.num_v_heads,
                    self.key_head_dim,
                    self.value_head_dim,
                    self.conv_kernel,
                    keep_speculative_snapshots,
                    &gate_3d,
                    &self.ssm_norm,
                    self.eps as f32,
                    2,
                    in_place_state,
                    reuse_conv.as_ref(),
                    reuse_rec.as_ref(),
                    keep_speculative_snapshots,
                )?;
            Some((out, cs, rs, replay.map(Rollback::Replay), gated))
        } else {
            None
        };
        #[cfg(not(target_os = "macos"))]
        let metal_out: Option<(Tensor, Tensor, Tensor, Option<Rollback>, bool)> = None;

        #[cfg(target_os = "macos")]
        let metal_out_ran = metal_out.is_some();
        let (recurrent_output, conv_state, rec_state, rollback_state, output_gated) =
            if let Some(res) = cuda_out.or(metal_out) {
                res
            } else {
                let mut conv_state = conv_state;
                let mut rec_state = rec_state;
                let mut outputs = Vec::with_capacity(seq_len);
                let mut snapshots = keep_speculative_snapshots.then(|| Vec::with_capacity(seq_len));
                let gqa_ratio = self.num_v_heads / self.num_k_heads;
                let q_scale = 1.0 / (self.key_head_dim as f64).sqrt();

                for t in 0..seq_len {
                    let qkv = qkv_all.get(t)?.contiguous()?;
                    let alpha_in = alpha_all.get(t)?.contiguous()?;
                    let beta_in = beta_all.get(t)?.contiguous()?;
                    let (conv_out, new_cs) =
                        conv1d_step_cpu(&conv_state, &qkv, &self.conv1d_weight)?;
                    conv_state = new_cs;
                    let conv_out = candle_nn::Activation::Silu.forward(&conv_out)?;
                    let q_raw = conv_out
                        .narrow(0, 0, self.key_dim)?
                        .reshape((self.num_k_heads, self.key_head_dim))?;
                    let k_raw = conv_out
                        .narrow(0, self.key_dim, self.key_dim)?
                        .reshape((self.num_k_heads, self.key_head_dim))?;
                    let v = conv_out
                        .narrow(0, self.key_dim * 2, self.value_dim)?
                        .reshape((self.num_v_heads, self.value_head_dim))?;
                    let q = (l2_normalize_last(&tile_k_heads(&q_raw, gqa_ratio)?, self.eps)?
                        * q_scale)?;
                    let k = l2_normalize_last(&tile_k_heads(&k_raw, gqa_ratio)?, self.eps)?;

                    let beta_vals: Vec<f32> = candle_nn::ops::sigmoid(&beta_in)?.to_vec1()?;
                    let g_vals: Vec<f32> =
                        (&self.a_log * &softplus(&(&alpha_in + &self.dt_bias)?)?)?.to_vec1()?;

                    let mut head_outs = Vec::with_capacity(self.num_v_heads);
                    let mut next_states = Vec::with_capacity(self.num_v_heads);
                    for h in 0..self.num_v_heads {
                        let (out_h, s_h) = deltanet_step_cpu(
                            &rec_state.get(h)?,
                            &q.get(h)?,
                            &k.get(h)?,
                            &v.get(h)?,
                            beta_vals[h],
                            g_vals[h],
                        )?;
                        head_outs.push(out_h.unsqueeze(0)?);
                        next_states.push(s_h.unsqueeze(0)?);
                    }
                    rec_state = Tensor::cat(&next_states, 0)?;
                    outputs.push(Tensor::cat(&head_outs, 0)?.unsqueeze(0)?);
                    if let Some(snaps) = snapshots.as_mut() {
                        snaps.push(rec_state.unsqueeze(0)?);
                    }
                }
                let rollback = snapshots
                    .map(|snaps| Tensor::cat(&snaps, 0).map(Rollback::Snapshots))
                    .transpose()?;
                (
                    Tensor::cat(&outputs, 0)?,
                    conv_state,
                    rec_state,
                    rollback,
                    false,
                )
            };

        let (conv_state, rec_state) = if device.is_metal() {
            (
                ensure_exact_persistent_f32(conv_state)?,
                ensure_exact_persistent_f32(rec_state)?,
            )
        } else if !keep_speculative_snapshots && seq_len > 1 {
            (
                copy_persistent_tensor(&conv_state)?,
                copy_persistent_tensor(&rec_state)?,
            )
        } else {
            (conv_state, rec_state)
        };

        let speculative_state = if keep_speculative_snapshots {
            Some(
                match rollback_state.context("Qwen4 DeltaNet rollback data is missing")? {
                    Rollback::Snapshots(recurrent_snaps) => {
                        DeltaNetSpeculativeState::Snapshots(DeltaNetSnapshots {
                            conv_state: copy_persistent_tensor(&deltanet_conv_snapshots(
                                initial_conv_state
                                    .as_ref()
                                    .context("missing DeltaNet initial conv state")?,
                                qkv_all,
                                self.conv_kernel,
                            )?)?,
                            recurrent_state: copy_persistent_tensor(&recurrent_snaps)?,
                        })
                    }
                    #[cfg(target_os = "macos")]
                    Rollback::Replay(replay) => DeltaNetSpeculativeState::Replay(DeltaNetReplay {
                        initial_conv_state: ensure_exact_persistent_f32(
                            initial_conv_state.context("missing DeltaNet initial conv state")?,
                        )?,
                        conv_inputs: qkv_all.contiguous()?,
                        initial_recurrent_state: ensure_exact_persistent_f32(
                            initial_rec_state.context("missing DeltaNet initial rec state")?,
                        )?,
                        keys: replay.keys,
                        deltas: replay.deltas,
                        decays: replay.decays,
                    }),
                },
            )
        } else {
            None
        };

        #[cfg(target_os = "macos")]
        let state_owner = if in_place_state {
            slot.initial_owner = None;
            if metal_out_ran {
                slot.scratch_conv = recycled_conv;
                slot.scratch_owner = Some(Arc::new(()));
            }
            prev_owner.unwrap_or_else(|| Arc::new(()))
        } else {
            slot.initial_owner = if keep_speculative_snapshots {
                prev_owner
            } else {
                None
            };
            Arc::new(())
        };
        #[cfg(not(target_os = "macos"))]
        let state_owner = {
            #[cfg(feature = "cuda")]
            {
                let _ = prev_owner;
                cuda_step_owner.unwrap_or_else(|| Arc::new(()))
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = prev_owner;
                Arc::new(())
            }
        };

        slot.cache = Some(DeltaNetCache {
            conv_state,
            recurrent_state: rec_state,
            speculative_state,
            state_owner,
        });

        Ok((recurrent_output, output_gated))
    }

    fn gate_recurrent_output(&self, recurrent_output: &Tensor, z_all: &Tensor) -> Result<Tensor> {
        let seq_len = recurrent_output.dim(0)?;
        let device = recurrent_output.device();
        #[cfg(target_os = "macos")]
        if device.is_metal() {
            return super::qwen4_metal::head_rmsnorm_sigmoid_gate(
                recurrent_output,
                z_all,
                &self.ssm_norm,
                self.eps as f32,
            )
            .map_err(Into::into);
        }
        #[cfg(not(target_os = "macos"))]
        {
            #[cfg(feature = "cuda")]
            if device.is_cuda()
                && recurrent_output.dtype() == DType::F32
                && z_all.dtype() == DType::F32
            {
                return super::qwen4_cuda::dn_gate(
                    recurrent_output,
                    z_all,
                    &self.ssm_norm,
                    self.eps as f32,
                )
                .map_err(Into::into);
            }
            let _ = device;
        }
        let normed = rms_norm_f32(recurrent_output, &self.ssm_norm, self.eps)?;
        let z_3d = z_all.reshape((seq_len, self.num_v_heads, self.value_head_dim))?;
        (&normed * &candle_nn::ops::sigmoid(&z_3d)?)?
            .reshape((seq_len, self.value_dim))
            .map_err(Into::into)
    }

    fn project_output_hc(
        &self,
        recurrent_output: &Tensor,
        z_all: &Tensor,
        output_gated: bool,
        #[cfg(target_os = "macos")] hc_target: Option<HcCombineTarget<'_>>,
    ) -> Result<BlockOrHcOut> {
        let seq_len = recurrent_output.dim(0)?;
        let device = recurrent_output.device();
        let _ = device;
        // Qwen4 GDN output gating: RMSNorm(y, ssm_norm) * sigmoid(z)
        if output_gated {
            #[cfg(target_os = "macos")]
            if device.is_metal() && recurrent_output.dtype() == DType::F16 {
                let gated_3d = recurrent_output.reshape((1, seq_len, self.value_dim))?;
                if let Some(out_3d) = self.out_proj.forward_half_input(&gated_3d)? {
                    return Ok(BlockOrHcOut::Dense(out_3d.squeeze(0)?));
                }
                let gated_f32 = recurrent_output
                    .to_dtype(DType::F32)?
                    .reshape((seq_len, self.value_dim))?;
                if let Some(target) = hc_target
                    && let Some((new_res, psq)) =
                        self.out_proj.try_forward_hc_combine(&gated_f32, target)?
                {
                    return Ok(BlockOrHcOut::Combined(new_res, psq));
                }
                return Ok(BlockOrHcOut::Dense(self.out_proj.forward(&gated_f32)?));
            }
            let gated = recurrent_output.reshape((seq_len, self.value_dim))?;
            #[cfg(target_os = "macos")]
            if let Some(target) = hc_target
                && let Some((new_res, psq)) =
                    self.out_proj.try_forward_hc_combine(&gated, target)?
            {
                return Ok(BlockOrHcOut::Combined(new_res, psq));
            }
            return Ok(BlockOrHcOut::Dense(self.out_proj.forward(&gated)?));
        }
        let gated = self.gate_recurrent_output(recurrent_output, z_all)?;
        #[cfg(target_os = "macos")]
        if let Some(target) = hc_target
            && let Some((new_res, psq)) = self.out_proj.try_forward_hc_combine(&gated, target)?
        {
            return Ok(BlockOrHcOut::Combined(new_res, psq));
        }
        Ok(BlockOrHcOut::Dense(self.out_proj.forward(&gated)?))
    }
}

// ── QSA Full Attention + K-Pool MQA Indexer (reused by MTP) ─────────────────

struct QsaIndexer {
    q_proj: Qwen4Linear, // [n_idx_heads * idx_dim, hidden]
    k_proj: Qwen4Linear, // [idx_dim, hidden]
    q_norm: Tensor,      // [idx_dim] F32
    k_norm: Tensor,      // [idx_dim] F32
    n_heads: usize,
    head_dim: usize,
    top_k: usize,
    compress_ratio: usize,
}

struct QsaIdxRollback {
    prev_tail: Option<Tensor>,
    pass_raw_k: Tensor,
}

const POOLED_K_MIN_CAPACITY: usize = 256;

/// Preallocated, COW-safe F16 buffer for QSA indexer pooled keys `[capacity, idx_dim]`.
/// Eliminates `O(L)` `Tensor::cat` reallocations every `kpool` tokens and supports
/// zero-copy speculative checkpoints matching `PreallocatedKvCache`.
pub(super) struct PreallocatedPooledK {
    data: Tensor, // [capacity, idx_dim] F16 contiguous
    len: usize,
    capacity: usize,
    idx_dim: usize,
    state_owner: Arc<std::sync::atomic::AtomicUsize>,
}

impl PreallocatedPooledK {
    fn new_owner() -> Arc<std::sync::atomic::AtomicUsize> {
        Arc::new(std::sync::atomic::AtomicUsize::new(0))
    }

    fn next_capacity(current: usize, required: usize) -> Result<usize> {
        let mut cap = current.max(POOLED_K_MIN_CAPACITY);
        while cap < required {
            cap = cap
                .checked_mul(2)
                .context("QSA pooled indexer key capacity overflow")?;
        }
        Ok(cap)
    }

    fn allocate_f16_storage(capacity: usize, idx_dim: usize, device: &Device) -> Result<Tensor> {
        #[cfg(target_os = "macos")]
        if let Device::Metal(metal) = device {
            let elements = capacity
                .checked_mul(idx_dim)
                .context("QSA pooled indexer key element count overflow")?;
            let byte_len = elements
                .checked_mul(DType::F16.size_in_bytes())
                .context("QSA pooled indexer key byte size overflow")?;
            if byte_len > 0 {
                let buffer = metal.new_private_buffer(elements, DType::F16, "qsa-pooled-k")?;
                let mut blit = metal.blit_command_encoder()?;
                blit.set_label("qsa-pooled-k-zero");
                blit.fill_buffer(&buffer, (0, buffer.length()), 0);
                let storage =
                    candle_core::MetalStorage::new(buffer, metal.clone(), elements, DType::F16);
                return Ok(Tensor::from((
                    candle_core::Storage::Metal(storage),
                    candle_core::Shape::from((capacity, idx_dim)),
                )));
            }
        }
        Tensor::zeros((capacity, idx_dim), DType::F16, device).map_err(Into::into)
    }

    #[cfg(any(target_os = "macos", feature = "cuda"))]
    fn empty_f16(initial_pools: usize, idx_dim: usize, device: &Device) -> Result<Self> {
        let capacity = Self::next_capacity(0, initial_pools.max(1))?;
        let data = Self::allocate_f16_storage(capacity, idx_dim, device)?;
        Ok(Self {
            data,
            len: 0,
            capacity,
            idx_dim,
            state_owner: Self::new_owner(),
        })
    }

    #[cfg(any(target_os = "macos", feature = "cuda"))]
    fn commit_one(&mut self) {
        self.len += 1;
        self.record_in_place_write(self.len);
    }

    pub(super) fn from_initial_f16(rows: &Tensor) -> Result<Self> {
        let rows_f16 = if rows.dtype() == DType::F16 {
            rows.contiguous()?
        } else {
            rows.to_dtype(DType::F16)?.contiguous()?
        };
        let (len, idx_dim) = rows_f16.dims2()?;
        anyhow::ensure!(len > 0, "cannot initialize empty QSA pooled key cache");
        let capacity = Self::next_capacity(0, len)?;
        let data = Self::allocate_f16_storage(capacity, idx_dim, rows_f16.device())?;
        data.slice_set(&rows_f16, 0, 0)?;
        Ok(Self {
            data,
            len,
            capacity,
            idx_dim,
            state_owner: Self::new_owner(),
        })
    }

    fn is_unique_owner(&self) -> bool {
        Arc::strong_count(&self.state_owner) <= 1
    }

    fn must_detach_for_write(&self, write_start: usize) -> bool {
        if Arc::strong_count(&self.state_owner) <= 1 {
            self.state_owner
                .store(0, std::sync::atomic::Ordering::Release);
            false
        } else {
            write_start < self.state_owner.load(std::sync::atomic::Ordering::Acquire)
        }
    }

    #[cfg(target_os = "macos")]
    fn would_detach_for_write(&self, write_start: usize) -> bool {
        Arc::strong_count(&self.state_owner) > 1
            && write_start < self.state_owner.load(std::sync::atomic::Ordering::Acquire)
    }

    fn record_in_place_write(&self, write_end: usize) {
        if Arc::strong_count(&self.state_owner) > 1 {
            self.state_owner
                .fetch_max(write_end, std::sync::atomic::Ordering::AcqRel);
        }
    }

    fn share_checkpoint(&self) -> Self {
        if Arc::strong_count(&self.state_owner) <= 1 {
            self.state_owner
                .store(self.len, std::sync::atomic::Ordering::Release);
        } else {
            self.state_owner
                .fetch_max(self.len, std::sync::atomic::Ordering::AcqRel);
        }
        Self {
            data: self.data.clone(),
            len: self.len,
            capacity: self.capacity,
            idx_dim: self.idx_dim,
            state_owner: Arc::clone(&self.state_owner),
        }
    }

    fn reset_protected_end_if_only(&self, max_holders: usize, protected_end: usize) {
        if Arc::strong_count(&self.state_owner) <= max_holders {
            self.state_owner
                .store(protected_end, std::sync::atomic::Ordering::Release);
        }
    }

    fn reset_unique_owner(&mut self) {
        if self.is_unique_owner() {
            self.state_owner
                .store(0, std::sync::atomic::Ordering::Release);
        }
    }

    fn fork(&self) -> Result<Self> {
        let active = self.active_f16()?;
        let data = copy_persistent_tensor(&active)?;
        Ok(Self {
            data,
            len: self.len,
            capacity: self.len,
            idx_dim: self.idx_dim,
            state_owner: Self::new_owner(),
        })
    }

    fn reserve(&mut self, incoming: usize) -> Result<bool> {
        if incoming == 0 {
            return Ok(false);
        }
        let required = self.len.saturating_add(incoming);
        if !self.must_detach_for_write(self.len) && required <= self.capacity {
            return Ok(false);
        }
        let capacity = if required <= self.capacity {
            self.capacity
        } else {
            Self::next_capacity(self.capacity, required)?
        };
        let next_data = Self::allocate_f16_storage(capacity, self.idx_dim, self.data.device())?;
        if self.len > 0 {
            let active = self.active_f16()?.contiguous()?;
            next_data.slice_set(&active, 0, 0)?;
        }
        self.data = next_data;
        self.capacity = capacity;
        self.state_owner = Self::new_owner();
        Ok(true)
    }

    fn append(&mut self, rows: &Tensor) -> Result<()> {
        let rows_f16 = if rows.dtype() == DType::F16 {
            rows.contiguous()?
        } else {
            rows.to_dtype(DType::F16)?.contiguous()?
        };
        let (n_add, idx_dim) = rows_f16.dims2()?;
        anyhow::ensure!(
            idx_dim == self.idx_dim,
            "QSA pooled indexer key dim {idx_dim} != expected {}",
            self.idx_dim
        );
        if n_add == 0 {
            return Ok(());
        }
        if !self.must_detach_for_write(self.len) && self.len.saturating_add(n_add) <= self.capacity
        {
            self.data.slice_set(&rows_f16, 0, self.len)?;
            self.len += n_add;
            self.record_in_place_write(self.len);
            return Ok(());
        }
        let required = self.len.saturating_add(n_add);
        let capacity = if required <= self.capacity {
            self.capacity
        } else {
            Self::next_capacity(self.capacity, required)?
        };
        let next_data = Self::allocate_f16_storage(capacity, self.idx_dim, self.data.device())?;
        if self.len > 0 {
            let active = self.active_f16()?.contiguous()?;
            next_data.slice_set(&active, 0, 0)?;
        }
        next_data.slice_set(&rows_f16, 0, self.len)?;
        self.data = next_data;
        self.len = required;
        self.capacity = capacity;
        self.state_owner = Self::new_owner();
        Ok(())
    }

    fn truncate(&mut self, new_len: usize) {
        debug_assert!(new_len <= self.len);
        self.len = new_len;
    }

    pub(super) fn active_f16(&self) -> Result<Tensor> {
        self.data.narrow(0, 0, self.len).map_err(Into::into)
    }

    #[cfg(target_os = "macos")]
    fn backing_f16(&self) -> &Tensor {
        &self.data
    }

    fn len(&self) -> usize {
        self.len
    }

    fn bytes(&self) -> usize {
        self.len
            .saturating_mul(self.idx_dim)
            .saturating_mul(DType::F16.size_in_bytes())
    }
}

/// Copy-on-write append-only `Vec<[u32; 3]>` so `checkpoint()` is O(1) on every decode step.
struct SharedIdxPos {
    shared: Arc<std::sync::Mutex<Vec<[u32; 3]>>>,
    len: usize,
}

impl SharedIdxPos {
    fn from_slice(positions: &[[u32; 3]]) -> Self {
        Self {
            shared: Arc::new(std::sync::Mutex::new(positions.to_vec())),
            len: positions.len(),
        }
    }

    fn from_vec(vec: Vec<[u32; 3]>) -> Self {
        let len = vec.len();
        Self {
            shared: Arc::new(std::sync::Mutex::new(vec)),
            len,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn get(&self, index: usize) -> Option<[u32; 3]> {
        if index >= self.len {
            return None;
        }
        self.shared.lock().unwrap().get(index).copied()
    }

    #[inline]
    fn at(&self, index: usize) -> [u32; 3] {
        assert!(index < self.len, "SharedIdxPos index out of bounds");
        self.shared.lock().unwrap()[index]
    }

    fn extend_from_slice(&mut self, positions: &[[u32; 3]]) {
        if positions.is_empty() {
            return;
        }
        if Arc::strong_count(&self.shared) == 1 {
            let mut vec = self.shared.lock().unwrap();
            vec.truncate(self.len);
            vec.extend_from_slice(positions);
            self.len = vec.len();
            return;
        }
        let mut guard = self.shared.lock().unwrap();
        if guard.len() == self.len {
            guard.extend_from_slice(positions);
            self.len = guard.len();
        } else {
            let mut forked = Vec::with_capacity(self.len + positions.len());
            forked.extend_from_slice(&guard[..self.len]);
            forked.extend_from_slice(positions);
            drop(guard);
            self.len = forked.len();
            self.shared = Arc::new(std::sync::Mutex::new(forked));
        }
    }

    fn truncate(&mut self, retained: usize) {
        if retained < self.len {
            self.len = retained;
            if Arc::strong_count(&self.shared) == 1 {
                self.shared.lock().unwrap().truncate(retained);
            }
        }
    }

    #[inline]
    fn checkpoint(&self) -> Self {
        Self {
            shared: Arc::clone(&self.shared),
            len: self.len,
        }
    }

    fn fork(&self) -> Self {
        let slice = {
            let guard = self.shared.lock().unwrap();
            guard[..self.len].to_vec()
        };
        Self {
            len: slice.len(),
            shared: Arc::new(std::sync::Mutex::new(slice)),
        }
    }
}

impl std::iter::FromIterator<[u32; 3]> for SharedIdxPos {
    fn from_iter<I: IntoIterator<Item = [u32; 3]>>(iter: I) -> Self {
        Self::from_vec(iter.into_iter().collect())
    }
}

#[derive(Debug)]
struct QsaTailBufOwner {
    /// Earliest `kv.len` with a live incomplete `idx_tail_k` view into `idx_tail_buf` (`usize::MAX` if none).
    min_pin: std::sync::atomic::AtomicUsize,
    /// Highest `kv.len` written into `idx_tail_buf` (`0` if unshared/unused).
    written_end: std::sync::atomic::AtomicUsize,
}

impl QsaTailBufOwner {
    fn new() -> Self {
        Self {
            min_pin: std::sync::atomic::AtomicUsize::new(usize::MAX),
            written_end: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}

pub(super) struct QsaLayerCache {
    kv: PreallocatedKvCache,
    /// Per-layer indexer key pooling compression ratio (`0` when no indexer).
    kpool: usize,
    /// Incomplete tail of raw indexer keys (before norm & RoPE): `[len % kpool, idx_dim]` F16.
    idx_tail_k: Option<Tensor>,
    /// Pre-normed, pre-rotated pooled keys: `[len / kpool, idx_dim]` F16 (preallocated COW buffer).
    idx_pooled_k: Option<PreallocatedPooledK>,
    /// Preallocated `[kpool, idx_dim]` F16 backing storage for single-token decode tail updates.
    idx_tail_buf: Option<Tensor>,
    /// Shared COW ownership metadata for `idx_tail_buf` (`min_pin` and `written_end`).
    idx_tail_owner: Arc<QsaTailBufOwner>,
    /// Per-token 3-axis M-RoPE positions for every cached key `0..len`.
    idx_pos: SharedIdxPos,
    /// Bounded speculative rollback backup for `idx_tail_k`.
    idx_rollback: Option<QsaIdxRollback>,
}

impl QsaLayerCache {
    pub(super) fn checkpoint(&self) -> Self {
        use std::sync::atomic::Ordering;
        let tail_pin = if self.idx_tail_k.is_some() {
            self.kv.len
        } else {
            usize::MAX
        };
        if Arc::strong_count(&self.idx_tail_owner) <= 1 {
            self.idx_tail_owner
                .min_pin
                .store(tail_pin, Ordering::Release);
            self.idx_tail_owner
                .written_end
                .store(self.kv.len, Ordering::Release);
        } else {
            self.idx_tail_owner
                .min_pin
                .fetch_min(tail_pin, Ordering::AcqRel);
            self.idx_tail_owner
                .written_end
                .fetch_max(self.kv.len, Ordering::AcqRel);
        }
        Self {
            kv: self.kv.share_checkpoint(),
            kpool: self.kpool,
            idx_tail_k: self.idx_tail_k.clone(),
            idx_pooled_k: self
                .idx_pooled_k
                .as_ref()
                .map(PreallocatedPooledK::share_checkpoint),
            idx_tail_buf: self.idx_tail_buf.clone(),
            idx_tail_owner: Arc::clone(&self.idx_tail_owner),
            idx_pos: self.idx_pos.checkpoint(),
            idx_rollback: None,
        }
    }

    #[cfg_attr(
        not(any(target_os = "macos", feature = "cuda", test)),
        allow(dead_code)
    )]
    fn prepare_idx_tail_buf_for_append(&mut self, prev_len: usize, kpool: usize) -> bool {
        use std::sync::atomic::Ordering;
        let next_end = prev_len.saturating_add(1);
        if Arc::strong_count(&self.idx_tail_owner) <= 1 {
            self.idx_tail_owner
                .min_pin
                .store(usize::MAX, Ordering::Release);
            self.idx_tail_owner
                .written_end
                .store(next_end, Ordering::Release);
            return false;
        }
        let pin = self.idx_tail_owner.min_pin.load(Ordering::Acquire);
        if pin != usize::MAX && (prev_len < pin || prev_len / kpool != pin / kpool) {
            self.idx_tail_buf = None;
            let owner = Arc::new(QsaTailBufOwner::new());
            owner.written_end.store(next_end, Ordering::Release);
            self.idx_tail_owner = owner;
            return true;
        }
        let mut high = self.idx_tail_owner.written_end.load(Ordering::Acquire);
        loop {
            if high > prev_len {
                self.idx_tail_buf = None;
                let owner = Arc::new(QsaTailBufOwner::new());
                owner.written_end.store(next_end, Ordering::Release);
                self.idx_tail_owner = owner;
                return true;
            }
            match self.idx_tail_owner.written_end.compare_exchange_weak(
                high,
                next_end,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return false,
                Err(observed) => high = observed,
            }
        }
    }

    pub(super) fn fork(&self) -> Result<Self> {
        let (k, v) = self.kv.active_f16()?;
        let allocation_lanes = k.dim(0)?;
        let kv = PreallocatedKvCache {
            k: copy_persistent_tensor(&k)?,
            v: copy_persistent_tensor(&v)?,
            start: 0,
            len: self.kv.len,
            capacity: self.kv.len,
            allocation_lanes,
            state_owner: PreallocatedKvCache::new_owner(),
        };
        let idx_tail_k = self
            .idx_tail_k
            .as_ref()
            .map(copy_persistent_tensor)
            .transpose()?;
        let idx_pooled_k = self
            .idx_pooled_k
            .as_ref()
            .map(PreallocatedPooledK::fork)
            .transpose()?;
        Ok(Self {
            kv,
            kpool: self.kpool,
            idx_tail_k,
            idx_pooled_k,
            idx_tail_buf: None,
            idx_tail_owner: Arc::new(QsaTailBufOwner::new()),
            idx_pos: self.idx_pos.fork(),
            idx_rollback: None,
        })
    }

    pub(super) fn discard_newest(&mut self, count: usize) -> Result<()> {
        let rb = self.idx_rollback.take();
        if count == 0 {
            return Ok(());
        }
        self.idx_tail_buf = None;
        self.idx_tail_owner = Arc::new(QsaTailBufOwner::new());
        anyhow::ensure!(
            count < self.kv.len,
            "cannot discard all {} QSA KV tokens",
            self.kv.len
        );
        self.kv.len -= count;
        let retained = self.kv.len;
        let kpool = self.kpool;
        if let Some(kept_pools) = retained.checked_div(kpool) {
            if let Some(pooled) = self.idx_pooled_k.as_mut() {
                if kept_pools == 0 {
                    self.idx_pooled_k = None;
                } else {
                    pooled.truncate(kept_pools);
                }
            }
            let rem = retained % kpool;
            if rem == 0 {
                self.idx_tail_k = None;
            } else if let Some(rb) = rb {
                let pass_len = rb.pass_raw_k.dim(0)?;
                let keep = pass_len
                    .checked_sub(count)
                    .context("QSA indexer rollback count exceeds pass length")?;
                let kept_new = if keep > 0 {
                    Some(rb.pass_raw_k.narrow(0, 0, keep)?)
                } else {
                    None
                };
                let combined = match (rb.prev_tail, kept_new) {
                    (Some(a), Some(b)) => Tensor::cat(&[&a, &b], 0)?,
                    (Some(a), None) => a,
                    (None, Some(b)) => b,
                    (None, None) => anyhow::bail!("QSA indexer rollback lost incomplete tail"),
                };
                let clen = combined.dim(0)?;
                anyhow::ensure!(
                    clen >= rem,
                    "QSA indexer rollback tail length {clen} < remainder {rem}"
                );
                self.idx_tail_k = Some(copy_persistent_tensor(&combined.narrow(
                    0,
                    clen - rem,
                    rem,
                )?)?);
            } else {
                let tail = self
                    .idx_tail_k
                    .as_mut()
                    .context("QSA indexer rollback missing tail without speculative snapshot")?;
                let tlen = tail.dim(0)?;
                anyhow::ensure!(
                    tlen >= rem,
                    "QSA indexer rollback without snapshot has tail length {tlen} < remainder {rem}"
                );
                *tail = tail.narrow(0, 0, rem)?;
            }
        }
        if self.idx_pos.len() > retained {
            self.idx_pos.truncate(retained);
        }
        Ok(())
    }

    pub(super) fn bytes(&self) -> usize {
        let kv_bytes = self
            .kv
            .active_f16()
            .map(|(k, v)| {
                k.elem_count() * k.dtype().size_in_bytes()
                    + v.elem_count() * v.dtype().size_in_bytes()
            })
            .unwrap_or(0);
        let tail_bytes = self
            .idx_tail_k
            .as_ref()
            .map_or(0, |t| t.elem_count() * t.dtype().size_in_bytes());
        let pooled_bytes = self
            .idx_pooled_k
            .as_ref()
            .map_or(0, PreallocatedPooledK::bytes);
        kv_bytes + tail_bytes + pooled_bytes + self.idx_pos.len() * std::mem::size_of::<[u32; 3]>()
    }

    pub(super) fn allocation_tokens(&self) -> usize {
        self.kv.capacity
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[allow(dead_code)]
    pub(super) fn len(&self) -> usize {
        self.kv.len
    }

    pub(super) fn is_unique_owner(&self) -> bool {
        self.kv.is_unique_owner()
            && self
                .idx_pooled_k
                .as_ref()
                .is_none_or(PreallocatedPooledK::is_unique_owner)
    }

    pub(super) fn kv_end(&self) -> usize {
        self.kv.start.saturating_add(self.kv.len)
    }

    #[cfg(test)]
    pub(super) fn kv_k_id(&self) -> candle_core::TensorId {
        self.kv.k.id()
    }

    pub(super) fn reset_protected_end_if_only(&self, max_holders: usize, protected_end: usize) {
        self.kv
            .reset_protected_end_if_only(max_holders, protected_end);
        if self.kpool > 0
            && let Some(pooled) = &self.idx_pooled_k
        {
            pooled.reset_protected_end_if_only(max_holders, protected_end / self.kpool);
        }
        if Arc::strong_count(&self.idx_tail_owner) <= max_holders {
            self.idx_tail_owner
                .written_end
                .store(protected_end, std::sync::atomic::Ordering::Release);
        }
    }

    /// Clear copy-on-write high-water mark when this cache is the unique owner,
    /// so subsequent speculative checkpoints do not trigger spurious KV detach copies.
    pub(super) fn reset_unique_owner(&mut self) {
        if self.kv.is_unique_owner() {
            self.kv
                .state_owner
                .store(0, std::sync::atomic::Ordering::Release);
        }
        if let Some(pooled) = self.idx_pooled_k.as_mut() {
            pooled.reset_unique_owner();
        }
        if Arc::strong_count(&self.idx_tail_owner) <= 1 {
            self.idx_tail_owner
                .min_pin
                .store(usize::MAX, std::sync::atomic::Ordering::Release);
            self.idx_tail_owner
                .written_end
                .store(0, std::sync::atomic::Ordering::Release);
        }
    }

    pub(crate) fn export_disk_tensors(&self) -> Result<QsaExportedTensors> {
        let kv = self.kv.active_f16()?;
        let idx_pooled_k = self
            .idx_pooled_k
            .as_ref()
            .map(PreallocatedPooledK::active_f16)
            .transpose()?;
        Ok(QsaExportedTensors {
            kpool: self.kpool,
            kv,
            idx_pooled_k,
            idx_tail_k: self.idx_tail_k.clone(),
        })
    }

    pub(crate) fn import_disk_tensors(
        kpool: usize,
        k: Tensor,
        v: Tensor,
        idx_pooled_k: Option<Tensor>,
        idx_tail_k: Option<Tensor>,
        mrope_positions: Option<&MropePositionIds>,
    ) -> Result<Self> {
        let kv = PreallocatedKvCache::from_f16(k, v)?;
        let len = kv.len;
        let idx_pooled_k = match idx_pooled_k {
            Some(t) if t.elem_count() > 0 => Some(PreallocatedPooledK::from_initial_f16(&t)?),
            _ => None,
        };
        let idx_tail_k = match idx_tail_k {
            Some(t) if t.elem_count() > 0 => Some(copy_persistent_tensor(&t)?),
            _ => None,
        };
        if let Some(expected_pools) = len.checked_div(kpool) {
            let actual_pools = idx_pooled_k.as_ref().map_or(0, PreallocatedPooledK::len);
            anyhow::ensure!(
                actual_pools == expected_pools,
                "QSA disk restore pooled key count {actual_pools} != expected {expected_pools}"
            );
            let expected_rem = len % kpool;
            let actual_rem = idx_tail_k
                .as_ref()
                .map(|t| t.dim(0))
                .transpose()?
                .unwrap_or(0);
            anyhow::ensure!(
                actual_rem == expected_rem,
                "QSA disk restore tail length {actual_rem} != expected {expected_rem}"
            );
        }
        let idx_pos = if let Some(mrope) = mrope_positions {
            anyhow::ensure!(
                mrope.len() >= len,
                "QSA disk restore M-RoPE schedule length {} < len {len}",
                mrope.len()
            );
            let [t, h, w] = mrope.axes();
            (0..len).map(|p| [t[p], h[p], w[p]]).collect()
        } else {
            (0..len)
                .map(|p| {
                    let pos = u32::try_from(p).context("QSA disk restore position exceeds u32")?;
                    Ok([pos, pos, pos])
                })
                .collect::<Result<Vec<_>>>()?
        };
        Ok(Self {
            kv,
            kpool,
            idx_tail_k,
            idx_pooled_k,
            idx_tail_buf: None,
            idx_tail_owner: Arc::new(QsaTailBufOwner::new()),
            idx_pos: SharedIdxPos::from_vec(idx_pos),
            idx_rollback: None,
        })
    }
}

pub(crate) struct QsaExportedTensors {
    pub(crate) kpool: usize,
    pub(crate) kv: (Tensor, Tensor),
    pub(crate) idx_pooled_k: Option<Tensor>,
    pub(crate) idx_tail_k: Option<Tensor>,
}

pub(crate) enum Qwen4ExportedLayer {
    DeltaNet(Option<(Tensor, Tensor)>),
    Qsa(Option<QsaExportedTensors>),
}

pub(crate) type Qwen4ExportedPle = Vec<Option<(Option<Tensor>, usize)>>;
pub(crate) type Qwen4ExportedStageTensors = (usize, Vec<Qwen4ExportedLayer>, Qwen4ExportedPle);

enum QsaQkvProj {
    Grouped(Qwen4Linear),
    Separate {
        q: Qwen4Linear,
        k: Qwen4Linear,
        v: Qwen4Linear,
    },
}

pub(super) struct QsaAttentionBlock {
    qkv_proj: QsaQkvProj,
    o_proj: Qwen4Linear, // [hidden, num_heads * head_dim]
    q_norm: Tensor,      // [head_dim] F32
    k_norm: Tensor,      // [head_dim] F32
    indexer: Option<QsaIndexer>,
    pub(super) rope: ImRopeConfig,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    eps: f64,
}

fn portable_gqa_sdpa(
    q: &Tensor, // [1, num_heads, q_len, head_dim]
    k: &Tensor, // [1, num_kv_heads, kv_len, head_dim]
    v: &Tensor, // [1, num_kv_heads, kv_len, head_dim]
    causal: bool,
    scale: f32,
) -> Result<Tensor> {
    let (b, q_heads, q_len, head_dim) = q.dims4()?;
    let (_, kv_heads, kv_len, _) = k.dims4()?;
    let n_rep = q_heads / kv_heads;
    let q_f32 = q.to_dtype(DType::F32)?;
    let k_f32 = k.to_dtype(DType::F32)?;
    let v_f32 = v.to_dtype(DType::F32)?;
    let k_exp = if n_rep > 1 {
        k_f32
            .unsqueeze(2)?
            .expand((b, kv_heads, n_rep, kv_len, head_dim))?
            .reshape((b, q_heads, kv_len, head_dim))?
            .contiguous()?
    } else {
        k_f32.contiguous()?
    };
    let v_exp = if n_rep > 1 {
        v_f32
            .unsqueeze(2)?
            .expand((b, kv_heads, n_rep, kv_len, head_dim))?
            .reshape((b, q_heads, kv_len, head_dim))?
            .contiguous()?
    } else {
        v_f32.contiguous()?
    };
    let mut scores = (q_f32.matmul(&k_exp.transpose(2, 3)?)? * (scale as f64))?;
    if causal && q_len > 1 {
        let offset = kv_len - q_len;
        let mask: Vec<f32> = (0..q_len)
            .flat_map(|qi| {
                let limit = offset + qi;
                (0..kv_len).map(move |ki| if ki <= limit { 0.0 } else { f32::NEG_INFINITY })
            })
            .collect();
        let mask = Tensor::from_vec(mask, (1, 1, q_len, kv_len), q.device())?;
        scores = scores.broadcast_add(&mask)?;
    }
    let probs = candle_nn::ops::softmax_last_dim(&scores)?;
    probs.matmul(&v_exp).map_err(Into::into)
}

impl QsaAttentionBlock {
    pub(super) fn load(
        tensors: &mut HashMap<String, Arc<QTensor>>,
        layer_idx: usize,
        md: &GgufMetadata,
        q4: &Qwen4ExpMetadata,
        compress_ratio: usize,
        rope: ImRopeConfig,
        device: &Device,
    ) -> Result<Self> {
        let q_qt = tensors
            .remove(&format!("blk.{layer_idx}.attn_q.weight"))
            .with_context(|| format!("missing blk.{layer_idx}.attn_q.weight"))?;
        let k_qt = tensors
            .remove(&format!("blk.{layer_idx}.attn_k.weight"))
            .with_context(|| format!("missing blk.{layer_idx}.attn_k.weight"))?;
        let v_qt = tensors
            .remove(&format!("blk.{layer_idx}.attn_v.weight"))
            .with_context(|| format!("missing blk.{layer_idx}.attn_v.weight"))?;
        #[cfg(target_os = "macos")]
        let grouped_qkv = Qwen4Linear::try_grouped(
            &[Arc::clone(&q_qt), Arc::clone(&k_qt), Arc::clone(&v_qt)],
            device,
        )?;
        #[cfg(not(target_os = "macos"))]
        let grouped_qkv: Option<Qwen4Linear> = None;
        let qkv_proj = match grouped_qkv {
            Some(grouped) => QsaQkvProj::Grouped(grouped),
            None => QsaQkvProj::Separate {
                q: Qwen4Linear::from_qtensor(q_qt, device)?,
                k: Qwen4Linear::from_qtensor(k_qt, device)?,
                v: Qwen4Linear::from_qtensor(v_qt, device)?,
            },
        };
        let o_proj = load_qmatmul(
            tensors,
            &format!("blk.{layer_idx}.attn_output.weight"),
            device,
        )?;
        let q_norm = load_f32_tensor(
            tensors,
            &format!("blk.{layer_idx}.attn_q_norm.weight"),
            device,
        )?
        .reshape((md.head_dim,))?;
        let k_norm = load_f32_tensor(
            tensors,
            &format!("blk.{layer_idx}.attn_k_norm.weight"),
            device,
        )?
        .reshape((md.head_dim,))?;

        let idx_q_name = format!("blk.{layer_idx}.indexer.q_proj.weight");
        let indexer = if compress_ratio > 0 && tensors.contains_key(&idx_q_name) {
            Some(QsaIndexer {
                q_proj: load_qmatmul(tensors, &idx_q_name, device)?,
                k_proj: load_qmatmul(
                    tensors,
                    &format!("blk.{layer_idx}.indexer.k_proj.weight"),
                    device,
                )?,
                q_norm: load_f32_tensor(
                    tensors,
                    &format!("blk.{layer_idx}.indexer.q_norm.weight"),
                    device,
                )?
                .reshape((md.indexer_head_dim,))?,
                k_norm: load_f32_tensor(
                    tensors,
                    &format!("blk.{layer_idx}.indexer.k_norm.weight"),
                    device,
                )?
                .reshape((md.indexer_head_dim,))?,
                n_heads: md.indexer_head_count,
                head_dim: md.indexer_head_dim,
                top_k: md.indexer_top_k,
                compress_ratio,
            })
        } else {
            None
        };

        let _ = q4;
        Ok(Self {
            qkv_proj,
            o_proj,
            q_norm,
            k_norm,
            indexer,
            rope,
            num_heads: md.num_attention_heads,
            num_kv_heads: md.num_kv_heads,
            head_dim: md.head_dim,
            eps: md.rms_norm_eps,
        })
    }

    #[allow(dead_code)]
    pub(super) fn compress_ratio(&self) -> usize {
        self.indexer.as_ref().map_or(0, |idx| idx.compress_ratio)
    }

    #[allow(clippy::type_complexity)]
    fn project_qkv_and_indexer(
        &self,
        cur: &Tensor,
        project_idx_k: bool,
        project_idx_q: bool,
    ) -> Result<(Tensor, Tensor, Tensor, Option<Tensor>, Option<Tensor>)> {
        let (seq_len, hidden) = cur.dims2()?;
        let device = cur.device();
        let _ = (seq_len, hidden, device);
        let q_out_dim = self.num_heads * 2 * self.head_dim;
        let kv_out_dim = self.num_kv_heads * self.head_dim;

        #[cfg(target_os = "macos")]
        if device.is_metal()
            && (1..=16).contains(&seq_len)
            && hidden.is_multiple_of(32)
            && let QsaQkvProj::Grouped(proj) = &self.qkv_proj
            && let Some((qkv_w, qkv_out, qkv_in)) = proj.metal_q8_0_weights()
            && qkv_in == hidden
            && qkv_out == q_out_dim + 2 * kv_out_dim
        {
            let ik_w = if project_idx_k {
                self.indexer
                    .as_ref()
                    .and_then(|idx| idx.k_proj.metal_bf16())
            } else {
                None
            };
            let iq_w = if project_idx_q {
                self.indexer
                    .as_ref()
                    .and_then(|idx| idx.q_proj.metal_bf16())
            } else {
                None
            };
            let need_ik = project_idx_k && self.indexer.is_some();
            let need_iq = project_idx_q && self.indexer.is_some();
            if (!need_ik || ik_w.is_some()) && (!need_iq || iq_w.is_some()) {
                return super::qwen4_metal::qsa_proj_fused(
                    qkv_w, ik_w, iq_w, cur, q_out_dim, kv_out_dim, hidden,
                )
                .map_err(Into::into);
            }
        }
        #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
        let mut pre_idx_q_f32: Option<Tensor> = None;
        let (q_flat, k_flat, v_flat, mut pre_idx_k_f32) = match &self.qkv_proj {
            QsaQkvProj::Grouped(proj) => {
                // A prompt chunk projects straight into the three column groups.
                #[cfg(target_os = "macos")]
                let planes = proj.forward_split(cur, &[q_out_dim, kv_out_dim, kv_out_dim])?;
                #[cfg(not(target_os = "macos"))]
                let planes: Option<Vec<Tensor>> = None;
                if let Some(mut planes) = planes
                    && planes.len() == 3
                    && let (Some(v), Some(k), Some(q)) = (planes.pop(), planes.pop(), planes.pop())
                {
                    (q, k, v, None)
                } else {
                    let qkv = proj.forward(cur)?;
                    #[cfg(target_os = "macos")]
                    if device.is_metal() {
                        let (q, k, v) = super::qwen4_metal::split_3_cols(
                            &qkv, q_out_dim, kv_out_dim, kv_out_dim,
                        )?;
                        (q, k, v, None)
                    } else {
                        let q = qkv.narrow(1, 0, q_out_dim)?.contiguous()?;
                        let k = qkv.narrow(1, q_out_dim, kv_out_dim)?.contiguous()?;
                        let v = qkv
                            .narrow(1, q_out_dim + kv_out_dim, kv_out_dim)?
                            .contiguous()?;
                        (q, k, v, None)
                    }
                    #[cfg(not(target_os = "macos"))]
                    {
                        let q = qkv.narrow(1, 0, q_out_dim)?.contiguous()?;
                        let k = qkv.narrow(1, q_out_dim, kv_out_dim)?.contiguous()?;
                        let v = qkv
                            .narrow(1, q_out_dim + kv_out_dim, kv_out_dim)?
                            .contiguous()?;
                        (q, k, v, None)
                    }
                }
            }
            QsaQkvProj::Separate { q, k, v } => {
                #[cfg(feature = "cuda")]
                if device.is_cuda()
                    && cur.dtype() == DType::F32
                    && seq_len <= super::qwen4_cuda::MATVEC_MAX_ROWS
                    && let (Some(qw), Some(kw), Some(vw)) =
                        (q.cuda_quant(), k.cuda_quant(), v.cuda_quant())
                {
                    let ikw = if project_idx_k {
                        self.indexer
                            .as_ref()
                            .and_then(|idx| idx.k_proj.cuda_quant())
                            .map(Arc::as_ref)
                    } else {
                        None
                    };
                    let iqw = if project_idx_q {
                        self.indexer
                            .as_ref()
                            .and_then(|idx| idx.q_proj.cuda_quant())
                            .map(Arc::as_ref)
                    } else {
                        None
                    };
                    let (qf, kf, vf, ik_opt, iq_opt) =
                        super::qwen4_cuda::qmatvec5_dp4a(cur, qw, kw, Some(vw), ikw, iqw)?;
                    pre_idx_q_f32 = iq_opt;
                    (qf, kf, vf.expect("vw was Some"), ik_opt)
                } else {
                    (q.forward(cur)?, k.forward(cur)?, v.forward(cur)?, None)
                }
                #[cfg(not(feature = "cuda"))]
                {
                    (q.forward(cur)?, k.forward(cur)?, v.forward(cur)?, None)
                }
            }
        };

        if let Some(idx) = &self.indexer {
            if project_idx_k && pre_idx_k_f32.is_none() {
                pre_idx_k_f32 = Some(idx.k_proj.forward(cur)?);
            }
            if project_idx_q && pre_idx_q_f32.is_none() {
                pre_idx_q_f32 = Some(idx.q_proj.forward(cur)?);
            }
        }
        Ok((q_flat, k_flat, v_flat, pre_idx_k_f32, pre_idx_q_f32))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_hc(
        &self,
        cur: &Tensor,
        cache: &mut Option<QsaLayerCache>,
        axis_positions: &[[u32; 3]],
        cached_rope: Option<(&Tensor, &Tensor)>,
        pool_rope: Option<(&Tensor, &Tensor)>,
        keep_speculative_snapshots: bool,
        #[cfg(target_os = "macos")] hc_target: Option<HcCombineTarget<'_>>,
    ) -> Result<BlockOrHcOut> {
        let seq_len = cur.dim(0)?;
        let prev_len = cache.as_ref().map_or(0, |c| c.kv.len);
        let total_len = prev_len + seq_len;
        let needs_sparse = self.indexer.as_ref().is_some_and(|idx| {
            let n_top_pools = idx.top_k / idx.compress_ratio;
            let max_visible_pools = total_len / idx.compress_ratio;
            max_visible_pools > n_top_pools
        });
        let all_sparse = needs_sparse
            && self.indexer.as_ref().is_some_and(|idx| {
                let kpool = idx.compress_ratio;
                let n_top_pools = idx.top_k / kpool;
                prev_len > n_top_pools * kpool + kpool - 2
            });
        let (q_flat, k_flat, v_flat, pre_idx_k_f32, pre_idx_q_f32) =
            self.project_qkv_and_indexer(cur, true, all_sparse)?;
        super::profiling::mark_region(cur.device(), "q4.qsa.proj");
        let gated = self.attend_and_gate_lane(
            cur,
            &q_flat,
            &k_flat,
            &v_flat,
            pre_idx_k_f32,
            pre_idx_q_f32,
            cache,
            axis_positions,
            cached_rope,
            pool_rope,
            keep_speculative_snapshots,
        )?;
        super::profiling::mark_region(cur.device(), "q4.qsa.attn");
        #[cfg(target_os = "macos")]
        if let Some(target) = hc_target
            && let Some((new_res, psq)) = self.o_proj.try_forward_hc_combine(&gated, target)?
        {
            super::profiling::mark_region(cur.device(), "q4.qsa.out");
            return Ok(BlockOrHcOut::Combined(new_res, psq));
        }
        let out = self.o_proj.forward(&gated)?;
        super::profiling::mark_region(cur.device(), "q4.qsa.out");
        Ok(BlockOrHcOut::Dense(out))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_batch_hc(
        &self,
        cur: &Tensor,
        lane_rows: &[usize],
        lane_caches: &mut [&mut Option<QsaLayerCache>],
        lane_positions: &[&[[u32; 3]]],
        all_rope: (&Tensor, &Tensor),
        keep_speculative_snapshots: bool,
        #[cfg(target_os = "macos")] hc_target: Option<HcCombineTarget<'_>>,
    ) -> Result<BlockOrHcOut> {
        anyhow::ensure!(
            lane_rows.len() == lane_caches.len() && lane_rows.len() == lane_positions.len(),
            "QSA batch lane count mismatch"
        );
        let any_needs_sparse = self.indexer.as_ref().is_some_and(|idx| {
            let n_top_pools = idx.top_k / idx.compress_ratio;
            lane_rows
                .iter()
                .zip(lane_caches.iter())
                .any(|(&rows, cache)| {
                    let total_len = cache.as_ref().map_or(0, |c| c.kv.len) + rows;
                    total_len / idx.compress_ratio > n_top_pools
                })
        });
        let (q_flat, k_flat, v_flat, idx_k_all, idx_q_all) =
            self.project_qkv_and_indexer(cur, true, any_needs_sparse)?;
        #[cfg(target_os = "macos")]
        if cur.device().is_metal()
            && !keep_speculative_snapshots
            && !any_needs_sparse
            && lane_rows.iter().all(|&r| r == 1)
            && self.supports_metal_dense_decode_step(&q_flat, &k_flat, &v_flat)
        {
            let gated_all = self.metal_dense_decode_step_batch(
                &q_flat,
                &k_flat,
                &v_flat,
                idx_k_all.as_ref(),
                lane_caches,
                lane_positions,
                all_rope,
            )?;
            #[cfg(target_os = "macos")]
            if let Some(target) = hc_target
                && let Some((new_res, psq)) =
                    self.o_proj.try_forward_hc_combine(&gated_all, target)?
            {
                return Ok(BlockOrHcOut::Combined(new_res, psq));
            }
            return Ok(BlockOrHcOut::Dense(self.o_proj.forward(&gated_all)?));
        }
        let mut lane_gated = Vec::with_capacity(lane_rows.len());
        let mut offset = 0usize;
        for ((&rows, cache), &positions) in lane_rows
            .iter()
            .zip(lane_caches.iter_mut())
            .zip(lane_positions.iter())
        {
            let cur_l = cur.narrow(0, offset, rows)?.contiguous()?;
            let q_l = q_flat.narrow(0, offset, rows)?.contiguous()?;
            let k_l = k_flat.narrow(0, offset, rows)?.contiguous()?;
            let v_l = v_flat.narrow(0, offset, rows)?.contiguous()?;
            let idx_k_l = idx_k_all
                .as_ref()
                .map(|t| t.narrow(0, offset, rows)?.contiguous())
                .transpose()?;
            let idx_q_l = idx_q_all
                .as_ref()
                .map(|t| t.narrow(0, offset, rows)?.contiguous())
                .transpose()?;
            let cos_l = all_rope.0.narrow(0, offset, rows)?.contiguous()?;
            let sin_l = all_rope.1.narrow(0, offset, rows)?.contiguous()?;
            lane_gated.push(self.attend_and_gate_lane(
                &cur_l,
                &q_l,
                &k_l,
                &v_l,
                idx_k_l,
                idx_q_l,
                cache,
                positions,
                Some((&cos_l, &sin_l)),
                None,
                keep_speculative_snapshots,
            )?);
            offset += rows;
        }
        let gated_all = Tensor::cat(&lane_gated, 0)?;
        #[cfg(target_os = "macos")]
        if let Some(target) = hc_target
            && let Some((new_res, psq)) = self.o_proj.try_forward_hc_combine(&gated_all, target)?
        {
            return Ok(BlockOrHcOut::Combined(new_res, psq));
        }
        Ok(BlockOrHcOut::Dense(self.o_proj.forward(&gated_all)?))
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_and_gate_lane(
        &self,
        cur: &Tensor,
        q_flat: &Tensor,
        k_flat: &Tensor,
        v_flat: &Tensor,
        pre_idx_k_f32: Option<Tensor>,
        mut pre_idx_q_f32: Option<Tensor>,
        cache: &mut Option<QsaLayerCache>,
        axis_positions: &[[u32; 3]],
        cached_rope: Option<(&Tensor, &Tensor)>,
        pool_rope: Option<(&Tensor, &Tensor)>,
        keep_speculative_snapshots: bool,
    ) -> Result<Tensor> {
        let (seq_len, _hidden) = cur.dims2()?;
        let device = cur.device();
        let _ = pool_rope;

        let prev_len = cache.as_ref().map_or(0, |c| c.kv.len);
        let total_len = prev_len + seq_len;
        let needs_sparse = self.indexer.as_ref().is_some_and(|idx| {
            let n_top_pools = idx.top_k / idx.compress_ratio;
            let max_visible_pools = total_len / idx.compress_ratio;
            max_visible_pools > n_top_pools
        });
        #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
        let all_sparse = needs_sparse
            && self.indexer.as_ref().is_some_and(|idx| {
                let kpool = idx.compress_ratio;
                let n_top_pools = idx.top_k / kpool;
                prev_len > n_top_pools * kpool + kpool - 2
            });

        let owned_rope;
        let (cos, sin) = match cached_rope {
            Some(pair) => pair,
            None => {
                owned_rope = self.rope.cos_sin_for_axes(axis_positions, device)?;
                (&owned_rope.0, &owned_rope.1)
            }
        };

        #[cfg(target_os = "macos")]
        if device.is_metal()
            && seq_len == 1
            && !keep_speculative_snapshots
            && !needs_sparse
            && self.supports_metal_dense_decode_step(q_flat, k_flat, v_flat)
        {
            let idx_k_owned = match &self.indexer {
                Some(idx) => Some(match pre_idx_k_f32 {
                    Some(t) => t,
                    None => idx.k_proj.forward(cur)?,
                }),
                None => None,
            };
            let mut one_cache = [cache];
            return self.metal_dense_decode_step_batch(
                q_flat,
                k_flat,
                v_flat,
                idx_k_owned.as_ref(),
                &mut one_cache,
                &[axis_positions],
                (cos, sin),
            );
        }

        let mut pre_q_idx: Option<Tensor> = None;
        #[cfg(feature = "cuda")]
        let can_fuse_prep_1 = device.is_cuda()
            && seq_len == 1
            && !keep_speculative_snapshots
            && q_flat.dtype() == DType::F32
            && k_flat.dtype() == DType::F32
            && v_flat.dtype() == DType::F32
            && self.indexer.as_ref().is_none_or(|idx| idx.head_dim <= 256);
        #[cfg(not(feature = "cuda"))]
        let can_fuse_prep_1 = false;

        let (q, gate, layer_cache) = if can_fuse_prep_1 {
            #[cfg(feature = "cuda")]
            {
                if cache.is_none() {
                    let kv = PreallocatedKvCache::empty_f16(
                        self.num_kv_heads,
                        self.head_dim,
                        1,
                        device,
                    )?;
                    *cache = Some(QsaLayerCache {
                        kv,
                        kpool: self.indexer.as_ref().map_or(0, |idx| idx.compress_ratio),
                        idx_tail_k: None,
                        idx_pooled_k: None,
                        idx_tail_buf: None,
                        idx_tail_owner: Arc::new(QsaTailBufOwner::new()),
                        idx_pos: SharedIdxPos::from_slice(&[]),
                        idx_rollback: None,
                    });
                }
                let layer_cache = cache.as_mut().unwrap();
                let (kv_k_buf, kv_v_buf, kv_write_pos) = layer_cache.kv.reserve(1)?;
                layer_cache.idx_pos.extend_from_slice(axis_positions);

                let q_out = if let Some(idx) = &self.indexer {
                    let new_raw_f32 = match pre_idx_k_f32 {
                        Some(t) => t,
                        None => idx.k_proj.forward(cur)?,
                    };
                    let iq_raw_opt = if all_sparse {
                        Some(match pre_idx_q_f32.take() {
                            Some(t) => t,
                            None => idx.q_proj.forward(cur)?,
                        })
                    } else {
                        None
                    };

                    let kpool = idx.compress_ratio;
                    let old_pools = prev_len / kpool;
                    layer_cache.idx_rollback = None;
                    layer_cache.prepare_idx_tail_buf_for_append(prev_len, kpool);
                    let rem_in = prev_len % kpool;
                    let rem_after = (rem_in + 1) % kpool;
                    let n_add = usize::from(rem_in + 1 == kpool);
                    let new_pools = old_pools + n_add;

                    if layer_cache.idx_tail_buf.is_none() {
                        let buf = match layer_cache.idx_tail_k.as_ref() {
                            Some(prev_tail) if rem_in > 0 && rem_in < kpool => {
                                let pad = Tensor::zeros(
                                    (kpool - rem_in, idx.head_dim),
                                    DType::F16,
                                    device,
                                )?;
                                Tensor::cat(&[prev_tail, &pad], 0)?
                            }
                            _ => Tensor::zeros((kpool, idx.head_dim), DType::F16, device)?,
                        };
                        layer_cache.idx_tail_buf = Some(buf);
                    }
                    if n_add > 0 {
                        match layer_cache.idx_pooled_k.as_mut() {
                            Some(pooled) => {
                                pooled.reserve(1)?;
                            }
                            None => {
                                let init_cap = (layer_cache.kv.capacity / kpool + 4).max(new_pools);
                                layer_cache.idx_pooled_k = Some(PreallocatedPooledK::empty_f16(
                                    init_cap,
                                    idx.head_dim,
                                    device,
                                )?);
                            }
                        }
                    }
                    let owned_pool_rope;
                    let (p_cos, p_sin) = if n_add > 0 {
                        match pool_rope {
                            Some(pair) => pair,
                            None => {
                                let first_pos = layer_cache.idx_pos.at(old_pools * kpool);
                                owned_pool_rope =
                                    self.rope.cos_sin_for_axes(&[first_pos], device)?;
                                (&owned_pool_rope.0, &owned_pool_rope.1)
                            }
                        }
                    } else {
                        (cos, sin)
                    };
                    let tail_buf = layer_cache.idx_tail_buf.as_ref().unwrap();
                    let pooled_buf = layer_cache
                        .idx_pooled_k
                        .as_ref()
                        .map_or(tail_buf, |p| &p.data);
                    let (q_out, q_idx_normed) = super::qwen4_cuda::qsa_prep_1(
                        &q_flat,
                        self.num_heads,
                        2 * self.head_dim,
                        &self.q_norm,
                        &k_flat,
                        &v_flat,
                        &self.k_norm,
                        &kv_k_buf,
                        &kv_v_buf,
                        kv_write_pos,
                        cos,
                        sin,
                        self.eps as f32,
                        Some(super::qwen4_cuda::QsaIdxPrep {
                            k_raw: &new_raw_f32,
                            tail_buf,
                            pooled_buf,
                            k_norm: &idx.k_norm,
                            pool_cos: p_cos,
                            pool_sin: p_sin,
                            rem_in,
                            kpool,
                            old_pools,
                            q_raw_and_norm: iq_raw_opt
                                .as_ref()
                                .map(|qr| (qr, &idx.q_norm, idx.n_heads)),
                        }),
                    )?;
                    pre_q_idx = q_idx_normed;
                    if n_add > 0 {
                        layer_cache.idx_pooled_k.as_mut().unwrap().commit_one();
                    }
                    layer_cache.idx_tail_k = (rem_after > 0)
                        .then(|| tail_buf.narrow(0, 0, rem_after))
                        .transpose()?;
                    q_out
                } else {
                    let (q_out, _) = super::qwen4_cuda::qsa_prep_1(
                        &q_flat,
                        self.num_heads,
                        2 * self.head_dim,
                        &self.q_norm,
                        &k_flat,
                        &v_flat,
                        &self.k_norm,
                        &kv_k_buf,
                        &kv_v_buf,
                        kv_write_pos,
                        cos,
                        sin,
                        self.eps as f32,
                        None,
                    )?;
                    q_out
                };
                layer_cache.kv.commit(1)?;
                (q_out, None, layer_cache)
            }
            #[cfg(not(feature = "cuda"))]
            {
                unreachable!()
            }
        } else {
            let k_raw = k_flat.reshape((seq_len, self.num_kv_heads, self.head_dim))?;
            let v_raw = v_flat.reshape((seq_len, self.num_kv_heads, self.head_dim))?;

            // On CUDA one kernel per projection norms, rotates and lays out the
            // heads, and the gate is read from the query projection at the end.
            #[cfg(feature = "cuda")]
            let fused_qk =
                if device.is_cuda() && q_flat.dtype() == DType::F32 && k_flat.dtype() == DType::F32
                {
                    Some((
                        super::qwen4_cuda::norm_rope(
                            &q_flat,
                            self.num_heads,
                            2 * self.head_dim,
                            self.head_dim,
                            &self.q_norm,
                            cos,
                            sin,
                            self.eps as f32,
                        )?,
                        super::qwen4_cuda::norm_rope(
                            &k_flat,
                            self.num_kv_heads,
                            self.head_dim,
                            self.head_dim,
                            &self.k_norm,
                            cos,
                            sin,
                            self.eps as f32,
                        )?,
                    ))
                } else {
                    None
                };
            #[cfg(not(feature = "cuda"))]
            let fused_qk: Option<(Tensor, Tensor)> = None;
            let (q, k, gate) = match fused_qk {
                Some((q, k)) => (q, k, None),
                None => {
                    // Q projection outputs interleaved [q | gate] per head.
                    let (q_raw, gate) = {
                        #[cfg(target_os = "macos")]
                        if device.is_metal() {
                            super::qwen4_metal::qsa_split_q_gate(
                                q_flat,
                                seq_len,
                                self.num_heads,
                                self.head_dim,
                            )?
                        } else {
                            let q_full =
                                q_flat.reshape((seq_len, self.num_heads, 2, self.head_dim))?;
                            let q_raw = q_full.narrow(2, 0, 1)?.squeeze(2)?.contiguous()?;
                            let gate = q_full
                                .narrow(2, 1, 1)?
                                .squeeze(2)?
                                .contiguous()?
                                .reshape((seq_len, self.num_heads * self.head_dim))?;
                            (q_raw, gate)
                        }
                        #[cfg(not(target_os = "macos"))]
                        {
                            let q_full =
                                q_flat.reshape((seq_len, self.num_heads, 2, self.head_dim))?;
                            let q_raw = q_full.narrow(2, 0, 1)?.squeeze(2)?.contiguous()?;
                            let gate = q_full
                                .narrow(2, 1, 1)?
                                .squeeze(2)?
                                .contiguous()?
                                .reshape((seq_len, self.num_heads * self.head_dim))?;
                            (q_raw, gate)
                        }
                    };

                    let (q, k) = {
                        #[cfg(target_os = "macos")]
                        if device.is_metal() && self.head_dim <= 256 {
                            let q = super::qwen4_metal::rmsnorm_partial_rope_transpose(
                                &q_raw,
                                &self.q_norm,
                                cos,
                                sin,
                                self.eps as f32,
                            )?;
                            let k = super::qwen4_metal::rmsnorm_partial_rope_transpose(
                                &k_raw,
                                &self.k_norm,
                                cos,
                                sin,
                                self.eps as f32,
                            )?;
                            (q, k)
                        } else {
                            let q = rms_norm_f32(&q_raw, &self.q_norm, self.eps)?
                                .transpose(0, 1)?
                                .unsqueeze(0)?;
                            let k = rms_norm_f32(&k_raw, &self.k_norm, self.eps)?
                                .transpose(0, 1)?
                                .unsqueeze(0)?;
                            (
                                self.rope.apply_cached(&q, cos, sin)?,
                                self.rope.apply_cached(&k, cos, sin)?,
                            )
                        }
                        #[cfg(not(target_os = "macos"))]
                        {
                            let q = rms_norm_f32(&q_raw, &self.q_norm, self.eps)?
                                .transpose(0, 1)?
                                .unsqueeze(0)?;
                            let k = rms_norm_f32(&k_raw, &self.k_norm, self.eps)?
                                .transpose(0, 1)?
                                .unsqueeze(0)?;
                            (
                                self.rope.apply_cached(&q, cos, sin)?,
                                self.rope.apply_cached(&k, cos, sin)?,
                            )
                        }
                    };
                    (q, k, Some(gate))
                }
            };
            let v = v_raw.transpose(0, 1)?.unsqueeze(0)?; // [1, KV_H, T, D]

            let idx_k_raw_f32 = if let Some(idx) = &self.indexer {
                Some(match pre_idx_k_f32 {
                    Some(t) => t,
                    None => idx.k_proj.forward(cur)?,
                })
            } else {
                None
            };

            let layer_cache = match cache {
                Some(c) => {
                    c.kv.append(&k, &v)?;
                    c.idx_pos.extend_from_slice(axis_positions);
                    c
                }
                None => {
                    let kv = PreallocatedKvCache::from_initial_kv(&k, &v)?;
                    *cache = Some(QsaLayerCache {
                        kv,
                        kpool: self.indexer.as_ref().map_or(0, |idx| idx.compress_ratio),
                        idx_tail_k: None,
                        idx_pooled_k: None,
                        idx_tail_buf: None,
                        idx_tail_owner: Arc::new(QsaTailBufOwner::new()),
                        idx_pos: SharedIdxPos::from_slice(axis_positions),
                        idx_rollback: None,
                    });
                    cache.as_mut().unwrap()
                }
            };

            if let Some(idx) = &self.indexer
                && let Some(new_raw_f32) = idx_k_raw_f32
            {
                let kpool = idx.compress_ratio;
                let old_pools = prev_len / kpool;
                layer_cache.idx_tail_buf = None;
                layer_cache.idx_tail_owner = Arc::new(QsaTailBufOwner::new());
                let new_raw = new_raw_f32.to_dtype(DType::F16)?;
                let prev_tail = layer_cache.idx_tail_k.take();
                if keep_speculative_snapshots {
                    layer_cache.idx_rollback = Some(QsaIdxRollback {
                        prev_tail: prev_tail.clone(),
                        pass_raw_k: new_raw.clone(),
                    });
                } else {
                    layer_cache.idx_rollback = None;
                }
                let combined = match prev_tail {
                    Some(tail) => Tensor::cat(&[&tail, &new_raw], 0)?,
                    None => new_raw,
                };
                let combined_len = combined.dim(0)?;
                let n_add = combined_len / kpool;
                let rem = combined_len % kpool;
                if n_add > 0 {
                    let new_pools = old_pools + n_add;
                    let block_rows = combined
                        .narrow(0, 0, n_add * kpool)?
                        .to_dtype(DType::F32)?
                        .reshape((n_add, kpool, idx.head_dim))?;
                    let mean_k = block_rows.mean(1)?; // [n_add, idx_dim]
                    let normed_k = rms_norm_f32(&mean_k, &idx.k_norm, self.eps)?; // [n_add, idx_dim]
                    let pool_first_pos: Vec<[u32; 3]> = (old_pools..new_pools)
                        .map(|p| layer_cache.idx_pos.at(p * kpool))
                        .collect();
                    let rotated = self
                        .rope
                        .apply(
                            &normed_k.reshape((1, 1, n_add, idx.head_dim))?,
                            &pool_first_pos,
                        )?
                        .reshape((n_add, idx.head_dim))?
                        .to_dtype(DType::F16)?;
                    match layer_cache.idx_pooled_k.as_mut() {
                        Some(pooled) => pooled.append(&rotated)?,
                        None => {
                            layer_cache.idx_pooled_k =
                                Some(PreallocatedPooledK::from_initial_f16(&rotated)?);
                        }
                    }
                }
                layer_cache.idx_tail_k = if rem > 0 {
                    Some(copy_persistent_tensor(&combined.narrow(
                        0,
                        n_add * kpool,
                        rem,
                    )?)?)
                } else {
                    None
                };
            }
            (q, gate, layer_cache)
        };

        let (k_all, v_all) = layer_cache.kv.active_f16()?;
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        super::profiling::mark_region(device, "q4.qsa.prep");

        let attn_out = if !needs_sparse {
            #[cfg(feature = "cuda")]
            let cuda_dense = if device.is_cuda()
                && seq_len <= super::qwen4_cuda::MATVEC_MAX_ROWS
                && q.dtype() == DType::F32
                && layer_cache.kv.k.is_contiguous()
                && layer_cache.kv.v.is_contiguous()
                && layer_cache.kv.k.dtype() == DType::F16
                && layer_cache.kv.v.dtype() == DType::F16
                && self.num_kv_heads > 0
                && self.num_heads.is_multiple_of(self.num_kv_heads)
                && (self.num_heads / self.num_kv_heads).is_multiple_of(4)
                && self.head_dim <= 256
            {
                Some(super::qwen4_cuda::qsa_dense_few(
                    &q,
                    &layer_cache.kv.k,
                    &layer_cache.kv.v,
                    layer_cache.kv.start,
                    prev_len,
                    scale,
                )?)
            } else {
                None
            };
            #[cfg(not(feature = "cuda"))]
            let cuda_dense: Option<Tensor> = None;
            if let Some(out) = cuda_dense {
                out
            } else if seq_len == 1
                && let Some(out) = super::try_cuda_decode_sdpa(&q, &k_all, &v_all, scale)?
            {
                out
            } else if let Some(out) =
                try_fused_f16_sdpa_native(&q, &k_all, &v_all, seq_len > 1, scale)?
            {
                // The Metal output gate reads F16 as it is.
                if device.is_metal() {
                    out
                } else {
                    out.to_dtype(DType::F32)?
                }
            } else {
                portable_gqa_sdpa(&q, &k_all, &v_all, seq_len > 1, scale)?
            }
        } else {
            let idx = self.indexer.as_ref().unwrap();
            let kpool = idx.compress_ratio;
            let n_top_pools = idx.top_k / kpool;
            let pooled_k = layer_cache
                .idx_pooled_k
                .as_ref()
                .context("QSA sparse path missing pooled indexer keys")?;
            let n_pools = pooled_k.len();

            // Partition into leading dense queries (`(rank + 1) / kpool <= n_top_pools`)
            // and trailing sparse queries. For a 4096-token prompt this runs all 2051
            // dense tokens in ONE fused causal FlashAttention pass.
            let max_dense_rank = n_top_pools * kpool + kpool - 2; // largest rank with (rank+1)/kpool <= n_top_pools
            let dense_end = if prev_len > max_dense_rank {
                0
            } else {
                (max_dense_rank - prev_len + 1).min(seq_len)
            };

            let dense_out = if dense_end > 0 {
                let q_dense = q.narrow(2, 0, dense_end)?;
                let k_dense = k_all.narrow(2, 0, prev_len + dense_end)?;
                let v_dense = v_all.narrow(2, 0, prev_len + dense_end)?;
                let out = if let Some(o) =
                    try_fused_f16_sdpa_native(&q_dense, &k_dense, &v_dense, dense_end > 1, scale)?
                {
                    o.to_dtype(DType::F32)?
                } else {
                    portable_gqa_sdpa(&q_dense, &k_dense, &v_dense, dense_end > 1, scale)?
                };
                Some(out)
            } else {
                None
            };

            let n_sparse = seq_len - dense_end;
            let sparse_out = if n_sparse > 0 {
                let cur_sparse = if dense_end == 0 {
                    cur.clone()
                } else {
                    cur.narrow(0, dense_end, n_sparse)?.contiguous()?
                };
                let cos_sparse = if dense_end == 0 {
                    cos.clone()
                } else {
                    cos.narrow(0, dense_end, n_sparse)?
                };
                let sin_sparse = if dense_end == 0 {
                    sin.clone()
                } else {
                    sin.narrow(0, dense_end, n_sparse)?
                };

                // Compute rotated indexer queries ONLY for sparse rows: [n_idx_heads, n_sparse, idx_dim]
                let q_idx = if let Some(qi) = pre_q_idx.take() {
                    qi
                } else {
                    let q_idx_flat = if dense_end == 0
                        && let Some(iqf) = pre_idx_q_f32.take()
                    {
                        iqf
                    } else {
                        idx.q_proj.forward(&cur_sparse)?
                    };
                    #[cfg(feature = "cuda")]
                    let fused_q_idx = if device.is_cuda() && q_idx_flat.dtype() == DType::F32 {
                        Some(
                            super::qwen4_cuda::norm_rope(
                                &q_idx_flat,
                                idx.n_heads,
                                idx.head_dim,
                                idx.head_dim,
                                &idx.q_norm,
                                &cos_sparse,
                                &sin_sparse,
                                self.eps as f32,
                            )?
                            .squeeze(0)?,
                        )
                    } else {
                        None
                    };
                    #[cfg(not(feature = "cuda"))]
                    let fused_q_idx: Option<Tensor> = None;
                    match fused_q_idx {
                        Some(q_idx) => q_idx,
                        None => {
                            let q_idx_raw =
                                q_idx_flat.reshape((n_sparse, idx.n_heads, idx.head_dim))?;
                            #[cfg(target_os = "macos")]
                            if device.is_metal()
                                && idx.head_dim <= 256
                                && self.rope.rope_dims <= idx.head_dim
                            {
                                super::qwen4_metal::rmsnorm_partial_rope_transpose(
                                    &q_idx_raw,
                                    &idx.q_norm,
                                    &cos_sparse,
                                    &sin_sparse,
                                    self.eps as f32,
                                )?
                                .squeeze(0)?
                            } else {
                                let q_idx = rms_norm_f32(&q_idx_raw, &idx.q_norm, self.eps)?
                                    .transpose(0, 1)?
                                    .unsqueeze(0)?;
                                self.rope
                                    .apply_cached(&q_idx, &cos_sparse, &sin_sparse)?
                                    .squeeze(0)?
                            }
                            #[cfg(not(target_os = "macos"))]
                            {
                                let q_idx = rms_norm_f32(&q_idx_raw, &idx.q_norm, self.eps)?
                                    .transpose(0, 1)?
                                    .unsqueeze(0)?;
                                self.rope
                                    .apply_cached(&q_idx, &cos_sparse, &sin_sparse)?
                                    .squeeze(0)?
                            }
                        }
                    }
                };

                let inv_sqrt_d = 1.0f32 / (idx.head_dim as f32).sqrt();
                let first_rank = prev_len + dense_end;
                let q_sparse = if dense_end == 0 {
                    q.clone()
                } else {
                    q.narrow(2, dense_end, n_sparse)?
                };

                // Fast zero-sync GPU path on Metal: score directly over preallocated
                // row-major F16 pooled keys -> 4-pass GPU radix Top-K -> sparse F16 SDPA.
                #[cfg(target_os = "macos")]
                let metal_sparse = if device.is_metal()
                    && layer_cache.kv.k.is_contiguous()
                    && layer_cache.kv.v.is_contiguous()
                    && let Some(pool_ids_dev) = super::qwen4_metal::try_qsa_indexer_topk_f16(
                        &q_idx,
                        pooled_k.backing_f16(),
                        n_pools,
                        n_top_pools,
                        first_rank,
                        kpool,
                        inv_sqrt_d,
                    )? {
                    super::profiling::mark_region(device, "q4.qsa.idx_topk");
                    let out = super::qwen4_metal::try_sparse_qsa_sdpa_f16(
                        &q_sparse,
                        &layer_cache.kv.k,
                        &layer_cache.kv.v,
                        &pool_ids_dev,
                        layer_cache.kv.start,
                        first_rank,
                        kpool,
                        scale,
                    )?;
                    super::profiling::mark_region(device, "q4.qsa.sparse_sdpa");
                    out
                } else {
                    None
                };
                #[cfg(not(target_os = "macos"))]
                let metal_sparse: Option<Tensor> = None;

                if let Some(out) = metal_sparse {
                    Some(out)
                } else {
                    let pooled_active = pooled_k.active_f16()?;
                    // A few queries (decode, verification) score their pools in one launch on CUDA.
                    #[cfg(feature = "cuda")]
                    let fused_scores = if device.is_cuda()
                        && n_sparse <= super::qwen4_cuda::MATVEC_MAX_ROWS
                        && pooled_active.dtype() == DType::F16
                        && q_idx.dtype() == DType::F32
                    {
                        Some(super::qwen4_cuda::qsa_scores(
                            &q_idx,
                            &pooled_active,
                            inv_sqrt_d,
                        )?)
                    } else {
                        None
                    };
                    #[cfg(not(feature = "cuda"))]
                    let fused_scores: Option<Tensor> = None;
                    let pool_scores = match fused_scores {
                        Some(scores) => scores,
                        None => {
                            let q_flat = q_idx.reshape((idx.n_heads * n_sparse, idx.head_dim))?;
                            let pooled_t = pooled_active
                                .to_dtype(DType::F32)?
                                .transpose(0, 1)?
                                .contiguous()?;
                            let head_dots = q_flat.matmul(&pooled_t)?.reshape((
                                idx.n_heads,
                                n_sparse,
                                n_pools,
                            ))?;
                            (head_dots.relu()?.sum(0)? * (inv_sqrt_d as f64))?
                        }
                    };

                    // CUDA selects the pools and attends on the device: no host
                    // copy, so a decode step past the dense budget still records
                    // as a graph, and a prompt's sparse queries run in two launches.
                    #[cfg(feature = "cuda")]
                    let cuda_sparse = if device.is_cuda()
                        && layer_cache.kv.k.is_contiguous()
                        && layer_cache.kv.v.is_contiguous()
                        && layer_cache.kv.k.dtype() == DType::F16
                        && layer_cache.kv.v.dtype() == DType::F16
                        && pool_scores.dtype() == DType::F32
                        && q.dtype() == DType::F32
                        && super::qwen4_cuda::supports_qsa_sparse(
                            self.num_heads,
                            self.num_kv_heads,
                            self.head_dim,
                            idx.top_k,
                            kpool,
                        ) {
                        Some(super::qwen4_cuda::qsa_sparse(
                            &q_sparse,
                            &pool_scores,
                            &layer_cache.kv.k,
                            &layer_cache.kv.v,
                            layer_cache.kv.start,
                            first_rank,
                            kpool,
                            n_top_pools,
                            scale,
                        )?)
                    } else {
                        None
                    };
                    #[cfg(not(feature = "cuda"))]
                    let cuda_sparse: Option<Tensor> = None;

                    if let Some(out) = cuda_sparse {
                        Some(out)
                    } else {
                        let scores_host = pool_scores.flatten_all()?.to_vec1::<f32>()?;

                        let mut top_pool_ids = vec![0u32; n_sparse * n_top_pools];
                        let select_slice = |out_slice: &mut [u32], q_offset: usize| {
                            let mut pool_order: Vec<(usize, f32)> = Vec::with_capacity(n_pools);
                            let rows = out_slice.len() / n_top_pools;
                            for local_q in 0..rows {
                                let qi = q_offset + local_q;
                                let rank = first_rank + qi;
                                let nv = (rank + 1) / kpool;
                                let row = &scores_host[qi * n_pools..qi * n_pools + nv];
                                pool_order.clear();
                                pool_order.extend(row.iter().copied().enumerate());
                                let nth = n_top_pools - 1;
                                pool_order.select_nth_unstable_by(nth, |a, b| {
                                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                                });
                                let dst = &mut out_slice
                                    [local_q * n_top_pools..(local_q + 1) * n_top_pools];
                                for (dst_slot, &(pool_idx, _)) in
                                    dst.iter_mut().zip(&pool_order[..n_top_pools])
                                {
                                    *dst_slot = pool_idx as u32;
                                }
                            }
                        };
                        if n_sparse >= 32 {
                            let threads = std::thread::available_parallelism()
                                .map_or(4, usize::from)
                                .clamp(1, 16)
                                .min(n_sparse / 8);
                            let chunk_q = n_sparse.div_ceil(threads);
                            std::thread::scope(|scope| {
                                for (ci, out_chunk) in
                                    top_pool_ids.chunks_mut(chunk_q * n_top_pools).enumerate()
                                {
                                    let q_off = ci * chunk_q;
                                    scope.spawn(move || select_slice(out_chunk, q_off));
                                }
                            });
                        } else {
                            select_slice(&mut top_pool_ids, 0);
                        }

                        let mut per_query_outs = Vec::with_capacity(n_sparse);
                        let mut selected_ranks: Vec<u32> = Vec::with_capacity(idx.top_k + kpool);
                        let kv_start = layer_cache.kv.start as u32;
                        let kv_backing_contiguous =
                            layer_cache.kv.k.is_contiguous() && layer_cache.kv.v.is_contiguous();
                        let mut kv_contig: Option<(Tensor, Tensor)> = None;

                        for sq in 0..n_sparse {
                            let rank = first_rank + sq;
                            let nv = (rank + 1) / kpool;
                            let q_i = q_sparse.narrow(2, sq, 1)?;
                            selected_ranks.clear();
                            for &pool_idx in &top_pool_ids[sq * n_top_pools..(sq + 1) * n_top_pools]
                            {
                                let base = pool_idx * kpool as u32;
                                for offset in 0..kpool as u32 {
                                    selected_ranks.push(base + offset);
                                }
                            }
                            for tail_rank in (nv * kpool)..=rank {
                                selected_ranks.push(tail_rank as u32);
                            }
                            selected_ranks.sort_unstable();

                            let (k_src, v_src) = if kv_backing_contiguous {
                                if kv_start > 0 {
                                    for slot in &mut selected_ranks {
                                        *slot += kv_start;
                                    }
                                }
                                (&layer_cache.kv.k, &layer_cache.kv.v)
                            } else {
                                let pair = match &kv_contig {
                                    Some(pair) => pair,
                                    None => {
                                        kv_contig.insert((k_all.contiguous()?, v_all.contiguous()?))
                                    }
                                };
                                (&pair.0, &pair.1)
                            };
                            let idx_tensor = Tensor::new(selected_ranks.as_slice(), device)?;
                            let k_sel = k_src.index_select(&idx_tensor, 2)?.contiguous()?;
                            let v_sel = v_src.index_select(&idx_tensor, 2)?.contiguous()?;
                            let out_i = if let Some(out) =
                                try_fused_f16_sdpa_native(&q_i, &k_sel, &v_sel, false, scale)?
                            {
                                out.to_dtype(DType::F32)?
                            } else {
                                portable_gqa_sdpa(&q_i, &k_sel, &v_sel, false, scale)?
                            };
                            per_query_outs.push(out_i);
                        }
                        Some(if per_query_outs.len() == 1 {
                            per_query_outs.pop().unwrap()
                        } else {
                            let refs = per_query_outs.iter().collect::<Vec<_>>();
                            Tensor::cat(&refs, 2)?
                        })
                    }
                }
            } else {
                None
            };

            match (dense_out, sparse_out) {
                (Some(d), Some(s)) => Tensor::cat(&[&d, &s], 2)?,
                (Some(d), None) => d,
                (None, Some(s)) => s,
                (None, None) => unreachable!("QSA seq_len > 0"),
            }
        };

        // Reshape [1, H, T, D] -> [T, H*D], apply sigmoid(gate).
        let Some(gate) = gate else {
            #[cfg(feature = "cuda")]
            {
                return super::qwen4_cuda::attn_gate(
                    &attn_out,
                    q_flat,
                    2 * self.head_dim,
                    self.head_dim,
                )
                .map_err(Into::into);
            }
            #[cfg(not(feature = "cuda"))]
            anyhow::bail!("Qwen4 attention gate is missing");
        };
        // Metal gates straight from the head-major layout in one pass.
        #[cfg(target_os = "macos")]
        if device.is_metal()
            && let Some(gated) = super::qwen4_metal::qsa_gate_out(&attn_out, &gate)?
        {
            return Ok(gated);
        }
        let flat = attn_out
            .squeeze(0)?
            .transpose(0, 1)?
            .contiguous()?
            .reshape((seq_len, self.num_heads * self.head_dim))?;
        let gated = {
            #[cfg(target_os = "macos")]
            if device.is_metal() {
                super::qwen4_metal::mul_sigmoid(&flat, &gate)?
            } else {
                (&flat * &candle_nn::ops::sigmoid(&gate)?)?
            }
            #[cfg(not(target_os = "macos"))]
            {
                (&flat * &candle_nn::ops::sigmoid(&gate)?)?
            }
        };
        Ok(gated)
    }

    #[cfg(target_os = "macos")]
    fn supports_metal_dense_decode_step(
        &self,
        q_flat: &Tensor,
        k_flat: &Tensor,
        v_flat: &Tensor,
    ) -> bool {
        self.head_dim == 256
            && self.num_kv_heads > 0
            && self.num_heads.is_multiple_of(self.num_kv_heads)
            && self.num_heads / self.num_kv_heads == 8
            && q_flat.dtype() == DType::F32
            && k_flat.dtype() == DType::F32
            && v_flat.dtype() == DType::F32
            && self.indexer.as_ref().is_none_or(|idx| idx.head_dim <= 256)
    }

    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    fn metal_dense_decode_step_batch(
        &self,
        q_flat: &Tensor,
        k_flat: &Tensor,
        v_flat: &Tensor,
        idx_k_all: Option<&Tensor>,
        lane_caches: &mut [&mut Option<QsaLayerCache>],
        lane_positions: &[&[[u32; 3]]],
        all_rope: (&Tensor, &Tensor),
    ) -> Result<Tensor> {
        let device = q_flat.device();
        let batch = lane_caches.len();
        struct PreparedQsaLane {
            kv_k: Tensor,
            kv_v: Tensor,
            kv_cap: usize,
            kv_write_pos: usize,
            tail_buf: Option<Tensor>,
            pooled_buf: Option<Tensor>,
            rem_in: usize,
            rem_after: usize,
            old_pools: usize,
            n_add: usize,
            pool_rope_row: Option<usize>,
        }
        let mut prepared = Vec::with_capacity(batch);
        let mut pool_rope_positions: Vec<[u32; 3]> = Vec::new();

        for i in 0..batch {
            let cache = &mut *lane_caches[i];
            if cache.is_none() {
                let kv =
                    PreallocatedKvCache::empty_f16(self.num_kv_heads, self.head_dim, 1, device)?;
                *cache = Some(QsaLayerCache {
                    kv,
                    kpool: self.indexer.as_ref().map_or(0, |idx| idx.compress_ratio),
                    idx_tail_k: None,
                    idx_pooled_k: None,
                    idx_tail_buf: None,
                    idx_tail_owner: Arc::new(QsaTailBufOwner::new()),
                    idx_pos: SharedIdxPos::from_slice(&[]),
                    idx_rollback: None,
                });
            }
            let layer_cache = cache.as_mut().unwrap();
            let prev_len = layer_cache.kv.len;
            let (kv_k, kv_v, kv_write_pos) = layer_cache.kv.reserve(1)?;
            let kv_cap = layer_cache.kv.capacity;
            layer_cache.idx_pos.extend_from_slice(lane_positions[i]);

            let (tail_buf, pooled_buf, rem_in, rem_after, old_pools, n_add, pool_rope_row) =
                if let Some(idx) = &self.indexer {
                    let kpool = idx.compress_ratio;
                    let old_pools = prev_len / kpool;
                    layer_cache.idx_rollback = None;
                    layer_cache.prepare_idx_tail_buf_for_append(prev_len, kpool);
                    let rem_in = prev_len % kpool;
                    let rem_after = (rem_in + 1) % kpool;
                    let n_add = usize::from(rem_in + 1 == kpool);
                    let new_pools = old_pools + n_add;

                    if layer_cache.idx_tail_buf.is_none() {
                        let buf = match layer_cache.idx_tail_k.as_ref() {
                            Some(prev_tail) if rem_in > 0 && rem_in < kpool => {
                                let pad = Tensor::zeros(
                                    (kpool - rem_in, idx.head_dim),
                                    DType::F16,
                                    device,
                                )?;
                                Tensor::cat(&[prev_tail, &pad], 0)?
                            }
                            _ => Tensor::zeros((kpool, idx.head_dim), DType::F16, device)?,
                        };
                        layer_cache.idx_tail_buf = Some(buf);
                    }
                    let mut prow = None;
                    if n_add > 0 {
                        match layer_cache.idx_pooled_k.as_mut() {
                            Some(pooled) => {
                                pooled.reserve(1)?;
                            }
                            None => {
                                let init_cap = (layer_cache.kv.capacity / kpool + 4).max(new_pools);
                                layer_cache.idx_pooled_k = Some(PreallocatedPooledK::empty_f16(
                                    init_cap,
                                    idx.head_dim,
                                    device,
                                )?);
                            }
                        }
                        let first_pos = layer_cache.idx_pos.at(old_pools * kpool);
                        prow = Some(pool_rope_positions.len());
                        pool_rope_positions.push(first_pos);
                    }
                    let tb = layer_cache.idx_tail_buf.as_ref().unwrap().clone();
                    let pb = layer_cache.idx_pooled_k.as_ref().map(|p| p.data.clone());
                    (Some(tb), pb, rem_in, rem_after, old_pools, n_add, prow)
                } else {
                    (None, None, 0, 0, 0, 0, None)
                };

            prepared.push(PreparedQsaLane {
                kv_k,
                kv_v,
                kv_cap,
                kv_write_pos,
                tail_buf,
                pooled_buf,
                rem_in,
                rem_after,
                old_pools,
                n_add,
                pool_rope_row,
            });
        }

        let pool_rope_owned = if !pool_rope_positions.is_empty() {
            Some(self.rope.cos_sin_for_axes(&pool_rope_positions, device)?)
        } else {
            None
        };
        let (idx_dim, kpool, idx_k_norm) = match &self.indexer {
            Some(idx) => (idx.head_dim, idx.compress_ratio, Some(&idx.k_norm)),
            None => (0, 0, None),
        };
        let prep_lanes: Vec<super::qwen4_metal::QsaPrepLane<'_>> = prepared
            .iter()
            .map(|p| super::qwen4_metal::QsaPrepLane {
                kv_k: &p.kv_k,
                kv_v: &p.kv_v,
                kv_cap: p.kv_cap,
                kv_write_pos: p.kv_write_pos,
                tail_buf: p.tail_buf.as_ref(),
                pooled_buf: p.pooled_buf.as_ref(),
                rem_in: p.rem_in,
                old_pools: p.old_pools,
                pool_rope_row: p.pool_rope_row,
            })
            .collect();

        let q_all = super::qwen4_metal::qsa_prep_batch(
            q_flat,
            &self.q_norm,
            k_flat,
            v_flat,
            &self.k_norm,
            all_rope.0,
            all_rope.1,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.eps as f32,
            idx_k_all,
            idx_k_norm,
            idx_dim,
            kpool,
            pool_rope_owned.as_ref().map(|(c, _)| c),
            pool_rope_owned.as_ref().map(|(_, s)| s),
            &prep_lanes,
        )?;

        let mut kv_lanes_owned = Vec::with_capacity(batch);
        for (i, p) in prepared.into_iter().enumerate() {
            let layer_cache = lane_caches[i].as_mut().unwrap();
            layer_cache.kv.commit(1)?;
            if self.indexer.is_some() {
                if p.n_add > 0 {
                    layer_cache.idx_pooled_k.as_mut().unwrap().commit_one();
                }
                let tail_buf = p.tail_buf.as_ref().unwrap();
                layer_cache.idx_tail_k = (p.rem_after > 0)
                    .then(|| tail_buf.narrow(0, 0, p.rem_after))
                    .transpose()?;
            }
            kv_lanes_owned.push((
                layer_cache.kv.k.clone(),
                layer_cache.kv.v.clone(),
                layer_cache.kv.capacity,
                layer_cache.kv.start,
                layer_cache.kv.len,
            ));
        }

        let dense_lanes: Vec<super::qwen4_metal::QsaDenseKvLane<'_>> = kv_lanes_owned
            .iter()
            .map(
                |(k, v, cap, start, len)| super::qwen4_metal::QsaDenseKvLane {
                    kv_k: k,
                    kv_v: v,
                    kv_cap: *cap,
                    kv_start: *start,
                    kv_len: *len,
                },
            )
            .collect();
        let scale = 1.0 / (self.head_dim as f32).sqrt();
        super::qwen4_metal::qsa_dense_decode_gated_batch(
            &q_all,
            q_flat,
            self.num_heads,
            self.num_kv_heads,
            scale,
            &dense_lanes,
        )
        .map_err(Into::into)
    }
}

// ── MoE + Sigmoid-Gated Shared Expert FFN (reused by MTP) ───────────────────

#[cfg(any(target_os = "macos", feature = "cuda"))]
struct IndexedExperts {
    gate_proj: IndexedMoeMatMul,
    up_proj: IndexedMoeMatMul,
    down_proj: IndexedMoeMatMul,
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
impl IndexedExperts {
    const MAX_ROUTE_ROWS: usize = 32768;
    #[cfg(target_os = "macos")]
    const ROUTE_PLAN_MIN_TOKENS: usize = 64;

    fn forward(&self, x: &Tensor, expert_ids: &Tensor, weights: &Tensor) -> Result<Tensor> {
        let (num_tokens, hidden_dim) = x.dims2()?;
        let (_, top_k) = expert_ids.dims2()?;
        // The CUDA grouped kernels sort at most 8192 routes per launch on the device;
        // Metal's compact fallback uses 8192 + batch * 4 bytes of threadgroup memory
        // (max 32 KiB -> batch <= 6144).
        let max_route_rows = if x.device().is_cuda() {
            Self::MAX_ROUTE_ROWS.min(8192)
        } else {
            Self::MAX_ROUTE_ROWS
        };
        let chunk_tokens = if x.device().is_metal() {
            (max_route_rows / top_k.max(1)).clamp(1, 6144)
        } else {
            (max_route_rows / top_k.max(1)).max(1)
        };
        #[cfg(feature = "cuda")]
        struct ClearCudaPromptCachesOnDrop(bool);
        #[cfg(feature = "cuda")]
        impl Drop for ClearCudaPromptCachesOnDrop {
            fn drop(&mut self) {
                if self.0 {
                    super::clear_cuda_moe_prompt_caches();
                }
            }
        }
        let mut outputs = Vec::with_capacity(num_tokens.div_ceil(chunk_tokens));

        for start in (0..num_tokens).step_by(chunk_tokens) {
            #[cfg(feature = "cuda")]
            let _cuda_prompt_cache_guard = ClearCudaPromptCachesOnDrop(x.device().is_cuda());
            let len = (num_tokens - start).min(chunk_tokens);
            let input = x
                .narrow(0, start, len)?
                .to_dtype(DType::F32)?
                .reshape((len, 1, hidden_dim))?;
            let ids = expert_ids.narrow(0, start, len)?;
            #[cfg(target_os = "macos")]
            let sanitized = self.gate_proj.metal_sanitize_ids(&ids)?;
            #[cfg(not(target_os = "macos"))]
            let sanitized: Option<Tensor> = None;
            let ids = sanitized.clone().unwrap_or(ids);
            let route_weights = weights.narrow(0, start, len)?;

            #[cfg(target_os = "macos")]
            let plan = if len >= Self::ROUTE_PLAN_MIN_TOKENS {
                self.gate_proj.metal_route_plan(&ids)?
            } else {
                None
            };
            #[cfg(target_os = "macos")]
            if let Some(plan) = plan.as_ref() {
                super::profiling::mark_region(x.device(), "q4.moe.plan");
                let activated = if self.down_proj.accepts_metal_f16_input(x.device())
                    && let Some(act) = self
                        .gate_proj
                        .forward_gate_up_silu_f16_with_metal_route_plan(
                            &self.up_proj,
                            &input,
                            plan,
                        )? {
                    act
                } else {
                    match self.gate_proj.forward_gate_up_silu_with_metal_route_plan(
                        &self.up_proj,
                        &input,
                        plan,
                    )? {
                        Some(act) => act,
                        None => {
                            let gate =
                                self.gate_proj.forward_with_metal_route_plan(&input, plan)?;
                            let up = self.up_proj.forward_with_metal_route_plan(&input, plan)?;
                            silu_mul(&gate, &up)?
                        }
                    }
                };
                super::profiling::mark_region(x.device(), "q4.moe.gate_up");
                let down = self
                    .down_proj
                    .forward_with_metal_route_plan(&activated, plan)?;
                super::profiling::mark_region(x.device(), "q4.moe.down");
                outputs.push(weighted_route_sum(&down, &route_weights)?);
                super::profiling::mark_region(x.device(), "q4.moe.rsum");
                continue;
            }

            let gate = {
                #[cfg(target_os = "macos")]
                if sanitized.is_some() {
                    self.gate_proj
                        .forward_metal_sanitized(&input, &ids, false)?
                } else {
                    self.gate_proj.forward(&input, &ids)?
                }
                #[cfg(not(target_os = "macos"))]
                self.gate_proj.forward(&input, &ids)?
            };
            let up = {
                #[cfg(target_os = "macos")]
                if sanitized.is_some() {
                    self.up_proj.forward_metal_sanitized(&input, &ids, false)?
                } else {
                    self.up_proj.forward(&input, &ids)?
                }
                #[cfg(not(target_os = "macos"))]
                self.up_proj.forward(&input, &ids)?
            };
            let activated = silu_mul(&gate, &up)?;
            let down = {
                #[cfg(target_os = "macos")]
                if sanitized.is_some() {
                    self.down_proj
                        .forward_metal_sanitized(&activated, &ids, false)?
                } else {
                    self.down_proj.forward(&activated, &ids)?
                }
                #[cfg(not(target_os = "macos"))]
                self.down_proj.forward(&activated, &ids)?
            };
            outputs.push(weighted_route_sum(&down, &route_weights)?);
        }

        let refs = outputs.iter().collect::<Vec<_>>();
        Tensor::cat(&refs, 0).map_err(Into::into)
    }
}

struct SplitExpert {
    gate: QMatMul,
    up: QMatMul,
    down: QMatMul,
}

enum ExpertBank {
    Split(Vec<SplitExpert>),
    #[cfg(any(target_os = "macos", feature = "cuda"))]
    Indexed(Box<IndexedExperts>),
}

enum SharedGateUp {
    Grouped {
        proj: Qwen4Linear,
        intermediate: usize,
    },
    Separate {
        gate: Qwen4Linear,
        up: Qwen4Linear,
    },
}

struct SharedExpert {
    gate_inp_w: Tensor, // [1, hidden] F32 contiguous
    gate_up: SharedGateUp,
    down_proj: Qwen4Linear,
}

impl SharedExpert {
    fn forward_ungated(&self, x: &Tensor) -> Result<Tensor> {
        let activated = match &self.gate_up {
            SharedGateUp::Grouped { proj, intermediate } => {
                #[cfg(target_os = "macos")]
                if x.device().is_metal() {
                    let t = x.dim(0)?;
                    if (1..=8).contains(&t)
                        && let Some((w, _, in_dim)) = proj.metal_q8_0_weights()
                    {
                        super::qwen4_metal::q8_0_swiglu_mv(w, x, *intermediate, in_dim)?
                    } else {
                        let gu = proj.forward(x)?;
                        super::indexed_moe_metal::fused_swiglu(&gu)?
                    }
                } else {
                    let gu = proj.forward(x)?;
                    let g = gu.narrow(1, 0, *intermediate)?.contiguous()?;
                    let u = gu.narrow(1, *intermediate, *intermediate)?.contiguous()?;
                    silu_mul(&g, &u)?
                }
                #[cfg(not(target_os = "macos"))]
                {
                    let gu = proj.forward(x)?;
                    let g = gu.narrow(1, 0, *intermediate)?.contiguous()?;
                    let u = gu.narrow(1, *intermediate, *intermediate)?.contiguous()?;
                    silu_mul(&g, &u)?
                }
            }
            SharedGateUp::Separate { gate, up } => silu_mul(&gate.forward(x)?, &up.forward(x)?)?,
        };
        self.down_proj.forward(&activated)
    }

    fn forward_with_logit(&self, x: &Tensor, gate_logit: &Tensor) -> Result<Tensor> {
        let out = self.forward_ungated(x)?;
        #[cfg(target_os = "macos")]
        if out.device().is_metal() {
            return super::qwen4_metal::scalar_sigmoid_gate(&out, &gate_logit.contiguous()?)
                .map_err(Into::into);
        }
        let scalar_gate = candle_nn::ops::sigmoid(gate_logit)?;
        out.broadcast_mul(&scalar_gate).map_err(Into::into)
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gate_logit = x.matmul(&self.gate_inp_w.t()?)?; // [T, 1]
        self.forward_with_logit(x, &gate_logit)
    }
}

pub(super) struct Qwen4MoeFfn {
    inner: Qwen4MoeFfnKind,
}

enum Qwen4MoeFfnKind {
    Dense {
        gate: Qwen4Linear,
        up: Qwen4Linear,
        down: Qwen4Linear,
    },
    Moe {
        router_w: Tensor, // [num_experts, hidden] F32 contiguous
        experts: ExpertBank,
        shared: Option<SharedExpert>,
        num_experts: usize,
        top_k: usize,
        #[cfg(feature = "cuda")]
        cuda: Option<Qwen4MoeCuda>,
    },
}

/// Packed expert banks the fused CUDA decode kernels read in place.
#[cfg(feature = "cuda")]
struct Qwen4MoeCudaBank {
    gate: Arc<QTensor>,
    up: Arc<QTensor>,
    down: Arc<QTensor>,
    ffn: usize,
}

/// CUDA routing and expert state: routing never leaves the device, and a
/// few rows run the experts, the shared expert and their sum fused.
#[cfg(feature = "cuda")]
struct Qwen4MoeCuda {
    /// `[num_experts (+ 1), hidden]`: the router rows, then the shared
    /// expert's gate row when there is one, contiguous for coalesced matvec.
    router_rows: Tensor,
    experts: Option<Qwen4MoeCudaBank>,
    /// The shared expert's packed gate, up and down projections.
    shared: Option<(Arc<QTensor>, Arc<QTensor>, Arc<QTensor>)>,
}

#[cfg(feature = "cuda")]
impl Qwen4MoeCuda {
    #[allow(clippy::too_many_arguments)]
    fn build(
        router_w: &Tensor,
        experts: &ExpertBank,
        shared: Option<&SharedExpert>,
        num_experts: usize,
        top_k: usize,
        hidden: usize,
        ffn: usize,
        device: &Device,
    ) -> Result<Option<Self>> {
        use super::qwen4_cuda;
        if !device.is_cuda()
            || num_experts > qwen4_cuda::ROUTE_MAX_EXPERTS
            || top_k > qwen4_cuda::ROUTE_MAX_TOP_K
        {
            return Ok(None);
        }
        let router_rows = match shared {
            Some(shared) => Tensor::cat(&[router_w, &shared.gate_inp_w], 0)?.contiguous()?,
            None => router_w.contiguous()?,
        };
        let bank = match experts {
            ExpertBank::Indexed(indexed) => match (
                indexed.gate_proj.cuda_weights(),
                indexed.up_proj.cuda_weights(),
                indexed.down_proj.cuda_weights(),
            ) {
                (Some(gate), Some(up), Some(down))
                    if gate.dtype() == up.dtype()
                        && qwen4_cuda::supports_quant(gate.dtype(), hidden)
                        && qwen4_cuda::supports_quant(down.dtype(), ffn)
                        && ffn <= 512 =>
                {
                    Some(Qwen4MoeCudaBank {
                        gate: Arc::clone(gate),
                        up: Arc::clone(up),
                        down: Arc::clone(down),
                        ffn,
                    })
                }
                _ => None,
            },
            ExpertBank::Split(_) => None,
        };
        let shared = shared.and_then(|shared| match &shared.gate_up {
            SharedGateUp::Separate { gate, up } => {
                match (
                    gate.cuda_quant(),
                    up.cuda_quant(),
                    shared.down_proj.cuda_quant(),
                ) {
                    (Some(gate), Some(up), Some(down))
                        if gate.dtype() == up.dtype()
                            && gate.shape().dims() == [ffn, hidden]
                            && up.shape().dims() == [ffn, hidden]
                            && down.shape().dims() == [hidden, ffn] =>
                    {
                        Some((Arc::clone(gate), Arc::clone(up), Arc::clone(down)))
                    }
                    _ => None,
                }
            }
            SharedGateUp::Grouped { .. } => None,
        });
        Ok(Some(Self {
            router_rows,
            experts: bank,
            shared,
        }))
    }
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
fn f16_bank_for_indexed(packed: &QTensor, device: &Device) -> Result<Option<QTensor>> {
    if packed.dtype() != GgmlDType::BF16
        || indexed_moe_available(device, GgmlDType::BF16)
        || !indexed_moe_available(device, GgmlDType::F16)
    {
        return Ok(None);
    }
    let values = packed
        .dequantize(device)?
        .to_dtype(DType::F16)?
        .flatten_all()?
        .to_vec1::<f16>()?;
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();
    Ok(Some(candle_core::quantized::ggml_file::qtensor_from_ggml(
        GgmlDType::F16,
        &bytes,
        packed.shape().dims().to_vec(),
        &Device::Cpu,
    )?))
}

fn split_expert_slices(
    packed: &QTensor,
    num_experts: usize,
    out_dim: usize,
    in_dim: usize,
    device: &Device,
) -> Result<Vec<QMatMul>> {
    let dtype = packed.dtype();
    let elems_per_expert = out_dim * in_dim;
    let block_size = dtype.block_size();
    anyhow::ensure!(
        elems_per_expert.is_multiple_of(block_size),
        "expert shape [{out_dim}, {in_dim}] not aligned to block_size {block_size}"
    );
    let bytes_per_expert = (elems_per_expert / block_size) * dtype.type_size();
    let raw = packed.data()?;
    anyhow::ensure!(
        raw.len() == num_experts * bytes_per_expert,
        "expert bank byte length {} != expected {}",
        raw.len(),
        num_experts * bytes_per_expert
    );
    let mut out = Vec::with_capacity(num_experts);
    for e in 0..num_experts {
        let slice = &raw[e * bytes_per_expert..(e + 1) * bytes_per_expert];
        let qt = candle_core::quantized::ggml_file::qtensor_from_ggml(
            dtype,
            slice,
            vec![out_dim, in_dim],
            device,
        )?;
        out.push(QMatMul::from_qtensor(qt)?);
    }
    Ok(out)
}

impl Qwen4MoeFfn {
    pub(super) fn load(
        tensors: &mut HashMap<String, Arc<QTensor>>,
        layer_idx: usize,
        md: &GgufMetadata,
        device: &Device,
    ) -> Result<Self> {
        let router_name = format!("blk.{layer_idx}.ffn_gate_inp.weight");
        if md.expert_count == 0 || !tensors.contains_key(&router_name) {
            return Ok(Self {
                inner: Qwen4MoeFfnKind::Dense {
                    gate: load_qmatmul(
                        tensors,
                        &format!("blk.{layer_idx}.ffn_gate.weight"),
                        device,
                    )?,
                    up: load_qmatmul(tensors, &format!("blk.{layer_idx}.ffn_up.weight"), device)?,
                    down: load_qmatmul(
                        tensors,
                        &format!("blk.{layer_idx}.ffn_down.weight"),
                        device,
                    )?,
                },
            });
        }

        let num_experts = md.expert_count;
        let top_k = md.expert_used_count.max(1);
        let hidden = md.hidden_dim;
        let router_w = load_f32_tensor(tensors, &router_name, device)?
            .reshape((num_experts, hidden))?
            .contiguous()?;

        let gate_exps = tensors
            .remove(&format!("blk.{layer_idx}.ffn_gate_exps.weight"))
            .with_context(|| format!("missing blk.{layer_idx}.ffn_gate_exps.weight"))?;
        let up_exps = tensors
            .remove(&format!("blk.{layer_idx}.ffn_up_exps.weight"))
            .with_context(|| format!("missing blk.{layer_idx}.ffn_up_exps.weight"))?;
        let down_exps = tensors
            .remove(&format!("blk.{layer_idx}.ffn_down_exps.weight"))
            .with_context(|| format!("missing blk.{layer_idx}.ffn_down_exps.weight"))?;

        let gate_dims = gate_exps.shape().dims();
        anyhow::ensure!(
            gate_dims.len() == 3 && gate_dims[0] == num_experts && gate_dims[2] == hidden,
            "unexpected blk.{layer_idx}.ffn_gate_exps.weight shape {:?}",
            gate_dims
        );
        let ffn_exp_dim = gate_dims[1];

        let experts = {
            #[cfg(any(target_os = "macos", feature = "cuda"))]
            let indexed = {
                let gate_f16 = f16_bank_for_indexed(&gate_exps, device)?;
                let up_f16 = f16_bank_for_indexed(&up_exps, device)?;
                let down_f16 = f16_bank_for_indexed(&down_exps, device)?;
                let g_ref = gate_f16.as_ref().unwrap_or(gate_exps.as_ref());
                let u_ref = up_f16.as_ref().unwrap_or(up_exps.as_ref());
                let d_ref = down_f16.as_ref().unwrap_or(down_exps.as_ref());
                if indexed_moe_available(device, g_ref.dtype())
                    && indexed_moe_available(device, u_ref.dtype())
                    && indexed_moe_available(device, d_ref.dtype())
                {
                    #[allow(unused_mut)]
                    // A converted bank is a new host tensor; the others are
                    // shared so a bank on the device is used in place.
                    let bank = |converted: &Option<QTensor>,
                                original: &Arc<QTensor>,
                                out_dim: usize,
                                in_dim: usize| match converted {
                        Some(converted) => IndexedMoeMatMul::from_qtensor(
                            converted,
                            num_experts,
                            out_dim,
                            in_dim,
                            device,
                        ),
                        None => IndexedMoeMatMul::from_arc(
                            Arc::clone(original),
                            num_experts,
                            out_dim,
                            in_dim,
                            device,
                        ),
                    };
                    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
                    let mut indexed = IndexedExperts {
                        gate_proj: bank(&gate_f16, &gate_exps, ffn_exp_dim, hidden)?,
                        up_proj: bank(&up_f16, &up_exps, ffn_exp_dim, hidden)?,
                        down_proj: bank(&down_f16, &down_exps, hidden, ffn_exp_dim)?,
                    };
                    // Prompts take the tensor-core grouped kernel where it
                    // covers the format; single tokens are unchanged.
                    #[cfg(feature = "cuda")]
                    if device.is_cuda() {
                        indexed.gate_proj.prefer_cuda_grouped_wmma()?;
                        indexed.up_proj.prefer_cuda_grouped_wmma()?;
                        indexed.down_proj.prefer_cuda_grouped_wmma()?;
                    }
                    Some(indexed)
                } else {
                    None
                }
            };
            #[cfg(not(any(target_os = "macos", feature = "cuda")))]
            let indexed: Option<()> = None;

            #[cfg(any(target_os = "macos", feature = "cuda"))]
            if let Some(idx) = indexed {
                ExpertBank::Indexed(Box::new(idx))
            } else {
                let gates =
                    split_expert_slices(&gate_exps, num_experts, ffn_exp_dim, hidden, device)?;
                let ups = split_expert_slices(&up_exps, num_experts, ffn_exp_dim, hidden, device)?;
                let downs =
                    split_expert_slices(&down_exps, num_experts, hidden, ffn_exp_dim, device)?;
                ExpertBank::Split(
                    gates
                        .into_iter()
                        .zip(ups)
                        .zip(downs)
                        .map(|((gate, up), down)| SplitExpert { gate, up, down })
                        .collect(),
                )
            }
            #[cfg(not(any(target_os = "macos", feature = "cuda")))]
            {
                let _ = indexed;
                let gates =
                    split_expert_slices(&gate_exps, num_experts, ffn_exp_dim, hidden, device)?;
                let ups = split_expert_slices(&up_exps, num_experts, ffn_exp_dim, hidden, device)?;
                let downs =
                    split_expert_slices(&down_exps, num_experts, hidden, ffn_exp_dim, device)?;
                ExpertBank::Split(
                    gates
                        .into_iter()
                        .zip(ups)
                        .zip(downs)
                        .map(|((gate, up), down)| SplitExpert { gate, up, down })
                        .collect(),
                )
            }
        };

        let shared_name = format!("blk.{layer_idx}.ffn_up_shexp.weight");
        let shared = if tensors.contains_key(&shared_name) {
            let gate_inp_w = load_f32_tensor(
                tensors,
                &format!("blk.{layer_idx}.ffn_gate_inp_shexp.weight"),
                device,
            )?
            .reshape((1, hidden))?
            .contiguous()?;
            let gate_qt = tensors
                .remove(&format!("blk.{layer_idx}.ffn_gate_shexp.weight"))
                .with_context(|| format!("missing blk.{layer_idx}.ffn_gate_shexp.weight"))?;
            let up_qt = tensors
                .remove(&shared_name)
                .with_context(|| format!("missing {shared_name}"))?;
            let shared_inter = gate_qt.shape().dims()[0];
            #[cfg(target_os = "macos")]
            let grouped =
                Qwen4Linear::try_grouped(&[Arc::clone(&gate_qt), Arc::clone(&up_qt)], device)?;
            #[cfg(not(target_os = "macos"))]
            let grouped: Option<Qwen4Linear> = None;
            let gate_up = match grouped {
                Some(proj) => SharedGateUp::Grouped {
                    proj,
                    intermediate: shared_inter,
                },
                None => SharedGateUp::Separate {
                    gate: Qwen4Linear::from_qtensor(gate_qt, device)?,
                    up: Qwen4Linear::from_qtensor(up_qt, device)?,
                },
            };
            Some(SharedExpert {
                gate_inp_w,
                gate_up,
                down_proj: load_qmatmul(
                    tensors,
                    &format!("blk.{layer_idx}.ffn_down_shexp.weight"),
                    device,
                )?,
            })
        } else {
            None
        };

        #[cfg(feature = "cuda")]
        let cuda = Qwen4MoeCuda::build(
            &router_w,
            &experts,
            shared.as_ref(),
            num_experts,
            top_k,
            hidden,
            ffn_exp_dim,
            device,
        )?;
        #[cfg(feature = "cuda")]
        let router_w = match &cuda {
            Some(c) => c.router_rows.narrow(0, 0, num_experts)?,
            None => router_w,
        };
        Ok(Self {
            inner: Qwen4MoeFfnKind::Moe {
                router_w,
                experts,
                shared,
                num_experts,
                top_k,
                #[cfg(feature = "cuda")]
                cuda,
            },
        })
    }

    #[allow(dead_code)]
    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self.forward_impl(
            x,
            false,
            #[cfg(target_os = "macos")]
            None,
        )? {
            BlockOrHcOut::Dense(t) => Ok(t),
            #[cfg(target_os = "macos")]
            BlockOrHcOut::Combined(..) => unreachable!("hc_target was None"),
        }
    }

    /// Like [`Self::forward`], except on CUDA few-row MoE it may return
    /// `[tokens, slots, hidden]` partials that [`hc_combine_and_norm`] and
    /// [`hc_combine`] sum in place inside `q4_hc_norm` without an extra launch.
    pub(super) fn forward_for_hc_combine(
        &self,
        x: &Tensor,
        #[cfg(target_os = "macos")] hc_target: Option<HcCombineTarget<'_>>,
    ) -> Result<BlockOrHcOut> {
        self.forward_impl(
            x,
            true,
            #[cfg(target_os = "macos")]
            hc_target,
        )
    }

    fn forward_impl(
        &self,
        x: &Tensor,
        allow_hc_slots: bool,
        #[cfg(target_os = "macos")] hc_target: Option<HcCombineTarget<'_>>,
    ) -> Result<BlockOrHcOut> {
        let _ = allow_hc_slots;
        match &self.inner {
            Qwen4MoeFfnKind::Dense { gate, up, down } => {
                let g = gate.forward(x)?;
                let u = up.forward(x)?;
                let act = silu_mul(&g, &u)?;
                #[cfg(target_os = "macos")]
                if let Some(target) = hc_target
                    && let Some((new_res, psq)) = down.try_forward_hc_combine(&act, target)?
                {
                    return Ok(BlockOrHcOut::Combined(new_res, psq));
                }
                Ok(BlockOrHcOut::Dense(down.forward(&act)?))
            }
            Qwen4MoeFfnKind::Moe {
                router_w,
                experts,
                shared,
                num_experts,
                top_k,
                #[cfg(feature = "cuda")]
                cuda,
            } => {
                let (num_tokens, hidden) = x.dims2()?;
                let device = x.device();

                // CUDA: route on the device (no host copy, so a decode step
                // can be recorded as a graph). A few rows then run the
                // experts, the shared expert and their weighted sum fused.
                #[cfg(feature = "cuda")]
                if let Some(cuda) = cuda
                    && device.is_cuda()
                    && x.dtype() == DType::F32
                {
                    use super::qwen4_cuda;
                    let x = if x.is_contiguous() {
                        x.clone()
                    } else {
                        x.contiguous()?
                    };
                    let logits = if num_tokens <= qwen4_cuda::MATVEC_MAX_ROWS {
                        qwen4_cuda::f32_matvec(&x, &cuda.router_rows)?
                    } else {
                        x.matmul(&cuda.router_rows.t()?)?
                    };
                    let (ids, route_weights) =
                        qwen4_cuda::route_topk(&logits, *num_experts, *top_k, ROUTE_WEIGHT_FLOOR)?;
                    if num_tokens <= qwen4_cuda::MATVEC_MAX_ROWS
                        && let Some(bank) = &cuda.experts
                        && (shared.is_none() || cuda.shared.is_some())
                    {
                        let sh_gu = cuda
                            .shared
                            .as_ref()
                            .map(|(g, u, _)| (g.as_ref(), u.as_ref()));
                        let (act, shared_act) = qwen4_cuda::moe_gate_up_with_shared_dp4a(
                            &x,
                            Some(&ids),
                            &bank.gate,
                            &bank.up,
                            sh_gu,
                            bank.ffn,
                        )?;
                        let shared_down = match (&cuda.shared, &shared_act) {
                            (Some((_, _, down)), Some(sh_act)) => Some(qwen4_cuda::SharedDown {
                                act: sh_act,
                                down,
                                logits: &logits,
                                logit_column: *num_experts,
                            }),
                            _ => None,
                        };
                        return if allow_hc_slots {
                            qwen4_cuda::moe_down_slots_dp4a(
                                &act,
                                &ids,
                                &route_weights,
                                &bank.down,
                                hidden,
                                shared_down,
                            )
                            .map(BlockOrHcOut::Dense)
                            .map_err(Into::into)
                        } else {
                            qwen4_cuda::moe_down_mix_dp4a(
                                &act,
                                &ids,
                                &route_weights,
                                &bank.down,
                                hidden,
                                shared_down,
                            )
                            .map(BlockOrHcOut::Dense)
                            .map_err(Into::into)
                        };
                    }
                    if let ExpertBank::Indexed(indexed) = experts {
                        let moe_out = indexed.forward(&x, &ids, &route_weights)?;
                        return match shared {
                            Some(shared) => {
                                let sh_logit = logits.narrow(1, *num_experts, 1)?;
                                (moe_out + shared.forward_with_logit(&x, &sh_logit)?)
                                    .map(BlockOrHcOut::Dense)
                                    .map_err(Into::into)
                            }
                            None => Ok(BlockOrHcOut::Dense(moe_out)),
                        };
                    }
                }

                // Fast fused decode/verify path on Metal (`T <= 16`, Q8_0 indexed experts):
                // coalesced router+sh_gate MV -> U32 topk -> deduplicated Q8_0 gate+up+SiLU ->
                // deduplicated Q8_0 down+weighted_sum+shared_sigmoid_add (4 serial kernels total!).
                #[cfg(target_os = "macos")]
                if let ExpertBank::Indexed(idx) = experts
                    && device.is_metal()
                    && (1..=16).contains(&num_tokens)
                    && *num_experts <= 288
                    && *top_k <= 16
                    && hidden.is_multiple_of(32)
                    && let (
                        Some((gate_w, _, ffn_dim, g_in)),
                        Some((up_w, _, u_out, u_in)),
                        Some((down_w, _, d_out, d_in)),
                    ) = (
                        idx.gate_proj.metal_q8_0_weights(),
                        idx.up_proj.metal_q8_0_weights(),
                        idx.down_proj.metal_q8_0_weights(),
                    )
                    && g_in == hidden
                    && u_out == ffn_dim
                    && u_in == hidden
                    && d_out == hidden
                    && d_in == ffn_dim
                    && ffn_dim.is_multiple_of(32)
                {
                    let prof = profile_enabled();
                    let t0 = prof.then(|| sync_now(device));
                    let (ids, rw, sh_logit) = super::qwen4_metal::router_mv_and_topk(
                        router_w,
                        shared.as_ref().map(|s| &s.gate_inp_w),
                        x,
                        *top_k,
                    )?;
                    super::profiling::mark_region(device, "q4.moe.route");
                    let t1 = prof.then(|| sync_now(device));
                    let fused_shared_weights = match (shared.as_ref(), sh_logit.as_ref()) {
                        (Some(sh), Some(sl)) => match &sh.gate_up {
                            SharedGateUp::Grouped { proj, intermediate }
                                if *intermediate == ffn_dim =>
                            {
                                match (proj.metal_q8_0_weights(), sh.down_proj.metal_q8_0_weights())
                                {
                                    (
                                        Some((sh_gu_w, sh_gu_out, sh_gu_in)),
                                        Some((sh_dn_w, sh_dn_out, sh_dn_in)),
                                    ) if sh_gu_out == 2 * ffn_dim
                                        && sh_gu_in == hidden
                                        && sh_dn_out == hidden
                                        && sh_dn_in == ffn_dim =>
                                    {
                                        Some((sh_gu_w, sh_dn_w, sl))
                                    }
                                    _ => None,
                                }
                            }
                            _ => None,
                        },
                        _ => None,
                    };
                    let can_fuse_shared = shared.is_none() || fused_shared_weights.is_some();
                    let (out, t2) = if can_fuse_shared {
                        let t2 = prof.then(|| sync_now(device));
                        let out = if let Some(target) = hc_target {
                            let (_, hc, _) = target.residual.dims3()?;
                            let ok_hc = hc > 0
                                && hidden.is_multiple_of(4)
                                && (num_tokens > 4 || num_tokens * hc <= 128);
                            if ok_hc && num_tokens == 1 {
                                let (new_res, psq) =
                                    super::qwen4_metal::moe_q8_0_ffn_fused_shared_hc(
                                        gate_w,
                                        up_w,
                                        down_w,
                                        fused_shared_weights,
                                        x,
                                        &ids,
                                        &rw,
                                        target.residual,
                                        target.inject,
                                        hidden,
                                        ffn_dim,
                                        target.want_part_sq,
                                    )?;
                                BlockOrHcOut::Combined(new_res, psq)
                            } else if ok_hc
                                && (2..=16).contains(&num_tokens)
                                && num_tokens * *top_k <= 128
                            {
                                let (new_res, psq) =
                                    super::qwen4_metal::moe_q8_0_dedup_ffn_fused_shared_hc(
                                        gate_w,
                                        up_w,
                                        down_w,
                                        fused_shared_weights,
                                        x,
                                        &ids,
                                        &rw,
                                        target.residual,
                                        target.inject,
                                        hidden,
                                        ffn_dim,
                                        target.want_part_sq,
                                    )?;
                                BlockOrHcOut::Combined(new_res, psq)
                            } else if (2..=16).contains(&num_tokens) && num_tokens * *top_k <= 128 {
                                BlockOrHcOut::Dense(
                                    super::qwen4_metal::moe_q8_0_dedup_ffn_fused_shared(
                                        gate_w,
                                        up_w,
                                        down_w,
                                        fused_shared_weights,
                                        x,
                                        &ids,
                                        &rw,
                                        hidden,
                                        ffn_dim,
                                    )?,
                                )
                            } else {
                                BlockOrHcOut::Dense(super::qwen4_metal::moe_q8_0_ffn_fused_shared(
                                    gate_w,
                                    up_w,
                                    down_w,
                                    fused_shared_weights,
                                    x,
                                    &ids,
                                    &rw,
                                    hidden,
                                    ffn_dim,
                                )?)
                            }
                        } else if (2..=16).contains(&num_tokens) && num_tokens * *top_k <= 128 {
                            BlockOrHcOut::Dense(
                                super::qwen4_metal::moe_q8_0_dedup_ffn_fused_shared(
                                    gate_w,
                                    up_w,
                                    down_w,
                                    fused_shared_weights,
                                    x,
                                    &ids,
                                    &rw,
                                    hidden,
                                    ffn_dim,
                                )?,
                            )
                        } else {
                            BlockOrHcOut::Dense(super::qwen4_metal::moe_q8_0_ffn_fused_shared(
                                gate_w,
                                up_w,
                                down_w,
                                fused_shared_weights,
                                x,
                                &ids,
                                &rw,
                                hidden,
                                ffn_dim,
                            )?)
                        };
                        super::profiling::mark_region(device, "q4.moe.ffn");
                        (out, t2)
                    } else {
                        let sh_out = match shared {
                            Some(sh) => Some(sh.forward_ungated(x)?),
                            None => None,
                        };
                        super::profiling::mark_region(device, "q4.moe.shared");
                        let t2 = prof.then(|| sync_now(device));
                        let sh_pair = sh_out.as_ref().zip(sh_logit.as_ref());
                        let out = if (2..=16).contains(&num_tokens) && num_tokens * *top_k <= 128 {
                            super::qwen4_metal::moe_q8_0_dedup_ffn(
                                gate_w, up_w, down_w, x, &ids, &rw, sh_pair, hidden, ffn_dim,
                            )?
                        } else {
                            let act = super::qwen4_metal::moe_q8_0_gate_up_silu(
                                gate_w, up_w, x, &ids, ffn_dim, hidden,
                            )?;
                            super::profiling::mark_region(device, "q4.moe.gu");
                            super::qwen4_metal::moe_q8_0_down_wsum_add_shared(
                                down_w, &act, &ids, &rw, sh_pair, hidden, ffn_dim,
                            )?
                        };
                        super::profiling::mark_region(device, "q4.moe.down");
                        (BlockOrHcOut::Dense(out), t2)
                    };
                    if let (Some(t0), Some(t1), Some(t2)) = (t0, t1, t2) {
                        let t3 = sync_now(device);
                        profile_record(|p| {
                            p.moe_route_ns += t1.duration_since(t0).as_nanos() as u64;
                            p.moe_shared_ns += t2.duration_since(t1).as_nanos() as u64;
                            p.moe_experts_ns += t3.duration_since(t2).as_nanos() as u64;
                        });
                    }
                    return Ok(out);
                }

                let logits = x.matmul(&router_w.t()?)?; // [T, E]

                // Fast zero-sync GPU routing on Metal (up to 288 experts, top_k <= 16).
                #[cfg(target_os = "macos")]
                if let ExpertBank::Indexed(idx) = experts
                    && device.is_metal()
                    && *num_experts <= 288
                    && *top_k <= 16
                {
                    let prof = profile_enabled();
                    let t0 = prof.then(|| sync_now(device));
                    let (ids_f32, w) = super::fused_route_metal::fused_softmax_topk_route_f32_ids(
                        &logits.contiguous()?,
                        *top_k,
                        true,
                        1.0,
                    )?;
                    super::profiling::mark_region(device, "q4.moe.route");
                    let t1 = prof.then(|| sync_now(device));
                    let moe_out = idx.forward(x, &ids_f32, &w)?;
                    super::profiling::mark_region(device, "q4.moe.experts");
                    let t2 = prof.then(|| sync_now(device));
                    let out = if let Some(sh) = shared {
                        (moe_out + sh.forward(x)?)?
                    } else {
                        moe_out
                    };
                    super::profiling::mark_region(device, "q4.moe.shared");
                    if let (Some(t0), Some(t1), Some(t2)) = (t0, t1, t2) {
                        let t3 = sync_now(device);
                        profile_record(|p| {
                            p.moe_route_ns += t1.duration_since(t0).as_nanos() as u64;
                            p.moe_experts_ns += t2.duration_since(t1).as_nanos() as u64;
                            p.moe_shared_ns += t3.duration_since(t2).as_nanos() as u64;
                        });
                    }
                    return Ok(BlockOrHcOut::Dense(out));
                }

                let probs = candle_nn::ops::softmax_last_dim(&logits)?;
                let probs_host = probs.flatten_all()?.to_vec1::<f32>()?;

                let mut expert_ids_host = Vec::with_capacity(num_tokens * *top_k);
                let mut weights_host = Vec::with_capacity(num_tokens * *top_k);
                let mut scratch: Vec<(usize, f32)> = Vec::with_capacity(*num_experts);

                for t in 0..num_tokens {
                    let row = &probs_host[t * *num_experts..(t + 1) * *num_experts];
                    scratch.clear();
                    scratch.extend(row.iter().copied().enumerate());
                    scratch.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    scratch.truncate(*top_k);
                    let sum: f32 = scratch
                        .iter()
                        .map(|(_, w)| *w)
                        .sum::<f32>()
                        .max(ROUTE_WEIGHT_FLOOR);
                    for &(e_idx, w) in &scratch {
                        expert_ids_host.push(e_idx as u32);
                        weights_host.push(w / sum);
                    }
                }

                let moe_out = match experts {
                    #[cfg(any(target_os = "macos", feature = "cuda"))]
                    ExpertBank::Indexed(idx) => {
                        let ids = Tensor::from_vec(expert_ids_host, (num_tokens, *top_k), device)?;
                        let w = Tensor::from_vec(weights_host, (num_tokens, *top_k), device)?;
                        idx.forward(x, &ids, &w)?
                    }
                    ExpertBank::Split(list) => {
                        let mut token_outs = Vec::with_capacity(num_tokens);
                        for t in 0..num_tokens {
                            let x_t = x.narrow(0, t, 1)?;
                            let mut acc = Tensor::zeros((1, hidden), DType::F32, device)?;
                            for k in 0..*top_k {
                                let e_idx = expert_ids_host[t * *top_k + k] as usize;
                                let w = weights_host[t * *top_k + k] as f64;
                                let exp = &list[e_idx];
                                let g = exp.gate.forward(&x_t)?;
                                let u = exp.up.forward(&x_t)?;
                                let y = exp.down.forward(&silu_mul(&g, &u)?)?;
                                acc = (acc + (y * w)?)?;
                            }
                            token_outs.push(acc);
                        }
                        let refs = token_outs.iter().collect::<Vec<_>>();
                        Tensor::cat(&refs, 0)?
                    }
                };

                if let Some(sh) = shared {
                    (moe_out + sh.forward(x)?)
                        .map(BlockOrHcOut::Dense)
                        .map_err(Into::into)
                } else {
                    Ok(BlockOrHcOut::Dense(moe_out))
                }
            }
        }
    }
}

// ── Decoder Layer & Model-Wide Cache ────────────────────────────────────────

enum TokenMixer {
    DeltaNet(Qwen4DeltaNetBlock),
    Qsa(QsaAttentionBlock),
}

struct Qwen4Layer {
    ple: Option<PleModule>,
    hc_attn: HcMixModule,
    mixer: TokenMixer,
    hc_ffn: HcMixModule,
    ffn: Qwen4MoeFfn,
}

struct Qwen4DeltaNetLayerCache {
    cache: Option<DeltaNetCache>,
    /// Recycled previous-step `(conv_state, recurrent_state, state_owner)` on CUDA
    /// so `forward_with_session_graph` checkpoints reuse buffers with zero allocations.
    #[cfg(feature = "cuda")]
    retired: Option<(Tensor, Tensor, Arc<()>)>,
    /// Ping-pong reusable private scratch buffers for speculative verification passes,
    /// avoiding 30 x 2 MiB OS `new_private_buffer` allocations per MTP verify step.
    #[cfg(target_os = "macos")]
    scratch_conv: Option<Tensor>,
    #[cfg(target_os = "macos")]
    scratch_rec: Option<Tensor>,
    /// Ownership token for `scratch_conv`/`scratch_rec`. Checked for uniqueness on the
    /// next speculative verification pass (after the prior pass's rollback checkpoint drops).
    #[cfg(target_os = "macos")]
    scratch_owner: Option<Arc<()>>,
    /// Ownership token of the active verify pass's `replay.initial_*_state`; moved into
    /// `scratch_owner` on commit so the next verify pass can recycle the buffers safely.
    #[cfg(target_os = "macos")]
    initial_owner: Option<Arc<()>>,
}

impl Qwen4DeltaNetLayerCache {
    fn empty() -> Self {
        Self {
            cache: None,
            #[cfg(feature = "cuda")]
            retired: None,
            #[cfg(target_os = "macos")]
            scratch_conv: None,
            #[cfg(target_os = "macos")]
            scratch_rec: None,
            #[cfg(target_os = "macos")]
            scratch_owner: None,
            #[cfg(target_os = "macos")]
            initial_owner: None,
        }
    }

    fn from_cache(cache: Option<DeltaNetCache>) -> Self {
        Self {
            cache,
            #[cfg(feature = "cuda")]
            retired: None,
            #[cfg(target_os = "macos")]
            scratch_conv: None,
            #[cfg(target_os = "macos")]
            scratch_rec: None,
            #[cfg(target_os = "macos")]
            scratch_owner: None,
            #[cfg(target_os = "macos")]
            initial_owner: None,
        }
    }
}

struct PleLayerState {
    prev_tokens: Vec<u32>,
    keep_prev: usize,
    conv_state: Option<Tensor>,
    conv_owner: Arc<()>,
    retired: Option<(Tensor, Arc<()>)>,
    rollback: Option<PleRollback>,
}

impl PleLayerState {
    fn empty(keep_prev: usize) -> Self {
        Self {
            prev_tokens: Vec::new(),
            keep_prev,
            conv_state: None,
            conv_owner: Arc::new(()),
            retired: None,
            rollback: None,
        }
    }

    fn checkpoint(&self) -> Self {
        Self {
            prev_tokens: self.prev_tokens.clone(),
            keep_prev: self.keep_prev,
            conv_state: self.conv_state.clone(),
            conv_owner: Arc::clone(&self.conv_owner),
            retired: None,
            rollback: None,
        }
    }

    fn fork(&self) -> Result<Self> {
        let conv_state = self
            .conv_state
            .as_ref()
            .map(copy_persistent_tensor)
            .transpose()?;
        Ok(Self {
            prev_tokens: self.prev_tokens.clone(),
            keep_prev: self.keep_prev,
            conv_state,
            conv_owner: Arc::new(()),
            retired: None,
            rollback: None,
        })
    }

    fn bytes(&self) -> usize {
        self.conv_state
            .as_ref()
            .map_or(0, |t| t.elem_count() * t.dtype().size_in_bytes())
    }
}

enum Qwen4LayerCache {
    DeltaNet(Qwen4DeltaNetLayerCache),
    Qsa(Option<QsaLayerCache>),
}

/// Model-wide request state for Qwen4 (`qwen4exp`), stored in cache slot 0.
pub struct Qwen4Cache {
    layers: Vec<Qwen4LayerCache>,
    ple_states: Vec<Option<PleLayerState>>,
    position: usize,
}

impl Qwen4Cache {
    fn new(layers: &[Qwen4Layer]) -> Self {
        let layer_caches = layers
            .iter()
            .map(|l| match &l.mixer {
                TokenMixer::DeltaNet(_) => {
                    Qwen4LayerCache::DeltaNet(Qwen4DeltaNetLayerCache::empty())
                }
                TokenMixer::Qsa(_) => Qwen4LayerCache::Qsa(None),
            })
            .collect();
        let ple_states = layers
            .iter()
            .map(|l| {
                l.ple
                    .as_ref()
                    .map(|ple| PleLayerState::empty(ple.meta.ngram_size.saturating_sub(1)))
            })
            .collect();
        Self {
            layers: layer_caches,
            ple_states,
            position: 0,
        }
    }

    pub(crate) fn checkpoint(&self) -> Result<Self> {
        let layers = self
            .layers
            .iter()
            .map(|l| match l {
                Qwen4LayerCache::DeltaNet(slot) => Ok(Qwen4LayerCache::DeltaNet(
                    Qwen4DeltaNetLayerCache::from_cache(slot.cache.as_ref().map(|dn| {
                        DeltaNetCache {
                            conv_state: dn.conv_state.clone(),
                            recurrent_state: dn.recurrent_state.clone(),
                            speculative_state: None,
                            state_owner: Arc::clone(&dn.state_owner),
                        }
                    })),
                )),
                Qwen4LayerCache::Qsa(Some(qsa)) => Ok(Qwen4LayerCache::Qsa(Some(qsa.checkpoint()))),
                Qwen4LayerCache::Qsa(None) => Ok(Qwen4LayerCache::Qsa(None)),
            })
            .collect::<Result<Vec<_>>>()?;
        let ple_states = self
            .ple_states
            .iter()
            .map(|slot| slot.as_ref().map(PleLayerState::checkpoint))
            .collect();
        Ok(Self {
            layers,
            ple_states,
            position: self.position,
        })
    }

    pub(crate) fn fork(&self) -> Result<Self> {
        let layers = self
            .layers
            .iter()
            .map(|l| match l {
                Qwen4LayerCache::DeltaNet(slot) => {
                    let forked = match slot.cache.as_ref() {
                        Some(dn) => Some(DeltaNetCache {
                            conv_state: copy_persistent_tensor(&dn.conv_state)?,
                            recurrent_state: copy_persistent_tensor(&dn.recurrent_state)?,
                            speculative_state: None,
                            state_owner: Arc::new(()),
                        }),
                        None => None,
                    };
                    Ok(Qwen4LayerCache::DeltaNet(
                        Qwen4DeltaNetLayerCache::from_cache(forked),
                    ))
                }
                Qwen4LayerCache::Qsa(Some(qsa)) => Ok(Qwen4LayerCache::Qsa(Some(qsa.fork()?))),
                Qwen4LayerCache::Qsa(None) => Ok(Qwen4LayerCache::Qsa(None)),
            })
            .collect::<Result<Vec<_>>>()?;
        let ple_states = self
            .ple_states
            .iter()
            .map(|slot| slot.as_ref().map(PleLayerState::fork).transpose())
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            layers,
            ple_states,
            position: self.position,
        })
    }

    pub(crate) fn bytes(&self) -> usize {
        let layer_bytes: usize = self
            .layers
            .iter()
            .map(|l| match l {
                Qwen4LayerCache::DeltaNet(slot) => slot.cache.as_ref().map_or(0, |dn| {
                    dn.conv_state.elem_count() * dn.conv_state.dtype().size_in_bytes()
                        + dn.recurrent_state.elem_count()
                            * dn.recurrent_state.dtype().size_in_bytes()
                }),
                Qwen4LayerCache::Qsa(Some(qsa)) => qsa.bytes(),
                _ => 0,
            })
            .sum();
        let ple_bytes: usize = self
            .ple_states
            .iter()
            .flatten()
            .map(PleLayerState::bytes)
            .sum();
        layer_bytes + ple_bytes
    }

    pub(crate) fn allocation_tokens(&self) -> usize {
        self.layers
            .iter()
            .filter_map(|l| match l {
                Qwen4LayerCache::Qsa(Some(qsa)) => Some(qsa.allocation_tokens()),
                _ => None,
            })
            .max()
            .unwrap_or(0)
    }

    pub(crate) fn pregrow_metal_attention(&mut self, rows: usize) -> Result<bool> {
        let mut grew = false;
        for layer in &mut self.layers {
            if let Qwen4LayerCache::Qsa(Some(qsa)) = layer {
                if qsa.kv.start.saturating_add(qsa.kv.len).saturating_add(rows) > qsa.kv.capacity {
                    qsa.kv.reserve(rows)?;
                    grew = true;
                }
                if qsa.kpool > 0
                    && let Some(pooled) = qsa.idx_pooled_k.as_mut()
                {
                    let target_pools = qsa.kv.len.saturating_add(rows) / qsa.kpool;
                    let new_pools = target_pools.saturating_sub(pooled.len);
                    if new_pools > 0 && pooled.len.saturating_add(new_pools) > pooled.capacity {
                        pooled.reserve(new_pools)?;
                    }
                }
            }
        }
        Ok(grew)
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn attention_append_moves_metal(&self, rows: usize) -> bool {
        self.layers.iter().any(|layer| {
            let Qwen4LayerCache::Qsa(Some(qsa)) = layer else {
                return false;
            };
            let append_start = qsa.kv.start.saturating_add(qsa.kv.len);
            let kv_moves = qsa.kv.k.device().is_metal()
                && (append_start.saturating_add(rows) > qsa.kv.capacity
                    || qsa.kv.would_detach_for_write(append_start));
            let pooled_moves = qsa.kpool > 0
                && qsa.idx_pooled_k.as_ref().is_some_and(|pooled| {
                    let target_pools = qsa.kv.len.saturating_add(rows) / qsa.kpool;
                    let new_pools = target_pools.saturating_sub(pooled.len);
                    new_pools > 0
                        && pooled.data.device().is_metal()
                        && (pooled.len.saturating_add(new_pools) > pooled.capacity
                            || pooled.would_detach_for_write(pooled.len))
                });
            kv_moves || pooled_moves
        })
    }

    pub(crate) fn compact_fixed(&mut self) -> Result<()> {
        for layer in &mut self.layers {
            if let Qwen4LayerCache::DeltaNet(slot) = layer {
                #[cfg(feature = "cuda")]
                {
                    slot.retired = None;
                }
                // The Metal scratch buffers stay: this runs after every pass,
                // and the next verification pass or decode step writes into
                // them instead of allocating a pair for each DeltaNet layer.
                if let Some(dn) = slot.cache.as_mut() {
                    dn.conv_state = ensure_exact_persistent_f32(dn.conv_state.clone())?;
                    dn.recurrent_state = ensure_exact_persistent_f32(dn.recurrent_state.clone())?;
                }
            }
        }
        for ple in self.ple_states.iter_mut().flatten() {
            ple.retired = None;
            if let Some(conv) = ple.conv_state.take() {
                ple.conv_state = Some(ensure_exact_persistent_f32(conv)?);
            }
        }
        Ok(())
    }

    pub(crate) fn commit_speculative(
        &mut self,
        committed_row: usize,
        discarded_rows: usize,
    ) -> Result<()> {
        let keep = committed_row + 1;
        for layer in &mut self.layers {
            match layer {
                Qwen4LayerCache::DeltaNet(slot) => {
                    if let Some(dn) = slot.cache.as_mut() {
                        #[cfg(target_os = "macos")]
                        let recycled = {
                            let init_owner = slot.initial_owner.take();
                            if let (Some(owner), Some(DeltaNetSpeculativeState::Replay(replay))) =
                                (init_owner, dn.speculative_state.as_ref())
                            {
                                Some((
                                    replay.initial_conv_state.clone(),
                                    replay.initial_recurrent_state.clone(),
                                    owner,
                                ))
                            } else {
                                None
                            }
                        };
                        let owner = std::mem::replace(&mut dn.state_owner, Arc::new(()));
                        let mut tmp = LayerCache::DeltaNet(DeltaNetCache {
                            conv_state: dn.conv_state.clone(),
                            recurrent_state: dn.recurrent_state.clone(),
                            speculative_state: dn.speculative_state.take(),
                            state_owner: owner,
                        });
                        super::commit_speculative_layer_cache(
                            &mut tmp,
                            committed_row,
                            discarded_rows,
                        )?;
                        if let LayerCache::DeltaNet(updated) = tmp {
                            *dn = updated;
                        }
                        #[cfg(target_os = "macos")]
                        if let Some((old_conv, old_rec, owner)) = recycled {
                            slot.scratch_conv = Some(old_conv);
                            slot.scratch_rec = Some(old_rec);
                            slot.scratch_owner = Some(owner);
                        }
                    }
                }
                Qwen4LayerCache::Qsa(Some(qsa)) => {
                    qsa.discard_newest(discarded_rows)?;
                }
                _ => {}
            }
        }
        for ple in self.ple_states.iter_mut().flatten() {
            if let Some(rb) = ple.rollback.take() {
                anyhow::ensure!(
                    keep <= rb.pass_tokens.len(),
                    "PLE speculative commit row {keep} exceeds pass length {}",
                    rb.pass_tokens.len()
                );
                if discarded_rows > 0 {
                    let mut combined = rb.initial_prev_tokens;
                    combined.extend_from_slice(&rb.pass_tokens[..keep]);
                    if combined.len() > rb.keep_prev {
                        let drop = combined.len() - rb.keep_prev;
                        combined.drain(0..drop);
                    }
                    ple.prev_tokens = combined;

                    let kept_inputs = rb.pass_conv_inputs.narrow(1, 0, keep)?;
                    let padded = Tensor::cat(&[&rb.initial_conv_state, &kept_inputs], 1)?;
                    ple.conv_state =
                        Some(copy_persistent_tensor(&padded.narrow(1, keep, rb.hist)?)?);
                    ple.conv_owner = Arc::new(());
                    ple.retired = None;
                }
            }
        }
        self.position = self
            .position
            .checked_sub(discarded_rows)
            .context("Qwen4 speculative rollback underflowed position")?;
        Ok(())
    }

    pub(crate) fn export_tensors(&self) -> Result<Qwen4ExportedStageTensors> {
        let layers = self
            .layers
            .iter()
            .map(|layer| match layer {
                Qwen4LayerCache::DeltaNet(slot) => {
                    Ok(Qwen4ExportedLayer::DeltaNet(slot.cache.as_ref().map(
                        |dn| (dn.conv_state.clone(), dn.recurrent_state.clone()),
                    )))
                }
                Qwen4LayerCache::Qsa(slot) => Ok(Qwen4ExportedLayer::Qsa(
                    slot.as_ref()
                        .map(QsaLayerCache::export_disk_tensors)
                        .transpose()?,
                )),
            })
            .collect::<Result<Vec<_>>>()?;
        let ple_states = self
            .ple_states
            .iter()
            .map(|slot| {
                slot.as_ref()
                    .map(|ple| (ple.conv_state.clone(), ple.keep_prev))
            })
            .collect();
        Ok((self.position, layers, ple_states))
    }

    pub(crate) fn import_tensors(
        position: usize,
        tokens: &[u32],
        exported_layers: Vec<Qwen4ExportedLayer>,
        exported_ple: Qwen4ExportedPle,
        mrope_positions: Option<&MropePositionIds>,
    ) -> Result<Self> {
        anyhow::ensure!(
            tokens.len() >= position,
            "Qwen4 disk restore token prefix length {} < position {position}",
            tokens.len()
        );
        anyhow::ensure!(
            exported_layers.len() == exported_ple.len(),
            "Qwen4 disk restore layer/PLE slot count mismatch ({} vs {})",
            exported_layers.len(),
            exported_ple.len()
        );
        let mut layers = Vec::with_capacity(exported_layers.len());
        for layer in exported_layers {
            match layer {
                Qwen4ExportedLayer::DeltaNet(state) => {
                    let restored = match state {
                        Some((conv, rec)) => Some(DeltaNetCache {
                            conv_state: copy_persistent_tensor(&conv)?,
                            recurrent_state: copy_persistent_tensor(&rec)?,
                            speculative_state: None,
                            state_owner: Arc::new(()),
                        }),
                        None => None,
                    };
                    layers.push(Qwen4LayerCache::DeltaNet(
                        Qwen4DeltaNetLayerCache::from_cache(restored),
                    ));
                }
                Qwen4ExportedLayer::Qsa(state) => {
                    let restored = match state {
                        Some(exported) => {
                            let qsa = QsaLayerCache::import_disk_tensors(
                                exported.kpool,
                                exported.kv.0,
                                exported.kv.1,
                                exported.idx_pooled_k,
                                exported.idx_tail_k,
                                mrope_positions,
                            )?;
                            anyhow::ensure!(
                                qsa.len() == position,
                                "Qwen4 QSA disk restore KV len {} != position {position}",
                                qsa.len()
                            );
                            Some(qsa)
                        }
                        None => None,
                    };
                    layers.push(Qwen4LayerCache::Qsa(restored));
                }
            }
        }
        let mut ple_states = Vec::with_capacity(exported_ple.len());
        for ple in exported_ple {
            ple_states.push(match ple {
                Some((conv, keep_prev)) => {
                    let start = position.saturating_sub(keep_prev);
                    let conv_state = conv.as_ref().map(copy_persistent_tensor).transpose()?;
                    Some(PleLayerState {
                        prev_tokens: tokens[start..position].to_vec(),
                        keep_prev,
                        conv_state,
                        conv_owner: Arc::new(()),
                        retired: None,
                        rollback: None,
                    })
                }
                None => None,
            });
        }
        Ok(Self {
            layers,
            ple_states,
            position,
        })
    }
}

// ── Top-Level Qwen4 Stage ───────────────────────────────────────────────────

/// Model-wide Qwen4 (`qwen4exp`) hybrid DeltaNet + QSA Sparse Attention + HyperConnections + PLE decoder stage.
pub struct Qwen4ExpStage {
    embedding: Arc<QTensor>,
    layers: Vec<Qwen4Layer>,
    hc_head: HcMixModule,
    lm_head: Qwen35QMatMul,
    rope: ImRopeConfig,
    hc_count: usize,
    hidden_dim: usize,
    num_layers: usize,
    vocab_size: usize,
    kpool: usize,
    /// Keys a QSA layer attends before it turns sparse (zero without an indexer).
    indexer_top_k: usize,
    ple_fallback_token: u32,
    device: Device,
}

impl Qwen4ExpStage {
    fn precompile_metal_kernels(device: &Device) -> Result<()> {
        #[cfg(target_os = "macos")]
        if device.is_metal() {
            super::qwen35_deltanet_metal::precompile(device)?;
            super::qwen4_metal::precompile(device)?;
            let metal = device.as_metal_device()?;
            super::inkling2_tensor_metal::precompile(metal)?;
        }
        #[cfg(feature = "cuda")]
        if device.is_cuda() {
            super::qwen4_cuda::precompile(device)?;
            super::qwen35_deltanet_cuda::precompile(device)?;
            super::indexed_moe_epilogue_cuda::precompile(device)?;
            super::precompile_cuda_decode_sdpa(device)?;
        }
        #[cfg(not(target_os = "macos"))]
        let _ = device;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_layer(
        il: usize,
        tensors: &mut HashMap<String, Arc<QTensor>>,
        raw_source: Option<&Arc<RawGgufSource>>,
        shared_ple_table: &mut Option<Arc<PleTable>>,
        md: &GgufMetadata,
        q4: &Qwen4ExpMetadata,
        rope: &ImRopeConfig,
        device: &Device,
    ) -> Result<Qwen4Layer> {
        let is_recr = q4
            .recurrent_layers
            .get(il)
            .copied()
            .unwrap_or(!(il + 1).is_multiple_of(md.full_attention_interval.max(1)));
        let is_ple = q4.ple.as_ref().is_some_and(|ple| ple.layers.contains(&il));

        let ple = if is_ple {
            Some(PleModule::load(
                tensors,
                raw_source,
                shared_ple_table,
                q4.ple.clone().unwrap(),
                il,
                q4.hc_count,
                md.hidden_dim,
                md.rms_norm_eps,
                device,
            )?)
        } else {
            None
        };

        let hc_attn = HcMixModule::load(
            tensors,
            &format!("blk.{il}.hc_attn_norm.weight"),
            Some(&format!("blk.{il}.hc_attn_down_inject.weight")),
            &format!("blk.{il}.hc_attn_down.weight"),
            Some(&format!("blk.{il}.hc_attn_inject.weight")),
            &format!("blk.{il}.hc_attn_up.weight"),
            q4.hc_count,
            q4.hc_low_rank,
            md.hidden_dim,
            md.rms_norm_eps,
            device,
        )?;

        let mixer = if is_recr {
            TokenMixer::DeltaNet(Qwen4DeltaNetBlock::load(tensors, il, md, device)?)
        } else {
            let ratio = md
                .compress_ratios
                .get(il)
                .copied()
                .unwrap_or(q4.indexer_kpool);
            TokenMixer::Qsa(QsaAttentionBlock::load(
                tensors,
                il,
                md,
                q4,
                ratio,
                rope.clone(),
                device,
            )?)
        };

        let hc_ffn = HcMixModule::load(
            tensors,
            &format!("blk.{il}.hc_ffn_norm.weight"),
            Some(&format!("blk.{il}.hc_ffn_down_inject.weight")),
            &format!("blk.{il}.hc_ffn_down.weight"),
            Some(&format!("blk.{il}.hc_ffn_inject.weight")),
            &format!("blk.{il}.hc_ffn_up.weight"),
            q4.hc_count,
            q4.hc_low_rank,
            md.hidden_dim,
            md.rms_norm_eps,
            device,
        )?;

        let ffn = Qwen4MoeFfn::load(tensors, il, md, device)?;
        Ok(Qwen4Layer {
            ple,
            hc_attn,
            mixer,
            hc_ffn,
            ffn,
        })
    }

    fn build_global(
        tensors: &mut HashMap<String, Arc<QTensor>>,
        md: &GgufMetadata,
        q4: &Qwen4ExpMetadata,
        device: &Device,
    ) -> Result<(Arc<QTensor>, Qwen35QMatMul, HcMixModule, ImRopeConfig, u32)> {
        let embd_qt = tensors
            .remove("token_embd.weight")
            .context("missing token_embd.weight")?;
        let lm_head_qt = tensors.remove("output.weight");
        // With its own output matrix, the token table is only read a few
        // rows at a time: keep it packed on the host and off the CUDA device.
        let embedding = if device.is_cuda() && embd_qt.device().is_cuda() && lm_head_qt.is_some() {
            let storage = candle_core::quantized::QStorage::from_data(
                embd_qt.data()?,
                &Device::Cpu,
                embd_qt.dtype(),
            )?;
            Arc::new(QTensor::new(storage, embd_qt.shape().clone())?)
        } else {
            prepare_packed_embedding(Arc::clone(&embd_qt), device)?
        };
        let lm_head_qt = lm_head_qt.unwrap_or(embd_qt);
        let lm_head = Qwen35QMatMul::from_qtensor(lm_head_qt, device)?;

        let hc_head = HcMixModule::load(
            tensors,
            "output_hc_norm.weight",
            None,
            "output_hc_down.weight",
            None,
            "output_hc_up.weight",
            q4.hc_count,
            q4.hc_low_rank,
            md.hidden_dim,
            md.rms_norm_eps,
            device,
        )?;

        let rope_dims = if md.rope_dimension_count > 0 {
            md.rope_dimension_count
        } else {
            md.head_dim
        };
        let rope = ImRopeConfig::new(rope_dims, md.rope_theta, &md.rope_dimension_sections)?;
        let ple_fallback_token = q4
            .ple
            .as_ref()
            .map(|ple| {
                if ple.image_token_id != 0 {
                    ple.image_token_id
                } else {
                    ple.eos_token_id
                }
            })
            .unwrap_or(0);
        Ok((embedding, lm_head, hc_head, rope, ple_fallback_token))
    }

    /// Stream a solo Qwen4 (`qwen4exp`) stage one layer at a time from disk so
    /// the 3D MoE expert banks never coexist in CPU heap and device VRAM.
    pub fn from_streaming_gguf(
        gguf_path: &Path,
        range: LayerRange,
        device: &Device,
        quant_config: Option<Arc<TurboQuantConfig>>,
    ) -> Result<Self> {
        anyhow::ensure!(
            range.is_solo(),
            "Qwen4 (qwen4exp) requires a solo stage spanning all layers"
        );
        anyhow::ensure!(
            quant_config.is_none(),
            "Qwen4 QSA attention does not support TurboQuant KV compression"
        );
        Self::precompile_metal_kernels(device)?;

        let mut loader = Qwen4StreamingLoader::open(gguf_path)?;
        let md = loader.metadata().clone();
        anyhow::ensure!(
            range.total_layers == md.num_layers,
            "Layer range total_layers ({}) doesn't match model num_layers ({})",
            range.total_layers,
            md.num_layers
        );
        let q4 = md
            .qwen4exp
            .as_ref()
            .context("missing qwen4exp metadata block")?;
        let raw_source = loader.raw_source();

        let mut global_tensors = loader.load_global(device)?;
        let (embedding, lm_head, hc_head, rope, ple_fallback_token) =
            Self::build_global(&mut global_tensors, &md, q4, device)?;
        drop(global_tensors);

        let mut layers = Vec::with_capacity(md.num_layers);
        let mut shared_ple_table: Option<Arc<PleTable>> = None;
        for il in 0..md.num_layers {
            let mut layer_tensors = loader
                .load_layer(il, device)
                .with_context(|| format!("failed to stream Qwen4 layer {il}"))?;
            let layer = Self::build_layer(
                il,
                &mut layer_tensors,
                raw_source.as_ref(),
                &mut shared_ple_table,
                &md,
                q4,
                &rope,
                device,
            )?;
            drop(layer_tensors);
            layers.push(layer);
            #[cfg(target_os = "macos")]
            if device.is_metal() && (il + 1) % 8 == 0 {
                device.synchronize()?;
            }
        }
        #[cfg(target_os = "macos")]
        if device.is_metal() {
            device.synchronize()?;
        }

        tracing::info!(
            "Streamed Qwen4 stage ({} layers, lazy PLE={}) onto {:?}",
            md.num_layers,
            raw_source.is_some(),
            device,
        );

        Ok(Self {
            embedding,
            layers,
            hc_head,
            lm_head,
            rope,
            hc_count: q4.hc_count,
            hidden_dim: md.hidden_dim,
            num_layers: md.num_layers,
            vocab_size: md.vocab_size,
            kpool: q4.indexer_kpool,
            indexer_top_k: md.indexer_top_k,
            ple_fallback_token,
            device: device.clone(),
        })
    }

    /// Construct a solo Qwen4 (`qwen4exp`) stage from loaded GGUF tensors.
    pub fn from_stage_tensors(
        mut stage: StageTensors,
        quant_config: Option<Arc<TurboQuantConfig>>,
    ) -> Result<Self> {
        anyhow::ensure!(
            stage.range.is_solo(),
            "Qwen4 (qwen4exp) requires a solo stage spanning all layers"
        );
        anyhow::ensure!(
            quant_config.is_none(),
            "Qwen4 QSA attention does not support TurboQuant KV compression"
        );
        Self::precompile_metal_kernels(&stage.device)?;

        let md = &stage.metadata;
        let q4 = md
            .qwen4exp
            .as_ref()
            .context("missing qwen4exp metadata block")?;
        let device = stage.device.clone();
        let tensors = &mut stage.tensors;

        let (embedding, lm_head, hc_head, rope, ple_fallback_token) =
            Self::build_global(tensors, md, q4, &device)?;

        let mut layers = Vec::with_capacity(md.num_layers);
        let mut shared_ple_table: Option<Arc<PleTable>> = None;
        for il in 0..md.num_layers {
            layers.push(Self::build_layer(
                il,
                tensors,
                stage.raw_source.as_ref(),
                &mut shared_ple_table,
                md,
                q4,
                &rope,
                &device,
            )?);
        }

        Ok(Self {
            embedding,
            layers,
            hc_head,
            lm_head,
            rope,
            hc_count: q4.hc_count,
            hidden_dim: md.hidden_dim,
            num_layers: md.num_layers,
            vocab_size: md.vocab_size,
            kpool: q4.indexer_kpool,
            indexer_top_k: md.indexer_top_k,
            ple_fallback_token,
            device,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_impl(
        &self,
        input: StageInput,
        cache: &mut [Option<LayerCache>],
        seq_len: usize,
        start_pos: usize,
        layer_ids: &[usize],
        all_logits: bool,
        cache_only: bool,
    ) -> Result<(StageOutput, Vec<Tensor>)> {
        anyhow::ensure!(seq_len > 0, "Qwen4 forward requires at least one token");
        anyhow::ensure!(
            !cache.is_empty(),
            "Qwen4 cache slice must have at least one slot"
        );
        for &id in layer_ids {
            anyhow::ensure!(
                id < self.speculative_feature_limit(),
                "Qwen4 requested speculative feature {id} out of bounds (limit {})",
                self.speculative_feature_limit()
            );
        }

        let prof = profile_enabled();
        let t_embed_start = prof.then(|| sync_now(&self.device));
        let (inp_embd, positions, ple_tokens) = match input {
            StageInput::Tokens(tokens) => {
                anyhow::ensure!(
                    tokens.len() == seq_len,
                    "Qwen4 token count {} != seq_len {seq_len}",
                    tokens.len()
                );
                let emb = packed_embedding_rows(&self.embedding, &tokens, &self.device)?;
                (emb, None, tokens)
            }
            StageInput::Activations {
                tensor,
                bidirectional_spans,
                positions,
                tokens,
            } => {
                anyhow::ensure!(
                    bidirectional_spans.is_empty(),
                    "Qwen4 multimodal attention must remain causal"
                );
                let emb = match tensor.rank() {
                    2 => tensor,
                    3 => {
                        let (b, s, h) = tensor.dims3()?;
                        anyhow::ensure!(b == 1, "Qwen4 requires batch size 1");
                        tensor.reshape((s, h))?
                    }
                    r => anyhow::bail!("Qwen4 activations must have rank 2 or 3, got {r}"),
                };
                anyhow::ensure!(
                    emb.dims() == [seq_len, self.hidden_dim],
                    "Qwen4 activation shape {:?} != [{seq_len}, {}]",
                    emb.dims(),
                    self.hidden_dim
                );
                let row_tokens = match tokens {
                    Some(t) => {
                        anyhow::ensure!(
                            t.len() == seq_len,
                            "Qwen4 activation token metadata length {} != seq_len {seq_len}",
                            t.len()
                        );
                        t
                    }
                    None => {
                        anyhow::ensure!(
                            !self.layers.iter().any(|layer| layer.ple.is_some()),
                            "Qwen4 with PLE layers requires explicit token IDs on StageInput::Activations"
                        );
                        vec![self.ple_fallback_token; seq_len]
                    }
                };
                (emb.to_dtype(DType::F32)?, positions, row_tokens)
            }
        };

        let axis_positions = resolve_axis_positions(start_pos, seq_len, positions.as_ref())?;
        let (rope_cos, rope_sin) = self.rope.cos_sin_for_axes(&axis_positions, &self.device)?;

        for &id in layer_ids {
            anyhow::ensure!(
                id < self.layers.len() || id == self.num_layers || id == self.num_layers + 1,
                "Qwen4 failed to capture feature {id}"
            );
        }

        // Validate model-wide cache in slot 0 BEFORE taking it so preflight
        // errors never disturb the caller's live cache.
        match cache[0].as_ref() {
            Some(LayerCache::Qwen4(c)) => {
                anyhow::ensure!(
                    c.position == start_pos,
                    "Qwen4 cache position {} != requested start_pos {start_pos}",
                    c.position
                );
                anyhow::ensure!(
                    c.layers.len() == self.layers.len() && c.ple_states.len() == self.layers.len(),
                    "Qwen4 cache layer count ({}, {}) != stage layer count {}",
                    c.layers.len(),
                    c.ple_states.len(),
                    self.layers.len()
                );
            }
            None => {
                anyhow::ensure!(
                    start_pos == 0,
                    "Qwen4 cache position 0 != requested start_pos {start_pos}"
                );
            }
            Some(_) => anyhow::bail!("Qwen4 cache slot 0 holds another architecture's cache"),
        }

        let keep_speculative_snapshots = all_logits && seq_len > 1;
        // Take the live cache so DeltaNet Metal ping-pong scratch buffers stay
        // attached across passes. For multi-token / speculative passes (where
        // DeltaNet never mutates in-place anyway), hold a shallow COW rollback
        // checkpoint so any layer or head error restores `cache[0]` untouched.
        let had_cache = cache[0].is_some();
        let mut q4_cache = match cache[0].take() {
            Some(LayerCache::Qwen4(c)) => c,
            None => Box::new(Qwen4Cache::new(&self.layers)),
            Some(_) => unreachable!("validated above"),
        };
        let rollback: Option<Box<Qwen4Cache>> =
            if (keep_speculative_snapshots || seq_len > 1) && had_cache {
                match q4_cache.checkpoint() {
                    Ok(cp) => Some(Box::new(cp)),
                    Err(err) => {
                        cache[0] = Some(LayerCache::Qwen4(q4_cache));
                        return Err(err);
                    }
                }
            } else {
                None
            };

        let run_result: Result<(StageOutput, Vec<Tensor>)> = (|| {
            let pool_rope = if seq_len == 1
                && !keep_speculative_snapshots
                && self.device.is_cuda()
                && self.kpool > 0
                && (start_pos + 1).is_multiple_of(self.kpool)
            {
                let pool_idx = start_pos / self.kpool;
                let first_pos = q4_cache
                    .layers
                    .iter()
                    .find_map(|l| match l {
                        Qwen4LayerCache::Qsa(Some(c)) => c.idx_pos.get(pool_idx * self.kpool),
                        _ => None,
                    })
                    .unwrap_or(axis_positions[0]);
                Some(self.rope.cos_sin_for_axes(&[first_pos], &self.device)?)
            } else {
                None
            };

            if seq_len == 1 {
                // Segment 0 uploads `pool_rope` only on pool-completion steps, and
                // QSA layers switch from dense to sparse past the dense budget.
                let kpool = self.kpool.max(1);
                let sparse =
                    self.indexer_top_k > 0 && (start_pos + 1) / kpool > self.indexer_top_k / kpool;
                let pool_step = usize::from((start_pos + 1).is_multiple_of(kpool));
                crate::decode_step_variant(pool_step + if sparse { 2 } else { 0 });
            }

            // Initialize HC residual streams: repeat inp_embd across `hc_count` streams -> [T, hc, hidden].
            let mut res_hc = inp_embd
                .unsqueeze(1)?
                .broadcast_as((seq_len, self.hc_count, self.hidden_dim))?
                .contiguous()?;
            super::profiling::mark_region(&self.device, "q4.embed");
            if let Some(t0) = t_embed_start {
                let dt = sync_now(&self.device).duration_since(t0).as_nanos() as u64;
                profile_record(|p| {
                    p.calls += 1;
                    p.tokens += seq_len as u64;
                    p.embed_ns += dt;
                });
            }

            let mut captures: Vec<Option<Tensor>> = vec![None; layer_ids.len()];
            let record_capture = |id: usize, tensor: &Tensor, out: &mut [Option<Tensor>]| {
                for (slot, &wanted) in out.iter_mut().zip(layer_ids) {
                    if wanted == id {
                        *slot = Some(tensor.clone());
                    }
                }
            };
            // Feature `num_layers + 1` captures the raw input embeddings `inpL` for MTP.
            if layer_ids.contains(&(self.num_layers + 1)) {
                record_capture(self.num_layers + 1, &inp_embd, &mut captures);
            }

            // Cached normalization state carried from the previous block's post-combine.
            let mut pre_normed_attn: Option<HcPreState> = None;
            let last_layer = self.layers.len().saturating_sub(1);
            for (il, layer) in self.layers.iter().enumerate() {
                if seq_len == 1 {
                    crate::decode_layer_boundary(il);
                }
                if layer_ids.contains(&il) {
                    // DFlash2 reads `[T, hidden]` layer inputs as mean across HC streams.
                    let mean = res_hc.mean(1)?;
                    record_capture(il, &mean, &mut captures);
                }

                if let Some(ple) = &layer.ple {
                    pre_normed_attn = None;
                    let t0 = prof.then(|| sync_now(&self.device));
                    let ple_state = q4_cache.ple_states[il]
                        .as_mut()
                        .with_context(|| format!("missing Qwen4 PLE cache slot for layer {il}"))?;
                    let (updated, rb) = ple.forward(
                        &res_hc,
                        &ple_tokens,
                        &mut ple_state.prev_tokens,
                        &mut ple_state.conv_state,
                        &mut ple_state.conv_owner,
                        &mut ple_state.retired,
                        keep_speculative_snapshots,
                    )?;
                    res_hc = updated;
                    ple_state.rollback = rb;
                    super::profiling::mark_region(&self.device, "q4.ple");
                    if let Some(t0) = t0 {
                        let dt = sync_now(&self.device).duration_since(t0).as_nanos() as u64;
                        profile_record(|p| p.ple_ns += dt);
                    }
                }

                let t0 = prof.then(|| sync_now(&self.device));
                let (attn_in, attn_inject) = match pre_normed_attn.take() {
                    Some(HcPreState::Normed(xn, half)) => {
                        layer.hc_attn.forward_normed_half(&xn, half.as_ref())?
                    }
                    #[cfg(target_os = "macos")]
                    Some(HcPreState::PartSq(psq)) => {
                        match layer.hc_attn.try_forward_from_part_sq(&res_hc, &psq)? {
                            Some(out) => out,
                            None => layer.hc_attn.forward(&res_hc)?,
                        }
                    }
                    None => layer.hc_attn.forward(&res_hc)?,
                };
                let attn_inject = attn_inject.context("missing HC attention inject weights")?;
                super::profiling::mark_region(&self.device, "q4.hc_attn");
                let t1 = prof.then(|| sync_now(&self.device));
                let is_dn = matches!(&layer.mixer, TokenMixer::DeltaNet(_));
                #[cfg(target_os = "macos")]
                let attn_hc_target = Some(HcCombineTarget {
                    residual: &res_hc,
                    inject: &attn_inject,
                    want_part_sq: layer.hc_ffn.can_fuse_from_part_sq(seq_len),
                });
                let attn_out = match (&layer.mixer, &mut q4_cache.layers[il]) {
                    (TokenMixer::DeltaNet(dn), Qwen4LayerCache::DeltaNet(dn_cache)) => {
                        let out = dn.forward_hc(
                            &attn_in,
                            dn_cache,
                            keep_speculative_snapshots,
                            #[cfg(target_os = "macos")]
                            attn_hc_target,
                        )?;
                        super::profiling::mark_region(&self.device, "q4.deltanet");
                        out
                    }
                    (TokenMixer::Qsa(qsa), Qwen4LayerCache::Qsa(qsa_cache)) => {
                        let out = qsa.forward_hc(
                            &attn_in,
                            qsa_cache,
                            &axis_positions,
                            Some((&rope_cos, &rope_sin)),
                            pool_rope.as_ref().map(|(c, s)| (c, s)),
                            keep_speculative_snapshots,
                            #[cfg(target_os = "macos")]
                            attn_hc_target,
                        )?;
                        super::profiling::mark_region(&self.device, "q4.qsa");
                        out
                    }
                    _ => anyhow::bail!("Qwen4 layer {il} cache kind mismatch"),
                };
                let t2 = prof.then(|| sync_now(&self.device));
                let ffn_pre = match attn_out {
                    BlockOrHcOut::Dense(attn_out) => {
                        let (new_res, ffn_xn, ffn_half) = hc_combine_and_norm_half(
                            &res_hc,
                            &attn_out,
                            &attn_inject,
                            &layer.hc_ffn,
                        )?;
                        res_hc = new_res;
                        super::profiling::mark_region(&self.device, "q4.hc_acomb");
                        Some(HcPreState::Normed(ffn_xn, ffn_half))
                    }
                    #[cfg(target_os = "macos")]
                    BlockOrHcOut::Combined(new_res, opt_psq) => {
                        res_hc = new_res;
                        opt_psq.map(HcPreState::PartSq)
                    }
                };
                let t3 = prof.then(|| sync_now(&self.device));

                let (ffn_in, ffn_inject) = match ffn_pre {
                    Some(HcPreState::Normed(ffn_xn, ffn_half)) => layer
                        .hc_ffn
                        .forward_normed_half(&ffn_xn, ffn_half.as_ref())?,
                    #[cfg(target_os = "macos")]
                    Some(HcPreState::PartSq(psq)) => {
                        match layer.hc_ffn.try_forward_from_part_sq(&res_hc, &psq)? {
                            Some(out) => out,
                            None => layer.hc_ffn.forward(&res_hc)?,
                        }
                    }
                    None => layer.hc_ffn.forward(&res_hc)?,
                };
                let ffn_inject = ffn_inject.context("missing HC FFN inject weights")?;
                super::profiling::mark_region(&self.device, "q4.hc_ffn");
                let t4 = prof.then(|| sync_now(&self.device));
                #[cfg(target_os = "macos")]
                let ffn_hc_target = {
                    let want_part_sq = if il < last_layer && self.layers[il + 1].ple.is_none() {
                        self.layers[il + 1].hc_attn.can_fuse_from_part_sq(seq_len)
                    } else if il == last_layer && !cache_only && (all_logits || seq_len == 1) {
                        self.hc_head.can_fuse_from_part_sq(seq_len)
                    } else {
                        false
                    };
                    Some(HcCombineTarget {
                        residual: &res_hc,
                        inject: &ffn_inject,
                        want_part_sq,
                    })
                };
                let ffn_out = layer.ffn.forward_for_hc_combine(
                    &ffn_in,
                    #[cfg(target_os = "macos")]
                    ffn_hc_target,
                )?;
                super::profiling::mark_region(&self.device, "q4.moe");
                let t5 = prof.then(|| sync_now(&self.device));
                match ffn_out {
                    BlockOrHcOut::Dense(ffn_out) => {
                        if il < last_layer && self.layers[il + 1].ple.is_none() {
                            let (next_res, next_xn, next_half) = hc_combine_and_norm_half(
                                &res_hc,
                                &ffn_out,
                                &ffn_inject,
                                &self.layers[il + 1].hc_attn,
                            )?;
                            res_hc = next_res;
                            pre_normed_attn = Some(HcPreState::Normed(next_xn, next_half));
                        } else if il == last_layer && !cache_only && (all_logits || seq_len == 1) {
                            let (next_res, head_xn) =
                                hc_combine_and_norm(&res_hc, &ffn_out, &ffn_inject, &self.hc_head)?;
                            res_hc = next_res;
                            pre_normed_attn = Some(HcPreState::Normed(head_xn, None));
                        } else {
                            res_hc = hc_combine(&res_hc, &ffn_out, &ffn_inject)?;
                        }
                        super::profiling::mark_region(&self.device, "q4.hc_fcomb");
                    }
                    #[cfg(target_os = "macos")]
                    BlockOrHcOut::Combined(next_res, opt_psq) => {
                        res_hc = next_res;
                        pre_normed_attn = opt_psq.map(HcPreState::PartSq);
                    }
                }
                if let (Some(t0), Some(t1), Some(t2), Some(t3), Some(t4), Some(t5)) =
                    (t0, t1, t2, t3, t4, t5)
                {
                    let t6 = sync_now(&self.device);
                    profile_record(|p| {
                        p.hc_attn_ns += t1.duration_since(t0).as_nanos() as u64;
                        if is_dn {
                            p.deltanet_ns += t2.duration_since(t1).as_nanos() as u64;
                        } else {
                            p.qsa_ns += t2.duration_since(t1).as_nanos() as u64;
                        }
                        p.hc_attn_combine_ns += t3.duration_since(t2).as_nanos() as u64;
                        p.hc_ffn_ns += t4.duration_since(t3).as_nanos() as u64;
                        if !self.device.is_metal() {
                            // Metal times routing, experts and the shared expert inside the FFN.
                            p.moe_experts_ns += t5.duration_since(t4).as_nanos() as u64;
                        }
                        p.hc_ffn_combine_ns += t6.duration_since(t5).as_nanos() as u64;
                    });
                }
            }

            // Feature `num_layers` captures the wide trunk residual `[T, hc * hidden]` for MTP.
            if layer_ids.contains(&self.num_layers) {
                let flat_hc = res_hc.reshape((seq_len, self.hc_count * self.hidden_dim))?;
                record_capture(self.num_layers, &flat_hc, &mut captures);
            }

            let captured = captures
                .into_iter()
                .enumerate()
                .map(|(i, slot)| {
                    slot.with_context(|| {
                        format!("Qwen4 failed to capture feature {}", layer_ids[i])
                    })
                })
                .collect::<Result<Vec<_>>>()?;

            if cache_only {
                let dummy = Tensor::zeros((1, self.vocab_size), DType::F32, &self.device)?;
                return Ok((StageOutput::Logits(dummy), captured));
            }

            let t_head = prof.then(|| sync_now(&self.device));
            let (head_mixed, _) = match pre_normed_attn.take() {
                Some(HcPreState::Normed(head_xn, _)) => self.hc_head.forward_normed(&head_xn)?,
                #[cfg(target_os = "macos")]
                Some(HcPreState::PartSq(psq)) => {
                    match self.hc_head.try_forward_from_part_sq(&res_hc, &psq)? {
                        Some(out) => out,
                        None => self.hc_head.forward(&res_hc)?,
                    }
                }
                None => {
                    let head_res = if all_logits || seq_len == 1 {
                        res_hc
                    } else {
                        res_hc.narrow(0, seq_len - 1, 1)?.contiguous()?
                    };
                    self.hc_head.forward(&head_res)?
                }
            };
            let logits = {
                #[cfg(target_os = "macos")]
                if self.device.is_metal() && head_mixed.rank() == 2 {
                    let rows = head_mixed.dim(0)?;
                    if (1..=8).contains(&rows)
                        && let Some((w, out_dim, in_dim)) = self.lm_head.q8_0_weights()
                    {
                        super::qwen4_metal::q8_0_mv_multi(w, &head_mixed, out_dim, in_dim)?
                    } else if rows == 2 {
                        self.lm_head
                            .forward(&head_mixed.unsqueeze(0)?)?
                            .squeeze(0)?
                    } else {
                        self.lm_head.forward(&head_mixed)?
                    }
                } else {
                    self.lm_head.forward(&head_mixed)?
                }
                #[cfg(not(target_os = "macos"))]
                {
                    self.lm_head.forward(&head_mixed)?
                }
            };
            super::profiling::mark_region(&self.device, "q4.head_lm");
            if let Some(t0) = t_head {
                let dt = sync_now(&self.device).duration_since(t0).as_nanos() as u64;
                profile_record(|p| p.head_lm_ns += dt);
            }
            let logits = if all_logits {
                logits // [seq_len, vocab_size]
            } else {
                logits.squeeze(0)? // [vocab_size]
            };
            Ok((StageOutput::Logits(logits), captured))
        })();

        match run_result {
            Ok(out) => {
                // Drop rollback before publishing so DeltaNet's `initial_owner`
                // drops back to refcount 1 before `commit_speculative()`.
                drop(rollback);
                q4_cache.position += seq_len;
                cache[0] = Some(LayerCache::Qwen4(q4_cache));
                Ok(out)
            }
            Err(err) => {
                if let Some(cp) = rollback {
                    cache[0] = Some(LayerCache::Qwen4(cp));
                }
                Err(err)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_batched_lanes(
        &self,
        lane_tokens: &[&[u32]],
        caches: &mut [&mut [Option<LayerCache>]],
        positions: &[usize],
        mrope_deltas: &[Option<i64>],
        layer_ids: &[usize],
        keep_speculative_snapshots: bool,
        squeeze_single_row_logits: bool,
    ) -> Result<Vec<(Tensor, Vec<Tensor>)>> {
        let n_lanes = lane_tokens.len();
        anyhow::ensure!(
            n_lanes > 0,
            "Qwen4 batched forward requires at least one lane"
        );
        anyhow::ensure!(
            caches.len() == n_lanes && positions.len() == n_lanes && mrope_deltas.len() == n_lanes,
            "Qwen4 batched forward lane count mismatch"
        );
        let lane_rows: Vec<usize> = lane_tokens.iter().map(|t| t.len()).collect();
        anyhow::ensure!(
            lane_rows.iter().all(|&rows| rows > 0),
            "Qwen4 batched forward lanes must be non-empty"
        );
        let total_rows: usize = lane_rows.iter().sum();

        // Validate positions, axis schedules, and cache state before mutating
        // any session cache so preflight/validation failures stay clean.
        let mut lane_axis_positions: Vec<Vec<[u32; 3]>> = Vec::with_capacity(n_lanes);
        for (lane_idx, ((&rows, &start_pos), &delta)) in lane_rows
            .iter()
            .zip(positions.iter())
            .zip(mrope_deltas.iter())
            .enumerate()
        {
            anyhow::ensure!(
                !caches[lane_idx].is_empty(),
                "Qwen4 lane {lane_idx} cache slice is empty"
            );
            match &caches[lane_idx][0] {
                Some(LayerCache::Qwen4(c)) => {
                    anyhow::ensure!(
                        c.position == start_pos,
                        "Qwen4 lane {lane_idx} cache position {} != requested start_pos {start_pos}",
                        c.position
                    );
                    anyhow::ensure!(
                        c.layers.len() == self.layers.len()
                            && c.ple_states.len() == self.layers.len(),
                        "Qwen4 lane {lane_idx} cache layer count ({}, {}) != stage layer count {}",
                        c.layers.len(),
                        c.ple_states.len(),
                        self.layers.len()
                    );
                }
                None => {
                    anyhow::ensure!(
                        start_pos == 0,
                        "Qwen4 lane {lane_idx} empty cache requires start_pos 0, got {start_pos}"
                    );
                }
                Some(_) => {
                    anyhow::bail!(
                        "Qwen4 lane {lane_idx} cache slot 0 holds another architecture's cache"
                    );
                }
            }
            let axes = match delta {
                Some(d) => {
                    let pos = MropePositionIds::text_with_delta(start_pos, d, rows)?;
                    resolve_axis_positions(start_pos, rows, Some(&pos))?
                }
                None => resolve_axis_positions(start_pos, rows, None)?,
            };
            lane_axis_positions.push(axes);
        }

        let mut all_tokens: Vec<u32> = Vec::with_capacity(total_rows);
        for tokens in lane_tokens {
            all_tokens.extend_from_slice(tokens);
        }
        let mut all_axis_positions: Vec<[u32; 3]> = Vec::with_capacity(total_rows);
        for axes in &lane_axis_positions {
            all_axis_positions.extend_from_slice(axes);
        }

        let prof = profile_enabled();
        let t_embed_start = prof.then(|| sync_now(&self.device));
        let inp_embd = packed_embedding_rows(&self.embedding, &all_tokens, &self.device)?;
        let (all_rope_cos, all_rope_sin) = self
            .rope
            .cos_sin_for_axes(&all_axis_positions, &self.device)?;

        // Take live caches (preserving DeltaNet Metal ping-pong scratch buffers)
        // while keeping shallow COW rollback checkpoints so any mid-batch or
        // head error restores every lane's cache untouched.
        let mut rollbacks: Vec<Option<Box<Qwen4Cache>>> = Vec::with_capacity(n_lanes);
        for cache in caches.iter() {
            match cache[0].as_ref() {
                Some(LayerCache::Qwen4(c)) => rollbacks.push(Some(Box::new(c.checkpoint()?))),
                None => rollbacks.push(None),
                Some(_) => unreachable!("validated above"),
            }
        }
        let mut q4_caches: Vec<Box<Qwen4Cache>> = caches
            .iter_mut()
            .map(|cache| match cache[0].take() {
                Some(LayerCache::Qwen4(c)) => c,
                None => Box::new(Qwen4Cache::new(&self.layers)),
                Some(_) => unreachable!("validated above"),
            })
            .collect();

        let run_result: Result<Vec<(Tensor, Vec<Tensor>)>> = (|| {
            let mut res_hc = inp_embd
                .unsqueeze(1)?
                .broadcast_as((total_rows, self.hc_count, self.hidden_dim))?
                .contiguous()?;
            super::profiling::mark_region(&self.device, "q4.embed");
            if let Some(t0) = t_embed_start {
                let dt = sync_now(&self.device).duration_since(t0).as_nanos() as u64;
                profile_record(|p| {
                    p.calls += 1;
                    p.tokens += total_rows as u64;
                    p.embed_ns += dt;
                });
            }

            let mut lane_captures: Vec<Vec<Option<Tensor>>> =
                (0..n_lanes).map(|_| vec![None; layer_ids.len()]).collect();
            let record_batched_capture =
                |id: usize, tensor: &Tensor, out: &mut [Vec<Option<Tensor>>]| -> Result<()> {
                    if !layer_ids.contains(&id) {
                        return Ok(());
                    }
                    let mut offset = 0usize;
                    for (lane_idx, &rows) in lane_rows.iter().enumerate() {
                        let slice = tensor.narrow(0, offset, rows)?.contiguous()?;
                        offset += rows;
                        for (slot, &wanted) in out[lane_idx].iter_mut().zip(layer_ids) {
                            if wanted == id {
                                *slot = Some(slice.clone());
                            }
                        }
                    }
                    Ok(())
                };
            record_batched_capture(self.num_layers + 1, &inp_embd, &mut lane_captures)?;

            let lane_pos_slices: Vec<&[[u32; 3]]> =
                lane_axis_positions.iter().map(Vec::as_slice).collect();

            let mut pre_normed_attn: Option<HcPreState> = None;
            let last_layer = self.layers.len().saturating_sub(1);
            for (il, layer) in self.layers.iter().enumerate() {
                if layer_ids.contains(&il) {
                    let mean = res_hc.mean(1)?;
                    record_batched_capture(il, &mean, &mut lane_captures)?;
                }

                if let Some(ple) = &layer.ple {
                    pre_normed_attn = None;
                    let t0 = prof.then(|| sync_now(&self.device));
                    let mut ple_states: Vec<&mut PleLayerState> =
                        q4_caches
                            .iter_mut()
                            .enumerate()
                            .map(|(lane_idx, c)| {
                                c.ple_states[il].as_mut().with_context(|| {
                            format!("missing Qwen4 PLE cache slot for lane {lane_idx} layer {il}")
                        })
                            })
                            .collect::<Result<_>>()?;
                    res_hc = ple.forward_batch(
                        &res_hc,
                        lane_tokens,
                        &mut ple_states,
                        keep_speculative_snapshots,
                    )?;
                    super::profiling::mark_region(&self.device, "q4.ple");
                    if let Some(t0) = t0 {
                        let dt = sync_now(&self.device).duration_since(t0).as_nanos() as u64;
                        profile_record(|p| p.ple_ns += dt);
                    }
                }

                let t0 = prof.then(|| sync_now(&self.device));
                let (attn_in, attn_inject) = match pre_normed_attn.take() {
                    Some(HcPreState::Normed(xn, half)) => {
                        layer.hc_attn.forward_normed_half(&xn, half.as_ref())?
                    }
                    #[cfg(target_os = "macos")]
                    Some(HcPreState::PartSq(psq)) => {
                        match layer.hc_attn.try_forward_from_part_sq(&res_hc, &psq)? {
                            Some(out) => out,
                            None => layer.hc_attn.forward(&res_hc)?,
                        }
                    }
                    None => layer.hc_attn.forward(&res_hc)?,
                };
                let attn_inject = attn_inject.context("missing HC attention inject weights")?;
                super::profiling::mark_region(&self.device, "q4.hc_attn");
                let t1 = prof.then(|| sync_now(&self.device));
                let is_dn = matches!(&layer.mixer, TokenMixer::DeltaNet(_));
                #[cfg(target_os = "macos")]
                let attn_hc_target = Some(HcCombineTarget {
                    residual: &res_hc,
                    inject: &attn_inject,
                    want_part_sq: layer.hc_ffn.can_fuse_from_part_sq(total_rows),
                });
                let attn_out = match &layer.mixer {
                    TokenMixer::DeltaNet(dn) => {
                        let mut dn_slots: Vec<&mut Qwen4DeltaNetLayerCache> = q4_caches
                            .iter_mut()
                            .enumerate()
                            .map(|(lane_idx, c)| match &mut c.layers[il] {
                                Qwen4LayerCache::DeltaNet(slot) => Ok(slot),
                                _ => anyhow::bail!(
                                    "Qwen4 lane {lane_idx} layer {il} cache kind mismatch"
                                ),
                            })
                            .collect::<Result<_>>()?;
                        let out = dn.forward_batch_hc(
                            &attn_in,
                            &lane_rows,
                            &mut dn_slots,
                            keep_speculative_snapshots,
                            #[cfg(target_os = "macos")]
                            attn_hc_target,
                        )?;
                        super::profiling::mark_region(&self.device, "q4.deltanet");
                        out
                    }
                    TokenMixer::Qsa(qsa) => {
                        let mut qsa_caches: Vec<&mut Option<QsaLayerCache>> = q4_caches
                            .iter_mut()
                            .enumerate()
                            .map(|(lane_idx, c)| match &mut c.layers[il] {
                                Qwen4LayerCache::Qsa(slot) => Ok(slot),
                                _ => anyhow::bail!(
                                    "Qwen4 lane {lane_idx} layer {il} cache kind mismatch"
                                ),
                            })
                            .collect::<Result<_>>()?;
                        let out = qsa.forward_batch_hc(
                            &attn_in,
                            &lane_rows,
                            &mut qsa_caches,
                            &lane_pos_slices,
                            (&all_rope_cos, &all_rope_sin),
                            keep_speculative_snapshots,
                            #[cfg(target_os = "macos")]
                            attn_hc_target,
                        )?;
                        super::profiling::mark_region(&self.device, "q4.qsa");
                        out
                    }
                };
                let t2 = prof.then(|| sync_now(&self.device));
                let ffn_pre = match attn_out {
                    BlockOrHcOut::Dense(attn_out) => {
                        let (new_res, ffn_xn, ffn_half) = hc_combine_and_norm_half(
                            &res_hc,
                            &attn_out,
                            &attn_inject,
                            &layer.hc_ffn,
                        )?;
                        res_hc = new_res;
                        super::profiling::mark_region(&self.device, "q4.hc_acomb");
                        Some(HcPreState::Normed(ffn_xn, ffn_half))
                    }
                    #[cfg(target_os = "macos")]
                    BlockOrHcOut::Combined(new_res, opt_psq) => {
                        res_hc = new_res;
                        opt_psq.map(HcPreState::PartSq)
                    }
                };
                let t3 = prof.then(|| sync_now(&self.device));

                let (ffn_in, ffn_inject) = match ffn_pre {
                    Some(HcPreState::Normed(ffn_xn, ffn_half)) => layer
                        .hc_ffn
                        .forward_normed_half(&ffn_xn, ffn_half.as_ref())?,
                    #[cfg(target_os = "macos")]
                    Some(HcPreState::PartSq(psq)) => {
                        match layer.hc_ffn.try_forward_from_part_sq(&res_hc, &psq)? {
                            Some(out) => out,
                            None => layer.hc_ffn.forward(&res_hc)?,
                        }
                    }
                    None => layer.hc_ffn.forward(&res_hc)?,
                };
                let ffn_inject = ffn_inject.context("missing HC FFN inject weights")?;
                super::profiling::mark_region(&self.device, "q4.hc_ffn");
                let t4 = prof.then(|| sync_now(&self.device));
                #[cfg(target_os = "macos")]
                let ffn_hc_target = {
                    let want_part_sq = if il < last_layer && self.layers[il + 1].ple.is_none() {
                        self.layers[il + 1]
                            .hc_attn
                            .can_fuse_from_part_sq(total_rows)
                    } else if il == last_layer {
                        self.hc_head.can_fuse_from_part_sq(total_rows)
                    } else {
                        false
                    };
                    Some(HcCombineTarget {
                        residual: &res_hc,
                        inject: &ffn_inject,
                        want_part_sq,
                    })
                };
                let ffn_out = layer.ffn.forward_for_hc_combine(
                    &ffn_in,
                    #[cfg(target_os = "macos")]
                    ffn_hc_target,
                )?;
                super::profiling::mark_region(&self.device, "q4.moe");
                let t5 = prof.then(|| sync_now(&self.device));
                match ffn_out {
                    BlockOrHcOut::Dense(ffn_out) => {
                        if il < last_layer && self.layers[il + 1].ple.is_none() {
                            let (next_res, next_xn, next_half) = hc_combine_and_norm_half(
                                &res_hc,
                                &ffn_out,
                                &ffn_inject,
                                &self.layers[il + 1].hc_attn,
                            )?;
                            res_hc = next_res;
                            pre_normed_attn = Some(HcPreState::Normed(next_xn, next_half));
                        } else if il == last_layer {
                            let (next_res, head_xn) =
                                hc_combine_and_norm(&res_hc, &ffn_out, &ffn_inject, &self.hc_head)?;
                            res_hc = next_res;
                            pre_normed_attn = Some(HcPreState::Normed(head_xn, None));
                        } else {
                            res_hc = hc_combine(&res_hc, &ffn_out, &ffn_inject)?;
                        }
                        super::profiling::mark_region(&self.device, "q4.hc_fcomb");
                    }
                    #[cfg(target_os = "macos")]
                    BlockOrHcOut::Combined(next_res, opt_psq) => {
                        res_hc = next_res;
                        pre_normed_attn = opt_psq.map(HcPreState::PartSq);
                    }
                }
                if let (Some(t0), Some(t1), Some(t2), Some(t3), Some(t4), Some(t5)) =
                    (t0, t1, t2, t3, t4, t5)
                {
                    let t6 = sync_now(&self.device);
                    profile_record(|p| {
                        p.hc_attn_ns += t1.duration_since(t0).as_nanos() as u64;
                        if is_dn {
                            p.deltanet_ns += t2.duration_since(t1).as_nanos() as u64;
                        } else {
                            p.qsa_ns += t2.duration_since(t1).as_nanos() as u64;
                        }
                        p.hc_attn_combine_ns += t3.duration_since(t2).as_nanos() as u64;
                        p.hc_ffn_ns += t4.duration_since(t3).as_nanos() as u64;
                        if !self.device.is_metal() {
                            p.moe_experts_ns += t5.duration_since(t4).as_nanos() as u64;
                        }
                        p.hc_ffn_combine_ns += t6.duration_since(t5).as_nanos() as u64;
                    });
                }
            }

            if layer_ids.contains(&self.num_layers) {
                let flat_hc = res_hc.reshape((total_rows, self.hc_count * self.hidden_dim))?;
                record_batched_capture(self.num_layers, &flat_hc, &mut lane_captures)?;
            }

            let t_head = prof.then(|| sync_now(&self.device));
            let (head_mixed, _) = match pre_normed_attn.take() {
                Some(HcPreState::Normed(head_xn, _)) => self.hc_head.forward_normed(&head_xn)?,
                #[cfg(target_os = "macos")]
                Some(HcPreState::PartSq(psq)) => {
                    match self.hc_head.try_forward_from_part_sq(&res_hc, &psq)? {
                        Some(out) => out,
                        None => self.hc_head.forward(&res_hc)?,
                    }
                }
                None => self.hc_head.forward(&res_hc)?,
            };
            let all_logits = {
                #[cfg(target_os = "macos")]
                if self.device.is_metal() && head_mixed.rank() == 2 {
                    let rows = head_mixed.dim(0)?;
                    if (1..=8).contains(&rows)
                        && let Some((w, out_dim, in_dim)) = self.lm_head.q8_0_weights()
                    {
                        super::qwen4_metal::q8_0_mv_multi(w, &head_mixed, out_dim, in_dim)?
                    } else if rows == 2 {
                        self.lm_head
                            .forward(&head_mixed.unsqueeze(0)?)?
                            .squeeze(0)?
                    } else {
                        self.lm_head.forward(&head_mixed)?
                    }
                } else {
                    self.lm_head.forward(&head_mixed)?
                }
                #[cfg(not(target_os = "macos"))]
                {
                    self.lm_head.forward(&head_mixed)?
                }
            };
            super::profiling::mark_region(&self.device, "q4.head_lm");
            if let Some(t0) = t_head {
                let dt = sync_now(&self.device).duration_since(t0).as_nanos() as u64;
                profile_record(|p| p.head_lm_ns += dt);
            }

            let mut results = Vec::with_capacity(n_lanes);
            let mut offset = 0usize;
            for (lane_idx, (&rows, captures)) in lane_rows.iter().zip(lane_captures).enumerate() {
                let lane_logits = all_logits.narrow(0, offset, rows)?.contiguous()?;
                offset += rows;
                let lane_logits = if squeeze_single_row_logits && rows == 1 {
                    lane_logits.squeeze(0)?
                } else {
                    lane_logits
                };
                let captured = captures
                    .into_iter()
                    .enumerate()
                    .map(|(i, slot)| {
                        slot.with_context(|| {
                            format!(
                                "Qwen4 lane {lane_idx} failed to capture feature {}",
                                layer_ids[i]
                            )
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                results.push((lane_logits, captured));
            }
            Ok(results)
        })();

        match run_result {
            Ok(results) => {
                drop(rollbacks);
                for ((mut q4_cache, cache_slot), &rows) in q4_caches
                    .into_iter()
                    .zip(caches.iter_mut())
                    .zip(lane_rows.iter())
                {
                    q4_cache.position += rows;
                    cache_slot[0] = Some(LayerCache::Qwen4(q4_cache));
                }
                Ok(results)
            }
            Err(err) => {
                for (rollback, cache_slot) in rollbacks.into_iter().zip(caches.iter_mut()) {
                    cache_slot[0] = rollback.map(LayerCache::Qwen4);
                }
                Err(err)
            }
        }
    }
}

fn exact_elem_bytes(dimensions: &[usize], elem_bytes: usize) -> Result<usize> {
    dimensions.iter().try_fold(elem_bytes, |bytes, &dim| {
        bytes
            .checked_mul(dim)
            .context("Qwen4 fixed request state size overflow")
    })
}

fn qwen4_metal_prefill_scratch_bytes_per_row(
    hidden_dim: usize,
    hc_count: usize,
    num_layers: usize,
) -> usize {
    if hidden_dim == 0 || num_layers == 0 {
        return 0;
    }
    const REFERENCE_HIDDEN_DIM: usize = 5120;
    const REFERENCE_TOTAL_BYTES_PER_ROW: usize = 1 << 20;
    const REFERENCE_CAPTURE_BYTES_PER_ROW: usize = 5 * REFERENCE_HIDDEN_DIM * 4;
    const REFERENCE_WORKING_BYTES_PER_ROW: usize =
        REFERENCE_TOTAL_BYTES_PER_ROW - REFERENCE_CAPTURE_BYTES_PER_ROW;

    let effective_hidden = hidden_dim.saturating_mul(hc_count.max(1).div_ceil(2));
    let working_bytes = ((REFERENCE_WORKING_BYTES_PER_ROW as u128) * (effective_hidden as u128))
        .div_ceil(REFERENCE_HIDDEN_DIM as u128);
    let capture_streams = hc_count.saturating_add(1).max(num_layers.min(5));
    let capture_bytes =
        (capture_streams as u128) * (hidden_dim as u128) * (std::mem::size_of::<f32>() as u128);
    usize::try_from(working_bytes.saturating_add(capture_bytes)).unwrap_or(usize::MAX)
}

/// Activation scratch one uncontended prefill pass may hold: 512 MiB, or
/// 1/64 of the memory Metal recommends for this device where that is more.
fn qwen4_metal_prefill_scratch_target_bytes(device: &Device) -> usize {
    const FLOOR_BYTES: usize = 512 << 20;
    #[cfg(target_os = "macos")]
    if let Ok(metal) = device.as_metal_device() {
        return FLOOR_BYTES.max(metal.device().recommended_max_working_set_size() / 64);
    }
    #[cfg(not(target_os = "macos"))]
    let _ = device;
    FLOOR_BYTES
}

impl ModelArchitecture for Qwen4ExpStage {
    /// A pass reads every routed expert's weights once whatever its length,
    /// so longer passes spread that cost over more rows: 2048 rows measured
    /// +31% over 512 and 1024 rows +22% on ordinary text.
    fn uncontended_prefill_chunk_tokens(&self) -> usize {
        if !self.device.is_metal() {
            return 512;
        }
        let per_row = qwen4_metal_prefill_scratch_bytes_per_row(
            self.hidden_dim,
            self.hc_count,
            self.num_layers,
        );
        if per_row == 0 {
            return 512;
        }
        let budget_rows = qwen4_metal_prefill_scratch_target_bytes(&self.device) / per_row;
        [2048, 1024, 512, 256]
            .into_iter()
            .find(|&rows| budget_rows >= rows)
            .unwrap_or(128)
    }

    fn prefill_scratch_bytes_per_row(&self) -> usize {
        if self.device.is_metal() {
            qwen4_metal_prefill_scratch_bytes_per_row(
                self.hidden_dim,
                self.hc_count,
                self.num_layers,
            )
        } else {
            0
        }
    }

    fn decode_batch_uses_packed_cache(&self) -> bool {
        false
    }

    fn supports_decode_batch(&self) -> bool {
        true
    }

    fn supports_speculative_batch(&self) -> bool {
        true
    }

    fn supports_mrope_batch(&self) -> bool {
        true
    }

    fn forward_decode_batch(
        &self,
        tokens: &[u32],
        caches: &mut [&mut [Option<LayerCache>]],
        batch_cache: &mut [Option<LayerCache>],
        positions: &[usize],
    ) -> Result<Vec<Tensor>> {
        let mrope_deltas = vec![None; tokens.len()];
        self.forward_decode_batch_with_mrope(tokens, caches, batch_cache, positions, &mrope_deltas)
    }

    fn forward_decode_batch_with_mrope(
        &self,
        tokens: &[u32],
        caches: &mut [&mut [Option<LayerCache>]],
        _batch_cache: &mut [Option<LayerCache>],
        positions: &[usize],
        mrope_deltas: &[Option<i64>],
    ) -> Result<Vec<Tensor>> {
        let lane_tokens: Vec<&[u32]> = tokens.iter().map(std::slice::from_ref).collect();
        let outputs = self.forward_batched_lanes(
            &lane_tokens,
            caches,
            positions,
            mrope_deltas,
            &[],
            false,
            true,
        )?;
        Ok(outputs.into_iter().map(|(logits, _)| logits).collect())
    }

    fn forward_decode_batch_with_captures(
        &self,
        tokens: &[u32],
        caches: &mut [&mut [Option<LayerCache>]],
        _batch_cache: &mut [Option<LayerCache>],
        positions: &[usize],
        mrope_deltas: &[Option<i64>],
        layer_ids: &[usize],
    ) -> Result<Vec<(Tensor, Vec<Tensor>)>> {
        let lane_tokens: Vec<&[u32]> = tokens.iter().map(std::slice::from_ref).collect();
        self.forward_batched_lanes(
            &lane_tokens,
            caches,
            positions,
            mrope_deltas,
            layer_ids,
            false,
            true,
        )
    }

    fn forward_speculative_batch(
        &self,
        inputs: &[Vec<u32>],
        caches: &mut [&mut [Option<LayerCache>]],
        positions: &[usize],
        layer_ids: &[usize],
    ) -> Result<Vec<SpeculativeBatchOutput>> {
        let mrope_deltas = vec![None; inputs.len()];
        self.forward_speculative_batch_with_mrope(
            inputs,
            caches,
            positions,
            &mrope_deltas,
            layer_ids,
        )
    }

    fn forward_speculative_batch_with_mrope(
        &self,
        inputs: &[Vec<u32>],
        caches: &mut [&mut [Option<LayerCache>]],
        positions: &[usize],
        mrope_deltas: &[Option<i64>],
        layer_ids: &[usize],
    ) -> Result<Vec<SpeculativeBatchOutput>> {
        let lane_tokens: Vec<&[u32]> = inputs.iter().map(Vec::as_slice).collect();
        let outputs = self.forward_batched_lanes(
            &lane_tokens,
            caches,
            positions,
            mrope_deltas,
            layer_ids,
            true,
            false,
        )?;
        Ok(outputs
            .into_iter()
            .map(|(logits, captures)| SpeculativeBatchOutput { logits, captures })
            .collect())
    }

    fn fixed_cache_bytes(&self, verification_rows: usize) -> Result<usize> {
        let mut total = 0usize;
        for layer in &self.layers {
            match &layer.mixer {
                TokenMixer::DeltaNet(dn) => {
                    let recurrent = exact_elem_bytes(
                        &[dn.num_v_heads, dn.key_head_dim, dn.value_head_dim],
                        std::mem::size_of::<f32>(),
                    )?;
                    let convolution = exact_elem_bytes(
                        &[dn.conv_dim, dn.conv_kernel],
                        std::mem::size_of::<f32>(),
                    )?;
                    let copies = if verification_rows == 0 {
                        1
                    } else if self.device.is_metal()
                        && dn.conv_kernel <= 8
                        && dn.key_head_dim <= 256
                    {
                        2
                    } else {
                        verification_rows
                            .checked_add(2)
                            .context("Qwen4 verification state count overflow")?
                    };
                    let replay_bytes = if verification_rows > 0 && copies == 2 {
                        [
                            vec![verification_rows, dn.conv_dim],
                            vec![verification_rows, dn.num_v_heads, dn.key_head_dim],
                            vec![verification_rows, dn.num_v_heads, dn.value_head_dim],
                            vec![verification_rows, dn.num_v_heads],
                        ]
                        .iter()
                        .try_fold(0usize, |acc, dims| {
                            exact_elem_bytes(dims, std::mem::size_of::<f32>())?
                                .checked_add(acc)
                                .context("Qwen4 DeltaNet replay state size overflow")
                        })?
                    } else {
                        0
                    };
                    let layer_bytes = recurrent
                        .checked_add(convolution)
                        .and_then(|bytes| bytes.checked_mul(copies))
                        .and_then(|bytes| bytes.checked_add(replay_bytes))
                        .context("Qwen4 DeltaNet fixed request state size overflow")?;
                    total = total
                        .checked_add(layer_bytes)
                        .context("Qwen4 fixed request state size overflow")?;
                }
                TokenMixer::Qsa(qsa) => {
                    if let Some(idx) = &qsa.indexer {
                        let tail_rows = idx.compress_ratio.saturating_sub(1);
                        let tail_bytes = exact_elem_bytes(
                            &[tail_rows, idx.head_dim],
                            std::mem::size_of::<f16>(),
                        )?;
                        let rollback_bytes = if verification_rows > 0 {
                            exact_elem_bytes(
                                &[tail_rows.saturating_add(verification_rows), idx.head_dim],
                                std::mem::size_of::<f16>(),
                            )?
                        } else {
                            0
                        };
                        total = total
                            .checked_add(tail_bytes)
                            .and_then(|b| b.checked_add(rollback_bytes))
                            .context("Qwen4 QSA fixed request state size overflow")?;
                    }
                }
            }
            if let Some(ple) = &layer.ple {
                let hist = ple.conv_hist_cols();
                let base_ple = exact_elem_bytes(
                    &[self.hc_count, self.hidden_dim, hist],
                    std::mem::size_of::<f32>(),
                )?;
                let rollback_ple = if verification_rows > 0 {
                    exact_elem_bytes(
                        &[
                            self.hc_count,
                            self.hidden_dim,
                            hist.saturating_add(verification_rows),
                        ],
                        std::mem::size_of::<f32>(),
                    )?
                } else {
                    0
                };
                total = total
                    .checked_add(base_ple)
                    .and_then(|b| b.checked_add(rollback_ple))
                    .context("Qwen4 PLE fixed request state size overflow")?;
            }
        }
        Ok(total)
    }

    fn forward(
        &self,
        input: StageInput,
        cache: &mut [Option<LayerCache>],
        seq_len: usize,
        start_pos: usize,
    ) -> Result<StageOutput> {
        self.forward_impl(input, cache, seq_len, start_pos, &[], false, false)
            .map(|(out, _)| out)
    }

    fn forward_prefill_cache_only(
        &self,
        input: StageInput,
        cache: &mut [Option<LayerCache>],
        seq_len: usize,
        start_pos: usize,
    ) -> Result<StageOutput> {
        self.forward_impl(input, cache, seq_len, start_pos, &[], false, true)
            .map(|(out, _)| out)
    }

    fn forward_with_layer_inputs(
        &self,
        input: StageInput,
        cache: &mut [Option<LayerCache>],
        seq_len: usize,
        start_pos: usize,
        layer_ids: &[usize],
        all_logits: bool,
    ) -> Result<(StageOutput, Vec<Tensor>)> {
        self.forward_impl(
            input, cache, seq_len, start_pos, layer_ids, all_logits, false,
        )
    }

    fn speculative_shared_weights(&self) -> Option<SpeculativeSharedWeights> {
        Some(SpeculativeSharedWeights {
            token_embedding: Arc::clone(&self.embedding),
            output: self.lm_head.clone(),
        })
    }

    fn speculative_feature_limit(&self) -> usize {
        // 0..num_layers: HC stream mean per layer (DFlash2)
        // num_layers: final wide trunk residual `[T, hc * hidden]` (MTP)
        // num_layers + 1: raw input embeddings `[T, hidden]` (MTP)
        self.num_layers + 2
    }

    fn speculative_embed_normed(&self, tokens: &[u32]) -> Result<Tensor> {
        packed_embedding_rows(&self.embedding, tokens, &self.device)
    }

    fn speculative_output_head(&self, rows: &Tensor) -> Result<Tensor> {
        #[cfg(target_os = "macos")]
        if self.device.is_metal() && rows.rank() == 2 {
            let n_rows = rows.dim(0)?;
            if (1..=8).contains(&n_rows)
                && let Some((w, out_dim, in_dim)) = self.lm_head.q8_0_weights()
            {
                return super::qwen4_metal::q8_0_mv_multi(w, rows, out_dim, in_dim)
                    .map_err(Into::into);
            } else if n_rows == 2 {
                return self
                    .lm_head
                    .forward(&rows.unsqueeze(0)?)?
                    .squeeze(0)
                    .map_err(Into::into);
            }
        }
        self.lm_head.forward(rows)
    }

    fn embed_tokens(&self, tokens: &[u32]) -> Result<Tensor> {
        packed_embedding_rows(&self.embedding, tokens, &self.device)
    }

    fn family(&self) -> &str {
        "qwen4exp"
    }

    fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    fn layer_count(&self) -> usize {
        self.num_layers
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PipelineStage;
    use crate::architectures::MropePositionIds;
    use crate::continuous::GenerationSession;
    use crate::gguf_loader::{LayerRange, load_stage_tensors};
    use crate::sampling::SamplingParams;
    use candle_core::quantized::{GgmlDType, QTensor, gguf_file};
    use std::path::Path;

    const SYNTH_LAYERS: usize = 4;
    const SYNTH_HIDDEN: usize = 32;
    const SYNTH_VOCAB: usize = 64;
    const SYNTH_HC: usize = 4;
    const SYNTH_HC_LR: usize = 32;
    const SYNTH_HC_DIM: usize = SYNTH_HC * SYNTH_HIDDEN;
    const SYNTH_HEADS: usize = 2;
    const SYNTH_KV_HEADS: usize = 2;
    const SYNTH_HEAD_DIM: usize = 16;
    const SYNTH_ROPE_DIMS: usize = 8;
    const SYNTH_IDX_HEADS: usize = 2;
    const SYNTH_IDX_DIM: usize = 16;
    const SYNTH_IDX_TOPK: usize = 4;
    const SYNTH_IDX_KPOOL: usize = 2;
    const SYNTH_SSM_CONV: usize = 4;
    const SYNTH_SSM_STATE: usize = 16;
    const SYNTH_SSM_GROUPS: usize = 2;
    const SYNTH_SSM_VHEADS: usize = 4;
    const SYNTH_SSM_INNER: usize = SYNTH_SSM_STATE * SYNTH_SSM_VHEADS;
    const SYNTH_EXPERTS: usize = 4;
    const SYNTH_EXPERTS_USED: usize = 2;
    const SYNTH_EXPERT_FFN: usize = 32;
    const SYNTH_PLE_NGRAM: usize = 3;
    const SYNTH_PLE_HPN: usize = 2;
    const SYNTH_PLE_HEADS: usize = (SYNTH_PLE_NGRAM - 1) * SYNTH_PLE_HPN;
    const SYNTH_PLE_HDIM: usize = 32;
    const SYNTH_PLE_EMBED: usize = SYNTH_PLE_HEADS * SYNTH_PLE_HDIM;
    const SYNTH_PLE_CONV: usize = 4;
    const SYNTH_EOS: u32 = 62;
    const SYNTH_IMG: u32 = 63;

    fn synth_qtensor(dims: &[usize], seed: f32, scale: f32, dtype: GgmlDType) -> Result<QTensor> {
        let n: usize = dims.iter().product();
        let vals: Vec<f32> = (0..n)
            .map(|i| {
                let x = (i as f32) * 0.173 + seed * 1.91;
                (x.sin() * 0.7 + (x * 0.37).cos() * 0.3) * scale
            })
            .collect();
        let t = Tensor::from_vec(vals, dims, &Device::Cpu)?;
        Ok(QTensor::quantize(&t, dtype)?)
    }

    fn synth_const_qtensor(dims: &[usize], val: f32, dtype: GgmlDType) -> Result<QTensor> {
        let n: usize = dims.iter().product();
        let t = Tensor::from_vec(vec![val; n], dims, &Device::Cpu)?;
        Ok(QTensor::quantize(&t, dtype)?)
    }

    fn synth_metadata(block_count: usize, nextn: usize) -> Vec<(&'static str, gguf_file::Value)> {
        use gguf_file::Value;
        let mut compress_ratios: Vec<Value> = (0..SYNTH_LAYERS)
            .map(|il| {
                Value::U32(if (il + 1) % 4 == 0 {
                    SYNTH_IDX_KPOOL as u32
                } else {
                    0
                })
            })
            .collect();
        for _ in 0..nextn {
            compress_ratios.push(Value::U32(SYNTH_IDX_KPOOL as u32));
        }
        let tokens: Vec<Value> = (0..SYNTH_VOCAB)
            .map(|i| Value::String(format!("tok_{i}")))
            .collect();
        vec![
            ("general.architecture", Value::String("qwen4exp".into())),
            ("qwen4exp.block_count", Value::U32(block_count as u32)),
            ("qwen4exp.nextn_predict_layers", Value::U32(nextn as u32)),
            ("qwen4exp.embedding_length", Value::U32(SYNTH_HIDDEN as u32)),
            ("qwen4exp.context_length", Value::U32(4096)),
            (
                "qwen4exp.attention.head_count",
                Value::U32(SYNTH_HEADS as u32),
            ),
            (
                "qwen4exp.attention.head_count_kv",
                Value::U32(SYNTH_KV_HEADS as u32),
            ),
            (
                "qwen4exp.attention.key_length",
                Value::U32(SYNTH_HEAD_DIM as u32),
            ),
            (
                "qwen4exp.attention.value_length",
                Value::U32(SYNTH_HEAD_DIM as u32),
            ),
            (
                "qwen4exp.attention.layer_norm_rms_epsilon",
                Value::F32(1e-6),
            ),
            ("qwen4exp.full_attention_interval", Value::U32(4)),
            (
                "qwen4exp.rope.dimension_count",
                Value::U32(SYNTH_ROPE_DIMS as u32),
            ),
            ("qwen4exp.rope.freq_base", Value::F32(10_000.0)),
            (
                "qwen4exp.rope.dimension_sections",
                Value::Array(vec![
                    Value::I32(2),
                    Value::I32(1),
                    Value::I32(1),
                    Value::I32(0),
                ]),
            ),
            ("qwen4exp.expert_count", Value::U32(SYNTH_EXPERTS as u32)),
            (
                "qwen4exp.expert_used_count",
                Value::U32(SYNTH_EXPERTS_USED as u32),
            ),
            (
                "qwen4exp.expert_feed_forward_length",
                Value::U32(SYNTH_EXPERT_FFN as u32),
            ),
            (
                "qwen4exp.expert_shared_feed_forward_length",
                Value::U32(SYNTH_EXPERT_FFN as u32),
            ),
            (
                "qwen4exp.ssm.conv_kernel",
                Value::U32(SYNTH_SSM_CONV as u32),
            ),
            (
                "qwen4exp.ssm.state_size",
                Value::U32(SYNTH_SSM_STATE as u32),
            ),
            (
                "qwen4exp.ssm.group_count",
                Value::U32(SYNTH_SSM_GROUPS as u32),
            ),
            (
                "qwen4exp.ssm.time_step_rank",
                Value::U32(SYNTH_SSM_VHEADS as u32),
            ),
            (
                "qwen4exp.ssm.inner_size",
                Value::U32(SYNTH_SSM_INNER as u32),
            ),
            (
                "qwen4exp.hyper_connection.count",
                Value::U32(SYNTH_HC as u32),
            ),
            (
                "qwen4exp.hyper_connection.low_rank",
                Value::U32(SYNTH_HC_LR as u32),
            ),
            (
                "qwen4exp.attention.indexer.head_count",
                Value::U32(SYNTH_IDX_HEADS as u32),
            ),
            (
                "qwen4exp.attention.indexer.key_length",
                Value::U32(SYNTH_IDX_DIM as u32),
            ),
            (
                "qwen4exp.attention.indexer.top_k",
                Value::U32(SYNTH_IDX_TOPK as u32),
            ),
            (
                "qwen4exp.attention.compress_ratios",
                Value::Array(compress_ratios),
            ),
            (
                "qwen4exp.embedding_length_per_layer_input",
                Value::U32(SYNTH_PLE_HDIM as u32),
            ),
            ("qwen4exp.ple.layers", Value::Array(vec![Value::U32(1)])),
            (
                "qwen4exp.ple.ngram_size",
                Value::U32(SYNTH_PLE_NGRAM as u32),
            ),
            (
                "qwen4exp.ple.heads_per_ngram",
                Value::U32(SYNTH_PLE_HPN as u32),
            ),
            (
                "qwen4exp.ple.conv_kernel",
                Value::U32(SYNTH_PLE_CONV as u32),
            ),
            ("qwen4exp.ple.eos_token_id", Value::U32(SYNTH_EOS)),
            ("qwen4exp.ple.image_token_id", Value::U32(SYNTH_IMG)),
            (
                "qwen4exp.ple.layer_multipliers",
                Value::Array(vec![
                    Value::U64(35_184_372_088_823),
                    Value::U64(35_184_372_088_821),
                    Value::U64(35_184_372_088_799),
                ]),
            ),
            (
                "qwen4exp.ple.head_offsets",
                Value::Array(
                    (0..SYNTH_PLE_HEADS)
                        .map(|i| Value::U64((i * 16) as u64))
                        .collect(),
                ),
            ),
            (
                "qwen4exp.ple.head_vocab_sizes",
                Value::Array((0..SYNTH_PLE_HEADS).map(|_| Value::U64(16)).collect()),
            ),
            ("tokenizer.ggml.model", Value::String("gpt2".into())),
            ("tokenizer.ggml.pre", Value::String("qwen4".into())),
            ("tokenizer.ggml.tokens", Value::Array(tokens)),
            ("tokenizer.ggml.bos_token_id", Value::U32(0)),
            ("tokenizer.ggml.eos_token_id", Value::U32(SYNTH_EOS)),
        ]
    }

    fn push_qsa_and_moe_tensors(
        tensors: &mut Vec<(String, QTensor)>,
        il: usize,
        seed_base: f32,
        w_dtype: GgmlDType,
    ) -> Result<()> {
        let p = format!("blk.{il}");
        tensors.push((
            format!("{p}.hc_attn_norm.weight"),
            synth_const_qtensor(&[SYNTH_HC, SYNTH_HIDDEN], 1.0, GgmlDType::F32)?,
        ));
        tensors.push((
            format!("{p}.hc_attn_down_inject.weight"),
            synth_qtensor(
                &[SYNTH_HC_LR + SYNTH_HC, SYNTH_HC_DIM],
                seed_base + 1.0,
                0.15,
                w_dtype,
            )?,
        ));
        tensors.push((
            format!("{p}.hc_attn_up.weight"),
            synth_qtensor(&[SYNTH_HC_DIM, SYNTH_HC_LR], seed_base + 2.0, 0.15, w_dtype)?,
        ));
        tensors.push((
            format!("{p}.attn_q.weight"),
            synth_qtensor(
                &[SYNTH_HEADS * SYNTH_HEAD_DIM * 2, SYNTH_HIDDEN],
                seed_base + 3.0,
                0.2,
                w_dtype,
            )?,
        ));
        tensors.push((
            format!("{p}.attn_k.weight"),
            synth_qtensor(
                &[SYNTH_KV_HEADS * SYNTH_HEAD_DIM, SYNTH_HIDDEN],
                seed_base + 4.0,
                0.2,
                w_dtype,
            )?,
        ));
        tensors.push((
            format!("{p}.attn_v.weight"),
            synth_qtensor(
                &[SYNTH_KV_HEADS * SYNTH_HEAD_DIM, SYNTH_HIDDEN],
                seed_base + 5.0,
                0.2,
                w_dtype,
            )?,
        ));
        tensors.push((
            format!("{p}.attn_output.weight"),
            synth_qtensor(
                &[SYNTH_HIDDEN, SYNTH_HEADS * SYNTH_HEAD_DIM],
                seed_base + 6.0,
                0.2,
                w_dtype,
            )?,
        ));
        tensors.push((
            format!("{p}.attn_q_norm.weight"),
            synth_const_qtensor(&[SYNTH_HEAD_DIM], 1.0, GgmlDType::F32)?,
        ));
        tensors.push((
            format!("{p}.attn_k_norm.weight"),
            synth_const_qtensor(&[SYNTH_HEAD_DIM], 1.0, GgmlDType::F32)?,
        ));
        tensors.push((
            format!("{p}.indexer.q_proj.weight"),
            synth_qtensor(
                &[SYNTH_IDX_HEADS * SYNTH_IDX_DIM, SYNTH_HIDDEN],
                seed_base + 7.0,
                0.2,
                w_dtype,
            )?,
        ));
        tensors.push((
            format!("{p}.indexer.k_proj.weight"),
            synth_qtensor(
                &[SYNTH_IDX_DIM, SYNTH_HIDDEN],
                seed_base + 8.0,
                0.2,
                w_dtype,
            )?,
        ));
        tensors.push((
            format!("{p}.indexer.q_norm.weight"),
            synth_const_qtensor(&[SYNTH_IDX_DIM], 1.0, GgmlDType::F32)?,
        ));
        tensors.push((
            format!("{p}.indexer.k_norm.weight"),
            synth_const_qtensor(&[SYNTH_IDX_DIM], 1.0, GgmlDType::F32)?,
        ));

        tensors.push((
            format!("{p}.hc_ffn_norm.weight"),
            synth_const_qtensor(&[SYNTH_HC, SYNTH_HIDDEN], 1.0, GgmlDType::F32)?,
        ));
        tensors.push((
            format!("{p}.hc_ffn_down_inject.weight"),
            synth_qtensor(
                &[SYNTH_HC_LR + SYNTH_HC, SYNTH_HC_DIM],
                seed_base + 9.0,
                0.15,
                w_dtype,
            )?,
        ));
        tensors.push((
            format!("{p}.hc_ffn_up.weight"),
            synth_qtensor(
                &[SYNTH_HC_DIM, SYNTH_HC_LR],
                seed_base + 10.0,
                0.15,
                w_dtype,
            )?,
        ));
        tensors.push((
            format!("{p}.ffn_gate_inp.weight"),
            synth_qtensor(
                &[SYNTH_EXPERTS, SYNTH_HIDDEN],
                seed_base + 11.0,
                0.3,
                GgmlDType::F32,
            )?,
        ));
        tensors.push((
            format!("{p}.ffn_gate_exps.weight"),
            synth_qtensor(
                &[SYNTH_EXPERTS, SYNTH_EXPERT_FFN, SYNTH_HIDDEN],
                seed_base + 12.0,
                0.15,
                w_dtype,
            )?,
        ));
        tensors.push((
            format!("{p}.ffn_up_exps.weight"),
            synth_qtensor(
                &[SYNTH_EXPERTS, SYNTH_EXPERT_FFN, SYNTH_HIDDEN],
                seed_base + 13.0,
                0.15,
                w_dtype,
            )?,
        ));
        tensors.push((
            format!("{p}.ffn_down_exps.weight"),
            synth_qtensor(
                &[SYNTH_EXPERTS, SYNTH_HIDDEN, SYNTH_EXPERT_FFN],
                seed_base + 14.0,
                0.15,
                w_dtype,
            )?,
        ));
        tensors.push((
            format!("{p}.ffn_gate_inp_shexp.weight"),
            synth_qtensor(&[1, SYNTH_HIDDEN], seed_base + 15.0, 0.2, GgmlDType::F32)?,
        ));
        tensors.push((
            format!("{p}.ffn_gate_shexp.weight"),
            synth_qtensor(
                &[SYNTH_EXPERT_FFN, SYNTH_HIDDEN],
                seed_base + 16.0,
                0.15,
                w_dtype,
            )?,
        ));
        tensors.push((
            format!("{p}.ffn_up_shexp.weight"),
            synth_qtensor(
                &[SYNTH_EXPERT_FFN, SYNTH_HIDDEN],
                seed_base + 17.0,
                0.15,
                w_dtype,
            )?,
        ));
        tensors.push((
            format!("{p}.ffn_down_shexp.weight"),
            synth_qtensor(
                &[SYNTH_HIDDEN, SYNTH_EXPERT_FFN],
                seed_base + 18.0,
                0.15,
                w_dtype,
            )?,
        ));
        Ok(())
    }

    fn write_synthetic_qwen4_gguf(path: &Path, ple_dtype: GgmlDType) -> Result<()> {
        let w_dtype = GgmlDType::Q8_0;
        let meta = synth_metadata(SYNTH_LAYERS, 0);
        let meta_refs: Vec<(&str, &gguf_file::Value)> = meta.iter().map(|(k, v)| (*k, v)).collect();
        let mut tensors: Vec<(String, QTensor)> = vec![
            (
                "token_embd.weight".into(),
                synth_qtensor(&[SYNTH_VOCAB, SYNTH_HIDDEN], 0.5, 0.25, w_dtype)?,
            ),
            (
                "output.weight".into(),
                synth_qtensor(&[SYNTH_VOCAB, SYNTH_HIDDEN], 0.9, 0.25, w_dtype)?,
            ),
            (
                "output_hc_norm.weight".into(),
                synth_const_qtensor(&[SYNTH_HC, SYNTH_HIDDEN], 1.0, GgmlDType::F32)?,
            ),
            (
                "output_hc_down.weight".into(),
                synth_qtensor(&[SYNTH_HC_LR, SYNTH_HC_DIM], 1.2, 0.15, w_dtype)?,
            ),
            (
                "output_hc_up.weight".into(),
                synth_qtensor(&[SYNTH_HC_DIM, SYNTH_HC_LR], 1.4, 0.15, w_dtype)?,
            ),
            (
                "per_layer_token_embd.weight".into(),
                synth_qtensor(&[64, SYNTH_PLE_HDIM], 2.1, 0.3, ple_dtype)?,
            ),
        ];

        let key_dim = SYNTH_SSM_GROUPS * SYNTH_SSM_STATE;
        let conv_dim = key_dim * 2 + SYNTH_SSM_INNER;
        for il in 0..SYNTH_LAYERS {
            let seed_base = (il as f32 + 1.0) * 20.0;
            if (il + 1) % 4 == 0 {
                push_qsa_and_moe_tensors(&mut tensors, il, seed_base, w_dtype)?;
            } else {
                let p = format!("blk.{il}");
                if il == 1 {
                    tensors.push((
                        format!("{p}.ple_key.weight"),
                        synth_qtensor(&[SYNTH_HC_DIM, SYNTH_PLE_EMBED], 3.1, 0.15, w_dtype)?,
                    ));
                    tensors.push((
                        format!("{p}.ple_value.weight"),
                        synth_qtensor(&[SYNTH_HIDDEN, SYNTH_PLE_EMBED], 3.2, 0.15, w_dtype)?,
                    ));
                    tensors.push((
                        format!("{p}.ple_norm_key.weight"),
                        synth_const_qtensor(&[SYNTH_HC, SYNTH_HIDDEN], 1.0, GgmlDType::F32)?,
                    ));
                    tensors.push((
                        format!("{p}.ple_norm_query.weight"),
                        synth_const_qtensor(&[SYNTH_HC, SYNTH_HIDDEN], 1.0, GgmlDType::F32)?,
                    ));
                    tensors.push((
                        format!("{p}.ple_norm_conv.weight"),
                        synth_const_qtensor(&[SYNTH_HC, SYNTH_HIDDEN], 1.0, GgmlDType::F32)?,
                    ));
                    tensors.push((
                        format!("{p}.ple_conv1d.weight"),
                        synth_qtensor(&[SYNTH_HC_DIM, SYNTH_PLE_CONV], 3.3, 0.2, GgmlDType::F32)?,
                    ));
                }
                tensors.push((
                    format!("{p}.hc_attn_norm.weight"),
                    synth_const_qtensor(&[SYNTH_HC, SYNTH_HIDDEN], 1.0, GgmlDType::F32)?,
                ));
                tensors.push((
                    format!("{p}.hc_attn_down_inject.weight"),
                    synth_qtensor(
                        &[SYNTH_HC_LR + SYNTH_HC, SYNTH_HC_DIM],
                        seed_base + 1.0,
                        0.15,
                        w_dtype,
                    )?,
                ));
                tensors.push((
                    format!("{p}.hc_attn_up.weight"),
                    synth_qtensor(&[SYNTH_HC_DIM, SYNTH_HC_LR], seed_base + 2.0, 0.15, w_dtype)?,
                ));
                tensors.push((
                    format!("{p}.attn_qkv_gate.weight"),
                    synth_qtensor(
                        &[conv_dim + SYNTH_SSM_INNER, SYNTH_HIDDEN],
                        seed_base + 3.0,
                        0.15,
                        w_dtype,
                    )?,
                ));
                tensors.push((
                    format!("{p}.ssm_beta_alpha.weight"),
                    synth_qtensor(
                        &[SYNTH_SSM_VHEADS * 2, SYNTH_HIDDEN],
                        seed_base + 4.0,
                        0.2,
                        GgmlDType::F32,
                    )?,
                ));
                tensors.push((
                    format!("{p}.ssm_conv1d.weight"),
                    synth_qtensor(
                        &[conv_dim, SYNTH_SSM_CONV],
                        seed_base + 5.0,
                        0.2,
                        GgmlDType::F32,
                    )?,
                ));
                tensors.push((
                    format!("{p}.ssm_a"),
                    synth_const_qtensor(&[SYNTH_SSM_VHEADS], -0.45, GgmlDType::F32)?,
                ));
                tensors.push((
                    format!("{p}.ssm_dt.bias"),
                    synth_const_qtensor(&[SYNTH_SSM_VHEADS], -0.2, GgmlDType::F32)?,
                ));
                tensors.push((
                    format!("{p}.ssm_norm.weight"),
                    synth_const_qtensor(&[SYNTH_SSM_STATE], 1.0, GgmlDType::F32)?,
                ));
                tensors.push((
                    format!("{p}.ssm_out.weight"),
                    synth_qtensor(
                        &[SYNTH_HIDDEN, SYNTH_SSM_INNER],
                        seed_base + 6.0,
                        0.15,
                        w_dtype,
                    )?,
                ));

                tensors.push((
                    format!("{p}.hc_ffn_norm.weight"),
                    synth_const_qtensor(&[SYNTH_HC, SYNTH_HIDDEN], 1.0, GgmlDType::F32)?,
                ));
                tensors.push((
                    format!("{p}.hc_ffn_down_inject.weight"),
                    synth_qtensor(
                        &[SYNTH_HC_LR + SYNTH_HC, SYNTH_HC_DIM],
                        seed_base + 9.0,
                        0.15,
                        w_dtype,
                    )?,
                ));
                tensors.push((
                    format!("{p}.hc_ffn_up.weight"),
                    synth_qtensor(
                        &[SYNTH_HC_DIM, SYNTH_HC_LR],
                        seed_base + 10.0,
                        0.15,
                        w_dtype,
                    )?,
                ));
                tensors.push((
                    format!("{p}.ffn_gate_inp.weight"),
                    synth_qtensor(
                        &[SYNTH_EXPERTS, SYNTH_HIDDEN],
                        seed_base + 11.0,
                        0.3,
                        GgmlDType::F32,
                    )?,
                ));
                tensors.push((
                    format!("{p}.ffn_gate_exps.weight"),
                    synth_qtensor(
                        &[SYNTH_EXPERTS, SYNTH_EXPERT_FFN, SYNTH_HIDDEN],
                        seed_base + 12.0,
                        0.15,
                        w_dtype,
                    )?,
                ));
                tensors.push((
                    format!("{p}.ffn_up_exps.weight"),
                    synth_qtensor(
                        &[SYNTH_EXPERTS, SYNTH_EXPERT_FFN, SYNTH_HIDDEN],
                        seed_base + 13.0,
                        0.15,
                        w_dtype,
                    )?,
                ));
                tensors.push((
                    format!("{p}.ffn_down_exps.weight"),
                    synth_qtensor(
                        &[SYNTH_EXPERTS, SYNTH_HIDDEN, SYNTH_EXPERT_FFN],
                        seed_base + 14.0,
                        0.15,
                        w_dtype,
                    )?,
                ));
                tensors.push((
                    format!("{p}.ffn_gate_inp_shexp.weight"),
                    synth_qtensor(&[1, SYNTH_HIDDEN], seed_base + 15.0, 0.2, GgmlDType::F32)?,
                ));
                tensors.push((
                    format!("{p}.ffn_gate_shexp.weight"),
                    synth_qtensor(
                        &[SYNTH_EXPERT_FFN, SYNTH_HIDDEN],
                        seed_base + 16.0,
                        0.15,
                        w_dtype,
                    )?,
                ));
                tensors.push((
                    format!("{p}.ffn_up_shexp.weight"),
                    synth_qtensor(
                        &[SYNTH_EXPERT_FFN, SYNTH_HIDDEN],
                        seed_base + 17.0,
                        0.15,
                        w_dtype,
                    )?,
                ));
                tensors.push((
                    format!("{p}.ffn_down_shexp.weight"),
                    synth_qtensor(
                        &[SYNTH_HIDDEN, SYNTH_EXPERT_FFN],
                        seed_base + 18.0,
                        0.15,
                        w_dtype,
                    )?,
                ));
            }
        }
        let tensor_refs: Vec<(&str, &QTensor)> =
            tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
        let mut f = std::fs::File::create(path)?;
        gguf_file::write(&mut f, &meta_refs, &tensor_refs)?;
        Ok(())
    }

    fn write_synthetic_qwen4_mtp_gguf(path: &Path) -> Result<()> {
        let w_dtype = GgmlDType::Q8_0;
        let mtp_il = SYNTH_LAYERS;
        let meta = synth_metadata(SYNTH_LAYERS + 1, 1);
        let meta_refs: Vec<(&str, &gguf_file::Value)> = meta.iter().map(|(k, v)| (*k, v)).collect();
        let mut tensors: Vec<(String, QTensor)> = Vec::new();
        // Include duplicate token_embd & output weights (like official ggml-org MTP sidecars)
        // to verify Qwen4MtpDraft skips them cleanly.
        tensors.push((
            "token_embd.weight".into(),
            synth_const_qtensor(&[SYNTH_VOCAB, SYNTH_HIDDEN], 0.0, w_dtype)?,
        ));
        tensors.push((
            "output.weight".into(),
            synth_const_qtensor(&[SYNTH_VOCAB, SYNTH_HIDDEN], 0.0, w_dtype)?,
        ));
        let p = format!("blk.{mtp_il}");
        tensors.push((
            format!("{p}.nextn.enorm.weight"),
            synth_const_qtensor(&[SYNTH_HIDDEN], 1.0, GgmlDType::F32)?,
        ));
        tensors.push((
            format!("{p}.nextn.hnorm.weight"),
            synth_const_qtensor(&[SYNTH_HC, SYNTH_HIDDEN], 1.0, GgmlDType::F32)?,
        ));
        tensors.push((
            format!("{p}.nextn.eh_proj.weight"),
            synth_qtensor(&[SYNTH_HIDDEN, SYNTH_HIDDEN * 2], 123.0, 0.15, w_dtype)?,
        ));
        push_qsa_and_moe_tensors(&mut tensors, mtp_il, 200.0, w_dtype)?;
        tensors.push((
            format!("{p}.nextn.hc_head_norm.weight"),
            synth_const_qtensor(&[SYNTH_HC, SYNTH_HIDDEN], 1.0, GgmlDType::F32)?,
        ));
        tensors.push((
            format!("{p}.nextn.hc_head_down.weight"),
            synth_qtensor(&[SYNTH_HC_LR, SYNTH_HC_DIM], 250.0, 0.15, w_dtype)?,
        ));
        tensors.push((
            format!("{p}.nextn.hc_head_up.weight"),
            synth_qtensor(&[SYNTH_HC_DIM, SYNTH_HC_LR], 251.0, 0.15, w_dtype)?,
        ));

        let tensor_refs: Vec<(&str, &QTensor)> =
            tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
        let mut f = std::fs::File::create(path)?;
        gguf_file::write(&mut f, &meta_refs, &tensor_refs)?;
        Ok(())
    }

    fn empty_cache() -> Vec<Option<LayerCache>> {
        (0..SYNTH_LAYERS).map(|_| None).collect()
    }

    fn extract_logits(out: StageOutput) -> Result<Tensor> {
        match out {
            StageOutput::Logits(t) => Ok(t),
            _ => anyhow::bail!("expected StageOutput::Logits"),
        }
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        let av = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let bv = b.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        anyhow::ensure!(
            av.len() == bv.len(),
            "length mismatch: {} vs {}",
            av.len(),
            bv.len()
        );
        Ok(av
            .iter()
            .zip(&bv)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max))
    }

    #[test]
    fn ple_hash_indices_match_eos_and_image_rules() {
        let meta = Qwen4PleMetadata {
            layers: vec![1],
            ngram_size: 3,
            heads_per_ngram: 2,
            conv_kernel: 4,
            eos_token_id: 62,
            image_token_id: 63,
            head_dim: 32,
            layer_multipliers: vec![35_184_372_088_823, 35_184_372_088_821, 35_184_372_088_799],
            head_offsets: vec![0, 16, 32, 48],
            head_vocab_sizes: vec![16, 16, 16, 16],
        };
        let seq = [5u32, 11, 62, 7, 63, 9];
        let full = compute_ple_row_indices(&[], &seq, &meta);

        // Step-by-step incremental history must produce bit-identical row indices.
        let mut inc = Vec::new();
        let mut hist = Vec::new();
        for &tok in &seq {
            inc.extend(compute_ple_row_indices(&hist, &[tok], &meta));
            hist.push(tok);
            let keep = meta.ngram_size - 1;
            if hist.len() > keep {
                hist.drain(0..(hist.len() - keep));
            }
        }
        assert_eq!(full, inc);

        // Token immediately after EOS (index 3, tok=7) must NOT see tokens before EOS;
        // it must match starting a fresh sequence at [7].
        let fresh_after_eos = compute_ple_row_indices(&[], &[7], &meta);
        assert_eq!(&full[3 * 4..4 * 4], &fresh_after_eos[..]);

        // EOS itself (index 2) DOES still hash its preceding context [5, 11, 62],
        // unlike a fresh sequence starting at [62].
        let fresh_eos = compute_ple_row_indices(&[], &[62], &meta);
        assert_ne!(&full[2 * 4..3 * 4], &fresh_eos[..]);
    }

    #[test]
    fn lazy_disk_ple_matches_in_memory_for_q5_0_q8_0_and_bf16() -> Result<()> {
        let dir = tempfile::tempdir()?;
        for (tag, dtype) in [
            ("q5_0", GgmlDType::Q5_0),
            ("q8_0", GgmlDType::Q8_0),
            ("bf16", GgmlDType::BF16),
        ] {
            let path = dir.path().join(format!("qwen4-{tag}.gguf"));
            write_synthetic_qwen4_gguf(&path, dtype)?;

            // Verify lazy disk loader omits `per_layer_token_embd.weight` from resident tensors.
            let stage = load_stage_tensors(&path, LayerRange::solo(SYNTH_LAYERS), &Device::Cpu)?;
            assert!(
                !stage.tensors.contains_key(PLE_TENSOR_NAME),
                "PLE table must remain lazy on disk for {tag}"
            );
            let ple_meta = stage
                .metadata
                .qwen4exp
                .as_ref()
                .and_then(|q| q.ple.as_ref())
                .unwrap();
            let mut empty_tensors = HashMap::new();
            let disk_table =
                PleTable::from_stage(&mut empty_tensors, stage.raw_source.as_ref(), ple_meta)?;

            // Load the exact same PLE tensor directly via gguf_file into memory as ground truth.
            let mut f = std::fs::File::open(&path)?;
            let content = gguf_file::Content::read(&mut f)?;
            let qt = content.tensor(&mut f, PLE_TENSOR_NAME, &Device::Cpu)?;
            let expected_full = qt.dequantize(&Device::Cpu)?.to_dtype(DType::F32)?;

            let ids = [0u32, 3, 17, 31, 48, 63];
            let disk_rows = disk_table.gather_rows(&ids, &Device::Cpu)?;
            let idx_t = Tensor::new(&ids[..], &Device::Cpu)?;
            let mem_rows = expected_full.index_select(&idx_t, 0)?;
            let diff = max_abs_diff(&disk_rows, &mem_rows)?;
            assert!(
                diff < 1e-6,
                "lazy disk PLE mismatch for {tag}: max_abs_diff={diff}"
            );
        }
        Ok(())
    }

    #[test]
    fn qwen4exp_prefill_chunked_decode_and_sparse_qsa_parity_cpu_and_metal() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("qwen4-synth.gguf");
        write_synthetic_qwen4_gguf(&path, GgmlDType::Q5_0)?;

        // 10-token prompt (> 5 triggers sparse QSA k-pool indexing + tail inclusion!) + 3 decode tokens.
        let prompt = [1u32, 5, 9, 13, 17, 21, 25, 29, 33, 37];
        let decode_toks = [41u32, 45, 49];

        let run_on_device = |device: &Device| -> Result<(Tensor, Tensor)> {
            let st = load_stage_tensors(&path, LayerRange::solo(SYNTH_LAYERS), device)?;
            let model = Qwen4ExpStage::from_stage_tensors(st, None)?;

            // Path A: single-shot prefill (10) -> decode 3 tokens one by one.
            let mut cache_a = empty_cache();
            let out_a = model.forward(
                StageInput::Tokens(prompt.to_vec()),
                &mut cache_a,
                prompt.len(),
                0,
            )?;
            let mut logits_a = extract_logits(out_a)?;
            for (pos, &tok) in (prompt.len()..).zip(decode_toks.iter()) {
                let out = model.forward(StageInput::Tokens(vec![tok]), &mut cache_a, 1, pos)?;
                logits_a = extract_logits(out)?;
            }

            // Path B: chunked prefill (3 + 4 + 3 — crosses dense->sparse QSA boundary mid-prefill!) -> decode 3 tokens.
            let mut cache_b = empty_cache();
            let mut pos_b = 0;
            for chunk in [&prompt[0..3], &prompt[3..7], &prompt[7..10]] {
                let _ = model.forward(
                    StageInput::Tokens(chunk.to_vec()),
                    &mut cache_b,
                    chunk.len(),
                    pos_b,
                )?;
                pos_b += chunk.len();
            }
            let mut logits_b = logits_a.clone();
            for &tok in &decode_toks {
                let out = model.forward(StageInput::Tokens(vec![tok]), &mut cache_b, 1, pos_b)?;
                logits_b = extract_logits(out)?;
                pos_b += 1;
            }

            // Path C: pure token-by-token from token 0.
            let mut cache_c = empty_cache();
            let mut logits_c = logits_a.clone();
            for (i, &tok) in prompt.iter().chain(decode_toks.iter()).enumerate() {
                let out = model.forward(StageInput::Tokens(vec![tok]), &mut cache_c, 1, i)?;
                logits_c = extract_logits(out)?;
            }

            let diff_ab = max_abs_diff(&logits_a, &logits_b)?;
            let diff_ac = max_abs_diff(&logits_a, &logits_c)?;
            // CUDA prompts of more than eight rows round activations (Q8_1
            // dense products, F16 grouped experts and attention), so they
            // only track the exact few-row kernels.
            let tolerance = if device.is_cuda() { 2e-2 } else { 5e-4 };
            assert!(
                diff_ab < tolerance,
                "single-shot vs chunked mismatch on {device:?}: {diff_ab}"
            );
            assert!(
                diff_ac < tolerance,
                "single-shot vs scalar mismatch on {device:?}: {diff_ac}"
            );
            Ok((logits_a, logits_c))
        };

        let (cpu_logits, cpu_scalar_logits) = run_on_device(&Device::Cpu)?;
        let _ = &cpu_scalar_logits;

        #[cfg(target_os = "macos")]
        if let Some(metal) = crate::test_metal_device() {
            let (metal_logits, _) = run_on_device(&metal)?;
            let cross = max_abs_diff(&cpu_logits, &metal_logits)?;
            assert!(
                cross < 5e-3,
                "CPU vs Metal parity mismatch: max_abs_diff={cross}"
            );
        }
        #[cfg(feature = "cuda")]
        if let Some(cuda) = crate::test_cuda_device() {
            let (cuda_logits, cuda_scalar_logits) = run_on_device(&cuda)?;
            // Token by token runs the exact few-row kernels up to the output
            // head, which rounds its input to Q8_1 like every CUDA model's.
            let scalar = max_abs_diff(&cpu_scalar_logits, &cuda_scalar_logits)?;
            let cross = max_abs_diff(&cpu_logits, &cuda_logits)?;
            assert!(
                scalar < 1e-2,
                "CPU vs CUDA scalar parity mismatch: max_abs_diff={scalar}"
            );
            assert!(
                cross < 2e-2,
                "CPU vs CUDA prompt parity mismatch: max_abs_diff={cross}"
            );
        }
        Ok(())
    }

    #[test]
    fn qwen4exp_multimodal_mrope_and_post_image_decode_parity() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("qwen4-mm.gguf");
        write_synthetic_qwen4_gguf(&path, GgmlDType::Q5_0)?;
        let device = Device::Cpu;
        let st = load_stage_tensors(&path, LayerRange::solo(SYNTH_LAYERS), &device)?;
        let model = Qwen4ExpStage::from_stage_tensors(st, None)?;

        // 8-token prompt where tokens [2..6] are a 2x2 image grid (M-RoPE 3-axis positions),
        // followed by 2 text tokens, followed by 2 decode tokens with position delta.
        let tok_ids = [1u32, 2, SYNTH_IMG, SYNTH_IMG, SYNTH_IMG, SYNTH_IMG, 10, 11];
        let emb = model.embed_tokens(&tok_ids)?;
        let mrope = MropePositionIds::new(
            vec![0, 1, 2, 2, 2, 2, 4, 5],
            vec![0, 1, 2, 2, 3, 3, 4, 5],
            vec![0, 1, 2, 3, 2, 3, 4, 5],
        )?;
        let dec1_tok = 15u32;
        let dec2_tok = 19u32;

        // Single-shot multimodal prefill + 2 post-image decode steps.
        let mut cache_a = empty_cache();
        let input_a = StageInput::positioned_activations(emb.clone(), mrope.clone())
            .with_tokens(tok_ids.to_vec());
        let _ = model.forward(input_a, &mut cache_a, tok_ids.len(), 0)?;
        let d1_a = StageInput::positioned_activations(
            model.embed_tokens(&[dec1_tok])?,
            MropePositionIds::text(6, 1)?,
        )
        .with_tokens(vec![dec1_tok]);
        let _ = model.forward(d1_a, &mut cache_a, 1, 8)?;
        let d2_a = StageInput::positioned_activations(
            model.embed_tokens(&[dec2_tok])?,
            MropePositionIds::text(7, 1)?,
        )
        .with_tokens(vec![dec2_tok]);
        let logits_a = extract_logits(model.forward(d2_a, &mut cache_a, 1, 9)?)?;

        // Chunked multimodal prefill (4 + 4) + 2 post-image decode steps must match.
        let mut cache_b = empty_cache();
        for (start, len) in [(0usize, 4usize), (4, 4)] {
            let chunk_emb = emb.narrow(0, start, len)?.contiguous()?;
            let chunk_pos = MropePositionIds::new(
                mrope.temporal[start..start + len].to_vec(),
                mrope.height[start..start + len].to_vec(),
                mrope.width[start..start + len].to_vec(),
            )?;
            let inp = StageInput::positioned_activations(chunk_emb, chunk_pos)
                .with_tokens(tok_ids[start..start + len].to_vec());
            let _ = model.forward(inp, &mut cache_b, len, start)?;
        }
        let d1_b = StageInput::positioned_activations(
            model.embed_tokens(&[dec1_tok])?,
            MropePositionIds::text(6, 1)?,
        )
        .with_tokens(vec![dec1_tok]);
        let _ = model.forward(d1_b, &mut cache_b, 1, 8)?;
        let d2_b = StageInput::positioned_activations(
            model.embed_tokens(&[dec2_tok])?,
            MropePositionIds::text(7, 1)?,
        )
        .with_tokens(vec![dec2_tok]);
        let logits_b = extract_logits(model.forward(d2_b, &mut cache_b, 1, 9)?)?;

        let diff = max_abs_diff(&logits_a, &logits_b)?;
        assert!(
            diff < 5e-4,
            "multimodal chunked vs single-shot mismatch: max_abs_diff={diff}"
        );
        Ok(())
    }

    #[test]
    fn qwen4_mtp_speculative_prefill_draft_and_partial_rollback_parity() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let target_path = dir.path().join("qwen4-target.gguf");
        let mtp_path = dir.path().join("mtp-qwen4.gguf");
        write_synthetic_qwen4_gguf(&target_path, GgmlDType::Q5_0)?;
        write_synthetic_qwen4_mtp_gguf(&mtp_path)?;

        let prompt = vec![1u32, 5, 9, 13, 17, 21, 25, 29];
        let max_new = 10usize;
        let greedy = SamplingParams {
            temperature: 0.0,
            max_tokens: max_new,
            ..Default::default()
        };

        #[allow(unused_mut)]
        let mut devices = vec![Device::Cpu];
        #[cfg(target_os = "macos")]
        if let Some(metal) = crate::test_metal_device() {
            devices.push(metal);
        }

        for device in devices {
            let mut stage = PipelineStage::from_gguf(
                &target_path,
                LayerRange::try_solo(SYNTH_LAYERS)?,
                &device,
                None,
            )?;
            let mut options = crate::EngineOptions::default();
            options.speculative.allow_approximate = true;
            stage.set_options(options)?;
            stage.attach_speculative_draft(&mtp_path)?;
            assert!(stage.speculative_decoding_enabled());
            assert_eq!(stage.speculative_draft_max_tokens(), Some(3));

            let mut plain = GenerationSession::new(&stage, prompt.clone(), greedy.clone(), vec![]);
            plain.set_speculative_decoding_enabled(&stage, false);
            let mut drafted =
                GenerationSession::new(&stage, prompt.clone(), greedy.clone(), vec![]);

            while !plain.is_finished() {
                plain.step(&mut stage)?;
            }
            while !drafted.is_finished() {
                drafted.step(&mut stage)?;
            }

            assert_eq!(plain.generated().len(), max_new);
            assert!(
                drafted.speculative_stats().passes > 0,
                "expected Qwen4 MTP speculative passes on {device:?}, got 0"
            );
            assert_eq!(
                drafted.generated(),
                plain.generated(),
                "greedy MTP speculative output diverged from scalar decode on {device:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn qwen4exp_cache_speculative_rollback_restores_deltanet_qsa_and_ple() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("qwen4-rollback.gguf");
        write_synthetic_qwen4_gguf(&path, GgmlDType::Q5_0)?;

        #[allow(unused_mut)]
        let mut devices = vec![Device::Cpu];
        #[cfg(target_os = "macos")]
        if let Some(metal) = crate::test_metal_device() {
            devices.push(metal);
        }

        for device in devices {
            let st = load_stage_tensors(&path, LayerRange::solo(SYNTH_LAYERS), &device)?;
            let model = Qwen4ExpStage::from_stage_tensors(st, None)?;

            let prompt = [1u32, 5, 9, 13, 17, 21, 25, 29];
            let spec_block_1 = [33u32, 37, 41, 45];
            let spec_block_2 = [49u32, 53, 57, 61];
            let after_rollback = [50u32, 54];

            // Test every partial keep count (keep=1, 2, 3) across two consecutive rollbacks.
            for keep_1 in [1usize, 2, 3] {
                let keep_2 = 1usize;
                let mut cache_ref = empty_cache();
                let _ = model.forward(
                    StageInput::Tokens(prompt.to_vec()),
                    &mut cache_ref,
                    prompt.len(),
                    0,
                )?;
                let mut pos = prompt.len();
                for &tok in &spec_block_1[..keep_1] {
                    let _ = model.forward(StageInput::Tokens(vec![tok]), &mut cache_ref, 1, pos)?;
                    pos += 1;
                }
                for &tok in &spec_block_2[..keep_2] {
                    let _ = model.forward(StageInput::Tokens(vec![tok]), &mut cache_ref, 1, pos)?;
                    pos += 1;
                }
                let _ = model.forward(
                    StageInput::Tokens(vec![after_rollback[0]]),
                    &mut cache_ref,
                    1,
                    pos,
                )?;
                let ref_logits = extract_logits(model.forward(
                    StageInput::Tokens(vec![after_rollback[1]]),
                    &mut cache_ref,
                    1,
                    pos + 1,
                )?)?;

                let mut cache_spec = empty_cache();
                let _ = model.forward(
                    StageInput::Tokens(prompt.to_vec()),
                    &mut cache_spec,
                    prompt.len(),
                    0,
                )?;
                let mut spos = prompt.len();
                let _ = model.forward_with_layer_inputs(
                    StageInput::Tokens(spec_block_1.to_vec()),
                    &mut cache_spec,
                    spec_block_1.len(),
                    spos,
                    &[SYNTH_LAYERS, SYNTH_LAYERS + 1],
                    true,
                )?;
                match cache_spec[0].as_mut().unwrap() {
                    LayerCache::Qwen4(c) => {
                        c.commit_speculative(keep_1 - 1, spec_block_1.len() - keep_1)?
                    }
                    _ => anyhow::bail!("expected Qwen4 cache"),
                }
                spos += keep_1;

                let _ = model.forward_with_layer_inputs(
                    StageInput::Tokens(spec_block_2.to_vec()),
                    &mut cache_spec,
                    spec_block_2.len(),
                    spos,
                    &[SYNTH_LAYERS, SYNTH_LAYERS + 1],
                    true,
                )?;
                match cache_spec[0].as_mut().unwrap() {
                    LayerCache::Qwen4(c) => {
                        c.commit_speculative(keep_2 - 1, spec_block_2.len() - keep_2)?
                    }
                    _ => anyhow::bail!("expected Qwen4 cache"),
                }
                spos += keep_2;

                let _ = model.forward(
                    StageInput::Tokens(vec![after_rollback[0]]),
                    &mut cache_spec,
                    1,
                    spos,
                )?;
                let spec_logits = extract_logits(model.forward(
                    StageInput::Tokens(vec![after_rollback[1]]),
                    &mut cache_spec,
                    1,
                    spos + 1,
                )?)?;

                let diff = max_abs_diff(&ref_logits, &spec_logits)?;
                let tol = if device.is_metal() { 1e-3 } else { 5e-4 };
                assert!(
                    diff < tol,
                    "partial speculative rollback (keep_1={keep_1}) diverged on {device:?}: max_abs_diff={diff}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn qwen4_speculative_zero_copy_kv_cow_and_deltanet_ping_pong_recycling() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let target_path = dir.path().join("qwen4-cow-target.gguf");
        let mtp_path = dir.path().join("qwen4-cow-mtp.gguf");
        write_synthetic_qwen4_gguf(&target_path, GgmlDType::Q5_0)?;
        write_synthetic_qwen4_mtp_gguf(&mtp_path)?;

        let mut devices = vec![Device::Cpu];
        #[cfg(target_os = "macos")]
        if let Some(metal) = crate::test_metal_device() {
            devices.push(metal);
        }

        for device in devices {
            let mut stage = PipelineStage::from_gguf(
                &target_path,
                LayerRange::try_solo(SYNTH_LAYERS)?,
                &device,
                None,
            )?;
            stage.attach_speculative_draft(&mtp_path)?;
            let mut state = stage.new_session_state();
            let prompt = vec![1u32, 5, 9, 13, 17, 21, 25, 29];
            let _ = stage.speculative_prefill_with_session(
                &mut state,
                StageInput::Tokens(prompt.clone()),
                prompt.len(),
                0,
            )?;

            let mut target_qsa_k_ids = Vec::new();
            let mut target_qsa_pool_ids = Vec::new();
            let mut mtp_qsa_k_ids = Vec::new();
            #[cfg(target_os = "macos")]
            let mut deltanet_conv_buf_ptrs = std::collections::HashSet::new();
            #[cfg(target_os = "macos")]
            let mut deltanet_rec_buf_ptrs = std::collections::HashSet::new();
            #[cfg(target_os = "macos")]
            let metal_buf_ptr = |t: &Tensor| -> Option<usize> {
                let (storage, _) = t.storage_and_layout();
                match &*storage {
                    candle_core::Storage::Metal(ms) => {
                        Some(std::ptr::from_ref(ms.buffer().as_ref()) as usize)
                    }
                    _ => None,
                }
            };

            // Force 6 consecutive speculative verification passes with rejections
            // (`accepted_drafts = 0` and `1`), checking backing tensor IDs after every commit.
            let mut anchor = 31u32;
            for pass in 0..6usize {
                let verification = stage
                    .begin_speculative_verification(&mut state, anchor, 4)?
                    .expect("speculative verification must run");
                let accepted = if pass % 2 == 0 {
                    0
                } else {
                    verification.proposed.len().min(1)
                };
                stage.commit_speculative_verification(&mut state, verification, accepted)?;
                anchor = (anchor + 3) % (SYNTH_VOCAB as u32 - 4) + 1;

                if let Some(LayerCache::Qwen4(q4)) = &state.cache[0] {
                    for layer in &q4.layers {
                        match layer {
                            Qwen4LayerCache::Qsa(Some(qsa)) => {
                                target_qsa_k_ids.push(qsa.kv.k.id());
                                if let Some(pooled) = &qsa.idx_pooled_k {
                                    target_qsa_pool_ids.push(pooled.data.id());
                                }
                            }
                            Qwen4LayerCache::DeltaNet(slot) => {
                                #[cfg(target_os = "macos")]
                                if device.is_metal()
                                    && pass >= 1
                                    && let Some(dn) = &slot.cache
                                {
                                    if let Some(ptr) = metal_buf_ptr(&dn.conv_state) {
                                        deltanet_conv_buf_ptrs.insert(ptr);
                                    }
                                    if let Some(ptr) = metal_buf_ptr(&dn.recurrent_state) {
                                        deltanet_rec_buf_ptrs.insert(ptr);
                                    }
                                }
                                let _ = slot;
                            }
                            _ => {}
                        }
                    }
                }
                if let Some(crate::architectures::speculative_draft::SpeculativeCache::Qwen4Mtp(
                    mtp,
                )) = &state.speculative_cache
                {
                    mtp_qsa_k_ids.push(mtp.qsa_k_tensor_id().expect("MTP QSA backing exists"));
                }
            }

            // Target QSA KV and preallocated pooled keys must NEVER COW-detach across passes.
            assert!(
                target_qsa_k_ids.windows(2).all(|w| w[0] == w[1]),
                "target QSA KV backing spuriously COW-detached across speculative passes on {device:?}: {target_qsa_k_ids:?}"
            );
            assert!(
                target_qsa_pool_ids.windows(2).all(|w| w[0] == w[1]),
                "target QSA pooled indexer keys spuriously reallocated on {device:?}: {target_qsa_pool_ids:?}"
            );
            // MTP QSA KV must NEVER COW-detach across step-0 reuse passes.
            assert!(
                mtp_qsa_k_ids.windows(2).all(|w| w[0] == w[1]),
                "MTP QSA KV backing spuriously COW-detached across speculative passes on {device:?}: {mtp_qsa_k_ids:?}"
            );
            // On Metal, DeltaNet conv & recurrent MTLBuffers across 3 DeltaNet layers must
            // ping-pong between at most 2 MTLBuffers per layer (= 6 distinct pointers across
            // passes 1..6), instead of allocating 3 * 5 = 15 fresh MTLBuffers.
            #[cfg(target_os = "macos")]
            if device.is_metal() {
                let dn_layers = 3usize;
                assert!(
                    deltanet_conv_buf_ptrs.len() <= dn_layers * 2,
                    "DeltaNet Metal conv ping-pong recycling failed: saw {} unique MTLBuffers for {dn_layers} layers across 5 passes",
                    deltanet_conv_buf_ptrs.len()
                );
                assert!(
                    deltanet_rec_buf_ptrs.len() <= dn_layers * 2,
                    "DeltaNet Metal recurrent ping-pong recycling failed: saw {} unique MTLBuffers for {dn_layers} layers across 5 passes",
                    deltanet_rec_buf_ptrs.len()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn qwen4_mrope_multimodal_prompt_cache_and_mtp_post_image_parity() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let target_path = dir.path().join("qwen4-mm-cache-target.gguf");
        let mtp_path = dir.path().join("qwen4-mm-cache-mtp.gguf");
        write_synthetic_qwen4_gguf(&target_path, GgmlDType::Q5_0)?;
        write_synthetic_qwen4_mtp_gguf(&mtp_path)?;

        let mut stage = PipelineStage::from_gguf(
            &target_path,
            LayerRange::try_solo(SYNTH_LAYERS)?,
            &Device::Cpu,
            None,
        )?;
        let mut options = crate::EngineOptions::default();
        options.speculative.allow_approximate = true;
        stage.set_options(options)?;
        stage.attach_speculative_draft(&mtp_path)?;
        stage.set_prompt_cache_limits(64 * 1024 * 1024, 16, std::time::Duration::from_secs(300));

        let greedy = SamplingParams {
            temperature: 0.0,
            max_tokens: 6,
            ..Default::default()
        };

        // Turn 1: 2 text tokens + 4-token 2x2 image + 4 post-image text tokens = 10 tokens.
        let turn1_tokens = vec![
            1u32, 2, SYNTH_IMG, SYNTH_IMG, SYNTH_IMG, SYNTH_IMG, 10, 11, 12, 13,
        ];
        let img_emb = stage.embed_tokens(&[20, 21, 22, 23])?;
        let digest = [0xABu8; 32];
        let make_span = || crate::architectures::ImageEmbeddingSpan {
            start: 2,
            embeddings: img_emb.clone(),
            bidirectional: false,
            digest: Some(digest),
        };
        let turn1_pos = MropePositionIds::new(
            vec![0, 1, 2, 2, 2, 2, 4, 5, 6, 7],
            vec![0, 1, 2, 2, 3, 3, 4, 5, 6, 7],
            vec![0, 1, 2, 3, 2, 3, 4, 5, 6, 7],
        )?;

        // 1. Plain vs MTP-drafted greedy parity on M-RoPE multimodal prompt (verifies post-image MTP M-RoPE delta!).
        let mut plain_t1 = GenerationSession::new_with_positioned_image_spans(
            &stage,
            turn1_tokens.clone(),
            vec![make_span()],
            turn1_pos.clone(),
            greedy.clone(),
            vec![],
        )?;
        plain_t1.set_speculative_decoding_enabled(&stage, false);
        while !plain_t1.is_finished() {
            plain_t1.step(&mut stage)?;
        }

        let mut drafted_t1 = GenerationSession::new_with_positioned_image_spans(
            &stage,
            turn1_tokens.clone(),
            vec![make_span()],
            turn1_pos.clone(),
            greedy.clone(),
            vec![],
        )?;
        drafted_t1.enable_prompt_cache("vision-scope".to_string());
        while !drafted_t1.is_finished() {
            drafted_t1.step(&mut stage)?;
        }
        drafted_t1.publish_prompt_cache(&mut stage);
        assert!(
            drafted_t1.speculative_stats().passes > 0,
            "expected MTP speculative passes after M-RoPE image prompt"
        );
        assert_eq!(
            drafted_t1.generated(),
            plain_t1.generated(),
            "post-image MTP speculative output diverged from plain scalar decode"
        );

        // 2. Exact repeat of Turn 1 must hit the M-RoPE RAM prompt cache (100% reuse!).
        let mut exact_hit = GenerationSession::new_with_positioned_image_spans(
            &stage,
            turn1_tokens.clone(),
            vec![make_span()],
            turn1_pos.clone(),
            greedy.clone(),
            vec![],
        )?;
        exact_hit.enable_prompt_cache("vision-scope".to_string());
        while !exact_hit.is_finished() {
            exact_hit.step(&mut stage)?;
        }
        assert_eq!(
            exact_hit.reused_prompt_tokens(),
            turn1_tokens.len(),
            "exact M-RoPE multimodal prompt must reuse 100% of tokens from RAM cache"
        );
        assert_eq!(exact_hit.generated(), plain_t1.generated());

        // 3. Turn 2 extends Turn 1 with 3 follow-up tokens: must reuse all 10 Turn 1 tokens!
        let mut turn2_tokens = turn1_tokens.clone();
        turn2_tokens.extend_from_slice(&[14, 15, 16]);
        let turn2_pos = MropePositionIds::new(
            vec![0, 1, 2, 2, 2, 2, 4, 5, 6, 7, 8, 9, 10],
            vec![0, 1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10],
            vec![0, 1, 2, 3, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        )?;
        let mut cold_t2 = GenerationSession::new_with_positioned_image_spans(
            &stage,
            turn2_tokens.clone(),
            vec![make_span()],
            turn2_pos.clone(),
            greedy.clone(),
            vec![],
        )?;
        cold_t2.set_speculative_decoding_enabled(&stage, false);
        while !cold_t2.is_finished() {
            cold_t2.step(&mut stage)?;
        }

        let mut cached_t2 = GenerationSession::new_with_positioned_image_spans(
            &stage,
            turn2_tokens.clone(),
            vec![make_span()],
            turn2_pos.clone(),
            greedy.clone(),
            vec![],
        )?;
        cached_t2.enable_prompt_cache("vision-scope".to_string());
        while !cached_t2.is_finished() {
            cached_t2.step(&mut stage)?;
        }
        assert_eq!(
            cached_t2.reused_prompt_tokens(),
            turn1_tokens.len(),
            "Turn 2 follow-up after M-RoPE image must reuse entire Turn 1 prefix"
        );
        assert_eq!(cached_t2.generated(), cold_t2.generated());

        // 4. Mismatched M-RoPE schedule (different 2D grid coordinates) must NOT falsely hit!
        let alt_pos = MropePositionIds::new(
            vec![0, 1, 2, 2, 2, 2, 6, 7, 8, 9],
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            vec![0, 1, 2, 2, 2, 2, 6, 7, 8, 9],
        )?;
        let mut mismatched = GenerationSession::new_with_positioned_image_spans(
            &stage,
            turn1_tokens.clone(),
            vec![make_span()],
            alt_pos,
            greedy.clone(),
            vec![],
        )?;
        mismatched.enable_prompt_cache("vision-scope".to_string());
        mismatched.step(&mut stage)?;
        assert_eq!(
            mismatched.reused_prompt_tokens(),
            0,
            "mismatched M-RoPE coordinates must never reuse a different M-RoPE snapshot"
        );

        // 5. Plain 1D text session with identical tokens must NOT falsely hit the M-RoPE snapshot!
        let mut plain_text = GenerationSession::new(&stage, turn1_tokens, greedy, vec![]);
        plain_text.enable_prompt_cache("vision-scope".to_string());
        plain_text.step(&mut stage)?;
        assert_eq!(
            plain_text.reused_prompt_tokens(),
            0,
            "plain 1D text request must never reuse an M-RoPE multimodal snapshot"
        );

        Ok(())
    }

    #[test]
    fn qwen4_and_mtp_disk_kv_persistence_roundtrip_and_block_reuse() -> Result<()> {
        use crate::disk_kv_cache::{
            CheckpointKind, SnapshotSource, flush_disk_kv_cache, load_best_snapshot, save_snapshot,
        };

        let dir = tempfile::tempdir()?;
        let target_path = dir.path().join("qwen4-disk-target.gguf");
        let mtp_path = dir.path().join("qwen4-disk-mtp.gguf");
        let kv_dir = dir.path().join("kv-store");
        write_synthetic_qwen4_gguf(&target_path, GgmlDType::Q5_0)?;
        write_synthetic_qwen4_mtp_gguf(&mtp_path)?;

        let mut stage = PipelineStage::from_gguf(
            &target_path,
            LayerRange::try_solo(SYNTH_LAYERS)?,
            &Device::Cpu,
            None,
        )?;
        assert!(
            stage.supports_disk_kv_cache(),
            "Qwen4 must report supports_disk_kv_cache() == true"
        );
        stage.attach_speculative_draft(&mtp_path)?;
        assert!(stage.supports_disk_kv_cache());

        // 1. Prefill a 67-token prompt (`67 % kpool(2) == 1`, so `idx_tail_k` is `Some`),
        //    save with MTP draft to disk, then extend to 68 tokens (`68 % 2 == 0`, `idx_tail_k == None`)
        //    and save again to verify invariant `layout.id()` and block reuse.
        let prompt_68: Vec<u32> = (0..68)
            .map(|i| ((i * 7 + 3) % (SYNTH_VOCAB - 4)) as u32 + 1)
            .collect();
        let prompt_67 = &prompt_68[..67];
        let follow_tokens = [41u32, 42, 43];

        let mut live = stage.new_session_state();
        let out_67 = stage.speculative_prefill_with_session(
            &mut live,
            StageInput::Tokens(prompt_67.to_vec()),
            prompt_67.len(),
            0,
        )?;
        let StageOutput::Logits(logits_67) = out_67 else {
            anyhow::bail!("expected logits");
        };
        save_snapshot(
            &kv_dir,
            256 * 1024 * 1024,
            SnapshotSource {
                scope: "q4-disk",
                draft: true,
                tokens: prompt_67,
                image_keys: &[],
                mrope_positions: None,
                mrope_decode_delta: None,
                cache: &live.cache,
                speculative: live.speculative_cache.as_ref(),
                sliding_layers: &[],
                sliding_draft_layers: &[],
                prefix_tags: &[],
                logits: Some(&logits_67),
                has_embedded_prompt: false,
                fixed_cache_allocation_tokens: live.fixed_cache_allocation_tokens,
                kind: CheckpointKind::Shared,
            },
        )?;
        flush_disk_kv_cache();

        // Advance 1 token to position 68 (`rem == 0`, `idx_tail_k == None`) and save a Turn checkpoint.
        let out_68 = stage.speculative_prefill_with_session(
            &mut live,
            StageInput::Tokens(vec![prompt_68[67]]),
            1,
            67,
        )?;
        let StageOutput::Logits(logits_68) = out_68 else {
            anyhow::bail!("expected logits");
        };
        save_snapshot(
            &kv_dir,
            256 * 1024 * 1024,
            SnapshotSource {
                scope: "q4-disk",
                draft: true,
                tokens: &prompt_68,
                image_keys: &[],
                mrope_positions: None,
                mrope_decode_delta: None,
                cache: &live.cache,
                speculative: live.speculative_cache.as_ref(),
                sliding_layers: &[],
                sliding_draft_layers: &[],
                prefix_tags: &[],
                logits: Some(&logits_68),
                has_embedded_prompt: false,
                fixed_cache_allocation_tokens: live.fixed_cache_allocation_tokens,
                kind: CheckpointKind::Turn,
            },
        )?;
        flush_disk_kv_cache();

        // Both checkpoints (rem=1 and rem=0) must share ONE invariant layout in `store.json`.
        let manifest_raw = std::fs::read_to_string(kv_dir.join("store.json"))?;
        let manifest_json: serde_json::Value = serde_json::from_str(&manifest_raw)?;
        assert_eq!(
            manifest_json["layouts"].as_array().map(Vec::len),
            Some(1),
            "Qwen4 disk layout.id() must remain invariant across tail/non-tail positions"
        );

        // Continue live reference for 3 tokens from position 68.
        let mut ref_logits = logits_68.clone();
        for (offset, &tok) in follow_tokens.iter().enumerate() {
            let StageOutput::Logits(l) = stage.speculative_prefill_with_session(
                &mut live,
                StageInput::Tokens(vec![tok]),
                1,
                68 + offset,
            )?
            else {
                anyhow::bail!("expected logits");
            };
            ref_logits = l;
        }
        // Also run a speculative verify pass on live reference to check MTP draft agreement!
        let ref_ver = stage
            .begin_speculative_verification(&mut live, 44, 4)?
            .expect("live MTP verify must run");
        let ref_proposed = ref_ver.proposed.clone();
        stage.abort_speculative_verification(&mut live, ref_ver);

        // 2. Restore from disk at 67 tokens (non-empty `idx_tail_k`) with MTP draft, advance
        //    prompt_68[67] + follow_tokens, and assert bit-identical target & MTP parity!
        let restored_67 =
            load_best_snapshot(&kv_dir, "q4-disk", prompt_67, &[], true, &Device::Cpu)?
                .expect("expected disk snapshot at 67 tokens");
        assert_eq!(restored_67.reused, 67);
        assert!(restored_67.speculative_cache.is_some());

        let mut state_67 = stage.new_session_state();
        state_67.cache = restored_67.cache;
        state_67.speculative_cache = restored_67.speculative_cache;
        state_67.next_position = 67;
        state_67.kv_cache_tokens = 67;
        let (cap, alloc) = crate::architectures::kv_cache_allocation_tokens(&state_67.cache)?;
        state_67.kv_cache_lane_capacity_tokens = cap;
        state_67.kv_cache_allocation_tokens = alloc;
        state_67.kv_token_budget.replace(0, 67);
        state_67.kv_token_budget.replace_allocated(0, alloc);

        let mut got_logits_67 = logits_67;
        for (pos, &tok) in (67..).zip(std::iter::once(&prompt_68[67]).chain(follow_tokens.iter())) {
            let StageOutput::Logits(l) = stage.speculative_prefill_with_session(
                &mut state_67,
                StageInput::Tokens(vec![tok]),
                1,
                pos,
            )?
            else {
                anyhow::bail!("expected logits");
            };
            got_logits_67 = l;
        }
        let diff_67 = max_abs_diff(&ref_logits, &got_logits_67)?;
        assert!(
            diff_67 < 1e-4,
            "Qwen4 disk restore (67 tok, non-empty idx_tail_k) diverged: max_abs_diff={diff_67}"
        );
        let got_ver = stage
            .begin_speculative_verification(&mut state_67, 44, 4)?
            .expect("restored MTP verify must run");
        assert_eq!(
            got_ver.proposed, ref_proposed,
            "restored Qwen4 MTP draft proposals diverged from live state"
        );
        stage.abort_speculative_verification(&mut state_67, got_ver);

        // 3. Also restore plain (draft=false) at 68 tokens (`idx_tail_k == None`) and verify parity!
        let restored_68 =
            load_best_snapshot(&kv_dir, "q4-disk", &prompt_68, &[], false, &Device::Cpu)?
                .expect("expected plain disk snapshot at 68 tokens");
        assert_eq!(restored_68.reused, 68);
        assert!(restored_68.speculative_cache.is_none());
        let mut state_68 = stage.new_session_state();
        state_68.cache = restored_68.cache;
        state_68.next_position = 68;
        state_68.kv_cache_tokens = 68;
        let (cap, alloc) = crate::architectures::kv_cache_allocation_tokens(&state_68.cache)?;
        state_68.kv_cache_lane_capacity_tokens = cap;
        state_68.kv_cache_allocation_tokens = alloc;
        state_68.kv_token_budget.replace(0, 68);
        state_68.kv_token_budget.replace_allocated(0, alloc);

        let mut got_logits_68 = logits_68;
        for (offset, &tok) in follow_tokens.iter().enumerate() {
            let StageOutput::Logits(l) = stage.forward_with_session(
                &mut state_68,
                StageInput::Tokens(vec![tok]),
                1,
                68 + offset,
            )?
            else {
                anyhow::bail!("expected logits");
            };
            got_logits_68 = l;
        }
        let diff_68 = max_abs_diff(&ref_logits, &got_logits_68)?;
        assert!(
            diff_68 < 1e-4,
            "Qwen4 plain disk restore (68 tok, empty idx_tail_k) diverged: max_abs_diff={diff_68}"
        );
        Ok(())
    }

    #[test]
    fn qwen4_and_mtp_mrope_multimodal_disk_kv_persistence_and_parity() -> Result<()> {
        use crate::disk_kv_cache::{
            CheckpointKind, SnapshotSource, flush_disk_kv_cache, load_best_snapshot_with_mrope,
            save_snapshot,
        };

        let dir = tempfile::tempdir()?;
        let target_path = dir.path().join("qwen4-mm-disk-target.gguf");
        let mtp_path = dir.path().join("qwen4-mm-disk-mtp.gguf");
        let kv_dir = dir.path().join("kv-store-mm");
        write_synthetic_qwen4_gguf(&target_path, GgmlDType::Q5_0)?;
        write_synthetic_qwen4_mtp_gguf(&mtp_path)?;

        let mut stage = PipelineStage::from_gguf(
            &target_path,
            LayerRange::try_solo(SYNTH_LAYERS)?,
            &Device::Cpu,
            None,
        )?;
        let mut options = crate::EngineOptions::default();
        options.speculative.allow_approximate = true;
        stage.set_options(options)?;
        stage.attach_speculative_draft(&mtp_path)?;

        // 1. Construct a 15-token Turn 1 multimodal M-RoPE prompt (15 % kpool(2) == 1 -> non-empty idx_tail_k!):
        //    [5 text] + [4-token 2x2 image] + [6 text] = 15 tokens.
        //    Max M-RoPE coordinate = 12, so decode_delta = 13 - 15 = -2.
        let mut turn1_tokens = vec![1u32, 2, 3, 4, 5, SYNTH_IMG, SYNTH_IMG, SYNTH_IMG, SYNTH_IMG];
        turn1_tokens.extend_from_slice(&[10, 11, 12, 13, 14, 15]);
        assert_eq!(turn1_tokens.len(), 15);
        let img_emb = stage.embed_tokens(&[20, 21, 22, 23])?;
        let digest = [0xCDu8; 32];
        let image_key = crate::architectures::ImageSpanKey {
            start: 5,
            len: 4,
            digest,
        };
        let turn1_pos = MropePositionIds::new(
            vec![0, 1, 2, 3, 4, 5, 5, 5, 5, 7, 8, 9, 10, 11, 12],
            vec![0, 1, 2, 3, 4, 5, 5, 6, 6, 7, 8, 9, 10, 11, 12],
            vec![0, 1, 2, 3, 4, 5, 6, 5, 6, 7, 8, 9, 10, 11, 12],
        )?;
        assert_eq!(turn1_pos.decode_delta(turn1_tokens.len())?, -2);

        // Cold Turn 1 speculative prefill baseline.
        let mut emb_pieces = vec![stage.embed_tokens(&turn1_tokens[..5])?, img_emb];
        emb_pieces.push(stage.embed_tokens(&turn1_tokens[9..])?);
        let turn1_emb = Tensor::cat(&emb_pieces.iter().collect::<Vec<_>>(), 0)?;
        let mut live = stage.new_session_state();
        let StageOutput::Logits(logits_t1) = stage.speculative_prefill_with_session(
            &mut live,
            StageInput::positioned_activations(turn1_emb, turn1_pos.clone())
                .with_tokens(turn1_tokens.clone()),
            turn1_tokens.len(),
            0,
        )?
        else {
            anyhow::bail!("expected logits");
        };
        assert_eq!(live.mrope_decode_delta, Some(-2));

        save_snapshot(
            &kv_dir,
            256 * 1024 * 1024,
            SnapshotSource {
                scope: "q4-mm-disk",
                draft: true,
                tokens: &turn1_tokens,
                image_keys: std::slice::from_ref(&image_key),
                mrope_positions: Some(&turn1_pos),
                mrope_decode_delta: live.mrope_decode_delta,
                cache: &live.cache,
                speculative: live.speculative_cache.as_ref(),
                sliding_layers: &[],
                sliding_draft_layers: &[],
                prefix_tags: &[],
                logits: Some(&logits_t1),
                has_embedded_prompt: true,
                fixed_cache_allocation_tokens: live.fixed_cache_allocation_tokens,
                kind: CheckpointKind::Turn,
            },
        )?;
        flush_disk_kv_cache();

        // Check immediate post-image MTP proposal at position 15 on live state (`pending_pos = [12, 12, 12]`).
        let live_t1_ver = stage
            .begin_speculative_verification(&mut live, 29, 4)?
            .expect("live MTP verify right after Turn 1 must run");
        let live_t1_proposed = live_t1_ver.proposed.clone();
        stage.abort_speculative_verification(&mut live, live_t1_ver);

        // Advance live reference by 4 follow-up tokens crossing kpool boundaries (15 -> 19),
        // forcing QsaLayerCache to pool idx_tail_k using restored idx_pos.
        let follow = [24u32, 25, 26, 27];
        let mut live_ext_t = turn1_pos.temporal().to_vec();
        let mut live_ext_h = turn1_pos.height().to_vec();
        let mut live_ext_w = turn1_pos.width().to_vec();
        for p in 15..19 {
            let c = (p as i64 - 2) as u32;
            live_ext_t.push(c);
            live_ext_h.push(c);
            live_ext_w.push(c);
        }
        let turn2_tokens: Vec<u32> = turn1_tokens.iter().copied().chain(follow).collect();
        let turn2_pos = MropePositionIds::new(live_ext_t, live_ext_h, live_ext_w)?;
        let mut ref_logits = logits_t1.clone();
        for (idx, &tok) in follow.iter().enumerate() {
            let pos = 15 + idx;
            let StageOutput::Logits(l) = stage.speculative_prefill_with_session(
                &mut live,
                StageInput::positioned_activations(
                    stage.embed_tokens(&[tok])?,
                    MropePositionIds::text_with_delta(pos, -2, 1)?,
                )
                .with_tokens(vec![tok]),
                1,
                pos,
            )?
            else {
                anyhow::bail!("expected logits");
            };
            ref_logits = l;
        }
        let ref_ver = stage
            .begin_speculative_verification(&mut live, 31, 4)?
            .expect("live MTP verify after M-RoPE extension must run");
        let ref_proposed = ref_ver.proposed.clone();
        stage.abort_speculative_verification(&mut live, ref_ver);
        stage.clear_session_state(&mut live);

        // 2. Restore Turn 1 from disk with draft enabled: check immediate MTP parity AND extension parity!
        let restored = load_best_snapshot_with_mrope(
            &kv_dir,
            "q4-mm-disk",
            &turn2_tokens,
            std::slice::from_ref(&image_key),
            Some(&turn2_pos),
            true,
            &Device::Cpu,
        )?
        .expect("expected M-RoPE disk snapshot hit");
        assert_eq!(restored.reused, 15);
        assert!(restored.has_embedded_prompt);
        assert_eq!(restored.mrope_decode_delta, Some(-2));
        assert!(restored.speculative_cache.is_some());
        let diff_t1 = max_abs_diff(&logits_t1, restored.logits.as_ref().unwrap())?;
        assert!(diff_t1 < 1e-4, "restored Turn 1 logits diverged: {diff_t1}");

        let mut state = stage.new_session_state();
        state.cache = restored.cache;
        state.speculative_cache = restored.speculative_cache;
        state.next_position = 15;
        state.kv_cache_tokens = 15;
        state.has_embedded_prompt = restored.has_embedded_prompt;
        state.mrope_decode_delta = restored.mrope_decode_delta;
        let (cap, alloc) = crate::architectures::kv_cache_allocation_tokens(&state.cache)?;
        state.kv_cache_lane_capacity_tokens = cap;
        state.kv_cache_allocation_tokens = alloc;
        state.kv_token_budget.replace(0, 15);
        state.kv_token_budget.replace_allocated(0, alloc);

        let restored_t1_ver = stage
            .begin_speculative_verification(&mut state, 29, 4)?
            .expect("restored MTP verify right after Turn 1 must run");
        assert_eq!(
            restored_t1_ver.proposed, live_t1_proposed,
            "restored Qwen4 M-RoPE MTP Turn-1 proposals diverged (check pending_pos / idx_pos)"
        );
        stage.abort_speculative_verification(&mut state, restored_t1_ver);

        let mut got_logits = restored.logits.unwrap();
        for (idx, &tok) in follow.iter().enumerate() {
            let pos = 15 + idx;
            let StageOutput::Logits(l) = stage.speculative_prefill_with_session(
                &mut state,
                StageInput::positioned_activations(
                    stage.embed_tokens(&[tok])?,
                    MropePositionIds::text_with_delta(pos, -2, 1)?,
                )
                .with_tokens(vec![tok]),
                1,
                pos,
            )?
            else {
                anyhow::bail!("expected logits");
            };
            got_logits = l;
        }
        let diff = max_abs_diff(&ref_logits, &got_logits)?;
        assert!(
            diff < 1e-4,
            "Qwen4 M-RoPE disk restore (15 tok, non-empty idx_tail_k) diverged: max_abs_diff={diff}"
        );
        let got_ver = stage
            .begin_speculative_verification(&mut state, 31, 4)?
            .expect("restored MTP verify after M-RoPE extension must run");
        assert_eq!(
            got_ver.proposed, ref_proposed,
            "restored Qwen4 M-RoPE MTP extension proposals diverged from live state"
        );
        stage.abort_speculative_verification(&mut state, got_ver);
        stage.clear_session_state(&mut state);

        // 3. Mismatched M-RoPE coordinates and plain 1D query must NOT hit the M-RoPE disk snapshot!
        let mut alt_w = turn1_pos.width().to_vec();
        alt_w[6] = 99;
        let alt_pos = MropePositionIds::new(
            turn1_pos.temporal().to_vec(),
            turn1_pos.height().to_vec(),
            alt_w,
        )?;
        assert!(
            load_best_snapshot_with_mrope(
                &kv_dir,
                "q4-mm-disk",
                &turn1_tokens,
                &[image_key],
                Some(&alt_pos),
                true,
                &Device::Cpu,
            )?
            .is_none(),
            "mismatched M-RoPE coordinates must not hit Qwen4 disk checkpoint"
        );
        assert!(
            load_best_snapshot_with_mrope(
                &kv_dir,
                "q4-mm-disk",
                &turn1_tokens,
                &[],
                None,
                true,
                &Device::Cpu,
            )?
            .is_none(),
            "plain 1D query must not hit Qwen4 M-RoPE disk checkpoint"
        );
        Ok(())
    }

    #[test]
    fn qwen4_budgets_pregrow_eviction_and_rollback_guards() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let target_path = dir.path().join("qwen4-guards.gguf");
        let mtp_path = dir.path().join("qwen4-guards-mtp.gguf");
        write_synthetic_qwen4_gguf(&target_path, GgmlDType::Q5_0)?;
        write_synthetic_qwen4_mtp_gguf(&mtp_path)?;

        let mut devices = vec![Device::Cpu];
        #[cfg(target_os = "macos")]
        if let Some(metal) = crate::test_metal_device() {
            devices.push(metal);
        }

        for device in devices {
            let mut stage = PipelineStage::from_gguf(
                &target_path,
                LayerRange::try_solo(SYNTH_LAYERS)?,
                &device,
                None,
            )?;
            assert!(!stage.decode_batch_uses_packed_cache());

            let st = load_stage_tensors(&target_path, LayerRange::solo(SYNTH_LAYERS), &device)?;
            let arch = Qwen4ExpStage::from_stage_tensors(st, None)?;
            let base_fixed = arch.fixed_cache_bytes(0)?;
            let verify_fixed = arch.fixed_cache_bytes(4)?;
            assert!(
                verify_fixed > base_fixed,
                "fixed_cache_bytes(4) ({verify_fixed}) must exceed fixed_cache_bytes(0) ({base_fixed}) on {device:?}"
            );
            if device.is_metal() {
                assert!(arch.prefill_scratch_bytes_per_row() > 0);
            } else {
                assert_eq!(arch.prefill_scratch_bytes_per_row(), 0);
            }

            stage.attach_speculative_draft(&mtp_path)?;
            assert!(
                stage.speculative_rollback_reserve_tokens() > 0,
                "attaching MTP draft must reserve non-zero speculative rollback tokens"
            );

            // Outer eviction must preserve live Qwen4 state instead of wiping the cache.
            let _ = stage.forward(StageInput::Tokens(vec![1, 2, 3, 4]), 4, 0)?;
            assert_eq!(stage.kv_cache_tokens(), 4);
            stage.evict_oldest(1);
            assert_eq!(
                stage.kv_cache_tokens(),
                4,
                "evict_oldest must preserve Qwen4 live state"
            );

            // QsaLayerCache::discard_newest without rollback snapshot must error when tail < rem.
            let k = Tensor::zeros((1, 2, 5, 16), DType::F16, &device)?;
            let v = Tensor::zeros((1, 2, 5, 16), DType::F16, &device)?;
            let kv = PreallocatedKvCache::from_f16(k, v)?;
            let mut qsa = QsaLayerCache {
                kv,
                kpool: 4,
                idx_tail_k: Some(Tensor::zeros((1, 16), DType::F16, &device)?),
                idx_pooled_k: Some(PreallocatedPooledK::from_initial_f16(&Tensor::zeros(
                    (1, 16),
                    DType::F16,
                    &device,
                )?)?),
                idx_tail_buf: None,
                idx_tail_owner: Arc::new(QsaTailBufOwner::new()),
                idx_pos: (0..5).map(|i| [i as u32; 3]).collect(),
                idx_rollback: None,
            };
            // Discarding 2 tokens brings retained to 3 (rem = 3 % 4 = 3), while tail only holds 1 row -> must Err!
            assert!(
                qsa.discard_newest(2).is_err(),
                "discard_newest without rollback snapshot must error when tail_len < rem"
            );
        }
        Ok(())
    }

    #[test]
    fn qsa_idx_tail_buf_cow_allows_linear_graph_decode_and_detaches_on_branch() -> Result<()> {
        let device = Device::Cpu;
        let kpool = 4usize;
        let make_cache = |len: usize| -> Result<QsaLayerCache> {
            let k = Tensor::zeros((1, 2, len, 16), DType::F16, &device)?;
            let v = Tensor::zeros((1, 2, len, 16), DType::F16, &device)?;
            let kv = PreallocatedKvCache::from_f16(k, v)?;
            let tail = (!len.is_multiple_of(kpool))
                .then(|| Tensor::zeros((len % kpool, 16), DType::F16, &device))
                .transpose()?;
            Ok(QsaLayerCache {
                kv,
                kpool,
                idx_tail_k: tail,
                idx_pooled_k: None,
                idx_tail_buf: Some(Tensor::zeros((kpool, 16), DType::F16, &device)?),
                idx_tail_owner: Arc::new(QsaTailBufOwner::new()),
                idx_pos: (0..len).map(|i| [i as u32; 3]).collect(),
                idx_rollback: None,
            })
        };

        // 1. Linear per-step CUDA-graph capture (checkpoint -> append -> drop) across an entire pool
        //    must keep reusing the same `idx_tail_buf` without detaching.
        let mut linear = make_cache(4)?;
        linear.idx_tail_k = None;
        for step in 4..8 {
            let cp = linear.checkpoint();
            assert!(!linear.prepare_idx_tail_buf_for_append(step, kpool));
            assert!(linear.idx_tail_buf.is_some());
            linear.kv.len = step + 1;
            linear.idx_tail_k = (!(step + 1).is_multiple_of(kpool))
                .then(|| Tensor::zeros(((step + 1) % kpool, 16), DType::F16, &device))
                .transpose()?;
            drop(cp);
        }

        // 2. Branching from a live len=5 checkpoint after another owner wrote slot 1 (len=6)
        //    must detach `idx_tail_buf` so sibling's slot 1 is preserved.
        let mut branch_a = make_cache(5)?;
        let mut branch_b = branch_a.checkpoint();
        assert!(!branch_a.prepare_idx_tail_buf_for_append(5, kpool));
        branch_a.kv.len = 6;
        branch_a.idx_tail_k = Some(Tensor::zeros((2, 16), DType::F16, &device)?);
        assert!(
            branch_b.prepare_idx_tail_buf_for_append(5, kpool),
            "branch resuming from shared len=5 checkpoint after len=6 write must detach"
        );
        assert!(branch_b.idx_tail_buf.is_none());
        drop(branch_a);

        // 3. Multi-checkpoint (C1 at len=5, advance to len=6, C2 at len=6, resume C1 at len=5)
        //    must detach while C2 is still alive.
        let mut base = make_cache(5)?;
        let mut c1 = base.checkpoint();
        assert!(!base.prepare_idx_tail_buf_for_append(5, kpool));
        base.kv.len = 6;
        base.idx_tail_k = Some(Tensor::zeros((2, 16), DType::F16, &device)?);
        let c2 = base.checkpoint();
        assert!(
            c1.prepare_idx_tail_buf_for_append(5, kpool),
            "resuming C1 while C2 holds len=6 tail view must detach"
        );
        assert!(c1.idx_tail_buf.is_none());
        drop(c2);
        drop(base);

        // 4. Failed-capture rollback: restore from checkpoint and drop mutated copy -> strong_count == 1
        //    so retrying at len=5 reuses `idx_tail_buf` without detaching.
        let mut failed = make_cache(5)?;
        let restored = failed.checkpoint();
        assert!(!failed.prepare_idx_tail_buf_for_append(5, kpool));
        drop(failed);
        let mut restored = restored;
        assert!(
            !restored.prepare_idx_tail_buf_for_append(5, kpool),
            "unique restored owner after failed capture rollback must reuse idx_tail_buf"
        );
        assert!(restored.idx_tail_buf.is_some());
        Ok(())
    }

    #[test]
    fn qwen4_decode_batch_matches_scalar_across_ragged_lanes_with_sparse_qsa_and_mrope_cpu_and_metal()
    -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("qwen4-decode-batch.gguf");
        write_synthetic_qwen4_gguf(&path, GgmlDType::Q5_0)?;

        let mut devices = vec![Device::Cpu];
        #[cfg(target_os = "macos")]
        if let Some(metal) = crate::test_metal_device() {
            devices.push(metal);
        }

        let prompt_short = vec![1u32, 5, 9];
        // 10 tokens (> SYNTH_IDX_TOPK = 4) triggers sparse QSA k-pool indexing + tail.
        let prompt_sparse = vec![2u32, 6, 10, 14, 18, 22, 26, 30, 34, 38];
        // Multimodal M-RoPE prompt: 2 text + 4 image (2x2) + 2 text -> decode delta = -2.
        let prompt_mm = vec![1u32, 2, SYNTH_IMG, SYNTH_IMG, SYNTH_IMG, SYNTH_IMG, 10, 11];
        let mm_pos = MropePositionIds::new(
            vec![0, 1, 2, 2, 2, 2, 4, 5],
            vec![0, 1, 2, 2, 3, 3, 4, 5],
            vec![0, 1, 2, 3, 2, 3, 4, 5],
        )?;
        let decode_steps: [[u32; 3]; 4] = [[13, 42, 15], [17, 46, 19], [21, 50, 23], [25, 54, 27]];

        for device in devices {
            let mut stage = PipelineStage::from_gguf(
                &path,
                LayerRange::try_solo(SYNTH_LAYERS)?,
                &device,
                None,
            )?;
            assert!(stage.supports_decode_batch());
            assert!(!stage.decode_batch_uses_packed_cache());

            let img_emb = stage.embed_tokens(&[20, 21, 22, 23])?;
            let prefix = stage.embed_tokens(&prompt_mm[..2])?;
            let suffix = stage.embed_tokens(&prompt_mm[6..])?;
            let mm_emb = Tensor::cat(&[&prefix, &img_emb, &suffix], 0)?;
            let mm_input = StageInput::positioned_activations(mm_emb, mm_pos.clone())
                .with_tokens(prompt_mm.clone());

            // Reference scalar sessions.
            let mut ref_a = stage.new_session_state();
            let mut ref_b = stage.new_session_state();
            let mut ref_c = stage.new_session_state();
            stage.prefill_with_session(
                &mut ref_a,
                StageInput::Tokens(prompt_short.clone()),
                prompt_short.len(),
                0,
            )?;
            stage.prefill_with_session(
                &mut ref_b,
                StageInput::Tokens(prompt_sparse.clone()),
                prompt_sparse.len(),
                0,
            )?;
            stage.prefill_with_session(&mut ref_c, mm_input.clone(), prompt_mm.len(), 0)?;
            ref_c.mrope_decode_delta = Some(-2);

            // Batched sessions with identical prefixes.
            let mut bat_a = stage.new_session_state();
            let mut bat_b = stage.new_session_state();
            let mut bat_c = stage.new_session_state();
            stage.prefill_with_session(
                &mut bat_a,
                StageInput::Tokens(prompt_short.clone()),
                prompt_short.len(),
                0,
            )?;
            stage.prefill_with_session(
                &mut bat_b,
                StageInput::Tokens(prompt_sparse.clone()),
                prompt_sparse.len(),
                0,
            )?;
            stage.prefill_with_session(&mut bat_c, mm_input, prompt_mm.len(), 0)?;
            bat_c.mrope_decode_delta = Some(-2);

            let tol = if device.is_metal() { 2e-3 } else { 1e-4 };
            for (step_idx, toks) in decode_steps.iter().enumerate() {
                let pos_a = ref_a.next_position;
                let ref_logits_a = extract_logits(stage.forward_with_session(
                    &mut ref_a,
                    StageInput::Tokens(vec![toks[0]]),
                    1,
                    pos_a,
                )?)?;
                let pos_b = ref_b.next_position;
                let ref_logits_b = extract_logits(stage.forward_with_session(
                    &mut ref_b,
                    StageInput::Tokens(vec![toks[1]]),
                    1,
                    pos_b,
                )?)?;
                let pos_c = ref_c.next_position;
                let mm_pos_step = MropePositionIds::text_with_delta(pos_c, -2, 1)?;
                let mm_in = StageInput::positioned_activations(
                    stage.embed_tokens(&[toks[2]])?,
                    mm_pos_step,
                )
                .with_tokens(vec![toks[2]]);
                let ref_logits_c =
                    extract_logits(stage.forward_with_session(&mut ref_c, mm_in, 1, pos_c)?)?;

                let bat_logits = stage.forward_decode_batch_with_sessions(
                    &mut [&mut bat_a, &mut bat_b, &mut bat_c],
                    toks,
                )?;
                assert_eq!(bat_logits.len(), 3);
                for (lane, (ref_l, bat_l)) in [ref_logits_a, ref_logits_b, ref_logits_c]
                    .iter()
                    .zip(&bat_logits)
                    .enumerate()
                {
                    let diff = max_abs_diff(ref_l, bat_l)?;
                    assert!(
                        diff < tol,
                        "decode batch parity mismatch on {device:?} step={step_idx} lane={lane}: max_abs_diff={diff} (tol={tol})"
                    );
                }
            }

            // Verify cache states remain valid for a subsequent scalar decode step on every lane.
            let tail_tok = 7u32;
            let ref_tail_pos = ref_b.next_position;
            let ref_tail = extract_logits(stage.forward_with_session(
                &mut ref_b,
                StageInput::Tokens(vec![tail_tok]),
                1,
                ref_tail_pos,
            )?)?;
            let bat_tail_pos = bat_b.next_position;
            let bat_tail = extract_logits(stage.forward_with_session(
                &mut bat_b,
                StageInput::Tokens(vec![tail_tok]),
                1,
                bat_tail_pos,
            )?)?;
            let diff = max_abs_diff(&ref_tail, &bat_tail)?;
            assert!(
                diff < tol,
                "post-batch scalar continuation mismatch on {device:?}: max_abs_diff={diff}"
            );

            drop((ref_a, ref_b, ref_c, bat_a, bat_b, bat_c));
            assert_eq!(stage.total_kv_cache_tokens(), 0);
            assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        }
        Ok(())
    }

    #[test]
    fn qwen4_speculative_batch_matches_single_lane_mtp_with_mrope_and_rollback_cpu_and_metal()
    -> Result<()> {
        let dir = tempfile::tempdir()?;
        let target_path = dir.path().join("qwen4-spec-batch-target.gguf");
        let mtp_path = dir.path().join("qwen4-spec-batch-mtp.gguf");
        write_synthetic_qwen4_gguf(&target_path, GgmlDType::Q5_0)?;
        write_synthetic_qwen4_mtp_gguf(&mtp_path)?;

        let mut devices = vec![Device::Cpu];
        #[cfg(target_os = "macos")]
        if let Some(metal) = crate::test_metal_device() {
            devices.push(metal);
        }

        let prompt_a = vec![1u32, 4, 7, 10, 13];
        let prompt_b = vec![2u32, 5, 8, 11, 14, 17, 20, 23, 26];
        let prompt_mm = vec![
            1u32, 2, SYNTH_IMG, SYNTH_IMG, SYNTH_IMG, SYNTH_IMG, 10, 11, 12, 13,
        ];
        let mm_pos = MropePositionIds::new(
            vec![0, 1, 2, 2, 2, 2, 4, 5, 6, 7],
            vec![0, 1, 2, 2, 3, 3, 4, 5, 6, 7],
            vec![0, 1, 2, 3, 2, 3, 4, 5, 6, 7],
        )?;

        for device in devices {
            let mut stage = PipelineStage::from_gguf(
                &target_path,
                LayerRange::try_solo(SYNTH_LAYERS)?,
                &device,
                None,
            )?;
            let mut opts = crate::EngineOptions::default();
            opts.speculative.allow_approximate = true;
            opts.speculative.shared_verification = true;
            opts.speculative.fallback = false;
            stage.set_options(opts)?;
            stage.attach_speculative_draft(&mtp_path)?;
            assert!(
                stage.supports_speculative_batch(),
                "Qwen4 MTP stage must support shared speculative batching on {device:?}"
            );
            assert_eq!(stage.effective_speculative_block_size()?, Some(4));

            let img_emb = stage.embed_tokens(&[20, 21, 22, 23])?;
            let make_mm_span = || crate::architectures::ImageEmbeddingSpan {
                start: 2,
                embeddings: img_emb.clone(),
                bidirectional: false,
                digest: Some([0xCDu8; 32]),
            };

            let greedy = SamplingParams {
                temperature: 0.0,
                max_tokens: 10,
                ..Default::default()
            };

            // 1. Greedy single-lane MTP reference vs shared speculative batch (including M-RoPE lane!).
            let mut ref_a =
                GenerationSession::new(&stage, prompt_a.clone(), greedy.clone(), vec![]);
            let mut ref_b =
                GenerationSession::new(&stage, prompt_b.clone(), greedy.clone(), vec![]);
            let mut ref_c = GenerationSession::new_with_positioned_image_spans(
                &stage,
                prompt_mm.clone(),
                vec![make_mm_span()],
                mm_pos.clone(),
                greedy.clone(),
                vec![],
            )?;
            while !ref_a.is_finished() {
                ref_a.step(&mut stage)?;
            }
            while !ref_b.is_finished() {
                ref_b.step(&mut stage)?;
            }
            while !ref_c.is_finished() {
                ref_c.step(&mut stage)?;
            }

            let mut bat_a =
                GenerationSession::new(&stage, prompt_a.clone(), greedy.clone(), vec![]);
            let mut bat_b =
                GenerationSession::new(&stage, prompt_b.clone(), greedy.clone(), vec![]);
            let mut bat_c = GenerationSession::new_with_positioned_image_spans(
                &stage,
                prompt_mm.clone(),
                vec![make_mm_span()],
                mm_pos.clone(),
                greedy.clone(),
                vec![],
            )?;
            // Prefill all three sessions first.
            bat_a.step(&mut stage)?;
            bat_b.step(&mut stage)?;
            bat_c.step(&mut stage)?;
            assert!(bat_a.can_speculative_batch(&stage));
            assert!(bat_b.can_speculative_batch(&stage));
            assert!(bat_c.can_speculative_batch(&stage));

            let mut batch_rounds = 0usize;
            while !(bat_a.is_finished() && bat_b.is_finished() && bat_c.is_finished()) {
                if bat_a.can_speculative_batch(&stage)
                    && bat_b.can_speculative_batch(&stage)
                    && bat_c.can_speculative_batch(&stage)
                {
                    let res = GenerationSession::step_speculative_batch(
                        &mut stage,
                        &mut [&mut bat_a, &mut bat_b, &mut bat_c],
                    )
                    .map_err(|e| anyhow::anyhow!("step_speculative_batch failed: {e:?}"))?;
                    for lane_res in res {
                        lane_res?;
                    }
                    batch_rounds += 1;
                } else {
                    for s in [&mut bat_a, &mut bat_b, &mut bat_c] {
                        if !s.is_finished() {
                            s.step(&mut stage)?;
                        }
                    }
                }
            }
            assert!(
                batch_rounds >= 2,
                "expected at least 2 shared speculative verification rounds on {device:?}, got {batch_rounds}"
            );
            assert_eq!(bat_a.generated(), ref_a.generated());
            assert_eq!(bat_b.generated(), ref_b.generated());
            assert_eq!(bat_c.generated(), ref_c.generated());
            drop((ref_a, ref_b, ref_c, bat_a, bat_b, bat_c));

            // 2. Temperature > 0 (DraftSampling rejection sampling) across concurrent lanes.
            let sampled_params = SamplingParams {
                temperature: 0.7,
                top_k: 8,
                top_p: 0.9,
                max_tokens: 10,
                ..Default::default()
            };
            let mut s0 =
                GenerationSession::new(&stage, prompt_a.clone(), sampled_params.clone(), vec![]);
            let mut s1 =
                GenerationSession::new(&stage, prompt_b.clone(), sampled_params.clone(), vec![]);
            s0.step(&mut stage)?;
            s1.step(&mut stage)?;
            let mut sampled_batch_rounds = 0usize;
            while !(s0.is_finished() && s1.is_finished()) {
                if s0.can_speculative_batch(&stage) && s1.can_speculative_batch(&stage) {
                    let res = GenerationSession::step_speculative_batch(
                        &mut stage,
                        &mut [&mut s0, &mut s1],
                    )
                    .map_err(|e| anyhow::anyhow!("sampled step_speculative_batch failed: {e:?}"))?;
                    for lane_res in res {
                        lane_res?;
                    }
                    sampled_batch_rounds += 1;
                } else {
                    if !s0.is_finished() {
                        s0.step(&mut stage)?;
                    }
                    if !s1.is_finished() {
                        s1.step(&mut stage)?;
                    }
                }
            }
            assert!(sampled_batch_rounds >= 1);
            assert_eq!(s0.generated().len(), 10);
            assert_eq!(s1.generated().len(), 10);
            drop((s0, s1));

            assert_eq!(stage.total_kv_cache_tokens(), 0);
            assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        }
        Ok(())
    }

    #[test]
    fn qwen4_batched_decode_syncs_mtp_cache_and_resumes_single_lane_speculative_cpu_and_metal()
    -> Result<()> {
        let dir = tempfile::tempdir()?;
        let target_path = dir.path().join("qwen4-hybrid-target.gguf");
        let mtp_path = dir.path().join("qwen4-hybrid-mtp.gguf");
        write_synthetic_qwen4_gguf(&target_path, GgmlDType::Q5_0)?;
        write_synthetic_qwen4_mtp_gguf(&mtp_path)?;

        let mut devices = vec![Device::Cpu];
        #[cfg(target_os = "macos")]
        if let Some(metal) = crate::test_metal_device() {
            devices.push(metal);
        }

        let prompt_a = vec![1u32, 4, 7, 10, 13];
        let prompt_b = vec![2u32, 5, 8, 11, 14, 17, 20, 23, 26];
        let prompt_mm = vec![
            1u32, 2, SYNTH_IMG, SYNTH_IMG, SYNTH_IMG, SYNTH_IMG, 10, 11, 12, 13,
        ];
        let mm_pos = MropePositionIds::new(
            vec![0, 1, 2, 2, 2, 2, 4, 5, 6, 7],
            vec![0, 1, 2, 2, 3, 3, 4, 5, 6, 7],
            vec![0, 1, 2, 3, 2, 3, 4, 5, 6, 7],
        )?;

        for device in devices {
            let mut stage = PipelineStage::from_gguf(
                &target_path,
                LayerRange::try_solo(SYNTH_LAYERS)?,
                &device,
                None,
            )?;
            let mut opts = crate::EngineOptions::default();
            opts.speculative.allow_approximate = true;
            opts.speculative.shared_verification = false;
            opts.speculative.fallback = false;
            stage.set_options(opts)?;
            stage.attach_speculative_draft(&mtp_path)?;
            assert!(stage.prefers_decode_batch_over_speculative());

            let img_emb = stage.embed_tokens(&[20, 21, 22, 23])?;
            let make_mm_span = || crate::architectures::ImageEmbeddingSpan {
                start: 2,
                embeddings: img_emb.clone(),
                bidirectional: false,
                digest: Some([0xEFu8; 32]),
            };
            let greedy = SamplingParams {
                temperature: 0.0,
                max_tokens: 12,
                ..Default::default()
            };

            // Reference single-lane runs (MTP active from start to finish).
            let mut ref_a =
                GenerationSession::new(&stage, prompt_a.clone(), greedy.clone(), vec![]);
            let mut ref_c = GenerationSession::new_with_positioned_image_spans(
                &stage,
                prompt_mm.clone(),
                vec![make_mm_span()],
                mm_pos.clone(),
                greedy.clone(),
                vec![],
            )?;
            while !ref_a.is_finished() {
                ref_a.step(&mut stage)?;
            }
            while !ref_c.is_finished() {
                ref_c.step(&mut stage)?;
            }

            // Concurrent sessions: prefill, run 4 tensor-batched decode steps
            // (with batched 1-layer MTP cache sync), then drop peer lanes and
            // finish solo via MTP speculative decoding.
            let mut bat_a =
                GenerationSession::new(&stage, prompt_a.clone(), greedy.clone(), vec![]);
            let mut bat_b =
                GenerationSession::new(&stage, prompt_b.clone(), greedy.clone(), vec![]);
            let mut bat_c = GenerationSession::new_with_positioned_image_spans(
                &stage,
                prompt_mm.clone(),
                vec![make_mm_span()],
                mm_pos.clone(),
                greedy.clone(),
                vec![],
            )?;
            bat_a.step(&mut stage)?;
            bat_b.step(&mut stage)?;
            bat_c.step(&mut stage)?;

            for _ in 0..4 {
                assert!(bat_a.decode_batch_position(&stage).is_some());
                assert!(bat_b.decode_batch_position(&stage).is_some());
                assert!(bat_c.decode_batch_position(&stage).is_some());
                GenerationSession::step_decode_batch(
                    &mut stage,
                    &mut [&mut bat_a, &mut bat_b, &mut bat_c],
                )
                .map_err(|e| anyhow::anyhow!("hybrid step_decode_batch failed: {e:?}"))?;
            }
            assert_eq!(bat_a.speculative_stats().passes, 0);
            assert_eq!(bat_c.speculative_stats().passes, 0);

            // Drop lane B and resume solo MTP on both lane A and M-RoPE lane C!
            drop(bat_b);
            while !bat_a.is_finished() {
                bat_a.step(&mut stage)?;
            }
            while !bat_c.is_finished() {
                bat_c.step(&mut stage)?;
            }
            assert!(
                bat_a.speculative_stats().passes >= 1,
                "lane A must seamlessly resume MTP after batched decode on {device:?}"
            );
            assert!(
                bat_c.speculative_stats().passes >= 1,
                "M-RoPE lane C must seamlessly resume MTP after batched decode on {device:?}"
            );
            assert_eq!(bat_a.generated(), ref_a.generated());
            assert_eq!(bat_c.generated(), ref_c.generated());

            drop((ref_a, ref_c, bat_a, bat_c));
            assert_eq!(stage.total_kv_cache_tokens(), 0);
            assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        }
        Ok(())
    }
}
