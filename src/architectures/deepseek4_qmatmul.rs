//! Packed matmul for DeepSeek V4/V4.1 GGUF tensors, including IQ1_S.
//!
//! IQ1_S decodes directly to F32. The V4.1 Q8_0 path multiplies an eight-value
//! F32 dot by the F32-promoted block scale rather than decoding to half weights;
//! default constructors keep the Q8_0 half decode used by V4.
//! A test-only matrix selector decodes Q8 weights directly to F32 SIMD-group
//! operands; see `deepseek4_q8_mma` for its bounded 2D contract.

use std::sync::Arc;

#[cfg(target_os = "macos")]
use anyhow::Context;
use anyhow::Result;
use candle_core::Tensor;

use crate::deepseek4_gguf::{DeepSeek4DType, RawTensor};

#[cfg(target_os = "macos")]
#[path = "deepseek4_q8_mma.rs"]
mod q8_mma;

#[cfg(target_os = "macos")]
#[path = "deepseek4_prefill_mm.rs"]
pub(crate) mod prefill_mm;

thread_local! {
    static PACKED_REUSE4_ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static Q8_PREFILL_MATRIX_ENABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Keep the mixed-quant selector local to one Coder forward and restore it on errors.
pub(crate) struct PackedReuse4Scope(bool, std::marker::PhantomData<std::rc::Rc<()>>);
impl PackedReuse4Scope {
    pub(crate) fn enter(enabled: bool) -> Self {
        Self(
            PACKED_REUSE4_ENABLED.with(|v| v.replace(enabled)),
            std::marker::PhantomData,
        )
    }
}
impl Drop for PackedReuse4Scope {
    fn drop(&mut self) {
        PACKED_REUSE4_ENABLED.with(|v| v.set(self.0));
    }
}
#[cfg(all(test, target_os = "macos"))]
pub(crate) fn with_packed_reuse4_enabled<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let _restore = PackedReuse4Scope::enter(enabled);
    f()
}

/// Test-only selector for the Q8_0 SIMD-group matrix prefill path; there is no
/// environment or user-facing flag and release builds never select it.
/// Restores the previous selector on return or unwind, including nested scopes.
#[cfg(all(test, target_os = "macos"))]
pub(crate) fn with_q8_prefill_matrix_enabled<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            Q8_PREFILL_MATRIX_ENABLED.with(|v| v.set(self.0));
        }
    }
    let _restore = Restore(Q8_PREFILL_MATRIX_ENABLED.with(|v| v.replace(enabled)));
    f()
}

#[cfg(target_os = "macos")]
thread_local! {
    static BOUNDED_PREFILL_DEVICE: std::cell::Cell<Option<candle_core::metal_backend::DeviceId>> =
        const { std::cell::Cell::new(None) };
}

/// Allocation policy for strict admitted tiled producers, not a math selector.
/// Device-local, nested and unwind-safe; ordinary row work stays outside.
#[cfg(target_os = "macos")]
pub(crate) struct BoundedPrefillScope {
    previous: Option<candle_core::metal_backend::DeviceId>,
    _thread: std::marker::PhantomData<std::rc::Rc<()>>,
}
#[cfg(target_os = "macos")]
impl BoundedPrefillScope {
    pub(crate) fn enter(device: &candle_core::Device, v2: bool) -> Result<Self> {
        let id = if device.is_metal() && (v2 || Q8_PREFILL_MATRIX_ENABLED.with(|v| v.get())) {
            Some(device.as_metal_device()?.id())
        } else {
            None
        };
        Ok(Self {
            previous: BOUNDED_PREFILL_DEVICE.with(|v| v.replace(id)),
            _thread: std::marker::PhantomData,
        })
    }
}
#[cfg(target_os = "macos")]
impl Drop for BoundedPrefillScope {
    fn drop(&mut self) {
        BOUNDED_PREFILL_DEVICE.with(|v| v.set(self.previous));
    }
}
#[cfg(target_os = "macos")]
pub(crate) fn bounded_prefill_output(device: &candle_core::MetalDevice) -> bool {
    BOUNDED_PREFILL_DEVICE.with(|v| v.get() == Some(device.id()))
}

/// A V4 weight matrix. The matrix stays in GGUF byte form until the fused
/// Metal kernel consumes it.
pub struct DeepSeek4QMatMul {
    weights: Arc<RawTensor>,
    dense_weights: Option<Tensor>,
    out_dim: usize,
    in_dim: usize,
    v41_q8: bool,
}

impl DeepSeek4QMatMul {
    /// Validate and retain a rank-2 raw GGUF weight matrix.
    ///
    /// The weight bytes remain in their packed representation until `forward`
    /// is called, unless the dense device constructor is used.
    pub fn new(weights: Arc<RawTensor>) -> Result<Self> {
        anyhow::ensure!(
            weights.shape().len() == 2,
            "DeepSeek V4 matmul needs a rank-2 weight, got {:?}",
            weights.shape()
        );
        let [out_dim, in_dim] = [weights.shape()[0], weights.shape()[1]];
        anyhow::ensure!(
            out_dim > 0 && in_dim > 0,
            "DeepSeek V4 matmul dimensions are empty"
        );
        anyhow::ensure!(
            weights.byte_len() == weight_byte_len(weights.dtype(), out_dim, in_dim)?,
            "DeepSeek V4 packed weight length does not match its shape"
        );
        Ok(Self {
            weights,
            dense_weights: None,
            out_dim,
            in_dim,
            v41_q8: false,
        })
    }

    /// Build a matrix and keep dense weights on the target device.
    ///
    /// Router and hyper-connection weights in V4 are small BF16/F32 tensors.
    /// Keeping their decoded form avoids a device-to-host read on every token.
    pub fn new_on_device(weights: Arc<RawTensor>, device: &candle_core::Device) -> Result<Self> {
        let mut result = Self::new(weights)?;
        if is_dense(result.dtype()) {
            result.dense_weights = Some(dense_f32(&result.weights, device)?);
        }
        Ok(result)
    }

    /// Opt into Maya V4.1 Q8_0 decode arithmetic for every independent row.
    /// Returns F32; the caller owns BF16 input/output rounding boundaries.
    /// Other dtypes retain `new_on_device` behavior. No dense Q8 materialization.
    ///
    /// Source: audreyt/ds4 0dff39f91721bcf3472813c6d2bebf9353df2a1a,
    /// metal/dense.metal:87-125,285-368; ds4_metal.m:5403-5417,19714-19716.
    pub fn new_v41_on_device(
        weights: Arc<RawTensor>,
        device: &candle_core::Device,
    ) -> Result<Self> {
        let mut result = Self::new_on_device(weights, device)?;
        result.v41_q8 = result.dtype() == DeepSeek4DType::Q8_0;
        Ok(result)
    }

    /// Return the packed or dense GGUF dtype of this matrix.
    pub fn dtype(&self) -> DeepSeek4DType {
        self.weights.dtype()
    }

    /// Return the matrix output width.
    pub fn out_dim(&self) -> usize {
        self.out_dim
    }

    /// Return the matrix input width.
    pub fn in_dim(&self) -> usize {
        self.in_dim
    }

    /// Return the resident dense F32 weight matrix `[out_dim, in_dim]`, if any.
    pub(crate) fn dense_weights(&self) -> Option<&Tensor> {
        self.dense_weights.as_ref()
    }

    /// Underlying packed byte tensor (used by Metal expert cache unit tests
    /// to verify in-place `MTLBuffer` recycling).
    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn raw_bytes(&self) -> &Tensor {
        self.weights.bytes()
    }

    /// Multiply an f32 tensor of rank two or greater by this matrix.
    ///
    /// Returns an error for non-f32 input, rank below two, or a mismatched
    /// final dimension. Packed weights use the available fused backend.
    pub fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.forward_impl(input, false)
    }

    /// Batched attention-prefill projections (QA, KV, QB and output-B shapes).
    /// V4.1 Q8_0 inputs of 2..=32 rows use the `rows_seq4` kernel; other
    /// shapes and formats fall back to the ordinary scalar/decode paths.
    pub(crate) fn forward_attention_prefill(&self, input: &Tensor) -> Result<Tensor> {
        #[cfg(target_os = "macos")]
        if matches!(
            (self.in_dim, self.out_dim),
            (1280, 32768) | (8192, 5120) | (5120, 1280) | (5120, 512)
        ) && let Some(output) = self.try_prefill_matrix(input)?
        {
            return Ok(output);
        }
        #[cfg(target_os = "macos")]
        if self.v41_q8
            && input.device().is_metal()
            && input.rank() == 2
            && input.dtype() == candle_core::DType::F32
            && input.is_contiguous()
            && input.dim(1)? == self.in_dim
            && (2..=8192).contains(&input.dim(0)?)
            && matches!(
                (self.in_dim, self.out_dim),
                (1280, 32768) | (8192, 5120) | (5120, 1280) | (5120, 512)
            )
        {
            let kind = if input.dim(0)? <= 32 {
                metal::KernelKind::V41Q8RowsSeq4
            } else {
                metal::KernelKind::V41Q8RowsSeq4Wide
            };
            return Ok(metal::forward_with_mode(
                self.weights.bytes(),
                input,
                self.dtype(),
                self.out_dim,
                self.in_dim,
                kind,
                false,
            )?);
        }
        if matches!(
            self.dtype(),
            DeepSeek4DType::Q5K
                | DeepSeek4DType::IQ1M
                | DeepSeek4DType::IQ2XXS
                | DeepSeek4DType::IQ2XS
                | DeepSeek4DType::Q2K
        ) {
            self.forward_prefill_rows(input)
        } else {
            self.forward(input)
        }
    }

    /// Joined 2D projection used by batched compressor/indexer, Engram and
    /// shared-FFN prefill. When native prefill is active, V4.1 Q8_0 inputs use
    /// the native prefill matmul. The optional SIMD-group matrix path requires
    /// V4.1 Q8_0, T=2..=512, 0<K,M<=65536, K divisible by 32, contiguous F32
    /// input and packed U8 weights on one Metal device with checked spans and
    /// Q8 alignment. Unsupported geometry, device or pipeline falls back to the
    /// ordinary forward before anything is enqueued; encoding or allocation
    /// errors are propagated with no partial fallback. Rank-3/grouped inputs
    /// never use the matrix path.
    ///
    /// The matrix path adds no retained carrier and uses 8192 transient
    /// threadgroup bytes per workgroup (128 threads, ceil(M/32) x ceil(T/16)
    /// groups). Callers keep input/output/weight owners alive until their GPU
    /// fence. Finite half scales decode exactly to F32; NaN/Inf are not clamped.
    /// Its F32 reduction order differs from the scalar path.
    pub(crate) fn forward_prefill_matrix(&self, input: &Tensor) -> Result<Tensor> {
        #[cfg(target_os = "macos")]
        if prefill_mm::active()
            && self.v41_q8
            && self.dtype() == DeepSeek4DType::Q8_0
            && input.rank() == 2
            && input.dims()[0] > 1
        {
            return prefill_mm::dense(self.weights.bytes(), input, self.in_dim, self.out_dim);
        }
        #[cfg(target_os = "macos")]
        if let Some(output) = self.try_prefill_matrix(input)? {
            return Ok(output);
        }
        #[cfg(target_os = "macos")]
        if input.rank() == 2
            && input.device().is_metal()
            && is_dense(self.dtype())
            && bounded_prefill_output(input.device().as_metal_device()?)
        {
            // Same Candle MLX GEMM, with its destination allocated directly.
            // A pooled destination could exceed the bounded tile owner charge.
            let weight = self
                .dense_weights
                .as_ref()
                .context("missing resident dense matrix")?;
            return dense_prefill_bounded(input, weight, self.in_dim, self.out_dim);
        }
        if matches!(
            self.dtype(),
            DeepSeek4DType::Q5K
                | DeepSeek4DType::IQ1M
                | DeepSeek4DType::IQ2XXS
                | DeepSeek4DType::IQ2XS
                | DeepSeek4DType::Q2K
        ) {
            self.forward_prefill_rows(input)
        } else {
            self.forward(input)
        }
    }

    #[cfg(target_os = "macos")]
    fn try_prefill_matrix(&self, input: &Tensor) -> Result<Option<Tensor>> {
        if !self.v41_q8
            || self.dtype() != DeepSeek4DType::Q8_0
            || !Q8_PREFILL_MATRIX_ENABLED.with(|v| v.get())
        {
            return Ok(None);
        }
        Ok(q8_mma::try_forward(
            self.weights.bytes(),
            input,
            self.in_dim,
            self.out_dim,
        )?)
    }

    /// Project prompt rows of a packed Coder format. On qualified Metal 4
    /// devices this is one tiled matmul whose rows do not depend on the batch
    /// size; elsewhere, or for other formats, it keeps the decode-row kernels.
    pub(crate) fn forward_prefill_rows(&self, input: &Tensor) -> Result<Tensor> {
        #[cfg(target_os = "macos")]
        if let Some(output) = prefill_mm::dense_packed(
            self.weights.bytes(),
            input,
            self.dtype(),
            self.in_dim,
            self.out_dim,
        )? {
            return Ok(output);
        }
        self.forward_decode_rows(input)
    }

    /// Unrounded K=64 `Q8_0` prompt projection (e.g. Engram KV `[25600, 6144]`).
    /// Falls back to [`forward_prefill_rows`] when unsupported.
    pub(crate) fn forward_prefill_rows_q8_k64(&self, input: &Tensor) -> Result<Tensor> {
        #[cfg(target_os = "macos")]
        if self.dtype() == DeepSeek4DType::Q8_0
            && let Some(out) =
                prefill_mm::dense_q8_k64(self.weights.bytes(), input, self.in_dim, self.out_dim)?
        {
            return Ok(out);
        }
        self.forward_prefill_rows(input)
    }

    /// Project prompt rows of a packed `Q8_0` matrix with BF16 rounding fused
    /// into the tile store epilogue. Returns `None` when unsupported.
    pub(crate) fn forward_prefill_rows_bf16(&self, input: &Tensor) -> Result<Option<Tensor>> {
        if self.dtype() != DeepSeek4DType::Q8_0 {
            return Ok(None);
        }
        #[cfg(target_os = "macos")]
        {
            prefill_mm::dense_q8_bf16(self.weights.bytes(), input, self.in_dim, self.out_dim)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = input;
            Ok(None)
        }
    }

    /// Fused `Q8_0` `gate` + `up` + BF16 clamped SwiGLU tiled prompt projection.
    pub(crate) fn forward_prefill_pair_swiglu_bf16(
        gate: &Self,
        up: &Self,
        input: &Tensor,
    ) -> Result<Option<Tensor>> {
        if gate.dtype() != DeepSeek4DType::Q8_0
            || up.dtype() != DeepSeek4DType::Q8_0
            || gate.in_dim != up.in_dim
            || gate.out_dim != up.out_dim
        {
            return Ok(None);
        }
        #[cfg(target_os = "macos")]
        {
            prefill_mm::dense_q8_pair_swiglu_bf16(
                gate.weights.bytes(),
                up.weights.bytes(),
                input,
                gate.in_dim,
                gate.out_dim,
            )
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = input;
            Ok(None)
        }
    }

    /// Fused `Q8_0` `gate` + `up` + BF16 clamped SwiGLU returning `DType::F16`
    /// directly for downstream K=64 `shared_down`.
    pub(crate) fn forward_prefill_pair_swiglu_bf16_f16out(
        gate: &Self,
        up: &Self,
        input: &Tensor,
    ) -> Result<Option<Tensor>> {
        if gate.dtype() != DeepSeek4DType::Q8_0
            || up.dtype() != DeepSeek4DType::Q8_0
            || gate.in_dim != up.in_dim
            || gate.out_dim != up.out_dim
        {
            return Ok(None);
        }
        #[cfg(target_os = "macos")]
        {
            prefill_mm::dense_q8_pair_swiglu_bf16_f16out(
                gate.weights.bytes(),
                up.weights.bytes(),
                input,
                gate.in_dim,
                gate.out_dim,
            )
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = input;
            Ok(None)
        }
    }

    /// Fused end-to-end `Q2_K` routed-expert MLP (`gate+up+SwiGLU -> F16 mid -> down -> BF16/F32`).
    pub(crate) fn forward_experts_prefill_q2k_mlp(
        gates: &[&Self],
        ups: &[&Self],
        downs: &[&Self],
        rows: &[Vec<u32>],
        input: &Tensor,
        bf16_out: bool,
    ) -> Result<Option<Tensor>> {
        let Some(first_g) = gates.first() else {
            return Ok(None);
        };
        let Some(first_d) = downs.first() else {
            return Ok(None);
        };
        if first_g.dtype() != DeepSeek4DType::Q2K
            || first_d.dtype() != DeepSeek4DType::Q2K
            || gates.len() != ups.len()
            || gates.len() != downs.len()
            || first_d.in_dim != first_g.out_dim
            || first_d.out_dim != first_g.in_dim
            || gates.iter().chain(ups.iter()).any(|m| {
                m.dtype() != DeepSeek4DType::Q2K
                    || m.in_dim != first_g.in_dim
                    || m.out_dim != first_g.out_dim
            })
            || downs.iter().any(|m| {
                m.dtype() != DeepSeek4DType::Q2K
                    || m.in_dim != first_d.in_dim
                    || m.out_dim != first_d.out_dim
            })
        {
            return Ok(None);
        }
        #[cfg(target_os = "macos")]
        {
            let g_weights = gates.iter().map(|m| m.weights.bytes()).collect::<Vec<_>>();
            let u_weights = ups.iter().map(|m| m.weights.bytes()).collect::<Vec<_>>();
            let d_weights = downs.iter().map(|m| m.weights.bytes()).collect::<Vec<_>>();
            prefill_mm::experts_packed_q2k_mlp(
                &g_weights,
                &u_weights,
                &d_weights,
                rows,
                input,
                first_g.in_dim,
                first_g.out_dim,
                bf16_out,
            )
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (rows, input, bf16_out);
            Ok(None)
        }
    }

    /// Fused `Q2_K` routed-expert `gate` + `up` + clamped SwiGLU tiled prompt
    /// projection. Returns `None` when unsupported or shapes/dtypes differ.
    pub(crate) fn forward_experts_prefill_gu_swiglu(
        gates: &[&Self],
        ups: &[&Self],
        rows: &[Vec<u32>],
        input: &Tensor,
    ) -> Result<Option<Tensor>> {
        let Some(first) = gates.first() else {
            return Ok(None);
        };
        if first.dtype() != DeepSeek4DType::Q2K
            || gates.len() != ups.len()
            || gates.iter().chain(ups.iter()).any(|m| {
                m.dtype() != DeepSeek4DType::Q2K
                    || m.in_dim != first.in_dim
                    || m.out_dim != first.out_dim
            })
        {
            return Ok(None);
        }
        #[cfg(target_os = "macos")]
        {
            let g_weights = gates.iter().map(|m| m.weights.bytes()).collect::<Vec<_>>();
            let u_weights = ups.iter().map(|m| m.weights.bytes()).collect::<Vec<_>>();
            prefill_mm::experts_packed_q2k_gu_swiglu(
                &g_weights,
                &u_weights,
                rows,
                input,
                first.in_dim,
                first.out_dim,
            )
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (rows, input);
            Ok(None)
        }
    }

    /// Grouped `Q8_0` prompt projection with direct token-major BF16 output
    /// `[tokens, out_dim]` (eliminates group-major transpose + `math::bf16`).
    pub(crate) fn forward_grouped_prefill_bf16(
        &self,
        input: &Tensor,
        groups: usize,
        tokens: usize,
    ) -> Result<Option<Tensor>> {
        if self.dtype() != DeepSeek4DType::Q8_0
            || groups == 0
            || tokens == 0
            || !self.out_dim.is_multiple_of(groups)
            || input.dims() != [tokens * groups, self.in_dim]
        {
            return Ok(None);
        }
        #[cfg(target_os = "macos")]
        {
            prefill_mm::grouped_q8_bf16(
                self.weights.bytes(),
                input,
                groups,
                tokens,
                self.in_dim,
                self.out_dim,
            )
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (input, groups, tokens);
            Ok(None)
        }
    }

    /// Grouped `Q8_0` prompt projection returning BF16-rounded `DType::F16`
    /// `[tokens, out_dim]` directly for downstream K=64 `output_b`.
    pub(crate) fn forward_grouped_prefill_bf16_f16out(
        &self,
        input: &Tensor,
        groups: usize,
        tokens: usize,
    ) -> Result<Option<Tensor>> {
        if self.dtype() != DeepSeek4DType::Q8_0
            || groups == 0
            || tokens == 0
            || !self.out_dim.is_multiple_of(groups)
            || input.dims() != [tokens * groups, self.in_dim]
        {
            return Ok(None);
        }
        #[cfg(target_os = "macos")]
        {
            prefill_mm::grouped_q8_bf16_f16out(
                self.weights.bytes(),
                input,
                groups,
                tokens,
                self.in_dim,
                self.out_dim,
            )
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (input, groups, tokens);
            Ok(None)
        }
    }

    /// Project several packed experts' prompt rows in one dispatch: matrix
    /// `g` multiplies the `input` rows listed in `rows[g]`, and output rows are
    /// the groups' rows in order. Each row matches `forward_prefill_rows`.
    /// Returns `None` when the matrices differ in format or shape, or the
    /// tiled path is unavailable; nothing is enqueued then.
    pub(crate) fn forward_experts_prefill(
        matrices: &[&Self],
        rows: &[Vec<u32>],
        input: &Tensor,
    ) -> Result<Option<Tensor>> {
        let Some(first) = matrices.first() else {
            return Ok(None);
        };
        if matrices.iter().any(|m| {
            m.dtype() != first.dtype() || m.in_dim != first.in_dim || m.out_dim != first.out_dim
        }) {
            return Ok(None);
        }
        #[cfg(target_os = "macos")]
        {
            let weights = matrices
                .iter()
                .map(|m| m.weights.bytes())
                .collect::<Vec<_>>();
            prefill_mm::experts_packed(
                &weights,
                rows,
                input,
                first.dtype(),
                first.in_dim,
                first.out_dim,
            )
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (rows, input);
            Ok(None)
        }
    }

    /// Grouped prompt projection for packed formats: `input` is
    /// `[tokens * groups, in_dim]` where row `t * groups + g` feeds group `g`,
    /// which owns `out_dim / groups` consecutive weight rows. Returns
    /// `[tokens, out_dim]`, each row matching `forward_grouped_packed` up to
    /// the tiled kernel's half operands. `None` when unavailable.
    pub(crate) fn forward_grouped_prefill(
        &self,
        input: &Tensor,
        groups: usize,
        tokens: usize,
    ) -> Result<Option<Tensor>> {
        if groups == 0
            || tokens == 0
            || !self.out_dim.is_multiple_of(groups)
            || input.dims() != [tokens * groups, self.in_dim]
        {
            return Ok(None);
        }
        let rows = self.out_dim / groups;
        let matrices = (0..groups)
            .map(|g| -> Result<Self> {
                Ok(Self {
                    weights: Arc::new(self.weights.slice_rows(g * rows, rows)?),
                    dense_weights: None,
                    out_dim: rows,
                    in_dim: self.in_dim,
                    v41_q8: false,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let lists = (0..groups)
            .map(|g| (0..tokens).map(|t| (t * groups + g) as u32).collect())
            .collect::<Vec<_>>();
        let refs = matrices.iter().collect::<Vec<_>>();
        let Some(output) = Self::forward_experts_prefill(&refs, &lists, input)? else {
            return Ok(None);
        };
        // Group-major [groups, tokens, rows] to [tokens, groups * rows].
        Ok(Some(
            output
                .reshape((groups, tokens, rows))?
                .transpose(0, 1)?
                .contiguous()?
                .reshape((tokens, self.out_dim))?,
        ))
    }

    /// Project independent decode rows with the single-token reduction order.
    /// Coder prefill may reuse decoded weights while keeping this exact sum order.
    pub fn forward_decode_rows(&self, input: &Tensor) -> Result<Tensor> {
        self.forward_impl(input, true)
    }

    /// Fast V4.1 single- or few-row decode projection for `Q5_K` with optional
    /// fused BF16 output rounding. Falls back to `forward` (+ `bf16`) otherwise.
    pub(crate) fn forward_v41_decode(&self, input: &Tensor, round_bf16: bool) -> Result<Tensor> {
        #[cfg(target_os = "macos")]
        if self.dtype() == DeepSeek4DType::Q5K
            && input.device().is_metal()
            && input.rank() == 2
            && input.dtype() == candle_core::DType::F32
            && input.is_contiguous()
            && input.dim(1)? == self.in_dim
            && self.in_dim.is_multiple_of(256)
            && self
                .weights
                .bytes()
                .layout()
                .start_offset()
                .is_multiple_of(2)
        {
            let rows = input.dim(0)?;
            let nb = self.in_dim / 256;
            let kind = match (rows, round_bf16) {
                (2, false) => metal::KernelKind::V41Q5kMvBatch2,
                (2, true) => metal::KernelKind::V41Q5kMvBatch2Bf16,
                (3..=4, false) => metal::KernelKind::V41Q5kMvBatch4,
                (3..=4, true) => metal::KernelKind::V41Q5kMvBatch4Bf16,
                (5..=8, false) => metal::KernelKind::V41Q5kMvBatch8,
                (5..=8, true) => metal::KernelKind::V41Q5kMvBatch8Bf16,
                _ => match (nb.is_multiple_of(4), round_bf16) {
                    (true, false) => metal::KernelKind::V41Q5kMv,
                    (true, true) => metal::KernelKind::V41Q5kMvBf16,
                    (false, false) => metal::KernelKind::V41Q5kMvB2,
                    (false, true) => metal::KernelKind::V41Q5kMvB2Bf16,
                },
            };
            return Ok(metal::forward_with_mode(
                self.weights.bytes(),
                input,
                self.dtype(),
                self.out_dim,
                self.in_dim,
                kind,
                false,
            )?);
        }
        #[cfg(target_os = "macos")]
        if self.v41_q8
            && self.dtype() == DeepSeek4DType::Q8_0
            && input.device().is_metal()
            && input.rank() == 2
            && input.dtype() == candle_core::DType::F32
            && input.is_contiguous()
            && input.dim(1)? == self.in_dim
            && self.in_dim.is_multiple_of(32)
            && self.weights.bytes().is_contiguous()
            && self
                .weights
                .bytes()
                .layout()
                .start_offset()
                .is_multiple_of(2)
        {
            let rows = input.dim(0)?;
            let kind = match (rows, round_bf16) {
                (2, false) => metal::KernelKind::V41Q8MvBatch2,
                (2, true) => metal::KernelKind::V41Q8MvBatch2Bf16,
                (3..=4, false) => metal::KernelKind::V41Q8MvBatch4,
                (3..=4, true) => metal::KernelKind::V41Q8MvBatch4Bf16,
                (5..=8, false) => metal::KernelKind::V41Q8MvBatch8,
                (5..=8, true) => metal::KernelKind::V41Q8MvBatch8Bf16,
                (_, false) => metal::KernelKind::V41Q8Mv,
                (_, true) => metal::KernelKind::V41Q8MvBf16,
            };
            return Ok(metal::forward_with_mode(
                self.weights.bytes(),
                input,
                self.dtype(),
                self.out_dim,
                self.in_dim,
                kind,
                false,
            )?);
        }
        let y = self.forward(input)?;
        if round_bf16 {
            Ok(super::deepseek41::math::bf16(&y)?)
        } else {
            Ok(y)
        }
    }

    /// Fused `bf16(swiglu(bf16(gate(x)), bf16(up(x))))` for paired `Q5_K` or `Q8_0`
    /// single- or few-token (`1..=8`) decode (shared expert). Returns `None` when unsupported.
    pub(crate) fn forward_v41_pair_swiglu_bf16(
        gate: &Self,
        up: &Self,
        input: &Tensor,
    ) -> Result<Option<Tensor>> {
        #[cfg(target_os = "macos")]
        {
            let dtype = gate.dtype();
            let supported = (dtype == DeepSeek4DType::Q5K
                && up.dtype() == DeepSeek4DType::Q5K
                && gate.in_dim.is_multiple_of(256))
                || (gate.v41_q8
                    && up.v41_q8
                    && dtype == DeepSeek4DType::Q8_0
                    && up.dtype() == DeepSeek4DType::Q8_0
                    && gate.in_dim.is_multiple_of(32));
            if supported
                && gate.in_dim == up.in_dim
                && gate.out_dim == up.out_dim
                && input.rank() == 2
                && (1..=8).contains(&input.dim(0)?)
                && input.dim(1)? == gate.in_dim
                && input.dtype() == candle_core::DType::F32
                && input.is_contiguous()
                && input.device().is_metal()
                && input.device().same_device(gate.weights.bytes().device())
                && input.device().same_device(up.weights.bytes().device())
                && gate.weights.bytes().is_contiguous()
                && up.weights.bytes().is_contiguous()
                && gate
                    .weights
                    .bytes()
                    .layout()
                    .start_offset()
                    .is_multiple_of(2)
                && up.weights.bytes().layout().start_offset().is_multiple_of(2)
            {
                return Ok(Some(metal::forward_v41_pair_swiglu_bf16(
                    gate.weights.bytes(),
                    up.weights.bytes(),
                    input,
                    dtype,
                    gate.out_dim,
                    gate.in_dim,
                )?));
            }
        }
        #[cfg(not(target_os = "macos"))]
        let _ = (gate, up, input);
        Ok(None)
    }

    /// Weight-reusing batched grouped `Q5_K` or `Q8_0` decode (`input: [tokens * groups, in_dim]`
    /// -> `[tokens, out_dim]` BF16) for `2 <= tokens <= 8`. Returns `None` when unsupported.
    pub(crate) fn forward_v41_grouped_decode_batch_bf16(
        &self,
        input: &Tensor,
        groups: usize,
        tokens: usize,
    ) -> Result<Option<Tensor>> {
        #[cfg(target_os = "macos")]
        {
            let dtype = self.dtype();
            let supported = (dtype == DeepSeek4DType::Q5K && self.in_dim.is_multiple_of(256))
                || (self.v41_q8
                    && dtype == DeepSeek4DType::Q8_0
                    && self.in_dim.is_multiple_of(32)
                    && (tokens <= 4
                        || (groups > 0
                            && self.out_dim.is_multiple_of(groups)
                            && (self.out_dim / groups).is_multiple_of(2))));
            if supported
                && (2..=8).contains(&tokens)
                && groups > 0
                && self.out_dim.is_multiple_of(groups)
                && input.dims() == [tokens * groups, self.in_dim]
                && input.dtype() == candle_core::DType::F32
                && input.is_contiguous()
                && input.device().is_metal()
                && input.device().same_device(self.weights.bytes().device())
                && self.weights.bytes().is_contiguous()
                && self
                    .weights
                    .bytes()
                    .layout()
                    .start_offset()
                    .is_multiple_of(2)
            {
                return Ok(Some(metal::forward_v41_grouped_batch_bf16(
                    self.weights.bytes(),
                    input,
                    dtype,
                    self.out_dim,
                    self.in_dim,
                    groups,
                    tokens,
                )?));
            }
        }
        #[cfg(not(target_os = "macos"))]
        let _ = (input, groups, tokens);
        Ok(None)
    }

    /// Weight-reusing batched routed-expert `gate + up + clamped SwiGLU` for ragged
    /// decode batches (`B <= 8`, up to 48 active experts, 1..=8 tokens/expert).
    pub(crate) fn forward_v41_batch_experts_gate_up_swiglu(
        input: &Tensor,
        pairs: &[(&Self, &Self)],
        groups: &[&[u32]],
    ) -> Result<Option<Tensor>> {
        #[cfg(target_os = "macos")]
        {
            let num_experts = pairs.len();
            if num_experts == 0
                || num_experts > 48
                || groups.len() != num_experts
                || !input.device().is_metal()
                || input.dtype() != candle_core::DType::F32
                || !input.is_contiguous()
                || input.rank() != 2
            {
                return Ok(None);
            }
            let batch_rows = input.dim(0)?;
            let first = pairs[0].0;
            let dtype = first.dtype();
            if !matches!(
                dtype,
                DeepSeek4DType::IQ1M
                    | DeepSeek4DType::IQ2XXS
                    | DeepSeek4DType::IQ2XS
                    | DeepSeek4DType::IQ1S
                    | DeepSeek4DType::Q2K
            ) || !first.in_dim.is_multiple_of(256)
                || input.dim(1)? != first.in_dim
            {
                return Ok(None);
            }
            let mut total_rows = 0usize;
            for (g, &(gate, up)) in groups.iter().zip(pairs.iter()) {
                if g.is_empty() || g.len() > 8 || g.iter().any(|&t| t as usize >= batch_rows) {
                    return Ok(None);
                }
                total_rows += g.len();
                for m in [gate, up] {
                    if m.dtype() != dtype
                        || m.in_dim != first.in_dim
                        || m.out_dim != first.out_dim
                        || !input.device().same_device(m.weights.bytes().device())
                        || !m.weights.bytes().is_contiguous()
                        || !m.weights.bytes().layout().start_offset().is_multiple_of(2)
                    {
                        return Ok(None);
                    }
                }
            }
            if total_rows == 0 || total_rows > 48 {
                return Ok(None);
            }
            Ok(Some(metal::forward_v41_batch_experts_gate_up_swiglu(
                input,
                pairs,
                groups,
                dtype,
                first.out_dim,
                first.in_dim,
                total_rows,
            )?))
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (input, pairs, groups);
            Ok(None)
        }
    }

    /// Weight-reusing batched routed-expert `down` projection for ragged decode
    /// batches (`B <= 8`, up to 48 active experts, 1..=8 tokens/expert).
    pub(crate) fn forward_v41_batch_experts_down(
        input: &Tensor,
        matrices: &[&Self],
        counts: &[u32],
    ) -> Result<Option<Tensor>> {
        #[cfg(target_os = "macos")]
        {
            let num_experts = matrices.len();
            if num_experts == 0
                || num_experts > 48
                || counts.len() != num_experts
                || !input.device().is_metal()
                || input.dtype() != candle_core::DType::F32
                || !input.is_contiguous()
                || input.rank() != 2
            {
                return Ok(None);
            }
            let first = matrices[0];
            let dtype = first.dtype();
            if !matches!(
                dtype,
                DeepSeek4DType::IQ1M
                    | DeepSeek4DType::IQ2XXS
                    | DeepSeek4DType::IQ2XS
                    | DeepSeek4DType::IQ1S
                    | DeepSeek4DType::Q2K
            ) || !first.in_dim.is_multiple_of(256)
            {
                return Ok(None);
            }
            let mut total_rows = 0usize;
            for (&c, &m) in counts.iter().zip(matrices.iter()) {
                if c == 0 || c > 8 {
                    return Ok(None);
                }
                total_rows += c as usize;
                if m.dtype() != dtype
                    || m.in_dim != first.in_dim
                    || m.out_dim != first.out_dim
                    || !input.device().same_device(m.weights.bytes().device())
                    || !m.weights.bytes().is_contiguous()
                    || !m.weights.bytes().layout().start_offset().is_multiple_of(2)
                {
                    return Ok(None);
                }
            }
            if total_rows == 0 || total_rows > 48 || input.dims() != [total_rows, first.in_dim] {
                return Ok(None);
            }
            Ok(Some(metal::forward_v41_batch_experts_down(
                input,
                matrices,
                counts,
                dtype,
                first.out_dim,
                first.in_dim,
                total_rows,
            )?))
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (input, matrices, counts);
            Ok(None)
        }
    }

    /// Fused paired `Q8_0` decode projection with BF16 output rounding.
    /// Computes `[bf16(input @ first^T), bf16(input @ second^T)]` into one
    /// contiguous `[T, first.out_dim + second.out_dim]` tensor, or `None` when
    /// unsupported.
    pub(crate) fn forward_v41_q8_pair_bf16(
        first: &Self,
        second: &Self,
        input: &Tensor,
    ) -> Result<Option<Tensor>> {
        #[cfg(target_os = "macos")]
        if first.v41_q8
            && second.v41_q8
            && first.dtype() == DeepSeek4DType::Q8_0
            && second.dtype() == DeepSeek4DType::Q8_0
            && first.in_dim == second.in_dim
            && first.in_dim.is_multiple_of(32)
            && input.rank() == 2
            && input.dim(0)? > 0
            && input.dim(1)? == first.in_dim
            && input.dtype() == candle_core::DType::F32
            && input.is_contiguous()
            && input.device().is_metal()
            && input.device().same_device(first.weights.bytes().device())
            && input.device().same_device(second.weights.bytes().device())
            && first.weights.bytes().is_contiguous()
            && second.weights.bytes().is_contiguous()
            && first
                .weights
                .bytes()
                .layout()
                .start_offset()
                .is_multiple_of(2)
            && second
                .weights
                .bytes()
                .layout()
                .start_offset()
                .is_multiple_of(2)
        {
            return Ok(Some(metal::forward_v41_q8_pair_bf16(
                first.weights.bytes(),
                second.weights.bytes(),
                input,
                first.out_dim,
                second.out_dim,
                first.in_dim,
            )?));
        }
        #[cfg(not(target_os = "macos"))]
        let _ = (first, second, input);
        Ok(None)
    }

    /// Fused grouped routed-expert `gate + up + clamped SwiGLU` for up to 6
    /// uniform `{IQ1M, IQ2XXS, IQ2XS}` experts in one Metal dispatch.
    /// `matrices` must hold `[gate0, up0, gate1, up1, ...]` (`2 * count` entries,
    /// `1 <= count <= 6`) and `input` must be contiguous F32 `[1, in_dim]`.
    /// Returns contiguous F32 `[count, out_dim]` or `None` when unsupported.
    pub(crate) fn forward_v41_experts_gate_up_swiglu(
        input: &Tensor,
        matrices: &[&Self],
    ) -> Result<Option<Tensor>> {
        #[cfg(target_os = "macos")]
        {
            if matrices.is_empty()
                || matrices.len() > 12
                || !matrices.len().is_multiple_of(2)
                || !input.device().is_metal()
                || input.dtype() != candle_core::DType::F32
                || !input.is_contiguous()
            {
                return Ok(None);
            }
            let first = matrices[0];
            let dtype = first.dtype();
            if !matches!(
                dtype,
                DeepSeek4DType::IQ1M
                    | DeepSeek4DType::IQ2XXS
                    | DeepSeek4DType::IQ2XS
                    | DeepSeek4DType::IQ1S
                    | DeepSeek4DType::Q2K
            ) || !first.in_dim.is_multiple_of(256)
                || input.dims() != [1, first.in_dim]
            {
                return Ok(None);
            }
            for m in matrices {
                if m.dtype() != dtype
                    || m.in_dim != first.in_dim
                    || m.out_dim != first.out_dim
                    || !input.device().same_device(m.weights.bytes().device())
                    || !m.weights.bytes().is_contiguous()
                    || !m.weights.bytes().layout().start_offset().is_multiple_of(2)
                {
                    return Ok(None);
                }
            }
            Ok(Some(metal::forward_v41_experts_gate_up_swiglu(
                input,
                matrices,
                dtype,
                first.out_dim,
                first.in_dim,
            )?))
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (input, matrices);
            Ok(None)
        }
    }

    /// Fused routed-expert `down` + ordered weighted accumulate across up to 6 uniform
    /// `{IQ1M, IQ2XXS, IQ2XS, IQ1S}` experts + `shared` residual add + BF16 rounding in one
    /// Metal dispatch. `input` is contiguous F32 `[count, in_dim]`; `shared` is contiguous F32
    /// `[1, out_dim]` or `[out_dim]`. Returns `[out_dim]` or `None` when unsupported.
    pub(crate) fn forward_v41_experts_down_add_bf16(
        input: &Tensor,
        matrices: &[&Self],
        route_weights: &[f32],
        shared: &Tensor,
    ) -> Result<Option<Tensor>> {
        #[cfg(target_os = "macos")]
        {
            if matrices.is_empty()
                || matrices.len() > 6
                || route_weights.len() != matrices.len()
                || !input.device().is_metal()
                || input.dtype() != candle_core::DType::F32
                || !input.is_contiguous()
                || shared.dtype() != candle_core::DType::F32
                || !shared.is_contiguous()
                || !input.device().same_device(shared.device())
            {
                return Ok(None);
            }
            let first = matrices[0];
            let dtype = first.dtype();
            if !matches!(
                dtype,
                DeepSeek4DType::IQ1M
                    | DeepSeek4DType::IQ2XXS
                    | DeepSeek4DType::IQ2XS
                    | DeepSeek4DType::IQ1S
                    | DeepSeek4DType::Q2K
            ) || !first.in_dim.is_multiple_of(256)
                || input.dims() != [matrices.len(), first.in_dim]
                || shared.elem_count() != first.out_dim
            {
                return Ok(None);
            }
            for m in matrices {
                if m.dtype() != dtype
                    || m.in_dim != first.in_dim
                    || m.out_dim != first.out_dim
                    || !input.device().same_device(m.weights.bytes().device())
                    || !m.weights.bytes().is_contiguous()
                    || !m.weights.bytes().layout().start_offset().is_multiple_of(2)
                {
                    return Ok(None);
                }
            }
            Ok(Some(metal::forward_v41_experts_down_add_bf16(
                input,
                shared,
                matrices,
                route_weights,
                dtype,
                first.out_dim,
                first.in_dim,
            )?))
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (input, matrices, route_weights, shared);
            Ok(None)
        }
    }

    /// Grouped routed-expert `down` projection for up to 6 uniform
    /// `{IQ1M, IQ2XXS, IQ2XS}` experts in one Metal dispatch.
    /// `input` must be contiguous F32 `[count, in_dim]`; returns `[count, out_dim]`
    /// or `None` when unsupported.
    pub(crate) fn forward_v41_experts_down(
        input: &Tensor,
        matrices: &[&Self],
    ) -> Result<Option<Tensor>> {
        #[cfg(target_os = "macos")]
        {
            if matrices.is_empty()
                || matrices.len() > 6
                || !input.device().is_metal()
                || input.dtype() != candle_core::DType::F32
                || !input.is_contiguous()
            {
                return Ok(None);
            }
            let first = matrices[0];
            let dtype = first.dtype();
            if !matches!(
                dtype,
                DeepSeek4DType::IQ1M
                    | DeepSeek4DType::IQ2XXS
                    | DeepSeek4DType::IQ2XS
                    | DeepSeek4DType::IQ1S
                    | DeepSeek4DType::Q2K
            ) || !first.in_dim.is_multiple_of(256)
                || input.dims() != [matrices.len(), first.in_dim]
            {
                return Ok(None);
            }
            for m in matrices {
                if m.dtype() != dtype
                    || m.in_dim != first.in_dim
                    || m.out_dim != first.out_dim
                    || !input.device().same_device(m.weights.bytes().device())
                    || !m.weights.bytes().is_contiguous()
                    || !m.weights.bytes().layout().start_offset().is_multiple_of(2)
                {
                    return Ok(None);
                }
            }
            Ok(Some(metal::forward_v41_experts_down(
                input,
                matrices,
                dtype,
                first.out_dim,
                first.in_dim,
            )?))
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (input, matrices);
            Ok(None)
        }
    }

    /// Project one input row per group using that group's consecutive weight
    /// rows. V4.1 Q8_0 uses its dedicated grouped kernel; other formats use
    /// packed views.
    #[cfg(test)]
    pub(crate) fn forward_grouped_packed(&self, input: &Tensor, groups: usize) -> Result<Tensor> {
        self.forward_grouped_packed_inner(input, groups, false)
    }

    /// Same as `forward_grouped_packed`, with fused BF16 output rounding and
    /// single-dispatch fast `Q5_K` grouped matvec on Metal.
    pub(crate) fn forward_grouped_packed_bf16(
        &self,
        input: &Tensor,
        groups: usize,
    ) -> Result<Tensor> {
        self.forward_grouped_packed_inner(input, groups, true)
    }

    fn forward_grouped_packed_inner(
        &self,
        input: &Tensor,
        groups: usize,
        round_bf16: bool,
    ) -> Result<Tensor> {
        if self.v41_q8 {
            #[cfg(target_os = "macos")]
            if round_bf16
                && self.dtype() == DeepSeek4DType::Q8_0
                && groups > 0
                && groups <= 8
                && self.out_dim.is_multiple_of(groups)
                && (self.out_dim / groups).is_multiple_of(2)
                && self.in_dim.is_multiple_of(32)
                && input.dims() == [groups, self.in_dim]
                && input.dtype() == candle_core::DType::F32
                && input.is_contiguous()
                && input.device().is_metal()
                && input.device().same_device(self.weights.bytes().device())
                && self.weights.bytes().is_contiguous()
                && self
                    .weights
                    .bytes()
                    .layout()
                    .start_offset()
                    .is_multiple_of(2)
            {
                let geometry = GroupedV41Geometry::new_with_dtype(
                    DeepSeek4DType::Q8_0,
                    self.out_dim,
                    self.in_dim,
                    input.dims(),
                    groups,
                )?;
                return Ok(metal::forward_grouped_q8_bf16(
                    self.weights.bytes(),
                    input,
                    geometry,
                )?);
            }
            let y = self.forward_grouped_v41(input, groups)?;
            return if round_bf16 {
                Ok(super::deepseek41::math::bf16(&y)?)
            } else {
                Ok(y)
            };
        }
        anyhow::ensure!(
            groups > 0
                && groups <= 8
                && self.out_dim.is_multiple_of(groups)
                && input.dims() == [groups, self.in_dim]
                && input.dtype() == candle_core::DType::F32
                && input.is_contiguous()
                && input.device().same_device(self.weights.bytes().device()),
            "invalid grouped packed projection"
        );
        let rows = self.out_dim / groups;
        #[cfg(target_os = "macos")]
        if round_bf16
            && self.dtype() == DeepSeek4DType::Q5K
            && input.device().is_metal()
            && self.in_dim.is_multiple_of(256)
            && rows.is_multiple_of(2)
            && rows <= 65_536
            && self
                .weights
                .bytes()
                .layout()
                .start_offset()
                .is_multiple_of(2)
        {
            let geometry = GroupedV41Geometry::new_with_dtype(
                DeepSeek4DType::Q5K,
                self.out_dim,
                self.in_dim,
                input.dims(),
                groups,
            )?;
            return Ok(metal::forward_grouped_q5k(
                self.weights.bytes(),
                input,
                geometry,
                true,
            )?);
        }
        let mut output = Vec::with_capacity(groups);
        for group in 0..groups {
            let first = group * rows;
            let matrix = Self {
                weights: Arc::new(self.weights.slice_rows(first, rows)?),
                dense_weights: self
                    .dense_weights
                    .as_ref()
                    .map(|w| w.narrow(0, first, rows))
                    .transpose()?,
                out_dim: rows,
                in_dim: self.in_dim,
                v41_q8: false,
            };
            output.push(matrix.forward(&input.narrow(0, group, 1)?)?);
        }
        let y = Tensor::cat(&output, 1)?;
        if round_bf16 {
            Ok(super::deepseek41::math::bf16(&y)?)
        } else {
            Ok(y)
        }
    }

    /// Project `[groups, in_dim]` into contiguous F32 `[1, out_dim]`.
    ///
    /// Opt-in V4.1 Q8_0 only, on one Metal device with contiguous F32 input
    /// and packed weights. Each group owns `out_dim / groups` consecutive
    /// output rows; that count must be even and at most 65,536 so pairs never
    /// cross groups and each row retains `forward`'s NSG4 reduction exactly.
    /// No BF16 rounding is performed here. Ordinary `forward` is unchanged.
    pub fn forward_grouped_v41(&self, input: &Tensor, groups: usize) -> Result<Tensor> {
        anyhow::ensure!(
            self.v41_q8 && self.dtype() == DeepSeek4DType::Q8_0,
            "V4.1 grouped matmul requires opt-in V4.1 Q8_0 weights"
        );
        let _geometry = GroupedV41Geometry::new(self.out_dim, self.in_dim, input.dims(), groups)?;
        anyhow::ensure!(
            input.dtype() == candle_core::DType::F32 && input.is_contiguous(),
            "V4.1 grouped matmul requires contiguous F32 input"
        );
        let weights = self.weights.bytes();
        anyhow::ensure!(
            weights.dtype() == candle_core::DType::U8 && weights.is_contiguous(),
            "V4.1 grouped matmul requires contiguous packed U8 weights"
        );
        anyhow::ensure!(
            input.device().same_device(weights.device()),
            "V4.1 grouped weights and input must share a device"
        );
        #[cfg(target_os = "macos")]
        if input.device().is_metal() {
            return Ok(metal::forward_grouped_v41(weights, input, _geometry)?);
        }
        anyhow::bail!("V4.1 grouped Q8 matmul needs the Metal backend")
    }

    pub(crate) fn iq1_simd_enabled() -> bool {
        cfg!(all(target_os = "macos", target_arch = "aarch64"))
    }

    /// Opt-in native selected-expert gate/up matvec, with one Metal dispatch.
    ///
    /// Accepts 1..=12 independent IQ1_S `[2304,5120]` matrices and the same
    /// contiguous F32 `[1,5120]` input. Returns contiguous F32 `[count,2304]`
    /// in slice order: pass expert0 gate/up, expert1 gate/up, ... expert5 gate/up.
    /// `output.narrow(0, slot, 1)` is a checked `[1,2304]` view, without a copy.
    /// Contiguous nonzero input/packed-weight offsets and repeated weights work.
    /// Packed offsets must be two-byte aligned for block_iq1_s's half/u16 fields.
    ///
    /// SIMD must be enabled by the same policy as `forward`; native integration
    /// uses separate `forward` calls when disabled.
    /// No CPU fallback, BF16 boundary, activation, readback or fence is added.
    ///
    /// Owners are retained during custom-op encoding only. The caller MUST keep
    /// input, output and selected ExpertTriplet/RawTensor owners alive through
    /// the existing whole-forward GPU fence, including error paths. Metal Buffer
    /// retention does not pin Candle's outer pooled Arc against reuse. Arbitrary
    /// early owner drop is NOT supported. Native MoeLeases retains these owners
    /// until the next successful router readback or final/error fence.
    pub(crate) fn forward_grouped_iq1(input: &Tensor, matrices: &[&Self]) -> Result<Tensor> {
        let geometry = GroupedIq1Geometry::new(matrices.len(), input.dims())?;
        anyhow::ensure!(
            input.dtype() == candle_core::DType::F32 && input.is_contiguous(),
            "grouped IQ1 requires contiguous F32 input"
        );
        for matrix in matrices {
            geometry.validate_weight(
                matrix.weights.shape(),
                matrix.dtype(),
                matrix.weights.byte_len(),
            )?;
            let bytes = matrix.weights.bytes();
            anyhow::ensure!(
                bytes.dtype() == candle_core::DType::U8 && bytes.is_contiguous(),
                "grouped IQ1 requires contiguous packed U8 weights"
            );
            anyhow::ensure!(
                input.device().same_device(bytes.device()),
                "grouped IQ1 input and weights must share one Metal device"
            );
        }
        #[cfg(target_os = "macos")]
        if input.device().is_metal() {
            return Ok(metal::forward_grouped_iq1(input, matrices, geometry)?);
        }
        anyhow::bail!("grouped IQ1 requires the Metal backend")
    }

    /// Test-only postprocessing: six IQ1_S [5120,2304] matrices, each
    /// consuming its OWN F32 [6,2304] activation row. Completion leases are
    /// the caller's responsibility, exactly as for grouped gate/up.
    #[cfg(test)]
    pub(crate) fn forward_grouped_iq1_down(input: &Tensor, matrices: &[&Self]) -> Result<Tensor> {
        let geometry = GroupedIq1Geometry::down(matrices.len(), input.dims())?;
        anyhow::ensure!(
            input.dtype() == candle_core::DType::F32 && input.is_contiguous(),
            "grouped IQ1 down requires contiguous F32 [6,2304]"
        );
        for matrix in matrices {
            geometry.validate_weight(
                matrix.weights.shape(),
                matrix.dtype(),
                matrix.weights.byte_len(),
            )?;
            let bytes = matrix.weights.bytes();
            anyhow::ensure!(
                bytes.dtype() == candle_core::DType::U8 && bytes.is_contiguous(),
                "grouped IQ1 down requires contiguous packed U8 weights"
            );
            anyhow::ensure!(
                input.device().same_device(bytes.device()),
                "grouped IQ1 down input and weights must share one Metal device"
            );
        }
        #[cfg(target_os = "macos")]
        if input.device().is_metal() {
            return Ok(metal::forward_grouped_iq1(input, matrices, geometry)?);
        }
        anyhow::bail!("grouped IQ1 down requires the Metal backend")
    }

    fn forward_impl(&self, input: &Tensor, decode_rows: bool) -> Result<Tensor> {
        anyhow::ensure!(
            input.dtype() == candle_core::DType::F32,
            "DeepSeek V4 packed matmul needs an f32 input"
        );
        anyhow::ensure!(
            input.rank() >= 2,
            "DeepSeek V4 packed matmul needs an input of rank two or greater"
        );
        anyhow::ensure!(
            input.dim(candle_core::D::Minus1)? == self.in_dim,
            "DeepSeek V4 matmul input width {} does not match weight width {}",
            input.dim(candle_core::D::Minus1)?,
            self.in_dim
        );

        if is_dense(self.dtype()) {
            let input = input.contiguous()?;
            let weight = match self.dense_weights.as_ref() {
                Some(weight) => weight.clone(),
                None => dense_f32(&self.weights, input.device())?,
            };
            if decode_rows && input.elem_count() > self.in_dim && input.device().is_metal() {
                // Router scores choose experts. Keep their single-row
                // reduction order even when packed projections batch on the
                // GPU: a batch of one-row products against a stride-0
                // broadcast weight runs the same GEMV per row in one dispatch.
                let rows = input.elem_count() / self.in_dim;
                let flat = input.reshape((rows, 1, self.in_dim))?;
                let weight =
                    weight
                        .t()?
                        .unsqueeze(0)?
                        .broadcast_as((rows, self.in_dim, self.out_dim))?;
                let mut shape = input.dims().to_vec();
                *shape.last_mut().unwrap() = self.out_dim;
                return Ok(flat.matmul(&weight)?.reshape(shape)?);
            }
            if decode_rows && input.elem_count() > self.in_dim {
                // CPU's batched GEMM does not keep single-row bits; stay per row.
                let rows = input.elem_count() / self.in_dim;
                let flat = input.reshape((rows, self.in_dim))?;
                let outputs = (0..rows)
                    .map(|row| flat.narrow(0, row, 1)?.matmul(&weight.t()?))
                    .collect::<candle_core::Result<Vec<_>>>()?;
                let mut shape = input.dims().to_vec();
                *shape.last_mut().unwrap() = self.out_dim;
                return Ok(Tensor::cat(&outputs, 0)?.reshape(shape)?);
            }
            if input.rank() == 2 {
                return Ok(input.matmul(&weight.t()?)?);
            }
            let mut output_shape = input.dims().to_vec();
            *output_shape.last_mut().unwrap() = self.out_dim;
            let rows = input.elem_count() / self.in_dim;
            return Ok(input
                .reshape((rows, self.in_dim))?
                .matmul(&weight.t()?)?
                .reshape(output_shape)?);
        }

        #[cfg(target_os = "macos")]
        if prefill_mm::active()
            && self.v41_q8
            && self.dtype() == DeepSeek4DType::Q8_0
            && input.rank() == 2
            && input.dims()[0] > 1
        {
            return prefill_mm::dense(self.weights.bytes(), input, self.in_dim, self.out_dim);
        }
        #[cfg(target_os = "macos")]
        if input.device().is_metal() {
            if self.v41_q8 {
                let kind = if self.out_dim > 65_536 {
                    metal::KernelKind::V41Q8Nsg8
                } else {
                    metal::KernelKind::V41Q8Nsg4
                };
                return Ok(metal::forward_with_mode(
                    self.weights.bytes(),
                    input,
                    self.dtype(),
                    self.out_dim,
                    self.in_dim,
                    kind,
                    false,
                )?);
            }
            return Ok(metal::forward(
                self.weights.bytes(),
                input,
                self.dtype(),
                self.out_dim,
                self.in_dim,
                decode_rows,
            )?);
        }

        anyhow::bail!(
            "DeepSeek V4 packed {:?} matmul needs the Metal backend",
            self.dtype()
        )
    }
}

fn weight_byte_len(dtype: DeepSeek4DType, out_dim: usize, in_dim: usize) -> Result<usize> {
    anyhow::ensure!(
        out_dim > 0 && in_dim > 0,
        "DeepSeek V4 matmul dimensions are empty"
    );
    // Each row must contain whole blocks, not just the matrix as a whole.
    // Computing bytes per row also avoids overflowing out_dim * in_dim.
    dtype
        .byte_len(in_dim)?
        .checked_mul(out_dim)
        .ok_or_else(|| anyhow::anyhow!("DeepSeek V4 matmul weight byte length overflow"))
}

/// Checked before dispatch/allocation, including on non-Metal builds.
#[cfg_attr(
    not(any(test, target_os = "macos")),
    expect(
        dead_code,
        reason = "CPU calls still validate this geometry; Metal dispatch and tests read its fields."
    )
)]
struct GroupedV41Geometry {
    in_dim: u32,
    out_dim: u32,
    rows_per_group: u32,
    row_bytes: u32,
    weight_bytes: usize,
    input_elements: usize,
}

impl GroupedV41Geometry {
    fn new(out_dim: usize, in_dim: usize, dims: &[usize], groups: usize) -> Result<Self> {
        Self::new_with_dtype(DeepSeek4DType::Q8_0, out_dim, in_dim, dims, groups)
    }

    fn new_with_dtype(
        dtype: DeepSeek4DType,
        out_dim: usize,
        in_dim: usize,
        dims: &[usize],
        groups: usize,
    ) -> Result<Self> {
        anyhow::ensure!(groups > 0, "V4.1 grouped matmul groups must be nonzero");
        anyhow::ensure!(
            dims == [groups, in_dim],
            "V4.1 grouped input must have shape [groups, in_dim]"
        );
        anyhow::ensure!(
            out_dim > 0 && out_dim.is_multiple_of(groups),
            "V4.1 grouped output rows must be divisible by groups"
        );
        let rows_per_group = out_dim / groups;
        anyhow::ensure!(
            rows_per_group.is_multiple_of(2) && rows_per_group <= 65_536,
            "V4.1 grouped output rows per group must be even and at most 65536 (NSG4)"
        );
        let weight_bytes = weight_byte_len(dtype, out_dim, in_dim)?;
        let input_elements = groups
            .checked_mul(in_dim)
            .ok_or_else(|| anyhow::anyhow!("V4.1 grouped input element count overflow"))?;
        let checked_u32 = |v| {
            u32::try_from(v)
                .map_err(|_| anyhow::anyhow!("V4.1 grouped matmul exceeds Metal uint indexing"))
        };
        checked_u32(input_elements)?;
        input_elements
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| anyhow::anyhow!("V4.1 grouped input byte count overflow"))?;
        out_dim
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| anyhow::anyhow!("V4.1 grouped output byte count overflow"))?;
        Ok(Self {
            in_dim: checked_u32(in_dim)?,
            out_dim: checked_u32(out_dim)?,
            rows_per_group: checked_u32(rows_per_group)?,
            row_bytes: checked_u32(weight_bytes / out_dim)?,
            weight_bytes,
            input_elements,
        })
    }
}

const GROUPED_IQ1_MAX: usize = 12;
const GROUPED_IQ1_IN: usize = 5120;
const GROUPED_IQ1_OUT: usize = 2304;

/// Only the native routed-expert geometry is supported; no general matrices.
#[allow(dead_code)]
struct GroupedIq1Geometry {
    count: usize,
    weight_bytes: usize,
    output_elements: usize,
    in_dim: usize,
    out_dim: usize,
    input_rows: usize,
}

#[allow(dead_code)]
impl GroupedIq1Geometry {
    fn new(count: usize, input_dims: &[usize]) -> Result<Self> {
        anyhow::ensure!(
            (1..=GROUPED_IQ1_MAX).contains(&count),
            "grouped IQ1 count must be in 1..=12"
        );
        anyhow::ensure!(
            input_dims == [1, GROUPED_IQ1_IN],
            "grouped IQ1 input must have shape [1,5120]"
        );
        let weight_bytes = weight_byte_len(DeepSeek4DType::IQ1S, GROUPED_IQ1_OUT, GROUPED_IQ1_IN)?;
        let output_elements = count
            .checked_mul(GROUPED_IQ1_OUT)
            .ok_or_else(|| anyhow::anyhow!("grouped IQ1 output count overflow"))?;
        u32::try_from(output_elements)?;
        output_elements
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| anyhow::anyhow!("grouped IQ1 output bytes overflow"))?;
        Ok(Self {
            count,
            weight_bytes,
            output_elements,
            in_dim: GROUPED_IQ1_IN,
            out_dim: GROUPED_IQ1_OUT,
            input_rows: 1,
        })
    }

    #[cfg(test)]
    fn down(count: usize, input_dims: &[usize]) -> Result<Self> {
        anyhow::ensure!(
            count == 6 && input_dims == [6, 2304],
            "grouped IQ1 down requires exactly six [6,2304] rows"
        );
        let weight_bytes = weight_byte_len(DeepSeek4DType::IQ1S, 5120, 2304)?;
        let output_elements = count
            .checked_mul(5120)
            .ok_or_else(|| anyhow::anyhow!("grouped IQ1 down output overflow"))?;
        u32::try_from(output_elements)?;
        output_elements
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| anyhow::anyhow!("grouped IQ1 down output bytes overflow"))?;
        Ok(Self {
            count,
            weight_bytes,
            output_elements,
            in_dim: 2304,
            out_dim: 5120,
            input_rows: 6,
        })
    }

    fn validate_weight(&self, dims: &[usize], dtype: DeepSeek4DType, bytes: usize) -> Result<()> {
        anyhow::ensure!(
            dtype == DeepSeek4DType::IQ1S,
            "grouped IQ1 requires IQ1_S weights"
        );
        anyhow::ensure!(
            dims == [self.out_dim, self.in_dim],
            "grouped IQ1 weights have the wrong native geometry"
        );
        anyhow::ensure!(
            bytes == self.weight_bytes,
            "grouped IQ1 packed span must be exact"
        );
        Ok(())
    }
}

/// Pure checked span validation, also exercised without initializing Metal.
#[allow(dead_code)]
fn grouped_iq1_span(
    layout: &candle_core::Layout,
    dtype: candle_core::DType,
    elements: usize,
    buffer_bytes: usize,
) -> Result<usize> {
    let count = layout
        .dims()
        .iter()
        .try_fold(1usize, |n, &dim| n.checked_mul(dim))
        .ok_or_else(|| anyhow::anyhow!("grouped IQ1 layout element count overflow"))?;
    anyhow::ensure!(
        count == elements && layout.is_contiguous(),
        "grouped IQ1 storage must have an exact contiguous layout"
    );
    let size = dtype.size_in_bytes();
    let offset = layout
        .start_offset()
        .checked_mul(size)
        .ok_or_else(|| anyhow::anyhow!("grouped IQ1 buffer offset overflow"))?;
    let alignment = if dtype == candle_core::DType::U8 {
        2
    } else {
        size
    };
    anyhow::ensure!(
        offset.is_multiple_of(alignment),
        "grouped IQ1 packed offset must be two-byte aligned"
    );
    let end = elements
        .checked_mul(size)
        .and_then(|bytes| offset.checked_add(bytes))
        .ok_or_else(|| anyhow::anyhow!("grouped IQ1 buffer span overflow"))?;
    anyhow::ensure!(end <= buffer_bytes, "grouped IQ1 span outside buffer");
    Ok(offset)
}

fn dense_f32(weights: &RawTensor, device: &candle_core::Device) -> Result<Tensor> {
    // Raw dense decoding already reads host bytes. Cast there before upload:
    // Metal cannot cast I32 to F32, and this avoids a separate GPU cast for
    // half-precision weights. Keep RawTensor::to_dense's original dtype for
    // non-matmul users such as the integer hash-routing tables.
    let dense = weights
        .to_dense(&candle_core::Device::Cpu)?
        .to_dtype(candle_core::DType::F32)?
        .to_device(device)?;
    #[cfg(all(test, target_os = "macos"))]
    crate::deepseek4_gguf::observe_maya_dense_copy(weights, &dense)?;
    Ok(dense)
}

#[cfg(target_os = "macos")]
fn dense_prefill_bounded(input: &Tensor, weight: &Tensor, k: usize, n: usize) -> Result<Tensor> {
    use candle_core::backend::BackendStorage;
    use candle_core::{DType, MetalStorage, Storage};
    use candle_metal_kernels::{GemmDType, Kernels, call_mlx_gemm};
    use objc2_metal::MTLResource;
    use std::collections::HashMap;
    use std::sync::{LazyLock, Mutex};
    static KERNELS: LazyLock<Mutex<HashMap<candle_core::metal_backend::DeviceId, Kernels>>> =
        LazyLock::new(|| Mutex::new(HashMap::new()));
    anyhow::ensure!(
        input.dtype() == DType::F32
            && weight.dtype() == DType::F32
            && input.is_contiguous()
            && weight.is_contiguous()
            && input.dims() == [input.dim(0)?, k]
            && weight.dims() == [n, k]
            && input.device().same_device(weight.device()),
        "bounded dense prefill shape/device"
    );
    let m = input.dim(0)?;
    anyhow::ensure!(
        [m, n, k].iter().all(|&v| v > 0 && v <= i32::MAX as usize),
        "bounded dense prefill requires positive MLX i32 dimensions"
    );
    let elements = m.checked_mul(n).context("dense output overflow")?;
    let output_bytes = elements
        .checked_mul(4)
        .context("dense output byte overflow")?;
    let input_elements = m.checked_mul(k).context("dense input overflow")?;
    let weight_elements = n.checked_mul(k).context("dense weight overflow")?;
    let (lhs, ll) = input.storage_and_layout();
    let (rhs, rl) = weight.storage_and_layout();
    let (Storage::Metal(lhs), Storage::Metal(rhs)) = (&*lhs, &*rhs) else {
        anyhow::bail!("bounded dense prefill requires Metal");
    };
    let device = lhs.device();
    anyhow::ensure!(
        lhs.dtype() == DType::F32
            && rhs.dtype() == DType::F32
            && rhs.device().id() == device.id()
            && std::ptr::eq(
                lhs.buffer().as_ref().device().as_ref(),
                device.metal_device().as_ref()
            )
            && std::ptr::eq(
                rhs.buffer().as_ref().device().as_ref(),
                device.metal_device().as_ref()
            ),
        "bounded dense actual storage device/dtype mismatch"
    );
    let lhs_offset = grouped_iq1_span(ll, DType::F32, input_elements, lhs.buffer().length())?;
    let rhs_offset = grouped_iq1_span(rl, DType::F32, weight_elements, rhs.buffer().length())?;
    let output = device.new_private_buffer(elements, DType::F32, "dinf-dense-prefill")?;
    let output_buffer: &candle_metal_kernels::metal::Buffer = &output;
    anyhow::ensure!(
        output.length() >= output_bytes
            && std::ptr::eq(
                output_buffer.as_ref().device().as_ref(),
                device.metal_device().as_ref()
            ),
        "bounded dense output span/device mismatch"
    );
    let mut kernels = KERNELS
        .lock()
        .map_err(|_| anyhow::anyhow!("dense kernel cache poisoned"))?;
    let kernels = kernels.entry(device.id()).or_default();
    let encoder = device.command_encoder()?;
    call_mlx_gemm(
        device.metal_device(),
        encoder.as_ref(),
        kernels,
        GemmDType::F32,
        (1, m, n, k),
        ll.stride(),
        lhs_offset,
        lhs.buffer(),
        &[1, k],
        rhs_offset,
        rhs.buffer(),
        &output,
    )?;
    Ok(Tensor::from((
        Storage::Metal(MetalStorage::new(
            output,
            device.clone(),
            elements,
            DType::F32,
        )),
        candle_core::Shape::from((m, n)),
    )))
}

fn is_dense(dtype: DeepSeek4DType) -> bool {
    matches!(
        dtype,
        DeepSeek4DType::F32 | DeepSeek4DType::F16 | DeepSeek4DType::BF16 | DeepSeek4DType::I32
    )
}

#[cfg(target_os = "macos")]
mod metal {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    use candle_core::backend::BackendStorage;
    use candle_core::{
        CpuStorage, CustomOp1, CustomOp2, CustomOp3, DType, Layout, MetalStorage, Result, Shape,
        Storage, Tensor,
    };
    use candle_metal_kernels::metal::{ComputePipeline, Library};
    use objc2_metal::{MTLComputePipelineState, MTLSize};

    use super::DeepSeek4DType;

    pub(super) fn iq1_reuse_base_msl() -> String {
        format!(
            "{}\n{}\n{}",
            candle_metal_kernels::source::QUANTIZED,
            EXTRA_MSL,
            include_str!("deepseek4_q8_rows_seq4.metal")
        )
    }

    const EXTRA_MSL: &str = r#"
using namespace metal;

typedef struct {
    uint8_t e;
    uint8_t qs[16];
} block_mxfp4;

static inline float dsv4_e8m0_to_fp32(uint8_t x) {
    // MXFP4 stores an E8M0 scale and the packed E2M1 values are doubled.
    // This matches GGML_E8M0_TO_FP32_HALF in llama.cpp.
    uint32_t bits = x < 2 ? (0x00200000 << x) : (uint32_t) (x - 1) << 23;
    return as_type<float>(bits);
}

constant float dsv4_mxfp4_values[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

template <typename type4x4>
void dsv4_dequantize_mxfp4(
        device const block_mxfp4 * block,
        short il,
        thread type4x4 & values) {
    device const uint8_t * q = block->qs;
    const float scale = dsv4_e8m0_to_fp32(block->e);
    const uint8_t shift = il >= 1 ? 4 : 0;
    for (int i = 0; i < 16; ++i) {
        values[i / 4][i % 4] =
            scale * dsv4_mxfp4_values[(q[i] >> shift) & 0x0f];
    }
}

template<typename block_q>
struct dsv4_decode_scratch {
    typedef half4x4 type;
};

// Native IQ1_S experts decode in F32. A half intermediate both rounds legal
// weights and overflows for finite block scales; keep other formats unchanged.
template<>
struct dsv4_decode_scratch<block_iq1_s> {
    typedef float4x4 type;
};

// Q4_K retains finite decoded F32 weights without a half register boundary.
template<>
struct dsv4_decode_scratch<block_q4_K> {
    typedef float4x4 type;
};

// Q2_K retains finite decoded F32 weights without a half register boundary.
template<>
struct dsv4_decode_scratch<block_q2_K> {
    typedef float4x4 type;
};

// Q2_K decoder matching ggml's dequantize_row_q2_K layout without half-coef
// underflow on subnormal scales.
template <typename type4x4>
void dsv4_dequantize_q2_K(device const block_q2_K *xb, short il, thread type4x4 & reg) {
    const uint8_t sc = xb->scales[il];
    const float dl = float(xb->d) * float(sc & 0x0Fu);
    const float ml = float(xb->dmin) * float(sc >> 4);
    device const uchar * q = xb->qs + 32 * (il >> 3) + 16 * (il & 1);
    const ushort shift = ushort(2 * ((il >> 1) & 3));
    for (int i = 0; i < 16; ++i) {
        reg[i/4][i%4] = dl * float((q[i] >> shift) & 3u) - ml;
    }
}

// Q4_K decoder adapted from Candle's MIT-licensed quantized.metal.
// Preserve its layout and arithmetic, but promote before dividing the scale:
// half division by 16 loses finite subnormal scales for the upper nibbles.
template <typename type4x4>
void dsv4_dequantize_q4_K(device const block_q4_K *xb, short il, thread type4x4 & reg) {
    device const uchar * q = xb->qs;

    short is = (il/4) * 2;
    q = q + (il/4) * 32 + 16 * (il&1);
    il = il & 3;
    const uchar2 sc = get_scale_min_k4_just2(is, il/2, xb->scales);
    const float d   = il < 2 ? float(xb->d) : float(xb->d) / 16.0f;
    const float min = xb->dmin;
    const float dl = d * sc[0];
    const float ml = min * sc[1];

    const ushort mask = il<2 ? 0x0F : 0xF0;
    for (int i = 0; i < 16; ++i) {
        reg[i/4][i%4] = dl * (q[i] & mask) - ml;
    }
}


template<
    typename block_q,
    short nl,
    void (*dequantize)(device const block_q *, short, thread typename dsv4_decode_scratch<block_q>::type &),
    bool use_simd = false,
    bool decode_rows = false>
kernel void dinf_dsv4_qmatmul(
        device const uchar * weights [[buffer(0)]],
        device const float * input [[buffer(1)]],
        device float * output [[buffer(2)]],
        constant uint & k_dim [[buffer(3)]],
        constant uint & out_dim [[buffer(4)]],
        constant uint & total_rows [[buffer(5)]],
        constant uint & weight_row_bytes [[buffer(6)]],
        uint gid [[thread_position_in_grid]],
        uint group [[threadgroup_position_in_grid]],
        ushort simd_group [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    if (use_simd) {
        // Four independent outputs per threadgroup. A whole SIMD group
        // takes the same early exit, so simd_sum never has inactive lanes.
        gid = group * 4u + uint(simd_group);
    }
    if (gid >= total_rows * out_dim) {
        return;
    }
    // Adjacent workgroups reuse a weight row across independent requests.
    const uint row = decode_rows ? gid / total_rows : gid % out_dim;
    const uint token = decode_rows ? gid % total_rows : gid / out_dim;
    device const block_q * weight_row =
        (device const block_q *)(weights + size_t(row) * weight_row_bytes);
    const uint blocks = k_dim / (uint(nl) * 16u);
    float sum = 0.0f;
    if (use_simd) {
        // Each chunk decodes 16 adjacent weights. Distributing chunks (rather
        // than whole quant blocks) also fills lanes for narrow expert matrices.
        for (uint chunk = uint(lane); chunk < blocks * uint(nl); chunk += 32u) {
            const uint block_index = chunk / uint(nl);
            const short il = short(chunk % uint(nl));
            typename dsv4_decode_scratch<block_q>::type values;
            dequantize(weight_row + block_index, il, values);
            const uint base = block_index * uint(nl) * 16u + uint(il) * 16u;
            for (uint i = 0; i < 16; ++i) {
                sum += float(values[i / 4][i % 4]) * input[token * k_dim + base + i];
            }
        }
        sum = simd_sum(sum);
    } else {
        // Preserve the original loop and arithmetic as the reference/fallback.
        for (uint block_index = 0; block_index < blocks; ++block_index) {
            for (short il = 0; il < nl; ++il) {
                typename dsv4_decode_scratch<block_q>::type values;
                dequantize(weight_row + block_index, il, values);
                const uint base = block_index * uint(nl) * 16u + uint(il) * 16u;
                for (uint i = 0; i < 16; ++i) {
                    sum += float(values[i / 4][i % 4]) * input[token * k_dim + base + i];
                }
            }
        }
    }
    if (!use_simd || lane == 0) {
        output[decode_rows ? token * out_dim + row : gid] = sum;
    }
}

// One SIMD group owns one weight row and four separate token sums.
// Each sum uses precisely the scalar SIMD lane/chunk order; only the decode
// and weight loads are shared. Tail guards stay uniform across all 32 lanes.
template<typename block_q, short nl,
    void (*dequantize)(device const block_q *, short, thread typename dsv4_decode_scratch<block_q>::type &)>
kernel void dinf_dsv4_reuse4(
        device const uchar * weights [[buffer(0)]],
        device const float * input [[buffer(1)]],
        device float * output [[buffer(2)]],
        constant uint & k_dim [[buffer(3)]],
        constant uint & out_dim [[buffer(4)]],
        constant uint & total_rows [[buffer(5)]],
        constant uint & weight_row_bytes [[buffer(6)]],
        uint group [[threadgroup_position_in_grid]],
        ushort simd_group [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint row_groups = (out_dim + 3u) / 4u;
    const uint row = (group % row_groups) * 4u + uint(simd_group);
    const uint token = (group / row_groups) * 4u;
    if (row >= out_dim || token >= total_rows) return;
    device const block_q * weight_row =
        (device const block_q *)(weights + size_t(row) * weight_row_bytes);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint chunk = uint(lane); chunk < k_dim / 16u; chunk += 32u) {
        const uint block_index = chunk / uint(nl);
        const short il = short(chunk % uint(nl));
        typename dsv4_decode_scratch<block_q>::type values;
        dequantize(weight_row + block_index, il, values);
        const uint base = chunk * 16u;
        for (uint i = 0; i < 16; ++i) {
            const float w = float(values[i / 4][i % 4]);
            s0 += w * input[token * k_dim + base + i];
            if (token + 1u < total_rows) s1 += w * input[(token + 1u) * k_dim + base + i];
            if (token + 2u < total_rows) s2 += w * input[(token + 2u) * k_dim + base + i];
            if (token + 3u < total_rows) s3 += w * input[(token + 3u) * k_dim + base + i];
        }
    }
    s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
    if (lane == 0) {
        output[token * out_dim + row] = s0;
        if (token + 1u < total_rows) output[(token + 1u) * out_dim + row] = s1;
        if (token + 2u < total_rows) output[(token + 2u) * out_dim + row] = s2;
        if (token + 3u < total_rows) output[(token + 3u) * out_dim + row] = s3;
    }
}

typedef decltype(dinf_dsv4_reuse4<block_q5_K, 16, dequantize_q5_K>) dsv4_reuse4_fn;
template [[host_name("dinf_dsv4_q5k_reuse4")]] kernel dsv4_reuse4_fn
    dinf_dsv4_reuse4<block_q5_K, 16, dequantize_q5_K>;
template [[host_name("dinf_dsv4_iq1_m_reuse4")]] kernel dsv4_reuse4_fn
    dinf_dsv4_reuse4<block_iq1_m, 16, dequantize_iq1_m>;
template [[host_name("dinf_dsv4_iq2_xxs_reuse4")]] kernel dsv4_reuse4_fn
    dinf_dsv4_reuse4<block_iq2_xxs, 16, dequantize_iq2_xxs>;
template [[host_name("dinf_dsv4_iq2_xs_reuse4")]] kernel dsv4_reuse4_fn
    dinf_dsv4_reuse4<block_iq2_xs, 16, dequantize_iq2_xs>;
template [[host_name("dinf_dsv4_q2k_reuse4")]] kernel dsv4_reuse4_fn
    dinf_dsv4_reuse4<block_q2_K, 16, dsv4_dequantize_q2_K>;

typedef decltype(dinf_dsv4_qmatmul<block_iq2_xs, 16, dequantize_iq2_xs>) dsv4_iq2_xs_fn;
typedef decltype(dinf_dsv4_qmatmul<block_iq3_xxs, 16, dequantize_iq3_xxs>) dsv4_iq3_xxs_fn;
typedef decltype(dinf_dsv4_qmatmul<block_iq3_s, 16, dequantize_iq3_s>) dsv4_iq3_s_fn;
typedef decltype(dinf_dsv4_qmatmul<block_iq1_m, 16, dequantize_iq1_m>) dsv4_iq1_m_fn;
// IQ1_S uses the vendored decoder: 16 chunks of 16 values per 50-byte block.
typedef decltype(dinf_dsv4_qmatmul<block_iq1_s, 16, dequantize_iq1_s>) dsv4_iq1_s_fn;
typedef decltype(dinf_dsv4_qmatmul<block_q6_K, 16, dequantize_q6_K>) dsv4_q6k_fn;
typedef decltype(dinf_dsv4_qmatmul<block_q8_0, 2, dequantize_q8_0>) dsv4_q8_0_fn;
typedef decltype(dinf_dsv4_qmatmul<block_mxfp4, 2, dsv4_dequantize_mxfp4>) dsv4_mxfp4_fn;

typedef decltype(dinf_dsv4_qmatmul<block_iq2_xxs, 16, dequantize_iq2_xxs>) dsv4_iq2_xxs_fn;
typedef decltype(dinf_dsv4_qmatmul<block_q5_K, 16, dequantize_q5_K>) dsv4_q5k_fn;
typedef decltype(dinf_dsv4_qmatmul<block_q4_K, 16, dsv4_dequantize_q4_K>) dsv4_q4k_fn;
typedef decltype(dinf_dsv4_qmatmul<block_q2_K, 16, dsv4_dequantize_q2_K>) dsv4_q2k_fn;
template [[host_name("dinf_dsv4_q2k")]] kernel dsv4_q2k_fn
    dinf_dsv4_qmatmul<block_q2_K, 16, dsv4_dequantize_q2_K>;
template [[host_name("dinf_dsv4_q2k_simd")]] kernel dsv4_q2k_fn
    dinf_dsv4_qmatmul<block_q2_K, 16, dsv4_dequantize_q2_K, true>;
template [[host_name("dinf_dsv4_q2k_rows")]] kernel dsv4_q2k_fn
    dinf_dsv4_qmatmul<block_q2_K, 16, dsv4_dequantize_q2_K, false, true>;
template [[host_name("dinf_dsv4_q2k_simd_rows")]] kernel dsv4_q2k_fn
    dinf_dsv4_qmatmul<block_q2_K, 16, dsv4_dequantize_q2_K, true, true>;
template [[host_name("dinf_dsv4_q4k")]] kernel dsv4_q4k_fn
    dinf_dsv4_qmatmul<block_q4_K, 16, dsv4_dequantize_q4_K>;
template [[host_name("dinf_dsv4_q4k_simd")]] kernel dsv4_q4k_fn
    dinf_dsv4_qmatmul<block_q4_K, 16, dsv4_dequantize_q4_K, true>;
template [[host_name("dinf_dsv4_q4k_rows")]] kernel dsv4_q4k_fn
    dinf_dsv4_qmatmul<block_q4_K, 16, dsv4_dequantize_q4_K, false, true>;
template [[host_name("dinf_dsv4_q4k_simd_rows")]] kernel dsv4_q4k_fn
    dinf_dsv4_qmatmul<block_q4_K, 16, dsv4_dequantize_q4_K, true, true>;

template [[host_name("dinf_dsv4_iq2_xxs")]] kernel dsv4_iq2_xxs_fn
    dinf_dsv4_qmatmul<block_iq2_xxs, 16, dequantize_iq2_xxs>;
template [[host_name("dinf_dsv4_iq2_xxs_simd")]] kernel dsv4_iq2_xxs_fn
    dinf_dsv4_qmatmul<block_iq2_xxs, 16, dequantize_iq2_xxs, true>;
template [[host_name("dinf_dsv4_iq2_xxs_rows")]] kernel dsv4_iq2_xxs_fn
    dinf_dsv4_qmatmul<block_iq2_xxs, 16, dequantize_iq2_xxs, false, true>;
template [[host_name("dinf_dsv4_iq2_xxs_simd_rows")]] kernel dsv4_iq2_xxs_fn
    dinf_dsv4_qmatmul<block_iq2_xxs, 16, dequantize_iq2_xxs, true, true>;
template [[host_name("dinf_dsv4_q5k")]] kernel dsv4_q5k_fn
    dinf_dsv4_qmatmul<block_q5_K, 16, dequantize_q5_K>;
template [[host_name("dinf_dsv4_q5k_simd")]] kernel dsv4_q5k_fn
    dinf_dsv4_qmatmul<block_q5_K, 16, dequantize_q5_K, true>;
template [[host_name("dinf_dsv4_q5k_rows")]] kernel dsv4_q5k_fn
    dinf_dsv4_qmatmul<block_q5_K, 16, dequantize_q5_K, false, true>;
template [[host_name("dinf_dsv4_q5k_simd_rows")]] kernel dsv4_q5k_fn
    dinf_dsv4_qmatmul<block_q5_K, 16, dequantize_q5_K, true, true>;
template [[host_name("dinf_dsv4_iq2_xs")]] kernel dsv4_iq2_xs_fn
    dinf_dsv4_qmatmul<block_iq2_xs, 16, dequantize_iq2_xs>;
template [[host_name("dinf_dsv4_iq3_xxs")]] kernel dsv4_iq3_xxs_fn
    dinf_dsv4_qmatmul<block_iq3_xxs, 16, dequantize_iq3_xxs>;
template [[host_name("dinf_dsv4_iq3_s")]] kernel dsv4_iq3_s_fn
    dinf_dsv4_qmatmul<block_iq3_s, 16, dequantize_iq3_s>;
template [[host_name("dinf_dsv4_iq1_m")]] kernel dsv4_iq1_m_fn
    dinf_dsv4_qmatmul<block_iq1_m, 16, dequantize_iq1_m>;
template [[host_name("dinf_dsv4_iq1_s")]] kernel dsv4_iq1_s_fn
    dinf_dsv4_qmatmul<block_iq1_s, 16, dequantize_iq1_s>;
template [[host_name("dinf_dsv4_q6k")]] kernel dsv4_q6k_fn
    dinf_dsv4_qmatmul<block_q6_K, 16, dequantize_q6_K>;
template [[host_name("dinf_dsv4_q8_0")]] kernel dsv4_q8_0_fn
    dinf_dsv4_qmatmul<block_q8_0, 2, dequantize_q8_0>;
template [[host_name("dinf_dsv4_mxfp4")]] kernel dsv4_mxfp4_fn
    dinf_dsv4_qmatmul<block_mxfp4, 2, dsv4_dequantize_mxfp4>;

template [[host_name("dinf_dsv4_iq2_xs_simd")]] kernel dsv4_iq2_xs_fn
    dinf_dsv4_qmatmul<block_iq2_xs, 16, dequantize_iq2_xs, true>;
template [[host_name("dinf_dsv4_iq3_xxs_simd")]] kernel dsv4_iq3_xxs_fn
    dinf_dsv4_qmatmul<block_iq3_xxs, 16, dequantize_iq3_xxs, true>;
template [[host_name("dinf_dsv4_iq3_s_simd")]] kernel dsv4_iq3_s_fn
    dinf_dsv4_qmatmul<block_iq3_s, 16, dequantize_iq3_s, true>;
template [[host_name("dinf_dsv4_iq1_m_simd")]] kernel dsv4_iq1_m_fn
    dinf_dsv4_qmatmul<block_iq1_m, 16, dequantize_iq1_m, true>;
template [[host_name("dinf_dsv4_iq1_s_simd")]] kernel dsv4_iq1_s_fn
    dinf_dsv4_qmatmul<block_iq1_s, 16, dequantize_iq1_s, true>;
template [[host_name("dinf_dsv4_q6k_simd")]] kernel dsv4_q6k_fn
    dinf_dsv4_qmatmul<block_q6_K, 16, dequantize_q6_K, true>;
template [[host_name("dinf_dsv4_q8_0_simd")]] kernel dsv4_q8_0_fn
    dinf_dsv4_qmatmul<block_q8_0, 2, dequantize_q8_0, true>;
template [[host_name("dinf_dsv4_mxfp4_simd")]] kernel dsv4_mxfp4_fn
    dinf_dsv4_qmatmul<block_mxfp4, 2, dsv4_dequantize_mxfp4, true>;

template [[host_name("dinf_dsv4_iq2_xs_rows")]] kernel dsv4_iq2_xs_fn
    dinf_dsv4_qmatmul<block_iq2_xs, 16, dequantize_iq2_xs, false, true>;
template [[host_name("dinf_dsv4_iq3_xxs_rows")]] kernel dsv4_iq3_xxs_fn
    dinf_dsv4_qmatmul<block_iq3_xxs, 16, dequantize_iq3_xxs, false, true>;
template [[host_name("dinf_dsv4_iq3_s_rows")]] kernel dsv4_iq3_s_fn
    dinf_dsv4_qmatmul<block_iq3_s, 16, dequantize_iq3_s, false, true>;
template [[host_name("dinf_dsv4_iq1_m_rows")]] kernel dsv4_iq1_m_fn
    dinf_dsv4_qmatmul<block_iq1_m, 16, dequantize_iq1_m, false, true>;
template [[host_name("dinf_dsv4_iq1_s_rows")]] kernel dsv4_iq1_s_fn
    dinf_dsv4_qmatmul<block_iq1_s, 16, dequantize_iq1_s, false, true>;
template [[host_name("dinf_dsv4_q6k_rows")]] kernel dsv4_q6k_fn
    dinf_dsv4_qmatmul<block_q6_K, 16, dequantize_q6_K, false, true>;
template [[host_name("dinf_dsv4_q8_0_rows")]] kernel dsv4_q8_0_fn
    dinf_dsv4_qmatmul<block_q8_0, 2, dequantize_q8_0, false, true>;
template [[host_name("dinf_dsv4_mxfp4_rows")]] kernel dsv4_mxfp4_fn
    dinf_dsv4_qmatmul<block_mxfp4, 2, dsv4_dequantize_mxfp4, false, true>;

template [[host_name("dinf_dsv4_iq2_xs_simd_rows")]] kernel dsv4_iq2_xs_fn
    dinf_dsv4_qmatmul<block_iq2_xs, 16, dequantize_iq2_xs, true, true>;
template [[host_name("dinf_dsv4_iq3_xxs_simd_rows")]] kernel dsv4_iq3_xxs_fn
    dinf_dsv4_qmatmul<block_iq3_xxs, 16, dequantize_iq3_xxs, true, true>;
template [[host_name("dinf_dsv4_iq3_s_simd_rows")]] kernel dsv4_iq3_s_fn
    dinf_dsv4_qmatmul<block_iq3_s, 16, dequantize_iq3_s, true, true>;
template [[host_name("dinf_dsv4_iq1_m_simd_rows")]] kernel dsv4_iq1_m_fn
    dinf_dsv4_qmatmul<block_iq1_m, 16, dequantize_iq1_m, true, true>;
template [[host_name("dinf_dsv4_iq1_s_simd_rows")]] kernel dsv4_iq1_s_fn
    dinf_dsv4_qmatmul<block_iq1_s, 16, dequantize_iq1_s, true, true>;
template [[host_name("dinf_dsv4_q6k_simd_rows")]] kernel dsv4_q6k_fn
    dinf_dsv4_qmatmul<block_q6_K, 16, dequantize_q6_K, true, true>;
template [[host_name("dinf_dsv4_q8_0_simd_rows")]] kernel dsv4_q8_0_fn
    dinf_dsv4_qmatmul<block_q8_0, 2, dequantize_q8_0, true, true>;
template [[host_name("dinf_dsv4_mxfp4_simd_rows")]] kernel dsv4_mxfp4_fn
    dinf_dsv4_qmatmul<block_mxfp4, 2, dsv4_dequantize_mxfp4, true, true>;

// audreyt/ds4 0dff39f91721bcf3472813c6d2bebf9353df2a1a,
// metal/dense.metal:87-125,285-368. Two outputs share one activation load;
// each independent token uses the same decode tree, never half tiled prefill.
template <ushort NSG>
kernel void dinf_dsv41_q8_f32(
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
    threadgroup float partial[2][32];
    const uint groups_per_token = out_dim / 2u + out_dim % 2u;
    const uint token = group / groups_per_token;
    const uint row0 = (group % groups_per_token) * 2u;
    const uint ix = lane / 4u, il = lane % 4u;
    float sum[2] = {0.0f, 0.0f};
    for (uint ib = uint(sg) * 8u + ix; ib < k_dim / 32u; ib += NSG * 8u) {
        float yl[8];
        for (ushort i = 0; i < 8; ++i)
            yl[i] = input[token * k_dim + ib * 32u + il * 8u + i];
        for (ushort row = 0; row < 2 && row0 + row < out_dim; ++row) {
            device const block_q8_0 *blocks =
                (device const block_q8_0 *)(weights + size_t(row0 + row) * weight_row_bytes);
            device const int8_t *qs = blocks[ib].qs + il * 8u;
            float sumq = 0.0f;
            for (ushort i = 0; i < 8; ++i) sumq += float(qs[i]) * yl[i];
            sum[row] += sumq * float(blocks[ib].d);
        }
    }
    for (ushort row = 0; row < 2; ++row) {
        if (sg == 0) partial[row][lane] = 0.0f;
        sum[row] = simd_sum(sum[row]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort row = 0; row < 2; ++row)
        if (lane == 0) partial[row][sg] = sum[row];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort row = 0; row < 2 && row0 + row < out_dim; ++row) {
        const float total = simd_sum(partial[row][lane]);
        if (lane == 0 && sg == 0) output[token * out_dim + row0 + row] = total;
    }
}
typedef decltype(dinf_dsv41_q8_f32<4>) dsv41_q8_fn;
template [[host_name("dinf_dsv41_q8_f32_nsg4")]] kernel dsv41_q8_fn dinf_dsv41_q8_f32<4>;
template [[host_name("dinf_dsv41_q8_f32_nsg8")]] kernel dsv41_q8_fn dinf_dsv41_q8_f32<8>;

// Grouped output-A: only activation selection differs from NSG4 above.
// Even rows_per_group ensures the two rows always share one input group.
kernel void dinf_dsv41_q8_f32_grouped_nsg4(
        device const uchar *weights [[buffer(0)]],
        device const float *input [[buffer(1)]],
        device float *output [[buffer(2)]],
        constant uint &k_dim [[buffer(3)]],
        constant uint &out_dim [[buffer(4)]],
        constant uint &rows_per_group [[buffer(5)]],
        constant uint &weight_row_bytes [[buffer(6)]],
        uint group [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[2][32];
    const uint row0 = group * 2u;
    const uint token = row0 / rows_per_group;
    const uint ix = lane / 4u, il = lane % 4u;
    float sum[2] = {0.0f, 0.0f};
    for (uint ib = uint(sg) * 8u + ix; ib < k_dim / 32u; ib += 4u * 8u) {
        float yl[8];
        for (ushort i = 0; i < 8; ++i)
            yl[i] = input[token * k_dim + ib * 32u + il * 8u + i];
        for (ushort row = 0; row < 2 && row0 + row < out_dim; ++row) {
            device const block_q8_0 *blocks =
                (device const block_q8_0 *)(weights + size_t(row0 + row) * weight_row_bytes);
            device const int8_t *qs = blocks[ib].qs + il * 8u;
            float sumq = 0.0f;
            for (ushort i = 0; i < 8; ++i) sumq += float(qs[i]) * yl[i];
            sum[row] += sumq * float(blocks[ib].d);
        }
    }
    for (ushort row = 0; row < 2; ++row) {
        if (sg == 0) partial[row][lane] = 0.0f;
        sum[row] = simd_sum(sum[row]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort row = 0; row < 2; ++row)
        if (lane == 0) partial[row][sg] = sum[row];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort row = 0; row < 2 && row0 + row < out_dim; ++row) {
        const float total = simd_sum(partial[row][lane]);
        if (lane == 0 && sg == 0) output[row0 + row] = total;
    }
}

// Same IQ1_S F32 scratch, lane/chunk loop and SIMD reduction as the separate
// matvec. Only choose an independent packed buffer and destination span.
template<
    typename block_q,
    short nl, bool per_matrix_input,
    void (*dequantize)(device const block_q *, short, thread typename dsv4_decode_scratch<block_q>::type &)>
kernel void dinf_dsv4_iq1_grouped(
        device const uchar *w0 [[buffer(0)]],
        device const uchar *w1 [[buffer(1)]],
        device const uchar *w2 [[buffer(2)]],
        device const uchar *w3 [[buffer(3)]],
        device const uchar *w4 [[buffer(4)]],
        device const uchar *w5 [[buffer(5)]],
        device const uchar *w6 [[buffer(6)]],
        device const uchar *w7 [[buffer(7)]],
        device const uchar *w8 [[buffer(8)]],
        device const uchar *w9 [[buffer(9)]],
        device const uchar *w10 [[buffer(10)]],
        device const uchar *w11 [[buffer(11)]],
        device const float *input [[buffer(12)]],
        device float *output [[buffer(13)]],
        constant uint4 &geometry [[buffer(14)]],
        uint group [[threadgroup_position_in_grid]],
        ushort simd_group [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint k_dim = geometry.x, out_dim = geometry.y;
    const uint weight_row_bytes = geometry.z;
    const uint gid = group * 4u + uint(simd_group);
    if (gid >= geometry.w * out_dim) return;
    const uint slot = gid / out_dim;
    device const uchar *weights = w0;
    switch (slot) {
        case 1: weights = w1; break;
        case 2: weights = w2; break;
        case 3: weights = w3; break;
        case 4: weights = w4; break;
        case 5: weights = w5; break;
        case 6: weights = w6; break;
        case 7: weights = w7; break;
        case 8: weights = w8; break;
        case 9: weights = w9; break;
        case 10: weights = w10; break;
        case 11: weights = w11; break;
    }
    const uint row = gid % out_dim;
    const uint token = per_matrix_input ? slot : 0;
    device const block_q * weight_row =
        (device const block_q *)(weights + size_t(row) * weight_row_bytes);
    const uint blocks = k_dim / (uint(nl) * 16u);
    float sum = 0.0f;
    for (uint chunk = uint(lane); chunk < blocks * uint(nl); chunk += 32u) {
        const uint block_index = chunk / uint(nl);
        const short il = short(chunk % uint(nl));
        typename dsv4_decode_scratch<block_q>::type values;
        dequantize(weight_row + block_index, il, values);
        const uint base = block_index * uint(nl) * 16u + uint(il) * 16u;
        for (uint i = 0; i < 16; ++i) {
            sum += float(values[i / 4][i % 4]) * input[token * k_dim + base + i];
        }
    }
    sum = simd_sum(sum);
    if (lane == 0) output[gid] = sum;
}
typedef decltype(dinf_dsv4_iq1_grouped<block_iq1_s, 16, false, dequantize_iq1_s>) dsv4_iq1_grouped_fn;
template [[host_name("dinf_dsv4_iq1_s_grouped_simd")]] kernel dsv4_iq1_grouped_fn
    dinf_dsv4_iq1_grouped<block_iq1_s, 16, false, dequantize_iq1_s>;
typedef decltype(dinf_dsv4_iq1_grouped<block_iq1_s, 16, true, dequantize_iq1_s>) dsv4_iq1_down_fn;
template [[host_name("dinf_dsv4_iq1_s_grouped_down_simd")]] kernel dsv4_iq1_down_fn
    dinf_dsv4_iq1_grouped<block_iq1_s, 16, true, dequantize_iq1_s>;
"#;

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub(super) enum KernelKind {
        Serial,
        Simd,
        Reuse4,
        V41Q8Nsg4,
        V41Q8Nsg8,
        V41Q8GroupedNsg4,
        V41Q8RowsSeq4,
        V41Q8RowsSeq4Wide,
        V41Q5kMv,
        V41Q5kMvBf16,
        V41Q5kMvB2,
        V41Q5kMvB2Bf16,
        V41Q5kMvBatch2,
        V41Q5kMvBatch2Bf16,
        V41Q5kMvBatch4,
        V41Q5kMvBatch4Bf16,
        V41Q5kMvBatch8,
        V41Q5kMvBatch8Bf16,
        V41Q5kGroupedMv,
        V41Q5kGroupedMvBf16,
        V41Q5kGroupedMvBatch2Bf16,
        V41Q5kGroupedMvBatch4Bf16,
        V41Q5kGroupedMvBatch8Bf16,
        V41Q5kPairSwigluBf16,
        V41Q5kPairSwigluBatch2Bf16,
        V41Q5kPairSwigluBatch4Bf16,
        V41Q5kPairSwigluBatch8Bf16,
        V41Q8PairBf16,
        V41Q8PairBatch2Bf16,
        V41Q8PairBatch4Bf16,
        V41Q8PairBatch8Bf16,
        V41Q8Mv,
        V41Q8MvBf16,
        V41Q8MvBatch2,
        V41Q8MvBatch2Bf16,
        V41Q8MvBatch4,
        V41Q8MvBatch4Bf16,
        V41Q8MvBatch8,
        V41Q8MvBatch8Bf16,
        V41Q8GroupedMvBf16,
        V41Q8GroupedMvBatch2Bf16,
        V41Q8GroupedMvBatch4Bf16,
        V41Q8GroupedMvBatch8Bf16,
        V41Q8PairSwigluBf16,
        V41Q8PairSwigluBatch2Bf16,
        V41Q8PairSwigluBatch4Bf16,
        V41Q8PairSwigluBatch8Bf16,
        V41ExpertsGateUpSwiglu,
        V41ExpertsDown,
        V41ExpertsDownAddBf16,
        V41ReduceDownAddBf16,
        V41BatchExpertsGateUpSwiglu,
        V41BatchExpertsDown,
        GroupedIq1Simd,
        #[cfg(test)]
        GroupedIq1DownSimd,
    }

    #[derive(Default)]
    struct DevicePipelines {
        library: Option<Library>,
        pipelines: HashMap<(DeepSeek4DType, KernelKind, bool), ComputePipeline>,
    }

    static PIPELINES: OnceLock<
        Mutex<HashMap<candle_core::metal_backend::DeviceId, DevicePipelines>>,
    > = OnceLock::new();

    fn kernel_name(dtype: DeepSeek4DType) -> Result<&'static str> {
        Ok(match dtype {
            DeepSeek4DType::IQ2XXS => "dinf_dsv4_iq2_xxs",
            DeepSeek4DType::Q2K => "dinf_dsv4_q2k",
            DeepSeek4DType::Q4K => "dinf_dsv4_q4k",
            DeepSeek4DType::Q5K => "dinf_dsv4_q5k",
            DeepSeek4DType::IQ2XS => "dinf_dsv4_iq2_xs",
            DeepSeek4DType::IQ3XXS => "dinf_dsv4_iq3_xxs",
            DeepSeek4DType::IQ3S => "dinf_dsv4_iq3_s",
            DeepSeek4DType::IQ1M => "dinf_dsv4_iq1_m",
            DeepSeek4DType::IQ1S => "dinf_dsv4_iq1_s",
            DeepSeek4DType::Q6K => "dinf_dsv4_q6k",
            DeepSeek4DType::Q8_0 => "dinf_dsv4_q8_0",
            DeepSeek4DType::MXFP4 => "dinf_dsv4_mxfp4",
            dtype => candle_core::bail!("DeepSeek V4 Metal matmul does not support {dtype:?}"),
        })
    }

    fn pipeline(
        device: &candle_core::MetalDevice,
        dtype: DeepSeek4DType,
        kind: KernelKind,
        decode_rows: bool,
    ) -> Result<ComputePipeline> {
        let key = (dtype, kind, decode_rows);
        let pipelines = PIPELINES.get_or_init(|| Mutex::new(HashMap::new()));
        let mut cache = pipelines
            .lock()
            .map_err(|_| candle_core::Error::Msg("V4 pipeline cache lock poisoned".into()))?;
        let entry = cache.entry(device.id()).or_default();
        if let Some(pipeline) = entry.pipelines.get(&key) {
            return Ok(pipeline.clone());
        }
        let name = kernel_name(dtype)?;
        if entry.library.is_none() {
            let source = format!("{}\n{}", candle_metal_kernels::source::QUANTIZED, EXTRA_MSL);
            let source = format!(
                "{source}\n{}\n{}",
                include_str!("deepseek4_q8_rows_seq4.metal"),
                include_str!("deepseek4_v41_decode.metal")
            );
            entry.library = Some(
                device
                    .metal_device()
                    .new_library_with_source(&source, None)
                    .map_err(candle_core::Error::wrap)?,
            );
        }
        let mut name = match kind {
            KernelKind::Serial => name.to_owned(),
            KernelKind::Simd => format!("{name}_simd"),
            KernelKind::Reuse4 => format!("{name}_reuse4"),
            KernelKind::V41Q8Nsg4 => "dinf_dsv41_q8_f32_nsg4".to_owned(),
            KernelKind::V41Q8Nsg8 => "dinf_dsv41_q8_f32_nsg8".to_owned(),
            KernelKind::V41Q8GroupedNsg4 => "dinf_dsv41_q8_f32_grouped_nsg4".to_owned(),
            KernelKind::V41Q8RowsSeq4 | KernelKind::V41Q8RowsSeq4Wide => {
                "dinf_dsv41_q8_f32_rows_seq4".to_owned()
            }
            KernelKind::V41Q5kMv => "dinf_v41_q5k_mv".to_owned(),
            KernelKind::V41Q5kMvBf16 => "dinf_v41_q5k_mv_bf16".to_owned(),
            KernelKind::V41Q5kMvB2 => "dinf_v41_q5k_mv_b2".to_owned(),
            KernelKind::V41Q5kMvB2Bf16 => "dinf_v41_q5k_mv_b2_bf16".to_owned(),
            KernelKind::V41Q5kMvBatch2 => "dinf_v41_q5k_mv_batch2".to_owned(),
            KernelKind::V41Q5kMvBatch2Bf16 => "dinf_v41_q5k_mv_batch2_bf16".to_owned(),
            KernelKind::V41Q5kMvBatch4 => "dinf_v41_q5k_mv_batch4".to_owned(),
            KernelKind::V41Q5kMvBatch4Bf16 => "dinf_v41_q5k_mv_batch4_bf16".to_owned(),
            KernelKind::V41Q5kMvBatch8 => "dinf_v41_q5k_mv_batch8".to_owned(),
            KernelKind::V41Q5kMvBatch8Bf16 => "dinf_v41_q5k_mv_batch8_bf16".to_owned(),
            KernelKind::V41Q5kGroupedMv => "dinf_v41_q5k_grouped_mv".to_owned(),
            KernelKind::V41Q5kGroupedMvBf16 => "dinf_v41_q5k_grouped_mv_bf16".to_owned(),
            KernelKind::V41Q5kGroupedMvBatch2Bf16 => {
                "dinf_v41_q5k_grouped_mv_batch2_bf16".to_owned()
            }
            KernelKind::V41Q5kGroupedMvBatch4Bf16 => {
                "dinf_v41_q5k_grouped_mv_batch4_bf16".to_owned()
            }
            KernelKind::V41Q5kGroupedMvBatch8Bf16 => {
                "dinf_v41_q5k_grouped_mv_batch8_bf16".to_owned()
            }
            KernelKind::V41Q5kPairSwigluBf16 => "dinf_v41_q5k_pair_swiglu_bf16".to_owned(),
            KernelKind::V41Q5kPairSwigluBatch2Bf16 => {
                "dinf_v41_q5k_pair_swiglu_batch2_bf16".to_owned()
            }
            KernelKind::V41Q5kPairSwigluBatch4Bf16 => {
                "dinf_v41_q5k_pair_swiglu_batch4_bf16".to_owned()
            }
            KernelKind::V41Q5kPairSwigluBatch8Bf16 => {
                "dinf_v41_q5k_pair_swiglu_batch8_bf16".to_owned()
            }
            KernelKind::V41Q8PairBf16 => "dinf_v41_q8_pair_bf16".to_owned(),
            KernelKind::V41Q8PairBatch2Bf16 => "dinf_v41_q8_pair_batch2_bf16".to_owned(),
            KernelKind::V41Q8PairBatch4Bf16 => "dinf_v41_q8_pair_batch4_bf16".to_owned(),
            KernelKind::V41Q8PairBatch8Bf16 => "dinf_v41_q8_pair_batch8_bf16".to_owned(),
            KernelKind::V41Q8Mv => "dinf_v41_q8_mv".to_owned(),
            KernelKind::V41Q8MvBf16 => "dinf_v41_q8_mv_bf16".to_owned(),
            KernelKind::V41Q8MvBatch2 => "dinf_v41_q8_mv_batch2".to_owned(),
            KernelKind::V41Q8MvBatch2Bf16 => "dinf_v41_q8_mv_batch2_bf16".to_owned(),
            KernelKind::V41Q8MvBatch4 => "dinf_v41_q8_mv_batch4".to_owned(),
            KernelKind::V41Q8MvBatch4Bf16 => "dinf_v41_q8_mv_batch4_bf16".to_owned(),
            KernelKind::V41Q8MvBatch8 => "dinf_v41_q8_mv_batch8".to_owned(),
            KernelKind::V41Q8MvBatch8Bf16 => "dinf_v41_q8_mv_batch8_bf16".to_owned(),
            KernelKind::V41Q8GroupedMvBf16 => "dinf_v41_q8_grouped_mv_bf16".to_owned(),
            KernelKind::V41Q8GroupedMvBatch2Bf16 => "dinf_v41_q8_grouped_mv_batch2_bf16".to_owned(),
            KernelKind::V41Q8GroupedMvBatch4Bf16 => "dinf_v41_q8_grouped_mv_batch4_bf16".to_owned(),
            KernelKind::V41Q8GroupedMvBatch8Bf16 => "dinf_v41_q8_grouped_mv_batch8_bf16".to_owned(),
            KernelKind::V41Q8PairSwigluBf16 => "dinf_v41_q8_pair_swiglu_bf16".to_owned(),
            KernelKind::V41Q8PairSwigluBatch2Bf16 => {
                "dinf_v41_q8_pair_swiglu_batch2_bf16".to_owned()
            }
            KernelKind::V41Q8PairSwigluBatch4Bf16 => {
                "dinf_v41_q8_pair_swiglu_batch4_bf16".to_owned()
            }
            KernelKind::V41Q8PairSwigluBatch8Bf16 => {
                "dinf_v41_q8_pair_swiglu_batch8_bf16".to_owned()
            }
            KernelKind::V41ExpertsGateUpSwiglu => match dtype {
                DeepSeek4DType::IQ1M => "dinf_v41_experts_gu_swiglu_iq1m".to_owned(),
                DeepSeek4DType::IQ2XXS => "dinf_v41_experts_gu_swiglu_iq2xxs".to_owned(),
                DeepSeek4DType::IQ2XS => "dinf_v41_experts_gu_swiglu_iq2xs".to_owned(),
                DeepSeek4DType::IQ1S => "dinf_v41_experts_gu_swiglu_iq1s".to_owned(),
                DeepSeek4DType::Q2K => "dinf_v41_experts_gu_swiglu_q2k".to_owned(),
                _ => candle_core::bail!("unsupported V4.1 grouped expert dtype {dtype:?}"),
            },
            KernelKind::V41ExpertsDown => match dtype {
                DeepSeek4DType::IQ1M => "dinf_v41_experts_down_iq1m".to_owned(),
                DeepSeek4DType::IQ2XXS => "dinf_v41_experts_down_iq2xxs".to_owned(),
                DeepSeek4DType::IQ2XS => "dinf_v41_experts_down_iq2xs".to_owned(),
                DeepSeek4DType::IQ1S => "dinf_v41_experts_down_iq1s".to_owned(),
                DeepSeek4DType::Q2K => "dinf_v41_experts_down_q2k".to_owned(),
                _ => candle_core::bail!("unsupported V4.1 grouped expert dtype {dtype:?}"),
            },
            KernelKind::V41ReduceDownAddBf16 => "dinf_v41_reduce_down_add_bf16".to_owned(),
            KernelKind::V41ExpertsDownAddBf16 => match dtype {
                DeepSeek4DType::IQ1M => "dinf_v41_experts_down_add_bf16_iq1m".to_owned(),
                DeepSeek4DType::IQ2XXS => "dinf_v41_experts_down_add_bf16_iq2xxs".to_owned(),
                DeepSeek4DType::IQ2XS => "dinf_v41_experts_down_add_bf16_iq2xs".to_owned(),
                DeepSeek4DType::IQ1S => "dinf_v41_experts_down_add_bf16_iq1s".to_owned(),
                DeepSeek4DType::Q2K => "dinf_v41_experts_down_add_bf16_q2k".to_owned(),
                _ => candle_core::bail!("unsupported V4.1 grouped expert dtype {dtype:?}"),
            },
            KernelKind::V41BatchExpertsGateUpSwiglu => match dtype {
                DeepSeek4DType::IQ1M => "dinf_v41_batch_experts_gu_swiglu_iq1m".to_owned(),
                DeepSeek4DType::IQ2XXS => "dinf_v41_batch_experts_gu_swiglu_iq2xxs".to_owned(),
                DeepSeek4DType::IQ2XS => "dinf_v41_batch_experts_gu_swiglu_iq2xs".to_owned(),
                DeepSeek4DType::IQ1S => "dinf_v41_batch_experts_gu_swiglu_iq1s".to_owned(),
                DeepSeek4DType::Q2K => "dinf_v41_batch_experts_gu_swiglu_q2k".to_owned(),
                _ => candle_core::bail!("unsupported V4.1 batch expert dtype {dtype:?}"),
            },
            KernelKind::V41BatchExpertsDown => match dtype {
                DeepSeek4DType::IQ1M => "dinf_v41_batch_experts_down_iq1m".to_owned(),
                DeepSeek4DType::IQ2XXS => "dinf_v41_batch_experts_down_iq2xxs".to_owned(),
                DeepSeek4DType::IQ2XS => "dinf_v41_batch_experts_down_iq2xs".to_owned(),
                DeepSeek4DType::IQ1S => "dinf_v41_batch_experts_down_iq1s".to_owned(),
                DeepSeek4DType::Q2K => "dinf_v41_batch_experts_down_q2k".to_owned(),
                _ => candle_core::bail!("unsupported V4.1 batch expert dtype {dtype:?}"),
            },
            KernelKind::GroupedIq1Simd => "dinf_dsv4_iq1_s_grouped_simd".to_owned(),
            #[cfg(test)]
            KernelKind::GroupedIq1DownSimd => "dinf_dsv4_iq1_s_grouped_down_simd".to_owned(),
        };
        if decode_rows && kind != KernelKind::Reuse4 {
            name.push_str("_rows");
        }
        let function = entry
            .library
            .as_ref()
            .unwrap()
            .get_function(&name, None)
            .map_err(candle_core::Error::wrap)?;
        let pipeline = device
            .metal_device()
            .new_compute_pipeline_state_with_function(&function)
            .map_err(candle_core::Error::wrap)?;
        entry.pipelines.insert(key, pipeline.clone());
        Ok(pipeline)
    }

    struct Dsv4QMatMul {
        dtype: DeepSeek4DType,
        out_dim: usize,
        in_dim: usize,
        kind: KernelKind,
        decode_rows: bool,
        grouped: Option<super::GroupedV41Geometry>,
    }

    struct Geometry {
        in_dim: u32,
        out_dim: u32,
        rows: u32,
        row_bytes: u32,
        weight_bytes: usize,
        input_elements: usize,
        output_elements: usize,
    }

    impl Geometry {
        fn new(
            dtype: DeepSeek4DType,
            out_dim: usize,
            in_dim: usize,
            input_dims: &[usize],
        ) -> Result<Self> {
            if input_dims.len() < 2 || input_dims.last() != Some(&in_dim) {
                candle_core::bail!("V4 input shape does not match weight width");
            }
            let weight_bytes =
                super::weight_byte_len(dtype, out_dim, in_dim).map_err(candle_core::Error::wrap)?;
            let rows = input_dims[..input_dims.len() - 1]
                .iter()
                .try_fold(1usize, |count, dim| count.checked_mul(*dim))
                .ok_or_else(|| candle_core::Error::Msg("V4 input row count overflow".into()))?;
            if rows == 0 {
                candle_core::bail!("V4 packed matmul input rows are empty");
            }
            let input_elements = rows
                .checked_mul(in_dim)
                .ok_or_else(|| candle_core::Error::Msg("V4 input element count overflow".into()))?;
            let output_elements = rows.checked_mul(out_dim).ok_or_else(|| {
                candle_core::Error::Msg("V4 output element count overflow".into())
            })?;
            // The kernel uses uint activation/output indices. Check products,
            // not only dimensions, before converting parameters or allocating.
            let checked_u32 = |v| {
                u32::try_from(v).map_err(|_| {
                    candle_core::Error::Msg("V4 matmul exceeds Metal uint indexing".into())
                })
            };
            checked_u32(input_elements)?;
            checked_u32(output_elements)?;
            Ok(Self {
                in_dim: checked_u32(in_dim)?,
                out_dim: checked_u32(out_dim)?,
                rows: checked_u32(rows)?,
                row_bytes: checked_u32(weight_bytes / out_dim)?,
                weight_bytes,
                input_elements,
                output_elements,
            })
        }
    }

    fn buffer_offset(storage: &MetalStorage, layout: &Layout, elements: usize) -> Result<usize> {
        if !layout.is_contiguous() || layout.shape().elem_count() != elements {
            candle_core::bail!("V4 matmul storage layout does not match its shape");
        }
        let size = storage.dtype().size_in_bytes();
        let offset = layout
            .start_offset()
            .checked_mul(size)
            .ok_or_else(|| candle_core::Error::Msg("V4 matmul buffer offset overflow".into()))?;
        let end = elements
            .checked_mul(size)
            .and_then(|bytes| offset.checked_add(bytes))
            .ok_or_else(|| candle_core::Error::Msg("V4 matmul buffer span overflow".into()))?;
        if end > storage.buffer().length() {
            candle_core::bail!("V4 matmul tensor exceeds its Metal buffer");
        }
        Ok(offset)
    }

    impl CustomOp2 for Dsv4QMatMul {
        fn name(&self) -> &'static str {
            "dinf-deepseek4-fused-qmatmul"
        }

        fn cpu_fwd(
            &self,
            _weights: &CpuStorage,
            _weights_layout: &Layout,
            _input: &CpuStorage,
            _input_layout: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            candle_core::bail!("DeepSeek V4 fused matmul is a Metal op")
        }

        fn metal_fwd(
            &self,
            weights: &MetalStorage,
            weights_layout: &Layout,
            input: &MetalStorage,
            input_layout: &Layout,
        ) -> Result<(MetalStorage, Shape)> {
            if weights.dtype() != DType::U8 {
                candle_core::bail!("V4 weights must be u8 bytes");
            }
            if input.dtype() != DType::F32 {
                candle_core::bail!("V4 input must be f32");
            }
            if !weights_layout.is_contiguous() {
                candle_core::bail!("V4 weights must be contiguous");
            }
            if !input_layout.is_contiguous() {
                candle_core::bail!("V4 input must be contiguous");
            }
            if weights.device().id() != input.device().id() {
                candle_core::bail!("V4 weights and input must share a Metal device");
            }
            let geometry = if let Some(grouped) = &self.grouped {
                Geometry {
                    in_dim: grouped.in_dim,
                    out_dim: grouped.out_dim,
                    rows: grouped.rows_per_group,
                    row_bytes: grouped.row_bytes,
                    weight_bytes: grouped.weight_bytes,
                    input_elements: grouped.input_elements,
                    output_elements: grouped.out_dim as usize,
                }
            } else {
                Geometry::new(self.dtype, self.out_dim, self.in_dim, input_layout.dims())?
            };
            if matches!(
                self.kind,
                KernelKind::V41Q8RowsSeq4 | KernelKind::V41Q8RowsSeq4Wide
            ) && (self.dtype != DeepSeek4DType::Q8_0
                || self.grouped.is_some()
                || self.decode_rows
                || input_layout.dims().len() != 2
                || !(matches!(geometry.in_dim, 2304 | 5120)
                    || matches!(
                        (geometry.in_dim, geometry.out_dim),
                        (1280, 32768) | (8192, 5120)
                    ))
                || (self.kind == KernelKind::V41Q8RowsSeq4 && !(2..=32).contains(&geometry.rows))
                || (self.kind == KernelKind::V41Q8RowsSeq4Wide
                    && !(2..=8192).contains(&geometry.rows))
                || geometry.out_dim > 65_536)
            {
                candle_core::bail!("unsupported V4.1 exact rows_seq4 geometry");
            }
            if self.kind == KernelKind::Reuse4
                && (!matches!(
                    self.dtype,
                    DeepSeek4DType::Q5K
                        | DeepSeek4DType::IQ1M
                        | DeepSeek4DType::IQ2XXS
                        | DeepSeek4DType::IQ2XS
                        | DeepSeek4DType::Q2K
                ) || self.grouped.is_some()
                    || input_layout.dims().len() != 2
                    || geometry.in_dim < 1024
                    || !(2..=128).contains(&geometry.rows))
            {
                candle_core::bail!("unsupported packed reuse4 geometry");
            }
            let weights_offset = buffer_offset(weights, weights_layout, geometry.weight_bytes)?;
            let input_offset = buffer_offset(input, input_layout, geometry.input_elements)?;
            if matches!(
                self.kind,
                KernelKind::V41Q8RowsSeq4
                    | KernelKind::V41Q8RowsSeq4Wide
                    | KernelKind::V41Q5kMv
                    | KernelKind::V41Q5kMvBf16
                    | KernelKind::V41Q5kMvB2
                    | KernelKind::V41Q5kMvB2Bf16
                    | KernelKind::V41Q5kMvBatch2
                    | KernelKind::V41Q5kMvBatch2Bf16
                    | KernelKind::V41Q5kMvBatch4
                    | KernelKind::V41Q5kMvBatch4Bf16
                    | KernelKind::V41Q5kMvBatch8
                    | KernelKind::V41Q5kMvBatch8Bf16
                    | KernelKind::V41Q5kGroupedMv
                    | KernelKind::V41Q5kGroupedMvBf16
                    | KernelKind::V41Q8Mv
                    | KernelKind::V41Q8MvBf16
                    | KernelKind::V41Q8MvBatch2
                    | KernelKind::V41Q8MvBatch2Bf16
                    | KernelKind::V41Q8MvBatch4
                    | KernelKind::V41Q8MvBatch4Bf16
                    | KernelKind::V41Q8MvBatch8
                    | KernelKind::V41Q8MvBatch8Bf16
                    | KernelKind::V41Q8GroupedMvBf16
            ) && weights_offset % 2 != 0
            {
                candle_core::bail!("V4.1 matmul requires 2-byte aligned packed blocks");
            }

            let output_shape = if self.grouped.is_some() {
                Shape::from((1, self.out_dim))
            } else {
                let mut output_dims = input_layout.dims().to_vec();
                *output_dims.last_mut().unwrap() = self.out_dim;
                Shape::from(output_dims)
            };
            let output_elements = geometry.output_elements;
            let device = input.device();
            // New explicit matrix consumers retain fallback outputs too. Their
            // admitted owner cannot inherit an arbitrarily larger pool bucket.
            let output = if super::bounded_prefill_output(device) {
                device.new_private_buffer(
                    output_elements,
                    DType::F32,
                    "dinf-deepseek4-fused-qmatmul",
                )?
            } else {
                device
                    .new_buffer_builder()
                    .with_size_for(output_elements, DType::F32)
                    .with_label("dinf-deepseek4-fused-qmatmul")
                    .build()?
            };
            let pipeline = pipeline(device, self.dtype, self.kind, self.decode_rows)?;
            let (threads, groups_x, groups_y) = match self.kind {
                KernelKind::Serial => {
                    let threads = 256usize.min(pipeline.max_total_threads_per_threadgroup());
                    (threads, output_elements.div_ceil(threads), 1)
                }
                KernelKind::Simd | KernelKind::GroupedIq1Simd => {
                    if pipeline.as_ref().threadExecutionWidth() != 32
                        || pipeline.max_total_threads_per_threadgroup() < 128
                    {
                        candle_core::bail!(
                            "V4 SIMD matmul requires 32-lane SIMD groups and 128-thread groups"
                        );
                    }
                    (128, output_elements.div_ceil(4), 1)
                }
                #[cfg(test)]
                KernelKind::GroupedIq1DownSimd => {
                    candle_core::bail!("grouped IQ1 down requires the checked grouped custom op");
                }
                KernelKind::V41Q5kPairSwigluBf16
                | KernelKind::V41Q5kPairSwigluBatch2Bf16
                | KernelKind::V41Q5kPairSwigluBatch4Bf16
                | KernelKind::V41Q5kPairSwigluBatch8Bf16
                | KernelKind::V41Q5kGroupedMvBatch2Bf16
                | KernelKind::V41Q5kGroupedMvBatch4Bf16
                | KernelKind::V41Q5kGroupedMvBatch8Bf16
                | KernelKind::V41Q8PairBf16
                | KernelKind::V41Q8PairBatch2Bf16
                | KernelKind::V41Q8PairBatch4Bf16
                | KernelKind::V41Q8PairBatch8Bf16
                | KernelKind::V41Q8GroupedMvBatch2Bf16
                | KernelKind::V41Q8GroupedMvBatch4Bf16
                | KernelKind::V41Q8GroupedMvBatch8Bf16
                | KernelKind::V41Q8PairSwigluBf16
                | KernelKind::V41Q8PairSwigluBatch2Bf16
                | KernelKind::V41Q8PairSwigluBatch4Bf16
                | KernelKind::V41Q8PairSwigluBatch8Bf16
                | KernelKind::V41ExpertsGateUpSwiglu
                | KernelKind::V41ExpertsDown
                | KernelKind::V41ExpertsDownAddBf16
                | KernelKind::V41ReduceDownAddBf16
                | KernelKind::V41BatchExpertsGateUpSwiglu
                | KernelKind::V41BatchExpertsDown => {
                    candle_core::bail!("grouped V4.1 expert kernel requires its dedicated op");
                }
                KernelKind::Reuse4 => {
                    if pipeline.as_ref().threadExecutionWidth() != 32
                        || pipeline.max_total_threads_per_threadgroup() < 128
                    {
                        candle_core::bail!(
                            "packed reuse4 requires 32-lane SIMD and 128-thread groups"
                        );
                    }
                    (
                        128,
                        self.out_dim.div_ceil(4) * (geometry.rows as usize).div_ceil(4),
                        1,
                    )
                }
                KernelKind::V41Q8RowsSeq4 | KernelKind::V41Q8RowsSeq4Wide => {
                    if pipeline.as_ref().threadExecutionWidth() != 32
                        || pipeline.max_total_threads_per_threadgroup() < 128
                    {
                        candle_core::bail!("V4.1 rows_seq4 requires 32-lane SIMD groups");
                    }
                    (
                        128,
                        self.out_dim.div_ceil(4) * (geometry.rows as usize).div_ceil(8),
                        1,
                    )
                }
                KernelKind::V41Q5kMv
                | KernelKind::V41Q5kMvBf16
                | KernelKind::V41Q5kMvB2
                | KernelKind::V41Q5kMvB2Bf16 => {
                    if pipeline.as_ref().threadExecutionWidth() != 32
                        || pipeline.max_total_threads_per_threadgroup() < 64
                    {
                        candle_core::bail!("V4.1 Q5_K matvec requires 32-lane SIMD groups");
                    }
                    (64, self.out_dim.div_ceil(4), geometry.rows as usize)
                }
                KernelKind::V41Q5kMvBatch2
                | KernelKind::V41Q5kMvBatch2Bf16
                | KernelKind::V41Q5kMvBatch4
                | KernelKind::V41Q5kMvBatch4Bf16
                | KernelKind::V41Q5kMvBatch8
                | KernelKind::V41Q5kMvBatch8Bf16
                | KernelKind::V41Q8MvBatch2
                | KernelKind::V41Q8MvBatch2Bf16
                | KernelKind::V41Q8MvBatch4
                | KernelKind::V41Q8MvBatch4Bf16 => {
                    if pipeline.as_ref().threadExecutionWidth() != 32
                        || pipeline.max_total_threads_per_threadgroup() < 64
                    {
                        candle_core::bail!("V4.1 batch matvec requires 32-lane SIMD groups");
                    }
                    (64, self.out_dim.div_ceil(2), 1)
                }
                KernelKind::V41Q8MvBatch8 | KernelKind::V41Q8MvBatch8Bf16 => {
                    if pipeline.as_ref().threadExecutionWidth() != 32
                        || pipeline.max_total_threads_per_threadgroup() < 64
                    {
                        candle_core::bail!("V4.1 Q8_0 batch8 matvec requires 32-lane SIMD groups");
                    }
                    (64, self.out_dim.div_ceil(4), 1)
                }
                KernelKind::V41Q8Mv | KernelKind::V41Q8MvBf16 => {
                    if pipeline.as_ref().threadExecutionWidth() != 32
                        || pipeline.max_total_threads_per_threadgroup() < 64
                    {
                        candle_core::bail!("V4.1 Q8_0 matvec requires 32-lane SIMD groups");
                    }
                    let rows_per_tg = if self.out_dim <= 8192 { 4 } else { 8 };
                    (
                        64,
                        self.out_dim.div_ceil(rows_per_tg),
                        geometry.rows as usize,
                    )
                }
                KernelKind::V41Q8GroupedMvBf16 => {
                    if pipeline.as_ref().threadExecutionWidth() != 32
                        || pipeline.max_total_threads_per_threadgroup() < 64
                    {
                        candle_core::bail!("V4.1 Q8_0 grouped matvec requires 32-lane SIMD groups");
                    }
                    (64, self.out_dim.div_ceil(4), 1)
                }
                KernelKind::V41Q5kGroupedMv | KernelKind::V41Q5kGroupedMvBf16 => {
                    if pipeline.as_ref().threadExecutionWidth() != 32
                        || pipeline.max_total_threads_per_threadgroup() < 64
                    {
                        candle_core::bail!("V4.1 Q5_K grouped matvec requires 32-lane SIMD groups");
                    }
                    (64, self.out_dim.div_ceil(4), 1)
                }
                KernelKind::V41Q8Nsg4 | KernelKind::V41Q8Nsg8 | KernelKind::V41Q8GroupedNsg4 => {
                    let nsg = if self.kind == KernelKind::V41Q8Nsg8 {
                        8
                    } else {
                        4
                    };
                    let threads = nsg * 32;
                    if pipeline.as_ref().threadExecutionWidth() != 32
                        || pipeline.max_total_threads_per_threadgroup() < threads
                    {
                        candle_core::bail!("V4.1 Q8 matvec requires 32-lane SIMD groups");
                    }
                    let groups = if self.grouped.is_some() {
                        self.out_dim / 2
                    } else {
                        self.out_dim.div_ceil(2) * geometry.rows as usize
                    };
                    (threads, groups, 1)
                }
            };
            let encoder = device.command_encoder()?;
            let encoder_ref = encoder.as_ref();
            encoder_ref.set_compute_pipeline_state(&pipeline);
            encoder_ref.set_input_buffer(0, Some(weights.buffer()), weights_offset);
            encoder_ref.set_input_buffer(1, Some(input.buffer()), input_offset);
            encoder_ref.set_output_buffer(2, Some(&output), 0);
            encoder_ref.set_bytes(3, &geometry.in_dim);
            encoder_ref.set_bytes(4, &geometry.out_dim);
            encoder_ref.set_bytes(5, &geometry.rows);
            encoder_ref.set_bytes(6, &geometry.row_bytes);
            encoder_ref.dispatch_thread_groups(
                MTLSize {
                    width: groups_x,
                    height: groups_y,
                    depth: 1,
                },
                MTLSize {
                    width: threads,
                    height: 1,
                    depth: 1,
                },
            );
            Ok((
                MetalStorage::new(output, device.clone(), output_elements, DType::F32),
                output_shape,
            ))
        }
    }

    pub(super) fn forward(
        weights: &Tensor,
        input: &Tensor,
        dtype: DeepSeek4DType,
        out_dim: usize,
        in_dim: usize,
        decode_rows: bool,
    ) -> Result<Tensor> {
        // Full-model output, slice, chunk and reuse checks pass on Apple
        // Silicon. Leave other Macs unchanged.
        let enabled = cfg!(target_arch = "aarch64");
        let elements = if decode_rows {
            in_dim
        } else {
            input.elem_count()
        };
        let reuse4 = decode_rows
            && enabled
            && super::PACKED_REUSE4_ENABLED.with(|v| v.get())
            && in_dim >= 1024
            && input.dims().len() == 2
            && (2..=128).contains(&input.dims()[0])
            && matches!(
                dtype,
                DeepSeek4DType::Q5K
                    | DeepSeek4DType::IQ1M
                    | DeepSeek4DType::IQ2XXS
                    | DeepSeek4DType::IQ2XS
                    | DeepSeek4DType::Q2K
            );
        let kind = if reuse4 {
            KernelKind::Reuse4
        } else {
            select_kernel(in_dim, elements, enabled)
        };
        forward_with_mode(weights, input, dtype, out_dim, in_dim, kind, decode_rows)
    }

    fn select_kernel(in_dim: usize, input_elements: usize, enabled: bool) -> KernelKind {
        // Large multi-token matrices regressed in the benchmark. Leave
        // multi-row and narrow projections on the original kernel even when opted in.
        if enabled && in_dim >= 1024 && input_elements == in_dim {
            KernelKind::Simd
        } else {
            KernelKind::Serial
        }
    }

    #[cfg(test)]
    pub(super) fn forward_with_kernel(
        weights: &Tensor,
        input: &Tensor,
        dtype: DeepSeek4DType,
        out_dim: usize,
        in_dim: usize,
        kind: KernelKind,
    ) -> Result<Tensor> {
        forward_with_mode(weights, input, dtype, out_dim, in_dim, kind, false)
    }

    pub(super) fn forward_with_mode(
        weights: &Tensor,
        input: &Tensor,
        dtype: DeepSeek4DType,
        out_dim: usize,
        in_dim: usize,
        kind: KernelKind,
        decode_rows: bool,
    ) -> Result<Tensor> {
        if matches!(
            kind,
            KernelKind::V41Q8RowsSeq4 | KernelKind::V41Q8RowsSeq4Wide
        ) && !input.is_contiguous()
        {
            candle_core::bail!("V4.1 rows_seq4 requires contiguous row-major input");
        }
        weights.apply_op2_no_bwd(
            &input.contiguous()?,
            &Dsv4QMatMul {
                dtype,
                out_dim,
                in_dim,
                kind,
                decode_rows,
                grouped: None,
            },
        )
    }

    // Bounded Arc clones keep the Tensor storage owners alive while apply_op1
    // encodes. These are not a completion lease; the caller supplies that lease.
    struct GroupedIq1 {
        weights: [Option<std::sync::Arc<crate::deepseek4_gguf::RawTensor>>; super::GROUPED_IQ1_MAX],
        geometry: super::GroupedIq1Geometry,
    }

    impl CustomOp1 for GroupedIq1 {
        fn name(&self) -> &'static str {
            "dinf-deepseek4-grouped-iq1"
        }

        fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
            candle_core::bail!("grouped IQ1 requires the Metal backend")
        }

        fn metal_fwd(
            &self,
            input: &MetalStorage,
            layout: &Layout,
        ) -> Result<(MetalStorage, Shape)> {
            let geometry = &self.geometry;
            let device = input.device();
            if input.dtype() != DType::F32
                || layout.dims() != [geometry.input_rows, geometry.in_dim]
            {
                candle_core::bail!("grouped IQ1 input dtype/geometry mismatch");
            }
            let input_offset = super::grouped_iq1_span(
                layout,
                DType::F32,
                geometry
                    .input_rows
                    .checked_mul(geometry.in_dim)
                    .ok_or_else(|| candle_core::Error::Msg("grouped IQ1 input overflow".into()))?,
                input.buffer().length(),
            )
            .map_err(candle_core::Error::wrap)?;
            let guards: [_; super::GROUPED_IQ1_MAX] = std::array::from_fn(|i| {
                self.weights[i]
                    .as_ref()
                    .map(|w| w.bytes().storage_and_layout())
            });
            let mut buffers = [input.buffer(); super::GROUPED_IQ1_MAX];
            let mut offsets = [0; super::GROUPED_IQ1_MAX];
            // Check every actual storage, device and end bound before allocation
            // or encoding. Nonzero contiguous views are bound at their byte offset.
            for i in 0..geometry.count {
                let (storage, layout) = guards[i].as_ref().unwrap();
                let Storage::Metal(storage) = &**storage else {
                    candle_core::bail!("grouped IQ1 requires Metal weight storage");
                };
                if storage.dtype() != DType::U8 || storage.device().id() != device.id() {
                    candle_core::bail!("grouped IQ1 requires U8 weights on the input Metal device");
                }
                offsets[i] = super::grouped_iq1_span(
                    layout,
                    DType::U8,
                    geometry.weight_bytes,
                    storage.buffer().length(),
                )
                .map_err(candle_core::Error::wrap)?;
                buffers[i] = storage.buffer();
            }
            // All twelve shader arguments are bound; unused slots alias slot 0
            // and are unreachable because the checked count bounds the grid.
            for i in geometry.count..super::GROUPED_IQ1_MAX {
                buffers[i] = buffers[0];
                offsets[i] = offsets[0];
            }
            let pipeline = if geometry.input_rows == 1 {
                pipeline(
                    device,
                    DeepSeek4DType::IQ1S,
                    KernelKind::GroupedIq1Simd,
                    false,
                )?
            } else {
                #[cfg(test)]
                {
                    pipeline(
                        device,
                        DeepSeek4DType::IQ1S,
                        KernelKind::GroupedIq1DownSimd,
                        false,
                    )?
                }
                #[cfg(not(test))]
                {
                    candle_core::bail!("grouped IQ1 per-matrix inputs are test-only");
                }
            };
            if pipeline.as_ref().threadExecutionWidth() != 32
                || pipeline.max_total_threads_per_threadgroup() < 128
            {
                candle_core::bail!("grouped IQ1 requires 32-lane SIMD and 128-thread groups");
            }
            let output = device
                .new_buffer_builder()
                .with_size_for(geometry.output_elements, DType::F32)
                .with_label("dinf-deepseek4-grouped-iq1")
                .build()?;
            let metadata = [
                u32::try_from(geometry.in_dim).map_err(candle_core::Error::wrap)?,
                u32::try_from(geometry.out_dim).map_err(candle_core::Error::wrap)?,
                u32::try_from(geometry.weight_bytes / geometry.out_dim)
                    .map_err(candle_core::Error::wrap)?,
                u32::try_from(geometry.count).map_err(candle_core::Error::wrap)?,
            ];
            let encoder = device.command_encoder()?;
            let encoder = encoder.as_ref();
            encoder.set_compute_pipeline_state(&pipeline);
            for i in 0..super::GROUPED_IQ1_MAX {
                encoder.set_input_buffer(i, Some(buffers[i]), offsets[i]);
            }
            encoder.set_input_buffer(12, Some(input.buffer()), input_offset);
            encoder.set_output_buffer(13, Some(&output), 0);
            encoder.set_bytes(14, &metadata);
            encoder.dispatch_thread_groups(
                MTLSize {
                    width: geometry.output_elements / 4,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
            Ok((
                MetalStorage::new(output, device.clone(), geometry.output_elements, DType::F32),
                Shape::from((geometry.count, geometry.out_dim)),
            ))
        }
    }

    pub(super) fn forward_grouped_iq1(
        input: &Tensor,
        matrices: &[&super::DeepSeek4QMatMul],
        geometry: super::GroupedIq1Geometry,
    ) -> Result<Tensor> {
        forward_grouped_iq1_with_mode(
            input,
            matrices,
            geometry,
            super::DeepSeek4QMatMul::iq1_simd_enabled(),
        )
    }

    pub(super) fn forward_grouped_iq1_with_mode(
        input: &Tensor,
        matrices: &[&super::DeepSeek4QMatMul],
        geometry: super::GroupedIq1Geometry,
        enabled: bool,
    ) -> Result<Tensor> {
        if !enabled {
            candle_core::bail!("grouped IQ1 requires SIMD enabled; use separate forward calls");
        }
        input.apply_op1_no_bwd(&GroupedIq1 {
            weights: std::array::from_fn(|i| matrices.get(i).map(|m| m.weights.clone())),
            geometry,
        })
    }

    pub(super) fn forward_grouped_v41(
        weights: &Tensor,
        input: &Tensor,
        geometry: super::GroupedV41Geometry,
    ) -> Result<Tensor> {
        weights.apply_op2_no_bwd(
            input,
            &Dsv4QMatMul {
                dtype: DeepSeek4DType::Q8_0,
                out_dim: geometry.out_dim as usize,
                in_dim: geometry.in_dim as usize,
                kind: KernelKind::V41Q8GroupedNsg4,
                decode_rows: false,
                grouped: Some(geometry),
            },
        )
    }

    pub(super) fn forward_grouped_q8_bf16(
        weights: &Tensor,
        input: &Tensor,
        geometry: super::GroupedV41Geometry,
    ) -> Result<Tensor> {
        weights.apply_op2_no_bwd(
            input,
            &Dsv4QMatMul {
                dtype: DeepSeek4DType::Q8_0,
                out_dim: geometry.out_dim as usize,
                in_dim: geometry.in_dim as usize,
                kind: KernelKind::V41Q8GroupedMvBf16,
                decode_rows: false,
                grouped: Some(geometry),
            },
        )
    }

    pub(super) fn forward_grouped_q5k(
        weights: &Tensor,
        input: &Tensor,
        geometry: super::GroupedV41Geometry,
        round_bf16: bool,
    ) -> Result<Tensor> {
        weights.apply_op2_no_bwd(
            input,
            &Dsv4QMatMul {
                dtype: DeepSeek4DType::Q5K,
                out_dim: geometry.out_dim as usize,
                in_dim: geometry.in_dim as usize,
                kind: if round_bf16 {
                    KernelKind::V41Q5kGroupedMvBf16
                } else {
                    KernelKind::V41Q5kGroupedMv
                },
                decode_rows: false,
                grouped: Some(geometry),
            },
        )
    }

    struct V41PairSwiglu {
        dtype: DeepSeek4DType,
        out_dim: usize,
        in_dim: usize,
    }

    impl CustomOp3 for V41PairSwiglu {
        fn name(&self) -> &'static str {
            "dinf-v41-pair-swiglu-bf16"
        }

        fn cpu_fwd(
            &self,
            _: &CpuStorage,
            _: &Layout,
            _: &CpuStorage,
            _: &Layout,
            _: &CpuStorage,
            _: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            candle_core::bail!("V4.1 paired SwiGLU requires Metal")
        }

        fn metal_fwd(
            &self,
            input: &MetalStorage,
            input_layout: &Layout,
            w_gate: &MetalStorage,
            gate_layout: &Layout,
            w_up: &MetalStorage,
            up_layout: &Layout,
        ) -> Result<(MetalStorage, Shape)> {
            if input.dtype() != DType::F32
                || w_gate.dtype() != DType::U8
                || w_up.dtype() != DType::U8
            {
                candle_core::bail!("V4.1 paired SwiGLU dtype mismatch");
            }
            let device = input.device();
            if w_gate.device().id() != device.id() || w_up.device().id() != device.id() {
                candle_core::bail!("V4.1 paired SwiGLU device mismatch");
            }
            let geometry =
                Geometry::new(self.dtype, self.out_dim, self.in_dim, input_layout.dims())?;
            let rows = geometry.rows as usize;
            if !(1..=8).contains(&rows) {
                candle_core::bail!("V4.1 paired SwiGLU expects 1..=8 input rows");
            }
            let input_offset = buffer_offset(input, input_layout, geometry.input_elements)?;
            let gate_offset = buffer_offset(w_gate, gate_layout, geometry.weight_bytes)?;
            let up_offset = buffer_offset(w_up, up_layout, geometry.weight_bytes)?;
            if gate_offset % 2 != 0 || up_offset % 2 != 0 {
                candle_core::bail!("V4.1 paired SwiGLU requires 2-byte aligned weights");
            }
            let (kind, grid_x) = match (self.dtype, rows) {
                (DeepSeek4DType::Q5K, 1) => {
                    (KernelKind::V41Q5kPairSwigluBf16, self.out_dim.div_ceil(2))
                }
                (DeepSeek4DType::Q5K, 2) => (
                    KernelKind::V41Q5kPairSwigluBatch2Bf16,
                    self.out_dim.div_ceil(2),
                ),
                (DeepSeek4DType::Q5K, 3..=4) => (
                    KernelKind::V41Q5kPairSwigluBatch4Bf16,
                    self.out_dim.div_ceil(2),
                ),
                (DeepSeek4DType::Q5K, _) => (
                    KernelKind::V41Q5kPairSwigluBatch8Bf16,
                    self.out_dim.div_ceil(2),
                ),
                (DeepSeek4DType::Q8_0, 1) => {
                    (KernelKind::V41Q8PairSwigluBf16, self.out_dim.div_ceil(4))
                }
                (DeepSeek4DType::Q8_0, 2) => (
                    KernelKind::V41Q8PairSwigluBatch2Bf16,
                    self.out_dim.div_ceil(2),
                ),
                (DeepSeek4DType::Q8_0, 3..=4) => (
                    KernelKind::V41Q8PairSwigluBatch4Bf16,
                    self.out_dim.div_ceil(2),
                ),
                (DeepSeek4DType::Q8_0, _) => (
                    KernelKind::V41Q8PairSwigluBatch8Bf16,
                    self.out_dim.div_ceil(2),
                ),
                _ => candle_core::bail!("unsupported V4.1 paired SwiGLU dtype {:?}", self.dtype),
            };
            let pipeline = pipeline(device, self.dtype, kind, false)?;
            if pipeline.as_ref().threadExecutionWidth() != 32
                || pipeline.max_total_threads_per_threadgroup() < 64
            {
                candle_core::bail!("V4.1 paired SwiGLU requires 32-lane SIMD groups");
            }
            let output_elements = geometry.output_elements;
            let output = device
                .new_buffer_builder()
                .with_size_for(output_elements, DType::F32)
                .with_label("dinf-v41-pair-swiglu")
                .build()?;
            let geom = [
                geometry.in_dim,
                geometry.out_dim,
                geometry.row_bytes,
                geometry.rows,
            ];
            let bounds = [f32::NEG_INFINITY, 10.0f32, -10.0f32, 10.0f32];
            let encoder = device.command_encoder()?;
            let encoder_ref = encoder.as_ref();
            encoder_ref.set_compute_pipeline_state(&pipeline);
            encoder_ref.set_input_buffer(0, Some(w_gate.buffer()), gate_offset);
            encoder_ref.set_input_buffer(1, Some(w_up.buffer()), up_offset);
            encoder_ref.set_input_buffer(2, Some(input.buffer()), input_offset);
            encoder_ref.set_output_buffer(3, Some(&output), 0);
            encoder_ref.set_bytes(4, &geom);
            encoder_ref.set_bytes(5, &bounds);
            encoder_ref.dispatch_thread_groups(
                MTLSize {
                    width: grid_x,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 64,
                    height: 1,
                    depth: 1,
                },
            );
            Ok((
                MetalStorage::new(output, device.clone(), output_elements, DType::F32),
                Shape::from((rows, self.out_dim)),
            ))
        }
    }

    pub(super) fn forward_v41_pair_swiglu_bf16(
        w_gate: &Tensor,
        w_up: &Tensor,
        input: &Tensor,
        dtype: DeepSeek4DType,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Tensor> {
        input.apply_op3_no_bwd(
            w_gate,
            w_up,
            &V41PairSwiglu {
                dtype,
                out_dim,
                in_dim,
            },
        )
    }

    struct V41Q8PairBf16 {
        out0: usize,
        out1: usize,
        in_dim: usize,
    }

    impl CustomOp3 for V41Q8PairBf16 {
        fn name(&self) -> &'static str {
            "dinf-v41-q8-pair-bf16"
        }

        fn cpu_fwd(
            &self,
            _: &CpuStorage,
            _: &Layout,
            _: &CpuStorage,
            _: &Layout,
            _: &CpuStorage,
            _: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            candle_core::bail!("V4.1 Q8_0 paired matvec requires Metal")
        }

        fn metal_fwd(
            &self,
            input: &MetalStorage,
            input_layout: &Layout,
            w0: &MetalStorage,
            w0_layout: &Layout,
            w1: &MetalStorage,
            w1_layout: &Layout,
        ) -> Result<(MetalStorage, Shape)> {
            if input.dtype() != DType::F32 || w0.dtype() != DType::U8 || w1.dtype() != DType::U8 {
                candle_core::bail!("V4.1 Q8_0 paired matvec dtype mismatch");
            }
            let device = input.device();
            if w0.device().id() != device.id() || w1.device().id() != device.id() {
                candle_core::bail!("V4.1 Q8_0 paired matvec device mismatch");
            }
            let g0 = Geometry::new(
                DeepSeek4DType::Q8_0,
                self.out0,
                self.in_dim,
                input_layout.dims(),
            )?;
            let g1 = Geometry::new(
                DeepSeek4DType::Q8_0,
                self.out1,
                self.in_dim,
                input_layout.dims(),
            )?;
            let out_total = self
                .out0
                .checked_add(self.out1)
                .ok_or_else(|| candle_core::Error::Msg("V4.1 Q8_0 pair output overflow".into()))?;
            let rows = g0.rows as usize;
            let output_elements = rows.checked_mul(out_total).ok_or_else(|| {
                candle_core::Error::Msg("V4.1 Q8_0 pair elements overflow".into())
            })?;
            u32::try_from(output_elements).map_err(|_| {
                candle_core::Error::Msg("V4.1 Q8_0 pair exceeds Metal uint indexing".into())
            })?;
            let input_offset = buffer_offset(input, input_layout, g0.input_elements)?;
            let w0_offset = buffer_offset(w0, w0_layout, g0.weight_bytes)?;
            let w1_offset = buffer_offset(w1, w1_layout, g1.weight_bytes)?;
            if w0_offset % 2 != 0 || w1_offset % 2 != 0 {
                candle_core::bail!("V4.1 Q8_0 paired matvec requires 2-byte aligned weights");
            }
            let use_batch = (2..=8).contains(&rows);
            let kind = match rows {
                2 => KernelKind::V41Q8PairBatch2Bf16,
                3..=4 => KernelKind::V41Q8PairBatch4Bf16,
                5..=8 => KernelKind::V41Q8PairBatch8Bf16,
                _ => KernelKind::V41Q8PairBf16,
            };
            let pipeline = pipeline(device, DeepSeek4DType::Q8_0, kind, false)?;
            if pipeline.as_ref().threadExecutionWidth() != 32
                || pipeline.max_total_threads_per_threadgroup() < 64
            {
                candle_core::bail!("V4.1 Q8_0 paired matvec requires 32-lane SIMD groups");
            }
            let output = if super::bounded_prefill_output(device) {
                device.new_private_buffer(output_elements, DType::F32, "dinf-v41-q8-pair-bf16")?
            } else {
                device
                    .new_buffer_builder()
                    .with_size_for(output_elements, DType::F32)
                    .with_label("dinf-v41-q8-pair-bf16")
                    .build()?
            };
            let (groups0, groups1, grid_y) = if use_batch {
                (self.out0.div_ceil(2), self.out1.div_ceil(2), 1)
            } else {
                (self.out0.div_ceil(4), self.out1.div_ceil(4), rows)
            };
            let meta = [
                g0.in_dim,
                g0.out_dim,
                g1.out_dim,
                g0.row_bytes,
                u32::try_from(groups0).map_err(candle_core::Error::wrap)?,
                g0.rows,
            ];
            let encoder = device.command_encoder()?;
            let encoder_ref = encoder.as_ref();
            encoder_ref.set_compute_pipeline_state(&pipeline);
            encoder_ref.set_input_buffer(0, Some(w0.buffer()), w0_offset);
            encoder_ref.set_input_buffer(1, Some(w1.buffer()), w1_offset);
            encoder_ref.set_input_buffer(2, Some(input.buffer()), input_offset);
            encoder_ref.set_output_buffer(3, Some(&output), 0);
            encoder_ref.set_bytes(4, &meta);
            encoder_ref.dispatch_thread_groups(
                MTLSize {
                    width: groups0 + groups1,
                    height: grid_y,
                    depth: 1,
                },
                MTLSize {
                    width: 64,
                    height: 1,
                    depth: 1,
                },
            );
            Ok((
                MetalStorage::new(output, device.clone(), output_elements, DType::F32),
                Shape::from((rows, out_total)),
            ))
        }
    }

    pub(super) fn forward_v41_q8_pair_bf16(
        w0: &Tensor,
        w1: &Tensor,
        input: &Tensor,
        out0: usize,
        out1: usize,
        in_dim: usize,
    ) -> Result<Tensor> {
        input.apply_op3_no_bwd(w0, w1, &V41Q8PairBf16 { out0, out1, in_dim })
    }

    struct V41GroupedBatchBf16 {
        dtype: DeepSeek4DType,
        out_dim: usize,
        in_dim: usize,
        groups: usize,
        tokens: usize,
    }

    impl CustomOp2 for V41GroupedBatchBf16 {
        fn name(&self) -> &'static str {
            "dinf-v41-grouped-batch-bf16"
        }

        fn cpu_fwd(
            &self,
            _: &CpuStorage,
            _: &Layout,
            _: &CpuStorage,
            _: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            candle_core::bail!("V4.1 grouped batch matvec requires Metal")
        }

        fn metal_fwd(
            &self,
            weights: &MetalStorage,
            weights_layout: &Layout,
            input: &MetalStorage,
            input_layout: &Layout,
        ) -> Result<(MetalStorage, Shape)> {
            if weights.dtype() != DType::U8 || input.dtype() != DType::F32 {
                candle_core::bail!("V4.1 grouped batch dtype mismatch");
            }
            let device = input.device();
            if weights.device().id() != device.id() {
                candle_core::bail!("V4.1 grouped batch device mismatch");
            }
            let weight_bytes = super::weight_byte_len(self.dtype, self.out_dim, self.in_dim)
                .map_err(candle_core::Error::wrap)?;
            let input_elements = self.tokens * self.groups * self.in_dim;
            let output_elements = self.tokens * self.out_dim;
            let weights_offset = buffer_offset(weights, weights_layout, weight_bytes)?;
            let input_offset = buffer_offset(input, input_layout, input_elements)?;
            if weights_offset % 2 != 0 {
                candle_core::bail!("V4.1 grouped batch requires 2-byte aligned weights");
            }
            let kind = match (self.dtype, self.tokens) {
                (DeepSeek4DType::Q5K, 2) => KernelKind::V41Q5kGroupedMvBatch2Bf16,
                (DeepSeek4DType::Q5K, 3..=4) => KernelKind::V41Q5kGroupedMvBatch4Bf16,
                (DeepSeek4DType::Q5K, _) => KernelKind::V41Q5kGroupedMvBatch8Bf16,
                (DeepSeek4DType::Q8_0, 2) => KernelKind::V41Q8GroupedMvBatch2Bf16,
                (DeepSeek4DType::Q8_0, 3..=4) => KernelKind::V41Q8GroupedMvBatch4Bf16,
                (DeepSeek4DType::Q8_0, _) => KernelKind::V41Q8GroupedMvBatch8Bf16,
                _ => candle_core::bail!("unsupported V4.1 grouped batch dtype {:?}", self.dtype),
            };
            let pipeline = pipeline(device, self.dtype, kind, false)?;
            if pipeline.as_ref().threadExecutionWidth() != 32
                || pipeline.max_total_threads_per_threadgroup() < 64
            {
                candle_core::bail!("V4.1 grouped batch requires 32-lane SIMD groups");
            }
            let output = device
                .new_buffer_builder()
                .with_size_for(output_elements, DType::F32)
                .with_label("dinf-v41-grouped-batch")
                .build()?;
            let meta = [
                u32::try_from(self.in_dim).map_err(candle_core::Error::wrap)?,
                u32::try_from(self.out_dim).map_err(candle_core::Error::wrap)?,
                u32::try_from(self.out_dim / self.groups).map_err(candle_core::Error::wrap)?,
                u32::try_from(self.groups).map_err(candle_core::Error::wrap)?,
                u32::try_from(self.tokens).map_err(candle_core::Error::wrap)?,
                u32::try_from(weight_bytes / self.out_dim).map_err(candle_core::Error::wrap)?,
            ];
            let encoder = device.command_encoder()?;
            let encoder_ref = encoder.as_ref();
            encoder_ref.set_compute_pipeline_state(&pipeline);
            encoder_ref.set_input_buffer(0, Some(weights.buffer()), weights_offset);
            encoder_ref.set_input_buffer(1, Some(input.buffer()), input_offset);
            encoder_ref.set_output_buffer(2, Some(&output), 0);
            encoder_ref.set_bytes(3, &meta);
            let width = if matches!(kind, KernelKind::V41Q8GroupedMvBatch8Bf16) {
                self.out_dim.div_ceil(4)
            } else {
                self.out_dim.div_ceil(2)
            };
            encoder_ref.dispatch_thread_groups(
                MTLSize {
                    width,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 64,
                    height: 1,
                    depth: 1,
                },
            );
            Ok((
                MetalStorage::new(output, device.clone(), output_elements, DType::F32),
                Shape::from((self.tokens, self.out_dim)),
            ))
        }
    }

    pub(super) fn forward_v41_grouped_batch_bf16(
        weights: &Tensor,
        input: &Tensor,
        dtype: DeepSeek4DType,
        out_dim: usize,
        in_dim: usize,
        groups: usize,
        tokens: usize,
    ) -> Result<Tensor> {
        weights.apply_op2_no_bwd(
            input,
            &V41GroupedBatchBf16 {
                dtype,
                out_dim,
                in_dim,
                groups,
                tokens,
            },
        )
    }

    struct V41BatchExperts {
        weights: Vec<std::sync::Arc<crate::deepseek4_gguf::RawTensor>>,
        group_meta: Vec<[u32; 2]>,
        token_ids: Vec<u32>,
        dtype: DeepSeek4DType,
        out_dim: usize,
        in_dim: usize,
        weight_bytes: usize,
        total_rows: usize,
        is_down: bool,
    }

    impl CustomOp1 for V41BatchExperts {
        fn name(&self) -> &'static str {
            if self.is_down {
                "dinf-v41-batch-experts-down"
            } else {
                "dinf-v41-batch-experts-gu-swiglu"
            }
        }

        fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
            candle_core::bail!("V4.1 batch experts require Metal")
        }

        fn metal_fwd(
            &self,
            input: &MetalStorage,
            layout: &Layout,
        ) -> Result<(MetalStorage, Shape)> {
            use objc2_metal::MTLBuffer as _;
            let device = input.device();
            if input.dtype() != DType::F32
                || layout.dims().len() != 2
                || layout.dims()[1] != self.in_dim
            {
                candle_core::bail!("V4.1 batch experts input mismatch");
            }
            let input_rows = layout.dims()[0];
            if self.is_down && input_rows != self.total_rows {
                candle_core::bail!("V4.1 batch experts down row mismatch");
            }
            let input_offset = super::grouped_iq1_span(
                layout,
                DType::F32,
                input_rows * self.in_dim,
                input.buffer().length(),
            )
            .map_err(candle_core::Error::wrap)?;

            let guards = self
                .weights
                .iter()
                .map(|w| w.bytes().storage_and_layout())
                .collect::<Vec<_>>();
            let mut addrs = Vec::with_capacity(self.weights.len());
            for (storage, wlayout) in &guards {
                let Storage::Metal(storage) = &**storage else {
                    candle_core::bail!("V4.1 batch experts require Metal weight storage");
                };
                if storage.dtype() != DType::U8 || storage.device().id() != device.id() {
                    candle_core::bail!("V4.1 batch experts weight dtype/device mismatch");
                }
                let offset = super::grouped_iq1_span(
                    wlayout,
                    DType::U8,
                    self.weight_bytes,
                    storage.buffer().length(),
                )
                .map_err(candle_core::Error::wrap)?;
                addrs.push(storage.buffer().as_ref().gpuAddress() + offset as u64);
            }

            let kind = if self.is_down {
                KernelKind::V41BatchExpertsDown
            } else {
                KernelKind::V41BatchExpertsGateUpSwiglu
            };
            let pipeline = pipeline(device, self.dtype, kind, false)?;
            if pipeline.as_ref().threadExecutionWidth() != 32
                || pipeline.max_total_threads_per_threadgroup() < 128
            {
                candle_core::bail!("V4.1 batch experts require 32-lane SIMD and 128-thread groups");
            }
            let output_elements = self.total_rows * self.out_dim;
            let output = device
                .new_buffer_builder()
                .with_size_for(output_elements, DType::F32)
                .with_label(self.name())
                .build()?;
            let num_experts = self.group_meta.len();
            let geom = [
                u32::try_from(self.in_dim).map_err(candle_core::Error::wrap)?,
                u32::try_from(self.out_dim).map_err(candle_core::Error::wrap)?,
                u32::try_from(self.weight_bytes / self.out_dim)
                    .map_err(candle_core::Error::wrap)?,
                u32::try_from(num_experts).map_err(candle_core::Error::wrap)?,
            ];
            let encoder = device.command_encoder()?;
            let encoder_ref = encoder.as_ref();
            encoder_ref.set_compute_pipeline_state(&pipeline);
            encoder_ref.set_bytes_directly(
                0,
                std::mem::size_of_val(addrs.as_slice()),
                addrs.as_ptr() as *const std::ffi::c_void,
            );
            encoder_ref.set_input_buffer(1, Some(input.buffer()), input_offset);
            encoder_ref.set_output_buffer(2, Some(&output), 0);
            encoder_ref.set_bytes_directly(
                3,
                std::mem::size_of_val(self.group_meta.as_slice()),
                self.group_meta.as_ptr() as *const std::ffi::c_void,
            );
            if self.is_down {
                encoder_ref.set_bytes(4, &geom);
                encoder_ref.dispatch_thread_groups(
                    MTLSize {
                        width: self.out_dim.div_ceil(16),
                        height: num_experts,
                        depth: 1,
                    },
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                );
            } else {
                let bounds = [f32::NEG_INFINITY, 10.0f32, -10.0f32, 10.0f32];
                encoder_ref.set_bytes_directly(
                    4,
                    std::mem::size_of_val(self.token_ids.as_slice()),
                    self.token_ids.as_ptr() as *const std::ffi::c_void,
                );
                encoder_ref.set_bytes(5, &geom);
                encoder_ref.set_bytes(6, &bounds);
                encoder_ref.dispatch_thread_groups(
                    MTLSize {
                        width: self.out_dim.div_ceil(8),
                        height: num_experts,
                        depth: 1,
                    },
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                );
            }
            drop(guards);
            Ok((
                MetalStorage::new(output, device.clone(), output_elements, DType::F32),
                Shape::from((self.total_rows, self.out_dim)),
            ))
        }
    }

    pub(super) fn forward_v41_batch_experts_gate_up_swiglu(
        input: &Tensor,
        pairs: &[(&super::DeepSeek4QMatMul, &super::DeepSeek4QMatMul)],
        groups: &[&[u32]],
        dtype: DeepSeek4DType,
        out_dim: usize,
        in_dim: usize,
        total_rows: usize,
    ) -> Result<Tensor> {
        let weight_bytes =
            super::weight_byte_len(dtype, out_dim, in_dim).map_err(candle_core::Error::wrap)?;
        let mut weights = Vec::with_capacity(pairs.len() * 2);
        let mut group_meta = Vec::with_capacity(groups.len());
        let mut token_ids = Vec::with_capacity(total_rows);
        for (&(gate, up), &group) in pairs.iter().zip(groups.iter()) {
            weights.push(gate.weights.clone());
            weights.push(up.weights.clone());
            group_meta.push([token_ids.len() as u32, group.len() as u32]);
            token_ids.extend_from_slice(group);
        }
        input.apply_op1_no_bwd(&V41BatchExperts {
            weights,
            group_meta,
            token_ids,
            dtype,
            out_dim,
            in_dim,
            weight_bytes,
            total_rows,
            is_down: false,
        })
    }

    pub(super) fn forward_v41_batch_experts_down(
        input: &Tensor,
        matrices: &[&super::DeepSeek4QMatMul],
        counts: &[u32],
        dtype: DeepSeek4DType,
        out_dim: usize,
        in_dim: usize,
        total_rows: usize,
    ) -> Result<Tensor> {
        let weight_bytes =
            super::weight_byte_len(dtype, out_dim, in_dim).map_err(candle_core::Error::wrap)?;
        let weights = matrices.iter().map(|m| m.weights.clone()).collect();
        let mut group_meta = Vec::with_capacity(counts.len());
        let mut offset = 0u32;
        for &c in counts {
            group_meta.push([offset, c]);
            offset += c;
        }
        input.apply_op1_no_bwd(&V41BatchExperts {
            weights,
            group_meta,
            token_ids: Vec::new(),
            dtype,
            out_dim,
            in_dim,
            weight_bytes,
            total_rows,
            is_down: true,
        })
    }

    struct V41GroupedExperts {
        weights: [Option<std::sync::Arc<crate::deepseek4_gguf::RawTensor>>; 12],
        dtype: DeepSeek4DType,
        count: usize,
        out_dim: usize,
        in_dim: usize,
        weight_bytes: usize,
        is_down: bool,
    }

    impl CustomOp1 for V41GroupedExperts {
        fn name(&self) -> &'static str {
            if self.is_down {
                "dinf-v41-experts-down"
            } else {
                "dinf-v41-experts-gate-up-swiglu"
            }
        }

        fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
            candle_core::bail!("V4.1 grouped experts require Metal")
        }

        fn metal_fwd(
            &self,
            input: &MetalStorage,
            layout: &Layout,
        ) -> Result<(MetalStorage, Shape)> {
            let device = input.device();
            let input_rows = if self.is_down { self.count } else { 1 };
            let n_weights = if self.is_down {
                self.count
            } else {
                2 * self.count
            };
            let max_slots = if self.is_down { 6 } else { 12 };
            if input.dtype() != DType::F32 || layout.dims() != [input_rows, self.in_dim] {
                candle_core::bail!("V4.1 grouped experts input mismatch");
            }
            let input_offset = super::grouped_iq1_span(
                layout,
                DType::F32,
                input_rows * self.in_dim,
                input.buffer().length(),
            )
            .map_err(candle_core::Error::wrap)?;
            let guards: [_; 12] = std::array::from_fn(|i| {
                self.weights[i]
                    .as_ref()
                    .map(|w| w.bytes().storage_and_layout())
            });
            let mut buffers = [input.buffer(); 12];
            let mut offsets = [0usize; 12];
            for i in 0..n_weights {
                let (storage, wlayout) = guards[i].as_ref().unwrap();
                let Storage::Metal(storage) = &**storage else {
                    candle_core::bail!("V4.1 grouped experts require Metal weight storage");
                };
                if storage.dtype() != DType::U8 || storage.device().id() != device.id() {
                    candle_core::bail!("V4.1 grouped experts weight dtype/device mismatch");
                }
                offsets[i] = super::grouped_iq1_span(
                    wlayout,
                    DType::U8,
                    self.weight_bytes,
                    storage.buffer().length(),
                )
                .map_err(candle_core::Error::wrap)?;
                buffers[i] = storage.buffer();
            }
            for i in n_weights..max_slots {
                buffers[i] = buffers[0];
                offsets[i] = offsets[0];
            }
            let kind = if self.is_down {
                KernelKind::V41ExpertsDown
            } else {
                KernelKind::V41ExpertsGateUpSwiglu
            };
            let pipeline = pipeline(device, self.dtype, kind, false)?;
            let threads = 128;
            if pipeline.as_ref().threadExecutionWidth() != 32
                || pipeline.max_total_threads_per_threadgroup() < threads
            {
                candle_core::bail!(
                    "V4.1 grouped experts require 32-lane SIMD and {threads}-thread groups"
                );
            }
            let output_elements = self.count * self.out_dim;
            let output = device
                .new_buffer_builder()
                .with_size_for(output_elements, DType::F32)
                .with_label(self.name())
                .build()?;
            let geom = [
                u32::try_from(self.in_dim).map_err(candle_core::Error::wrap)?,
                u32::try_from(self.out_dim).map_err(candle_core::Error::wrap)?,
                u32::try_from(self.weight_bytes / self.out_dim)
                    .map_err(candle_core::Error::wrap)?,
                u32::try_from(self.count).map_err(candle_core::Error::wrap)?,
            ];
            let encoder = device.command_encoder()?;
            let encoder_ref = encoder.as_ref();
            encoder_ref.set_compute_pipeline_state(&pipeline);
            for i in 0..max_slots {
                encoder_ref.set_input_buffer(i, Some(buffers[i]), offsets[i]);
            }
            if self.is_down {
                encoder_ref.set_input_buffer(6, Some(input.buffer()), input_offset);
                encoder_ref.set_output_buffer(7, Some(&output), 0);
                encoder_ref.set_bytes(8, &geom);
                let rows_per_tg = 16;
                encoder_ref.dispatch_thread_groups(
                    MTLSize {
                        width: self.out_dim.div_ceil(rows_per_tg),
                        height: self.count,
                        depth: 1,
                    },
                    MTLSize {
                        width: threads,
                        height: 1,
                        depth: 1,
                    },
                );
            } else {
                let bounds = [f32::NEG_INFINITY, 10.0f32, -10.0f32, 10.0f32];
                encoder_ref.set_input_buffer(12, Some(input.buffer()), input_offset);
                encoder_ref.set_output_buffer(13, Some(&output), 0);
                encoder_ref.set_bytes(14, &geom);
                encoder_ref.set_bytes(15, &bounds);
                let rows_per_tg = if self.dtype == DeepSeek4DType::Q2K {
                    4
                } else {
                    8
                };
                encoder_ref.dispatch_thread_groups(
                    MTLSize {
                        width: self.out_dim.div_ceil(rows_per_tg),
                        height: self.count,
                        depth: 1,
                    },
                    MTLSize {
                        width: threads,
                        height: 1,
                        depth: 1,
                    },
                );
            }
            Ok((
                MetalStorage::new(output, device.clone(), output_elements, DType::F32),
                Shape::from((self.count, self.out_dim)),
            ))
        }
    }

    pub(super) fn forward_v41_experts_gate_up_swiglu(
        input: &Tensor,
        matrices: &[&super::DeepSeek4QMatMul],
        dtype: DeepSeek4DType,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Tensor> {
        let weight_bytes =
            super::weight_byte_len(dtype, out_dim, in_dim).map_err(candle_core::Error::wrap)?;
        input.apply_op1_no_bwd(&V41GroupedExperts {
            weights: std::array::from_fn(|i| matrices.get(i).map(|m| m.weights.clone())),
            dtype,
            count: matrices.len() / 2,
            out_dim,
            in_dim,
            weight_bytes,
            is_down: false,
        })
    }

    pub(super) fn forward_v41_experts_down(
        input: &Tensor,
        matrices: &[&super::DeepSeek4QMatMul],
        dtype: DeepSeek4DType,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Tensor> {
        let weight_bytes =
            super::weight_byte_len(dtype, out_dim, in_dim).map_err(candle_core::Error::wrap)?;
        input.apply_op1_no_bwd(&V41GroupedExperts {
            weights: std::array::from_fn(|i| matrices.get(i).map(|m| m.weights.clone())),
            dtype,
            count: matrices.len(),
            out_dim,
            in_dim,
            weight_bytes,
            is_down: true,
        })
    }

    struct V41GroupedExpertsDownAddBf16 {
        weights: [Option<std::sync::Arc<crate::deepseek4_gguf::RawTensor>>; 6],
        route_weights: [f32; 8],
        dtype: DeepSeek4DType,
        count: usize,
        out_dim: usize,
        in_dim: usize,
        weight_bytes: usize,
    }

    impl CustomOp2 for V41GroupedExpertsDownAddBf16 {
        fn name(&self) -> &'static str {
            "dinf-v41-experts-down-add-bf16"
        }

        fn cpu_fwd(
            &self,
            _: &CpuStorage,
            _: &Layout,
            _: &CpuStorage,
            _: &Layout,
        ) -> Result<(CpuStorage, Shape)> {
            candle_core::bail!("V4.1 grouped experts down+add requires Metal")
        }

        fn metal_fwd(
            &self,
            input: &MetalStorage,
            input_layout: &Layout,
            shared: &MetalStorage,
            shared_layout: &Layout,
        ) -> Result<(MetalStorage, Shape)> {
            let device = input.device();
            if input.dtype() != DType::F32
                || shared.dtype() != DType::F32
                || shared.device().id() != device.id()
                || input_layout.dims() != [self.count, self.in_dim]
                || shared_layout.shape().elem_count() != self.out_dim
            {
                candle_core::bail!("V4.1 grouped experts down+add input mismatch");
            }
            let input_offset = super::grouped_iq1_span(
                input_layout,
                DType::F32,
                self.count * self.in_dim,
                input.buffer().length(),
            )
            .map_err(candle_core::Error::wrap)?;
            let shared_offset = super::grouped_iq1_span(
                shared_layout,
                DType::F32,
                self.out_dim,
                shared.buffer().length(),
            )
            .map_err(candle_core::Error::wrap)?;
            let guards: [_; 6] = std::array::from_fn(|i| {
                self.weights[i]
                    .as_ref()
                    .map(|w| w.bytes().storage_and_layout())
            });
            let mut buffers = [input.buffer(); 6];
            let mut offsets = [0usize; 6];
            for i in 0..self.count {
                let (storage, wlayout) = guards[i].as_ref().unwrap();
                let Storage::Metal(storage) = &**storage else {
                    candle_core::bail!("V4.1 grouped experts require Metal weight storage");
                };
                if storage.dtype() != DType::U8 || storage.device().id() != device.id() {
                    candle_core::bail!("V4.1 grouped experts weight dtype/device mismatch");
                }
                offsets[i] = super::grouped_iq1_span(
                    wlayout,
                    DType::U8,
                    self.weight_bytes,
                    storage.buffer().length(),
                )
                .map_err(candle_core::Error::wrap)?;
                buffers[i] = storage.buffer();
            }
            for i in self.count..6 {
                buffers[i] = buffers[0];
                offsets[i] = offsets[0];
            }
            let output = device
                .new_buffer_builder()
                .with_size_for(self.out_dim, DType::F32)
                .with_label(self.name())
                .build()?;
            let geom = [
                u32::try_from(self.in_dim).map_err(candle_core::Error::wrap)?,
                u32::try_from(self.out_dim).map_err(candle_core::Error::wrap)?,
                u32::try_from(self.weight_bytes / self.out_dim)
                    .map_err(candle_core::Error::wrap)?,
                u32::try_from(self.count).map_err(candle_core::Error::wrap)?,
            ];
            let rw0 = [
                self.route_weights[0],
                self.route_weights[1],
                self.route_weights[2],
                self.route_weights[3],
            ];
            let rw1 = [
                self.route_weights[4],
                self.route_weights[5],
                self.route_weights[6],
                self.route_weights[7],
            ];
            if self.dtype == DeepSeek4DType::Q2K {
                // 2D 8-lane Q2_K down + fast vectorized float2 reduce/add/bf16 in one encoder.
                let pipe_down = pipeline(device, self.dtype, KernelKind::V41ExpertsDown, false)?;
                let pipe_red =
                    pipeline(device, self.dtype, KernelKind::V41ReduceDownAddBf16, false)?;
                if pipe_down.as_ref().threadExecutionWidth() != 32
                    || pipe_down.max_total_threads_per_threadgroup() < 128
                    || pipe_red.as_ref().threadExecutionWidth() != 32
                {
                    candle_core::bail!(
                        "V4.1 Q2_K 2D experts down+reduce requires 32-lane SIMD and 128-thread groups"
                    );
                }
                let scratch = device
                    .new_buffer_builder()
                    .with_size_for(self.count * self.out_dim, DType::F32)
                    .with_label("dinf-v41-q2k-down-scratch")
                    .build()?;
                let red_geom = [geom[1], geom[3]];
                let red_elems = if self.out_dim.is_multiple_of(2) {
                    self.out_dim / 2
                } else {
                    self.out_dim
                };
                let encoder = device.command_encoder()?;
                let encoder_ref = encoder.as_ref();
                encoder_ref.set_compute_pipeline_state(&pipe_down);
                for i in 0..6 {
                    encoder_ref.set_input_buffer(i, Some(buffers[i]), offsets[i]);
                }
                encoder_ref.set_input_buffer(6, Some(input.buffer()), input_offset);
                encoder_ref.set_output_buffer(7, Some(&scratch), 0);
                encoder_ref.set_bytes(8, &geom);
                encoder_ref.dispatch_thread_groups(
                    MTLSize {
                        width: self.out_dim.div_ceil(16),
                        height: self.count,
                        depth: 1,
                    },
                    MTLSize {
                        width: 128,
                        height: 1,
                        depth: 1,
                    },
                );
                encoder_ref.set_compute_pipeline_state(&pipe_red);
                encoder_ref.set_input_buffer(0, Some(&scratch), 0);
                encoder_ref.set_input_buffer(1, Some(shared.buffer()), shared_offset);
                encoder_ref.set_output_buffer(2, Some(&output), 0);
                encoder_ref.set_bytes(3, &red_geom);
                encoder_ref.set_bytes(4, &rw0);
                encoder_ref.set_bytes(5, &rw1);
                encoder_ref.dispatch_thread_groups(
                    MTLSize {
                        width: red_elems.div_ceil(32),
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 32,
                        height: 1,
                        depth: 1,
                    },
                );
                drop(scratch);
                drop(guards);
                return Ok((
                    MetalStorage::new(output, device.clone(), self.out_dim, DType::F32),
                    Shape::from(self.out_dim),
                ));
            }
            let pipeline = pipeline(device, self.dtype, KernelKind::V41ExpertsDownAddBf16, false)?;
            if pipeline.as_ref().threadExecutionWidth() != 32
                || pipeline.max_total_threads_per_threadgroup() < 128
            {
                candle_core::bail!(
                    "V4.1 grouped experts down+add require 32-lane SIMD and 128-thread groups"
                );
            }
            let encoder = device.command_encoder()?;
            let encoder_ref = encoder.as_ref();
            encoder_ref.set_compute_pipeline_state(&pipeline);
            for i in 0..6 {
                encoder_ref.set_input_buffer(i, Some(buffers[i]), offsets[i]);
            }
            encoder_ref.set_input_buffer(6, Some(input.buffer()), input_offset);
            encoder_ref.set_input_buffer(7, Some(shared.buffer()), shared_offset);
            encoder_ref.set_output_buffer(8, Some(&output), 0);
            encoder_ref.set_bytes(9, &geom);
            encoder_ref.set_bytes(10, &rw0);
            encoder_ref.set_bytes(11, &rw1);
            encoder_ref.dispatch_thread_groups(
                MTLSize {
                    width: self.out_dim.div_ceil(8),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            );
            drop(guards);
            Ok((
                MetalStorage::new(output, device.clone(), self.out_dim, DType::F32),
                Shape::from(self.out_dim),
            ))
        }
    }

    pub(super) fn forward_v41_experts_down_add_bf16(
        input: &Tensor,
        shared: &Tensor,
        matrices: &[&super::DeepSeek4QMatMul],
        route_weights: &[f32],
        dtype: DeepSeek4DType,
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Tensor> {
        let weight_bytes =
            super::weight_byte_len(dtype, out_dim, in_dim).map_err(candle_core::Error::wrap)?;
        let mut rw = [0.0f32; 8];
        for (i, &w) in route_weights.iter().enumerate() {
            rw[i] = w;
        }
        input.apply_op2_no_bwd(
            shared,
            &V41GroupedExpertsDownAddBf16 {
                weights: std::array::from_fn(|i| matrices.get(i).map(|m| m.weights.clone())),
                route_weights: rw,
                dtype,
                count: matrices.len(),
                out_dim,
                in_dim,
                weight_bytes,
            },
        )
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn simd_policy_keeps_prefill_narrow_and_disabled_paths_serial() {
            assert_eq!(select_kernel(4096, 4096, false), KernelKind::Serial);
            assert_eq!(select_kernel(512, 512, true), KernelKind::Serial);
            assert_eq!(select_kernel(1024, 1024, true), KernelKind::Simd);
            assert_eq!(select_kernel(4096, 4096, true), KernelKind::Simd);
            assert_eq!(select_kernel(4096, 8192, true), KernelKind::Serial);
        }

        #[test]
        fn quant_formats_and_variants_share_the_device_library() -> Result<()> {
            let Some(device) = crate::test_metal_device() else {
                return Ok(());
            };
            let device = device.as_metal_device()?;
            let first = pipeline(device, DeepSeek4DType::Q6K, KernelKind::Serial, false)?;
            pipeline(device, DeepSeek4DType::Q6K, KernelKind::Simd, false)?;
            pipeline(device, DeepSeek4DType::Q8_0, KernelKind::Simd, true)?;
            let again = pipeline(device, DeepSeek4DType::Q6K, KernelKind::Serial, false)?;
            assert!(std::ptr::eq(first.as_ref(), again.as_ref()));
            let cache = PIPELINES.get().unwrap().lock().unwrap();
            let entry = &cache[&device.id()];
            assert!(entry.library.is_some());
            assert_eq!(entry.pipelines.len(), 3);
            Ok(())
        }

        #[test]
        fn rejects_overflow_and_partial_blocks_before_gpu_allocation() {
            for (out, width, dims) in [
                (2, 16, vec![1, 16]),
                (2, 32, vec![0, 32]),
                (2, 32, vec![usize::MAX, 2, 32]),
                (2, 32, vec![u32::MAX as usize, 32]),
                (u32::MAX as usize, 32, vec![2, 32]),
                (usize::MAX, 32, vec![1, 32]),
            ] {
                assert!(Geometry::new(DeepSeek4DType::Q8_0, out, width, &dims).is_err());
            }
            let geometry = Geometry::new(DeepSeek4DType::IQ3XXS, 5, 768, &[2, 3, 768]).unwrap();
            assert_eq!(
                (geometry.rows, geometry.row_bytes, geometry.output_elements),
                (6, 294, 30)
            );
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::deepseek4_gguf::RawTensor;
    use candle_core::{DType, Tensor};

    #[test]
    fn bounded_dense_mlx_offsets_spans_and_scope() -> Result<()> {
        use candle_core::{MetalStorage, Shape, Storage};
        let device = candle_core::Device::new_metal(0)?;
        let metal = device.as_metal_device()?;
        for m in [1, 3, 14, 28] {
            let (n, k) = (17, 32);
            let x = (0..(m + 2) * k)
                .map(|i| ((i * 13 % 101) as f32 - 50.0) / 32.0)
                .collect::<Vec<_>>();
            let w = (0..(n + 1) * k)
                .map(|i| ((i * 7 % 97) as f32 - 48.0) / 16.0)
                .collect::<Vec<_>>();
            let x = Tensor::from_vec(x, (m + 2, k), &device)?.narrow(0, 1, m)?;
            let w = Tensor::from_vec(w, (n + 1, k), &device)?.narrow(0, 1, n)?;
            let expected = x.matmul(&w.t()?)?.flatten_all()?.to_vec1::<f32>()?;
            let output = dense_prefill_bounded(&x, &w, k, n)?;
            let actual = output.flatten_all()?.to_vec1::<f32>()?;
            assert_eq!(
                actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "same MLX GEMM, m={m}"
            );
            let (storage, _) = output.storage_and_layout();
            let Storage::Metal(storage) = &*storage else {
                panic!("Metal output required");
            };
            assert!(
                storage.buffer().length() >= m * n * 4
                    && storage.buffer().length() <= (m * n * 4).next_power_of_two()
            );
        }
        let weight = Tensor::ones((17, 32), DType::F32, &device)?;
        let forged = |m: usize, k: usize| -> Result<Tensor> {
            let buffer = metal.new_private_buffer(1, DType::F32, "bounded-dense-invalid-span")?;
            Ok(Tensor::from((
                Storage::Metal(MetalStorage::new(buffer, metal.clone(), 1, DType::F32)),
                Shape::from((m, k)),
            )))
        };
        assert!(
            dense_prefill_bounded(&forged(2, 32)?, &weight, 32, 17)
                .unwrap_err()
                .to_string()
                .contains("span outside buffer")
        );
        let input = Tensor::ones((2, 32), DType::F32, &device)?;
        let short_weight = forged(17, 32)?;
        assert!(
            dense_prefill_bounded(&input, &short_weight, 32, 17)
                .unwrap_err()
                .to_string()
                .contains("span outside buffer")
        );
        for m in [0, i32::MAX as usize + 1] {
            assert!(
                dense_prefill_bounded(&forged(m, 32)?, &weight, 32, 17)
                    .unwrap_err()
                    .to_string()
                    .contains("MLX i32")
            );
        }
        with_q8_prefill_matrix_enabled(false, || -> Result<()> {
            let _ordinary = BoundedPrefillScope::enter(&device, false)?;
            assert!(!bounded_prefill_output(metal));
            {
                let _tile = BoundedPrefillScope::enter(&device, true)?;
                assert!(bounded_prefill_output(metal));
                {
                    let _nested = BoundedPrefillScope::enter(&device, false)?;
                    assert!(!bounded_prefill_output(metal));
                }
                assert!(bounded_prefill_output(metal));
            }
            assert!(!bounded_prefill_output(metal));
            let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _tile = BoundedPrefillScope::enter(&device, true).unwrap();
                panic!("exercise bounded allocation unwind");
            }));
            assert!(unwind.is_err());
            assert!(!bounded_prefill_output(metal));
            Ok(())
        })?;
        device.synchronize()?;
        Ok(())
    }

    #[test]
    fn v41_grouped_experts_match_separate_forwards() -> Result<()> {
        use candle_core::Device;
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        let make_packed = |dtype: DeepSeek4DType,
                           out_dim: usize,
                           in_dim: usize,
                           seed: u64|
         -> Result<DeepSeek4QMatMul> {
            let row_bytes = dtype.byte_len(in_dim)?;
            let mut bytes = vec![0u8; out_dim * row_bytes];
            let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(1);
            let mut next = || -> u8 {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 32) as u8
            };
            let bsize = dtype.byte_len(256)?;
            for block in bytes.chunks_exact_mut(bsize) {
                for b in block.iter_mut() {
                    *b = next();
                }
                // Keep FP16 scales finite and moderate (exponent 10..15).
                match dtype {
                    DeepSeek4DType::IQ1M => {
                        let d_bits = half::f16::from_f32(0.01).to_bits();
                        for s in 0..4 {
                            let off = 48 + 2 * s;
                            let orig = u16::from_le_bytes([block[off], block[off + 1]]) & 0x0fff;
                            let nibble = (d_bits >> (4 * s)) & 0x000f;
                            let val = orig | (nibble << 12);
                            block[off..off + 2].copy_from_slice(&val.to_le_bytes());
                        }
                    }
                    DeepSeek4DType::IQ1S | DeepSeek4DType::IQ2XXS | DeepSeek4DType::IQ2XS => {
                        let d_bits = half::f16::from_f32(0.01).to_bits();
                        block[0..2].copy_from_slice(&d_bits.to_le_bytes());
                    }
                    DeepSeek4DType::Q2K => {
                        let d_bits = half::f16::from_f32(0.01).to_bits();
                        let dmin_bits = half::f16::from_f32(0.005).to_bits();
                        block[80..82].copy_from_slice(&d_bits.to_le_bytes());
                        block[82..84].copy_from_slice(&dmin_bits.to_le_bytes());
                    }
                    _ => unreachable!(),
                }
            }
            let len = bytes.len();
            DeepSeek4QMatMul::new(Arc::new(RawTensor::new(
                vec![out_dim, in_dim],
                dtype,
                Tensor::from_vec(bytes, len, &device)?,
            )?))
        };
        for (idx, dtype) in [
            DeepSeek4DType::IQ1M,
            DeepSeek4DType::IQ1S,
            DeepSeek4DType::IQ2XXS,
            DeepSeek4DType::IQ2XS,
            DeepSeek4DType::Q2K,
        ]
        .into_iter()
        .enumerate()
        {
            let (in_dim, mid_dim, out_dim) = (512usize, 19usize, 23usize);
            let mut gates = Vec::new();
            let mut ups = Vec::new();
            let mut downs = Vec::new();
            for s in 0..6u64 {
                let base = (idx as u64 + 1) * 100 + s * 10;
                gates.push(make_packed(dtype, mid_dim, in_dim, base + 1)?);
                ups.push(make_packed(dtype, mid_dim, in_dim, base + 2)?);
                downs.push(make_packed(dtype, out_dim, 256, base + 3)?);
            }
            let x = Tensor::from_vec(
                (0..in_dim)
                    .map(|i| (((i * 19 + idx * 7) % 61) as f32 - 30.0) / 31.0)
                    .collect::<Vec<_>>(),
                (1, in_dim),
                &device,
            )?;
            let gu_refs: [&DeepSeek4QMatMul; 12] = std::array::from_fn(|i| {
                if i % 2 == 0 {
                    &gates[i / 2]
                } else {
                    &ups[i / 2]
                }
            });
            let grouped_mid = DeepSeek4QMatMul::forward_v41_experts_gate_up_swiglu(&x, &gu_refs)?
                .expect("grouped gate_up available")
                .to_vec2::<f32>()?;
            for s in 0..6 {
                let g = gates[s].forward(&x)?.to_vec2::<f32>()?;
                let u = ups[s].forward(&x)?.to_vec2::<f32>()?;
                for o in 0..mid_dim {
                    let gc = g[0][o].clamp(f32::NEG_INFINITY, 10.0);
                    let uc = u[0][o].clamp(-10.0, 10.0);
                    let exp = (gc / (1.0 + (-gc).exp())) * uc;
                    let err = (grouped_mid[s][o] - exp).abs();
                    anyhow::ensure!(
                        err <= 2e-2 * (1.0 + exp.abs()),
                        "{dtype:?} gate_up slot={s} o={o}: actual={} expected={exp} err={err}",
                        grouped_mid[s][o]
                    );
                }
            }
            let down_x = Tensor::from_vec(
                (0..6 * 256)
                    .map(|i| (((i * 23 + idx * 11) % 73) as f32 - 36.0) / 37.0)
                    .collect::<Vec<_>>(),
                (6, 256),
                &device,
            )?;
            let d_refs: [&DeepSeek4QMatMul; 6] = std::array::from_fn(|i| &downs[i]);
            let grouped_down = DeepSeek4QMatMul::forward_v41_experts_down(&down_x, &d_refs)?
                .expect("grouped down available")
                .to_vec2::<f32>()?;
            for s in 0..6 {
                let exp = downs[s]
                    .forward(&down_x.narrow(0, s, 1)?.contiguous()?)?
                    .to_vec2::<f32>()?;
                for o in 0..out_dim {
                    let err = (grouped_down[s][o] - exp[0][o]).abs();
                    anyhow::ensure!(
                        err <= 2e-2 * (1.0 + exp[0][o].abs()),
                        "{dtype:?} down slot={s} o={o}: actual={} expected={} err={err}",
                        grouped_down[s][o],
                        exp[0][o]
                    );
                }
            }
            let shared_host = (0..out_dim)
                .map(|o| ((o as f32) * 0.13 - 1.1).sin())
                .collect::<Vec<_>>();
            let shared = Tensor::from_vec(shared_host.clone(), (1, out_dim), &device)?;
            let weights = [0.28f32, 0.22, 0.17, 0.14, 0.11, 0.08];
            let fused_out = DeepSeek4QMatMul::forward_v41_experts_down_add_bf16(
                &down_x, &d_refs, &weights, &shared,
            )?
            .expect("fused down_add_bf16 available")
            .to_vec1::<f32>()?;
            for (o, &sh) in shared_host.iter().enumerate() {
                let mut acc = 0.0f32;
                for s in 0..6 {
                    acc += grouped_down[s][o] * weights[s];
                }
                let exp = half::bf16::from_f32(acc + sh).to_f32();
                let err = (fused_out[o] - exp).abs();
                anyhow::ensure!(
                    err <= exp.abs() * (1.0 / 64.0) + 1e-3,
                    "{dtype:?} down_add_bf16 o={o}: actual={} expected={exp} err={err}",
                    fused_out[o]
                );
            }
            let _ = Device::Cpu;
        }
        device.synchronize()?;
        Ok(())
    }

    #[test]
    fn v41_q5k_decode_kernels_match_f32_dequant_reference() -> Result<()> {
        use crate::architectures::deepseek41::math;
        use candle_core::Device;
        use candle_core::quantized::{GgmlDType, QTensor};
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        for (rows, out_dim, in_dim) in [(1usize, 17usize, 1280usize), (3, 19, 5120)] {
            let source = Tensor::from_vec(
                (0..out_dim * in_dim)
                    .map(|i| (((i * 17 + 5) % 97) as f32 - 48.0) / 32.0)
                    .collect::<Vec<_>>(),
                (out_dim, in_dim),
                &Device::Cpu,
            )?;
            let q = QTensor::quantize(&source, GgmlDType::Q5K)?;
            let deq = q.dequantize(&Device::Cpu)?.to_vec2::<f32>()?;
            let raw = Arc::new(RawTensor::new(
                vec![out_dim, in_dim],
                DeepSeek4DType::Q5K,
                Tensor::from_vec(q.data()?.to_vec(), q.data()?.len(), &device)?,
            )?);
            let mat = DeepSeek4QMatMul::new_v41_on_device(raw, &device)?;
            let host_x = (0..rows * in_dim)
                .map(|i| (((i * 13 + 3) % 71) as f32 - 35.0) / 29.0)
                .collect::<Vec<_>>();
            let x = Tensor::from_vec(host_x.clone(), (rows, in_dim), &device)?;
            let y_f32 = mat.forward_v41_decode(&x, false)?.to_vec2::<f32>()?;
            let y_bf16 = mat.forward_v41_decode(&x, true)?.to_vec2::<f32>()?;
            for r in 0..rows {
                for o in 0..out_dim {
                    let expected: f64 = deq[o]
                        .iter()
                        .zip(&host_x[r * in_dim..(r + 1) * in_dim])
                        .map(|(&w, &v)| f64::from(w) * f64::from(v))
                        .sum();
                    let err = (f64::from(y_f32[r][o]) - expected).abs();
                    anyhow::ensure!(
                        err < 1e-3,
                        "q5k_mv rows={rows} in={in_dim} ({r},{o}): actual={} expected={expected} err={err}",
                        y_f32[r][o]
                    );
                    let exp_bf16 = math::bf16_scalar(y_f32[r][o]);
                    anyhow::ensure!(
                        y_bf16[r][o].to_bits() == exp_bf16.to_bits(),
                        "q5k_mv_bf16 mismatch at ({r},{o}): {} vs {exp_bf16}",
                        y_bf16[r][o]
                    );
                }
            }
        }
        // Grouped Q5_K (8 groups x 4 rows, in_dim = 4096)
        {
            let (groups, rpg, in_dim) = (8usize, 4usize, 4096usize);
            let out_dim = groups * rpg;
            let source = Tensor::from_vec(
                (0..out_dim * in_dim)
                    .map(|i| (((i * 11 + 7) % 83) as f32 - 41.0) / 31.0)
                    .collect::<Vec<_>>(),
                (out_dim, in_dim),
                &Device::Cpu,
            )?;
            let q = QTensor::quantize(&source, GgmlDType::Q5K)?;
            let deq = q.dequantize(&Device::Cpu)?.to_vec2::<f32>()?;
            let raw = Arc::new(RawTensor::new(
                vec![out_dim, in_dim],
                DeepSeek4DType::Q5K,
                Tensor::from_vec(q.data()?.to_vec(), q.data()?.len(), &device)?,
            )?);
            let mat = DeepSeek4QMatMul::new_v41_on_device(raw, &device)?;
            let host_x = (0..groups * in_dim)
                .map(|i| (((i * 7 + 1) % 53) as f32 - 26.0) / 23.0)
                .collect::<Vec<_>>();
            let x = Tensor::from_vec(host_x.clone(), (groups, in_dim), &device)?;
            let actual = mat
                .forward_grouped_packed_bf16(&x, groups)?
                .to_vec2::<f32>()?;
            for g in 0..groups {
                for r in 0..rpg {
                    let o = g * rpg + r;
                    let expected: f64 = deq[o]
                        .iter()
                        .zip(&host_x[g * in_dim..(g + 1) * in_dim])
                        .map(|(&w, &v)| f64::from(w) * f64::from(v))
                        .sum();
                    let exp_bf16 = math::bf16_scalar(expected as f32);
                    let err = (actual[0][o] - exp_bf16).abs();
                    anyhow::ensure!(
                        err <= exp_bf16.abs() * (1.0 / 128.0) + 1e-3,
                        "q5k_grouped_bf16 ({g},{r}): actual={} expected={exp_bf16}",
                        actual[0][o]
                    );
                }
            }
        }
        // Paired gate + up + BF16 clamped SwiGLU (out_dim = 19, in_dim = 5120)
        {
            let (out_dim, in_dim) = (19usize, 5120usize);
            let mk = |seed: usize| -> Result<(DeepSeek4QMatMul, Vec<Vec<f32>>)> {
                let source = Tensor::from_vec(
                    (0..out_dim * in_dim)
                        .map(|i| (((i * (13 + seed * 4) + seed * 19) % 89) as f32 - 44.0) / 37.0)
                        .collect::<Vec<_>>(),
                    (out_dim, in_dim),
                    &Device::Cpu,
                )?;
                let q = QTensor::quantize(&source, GgmlDType::Q5K)?;
                let deq = q.dequantize(&Device::Cpu)?.to_vec2::<f32>()?;
                let raw = Arc::new(RawTensor::new(
                    vec![out_dim, in_dim],
                    DeepSeek4DType::Q5K,
                    Tensor::from_vec(q.data()?.to_vec(), q.data()?.len(), &device)?,
                )?);
                Ok((DeepSeek4QMatMul::new_v41_on_device(raw, &device)?, deq))
            };
            let (gate, g_deq) = mk(1)?;
            let (up, u_deq) = mk(2)?;
            let host_x = (0..in_dim)
                .map(|i| (((i * 29 + 11) % 67) as f32 - 33.0) / 27.0)
                .collect::<Vec<_>>();
            let x = Tensor::from_vec(host_x.clone(), (1, in_dim), &device)?;
            let actual = DeepSeek4QMatMul::forward_v41_pair_swiglu_bf16(&gate, &up, &x)?
                .expect("pair swiglu available")
                .to_vec2::<f32>()?;
            for o in 0..out_dim {
                let g: f32 = g_deq[o]
                    .iter()
                    .zip(&host_x)
                    .map(|(&w, &v)| f64::from(w) * f64::from(v))
                    .sum::<f64>() as f32;
                let u: f32 = u_deq[o]
                    .iter()
                    .zip(&host_x)
                    .map(|(&w, &v)| f64::from(w) * f64::from(v))
                    .sum::<f64>() as f32;
                let gc = math::bf16_scalar(g).clamp(f32::NEG_INFINITY, 10.0);
                let uc = math::bf16_scalar(u).clamp(-10.0, 10.0);
                let expected = math::bf16_scalar((gc / (1.0 + (-gc).exp())) * uc);
                let err = (actual[0][o] - expected).abs();
                anyhow::ensure!(
                    err <= expected.abs() * (1.0 / 128.0) + 1e-3,
                    "q5k_pair_swiglu ({o}): actual={} expected={expected}",
                    actual[0][o]
                );
            }
        }
        device.synchronize()?;
        Ok(())
    }

    #[test]
    fn v41_q8_pair_bf16_matches_separate_forwards() -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        use super::super::deepseek41::math;
        use candle_core::Device;
        use candle_core::quantized::{GgmlDType, QTensor};

        let in_dim = 5120usize;
        let out0 = 1280usize;
        let out1 = 512usize;
        let mk = |out_dim: usize, seed: usize| -> Result<DeepSeek4QMatMul> {
            let host = (0..out_dim * in_dim)
                .map(|i| (((i * (13 + seed * 7) + seed * 19) % 199) as f32 - 99.0) / 89.0)
                .collect::<Vec<_>>();
            let src = Tensor::from_vec(host, (out_dim, in_dim), &Device::Cpu)?;
            let qt = QTensor::quantize(&src, GgmlDType::Q8_0)?;
            let bytes = qt.data()?.to_vec();
            let raw = Arc::new(RawTensor::new(
                vec![out_dim, in_dim],
                DeepSeek4DType::Q8_0,
                Tensor::from_vec(bytes, qt.data()?.len(), &device)?,
            )?);
            DeepSeek4QMatMul::new_v41_on_device(raw, &device)
        };
        let w0 = mk(out0, 1)?;
        let w1 = mk(out1, 2)?;
        for rows in [1usize, 3usize] {
            let host_x = (0..rows * in_dim)
                .map(|i| (((i * 29 + 11) % 71) as f32 - 35.0) / 29.0)
                .collect::<Vec<_>>();
            let x = Tensor::from_vec(host_x, (rows, in_dim), &device)?;
            let paired_t = DeepSeek4QMatMul::forward_v41_q8_pair_bf16(&w0, &w1, &x)?
                .expect("pair q8 available");
            let paired = paired_t.to_vec2::<f32>()?;
            let ref0_t = math::bf16(&w0.forward(&x)?)?;
            let ref1_t = math::bf16(&w1.forward(&x)?)?;
            let ref0 = ref0_t.to_vec2::<f32>()?;
            let ref1 = ref1_t.to_vec2::<f32>()?;
            for r in 0..rows {
                for c in 0..out0 {
                    let err = (paired[r][c] - ref0[r][c]).abs();
                    anyhow::ensure!(
                        err <= ref0[r][c].abs() * (1.0 / 128.0) + 1e-4,
                        "q8_pair w0 (r={r}, c={c}): actual={} ref={}",
                        paired[r][c],
                        ref0[r][c]
                    );
                }
                for c in 0..out1 {
                    let err = (paired[r][out0 + c] - ref1[r][c]).abs();
                    anyhow::ensure!(
                        err <= ref1[r][c].abs() * (1.0 / 128.0) + 1e-4,
                        "q8_pair w1 (r={r}, c={c}): actual={} ref={}",
                        paired[r][out0 + c],
                        ref1[r][c]
                    );
                }
            }
            let nw0 = Tensor::from_vec(
                (0..out0).map(|i| 0.5 + (i % 13) as f32 * 0.1).collect(),
                out0,
                &device,
            )?;
            let nw1 = Tensor::from_vec(
                (0..out1).map(|i| 0.7 + (i % 11) as f32 * 0.1).collect(),
                out1,
                &device,
            )?;
            let cat_ref = Tensor::cat(&[&ref0_t, &ref1_t], 1)?;
            let (rms_p0_t, rms_p1_t) = math::rms_norm_pair(&cat_ref, &nw0, &nw1, 1e-6)?;
            let rms_p0 = rms_p0_t.to_vec2::<f32>()?;
            let rms_p1 = rms_p1_t.to_vec2::<f32>()?;
            let rms0 = math::rms_norm(&ref0_t, &nw0, 1e-6)?.to_vec2::<f32>()?;
            let rms1 = math::rms_norm(&ref1_t, &nw1, 1e-6)?.to_vec2::<f32>()?;
            for r in 0..rows {
                for c in 0..out0 {
                    let err = (rms_p0[r][c] - rms0[r][c]).abs();
                    anyhow::ensure!(
                        err <= rms0[r][c].abs() * (1.0 / 128.0) + 1e-4,
                        "rms_pair w0 (r={r}, c={c}): actual={} ref={}",
                        rms_p0[r][c],
                        rms0[r][c]
                    );
                }
                for c in 0..out1 {
                    let err = (rms_p1[r][c] - rms1[r][c]).abs();
                    anyhow::ensure!(
                        err <= rms1[r][c].abs() * (1.0 / 128.0) + 1e-4,
                        "rms_pair w1 (r={r}, c={c}): actual={} ref={}",
                        rms_p1[r][c],
                        rms1[r][c]
                    );
                }
            }
        }
        device.synchronize()?;
        Ok(())
    }

    #[test]
    fn v41_batch_decode_kernels_match_single_token() -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        use candle_core::Device;
        use candle_core::quantized::{GgmlDType, QTensor};

        let mk_q5 = |out_dim: usize, in_dim: usize, seed: usize| -> Result<DeepSeek4QMatMul> {
            let host = (0..out_dim * in_dim)
                .map(|i| (((i * (17 + seed * 5) + seed * 13) % 199) as f32 - 99.0) / 97.0)
                .collect::<Vec<_>>();
            let src = Tensor::from_vec(host, (out_dim, in_dim), &Device::Cpu)?;
            let qt = QTensor::quantize(&src, GgmlDType::Q5K)?;
            let bytes = qt.data()?.to_vec();
            let raw = Arc::new(RawTensor::new(
                vec![out_dim, in_dim],
                DeepSeek4DType::Q5K,
                Tensor::from_vec(bytes, qt.data()?.len(), &device)?,
            )?);
            DeepSeek4QMatMul::new_on_device(raw, &device)
        };

        // 1. Q5_K batch mv & pair SwiGLU batch (N_TOK = 2, 4, 8)
        for batch in [2usize, 4, 8] {
            for (out_dim, in_dim) in [(32usize, 1280usize), (32usize, 2048usize)] {
                let gate = mk_q5(out_dim, in_dim, 1)?;
                let up = mk_q5(out_dim, in_dim, 2)?;
                let host_x = (0..batch * in_dim)
                    .map(|i| (((i * 31 + 7) % 73) as f32 - 36.0) / 29.0)
                    .collect::<Vec<_>>();
                let x = Tensor::from_vec(host_x, (batch, in_dim), &device)?;
                let got_f32 = gate.forward_v41_decode(&x, false)?.to_vec2::<f32>()?;
                let got_bf16 = gate.forward_v41_decode(&x, true)?.to_vec2::<f32>()?;
                let got_sw = DeepSeek4QMatMul::forward_v41_pair_swiglu_bf16(&gate, &up, &x)?
                    .expect("pair swiglu batch")
                    .to_vec2::<f32>()?;
                for r in 0..batch {
                    let xr = x.narrow(0, r, 1)?;
                    let ref_f32 = gate.forward_v41_decode(&xr, false)?.to_vec2::<f32>()?;
                    let ref_bf16 = gate.forward_v41_decode(&xr, true)?.to_vec2::<f32>()?;
                    let ref_sw = DeepSeek4QMatMul::forward_v41_pair_swiglu_bf16(&gate, &up, &xr)?
                        .expect("pair swiglu single")
                        .to_vec2::<f32>()?;
                    for c in 0..out_dim {
                        anyhow::ensure!(
                            (got_f32[r][c] - ref_f32[0][c]).abs()
                                <= ref_f32[0][c].abs() * 1e-4 + 1e-4,
                            "q5k batch{batch} f32 ({out_dim}x{in_dim}, r={r}, c={c}): {} vs {}",
                            got_f32[r][c],
                            ref_f32[0][c]
                        );
                        anyhow::ensure!(
                            (got_bf16[r][c] - ref_bf16[0][c]).abs()
                                <= ref_bf16[0][c].abs() * (1.0 / 128.0) + 1e-4,
                            "q5k batch{batch} bf16 ({out_dim}x{in_dim}, r={r}, c={c}): {} vs {}",
                            got_bf16[r][c],
                            ref_bf16[0][c]
                        );
                        anyhow::ensure!(
                            (got_sw[r][c] - ref_sw[0][c]).abs()
                                <= ref_sw[0][c].abs() * (1.0 / 128.0) + 1e-3,
                            "q5k pair swiglu batch{batch} ({out_dim}x{in_dim}, r={r}, c={c}): {} vs {}",
                            got_sw[r][c],
                            ref_sw[0][c]
                        );
                    }
                }
            }
        }

        // 2. Q5_K grouped batch mv (8 groups, N_TOK = 2, 4, 8)
        let grp_w = mk_q5(64, 512, 3)?;
        for batch in [2usize, 4, 8] {
            let grp_x_host = (0..batch * 8 * 512)
                .map(|i| (((i * 23 + 3) % 67) as f32 - 33.0) / 31.0)
                .collect::<Vec<_>>();
            let grp_x = Tensor::from_vec(grp_x_host, (batch * 8, 512), &device)?;
            let grp_got = grp_w
                .forward_v41_grouped_decode_batch_bf16(&grp_x, 8, batch)?
                .expect("grouped q5k batch")
                .to_vec2::<f32>()?;
            for (r, got_row) in grp_got.iter().enumerate().take(batch) {
                let xr = grp_x.narrow(0, r * 8, 8)?;
                let grp_ref = grp_w
                    .forward_grouped_packed_bf16(&xr, 8)?
                    .to_vec2::<f32>()?;
                for c in 0..64 {
                    anyhow::ensure!(
                        (got_row[c] - grp_ref[0][c]).abs()
                            <= grp_ref[0][c].abs() * (1.0 / 128.0) + 1e-4,
                        "q5k grouped batch{batch} (r={r}, c={c}): {} vs {}",
                        got_row[c],
                        grp_ref[0][c]
                    );
                }
            }
        }
        let batch = 6usize;

        // 3. Batch routed experts (IQ1_M, IQ1_S, IQ2_XXS, IQ2_XS, Q2_K) with count=1, 2, 3, and 6
        for dtype in [
            DeepSeek4DType::IQ1M,
            DeepSeek4DType::IQ1S,
            DeepSeek4DType::IQ2XXS,
            DeepSeek4DType::IQ2XS,
            DeepSeek4DType::Q2K,
        ] {
            let k_gu = 512usize;
            let n_gu = 32usize;
            let n_dn = 64usize;
            let mk_iq = |out_d: usize, in_d: usize, seed: usize| -> Result<DeepSeek4QMatMul> {
                let row_b = dtype.byte_len(in_d)?;
                let mut bytes = vec![0u8; out_d * row_b];
                for r in 0..out_d {
                    for b in 0..in_d / 256 {
                        let off = r * row_b + b * (row_b / (in_d / 256));
                        let blk = &mut bytes[off..off + row_b / (in_d / 256)];
                        for (i, slot) in blk.iter_mut().enumerate() {
                            *slot = ((r * 37 + b * 19 + seed * 53 + i * 11) % 251) as u8;
                        }
                        if matches!(
                            dtype,
                            DeepSeek4DType::IQ1S | DeepSeek4DType::IQ2XXS | DeepSeek4DType::IQ2XS
                        ) {
                            blk[0..2].copy_from_slice(&half::f16::from_f32(0.01).to_le_bytes());
                        } else if dtype == DeepSeek4DType::Q2K {
                            blk[80..82].copy_from_slice(&half::f16::from_f32(0.01).to_le_bytes());
                            blk[82..84].copy_from_slice(&half::f16::from_f32(0.005).to_le_bytes());
                        } else {
                            // IQ1_M: keep finite small scale in upper 4 bits of sc[0..3].
                            let sc_off = 48;
                            let bits = half::f16::from_f32(0.01).to_bits();
                            for k in 0..4 {
                                let lo = u16::from_le_bytes([
                                    blk[sc_off + 2 * k],
                                    blk[sc_off + 2 * k + 1],
                                ]) & 0x0fff;
                                let hi = ((bits >> (4 * k)) & 0x0f) << 12;
                                blk[sc_off + 2 * k..sc_off + 2 * k + 2]
                                    .copy_from_slice(&(lo | hi).to_le_bytes());
                            }
                        }
                    }
                }
                let raw = Arc::new(RawTensor::new(
                    vec![out_d, in_d],
                    dtype,
                    Tensor::from_vec(bytes, out_d * row_b, &device)?,
                )?);
                DeepSeek4QMatMul::new_on_device(raw, &device)
            };
            let g0 = mk_iq(n_gu, k_gu, 1)?;
            let u0 = mk_iq(n_gu, k_gu, 2)?;
            let d0 = mk_iq(n_dn, n_gu * 8, 3)?;
            let g1 = mk_iq(n_gu, k_gu, 4)?;
            let u1 = mk_iq(n_gu, k_gu, 5)?;
            let d1 = mk_iq(n_dn, n_gu * 8, 6)?;
            let x_host = (0..batch * k_gu)
                .map(|i| (((i * 19 + 5) % 41) as f32 - 20.0) / 23.0)
                .collect::<Vec<_>>();
            let x = Tensor::from_vec(x_host, (batch, k_gu), &device)?;
            let groups: [&[u32]; 4] = [
                &[2u32],
                &[1u32, 3u32],
                &[0u32, 1u32, 3u32],
                &[0u32, 1u32, 2u32, 3u32, 4u32, 5u32],
            ];
            let got_gu = DeepSeek4QMatMul::forward_v41_batch_experts_gate_up_swiglu(
                &x,
                &[(&g0, &u0), (&g0, &u1), (&g1, &u1), (&g1, &u0)],
                &groups,
            )?
            .expect("batch experts gu")
            .to_vec2::<f32>()?;
            // Compare each output row against single-token grouped kernel.
            let check_pairs: [(&DeepSeek4QMatMul, &DeepSeek4QMatMul, usize, usize); 12] = [
                (&g0, &u0, 2, 0),
                (&g0, &u1, 1, 1),
                (&g0, &u1, 3, 2),
                (&g1, &u1, 0, 3),
                (&g1, &u1, 1, 4),
                (&g1, &u1, 3, 5),
                (&g1, &u0, 0, 6),
                (&g1, &u0, 1, 7),
                (&g1, &u0, 2, 8),
                (&g1, &u0, 3, 9),
                (&g1, &u0, 4, 10),
                (&g1, &u0, 5, 11),
            ];
            for (g, u, tok, out_row) in check_pairs {
                let xr = x.narrow(0, tok, 1)?;
                let exp = DeepSeek4QMatMul::forward_v41_experts_gate_up_swiglu(&xr, &[g, u])?
                    .expect("single expert gu")
                    .to_vec2::<f32>()?;
                for c in 0..n_gu {
                    anyhow::ensure!(
                        (got_gu[out_row][c] - exp[0][c]).abs() <= exp[0][c].abs() * 1e-4 + 1e-4,
                        "batch experts gu {dtype:?} row={out_row} c={c}: {} vs {}",
                        got_gu[out_row][c],
                        exp[0][c]
                    );
                }
            }
            // Down projection with count=1, count=2, count=3, and count=6 (k_down = 256).
            let dn_in_host = (0..12 * 256)
                .map(|i| (((i * 29 + 7) % 53) as f32 - 26.0) / 31.0)
                .collect::<Vec<_>>();
            let dn_in = Tensor::from_vec(dn_in_host, (12, 256), &device)?;
            let got_dn = DeepSeek4QMatMul::forward_v41_batch_experts_down(
                &dn_in,
                &[&d0, &d0, &d1, &d0],
                &[1u32, 2u32, 3u32, 6u32],
            )?
            .expect("batch experts down")
            .to_vec2::<f32>()?;
            for (row, mat) in [
                (0usize, &d0),
                (1, &d0),
                (2, &d0),
                (3, &d1),
                (4, &d1),
                (5, &d1),
                (6, &d0),
                (7, &d0),
                (8, &d0),
                (9, &d0),
                (10, &d0),
                (11, &d0),
            ] {
                let xr = dn_in.narrow(0, row, 1)?;
                let exp = DeepSeek4QMatMul::forward_v41_experts_down(&xr, &[mat])?
                    .expect("single expert down")
                    .to_vec2::<f32>()?;
                for c in 0..n_dn {
                    anyhow::ensure!(
                        (got_dn[row][c] - exp[0][c]).abs() <= exp[0][c].abs() * 1e-4 + 1e-4,
                        "batch experts down {dtype:?} row={row} c={c}: {} vs {}",
                        got_dn[row][c],
                        exp[0][c]
                    );
                }
            }
        }

        // 4. Q8_0 single-token and batched (B=1,2,4,8) mv, pair SwiGLU, and grouped mv
        let mk_q8 = |out_dim: usize, in_dim: usize, seed: usize| -> Result<DeepSeek4QMatMul> {
            let host = (0..out_dim * in_dim)
                .map(|i| (((i * (19 + seed * 7) + seed * 11) % 197) as f32 - 98.0) / 97.0)
                .collect::<Vec<_>>();
            let src = Tensor::from_vec(host, (out_dim, in_dim), &Device::Cpu)?;
            let qt = QTensor::quantize(&src, GgmlDType::Q8_0)?;
            let bytes = qt.data()?.to_vec();
            let raw = Arc::new(RawTensor::new(
                vec![out_dim, in_dim],
                DeepSeek4DType::Q8_0,
                Tensor::from_vec(bytes, qt.data()?.len(), &device)?,
            )?);
            DeepSeek4QMatMul::new_v41_on_device(raw, &device)
        };
        for (out_dim, in_dim) in [(33usize, 256usize), (64usize, 512usize)] {
            let gate = mk_q8(out_dim, in_dim, 1)?;
            let up = mk_q8(out_dim, in_dim, 2)?;
            for batch in [1usize, 2, 4, 5, 8] {
                let host_x = (0..batch * in_dim)
                    .map(|i| (((i * 29 + 5) % 71) as f32 - 35.0) / 29.0)
                    .collect::<Vec<_>>();
                let x = Tensor::from_vec(host_x, (batch, in_dim), &device)?;
                let got_f32 = gate.forward_v41_decode(&x, false)?.to_vec2::<f32>()?;
                let got_bf16 = gate.forward_v41_decode(&x, true)?.to_vec2::<f32>()?;
                let got_sw = DeepSeek4QMatMul::forward_v41_pair_swiglu_bf16(&gate, &up, &x)?
                    .expect("q8 pair swiglu")
                    .to_vec2::<f32>()?;
                for r in 0..batch {
                    let xr = x.narrow(0, r, 1)?;
                    let ref_g = gate.forward(&xr)?.to_vec2::<f32>()?;
                    let ref_u = up.forward(&xr)?.to_vec2::<f32>()?;
                    for c in 0..out_dim {
                        let exp_f32 = ref_g[0][c];
                        let exp_bf16 = half::bf16::from_f32(exp_f32).to_f32();
                        let gc = exp_bf16.clamp(f32::NEG_INFINITY, 10.0);
                        let uc = half::bf16::from_f32(ref_u[0][c])
                            .to_f32()
                            .clamp(-10.0, 10.0);
                        let exp_sw = half::bf16::from_f32((gc / (1.0 + (-gc).exp())) * uc).to_f32();
                        anyhow::ensure!(
                            (got_f32[r][c] - exp_f32).abs() <= exp_f32.abs() * 1e-4 + 1e-4,
                            "q8 batch{batch} f32 ({out_dim}x{in_dim}, r={r}, c={c}): {} vs {exp_f32}",
                            got_f32[r][c]
                        );
                        anyhow::ensure!(
                            (got_bf16[r][c] - exp_bf16).abs()
                                <= exp_bf16.abs() * (1.0 / 128.0) + 1e-4,
                            "q8 batch{batch} bf16 ({out_dim}x{in_dim}, r={r}, c={c}): {} vs {exp_bf16}",
                            got_bf16[r][c]
                        );
                        anyhow::ensure!(
                            (got_sw[r][c] - exp_sw).abs() <= exp_sw.abs() * (1.0 / 128.0) + 1e-3,
                            "q8 pair swiglu batch{batch} ({out_dim}x{in_dim}, r={r}, c={c}): {} vs {exp_sw}",
                            got_sw[r][c]
                        );
                    }
                }
            }
        }
        let grp_q8 = mk_q8(64, 256, 3)?;
        for batch in [2usize, 4, 8] {
            let grp_x_host = (0..batch * 8 * 256)
                .map(|i| (((i * 17 + 11) % 67) as f32 - 33.0) / 31.0)
                .collect::<Vec<_>>();
            let grp_x = Tensor::from_vec(grp_x_host, (batch * 8, 256), &device)?;
            let grp_got = grp_q8
                .forward_v41_grouped_decode_batch_bf16(&grp_x, 8, batch)?
                .expect("grouped q8 batch")
                .to_vec2::<f32>()?;
            for (r, got_row) in grp_got.iter().enumerate().take(batch) {
                let xr = grp_x.narrow(0, r * 8, 8)?;
                let grp_ref = grp_q8
                    .forward_grouped_packed_bf16(&xr, 8)?
                    .to_vec2::<f32>()?;
                for c in 0..64 {
                    anyhow::ensure!(
                        (got_row[c] - grp_ref[0][c]).abs()
                            <= grp_ref[0][c].abs() * (1.0 / 128.0) + 1e-4,
                        "q8 grouped batch{batch} (r={r}, c={c}): {} vs {}",
                        got_row[c],
                        grp_ref[0][c]
                    );
                }
            }
        }
        device.synchronize()?;
        Ok(())
    }

    #[test]
    fn fused_metal_matmul_compiles_and_runs_v4_quant_types() -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        for (dtype, in_dim) in [
            (DeepSeek4DType::IQ2XS, 256),
            (DeepSeek4DType::IQ3XXS, 256),
            (DeepSeek4DType::IQ3S, 256),
            (DeepSeek4DType::IQ1M, 256),
            (DeepSeek4DType::IQ1S, 256),
            (DeepSeek4DType::Q2K, 256),
            (DeepSeek4DType::Q6K, 256),
            (DeepSeek4DType::Q8_0, 32),
            (DeepSeek4DType::MXFP4, 32),
        ] {
            let mut bytes = vec![0u8; dtype.byte_len(in_dim)?];
            if dtype == DeepSeek4DType::Q8_0 {
                bytes[0..2].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
                bytes[2..].fill(1);
            } else if dtype == DeepSeek4DType::MXFP4 {
                bytes[0] = 128;
            }
            let raw = Arc::new(RawTensor::new(
                vec![1, in_dim],
                dtype,
                Tensor::from_vec(bytes, dtype.byte_len(in_dim)?, &device)?,
            )?);
            let matmul = DeepSeek4QMatMul::new(raw)?;
            let input = Tensor::ones((2, in_dim), DType::F32, &device)?;
            let output = matmul.forward(&input)?;
            device.synchronize()?;
            let values = output.to_vec2::<f32>()?;
            assert!(values.iter().flatten().all(|value| value.is_finite()));
            if dtype == DeepSeek4DType::Q8_0 {
                assert!((values[0][0] - 32.0).abs() < 1e-3);
            }
        }
        Ok(())
    }

    #[test]
    fn deepseek4_v41_q8_decode_batch_handles_unaligned_f32_views() -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        // Exercise start_offset = 1 (4-byte aligned, NOT 16-byte aligned) across
        // both dinf_v41_q8_mv_batch (B=2,4,8) and dinf_v41_q8_grouped_mv_batch_bf16
        // (B=2,4,8) to verify packed_float4 loads (M12 regression).
        let in_dim = 64usize;
        let out_dim = 16usize;
        let groups = 2usize;
        let row_bytes = DeepSeek4DType::Q8_0.byte_len(in_dim)?;
        let mut q8 = vec![0u8; out_dim * row_bytes];
        for r in 0..out_dim {
            for b in 0..(in_dim / 32) {
                let off = r * row_bytes + b * 34;
                let scale = half::f16::from_f32(((r + b + 1) as f32) / 16.0);
                q8[off..off + 2].copy_from_slice(&scale.to_le_bytes());
                for j in 0..32 {
                    q8[off + 2 + j] = (((r * 7 + b * 13 + j * 3) % 11) as i8 - 5) as u8;
                }
            }
        }
        let raw = Arc::new(RawTensor::new(
            vec![out_dim, in_dim],
            DeepSeek4DType::Q8_0,
            Tensor::from_vec(q8, out_dim * row_bytes, &device)?,
        )?);
        let mm = DeepSeek4QMatMul::new_v41_on_device(raw, &device)?;

        for batch in [2usize, 4, 8] {
            let elems = batch * in_dim;
            let host: Vec<f32> = (0..elems)
                .map(|i| ((i * 19 % 37) as f32 - 18.0) / 16.0)
                .collect();
            let aligned = Tensor::from_vec(host.clone(), (batch, in_dim), &device)?;
            let mut padded = Vec::with_capacity(elems + 1);
            padded.push(999.0f32);
            padded.extend_from_slice(&host);
            let unaligned = Tensor::from_vec(padded, elems + 1, &device)?
                .narrow(0, 1, elems)?
                .reshape((batch, in_dim))?;
            assert_eq!(unaligned.storage_and_layout().1.start_offset(), 1);

            let want = mm.forward_v41_decode(&aligned, true)?.to_vec2::<f32>()?;
            let got = mm.forward_v41_decode(&unaligned, true)?.to_vec2::<f32>()?;
            assert_eq!(got, want, "q8_mv_batch mismatch at batch={batch}");

            let g_elems = batch * groups * in_dim;
            let g_host: Vec<f32> = (0..g_elems)
                .map(|i| ((i * 23 % 41) as f32 - 20.0) / 16.0)
                .collect();
            let g_aligned = Tensor::from_vec(g_host.clone(), (batch * groups, in_dim), &device)?;
            let mut g_padded = Vec::with_capacity(g_elems + 1);
            g_padded.push(-777.0f32);
            g_padded.extend_from_slice(&g_host);
            let g_unaligned = Tensor::from_vec(g_padded, g_elems + 1, &device)?
                .narrow(0, 1, g_elems)?
                .reshape((batch * groups, in_dim))?;
            assert_eq!(g_unaligned.storage_and_layout().1.start_offset(), 1);

            let g_want = mm
                .forward_v41_grouped_decode_batch_bf16(&g_aligned, groups, batch)?
                .context("grouped decode batch unavailable")?
                .to_vec2::<f32>()?;
            let g_got = mm
                .forward_v41_grouped_decode_batch_bf16(&g_unaligned, groups, batch)?
                .context("grouped decode batch unavailable for unaligned view")?
                .to_vec2::<f32>()?;
            assert_eq!(
                g_got, g_want,
                "q8_grouped_mv_batch mismatch at batch={batch}"
            );
        }
        device.synchronize()?;
        Ok(())
    }

    #[test]
    fn v41_q2k_metal_kernels_match_ggml_cpu_reference() -> Result<()> {
        use candle_core::Device;
        use candle_core::quantized::{GgmlDType, QTensor};
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        let mk_q2k = |out_dim: usize,
                      in_dim: usize,
                      seed: usize|
         -> Result<(DeepSeek4QMatMul, Vec<Vec<f32>>)> {
            let host = (0..out_dim * in_dim)
                .map(|i| (((i * (19 + seed * 7) + seed * 13) % 199) as f32 - 99.0) / 79.0)
                .collect::<Vec<_>>();
            let src = Tensor::from_vec(host, (out_dim, in_dim), &Device::Cpu)?;
            let qt = QTensor::quantize(&src, GgmlDType::Q2K)?;
            let deq = qt.dequantize(&Device::Cpu)?.to_vec2::<f32>()?;
            let bytes = qt.data()?.to_vec();
            let raw = Arc::new(RawTensor::new(
                vec![out_dim, in_dim],
                DeepSeek4DType::Q2K,
                Tensor::from_vec(bytes, qt.data()?.len(), &device)?,
            )?);
            Ok((DeepSeek4QMatMul::new_on_device(raw, &device)?, deq))
        };
        let dot_ref = |deq: &[Vec<f32>], x_row: &[f32]| -> Vec<f32> {
            deq.iter()
                .map(|w| {
                    w.iter()
                        .zip(x_row)
                        .map(|(&wv, &xv)| f64::from(wv) * f64::from(xv))
                        .sum::<f64>() as f32
                })
                .collect()
        };

        // 1. Serial, SIMD, Reuse4, and tiled dense prefill_mm vs Candle BlockQ2K CPU dequantize.
        let (out_dim, in_dim, rows) = (37usize, 1024usize, 7usize);
        let (mat, deq) = mk_q2k(out_dim, in_dim, 1)?;
        let x_host = (0..rows * in_dim)
            .map(|i| (((i * 23 + 5) % 67) as f32 - 33.0) / 29.0)
            .collect::<Vec<_>>();
        let x = Tensor::from_vec(x_host.clone(), (rows, in_dim), &device)?;
        let expected: Vec<Vec<f32>> = (0..rows)
            .map(|r| dot_ref(&deq, &x_host[r * in_dim..(r + 1) * in_dim]))
            .collect();

        let y_serial = metal::forward_with_kernel(
            mat.raw_bytes(),
            &x,
            DeepSeek4DType::Q2K,
            out_dim,
            in_dim,
            metal::KernelKind::Serial,
        )?
        .to_vec2::<f32>()?;
        let y_simd = metal::forward_with_kernel(
            mat.raw_bytes(),
            &x.narrow(0, 0, 1)?,
            DeepSeek4DType::Q2K,
            out_dim,
            in_dim,
            metal::KernelKind::Simd,
        )?
        .to_vec2::<f32>()?;
        let y_reuse4 =
            with_packed_reuse4_enabled(true, || mat.forward_decode_rows(&x))?.to_vec2::<f32>()?;
        let y_prefill = mat.forward_prefill_rows(&x)?.to_vec2::<f32>()?;

        for r in 0..rows {
            for o in 0..out_dim {
                let exp = expected[r][o];
                let tol = 2e-2 * (1.0 + exp.abs());
                anyhow::ensure!(
                    (y_serial[r][o] - exp).abs() <= 1e-3 * (1.0 + exp.abs()),
                    "q2k serial ({r},{o}): got={} exp={exp}",
                    y_serial[r][o]
                );
                anyhow::ensure!(
                    (y_reuse4[r][o] - exp).abs() <= 1e-3 * (1.0 + exp.abs()),
                    "q2k reuse4 ({r},{o}): got={} exp={exp}",
                    y_reuse4[r][o]
                );
                anyhow::ensure!(
                    (y_prefill[r][o] - exp).abs() <= tol,
                    "q2k prefill_rows ({r},{o}): got={} exp={exp}",
                    y_prefill[r][o]
                );
            }
        }
        for o in 0..out_dim {
            let exp = expected[0][o];
            anyhow::ensure!(
                (y_simd[0][o] - exp).abs() <= 1e-3 * (1.0 + exp.abs()),
                "q2k simd (0,{o}): got={} exp={exp}",
                y_simd[0][o]
            );
        }

        // 2. Tiled experts prefill (`dinf_prefill_q2k_experts`) vs CPU reference.
        let (mat2, deq2) = mk_q2k(out_dim, in_dim, 2)?;
        if let Some(exp_prefill) = DeepSeek4QMatMul::forward_experts_prefill(
            &[&mat, &mat2],
            &[vec![0, 3, 6], vec![1, 4]],
            &x,
        )? {
            let got = exp_prefill.to_vec2::<f32>()?;
            assert_eq!(got.len(), 5);
            for (out_r, &(src_r, deq_ref)) in
                [(0usize, &deq), (3, &deq), (6, &deq), (1, &deq2), (4, &deq2)]
                    .iter()
                    .enumerate()
            {
                let exp = dot_ref(deq_ref, &x_host[src_r * in_dim..(src_r + 1) * in_dim]);
                for o in 0..out_dim {
                    let tol = 2e-2 * (1.0 + exp[o].abs());
                    anyhow::ensure!(
                        (got[out_r][o] - exp[o]).abs() <= tol,
                        "q2k experts_prefill ({out_r},{o}): got={} exp={}",
                        got[out_r][o],
                        exp[o]
                    );
                }
            }
        }

        // 3. Fused single-token Q2_K down + route combine + shared + BF16 vs CPU reference.
        let (d0, d0_deq) = mk_q2k(29, 256, 3)?;
        let (d1, d1_deq) = mk_q2k(29, 256, 4)?;
        let dx_host = (0..2 * 256)
            .map(|i| (((i * 17 + 9) % 59) as f32 - 29.0) / 27.0)
            .collect::<Vec<_>>();
        let dx = Tensor::from_vec(dx_host.clone(), (2, 256), &device)?;
        let sh_host = (0..29)
            .map(|i| (i as f32 * 0.17 - 1.3).cos())
            .collect::<Vec<_>>();
        let sh = Tensor::from_vec(sh_host.clone(), (1, 29), &device)?;
        let rw = [0.6f32, 0.4];
        let fused =
            DeepSeek4QMatMul::forward_v41_experts_down_add_bf16(&dx, &[&d0, &d1], &rw, &sh)?
                .expect("q2k fused down_add_bf16 available")
                .to_vec1::<f32>()?;
        let ref0 = dot_ref(&d0_deq, &dx_host[..256]);
        let ref1 = dot_ref(&d1_deq, &dx_host[256..]);
        for o in 0..29 {
            let exp = half::bf16::from_f32(ref0[o] * rw[0] + ref1[o] * rw[1] + sh_host[o]).to_f32();
            anyhow::ensure!(
                (fused[o] - exp).abs() <= exp.abs() * (1.0 / 64.0) + 1e-3,
                "q2k fused down_add_bf16 o={o}: got={} exp={exp}",
                fused[o]
            );
        }

        // 4. Fused Q2_K routed-expert gate+up+SwiGLU (both <=16 half-tile & >16 full-tile).
        let (g0, g0_deq) = mk_q2k(out_dim, in_dim, 5)?;
        let (u0, u0_deq) = mk_q2k(out_dim, in_dim, 6)?;
        let (g1, g1_deq) = mk_q2k(out_dim, in_dim, 7)?;
        let (u1, u1_deq) = mk_q2k(out_dim, in_dim, 8)?;
        let big_rows = 22usize;
        let bx_host: Vec<f32> = (0..big_rows * in_dim)
            .map(|i| (((i * 29 + 11) % 83) as f32 - 41.0) / 37.0)
            .collect();
        let bx = Tensor::from_vec(bx_host.clone(), (big_rows, in_dim), &device)?;
        let rows0: Vec<u32> = vec![0, 5, 11]; // count=3 -> 16-row half-tile
        let rows1: Vec<u32> = (0..19u32).collect(); // count=19 -> 32-row full-tile
        if let (Some(mid), Some(g_sep), Some(u_sep)) = (
            DeepSeek4QMatMul::forward_experts_prefill_gu_swiglu(
                &[&g0, &g1],
                &[&u0, &u1],
                &[rows0.clone(), rows1.clone()],
                &bx,
            )?,
            DeepSeek4QMatMul::forward_experts_prefill(
                &[&g0, &g1],
                &[rows0.clone(), rows1.clone()],
                &bx,
            )?,
            DeepSeek4QMatMul::forward_experts_prefill(
                &[&u0, &u1],
                &[rows0.clone(), rows1.clone()],
                &bx,
            )?,
        ) {
            let got = mid.to_vec2::<f32>()?;
            let g_sep_v = g_sep.to_vec2::<f32>()?;
            let u_sep_v = u_sep.to_vec2::<f32>()?;
            assert_eq!(got.len(), rows0.len() + rows1.len());
            let mut cursor = 0usize;
            for (rlist, gd, ud) in [(&rows0, &g0_deq, &u0_deq), (&rows1, &g1_deq, &u1_deq)] {
                for &src_r in rlist {
                    let xv = &bx_host[src_r as usize * in_dim..(src_r as usize + 1) * in_dim];
                    let gv = dot_ref(gd, xv);
                    let uv = dot_ref(ud, xv);
                    for o in 0..out_dim {
                        // Exact match against separate Metal `forward_experts_prefill` + SwiGLU.
                        let gc_m = g_sep_v[cursor][o].min(10.0);
                        let uc_m = u_sep_v[cursor][o].clamp(-10.0, 10.0);
                        let exp_m = (gc_m / (1.0 + (-gc_m).exp())) * uc_m;
                        anyhow::ensure!(
                            (got[cursor][o] - exp_m).abs() <= 1e-4 * (1.0 + exp_m.abs()),
                            "q2k experts_gu_swiglu vs unfused ({cursor},{o}): got={} unfused={exp_m}",
                            got[cursor][o]
                        );
                        // Bounded match against CPU FP64 dequant reference (accounting for
                        // FP16 matmul error amplified by |silu(g)| <= 10 and |u| <= 10).
                        let gc = gv[o].min(10.0);
                        let uc = uv[o].clamp(-10.0, 10.0);
                        let exp = (gc / (1.0 + (-gc).exp())) * uc;
                        let tol = 3e-2 * (1.0 + gc.abs() + uc.abs() + exp.abs());
                        anyhow::ensure!(
                            (got[cursor][o] - exp).abs() <= tol,
                            "q2k experts_gu_swiglu vs cpu ({cursor},{o}): got={} exp={exp} (g={} u={})",
                            got[cursor][o],
                            gv[o],
                            uv[o]
                        );
                    }
                    cursor += 1;
                }
            }
        }

        // 5. Fused Q8_0 prefill kernels: `dense_bf16`, `pair_swiglu_bf16`, `grouped_bf16`.
        let mk_q8 =
            |m: usize, k: usize, seed: usize| -> Result<(DeepSeek4QMatMul, Vec<Vec<f32>>)> {
                let row_bytes = DeepSeek4DType::Q8_0.byte_len(k)?;
                let mut bytes = vec![0u8; m * row_bytes];
                let mut deq = vec![vec![0.0f32; k]; m];
                for (r, deq_row) in deq.iter_mut().enumerate().take(m) {
                    for b in 0..(k / 32) {
                        let off = r * row_bytes + b * 34;
                        let d = half::f16::from_f32(
                            (((r * 7 + b * 11 + seed * 3) % 13) as f32 + 1.0) / 128.0,
                        );
                        bytes[off..off + 2].copy_from_slice(&d.to_le_bytes());
                        for j in 0..32 {
                            let q = (((r * 13 + b * 19 + j * 5 + seed * 17) % 21) as i8) - 10;
                            bytes[off + 2 + j] = q as u8;
                            deq_row[b * 32 + j] = d.to_f32() * q as f32;
                        }
                    }
                }
                let raw = Arc::new(RawTensor::new(
                    vec![m, k],
                    DeepSeek4DType::Q8_0,
                    Tensor::from_vec(bytes, m * row_bytes, &device)?,
                )?);
                Ok((DeepSeek4QMatMul::new(raw)?, deq))
            };
        let (qg, qg_deq) = mk_q8(128, 256, 1)?;
        let (qu, qu_deq) = mk_q8(128, 256, 2)?;
        if let Some(qb_bf16) = qg.forward_prefill_rows_bf16(&bx)? {
            let got = qb_bf16.to_vec2::<f32>()?;
            for r in 0..big_rows {
                let ref_r = dot_ref(&qg_deq, &bx_host[r * 256..(r + 1) * 256]);
                for o in 0..128 {
                    let exp = half::bf16::from_f32(ref_r[o]).to_f32();
                    anyhow::ensure!(
                        (got[r][o] - exp).abs() <= 2e-2 * (1.0 + exp.abs()),
                        "q8 prefill_rows_bf16 ({r},{o}): got={} exp={exp}",
                        got[r][o]
                    );
                }
            }
        }
        if let Some(qpair) = DeepSeek4QMatMul::forward_prefill_pair_swiglu_bf16(&qg, &qu, &bx)? {
            let got = qpair.to_vec2::<f32>()?;
            for r in 0..big_rows {
                let xv = &bx_host[r * 256..(r + 1) * 256];
                let gv = dot_ref(&qg_deq, xv);
                let uv = dot_ref(&qu_deq, xv);
                for o in 0..128 {
                    let gb = half::bf16::from_f32(gv[o]).to_f32().min(10.0);
                    let ub = half::bf16::from_f32(uv[o]).to_f32().clamp(-10.0, 10.0);
                    let exp = half::bf16::from_f32((gb / (1.0 + (-gb).exp())) * ub).to_f32();
                    anyhow::ensure!(
                        (got[r][o] - exp).abs() <= 3e-2 * (1.0 + exp.abs()),
                        "q8 pair_swiglu_bf16 ({r},{o}): got={} exp={exp}",
                        got[r][o]
                    );
                }
            }
        }
        let (qgrp, _) = mk_q8(256, 128, 3)?;
        let g_tokens = 19usize;
        let g_groups = 4usize;
        let gx_host: Vec<f32> = (0..g_tokens * g_groups * 128)
            .map(|i| (((i * 19 + 3) % 67) as f32 - 33.0) / 31.0)
            .collect();
        let gx = Tensor::from_vec(gx_host, (g_tokens * g_groups, 128), &device)?;
        if let (Some(got_g), Some(ref_g)) = (
            qgrp.forward_grouped_prefill_bf16(&gx, g_groups, g_tokens)?,
            qgrp.forward_grouped_prefill(&gx, g_groups, g_tokens)?,
        ) {
            let got = got_g.to_vec2::<f32>()?;
            let rf = crate::architectures::deepseek41::math::bf16(&ref_g)?.to_vec2::<f32>()?;
            for r in 0..g_tokens {
                for o in 0..256 {
                    anyhow::ensure!(
                        (got[r][o] - rf[r][o]).abs() <= 1e-2 * (1.0 + rf[r][o].abs()),
                        "q8 grouped_prefill_bf16 ({r},{o}): got={} ref={}",
                        got[r][o],
                        rf[r][o]
                    );
                }
            }
        }

        device.synchronize()?;
        Ok(())
    }
}

#[cfg(test)]
#[path = "deepseek4_qmatmul_tests.rs"]
mod regression_tests;

#[cfg(test)]
#[path = "deepseek4_routed_post_tests.rs"]
mod routed_post_tests;

#[cfg(target_os = "macos")]
#[path = "deepseek4_iq1_packets.rs"]
pub(crate) mod iq1_packets;
