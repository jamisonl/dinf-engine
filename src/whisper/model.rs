//! Native Candle implementation of HuggingFace `WhisperForConditionalGeneration`.
//!
//! Runs identically on CPU (F32), Apple Metal (F16 with F32 front-end/norm/softmax),
//! and CUDA (F16 with F32 front-end/norm/softmax).

use anyhow::{Context, Result, ensure};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::{Conv1d, Conv1dConfig, Embedding, Linear, Module, VarBuilder};
use serde::Deserialize;

/// Whisper architectural hyperparameters loaded from `config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct WhisperConfig {
    /// Number of input mel spectrogram bins (`80` for v1/v2, `128` for v3/turbo).
    pub num_mel_bins: usize,
    /// Encoder & decoder hidden dimension.
    pub d_model: usize,
    /// Number of encoder Transformer blocks.
    pub encoder_layers: usize,
    /// Number of encoder attention heads.
    pub encoder_attention_heads: usize,
    /// Encoder feed-forward intermediate dimension.
    pub encoder_ffn_dim: usize,
    /// Number of decoder Transformer blocks.
    pub decoder_layers: usize,
    /// Number of decoder attention heads.
    pub decoder_attention_heads: usize,
    /// Decoder feed-forward intermediate dimension.
    pub decoder_ffn_dim: usize,
    /// Maximum audio encoder positions (1500 for 30s chunks after stride-2 conv2).
    pub max_source_positions: usize,
    /// Maximum target decoder positions (448).
    pub max_target_positions: usize,
    /// Token vocabulary size (`51865` for v1/v2, `51866` for v3/turbo).
    pub vocab_size: usize,
    /// Start-of-transcript token ID (`<|startoftranscript|>`, typically `50258`).
    pub decoder_start_token_id: u32,
    /// End-of-transcript token ID (`<|endoftext|>`, typically `50257`).
    pub eos_token_id: u32,
    /// Whether decoder token embeddings are scaled by `sqrt(d_model)`.
    #[serde(default)]
    pub scale_embedding: bool,
    /// Optional fallback `suppress_tokens` list when `generation_config.json` omits it.
    #[serde(default)]
    pub suppress_tokens: Vec<u32>,
    /// Optional fallback `begin_suppress_tokens` list.
    #[serde(default)]
    pub begin_suppress_tokens: Vec<u32>,
}

impl WhisperConfig {
    /// Validate architectural invariants so malformed configs fail closed before allocation.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            matches!(self.num_mel_bins, 80 | 128),
            "unsupported Whisper num_mel_bins {}",
            self.num_mel_bins
        );
        ensure!(self.d_model > 0, "Whisper d_model must be positive");
        ensure!(
            self.encoder_layers > 0 && self.encoder_layers <= 64,
            "invalid Whisper encoder_layers {}",
            self.encoder_layers
        );
        ensure!(
            self.decoder_layers > 0 && self.decoder_layers <= 64,
            "invalid Whisper decoder_layers {}",
            self.decoder_layers
        );
        ensure!(
            self.encoder_attention_heads > 0
                && self.d_model.is_multiple_of(self.encoder_attention_heads),
            "Whisper d_model {} not divisible by encoder_attention_heads {}",
            self.d_model,
            self.encoder_attention_heads
        );
        ensure!(
            self.decoder_attention_heads > 0
                && self.d_model.is_multiple_of(self.decoder_attention_heads),
            "Whisper d_model {} not divisible by decoder_attention_heads {}",
            self.d_model,
            self.decoder_attention_heads
        );
        ensure!(
            self.max_source_positions > 0 && self.max_target_positions > 0,
            "Whisper position limits must be positive"
        );
        ensure!(
            self.vocab_size > 0
                && (self.decoder_start_token_id as usize) < self.vocab_size
                && (self.eos_token_id as usize) < self.vocab_size,
            "Whisper special token IDs exceed vocab_size {}",
            self.vocab_size
        );
        Ok(())
    }
}

/// F32-accumulated LayerNorm keeping numerical stability on F16 accelerators.
struct F32LayerNorm {
    weight: Tensor,
    bias: Tensor,
}

impl F32LayerNorm {
    fn load(dim: usize, vb: VarBuilder<'_>) -> Result<Self> {
        let vb_f32 = vb.to_dtype(DType::F32);
        let weight = vb_f32.get(dim, "weight")?;
        let bias = vb_f32.get(dim, "bias")?;
        Ok(Self { weight, bias })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let orig_dtype = x.dtype();
        let x_f32 = if orig_dtype == DType::F32 {
            x.clone()
        } else {
            x.to_dtype(DType::F32)?
        };
        let norm = candle_nn::ops::layer_norm(&x_f32, &self.weight, &self.bias, 1e-5)?;
        if orig_dtype == DType::F32 {
            Ok(norm)
        } else {
            Ok(norm.to_dtype(orig_dtype)?)
        }
    }
}

/// Multi-head attention supporting bidirectional encoder self-attention,
/// causal decoder self-attention (with growing KV cache), and decoder cross-attention
/// (with single-shot cached encoder K/V).
struct MultiHeadAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    out_proj: Linear,
    n_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl MultiHeadAttention {
    fn load(d_model: usize, n_heads: usize, vb: VarBuilder<'_>) -> Result<Self> {
        let head_dim = d_model / n_heads;
        let q_proj = candle_nn::linear(d_model, d_model, vb.pp("q_proj"))?;
        // Whisper's `k_proj` intentionally has no bias parameter.
        let k_proj = candle_nn::linear_no_bias(d_model, d_model, vb.pp("k_proj"))?;
        let v_proj = candle_nn::linear(d_model, d_model, vb.pp("v_proj"))?;
        let out_proj = candle_nn::linear(d_model, d_model, vb.pp("out_proj"))?;
        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            out_proj,
            n_heads,
            head_dim,
            scale: (head_dim as f64).powf(-0.5),
        })
    }

    fn reshape_heads(&self, x: &Tensor) -> Result<Tensor> {
        let (b, seq_len, _) = x.dims3()?;
        Ok(x.reshape((b, seq_len, self.n_heads, self.head_dim))?
            .transpose(1, 2)?
            .contiguous()?)
    }

    fn attend(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        causal_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, _, q_len, _) = q.dims4()?;
        let orig_dtype = q.dtype();
        // Scale Q prior to matmul to avoid F16 dot-product overflow.
        let q_scaled = (q * self.scale)?;
        let k_t = k.transpose(2, 3)?.contiguous()?;
        let scores = q_scaled.matmul(&k_t)?;
        let scores_f32 = if scores.dtype() == DType::F32 {
            scores
        } else {
            scores.to_dtype(DType::F32)?
        };
        let scores_f32 = match causal_mask {
            Some(mask) => scores_f32.broadcast_add(mask)?,
            None => scores_f32,
        };
        let probs = candle_nn::ops::softmax_last_dim(&scores_f32)?;
        let probs = if probs.dtype() == orig_dtype {
            probs
        } else {
            probs.to_dtype(orig_dtype)?
        };
        let ctx = probs.matmul(v)?.transpose(1, 2)?.contiguous()?.reshape((
            b,
            q_len,
            self.n_heads * self.head_dim,
        ))?;
        Ok(self.out_proj.forward(&ctx)?)
    }

    /// Bidirectional self-attention (audio encoder).
    fn forward_encoder(&self, x: &Tensor) -> Result<Tensor> {
        let q = self.reshape_heads(&self.q_proj.forward(x)?)?;
        let k = self.reshape_heads(&self.k_proj.forward(x)?)?;
        let v = self.reshape_heads(&self.v_proj.forward(x)?)?;
        self.attend(&q, &k, &v, None)
    }

    /// Causal self-attention with per-chunk growing KV cache (text decoder).
    fn forward_decoder_self(
        &self,
        x: &Tensor,
        kv_cache: &mut Option<(Tensor, Tensor)>,
        causal_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let q = self.reshape_heads(&self.q_proj.forward(x)?)?;
        let new_k = self.reshape_heads(&self.k_proj.forward(x)?)?;
        let new_v = self.reshape_heads(&self.v_proj.forward(x)?)?;
        let (k, v) = match kv_cache.take() {
            Some((prev_k, prev_v)) => (
                Tensor::cat(&[&prev_k, &new_k], 2)?,
                Tensor::cat(&[&prev_v, &new_v], 2)?,
            ),
            None => (new_k, new_v),
        };
        *kv_cache = Some((k.clone(), v.clone()));
        self.attend(&q, &k, &v, causal_mask)
    }

    /// Cross-attention against encoder hidden states with single-shot K/V caching.
    fn forward_decoder_cross(
        &self,
        x: &Tensor,
        encoder_hidden_states: &Tensor,
        cross_kv_cache: &mut Option<(Tensor, Tensor)>,
    ) -> Result<Tensor> {
        let q = self.reshape_heads(&self.q_proj.forward(x)?)?;
        let (k, v) = match cross_kv_cache {
            Some((cached_k, cached_v)) => (cached_k.clone(), cached_v.clone()),
            None => {
                let k = self.reshape_heads(&self.k_proj.forward(encoder_hidden_states)?)?;
                let v = self.reshape_heads(&self.v_proj.forward(encoder_hidden_states)?)?;
                *cross_kv_cache = Some((k.clone(), v.clone()));
                (k, v)
            }
        };
        self.attend(&q, &k, &v, None)
    }
}

struct EncoderBlock {
    self_attn: MultiHeadAttention,
    self_attn_layer_norm: F32LayerNorm,
    fc1: Linear,
    fc2: Linear,
    final_layer_norm: F32LayerNorm,
}

impl EncoderBlock {
    fn load(cfg: &WhisperConfig, vb: VarBuilder<'_>) -> Result<Self> {
        Ok(Self {
            self_attn: MultiHeadAttention::load(
                cfg.d_model,
                cfg.encoder_attention_heads,
                vb.pp("self_attn"),
            )?,
            self_attn_layer_norm: F32LayerNorm::load(cfg.d_model, vb.pp("self_attn_layer_norm"))?,
            fc1: candle_nn::linear(cfg.d_model, cfg.encoder_ffn_dim, vb.pp("fc1"))?,
            fc2: candle_nn::linear(cfg.encoder_ffn_dim, cfg.d_model, vb.pp("fc2"))?,
            final_layer_norm: F32LayerNorm::load(cfg.d_model, vb.pp("final_layer_norm"))?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let residual = x;
        let h = self.self_attn_layer_norm.forward(x)?;
        let h = self.self_attn.forward_encoder(&h)?;
        let x = (residual + h)?;

        let residual = &x;
        let h = self.final_layer_norm.forward(&x)?;
        let h = self.fc1.forward(&h)?.gelu_erf()?;
        let h = self.fc2.forward(&h)?;
        Ok((residual + h)?)
    }
}

struct DecoderBlock {
    self_attn: MultiHeadAttention,
    self_attn_layer_norm: F32LayerNorm,
    encoder_attn: MultiHeadAttention,
    encoder_attn_layer_norm: F32LayerNorm,
    fc1: Linear,
    fc2: Linear,
    final_layer_norm: F32LayerNorm,
}

impl DecoderBlock {
    fn load(cfg: &WhisperConfig, vb: VarBuilder<'_>) -> Result<Self> {
        Ok(Self {
            self_attn: MultiHeadAttention::load(
                cfg.d_model,
                cfg.decoder_attention_heads,
                vb.pp("self_attn"),
            )?,
            self_attn_layer_norm: F32LayerNorm::load(cfg.d_model, vb.pp("self_attn_layer_norm"))?,
            encoder_attn: MultiHeadAttention::load(
                cfg.d_model,
                cfg.decoder_attention_heads,
                vb.pp("encoder_attn"),
            )?,
            encoder_attn_layer_norm: F32LayerNorm::load(
                cfg.d_model,
                vb.pp("encoder_attn_layer_norm"),
            )?,
            fc1: candle_nn::linear(cfg.d_model, cfg.decoder_ffn_dim, vb.pp("fc1"))?,
            fc2: candle_nn::linear(cfg.decoder_ffn_dim, cfg.d_model, vb.pp("fc2"))?,
            final_layer_norm: F32LayerNorm::load(cfg.d_model, vb.pp("final_layer_norm"))?,
        })
    }

    fn forward(
        &self,
        x: &Tensor,
        encoder_hidden_states: &Tensor,
        self_kv: &mut Option<(Tensor, Tensor)>,
        cross_kv: &mut Option<(Tensor, Tensor)>,
        causal_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let residual = x;
        let h = self.self_attn_layer_norm.forward(x)?;
        let h = self
            .self_attn
            .forward_decoder_self(&h, self_kv, causal_mask)?;
        let x = (residual + h)?;

        let residual = &x;
        let h = self.encoder_attn_layer_norm.forward(&x)?;
        let h = self
            .encoder_attn
            .forward_decoder_cross(&h, encoder_hidden_states, cross_kv)?;
        let x = (residual + h)?;

        let residual = &x;
        let h = self.final_layer_norm.forward(&x)?;
        let h = self.fc1.forward(&h)?.gelu_erf()?;
        let h = self.fc2.forward(&h)?;
        Ok((residual + h)?)
    }
}

/// Per-chunk decoder KV cache holding both causal self-attention history and
/// single-shot encoder cross-attention projections.
pub(crate) struct DecoderCache {
    self_kv: Vec<Option<(Tensor, Tensor)>>,
    cross_kv: Vec<Option<(Tensor, Tensor)>>,
    past_len: usize,
}

impl DecoderCache {
    pub(crate) fn new(decoder_layers: usize) -> Self {
        Self {
            self_kv: vec![None; decoder_layers],
            cross_kv: vec![None; decoder_layers],
            past_len: 0,
        }
    }

    pub(crate) fn past_len(&self) -> usize {
        self.past_len
    }
}

pub(crate) struct AudioEncoder {
    conv1: Conv1d,
    conv2: Conv1d,
    embed_positions: Tensor,
    layers: Vec<EncoderBlock>,
    layer_norm: F32LayerNorm,
    compute_dtype: DType,
}

impl AudioEncoder {
    fn load(cfg: &WhisperConfig, vb: VarBuilder<'_>, compute_dtype: DType) -> Result<Self> {
        // Keep the 2-layer audio conv stem in F32 for backend portability (Metal/CUDA/CPU).
        let vb_conv = vb.to_dtype(DType::F32);
        let conv1 = candle_nn::conv1d(
            cfg.num_mel_bins,
            cfg.d_model,
            3,
            Conv1dConfig {
                padding: 1,
                stride: 1,
                ..Default::default()
            },
            vb_conv.pp("conv1"),
        )
        .context("load encoder.conv1")?;
        let conv2 = candle_nn::conv1d(
            cfg.d_model,
            cfg.d_model,
            3,
            Conv1dConfig {
                padding: 1,
                stride: 2,
                ..Default::default()
            },
            vb_conv.pp("conv2"),
        )
        .context("load encoder.conv2")?;
        let embed_positions = vb
            .pp("embed_positions")
            .get((cfg.max_source_positions, cfg.d_model), "weight")
            .context("load encoder.embed_positions.weight")?;
        let mut layers = Vec::with_capacity(cfg.encoder_layers);
        for index in 0..cfg.encoder_layers {
            layers.push(
                EncoderBlock::load(cfg, vb.pp(format!("layers.{index}")))
                    .with_context(|| format!("load encoder.layers.{index}"))?,
            );
        }
        let layer_norm =
            F32LayerNorm::load(cfg.d_model, vb.pp("layer_norm")).context("load encoder.ln")?;
        Ok(Self {
            conv1,
            conv2,
            embed_positions,
            layers,
            layer_norm,
            compute_dtype,
        })
    }

    /// Encode a `[1, num_mel_bins, frames]` F32 mel spectrogram into `[1, frames/2, d_model]`.
    pub(crate) fn forward(&self, mel: &Tensor) -> Result<Tensor> {
        let mel_f32 = if mel.dtype() == DType::F32 {
            mel.clone()
        } else {
            mel.to_dtype(DType::F32)?
        };
        let x = self.conv1.forward(&mel_f32)?.gelu_erf()?;
        let x = self.conv2.forward(&x)?.gelu_erf()?;
        let x = x.transpose(1, 2)?.contiguous()?;
        let x = if x.dtype() == self.compute_dtype {
            x
        } else {
            x.to_dtype(self.compute_dtype)?
        };
        let seq_len = x.dim(1)?;
        let pos = self.embed_positions.narrow(0, 0, seq_len)?;
        let mut x = x.broadcast_add(&pos)?;
        for layer in &self.layers {
            x = layer.forward(&x)?;
        }
        self.layer_norm.forward(&x)
    }
}

pub(crate) struct TextDecoder {
    embed_tokens: Embedding,
    embed_tokens_t: Tensor,
    embed_positions: Tensor,
    layers: Vec<DecoderBlock>,
    layer_norm: F32LayerNorm,
    embed_scale: Option<f64>,
    max_target_positions: usize,
    device: Device,
}

impl TextDecoder {
    fn load(cfg: &WhisperConfig, vb: VarBuilder<'_>) -> Result<Self> {
        let embed_weight = vb
            .pp("embed_tokens")
            .get((cfg.vocab_size, cfg.d_model), "weight")
            .context("load decoder.embed_tokens.weight")?;
        let embed_tokens_t = embed_weight.t()?.contiguous()?;
        let embed_tokens = Embedding::new(embed_weight, cfg.d_model);
        let embed_positions = vb
            .pp("embed_positions")
            .get((cfg.max_target_positions, cfg.d_model), "weight")
            .context("load decoder.embed_positions.weight")?;
        let mut layers = Vec::with_capacity(cfg.decoder_layers);
        for index in 0..cfg.decoder_layers {
            layers.push(
                DecoderBlock::load(cfg, vb.pp(format!("layers.{index}")))
                    .with_context(|| format!("load decoder.layers.{index}"))?,
            );
        }
        let layer_norm =
            F32LayerNorm::load(cfg.d_model, vb.pp("layer_norm")).context("load decoder.ln")?;
        let embed_scale = cfg.scale_embedding.then(|| (cfg.d_model as f64).sqrt());
        Ok(Self {
            embed_tokens,
            embed_tokens_t,
            embed_positions,
            layers,
            layer_norm,
            embed_scale,
            max_target_positions: cfg.max_target_positions,
            device: vb.device().clone(),
        })
    }

    pub(crate) fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Run one or more decoder tokens, advancing `cache` and returning F32 logits `[vocab_size]`
    /// for the final supplied token.
    pub(crate) fn forward_last_logits(
        &self,
        tokens: &[u32],
        encoder_hidden_states: &Tensor,
        cache: &mut DecoderCache,
    ) -> Result<Vec<f32>> {
        ensure!(
            !tokens.is_empty(),
            "Whisper decoder requires at least 1 token"
        );
        let past_len = cache.past_len;
        let q_len = tokens.len();
        ensure!(
            past_len + q_len <= self.max_target_positions,
            "Whisper decoder target length {} exceeds max_target_positions {}",
            past_len + q_len,
            self.max_target_positions
        );

        let token_tensor = Tensor::new(tokens, &self.device)?.unsqueeze(0)?;
        let mut x = self.embed_tokens.forward(&token_tensor)?;
        if let Some(scale) = self.embed_scale {
            x = (x * scale)?;
        }
        let pos = self.embed_positions.narrow(0, past_len, q_len)?;
        x = x.broadcast_add(&pos)?;

        let causal_mask = if q_len > 1 {
            Some(build_causal_mask(q_len, past_len, &self.device)?)
        } else {
            None
        };

        for (index, layer) in self.layers.iter().enumerate() {
            x = layer.forward(
                &x,
                encoder_hidden_states,
                &mut cache.self_kv[index],
                &mut cache.cross_kv[index],
                causal_mask.as_ref(),
            )?;
        }
        cache.past_len += q_len;

        let hidden = self.layer_norm.forward(&x)?;
        // Project only the final token position `[1, d_model] @ [d_model, vocab_size]`.
        let last_hidden = hidden.i((0, q_len - 1))?.unsqueeze(0)?;
        let logits = last_hidden
            .matmul(&self.embed_tokens_t)?
            .squeeze(0)?
            .to_dtype(DType::F32)?;
        Ok(logits.to_vec1::<f32>()?)
    }
}

fn build_causal_mask(q_len: usize, past_len: usize, device: &Device) -> Result<Tensor> {
    let total_len = past_len + q_len;
    let mut data = vec![0.0_f32; q_len * total_len];
    for row in 0..q_len {
        let max_visible = past_len + row;
        for col in (max_visible + 1)..total_len {
            data[row * total_len + col] = f32::NEG_INFINITY;
        }
    }
    Ok(Tensor::from_vec(data, (1, 1, q_len, total_len), device)?)
}

/// Complete Whisper encoder-decoder model ready for inference.
pub(crate) struct WhisperModel {
    pub(crate) config: WhisperConfig,
    pub(crate) encoder: AudioEncoder,
    pub(crate) decoder: TextDecoder,
}

impl WhisperModel {
    pub(crate) fn load(
        config: WhisperConfig,
        vb: VarBuilder<'_>,
        compute_dtype: DType,
    ) -> Result<Self> {
        config.validate()?;
        let root = vb.pp("model");
        let encoder = AudioEncoder::load(&config, root.pp("encoder"), compute_dtype)?;
        let decoder = TextDecoder::load(&config, root.pp("decoder"))?;
        Ok(Self {
            config,
            encoder,
            decoder,
        })
    }
}
