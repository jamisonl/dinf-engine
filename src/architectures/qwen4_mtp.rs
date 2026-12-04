//! Qwen4 official Multi-Token Prediction (MTP) speculative draft model.
//!
//! Architectural reference: `ggml-org/llama.cpp/src/models/qwen4exp.cpp` (`graph_mtp`).
//!
//! Qwen4-35B-A3B ships an official 1-layer full-attention QSA + MoE MTP block
//! (`blk.40.*`, packaged as sidecars `mtp-Qwen4-35B-A3B-{Q4_K_M,Q8_0,BF16}.gguf`
//! in `ggml-org/Qwen4-35B-A3B-GGUF`). Because the target `Qwen4ExpStage` already
//! holds `token_embd.weight` and `output.weight` in RAM/VRAM, this drafter loads
//! only `blk.{mtp_il}.*` (~575 MB resident in Q4_K_M) and reuses the target's
//! embeddings and output head via [`ModelArchitecture::speculative_embed_normed`]
//! and [`ModelArchitecture::speculative_output_head`].

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use candle_core::quantized::gguf_file;
use candle_core::{DType, Device, Tensor};

use super::dspark::{DraftProposal, DraftSampling};
use super::qwen4exp::{
    HcMixModule, ImRopeConfig, QsaAttentionBlock, QsaLayerCache, Qwen4Linear, Qwen4MoeFfn,
    grouped_rms_norm, hc_combine, hc_combine_and_norm, load_f32_tensor, load_qmatmul,
    resolve_axis_positions, rms_norm_f32,
};
use super::{ModelArchitecture, copy_persistent_tensor};
use crate::gguf_loader::parse_gguf_metadata;

/// Default speculative block size: 1 anchor + 3 drafted tokens
/// (matching `ggml-org`'s `--spec-draft-n-max 3` recommendation).
const DEFAULT_MTP_BLOCK_SIZE: usize = 4;

/// Identify a Qwen4 MTP GGUF (`general.architecture == "qwen4exp"` carrying a
/// `blk.*.nextn.eh_proj.weight` tensor).
pub(crate) fn is_qwen4_mtp(content: &gguf_file::Content) -> bool {
    let arch = content
        .metadata
        .get("general.architecture")
        .and_then(|v| v.to_string().ok())
        .map(String::as_str);
    arch == Some("qwen4exp")
        && content
            .tensor_infos
            .keys()
            .any(|name| name.ends_with(".nextn.eh_proj.weight"))
}

/// Locate the 0-based physical block index of the single Qwen4 MTP layer.
fn find_mtp_block_index(content: &gguf_file::Content) -> Result<usize> {
    let mut found: Vec<usize> = content
        .tensor_infos
        .keys()
        .filter_map(|name| {
            let rest = name.strip_prefix("blk.")?;
            let (idx_str, suffix) = rest.split_once('.')?;
            (suffix == "nextn.eh_proj.weight").then(|| idx_str.parse::<usize>().ok())?
        })
        .collect();
    found.sort_unstable();
    found.dedup();
    anyhow::ensure!(
        found.len() == 1,
        "expected exactly one Qwen4 MTP block (`blk.*.nextn.eh_proj.weight`), found {:?}",
        found
    );
    Ok(found[0])
}

/// Cached step-0 MTP QSA state from the most recent `draft_with_sampling` call,
/// reusable directly by `inject` at the matching `start_pos` without recomputing
/// row 0 `(emb(anchor), pending_h)`.
struct MtpStep0Reuse {
    start_pos: usize,
    qsa: Option<QsaLayerCache>,
}

/// Per-request Qwen4 MTP speculative cache.
pub(crate) struct Qwen4MtpCache {
    /// 1-layer QSA attention KV + k-pool indexer state covering MTP positions
    /// `0 .. target_position.saturating_sub(1)`.
    qsa: Option<QsaLayerCache>,
    /// Last committed trunk wide residual `[1, hc * hidden]` at position
    /// `target_position - 1`, waiting to be paired with token `target_position`.
    pending_h: Option<Tensor>,
    /// Next target token position expected by `inject` / `draft`.
    target_position: usize,
    /// Optional step-0 QSA cache captured during `draft_with_sampling` at
    /// `target_position`, consumed by the subsequent `inject` at the same position.
    step0_reuse: Mutex<Option<MtpStep0Reuse>>,
}

impl Clone for Qwen4MtpCache {
    fn clone(&self) -> Self {
        Self {
            qsa: self.qsa.as_ref().map(QsaLayerCache::checkpoint),
            pending_h: self.pending_h.clone(),
            target_position: self.target_position,
            step0_reuse: Mutex::new(None),
        }
    }
}

impl Qwen4MtpCache {
    fn new() -> Self {
        Self {
            qsa: None,
            pending_h: None,
            target_position: 0,
            step0_reuse: Mutex::new(None),
        }
    }

    pub(crate) fn fork(&self) -> Result<Self> {
        Ok(Self {
            qsa: self.qsa.as_ref().map(QsaLayerCache::fork).transpose()?,
            pending_h: self
                .pending_h
                .as_ref()
                .map(copy_persistent_tensor)
                .transpose()?,
            target_position: self.target_position,
            step0_reuse: Mutex::new(None),
        })
    }

    pub(crate) fn live_bytes(&self) -> usize {
        let qsa_bytes = self.qsa.as_ref().map_or(0, QsaLayerCache::bytes);
        let h_bytes = self
            .pending_h
            .as_ref()
            .map_or(0, |t| t.elem_count() * t.dtype().size_in_bytes());
        qsa_bytes + h_bytes
    }

    pub(crate) fn clear(&mut self) {
        self.qsa = None;
        self.pending_h = None;
        self.target_position = 0;
        if let Ok(mut slot) = self.step0_reuse.lock() {
            *slot = None;
        }
    }

    pub(crate) fn next_position(&self) -> usize {
        self.target_position
    }
}

/// Official 1-layer Qwen4 Multi-Token Prediction (MTP) drafter.
pub(crate) struct Qwen4MtpDraft {
    enorm: Tensor,        // [hidden] F32
    hnorm: Tensor,        // [hc, hidden] F32
    eh_proj: Qwen4Linear, // [hidden, 2 * hidden]
    hc_attn: HcMixModule,
    attn: QsaAttentionBlock,
    hc_ffn: HcMixModule,
    ffn: Qwen4MoeFfn,
    hc_head: HcMixModule,
    hc_count: usize,
    hidden_dim: usize,
    eps: f64,
    context_length: usize,
    kv_bytes_per_token: usize,
    /// `[target_num_layers, target_num_layers + 1]`:
    /// captures `(trunk_res_hc [T, hc*hidden], inp_embd [T, hidden])`.
    target_layers: [usize; 2],
}

impl Qwen4MtpDraft {
    pub(crate) fn from_gguf(
        path: &Path,
        device: &Device,
        target: &dyn ModelArchitecture,
    ) -> Result<Self> {
        anyhow::ensure!(
            target.family() == "qwen4exp",
            "Qwen4 MTP draft requires a qwen4exp target, got {}",
            target.family()
        );
        let mut file = File::open(path)
            .with_context(|| format!("failed to open Qwen4 MTP GGUF: {}", path.display()))?;
        crate::gguf_limits::validate_gguf_header_budget(&mut file)
            .with_context(|| format!("invalid Qwen4 MTP GGUF header: {}", path.display()))?;
        let content = gguf_file::Content::read(&mut file)
            .with_context(|| format!("failed to parse Qwen4 MTP GGUF: {}", path.display()))?;
        anyhow::ensure!(
            is_qwen4_mtp(&content),
            "{} is not a Qwen4 MTP GGUF",
            path.display()
        );

        let md = parse_gguf_metadata(&content.metadata)?;
        let q4 = md
            .qwen4exp
            .as_ref()
            .context("Qwen4 MTP GGUF is missing qwen4exp metadata")?;
        anyhow::ensure!(
            md.hidden_dim == target.hidden_dim(),
            "Qwen4 MTP hidden_dim ({}) does not match target ({})",
            md.hidden_dim,
            target.hidden_dim()
        );

        let mtp_il = find_mtp_block_index(&content)?;
        let prefix = format!("blk.{mtp_il}.");

        // Load only the MTP block tensors (`blk.{mtp_il}.*`), skipping `token_embd`
        // and `output` because we share them directly from the target stage.
        let names: Vec<String> = content
            .tensor_infos
            .keys()
            .filter(|name| name.starts_with(&prefix))
            .cloned()
            .collect();
        let mut tensors: HashMap<String, Arc<candle_core::quantized::QTensor>> =
            HashMap::with_capacity(names.len());
        for name in names {
            let load_on_cpu = device.is_metal()
                && (name.contains("_exps.")
                    || content.tensor_infos.get(&name).is_some_and(|info| {
                        info.ggml_dtype == candle_core::quantized::GgmlDType::BF16
                            && info.shape.rank() == 2
                    }));
            let load_device = if load_on_cpu { &Device::Cpu } else { device };
            let qt = content
                .tensor(&mut file, &name, load_device)
                .with_context(|| format!("failed to load Qwen4 MTP tensor '{name}'"))?;
            tensors.insert(name, Arc::new(qt));
        }

        let hc = q4.hc_count;
        let hc_lr = q4.hc_low_rank;
        let hidden = md.hidden_dim;
        let eps = md.rms_norm_eps;

        let enorm = load_f32_tensor(
            &mut tensors,
            &format!("blk.{mtp_il}.nextn.enorm.weight"),
            device,
        )?
        .reshape((hidden,))?;
        let hnorm = load_f32_tensor(
            &mut tensors,
            &format!("blk.{mtp_il}.nextn.hnorm.weight"),
            device,
        )?
        .reshape((hc, hidden))?;
        let eh_proj = load_qmatmul(
            &mut tensors,
            &format!("blk.{mtp_il}.nextn.eh_proj.weight"),
            device,
        )?;

        let hc_attn = HcMixModule::load(
            &mut tensors,
            &format!("blk.{mtp_il}.hc_attn_norm.weight"),
            Some(&format!("blk.{mtp_il}.hc_attn_down_inject.weight")),
            &format!("blk.{mtp_il}.hc_attn_down.weight"),
            Some(&format!("blk.{mtp_il}.hc_attn_inject.weight")),
            &format!("blk.{mtp_il}.hc_attn_up.weight"),
            hc,
            hc_lr,
            hidden,
            eps,
            device,
        )?;

        let rope_dims = if md.rope_dimension_count > 0 {
            md.rope_dimension_count
        } else {
            md.head_dim
        };
        let rope = ImRopeConfig::new(rope_dims, md.rope_theta, &md.rope_dimension_sections)?;
        let compress_ratio = md
            .compress_ratios
            .get(mtp_il)
            .copied()
            .unwrap_or(q4.indexer_kpool);
        let attn =
            QsaAttentionBlock::load(&mut tensors, mtp_il, &md, q4, compress_ratio, rope, device)?;

        let hc_ffn = HcMixModule::load(
            &mut tensors,
            &format!("blk.{mtp_il}.hc_ffn_norm.weight"),
            Some(&format!("blk.{mtp_il}.hc_ffn_down_inject.weight")),
            &format!("blk.{mtp_il}.hc_ffn_down.weight"),
            Some(&format!("blk.{mtp_il}.hc_ffn_inject.weight")),
            &format!("blk.{mtp_il}.hc_ffn_up.weight"),
            hc,
            hc_lr,
            hidden,
            eps,
            device,
        )?;

        let ffn = Qwen4MoeFfn::load(&mut tensors, mtp_il, &md, device)?;

        let hc_head = HcMixModule::load(
            &mut tensors,
            &format!("blk.{mtp_il}.nextn.hc_head_norm.weight"),
            None,
            &format!("blk.{mtp_il}.nextn.hc_head_down.weight"),
            None,
            &format!("blk.{mtp_il}.nextn.hc_head_up.weight"),
            hc,
            hc_lr,
            hidden,
            eps,
            device,
        )?;

        let kv_per_tok = 2 * md.num_kv_heads * md.head_dim * 2
            + if compress_ratio > 0 {
                md.indexer_head_dim * 2 * 2
            } else {
                0
            };
        let n_target_layers = target.layer_count();

        Ok(Self {
            enorm,
            hnorm,
            eh_proj,
            hc_attn,
            attn,
            hc_ffn,
            ffn,
            hc_head,
            hc_count: hc,
            hidden_dim: hidden,
            eps,
            context_length: md.context_length,
            kv_bytes_per_token: kv_per_tok,
            target_layers: [n_target_layers, n_target_layers + 1],
        })
    }

    pub(crate) fn target_layers(&self) -> &[usize] {
        &self.target_layers
    }

    pub(crate) fn block_size(&self) -> usize {
        DEFAULT_MTP_BLOCK_SIZE
    }

    pub(crate) fn context_length(&self) -> usize {
        self.context_length
    }

    pub(crate) fn full_layer_bytes_per_token(&self) -> usize {
        self.kv_bytes_per_token
    }

    pub(crate) fn new_cache(&self) -> Qwen4MtpCache {
        Qwen4MtpCache::new()
    }

    /// Run the single MTP QSA+MoE block on `T` `(tok_embd, h)` pairs at MTP
    /// positions `mtp_start_pos .. mtp_start_pos + T`.
    ///
    /// Returns `(next_h [T, hc * hidden], optional head_mixed [T, hidden])`.
    fn run_block(
        &self,
        qsa_cache: &mut Option<QsaLayerCache>,
        tok_embd: &Tensor, // [T, hidden]
        h: &Tensor,        // [T, hc * hidden]
        mtp_start_pos: usize,
        compute_head: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let (t, hidden) = tok_embd.dims2()?;
        anyhow::ensure!(
            hidden == self.hidden_dim && h.dims2()? == (t, self.hc_count * self.hidden_dim),
            "Qwen4 MTP input shape mismatch: embd={:?}, h={:?}",
            tok_embd.dims(),
            h.dims()
        );

        let h_3d = h.reshape((t, self.hc_count, self.hidden_dim))?;
        let h_norm = grouped_rms_norm(&h_3d, &self.hnorm, self.eps)?; // [T, hc, hidden]
        let e_norm = rms_norm_f32(tok_embd, &self.enorm, self.eps)?
            .unsqueeze(1)?
            .broadcast_as((t, self.hc_count, self.hidden_dim))?
            .contiguous()?; // [T, hc, hidden]

        // [e_norm ; h_norm] per HC stream -> eh_proj -> [T, hc, hidden]
        let eh_cat = Tensor::cat(&[&e_norm, &h_norm], 2)?
            .reshape((t * self.hc_count, 2 * self.hidden_dim))?;
        let res_hc = self
            .eh_proj
            .forward(&eh_cat)?
            .reshape((t, self.hc_count, self.hidden_dim))?;

        let axis_positions = resolve_axis_positions(mtp_start_pos, t, None)?;
        let (attn_in, attn_inj) = self.hc_attn.forward(&res_hc)?;
        let attn_inj = attn_inj.context("MTP missing HC attention inject weights")?;
        let attn_out = self
            .attn
            .forward(&attn_in, qsa_cache, &axis_positions, None, false)?;
        let (res_after_attn, ffn_xn) =
            hc_combine_and_norm(&res_hc, &attn_out, &attn_inj, &self.hc_ffn)?;

        let (ffn_in, ffn_inj) = self.hc_ffn.forward_normed(&ffn_xn)?;
        let ffn_inj = ffn_inj.context("MTP missing HC FFN inject weights")?;
        let ffn_out = self.ffn.forward(&ffn_in)?;
        let (res_hc, head) = if compute_head {
            let (res_final, head_xn) =
                hc_combine_and_norm(&res_after_attn, &ffn_out, &ffn_inj, &self.hc_head)?;
            let (mixed, _) = self.hc_head.forward_normed(&head_xn)?;
            (res_final, Some(mixed))
        } else {
            (hc_combine(&res_after_attn, &ffn_out, &ffn_inj)?, None)
        };

        let next_h = res_hc.reshape((t, self.hc_count * self.hidden_dim))?;
        Ok((next_h, head))
    }

    /// Feed committed target rows `[h, inp_embd]` at `start_pos` into MTP's cache.
    pub(crate) fn inject(
        &self,
        cache: &mut Qwen4MtpCache,
        features: &[Tensor],
        start_pos: usize,
    ) -> Result<()> {
        anyhow::ensure!(
            features.len() == 2,
            "Qwen4 MTP inject expects 2 feature tensors ([res_hc, inp_embd]), got {}",
            features.len()
        );
        anyhow::ensure!(
            start_pos == cache.target_position,
            "Qwen4 MTP cache position {} != target start_pos {start_pos}",
            cache.target_position
        );
        let h = &features[0];
        let e = &features[1];
        let t = h.dim(0)?;
        anyhow::ensure!(
            t > 0 && e.dim(0)? == t,
            "Qwen4 MTP inject empty or mismatched rows"
        );

        let step0_reuse = cache
            .step0_reuse
            .lock()
            .ok()
            .and_then(|mut slot| slot.take());

        if start_pos == 0 {
            if t > 1 {
                let e_in = e.narrow(0, 1, t - 1)?.contiguous()?;
                let h_in = h.narrow(0, 0, t - 1)?.contiguous()?;
                self.run_block(&mut cache.qsa, &e_in, &h_in, 0, false)?;
            }
        } else if let Some(reuse) = step0_reuse
            && reuse.start_pos == start_pos
        {
            // Row 0 `(e[0], prev_h)` at `start_pos - 1` was already computed in
            // step 0 of `draft_with_sampling`; adopt its QSA state directly and
            // only advance the remaining `t - 1` accepted rows (0 work when t == 1!).
            cache.qsa = reuse.qsa;
            if let Some(qsa) = cache.qsa.as_mut() {
                qsa.reset_unique_owner();
            }
            if t > 1 {
                let e_rem = e.narrow(0, 1, t - 1)?.contiguous()?;
                let h_rem = h.narrow(0, 0, t - 1)?.contiguous()?;
                self.run_block(&mut cache.qsa, &e_rem, &h_rem, start_pos, false)?;
            }
        } else {
            let prev_h = cache
                .pending_h
                .as_ref()
                .context("Qwen4 MTP missing pending hidden state from previous step")?;
            let h_in = if t == 1 {
                prev_h.clone()
            } else {
                Tensor::cat(&[prev_h, &h.narrow(0, 0, t - 1)?], 0)?.contiguous()?
            };
            let e_in = e.contiguous()?;
            self.run_block(&mut cache.qsa, &e_in, &h_in, start_pos - 1, false)?;
        }

        cache.pending_h = Some(h.narrow(0, t - 1, 1)?.contiguous()?);
        cache.target_position = start_pos + t;
        Ok(())
    }

    /// Autoregressively propose up to `block_size - 1` tokens after `anchor`,
    /// dynamically trimming uncertain follow-on steps on Metal using exact
    /// top-1 softmax confidence so uncertain tokens verify cheaply (`T=2`)
    /// while high-confidence runs commit 2–3 drafted tokens per pass.
    pub(crate) fn draft_with_sampling(
        &self,
        cache: &Qwen4MtpCache,
        anchor: u32,
        start_pos: usize,
        block_size: usize,
        target: &dyn ModelArchitecture,
        _sampling: Option<&DraftSampling>,
    ) -> Result<DraftProposal> {
        anyhow::ensure!(
            block_size >= 2,
            "Qwen4 MTP draft requires block_size >= 2, got {block_size}"
        );
        anyhow::ensure!(
            start_pos == cache.target_position && start_pos > 0,
            "Qwen4 MTP draft position {start_pos} misaligned with cache position {}",
            cache.target_position
        );
        let n_draft = block_size - 1;
        let mut working_qsa = cache.qsa.as_ref().map(QsaLayerCache::checkpoint);
        let mut cur_h = cache
            .pending_h
            .as_ref()
            .context("Qwen4 MTP draft missing pending target hidden state")?
            .clone();
        let mut mtp_pos = start_pos - 1;

        // Metal fast path: GPU-side argmax+prob for adaptive confidence trimming
        // and step-0 QSA state reuse for `inject`.
        #[cfg(target_os = "macos")]
        if cur_h.device().is_metal()
            && let Some(shared) = target.speculative_shared_weights()
            && shared.token_embedding.device().same_device(cur_h.device())
        {
            const CONTINUE_THRESHOLD: f32 = 0.62;
            const KEEP_THRESHOLD: f32 = 0.45;
            let conf_trim = n_draft > 1;

            let device = cur_h.device().clone();
            let mut cur_tok_gpu = Tensor::new(&[anchor], &device)?;
            let mut proposed = Vec::with_capacity(n_draft);
            let mut cum_prob = 1.0f32;

            for step in 0..n_draft {
                let emb = shared.token_embedding.embedding(&cur_tok_gpu)?; // [1, hidden]
                let (next_h, head_mixed) =
                    self.run_block(&mut working_qsa, &emb, &cur_h, mtp_pos, true)?;
                if step == 0
                    && let Ok(mut slot) = cache.step0_reuse.lock()
                {
                    *slot = Some(MtpStep0Reuse {
                        start_pos,
                        qsa: working_qsa.as_ref().map(QsaLayerCache::checkpoint),
                    });
                }
                let head_mixed = head_mixed.expect("compute_head=true");
                let logits = shared
                    .output
                    .forward(&head_mixed)?
                    .to_dtype(DType::F32)?
                    .squeeze(0)?;

                if conf_trim {
                    let (next_tok, prob) = super::qwen4_metal::argmax_prob_f32(&logits)?;
                    cum_prob *= prob;
                    if step == 0 {
                        proposed.push(next_tok);
                        if cum_prob < CONTINUE_THRESHOLD {
                            break;
                        }
                    } else {
                        if cum_prob < KEEP_THRESHOLD {
                            break;
                        }
                        proposed.push(next_tok);
                        if cum_prob < CONTINUE_THRESHOLD {
                            break;
                        }
                    }
                    cur_tok_gpu = Tensor::new(&[next_tok], &device)?;
                } else {
                    let next_tok_gpu = logits.argmax(0)?.reshape((1,))?;
                    let next_tok = next_tok_gpu.to_vec1::<u32>()?[0];
                    proposed.push(next_tok);
                    cur_tok_gpu = next_tok_gpu;
                }
                cur_h = next_h;
                mtp_pos += 1;
            }
            return Ok(DraftProposal {
                tokens: proposed,
                distributions: None,
            });
        }

        let mut cur_tok = anchor;
        let mut proposed = Vec::with_capacity(n_draft);
        for step in 0..n_draft {
            let emb = target.speculative_embed_normed(&[cur_tok])?; // [1, hidden]
            let (next_h, head_mixed) =
                self.run_block(&mut working_qsa, &emb, &cur_h, mtp_pos, true)?;
            if step == 0
                && let Ok(mut slot) = cache.step0_reuse.lock()
            {
                *slot = Some(MtpStep0Reuse {
                    start_pos,
                    qsa: working_qsa.as_ref().map(QsaLayerCache::checkpoint),
                });
            }
            let head_mixed = head_mixed.expect("compute_head=true");
            let logits = target
                .speculative_output_head(&head_mixed)?
                .to_dtype(DType::F32)?
                .squeeze(0)?;
            let next_tok = argmax_token(&logits)?;
            proposed.push(next_tok);
            cur_tok = next_tok;
            cur_h = next_h;
            mtp_pos += 1;
        }

        Ok(DraftProposal {
            tokens: proposed,
            distributions: None,
        })
    }
}

fn argmax_token(logits: &Tensor) -> Result<u32> {
    let flat = logits.flatten_all()?;
    anyhow::ensure!(flat.elem_count() > 0, "MTP logits tensor is empty");
    if !flat.device().is_cpu() {
        return flat.argmax(0)?.to_scalar::<u32>().map_err(Into::into);
    }
    let values = flat.to_vec1::<f32>()?;
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in values.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    Ok(best_idx as u32)
}
