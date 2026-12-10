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
#[cfg(target_os = "macos")]
use super::qwen4exp::HcCombineTarget;
use super::qwen4exp::{
    BlockOrHcOut, HcMixModule, ImRopeConfig, QsaAttentionBlock, QsaExportedTensors, QsaLayerCache,
    Qwen4Linear, Qwen4MoeFfn, grouped_rms_norm, hc_combine, hc_combine_and_norm, load_f32_tensor,
    load_qmatmul, resolve_axis_positions, rms_norm_f32,
};
use super::{ModelArchitecture, MropePositionIds, copy_persistent_tensor};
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
/// reusable directly by `inject` at the matching `(start_pos, anchor, step0_pos)`
/// without recomputing row 0 `(emb(anchor), pending_h)`.
struct MtpStep0Reuse {
    start_pos: usize,
    anchor: u32,
    step0_pos: [u32; 3],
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
    /// 3-axis M-RoPE coordinates of `pending_h` (at target logical position
    /// `target_position - 1`).
    pending_pos: Option<[u32; 3]>,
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
            pending_pos: self.pending_pos,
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
            pending_pos: None,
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
            pending_pos: self.pending_pos,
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
        self.pending_pos = None;
        self.target_position = 0;
        if let Ok(mut slot) = self.step0_reuse.lock() {
            *slot = None;
        }
    }

    pub(crate) fn clear_pending_reuse(&mut self) {
        if let Ok(mut slot) = self.step0_reuse.lock() {
            *slot = None;
        }
    }

    pub(crate) fn next_position(&self) -> usize {
        self.target_position
    }

    #[cfg(test)]
    pub(crate) fn qsa_k_tensor_id(&self) -> Option<candle_core::TensorId> {
        self.qsa.as_ref().map(QsaLayerCache::kv_k_id)
    }

    pub(crate) fn export_tensors(
        &self,
    ) -> Result<(usize, Option<QsaExportedTensors>, Option<Tensor>)> {
        let qsa = self
            .qsa
            .as_ref()
            .map(QsaLayerCache::export_disk_tensors)
            .transpose()?;
        Ok((self.target_position, qsa, self.pending_h.clone()))
    }

    pub(crate) fn import_tensors(
        position: usize,
        qsa: Option<QsaExportedTensors>,
        pending_h: Option<Tensor>,
        mrope_positions: Option<&MropePositionIds>,
    ) -> Result<Self> {
        let qsa = match qsa {
            Some(exported) => {
                let restored = QsaLayerCache::import_disk_tensors(
                    exported.kpool,
                    exported.kv.0,
                    exported.kv.1,
                    exported.idx_pooled_k,
                    exported.idx_tail_k,
                    mrope_positions,
                )?;
                let expected = position.saturating_sub(1);
                anyhow::ensure!(
                    restored.len() == expected,
                    "Qwen4 MTP disk restore KV len {} != expected {expected}",
                    restored.len()
                );
                Some(restored)
            }
            None => None,
        };
        let pending_h = pending_h.as_ref().map(copy_persistent_tensor).transpose()?;
        let pending_pos = if position > 0 {
            if let Some(mrope) = mrope_positions {
                anyhow::ensure!(
                    mrope.len() >= position,
                    "Qwen4 MTP disk restore M-RoPE schedule length {} < position {position}",
                    mrope.len()
                );
                let [t, h, w] = mrope.axes();
                Some([t[position - 1], h[position - 1], w[position - 1]])
            } else {
                let p = u32::try_from(position - 1)
                    .context("Qwen4 MTP disk restore position exceeds u32")?;
                Some([p, p, p])
            }
        } else {
            None
        };
        Ok(Self {
            qsa,
            pending_h,
            pending_pos,
            target_position: position,
            step0_reuse: Mutex::new(None),
        })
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

    /// Run the single MTP QSA+MoE block on `T` `(tok_embd, h)` pairs at the
    /// caller-supplied 3-axis M-RoPE positions `axis_positions`.
    ///
    /// Returns `(next_h [T, hc * hidden], optional head_mixed [T, hidden])`.
    fn run_block(
        &self,
        qsa_cache: &mut Option<QsaLayerCache>,
        tok_embd: &Tensor, // [T, hidden]
        h: &Tensor,        // [T, hc * hidden]
        axis_positions: &[[u32; 3]],
        compute_head: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let (t, hidden) = tok_embd.dims2()?;
        anyhow::ensure!(
            hidden == self.hidden_dim
                && h.dims2()? == (t, self.hc_count * self.hidden_dim)
                && axis_positions.len() == t,
            "Qwen4 MTP input shape mismatch: embd={:?}, h={:?}, positions={}",
            tok_embd.dims(),
            h.dims(),
            axis_positions.len()
        );

        #[cfg(target_os = "macos")]
        let eh_cat = if tok_embd.device().is_metal() && self.hidden_dim.is_multiple_of(4) {
            super::qwen4_metal::mtp_eh_norm_cat_f32(
                tok_embd,
                &self.enorm,
                h,
                &self.hnorm,
                self.eps as f32,
            )?
        } else {
            let h_3d = h.reshape((t, self.hc_count, self.hidden_dim))?;
            let h_norm = grouped_rms_norm(&h_3d, &self.hnorm, self.eps)?; // [T, hc, hidden]
            let e_norm = rms_norm_f32(tok_embd, &self.enorm, self.eps)?
                .unsqueeze(1)?
                .broadcast_as((t, self.hc_count, self.hidden_dim))?
                .contiguous()?; // [T, hc, hidden]
            Tensor::cat(&[&e_norm, &h_norm], 2)?
                .reshape((t * self.hc_count, 2 * self.hidden_dim))?
        };
        #[cfg(not(target_os = "macos"))]
        let eh_cat = {
            let h_3d = h.reshape((t, self.hc_count, self.hidden_dim))?;
            let h_norm = grouped_rms_norm(&h_3d, &self.hnorm, self.eps)?; // [T, hc, hidden]
            let e_norm = rms_norm_f32(tok_embd, &self.enorm, self.eps)?
                .unsqueeze(1)?
                .broadcast_as((t, self.hc_count, self.hidden_dim))?
                .contiguous()?; // [T, hc, hidden]
            Tensor::cat(&[&e_norm, &h_norm], 2)?
                .reshape((t * self.hc_count, 2 * self.hidden_dim))?
        };
        let res_hc = self
            .eh_proj
            .forward(&eh_cat)?
            .reshape((t, self.hc_count, self.hidden_dim))?;

        let (attn_in, attn_inj) = self.hc_attn.forward(&res_hc)?;
        let attn_inj = attn_inj.context("MTP missing HC attention inject weights")?;
        #[cfg(target_os = "macos")]
        let attn_hc_target = if attn_in.device().is_metal() {
            Some(HcCombineTarget {
                residual: &res_hc,
                inject: &attn_inj,
                want_part_sq: self.hc_ffn.can_fuse_from_part_sq(t),
            })
        } else {
            None
        };
        let (res_after_attn, ffn_in, ffn_inj) = match self.attn.forward_hc(
            &attn_in,
            qsa_cache,
            axis_positions,
            None,
            None,
            false,
            #[cfg(target_os = "macos")]
            attn_hc_target,
        )? {
            #[cfg(target_os = "macos")]
            BlockOrHcOut::Combined(new_res, Some(psq)) => {
                if let Some((mixed, inj)) = self.hc_ffn.try_forward_from_part_sq(&new_res, &psq)? {
                    (new_res, mixed, inj)
                } else {
                    let (mixed, inj) = self.hc_ffn.forward(&new_res)?;
                    (new_res, mixed, inj)
                }
            }
            #[cfg(target_os = "macos")]
            BlockOrHcOut::Combined(new_res, None) => {
                let (mixed, inj) = self.hc_ffn.forward(&new_res)?;
                (new_res, mixed, inj)
            }
            BlockOrHcOut::Dense(attn_out) => {
                let (res_after_attn, ffn_xn) =
                    hc_combine_and_norm(&res_hc, &attn_out, &attn_inj, &self.hc_ffn)?;
                let (mixed, inj) = self.hc_ffn.forward_normed(&ffn_xn)?;
                (res_after_attn, mixed, inj)
            }
        };
        let ffn_inj = ffn_inj.context("MTP missing HC FFN inject weights")?;
        #[cfg(target_os = "macos")]
        let ffn_hc_target = if ffn_in.device().is_metal() {
            Some(HcCombineTarget {
                residual: &res_after_attn,
                inject: &ffn_inj,
                want_part_sq: compute_head && self.hc_head.can_fuse_from_part_sq(t),
            })
        } else {
            None
        };
        let (res_hc, head) = match self.ffn.forward_for_hc_combine(
            &ffn_in,
            #[cfg(target_os = "macos")]
            ffn_hc_target,
        )? {
            #[cfg(target_os = "macos")]
            BlockOrHcOut::Combined(res_final, Some(psq)) if compute_head => {
                let mixed = if let Some((m, _)) =
                    self.hc_head.try_forward_from_part_sq(&res_final, &psq)?
                {
                    m
                } else {
                    self.hc_head.forward(&res_final)?.0
                };
                (res_final, Some(mixed))
            }
            #[cfg(target_os = "macos")]
            BlockOrHcOut::Combined(res_final, _) => {
                if compute_head {
                    let (mixed, _) = self.hc_head.forward(&res_final)?;
                    (res_final, Some(mixed))
                } else {
                    (res_final, None)
                }
            }
            BlockOrHcOut::Dense(ffn_out) => {
                if compute_head {
                    let (res_final, head_xn) =
                        hc_combine_and_norm(&res_after_attn, &ffn_out, &ffn_inj, &self.hc_head)?;
                    let (mixed, _) = self.hc_head.forward_normed(&head_xn)?;
                    (res_final, Some(mixed))
                } else {
                    (hc_combine(&res_after_attn, &ffn_out, &ffn_inj)?, None)
                }
            }
        };

        let next_h = res_hc.reshape((t, self.hc_count * self.hidden_dim))?;
        Ok((next_h, head))
    }

    /// Run the single MTP QSA+MoE block across `B` active lanes in one shared pass
    /// (one row per lane), sharing `eh_proj`, `hc_*`, QSA projections, and MoE FFN.
    fn run_block_batch(
        &self,
        lane_caches: &mut [&mut Option<QsaLayerCache>],
        tok_embd: &Tensor, // [B, hidden]
        h: &Tensor,        // [B, hc * hidden]
        lane_axes: &[[u32; 3]],
        compute_head: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let b = lane_caches.len();
        anyhow::ensure!(
            b > 0
                && tok_embd.dims2()? == (b, self.hidden_dim)
                && h.dims2()? == (b, self.hc_count * self.hidden_dim)
                && lane_axes.len() == b,
            "Qwen4 MTP batched input shape mismatch: b={b}, embd={:?}, h={:?}, positions={}",
            tok_embd.dims(),
            h.dims(),
            lane_axes.len()
        );

        #[cfg(target_os = "macos")]
        let eh_cat = if tok_embd.device().is_metal() && self.hidden_dim.is_multiple_of(4) {
            super::qwen4_metal::mtp_eh_norm_cat_f32(
                tok_embd,
                &self.enorm,
                h,
                &self.hnorm,
                self.eps as f32,
            )?
        } else {
            let h_3d = h.reshape((b, self.hc_count, self.hidden_dim))?;
            let h_norm = grouped_rms_norm(&h_3d, &self.hnorm, self.eps)?;
            let e_norm = rms_norm_f32(tok_embd, &self.enorm, self.eps)?
                .unsqueeze(1)?
                .broadcast_as((b, self.hc_count, self.hidden_dim))?
                .contiguous()?;
            Tensor::cat(&[&e_norm, &h_norm], 2)?
                .reshape((b * self.hc_count, 2 * self.hidden_dim))?
        };
        #[cfg(not(target_os = "macos"))]
        let eh_cat = {
            let h_3d = h.reshape((b, self.hc_count, self.hidden_dim))?;
            let h_norm = grouped_rms_norm(&h_3d, &self.hnorm, self.eps)?;
            let e_norm = rms_norm_f32(tok_embd, &self.enorm, self.eps)?
                .unsqueeze(1)?
                .broadcast_as((b, self.hc_count, self.hidden_dim))?
                .contiguous()?;
            Tensor::cat(&[&e_norm, &h_norm], 2)?
                .reshape((b * self.hc_count, 2 * self.hidden_dim))?
        };
        let res_hc = self
            .eh_proj
            .forward(&eh_cat)?
            .reshape((b, self.hc_count, self.hidden_dim))?;

        let (attn_in, attn_inj) = self.hc_attn.forward(&res_hc)?;
        let attn_inj = attn_inj.context("MTP missing HC attention inject weights")?;
        let (all_cos, all_sin) = self
            .attn
            .rope
            .cos_sin_for_axes(lane_axes, tok_embd.device())?;
        let lane_rows = vec![1usize; b];
        let lane_pos_slices: Vec<&[[u32; 3]]> =
            lane_axes.iter().map(std::slice::from_ref).collect();
        #[cfg(target_os = "macos")]
        let attn_hc_target = if attn_in.device().is_metal() {
            Some(HcCombineTarget {
                residual: &res_hc,
                inject: &attn_inj,
                want_part_sq: self.hc_ffn.can_fuse_from_part_sq(b),
            })
        } else {
            None
        };
        let (res_after_attn, ffn_in, ffn_inj) = match self.attn.forward_batch_hc(
            &attn_in,
            &lane_rows,
            lane_caches,
            &lane_pos_slices,
            (&all_cos, &all_sin),
            false,
            #[cfg(target_os = "macos")]
            attn_hc_target,
        )? {
            #[cfg(target_os = "macos")]
            BlockOrHcOut::Combined(new_res, Some(psq)) => {
                if let Some((mixed, inj)) = self.hc_ffn.try_forward_from_part_sq(&new_res, &psq)? {
                    (new_res, mixed, inj)
                } else {
                    let (mixed, inj) = self.hc_ffn.forward(&new_res)?;
                    (new_res, mixed, inj)
                }
            }
            #[cfg(target_os = "macos")]
            BlockOrHcOut::Combined(new_res, None) => {
                let (mixed, inj) = self.hc_ffn.forward(&new_res)?;
                (new_res, mixed, inj)
            }
            BlockOrHcOut::Dense(attn_out) => {
                let (res_after_attn, ffn_xn) =
                    hc_combine_and_norm(&res_hc, &attn_out, &attn_inj, &self.hc_ffn)?;
                let (mixed, inj) = self.hc_ffn.forward_normed(&ffn_xn)?;
                (res_after_attn, mixed, inj)
            }
        };
        let ffn_inj = ffn_inj.context("MTP missing HC FFN inject weights")?;
        #[cfg(target_os = "macos")]
        let ffn_hc_target = if ffn_in.device().is_metal() {
            Some(HcCombineTarget {
                residual: &res_after_attn,
                inject: &ffn_inj,
                want_part_sq: compute_head && self.hc_head.can_fuse_from_part_sq(b),
            })
        } else {
            None
        };
        let (res_hc, head) = match self.ffn.forward_for_hc_combine(
            &ffn_in,
            #[cfg(target_os = "macos")]
            ffn_hc_target,
        )? {
            #[cfg(target_os = "macos")]
            BlockOrHcOut::Combined(res_final, Some(psq)) if compute_head => {
                let mixed = if let Some((m, _)) =
                    self.hc_head.try_forward_from_part_sq(&res_final, &psq)?
                {
                    m
                } else {
                    self.hc_head.forward(&res_final)?.0
                };
                (res_final, Some(mixed))
            }
            #[cfg(target_os = "macos")]
            BlockOrHcOut::Combined(res_final, _) => {
                if compute_head {
                    let (mixed, _) = self.hc_head.forward(&res_final)?;
                    (res_final, Some(mixed))
                } else {
                    (res_final, None)
                }
            }
            BlockOrHcOut::Dense(ffn_out) => {
                if compute_head {
                    let (res_final, head_xn) =
                        hc_combine_and_norm(&res_after_attn, &ffn_out, &ffn_inj, &self.hc_head)?;
                    let (mixed, _) = self.hc_head.forward_normed(&head_xn)?;
                    (res_final, Some(mixed))
                } else {
                    (hc_combine(&res_after_attn, &ffn_out, &ffn_inj)?, None)
                }
            }
        };

        let next_h = res_hc.reshape((b, self.hc_count * self.hidden_dim))?;
        Ok((next_h, head))
    }

    /// Feed committed target rows `[h, inp_embd]` at `start_pos` into MTP's cache.
    pub(crate) fn inject_with_anchor(
        &self,
        cache: &mut Qwen4MtpCache,
        features: &[Tensor],
        start_pos: usize,
        expected_anchor: Option<u32>,
        positions: Option<&MropePositionIds>,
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
        let axis_positions = resolve_axis_positions(start_pos, t, positions)?;

        let step0_reuse = cache
            .step0_reuse
            .lock()
            .ok()
            .and_then(|mut slot| slot.take());

        if start_pos == 0 {
            if t > 1 {
                let e_in = e.narrow(0, 1, t - 1)?.contiguous()?;
                let h_in = h.narrow(0, 0, t - 1)?.contiguous()?;
                self.run_block(
                    &mut cache.qsa,
                    &e_in,
                    &h_in,
                    &axis_positions[..t - 1],
                    false,
                )?;
            }
        } else {
            let prev_pos = cache.pending_pos.unwrap_or_else(|| {
                let p = (start_pos - 1) as u32;
                [p, p, p]
            });
            if let Some(reuse) = step0_reuse
                && reuse.start_pos == start_pos
                && expected_anchor == Some(reuse.anchor)
                && reuse.step0_pos == prev_pos
            {
                // Row 0 `(e[0], prev_h)` at `prev_pos` was already computed in
                // step 0 of `draft_with_sampling`; adopt its QSA state directly and
                // only advance the remaining `t - 1` accepted rows (0 work when t == 1!).
                cache.qsa = reuse.qsa;
                if let Some(qsa) = cache.qsa.as_mut() {
                    qsa.reset_unique_owner();
                }
                if t > 1 {
                    let e_rem = e.narrow(0, 1, t - 1)?.contiguous()?;
                    let h_rem = h.narrow(0, 0, t - 1)?.contiguous()?;
                    self.run_block(
                        &mut cache.qsa,
                        &e_rem,
                        &h_rem,
                        &axis_positions[..t - 1],
                        false,
                    )?;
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
                let mut mtp_axes = Vec::with_capacity(t);
                mtp_axes.push(prev_pos);
                mtp_axes.extend_from_slice(&axis_positions[..t - 1]);
                self.run_block(&mut cache.qsa, &e_in, &h_in, &mtp_axes, false)?;
            }
        }

        cache.pending_h = Some(h.narrow(0, t - 1, 1)?.contiguous()?);
        cache.pending_pos = Some(axis_positions[t - 1]);
        cache.target_position = start_pos + t;
        Ok(())
    }

    /// Advance multiple aligned MTP caches by one committed decode row each in a
    /// single batched 1-layer pass (no `lm_head`), keeping every lane's draft
    /// cache synchronized while running pure tensor-batched target decode.
    pub(crate) fn inject_single_step_batch(
        &self,
        caches: &mut [&mut Qwen4MtpCache],
        features: &[&[Tensor]],
        start_positions: &[usize],
        mrope_deltas: &[Option<i64>],
    ) -> Result<()> {
        let n_lanes = caches.len();
        if n_lanes == 0 {
            return Ok(());
        }
        anyhow::ensure!(
            features.len() == n_lanes
                && start_positions.len() == n_lanes
                && mrope_deltas.len() == n_lanes,
            "Qwen4 MTP batched single-step inject lane count mismatch"
        );
        if n_lanes == 1 {
            let pos = mrope_deltas[0]
                .map(|delta| MropePositionIds::text_with_delta(start_positions[0], delta, 1))
                .transpose()?;
            return self.inject_with_anchor(
                caches[0],
                features[0],
                start_positions[0],
                None,
                pos.as_ref(),
            );
        }

        let mut prev_hs: Vec<Tensor> = Vec::with_capacity(n_lanes);
        let mut es: Vec<Tensor> = Vec::with_capacity(n_lanes);
        let mut prev_axes: Vec<[u32; 3]> = Vec::with_capacity(n_lanes);
        let mut cur_axes: Vec<[u32; 3]> = Vec::with_capacity(n_lanes);

        for i in 0..n_lanes {
            let start_pos = start_positions[i];
            anyhow::ensure!(
                start_pos > 0 && start_pos == caches[i].target_position,
                "Qwen4 MTP batched inject lane {i} position {start_pos} misaligned with cache {}",
                caches[i].target_position
            );
            anyhow::ensure!(
                features[i].len() == 2
                    && features[i][0].dim(0)? == 1
                    && features[i][1].dim(0)? == 1,
                "Qwen4 MTP batched inject lane {i} expects single-row [res_hc, inp_embd]"
            );
            let prev_h = caches[i]
                .pending_h
                .as_ref()
                .with_context(|| format!("Qwen4 MTP lane {i} missing pending hidden state"))?
                .clone();
            let prev_pos = caches[i].pending_pos.unwrap_or_else(|| {
                let p = (start_pos - 1) as u32;
                [p, p, p]
            });
            let cur_pos = match mrope_deltas[i] {
                Some(delta) => {
                    let pos = MropePositionIds::text_with_delta(start_pos, delta, 1)?;
                    resolve_axis_positions(start_pos, 1, Some(&pos))?[0]
                }
                None => {
                    let p = u32::try_from(start_pos)
                        .map_err(|_| anyhow::anyhow!("token position exceeds u32"))?;
                    [p, p, p]
                }
            };
            if let Ok(mut slot) = caches[i].step0_reuse.lock() {
                *slot = None;
            }
            prev_hs.push(prev_h);
            es.push(features[i][1].contiguous()?);
            prev_axes.push(prev_pos);
            cur_axes.push(cur_pos);
        }

        let h_cat = Tensor::cat(&prev_hs, 0)?;
        let e_cat = Tensor::cat(&es, 0)?;
        let mut qsa_caches: Vec<&mut Option<QsaLayerCache>> =
            caches.iter_mut().map(|c| &mut c.qsa).collect();
        self.run_block_batch(&mut qsa_caches, &e_cat, &h_cat, &prev_axes, false)?;

        for i in 0..n_lanes {
            caches[i].pending_h = Some(features[i][0].contiguous()?);
            caches[i].pending_pos = Some(cur_axes[i]);
            caches[i].target_position = start_positions[i] + 1;
        }
        Ok(())
    }

    /// Autoregressively propose up to `block_size - 1` tokens after `anchor`,
    /// dynamically trimming uncertain follow-on steps on Metal using exact
    /// top-1 softmax confidence so uncertain tokens verify cheaply (`T=2`)
    /// while high-confidence runs commit 2–3 drafted tokens per pass.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_with_sampling(
        &self,
        cache: &Qwen4MtpCache,
        anchor: u32,
        start_pos: usize,
        block_size: usize,
        target: &dyn ModelArchitecture,
        _sampling: Option<&DraftSampling>,
        mrope_decode_delta: Option<i64>,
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
        let cache_was_unique = cache
            .qsa
            .as_ref()
            .is_none_or(QsaLayerCache::is_unique_owner);
        let mut working_qsa = cache.qsa.as_ref().map(QsaLayerCache::checkpoint);
        let mut step0_end: Option<usize> = None;
        let mut cur_h = cache
            .pending_h
            .as_ref()
            .context("Qwen4 MTP draft missing pending target hidden state")?
            .clone();

        // Build per-step 3-axis M-RoPE positions:
        // - step 0 pairs `(emb(anchor), h[start_pos - 1])` at `cache.pending_pos`
        // - step s >= 1 pairs `(emb(draft_{s-1}), h[start_pos + s - 1])` at
        //   target decode position `(start_pos + s - 1) + mrope_decode_delta`.
        let delta = mrope_decode_delta.unwrap_or(0);
        let step_axis = |step: usize| -> Result<[u32; 3]> {
            if step == 0
                && let Some(pos) = cache.pending_pos
            {
                return Ok(pos);
            }
            let logical = start_pos
                .checked_add(step)
                .and_then(|v| v.checked_sub(1))
                .context("Qwen4 MTP draft position underflow/overflow")?;
            let shifted = i64::try_from(logical)
                .map_err(|_| anyhow::anyhow!("Qwen4 MTP position exceeds i64"))?
                .checked_add(delta)
                .context("Qwen4 MTP M-RoPE position overflow")?;
            anyhow::ensure!(shifted >= 0, "Qwen4 MTP M-RoPE position became negative");
            let p = u32::try_from(shifted)
                .map_err(|_| anyhow::anyhow!("Qwen4 MTP M-RoPE position exceeds u32"))?;
            Ok([p, p, p])
        };
        let step0_pos = step_axis(0)?;

        let finalize_step0_cow = |working_qsa: Option<QsaLayerCache>, step0_end: Option<usize>| {
            // Drop ephemeral draft steps 1..n_draft before releasing their
            // high-water mark: when `cache.qsa` was uniquely owned beforehand,
            // only `cache.qsa` (`0..L`) and `step0_reuse` (`0..L+1`) still share
            // the backing, so capping `state_owner` at `L+1` keeps both
            // protected while allowing `inject` to append `L+1..` in place even
            // while `commit_speculative_verification` holds `draft_checkpoint`.
            drop(working_qsa);
            if cache_was_unique
                && let Some(end) = step0_end
                && let Ok(slot) = cache.step0_reuse.lock()
                && let Some(reuse) = slot.as_ref()
                && let Some(qsa) = reuse.qsa.as_ref()
            {
                qsa.reset_protected_end_if_only(2, end);
            }
        };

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
                let axis = step_axis(step)?;
                let emb = shared.token_embedding.embedding(&cur_tok_gpu)?; // [1, hidden]
                let (next_h, head_mixed) =
                    self.run_block(&mut working_qsa, &emb, &cur_h, &[axis], true)?;
                if step == 0 {
                    step0_end = working_qsa.as_ref().map(QsaLayerCache::kv_end);
                    if let Ok(mut slot) = cache.step0_reuse.lock() {
                        *slot = Some(MtpStep0Reuse {
                            start_pos,
                            anchor,
                            step0_pos,
                            qsa: working_qsa.as_ref().map(QsaLayerCache::checkpoint),
                        });
                    }
                }
                let head_mixed = head_mixed.expect("compute_head=true");
                let logits = target
                    .speculative_output_head(&head_mixed)?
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
            }
            finalize_step0_cow(working_qsa, step0_end);
            return Ok(DraftProposal {
                tokens: proposed,
                distributions: None,
            });
        }

        let mut cur_tok = anchor;
        let mut proposed = Vec::with_capacity(n_draft);
        for step in 0..n_draft {
            let axis = step_axis(step)?;
            let emb = target.speculative_embed_normed(&[cur_tok])?; // [1, hidden]
            let (next_h, head_mixed) =
                self.run_block(&mut working_qsa, &emb, &cur_h, &[axis], true)?;
            if step == 0 {
                step0_end = working_qsa.as_ref().map(QsaLayerCache::kv_end);
                if let Ok(mut slot) = cache.step0_reuse.lock() {
                    *slot = Some(MtpStep0Reuse {
                        start_pos,
                        anchor,
                        step0_pos,
                        qsa: working_qsa.as_ref().map(QsaLayerCache::checkpoint),
                    });
                }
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
        }
        finalize_step0_cow(working_qsa, step0_end);

        Ok(DraftProposal {
            tokens: proposed,
            distributions: None,
        })
    }

    /// Batched autoregressive drafting across `B` independent sessions, sharing
    /// the MTP layer and target `lm_head` across all still-active lanes on each
    /// draft step while preserving per-lane adaptive confidence trimming and
    /// step-0 QSA state reuse.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_batch_with_sampling(
        &self,
        caches: &[&Qwen4MtpCache],
        anchors: &[u32],
        start_positions: &[usize],
        block_size: usize,
        target: &dyn ModelArchitecture,
        samplings: &[Option<DraftSampling>],
        mrope_deltas: &[Option<i64>],
    ) -> Result<Vec<DraftProposal>> {
        let n_lanes = caches.len();
        anyhow::ensure!(
            n_lanes > 0
                && anchors.len() == n_lanes
                && start_positions.len() == n_lanes
                && samplings.len() == n_lanes
                && mrope_deltas.len() == n_lanes,
            "Qwen4 MTP draft batch lane count mismatch"
        );
        if n_lanes == 1 {
            return Ok(vec![self.draft_with_sampling(
                caches[0],
                anchors[0],
                start_positions[0],
                block_size,
                target,
                samplings[0].as_ref(),
                mrope_deltas[0],
            )?]);
        }
        anyhow::ensure!(
            block_size >= 2,
            "Qwen4 MTP draft requires block_size >= 2, got {block_size}"
        );
        let n_draft = block_size - 1;

        let mut cache_was_unique = Vec::with_capacity(n_lanes);
        let mut working_qsa: Vec<Option<QsaLayerCache>> = Vec::with_capacity(n_lanes);
        let mut step0_ends: Vec<Option<usize>> = vec![None; n_lanes];
        let mut cur_hs: Vec<Tensor> = Vec::with_capacity(n_lanes);
        let mut step0_positions: Vec<[u32; 3]> = Vec::with_capacity(n_lanes);

        let lane_step_axis = |cache: &Qwen4MtpCache,
                              start_pos: usize,
                              delta: i64,
                              step: usize|
         -> Result<[u32; 3]> {
            if step == 0
                && let Some(pos) = cache.pending_pos
            {
                return Ok(pos);
            }
            let logical = start_pos
                .checked_add(step)
                .and_then(|v| v.checked_sub(1))
                .context("Qwen4 MTP draft position underflow/overflow")?;
            let shifted = i64::try_from(logical)
                .map_err(|_| anyhow::anyhow!("Qwen4 MTP position exceeds i64"))?
                .checked_add(delta)
                .context("Qwen4 MTP M-RoPE position overflow")?;
            anyhow::ensure!(shifted >= 0, "Qwen4 MTP M-RoPE position became negative");
            let p = u32::try_from(shifted)
                .map_err(|_| anyhow::anyhow!("Qwen4 MTP M-RoPE position exceeds u32"))?;
            Ok([p, p, p])
        };

        for i in 0..n_lanes {
            let cache = caches[i];
            let start_pos = start_positions[i];
            anyhow::ensure!(
                start_pos == cache.target_position && start_pos > 0,
                "Qwen4 MTP draft lane {i} position {start_pos} misaligned with cache position {}",
                cache.target_position
            );
            cache_was_unique.push(
                cache
                    .qsa
                    .as_ref()
                    .is_none_or(QsaLayerCache::is_unique_owner),
            );
            working_qsa.push(cache.qsa.as_ref().map(QsaLayerCache::checkpoint));
            let cur_h = cache
                .pending_h
                .as_ref()
                .with_context(|| format!("Qwen4 MTP draft lane {i} missing pending hidden state"))?
                .clone();
            cur_hs.push(cur_h);
            step0_positions.push(lane_step_axis(
                cache,
                start_pos,
                mrope_deltas[i].unwrap_or(0),
                0,
            )?);
        }

        #[cfg(target_os = "macos")]
        let metal_conf_trim = cur_hs[0].device().is_metal() && n_draft > 1;
        #[cfg(not(target_os = "macos"))]
        let metal_conf_trim = false;
        let _ = metal_conf_trim;

        let mut cur_toks: Vec<u32> = anchors.to_vec();
        let mut proposed: Vec<Vec<u32>> =
            (0..n_lanes).map(|_| Vec::with_capacity(n_draft)).collect();
        let mut cum_probs: Vec<f32> = vec![1.0f32; n_lanes];
        let mut active: Vec<usize> = (0..n_lanes).collect();

        for step in 0..n_draft {
            if active.is_empty() {
                break;
            }
            let active_toks: Vec<u32> = active.iter().map(|&i| cur_toks[i]).collect();
            let active_axes: Vec<[u32; 3]> = active
                .iter()
                .map(|&i| {
                    if step == 0 {
                        Ok(step0_positions[i])
                    } else {
                        lane_step_axis(
                            caches[i],
                            start_positions[i],
                            mrope_deltas[i].unwrap_or(0),
                            step,
                        )
                    }
                })
                .collect::<Result<_>>()?;

            let (next_h_all, head_mixed_all) = if active.len() == 1 {
                let i = active[0];
                let emb = target.speculative_embed_normed(&active_toks)?;
                self.run_block(&mut working_qsa[i], &emb, &cur_hs[i], &active_axes, true)?
            } else {
                let emb = target.speculative_embed_normed(&active_toks)?;
                let h_refs: Vec<&Tensor> = active.iter().map(|&i| &cur_hs[i]).collect();
                let h_cat = Tensor::cat(&h_refs, 0)?;
                // Borrow only the active working_qsa slots mutably in active order.
                let mut active_qsa: Vec<&mut Option<QsaLayerCache>> =
                    Vec::with_capacity(active.len());
                let mut active_pos = 0usize;
                for (slot_idx, slot) in working_qsa.iter_mut().enumerate() {
                    if active_pos < active.len() && active[active_pos] == slot_idx {
                        active_qsa.push(slot);
                        active_pos += 1;
                    }
                }
                self.run_block_batch(&mut active_qsa, &emb, &h_cat, &active_axes, true)?
            };

            if step == 0 {
                for &i in &active {
                    step0_ends[i] = working_qsa[i].as_ref().map(QsaLayerCache::kv_end);
                    if let Ok(mut slot) = caches[i].step0_reuse.lock() {
                        *slot = Some(MtpStep0Reuse {
                            start_pos: start_positions[i],
                            anchor: anchors[i],
                            step0_pos: step0_positions[i],
                            qsa: working_qsa[i].as_ref().map(QsaLayerCache::checkpoint),
                        });
                    }
                }
            }

            let head_mixed_all = head_mixed_all.expect("compute_head=true");
            let logits_all = target
                .speculative_output_head(&head_mixed_all)?
                .to_dtype(DType::F32)?;

            let mut next_active = Vec::with_capacity(active.len());
            #[cfg(target_os = "macos")]
            let batch_argmax_probs = if metal_conf_trim {
                Some(super::qwen4_metal::argmax_prob_batch_f32(&logits_all)?)
            } else {
                None
            };
            for (k, &i) in active.iter().enumerate() {
                #[cfg(target_os = "macos")]
                if let Some(ref results) = batch_argmax_probs {
                    const CONTINUE_THRESHOLD: f32 = 0.62;
                    const KEEP_THRESHOLD: f32 = 0.45;
                    let (next_tok, prob) = results[k];
                    cum_probs[i] *= prob;
                    if step == 0 || cum_probs[i] >= KEEP_THRESHOLD {
                        proposed[i].push(next_tok);
                        if cum_probs[i] >= CONTINUE_THRESHOLD {
                            cur_toks[i] = next_tok;
                            cur_hs[i] = next_h_all.narrow(0, k, 1)?.contiguous()?;
                            next_active.push(i);
                        }
                    }
                    continue;
                }
                let row_logits = logits_all.get(k)?;
                let next_tok = argmax_token(&row_logits)?;
                proposed[i].push(next_tok);
                cur_toks[i] = next_tok;
                cur_hs[i] = next_h_all.narrow(0, k, 1)?.contiguous()?;
                next_active.push(i);
            }
            active = next_active;
        }

        // Release ephemeral draft steps 1..n_draft before capping COW protection
        // on each lane's `step0_reuse` cache.
        drop(working_qsa);
        for i in 0..n_lanes {
            if cache_was_unique[i]
                && let Some(end) = step0_ends[i]
                && let Ok(slot) = caches[i].step0_reuse.lock()
                && let Some(reuse) = slot.as_ref()
                && let Some(qsa) = reuse.qsa.as_ref()
            {
                qsa.reset_protected_end_if_only(2, end);
            }
        }

        Ok(proposed
            .into_iter()
            .map(|tokens| DraftProposal {
                tokens,
                distributions: None,
            })
            .collect())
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
