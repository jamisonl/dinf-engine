//! The block drafters a target stage can host, behind one interface.

use std::path::Path;

use anyhow::{Context, Result};
use candle_core::quantized::gguf_file;
use candle_core::{Device, Tensor};

use super::dflash2::{DFlash2Cache, DFlash2Draft};
pub(crate) use super::dspark::{DSparkCache, DSparkDraft, DraftProposal, DraftSampling};
use super::qwen4_mtp::{Qwen4MtpCache, Qwen4MtpDraft};
use super::{ModelArchitecture, MropePositionIds};

/// A loaded drafter: DFlash 2 (Qwen targets), DSpark (Inkling 2 Mini), or
/// Qwen4 official Multi-Token Prediction (MTP).
pub(crate) enum SpeculativeDraft {
    DFlash2(Box<DFlash2Draft>),
    DSpark(Box<DSparkDraft>),
    Qwen4Mtp(Box<Qwen4MtpDraft>),
}

/// Per-request drafter state, matching its [`SpeculativeDraft`].
#[derive(Clone)]
pub(crate) enum SpeculativeCache {
    DFlash2(DFlash2Cache),
    DSpark(DSparkCache),
    Qwen4Mtp(Box<Qwen4MtpCache>),
}

impl From<DFlash2Draft> for SpeculativeDraft {
    fn from(draft: DFlash2Draft) -> Self {
        Self::DFlash2(Box::new(draft))
    }
}

impl SpeculativeDraft {
    /// Load a `dflash` GGUF as the drafter it holds.
    pub(crate) fn from_gguf(
        path: &Path,
        device: &Device,
        target: &dyn ModelArchitecture,
    ) -> Result<Self> {
        let mut file = std::fs::File::open(path)
            .with_context(|| format!("failed to open draft GGUF: {}", path.display()))?;
        crate::gguf_limits::validate_gguf_header_budget(&mut file)
            .with_context(|| format!("failed to validate draft GGUF: {}", path.display()))?;
        let content = gguf_file::Content::read(&mut file)
            .with_context(|| format!("failed to parse draft GGUF: {}", path.display()))?;
        if super::dspark::is_dspark(&content) {
            return Ok(Self::DSpark(Box::new(DSparkDraft::from_gguf(
                path, device, target,
            )?)));
        }
        if super::qwen4_mtp::is_qwen4_mtp(&content) {
            return Ok(Self::Qwen4Mtp(Box::new(Qwen4MtpDraft::from_gguf(
                path, device, target,
            )?)));
        }
        let shared = target
            .speculative_shared_weights()
            .ok_or_else(|| anyhow::anyhow!("{} cannot host a DFlash 2 draft", target.family()))?;
        Ok(Self::DFlash2(Box::new(DFlash2Draft::from_gguf(
            path, device, shared,
        )?)))
    }

    pub(crate) fn target_layers(&self) -> &[usize] {
        match self {
            Self::DFlash2(draft) => draft.target_layers(),
            Self::DSpark(draft) => draft.target_layers(),
            Self::Qwen4Mtp(draft) => draft.target_layers(),
        }
    }

    pub(crate) fn rolling_evicted_kv_mask(&self) -> Vec<bool> {
        match self {
            Self::DFlash2(draft) => draft.rolling_evicted_kv_mask(),
            Self::DSpark(draft) => draft.rolling_evicted_kv_mask(),
            Self::Qwen4Mtp(_) => Vec::new(),
        }
    }

    pub(crate) fn block_size(&self) -> usize {
        match self {
            Self::DFlash2(draft) => draft.block_size(),
            Self::DSpark(draft) => draft.block_size(),
            Self::Qwen4Mtp(draft) => draft.block_size(),
        }
    }

    /// Drafted tokens per pass when the stage sets no cap. Both drafters use
    /// their full block; on Metal, DSpark trims each block dynamically by its
    /// Markov-head token probabilities so uncertain tokens verify cheaply while
    /// high-confidence runs commit up to 8 tokens in one pass.
    pub(crate) fn default_draft_tokens(&self) -> Option<usize> {
        match self {
            Self::DFlash2(_) => None,
            #[cfg(target_os = "macos")]
            Self::DSpark(_) => None,
            #[cfg(not(target_os = "macos"))]
            Self::DSpark(_) => Some(2),
            Self::Qwen4Mtp(_) => Some(3),
        }
    }

    /// Committed tokens per pass, in tenths, under which drafting is slower
    /// than plain decoding: over a recent window and over a whole request.
    /// DFlash 2's Qwen targets need 1.5 and 2.5; a 3-row Inkling 2
    /// verification costs about 1.75 scalar tokens with its drafter.
    pub(crate) fn fallback_floor_tenths(&self) -> (usize, usize) {
        match self {
            Self::DFlash2(_) => (15, 25),
            Self::DSpark(_) => (13, 18),
            Self::Qwen4Mtp(_) => (12, 15),
        }
    }

    /// Whether the drafter can safely propose a shorter final block when fewer
    /// than `block_size` tokens remain in the request.
    pub(crate) fn allows_short_block(&self) -> bool {
        matches!(self, Self::DSpark(_) | Self::Qwen4Mtp(_))
    }

    /// Whether this drafter supports GPU-side sampled distributions for exact
    /// Leviathan speculative rejection sampling on positive-temperature decode.
    pub(crate) fn supports_rejection_sampling(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            matches!(self, Self::DSpark(_))
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    pub(crate) fn context_length(&self) -> usize {
        match self {
            Self::DFlash2(draft) => draft.context_length(),
            Self::DSpark(draft) => draft.context_length(),
            Self::Qwen4Mtp(draft) => draft.context_length(),
        }
    }

    pub(crate) fn cache_budget_bytes(&self) -> Result<usize> {
        match self {
            Self::DFlash2(draft) => draft.cache_budget_bytes(),
            Self::DSpark(draft) => draft.cache_budget_bytes(),
            Self::Qwen4Mtp(_) => Ok(0),
        }
    }

    /// Per-token KV bytes for any unbounded full-attention layers in the draft.
    pub(crate) fn full_layer_bytes_per_token(&self) -> usize {
        match self {
            Self::DFlash2(_) => 0,
            Self::DSpark(draft) => draft.full_layer_bytes_per_token(),
            Self::Qwen4Mtp(draft) => draft.full_layer_bytes_per_token(),
        }
    }

    pub(crate) fn new_cache(&self) -> SpeculativeCache {
        match self {
            Self::DFlash2(draft) => SpeculativeCache::DFlash2(draft.new_cache()),
            Self::DSpark(draft) => SpeculativeCache::DSpark(draft.new_cache()),
            Self::Qwen4Mtp(draft) => SpeculativeCache::Qwen4Mtp(Box::new(draft.new_cache())),
        }
    }

    /// Feed committed target rows (one tensor per target feature) to the drafter.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn inject(
        &self,
        cache: &mut SpeculativeCache,
        features: &[Tensor],
        start_pos: usize,
    ) -> Result<()> {
        self.inject_with_anchor_and_positions(cache, features, start_pos, None, None)
    }

    /// Feed committed target rows to the drafter, optionally naming the verified
    /// anchor token and M-RoPE positions so drafters can preserve 3D rotary
    /// schedules and safely reuse cached step-0 state.
    pub(crate) fn inject_with_anchor_and_positions(
        &self,
        cache: &mut SpeculativeCache,
        features: &[Tensor],
        start_pos: usize,
        expected_anchor: Option<u32>,
        positions: Option<&MropePositionIds>,
    ) -> Result<()> {
        match (self, cache) {
            (Self::DFlash2(draft), SpeculativeCache::DFlash2(cache)) => {
                draft.inject(cache, features, start_pos)
            }
            (Self::DSpark(draft), SpeculativeCache::DSpark(cache)) => {
                draft.inject(cache, features, start_pos)
            }
            (Self::Qwen4Mtp(draft), SpeculativeCache::Qwen4Mtp(cache)) => {
                draft.inject_with_anchor(cache, features, start_pos, expected_anchor, positions)
            }
            _ => anyhow::bail!("draft cache belongs to another drafter"),
        }
    }

    /// Newest rows of a multi-row target pass the drafter keeps, when it can
    /// take only those rows through [`Self::inject_tail`].
    pub(crate) fn retained_past(&self) -> Option<usize> {
        match self {
            Self::DFlash2(draft) => Some(draft.retained_past()),
            Self::DSpark(_) | Self::Qwen4Mtp(_) => None,
        }
    }

    /// [`Self::inject`] for a `seq_len`-row pass whose `features` may hold
    /// only the newest [`Self::retained_past`] rows, with optional M-RoPE positions.
    pub(crate) fn inject_tail_with_positions(
        &self,
        cache: &mut SpeculativeCache,
        features: &[Tensor],
        start_pos: usize,
        seq_len: usize,
        positions: Option<&MropePositionIds>,
    ) -> Result<()> {
        match (self, cache) {
            (Self::DFlash2(draft), SpeculativeCache::DFlash2(cache)) => {
                draft.inject_tail(cache, features, start_pos, seq_len)
            }
            (this, cache) => {
                anyhow::ensure!(
                    features
                        .first()
                        .map(|feature| feature.dim(0))
                        .transpose()?
                        .is_none_or(|rows| rows == seq_len),
                    "this drafter needs every row of the target pass"
                );
                this.inject_with_anchor_and_positions(cache, features, start_pos, None, positions)
            }
        }
    }

    /// Advance multiple aligned draft caches by one committed decode token each.
    pub(crate) fn inject_single_step_batch(
        &self,
        caches: &mut [&mut SpeculativeCache],
        features: &[&[Tensor]],
        start_positions: &[usize],
        mrope_deltas: &[Option<i64>],
    ) -> Result<()> {
        if let Self::Qwen4Mtp(draft) = self {
            let mut mtp_caches = caches
                .iter_mut()
                .map(|c| match c {
                    SpeculativeCache::Qwen4Mtp(m) => Ok(m.as_mut()),
                    _ => anyhow::bail!("draft cache belongs to another drafter"),
                })
                .collect::<Result<Vec<_>>>()?;
            return draft.inject_single_step_batch(
                &mut mtp_caches,
                features,
                start_positions,
                mrope_deltas,
            );
        }
        for i in 0..caches.len() {
            let pos = mrope_deltas[i]
                .map(|delta| MropePositionIds::text_with_delta(start_positions[i], delta, 1))
                .transpose()?;
            self.inject_tail_with_positions(
                caches[i],
                features[i],
                start_positions[i],
                1,
                pos.as_ref(),
            )?;
        }
        Ok(())
    }

    /// Propose `block_size - 1` tokens after `anchor`.
    #[allow(dead_code)]
    pub(crate) fn draft(
        &self,
        cache: &SpeculativeCache,
        anchor: u32,
        start_pos: usize,
        block_size: usize,
        target: &dyn ModelArchitecture,
    ) -> Result<Vec<u32>> {
        Ok(self
            .draft_with_sampling_and_mrope(
                cache, anchor, start_pos, block_size, target, None, None,
            )?
            .tokens)
    }

    /// Propose up to `block_size - 1` tokens after `anchor`, optionally
    /// sampling from the draft's sparse distribution for exact rejection
    /// sampling verification and applying any post-image M-RoPE decode delta.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_with_sampling_and_mrope(
        &self,
        cache: &SpeculativeCache,
        anchor: u32,
        start_pos: usize,
        block_size: usize,
        target: &dyn ModelArchitecture,
        sampling: Option<&DraftSampling>,
        mrope_decode_delta: Option<i64>,
    ) -> Result<DraftProposal> {
        match (self, cache) {
            (Self::DFlash2(draft), SpeculativeCache::DFlash2(cache)) => Ok(DraftProposal {
                tokens: draft.draft(cache, anchor, start_pos, block_size)?,
                distributions: None,
            }),
            (Self::DSpark(draft), SpeculativeCache::DSpark(cache)) => {
                draft.draft_with_sampling(cache, anchor, start_pos, block_size, target, sampling)
            }
            (Self::Qwen4Mtp(draft), SpeculativeCache::Qwen4Mtp(cache)) => draft
                .draft_with_sampling(
                    cache,
                    anchor,
                    start_pos,
                    block_size,
                    target,
                    sampling,
                    mrope_decode_delta,
                ),
            _ => anyhow::bail!("draft cache belongs to another drafter"),
        }
    }

    /// Propose draft blocks for multiple sessions together, sharing batched
    /// draft forward passes where supported (Qwen4 MTP).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft_batch_with_sampling_and_mrope(
        &self,
        caches: &[&SpeculativeCache],
        anchors: &[u32],
        start_positions: &[usize],
        block_size: usize,
        target: &dyn ModelArchitecture,
        samplings: &[Option<DraftSampling>],
        mrope_deltas: &[Option<i64>],
    ) -> Result<Vec<DraftProposal>> {
        if let Self::Qwen4Mtp(draft) = self {
            let mtp_caches = caches
                .iter()
                .map(|c| match c {
                    SpeculativeCache::Qwen4Mtp(m) => Ok(m.as_ref()),
                    _ => anyhow::bail!("draft cache belongs to another drafter"),
                })
                .collect::<Result<Vec<_>>>()?;
            return draft.draft_batch_with_sampling(
                &mtp_caches,
                anchors,
                start_positions,
                block_size,
                target,
                samplings,
                mrope_deltas,
            );
        }
        caches
            .iter()
            .enumerate()
            .map(|(i, cache)| {
                self.draft_with_sampling_and_mrope(
                    cache,
                    anchors[i],
                    start_positions[i],
                    block_size,
                    target,
                    samplings[i].as_ref(),
                    mrope_deltas[i],
                )
            })
            .collect()
    }

    pub(crate) fn observe_pass_timing(
        &self,
        proposed_tokens: usize,
        pass_elapsed: std::time::Duration,
    ) {
        if let Self::DSpark(draft) = self {
            draft.observe_pass_timing(proposed_tokens, pass_elapsed);
        }
    }
}

impl SpeculativeCache {
    pub(crate) fn fork(&self) -> Result<Self> {
        Ok(match self {
            Self::DFlash2(cache) => Self::DFlash2(cache.fork()?),
            Self::DSpark(cache) => Self::DSpark(cache.fork()?),
            Self::Qwen4Mtp(cache) => Self::Qwen4Mtp(Box::new(cache.fork()?)),
        })
    }

    pub(crate) fn live_bytes(&self) -> usize {
        match self {
            Self::DFlash2(cache) => cache.live_bytes(),
            Self::DSpark(cache) => cache.live_bytes(),
            Self::Qwen4Mtp(cache) => cache.live_bytes(),
        }
    }

    pub(crate) fn clear(&mut self) {
        match self {
            Self::DFlash2(cache) => cache.clear(),
            Self::DSpark(cache) => cache.clear(),
            Self::Qwen4Mtp(cache) => cache.clear(),
        }
    }

    pub(crate) fn clear_pending_reuse(&mut self) {
        if let Self::Qwen4Mtp(cache) = self {
            cache.clear_pending_reuse();
        }
    }

    pub(crate) fn next_position(&self) -> usize {
        match self {
            Self::DFlash2(cache) => cache.next_position(),
            Self::DSpark(cache) => cache.next_position(),
            Self::Qwen4Mtp(cache) => cache.next_position(),
        }
    }
}
