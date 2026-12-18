//! Budgeted, rollback-safe target verification for independent sessions.

use super::*;
use continuous::DecodeBatchStepError::{self, RetryScalar, Terminal};

impl PipelineStage {
    /// Whether this stage can share target work for draft-enabled requests.
    /// Opt-in through [`SpeculativeOptions::shared_verification`] until
    /// model-level correctness and speed checks qualify the path.
    pub fn supports_speculative_batch(&self) -> bool {
        self.options.speculative.shared_verification
            && self.position == StagePosition::Solo
            && self.speculative.is_some()
            && self
                .effective_speculative_block_size()
                .ok()
                .flatten()
                .is_some_and(|block_size| block_size >= 2)
            && self.arch.supports_speculative_batch()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn begin_speculative_batch(
        &mut self,
        states: &mut [&mut PipelineStageSessionState],
        anchors: &[u32],
        block_size: usize,
    ) -> std::result::Result<Vec<SpeculativeVerification>, DecodeBatchStepError> {
        let samplings = vec![None; states.len()];
        self.begin_speculative_batch_with_sampling(states, anchors, block_size, &samplings)
    }

    pub(crate) fn begin_speculative_batch_with_sampling(
        &mut self,
        states: &mut [&mut PipelineStageSessionState],
        anchors: &[u32],
        block_size: usize,
        samplings: &[Option<architectures::speculative_draft::DraftSampling>],
    ) -> std::result::Result<Vec<SpeculativeVerification>, DecodeBatchStepError> {
        if samplings.len() != states.len() {
            return Err(RetryScalar(anyhow::anyhow!(
                "draft batch sampling count mismatch"
            )));
        }
        self.preflight_speculative_batch(states, anchors, block_size)
            .map_err(RetryScalar)?;
        let draft = self.speculative.as_ref().unwrap();
        let layer_ids = draft.target_layers().to_vec();
        let mut inputs = Vec::with_capacity(states.len());
        let mut draft_distributions = Vec::with_capacity(states.len());
        let mut draft_times = Vec::with_capacity(states.len());
        let draft_res = (|| -> Result<()> {
            let caches: Vec<&architectures::speculative_draft::SpeculativeCache> = states
                .iter()
                .map(|s| s.speculative_cache.as_ref().unwrap())
                .collect();
            let start_positions: Vec<usize> = states.iter().map(|s| s.next_position).collect();
            let mrope_deltas: Vec<Option<i64>> =
                states.iter().map(|s| s.mrope_decode_delta).collect();
            let started = Instant::now();
            let proposals = draft.draft_batch_with_sampling_and_mrope(
                &caches,
                anchors,
                &start_positions,
                block_size,
                self.arch.as_ref(),
                samplings,
                &mrope_deltas,
            )?;
            let batch_draft_elapsed = started.elapsed();
            anyhow::ensure!(
                proposals.len() == states.len(),
                "draft batch proposal count mismatch"
            );
            for (&anchor, proposal) in anchors.iter().zip(proposals) {
                draft_times.push(batch_draft_elapsed);
                let proposed = proposal.tokens;
                let dists = proposal.distributions;
                anyhow::ensure!(
                    !proposed.is_empty() && proposed.len() < block_size,
                    "DFlash draft block length changed"
                );
                if let Some(dists) = &dists {
                    anyhow::ensure!(
                        dists.len() == proposed.len(),
                        "draft distribution count does not match proposed tokens"
                    );
                }
                inputs.push(std::iter::once(anchor).chain(proposed).collect::<Vec<_>>());
                draft_distributions.push(dists);
            }
            Ok(())
        })();
        if let Err(err) = draft_res {
            for state in states.iter_mut() {
                if let Some(draft_cache) = state.speculative_cache.as_mut() {
                    draft_cache.clear_pending_reuse();
                }
            }
            return Err(RetryScalar(err));
        }
        // Pre-grow preallocated F16 and packed Q8 attention buffers before taking
        // checkpoints so checkpoints share already-grown storage and never pin
        // old Metal buffers across all layers during verification growth.
        for (state, lane_inputs) in states.iter_mut().zip(&inputs) {
            if let Err(err) = self.pregrow_preallocated_attention(state, lane_inputs.len()) {
                for state in states.iter_mut() {
                    if let Some(draft_cache) = state.speculative_cache.as_mut() {
                        draft_cache.clear_pending_reuse();
                    }
                }
                return Err(RetryScalar(err));
            }
        }
        let mut checkpoints = match states
            .iter()
            .map(|s| self.checkpoint_session_state(s))
            .collect::<Result<Vec<_>>>()
        {
            Ok(checkpoints) => checkpoints,
            Err(err) => {
                for state in states.iter_mut() {
                    if let Some(draft_cache) = state.speculative_cache.as_mut() {
                        draft_cache.clear_pending_reuse();
                    }
                }
                return Err(RetryScalar(err));
            }
        };
        for state in states.iter_mut() {
            self.detach_decode_batch(state);
        }
        let positions = states.iter().map(|s| s.next_position).collect::<Vec<_>>();
        let mrope_deltas = states
            .iter()
            .map(|s| s.mrope_decode_delta)
            .collect::<Vec<_>>();
        let target_started = Instant::now();
        let result = (|| -> std::result::Result<_, DecodeBatchStepError> {
            let mut lane_caches = states
                .iter_mut()
                .map(|s| s.cache.as_mut_slice())
                .collect::<Vec<_>>();
            let run_verify = || {
                self.arch.forward_speculative_batch_with_mrope(
                    &inputs,
                    &mut lane_caches,
                    &positions,
                    &mrope_deltas,
                    &layer_ids,
                )
            };
            #[cfg(target_os = "macos")]
            let outputs =
                crate::architectures::with_speculative_verify(run_verify).map_err(Terminal)?;
            #[cfg(not(target_os = "macos"))]
            let outputs = run_verify().map_err(Terminal)?;
            if outputs.len() != states.len() {
                return Err(Terminal(anyhow::anyhow!(
                    "draft batch output count mismatch"
                )));
            }
            for (output, lane_inputs) in outputs.iter().zip(&inputs) {
                let lane_len = lane_inputs.len();
                if output.logits.dims() != [lane_len, self.vocab_size]
                    || output.captures.len() != layer_ids.len()
                    || !output
                        .captures
                        .iter()
                        .all(|c| c.rank() == 2 && c.dim(0).ok() == Some(lane_len))
                {
                    return Err(Terminal(anyhow::anyhow!(
                        "draft batch output shape mismatch"
                    )));
                }
            }
            for state in states.iter_mut() {
                for cache in state.cache.iter_mut().flatten() {
                    architectures::compact_fixed_layer_cache(cache).map_err(Terminal)?;
                }
            }
            let allocations = states
                .iter()
                .map(|s| architectures::kv_cache_allocation_tokens(&s.cache))
                .collect::<Result<Vec<_>>>()
                .map_err(Terminal)?;
            let mut attn_total = self.kv_token_budget.attention_allocated();
            for (state, &(_, allocated)) in states.iter().zip(&allocations) {
                attn_total = attn_total
                    .checked_sub(state.kv_cache_allocation_tokens)
                    .and_then(|n| n.checked_add(allocated))
                    .context("draft batch allocation overflow")
                    .map_err(RetryScalar)?;
            }
            let max_attn = self
                .max_attention_allocation_slots_for_fixed(self.kv_token_budget.fixed_allocated())
                .map_err(RetryScalar)?;
            if max_attn.is_some_and(|max| attn_total > max) {
                return Err(RetryScalar(anyhow::anyhow!(
                    "draft batch exceeds resident KV limit"
                )));
            }
            for ((state, (capacity, allocated)), lane_inputs) in
                states.iter_mut().zip(allocations).zip(&inputs)
            {
                let lane_len = lane_inputs.len();
                state.kv_token_budget.add(lane_len);
                state
                    .kv_token_budget
                    .replace_allocated(state.kv_cache_allocation_tokens, allocated);
                state.kv_cache_tokens += lane_len;
                state.next_position += lane_len;
                state.kv_cache_lane_capacity_tokens = capacity;
                state.kv_cache_allocation_tokens = allocated;
                state.revision = state.revision.wrapping_add(1);
            }
            Ok(outputs)
        })();
        let outputs = match result {
            Ok(outputs) => outputs,
            Err(error) => {
                for (state, checkpoint) in states.iter_mut().zip(checkpoints.drain(..)) {
                    self.restore_session_checkpoint(state, checkpoint);
                    if let Some(draft_cache) = state.speculative_cache.as_mut() {
                        draft_cache.clear_pending_reuse();
                    }
                }
                return Err(match error {
                    RetryScalar(err) => {
                        RetryScalar(err.context("shared DFlash target verification retry"))
                    }
                    Terminal(err) => {
                        Terminal(err.context("shared DFlash target verification failed"))
                    }
                });
            }
        };
        Ok(outputs
            .into_iter()
            .zip(inputs)
            .zip(draft_distributions)
            .zip(draft_times)
            .zip(checkpoints)
            .map(
                |((((output, inputs), draft_distributions), draft_time), checkpoint)| {
                    SpeculativeVerification {
                        proposed: inputs[1..].to_vec(),
                        draft_distributions,
                        inputs,
                        logits: output.logits,
                        captures: output.captures,
                        draft_time,
                        target_started,
                        is_ngram: false,
                        checkpoint,
                    }
                },
            )
            .collect())
    }

    fn preflight_speculative_batch(
        &mut self,
        states: &[&mut PipelineStageSessionState],
        anchors: &[u32],
        rows: usize,
    ) -> Result<()> {
        anyhow::ensure!(
            self.supports_speculative_batch(),
            "draft batching unavailable"
        );
        anyhow::ensure!(
            states
                .iter()
                .all(|state| self.session_speculative_ready(state)),
            "draft cache is not ready"
        );
        anyhow::ensure!(
            states
                .iter()
                .all(|state| self.speculative_rows_fit_context(state, rows)),
            "draft batch exceeds target or draft context"
        );
        self.preflight_speculative_budget(states, anchors, rows)
    }

    fn preflight_speculative_budget(
        &mut self,
        states: &[&mut PipelineStageSessionState],
        anchors: &[u32],
        rows: usize,
    ) -> Result<()> {
        let expected_rows = self
            .effective_speculative_block_size()
            .ok()
            .flatten()
            .unwrap_or(8);
        anyhow::ensure!(
            (2..=crate::MAX_SHARED_VERIFICATION_LANES).contains(&states.len())
                && states.len() == anchors.len()
                && rows == expected_rows
                && anchors.iter().all(|&t| (t as usize) < self.vocab_size),
            "invalid draft batch geometry"
        );
        let mut additional_attn = 0usize;
        let mut additional_fixed = 0usize;
        for state in states {
            anyhow::ensure!(
                Arc::ptr_eq(&state.kv_token_budget, &self.kv_token_budget)
                    && state.cache.len() == self.cache.len(),
                "draft cache belongs to another stage"
            );
            state
                .next_position
                .checked_add(rows)
                .context("draft position overflow")?;
            let desired = state
                .kv_cache_tokens
                .checked_add(rows)
                .context("draft KV length overflow")?;
            anyhow::ensure!(
                self.max_kv_tokens.is_none_or(|max| desired <= max),
                "draft batch requires lane-local KV eviction"
            );
            let allocated = self.predicted_allocation_for_cache(
                desired,
                false,
                state.kv_cache_lane_capacity_tokens,
                state.kv_cache_allocation_tokens,
            )?;
            additional_attn = additional_attn
                .checked_add(allocated.saturating_sub(state.kv_cache_allocation_tokens))
                .context("draft allocation overflow")?;
            additional_fixed = additional_fixed
                .checked_add(
                    self.fixed_cache_budget_tokens()
                        .saturating_sub(state.fixed_cache_allocation_tokens),
                )
                .context("draft fixed-state allocation overflow")?;
        }
        self.release_prompt_cache_under_pressure_for(additional_attn, additional_fixed);
        let total_fixed = self
            .kv_token_budget
            .fixed_allocated()
            .checked_add(additional_fixed)
            .context("draft fixed-state allocation overflow")?;
        let max_attn = self.max_attention_allocation_slots_for_fixed(total_fixed)?;
        let attn_allocated = self
            .kv_token_budget
            .attention_allocated()
            .checked_add(additional_attn)
            .context("draft allocation overflow")?;
        let retained = self
            .kv_token_budget
            .total()
            .checked_add(rows * states.len())
            .context("draft KV overflow")?;
        anyhow::ensure!(
            max_attn.is_none_or(|max| attn_allocated <= max && retained <= max),
            "draft batch requires aggregate KV eviction"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_budget_rejects_without_advancing_or_charging_sessions() -> Result<()> {
        let mut stage = crate::session_state_tests::test_stage();
        stage.vocab_size = 2; // This test exercises a real binary-vocabulary bound.
        let mut a = stage.new_session_state();
        let mut b = stage.new_session_state();
        stage.forward_with_session(&mut a, architectures::StageInput::Tokens(vec![0; 4]), 4, 0)?;
        stage.forward_with_session(&mut b, architectures::StageInput::Tokens(vec![1; 5]), 5, 0)?;
        stage.preflight_speculative_budget(&[&mut a, &mut b], &[0, 1], 8)?;
        stage.set_max_kv_tokens(12);
        assert!(
            stage
                .preflight_speculative_budget(&[&mut a, &mut b], &[0, 1], 8)
                .is_err()
        );
        stage.set_max_kv_tokens(64);
        stage.set_max_total_kv_tokens(48)?; // 9 existing + 16 incoming > 24 resident.
        assert!(
            stage
                .preflight_speculative_budget(&[&mut a, &mut b], &[0, 1], 8)
                .is_err()
        );
        assert_eq!(stage.total_kv_cache_tokens(), 9);
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 9);
        assert_eq!((a.next_position, b.next_position), (4, 5));
        stage.set_max_total_kv_tokens(50)?;
        stage.preflight_speculative_budget(&[&mut a, &mut b], &[0, 1], 8)?;
        let foreign = crate::session_state_tests::test_stage();
        let mut other = foreign.new_session_state();
        assert!(
            stage
                .preflight_speculative_budget(&[&mut a, &mut other], &[0, 1], 8)
                .is_err()
        );
        assert!(
            stage
                .preflight_speculative_budget(&[&mut a, &mut b], &[0, 2], 8)
                .is_err()
        );
        assert!(
            stage
                .preflight_speculative_budget(&[&mut a, &mut b], &[0, 1], 4)
                .is_err()
        );
        assert!(
            stage
                .preflight_speculative_budget(&[&mut a, &mut b], &[0], 8)
                .is_err()
        );
        b.next_position = usize::MAX - 1;
        assert!(
            stage
                .preflight_speculative_budget(&[&mut a, &mut b], &[0, 1], 8)
                .is_err()
        );
        drop((a, b));
        assert_eq!(stage.total_kv_cache_tokens(), 0);
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn batch_budget_checks_preallocated_growth_not_just_used_tokens() -> Result<()> {
        let mut stage = crate::session_state_tests::preallocated_test_stage();
        let mut a = stage.new_session_state();
        let mut b = stage.new_session_state();
        stage.forward_with_session(
            &mut a,
            architectures::StageInput::Tokens(vec![0; 60]),
            60,
            0,
        )?;
        stage.forward_with_session(
            &mut b,
            architectures::StageInput::Tokens(vec![1; 60]),
            60,
            0,
        )?;
        let before = stage.total_kv_cache_allocation_tokens();
        stage.set_max_total_kv_tokens(before * 2)?;
        assert!(
            stage
                .preflight_speculative_budget(&[&mut a, &mut b], &[0, 1], 8)
                .is_err()
        );
        assert_eq!(stage.total_kv_cache_allocation_tokens(), before);
        assert_eq!(stage.total_kv_cache_tokens(), 120);
        Ok(())
    }

    #[test]
    fn batch_budget_reuses_spare_slots_without_an_extra_charge() -> Result<()> {
        let mut stage = crate::session_state_tests::preallocated_test_stage();
        let mut a = stage.new_session_state();
        let mut b = stage.new_session_state();
        stage.forward_with_session(&mut a, architectures::StageInput::Tokens(vec![0; 4]), 4, 0)?;
        stage.forward_with_session(&mut b, architectures::StageInput::Tokens(vec![1; 5]), 5, 0)?;
        let before = stage.total_kv_cache_allocation_tokens();
        stage.set_max_total_kv_tokens(before * 2)?;
        stage.preflight_speculative_budget(&[&mut a, &mut b], &[0, 1], 8)?;
        assert_eq!(stage.total_kv_cache_allocation_tokens(), before);
        assert_eq!(stage.total_kv_cache_tokens(), 9);
        Ok(())
    }
}
