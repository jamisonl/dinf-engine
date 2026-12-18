//! Exercise the real session/budget wrapper with a deterministic state machine;
//! no model weights, filesystem artifacts or accelerator allocation required.
use super::*;
use crate::architectures::deepseek41::{
    DYNAMIC_BYTES_PER_TOKEN, DeepSeek41Cache, FIXED_CACHE_BYTES,
};
use candle_core::{DType, Tensor};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Derive deterministic, cache-sensitive logits from `DeepSeek41Cache` state
/// (`position`, `history`, `raw` windows, and `compressed` KV/index/pending
/// carriers) so warm-vs-cold, fork-divergence, and disk-restore assertions
/// detect actual cache state corruption.
fn state_machine_logits(cache: &DeepSeek41Cache) -> Result<Tensor> {
    let mut hash: u64 = 0xcbf29ce484222325;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x9e3779b97f4a7c15);
        *h ^= *h >> 30;
        *h = h.wrapping_mul(0xbf58476d1ce4e5b9);
        *h ^= *h >> 27;
    };
    mix(&mut hash, cache.position() as u64);
    for &tok in &cache.history.compressed_tail() {
        mix(&mut hash, tok as u32 as u64);
    }
    let fold_tensor = |h: &mut u64, t: &Tensor| -> Result<()> {
        let rows = t.dim(0)?;
        let cols = t.dim(1)?;
        mix(h, rows as u64);
        mix(h, cols as u64);
        for row_idx in [0usize, rows.saturating_sub(1)] {
            let row = t.narrow(0, row_idx, 1)?.flatten_all()?.to_vec1::<f32>()?;
            for v in row {
                mix(h, v.to_bits() as u64);
            }
        }
        Ok(())
    };
    for (layer, raw) in cache.raw.iter().enumerate() {
        if let Some(t) = raw {
            mix(&mut hash, (layer as u64) | 0x100);
            fold_tensor(&mut hash, t)?;
        }
    }
    for (owner, comp) in cache.compressed.iter().enumerate() {
        mix(&mut hash, (owner as u64) | 0x200);
        mix(&mut hash, comp.kv.len() as u64);
        mix(&mut hash, comp.index.len() as u64);
        if let Some(last_kv) = comp.kv.chunks.last() {
            fold_tensor(&mut hash, last_kv)?;
        }
        if let Some(last_idx) = comp.index.chunks.last() {
            fold_tensor(&mut hash, last_idx)?;
        }
        if let Some((pk, pg)) = &comp.pending {
            mix(&mut hash, 0x300);
            fold_tensor(&mut hash, pk)?;
            fold_tensor(&mut hash, pg)?;
        }
    }
    let mut logits = [0f32; 8];
    let winner = (hash % 8) as usize;
    for (i, slot) in logits.iter_mut().enumerate() {
        mix(&mut hash, i as u64);
        let frac = ((hash & 0xffff) as f32) / 65536.0;
        *slot = if i == winner { 2.0 + frac } else { frac };
    }
    Ok(Tensor::new(&logits, &Device::Cpu)?)
}

struct MayaStateMachine {
    fail_after_write: Arc<AtomicBool>,
    forward_calls: Arc<AtomicUsize>,
}

impl ModelArchitecture for MayaStateMachine {
    fn forward(
        &self,
        input: StageInput,
        slots: &mut [Option<LayerCache>],
        seq_len: usize,
        start_pos: usize,
    ) -> Result<StageOutput> {
        self.forward_calls.fetch_add(1, Ordering::Relaxed);
        let StageInput::Tokens(tokens) = input else {
            anyhow::bail!("tokens required");
        };
        let mut cache = match &slots[0] {
            Some(LayerCache::DeepSeek41(c)) => (**c).clone(),
            None => DeepSeek41Cache::default(),
            _ => anyhow::bail!("wrong state machine cache"),
        };
        anyhow::ensure!(cache.position == start_pos, "wrong state machine position");
        for id in tokens {
            let tail = cache.history.compressed_tail();
            cache.history = architectures::deepseek41::engram::History::from_compressed([
                id as i32, tail[0], tail[1],
            ])?;
        }
        cache.position += seq_len;
        let logits = state_machine_logits(&cache)?;
        slots[0] = Some(LayerCache::DeepSeek41(Box::new(cache)));
        // Deliberately less transactional than the real graph: the outer engine
        // must still restore a checkpoint on post-write execution failure.
        anyhow::ensure!(
            !self.fail_after_write.load(Ordering::Relaxed),
            "injected execution failure"
        );
        Ok(StageOutput::Logits(logits))
    }

    fn family(&self) -> &str {
        "deepseek41"
    }
    fn hidden_dim(&self) -> usize {
        5120
    }
    fn layer_count(&self) -> usize {
        40
    }
    fn vocab_size(&self) -> usize {
        129280
    }
}

fn stage() -> (PipelineStage, Arc<AtomicBool>) {
    let fail = Arc::new(AtomicBool::new(false));
    let mut stage = session_state_tests::test_stage();
    stage.arch = Box::new(MayaStateMachine {
        fail_after_write: Arc::clone(&fail),
        forward_calls: Arc::new(AtomicUsize::new(0)),
    });
    stage.cache = (0..40).map(|_| None).collect();
    stage.vocab_size = 129280;
    stage.context_length = 64;
    stage.kv_bytes_per_token = DYNAMIC_BYTES_PER_TOKEN as u64;
    stage.kv_budget_bytes_per_token = DYNAMIC_BYTES_PER_TOKEN as u64;
    stage.fixed_cache_bytes = FIXED_CACHE_BYTES;
    (stage, fail)
}

fn history(cache: &[Option<LayerCache>]) -> [i32; 3] {
    let Some(LayerCache::DeepSeek41(c)) = &cache[0] else {
        panic!("missing Maya cache");
    };
    c.history.compressed_tail()
}

#[test]
fn deepseek41_native_fixed_session_charge_rejects_before_mutation() -> Result<()> {
    let (mut s, fail) = stage();
    let calls = Arc::new(AtomicUsize::new(0));
    s.arch = Box::new(MayaStateMachine {
        fail_after_write: fail,
        forward_calls: Arc::clone(&calls),
    });
    let fixed = FIXED_CACHE_BYTES.div_ceil(DYNAMIC_BYTES_PER_TOKEN);
    // The existing resident/copy split halves total headroom. One unit short
    // cannot admit fixed state alone, before the minimum one dynamic unit.
    s.set_max_total_kv_tokens(2 * (fixed - 1))?;
    let mut lane = s.new_session_state();
    let error = s
        .forward_with_session(&mut lane, StageInput::Tokens(vec![7]), 1, 0)
        .err()
        .context("insufficient fixed reserve was admitted")?;
    assert!(
        error.to_string().contains("fixed request state"),
        "{error:#}"
    );
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert!(lane.cache.iter().all(Option::is_none));
    assert_eq!(
        (
            lane.next_position,
            lane.kv_cache_tokens,
            lane.fixed_cache_allocation_tokens
        ),
        (0, 0, 0)
    );
    assert_eq!(
        (
            s.total_kv_cache_tokens(),
            s.total_kv_cache_allocation_tokens()
        ),
        (0, 0)
    );
    s.set_max_total_kv_tokens(2 * (fixed + 1))?;
    s.forward_with_session(&mut lane, StageInput::Tokens(vec![7]), 1, 0)?;
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_eq!(lane.fixed_cache_allocation_tokens, fixed);
    assert_eq!(s.total_kv_cache_allocation_tokens(), fixed + 1);
    let mut other = s.new_session_state();
    assert!(
        s.forward_with_session(&mut other, StageInput::Tokens(vec![8]), 1, 0)
            .is_err()
    );
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert!(other.cache.iter().all(Option::is_none));
    assert_eq!(history(&lane.cache), [7, -1, -1]);
    assert_eq!(s.total_kv_cache_allocation_tokens(), fixed + 1);
    s.clear_session_state(&mut lane);
    assert_eq!(s.total_kv_cache_allocation_tokens(), 0);
    Ok(())
}

#[test]
fn deepseek41_full_partial_and_public_outer_eviction_preserve_state() -> Result<()> {
    let (mut s, _) = stage();
    s.forward(StageInput::Tokens(vec![3, 4]), 2, 0)?;
    let allocation = s.total_kv_cache_allocation_tokens();
    for count in [1, 2, 3] {
        assert!(s.try_evict_oldest(count).is_err());
        s.evict_oldest(count);
        assert_eq!(s.next_position(), 2);
        assert_eq!(s.kv_cache_tokens(), 2);
        assert_eq!(s.total_kv_cache_allocation_tokens(), allocation);
        assert_eq!(history(&s.cache), [4, 3, -1]);
    }
    s.set_max_kv_tokens(2);
    assert!(s.forward(StageInput::Tokens(vec![5]), 1, 2).is_err());
    // Equality used to bypass try_evict_oldest and replace the entire cache.
    assert!(s.forward(StageInput::Tokens(vec![5, 6]), 2, 2).is_err());
    assert_eq!(history(&s.cache), [4, 3, -1]);
    assert_eq!(s.total_kv_cache_allocation_tokens(), allocation);
    Ok(())
}

#[test]
fn deepseek41_interleaved_sessions_checkpoint_fork_rollback_and_reset() -> Result<()> {
    let (mut s, fail) = stage();
    let mut a = s.new_session_state();
    let mut b = s.new_session_state();
    s.forward_with_session(&mut a, StageInput::Tokens(vec![3, 4]), 2, 0)?;
    s.forward_with_session(&mut b, StageInput::Tokens(vec![7]), 1, 0)?;
    let checkpoint = s.checkpoint_session_state(&a)?;
    let mut fork = s.new_session_state();
    let mut fork_checkpoint = s.checkpoint_session_state(&a)?;
    fork_checkpoint.cache = a
        .cache
        .iter()
        .map(|slot| {
            slot.as_ref()
                .map(architectures::fork_layer_cache)
                .transpose()
        })
        .collect::<Result<Vec<_>>>()?;
    s.restore_session_checkpoint(&mut fork, fork_checkpoint);
    let before = s.total_kv_cache_allocation_tokens();
    fail.store(true, Ordering::Relaxed);
    assert!(
        s.forward_with_session(&mut a, StageInput::Tokens(vec![5, 6]), 2, 2)
            .is_err()
    );
    assert_eq!(a.next_position, 2);
    assert_eq!(history(&a.cache), [4, 3, -1]);
    assert_eq!(history(&b.cache), [7, -1, -1]);
    assert_eq!(s.total_kv_cache_allocation_tokens(), before);
    fail.store(false, Ordering::Relaxed);
    s.forward_with_session(&mut a, StageInput::Tokens(vec![5]), 1, 2)?;
    s.forward_with_session(&mut fork, StageInput::Tokens(vec![9]), 1, 2)?;
    assert_eq!(history(&a.cache), [5, 4, 3]);
    assert_eq!(history(&fork.cache), [9, 4, 3]);
    s.restore_session_checkpoint(&mut a, checkpoint);
    assert_eq!(a.next_position, 2);
    assert_eq!(history(&a.cache), [4, 3, -1]);
    s.forward_with_session(&mut a, StageInput::Tokens(vec![5]), 1, 2)?;
    assert_eq!(history(&a.cache), [5, 4, 3]);
    s.clear_session_state(&mut a);
    assert!(a.cache.iter().all(Option::is_none));
    assert_eq!(a.next_position, 0);
    s.forward_with_session(&mut a, StageInput::Tokens(vec![6]), 1, 0)?;
    assert_eq!(history(&a.cache), [6, -1, -1]);
    s.clear_session_state(&mut a);
    s.clear_session_state(&mut b);
    s.clear_session_state(&mut fork);
    assert_eq!(s.total_kv_cache_allocation_tokens(), 0);
    Ok(())
}

#[test]
fn deepseek41_context_budget_and_unsupported_input_errors_are_preflight_only() -> Result<()> {
    let (mut s, _) = stage();
    s.forward(StageInput::Tokens(vec![3, 4]), 2, 0)?;
    s.context_length = 2;
    let before = s.total_kv_cache_allocation_tokens();
    assert!(s.forward(StageInput::Tokens(vec![5]), 1, 2).is_err());
    s.context_length = 64;
    assert!(s.forward(StageInput::Tokens(vec![129280]), 1, 2).is_err());
    assert!(
        s.forward(
            StageInput::activations(Tensor::zeros((1, 5120), DType::F32, &Device::Cpu)?),
            1,
            2
        )
        .is_err()
    );
    assert!(
        s.forward_pass(
            StageInput::Tokens(vec![5]),
            1,
            2,
            ForwardPass::Standard {
                layer_ids: &[0],
                all_logits: false,
                retained_rows: None,
            }
        )
        .is_err()
    );
    s.set_max_total_kv_tokens((before + 1) * 2)?;
    assert!(s.forward(StageInput::Tokens(vec![5, 6]), 2, 2).is_err());
    assert_eq!(s.next_position(), 2);
    assert_eq!(history(&s.cache), [4, 3, -1]);
    assert_eq!(s.total_kv_cache_allocation_tokens(), before);
    Ok(())
}

#[test]
fn native_tile_cpu_public_prefix_baseline_survives_tail_and_error_reset() -> Result<()> {
    use crate::continuous::GenerationSession;
    use crate::sampling::SamplingParams;
    use std::time::Duration;
    let (mut s, fail) = stage();
    s.context_length = 10_000;
    // Prompt-cache forks have their own stricter half-resident admission gate.
    // Keep that and the engine's independent copy-headroom split unchanged.
    let checkpoint_slots = FIXED_CACHE_BYTES.div_ceil(DYNAMIC_BYTES_PER_TOKEN) + 8195;
    s.set_max_total_kv_tokens(8 * checkpoint_slots)?;
    s.set_prompt_cache_limits(
        2 * (FIXED_CACHE_BYTES + 8195 * DYNAMIC_BYTES_PER_TOKEN),
        1,
        Duration::from_secs(3600),
    );
    let prompt: Vec<u32> = (0..8195).map(|i| (i % 17) as u32).collect();
    let params = SamplingParams {
        temperature: 0.,
        seed: Some(42),
        max_tokens: 1,
        ..Default::default()
    };
    let scope = "public-synthetic-prefix-baseline-cpu";
    let mut prefix = GenerationSession::new(&s, prompt[..8192].to_vec(), params.clone(), vec![]);
    prefix.enable_prompt_cache(scope.into());
    prefix.set_speculative_decoding_enabled(&s, false);
    while !prefix.is_finished() {
        prefix.step_with_prefill_budget(&mut s, 128)?;
    }
    assert_eq!(prefix.generated().len(), 1);
    assert_eq!(prefix.next_position(&s), 8192); // sample never forwarded
    assert!(
        s.prompt_cache_bytes() > 0,
        "capture missing: logical={} allocated={} state={}",
        s.total_kv_cache_tokens(),
        s.total_kv_cache_allocation_tokens(),
        prefix.next_position(&s)
    );
    prefix.publish_prompt_cache(&mut s);
    prefix.discard_cache(&mut s);
    drop(prefix);
    let baseline = (
        s.total_kv_cache_tokens(),
        s.total_kv_cache_allocation_tokens(),
    );
    let fixed = FIXED_CACHE_BYTES.div_ceil(DYNAMIC_BYTES_PER_TOKEN);
    assert_eq!(baseline.0, 8192);
    assert!(baseline.1 >= fixed);
    for inject_error in [false, true] {
        let mut arm = GenerationSession::new(&s, prompt.clone(), params.clone(), vec![]);
        arm.set_speculative_decoding_enabled(&s, false);
        arm.enable_prompt_cache(scope.into());
        assert!(arm.step_with_prefill_budget(&mut s, 1)?.is_none());
        assert_eq!(arm.reused_prompt_tokens(), 8192);
        assert_eq!(arm.next_position(&s), 8193);
        let mut cache = arm.into_cache();
        assert_eq!(cache.fixed_cache_allocation_tokens, fixed);
        let admitted = s.total_kv_cache_allocation_tokens();
        assert!(admitted >= baseline.1 + fixed);
        fail.store(inject_error, Ordering::Relaxed);
        let result = s.prefill_with_session(
            &mut cache,
            StageInput::Tokens(prompt[8193..].to_vec()),
            2,
            8193,
        );
        assert_eq!(result.is_err(), inject_error);
        if inject_error {
            assert_eq!(cache.next_position, 8193);
            assert_eq!(s.total_kv_cache_allocation_tokens(), admitted);
        } else {
            assert_eq!(cache.next_position, 8195);
        }
        fail.store(false, Ordering::Relaxed);
        s.clear_session_state(&mut cache);
        assert_eq!(
            (
                s.total_kv_cache_tokens(),
                s.total_kv_cache_allocation_tokens()
            ),
            baseline
        );
    }
    s.clear_prompt_cache();
    s.set_prompt_cache_limits(0, 0, Duration::ZERO);
    assert_eq!(
        (
            s.total_kv_cache_tokens(),
            s.total_kv_cache_allocation_tokens()
        ),
        (0, 0)
    );
    Ok(())
}

#[cfg(target_os = "macos")]
struct NativeMayaStateMachine {
    device: Device,
    fail_after_write: Arc<AtomicBool>,
    forward_calls: Arc<AtomicUsize>,
}

#[cfg(target_os = "macos")]
impl ModelArchitecture for NativeMayaStateMachine {
    fn forward(
        &self,
        input: StageInput,
        slots: &mut [Option<LayerCache>],
        seq_len: usize,
        start_pos: usize,
    ) -> Result<StageOutput> {
        self.forward_calls.fetch_add(1, Ordering::Relaxed);
        let StageInput::Tokens(tokens) = input else {
            anyhow::bail!("tokens required");
        };
        anyhow::ensure!(tokens.len() == seq_len, "native fixture sequence mismatch");
        let mut cache = match &slots[0] {
            Some(LayerCache::DeepSeek41(c)) => (**c).clone(),
            None => DeepSeek41Cache::default(),
            _ => anyhow::bail!("wrong native fixture cache"),
        };
        anyhow::ensure!(
            cache.position() == start_pos,
            "native fixture position mismatch",
        );
        for id in tokens {
            // Position one fits even before the fix. Position two introduces
            // oversized pooled views into newly published owner rows.
            let oversized = cache.position() != 0;
            cache.advance_native_fixture(id as f32, &self.device, oversized)?;
        }
        // Match the real graph's fence before publishing persistent GPU state.
        self.device.synchronize()?;
        let logits = state_machine_logits(&cache)?;
        slots[0] = Some(LayerCache::DeepSeek41(Box::new(cache)));
        anyhow::ensure!(
            !self.fail_after_write.load(Ordering::Relaxed),
            "injected native post-write failure",
        );
        Ok(StageOutput::Logits(logits))
    }

    fn family(&self) -> &str {
        "deepseek41"
    }
    fn hidden_dim(&self) -> usize {
        5120
    }
    fn layer_count(&self) -> usize {
        40
    }
    fn vocab_size(&self) -> usize {
        129280
    }
}

#[cfg(target_os = "macos")]
#[test]
fn deepseek41_metal_native_boundary_admission_rollback_and_fork() -> Result<()> {
    let device = Device::new_metal(0)?;
    let (mut s, fail) = stage();
    s.device = device.clone();
    s.arch = Box::new(NativeMayaStateMachine {
        device: device.clone(),
        fail_after_write: Arc::clone(&fail),
        forward_calls: Arc::new(AtomicUsize::new(0)),
    });
    let predicted = DeepSeek41Cache::predicted_allocation_tokens(2, &device)?;
    assert_eq!(predicted, 2);
    let fixed = s.fixed_cache_budget_tokens();
    s.set_max_total_kv_tokens(2 * (fixed + predicted))?;
    s.forward(StageInput::Tokens(vec![1]), 1, 0)?;
    let before = s.total_kv_cache_allocation_tokens();
    let snapshot = architectures::checkpoint_layer_cache(s.cache[0].as_ref().unwrap())?;
    let mut fork = architectures::fork_layer_cache(&snapshot)?;

    fail.store(true, Ordering::Relaxed);
    let error = s
        .forward(StageInput::Tokens(vec![2]), 1, 1)
        .err()
        .expect("injected failure");
    assert!(
        error
            .to_string()
            .contains("injected native post-write failure"),
        "{error:#}",
    );
    assert_eq!(s.next_position(), 1);
    assert_eq!(s.total_kv_cache_allocation_tokens(), before);
    let Some(LayerCache::DeepSeek41(restored)) = &s.cache[0] else {
        panic!("native rollback lost cache");
    };
    assert_eq!(restored.position(), 1);
    assert!(restored.compressed[0].pending.is_some());
    assert_eq!(
        restored.raw[0].as_ref().unwrap().to_vec2::<f32>()?,
        vec![vec![1.; 512]],
    );

    fail.store(false, Ordering::Relaxed);
    s.forward(StageInput::Tokens(vec![2]), 1, 1)?;
    assert_eq!(s.next_position(), 2);
    assert_eq!(s.total_kv_cache_allocation_tokens(), fixed + predicted);
    let Some(LayerCache::DeepSeek41(committed)) = &s.cache[0] else {
        panic!("native commit lost cache");
    };
    assert_eq!(committed.allocation_tokens(), 2);
    assert_eq!(
        committed.raw[0].as_ref().unwrap().to_vec2::<f32>()?,
        vec![vec![1.; 512], vec![2.; 512]],
    );
    let LayerCache::DeepSeek41(snapshot) = snapshot else {
        panic!("wrong checkpoint type");
    };
    let LayerCache::DeepSeek41(ref mut fork) = fork else {
        panic!("wrong fork type");
    };
    fork.advance_native_fixture(9., &device, true)?;
    device.synchronize()?;
    assert_eq!(snapshot.position(), 1);
    assert_eq!(
        snapshot.raw[0].as_ref().unwrap().to_vec2::<f32>()?,
        vec![vec![1.; 512]],
    );
    assert_eq!(
        snapshot.compressed[0]
            .pending
            .as_ref()
            .unwrap()
            .0
            .to_vec2::<f32>()?,
        vec![vec![1.; 512]],
    );
    assert_eq!(
        fork.raw[0].as_ref().unwrap().to_vec2::<f32>()?,
        vec![vec![1.; 512], vec![9.; 512]],
    );
    assert_eq!(
        committed.compressed[3].index.chunks[0].to_vec2::<f32>()?,
        vec![vec![1.; 128], vec![2.; 128]],
    );
    assert_eq!(
        fork.compressed[3].index.chunks[0].to_vec2::<f32>()?,
        vec![vec![1.; 128], vec![9.; 128]],
    );
    eprintln!(
        "native boundary committed position=2 fixed_units={fixed} predicted_units={predicted} resident_units={}",
        s.total_kv_cache_allocation_tokens(),
    );
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn deepseek41_metal_long_index_page_admission_rollback_and_fork() -> Result<()> {
    let device = Device::new_metal(0)?;
    // The retired predictor rounded both carriers at 256 rows. Keep it local
    // to this regression: it must demonstrably undercharge real Metal backing.
    let old_prediction = |position: usize| {
        let mut bytes = 0usize;
        for ratio in [2, 2, 2, 1] {
            let rows = position / ratio;
            for width in [512, 128] {
                let tail = rows % 256 * width * 4;
                bytes += rows / 256 * 256 * width * 4
                    + if tail == 0 {
                        0
                    } else {
                        tail.next_power_of_two()
                    };
            }
        }
        position.max(bytes.div_ceil(DYNAMIC_BYTES_PER_TOKEN))
    };
    let last_row = |tensor: &Tensor| -> Result<Vec<f32>> {
        Ok(tensor
            .narrow(0, tensor.dim(0)? - 1, 1)?
            .to_vec2::<f32>()?
            .remove(0))
    };
    let mut strict_undercharges = 0;
    for position in [1281, 1537, 2047, 2048, 2049, 2561, 3073, 4095, 4096, 4097] {
        let (mut s, fail) = stage();
        let calls = Arc::new(AtomicUsize::new(0));
        s.device = device.clone();
        s.context_length = 8192;
        s.arch = Box::new(NativeMayaStateMachine {
            device: device.clone(),
            fail_after_write: Arc::clone(&fail),
            forward_calls: Arc::clone(&calls),
        });
        let interior = matches!(position, 1281 | 1537 | 2561 | 3073);
        // Two native appends round every owner tail at interior cases; the
        // exact private seed itself still fits the old/new midpoint budget.
        let seq_len = if interior { 2 } else { 1 };
        let start = position - seq_len;
        let seed = DeepSeek41Cache::seeded_native_fixture(start, &device)?;
        device.synchronize()?;
        let before_report = seed.frontier_report()?;
        let before_units = seed.allocation_tokens();
        s.cache[0] = Some(LayerCache::DeepSeek41(Box::new(seed)));
        s.next_position = start;
        s.kv_cache_tokens = start;
        s.kv_cache_lane_capacity_tokens = start;
        s.kv_cache_allocation_tokens = before_units;
        s.kv_token_budget.add(start);
        s.kv_token_budget.add_allocated(before_units);
        s.charge_fixed_cache();
        let fixed = s.fixed_cache_budget_tokens();
        let before = s.total_kv_cache_allocation_tokens();
        let predicted = DeepSeek41Cache::predicted_allocation_tokens(position, &device)?;
        let old = old_prediction(position);
        let mut tight_resident = None;
        if interior {
            let resident = fixed + old + (predicted - old) / 2;
            assert!(fixed + old < resident && resident < fixed + predicted);
            // Preserve the production half-resident/half-copy-headroom split.
            s.set_max_total_kv_tokens(2 * resident)?;
            let error = s
                .forward(StageInput::Tokens(vec![2; seq_len]), seq_len, start)
                .err()
                .context("old/new midpoint admitted the long-index append")?;
            assert!(
                error.to_string().contains("resident KV allocation")
                    || error.to_string().contains("Maya history cannot be evicted"),
                "{error:#}",
            );
            assert_eq!(
                calls.load(Ordering::Relaxed),
                0,
                "native forward ran before rejection"
            );
            assert_eq!(s.next_position(), start);
            assert_eq!(s.total_kv_cache_tokens(), start);
            assert_eq!(s.total_kv_cache_allocation_tokens(), before);
            let Some(LayerCache::DeepSeek41(unchanged)) = &s.cache[0] else {
                panic!("admission rejection lost cache");
            };
            assert_eq!(unchanged.frontier_report()?, before_report);
            assert_eq!(last_row(unchanged.raw[0].as_ref().unwrap())?, vec![1.; 512]);
            for owner in &unchanged.compressed {
                assert_eq!(last_row(owner.index.chunks.last().unwrap())?, vec![1.; 128]);
            }
            tight_resident = Some(resident);
        }
        s.set_max_total_kv_tokens(2 * (fixed + predicted))?;
        let snapshot = if position == 4096 {
            Some(architectures::checkpoint_layer_cache(
                s.cache[0].as_ref().unwrap(),
            )?)
        } else {
            None
        };
        if let Some(snapshot) = &snapshot {
            let LayerCache::DeepSeek41(checkpoint) = snapshot else {
                unreachable!()
            };
            assert_eq!(checkpoint.compressed[0].index.len(), 2047);
            assert!(checkpoint.compressed[0].pending.is_some());
            fail.store(true, Ordering::Relaxed);
            let error = s
                .forward(StageInput::Tokens(vec![2]), 1, position - 1)
                .err()
                .context("page-closing post-write failure was not injected")?;
            assert!(
                error
                    .to_string()
                    .contains("injected native post-write failure"),
                "{error:#}"
            );
            assert_eq!(calls.load(Ordering::Relaxed), 1);
            assert_eq!(s.next_position(), position - 1);
            assert_eq!(s.total_kv_cache_tokens(), position - 1);
            assert_eq!(s.total_kv_cache_allocation_tokens(), before);
            let Some(LayerCache::DeepSeek41(restored)) = &s.cache[0] else {
                panic!("page rollback lost cache");
            };
            assert_eq!(restored.frontier_report()?, before_report);
            assert_eq!(last_row(restored.raw[0].as_ref().unwrap())?, vec![1.; 512]);
            for owner in &restored.compressed[..3] {
                assert_eq!(owner.index.len(), 2047);
                assert_eq!(last_row(owner.index.chunks.last().unwrap())?, vec![1.; 128]);
                assert_eq!(last_row(&owner.pending.as_ref().unwrap().0)?, vec![1.; 512]);
            }
            fail.store(false, Ordering::Relaxed);
        }
        s.forward(StageInput::Tokens(vec![2; seq_len]), seq_len, start)?;
        assert_eq!(
            calls.load(Ordering::Relaxed),
            if snapshot.is_some() { 2 } else { 1 }
        );
        assert_eq!(s.next_position(), position);
        let Some(LayerCache::DeepSeek41(committed)) = &s.cache[0] else {
            panic!("long-index commit lost cache");
        };
        committed.validate_frontier()?;
        let mut dynamic_bytes = 0;
        for owner in &committed.compressed {
            for tensor in owner.kv.chunks.iter().chain(&owner.index.chunks) {
                let (storage, _) = tensor.storage_and_layout();
                let candle_core::Storage::Metal(storage) = &*storage else {
                    panic!("fixture must retain native Metal storage");
                };
                dynamic_bytes += storage.buffer().length();
            }
        }
        let actual = position.max(dynamic_bytes.div_ceil(DYNAMIC_BYTES_PER_TOKEN));
        assert_eq!(committed.allocation_tokens(), actual);
        assert!(
            actual <= predicted,
            "position {position}: actual {actual} > predicted {predicted}"
        );
        assert_eq!(s.total_kv_cache_allocation_tokens(), fixed + actual);
        if actual > old {
            strict_undercharges += 1;
        }
        if interior {
            assert!(
                actual > old,
                "position {position}: fixture did not expose old undercharge"
            );
        }
        if let Some(snapshot) = snapshot {
            let mut fork = architectures::fork_layer_cache(&snapshot)?;
            let LayerCache::DeepSeek41(ref mut fork) = fork else {
                unreachable!()
            };
            fork.advance_native_fixture(9., &device, true)?;
            // Close the half-rate owners' first index2048 page, then carry an
            // odd token beyond it. The committed and checkpoint branches live.
            fork.advance_native_fixture(10., &device, true)?;
            device.synchronize()?;
            fork.validate_frontier()?;
            let LayerCache::DeepSeek41(checkpoint) = snapshot else {
                unreachable!()
            };
            assert_eq!(checkpoint.position(), 4095);
            assert_eq!(checkpoint.frontier_report()?, before_report);
            assert_eq!(fork.position(), 4097);
            assert_eq!(committed.position(), 4096);
            for owner in 0..3 {
                assert_eq!(checkpoint.compressed[owner].index.len(), 2047);
                assert_eq!(
                    last_row(checkpoint.compressed[owner].index.chunks.last().unwrap())?,
                    vec![1.; 128]
                );
                assert_eq!(
                    last_row(&checkpoint.compressed[owner].pending.as_ref().unwrap().0)?,
                    vec![1.; 512]
                );
                assert_eq!(committed.compressed[owner].index.len(), 2048);
                assert!(committed.compressed[owner].pending.is_none());
                assert_eq!(
                    last_row(committed.compressed[owner].index.chunks.last().unwrap())?,
                    vec![2.; 128]
                );
                assert_eq!(fork.compressed[owner].index.len(), 2048);
                assert_eq!(
                    last_row(fork.compressed[owner].index.chunks.last().unwrap())?,
                    vec![9.; 128]
                );
                assert_eq!(
                    last_row(&fork.compressed[owner].pending.as_ref().unwrap().0)?,
                    vec![10.; 512]
                );
            }
            assert_eq!(
                last_row(checkpoint.raw[0].as_ref().unwrap())?,
                vec![1.; 512]
            );
            assert_eq!(last_row(committed.raw[0].as_ref().unwrap())?, vec![2.; 512]);
            assert_eq!(last_row(fork.raw[0].as_ref().unwrap())?, vec![10.; 512]);
            assert!(
                fork.allocation_tokens()
                    <= DeepSeek41Cache::predicted_allocation_tokens(4097, &device)?
            );
        }
        eprintln!(
            "long-index admission position={position} actual_units={actual} dynamic_bytes={dynamic_bytes} old_units={old} predicted_units={predicted} fixed_units={fixed} tight_resident={tight_resident:?} calls={} rollback_fork={}",
            calls.load(Ordering::Relaxed),
            position == 4096,
        );
    }
    assert!(
        strict_undercharges > 0,
        "no real retained allocation exceeded the retired predictor"
    );
    Ok(())
}

#[cfg(target_os = "macos")]
#[test]
fn deepseek41_metal_cancelled_input_native_forks_match_cold_and_revoke() -> Result<()> {
    use crate::continuous::GenerationSession;
    use crate::sampling::SamplingParams;
    let device = Device::new_metal(0)?;
    let (mut s, fail) = stage();
    s.device = device.clone();
    s.context_length = 1024;
    s.arch = Box::new(NativeMayaStateMachine {
        device: device.clone(),
        fail_after_write: fail,
        forward_calls: Arc::new(AtomicUsize::new(0)),
    });
    let checkpoint_slots = FIXED_CACHE_BYTES.div_ceil(DYNAMIC_BYTES_PER_TOKEN) + s.context_length;
    // Stopped session + retained checkpoint + two forks must fit the existing
    // half-resident fork gate, on top of the independent half-copy split.
    s.set_max_total_kv_tokens(4 * 4 * checkpoint_slots)?;
    s.set_prompt_cache_limits(
        2 * (FIXED_CACHE_BYTES + s.context_length * DYNAMIC_BYTES_PER_TOKEN),
        1,
        std::time::Duration::from_secs(3600),
    );
    let scope = "reserved:public-native-cancel";
    assert!(s.register_reserved_prompt_scope(scope.into()));
    let prompt: Vec<u32> = (0..131).map(|i| i % 17).collect();
    let params = SamplingParams {
        temperature: 0.,
        seed: Some(42),
        max_tokens: 1,
        ..Default::default()
    };
    let mut stopped = GenerationSession::new(&s, prompt.clone(), params.clone(), vec![]);
    stopped.enable_prompt_cache(scope.into());
    stopped.set_speculative_decoding_enabled(&s, false);
    assert!(stopped.step_with_prefill_budget(&mut s, 128)?.is_none());
    assert_eq!(stopped.next_position(&s), 128);
    let charge = s.total_kv_cache_allocation_tokens();
    assert!(stopped.retain_cancelled_input_prefix(&mut s, scope));
    assert_eq!(s.total_kv_cache_allocation_tokens(), charge + 1);
    assert_eq!(s.prompt_cache_match_tokens(scope, &prompt[..128]), (0, 0));
    assert_eq!(s.prompt_cache_match_tokens(scope, &prompt), (128, 0));
    let (mut a, no_logits, skipped) = s.reuse_prompt(scope, &prompt, false)?.unwrap();
    let mut other = prompt.clone();
    other[128..].copy_from_slice(&[31, 32, 33]);
    let (mut b, _, _) = s.reuse_prompt(scope, &other, false)?.unwrap();
    assert!(no_logits.is_none());
    assert_eq!(skipped, 128);
    let StageOutput::Logits(warm) =
        s.prefill_with_session(&mut a, StageInput::Tokens(prompt[128..].to_vec()), 3, 128)?
    else {
        unreachable!()
    };
    let StageOutput::Logits(diverged) =
        s.prefill_with_session(&mut b, StageInput::Tokens(other[128..].to_vec()), 3, 128)?
    else {
        unreachable!()
    };
    let mut cold = s.new_session_state();
    s.prefill_cache_only_with_session(
        &mut cold,
        StageInput::Tokens(prompt[..128].to_vec()),
        128,
        0,
    )?;
    let StageOutput::Logits(reference) = s.prefill_with_session(
        &mut cold,
        StageInput::Tokens(prompt[128..].to_vec()),
        3,
        128,
    )?
    else {
        unreachable!()
    };
    let warm = warm.to_vec1::<f32>()?;
    let reference = reference.to_vec1::<f32>()?;
    let diverged = diverged.to_vec1::<f32>()?;
    assert!(warm.iter().all(|x| x.is_finite()));
    assert_eq!(warm, reference);
    assert_ne!(
        warm, diverged,
        "diverging fork must yield distinct cache-derived logits"
    );
    let max_abs_diff = warm
        .iter()
        .zip(&reference)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    let cache = |state: &PipelineStageSessionState| {
        let Some(LayerCache::DeepSeek41(cache)) = &state.cache[0] else {
            panic!("missing native cache")
        };
        cache.clone()
    };
    let a_cache = cache(&a);
    let b_cache = cache(&b);
    let cold_cache = cache(&cold);
    assert_eq!(a_cache.position(), 131);
    assert_eq!(
        a_cache.raw[0].as_ref().unwrap().to_vec2::<f32>()?,
        cold_cache.raw[0].as_ref().unwrap().to_vec2::<f32>()?
    );
    assert_ne!(
        a_cache.raw[0].as_ref().unwrap().to_vec2::<f32>()?,
        b_cache.raw[0].as_ref().unwrap().to_vec2::<f32>()?
    );
    assert_eq!(
        a_cache.compressed[0]
            .pending
            .as_ref()
            .unwrap()
            .0
            .to_vec2::<f32>()?,
        cold_cache.compressed[0]
            .pending
            .as_ref()
            .unwrap()
            .0
            .to_vec2::<f32>()?
    );
    assert_ne!(
        a_cache.compressed[0]
            .pending
            .as_ref()
            .unwrap()
            .0
            .to_vec2::<f32>()?,
        b_cache.compressed[0]
            .pending
            .as_ref()
            .unwrap()
            .0
            .to_vec2::<f32>()?
    );
    assert_eq!(
        a_cache.compressed[3].index.chunks[0].to_vec2::<f32>()?,
        cold_cache.compressed[3].index.chunks[0].to_vec2::<f32>()?
    );
    assert_ne!(
        a_cache.compressed[3].index.chunks[0].to_vec2::<f32>()?,
        b_cache.compressed[3].index.chunks[0].to_vec2::<f32>()?
    );
    // Four charged fixed-state owners exhaust fork/copy headroom. A miss
    // must preserve the immutable entry for admission after peers release.
    assert!(s.reuse_prompt(scope, &prompt, false)?.is_none());
    assert_eq!(s.prompt_cache_match_tokens(scope, &prompt), (0, 0));
    drop((a_cache, b_cache, cold_cache, a, b, cold));
    let (unchanged, _, _) = s.reuse_prompt(scope, &prompt, false)?.unwrap();
    assert_eq!(cache(&unchanged).position(), 128);
    drop(unchanged);
    let mut resumed = GenerationSession::new(&s, prompt.clone(), params.clone(), vec![]);
    resumed.enable_prompt_cache(scope.into());
    resumed.set_speculative_decoding_enabled(&s, false);
    resumed.step_with_prefill_budget(&mut s, 128)?;
    let mut cold = GenerationSession::new(&s, prompt, params, vec![]);
    cold.set_speculative_decoding_enabled(&s, false);
    while !cold.is_finished() {
        cold.step_with_prefill_budget(&mut s, 128)?;
    }
    assert_eq!(resumed.reused_prompt_tokens(), 128);
    assert_eq!(resumed.generated(), cold.generated());
    eprintln!(
        "native synthetic Maya cancellation: chunk=128 cursor=128 prompt=131 finite_logits={} max_abs_diff={max_abs_diff} tokens={:?} raw/page/carry=independent",
        warm.len(),
        resumed.generated()
    );
    resumed.discard_cache(&mut s);
    cold.discard_cache(&mut s);
    s.revoke_reserved_prompt_scope(scope);
    drop(stopped);
    device.synchronize()?;
    assert_eq!(s.total_kv_cache_tokens(), 0);
    assert_eq!(s.total_kv_cache_allocation_tokens(), 0);
    Ok(())
}

#[test]
fn deepseek41_ram_reuse_evicts_unpinned_snapshots_to_satisfy_half_resident_fork_gate() -> Result<()>
{
    use std::time::Duration;

    let (mut s, _) = stage();
    s.context_length = 4096;
    let fixed = FIXED_CACHE_BYTES.div_ceil(DYNAMIC_BYTES_PER_TOKEN);
    // `set_max_total_kv_tokens(14 * fixed + 4096)` sets `max_total_kv_tokens = 7 * fixed + 2048`
    // (half-copy split), so the fork gate `max / 2` is `3.5 * fixed + 1024`:
    //   - 3 snapshots + active capture fit comfortably under `max` (4 * fixed <= 7 * fixed)
    //   - forking a 4th exceeds `max / 2` (4 * fixed > 3.5 * fixed + 1024)
    //   - evicting older unpinned snapshots drops total to <= 2 * fixed + fork <= max / 2.
    s.set_max_total_kv_tokens(14 * fixed + 4096)?;
    s.set_prompt_cache_limits(
        8 * (FIXED_CACHE_BYTES + 2048 * DYNAMIC_BYTES_PER_TOKEN),
        4,
        Duration::from_secs(3600),
    );
    let logits = Tensor::zeros((1, 8), DType::F32, &Device::Cpu)?;
    let make_state = |s: &mut PipelineStage, tokens: &[u32]| -> Result<PipelineStageSessionState> {
        let mut st = s.new_session_state();
        s.prefill_with_session(
            &mut st,
            StageInput::Tokens(tokens.to_vec()),
            tokens.len(),
            0,
        )?;
        Ok(st)
    };
    let p_shared: Vec<u32> = (0..64).collect();
    let p_turn: Vec<u32> = (0..96).collect();
    let p_full: Vec<u32> = (0..128).collect();
    let scope = "owner-fork-evict";
    for (tokens, shared) in [(&p_shared, true), (&p_turn, false), (&p_full, false)] {
        let st = make_state(&mut s, tokens)?;
        let ticket = s
            .capture_prompt(scope, tokens, false, &st, &logits, shared)?
            .expect("snapshot must fit under max");
        s.publish_prompt(&ticket);
        drop(ticket);
        drop(st);
    }
    assert_eq!(s.prompt_cache.entries.len(), 3);
    // Turn 2 extends `p_full`: `reuse_prompt` must evict stale unpinned snapshots
    // until `p_full` satisfies the `<= max / 2` fork gate, then return a RAM hit.
    let mut next_turn = p_full.clone();
    next_turn.extend(128..160);
    let (forked, _, reused) = s
        .reuse_prompt(scope, &next_turn, false)?
        .expect("reuse_prompt must evict stale snapshots and hit RAM");
    assert_eq!(reused, 128);
    assert_eq!(forked.next_position, 128);
    drop(forked);
    s.clear_prompt_cache();
    assert_eq!(s.total_kv_cache_tokens(), 0);
    assert_eq!(s.total_kv_cache_allocation_tokens(), 0);
    Ok(())
}

#[test]
fn deepseek41_disk_kv_cache_roundtrip_even_odd_and_incremental_blocks() -> Result<()> {
    use crate::architectures::deepseek41::engram::History;
    use crate::disk_kv_cache::{CheckpointKind, SnapshotSource};
    use std::time::Duration;

    let mut devices = vec![Device::Cpu];
    if let Some(metal) = crate::test_metal_device() {
        devices.push(metal);
    }

    let assert_caches_equal = |a: &DeepSeek41Cache, b: &DeepSeek41Cache| -> Result<()> {
        assert_eq!(a.position(), b.position());
        assert_eq!(a.history.compressed_tail(), b.history.compressed_tail());
        for layer in 0..40 {
            let av = a.raw[layer]
                .as_ref()
                .expect("raw a")
                .flatten_all()?
                .to_vec1::<f32>()?;
            let bv = b.raw[layer]
                .as_ref()
                .expect("raw b")
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(av, bv, "raw window mismatch at layer {layer}");
        }
        for owner in 0..4 {
            assert_eq!(a.compressed[owner].kv.len(), b.compressed[owner].kv.len());
            assert_eq!(
                a.compressed[owner].kv.chunks.len(),
                b.compressed[owner].kv.chunks.len()
            );
            for (ci, (ac, bc)) in a.compressed[owner]
                .kv
                .chunks
                .iter()
                .zip(&b.compressed[owner].kv.chunks)
                .enumerate()
            {
                assert_eq!(
                    ac.flatten_all()?.to_vec1::<f32>()?,
                    bc.flatten_all()?.to_vec1::<f32>()?,
                    "compressed kv mismatch owner={owner} chunk={ci}"
                );
            }
            assert_eq!(
                a.compressed[owner].index.len(),
                b.compressed[owner].index.len()
            );
            assert_eq!(
                a.compressed[owner].index.chunks.len(),
                b.compressed[owner].index.chunks.len()
            );
            for (ci, (ac, bc)) in a.compressed[owner]
                .index
                .chunks
                .iter()
                .zip(&b.compressed[owner].index.chunks)
                .enumerate()
            {
                assert_eq!(
                    ac.flatten_all()?.to_vec1::<f32>()?,
                    bc.flatten_all()?.to_vec1::<f32>()?,
                    "compressed index mismatch owner={owner} chunk={ci}"
                );
            }
            match (&a.compressed[owner].pending, &b.compressed[owner].pending) {
                (Some((ak, ag)), Some((bk, bg))) => {
                    assert_eq!(
                        ak.flatten_all()?.to_vec1::<f32>()?,
                        bk.flatten_all()?.to_vec1::<f32>()?
                    );
                    assert_eq!(
                        ag.flatten_all()?.to_vec1::<f32>()?,
                        bg.flatten_all()?.to_vec1::<f32>()?
                    );
                }
                (None, None) => {}
                _ => panic!("pending presence mismatch at owner {owner}"),
            }
        }
        Ok(())
    };

    for device in devices {
        let dir = tempfile::tempdir()?;
        let scope = "maya-disk-test";
        let max_bytes = 512 * 1024 * 1024u64;

        // 1. Minimum odd position (1): compressed[0..3] have 0 rows, pending is Some.
        let mut c1 = DeepSeek41Cache::seeded_native_fixture(1, &device)?;
        c1.history = History::from_compressed([42, -1, -1])?;
        let t1 = vec![10u32; 1];
        let l1 = Tensor::full(0.25f32, (1, 8), &device)?;
        crate::disk_kv_cache::save_snapshot(
            dir.path(),
            max_bytes,
            SnapshotSource {
                scope,
                draft: false,
                tokens: &t1,
                image_keys: &[],
                mrope_positions: None,
                mrope_decode_delta: None,
                cache: &[Some(LayerCache::DeepSeek41(Box::new(c1.clone())))],
                speculative: None,
                sliding_layers: &[],
                sliding_draft_layers: &[],
                prefix_tags: &[],
                logits: Some(&l1),
                has_embedded_prompt: false,
                fixed_cache_allocation_tokens: 0,
                kind: CheckpointKind::Turn,
            },
        )?;
        crate::disk_kv_cache::flush_disk_kv_cache();
        let r1 =
            crate::disk_kv_cache::load_best_snapshot(dir.path(), scope, &t1, &[], false, &device)?
                .expect("position 1 snapshot must restore");
        assert_eq!(r1.reused, 1);
        let Some(LayerCache::DeepSeek41(rc1)) = &r1.cache[0] else {
            panic!("missing DeepSeek41 cache");
        };
        assert_caches_equal(&c1, rc1)?;

        // 2. Odd position across block boundary (1025 = 1 whole block + 1 odd tail token):
        //    tests ratio=2 having 0 tail rows + pending=Some, ratio=1 having 1 tail row.
        let tokens_long: Vec<u32> = (0..2200).map(|i| (i * 13 + 7) % 1000).collect();
        let mut c1025 = DeepSeek41Cache::seeded_native_fixture(1025, &device)?;
        c1025.history = History::from_compressed([1234, 56, -1])?;
        let l1025 = Tensor::full(0.5f32, (1, 8), &device)?;
        crate::disk_kv_cache::save_snapshot(
            dir.path(),
            max_bytes,
            SnapshotSource {
                scope,
                draft: false,
                tokens: &tokens_long[..1025],
                image_keys: &[],
                mrope_positions: None,
                mrope_decode_delta: None,
                cache: &[Some(LayerCache::DeepSeek41(Box::new(c1025.clone())))],
                speculative: None,
                sliding_layers: &[],
                sliding_draft_layers: &[],
                prefix_tags: &[],
                logits: Some(&l1025),
                has_embedded_prompt: false,
                fixed_cache_allocation_tokens: 0,
                kind: CheckpointKind::Turn,
            },
        )?;
        crate::disk_kv_cache::flush_disk_kv_cache();
        let r1025 = crate::disk_kv_cache::load_best_snapshot(
            dir.path(),
            scope,
            &tokens_long[..1100],
            &[],
            false,
            &device,
        )?
        .expect("position 1025 snapshot must restore");
        assert_eq!(r1025.reused, 1025);
        let Some(LayerCache::DeepSeek41(rc1025)) = &r1025.cache[0] else {
            panic!("missing DeepSeek41 cache");
        };
        assert_caches_equal(&c1025, rc1025)?;

        // 3. Even position extending the same prefix (2100 = 2 whole blocks + 52 even tail tokens):
        //    reuses blk_0 incrementally, writes blk_1 + checkpoint with pending=None.
        let mut c2100 = DeepSeek41Cache::seeded_native_fixture(2100, &device)?;
        c2100.history = History::from_compressed([99000, 1234, 56])?;
        let l2100 = Tensor::full(0.75f32, (1, 8), &device)?;
        crate::disk_kv_cache::save_snapshot(
            dir.path(),
            max_bytes,
            SnapshotSource {
                scope,
                draft: false,
                tokens: &tokens_long[..2100],
                image_keys: &[],
                mrope_positions: None,
                mrope_decode_delta: None,
                cache: &[Some(LayerCache::DeepSeek41(Box::new(c2100.clone())))],
                speculative: None,
                sliding_layers: &[],
                sliding_draft_layers: &[],
                prefix_tags: &[],
                logits: Some(&l2100),
                has_embedded_prompt: false,
                fixed_cache_allocation_tokens: 0,
                kind: CheckpointKind::Turn,
            },
        )?;
        crate::disk_kv_cache::flush_disk_kv_cache();
        let r2100 = crate::disk_kv_cache::load_best_snapshot(
            dir.path(),
            scope,
            &tokens_long,
            &[],
            false,
            &device,
        )?
        .expect("position 2100 snapshot must restore");
        assert_eq!(r2100.reused, 2100);
        let Some(LayerCache::DeepSeek41(rc2100)) = &r2100.cache[0] else {
            panic!("missing DeepSeek41 cache");
        };
        assert_caches_equal(&c2100, rc2100)?;
    }

    // Verify PipelineStage reports supports_disk_kv_cache() == true for deepseek41
    // and end-to-end capture -> RAM clear -> disk reuse works.
    let (mut s, _) = stage();
    assert!(
        s.supports_disk_kv_cache(),
        "deepseek41 stage must support disk KV cache"
    );
    let dir = tempfile::tempdir()?;
    s.disk_cache_dir_override = Some(dir.path().to_path_buf());
    s.context_length = 8192;
    let fixed = FIXED_CACHE_BYTES.div_ceil(DYNAMIC_BYTES_PER_TOKEN);
    s.set_max_total_kv_tokens(8 * fixed)?;
    s.set_prompt_cache_limits(
        4 * (FIXED_CACHE_BYTES + 8192 * DYNAMIC_BYTES_PER_TOKEN),
        4,
        Duration::from_secs(3600),
    );
    let min_toks = crate::disk_kv_cache::min_tokens();
    let prompt: Vec<u32> = (0..min_toks + 17).map(|i| (i % 19) as u32).collect();
    let mut st = s.new_session_state();
    // Seed a valid DeepSeek41Cache directly at `min_toks + 17` (`NativeMayaStateMachine`
    // is a small stub, whereas `seeded_native_fixture` builds the full 40-layer cache).
    let seeded = DeepSeek41Cache::seeded_native_fixture(min_toks, &Device::Cpu)?;
    let expected = seeded.clone();
    let alloc = seeded.allocation_tokens();
    st.cache[0] = Some(LayerCache::DeepSeek41(Box::new(seeded)));
    st.next_position = min_toks;
    st.kv_cache_tokens = min_toks;
    st.kv_cache_allocation_tokens = alloc;
    st.fixed_cache_allocation_tokens = fixed;
    st.kv_token_budget.replace(0, min_toks);
    st.kv_token_budget.replace_allocated(0, alloc);
    st.kv_token_budget.replace_fixed_allocated(0, fixed);
    let logits = Tensor::full(0.125f32, (1, 8), &Device::Cpu)?;
    let ticket = s
        .capture_prompt(
            "owner-disk",
            &prompt[..min_toks],
            false,
            &st,
            &logits,
            false,
        )?
        .expect("capture_prompt succeeded");
    s.publish_prompt(&ticket);
    drop(ticket);
    drop(st);
    crate::disk_kv_cache::flush_disk_kv_cache();
    // Wipe RAM snapshots completely to simulate app/worker restart.
    s.clear_prompt_cache();
    assert_eq!(s.prompt_cache.entries.len(), 0);
    let (mut restored, _, reused) = s
        .reuse_prompt("owner-disk", &prompt, false)?
        .expect("reuse_prompt must restore DeepSeek41 from disk after RAM clear");
    assert_eq!(reused, min_toks);
    assert_eq!(restored.next_position, min_toks);
    {
        let Some(LayerCache::DeepSeek41(restored_cache)) = &restored.cache[0] else {
            panic!("missing restored DeepSeek41 cache");
        };
        assert_caches_equal(&expected, restored_cache)?;
    }
    // Advance both the disk-restored session and an in-memory reference session
    // across the 17 suffix tokens and assert identical post-restore logits and caches.
    let StageOutput::Logits(restored_logits) = s.prefill_with_session(
        &mut restored,
        StageInput::Tokens(prompt[min_toks..].to_vec()),
        17,
        min_toks,
    )?
    else {
        unreachable!()
    };
    assert_eq!(restored.next_position, min_toks + 17);
    let mut reference_st = s.new_session_state();
    let ref_alloc = expected.allocation_tokens();
    reference_st.cache[0] = Some(LayerCache::DeepSeek41(Box::new(expected)));
    reference_st.next_position = min_toks;
    reference_st.kv_cache_tokens = min_toks;
    reference_st.kv_cache_allocation_tokens = ref_alloc;
    reference_st.fixed_cache_allocation_tokens = fixed;
    reference_st.kv_token_budget.replace(0, min_toks);
    reference_st.kv_token_budget.replace_allocated(0, ref_alloc);
    reference_st
        .kv_token_budget
        .replace_fixed_allocated(0, fixed);
    let StageOutput::Logits(reference_logits) = s.prefill_with_session(
        &mut reference_st,
        StageInput::Tokens(prompt[min_toks..].to_vec()),
        17,
        min_toks,
    )?
    else {
        unreachable!()
    };
    assert_eq!(
        restored_logits.to_vec1::<f32>()?,
        reference_logits.to_vec1::<f32>()?
    );
    {
        let Some(LayerCache::DeepSeek41(restored_after)) = &restored.cache[0] else {
            panic!("missing post-step restored DeepSeek41 cache");
        };
        let Some(LayerCache::DeepSeek41(reference_after)) = &reference_st.cache[0] else {
            panic!("missing post-step reference DeepSeek41 cache");
        };
        assert_caches_equal(reference_after, restored_after)?;
    }
    drop((restored, reference_st));
    assert_eq!(s.total_kv_cache_tokens(), 0);
    assert_eq!(s.total_kv_cache_allocation_tokens(), 0);
    Ok(())
}

#[test]
fn generate_cancellable_aborts_between_prefill_chunks_and_clears_cache() -> Result<()> {
    let (mut s, _) = stage();
    let opts = crate::options::EngineOptions {
        prefill_chunk_tokens: Some(4),
        ..Default::default()
    };
    s.set_options(opts)?;
    let checks = Arc::new(AtomicUsize::new(0));
    let checks_cb = Arc::clone(&checks);
    let mut token_callbacks = 0usize;
    let params = crate::sampling::SamplingParams {
        temperature: 0.0,
        max_tokens: 4,
        ..Default::default()
    };
    let generated = s.generate_cancellable(
        vec![0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
        &params,
        &[],
        0,
        move || checks_cb.fetch_add(1, Ordering::Relaxed) >= 1,
        |_| {
            token_callbacks += 1;
            true
        },
    )?;
    assert!(generated.is_empty(), "aborted prefill must emit no tokens");
    assert_eq!(token_callbacks, 0);
    assert_eq!(checks.load(Ordering::Relaxed), 2);
    assert_eq!(
        s.next_position(),
        0,
        "aborted prefill must clear partial active cache"
    );
    assert_eq!(s.kv_cache_tokens(), 0);
    assert!(!s.has_cache_identity());
    Ok(())
}
