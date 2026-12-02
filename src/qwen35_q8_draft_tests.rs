//! A small real Qwen3.5 stage on Metal with packed 8-bit KV attended in
//! place: speculative drafting, verification rollback and prompt reuse must
//! all leave the same state as scalar decode over the same cache format.

use super::*;
use crate::architectures::qwen35::Qwen35Stage;
use crate::architectures::{KvCache, LayerCache, ModelArchitecture};
use crate::gguf_loader::{LayerRange, StageTensors, parse_gguf_metadata};
use crate::turboquant::TurboQuantConfig;
use candle_core::quantized::gguf_file::Value;
use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{Device, Tensor};
use std::sync::Arc;

const HIDDEN: usize = 64;
const HEAD_DIM: usize = 64;
const VOCAB: usize = 3;
const CONTEXT: usize = 256;
const BLOCK: usize = 8;
/// Shorter than the prompt, so prefill captures only the newest rows.
const DRAFT_WINDOW: usize = 24;

fn metadata() -> Result<crate::GgufMetadata> {
    let mut values = std::collections::HashMap::from([(
        "general.architecture".to_string(),
        Value::String("qwen35".into()),
    )]);
    for (key, value) in [
        ("block_count", 2),
        ("embedding_length", HIDDEN),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("attention.key_length", HEAD_DIM),
        ("context_length", CONTEXT),
        ("vocab_size", VOCAB),
        ("full_attention_interval", 2),
        ("rope.dimension_count", 32),
        ("ssm.state_size", 16),
        ("ssm.group_count", 2),
        ("ssm.time_step_rank", 4),
        ("ssm.inner_size", 64),
        ("ssm.conv_kernel", 4),
    ] {
        values.insert(format!("qwen35.{key}"), Value::U32(value as u32));
    }
    parse_gguf_metadata(&values)
}

fn target(device: &Device) -> Result<Qwen35Stage> {
    let mut tensors = std::collections::HashMap::new();
    let mut salt = 0usize;
    let mut add = |name: &str, shape: &[usize], scale: f32, offset: f32| -> Result<()> {
        salt += 1;
        let count = shape.iter().product::<usize>();
        // Fixed, well-spread values: the test compares sampled streams.
        let data = (0..count)
            .map(|index| ((index * 37 + salt * 101) as f32 * 0.618).sin() * scale + offset)
            .collect::<Vec<_>>();
        let tensor = Tensor::from_vec(data, shape, device)?;
        tensors.insert(
            name.to_string(),
            Arc::new(QTensor::quantize(&tensor, GgmlDType::F32)?),
        );
        Ok(())
    };
    add("token_embd.weight", &[VOCAB, HIDDEN], 1.0, 0.0)?;
    add("output_norm.weight", &[HIDDEN], 0.0, 1.0)?;
    // A small head keeps the three tokens close, so sampling both accepts
    // and rejects the draft's proposals.
    add("output.weight", &[VOCAB, HIDDEN], 0.02, 0.0)?;
    for layer in 0..2 {
        for (name, shape) in [
            ("attn_norm.weight", vec![HIDDEN]),
            ("post_attention_norm.weight", vec![HIDDEN]),
        ] {
            add(&format!("blk.{layer}.{name}"), &shape, 0.0, 1.0)?;
        }
        for (name, shape) in [
            ("ffn_gate.weight", vec![128, HIDDEN]),
            ("ffn_up.weight", vec![128, HIDDEN]),
            ("ffn_down.weight", vec![HIDDEN, 128]),
        ] {
            add(&format!("blk.{layer}.{name}"), &shape, 0.08, 0.0)?;
        }
    }
    for (name, shape, scale, offset) in [
        ("attn_qkv.weight", vec![128, HIDDEN], 0.1, 0.0),
        ("attn_gate.weight", vec![64, HIDDEN], 0.1, 0.0),
        ("ssm_alpha.weight", vec![4, HIDDEN], 0.1, 0.0),
        ("ssm_beta.weight", vec![4, HIDDEN], 0.1, 0.0),
        ("ssm_conv1d.weight", vec![128, 4], 0.3, 0.0),
        ("ssm_a", vec![4], 0.1, -0.3),
        ("ssm_dt.bias", vec![4], 0.1, 0.0),
        ("ssm_norm.weight", vec![16], 0.0, 1.0),
        ("ssm_out.weight", vec![HIDDEN, 64], 0.1, 0.0),
    ] {
        add(&format!("blk.0.{name}"), &shape, scale, offset)?;
    }
    for (name, shape, scale, offset) in [
        ("attn_q.weight", vec![2 * HEAD_DIM * 2, HIDDEN], 0.1, 0.0),
        ("attn_k.weight", vec![HEAD_DIM, HIDDEN], 0.1, 0.0),
        ("attn_v.weight", vec![HEAD_DIM, HIDDEN], 0.1, 0.0),
        ("attn_output.weight", vec![HIDDEN, 2 * HEAD_DIM], 0.1, 0.0),
        ("attn_q_norm.weight", vec![HEAD_DIM], 0.0, 1.0),
        ("attn_k_norm.weight", vec![HEAD_DIM], 0.0, 1.0),
    ] {
        add(&format!("blk.1.{name}"), &shape, scale, offset)?;
    }
    Qwen35Stage::from_stage_tensors(
        StageTensors {
            range: LayerRange::solo(2),
            metadata: metadata()?,
            tensors,
            raw_tensors: std::collections::HashMap::new(),
            raw_source: None,
            device: device.clone(),
        },
        Some(Arc::new(TurboQuantConfig::try_new(8, HEAD_DIM, 42)?)),
    )
}

fn stage(device: &Device, draft: bool) -> Result<PipelineStage> {
    let arch = target(device)?;
    assert!(arch.attends_packed_q8_kv());
    let mut stage = crate::session_state_tests::test_stage();
    // One attention layer, one KV head: packed codes plus a norm per vector.
    let kv_bytes_per_token = 2 * (HEAD_DIM as u64 + 4);
    stage.fixed_cache_bytes = arch.fixed_cache_bytes(0)?;
    stage.packed_q8_attention = arch.attends_packed_q8_kv();
    stage.quant_config = Some(Arc::new(TurboQuantConfig::try_new(8, HEAD_DIM, 42)?));
    stage.device = device.clone();
    stage.cache = vec![None, None];
    stage.layer_range = LayerRange::solo(2);
    stage.hidden_dim = HIDDEN;
    stage.vocab_size = VOCAB;
    stage.context_length = CONTEXT;
    stage.kv_bytes_per_token = kv_bytes_per_token;
    stage.kv_budget_bytes_per_token = kv_bytes_per_token;
    if draft {
        let draft: crate::architectures::speculative_draft::SpeculativeDraft =
            crate::architectures::dflash2::DFlash2Draft::test_zero_draft_on(
                BLOCK,
                CONTEXT,
                DRAFT_WINDOW,
                device,
            )?
            .into();
        stage.speculative_rollback_bytes =
            arch.fixed_cache_bytes(BLOCK)? - arch.fixed_cache_bytes(0)?;
        stage.fixed_cache_bytes += draft.cache_budget_bytes()?;
        stage.speculative_cache = Some(draft.new_cache());
        stage.speculative = Some(draft);
    }
    stage.arch = Box::new(arch);
    Ok(stage)
}

fn session(stage: &PipelineStage, prompt: &[u32], seed: u64, scope: &str) -> GenerationSession {
    let mut session = GenerationSession::new(
        stage,
        prompt.to_vec(),
        SamplingParams {
            temperature: 0.85,
            top_k: 0,
            top_p: 1.0,
            max_tokens: 40,
            min_tokens: 40,
            seed: None,
            ..Default::default()
        },
        vec![],
    );
    // Unseeded publicly so the draft path runs; pair the private streams.
    session.rng = SamplingRng::seeded(seed);
    session.enable_prompt_cache(scope.into());
    session
}

/// Tokens held by the packed attention cache, which must be the only kind.
fn packed_tokens(session: &GenerationSession) -> usize {
    let mut tokens = None;
    for layer in session.cache.cache.iter().flatten() {
        match layer {
            LayerCache::Attention(KvCache::Quantized(cache)) => {
                assert!(cache.allocated_bytes() >= cache.live_bytes());
                tokens = Some(cache.seq_len());
            }
            LayerCache::Attention(_) => panic!("attention left the packed 8-bit cache"),
            _ => (),
        }
    }
    tokens.expect("the stage has an attention layer")
}

fn run(
    scalar: &mut PipelineStage,
    drafted: &mut PipelineStage,
    prompt: &[u32],
    seed: u64,
    scope: &str,
) -> Result<(Vec<u32>, usize, crate::continuous::SpeculativeStats)> {
    let mut a = session(scalar, prompt, seed, scope);
    let mut b = session(drafted, prompt, seed, scope);
    assert!(b.speculative_eligible(drafted));
    while !a.is_finished() {
        assert_eq!(a.step(scalar)?, b.step(drafted)?);
        if b.pending_tokens.is_empty() {
            assert_eq!(a.generated, b.generated);
            assert_eq!(a.cache.next_position, b.cache.next_position);
            assert_eq!(packed_tokens(&a), packed_tokens(&b));
            assert_eq!(packed_tokens(&b), b.cache.kv_cache_tokens);
        }
    }
    assert!(b.is_finished());
    let stats = b.speculative_stats();
    let reused = b.reused_prompt_tokens();
    assert_eq!(a.reused_prompt_tokens(), reused);
    let generated = b.generated.clone();
    for (stage, session) in [(&mut *scalar, &mut a), (&mut *drafted, &mut b)] {
        session.publish_prompt_cache(stage);
        session.discard_cache(stage);
    }
    Ok((generated, reused, stats))
}

#[test]
fn packed_q8_kv_drafts_verifies_and_reuses_prompts_like_scalar_decode() -> Result<()> {
    let Some(device) = crate::test_metal_device() else {
        return Ok(());
    };
    let mut scalar = stage(&device, false)?;
    let mut drafted = stage(&device, true)?;
    for stage in [&mut scalar, &mut drafted] {
        // Packed bytes are the whole per-token charge, and the caches are
        // exact private buffers, so the tight copy reserve applies.
        assert_eq!(
            stage.kv_budget_bytes_per_token(),
            stage.kv_bytes_per_token()
        );
        assert!(
            !stage.supports_disk_kv_cache(),
            "packed 8-bit KV stages must honestly disable disk KV persistence"
        );
        assert!(stage.disk_prompt_cache_dir().is_none());
        stage.set_max_total_kv_tokens(1 << 20)?;
        let headroom = (1usize << 20) - stage.speculative_rollback_reserve_tokens();
        assert_eq!(
            stage.max_resident_kv_allocation_tokens(),
            Some(headroom - headroom.div_ceil(8))
        );
    }

    let prompt = (0..72)
        .map(|index| (index * 7 % 5 % 3) as u32)
        .collect::<Vec<_>>();
    let (mut passes, mut accepted, mut rejected) = (0, 0, 0);
    for seed in 1..=4 {
        let scope = format!("owner-{seed}");
        let (cold, cold_reused, stats) = run(&mut scalar, &mut drafted, &prompt, seed, &scope)?;
        assert_eq!(cold_reused, 0);
        passes += stats.passes;
        accepted += stats.accepted_tokens;
        rejected += stats.drafted_tokens - stats.accepted_tokens;

        // The same owner's repeat forks the packed snapshot and its draft
        // window, then generates exactly what the cold request did.
        let (warm, warm_reused, stats) = run(&mut scalar, &mut drafted, &prompt, seed, &scope)?;
        assert_eq!(warm_reused, prompt.len());
        assert_eq!(warm, cold);
        passes += stats.passes;
        accepted += stats.accepted_tokens;
        rejected += stats.drafted_tokens - stats.accepted_tokens;
    }
    // The zero-weight draft always proposes one token, so each request drafts
    // until the acceptance floor ends it; every pass before that verifies
    // and rolls back over the packed cache.
    eprintln!("packed q8 drafting: {passes} passes, {accepted} accepted, {rejected} rejected");
    assert!(
        passes >= 8 && accepted > 0 && rejected > 0,
        "expected accepted and rejected drafts, got {passes} passes, {accepted} accepted, {rejected} rejected"
    );
    for stage in [&mut scalar, &mut drafted] {
        assert!(stage.prompt_cache_bytes() > 0);
        stage.clear_prompt_cache();
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
    }
    device.synchronize()?;
    Ok(())
}

#[test]
fn open_kv_format_picks_8_bit_only_where_f16_cannot_hold_the_context() -> Result<()> {
    let metadata = metadata()?;
    let range = LayerRange::solo(2);
    // One attention layer, one KV head of 64: 256 F16 bytes per token.
    let f16_bytes_per_token = metadata.kv_bytes_per_token(0, 2);
    assert_eq!(f16_bytes_per_token, 256);
    // 292 slots leave 255 resident after the 1/8 copy reserve; 293 leave 256.
    assert_eq!(crate::f16_resident_kv_slots(292 * 256, 256), 255);
    assert_eq!(crate::f16_resident_kv_slots(293 * 256 + 255, 256), 256);
    assert_eq!(crate::f16_resident_kv_slots(0, 256), 0);
    assert_eq!(crate::f16_resident_kv_slots(1 << 40, 0), usize::MAX);

    // Off Metal nothing attends packed records, whatever the budget.
    assert!(!crate::attends_packed_q8_kv(
        &metadata,
        &range,
        &Device::Cpu
    ));
    assert_eq!(
        crate::auto_kv_quant_bits(&metadata, &range, &Device::Cpu, 0),
        None
    );
    let Some(device) = crate::test_metal_device() else {
        return Ok(());
    };
    assert!(crate::attends_packed_q8_kv(&metadata, &range, &device));
    assert_eq!(metadata.context_length, CONTEXT);
    assert_eq!(
        crate::auto_kv_quant_bits(&metadata, &range, &device, 292 * 256),
        Some(8)
    );
    assert_eq!(
        crate::auto_kv_quant_bits(&metadata, &range, &device, 293 * 256),
        None
    );
    // Another architecture keeps F16 even when it cannot hold its context.
    let mut other = metadata;
    other.architecture = "llama".into();
    assert_eq!(crate::auto_kv_quant_bits(&other, &range, &device, 0), None);
    Ok(())
}
