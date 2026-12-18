//! Concurrent ragged decode & shared speculative verification benchmark.
//!
//! Usage:
//!   cargo run --release --example bench_batch -- MODEL.gguf metal [DECODE_TOKENS=64]
//!   DINF_BENCH_DRAFT=MTP.gguf cargo run --release --example bench_batch -- MODEL.gguf metal [DECODE_TOKENS=96]

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use candle_core::Device;
use dinf_engine::continuous::GenerationSession;
use dinf_engine::sampling::SamplingParams;
use dinf_engine::tokenizer::GgufTokenizer;
use dinf_engine::{
    EngineOptions, LayerRange, PipelineStage, SpeculativeOptions, read_gguf_metadata,
};

const PROMPTS: &[&str] = &[
    "Explain the difference between lock-free ring buffers and mutex-guarded queues in Rust, including memory ordering guarantees for acquire/release semantics and false sharing mitigation.",
    "Write a concise guide to designing an HTTP/2 reverse proxy in Rust using tokio, covering stream multiplexing, flow control windows, connection pooling, and graceful shutdown.",
    "Compare B-trees and LSM-trees for write-heavy time-series storage engines. Discuss compaction amplification, bloom filters, range scan latency, and crash recovery with WAL.",
    "Describe how Apple Silicon unified memory architecture changes GPU kernel design compared to discrete PCIe GPUs, focusing on bandwidth saturation, threadgroup memory, and zero-copy staging.",
    "Outline a deterministic discrete-event simulator for a distributed consensus protocol, including network partitions, message reordering, clock drift injection, and invariant checking.",
    "Explain how rotary positional embeddings (RoPE) work in transformer attention, how M-RoPE extends RoPE to 2D images and video frames, and why KV cache eviction must track absolute positions.",
    "Design a compact binary serialization format for sparse floating-point tensors with block-wise quantization, checksums, random-access row indexing, and forward-compatible headers.",
    "Walk through the internals of a modern speculative decoding scheduler: draft acceptance criteria, rejection sampling math, KV cache rollback, and batching verification passes across sessions.",
];

fn build_ragged_prompts(tokenizer: &GgufTokenizer, count: usize) -> Result<Vec<Vec<u32>>> {
    let filler = tokenizer.encode(
        " System design requires balancing latency, memory bandwidth, cache locality, and throughput under realistic concurrency.",
    )?;
    ensure!(!filler.is_empty(), "empty filler tokens");
    let mut prompts = Vec::with_capacity(count);
    for i in 0..count {
        let base = tokenizer.encode_chat(&[("user".into(), PROMPTS[i % PROMPTS.len()].into())])?;
        let target_len = 256 + i * 64;
        let mut tokens = base;
        while tokens.len() < target_len {
            let need = target_len - tokens.len();
            tokens.extend_from_slice(&filler[..need.min(filler.len())]);
        }
        tokens.truncate(target_len);
        prompts.push(tokens);
    }
    Ok(prompts)
}

fn bench_scalar_decode(
    stage: &mut PipelineStage,
    prompts: &[Vec<u32>],
    batch: usize,
    decode_tokens: usize,
    batched: bool,
) -> Result<(f64, f64, f64)> {
    let params = SamplingParams {
        temperature: 0.0,
        max_tokens: decode_tokens + 1,
        ..Default::default()
    };
    let mut sessions: Vec<GenerationSession> = prompts[..batch]
        .iter()
        .map(|p| {
            let mut s = GenerationSession::new(stage, p.clone(), params.clone(), vec![]);
            s.set_speculative_decoding_enabled(stage, false);
            s
        })
        .collect();

    // Prefill every lane first so timing measures pure steady-state decode.
    for s in &mut sessions {
        let _ = s.step(stage)?;
    }
    // 2 warmup decode steps so Metal pipelines & buffers are hot.
    for _ in 0..2 {
        if batched && batch > 1 {
            let mut refs: Vec<&mut GenerationSession> = sessions.iter_mut().collect();
            GenerationSession::step_decode_batch(stage, &mut refs)
                .map_err(|e| anyhow::anyhow!("warmup step_decode_batch failed: {e:?}"))?;
        } else {
            for s in &mut sessions {
                s.step(stage)?;
            }
        }
    }
    stage.device().synchronize()?;

    let measured_steps = decode_tokens.saturating_sub(2);
    let profile = std::env::var_os("DINF_BENCH_PROFILE").is_some();
    let regions = std::env::var_os("DINF_PROFILE_REGIONS").is_some();
    if profile {
        dinf_engine::architectures::qwen4exp::reset_layer_profile();
        dinf_engine::architectures::profiling::set_layer_profiling(true);
    }
    if regions {
        dinf_engine::architectures::profiling::reset_regions();
        dinf_engine::architectures::profiling::set_region_profiling(true);
    }
    #[cfg(target_os = "macos")]
    let gpu_timing = std::env::var_os("DINF_BENCH_GPU_TIMING").is_some();
    #[cfg(target_os = "macos")]
    if gpu_timing {
        candle_metal_kernels::metal::set_command_buffer_timing_enabled(true);
        candle_metal_kernels::metal::reset_command_buffer_timing();
    }
    let started = Instant::now();
    for _ in 0..measured_steps {
        if batched && batch > 1 {
            let mut refs: Vec<&mut GenerationSession> = sessions.iter_mut().collect();
            GenerationSession::step_decode_batch(stage, &mut refs)
                .map_err(|e| anyhow::anyhow!("step_decode_batch failed: {e:?}"))?;
        } else {
            for s in &mut sessions {
                s.step(stage)?;
            }
        }
    }
    stage.device().synchronize()?;
    let elapsed = started.elapsed().as_secs_f64();
    #[cfg(target_os = "macos")]
    if gpu_timing {
        let snap = candle_metal_kernels::metal::command_buffer_timing_snapshot();
        candle_metal_kernels::metal::set_command_buffer_timing_enabled(false);
        let steps = measured_steps.max(1) as f64;
        eprintln!(
            "[gpu B={batch} batched={batched}] cbs={:.1}/step gpu_busy={:.3}ms/step wall={:.3}ms/step",
            snap.drained_buffers as f64 / steps,
            snap.gpu_elapsed_ns as f64 / 1e6 / steps,
            elapsed * 1e3 / steps,
        );
    }
    if regions {
        dinf_engine::architectures::profiling::set_region_profiling(false);
        eprintln!("[regions B={batch} batched={batched} ({measured_steps} steps)]");
        dinf_engine::architectures::profiling::report_regions();
    }
    if profile {
        dinf_engine::architectures::profiling::set_layer_profiling(false);
        eprintln!("[profile B={batch} batched={batched}]");
        dinf_engine::architectures::qwen4exp::report_layer_profile();
    }
    let total_tokens = (measured_steps * batch) as f64;
    let agg_tps = total_tokens / elapsed;
    let lane_tps = agg_tps / batch as f64;

    for s in &mut sessions {
        s.discard_cache(stage);
    }
    stage.device().synchronize()?;
    Ok((elapsed, agg_tps, lane_tps))
}

#[allow(clippy::type_complexity)]
fn bench_speculative_decode(
    stage: &mut PipelineStage,
    prompts: &[Vec<u32>],
    batch: usize,
    decode_tokens: usize,
    shared: bool,
) -> Result<(f64, f64, f64, f64, usize, usize, f64, f64, f64)> {
    let mut opts = stage.options().clone();
    opts.speculative.shared_verification = shared;
    opts.speculative.fallback = false;
    opts.speculative.allow_approximate = false;
    stage.set_options(opts)?;

    let params = SamplingParams {
        temperature: 0.7,
        top_k: 40,
        top_p: 0.9,
        max_tokens: decode_tokens + 1,
        ..Default::default()
    };
    let mut sessions: Vec<GenerationSession> = prompts[..batch]
        .iter()
        .map(|p| {
            let mut s = GenerationSession::new(stage, p.clone(), params.clone(), vec![]);
            s.set_speculative_decoding_enabled(stage, true);
            s
        })
        .collect();

    // Prefill all lanes first.
    for s in &mut sessions {
        let _ = s.step(stage)?;
        while s.pop_pending_token().is_some() {}
    }
    stage.device().synchronize()?;

    let mut shared_batches = 0usize;
    let started = Instant::now();
    while sessions.iter().any(|s| !s.is_finished()) {
        if shared && batch > 1 {
            let ready_indices: Vec<usize> = sessions
                .iter()
                .enumerate()
                .filter_map(|(i, s)| s.can_speculative_batch(stage).then_some(i))
                .collect();
            let mut handled = vec![false; sessions.len()];
            for chunk in ready_indices
                .chunks(dinf_engine::MAX_SHARED_VERIFICATION_LANES)
                .filter(|c| c.len() > 1)
            {
                let mut refs: Vec<&mut GenerationSession> = sessions
                    .iter_mut()
                    .enumerate()
                    .filter_map(|(i, s)| chunk.contains(&i).then_some(s))
                    .collect();
                match GenerationSession::step_speculative_batch(stage, &mut refs) {
                    Ok(results) => {
                        for r in results {
                            r?;
                        }
                        for &i in chunk {
                            handled[i] = true;
                        }
                        shared_batches += 1;
                    }
                    Err(dinf_engine::continuous::DecodeBatchStepError::RetryScalar(_)) => {}
                    Err(dinf_engine::continuous::DecodeBatchStepError::Terminal(err)) => {
                        return Err(err);
                    }
                }
            }
            for (i, s) in sessions.iter_mut().enumerate() {
                if !handled[i] && !s.is_finished() {
                    s.step(stage)?;
                }
                while s.pop_pending_token().is_some() {}
            }
        } else {
            for s in &mut sessions {
                if !s.is_finished() {
                    s.step(stage)?;
                }
                while s.pop_pending_token().is_some() {}
            }
        }
    }
    stage.device().synchronize()?;
    let elapsed = started.elapsed().as_secs_f64();

    let total_tokens: usize = sessions
        .iter()
        .map(|s| s.generated().len().saturating_sub(1))
        .sum();
    let mut drafted = 0usize;
    let mut accepted = 0usize;
    let mut passes = 0usize;
    let mut draft_ms = 0.0f64;
    let mut target_ms = 0.0f64;
    let mut commit_ms = 0.0f64;
    for s in &sessions {
        let st = s.speculative_stats();
        drafted += st.drafted_tokens;
        accepted += st.accepted_tokens;
        passes += st.passes;
        draft_ms += st.draft_time.as_secs_f64() * 1000.0;
        target_ms += st.target_time.as_secs_f64() * 1000.0;
        commit_ms += st.commit_time.as_secs_f64() * 1000.0;
    }
    let accept_pct = if drafted > 0 {
        (accepted as f64 / drafted as f64) * 100.0
    } else {
        0.0
    };
    let agg_tps = total_tokens as f64 / elapsed;
    let lane_tps = agg_tps / batch as f64;

    for s in &mut sessions {
        s.discard_cache(stage);
    }
    stage.device().synchronize()?;
    Ok((
        elapsed,
        agg_tps,
        lane_tps,
        accept_pct,
        passes,
        shared_batches,
        draft_ms / batch as f64,
        target_ms / batch as f64,
        commit_ms / batch as f64,
    ))
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let model_path = PathBuf::from(args.next().context("missing MODEL.gguf")?);
    let backend = args.next().context("missing backend: cpu or metal")?;
    let decode_tokens: usize = args.next().map(|s| s.parse()).transpose()?.unwrap_or(64);
    let draft_path = std::env::var_os("DINF_BENCH_DRAFT").map(PathBuf::from);

    let device = match backend.as_str() {
        "cpu" => Device::Cpu,
        #[cfg(target_os = "macos")]
        "metal" => Device::new_metal(0)?,
        other => anyhow::bail!("unsupported backend {other}"),
    };

    let metadata = read_gguf_metadata(&model_path)?;
    let tokenizer = GgufTokenizer::from_gguf(&model_path)?;
    let prompts = build_ragged_prompts(&tokenizer, 8)?;

    let load_start = Instant::now();
    let mut stage = PipelineStage::from_gguf(
        &model_path,
        LayerRange::try_solo(metadata.num_layers)?,
        &device,
        None,
    )?;
    stage.set_options(EngineOptions {
        speculative: SpeculativeOptions {
            fallback: false,
            shared_verification: false,
            ..Default::default()
        },
        ..Default::default()
    })?;
    if let Some(draft) = &draft_path {
        stage.attach_speculative_draft(draft)?;
    }
    stage.warmup()?;
    device.synchronize()?;
    println!(
        "Loaded {} ({} layers, draft={}) on {:?} in {:.2}s | supports_decode_batch={} packed_cache={}",
        stage.family(),
        metadata.num_layers,
        stage.speculative_decoding_enabled(),
        device,
        load_start.elapsed().as_secs_f64(),
        stage.supports_decode_batch(),
        stage.decode_batch_uses_packed_cache(),
    );

    println!(
        "\n=== Ragged Scalar Decode (greedy, {decode_tokens} tok/lane, positions 256..704) ==="
    );
    println!(
        "{:<6} {:<16} {:>9} {:>12} {:>12} {:>9}",
        "Batch", "Mode", "Time(s)", "Agg tok/s", "Lane tok/s", "Speedup"
    );
    let (_, base_agg_1, _) = bench_scalar_decode(&mut stage, &prompts, 1, decode_tokens, false)?;
    println!(
        "{:<6} {:<16} {:>9.2} {:>12.2} {:>12.2} {:>8.2}x",
        1,
        "scalar",
        ((decode_tokens - 2) as f64) / base_agg_1,
        base_agg_1,
        base_agg_1,
        1.0
    );
    for &b in &[2usize, 4, 8] {
        let (t_seq, agg_seq, lane_seq) =
            bench_scalar_decode(&mut stage, &prompts, b, decode_tokens, false)?;
        println!(
            "{:<6} {:<16} {:>9.2} {:>12.2} {:>12.2} {:>8.2}x",
            b,
            "interleaved",
            t_seq,
            agg_seq,
            lane_seq,
            agg_seq / base_agg_1
        );
        let (t_bat, agg_bat, lane_bat) =
            bench_scalar_decode(&mut stage, &prompts, b, decode_tokens, true)?;
        println!(
            "{:<6} {:<16} {:>9.2} {:>12.2} {:>12.2} {:>8.2}x (vs interleaved: {:.2}x)",
            b,
            "tensor-batched",
            t_bat,
            agg_bat,
            lane_bat,
            agg_bat / base_agg_1,
            agg_bat / agg_seq
        );
    }

    let mut opts = stage.options().clone();
    opts.speculative.shared_verification = false;
    stage.set_options(opts)?;

    println!(
        "\n=== Production Hybrid Mode (temp=0.7, MTP attached: B=1 MTP, B>=2 batched+MTP sync, {decode_tokens} tok/lane) ==="
    );
    println!(
        "{:<6} {:<20} {:>9} {:>12} {:>12} {:>9}",
        "Batch", "Mode", "Time(s)", "Agg tok/s", "Lane tok/s", "Speedup"
    );
    let (t1_hyb, agg1_hyb, lane1_hyb, acc1_hyb, _, _, _, _, _) =
        bench_speculative_decode(&mut stage, &prompts, 1, decode_tokens.max(96), false)?;
    println!(
        "{:<6} {:<20} {:>9.2} {:>12.2} {:>12.2} {:>8.2}x (MTP acc={:.1}%)",
        1, "mtp-single", t1_hyb, agg1_hyb, lane1_hyb, 1.0, acc1_hyb
    );
    for &b in &[2usize, 4, 8] {
        let params = SamplingParams {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            max_tokens: decode_tokens + 1,
            ..Default::default()
        };
        let mut sessions: Vec<GenerationSession> = prompts[..b]
            .iter()
            .map(|p| {
                let mut s = GenerationSession::new(&stage, p.clone(), params.clone(), vec![]);
                s.set_speculative_decoding_enabled(&stage, true);
                s
            })
            .collect();
        for s in &mut sessions {
            let _ = s.step(&mut stage)?;
            while s.pop_pending_token().is_some() {}
        }
        for _ in 0..2 {
            let mut refs: Vec<&mut GenerationSession> = sessions.iter_mut().collect();
            GenerationSession::step_decode_batch(&mut stage, &mut refs)
                .map_err(|e| anyhow::anyhow!("hybrid warmup failed: {e:?}"))?;
        }
        stage.device().synchronize()?;
        let measured_steps = decode_tokens.saturating_sub(2);
        let started = Instant::now();
        for _ in 0..measured_steps {
            let mut refs: Vec<&mut GenerationSession> = sessions.iter_mut().collect();
            GenerationSession::step_decode_batch(&mut stage, &mut refs)
                .map_err(|e| anyhow::anyhow!("hybrid batch failed: {e:?}"))?;
        }
        stage.device().synchronize()?;
        let elapsed = started.elapsed().as_secs_f64();
        let agg_tps = (measured_steps * b) as f64 / elapsed;
        let lane_tps = agg_tps / b as f64;
        println!(
            "{:<6} {:<20} {:>9.2} {:>12.2} {:>12.2} {:>8.2}x (vs B=1 scalar: {:.2}x)",
            b,
            "batched+mtp-sync",
            elapsed,
            agg_tps,
            lane_tps,
            agg_tps / agg1_hyb,
            agg_tps / base_agg_1
        );
        for s in &mut sessions {
            s.discard_cache(&mut stage);
        }
        stage.device().synchronize()?;
    }

    if stage.speculative_decoding_enabled() {
        let spec_tokens = decode_tokens.max(96);
        println!(
            "\n=== Ragged MTP Speculative Decode (temp=0.7, {spec_tokens} tok/lane, lockstep + batched draft) ==="
        );
        println!(
            "{:<6} {:<16} {:>8} {:>10} {:>10} {:>7} {:>6} {:>9} {:>9} {:>9} {:>8}",
            "Batch",
            "Mode",
            "Time(s)",
            "Agg tok/s",
            "Lane tok/s",
            "Acc%",
            "ShBat",
            "DraftMs",
            "TgtMs",
            "CmtMs",
            "Speedup"
        );
        let (t1, agg1, lane1, acc1, _p1, sb1, dm1, tm1, cm1) =
            bench_speculative_decode(&mut stage, &prompts, 1, spec_tokens, false)?;
        println!(
            "{:<6} {:<16} {:>8.2} {:>10.2} {:>10.2} {:>6.1}% {:>6} {:>9.1} {:>9.1} {:>9.1} {:>7.2}x",
            1, "mtp-single", t1, agg1, lane1, acc1, sb1, dm1, tm1, cm1, 1.0
        );
        for &b in &[2usize, 4, 8] {
            let (t_sep, agg_sep, lane_sep, acc_sep, _p_sep, sb_sep, dm_sep, tm_sep, cm_sep) =
                bench_speculative_decode(&mut stage, &prompts, b, spec_tokens, false)?;
            println!(
                "{:<6} {:<16} {:>8.2} {:>10.2} {:>10.2} {:>6.1}% {:>6} {:>9.1} {:>9.1} {:>9.1} {:>7.2}x",
                b,
                "mtp-separate",
                t_sep,
                agg_sep,
                lane_sep,
                acc_sep,
                sb_sep,
                dm_sep,
                tm_sep,
                cm_sep,
                agg_sep / agg1
            );
            let (t_shr, agg_shr, lane_shr, acc_shr, _p_shr, sb_shr, dm_shr, tm_shr, cm_shr) =
                bench_speculative_decode(&mut stage, &prompts, b, spec_tokens, true)?;
            println!(
                "{:<6} {:<16} {:>8.2} {:>10.2} {:>10.2} {:>6.1}% {:>6} {:>9.1} {:>9.1} {:>9.1} {:>7.2}x (vs sep: {:.2}x)",
                b,
                "mtp-shared",
                t_shr,
                agg_shr,
                lane_shr,
                acc_shr,
                sb_shr,
                dm_shr,
                tm_shr,
                cm_shr,
                agg_shr / agg1,
                agg_shr / agg_sep
            );
        }
    }

    Ok(())
}
