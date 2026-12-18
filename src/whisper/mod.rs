//! Native Whisper speech-to-text inference on Candle (CPU, Apple Metal, and CUDA).
//!
//! Designed to run both on-device inside the desktop app and inside pool workers
//! without external C++ binaries, Python, or pickle deserialization.
//!
//! # Example
//!
//! ```no_run
//! use std::path::Path;
//! use candle_core::Device;
//! use dinf_engine::whisper::{TranscribeOptions, WhisperPipeline};
//!
//! # fn main() -> anyhow::Result<()> {
//! let pipeline = WhisperPipeline::load(Path::new("/path/to/whisper-large-v3-turbo"), Device::Cpu)?;
//! let pcm_16k = vec![0.0_f32; 16_000];
//! let result = pipeline.transcribe(&pcm_16k, &TranscribeOptions::default())?;
//! println!("{}", result.text);
//! # Ok(())
//! # }
//! ```

pub mod mel;
mod model;
mod weights;

use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, bail, ensure};
use candle_core::{DType, Device};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

pub use mel::{
    WHISPER_CHUNK_SAMPLES, WHISPER_CHUNK_SECONDS, WHISPER_HOP_LENGTH, WHISPER_N_FFT,
    WHISPER_N_FRAMES, WHISPER_SAMPLE_RATE, resample_to_16k, rms_energy,
};
pub use model::WhisperConfig;

use mel::MelFrontend;
use model::{DecoderCache, WhisperModel};

/// Default RMS floor below which a chunk is treated as pure digital silence.
const SILENCE_RMS_THRESHOLD: f32 = 1e-4;
/// Default `no_speech` probability cutoff above which a silent chunk is skipped.
const DEFAULT_NO_SPEECH_THRESHOLD: f32 = 0.6;
/// Maximum generated tokens per 30-second chunk (matches OpenAI Whisper `sample_len = 224`).
const DEFAULT_MAX_TOKENS_PER_CHUNK: usize = 224;
/// Maximum supported recording length passed to a single transcription call (10 minutes).
const MAX_AUDIO_SAMPLES: usize = WHISPER_SAMPLE_RATE as usize * 600;

/// Decoding options for [`WhisperPipeline::transcribe`].
#[derive(Debug, Clone)]
pub struct TranscribeOptions {
    /// Optional ISO-639-1 language code (e.g. `"en"`, `"es"`, `"ja"`).
    /// When `None`, language is automatically detected from the first spoken chunk.
    pub language: Option<String>,
    /// If `true`, emit English translation (`<|translate|>`) instead of same-language transcription.
    pub translate: bool,
    /// Skip chunks whose `<|nospeech|>` probability exceeds this threshold (`0.0..=1.0`).
    pub no_speech_threshold: f32,
    /// Maximum tokens decoded per 30-second chunk (clamped to `max_target_positions - 4`).
    pub max_tokens_per_chunk: usize,
    /// Optional cooperative cancellation flag checked between chunks and decode steps.
    pub cancel: Option<Arc<AtomicBool>>,
}

impl Default for TranscribeOptions {
    fn default() -> Self {
        Self {
            language: None,
            translate: false,
            no_speech_threshold: DEFAULT_NO_SPEECH_THRESHOLD,
            max_tokens_per_chunk: DEFAULT_MAX_TOKENS_PER_CHUNK,
            cancel: None,
        }
    }
}

/// One transcribed chunk segment returned by [`WhisperPipeline::transcribe`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptionSegment {
    /// Chunk start offset in seconds.
    pub start_secs: f32,
    /// Chunk end offset in seconds.
    pub end_secs: f32,
    /// Decoded text for this segment.
    pub text: String,
    /// Probability assigned to `<|nospeech|>` at the start of this chunk.
    pub no_speech_prob: f32,
}

/// Complete transcription output returned by [`WhisperPipeline::transcribe`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptionResult {
    /// Combined trimmed transcription across all spoken chunks.
    pub text: String,
    /// ISO-639-1 language code used (explicit or auto-detected).
    pub language: Option<String>,
    /// Input audio duration in seconds.
    pub duration_secs: f32,
    /// Per-chunk transcription segments.
    pub segments: Vec<TranscriptionSegment>,
}

/// Generation metadata parsed from `generation_config.json`.
#[derive(Debug, Clone, Default, Deserialize)]
struct GenerationConfig {
    #[serde(default)]
    lang_to_id: BTreeMap<String, u32>,
    #[serde(default)]
    task_to_id: BTreeMap<String, u32>,
    #[serde(default)]
    no_timestamps_token_id: Option<u32>,
    #[serde(default)]
    suppress_tokens: Vec<u32>,
    #[serde(default)]
    begin_suppress_tokens: Vec<u32>,
}

/// Resolved special token IDs for a loaded Whisper checkpoint.
struct SpecialTokens {
    sot: u32,
    eot: u32,
    transcribe: u32,
    translate: u32,
    no_timestamps: u32,
    no_speech: Option<u32>,
    timestamp_begin: u32,
    /// Maps clean ISO language codes (e.g. `"en"`) to their token ID.
    lang_to_id: BTreeMap<String, u32>,
    suppress_tokens: Vec<u32>,
    begin_suppress_tokens: Vec<u32>,
}

impl SpecialTokens {
    fn resolve(
        config: &WhisperConfig,
        gen_cfg: &GenerationConfig,
        tokenizer: &Tokenizer,
    ) -> Result<Self> {
        let token_id = |name: &str| tokenizer.token_to_id(name);
        let sot = config.decoder_start_token_id;
        let eot = config.eos_token_id;

        let transcribe = gen_cfg
            .task_to_id
            .get("transcribe")
            .copied()
            .or_else(|| token_id("<|transcribe|>"))
            .context("could not resolve Whisper <|transcribe|> token ID")?;
        let translate = gen_cfg
            .task_to_id
            .get("translate")
            .copied()
            .or_else(|| token_id("<|translate|>"))
            .context("could not resolve Whisper <|translate|> token ID")?;
        let no_timestamps = gen_cfg
            .no_timestamps_token_id
            .or_else(|| token_id("<|notimestamps|>"))
            .context("could not resolve Whisper <|notimestamps|> token ID")?;
        let no_speech = token_id("<|nospeech|>").or_else(|| token_id("<|nocaptions|>"));
        let timestamp_begin = token_id("<|0.00|>").unwrap_or(no_timestamps + 1);

        let mut lang_to_id = BTreeMap::new();
        for (raw, &id) in &gen_cfg.lang_to_id {
            let code = raw
                .trim_start_matches("<|")
                .trim_end_matches("|>")
                .to_ascii_lowercase();
            if !code.is_empty() && (id as usize) < config.vocab_size {
                lang_to_id.insert(code, id);
            }
        }
        // Fallback for synthetic/minimal checkpoints without `generation_config.json`.
        if lang_to_id.is_empty()
            && let Some(en_id) = token_id("<|en|>")
        {
            lang_to_id.insert("en".to_string(), en_id);
        }

        let mut suppress: HashSet<u32> = if !gen_cfg.suppress_tokens.is_empty() {
            gen_cfg.suppress_tokens.iter().copied().collect()
        } else {
            config.suppress_tokens.iter().copied().collect()
        };
        // Never emit control tokens inside decoded text.
        suppress.insert(sot);
        suppress.insert(transcribe);
        suppress.insert(translate);
        suppress.insert(no_timestamps);
        if let Some(id) = no_speech {
            suppress.insert(id);
        }
        suppress.remove(&eot);
        let mut suppress_tokens: Vec<u32> = suppress
            .into_iter()
            .filter(|&id| (id as usize) < config.vocab_size)
            .collect();
        suppress_tokens.sort_unstable();

        let begin_suppress_tokens: Vec<u32> = if !gen_cfg.begin_suppress_tokens.is_empty() {
            gen_cfg.begin_suppress_tokens.clone()
        } else {
            config.begin_suppress_tokens.clone()
        }
        .into_iter()
        .filter(|&id| (id as usize) < config.vocab_size && id != eot)
        .collect();

        Ok(Self {
            sot,
            eot,
            transcribe,
            translate,
            no_timestamps,
            no_speech,
            timestamp_begin,
            lang_to_id,
            suppress_tokens,
            begin_suppress_tokens,
        })
    }

    fn lookup_language(&self, code: &str) -> Result<u32> {
        let normalized = code.trim().to_ascii_lowercase();
        let short = normalized.split(['-', '_']).next().unwrap_or(&normalized);
        self.lang_to_id
            .get(&normalized)
            .or_else(|| self.lang_to_id.get(short))
            .copied()
            .with_context(|| format!("unsupported Whisper language '{code}'"))
    }
}

/// Loaded native Whisper speech-to-text pipeline.
pub struct WhisperPipeline {
    model: WhisperModel,
    mel: MelFrontend,
    tokenizer: Tokenizer,
    special: SpecialTokens,
    device: Device,
    compute_dtype: DType,
}

impl WhisperPipeline {
    /// Load a local Whisper safetensors checkpoint directory (`config.json`,
    /// optional `generation_config.json`, `tokenizer.json`, and `model.safetensors`).
    pub fn load(model_dir: &Path, device: Device) -> Result<Self> {
        let config: WhisperConfig = weights::read_json(&model_dir.join("config.json"))
            .context("load Whisper config.json")?;
        config.validate()?;

        let gen_cfg_path = model_dir.join("generation_config.json");
        let gen_cfg: GenerationConfig = if gen_cfg_path.is_file() {
            weights::read_json(&gen_cfg_path).context("load Whisper generation_config.json")?
        } else {
            GenerationConfig::default()
        };

        let tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))
            .map_err(|error| anyhow::anyhow!("load Whisper tokenizer.json: {error}"))?;
        let special = SpecialTokens::resolve(&config, &gen_cfg, &tokenizer)?;
        let mel = MelFrontend::new(config.num_mel_bins)?;

        // Accelerators (Metal/CUDA) run F16 weights for 2x throughput and half VRAM;
        // CPU runs F32 because Candle CPU kernels do not support F16 matmul.
        let compute_dtype = match &device {
            Device::Cpu => DType::F32,
            Device::Metal(_) | Device::Cuda(_) => DType::F16,
        };
        let vb = weights::load_safetensors(model_dir, compute_dtype, &device)?;
        let model = WhisperModel::load(config, vb, compute_dtype)?;

        Ok(Self {
            model,
            mel,
            tokenizer,
            special,
            device,
            compute_dtype,
        })
    }

    /// Return the architectural configuration of the loaded Whisper model.
    pub fn config(&self) -> &WhisperConfig {
        &self.model.config
    }

    /// Return the compute dtype selected for this pipeline (`F16` on GPU, `F32` on CPU).
    pub fn compute_dtype(&self) -> DType {
        self.compute_dtype
    }

    /// Transcribe 16 kHz mono PCM (`f32` in `-1.0..=1.0`) into text.
    ///
    /// Long recordings (> 30s) are transcribed sequentially in 30-second chunks.
    pub fn transcribe(
        &self,
        pcm_16k: &[f32],
        options: &TranscribeOptions,
    ) -> Result<TranscriptionResult> {
        ensure!(
            pcm_16k.len() <= MAX_AUDIO_SAMPLES,
            "audio exceeds maximum supported duration of {} seconds",
            MAX_AUDIO_SAMPLES / WHISPER_SAMPLE_RATE as usize
        );
        let duration_secs = pcm_16k.len() as f32 / WHISPER_SAMPLE_RATE as f32;
        if pcm_16k.is_empty() || rms_energy(pcm_16k) < SILENCE_RMS_THRESHOLD {
            return Ok(TranscriptionResult {
                text: String::new(),
                language: options.language.clone(),
                duration_secs,
                segments: Vec::new(),
            });
        }

        let explicit_language = match options.language.as_deref() {
            Some(code) if !code.trim().is_empty() => {
                let id = self.special.lookup_language(code)?;
                Some((code.trim().to_ascii_lowercase(), id))
            }
            _ => None,
        };

        let mut active_language = explicit_language;
        let mut segments = Vec::new();
        let mut texts = Vec::new();

        for (chunk_idx, chunk) in pcm_16k.chunks(WHISPER_CHUNK_SAMPLES).enumerate() {
            check_cancelled(options.cancel.as_deref())?;
            if rms_energy(chunk) < SILENCE_RMS_THRESHOLD {
                continue;
            }
            let start_secs = (chunk_idx * WHISPER_CHUNK_SECONDS) as f32;
            let end_secs = start_secs + (chunk.len() as f32 / WHISPER_SAMPLE_RATE as f32);

            let chunk_out = self.transcribe_chunk(chunk, active_language.as_ref(), options)?;
            if active_language.is_none() {
                active_language = chunk_out.detected_language;
            }
            if !chunk_out.text.is_empty() {
                texts.push(chunk_out.text.clone());
                segments.push(TranscriptionSegment {
                    start_secs,
                    end_secs,
                    text: chunk_out.text,
                    no_speech_prob: chunk_out.no_speech_prob,
                });
            }
        }

        Ok(TranscriptionResult {
            text: texts.join(" ").trim().to_string(),
            language: active_language.map(|(code, _)| code),
            duration_secs,
            segments,
        })
    }

    fn transcribe_chunk(
        &self,
        chunk: &[f32],
        known_language: Option<&(String, u32)>,
        options: &TranscribeOptions,
    ) -> Result<ChunkTranscript> {
        check_cancelled(options.cancel.as_deref())?;
        let mel_tensor = self.mel.chunk_to_mel_tensor(chunk, &self.device)?;
        let encoder_hidden = self.model.encoder.forward(&mel_tensor)?;
        check_cancelled(options.cancel.as_deref())?;

        let mut cache = DecoderCache::new(self.model.decoder.num_layers());

        // Step 0: Run `<|startoftranscript|>` first to measure `no_speech_prob` and
        // (when language is not fixed) auto-detect language from the exact same pass.
        let sot_logits = self.model.decoder.forward_last_logits(
            &[self.special.sot],
            &encoder_hidden,
            &mut cache,
        )?;
        let no_speech_prob = self
            .special
            .no_speech
            .map(|id| token_softmax_prob(&sot_logits, id))
            .unwrap_or(0.0);
        if options.no_speech_threshold > 0.0 && no_speech_prob > options.no_speech_threshold {
            return Ok(ChunkTranscript {
                text: String::new(),
                detected_language: known_language.cloned(),
                no_speech_prob,
            });
        }

        let resolved_lang = match known_language {
            Some(pair) => Some(pair.clone()),
            None => detect_language(&sot_logits, &self.special.lang_to_id),
        };

        let task_token = if options.translate {
            self.special.translate
        } else {
            self.special.transcribe
        };
        let mut prompt_tail = Vec::with_capacity(3);
        if let Some((_, lang_id)) = &resolved_lang {
            prompt_tail.push(*lang_id);
        }
        prompt_tail.push(task_token);
        prompt_tail.push(self.special.no_timestamps);

        let mut logits =
            self.model
                .decoder
                .forward_last_logits(&prompt_tail, &encoder_hidden, &mut cache)?;

        let prompt_len = cache.past_len();
        let max_steps = options.max_tokens_per_chunk.min(
            self.model
                .config
                .max_target_positions
                .saturating_sub(prompt_len),
        );

        let mut generated = Vec::new();
        for step in 0..max_steps {
            check_cancelled(options.cancel.as_deref())?;
            apply_suppressions(&mut logits, &self.special, step == 0);
            let next_token = argmax(&logits);
            if next_token == self.special.eot {
                break;
            }
            generated.push(next_token);
            if let Some(trim_len) = detect_repetition_loop(&generated) {
                generated.truncate(trim_len);
                break;
            }
            if step + 1 >= max_steps {
                break;
            }
            logits = self.model.decoder.forward_last_logits(
                &[next_token],
                &encoder_hidden,
                &mut cache,
            )?;
        }

        let decoded = self
            .tokenizer
            .decode(&generated, true)
            .map_err(|error| anyhow::anyhow!("decode Whisper tokens: {error}"))?;
        let cleaned = normalize_transcript(&decoded);
        Ok(ChunkTranscript {
            text: cleaned,
            detected_language: resolved_lang,
            no_speech_prob,
        })
    }
}

struct ChunkTranscript {
    text: String,
    detected_language: Option<(String, u32)>,
    no_speech_prob: f32,
}

fn check_cancelled(cancel: Option<&AtomicBool>) -> Result<()> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        bail!("Whisper transcription cancelled");
    }
    Ok(())
}

fn token_softmax_prob(logits: &[f32], token_id: u32) -> f32 {
    let idx = token_id as usize;
    if idx >= logits.len() {
        return 0.0;
    }
    let max_val = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    if !max_val.is_finite() {
        return 0.0;
    }
    let sum_exp: f64 = logits
        .iter()
        .map(|&v| {
            if v.is_finite() {
                f64::from(v - max_val).exp()
            } else {
                0.0
            }
        })
        .sum();
    if sum_exp <= 0.0 {
        return 0.0;
    }
    (f64::from(logits[idx] - max_val).exp() / sum_exp) as f32
}

fn detect_language(
    sot_logits: &[f32],
    lang_to_id: &BTreeMap<String, u32>,
) -> Option<(String, u32)> {
    let mut best: Option<(String, u32, f32)> = None;
    for (code, &id) in lang_to_id {
        let Some(&score) = sot_logits.get(id as usize) else {
            continue;
        };
        if !score.is_finite() {
            continue;
        }
        if best
            .as_ref()
            .is_none_or(|(_, _, best_score)| score > *best_score)
        {
            best = Some((code.clone(), id, score));
        }
    }
    best.map(|(code, id, _)| (code, id))
}

fn apply_suppressions(logits: &mut [f32], special: &SpecialTokens, is_first_step: bool) {
    for &id in &special.suppress_tokens {
        if let Some(slot) = logits.get_mut(id as usize) {
            *slot = f32::NEG_INFINITY;
        }
    }
    if is_first_step {
        for &id in &special.begin_suppress_tokens {
            if let Some(slot) = logits.get_mut(id as usize) {
                *slot = f32::NEG_INFINITY;
            }
        }
    }
    // Suppress timestamp tokens (`<|0.00|>`..`<|30.00|>`) because we decode with `<|notimestamps|>`.
    let ts_start = (special.timestamp_begin as usize).min(logits.len());
    for slot in &mut logits[ts_start..] {
        *slot = f32::NEG_INFINITY;
    }
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0_usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx as u32
}

/// Detect degenerate greedy repetition loops (e.g. a 1..=8 token n-gram repeating 4+ times).
/// Returns the trimmed prefix length (keeping one copy of the phrase) when a loop is detected.
fn detect_repetition_loop(tokens: &[u32]) -> Option<usize> {
    const MIN_REPEATS: usize = 4;
    let len = tokens.len();
    for period in 1..=8 {
        let needed = period * MIN_REPEATS;
        if len < needed {
            continue;
        }
        let unit = &tokens[len - period..len];
        let mut matches = 1;
        while matches < MIN_REPEATS {
            let start = len - (matches + 1) * period;
            if &tokens[start..start + period] == unit {
                matches += 1;
            } else {
                break;
            }
        }
        if matches == MIN_REPEATS {
            return Some(len - (MIN_REPEATS - 1) * period);
        }
    }
    None
}

fn normalize_transcript(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Tensor;
    use std::collections::HashMap;
    use std::str::FromStr;

    fn build_synthetic_whisper_dir(dir: &Path, dtype: DType) -> Result<()> {
        let d_model = 16;
        let ffn_dim = 32;
        let n_heads = 2;
        let enc_layers = 2;
        let dec_layers = 2;
        let num_mel_bins = 80;
        let max_src = 1500;
        let max_tgt = 32;
        let vocab_size = 16;

        let config = serde_json::json!({
            "num_mel_bins": num_mel_bins,
            "d_model": d_model,
            "encoder_layers": enc_layers,
            "encoder_attention_heads": n_heads,
            "encoder_ffn_dim": ffn_dim,
            "decoder_layers": dec_layers,
            "decoder_attention_heads": n_heads,
            "decoder_ffn_dim": ffn_dim,
            "max_source_positions": max_src,
            "max_target_positions": max_tgt,
            "vocab_size": vocab_size,
            "decoder_start_token_id": 6,
            "eos_token_id": 5,
            "scale_embedding": false
        });
        std::fs::write(dir.join("config.json"), serde_json::to_vec(&config)?)?;

        let gen_cfg = serde_json::json!({
            "lang_to_id": { "<|en|>": 7, "<|fr|>": 8 },
            "task_to_id": { "transcribe": 9, "translate": 10 },
            "no_timestamps_token_id": 12,
            "suppress_tokens": [0],
            "begin_suppress_tokens": [1]
        });
        std::fs::write(
            dir.join("generation_config.json"),
            serde_json::to_vec(&gen_cfg)?,
        )?;

        let tok_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                { "id": 5, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 6, "content": "<|startoftranscript|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 7, "content": "<|en|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 8, "content": "<|fr|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 9, "content": "<|transcribe|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 10, "content": "<|translate|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 11, "content": "<|nospeech|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 12, "content": "<|notimestamps|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 13, "content": "<|0.00|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 14, "content": "<|0.02|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 15, "content": "<|0.04|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
            ],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<unk>": 0,
                    " ": 1,
                    "hello": 2,
                    "world": 3,
                    "dinf": 4,
                    "<|endoftext|>": 5,
                    "<|startoftranscript|>": 6,
                    "<|en|>": 7,
                    "<|fr|>": 8,
                    "<|transcribe|>": 9,
                    "<|translate|>": 10,
                    "<|nospeech|>": 11,
                    "<|notimestamps|>": 12,
                    "<|0.00|>": 13,
                    "<|0.02|>": 14,
                    "<|0.04|>": 15
                },
                "unk_token": "<unk>"
            }
        });
        let tok_text = serde_json::to_string(&tok_json)?;
        let _ = Tokenizer::from_str(&tok_text).map_err(|e| anyhow::anyhow!("{e}"))?;
        std::fs::write(dir.join("tokenizer.json"), tok_text)?;

        let mut tensors: HashMap<String, Tensor> = HashMap::new();
        let mut seed = 1_u64;
        let mut det_tensor = |shape: &[usize]| -> Result<Tensor> {
            let count: usize = shape.iter().product();
            let mut vals = Vec::with_capacity(count);
            for _ in 0..count {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let u = ((seed >> 33) as f32) / (u32::MAX as f32) - 0.5;
                vals.push(u * 0.05);
            }
            Ok(Tensor::from_vec(vals, shape, &Device::Cpu)?.to_dtype(dtype)?)
        };
        let ones = |n: usize| -> Result<Tensor> {
            Ok(Tensor::ones(n, DType::F32, &Device::Cpu)?.to_dtype(dtype)?)
        };
        let zeros = |n: usize| -> Result<Tensor> {
            Ok(Tensor::zeros(n, DType::F32, &Device::Cpu)?.to_dtype(dtype)?)
        };

        // Encoder tensors
        tensors.insert(
            "model.encoder.conv1.weight".into(),
            det_tensor(&[d_model, num_mel_bins, 3])?,
        );
        tensors.insert("model.encoder.conv1.bias".into(), zeros(d_model)?);
        tensors.insert(
            "model.encoder.conv2.weight".into(),
            det_tensor(&[d_model, d_model, 3])?,
        );
        tensors.insert("model.encoder.conv2.bias".into(), zeros(d_model)?);
        tensors.insert(
            "model.encoder.embed_positions.weight".into(),
            det_tensor(&[max_src, d_model])?,
        );
        tensors.insert("model.encoder.layer_norm.weight".into(), ones(d_model)?);
        tensors.insert("model.encoder.layer_norm.bias".into(), zeros(d_model)?);

        for i in 0..enc_layers {
            let p = format!("model.encoder.layers.{i}");
            for proj in ["q_proj", "v_proj", "out_proj"] {
                tensors.insert(
                    format!("{p}.self_attn.{proj}.weight"),
                    det_tensor(&[d_model, d_model])?,
                );
                tensors.insert(format!("{p}.self_attn.{proj}.bias"), zeros(d_model)?);
            }
            tensors.insert(
                format!("{p}.self_attn.k_proj.weight"),
                det_tensor(&[d_model, d_model])?,
            );
            tensors.insert(format!("{p}.self_attn_layer_norm.weight"), ones(d_model)?);
            tensors.insert(format!("{p}.self_attn_layer_norm.bias"), zeros(d_model)?);
            tensors.insert(format!("{p}.fc1.weight"), det_tensor(&[ffn_dim, d_model])?);
            tensors.insert(format!("{p}.fc1.bias"), zeros(ffn_dim)?);
            tensors.insert(format!("{p}.fc2.weight"), det_tensor(&[d_model, ffn_dim])?);
            tensors.insert(format!("{p}.fc2.bias"), zeros(d_model)?);
            tensors.insert(format!("{p}.final_layer_norm.weight"), ones(d_model)?);
            tensors.insert(format!("{p}.final_layer_norm.bias"), zeros(d_model)?);
        }

        // Decoder tensors
        tensors.insert(
            "model.decoder.embed_tokens.weight".into(),
            det_tensor(&[vocab_size, d_model])?,
        );
        tensors.insert(
            "model.decoder.embed_positions.weight".into(),
            det_tensor(&[max_tgt, d_model])?,
        );
        tensors.insert("model.decoder.layer_norm.weight".into(), ones(d_model)?);
        tensors.insert("model.decoder.layer_norm.bias".into(), zeros(d_model)?);

        for i in 0..dec_layers {
            let p = format!("model.decoder.layers.{i}");
            for attn in ["self_attn", "encoder_attn"] {
                for proj in ["q_proj", "v_proj", "out_proj"] {
                    tensors.insert(
                        format!("{p}.{attn}.{proj}.weight"),
                        det_tensor(&[d_model, d_model])?,
                    );
                    tensors.insert(format!("{p}.{attn}.{proj}.bias"), zeros(d_model)?);
                }
                tensors.insert(
                    format!("{p}.{attn}.k_proj.weight"),
                    det_tensor(&[d_model, d_model])?,
                );
            }
            tensors.insert(format!("{p}.self_attn_layer_norm.weight"), ones(d_model)?);
            tensors.insert(format!("{p}.self_attn_layer_norm.bias"), zeros(d_model)?);
            tensors.insert(
                format!("{p}.encoder_attn_layer_norm.weight"),
                ones(d_model)?,
            );
            tensors.insert(format!("{p}.encoder_attn_layer_norm.bias"), zeros(d_model)?);
            tensors.insert(format!("{p}.fc1.weight"), det_tensor(&[ffn_dim, d_model])?);
            tensors.insert(format!("{p}.fc1.bias"), zeros(ffn_dim)?);
            tensors.insert(format!("{p}.fc2.weight"), det_tensor(&[d_model, ffn_dim])?);
            tensors.insert(format!("{p}.fc2.bias"), zeros(d_model)?);
            tensors.insert(format!("{p}.final_layer_norm.weight"), ones(d_model)?);
            tensors.insert(format!("{p}.final_layer_norm.bias"), zeros(d_model)?);
        }

        candle_core::safetensors::save(&tensors, dir.join("model.safetensors"))?;
        Ok(())
    }

    #[test]
    fn incremental_kv_cache_matches_full_decoder_prefill() -> Result<()> {
        let dir = tempfile::tempdir()?;
        build_synthetic_whisper_dir(dir.path(), DType::F32)?;
        let pipeline = WhisperPipeline::load(dir.path(), Device::Cpu)?;

        let audio: Vec<f32> = (0..16_000).map(|i| (i as f32 * 0.04).sin() * 0.3).collect();
        let mel = pipeline.mel.chunk_to_mel_tensor(&audio, &Device::Cpu)?;
        let enc = pipeline.model.encoder.forward(&mel)?;

        // Full prefill of `[6, 7, 9, 12, 2]` in one shot
        let mut full_cache = DecoderCache::new(pipeline.model.decoder.num_layers());
        let full_logits =
            pipeline
                .model
                .decoder
                .forward_last_logits(&[6, 7, 9, 12, 2], &enc, &mut full_cache)?;

        // Incremental decode: `[6]` -> `[7, 9, 12]` -> `[2]`
        let mut inc_cache = DecoderCache::new(pipeline.model.decoder.num_layers());
        pipeline
            .model
            .decoder
            .forward_last_logits(&[6], &enc, &mut inc_cache)?;
        pipeline
            .model
            .decoder
            .forward_last_logits(&[7, 9, 12], &enc, &mut inc_cache)?;
        let inc_logits = pipeline
            .model
            .decoder
            .forward_last_logits(&[2], &enc, &mut inc_cache)?;

        assert_eq!(full_logits.len(), inc_logits.len());
        let max_diff = full_logits
            .iter()
            .zip(inc_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "KV-cached incremental decode diverged from full prefill by {max_diff}"
        );
        Ok(())
    }

    #[test]
    fn silence_skips_inference_and_cancellation_aborts_cleanly() -> Result<()> {
        let dir = tempfile::tempdir()?;
        build_synthetic_whisper_dir(dir.path(), DType::F16)?;
        let pipeline = WhisperPipeline::load(dir.path(), Device::Cpu)?;

        let silence = vec![0.0_f32; 16_000];
        let res = pipeline.transcribe(&silence, &TranscribeOptions::default())?;
        assert!(res.text.is_empty());
        assert!(res.segments.is_empty());

        let tone: Vec<f32> = (0..16_000).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
        let cancel = Arc::new(AtomicBool::new(true));
        let err = pipeline
            .transcribe(
                &tone,
                &TranscribeOptions {
                    cancel: Some(cancel),
                    ..TranscribeOptions::default()
                },
            )
            .unwrap_err();
        assert!(err.to_string().contains("cancelled"));
        Ok(())
    }

    #[test]
    fn repetition_loop_detector_trims_degenerate_tails() {
        assert_eq!(detect_repetition_loop(&[2, 3, 4, 2, 3, 4]), None);
        assert_eq!(detect_repetition_loop(&[2, 3, 3, 3, 3]), Some(2));
        assert_eq!(
            detect_repetition_loop(&[4, 2, 3, 2, 3, 2, 3, 2, 3]),
            Some(3)
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_f16_pipeline_matches_cpu_f32_closely() -> Result<()> {
        let Some(metal) = crate::test_metal_device() else {
            return Ok(());
        };
        let dir = tempfile::tempdir()?;
        build_synthetic_whisper_dir(dir.path(), DType::F16)?;

        let cpu_pipe = WhisperPipeline::load(dir.path(), Device::Cpu)?;
        let metal_pipe = WhisperPipeline::load(dir.path(), metal.clone())?;
        assert_eq!(cpu_pipe.compute_dtype(), DType::F32);
        assert_eq!(metal_pipe.compute_dtype(), DType::F16);

        let audio: Vec<f32> = (0..16_000)
            .map(|i| (i as f32 * 0.03).sin() * 0.25)
            .collect();
        let cpu_mel = cpu_pipe.mel.chunk_to_mel_tensor(&audio, &Device::Cpu)?;
        let metal_mel = metal_pipe.mel.chunk_to_mel_tensor(&audio, &metal)?;
        let cpu_enc = cpu_pipe.model.encoder.forward(&cpu_mel)?;
        let metal_enc = metal_pipe.model.encoder.forward(&metal_mel)?;

        let mut cpu_cache = DecoderCache::new(cpu_pipe.model.decoder.num_layers());
        let mut metal_cache = DecoderCache::new(metal_pipe.model.decoder.num_layers());
        let cpu_logits =
            cpu_pipe
                .model
                .decoder
                .forward_last_logits(&[6, 7, 9, 12], &cpu_enc, &mut cpu_cache)?;
        let metal_logits = metal_pipe.model.decoder.forward_last_logits(
            &[6, 7, 9, 12],
            &metal_enc,
            &mut metal_cache,
        )?;
        let max_diff = cpu_logits
            .iter()
            .zip(metal_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 5e-3,
            "Metal F16 Whisper diverged from CPU F32 by {max_diff}"
        );
        Ok(())
    }
}
