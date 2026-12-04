# dinf-engine

A Rust inference engine for GGUF language models on CPU, Apple Metal and
CUDA. It loads local GGUF weights, tokenizes prompts, generates text and
chat, and manages request and cache state. Applications embed it through the
high-level `Engine` API or the lower-level stage and session APIs.

## Features

- Load single-file and split GGUF models; inspect metadata and memory needs.
- Generate plain text, chat, and model-specific tool calls; stream decoded text.
- Greedy and seeded sampling with temperature, top-k, top-p, token bias, and
  repetition, frequency and presence penalties.
- Grammar-constrained tool output.
- Chunked prefill, interleaved requests, cancellation, in-memory prompt-cache
  reuse, and an opt-in disk-backed KV prompt cache.
- Pipeline stages: load a contiguous layer range and pass activations between
  stages.
- Optional quantized KV caches (including in-place 8-bit quantized KV Metal
  attention).
- Speculative decoding with DFlash2, DSpark (Metal and CPU), and Qwen4 MTP
  draft models.
- Image input for supported vision models, and text-to-image generation for
  Qwen Image.

## Supported models

- Llama, Mistral and Qwen2
- Phi-3
- Qwen3 MoE
- Qwen3.5, Qwen3.6 and Qwen3.8
- Qwen4
- Gemma 4
- Llama 4
- Nemotron-H and Nemotron 3 Nano
- DeepSeek V2
- DeepSeek V4 Flash (Metal only)
- DeepSeek V4.1 Flash (Metal only; pinned checkpoints)
- MiniMax M2.5
- GLM-5.3 Flash
- Inkling 2 Mini

Vision input is supported for Qwen3.5, Qwen4, Gemma 4, Llama 4 and Inkling 2
Mini. Speculative decoding uses DFlash2, DSpark (Metal and CPU), and Qwen4 MTP
draft models, and image generation uses Qwen Image.

"Supported" means at least one checkpoint of the model loads and passes short
request-state checks (chunked prefill, cancellation, cache cleanup) on Apple
Silicon. That is a smoke test, not proof of numeric correctness. Logits have
been compared against llama.cpp for a smaller set: Qwen2.5, Mistral 7B, Phi-3,
Qwen3 MoE, Qwen3.5 and DeepSeek V2 Lite in full, plus targeted comparisons for
MiniMax M2.5, Nemotron 3 Nano, Qwen3.6/3.8, Gemma 4 (CUDA) and Inkling 2 Mini
(CUDA). See [docs/VALIDATION.md](docs/VALIDATION.md) for what was measured and
its limits.

The Llama-family loader has been checked with Mistral and Qwen2 checkpoints;
Meta Llama checkpoints use the same code but have not been run through the
checks. The engine also contains code paths for Muse Spark Open and the
GLM-DSA variant, but neither has been validated on a complete checkpoint, so
they are not supported.

## Performance

On recent Qwen and Gemma models dinf-engine is faster than llama.cpp on CUDA
and matches or beats it on Apple Silicon (Metal), both when reading the
prompt and when generating text. `examples/bench_text.rs` reports prompt and
generation speed for a local model so you can measure your own hardware.

## Quick start

Requires Rust 1.96 or newer. Weights are not included; point the engine at a
local GGUF file.

```rust,no_run
use candle_core::Device;
use dinf_engine::{Engine, GenerationParams};

fn main() -> anyhow::Result<()> {
    let mut engine = Engine::load("model.gguf", Device::Cpu)?;
    let params = GenerationParams {
        max_tokens: 32,
        temperature: 0.0,
        ..GenerationParams::default()
    };
    let output = engine.generate("Hello", &params)?;
    println!("{}", output.text);
    Ok(())
}
```

On Apple Silicon, use `Device::new_metal(0)?` to run on the GPU.

- `Engine::builder` sets a layer range, KV-cache limits and `EngineOptions`
  (speculative policy, prefill chunk size, timing output).
  `PipelineStage::set_options` changes them on a loaded stage. The engine
  reads no environment variables for these.
- `generate_chat` applies the model's chat template;
  `generate_chat_with_tools` adds tool schemas.
- `generate_tokens` accepts token IDs and streams decoded text to a callback.
- Speculative decoding runs through `continuous::GenerationSession` with an
  attached draft model.

See the API documentation (`cargo doc --open`) for details.

### Stage and session API

`Engine::generate*`, `PipelineStage::generate` and
`continuous::GenerationSession` manage prompt context automatically. Callers
driving stages directly must:

1. Create one `TextRequestContext::new(full_prompt_token_count)`, including
   any reused prefix, and call `prepare_text_request`.
2. Call `prefill_text` for each prompt chunk and `forward_text` for each decode
   step, with that context and absolute token positions. Use the same context
   on every pipeline stage.
3. If preparation returns `false`, the cache was incompatible and has been
   cleared: rebuild the prompt from position zero.

Stage and architecture APIs may change before a stable release.

## Building

| Backend | Command | Notes |
| --- | --- | --- |
| CPU | `cargo build --release` | Default. |
| Metal | `cargo build --release` on macOS | Enabled automatically on macOS. |
| CUDA | `cargo build --release --features cuda` | Requires a CUDA toolchain. |

The repository vendors patched copies of `candle-metal-kernels`, `cudaforge`,
`cudarc` and `gemm-common` under `third_party/`, wired in through
`[patch.crates-io]` in `Cargo.toml`. Builds must use these patches. Cargo
applies `[patch]` sections only from the top-level workspace, so a project
that depends on dinf-engine must copy the same `[patch.crates-io]` entries
into its own `Cargo.toml`.

## Testing

```sh
cargo fmt -- --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --lib --tests --locked
cargo test --doc --locked
```

On a Mac, set `DINF_REQUIRE_METAL_TESTS=1` so a missing GPU fails the Metal
tests instead of skipping them. Full-model tests are `#[ignore]`d and need
local weights.

Metal and CUDA tests skip when the device is absent, and there is no hosted
CI yet. Model-level validation compares the engine's logits against llama.cpp
on the same token history for a subset of models, and checks request-state
behavior such as chunked prefill and cancellation for all of them. See
[docs/VALIDATION.md](docs/VALIDATION.md).

## License

MIT; see [LICENSE](LICENSE). Code adapted from other projects keeps its
original license; see [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). Model
weights have their own terms and are not part of this repository.
