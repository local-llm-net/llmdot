# Roadmap & Status

**Pre-alpha.** The specification, architecture, and execution template design are stable. Implementation is in active development. **Do not use in production yet.**

## Implemented

- [x] Architecture and execution template design
- [x] GGUF loader (v2/v3 header, metadata, tensors, tokenizer, embedded chat template)
- [x] `TransformerConfig` resolver across all four templates
- [x] Managed CPU backend with quantized kernels (Q4_0, Q5_0, Q8_0, Q2_K–Q6_K, F16/BF16), multi-threaded, with AVX2 fast paths
- [x] Execution paths for all four templates, including LFM2 conv blocks and MoE routing
- [x] Token streaming via `IAsyncEnumerable<T>` (`ChatSession`, `InferenceEngine`)
- [x] `IChatClient` integration and `AddLlmdot()` DI registration
- [x] `llmdot` CLI (`info`, `chat`, `complete`)
- [x] Tokenizer matching llama.cpp token ids for byte-level BPE and SentencePiece vocabularies
- [x] LLaMA-like template validated against llama.cpp greedy output on Qwen2.5-0.5B-Instruct (`qwen2`) and TinyLlama-1.1B (`llama`)

## Still to do

- [ ] Validate the GPT-NeoX-like, Gemma-like and LFM2-like templates end-to-end against reference GGUF models
- [ ] Finish GPU backends (Metal quantized matmul, Vulkan GPU dispatch)
- [ ] `LlmModel` facade matching the target API shape
- [ ] Publish the library packages to NuGet
- [ ] Multimodal encoders

## Roadmap principles

The roadmap favors a **usable vertical slice over broad early ambition**. `llmdot` becomes credible when it can load a real GGUF model, run a complete generation loop, and integrate cleanly into ordinary .NET applications.

## Phase 0 — Foundation (complete)

- Repository structure and package boundaries
- Target frameworks: net8.0, net9.0, net10.0 (net8.0 LTS is the compatibility floor)
- Architecture and template design frozen (four execution templates covering all 1–8B model families)
- Multimodal scope: small multimodal models via pluggable modality encoders
- Quantization scope: block quants (Q4_0 / Q4_1 / Q5_0 / Q5_1 / Q8_0), K-quants (Q2_K–Q6_K), F16 / F32 / BF16
- Acceleration strategy: GPU (Vulkan, Metal) is in scope; NPU is explicitly out of scope (graph compilers, shared RAM bandwidth, ONNX conversion overhead)
- Coding conventions: C# 13, nullable enabled, warnings as errors, .editorconfig enforced

## Phase 1 — Managed core runtime

- GGUF parsing for all supported architectures
- `TransformerConfig` resolution from GGUF metadata
- `TensorNameResolver` for architecture-tolerant tensor access
- Managed tensor and buffer abstractions
- Four execution templates (LLaMA-like, GPT-NeoX-like, Gemma-like, LFM2-like)
- Token generation on a CPU-only backend
- Basic sampling and streaming APIs
- BPE tokenizer decoding from GGUF metadata
- 1D causal convolution primitive for LFM2 conv blocks

Exit criteria: a supported GGUF model from each template can be loaded directly, the runtime can generate text end-to-end on CPU for at least one model per template, `TransformerConfig` is correctly resolved from real GGUF files, token streaming works through an idiomatic public API.

## Beyond Phase 1

Subsequent phases cover broader template coverage, the `Microsoft.Extensions.AI` integration surface hardening, optional GPU backends (Metal, Vulkan), and the multimodal connectors. See the repository's `doc/roadmap.md` for the authoritative long-form plan.

## Contributing

Design feedback is welcome. Please read `doc/vision.md` and `doc/architecture.md` before opening an issue — most "why not X?" questions have explicit answers there (especially around ONNX, NPU, and native wrapping).

Areas most valuable right now:

- GGUF quantization format coverage
- Managed kernel optimization (intrinsics, vectorization)
- Tokenizer correctness across BPE variants
- Test fixtures for additional model families
