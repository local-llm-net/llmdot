# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

No version has been tagged in this repository yet. The `Llmdot.Cli` 0.1.0
package on NuGet predates this changelog.

### Added

- `Llmdot.Core`: a managed, CPU-first runtime that loads GGUF models and runs
  decoder-only transformer architectures, with sampling, chat templates read
  from the GGUF file, multi-turn `ChatSession` and token streaming.
- `Llmdot.Extensions.AI`: an `IChatClient` and `AddLlmdot()` for
  Microsoft.Extensions.AI.
- `LlmdotChatClient` honours `TopP`, `TopK` and `Seed` from `ChatOptions`, reports
  token usage and a finish reason (streaming included), and exposes its
  `ChatClientMetadata` through `GetService`, so `UseOpenTelemetry()` can see them.
- The `llmdot` tool (`Llmdot.Cli`) with `info`, `chat` and `complete`, plus
  sampling options; invalid arguments now get clear error messages.
- AVX2/FMA matrix-vector kernels for Q4_0, Q5_0, Q8_0, Q4_K and Q6_K, and
  matrix-vector products parallelized across weight rows.
- A tag-triggered publish workflow: NuGet trusted publishing, build provenance
  attestations and a GitHub release with `SHA256SUMS.txt`.
- CI that builds, tests and packs on Linux x64/arm64, Windows and macOS.

### Fixed

- BF16 weight matrices no longer throw `NotSupportedException` in
  `TensorOps.MatMul`: the row-wise dequantization path handles BF16, so a
  BF16 GGUF runs its first forward pass instead of failing on it.
- Tokenization matches llama.cpp for byte-level BPE and SentencePiece.
- Q2_K, Q3_K, Q4_K and Q5_K dequantization matches ggml.
- Vectorized `exp`/`tanh` are accurate, and vector GELU is fixed.
- Generation uses the model's BOS/EOG metadata, and the sampler is seeded once
  per generation rather than once per token.
- Top-p sampling now also applies when top-k is enabled. It was skipped before,
  so it had no effect with the default options.

[Unreleased]: https://github.com/local-llm-net/llmdot/commits/main
