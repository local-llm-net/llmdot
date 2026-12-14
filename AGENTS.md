# AGENTS.md

Guidance for coding agents (and people) working on llmdot. Read `CONTRIBUTING.md` too.

## What this is

llmdot is a managed .NET runtime for GGUF language models: a GGUF loader, a configuration-driven transformer graph with four execution templates, a CPU backend, sampling, tokenizers and chat templates, plus a `Microsoft.Extensions.AI` integration, a CLI and experimental GPU backends. It is pre-alpha.

## Build, test and format

CI (`.github/workflows/ci.yml`, Ubuntu) installs the .NET 8.0, 9.0 and 10.0 SDKs and runs:

```bash
dotnet restore
dotnet build -c Release --no-restore
dotnet test -c Release --no-build --verbosity normal
```

- Every project targets `net8.0;net9.0;net10.0` (`Directory.Build.props`), so you need the .NET 10 SDK to build and all three runtimes to run the tests.
- `Directory.Build.props` sets `TreatWarningsAsErrors`, `Nullable` and `AnalysisLevel` `latest-recommended`: analyzer warnings (CA rules) fail the build. Fix them; don't add `NoWarn` entries without a reason in the PR.
- Formatting follows `.editorconfig`; `dotnet format` applies it. CI doesn't check formatting, so keep diffs free of unrelated reformatting.
- Tests that need real GGUF models are skipped unless `LLMDOT_TEST_GGUF` lists model paths (separated by the platform path separator), for example `LLMDOT_TEST_GGUF=/models/qwen2.5-0.5b-instruct-q4_k_m.gguf dotnet test`.
- Benchmarks: `dotnet run -c Release --project benches/Llmdot.Benchmarks -f net10.0`.

## Layout

- `src/Llmdot.Core/`: `Loading/` (GGUF reader, metadata, `ArchitectureResolver`, `TensorNameResolver`), `Models/` (`TransformerConfig` and the enums it is built from), `Tensors/` (dequantization, matmul kernels, vector math), `Inference/` (`LoadedModel`, `InferenceEngine`, `ChatSession`, KV and convolution caches, MoE routing, `Backends/CpuBackend`), `Sampling/`, `Tokenization/` (BPE, SentencePiece, chat templates with a small Jinja engine).
- `src/Llmdot.Extensions.AI/`: `IChatClient` implementation, `AddLlmdot()` registration, `BackendFactory`.
- `src/Llmdot.Cli/`: the `llmdot` .NET tool (`info`, `chat`, `complete`).
- `src/Llmdot.Metal/`, `src/Llmdot.Vulkan/`: experimental GPU backends implementing `IComputeBackend`. Vulkan is a scaffold that runs on the CPU.
- `tests/Llmdot.Core.Tests/`, `tests/Llmdot.Extensions.AI.Tests/`: xUnit. `benches/Llmdot.Benchmarks/`: BenchmarkDotNet. `samples/Llmdot.Sample/`: console sample.
- `doc/`: design documents (vision, architecture, roadmap, model architectures). `documentation/`: MkDocs user docs.

## Conventions

- The model graph reads only from a resolved `TransformerConfig`, never from raw GGUF keys. New model families should be expressed as configuration in `ArchitectureResolver`, not as per-architecture branches in the engine.
- The core path stays pure managed code with no native dependencies. Native or GPU code belongs in a backend project.
- The packages set `IsAotCompatible`, so the trimming and NativeAOT analyzers run in every build. Keep new code free of their warnings.
- Tokenizer and generation changes should keep matching llama.cpp. The GGUF integration tests compare token ids with llama.cpp output.

## What not to touch

- `.github/workflows/publish.yml` and package versions in `Directory.Build.props`: releases are decided by the maintainers.
- The `LlamaCppReference` token sequences in `tests/Llmdot.Core.Tests/Inference/GgufGenerationIntegrationTests.cs`: only change them with new output from llama.cpp, and say which llama.cpp commit produced it.
- Security problems: don't describe them in a public issue or PR. Use the repository's **Security** tab and choose **Report a vulnerability**.

## Picking work

Issues labelled [`agent-ready`](https://github.com/local-llm-net/llmdot/issues?q=is%3Aissue+is%3Aopen+label%3Aagent-ready) name the files involved and say when the work is done. All open work is on the [local-llm-net roadmap board](https://github.com/orgs/local-llm-net/projects/1). Comment on an issue before starting, and link it from your PR.
