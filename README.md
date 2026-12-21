# llmdot

**Run local GGUF language models from .NET — one package, one format, one programming model.**

[![.NET](https://img.shields.io/badge/.NET-8.0%20%7C%209.0%20%7C%2010.0-512BD4?logo=dotnet&logoColor=white)](https://dotnet.microsoft.com/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![NuGet](https://img.shields.io/nuget/v/Llmdot.Cli?label=nuget%20Llmdot.Cli)](https://www.nuget.org/packages/Llmdot.Cli)
[![Build](https://github.com/local-llm-net/llmdot/actions/workflows/ci.yml/badge.svg)](https://github.com/local-llm-net/llmdot/actions)
[![GGUF](https://img.shields.io/badge/format-GGUF-8A2BE2)](https://github.com/ggerganov/ggml/blob/master/docs/gguf.md)
[![AOT](https://img.shields.io/badge/NativeAOT-friendly-success)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![Status](https://img.shields.io/badge/status-pre--alpha-red)](doc/roadmap.md)

*A .NET-native local inference runtime for GGUF language models. CPU-first. Managed-by-default. Idiomatic. Trimming- and NativeAOT-friendly.*

**[Docs](https://github.com/local-llm-net/llmdot/tree/main/documentation/docs)** · **[GitHub](https://github.com/local-llm-net/llmdot)** · **[NuGet (CLI)](https://www.nuget.org/packages/Llmdot.Cli)** · [local-llm.net](https://www.local-llm.net) (project site and hosted docs coming soon)

[Vision](doc/vision.md) • [Architecture](doc/architecture.md) • [Roadmap](doc/roadmap.md) • [Platform Strategy](doc/platform-strategy.md) • [Model Reference](doc/model-architectures.md)

[![The llmdot website homepage: "Run local GGUF language models from .NET", with a C# code sample that loads a GGUF model and streams tokens](doc/images/website-home.png)](https://github.com/local-llm-net/llmdot/tree/main/documentation/docs)

---

## What is llmdot

`llmdot` is a native .NET runtime for local language model inference built around the **GGUF** model format. It executes major decoder-only transformer and hybrid architectures in the **1–8B parameter range** (multimodal variants are planned) through architecture-agnostic execution templates resolved from GGUF metadata at load time.

The project is designed around a single opinionated goal: **make local LLM execution in .NET as simple as adding a NuGet package, loading a GGUF file, and streaming tokens**. The default path is pure managed code with zero native runtime dependencies, focused on CPU-first execution. Optional packages provide GPU acceleration through thin backend adapters.

The API as it exists in the repository today:

```csharp
using Llmdot.Inference;

using var model = LoadedModel.Load(File.OpenRead("phi-3-mini-q4_k_m.gguf"));
var session = new ChatSession(model);

await foreach (var text in session.GenerateAsync("Explain GGUF in one paragraph.",
                   new GenerationOptions { MaxTokens = 256 }))
    Console.Write(text);
```

`LoadedModel.Load` takes ownership of the stream. `ChatSession` formats the conversation with the chat template embedded in the GGUF file (falling back to a generic format when there is none) and keeps multi-turn history; call `Reset()` to clear it. For raw completion without a chat template, use `InferenceEngine` directly. A simpler `LlmModel.LoadAsync(...)` / `CreateChatSession()` facade is the target API shape and is not implemented yet. See [doc/roadmap.md](doc/roadmap.md).

---

## Quick start

> **Pre-alpha.** The [publish workflow](.github/workflows/publish.yml) pushes every package to NuGet on each `v*` tag. Until the first tagged release, only the old `llmdot` tool ([`Llmdot.Cli` 0.1.0](https://www.nuget.org/packages/Llmdot.Cli)) is on NuGet and the library packages need a project reference to this repository.

Install (once a release is tagged):

```bash
dotnet add package Llmdot.Core              # GGUF loading, CPU inference, sampling, chat templates
dotnet add package Llmdot.Extensions.AI     # IChatClient + AddLlmdot() for Microsoft.Extensions.AI
dotnet tool install -g Llmdot.Cli           # the llmdot command-line tool
```

Each release on GitHub lists `SHA256SUMS.txt`; verify a package's build provenance with `gh attestation verify Llmdot.Core.<version>.nupkg -R local-llm-net/llmdot`.

Install the CLI as a .NET global tool and point it at any supported GGUF file:

```bash
dotnet tool install -g Llmdot.Cli

llmdot info     model.gguf                              # architecture, layers, heads, RoPE, chat template, ...
llmdot chat     model.gguf "Explain GGUF in one paragraph."  # omit the prompt for interactive chat
llmdot complete model.gguf "The capital of France is" --max-tokens 32 --temperature 0
```

Sampling options: `--max-tokens`, `--temperature`, `--top-k`, `--top-p`, `--repeat-penalty`, `--seed`. Run `llmdot --help` for defaults.

Using `Microsoft.Extensions.AI`? Register llmdot as an `IChatClient`:

```csharp
using Llmdot.Extensions.AI;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.DependencyInjection;

var services = new ServiceCollection();
services.AddLlmdot("phi-3-mini-q4_k_m.gguf");   // or AddLlmdot(o => { o.ModelPath = ...; o.Temperature = 0.7f; })

var chat = services.BuildServiceProvider().GetRequiredService<IChatClient>();

await foreach (var update in chat.GetStreamingResponseAsync(
                   [new ChatMessage(ChatRole.User, "Explain GGUF in one paragraph.")]))
    Console.Write(update.Text);
```

More in the docs: [getting started](https://github.com/local-llm-net/llmdot/blob/main/documentation/docs/getting-started.md), [CLI](https://github.com/local-llm-net/llmdot/blob/main/documentation/docs/cli.md), [Microsoft.Extensions.AI](https://github.com/local-llm-net/llmdot/blob/main/documentation/docs/extensions-ai.md), [GPU backends](https://github.com/local-llm-net/llmdot/blob/main/documentation/docs/gpu-backends.md) (MkDocs sources in [documentation/docs](documentation/docs); the hosted site is coming soon).

---

## Why llmdot

The .NET inference landscape today forces developers into one of two uncomfortable tradeoffs:

| Option | Strength | Tradeoff |
|---|---|---|
| **`llama.cpp` bindings**, e.g. [LLamaSharp](https://github.com/SciSharp/LLamaSharp) | Broad model support | Native binaries, per-platform packaging, upstream integration debt |
| **ONNX-based stacks**, e.g. [ONNX Runtime GenAI](https://github.com/microsoft/onnxruntime-genai) | Strong hardware acceleration | Model conversion, large native dependencies, toolchain friction |

If you need broad model coverage or GPU inference in .NET today, LLamaSharp is the mature option; llmdot is pre-alpha (see [Status](#status)). `llmdot` takes a third position:

- **GGUF-native** execution with no conversion pipeline
- **Pure managed core** — trimming-friendly, NativeAOT-friendly, single-file publish-friendly
- **Idiomatic .NET APIs** built for `IAsyncEnumerable<T>` streaming, dependency injection, and `Microsoft.Extensions.AI`
- **Config-driven architectures** — new model families plug into existing execution templates with zero engine code
- **Focus on the common case** — small-to-mid quantized models where developer experience beats peak throughput

---

## Who llmdot is for

**.NET developers** who want to ship local, private, or offline AI features without fighting the inference stack.

**Software architects** evaluating local LLM runtimes for desktop, edge, and server workloads where packaging simplicity, deployment predictability, and platform portability matter as much as raw throughput.

**Teams building on `Microsoft.Extensions.AI`** who need an `IChatClient`-compatible backend that runs fully in-process, with no sidecar services and no native toolchain.

If you have ever thought *"I just want to load a GGUF file in my ASP.NET Core app and stream tokens"* — llmdot is built for you.

---

## Design Principles

1. **Zero native dependencies in the core path.** The default install is pure managed .NET. Native acceleration is always additive.
2. **GGUF is the ingestion format.** No ONNX conversion. No proprietary packaging. Community models work out of the box.
3. **Architecture support is declarative, not hard-coded.** Model families are resolved into a `TransformerConfig` from GGUF metadata.
4. **Model compatibility is decoupled from hardware backend.** CPU, Vulkan, or Metal — same model, same code.
5. **Optimize for the common case.** 1–8B quantized models on consumer hardware. Small enough to fit, big enough to matter.
6. **Incremental acceleration.** Backends offload individual operations, not entire graphs. No all-or-nothing rewrites.

---

## Supported Architectures

All supported architectures collapse into **four execution templates**. Within each template, all variation is expressed through configuration — no per-model code paths.

| Template | Architectures | Example Models |
|---|---|---|
| **LLaMA-like** (sequential pre-norm) | `llama`, `phi3`, `qwen2`, `stablelm` | LLaMA-3.2, Qwen-2, Phi-3, Mistral-7B (`llama` arch in GGUF), StableLM-2 |
| **GPT-NeoX-like** (parallel residual) | `gptneox`, `phi2` | Pythia, Phi-2 |
| **Gemma-like** (embedding scaling + post-norm) | `gemma`, `gemma2` | Gemma 2B, Gemma-2 2B/9B |
| **LFM2-like** (hybrid convolution-attention) | `lfm2`, `lfm2_moe` | LFM2 350M–2.6B, LFM2-VL, LFM2-8B-A1B |

Multimodal variants (vision-language via SigLIP2, speech via FastConformer/Mimi) are planned as modality encoders on top of the base LLM backbone, leaving the core runtime unchanged. They are not implemented yet.

Quantization formats: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, K-quants (Q2_K–Q6_K), F16, BF16 and F32. GGUF v2 and v3 files are accepted.

Tokenizers: byte-level BPE (`tokenizer.ggml.model = gpt2`, e.g. Qwen2, Llama 3) and SentencePiece (`llama`, e.g. Llama 2, TinyLlama, Mistral), producing the same token ids as llama.cpp.

See [doc/model-architectures.md](doc/model-architectures.md) for the full reference.

---

## Architecture at a Glance

```
 ┌────────────────────────────────────────────────────────────────┐
 │  Application  (ASP.NET Core, desktop, CLI, worker service)     │
 └──────────────┬─────────────────────────────────────────────────┘
                │  IChatClient / IAsyncEnumerable<string>
 ┌──────────────▼─────────────────────────────────────────────────┐
 │  Llmdot.Extensions.AI   (Microsoft.Extensions.AI integration)  │
 ├────────────────────────────────────────────────────────────────┤
 │  Llmdot.Core                                                   │
 │  ┌───────────┐  ┌─────────────────┐  ┌──────────────────────┐  │
 │  │ GGUF      │  │ Architecture    │  │ Sampling & Tokenizer │  │
 │  │ Loader    │─▶│ Resolver        │─▶│                      │  │
 │  └───────────┘  └────────┬────────┘  └──────────────────────┘  │
 │                          ▼                                     │
 │                 ┌─────────────────┐                            │
 │                 │ Model Graph     │  4 execution templates     │
 │                 │ + KV / Conv     │  resolved from config      │
 │                 │   State         │                            │
 │                 └────────┬────────┘                            │
 │                          ▼                                     │
 │                 ┌─────────────────┐                            │
 │                 │ Tensor Runtime  │  managed kernels,          │
 │                 │ (IComputeBackend)│  Span<T>, intrinsics      │
 │                 └────────┬────────┘                            │
 └──────────────────────────┼─────────────────────────────────────┘
                            ▼
               ┌────────────┴────────────┐
               │                         │
         ┌─────▼─────┐            ┌──────▼──────┐
         │ CPU       │            │ Optional    │
         │ (default, │            │ GPU: Metal  │
         │  managed) │            │ / Vulkan    │
         │           │            │ (experim.)  │
         └───────────┘            └─────────────┘
```

The model graph reads only from a resolved `TransformerConfig` — never from raw GGUF keys directly. This is the central abstraction that eliminates per-architecture code paths. See [doc/architecture.md](doc/architecture.md).

---

## Project Goals

- Load and execute supported GGUF models directly from .NET
- Cover all major 1–8B decoder architectures via the four execution templates
- Support small multimodal models (vision-language, audio) through pluggable modality encoders
- Provide a clean chat and text-generation API with async streaming and cancellation
- Integrate naturally with `Microsoft.Extensions.AI` abstractions
- Deliver strong CPU performance for quantized small-to-mid-sized models
- Offer optional GPU compute backends (Vulkan, Metal) without coupling model support to a vendor format

---

## Non-Goals

- Be the fastest inference engine on every hardware target
- Replace vendor-optimized GPU runtimes for large-scale serving
- Require ONNX conversion or proprietary model packaging
- Target frontier-scale (70B+) models as an early milestone
- Accelerate via NPU — NPUs are graph compilers, not programmable compute. See [architecture.md](doc/architecture.md) for the reasoning.

---

## Packaging

| Package | Purpose | Dependencies | Status |
|---|---|---|---|
| `Llmdot.Core` | GGUF loader, model graph, CPU backend, sampling, tokenizer, chat templates | Pure managed .NET | Published on each `v*` tag |
| `Llmdot.Extensions.AI` | `IChatClient` + `AddLlmdot()` DI registration, `BackendFactory` | `Llmdot.Core`, `Llmdot.Metal`, `Llmdot.Vulkan`, `Microsoft.Extensions.AI` | Published on each `v*` tag |
| `Llmdot.Metal` | Metal compute backend (Apple Silicon) | Metal framework at runtime | Experimental: GPU dispatch for norm/softmax/element-wise/F32 matmul; quantized matmul still on CPU |
| `Llmdot.Vulkan` | Vulkan compute backend (Windows/Linux) | Vulkan loader at runtime | Scaffold: currently delegates all ops to CPU |
| `Llmdot.Cli` | `llmdot` command-line tool (`info`, `chat`, `complete`) | `Llmdot.Core`, `Llmdot.Extensions.AI` | [On NuGet](https://www.nuget.org/packages/Llmdot.Cli) (0.1.0) |
| `Llmdot.Multimodal.Vision` *(planned)* | SigLIP2 vision encoder + connector | `Llmdot.Core` | Planned |

The core runtime is the single required dependency. GPU backends are additive and opt-in; `BackendFactory.CreateBestAvailable()` tries Metal on macOS, then Vulkan, and falls back to the managed CPU backend.

### Releasing

Move the `## [Unreleased]` entries in [CHANGELOG.md](CHANGELOG.md) under a new `## [X.Y.Z] - YYYY-MM-DD` heading, then push a tag such as `v0.2.0`. [`publish.yml`](.github/workflows/publish.yml) builds and tests at that version, packs all five packages, attests build provenance, pushes to nuget.org and creates the GitHub release, whose notes start with that changelog section. If the section is missing, the workflow stops before anything is published. CI runs the same `dotnet pack` on every pull request.

One-time setup by a nuget.org owner of the `Llmdot.*` packages, either:

- **Trusted publishing (preferred):** on nuget.org, add a trusted publishing policy for `local-llm-net/llmdot`, workflow `publish.yml`, environment `nuget`; then set the repository variable `NUGET_USER` to that nuget.org account name.
- **API key:** create a key with push scope for `Llmdot.*` and store it as the `NUGET_API_KEY` secret.

---

## Repository Layout

```
llmdot/
├── src/
│   ├── Llmdot.Core/              Core runtime: GGUF loader, graph, CPU backend
│   ├── Llmdot.Extensions.AI/     Microsoft.Extensions.AI integration
│   ├── Llmdot.Cli/               llmdot command-line tool
│   ├── Llmdot.Metal/             Optional Metal compute backend
│   └── Llmdot.Vulkan/            Optional Vulkan compute backend
├── samples/
│   └── Llmdot.Sample/            Minimal end-to-end example
├── tests/
│   ├── Llmdot.Core.Tests/        xUnit tests for the core runtime
│   └── Llmdot.Extensions.AI.Tests/
├── benches/
│   └── Llmdot.Benchmarks/        BenchmarkDotNet performance suite
├── doc/                          Vision, architecture, roadmap, platform strategy
└── documentation/                MkDocs source for docs.local-llm.net/llmdot
```

Target frameworks: **net8.0**, **net9.0**, **net10.0**. `Nullable` enabled, warnings-as-errors, `LangVersion=13.0`.

---

## Status

**Pre-alpha.** The specification, architecture, and execution template design are stable. Implementation is in active development. Do not use in production yet.

Implemented in the repository:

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

Still to do:

- [ ] Validate the GPT-NeoX-like, Gemma-like and LFM2-like templates end-to-end against reference GGUF models
- [ ] Finish GPU backends (Metal quantized matmul, Vulkan GPU dispatch)
- [ ] `LlmModel` facade matching the target API shape
- [ ] Publish the library packages to NuGet
- [ ] Multimodal encoders

Track progress in [doc/roadmap.md](doc/roadmap.md).

---

## Contributing

This is an early-stage project and design feedback is welcome. Please read the [vision](doc/vision.md) and [architecture](doc/architecture.md) documents before opening an issue — most "why not X?" questions have explicit answers there (especially around ONNX, NPU, and native wrapping).

Contribution areas most valuable right now:

- GGUF quantization format coverage
- Managed kernel optimization (intrinsics, vectorization)
- Tokenizer correctness across BPE variants
- Test fixtures for additional model families

---

## Guiding Principle

> `llmdot` should aim to become the easiest way to run community GGUF models from .NET:
>
> - one core package to get started
> - one model format
> - one programming model
>
> Performance still matters, but friction reduction is the primary product advantage.

---

## License

MIT. See [LICENSE](LICENSE) for details.

## Which local-llm.net project should I use?

| If you want to... | Use |
|---|---|
| Run local models today: a production server and in-process bindings, backed by llama.cpp | [mullama](https://github.com/local-llm-net/mullama) |
| Run many model architectures in pure Rust | [unillm](https://github.com/local-llm-net/unillm) |
| Understand GPU serving, with every inference step an inspectable micro-op | [rullur](https://github.com/local-llm-net/rullur) |
| Measure honestly: evaluation methodology and AOT-compiled deployment bundles | [smid](https://github.com/local-llm-net/smid) |
| Run GGUF models from .NET | [llmdot](https://github.com/local-llm-net/llmdot) |
| Run models on-device in a Flutter / mobile app | [llamafu](https://github.com/local-llm-net/llamafu) |
| Use a desktop app to chat with local models and your documents | [clowd](https://github.com/local-llm-net/clowd) |
| Explore an experiment: LLM inference in a bare-metal unikernel | [cllm](https://github.com/local-llm-net/cllm) |
| Learn how LLMs work by building one | [zigllm](https://github.com/local-llm-net/zigllm) |

---

## Part of the local-llm.net stack

**[local-llm.net](https://www.local-llm.net)** builds open-source LLM inference for every language and every device — *LLM inference, everywhere.* This project is one of nine:

| Project | Language | What it does |
|---|---|---|
| [mullama](https://github.com/local-llm-net/mullama) | Python · Node · Go · PHP · Rust · C | Local LLM runtime & server, drop-in Ollama alternative |
| [unillm](https://github.com/local-llm-net/unillm) | Rust | Modular pure-Rust inference runtime, 47 architectures implemented (LLaMA validated with real weights) |
| [llamafu](https://github.com/local-llm-net/llamafu) | Dart / Flutter | On-device inference for mobile apps |
| llmdot **(this project)** | C# / .NET | Local GGUF inference for the .NET ecosystem |
| [cllm](https://github.com/local-llm-net/cllm) | C | Bare-metal unikernel — boots and serves HTTP; linking inference in is in progress |
| [zigllm](https://github.com/local-llm-net/zigllm) | Zig | Learn LLMs by building one, from tensors to text |
| [clowd](https://github.com/local-llm-net/clowd) | Rust / Tauri | CPU-first desktop AI assistant with document RAG and MCP tools |
| [rullur](https://github.com/local-llm-net/rullur) | Rust | Transparent inference engine, every step an inspectable micro-op |
| [smid](https://github.com/local-llm-net/smid) | Rust | Compile a known LLM deployment into an immutable .smid bundle |

🌐 [www.local-llm.net](https://www.local-llm.net) · 📚 docs.local-llm.net (coming soon) · 🐙 [github.com/local-llm-net](https://github.com/local-llm-net)
