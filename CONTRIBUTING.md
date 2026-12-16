# Contributing to llmdot

Thanks for your interest in contributing. llmdot is a pure managed .NET runtime for GGUF language models: a GGUF loader, a configuration-driven transformer graph, a CPU backend, tokenizers and chat templates, a `Microsoft.Extensions.AI` integration and a CLI, with no native dependencies in the core. It is pre-alpha, so APIs and behavior may change between releases. Issues and PRs are welcome.

This file covers what is specific to llmdot. For claiming issues, the Contributors team, mentorship and the code of conduct, see the [org-wide contributing guide](https://github.com/local-llm-net/.github/blob/main/CONTRIBUTING.md). [AGENTS.md](AGENTS.md) has the conventions and the list of files not to touch.

## Reporting issues

When opening an issue, please include:

- The version (or commit) you're on
- Your platform / language runtime version
- A minimal reproduction
- What you expected vs. what happened

If you have a fix or workaround, mention it — even partial information helps.

## Pull requests

1. **Fork** the repository and create a feature branch from `main`.
2. **Make focused changes**: keep each PR scoped to one logical change.
3. **Add tests** for new behavior or bug fixes when there's a reasonable place to put them.
4. **Run existing tests** locally and ensure they pass.
5. **Write a clear commit message** that explains *why* the change is needed, not just *what* changed.
6. **Open a PR** with a description that covers motivation, approach, and any tradeoffs.

Smaller, well-described PRs are merged faster than large multi-purpose ones.

## Code style

- Match the existing style in the file you're editing.
- Follow [`.editorconfig`](.editorconfig). Run `dotnet format` on the files you changed and keep unrelated formatting out of the diff.
- [`Directory.Build.props`](Directory.Build.props) sets `TreatWarningsAsErrors` and uses the `latest-recommended` analyzer rules. Compiler and analyzer warnings can fail the build. Resolve new warnings in the code and explain any suppression in the PR.

## Build and test

Install the .NET 10 SDK to build the solution. The projects target .NET 8, 9, and 10, so also install the .NET 8 and 9 runtimes to run every test target. The .NET 10 SDK includes the .NET 10 runtime. Use `dotnet --list-sdks` and `dotnet --list-runtimes` to check your installation.

From the repository root, run the same commands as [CI](.github/workflows/ci.yml):

```sh
dotnet restore
dotnet build -c Release --no-restore
dotnet test -c Release --no-build --verbosity normal
```

These three commands were run on a fresh clone (Linux x64, .NET SDK 10.0 with the 8.0 and 9.0 runtimes) while writing this guide. Restore took about 15 seconds, the build about 35 seconds and the tests about 10 seconds: about 340 tests per target framework pass, and 3 GGUF tests skip without a model. Expect 10 to 15 minutes from a clean machine, most of it installing the SDK and runtimes. No GPU and no model file are needed. Windows, macOS and Linux all work, but CI only runs on Linux x64 (#38).

## Code map

| Path | What lives there | Start here if you want to... |
|---|---|---|
| `src/Llmdot.Core/Loading/` | `GgufReader`, GGUF metadata and tensor info, `ArchitectureResolver`, `TensorNameResolver`, `ModelValidator` | read a new GGUF field, or support a new model family as configuration |
| `src/Llmdot.Core/Models/` | `TransformerConfig` and the enums it is built from (attention, FFN, norm, RoPE, execution template) | see what the graph can express |
| `src/Llmdot.Core/Tensors/` | `TensorOps` (dequantization and matmul dispatch), `Dequantize/` block and K-quant kernels, AVX2 matvec, numeric helpers | add or fix a quantization format (#20, #21) |
| `src/Llmdot.Core/Inference/` | `LoadedModel`, `InferenceEngine`, `ChatSession`, KV and convolution caches, MoE routing, `Backends/CpuBackend` | change the forward pass or generation |
| `src/Llmdot.Core/Sampling/` | `Sampler` and `SamplingOptions` (temperature, top-k, top-p, repeat penalty, seed) | change how tokens are picked |
| `src/Llmdot.Core/Tokenization/` | BPE and SentencePiece tokenizers, chat templates and the small `Jinja/` engine | fix tokenization or a chat template |
| `src/Llmdot.Extensions.AI/` | `LlmdotChatClient` (`IChatClient`), `AddLlmdot()` registration, `BackendFactory` | work on the Microsoft.Extensions.AI integration (#23) |
| `src/Llmdot.Cli/` | The `llmdot` tool: `Program.cs`, `Commands/` (`info`, `chat`, `complete`), `CliOutput.cs` | change the command line (#24) |
| `src/Llmdot.Metal/`, `src/Llmdot.Vulkan/` | Experimental GPU backends behind `IComputeBackend` (Vulkan currently runs on the CPU) | work on GPU support (Metal needs a Mac) |
| `tests/Llmdot.Core.Tests/` | xUnit tests, mirroring the `Core` folders; GGUF integration tests compare with llama.cpp output | find the test next to the code you change |
| `tests/Llmdot.Extensions.AI.Tests/`, `tests/Llmdot.Cli.Tests/` | Tests for the chat client and the CLI options | test the integration or the CLI |
| `benches/`, `samples/` | BenchmarkDotNet project and a console sample | measure performance, or try the library end to end |
| `doc/` | Design documents: vision, architecture, roadmap, model architectures, platform strategy | understand why things are built the way they are |
| `documentation/` | MkDocs user docs | update user-facing docs |

## Your first change

These are open, unclaimed code tasks that need only the SDK. Comment on the issue to claim it first.

- **#20 BF16 weight matrices throw `NotSupportedException` in `TensorOps.MatMul`.** Start at `DequantizeRow` in `src/Llmdot.Core/Tensors/TensorOps.cs`, which has no BF16 case, and extend `tests/Llmdot.Core.Tests/Tensors/MatMulKernelTests.cs`.
- **#21 Golden-value dequantization tests for Q4_1, Q5_0 and Q5_1.** Copy the pattern in `tests/Llmdot.Core.Tests/Tensors/DequantizeKTests.cs` and generate expected values with `gguf.quants.dequantize` in Python.
- **#23 `LlmdotChatClient`: honour all `ChatOptions` and report token usage and finish reason.** Start at `ToGenerationOptions` in `src/Llmdot.Extensions.AI/LlmdotChatClient.cs` and add cases to `tests/Llmdot.Extensions.AI.Tests/LlmdotChatClientTests.cs`.
- **#24 `llmdot info --json` and `complete --json`.** Start in `src/Llmdot.Cli/Commands/InfoCommand.cs` and use `System.Text.Json` source generation so the CLI stays NativeAOT-friendly.

The [roadmap board](https://github.com/orgs/local-llm-net/projects/1) has the rest.

## Tests

- Add tests for new behavior when there's a reasonable place to put them.
- Update tests that the change breaks rather than deleting them; if behavior is genuinely deprecated, document why in the PR.
- Tests that need real model files are skipped by default. Set `LLMDOT_TEST_GGUF` to one or more GGUF paths (separated by the platform path separator) to run them, e.g. `LLMDOT_TEST_GGUF=/models/qwen2.5-0.5b-instruct-q4_k_m.gguf dotnet test`.

## Benchmarks and sample

To select and run a BenchmarkDotNet benchmark from [`benches/Llmdot.Benchmarks`](benches/Llmdot.Benchmarks):

```sh
dotnet run -c Release --project benches/Llmdot.Benchmarks -f net10.0
```

Run the console sample from [`samples/Llmdot.Sample`](samples/Llmdot.Sample) with a local GGUF model and an optional prompt:

```sh
dotnet run -c Release --project samples/Llmdot.Sample -f net10.0 -- /path/to/model.gguf "Explain what a tokenizer does."
```

## Documentation

- Update the README or docs site (`documentation/`) when public behavior changes.
- New features that are reachable from the public API need at least a one-paragraph note.

## What a good PR looks like

- One issue per PR, linked with `Fixes #N`.
- A description that says what changed, why, and which commands you ran, including any GGUF models you set in `LLMDOT_TEST_GGUF`.
- A test that fails before the change and passes after it, when the change is a bug fix.
- No new warnings (they fail the build), no `NoWarn` without a reason, and no unrelated reformatting.

## Code of conduct, claiming issues and membership

Claiming issues, becoming a member of the Contributors team, mentorship, design discussions and the code of conduct are covered in the [org-wide contributing guide](https://github.com/local-llm-net/.github/blob/main/CONTRIBUTING.md).

## Security

Please don't report security vulnerabilities in a public issue. Use this repository's **Security** tab and choose **Report a vulnerability**, so the report stays private until a fix is ready. [SECURITY.md](./SECURITY.md) covers scope and response times.

## Questions

Ask in [Discussions](https://github.com/local-llm-net/llmdot/discussions) under **Q&A**, or open an issue tagged `question` if you're unsure about:

- Whether a contribution is in scope
- How to set up the development environment
- Architecture or design decisions
- Whether a feature is planned
