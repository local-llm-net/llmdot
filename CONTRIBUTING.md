# Contributing

Thanks for your interest in contributing. This project is part of an active development portfolio; APIs and behavior may change between releases. Issues and PRs are welcome.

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

## Areas that need help

- Documentation polish and missing examples
- Test coverage on edge cases
- Platform-specific bug reports
- Real-world usage notes

## Code of conduct

- Be respectful and constructive.
- Focus on technical merit.
- Help others learn and improve.
- Don't tolerate harassment.

## Security

Please don't report security vulnerabilities in a public issue. Use this repository's **Security** tab and choose **Report a vulnerability**, so the report stays private until a fix is ready. [SECURITY.md](./SECURITY.md) covers scope and response times.

## Questions

Open an issue tagged `question` if you're unsure about:

- Whether a contribution is in scope
- How to set up the development environment
- Architecture or design decisions
- Whether a feature is planned

Reaching the maintainer privately: **contact@local-llm.net**.
