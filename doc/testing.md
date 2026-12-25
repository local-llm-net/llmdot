# How to help test llmdot

You don't need to write code to help llmdot. Running it on your own machine and telling us what happened is one of the most useful contributions there is: it shows where llmdot works, where it breaks, and how fast it is on hardware we don't have.

## What to run

Install llmdot with `dotnet tool install -g Llmdot.Cli`, or `dotnet build -c Release` from a clone (see the [README](../README.md#quick-start)). Then:

1. `llmdot info model.gguf`
2. `llmdot complete model.gguf "The capital of France is" --max-tokens 32 --temperature 0` (Qwen2.5-0.5B and TinyLlama should start with " Paris.")
3. `llmdot chat model.gguf "Explain GGUF in one paragraph."` and time it
4. Advanced: `LLMDOT_TEST_GGUF=<model paths> dotnet test` runs the llama.cpp comparison tests

Write down the tokens/s, peak memory and load time if they're shown, plus every step that didn't work as documented.

## How to report

- **Open a [Test report](https://github.com/local-llm-net/llmdot/issues/new?template=test-report.yml)** issue. The form asks for OS, CPU, GPU, RAM, version, model, command, tokens/s, result and logs, and labels it `test-report`.
- Or comment on the **[community test matrix](https://github.com/local-llm-net/llmdot/issues/34)** with the same details; it tracks which platforms have been tested.
- If something is clearly a bug (a crash, wrong output, an error message), a bug report with the logs is even better.

Reports that say "it works" are as valuable as failures.

## What we're especially looking for

- Operating systems and CPU architectures that CI doesn't cover (Windows, macOS, ARM64)
- Low-memory machines (8 GB RAM or less)
- Popular models and quantizations not mentioned in the README
- Install friction on a clean machine

Issues labelled [`testing`](https://github.com/local-llm-net/llmdot/labels/testing) list specific things to try, and some of them are about writing tests if you'd rather code.
