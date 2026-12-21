# GGUF reader fuzzing

`fuzz/Llmdot.Fuzz` is a console harness that feeds arbitrary bytes to
`GgufReader.Read`, then `ArchitectureResolver.Resolve` and `ModelValidator.Validate` when the
header parses. Only `InvalidDataException` and `EndOfStreamException` are expected for malformed
input; any other exception, hang or process crash is a finding.

The project is standalone (not part of `Llmdot.sln`) so the normal CI build does not need
SharpFuzz. It uses [SharpFuzz](https://github.com/Metalnem/sharpfuzz) in libFuzzer mode on Linux.

## Build and instrument

```bash
dotnet publish fuzz/Llmdot.Fuzz/Llmdot.Fuzz.csproj -c Release -o fuzz/out
dotnet tool install --global SharpFuzz.CommandLine
sharpfuzz fuzz/out/Llmdot.Core.dll
```

Instrument `Llmdot.Core.dll` (the code under test). Do not instrument `Llmdot.Fuzz.dll`,
`SharpFuzz*.dll` or `System.*.dll`.

## Run with libFuzzer

Get the `libfuzzer-dotnet` host from the
[SharpFuzz releases](https://github.com/Metalnem/libfuzzer-dotnet/releases), or compile it with
`clang -fsanitize=fuzzer libfuzzer-dotnet.cc -o libfuzzer-dotnet`. Then run from the repository
root:

```bash
libfuzzer-dotnet -timeout=10 --target_path=dotnet --target_arg=fuzz/out/Llmdot.Fuzz.dll fuzz/corpus
```

The seed corpus in `fuzz/corpus/` holds two tiny valid GGUF headers (no model weights):
`minimal.gguf` and `metadata.gguf`.

When the fuzzer finds an input that throws an unexpected exception or crashes, add a regression
test to `tests/Llmdot.Core.Tests/Loading/GgufReaderTests.cs` and fix the reader. The reader
already bounds counts, string and array lengths by the remaining stream length, caps metadata,
tensor, array and dimension counts, limits array nesting, and requires `general.alignment` to be
a non-zero power of two.
