using Llmdot.Loading;
using SharpFuzz;

Fuzzer.LibFuzzer.Run(span =>
{
    try
    {
        using var stream = new MemoryStream(span.ToArray());
        var model = GgufReader.Read(stream);
        var config = ArchitectureResolver.Resolve(model);
        _ = ModelValidator.Validate(model, config);
    }
    catch (InvalidDataException)
    {
        // Expected outcome for malformed GGUF input.
    }
    catch (EndOfStreamException)
    {
        // Expected outcome for truncated GGUF input.
    }
});
