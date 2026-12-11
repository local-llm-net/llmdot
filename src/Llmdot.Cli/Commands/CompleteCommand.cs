using Llmdot.Inference;

namespace Llmdot.Cli.Commands;

internal static class CompleteCommand
{
    public static async Task<int> RunAsync(string modelPath, string prompt, CommandOptions options, CancellationToken cancellationToken)
    {
        if (!File.Exists(modelPath))
        {
            CliOutput.WriteError($"Model file not found: {modelPath}");
            return 1;
        }

        using var stream = File.OpenRead(modelPath);
        using var model = LoadedModel.Load(stream);
        var engine = new InferenceEngine(model);

        var tokens = model.Tokenizer.Encode(prompt, addSpecialTokens: true, parseSpecialTokens: true);
        var genOptions = options.ToGenerationOptions();
        var decoder = model.Tokenizer.CreateStreamingDecoder();

        await foreach (var tokenId in engine.Generate(tokens, genOptions, cancellationToken))
            Console.Write(decoder.Append(tokenId));

        Console.WriteLine(decoder.Flush());
        return 0;
    }
}
