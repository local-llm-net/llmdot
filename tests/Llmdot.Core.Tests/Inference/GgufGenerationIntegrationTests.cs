using Llmdot.Inference;
using Llmdot.Sampling;
using Xunit;

namespace Llmdot.Core.Tests.Inference;

/// <summary>
/// Greedy generation compared with llama.cpp (<c>llama-simple</c>-style greedy decoding, CPU). Runs only
/// when <c>LLMDOT_TEST_GGUF</c> lists GGUF files; models without a reference sequence are skipped.
/// </summary>
public class GgufGenerationIntegrationTests
{
    private const string EnvironmentVariable = "LLMDOT_TEST_GGUF";
    private const string Prompt = "The capital of France is";

    // First tokens llama.cpp generates for Prompt, keyed by (architecture, vocabulary size).
    private static readonly Dictionary<(string, int), int[]> LlamaCppReference = new()
    {
        // Qwen2.5-0.5B-Instruct Q4_K_M: " Paris. It is the largest city in Europe and the"
        [("qwen2", 151936)] = [12095, 13, 1084, 374, 279, 7772, 3283, 304, 4505, 323, 279],
        // TinyLlama-1.1B-Chat Q4_0: " Paris.\n\n2. The capital of Spain is Madrid."
        [("llama", 32000)] = [3681, 29889, 13, 13, 29906, 29889, 450, 7483, 310, 13616, 338, 9669, 29889],
    };

    [GgufFact]
    public async Task GreedyGeneration_MatchesLlamaCpp()
    {
        foreach (var path in ModelPaths())
        {
            using var model = LoadedModel.Load(File.OpenRead(path));
            if (!LlamaCppReference.TryGetValue((model.Config.Architecture, model.Config.VocabSize), out var expected))
                continue;

            var engine = new InferenceEngine(model);
            var prompt = model.Tokenizer.Encode(Prompt, addSpecialTokens: true, parseSpecialTokens: true);
            var options = new GenerationOptions
            {
                MaxTokens = expected.Length,
                Sampling = new SamplingOptions { Temperature = 0f, RepeatPenalty = 1f },
            };

            var generated = new List<int>();
            await foreach (var token in engine.Generate(prompt, options))
                generated.Add(token);

            Assert.Equal(expected, generated);
        }
    }

    private static string[] ModelPaths() =>
        (Environment.GetEnvironmentVariable(EnvironmentVariable) ?? string.Empty)
            .Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);

    private sealed class GgufFactAttribute : FactAttribute
    {
        public GgufFactAttribute()
        {
            if (ModelPaths().Length == 0)
                Skip = $"Set {EnvironmentVariable} to one or more GGUF model paths to run.";
        }
    }
}
