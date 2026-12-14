using Llmdot.Loading;
using Llmdot.Tokenization;
using Xunit;

namespace Llmdot.Core.Tests.Tokenization;

/// <summary>
/// Runs only when <c>LLMDOT_TEST_GGUF</c> lists one or more GGUF files (separated by the platform path
/// separator). Expected ids were produced by llama.cpp's <c>llama-tokenize</c> (BOS added per model
/// metadata, special tokens parsed) for Qwen2.5-Instruct and TinyLlama-1.1B-Chat.
/// </summary>
public class GgufTokenizerIntegrationTests
{
    private const string EnvironmentVariable = "LLMDOT_TEST_GGUF";

    private static readonly string[] RoundTripCorpus =
    [
        "Hello world! This is a simple English sentence.",
        " leading space",
        "multiple    spaces   between  words",
        "line one\nline two\n\nline four\r\nwindows line\n",
        "\tindented\twith\ttabs\t\t end",
        "1234567890 and 3.14159 and 1,000,000",
        "It's, don't, they're, we've, I'm, you'll, he'd, IT'S",
        "def foo(x):\n    return x * 2  # comment\n",
        "I love 🍕 and 🎉🎉! 👨‍👩‍👧 family 🇫🇷",
        "你好，世界！日本語のテキスト。한국어 텍스트",
        "Café naïve résumé façade Ångström",
        "𝐀𝐁𝐂 𠀀",
    ];

    // Keyed by vocabulary size.
    private static readonly Dictionary<int, (string Text, int[] Ids)[]> LlamaCppReference = new()
    {
        [151936] = // Qwen2.5 (gpt2 BPE, qwen2 pre-tokenizer, no BOS)
        [
            ("Hello world! This is a simple English sentence.", [9707, 1879, 0, 1096, 374, 264, 4285, 6364, 11652, 13]),
            ("multiple    spaces   between  words", [35673, 262, 12621, 256, 1948, 220, 4244]),
            ("line one\nline two\n\nline four\r\nwindows line\n", [1056, 825, 198, 1056, 1378, 271, 1056, 3040, 319, 27077, 1555, 198]),
            ("1234567890 and 3.14159", [16, 17, 18, 19, 20, 21, 22, 23, 24, 15, 323, 220, 18, 13, 16, 19, 16, 20, 24]),
            ("I love 🍕 and 🎉🎉! 👨‍👩‍👧 family 🇫🇷", [40, 2948, 11162, 235, 243, 323, 11162, 236, 231, 144841, 0, 61804, 101, 378, 235, 145233, 378, 235, 145665, 2997, 11162, 229, 104, 145070]),
            ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n",
                [151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 3838, 374, 220, 17, 10, 17, 30, 151645, 198, 151644, 77091, 198]),
        ],
        [32000] = // TinyLlama / Llama 2 (SentencePiece, BOS added)
        [
            ("Hello world! This is a simple English sentence.", [1, 15043, 3186, 29991, 910, 338, 263, 2560, 4223, 10541, 29889]),
            ("multiple    spaces   between  words", [1, 2999, 268, 22854, 1678, 14811, 259, 9303]),
            ("line one\nline two\n\nline four\r\nwindows line\n", [1, 1196, 697, 13, 1220, 1023, 13, 13, 1220, 3023, 30004, 13, 10499, 1196, 13]),
            ("I love 🍕 and 🎉🎉! 👨‍👩‍👧 family 🇫🇷", [1, 306, 5360, 29871, 243, 162, 144, 152, 322, 29871, 243, 162, 145, 140, 243, 162, 145, 140, 29991, 29871, 243, 162, 148, 171, 30722, 243, 162, 148, 172, 30722, 243, 162, 148, 170, 3942, 29871, 243, 162, 138, 174, 243, 162, 138, 186]),
            ("<|user|>\nWhat is the capital of France?</s>\n<|assistant|>\n",
                [1, 529, 29989, 1792, 29989, 29958, 13, 5618, 338, 278, 7483, 310, 3444, 29973, 2, 29871, 13, 29966, 29989, 465, 22137, 29989, 29958, 13]),
        ],
    };

    [GgufFact]
    public void Encode_MatchesLlamaCppTokenIds()
    {
        foreach (var path in ModelPaths())
        {
            var tokenizer = LoadTokenizer(path);
            if (!LlamaCppReference.TryGetValue(tokenizer.VocabSize, out var cases))
                continue;

            foreach (var (text, ids) in cases)
                Assert.Equal(ids, tokenizer.Encode(text, addSpecialTokens: true, parseSpecialTokens: true));
        }
    }

    [GgufFact]
    public void DecodeEncode_RoundTrips()
    {
        foreach (var path in ModelPaths())
        {
            var tokenizer = LoadTokenizer(path);
            foreach (var text in RoundTripCorpus)
                Assert.Equal(text, tokenizer.Decode(tokenizer.Encode(text)));
        }
    }

    private static BpeTokenizer LoadTokenizer(string path)
    {
        using var stream = File.OpenRead(path);
        return BpeTokenizer.FromGguf(GgufReader.Read(stream).Metadata);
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
