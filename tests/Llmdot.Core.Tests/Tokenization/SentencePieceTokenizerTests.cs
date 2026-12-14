using Llmdot.Tokenization;
using Xunit;

namespace Llmdot.Core.Tests.Tokenization;

/// <summary>SentencePiece (<c>tokenizer.ggml.model = llama</c>) behaviour, following llama.cpp.</summary>
public class SentencePieceTokenizerTests
{
    private const int Unk = 0;
    private const int Bos = 1;
    private const int Eos = 2;

    [Fact]
    public void Encode_PrependsSpaceAndMergesHighestScoringPieces()
    {
        var tokenizer = Create();

        var ids = tokenizer.Encode("hello world");

        Assert.Equal(new[] { " hello", " world" }, ids.Select(tokenizer.Decode));
    }

    [Fact]
    public void Encode_AddsBosWhenRequested()
    {
        var tokenizer = Create();

        var ids = tokenizer.Encode("hello", addSpecialTokens: true, parseSpecialTokens: true);

        Assert.True(tokenizer.AddBosToken);
        Assert.Equal(Bos, ids[0]);
        Assert.Equal(" hello", tokenizer.Decode(ids[1]));
    }

    [Fact]
    public void Encode_HigherScoreWinsOverEarlierPosition()
    {
        var tokenizer = Create(addSpacePrefix: false, extra: [("ab", -2f), ("bc", -1f)]);

        Assert.Equal(new[] { "a", "bc" }, tokenizer.Encode("abc").Select(tokenizer.Decode));
    }

    [Fact]
    public void Encode_UnknownCharacters_FallBackToByteTokens()
    {
        var tokenizer = Create();

        var ids = tokenizer.Encode("é");

        // "▁" then the two UTF-8 bytes of é as <0xC3><0xA9>.
        Assert.Equal(3, ids.Length);
        Assert.Equal(" ", tokenizer.Decode(ids[0]));
        Assert.Equal(new byte[] { 0xC3 }, tokenizer.GetTokenBytes(ids[1]).ToArray());
        Assert.Equal(new byte[] { 0xA9 }, tokenizer.GetTokenBytes(ids[2]).ToArray());
        Assert.Equal("é", tokenizer.Decode(ids));
    }

    [Fact]
    public void Encode_SpecialTokenText_MapsToControlTokenAndRestartsSpacePrefix()
    {
        var tokenizer = Create();

        var ids = tokenizer.Encode("hello</s>world");

        // llama.cpp inserts "▁" again after a special token.
        Assert.Equal(new[] { " hello", "</s>", " world" }, ids.Select(tokenizer.Decode));
        Assert.Equal(Eos, ids[1]);
        Assert.Equal("hello</s>world", tokenizer.Decode(ids));
    }

    [Theory]
    [InlineData("hello world")]
    [InlineData(" hello  world ")]
    [InlineData("héllo\nwörld\t!")]
    [InlineData("<s>hello</s> world</s>")]
    [InlineData("🎉 你好")]
    public void DecodeEncode_RoundTrips(string text)
    {
        var tokenizer = Create();

        Assert.Equal(text, tokenizer.Decode(tokenizer.Encode(text)));
    }

    [Fact]
    public void StreamingDecoder_AssemblesByteTokensIntoCharacters()
    {
        var tokenizer = Create();
        var ids = tokenizer.Encode("é");
        var decoder = tokenizer.CreateStreamingDecoder();

        Assert.Equal(new[] { " ", "", "é" }, ids.Select(decoder.Append));
    }

    [Fact]
    public void LegacyConstructor_InfersByteTokensAndUnescapesSpaces()
    {
        var tokens = new[] { "<unk>", "▁hello", "<0x0A>" };
        var tokenizer = new BpeTokenizer(tokens, [0f, -1f, 0f], [], bosTokenId: 0, eosTokenId: 0);

        Assert.Equal(" hello", tokenizer.Decode(1));
        Assert.Equal("\n", tokenizer.Decode(2));
    }

    [Fact]
    public void IsEndOfGeneration_IncludesEos()
    {
        var tokenizer = Create();

        Assert.True(tokenizer.IsEndOfGeneration(Eos));
        Assert.False(tokenizer.IsEndOfGeneration(Bos));
    }

    private static BpeTokenizer Create(bool addSpacePrefix = true, (string Piece, float Score)[]? extra = null)
    {
        var tokens = new List<string> { "<unk>", "<s>", "</s>" };
        var types = new List<int> { 2, 3, 3 };
        var scores = new List<float> { 0f, 0f, 0f };

        for (var b = 0; b < 256; b++)
        {
            tokens.Add($"<0x{b:X2}>");
            types.Add(6);
            scores.Add(0f);
        }

        // Longer pieces score higher, as in a trained SentencePiece model.
        string[] pieces = ["▁", "a", "b", "c", "d", "e", "h", "l", "o", "r", "w", "!", "\t",
            "▁h", "▁he", "▁hel", "▁hell", "▁hello", "▁w", "▁wo", "▁wor", "▁worl", "▁world", "ll", "or"];
        foreach (var piece in pieces)
        {
            tokens.Add(piece);
            types.Add(1);
            scores.Add(piece.Length - 10f);
        }

        foreach (var (piece, score) in extra ?? [])
        {
            tokens.Add(piece);
            types.Add(1);
            scores.Add(score);
        }

        return new BpeTokenizer(new TokenizerData
        {
            Model = TokenizerModel.SentencePiece,
            Tokens = tokens.ToArray(),
            TokenTypes = types.ToArray(),
            Scores = scores.ToArray(),
            BosTokenId = Bos,
            EosTokenId = Eos,
            UnknownTokenId = Unk,
            AddSpacePrefix = addSpacePrefix,
        });
    }
}
