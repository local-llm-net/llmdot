using System.Text;
using Llmdot.Loading;
using Llmdot.Tokenization;
using Xunit;

namespace Llmdot.Core.Tests.Tokenization;

public class BpeTokenizerTests
{
    [Fact]
    public void FromGguf_ParsesTokensAndMerges()
    {
        using var ms = new MemoryStream();
        WriteGguf(ms, [
            ("general.architecture", GgufValueType.String, "llama"),
            ("llama.embedding_length", GgufValueType.UInt32, 32),
            ("llama.block_count", GgufValueType.UInt32, 1),
            ("llama.context_length", GgufValueType.UInt32, 128),
            ("llama.feed_forward_length", GgufValueType.UInt32, 64),
            ("llama.attention.head_count", GgufValueType.UInt32, 4),
            ("llama.attention.head_count_kv", GgufValueType.UInt32, 4),
            ("llama.attention.layer_norm_rms_epsilon", GgufValueType.Float32, 1e-5f),
        ]);
        ms.Position = 0;
        var model = GgufReader.Read(ms);

        var tokenizer = BpeTokenizer.FromGguf(model.Metadata);

        Assert.Equal(0, tokenizer.VocabSize);
    }

    [Fact]
    public void FromGguf_ReadsVocabularyTypeAndSpecialTokenSettings()
    {
        var tokens = ByteTokens().Concat(["Ġh", "<|endoftext|>", "<|im_start|>", "<|im_end|>"]).ToArray();
        var types = tokens.Select((_, i) => i >= 257 ? 3 : 1).Cast<object>().ToArray();
        var metadata = new GgufMetadata(new Dictionary<string, GgufMetadataValue>
        {
            ["tokenizer.ggml.model"] = new() { Type = GgufValueType.String, Value = "gpt2" },
            ["tokenizer.ggml.pre"] = new() { Type = GgufValueType.String, Value = "qwen2" },
            ["tokenizer.ggml.tokens"] = new() { Type = GgufValueType.Array, Value = tokens.Cast<object>().ToArray() },
            ["tokenizer.ggml.token_type"] = new() { Type = GgufValueType.Array, Value = types },
            ["tokenizer.ggml.merges"] = new() { Type = GgufValueType.Array, Value = new object[] { "Ġ h" } },
            ["tokenizer.ggml.bos_token_id"] = new() { Type = GgufValueType.UInt32, Value = 257u },
            ["tokenizer.ggml.eos_token_id"] = new() { Type = GgufValueType.UInt32, Value = 259u },
            ["tokenizer.ggml.add_bos_token"] = new() { Type = GgufValueType.Bool, Value = false },
        });

        var tokenizer = BpeTokenizer.FromGguf(metadata);

        Assert.Equal(260, tokenizer.VocabSize);
        Assert.False(tokenizer.AddBosToken);
        Assert.Equal(new[] { 258, 256, 259 }, tokenizer.Encode("<|im_start|> h<|im_end|>", addSpecialTokens: true, parseSpecialTokens: true));
        Assert.True(tokenizer.IsEndOfGeneration(259));
        Assert.True(tokenizer.IsEndOfGeneration(257)); // <|endoftext|>
        Assert.False(tokenizer.IsEndOfGeneration(258));
    }

    [Fact]
    public void Encode_MergesByRank_WithinPreTokenizedWords()
    {
        var tokenizer = CreateBpe(["h e", "l l", "he ll", "hell o", "Ġ w", "o r", "l d", "Ġw or", "Ġwor ld"]);

        var ids = tokenizer.Encode("hello world");

        Assert.Equal(new[] { "hello", " world" }, Pieces(tokenizer, ids));
        Assert.Equal("hello world", tokenizer.Decode(ids));
    }

    [Theory]
    [InlineData(new[] { "a b", "b c" }, new[] { "ab", "c" })]
    [InlineData(new[] { "b c", "a b" }, new[] { "a", "bc" })]
    public void Encode_LowestRankMergeWins(string[] merges, string[] expected)
    {
        var tokenizer = CreateBpe(merges);

        Assert.Equal(expected, Pieces(tokenizer, tokenizer.Encode("abc")));
    }

    [Fact]
    public void Encode_DoesNotMergeAcrossWordBoundaries()
    {
        // "o" and " w" are separate pre-tokenizer words, so the "o Ġ" merge must not apply.
        var tokenizer = CreateBpe(["o Ġ", "Ġ w"]);

        Assert.Equal(new[] { "o", " w" }, Pieces(tokenizer, tokenizer.Encode("o w")));
    }

    [Fact]
    public void Encode_MultiByteCharacters_UseByteLevelSymbols()
    {
        var tokenizer = CreateBpe([]);

        var ids = tokenizer.Encode("é");

        Assert.Equal(new[] { 0xC3, 0xA9 }, ids);
        Assert.Equal("é", tokenizer.Decode(ids));
    }

    [Theory]
    [InlineData("plain ASCII text")]
    [InlineData("  leading, trailing and   multiple spaces  ")]
    [InlineData("tabs\tand\nnewlines\r\n\n")]
    [InlineData("digits 1234567890 and 3.14")]
    [InlineData("emoji 🍕🎉 👨‍👩‍👧 and CJK 你好，世界 and Ελληνικά")]
    [InlineData("code: if (x) { return y[i] * 2; } // done")]
    public void DecodeEncode_RoundTrips(string text)
    {
        var tokenizer = CreateBpe(["Ġ t", "e x", "ex t", "Ġt ext"]);

        Assert.Equal(text, tokenizer.Decode(tokenizer.Encode(text)));
    }

    [Fact]
    public void Encode_SplitsSpecialTokens_WhenParsingSpecialTokens()
    {
        var tokenizer = CreateBpe(["Ġ h"], specials: ["<|im_start|>", "<|im_end|>"]);
        var imStart = tokenizer.VocabSize - 2;
        var imEnd = tokenizer.VocabSize - 1;

        var ids = tokenizer.Encode("<|im_start|>user\n h<|im_end|>");

        Assert.Equal(imStart, ids[0]);
        Assert.Equal(imEnd, ids[^1]);
        Assert.Equal("<|im_start|>user\n h<|im_end|>", tokenizer.Decode(ids));

        var literal = tokenizer.Encode("<|im_start|>", addSpecialTokens: false, parseSpecialTokens: false);
        Assert.DoesNotContain(imStart, literal);
        Assert.Equal("<|im_start|>", tokenizer.Decode(literal));
    }

    [Fact]
    public void StreamingDecoder_HoldsBackIncompleteUtf8()
    {
        var tokenizer = CreateBpe([]);
        var ids = tokenizer.Encode("€!"); // three bytes for €, then '!'
        var decoder = tokenizer.CreateStreamingDecoder();

        var pieces = ids.Select(decoder.Append).ToList();

        Assert.Equal(new[] { "", "", "€", "!" }, pieces);
    }

    [Fact]
    public void StreamingDecoder_NeverEmitsATruncatedCharacter()
    {
        var tokenizer = CreateBpe([]);
        var ids = tokenizer.Encode("a€");
        var decoder = tokenizer.CreateStreamingDecoder();

        // Generation stopped after the first byte of €: only "a" is ever produced.
        Assert.Equal("a", decoder.Append(ids[0]) + decoder.Append(ids[1]));

        decoder.Reset();
        Assert.Equal("b", decoder.Append(tokenizer.Encode("b")[0]));
    }

    [Fact]
    public void BosEosTokenIds_SetCorrectly()
    {
        var tokens = new[] { "<pad>", "<bos>", "<eos>" };
        var scores = new float[] { 0f, 0f, 0f };
        var merges = Array.Empty<string>();

        var tokenizer = new BpeTokenizer(tokens, scores, merges, bosTokenId: 1, eosTokenId: 2);

        Assert.Equal(1, tokenizer.BosTokenId);
        Assert.Equal(2, tokenizer.EosTokenId);
    }

    [Fact]
    public void Encode_EmptyString_ReturnsEmpty()
    {
        var tokens = new[] { "<unk>" };
        var scores = new float[] { 0f };
        var merges = Array.Empty<string>();

        var tokenizer = new BpeTokenizer(tokens, scores, merges, bosTokenId: 0, eosTokenId: 0);
        var encoded = tokenizer.Encode("");

        Assert.Empty(encoded);
    }

    private static string[] Pieces(BpeTokenizer tokenizer, int[] ids) => ids.Select(tokenizer.Decode).ToArray();

    private static IEnumerable<string> ByteTokens() =>
        Enumerable.Range(0, 256).Select(b => ByteLevelEncoding.ToChar((byte)b).ToString());

    /// <summary>
    /// Byte-level BPE vocabulary: the 256 byte symbols (id = byte value), then one token per merge
    /// result in merge order, then the given control tokens.
    /// </summary>
    private static BpeTokenizer CreateBpe(string[] merges, string[]? specials = null)
    {
        var tokens = ByteTokens().ToList();
        foreach (var merge in merges)
        {
            var merged = merge.Replace(" ", "", StringComparison.Ordinal);
            if (!tokens.Contains(merged))
                tokens.Add(merged);
        }

        var types = Enumerable.Repeat(1, tokens.Count).ToList();
        foreach (var special in specials ?? [])
        {
            tokens.Add(special);
            types.Add(3);
        }

        return new BpeTokenizer(new TokenizerData
        {
            Model = TokenizerModel.BytePairEncoding,
            PreTokenizer = PreTokenizerKind.Qwen2,
            Tokens = tokens.ToArray(),
            TokenTypes = types.ToArray(),
            Merges = merges,
        });
    }

    private static void WriteGguf(Stream stream, (string key, GgufValueType type, object value)[] metadata)
    {
        using var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);
        writer.Write(new byte[] { (byte)'G', (byte)'G', (byte)'U', (byte)'F' });
        writer.Write((uint)3);
        writer.Write((ulong)0);
        writer.Write((ulong)metadata.Length);

        foreach (var (key, type, value) in metadata)
        {
            WriteGgufString(writer, key);
            writer.Write((uint)type);
            WriteMetadataValue(writer, type, value);
        }

        writer.Flush();
    }

    private static void WriteMetadataValue(BinaryWriter writer, GgufValueType type, object value)
    {
        switch (type)
        {
            case GgufValueType.UInt32:
                WriteU32LE(writer, (uint)(int)value);
                break;
            case GgufValueType.Float32:
                WriteF32LE(writer, (float)value);
                break;
            case GgufValueType.String:
                WriteGgufString(writer, (string)value);
                break;
            case GgufValueType.Bool:
                WriteU32LE(writer, (bool)value ? 1u : 0u);
                break;
            default:
                throw new NotSupportedException($"Test helper: {type}");
        }
    }

    private static void WriteGgufString(BinaryWriter writer, string value)
    {
        var bytes = Encoding.UTF8.GetBytes(value);
        WriteU64LE(writer, (ulong)bytes.Length);
        writer.Write(bytes);
    }

    private static void WriteU32LE(BinaryWriter writer, uint value)
    {
        var buf = new byte[4];
        System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(buf, value);
        writer.Write(buf);
    }

    private static void WriteU64LE(BinaryWriter writer, ulong value)
    {
        var buf = new byte[8];
        System.Buffers.Binary.BinaryPrimitives.WriteUInt64LittleEndian(buf, value);
        writer.Write(buf);
    }

    private static void WriteF32LE(BinaryWriter writer, float value)
    {
        var buf = new byte[4];
        System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(buf, value);
        writer.Write(buf);
    }
}