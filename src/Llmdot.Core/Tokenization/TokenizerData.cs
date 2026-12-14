namespace Llmdot.Tokenization;

/// <summary>Vocabulary family, from GGUF <c>tokenizer.ggml.model</c>.</summary>
internal enum TokenizerModel
{
    /// <summary>SentencePiece (<c>llama</c>): score-driven merges, <c>▁</c> for spaces, <c>&lt;0xNN&gt;</c> byte fallback.</summary>
    SentencePiece,

    /// <summary>Byte-level BPE (<c>gpt2</c>): rank-driven merges over GPT-2 byte characters.</summary>
    BytePairEncoding,
}

/// <summary>GGUF <c>tokenizer.ggml.token_type</c> values.</summary>
internal enum TokenType
{
    Undefined = 0,
    Normal = 1,
    Unknown = 2,
    Control = 3,
    UserDefined = 4,
    Unused = 5,
    Byte = 6,
}

/// <summary>Everything needed to build a <see cref="BpeTokenizer"/>.</summary>
internal sealed class TokenizerData
{
    public TokenizerModel Model { get; init; }
    public PreTokenizerKind PreTokenizer { get; init; } = PreTokenizerKind.Gpt2;

    /// <summary>Emit a pre-tokenized word directly when it is already a vocabulary entry (Llama 3).</summary>
    public bool IgnoreMerges { get; init; }

    public string[] Tokens { get; init; } = [];
    public float[] Scores { get; init; } = [];
    public int[] TokenTypes { get; init; } = [];
    public string[] Merges { get; init; } = [];
    public int BosTokenId { get; init; } = -1;
    public int EosTokenId { get; init; } = -1;
    public int UnknownTokenId { get; init; } = -1;
    public int EndOfTurnTokenId { get; init; } = -1;
    public int EndOfMessageTokenId { get; init; } = -1;

    /// <summary><c>null</c> selects the vocabulary family's default.</summary>
    public bool? AddBosToken { get; init; }

    public bool? AddEosToken { get; init; }

    /// <summary><c>null</c> selects the vocabulary family's default.</summary>
    public bool? AddSpacePrefix { get; init; }
}
