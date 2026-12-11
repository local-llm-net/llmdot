using System.Globalization;
using System.Text;
using Llmdot.Loading;

namespace Llmdot.Tokenization;

/// <summary>
/// Tokenizer for GGUF vocabularies. Supports byte-level BPE vocabularies
/// (<c>tokenizer.ggml.model = gpt2</c>: Qwen2, Llama 3, SmolLM, ...) and SentencePiece vocabularies
/// (<c>tokenizer.ggml.model = llama</c>: Llama 2, TinyLlama, Mistral, ...), following llama.cpp's
/// behaviour token-for-token.
/// </summary>
public sealed class BpeTokenizer
{
    private const char SentencePieceSpace = '▁';

    // Token texts llama.cpp treats as end-of-generation (and therefore as control tokens), including
    // the fill-in-the-middle pad/repo/file-separator markers.
    private static readonly HashSet<string> EndOfGenerationTexts = new(StringComparer.Ordinal)
    {
        "<|eot_id|>", "<|eot|>", "<|im_end|>", "<|end|>", "<|return|>", "<|call|>", "<|flush|>", "<|calls|>",
        "<end_of_turn>", "<|endoftext|>", "</s>", "<|eom_id|>", "<EOT>", "_<EOT>", "[EOT]", "[EOS]",
        "<|end_of_text|>", "<end_of_utterance>", "<eos>", "<turn|>", "<｜end▁of▁sentence｜>",
        "<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]",
        "<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>",
        "<|file_sep|>",
    };

    private readonly string[] _idToToken;
    private readonly Dictionary<string, int> _tokenToId;
    private readonly float[] _scores;
    private readonly TokenType[] _tokenTypes;
    private readonly Dictionary<(string Left, string Right), int> _mergeRanks;
    private readonly TokenizerModel _model;
    private readonly PreTokenizerKind _preTokenizer;
    private readonly bool _ignoreMerges;
    private readonly int[] _specialTokens;
    private readonly HashSet<int> _endOfGeneration;
    private readonly byte[]?[] _pieceCache;

    public int VocabSize => _idToToken.Length;
    public int BosTokenId { get; }
    public int EosTokenId { get; }

    /// <summary>Whether the model expects a BOS token at the start of a prompt.</summary>
    public bool AddBosToken { get; }

    /// <summary>Whether the model expects an EOS token at the end of a prompt.</summary>
    public bool AddEosToken { get; }

    /// <summary>Whether SentencePiece input gets a leading space (<c>▁</c>) before tokenization.</summary>
    public bool AddSpacePrefix { get; }

    /// <summary>
    /// Creates a SentencePiece-style tokenizer from a plain vocabulary (used by tests and tools).
    /// </summary>
    internal BpeTokenizer(
        string[] tokens,
        float[] scores,
        string[] merges,
        int bosTokenId,
        int eosTokenId)
        : this(new TokenizerData
        {
            Model = TokenizerModel.SentencePiece,
            Tokens = tokens,
            Scores = scores,
            Merges = merges,
            BosTokenId = bosTokenId,
            EosTokenId = eosTokenId,
        })
    {
    }

    internal BpeTokenizer(TokenizerData data)
    {
        ArgumentNullException.ThrowIfNull(data);

        _model = data.Model;
        _preTokenizer = data.PreTokenizer;
        _ignoreMerges = data.IgnoreMerges;
        _idToToken = data.Tokens;
        _scores = data.Scores.Length == data.Tokens.Length ? data.Scores : new float[data.Tokens.Length];
        _tokenTypes = BuildTokenTypes(data);
        _tokenToId = new Dictionary<string, int>(_idToToken.Length, StringComparer.Ordinal);
        for (var i = 0; i < _idToToken.Length; i++)
            _tokenToId.TryAdd(_idToToken[i], i);

        _mergeRanks = new Dictionary<(string, string), int>(data.Merges.Length);
        for (var i = 0; i < data.Merges.Length; i++)
        {
            // Split on the first space after position 0 so pieces that start with a space still parse.
            var merge = data.Merges[i];
            var split = merge.Length > 1 ? merge.IndexOf(' ', 1) : -1;
            if (split > 0)
                _mergeRanks.TryAdd((merge[..split], merge[(split + 1)..]), i);
        }

        BosTokenId = data.BosTokenId;
        EosTokenId = data.EosTokenId;
        AddBosToken = data.AddBosToken ?? data.Model == TokenizerModel.SentencePiece;
        AddEosToken = data.AddEosToken ?? false;
        AddSpacePrefix = data.AddSpacePrefix ?? data.Model == TokenizerModel.SentencePiece;

        _endOfGeneration = BuildEndOfGeneration(data);
        _specialTokens = BuildSpecialTokenList();
        _pieceCache = new byte[]?[_idToToken.Length];
    }

    internal static BpeTokenizer FromGguf(GgufMetadata metadata)
    {
        var modelName = metadata.GetOrDefault<string>("tokenizer.ggml.model", null);
        var preName = metadata.GetOrDefault<string>("tokenizer.ggml.pre", null);
        var model = modelName is "gpt2" ? TokenizerModel.BytePairEncoding : TokenizerModel.SentencePiece;
        var preTokenizer = PreTokenizer.FromGgufName(preName);

        return new BpeTokenizer(new TokenizerData
        {
            Model = model,
            PreTokenizer = preTokenizer,
            IgnoreMerges = model == TokenizerModel.BytePairEncoding && preTokenizer == PreTokenizerKind.Llama3,
            Tokens = GetArray<string>(metadata, "tokenizer.ggml.tokens"),
            Scores = GetArray<float>(metadata, "tokenizer.ggml.scores"),
            TokenTypes = GetArray<int>(metadata, "tokenizer.ggml.token_type"),
            Merges = GetArray<string>(metadata, "tokenizer.ggml.merges"),
            BosTokenId = GetInt(metadata, "tokenizer.ggml.bos_token_id", model == TokenizerModel.BytePairEncoding ? 11 : 1),
            EosTokenId = GetInt(metadata, "tokenizer.ggml.eos_token_id", model == TokenizerModel.BytePairEncoding ? 11 : 2),
            UnknownTokenId = GetInt(metadata, "tokenizer.ggml.unknown_token_id", -1),
            EndOfTurnTokenId = GetInt(metadata, "tokenizer.ggml.eot_token_id", -1),
            EndOfMessageTokenId = GetInt(metadata, "tokenizer.ggml.eom_token_id", -1),
            AddBosToken = GetBool(metadata, "tokenizer.ggml.add_bos_token")
                ?? (preTokenizer == PreTokenizerKind.Llama3 && model == TokenizerModel.BytePairEncoding ? true : null),
            AddEosToken = GetBool(metadata, "tokenizer.ggml.add_eos_token"),
            AddSpacePrefix = GetBool(metadata, "tokenizer.ggml.add_space_prefix"),
        });
    }

    /// <summary>
    /// Encodes text without adding BOS/EOS. Special-token text such as <c>&lt;|im_start|&gt;</c> is
    /// mapped to its single token id.
    /// </summary>
    public int[] Encode(string text) => Encode(text, addSpecialTokens: false, parseSpecialTokens: true);

    /// <summary>Encodes text.</summary>
    /// <param name="text">Text to encode.</param>
    /// <param name="addSpecialTokens">Add BOS/EOS as the model's metadata requests (<see cref="AddBosToken"/>).</param>
    /// <param name="parseSpecialTokens">
    /// Map the text of control tokens (for example <c>&lt;|im_start|&gt;</c> or <c>&lt;/s&gt;</c>) to their ids.
    /// When <c>false</c> such text is tokenized as ordinary characters.
    /// </param>
    public int[] Encode(string text, bool addSpecialTokens, bool parseSpecialTokens)
    {
        ArgumentNullException.ThrowIfNull(text);

        var output = new List<int>();
        var fragments = PartitionSpecialTokens(text, parseSpecialTokens);

        if (addSpecialTokens && AddBosToken && BosTokenId >= 0)
            output.Add(BosTokenId);

        if (_model == TokenizerModel.SentencePiece)
        {
            var prependSpace = AddSpacePrefix;
            foreach (var fragment in fragments)
            {
                if (fragment.TokenId >= 0)
                {
                    output.Add(fragment.TokenId);
                    prependSpace = AddSpacePrefix;
                    continue;
                }

                var piece = text.Substring(fragment.Offset, fragment.Length).Replace(' ', SentencePieceSpace);
                if (prependSpace)
                    piece = SentencePieceSpace + piece;
                EncodeSentencePiece(piece, output);
                prependSpace = false;
            }
        }
        else
        {
            foreach (var fragment in fragments)
            {
                if (fragment.TokenId >= 0)
                {
                    output.Add(fragment.TokenId);
                    continue;
                }

                foreach (var word in PreTokenizer.Split(text.Substring(fragment.Offset, fragment.Length), _preTokenizer))
                    EncodeBytePairWord(ByteLevelEncoding.Encode(word), output);
            }
        }

        if (addSpecialTokens && AddEosToken && EosTokenId >= 0)
            output.Add(EosTokenId);

        return output.ToArray();
    }

    /// <summary>
    /// Decodes a complete token sequence to text. Control tokens are rendered as their text. For
    /// SentencePiece vocabularies the space that <see cref="Encode(string, bool, bool)"/> inserts at the
    /// start of the text and after each special token (see <see cref="AddSpacePrefix"/>) is removed
    /// again, so <c>Decode(Encode(text)) == text</c>.
    /// </summary>
    public string Decode(IEnumerable<int> ids)
    {
        ArgumentNullException.ThrowIfNull(ids);

        var bytes = new List<byte>();
        var stripSpace = AddSpacePrefix && _model == TokenizerModel.SentencePiece;
        foreach (var id in ids)
        {
            var piece = GetPieceBytes(id);
            var isSpecial = (uint)id < (uint)_tokenTypes.Length && IsSpecialType(_tokenTypes[id]);
            var skip = stripSpace && !isSpecial && piece.Length > 0 && piece[0] == (byte)' ' ? 1 : 0;
            for (var i = skip; i < piece.Length; i++)
                bytes.Add(piece[i]);
            stripSpace = AddSpacePrefix && _model == TokenizerModel.SentencePiece && isSpecial;
        }

        return Encoding.UTF8.GetString(bytes.ToArray());
    }

    /// <summary>
    /// Decodes a single token to text. A token holding only part of a multi-byte UTF-8 character
    /// cannot be decoded on its own; use <see cref="CreateStreamingDecoder"/> for incremental output.
    /// </summary>
    public string Decode(int id) => Encoding.UTF8.GetString(GetPieceBytes(id));

    /// <summary>Creates a decoder that turns a stream of generated tokens into well-formed text.</summary>
    public TokenStreamDecoder CreateStreamingDecoder() => new(this);

    /// <summary>The raw bytes a token stands for (its UTF-8 text, or a single byte for byte tokens).</summary>
    public ReadOnlySpan<byte> GetTokenBytes(int id) => GetPieceBytes(id);

    /// <summary>Whether generation should stop after this token (EOS, end-of-turn and similar tokens).</summary>
    public bool IsEndOfGeneration(int id) => _endOfGeneration.Contains(id);

    /// <summary>Whether the token is a control token (BOS, EOS, chat markers) rather than text.</summary>
    public bool IsControlToken(int id) =>
        (uint)id < (uint)_tokenTypes.Length && _tokenTypes[id] is TokenType.Control or TokenType.Unknown;

    public bool TryGetTokenId(string token, out int id) =>
        _tokenToId.TryGetValue(token, out id);

    private byte[] GetPieceBytes(int id)
    {
        if ((uint)id >= (uint)_idToToken.Length)
            return [];

        return _pieceCache[id] ??= ComputePieceBytes(id);
    }

    private byte[] ComputePieceBytes(int id)
    {
        var text = _idToToken[id];
        switch (_tokenTypes[id])
        {
            case TokenType.Control:
            case TokenType.Unknown:
            case TokenType.UserDefined:
                return Encoding.UTF8.GetBytes(text);
            case TokenType.Byte:
                return TryParseByteToken(text, out var b) ? [b] : Encoding.UTF8.GetBytes(text);
            case TokenType.Normal:
                if (_model == TokenizerModel.SentencePiece)
                    return Encoding.UTF8.GetBytes(text.Replace(SentencePieceSpace, ' '));
                var bytes = new List<byte>(text.Length);
                ByteLevelEncoding.DecodeTo(text, bytes);
                return bytes.ToArray();
            default:
                return [];
        }
    }

    private List<Fragment> PartitionSpecialTokens(string text, bool parseSpecial)
    {
        var fragments = new List<Fragment>();
        if (text.Length == 0)
            return fragments;

        fragments.Add(new Fragment(-1, 0, text.Length));

        foreach (var specialId in _specialTokens)
        {
            if (!parseSpecial && _tokenTypes[specialId] != TokenType.UserDefined)
                continue;

            var special = _idToToken[specialId];
            List<Fragment>? updated = null;

            for (var f = 0; f < fragments.Count; f++)
            {
                var fragment = fragments[f];
                if (fragment.TokenId >= 0)
                {
                    updated?.Add(fragment);
                    continue;
                }

                var offset = fragment.Offset;
                var end = fragment.Offset + fragment.Length;
                var match = text.IndexOf(special, offset, end - offset, StringComparison.Ordinal);
                if (match < 0)
                {
                    updated?.Add(fragment);
                    continue;
                }

                updated ??= new List<Fragment>(fragments.Take(f));
                while (match >= 0)
                {
                    if (match > offset)
                        updated.Add(new Fragment(-1, offset, match - offset));
                    updated.Add(new Fragment(specialId, match, special.Length));
                    offset = match + special.Length;
                    match = offset < end ? text.IndexOf(special, offset, end - offset, StringComparison.Ordinal) : -1;
                }

                if (offset < end)
                    updated.Add(new Fragment(-1, offset, end - offset));
            }

            if (updated is not null)
                fragments = updated;
        }

        return fragments;
    }

    // Port of llm_tokenizer_bpe_session: merge adjacent symbols by lowest merge rank (leftmost first).
    private void EncodeBytePairWord(string word, List<int> output)
    {
        if (word.Length == 0)
            return;

        if (_ignoreMerges && _tokenToId.TryGetValue(word, out var whole))
        {
            output.Add(whole);
            return;
        }

        var symbols = new SymbolList(word);
        var queue = new PriorityQueue<Bigram, (int Rank, int Left)>();

        void TryAddBigram(int left, int right)
        {
            if (left < 0 || right < 0)
                return;
            if (_mergeRanks.TryGetValue((symbols.Text(left), symbols.Text(right)), out var rank))
                queue.Enqueue(new Bigram(left, right, symbols.Length[left] + symbols.Length[right]), (rank, left));
        }

        for (var i = 1; i < symbols.Count; i++)
            TryAddBigram(i - 1, i);

        while (queue.TryDequeue(out var bigram, out _))
        {
            if (!symbols.TryMerge(bigram))
                continue;
            TryAddBigram(symbols.Prev[bigram.Left], bigram.Left);
            TryAddBigram(bigram.Left, symbols.Next[bigram.Left]);
        }

        for (var i = 0; i >= 0; i = symbols.Next[i])
        {
            var piece = symbols.Text(i);
            if (_tokenToId.TryGetValue(piece, out var id))
            {
                output.Add(id);
                continue;
            }

            // Unknown merge result: fall back to single-character tokens, as llama.cpp does.
            foreach (var c in piece)
            {
                if (c < 0x80 && _tokenToId.TryGetValue(c.ToString(), out var charId))
                    output.Add(charId);
            }
        }
    }

    // Port of llm_tokenizer_spm_session: merge adjacent symbols whose concatenation is in the
    // vocabulary, highest score first; unmatched characters fall back to <0xNN> byte tokens.
    private void EncodeSentencePiece(string text, List<int> output)
    {
        if (text.Length == 0)
            return;

        var symbols = new SymbolList(text);
        var queue = new PriorityQueue<Bigram, (float NegScore, int Left)>();

        void TryAddBigram(int left, int right)
        {
            if (left < 0 || right < 0)
                return;
            var merged = text.Substring(symbols.Start[left], symbols.Length[left] + symbols.Length[right]);
            if (_tokenToId.TryGetValue(merged, out var id))
                queue.Enqueue(new Bigram(left, right, merged.Length), (-_scores[id], left));
        }

        for (var i = 1; i < symbols.Count; i++)
            TryAddBigram(i - 1, i);

        while (queue.TryDequeue(out var bigram, out _))
        {
            if (!symbols.TryMerge(bigram))
                continue;
            TryAddBigram(symbols.Prev[bigram.Left], bigram.Left);
            TryAddBigram(bigram.Left, symbols.Next[bigram.Left]);
        }

        for (var i = 0; i >= 0; i = symbols.Next[i])
        {
            var piece = symbols.Text(i);
            if (_tokenToId.TryGetValue(piece, out var id))
            {
                output.Add(id);
                continue;
            }

            foreach (var b in Encoding.UTF8.GetBytes(piece))
                output.Add(ByteToToken(b));
        }
    }

    private int ByteToToken(byte b)
    {
        if (_tokenToId.TryGetValue($"<0x{b:X2}>", out var id))
            return id;
        if (b < 0x80 && _tokenToId.TryGetValue(((char)b).ToString(), out id))
            return id;
        return UnknownTokenId();
    }

    private int UnknownTokenId()
    {
        for (var i = 0; i < _tokenTypes.Length; i++)
        {
            if (_tokenTypes[i] == TokenType.Unknown)
                return i;
        }

        return _tokenToId.TryGetValue("<unk>", out var id) ? id : 0;
    }

    private static TokenType[] BuildTokenTypes(TokenizerData data)
    {
        var types = new TokenType[data.Tokens.Length];
        for (var i = 0; i < types.Length; i++)
        {
            if (data.TokenTypes.Length == types.Length)
            {
                types[i] = (TokenType)data.TokenTypes[i];
            }
            else
            {
                // No type information: treat SentencePiece byte pieces as bytes, everything else as text.
                types[i] = data.Model == TokenizerModel.SentencePiece && TryParseByteToken(data.Tokens[i], out _)
                    ? TokenType.Byte
                    : TokenType.Normal;
            }
        }

        if (data.UnknownTokenId >= 0 && data.UnknownTokenId < types.Length && data.TokenTypes.Length != types.Length)
            types[data.UnknownTokenId] = TokenType.Unknown;

        return types;
    }

    private HashSet<int> BuildEndOfGeneration(TokenizerData data)
    {
        var set = new HashSet<int>();
        for (var i = 0; i < _idToToken.Length; i++)
        {
            if (!EndOfGenerationTexts.Contains(_idToToken[i]))
                continue;

            set.Add(i);
            // llama.cpp promotes end-of-generation markers to control tokens.
            if (_tokenTypes[i] is not TokenType.Control)
                _tokenTypes[i] = TokenType.Control;
        }

        foreach (var id in new[] { data.EosTokenId, data.EndOfTurnTokenId, data.EndOfMessageTokenId })
        {
            if (id >= 0 && id < _idToToken.Length)
                set.Add(id);
        }

        return set;
    }

    private int[] BuildSpecialTokenList()
    {
        var specials = new List<int>();
        for (var i = 0; i < _tokenTypes.Length; i++)
        {
            if (IsSpecialType(_tokenTypes[i]) && _idToToken[i].Length > 0)
            {
                specials.Add(i);
            }
        }

        // Longest first, so that e.g. "<|im_start|>" wins over any shorter special token it contains.
        return specials
            .OrderByDescending(id => Encoding.UTF8.GetByteCount(_idToToken[id]))
            .ThenBy(id => id)
            .ToArray();
    }

    private static bool IsSpecialType(TokenType type) =>
        type is TokenType.Control or TokenType.UserDefined or TokenType.Unknown;

    private static bool TryParseByteToken(string token, out byte value)
    {
        value = 0;
        return token.Length == 6 && token.StartsWith("<0x", StringComparison.Ordinal) && token[5] == '>'
            && byte.TryParse(token.AsSpan(3, 2), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out value);
    }

    private static T[] GetArray<T>(GgufMetadata metadata, string key) where T : notnull
    {
        if (metadata.TryGetValue(key, out var val) && val is not null && val.Value is object[] arr)
        {
            var result = new T[arr.Length];
            for (var i = 0; i < arr.Length; i++)
                result[i] = (T)Convert.ChangeType(arr[i], typeof(T), CultureInfo.InvariantCulture);
            return result;
        }
        return [];
    }

    private static int GetInt(GgufMetadata metadata, string key, int defaultValue)
    {
        if (metadata.TryGetValue(key, out var val) && val is not null)
            return Convert.ToInt32(val.Value, CultureInfo.InvariantCulture);
        return defaultValue;
    }

    private static bool? GetBool(GgufMetadata metadata, string key)
    {
        if (metadata.TryGetValue(key, out var val) && val is not null)
            return Convert.ToBoolean(val.Value, CultureInfo.InvariantCulture);
        return null;
    }

    private readonly record struct Fragment(int TokenId, int Offset, int Length);

    private readonly record struct Bigram(int Left, int Right, int Size);

    /// <summary>Doubly-linked list of symbols over a string; each symbol starts as one code point.</summary>
    private sealed class SymbolList
    {
        private readonly string _text;
        public readonly int[] Start;
        public readonly int[] Length;
        public readonly int[] Prev;
        public readonly int[] Next;
        public int Count { get; }

        public SymbolList(string text)
        {
            _text = text;
            Start = new int[text.Length];
            Length = new int[text.Length];
            Prev = new int[text.Length];
            Next = new int[text.Length];

            var count = 0;
            for (var i = 0; i < text.Length; i++)
            {
                var len = char.IsHighSurrogate(text[i]) && i + 1 < text.Length && char.IsLowSurrogate(text[i + 1]) ? 2 : 1;
                Start[count] = i;
                Length[count] = len;
                Prev[count] = count - 1;
                Next[count] = count + 1;
                count++;
                i += len - 1;
            }

            Next[count - 1] = -1;
            Count = count;
        }

        public string Text(int index) => _text.Substring(Start[index], Length[index]);

        public bool TryMerge(Bigram bigram)
        {
            var left = bigram.Left;
            var right = bigram.Right;

            // Skip stale bigrams whose symbols have since been merged with something else.
            if (Length[left] == 0 || Length[right] == 0 || Length[left] + Length[right] != bigram.Size)
                return false;

            Length[left] += Length[right];
            Length[right] = 0;
            Next[left] = Next[right];
            if (Next[right] >= 0)
                Prev[Next[right]] = left;
            return true;
        }
    }
}
