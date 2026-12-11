using System.Text;

namespace Llmdot.Tokenization;

/// <summary>
/// Incrementally decodes generated tokens to text. Tokens may end in the middle of a multi-byte
/// UTF-8 character (byte-level BPE and SentencePiece byte-fallback tokens both do this); the
/// incomplete bytes are held back until the character is complete, so no replacement characters or
/// broken surrogates are emitted. If generation stops in the middle of a character, those trailing
/// bytes are never emitted.
/// </summary>
public sealed class TokenStreamDecoder
{
    private readonly BpeTokenizer _tokenizer;
    private readonly Decoder _decoder = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false).GetDecoder();
    private char[] _chars = new char[64];

    internal TokenStreamDecoder(BpeTokenizer tokenizer) => _tokenizer = tokenizer;

    /// <summary>Adds a token and returns the text completed by it (possibly empty).</summary>
    public string Append(int tokenId)
    {
        var bytes = _tokenizer.GetTokenBytes(tokenId);
        var needed = _decoder.GetCharCount(bytes, flush: false);
        if (needed > _chars.Length)
            _chars = new char[Math.Max(needed, _chars.Length * 2)];
        var written = _decoder.GetChars(bytes, _chars, flush: false);
        return written == 0 ? string.Empty : new string(_chars, 0, written);
    }

    /// <summary>Discards any buffered partial character so the decoder can start a new sequence.</summary>
    public void Reset() => _decoder.Reset();
}
