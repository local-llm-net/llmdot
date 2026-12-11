using System.Text;

namespace Llmdot.Tokenization;

/// <summary>
/// Incrementally decodes generated tokens to text. Tokens may end in the middle of a multi-byte
/// UTF-8 character (byte-level BPE and SentencePiece byte-fallback tokens both do this); the
/// incomplete bytes are held back until the character is complete, so no replacement characters or
/// broken surrogates are emitted.
/// </summary>
public sealed class TokenStreamDecoder
{
    private readonly BpeTokenizer _tokenizer;
    private readonly Decoder _decoder = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false).GetDecoder();
    private char[] _chars = new char[64];

    internal TokenStreamDecoder(BpeTokenizer tokenizer) => _tokenizer = tokenizer;

    /// <summary>Adds a token and returns the text completed by it (possibly empty).</summary>
    public string Append(int tokenId) => Convert(_tokenizer.GetTokenBytes(tokenId), flush: false);

    /// <summary>Returns any text still buffered, decoding incomplete trailing bytes as U+FFFD.</summary>
    public string Flush() => Convert([], flush: true);

    private string Convert(ReadOnlySpan<byte> bytes, bool flush)
    {
        var needed = _decoder.GetCharCount(bytes, flush);
        if (needed > _chars.Length)
            _chars = new char[Math.Max(needed, _chars.Length * 2)];
        var written = _decoder.GetChars(bytes, _chars, flush);
        return written == 0 ? string.Empty : new string(_chars, 0, written);
    }
}
