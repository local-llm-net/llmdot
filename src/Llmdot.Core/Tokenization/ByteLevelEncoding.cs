using System.Text;

namespace Llmdot.Tokenization;

/// <summary>
/// GPT-2 style byte-level encoding: every byte value maps to a printable Unicode character so that
/// arbitrary UTF-8 can be represented with a vocabulary of visible strings (a space becomes <c>Ġ</c>,
/// a newline becomes <c>Ċ</c>).
/// </summary>
internal static class ByteLevelEncoding
{
    private static readonly char[] ByteToChar = BuildByteToChar();
    private static readonly int[] CharToByte = BuildCharToByte(ByteToChar);

    /// <summary>Maps the UTF-8 bytes of <paramref name="text"/> to their byte-level characters.</summary>
    public static string Encode(string text)
    {
        var bytes = Encoding.UTF8.GetBytes(text);
        var chars = new char[bytes.Length];
        for (var i = 0; i < bytes.Length; i++)
            chars[i] = ByteToChar[bytes[i]];
        return new string(chars);
    }

    /// <summary>The byte-level character representing <paramref name="b"/>.</summary>
    public static char ToChar(byte b) => ByteToChar[b];

    /// <summary>
    /// Appends the bytes encoded by a byte-level token string. Characters outside the byte-level
    /// alphabet are appended as their own UTF-8 encoding.
    /// </summary>
    public static void DecodeTo(string token, List<byte> destination)
    {
        for (var i = 0; i < token.Length; i++)
        {
            var c = token[i];
            if (c < CharToByte.Length && CharToByte[c] >= 0)
            {
                destination.Add((byte)CharToByte[c]);
                continue;
            }

            var length = char.IsHighSurrogate(c) && i + 1 < token.Length && char.IsLowSurrogate(token[i + 1]) ? 2 : 1;
            destination.AddRange(Encoding.UTF8.GetBytes(token.Substring(i, length)));
            i += length - 1;
        }
    }

    private static char[] BuildByteToChar()
    {
        var map = new char[256];
        var assigned = new bool[256];
        for (var b = '!'; b <= '~'; b++) { map[b] = b; assigned[b] = true; }
        for (var b = '¡'; b <= '¬'; b++) { map[b] = b; assigned[b] = true; }
        for (var b = '®'; b <= 'ÿ'; b++) { map[b] = b; assigned[b] = true; }

        var n = 0;
        for (var b = 0; b < 256; b++)
        {
            if (assigned[b]) continue;
            map[b] = (char)(256 + n);
            n++;
        }

        return map;
    }

    private static int[] BuildCharToByte(char[] byteToChar)
    {
        var max = byteToChar.Max();
        var map = new int[max + 1];
        Array.Fill(map, -1);
        for (var b = 0; b < byteToChar.Length; b++)
            map[byteToChar[b]] = b;
        return map;
    }
}
