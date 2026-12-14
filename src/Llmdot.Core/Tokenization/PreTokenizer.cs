using System.Globalization;

namespace Llmdot.Tokenization;

/// <summary>Regex-equivalent word splitting applied before byte-level BPE.</summary>
internal enum PreTokenizerKind
{
    /// <summary><c>'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+</c></summary>
    Gpt2,

    /// <summary>Llama 3 pattern; digits are grouped in runs of up to three.</summary>
    Llama3,

    /// <summary>Same as <see cref="Llama3"/> but every digit is its own word (Qwen2, StableLM2).</summary>
    Qwen2,

    /// <summary>Digits split individually, then <see cref="Gpt2"/> (SmolLM).</summary>
    SmolLm,
}

/// <summary>
/// Splits text into words the way llama.cpp's hand-written pre-tokenizer regexes do
/// (<c>unicode_regex_split_custom_*</c>). The splitting runs on Unicode code points, so characters
/// outside the Basic Multilingual Plane are classified correctly.
/// </summary>
internal static class PreTokenizer
{
    private const int OutOfRange = -1;

    internal static PreTokenizerKind FromGgufName(string? name) => name switch
    {
        "qwen2" or "deepseek-r1-qwen" or "stablelm2" or "megrez" or "kormo" => PreTokenizerKind.Qwen2,
        "llama3" or "llama-v3" or "llama-bpe" or "falcon3" or "falcon-h1" or "lfm2" or "dbrx" or "smaug-bpe" => PreTokenizerKind.Llama3,
        "smollm" or "codeshell" or "exaone" or "minerva-7b" => PreTokenizerKind.SmolLm,
        _ => PreTokenizerKind.Gpt2,
    };

    public static List<string> Split(string text, PreTokenizerKind kind)
    {
        var words = new List<string>();
        if (text.Length == 0)
            return words;

        var (cps, charOffsets) = ToCodepoints(text);
        var spans = new List<(int Start, int End)>();

        switch (kind)
        {
            case PreTokenizerKind.Qwen2:
                SplitLlama3(cps, 0, cps.Length, maxDigits: 1, spans);
                break;
            case PreTokenizerKind.Llama3:
                SplitLlama3(cps, 0, cps.Length, maxDigits: 3, spans);
                break;
            case PreTokenizerKind.SmolLm:
                foreach (var (start, end) in SplitDigits(cps))
                    SplitGpt2(cps, start, end, spans);
                break;
            default:
                SplitGpt2(cps, 0, cps.Length, spans);
                break;
        }

        foreach (var (start, end) in spans)
            words.Add(text.Substring(charOffsets[start], charOffsets[end] - charOffsets[start]));
        return words;
    }

    private static (int[] Codepoints, int[] CharOffsets) ToCodepoints(string text)
    {
        var cps = new List<int>(text.Length);
        var offsets = new List<int>(text.Length + 1);
        for (var i = 0; i < text.Length; i++)
        {
            offsets.Add(i);
            if (char.IsHighSurrogate(text[i]) && i + 1 < text.Length && char.IsLowSurrogate(text[i + 1]))
            {
                cps.Add(char.ConvertToUtf32(text[i], text[i + 1]));
                i++;
            }
            else
            {
                cps.Add(text[i]);
            }
        }

        offsets.Add(text.Length);
        return (cps.ToArray(), offsets.ToArray());
    }

    private static List<(int Start, int End)> SplitDigits(int[] cps)
    {
        var spans = new List<(int, int)>();
        var start = 0;
        for (var i = 0; i < cps.Length; i++)
        {
            if (!Classify(cps[i]).IsNumber) continue;
            if (i > start) spans.Add((start, i));
            spans.Add((i, i + 1));
            start = i + 1;
        }

        if (start < cps.Length) spans.Add((start, cps.Length));
        return spans;
    }

    // Port of unicode_regex_split_custom_gpt2.
    private static void SplitGpt2(int[] cps, int begin, int end, List<(int, int)> spans)
    {
        int Cpt(int p) => p >= begin && p < end ? cps[p] : OutOfRange;
        Flags At(int p) => p >= begin && p < end ? Classify(cps[p]) : default;

        var prevEnd = begin;
        void Add(int e)
        {
            if (e > prevEnd) spans.Add((prevEnd, e));
            prevEnd = e;
        }

        var pos = begin;
        while (pos < end)
        {
            var cpt = cps[pos];
            var flags = At(pos);

            if (cpt == '\'' && pos + 1 < end)
            {
                var next = cps[pos + 1];
                if (next is 's' or 't' or 'm' or 'd')
                {
                    pos += 2; Add(pos); continue;
                }

                if (pos + 2 < end)
                {
                    var nextNext = cps[pos + 2];
                    if ((next == 'r' && nextNext == 'e') || (next == 'v' && nextNext == 'e') || (next == 'l' && nextNext == 'l'))
                    {
                        pos += 3; Add(pos); continue;
                    }
                }
            }

            var flags2 = cpt == ' ' ? At(pos + 1) : flags;
            if (flags2.IsLetter)
            {
                if (cpt == ' ') pos++;
                while (flags2.IsLetter) flags2 = At(++pos);
                Add(pos);
                continue;
            }

            if (flags2.IsNumber)
            {
                if (cpt == ' ') pos++;
                while (flags2.IsNumber) flags2 = At(++pos);
                Add(pos);
                continue;
            }

            if (flags2.IsOther)
            {
                if (cpt == ' ') pos++;
                while (flags2.IsOther) flags2 = At(++pos);
                Add(pos);
                continue;
            }

            var whitespaceCount = 0;
            while (At(pos + whitespaceCount).IsWhitespace) whitespaceCount++;

            if (whitespaceCount > 1 && Cpt(pos + whitespaceCount) != OutOfRange)
            {
                pos += whitespaceCount - 1; Add(pos); continue;
            }

            if (whitespaceCount > 0)
            {
                pos += whitespaceCount; Add(pos); continue;
            }

            Add(++pos);
        }
    }

    // Port of unicode_regex_split_custom_llama3 / _qwen2:
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,maxDigits}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    private static void SplitLlama3(int[] cps, int begin, int end, int maxDigits, List<(int, int)> spans)
    {
        int Cpt(int p) => p >= begin && p < end ? cps[p] : OutOfRange;
        Flags At(int p) => p >= begin && p < end ? Classify(cps[p]) : default;

        var prevEnd = begin;
        void Add(int e)
        {
            if (e > prevEnd) spans.Add((prevEnd, e));
            prevEnd = e;
        }

        var pos = begin;
        while (pos < end)
        {
            var cpt = cps[pos];
            var flags = At(pos);

            if (cpt == '\'' && pos + 1 < end)
            {
                var next = ToLower(cps[pos + 1]);
                if (next is 's' or 't' or 'm' or 'd')
                {
                    pos += 2; Add(pos); continue;
                }

                if (pos + 2 < end)
                {
                    var nextNext = ToLower(cps[pos + 2]);
                    if ((next == 'r' && nextNext == 'e') || (next == 'v' && nextNext == 'e') || (next == 'l' && nextNext == 'l'))
                    {
                        pos += 3; Add(pos); continue;
                    }
                }
            }

            if (!(cpt == '\r' || cpt == '\n' || flags.IsNumber) && (flags.IsLetter || At(pos + 1).IsLetter))
            {
                pos++;
                while (At(pos).IsLetter) pos++;
                Add(pos);
                continue;
            }

            if (flags.IsNumber)
            {
                var runStart = pos;
                while (At(pos).IsNumber)
                {
                    if (++pos - runStart >= maxDigits)
                    {
                        Add(pos);
                        runStart = pos;
                    }
                }

                Add(pos);
                continue;
            }

            var flags2 = cpt == ' ' ? At(pos + 1) : flags;
            if (!(flags2.IsWhitespace || flags2.IsLetter || flags2.IsNumber) && flags.IsDefined)
            {
                if (cpt == ' ') pos++;
                while (flags2.IsOther) flags2 = At(++pos);
                var c = Cpt(pos);
                while (c is '\r' or '\n') c = Cpt(++pos);
                Add(pos);
                continue;
            }

            var whitespaceCount = 0;
            var lastNewlineEnd = 0;
            while (At(pos + whitespaceCount).IsWhitespace)
            {
                var c = Cpt(pos + whitespaceCount);
                if (c is '\r' or '\n') lastNewlineEnd = pos + whitespaceCount + 1;
                whitespaceCount++;
            }

            if (lastNewlineEnd > 0)
            {
                pos = lastNewlineEnd; Add(pos); continue;
            }

            if (whitespaceCount > 1 && Cpt(pos + whitespaceCount) != OutOfRange)
            {
                pos += whitespaceCount - 1; Add(pos); continue;
            }

            if (whitespaceCount > 0)
            {
                pos += whitespaceCount; Add(pos); continue;
            }

            Add(++pos);
        }
    }

    private static int ToLower(int cp) =>
        cp is >= 0 and <= 0xFFFF && !char.IsSurrogate((char)cp) ? char.ToLowerInvariant((char)cp) : cp;

    private static Flags Classify(int cp)
    {
        UnicodeCategory category;
        if (cp is >= 0xD800 and <= 0xDFFF)
            category = UnicodeCategory.Surrogate;
        else
            category = CharUnicodeInfo.GetUnicodeCategory(cp);

        var isLetter = category is UnicodeCategory.UppercaseLetter or UnicodeCategory.LowercaseLetter
            or UnicodeCategory.TitlecaseLetter or UnicodeCategory.ModifierLetter or UnicodeCategory.OtherLetter;
        var isNumber = category is UnicodeCategory.DecimalDigitNumber or UnicodeCategory.LetterNumber
            or UnicodeCategory.OtherNumber;
        var isWhitespace = cp <= 0xFFFF && char.IsWhiteSpace((char)cp);
        return new Flags(isLetter, isNumber, isWhitespace, IsDefined: true);
    }

    /// <summary>Code point classes; <c>default</c> represents a position outside the current span.</summary>
    private readonly record struct Flags(bool IsLetter, bool IsNumber, bool IsWhitespace, bool IsDefined)
    {
        /// <summary><c>[^\s\p{L}\p{N}]</c> for an in-range position.</summary>
        public bool IsOther => IsDefined && !IsLetter && !IsNumber && !IsWhitespace;
    }
}
