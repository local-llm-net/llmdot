using Llmdot.Tokenization;
using Xunit;

namespace Llmdot.Core.Tests.Tokenization;

/// <summary>Word splitting must reproduce llama.cpp's pre-tokenizer regexes exactly.</summary>
public class PreTokenizerTests
{
    [Theory]
    [InlineData("Hello world", new[] { "Hello", " world" })]
    [InlineData("abc 123", new[] { "abc", " ", "1", "2", "3" })]
    [InlineData("I'm don't THEY'RE", new[] { "I", "'m", " don", "'t", " THEY", "'RE" })]
    [InlineData("a   b", new[] { "a", "  ", " b" })]
    [InlineData("a\n\nb", new[] { "a", "\n\n", "b" })]
    [InlineData("x  \n  y", new[] { "x", "  \n", " ", " y" })]
    [InlineData("end.\n", new[] { "end", ".\n" })]
    [InlineData("hi 😀! ok", new[] { "hi", " 😀!", " ok" })]
    [InlineData("你好，世界", new[] { "你好", "，世界" })]
    [InlineData("\tindent", new[] { "\tindent" })]
    [InlineData("trailing ", new[] { "trailing", " " })]
    public void Qwen2_SplitsLikeLlamaCpp(string text, string[] expected)
    {
        Assert.Equal(expected, PreTokenizer.Split(text, PreTokenizerKind.Qwen2));
    }

    [Fact]
    public void Llama3_GroupsDigitsInThrees()
    {
        Assert.Equal(new[] { "123", "456", "7", " apples" }, PreTokenizer.Split("1234567 apples", PreTokenizerKind.Llama3));
    }

    [Theory]
    [InlineData("Hello  world", new[] { "Hello", " ", " world" })]
    [InlineData("it's 2024!", new[] { "it", "'s", " 2024", "!" })]
    [InlineData("x\n\ny", new[] { "x", "\n", "\n", "y" })]
    public void Gpt2_SplitsLikeLlamaCpp(string text, string[] expected)
    {
        Assert.Equal(expected, PreTokenizer.Split(text, PreTokenizerKind.Gpt2));
    }

    [Fact]
    public void SmolLm_SplitsEveryDigit()
    {
        Assert.Equal(new[] { "a", " ", "1", "2", " b" }, PreTokenizer.Split("a 12 b", PreTokenizerKind.SmolLm));
    }

    [Theory]
    [InlineData("qwen2", "Qwen2")]
    [InlineData("llama-bpe", "Llama3")]
    [InlineData("smollm", "SmolLm")]
    [InlineData("gpt-2", "Gpt2")]
    [InlineData(null, "Gpt2")]
    public void FromGgufName_MapsKnownPreTokenizers(string? name, string expected)
    {
        Assert.Equal(expected, PreTokenizer.FromGgufName(name).ToString());
    }
}
