using System.Globalization;
using Llmdot.Cli.Commands;
using Xunit;

namespace Llmdot.Cli.Tests;

public sealed class CommandOptionsTests
{
    [Fact]
    public void TryParse_ValidOptions_ParsesAllValues()
    {
        var ok = CommandOptions.TryParse(
            ["--max-tokens", "128", "--temperature", "0.5", "--top-k", "20", "--top-p", "0.9", "--repeat-penalty", "1.2", "--seed", "42"],
            out var options,
            out var error);

        Assert.True(ok);
        Assert.Null(error);
        Assert.Equal(128, options.MaxTokens);
        Assert.Equal(0.5f, options.Temperature);
        Assert.Equal(20, options.TopK);
        Assert.Equal(0.9f, options.TopP);
        Assert.Equal(1.2f, options.RepeatPenalty);
        Assert.Equal(42, options.Seed);
    }

    [Fact]
    public void TryParse_UsesInvariantCultureForIntegers()
    {
        var original = CultureInfo.CurrentCulture;
        try
        {
            CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("fr-FR");
            var ok = CommandOptions.TryParse(["--max-tokens", "64", "--temperature", "0.7"], out var options, out var error);
            Assert.True(ok);
            Assert.Null(error);
            Assert.Equal(64, options.MaxTokens);
            Assert.Equal(0.7f, options.Temperature);
        }
        finally
        {
            CultureInfo.CurrentCulture = original;
        }
    }

    [Fact]
    public void TryParse_UnknownOption_ReturnsError()
    {
        var ok = CommandOptions.TryParse(["--max_tokens", "10"], out _, out var error);
        Assert.False(ok);
        Assert.NotNull(error);
        Assert.Contains("--max_tokens", error, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("--max-tokens")]
    [InlineData("--temperature")]
    [InlineData("--top-k")]
    [InlineData("--top-p")]
    [InlineData("--repeat-penalty")]
    [InlineData("--seed")]
    public void TryParse_MissingValue_ReturnsErrorNamingOption(string option)
    {
        var ok = CommandOptions.TryParse([option], out _, out var error);
        Assert.False(ok);
        Assert.NotNull(error);
        Assert.Contains(option, error, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("--max-tokens", "ten")]
    [InlineData("--top-k", "1.5")]
    [InlineData("--seed", "abc")]
    [InlineData("--temperature", "hot")]
    [InlineData("--top-p", "nan_text")]
    [InlineData("--repeat-penalty", "none")]
    public void TryParse_InvalidNumber_ReturnsErrorNamingOption(string option, string badValue)
    {
        var ok = CommandOptions.TryParse([option, badValue], out _, out var error);
        Assert.False(ok);
        Assert.NotNull(error);
        Assert.Contains(option, error, StringComparison.Ordinal);
        Assert.Contains(badValue, error, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(new[] { "info" }, "Usage: llmdot info")]
    [InlineData(new[] { "chat" }, "Usage: llmdot chat")]
    [InlineData(new[] { "complete" }, "Usage: llmdot complete")]
    [InlineData(new[] { "complete", "model.gguf" }, "Usage: llmdot complete")]
    public async Task CliRunner_MissingArguments_PrintsUsageAndExitsOne(string[] args, string expectedUsage)
    {
        var originalErr = Console.Error;
        using var errWriter = new StringWriter();
        Console.SetError(errWriter);
        try
        {
            var code = await CliRunner.RunAsync(args, CancellationToken.None);
            Assert.Equal(1, code);
            Assert.Contains(expectedUsage, errWriter.ToString(), StringComparison.Ordinal);
        }
        finally
        {
            Console.SetError(originalErr);
        }
    }

    [Fact]
    public async Task CliRunner_CompletePromptStartingWithDashes_ReturnsHintAndExitsOne()
    {
        var originalErr = Console.Error;
        using var errWriter = new StringWriter();
        Console.SetError(errWriter);
        try
        {
            var code = await CliRunner.RunAsync(["complete", "model.gguf", "--max-tokens", "5"], CancellationToken.None);
            Assert.Equal(1, code);
            var err = errWriter.ToString();
            Assert.Contains("--max-tokens", err, StringComparison.Ordinal);
            Assert.Contains("after the prompt", err, StringComparison.Ordinal);
        }
        finally
        {
            Console.SetError(originalErr);
        }
    }

    [Fact]
    public async Task CliRunner_Help_ExitsZero()
    {
        var originalOut = Console.Out;
        using var outWriter = new StringWriter();
        Console.SetOut(outWriter);
        try
        {
            var code = await CliRunner.RunAsync(["--help"], CancellationToken.None);
            Assert.Equal(0, code);
            Assert.Contains("Usage: llmdot <command> [options]", outWriter.ToString(), StringComparison.Ordinal);
        }
        finally
        {
            Console.SetOut(originalOut);
        }
    }
}
