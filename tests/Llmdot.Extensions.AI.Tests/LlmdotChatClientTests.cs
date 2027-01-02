using System.Diagnostics;
using Llmdot.Extensions.AI;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.AI;
using Xunit;

namespace Llmdot.Extensions.AI.Tests;

public class LlmdotOptionsTests
{
    [Fact]
    public void Defaults_AreSet()
    {
        var options = new LlmdotOptions();

        Assert.Equal(string.Empty, options.ModelPath);
        Assert.Equal(4096, options.ContextLength);
        Assert.Equal(256, options.MaxTokens);
        Assert.Equal(0.8f, options.Temperature);
        Assert.Equal(40, options.TopK);
        Assert.Equal(0.95f, options.TopP);
        Assert.Equal(1.1f, options.RepeatPenalty);
    }

    [Fact]
    public void Properties_CanBeSet()
    {
        var options = new LlmdotOptions
        {
            ModelPath = "/path/to/model.gguf",
            ContextLength = 8192,
            MaxTokens = 512,
            Temperature = 0.5f,
            TopK = 80,
            TopP = 0.9f,
            RepeatPenalty = 1.2f,
        };

        Assert.Equal("/path/to/model.gguf", options.ModelPath);
        Assert.Equal(8192, options.ContextLength);
        Assert.Equal(512, options.MaxTokens);
        Assert.Equal(0.5f, options.Temperature);
        Assert.Equal(80, options.TopK);
        Assert.Equal(0.9f, options.TopP);
        Assert.Equal(1.2f, options.RepeatPenalty);
    }
}

public class LlmdotServiceCollectionExtensionsTests
{
    [Fact]
    public void AddLlmdot_WithPath_RegistersLlmdotChatClientAndIChatClient()
    {
        var services = new ServiceCollection();
        services.AddLlmdot("/path/to/model.gguf");

        Assert.Contains(services, sd => sd.ServiceType == typeof(LlmdotChatClient));
        Assert.Contains(services, sd => sd.ServiceType == typeof(IChatClient));
    }

    [Fact]
    public void AddLlmdot_WithAction_RegistersLlmdotChatClientAndIChatClient()
    {
        var services = new ServiceCollection();
        services.AddLlmdot(options => options.ModelPath = "/path/to/model.gguf");

        Assert.Contains(services, sd => sd.ServiceType == typeof(LlmdotChatClient));
        Assert.Contains(services, sd => sd.ServiceType == typeof(IChatClient));
    }
}

public class LlmdotChatClientTests
{
    [Fact]
    public void Constructor_WithEmptyModelPath_Throws()
    {
        var options = new LlmdotOptions();
        var ioptions = Microsoft.Extensions.Options.Options.Create(options);

        Assert.Throws<InvalidOperationException>(() =>
        {
            using var client = new LlmdotChatClient(ioptions);
        });
    }

    [Fact]
    public void ToGenerationOptions_WithoutChatOptions_UsesRegisteredDefaults()
    {
        var defaults = new LlmdotOptions { MaxTokens = 7, Temperature = 0.3f, TopK = 11, TopP = 0.6f, RepeatPenalty = 1.3f };

        foreach (var chatOptions in new[] { null, new ChatOptions() })
        {
            var result = LlmdotChatClient.ToGenerationOptions(chatOptions, defaults);

            Assert.Equal(7, result.MaxTokens);
            Assert.Equal(0.3f, result.Sampling.Temperature);
            Assert.Equal(11, result.Sampling.TopK);
            Assert.Equal(0.6f, result.Sampling.TopP);
            Assert.Equal(1.3f, result.Sampling.RepeatPenalty);
            Assert.Equal(-1, result.Sampling.Seed);
            Assert.Empty(result.StopSequences);
        }
    }

    [Fact]
    public void ToGenerationOptions_ChatOptionsOverrideRegisteredDefaults()
    {
        var chatOptions = new ChatOptions
        {
            MaxOutputTokens = 9,
            Temperature = 0f,
            TopK = 0,
            TopP = 0.5f,
            Seed = 42,
            StopSequences = ["END"],
        };

        var result = LlmdotChatClient.ToGenerationOptions(chatOptions, new LlmdotOptions());

        Assert.Equal(9, result.MaxTokens);
        Assert.Equal(0f, result.Sampling.Temperature);
        Assert.Equal(0, result.Sampling.TopK);
        Assert.Equal(0.5f, result.Sampling.TopP);
        Assert.Equal(42, result.Sampling.Seed);
        Assert.Equal(["END"], result.StopSequences);
    }

    [Theory]
    [InlineData(0L, 0)]
    [InlineData((long)int.MaxValue, int.MaxValue)]
    [InlineData(int.MaxValue + 5L, 5)]
    [InlineData(-3L, -1)]
    public void ToGenerationOptions_FitsSeedToSampler(long seed, int expected)
    {
        var result = LlmdotChatClient.ToGenerationOptions(new ChatOptions { Seed = seed }, new LlmdotOptions());

        Assert.Equal(expected, result.Sampling.Seed);
    }

    public static TheoryData<int, int, string?, string, string> FinishCases => new()
    {
        // context length, max tokens, stop sequence, expected text, expected finish reason
        { 64, 10, null, "abc", "stop" },  // EOS
        { 64, 10, "b", "ab", "stop" },    // stop sequence
        { 64, 2, "b", "ab", "stop" },     // stop sequence on the last allowed token
        { 64, 2, null, "ab", "length" },  // MaxOutputTokens
        { 4, 10, null, "ab", "length" },  // context window full
    };

    [Theory]
    [MemberData(nameof(FinishCases))]
    public async Task GetResponseAsync_ReportsUsageAndFinishReason(
        int contextLength, int maxTokens, string? stop, string expectedText, string expectedReason)
    {
        using var model = new ScriptedModel(contextLength);
        using var client = CreateClient(model);

        var response = await client.GetResponseAsync("hi", GreedyOptions(maxTokens, stop));

        AssertResponse(response, expectedText, expectedReason);
    }

    [Theory]
    [MemberData(nameof(FinishCases))]
    public async Task GetStreamingResponseAsync_EndsWithUsageAndFinishReason(
        int contextLength, int maxTokens, string? stop, string expectedText, string expectedReason)
    {
        using var model = new ScriptedModel(contextLength);
        using var client = CreateClient(model);

        var updates = new List<ChatResponseUpdate>();
        await foreach (var update in client.GetStreamingResponseAsync("hi", GreedyOptions(maxTokens, stop)))
            updates.Add(update);

        Assert.IsType<UsageContent>(Assert.Single(updates[^1].Contents));
        Assert.All(updates.SkipLast(1), update =>
        {
            Assert.Null(update.FinishReason);
            Assert.DoesNotContain(update.Contents, content => content is UsageContent);
        });
        AssertResponse(updates.ToChatResponse(), expectedText, expectedReason);
    }

    [Fact]
    public async Task GetStreamingResponseAsync_WhenCancelled_HasNoFinishReason()
    {
        using var model = new ScriptedModel();
        using var client = CreateClient(model);
        using var cancellation = new CancellationTokenSource();

        var updates = new List<ChatResponseUpdate>();
        await foreach (var update in client.GetStreamingResponseAsync("hi", GreedyOptions(10), cancellation.Token))
        {
            updates.Add(update);
            await cancellation.CancelAsync();
        }

        var response = updates.ToChatResponse();
        Assert.Equal("a", response.Text);
        Assert.Null(response.FinishReason);
        Assert.Equal(1, response.Usage?.OutputTokenCount);
    }

    [Fact]
    public void GetService_ReturnsMetadataAndClient()
    {
        using var model = new ScriptedModel();
        using var client = CreateClient(model);

        // Middleware looks services up through the non-generic interface method.
        object? Find(Type type, object? key = null) => ((IChatClient)client).GetService(type, key);

        Assert.Same(client.Metadata, Find(typeof(ChatClientMetadata)));
        Assert.Same(client, Find(typeof(LlmdotChatClient)));
        Assert.Same(client, Find(typeof(IChatClient)));
        Assert.Null(Find(typeof(string)));
        Assert.Null(Find(typeof(ChatClientMetadata), key: "other"));
        Assert.Same(client.Metadata, client.GetService<ChatClientMetadata>());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task UseOpenTelemetry_RecordsTokenUsage(bool streaming)
    {
        var sourceName = $"llmdot-tests-{Guid.NewGuid():N}";
        var activities = new List<Activity>();
        using var listener = new ActivityListener
        {
            ShouldListenTo = source => source.Name == sourceName,
            Sample = (ref ActivityCreationOptions<ActivityContext> _) => ActivitySamplingResult.AllDataAndRecorded,
            ActivityStopped = activities.Add,
        };
        ActivitySource.AddActivityListener(listener);

        using var model = new ScriptedModel();
        using var client = CreateClient(model).AsBuilder().UseOpenTelemetry(sourceName: sourceName).Build();

        if (streaming)
            await client.GetStreamingResponseAsync("hi", GreedyOptions(10)).ToChatResponseAsync();
        else
            await client.GetResponseAsync("hi", GreedyOptions(10));

        var activity = Assert.Single(activities);
        Assert.Equal(ScriptedModel.PromptTokenCount, Convert.ToInt32(activity.GetTagItem("gen_ai.usage.input_tokens"), null));
        Assert.Equal(3, Convert.ToInt32(activity.GetTagItem("gen_ai.usage.output_tokens"), null));
    }

    private static LlmdotChatClient CreateClient(ScriptedModel model) =>
        new(Microsoft.Extensions.Options.Options.Create(new LlmdotOptions { ModelPath = model.Path }));

    private static ChatOptions GreedyOptions(int maxTokens, string? stop = null) => new()
    {
        Temperature = 0f,
        MaxOutputTokens = maxTokens,
        StopSequences = stop is null ? null : [stop],
    };

    private static void AssertResponse(ChatResponse response, string expectedText, string expectedReason)
    {
        Assert.Equal(expectedText, response.Text);
        Assert.Equal(new ChatFinishReason(expectedReason), response.FinishReason);
        Assert.Equal("llama", response.ModelId);
        Assert.NotNull(response.Usage);
        Assert.Equal(ScriptedModel.PromptTokenCount, response.Usage.InputTokenCount);
        Assert.Equal(expectedText.Length, response.Usage.OutputTokenCount); // one token per letter
        Assert.Equal(ScriptedModel.PromptTokenCount + expectedText.Length, response.Usage.TotalTokenCount);
    }
}