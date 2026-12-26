using System.Runtime.CompilerServices;
using Llmdot.Inference;
using Llmdot.Sampling;
using Llmdot.Tokenization;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.Options;

namespace Llmdot.Extensions.AI;

public sealed class LlmdotChatClient : IChatClient
{
    private readonly LoadedModel _model;
    private readonly InferenceEngine _engine;
    private readonly LlmdotOptions _options;
    private readonly ChatClientMetadata _metadata;

    public LlmdotChatClient(IOptions<LlmdotOptions> options)
    {
        _options = options.Value;

        if (string.IsNullOrWhiteSpace(_options.ModelPath))
            throw new InvalidOperationException("LlmdotOptions.ModelPath must be set.");

        var stream = File.OpenRead(_options.ModelPath);
        _model = LoadedModel.Load(stream);
        _engine = new InferenceEngine(_model);
        _metadata = new ChatClientMetadata(
            providerName: "llmdot",
            defaultModelId: _model.Config.Architecture);
    }

    public async Task<ChatResponse> GetResponseAsync(
        IEnumerable<ChatMessage> messages,
        ChatOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        var prompt = FormatChatMessages(messages);
        var tokens = ChatSession.EncodePrompt(_model.Tokenizer, prompt);

        var genOptions = ToGenerationOptions(options, _options);
        var outcome = new GenerationOutcome();

        var resultTokens = new List<int>();
        await foreach (var token in _engine.Generate(tokens, genOptions, outcome, cancellationToken))
            resultTokens.Add(token);

        var text = _model.Tokenizer.Decode(resultTokens);

        return new ChatResponse(new ChatMessage(ChatRole.Assistant, text))
        {
            ModelId = _model.Config.Architecture,
            FinishReason = ToFinishReason(outcome.StopReason),
            Usage = CreateUsage(tokens.Length, resultTokens.Count),
        };
    }

    public IAsyncEnumerable<ChatResponseUpdate> GetStreamingResponseAsync(
        IEnumerable<ChatMessage> messages,
        ChatOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        return StreamTokens(messages, options, cancellationToken);
    }

    private async IAsyncEnumerable<ChatResponseUpdate> StreamTokens(
        IEnumerable<ChatMessage> messages,
        ChatOptions? options,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        var prompt = FormatChatMessages(messages);
        var tokens = ChatSession.EncodePrompt(_model.Tokenizer, prompt);

        var genOptions = ToGenerationOptions(options, _options);
        var outcome = new GenerationOutcome();

        var outputTokenCount = 0;
        var decoder = _model.Tokenizer.CreateStreamingDecoder();
        await foreach (var token in _engine.Generate(tokens, genOptions, outcome, cancellationToken))
        {
            outputTokenCount++;
            var text = decoder.Append(token);
            if (text.Length > 0)
                yield return new ChatResponseUpdate(ChatRole.Assistant, text) { ModelId = _model.Config.Architecture };
        }

        yield return new ChatResponseUpdate(
            ChatRole.Assistant,
            [new UsageContent(CreateUsage(tokens.Length, outputTokenCount))])
        {
            ModelId = _model.Config.Architecture,
            FinishReason = ToFinishReason(outcome.StopReason),
        };
    }

    public ChatClientMetadata Metadata => _metadata;

    public TService? GetService<TService>(object? serviceKey = null) where TService : class =>
        GetService(typeof(TService), serviceKey) as TService;

    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);

        if (serviceKey is not null)
            return null;

        if (serviceType == typeof(ChatClientMetadata))
            return _metadata;

        return serviceType.IsInstanceOfType(this) ? this : null;
    }

    public void Dispose() => _model.Dispose();

    internal static GenerationOptions ToGenerationOptions(ChatOptions? options, LlmdotOptions defaults) => new()
    {
        MaxTokens = options?.MaxOutputTokens ?? defaults.MaxTokens,
        Sampling = new SamplingOptions
        {
            Temperature = options?.Temperature ?? defaults.Temperature,
            TopK = options?.TopK ?? defaults.TopK,
            TopP = options?.TopP ?? defaults.TopP,
            RepeatPenalty = defaults.RepeatPenalty,
            Seed = ToSamplerSeed(options?.Seed),
        },
        StopSequences = options?.StopSequences is { Count: > 0 }
            ? options.StopSequences.ToArray()
            : [],
    };

    // ChatOptions.Seed is 64-bit and the sampler's is 32-bit, with negative values meaning "random".
    // Larger seeds are folded into range so that they still give reproducible output.
    private static int ToSamplerSeed(long? seed) => seed switch
    {
        null or < 0 => -1,
        <= int.MaxValue => (int)seed.Value,
        _ => (int)(seed.Value % int.MaxValue),
    };

    private static ChatFinishReason? ToFinishReason(GenerationStopReason? reason) => reason switch
    {
        GenerationStopReason.EndOfGeneration or GenerationStopReason.StopSequence => ChatFinishReason.Stop,
        GenerationStopReason.MaxTokens or GenerationStopReason.ContextFull => ChatFinishReason.Length,
        _ => null,
    };

    private static UsageDetails CreateUsage(int inputTokens, int outputTokens) => new()
    {
        InputTokenCount = inputTokens,
        OutputTokenCount = outputTokens,
        TotalTokenCount = (long)inputTokens + outputTokens,
    };

    private string FormatChatMessages(IEnumerable<ChatMessage> messages)
    {
        var entries = messages
            .Where(m => !string.IsNullOrEmpty(m.Text))
            .Select(m => new ChatMessageEntry(ToTemplateRole(m.Role), m.Text!))
            .ToList();

        if (_model.ChatTemplate is not null)
            return _model.ChatTemplate.Format(entries);

        return FallbackFormat(entries);
    }

    private static string ToTemplateRole(ChatRole role) =>
        role == ChatRole.System ? "system" :
        role == ChatRole.Assistant ? "assistant" :
        role == ChatRole.User ? "user" :
        role.Value;

    private static string FallbackFormat(IReadOnlyList<ChatMessageEntry> messages)
    {
        var sb = new System.Text.StringBuilder();
        foreach (var msg in messages)
        {
            sb.Append('<');
            sb.Append(msg.Role);
            sb.Append('>');
            sb.AppendLine(msg.Content);
        }

        sb.Append("<assistant>");
        return sb.ToString();
    }
}