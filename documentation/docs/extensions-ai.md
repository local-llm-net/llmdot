# Microsoft.Extensions.AI Integration

`Llmdot.Extensions.AI` adapts `llmdot` to the `Microsoft.Extensions.AI` abstractions, exposing the runtime as an `IChatClient` that can be registered through standard .NET dependency injection.

## Quick start

```csharp
using Llmdot.Extensions.AI;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.DependencyInjection;

var services = new ServiceCollection();

services.AddLlmdot("phi-3-mini-q4_k_m.gguf");

var sp = services.BuildServiceProvider();
var chat = sp.GetRequiredService<IChatClient>();

await foreach (var update in chat.GetStreamingResponseAsync(
    [new ChatMessage(ChatRole.User, "Explain GGUF in one paragraph.")]))
{
    Console.Write(update.Text);
}
```

## Registration overloads

```csharp
// Just give a model path:
services.AddLlmdot("path/to/model.gguf");

// Or configure all options:
services.AddLlmdot(options =>
{
    options.ModelPath      = "path/to/model.gguf";
    options.ContextLength  = 4096;
    options.MaxTokens      = 256;
    options.Temperature    = 0.8f;
    options.TopK           = 40;
    options.TopP           = 0.95f;
    options.RepeatPenalty  = 1.1f;
});
```

Both overloads register `LlmdotChatClient` as a singleton and bind it to `IChatClient`.

## `LlmdotOptions`

```csharp
public sealed class LlmdotOptions
{
    public string ModelPath      { get; set; } = string.Empty;
    public int    ContextLength  { get; set; } = 4096;
    public int    MaxTokens      { get; set; } = 256;
    public float  Temperature    { get; set; } = 0.8f;
    public int    TopK           { get; set; } = 40;
    public float  TopP           { get; set; } = 0.95f;
    public float  RepeatPenalty  { get; set; } = 1.1f;
}
```

`ModelPath` is required. `LlmdotChatClient` throws on construction if it is unset.

## `LlmdotChatClient`

`LlmdotChatClient` implements `IChatClient`:

```csharp
public sealed class LlmdotChatClient : IChatClient
{
    public Task<ChatResponse> GetResponseAsync(
        IEnumerable<ChatMessage> messages,
        ChatOptions? options = null,
        CancellationToken cancellationToken = default);

    public IAsyncEnumerable<ChatResponseUpdate> GetStreamingResponseAsync(
        IEnumerable<ChatMessage> messages,
        ChatOptions? options = null,
        CancellationToken cancellationToken = default);

    public ChatClientMetadata Metadata { get; }
    public void Dispose();
}
```

Behaviour:

- Messages are projected to `ChatMessageEntry(role, content)` tuples. If the model has a `ChatTemplate`, it is used to format the prompt; otherwise the `<role>content` fallback runs.
- Per-call `ChatOptions` overrides win over the registered `LlmdotOptions` for `MaxOutputTokens`, `Temperature`, `TopK`, and `TopP`. `StopSequences` and `Seed` are per-call only.
- `Seed` makes sampling reproducible. Without a seed, or with a negative one, sampling is random. Seeds above `int.MaxValue` are reduced to 32 bits.
- Other `ChatOptions` are ignored, including `FrequencyPenalty` and `PresencePenalty` (the sampler has a single `RepeatPenalty`, set in `LlmdotOptions`), `ModelId` (a client serves the one model it loaded), `Instructions`, `ResponseFormat`, and `Tools`.
- `Usage` reports the input, output, and total token counts. The input count is the whole formatted prompt, including chat template tokens. The end-of-generation token is not counted as output.
- `FinishReason` is `Stop` when the model ends its turn or a stop sequence appears, and `Length` when `MaxOutputTokens` is reached or the context window is full. It is `null` if the call was cancelled.
- When streaming, the last update carries the `FinishReason` and a `UsageContent`.
- `Metadata.ProviderName` is `"llmdot"`. `Metadata.DefaultModelId` is the resolved architecture string from the GGUF metadata. `GetService(typeof(ChatClientMetadata))` returns the same object, which is how middleware finds it.

## OpenTelemetry

Because responses carry usage and a finish reason, the `Microsoft.Extensions.AI` middleware can report them. This example prints a trace for each call, including token counts. It needs the `OpenTelemetry.Exporter.Console` package:

```csharp
using Llmdot.Extensions.AI;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.Options;
using OpenTelemetry;
using OpenTelemetry.Trace;

const string SourceName = "MyApp.Chat";

using var tracing = Sdk.CreateTracerProviderBuilder()
    .AddSource(SourceName)
    .AddConsoleExporter()
    .Build();

using IChatClient chat = new LlmdotChatClient(Options.Create(new LlmdotOptions { ModelPath = "path/to/model.gguf" }))
    .AsBuilder()
    .UseOpenTelemetry(sourceName: SourceName)
    .Build();

Console.WriteLine(await chat.GetResponseAsync("Explain GGUF in one paragraph."));
```

Prompts and replies are not recorded unless you set `EnableSensitiveData` on the OpenTelemetry client.

## Backend selection

`Llmdot.Extensions.AI` also exposes `BackendFactory` for selecting the best available compute backend (Metal / Vulkan / CPU). See [GPU Backends](gpu-backends.md).
