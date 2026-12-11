using System.Runtime.CompilerServices;
using System.Text;
using Llmdot.Sampling;
using Llmdot.Tokenization;

namespace Llmdot.Inference;

/// <summary>
/// Manages a multi-turn chat conversation with a model, handling prompt formatting,
/// token encoding/decoding, and stop sequence detection.
/// </summary>
public sealed class ChatSession
{
    private readonly InferenceEngine _engine;
    private readonly BpeTokenizer _tokenizer;
    private readonly ChatTemplate? _chatTemplate;
    private readonly List<ChatMessageEntry> _history = [];

    public ChatSession(LoadedModel model)
    {
        _engine = new InferenceEngine(model);
        _tokenizer = model.Tokenizer;
        _chatTemplate = model.ChatTemplate;
    }

    public async IAsyncEnumerable<string> GenerateAsync(
        string prompt,
        GenerationOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        options ??= new GenerationOptions();

        _history.Add(new ChatMessageEntry("user", prompt));

        var formattedPrompt = _chatTemplate is not null
            ? _chatTemplate.Format(_history)
            : FallbackFormat(_history);

        var promptTokens = EncodePrompt(_tokenizer, formattedPrompt);

        var effectiveOptions = new GenerationOptions
        {
            MaxTokens = options.MaxTokens,
            Sampling = options.Sampling,
            StopSequences = string.IsNullOrEmpty(options.StopSequence) || options.StopSequences.Contains(options.StopSequence)
                ? options.StopSequences
                : [.. options.StopSequences, options.StopSequence],
        };

        var sb = new StringBuilder();
        var decoder = _tokenizer.CreateStreamingDecoder();

        await foreach (var tokenId in _engine.Generate(promptTokens, effectiveOptions, cancellationToken))
        {
            var piece = decoder.Append(tokenId);
            if (sb.Length == 0)
                piece = piece.TrimStart();
            if (piece.Length == 0)
                continue;

            sb.Append(piece);
            yield return piece;
        }

        var tail = decoder.Flush();
        if (tail.Length > 0)
        {
            sb.Append(tail);
            yield return tail;
        }

        var assistantText = sb.ToString();
        if (!string.IsNullOrEmpty(assistantText))
            _history.Add(new ChatMessageEntry("assistant", assistantText));
    }

    /// <summary>
    /// Tokenizes a rendered chat prompt: special-token text (for example <c>&lt;|im_start|&gt;</c>) maps
    /// to its token id, and BOS is added when the model requests it unless the template already
    /// emitted one.
    /// </summary>
    internal static int[] EncodePrompt(BpeTokenizer tokenizer, string prompt)
    {
        var tokens = tokenizer.Encode(prompt, addSpecialTokens: true, parseSpecialTokens: true);
        if (tokenizer.AddBosToken && tokens.Length >= 2 && tokens[0] == tokenizer.BosTokenId && tokens[1] == tokenizer.BosTokenId)
            return tokens[1..];
        return tokens;
    }

    public void Reset() => _history.Clear();

    private static string FallbackFormat(IReadOnlyList<ChatMessageEntry> messages)
    {
        var sb = new StringBuilder();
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