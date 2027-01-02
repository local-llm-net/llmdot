namespace Llmdot.Inference;

/// <summary>Why a generation ended.</summary>
internal enum GenerationStopReason
{
    /// <summary>The model produced an end-of-generation token (EOS, end-of-turn).</summary>
    EndOfGeneration,

    /// <summary>One of <see cref="GenerationOptions.StopSequences"/> appeared in the output.</summary>
    StopSequence,

    /// <summary><see cref="GenerationOptions.MaxTokens"/> tokens were generated.</summary>
    MaxTokens,

    /// <summary>The model's context window is full.</summary>
    ContextFull,

    /// <summary>The caller cancelled the generation.</summary>
    Cancelled,
}

/// <summary>
/// Filled in by <see cref="InferenceEngine"/> while a generation runs, so that callers that need more
/// than the tokens can tell how it ended.
/// </summary>
internal sealed class GenerationOutcome
{
    /// <summary><c>null</c> until the generation has ended.</summary>
    public GenerationStopReason? StopReason { get; set; }
}
