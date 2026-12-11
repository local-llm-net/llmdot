namespace Llmdot.Models;

/// <summary>
/// Architecture-neutral description of a transformer model, resolved from GGUF metadata
/// and tensor names.
/// </summary>
public sealed class TransformerConfig
{
    /// <summary>GGUF <c>general.architecture</c> value (for example <c>llama</c> or <c>qwen2</c>).</summary>
    public string Architecture { get; init; } = string.Empty;

    /// <summary>Forward-pass family this architecture is executed with.</summary>
    public ExecutionTemplate Template { get; init; }

    /// <summary>Embedding / residual stream width.</summary>
    public int HiddenSize { get; init; }

    /// <summary>Number of transformer blocks.</summary>
    public int LayerCount { get; init; }

    /// <summary>Maximum context length the model was trained for.</summary>
    public int ContextLength { get; init; }

    /// <summary>Number of tokens in the vocabulary.</summary>
    public int VocabSize { get; init; }

    /// <summary>Intermediate dimension of the feed-forward network.</summary>
    public int FfnDim { get; init; }

    /// <summary>Attention head layout (MHA, GQA or MQA).</summary>
    public AttentionType AttentionType { get; init; }

    /// <summary>Number of query heads.</summary>
    public int HeadCount { get; init; }

    /// <summary>Number of key/value heads (the maximum across layers when it varies per layer).</summary>
    public int HeadCountKv { get; init; }

    /// <summary>Per-layer key/value head counts, or empty when uniform across layers.</summary>
    public IReadOnlyList<int> HeadCountKvPerLayer { get; init; } = [];

    /// <summary>Dimension of a single attention head.</summary>
    public int HeadDim { get; init; }

    /// <summary>Whether Q/K/V projections are separate or fused.</summary>
    public QkvLayout QkvLayout { get; init; }

    /// <summary>Normalization variant.</summary>
    public NormType NormType { get; init; }

    /// <summary>Epsilon used by the normalization layers.</summary>
    public float NormEpsilon { get; init; }

    /// <summary>Whether the blocks apply an additional norm after attention / FFN.</summary>
    public bool HasPostNorm { get; init; }

    /// <summary>RoPE frequency base (theta).</summary>
    public float RopeFreqBase { get; init; }

    /// <summary>Number of head dimensions RoPE is applied to.</summary>
    public int RopeDimensionCount { get; init; }

    /// <summary>How RoPE pairs up head dimensions.</summary>
    public RopeType RopeType { get; init; }

    /// <summary>RoPE context-extension scheme.</summary>
    public RopeScalingType RopeScalingType { get; init; }

    /// <summary>RoPE scaling factor (1 when unscaled).</summary>
    public float RopeScalingFactor { get; init; }

    /// <summary>Feed-forward network variant.</summary>
    public FfnType FfnType { get; init; }

    /// <summary>Whether attention and FFN are computed in parallel from the same input (GPT-NeoX style).</summary>
    public bool ParallelResidual { get; init; }

    /// <summary>Whether the output projection shares weights with the token embedding.</summary>
    public bool TiedEmbeddings { get; init; }

    /// <summary>Multiplier applied to token embeddings (1 for most models, sqrt(hidden) for Gemma).</summary>
    public float EmbeddingScale { get; init; }

    /// <summary>Sliding-window attention size, or 0 when attention is global.</summary>
    public int SlidingWindow { get; init; }

    /// <summary>Soft-capping applied to attention logits, if any.</summary>
    public float? AttnLogitSoftcap { get; init; }

    /// <summary>Soft-capping applied to final output logits, if any.</summary>
    public float? FinalLogitSoftcap { get; init; }

    /// <summary>Number of experts in mixture-of-experts layers, or 0 for dense models.</summary>
    public int ExpertCount { get; init; }

    /// <summary>Number of experts routed to per token.</summary>
    public int ExpertUsedCount { get; init; }

    /// <summary>Intermediate dimension of each expert FFN.</summary>
    public int ExpertFfnDim { get; init; }

    /// <summary>Whether some layers use short convolution instead of attention.</summary>
    public bool HasConvLayers { get; init; }

    /// <summary>Kernel size of the short-convolution layers, or 0 when there are none.</summary>
    public int ConvKernelSize { get; init; }

    /// <summary>Token-mixing operator for each layer, indexed by layer.</summary>
    public LayerType[] LayerTypes { get; init; } = [];

    /// <summary>Beginning-of-sequence token id.</summary>
    public int BosTokenId { get; init; }

    /// <summary>End-of-sequence token id.</summary>
    public int EosTokenId { get; init; }

    /// <summary>Total key/value projection width (<see cref="HeadCountKv"/> x <see cref="HeadDim"/>).</summary>
    public int KvDim => HeadCountKv * HeadDim;

    /// <summary>Total query projection width (<see cref="HeadCount"/> x <see cref="HeadDim"/>).</summary>
    public int QDim => HeadCount * HeadDim;
}
