namespace Llmdot.Models;

/// <summary>
/// Kind of token-mixing operator used by a layer.
/// </summary>
public enum LayerType
{
    /// <summary>Self-attention layer.</summary>
    Attention,

    /// <summary>Short-convolution layer (hybrid architectures such as LFM2).</summary>
    Conv,
}
