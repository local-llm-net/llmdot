namespace Llmdot.Models;

/// <summary>
/// Normalization applied before (and optionally after) attention and FFN sub-layers.
/// </summary>
public enum NormType
{
    /// <summary>Root-mean-square normalization.</summary>
    RmsNorm,

    /// <summary>Standard layer normalization (mean and variance).</summary>
    LayerNorm,
}
