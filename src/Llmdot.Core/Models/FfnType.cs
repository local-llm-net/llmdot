namespace Llmdot.Models;

/// <summary>
/// Feed-forward network variant used in each transformer block.
/// </summary>
public enum FfnType
{
    /// <summary>Gated FFN with SiLU activation.</summary>
    SwiGLU,

    /// <summary>Gated FFN with GELU activation.</summary>
    GeGLU,

    /// <summary>Ungated up/down projection FFN.</summary>
    Standard,
}
