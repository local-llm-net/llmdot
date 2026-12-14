namespace Llmdot.Models;

/// <summary>
/// Rotary position embedding (RoPE) context-extension scheme.
/// </summary>
public enum RopeScalingType
{
    /// <summary>No scaling.</summary>
    None,

    /// <summary>Linear position interpolation.</summary>
    Linear,

    /// <summary>YaRN scaling.</summary>
    YaRN,

    /// <summary>LongRoPE scaling.</summary>
    LongRoPE,
}
