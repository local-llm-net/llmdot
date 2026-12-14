namespace Llmdot.Models;

/// <summary>
/// How the query, key and value projection weights are stored in the model file.
/// </summary>
public enum QkvLayout
{
    /// <summary>Separate <c>attn_q</c>, <c>attn_k</c> and <c>attn_v</c> tensors.</summary>
    Separate,

    /// <summary>A single fused <c>attn_qkv</c> tensor.</summary>
    Fused,
}
