namespace Llmdot.Models;

/// <summary>
/// Attention head layout, derived from the ratio of query heads to key/value heads.
/// </summary>
public enum AttentionType
{
    /// <summary>Multi-head attention: every query head has its own key/value head.</summary>
    MHA,

    /// <summary>Grouped-query attention: groups of query heads share a key/value head.</summary>
    GQA,

    /// <summary>Multi-query attention: all query heads share a single key/value head.</summary>
    MQA,
}
