namespace Llmdot.Models;

/// <summary>
/// How rotary position embedding pairs up the dimensions of a head (llama.cpp <c>rope_type</c>).
/// </summary>
public enum RopeType
{
    /// <summary>Adjacent pairs <c>(x[2i], x[2i+1])</c> are rotated (llama.cpp <c>NORM</c>; Llama, Mistral, TinyLlama).</summary>
    Normal,

    /// <summary>
    /// Dimension <c>i</c> is paired with <c>i + n/2</c> ("rotate half", llama.cpp <c>NEOX</c>; Qwen2, Phi, Gemma, GPT-NeoX).
    /// </summary>
    NeoX,
}
