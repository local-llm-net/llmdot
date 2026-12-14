namespace Llmdot.Models;

/// <summary>
/// Family of forward-pass implementations an architecture maps onto.
/// </summary>
public enum ExecutionTemplate
{
    /// <summary>Llama-style decoder (llama, phi3, qwen2, stablelm).</summary>
    LlamaLike,

    /// <summary>GPT-NeoX-style decoder (phi2, gptneox), typically with parallel residual.</summary>
    GptNeoXLike,

    /// <summary>Gemma-style decoder (gemma, gemma2) with GeGLU and scaled embeddings.</summary>
    GemmaLike,

    /// <summary>LFM2 hybrid decoder (lfm2, lfm2_moe) mixing attention and short-convolution layers.</summary>
    Lfm2Like,
}
