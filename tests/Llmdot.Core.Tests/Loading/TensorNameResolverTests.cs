using Llmdot.Loading;
using Llmdot.Models;
using Xunit;

namespace Llmdot.Core.Tests.Loading;

public class TensorNameResolverTests
{
    private static TensorNameResolver CreateResolver(params string[] tensorNames)
    {
        var infos = tensorNames.Select(n => new GgufTensorInfo
        {
            Name = n,
            Dimensions = [1],
            Type = GgmlType.F32,
            Offset = 0,
            ElementCount = 1,
        }).ToList();
        return new TensorNameResolver(infos);
    }

    [Fact]
    public void TokenEmbeddings_ResolvesCorrectly()
    {
        var resolver = CreateResolver("token_embd.weight");
        var result = resolver.TokenEmbeddings;
        Assert.Equal("token_embd.weight", result.Name);
    }

    [Fact]
    public void TryOutputProjection_ReturnsNull_WhenTiedEmbeddings()
    {
        var resolver = CreateResolver("token_embd.weight");
        var result = resolver.TryOutputProjection;
        Assert.Null(result);
    }

    [Fact]
    public void TryOutputProjection_ReturnsTensor_WhenPresent()
    {
        var resolver = CreateResolver("token_embd.weight", "output.weight");
        var result = resolver.TryOutputProjection;
        Assert.NotNull(result);
        Assert.Equal("output.weight", result!.Name);
    }

    [Fact]
    public void GetSeparateQkv_ResolvesLlamaPatterns()
    {
        var resolver = CreateResolver(
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_v.weight");
        var (q, k, v) = resolver.GetSeparateQkv(0);
        Assert.Equal("blk.0.attn_q.weight", q.Name);
        Assert.Equal("blk.0.attn_k.weight", k.Name);
        Assert.Equal("blk.0.attn_v.weight", v.Name);
    }

    [Fact]
    public void ResolveLayer_PicksUpQwen2AttentionBiases()
    {
        var resolver = CreateResolver(
            "blk.0.attn_norm.weight", "blk.0.ffn_norm.weight",
            "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight",
            "blk.0.attn_q.bias", "blk.0.attn_k.bias", "blk.0.attn_v.bias",
            "blk.0.attn_output.weight",
            "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight");
        var config = new TransformerConfig { LayerCount = 1, LayerTypes = [LayerType.Attention] };

        var layer = resolver.ResolveLayer(0, config);

        Assert.Equal("blk.0.attn_q.bias", layer.QBias?.Name);
        Assert.Equal("blk.0.attn_k.bias", layer.KBias?.Name);
        Assert.Equal("blk.0.attn_v.bias", layer.VBias?.Name);
        Assert.Null(layer.AttnOutputBias);
        Assert.Null(layer.FfnDownBias);
    }

    [Fact]
    public void TryConvWeight_ResolvesShortconvPattern()
    {
        var resolver = CreateResolver("blk.0.shortconv.conv.weight");
        var result = resolver.TryConvWeight(0);
        Assert.NotNull(result);
        Assert.Equal("blk.0.shortconv.conv.weight", result!.Name);
    }

    [Fact]
    public void TryConvWeight_ResolvesConv1dPattern()
    {
        var resolver = CreateResolver("blk.0.conv1d.weight");
        var result = resolver.TryConvWeight(0);
        Assert.NotNull(result);
        Assert.Equal("blk.0.conv1d.weight", result!.Name);
    }

    [Fact]
    public void Get_MissingTensor_Throws()
    {
        var resolver = CreateResolver("token_embd.weight");
        Assert.Throws<KeyNotFoundException>(() => resolver.Get("nonexistent.weight"));
    }
}
