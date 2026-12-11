using Llmdot.Tensors;
using Xunit;

namespace Llmdot.Core.Tests.Tensors;

public class TensorOpsTests
{
    [Fact]
    public void MatMulF32_IdentityMatrix_ReturnsInput()
    {
        var a = new float[] { 1f, 2f, 3f };
        var b = new float[] { 1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f };
        var result = new float[3];

        TensorOps.MatMulF32(a, b, result, aCols: 3, bCols: 3);

        Assert.Equal(new float[] { 1f, 2f, 3f }, result);
    }

    [Fact]
    public void MatMulF32_2x3Times3x2()
    {
        var a = new float[] { 1f, 2f, 3f, 4f, 5f, 6f };
        var b = new float[] { 7f, 8f, 9f, 10f, 11f, 12f };
        var result = new float[4];

        TensorOps.MatMulF32(a, b, result, aCols: 3, bCols: 2);

        Assert.Equal(50f, result[0], 0.001f);
        Assert.Equal(68f, result[1], 0.001f);
        Assert.Equal(122f, result[2], 0.001f);
        Assert.Equal(167f, result[3], 0.001f);
    }

    [Fact]
    public void ApplyRoPE_ModifiesQueryAndKey()
    {
        var q = new float[128];
        var k = new float[128];
        for (var i = 0; i < 128; i++) { q[i] = 1f; k[i] = 1f; }

        TensorOps.ApplyRoPE(q, k, headDim: 128, position: 1, freqBase: 10000f, rotaryDim: 128);

        Assert.NotEqual(1f, q[64]);
        Assert.NotEqual(1f, k[64]);
    }

    [Fact]
    public void ApplyRoPE_PositionZero_CosineOneForLowFreq()
    {
        var q = new float[4];
        var k = new float[4];
        q[0] = 1f; q[1] = 0f; q[2] = 1f; q[3] = 0f;
        k[0] = 1f; k[1] = 0f; k[2] = 1f; k[3] = 0f;

        TensorOps.ApplyRoPE(q, k, headDim: 4, position: 0, freqBase: 10000f, rotaryDim: 4);

        Assert.Equal(1f, q[0], 0.001f);
        Assert.Equal(0f, q[1], 0.001f);
        Assert.Equal(1f, k[0], 0.001f);
    }

    [Fact]
    public void ApplyRoPE_SameSpan_AppliesOnce()
    {
        var data = new float[128];
        for (var i = 0; i < 128; i++) data[i] = 1f;
        var separate = new float[128];
        Array.Copy(data, separate, 128);

        var span = data.AsSpan();
        TensorOps.ApplyRoPE(span, span, headDim: 128, position: 1, freqBase: 10000f, rotaryDim: 128);

        var q = new float[128];
        var k = new float[128];
        for (var i = 0; i < 128; i++) { q[i] = 1f; k[i] = 1f; }
        TensorOps.ApplyRoPE(q, k, headDim: 128, position: 1, freqBase: 10000f, rotaryDim: 128);

        for (var i = 0; i < 128; i++)
            Assert.Equal(q[i], data[i], 0.0001f);
    }

    [Fact]
    public void ApplyRoPEInterleaved_RotatesAdjacentPairs()
    {
        var x = new float[] { 1f, 2f, 3f, 4f };
        var freqs = new float[] { 0.5f, 0.25f };

        TensorOps.ApplyRoPEInterleaved(x, position: 3, freqs);

        float a0 = 1.5f, a1 = 0.75f;
        Assert.Equal(1f * MathF.Cos(a0) - 2f * MathF.Sin(a0), x[0], 1e-6f);
        Assert.Equal(1f * MathF.Sin(a0) + 2f * MathF.Cos(a0), x[1], 1e-6f);
        Assert.Equal(3f * MathF.Cos(a1) - 4f * MathF.Sin(a1), x[2], 1e-6f);
        Assert.Equal(3f * MathF.Sin(a1) + 4f * MathF.Cos(a1), x[3], 1e-6f);
    }

    [Fact]
    public void ApplyRoPEInterleaved_EqualsNeoXOnDeinterleavedHead()
    {
        // NORM rope on (x0, x1, x2, ...) is NEOX rope on (x0, x2, ..., x1, x3, ...).
        const int headDim = 16;
        var freqs = Enumerable.Range(0, headDim / 2).Select(i => 1f / MathF.Pow(10000f, 2f * i / headDim)).ToArray();
        var interleaved = Enumerable.Range(0, headDim).Select(i => MathF.Sin(i + 1f)).ToArray();
        var neox = Enumerable.Range(0, headDim).Select(i => interleaved[i < headDim / 2 ? 2 * i : 2 * (i - headDim / 2) + 1]).ToArray();

        TensorOps.ApplyRoPEInterleaved(interleaved, position: 7, freqs);
        TensorOps.ApplyRoPE(neox, neox, headDim, position: 7, freqs);

        for (var i = 0; i < headDim / 2; i++)
        {
            Assert.Equal(neox[i], interleaved[2 * i], 1e-5f);
            Assert.Equal(neox[i + headDim / 2], interleaved[2 * i + 1], 1e-5f);
        }
    }
}
