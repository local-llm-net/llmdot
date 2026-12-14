using Llmdot.Tensors.Numeric;
using Xunit;

namespace Llmdot.Core.Tests.Tensors;

/// <summary>
/// The vectorized exp/tanh kernels must be accurate to float precision: small systematic errors in
/// softmax or SiLU compound over transformer layers and change greedy generations.
/// </summary>
public class VectorMathAccuracyTests
{
    private static float[] Range(float from, float to, int count) =>
        Enumerable.Range(0, count).Select(i => from + (to - from) * i / (count - 1)).ToArray();

    [Fact]
    public void Softmax_MatchesDoublePrecisionReference()
    {
        var input = Range(-30f, 12f, 1001);
        var expected = input.Select(x => Math.Exp(x - 12.0)).ToArray();
        var sum = expected.Sum();

        var actual = (float[])input.Clone();
        VectorMath.Softmax(actual);

        for (var i = 0; i < input.Length; i++)
            Assert.True(Math.Abs(actual[i] - expected[i] / sum) <= 1e-5 * (expected[i] / sum) + 1e-30,
                $"softmax[{i}] (x={input[i]}): {actual[i]} vs {expected[i] / sum}");
    }

    [Fact]
    public void Silu_MatchesDoublePrecisionReference()
    {
        var input = Range(-20f, 20f, 1001);
        var actual = new float[input.Length];
        VectorMath.Silu(input, actual);

        for (var i = 0; i < input.Length; i++)
        {
            var x = (double)input[i];
            var expected = x / (1 + Math.Exp(-x));
            Assert.True(Math.Abs(actual[i] - expected) <= 1e-6 * Math.Max(1, Math.Abs(expected)),
                $"silu({x}): {actual[i]} vs {expected}");
        }
    }

    [Fact]
    public void Gelu_Vector_MatchesScalarTanhFormula()
    {
        var input = Range(-8f, 8f, 1001);
        var actual = new float[input.Length];
        VectorMath.Gelu(input, actual);

        for (var i = 0; i < input.Length; i++)
            Assert.Equal(VectorMath.Gelu(input[i]), actual[i], 1e-5f);
    }

    [Fact]
    public void Softcap_MatchesCapTimesTanh()
    {
        const float cap = 30f;
        var input = Range(-200f, 200f, 1001);
        var actual = (float[])input.Clone();
        VectorMath.Softcap(actual, cap);

        for (var i = 0; i < input.Length; i++)
            Assert.Equal(cap * MathF.Tanh(input[i] / cap), actual[i], 1e-4f);
    }
}
