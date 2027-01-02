using System.Buffers.Binary;
using Llmdot.Loading;
using Llmdot.Tensors;
using Xunit;

namespace Llmdot.Core.Tests.Tensors;

/// <summary>
/// Matrix-vector products for every quantized type must equal "dequantize the weights, then take
/// dot products", including for shapes large enough to take the parallel path.
/// </summary>
public class MatMulKernelTests
{
    [Theory]
    [InlineData(GgmlType.F16, 256, 8)]
    [InlineData(GgmlType.F16, 1024, 600)]
    [InlineData(GgmlType.BF16, 256, 8)]
    [InlineData(GgmlType.BF16, 1024, 600)]
    [InlineData(GgmlType.Q4_0, 256, 8)]
    [InlineData(GgmlType.Q4_0, 1024, 600)]
    [InlineData(GgmlType.Q5_0, 256, 8)]
    [InlineData(GgmlType.Q5_0, 896, 700)]
    [InlineData(GgmlType.Q8_0, 256, 8)]
    [InlineData(GgmlType.Q8_0, 896, 700)]
    [InlineData(GgmlType.Q4_K, 512, 600)]
    [InlineData(GgmlType.Q5_K, 512, 600)]
    [InlineData(GgmlType.Q6_K, 256, 8)]
    [InlineData(GgmlType.Q6_K, 512, 600)]
    public void MatMul_MatchesDequantizedReference(GgmlType type, int inDim, int outDim)
    {
        var weights = RandomWeights(type, inDim, outDim, seed: inDim + outDim);
        var input = Enumerable.Range(0, inDim).Select(i => MathF.Sin(i * 0.37f) + 0.1f).ToArray();

        var dense = new float[inDim * outDim];
        TensorOps.DequantizeToFloat(weights, dense, type, outDim, inDim);
        var expected = new double[outDim];
        for (var r = 0; r < outDim; r++)
            for (var i = 0; i < inDim; i++)
                expected[r] += (double)dense[r * inDim + i] * input[i];

        var actual = new float[outDim];
        TensorOps.MatMul(input, weights, actual, type, inDim, outDim);

        var scale = expected.Max(Math.Abs);
        for (var r = 0; r < outDim; r++)
            Assert.True(Math.Abs(actual[r] - expected[r]) <= 1e-5 * scale + 1e-4, $"row {r}: {actual[r]} vs {expected[r]}");
    }


    [Theory]
    [InlineData(GgmlType.F16)]
    [InlineData(GgmlType.BF16)]
    public void MatMul_MultipleInputRows_MatchesDequantizedReference(GgmlType type)
    {
        const int inDim = 128;
        const int outDim = 16;
        const int inputRows = 3;
        var weights = RandomWeights(type, inDim, outDim, seed: 42);
        var input = Enumerable.Range(0, inputRows * inDim).Select(i => MathF.Cos(i * 0.11f)).ToArray();

        var dense = new float[inDim * outDim];
        TensorOps.DequantizeToFloat(weights, dense, type, outDim, inDim);

        var actual = new float[inputRows * outDim];
        TensorOps.MatMul(input, weights, actual, type, inDim, outDim);

        for (var row = 0; row < inputRows; row++)
        {
            for (var r = 0; r < outDim; r++)
            {
                double expected = 0;
                for (var i = 0; i < inDim; i++)
                    expected += (double)dense[r * inDim + i] * input[row * inDim + i];
                Assert.True(Math.Abs(actual[row * outDim + r] - expected) <= 1e-4 + 1e-5 * Math.Abs(expected),
                    $"input row {row}, weight row {r}: {actual[row * outDim + r]} vs {expected}");
            }
        }
    }

    /// <summary>Random block bytes with small, finite f16 scales at each block's scale offsets.</summary>
    private static byte[] RandomWeights(GgmlType type, int inDim, int outDim, int seed)
    {
        if (type is GgmlType.F16 or GgmlType.BF16)
        {
            // Random bytes would mostly be NaN or huge exponents; encode small finite values instead.
            var halfRandom = new Random(seed);
            var halfData = new byte[inDim * outDim * 2];
            for (var i = 0; i < inDim * outDim; i++)
            {
                var value = halfRandom.NextSingle() - 0.5f;
                var bits = type == GgmlType.F16
                    ? BitConverter.HalfToUInt16Bits((Half)value)
                    : (ushort)(BitConverter.SingleToUInt32Bits(value) >> 16);
                BinaryPrimitives.WriteUInt16LittleEndian(halfData.AsSpan(i * 2), bits);
            }

            return halfData;
        }

        var (blockElements, blockBytes, scaleOffsets) = type switch
        {
            GgmlType.Q4_0 => (32, 18, new[] { 0 }),
            GgmlType.Q5_0 => (32, 22, new[] { 0 }),
            GgmlType.Q8_0 => (32, 34, new[] { 0 }),
            GgmlType.Q4_K => (256, 144, new[] { 0, 2 }),
            GgmlType.Q5_K => (256, 176, new[] { 0, 2 }),
            GgmlType.Q6_K => (256, 210, new[] { 208 }),
            _ => throw new ArgumentOutOfRangeException(nameof(type)),
        };

        var random = new Random(seed);
        var blocks = inDim / blockElements * outDim;
        var data = new byte[blocks * blockBytes];
        random.NextBytes(data);
        for (var b = 0; b < blocks; b++)
        {
            foreach (var offset in scaleOffsets)
            {
                var scale = (Half)(0.001f + 0.02f * random.NextSingle());
                BinaryPrimitives.WriteUInt16LittleEndian(data.AsSpan(b * blockBytes + offset), BitConverter.HalfToUInt16Bits(scale));
            }
        }

        return data;
    }
}
