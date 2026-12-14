using System.Buffers.Binary;
using Llmdot.Loading;
using Llmdot.Tensors;
using Xunit;

namespace Llmdot.Core.Tests.Tensors;

/// <summary>
/// K-quant dequantization checked against golden values produced by gguf-py's reference
/// implementation (<c>gguf.quants.dequantize</c>) for the same synthetic block bytes.
/// </summary>
public class DequantizeKTests
{
    private const ushort HalfPoint1 = 0x2E66;  // ~0.1
    private const ushort HalfPoint05 = 0x2A66; // ~0.05

    public static TheoryData<GgmlType, double, int[], double[]> GoldenBlocks => new()
    {
        {
            GgmlType.Q2_K, 824.5486450195312,
            [0, 1, 17, 37, 100, 129, 200, 255],
            [0.7998046875, 1.6995849609375, 0.04998779296875, 0.54986572265625, 3.84906005859375, -0.14996337890625, 0.54986572265625, -0.34991455078125]
        },
        {
            GgmlType.Q3_K, 52.987060546875,
            [0, 1, 17, 37, 100, 129, 200, 255],
            [-0.6998291015625, 1.399658203125, -0.39990234375, 2.6993408203125, -1.6995849609375, -1.599609375, 7.798095703125, -2.3994140625]
        },
        {
            GgmlType.Q4_K, 20794.97186279297,
            [0, 1, 17, 37, 100, 129, 200, 255],
            [9.24774169921875, 0.14996337890625, 0.14996337890625, 1.4996337890625, 59.385498046875, 2.94927978515625, 5.398681640625, -1.14971923828125]
        },
        {
            GgmlType.Q5_K, 43906.12811279297,
            [0, 1, 17, 37, 100, 129, 200, 255],
            [30.04266357421875, 0.14996337890625, 0.14996337890625, 41.0899658203125, 67.383544921875, 2.94927978515625, 5.398681640625, -1.14971923828125]
        },
        {
            GgmlType.Q6_K, -18305.229858398438,
            [0, 1, 17, 37, 100, 129, 200, 255],
            [16.0960693359375, -4.598876953125, 9.99755859375, -122.969970703125, -213.347900390625, 9.797607421875, -42.4896240234375, 28.79296875]
        },
    };

    [Theory]
    [MemberData(nameof(GoldenBlocks))]
    public void Dequantize_MatchesGgmlReference(GgmlType type, double checksum, int[] indices, double[] expected)
    {
        var block = CreateBlock(type);
        var dst = new float[256];

        TensorOps.DequantizeToFloat(block, dst, type, 1, 256);

        for (var i = 0; i < indices.Length; i++)
            Assert.Equal(expected[i], dst[indices[i]], 1e-4);
        Assert.Equal(checksum, Checksum(dst), 1e-2);
    }

    [Theory]
    [InlineData(GgmlType.Q2_K, 824.5486450195312)]
    [InlineData(GgmlType.Q3_K, 52.987060546875)]
    [InlineData(GgmlType.Q4_K, 20794.97186279297)]
    [InlineData(GgmlType.Q5_K, 43906.12811279297)]
    [InlineData(GgmlType.Q6_K, -18305.229858398438)]
    public void MatMul_MatchesDequantizedDotProduct(GgmlType type, double checksum)
    {
        var block = CreateBlock(type);
        var rows = block.Concat(block).ToArray(); // two identical output rows
        var input = Enumerable.Range(0, 256).Select(i => (float)((i % 7) + 1)).ToArray();
        var result = new float[2];

        TensorOps.MatMul(input, rows, result, type, 256, 2);

        Assert.Equal(checksum, result[0], Math.Abs(checksum) * 1e-5 + 1e-3);
        Assert.Equal(result[0], result[1]);
    }

    private static double Checksum(float[] values)
    {
        var sum = 0.0;
        for (var i = 0; i < values.Length; i++)
            sum += values[i] * ((i % 7) + 1);
        return sum;
    }

    // Same byte pattern as the generator used for the golden values: byte i = (i * 73 + 41) mod 256,
    // with the f16 super-block scales overwritten so the output stays finite.
    private static byte[] CreateBlock(GgmlType type)
    {
        var (size, scales) = type switch
        {
            GgmlType.Q2_K => (84, new[] { (80, HalfPoint1), (82, HalfPoint05) }),
            GgmlType.Q3_K => (110, new[] { (108, HalfPoint1) }),
            GgmlType.Q4_K => (144, new[] { (0, HalfPoint1), (2, HalfPoint05) }),
            GgmlType.Q5_K => (176, new[] { (0, HalfPoint1), (2, HalfPoint05) }),
            GgmlType.Q6_K => (210, new[] { (208, HalfPoint1) }),
            _ => throw new ArgumentOutOfRangeException(nameof(type)),
        };

        var block = new byte[size];
        for (var i = 0; i < size; i++)
            block[i] = (byte)((i * 73 + 41) % 256);
        foreach (var (offset, half) in scales)
            BinaryPrimitives.WriteUInt16LittleEndian(block.AsSpan(offset), half);
        return block;
    }
}
