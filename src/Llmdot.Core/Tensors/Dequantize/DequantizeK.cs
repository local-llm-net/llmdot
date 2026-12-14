using System.Buffers.Binary;
using System.Runtime.InteropServices;
using Llmdot.Tensors.Numeric;

namespace Llmdot.Tensors.Dequantize;

internal static class DequantizeK
{
    // Block layouts and arithmetic follow ggml's dequantize_row_q{2,3,4,5}_K (ggml-quants.c).

    /// <summary>Q2_K block (84 bytes): scales[16], qs[64], d (f16), dmin (f16).</summary>
    public static void DequantizeQ2_K(ReadOnlySpan<byte> src, Span<float> dst, int numRows, int rowElements)
    {
        const int qk = 256;
        const int blockSizeBytes = 84;
        var blocksPerRow = rowElements / qk;

        for (var blk = 0; blk < numRows * blocksPerRow; blk++)
        {
            var off = blk * blockSizeBytes;
            var y = blk * qk;
            var d = HalfHelper.HalfToFloat(src, off + 80);
            var min = HalfHelper.HalfToFloat(src, off + 82);
            var scaleIdx = 0;

            for (var n = 0; n < qk; n += 128)
            {
                var q = off + 16 + n / 4;
                for (var shift = 0; shift < 8; shift += 2)
                {
                    for (var half = 0; half < 32; half += 16)
                    {
                        var sc = src[off + scaleIdx++];
                        var dl = d * (sc & 0xF);
                        var ml = min * (sc >> 4);
                        for (var l = 0; l < 16; l++)
                            dst[y++] = dl * ((src[q + half + l] >> shift) & 3) - ml;
                    }
                }
            }
        }
    }

    /// <summary>Q3_K block (110 bytes): hmask[32], qs[64], scales[12] (6-bit), d (f16).</summary>
    public static void DequantizeQ3_K(ReadOnlySpan<byte> src, Span<float> dst, int numRows, int rowElements)
    {
        const int qk = 256;
        const int blockSizeBytes = 110;
        var blocksPerRow = rowElements / qk;
        Span<sbyte> scales = stackalloc sbyte[16];

        for (var blk = 0; blk < numRows * blocksPerRow; blk++)
        {
            var off = blk * blockSizeBytes;
            var y = blk * qk;
            var d = HalfHelper.HalfToFloat(src, off + 108);
            UnpackQ3KScales(src.Slice(off + 96, 12), scales);

            var scaleIdx = 0;
            var mask = 1;
            for (var n = 0; n < qk; n += 128)
            {
                var q = off + 32 + n / 4;
                for (var shift = 0; shift < 8; shift += 2)
                {
                    for (var half = 0; half < 32; half += 16)
                    {
                        var dl = d * (scales[scaleIdx++] - 32);
                        for (var l = 0; l < 16; l++)
                        {
                            var low = (src[q + half + l] >> shift) & 3;
                            var high = (src[off + half + l] & mask) != 0 ? 0 : 4;
                            dst[y++] = dl * (low - high);
                        }
                    }

                    mask <<= 1;
                }
            }
        }
    }

    /// <summary>Q4_K block (144 bytes): d (f16), dmin (f16), scales[12] (6-bit scale/min pairs), qs[128].</summary>
    public static void DequantizeQ4_K(ReadOnlySpan<byte> src, Span<float> dst, int numRows, int rowElements)
    {
        const int qk = 256;
        const int blockSizeBytes = 144;
        var blocksPerRow = rowElements / qk;

        for (var blk = 0; blk < numRows * blocksPerRow; blk++)
        {
            var off = blk * blockSizeBytes;
            var y = blk * qk;
            var d = HalfHelper.HalfToFloat(src, off);
            var min = HalfHelper.HalfToFloat(src, off + 2);
            var scales = src.Slice(off + 4, 12);

            for (int j = 0, scaleIdx = 0; j < qk; j += 64, scaleIdx += 2)
            {
                var q = off + 16 + j / 2;
                GetScaleMinK4(scaleIdx, scales, out var sc1, out var m1);
                GetScaleMinK4(scaleIdx + 1, scales, out var sc2, out var m2);
                float d1 = d * sc1, min1 = min * m1, d2 = d * sc2, min2 = min * m2;
                for (var l = 0; l < 32; l++) dst[y++] = d1 * (src[q + l] & 0xF) - min1;
                for (var l = 0; l < 32; l++) dst[y++] = d2 * (src[q + l] >> 4) - min2;
            }
        }
    }

    /// <summary>Q5_K block (176 bytes): d (f16), dmin (f16), scales[12], qh[32], qs[128].</summary>
    public static void DequantizeQ5_K(ReadOnlySpan<byte> src, Span<float> dst, int numRows, int rowElements)
    {
        const int qk = 256;
        const int blockSizeBytes = 176;
        var blocksPerRow = rowElements / qk;

        for (var blk = 0; blk < numRows * blocksPerRow; blk++)
        {
            var off = blk * blockSizeBytes;
            var y = blk * qk;
            var d = HalfHelper.HalfToFloat(src, off);
            var min = HalfHelper.HalfToFloat(src, off + 2);
            var scales = src.Slice(off + 4, 12);
            var qh = off + 16;
            int u1 = 1, u2 = 2;

            for (int j = 0, scaleIdx = 0; j < qk; j += 64, scaleIdx += 2)
            {
                var ql = off + 48 + j / 2;
                GetScaleMinK4(scaleIdx, scales, out var sc1, out var m1);
                GetScaleMinK4(scaleIdx + 1, scales, out var sc2, out var m2);
                float d1 = d * sc1, min1 = min * m1, d2 = d * sc2, min2 = min * m2;
                for (var l = 0; l < 32; l++)
                    dst[y++] = d1 * ((src[ql + l] & 0xF) + ((src[qh + l] & u1) != 0 ? 16 : 0)) - min1;
                for (var l = 0; l < 32; l++)
                    dst[y++] = d2 * ((src[ql + l] >> 4) + ((src[qh + l] & u2) != 0 ? 16 : 0)) - min2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    }

    /// <summary>Decodes the j-th 6-bit (scale, min) pair of a Q4_K/Q5_K block (ggml get_scale_min_k4).</summary>
    private static void GetScaleMinK4(int j, ReadOnlySpan<byte> q, out int scale, out int min)
    {
        if (j < 4)
        {
            scale = q[j] & 63;
            min = q[j + 4] & 63;
        }
        else
        {
            scale = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
            min = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        }
    }

    /// <summary>Unpacks the twelve bytes of Q3_K scales into sixteen 6-bit values (still offset by 32).</summary>
    private static void UnpackQ3KScales(ReadOnlySpan<byte> packed, Span<sbyte> scales)
    {
        const uint kmask1 = 0x03030303;
        const uint kmask2 = 0x0f0f0f0f;
        var aux0 = BinaryPrimitives.ReadUInt32LittleEndian(packed);
        var aux1 = BinaryPrimitives.ReadUInt32LittleEndian(packed[4..]);
        var tmp = BinaryPrimitives.ReadUInt32LittleEndian(packed[8..]);

        Span<uint> aux = stackalloc uint[4];
        aux[0] = (aux0 & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux1 & kmask2) | (((tmp >> 2) & kmask1) << 4);
        aux[2] = ((aux0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        MemoryMarshal.Cast<uint, sbyte>(aux).CopyTo(scales);
    }

    public static void DequantizeQ6_K(ReadOnlySpan<byte> src, Span<float> dst, int numRows, int rowElements)
    {
        const int qk = 256;
        const int blockSizeBytes = 210;
        var blocksPerRow = rowElements / qk;

        for (var r = 0; r < numRows; r++)
        {
            var rowOffset = r * blocksPerRow * blockSizeBytes;
            var dstOffset = r * rowElements;

            for (var b = 0; b < blocksPerRow; b++)
            {
                var off = rowOffset + b * blockSizeBytes;
                var d = HalfHelper.HalfToFloat(src, off + 208);

                for (var n = 0; n < qk; n += 128)
                {
                    var qlBase = off + n / 2;
                    var qhBase = off + 128 + n / 4;
                    var scBase = off + 192 + (n / 16);

                    for (var l = 0; l < 32; l++)
                    {
                        var isIdx = l / 16;

                        var q1 = ((src[qlBase + l] & 0xF) | (((src[qhBase + l] >> 0) & 3) << 4)) - 32;
                        var q2 = ((src[qlBase + l + 32] & 0xF) | (((src[qhBase + l] >> 2) & 3) << 4)) - 32;
                        var q3 = ((src[qlBase + l] >> 4) | (((src[qhBase + l] >> 4) & 3) << 4)) - 32;
                        var q4 = ((src[qlBase + l + 32] >> 4) | (((src[qhBase + l] >> 6) & 3) << 4)) - 32;

                        var sc0 = (sbyte)src[scBase + isIdx + 0];
                        var sc2 = (sbyte)src[scBase + isIdx + 2];
                        var sc4 = (sbyte)src[scBase + isIdx + 4];
                        var sc6 = (sbyte)src[scBase + isIdx + 6];

                        var dstBase = dstOffset + b * qk + n;
                        dst[dstBase + l] = d * sc0 * q1;
                        dst[dstBase + l + 32] = d * sc2 * q2;
                        dst[dstBase + l + 64] = d * sc4 * q3;
                        dst[dstBase + l + 96] = d * sc6 * q4;
                    }
                }
            }
        }
    }
}