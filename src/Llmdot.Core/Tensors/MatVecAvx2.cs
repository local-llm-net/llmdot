using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Llmdot.Loading;
using Llmdot.Tensors.Numeric;

namespace Llmdot.Tensors;

/// <summary>
/// AVX2/FMA matrix-vector kernels for Q4_0, Q5_0, Q8_0, Q4_K and Q6_K weights. Each weight block is
/// expanded to integers in registers and multiplied into the input without materializing
/// dequantized floats in memory; the arithmetic mirrors the scalar decoders in
/// <c>DequantizeK</c>/<c>DequantizeBlock</c>. Callers fall back to the portable kernels when
/// <see cref="IsSupported"/> is false.
/// </summary>
internal static unsafe class MatVecAvx2
{
    private const int BlockElements = 32;
    private const int SuperBlockElements = 256;

    public static bool IsSupported => Avx2.IsSupported && Fma.IsSupported;

    public static bool Handles(GgmlType type) =>
        type is GgmlType.Q4_0 or GgmlType.Q5_0 or GgmlType.Q8_0 or GgmlType.Q4_K or GgmlType.Q6_K;

    /// <summary>result[r] = dot(a, row r of b) for <paramref name="rows"/> consecutive weight rows.</summary>
    public static void MatVec(ReadOnlySpan<float> a, ReadOnlySpan<byte> b, Span<float> result, GgmlType type, int aCols, int rows)
    {
        var blocks = aCols / (type is GgmlType.Q4_K or GgmlType.Q6_K ? SuperBlockElements : BlockElements);
        var rowBytes = (int)TensorSize.ByteCount(type, (ulong)aCols);
        if (a.Length < aCols || b.Length < (long)rowBytes * rows || result.Length < rows)
            throw new ArgumentException("Matrix dimensions do not match the buffers.");

        fixed (float* aPtr = a)
        fixed (byte* bPtr = b)
        {
            for (var r = 0; r < rows; r++)
            {
                var row = bPtr + (long)r * rowBytes;
                result[r] = type switch
                {
                    GgmlType.Q4_0 => DotQ4_0(aPtr, row, blocks),
                    GgmlType.Q5_0 => DotQ5_0(aPtr, row, blocks),
                    GgmlType.Q4_K => DotQ4_K(aPtr, row, blocks),
                    GgmlType.Q6_K => DotQ6_K(aPtr, row, blocks),
                    _ => DotQ8_0(aPtr, row, blocks),
                };
            }
        }
    }

    // Block: f16 d, int8 qs[32]; w = d * q.
    private static float DotQ8_0(float* a, byte* row, int blocks)
    {
        var acc = Vector256<float>.Zero;
        for (var blk = 0; blk < blocks; blk++, row += 34, a += BlockElements)
        {
            var qs = (sbyte*)(row + 2);
            var sum = Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(qs)), Avx.LoadVector256(a));
            sum = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(qs + 8)), Avx.LoadVector256(a + 8), sum);
            sum = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(qs + 16)), Avx.LoadVector256(a + 16), sum);
            sum = Fma.MultiplyAdd(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(qs + 24)), Avx.LoadVector256(a + 24), sum);
            acc = Fma.MultiplyAdd(sum, Vector256.Create(Scale(row)), acc);
        }

        return HorizontalSum(acc);
    }

    // Block: f16 d, uint8 qs[16]; element j is the low nibble of qs[j], element j + 16 the high
    // nibble; w = d * (q - 8).
    private static float DotQ4_0(float* a, byte* row, int blocks)
    {
        var acc = Vector256<float>.Zero;
        var offset = Vector256.Create(8f);
        var lowMask = Vector128.Create((byte)0x0F);
        for (var blk = 0; blk < blocks; blk++, row += 18, a += BlockElements)
        {
            var packed = Sse2.LoadVector128(row + 2);
            var low = Sse2.And(packed, lowMask);
            var high = Sse2.And(Sse2.ShiftRightLogical(packed.AsUInt16(), 4).AsByte(), lowMask);

            var sum = Avx.Multiply(Avx.Subtract(ToFloat(low), offset), Avx.LoadVector256(a));
            sum = Fma.MultiplyAdd(Avx.Subtract(ToFloat(Sse2.ShiftRightLogical128BitLane(low, 8)), offset), Avx.LoadVector256(a + 8), sum);
            sum = Fma.MultiplyAdd(Avx.Subtract(ToFloat(high), offset), Avx.LoadVector256(a + 16), sum);
            sum = Fma.MultiplyAdd(Avx.Subtract(ToFloat(Sse2.ShiftRightLogical128BitLane(high, 8)), offset), Avx.LoadVector256(a + 24), sum);
            acc = Fma.MultiplyAdd(sum, Vector256.Create(Scale(row)), acc);
        }

        return HorizontalSum(acc);
    }

    // Block: f16 d, uint32 qh, uint8 qs[16]; element e has low bits from the nibbles as in Q4_0 and
    // bit 4 from bit e of qh; w = d * (q - 16).
    private static float DotQ5_0(float* a, byte* row, int blocks)
    {
        var acc = Vector256<float>.Zero;
        var offset = Vector256.Create(16f);
        var lowMask = Vector128.Create((byte)0x0F);
        var one = Vector256.Create(1u);
        var shifts0 = Vector256.Create(0u, 1, 2, 3, 4, 5, 6, 7);
        var shifts8 = Avx2.Add(shifts0, Vector256.Create(8u));
        var shifts16 = Avx2.Add(shifts0, Vector256.Create(16u));
        var shifts24 = Avx2.Add(shifts0, Vector256.Create(24u));

        for (var blk = 0; blk < blocks; blk++, row += 22, a += BlockElements)
        {
            var qh = Vector256.Create(Unsafe.ReadUnaligned<uint>(row + 2));
            var packed = Sse2.LoadVector128(row + 6);
            var low = Sse2.And(packed, lowMask);
            var high = Sse2.And(Sse2.ShiftRightLogical(packed.AsUInt16(), 4).AsByte(), lowMask);

            var sum = Avx.Multiply(Q5Values(low, qh, shifts0, one, offset), Avx.LoadVector256(a));
            sum = Fma.MultiplyAdd(Q5Values(Sse2.ShiftRightLogical128BitLane(low, 8), qh, shifts8, one, offset), Avx.LoadVector256(a + 8), sum);
            sum = Fma.MultiplyAdd(Q5Values(high, qh, shifts16, one, offset), Avx.LoadVector256(a + 16), sum);
            sum = Fma.MultiplyAdd(Q5Values(Sse2.ShiftRightLogical128BitLane(high, 8), qh, shifts24, one, offset), Avx.LoadVector256(a + 24), sum);
            acc = Fma.MultiplyAdd(sum, Vector256.Create(Scale(row)), acc);
        }

        return HorizontalSum(acc);
    }

    // Super-block (144 bytes): f16 d, f16 dmin, 12 bytes of packed 6-bit (scale, min) pairs, qs[128].
    // Each 64-element group j uses 32 bytes of qs: low nibbles with pair 2j, high nibbles with pair
    // 2j + 1; w = d * scale * q - dmin * min, so dot = d*scale*sum(q*a) - dmin*min*sum(a).
    private static float DotQ4_K(float* a, byte* row, int blocks)
    {
        var acc = Vector256<float>.Zero;
        var lowMask = Vector128.Create((byte)0x0F);
        for (var blk = 0; blk < blocks; blk++, row += 144)
        {
            var d = Scale(row);
            var dmin = Scale(row + 2);
            var scales = row + 4;
            var qs = row + 16;

            for (var group = 0; group < 4; group++, qs += 32, a += 64)
            {
                GetScaleMinK4(2 * group, scales, out var sc1, out var m1);
                GetScaleMinK4(2 * group + 1, scales, out var sc2, out var m2);

                var packed0 = Sse2.LoadVector128(qs);
                var packed1 = Sse2.LoadVector128(qs + 16);
                var low0 = Sse2.And(packed0, lowMask);
                var low1 = Sse2.And(packed1, lowMask);
                var high0 = Sse2.And(Sse2.ShiftRightLogical(packed0.AsUInt16(), 4).AsByte(), lowMask);
                var high1 = Sse2.And(Sse2.ShiftRightLogical(packed1.AsUInt16(), 4).AsByte(), lowMask);

                var a0 = Avx.LoadVector256(a);
                var a1 = Avx.LoadVector256(a + 8);
                var a2 = Avx.LoadVector256(a + 16);
                var a3 = Avx.LoadVector256(a + 24);
                var lowDot = Avx.Multiply(ToFloat(low0), a0);
                lowDot = Fma.MultiplyAdd(ToFloat(Sse2.ShiftRightLogical128BitLane(low0, 8)), a1, lowDot);
                lowDot = Fma.MultiplyAdd(ToFloat(low1), a2, lowDot);
                lowDot = Fma.MultiplyAdd(ToFloat(Sse2.ShiftRightLogical128BitLane(low1, 8)), a3, lowDot);
                var lowSum = Avx.Add(Avx.Add(a0, a1), Avx.Add(a2, a3));

                var a4 = Avx.LoadVector256(a + 32);
                var a5 = Avx.LoadVector256(a + 40);
                var a6 = Avx.LoadVector256(a + 48);
                var a7 = Avx.LoadVector256(a + 56);
                var highDot = Avx.Multiply(ToFloat(high0), a4);
                highDot = Fma.MultiplyAdd(ToFloat(Sse2.ShiftRightLogical128BitLane(high0, 8)), a5, highDot);
                highDot = Fma.MultiplyAdd(ToFloat(high1), a6, highDot);
                highDot = Fma.MultiplyAdd(ToFloat(Sse2.ShiftRightLogical128BitLane(high1, 8)), a7, highDot);
                var highSum = Avx.Add(Avx.Add(a4, a5), Avx.Add(a6, a7));

                acc = Fma.MultiplyAdd(lowDot, Vector256.Create(d * sc1), acc);
                acc = Fma.MultiplyAdd(lowSum, Vector256.Create(-dmin * m1), acc);
                acc = Fma.MultiplyAdd(highDot, Vector256.Create(d * sc2), acc);
                acc = Fma.MultiplyAdd(highSum, Vector256.Create(-dmin * m2), acc);
            }
        }

        return HorizontalSum(acc);
    }

    // Super-block (210 bytes): ql[128], qh[64], int8 scales[16], f16 d. Each 128-element half n uses
    // ql[64n..], qh[32n..], scales[8n..]; for l in 0..31 the four values at l, l+32, l+64, l+96 take
    // their low 4 bits from ql[l] / ql[l+32] (low/high nibble) and their top 2 bits from qh[l];
    // w = d * scale * (q - 32).
    private static float DotQ6_K(float* a, byte* row, int blocks)
    {
        var acc = Vector256<float>.Zero;
        var mask4 = Vector256.Create(0x0F);
        var mask2 = Vector256.Create(0x03);
        var offset = Vector256.Create(32f);
        for (var blk = 0; blk < blocks; blk++, row += 210)
        {
            var d = Scale(row + 208);
            var scales = (sbyte*)(row + 192);

            for (var half = 0; half < 2; half++, a += 128)
            {
                var ql = row + 64 * half;
                var qh = row + 128 + 32 * half;
                var sc = scales + 8 * half;

                for (var l = 0; l < 32; l += 8)
                {
                    var lowA = Avx2.ConvertToVector256Int32(ql + l);
                    var lowB = Avx2.ConvertToVector256Int32(ql + l + 32);
                    var high = Avx2.ConvertToVector256Int32(qh + l);
                    var scaleIdx = l / 16;

                    var q1 = Avx2.Or(Avx2.And(lowA, mask4), Avx2.ShiftLeftLogical(Avx2.And(high, mask2), 4));
                    var q2 = Avx2.Or(Avx2.And(lowB, mask4), Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(high, 2), mask2), 4));
                    var q3 = Avx2.Or(Avx2.ShiftRightLogical(lowA, 4), Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogical(high, 4), mask2), 4));
                    var q4 = Avx2.Or(Avx2.ShiftRightLogical(lowB, 4), Avx2.ShiftLeftLogical(Avx2.ShiftRightLogical(high, 6), 4));

                    var p1 = Avx.Multiply(Avx.Subtract(Avx.ConvertToVector256Single(q1), offset), Avx.LoadVector256(a + l));
                    var p2 = Avx.Multiply(Avx.Subtract(Avx.ConvertToVector256Single(q2), offset), Avx.LoadVector256(a + l + 32));
                    var p3 = Avx.Multiply(Avx.Subtract(Avx.ConvertToVector256Single(q3), offset), Avx.LoadVector256(a + l + 64));
                    var p4 = Avx.Multiply(Avx.Subtract(Avx.ConvertToVector256Single(q4), offset), Avx.LoadVector256(a + l + 96));

                    acc = Fma.MultiplyAdd(p1, Vector256.Create(d * sc[scaleIdx]), acc);
                    acc = Fma.MultiplyAdd(p2, Vector256.Create(d * sc[scaleIdx + 2]), acc);
                    acc = Fma.MultiplyAdd(p3, Vector256.Create(d * sc[scaleIdx + 4]), acc);
                    acc = Fma.MultiplyAdd(p4, Vector256.Create(d * sc[scaleIdx + 6]), acc);
                }
            }
        }

        return HorizontalSum(acc);
    }

    /// <summary>The j-th 6-bit (scale, min) pair of a Q4_K/Q5_K block (ggml get_scale_min_k4).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void GetScaleMinK4(int j, byte* q, out int scale, out int min)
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

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Q5Values(Vector128<byte> nibbles, Vector256<uint> qh, Vector256<uint> shifts, Vector256<uint> one, Vector256<float> offset)
    {
        var highBits = Avx2.ShiftLeftLogical(Avx2.And(Avx2.ShiftRightLogicalVariable(qh, shifts), one), 4);
        var values = Avx2.Or(Avx2.ConvertToVector256Int32(nibbles), highBits.AsInt32());
        return Avx.Subtract(Avx.ConvertToVector256Single(values), offset);
    }

    /// <summary>Zero-extends the low eight bytes to floats.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> ToFloat(Vector128<byte> bytes) =>
        Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(bytes));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Scale(byte* block) => HalfHelper.HalfToFloat(Unsafe.ReadUnaligned<ushort>(block));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float HorizontalSum(Vector256<float> v)
    {
        var sum = Sse.Add(v.GetLower(), v.GetUpper());
        sum = Sse.Add(sum, Sse.MoveHighToLow(sum, sum));
        sum = Sse.AddScalar(sum, Sse.Shuffle(sum, sum, 0x55));
        return sum.ToScalar();
    }
}
