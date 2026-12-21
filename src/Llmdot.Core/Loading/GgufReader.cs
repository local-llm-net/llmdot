using System.Buffers.Binary;
using System.Text;

namespace Llmdot.Loading;

internal sealed class GgufReader
{
    private const int MaxArrayNesting = 32;
    private const ulong MaxMetadataCount = 1_000_000;
    private const ulong MaxTensorCount = 1_000_000;
    private const ulong MaxArrayElements = 1_000_000;
    private const uint MaxDimensions = 16;
    private const int InitialCapacity = 1024;

    public static GgufModel Read(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);

        using var reader = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true);

        var magicBytes = reader.ReadBytes(4);
        if (magicBytes.Length < 4 || magicBytes[0] != 'G' || magicBytes[1] != 'G' || magicBytes[2] != 'U' || magicBytes[3] != 'F')
            throw new InvalidDataException("Invalid GGUF magic. Expected 'GGUF'.");

        var version = reader.ReadUInt32LittleEndian();
        if (version < GgufConstants.MinimumVersion)
            throw new InvalidDataException($"Unsupported GGUF version: {version}. Minimum supported: {GgufConstants.MinimumVersion}.");

        var tensorCount = reader.ReadUInt64LittleEndian();
        var metadataKvCount = reader.ReadUInt64LittleEndian();

        var metadata = ReadMetadata(reader, metadataKvCount);
        var tensorInfos = ReadTensorInfos(reader, tensorCount);

        var alignment = 32u;
        if (metadata.TryGetValue("general.alignment", out var alignmentValue))
        {
            if (alignmentValue is null || alignmentValue.Value is not uint value || value == 0 || (value & (value - 1)) != 0)
                throw new InvalidDataException(
                    $"Invalid general.alignment: {alignmentValue?.Value}. Expected a non-zero power of two.");
            alignment = value;
        }

        var tensorDataOffset = (ulong)stream.Position;
        var padding = (alignment - (tensorDataOffset % alignment)) % alignment;
        tensorDataOffset += padding;

        return new GgufModel
        {
            Version = version,
            TensorCount = tensorCount,
            MetadataKvCount = metadataKvCount,
            Metadata = metadata,
            TensorInfos = tensorInfos,
            TensorDataOffset = tensorDataOffset,
        };
    }

    private static GgufMetadata ReadMetadata(BinaryReader reader, ulong count)
    {
        if (count > MaxMetadataCount)
            throw new InvalidDataException(
                $"GGUF metadata count {count} exceeds the supported limit of {MaxMetadataCount}.");

        var remaining = RemainingBytes(reader.BaseStream);
        // A metadata entry needs at least the 8-byte key length and the 4-byte value type.
        if (count > remaining / 12)
            throw new InvalidDataException(
                $"GGUF metadata count {count} exceeds the remaining stream length ({remaining} bytes).");

        var values = new Dictionary<string, GgufMetadataValue>((int)Math.Min(count, InitialCapacity));

        for (ulong i = 0; i < count; i++)
        {
            var key = ReadGgufString(reader);
            var valueType = (GgufValueType)reader.ReadUInt32LittleEndian();
            var value = ReadMetadataValue(reader, valueType, 0);
            values[key] = new GgufMetadataValue { Type = valueType, Value = value };
        }

        return new GgufMetadata(values);
    }

    private static object ReadMetadataValue(BinaryReader reader, GgufValueType type, int arrayDepth) => type switch
    {
        GgufValueType.UInt8 => reader.ReadByte(),
        GgufValueType.Int8 => reader.ReadSByte(),
        GgufValueType.UInt16 => reader.ReadUInt16LittleEndian(),
        GgufValueType.Int16 => reader.ReadInt16LittleEndian(),
        GgufValueType.UInt32 => reader.ReadUInt32LittleEndian(),
        GgufValueType.Int32 => reader.ReadInt32LittleEndian(),
        GgufValueType.Float32 => reader.ReadSingleLittleEndian(),
        GgufValueType.Bool => reader.ReadByte() != 0,
        GgufValueType.String => ReadGgufString(reader),
        GgufValueType.UInt64 => reader.ReadUInt64LittleEndian(),
        GgufValueType.Int64 => reader.ReadInt64LittleEndian(),
        GgufValueType.Float64 => reader.ReadDoubleLittleEndian(),
        GgufValueType.Array => ReadGgufArray(reader, arrayDepth + 1),
        _ => throw new InvalidDataException($"Unsupported GGUF value type: {type}"),
    };

    private static string ReadGgufString(BinaryReader reader)
    {
        var length = reader.ReadUInt64LittleEndian();
        if (length > int.MaxValue)
            throw new InvalidDataException($"GGUF string length {length} exceeds the supported limit.");

        var remaining = RemainingBytes(reader.BaseStream);
        if (length > remaining)
            throw new InvalidDataException(
                $"GGUF string length {length} exceeds the remaining stream length ({remaining} bytes).");

        var bytes = ReadExact(reader, (int)length);
        return Encoding.UTF8.GetString(bytes);
    }

    private static object[] ReadGgufArray(BinaryReader reader, int arrayDepth)
    {
        if (arrayDepth > MaxArrayNesting)
            throw new InvalidDataException(
                $"GGUF array nesting exceeds the supported limit of {MaxArrayNesting}.");

        var elementType = (GgufValueType)reader.ReadUInt32LittleEndian();
        if (elementType is < GgufValueType.UInt8 or > GgufValueType.Float64)
            throw new InvalidDataException($"Unsupported GGUF array element type: {elementType}.");

        var count = reader.ReadUInt64LittleEndian();
        if (count > MaxArrayElements)
            throw new InvalidDataException(
                $"GGUF array length {count} exceeds the supported limit of {MaxArrayElements}.");

        var remaining = RemainingBytes(reader.BaseStream);
        var minimumElementSize = MinimumElementSize(elementType);
        if (count > remaining / minimumElementSize)
            throw new InvalidDataException(
                $"GGUF array length {count} exceeds the remaining stream length ({remaining} bytes).");

        var array = new object[(int)count];

        for (var i = 0; i < (int)count; i++)
        {
            array[i] = ReadMetadataValue(reader, elementType, arrayDepth);
        }

        return array;
    }

    private static List<GgufTensorInfo> ReadTensorInfos(BinaryReader reader, ulong count)
    {
        if (count > MaxTensorCount)
            throw new InvalidDataException(
                $"GGUF tensor count {count} exceeds the supported limit of {MaxTensorCount}.");

        var remaining = RemainingBytes(reader.BaseStream);
        // A tensor info needs at least the name length (8), nDimensions (4), type (4) and offset (8).
        if (count > remaining / 24)
            throw new InvalidDataException(
                $"GGUF tensor count {count} exceeds the remaining stream length ({remaining} bytes).");

        var infos = new List<GgufTensorInfo>((int)Math.Min(count, InitialCapacity));

        for (ulong i = 0; i < count; i++)
        {
            var name = ReadGgufString(reader);
            var nDimensions = reader.ReadUInt32LittleEndian();
            if (nDimensions > MaxDimensions)
                throw new InvalidDataException(
                    $"GGUF tensor '{name}' has {nDimensions} dimensions; the supported limit is {MaxDimensions}.");

            var remainingDimensions = RemainingBytes(reader.BaseStream);
            if (nDimensions > remainingDimensions / 8)
                throw new InvalidDataException(
                    $"GGUF tensor '{name}' dimension count {nDimensions} exceeds the remaining stream length ({remainingDimensions} bytes).");

            var dimensions = new uint[nDimensions];
            for (var d = 0; d < nDimensions; d++)
                dimensions[d] = (uint)reader.ReadUInt64LittleEndian();

            var type = (GgmlType)reader.ReadUInt32LittleEndian();
            var offset = reader.ReadUInt64LittleEndian();

            var elementCount = dimensions.Length > 0
                ? dimensions.Aggregate(1u, (acc, dim) => acc * dim)
                : 0;

            infos.Add(new GgufTensorInfo
            {
                Name = name,
                Dimensions = dimensions,
                Type = type,
                Offset = offset,
                ElementCount = elementCount,
            });
        }

        return infos;
    }

    private static byte[] ReadExact(BinaryReader reader, int count)
    {
        var remaining = RemainingBytes(reader.BaseStream);
        if ((ulong)count > remaining)
            throw new EndOfStreamException(
                $"Unexpected end of GGUF stream: needed {count} bytes, {remaining} left.");

        var bytes = reader.ReadBytes(count);
        if (bytes.Length != count)
            throw new EndOfStreamException(
                $"Unexpected end of GGUF stream: needed {count} bytes, got {bytes.Length}.");

        return bytes;
    }

    private static ulong MinimumElementSize(GgufValueType type) => type switch
    {
        GgufValueType.UInt8 or GgufValueType.Int8 or GgufValueType.Bool => 1UL,
        GgufValueType.UInt16 or GgufValueType.Int16 => 2UL,
        GgufValueType.UInt32 or GgufValueType.Int32 or GgufValueType.Float32 => 4UL,
        GgufValueType.UInt64 or GgufValueType.Int64 or GgufValueType.Float64 or GgufValueType.String => 8UL,
        GgufValueType.Array => 12UL,
        _ => throw new InvalidDataException($"Unsupported GGUF array element type: {type}."),
    };

    private static ulong RemainingBytes(Stream stream)
    {
        if (!stream.CanSeek)
            return ulong.MaxValue;

        var remaining = stream.Length - stream.Position;
        return remaining <= 0 ? 0UL : (ulong)remaining;
    }
}

internal static class BinaryReaderExtensions
{
    public static ushort ReadUInt16LittleEndian(this BinaryReader reader) =>
        BinaryPrimitives.ReadUInt16LittleEndian(ReadExact(reader, 2));

    public static short ReadInt16LittleEndian(this BinaryReader reader) =>
        BinaryPrimitives.ReadInt16LittleEndian(ReadExact(reader, 2));

    public static uint ReadUInt32LittleEndian(this BinaryReader reader) =>
        BinaryPrimitives.ReadUInt32LittleEndian(ReadExact(reader, 4));

    public static int ReadInt32LittleEndian(this BinaryReader reader) =>
        BinaryPrimitives.ReadInt32LittleEndian(ReadExact(reader, 4));

    public static ulong ReadUInt64LittleEndian(this BinaryReader reader) =>
        BinaryPrimitives.ReadUInt64LittleEndian(ReadExact(reader, 8));

    public static long ReadInt64LittleEndian(this BinaryReader reader) =>
        BinaryPrimitives.ReadInt64LittleEndian(ReadExact(reader, 8));

    public static float ReadSingleLittleEndian(this BinaryReader reader) =>
        BinaryPrimitives.ReadSingleLittleEndian(ReadExact(reader, 4));

    public static double ReadDoubleLittleEndian(this BinaryReader reader) =>
        BinaryPrimitives.ReadDoubleLittleEndian(ReadExact(reader, 8));

    private static byte[] ReadExact(BinaryReader reader, int count)
    {
        var remaining = reader.BaseStream.CanSeek
            ? reader.BaseStream.Length - reader.BaseStream.Position
            : long.MaxValue;
        if (remaining < count)
            throw new EndOfStreamException(
                $"Unexpected end of GGUF stream: needed {count} bytes, {Math.Max(0, remaining)} left.");

        var bytes = reader.ReadBytes(count);
        if (bytes.Length != count)
            throw new EndOfStreamException(
                $"Unexpected end of GGUF stream: needed {count} bytes, got {bytes.Length}.");

        return bytes;
    }
}
