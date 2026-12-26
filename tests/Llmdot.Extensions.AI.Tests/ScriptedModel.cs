using System.Text;

namespace Llmdot.Extensions.AI.Tests;

/// <summary>
/// Writes a tiny GGUF model whose greedy output is always "abc" followed by EOS, so that generation can
/// be tested without downloading weights. It has no layers: each token is embedded as its own axis, and
/// the output matrix maps every token to the one that should follow it.
/// </summary>
internal sealed class ScriptedModel : IDisposable
{
    /// <summary>Tokens in the prompt for the user message "hi": BOS, "hi" and the assistant marker.</summary>
    public const int PromptTokenCount = 3;

    private const int UInt32Type = 4, Int32Type = 5, Float32Type = 6, BoolType = 7, StringType = 8, ArrayType = 9;
    private const int NormalToken = 1, ControlToken = 3;
    private const int Alignment = 32;

    private static readonly (string Text, int Type)[] Vocabulary =
    [
        ("<s>", ControlToken), ("</s>", ControlToken), ("<assistant>", ControlToken),
        ("h", NormalToken), ("i", NormalToken), ("hi", NormalToken),
        ("a", NormalToken), ("b", NormalToken), ("c", NormalToken),
    ];

    private static readonly (string Current, string Next)[] Script =
        [("<assistant>", "a"), ("a", "b"), ("b", "c"), ("c", "</s>")];

    public string Path { get; } = System.IO.Path.Combine(System.IO.Path.GetTempPath(), $"llmdot-{Guid.NewGuid():N}.gguf");

    public ScriptedModel(int contextLength = 64)
    {
        using var writer = new BinaryWriter(File.Create(Path), Encoding.UTF8);
        var size = Vocabulary.Length;

        (string Key, int Type, object Value)[] metadata =
        [
            ("general.architecture", StringType, "llama"),
            ("llama.embedding_length", UInt32Type, size),
            ("llama.block_count", UInt32Type, 0),
            ("llama.context_length", UInt32Type, contextLength),
            ("llama.feed_forward_length", UInt32Type, size),
            ("llama.attention.head_count", UInt32Type, 1),
            ("llama.attention.layer_norm_rms_epsilon", Float32Type, 1e-5f),
            ("tokenizer.ggml.model", StringType, "llama"),
            ("tokenizer.ggml.tokens", ArrayType, Vocabulary.Select(t => t.Text).ToArray()),
            ("tokenizer.ggml.token_type", ArrayType, Vocabulary.Select(t => t.Type).ToArray()),
            ("tokenizer.ggml.bos_token_id", UInt32Type, IdOf("<s>")),
            ("tokenizer.ggml.eos_token_id", UInt32Type, IdOf("</s>")),
            ("tokenizer.ggml.add_space_prefix", BoolType, false),
            ("tokenizer.chat_template", StringType, "{% for m in messages %}{{ m.content }}{% endfor %}<assistant>"),
        ];

        var identity = new float[size * size];
        for (var i = 0; i < size; i++)
            identity[i * size + i] = 1f;

        var transitions = new float[size * size];
        foreach (var (current, next) in Script)
            transitions[IdOf(next) * size + IdOf(current)] = 10f;

        (string Name, int[] Dimensions, float[] Data)[] tensors =
        [
            ("token_embd.weight", [size, size], identity),
            ("output_norm.weight", [size], Enumerable.Repeat(1f, size).ToArray()),
            ("output.weight", [size, size], transitions),
        ];

        writer.Write("GGUF"u8);
        writer.Write(3u);
        writer.Write((ulong)tensors.Length);
        writer.Write((ulong)metadata.Length);

        foreach (var (key, type, value) in metadata)
        {
            WriteString(writer, key);
            writer.Write((uint)type);
            WriteValue(writer, value);
        }

        var offset = 0;
        foreach (var (name, dimensions, data) in tensors)
        {
            WriteString(writer, name);
            writer.Write((uint)dimensions.Length);
            foreach (var dimension in dimensions)
                writer.Write((ulong)dimension);
            writer.Write(0u); // F32
            writer.Write((ulong)offset);
            offset = Align(offset + data.Length * sizeof(float));
        }

        foreach (var (_, _, data) in tensors)
        {
            writer.Flush();
            var position = (int)writer.BaseStream.Position;
            writer.Write(new byte[Align(position) - position]);
            foreach (var value in data)
                writer.Write(value);
        }
    }

    public void Dispose() => File.Delete(Path);

    private static int IdOf(string token) => Array.FindIndex(Vocabulary, t => t.Text == token);

    private static int Align(int position) => (position + Alignment - 1) / Alignment * Alignment;

    private static void WriteString(BinaryWriter writer, string value)
    {
        var bytes = Encoding.UTF8.GetBytes(value);
        writer.Write((ulong)bytes.Length);
        writer.Write(bytes);
    }

    private static void WriteValue(BinaryWriter writer, object value)
    {
        switch (value)
        {
            case string text:
                WriteString(writer, text);
                break;
            case int number:
                writer.Write(number);
                break;
            case float number:
                writer.Write(number);
                break;
            case bool flag:
                writer.Write(flag);
                break;
            case string[] items:
                writer.Write((uint)StringType);
                writer.Write((ulong)items.Length);
                foreach (var item in items)
                    WriteString(writer, item);
                break;
            case int[] items:
                writer.Write((uint)Int32Type);
                writer.Write((ulong)items.Length);
                foreach (var item in items)
                    writer.Write(item);
                break;
            default:
                throw new NotSupportedException($"Unsupported metadata value: {value.GetType()}");
        }
    }
}
