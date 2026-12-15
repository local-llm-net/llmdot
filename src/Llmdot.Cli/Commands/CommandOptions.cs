using System.Globalization;

namespace Llmdot.Cli.Commands;

internal sealed class CommandOptions
{
    public int MaxTokens { get; set; } = 256;
    public float Temperature { get; set; } = 0.8f;
    public int TopK { get; set; } = 40;
    public float TopP { get; set; } = 0.95f;
    public float RepeatPenalty { get; set; } = 1.1f;
    public int Seed { get; set; } = -1;

    public static CommandOptions Parse(string[] args)
    {
        if (!TryParse(args, out var options, out var error))
        {
            throw new ArgumentException(error, nameof(args));
        }
        return options;
    }

    public static bool TryParse(string[] args, out CommandOptions options, out string? error)
    {
        options = new CommandOptions();
        error = null;

        for (var i = 0; i < args.Length; i++)
        {
            var arg = args[i];
            switch (arg)
            {
                case "--max-tokens":
                    if (!TryReadInt(args, ref i, arg, out var maxTokens, out error)) return false;
                    options.MaxTokens = maxTokens;
                    break;
                case "--temperature":
                    if (!TryReadFloat(args, ref i, arg, out var temperature, out error)) return false;
                    options.Temperature = temperature;
                    break;
                case "--top-k":
                    if (!TryReadInt(args, ref i, arg, out var topK, out error)) return false;
                    options.TopK = topK;
                    break;
                case "--top-p":
                    if (!TryReadFloat(args, ref i, arg, out var topP, out error)) return false;
                    options.TopP = topP;
                    break;
                case "--repeat-penalty":
                    if (!TryReadFloat(args, ref i, arg, out var repeatPenalty, out error)) return false;
                    options.RepeatPenalty = repeatPenalty;
                    break;
                case "--seed":
                    if (!TryReadInt(args, ref i, arg, out var seed, out error)) return false;
                    options.Seed = seed;
                    break;
                default:
                    error = $"Unknown option '{arg}'. Run 'llmdot --help' for usage.";
                    return false;
            }
        }

        return true;
    }

    private static bool TryReadInt(string[] args, ref int index, string option, out int value, out string? error)
    {
        value = 0;
        if (index + 1 >= args.Length)
        {
            error = $"Option '{option}' requires an integer value.";
            return false;
        }

        var raw = args[++index];
        if (!int.TryParse(raw, NumberStyles.Integer, CultureInfo.InvariantCulture, out value))
        {
            error = $"Invalid value '{raw}' for option '{option}': expected an integer.";
            return false;
        }

        error = null;
        return true;
    }

    private static bool TryReadFloat(string[] args, ref int index, string option, out float value, out string? error)
    {
        value = 0;
        if (index + 1 >= args.Length)
        {
            error = $"Option '{option}' requires a numeric value.";
            return false;
        }

        var raw = args[++index];
        if (!float.TryParse(raw, NumberStyles.Float, CultureInfo.InvariantCulture, out value))
        {
            error = $"Invalid value '{raw}' for option '{option}': expected a number.";
            return false;
        }

        error = null;
        return true;
    }

    public Llmdot.Sampling.SamplingOptions ToSamplingOptions() => new()
    {
        TopK = TopK,
        TopP = TopP,
        Temperature = Temperature,
        RepeatPenalty = RepeatPenalty,
        Seed = Seed,
    };

    public Llmdot.Inference.GenerationOptions ToGenerationOptions() => new()
    {
        MaxTokens = MaxTokens,
        Sampling = ToSamplingOptions(),
    };
}
