using Llmdot.Cli;
using Llmdot.Cli.Commands;

CliOutput.EnsureUtf8();

using var cts = new CancellationTokenSource();
Console.CancelKeyPress += (_, e) =>
{
    e.Cancel = true;
    cts.Cancel();
};

return await CliRunner.RunAsync(args, cts.Token);

internal static class CliRunner
{
    internal static async Task<int> RunAsync(string[] args, CancellationToken cancellationToken)
    {
        if (args.Length == 0)
        {
            PrintUsage();
            return 1;
        }

        var command = args[0];

        return command switch
        {
            "info" => RunInfo(args),
            "chat" => await RunChatAsync(args, cancellationToken),
            "complete" => await RunCompleteAsync(args, cancellationToken),
            "--help" or "-h" => PrintUsageReturn(),
            _ => PrintUnknownCommand(command),
        };
    }

    private static int RunInfo(string[] args)
    {
        if (args.Length < 2)
        {
            return PrintMissingArgument("info", "<model.gguf>", "Usage: llmdot info <model.gguf>");
        }
        if (args.Length > 2)
        {
            CliOutput.WriteError($"Unexpected argument '{args[2]}'. Usage: llmdot info <model.gguf>");
            return 1;
        }
        return InfoCommand.Run(args[1]);
    }

    private static async Task<int> RunChatAsync(string[] args, CancellationToken cancellationToken)
    {
        if (args.Length < 2)
        {
            return PrintMissingArgument("chat", "<model.gguf>", "Usage: llmdot chat <model.gguf> [prompt] [options]");
        }

        var hasPrompt = args.Length >= 3 && !args[2].StartsWith("--", StringComparison.Ordinal);
        var prompt = hasPrompt ? args[2] : null;
        var optionArgs = hasPrompt ? args[3..] : args[2..];

        if (!CommandOptions.TryParse(optionArgs, out var options, out var error))
        {
            CliOutput.WriteError(error!);
            return 1;
        }

        return await ChatCommand.RunAsync(args[1], prompt, options, cancellationToken);
    }

    private static async Task<int> RunCompleteAsync(string[] args, CancellationToken cancellationToken)
    {
        if (args.Length < 2)
        {
            return PrintMissingArgument("complete", "<model.gguf>", "Usage: llmdot complete <model.gguf> <prompt> [options]");
        }
        if (args.Length < 3)
        {
            return PrintMissingArgument("complete", "<prompt>", "Usage: llmdot complete <model.gguf> <prompt> [options]");
        }
        if (args[2].StartsWith("--", StringComparison.Ordinal))
        {
            CliOutput.WriteError(
                $"Unexpected option '{args[2]}' where <prompt> was expected. " +
                "Put options after the prompt or quote it, e.g.: llmdot complete <model.gguf> \"<prompt>\" [options]");
            return 1;
        }

        if (!CommandOptions.TryParse(args[3..], out var options, out var error))
        {
            CliOutput.WriteError(error!);
            return 1;
        }

        return await CompleteCommand.RunAsync(args[1], args[2], options, cancellationToken);
    }

    private static int PrintMissingArgument(string command, string argument, string usage)
    {
        CliOutput.WriteError($"Missing required argument {argument} for '{command}'. {usage}");
        return 1;
    }

    private static void PrintUsage()
    {
        Console.WriteLine("Usage: llmdot <command> [options]");
        Console.WriteLine();
        Console.WriteLine("Commands:");
        Console.WriteLine("  info <model.gguf>                          Show model metadata");
        Console.WriteLine("  chat <model.gguf> [prompt] [options]       Interactive or one-shot chat");
        Console.WriteLine("  complete <model.gguf> <prompt> [options]   Raw text completion");
        Console.WriteLine();
        Console.WriteLine("Options:");
        Console.WriteLine("  --max-tokens N        Maximum tokens to generate (default: 256)");
        Console.WriteLine("  --temperature F       Sampling temperature (default: 0.8, 0=greedy)");
        Console.WriteLine("  --top-k N             Top-K sampling (default: 40)");
        Console.WriteLine("  --top-p F             Top-P/nucleus sampling (default: 0.95)");
        Console.WriteLine("  --repeat-penalty F    Repeat penalty (default: 1.1)");
        Console.WriteLine("  --seed N              Random seed (-1=random, default: -1)");
    }

    private static int PrintUsageReturn() { PrintUsage(); return 0; }

    private static int PrintUnknownCommand(string cmd)
    {
        CliOutput.WriteError($"Unknown command: '{cmd}'. Run 'llmdot --help' for usage.");
        return 1;
    }
}
