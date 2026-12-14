using Llmdot.Inference;
using Llmdot.Tokenization;
using Xunit;

namespace Llmdot.Core.Tests.Inference;

public class ChatSessionPromptTests
{
    private static BpeTokenizer CreateTokenizer(bool addBos) => new(new TokenizerData
    {
        Model = TokenizerModel.SentencePiece,
        Tokens = ["<unk>", "<s>", "</s>", "▁", "▁h", "▁hi", "h", "i"],
        TokenTypes = [2, 3, 3, 1, 1, 1, 1, 1],
        Scores = [0f, 0f, 0f, -3f, -2f, -1f, -3f, -3f],
        BosTokenId = 1,
        EosTokenId = 2,
        AddBosToken = addBos,
    });

    [Fact]
    public void EncodePrompt_AddsBosWhenModelRequestsIt()
    {
        Assert.Equal(new[] { 1, 5 }, ChatSession.EncodePrompt(CreateTokenizer(addBos: true), "hi"));
    }

    [Fact]
    public void EncodePrompt_DoesNotDuplicateBosEmittedByTemplate()
    {
        Assert.Equal(new[] { 1, 5 }, ChatSession.EncodePrompt(CreateTokenizer(addBos: true), "<s>hi"));
    }

    [Fact]
    public void EncodePrompt_OmitsBosWhenModelDoesNotWantIt()
    {
        Assert.Equal(new[] { 5 }, ChatSession.EncodePrompt(CreateTokenizer(addBos: false), "hi"));
    }
}
