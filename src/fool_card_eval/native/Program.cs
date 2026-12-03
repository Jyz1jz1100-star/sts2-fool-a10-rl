using System.Runtime.CompilerServices;
using System.Text.Json;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.CardPools;
using Sts2Headless;

var stdout = Console.Out;
Console.SetOut(Console.Error);
GameAssemblies.Register();
Entry.Run(args, stdout);

static class Entry
{
    [MethodImpl(MethodImplOptions.NoInlining)]
    public static void Run(string[] args, TextWriter stdout)
    {
        if (args is ["catalog", var vocab])
        {
            Bootstrap.Language = "zhs";
            Bootstrap.Init();
            Vocab.Load(vocab);
            var main = ModelDb.CardPool<FoolCardPool>().AllCards.ToArray();
            var tarot = TarotCards.All;
            CardModel[] generated = { ModelDb.Card<MegaCrit.Sts2.Core.Models.Cards.Joy>(),
                ModelDb.Card<MegaCrit.Sts2.Core.Models.Cards.Sadness>(),
                ModelDb.Card<MegaCrit.Sts2.Core.Models.Cards.TheShot>() };
            var rows = main.Select(c => Render(c, "main"))
                .Concat(tarot.Select(c => Render(c, "token_tarot")))
                .Concat(generated.Select(c => Render(c, "generated")));
            stdout.WriteLine(JsonSerializer.Serialize(rows));
            return;
        }
        if (args is not ["serve"]) throw new ArgumentException("Expected serve or catalog <vocab>");
        AppContext.SetData("Sts2NoDownsideRelics", Entry.Required("FOOL_EVAL_NO_DOWNSIDE_RELICS"));
        Bootstrap.Init();
        Vocab.Load(Required("FOOL_EVAL_VOCAB"));
        NativeTelemetry.Install();
        Server.Run();
    }

    static object Render(CardModel c, string pool)
    {
        var (baseText, baseError) = Description(c.ToMutable());
        string? upgradedText = null, upgradeError = null;
        if (c.MaxUpgradeLevel > 0)
        {
            try
            {
                var up = c.ToMutable();
                up.UpgradeInternal();
                up.FinalizeUpgradeInternal();
                (upgradedText, upgradeError) = Description(up);
            }
            catch (Exception e) { upgradeError = e.GetBaseException().Message; }
        }
        return new { card_id = c.Id.Entry, pool_type = pool, desc_base_zhs = baseText,
            desc_upgraded_zhs = upgradedText, base_error = baseError, upgrade_error = upgradeError,
            multiplayer_constraint = c.MultiplayerConstraint.ToString(), vocab_index = Vocab.Id(c),
            portrait = c.PortraitPath, beta_portrait = c.BetaPortraitPath };
    }

    static (string?, string?) Description(CardModel card)
    {
        try { return (card.GetDescriptionForPile(PileType.None), null); }
        catch (Exception e) { return (null, e.GetBaseException().Message); }
    }

    public static string Required(string key) => Environment.GetEnvironmentVariable(key)
        ?? throw new InvalidOperationException($"Missing {key}");
}

namespace Sts2Headless
{
    public static class VirtualFs
    {
        public static string ResDir => Path.Combine(GameAssemblies.Dir, "res");
        public static string UserDir { get; } = Entry.Required("FOOL_EVAL_ENGINE_USER");

        public static string Map(string path)
        {
            if (path.StartsWith("res://")) return Path.Combine(ResDir, path["res://".Length..]);
            if (path.StartsWith("user://")) return Path.Combine(UserDir, path["user://".Length..]);
            return path;
        }
    }
}
