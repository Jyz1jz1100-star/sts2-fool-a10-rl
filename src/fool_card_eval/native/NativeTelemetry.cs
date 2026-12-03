using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Combat.History;
using MegaCrit.Sts2.Core.Combat.History.Entries;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using Sts2Headless;

static class NativeTelemetry
{
    sealed record Instance(int Id);
    static readonly ConditionalWeakTable<CardModel, Instance> Instances = new();
    static int nextId;
    static readonly List<object[]> Events = new();
    static readonly ConditionalWeakTable<Observation, JsonObject> DecisionData = new();

    public static void Install()
    {
        var h = new Harmony("sts2.fool-card-eval");
        h.Patch(AccessTools.Method(typeof(CombatHistory), "Add"), postfix: Hook(nameof(RecordHistory)));
        h.Patch(AccessTools.Method(typeof(Observation), nameof(Observation.Build)), postfix: Hook(nameof(Observe)));
        h.Patch(AccessTools.Method(typeof(Observation), nameof(Observation.Serialize)), prefix: Hook(nameof(Attach)));
    }

    static HarmonyMethod Hook(string name) => new(AccessTools.Method(typeof(NativeTelemetry), name));
    static int Id(CardModel card) => Instances.GetValue(card, _ => new Instance(++nextId)).Id;

    static void RecordHistory(MegaCrit.Sts2.Core.Combat.ICombatState combatState, CombatHistoryEntry entry)
    {
        if (!combatState.IsLiveCombat()) return;
        switch (entry)
        {
            case CardDrawnEntry draw: Add("draw", draw.Card); break;
            case CardGeneratedEntry generated: Add("generated", generated.Card); break;
            case CardPlayStartedEntry play: Add("play", play.CardPlay.Card, play.CardPlay.IsAutoPlay); break;
            case PotionUsedEntry:
                Events.Add(new object[] { "potion", RunSession.State.CurrentActIndex + 1, RunSession.State.TotalFloor });
                break;
        }
    }

    static void Add(string kind, CardModel card, bool auto = false)
    {
        if (card.Owner == null) return;
        var s = RunSession.State;
        Events.Add(new object[] { kind, card.Id.Entry, card.CurrentUpgradeLevel, Id(card),
            s.CurrentActIndex + 1, s.TotalFloor, card.Owner.PlayerCombatState?.TurnNumber ?? 0, auto });
    }

    static void Observe(Decision d, Observation __result)
    {
        var s = RunSession.State;
        var playable = d.Choices.Where(c => c.Kind == ActionKind.PlayCard).Select(c => (CardModel)c.A!)
            .Distinct().Select(c => new object[] { c.Id.Entry, c.CurrentUpgradeLevel, Id(c) }).ToArray();
        var data = new JsonObject
        {
            ["context"] = d.Context,
            ["room"] = s.CurrentRoom?.RoomType.ToString(),
            ["encounter"] = (s.CurrentRoom as CombatRoom)?.Encounter.Id.Entry,
            ["turn"] = s.Players[0].PlayerCombatState?.TurnNumber,
            ["playable"] = JsonSerializer.SerializeToNode(playable),
            ["play_card_instances"] = JsonSerializer.SerializeToNode(d.Choices.Select(c =>
                c.Kind == ActionKind.PlayCard ? Id((CardModel)c.A!) : (int?)null)),
        };
        if (CombatManager.Instance.IsInProgress && s.Players[0].PlayerCombatState is { } pcs)
            data["hand_instances"] = JsonSerializer.SerializeToNode(pcs.Hand.Cards.Select(Id));
        if (d.Kind == DecisionKind.Shop)
        {
            var cards = d.Choices.Where(c => c.Kind == ActionKind.Buy).Select(c => c.A)
                .Concat(d.Locked.Select(c => c.Item1)).OfType<CardModel>().Distinct();
            data["shop_cards"] = JsonSerializer.SerializeToNode(
                cards.Select(c => new object[] { c.Id.Entry, Id(c) }));
        }
        if (d.Kind == DecisionKind.Rewards)
        {
            var groups = d.Choices.Select(c => c.A).OfType<CardReward>().Select(r =>
                new { cards = r.Cards.Select(c => new { card_id = c.Id.Entry,
                                                        upgrade = c.CurrentUpgradeLevel }) });
            data["reward_groups"] = JsonSerializer.SerializeToNode(groups);
        }
        if (d.Kind == DecisionKind.Shop || d.Kind == DecisionKind.GameOver)
        {
            data["deck"] = JsonSerializer.SerializeToNode(s.Players[0].Deck.Cards.Select(c =>
                new { card_id = c.Id.Entry, upgrade = c.CurrentUpgradeLevel }));
        }
        DecisionData.Add(__result, data);
    }

    static void Attach(Observation __instance)
    {
        if (!DecisionData.TryGetValue(__instance, out var data)) return;
        data["events"] = JsonSerializer.SerializeToNode(Events);
        Events.Clear();
        var extra = __instance.Extra == null ? new JsonObject() : JsonNode.Parse(__instance.Extra)!.AsObject();
        extra["fool_eval"] = data;
        __instance.Extra = extra.ToJsonString();
    }
}

