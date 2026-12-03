"""Build paired card rankings, episode callbacks, and archetype matchup data."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations

from .aggregate import mean, ratio
from .analyze_ab import ACTS, ARCHETYPES, FOCUS, THEMES, analyze_ab, write_csv
from .common import ASSETS, GAME, digest, read_json, rows, write_json
from .dual_batch import ARMS, GREEDY_DLL, OUT, approved_seeds, validate_row
from .dual_engine import DLL_HASH
from .dual_seeds import EP1

CATALOG = ASSETS / "catalog_v114.json"
BASELINE = EP1 / "summary/video_highlights.json"
KEY_ENCOUNTERS = ("AEONGLASS_BOSS", "QUEEN_BOSS", "TEST_SUBJECT_BOSS", "KAISER_CRAB_BOSS",
                  "THE_INSATIABLE_BOSS", "MECHA_KNIGHT_ELITE")
MIN_SEEDS = 10
ARCHETYPE_ZHS = dict(Arrow="箭矢", Melody="旋律", Sadness="悲伤", Tarot="塔罗", Hybrid="混搭")
SOFT_ZHS = dict(Arrow="重度箭矢组件", Melody="重度旋律组件", Sadness="重度悲伤组件", Tarot="含塔罗组件")


def paired_rows(paths, seeds, engine_hashes):
    by_arm = {}
    for arm, path, engine_sha in zip(ARMS, paths, engine_hashes, strict=True):
        cohort = {}
        for row in rows(path):
            seed = row["seed"]
            if seed in cohort:
                raise ValueError(f"Duplicate seed {seed} in {arm}")
            validate_row(row, seed, arm, engine_sha)
            cohort[seed] = row
        if list(cohort) != seeds:
            raise ValueError(f"Expected {len(seeds)} distinct seeds in preregistered order for {arm}, got {len(cohort)}")
        by_arm[arm] = cohort
    return by_arm


def run_metrics(games, cohort_size=None):
    results = [g["result"] for g in games]
    n = len(results)
    wins = sum(r["won"] for r in results)
    f48 = sum(r["floor"] >= 48 for r in results)
    f49 = sum(r["floor"] >= 49 for r in results)
    deaths = Counter(r["act"] for r in results if not r["won"])
    return dict(runs=n, wins=wins, win_rate=ratio(wins, n), average_floor=mean([r["floor"] for r in results]),
                share=ratio(n, cohort_size) if cohort_size is not None else None,
                f48_entries=f48, f48_reach_rate=ratio(f48, n), f48_passes=f49, f48_pass_rate=ratio(f49, f48),
                f49_entries=f49, f49_reach_rate=ratio(f49, n), f49_passes=wins, f49_pass_rate=ratio(wins, f49),
                deaths_by_act={f"act{a}": dict(deaths=deaths[a], share_of_runs=ratio(deaths[a], n),
                                               share_of_deaths=ratio(deaths[a], n - wins)) for a in ACTS},
                elapsed_worker_seconds=sum(g["elapsed_seconds"] for g in games))


def outcomes_by_seed(cohorts, seeds):
    paired = [(cohorts[ARMS[0]][seed], cohorts[ARMS[1]][seed]) for seed in seeds]
    gain, loss = [], []
    for a, b in paired:
        if a["result"]["won"] != b["result"]["won"]:
            (gain if b["result"]["won"] else loss).append(a["seed"])
    counts = dict(greedy_loss_to_search_win=len(gain), greedy_win_to_search_loss=len(loss),
                  net_wins=len(gain) - len(loss), win_rate_difference=ratio(len(gain) - len(loss), len(seeds)),
                  loss_to_win_seeds=gain, win_to_loss_seeds=loss)
    return paired, counts


def card_seed_index(cohort):
    out = defaultdict(dict)
    for seed, g in cohort.items():
        offered = defaultdict(Counter)
        for card in g["card_choices"]:
            offered[card["card_id"]].update(offers=card["offers"], picks=card["picks"])
        carried = set(g["carried_cards"]) | {c["card_id"] for c in g["final_deck"]}
        for card in offered.keys() | carried:
            count = offered[card]
            out[card][seed] = (count["picks"], count["offers"], int(card in carried and g["result"]["won"]),
                               int(card in carried))
    return out


def confidence_intervals(seed_counts, resample):
    import numpy as np

    sampled = resample @ np.asarray(seed_counts).reshape(len(seed_counts), 8)
    result = []
    for field in (0, 2):
        valid = (sampled[:, field + 1] > 0) & (sampled[:, field + 5] > 0)
        v = sampled[valid]
        if len(v) < len(sampled) * .95:
            result.append(None)
            continue
        delta = v[:, field + 4] / v[:, field + 5] - v[:, field] / v[:, field + 1]
        result.append(np.quantile(delta, (.025, .975)).tolist())
    return result


def rankings(cards, cohorts, paired, seeds):
    import numpy as np

    rng = np.random.default_rng(114200)
    weights = rng.multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), size=2000)
    indices = [card_seed_index(cohorts[arm]) for arm in ARMS]
    reference = [run_metrics(list(cohorts[arm].values()))["win_rate"] for arm in ARMS]
    lists = dict(consensus=[], expert=[], dropped=[])
    for card in cards:
        cid = card["card_id"]
        g, f = [card[arm] for arm in ARMS]
        game_counts = [i[cid] for i in indices]
        pick_gap = f["pick_rate"] - g["pick_rate"] if all(r["pick_rate"] is not None for r in (g, f)) else None
        win_gap = (f["carrying_win_rate"] - g["carrying_win_rate"]
                   if all(r["carrying_win_rate"] is not None for r in (g, f)) else None)
        offered_enough = min(g["offered_runs"], f["offered_runs"]) >= MIN_SEEDS
        carried_enough = min(g["carrying_runs"], f["carrying_runs"]) >= MIN_SEEDS
        pick_ci, win_ci = (None, None)
        if offered_enough or carried_enough:
            counts = [[*game_counts[0].get(seed, (0, 0, 0, 0)), *game_counts[1].get(seed, (0, 0, 0, 0))]
                      for seed in seeds]
            pick_ci, win_ci = confidence_intervals(counts, weights)
        evidence = card["head_to_head"] = dict(pick_rate_delta=pick_gap, carry_win_rate_delta=win_gap,
            pick_rate_ci95=pick_ci if offered_enough else None, carry_win_rate_ci95=win_ci if carried_enough else None)
        declined = [a["seed"] for a, b in paired if not a["result"]["won"] and b["result"]["won"]
                    and game_counts[0].get(a["seed"], (0,))[0] > 0
                    and game_counts[1].get(a["seed"], (0, 0, 0, 0))[3] == 0
                    and game_counts[1].get(a["seed"], (0, 0))[1] > 0]
        evidence["greedy_picked_search_offered_uncarried_loss_to_win_seeds"] = declined
        lifted = carried_enough and all(r["carrying_win_rate"] >= base + .05 for r, base in zip((g, f), reference))
        stable = offered_enough and min(g["pick_rate"], f["pick_rate"]) >= .20 and abs(pick_gap) <= .15
        info = dict(card_id=cid, name_zhs=card["name_zhs"], **evidence)
        if lifted and stable:
            lists["consensus"].append(dict(**info, score=min(g["carrying_win_rate"] - reference[0],
                                                            f["carrying_win_rate"] - reference[1])))
        if offered_enough and carried_enough and pick_gap >= .10 and win_gap >= .10 and (
                (pick_ci is not None and pick_ci[0] > 0) or (win_ci is not None and win_ci[0] > 0)):
            lists["expert"].append(dict(**info, score=(pick_gap + win_gap) / 2))
        high_greedy = g["offered_runs"] >= MIN_SEEDS and g["pick_rate"] >= .25
        dropped = offered_enough and pick_gap <= -.15 and pick_ci is not None and pick_ci[1] < 0
        bad_carry = g["carrying_runs"] >= MIN_SEEDS and g["carrying_win_rate"] <= reference[0] - .05
        if high_greedy and (dropped or (bad_carry and len(declined) >= 3)):
            lists["dropped"].append(dict(**info, score=max(0, -(pick_gap or 0)) + len(declined) / len(seeds),
                                         significant_pick_drop=dropped, lower_greedy_carry_win=bad_carry))
    return {key: sorted(values, key=lambda r: (-r["score"], r["card_id"])) for key, values in lists.items()}


def option_key(choice):
    return (choice["floor"], choice["source"],
            tuple(sorted((c["card_id"], c["upgrade"]) for c in choice["options"])))


def choices_diverged(a, b):
    by_offer = defaultdict(list)
    for choice in b["choice_trace"]:
        if choice["options"]:
            by_offer[option_key(choice)].append(choice)
    shared, only_greedy, matched = [], [], set()
    for c in a["choice_trace"]:
        same = by_offer.get(option_key(c)) if c["options"] else None
        if not same:
            if c["pick"]:
                only_greedy.append(c)
            continue
        d = same.pop(0)
        matched.add(id(d))
        if c["pick"] != d["pick"]:
            shared.append(dict(floor=c["floor"], act=c["act"], options=c["options"], greedy=c["pick"],
                               search=d["pick"], greedy_action=c["action"], search_action=d["action"]))
    return dict(same_floor_same_offer=shared, route_or_offer_differs={
        ARMS[0]: only_greedy, ARMS[1]: [c for c in b["choice_trace"] if id(c) not in matched and c["pick"]]},
        first_shared_offer_divergence=shared[0] if shared else None)


def scene_candidates(paired, limit=4):
    drama = []
    for a, b in paired:
        if a["result"]["won"] or not b["result"]["won"]:
            continue
        f = a["result"]["floor"]
        escape = next((r for r in b["encounter_history"] if r["floor"] == f
                       and r["encounter"] == a["result"]["terminal_encounter"] and r["outcome"] == "passed"), None)
        differences = choices_diverged(a, b)
        shared_before_death = sum(item["floor"] <= f for item in differences["same_floor_same_offer"])
        rank = (int(escape is not None), min(shared_before_death, 4), 49 - f, -f)
        drama.append((rank, a["seed"], dict(seed=a["seed"], same_encounter_pass=escape,
                                           key_choice_divergences=differences, greedy_death_floor=f)))
    return [row for _, _, row in sorted(drama, key=lambda r: (tuple(-i for i in r[0]), r[1]))[:limit]]


def encounter_names():
    localization = {lang: read_json(GAME / "res/localization" / lang / "encounters.json") for lang in ("eng", "zhs")}
    return {lang: {key.removesuffix(".title"): value for key, value in names.items() if key.endswith(".title")}
            for lang, names in localization.items()}


def matchups(games, names):
    encounters = defaultdict(Counter)
    for game in games:
        for entry in game["encounter_history"]:
            encounters[entry["encounter"], entry["room_type"]][entry["outcome"]] += 1
    for enemy in KEY_ENCOUNTERS:
        encounters[enemy, "Elite" if enemy.endswith("_ELITE") else "Boss"]
    return [dict(encounter=enemy, room_type=room, name_en=names["eng"].get(enemy), name_zhs=names["zhs"].get(enemy),
                 attempts=n.total(), kills=n["passed"], deaths=n["died"], pass_rate=ratio(n["passed"], n.total()))
            for (enemy, room), n in sorted(encounters.items())]


def core_combinations(games, tag, tags, catalog):
    single, pairs = Counter(), Counter()
    for game in games:
        thematic = sorted({c["card_id"] for c in game["final_deck"] if tag in tags.get(c["card_id"], ())
                           and catalog[c["card_id"]].get("rarity") not in {"Basic", "Curse", "Status"}})
        single.update(thematic)
        pairs.update(combinations(thematic, 2))
    return dict(core_cards=[dict(card_id=c, name_zhs=catalog[c]["name_zhs"], runs=n)
                            for c, n in sorted(single.items(), key=lambda item: (-item[1], item[0]))[:10]],
                core_card_pairs=[dict(cards=[dict(card_id=c, name_zhs=catalog[c]["name_zhs"]) for c in combo], runs=n)
                                 for combo, n in sorted(pairs.items(), key=lambda item: (-item[1], item[0]))[:10]])


def soft_member(game, profile, theme, tags):
    if theme != "Tarot":
        return profile["theme_copies"][theme] >= 3 and profile["affinity"][theme] >= .10
    return profile["theme_copies"][theme] >= 1 or any(
        "Tarot" in tags.get(c["card_id"], ()) and c["generated"] > 0 for c in game["combat_counts"])


def archetype_data(cohort, profiles, tags, catalog, names):
    groups = {}
    for method, labels in (("hard", ARCHETYPES), ("soft", THEMES)):
        metrics = []
        for label in labels:
            games = [g for g in cohort.values() if (profiles[g["seed"]]["archetype"] == label if method == "hard"
                     else soft_member(g, profiles[g["seed"]], label, tags))]
            rarity = {group: run_metrics([g for g in games if profiles[g["seed"]]["rarity_group"] == group])
                      for group in ("common_uncommon", "mid", "rare_heavy", "unknown")}
            high, low = rarity["rare_heavy"]["win_rate"], rarity["common_uncommon"]["win_rate"]
            name_zhs = (ARCHETYPE_ZHS if method == "hard" else SOFT_ZHS)[label]
            metrics.append(dict(archetype=label, archetype_zhs=name_zhs, **run_metrics(games, len(cohort)), rarity=rarity,
                                high_minus_low_win_rate=high - low if high is not None and low is not None else None,
                                boss_elite_matchups=matchups(games, names),
                                **core_combinations(games, label, tags, catalog)))
        groups[method] = metrics
    return groups


def ep2_csv(ep2):
    result = []
    fact = {r["card_id"]: r for r in ep2["episode1_factcheck"]}
    rankings_by_card = defaultdict(list)
    for label, values in ep2["brain_differences"].items():
        for r in values:
            rankings_by_card[r["card_id"]].append(label)
    for card in ep2["cards"]:
        row = {k: v for k, v in card.items() if k not in {*ARMS, "head_to_head"}}
        for arm in ARMS:
            for key, value in card[arm].items():
                if key == "acts":
                    for act, fields in value.items():
                        row.update({f"{arm}_{act}_{field}": x for field, x in fields.items()})
                elif key not in {"card_id", "name_zhs", "name_en", "pool_type", "rarity"}:
                    row[f"{arm}_{key}"] = value
        row.update(card["head_to_head"], brain_difference_groups=rankings_by_card[card["card_id"]],
                   episode1=fact.get(card["card_id"]))
        result.append(row)
    return result


def ep3_csv(ep3):
    output = []
    for arm, sections in ep3["arms"].items():
        for method, groups in sections.items():
            for group in groups:
                key = dict(arm=arm, classification=method, archetype=group["archetype"], archetype_zhs=group["archetype_zhs"])
                output.append(dict(section="group", **key, **{k: v for k, v in group.items()
                                                              if k not in {"archetype", "archetype_zhs", "boss_elite_matchups"}}))
                output.extend(dict(section="boss_elite", **key, **e) for e in group["boss_elite_matchups"])
    return output


def strongest_matchups(groups, overall):
    reference = {r["encounter"]: r["pass_rate"] for r in overall}
    candidates = defaultdict(list)
    for method, profiles in groups.items():
        for group in profiles:
            for result in group["boss_elite_matchups"]:
                base = reference[result["encounter"]]
                if result["attempts"] >= 5 and base is not None:
                    candidates[method, result["encounter"]].append(dict(
                        method=method, archetype=group["archetype"], archetype_zhs=group["archetype_zhs"], **result,
                        arm_pass_rate=base, pass_rate_lift=result["pass_rate"] - base))
    leaders = [max(rows, key=lambda r: (r["pass_rate"], r["attempts"], r["kills"])) for rows in candidates.values()]
    return sorted(leaders, key=lambda r: (-r["pass_rate_lift"], -r["attempts"], r["encounter"], r["method"]))


def build(out, *, smoke=False, replay=True):
    parent = out / "smoke" if smoke else out
    paths = [parent / arm / "telemetry.jsonl" for arm in ARMS]
    seeds = approved_seeds(out, smoke)
    cohorts = paired_rows(paths, seeds, [digest(out / GREEDY_DLL), DLL_HASH])
    paired, flips = outcomes_by_seed(cohorts, seeds)
    stats = [analyze_ab(None, [p], CATALOG, BASELINE, expected_runs=len(seeds), publish=False) for p in paths]
    card_index = [{r["card_id"]: r for r in ep2["cards"]} for ep2, _ in stats]
    cards = []
    for search_row in stats[1][0]["cards"]:
        cid = search_row["card_id"]
        fields = ("card_id", "name_zhs", "name_en", "pool_type", "rarity", "tier")
        cards.append({**{k: search_row[k] for k in fields}, **{arm: card_index[i][cid] for i, arm in enumerate(ARMS)}})
    if Counter(c["pool_type"] for c in cards) != {"main": 91, "token_tarot": 22, "generated": 3}:
        raise ValueError("Expected 91 main cards, 22 Tarot, and 3 generated cards")
    ranking = rankings(cards, cohorts, paired, seeds)
    metrics = {arm: run_metrics(list(cohort.values())) for arm, cohort in cohorts.items()}
    scenes = scene_candidates(paired)
    replay_errors = []
    analysis = parent / "analysis"
    analysis.mkdir(exist_ok=True)
    if replay and scenes:
        from .dual_replay import verify_scene
        from .runtime import InvalidState

        scenes = []
        for scene in scene_candidates(paired, limit=None):
            try:
                verify_scene(out, analysis, scene, cohorts)
            except InvalidState as error:
                replay_errors.append(dict(seed=scene["seed"], error=str(error)))
                continue
            scenes.append(scene)
            if len(scenes) == 4:
                break
    tags = stats[1][1]["catalog_tags"]
    catalog = {row["card_id"]: row for row in read_json(CATALOG)}
    names = encounter_names()
    arch = {arm: archetype_data(cohort, {r["seed"]: r for r in stats[i][1]["runs"]}, tags, catalog, names)
            for i, (arm, cohort) in enumerate(cohorts.items())}
    fact = stats[1][0]["factcheck"]
    for row in fact:
        row["is_requested_focus"] = row["card_id"] in FOCUS
        row["v25000_greedy"] = {k: card_index[0][row["card_id"]][k] for k in row["current"]}
    provenance = dict(sample="two-regression-seed smoke" if smoke else "FE11431000–FE11431199", seed_count=len(seeds),
                      primary_arm=ARMS[1], telemetry_sha256={a: digest(p) for a, p in zip(ARMS, paths)},
                      identities={a: stats[i][0]["cohort"]["identity"] for i, a in enumerate(ARMS)})
    tier_board = {tier: [c["card_id"] for c in cards if c["tier"] == tier]
                  for tier in ("T0", "T1", "T2", "T3", "T4", "样本不足")}
    episode1_verdicts = {verdict: [r["card_id"] for r in fact if r["verdict"] == verdict]
                         for verdict in sorted({r["verdict"] for r in fact})}
    ep2 = dict(schema=1, provenance=provenance, overall=metrics, same_seed_flips=flips, cards=cards, tier_board=tier_board,
               episode1_factcheck=fact, episode1_baseline=stats[1][0]["episode_1_baseline"],
               episode1_verdicts=episode1_verdicts,
               brain_differences=ranking,
               brain_difference_names=dict(consensus="全民真神", expert="高手专属牌", dropped="新大脑戒掉的牌"),
               scenes=scenes, scene_replay_errors=replay_errors,
               methodology=stats[1][0]["methodology"] | dict(
                   paired_intervals="95% percentile bootstrap, paired by seed, 2,000 draws; exploratory per-card tests",
                   rankings="At least 10 distinct seed exposures/carries as applicable. Consensus: each carry win rate ≥ arm baseline +5pp, "
                            "each pick rate ≥20%, gap ≤15pp. Expert: both deltas ≥10pp, at least one CI excludes zero. "
                            "Dropped: greedy pick rate ≥25% with a ≥15pp supported drop, or low greedy carry win rate with ≥3 "
                            "loss-to-win seeds where search saw but did not carry the card. Carry comparisons are observational.",
                   hp="floor_trace is the last observed native frame at each floor. If the victory UI zeroes HP, "
                      "render_floor_trace uses the last live combat frame for that floor. The raw terminal remains in the scene. "
                      "Each selected scene replays the original committed tape."))
    all_matchups = {arm: matchups(cohort.values(), names) for arm, cohort in cohorts.items()}
    ep3 = dict(schema=1, provenance=provenance, overall=metrics, arms=arch, all_encounters=all_matchups,
               top_boss_elite_matchups={a: strongest_matchups(arch[a], results) for a, results in all_matchups.items()},
               methodology=stats[1][1]["methodology"] | dict(
                   soft="Arrow/Melody/Sadness independently require ≥3 matching nonbasic deck copies and ≥10% fractional affinity. "
                        "Tarot requires a tagged nonbasic deck card or an observed generated Tarot combat card. Groups overlap.",
                   f48="F48 pass = F49 entry / F48 entry; F49 pass = victory / F49 entry.",
                   combo="Two distinct terminal-deck cards carrying the same mechanic tag, counted once per run.",
                   matchup="Native room pass or death, repeats count as separate encounters. Zero exposure has null pass rate. "
                           "Leader tables require ≥5 encounters in a slice and give the pass-rate lift versus that arm's overall matchup."))
    write_json(analysis / "ep2_dual_brain_cards.json", ep2)
    write_csv(analysis / "ep2_dual_brain_cards.csv", ep2_csv(ep2))
    write_json(analysis / "ep3_archetype_showdown.json", ep3)
    write_csv(analysis / "ep3_archetype_showdown.csv", ep3_csv(ep3))
    return ep2, ep3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    ep2, _ = build(OUT, smoke=args.smoke)
    print(f"{ep2['provenance']['seed_count']} paired seeds, {len(ep2['cards'])} cards, {len(ep2['scenes'])} scenes")


if __name__ == "__main__":
    main()
