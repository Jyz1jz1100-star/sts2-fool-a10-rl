"""Video data for the same cohort of natural v0.114.0 Fool A10 runs."""

from collections import Counter, defaultdict
import csv
from itertools import chain
import re
from statistics import median

from .aggregate import mean, ratio
from .common import GAME, R3, VERSION, input_path, json_text, read_json, rows, write_json

ACTS = (1, 2, 3)
THEMES = ("Arrow", "Melody", "Sadness", "Tarot")
ARCHETYPES = (*THEMES, "Hybrid")
FOCUS = ("HONING", "OPTIMISM", "FLORESCENCE", "ARROW_STAB", "TWIN_SHOT", "WAH_CHO_KI",
         "KI_REST", "WAH_HAMMER", "ANGUISH", "BLOT_OUT_THE_SKY", "LULLABY", "MELODIC_SHOT")
MECHANICS = {
    "Arrow": r"箭矢|发射|瞄准|扎穿|松脱|射击|\b(?:arrows?|aim|fire|shoot|shots?|impal\w*|dislodg\w*)\b",
    "Melody": r"旋律|\bmelod(?:y|ies)\b|[“\"](?:哇|啾|叽)[”\"]",
    "Sadness": r"悲伤|喜悦|\b(?:sadness|joy)\b",
    "Tarot": r"塔罗|\btarot\b",
}
MIN_SEEDS = 10
IDENTITY_KEYS = ("game_sha256", "engine_sha256", "checkpoint_sha256", "vocab_sha256",
                 "policy", "observation_format", "checkpoint_version")
COMBAT_FIELDS = ("draws", "playable_count", "plays", "generated", "played_opportunities")


def tags_for(card):
    tags = {str(tag).casefold() for field in ("keywords", "tags", "mechanics")
            for tag in card.get(field) or []}
    desc = " ".join(card.get(field) or "" for field in (
        "desc_base_zhs", "desc_upgraded_zhs", "desc_base_en", "desc_upgraded_en"))
    desc = re.sub(r"\[img\].*?\[/img\]|\[/?\w+\]", "", desc, flags=re.DOTALL)
    matches = {name for name, pattern in MECHANICS.items()
               if name.casefold() in tags or re.search(pattern, " ".join([desc, *sorted(tags)]), re.I)}
    # The action text does not spell out the melody granted by named notes.
    if re.match(r"^(?:WAH|CHO|KI)_", card["card_id"]):
        matches.add("Melody")
    if card.get("pool_type") == "token_tarot":
        matches.add("Tarot")
    if card["card_id"] in {"SADNESS", "JOY"}:
        matches.add("Sadness")
    return sorted(matches)


def classify_deck(deck, tags, rarities):
    copies = Counter(c["card_id"] for c in deck)
    affinity = Counter(dict.fromkeys(THEMES, 0.0))
    scores = Counter(dict.fromkeys(THEMES, 0))
    active = sum(n for c, n in copies.items() if rarities.get(c) not in {"Basic", "Curse", "Status"})
    for card, count in sorted(copies.items()):
        if rarities.get(card) in {"Basic", "Curse", "Status"}:
            continue
        matches = tags.get(card, [])
        for tag in matches:
            scores[tag] += count
            affinity[tag] += count / len(matches)
    lead, second, *_ = sorted(THEMES, key=lambda tag: -affinity[tag])
    label = (lead if scores[lead] >= 2 and affinity[lead] - affinity[second] >= 1
             and (ratio(affinity[lead], active) or 0) >= .20 else "Hybrid")
    rare = sum(n for c, n in copies.items() if rarities.get(c) == "Rare")
    ancient = sum(n for c, n in copies.items() if rarities.get(c) == "Ancient")
    rarity = ("unknown" if copies.keys() - rarities.keys() else
              "rare_heavy" if rare + ancient >= 2 else "mid" if rare + ancient else "common_uncommon")
    return dict(archetype=label, theme_copies=dict(scores),
                affinity={tag: ratio(affinity[tag], active) or 0.0 for tag in THEMES},
                nonbasic_cards=active, rare_copies=rare, ancient_copies=ancient, rarity_group=rarity)


def legacy_choices(screens):
    choices = defaultdict(Counter)
    for screen in screens:
        actions = screen["candidates"]
        selected = actions[screen["selected_index"]]
        act = screen["act"]
        if screen["kind"] == "reward":
            offered = {a["card_id"] for a in actions if a["kind"] == "PICK_CARD_REWARD"}
            for card in offered:
                choices[act, card]["offers"] += 1
            if selected["kind"] == "PICK_CARD_REWARD":
                choices[act, selected["card_id"]]["picks"] += 1
        elif screen["kind"] == "reward_menu" and selected["kind"] == "LEAVE":
            for group in screen["reward_groups"]:
                for card in {a["card_id"] for a in group["cards"]}:
                    choices[act, card]["offers"] += 1
    return [dict(act=a, card_id=c, **count) for (a, c), count in choices.items()]


def observed_deck(game):
    if game.get("final_deck") is not None:
        return game["final_deck"], "final_deck", game["result"]["floor"]
    screen = next((s for s in reversed(game.get("screens", [])) if s.get("deck") is not None), None)
    if screen is None:
        return None, "missing", None
    return screen["deck"], "last_recorded_deck", screen["floor"]


def retained_run(game):
    request = game.get("request", {})
    if game.get("record") != "telemetry" or game.get("source") != "natural":
        return False
    if (request.get("mode"), request.get("character"), request.get("ascension")) != ("run", "FOOL", 10):
        return False
    identity = game["identity"]
    policy = identity.get("policy", "")
    if game.get("no_sl") is False:
        return False
    if policy == "v29-fp32-boss-elite-32sim":
        if (game.get("no_sl") is not True or request.get("obs_format") != 29
                or identity.get("sims") != 32 or identity.get("rooms") != ["Boss", "Elite"]
                or identity.get("search_workers") != 4 or identity.get("llm") != "off"
                or identity.get("strip_priv") is not True or identity.get("reseed_rewards") is not True):
            return False
    elif "greedy" not in policy or "+native-one-step" in policy:
        return False
    return (request.get("seed") == game.get("seed") and request.get("game_mode", "standard") == "standard"
            and not any(request.get(k) for k in ("replay", "branch", "reseed", "act_start", "first",
                                                   "spec", "resolve", "privileged", "oracle", "bonus_hp")))


def card_tables(catalog, stats, act_stats, offered_runs, carried, final_carry, act_reference):
    pool_pick = defaultdict(list)
    for c, meta in catalog.items():
        total = stats[c]
        if offered_runs[c] >= MIN_SEEDS:
            pool_pick[meta["pool_type"]].append(ratio(total["picks"], total["offers"]))
    table = []
    for c, meta in catalog.items():
        s = stats[c]
        offers, picks = s["offers"], s["picks"]
        carry = carried[c]
        win_n = sum(w for w, _, _ in carry)
        floor = mean([f for _, f, _ in carry])
        pick_rate = ratio(picks, offers)
        win_rate = ratio(win_n, len(carry))
        play_rate = ratio(s["played_opportunities"], s["playable_count"])
        expected_win = mean([act_reference[a]["win_rate"] for _, _, a in carry])
        expected_floor = mean([act_reference[a]["average_floor"] for _, _, a in carry])
        enough = offered_runs[c] >= MIN_SEEDS and len(carry) >= MIN_SEEDS
        score, tier = None, "样本不足"
        if enough:
            shrink = len(carry) / (len(carry) + MIN_SEEDS)
            pick_ref = median(pool_pick[meta["pool_type"]])
            score = (0.45 * shrink * (win_rate - expected_win)
                     + 0.25 * shrink * max(-1, min(1, (floor - expected_floor) / 16))
                     + 0.25 * (pick_rate - pick_ref)
                     + 0.05 * ((play_rate - .5) if play_rate is not None else 0))
            tier = next((label for threshold, label in ((.15, "T0"), (.055, "T1"), (-.055, "T2"),
                                                        (-.15, "T3")) if score >= threshold), "T4")
        acts = {}
        for a in ACTS:
            n = act_stats[a, c]
            acts[f"act{a}"] = dict(offers=n["offers"], picks=n["picks"],
                                   pick_rate=ratio(n["picks"], n["offers"]))
        table.append(dict(card_id=c, name_zhs=meta.get("name_zhs"), name_en=meta.get("name_en"),
                          pool_type=meta["pool_type"], rarity=meta.get("rarity"), offers=offers, picks=picks,
                          offered_runs=offered_runs[c], pick_rate=pick_rate, acts=acts, carrying_runs=len(carry),
                          carrying_wins=win_n, carrying_win_rate=win_rate, final_deck_runs=final_carry[c],
                          average_terminal_floor=floor, act_matched_win_rate=expected_win,
                          act_matched_average_floor=expected_floor,
                          **{key: s[key] for key in COMBAT_FIELDS}, playable_draws=s["playable_draws"],
                          draws_with_playability_tracking=s["draws_with_playability_tracking"],
                          draw_playable_rate=ratio(s["playable_draws"], s["draws_with_playability_tracking"]),
                          actual_play_rate=play_rate, tier=tier, score=score))
    order = ("T0", "T1", "T2", "T3", "T4", "样本不足")
    return sorted(table, key=lambda r: (order.index(r["tier"]), -(r["score"] or 0), r["card_id"]))


def same_reference_cohort(cohort, baseline):
    natural = (baseline or {}).get("natural", {})
    return (cohort["identity"] is not None and cohort["identity"]["checkpoint_version"] == 25000
            and all(cohort[a] == natural.get(b) for a, b in
                    (("complete_runs", "completed_runs"), ("wins", "wins"), ("average_floor", "average_floor"))))


def factcheck(table, baseline, same_cohort=False):
    natural = (baseline or {}).get("natural", {})
    profiles = {r["card_id"]: r for r in (baseline or {}).get("card_profiles", [])}
    natural_cards = {r["card_id"]: r for r in natural.get("quadrants", {}).get("points", [])}
    red = {r["card_id"] for r in (baseline or {}).get("red_candidates", [])}
    black = {r["card_id"] for r in (baseline or {}).get("black_candidates", [])}
    selected = set(FOCUS) | red | black | {c for c, p in profiles.items() if p.get("focus")}
    cards = {r["card_id"]: r for r in table}
    result = []
    for card in sorted(selected & cards.keys()):
        old = natural_cards.get(card, {}) | profiles.get(card, {})
        prior = old.get("vs_skip") or {}
        flips = prior.get("net_win_flips") or 0
        if card in red or card in black:
            direction = "positive" if card in red else "negative"
            evidence = "video_red_candidates" if card in red else "video_black_candidates"
        elif prior.get("independent_seeds", 0) >= 5 and flips:
            direction = "positive" if flips > 0 else "negative"
            evidence = "episode_1_paired_vs_skip"
        else:
            direction = "neutral" if old else None
            evidence = None
        new = cards[card]
        current = ("positive" if new["tier"] in {"T0", "T1"} else
                   "negative" if new["tier"] in {"T3", "T4"} else None)
        verdict = {("positive", "positive"): "依然真神", ("positive", "negative"): "惨遭打脸",
                   ("negative", "positive"): "彻底翻身", ("negative", "negative"): "依然拉胯"}.get(
                       (direction, current))
        reason = ("baseline_inconclusive" if direction in {None, "neutral"}
                  else "insufficient_current_samples" if new["tier"] == "样本不足" else "current_tier_neutral")
        if same_cohort:
            verdict, reason = None, "same_episode_1_cohort"
        result.append(dict(
            card_id=card, name_zhs=new["name_zhs"], verdict=verdict or "待定",
            reason=None if verdict else reason,
            episode_1=dict(direction=direction, evidence=evidence, runs=natural.get("completed_runs"),
                           offers=old.get("offers"), picks=old.get("picks"), pick_rate=old.get("pick_rate"),
                           carrying_runs=old.get("carrying_seeds"), carrying_win_rate=old.get("carrying_win_rate"),
                           paired_vs_skip=prior or None),
            current={key: new[key] for key in ("tier", "score", "offers", "picks", "pick_rate", "carrying_runs",
                                              "carrying_win_rate", "average_terminal_floor", "actual_play_rate")}))
    return result


def group_metrics(games):
    wins = sum(r["won"] for r in games)
    return dict(runs=len(games), wins=wins, win_rate=ratio(wins, len(games)))


def archetype_tables(groups, evidence, names, qualified_runs):
    table = []
    for label in ARCHETYPES:
        games = groups[label]
        deaths = Counter(r["act"] for r in games if not r["won"])
        matchups = []
        for (encounter, room), n in evidence[label].items():
            matchups.append(dict(encounter=encounter, room_type=room,
                                 name_en=names["eng"].get(encounter + ".title"),
                                 name_zhs=names["zhs"].get(encounter + ".title"),
                                 attempts=sum(n.values()), deaths=n["died"], passes=n["passed"],
                                 unresolved=n["entered"], pass_rate=ratio(n["passed"], n["passed"] + n["died"])))
        matchups.sort(key=lambda r: (-r["deaths"], r["pass_rate"] if r["pass_rate"] is not None else 1,
                                    -r["attempts"], r["encounter"]))
        core = Counter(c for game in games for c in game["core_cards"])
        rarity = {key: group_metrics([r for r in games if r["rarity_group"] == key])
                  for key in ("common_uncommon", "mid", "rare_heavy", "unknown")}
        low, high = (rarity[k]["win_rate"] for k in ("common_uncommon", "rare_heavy"))
        table.append(dict(archetype=label, **group_metrics(games), share=ratio(len(games), qualified_runs),
                          average_floor=mean([r["floor"] for r in games]),
                          reached_f48=sum(r["floor"] >= 48 for r in games),
                          reach_f48_rate=ratio(sum(r["floor"] >= 48 for r in games), len(games)),
                          deaths_by_act={f"act{a}": dict(deaths=deaths[a],
                                                         share_of_deaths=ratio(deaths[a], deaths.total()))
                                         for a in ACTS},
                          encounter_coverage_runs=sum(r["encounters_tracked"] for r in games),
                          top_3_boss_elite=[r for r in matchups if r["deaths"]][:3],
                          boss_elite_matchups=matchups,
                          representative_cards=[dict(card_id=c, runs=n)
                                                for c, n in sorted(core.items(), key=lambda x: (-x[1], x[0]))[:8]],
                          rarity=rarity, high_minus_low_win_rate=high - low if high is not None and low is not None else None))
    return table


def write_csv(path, table):
    columns = list(dict.fromkeys(k for row in table for k in row))
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in table:
            writer.writerow({k: json_text(v) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def analyze_ab(out, telemetry, catalog_path, baseline_path=None, min_act=1, expected_runs=None, *, publish=True):
    catalog = {c["card_id"]: c for c in read_json(input_path(catalog_path, ".json"))}
    baseline = read_json(input_path(baseline_path, ".json")) if baseline_path else None
    tags = {c: tags_for(m) for c, m in catalog.items()}
    native_catalog = read_json(R3 / "engine/catalog" / VERSION / "catalog.json")
    rarities = {m["key"].removeprefix("CARD."): m["rarity"] for m in native_catalog["entities"]
                if m["key"].startswith("CARD.") and m.get("rarity")}
    rarities.update({c: m["rarity"] for c, m in catalog.items() if m.get("rarity")})
    names = {lang: read_json(GAME / "res/localization" / lang / "encounters.json")
             for lang in ("eng", "zhs")}
    stats, act_stats, carried = defaultdict(Counter), defaultdict(Counter), defaultdict(list)
    groups = defaultdict(list)
    evidence = defaultdict(lambda: defaultdict(Counter))
    final_carry, offered_runs, status, coverage, filtered = (Counter() for _ in range(5))
    identity = None
    seeds = set()
    outcomes = []
    summaries = []
    for game in chain.from_iterable(rows(path) for path in telemetry):
        if not retained_run(game):
            filtered["outside_natural_a10_no_sl"] += 1
            continue
        profile = {key: game["identity"].get(key) for key in IDENTITY_KEYS}
        if identity is None:
            identity = profile
        if profile != identity or game["seed"] in seeds:
            raise ValueError("The natural cohort mixes engine/model identities or repeats a seed")
        seeds.add(game["seed"])
        result = game["result"]
        status[result["status"]] += 1
        if result["status"] != "complete":
            continue
        won, floor, act = result["won"], result["floor"], result["act"]
        if type(won) is not bool or act not in ACTS or type(floor) is not int:
            raise ValueError(f"Invalid terminal result for {game['seed']}")
        outcomes.append((won, floor, act))
        request = game["request"]
        coverage["legacy_loop_or_stall_guard"] += bool(request.get("loop_cut") or request.get("stall_turns"))
        deck, deck_source, deck_floor = observed_deck(game)
        coverage[deck_source] += 1
        final_cards = {c["card_id"] for c in deck} if deck_source == "final_deck" else set()
        final_carry.update(final_cards)
        visits = game.get("deck_visits", [])
        carry = set(game.get("carried_cards", ())) | {c["card_id"] for c in visits}
        first_act = {}
        for v in visits:
            c, a = v["card_id"], v["act"]
            first_act[c] = min(first_act.get(c, a), a)
        choices = game.get("card_choices")
        coverage["card_rewards_and_shops" if choices is not None else "card_rewards_only"] += 1
        if choices is None:
            choices = legacy_choices(game.get("screens", []))
        offered = set()
        for choice in choices:
            c, a = choice["card_id"], choice["act"]
            if choice.get("offers", 0) > 0:
                offered.add(c)
            for field in ("offers", "picks"):
                n = choice.get(field, 0)
                stats[c][field] += n
                act_stats[a, c][field] += n
            if choice.get("picks", 0):
                first_act[c] = min(first_act.get(c, a), a)
        for card in carry | final_cards | {c["card_id"] for c in deck or []}:
            carried[card].append((won, floor, first_act.get(card, 1)))
        offered_runs.update(offered)
        for combat in game["combat_counts"]:
            s = stats[combat["card_id"]]
            for key in COMBAT_FIELDS:
                s[key] += combat[key]
            if "playable_draws" in combat:
                s["playable_draws"] += combat["playable_draws"]
                s["draws_with_playability_tracking"] += combat["draws"]
        history = game.get("encounter_history")
        coverage["encounter_history"] += history is not None
        if act < min_act or deck is None:
            continue
        classification = classify_deck(deck, tags, rarities)
        label = classification["archetype"]
        eligible_tags = THEMES if label == "Hybrid" else (label,)
        core = sorted({c["card_id"] for c in deck if rarities.get(c["card_id"]) not in {"Basic", "Curse", "Status"}
                       and any(tag in tags.get(c["card_id"], []) for tag in eligible_tags)})
        game_result = dict(seed=game["seed"], act=act, floor=floor, won=won,
                           terminal_encounter=result.get("terminal_encounter"),
                           terminal_room_type=result.get("terminal_room_type"), deck_source=deck_source,
                           deck_snapshot_floor=deck_floor, core_cards=core, encounters_tracked=history is not None,
                           **classification)
        groups[label].append(game_result)
        summaries.append(game_result)
        for e in history or []:
            if e["room_type"] in {"Boss", "Elite"}:
                evidence[label][e["encounter"], e["room_type"]][e["outcome"]] += 1

    complete = len(outcomes)
    if expected_runs is not None and (len(seeds) != expected_runs or complete != expected_runs or filtered):
        raise ValueError(f"Expected {expected_runs} complete natural No-SL runs, got {complete}/{len(seeds)} "
                         f"with {filtered.total()} excluded records")
    wins = sum(w for w, _, _ in outcomes)
    cohort = dict(input_runs=len(seeds), complete_runs=complete, wins=wins,
                  win_rate=ratio(wins, complete), average_floor=mean([f for _, f, _ in outcomes]),
                  statuses=dict(status), excluded=dict(filtered), coverage=dict(coverage), identity=identity)
    act_reference = {}
    for a in ACTS:
        reached = [(w, f) for w, f, terminal_act in outcomes if terminal_act >= a]
        act_reference[a] = dict(win_rate=ratio(sum(w for w, _ in reached), len(reached)),
                                average_floor=mean([f for _, f in reached]))
    cards = card_tables(catalog, stats, act_stats, offered_runs, carried, final_carry, act_reference)
    archetypes = archetype_tables(groups, evidence, names, len(summaries))
    same_cohort = same_reference_cohort(cohort, baseline)
    ep2 = dict(schema=1, cohort=cohort, cards=cards,
               methodology=dict(
                   offers="One card ID per reward choice or unopened reward group; one exposure per shop card instance when available.",
                   picks="Selected reward cards and successful shop additions. Generated cards have combat counts.",
                   carrying="Unique completed runs with the card observed in the permanent deck.",
                   draw_playable_rate="Draw events followed by a legal play candidate for that instance before it leaves hand, divided by tracked draws.",
                   actual_play_rate="Direct plays at observed legal instance-turn opportunities divided by all such opportunities. Auto-plays remain in total plays.",
                   tier=dict(min_offered_runs=MIN_SEEDS, min_carrying_runs=MIN_SEEDS,
                             score="0.45 × shrink × act-matched carry win lift + 0.25 × shrink × act-matched floor lift / 16 "
                                   "+ 0.25 × (pick rate − eligible pool median) + 0.05 × (actual play rate − 0.5)",
                             act_match="For each carrying run, use the cohort that reached the earliest recorded "
                                       "acquisition/visit act for the card. Use Act 1 if acquisition act is unknown.",
                             shrink="carrying_runs / (carrying_runs + 10); floor component clipped to [-1, 1] after division; missing play component is 0",
                             thresholds={"T0": .15, "T1": .055, "T2": -.055, "T3": -.15}),
                   verdict="Episode 1 red/black video lists, or directional paired vs-skip with ≥5 seeds; "
                           "current T0–T1 / T3–T4 are positive / negative. Comparisons are descriptive.",
               ),
               episode_1_baseline=dict(checkpoint_version=25000, source=str(baseline_path), same_cohort=same_cohort,
                                       summary={k: baseline["natural"].get(k) for k in ("completed_runs", "wins", "win_rate")})
               if baseline else None,
               act_reference=act_reference, factcheck=factcheck(cards, baseline, same_cohort))
    ep3 = dict(schema=1, cohort=cohort, minimum_terminal_act=min_act, classified_runs=len(summaries),
               methodology=dict(
                   archetype="Ignore Basic/Curse/Status. Split one point per copy across its tags. "
                             "Lead needs ≥2 matching copies, ≥1 point over runner-up and ≥20% of nonbasic cards; "
                             "otherwise Hybrid. Each affinity is split points per nonbasic card.",
                   rules=dict(mechanic_patterns=MECHANICS, melody_prefixes=["WAH_", "CHO_", "KI_"],
                              tarot_pool="token_tarot"),
                   deck="Use exact terminal deck when available; legacy last captured deck is a labeled proxy.",
                   quality="Common/uncommon group has no Rare or Ancient copies. High group has ≥2 Rare/Ancient "
                           "copies. One such copy is mid; unresolved rarities are unknown.",
                   passage="Boss/Elite passes divided by known pass/death outcomes from native encounter history.",
                   attribution="Terminal archetype describes the surviving build at the recorded endpoint.",
               ),
               catalog_tags=tags, archetypes=archetypes, runs=sorted(summaries, key=lambda r: r["seed"]))
    if not publish:
        return ep2, ep3
    write_json(out / "ep2_full_pool_factcheck.json", ep2)
    write_csv(out / "ep2_full_pool_table.csv", [
        {**{k: v for k, v in r.items() if k != "acts"},
         **{f"{act}_{k}": v for act, stats in r["acts"].items() for k, v in stats.items()}}
        for r in cards])
    write_json(out / "ep3_archetype_showdown.json", ep3)
    write_csv(out / "ep3_archetype_table.csv", [
        {**{k: v for k, v in r.items() if k not in {"deaths_by_act", "rarity", "boss_elite_matchups"}},
         **{f"{act}_{k}": v for act, d in r["deaths_by_act"].items() for k, v in d.items()},
         **{f"{rarity}_{k}": v for rarity, d in r["rarity"].items() for k, v in d.items()}}
        for r in archetypes])
    return cohort

