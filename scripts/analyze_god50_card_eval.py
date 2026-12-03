"""Build the complete video-ready comparative analysis pack for `runs/fool-v114-god50-eval-20261203/`.

Directly reuses `src/fool_card_eval/analyze_ab.py` & `dual_analysis.py` so every metric
(carrying_win_rate, pick_rate, hard/soft archetypes, rarity tiers, encounter pass rates,
F48/F49 pass rates) is 100% consistent with `runs/fool-v114-dual200-20261130/`.

Outputs:
  1. `<out>/analysis/card_rankings_vs_prev.json` + `.csv`
  2. `<out>/analysis/archetype_boss_showdown.json` + `.csv`
  3. `<out>/analysis/same_seed_evolution_flips.json`
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import fool_card_eval.analyze_ab as ab_mod
from fool_card_eval.aggregate import mean, ratio
from fool_card_eval.analyze_ab import ARCHETYPES, THEMES, analyze_ab, write_csv
from unittest.mock import patch
from fool_card_eval.common import ASSETS, ROOT as COMMON_ROOT, read_json, rows, write_json
from fool_card_eval.dual_analysis import (
    ARCHETYPE_ZHS,
    BASELINE,
    CATALOG,
    SOFT_ZHS,
    archetype_data,
    choices_diverged,
    encounter_names,
    matchups,
    run_metrics,
    strongest_matchups,
)
from fool_card_eval.dual_seeds import seed_bank

DUAL200_ROOT = ROOT / "runs/fool-v114-dual200-20261130"
OUT_DEFAULT = ROOT / "runs/fool-v114-god50-eval-20261203"

CONTROVERSIAL_12 = (
    "TWIN_SHOT",
    "MELODIC_SHOT",
    "BOUNCE",
    "MYTHIC_FORM",
    "MOTIF",
    "KI_REST",
    "OPTIMISM",
    "FLORESCENCE",
    "HONING",
    "ARROW_STAB",
    "VITRIOL",
    "MOURNING_BLOW",
)
ACT3_BOSSES = ("QUEEN_BOSS", "TEST_SUBJECT_BOSS", "AEONGLASS_BOSS")


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def wilson_ci(w: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = w / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2.0 * n)) / den
    rad = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return [round(max(0.0, cen - rad), 4), round(min(1.0, cen + rad), 4)]


def load_cohort(path: Path, seeds: list[str], arm_name: str) -> dict[str, dict]:
    cohort: dict[str, dict] = {}
    for row in rows(path):
        s = row["seed"]
        assert s not in cohort, f"Duplicate seed {s} in {arm_name}"
        res = row["result"]
        assert res.get("status") == "complete", f"Incomplete run {s} in {arm_name}: {res}"
        assert not res.get("stuck", False), f"Stuck run {s} in {arm_name}"
        assert row.get("final_deck"), f"Empty final_deck on {s} in {arm_name}"
        assert row.get("floor_trace"), f"Empty floor_trace on {s} in {arm_name}"
        cohort[s] = row
    assert list(cohort.keys()) == seeds, f"Seed order/count mismatch in {arm_name}: got {len(cohort)}, expected {len(seeds)}"
    return cohort


def paired_flip_stats(base_cohort: dict[str, dict], new_cohort: dict[str, dict], seeds: list[str]) -> dict:
    g = [s for s in seeds if new_cohort[s]["result"]["won"] and not base_cohort[s]["result"]["won"]]
    l = [s for s in seeds if not new_cohort[s]["result"]["won"] and base_cohort[s]["result"]["won"]]
    return dict(
        loss_to_win=len(g),
        win_to_loss=len(l),
        net_wins=len(g) - len(l),
        win_rate_delta=round((len(g) - len(l)) / len(seeds), 4),
        mcnemar_p=round(mcnemar_exact(len(g), len(l)), 6),
        loss_to_win_seeds=g,
        win_to_loss_seeds=l,
    )


def render_trace_of(row: dict) -> list[dict]:
    if row.get("render_floor_trace"):
        return row["render_floor_trace"]
    return row["floor_trace"]


def build_card_rankings(arm_names: list[str], primary_arm: str, stats_by_arm: dict, overall: dict, catalog: dict) -> tuple[dict, list[dict]]:
    card_idx = {arm: {r["card_id"]: r for r in stats_by_arm[arm][0]["cards"]} for arm in arm_names}
    base_cards = stats_by_arm[primary_arm][0]["cards"]
    prim_wr = overall[primary_arm]["win_rate"]

    merged_cards = []
    for c0 in base_cards:
        cid = c0["card_id"]
        entry = {
            "card_id": cid,
            "name_zhs": c0["name_zhs"],
            "name_en": c0["name_en"],
            "pool_type": c0["pool_type"],
            "rarity": c0["rarity"],
            "tier_primary": c0["tier"],
            "is_controversial_12": cid in CONTROVERSIAL_12,
        }
        for arm in arm_names:
            r = card_idx[arm][cid]
            entry[arm] = {
                "offered_runs": r["offered_runs"],
                "offers": r["offers"],
                "picks": r["picks"],
                "pick_rate": r["pick_rate"],
                "carrying_runs": r["carrying_runs"],
                "carrying_wins": r["carrying_wins"],
                "carrying_win_rate": r["carrying_win_rate"],
                "win_lift_vs_arm": (round(r["carrying_win_rate"] - overall[arm]["win_rate"], 4)
                                    if r["carrying_win_rate"] is not None else None),
                "tier": r["tier"],
            }
        # Deltas of primary_arm vs historical baselines
        p = entry[primary_arm]
        deltas = {}
        for prev in ("v25000_greedy", "f29_32sim"):
            b = entry[prev]
            deltas[f"vs_{prev}"] = {
                "pick_rate_delta": round(p["pick_rate"] - b["pick_rate"], 4) if (p["pick_rate"] is not None and b["pick_rate"] is not None) else None,
                "carry_win_rate_delta": round(p["carrying_win_rate"] - b["carrying_win_rate"], 4) if (p["carrying_win_rate"] is not None and b["carrying_win_rate"] is not None) else None,
                "carrying_runs_delta": p["carrying_runs"] - b["carrying_runs"],
            }
        entry["deltas"] = deltas
        merged_cards.append(entry)

    # T0 God cards & T3 Trap cards on primary_arm (min_carry >= 15, main pool)
    eligible = [c for c in merged_cards if c["pool_type"] == "main" and c[primary_arm]["carrying_runs"] >= 15 and c[primary_arm]["carrying_win_rate"] is not None]
    t0_gods = sorted(eligible, key=lambda c: (-c[primary_arm]["carrying_win_rate"], -c[primary_arm]["carrying_runs"], c["card_id"]))[:15]
    t3_traps = sorted(eligible, key=lambda c: (c[primary_arm]["carrying_win_rate"], -c[primary_arm]["carrying_runs"], c["card_id"]))[:15]

    def slim(c: dict, extra: dict | None = None) -> dict:
        p = c[primary_arm]
        out = {
            "card_id": c["card_id"],
            "name_zhs": c["name_zhs"],
            "name_en": c["name_en"],
            "rarity": c["rarity"],
            "carrying_win_rate": p["carrying_win_rate"],
            "win_lift_vs_arm": p["win_lift_vs_arm"],
            "pick_rate": p["pick_rate"],
            "carrying_runs": p["carrying_runs"],
            "carrying_wins": p["carrying_wins"],
            "v25000_greedy_carry_wr": c["v25000_greedy"]["carrying_win_rate"],
            "v25000_greedy_pick_rate": c["v25000_greedy"]["pick_rate"],
            "f29_32sim_carry_wr": c["f29_32sim"]["carrying_win_rate"],
            "f29_32sim_pick_rate": c["f29_32sim"]["pick_rate"],
        }
        if extra:
            out.update(extra)
        return out

    # Evolution cognitive gap Top 10 vs each baseline
    evo_gap = {}
    for prev in ("v25000_greedy", "f29_32sim"):
        dk = f"vs_{prev}"
        pick_elig = [
            c for c in merged_cards
            if c["pool_type"] == "main"
            and c[primary_arm]["offered_runs"] >= 10 and c[prev]["offered_runs"] >= 10
            and c["deltas"][dk]["pick_rate_delta"] is not None
        ]
        wr_elig = [
            c for c in merged_cards
            if c["pool_type"] == "main"
            and c[primary_arm]["carrying_runs"] >= 15 and c[prev]["carrying_runs"] >= 10
            and c["deltas"][dk]["carry_win_rate_delta"] is not None
        ]
        surge_pick = sorted(pick_elig, key=lambda c: (-c["deltas"][dk]["pick_rate_delta"], c["card_id"]))[:10]
        drop_pick = sorted(pick_elig, key=lambda c: (c["deltas"][dk]["pick_rate_delta"], c["card_id"]))[:10]
        surge_wr = sorted(wr_elig, key=lambda c: (-c["deltas"][dk]["carry_win_rate_delta"], c["card_id"]))[:10]
        evo_gap[dk] = {
            "pick_rate_surge_top10": [slim(c, {"pick_rate_delta": c["deltas"][dk]["pick_rate_delta"], "carry_win_rate_delta": c["deltas"][dk]["carry_win_rate_delta"]}) for c in surge_pick],
            "pick_rate_drop_top10": [slim(c, {"pick_rate_delta": c["deltas"][dk]["pick_rate_delta"], "carry_win_rate_delta": c["deltas"][dk]["carry_win_rate_delta"]}) for c in drop_pick],
            "carry_win_rate_surge_top10": [slim(c, {"carry_win_rate_delta": c["deltas"][dk]["carry_win_rate_delta"], "pick_rate_delta": c["deltas"][dk]["pick_rate_delta"]}) for c in surge_wr],
        }

    controversial_map = {c["card_id"]: c for c in merged_cards}
    controversial_review = [controversial_map[cid] for cid in CONTROVERSIAL_12 if cid in controversial_map]

    payload = {
        "schema": 1,
        "primary_arm": primary_arm,
        "arms": arm_names,
        "overall": overall,
        "t0_god_cards_min_carry_15": [slim(c) for c in t0_gods],
        "t3_trap_cards_min_carry_15": [slim(c) for c in t3_traps],
        "evolution_cognitive_gap": evo_gap,
        "controversial_12_cards_review": controversial_review,
        "cards": merged_cards,
    }

    # Flat CSV rows
    csv_rows = []
    for c in merged_cards:
        row = {
            "card_id": c["card_id"],
            "name_zhs": c["name_zhs"],
            "name_en": c["name_en"],
            "pool_type": c["pool_type"],
            "rarity": c["rarity"],
            "tier_primary": c["tier_primary"],
            "is_controversial_12": c["is_controversial_12"],
        }
        for arm in arm_names:
            for k in ("offered_runs", "offers", "picks", "pick_rate", "carrying_runs", "carrying_wins", "carrying_win_rate", "win_lift_vs_arm", "tier"):
                row[f"{arm}_{k}"] = c[arm][k]
        for prev in ("v25000_greedy", "f29_32sim"):
            for k in ("pick_rate_delta", "carry_win_rate_delta", "carrying_runs_delta"):
                row[f"{primary_arm}_vs_{prev}_{k}"] = c["deltas"][f"vs_{prev}"][k]
        csv_rows.append(row)

    return payload, csv_rows


def build_archetype_showdown(arm_names: list[str], primary_arm: str, cohorts: dict, stats_by_arm: dict, overall: dict, catalog: dict) -> tuple[dict, list[dict]]:
    tags = stats_by_arm[primary_arm][1]["catalog_tags"]
    names = encounter_names()
    arch = {}
    all_enc = {}
    top_matchups = {}
    for arm in arm_names:
        profiles = {r["seed"]: r for r in stats_by_arm[arm][1]["runs"]}
        arch[arm] = archetype_data(cohorts[arm], profiles, tags, catalog, names)
        all_enc[arm] = matchups(cohorts[arm].values(), names)
        top_matchups[arm] = strongest_matchups(arch[arm], all_enc[arm])

    # Dedicated Act-3 three-boss showdown (Queen / Test Subject / Aeonglass) across all arms & archetypes
    act3_bosses = {}
    for boss in ACT3_BOSSES:
        boss_entry = {
            "encounter": boss,
            "name_en": names["eng"].get(boss),
            "name_zhs": names["zhs"].get(boss),
            "overall_by_arm": {},
            "by_hard_archetype": {},
            "by_soft_component": {},
        }
        for arm in arm_names:
            m_all = next((e for e in all_enc[arm] if e["encounter"] == boss), None)
            boss_entry["overall_by_arm"][arm] = m_all
            for method, target_key in (("hard", "by_hard_archetype"), ("soft", "by_soft_component")):
                for g in arch[arm][method]:
                    lbl = g["archetype"]
                    m_g = next((e for e in g["boss_elite_matchups"] if e["encounter"] == boss), None)
                    boss_entry[target_key].setdefault(lbl, {"archetype_zhs": g["archetype_zhs"]})[arm] = m_g
        act3_bosses[boss] = boss_entry

    payload = {
        "schema": 1,
        "primary_arm": primary_arm,
        "arms": arm_names,
        "overall": overall,
        "archetypes_by_arm": arch,
        "all_encounters_by_arm": all_enc,
        "top_boss_elite_matchups": top_matchups,
        "act3_three_bosses_by_archetype": act3_bosses,
    }

    csv_rows = []
    for arm in arm_names:
        for method in ("hard", "soft"):
            for g in arch[arm][method]:
                base = {"section": "archetype", "arm": arm, "classification": method,
                        "archetype": g["archetype"], "archetype_zhs": g["archetype_zhs"],
                        "runs": g["runs"], "wins": g["wins"], "win_rate": g["win_rate"],
                        "average_floor": g["average_floor"], "f48_pass_rate": g["f48_pass_rate"],
                        "f49_pass_rate": g["f49_pass_rate"],
                        "common_uncommon_wr": g["rarity"]["common_uncommon"]["win_rate"],
                        "mid_wr": g["rarity"]["mid"]["win_rate"],
                        "rare_heavy_wr": g["rarity"]["rare_heavy"]["win_rate"]}
                csv_rows.append(base)
                for e in g["boss_elite_matchups"]:
                    if e["encounter"] in ACT3_BOSSES or e["room_type"] == "Boss":
                        csv_rows.append({
                            "section": "boss_matchup", "arm": arm, "classification": method,
                            "archetype": g["archetype"], "archetype_zhs": g["archetype_zhs"],
                            "encounter": e["encounter"], "name_zhs": e["name_zhs"],
                            "attempts": e["attempts"], "kills": e["kills"], "deaths": e["deaths"],
                            "pass_rate": e["pass_rate"],
                        })
    return payload, csv_rows


def build_same_seed_flips(arm_names: list[str], primary_arm: str, cohorts: dict, seeds: list[str], catalog: dict, limit: int = 8) -> dict:
    # Candidate seeds where primary_arm WON and at least one historical baseline DIED
    scored = []
    for s in seeds:
        new_r = cohorts[primary_arm][s]
        if not new_r["result"]["won"]:
            continue
        g_old = cohorts["v25000_greedy"][s]
        f_old = cohorts["f29_32sim"][s]
        if g_old["result"]["won"] and f_old["result"]["won"]:
            continue

        both_died = (not g_old["result"]["won"]) and (not f_old["result"]["won"])
        # Compare against f29_32sim if it died, else v25000_greedy
        ref_arm = "f29_32sim" if not f_old["result"]["won"] else "v25000_greedy"
        ref_r = cohorts[ref_arm][s]
        ref_fl = ref_r["result"]["floor"]
        ref_enc = ref_r["result"].get("terminal_encounter")

        # Did new_r explicitly overcome the exact encounter that killed ref_r (or v25000_greedy)?
        overcame_enc = next(
            (e for e in new_r["encounter_history"] if e["encounter"] == ref_enc and e["outcome"] == "passed"),
            None,
        )
        act3_boss_drama = int(ref_enc in ACT3_BOSSES)

        div_vs_f29 = choices_diverged(f_old, new_r)
        div_vs_v25 = choices_diverged(g_old, new_r)
        shared_f29 = div_vs_f29["same_floor_same_offer"]
        shared_v25 = div_vs_v25["same_floor_same_offer"]
        first_div = (shared_f29[0] if shared_f29 else (shared_v25[0] if shared_v25 else None))
        has_shared_div = int(first_div is not None)
        shared_count = len(shared_f29) + len(shared_v25)

        rank = (int(both_died), act3_boss_drama, int(overcame_enc is not None), has_shared_div, min(shared_count, 6), ref_fl)
        scored.append((rank, s, {
            "seed": s,
            "both_old_brains_died": both_died,
            "primary_reference_loser": ref_arm,
            "reference_death_floor": ref_fl,
            "reference_cause_of_death": ref_enc,
            "same_encounter_overcome_by_god50": overcame_enc,
            "first_key_divergence": first_div,
            "divergences_vs_f29_32sim": shared_f29[:8],
            "divergences_vs_v25000_greedy": shared_v25[:8],
            "outcomes": {
                arm: {
                    "won": cohorts[arm][s]["result"]["won"],
                    "floor": cohorts[arm][s]["result"]["floor"],
                    "act": cohorts[arm][s]["result"]["act"],
                    "hp": cohorts[arm][s]["result"]["hp"],
                    "max_hp": cohorts[arm][s]["result"]["max_hp"],
                    "cause_of_death": None if cohorts[arm][s]["result"]["won"] else cohorts[arm][s]["result"].get("terminal_encounter"),
                    "final_deck_size": len(cohorts[arm][s]["final_deck"]),
                    "final_deck_cards": [
                        {"card_id": c["card_id"], "name_zhs": catalog.get(c["card_id"], {}).get("name_zhs", c["card_id"]), "upgrade": c.get("upgrade", 0)}
                        for c in cohorts[arm][s]["final_deck"]
                    ],
                }
                for arm in arm_names
            },
            "render_floor_traces": {arm: render_trace_of(cohorts[arm][s]) for arm in arm_names},
        }))

    scored.sort(key=lambda x: (tuple(-v for v in x[0]), x[1]))
    flips = [item[2] for item in scored[:limit]]

    return {
        "schema": 1,
        "primary_arm": primary_arm,
        "seeds_evaluated": len(seeds),
        "paired_vs_v25000_greedy": paired_flip_stats(cohorts["v25000_greedy"], cohorts[primary_arm], seeds),
        "paired_vs_f29_32sim": paired_flip_stats(cohorts["f29_32sim"], cohorts[primary_arm], seeds),
        "selected_dramatic_flips_count": len(flips),
        "selected_dramatic_flips": flips,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--primary-arm", default="god50_32sim_vens")
    ap.add_argument("--extra-arms", default="god50_greedy", help="Comma-separated additional new arms to include")
    args = ap.parse_args()

    out_root = Path(args.out).resolve()
    analysis_dir = out_root / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    seeds = seed_bank(31000, 200)

    arm_paths: dict[str, Path] = {
        "v25000_greedy": DUAL200_ROOT / "v25000_greedy/telemetry.jsonl",
        "f29_32sim": DUAL200_ROOT / "f29_32sim/telemetry.jsonl",
    }
    for extra in [x.strip() for x in args.extra_arms.split(",") if x.strip()]:
        p = out_root / extra / "telemetry.jsonl"
        if p.exists():
            arm_paths[extra] = p
    arm_paths[args.primary_arm] = out_root / args.primary_arm / "telemetry.jsonl"
    arm_names = list(arm_paths.keys())

    cohorts = {arm: load_cohort(p, seeds, arm) for arm, p in arm_paths.items()}
    overall = {}
    for arm in arm_names:
        m = run_metrics(list(cohorts[arm].values()))
        m["wilson_ci95"] = wilson_ci(m["wins"], m["runs"])
        overall[arm] = m

    def _retained_god50(game: dict) -> bool:
        req = game.get("request", {})
        if game.get("record") != "telemetry" or game.get("source") != "natural":
            return False
        if (req.get("mode"), req.get("character"), req.get("ascension")) != ("run", "FOOL", 10):
            return False
        if game.get("no_sl") is False:
            return False
        return req.get("seed") == game.get("seed") and req.get("game_mode", "standard") == "standard"

    with patch.object(ab_mod, "retained_run", _retained_god50):
        stats_by_arm = {
            arm: analyze_ab(None, [arm_paths[arm]], CATALOG, BASELINE, expected_runs=200, publish=False)
            for arm in arm_names
        }
    catalog = {r["card_id"]: r for r in read_json(CATALOG)}

    card_json, card_csv = build_card_rankings(arm_names, args.primary_arm, stats_by_arm, overall, catalog)
    arch_json, arch_csv = build_archetype_showdown(arm_names, args.primary_arm, cohorts, stats_by_arm, overall, catalog)
    flips_json = build_same_seed_flips(arm_names, args.primary_arm, cohorts, seeds, catalog, limit=8)

    write_json(analysis_dir / "card_rankings_vs_prev.json", card_json)
    write_csv(analysis_dir / "card_rankings_vs_prev.csv", card_csv)
    write_json(analysis_dir / "archetype_boss_showdown.json", arch_json)
    write_csv(analysis_dir / "archetype_boss_showdown.csv", arch_csv)
    write_json(analysis_dir / "same_seed_evolution_flips.json", flips_json)

    print("[ANALYSIS COMPLETE]")
    for arm in arm_names:
        m = overall[arm]
        print(f"  {arm:18s}: {m['wins']:3d}/200 ({100*m['win_rate']:5.1f}%, CI {100*m['wilson_ci95'][0]:.1f}-{100*m['wilson_ci95'][1]:.1f}%) fl={m['average_floor']:.2f} F48={100*m['f48_pass_rate']:.1f}% F49={100*m['f49_pass_rate']:.1f}%")
    print("  Paired vs v25000_greedy:", flips_json["paired_vs_v25000_greedy"]["net_wins"], "net wins, p=", flips_json["paired_vs_v25000_greedy"]["mcnemar_p"])
    print("  Paired vs f29_32sim:    ", flips_json["paired_vs_f29_32sim"]["net_wins"], "net wins, p=", flips_json["paired_vs_f29_32sim"]["mcnemar_p"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
