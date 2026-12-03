"""Verify the release files and preserve paired-cohort execution evidence."""

from collections import Counter
from datetime import datetime

from .common import digest, read_json, rows, write_json
from .dual_analysis import ARMS, KEY_ENCOUNTERS, OUT, paired_rows
from .dual_batch import GREEDY_DLL, approved_seeds
from .dual_engine import DLL_HASH


def arm_execution(base, cohort):
    attempts = []
    failures = []
    for attempt in sorted(base.glob("attempt-*")):
        request = read_json(attempt / "request.json")
        monitor = read_json(attempt / "resources.json")
        attempts.append(dict(directory=attempt.name, requested=len(request["seeds"]),
                             started_unix=request["started_unix"], **monitor))
        for path in sorted(attempt.glob("lane-*/first-failure.json")):
            failure = read_json(path)
            row = failure.get("row") or {}
            failures.append(dict(path=path.relative_to(OUT).as_posix(), seed=failure["seed"],
                                 engine_status=row.get("result", {}).get("status"), error=failure["error"]))
    finished = max(datetime.fromisoformat(r["completed_at"]).timestamp() for r in cohort.values())
    return dict(completed=len(cohort), statuses=dict(Counter(r["result"]["status"] for r in cohort.values())),
                local_runs=sum(r.get("compute", {}).get("location") != "colab" for r in cohort.values()),
                cloud_runs=sum(r.get("compute", {}).get("location") == "colab" for r in cohort.values()),
                first_start_unix=min(a["started_unix"] for a in attempts), last_terminal_unix=finished,
                worker_seconds=round(sum(r["elapsed_seconds"] for r in cohort.values()), 3),
                local_attempts=attempts, first_failures=failures)


def verify_closeout(out=OUT):
    import csv

    paths = [out / arm / "telemetry.jsonl" for arm in ARMS]
    seeds = approved_seeds(out, smoke=False)
    cohorts = paired_rows(paths, seeds, [digest(out / GREEDY_DLL), DLL_HASH])
    analysis = out / "analysis"
    ep2_path = analysis / "ep2_dual_brain_cards.json"
    ep3_path = analysis / "ep3_archetype_showdown.json"
    ep2, ep3 = read_json(ep2_path), read_json(ep3_path)
    inputs = {arm: digest(path) for arm, path in zip(ARMS, paths)}
    if any(doc["provenance"]["seed_count"] != 200 or doc["provenance"]["telemetry_sha256"] != inputs for doc in (ep2, ep3)):
        raise ValueError("Analysis inputs differ from the validated paired runs")
    scene_expect = min(4, ep2["same_seed_flips"]["greedy_loss_to_search_win"])
    if len(ep2["scenes"]) != scene_expect or any(not a["replay_verified"] for s in ep2["scenes"] for a in s["arms"].values()):
        raise ValueError("The expected independently replayed scenes are missing")
    for arm, sections in ep3["arms"].items():
        if sum(i["runs"] for i in sections["hard"]) != 200 or len(sections["soft"]) != 4:
            raise ValueError(f"Unaccounted hard classifications or missing soft slices for {arm}")
        for groups in sections.values():
            for group in groups:
                matrix = {e["encounter"]: e for e in group["boss_elite_matchups"]}
                if set(KEY_ENCOUNTERS) - matrix.keys() or any(e["attempts"] != e["kills"] + e["deaths"] for e in matrix.values()):
                    raise ValueError(f"Incomplete native encounter matrix for {arm}/{group['archetype']}")
    ep2_csv, ep3_csv = ep2_path.with_suffix(".csv"), ep3_path.with_suffix(".csv")
    with ep2_csv.open(encoding="utf-8-sig", newline="") as f:
        card_ids = [r["card_id"] for r in csv.DictReader(f)]
    if len(card_ids) != 116 or card_ids != [r["card_id"] for r in ep2["cards"]] or len(set(card_ids)) != 116:
        raise ValueError("Episode 2 CSV has missing, duplicate, or misordered cards")
    with ep3_csv.open(encoding="utf-8-sig", newline="") as f:
        sections = Counter(r["section"] for r in csv.DictReader(f))
    if sections["group"] != 18 or sections["boss_elite"] < 18 * len(KEY_ENCOUNTERS):
        raise ValueError("Episode 3 CSV has missing group or encounter rows")
    cloud = [read_json(p) for p in sorted(out.glob("colab-*/closeout.json"))]
    if any(not r["verified_shutdown"] for r in cloud):
        raise ValueError("An experiment Colab allocation is missing verified shutdown")
    if len(cloud) != len(list(out.glob("colab-*/allocation.json"))):
        raise ValueError("An experiment Colab allocation is missing its closeout receipt")
    execution = {arm: arm_execution(out / arm, cohort) for arm, cohort in cohorts.items()}
    for a in execution.values():
        a["wall_elapsed_seconds"] = round(a["last_terminal_unix"] - a["first_start_unix"], 3)
    write_json(out / "execution_closeout.json", dict(
        seed_count=len(seeds), complete_runs=400, engine_error_in_final_telemetry=0, arms=execution,
        colab=dict(used=bool(cloud), compute_units=round(sum(r["compute_units"] for r in cloud), 2),
                   verified_active_assignments=cloud[-1]["after"]["active_assignments"] if cloud else None,
                   attempts=cloud), outputs={p.relative_to(out).as_posix(): digest(p) for p in (
                       *paths, ep2_path, ep2_csv, ep3_path, ep3_csv)}))
    print("400 complete, 0 engine_error, both JSON/CSV packages and scene replays verified", flush=True)


if __name__ == "__main__":
    verify_closeout()
