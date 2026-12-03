"""Small end-to-end acceptance run with explicit evidence for all three benchmarks."""

from collections import Counter
from argparse import Namespace
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

from .aggregate import aggregate
from .common import (CREATE_NO_WINDOW, ROOT, GIB, ensure_headroom, eval_seeds, read_json,
                     rows, signature, workspace_path, write_json)
from .counterfactual import index_tasks
from .workers import run_stage

MAIN_TARGETS = {"OPTIMISM", "TWIN_SHOT"}


def assets_for(args, engine):
    out = workspace_path(args.assets)
    path = out / "catalog_v114.json"
    if not path.exists():
        if importlib.util.find_spec("PIL"):
            from .catalog import build_catalog
            build_catalog(out, engine=engine)
        else:
            subprocess.run(["py", "-3.14", "-B", "-X", "utf8", str(Path(sys.argv[0]).resolve()),
                            "build-catalog", "--out", str(out), "--engine", str(engine)],
                           cwd=ROOT, creationflags=CREATE_NO_WINDOW, check=True, timeout=120)
    catalog = read_json(path)
    coverage = read_json(out / "asset_coverage_report.json")
    if Counter(r["pool_type"] for r in catalog) != {"main": 91, "token_tarot": 22, "generated": 3}:
        raise RuntimeError("Catalog pool totals failed smoke validation")
    for row in catalog:
        image = workspace_path(ROOT / row["image_path"])
        with image.open("rb") as f:
            if f.read(8) != b"\x89PNG\r\n\x1a\n":
                raise RuntimeError(f"Invalid PNG for {row['card_id']}")
        if (not row["name_zhs"] or not row["desc_base_zhs"] or row["is_unk_in_model"]
                or row["description_resolution_issues"] or (row["max_upgrade"] and not row["desc_upgraded_zhs"])):
            raise RuntimeError(f"Incomplete native catalog row {row['card_id']}")
    return path, catalog, coverage


def smoke_pipeline(args, out, engine, seeds, catalog_path, catalog, coverage):
    started = time.perf_counter()
    t_path = out / "telemetry.jsonl"
    d_path = out / "directed_telemetry.jsonl"
    b_path = out / "branch_cf.jsonl"
    p_path = out / "combat_probe.jsonl"
    if any(p.exists() for p in (t_path, d_path, b_path, p_path)):
        raise FileExistsError("Smoke evidence already exists. Use a fresh attempt directory")
    tarot = {r["card_id"] for r in catalog if r["pool_type"] == "token_tarot"
             and r["singleplayer_availability"] == "combat_generated"}
    phases = {"telemetry": run_stage(t_path, engine, args, "telemetry", seeds)}
    completed = {"complete"}
    natural_paths = [t_path]
    rewards = index_tasks(natural_paths, MAIN_TARGETS, "reward", limit=1, statuses=completed)
    missing = MAIN_TARGETS - {card for _, _, _, cards in rewards for card, _ in cards}
    paths = natural_paths.copy()
    if missing and args.directed_limit:
        alternate_seeds = [s for s in eval_seeds(start=70000, count=args.directed_limit) if s not in seeds]
        phases["directed"] = run_stage(d_path, engine, Namespace(**{**vars(args), "workers": 1}),
                                       "directed", alternate_seeds, targets=missing)
        rewards.extend(index_tasks([d_path], missing, "reward", limit=1))
        paths.append(d_path)
    upgrades = index_tasks(natural_paths, set(), "upgrade", limit=1, statuses=completed)
    if upgrades:
        path, offset, step, cards = upgrades[0]
        upgrades = [(path, offset, step, cards[:1])]
    # Exercise reuse with a second legal target on one selected reward screen.
    if rewards:
        path, offset, step, cards = rewards[0]
        with path.open("rb") as stream:
            stream.seek(offset)
            screen = next(s for s in json.loads(stream.readline())["screens"] if s["step"] == step)
        main = {card for card, _ in cards}
        extra = sorted({a["card_id"] for a in screen["candidates"] if "card_id" in a} - main)
        if extra:
            rewards[0] = (path, offset, step, tuple(sorted((*cards, (extra[0], None)))))
    phases["branch"] = run_stage(b_path, engine, args, "branch", rewards + upgrades)

    points = index_tasks(natural_paths, MAIN_TARGETS, limit=1, combat=True, statuses=completed)
    found = {card for _, _, _, cards in points for card, _ in cards}
    tasks = [("natural", point) for point in points]
    tasks.extend(("constructed", (card, None, 0)) for card in sorted(MAIN_TARGETS - found))
    tarot_points = index_tasks(natural_paths, tarot, limit=1, combat=True, statuses=completed)
    if tarot_points:
        path, offset, step, cards = tarot_points[0]
        tasks.append(("natural", (path, offset, step, cards[:1])))
    else:
        tasks.append(("generated", tarot))
    phases["probe"] = run_stage(p_path, engine, args, "probe", tasks)

    summary = aggregate(out, catalog_path, paths, [b_path], [p_path], include_directed=True)
    natural = [dict(seed=r["seed"], elapsed_seconds=r["elapsed_seconds"], **r["result"]) for r in rows(t_path)]
    directed = [dict(seed=r["seed"], **r["result"]) for r in rows(d_path)] if d_path.exists() else []
    all_branches = list(rows(b_path))
    all_probes = list(rows(p_path))
    tarot_point = next((p for p in all_probes if p["card_id"] in tarot), None)
    benchmarks = {}
    for card in sorted(MAIN_TARGETS | ({tarot_point["card_id"]} if tarot_point else set())):
        meta = next(r for r in catalog if r["card_id"] == card)
        bs = [r for r in all_branches if r["card_id"] == card and r["kind"] == "reward"]
        ps = [r for r in all_probes if r["card_id"] == card]
        is_tarot = card in tarot
        benchmarks[card] = dict(
            name=meta["name_zhs"], vocab_index=meta["vocab_index"],
            reward_source=bs[0]["source"] if bs else None,
            original_replay_match=any(r["arm"] == "ORIGINAL_REPLAY" and r["valid"] for r in bs),
            full_branch=all(any(r["arm"] == arm and r["valid"] for r in bs)
                            for arm in ("TAKE_TARGET", "SKIP", "TAKE_BEST_ALT")) if not is_tarot else None,
            probe_source=ps[0]["source"] if ps else None,
            combat_pair=any(p["valid"] for p in ps),
        )
    complete = len(natural) == len(seeds) and all(r["status"] == "complete" for r in natural)
    errors = sum(r["status"] == "engine_error" for r in natural + directed)
    errors += sum(r["result"]["status"] == "engine_error" for r in all_branches)
    errors += sum(a["result"]["status"] == "engine_error" for p in all_probes for a in p["arms"])
    upgrade_pass = all(any(r["kind"] == "upgrade" and r["arm"] == arm and r["valid"] for r in all_branches)
                       for arm in ("UPGRADE_TARGET", "NO_UPGRADE_TARGET"))
    reuse = Counter(r["arm"] for r in all_branches if r.get("reused_from"))
    checks = dict(natural_runs=complete, assets=True, shared_reward_root=reuse["ORIGINAL_REPLAY"] > 0 and reuse["SKIP"] > 0,
                  main_benchmarks=all(benchmarks[c]["full_branch"] and benchmarks[c]["original_replay_match"]
                                      and benchmarks[c]["combat_pair"] for c in MAIN_TARGETS),
                  tarot_benchmark=bool(tarot_point and benchmarks[tarot_point["card_id"]]["combat_pair"]),
                  upgrade_branch=upgrade_pass, aggregation=bool(summary),
                  no_engine_errors=errors == 0)
    measurements = [read_json(out / phase["resource_report"]) for phase in phases.values() if phase["workers"]]
    resources = {key: fn(m[key] for m in measurements) for key, fn in (
        ("system_peak_commit_bytes", max), ("system_min_commit_free_bytes", min),
        ("system_min_ram_free_bytes", min), ("combined_peak_working_set_bytes", max),
        ("combined_peak_private_bytes", max),
    )}
    report = dict(passed=all(checks.values()), checks=checks, benchmarks=benchmarks, asset_coverage=coverage["coverage"],
                  natural=sorted(natural, key=lambda r: r["seed"]), workers=args.workers, phases=phases,
                  reused_arms=reuse, resources=resources,
                  directed_seeds=[r["seed"] for r in directed], engine_error_count=errors, summary_rows=len(summary),
                  branch_arms=[dict(card_id=r["card_id"], arm=r["arm"], status=r["result"]["status"],
                                    elapsed_seconds=r["elapsed_seconds"], reused_from=r["reused_from"]) for r in all_branches],
                  elapsed_seconds=round(time.perf_counter() - started, 2))
    # Compare deterministic outcomes, tapes and observed root digests across worker counts.
    evidence = []
    for path, keys in (
        (t_path, ("seed", "result", "tape", "screens", "combat_nodes")),
        (b_path, ("seed", "node", "card_id", "arm", "result", "tape", "valid")),
        (p_path, ("seed", "node", "card_id", "valid", "hp_delta", "survived_delta", "potion_delta")),
    ):
        evidence.append(sorted(signature({key: row[key] for key in keys}) for row in rows(path)))
    report["evidence_sha256"] = signature(evidence)
    return report


def smoke_test(args, out, engine_for):
    seeds = eval_seeds(args.seeds, args.seed_start, args.num_seeds)
    if not 2 <= len(seeds) <= 4 or not 0 <= args.directed_limit <= 32:
        raise ValueError("Smoke requires two to four natural seeds and at most 32 directed roots")
    workers = min(args.workers, len(seeds))
    ensure_headroom((1 + 2 * workers) * GIB, (1 + workers) * GIB)
    engine = engine_for(args, out)
    assets = assets_for(args, engine)
    report = smoke_pipeline(args, out, engine, seeds, *assets)
    if args.compare_serial and args.workers > 1 and report["passed"]:
        serial = out / "serial"
        serial.mkdir()
        baseline = smoke_pipeline(Namespace(**{**vars(args), "workers": 1}), serial, engine, seeds, *assets)
        write_json(serial / "smoke_report.json", baseline)
        same = baseline["evidence_sha256"] == report["evidence_sha256"]
        report["checks"]["serial_evidence_match"] = same and baseline["passed"]
        report["passed"] = all(report["checks"].values())
        report["serial_comparison"] = dict(
            serial_seconds=baseline["elapsed_seconds"], parallel_seconds=report["elapsed_seconds"],
            end_to_end_speedup=round(baseline["elapsed_seconds"] / report["elapsed_seconds"], 3),
            telemetry_speedup=round(baseline["phases"]["telemetry"]["elapsed_seconds"] /
                                     report["phases"]["telemetry"]["elapsed_seconds"], 3),
        )
    write_json(out / "smoke_report.json", report)
    print(f"Smoke {'PASS' if report['passed'] else 'FAIL'}: {report['checks']}", flush=True)
    return 0 if report["passed"] else 1
