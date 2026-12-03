"""Select and dispatch the FE11426000 video evaluation batches."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import math
import shutil
import subprocess
import sys
import time

from .aggregate import EXPECTED_ARMS, Table
from .common import (ASSETS, CKPT, CREATE_NO_WINDOW, GAME, GIB, NATIVE, ROOT, VERSION, VOCAB,
                     digest, memory, out_dir, read_json, rows, signature, write_json, write_row)
from .counterfactual import constructed_spec, index_tasks

FOCUS = ("OPTIMISM", "TWIN_SHOT", "ARROW_STAB", "FLORESCENCE", "GROWTH", "HARMONIC_SHIELD",
         "RECALL", "TRICK_SHOT", "TUNE", "WAH_KI", "THE_SHOT")
FILL_CHANGES = {"behavior_changed", "stat_changed", "text_changed"}
PROBE = ("OPTIMISM", "THE_SUN", "JUSTICE")
CATALOG = ASSETS / "catalog_v114.json"
CLI = ROOT / "scripts/run_fool_v114_card_eval.py"
WORKDIR = ROOT / "runs/fool-v114-fast-26000"


def choose_cards(catalog, games):
    table = Table(catalog)
    reward, fire = Counter(), Counter()
    for game in games:
        table.natural(game)
        for screen in game["screens"]:
            cards = {a["card_id"] for a in screen["candidates"] if "card_id" in a}
            if screen["kind"] == "reward":
                reward.update(cards)
            elif screen["kind"] == "upgrade":
                fire.update(cards)
    meta = table.catalog
    assert set(FOCUS[2:]) == {c for c, m in meta.items() if m["v114_change_type"] == "reworked"}
    offers = {c: table.counts[c, None, None]["offers"] for c in meta}
    picks = {c: table.counts[c, None, None]["picks"] for c in meta}
    changed = {c for c, m in meta.items() if m["v114_change_type"] != "unchanged"}
    reward_cards = {c for c, m in meta.items() if m["singleplayer_obtainable"]
                    and m["singleplayer_availability"] == "reward_or_shop" and reward[c]}
    contrast = [c for c in reward_cards if offers[c] >= 8]
    top = sorted(contrast, key=lambda c: (-picks[c] / offers[c], -offers[c], c))[:4]
    bottom = sorted(set(contrast) - set(top),
                    key=lambda c: (picks[c] / offers[c], c not in changed, -offers[c], c))[:4]
    focus = [c for c in FOCUS if reward[c]]
    filler = sorted((c for c in reward_cards if meta[c]["v114_change_type"] in FILL_CHANGES),
                    key=lambda c: (-offers[c], c))
    deep = list(dict.fromkeys([*focus, *top, *bottom, *filler]))[:40]
    rest = sorted((changed & reward_cards) - set(deep), key=lambda c: (-offers[c], c))
    upgrade = sorted((c for c in changed if fire[c]), key=lambda c: (-fire[c], c))[:10]
    return dict(deep=deep, rest=rest, fire=upgrade, focus=focus,
                focus_without_reward_root=[c for c in FOCUS if c not in focus],
                contrast_high=top, contrast_low=bottom,
                roots_per_card=dict(deep=6, rest=1, fire=2),
                sample_seed=114, selection_statuses=dict(table.game_status),
                rate_denominator="complete natural games; unopened reward offers count as unpicked",
                cards={c: dict(name_zhs=m["name_zhs"], change_type=m["v114_change_type"],
                               offers=offers[c], picks=picks[c], reward_candidates=reward[c],
                               upgrade_candidates=fire[c]) for c, m in meta.items()})


def batches(cards):
    if not cards:
        return
    size, extra = divmod(len(cards), math.ceil(len(cards) / 5))
    offset = 0
    while offset < len(cards):
        width = size + (extra > 0)
        yield cards[offset:offset + width]
        offset += width
        extra -= 1


def write_manifest(out, start):
    upstream = ROOT / "vendor/sts2headless-v0.114.0/engine/Sts2Headless"
    compiled = [p for p in upstream.rglob("*.cs")
                if not {"bin", "obj"}.intersection(p.relative_to(upstream).parts)
                and p.relative_to(upstream).as_posix() not in {"Program.cs", "VirtualFs.cs", "Engine/StateProbe.cs"}]
    files = sorted([*compiled, *NATIVE.glob("*.cs"), *NATIVE.glob("*.csproj"), CLI,
                    *Path(__file__).parent.glob("*.py")])
    hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in files}
    build = out / "native-build"
    assets = [CKPT, CATALOG, GAME / "sts2.dll", VOCAB, VOCAB.with_name("no_downside_relics.txt"),
              *(build / name for name in ("FoolCardEval.dll", "FoolCardEval.deps.json", "FoolCardEval.runtimeconfig.json"))]
    checks = {p.relative_to(ROOT).as_posix(): digest(p) for p in assets}
    write_json(out / "manifest.json", dict(game_version=VERSION, ascension=10, character="FOOL",
               device="cpu", policy="r3-fp32-greedy", model_sha256=checks[CKPT.relative_to(ROOT).as_posix()],
               catalog_sha256=checks[CATALOG.relative_to(ROOT).as_posix()],
               source_sha256=signature(hashes), sources=hashes, assets=checks,
               natural=start, seed_isolation=["R3 regression", "R3 training", "prior card eval smoke telemetry"],
               deadline_minutes=dict(deep=95, rest=100, total=115)))


def recover_shards(directory, filename):
    """Expose complete, flushed records from interrupted workers without editing raw shards."""
    output = directory / filename
    if output.is_file():
        return output
    shards = sorted((directory / "shards").glob(f"{Path(filename).stem}.w*.jsonl"))
    if not shards:
        return None
    with output.open("xb") as dest:
        for shard in shards:
            with shard.open("rb") as stream:
                for line in stream:
                    if line.endswith(b"\n"):
                        dest.write(line)
    return output


def reconcile_branches(paths, output=None):
    best = {}
    for path in paths:
        groups = defaultdict(list)
        for row in rows(path):
            key = (row["source"], row["seed"], row["kind"], row["card_id"], row["node"]["step"])
            groups[key].append(row)
        for key, group in groups.items():
            if len(group) > len(best.get(key, [])):
                best[key] = group
    if output:
        with output.open("x", encoding="utf-8", newline="\n") as stream:
            for group in best.values():
                for row in group:
                    write_row(stream, row)
    return sum({row["arm"] for row in group} == EXPECTED_ARMS[key[2]] for key, group in best.items())


class Batch:
    def __init__(self, out, start, events):
        self.out = out
        self.start = start["start_monotonic"]
        self.events = events
        self.engine = out / "native-build/FoolCardEval.dll"
        self.telemetry = out / "telemetry.jsonl"
        self.estimate = None
        self.skip_stages = []
        self.stages = []
        self.peak_output_bytes = 0

    def elapsed(self):
        return time.monotonic() - self.start

    def log(self, event, **fields):
        write_row(self.events, dict(event=event, elapsed_seconds=round(self.elapsed(), 3), **fields))

    def sample_output(self):
        total = 0
        for path in self.out.rglob("*"):
            try:
                if path.is_file():
                    total += path.stat().st_size
            except FileNotFoundError:
                continue
        self.peak_output_bytes = max(self.peak_output_bytes, total)
        return total

    def workers(self, deadline):
        until = min(time.monotonic() + 45, deadline)
        prefer_two = min(time.monotonic() + 8, until)
        while time.monotonic() < until:
            state = memory()
            commit, ram = state["commit_free_bytes"] / GIB, state["ram_free_bytes"] / GIB
            if commit >= 5 and ram >= 3:
                return 2
            if time.monotonic() >= prefer_two and commit >= 3 and ram >= 2:
                return 1
            time.sleep(2)
        return 0

    def dispatch(self, name, command, args, end_minute, workers=None, filename=None):
        directory = self.out / name
        directory.mkdir(exist_ok=False)
        deadline = self.start + end_minute * 60
        cmd = [sys.executable, "-B", "-X", "utf8", CLI, command, "--out", directory, *args]
        if workers is not None:
            cmd.extend(["--engine", self.engine, "--checkpoint", CKPT, "--workers", str(workers)])
        self.log("dispatch", name=name, workers=workers, command=[str(x) for x in cmd], deadline_minutes=end_minute)
        start = time.monotonic()
        timed_out = False
        creationflags = CREATE_NO_WINDOW
        with (directory / "batch.log").open("xb") as output:
            with subprocess.Popen(cmd, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                                  creationflags=creationflags) as child:
                while True:
                    try:
                        code = child.wait(timeout=min(15, max(0.1, deadline - time.monotonic())))
                        break
                    except subprocess.TimeoutExpired:
                        self.sample_output()
                        if time.monotonic() < deadline:
                            continue
                        timed_out = True
                        subprocess.run(["taskkill.exe", "/PID", str(child.pid), "/T", "/F"],
                                       creationflags=creationflags, capture_output=True, timeout=10)
                        code = child.wait(timeout=10)
                        break
        result = recover_shards(directory, filename) if filename else None
        self.sample_output()
        self.stages.append(dict(name=name, exit_code=code, timed_out=timed_out, workers=workers,
                                seconds=round(time.monotonic() - start, 2),
                                output=result.relative_to(self.out).as_posix() if result else None))
        self.log("stage_done", **self.stages[-1])
        return result

    def branch(self, name, cards, kind, per_card, end_minute):
        tasks = index_tasks([self.telemetry], set(cards), kind, limit=per_card)
        roots = sum(len(task[3]) for task in tasks)
        deadline = self.start + end_minute * 60
        workers = self.workers(deadline)
        if not workers:
            self.skip_stages.append(name)
            self.log("stage_deferred", name=name, cards=cards, reason="memory_gate")
            return None
        if self.estimate and kind == "reward" and name.startswith("deep_"):
            projected = roots * self.estimate / workers
            if time.monotonic() + projected > deadline:
                self.skip_stages.append(name)
                self.log("stage_deferred", name=name, cards=cards, reason="wall_guard",
                         projected_seconds=round(projected, 2))
                return None
        args = ["--telemetry", self.telemetry, "--kind", kind, "--per-card", str(per_card), "--cards", *cards]
        paths = []
        recorded = no_progress = attempt = 0
        compute_cost = 0
        while workers and time.monotonic() < deadline:
            label = name if attempt == 0 else f"{name}_r{attempt:02d}"
            excluded = ["--exclude-recorded", *paths] if paths else []
            output = self.dispatch(label, "run-branch-cf", [*args, *excluded], end_minute, workers, "branch_cf.jsonl")
            stage = self.stages[-1]
            compute_cost += stage["seconds"] * workers
            if output:
                paths.append(output)
            before = recorded
            recorded = reconcile_branches(paths)
            if stage["timed_out"] or recorded >= roots or stage["exit_code"] == 0:
                break
            log_text = (self.out / label / "batch.log").read_text(encoding="utf-8", errors="replace")
            if "ResourceLimit" not in log_text:
                break
            no_progress = no_progress + 1 if recorded == before else 0
            if no_progress >= 4:
                break
            self.log("branch_resource_retry", name=name, recorded_roots=recorded, planned_roots=roots)
            attempt += 1
            workers = self.workers(deadline)
        self.log("branch_coverage", name=name, recorded_roots=recorded, planned_roots=roots)
        if roots and recorded == roots and name.startswith("deep_"):
            observed = compute_cost / roots
            self.estimate = observed if self.estimate is None else 0.6 * observed + 0.4 * self.estimate
        if len(paths) > 1:
            merged = self.out / name / "branch_cf_reconciled.jsonl"
            reconcile_branches(paths, merged)
            return merged
        return paths[0] if paths else None

    def natural(self, start):
        initial = self.out / "telemetry_initial.jsonl"
        if not initial.exists():
            initial = recover_shards(self.out, "telemetry.jsonl")
        if not initial:
            raise RuntimeError("Natural stage produced no shard evidence")
        games = {row["seed"]: row for row in rows(initial)}
        wanted = start["seeds"]
        cutoff = self.start + 36 * 60
        attempt = 0
        while (missing := [seed for seed in wanted if seed not in games]) and time.monotonic() < cutoff:
            workers = self.workers(cutoff)
            if not workers:
                self.log("telemetry_waiting_on_memory", seeds_saved=len(games), seeds_pending=len(missing))
                continue
            attempt += 1
            path = self.dispatch(f"telemetry_resume{attempt:02d}", "run-telemetry", ["--seeds", *missing],
                                 36, workers, "telemetry.jsonl")
            if not path:
                continue
            for row in rows(path):
                if row["seed"] not in missing or row["seed"] in games:
                    raise ValueError(f"Duplicate or unexpected resumed seed {row['seed']}")
                games[row["seed"]] = row
            self.log("telemetry_recovered", seeds_saved=len(games), seeds_pending=len(wanted) - len(games))
        if not set(games) <= set(wanted):
            raise ValueError("Unexpected telemetry seed identities")
        if initial != self.telemetry:
            with self.telemetry.open("x", encoding="utf-8", newline="\n") as stream:
                for seed in wanted:
                    if seed in games:
                        write_row(stream, games[seed])
        return list(games.values())

    def probes(self):
        outputs = []
        workers = self.workers(self.start + 109 * 60)
        if not workers:
            self.log("stage_deferred", name="probe", reason="memory_gate")
            self.skip_stages.append("probe")
            return outputs
        path = self.dispatch("probe", "run-combat-probe",
                             ["--telemetry", self.telemetry, "--per-card", "2", "--construct", "--cards", *PROBE],
                             110, workers, "combat_probe.jsonl")
        if path:
            outputs.append(path)
        counts = Counter(row["card_id"] for row in rows(path) if row["valid"]) if path else Counter()
        for i, card in enumerate(PROBE):
            for j in range(2 - counts[card]):
                if self.elapsed() >= 110 * 60:
                    return outputs
                workers = self.workers(self.start + 110 * 60)
                if not workers:
                    return outputs
                seed = f"FE114{26100 + 2*i + j:05d}"
                spec = self.out / f"probe_spec_{card.lower()}_{j+1}.json"
                write_json(spec, constructed_spec(card, seed=seed))
                path = self.dispatch(f"probe_{card.lower()}_{j+1}", "run-combat-probe",
                                     ["--cards", card, "--spec", spec, "--construct"],
                                     110, 1, "combat_probe.jsonl")
                if path:
                    outputs.append(path)
        return outputs

    def run(self, selection):
        branches = []
        deep_done = True
        for i, cards in enumerate(batches(selection["deep"]), 1):
            path = self.branch(f"deep_b{i:02d}", cards, "reward", 6, 95)
            if path:
                branches.append(path)
            if not path or self.stages[-1]["timed_out"] or self.elapsed() >= 95 * 60:
                deep_done = False
                break
        if deep_done:
            for i, cards in enumerate(batches(selection["rest"]), 1):
                if self.elapsed() >= 100 * 60:
                    self.skip_stages.append("rest")
                    break
                path = self.branch(f"rest_b{i:02d}", cards, "reward", 1, 100)
                if path:
                    branches.append(path)
                if not path or self.stages[-1]["timed_out"]:
                    break
        else:
            self.skip_stages.append("rest")
        if selection["fire"]:
            path = self.branch("fire", selection["fire"], "upgrade", 2, 108)
            if path:
                branches.append(path)
        probes = self.probes()
        args = ["--catalog", CATALOG, "--telemetry", self.telemetry, "--include-directed"]
        if branches:
            args.extend(["--branches", *branches])
        if probes:
            args.extend(["--probes", *probes])
        self.dispatch("summary", "aggregate", args, 111)
        return branches, probes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = out_dir(args.out)
    if out != WORKDIR:
        raise ValueError(f"This batch is pinned to {WORKDIR}")
    start = read_json(out / "telemetry_start.json")
    write_manifest(out, start)
    with (out / "dispatch.jsonl").open("x", encoding="utf-8", newline="\n") as events:
        batch = Batch(out, start, events)
        batch.log("awaiting_telemetry")
        while not (out / "telemetry_exit.json").is_file():
            if batch.elapsed() > 95 * 60:
                raise TimeoutError("Natural batch did not finish by the deep dispatch deadline")
            time.sleep(2)
        result = read_json(out / "telemetry_exit.json")
        games = batch.natural(start)
        telemetry = batch.telemetry
        telemetry_seconds = batch.elapsed()
        counts = Counter(g["result"]["status"] for g in games)
        batch.log("telemetry_done", **result, seeds=len(games), statuses=counts,
                  wins=sum(g["result"]["won"] is True for g in games))
        selection = choose_cards(read_json(CATALOG), games)
        del games
        write_json(out / "card_selection.json", selection)
        batch.log("selection_done", deep=len(selection["deep"]), rest=len(selection["rest"]), fire=len(selection["fire"]))
        branches, probes = batch.run(selection)
        from .extract_highlights import extract
        deadline = batch.start + 114.75 * 60
        extract(out, telemetry, branches, probes, deadline)
        reports = [read_json(p) for p in out.rglob("resources-*.json") if ".blocked-" not in p.name]
        final_bytes = batch.sample_output()
        write_json(out / "batch_report.json", dict(
            elapsed_seconds=round(batch.elapsed(), 3), telemetry_seconds=round(telemetry_seconds, 3),
            stages=batch.stages, deferred_stages=batch.skip_stages,
            peak_system_commit_bytes=max((r["system_peak_commit_bytes"] for r in reports), default=None),
            minimum_commit_headroom_bytes=min((r["system_min_commit_free_bytes"] for r in reports), default=None),
            minimum_ram_headroom_bytes=min((r["system_min_ram_free_bytes"] for r in reports), default=None),
            peak_combined_private_bytes=max((r["combined_peak_private_bytes"] for r in reports), default=None),
            peak_combined_working_set_bytes=max((r["combined_peak_working_set_bytes"] for r in reports), default=None),
            output_file_bytes=final_bytes, sampled_peak_output_bytes=batch.peak_output_bytes,
            free_disk_bytes=shutil.disk_usage(out).free,
        ))
        batch.log("complete")


if __name__ == "__main__":
    main()
