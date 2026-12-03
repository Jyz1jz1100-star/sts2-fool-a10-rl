"""Resume the video batch after a temporary Windows Commit shortage."""

from collections import Counter
from pathlib import Path
import shutil
import time

from .common import ROOT, digest, read_json, rows, write_json
from .counterfactual import index_tasks
from .extract_highlights import extract
from .fast_batch import Batch, CATALOG, PROBE, WORKDIR, batches, reconcile_branches


def preferred_branch(out, name):
    for filename in ("branch_cf_reconciled.jsonl", "branch_cf.jsonl"):
        path = out / name / filename
        if path.is_file():
            return [path]
    return []


def resume_branch(batch, name, cards, kind, per_card, cutoff):
    out = batch.out
    paths = preferred_branch(out, name)
    roots = sum(len(x[3]) for x in index_tasks([batch.telemetry], set(cards), kind, limit=per_card))
    recorded = reconcile_branches(paths)
    deadline = batch.start + cutoff * 60
    attempt = 0
    initial_paths = len(paths)
    args = ["--telemetry", batch.telemetry, "--kind", kind, "--per-card", str(per_card), "--cards", *cards]
    while recorded < roots and time.monotonic() < deadline:
        workers = batch.workers(deadline)
        if not workers:
            batch.log("memory_wait", name=name, planned_roots=roots, recorded_roots=recorded)
            continue
        stage = name
        while (out / stage).exists():
            attempt += 1
            stage = f"{name}_r{attempt:02d}"
        exclude = ["--exclude-recorded", *paths] if paths else []
        path = batch.dispatch(stage, "run-branch-cf", [*args, *exclude], cutoff, workers, "branch_cf.jsonl")
        if path:
            paths.append(path)
        recorded = reconcile_branches(paths)
        event = batch.stages[-1]
        batch.log("branch_coverage", name=name, planned_roots=roots, recorded_roots=recorded)
        if event["timed_out"]:
            break
        stderr = (out / stage / "batch.log").read_text(encoding="utf-8", errors="replace")
        if event["exit_code"] and "ResourceLimit" not in stderr and recorded < roots:
            break
    if recorded < roots:
        batch.skip_stages.append(name)
        batch.log("stage_deferred", name=name, planned_roots=roots, recorded_roots=recorded,
                  reason="wall_guard" if time.monotonic() >= deadline else "stage_error")
    if len(paths) > 1 and len(paths) > initial_paths:
        final = out / name / "branch_cf_final.jsonl"
        reconcile_branches(paths, final)
        return final, recorded == roots
    return (paths[0] if paths else None), recorded == roots


def finish(batch, selection):
    branches = []
    deep_complete = True
    for i, cards in enumerate(batches(selection["deep"]), 1):
        path, complete = resume_branch(batch, f"deep_b{i:02d}", cards, "reward", 6, 95)
        if path:
            branches.append(path)
        deep_complete &= complete
    if deep_complete:
        for i, cards in enumerate(batches(selection["rest"]), 1):
            path, _ = resume_branch(batch, f"rest_b{i:02d}", cards, "reward", 1, 100)
            if path:
                branches.append(path)
    else:
        batch.skip_stages.append("rest")
    path, _ = resume_branch(batch, "fire", selection["fire"], "upgrade", 2, 108)
    if path:
        branches.append(path)
    probes = sorted(batch.out.glob("probe*/combat_probe.jsonl"))
    counts = Counter(r["card_id"] for p in probes for r in rows(p) if r["valid"])
    if not all(counts[card] == 2 for card in PROBE):
        batch.log("probe_coverage", recorded=dict(counts))
    summary = batch.out / "summary"
    summary.rename(batch.out / "summary_at_memory_hold")
    args = ["--catalog", CATALOG, "--telemetry", batch.telemetry, "--include-directed", "--branches", *branches,
            "--probes", *probes]
    batch.dispatch("summary", "aggregate", args, 111)
    deadline = batch.start + 114.75 * 60
    extract(batch.out, batch.telemetry, branches, probes, deadline)
    return branches, probes


def main():
    out = WORKDIR
    prior_path = out / "batch_report.json"
    while not prior_path.is_file():
        time.sleep(2)
    prior = read_json(prior_path)
    start = read_json(out / "telemetry_start.json")
    with (out / "dispatch_resume.jsonl").open("x", encoding="utf-8", newline="\n") as events:
        batch = Batch(out, start, events)
        batch.log("resume_after_memory_hold")
        branches, probes = finish(batch, read_json(out / "card_selection.json"))
        resources = [read_json(p) for p in out.rglob("resources-*.json") if ".blocked-" not in p.name]
        final_bytes = batch.sample_output()
        report = dict(
            elapsed_seconds=round(batch.elapsed(), 3), telemetry_seconds=prior["telemetry_seconds"],
            stages=prior["stages"] + batch.stages, initial_deferred_stages=prior["deferred_stages"],
            deferred_stages=batch.skip_stages,
            peak_system_commit_bytes=max(r["system_peak_commit_bytes"] for r in resources),
            minimum_commit_headroom_bytes=min(r["system_min_commit_free_bytes"] for r in resources),
            minimum_ram_headroom_bytes=min(r["system_min_ram_free_bytes"] for r in resources),
            peak_combined_private_bytes=max(r["combined_peak_private_bytes"] for r in resources),
            peak_combined_working_set_bytes=max(r["combined_peak_working_set_bytes"] for r in resources),
            output_file_bytes=final_bytes, sampled_peak_output_bytes=max(batch.peak_output_bytes,
                                                                       prior["sampled_peak_output_bytes"]),
            free_disk_bytes=shutil.disk_usage(out).free,
            branches=[p.relative_to(out).as_posix() for p in branches],
            probes=[p.relative_to(out).as_posix() for p in probes],
            followup_source=Path(__file__).relative_to(ROOT).as_posix(), followup_source_sha256=digest(Path(__file__)),
        )
        prior_path.rename(out / "batch_report_at_memory_hold.json")
        write_json(prior_path, report)
        batch.log("complete")


if __name__ == "__main__":
    main()
