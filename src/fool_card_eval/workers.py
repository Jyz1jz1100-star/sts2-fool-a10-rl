"""Windows spawn workers with isolated engines and append-only shards."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
import shutil
import tempfile
import time

from .common import GIB, ResourceLimit, ResourceMonitor, ensure_headroom, read_json, write_row
from .counterfactual import (branch_eval, combat_eval, constructed_spec, generated_tarot_node,
                             load_tasks, locate_constructed)
from .runtime import Runtime, play_telemetry, telemetry

_slots = None
_halted = None


def init_worker(slots, halted):
    global _slots, _halted
    _slots, _halted = slots, halted


class WorkerGuard:
    def __init__(self, lane):
        self.slot = 2 * lane

    @property
    def child(self):
        return _slots[self.slot + 1]

    @child.setter
    def child(self, pid):
        _slots[self.slot + 1] = pid

    def check(self, startup=False):
        if _halted.is_set():
            raise ResourceLimit("Batch stopped after RAM or Commit breached the runtime reserve")
        ensure_headroom(GIB, GIB)


def shard_path(path, lane):
    return path.parent / "shards" / f"{path.stem}.w{lane}.jsonl"


def merge_shards(path, shards):
    if path.exists():
        raise FileExistsError(path)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}-", suffix=".partial")
    try:
        with os.fdopen(fd, "wb") as dest:
            for shard in shards:
                with shard.open("rb") as src:
                    shutil.copyfileobj(src, dest, length=1024 * 1024)
            dest.flush()
            os.fsync(dest.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def directed_rows(rt, seeds, path, stop_targets):
    # Keep probing only for targets missing from natural evidence.
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        missing = set(stop_targets)
        for seed in seeds:
            row = play_telemetry(rt, seed, "directed", stop_targets=missing)
            write_row(stream, row)
            yield row
            missing -= {action.get("card_id") for screen in row["screens"] if screen["kind"] == "reward"
                        for action in screen["candidates"]}
            if not missing:
                break


def probe_tasks(rt, tasks):
    for kind, task in tasks:
        if kind == "natural":
            yield from load_tasks(rt, [task], combat=True)
        elif kind == "generated":
            point = generated_tarot_node(rt, task)
            if point:
                yield point
        else:
            card, spec_path, upgrade = task
            spec = read_json(spec_path) if spec_path else constructed_spec(card, upgraded=upgrade)
            point = locate_constructed(rt, card, spec)
            if point:
                yield point


def run_lane(lane, workers, path, engine, checkpoint, search, phase, tasks, options):
    started = time.perf_counter()
    _slots[2 * lane] = os.getpid()
    try:
        with Runtime(path.parent, engine, checkpoint, WorkerGuard(lane), search, lane, workers) as rt:
            shard = path if options.get("direct_output") else shard_path(path, lane)
            if phase == "telemetry":
                records = telemetry(rt, tasks, shard, options.get("source", "natural"),
                                    compact=options.get("compact", False), no_sl=options.get("no_sl", False))
            elif phase == "directed":
                records = directed_rows(rt, tasks, shard, options["targets"])
            elif phase == "branch":
                records = branch_eval(rt, load_tasks(rt, tasks), shard)
            else:
                records = combat_eval(rt, probe_tasks(rt, tasks), shard, options.get("ban", "turn"))
            count = sum(1 for _ in records)
        return dict(lane=lane, pid=os.getpid(), tasks=len(tasks), rows=count,
                    elapsed_seconds=round(time.perf_counter() - started, 4))
    finally:
        _slots[2 * lane:2 * lane + 2] = [0, 0]


def run_stage(path, engine, args, phase, tasks, **options):
    """Dispatch one batch per lane. Each reward screen stays on one lane."""
    if path.exists():
        raise FileExistsError(path)
    workers = min(args.workers, len(tasks))
    if not workers:
        with path.open("x", encoding="utf-8"):
            pass
        return dict(elapsed_seconds=0, workers=0, lanes=[])
    direct_output = phase == "telemetry" and workers == 1 and options.get("compact")
    if not direct_output:
        (path.parent / "shards").mkdir(exist_ok=True)
    shards = [] if direct_output else [shard_path(path, lane) for lane in range(workers)]
    options["direct_output"] = direct_output
    if any(shard.exists() for shard in shards):
        raise FileExistsError("Shard evidence already exists. Use a fresh output directory")
    ctx = multiprocessing.get_context("spawn")
    slots = ctx.Array("L", workers * 2)
    halted = ctx.Event()
    started = time.perf_counter()
    # The recorded single CPU lane peaked at 1.33 GiB private. Budget 1.5 GiB
    # for compact inference plus the normal 1 GiB runtime reserve.
    minimum = 5 * GIB // 2 if direct_output else None
    with ResourceMonitor(path.parent, minimum=minimum, workers=workers, name=f"resources-{path.stem}",
                         slots=slots, halted=halted) as monitor:
        with ProcessPoolExecutor(workers, mp_context=ctx, initializer=init_worker,
                                 initargs=(slots, halted), max_tasks_per_child=1) as pool:
            jobs = [pool.submit(run_lane, lane, workers, path, engine, args.checkpoint,
                                args.search, phase, tasks[lane::workers], options)
                    for lane in range(workers)]
            reports = [job.result() for job in jobs]
    if not direct_output:
        merge_shards(path, shards)
    return dict(elapsed_seconds=round(time.perf_counter() - started, 4), workers=workers, lanes=reports,
                resource_report=monitor.report_path.name)
