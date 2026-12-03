"""Execute the paired FoOL A10 experiment with atomic per-seed checkpoints."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback

from .common import (CKPT, GIB, ROOT, build_native, digest, ensure_headroom, json_text, memory,
                     process_memory, read_json, write_json)
from .dual_engine import DLL, DLL_HASH, MODEL, MODEL_HASH, Format29Runtime, stage_engine
from .dual_seeds import SMOKE_SEEDS, audit, seed_bank
from .runtime import Runtime, play_telemetry

ARMS = ("v25000_greedy", "f29_32sim")
OUT = ROOT / "runs/fool-v114-dual200-20261130"
GREEDY_DLL = Path("greedy_engine/native-build/FoolCardEval.dll")
GREEDY_MODEL_HASH = "2a004e45b09c056bd2365a6e9508a86eaaca43c7e786aa51735bb033153ecc1d"
MODEL_SOURCES = ((CKPT, GREEDY_MODEL_HASH), (MODEL, MODEL_HASH))
_slots = _halted = None


@contextmanager
def batch_lock(path):
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield


def initialize(slots, halted):
    global _slots, _halted
    _slots, _halted = slots, halted


class Guard:
    def __init__(self, lane):
        self.index = 6 * lane
        _slots[self.index] = os.getpid()

    @property
    def child(self):
        return _slots[self.index + 1]

    @child.setter
    def child(self, pid):
        self.set_engines([pid])

    def set_engines(self, pids):
        _slots[self.index + 1:self.index + 6] = [*pids, *([0] * (5 - len(pids)))]

    def check(self, startup=False):
        if _halted.is_set():
            raise RuntimeError("Batch Commit/RAM or GPU reserve exhausted")
        ensure_headroom((2 if startup else 1) * GIB, (2 if startup else 1) * GIB)

    def close(self):
        _slots[self.index:self.index + 6] = [0] * 6


def gpu_sample():
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=8)
    name, total, used, utilization = (part.strip() for part in gpu.stdout.strip().split(","))
    return dict(name=name, total_mib=int(total), used_mib=int(used), utilization_pct=int(utilization))


class BatchResources:
    def __init__(self, out, slots, halted, workers, device):
        self.out, self.slots, self.halted, self.workers, self.device = out, slots, halted, workers, device
        self.stop = threading.Event()
        self.started = time.perf_counter()
        self.initial = memory()
        ensure_headroom((2 + 2 * workers) * GIB, (1 + workers) * GIB, self.initial)
        self.gpu_start = gpu_sample() if device == "cuda" else None
        if self.gpu_start and ("4070" not in self.gpu_start["name"] or
                               self.gpu_start["total_mib"] - self.gpu_start["used_mib"] < 1400 * workers):
            raise ValueError(f"Insufficient GPU headroom for {workers} lanes: {self.gpu_start}")
        self.peak_commit = self.initial["commit_bytes"]
        self.min_commit = self.initial["commit_free_bytes"]
        self.min_ram = self.initial["ram_free_bytes"]
        self.peak_gpu = self.gpu_start["used_mib"] if self.gpu_start else None
        self.peak_private = self.peak_working_set = 0
        self.error = None

    def sample(self):
        ticks = 0
        try:
            while not self.stop.is_set():
                snap = memory()
                self.peak_commit = max(self.peak_commit, snap["commit_bytes"])
                self.min_commit = min(self.min_commit, snap["commit_free_bytes"])
                self.min_ram = min(self.min_ram, snap["ram_free_bytes"])
                used = [process_memory(pid) for pid in self.slots[:] if pid]
                self.peak_private = max(self.peak_private, sum(v[0] for v in used))
                self.peak_working_set = max(self.peak_working_set, sum(v[1] for v in used))
                ensure_headroom(GIB, GIB, snap)
                if self.gpu_start and ticks % 3 == 0:
                    gpu = gpu_sample()
                    self.peak_gpu = max(self.peak_gpu, gpu["used_mib"])
                    if gpu["total_mib"] - gpu["used_mib"] < 512:
                        raise RuntimeError(f"GPU reserve exhausted: {gpu}")
                ticks += 1
                self.stop.wait(1)
        except Exception as error:
            self.error = str(error)
            self.halted.set()

    def __enter__(self):
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        write_json(self.out / "resources.json", dict(workers=self.workers, device=self.device,
            elapsed_seconds=round(time.perf_counter() - self.started, 3), commit_start=self.initial,
            peak_commit_bytes=self.peak_commit, min_commit_free_bytes=self.min_commit, min_ram_free_bytes=self.min_ram,
            worker_peak_private_bytes=self.peak_private, worker_peak_working_set_bytes=self.peak_working_set,
            gpu_start=self.gpu_start, gpu_peak_used_mib=self.peak_gpu, resource_error=self.error))


def validate_row(row, seed, arm, native_sha):
    from .analyze_ab import retained_run

    result, identity, req = row["result"], row["identity"], row["request"]
    index = ARMS.index(arm)
    _, model_sha = MODEL_SOURCES[index]
    if (row["seed"] != seed or not retained_run(row) or result["status"] != "complete"
            or type(result["won"]) is not bool or result["act"] not in (1, 2, 3) or not 1 <= result["floor"] <= 49
            or (result["won"] and (result["act"], result["floor"]) != (3, 49))
            or result["steps"] <= 0 or result["steps"] != len(row["tape"])
            or identity["engine_sha256"] != native_sha or identity["checkpoint_sha256"] != model_sha
            or req["obs_format"] != (27, 29)[index] or identity["observation_format"] != req["obs_format"]
            or not row["final_deck"] or not row["floor_trace"] or not row["combat_counts"]):
        raise ValueError(f"Invalid {arm} native run {seed}: {result}")
    if [f["floor"] for f in row["floor_trace"]] != list(range(1, result["floor"] + 1)):
        raise ValueError(f"Missing or repeated HP trajectory floors for {seed}")
    history = row["encounter_history"]
    if any(e["outcome"] not in ("passed", "died") for e in history):
        raise ValueError(f"Unresolved boss or elite encounter on {seed}")
    if any(not 0 <= c["picks"] <= c["offers"] for c in row["card_choices"]):
        raise ValueError(f"Invalid card exposure on {seed}")
    if index == 1:
        search = row["search"]
        tree = search["tree"]
        roots = search.get("roots_by_room")
        missing = history and tree["sims"] <= 0 if roots is None else (
            bool(tree["sims"]) != bool(sum(roots.values())) or set(roots) - {"Boss", "Elite"}
            or search.get("budget_per_root") != 32)
        if tree["err"] or missing or any(search[k] for k in ("macro", "llm")):
            raise ValueError(f"Missing search evidence or runner errors for {seed}: {tree}")


def atomic_text(path, data):
    partial = path.with_suffix(path.suffix + f".{os.getpid()}.partial")
    with partial.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    if path.exists():
        raise FileExistsError(path)
    partial.rename(path)


def run_lane(arm, arm_dir, stage, dll, native_sha, attempt, lane, workers, seeds):
    guard = Guard(lane)
    folder = attempt / f"lane-{lane:02d}"
    folder.mkdir()
    runtime = (Runtime(folder, dll, CKPT, guard, worker=lane, workers=workers) if arm == ARMS[0]
               else Format29Runtime(stage, folder, guard))
    seed = None
    row = None
    try:
        with runtime as rt:
            for seed in seeds:
                row = None
                guard.check()
                if arm == ARMS[0]:
                    row = play_telemetry(rt, seed, compact=True, no_sl=True, scene_trace=True)
                    row["identity"].update(rooms=[], sims=0, search_workers=0, llm="off", policy_seed=0,
                                           strip_priv=True, reseed_rewards=False)
                    row["search"] = dict(tree={k: 0 for k in ("sims", "evals", "term", "err", "nodes", "chance", "roll")},
                                         seconds=0, macro=0, llm=0)
                else:
                    row = rt.play(seed)
                validate_row(row, seed, arm, native_sha)
                atomic_text(arm_dir / "shards" / f"{seed}.json", json_text(row) + "\n")
                r = row["result"]
                print(f"{arm} {seed} {'WIN' if r['won'] else 'LOSS'} F{r['floor']} "
                      f"{row['elapsed_seconds']:.2f}s sims={row['search']['tree']['sims']}", flush=True)
        return len(seeds)
    except BaseException as error:
        write_json(folder / "first-failure.json", dict(seed=seed, error=str(error), traceback=traceback.format_exc(), row=row))
        raise
    finally:
        guard.close()


def cached_rows(arm_dir, arm, seeds, native_sha):
    completed = {}
    for seed in seeds:
        path = arm_dir / "shards" / f"{seed}.json"
        if path.is_file():
            row = read_json(path)
            validate_row(row, seed, arm, native_sha)
            completed[seed] = row
    return completed


def approved_seeds(out, smoke):
    if smoke:
        return list(SMOKE_SEEDS)
    audited = read_json(out / "seed_audit.json")
    seeds = seed_bank()
    if [row["seed"] for row in audited["seeds"]] != seeds:
        raise ValueError("Audited seed bank differs from the preregistered bank")
    return seeds


def run(out, arm, workers, *, smoke=False, first=0, count=None):
    arm_dir = out / "smoke" / arm if smoke else out / arm
    (arm_dir / "shards").mkdir(parents=True, exist_ok=True)
    seeds = approved_seeds(out, smoke)
    selected = seeds[first:] if count is None else seeds[first:first + count]
    if not selected or first < 0:
        raise ValueError("No requested seed shard")
    stage = out / "format29"
    index = ARMS.index(arm)
    with batch_lock(arm_dir / "run.lock"):
        with batch_lock(out / f"stage-{arm}.lock"):
            if index:
                stage_engine(stage)
                dll, native_sha = stage / DLL, DLL_HASH
            else:
                dll = out / GREEDY_DLL
                build_folder = dll.parent.parent
                build_folder.mkdir(exist_ok=True)
                build_native(build_folder, dll if dll.exists() else None)
                native_sha = digest(dll)
        checkpoint, checkpoint_sha = MODEL_SOURCES[index]
        if digest(dll) != native_sha or digest(checkpoint) != checkpoint_sha:
            raise ValueError(f"Frozen assets for {arm} differ")
        completed = cached_rows(arm_dir, arm, seeds, native_sha)
        remaining = [s for s in selected if s not in completed]
        workers = min(workers, len(remaining))
        if remaining:
            attempt = arm_dir / f"attempt-{time.time_ns()}"
            attempt.mkdir()
            write_json(attempt / "request.json", dict(arm=arm, seeds=remaining, workers=workers, smoke=smoke,
                engine_sha256=native_sha, model_sha256=checkpoint_sha, started_unix=time.time()))
            ctx = mp.get_context("spawn")
            slots, halted = ctx.Array("L", 6 * workers), ctx.Event()
            with BatchResources(attempt, slots, halted, workers, "cuda" if index else "cpu"):
                with ProcessPoolExecutor(workers, mp_context=ctx, initializer=initialize, initargs=(slots, halted)) as pool:
                    jobs = [pool.submit(run_lane, arm, arm_dir, stage, dll, native_sha, attempt, lane, workers,
                                        remaining[lane::workers]) for lane in range(workers)]
                    for job in jobs:
                        job.result()
        completed = cached_rows(arm_dir, arm, seeds, native_sha)
        if len(completed) == len(seeds):
            target = arm_dir / "telemetry.jsonl"
            result = "".join(json_text(completed[seed]) + "\n" for seed in seeds)
            if target.exists():
                if target.read_text(encoding="utf-8") != result:
                    raise ValueError(f"Merged telemetry differs from validated shards at {target}")
            else:
                atomic_text(target, result)
        print(f"{arm} {len(completed)}/{len(seeds)} complete", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "stage", "smoke", "run"))
    parser.add_argument("--arm", choices=ARMS, default=ARMS[1])
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--seed-start", type=int, default=31000)
    parser.add_argument("--num-seeds", type=int)
    args = parser.parse_args(argv)
    OUT.mkdir(exist_ok=True)
    if args.action == "audit":
        write_json(OUT / "seed_audit.json", audit(seed_bank()))
    elif args.action == "stage":
        with batch_lock(OUT / f"stage-{ARMS[1]}.lock"):
            stage_engine(OUT / "format29")
    else:
        run(OUT, args.arm, args.workers, smoke=args.action == "smoke", first=args.seed_start - 31000,
            count=args.num_seeds)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
