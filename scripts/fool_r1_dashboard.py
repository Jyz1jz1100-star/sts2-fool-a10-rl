"""Read-only FOOL training dashboard. Run with python scripts/fool_r1_dashboard.py."""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import re
import shutil
import signal
import socket
import sys
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import mean
from threading import Lock
from urllib.parse import parse_qs

RUNS = Path(__file__).resolve().parents[1] / "runs"
TRAIN = RUNS / "fool-r1-train-20261124"
R3_TRAIN = RUNS / "fool-v114-r3-train-20261126"
R3_BASELINE = RUNS / "fool-v114-baseline-20261125"
R4_TRAIN = RUNS / "fool-v114-r4-clean-20261126"
R4_COLAB = RUNS / "fool-v114-r4-colab-20261126"
R5_TRAIN = RUNS / "fool-v114-r5-muon-20261127"
R5_COLAB = RUNS / "fool-v114-r5-colab-20261127"
R6_TRAIN = RUNS / "fool-v114-r6-adapt-20261127"
R7_TRAIN = RUNS / "fool-v114-r7-clean-20261127"
R7_COLAB = RUNS / "fool-v114-r7-colab-20261127"
R7B_TRAIN = RUNS / "fool-v114-r7b-clean-20261128"
R7B_COLAB = RUNS / "fool-v114-r7b-colab-20261128"
R8_TRAIN = RUNS / "fool-v114-r8-explore-20261128"
R8_COLAB = RUNS / "fool-v114-r8-colab-20261128"
R9_TRAIN = RUNS / "fool-v114-r9-v29-20261128"
R9_COLAB = RUNS / "fool-v114-r9-colab-20261128"
R10_TRAIN = RUNS / "fool-v114-r10-v29-20261129"
R10_COLAB = RUNS / "fool-v114-r10-colab-20261129"
R12_ROOT = RUNS / "fool-v114-r12-stage2-20261201"
S5_SYNC = R12_ROOT / "stage5_coolbatch/synced"
S4_SYNC = R12_ROOT / "stage4_continue/synced"
S3_SYNC = R12_ROOT / "stage3_dr271/synced"
S2_SYNC = R12_ROOT / "stage2_rl/synced"
LOCAL_DR271 = RUNS / "fool-v114-r12-local-dr271-20261201"
GOLDEN_EVAL = RUNS / "fool-v114-r3-eval-20261126/run-20261126-112420/summary.json"
HYBRID = RUNS / "fool-hybrid-research-20261124"
EVAL = RUNS / "fool-r1-eval-20261125"
COLAB = RUNS / "fool-r1-colab-20261124"
DEFAULT_RUN = "v114-s5"
CLOUD_G4_HW = {
    "v114-s5": S5_SYNC.parent / "hw_s5.json",
    "v114-s4": S4_SYNC.parent / "hw_s4.json",
    "v114-s3": S3_SYNC.parent / "hw_s3.json",
    "v114-s2": S2_SYNC.parent / "hw_s2.json",
}
RUN_INFO = {
    "v114-s5": ("v0.114.0 Stage 5 云端 G4 (r12-s5 降温大batch冲顶)", S5_SYNC, 36200),
    "v114-s4": ("v0.114.0 Stage 4 云端 G4 (r12-s4 纯胜利续训)", S4_SYNC, 33200),
    "v114-s3": ("v0.114.0 Stage 3 云端 G4 (DR #271 · 45.0%)", S3_SYNC, 31400),
    "v114-s2": ("v0.114.0 Stage 2 云端 G4 (大批量)", S2_SYNC, 28900),
    "v114-local-dr271": ("v0.114.0 本地 0-CU DR #271", LOCAL_DR271, 28900),
    "v114-r10": ("v0.114.0 R10 (Format 29)", R10_TRAIN, 25260),
    "v114-r9": ("v0.114.0 R9 (Format 29)", R9_TRAIN, 25200),
    "v114-r8": ("v0.114.0 R8 (7-Teacher Student + Generic Macro Explore)", R8_TRAIN, 25200),
    "v114-r7b": ("v0.114.0 R7b (Clean sf_x + Warm T4 + Boss Obs)", R7B_TRAIN, 25000),
    "v114-r7": ("v0.114.0 R7 (Clean sf_x + Patched Engine)", R7_TRAIN, 25000),
    "v114-r6": ("v0.114.0 R6 (Active Adapt)", R6_TRAIN, 25000),
    "v114-r5": ("v0.114.0 R5", R5_TRAIN, 25000),
    "v114-r4": ("v0.114.0 R4", R4_TRAIN, 25000),
    "v113-r1": ("v0.113.0 R1", TRAIN, 24181),
    "v114-r3": ("v0.114.0 R3", R3_TRAIN, 24800),
}
ROLLING_RUNS = {"v114-r4": ("R4", R4_COLAB), "v114-r5": ("R5", R5_COLAB),
                "v114-r6": ("R6", None), "v114-r7": ("R7", R7_COLAB), "v114-r7b": ("R7b", R7B_COLAB),
                "v114-r8": ("R8", R8_COLAB), "v114-r9": ("R9", R9_COLAB), "v114-r10": ("R10", R10_COLAB)}
WINDOW = 20
CURVES = ("run_win_rate", "run_floor_mean", "sps", "skl_kl", "skl_agree", "skl_buf", "entropy")
METRICS = (*CURVES, "skl_read", "nan_skipped")
MIB = 1024**2


def timestamp(epoch=None):
    dt = datetime.now() if epoch is None else datetime.fromtimestamp(epoch)
    return dt.astimezone().isoformat(timespec="seconds")


def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def average(values):
    valid = [v for v in values if v is not None]
    return mean(valid) if valid else None


def json_object(data):
    try:
        value = json.loads(data.decode("utf-8-sig"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    return value if isinstance(value, dict) else None


def read_json(path):
    try:
        return json_object(path.read_bytes())
    except OSError:
        return None


class TrainingLog:
    def __init__(self, path, start_version):
        self.path = path
        self.start_version = start_version
        self.identity = None
        self.offset = 0
        self.points = []
        self.superseded = 0
        self.nan_total = None
        self.invalid = 0

    def update(self):
        try:
            with self.path.open("rb") as stream:
                info = os.fstat(stream.fileno())
                identity = (info.st_dev, info.st_ino)
                if identity != self.identity or info.st_size < self.offset:
                    self.__init__(self.path, self.start_version)
                    self.identity = identity
                stream.seek(self.offset)
                # Read only the current snapshot. A trailing partial line is retried later.
                remaining = info.st_size - self.offset
                while remaining > 0:
                    line = stream.readline(remaining)
                    if not line.endswith(b"\n"):
                        break
                    self.offset += len(line)
                    remaining -= len(line)
                    self.append(line)
        except OSError:
            pass

    def append(self, line):
        row = json_object(line)
        if row is None:
            self.invalid += 1
            return
        version = row.get("version")
        if type(version) is not int or version <= self.start_version:
            return
        # A restore supersedes the previous branch from its first repeated version.
        while self.points and self.points[-1]["version"] >= version:
            self.points.pop()
            self.superseded += 1
        point = {key: number(row.get(key)) for key in (*METRICS, "time", "total_steps")}
        point["version"] = version
        if point["nan_skipped"] is not None:
            self.nan_total = (self.nan_total or 0) + point["nan_skipped"]
        recent = [*self.points[-(WINDOW - 1):], point]
        point["ma20"] = {key: average(p[key] for p in recent) for key in METRICS}
        self.points.append(point)


if os.name == "nt":
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    open_process = kernel32.OpenProcess
    open_process.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    open_process.restype = wintypes.HANDLE
    wait = kernel32.WaitForSingleObject
    wait.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    wait.restype = wintypes.DWORD
    close_handle = kernel32.CloseHandle
    close_handle.argtypes = (wintypes.HANDLE,)
    close_handle.restype = wintypes.BOOL


def pid_alive(pid):
    if type(pid) is not int or not 0 < pid <= 0xFFFFFFFF:
        return None
    if os.name == "nt":
        # SYNCHRONIZE access only, with a zero-timeout wait on the process handle.
        handle = open_process(0x00100000, False, pid)
        if not handle:
            return False if ctypes.get_last_error() == 87 else None
        try:
            return {0: False, 258: True}.get(wait(handle, 0))
        finally:
            close_handle(handle)
    if sys.platform.startswith("linux"):
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
            return state not in ("Z", "X")
        except FileNotFoundError:
            return False
        except (OSError, IndexError, UnicodeError):
            return None
    return None


def gpu_snapshot(run_dir, run_id=None):
    if run_id in CLOUD_G4_HW:
        hw = read_json(CLOUD_G4_HW[run_id])
        if hw and number(hw.get("vram_mib")) is not None:
            ts = number(hw.get("ts"))
            return [{"name": f"Cloud G4 Blackwell · CPU {hw.get('cpu_pct')}% · RAM {hw.get('ram_used_gb')}G",
                     "sampled_at": timestamp(ts) if ts else timestamp(),
                     "memory_used_mib": number(hw.get("vram_mib")), "memory_total_mib": 97887.0,
                     "utilization_pct": number(hw.get("gpu_pct")),
                     "temperature_c": None, "power_w": number(hw.get("power_w"))}]
    # The run's resource sampler already records telemetry. Read a bounded tail.
    try:
        with (run_dir / "resource.jsonl").open("rb") as stream:
            end = stream.seek(0, os.SEEK_END)
            start = max(0, end - 16 * 1024)
            stream.seek(start)
            lines = stream.read(end - start).split(b"\n")
    except OSError:
        return None
    for line in reversed(lines[1 if start else 0:-1]):
        row = json_object(line) or {}
        sampled_at = number(row.get("time"))
        used, total = number(row.get("gpu_mem_gb")), number(row.get("gpu_mem_total_gb"))
        if sampled_at is not None and used is not None and total is not None:
            return [{"name": row.get("gpu_name") or "GPU · 训练资源日志", "sampled_at": timestamp(sampled_at),
                     "memory_used_mib": used * 1024, "memory_total_mib": total * 1024,
                     "utilization_pct": number(row.get("gpu_util")),
                     "temperature_c": number(row.get("gpu_temp")), "power_w": number(row.get("gpu_power_w"))}]
    return None


def disk_snapshot():
    try:
        total, used, free = shutil.disk_usage("G:/" if os.name == "nt" else RUNS)
    except OSError:
        return None
    return {"drive": "G:" if os.name == "nt" else str(RUNS), "free_bytes": free,
            "total_bytes": total, "used_pct": 100 * used / total if total else None}


def ema_snapshots(run_dir):
    snapshots = []
    for path in (run_dir / "ema").glob("*.pt"):
        try:
            info = path.stat()
        except OSError:
            continue
        match = re.search(r"v(\d+)$", path.stem)
        created = getattr(info, "st_birthtime", info.st_mtime)
        snapshots.append({
            "name": path.name, "version": int(match[1]) if match else None,
            "size_mib": round(info.st_size / MIB, 2), "created_at": timestamp(created),
        })
    return sorted(snapshots, key=lambda row: (row["version"] or 0, row["name"]), reverse=True)


def evaluation_row(arm, version, mode, record, seed_count=30):
    if not isinstance(record, dict) or record.get("errors"):
        return None
    runs, wins = record.get("runs"), record.get("wins")
    if runs != seed_count or type(wins) is not int or not 0 <= wins <= runs:
        return None
    row = {"arm": arm, "version": version, "mode": mode, "runs": runs, "wins": wins,
           "win_pct": 100 * wins / runs, "source": record.get("source")}
    for floor in ("F48", "F49"):
        if isinstance(record.get(floor), dict):
            reached, cleared = record[floor].get("reached"), record[floor].get("cleared")
        else:
            bosses = record.get("act3_boss", {})
            reached, cleared = bosses.get(f"{floor}_reached"), bosses.get(f"{floor}_cleared")
        if not (type(reached) is int and type(cleared) is int and 0 <= cleared <= reached <= runs):
            reached = cleared = None
        row[floor] = {
            "reached": reached, "cleared": cleared,
            "pass_pct_of_reached": 100 * cleared / reached if reached and cleared is not None else None,
            "pass_pct_of_all": 100 * cleared / runs if cleared is not None else None,
        }
    return row


def evaluations():
    # These summaries were produced against the same fixed 30-seed cohort.
    hybrid = read_json(HYBRID / "b5_boss_elite32_adaptive_boss96_30" / "paired_summary.json") or {}
    paired = read_json(EVAL / "paired-summary.json") or {}
    greedy = read_json(EVAL / "greedy-summary.json") or {}
    arms = hybrid.get("arms", {})
    rows = [
        evaluation_row("B1", None, "Greedy", paired.get("B1") or greedy.get("B1") or arms.get("B1", {})),
        evaluation_row("B2", None, "32-sim", paired.get("B2") or arms.get("B2", {})),
        evaluation_row("B3", None, "三幕首领 96-sim", arms.get("B3", {})),
        evaluation_row("B5", None, "首领与精英 32-sim · 首领按需 96", arms.get("B5", {})),
    ]
    searches = {}
    for path in EVAL.glob("b_boss_elite32_v*/summary.json"):
        summary = read_json(path) or {}
        protocol = summary.get("protocol", {})
        version = protocol.get("version")
        if type(version) is int and protocol.get("sims") == 32:
            searches[version] = summary.get("search", {})
    if paired.get("boss_elite32") and type(paired.get("selected_version")) is int:
        searches[paired["selected_version"]] = paired["boss_elite32"]
    greedy_by_version = {**greedy.get("greedy", {}), **paired.get("greedy", {})}
    for version in sorted(set(map(int, greedy_by_version)) | searches.keys()):
        rows.append(evaluation_row("R1", version, "Greedy", greedy_by_version.get(str(version), {})))
        rows.append(evaluation_row("R1", version, "首领与精英 32-sim", searches.get(version, {})))
    return {"seed_count": 30, "rows": [row for row in rows if row is not None]}


def r3_evaluation_row(path, cohort, count, group, version, sims, record):
    if not isinstance(record, dict):
        return None
    mode = {"0": "Greedy", "32": "首领与精英 32-sim"}.get(sims, sims + "-sim" if sims.isdecimal() else sims)
    row = evaluation_row(group, version, mode, {
        "runs": record.get("n"), "wins": record.get("wins"),
        "F48": {"reached": record.get("reached_f48"), "cleared": record.get("passed_f48")},
        "F49": {"reached": record.get("reached_f49"), "cleared": record.get("passed_f49")},
        "source": path.relative_to(RUNS).as_posix(),
    }, count)
    if row is not None:
        row["cohort_sha256"] = cohort
    return row


def t4_evaluation_rows(path, summary, baseline):
    # The T4 writer archives {valid, expected, arms: {sims: {before, after, flips}}}.
    valid = summary.get("valid")
    baseline_arms = baseline.get("arms")
    if (summary.get("expected") != 60 or type(valid) is not int or not 30 <= valid <= 60
            or not isinstance(summary.get("arms"), dict) or not isinstance(baseline_arms, dict)):
        return []
    manifest = read_json(path.with_name("manifest.json")) or {}
    hashes = manifest.get("sha256")
    if not isinstance(hashes, dict):
        return []
    seed_key = f"runs/{R3_BASELINE.name}/v114_eval_30_seeds.json"
    cohort = hashes.get(seed_key)
    if not cohort or cohort != baseline.get("frozen_sha256") or baseline.get("qualified_pairs") != 30:
        return []
    ema_pattern = rf"runs/{re.escape(R3_TRAIN.name)}/ema/ema_v(\d+)\.pt"
    versions = [int(match[1]) for key in hashes if (match := re.fullmatch(ema_pattern, key))]
    if len(versions) != 1:
        return []
    rows = []
    for sims in ("0", "32"):
        pair = summary["arms"].get(sims)
        if not isinstance(pair, dict):
            continue
        before, after = pair.get("before"), pair.get("after")
        original = baseline_arms.get(f"{sims}:student")
        if not all(isinstance(record, dict) for record in (original, before, after)):
            continue
        if any(before.get(key) != original.get(key) for key in ("n", "wins", "reached_f48", "reached_f49")):
            continue
        # The T4 runner derives boss clears from reaching F49 and winning the run.
        record = {**after, "passed_f48": after.get("reached_f49"), "passed_f49": after.get("wins")}
        row = r3_evaluation_row(path, cohort, 30, "R3 EMA · T4", versions[0], sims, record)
        if row is not None:
            row["delta_win_pp"] = 100 * (row["wins"] - before["wins"]) / row["runs"]
            rows.append(row)
    return rows


def v114_evaluation_rows(path, summary, group):
    cohort = summary.get("frozen_sha256")
    count = summary.get("requested_pairs")
    arms = summary.get("arms")
    if (not isinstance(cohort, str) or re.fullmatch(r"[0-9a-f]{64}", cohort, re.I) is None
            or type(count) is not int or count <= 0 or summary.get("qualified_pairs") != count
            or summary.get("system_failures") != 0 or not isinstance(arms, dict)):
        return []
    rows = []
    for key, record in arms.items():
        if not isinstance(record, dict):
            continue
        sims, _, arm = key.partition(":")
        version = record.get("version", summary.get("version"))
        row = r3_evaluation_row(path, cohort, count, f"{group} · {arm}" if arm else group,
                                version, sims, record)
        if row is not None:
            rows.append(row)
    return rows


def r3_evaluations():
    baseline = R3_BASELINE / "summary.json"
    baseline_summary = read_json(baseline) or {}
    paths = {baseline, R3_TRAIN / "eval-summary.json"}
    paths.update(R3_TRAIN.glob("eval*/**/summary.json"))
    paths.update(RUNS.glob("fool-v114-r3-eval*/**/summary.json"))
    rows = []
    for path in [baseline, *sorted(paths - {baseline})]:
        summary = baseline_summary if path == baseline else read_json(path) or {}
        if path != baseline and "valid" in summary:
            rows.extend(t4_evaluation_rows(path, summary, baseline_summary))
            continue
        group = "零样本" if path == baseline else (summary.get("name") or path.parent.name)
        rows.extend(v114_evaluation_rows(path, summary, group))
    counts = {row["runs"] for row in rows}
    return {"seed_count": counts.pop() if len(counts) == 1 else None, "rows": rows}


def golden_evaluations(run_dir, run_name):
    baseline = read_json(R3_BASELINE / "summary.json") or {}
    golden = next((row for row in t4_evaluation_rows(GOLDEN_EVAL, read_json(GOLDEN_EVAL) or {}, baseline)
                   if row["version"] == 25000 and row["mode"] == "首领与精英 32-sim"), None)
    rows = []
    if golden:
        golden.pop("delta_win_pp", None)
        golden.update(arm="黄金基线 · R3 EMA", baseline=True)
        rows.append(golden)
    paths = {run_dir / "eval-summary.json", *run_dir.glob("eval*/**/summary.json")}
    for path in sorted(paths):
        summary = read_json(path) or {}
        for row in v114_evaluation_rows(path, summary, summary.get("name") or run_name):
            if (golden and (row["mode"], row["cohort_sha256"], row["runs"])
                    == (golden["mode"], golden["cohort_sha256"], golden["runs"])):
                row["delta_win_pp"] = row["win_pct"] - golden["win_pct"]
                row["delta_basis"] = "与同一批种子的 v25000 黄金基线比较"
            rows.append(row)
    counts = {row["runs"] for row in rows}
    return {"seed_count": counts.pop() if len(counts) == 1 else None, "rows": rows}


def rolling_colab_snapshot(cloud_dir):
    batches = []
    for path in sorted(cloud_dir.glob("rolling-rounds/r*/publish.json"), reverse=True):
        receipt = read_json(path) or {}
        published = receipt.get("published")
        if not isinstance(published, list):
            continue
        count = sum(row["labels"] for row in published if isinstance(row, dict)
                    and type(row.get("labels")) is int and row["labels"] > 0)
        if count:
            try:
                modified = path.stat().st_mtime
            except OSError:
                continue
            batches.append({"name": path.parent.name, "unique_labels": count,
                            "source": path.relative_to(RUNS).as_posix(), "archived_at": timestamp(modified)})
    return {"batches": batches, "total_labels": sum(row["unique_labels"] for row in batches), "balance": None}


def colab_snapshot():
    batches, balances = [], []
    paths = [*COLAB.glob("t4*/summary.json"), *COLAB.glob("t4*/production/summary.json")]
    paths += [COLAB / "bench-01" / "benchmark-status.json", EVAL / "resource-closeout.json"]
    for path in paths:
        row = read_json(path)
        if row is None:
            continue
        try:
            modified = path.stat().st_mtime
        except OSError:
            continue
        source = path.relative_to(RUNS).as_posix()
        if (count := number(row.get("unique_labels"))) is not None and row.get("colab_idle") is True:
            batches.append({"name": path.parent.relative_to(COLAB).as_posix(),
                            "unique_labels": count, "source": source, "archived_at": timestamp(modified)})
        for key in ("after_cu", "reported_balance_after", "colab_balance_cu"):
            if (balance := number(row.get(key))) is not None:
                balances.append((modified, balance, source))
    for path in [*COLAB.glob("*/usage-*.txt"), *COLAB.glob("*/production/usage-*.txt")]:
        try:
            match = re.search(r"^Current balance:\s*([\d,.]+)\s+compute units",
                              path.read_text(encoding="utf-8-sig"), re.MULTILINE)
            if match:
                balances.append((path.stat().st_mtime, float(match[1].replace(",", "")),
                                 path.relative_to(RUNS).as_posix()))
        except (OSError, UnicodeError, ValueError):
            continue
    latest = None
    if balances:
        epoch, cu, source = max(balances, key=lambda value: value[0])
        latest = {"cu": cu, "source": source, "archived_at": timestamp(epoch)}
    return {"batches": sorted(batches, key=lambda row: row["archived_at"], reverse=True),
            "total_labels": sum(row["unique_labels"] for row in batches), "balance": latest}


class Dashboard:
    def __init__(self, run_id):
        self.run_id = run_id
        self.label, self.run_dir, self.start_version = RUN_INFO[run_id]
        self.lock = Lock()
        self.log = TrainingLog(self.run_dir / "log.jsonl", self.start_version)
        self.last_good = {}

    def read_live(self, filename):
        value = read_json(self.run_dir / filename) or read_json(self.run_dir.parent / filename)
        if value:
            self.last_good[filename] = value
        return self.last_good.get(filename, {})

    def training_snapshot(self):
        with self.lock:
            cfg = self.read_live("train_config.json")
            status = self.read_live("status.json")
            launcher = self.read_live("launcher-status.json")
            starting_checkpoint = (self.read_live("initialization.json").get("checkpoint", {})
                                   if self.run_id in ROLLING_RUNS else {})
            self.log.update()
            points = list(self.log.points)
            logged_nan = self.log.nan_total
            superseded, invalid = self.log.superseded, self.log.invalid
        last = points[-1] if points else {}
        # Each update is flushed to the log before the status file is rewritten.
        current = last or status or starting_checkpoint
        version, stop = number(current.get("version")), number(cfg.get("stop_version"))
        processes = {}
        cloud_hw = read_json(CLOUD_G4_HW[self.run_id]) if self.run_id in CLOUD_G4_HW else None
        cloud_fresh = bool(cloud_hw and number(cloud_hw.get("ts")) and (time.time() - cloud_hw["ts"] < 300))
        for name, pid in (("supervisor", launcher.get("pid")), ("train", launcher.get("train_pid")),
                          ("learner", status.get("pid")), ("search", launcher.get("search_pid"))):
            alive = cloud_fresh if (self.run_id in CLOUD_G4_HW and name == "learner") else pid_alive(pid)
            processes[name] = {"pid": pid, "alive": alive}
        progress = eta = None
        mean20 = last.get("ma20", {})
        if version is not None and stop is not None and stop > self.start_version:
            progress = min(100, max(0, 100 * (version - self.start_version) / (stop - self.start_version)))
            if version >= stop:
                eta = 0
            elif mean20.get("sps", 0) and processes["learner"]["alive"] is not False:
                recent = points[-WINDOW:]
                steps_per_update = average([
                    (b["total_steps"] - a["total_steps"]) / (b["version"] - a["version"])
                    for a, b in zip(recent, recent[1:])
                    if a["total_steps"] is not None and b["total_steps"] is not None
                    and b["total_steps"] > a["total_steps"]
                ]) or number(cfg.get("batch_steps"))
                if steps_per_update and mean20["sps"] > 0:
                    eta = round((stop - version) * steps_per_update / mean20["sps"])
        # Select only fields intended for publication.
        training = {
            "start_version": self.start_version, "version": version, "stop_version": stop,
            "progress_pct": progress, "eta_seconds": eta, "total_steps": number(current.get("total_steps")),
            "stage": launcher.get("stage") or ("training" if cloud_fresh else ("done" if (version is not None and stop is not None and version >= stop) else ("ready" if starting_checkpoint else None))),
            "launcher_updated_at": launcher.get("updated_at"),
            "last_update_at": timestamp(current["time"]) if number(current.get("time")) is not None else None,
            "latest": {key: number(current.get(key)) for key in METRICS},
            "mean20": {key: mean20.get(key) for key in METRICS},
            "nan_skipped_total": logged_nan, "processes": processes,
        }
        history = {
            "mode": "mainline", "window": WINDOW, "point_count": len(points),
            "superseded_updates": superseded, "invalid_lines": invalid, "points": points,
        }
        return training, history

    def snapshot(self):
        training, history = self.training_snapshot()
        if self.run_id in ROLLING_RUNS:
            run_name, cloud_dir = ROLLING_RUNS[self.run_id]
            eval_data = golden_evaluations(self.run_dir, run_name)
            colab_data = rolling_colab_snapshot(cloud_dir) if cloud_dir is not None else None
        else:
            eval_data = r3_evaluations() if self.run_id == "v114-r3" else evaluations()
            colab_data = colab_snapshot()
        return {"run": self.run_id, "run_label": self.label, "refreshed_at": timestamp(),
                "training": training, "history": history, "gpu": gpu_snapshot(self.run_dir, self.run_id),
                "disk": disk_snapshot(), "ema": ema_snapshots(self.run_dir),
                "evaluations": eval_data, "colab": colab_data}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path, _, query = self.path.partition("?")
        run_id = parse_qs(query, keep_blank_values=True).get("run", [DEFAULT_RUN])[0]
        dashboard = self.server.dashboards.get(run_id)
        if dashboard is None:
            self.send_error(404, "Unknown run")
            return
        if path == "/":
            page = HTML.replace("__RUN_ID__", run_id).replace("__RUN_LABEL__", dashboard.label)
            page = page.replace(f"__ACTIVE_{run_id}__", ' aria-current="page"')
            page = re.sub(r"__ACTIVE_v\d+-r\d+[a-z]*__", "", page)
            body, content_type = page.encode("utf-8"), "text/html; charset=utf-8"
        elif path == "/api/status":
            status = dashboard.snapshot()
            body = json.dumps(status, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
            content_type = "application/json; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; connect-src 'self'; style-src 'unsafe-inline'; "
                         "script-src 'unsafe-inline'; img-src data:; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, format, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server_class = ThreadingHTTPServer
    if ":" in args.host:
        class IPv6DashboardServer(ThreadingHTTPServer):
            address_family = socket.AF_INET6

        server_class = IPv6DashboardServer
    with server_class((args.host, args.port), Handler) as server:
        server.dashboards = {run_id: Dashboard(run_id) for run_id in RUN_INFO}
        host = f"[{args.host}]" if ":" in args.host else args.host
        print(f"FOOL dashboard: http://{host}:{server.server_port}/", flush=True)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, signal.default_int_handler)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>愚者 __RUN_LABEL__ · 训练监控</title>
<link rel="icon" href="data:,">
<style>
:root {
  color-scheme: dark;
  --bg: #0b0e13; --panel: #12171f; --border: #252e3a; --ink: #edf1f6;
  --muted: #a1adbb; --quiet: #8493a5; --gold: #f2bd75; --mint: #7addca; --rose: #f5a59f;
  --mono: "Cascadia Mono", Consolas, ui-monospace, monospace;
}
* { box-sizing: border-box; }
body {
  margin: 0; color: var(--ink); background: radial-gradient(ellipse 900px 450px at 12% 0%, #191921, transparent), var(--bg);
  font: 14px/1.5 system-ui, "Microsoft YaHei UI", sans-serif;
}
main { max-width: 1640px; margin: auto; padding: 28px clamp(16px, 3vw, 48px) 52px; }
h1, h2, h3, p { margin: 0; }
h1 { font-size: clamp(22px, 3vw, 28px); line-height: 1.2; letter-spacing: -.03em; }
h2 { font-size: 19px; font-weight: 650; }
h3 { font-size: 13px; font-weight: 600; color: var(--muted); }
.top, .section-head, .refresh-group, .brand, .card-head, .footline, .gauge-label {
  display: flex; align-items: center; justify-content: space-between; gap: 12px;
}
.top { flex-wrap: wrap; padding-bottom: 24px; border-bottom: 1px solid var(--border); }
.brand { justify-content: flex-start; gap: 14px; }
.run-switch { display: flex; flex-wrap: wrap; gap: 6px; }
.run-switch a {
  border: 1px solid var(--border); border-radius: 8px; padding: 7px 10px;
  color: var(--muted); text-decoration: none; font: 12px/1.5 var(--mono);
}
.run-switch a:hover, .run-switch a[aria-current="page"] { border-color: #866445; color: var(--gold); }
.run-switch a[aria-current="page"] { background: #2b231f; }
.run-switch a:focus-visible { outline: 2px solid var(--gold); outline-offset: 3px; }
.mark {
  width: 42px; height: 42px; flex: none; display: grid; place-items: center; border-radius: 12px;
  color: var(--gold); border: 1px solid #5c4837; background: #2b231f; font: 26px/1 Georgia, serif;
}
.context, .stamp { color: var(--quiet); font: 12px/1.5 var(--mono); }
.context { margin-top: 4px; letter-spacing: .09em; }
.stamp { text-align: right; font-variant-numeric: tabular-nums; }
.stamp.error { color: var(--rose); }
button {
  cursor: pointer; border: 1px solid #3b4655; border-radius: 8px; background: #1b232e;
  color: var(--ink); padding: 8px 12px; font: inherit; white-space: nowrap;
}
button:hover { border-color: var(--gold); }
button:disabled { cursor: wait; }
button:focus-visible { outline: 2px solid var(--gold); outline-offset: 3px; }
section { margin-top: 24px; }
.overview, .archives { display: grid; grid-template-columns: 2fr minmax(298px, 1fr); gap: 14px; }
.panel { min-width: 0; border: 1px solid var(--border); border-radius: 14px; background: var(--panel); }
.progress-panel { padding: 20px; background: linear-gradient(115deg, #241e1c, var(--panel) 62%); }
.version-line { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 12px; margin: 9px 0 12px; }
.version {
  color: var(--gold); font: 600 clamp(34px, 4vw, 55px)/1.13 var(--mono); letter-spacing: -.07em;
}
.target, .metric, .hardware-grid strong, td:not(:first-child) { font-family: var(--mono); font-variant-numeric: tabular-nums; }
.target { font-size: 15px; color: var(--muted); }
.track { height: 7px; background: #2a313c; border-radius: 999px; overflow: hidden; }
.fill { width: 0; height: 100%; border-radius: inherit; background: var(--mint); transition: width .35s ease; }
.progress-panel .fill { background: linear-gradient(90deg, #a57652, var(--gold)); }
.footline { flex-wrap: wrap; margin-top: 8px; color: var(--muted); font-size: 12px; }
.stage, .pid {
  display: inline-flex; align-items: center; gap: 6px; border: 1px solid var(--border);
  border-radius: 7px; color: var(--muted); background: #10161e; padding: 4px 8px; font-size: 12px;
}
.dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: var(--quiet); flex: none; }
.up .dot { background: var(--mint); box-shadow: 0 0 9px #7addca50; }
.down .dot { background: var(--rose); }
.processes { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 14px; }
.hardware { padding: 20px; }
.gpu-name { margin: 8px 0 9px; font-size: 15px; font-weight: 600; }
.gauge-label { margin: 5px 0; color: var(--muted); font-size: 12px; }
.hardware-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 10px; }
.hardware-grid strong { display: block; font-size: 16px; font-weight: 600; }
.hardware-grid small { color: var(--quiet); }
.disk { margin-top: 10px; border-top: 1px solid var(--border); padding-top: 6px; }
.disk .fill { background: var(--gold); }
.metrics { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 8px; margin-top: 9px; }
.kpi { padding: 11px 13px; }
.kpi .metric { display: block; margin: 3px 0; font-size: clamp(16px, 1.65vw, 24px); font-weight: 650; white-space: nowrap; }
.muted { color: var(--muted); }
.fine { font-size: 12px; color: var(--quiet); }
.section-head { margin-bottom: 9px; flex-wrap: wrap; }
.legend { display: flex; align-items: center; flex-wrap: wrap; gap: 12px; }
.legend span { white-space: nowrap; }
.legend i { display: inline-block; width: 17px; border-top: 2px solid var(--gold); vertical-align: middle; margin-right: 5px; }
.legend .raw { border-color: #647a8d; }
.charts { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 9px; }
.chart { min-width: 0; padding: 11px 12px 4px; }
.chart:first-child { grid-column: span 2; }
.chart .metric { color: var(--gold); font-size: 13px; }
.plot { display: block; width: 100%; height: 127px; overflow: visible; }
.plot text { font-size: 10px; font-family: var(--mono); fill: var(--quiet); }
.plot .gridline { stroke: var(--border); stroke-width: 1; }
.plot .raw-line, .plot .avg-line { fill: none; stroke-width: 1.1; stroke-linejoin: round; stroke-linecap: round; }
.plot .raw-line { stroke: #698194; opacity: .75; }
.plot .avg-line { stroke: var(--gold); stroke-width: 1.7; }
.table-pad { padding: 16px; }
.scroll { overflow: auto; }
.ema-scroll { max-height: 362px; }
table { width: 100%; border-collapse: collapse; text-align: left; font-size: 12px; }
th, td { padding: 8px 7px; border-bottom: 1px solid var(--border); white-space: nowrap; }
th { color: var(--muted); font-weight: 600; position: sticky; top: 0; background: var(--panel); }
tbody tr:last-child td { border-bottom: 0; }
td strong { color: var(--mint); font-weight: 600; }
td small { color: var(--quiet); }
.colab-summary { display: flex; flex-wrap: wrap; gap: 14px 26px; align-items: baseline; margin-top: 10px; }
.colab-summary strong { color: var(--mint); font: 600 17px var(--mono); }
@media (max-width: 960px) {
  .charts { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .archives { grid-template-columns: 1fr; }
}
@media (max-width: 700px) {
  .overview { grid-template-columns: 1fr; }
  .charts, .metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .refresh-group { flex-direction: column; align-items: end; gap: 4px; }
  .plot { height: 112px; }
}
@media (prefers-reduced-motion: reduce) { .fill { transition: none; } }
</style>
</head>
<body>
<main id="dashboard" data-run="__RUN_ID__">
  <header class="top">
    <div class="brand">
      <div class="mark" aria-hidden="true">✦</div>
      <div><h1>愚者 __RUN_LABEL__ 训练监控</h1><p class="context">STS2 / FOOL A10</p></div>
    </div>
    <nav class="run-switch" aria-label="切换训练运行">
      <a href="/?run=v114-r10"__ACTIVE_v114-r10__>v0.114.0 R10 (Format 29)</a>
      <a href="/?run=v114-r9"__ACTIVE_v114-r9__>v0.114.0 R9 (Format 29)</a>
      <a href="/?run=v114-r8"__ACTIVE_v114-r8__>v0.114.0 R8 (7-Teacher Student + Generic Macro Explore)</a>
      <a href="/?run=v114-r7b"__ACTIVE_v114-r7b__>v0.114.0 R7b (Clean sf_x + Warm T4 + Boss Obs)</a>
      <a href="/?run=v114-r7"__ACTIVE_v114-r7__>v0.114.0 R7 (Clean sf_x + Patched Engine)</a>
      <a href="/?run=v114-r6"__ACTIVE_v114-r6__>v0.114.0 R6 (Active Adapt)</a>
      <a href="/?run=v114-r5"__ACTIVE_v114-r5__>v0.114.0 R5</a>
      <a href="/?run=v114-r4"__ACTIVE_v114-r4__>v0.114.0 R4</a>
      <a href="/?run=v114-r3"__ACTIVE_v114-r3__>v0.114.0 R3</a>
      <a href="/?run=v113-r1"__ACTIVE_v113-r1__>v0.113.0 R1</a>
    </nav>
    <div class="refresh-group">
      <div><p id="stamp" class="stamp" role="status">等待首个样本</p><p class="stamp">本机只读 · 5 秒刷新</p></div>
      <button id="refresh" type="button">↻ 手动刷新</button>
    </div>
  </header>
  <noscript>请启用 JavaScript 以查看实时训练数据。</noscript>

  <section class="overview" aria-label="训练与硬件状态">
    <article class="panel progress-panel">
      <div class="card-head"><h2>训练进度</h2><span class="stage" id="stage">—</span></div>
      <div class="version-line"><span class="version" id="version">—</span><span class="target" id="target"></span></div>
      <div class="track" id="progress-track" role="progressbar" aria-label="训练版本进度"><div class="fill"></div></div>
      <div class="footline"><span id="progress">—</span><span id="eta">预计剩余 —</span></div>
      <div class="processes" id="processes" aria-label="进程存活"></div>
    </article>
    <article class="panel hardware">
      <h2>硬件资源</h2>
      <p class="gpu-name" id="gpu-name">—</p>
      <div class="gauge-label"><span>显存</span><span id="vram">—</span></div>
      <div class="track" id="vram-track" role="progressbar" aria-label="显存占用"><div class="fill"></div></div>
      <div class="hardware-grid">
        <div><strong id="gpu-load">—</strong><small>负载</small></div>
        <div><strong id="gpu-temp">—</strong><small>温度</small></div>
        <div><strong id="gpu-sample">—</strong><small>采样时间</small></div>
      </div>
      <div class="disk">
        <div class="gauge-label"><span id="disk-info">G: 盘</span><span id="disk-use">—</span></div>
        <div class="track" id="disk-track" role="progressbar" aria-label="磁盘占用"><div class="fill"></div></div>
      </div>
    </article>
  </section>
  <div class="metrics" id="metrics" aria-label="训练指标"></div>

  <section aria-labelledby="curve-title">
    <div class="section-head">
      <h2 id="curve-title">训练曲线</h2>
      <div class="legend fine"><span id="history-info"></span><span><i class="raw"></i>逐版</span><span><i></i>20 版均线</span></div>
    </div>
    <div class="charts" id="charts"></div>
  </section>

  <section class="archives" aria-label="评测与快照">
    <article class="panel table-pad">
      <div class="section-head"><h2 id="eval-title">严格配对评测</h2><span class="fine" id="eval-scope"></span></div>
      <div class="scroll">
        <table aria-label="配对评测"><thead><tr><th>评测组</th><th>策略</th><th>整局胜率</th><th>F48 通过</th><th>F49 通过</th></tr></thead>
          <tbody id="eval-rows"></tbody></table>
      </div>
    </article>
    <article class="panel table-pad">
      <div class="section-head"><h2>EMA 快照</h2><span id="ema-count" class="fine"></span></div>
      <div class="scroll ema-scroll">
        <table aria-label="EMA 快照"><thead><tr><th>文件</th><th>版本</th><th>MiB</th><th>生成时间</th></tr></thead>
          <tbody id="ema-rows"></tbody></table>
      </div>
    </article>
  </section>

  <section class="panel table-pad" id="colab-panel" aria-labelledby="colab-title">
    <div class="section-head"><h2 id="colab-title">R1 Colab T4 批次</h2><span class="fine" id="balance-time">本地归档</span></div>
    <div class="colab-summary">
      <p class="muted">归档余额 <strong id="balance">—</strong></p>
      <p class="muted">已完成批次标签 <strong id="label-total">—</strong></p>
    </div>
    <div class="scroll">
      <table aria-label="已完成 T4 批次"><thead><tr><th>批次</th><th>唯一标签数</th><th>归档时间</th></tr></thead>
        <tbody id="colab-rows"></tbody></table>
    </div>
  </section>
</main>
<script>
const $ = id => document.getElementById(id);
const text = (id, value) => { $(id).textContent = value; };
const run = $('dashboard').dataset.run;
const locale = 'zh-CN';
const fmt = (value, digits = 0) => Number.isFinite(value)
  ? value.toLocaleString(locale, {maximumFractionDigits: digits}) : '—';
const unit = (value, suffix, digits = 0) => Number.isFinite(value) ? fmt(value, digits) + suffix : '—';
const ratio = value => Number.isFinite(value) ? unit(100 * value, '%', 1) : '—';
const date = (value, timeOnly = false) => value ? new Intl.DateTimeFormat(locale,
  timeOnly ? {timeStyle: 'medium', hour12: false} : {dateStyle: 'short', timeStyle: 'short', hour12: false}
).format(new Date(value)) : '—';
const metricSpecs = [
  ['sps', '吞吐 · steps/s', fmt], ['total_steps', '累计步数', fmt],
  ['run_win_rate', '训练整局胜率', ratio], ['run_floor_mean', '平均楼层', n => fmt(n, 2)],
  ['skl_kl', 'Search-KL', n => fmt(n, 4)], ['skl_agree', '搜索动作一致率', ratio],
  ['skl_buf', '标签缓冲', fmt], ['skl_read', '标签累计读取', fmt],
  ['entropy', '策略熵', n => fmt(n, 3)], ['nan_skipped', 'NaN 跳过次数', fmt]
];
const metricInfo = Object.fromEntries(metricSpecs.map(([key, label, format]) => [key, {label, format}]));
const chartKeys = ['run_win_rate', 'run_floor_mean', 'sps', 'skl_kl', 'skl_agree', 'skl_buf', 'entropy'];
const processLabels = {supervisor: '监督器', train: '训练入口', learner: '训练学习器', search: '搜索'};
const stages = {ready: '待启动', training: '训练中', preflight: '预检', warming: '标签预热',
  'warming-search-kl': '标签预热', 'budget-complete': '训练完成', draining: '正在收尾', stopped: '已停止', failed: '失败'};

function element(tag, className, value) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (value !== undefined) node.textContent = value;
  return node;
}

function duration(seconds) {
  if (!Number.isFinite(seconds)) return '—';
  if (seconds < 60) return fmt(seconds) + ' 秒';
  const mins = Math.floor(seconds / 60);
  return (mins >= 60 ? Math.floor(mins / 60) + ' 小时 ' : '') + mins % 60 + ' 分钟';
}

function bar(id, value) {
  const node = $(id);
  const pct = Number.isFinite(value) ? Math.min(100, Math.max(0, value)) : null;
  node.firstElementChild.style.width = (pct ?? 0) + '%';
  if (pct === null) node.removeAttribute('aria-valuenow');
  else node.setAttribute('aria-valuenow', pct.toFixed(1));
}

function renderTraining(training) {
  const {version, stop_version, start_version, latest, mean20, processes} = training;
  text('version', version == null ? '—' : 'v' + version);
  text('target', stop_version == null ? '' : '/ v' + stop_version);
  text('stage', stages[training.stage] ?? training.stage ?? '状态未知');
  bar('progress-track', training.progress_pct);
  text('progress', '起点 v' + start_version + ' · ' + unit(training.progress_pct, '%', 1));
  text('eta', '预计剩余 ' + duration(training.eta_seconds));
  $('processes').replaceChildren(...Object.entries(processes).map(([name, {pid, alive}]) => {
    const status = alive === true ? '存活' : alive === false ? '已退出' : '未知';
    const badge = element('span', 'pid ' + (alive === true ? 'up' : alive === false ? 'down' : ''));
    badge.title = pid == null ? status : status + ' · PID ' + pid;
    badge.append(element('i', 'dot'), processLabels[name] + ' · ' + status);
    return badge;
  }));
  $('metrics').replaceChildren(...metricSpecs.map(([key, label, format]) => {
    const card = element('article', 'panel kpi');
    const value = key === 'total_steps' ? training.total_steps : latest[key];
    const detail = key === 'total_steps' ? '更新 ' + date(training.last_update_at, true)
      : key === 'nan_skipped' ? '日志累计 ' + fmt(training.nan_skipped_total)
      : '20 版均值 ' + format(mean20[key]);
    card.append(element('h3', '', label), element('strong', 'metric', format(value)), element('p', 'fine', detail));
    return card;
  }));
}

function renderHardware(devices, disk) {
  const gpu = devices?.[0];
  text('gpu-name', gpu?.name ?? (gpu ? 'GPU · 训练资源日志' : 'GPU 暂无采样'));
  text('vram', fmt(gpu?.memory_used_mib) + ' / ' + unit(gpu?.memory_total_mib, ' MiB'));
  const vramPct = Number.isFinite(gpu?.memory_used_mib) && gpu.memory_total_mib > 0
    ? 100 * gpu.memory_used_mib / gpu.memory_total_mib : null;
  bar('vram-track', vramPct);
  text('gpu-load', unit(gpu?.utilization_pct, '%'));
  text('gpu-temp', unit(gpu?.temperature_c, ' °C'));
  text('gpu-sample', date(gpu?.sampled_at, true));
  $('gpu-sample').title = date(gpu?.sampled_at);
  text('disk-info', disk ? disk.drive + '  可用 ' + unit(disk.free_bytes / 1024**3, ' GiB', 1) : 'G: 盘');
  text('disk-use', unit(disk?.used_pct, '% 已用', 1));
  bar('disk-track', disk?.used_pct);
}

function svgNode(tag, attrs, textValue) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  Object.entries(attrs).forEach(([name, value]) => node.setAttribute(name, value));
  if (textValue !== undefined) node.textContent = textValue;
  return node;
}

function drawChart(svg, points, key) {
  const {format} = metricInfo[key];
  const width = Math.max(160, svg.clientWidth);
  const height = svg.clientHeight;
  svg.setAttribute('viewBox', '0 0 ' + width + ' ' + height);
  svg.replaceChildren();
  let low = Infinity, high = -Infinity;
  for (const point of points) {
    for (const value of [point[key], point.ma20[key]]) {
      if (Number.isFinite(value)) { low = Math.min(low, value); high = Math.max(high, value); }
    }
  }
  if (!Number.isFinite(low)) {
    svg.append(svgNode('text', {x: width / 2, y: height / 2, 'text-anchor': 'middle'}, '暂无数据'));
    return;
  }
  const padding = (high - low) * .07 || Math.max(Math.abs(low) * .03, .001);
  const percentage = key === 'run_win_rate' || key === 'skl_agree';
  low = Math.max(0, low - padding);
  high = percentage ? Math.min(1, high + padding) : high + padding;
  const left = 57, right = width - 8, top = 9, bottom = height - 21;
  const first = points[0].version, last = points.at(-1).version;
  const x = version => left + (last === first ? .5 : (version - first) / (last - first)) * (right - left);
  const y = value => bottom - (value - low) / (high - low || 1) * (bottom - top);
  for (let tick = 0; tick < 4; tick++) {
    const value = low + (high - low) * tick / 3;
    const axisLabel = key === 'skl_buf' && high >= 1000 ? unit(value / 1000, 'k', 1) : format(value);
    svg.append(svgNode('line', {x1: left, x2: right, y1: y(value), y2: y(value), class: 'gridline'}),
      svgNode('text', {x: left - 6, y: y(value) + 3, 'text-anchor': 'end'}, axisLabel));
  }
  svg.append(svgNode('text', {x: left, y: height - 5}, 'v' + first));
  if (last !== first) svg.append(svgNode('text', {x: right, y: height - 5, 'text-anchor': 'end'}, 'v' + last));
  for (const [read, css] of [[p => p[key], 'raw-line'], [p => p.ma20[key], 'avg-line']]) {
    const commands = [];
    let prev = null;
    for (const point of points) {
      const value = read(point);
      if (!Number.isFinite(value)) { prev = null; continue; }
      const coord = x(point.version).toFixed(1) + ' ' + y(value).toFixed(1);
      commands.push(prev === point.version - 1 ? 'L' + coord : 'M' + coord + 'l.01 0');
      prev = point.version;
    }
    svg.append(svgNode('path', {d: commands.join(' '), class: css}));
  }
}

let chartHistory;
let chartSignature;
const charts = chartKeys.map(key => {
  const {label} = metricInfo[key];
  const card = element('article', 'panel chart');
  const head = element('div', 'card-head');
  const value = element('span', 'metric', '—');
  const svg = svgNode('svg', {class: 'plot', role: 'img', 'aria-label': label + '，逐版与 20 版均线'});
  head.append(element('h3', '', label), value);
  card.append(head, svg);
  $('charts').append(card);
  return {key, value, svg};
});

function renderCharts(history) {
  chartHistory = history;
  const {points, point_count, superseded_updates} = history;
  const last = points.at(-1);
  text('history-info', '连续主线 · ' + fmt(point_count) + ' 点'
    + (superseded_updates ? ' · 已剔除 ' + fmt(superseded_updates) + ' 个回退点' : ''));
  for (const {key, value, svg} of charts) {
    value.textContent = metricInfo[key].format(last?.[key]);
    drawChart(svg, points, key);
  }
}

function table(id, rows, columns) {
  const body = $(id);
  if (!rows.length) {
    const empty = element('td', 'muted', '暂无归档');
    empty.colSpan = columns;
    const tr = element('tr');
    tr.append(empty);
    body.replaceChildren(tr);
    return;
  }
  body.replaceChildren(...rows.map(cells => {
    const tr = element('tr');
    for (const value of cells) {
      const td = element('td');
      td.append(value);
      tr.append(td);
    }
    return tr;
  }));
}

function rateCell(pct, cleared, total) {
  const value = element('span');
  value.append(element('strong', '', unit(pct, '%', 1)));
  if (Number.isFinite(cleared) && Number.isFinite(total)) value.append(' ', element('small', '', cleared + '/' + total));
  return value;
}

function renderArchives({ema, evaluations, colab}) {
  text('ema-count', fmt(ema.length) + ' 份');
  table('ema-rows', ema.map(row => [row.name, fmt(row.version), fmt(row.size_mib, 2), date(row.created_at)]), 4);
  const r3 = run === 'v114-r3';
  const rollingRun = {'v114-r4': 'R4', 'v114-r5': 'R5', 'v114-r6': 'R6', 'v114-r7': 'R7', 'v114-r7b': 'R7b', 'v114-r8': 'R8', 'v114-r9': 'R9', 'v114-r10': 'R10'}[run];
  const golden = evaluations.rows.find(row => row.baseline);
  text('eval-title', rollingRun ? '黄金基线与 ' + rollingRun + ' 评测' : r3 ? '零样本与后续评测' : '严格配对评测');
  text('eval-scope', golden
    ? 'v' + golden.version + ' · ' + golden.wins + '/' + golden.runs + ' · ' + unit(golden.win_pct, '%', 1)
    : r3 ? '配对以同一批种子为准 · 楼层通过率以到达数为分母'
      : '固定 30 种子 · 楼层通过率以到达数为分母');
  table('eval-rows', evaluations.rows.map(row => {
    const label = element('span', '', row.arm + (row.version ? ' · v' + row.version : ''));
    label.title = [row.source, row.cohort_sha256 && '种子 SHA-256 · ' + row.cohort_sha256].filter(Boolean).join('\n');
    const wins = rateCell(row.win_pct, row.wins, row.runs);
    if (Number.isFinite(row.delta_win_pp)) {
      const delta = element('small', '', (row.delta_win_pp > 0 ? '+' : '') + fmt(row.delta_win_pp, 1) + ' pp');
      delta.title = row.delta_basis ?? '与同策略零样本学生比较';
      wins.append(' ', delta);
    }
    const floors = ['F48', 'F49'].map(floor => {
      const boss = row[floor];
      const cell = rateCell(boss.pass_pct_of_reached, boss.cleared, boss.reached);
      cell.title = '按全部种子计 ' + unit(boss.pass_pct_of_all, '%', 1);
      return cell;
    });
    return [label, row.mode, wins, ...floors];
  }), 5);
  $('colab-panel').hidden = colab === null;
  if (colab === null) return;
  text('colab-title', (rollingRun ?? 'R1') + ' Colab T4 批次');
  text('balance', unit(colab.balance?.cu, ' CU', 2));
  text('balance-time', colab.balance ? '本地归档 · ' + date(colab.balance.archived_at) : '本地归档');
  text('label-total', fmt(colab.total_labels));
  table('colab-rows', colab.batches.map(row => [row.name, fmt(row.unique_labels), date(row.archived_at)]), 3);
}

let refreshing = false;
let lastRefresh;
async function refresh() {
  if (refreshing) return;
  refreshing = true;
  $('refresh').disabled = true;
  try {
    const response = await fetch('/api/status?run=' + encodeURIComponent(run),
      {cache: 'no-store', signal: AbortSignal.timeout(4500)});
    if (!response.ok) throw new Error('HTTP ' + response.status);
    const data = await response.json();
    renderTraining(data.training);
    renderHardware(data.gpu, data.disk);
    const signature = [data.history.point_count, data.history.superseded_updates, data.history.points.at(-1)?.time].join('/');
    if (signature !== chartSignature) {
      renderCharts(data.history);
      chartSignature = signature;
    }
    renderArchives(data);
    lastRefresh = date(data.refreshed_at, true);
    text('stamp', '最后刷新 ' + lastRefresh);
    $('stamp').classList.remove('error');
  } catch {
    text('stamp', lastRefresh ? '刷新失败 · 上次 ' + lastRefresh : '暂未连接 · 自动重试');
    $('stamp').classList.add('error');
  } finally {
    refreshing = false;
    $('refresh').disabled = false;
  }
}

let resizeTimer;
window.addEventListener('resize', () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { if (chartHistory) renderCharts(chartHistory); }, 120);
});
$('refresh').addEventListener('click', refresh);
refresh();
setInterval(refresh, 5000);
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
