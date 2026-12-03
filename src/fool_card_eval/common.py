"""Bindings and evidence rules for the isolated v0.114.0 horizontal evaluation."""

import ctypes
from ctypes import wintypes
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
R3 = ROOT / "vendor/sts2headless-v0.114.0/r3"
GAME = ROOT / "vendor/alphadefect-game-v0.114.0"
STEAM = Path("G:/SteamLibrary/steamapps/common/Slay the Spire 2")
BASELINE = ROOT / "runs/fool-v114-baseline-20261125"
CKPT = ROOT / "runs/fool-v114-r3-train-20261126/ema/ema_v025000.pt"
ASSETS = ROOT / "data/fool_v114_card_assets"
SMOKE = ROOT / "runs/fool-v114-card-eval-smoke-v2-20261126"
DOTNET = ROOT / ".tools/dotnet/dotnet.exe"
VOCAB = R3 / "engine/catalog/vocab.txt"
NATIVE = Path(__file__).with_name("native")
REGRESSION = BASELINE / "v114_eval_30_seeds.json"
TRAIN_SEEDS = CKPT.parents[1] / "train_search_seeds.json"
VERSION = "v0.114.0"
GAME_COMMIT = "a7b9a9c0"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
GIB = 1024 ** 3


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def json_text(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def write_json(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def write_row(stream, row):
    stream.write(json_text(row) + "\n")
    stream.flush()


def indexed_rows(path):
    with input_path(path, ".jsonl").open("rb") as f:
        while line := f.readline():
            if line.strip():
                yield f.tell() - len(line), json.loads(line)


def rows(path):
    for _, row in indexed_rows(path):
        yield row


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def signature(data):
    return hashlib.sha256(json_text(data).encode("utf-8")).hexdigest()


def workspace_path(path):
    path = Path(path).resolve()
    path.relative_to(ROOT)
    if any(part.casefold().startswith(".env") for part in path.relative_to(ROOT).parts):
        raise ValueError("Environment files are outside the input and output contract")
    return path


def input_path(path, suffix):
    path = workspace_path(path)
    if path.suffix.lower() != suffix:
        raise ValueError(f"Expected a {suffix} input")
    return path


def out_dir(path):
    path = workspace_path(path)
    first, *rest = path.relative_to(ROOT).parts
    if first not in {"runs", "data"} or not rest:
        raise ValueError("Output must be a dedicated workspace runs/ or data/ subdirectory")
    if (rest[0].casefold().startswith("fool-v114-r3-")
            or rest[0].casefold() in {BASELINE.name, "fool-v114-r9-v29-20261128"}):
        raise ValueError("Output overlaps a frozen upstream run")
    path.mkdir(parents=True, exist_ok=True)
    return path


def vocab():
    names = VOCAB.read_text(encoding="utf-8").splitlines()
    if len(names) != 2559 or len(set(names)) != 2559 or names[-2:] != ["CARD.OPTIMISM", "CARD.TWIN_SHOT"]:
        raise RuntimeError("R3 vocabulary identity mismatch")
    return names


def card_id(value):
    value = value.upper().removeprefix("CARD.")
    if not re.fullmatch(r"[A-Z0-9_]+", value):
        raise ValueError(f"Invalid card ID {value!r}")
    return value


def eval_seeds(explicit=None, start=0, count=2):
    if explicit is None:
        if start < 0 or count < 1 or start + count > 100000:
            raise ValueError("Seed range must be within FE11400000–FE11499999")
        seeds = [f"FE114{i:05d}" for i in range(start, start + count)]
    else:
        seeds = [s.strip().upper() for value in explicit for s in value.split(",")]
    frozen = read_json(REGRESSION)["seeds"]
    if len(set(frozen)) != 30:
        raise RuntimeError("Invalid frozen R3 regression seed file")
    excluded = set(frozen) | set(read_json(TRAIN_SEEDS)["seeds"])
    if set(seeds) & excluded:
        raise ValueError("Seed overlaps the frozen R3 regression or training pool")
    if not seeds or len(set(seeds)) != len(seeds) or any(not re.fullmatch(r"FE114[0-9]{5}", s) for s in seeds):
        raise ValueError("Use distinct horizontal-evaluation seeds in namespace FE114#####")
    return seeds


def native_env(out, worker=None):
    user = out / ("engine-user" if worker is None else f"engine-user-w{worker}")
    user.mkdir(exist_ok=True)
    tmp = user / "tmp"
    tmp.mkdir(exist_ok=True)
    return dict(os.environ, STS2_GAME_DIR=str(GAME), FOOL_EVAL_VOCAB=str(VOCAB),
                FOOL_EVAL_NO_DOWNSIDE_RELICS=str(VOCAB.with_name("no_downside_relics.txt")),
                FOOL_EVAL_ENGINE_USER=str(user), DOTNET_EXE=str(DOTNET), DOTNET_ROOT=str(DOTNET.parent),
                DOTNET_CLI_HOME=str(user), STS2_ENGINE="csharp",
                TEMP=str(tmp), TMP=str(tmp), PYTHONDONTWRITEBYTECODE="1",
                DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_PROCESSOR_COUNT="1",
                OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                CUDA_VISIBLE_DEVICES="", STS2_FORCE_CRYSTAL_SPHERE="0")


def build_native(out, source=None, monitor=None):
    """Freeze the worker assembly and its runtime files before starting any worker."""
    build = out / "native-build"
    dll = build / "FoolCardEval.dll"
    if source == dll:
        for asset in (dll, dll.with_suffix(".deps.json"), dll.with_suffix(".runtimeconfig.json")):
            if not asset.is_file() or asset.stat().st_mode & stat.S_IWRITE:
                raise ValueError(f"Missing or writable frozen native asset: {asset}")
        return dll
    build.mkdir()
    if source is not None:
        for name in (dll.name, "FoolCardEval.deps.json", "FoolCardEval.runtimeconfig.json", "reseed_rewards.on"):
            asset = source if name == dll.name else source.with_name(name)
            if name != "reseed_rewards.on" or asset.is_file():
                shutil.copyfile(input_path(asset, asset.suffix), build / name)
    else:
        compile_native(out, build, monitor)
    for asset in build.iterdir():
        if asset.is_file():
            asset.chmod(stat.S_IREAD)
    return dll


def compile_native(out, build, monitor=None):
    intermediate = (out / "native-obj").as_posix() + "/"
    cmd = [DOTNET, "build", NATIVE / "FoolCardEval.csproj", "-c", "Release", "-m:1", "-o", build,
           f"-p:BaseIntermediateOutputPath={intermediate}", f"-p:MSBuildProjectExtensionsPath={intermediate}",
           "-p:UseSharedCompilation=false", "-p:UseAppHost=false"]
    with (out / "native-build.log").open("ab") as log, subprocess.Popen(
            cmd, cwd=ROOT, env=native_env(out), stdout=log, stderr=subprocess.STDOUT,
            creationflags=CREATE_NO_WINDOW) as process:
        if monitor:
            monitor.child = process.pid
        deadline = time.monotonic() + 120
        try:
            while process.poll() is None:
                if monitor:
                    monitor.check()
                if time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(cmd, 120)
                time.sleep(0.25)
        finally:
            if process.poll() is None:
                process.kill()
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, cmd)


def bind_r3():
    sys.path.insert(0, str(R3 / "python"))


class PerfInfo(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD)] + [
        (k, ctypes.c_size_t) for k in ("commit", "limit", "peak", "physical", "available", "cache",
                                     "kernel", "paged", "nonpaged", "page")
    ] + [(k, wintypes.DWORD) for k in ("handles", "processes", "threads")]


class ProcessMemory(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
        (k, ctypes.c_size_t) for k in ("peak_ws", "ws", "peak_paged", "paged", "peak_nonpaged",
                                     "nonpaged", "commit", "peak_commit", "private")
    ]


def memory():
    p = PerfInfo()
    if not ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(p), ctypes.sizeof(p)):
        raise OSError("GetPerformanceInfo failed")
    return {"commit_bytes": p.commit * p.page, "commit_limit_bytes": p.limit * p.page,
            "commit_free_bytes": (p.limit - p.commit) * p.page, "ram_free_bytes": p.available * p.page}


def process_memory(pid):
    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    info = ProcessMemory()
    info.size = ctypes.sizeof(info)
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        return 0, 0
    try:
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            wintypes.HANDLE(handle), ctypes.byref(info), info.size)
        return (int(info.private), int(info.ws)) if ok else (0, 0)
    finally:
        kernel.CloseHandle(handle)


class ResourceLimit(RuntimeError):
    pass


def ensure_headroom(commit, ram, snapshot=None):
    state = snapshot if snapshot is not None else memory()
    if state["commit_free_bytes"] < commit or state["ram_free_bytes"] < ram:
        raise ResourceLimit(
            f"Available Commit/RAM {state['commit_free_bytes'] / GIB:.2f}/{state['ram_free_bytes'] / GIB:.2f} GiB "
            f"below required {commit / GIB:.2f}/{ram / GIB:.2f} GiB")


class ResourceMonitor:
    """Sample system Commit and the aggregate live Python/native worker footprint."""

    def __init__(self, out, minimum=None, name="resources", workers=1, slots=None, halted=None):
        self.out = out
        self.name = name
        self.workers = workers
        self.slots = slots
        self.halted = halted
        self.minimum = minimum if minimum is not None else (1 + 2 * workers) * GIB
        self.minimum_ram = (1 + workers) * GIB
        self.child = None
        self.stop = threading.Event()
        self.start = memory()
        self.peak_commit = self.start["commit_bytes"]
        self.min_available = self.start["commit_free_bytes"]
        self.min_ram = self.start["ram_free_bytes"]
        self.peak_python = self.peak_engine = self.peak_combined = 0
        self.peak_ws = 0
        try:
            ensure_headroom(self.minimum, self.minimum_ram, self.start)
        except ResourceLimit:
            write_json(out / f"{name}.blocked-{time.time_ns()}.json",
                       {**self.start, "minimum_commit_free_bytes": self.minimum,
                        "minimum_ram_free_bytes": self.minimum_ram})
            raise

    def __enter__(self):
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()
        return self

    def sample(self):
        while not self.stop.is_set():
            snapshot = memory()
            self.peak_commit = max(self.peak_commit, snapshot["commit_bytes"])
            self.min_available = min(self.min_available, snapshot["commit_free_bytes"])
            self.min_ram = min(self.min_ram, snapshot["ram_free_bytes"])
            if self.halted is not None and (self.min_available < GIB or self.min_ram < GIB):
                self.halted.set()
            pairs = self.slots[:] if self.slots is not None else [0, self.child]
            python_stats = [process_memory(pid) for pid in [os.getpid(), *pairs[::2]] if pid]
            engine_stats = [process_memory(pid) for pid in pairs[1::2] if pid]
            python = sum(p[0] for p in python_stats)
            engine = sum(p[0] for p in engine_stats)
            self.peak_python = max(self.peak_python, python)
            self.peak_engine = max(self.peak_engine, engine)
            self.peak_combined = max(self.peak_combined, python + engine)
            self.peak_ws = max(self.peak_ws, sum(p[1] for p in python_stats + engine_stats))
            self.stop.wait(0.25)

    def check(self, startup=False):
        ensure_headroom(self.minimum if startup else GIB, self.minimum_ram if startup else GIB)

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.report_path = self.out / f"{self.name}-{time.time_ns()}.json"
        self.metrics = {
            "start": self.start, "end": memory(), "workers": self.workers, "device": "cpu",
            "minimum_commit_free_bytes_at_start": self.minimum, "minimum_ram_free_bytes_at_start": self.minimum_ram,
            "system_peak_commit_bytes": self.peak_commit, "system_min_commit_free_bytes": self.min_available,
            "system_min_ram_free_bytes": self.min_ram, "combined_peak_working_set_bytes": self.peak_ws,
            "python_peak_private_bytes": self.peak_python, "engine_peak_private_bytes": self.peak_engine,
            "combined_peak_private_bytes": self.peak_combined,
        }
        write_json(self.report_path, self.metrics)
