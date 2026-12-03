"""Option A (0-CU Local RTX 4070): Complete Fresh-200 Boss,Elite 32-sim for `s3_pool16` & `s3_pool16_vens`.

Exact author controls (identical to G4 Prescription 4):
  `obs_format=29 / FP32 / TF32=OFF / strip_priv=True / loop_cut=True / stall_turns=20 / route_summary=True`
  4 parallel shards x 4 rollout procs (+4 main envs = 20 engines across all 20 logical threads of i5-13600KF).

Arms (each 200 seeds on `fresh_200_seeds.json`):
  1. `s3_pool16`      — `student_s3_dr273_pool16.pt` (was 29/60 = 48.3% before r12-g4 hit 22.8h recycle!)
  2. `s3_pool16_vens` — `student_s3_dr273_pool16.pt` + `--value-ckpts` 4 post-DR271 EMA value heads
                        (`ema_v032000, ema_v032400, ema_v032800, ema_v033200`)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = Path(__file__).resolve().parent
R3 = ROOT / "vendor/sts2headless-v0.114.0/r3"
DLL = R3 / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
GAME = ROOT / "vendor/alphadefect-game-v0.114.0"
DOTNET = ROOT / ".tools/dotnet/dotnet.exe"
FRESH200 = RUN_ROOT / "fresh_200_seeds.json"
POOL16_CKPT = RUN_ROOT / "p3_soup_distill/student_s3_dr273_pool16.pt"
S3_EMA_DIR = RUN_ROOT / "stage3_dr271/synced/ema"
OUT_DIR = RUN_ROOT / "p4_local_pool16"


def wilson_ci(w: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = w / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2.0 * n)) / den
    rad = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / den
    return 100.0 * max(0.0, cen - rad), 100.0 * min(1.0, cen + rad)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def run_worker(arm: str, ckpt: Path, vckpts: str, seeds: list[str], procs: int, out_jsonl: Path, shard_idx: int) -> None:
    os.environ.update({
        "PYTHONPATH": f"{R3 / 'python'};{R3 / 'tools'};{R3 / 'tools/future'}",
        "DOTNET_EXE": str(DOTNET),
        "STS2_GAME_DIR": str(GAME),
        "STS2_ENGINE": "csharp",
        "DOTNET_PROCESSOR_COUNT": "1",
        "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
        "NVIDIA_TF32_OVERRIDE": "0",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "PYTHONUTF8": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": "0",
    })
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    os.chdir(str(R3))
    for p in (R3 / "python", R3 / "tools", R3 / "tools/future"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import sts2env.env as env_mod
    env_mod.DOTNET = DOTNET
    import run_search

    with ckpt.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    done = set()
    for prev_jf in sorted(out_jsonl.parent.glob(f"{arm}_s32_sh*.jsonl")):
        for ln in prev_jf.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done.add(json.loads(ln)["seed"])

    rk = json.dumps({"obs_format": 29, "loop_cut": True, "stall_turns": 20})
    tmp_s = out_jsonl.parent / f"_seeds_{arm}_sh{shard_idx}.json"
    tmp_s.write_text(json.dumps(seeds), encoding="utf-8")
    argv = [
        "--seeds", str(tmp_s),
        "--runs", str(len(seeds)),
        "--ckpt", str(ckpt),
        "--out", str(out_jsonl.parent / f"eng_{arm}_sh{shard_idx}"),
        "--character", "FOOL",
        "--rooms", "Boss,Elite",
        "--sims", "32",
        "--procs", str(procs),
        "--policy-seed", "0",
        "--device", "cuda",
        "--dll", str(DLL),
        "--req-extra", rk,
    ]
    args = run_search.parse(argv)
    args.k_shard = 0
    args.room_set = set(args.rooms.split(","))
    args.act_set = None
    args.req_extra_d = json.loads(rk)
    args.all_rooms = False
    if vckpts:
        args.value_ckpts = vckpts
    Path(args.out).mkdir(parents=True, exist_ok=True)
    runner = run_search.RunTreeRunner(args)
    assert runner.ev.strip_priv is True
    assert not torch.backends.cuda.matmul.allow_tf32
    assert {p.dtype for p in runner.ev.net.parameters()} == {torch.float32}

    wins = sum(1 for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip() and json.loads(ln).get("win")) if out_jsonl.exists() else 0
    t0 = time.monotonic()
    try:
        with out_jsonl.open("a", encoding="utf-8") as fh:
            for i, seed in enumerate(seeds, 1):
                if seed in done:
                    continue
                runner.acc = {}
                runner.a.sims = 32
                with torch.autocast(device_type="cuda", enabled=False):
                    row = runner.play_run(seed)
                row["model"] = arm
                row["sims"] = 32
                row["model_sha256"] = sha
                wins += int(bool(row.get("win")))
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                if i % 5 == 0 or i == len(seeds):
                    print(f"[{arm}-S{shard_idx}] {i:2d}/{len(seeds)} cum={wins}/{i} ({100*wins/i:.1f}%) [{time.monotonic()-t0:.0f}s]", flush=True)
    finally:
        runner.close()


def load_arm_rows(arm: str) -> list[dict]:
    by_seed = {}
    for jf in sorted(OUT_DIR.glob(f"{arm}_s32_sh*.jsonl")):
        for ln in jf.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                by_seed[r["seed"]] = r
    return list(by_seed.values())


def write_report() -> str:
    lines = [
        "# Option A (0-CU Local RTX 4070): Fresh-200 Boss,Elite 32-sim for `s3_pool16` & `s3_pool16_vens`",
        "",
        "Controls: `obs_format=29 / FP32 / TF32=OFF / strip_priv=True / loop_cut=True / stall_turns=20 / route_summary=True` · Local RTX 4070 (0 CU)",
        "Reference G4 Fresh-200 32-sim scores (same controls): `r1_incumbent = 58/200 (29.0%)` · `s3_soup = 87/200 (43.5%)` · `s3_ema = 90/200 (45.0%)`",
        "",
        "| Arm | Done | Wins | Rate (95% Wilson CI) | Mean Fl | Stuck | Act 1/2/3 Deaths | Searches / Changed |",
        "|---|---:|---|---:|---:|---:|---|---|",
    ]
    arm_data = {}
    for arm in ("s3_pool16", "s3_pool16_vens"):
        rows = load_arm_rows(arm)
        if not rows:
            continue
        arm_data[arm] = rows
        n = len(rows)
        w = sum(1 for r in rows if r.get("win"))
        lo, hi = wilson_ci(w, n)
        fl = statistics.mean(int(r.get("floor") or 0) for r in rows)
        stk = sum(1 for r in rows if r.get("stuck"))
        d1 = sum(1 for r in rows if not r.get("win") and int(r.get("act") or 0) == 0)
        d2 = sum(1 for r in rows if not r.get("win") and int(r.get("act") or 0) == 1)
        d3 = sum(1 for r in rows if not r.get("win") and int(r.get("act") or 0) >= 2)
        srch = statistics.mean(int(r.get("searches") or 0) for r in rows)
        chg = statistics.mean(int(r.get("changed") or 0) for r in rows)
        lines.append(f"| `{arm}` | {n}/200 | **{w}/{n}** | **{100*w/n:.1f}%** (`{lo:.1f}–{hi:.1f}%`) | {fl:.2f} | {stk} | `{d1}/{d2}/{d3}` | {srch:.1f} / {chg:.1f} |")

    if "s3_pool16" in arm_data and "s3_pool16_vens" in arm_data:
        by_a = {r["seed"]: bool(r.get("win")) for r in arm_data["s3_pool16"]}
        by_b = {r["seed"]: bool(r.get("win")) for r in arm_data["s3_pool16_vens"]}
        common = sorted(set(by_a) & set(by_b))
        g = sum(1 for s in common if by_b[s] and not by_a[s])
        l = sum(1 for s in common if by_a[s] and not by_b[s])
        p = mcnemar_exact(g, l)
        lines.append("")
        lines.append(f"Paired `s3_pool16_vens` vs `s3_pool16` ({len(common)} common seeds): `{100*(g-l)/max(1,len(common)):+.1f} pp` (`+{g}/-{l}`, exact McNemar `p={p:.4f}`).")

    txt = "\n".join(lines) + "\n"
    (OUT_DIR / "REPORT_LOCAL_POOL16_FRESH200.md").write_text(txt, encoding="utf-8")
    return txt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shards", type=int, default=10)
    ap.add_argument("--vens-shards", type=int, default=8)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--worker", type=int, default=-1)
    ap.add_argument("--arm", default="")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seeds = json.loads(FRESH200.read_text(encoding="utf-8"))
    assert len(seeds) == 200
    vckpts_str = ",".join(str(S3_EMA_DIR / f"ema_v{v:06d}.pt") for v in (32000, 32400, 32800, 33200))

    if args.worker >= 0:
        mine = [s for i, s in enumerate(seeds) if i % args.shards == args.worker]
        vc = vckpts_str if args.arm == "s3_pool16_vens" else ""
        run_worker(args.arm, POOL16_CKPT, vc, mine, args.procs, OUT_DIR / f"{args.arm}_s32_sh{args.worker}.jsonl", args.worker)
        return 0

    py = sys.executable
    for arm, n_sh in (("s3_pool16", args.shards), ("s3_pool16_vens", args.vens_shards)):
        print(f"\n=== [LOCAL-P4] Starting {arm} (200 seeds, {n_sh} shards x {args.procs} procs) ===", flush=True)
        t0 = time.monotonic()
        ps = [
            subprocess.Popen([py, "-u", "-B", "-X", "utf8", str(Path(__file__).resolve()),
                              "--worker", str(wi), "--arm", arm, "--shards", str(n_sh), "--procs", str(args.procs)])
            for wi in range(n_sh)
        ]
        while any(p.poll() is None for p in ps):
            time.sleep(30)
            rows = load_arm_rows(arm)
            if rows:
                w = sum(1 for r in rows if r.get("win"))
                print(f"[LOCAL-P4] {arm}: {len(rows)}/200 done, wins={w} ({100*w/len(rows):.1f}%) [{time.monotonic()-t0:.0f}s]", flush=True)
        bad = [p.returncode for p in ps if p.returncode != 0]
        assert not bad, f"Worker error in {arm}: {bad}"
        print(f"=== [LOCAL-P4] Completed {arm} in {time.monotonic()-t0:.0f}s ===\n" + write_report(), flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
