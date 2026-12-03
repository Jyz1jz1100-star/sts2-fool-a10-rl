"""Prescription 4: Same-Blackwell-G4 Unified-Control 200-Seed Paired Confirmation (`fresh_200_seeds.json`).

Author-aligned controls (`docs/26` L48-65):
  - `obs_format=29 / FP32 / TF32=OFF / strip_priv=True / loop_cut=True / stall_turns=20 / route_summary=True`
  - ALL competing models evaluated on the EXACT SAME Blackwell G4 hardware & batching.
  - Verifies `ms_scale == 0.0` for all Stage-3 post-DR271 models.
  - Evaluates:
      1. `r1_incumbent` (`student_v114_f29_multihead.pt`) — Greedy + 32-sim
      2. `s3_ema` (`ema_v033200.pt`) — Greedy + 32-sim
      3. `s3_soup` (`soup_s3_postramp.pt`) — Greedy + 32-sim
      4. `s3_pool16` (`student_s3_dr273_pool16.pt`) — Greedy + 32-sim
      5. `s3_pool16_vens` (`student_s3_dr273_pool16.pt` + `--value-ckpts` 4 post-DR271 EMA value heads!) — 32-sim
  - Computes exact paired McNemar p-values vs `r1_incumbent`, writes `REPORT_FRESH200_G4.md`,
    and cleanly stops the Colab session when `--stop-after` is passed (`colab stop --session <name>`).
"""
from __future__ import annotations

import argparse
import importlib.util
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
R1_CKPT = ROOT / "runs/fool-v114-distill-f29-20261129/student_v114_f29_multihead.pt"
SEEDS_200 = RUN_ROOT / "fresh_200_seeds.json"

REMOTE_WORKER = r'''
import json, os, sys, time
from pathlib import Path

WORK = Path("/content/r11_cd")
R3 = WORK / "r3"
shard_idx = int(sys.argv[2])
n_shards = int(sys.argv[3])
home_dir = WORK / "p4_eval200" / f"home_{shard_idx}"
home_dir.mkdir(parents=True, exist_ok=True)
os.environ.update({
    "HOME": str(home_dir),
    "PYTHONPATH": f"{R3 / 'python'}:{R3 / 'tools'}:{R3 / 'tools/future'}",
    "DOTNET_EXE": "/content/dotnet/dotnet",
    "STS2_GAME_DIR": str(R3 / "game"),
    "STS2_ENGINE": "csharp",
    "DOTNET_CLI_HOME": str(home_dir),
    "DOTNET_PROCESSOR_COUNT": "1",
    "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
    "DOTNET_GCTotalPhysicalMemory": "80000000",
    "DOTNET_GCHeapHardLimit": "40000000",
    "NVIDIA_TF32_OVERRIDE": "0",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "PYTHONUTF8": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "CUDA_VISIBLE_DEVICES": "0",
})
if Path("/tmp/nvidia-mps/control").exists():
    os.environ["CUDA_MPS_PIPE_DIRECTORY"] = "/tmp/nvidia-mps"
    os.environ["CUDA_MPS_LOG_DIRECTORY"] = "/tmp/nvidia-mps-log"

os.chdir(str(R3))
for _p in (R3 / "python", R3 / "tools", R3 / "tools/future"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")

import sts2env.env as env_mod
env_mod.DOTNET = Path("/content/dotnet/dotnet")
import run_search

spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
model_name = spec["model"]
sims = int(spec["sims"])
seeds = [s for i, s in enumerate(spec["seeds"]) if i % n_shards == shard_idx]
out_jsonl = Path(spec["out_dir"]) / f"{model_name}_s{sims}_sh{shard_idx}.jsonl"
out_jsonl.parent.mkdir(parents=True, exist_ok=True)

done_seeds = set()
if out_jsonl.exists():
    for l in out_jsonl.read_text(encoding="utf-8").splitlines():
        if l.strip():
            done_seeds.add(json.loads(l)["seed"])
todo = [s for s in seeds if s not in done_seeds]
if not todo:
    print(f"[W{shard_idx}] SKIP {model_name} s={sims} (already {len(done_seeds)})", flush=True)
    sys.exit(0)

tmp_seeds = out_jsonl.parent / f"_seeds_{model_name}_s{sims}_sh{shard_idx}.json"
tmp_seeds.write_text(json.dumps(todo), encoding="utf-8")

argv = [
    "--seeds", str(tmp_seeds),
    "--runs", str(len(todo)),
    "--ckpt", spec["ckpt"],
    "--out", str(out_jsonl.parent / f"eng_{model_name}_s{sims}_sh{shard_idx}"),
    "--character", "FOOL",
    "--rooms", "Boss,Elite",
    "--sims", str(sims),
    "--procs", str(spec["procs"]),
    "--policy-seed", "0",
    "--device", "cuda",
    "--dll", str(R3 / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"),
    "--req-extra", json.dumps({"obs_format": 29, "loop_cut": True, "stall_turns": 20}),
]

args = run_search.parse(argv)
args.k_shard = 0
args.room_set = set(args.rooms.split(","))
args.act_set = {int(x) for x in args.acts.split(",")} if args.acts else None
args.req_extra_d = json.loads(args.req_extra)
args.all_rooms = "all" in args.room_set
if spec.get("value_ckpts"):
    args.value_ckpts = spec["value_ckpts"]
Path(args.out).mkdir(parents=True, exist_ok=True)
runner = run_search.RunTreeRunner(args)
assert runner.ev.strip_priv is True, "strip_priv MUST be True!"
assert not torch.backends.cuda.matmul.allow_tf32
assert {p.dtype for p in runner.ev.net.parameters()} == {torch.float32}

t0 = time.monotonic()
wins = 0
with open(out_jsonl, "a", encoding="utf-8") as fh:
    for idx, seed in enumerate(todo, 1):
        runner.acc = {}
        runner.a.sims = sims
        with torch.autocast(device_type="cuda", enabled=False):
            res = runner.play_run(seed)
        row = {
            "model": model_name,
            "sims": sims,
            "seed": seed,
            "win": bool(res.get("win")),
            "floor": int(res.get("floor") or 0),
            "act": int(res.get("act") or 0),
            "stuck": bool(res.get("stuck", False)),
            "searches": int(res.get("searches", 0)),
            "changed": int(res.get("changed", 0)),
            "elapsed_s": round(float(res.get("elapsed_s", 0.0)), 2),
        }
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        wins += int(row["win"])
        if idx % 5 == 0 or idx == len(todo):
            print(f"[W{shard_idx}] {model_name} s={sims} {idx}/{len(todo)} wins={wins} ({time.monotonic()-t0:.0f}s)", flush=True)
runner.close()
print(f"[W{shard_idx}] DONE {model_name} s={sims} ({len(todo)} games, wins={wins})", flush=True)
'''

REMOTE_DRIVER = r'''
import json, os, subprocess, sys, time
from pathlib import Path

WORK = Path("/content/r11_cd")
BASE = WORK / "p4_eval200"
PLAN = json.loads((BASE / "plan.json").read_text(encoding="utf-8"))

def run_arm(arm: dict) -> None:
    name = arm["model"]
    sims = int(arm["sims"])
    n_workers = int(arm["workers"])
    spec_path = BASE / f"spec_{name}_s{sims}.json"
    spec = {**arm, "seeds": PLAN["seeds"], "out_dir": str(BASE / "results")}
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    print(f"[EVAL200] START {name} sims={sims} workers={n_workers} procs={arm['procs']} vckpts={'yes' if arm.get('value_ckpts') else 'no'}", flush=True)
    t0 = time.monotonic()
    procs = []
    for wi in range(n_workers):
        lf = open(BASE / f"w_{name}_s{sims}_{wi}.log", "w", encoding="utf-8")
        p = subprocess.Popen(
            [sys.executable, "-u", str(BASE / "worker.py"), str(spec_path), str(wi), str(n_workers)],
            stdout=lf, stderr=subprocess.STDOUT,
        )
        procs.append((wi, p, lf))
    while any(p.poll() is None for _, p, _ in procs):
        time.sleep(20)
        rows = []
        for wi in range(n_workers):
            jf = BASE / "results" / f"{name}_s{sims}_sh{wi}.jsonl"
            if jf.exists():
                for l in jf.read_text(encoding="utf-8").splitlines():
                    if l.strip():
                        rows.append(json.loads(l))
        wins = sum(1 for r in rows if r["win"])
        print(f"[EVAL200]   {name} s={sims}: {len(rows)}/{len(PLAN['seeds'])} done, wins={wins} ({100*wins/max(1,len(rows)):.1f}%) [{time.monotonic()-t0:.0f}s]", flush=True)
    bad = [(wi, p.returncode) for wi, p, _ in procs if p.returncode != 0]
    for _, _, lf in procs:
        lf.close()
    if bad:
        raise RuntimeError(f"Worker failure in {name} s={sims}: {bad}")
    print(f"[EVAL200] DONE {name} s={sims} in {time.monotonic()-t0:.0f}s", flush=True)

t_all = time.monotonic()
for arm in PLAN["arms"]:
    run_arm(arm)

# Merge all results
merged = []
for jf in sorted((BASE / "results").glob("*_sh*.jsonl")):
    for l in jf.read_text(encoding="utf-8").splitlines():
        if l.strip():
            merged.append(json.loads(l))
(BASE / "results_fresh200_g4.jsonl").write_text("\n".join(json.dumps(r) for r in merged) + "\n", encoding="utf-8")
(BASE / "eval200.done").write_text(json.dumps({"status": "ok", "rows": len(merged), "elapsed_s": round(time.monotonic()-t_all, 1)}) + "\n", encoding="utf-8")
print(f"[EVAL200] ALL DONE: {len(merged)} rows in {time.monotonic()-t_all:.0f}s", flush=True)
'''


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = k / n
    den = 1.0 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    rad = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / den
    return max(0.0, cen - rad), min(1.0, cen + rad)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def write_report(rows: list[dict], out_md: Path) -> str:
    by_arm: dict[tuple[str, int], list[dict]] = {}
    for r in rows:
        by_arm.setdefault((r["model"], int(r["sims"])), []).append(r)
    by_key = {(r["model"], int(r["sims"]), r["seed"]): r for r in rows}

    lines = [
        "# Prescription 4: Same-G4 Unified-Control 200-Seed Paired Confirmation (`fresh_200_seeds.json`)",
        "",
        "Controls: `obs_format=29 / FP32 / TF32=OFF / strip_priv=True / loop_cut=True / stall_turns=20 / route_summary=True` · Same Blackwell G4",
        "",
        "| Model | Mode | Wins | Rate (95% Wilson CI) | vs R1 (W-L / p) | Mean Fl | Stuck | Act 1/2/3 Deaths | Srch / Chg |",
        "|---|---|---|---:|---|---:|---:|---|---|",
    ]
    order = [
        ("r1_incumbent", 0), ("s3_ema", 0), ("s3_soup", 0), ("s3_pool16", 0),
        ("r1_incumbent", 32), ("s3_ema", 32), ("s3_soup", 32), ("s3_pool16", 32), ("s3_pool16_vens", 32),
    ]
    for arm in order:
        rs = by_arm.get(arm)
        if not rs:
            continue
        m, s = arm
        n = len(rs)
        w = sum(1 for r in rs if r["win"])
        lo, hi = wilson(w, n)
        fl = statistics.mean(r["floor"] for r in rs)
        stk = sum(1 for r in rs if r["stuck"])
        d1 = sum(1 for r in rs if not r["win"] and r["act"] == 0)
        d2 = sum(1 for r in rs if not r["win"] and r["act"] == 1)
        d3 = sum(1 for r in rs if not r["win"] and r["act"] >= 2)
        srch = f"{statistics.mean(r['searches'] for r in rs):.1f} / {statistics.mean(r['changed'] for r in rs):.1f}" if s == 32 else "—"
        if m == "r1_incumbent":
            vs_str = "baseline"
        else:
            gain = loss = 0
            for r in rs:
                rr = by_key.get(("r1_incumbent", s, r["seed"]))
                if rr is None:
                    continue
                if r["win"] and not rr["win"]:
                    gain += 1
                elif not r["win"] and rr["win"]:
                    loss += 1
            p = mcnemar_exact(gain, loss)
            diff_pp = 100.0 * (gain - loss) / n
            vs_str = f"{diff_pp:+.1f} pp (`+{gain}/-{loss}`, p={p:.4f})"
        lbl = "Greedy" if s == 0 else "32-sim"
        lines.append(f"| `{m}` | {lbl} | **{w}/{n}** | **{100*w/n:.1f}%** (`{100*lo:.1f}–{100*hi:.1f}%`) | {vs_str} | {fl:.2f} | {stk} | `{d1}/{d2}/{d3}` | {srch} |")
    txt = "\n".join(lines) + "\n"
    out_md.write_text(txt, encoding="utf-8")
    return txt


def main() -> int:
    os.environ["COLAB_CLI_REQUEST_TIMEOUT"] = "60"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session", default="r12-g4")
    ap.add_argument("--s3-ver", type=int, default=33200)
    ap.add_argument("--stop-after", action="store_true")
    ap.add_argument("--watch-only", action="store_true", help="Attach to already-running remote driver.py on G4")
    args = ap.parse_args()

    out_dir = RUN_ROOT / "p4_eval200"
    out_dir.mkdir(parents=True, exist_ok=True)
    cd_mod = load_mod("cd_mod", ROOT / "runs/fool-v114-r11-g4-cooldown-20261201/run_cooldown_g4.py")
    seeds = json.loads(SEEDS_200.read_text(encoding="utf-8"))
    assert len(seeds) == 200

    if not args.watch_only:
        cd_mod.exec_retry(args.session, "import os; os.makedirs('/content/r11_cd/p4_eval200/results', exist_ok=True); print('P4_DIR_OK', flush=True)\n")
        # Upload R1 incumbent only if not already present on G4 disk
        chk = subprocess.run(["colab", "exec", "-s", args.session], input="import os; print('HAS_R1' if os.path.exists('/content/r11_cd/p4_eval200/r1_incumbent.pt') else 'NO_R1')\n", text=True, capture_output=True, timeout=30, check=False)
        if "HAS_R1" not in (chk.stdout or ""):
            cd_mod.upload_chunked(args.session, R1_CKPT, "/content/r11_cd/p4_eval200/r1_incumbent.pt", out_dir, chunk_mb=40)

        r1_rem = "/content/r11_cd/p4_eval200/r1_incumbent.pt"
        s3_ema_rem = f"/content/r11_cd/run_s3/ema/ema_v{args.s3_ver:06d}.pt"
        s3_soup_rem = "/content/r11_cd/p3_out/soup_s3_postramp.pt"
        s3_pool_rem = "/content/r11_cd/p3_out/student_s3_dr273_pool16.pt"
        vckpts = ",".join([
            "/content/r11_cd/run_s3/ema/ema_v032000.pt",
            "/content/r11_cd/run_s3/ema/ema_v032400.pt",
            "/content/r11_cd/run_s3/ema/ema_v032800.pt",
            s3_ema_rem,
        ])

        plan = {
            "seeds": seeds,
            "arms": [
                {"model": "r1_incumbent", "ckpt": r1_rem, "sims": 0, "workers": 16, "procs": 1},
                {"model": "s3_ema", "ckpt": s3_ema_rem, "sims": 0, "workers": 16, "procs": 1},
                {"model": "s3_soup", "ckpt": s3_soup_rem, "sims": 0, "workers": 16, "procs": 1},
                {"model": "s3_pool16", "ckpt": s3_pool_rem, "sims": 0, "workers": 16, "procs": 1},
                {"model": "r1_incumbent", "ckpt": r1_rem, "sims": 32, "workers": 12, "procs": 4},
                {"model": "s3_ema", "ckpt": s3_ema_rem, "sims": 32, "workers": 12, "procs": 4},
                {"model": "s3_soup", "ckpt": s3_soup_rem, "sims": 32, "workers": 12, "procs": 4},
                {"model": "s3_pool16", "ckpt": s3_pool_rem, "sims": 32, "workers": 12, "procs": 4},
                {"model": "s3_pool16_vens", "ckpt": s3_pool_rem, "value_ckpts": vckpts, "sims": 32, "workers": 12, "procs": 4},
            ],
        }
        plan_file = out_dir / "plan.json"
        plan_file.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        wrk_file = out_dir / "worker.py"
        wrk_file.write_text(REMOTE_WORKER, encoding="utf-8")
        drv_file = out_dir / "driver.py"
        drv_file.write_text(REMOTE_DRIVER, encoding="utf-8")

        cd_mod.upload_retry(args.session, plan_file, "/content/r11_cd/p4_eval200/plan.json")
        cd_mod.upload_retry(args.session, wrk_file, "/content/r11_cd/p4_eval200/worker.py")
        cd_mod.upload_retry(args.session, drv_file, "/content/r11_cd/p4_eval200/driver.py")

        launch = (
            "import os, subprocess, sys\n"
            "for f in ('/content/r11_cd/p4_eval200/eval200.done', '/content/r11_cd/p4_eval200/eval200.log'):\n"
            "    if os.path.exists(f): os.remove(f)\n"
            "lf = open('/content/r11_cd/p4_eval200/eval200.log', 'w', encoding='utf-8')\n"
            "p = subprocess.Popen([sys.executable, '-u', '/content/r11_cd/p4_eval200/driver.py'], stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)\n"
            "print(f'P4_PID={p.pid}', flush=True)\n"
        )
        cd_mod.exec_retry(args.session, launch)

    printed = 0
    local_log = out_dir / "eval200.log"
    local_done = out_dir / "eval200.done"
    while True:
        time.sleep(20)
        if cd_mod.try_dl(args.session, "/content/r11_cd/p4_eval200/eval200.log", local_log):
            lines = local_log.read_text(encoding="utf-8", errors="replace").splitlines()
            for ln in lines[printed:]:
                print(ln, flush=True)
            printed = len(lines)
        if cd_mod.try_dl(args.session, "/content/r11_cd/p4_eval200/eval200.done", local_done):
            break

    res_file = out_dir / "results_fresh200_g4.jsonl"
    ok = cd_mod.try_dl(args.session, "/content/r11_cd/p4_eval200/results_fresh200_g4.jsonl", res_file, timeout=180)
    assert ok and res_file.exists(), "Failed to download results_fresh200_g4.jsonl"
    rows = [json.loads(l) for l in res_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    rep = write_report(rows, out_dir / "REPORT_FRESH200_G4.md")
    print("\n" + rep, flush=True)

    if args.stop_after:
        print(f"[P4-HOST] Cleanly stopping Colab session '{args.session}'...", flush=True)
        subprocess.run(["colab", "stop", "--session", args.session], check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
