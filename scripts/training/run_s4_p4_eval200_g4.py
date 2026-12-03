"""Stage 4 Final Confirmation: Same-Blackwell-G4 Unified-Control 200-Seed Eval (`fresh_200_seeds.json`).

Evaluates all 4 Stage-4 finish contenders on `r12-s4` under strict unified author controls:
  `obs_format=29 / FP32 / TF32=OFF / strip_priv=True / loop_cut=True / stall_turns=20 / route_summary=True`
Arms:
  1. `s4_ema`         (`ema_v036200.pt`)             — Greedy + 32-sim
  2. `s4_soup`        (`soup_s4_L1200.pt`)           — Greedy + 32-sim
  3. `s4_pool16`      (`student_s4_dr273_pool16.pt`) — Greedy + 32-sim
  4. `s4_pool16_vens` (`s4_pool16` + 4 Stage-4 EMA value heads `35000/35400/35800/36200`) — 32-sim
  (Also runs `s3_pool16` 32-sim or compares cleanly against our G4/local `Fresh-200` baselines!)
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
SEEDS_200 = RUN_ROOT / "fresh_200_seeds.json"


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


def write_report(rows: list[dict], ref_pool16: dict[str, dict], out_md: Path) -> str:
    by_arm: dict[tuple[str, int], list[dict]] = {}
    for r in rows:
        by_arm.setdefault((r["model"], int(r["sims"])), []).append(r)

    lines = [
        "# Stage 4 Final Confirmation (`fresh_200_seeds.json`, Same Blackwell G4)",
        "",
        "Controls: `obs_format=29 / FP32 / TF32=OFF / strip_priv=True / loop_cut=True / stall_turns=20 / route_summary=True`",
        "Historical `Fresh-200` references (same controls): `r1 = 21.0% / 29.0%` · `s3_soup = 43.5% / 43.5%` · `s3_ema = 38.5% / 45.0%` · `s3_pool16 = 35.0% / 49.0%` · `s3_pool16_vens = 50.0%`",
        "",
        "| Model | Mode | Wins | Rate (95% Wilson CI) | vs Stage-3 `s3_pool16` (32-sim paired) | Mean Fl | Stuck | Act 1/2/3 Deaths | Srch / Chg |",
        "|---|---|---|---:|---|---:|---:|---|---|",
    ]
    order = [
        ("s4_ema", 0), ("s4_soup", 0), ("s4_pool16", 0),
        ("s4_ema", 32), ("s4_soup", 32), ("s4_pool16", 32), ("s4_pool16_vens", 32),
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
        if s == 32 and ref_pool16:
            g = sum(1 for r in rs if r["win"] and not ref_pool16.get(r["seed"], {}).get("win"))
            l = sum(1 for r in rs if not r["win"] and ref_pool16.get(r["seed"], {}).get("win"))
            p = mcnemar_exact(g, l)
            vs_str = f"{100*(g-l)/n:+.1f} pp (`+{g}/-{l}`, p={p:.4f})"
        else:
            vs_str = "—"
        lbl = "Greedy" if s == 0 else "32-sim"
        lines.append(f"| `{m}` | {lbl} | **{w}/{n}** | **{100*w/n:.1f}%** (`{100*lo:.1f}–{100*hi:.1f}%`) | {vs_str} | {fl:.2f} | {stk} | `{d1}/{d2}/{d3}` | {srch} |")
    txt = "\n".join(lines) + "\n"
    out_md.write_text(txt, encoding="utf-8")
    return txt


def main() -> int:
    os.environ["COLAB_CLI_REQUEST_TIMEOUT"] = "60"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session", default="r12-s4")
    ap.add_argument("--s4-ver", type=int, default=36200)
    ap.add_argument("--stop-after", action="store_true")
    ap.add_argument("--watch-only", action="store_true")
    args = ap.parse_args()

    out_dir = RUN_ROOT / "s4_p4_eval200"
    out_dir.mkdir(parents=True, exist_ok=True)
    cd_mod = load_mod("cd_mod", ROOT / "runs/fool-v114-r11-g4-cooldown-20261201/run_cooldown_g4.py")
    p4_mod = load_mod("p4_mod", RUN_ROOT / "run_p4_eval200_g4.py")
    seeds = json.loads(SEEDS_200.read_text(encoding="utf-8"))
    assert len(seeds) == 200

    if not args.watch_only:
        cd_mod.exec_retry(args.session, "import os; os.makedirs('/content/r11_cd/s4_p4_eval200/results', exist_ok=True); print('S4P4_DIR_OK', flush=True)\n")

        s4_ema_rem = f"/content/r11_cd/run_s4/ema/ema_v{args.s4_ver:06d}.pt"
        s4_soup_rem = "/content/r11_cd/s4_p3_out/soup_s4_L1200.pt"
        s4_pool_rem = "/content/r11_cd/s4_p3_out/student_s4_dr273_pool16.pt"
        vckpts = ",".join([
            "/content/r11_cd/run_s4/ema/ema_v035000.pt",
            "/content/r11_cd/run_s4/ema/ema_v035400.pt",
            "/content/r11_cd/run_s4/ema/ema_v035800.pt",
            s4_ema_rem,
        ])

        plan = {
            "seeds": seeds,
            "arms": [
                {"model": "s4_ema", "ckpt": s4_ema_rem, "sims": 0, "workers": 16, "procs": 1},
                {"model": "s4_soup", "ckpt": s4_soup_rem, "sims": 0, "workers": 16, "procs": 1},
                {"model": "s4_pool16", "ckpt": s4_pool_rem, "sims": 0, "workers": 16, "procs": 1},
                {"model": "s4_ema", "ckpt": s4_ema_rem, "sims": 32, "workers": 12, "procs": 4},
                {"model": "s4_soup", "ckpt": s4_soup_rem, "sims": 32, "workers": 12, "procs": 4},
                {"model": "s4_pool16", "ckpt": s4_pool_rem, "sims": 32, "workers": 12, "procs": 4},
                {"model": "s4_pool16_vens", "ckpt": s4_pool_rem, "value_ckpts": vckpts, "sims": 32, "workers": 12, "procs": 4},
            ],
        }
        plan_file = out_dir / "plan.json"
        plan_file.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        wrk_file = out_dir / "worker.py"
        wrk_src = p4_mod.REMOTE_WORKER.replace('WORK / "p4_eval200"', 'WORK / "s4_p4_eval200"')
        wrk_file.write_text(wrk_src, encoding="utf-8")
        drv_file = out_dir / "driver.py"
        drv_src = p4_mod.REMOTE_DRIVER.replace('WORK / "p4_eval200"', 'WORK / "s4_p4_eval200"')
        drv_file.write_text(drv_src, encoding="utf-8")

        cd_mod.upload_retry(args.session, plan_file, "/content/r11_cd/s4_p4_eval200/plan.json")
        cd_mod.upload_retry(args.session, wrk_file, "/content/r11_cd/s4_p4_eval200/worker.py")
        cd_mod.upload_retry(args.session, drv_file, "/content/r11_cd/s4_p4_eval200/driver.py")

        launch = (
            "import os, subprocess, sys\n"
            "for f in ('/content/r11_cd/s4_p4_eval200/eval200.done', '/content/r11_cd/s4_p4_eval200/eval200.log'):\n"
            "    if os.path.exists(f): os.remove(f)\n"
            "lf = open('/content/r11_cd/s4_p4_eval200/eval200.log', 'w', encoding='utf-8')\n"
            "p = subprocess.Popen([sys.executable, '-u', '/content/r11_cd/s4_p4_eval200/driver.py'], stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)\n"
            "print(f'S4P4_PID={p.pid}', flush=True)\n"
        )
        cd_mod.exec_retry(args.session, launch)

    printed = 0
    local_log = out_dir / "eval200.log"
    local_done = out_dir / "eval200.done"
    while True:
        time.sleep(20)
        if cd_mod.try_dl(args.session, "/content/r11_cd/s4_p4_eval200/eval200.log", local_log):
            lines = local_log.read_text(encoding="utf-8", errors="replace").splitlines()
            for ln in lines[printed:]:
                print(ln, flush=True)
            printed = len(lines)
        if cd_mod.try_dl(args.session, "/content/r11_cd/s4_p4_eval200/eval200.done", local_done):
            break

    res_file = out_dir / "results_s4_fresh200_g4.jsonl"
    ok = cd_mod.try_dl(args.session, "/content/r11_cd/s4_p4_eval200/results_fresh200_g4.jsonl", res_file, timeout=180)
    assert ok and res_file.exists(), "Failed to download results_fresh200_g4.jsonl"
    rows = [json.loads(l) for l in res_file.read_text(encoding="utf-8").splitlines() if l.strip()]

    ref_pool16 = {}
    for jf in sorted((RUN_ROOT / "p4_local_pool16").glob("s3_pool16_s32_sh*.jsonl")):
        for l in jf.read_text(encoding="utf-8").splitlines():
            if l.strip():
                rr = json.loads(l)
                ref_pool16[rr["seed"]] = rr

    rep = write_report(rows, ref_pool16, out_dir / "REPORT_S4_FRESH200_G4.md")
    print("\n" + rep, flush=True)

    if args.stop_after:
        print(f"[S4-P4-HOST] Cleanly stopping Colab session '{args.session}'...", flush=True)
        subprocess.run(["colab", "stop", "--session", args.session], check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
