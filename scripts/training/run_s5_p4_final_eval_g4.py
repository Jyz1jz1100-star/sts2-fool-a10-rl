"""Stage 5 Final Confirmation & Sealed Blind Audit (`fresh_200_seeds.json` + `cf_200_seeds.json`, Same Blackwell G4).

Evaluates all Stage-5 finish contenders under strict unified author controls:
  `obs_format=29 / FP32 / TF32=OFF / strip_priv=True / loop_cut=True / stall_turns=20 / route_summary=True`

Modes:
  - `--mode fresh200`: Evaluates `s5_ema` (`ema_v038200.pt`), `s5_soup` (`soup_s5_L1500.pt`),
    `s5_pool16_pure` (`student_s5_dr273_pure16.pt`) in Greedy + 32-sim, plus `s5_pool16_pure_vens` (32-sim
    with 4 Stage-5 EMA value heads `37000/37400/37800/38200`) on `fresh_200_seeds.json`.
  - `--mode cf200`: Evaluates `r1_incumbent`, `s3_pool16`, `s3_pool16_vens`, `s5_soup` (Greedy),
    `s5_pool16_pure` (32-sim), and `s5_pool16_pure_vens` (32-sim) ONCE on the brand-new sealed blind pool
    `cf_200_seeds.json` (200 unseen seeds strictly disjoint from `fresh_200_seeds.json`).
  - `--stop-after`: Cleanly stops `r12-s5` via `colab stop --session <name>` on completion.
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
S3_POOL_CKPT = RUN_ROOT / "p3_soup_distill/student_s3_dr273_pool16.pt"
S3_V_CKPTS = [
    RUN_ROOT / "stage3_dr271/synced/ema/ema_v032000.pt",
    RUN_ROOT / "stage3_dr271/synced/ema/ema_v032400.pt",
    RUN_ROOT / "stage3_dr271/synced/ema/ema_v032800.pt",
    RUN_ROOT / "stage3_dr271/synced/ema/ema_v033200.pt",
]
SEEDS_FRESH = RUN_ROOT / "fresh_200_seeds.json"
SEEDS_CF = RUN_ROOT / "cf_200_seeds.json"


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


def write_report(rows: list[dict], mode: str, ref_rows: dict[str, dict], ref_label: str, out_md: Path) -> str:
    by_arm: dict[tuple[str, int], list[dict]] = {}
    for r in rows:
        by_arm.setdefault((r["model"], int(r["sims"])), []).append(r)

    title = "Stage 5 Final Confirmation (`fresh_200_seeds.json`)" if mode == "fresh200" else "Sealed Blind Confirmation (`cf_200_seeds.json`, Zero Prior Exposure)"
    lines = [
        f"# {title} — Same Blackwell G4",
        "",
        "Controls: `obs_format=29 / FP32 / TF32=OFF / strip_priv=True / loop_cut=True / stall_turns=20 / route_summary=True`",
        "",
        f"| Model | Mode | Wins | Rate (95% Wilson CI) | vs `{ref_label}` (32-sim paired) | Mean Fl | Stuck | Act 1/2/3 Deaths | Srch / Chg |",
        "|---|---|---|---:|---|---:|---:|---|---|",
    ]
    if mode == "fresh200":
        order = [
            ("s5_ema", 0), ("s5_soup", 0), ("s5_pool16_pure", 0),
            ("s5_ema", 32), ("s5_soup", 32), ("s5_pool16_pure", 32), ("s5_pool16_pure_vens", 32),
        ]
    else:
        order = [
            ("r1_incumbent", 0), ("s5_soup", 0),
            ("r1_incumbent", 32), ("s3_pool16", 32), ("s3_pool16_vens", 32),
            ("s5_pool16_pure", 32), ("s5_pool16_pure_vens", 32),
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
        if s == 32 and ref_rows and m != ref_label:
            g = sum(1 for r in rs if r["win"] and not ref_rows.get(r["seed"], {}).get("win"))
            l = sum(1 for r in rs if not r["win"] and ref_rows.get(r["seed"], {}).get("win"))
            p = mcnemar_exact(g, l)
            vs_str = f"{100*(g-l)/n:+.1f} pp (`+{g}/-{l}`, p={p:.4f})"
        else:
            vs_str = "baseline" if (s == 32 and m == ref_label) else "—"
        lbl = "Greedy" if s == 0 else "32-sim"
        lines.append(f"| `{m}` | {lbl} | **{w}/{n}** | **{100*w/n:.1f}%** (`{100*lo:.1f}–{100*hi:.1f}%`) | {vs_str} | {fl:.2f} | {stk} | `{d1}/{d2}/{d3}` | {srch} |")
    txt = "\n".join(lines) + "\n"
    out_md.write_text(txt, encoding="utf-8")
    return txt


def main() -> int:
    os.environ["COLAB_CLI_REQUEST_TIMEOUT"] = "60"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session", default="r12-s5")
    ap.add_argument("--mode", choices=["fresh200", "cf200"], default="fresh200")
    ap.add_argument("--s5-ver", type=int, default=38200)
    ap.add_argument("--stop-after", action="store_true")
    ap.add_argument("--watch-only", action="store_true")
    args = ap.parse_args()

    rem_sub = "s5_p4_eval200" if args.mode == "fresh200" else "s5_cf200_blind"
    out_dir = RUN_ROOT / rem_sub
    out_dir.mkdir(parents=True, exist_ok=True)
    cd_mod = load_mod("cd_mod", ROOT / "runs/fool-v114-r11-g4-cooldown-20261201/run_cooldown_g4.py")
    p4_mod = load_mod("p4_mod", RUN_ROOT / "run_p4_eval200_g4.py")
    seeds_path = SEEDS_FRESH if args.mode == "fresh200" else SEEDS_CF
    seeds = json.loads(seeds_path.read_text(encoding="utf-8"))
    assert len(seeds) == 200

    if not args.watch_only:
        cd_mod.exec_retry(args.session, f"import os; os.makedirs('/content/r11_cd/{rem_sub}/results', exist_ok=True); os.makedirs('/content/r11_cd/{rem_sub}/ckpts', exist_ok=True); print('S5P4_DIR_OK', flush=True)\n")

        s5_ema_rem = f"/content/r11_cd/run_s5/ema/ema_v{args.s5_ver:06d}.pt"
        s5_soup_rem = "/content/r11_cd/s5_p3_out/soup_s5_L1500.pt"
        s5_pool_rem = "/content/r11_cd/s5_p3_out/student_s5_dr273_pure16.pt"
        s5_vckpts = ",".join([
            f"/content/r11_cd/run_s5/ema/ema_v{args.s5_ver - 1200:06d}.pt",
            f"/content/r11_cd/run_s5/ema/ema_v{args.s5_ver - 800:06d}.pt",
            f"/content/r11_cd/run_s5/ema/ema_v{args.s5_ver - 400:06d}.pt",
            s5_ema_rem,
        ])

        if args.mode == "fresh200":
            arms = [
                {"model": "s5_ema", "ckpt": s5_ema_rem, "sims": 0, "workers": 16, "procs": 1},
                {"model": "s5_soup", "ckpt": s5_soup_rem, "sims": 0, "workers": 16, "procs": 1},
                {"model": "s5_pool16_pure", "ckpt": s5_pool_rem, "sims": 0, "workers": 16, "procs": 1},
                {"model": "s5_ema", "ckpt": s5_ema_rem, "sims": 32, "workers": 12, "procs": 4},
                {"model": "s5_soup", "ckpt": s5_soup_rem, "sims": 32, "workers": 12, "procs": 4},
                {"model": "s5_pool16_pure", "ckpt": s5_pool_rem, "sims": 32, "workers": 12, "procs": 4},
                {"model": "s5_pool16_pure_vens", "ckpt": s5_pool_rem, "value_ckpts": s5_vckpts, "sims": 32, "workers": 12, "procs": 4},
            ]
        else:
            r1_rem = f"/content/r11_cd/{rem_sub}/ckpts/r1_incumbent.pt"
            s3_pool_rem = f"/content/r11_cd/{rem_sub}/ckpts/student_s3_dr273_pool16.pt"
            cd_mod.upload_chunked(args.session, R1_CKPT, r1_rem, out_dir, chunk_mb=40)
            cd_mod.upload_chunked(args.session, S3_POOL_CKPT, s3_pool_rem, out_dir, chunk_mb=40)
            s3_v_rems = []
            for vp in S3_V_CKPTS:
                rp = f"/content/r11_cd/{rem_sub}/ckpts/{vp.name}"
                cd_mod.upload_chunked(args.session, vp, rp, out_dir, chunk_mb=40)
                s3_v_rems.append(rp)
            arms = [
                {"model": "r1_incumbent", "ckpt": r1_rem, "sims": 0, "workers": 16, "procs": 1},
                {"model": "s5_soup", "ckpt": s5_soup_rem, "sims": 0, "workers": 16, "procs": 1},
                {"model": "r1_incumbent", "ckpt": r1_rem, "sims": 32, "workers": 12, "procs": 4},
                {"model": "s3_pool16", "ckpt": s3_pool_rem, "sims": 32, "workers": 12, "procs": 4},
                {"model": "s3_pool16_vens", "ckpt": s3_pool_rem, "value_ckpts": ",".join(s3_v_rems), "sims": 32, "workers": 12, "procs": 4},
                {"model": "s5_pool16_pure", "ckpt": s5_pool_rem, "sims": 32, "workers": 12, "procs": 4},
                {"model": "s5_pool16_pure_vens", "ckpt": s5_pool_rem, "value_ckpts": s5_vckpts, "sims": 32, "workers": 12, "procs": 4},
            ]

        plan = {"seeds": seeds, "arms": arms}
        plan_file = out_dir / "plan.json"
        plan_file.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        wrk_file = out_dir / "worker.py"
        wrk_file.write_text(p4_mod.REMOTE_WORKER.replace('WORK / "p4_eval200"', f'WORK / "{rem_sub}"'), encoding="utf-8")
        drv_file = out_dir / "driver.py"
        drv_file.write_text(p4_mod.REMOTE_DRIVER.replace('WORK / "p4_eval200"', f'WORK / "{rem_sub}"'), encoding="utf-8")

        cd_mod.upload_retry(args.session, plan_file, f"/content/r11_cd/{rem_sub}/plan.json")
        cd_mod.upload_retry(args.session, wrk_file, f"/content/r11_cd/{rem_sub}/worker.py")
        cd_mod.upload_retry(args.session, drv_file, f"/content/r11_cd/{rem_sub}/driver.py")

        launch = (
            "import os, subprocess, sys\n"
            f"for f in ('/content/r11_cd/{rem_sub}/eval200.done', '/content/r11_cd/{rem_sub}/eval200.log'):\n"
            "    if os.path.exists(f): os.remove(f)\n"
            f"lf = open('/content/r11_cd/{rem_sub}/eval200.log', 'w', encoding='utf-8')\n"
            f"p = subprocess.Popen([sys.executable, '-u', '/content/r11_cd/{rem_sub}/driver.py'], stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)\n"
            "print(f'S5P4_PID={p.pid}', flush=True)\n"
        )
        cd_mod.exec_retry(args.session, launch)

    printed = 0
    local_log = out_dir / "eval200.log"
    local_done = out_dir / "eval200.done"
    while True:
        time.sleep(20)
        if cd_mod.try_dl(args.session, f"/content/r11_cd/{rem_sub}/eval200.log", local_log):
            lines = local_log.read_text(encoding="utf-8", errors="replace").splitlines()
            for ln in lines[printed:]:
                print(ln, flush=True)
            printed = len(lines)
        if cd_mod.try_dl(args.session, f"/content/r11_cd/{rem_sub}/eval200.done", local_done):
            break

    res_file = out_dir / f"results_s5_{args.mode}_g4.jsonl"
    ok = cd_mod.try_dl(args.session, f"/content/r11_cd/{rem_sub}/results_fresh200_g4.jsonl", res_file, timeout=180)
    assert ok and res_file.exists(), "Failed downloading final results jsonl"
    rows = [json.loads(l) for l in res_file.read_text(encoding="utf-8").splitlines() if l.strip()]

    if args.mode == "fresh200":
        ref_path = RUN_ROOT / "p4_local_pool16/results_s3_pool16_vens_s32.jsonl"
        ref_rows = {json.loads(l)["seed"]: json.loads(l) for l in ref_path.read_text(encoding="utf-8").splitlines() if l.strip()} if ref_path.exists() else {}
        ref_label = "s3_pool16_vens"
    else:
        ref_rows = {r["seed"]: r for r in rows if r["model"] == "r1_incumbent" and int(r["sims"]) == 32}
        ref_label = "r1_incumbent"

    rep = write_report(rows, args.mode, ref_rows, ref_label, out_dir / f"REPORT_S5_{args.mode.upper()}_G4.md")
    print("\n" + rep, flush=True)

    if args.stop_after:
        print(f"[S5-P4-HOST] Stopping Colab session '{args.session}' cleanly...", flush=True)
        subprocess.run(["colab", "stop", "--session", args.session], check=False, timeout=60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
