"""0-CU Local RTX 4070 Finale — Unified Author-Control Evaluator (`Fresh-200` & Sealed Blind `CF-200`).

Exact unified author controls (`docs/26` L48-65):
  `obs_format=29 / FP32 / TF32=OFF / strip_priv=True / loop_cut=True / stall_turns=20 / route_summary=True`
  - Greedy (`sims=0`): `VecEnv(18)` batched FP32 (~4 min / 200 seeds)
  - 32-sim (`rooms=Boss,Elite`): `10 shards x 4 procs` (~90 min / 200 seeds on i5-13600KF + RTX 4070, full per-seed auto-resume)

Modes:
  - `--suite fresh200`: Evaluates `s4_pool16_pure` & `s4_pool16_pure_vens` (32-sim) on `fresh_200_seeds.json`,
    paired directly against existing `Fresh-200` `r1` (`29.0%`), `s3_pool16` (`49.0%`), and `s3_pool16_vens` (`50.0%`).
  - `--suite cf200 --winner <s4|s3>`: Sealed blind confirmation on `cf_200_seeds.json` (200 unseen seeds):
      `r1_incumbent` (Greedy + 32-sim), best Greedy `soup` (`s3_soup`), plus winning single-net & value-ensemble 32-sim!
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

R1_CKPT = ROOT / "runs/fool-v114-distill-f29-20261129/student_v114_f29_multihead.pt"
S3_SOUP = RUN_ROOT / "p3_soup_distill/soup_s3_postramp.pt"
S3_POOL = RUN_ROOT / "p3_soup_distill/student_s3_dr273_pool16.pt"
S3_VHEADS = [
    RUN_ROOT / "stage3_dr271/synced/ema/ema_v032000.pt",
    RUN_ROOT / "stage3_dr271/synced/ema/ema_v032400.pt",
    RUN_ROOT / "stage3_dr271/synced/ema/ema_v032800.pt",
    RUN_ROOT / "stage3_dr271/synced/ema/ema_v033200.pt",
]
S4_SOUP = RUN_ROOT / "s4_p3_soup_distill/soup_s4_L1200.pt"
S4_PURE = RUN_ROOT / "s4_pure_local_distill/student_s4_dr273_pure16.pt"
S4_VHEADS = [
    RUN_ROOT / "stage4_continue/synced/ema/ema_v035000.pt",
    RUN_ROOT / "stage4_continue/synced/ema/ema_v035400.pt",
    RUN_ROOT / "stage4_continue/synced/ema/ema_v035800.pt",
    RUN_ROOT / "stage4_continue/synced/ema/ema_v036200.pt",
]

SEEDS_FRESH = RUN_ROOT / "fresh_200_seeds.json"
SEEDS_CF = RUN_ROOT / "cf_200_seeds.json"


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


def run_greedy_worker(arm: str, ckpt: Path, seeds_file: Path, out_jsonl: Path, n_env: int = 18) -> None:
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
    import numpy as np
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    os.chdir(str(R3))
    for p in (R3 / "python", R3 / "tools"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import sts2env.env as env_mod
    env_mod.DOTNET = DOTNET
    from sts2env.env import VecEnv
    from sts2rl.config import ModelConfig
    from sts2rl.features import Ragged, collate_ragged
    from sts2rl.model import PolicyValueNet, load_state

    seeds = json.loads(seeds_file.read_text(encoding="utf-8"))
    if out_jsonl.exists():
        existing = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len({r["seed"] for r in existing}) >= len(seeds):
            w = sum(1 for r in existing if r.get("win"))
            print(f"[SKIP-GREEDY] {arm}: already {w}/{len(seeds)} ({100*w/len(seeds):.1f}%)", flush=True)
            return

    with ckpt.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    blob = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    net = PolicyValueNet(ModelConfig(**blob["config"]["model"])).to("cuda").eval()
    load_state(net, blob["state"], blob.get("content_names"))
    assert not torch.backends.cuda.matmul.allow_tf32
    assert {p.dtype for p in net.parameters()} == {torch.float32}

    def make_req(seed: str) -> dict:
        return {"mode": "run", "character": "FOOL", "ascension": 10, "seed": seed,
                "obs_format": 29, "route_summary": True, "loop_cut": True, "stall_turns": 20}

    vec = VecEnv(n_env, DLL)
    init_seeds = seeds[:n_env]
    slot_seed = list(init_seeds)
    idx = len(init_seeds)
    obs = vec.reset([make_req(s) for s in init_seeds])
    alive = [True] * n_env
    rows, wins, t0 = [], 0, time.monotonic()

    try:
        with torch.no_grad(), out_jsonl.open("w", encoding="utf-8") as fh:
            while any(alive):
                live_i = [i for i in range(n_env) if alive[i]]
                multi_i = []
                acts = [None] * n_env
                for i in live_i:
                    if obs[i].num_actions <= 1:
                        acts[i] = 0
                    else:
                        multi_i.append(i)
                if multi_i:
                    rag = Ragged.from_obs([obs[i] for i in multi_i], np.ones(len(multi_i), dtype=np.int64))
                    rag.tok_priv[:] = 0
                    b = collate_ragged(rag, attend=False).to("cuda")
                    with torch.autocast(device_type="cuda", enabled=False):
                        logits = net(b)[0]
                    for k, i in enumerate(multi_i):
                        acts[i] = int(logits[k, :obs[i].num_actions].argmax().item())
                new_obs = vec.step(acts)
                reset_reqs = {}
                for i in live_i:
                    if new_obs[i] is not None:
                        obs[i] = new_obs[i]
                    if obs[i].done:
                        w = int(bool(obs[i].victory))
                        row = {
                            "model": arm, "sims": 0, "seed": slot_seed[i], "win": bool(w),
                            "floor": int(obs[i].floor), "act": int(obs[i].act),
                            "steps": int(obs[i].steps), "stuck": bool(obs[i].stuck),
                            "searches": 0, "changed": 0, "model_sha256": sha,
                        }
                        rows.append(row)
                        wins += w
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                        fh.flush()
                        if len(rows) % 40 == 0 or len(rows) == len(seeds):
                            print(f"[GREEDY-{arm}] {len(rows):3d}/{len(seeds)} cum={wins}/{len(rows)} ({100*wins/len(rows):.1f}%) [{time.monotonic()-t0:.1f}s]", flush=True)
                        if idx < len(seeds):
                            slot_seed[i] = seeds[idx]
                            reset_reqs[i] = make_req(seeds[idx])
                            idx += 1
                        else:
                            alive[i] = False
                if reset_reqs:
                    robs = vec.reset_some(reset_reqs)
                    for i, o in robs.items():
                        obs[i] = o
    finally:
        vec.close()


def run_s32_worker(arm: str, ckpt: Path, vckpts: str, seeds: list[str], procs: int, out_jsonl: Path, shard_idx: int) -> None:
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

    todo = [s for s in seeds if s not in done]
    if not todo:
        print(f"[{arm}-S{shard_idx}] SKIP (already done)", flush=True)
        return

    rk = json.dumps({"obs_format": 29, "loop_cut": True, "stall_turns": 20})
    tmp_s = out_jsonl.parent / f"_seeds_{arm}_sh{shard_idx}.json"
    tmp_s.write_text(json.dumps(todo), encoding="utf-8")
    argv = [
        "--seeds", str(tmp_s),
        "--runs", str(len(todo)),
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
    base_n = sum(1 for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()) if out_jsonl.exists() else 0
    t0 = time.monotonic()
    try:
        with out_jsonl.open("a", encoding="utf-8") as fh:
            for i, seed in enumerate(todo, 1):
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
                tot = base_n + i
                if i % 5 == 0 or i == len(todo):
                    print(f"[{arm}-S{shard_idx}] {tot:2d}/{len(seeds)} cum={wins}/{tot} ({100*wins/tot:.1f}%) [{time.monotonic()-t0:.0f}s]", flush=True)
    finally:
        runner.close()


def run_arm_sharded(arm: str, ckpt: Path, vckpts: str, seeds_file: Path, out_dir: Path, shards: int = 10, procs: int = 4) -> list[dict]:
    seeds = json.loads(seeds_file.read_text(encoding="utf-8"))
    by_seed = {}
    for jf in sorted(out_dir.glob(f"{arm}_s32_sh*.jsonl")):
        for ln in jf.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                by_seed[r["seed"]] = r
    if len(by_seed) >= len(seeds):
        w = sum(1 for r in by_seed.values() if r.get("win"))
        print(f"[SKIP-S32] {arm}: already {w}/{len(seeds)} ({100*w/len(seeds):.1f}%)", flush=True)
        return [by_seed[s] for s in seeds]

    print(f"\n[START-S32] {arm} ({len(by_seed)}/{len(seeds)} done) | {shards} shards x {procs} procs | ckpt={ckpt.name}", flush=True)
    t0 = time.monotonic()
    env = os.environ.copy()
    env["NVIDIA_TF32_OVERRIDE"] = "0"
    ps = []
    for sh in range(shards):
        sh_seeds = seeds[sh::shards]
        jf = out_dir / f"{arm}_s32_sh{sh}.jsonl"
        sf = out_dir / f"_in_{arm}_sh{sh}.json"
        sf.write_text(json.dumps(sh_seeds), encoding="utf-8")
        cmd = [
            sys.executable, "-u", "-B", "-X", "utf8", str(Path(__file__).resolve()),
            "--worker-s32", "--arm", arm, "--ckpt", str(ckpt), "--vckpts", vckpts,
            "--seeds-file", str(sf), "--procs", str(procs), "--out-jsonl", str(jf), "--shard-idx", str(sh),
        ]
        ps.append(subprocess.Popen(cmd, env=env))
    for p in ps:
        rc = p.wait()
        assert rc == 0, f"Shard failed rc={rc} for {arm}"

    by_seed = {}
    for jf in sorted(out_dir.glob(f"{arm}_s32_sh*.jsonl")):
        for ln in jf.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                by_seed[r["seed"]] = r
    assert len(by_seed) == len(seeds), f"Expected {len(seeds)} rows for {arm}, got {len(by_seed)}"
    merged = [by_seed[s] for s in seeds]
    (out_dir / f"results_{arm}_s32.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in merged) + "\n", encoding="utf-8")
    w = sum(1 for r in merged if r.get("win"))
    lo, hi = wilson_ci(w, len(merged))
    print(f"[DONE-S32] {arm}: {w}/{len(merged)} ({100*w/len(merged):.1f}%, CI {lo:.1f}-{hi:.1f}%) in {(time.monotonic()-t0)/60:.1f} min", flush=True)
    return merged


def run_arm_greedy(arm: str, ckpt: Path, seeds_file: Path, out_dir: Path) -> list[dict]:
    jf = out_dir / f"results_{arm}_s0.jsonl"
    env = os.environ.copy()
    env["NVIDIA_TF32_OVERRIDE"] = "0"
    rc = subprocess.run([
        sys.executable, "-u", "-B", "-X", "utf8", str(Path(__file__).resolve()),
        "--worker-greedy", "--arm", arm, "--ckpt", str(ckpt),
        "--seeds-file", str(seeds_file), "--out-jsonl", str(jf),
    ], env=env).returncode
    assert rc == 0, f"Greedy failed rc={rc} for {arm}"
    return [json.loads(l) for l in jf.read_text(encoding="utf-8").splitlines() if l.strip()]


def format_table(title: str, arm_rows: list[tuple[str, int, list[dict]]], ref_map: dict[str, dict], ref_name: str, out_md: Path) -> str:
    lines = [
        f"# {title}",
        "",
        "Controls: `obs_format=29 / FP32 / TF32=OFF / strip_priv=True / loop_cut=True / stall_turns=20 / route_summary=True` · Local RTX 4070 (0 CU)",
        "",
        f"| Model | Mode | Wins | Rate (95% Wilson CI) | vs `{ref_name}` (32-sim paired) | Mean Fl | Stuck | Act 1/2/3 Deaths | Srch / Chg |",
        "|---|---|---|---:|---|---:|---:|---|---|",
    ]
    for arm, sims, rs in arm_rows:
        n = len(rs)
        w = sum(1 for r in rs if r.get("win"))
        lo, hi = wilson_ci(w, n)
        fl = statistics.mean(int(r.get("floor", 0)) for r in rs)
        stk = sum(1 for r in rs if r.get("stuck"))
        d1 = sum(1 for r in rs if not r.get("win") and int(r.get("act", 0)) == 0)
        d2 = sum(1 for r in rs if not r.get("win") and int(r.get("act", 0)) == 1)
        d3 = sum(1 for r in rs if not r.get("win") and int(r.get("act", 0)) >= 2)
        srch = f"{statistics.mean(float(r.get('searches', 0)) for r in rs):.1f} / {statistics.mean(float(r.get('changed', 0)) for r in rs):.1f}" if sims == 32 else "—"
        if sims == 32 and ref_map and arm != ref_name:
            g = sum(1 for r in rs if r.get("win") and not ref_map.get(r["seed"], {}).get("win"))
            l = sum(1 for r in rs if not r.get("win") and ref_map.get(r["seed"], {}).get("win"))
            p = mcnemar_exact(g, l)
            vs = f"{100*(g-l)/n:+.1f} pp (`+{g}/-{l}`, p={p:.4f})"
        else:
            vs = "baseline" if (sims == 32 and arm == ref_name) else "—"
        lbl = "Greedy" if sims == 0 else "32-sim"
        lines.append(f"| `{arm}` | {lbl} | **{w}/{n}** | **{100*w/n:.1f}%** (`{lo:.1f}–{hi:.1f}%`) | {vs} | {fl:.2f} | {stk} | `{d1}/{d2}/{d3}` | {srch} |")
    txt = "\n".join(lines) + "\n"
    out_md.write_text(txt, encoding="utf-8")
    return txt


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", choices=["fresh200", "cf200"], default="fresh200")
    ap.add_argument("--winner", choices=["s4", "s3"], default="s4")
    ap.add_argument("--shards", type=int, default=10)
    ap.add_argument("--procs", type=int, default=4)
    # Worker sub-flags
    ap.add_argument("--worker-s32", action="store_true")
    ap.add_argument("--worker-greedy", action="store_true")
    ap.add_argument("--arm", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--vckpts", default="")
    ap.add_argument("--seeds-file", default="")
    ap.add_argument("--out-jsonl", default="")
    ap.add_argument("--shard-idx", type=int, default=0)
    args = ap.parse_args()

    if args.worker_greedy:
        run_greedy_worker(args.arm, Path(args.ckpt), Path(args.seeds_file), Path(args.out_jsonl), n_env=18)
        return 0
    if args.worker_s32:
        run_s32_worker(args.arm, Path(args.ckpt), args.vckpts, json.loads(Path(args.seeds_file).read_text(encoding="utf-8")), args.procs, Path(args.out_jsonl), args.shard_idx)
        return 0

    if args.suite == "fresh200":
        out_dir = RUN_ROOT / "finale_fresh200_local"
        out_dir.mkdir(parents=True, exist_ok=True)
        v4 = ",".join(str(p) for p in S4_VHEADS)
        r_g = run_arm_greedy("s4_pool16_pure", S4_PURE, SEEDS_FRESH, out_dir)
        r_p = run_arm_sharded("s4_pool16_pure", S4_PURE, "", SEEDS_FRESH, out_dir, args.shards, args.procs)
        r_v = run_arm_sharded("s4_pool16_pure_vens", S4_PURE, v4, SEEDS_FRESH, out_dir, args.shards, args.procs)

        ref_s3v_path = RUN_ROOT / "p4_local_pool16/results_s3_pool16_vens_s32.jsonl"
        ref_s3p_path = RUN_ROOT / "p4_local_pool16/results_s3_pool16_s32.jsonl"
        ref_s3v = [json.loads(l) for l in ref_s3v_path.read_text(encoding="utf-8").splitlines() if l.strip()] if ref_s3v_path.exists() else []
        ref_s3p = [json.loads(l) for l in ref_s3p_path.read_text(encoding="utf-8").splitlines() if l.strip()] if ref_s3p_path.exists() else []
        ref_map = {r["seed"]: r for r in ref_s3v}
        rows_all = [("s4_pool16_pure", 0, r_g)]
        if ref_s3p:
            rows_all.append(("s3_pool16", 32, ref_s3p))
        if ref_s3v:
            rows_all.append(("s3_pool16_vens", 32, ref_s3v))
        rows_all.extend([("s4_pool16_pure", 32, r_p), ("s4_pool16_pure_vens", 32, r_v)])
        rep = format_table("Finale Step 2: Fresh-200 Paired Head-to-Head (Pure-Mainline Stage 4 vs Stage 3)", rows_all, ref_map, "s3_pool16_vens", out_dir / "REPORT_FINALE_FRESH200.md")
        print("\n" + rep, flush=True)
        return 0

    # Sealed Blind CF-200 suite
    out_dir = RUN_ROOT / "finale_cf200_blind_local"
    out_dir.mkdir(parents=True, exist_ok=True)
    w_pool = S4_PURE if args.winner == "s4" else S3_POOL
    w_vheads = ",".join(str(p) for p in (S4_VHEADS if args.winner == "s4" else S3_VHEADS))
    w_name = "s4_pool16_pure" if args.winner == "s4" else "s3_pool16"
    vens_shards = min(args.shards, 4)

    r_r1_g = run_arm_greedy("r1_incumbent", R1_CKPT, SEEDS_CF, out_dir)
    r_soup_g = run_arm_greedy("s3_soup", S3_SOUP, SEEDS_CF, out_dir)
    r_s4p_g = run_arm_greedy("s4_pool16_pure", S4_PURE, SEEDS_CF, out_dir)
    r_r1_32 = run_arm_sharded("r1_incumbent", R1_CKPT, "", SEEDS_CF, out_dir, args.shards, args.procs)
    r_w_32 = run_arm_sharded(w_name, w_pool, "", SEEDS_CF, out_dir, args.shards, args.procs)
    r_wv_32 = run_arm_sharded(f"{w_name}_vens", w_pool, w_vheads, SEEDS_CF, out_dir, vens_shards, args.procs)

    ref_map = {r["seed"]: r for r in r_r1_32}
    rows_all = [
        ("r1_incumbent", 0, r_r1_g),
        ("s3_soup", 0, r_soup_g),
        ("s4_pool16_pure", 0, r_s4p_g),
        ("r1_incumbent", 32, r_r1_32),
        (w_name, 32, r_w_32),
        (f"{w_name}_vens", 32, r_wv_32),
    ]
    rep = format_table("Finale Step 3: Sealed Blind Confirmation (`cf_200_seeds.json`, Zero Prior Exposure)", rows_all, ref_map, "r1_incumbent", out_dir / "REPORT_FINALE_CF200_BLIND.md")
    print("\n" + rep, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
