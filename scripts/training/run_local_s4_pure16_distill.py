"""0-CU Local RTX 4070 Finale — Step 1: Pure-Mainline Stage-4 DR #273 Pool Distillation (`student_s4_dr273_pure16.pt`).

Why this exists:
  - Stage 4's pure-RL `ema_v036200.pt` lifted `boss3_chain` (`32.8% -> 37.8%`) and Greedy (`38.5% -> 40.5%`),
    and partial `s4_pool16_vens` hit `58/115 (50.4%)`, but `s4_pool16` (`46.0%`) was degraded by mixing 3 short-trained
    weaker local `aux` teachers (holdout KL 0.0115 vs Stage 3's clean 0.0073).
  - Here we build a 100% PURE-MAINLINE wide-span Stage-4 DR #273 student (`v30,400 .. v36,200`, 16 cloud G4 EMAs,
    ZERO `aux` teachers!) locally at 0 CU on RTX 4070:
      Phase 1A (~5 min): Collect 4 native `train.py` `batch_dump.pkl` dumps (~524K real 50/50 privileged RUN+COMBAT frames)
        from `ema_v036200.pt` (`epochs=1`, `lr=1e-8/2e-8` so weights stay frozen at `ema_v036200`).
      Phase 1B (~20 min): Exact upstream `tools/pool_distill.py` (DR #273):
        Loss = ONLY `KL(teacher_avg || student) + 0.5 * MSE(v_student, v_origin)` tethered to `ema_v036200.pt`.
        `eff_mb=1024` (`mb=512 x grad_accum=2` for safe 12 GB RTX 4070 headroom), `steps=4000`, `lr=3e-5`, bf16.
      Phase 1C (~4 min): Immediate `Fresh-200` Greedy check (`VecEnv(18)`, exact unified author controls).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = Path(__file__).resolve().parent
R3 = ROOT / "vendor/sts2headless-v0.114.0/r3"
DLL = R3 / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
GAME = ROOT / "vendor/alphadefect-game-v0.114.0"
DOTNET = ROOT / ".tools/dotnet/dotnet.exe"
BASE_CFG = ROOT / "runs/fool-v114-r11-local-20261130/train_config.json"
FRESH200 = RUN_ROOT / "fresh_200_seeds.json"
S4_PQ = RUN_ROOT / "stage4_continue/synced/boss_pq.jsonl"

OUT_DIR = RUN_ROOT / "s4_pure_local_distill"
DUMP_RUN = OUT_DIR / "dump_run"
DUMPS_DIR = OUT_DIR / "dumps"
STUDENT_OUT = OUT_DIR / "student_s4_dr273_pure16.pt"

TEACHERS = [
    RUN_ROOT / "stage2_rl/synced/ema/ema_v030400.pt",
    RUN_ROOT / "stage2_rl/synced/ema/ema_v031400.pt",
    RUN_ROOT / "stage3_dr271/synced/ema/ema_v032000.pt",
    RUN_ROOT / "stage3_dr271/synced/ema/ema_v032400.pt",
    RUN_ROOT / "stage3_dr271/synced/ema/ema_v032800.pt",
    RUN_ROOT / "stage3_dr271/synced/ema/ema_v033200.pt",
    RUN_ROOT / "stage4_continue/synced/ema/ema_v033500.pt",
    RUN_ROOT / "stage4_continue/synced/ema/ema_v033800.pt",
    RUN_ROOT / "stage4_continue/synced/ema/ema_v034100.pt",
    RUN_ROOT / "stage4_continue/synced/ema/ema_v034400.pt",
    RUN_ROOT / "stage4_continue/synced/ema/ema_v034700.pt",
    RUN_ROOT / "stage4_continue/synced/ema/ema_v035000.pt",
    RUN_ROOT / "stage4_continue/synced/ema/ema_v035300.pt",
    RUN_ROOT / "stage4_continue/synced/ema/ema_v035600.pt",
    RUN_ROOT / "stage4_continue/synced/ema/ema_v035900.pt",
    RUN_ROOT / "stage4_continue/synced/ema/ema_v036200.pt",
]
ORIGIN = TEACHERS[-1]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def collect_native_dumps(target_n: int = 4) -> list[Path]:
    DUMPS_DIR.mkdir(parents=True, exist_ok=True)
    existing = sorted(DUMPS_DIR.glob("d*.pkl"))
    if len(existing) >= target_n:
        print(f"[PHASE-1A] Reusing {len(existing)} existing native dumps in {DUMPS_DIR}", flush=True)
        return existing[:target_n]

    if DUMP_RUN.exists():
        shutil.rmtree(DUMP_RUN)
    DUMP_RUN.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ORIGIN, DUMP_RUN / "latest.pt")
    if S4_PQ.exists():
        shutil.copy2(S4_PQ, DUMP_RUN / "boss_pq.jsonl")

    cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    cfg.update({
        "run_dir": str(DUMP_RUN).replace("\\", "/"),
        "actors": 2,
        "envs_per_actor": 42,
        "batch_steps": 131072,
        "minibatch": 1024,
        "grad_accum": 8,
        "epochs": 1,
        "infer_wait_ms": 6.0,
        "collate_workers": 4,
        "queue_steps": 0.75,
        "local_queue_items": 256,
        "max_policy_lag": 6,
        "max_steps_combat": 1000,
        "max_steps_fight": 1000,
        "learner_bf16": True,
        "learner_fast": True,
        "learner_compile": False,
        "lr": 1e-8,
        "muon_lr": 2e-8,
        "opt_warmup": 0,
        "max_grad_norm": 1.0,
        "target_kl": 0.03,
        "ent_coef": 0.01,
        "ent_coef_macro": 0.05,
        "ema_decay": 0.999,
        "run_fraction": 0.50,
        "act1_fraction": 0.03,
        "act2_fraction": 0.06,
        "act3_fraction": 0.08,
        "mix_fraction": 0.13,
        "boss_fraction": 0.70,
        "boss_act_probs": [0.12, 0.23, 0.65],
        "milestone_from": 31450,
        "milestone_ramp": 500,
        "save_every": 9999,
        "ema_snapshot_every": 9999,
        "eval_every": 0,
        "eval_every_s": 0.0,
        "eval_runs": 0,
        "eval_seeds": None,
        "stop_version": 36200 + target_n + 2,
        "total_steps": 10000000000,
        "seed": 2039,
    })
    cfg["model"]["hl_detach"] = False
    cfg_p = DUMP_RUN / "train_config.json"
    cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # Arm first DUMP before train.py starts
    (DUMP_RUN / "DUMP").write_text("", encoding="utf-8")

    stop_ev = threading.Event()
    collected: list[Path] = []

    def harvest_loop():
        src = DUMP_RUN / "batch_dump.pkl"
        flag = DUMP_RUN / "DUMP"
        while not stop_ev.is_set():
            if src.exists() and not flag.exists():
                # Wait briefly for pickle write to finish cleanly (file size stops changing)
                prev_sz = -1
                for _ in range(40):
                    sz = src.stat().st_size if src.exists() else -1
                    if sz > 10_000_000 and sz == prev_sz:
                        break
                    prev_sz = sz
                    time.sleep(0.5)
                dst = DUMPS_DIR / f"d{len(collected)}.pkl"
                try:
                    shutil.move(str(src), str(dst))
                    collected.append(dst)
                    print(f"[PHASE-1A] Harvested native dump {dst.name} ({dst.stat().st_size/1e6:.1f} MB) [{len(collected)}/{target_n}]", flush=True)
                    if len(collected) >= target_n:
                        (DUMP_RUN / "STOP_TRAIN").write_text("", encoding="utf-8")
                        return
                    flag.write_text("", encoding="utf-8")
                except OSError:
                    time.sleep(1.0)
            time.sleep(1.0)

    th = threading.Thread(target=harvest_loop, daemon=True)
    th.start()

    env = os.environ.copy()
    env.update({
        "PYTHONPATH": str(R3 / "python"),
        "DOTNET_EXE": str(DOTNET),
        "STS2_GAME_DIR": str(GAME),
        "STS2_ENGINE": "csharp",
        "DOTNET_PROCESSOR_COUNT": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUTF8": "1",
        "CUDA_VISIBLE_DEVICES": "0",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
    })
    print(f"[PHASE-1A] Collecting {target_n} native train.py batch_dump.pkl batches from {ORIGIN.name} on RTX 4070...", flush=True)
    t0 = time.monotonic()
    with (OUT_DIR / "dump_train.log").open("w", encoding="utf-8") as lf:
        p = subprocess.Popen(
            [sys.executable, "-u", "-B", "-X", "utf8", "-m", "sts2rl.train", "--config", str(cfg_p)],
            cwd=str(ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT,
        )
        while p.poll() is None:
            if len(collected) >= target_n:
                time.sleep(3.0)
                if p.poll() is None:
                    p.terminate()
                break
            time.sleep(2.0)
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    stop_ev.set()
    th.join(timeout=5)
    # Clean up temp dump_run directory to save disk space
    shutil.rmtree(DUMP_RUN, ignore_errors=True)
    dumps = sorted(DUMPS_DIR.glob("d*.pkl"))
    assert len(dumps) >= target_n, f"Expected {target_n} dumps, got {len(dumps)}"
    print(f"[PHASE-1A DONE] Collected {len(dumps)} native dumps in {time.monotonic()-t0:.0f}s", flush=True)
    return dumps[:target_n]


def run_dr273_pure_distill(dumps: list[Path], steps: int = 5000, mb: int = 1024, lr: float = 3e-5, w_v: float = 0.5) -> Path:
    if STUDENT_OUT.exists():
        print(f"[PHASE-1B] Reusing existing {STUDENT_OUT.name} (sha={sha256_file(STUDENT_OUT)[:16]})", flush=True)
        return STUDENT_OUT

    import queue
    sys.path.insert(0, str(R3 / "python"))
    import numpy as np
    import torch
    import torch.nn.functional as F
    from sts2env.protocol import DecisionKind
    from sts2rl.config import ModelConfig
    from sts2rl.features import Ragged, collate_ragged
    from sts2rl.model import PolicyValueNet, load_state, packed_meta, use_tf32

    use_tf32()
    torch.manual_seed(0)
    dev = torch.device("cuda")

    def build_net(path: Path, train: bool = False):
        blob = torch.load(str(path), map_location="cpu", weights_only=False)
        net = PolicyValueNet(ModelConfig(**blob["config"]["model"])).to(dev)
        load_state(net, blob["state"], blob.get("content_names"))
        net.fast = True
        net.train(train)
        if not train:
            for p in net.parameters():
                p.requires_grad_(False)
        return net, blob

    t_all = time.monotonic()
    train_dumps, hold_dump = dumps[:-1], dumps[-1]
    parts = [pickle.load(open(p, "rb")) for p in train_dumps]
    data = Ragged.concat(parts)
    multi = np.flatnonzero(np.diff(data.cand_off) > 1)
    data_m = data.select(multi)
    del parts, data
    hold = pickle.load(open(hold_dump, "rb"))
    hmulti = np.flatnonzero(np.diff(hold.cand_off) > 1)
    hidx = np.sort(np.random.default_rng(0).choice(hmulti, min(8192, len(hmulti)), replace=False))
    hold_m = hold.select(hidx)
    del hold
    print(f"[PHASE-1B] Frames: train_multi={len(data_m)}, holdout_eval={len(hold_m)} | 1-pass 16-teacher cache -> {steps} student steps (mb={mb}, lr={lr})", flush=True)

    sblob = torch.load(str(ORIGIN), map_location="cpu", weights_only=False)
    attend = bool(sblob["config"]["model"].get("macro_attend", False))

    def collate_cpu(r: Ragged, idx: np.ndarray):
        sel = r.select(idx)
        bt = collate_ragged(sel, attend=attend)
        pm = packed_meta(bt.core_idx, bt.core_mask)
        return bt, pm

    def to_gpu(bt, pm):
        d = bt.to(dev)
        d.update({k: (torch.from_numpy(v).to(dev) if isinstance(v, np.ndarray) else v) for k, v in pm.items()})
        return d

    def precompute_targets(rag: Ragged, label: str, teachers_list, origin_net, chunk_mb: int = 1024):
        n_tot = len(rag)
        off = rag.cand_off.astype(np.int64)
        lens = np.diff(off)
        probs_flat = np.empty(int(off[-1]), dtype=np.float32)
        v0_arr = np.empty(n_tot, dtype=np.float32)
        olog_top = np.empty(n_tot, dtype=np.int32)

        q: queue.Queue = queue.Queue(maxsize=4)
        def producer():
            for j in range(0, n_tot, chunk_mb):
                j1 = min(n_tot, j + chunk_mb)
                idx = np.arange(j, j1, dtype=np.int64)
                q.put((j, j1, collate_cpu(rag, idx)))
            q.put(None)

        th = threading.Thread(target=producer, daemon=True)
        th.start()
        t0 = time.monotonic()
        done_n = 0
        with torch.inference_mode():
            while True:
                item = q.get()
                if item is None:
                    break
                j, j1, (bt, pm) = item
                b = to_gpu(bt, pm)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    olog, v0 = origin_net(b)
                    ps = [F.softmax(t(b)[0].float(), -1) for t in teachers_list]
                p_avg = torch.stack(ps).mean(0).cpu().numpy()
                v0_arr[j:j1] = v0.float().cpu().numpy()
                olog_top[j:j1] = olog.float().argmax(-1).cpu().numpy()
                for r_i, g_i in enumerate(range(j, j1)):
                    c0, c1 = int(off[g_i]), int(off[g_i + 1])
                    probs_flat[c0:c1] = p_avg[r_i, : c1 - c0]
                done_n = j1
                if done_n == n_tot or (done_n // chunk_mb) % 50 == 0:
                    dt = time.monotonic() - t0
                    print(f"[CACHE-{label}] {done_n:6d}/{n_tot} ({100*done_n/n_tot:5.1f}%) {done_n/max(dt,1e-3):.0f} fr/s [{dt:.1f}s]", flush=True)
        th.join()
        return probs_flat, v0_arr, olog_top

    cache_path = OUT_DIR / "teacher16_cache_v36200.npz"
    if cache_path.exists():
        print(f"[PHASE-1B] Loading cached 16-teacher targets from {cache_path.name}...", flush=True)
        z = np.load(str(cache_path))
        tr_probs, tr_v0 = z["tr_probs"], z["tr_v0"]
        ho_probs, ho_v0, ho_otop = z["ho_probs"], z["ho_v0"], z["ho_otop"]
    else:
        origin, _ = build_net(ORIGIN, train=False)
        teachers = []
        for tp in TEACHERS:
            tnet, tb = build_net(tp, train=False)
            assert bool(tb["config"]["model"].get("macro_attend", False)) == attend
            teachers.append(tnet)
        print(f"[PHASE-1B] Precomputing 16-teacher + origin targets ONCE ({TEACHERS[0].name}..{TEACHERS[-1].name})...", flush=True)
        ho_probs, ho_v0, ho_otop = precompute_targets(hold_m, "HOLD", teachers, origin, chunk_mb=1024)
        tr_probs, tr_v0, _ = precompute_targets(data_m, "TRAIN", teachers, origin, chunk_mb=1024)
        np.savez(str(cache_path), tr_probs=tr_probs, tr_v0=tr_v0, ho_probs=ho_probs, ho_v0=ho_v0, ho_otop=ho_otop)
        print(f"[PHASE-1B] Cached 16-teacher targets ({cache_path.stat().st_size/1e6:.1f} MB) in {time.monotonic()-t_all:.1f}s — freeing 17 models from VRAM!", flush=True)
        del teachers, origin
        torch.cuda.empty_cache()

    def pack_targets(off: np.ndarray, probs_flat: np.ndarray, v0_arr: np.ndarray, idx: np.ndarray):
        lens = off[idx + 1] - off[idx]
        max_n = int(lens.max())
        tp = np.zeros((len(idx), max_n), dtype=np.float32)
        for r_i, g_i in enumerate(idx):
            c0, c1 = int(off[g_i]), int(off[g_i + 1])
            tp[r_i, : c1 - c0] = probs_flat[c0:c1]
        return tp, v0_arr[idx].astype(np.float32, copy=False)

    # Pre-build holdout GPU chunks once (only 8 chunks!)
    ho_off = hold_m.cand_off.astype(np.int64)
    hold_chunks = []
    for j in range(0, len(hold_m), mb):
        idx = np.arange(j, min(len(hold_m), j + mb), dtype=np.int64)
        bt, pm = collate_cpu(hold_m, idx)
        tp, v0 = pack_targets(ho_off, ho_probs, ho_v0, idx)
        hold_chunks.append((bt, pm, tp, v0, ho_otop[idx]))

    student, sblob = build_net(ORIGIN, train=True)

    @torch.no_grad()
    def evaluate(step: int) -> dict:
        student.eval()
        res = {"kl": [], "agree_t": [], "agree_o": [], "combat": [], "vmse": []}
        for bt, pm, tp_np, v0_np, otop_np in hold_chunks:
            b = to_gpu(bt, pm)
            tp = torch.from_numpy(tp_np).to(dev)
            v0 = torch.from_numpy(v0_np).to(dev)
            tl = torch.log(tp.clamp_min(1e-12))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                slog, sv = student(b)
            sl = F.log_softmax(slog.float(), -1)
            res["kl"].append((tp * (tl - sl)).nan_to_num(0.0, 0.0, 0.0).sum(-1).cpu())
            res["agree_t"].append((sl.argmax(-1) == tp.argmax(-1)).float().cpu())
            res["agree_o"].append((sl.argmax(-1).cpu() == torch.from_numpy(otop_np)).float())
            res["vmse"].append(((sv.float() - v0) ** 2).cpu())
            hd = b["decision"].cpu()
            res["combat"].append(((hd == int(DecisionKind.COMBAT)) | ~b["macro"].cpu()).cpu())
        kl, at, ao, vm, cm = (torch.cat(res[k]) for k in ("kl", "agree_t", "agree_o", "vmse", "combat"))
        out = {
            "step": step,
            "kl": round(float(kl.mean()), 5),
            "v_mse_origin": round(float(vm.mean()), 6),
            "agree_teacher": round(float(at.mean()), 4),
            "agree_teacher_combat": round(float(at[cm].mean()), 4),
            "agree_teacher_macro": round(float(at[~cm].mean()), 4) if (~cm).any() else None,
            "agree_origin": round(float(ao.mean()), 4),
        }
        student.train()
        print(f"[S4-PURE-EVAL] step={step:4d} {json.dumps(out)}", flush=True)
        return out

    hist = [evaluate(0)]
    opt = torch.optim.Adam(student.parameters(), lr=lr, eps=1e-5)
    tr_off = data_m.cand_off.astype(np.int64)
    n_tr = len(data_m)

    # 3-thread CPU batch prefetcher so RTX 4070 runs at 95-99% nonstop!
    batch_q: queue.Queue = queue.Queue(maxsize=8)
    idx_q: queue.Queue = queue.Queue()
    rng = np.random.default_rng(1)
    for st in range(1, steps + 1):
        idx_q.put((st, np.sort(rng.choice(n_tr, mb, replace=False))))
    for _ in range(3):
        idx_q.put(None)

    def batch_worker():
        while True:
            item = idx_q.get()
            if item is None:
                return
            st, idx = item
            bt, pm = collate_cpu(data_m, idx)
            tp, v0 = pack_targets(tr_off, tr_probs, tr_v0, idx)
            batch_q.put((st, bt, pm, tp, v0))

    workers = [threading.Thread(target=batch_worker, daemon=True) for _ in range(3)]
    for w in workers:
        w.start()

    t0 = time.monotonic()
    for step in range(1, steps + 1):
        _, bt, pm, tp_np, v0_np = batch_q.get()
        b = to_gpu(bt, pm)
        tp = torch.from_numpy(tp_np).to(dev)
        v0 = torch.from_numpy(v0_np).to(dev)
        tl = torch.log(tp.clamp_min(1e-12))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            slog, sv = student(b)
        sl = F.log_softmax(slog.float(), -1)
        kl = (tp * (tl - sl)).nan_to_num(0.0, 0.0, 0.0).sum(-1).mean()
        lv = ((sv.float() - v0) ** 2).mean()
        loss = kl + w_v * lv
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        if step % 250 == 0:
            dt = time.monotonic() - t0
            print(f"[S4-PURE-STEP] {step:4d}/{steps} kl={float(kl.detach()):.5f} v_mse={float(lv.detach()):.6f} ({step/max(dt,1e-3):.1f} st/s, {dt:.0f}s)", flush=True)
        if step % 500 == 0 or step == steps:
            hist.append(evaluate(step))

    for w in workers:
        w.join(timeout=5)

    out_blob = {k: v for k, v in sblob.items() if k not in ("opt", "ema", "ema_state", "muon", "fh_opt")}
    out_blob["state"] = {k: v.detach().cpu() for k, v in student.state_dict().items()}
    out_blob["weight_source"] = "dr273_s4_pure16_mainline_local"
    out_blob["pool_distill"] = {
        "decision": 273,
        "student_init": ORIGIN.name,
        "teachers": [p.name for p in TEACHERS],
        "dumps": [p.name for p in dumps],
        "steps": steps,
        "eff_mb": mb,
        "lr": lr,
        "w_v": w_v,
        "eval": hist,
    }
    torch.save(out_blob, str(STUDENT_OUT))
    sha = sha256_file(STUDENT_OUT)
    summary = {
        "status": "ok",
        "elapsed_s": round(time.monotonic() - t_all, 1),
        "path": str(STUDENT_OUT),
        "sha256": sha,
        "teachers": [p.name for p in TEACHERS],
        "hist": hist,
    }
    (OUT_DIR / "s4_pure16_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[PHASE-1B DONE] Saved {STUDENT_OUT.name} sha={sha[:16]} in {time.monotonic()-t_all:.0f}s total", flush=True)
    del student
    torch.cuda.empty_cache()
    return STUDENT_OUT


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if "--greedy-only" in sys.argv:
        import importlib.util
        spec = importlib.util.spec_from_file_location("s4_combo", str(RUN_ROOT / "run_local_s4_combo.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        seeds = json.loads(FRESH200.read_text(encoding="utf-8"))
        mod.run_greedy_batched(STUDENT_OUT, seeds, OUT_DIR / "s4_pool16_pure_fresh200_greedy.jsonl", n_env=18)
        return 0
    for p in TEACHERS:
        assert p.exists(), f"Missing teacher: {p}"
    dumps = collect_native_dumps(target_n=4)
    run_dr273_pure_distill(dumps, steps=5000, mb=1024, lr=3e-5, w_v=0.5)
    # Phase 1C: Clean subprocess so NVIDIA_TF32_OVERRIDE=0 is active before `import torch`!
    env = os.environ.copy()
    env["NVIDIA_TF32_OVERRIDE"] = "0"
    rc = subprocess.run([sys.executable, "-u", "-B", "-X", "utf8", str(Path(__file__).resolve()), "--greedy-only"], env=env).returncode
    assert rc == 0, f"Greedy probe failed rc={rc}"
    print("[STEP-1 COMPLETE] Ready for Step 2 (Fresh-200 32-sim) + Step 3 (Sealed CF-200 Blind Audit)!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
