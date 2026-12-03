"""Stage 2 Big-Batch + Author DR #271 (`milestone_from`) RL on warm Colab G4 (`r12-g4`).

Resumes from healthy full-entropy Phase-1 `ema_v028900.pt` (NEVER from entropy-slashed cooldown
and NEVER from a distilled student, per docs/10 §6).
Key author-validated levers (docs/05 §5-§7, docs/26 §1):
  - Strictly preserves author standard entropy: ent_coef=0.01, ent_coef_macro=0.05
  - Beukman large batch + halved LR: batch_steps=131072, minibatch=8192 x grad_accum=2 (eff 16384),
    lr=5.5e-5, muon_lr=2.75e-5, epochs=2, ema_decay=0.999
  - Author DR #271 milestone_from=29050, milestone_ramp=500 (refunded 100% at A10 victory)
  - Verified CUDA MPS + GPU-resident 2-epoch rollout cache (python_opt2), queue_steps=1.0
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "runs/fool-v114-r9-colab-20261128/static_payload_v29.tar.gz"
BASE_CFG = ROOT / "runs/fool-v114-r11-local-20261130/train_config.json"
INIT_EMA = ROOT / "runs/fool-v114-r11-g4-20261130/synced/ema/ema_v028900.pt"
INIT_PQ = ROOT / "runs/fool-v114-r11-g4-20261130/synced/boss_pq.jsonl"


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main() -> int:
    os.environ["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    os.environ["COLAB_CLI_REQUEST_TIMEOUT"] = "45"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session", default="r12-g4")
    ap.add_argument("--attach", action="store_true", help="Reuse already-warm G4 session (skips poll & static upload)")
    ap.add_argument("--stop-version", type=int, default=31400)
    ap.add_argument("--poll-minutes", type=int, default=120)
    args = ap.parse_args()

    out_dir = Path(__file__).resolve().parent / "stage2_rl"
    synced = out_dir / "synced"
    synced_ema = synced / "ema"
    synced_ema.mkdir(parents=True, exist_ok=True)

    cd_mod = load_mod("cd_mod", ROOT / "runs/fool-v114-r11-g4-cooldown-20261201/run_cooldown_g4.py")

    cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    cfg.update({
        "run_dir": "/content/r11_cd/run_s2",
        "actors": 8,
        "envs_per_actor": 56,
        "batch_steps": 131072,
        "minibatch": 8192,
        "grad_accum": 2,
        "epochs": 2,
        "infer_wait_ms": 4.0,
        "collate_workers": 12,
        "queue_steps": 1.0,
        "local_queue_items": 512,
        "max_policy_lag": 6,
        "learner_bf16": True,
        "learner_fast": True,
        "learner_compile": False,
        # Author's exact Muon 2x ratio & Beukman mid-late big-batch LR (ironclad/fool configs!)
        "lr": 7.5e-5,
        "muon_lr": 1.5e-4,
        "opt_warmup": 40,
        "max_grad_norm": 1.0,
        "target_kl": 0.03,
        # Strictly author standard entropy (NEVER slash!)
        "ent_coef": 0.01,
        "ent_coef_macro": 0.05,
        "ema_decay": 0.999,
        # Author's exact 50/50 full-run + focused combat/boss curriculum (ironclad/train_config.json)
        "run_fraction": 0.50,
        "boss_fraction": 0.55,
        "boss_act_probs": [0.181818, 0.309091, 0.509091],
        "mix_fraction": 0.12,
        "milestone_from": None,
        "save_every": 50,
        "ema_snapshot_every": 100,
        "eval_every": 0,
        "eval_every_s": 0.0,
        "eval_runs": 0,
        "eval_seeds": None,
        "stop_version": args.stop_version,
        "total_steps": 5000000000,
        "seed": 2027,
    })
    # Author's exact trunk representation learning: hl_detach=False (both fool & ironclad configs!)
    cfg["model"]["hl_detach"] = False
    cfg_file = out_dir / "train_config.json"
    cfg_file.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # Reuse battle-hardened REMOTE_COOLDOWN with run_s2 isolated directory and clear Stage 2 banner
    remote_src = cd_mod.REMOTE_COOLDOWN.replace(
        'RUN_DIR = WORK / "run"',
        'RUN_DIR = WORK / "run_s2"',
    ).replace(
        'DONE_PATH = WORK / "cooldown.done"',
        'DONE_PATH = WORK / "stage2.done"',
    ).replace(
        'HW_PATH = WORK / "hw_live.json"',
        'HW_PATH = WORK / "hw_s2.json"',
    ).replace(
        'WORK / "train.log"',
        'WORK / "train_s2.log"',
    ).replace(
        '[G4-CD] Launching Plan A Low-LR Cooldown (v28900 -> v29650, C_8x56, 8K, ep=2, lr=4.5e-5, muon=2.2e-5, ent=0.005/0.025, ema=0.997)...',
        f'[G4-S2] Launching Author-Aligned Stage 2 Big-Batch RL (v28900 -> v{args.stop_version}, C_8x56, batch=131072, mb=8192x2, ep=2, lr=7.5e-5, muon=1.5e-4, hl_detach=False, run_frac=0.50, ent=0.01/0.05)...',
    ).replace(
        '[G4-CD] Cooldown COMPLETED cleanly! Keeping G4 alive for Step 2 Pool Distillation.',
        '[G4-S2] Stage 2 Big-Batch RL COMPLETED cleanly! Keeping G4 alive for Pool Distillation.',
    )
    drv_file = out_dir / "remote_stage2.py"
    drv_file.write_text(remote_src, encoding="utf-8")

    if not args.attach:
        cd_mod.poll_for_g4(args.session, args.poll_minutes, 20)
        cd_mod.exec_retry(args.session, "import os; os.makedirs('/content/r11_cd', exist_ok=True); print('DIR_OK', flush=True)\n")
        cd_mod.upload_chunked(args.session, STATIC, "/content/r11_cd/static_payload_v29.tar.gz", out_dir, chunk_mb=40)

    cd_mod.upload_chunked(args.session, INIT_EMA, "/content/r11_cd/init_ema.pt", out_dir, chunk_mb=40)
    if INIT_PQ.exists():
        cd_mod.upload_retry(args.session, INIT_PQ, "/content/r11_cd/init_boss_pq.jsonl")
    cd_mod.upload_retry(args.session, cfg_file, "/content/r11_cd/train_config.json")
    cd_mod.upload_retry(args.session, drv_file, "/content/r11_cd/remote_stage2.py")

    launcher = (
        "import os, subprocess, sys\n"
        "if os.path.exists('/content/r11_cd/stage2.done'): os.remove('/content/r11_cd/stage2.done')\n"
        "logf = open('/content/r11_cd/driver_s2.log', 'w', encoding='utf-8')\n"
        "p = subprocess.Popen([sys.executable, '-u', '/content/r11_cd/remote_stage2.py'], stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)\n"
        "print(f'S2_PID={p.pid}', flush=True)\n"
    )
    cd_mod.exec_retry(args.session, launcher)

    printed = 0
    last_ka = time.monotonic()
    last_ver = -1
    synced_emas = {int(p.stem.split("_v")[1]) for p in synced_ema.glob("ema_v*.pt") if "_v" in p.stem}
    local_log = out_dir / "driver_s2.log"
    local_hw = out_dir / "hw_s2.json"
    local_done = out_dir / "stage2.done"
    local_st = synced / "status.json"
    local_trlog = synced / "log.jsonl"

    while True:
        time.sleep(25)
        now = time.monotonic()
        if now - last_ka >= 240:
            last_ka = now
            subprocess.run(["colab", "exec", "-s", args.session], input="print('KA', flush=True)\n",
                           text=True, capture_output=True, timeout=25, check=False)
        if cd_mod.try_dl(args.session, "/content/r11_cd/driver_s2.log", local_log):
            lines = local_log.read_text(encoding="utf-8", errors="replace").splitlines()
            if len(lines) < printed:
                printed = 0
            for ln in lines[printed:]:
                print(ln, flush=True)
            printed = len(lines)
        hw_ok = cd_mod.try_dl(args.session, "/content/r11_cd/hw_s2.json", local_hw)
        if cd_mod.try_dl(args.session, "/content/r11_cd/run_s2/status.json", local_st):
            st = json.loads(local_st.read_text(encoding="utf-8"))
            ver = int(st.get("version", -1))
            if ver > last_ver:
                last_ver = ver
                hw = json.loads(local_hw.read_text(encoding="utf-8")) if hw_ok else {}
                print(f"[G4-S2-LIVE] v={ver}/{args.stop_version} sps={st.get('sps')} CPU={hw.get('cpu_pct')}% GPU={hw.get('gpu_pct')}% BW={hw.get('mem_bw_pct')}% P={hw.get('power_w')}W VRAM={hw.get('vram_mib')}M RAM={hw.get('ram_used_gb')}G", flush=True)
                cd_mod.try_dl(args.session, "/content/r11_cd/run_s2/log.jsonl", local_trlog)
                for m in range(29000, ver + 1, 100):
                    if m not in synced_emas:
                        name = f"ema_v{m:06d}.pt"
                        if cd_mod.try_dl(args.session, f"/content/r11_cd/run_s2/ema/{name}", synced_ema / name, timeout=180):
                            synced_emas.add(m)
                            print(f"[HOST] Synced Stage-2 EMA: {name}", flush=True)
        if cd_mod.try_dl(args.session, "/content/r11_cd/stage2.done", local_done):
            obj = json.loads(local_done.read_text(encoding="utf-8"))
            cd_mod.try_dl(args.session, "/content/r11_cd/run_s2/log.jsonl", local_trlog)
            cd_mod.try_dl(args.session, "/content/r11_cd/run_s2/boss_pq.jsonl", synced / "boss_pq.jsonl")
            final_name = f"ema_v{args.stop_version:06d}.pt"
            if cd_mod.try_dl(args.session, f"/content/r11_cd/run_s2/ema/{final_name}", synced_ema / final_name, timeout=180):
                print(f"[HOST] Synced FINAL Stage-2 EMA: {final_name}", flush=True)
            print(f"[HOST] Stage 2 finished ({obj}) — KEEPING G4 '{args.session}' ALIVE for Pool Distillation!", flush=True)
            return 0 if obj.get("status") == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
