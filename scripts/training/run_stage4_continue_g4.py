"""Stage 4 Pure-Victory Continuation RL on fresh G4 (`v33200 -> v36200`, +3,000 updates = +393.2M steps).

Continues directly from Stage-3's `ema_v033200.pt` (proven 38.5% Greedy / 45.0% 32-sim on Fresh-200;
NEVER resumes PPO from distilled student per author DR #275/#278!).
Keeps the exact winning CARBON-audited author recipe that jumped Fool v0.114.0 by +16 to +22.5 pp:
  - `batch_steps=131072, minibatch=8192 x grad_accum=2 (eff_mb=16,384 = 16 steps/ver)`, `epochs=2`
  - `lr=3.75e-5, muon_lr=7.5e-5` (strict 2x Muon ratio), `opt_warmup=40`, `max_grad_norm=1.0`, `target_kl=0.03`
  - Strict author standard entropy: `ent_coef=0.01, ent_coef_macro=0.05`
  - Author Silent/Necro Act-3 Boss curriculum: `run_fraction=0.50, act1=0.03, act2=0.06, act3=0.08, mix=0.13, boss=0.70`,
    `boss_act_probs=[0.12, 0.23, 0.65]`
  - Ironclad/Necro fight caps: `max_steps_combat=1000, max_steps_fight=1000`
  - `model.hl_detach=False, hl_scalar_full=True`
  - `milestone_from=31450, milestone_ramp=500` -> `ms_scale=0.0` (100% pure A10 Victory from update 1!)
  - Auto-syncs every 100-update EMA locally + auto-arms 4 native `train.py` `DUMP` batches in final 90 updates
    for exact upstream DR #273 pool distillation + `avg_members.py` Weight Soup!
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
RUN_ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "runs/fool-v114-r9-colab-20261128/static_payload_v29.tar.gz"
BASE_CFG = ROOT / "runs/fool-v114-r11-local-20261130/train_config.json"
S3_EMA_FINAL = RUN_ROOT / "stage3_dr271/synced/ema/ema_v033200.pt"
S3_PQ = RUN_ROOT / "stage3_dr271/synced/boss_pq.jsonl"
FALLBACK_PQ = ROOT / "runs/fool-v114-r11-g4-20261130/synced/boss_pq.jsonl"


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main() -> int:
    os.environ["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    os.environ["COLAB_CLI_REQUEST_TIMEOUT"] = "60"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session", default="r12-s4")
    ap.add_argument("--attach", action="store_true")
    ap.add_argument("--init-ema", default=str(S3_EMA_FINAL))
    ap.add_argument("--updates", type=int, default=3000, help="Number of 131K updates (default 3000 -> ~13.8h on G4)")
    ap.add_argument("--poll-minutes", type=int, default=180)
    args = ap.parse_args()

    init_ema = Path(args.init_ema)
    assert init_ema.exists(), f"Missing init EMA: {init_ema}"
    start_ver = int(init_ema.stem.split("_v")[1])
    stop_ver = start_ver + args.updates
    print(f"[STAGE4] Init={init_ema.name} (v{start_ver}) -> v{stop_ver} (+{args.updates} x 131K = +{args.updates*131072/1e6:.1f}M steps) | Pure-Victory ms_scale=0.0", flush=True)

    out_dir = RUN_ROOT / "stage4_continue"
    synced = out_dir / "synced"
    synced_ema = synced / "ema"
    synced_ema.mkdir(parents=True, exist_ok=True)

    cd_mod = load_mod("cd_mod", ROOT / "runs/fool-v114-r11-g4-cooldown-20261201/run_cooldown_g4.py")

    cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    cfg.update({
        "run_dir": "/content/r11_cd/run_s4",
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
        "max_steps_combat": 1000,
        "max_steps_fight": 1000,
        "learner_bf16": True,
        "learner_fast": True,
        "learner_compile": False,
        "lr": 3.75e-5,
        "muon_lr": 7.5e-5,
        "opt_warmup": 40,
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
        "save_every": 50,
        "ema_snapshot_every": 100,
        "eval_every": 0,
        "eval_every_s": 0.0,
        "eval_runs": 0,
        "eval_seeds": None,
        "stop_version": stop_ver,
        "total_steps": 10000000000,
        "seed": 2031,
    })
    cfg["model"]["hl_detach"] = False
    cfg_file = out_dir / "train_config.json"
    cfg_file.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    remote_src = cd_mod.REMOTE_COOLDOWN.replace(
        'RUN_DIR = WORK / "run"',
        'RUN_DIR = WORK / "run_s4"',
    ).replace(
        'DONE_PATH = WORK / "cooldown.done"',
        'DONE_PATH = WORK / "stage4.done"',
    ).replace(
        'HW_PATH = WORK / "hw_live.json"',
        'HW_PATH = WORK / "hw_s4.json"',
    ).replace(
        'WORK / "train.log"',
        'WORK / "train_s4.log"',
    ).replace(
        '[G4-CD] Launching Plan A Low-LR Cooldown (v28900 -> v29650, C_8x56, 8K, ep=2, lr=4.5e-5, muon=2.2e-5, ent=0.005/0.025, ema=0.997)...',
        f'[G4-S4] Launching Stage 4 Pure-Victory Continuation (v{start_ver} -> v{stop_ver}, C_8x56, batch=131072, mb=8192x2=16K, lr=3.75e-5/7.5e-5, boss=0.70 A3=65%, cap=1000, ent=0.01/0.05, ms_scale=0.0)...',
    ).replace(
        '[G4-CD] Cooldown COMPLETED cleanly! Keeping G4 alive for Step 2 Pool Distillation.',
        '[G4-S4] Stage 4 COMPLETED cleanly! Keeping G4 alive for Final Weight Soup, DR#273 Pool Distillation & 200-Seed Eval.',
    )
    drv_file = out_dir / "remote_stage4.py"
    drv_file.write_text(remote_src, encoding="utf-8")

    if not args.attach:
        cd_mod.poll_for_g4(args.session, args.poll_minutes, 20)
        cd_mod.exec_retry(args.session, "import os; os.makedirs('/content/r11_cd', exist_ok=True); print('DIR_OK', flush=True)\n")
        cd_mod.upload_chunked(args.session, STATIC, "/content/r11_cd/static_payload_v29.tar.gz", out_dir, chunk_mb=40)

    cd_mod.upload_chunked(args.session, init_ema, "/content/r11_cd/init_ema.pt", out_dir, chunk_mb=40)
    pq_src = S3_PQ if S3_PQ.exists() else FALLBACK_PQ
    if pq_src.exists():
        cd_mod.upload_retry(args.session, pq_src, "/content/r11_cd/init_boss_pq.jsonl")
    cd_mod.upload_retry(args.session, cfg_file, "/content/r11_cd/train_config.json")
    cd_mod.upload_retry(args.session, drv_file, "/content/r11_cd/remote_stage4.py")

    launcher = (
        "import os, subprocess, sys\n"
        "if os.path.exists('/content/r11_cd/stage4.done'): os.remove('/content/r11_cd/stage4.done')\n"
        "logf = open('/content/r11_cd/driver_s4.log', 'w', encoding='utf-8')\n"
        "p = subprocess.Popen([sys.executable, '-u', '/content/r11_cd/remote_stage4.py'], stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)\n"
        "print(f'S4_PID={p.pid}', flush=True)\n"
    )
    cd_mod.exec_retry(args.session, launcher)

    printed = 0
    last_ka = time.monotonic()
    last_ver = -1
    synced_emas = {int(p.stem.split("_v")[1]) for p in synced_ema.glob("ema_v*.pt") if "_v" in p.stem}
    dump_triggers = [stop_ver - 90, stop_ver - 60, stop_ver - 30, stop_ver - 10]
    dumps_done: set[int] = set()
    local_log = out_dir / "driver_s4.log"
    local_hw = out_dir / "hw_s4.json"
    local_done = out_dir / "stage4.done"
    local_st = synced / "status.json"
    local_trlog = synced / "log.jsonl"

    while True:
        time.sleep(25)
        now = time.monotonic()
        if now - last_ka >= 240:
            last_ka = now
            subprocess.run(["colab", "exec", "-s", args.session], input="print('KA', flush=True)\n",
                           text=True, capture_output=True, timeout=25, check=False)
        if cd_mod.try_dl(args.session, "/content/r11_cd/driver_s4.log", local_log):
            lines = local_log.read_text(encoding="utf-8", errors="replace").splitlines()
            if len(lines) < printed:
                printed = 0
            for ln in lines[printed:]:
                print(ln, flush=True)
            printed = len(lines)
        hw_ok = cd_mod.try_dl(args.session, "/content/r11_cd/hw_s4.json", local_hw)
        if cd_mod.try_dl(args.session, "/content/r11_cd/run_s4/status.json", local_st):
            st = json.loads(local_st.read_text(encoding="utf-8"))
            ver = int(st.get("version", -1))
            if ver > last_ver:
                last_ver = ver
                hw = json.loads(local_hw.read_text(encoding="utf-8")) if hw_ok else {}
                print(f"[G4-S4-LIVE] v={ver}/{stop_ver} sps={st.get('sps')} CPU={hw.get('cpu_pct')}% GPU={hw.get('gpu_pct')}% BW={hw.get('mem_bw_pct')}% P={hw.get('power_w')}W VRAM={hw.get('vram_mib')}M RAM={hw.get('ram_used_gb')}G", flush=True)
                cd_mod.try_dl(args.session, "/content/r11_cd/run_s4/log.jsonl", local_trlog)
                first_m = ((start_ver // 100) + 1) * 100
                for m in range(first_m, ver + 1, 100):
                    if m not in synced_emas:
                        name = f"ema_v{m:06d}.pt"
                        if cd_mod.try_dl(args.session, f"/content/r11_cd/run_s4/ema/{name}", synced_ema / name, timeout=180):
                            synced_emas.add(m)
                            print(f"[HOST] Synced Stage-4 EMA: {name}", flush=True)
                for di, tv in enumerate(dump_triggers):
                    if di not in dumps_done and ver >= tv:
                        dcmd = (
                            "import os, shutil\n"
                            "dd = '/content/r11_cd/run_s4/dumps'\n"
                            "os.makedirs(dd, exist_ok=True)\n"
                            "src = '/content/r11_cd/run_s4/batch_dump.pkl'\n"
                            f"dst = f'{{dd}}/d{di}_v{ver}.pkl'\n"
                            "if os.path.exists(src):\n"
                            "    shutil.move(src, dst)\n"
                            "    print('MOVED_PREV_DUMP', dst, flush=True)\n"
                            "open('/content/r11_cd/run_s4/DUMP', 'w').close()\n"
                            f"print('ARMED_DUMP_{di}', flush=True)\n"
                        )
                        subprocess.run(["colab", "exec", "-s", args.session], input=dcmd, text=True, capture_output=True, timeout=25, check=False)
                        dumps_done.add(di)
                        print(f"[HOST] Armed native train.py DUMP #{di} at v{ver} (for DR #273 pool_distill)", flush=True)
        if cd_mod.try_dl(args.session, "/content/r11_cd/stage4.done", local_done):
            subprocess.run(
                ["colab", "exec", "-s", args.session],
                input="import os, shutil\nsrc='/content/r11_cd/run_s4/batch_dump.pkl'\ndd='/content/r11_cd/run_s4/dumps'\nos.makedirs(dd,exist_ok=True)\nif os.path.exists(src): shutil.move(src, dd+'/d_final.pkl')\nprint('DUMPS:', sorted(os.listdir(dd)))\n",
                text=True, capture_output=True, timeout=25, check=False,
            )
            obj = json.loads(local_done.read_text(encoding="utf-8"))
            cd_mod.try_dl(args.session, "/content/r11_cd/run_s4/log.jsonl", local_trlog)
            cd_mod.try_dl(args.session, "/content/r11_cd/run_s4/boss_pq.jsonl", synced / "boss_pq.jsonl")
            final_name = f"ema_v{stop_ver:06d}.pt"
            if cd_mod.try_dl(args.session, f"/content/r11_cd/run_s4/ema/{final_name}", synced_ema / final_name, timeout=180):
                print(f"[HOST] Synced FINAL Stage-4 EMA: {final_name}", flush=True)
            print(f"[HOST] Stage 4 finished ({obj}) — KEEPING G4 '{args.session}' ALIVE for Final Soup, Pool Distill & 200-Seed Eval!", flush=True)
            return 0 if obj.get("status") == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
