"""Prescription 2: Stage-3 Author Final Polish + DR #271 (`milestone_from`) Pure-Victory RL on G4.

Audited line-by-line against `vendor/alphadefect-public-ref` (CARBON + repo diff 2026-12-01):
  - Silent DR #17 EMA Warm-Restart when `--attach` sees `/content/r11_cd/run_s2/latest.pt`:
    injects `ema` into `state` while keeping Adam `opt`, `muon`, `fh_opt`, `fh_sd`, and `ema` intact!
  - Exact Ironclad final-polish effective minibatch & LR:
    `batch_steps=131072, minibatch=8192 x grad_accum=2 (eff_mb=16,384 = 16 steps/ver)`, `epochs=2`,
    `lr=3.75e-5, muon_lr=7.5e-5` (strict 2x Muon ratio), `max_grad_norm=1.0, target_kl=0.03`
  - Strict author standard entropy: `ent_coef=0.01, ent_coef_macro=0.05` (NEVER slashed!)
  - Author Silent/Necro/Regent late-stage Act-3 Boss curriculum (evacuating 98-100% solved non-boss fights):
    `run_fraction=0.50`, `act1=0.03, act2=0.06, act3=0.08, mix=0.13, boss=0.70`,
    `boss_act_probs=[0.12, 0.23, 0.65]` (65% Act-3 Boss share, matching Silent 65.4% & Necro 64.4%)
  - Ironclad/Necro fight caps: `max_steps_combat=1000, max_steps_fight=1000`
  - `model.hl_detach=False`, `hl_scalar_full=True`
  - DR #271: `milestone_from = start_ver + 50, milestone_ramp = 500` (500-update linear ramp to 0,
    100% refunded at A10 Victory -> optimizes pure Act-3 Double-Boss clear rate!)
  - Auto-triggers 4 native `train.py` `DUMP` batches (`d0..d3.pkl`, 524K privileged 50/50 RUN+COMBAT frames)
    in the final 100 updates for exact upstream `tools/pool_distill.py` (DR #273)!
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
S2_EMA_DIR = Path(__file__).resolve().parent / "stage2_rl/synced/ema"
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
    ap.add_argument("--session", default="r12-s3")
    ap.add_argument("--attach", action="store_true")
    ap.add_argument("--init-ema", default="", help="Optional override; defaults to latest Stage-2 synced EMA")
    ap.add_argument("--updates", type=int, default=1800, help="Number of 131K updates (500 ramp + 1300 pure victory)")
    ap.add_argument("--poll-minutes", type=int, default=120)
    args = ap.parse_args()

    init_ema = Path(args.init_ema) if args.init_ema else sorted(S2_EMA_DIR.glob("ema_v*.pt"))[-1]
    start_ver = int(init_ema.stem.split("_v")[1])
    stop_ver = start_ver + args.updates
    ms_from = start_ver + 50
    print(f"[STAGE3] Init={init_ema.name} (v{start_ver}) -> v{stop_ver} (+{args.updates} x 131K) | DR#271 milestone_from={ms_from} ramp=500", flush=True)

    out_dir = Path(__file__).resolve().parent / "stage3_dr271"
    synced = out_dir / "synced"
    synced_ema = synced / "ema"
    synced_ema.mkdir(parents=True, exist_ok=True)

    cd_mod = load_mod("cd_mod", ROOT / "runs/fool-v114-r11-g4-cooldown-20261201/run_cooldown_g4.py")

    cfg = json.loads(BASE_CFG.read_text(encoding="utf-8"))
    cfg.update({
        "run_dir": "/content/r11_cd/run_s3",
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
        "milestone_from": ms_from,
        "milestone_ramp": 500,
        "save_every": 50,
        "ema_snapshot_every": 100,
        "eval_every": 0,
        "eval_every_s": 0.0,
        "eval_runs": 0,
        "eval_seeds": None,
        "stop_version": stop_ver,
        "total_steps": 8000000000,
        "seed": 2030,
    })
    cfg["model"]["hl_detach"] = False
    cfg_file = out_dir / "train_config.json"
    cfg_file.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    remote_src = cd_mod.REMOTE_COOLDOWN.replace(
        'RUN_DIR = WORK / "run"',
        'RUN_DIR = WORK / "run_s3"',
    ).replace(
        'DONE_PATH = WORK / "cooldown.done"',
        'DONE_PATH = WORK / "stage3.done"',
    ).replace(
        'HW_PATH = WORK / "hw_live.json"',
        'HW_PATH = WORK / "hw_s3.json"',
    ).replace(
        'WORK / "train.log"',
        'WORK / "train_s3.log"',
    ).replace(
        '[G4-CD] Launching Plan A Low-LR Cooldown (v28900 -> v29650, C_8x56, 8K, ep=2, lr=4.5e-5, muon=2.2e-5, ent=0.005/0.025, ema=0.997)...',
        f'[G4-S3] Launching Stage 3 DR#271 Final Polish (v{start_ver} -> v{stop_ver}, C_8x56, batch=131072, mb=8192x2=16K, lr=3.75e-5/7.5e-5, boss=0.70 A3=65%, cap=1000, ent=0.01/0.05, milestone_from={ms_from})...',
    ).replace(
        '[G4-CD] Cooldown COMPLETED cleanly! Keeping G4 alive for Step 2 Pool Distillation.',
        '[G4-S3] Stage 3 DR#271 COMPLETED cleanly! Keeping G4 alive for Weight Soup, DR#273 Pool Distillation & 200-Seed Eval.',
    )
    drv_file = out_dir / "remote_stage3.py"
    drv_file.write_text(remote_src, encoding="utf-8")

    if not args.attach:
        cd_mod.poll_for_g4(args.session, args.poll_minutes, 20)
        cd_mod.exec_retry(args.session, "import os; os.makedirs('/content/r11_cd', exist_ok=True); print('DIR_OK', flush=True)\n")
        cd_mod.upload_chunked(args.session, STATIC, "/content/r11_cd/static_payload_v29.tar.gz", out_dir, chunk_mb=40)

    # Silent DR #17 EMA Warm-Restart: if attaching to warm Stage-2 VM with full latest.pt on disk,
    # inject ema -> state while keeping Adam opt, Muon, fh_opt, fh_sd, and ema intact!
    warm_ok = False
    if args.attach:
        warm_cmd = (
            "import os, shutil, torch\n"
            "src = '/content/r11_cd/run_s2/latest.pt'\n"
            "dst_dir = '/content/r11_cd/run_s3'\n"
            "dst = dst_dir + '/latest.pt'\n"
            "os.makedirs(dst_dir, exist_ok=True)\n"
            "if os.path.exists(src) and not os.path.exists(dst):\n"
            "    b = torch.load(src, map_location='cpu', weights_only=False)\n"
            "    ema = b.get('ema') or {}\n"
            "    if ema:\n"
            "        n_sw = 0\n"
            "        for k, t in list(b['state'].items()):\n"
            "            if k in ema:\n"
            "                b['state'][k] = ema[k].to(t.dtype).clone()\n"
            "                n_sw += 1\n"
            "        torch.save(b, dst)\n"
            "        pq_src = '/content/r11_cd/run_s2/boss_pq.jsonl'\n"
            "        if os.path.exists(pq_src): shutil.copy2(pq_src, dst_dir + '/boss_pq.jsonl')\n"
            "        print(f'SILENT_DR17_WARM_OK v={b.get(\"version\")} swapped={n_sw} keys={sorted(b.keys())}', flush=True)\n"
            "    else:\n"
            "        print('SILENT_DR17_NO_EMA', flush=True)\n"
            "elif os.path.exists(dst):\n"
            "    print('SILENT_DR17_ALREADY_PRESENT', flush=True)\n"
            "else:\n"
            "    print('SILENT_DR17_NO_SRC', flush=True)\n"
        )
        r_warm = subprocess.run(["colab", "exec", "-s", args.session], input=warm_cmd, text=True, capture_output=True, timeout=60, check=False)
        out_warm = (r_warm.stdout or "") + "\n" + (r_warm.stderr or "")
        warm_ok = ("SILENT_DR17_WARM_OK" in out_warm) or ("SILENT_DR17_ALREADY_PRESENT" in out_warm)
        print(f"[STAGE3] Silent DR#17 warm-restart check: warm_ok={warm_ok} | {r_warm.stdout.strip()}", flush=True)

    if not warm_ok:
        cd_mod.upload_chunked(args.session, init_ema, "/content/r11_cd/init_ema.pt", out_dir, chunk_mb=40)
        s2_pq = Path(__file__).resolve().parent / "stage2_rl/synced/boss_pq.jsonl"
        pq_src = s2_pq if s2_pq.exists() else INIT_PQ
        if pq_src.exists():
            cd_mod.upload_retry(args.session, pq_src, "/content/r11_cd/init_boss_pq.jsonl")
    cd_mod.upload_retry(args.session, cfg_file, "/content/r11_cd/train_config.json")
    cd_mod.upload_retry(args.session, drv_file, "/content/r11_cd/remote_stage3.py")

    launcher = (
        "import os, subprocess, sys\n"
        "if os.path.exists('/content/r11_cd/stage3.done'): os.remove('/content/r11_cd/stage3.done')\n"
        "logf = open('/content/r11_cd/driver_s3.log', 'w', encoding='utf-8')\n"
        "p = subprocess.Popen([sys.executable, '-u', '/content/r11_cd/remote_stage3.py'], stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)\n"
        "print(f'S3_PID={p.pid}', flush=True)\n"
    )
    cd_mod.exec_retry(args.session, launcher)

    printed = 0
    last_ka = time.monotonic()
    last_ver = -1
    synced_emas = {int(p.stem.split("_v")[1]) for p in synced_ema.glob("ema_v*.pt") if "_v" in p.stem}
    # Native train.py DUMP schedule for exact upstream DR #273 pool_distill (3 train + 1 holdout = 524K frames)
    dump_triggers = [stop_ver - 90, stop_ver - 60, stop_ver - 30, stop_ver - 10]
    dumps_done: set[int] = set()
    local_log = out_dir / "driver_s3.log"
    local_hw = out_dir / "hw_s3.json"
    local_done = out_dir / "stage3.done"
    local_st = synced / "status.json"
    local_trlog = synced / "log.jsonl"

    while True:
        time.sleep(25)
        now = time.monotonic()
        if now - last_ka >= 240:
            last_ka = now
            subprocess.run(["colab", "exec", "-s", args.session], input="print('KA', flush=True)\n",
                           text=True, capture_output=True, timeout=25, check=False)
        if cd_mod.try_dl(args.session, "/content/r11_cd/driver_s3.log", local_log):
            lines = local_log.read_text(encoding="utf-8", errors="replace").splitlines()
            if len(lines) < printed:
                printed = 0
            for ln in lines[printed:]:
                print(ln, flush=True)
            printed = len(lines)
        hw_ok = cd_mod.try_dl(args.session, "/content/r11_cd/hw_s3.json", local_hw)
        if cd_mod.try_dl(args.session, "/content/r11_cd/run_s3/status.json", local_st):
            st = json.loads(local_st.read_text(encoding="utf-8"))
            ver = int(st.get("version", -1))
            if ver > last_ver:
                last_ver = ver
                hw = json.loads(local_hw.read_text(encoding="utf-8")) if hw_ok else {}
                print(f"[G4-S3-LIVE] v={ver}/{stop_ver} sps={st.get('sps')} CPU={hw.get('cpu_pct')}% GPU={hw.get('gpu_pct')}% BW={hw.get('mem_bw_pct')}% P={hw.get('power_w')}W VRAM={hw.get('vram_mib')}M RAM={hw.get('ram_used_gb')}G", flush=True)
                cd_mod.try_dl(args.session, "/content/r11_cd/run_s3/log.jsonl", local_trlog)
                first_m = ((start_ver // 100) + 1) * 100
                for m in range(first_m, ver + 1, 100):
                    if m not in synced_emas:
                        name = f"ema_v{m:06d}.pt"
                        if cd_mod.try_dl(args.session, f"/content/r11_cd/run_s3/ema/{name}", synced_ema / name, timeout=180):
                            synced_emas.add(m)
                            print(f"[HOST] Synced Stage-3 EMA: {name}", flush=True)
                for di, tv in enumerate(dump_triggers):
                    if di not in dumps_done and ver >= tv:
                        dcmd = (
                            "import os, shutil\n"
                            "dd = '/content/r11_cd/run_s3/dumps'\n"
                            "os.makedirs(dd, exist_ok=True)\n"
                            "src = '/content/r11_cd/run_s3/batch_dump.pkl'\n"
                            f"dst = f'{{dd}}/d{di}_v{ver}.pkl'\n"
                            "if os.path.exists(src):\n"
                            "    shutil.move(src, dst)\n"
                            "    print('MOVED_PREV_DUMP', dst, flush=True)\n"
                            "open('/content/r11_cd/run_s3/DUMP', 'w').close()\n"
                            f"print('ARMED_DUMP_{di}', flush=True)\n"
                        )
                        subprocess.run(["colab", "exec", "-s", args.session], input=dcmd, text=True, capture_output=True, timeout=25, check=False)
                        dumps_done.add(di)
                        print(f"[HOST] Armed native train.py DUMP #{di} at v{ver} (for DR #273 pool_distill)", flush=True)
        if cd_mod.try_dl(args.session, "/content/r11_cd/stage3.done", local_done):
            # Move final batch_dump.pkl into dumps/ directory on G4
            subprocess.run(
                ["colab", "exec", "-s", args.session],
                input="import os, shutil\nsrc='/content/r11_cd/run_s3/batch_dump.pkl'\ndd='/content/r11_cd/run_s3/dumps'\nos.makedirs(dd,exist_ok=True)\nif os.path.exists(src): shutil.move(src, dd+'/d_final.pkl')\nprint('DUMPS:', sorted(os.listdir(dd)))\n",
                text=True, capture_output=True, timeout=25, check=False,
            )
            obj = json.loads(local_done.read_text(encoding="utf-8"))
            cd_mod.try_dl(args.session, "/content/r11_cd/run_s3/log.jsonl", local_trlog)
            cd_mod.try_dl(args.session, "/content/r11_cd/run_s3/boss_pq.jsonl", synced / "boss_pq.jsonl")
            final_name = f"ema_v{stop_ver:06d}.pt"
            if cd_mod.try_dl(args.session, f"/content/r11_cd/run_s3/ema/{final_name}", synced_ema / final_name, timeout=180):
                print(f"[HOST] Synced FINAL Stage-3 EMA: {final_name}", flush=True)
            print(f"[HOST] Stage 3 DR#271 finished ({obj}) — KEEPING G4 '{args.session}' ALIVE for Final Pool Distillation!", flush=True)
            return 0 if obj.get("status") == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
