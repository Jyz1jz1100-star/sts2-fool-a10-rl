"""Stage 5 Finish — Prescription 3: Wide Weight Soup (`avg_members.py`) + PURE-MAINLINE Wide-Span DR #273 Pool Distillation (`tools/pool_distill.py`).

Runs directly on warm `r12-s5` right after `v38,200` finishes:
  1. `soup_s5_L1500.pt`: Arithmetic float32 weight average over Stage-5 EMAs `v36,700 .. v38,200` (16 snapshots, L1500 span).
  2. `student_s5_dr273_pure16.pt`: Exact upstream DR #273 (`tools/pool_distill.py`) over 16 PURE-MAINLINE wide-span full-entropy teachers
     spanning Stage 2/3/4/5 (`v30,400 .. v38,200` — ZERO short-trained weak local `aux` teachers!), trained for `5,000` steps on 4 native
     `train.py` `batch_dump.pkl` dumps from `/content/r11_cd/run_s5/dumps/*.pkl` (~524K privileged 50/50 RUN+COMBAT frames).
     Loss = ONLY `KL(teacher_avg || student) + 0.5 * MSE(v_student, v_origin)` tethered strictly to `ema_v038200.pt` (`mb=1024, steps=5000, lr=3e-5`).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = Path(__file__).resolve().parent
S2_EMA_DIR = RUN_ROOT / "stage2_rl/synced/ema"
S3_EMA_DIR = RUN_ROOT / "stage3_dr271/synced/ema"
S4_EMA_DIR = RUN_ROOT / "stage4_continue/synced/ema"
S5_EMA_DIR = RUN_ROOT / "stage5_coolbatch/synced/ema"


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main() -> int:
    os.environ["COLAB_CLI_REQUEST_TIMEOUT"] = "60"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session", default="r12-s5")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--mb", type=int, default=1024)
    ap.add_argument("--soup-min-ver", type=int, default=36700)
    args = ap.parse_args()

    out_dir = RUN_ROOT / "s5_p3_pure_mainline"
    out_dir.mkdir(parents=True, exist_ok=True)
    cd_mod = load_mod("cd_mod", ROOT / "runs/fool-v114-r11-g4-cooldown-20261201/run_cooldown_g4.py")
    s4_p3_mod = load_mod("s4_p3_mod", RUN_ROOT / "run_s4_p3_g4.py")

    s5_emas = sorted(S5_EMA_DIR.glob("ema_v*.pt"))
    assert len(s5_emas) >= 15, f"Expected >=15 Stage-5 EMAs in {S5_EMA_DIR}, found {len(s5_emas)}"
    soup_locals = [p for p in s5_emas if int(p.stem.split("_v")[1]) >= args.soup_min_ver]
    soup_remote = [f"/content/r11_cd/run_s5/ema/{p.name}" for p in soup_locals]
    student_remote = f"/content/r11_cd/run_s5/ema/{s5_emas[-1].name}"

    # Pure-Mainline wide-span teachers (Stage 2 + Stage 3 + Stage 4 + Stage 5 = 16 total, ZERO aux!)
    ext_specs = [
        (S2_EMA_DIR / "ema_v030400.pt", "s2_ema_v030400.pt"),
        (S2_EMA_DIR / "ema_v031400.pt", "s2_ema_v031400.pt"),
        (S3_EMA_DIR / "ema_v032000.pt", "s3_ema_v032000.pt"),
        (S3_EMA_DIR / "ema_v032600.pt", "s3_ema_v032600.pt"),
        (S3_EMA_DIR / "ema_v033200.pt", "s3_ema_v033200.pt"),
        (S4_EMA_DIR / "ema_v034000.pt", "s4_ema_v034000.pt"),
        (S4_EMA_DIR / "ema_v034800.pt", "s4_ema_v034800.pt"),
        (S4_EMA_DIR / "ema_v035600.pt", "s4_ema_v035600.pt"),
        (S4_EMA_DIR / "ema_v036200.pt", "s4_ema_v036200.pt"),
    ]
    ext_uploads: list[tuple[Path, str]] = []
    for lp, rname in ext_specs:
        assert lp.exists(), f"Missing pure-mainline teacher: {lp}"
        ext_uploads.append((lp, f"/content/r11_cd/s5_p3_out/ext/{rname}"))

    n_s5 = 16 - len(ext_uploads)  # 7 evenly spaced Stage-5 EMAs including final v38200
    idxs = sorted({round(i * (len(s5_emas) - 1) / (n_s5 - 1)) for i in range(n_s5)})
    s5_teacher_remote = [f"/content/r11_cd/run_s5/ema/{s5_emas[i].name}" for i in idxs]
    teachers_remote = [r for _, r in ext_uploads] + s5_teacher_remote

    print(f"[S5-P3-HOST] Soup members ({len(soup_remote)}): {soup_locals[0].name}..{soup_locals[-1].name}", flush=True)
    print(f"[S5-P3-HOST] Distill init: {s5_emas[-1].name}", flush=True)
    print(f"[S5-P3-HOST] Pure-Mainline Teachers ({len(teachers_remote)}): {[Path(x).name for x in teachers_remote]}", flush=True)

    cd_mod.exec_retry(args.session, "import os; os.makedirs('/content/r11_cd/s5_p3_out/ext', exist_ok=True); print('S5P3_DIR_OK', flush=True)\n")
    for lp, rp in ext_uploads:
        cd_mod.upload_chunked(args.session, lp, rp, out_dir, chunk_mb=40)

    spec = {
        "soup_members": soup_remote,
        "student_init": student_remote,
        "teachers": teachers_remote,
        "steps": args.steps,
        "mb": args.mb,
        "lr": args.lr,
        "w_v": 0.5,
        "eval_every": 500,
        "eval_n": 8192,
        "seed": 0,
    }
    spec_file = out_dir / "s5_p3_spec.json"
    spec_file.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")

    remote_src = (
        s4_p3_mod.REMOTE_S4_P3
        .replace('OUT = WORK / "s4_p3_out"', 'OUT = WORK / "s5_p3_out"')
        .replace('s4_p3_spec.json', 's5_p3_spec.json')
        .replace('soup_s4_L1200.pt', 'soup_s5_L1500.pt')
        .replace('avg_members_{n_soup}_s4_L1200', 'avg_members_{n_soup}_s5_L1500')
        .replace('/content/r11_cd/run_s4/', '/content/r11_cd/run_s5/')
        .replace('dr273_s4_pool16_crossseed', 'dr273_s5_pure16_mainline')
        .replace('student_s4_dr273_pool16.pt', 'student_s5_dr273_pure16.pt')
        .replace('s4_p3_summary.json', 's5_p3_summary.json')
        .replace('s4_p3.done', 's5_p3.done')
        .replace('[S4-P3-', '[S5-P3-')
        .replace('Stage-4 EMAs', 'Stage-5 EMAs')
        .replace('cross-seed wide EMAs', 'PURE-MAINLINE wide EMAs (S2+S3+S4+S5)')
    )
    drv_file = out_dir / "remote_s5_p3.py"
    drv_file.write_text(remote_src, encoding="utf-8")

    cd_mod.upload_retry(args.session, spec_file, "/content/r11_cd/s5_p3_out/s5_p3_spec.json")
    cd_mod.upload_retry(args.session, drv_file, "/content/r11_cd/s5_p3_out/remote_s5_p3.py")

    launch = (
        "import os, subprocess, sys\n"
        "for f in ('/content/r11_cd/s5_p3_out/s5_p3.done', '/content/r11_cd/s5_p3_out/s5_p3.log'):\n"
        "    if os.path.exists(f): os.remove(f)\n"
        "lf = open('/content/r11_cd/s5_p3_out/s5_p3.log', 'w', encoding='utf-8')\n"
        "p = subprocess.Popen([sys.executable, '-u', '/content/r11_cd/s5_p3_out/remote_s5_p3.py'], stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)\n"
        "print(f'S5P3_PID={p.pid}', flush=True)\n"
    )
    cd_mod.exec_retry(args.session, launch)

    printed = 0
    local_log = out_dir / "s5_p3.log"
    local_done = out_dir / "s5_p3.done"
    while True:
        time.sleep(15)
        if cd_mod.try_dl(args.session, "/content/r11_cd/s5_p3_out/s5_p3.log", local_log):
            lines = local_log.read_text(encoding="utf-8", errors="replace").splitlines()
            for ln in lines[printed:]:
                print(ln, flush=True)
            printed = len(lines)
        if cd_mod.try_dl(args.session, "/content/r11_cd/s5_p3_out/s5_p3.done", local_done):
            break

    cd_mod.try_dl(args.session, "/content/r11_cd/s5_p3_out/s5_p3_summary.json", out_dir / "s5_p3_summary.json")
    for fname in ("soup_s5_L1500.pt", "student_s5_dr273_pure16.pt"):
        dst = out_dir / fname
        ok = cd_mod.try_dl(args.session, f"/content/r11_cd/s5_p3_out/{fname}", dst, timeout=300)
        assert ok and dst.exists(), f"Failed downloading {fname}"
        print(f"[S5-P3-HOST] Downloaded {fname} ({dst.stat().st_size/1e6:.1f} MB, sha={sha256_file(dst)[:16]})", flush=True)
    print("[S5-P3-HOST] Stage-5 Pure-Mainline P3 COMPLETE — G4 kept ALIVE for Fresh-200 + Sealed CF-200 Final Eval!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
