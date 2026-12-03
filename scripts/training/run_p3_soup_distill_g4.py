"""Prescription 3: Exact Author Weight Soup (`avg_members.py`) + DR #273 Pool Distillation (`tools/pool_distill.py`) on warm G4.

Builds two zero-extra-inference-cost candidates directly from Stage-3 (`v31400 -> v33200`) on warm `r12-g4`:
  1. `soup_s3_postramp.pt` — Arithmetic float32 weight average (Ironclad DR #19 / Fool DR #24 L1000)
     across all post-DR271 Stage-3 EMAs (`v32000..v33200`, strictly `version >= milestone_from + milestone_ramp` -> `ms_scale=0.0`).
  2. `student_s3_dr273_pool16.pt` — Exact upstream `tools/pool_distill.py` (DR #273):
     - Data: 4 native `train.py` `batch_dump.pkl` dumps collected during `v33110..v33200` (3 train + 1 holdout = ~524K privileged 50/50 RUN+COMBAT frames).
     - Teachers (16 wide-span healthy full-entropy EMAs, ZERO cooldown): 12 post-ramp Stage-3 + 4 wide Stage-2 EMAs.
     - Loss: ONLY `KL(teacher_avg || student) + 0.5 * MSE(v_student, v_origin)` on multi-choice frames
       (`mb=1024, steps=4000, Adam(lr=3e-5, eps=1e-5), clip=1.0`, NO `hl_kl`, NO `aux_mse`, `fh_pred/fh_res` NOT frozen!).
     - Value tethered strictly to `v_origin` (`ema_v033200.pt`, post-DR271 `ms_scale=0.0`) so Stage-2 teachers add pure policy diversity without value-scale pollution.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = Path(__file__).resolve().parent
S2_EMA_DIR = RUN_ROOT / "stage2_rl/synced/ema"
S3_EMA_DIR = RUN_ROOT / "stage3_dr271/synced/ema"

REMOTE_P3 = r'''
import glob, hashlib, json, os, pickle, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

WORK = Path("/content/r11_cd")
OUT = WORK / "p3_out"
OUT.mkdir(parents=True, exist_ok=True)
SPEC = json.loads((OUT / "p3_spec.json").read_text(encoding="utf-8"))

sys.path.insert(0, str(WORK / "r3/python_opt2"))
sys.path.insert(0, str(WORK / "r3/python"))
from sts2rl.config import ModelConfig
from sts2rl.features import Ragged, collate_ragged
from sts2rl.model import PolicyValueNet, load_state, packed_meta, use_tf32
from sts2env.protocol import DecisionKind

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()

# ------------------------------------------------------------------
# 1. Exact Upstream `avg_members.py` Wide-Window Weight Soup
# ------------------------------------------------------------------
soup_paths = [Path(p) for p in SPEC["soup_members"]]
print(f"[P3-SOUP] Averaging {len(soup_paths)} post-ramp Stage-3 EMAs: {soup_paths[0].name} .. {soup_paths[-1].name}", flush=True)
acc, last = None, None
for p in soup_paths:
    b = torch.load(p, map_location="cpu", weights_only=False)
    s = b["state"]
    if acc is None:
        acc = {k: (t.float().clone() if torch.is_floating_point(t) else t) for k, t in s.items()}
    else:
        assert s.keys() == acc.keys(), f"Key mismatch in {p}"
        for k, t in s.items():
            if torch.is_floating_point(t):
                acc[k] += t.float()
    last = b

n_soup = len(soup_paths)
avg_state = {
    k: ((acc[k] / n_soup).to(last["state"][k].dtype) if torch.is_floating_point(last["state"][k]) else last["state"][k])
    for k in acc
}
keep_keys = ("version", "progress", "config", "obs_format", "vocab_n", "total_steps", "content_names", "catalog_version")
soup_blob = {k: last[k] for k in keep_keys if k in last}
soup_blob["state"] = avg_state
soup_blob["weight_source"] = f"avg_members_{n_soup}_postramp"
soup_blob["src"] = [p.name for p in soup_paths]
soup_out = OUT / "soup_s3_postramp.pt"
torch.save(soup_blob, soup_out)
norm_diff = sum(float((avg_state[k].float() - last["state"][k].float()).norm() ** 2) for k in avg_state if torch.is_floating_point(avg_state[k])) ** 0.5
soup_sha = sha256_file(soup_out)
print(f"[P3-SOUP] Saved {soup_out.name} (v={soup_blob.get('version')}, norm_diff_vs_last={norm_diff:.3f}, sha={soup_sha[:16]})", flush=True)

# ------------------------------------------------------------------
# 2. Exact Upstream `tools/pool_distill.py` (DR #273)
# ------------------------------------------------------------------
use_tf32()
torch.manual_seed(int(SPEC.get("seed", 0)))
dev = torch.device("cuda")

def build_net(path: str, train: bool = False):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    net = PolicyValueNet(ModelConfig(**blob["config"]["model"])).to(dev)
    load_state(net, blob["state"], blob.get("content_names"))
    net.fast = True
    net.train(train)
    if not train:
        for p in net.parameters():
            p.requires_grad_(False)
    return net, blob

student_path = SPEC["student_init"]
student, sblob = build_net(student_path, train=True)
origin, _ = build_net(student_path, train=False)
attend = bool(sblob["config"]["model"].get("macro_attend", False))

teachers = []
for tp in SPEC["teachers"]:
    tnet, tb = build_net(tp, train=False)
    teachers.append((tnet, bool(tb["config"]["model"].get("macro_attend", False))))
print(f"[P3-DISTILL] Student init={Path(student_path).name} (v={sblob.get('version')}) | Teachers={len(teachers)} wide-span full-entropy EMAs", flush=True)

# Load native train.py batch_dump.pkl files (3 train + 1 holdout)
dump_files = sorted(glob.glob("/content/r11_cd/run_s3/dumps/*.pkl"))
if len(dump_files) < 2:
    # Fallback check if batch_dump.pkl is still in run_s3 root
    root_dump = "/content/r11_cd/run_s3/batch_dump.pkl"
    if os.path.exists(root_dump) and root_dump not in dump_files:
        dump_files.append(root_dump)
assert len(dump_files) >= 2, f"Need >=2 native batch_dump.pkl files, found: {dump_files}"
train_dumps = dump_files[:-1]
hold_dump = dump_files[-1]
print(f"[P3-DISTILL] Train dumps ({len(train_dumps)}): {[os.path.basename(x) for x in train_dumps]} | Holdout: {os.path.basename(hold_dump)}", flush=True)

def load_dump(p: str):
    r = pickle.load(open(p, "rb"))
    return r, np.flatnonzero(np.diff(r.cand_off) > 1)

parts = [load_dump(p) for p in train_dumps]
data = Ragged.concat([p[0] for p in parts])
multi = np.flatnonzero(np.diff(data.cand_off) > 1)
hold, hmulti = load_dump(hold_dump)
print(f"[P3-DISTILL] Frames: train={len(data)} (multi={len(multi)}), holdout={len(hold)} (multi={len(hmulti)})", flush=True)

def make_batch(r, idx):
    sel = r.select(idx)
    out = {}
    for att in {attend} | {ta for _, ta in teachers}:
        bt = collate_ragged(sel, attend=att)
        d = bt.to(dev)
        d.update({k: (torch.from_numpy(v).to(dev) if isinstance(v, np.ndarray) else v) for k, v in packed_meta(bt.core_idx, bt.core_mask).items()})
        out[att] = d
    return out

def teacher_lp(bs):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ps = [F.softmax(t(bs[ta])[0].float(), -1) for t, ta in teachers]
    w = max(p.shape[1] for p in ps)
    ps = [F.pad(p, (0, w - p.shape[1])) for p in ps]
    return torch.log(torch.stack(ps).mean(0).clamp_min(1e-12))

mb = int(SPEC.get("mb", 1024))
steps = int(SPEC.get("steps", 4000))
lr = float(SPEC.get("lr", 3e-5))
w_v = float(SPEC.get("w_v", 0.5))
eval_every = int(SPEC.get("eval_every", 500))
eval_n = int(SPEC.get("eval_n", 8192))

@torch.no_grad()
def evaluate(step: int) -> dict:
    student.eval()
    idx = np.sort(np.random.default_rng(0).choice(hmulti, min(eval_n, len(hmulti)), replace=False))
    res = {"kl": [], "agree_t": [], "agree_o": [], "combat": [], "vmse": []}
    for j in range(0, len(idx), mb):
        bs = make_batch(hold, idx[j:j + mb])
        b = bs[attend]
        tl = teacher_lp(bs)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            slog, sv = student(b)
            olog, v0 = origin(b)
        sl = F.log_softmax(slog.float(), -1)
        ol = F.log_softmax(olog.float(), -1)
        res["kl"].append((tl.exp() * (tl - sl)).nan_to_num(0.0, 0.0, 0.0).sum(-1).cpu())
        res["agree_t"].append((sl.argmax(-1) == tl.argmax(-1)).float().cpu())
        res["agree_o"].append((sl.argmax(-1) == ol.argmax(-1)).float().cpu())
        res["vmse"].append(((sv.float() - v0.float()) ** 2).cpu())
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
    print(f"[P3-EVAL] step={step:4d} {json.dumps(out)}", flush=True)
    return out

hist = [evaluate(0)]
opt = torch.optim.Adam(student.parameters(), lr=lr, eps=1e-5)
rng = np.random.default_rng(int(SPEC.get("seed", 0)) + 1)
t0 = time.monotonic()

for step in range(1, steps + 1):
    bs = make_batch(data, np.sort(rng.choice(multi, mb, replace=False)))
    b = bs[attend]
    tl = teacher_lp(bs)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        v0 = origin(b)[1].float()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        slog, sv = student(b)
    sl = F.log_softmax(slog.float(), -1)
    kl = (tl.exp() * (tl - sl)).nan_to_num(0.0, 0.0, 0.0).sum(-1).mean()
    lv = ((sv.float() - v0) ** 2).mean()
    loss = kl + w_v * lv
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
    opt.step()
    if step % 200 == 0:
        print(f"[P3-STEP] {step:4d}/{steps} kl={float(kl):.5f} v_mse={float(lv):.6f} ({time.monotonic()-t0:.0f}s)", flush=True)
    if step % eval_every == 0 or step == steps:
        hist.append(evaluate(step))

out_blob = {k: v for k, v in sblob.items() if k not in ("opt", "ema", "ema_state", "muon", "fh_opt")}
out_blob["state"] = {k: v.detach().cpu() for k, v in student.state_dict().items()}
out_blob["weight_source"] = "dr273_pool16_exact"
out_blob["pool_distill"] = {
    "decision": 273,
    "student_init": Path(student_path).name,
    "teachers": [Path(p).name for p in SPEC["teachers"]],
    "dumps": [os.path.basename(p) for p in dump_files],
    "steps": steps,
    "mb": mb,
    "lr": lr,
    "w_v": w_v,
    "eval": hist,
}
distill_out = OUT / "student_s3_dr273_pool16.pt"
torch.save(out_blob, distill_out)
distill_sha = sha256_file(distill_out)
summary = {
    "status": "ok",
    "elapsed_s": round(time.monotonic() - t0, 1),
    "soup": {"path": str(soup_out), "sha256": soup_sha, "members": [p.name for p in soup_paths], "norm_diff_vs_last": round(norm_diff, 4)},
    "distill": {"path": str(distill_out), "sha256": distill_sha, "teachers": [Path(p).name for p in SPEC["teachers"]], "hist": hist},
}
(OUT / "p3_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
(OUT / "p3.done").write_text(json.dumps({"status": "ok"}) + "\n", encoding="utf-8")
print(f"[P3-DONE] Saved {distill_out.name} sha={distill_sha[:16]} in {time.monotonic()-t0:.0f}s", flush=True)
'''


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
    ap.add_argument("--session", default="r12-g4")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--mb", type=int, default=1024)
    ap.add_argument("--min-postramp-ver", type=int, default=32000)
    args = ap.parse_args()

    out_dir = RUN_ROOT / "p3_soup_distill"
    out_dir.mkdir(parents=True, exist_ok=True)
    cd_mod = load_mod("cd_mod", ROOT / "runs/fool-v114-r11-g4-cooldown-20261201/run_cooldown_g4.py")

    # Select Stage-3 post-ramp EMAs (all >= 32000, strictly post-DR271 ms_scale=0.0)
    s3_emas = sorted(S3_EMA_DIR.glob("ema_v*.pt"))
    postramp = [p for p in s3_emas if int(p.stem.split("_v")[1]) >= args.min_postramp_ver]
    assert len(postramp) >= 6, f"Need >=6 post-ramp Stage-3 EMAs (>=v{args.min_postramp_ver}), found {len(postramp)}"

    # Remote paths on r12-g4: Stage-3 EMAs are already at /content/r11_cd/run_s3/ema/
    # Stage-2 EMAs are already at /content/r11_cd/run_s2/ema/!
    soup_remote = [f"/content/r11_cd/run_s3/ema/{p.name}" for p in postramp]
    student_remote = soup_remote[-1]

    # 16 wide-span healthy teachers: 4 widely spaced Stage-2 EMAs + 12 uniformly spaced post-ramp Stage-3 EMAs
    s2_picks = ["ema_v029800.pt", "ema_v030400.pt", "ema_v031000.pt", "ema_v031400.pt"]
    s2_remote = [f"/content/r11_cd/run_s2/ema/{name}" for name in s2_picks if (S2_EMA_DIR / name).exists()]
    n_s3 = 16 - len(s2_remote)
    if len(soup_remote) <= n_s3:
        s3_remote = list(soup_remote)
    else:
        idxs = sorted({round(i * (len(soup_remote) - 1) / (n_s3 - 1)) for i in range(n_s3)})
        s3_remote = [soup_remote[i] for i in idxs]
    teachers_remote = s2_remote + s3_remote

    print(f"[P3-HOST] Soup members ({len(soup_remote)}): {postramp[0].name}..{postramp[-1].name}", flush=True)
    print(f"[P3-HOST] Distill student init: {Path(student_remote).name}", flush=True)
    print(f"[P3-HOST] Distill teachers ({len(teachers_remote)}): {[Path(x).name for x in teachers_remote]}", flush=True)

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
    spec_file = out_dir / "p3_spec.json"
    spec_file.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    drv_file = out_dir / "remote_p3.py"
    drv_file.write_text(REMOTE_P3, encoding="utf-8")

    cd_mod.exec_retry(args.session, "import os; os.makedirs('/content/r11_cd/p3_out', exist_ok=True); print('P3_DIR_OK', flush=True)\n")
    cd_mod.upload_retry(args.session, spec_file, "/content/r11_cd/p3_out/p3_spec.json")
    cd_mod.upload_retry(args.session, drv_file, "/content/r11_cd/p3_out/remote_p3.py")

    launch = (
        "import os, subprocess, sys\n"
        "for f in ('/content/r11_cd/p3_out/p3.done', '/content/r11_cd/p3_out/p3.log'):\n"
        "    if os.path.exists(f): os.remove(f)\n"
        "lf = open('/content/r11_cd/p3_out/p3.log', 'w', encoding='utf-8')\n"
        "p = subprocess.Popen([sys.executable, '-u', '/content/r11_cd/p3_out/remote_p3.py'], stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)\n"
        "print(f'P3_PID={p.pid}', flush=True)\n"
    )
    cd_mod.exec_retry(args.session, launch)

    printed = 0
    local_log = out_dir / "p3.log"
    local_done = out_dir / "p3.done"
    while True:
        time.sleep(15)
        if cd_mod.try_dl(args.session, "/content/r11_cd/p3_out/p3.log", local_log):
            lines = local_log.read_text(encoding="utf-8", errors="replace").splitlines()
            for ln in lines[printed:]:
                print(ln, flush=True)
            printed = len(lines)
        if cd_mod.try_dl(args.session, "/content/r11_cd/p3_out/p3.done", local_done):
            break

    cd_mod.try_dl(args.session, "/content/r11_cd/p3_out/p3_summary.json", out_dir / "p3_summary.json")
    for fname in ("soup_s3_postramp.pt", "student_s3_dr273_pool16.pt"):
        dst = out_dir / fname
        ok = cd_mod.try_dl(args.session, f"/content/r11_cd/p3_out/{fname}", dst, timeout=300)
        assert ok and dst.exists(), f"Failed downloading {fname}"
        print(f"[P3-HOST] Downloaded {fname} ({dst.stat().st_size/1e6:.1f} MB, sha={sha256_file(dst)[:16]})", flush=True)
    print("[P3-HOST] Prescription 3 COMPLETE — G4 kept ALIVE for Prescription 4 200-Seed Eval!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
