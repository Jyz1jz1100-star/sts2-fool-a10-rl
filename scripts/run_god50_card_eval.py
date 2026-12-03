"""God-50 Fool A10 (v0.114.0, Format-29) Video-Grade Card Telemetry Evaluator.

Runs ANY obs_format=29 checkpoint (pure greedy `sims=0` OR `Boss,Elite` 32-sim with optional
`--value-ckpts` EMA value ensemble) on the exact paired blind seed bank `FE11431000..FE11431199`
(`src/fool_card_eval/dual_seeds.py`), writing `dual200`-compatible + video-renderer telemetry:
  `<out>/<arm>/telemetry.jsonl` (atomic per-seed checkpointing + resume, 0 engine errors).

Strictly isolated from `runs/fool-v114-dual200-20261130/`, `reference/`, and `configs/active_native.json`.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fool_card_eval.common import DOTNET, GAME
from fool_card_eval.dual_seeds import seed_bank

DUAL200_STAGE = ROOT / "runs/fool-v114-dual200-20261130/format29"
OUT_DEFAULT = ROOT / "runs/fool-v114-god50-eval-20261203"
DLL_REL = Path("engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll")
VOCAB_REL = Path("engine/catalog/vocab.txt")
HOOK_REL = Path("hook/FoolTelemetryHook.dll")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def ensure_stage(stage: Path) -> None:
    """Create isolated copy of Format-29 engine + FoolTelemetryHook under `<out>/stage`."""
    marker = stage / ".god50_stage_ok"
    if marker.exists() and (stage / DLL_REL).exists() and (stage / HOOK_REL).exists():
        return
    stage.mkdir(parents=True, exist_ok=True)
    for sub in ("engine", "hook", "python", "tools"):
        src = DUAL200_STAGE / sub
        dst = stage / sub
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    # Configure runtimeconfig.json cleanly pointing to local stage & read-only game dir
    rc = stage / DLL_REL.with_suffix(".runtimeconfig.json")
    cfg = json.loads(rc.read_text(encoding="utf-8"))
    props = cfg.setdefault("runtimeOptions", {}).setdefault("configProperties", {})
    props.update(
        Sts2GameDir=str(GAME),
        Sts2Vocab=str(stage / VOCAB_REL),
        Sts2NoDownsideRelics=str(stage / VOCAB_REL.with_name("no_downside_relics.txt")),
    )
    rc.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # Instrument `tools/future/run_search.py` in our isolated stage with 4 read-only capture hooks
    rs_path = stage / "tools/future/run_search.py"
    src_txt = rs_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    repls = [
        (
            '        self.cur_key = ("run", seed)\n',
            '        if getattr(self, "capture", None) is not None:\n'
            '            self.capture.request = {**base, "labels": False}\n'
            '        self.cur_key = ("run", seed)\n',
        ),
        (
            '                res = self.search(base, hist, root, p, dec_seed)\n',
            '                if getattr(self, "capture", None) is not None:\n'
            '                    self.capture.search(room, self.a.sims, bool(in_fight))\n'
            '                res = self.search(base, hist, root, p, dec_seed)\n',
        ),
        (
            '            hist.append(act)\n',
            '            if getattr(self, "capture", None) is not None:\n'
            '                self.capture.before(o, act, nsteps)\n'
            '            hist.append(act)\n',
        ),
        (
            '        out = {"seed": seed,',
            '        if getattr(self, "capture", None) is not None:\n'
            '            self.capture.terminal = o\n'
            '        out = {"seed": seed,',
        ),
    ]
    for old, new in repls:
        assert src_txt.count(old) == 1, f"Hook anchor count != 1 for: {old!r}"
        src_txt = src_txt.replace(old, new, 1)
    rs_path.write_text(src_txt, encoding="utf-8")
    marker.write_text("ok\n", encoding="utf-8")


def deck_from_frame(obs, names):
    from sts2env.protocol import TokenKind, Zone
    return [
        dict(card_id=names[int(tok[1])].removeprefix("CARD."), upgrade=int(obs.tok_feats[i, 3]))
        for i, tok in enumerate(obs.tok_ints)
        if tok[0] == TokenKind.CARD and tok[2] == Zone.DECK and int(tok[1]) > 1
    ]


class LiveCapture:
    """Read-only live telemetry capture compatible with dual200 + video renderer."""

    def __init__(self, names: list[str], sims: int):
        from fool_card_eval.runtime import CombatCounts, RunSummary
        self.names = names
        self.sims = sims
        self.request = None
        self.terminal = None
        self.summary = RunSummary()
        self.counters = CombatCounts()
        self.tape: list[int] = []
        self.carried: set[str] = set()
        self.pending_shop = None
        self.terminal_deck = None
        self.roots: Counter = Counter()
        self.last_live_combat: dict[int, dict] = {}

    def search(self, room, sims, in_fight):
        if in_fight and sims > 0:
            self.roots[room] += 1

    def _note_live_combat(self, obs):
        from fool_card_eval.runtime import meta
        if obs.in_combat and int(obs.hp) > 0:
            fl = int(obs.floor)
            self.last_live_combat[fl] = dict(
                floor=fl,
                act=int(obs.act) + 1,
                hp=int(obs.hp),
                max_hp=int(obs.max_hp),
                room_type=meta(obs).get("room", "Combat"),
            )

    def visit(self, obs):
        from fool_card_eval.runtime import meta
        data = meta(obs)
        self._note_live_combat(obs)
        self.summary.visit(obs)
        self.counters.visit(obs)
        if self.pending_shop is not None or not obs.in_combat or obs.done:
            deck = data["deck"] if "deck" in data else deck_from_frame(obs, self.names)
            self.carried.update(c["card_id"] for c in deck)
            if self.pending_shop is not None:
                row, previous = self.pending_shop
                card = row["pick"]
                if sum(c["card_id"] == card for c in deck) > previous:
                    self.summary.picks[row["act"], card] += 1
                    self.summary.choice_trace.append(row)
                self.pending_shop = None
            if obs.done:
                self.terminal_deck = data.get("deck") or deck

    def before(self, obs, action: int, step: int):
        from fool_card_eval.runtime import candidates, meta
        from sts2env.protocol import ActionKind, DecisionKind
        self.visit(obs)
        self.tape.append(int(action))
        if obs.decision == DecisionKind.CARD_REWARD:
            self.summary.reward(obs, action, actions=candidates(self, obs))
        elif obs.decision == DecisionKind.REWARDS and obs.header[30]:
            self.summary.reward(obs, action, groups=meta(obs).get("reward_groups", ()))
        elif obs.decision == DecisionKind.SHOP:
            self.summary.shop(obs)
            if int(obs.cand_ints[action, 0]) == ActionKind.BUY:
                card = candidates(self, obs)[action].get("card_id")
                act = int(obs.act) + 1
                if card and (act, card) in self.summary.offers:
                    before = sum(c["card_id"] == card for c in meta(obs)["deck"])
                    self.pending_shop = (
                        dict(floor=int(obs.floor), act=act, source="shop", options=[], pick=card, action="BUY"),
                        before,
                    )

    def finish(self) -> dict:
        from fool_card_eval.runtime import InvalidState, outcome, timestamp
        if self.terminal is None:
            raise InvalidState("Missing terminal frame")
        self.visit(self.terminal)
        result = outcome(self.terminal, len(self.tape))
        self.summary.finish(self.terminal, result)
        if result["status"] != "complete" or not self.terminal_deck:
            raise InvalidState(f"Invalid terminal or final_deck: {result}")
        result["cause_of_death"] = None if result["won"] else result.get("terminal_encounter")

        floor_trace = list(self.summary.floors.values())
        render_trace = [dict(x) for x in floor_trace]
        if result["won"] and result["hp"] == 0:
            last_live = self.last_live_combat.get(result["floor"])
            if last_live is not None and render_trace:
                render_trace[-1] = dict(last_live)
        elif result["won"] and render_trace and render_trace[-1]["hp"] == 0:
            last_live = self.last_live_combat.get(result["floor"])
            if last_live is not None:
                render_trace[-1] = dict(last_live)

        exported = self.summary.export()
        return dict(
            schema=3,
            record="telemetry",
            source="natural",
            request=self.request,
            result=result,
            no_sl=True,
            compact_telemetry=True,
            final_deck=self.terminal_deck,
            carried_cards=sorted(self.carried),
            tape=self.tape,
            floor_trace=floor_trace,
            render_floor_trace=render_trace,
            choice_trace=self.summary.choice_trace,
            reward_decisions=self.summary.choice_trace,
            **exported,
            combat_counts=self.counters.export(compact=True),
            completed_at=timestamp(),
        )


def atomic_write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run_worker(args: argparse.Namespace) -> int:
    stage = Path(args.stage).resolve()
    arm_dir = Path(args.arm_dir).resolve()
    seeds_dir = arm_dir / "seeds"
    seeds_dir.mkdir(parents=True, exist_ok=True)
    eng_dir = arm_dir / f"worker_sh{args.shard_idx}"
    eng_dir.mkdir(parents=True, exist_ok=True)
    user_dir = eng_dir / "engine-user"
    user_dir.mkdir(exist_ok=True)

    os.environ.update({
        "PYTHONPATH": f"{stage / 'python'};{stage / 'tools'};{stage / 'tools/future'}",
        "DOTNET_EXE": str(DOTNET),
        "DOTNET_ROOT": str(DOTNET.parent),
        "STS2_GAME_DIR": str(GAME),
        "STS2_ENGINE": "csharp",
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
        "FOOL_EVAL_ENGINE_USER": str(user_dir),
        "DOTNET_CLI_HOME": str(user_dir),
        "TEMP": str(user_dir),
        "TMP": str(user_dir),
    })

    import torch
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    os.chdir(str(stage))
    for p in (stage / "python", stage / "tools", stage / "tools/future"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import sts2env.env as env_mod
    env_mod.DOTNET = DOTNET
    import run_search
    import boss_pimc

    seeds = json.loads(Path(args.seeds_file).read_text(encoding="utf-8"))
    todo = [s for s in seeds if not (seeds_dir / f"{s}.json").exists()]
    if not todo:
        print(f"[{args.arm}-S{args.shard_idx}] SKIP (all {len(seeds)} seeds done)", flush=True)
        return 0

    ckpt = Path(args.ckpt).resolve()
    ckpt_sha = sha256_file(ckpt)
    names = (stage / VOCAB_REL).read_text(encoding="utf-8").splitlines()
    dll = stage / DLL_REL
    hook = stage / HOOK_REL
    req_extra = {"obs_format": 29, "loop_cut": True, "stall_turns": 20}

    # For sims=0 we only need 1 dummy proc (never called because in_fight=False), so procs=1!
    eff_procs = 1 if args.sims == 0 else args.procs
    tmp_s = eng_dir / "seeds.json"
    tmp_s.write_text(json.dumps(todo), encoding="utf-8")

    argv = [
        "--seeds", str(tmp_s),
        "--runs", str(len(todo)),
        "--ckpt", str(ckpt),
        "--out", str(eng_dir),
        "--character", "FOOL",
        "--rooms", "Boss,Elite",
        "--sims", str(args.sims),
        "--procs", str(eff_procs),
        "--policy-seed", "0",
        "--device", "cuda",
        "--dll", str(dll),
        "--req-extra", json.dumps(req_extra),
    ]
    rargs = run_search.parse(argv)
    rargs.k_shard = 0
    rargs.room_set = set(rargs.rooms.split(","))
    rargs.act_set = None
    rargs.req_extra_d = dict(req_extra)
    rargs.all_rooms = False
    if args.value_ckpts:
        rargs.value_ckpts = args.value_ckpts

    native_proc = env_mod._Process
    pids: list[int] = []

    def spawn_with_hook(dll_p, log_p):
        is_primary = len(pids) == 0
        with patch.dict(os.environ, {
            "DOTNET_STARTUP_HOOKS": str(hook),
            "FOOL_EVAL_CAPTURE": "1" if is_primary else "0",
        }):
            child = native_proc(dll_p, log_p)
        pids.append(child.p.pid)
        return child

    def build_runner():
        pids.clear()
        with patch.dict(boss_pimc.EXTRA, {"obs_format": 29}), patch.object(env_mod, "_Process", spawn_with_hook):
            rn = run_search.RunTreeRunner(rargs)
        assert rn.ev.strip_priv is True, "strip_priv MUST be True"
        assert not torch.backends.cuda.matmul.allow_tf32
        assert {p.dtype for p in rn.ev.net.parameters()} == {torch.float32}
        return rn

    runner = build_runner()
    net = runner.ev.net
    vlist = [Path(x).name for x in args.value_ckpts.split(",") if x.strip()] if args.value_ckpts else []
    identity = dict(
        game_version="v0.114.0",
        observation_format=29,
        native_vocab_size=len(names),
        model_vocab_size=net.cfg.vocab_size,
        future_head=net.cfg.future_head,
        recycle=net.cfg.recycle,
        hl_detach=net.cfg.hl_detach,
        checkpoint=ckpt.relative_to(ROOT).as_posix() if ckpt.is_relative_to(ROOT) else str(ckpt),
        checkpoint_sha256=ckpt_sha,
        checkpoint_version=int(runner.version),
        value_ckpts=vlist,
        policy=f"v29-fp32-{'greedy' if args.sims == 0 else f'boss-elite-{args.sims}sim'}{'-vens4' if vlist else ''}",
        device="cuda",
        rooms=["Boss", "Elite"],
        sims=args.sims,
        search_workers=eff_procs if args.sims > 0 else 0,
        policy_seed=0,
        llm="off",
        strip_priv=True,
    )

    t0 = time.monotonic()
    done_local = 0
    wins_local = 0
    try:
        for seed in todo:
            for attempt in range(3):
                capture = LiveCapture(names, args.sims)
                runner.acc = {}
                runner.a.sims = args.sims
                runner.capture = capture
                ts = time.perf_counter()
                try:
                    with torch.autocast(device_type="cuda", enabled=False):
                        raw = runner.play_run(seed)
                    elapsed = round(time.perf_counter() - ts, 4)
                    tree = {k: int(runner.acc.get(k, 0)) for k in ("sims", "evals", "term", "err", "nodes", "chance", "roll")}
                    if raw.get("err") is not None or raw.get("stuck") or tree["err"]:
                        raise RuntimeError(f"Engine/tree error on {seed}: raw_err={raw.get('err')} stuck={raw.get('stuck')} tree_err={tree['err']}")
                    row = capture.finish()
                    row.update(
                        seed=seed,
                        arm=args.arm,
                        identity=identity,
                        elapsed_seconds=elapsed,
                        search=dict(
                            tree=tree,
                            seconds=raw.get("s_search", 0.0),
                            macro=raw.get("macro", {}).get("searches", 0),
                            llm=0,
                            roots_by_room=dict(capture.roots),
                            budget_per_root=args.sims,
                            searches=int(raw.get("searches", 0)),
                            changed=int(raw.get("changed", 0)),
                        ),
                    )
                    atomic_write_json(seeds_dir / f"{seed}.json", row)
                    done_local += 1
                    wins_local += int(bool(row["result"]["won"]))
                    break
                except Exception as exc:
                    print(f"[{args.arm}-S{args.shard_idx}] RETRY {attempt+1}/3 on {seed}: {exc}", flush=True)
                    try:
                        runner.close()
                    except Exception:
                        pass
                    if attempt == 2:
                        raise
                    runner = build_runner()
            if done_local % 5 == 0 or done_local == len(todo):
                dt = time.monotonic() - t0
                print(
                    f"[{args.arm}-S{args.shard_idx}] {done_local:2d}/{len(todo)} "
                    f"cum={wins_local}/{done_local} ({100*wins_local/done_local:.1f}%) "
                    f"[{dt:.1f}s, {dt/done_local:.1f}s/game]",
                    flush=True,
                )
    finally:
        try:
            runner.close()
        except Exception:
            pass
    return 0


def sample_hw() -> dict:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu",
             "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip().splitlines()[0]
        g, gm, vram, pw, temp = [float(x.strip()) for x in out.split(",")]
        return dict(gpu_pct=g, mem_bw_pct=gm, vram_mib=vram, power_w=pw, temp_c=temp)
    except Exception:
        return {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--arm", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--value-ckpts", default="")
    ap.add_argument("--sims", type=int, default=32)
    ap.add_argument("--shards", type=int, default=8)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--limit", type=int, default=200, help="Number of FE11431000.. seeds (use 4-8 for roofline probe)")
    ap.add_argument("--seed-start", type=int, default=31000)
    # Internal worker flags
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--stage", default="")
    ap.add_argument("--arm-dir", default="")
    ap.add_argument("--seeds-file", default="")
    ap.add_argument("--shard-idx", type=int, default=0)
    args = ap.parse_args()

    if args.worker:
        return run_worker(args)

    out_root = Path(args.out).resolve()
    stage = out_root / "stage"
    ensure_stage(stage)

    seeds = seed_bank(args.seed_start, args.limit)
    arm_dir = out_root / args.arm
    seeds_dir = arm_dir / "seeds"
    seeds_dir.mkdir(parents=True, exist_ok=True)

    already = sum(1 for s in seeds if (seeds_dir / f"{s}.json").exists())
    print(
        f"[GOD50-EVAL] arm={args.arm} seeds={len(seeds)} ({already} done) | "
        f"sims={args.sims} shards={args.shards} procs={args.procs} | ckpt={Path(args.ckpt).name} "
        f"vens={len([x for x in args.value_ckpts.split(',') if x.strip()])}",
        flush=True,
    )

    t0 = time.monotonic()
    hw_samples = []
    abs_vckpts = ",".join(str(Path(x.strip()).resolve()) for x in args.value_ckpts.split(",") if x.strip())
    if already < len(seeds):
        env = os.environ.copy()
        env["NVIDIA_TF32_OVERRIDE"] = "0"
        ps = []
        n_sh = min(args.shards, len(seeds))
        for sh in range(n_sh):
            sh_seeds = seeds[sh::n_sh]
            if not sh_seeds:
                continue
            sf = arm_dir / f"_in_sh{sh}.json"
            sf.write_text(json.dumps(sh_seeds), encoding="utf-8")
            cmd = [
                sys.executable, "-u", "-B", "-X", "utf8", str(Path(__file__).resolve()),
                "--worker", "--stage", str(stage), "--arm-dir", str(arm_dir),
                "--arm", args.arm, "--ckpt", str(Path(args.ckpt).resolve()),
                "--value-ckpts", abs_vckpts, "--sims", str(args.sims),
                "--procs", str(args.procs), "--seeds-file", str(sf), "--shard-idx", str(sh),
            ]
            ps.append(subprocess.Popen(cmd, env=env))
        while any(p.poll() is None for p in ps):
            time.sleep(5)
            hw = sample_hw()
            if hw:
                hw_samples.append(hw)
        for p in ps:
            rc = p.wait()
            assert rc == 0, f"Worker failed rc={rc}"

    # Assemble strictly ordered telemetry.jsonl
    rows = []
    for s in seeds:
        sp = seeds_dir / f"{s}.json"
        assert sp.exists(), f"Missing completed seed {s}"
        rows.append(json.loads(sp.read_text(encoding="utf-8")))
    telem_path = arm_dir / "telemetry.jsonl"
    tmp_t = telem_path.with_suffix(".tmp")
    tmp_t.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    os.replace(tmp_t, telem_path)

    dt = time.monotonic() - t0
    wins = sum(1 for r in rows if r["result"]["won"])
    fl = statistics.mean(r["result"]["floor"] for r in rows)
    f48 = sum(1 for r in rows if r["result"]["floor"] >= 48)
    f49 = sum(1 for r in rows if r["result"]["floor"] >= 49)
    hw_summary = {}
    if hw_samples:
        hw_summary = {
            "gpu_pct_avg": round(statistics.mean(h["gpu_pct"] for h in hw_samples), 1),
            "vram_mib_peak": round(max(h["vram_mib"] for h in hw_samples), 0),
            "power_w_avg": round(statistics.mean(h["power_w"] for h in hw_samples), 1),
            "temp_c_peak": round(max(h["temp_c"] for h in hw_samples), 1),
        }
    meta_out = dict(
        arm=args.arm, seeds=len(rows), wins=wins, win_rate=round(wins / len(rows), 4),
        mean_floor=round(fl, 2), f48_entries=f48, f49_entries=f49,
        elapsed_s=round(dt, 1), games_per_min=round(len(rows) / max(dt / 60.0, 1e-6), 2),
        hw=hw_summary, telemetry=str(telem_path),
    )
    (arm_dir / "summary.json").write_text(json.dumps(meta_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[GOD50-DONE] {json.dumps(meta_out, ensure_ascii=False)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
