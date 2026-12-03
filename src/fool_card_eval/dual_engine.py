"""Pin the published v25260 evaluator and add read-only live-run telemetry."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
from collections import Counter
from contextlib import ExitStack
from unittest.mock import patch

from .common import DOTNET, GAME, ROOT, digest, read_json, write_json
from .runtime import CombatCounts, InvalidState, RunSummary, candidates, meta, outcome, timestamp

ARCHIVE = ROOT / "runs/fool-v114-r9-colab-20261128/static_payload_v29.tar.gz"
HISTORY = ROOT / "runs/fool-v114-distill-f29-eval-20261129"
MODEL = ROOT / "runs/fool-v114-distill-f29-20261129/student_v114_f29_multihead.pt"
HYBRID = ROOT / "src/fool_hybrid_research/hybrid_runner.py"
BASELINE = ROOT / "runs/fool-v114-baseline-20261125/evaluate.py"
DLL = Path("engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll")
VOCAB = Path("engine/catalog/vocab.txt")
HOOK = Path("hook/FoolTelemetryHook.dll")
ARCHIVE_HASH = "407e061f975214302323c7223bdbb9312d3d0bc586aa89f23aefb623745ade34"
DLL_HASH = "10ce55145a6a7ce89b781a50503f2d5c22f80df2fe8485cd27939c959de6c42a"
MODEL_HASH = "a3ee9bcf5d27b048dbe40566e067604568e4a409a5c0b83cd7dfbb1cbf2ebd42"
VOCAB_HASH = "f11d26d6589a369ecf52f00d69521f3cc302df152afb0f18588322ad6ce1161a"
ROOMS = ("Boss", "Elite")


def checked(path, sha):
    if digest(path) != sha:
        raise ValueError(f"Fingerprint mismatch: {path}")


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Archived evaluator instrumentation changed at {old!r}")
    return source.replace(old, new)


def stage_engine(stage):
    stage.mkdir(parents=True, exist_ok=True)
    receipt = stage / "engine_receipt.json"
    if receipt.exists():
        for name, sha in read_json(receipt)["files"].items():
            checked(stage / name, sha)
        return
    checked(ARCHIVE, ARCHIVE_HASH)
    checked(MODEL, MODEL_HASH)
    manifest = read_json(HISTORY / "manifest.json")["sha256"]
    checked(BASELINE, manifest[BASELINE.relative_to(ROOT).as_posix()])
    frozen_source = HYBRID.read_text(encoding="utf-8")
    frozen_source = replace_once(frozen_source, 'ROOT / "vendor" / "alphadefect-public-ref"', 'ROOT')
    frozen_source = replace_once(frozen_source, 'from fool_llm_macro.client import ResponsesClient  # noqa: E402',
                                 'ResponsesClient = None')
    if hashlib.sha256(frozen_source.encode()).hexdigest() != manifest[HYBRID.relative_to(ROOT).as_posix()]:
        raise ValueError("Published v25260 runner fingerprint mismatch")
    selected = set()
    with tarfile.open(ARCHIVE) as archive:
        for entry in archive:
            path = Path(entry.name)
            if (not entry.isfile() or path.is_absolute() or any(part.startswith('.') for part in path.parts)
                    or re.search(r"(?:^|[./_-])(?:tokens?|secrets?|credentials?|keys?|auth)(?:[./_-]|$)",
                                 entry.name, re.I)):
                continue
            if entry.name.startswith(("python/", "tools/", "engine/catalog/", DLL.parent.as_posix() + "/")) or (
                    entry.name in {"engine/game_version.txt", "LICENSE"}):
                archive.extract(entry, stage, filter="data")
                selected.add(path)
    checked(stage / DLL, DLL_HASH)
    checked(stage / VOCAB, VOCAB_HASH)
    checked(GAME / "sts2.dll", manifest["game/sts2.dll"])
    runtime_path = stage / DLL.with_suffix(".runtimeconfig.json")
    checked(runtime_path, manifest[DLL.with_suffix(".runtimeconfig.json").as_posix()])
    config = read_json(runtime_path)
    props = config["runtimeOptions"]["configProperties"]
    props.update(Sts2GameDir=str(GAME), Sts2Vocab=str(stage / VOCAB),
                 Sts2NoDownsideRelics=str(stage / VOCAB.with_name("no_downside_relics.txt")))
    runtime_path.write_text(json.dumps(config), encoding="utf-8")
    if read_json(runtime_path) != config:
        raise ValueError("Runtime configuration read-back differs")
    source_path = stage / HYBRID.relative_to(ROOT)
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_bytes(frozen_source.encode())
    selected.add(source_path.relative_to(stage))
    obj = (stage / "obj").as_posix() + "/"
    project = Path(__file__).parent / "format29/FoolTelemetryHook.csproj"
    cmd = [str(DOTNET), "build", str(project), "-c", "Release", "-m:1", "-o", str(stage / HOOK.parent),
           f"-p:FrozenEngine={stage / DLL}", f"-p:BaseIntermediateOutputPath={obj}",
           f"-p:MSBuildProjectExtensionsPath={obj}", "-p:UseSharedCompilation=false"]
    with (stage / "build.log").open("a", encoding="utf-8") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120,
                       env=dict(os.environ, DOTNET_CLI_HOME=str(stage), DOTNET_CLI_TELEMETRY_OPTOUT="1"))
    selected.add(HOOK)
    write_json(receipt, dict(files={p.as_posix(): digest(stage / p) for p in sorted(selected)},
                             static_sha256=ARCHIVE_HASH, original_dll_sha256=DLL_HASH,
                             original_runtimeconfig_sha256=manifest[DLL.with_suffix(".runtimeconfig.json").as_posix()]))


def prepare_torch(device):
    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import torch

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device == "cuda":
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Expected one visible CUDA device")
        torch.cuda.set_device(0)
        torch.cuda.set_per_process_memory_fraction(0.25, device=0)
    return torch


def load_runner(stage):
    import importlib.util

    spec = importlib.util.spec_from_file_location("dual_archived_baseline", BASELINE)
    baseline = importlib.util.module_from_spec(spec)
    with patch.dict(os.environ):
        spec.loader.exec_module(baseline)
    source = stage / HYBRID.relative_to(ROOT)
    # Reuse the published baseline's terminal instrumentation verbatim. The extra
    # callbacks observe only the committed engine, after the policy has decided.
    with patch.object(baseline, "ROOT", stage), patch.object(baseline, "compile", create=True) as compile_hook:
        def instrument(code, filename, mode):
            code = replace_once(code, '        self.cur_key = ("run", seed)\n',
                                '        self.capture.request = {**base, "labels": use_labels}\n'
                                '        self.cur_key = ("run", seed)\n')
            code = replace_once(code, '            hist.append(act)\n',
                                '            self.capture.before(o, act, nsteps)\n            hist.append(act)\n')
            code = replace_once(code, '                res = self.search(base, hist, root, p, dec_seed)\n',
                                '                self.capture.search(room, self.a.sims, bool(in_fight))\n'
                                '                res = self.search(base, hist, root, p, dec_seed)\n')
            code = replace_once(code, '        out = {\n', '        self.capture.terminal = o\n        out = {\n')
            return compile(code, filename, mode)

        compile_hook.side_effect = instrument
        runner = baseline.instrumented_runner()
    return runner


def deck_from_frame(obs, names):
    from sts2env.protocol import TokenKind, Zone

    return [dict(card_id=names[int(token[1])].removeprefix("CARD."), upgrade=int(obs.tok_feats[i, 3]))
            for i, token in enumerate(obs.tok_ints) if token[0] == TokenKind.CARD
            and token[2] == Zone.DECK and int(token[1]) > 1]


class SearchCapture:
    def __init__(self, names, guard):
        self.names = names
        self.guard = guard
        self.request = self.terminal = None
        self.summary = RunSummary()
        self.counters = CombatCounts()
        self.tape, self.carried = [], set()
        self.pending_shop = None
        self.terminal_deck = None
        self.roots = Counter()

    def search(self, room, sims, in_fight):
        if room not in ROOMS or sims != 32 or not in_fight:
            raise InvalidState(f"Unexpected live search: {room}, sims={sims}, combat={in_fight}")
        self.roots[room] += 1

    def visit(self, obs):
        data = meta(obs)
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
                self.terminal_deck = data.get("deck")

    def before(self, obs, action, step):
        from sts2env.protocol import ActionKind, DecisionKind

        if step % 32 == 0:
            self.guard.check()
        self.visit(obs)
        self.tape.append(action)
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
                    self.pending_shop = (dict(floor=int(obs.floor), act=act, source="shop", options=[],
                                              pick=card, action="BUY"), before)

    def finish(self):
        if self.terminal is None:
            raise InvalidState("Missing primary native terminal frame")
        self.visit(self.terminal)
        result = outcome(self.terminal, len(self.tape))
        self.summary.finish(self.terminal, result)
        if result["status"] != "complete" or not self.terminal_deck:
            raise InvalidState(f"Native terminal or final deck invalid: {result}")
        return dict(schema=3, record="telemetry", source="natural", request=self.request, result=result,
                    no_sl=True, compact_telemetry=True, final_deck=self.terminal_deck,
                    carried_cards=sorted(self.carried), tape=self.tape, floor_trace=list(self.summary.floors.values()),
                    choice_trace=self.summary.choice_trace, **self.summary.export(),
                    combat_counts=self.counters.export(compact=True), completed_at=timestamp())


class Format29Runtime:
    def __init__(self, stage, folder, guard, device="cuda", capture=True):
        self.stage, self.folder, self.guard, self.device = stage, folder, guard, device
        self.capture = capture
        self.stack = ExitStack()

    def __enter__(self):
        try:
            return self.start()
        except BaseException:
            self.stack.close()
            raise

    def __exit__(self, *exc):
        self.stack.close()

    def start(self):
        stage, folder = self.stage, self.folder
        user = folder / "engine-user"
        user.mkdir(exist_ok=True)
        os.environ.update(DOTNET_EXE=str(DOTNET), DOTNET_ROOT=str(DOTNET.parent), STS2_GAME_DIR=str(GAME),
                          STS2_ENGINE="csharp", DOTNET_PROCESSOR_COUNT="1", DOTNET_CLI_TELEMETRY_OPTOUT="1",
                          DOTNET_GCTotalPhysicalMemory="80000000", DOTNET_GCHeapHardLimit="40000000",
                          OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUTF8="1",
                          FOOL_EVAL_ENGINE_USER=str(user), DOTNET_CLI_HOME=str(user), TEMP=str(user), TMP=str(user),
                          TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
        torch = prepare_torch(self.device)
        runner = load_runner(stage)
        from sts2env import env
        from sts2rl.catalog import Catalog

        if not Path(env.__file__).is_relative_to(stage):
            raise InvalidState("Staged Format-29 Python protocol was bypassed")
        if env.DOTNET != DOTNET:
            raise InvalidState("Archived native subprocess executable changed")
        for label in ("run_search", "boss_pimc"):
            if not Path(runner[label].__file__).is_relative_to(stage):
                raise InvalidState(f"Unpinned {label} loaded")
        catalog = Catalog()
        self.names = (stage / VOCAB).read_text(encoding="utf-8").splitlines()
        if catalog.version != "v0.114.0" or catalog.vocab != self.names or len(self.names) != 2559:
            raise InvalidState("Archived Format-29 vocabulary mismatch")
        argv = ["--seeds", "unused", "--ckpt", str(MODEL), "--out", str(folder), "--dll", str(stage / DLL),
                "--character", "FOOL", "--rooms", ",".join(ROOMS), "--sims", "32", "--procs", "4",
                "--device", self.device, "--llm-mode", "off", "--req-extra", '{"obs_format":29}']
        with patch.object(sys, "argv", [__file__, *argv]):
            args = runner["parse_args"]()
        if (args.sims, args.procs, args.policy_seed, args.room_set, args.net_mode) != (32, 4, 0, set(ROOMS), "run"):
            raise InvalidState("Published search settings differ")
        if (not args.warm or not args.reseed_rewards or args.worlds != "clone" or args.llm_mode != "off"
                or args.oracle or args.ema or args.infer or args.no_search or args.macro_sims or args.adaptive_boss_sims):
            raise InvalidState("Published search controls differ")
        native_process = env._Process
        pids = []

        def spawn(dll, log):
            with patch.dict(os.environ, {"DOTNET_STARTUP_HOOKS": str(stage / HOOK),
                                        "FOOL_EVAL_CAPTURE": "1" if not pids and self.capture else "0"}):
                child = native_process(dll, log)
            pids.append(child.p.pid)
            self.guard.set_engines(pids)
            return child

        self.guard.check(startup=True)
        with patch.dict(runner["boss_pimc"].EXTRA, {"obs_format": 29}), patch.object(env, "_Process", spawn):
            self.evaluator = runner["HybridRunTreeRunner"](args)
        self.stack.callback(self.evaluator.close)
        net = self.evaluator.net
        if (self.evaluator.version != 25260 or not net.cfg.obs_v29 or not net.cfg.hl_detach or not net.cfg.recycle
                or not self.evaluator.ev.strip_priv or {p.dtype for p in net.parameters()} != {torch.float32}
                or {p.device.type for p in net.parameters()} != {self.device} or len(pids) != 5):
            raise InvalidState("Published Format-29 model or engine configuration differs")
        self.identity = dict(game_version="v0.114.0", game_commit="a7b9a9c0", game_sha256=digest(GAME / "sts2.dll"),
                             engine_sha256=DLL_HASH, vocab_sha256=VOCAB_HASH, observation_format=29,
                             native_vocab_size=2559, model_vocab_size=net.cfg.vocab_size,
                             future_head=net.cfg.future_head, recycle=net.cfg.recycle,
                             engine=(stage / DLL).relative_to(ROOT).as_posix(),
                             checkpoint=MODEL.relative_to(ROOT).as_posix(), checkpoint_sha256=MODEL_HASH,
                             checkpoint_version=25260, weight_source="f29_multihead_distill", weight_key="state",
                             policy="v29-fp32-boss-elite-32sim", device=self.device, rooms=list(ROOMS), sims=32,
                             search_workers=4, policy_seed=0, llm="off", strip_priv=True, reseed_rewards=True,
                             engine_log=str(folder / "engine_s0.log"), telemetry_hook_sha256=digest(stage / HOOK))
        return self

    def raw_play(self, seed, capture):
        from time import perf_counter

        start = perf_counter()
        runner = self.evaluator
        runner.acc = {}
        runner.capture = capture
        with runner.torch.autocast(device_type=self.device, enabled=False):
            raw = runner.play_run(seed)
        tree = {key: int(runner.acc.get(key, 0)) for key in ("sims", "evals", "term", "err", "nodes", "chance", "roll")}
        if (raw["err"] is not None or not raw["terminal_done"] or raw["terminal_stuck"]
                or raw["terminal_obs_format"] != 29 or tree["err"] or raw["llm"]["calls"] or raw["macro"]["searches"]):
            raise InvalidState(f"Invalid committed native terminal or search: {raw}, tree={tree}")
        return raw, tree, round(perf_counter() - start, 4)

    def play(self, seed):
        capture = SearchCapture(self.names, self.guard)
        raw, tree, elapsed = self.raw_play(seed, capture)
        row = capture.finish()
        row.update(seed=seed, identity=self.identity, elapsed_seconds=elapsed,
                   search=dict(tree=tree, seconds=raw["tsearch"], macro=raw["macro"]["searches"],
                               llm=raw["llm"]["calls"], roots_by_room=dict(capture.roots), budget_per_root=32))
        return row
