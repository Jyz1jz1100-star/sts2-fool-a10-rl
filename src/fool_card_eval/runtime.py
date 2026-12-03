"""CPU policy inference and one native worker, with append-only run evidence."""

from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import os
import time

from .common import (GAME, GAME_COMMIT, ROOT, VERSION, VOCAB, ResourceLimit, bind_r3, card_id, digest, input_path,
                     native_env, signature, vocab, write_row)

MAX_STEPS = 6000


class InvalidState(RuntimeError):
    pass


def run_request(seed, obs_format=27, no_sl=False):
    return dict(op="reset", mode="run", character="FOOL", ascension=10, seed=seed, obs_format=obs_format,
                route_summary=True, labels=True, loop_cut=not no_sl, stall_turns=0 if no_sl else 20)


def combat_request(spec, obs_format=27):
    return dict(op="reset", mode="combat", spec=spec, obs_format=obs_format, labels=True,
                loop_cut=True, stall_turns=20)


def checkpoint_policy(blob, native_vocab_size):
    """Read trainer exports, including archived sf_x stored under the state key."""
    config = blob.get("config") or {}
    model = dict(config.get("model") or {})
    states = {key: blob[key] for key in ("sf_x", "ema", "state", "model")
              if isinstance(blob.get(key), Mapping) and blob[key]}
    key = next((k for k in states if k in ("sf_x", "ema")), None)
    key = key or next((k for k in ("state", "model") if k in states), None)
    if key is None:
        raise ValueError("Checkpoint has no policy weights")
    state = states[key]
    if key == "ema":
        # Some EMA exports average parameters only. Preserve model buffers.
        state = {**states.get("state", states.get("model", {})), **state}
    source = (blob.get("weight_source") or key) if key in {"state", "model"} else key

    fmt = blob.get("obs_format", 29 if model.get("obs_v29") or "feat_v29.weight" in state else 27)
    if (fmt not in (27, 29) or model.get("obs_v29", fmt == 29) != (fmt == 29)
            or model.get("obs_v27", True) is not True):
        raise ValueError(f"Inconsistent or unsupported checkpoint observation format {fmt}")
    model.update(obs_v27=True, obs_v29=fmt == 29)
    for field, prefix in (("future_head", "fh_"), ("recycle", "rcy_")):
        present = any(k.startswith(prefix) for k in state)
        if model.setdefault(field, present) != present:
            raise ValueError(f"Checkpoint {field} disagrees with its weights")

    embedding_rows = state["id_emb.weight"].shape[0]
    capacity = model.setdefault("vocab_size", embedding_rows)
    if (capacity != embedding_rows or capacity not in (2559, 4096) or native_vocab_size > capacity
            or blob.get("vocab_n", native_vocab_size) not in {native_vocab_size, capacity}):
        raise ValueError("Checkpoint embedding capacity or native vocabulary is incompatible")
    return fmt, model, state, key, source


def frame_hash(obs):
    h = hashlib.sha256()
    # The upstream wins and missing-ID diagnostics accumulate across resets.
    # R3 inference does not use them or protocol step accounting.
    header = obs.header.copy()
    header[12:15] = 0
    for array in (header, obs.tok_ints, obs.tok_feats, obs.tok_priv, obs.cand_ints, obs.cand_feats):
        h.update(array.tobytes())
    h.update(json.dumps(obs.labels, ensure_ascii=False).encode("utf-8"))
    return h.hexdigest()


def meta(obs):
    return obs.extra["fool_eval"]


def outcome(obs, length):
    result = dict(act=int(obs.act) + 1, floor=int(obs.floor), hp=int(obs.hp), max_hp=int(obs.max_hp),
                  steps=length, terminal_context=meta(obs)["context"], won=None)
    if obs.stuck:
        result.update(status="engine_error", error=f"stuck: {meta(obs)['context']}")
    elif not obs.done:
        result.update(status="step_limit" if length >= MAX_STEPS else "engine_error",
                      error="step limit" if length >= MAX_STEPS else "missing legal actions")
    elif "无进展" in meta(obs)["context"]:
        result.update(status="policy_cutoff", error="engine configured stall cutoff")
    else:
        result.update(status="complete", won=bool(obs.victory))
    return result


class Runtime:
    def __init__(self, out, dll, checkpoint, monitor, search=False, worker=None, workers=1):
        self.out = out
        self.dll = dll
        self.checkpoint = input_path(checkpoint, ".pt")
        self.monitor = monitor
        self.search = search
        self.worker = worker
        self.workers = workers
        self.names = vocab()
        self.stack = ExitStack()
        self.last_frame = None

    def __enter__(self):
        os.environ.update(native_env(self.out, self.worker))
        bind_r3()
        try:
            self.monitor.check(startup=True)
            self.load()
            self.monitor.check()
            self.stream = self.stack.enter_context(
                (self.out / f"engine-w{self.worker}-{time.time_ns()}.stderr.log").open("xb"))
            from sts2env.env import Sts2Env
            self.env = self.stack.enter_context(Sts2Env(dll=self.dll, labels=True, log=self.stream, engine="csharp"))
            self.monitor.child = self.env._proc.p.pid
            self.reader = self.stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="engine-read"))
            if self.request({"op": "vocab"}, "text").splitlines() != self.names:
                raise InvalidState("Live native vocabulary differs from the pinned v0.114.0 catalog")
            policy = "r3-fp32-greedy" if self.obs_format == 27 else "v29-fp32-greedy"
            self.identity = {
                "game_version": VERSION, "game_commit": GAME_COMMIT, "game_sha256": digest(GAME / "sts2.dll"),
                "engine_sha256": digest(self.dll), "vocab_sha256": digest(VOCAB),
                "observation_format": self.obs_format, "native_vocab_size": len(self.names),
                "model_vocab_size": self.model_config["vocab_size"],
                "future_head": self.model_config["future_head"], "recycle": self.model_config["recycle"],
                "engine": self.dll.relative_to(ROOT).as_posix(),
                "checkpoint": self.checkpoint.relative_to(ROOT).as_posix(),
                "checkpoint_sha256": digest(self.checkpoint), "checkpoint_version": self.version,
                "weight_source": self.weight_source, "weight_key": self.weight_key,
                "policy": policy + ("+native-one-step" if self.search else ""),
                "device": "cpu", "workers": self.workers, "worker": self.worker,
                "engine_log": self.stream.name,
            }
            return self
        except BaseException:
            self.stack.close()
            raise

    def __exit__(self, *exc):
        self.stack.close()

    def load(self):
        import torch
        from sts2rl.infer import InferEngine
        from sts2rl.model import ModelConfig, PolicyValueNet, load_state
        torch.set_num_threads(1)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        blob = torch.load(self.checkpoint, map_location="cpu", weights_only=True, mmap=True)
        self.obs_format, self.model_config, state, self.weight_key, self.weight_source = checkpoint_policy(
            blob, len(self.names))
        self.version = blob.get("version")
        net = PolicyValueNet(ModelConfig(**self.model_config)).eval()
        required_heads = ("feat_v29.", "cand_v29.", "fh_", "rcy_")
        missing = {k for k in net.state_dict() if k.startswith(required_heads) and k not in state}
        if missing:
            raise ValueError(f"Checkpoint is missing enabled policy weights: {sorted(missing)}")
        load_state(net, state, blob.get("content_names") or None)
        self.infer = InferEngine(net, device="cpu", threads=1)

    def request(self, req, encoding="frame"):
        from sts2env.env import EngineError
        from sts2env.protocol import parse
        child = self.env._proc
        child.send(req)
        future = self.reader.submit(child.recv)
        try:
            body = future.result(timeout=90)
        except TimeoutError as exc:
            # Only the child created by this Runtime is owned by this call.
            child.p.kill()
            child.p.wait()
            raise EngineError(f"Native {req['op']} timed out") from exc
        if encoding == "text":
            return body.decode("utf-8")
        if encoding == "json":
            return json.loads(body)
        obs = parse(body)
        if int(obs.header[0]) != self.obs_format:
            raise InvalidState(f"Expected observation {self.obs_format}, received {obs.header[0]}")
        if "fool_eval" not in (obs.extra or {}):
            raise InvalidState("Native telemetry attachment missing")
        self.last_frame = obs
        return obs

    def reset(self, req, replay=()):
        self.last_frame = None
        self.monitor.check()
        if req.get("obs_format") != self.obs_format:
            raise InvalidState("Reset observation format differs from the policy")
        return self.request({**req, **({"replay": list(replay)} if replay else {})})

    def step(self, action):
        if not 0 <= action < self.last_frame.num_actions:
            raise InvalidState(f"Illegal action {action}")
        return self.request({"op": "step", "action": action})

    def score(self, obs, mode):
        import numpy as np
        from sts2rl.actor import MODE_COMBAT, MODE_RUN
        from sts2rl.features import Ragged
        logits, v = self.infer.run(Ragged.from_obs([obs], np.array([MODE_RUN if mode == "run" else MODE_COMBAT])))
        logits = logits[0, :obs.num_actions]
        if not np.all(np.isfinite(logits)) or not np.isfinite(v[0]):
            raise InvalidState("Non-finite policy outputs")
        return logits, float(v[0])

    def rank(self, obs, mode, mask=()):
        if obs.num_actions == 1 and 0 not in mask:
            return [0]
        logits, _ = self.score(obs, mode)
        return sorted((i for i in range(obs.num_actions) if i not in mask), key=lambda i: (-float(logits[i]), i))

    def pick(self, obs, mode, mask=()):
        from sts2env.protocol import DecisionKind
        ranked = self.rank(obs, mode, mask)
        if not ranked:
            raise InvalidState("All actions masked")
        # Bound the optional native lookahead to two first-turn choices in the same engine worker.
        if (not self.search or mask or len(ranked) < 2 or obs.decision != DecisionKind.COMBAT
                or meta(obs)["turn"] != 1 or meta(obs)["room"] not in {"Boss", "Elite"}):
            return ranked[0], obs
        root = frame_hash(obs)
        salt = int(root[:8], 16)
        original_actions = candidates(self, obs)
        self.request({"op": "snapshot", "slot": 0}, "json")
        try:
            values = []
            for action in ranked[:2]:
                sampled = self.request({"op": "restore", "slot": 0, "reseed": salt, "keep_top": True, "rewards": True})
                if candidates(self, sampled) != original_actions:
                    raise InvalidState("Native search resampling changed the legal candidate menu")
                after = self.step(action)
                if after.stuck:
                    raise InvalidState("Native search reached stuck state")
                if after.done:
                    value = 1.0 if after.victory else 0.0
                else:
                    _, value = self.score(after, mode)
                values.append(value)
        finally:
            obs = self.request({"op": "restore", "slot": 0})
            self.request({"op": "drop", "slot": 0}, "json")
        if frame_hash(obs) != root:
            raise InvalidState("Native search snapshot restored a different root")
        return ranked[int(values[1] > values[0])], obs

    def state(self):
        state = self.request({"op": "state"}, "json")
        if not {"run", "player", "card_rarity_odds"} <= state.get("rng", {}).keys():
            raise InvalidState("Native same-root RNG evidence is missing. Rebuild the engine and recapture telemetry")
        return state

    def deck(self):
        data = self.request({"op": "player"}, "json")
        player = json.loads(data["snapshot"])
        return [
            {"card_id": card_id(c["id"]), "upgrade": int(c.get("current_upgrade_level", c.get("upgrade_level", 0)))}
            for c in player["deck"]
        ]


def candidates(rt, obs):
    from sts2env.protocol import ActionKind, TokenKind
    from sts2rl.actor import cand_name
    result = []
    for i, (kind, a, b, key, _) in enumerate(obs.cand_ints):
        action = dict(index=i, kind=ActionKind(int(kind)).name, name=cand_name(obs, i, rt.names),
                      label=obs.labels[i] if i < len(obs.labels) else None)
        if a >= 0 and obs.tok_ints[a, 0] == TokenKind.CARD:
            action.update(card_id=rt.names[int(obs.tok_ints[a, 1])].removeprefix("CARD."),
                          upgrade=int(obs.tok_feats[a, 3]), vocab_index=int(obs.tok_ints[a, 1]))
        if b >= 0 and obs.tok_ints[b, 0] == TokenKind.CARD:
            action["preview_upgrade"] = int(obs.tok_feats[b, 3])
        if key > 0:
            action["key"] = rt.names[key]
        result.append(action)
    return result


def reward_groups(state):
    groups = []
    for index, option in enumerate(state["choices"]):
        if option[:2] == ["reward", "CARDS"]:
            groups.append(dict(index=index, cards=[
                dict(card_id=card_id(name.removesuffix("+")), upgrade=int(name.endswith("+")))
                for name in option[2]
            ]))
    return groups


def reward_menu_screen(rt, obs, selected, step):
    if not obs.header[30]:
        return None
    state = rt.state()
    return dict(kind="reward_menu", step=step, act=int(obs.act) + 1, floor=int(obs.floor), hp=int(obs.hp),
                deck=rt.deck(), candidates=candidates(rt, obs), selected_index=selected, reward_groups=reward_groups(state),
                root_sha256=frame_hash(obs), state_sha256=signature(state))


class CombatCounts:
    """Native draws/plays and the upstream play-rate idea at instance/turn level."""
    def __init__(self):
        self.counts = Counter()
        self.playable = set()
        self.direct = set()
        self.pending_draws = {}
        self.floor = None
        self.potions = 0

    def visit(self, obs, capture_playable=True):
        data = meta(obs)
        location = (int(obs.act) + 1, int(obs.floor))
        if location != self.floor:
            self.pending_draws.clear()
            self.floor = location
        for e in data["events"]:
            if e[0] == "potion":
                self.potions += 1
                continue
            kind, card, up, inst, act, floor, turn, auto = e
            key = (act, floor, card, up)
            self.counts[key + (kind,)] += 1
            if kind == "draw" and (act, floor) == location:
                self.pending_draws[inst] = key
            if kind == "play":
                self.pending_draws.pop(inst, None)
                if not auto:
                    self.direct.add((key, turn, inst))
        if capture_playable:
            for card, up, inst in data["playable"]:
                self.playable.add(((*location, card, up), data["turn"], inst))
                if (draw := self.pending_draws.pop(inst, None)) is not None:
                    self.counts[draw + ("playable_draws",)] += 1
        if "hand_instances" in data:
            hand = set(data["hand_instances"])
            self.pending_draws = {inst: key for inst, key in self.pending_draws.items() if inst in hand}

    def export(self, compact=False):
        counts = self.counts.copy()
        for key, turn, inst in self.playable:
            counts[key + ("playable",)] += 1
            if (key, turn, inst) in self.direct:
                counts[key + ("played_opportunity",)] += 1
        out = {}
        for (act, floor, card, up, kind), n in sorted(counts.items()):
            key = (act, None if compact else floor, card, up)
            if key not in out:
                out[key] = dict(act=act, card_id=card, upgrade=up, draws=0, plays=0, generated=0,
                                playable_count=0, played_opportunities=0, playable_draws=0)
                if not compact:
                    out[key]["floor"] = floor
            field = {"draw": "draws", "play": "plays", "generated": "generated",
                     "playable": "playable_count", "played_opportunity": "played_opportunities",
                     "playable_draws": "playable_draws"}[kind]
            out[key][field] += n
        return list(out.values())


class RunSummary:
    def __init__(self):
        self.offers = Counter()
        self.picks = Counter()
        self.seen_shelf = set()
        self.encounters = []
        self.current = None
        self.combats_won = None
        self.floors = {}
        self.choice_trace = []

    def visit(self, obs):
        data = meta(obs)
        floor = int(obs.floor)
        if floor > 0:
            prior = self.floors.get(floor, {})
            self.floors[floor] = dict(floor=floor, act=int(obs.act) + 1, hp=int(obs.hp), max_hp=int(obs.max_hp),
                                      room_type=data.get("room") or prior.get("room_type"))
        if self.current is not None and self.combats_won is not None and obs.combats_won > self.combats_won:
            self.current["outcome"] = "passed"
        if data.get("encounter"):
            key = (int(obs.act) + 1, int(obs.floor), data["encounter"])
            if self.current is None or key != self.current["key"]:
                self.current = dict(key=key, room_type=data["room"], outcome="entered")
                if data["room"] in {"Boss", "Elite"}:
                    self.encounters.append(self.current)
        self.combats_won = obs.combats_won

    def finish(self, obs, result):
        data = meta(obs)
        if self.current and data.get("encounter") and self.current["outcome"] == "entered":
            if result["status"] == "complete":
                self.current["outcome"] = "passed" if result["won"] else "died"
        result.update(terminal_encounter=data.get("encounter"), terminal_room_type=data.get("room"))

    def reward(self, obs, selected, actions=None, groups=None):
        from sts2env.protocol import ActionKind, DecisionKind
        if obs.decision == DecisionKind.CARD_REWARD:
            offered = [a for a in actions if a["kind"] == "PICK_CARD_REWARD" and "card_id" in a]
            pick = actions[selected]
            self.record_choice(obs, "reward", offered, pick if pick in offered else None,
                               pick.get("key") or pick.get("name"))
        elif int(obs.cand_ints[selected, 0]) == ActionKind.LEAVE:
            for group in groups or []:
                self.record_choice(obs, "reward", group["cards"], None, "LEAVE")

    def record_choice(self, obs, source, cards, pick, action):
        act = int(obs.act) + 1
        self.offers.update((act, card) for card in {c["card_id"] for c in cards})
        if pick is not None:
            self.picks[act, pick["card_id"]] += 1
        self.choice_trace.append(dict(floor=int(obs.floor), act=act, source=source,
                                      options=[dict(card_id=c["card_id"], upgrade=c.get("upgrade", 0)) for c in cards],
                                      pick=pick["card_id"] if pick else None, action=action))

    def shop(self, obs):
        for card, instance in meta(obs).get("shop_cards", []):
            if instance not in self.seen_shelf:
                self.seen_shelf.add(instance)
                self.offers[int(obs.act) + 1, card] += 1

    def export(self):
        return dict(
            card_choices=[dict(act=a, card_id=c, offers=n, picks=self.picks[a, c])
                          for (a, c), n in sorted(self.offers.items())],
            encounter_history=[dict(act=e["key"][0], floor=e["key"][1], encounter=e["key"][2],
                                    room_type=e["room_type"], outcome=e["outcome"]) for e in self.encounters])


def error_outcome(rt, exc, tape, *, steps=None):
    if isinstance(exc, ResourceLimit):
        raise exc
    obs = rt.last_frame
    return dict(status="engine_error", won=None, error=f"{type(exc).__name__}: {exc}",
                steps=len(tape) if steps is None else steps, act=int(obs.act) + 1 if obs is not None else None,
                floor=int(obs.floor) if obs is not None else None, hp=int(obs.hp) if obs is not None else None)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def play_telemetry(rt, seed, source="natural", stop_targets=None, *, compact=False, no_sl=False, scene_trace=False):
    from sts2env.protocol import ActionKind, DecisionKind, TokenKind, Zone
    req = run_request(seed, rt.obs_format, no_sl)
    tape, screens, combat_nodes, deck_visits = [], [], [], []
    combat_states = {}
    counters = CombatCounts()
    summary = RunSummary()
    seen_combat = set()
    seen_deck = set()
    carried = set()
    last_rest = None
    start = time.perf_counter()
    result = None
    steps = 0
    final_deck = None
    try:
        obs = rt.reset(req)
        if compact and "encounter" not in meta(obs):
            raise InvalidState("Compact telemetry needs a native build with encounter tracking")
        while True:
            counters.visit(obs)
            summary.visit(obs)
            if not obs.in_combat:
                # The model frame contains the whole permanent deck outside combat.
                deck = [{"card_id": rt.names[int(token[1])].removeprefix("CARD."),
                         "upgrade": int(obs.tok_feats[i, 3])}
                        for i, token in enumerate(obs.tok_ints) if token[0] == TokenKind.CARD
                        and token[2] == Zone.DECK and int(token[1]) > 1]
                carried.update(c["card_id"] for c in deck)
                if not compact:
                    act = int(obs.act) + 1
                    for card in deck:
                        key = (act, card["card_id"], card["upgrade"])
                        if key not in seen_deck:
                            seen_deck.add(key)
                            deck_visits.append(dict(act=act, floor=int(obs.floor), **card))
            if obs.done or obs.stuck or not obs.num_actions or steps >= MAX_STEPS:
                result = outcome(obs, steps)
                if result["status"] == "complete":
                    final_deck = rt.deck()
                break
            if steps % 32 == 0:
                rt.monitor.check()
            decision = obs.decision
            selected, obs = rt.pick(obs, "run")
            at = steps
            purchase = None
            if decision == DecisionKind.SHOP:
                summary.shop(obs)
                if int(obs.cand_ints[selected, 0]) == ActionKind.BUY:
                    card = candidates(rt, obs)[selected].get("card_id")
                    if card and (int(obs.act) + 1, card) in summary.offers:
                        purchase = ((int(obs.act) + 1, card), sum(c["card_id"] == card for c in rt.deck()))
            if decision == DecisionKind.CARD_REWARD:
                actions = candidates(rt, obs)
                summary.reward(obs, selected, actions=actions)
                if not compact:
                    root = dict(kind="reward", step=at, act=int(obs.act) + 1, floor=int(obs.floor),
                                hp=int(obs.hp), deck=rt.deck(), candidates=actions, selected_index=selected,
                                root_sha256=frame_hash(obs), state_sha256=signature(rt.state()),
                                policy_order=rt.rank(obs, "run"))
                    screens.append(root)
            elif decision == DecisionKind.REWARDS:
                root = reward_menu_screen(rt, obs, selected, at) if not compact else None
                if root is not None:
                    screens.append(root)
                if obs.header[30] and int(obs.cand_ints[selected, 0]) == ActionKind.LEAVE:
                    groups = root["reward_groups"] if root else reward_groups(rt.state())
                    summary.reward(obs, selected, groups=groups)
            elif not compact and decision == DecisionKind.REST_SITE:
                actions = candidates(rt, obs)
                root = dict(kind="rest", step=at, act=int(obs.act) + 1, floor=int(obs.floor),
                            hp=int(obs.hp), deck=rt.deck(), candidates=actions, selected_index=selected,
                            root_sha256=frame_hash(obs), state_sha256=signature(rt.state()),
                            policy_order=rt.rank(obs, "run"))
                screens.append(root)
                last_rest = root if actions[selected]["name"] == "REST:SMITH" or actions[selected]["label"] == "SMITH" else None
            elif (not compact and decision == DecisionKind.CARD_SELECT and meta(obs)["room"] == "RestSite"
                  and last_rest and last_rest["floor"] == int(obs.floor)):
                actions = candidates(rt, obs)
                if any(a.get("preview_upgrade", 0) > a.get("upgrade", 0) for a in actions):
                    root = dict(kind="upgrade", step=at, act=int(obs.act) + 1, floor=int(obs.floor),
                                hp=int(obs.hp), deck=rt.deck(), candidates=actions, selected_index=selected,
                                root_sha256=frame_hash(obs), state_sha256=signature(rt.state()),
                                policy_order=rt.rank(obs, "run"), parent_rest_step=last_rest["step"])
                    screens.append(root)
            elif not compact and obs.in_combat and decision == DecisionKind.COMBAT:
                root = None
                for card, up, _ in meta(obs)["playable"]:
                    key = (int(obs.act) + 1, card, up)
                    if key not in seen_combat:
                        seen_combat.add(key)
                        if root is None:
                            state = rt.state()
                            combat_states[str(at)] = state
                            root = dict(root_sha256=frame_hash(obs), state_sha256=signature(state))
                        combat_nodes.append(dict(card_id=card, upgrade=up, act=key[0], floor=int(obs.floor),
                                                 step=at, **root))
            if not compact or scene_trace:
                tape.append(selected)
            steps += 1
            obs = rt.step(selected)
            if purchase:
                key, before = purchase
                if sum(c["card_id"] == key[1] for c in rt.deck()) > before:
                    summary.picks[key] += 1
                    summary.choice_trace.append(dict(floor=int(obs.floor), act=key[0], source="shop",
                                                     options=[], pick=key[1], action="BUY"))
            if screens and screens[-1]["step"] == at:
                screens[-1]["after_sha256"] = frame_hash(obs)
                offered = {a.get("card_id") for a in screens[-1]["candidates"]}
                if screens[-1]["kind"] == "reward" and stop_targets and offered & stop_targets:
                    result = dict(status="root_found", act=int(obs.act) + 1, floor=int(obs.floor),
                                  won=None, hp=int(obs.hp), steps=steps)
                    break
    except Exception as exc:
        result = error_outcome(rt, exc, tape, steps=steps)
    obs = rt.last_frame
    if obs is not None:
        summary.finish(obs, result)
    else:
        result.update(terminal_encounter=None, terminal_room_type=None)
    replay = {} if compact else dict(tape=tape, screens=screens, combat_nodes=combat_nodes,
                                     combat_states=combat_states, deck_visits=deck_visits)
    if scene_trace:
        replay.update(tape=tape, floor_trace=list(summary.floors.values()), choice_trace=summary.choice_trace)
    if final_deck is not None:
        carried.update(c["card_id"] for c in final_deck)
    return dict(schema=3, record="telemetry", source=source, seed=seed, request=req, identity=rt.identity,
                result=result, no_sl=not rt.search, compact_telemetry=compact, final_deck=final_deck,
                carried_cards=sorted(carried),
                elapsed_seconds=round(time.perf_counter() - start, 4), **replay, **summary.export(),
                combat_counts=counters.export(compact), completed_at=timestamp())


def telemetry(rt, seeds, path, source="natural", stop_targets=None, *, compact=False, no_sl=False):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        for seed in seeds:
            row = play_telemetry(rt, seed, source, stop_targets, compact=compact, no_sl=no_sl)
            write_row(f, row)
            print(f"{source} {seed} {row['result']['status']} F{row['result']['floor']} "
                  f"{row['elapsed_seconds']:.2f}s", flush=True)
            yield row
