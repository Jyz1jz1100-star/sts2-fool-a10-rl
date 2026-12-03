"""Verify selected scenes by repeating only committed actions in the frozen engine."""

from contextlib import ExitStack
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from .common import GIB, ROOT, bind_r3, digest, ensure_headroom, native_env, signature
from .dual_batch import ARMS
from .dual_engine import HOOK, SearchCapture
from .runtime import InvalidState, Runtime, meta, play_telemetry

EVIDENCE_KEYS = ("request", "tape", "result", "final_deck", "floor_trace", "choice_trace", "card_choices",
                 "encounter_history", "combat_counts")

def replay_arm(out, folder, arm, game):
    folder.mkdir(parents=True, exist_ok=True)
    identity = game["identity"]
    dll = ROOT / identity["engine"]
    if digest(dll) != identity["engine_sha256"]:
        raise InvalidState("Scene replay engine differs from the committed game")
    env = native_env(folder)
    fmt = identity["observation_format"]
    guard = SimpleNamespace(check=lambda **kw: ensure_headroom(GIB, GIB), child=None)
    tape = iter(game["tape"])
    last_live_combat = {}

    def note_live(obs):
        if obs.in_combat and int(obs.hp) > 0:
            floor = int(obs.floor)
            last_live_combat[floor] = dict(floor=floor, act=int(obs.act) + 1, hp=int(obs.hp),
                                           max_hp=int(obs.max_hp), room_type=meta(obs)["room"])

    class TapeRuntime(Runtime):
        def load(self):
            self.obs_format = fmt
            self.version = identity["checkpoint_version"]
            self.model_config = dict(vocab_size=identity["model_vocab_size"],
                                     future_head=identity["future_head"], recycle=identity["recycle"])
            self.weight_key, self.weight_source = identity["weight_key"], identity["weight_source"]

        def pick(self, obs, mode, mask=()):
            note_live(obs)
            return next(tape), obs

    bind_r3()
    with patch.dict(os.environ, env):
        if arm == ARMS[1]:
            hook = out / "format29" / HOOK
            if digest(hook) != identity["telemetry_hook_sha256"]:
                raise InvalidState("Scene replay telemetry observer differs from the committed game")
            os.environ.update(DOTNET_STARTUP_HOOKS=str(hook), FOOL_EVAL_CAPTURE="1")
        from sts2env import env as native_client

        with patch.object(native_client, "DOTNET", Path(env["DOTNET_EXE"])), (
                TapeRuntime(folder, dll, ROOT / identity["checkpoint"], guard)) as runtime:
            if arm == ARMS[0]:
                replay = play_telemetry(runtime, game["seed"], compact=True, no_sl=True, scene_trace=True)
            else:
                capture = SearchCapture(runtime.names, guard)
                capture.request = game["request"]
                obs = runtime.reset(capture.request)
                for step, action in enumerate(tape):
                    if obs.done or obs.stuck:
                        raise InvalidState(f"Replay ended before committed action {step}")
                    note_live(obs)
                    capture.before(obs, action, step)
                    obs = runtime.step(action)
                capture.terminal = obs
                replay = capture.finish()
    if next(tape, None) is not None:
        raise InvalidState("Scene replay did not consume the complete committed action tape")
    evidence = {key: replay[key] for key in EVIDENCE_KEYS}
    differences = [key for key in EVIDENCE_KEYS if evidence[key] != game[key]]
    if differences:
        raise InvalidState(f"Committed action replay mismatch for {arm} {game['seed']}: {differences}")
    replay["last_live_combat"] = last_live_combat
    return replay, signature(evidence)


def verify_scene(out, analysis, scene, cohorts):
    seed = scene["seed"]
    traces = scene["arms"] = {}
    for arm, cohort in cohorts.items():
        original = cohort[seed]
        replay, proof = replay_arm(out, analysis / "scene_replays" / seed / arm, arm, original)
        render_trace = list(replay["floor_trace"])
        final = replay["result"]
        last_live = replay["last_live_combat"].get(final["floor"])
        if final["won"] and final["hp"] == 0 and last_live is not None:
            render_trace[-1] = last_live
        traces[arm] = dict(result=replay["result"], floor_trace=replay["floor_trace"],
                           render_floor_trace=render_trace, winning_floor_last_live_combat=last_live if final["won"] else None,
                           choice_trace=replay["choice_trace"], replay_verified=True, replay_sha256=proof,
                           committed_actions=len(original["tape"]))
