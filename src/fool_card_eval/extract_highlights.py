"""Extract video statistics and verify both native tapes for each featured fork."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import statistics
import time

from .aggregate import mean, ratio
from .common import CKPT, GIB, ROOT, ResourceLimit, ResourceMonitor, input_path, out_dir, read_json, rows, signature, write_json
from .counterfactual import deck_delta
from .fast_batch import CATALOG, FOCUS, WORKDIR
from .runtime import InvalidState, Runtime, candidates, frame_hash, meta, outcome


def comparison(pairs):
    wins = [int(a["won"]) - int(b["won"]) for _, a, b in pairs]
    positive = wins.count(1)
    negative = wins.count(-1)
    return dict(valid_roots=len(pairs), independent_seeds=len({k[0] for k, _, _ in pairs}),
                flips_for_target=positive, flips_against_target=negative, net_win_flips=positive - negative,
                delta_win_rate=mean(wins), delta_floor=mean([a["floor"] - b["floor"] for _, a, b in pairs]),
                delta_hp=mean([a["hp"] - b["hp"] for _, a, b in pairs]))


def verified(row):
    proof = row["verification"]
    return all(proof[k] is True for k in ("root_match", "original_choice_match", "full_run_match"))


def pair_data(paths):
    groups = defaultdict(dict)
    statuses = Counter()
    for path in paths:
        for line_no, row in enumerate(rows(path), 1):
            statuses[row["result"]["status"]] += 1
            node = row["node"]
            key = (row["seed"], row["card_id"], row["kind"], row["upgrade"], node["step"],
                   node["root_sha256"], node["state_sha256"])
            if row["source"] != "natural":
                continue
            if row["arm"] in groups[key]:
                raise ValueError(f"Duplicate branch arm {key}/{row['arm']}")
            row["evidence"] = dict(file=path.relative_to(ROOT).as_posix(), line=line_no)
            groups[key][row["arm"]] = row
    pairs = defaultdict(lambda: defaultdict(list))
    scene_pairs = []
    full_replays = 0
    for key, arms in groups.items():
        _, card, kind, _, step, *_ = key
        original = arms.get("ORIGINAL_REPLAY")
        if not original or not original["valid"] or not verified(original):
            continue
        full_replays += 1
        checks = [("upgrade", "UPGRADE_TARGET", "NO_UPGRADE_TARGET")] if kind == "upgrade" else [
            ("vs_skip", "TAKE_TARGET", "SKIP"), ("vs_best_alternative", "TAKE_TARGET", "TAKE_BEST_ALT")]
        for label, first, second in checks:
            a, b = arms.get(first), arms.get(second)
            if not all(row and row["valid"] and row["legal"] and verified(row)
                       and row["result"]["status"] == "complete" for row in (a, b)):
                continue
            if a["request"] != b["request"] or a["tape"][:step] != original["tape"][:step] or b["tape"][:step] != a["tape"][:step]:
                raise InvalidState(f"Mismatching same-root branch tapes: {key}")
            if a["tape"][step] == b["tape"][step]:
                raise InvalidState(f"Identical counterfactual first actions: {key}")
            pairs[card][label].append((key, a["result"], b["result"]))
            if label == "vs_skip":
                scene_pairs.append((a, b))
    return pairs, scene_pairs, statuses, len(groups), full_replays


class TapeRuntime(Runtime):
    def __init__(self, out, engine, monitor, identity):
        super().__init__(out, engine, CKPT, monitor)
        self.source_identity = identity

    def load(self):
        # The tape already contains every action. Reuse only the native transport.
        self.version = self.source_identity["checkpoint_version"]
        self.obs_format = self.source_identity["observation_format"]
        self.model_config = {k: self.source_identity.get(k) for k in ("future_head", "recycle")}
        self.model_config["vocab_size"] = self.source_identity.get("model_vocab_size")
        self.weight_key = self.source_identity.get("weight_key")
        self.weight_source = self.source_identity.get("weight_source")


def track(rt, row, deadline):
    node = row["node"]
    tape = row["tape"]
    obs = rt.reset(row["request"])
    trajectory = {}
    encounter = {}
    combat_room_types = {}
    last_live_frame = None
    fork_checked = False
    deck_size = 0
    for at in range(len(tape) + 1):
        floor = int(obs.floor)
        room = meta(obs)["room"]
        if at % 32 == 0:
            if time.monotonic() >= deadline:
                raise TimeoutError("Video replay reached the wall-clock reserve")
            rt.monitor.check()
        if floor not in trajectory or not obs.in_combat or obs.done:
            deck_size = len(rt.deck())
        if obs.in_combat and floor not in encounter:
            encounter[floor] = [e["id"] for e in rt.state().get("enemies", []) if e["id"]]
            combat_room_types[floor] = room
        if at == node["step"]:
            # Verify the streamed replay reached the original native fork.
            if frame_hash(obs) != node["root_sha256"] or signature(rt.state()) != node["state_sha256"]:
                raise InvalidState("Tape reached a different fork frame or RNG state")
            if tape[at] != row["action"]["index"] or candidates(rt, obs)[tape[at]] != row["action"]:
                raise InvalidState("Tape fork action differs from recorded legal action")
            fork_checked = True
        previous = trajectory.get(floor, {})
        trajectory[floor] = dict(floor=floor, act=int(obs.act) + 1, hp=int(obs.hp), max_hp=int(obs.max_hp),
                                 deck_size=deck_size, room_type=room or previous.get("room_type"),
                                 outcome=("won" if obs.victory else "lost") if obs.done else "cleared")
        if not obs.done:
            last_live_frame = dict(trajectory[floor], step=at)
        if at == len(tape):
            break
        obs = rt.step(tape[at])
    observed = outcome(obs, len(tape))
    if any(observed[k] != row["result"][k] for k in ("status", "won", "act", "floor", "hp", "max_hp", "steps")):
        raise InvalidState("Native tape terminal outcome differs from branch evidence")
    if not fork_checked:
        raise InvalidState("Replay did not reach recorded fork")
    end_deck = rt.deck()
    return dict(arm=row["arm"], result=observed, tape_steps=len(tape), evidence=row["evidence"],
                first_action=row["action"], immediate_deck_effect=row["deck_change"],
                trajectory=list(trajectory.values()), last_live_frame=last_live_frame,
                terminal_encounter=encounter.get(int(obs.floor), []),
                terminal_combat_room_type=combat_room_types.get(int(obs.floor))), end_deck


def scenes(out, pairs, catalog, deadline):
    def drama(pair):
        a, b = [r["result"] for r in pair]
        return (a["won"] == b["won"], -abs(a["floor"] - b["floor"]), -abs(a["hp"] - b["hp"]),
                pair[0]["card_id"], pair[0]["seed"], pair[0]["node"]["step"])

    output, failures, seen = [], [], set()
    if not pairs:
        return output, failures
    reserve = deadline if deadline is not None else time.monotonic() + 900
    replay_dir = out / "summary" / "native-replay"
    replay_dir.mkdir(exist_ok=True)
    try:
        with ResourceMonitor(replay_dir, minimum=2 * GIB) as monitor:
            with TapeRuntime(replay_dir, out / "native-build/FoolCardEval.dll", monitor, pairs[0][0]["identity"]) as rt:
                for a, b in sorted(pairs, key=drama):
                    seed = a["seed"]
                    if seed in seen:
                        continue
                    if time.monotonic() >= reserve:
                        failures.append(dict(error="replay wall-clock reserve exhausted"))
                        break
                    try:
                        take, take_deck = track(rt, a, reserve)
                        skip, skip_deck = track(rt, b, reserve)
                    except (ResourceLimit, TimeoutError):
                        raise
                    except Exception as exc:
                        failures.append(dict(seed=seed, card_id=a["card_id"], node=a["node"],
                                             error=f"{type(exc).__name__}: {exc}"))
                        continue
                    changes = sorted(deck_delta(skip_deck, take_deck).items(),
                                     key=lambda r: (r[0][0] != a["card_id"], -abs(r[1]), r[0]))
                    output.append(dict(seed=seed, card_id=a["card_id"], name_zhs=catalog[a["card_id"]]["name_zhs"],
                                       fork=a["node"], original_replay_match=True, legal=True,
                                       win_flip=take["result"]["won"] != skip["result"]["won"],
                                       delta_floor=take["result"]["floor"] - skip["result"]["floor"],
                                       delta_hp=take["result"]["hp"] - skip["result"]["hp"],
                                       take=take, skip=skip, final_deck_difference=[
                                           dict(card_id=c, name_zhs=catalog.get(c, {}).get("name_zhs", c),
                                                upgrade=u, count_take_minus_skip=n) for (c, u), n in changes]))
                    seen.add(seed)
                    if len(output) == 4:
                        break
    except (ResourceLimit, TimeoutError) as exc:
        failures.append(dict(error=f"{type(exc).__name__}: {exc}"))
    return output, failures


def rankings(profiles, sign):
    eligible = [p for p in profiles if p["vs_skip"]["valid_roots"]]

    def key(p):
        s = p["vs_skip"]
        return (s["independent_seeds"] < 5, -sign * s["net_win_flips"], -sign * s["delta_floor"],
                -sign * s["delta_hp"], -s["independent_seeds"], p["card_id"])

    return sorted(eligible, key=key)[:5]


def extract(out, telemetry, branches, probes, deadline=None):
    catalog = {m["card_id"]: m for m in read_json(CATALOG)}
    summary = {r["card_id"]: r for r in read_json(out / "summary/card_eval_summary.json")
               if r["source"] == "natural" and r["act"] is None and r["upgrade"] is None}
    selection = read_json(out / "card_selection.json")
    games = [r["result"] for r in rows(telemetry)]
    completed = [r for r in games if r["status"] == "complete"]
    wins = sum(r["won"] is True for r in completed)
    win_rate = ratio(wins, len(completed))
    counts = Counter(r["status"] for r in games)
    pairs, available_scenes, branch_status, branch_roots, original_verified = pair_data(branches)
    cards = []
    for c, s in summary.items():
        cards.append(dict(card_id=c, name_zhs=s["name_zhs"], offers=s["offers"], picks=s["picks"],
                          pick_rate=s["pick_rate"], carrying_seeds=s["deck_appearances"],
                          carrying_win_rate=s["deck_win_rate"],
                          vs_skip_net_win_flips=comparison(pairs[c]["vs_skip"])["net_win_flips"]
                          if pairs[c]["vs_skip"] else None))
    offered = [r for r in cards if r["offers"] and catalog[r["card_id"]]["singleplayer_obtainable"]]

    def rank(sign):
        return sorted(offered, key=lambda r: (sign * r["pick_rate"], -r["offers"], r["card_id"]))[:10]

    median_pick = statistics.median(r["pick_rate"] for r in offered) if offered else None
    points = []
    for r in cards:
        x, y = r["pick_rate"], r["carrying_win_rate"]
        quadrant = None if x is None or y is None or win_rate is None else (
            ("high_pick" if x >= median_pick else "low_pick") + "_" +
            ("high_carry_win" if y >= win_rate else "low_carry_win"))
        points.append(dict(**r, x=x, y=y, quadrant=quadrant))
    profiles = []
    for c in dict.fromkeys([*FOCUS, *selection["deep"], *selection["rest"]]):
        m = catalog[c]
        profiles.append(dict(**next(x for x in cards if x["card_id"] == c), focus=c in FOCUS,
                             selection="deep" if c in selection["deep"] else "rest" if c in selection["rest"] else None,
                             change_type=m["v114_change_type"], change_summary=m["v114_diff_summary"],
                             change_detail=m["v114_diff"], description=m["desc_base_zhs"],
                             upgraded_description=m["desc_upgraded_zhs"], image_path=m["image_path"],
                             vs_skip=comparison(pairs[c]["vs_skip"]),
                             vs_best_alternative=comparison(pairs[c]["vs_best_alternative"])))
    highlights, replay_failures = scenes(out, available_scenes, catalog, deadline)
    fire = []
    for c in selection["fire"]:
        u = pairs[c]["upgrade"]
        example = None
        if u:
            root, take, other = max(u, key=lambda pair: (abs(int(pair[1]["won"]) - int(pair[2]["won"])),
                                                         abs(pair[1]["floor"] - pair[2]["floor"])))
            example = dict(seed=root[0], node_step=root[4], target_result=take, alternative_result=other)
        fire.append(dict(card_id=c, name_zhs=catalog[c]["name_zhs"], source="natural",
                         upgrade_candidates=selection["cards"][c]["upgrade_candidates"],
                         vs_best_alternative_upgrade=comparison(u), example=example))
    probe_items = []
    probe_status = Counter()
    for path in probes:
        for ix, row in enumerate(rows(path), 1):
            probe_status.update(a["result"]["status"] for a in row["arms"])
            c = row["card_id"]
            hand = row["node"].get("state", {}).get("hand")
            probe_items.append(dict(card_id=c, name_zhs=catalog[c]["name_zhs"],
                                    **{k: row[k] for k in ("source", "seed", "act", "floor", "upgrade", "ban", "valid",
                                                           "root_match", "survived_delta", "hp_delta", "potion_delta")},
                                    test_description="play now versus defer for this turn",
                                    sadness_in_root_hand=sum(card["id"] == "SADNESS" for card in hand) if hand is not None else None,
                                    spec=row["node"]["request"].get("spec"),
                                    arms=[dict(arm=a["arm"], result=a["result"]) for a in row["arms"]],
                                    evidence=dict(file=path.relative_to(ROOT).as_posix(), line=ix)))
    coverage = Counter(p["card_id"] for p in probe_items if p["valid"])
    data = dict(
        natural=dict(requested_runs=60, observed_runs=len(games), completed_runs=len(completed), wins=wins,
                     win_rate=win_rate, average_floor=mean([r["floor"] for r in completed]),
                     abnormal_runs=len(games) - len(completed), unobserved_runs=60 - len(games), statuses=counts,
                     pick_rate_top_10=rank(-1), pick_rate_bottom_10=rank(1),
                     quadrants=dict(x_axis="natural_pick_rate", y_axis="natural_carrying_win_rate",
                                    x_split=median_pick, y_split=win_rate, points=points)),
        card_profiles=profiles, red_candidates=rankings(profiles, 1), black_candidates=rankings(profiles, -1),
        ranking_order="prefer at least 5 independent seeds, then net win flips, mean floor delta and mean HP delta",
        hp_measurement="branch deltas use native terminal HP; scene last_live_frame preserves pre-terminal HP",
        scenes=highlights, native_scene_replay_errors=replay_failures, fire=fire, combat_probes=probe_items,
        coverage=dict(branch_groups=branch_roots, branch_arms=sum(branch_status.values()),
                      branch_arm_status=branch_status, original_replays_verified=original_verified,
                      natural_branch_scene_candidates=len(available_scenes),
                      deep_cards_with_valid_pairs=sum(bool(pairs[c]["vs_skip"]) for c in selection["deep"]),
                      deep_cards_with_six_valid_pairs=sum(len(pairs[c]["vs_skip"]) == 6 for c in selection["deep"]),
                      deep_cards_with_six_independent_seeds=sum(comparison(pairs[c]["vs_skip"])["independent_seeds"] == 6
                                                                 for c in selection["deep"]),
                      probe_arm_status=probe_status, valid_probe_pairs_by_card=coverage),
    )
    write_json(out / "summary/video_highlights.json", data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=WORKDIR)
    parser.add_argument("--branches", nargs="*", type=Path, required=True)
    parser.add_argument("--probes", nargs="*", type=Path, required=True)
    args = parser.parse_args()
    out = out_dir(args.out)
    extract(out, out / "telemetry.jsonl", [input_path(p, ".jsonl") for p in args.branches],
            [input_path(p, ".jsonl") for p in args.probes])


if __name__ == "__main__":
    main()
