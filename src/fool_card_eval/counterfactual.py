"""Same-root continuations using the upstream replay/step branch contracts."""

from collections import Counter, defaultdict, deque
import json
import time

from .common import eval_seeds, indexed_rows, input_path, signature, write_row
from .runtime import (MAX_STEPS, CombatCounts, InvalidState, candidates, combat_request,
                      error_outcome, frame_hash, meta, outcome, timestamp)


def check_identity(rt, game):
    for key in ("engine_sha256", "game_sha256", "vocab_sha256", "checkpoint_sha256", "policy", "observation_format"):
        if game["identity"][key] != rt.identity[key]:
            raise ValueError(f"{game['seed']}: incompatible telemetry {key}")
    eval_seeds([game["seed"]])


def sample_strata(strata, limit, salt):
    """Round-robin acts and exhaust distinct seeds before sampling repeat seeds."""
    order = sorted(strata, key=lambda act: signature([*salt, act]))
    acts = [deque(sorted(strata[act])) for act in order]
    repeats = [deque() for _ in acts]
    picked = []
    seeds = set()
    while any(acts) and len(picked) < limit:
        for i, points in enumerate(acts):
            while points:
                priority, seed, ref = points.popleft()
                if seed in seeds:
                    repeats[i].append((priority, seed, ref))
                    continue
                seeds.add(seed)
                picked.append(ref)
                break
            if len(picked) == limit:
                return picked
    while any(repeats) and len(picked) < limit:
        for i, points in enumerate(repeats):
            if points and len(picked) < limit:
                picked.append(points.popleft()[2])
    return picked


def index_tasks(paths, targets, kind=None, step=None, limit=None, wanted=None, combat=False,
                sample_seed=114, statuses=None, excluded_roots=()):
    """Index only root coordinates and target IDs; full tapes are read by workers on demand."""
    buckets = defaultdict(lambda: defaultdict(list))
    groups = defaultdict(set)
    seen = set()
    for path in paths:
        path = input_path(path, ".jsonl")
        for offset, game in indexed_rows(path):
            seed, source = game["seed"], game["source"]
            if ((wanted is not None and seed not in wanted)
                    or (statuses is not None and game["result"]["status"] not in statuses)):
                continue
            if (source, seed) in seen:
                raise ValueError(f"Duplicate telemetry seed {source}/{seed}")
            seen.add((source, seed))
            for point in game["combat_nodes" if combat else "screens"]:
                if combat:
                    node_kind, cards = "combat", [point["card_id"]]
                else:
                    node_kind = point["kind"]
                    if node_kind not in {"reward", "upgrade"} or kind and kind != node_kind:
                        continue
                    cards = {a["card_id"] for a in point["candidates"] if "card_id" in a}
                if step is not None and point["step"] != step:
                    continue
                for card in cards:
                    if targets and card not in targets:
                        continue
                    key = (source, seed, point["step"], path, offset)
                    target = (card, point["upgrade"] if combat else None)
                    if limit is None:
                        groups[key].add(target)
                    else:
                        priority = signature([sample_seed, source, node_kind, card, point["act"], seed,
                                              point["step"], target[1]])
                        buckets[source, node_kind, card][point["act"]].append((priority, seed, (key, target)))
    for bucket, strata in buckets.items():
        for key, target in sample_strata(strata, limit, (sample_seed, *bucket)):
            groups[key].add(target)
    tasks = []
    for (source, seed, at, path, offset), targets_at_root in sorted(groups.items()):
        cards = tuple(sorted(target for target in targets_at_root if (source, seed, at, target[0]) not in excluded_roots))
        if cards:
            tasks.append((path, offset, at, cards))
    return tasks


def load_tasks(rt, tasks, combat=False):
    last = None
    for path, offset, step, targets in tasks:
        if last != (path, offset):
            with path.open("rb") as f:
                f.seek(offset)
                game = json.loads(f.readline())
            check_identity(rt, game)
            last = path, offset
        if combat:
            state = game.get("combat_states", {}).get(str(step))
            if state is None:
                raise InvalidState("Natural combat root lacks the source state. Recapture telemetry")
            for point in game["combat_nodes"]:
                if point["step"] == step and (point["card_id"], point["upgrade"]) in targets:
                    yield dict(**point, state=state, seed=game["seed"], source=game["source"],
                               request=game["request"], prefix=game["tape"][:step])
        else:
            screen = next(s for s in game["screens"] if s["step"] == step)
            yield game, screen, [card for card, _ in targets]


def restore_root(rt, req, tape, expected, hidden=None):
    obs = rt.reset(req, tape)
    observed = frame_hash(obs)
    if observed != expected:
        raise InvalidState(f"Replayed root mismatch: expected {expected}, observed {observed}")
    if hidden is not None:
        observed_state = signature(rt.state())
        if observed_state != hidden:
            raise InvalidState(f"Replayed state or RNG differs: expected {hidden}, observed {observed_state}")
    return obs


def play_tail(rt, obs, tape):
    while not obs.done and not obs.stuck and obs.num_actions and len(tape) < MAX_STEPS:
        if len(tape) % 32 == 0:
            rt.monitor.check()
        action, _ = rt.pick(obs, "run")
        tape.append(action)
        obs = rt.step(action)
    return outcome(obs, len(tape))


def step_checked(rt, screen, action):
    if candidates(rt, rt.last_frame) != screen["candidates"]:
        raise InvalidState("Candidate order, IDs or upgrade levels differ after recovery")
    return rt.step(action)


def arm_specs(screen, target):
    actions = screen["candidates"]
    ordered = [actions[i] for i in screen["policy_order"]]
    take = next(a for a in ordered if a.get("card_id") == target)
    alt = next((a for a in ordered if a.get("card_id") and a["card_id"] != target), None)
    if screen["kind"] == "upgrade":
        return [("UPGRADE_TARGET", take), ("NO_UPGRADE_TARGET", alt)]
    skip = next((a for a in ordered if a.get("key") == "ALT:SKIP"
                 or (a.get("label") or "").upper() == "SKIP"), None)
    return [("TAKE_TARGET", take), ("SKIP", skip), ("TAKE_BEST_ALT", alt)]


def deck_delta(before, after):
    def counts(deck):
        return Counter((c["card_id"], c["upgrade"]) for c in deck)
    prior, current = counts(before), counts(after)
    return {k: current[k] - prior[k] for k in prior.keys() | current.keys() if prior[k] != current[k]}


def validate_effect(screen, arm, action, before, after):
    delta = deck_delta(before, after)
    card, level = action.get("card_id"), action.get("upgrade", 0)
    if card and screen["kind"] == "upgrade":
        if delta.get((card, level)) != -1 or delta.get((card, action["preview_upgrade"])) != 1:
            raise InvalidState(f"Upgrade did not change {card} from level {level}")
    elif card and delta.get((card, level), 0) < 1:
        raise InvalidState(f"Selected card {card} was not added to the permanent deck")
    elif arm == "SKIP" and delta:
        raise InvalidState("Skip unexpectedly changed the deck")
    return [dict(card_id=k[0], upgrade=k[1], count_difference=n) for k, n in sorted(delta.items())]


def verify_original(rt, game, screen, prefix):
    obs = restore_root(rt, game["request"], prefix, screen["root_sha256"], screen["state_sha256"])
    if rt.rank(obs, "run") != screen["policy_order"]:
        raise InvalidState("R3 policy ranking differs from original node")
    selected = screen["selected_index"]
    if game["tape"][screen["step"]] != selected:
        raise InvalidState("Recorded selection differs from the source tape")
    after = step_checked(rt, screen, selected)
    if frame_hash(after) != screen["after_sha256"]:
        raise InvalidState("Replaying original choice produced a different successor")
    deck_after = rt.deck()
    tape = prefix + [selected]
    result = play_tail(rt, after, tape)
    source = game["result"]
    matched = None
    if source["status"] in {"complete", "policy_cutoff"}:
        matched = tape == game["tape"] and all(result[k] == source[k] for k in ("status", "won", "act", "floor", "hp", "steps"))
        if not matched:
            raise InvalidState("Original-policy continuation diverged from the telemetry run")
    if result["status"] not in {"complete", "policy_cutoff"}:
        raise InvalidState(f"Original-policy continuation failed: {result.get('error')}")
    return dict(root_match=True, original_choice_match=True, full_run_match=matched, original_result=result,
                tape=tape, deck_after=deck_after)


def branch_eval(rt, nodes, path):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        for game, screen, cards in nodes:
            prefix = game["tape"][:screen["step"]]
            start = time.perf_counter()
            invariant = dict(root_match=False, original_choice_match=False, full_run_match=None)
            verify_error = None
            cache = {}
            try:
                invariant = verify_original(rt, game, screen, prefix)
                cache[screen["selected_index"]] = (
                    invariant["original_result"], invariant["tape"], invariant["deck_after"],
                    f"{cards[0]}/ORIGINAL_REPLAY")
            except Exception as exc:
                verify_error = error_outcome(rt, exc, prefix)
            elapsed = round(time.perf_counter() - start, 4)
            for i, card in enumerate(cards):
                arms = arm_specs(screen, card)
                base = dict(schema=2, record="branch_cf", seed=game["seed"], source=game["source"],
                            kind=screen["kind"], card_id=card, upgrade=arms[0][1].get("upgrade", 0),
                            node=dict(step=screen["step"], act=screen["act"], floor=screen["floor"],
                                      root_sha256=screen["root_sha256"], state_sha256=screen["state_sha256"]),
                            request=game["request"], identity=rt.identity,
                            verification={k: v for k, v in invariant.items() if k not in {"tape", "deck_after"}})
                verification = dict(**base, arm="ORIGINAL_REPLAY",
                                    result=verify_error or invariant["original_result"],
                                    elapsed_seconds=0 if i else elapsed, tape=invariant.get("tape", prefix),
                                    valid=verify_error is None, reused_from=cards[0] + "/ORIGINAL_REPLAY" if i else None)
                write_row(f, verification)
                yield verification
                for arm, action in arms:
                    t0 = time.perf_counter()
                    tape = list(prefix)
                    effect = []
                    legal = False
                    reused = None
                    try:
                        if action is None:
                            result = dict(status="not_applicable", won=None, error="legal control absent")
                        elif verify_error:
                            result = dict(status="blocked", won=None, error="original replay failed")
                        else:
                            idx = action["index"]
                            if idx in cache:
                                result, tape, deck_after, reused = cache[idx]
                                effect = validate_effect(screen, arm, action, screen["deck"], deck_after)
                                legal = True
                            else:
                                restore_root(rt, game["request"], prefix, screen["root_sha256"], screen["state_sha256"])
                                after = step_checked(rt, screen, idx)
                                tape.append(idx)
                                deck_after = rt.deck()
                                effect = validate_effect(screen, arm, action, screen["deck"], deck_after)
                                legal = True
                                result = play_tail(rt, after, tape)
                                if result["status"] in {"complete", "policy_cutoff"}:
                                    cache[idx] = (result, tape, deck_after, f"{card}/{arm}")
                    except Exception as exc:
                        result = error_outcome(rt, exc, tape)
                    row = dict(**base, arm=arm, action=action, legal=legal, deck_change=effect, result=result,
                               tape=tape, valid=legal and result["status"] == "complete", reused_from=reused,
                               elapsed_seconds=round(time.perf_counter() - t0, 4), completed_at=timestamp())
                    write_row(f, row)
                    print(f"branch {card} {arm} {result['status']} {row['elapsed_seconds']:.2f}s", flush=True)
                    yield row


def play_indices(actions, target, upgrade=None):
    return {a["index"] for a in actions if a["kind"] == "PLAY_CARD" and a.get("card_id") == target
            and (upgrade is None or a.get("upgrade") == upgrade)}


def constructed_spec(card, seed="FE11490000", upgraded=0, act=1, encounter="weak"):
    # Standard Fool bow and a small deck ensure a testable hand. The test provenance is explicit.
    return dict(character="FOOL", ascension=10, seed=seed, act=act - 1, encounter=encounter,
                deck=[dict(id=card, upgrades=upgraded),
                      dict(id="SADNESS" if card == "OPTIMISM" else "STRIKE_FOOL"),
                      dict(id="DEFEND_FOOL"), dict(id="FOOLISH_SHOT"), dict(id="HOBBLING_SHOT")])


def generated_tarot_node(rt, tarot_ids):
    """Use actual Mythic Form generation in a native standalone Fool fight."""
    spec = constructed_spec("MYTHIC_FORM", seed="FE11490021")
    req = combat_request(spec, rt.obs_format)
    eval_seeds([spec["seed"]])
    obs = rt.reset(req)
    tape, seen = [], set()
    while obs.in_combat and not obs.done and not obs.stuck and len(tape) < 80:
        seen.update(e[1] for e in meta(obs)["events"] if e[0] == "generated" and e[1] in tarot_ids)
        actions = candidates(rt, obs)
        eligible = [a for a in actions if a.get("card_id") in seen and a["kind"] == "PLAY_CARD"
                    and a["vocab_index"] != 1]
        if eligible and any(a["kind"] == "END_TURN" for a in actions):
            a = min(eligible, key=lambda a: (a["card_id"] != "THE_HIEROPHANT", a["index"]))
            return dict(card_id=a["card_id"], upgrade=a["upgrade"], seed=spec["seed"],
                        act=1, floor=int(obs.floor), source="constructed_generation", step=len(tape),
                        request=req, prefix=tape, root_sha256=frame_hash(obs), state_sha256=signature(rt.state()),
                        generator="MYTHIC_FORM", generated_candidates=sorted(seen), room=meta(obs)["room"])
        if not tape:
            force = play_indices(actions, "MYTHIC_FORM")
            if not force:
                return None
            act = min(force)
        else:
            ranked = rt.rank(obs, "combat")
            if not ranked:
                break
            act = ranked[0]
        tape.append(act)
        obs = rt.step(act)
    return None


def locate_constructed(rt, card, spec):
    req = combat_request(spec, rt.obs_format)
    eval_seeds([spec["seed"]])
    tape = []
    obs = rt.reset(req)
    while obs.in_combat and not obs.done and not obs.stuck and len(tape) < 150:
        actions = candidates(rt, obs)
        targets = play_indices(actions, card)
        ranked = rt.rank(obs, "combat")
        if targets and any(i not in targets for i in ranked):
            state = rt.state()
            return dict(card_id=card, upgrade=actions[next(iter(targets))]["upgrade"], seed=spec["seed"],
                        act=spec["act"] + 1, floor=int(obs.floor), source="constructed_combat",
                        step=len(tape), request=req, prefix=tape, root_sha256=frame_hash(obs),
                        state_sha256=signature(state), state=state, room=meta(obs)["room"])
        if not ranked:
            break
        tape.append(ranked[0])
        obs = rt.step(ranked[0])
    return None


def combat_arm(rt, node, arm, ban):
    t0 = time.perf_counter()
    prefix = node["prefix"]
    obs = restore_root(rt, node["request"], prefix, node["root_sha256"])
    state = rt.state()
    root_state = signature(state)
    if root_state != node["state_sha256"] or ("state" in node and state != node["state"]):
        raise InvalidState(f"Restored combat differs from the source state or RNG streams: "
                           f"expected {node['state_sha256']}, observed {root_state}")
    root_actions = candidates(rt, obs)
    names = play_indices(root_actions, node["card_id"], node["upgrade"])
    if not names:
        raise InvalidState("Target was not a legal play in the recovered hand")
    mode = node["request"]["mode"]
    ranked = rt.rank(obs, mode)
    force = arm == "PLAY_TARGET"
    first = next((i for i in ranked if (i in names) == force), None)
    if first is None:
        raise InvalidState("Paired non-target alternative absent")
    original_wins = obs.combats_won
    counters = CombatCounts()
    tape = []
    action = first
    suppress = not force
    while True:
        if suppress and int(obs.cand_ints[action, 0]) == 1 and ban == "turn":
            suppress = False
        tape.append(action)
        obs = rt.step(action)
        counters.visit(obs, capture_playable=False)
        if (obs.stuck or obs.done or not obs.in_combat or obs.combats_won > original_wins
                or len(tape) >= MAX_STEPS or not obs.num_actions):
            break
        blocked = play_indices(candidates(rt, obs), node["card_id"], node["upgrade"]) if suppress else ()
        action, obs = rt.pick(obs, mode, blocked)
        if len(tape) % 32 == 0:
            rt.monitor.check()
    result = outcome(obs, len(tape))
    if not obs.done and not obs.stuck and (not obs.in_combat or obs.combats_won > original_wins):
        if obs.combats_won == original_wins:
            raise InvalidState("Left combat without a verified win")
        result.update(status="complete", won=True)
        result.pop("error", None)
    if result["status"] == "complete":
        result["survived"] = bool(result["won"])
    counts = counters.export()
    generated = Counter()
    for row in counts:
        if row["generated"]:
            generated[row["card_id"]] += row["generated"]
    result.update(potions_used=counters.potions, target_triggers=sum(c["plays"] for c in counts
                                      if (c["card_id"], c["upgrade"]) == (node["card_id"], node["upgrade"])),
                  generated_cards=dict(generated))
    return dict(arm=arm, root_state_sha256=root_state, action=root_actions[first], tape=tape, result=result,
                elapsed_seconds=round(time.perf_counter() - t0, 4))


def combat_eval(rt, nodes, path, ban="turn"):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        for node in nodes:
            arms = []
            for arm in ("PLAY_TARGET", "DEFER_TARGET"):
                t0 = time.perf_counter()
                try:
                    arms.append(combat_arm(rt, node, arm, ban))
                except Exception as exc:
                    arms.append(dict(arm=arm, result=error_outcome(rt, exc, []),
                                     elapsed_seconds=round(time.perf_counter() - t0, 4)))
            a, b = (x["result"] for x in arms)
            roots_match = bool(arms[0].get("root_state_sha256")) and arms[0].get("root_state_sha256") == arms[1].get("root_state_sha256")
            valid = roots_match and a["status"] == b["status"] == "complete" and a["target_triggers"] > 0
            row = dict(schema=2, record="combat_probe", card_id=node["card_id"], upgrade=node["upgrade"],
                       seed=node["seed"], act=node["act"], floor=node["floor"], source=node["source"],
                       node=node, ban=ban, identity=rt.identity, arms=arms, root_match=roots_match, valid=valid,
                       survived_delta=int(a["survived"]) - int(b["survived"]) if valid else None,
                       hp_delta=a["hp"] - b["hp"] if valid else None,
                       potion_delta=a["potions_used"] - b["potions_used"] if valid else None)
            write_row(f, row)
            print(f"probe {node['card_id']} {node['seed']} valid={valid} arm statuses={a['status']},{b['status']}", flush=True)
            yield row
