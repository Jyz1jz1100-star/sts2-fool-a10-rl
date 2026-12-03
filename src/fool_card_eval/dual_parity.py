"""Check the published search contract and the local telemetry observer."""

import argparse
from types import SimpleNamespace

from .common import GIB, ensure_headroom, rows, write_json
from .dual_batch import ARMS, OUT
from .dual_engine import Format29Runtime, HISTORY, SearchCapture
from .dual_seeds import SMOKE_SEEDS


def executed_signature(raw, tree):
    return dict(won=bool(raw["win"]), floor=raw["floor"], hp=raw["hp"], steps=raw["steps"], tree=tree)


def smoke_signature(row):
    result = row["result"]
    return dict(won=result["won"], floor=result["floor"], hp=result["hp"], steps=result["steps"],
                tree=row["search"]["tree"])


def verify(out, *, seed):
    folder = out / "smoke" / f"observer-parity-{seed}"
    folder.mkdir(parents=True)
    smoke = {r["seed"]: r for r in rows(out / "smoke" / ARMS[1] / "telemetry.jsonl")}
    archive = {r["seed"]: r for file in sorted((HISTORY / "run-20261129-040202").glob("t4-?/raw.jsonl"))
               for r in rows(file) if r["seed"] in SMOKE_SEEDS and r["sims"] == 32}
    if set(smoke) != set(archive) or set(smoke) != set(SMOKE_SEEDS):
        raise ValueError("Two complete local and historical search smoke runs are required")
    guard = SimpleNamespace(check=lambda **kw: ensure_headroom(GIB, GIB), set_engines=lambda pids: None)

    class BareCapture(SearchCapture):
        def before(self, obs, action, step):
            if step % 32 == 0:
                self.guard.check()
            self.tape.append(action)

    with Format29Runtime(out / "format29", folder, guard, capture=False) as runtime:
        capture = BareCapture(runtime.names, guard)
        raw, tree, elapsed = runtime.raw_play(seed, capture)
    bare = executed_signature(raw, tree)
    observed = smoke_signature(smoke[seed])
    receipt = dict(local_observer_seed=seed, with_observer=observed, without_observer=bare,
                   identical_local_action_tape=capture.tape == smoke[seed]["tape"],
                   identical_local_signature=bare == observed, bare_elapsed_seconds=elapsed, cases={})
    for s in SMOKE_SEEDS:
        reference = executed_signature(archive[s], archive[s]["tree"])
        observed = smoke_signature(smoke[s])
        receipt["cases"][s] = dict(t4=reference, rtx4070=observed,
                                    same_outcome_and_floor=all(reference[k] == observed[k] for k in ("won", "floor")),
                                    same_full_signature=reference == observed)
    write_json(folder / "parity.json", receipt)
    if not accepted(receipt):
        raise ValueError("Search smoke parity failed. See the captured parity receipt")
    print(f"Observer parity intact on {seed}. Both smoke settlements match archived results", flush=True)


def accepted(receipt):
    return (receipt["identical_local_signature"] is True
            and all(r["same_outcome_and_floor"] for r in receipt["cases"].values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", choices=SMOKE_SEEDS, default=SMOKE_SEEDS[1])
    verify(OUT, seed=parser.parse_args().seed)


if __name__ == "__main__":
    main()
