"""Verify the paired seed bank against the game's native seed normalization."""

import json
import re
import subprocess
import sys

from .common import REGRESSION, ROOT, TRAIN_SEEDS, digest, read_json, rows

EP1 = ROOT / "runs/fool-v114-fast-26000"
SMOKE_SEEDS = ("37B5GBF714HJ", "6S2YY019P2N7")
SEED_VERIFIER = ROOT / "runs/fool-v114-distill-20261128/verify_seeds.ps1"


def seed_bank(start=31000, count=200):
    if count < 1 or start < 0 or start + count > 100000:
        raise ValueError("Seed range must be within FE11400000–FE11499999")
    return [f"FE114{i:05d}" for i in range(start, start + count)]


def identities(seeds):
    result = subprocess.run(["pwsh", "-NoProfile", "-NonInteractive", "-File", str(SEED_VERIFIER)],
                            input=json.dumps(sorted(set(seeds))), encoding="utf-8", capture_output=True,
                            check=True, timeout=120)
    result = json.loads(result.stdout.strip().splitlines()[-1])
    if {r["seed"] for r in result} != set(seeds):
        raise ValueError("Native seed audit returned a different seed inventory")
    return {r["seed"]: r for r in result}


def audit(seeds):
    sys.path.insert(0, str(ROOT / "scripts"))
    from fool_v114_seed_audit import REQUIRED, discover, extract

    forbidden = re.compile(r"(?:^|[./_-])(?:env|tokens?|secrets?|credentials?|keys?|auth)(?:[./_-]|$)", re.I)
    inventory = {str(REGRESSION.relative_to(ROOT).as_posix()): set(read_json(REGRESSION)["seeds"]),
                 str(TRAIN_SEEDS.relative_to(ROOT).as_posix()): set(read_json(TRAIN_SEEDS)["seeds"]),
                 "episode_1": {row["seed"] for row in rows(EP1 / "telemetry.jsonl")},
                 "dual_smoke": set(SMOKE_SEEDS)}
    if len(inventory["episode_1"]) != 60 or not set(SMOKE_SEEDS) <= inventory[REGRESSION.relative_to(ROOT).as_posix()]:
        raise ValueError("Episode 1 or regression seed inventory is incomplete")
    protected = set().union(*inventory.values())
    for name in discover():
        if (name in inventory or forbidden.search(name) or name.startswith(("reference/", "runs/fool-v114-dual200-"))
                or ("seed" not in name.casefold() and name not in REQUIRED)):
            continue
        path = ROOT / name
        if path.is_symlink() or path.resolve() != path:
            continue
        try:
            bank = extract(name, path.read_text(encoding="utf-8-sig"))
        except (ValueError, KeyError):
            if name in REQUIRED:
                raise
            continue
        if bank:
            inventory[name] = bank
            protected.update(bank)
    # Include the demonstrably exposed baseline smoke strings as well as registered files.
    protected.update(["WARM", *(f"V114SM0KE{i}" for i in range(2, 7))])
    tested = identities(set(seeds) | protected)
    candidate = [tested[seed] for seed in seeds]
    if set(seeds) & protected or len(seeds) != len(set(seeds)):
        raise ValueError("Formal seeds overlap recorded seeds")
    for field in ("canonical", "rng_id"):
        values = {row[field] for row in candidate}
        prior = {tested[seed][field] for seed in protected}
        if len(values) != len(candidate) or values & prior:
            raise ValueError(f"Formal seeds overlap by native {field}: {values & prior}")
    if any(row["banned"] for row in candidate):
        raise ValueError("Formal bank includes a native banned seed")
    return dict(seeds=candidate, audited_sources={name: len(bank) for name, bank in sorted(inventory.items())},
                protected_unique_strings=len(protected), verifier_sha256=digest(SEED_VERIFIER))
