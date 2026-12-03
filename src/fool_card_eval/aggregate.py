"""Per-card, act and upgrade evidence tables with seed-clustered paired intervals."""

from collections import Counter, defaultdict
import csv
import random
import statistics

from .common import input_path, json_text, read_json, rows, write_json

COUNTS = ("offers", "picks", "deck_appearances", "draws", "playable_count", "plays",
          "generated", "played_opportunities", "engine_error_count", "policy_cutoff_count", "incomplete_run_count")
METADATA = ("card_id", "name_zhs", "rarity", "pool_type", "image_path", "v114_change_type",
            "vocab_index", "is_unk_in_model")
MIN_CLUSTERS = 10
COMPARISONS = {
    "reward": (("vs_skip", "TAKE_TARGET", "SKIP"), ("vs_alt", "TAKE_TARGET", "TAKE_BEST_ALT")),
    "upgrade": (("upgrade", "UPGRADE_TARGET", "NO_UPGRADE_TARGET"),),
}
EXPECTED_ARMS = {kind: {"ORIGINAL_REPLAY"} | {arm for _, left, right in comparisons for arm in (left, right)}
                 for kind, comparisons in COMPARISONS.items()}


def ratio(a, b):
    return a / b if b else None


def mean(values):
    return statistics.fmean(values) if values else None


def bootstrap(pairs, draws=2000):
    totals = Counter()
    sizes = Counter()
    for seed, delta in pairs:
        totals[seed] += delta
        sizes[seed] += 1
    if len(sizes) < MIN_CLUSTERS:
        return None, None, "insufficient_clusters"
    observations = [(totals[seed], sizes[seed]) for seed in sorted(sizes)]
    first_total, first_size = observations[0]
    if all(total * first_size == first_total * size for total, size in observations):
        return None, None, "zero_variance"
    prng = random.Random(114)
    values = []
    for _ in range(draws):
        sample = prng.choices(observations, k=len(observations))
        total = size = 0
        for wins, count in sample:
            total += wins
            size += count
        values.append(total / size)
    values.sort()
    return values[int((draws - 1) * 0.025)], values[int((draws - 1) * 0.975)], "ok"


def arm_status(row):
    if row is None:
        return "missing_arms"
    if row["result"]["status"] == "not_applicable":
        return "not_applicable_arms"
    if not (row["valid"] and row["legal"] and row["original_choice_match"]
            and row["result"]["status"] == "complete"):
        return "failed_arms"
    return "valid_arms"


def strata(card, act, up):
    return [(card, a, u) for a in (None, act) for u in (None, up)]


class Table:
    def __init__(self, catalog, source="natural"):
        self.source = source
        self.catalog = {d["card_id"]: d for d in catalog}
        self.counts = defaultdict(Counter)
        self.decks = defaultdict(dict)
        self.pairs = defaultdict(lambda: defaultdict(list))
        self.arm_counts = defaultdict(Counter)
        self.evidence = defaultdict(lambda: defaultdict(list))
        self.identity = None
        self.game_status = Counter()
        self.branch_status = Counter()
        self.replay_status = Counter()
        self.probe_status = Counter()
        self.errors_without_card = 0
        self.visited_levels = defaultdict(set)

    def keys(self, card, act, up):
        if card in self.catalog:
            self.visited_levels[card].add(up)
            return strata(card, act, up)
        return ()

    def pin(self, row):
        i = row["identity"]
        identity = {k: i[k] for k in ("game_sha256", "engine_sha256", "checkpoint_sha256",
                                     "vocab_sha256", "policy", "observation_format")}
        if self.identity is None:
            self.identity = identity
        if self.identity != identity:
            raise ValueError("Evaluation records mix incompatible game, engine, checkpoint or policy configurations")

    def add_evidence(self, key, kind, ref):
        bucket = self.evidence[key][kind]
        # Three examples per type, unique by seed and node.
        if len(bucket) < 3 and ref not in bucket:
            bucket.append(ref)

    def natural(self, row):
        self.pin(row)
        seed, result = row["seed"], row["result"]
        status = result["status"]
        self.game_status[status] += 1
        deck_keys = {key for r in row["deck_visits"] for key in self.keys(r["card_id"], r["act"], r["upgrade"])}
        if status != "complete":
            for key in deck_keys:
                self.counts[key]["incomplete_run_count"] += 1
            if status == "engine_error" and not deck_keys:
                self.errors_without_card += 1
            if status in {"engine_error", "policy_cutoff"}:
                field = "engine_error_count" if status == "engine_error" else "policy_cutoff_count"
                for key in deck_keys:
                    self.counts[key][field] += 1
            return
        for key in deck_keys:
            self.decks[key][seed] = result["won"]
        for screen in row["screens"]:
            picked = screen["candidates"][screen["selected_index"]]
            if screen["kind"] == "reward_menu" and picked["kind"] == "LEAVE":
                # Opening a card offer is counted on the deeper choice screen. Count
                # these groups here only when the policy leaves without opening them.
                for group in screen["reward_groups"]:
                    skipped = {key for c in group["cards"]
                               for key in self.keys(c["card_id"], screen["act"], c["upgrade"])}
                    for key in skipped:
                        self.counts[key]["offers"] += 1
            if screen["kind"] != "reward":
                continue
            offered = {(a["card_id"], a["upgrade"]) for a in screen["candidates"] if a["kind"] == "PICK_CARD_REWARD"}
            screen_keys = {key for c, u in offered for key in self.keys(c, screen["act"], u)}
            for key in screen_keys:
                self.counts[key]["offers"] += 1
            if picked["kind"] == "PICK_CARD_REWARD":
                for key in self.keys(picked["card_id"], screen["act"], picked["upgrade"]):
                    self.counts[key]["picks"] += 1
                    self.add_evidence(key, "pick", dict(seed=seed, step=screen["step"], floor=screen["floor"]))
        for combat in row["combat_counts"]:
            for key in self.keys(combat["card_id"], combat["act"], combat["upgrade"]):
                for field in ("draws", "playable_count", "plays", "generated", "played_opportunities"):
                    self.counts[key][field] += combat[field]

    def branch(self, arms):
        first = next(iter(arms.values()))
        keys = self.keys(first["card_id"], first["node"]["act"], first["upgrade"])
        for row in arms.values():
            status = row["result"]["status"]
            self.branch_status[status] += 1
            if status in {"engine_error", "policy_cutoff"}:
                field = "engine_error_count" if status == "engine_error" else "policy_cutoff_count"
                for key in keys:
                    self.counts[key][field] += 1
        replay = arms.get("ORIGINAL_REPLAY")
        verified = bool(replay and replay["valid"] and replay["original_choice_match"]
                        and replay["result"]["status"] in {"complete", "policy_cutoff"})
        self.replay_status["verified" if verified else "missing" if replay is None else "failed"] += 1
        for label, left, right in COMPARISONS[first["kind"]]:
            states = [arm_status(arms.get(arm)) for arm in (left, right)]
            for key in keys:
                self.arm_counts[key, label].update(states)
            if not verified or states != ["valid_arms", "valid_arms"]:
                continue
            a, b = (arms[arm]["result"] for arm in (left, right))
            dw, df, dh = (int(a[k]) - int(b[k]) for k in ("won", "floor", "hp"))
            for key in keys:
                self.pairs[key][label].append((first["seed"], dw, df, dh))
                self.add_evidence(key, label, dict(seed=first["seed"], step=first["node"]["step"],
                                                   floor=first["node"]["floor"], delta_win=dw,
                                                   delta_floor=df, delta_hp=dh, source=first["source"]))

    def probe(self, row):
        self.pin(row)
        keys = self.keys(row["card_id"], row["act"], row["upgrade"])
        for arm in row["arms"]:
            status = arm["result"]["status"]
            self.probe_status[status] += 1
            if status in {"engine_error", "policy_cutoff"}:
                field = "engine_error_count" if status == "engine_error" else "policy_cutoff_count"
                for key in keys:
                    self.counts[key][field] += 1
        if row["valid"]:
            for key in keys:
                self.pairs[key]["combat"].append((row["hp_delta"], row["survived_delta"], row["potion_delta"]))
                self.add_evidence(key, "combat", dict(seed=row["seed"], step=row["node"]["step"],
                                                      floor=row["floor"], delta_hp=row["hp_delta"],
                                                      source=row["source"]))

    def export(self):
        for card, metadata in self.catalog.items():
            levels = sorted(set(range(metadata["max_upgrade"] + 1)) | self.visited_levels[card])
            for act in (None, 1, 2, 3):
                for up in (None, *levels):
                    yield self.row(card, act, up, metadata)

    def row(self, card, act, up, metadata):
        key = (card, act, up)
        counts = {k: self.counts[key][k] for k in COUNTS}
        decks = self.decks[key]
        counts["deck_appearances"] = len(decks)
        p = self.pairs[key]
        comparisons = {}
        for label, metric in (("vs_skip", "delta_wr_vs_skip"), ("vs_alt", "delta_wr_vs_alt"),
                              ("upgrade", "upgrade_delta_wr")):
            pairs = p[label]
            low, high, status = bootstrap((seed, win) for seed, win, _, _ in pairs)
            arm_counts = self.arm_counts[key, label]
            comparisons.update({
                metric: mean([r[1] for r in pairs]),
                f"{metric}_ci95_low": low, f"{metric}_ci95_high": high,
                f"{label}_ci_status": status,
                f"{label}_seed_clusters": len({r[0] for r in pairs}),
                f"{label}_flip_count": sum(r[1] != 0 for r in pairs),
                **{f"{label}_{field}": arm_counts[field]
                   for field in ("failed_arms", "missing_arms", "not_applicable_arms")},
            })
        return dict(
            **{k: metadata[k] for k in METADATA}, source=self.source, act=act, upgrade=up, **counts,
            pick_rate=ratio(counts["picks"], counts["offers"]),
            deck_win_rate=ratio(sum(decks.values()), len(decks)),
            play_rate=ratio(counts["played_opportunities"], counts["playable_count"]),
            cf_pairs=len(p["vs_skip"]), cf_seed_clusters=comparisons["vs_skip_seed_clusters"],
            cf_alt_pairs=len(p["vs_alt"]), upgrade_cf_pairs=len(p["upgrade"]),
            delta_floor_vs_skip=mean([r[2] for r in p["vs_skip"]]),
            delta_hp_vs_skip=mean([r[3] for r in p["vs_skip"]]),
            **comparisons,
            combat_probe_n=len(p["combat"]), combat_hp_delta=mean([r[0] for r in p["combat"]]),
            combat_survival_delta=mean([r[1] for r in p["combat"]]),
            combat_potion_delta=mean([r[2] for r in p["combat"]]),
            evidence_seeds=dict(self.evidence[key]),
        )


def aggregate(out, catalog, telemetry, branches, probes, include_directed=False):
    metadata = read_json(input_path(catalog, ".json"))
    tables = {"natural": Table(metadata)}
    excluded = defaultdict(Counter)
    game_keys = set()
    identity = tables["natural"]

    def table_for(row):
        source = row["source"]
        if source != "natural" and not include_directed:
            excluded[source][row["record"]] += 1
            return None
        if source not in tables:
            tables[source] = Table(metadata, source)
        identity.pin(row)
        return tables[source]

    for path in telemetry:
        for row in rows(path):
            table = table_for(row)
            if table is None:
                continue
            key = row["source"], row["seed"]
            if key in game_keys:
                raise ValueError(f"Duplicate telemetry seed {key}")
            game_keys.add(key)
            table.natural(row)
    groups = defaultdict(dict)
    finished = set()
    for path in branches:
        for row in rows(path):
            table = table_for(row)
            if table is None:
                continue
            node = row["node"]
            key = (row["source"], row["seed"], row["card_id"], row["upgrade"], row["kind"],
                   node["step"], node["root_sha256"])
            arm = row["arm"]
            expected = EXPECTED_ARMS[row["kind"]]
            if key in finished or arm in groups[key] or arm not in expected:
                raise ValueError(f"Duplicate or unexpected branch arm {key}/{arm}")
            # Only incomplete groups stay resident, with scalar results and root coordinates.
            groups[key][arm] = {
                **{k: row[k] for k in ("source", "seed", "card_id", "upgrade", "kind", "valid")},
                "node": {k: node[k] for k in ("step", "act", "floor")},
                "legal": row.get("legal"),
                "original_choice_match": row["verification"]["original_choice_match"],
                "result": {k: row["result"].get(k) for k in ("status", "won", "floor", "hp")},
            }
            if groups[key].keys() == expected:
                table.branch(groups.pop(key))
                finished.add(key)
    for key, group in groups.items():
        tables[key[0]].branch(group)
    seen_probes = set()
    for path in probes:
        for row in rows(path):
            table = table_for(row)
            if table is None:
                continue
            key = (row["source"], row["seed"], row["card_id"], row["upgrade"],
                   row["node"]["step"], row["node"]["root_sha256"], row["ban"])
            if key in seen_probes:
                raise ValueError(f"Duplicate probe {key}")
            seen_probes.add(key)
            table.probe(row)

    result = [row for source in sorted(tables, key=lambda s: (s != "natural", s))
              for row in tables[source].export()]
    summary = out / "card_eval_summary.json"
    spreadsheet = out / "card_eval_summary.csv"
    if summary.exists() or spreadsheet.exists():
        raise FileExistsError("Summary output already exists")
    write_json(summary, result)
    with spreadsheet.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows({**r, "evidence_seeds": json_text(r["evidence_seeds"])} for r in result)
    write_json(out / "aggregation_report.json", dict(
        identity=identity.identity, rows=len(result), natural_status=identity.game_status,
        branch_arm_status=identity.branch_status, combat_arm_status=identity.probe_status,
        engine_errors_without_card=identity.errors_without_card,
        incomplete_run_count=sum(n for status, n in identity.game_status.items() if status != "complete"),
        sources={source: dict(
            telemetry_status=table.game_status, branch_arm_status=table.branch_status, combat_arm_status=table.probe_status,
            original_replay_status=table.replay_status,
            incomplete_run_count=sum(n for status, n in table.game_status.items() if status != "complete"),
            engine_errors_without_card=table.errors_without_card,
        ) for source, table in sorted(tables.items())},
        excluded_rows_by_source=excluded, includes_directed=include_directed,
        minimum_distinct_seeds_for_ci95=MIN_CLUSTERS,
        play_rate="played direct instance-turn opportunities divided by legal instance-turn opportunities",
        decks="unique completed natural seeds with the permanent card observed in the stratum",
        error_attribution="natural errors attributed to observed permanent cards; branch/probe errors attributed to target",
    ))
    return result
