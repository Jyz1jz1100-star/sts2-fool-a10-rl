"""Join native pool membership and rendered descriptions to the PCK and R3 catalog."""

from collections import Counter
from contextlib import closing
import csv
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from .common import (CREATE_NO_WINDOW, DOTNET, GAME, GAME_COMMIT, GIB, R3, ROOT,
                     STEAM, VERSION, VOCAB, ResourceMonitor, build_native, digest, json_text,
                     native_env, out_dir, read_json, signature, vocab, write_json)

REWORKS = {"ARROW_STAB", "FLORESCENCE", "GROWTH", "HARMONIC_SHIELD", "RECALL",
           "THE_SHOT", "TRICK_SHOT", "TUNE", "WAH_KI"}
ALL_CARDS = R3 / "engine/catalog/v0.114.0/catalog.json"
OLD_CARDS = ROOT / "vendor/alphadefect-public-ref/engine/catalog/v0.113.1/catalog.json"
OLD_LOCALE = ROOT / "vendor/alphadefect-game-v0.113.0/res/localization"
PATCH_NOTES = "https://store.steampowered.com/news/app/2868840/view/680768104678031363"
# Card-specific effects and bug fixes in Mega Crit's v0.114.0 notes.
BEHAVIOR = {
    "BLOT_OUT_THE_SKY": "修复非愚者使用时不生成可发射卡的错误。",
    "BOUNCE": "灵巧不再把该次效果刚赋予的拉伸叠加到同次格挡。",
    "CHO_CHORUS": "修复自动打出哇 爆破时未触发双击。",
    "ENSEMBLE": "修复带额外打出次数的牌错误地扣除多次效果层数。",
    "KI_VERSE": "重复打出效果仅适用于哇、啾牌，移除叽牌。",
    "LULLABY": "升级不再获得固有，同时调整费用和格挡。",
    "MYTHIC_FORM": "新增虚无，升级移除虚无，生成的塔罗不再因本牌升级而升级。",
    "QUIETUS": "强化射击后不再毁掉箭矢。",
    "QUIVER": "升级改为获得固有，原升级的额外箭矢移除。",
    "SIMPLETON": "升级改为增加打出牌数，移除减费升级。",
    "THE_FOOL": "不再打出不可打出的卡牌。",
    "THE_HIEROPHANT": "移除生成卡当回合的减费。",
    "THE_SUN": "改为将两张煤灰放入抽牌堆，原效果向弃牌堆放入一张。",
    "TIMBER": "修复体型膨胀药水未影响其范围伤害的错误。",
    "WAH_SYMPHONY": "伤害只按啾、叽牌增加，移除对哇牌的计数。",
}
IL_CHANGES = {"WAH_CHO_KI": "DLL 的 OnPlay 改为先造成伤害再获得格挡，旧版顺序相反。"}
CATALOG_FIELDS = ("type", "rarity", "target", "cost", "cost_x", "star_cost", "keywords", "tags",
                  "vars", "pool", "max_upgrade", "upgrade", "signature")
PLACEHOLDER = re.compile(r"\{[^{}]*\}")


class ChangeAudit:
    def __init__(self, current_locales):
        self.current = {e["key"]: e for e in read_json(ALL_CARDS)["entities"]}
        self.prior = {e["key"]: e for e in read_json(OLD_CARDS)["entities"]}
        self.old_text = {lang: read_json(OLD_LOCALE / lang / "cards.json") for lang in current_locales}
        self.new_text = current_locales

    def compare(self, card):
        key = "CARD." + card
        now, old = self.current[key], self.prior.get(key)
        delta = {field: {"v113": old.get(field), "v114": now.get(field)} for field in CATALOG_FIELDS
                 if old is not None and old.get(field) != now.get(field)}
        text = {}
        for lang, prior in self.old_text.items():
            current = self.new_text[lang]
            for field in ("description", "title"):
                before, after = prior.get(f"{card}.{field}"), current.get(f"{card}.{field}")
                if before is not None and after is not None and before.strip() != after.strip():
                    text[f"{lang}.{field}"] = {"v1130_sha256": signature(before), "v1140_sha256": signature(after)}
        if text:
            delta["localization"] = text
        if card in BEHAVIOR:
            delta["patch_behavior"] = BEHAVIOR[card]
        if card in IL_CHANGES:
            delta["native_behavior"] = IL_CHANGES[card]
        if card == "OPTIMISM":
            return "new", "新增稀有技能，消耗手中悲伤并按张数抽牌，升级移除消耗。", delta
        if card == "TWIN_SHOT":
            return "replaced", "替换 RAPID_SHOT，发射箭矢造成 7/10 点伤害两次。", delta
        if card in REWORKS:
            label = "reworked"
        elif card in BEHAVIOR or card in IL_CHANGES or "target" in delta or "type" in delta:
            label = "behavior_changed"
        elif any(field in delta for field in CATALOG_FIELDS if field != "signature"):
            label = "stat_changed"
        elif "signature" in delta:
            label = "behavior_changed"
        elif text:
            label = "text_changed"
        else:
            label = "unchanged" if old is not None else "new"
        fields = [field for field in CATALOG_FIELDS if field in delta]
        summary = BEHAVIOR.get(card) or IL_CHANGES.get(card) or "、".join(fields + (["本地化文本"] if text else []))
        return label, summary, delta


def write_tables(out, result, replace=False):
    catalog = out / "catalog_v114.json"
    spreadsheet = out / "catalog_v114.csv"
    jpath = catalog.with_suffix(".json.pending") if replace else catalog
    cpath = spreadsheet.with_suffix(".csv.pending") if replace else spreadsheet
    write_json(jpath, result)
    with cpath.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        for row in result:
            writer.writerow({k: json_text(v) if isinstance(v, dict) else v for k, v in row.items()})
    if replace:
        os.replace(jpath, catalog)
        os.replace(cpath, spreadsheet)


def refresh_changes(out, pck_path=None):
    """Rebuild both tables using the existing verified renders and portraits."""
    out = out_dir(out)
    source, local_game = checked_pck(pck_path)
    sys.path.append(str(ROOT / "vendor/alphadefect-public-ref/tools"))
    from replay_assets import Pck
    pack = Pck(source)
    with closing(pack.f):
        audit = ChangeAudit({lang: json.loads(pack.read(f"localization/{lang}/cards.json"))
                             for lang in ("eng", "zhs")})
    cards = read_json(out / "catalog_v114.json")
    report = read_json(out / "asset_coverage_report.json")
    if (report["game_sha256"] != local_game or
            Counter(row["pool_type"] for row in cards) != {"main": 91, "token_tarot": 22, "generated": 3} or
            len({row["card_id"] for row in cards}) != 116):
        raise ValueError("The existing v0.114.0 catalog failed refresh validation")
    for row in cards:
        row["v114_change_type"], row["v114_diff_summary"], row["v114_diff"] = audit.compare(row["card_id"])
    write_tables(out, cards, replace=True)
    audit_report = dict(cards=len(cards), changes=dict(Counter(r["v114_change_type"] for r in cards)),
                        catalog_baseline="v0.113.1", localization_baseline="v0.113.0",
                        prior_catalog_sha256=digest(OLD_CARDS),
                        prior_localization_sha256={lang: digest(OLD_LOCALE / lang / "cards.json") for lang in audit.old_text},
                        patch_notes=PATCH_NOTES, game_sha256=local_game)
    pending = out / "asset_coverage_report.json.pending"
    write_json(pending, {**report, "change_audit": audit_report})
    os.replace(pending, out / "asset_coverage_report.json")
    return audit_report


def export_image(pack, row, portraits, out):
    from PIL import Image
    card = row["card_id"]
    found = []
    # The original packed portrait keeps the full dimensions. Atlas is a fallback.
    for path in (row["beta_portrait"], row["portrait"]):
        prefix = "images/atlases/card_atlas.sprites/"
        if path.startswith("res://" + prefix):
            stem = path.removeprefix("res://" + prefix).removesuffix(".tres")
            found.append(("images/packed/card_portraits/" + stem + ".png", False))
    found.extend((path, False) for path in portraits.get(card.lower(), []))
    found.extend((row[key].removeprefix("res://"), True) for key in ("beta_portrait", "portrait"))
    errors = []
    for source, atlas in dict.fromkeys(found):
        if (source if atlas else source + ".import") not in pack.files:
            continue
        try:
            image = pack.sprite(source) if atlas else pack.image(source)
            encoded = io.BytesIO()
            image.save(encoded, "PNG")
            with Image.open(encoded) as check:
                check.verify()
            dst = out / "images" / f"{card}.png"
            with dst.open("xb") as stream:
                stream.write(encoded.getvalue())
            return dst.relative_to(ROOT).as_posix(), source, None
        except (KeyError, ValueError, OSError, AttributeError) as exc:
            if isinstance(exc, FileExistsError):
                raise
            errors.append(f"{source}: {exc}")
        finally:
            if not atlas:
                pack._img.pop(source, None)
    return None, None, "; ".join(errors) or "PCK portrait missing"


def checked_pck(pck_path):
    pck_path = (Path(pck_path) if pck_path else STEAM / "SlayTheSpire2.pck").resolve()
    if pck_path.suffix.lower() != ".pck":
        raise ValueError("Expected a read-only .pck input")
    install = pck_path.parent
    identity = read_json(install / "release_info.json")
    local_game = digest(GAME / "sts2.dll")
    steam_game = digest(install / "data_sts2_windows_x86_64/sts2.dll")
    if (identity["version"], identity["commit"], steam_game) != (VERSION, GAME_COMMIT, local_game):
        raise RuntimeError("Steam resource pack and v0.114.0 engine identity mismatch")

    return pck_path, local_game


def build_catalog(out, pck_path=None, engine=None):
    out = out_dir(out)
    if any((out / name).exists() for name in ("catalog_v114.json", "catalog_v114.csv", "asset_coverage_report.json", "images")):
        raise FileExistsError(f"Catalog output already exists in {out}")
    pck_path, local_game = checked_pck(pck_path)

    sys.path.append(str(ROOT / "vendor/alphadefect-public-ref/tools"))
    from replay_assets import Pck

    engine = engine or build_native(out)
    with ResourceMonitor(out, minimum=2 * GIB, name="catalog-resources") as monitor:
        with (out / "catalog-native.stderr.log").open("xb") as log:
            with subprocess.Popen([DOTNET, engine, "catalog", VOCAB], cwd=ROOT, env=native_env(out),
                                  stdout=subprocess.PIPE, stderr=log, creationflags=CREATE_NO_WINDOW) as child:
                monitor.child = child.pid
                payload, _ = child.communicate(timeout=60)
                if child.returncode:
                    raise RuntimeError(f"Native catalog renderer exited {child.returncode}")
    native = json.loads(payload)
    if Counter(x["pool_type"] for x in native) != {"main": 91, "token_tarot": 22, "generated": 3}:
        raise RuntimeError("Unexpected native Fool/Tarot/generated pool membership")
    names = vocab()
    pack = Pck(pck_path)
    result = []
    (out / "images").mkdir()
    with closing(pack.f):
        zhs = json.loads(pack.read("localization/zhs/cards.json"))
        eng = json.loads(pack.read("localization/eng/cards.json"))
        audit = ChangeAudit({"eng": eng, "zhs": zhs})
        portraits = {}
        for path in pack.files:
            if path.startswith("images/packed/card_portraits/") and path.endswith(".png.import"):
                path = path.removesuffix(".import")
                portraits.setdefault(Path(path).stem, []).append(path)
        for row in sorted(native, key=lambda x: (x["pool_type"] != "main", x["pool_type"], x["card_id"])):
            card, pool = row["card_id"], row["pool_type"]
            key = "CARD." + card
            entity = audit.current[key]
            label, summary, delta = audit.compare(card)
            image, image_source, image_error = export_image(pack, row, portraits, out)
            idx = row["vocab_index"]
            if idx != 1 and (idx >= len(names) or names[idx] != key):
                raise RuntimeError(f"Native vocabulary mismatch for {key}: {idx}")
            unresolved = {}
            for state, field in (("base", "base_error"), ("upgraded", "upgrade_error")):
                desc = row[f"desc_{state}_zhs"]
                if row[field] or (desc and PLACEHOLDER.search(desc)):
                    unresolved[state] = {"error": row[field], "placeholders": PLACEHOLDER.findall(desc or ""),
                                         "pck_template": zhs.get(card + ".description")}
            upgrade = entity.get("upgrade") or {}
            cost = "X" if entity["cost_x"] else entity["cost"]
            result.append(dict(
                card_id=card, pool_type=pool,
                singleplayer_obtainable=pool == "main" and row["multiplayer_constraint"] != "MultiplayerOnly",
                singleplayer_availability=("starting_deck" if entity["rarity"] == "Basic" else
                                           "ancient" if entity["rarity"] == "Ancient" else "reward_or_shop")
                if pool == "main" and row["multiplayer_constraint"] != "MultiplayerOnly" else
                ("multiplayer_only" if pool == "main" else "combat_generated"),
                rarity=entity["rarity"], card_type=entity["type"],
                name_en=eng.get(card + ".title"), name_zhs=zhs.get(card + ".title"),
                cost_base=cost, cost_upgraded=("X" if cost == "X" else upgrade.get("cost")) if upgrade else None,
                max_upgrade=entity["max_upgrade"], desc_base_zhs=row["desc_base_zhs"],
                desc_upgraded_zhs=row["desc_upgraded_zhs"], description_resolution_issues=unresolved,
                v114_change_type=label, v114_diff_summary=summary, v114_diff=delta,
                vocab_index=idx, is_unk_in_model=idx == 1, image_path=image,
                image_source=image_source, image_error=image_error,
            ))

    coverage = {}
    for pool in ("main", "token_tarot", "generated"):
        group = [r for r in result if r["pool_type"] == pool]
        checks = {
            "name_zhs": lambda r: r["name_zhs"], "desc_base_zhs": lambda r: r["desc_base_zhs"],
            "desc_upgraded_zhs": lambda r: r["desc_upgraded_zhs"] or r["max_upgrade"] == 0,
            "fully_rendered": lambda r: not r["description_resolution_issues"],
            "vocab_non_unk": lambda r: not r["is_unk_in_model"], "png": lambda r: r["image_path"],
        }
        coverage[pool] = {"total": len(group), "rarities": dict(Counter(r["rarity"] for r in group)),
                          "not_upgradable": [r["card_id"] for r in group if not r["max_upgrade"]]}
        for field, check in checks.items():
            missing = [r["card_id"] for r in group if not check(r)]
            coverage[pool][field] = {"covered": len(group) - len(missing), "rate": (len(group) - len(missing)) / len(group),
                                     "missing": missing}
    write_tables(out, result)
    report = dict(version=VERSION, game_commit=GAME_COMMIT, game_sha256=local_game, vocab_sha256=digest(VOCAB),
                  source_pck=str(pck_path), pck_size_bytes=pck_path.stat().st_size,
                  png_bytes=sum(p.stat().st_size for p in (out / "images").glob("*.png")),
                  coverage=coverage)
    write_json(out / "asset_coverage_report.json", report)
    return report
