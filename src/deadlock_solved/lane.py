"""Lane healing: which healing items players of a hero buy in the first ten minutes.

Runs after the builds and only reads them: it writes one file of its own, and the page goes without
this part if the file is missing or belongs to other builds. The counts come ready from the API,
with the same rank, mode and time window as the builds, so no match has to be downloaded for it.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

from . import config
from .assets import Assets

log = logging.getLogger(__name__)
DAY = 86400
LANE = 600  # seconds: what the page calls the lane
MAX_TIER = 1  # a quick 800 souls (the owner's rule): no Bullet or Spirit Lifesteal
MIN_GAMES = 500  # of a hero, else there is nothing to say
KEEP = 0.01  # share of players below which an item is not even kept
COMMON = 0.03  # an option is bought by at least this share of players,
STAPLE = 0.10  # and by this many if buyers of it clearly win less
HEALS = {  # what an item says about itself in the API if healing you is its job
    "BonusHealthRegen",
    "Regeneration",
    "TotalHealthRegen",
    "HealFromHero",
    "LifestrikeHeal",
    "HealPerStack",
}
# Lifesteal is a side effect on weapon and spirit items. Regeneration "out of combat" is one
# nearly everywhere, so it does not count at all.
LIFESTEAL = {"BulletLifestealPercent", "AbilityLifestealPercentHero"}


def _positive(prop) -> bool:
    try:
        return float(prop["value"]) > 0
    except (KeyError, TypeError, ValueError):
        return False


def healing_items(assets: Assets) -> list[int]:
    """Cheap items whose job is to heal their owner, found by what they do and not by name."""
    out = []
    for i, it in assets.catalog.items.items():
        props = (assets.items.get(i) or {}).get("properties") or {}
        has = {k for k, p in props.items() if _positive(p)}
        if it.tier <= MAX_TIER and (has & HEALS or it.slot == "vitality" and has & LIFESTEAL):
            out.append(i)
    return sorted(out)


def _worth(client, healing: list[int], first: int, last: int) -> dict[int, dict]:
    """What the API says a purchase in lane adds, over all heroes: one hero has too few of them.

    It counts whole days, so the day of the patch and the last one stay out.
    """
    start, end = -(-first // DAY) * DAY, last // DAY * DAY - DAY
    if end < start:
        return {}
    params = {
        "min_unix_timestamp": start,
        "max_unix_timestamp": end,
        "min_average_badge": config.MIN_BADGE,  # leaves unranked out as well
        "half_life_days": 0,
        "max_bought_at_s": LANE,
    }
    rows = client.get_json(f"{config.API}/v1/analytics/item-wpa-stats", params)
    return {
        r["item_id"]: {"mean": r["wpa"], "low": r["wpa_low"], "high": r["wpa_high"]}
        | {"n": r["purchases"]}
        for r in rows
        if r["item_id"] in healing
        and all(math.isfinite(r[k]) for k in ("wpa", "wpa_low", "wpa_high"))
    }


def run(client, assets: Assets, builds: Path, out: Path) -> None:
    summary = json.loads((builds / "summary.json").read_text())
    first, last = summary["facts"]["first_match"], summary["facts"]["last_match"]
    healing = healing_items(assets)
    params = {
        "match_mode": config.MATCH_MODE,
        "game_mode": config.GAME_MODE,
        "min_average_badge": config.MIN_BADGE,
        "min_unix_timestamp": first,
        "max_unix_timestamp": last,
        "bucket": "hero",
        "max_bought_at_s": LANE,
        "min_matches": 1,
    }
    bought: dict[int, list[dict]] = {}
    for r in client.get_json(f"{config.API}/v1/analytics/item-stats", params):
        if r["item_id"] in healing:
            bought.setdefault(r["bucket"], []).append(r)
    heroes = {}
    for file in builds.glob("[0-9]*.json"):
        hero = json.loads(file.read_text())
        games = hero["oracle_games"]  # those of the fallback rank are not counted here
        if games < MIN_GAMES:
            continue
        rows = [
            {
                "item": r["item_id"],
                "n": r["matches"],
                "share": min(1.0, r["matches"] / games),
                "time": r["avg_buy_time_s"],
            }
            for r in bought.get(hero["id"], [])
            if r["matches"] >= KEEP * games
        ]
        heroes[hero["id"]] = {"games": games, "rows": sorted(rows, key=lambda r: -r["share"])}
    data = {"made_from": summary["built_at"], "items": healing, "heroes": heroes}
    data["worth"] = _worth(client, healing, first, last)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(out)
    log.info("lane healing for %d heroes, from %d items", len(heroes), len(healing))


def verdict(worth: dict | None) -> str:
    if not worth:
        return "not enough data"
    if worth["low"] > 0:
        return "clearly helps"
    return "clearly worse" if worth["high"] < 0 else "too close to call"


def options(path: list[dict], hero: dict, healing: set[int], worth: dict, catalog) -> dict:
    """The lane healing one order already has, and the one or two items to add to it.

    Popular with players of the hero comes first. An item whose buyers clearly win less must be a
    staple. If nothing is common, the most bought one is shown and marked.
    """
    held = {p["item"] for p in path}
    own = [
        n
        for n, p in enumerate(path)
        if p["item"] in healing and p["time"] is not None and p["time"] < LANE
    ]
    rows = [r | {"worth": worth.get(r["item"])} for r in hero["rows"] if r["item"] not in held]
    for r in rows:
        if r["worth"]:
            r["worth"] = r["worth"] | {"verdict": verdict(r["worth"])}
        r["into"] = next(
            (n for n, p in enumerate(path) if r["item"] in catalog[p["item"]].components), None
        )
    good = [
        r
        for r in rows
        if r["share"] >= (STAPLE if verdict(r["worth"]) == "clearly worse" else COMMON)
    ][:2]
    picked = good or [r | {"few": True} for r in rows[:1]]
    picked.sort(key=lambda r: -(r["worth"]["mean"] if r["worth"] else 0))
    return {"own": own, "options": picked, "games": hero["games"]}


def add(file: Path | None, built_at: int, heroes: list[dict], catalog) -> None:
    """Put the options next to every order of the page. Changes nothing else, whatever is wrong."""
    if not file or not file.exists():
        return
    try:
        data = json.loads(file.read_text())
        if data["made_from"] != built_at:
            log.warning("no lane healing, run `deadlock-solved lane`: it belongs to older builds")
            return
        healing = {i for i in data["items"] if i in catalog.items and catalog[i].tier <= MAX_TIER}
        worth = {
            int(i): {k: float(w[k]) for k in ("mean", "low", "high")}
            for i, w in data["worth"].items()
        }
        found = []
        for hero in heroes:
            mine = data["heroes"].get(str(hero["id"]))
            if not mine:
                continue
            mine = mine | {"rows": [r for r in mine["rows"] if r["item"] in healing]}
            for order in [*hero["styles"], *hero.get("types", {}).values()]:
                if order.get("path"):
                    found.append((order, options(order["path"], mine, healing, worth, catalog)))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        log.warning("no lane healing, run `deadlock-solved lane`: %r", e)
        return
    for order, healing_ in found:
        order["healing"] = healing_
