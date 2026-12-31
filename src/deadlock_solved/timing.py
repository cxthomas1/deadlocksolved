"""Which long-game buys come later than anybody really buys them.

`longgame.py` goes on with what most players of long games own. Some of them bought that item
long before, so it can end up tens of thousands of souls too late. This stage asks, for each of
those buys: of the players who got this far without the item, how many still buy it?

It runs after `longgame.py`, only reads what the others left behind and writes one file of its
own. The page goes without this part if the file is missing or belongs to other builds.

Another question was tried on unseen matches: how many of an item's owners bought it this late.
That mostly found items which few games are long enough for, so it is not used.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import build, bytype, render
from .assets import Assets
from .economy import BASE_SLOTS, Step, walk
from .hero import HeroGames
from .model import NEVER

log = logging.getLogger(__name__)

HARDLY = 0.05  # a buy is too late if fewer of the players still without the item go on to buy it
ENOUGH = 100  # players without it who got this far, else there is no telling
OWNERS = 50  # to say when it is usually bought


def _order(path: list[dict]) -> list:
    return [[p["item"], [x["item"] for x in p["sell"]]] for p in path]


def look(g: HeroGames, mine: np.ndarray, item: int, spent: float) -> dict | None:
    """How the players of one build treat an item once they have spent this much."""
    k = g.index.pos[item]
    far = np.zeros(g.n)
    np.maximum.at(far, g.b_player, g.b_spent)
    rows = (g.b_item == k) & mine[g.b_player]
    late = rows & (g.b_spent - g.b_price >= spent)
    had, buys = np.zeros(g.n, bool), np.zeros(g.n, bool)
    had[g.b_player[rows & ~late]] = True
    buys[g.b_player[late]] = True
    without = mine & (far > spent) & ~had
    if without.sum() < ENOUGH or rows.sum() < OWNERS:
        return None
    return {
        "item": item,
        "without": int(without.sum()),
        "later": int((without & buys).sum()),
        "usual": round(float(np.median(g.b_spent[rows]))),
        "rate": round(float((g.bought_at[mine, k] < NEVER).mean()), 3),
    }


def too_late(found: dict | None, spent: float) -> bool:
    return bool(found) and found["later"] < HARDLY * found["without"] and found["usual"] < spent


def _without(saved, late, gone: set[int], top: int, kind, index) -> list[dict] | None:
    """The long-game buys without these items, or None if the order does not work without them."""
    catalog, value = index.catalog, bytype._by_type(index)
    whole, rest = [*saved, *late], [p for p in late if p["item"] not in gone]
    slots, most = {}, BASE_SLOTS
    for n, p in enumerate(whole, 1):  # never more slots than the order itself uses by then
        most = max(most, len(bytype._inventory(whole[:n], np.inf)))
        slots[p["item"]] = most
    order = [*saved, *rest]
    steps = [Step(p["item"], tuple(x["item"] for x in p["sell"]), slots[p["item"]]) for p in order]
    done = walk(catalog, steps)[len(saved) :]
    if not done or done[-1].total_needed < top or any(r.problems for r in done):
        return None
    timed = [(p["total"], p["time"]) for p in whole if p.get("time") is not None]
    out = []
    for p, r in zip(rest, done, strict=True):
        if [x.id for x in r.merged] != p["from"]:
            return None  # it is built from one of those items
        held = value[[index.pos[i] for i in r.held]].sum(0)
        if kind is not None and not (
            held[kind] - np.delete(held, kind).max() >= bytype.LEAD * held.sum()
        ):
            return None
        when = p["time"] and float(np.interp(r.total_needed, *zip(*timed, strict=True)))
        out.append(p | {"price": r.price, "total": r.total_needed, "time": when})
    return out


def check(g: HeroGames, mine, saved: list[dict], late: list[dict], top: int, kind) -> dict | None:
    """What to change about the long-game buys of one order, or None if they are fine."""
    spent, found = sum(p["price"] for p in saved), []
    for p in late:
        x = look(g, mine, p["item"], spent)
        if too_late(x, spent):
            found.append(x)
        spent += p["price"]
    if not found:
        return None
    path, early, stays = late, [], []
    for x in found:  # one by one: an order may work without one of them, but not without another
        new = _without(saved, late, {y["item"] for y in [*early, x]}, top, kind, g.index)
        if new is None:
            stays.append(x)
        else:
            path, early = new, [*early, x]
    held = bytype._inventory([*saved, *path], np.inf)
    final = sorted(held, key=[p["item"] for p in [*saved, *path]].index)
    out = {"after": _order(saved), "late": _order(late), "early": early, "stays": stays}
    return out | {"path": path, "final": final}


def _hero_pass(args) -> tuple[int, dict]:
    hid, saved, types, late, top = args
    g = build._load(hid)
    bytype._check_items(g, hid, saved["styles"])
    style, (kinds, _) = np.load(build._style_file(hid)), bytype.label(g)
    out = {"tabs": {}, "types": {}}
    for key, x in late["tabs"].items():
        path = saved["styles"][int(key)]["path"]
        if found := check(g, style == int(key), path, x["path"], top, None):
            out["tabs"][key] = found
    for name, x in late["types"].items():
        kind = list(bytype.TYPES).index(name) if name in bytype.TYPES else None
        mine = bytype._is(kinds, kind)
        if found := check(g, mine, types[name]["path"], x["path"], top, kind):
            out["types"][name] = found
    return hid, out


def run(work: Path, assets: Assets, builds: Path, types: Path, long: Path, out: Path) -> dict:
    """Write one file. Changes nothing in the other folders."""
    built_at = json.loads((builds / "summary.json").read_text())["built_at"]
    facts, late = render.load_extra(long, built_at)
    if not facts:
        raise ValueError("no long-game buys for these builds, run `deadlock-solved long` first")
    typed = render.load_extra(types, built_at)[1]
    heroes = [h for h in assets.heroes if h in late]
    saved = {h: json.loads((builds / f"{h}.json").read_text()) for h in heroes}
    jobs = [(h, saved[h], typed.get(h, {}), late[h], facts["top"]) for h in heroes]
    os.environ["OPENBLAS_NUM_THREADS"] = "1"  # as in build.run
    fresh = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(build.WORKERS, fresh, build._init, (work, assets)) as pool:
        pages = dict(pool.map(_hero_pass, jobs))
    data = {"made_from": built_at, "heroes": pages}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(out)
    rows = [x for p in pages.values() for part in p.values() for x in part.values()]
    log.info("too late: %d buys taken out of %d orders, %d more only marked",
             sum(len(x["early"]) for x in rows), len(rows), sum(len(x["stays"]) for x in rows))  # fmt: skip
    return data


def add(file: Path | None, built_at: int, heroes: list[dict]) -> None:
    """Change the long-game buys the page shows. Never the builds, and nothing if all is not well."""
    if not file or not file.exists():
        return
    found = []
    try:
        data = json.loads(file.read_text())
        if data["made_from"] != built_at:
            log.warning("no timing check, run `deadlock-solved timing`: it is for older builds")
            return
        for hero in heroes:
            mine = data["heroes"].get(str(hero["id"]))
            if not mine:
                continue
            rows = [(mine["tabs"].get(str(i)), s) for i, s in enumerate(hero["styles"])]
            rows += [(mine["types"].get(t), s) for t, s in hero.get("types", {}).items()]
            for x, s in rows:
                if not x or "longer" not in s:
                    continue
                if x["after"] == _order(s["path"]) and x["late"] == _order(s["longer"]["path"]):
                    marks = {y["item"]: y for y in x["stays"]}
                    path = [
                        p | ({"early": marks[p["item"]]} if p["item"] in marks else {})
                        for p in x["path"]
                    ]
                    new = {"path": path, "final": x["final"], "early": x["early"]}
                    found.append((s, s["longer"] | new))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        log.warning("no timing check, run `deadlock-solved timing`: %r", e)
        return
    for s, longer in found:
        s["longer"] = longer
