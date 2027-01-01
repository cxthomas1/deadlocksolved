"""What an optional item replaces: the buy of the order that its buyers most often go without.

Souls are limited, so whoever buys one item goes without another. For every item an order does not
hold, this stage compares players of that build once they have spent the same: which buy of the
order do those with the item lack more often than those without it? Only swaps that the shop allows
count, with the rest of the order as it is, also the buys of a long game that the page puts after it.

Where nothing at about the same time is clearly skipped, a later buy of a similar price often is:
players buy the item early and go without the other one. Else the page only says after which buy
the item usually comes.

It runs after the builds, only reads what they left behind and writes one file of its own. The
page goes without this part if the file is missing or belongs to other builds.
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

log = logging.getLogger(__name__)

FEW = (
    40  # buyers of the item needed on one side of the comparison, else ask all of the hero's games
)
NEAR = 3200  # souls between the usual time of the item and the buy it replaces, ...
FAR = 0.4  # ... or this share of what was spent by then, late in the game
CLEAR = 2.0  # standard errors from which the players' choice counts as clear
LESS = 0.05  # a later buy must be this much rarer among those with the item, ...
ALIKE = 2  # ... and at most this many times dearer or cheaper


def _key(path: list[dict]) -> list:
    return [[p["item"], [x["item"] for x in p["sell"]]] for p in path]


def bought_by(g: HeroGames) -> tuple[np.ndarray, np.ndarray]:
    """(players, items) souls spent when each item was first bought, and all each player spent."""
    first, far = np.full((g.n, len(g.index)), np.inf), np.zeros(g.n)
    np.minimum.at(first, (g.b_player, g.b_item), g.b_spent.astype(float))
    np.maximum.at(far, g.b_player, g.b_spent)
    return first, far


def swap(path: list[dict], at: int, item: int, catalog) -> dict | None:
    """The order with `item` in place of buy number `at` (from 0), or None if it is not legal."""
    old, steps, most = path[at]["item"], [], BASE_SLOTS
    if item in catalog.ancestors(old) or old in catalog.ancestors(item):
        return None  # a part of it, or made from it: that is no swap
    for n, p in enumerate(path):
        most = max(most, len(bytype._inventory(path[: n + 1], np.inf)))
        sold = tuple(item if x["item"] == old else x["item"] for x in p["sell"])
        steps.append(Step(item if n == at else p["item"], sold, most))
    done = walk(catalog, steps)
    if any(r.problems for r in done):
        return None
    dearer = [n for n, (p, r) in enumerate(zip(path, done, strict=True)) if r.price > p["price"]]
    out = {"buy": at, "costs": done[at].price - path[at]["price"]}
    for n in dearer:
        if n > at:  # what the old item would have gone into
            out |= {"then": n, "more": done[n].price - path[n]["price"]}
            break
    return out


def usual_place(path: list[dict], usual: float) -> int:
    """After how many buys of the order an item comes that is usually bought at `usual` souls."""
    return int((np.cumsum([p["price"] for p in path]) <= usual).sum())


def ahead(path: list[dict], after: int, at: int, item: int, catalog) -> bool:
    """Is it legal to buy `item` after `after` buys and then to skip buy number `at` (from 0)?

    Nothing else may get dearer, and the skipped one may not be an upgrade: its parts would lie idle.
    """
    old, steps, prices, most = path[at]["item"], [], [], BASE_SLOTS
    if path[at]["from"] or item in catalog.ancestors(old) or old in catalog.ancestors(item):
        return False
    for n, p in enumerate(path):
        if n == after:
            steps.append(Step(item, (), most))
            prices.append(np.inf)
        most = max(most, len(bytype._inventory(path[: n + 1], np.inf)))
        if n != at:
            sold = tuple(item if x["item"] == old else x["item"] for x in p["sell"])
            steps.append(Step(p["item"], sold, most))
            prices.append(p["price"])
    done = walk(catalog, steps)
    return not any(r.problems or r.price > p for r, p in zip(done, prices, strict=True))


def later(first, far, path: list[dict], after: int, k: int, index) -> dict | None:
    """The later buy that players with the item most often go without, if any is clear."""
    catalog, item = index.catalog, int(index.ids[k])
    spent, best, cost = np.cumsum([p["price"] for p in path]), None, catalog[item].cost
    for at in range(after, len(path)):
        old = catalog[path[at]["item"]].cost
        if max(old, cost) > ALIKE * min(old, cost) or not ahead(path, after, at, item, catalog):
            continue
        less, se, n = skipped(first, far, k, index.pos[path[at]["item"]], spent[at] + cost)
        if n >= FEW and less > max(CLEAR * se, LESS) and (not best or less > best["less"]):
            costs = cost - path[at]["price"]
            best = {"buy": at, "costs": int(costs), "less": round(float(less), 3), "after": after}
    return best


def skipped(first, far, k: int, old: int, souls: float) -> tuple[float, float, int]:
    """How much rarer `old` is among players with item `k`, once all have spent `souls`."""
    there = far >= souls
    has, y = first[there, k] <= souls, first[there, old] <= souls
    n = int(min(has.sum(), (~has).sum()))
    if n < 2:
        return 0.0, np.inf, n
    a, b = y[has], y[~has]
    return b.mean() - a.mean(), float(np.sqrt(a.var() / len(a) + b.var() / len(b))), n


def replaces(first, far, path: list[dict], k: int, index, late=()) -> dict | None:
    """The buy that an item takes the place of, or None if players do not clearly skip any.

    `late`: the long-game buys after the order. None of them is replaced, but all must still work.
    """
    catalog, buyers = index.catalog, np.isfinite(first[:, k])
    if buyers.sum() < FEW:
        return None
    item, usual = int(index.ids[k]), float(np.median(first[buyers, k]))
    spent, rows = np.cumsum([p["price"] for p in path]), []
    for at, p in enumerate(path):
        if abs(spent[at] - usual) > max(NEAR, FAR * usual):
            continue
        if not (new := swap([*path, *late], at, item, catalog)):
            continue
        # One purchase later, so that there was time for both.
        souls = max(usual, spent[at]) + catalog[item].cost
        less, se, n = skipped(first, far, k, index.pos[p["item"]], souls)
        if n >= FEW and less > CLEAR * se:
            rows.append((abs(catalog[p["item"]].cost - catalog[item].cost), -less, at, new))
    if not rows:
        return None
    # Of the buys they skip, one of the same price, else the nearest.
    _, less, _, new = min(rows, key=lambda r: r[:3])
    return new | {"less": round(-float(less), 3), "usual": round(usual)}


def check(g: HeroGames, mine: np.ndarray, path: list[dict], late=()) -> dict:
    """For every item the order lacks: what it replaces, else after which buy it comes."""
    held = {p["item"] for p in [*path, *late]}
    parts = {a for i in held for a in g.index.catalog.ancestors(i)}
    first, far = bought_by(g)
    own, out = (first[mine], far[mine]), {}
    for k, item in enumerate(map(int, g.index.ids)):
        if item in held or item in parts:
            continue
        few = np.isfinite(own[0][:, k]).sum() < FEW
        games = (first, far) if few else own
        if found := replaces(*games, path, k, g.index, late):
            out[item] = found
            continue
        bought = games[0][np.isfinite(games[0][:, k]), k]
        if len(bought) < FEW:
            continue
        usual, whole = float(np.median(bought)), [*path, *late]
        after = usual_place(whole, usual)
        found = later(*games, whole, after, k, g.index) or {"after": after}
        out[item] = found | {"usual": round(usual)}
    return out


def _late(row: dict) -> list[dict]:
    """The long-game buys the page shows after this order."""
    return row.get("longer", {}).get("path", [])


def _for(g, mine, path: list[dict], late: list[dict]) -> dict:
    return {"for": _key([*path, *late]), "items": check(g, mine, path, late)}


def _hero_pass(args) -> tuple[int, dict]:
    hid, saved, types, late = args
    g = build._load(hid)
    bytype._check_items(g, hid, saved["styles"])
    style, (kinds, _) = np.load(build._style_file(hid)), bytype.label(g)
    out = {"tabs": {}, "types": {}}
    for n, s in enumerate(saved["styles"]):
        if s.get("path"):
            out["tabs"][n] = _for(g, style == n, s["path"], late["tabs"][n])
    for name, s in types.items():
        if s.get("path"):
            kind = list(bytype.TYPES).index(name) if name in bytype.TYPES else None
            mine = bytype._is(kinds, kind)
            out["types"][name] = _for(g, mine, s["path"], late["types"].get(name, []))
    return hid, out


def run(work: Path, assets: Assets, builds: Path, types: Path, long: Path, timing: Path, out: Path):
    """Write one file. Changes nothing in the other folders."""
    built_at = json.loads((builds / "summary.json").read_text())["built_at"]
    typed = render.load_extra(types, built_at)[1]
    heroes = [h for h in assets.heroes if (builds / f"{h}.json").exists()]
    # The orders as the page shows them, with the long-game buys that `timing` left in.
    late = {
        h["id"]: {
            "tabs": [_late(s) for s in h["styles"]],
            "types": {t: _late(s) for t, s in h.get("types", {}).items()},
        }
        for h in render.page_data(assets, builds, types, long, timing=timing)["heroes"]
    }
    saved = {h: json.loads((builds / f"{h}.json").read_text()) for h in heroes}
    jobs = [(h, saved[h], typed.get(h, {}), late[h]) for h in heroes]
    os.environ["OPENBLAS_NUM_THREADS"] = "1"  # as in build.run
    fresh = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(build.WORKERS, fresh, build._init, (work, assets)) as pool:
        data = {"made_from": built_at, "heroes": dict(pool.map(_hero_pass, jobs))}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(out)
    rows = [x for h in data["heroes"].values() for part in h.values() for x in part.values()]
    log.info(
        "found what %d items replace, for %d orders", sum(len(x["items"]) for x in rows), len(rows)
    )
    return data


def add(file: Path | None, built_at: int, heroes: list[dict]) -> None:
    """Put it next to the orders of the page. Changes nothing else, whatever is wrong."""
    if not file or not file.exists():
        return
    found, other = [], 0
    try:
        data = json.loads(file.read_text())
        if data["made_from"] != built_at:
            log.warning("optional items replace nothing, run `deadlock-solved instead`: old builds")
            return
        for hero in heroes:
            mine = data["heroes"].get(str(hero["id"]))
            if not mine:
                continue
            rows = [(mine["tabs"].get(str(n)), s) for n, s in enumerate(hero["styles"])]
            rows += [(mine["types"].get(t), s) for t, s in hero.get("types", {}).items()]
            for x, s in rows:
                if not x or not s.get("path"):
                    continue
                if x["for"] != _key([*s["path"], *_late(s)]):
                    other += 1
                    continue
                shown = {r["item"] for k in ("situational", "counters") for r in s.get(k, [])}
                shown |= {r["item"] for r in s.get("longer", {}).get("early", [])}
                found.append((s, {i: r for i, r in x["items"].items() if int(i) in shown}))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        log.warning("optional items replace nothing, run `deadlock-solved instead`: %r", e)
        return
    if other:
        log.warning("%d orders have changed since, run `deadlock-solved instead`", other)
    for s, instead in found:
        s["instead"] = instead
