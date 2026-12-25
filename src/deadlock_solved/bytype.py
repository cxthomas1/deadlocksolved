"""A gun, a vitality and a spirit build for every hero, whatever the meta favours.

`build.py` finds the ways a hero is really played. This stage answers another question:
what is the best order in which one item type is the biggest? It runs after `build.py`, only
reads what that left behind and writes to its own folder, so it cannot change those builds.

The order comes from the same path builder. What differs is the games it learns from:
1. The hero's own games in which that type clearly led at 20,000 souls. No player counts
   for more than a fifth. With fewer than 20 such games, the hero's closest ones join.
2. When the type does not lead as it should, the off-type item that the fewest players own
   is taken out of those games, and the order is grown again from what they buy instead.
Item effects come from all of the hero's games, so they are as solid for a rare type.
If one of the shown styles already is a full build of that type, the page opens that one.

Right after a patch `build.py` may find too few games to recommend anything for a hero. Only
then this stage also makes a "solved" build, from all games of the hero and of any type.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
import pickle
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import build, skills
from .assets import Assets
from .effects import LANE_END, estimate
from .hero import HeroGames, ItemIndex
from .model import GRID, NEVER
from .path import PathBuilder, PathStep

log = logging.getLogger(__name__)

TYPES = {"gun": "weapon", "vitality": "vitality", "spirit": "spirit"}  # as in ItemIndex.slot
MARK = 20_000  # souls spent at which a game's type is judged; about 20 minutes in
SHARE, LEAD = 0.45, 0.05  # the type holds this much of the item value, this far ahead
END_LEAD = 0.10  # how far ahead the type must be when a typical game ends

POOL = 400  # fewer games than this are repeated up to it, so that habits can be counted
ONE_PLAYER = 0.20  # most that one player's games may count for
FEW, TOP_UP = 20, 60  # with fewer games than FEW, add the closest ones up to TOP_UP
OWN_WEIGHT = 3  # ... but let the real ones count this much more

LONG_ENOUGH = 0.90  # share of a typical game that an order should cover
MAX_REMOVED = 30
BACKED = 10  # once it is long enough, a further step needs this many real games like it
ENOUGH = 300  # with fewer games of the type, show the ability habits of all games
LEFT_OUT = 0.30  # name an item we removed if this many of these players own it
TEST_FROM, TEST_KEEP = 2000, 50  # the hide test: pairs with this many games, games left


# -- which games -------------------------------------------------------------
def label(g: HeroGames) -> tuple[np.ndarray, np.ndarray]:
    """Type of each game (0 weapon, 1 vitality, 2 spirit, 3 mixed, -1 too short) and the
    share of item value in each type when MARK souls had been spent."""
    ix = g.index
    row = np.searchsorted(
        g.b_player.astype(np.int64) * 1_000_000 + g.b_spent,
        np.arange(g.n) * 1_000_000 + MARK,
        side="right",
    )
    first, end = (np.searchsorted(g.b_player, np.arange(g.n), side=s) for s in ("left", "right"))
    last = np.maximum(end - 1, 0)
    players = np.flatnonzero((end > first) & (g.b_spent[last] >= MARK) & (row > first))
    now = g.b_t[row[players] - 1][:, None]
    held = (g.bought_at[players] <= now) & (g.gone_at[players] > now)
    value = held @ _by_type(ix)
    share = np.zeros((g.n, 3))
    share[players] = value / np.maximum(value.sum(1, keepdims=True), 1)
    top = np.sort(share[players], 1)
    clear = (top[:, 2] >= SHARE) & (top[:, 2] - top[:, 1] >= LEAD)
    out = np.full(g.n, -1)
    out[players] = np.where(clear, share[players].argmax(1), 3)
    return out, share


def _by_type(ix: ItemIndex) -> np.ndarray:
    return np.stack([ix.cost * (ix.slot == i) for i in range(3)], 1).astype(float)


def _from_raw(index: ItemIndex, raw: dict, n: int) -> HeroGames:
    g = object.__new__(HeroGames)
    g.index = index
    g._fill(raw, np.ones(n, bool))
    return g


def _repeat(g: HeroGames, times: np.ndarray) -> HeroGames:
    """Each game as often as `times` says."""
    rows = np.repeat(np.arange(g.n), times)
    raw = {k: v[rows] for k, v in g._raw.items() if k[:2] not in ("b_", "a_")}
    for kind in ("b_", "a_"):  # purchases and ability points, sorted by player
        start = np.searchsorted(g._raw[f"{kind}player"], np.arange(g.n + 1))
        size = np.diff(start)[rows]
        at = np.repeat(start[rows] - np.cumsum(size) + size, size) + np.arange(size.sum())
        raw |= {k: v[at] for k, v in g._raw.items() if k[:2] == kind}
        raw[f"{kind}player"] = np.repeat(np.arange(len(rows)), size)
    return _from_raw(g.index, raw, len(rows))


def _fair_weights(account: np.ndarray) -> np.ndarray:
    """One vote per game, but no player above ONE_PLAYER of all votes."""
    _, who, games = np.unique(account, return_inverse=True, return_counts=True)
    if len(games) * ONE_PLAYER <= 1:
        return 1 / games[who]
    votes = games.astype(float)
    for _ in range(50):
        most = ONE_PLAYER * votes.sum()
        if votes.max() <= most * 1.001:
            break
        votes = np.minimum(votes, most)
    return (votes / games)[who]


def _is(types: np.ndarray, kind: int | None) -> np.ndarray:
    return types >= 0 if kind is None else types == kind


def games_of_type(g: HeroGames, kind: int | None, types, share):
    """The games to learn from, which game each one is, and how many truly are of the type.

    None if no game of this hero got far enough to tell. Without a `kind`, all games count.
    """
    mine = np.flatnonzero(_is(types, kind))
    near = mine[:0]
    if kind is not None and len(mine) < FEW:
        ahead = share[:, kind] - np.delete(share, kind, 1).max(1)
        ahead[(types < 0) | (types == kind)] = -np.inf
        near = np.argsort(-ahead, kind="stable")[: TOP_UP - len(mine)]
        near = near[np.isfinite(ahead[near])]
    rows = np.concatenate([mine, near])
    if not len(rows):
        return None
    weight = _fair_weights(g.account[rows])
    if len(near):
        weight[: len(mine)] *= OWN_WEIGHT
    times = np.zeros(g.n, np.int64)
    if len(rows) >= POOL and np.ptp(weight) < 1e-9:
        times[rows] = 1
    else:
        want = weight / weight.sum() * max(POOL, len(rows))
        whole = np.floor(want).astype(np.int64)
        short = max(POOL, len(rows)) - whole.sum()
        whole[np.argsort(whole - want, kind="stable")[:short]] += 1
        times[rows] = whole
    return _repeat(g, times), np.repeat(np.arange(g.n), times), len(mine)


def _without(g: HeroGames, items) -> HeroGames:
    """The same games as if nobody had bought `items`; later purchases move up."""
    keep = ~np.isin(g.b_item, items)
    raw = {k: v[keep] if k[:2] == "b_" else v for k, v in g._raw.items()}
    out = _from_raw(g.index, raw, g.n)
    out._add_prices()
    return out


# -- the order ---------------------------------------------------------------
def _income(g: HeroGames) -> dict:
    """What PathBuilder reads off its games about souls over time, for the whole hero."""
    curve = g.soul_curve()
    ok = np.isfinite(curve)
    end = g.nw.max(1)
    return {
        "curve_t": np.concatenate([[0], GRID[ok]]),
        "curve_nw": np.maximum.accumulate(np.concatenate([[600], curve[ok]])),
        "final_median": float(np.median(end)),
        "cap": float(np.quantile(end, 0.8)),
    }


class TypeBuilder(PathBuilder):
    """The path builder of `path.py` on a pool of games that may hold repeats.

    `loosen` lifts its rules one by one, for orders that would stop early otherwise:
    1 an item may come later than usual, 2 it may be one that players rarely own
    together with ours, 3 it may be one that clearly does worse than its rivals.
    """

    def __init__(self, pool, theta, sd, income: dict, source: np.ndarray, loosen=0):
        super().__init__(pool, theta, sd)
        vars(self).update(income)
        self.source, self.seen = source, []
        if loosen >= 1:
            self.closes[:] = np.inf
        if loosen >= 2:
            self.clash[:] = False
        if loosen >= 3:
            self.worse[:] = False

    def _neighbours(self, held, spent):
        """As before, and note how many different real games resemble ours."""
        out = super()._neighbours(held, spent)
        players, sim = out[0], out[4]
        if not spent:
            self.seen = []
        close = players[sim >= 0.6] if held.any() else players
        self.seen.append(len(np.unique(self.source[close])))
        return out


def _weak_spot(stages, end: float, kind: int | None, ix: ItemIndex) -> list[int] | None:
    """The items held at the first moment the type does not lead as it should.

    stages: souls needed so far and items held (positions) after each purchase.
    """
    if kind is None:
        return None
    value = _by_type(ix)
    for i, (here, held) in enumerate(stages):
        after = stages[i + 1][0] if i + 1 < len(stages) else np.inf
        need = 0.0 if here >= MARK else None
        if here <= MARK < after or i + 1 == len(stages):
            need = LEAD
        if here <= end < after:
            need = END_LEAD
        if need is None:
            continue
        share = value[held].sum(0) / value[held].sum()
        if share[kind] - np.delete(share, kind).max() < need:
            return held
    return None


def _stages(steps: list[PathStep], ix: ItemIndex) -> list[tuple[int, list[int]]]:
    return [(s.result.total_needed, [ix.pos[x] for x in s.result.held]) for s in steps]


def _steer(pool, kind, rate, make) -> tuple[bool, list, TypeBuilder | None, HeroGames, list[int]]:
    """Grow the order; while the type falls short, take out what the fewest of them own."""
    removed: list[int] = []
    best = (False, [], None, pool, removed)
    while True:
        b = make(pool)
        steps = b.build()
        if not steps:
            return best
        weak = _weak_spot(_stages(steps, b.ix), b.final_median, kind, b.ix)
        best = (weak is None, steps, b, pool, list(removed))
        off = [k for k in weak or [] if b.ix.slot[k] != kind]
        if not off or len(removed) >= MAX_REMOVED:
            return best
        removed.append(min(off, key=lambda k: rate[k]))
        pool = _without(pool, removed[-1:])


def solve(g: HeroGames, kind: int | None, theta, sd, types, share) -> dict | None:
    """The best order for one item type (or for any), or None if there is no game to learn from."""
    learn = games_of_type(g, kind, types, share)
    if learn is None:
        return None
    pool, source, own = learn
    income = _income(g)
    rate = (pool.bought_at < NEVER).mean(0)
    found = []
    for loosen in range(4):

        def make(games, loosen=loosen):
            return TypeBuilder(games, theta, sd, income, source, loosen)

        tries = [_steer(pool, kind, rate, make)]
        ok, steps, b, rest, removed = tries[0]
        short = steps and steps[-1].result.total_needed < LONG_ENOUGH * b.final_median
        if short and kind is not None:
            # Players part ways here: from now on, only look at their items of this type.
            mine = {s.item for s in steps}
            other = [k for k in np.flatnonzero(g.index.slot != kind) if k not in mine]
            more = _steer(_without(rest, other), kind, rate, make)
            tries.append((*more[:4], removed + more[4]))
        for ok, steps, b, _, removed in tries:
            if steps:
                reach = min(LONG_ENOUGH, steps[-1].result.total_needed / b.final_median)
                found.append((ok, reach, -len(found), steps, b, removed, loosen))
        if found and max(found)[:2] == (True, LONG_ENOUGH):
            break
    if not found:
        return None
    ok, _, _, steps, b, removed, loosen = max(found, key=lambda f: f[:3])
    for i in range(1, len(steps)):
        if steps[i - 1].result.total_needed >= LONG_ENOUGH * b.final_median and b.seen[i] < BACKED:
            if _weak_spot(_stages(steps[:i], b.ix), b.final_median, kind, b.ix) is None:
                steps = steps[:i]
            break
    return {
        "steps": steps, "builder": b, "removed": removed, "loosened": loosen, "leads": ok,
        "games": np.unique(source), "own": own,
    }  # fmt: skip


# -- what the page shows -----------------------------------------------------
def _inventory(path: list[dict], souls: float) -> set[int]:
    """Item ids held in a saved build once `souls` were needed."""
    held: set[int] = set()
    for p in path:
        if p["total"] > souls:
            break
        held -= {x["item"] for x in p["sell"]} | set(p["from"])
        held.add(p["item"])
    return held


def _tab_of_type(styles: list[dict], first: int, kind: int, ix: ItemIndex) -> int | None:
    """The shown style that already is a full, well-supported build of this type, if any.

    The recommended one goes first, then the most played.
    """
    for i in (first, *range(len(styles))):
        path, end = styles[i].get("path"), styles[i].get("typical_end")
        if not path or styles[i]["confidence"] not in ("high", "medium"):
            continue
        stages = [(p["total"], [ix.pos[x] for x in _inventory(path, p["total"])]) for p in path]
        if stages[-1][0] >= LONG_ENOUGH * end and _weak_spot(stages, end, kind, ix) is None:
            return i
    return None


def _same_as(path, end, styles: list[dict], ix: ItemIndex) -> dict | None:
    """The shown style that this order mostly repeats, if any."""
    best = None
    for i, s in enumerate(styles):
        if not s.get("path"):
            continue
        alike = []
        for souls in (MARK, min(end, s["typical_end"])):
            a, b = _inventory(path, souls), _inventory(s["path"], souls)
            both, either = (sum(ix.cost[ix.pos[x]] for x in v) for v in (a & b, a | b))
            alike.append(both / max(either, 1))
        if np.mean(alike) >= build.SAME_BUILD and (best is None or np.mean(alike) > best["share"]):
            best = {"style": i, "share": round(float(np.mean(alike)), 3)}
    return best


def _page(g, kind, types, found, eff, by_phase, styles, signature) -> dict:
    """One build with item ids, in the shape the page uses for a style."""
    ix, steps, b = g.index, found["steps"], found["builder"]
    mean, sd, source = by_phase
    ids = [int(i) for i in ix.ids]
    used = np.zeros(g.n, bool)
    used[found["games"]] = True
    q = g.subset(used)  # each real game once
    mine = _is(types, kind)
    habits = q if mine.sum() >= ENOUGH else g
    has = q.bought_at < NEVER
    rate, hero_rate = has.mean(0), (g.bought_at < NEVER).mean(0)
    spent = np.zeros(q.n)
    np.maximum.at(spent, q.b_player, q.b_spent)
    sold = skills.sales(q)

    def effect(k, phase) -> dict:
        m, s, buys = float(mean[phase, k]), float(sd[phase, k]), int(eff[source[phase, k]].buys[k])
        verdict = build._verdict(m, s, buys, hero_rate[k])
        return {"mean": round(m, 2), "sd": round(s, 2), "buys": buys, "verdict": verdict}

    def reached(s) -> dict:
        far = spent >= min(s.result.total_needed, b.cap)
        own = float(has[far, s.item].mean()) if far.any() else 0.0
        return {"reach": round(float(far.mean()), 3), "reach_rate": round(own, 3)}

    path = [
        {
            "item": ids[s.item],
            "price": s.result.price,
            "total": s.result.total_needed,
            "time": s.result.afford_s,
            "sell": [
                {"item": ids[k], "share": round(sold.get(k, {}).get("share", 0.0), 3)}
                for k in s.sell
            ],
            "from": [x.id for x in s.result.merged],
            "skips": [ids[k] for k in s.parts],
            "becomes": [{"item": ids[k], "share": round(r, 3)} for k, r in s.becomes],
            "share": round(min(s.share, 1), 3),
            "similar": similar,
            **reached(s),
            "effect": effect(s.item, s.phase),
            "ahead_of": None if s.ahead_of is None else ids[s.ahead_of],
            "ahead_share": round(s.ahead_share, 3),
            "alternatives": [
                {"item": ids[a["item"]], "share": round(min(a["share"], 1), 3)}
                for a in s.alternatives
                if a["share"] >= 0.15
            ],
            "spent": s.result.spent,
        }
        for s, similar in zip(steps, b.seen, strict=False)
    ]
    in_path = {s.item for s in steps}
    swaps = []
    for k in map(int, np.argsort(-rate, kind="stable")):
        part = any(ix.contains[p, k] for p in in_path)
        if k not in in_path and not part and rate[k] >= 0.12:
            when = q.bought_at[has[:, k], k]
            phase = int(np.median(when) >= LANE_END)
            swaps.append(
                {
                    "item": ids[k],
                    "rate": round(float(rate[k]), 3),
                    "time": float(np.median(when)),
                    "effect": effect(k, phase),
                }
            )
    order = skills.ability_order(habits, signature)
    order["maxed_first"] = []  # compared on the pages of the real styles
    targets = skills.imbues(habits)
    if habits is not g:  # an item too rare here: where do all players of the hero put it?
        targets = skills.imbues(g) | targets
    left = sorted({k for k in found["removed"] if k not in in_path}, key=lambda k: -rate[k])
    end = b.final_median
    return {
        "games": int(mine.sum()),
        "accounts": len(np.unique(g.account[mine])),
        "added": int(q.n - found["own"]),
        "leads": found["leads"],
        "path": path,
        "final": [int(i) for i in steps[-1].result.held],
        "typical_end": round(end),
        "left_out": [
            {"item": ids[k], "rate": round(float(rate[k]), 3)} for k in left if rate[k] >= LEFT_OUT
        ][:4],
        "leads_from": None if kind is None else _leads_from(steps, kind),
        "loosened": found["loosened"],
        "same_as": _same_as(path, end, styles, ix),
        "abilities": order,
        "abilities_from": "type" if habits is q else "hero",
        "imbues": {
            str(ids[k]): [
                {"ability": r["ability"], "share": round(r["share"], 3), "n": r["n"]}
                for r in rows
                if r["share"] >= 0.03
            ][:3]
            for k, rows in targets.items()
            if k in in_path
        },
        "sales": [],
        "situational": swaps[:10],
        "counters": [],
    }


def _leads_from(steps: list[PathStep], kind: int) -> int | None:
    """From how many souls on this type is the largest, to the end of the order."""
    since = None
    for s in steps:
        v = np.array([s.result.spent[t] for t in TYPES.values()], float)
        if v[kind] <= np.delete(v, kind).max():
            since = None
        elif since is None:
            since = s.result.total_needed
    return since


# -- running it --------------------------------------------------------------
def _hide_test(g, kind, theta, sd, types, share, full) -> dict | None:
    """Hide all but a few games of a type: how much worse is the build made from the rest?

    Scored on what the hidden players really held, next to the build made from all games.
    """
    rng = np.random.default_rng(0)
    first = (types >= 0) & (share.argmax(1) == kind)
    clear, unclear = (
        rng.permutation(np.flatnonzero(first & x)) for x in (types == kind, types == 3)
    )
    keep = ~first
    keep[clear[:TEST_KEEP]] = True
    keep[unclear[: 4 * TEST_KEEP]] = True  # about as many as real thin heroes have
    thin = solve(g.subset(keep), kind, theta, sd, types[keep], share[keep])
    if thin is None:
        return None
    hidden = g.subset((types == kind) & ~keep)
    marks = MARK, min(0.95 * full["builder"].final_median, 32_000)
    like = [
        [float(build._similarity(hidden, x["steps"], int(m))[1].mean()) for m in marks]
        for x in (thin, full)
    ]
    return {"thin": like[0], "full": like[1], "leads": thin["leads"]}


def _effects(hid: int) -> list:
    g = build._load(hid)
    return [estimate(g, phase) for phase in (0, 1)]


def _check_items(g: HeroGames, hid: int, styles: list[dict]) -> None:
    """The work files number items by position. Stop if the shop has changed since."""
    if not styles[0].get("path"):
        return
    first = g.subset(np.load(build._style_file(hid)) == 0)
    for p in styles[0]["path"][:3]:
        k = g.index.pos.get(p["item"])
        if k is None or abs((first.bought_at[:, k] < NEVER).mean() - p["rate"]) > 0.002:
            raise RuntimeError("the item list has changed: run `deadlock-solved build` first")


def _hero_pass(args) -> dict:
    hid, saved, eff, post = args
    styles = saved["styles"]
    g = build._load(hid)
    _check_items(g, hid, styles)
    signature = build._ctx["assets"].signature[hid]
    by_phase = build._by_phase(eff, post)
    theta, sd, _ = by_phase
    types, share = label(g)
    out: dict = {"id": hid, "types": {}, "tests": [], "reached": int((types >= 0).sum())}
    for kind, name in enumerate(TYPES):
        found = solve(g, kind, theta, sd, types, share)
        if found is None:
            continue
        tab = _tab_of_type(styles, saved["recommended"], kind, g.index)
        if tab is None:
            page = _page(g, kind, types, found, eff, by_phase, styles, signature)
        else:
            page = {"style": tab, "games": int((types == kind).sum()), "leads": True}
        out["types"][name] = page
        if (types == kind).sum() >= TEST_FROM:
            out["tests"].append(_hide_test(g, kind, theta, sd, types, share, found))
    if not styles[saved["recommended"]].get("path"):
        found = solve(g, None, theta, sd, types, share)
        if found is not None:
            page = _page(g, None, types, found, eff, by_phase, styles, signature)
            out["types"]["solved"] = page
    return out


def run(work: Path, assets: Assets, builds: Path, out: Path) -> dict:
    """Write <out>/<hero>.json and summary.json. Reads `work` and `builds`, changes neither."""
    t0 = time.time()
    summary = json.loads((builds / "summary.json").read_text())
    saved = {h: json.loads((builds / f"{h}.json").read_text()) for h in assets.heroes}
    heroes = sorted(assets.heroes, key=lambda h: -(work / f"{h}.npz").stat().st_size)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"  # as in build.run
    fresh = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(build.WORKERS, fresh, build._init, (work, assets)) as pool:
        eff = dict(zip(heroes, pool.map(_effects, heroes), strict=True))
        # Shrunk together with the styles' estimates, on a copy: theirs are not used again.
        rows = [
            {"hero": r["hero"], "all": r["all"]}
            for r in pickle.loads((work / "effects.pkl").read_bytes())
        ] + [{"hero": ("whole", h), "all": [eff[h]]} for h in heroes]
        posts, _ = build._posteriors(rows, "all", summary["checks"]["error_inflation"])
        jobs = [(h, saved[h], eff[h], posts["whole", h][0]) for h in heroes]
        pages = list(pool.map(_hero_pass, jobs))

    tests = [t for p in pages for t in p.pop("tests") if t]
    facts = {
        "made_from": summary["built_at"],
        "reached": sum(p["reached"] for p in pages),
        "games": {n: sum(p["types"].get(n, {}).get("games", 0) for p in pages) for n in TYPES},
        "hide_test": {
            "pairs": len(tests),
            "kept": TEST_KEEP,
            "like": [
                float(np.mean([t["thin"][i] / t["full"][i] for t in tests])) for i in range(2)
            ],
        }
        if tests
        else None,
    }
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for p in pages:
        (out / f"{p['id']}.json").write_text(json.dumps(p["types"]))
    (out / "summary.json").write_text(json.dumps(facts, indent=1))  # last: marks it complete
    made = sum(len(p["types"]) for p in pages)
    if weak := [(p["id"], n) for p in pages for n, x in p["types"].items() if not x["leads"]]:
        log.warning("the type is not the biggest all the way in: %s", weak)
    log.info("%d gun, vitality and spirit builds, %.0fs: %s", made, time.time() - t0, facts)
    return facts
