"""A gun, a vitality and a spirit build for every hero, whatever the meta favours.

`build.py` finds the ways a hero is really played. This stage answers another question:
what is the best order in which one item type is the biggest? It runs after `build.py`, only
reads what that left behind and writes to its own folder, so it cannot change those builds.

The order comes from the same path builder. What differs is the games it learns from:
1. The hero's own games in which that type clearly led at 20,000 souls. No player counts
   for more than a fifth. With fewer than 20 such games, the hero's closest ones join.
2. When the type does not lead as it should, the off-type item that the fewest players own
   is taken out of those games, and the order is grown again from what they buy instead.
   Items that turn out not to be in the way are put back.
3. Where that stops early, the order goes on with items of the type only, and if need be
   with the builder's rules lifted from that point on, one by one.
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
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import build, skills
from .assets import Assets
from .effects import LANE_END, estimate
from .hero import HeroGames, ItemIndex
from .model import GRID, NEVER
from .path import FIRST, LOOKAHEAD, PathBuilder, PathStep

log = logging.getLogger(__name__)

TYPES = {"gun": "weapon", "vitality": "vitality", "spirit": "spirit"}  # as in ItemIndex.slot
NAMED = ("Gun", "Tank", "Spirit")  # what `styles.py` calls a style of each type
MARK = 20_000  # souls spent at which a game's type is judged; about 20 minutes in
SHARE, LEAD = 0.45, 0.05  # the type holds this much of the item value, this far ahead
END_LEAD = 0.10  # how far ahead the type must be when a typical game ends

POOL = 400  # fewer games than this are repeated up to it, so that habits can be counted
ONE_PLAYER = 0.20  # most that one player's games may count for
FEW, TOP_UP = 20, 60  # with fewer games than FEW, add the closest ones up to TOP_UP
OWN_WEIGHT = 3  # ... but let the real ones count this much more

WIDE = 400  # closest games of the hero to look at when those of the type run out
LONG_ENOUGH = 0.90  # share of a typical game that an order should cover
# What to try, in turn, from where an order stops: rules to lift, only items of the type?
LADDER = ((0, True), (1, False), (1, True), (2, False), (2, True), (3, True))
MAX_REMOVED = 30
STILL_GOING = 10  # stop an order when fewer rows of the pool than this go on
BACKED = 10  # once it is long enough, a further step needs this many real games like it
ENOUGH = 300  # with fewer games of the type, show the ability habits of all games
SKILL_GAMES = 3000  # games needed to see a full ability order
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


def _fair_weights(account: np.ndarray, vote: np.ndarray) -> np.ndarray:
    """The vote of each game, cut so that no player has more than ONE_PLAYER of all votes."""
    _, who = np.unique(account, return_inverse=True)
    before = np.bincount(who, vote)
    if len(before) * ONE_PLAYER <= 1:
        return (vote / before[who]) if len(before) else vote
    votes = before.copy()
    for _ in range(50):
        most = ONE_PLAYER * votes.sum()
        if votes.max() <= most * 1.001:
            break
        votes = np.minimum(votes, most)
    return vote * (votes / before)[who]


def _is(types: np.ndarray, kind: int | None) -> np.ndarray:
    return types >= 0 if kind is None else types == kind


def games_of_type(g: HeroGames, kind: int | None, types, share):
    """The games to learn from, which game each one is, and how many had to be added.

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
    vote = np.ones(len(rows))
    vote[: len(mine)] = OWN_WEIGHT if len(near) else 1
    weight = _fair_weights(g.account[rows], vote)
    times = np.zeros(g.n, np.int64)
    if len(rows) >= POOL and np.ptp(weight) < 1e-9:
        times[rows] = 1
    else:
        want = weight / weight.sum() * max(POOL, len(rows))
        whole = np.floor(want).astype(np.int64)
        short = max(POOL, len(rows)) - whole.sum()
        whole[np.argsort(whole - want, kind="stable")[:short]] += 1
        times[rows] = whole
    return _repeat(g, times), np.repeat(np.arange(g.n), times), len(near)


def _without(g: HeroGames, items, since: float = 0) -> HeroGames:
    """The same games as if nobody had bought `items` (once `since` souls were spent).

    Later purchases move up. A component of an erased upgrade is kept, or goes into the
    next upgrade that the player built from it.
    """
    gone = np.isin(g.b_item, items) & (g.b_spent > since)
    key = g.b_player.astype(np.int64) * 40_000
    merged, leaves = g.b_merged.copy(), g.b_gone.copy()
    for up in np.unique(g.b_item[gone]):
        when = key[gone & (g.b_item == up)] + g.b_t[gone & (g.b_item == up)]
        part = np.flatnonzero(merged & ~gone & g.index.contains[up][g.b_item])
        part = part[np.isin(key[part] + g.b_gone[part], when)]
        merged[part], leaves[part] = False, NEVER
    free = np.flatnonzero(g.b_merged & ~merged)
    if len(free):
        bought = np.full((g.n, len(g.index)), NEVER, np.int16)
        np.minimum.at(bought, (g.b_player[~gone], g.b_item[~gone]), g.b_t[~gone])
        bought = bought[g.b_player[free]]
        into = g.index.contains[:, g.b_item[free]].T & (bought > g.b_gone[free][:, None])
        leaves[free] = np.where(into, bought, NEVER).min(1)
        merged[free] = leaves[free] < NEVER
    raw = g._raw | {"b_merged": merged, "b_gone": leaves}
    raw = {k: v[~gone] if k[:2] == "b_" else v for k, v in raw.items()}
    out = _from_raw(g.index, raw, g.n)
    out._add_prices()
    return out


# -- the order ---------------------------------------------------------------
def _income(g: HeroGames) -> dict:
    """What PathBuilder reads off its games about souls over time, for the whole hero."""
    enough = min(200, max(20, g.n // 5))  # 200 as in `soul_curve`, fewer right after a patch
    seen = (g.nw > 0).sum(0) >= min(enough, g.n)
    curve = np.array([np.median(v[v > 0]) for v in g.nw[:, seen].T])
    end = g.nw.max(1)
    return {
        "curve_t": np.concatenate([[0], GRID[seen]]),
        "curve_nw": np.maximum.accumulate(np.concatenate([[600], curve])),
        "final_median": float(np.median(end)),
        "cap": float(np.quantile(end, 0.8)),
    }


class TypeBuilder(PathBuilder):
    """The path builder of `path.py`, whose rules can be lifted from some spend on.

    lift[0]: an item may come later than usual, lift[1]: it may be one that players rarely
    own together with ours, lift[2]: it may be one that clearly does worse than its rivals.
    """

    def __init__(self, pool, theta, sd, income: dict, lift=(np.inf,) * 3):
        super().__init__(pool, theta, sd)
        vars(self).update(income)
        self.lift, self.rules = lift, (self.closes, self.clash, self.worse)

    def _neighbours(self, held, spent):
        """Called at the start of each step: also set the rules that hold there."""
        off = [spent >= s for s in self.lift]
        closes, clash, worse = self.rules
        self.closes = np.full_like(closes, np.inf) if off[0] else closes
        self.clash = np.zeros_like(clash) if off[1] else clash
        self.worse = np.zeros_like(worse) if off[2] else worse
        out = super()._neighbours(held, spent)
        going = len(out[0])
        if going >= 100 or going < STILL_GOING:
            return out
        # The builder stops when under 100 games go on. Here most rows are repeats anyway,
        # so repeat these too: that changes no share, it only lets the order continue.
        again = np.tile(np.arange(going), -(-100 // going))
        return *(x[again] for x in out[:6]), out[6]


class Continuation(TypeBuilder):
    """Buys `start` in that order, then goes on as usual, but with items of one type only."""

    def __init__(self, pool, theta, sd, income: dict, lift, start: list[int], kind: int):
        super().__init__(pool, theta, sd, income, lift)
        self.start, self.step = start, 0
        self.other = self.ix.slot != kind

    def _grow(self, planned):
        # Only with a plan does the builder ask `_comes_first` for each purchase.
        return super()._grow(np.zeros(len(self.ix), bool) if planned is None else planned)

    def _neighbours(self, held, spent):
        self.step = self.step + 1 if spent else 0
        out = super()._neighbours(held, spent)
        self.banned = self.other & (self.step >= len(self.start))
        return out

    def _comes_first(self, k, due, thin, part):
        if self.step < len(self.start):
            return self.start[self.step], None
        return super()._comes_first(k, due, thin, part)

    def _parts(self, k):  # nobody in this pool may own an item of `start`
        return super()._parts(k) if self.has[:, k].any() else np.zeros(len(self.ix), bool)

    def _dead_ends(self, steps):
        return [s for s in super()._dead_ends(steps) if s.item not in self.start]


def _weak_spot(stages, end: float, kind: int | None, ix: ItemIndex, end_lead=END_LEAD):
    """The items held at the first moment the type does not lead as it should, or None.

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
            need = end_lead
        if need is None:
            continue
        share = value[held].sum(0) / value[held].sum()
        if share[kind] - np.delete(share, kind).max() < need:
            return held
    return None


@dataclass
class Order:
    """One attempt: the steps up to where the type stops leading as it should."""

    steps: list[PathStep]
    b: TypeBuilder
    games: HeroGames
    removed: list[int]

    @property
    def stops(self) -> int:
        return self.steps[-1].result.total_needed if self.steps else 0

    @property
    def reach(self) -> float:
        """How much of a typical game it covers; more than enough counts as enough."""
        return min(LONG_ENOUGH, self.stops / self.b.final_median)


def _stages(steps: list[PathStep], ix: ItemIndex) -> list[tuple[int, list[int]]]:
    return [(s.result.total_needed, [ix.pos[x] for x in s.result.held]) for s in steps]


def _grow(games: HeroGames, removed: list[int], kind, make) -> tuple[Order, list[int] | None]:
    """An order, and the items held where the type first falls short (None if it never does)."""
    b = make(games)
    steps, end = b.build(), b.final_median
    stages = _stages(steps, b.ix)
    weak = _weak_spot(stages, end, kind, b.ix)
    good = len(steps)
    while good and _weak_spot(stages[:good], end, kind, b.ix) is not None:
        good -= 1
    return Order(steps[:good], b, games, removed), weak


def _steer(games: HeroGames, kind, rate, make) -> Order:
    """Grow the order; while the type falls short, take out what the fewest of them own."""
    best, weak = _grow(games, [], kind, make)
    removed: list[int] = []
    while len(removed) < MAX_REMOVED:
        off = [k for k in weak or [] if games.index.slot[k] != kind]
        if not off:
            break
        removed = [*removed, min(off, key=lambda k: rate[k])]
        games = _without(games, removed[-1:])
        order, weak = _grow(games, removed, kind, make)
        if order.reach > best.reach or (weak is None and order.reach >= best.reach):
            best = order
    return best


def _put_back(order: Order, games: HeroGames, kind, rate, make) -> Order:
    """Give back removed items, the most owned first, where the type leads all the same."""
    for k in sorted(order.removed, key=lambda k: -rate[k]):
        left = [x for x in order.removed if x != k]
        new, _ = _grow(_without(games, left), left, kind, make)
        if k in {s.item for s in new.steps} and new.reach >= order.reach:
            order = new
    return order


def _go_on(g: HeroGames, best: Order, kind: int, theta, sd, income, types, share) -> Order:
    """Too few games of the type go on from here: ask other players of the hero.

    Of those who went on with this type, how did the ones with much the same items do it?
    Only their items of the type count, and not those that the order already has.
    """
    at, start = best.stops, [s.item for s in best.steps]
    skip = np.union1d(np.flatnonzero(g.index.slot != kind), start)
    more = (g.b_spent > at) & ~np.isin(g.b_item, skip)
    goes_on = (np.bincount(g.b_player[more], minlength=g.n) > 0) & (types >= 0)
    near = np.argsort(-np.where(goes_on, share[:, kind], -1), kind="stable")
    for size, worse in ((WIDE, np.inf), (WIDE, 0), (10 * WIDE, 0)):
        wide = np.zeros(g.n, bool)
        wide[near[:size]] = goes_on[near[:size]]
        if not wide.any():
            break
        new, _ = _grow(
            _without(g.subset(wide), skip, at), best.removed, kind,
            lambda q, w=worse: Continuation(q, theta, sd, income, (0, 0, w), start, kind),
        )  # fmt: skip
        if new.reach > best.reach and [s.item for s in new.steps[: len(start)]] == start:
            best = new
        if best.reach >= LONG_ENOUGH:
            break
    return best


def solve(g: HeroGames, kind: int | None, theta, sd, types, share) -> dict | None:
    """The best order for one item type (or for any), or None if there is no game to learn from."""
    learn = games_of_type(g, kind, types, share)
    if learn is None:
        return None
    pool, source, added = learn
    income = _income(g)
    rate = (pool.bought_at < NEVER).mean(0)

    def maker(lift):
        return lambda games: TypeBuilder(games, theta, sd, income, lift)

    lifted = (np.inf,) * 3
    best = _put_back(_steer(pool, kind, rate, maker(lifted)), pool, kind, rate, maker(lifted))
    # Where players part ways, go on from there: with items of the type only, then with
    # one rule less at a time.
    for rules, only in LADDER:
        if best.reach >= LONG_ENOUGH:
            break
        at, games = best.stops, best.games
        if only and kind is not None:
            other = np.setdiff1d(np.flatnonzero(g.index.slot != kind), [s.item for s in best.steps])
            games = _without(games, other, at)
        lift = tuple(min(old, at) if i < rules else old for i, old in enumerate(lifted))
        new = _put_back(_steer(games, kind, rate, maker(lift)), games, kind, rate, maker(lift))
        if new.reach > best.reach:
            new.removed = best.removed + new.removed
            best, lifted = new, lift
    if not best.steps:
        return None
    if best.reach < LONG_ENOUGH and kind is not None:
        best = _go_on(g, best, kind, theta, sd, income, types, share)
    used = np.zeros(g.n, bool)
    used[source] = True
    games = g.subset(used)
    like = _alike(games, best.steps, theta)
    for i in range(1, len(best.steps)):
        end = best.b.final_median
        long = best.steps[i - 1].result.total_needed >= LONG_ENOUGH * end
        rest = _stages(best.steps[:i], g.index)
        if long and like[i][0] < BACKED and _weak_spot(rest, end, kind, g.index) is None:
            best.steps = best.steps[:i]
            break
    return {"order": best, "games": games, "added": added, "like": like[: len(best.steps)]}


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

    Of several, the recommended one, else one that clearly beats the most played, else the
    most played. It must be named after the type too: a gun button never opens a "Hybrid".
    A style is taken as it is, so a smaller lead at the end will do.
    """
    good = []
    for i, s in enumerate(styles):
        if not s.get("path") or s["confidence"] not in ("high", "medium"):
            continue
        if s["name"].split(":")[0] != NAMED[kind]:
            continue
        end = s["typical_end"]
        stages = [
            (p["total"], [ix.pos[x] for x in _inventory(s["path"], p["total"])]) for p in s["path"]
        ]
        far = stages[-1][0]
        stages = [x for x in stages if x[0] <= end] or stages[:1]
        if far >= LONG_ENOUGH * end and _weak_spot(stages, end, kind, ix, LEAD) is None:
            e = (s.get("over_popular") or {}).get("effect") or {"verdict": ""}
            gain = e["mean"] if e["verdict"] == "clearly helps" else 0
            good.append((i == first, gain, e["verdict"] != "clearly worse", -i))
    return -max(good)[3] if good else None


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


def _alike(q: HeroGames, steps: list[PathStep], theta) -> list[tuple[int, float, list[int]]]:
    """For each step: how many real games hold nearly the same items at that spend, how many
    of those buy this item soon, and which of its usual components the order skips.

    Counted on the games as they were played, each once and with nothing taken out.
    """
    real = PathBuilder(q, theta)
    held, spent, had = np.zeros(len(q.index), bool), 0, set()
    out = []
    for s in steps:
        players, e, _, _, sim, *_ = real._neighbours(held, spent)
        close = sim >= 0.6 if held.any() else np.ones(len(players), bool)
        players, e = players[close], e[close]
        soon = np.zeros(len(players), bool)
        for nxt in range(1, LOOKAHEAD + 1):
            at = np.minimum(e + nxt, real.last[players])
            soon |= (q.b_item[at] == s.item) & (at > e)
        had.add(s.item)
        parts = real._parts(s.item) if real.has[:, s.item].any() else np.zeros(len(held), bool)
        skips = [int(c) for c in np.flatnonzero(parts) if c not in had]
        out.append((len(players), float(soon.mean()) if len(soon) else 0.0, skips))
        spent += s.result.price
        held = np.isin(q.index.ids, s.result.held)
    return out


def _abilities(g: HeroGames, signature) -> dict:
    """The ability order of `skills.py`. It needs hundreds of games for a full one, so right
    after a patch the few games there are count several times (but are reported once)."""
    out = skills.ability_order(g, signature)
    if len(out["steps"]) < 16 and g.n < SKILL_GAMES:
        times = -(-SKILL_GAMES // g.n)
        more = skills.ability_order(_repeat(g, np.full(g.n, times)), signature)
        if len(more["steps"]) > len(out["steps"]):
            more["games"] //= times
            for step in more["steps"]:
                step["n"] //= times
            out = more
    out["maxed_first"] = []  # compared on the pages of the real styles
    return out


def _page(g, kind, types, found, eff, by_phase, styles, signature) -> dict:
    """One build with item ids, in the shape the page uses for a style."""
    order, q = found["order"], found["games"]
    ix, steps, b = g.index, order.steps, order.b
    mean, sd, source = by_phase
    ids = [int(i) for i in ix.ids]
    mine = _is(types, kind)
    habits = q if mine.sum() >= ENOUGH else g
    has = q.bought_at < NEVER
    rate = has.mean(0)
    spent = np.zeros(q.n)
    np.maximum.at(spent, q.b_player, q.b_spent)
    sold = skills.sales(q)

    def effect(k, phase) -> dict:
        m, s, buys = float(mean[phase, k]), float(sd[phase, k]), int(eff[source[phase, k]].buys[k])
        verdict = build._verdict(m, s, buys, rate[k])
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
            "skips": [ids[k] for k in skips],
            "becomes": [{"item": ids[k], "share": round(r, 3)} for k, r in s.becomes],
            "share": round(share, 3),
            "similar": similar,
            **reached(s),
            "effect": effect(s.item, s.phase),
            "ahead_of": None if s.ahead_share < FIRST else ids[s.ahead_of],
            "ahead_share": round(s.ahead_share, 3),
            "alternatives": [
                {"item": ids[a["item"]], "share": round(min(a["share"], 1), 3)}
                for a in s.alternatives
                if a["share"] >= 0.15
            ],
            "spent": s.result.spent,
        }
        for s, (similar, share, skips) in zip(steps, found["like"], strict=True)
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
    abilities, from_type = _abilities(habits, signature), habits is q
    if from_type and len(abilities["steps"]) < 16:
        abilities, from_type = _abilities(g, signature), False
    targets = skills.imbues(habits)
    if habits is not g:  # an item too rare here: where do all players of the hero put it?
        targets = skills.imbues(g) | targets
    built = ix.contains[list(in_path)].any(0)
    left = {k for k in order.removed if k not in in_path and not built[k]}
    left = sorted(left, key=lambda k: -rate[k])
    end = b.final_median
    return {
        "games": int(mine.sum()),
        "accounts": len(np.unique(g.account[mine])),
        "added": found["added"],
        "path": path,
        "final": [int(i) for i in steps[-1].result.held],
        "typical_end": round(end),
        "left_out": [
            {"item": ids[k], "rate": round(float(rate[k]), 3)} for k in left if rate[k] >= LEFT_OUT
        ][:4],
        "leads_from": None if kind is None else _leads_from(steps, kind),
        "same_as": _same_as(path, end, styles, ix),
        "abilities": abilities,
        "abilities_from": "type" if from_type else "hero",
        "imbues_from": "type" if habits is q else "hero",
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
        if v[kind] < np.delete(v, kind).max():
            since = None
        elif since is None and v[kind] > np.delete(v, kind).max():
            since = s.result.total_needed
    return since


# -- running it --------------------------------------------------------------
def _hide_test(g, kind, theta, sd, types, share, full, solved: dict) -> dict | None:
    """Hide all but a few games of a type: how much worse is the build made from the rest?

    Scored on what the hidden players really held, next to the build made from all games
    and, where it is of another type, the hero's recommended build.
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
    end = full["order"].b.final_median
    marks = MARK, min(0.95 * end, 32_000)

    def like(steps) -> list[float]:
        return [float(build._similarity(hidden, steps, int(m))[1].mean()) for m in marks]

    out = {"thin": like(thin["order"].steps), "full": like(full["order"].steps), "solved": None}
    path = solved.get("path")
    if path and _weak_spot(
        [(end, [g.index.pos[x] for x in _inventory(path, end)])], end, kind, g.index, 0
    ):
        out["solved"] = like([_saved_step(path, p["total"]) for p in path])
    return out


def _saved_step(path: list[dict], total: int) -> SimpleNamespace:
    held = _inventory(path, total)
    return SimpleNamespace(result=SimpleNamespace(total_needed=total, held=held))


def _hidden(tests: list[dict]) -> dict:
    """Averages of the hide test, as a share of the build made from all games."""
    other = [t for t in tests if t["solved"]]
    ratio = [
        [float(np.mean([t[k][i] / t["full"][i] for t in rows])) if rows else None for i in (0, 1)]
        for k, rows in (("thin", tests), ("solved", other))
    ]
    return {"pairs": len(tests), "kept": TEST_KEEP, "like": ratio[0],
            "others": len(other), "solved_like": ratio[1]}  # fmt: skip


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
    solved = styles[saved["recommended"]]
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
            page = {"style": tab, "games": int((types == kind).sum())}
        out["types"][name] = page
        if (types == kind).sum() >= TEST_FROM:
            out["tests"].append(_hide_test(g, kind, theta, sd, types, share, found, solved))
    if not solved.get("path"):
        found = solve(g, None, theta, sd, types, share)
        if found is not None:
            page = _page(g, None, types, found, eff, by_phase, styles, signature)
            out["types"]["solved"] = page
    return out


def run(work: Path, assets: Assets, builds: Path, out: Path) -> dict:
    """Write <out>/<hero>.json and summary.json. Reads `work` and `builds`, changes neither."""
    t0 = time.time()
    summary = json.loads((builds / "summary.json").read_text())
    have = [h for h in assets.heroes if (builds / f"{h}.json").exists()]
    saved = {h: json.loads((builds / f"{h}.json").read_text()) for h in have}
    heroes = sorted(have, key=lambda h: -(work / f"{h}.npz").stat().st_size)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"  # as in build.run
    fresh = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(build.WORKERS, fresh, build._init, (work, assets)) as pool:
        eff = dict(zip(heroes, pool.map(_effects, heroes), strict=True))
        rows = [{"hero": h, "all": [eff[h]]} for h in heroes]
        posts, _ = build._posteriors(rows, "all", summary["checks"]["error_inflation"])
        jobs = [(h, saved[h], eff[h], posts[h][0]) for h in heroes]
        pages = list(pool.map(_hero_pass, jobs))

    tests = [t for p in pages for t in p.pop("tests") if t]
    facts = {
        "made_from": summary["built_at"],
        "reached": sum(p["reached"] for p in pages),
        "games": {n: sum(p["types"].get(n, {}).get("games", 0) for p in pages) for n in TYPES},
        "hide_test": _hidden(tests) if tests else None,
    }
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for p in pages:
        (out / f"{p['id']}.json").write_text(json.dumps(p["types"]))
    tmp = out / "summary.tmp"
    tmp.write_text(json.dumps(facts, indent=1))
    tmp.replace(out / "summary.json")  # last: marks it complete
    made = sum(len(p["types"]) for p in pages)
    if short := [
        (p["id"], n)
        for p in pages
        for n, x in p["types"].items()
        if "path" in x and x["path"][-1]["total"] < LONG_ENOUGH * x["typical_end"]
    ]:
        log.info("orders that stop before a typical game ends: %s", short)
    log.info("%d gun, vitality and spirit builds, %.0fs: %s", made, time.time() - t0, facts)
    return facts
