"""Grow one coherent purchase order from what similar players did next.

At each step we hold a set of items at some total spend. We look up real players
of the same style at the same spend, weigh them by how closely their inventory
matches ours, and see what they bought next. The most common continuation wins
unless a nearly-as-common one has a better adjusted effect. Because every step
is conditioned on the items already held, the result is an order people play,
not a list of individually strong items.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .economy import BASE_SLOTS, MAX_ACTIVES, Step, StepResult, walk
from .hero import HeroGames
from .model import GRID, NEVER

LOOKAHEAD = 4  # how many later purchases count as "next"
DISCOUNT = 0.6  # each later purchase counts this much less
CLOSE = 0.4  # an alternative must be at least this common to be considered
EFFECT_WEIGHT = 0.25  # one point of win rate is worth a 28% lead in adoption
MAINSTREAM = 0.5  # how strongly the whole style's habits hold back rare side paths
CATCH_UP = 1.0  # pull toward items most of the style already holds at this spend
MAX_STEPS = 34

# An item may only be bought if real players of the style do so in this spot.
FLOOR = 0.15  # similar players who buy it soon ...
STAPLE = 0.60  # ... unless this many of the style own it
EARLY, LATE = 0.10, 0.75  # share of an item's owners who have it at this spend
RARE = 0.40  # an item fewer own is left out once it is late
CLASH = 0.5  # two items owned together less than half as often as by chance
SEEN = 0.10  # ... and at least this many who get this far must own it
DEAD_END = 0.8  # leave out a component we never upgrade if this many of its buyers do
KEEP_WORSE = 0.65  # an item that clearly loses games stays only if this many own it

FIRST = 0.65  # buy j before k if this many of those who own both did so
PART_GAP = 100  # seconds a component must be useful before it is merged


@dataclass
class PathStep:
    item: int  # index into ItemIndex
    sell: list[int]
    slots: int  # open item slots, from the Walkers similar players had destroyed
    phase: int  # 0 = lane estimate, 1 = later estimate
    share: float  # of the `similar` players, who bought it within their next few purchases
    similar: int  # players whose inventory really resembled ours here
    alternatives: list[dict] = field(default_factory=list)
    ahead_of: int | None = None  # the more common next buy that this one was put before
    ahead_share: float = 0.0  # of those who own both, how many bought this one first
    parts: list[int] = field(default_factory=list)  # usual components this path skips
    # never upgraded here though most do: what it becomes, and for how many of its owners
    becomes: list[tuple[int, float]] = field(default_factory=list)
    result: StepResult | None = None


class PathBuilder:
    def __init__(
        self,
        g: HeroGames,
        theta: np.ndarray,
        sd: np.ndarray | None = None,
        effect_weight=EFFECT_WEIGHT,
        mainstream=MAINSTREAM,
    ):
        """theta, sd: (2, items) adjusted effect and its error, in lane and later.

        Effects are relative to other items of the same price. Using them across
        prices was checked on held-out games and beats staying inside a price.
        """
        self.g, self.theta, self.weight = g, theta, effect_weight
        self.mainstream = mainstream
        self.ix = g.index
        self.key = g.b_player.astype(np.int64) * 1_000_000 + g.b_spent
        self.first = np.searchsorted(g.b_player, np.arange(g.n))
        self.last = np.searchsorted(g.b_player, np.arange(g.n), side="right") - 1
        self.curve = g.soul_curve()
        ok = np.isfinite(self.curve)
        self.curve_t = np.concatenate([[0], GRID[ok]])
        self.curve_nw = np.maximum.accumulate(np.concatenate([[600], self.curve[ok]]))
        self.has = g.bought_at < NEVER
        self.has_rate = self.has.mean(0)
        self.worse = np.zeros_like(theta, bool)
        if sd is not None and effect_weight:
            self.worse = (theta < -1.96 * sd) & (self.has_rate < KEEP_WORSE)
        self._first_share: dict[int, np.ndarray] = {}
        self._set_windows()
        self._set_clashes()
        self.banned = np.zeros(len(self.ix), bool)
        end = g.nw.max(1)
        self.final_median = float(np.median(end))
        self.cap = float(np.quantile(end, 0.8))

    def _set_windows(self) -> None:
        """Between which total spends do owners of each item buy it?"""
        n = len(self.ix)
        self.opens, self.late, self.closes = np.zeros(n), np.full(n, np.inf), np.full(n, np.inf)
        order = np.argsort(self.g.b_item, kind="stable")
        start = np.searchsorted(self.g.b_item[order], np.arange(n + 1))
        for k in range(n):
            spent = self.g.b_spent[order[start[k] : start[k + 1]]]
            if len(spent) >= 20:
                self.opens[k], self.late[k] = np.quantile(spent, [EARLY, LATE])
                if self.has_rate[k] < RARE:
                    self.closes[k] = self.late[k]

    def _set_clashes(self) -> None:
        """Pairs that players of this style avoid owning together."""
        own = self.has.astype(np.float32)
        both = own.T @ own
        chance = self.g.n * np.outer(self.has_rate, self.has_rate)
        self.clash = (both < CLASH * chance) & (chance >= 50)

    def time_at(self, souls: float) -> float | None:
        """When the median player has earned this much; None if later than we can see."""
        if souls > self.curve_nw[-1]:
            return None
        return float(np.interp(souls, self.curve_nw, self.curve_t))

    def _open_slots(self, players, e, weight, floor: int, ahead: int = 1) -> int:
        """Slots most similar players have open when they buy their next item."""
        walkers = self.g.b_walkers[np.minimum(e + ahead, self.last[players])]
        have = np.array([weight[walkers >= n].sum() for n in (1, 2, 3)]) / weight.sum()
        return max(floor, BASE_SLOTS + int((have >= 0.5).sum()))

    def _neighbours(self, held: np.ndarray, spent: int):
        """Each player's state when they had spent about as much as we have."""
        g, cost = self.g, self.ix.cost
        at = np.searchsorted(self.key, np.arange(g.n) * 1_000_000 + spent, side="right") - 1
        at = np.where(at >= self.first, at, self.first - 1)
        going = at < self.last  # they bought something afterwards
        players = np.flatnonzero(going & (self.last >= self.first))
        e = at[players]
        started = e >= self.first[players]
        now = np.where(started, g.b_t[e.clip(0)], -1)[:, None]
        theirs = (g.bought_at[players] <= now) & (g.gone_at[players] > now)
        both = theirs @ (cost * held)
        union = theirs @ cost + (cost * held).sum() - both
        sim = np.where(union > 0, both / np.maximum(union, 1), 1.0)
        usual = theirs.mean(0) if len(players) else np.zeros(len(self.ix))
        keep = max(400, len(players) // 20)
        if len(players) > keep:
            cut = np.partition(sim, -keep)[-keep]
            sel = sim >= cut
            players, e, now, theirs, sim = players[sel], e[sel], now[sel], theirs[sel], sim[sel]
        weight = np.exp(8 * (sim - sim.max(initial=0)))
        return players, e, now[:, 0], theirs, sim, weight, usual

    def _share_first(self, k: int) -> np.ndarray:
        """Of the players who own both, how many bought each other item before k?"""
        if k not in self._first_share:
            when = self.g.bought_at[self.has[:, k]]
            both = when < NEVER
            n = both.sum(0)
            first = (both & (when < when[:, [k]])).sum(0)
            self._first_share[k] = np.where(n >= 100, first / np.maximum(n, 1), 0.0)
        return self._first_share[k]

    def _comes_first(self, k: int, due, thin, part) -> tuple[int, int | None]:
        """Put first what players who own both items bought first.

        `thin` items are too rarely bought here to be moved up, unless they are a
        component of k and it is still their usual time and a slot is free (`part`).
        """
        lead, seen = k, {k}
        while True:
            component = self.ix.contains[k]
            ahead = due & np.where(component, part, ~thin) & (self._share_first(k) >= FIRST)
            ahead[list(seen)] = False
            if not ahead.any():
                return k, None if k == lead else lead
            k = int(np.argmax(np.where(ahead, self.has_rate, -1)))
            seen.add(k)

    def _parts(self, k: int) -> np.ndarray:
        """Components that most owners of upgrade k bought well before it."""
        out = np.zeros(len(self.ix), bool)
        when = self.g.bought_at[self.has[:, k]]
        for c in np.flatnonzero(self.ix.contains[k]):
            gap = when[:, k].astype(int) - when[:, c]
            before = gap >= 0
            out[c] = before.mean() >= FIRST and np.median(gap[before]) >= PART_GAP
        return out

    def _sale(self, held, buying, needed, players, e, now, theirs, weight) -> int:
        """Which held item similar players give up around now."""
        g, ix = self.g, self.ix
        horizon = g.b_t[np.minimum(e + LOOKAHEAD, self.last[players])][:, None]
        gone = g.gone_at[players]
        sold = theirs & (gone <= horizon) & (gone > now[:, None]) & ~g.merged[players]
        w = weight[:, None]
        rate = (sold * w).sum(0) / np.maximum((theirs * w).sum(0), 1e-9)
        # Prior: how often owners ever sell it, and cheap items before dear ones.
        n = (theirs * w).sum(0)
        prior = self._sold_rate * np.array([1, 1, 0.7, 0.3, 0.15])[ix.tier]
        rate = (rate * n + prior * 30) / (n + 30)
        parts = ix.contains[needed].any(0)  # still to be merged into something
        if (held & ~ix.contains[buying] & ~parts).any():
            rate[parts] = -1
        rate[~held | ix.contains[buying]] = -2
        return int(np.argmax(rate))

    def build(self) -> list[PathStep]:
        """Two passes: the first settles which items, the second their order.

        Going step by step, a cheap early item can be overlooked until it is late.
        Once the whole set is known, it is bought when players normally buy it.
        """
        sold = (self.g.b_gone < NEVER) & ~self.g.b_merged
        n = len(self.ix)
        owners = np.maximum(np.bincount(self.g.b_item, minlength=n), 1)
        self._sold_rate = np.bincount(self.g.b_item[sold], minlength=n) / owners

        while True:
            planned = np.zeros(n, bool)
            for step in self._grow(None):
                planned[step.item] = True
                planned |= self._parts(step.item)
            steps = self._grow(planned)
            self._check(steps)
            dead = self._dead_ends(steps)
            for step in dead:  # what almost everybody buys stays, with a note
                k = step.item
                if self.has_rate[k] >= STAPLE:
                    ups = np.flatnonzero(self.ix.contains[:, k])
                    into = [(int(u), float(self.has[self.has[:, k], u].mean())) for u in ups]
                    step.becomes = sorted([x for x in into if x[1] >= 0.1], key=lambda x: -x[1])[:2]
            dead = [step.item for step in dead if self.has_rate[step.item] < STAPLE]
            if not dead:
                break
            self.banned[dead] = True
        had: set[int] = set()
        for step in steps:
            had.add(step.item)
            step.parts = [int(c) for c in np.flatnonzero(self._parts(step.item)) if c not in had]
        return steps

    def _dead_ends(self, steps: list[PathStep]) -> list[PathStep]:
        """Components never upgraded here, though most who buy them then do upgrade."""
        g, left = self.g, {self.ix.pos[h] for h in steps[-1].result.held} if steps else set()
        out = []
        for s in steps:
            if s.item in left and self.ix.contains[:, s.item].any():
                near = np.abs(g.b_spent - s.result.total_needed) < 0.25 * s.result.total_needed
                merged = g.b_merged[near & (g.b_item == s.item)]
                if len(merged) >= 30 and merged.mean() >= DEAD_END:
                    out.append(s)
        return out

    def _grow(self, planned: np.ndarray | None) -> list[PathStep]:
        g, ix = self.g, self.ix
        held = np.zeros(len(ix), bool)
        done = np.zeros(len(ix), bool)  # bought, merged or no longer buildable
        spent, refunds, slots = 0, 0.0, BASE_SLOTS
        steps: list[PathStep] = []
        while spent < self.cap and len(steps) < MAX_STEPS:
            players, e, now, theirs, sim, weight, usual = self._neighbours(held, spent)
            if len(players) < 100:
                break
            score, soon, near = (np.zeros(len(ix)) for _ in range(3))
            close_by = sim >= 0.6 if held.any() else np.ones(len(players), bool)
            for r in range(LOOKAHEAD):
                nxt = e + 1 + r
                ok = nxt <= self.last[players]
                k, w = g.b_item[nxt[ok]], weight[ok]
                np.add.at(score, k, w * DISCOUNT**r)
                np.add.at(soon, k, w)
                np.add.at(near, k, close_by[ok])
            near /= max(1, close_by.sum())
            # Players who lack a staple as we do are mostly those who never buy it,
            # so what everybody else already has must count too.
            score = score / weight.sum() + CATCH_UP * usual
            soon /= weight.sum()

            price = ix.cost - (ix.contains & held) @ ix.cost
            after = spent + price
            # Lane or later? What counts is when the item can be paid for.
            when = np.interp(after - refunds, self.curve_nw, self.curve_t, right=np.inf)
            phase = (when >= 600).astype(int)
            effect = np.where(phase == 0, self.theta[0], self.theta[1])
            worse = np.where(phase == 0, self.worse[0], self.worse[1])

            blocked = done | held | ix.contains[held].any(0)
            actives = held & ix.active
            for k in np.flatnonzero(ix.active & ~blocked):
                if (actives & ~ix.contains[k]).sum() >= MAX_ACTIVES:
                    blocked[k] = True
            blocked |= worse | self.clash[held].any(0) | self.banned
            blocked |= after < self.opens
            late = (after > self.closes) & ~(ix.contains & held).any(1)
            # How many of all players of this style who got this far ever own it?
            reached = g.b_spent[self.last] >= spent
            seen = self.has[reached].mean(0)
            # Not an uncommon item that rules out a more common one still to come.
            rival = np.where(blocked | held, 0, self.has_rate)
            blocked |= (self.has_rate < RARE) & (self.clash & (rival > self.has_rate[:, None])).any(
                1
            )
            blocked |= seen < SEEN
            thin = ((soon < FLOOR) & (self.has_rate < STAPLE)) | late
            if (blocked | thin | (score <= 0)).all() and spent < self.final_median:
                thin = soon < FLOOR / 2  # players part ways here: take the most common way
            score[blocked | thin] = 0
            score *= seen**self.mainstream  # similar players are few late on
            if score.max() <= 0:
                break
            close = score >= CLOSE * score.max()
            value = np.where(close, np.log(np.maximum(score, 1e-9)) + self.weight * effect, -np.inf)
            k = int(np.argmax(value))
            slots = self._open_slots(players, e, weight, slots)
            full = held.sum() >= slots
            ahead_of = None
            if planned is not None:
                part = np.zeros(len(ix), bool) if full else after <= self.late
                k, ahead_of = self._comes_first(k, planned & ~blocked, thin, part)
            merged = held & ix.contains[k]
            if full and not merged.any():
                # A slot opens soon: first upgrade something we hold, if we can.
                upgrades = np.isfinite(value) & (ix.contains & held).any(1)
                if upgrades.any() and self._open_slots(players, e, weight, slots, 3) > slots:
                    k, ahead_of = int(np.argmax(np.where(upgrades, value, -np.inf))), None
                    merged = held & ix.contains[k]
            sell = []
            if held.sum() - merged.sum() + 1 > slots:
                needed = np.zeros(len(ix), bool) if planned is None else planned & ~done & ~held
                s = self._sale(held, k, needed, players, e, now, theirs, weight)
                sell = [s]
                held[s] = False
                refunds += ix.cost[s] * 0.5
                done |= ix.contains[:, s]  # its upgrades would now cost full price
            others = [int(o) for o in np.argsort(-value) if o != k and np.isfinite(value[o])]
            steps.append(
                PathStep(
                    item=k,
                    sell=sell,
                    slots=slots,
                    phase=int(phase[k]),
                    share=float(near[k]),
                    similar=int(close_by.sum()),
                    alternatives=[
                        {"item": o, "share": float(near[o]), "phase": int(phase[o])}
                        for o in others[:3]
                    ],
                    ahead_of=ahead_of,
                    ahead_share=0.0 if ahead_of is None else float(self._share_first(ahead_of)[k]),
                )
            )
            spent += int(price[k])
            held[merged] = False
            held[k] = True
            done |= merged
            done[k] = True
            done |= ix.contains[k]
        return steps

    def _check(self, steps: list[PathStep]) -> None:
        ids = self.ix.ids
        results = walk(
            self.ix.catalog,
            [Step(int(ids[s.item]), tuple(int(ids[i]) for i in s.sell), s.slots) for s in steps],
            self.time_at,
        )
        for s, r in zip(steps, results, strict=True):
            s.result = r
            if r.problems:
                raise RuntimeError(f"illegal build step {r.item.name}: {r.problems}")


def least_combined(g: HeroGames, items: list[int]) -> tuple[int, float, list[int], int]:
    """Do these items go together? The pair owned together least, compared with chance.

    Returns its joint owners, those relative to chance, the pair, and the smallest
    number of joint owners of any pair.
    """
    if len(items) < 2:
        return g.n, 1.0, [], g.n
    owned = (g.bought_at[:, items] < NEVER).astype(np.float32)
    both = owned.T @ owned
    rate = owned.mean(0)
    lift = both / np.maximum(g.n * np.outer(rate, rate), 1e-9)
    np.fill_diagonal(lift, np.inf)
    a, b = np.unravel_index(np.argmin(lift), lift.shape)
    fewest = int(both[~np.eye(len(items), dtype=bool)].min())
    return int(both[a, b]), float(lift[a, b]), [items[a], items[b]], fewest


def overlap(a: list[PathStep], b: list[PathStep], index, souls: float) -> float:
    """How alike two builds are once `souls` are spent (0 to 1, by item cost)."""

    def held(steps):
        out: list[int] = []
        for s in steps:
            if s.result.total_needed > souls:
                break
            out = s.result.held
        return {index.pos[i] for i in out}

    x, y = held(a), held(b)
    cost = index.cost
    return float(sum(cost[i] for i in x & y) / max(1, sum(cost[i] for i in x | y)))
