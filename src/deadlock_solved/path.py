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
FIRST = 0.65  # buy j before k if this many of those who buy both do so
CATCH_UP = 1.0  # pull toward items most of the style already holds at this spend
MAX_STEPS = 34


@dataclass
class PathStep:
    item: int  # index into ItemIndex
    sell: list[int]
    slots: int  # open item slots, from the Walkers similar players had destroyed
    phase: int  # 0 = lane estimate, 1 = later estimate
    share: float  # of similar players who bought it within the next few purchases
    similar: int  # players whose inventory really resembled ours here
    alternatives: list[dict] = field(default_factory=list)
    result: StepResult | None = None


class PathBuilder:
    def __init__(
        self, g: HeroGames, theta: np.ndarray, effect_weight=EFFECT_WEIGHT, mainstream=MAINSTREAM
    ):
        """theta: (2, items) posterior mean effect in lane and later."""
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
        self._before: dict[int, np.ndarray] = {}
        end = g.nw.max(1)
        self.final_median = float(np.median(end))
        self.cap = float(np.quantile(end, 0.8))

    def time_at(self, souls: float) -> float | None:
        """When the median player has earned this much; None if later than we can see."""
        if souls > self.curve_nw[-1]:
            return None
        return float(np.interp(souls, self.curve_nw, self.curve_t))

    def _open_slots(self, players, e, weight, floor: int) -> int:
        """Slots most similar players have open when they buy their next item."""
        walkers = self.g.b_walkers[np.minimum(e + 1, self.last[players])]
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

    def _comes_first(self, k: int, open_items: np.ndarray) -> int:
        """Put first what players who own both items bought first."""
        seen = {k}
        while True:
            ahead = open_items & self._usually_before(k)
            ahead[list(seen)] = False
            if not ahead.any():
                return k
            k = int(np.argmax(np.where(ahead, self.has_rate, -1)))
            seen.add(k)

    def _usually_before(self, k: int) -> np.ndarray:
        if k not in self._before:
            when = self.g.bought_at[self.has[:, k]]
            both = when < NEVER
            n = both.sum(0)
            first = (both & (when < when[:, [k]])).sum(0)
            self._before[k] = (n >= 100) & (first >= FIRST * n)
        return self._before[k]

    def _sale(self, held, buying, players, e, now, theirs, weight) -> int:
        """Which held item similar players give up around now."""
        g, ix = self.g, self.ix
        horizon = g.b_t[np.minimum(e + LOOKAHEAD, self.last[players])][:, None]
        gone = g.gone_at[players]
        sold = theirs & (gone <= horizon) & (gone > now[:, None]) & ~g.merged[players]
        w = weight[:, None]
        rate = (sold * w).sum(0) / np.maximum((theirs * w).sum(0), 1e-9)
        # Prior: cheap items go first, so that rarely held items do not win on noise.
        n = (theirs * w).sum(0)
        prior = np.array([0, 0.10, 0.04, 0.005, 0.002])[ix.tier]
        rate = (rate * n + prior * 30) / (n + 30)
        rate[~held | ix.contains[buying]] = -1
        return int(np.argmax(rate))

    def build(self) -> list[PathStep]:
        """Two passes: the first settles which items, the second their order.

        Going step by step, a cheap early item can be overlooked until it is late.
        Once the whole set is known, it is bought when players normally buy it.
        """
        planned = np.zeros(len(self.ix), bool)
        planned[[s.item for s in self._grow(None)]] = True
        steps = self._grow(planned)
        self._check(steps)
        return steps

    def _grow(self, planned: np.ndarray | None) -> list[PathStep]:
        g, ix = self.g, self.ix
        held = np.zeros(len(ix), bool)
        used = np.zeros(len(ix), bool)
        spent, refunds, slots = 0, 0.0, BASE_SLOTS
        steps: list[PathStep] = []
        while spent < self.cap and len(steps) < MAX_STEPS:
            players, e, now, theirs, sim, weight, usual = self._neighbours(held, spent)
            if len(players) < 100:
                break
            score = np.zeros(len(ix))
            soon = np.zeros(len(ix))
            for r in range(LOOKAHEAD):
                nxt = e + 1 + r
                ok = nxt <= self.last[players]
                np.add.at(score, g.b_item[nxt[ok]], weight[ok] * DISCOUNT**r)
                np.add.at(soon, g.b_item[nxt[ok]], weight[ok])
            # Players who lack a staple as we do are mostly those who never buy it,
            # so what everybody else already has must count too.
            score = score / weight.sum() + CATCH_UP * usual
            soon /= weight.sum()
            blocked = used | held | ix.contains[held | used].any(0)
            actives = held & ix.active
            for k in np.flatnonzero(ix.active & ~blocked):
                if (actives & ~ix.contains[k]).sum() >= MAX_ACTIVES:
                    blocked[k] = True
            score[blocked] = 0
            # Similar players are few late on, so also ask how many of all players
            # of this style who got this far ever own the item.
            reached = g.b_spent[self.last] >= spent
            score *= (self.has[reached].mean(0)) ** self.mainstream
            if score.max() <= 0:
                break
            t = self.time_at(max(spent - refunds, 600))
            phase = 0 if t is not None and t < 600 else 1
            close = score >= CLOSE * score.max()
            value = np.where(
                close, np.log(np.maximum(score, 1e-9)) + self.weight * self.theta[phase], -np.inf
            )
            k = int(np.argmax(value))
            if planned is not None:
                k = self._comes_first(k, planned & ~blocked)
            merged = held & ix.contains[k]
            price = int(ix.cost[k] - ix.cost[merged].sum())
            slots = self._open_slots(players, e, weight, slots)
            sell = []
            if held.sum() - merged.sum() + 1 > slots:
                s = self._sale(held, k, players, e, now, theirs, weight)
                sell = [s]
                held[s] = False
                refunds += ix.cost[s] * 0.5
            others = [int(o) for o in np.argsort(-value) if o != k and np.isfinite(value[o])]
            steps.append(
                PathStep(
                    item=k,
                    sell=sell,
                    slots=slots,
                    phase=phase,
                    share=float(soon[k]),
                    similar=int((sim >= 0.6).sum()) if held.any() else len(players),
                    alternatives=[{"item": o, "share": float(soon[o])} for o in others[:3]],
                )
            )
            held[merged] = False
            held[k] = True
            used[k] = True
            used |= merged
            spent += price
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


def pair_support(g: HeroGames, final: list[int]) -> tuple[int, tuple[int, int] | None]:
    """The rarest pair in the final inventory and how many players owned both."""
    owned = g.bought_at[:, final] < 32000
    both = owned.T.astype(np.int32) @ owned.astype(np.int32)
    np.fill_diagonal(both, np.iinfo(np.int32).max)
    if len(final) < 2:
        return 0, None
    a, b = np.unravel_index(np.argmin(both), both.shape)
    return int(both[a, b]), (final[a], final[b])
