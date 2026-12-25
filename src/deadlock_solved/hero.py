"""One hero's games, with the lookups that every analysis step shares."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path

import numpy as np

from .economy import Catalog
from .model import GRID, NEVER


class ItemIndex:
    """Catalog arrays in the order used by the `b_item` column."""

    def __init__(self, catalog: Catalog):
        self.catalog = catalog
        self.ids = np.array(sorted(catalog.items))
        items = [catalog[i] for i in self.ids]
        self.pos = {int(i): n for n, i in enumerate(self.ids)}
        self.cost = np.array([i.cost for i in items])
        self.tier = np.array([i.tier for i in items])
        self.slot = np.array([("weapon", "vitality", "spirit").index(i.slot) for i in items])
        self.active = np.array([i.active for i in items])
        self.imbue = np.array([i.imbue for i in items])
        self.melee = np.array([i.melee for i in items])
        self.name = [i.name for i in items]
        n = len(items)
        # contains[u, c]: upgrade u was built from item c, directly or not
        self.contains = np.zeros((n, n), bool)
        for u, item in enumerate(items):
            for c in catalog.ancestors(item.id):
                self.contains[u, self.pos[c]] = True

    def __len__(self):
        return len(self.ids)


class HeroGames:
    def __init__(self, path: Path, index: ItemIndex, subset: str = "all", players=None):
        self.index = index
        with np.load(path) as z:
            d = {k: z[k] for k in z.files}
        n = len(d["won"])
        keep = np.ones(n, bool) if subset == "all" else d["train"] == (subset == "train")
        if players is not None:
            keep &= players
        self._fill(d, keep)
        self._add_prices()

    def _fill(self, d, keep):
        new = np.cumsum(keep) - 1
        for k, v in d.items():
            if k[:2] in ("b_", "a_"):
                rows = keep[d[k[:2] + "player"]]
                setattr(self, k, new[v[rows]] if k.endswith("player") else v[rows])
            else:
                setattr(self, k, v[keep])
        self._raw = {k: getattr(self, k) for k in d}
        self.n = int(keep.sum())

    def subset(self, keep) -> HeroGames:
        out = object.__new__(HeroGames)
        out.index = self.index
        out._fill(self._raw, keep)
        return out

    # -- purchases -----------------------------------------------------------
    @cached_property
    def bought_at(self) -> np.ndarray:
        """(players, items) second of the first purchase, or NEVER."""
        out = np.full((self.n, len(self.index)), NEVER, np.int16)
        np.minimum.at(out, (self.b_player, self.b_item), self.b_t)
        return out

    @cached_property
    def gone_at(self) -> np.ndarray:
        """(players, items) second it left the inventory for good, or NEVER."""
        out = np.full((self.n, len(self.index)), -1, np.int16)
        np.maximum.at(out, (self.b_player, self.b_item), self.b_gone)
        out[out < 0] = NEVER
        return out

    @cached_property
    def merged(self) -> np.ndarray:
        out = np.zeros((self.n, len(self.index)), bool)
        out[self.b_player[self.b_merged], self.b_item[self.b_merged]] = True
        return out

    @cached_property
    def owned_or_built_at(self) -> np.ndarray:
        """First time a player had the item or an upgrade that contains it."""
        out = self.bought_at.copy()
        for c in np.flatnonzero(self.index.contains.any(0)):
            ups = np.flatnonzero(self.index.contains[:, c])
            out[:, c] = np.minimum(out[:, c], self.bought_at[:, ups].min(1))
        return out

    def _add_prices(self) -> None:
        """b_price: souls paid after credit for merged components.
        b_spent: the player's running total, including this purchase."""
        cost = self.index.cost[self.b_item].astype(np.int64)
        key = self.b_player.astype(np.int64) * 40000
        buys = key + self.b_t
        # A component merges at the second its upgrade is bought. Several buys
        # can share that second, so walk forward to the one built from it.
        part = np.flatnonzero(self.b_merged)
        when = key[part] + self.b_gone[part]
        at = np.searchsorted(buys, when)
        credit = np.zeros(len(cost), np.int64)
        while len(part):
            ok = at < len(buys)
            ok[ok] &= buys[at[ok]] == when[ok]
            part, when, at = part[ok], when[ok], at[ok]
            hit = self.index.contains[self.b_item[at], self.b_item[part]]
            np.add.at(credit, at[hit], cost[part[hit]])
            part, when, at = part[~hit], when[~hit], at[~hit] + 1
        price = np.maximum(cost - credit, 0)
        total = np.cumsum(price)
        start = np.searchsorted(self.b_player, np.arange(self.n))
        before = np.concatenate([[0], total])[start]
        self.b_price = self._raw["b_price"] = price
        self.b_spent = self._raw["b_spent"] = total - before[self.b_player]

    def soul_curve(self, q=0.5) -> np.ndarray:
        """Quantile of net worth at each snapshot, among games still running."""
        out = np.full(len(GRID), np.nan)
        for g in range(len(GRID)):
            v = self.nw[:, g]
            v = v[v > 0]
            if len(v) >= 200:
                out[g] = np.quantile(v, q)
        return out
