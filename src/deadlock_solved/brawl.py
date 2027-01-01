"""Street Brawl: what every item is worth when it is offered, for every hero.

There is no shop in this mode. Before each round a player picks one of three random items, three
times. So instead of an order to buy things in, the answer is a list: of what you are offered,
take the item that is worth the most.

1. One model of who wins a round, over all matches: both teams' heroes, who won the rounds before,
   how good the players usually are, and all items that all eight of them hold. Teams get equal
   souls and equally rare offers, and what is offered is chance, so this is close to a fair test.
2. What is left is explained hero by hero: how much more or less an item does for this hero than
   for others, and the ability points. Everything is shrunk by how much such numbers really vary,
   so an item that a hero rarely takes counts about as much as it does for everybody.

The settings below were chosen by how well they explain matches the model had not seen. This
module reads and writes only data/brawl/. No other build depends on it.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from . import brawl_games
from .assets import Assets
from .brawl_games import ROUNDS, SIDE, Games

log = logging.getLogger(__name__)
SLOTS = ("weapon", "vitality", "spirit")
PAIRS = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]  # of item types one player holds
CHUNK = 2500  # matches at a time
WORKERS = 3
VAR = 0.25  # of a round that is won or lost
FREE = 1e-3  # hardly any shrinkage
# How much the true values differ, in chances of winning a round. Anything smaller than this in
# the data is pulled toward the tier (first list) or toward the all-hero value (second list).
# Items get a number per tier: Legendaries differ far more, from each other and between heroes.
EVERYONE = {
    "hero": 0.05, "tier": 0.05, "enhanced": 0.03, "item": (0.006, 0.011, 0.016, 0.017, 0.04),
    "item_enhanced": 0.015, "early": 0.01, "past": 0.03,
}  # fmt: skip
# Pulled toward these and not toward zero. With few matches it matters: an enhanced Legendary came
# out at 1 point in the first two hours of a patch, and at 5 after some days.
EXPECTED = {"enhanced": 0.03, "past": 0.13}
PER_HERO = {
    "item": (0.005, 0.007, 0.011, 0.013, 0.034), "item_enhanced": 0.006, "early": 0.006,
    "tier": 0.004, "pair": 0.0005, "slot": 0.005, "enhanced": 0.004, "points": 0.02,
}  # fmt: skip
STEPS = 3  # of the all-hero model, see _past
MIN_GAMES = 200  # of a hero, to get a list
MIN_PICKS = 30  # a hero that took an item less often was hardly ever offered it
MIN_STATE = 0.02  # share of players a way to spend ability points needs, to be looked at at all
COMMON = 0.05  # and to be recommended
TOP_BADGE = 81  # Oracle 1


class Columns:
    """Named groups of columns of a design matrix."""

    def __init__(self, **sizes: int):
        self.sizes, self.at, self.n = sizes, {}, 0
        for name, size in sizes.items():
            self.at[name] = self.n
            self.n += size

    def __getitem__(self, name: str) -> slice:
        return slice(self.at[name], self.at[name] + self.sizes[name])

    def penalty(self, spread: dict, tier: np.ndarray) -> np.ndarray:
        """How strongly each column is pulled to zero. spread: one number, or one per item tier."""
        out = np.full(self.n, FREE)
        for name in self.sizes.keys() & spread.keys():
            true = np.asarray(spread[name], float)
            out[self[name]] = VAR / (true[tier] if true.ndim else true) ** 2
        return out


@dataclass
class Table:
    """The matches as the model needs them. Items, heroes and types are numbered from 0."""

    g: Games
    items: np.ndarray
    tier: np.ndarray  # by item, from 0
    slot: np.ndarray  # by item: weapon, vitality or spirit
    heroes: np.ndarray
    item: np.ndarray  # by pick
    hero: np.ndarray  # by player
    side: np.ndarray  # by player: +1 or -1
    first: np.ndarray  # by player: its first pick
    held: np.ndarray  # player x round x type: how many they own
    record: np.ndarray  # by player: wins, fights and enhanced picks in their other games; rank
    top: np.ndarray  # by player: known to be Oracle or higher
    absent: np.ndarray  # player x round: picks they did not make in that draft, mostly leavers
    levels: np.ndarray  # player x round x ability: 0 locked, else its upgrades so far, 1 to 3
    part: np.ndarray  # by match: 0 to 3 = later * 2 + half


def owned(t: Table, k: int, rows=slice(None)) -> np.ndarray:
    return (t.g.round[rows] <= k) & (t.g.until[rows] > k)


def _others(values, account, group) -> np.ndarray:
    """Each player's average in their other games, compared with others on the same hero, shrunk
    by how much one game says."""
    n = np.bincount(group)
    v = values - (np.bincount(group, weights=values) / np.maximum(n, 1))[group]
    _, who = np.unique(account, return_inverse=True)
    games, total = np.bincount(who), np.bincount(who, weights=v)
    pairs = (games * (games - 1)).sum()
    if not pairs:
        return np.zeros(len(v))
    same = (total**2 - np.bincount(who, weights=v * v)).sum() / pairs
    if same <= 0:
        return np.zeros(len(v))
    return (total[who] - v) / (games[who] - 1 + (v.var() - same) / same)


def strong_players(folder: Path) -> np.ndarray:
    """Accounts whose last ranked game in our normal matches was at Oracle or higher."""
    last: dict[int, int] = {}
    for f in brawl_games.window_order(folder):
        tab = pq.read_table(f, columns=["account_id", "rank"])
        last.update(zip(tab["account_id"].to_pylist(), tab["rank"].to_pylist(), strict=True))
    return np.array(sorted(a for a, r in last.items() if r >= TOP_BADGE), dtype=np.uint32)


def table(g: Games, assets: Assets, strong: np.ndarray, later=0.2) -> Table:
    items, item = np.unique(g.item, return_inverse=True)
    raw = [assets.items[int(i)] for i in items]
    slot = np.array([SLOTS.index(i["item_slot_type"]) for i in raw])
    heroes, hero = np.unique(g.hero, return_inverse=True)
    players, m = len(g.account), np.arange(len(g))
    held = np.zeros((players, ROUNDS, 3), np.int16)
    levels = np.zeros((players, ROUNDS, 4), np.int8)
    for k in range(ROUNDS):
        a = (g.round <= k) & (g.until > k)
        flat = np.bincount(g.player[a] * 3 + slot[item[a]], minlength=players * 3)
        held[:, k] = flat.reshape(-1, 3)
    place = {a: n for h in heroes for n, a in enumerate(assets.signature.get(int(h), ()))}
    codes, back = np.unique(g.s_ability, return_inverse=True)
    spell = np.array([place.get(int(a), -1) for a in codes], dtype=int)[back]
    ok = spell >= 0
    np.maximum.at(levels, (g.s_player[ok], g.s_round[ok].clip(0), spell[ok]), g.s_level[ok])
    levels = np.maximum.accumulate(levels, 1)

    chosen = np.bincount(
        (g.player.astype(np.int64) * ROUNDS + g.round.clip(0))[~g.gift], minlength=players * ROUNDS
    )
    absent = (3 - chosen.reshape(-1, ROUNDS)).clip(0).astype(np.float32)
    won = (g.winner == 0).sum(1) > (g.winner == 1).sum(1)
    mine = np.repeat(won, 2 * SIDE) == (g.team == 0)
    fights = g.kills + 0.5 * g.assists - g.deaths.astype(float)
    fights /= np.repeat(g.rounds, 2 * SIDE)
    fine = np.bincount(g.player[~g.gift], weights=g.enhanced[~g.gift], minlength=players)
    record = [_others(v, g.account, hero) for v in (mine.astype(float), fights, fine)]
    top = np.isin(g.account, strong)
    cut = np.quantile(g.start, 1 - later) if len(g) else 0
    return Table(
        g=g,
        items=items,
        tier=np.array([i["item_tier"] for i in raw]) - 1,
        slot=slot,
        heroes=heroes,
        item=item,
        hero=hero,
        side=np.where(g.team == 0, 1.0, -1.0).astype(np.float32),
        first=np.searchsorted(g.player, np.arange(players + 1)),
        held=held,
        record=np.column_stack([*record, top]),
        top=top,
        absent=absent,
        levels=levels,
        part=(g.start > cut) * 2 + m % 2,
    )


def _pair_counts(held) -> list[np.ndarray]:
    n = held.astype(np.float32)
    return [n[:, a] * (n[:, a] - 1) / 2 if a == b else n[:, a] * n[:, b] for a, b in PAIRS]


def _add(x: np.ndarray, row, col, value) -> None:
    """x[row, col] += value, where the same place may come up twice."""
    np.add.at(x.reshape(-1), row * x.shape[1] + col, value)


# ---- step 1: all heroes together ------------------------------------------------------------


def _history(winner: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """How the rounds before round k went: a pattern, and which team it favours."""
    lead = np.where(winner[:, 0] == 0, 1, -1)
    same = (winner[:, :k] == winner[:, :1]) @ (2 ** np.arange(k)) if k else np.zeros(len(winner))
    return 16 * (k - 1) + same.astype(int), lead


def all_columns(t: Table) -> Columns:
    n = len(t.items)
    return Columns(
        side=1, history=16 * (ROUNDS - 1), absent=1, record=t.record.shape[1],
        hero=len(t.heroes) * ROUNDS,
        tier=5 * ROUNDS, enhanced=5 * ROUNDS, pair=len(PAIRS), item=n, item_enhanced=n, early=n,
    )  # fmt: skip


def _early(k: int) -> float:
    return 0.5 if k < 2 else -0.5


def _all_rows(t: Table, c: Columns, m0: int, m1: int) -> np.ndarray:
    """One row per match and round; what team 0 has counts +1, what team 1 has -1."""
    g, wide = t.g, 2 * SIDE
    x = np.zeros(((m1 - m0) * ROUNDS, c.n), np.float32)
    x[:, c.at["side"]] = 1
    who = np.arange(wide * m0, wide * m1)
    own_row, side = who // wide - m0, t.side[who]
    rows = slice(t.first[wide * m0], t.first[wide * m1])
    p, i, e = g.player[rows], t.item[rows], g.enhanced[rows]
    for k in range(ROUNDS):
        if k:
            pattern, lead = _history(g.winner[m0:m1], k)
            x[np.arange(m1 - m0) * ROUNDS + k, c.at["history"] + pattern] = lead
        row = own_row * ROUNDS + k
        _add(x, row, np.full(len(row), c.at["absent"]), side * t.absent[who, k])
        for j in range(t.record.shape[1]):
            _add(x, row, c.at["record"] + j, side * t.record[who, j].astype(np.float32))
        _add(x, row, c.at["hero"] + t.hero[who] * ROUNDS + k, side)
        for j, v in enumerate(_pair_counts(t.held[who, k])):
            _add(x, row, c.at["pair"] + j, v * side)
        a = np.flatnonzero(owned(t, k, rows))
        row, s, it = (p[a] // wide - m0) * ROUNDS + k, t.side[p[a]], i[a]
        _add(x, row, c.at["tier"] + t.tier[it] * ROUNDS + k, s)
        _add(x, row, c.at["item"] + it, s)
        _add(x, row, c.at["early"] + it, s * np.float32(_early(k)))
        b = e[a]
        _add(x, row[b], c.at["enhanced"] + t.tier[it[b]] * ROUNDS + k, s[b])
        _add(x, row[b], c.at["item_enhanced"] + it[b], s[b])
    return x


@dataclass
class Fit:
    b: np.ndarray
    cov: np.ndarray
    past: np.ndarray = None  # by round: how much of what a team had in earlier rounds is taken off


# Which parts of the matches a fit learns from: all of them; the first 80%; two random halves.
SPLITS = ((0, 1, 2, 3), (0, 1), (0, 2), (1, 3))
LATE = ROUNDS - 1  # rounds that have a round before them


def _past(x: np.ndarray, b: np.ndarray) -> np.ndarray:
    """What the model says a team's heroes and items were worth in the rounds before, summed.

    Two teams have the same score, but one had the better items: then it is probably the weaker
    team. Without this, the model would say that of the items, and all numbers come out too small.
    x: whole matches, b: one column per split, without what the score is worth.
    """
    e = (x @ b).reshape(-1, ROUNDS, b.shape[1]).cumsum(1)
    return np.concatenate([np.zeros_like(e[:, :1]), e[:, :-1]], 1)


def _solve(gram, xy, penalty, expected=0.0) -> Fit:
    inverse = np.linalg.inv(gram + np.diag(penalty))
    return Fit(inverse @ (xy + penalty * expected), inverse * VAR)


def fit_all(t: Table, c: Columns) -> tuple[list[Fit], np.ndarray]:
    """The model over all heroes for each split, and what each leaves unexplained of every round."""
    n, won, many = len(t.g), t.g.winner, len(SPLITS)
    y = np.where(won < 0, np.nan, np.where(won == 0, 0.5, -0.5))
    which = np.tile(np.arange(ROUNDS), CHUNK)
    wide = c.n + many * LATE  # the columns, then those of _past for each split

    def each(work) -> list:
        with ThreadPoolExecutor(WORKERS) as pool:
            return list(pool.map(work, range(0, n, CHUNK)))

    def add_up(m0, b=None):
        """Sums over a chunk by part: of the columns (first time), or of those of _past."""
        m1 = min(n, m0 + CHUNK)
        x, yy = _all_rows(t, c, m0, m1), y[m0:m1].ravel()
        q = x
        if b is not None:
            q = np.zeros((len(x), many * LATE), np.float32)
            past = _past(x, b).reshape(-1, many)
            for k in range(LATE):
                late = which[: len(x)] == k + 1
                q[late, k::LATE] = -past[late]
            x = np.concatenate([x, q], 1)
        part = np.repeat(t.part[m0:m1], ROUNDS)
        for z in range(4):
            use = (part == z) & ~np.isnan(yy)
            yield q[use].T @ x[use], q[use].T @ yy[use].astype(np.float32)

    gram, xy = np.zeros((4, wide, wide)), np.zeros((4, wide))
    for rows in each(lambda m: list(add_up(m))):
        for z, (a, b) in enumerate(rows):
            gram[z, : c.n, : c.n] += a
            xy[z, : c.n] += b
    penalty = np.r_[c.penalty(EVERYONE, t.tier), np.full(LATE, VAR / EVERYONE["past"] ** 2)]
    expected = np.zeros(c.n + LATE)
    expected[c["enhanced"]], expected[c.n :] = EXPECTED["enhanced"], EXPECTED["past"]

    def solve(late: int) -> list[Fit]:
        fits = []
        for s, parts in enumerate(SPLITS):
            at = np.r_[: c.n, c.n + s * LATE : c.n + s * LATE + late]
            f = _solve(gram[list(parts)].sum(0)[np.ix_(at, at)], xy[list(parts)].sum(0)[at],
                       penalty[: len(at)], expected[: len(at)])  # fmt: skip
            past = np.r_[0.0, f.b[c.n :], np.zeros(LATE - late)]
            fits.append(Fit(f.b[: c.n], f.cov[: c.n, : c.n], past))
        return fits

    fits = solve(0)
    for _ in range(STEPS):
        lasting = np.column_stack([f.b for f in fits]).astype(np.float32)
        lasting[c["history"]] = 0
        gram[:, c.n :], gram[:, :, c.n :], xy[:, c.n :] = 0, 0, 0
        for rows in each(lambda m, b=lasting: list(add_up(m, b))):
            for z, (a, b) in enumerate(rows):
                gram[z, c.n :] += a
                xy[z, c.n :] += b
        gram[:, : c.n, c.n :] = gram[:, c.n :, : c.n].transpose(0, 2, 1)
        fits = solve(LATE)
    beta = np.column_stack([f.b for f in fits]).astype(np.float32)
    fade = np.array([f.past for f in fits]).T.astype(np.float32)
    left = np.full((n, ROUNDS, many), np.nan, np.float32)

    def leave(m0):
        m1 = min(n, m0 + CHUNK)
        x = _all_rows(t, c, m0, m1)
        said = (x @ beta).reshape(-1, ROUNDS, many) - fade * _past(x, lasting)
        left[m0:m1] = y[m0:m1, :, None] - said

    each(leave)
    return fits, left


# ---- step 2: hero by hero -------------------------------------------------------------------


@dataclass
class HeroFit:
    c: Columns
    fits: list[Fit]
    states: list[np.ndarray]  # by round: the common ways to have spent the points, as codes
    shares: list[np.ndarray]
    held: np.ndarray  # round x type: what a player of this hero typically owns


BASE = np.array([64, 16, 4, 1])  # packs four levels, 0 to 3, into one number


def _states(t: Table, who) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    code = t.levels[who].astype(int) @ BASE
    states, shares = [], []
    for k in range(ROUNDS - 1):
        here = code[t.g.rounds[who // (2 * SIDE)] > k, k]
        values, n = np.unique(here, return_counts=True)
        keep = n >= max(MIN_STATE * len(here), 1)
        states.append(values[keep])
        shares.append(n[keep] / max(len(here), 1))
    return states, shares, code


def fit_hero(t: Table, h: int, left: np.ndarray, past: np.ndarray) -> HeroFit:
    """What is special about a hero. past: as in Fit, for what it had in earlier rounds."""
    g, wide, n = t.g, 2 * SIDE, len(t.items)
    who = np.flatnonzero(t.hero == h)
    match, side = who // wide, t.side[who]
    states, shares, code = _states(t, who)
    at = np.cumsum([0] + [len(s) for s in states])
    c = Columns(
        item=n, item_enhanced=n, early=n, tier=5 * ROUNDS, pair=len(PAIRS), slot=3 * ROUNDS,
        enhanced=ROUNDS, points=int(at[-1]),
    )  # fmt: skip
    count = t.first[who + 1] - t.first[who]
    row = np.repeat(np.arange(len(who)), count)
    pick = np.arange(count.sum()) + np.repeat(t.first[who] - np.r_[0, np.cumsum(count)[:-1]], count)
    item, enhanced = t.item[pick], g.enhanced[pick]
    gram, xy = np.zeros((4, c.n, c.n)), np.zeros((4, len(SPLITS), c.n))
    typical, seen = np.zeros((ROUNDS, 3)), np.zeros((len(who), c.n), np.float32)
    for k in range(ROUNDS):
        on = g.rounds[match] > k
        if not on.any():
            continue
        x = np.zeros((len(who), c.n), np.float32)
        a = np.flatnonzero(owned(t, k, pick))
        r, i, e = row[a], item[a], enhanced[a]
        _add(x, r, c.at["item"] + i, np.float32(1))
        _add(x, r, c.at["early"] + i, np.float32(_early(k)))
        _add(x, r, c.at["tier"] + t.tier[i] * ROUNDS + k, np.float32(1))
        _add(x, r[e], c.at["item_enhanced"] + i[e], np.float32(1))
        _add(x, r[e], np.full(e.sum(), c.at["enhanced"] + k), np.float32(1))
        own = t.held[who, k]
        x[:, c.at["slot"] + np.arange(3) * ROUNDS + k] = own
        for j, v in enumerate(_pair_counts(own)):
            x[:, c.at["pair"] + j] = v
        typical[k] = own[on].mean(0)
        if k < ROUNDS - 1:
            for j, s in enumerate(states[k]):
                x[:, c.at["points"] + at[k] + j] = code[:, k] == s
        x -= np.float32(past[k]) * seen
        seen += x + np.float32(past[k]) * seen
        x, mm = x[on], match[on]
        x -= x.mean(0)
        y = left[mm, k] * side[on, None]
        y = (y - y.mean(0)).astype(np.float32)
        for z in range(4):
            use = t.part[mm] == z
            gram[z] += x[use].T @ x[use]
            xy[z] += y[use].T @ x[use]
    penalty = c.penalty(PER_HERO, t.tier)
    fits = [
        _solve(gram[list(s)].sum(0), xy[list(s), j].sum(0), penalty) for j, s in enumerate(SPLITS)
    ]
    return HeroFit(c, fits, states, shares, typical)


# ---- what goes on the page ------------------------------------------------------------------


@dataclass
class Weights:
    """How picks spread over the rounds and tiers, over all heroes."""

    when: np.ndarray  # tier x round: when items of the tier are held
    mix: np.ndarray  # by tier: share of all picks


def _weights(t: Table) -> Weights:
    chosen = ~t.g.gift
    tier = t.tier[t.item]
    rows = [np.bincount(tier[chosen & owned(t, k)], minlength=5) for k in range(ROUNDS)]
    when = np.array(rows, float).T
    when /= np.maximum(when.sum(1, keepdims=True), 1)
    mix = np.bincount(tier[chosen], minlength=5) / max(chosen.sum(), 1)
    return Weights(when, mix)


def _forms(t: Table, c: Columns, when: np.ndarray, held: np.ndarray, items) -> np.ndarray:
    """What each item adds to a round, as weights on the columns of a fit. when: by item x round.

    For the model of all heroes and for the one of a hero: both name their columns alike.
    """
    n, rows = len(items), np.arange(len(items))
    form = np.zeros((n, c.n))
    form[rows, c.at["item"] + items] = 1
    form[rows, c.at["early"] + items] = when @ [_early(k) for k in range(ROUNDS)]
    slot, tier = t.slot[items], t.tier[items]
    typical = when @ held  # what they hold next to it, by item x type
    for j, (a, b) in enumerate(PAIRS):
        form[:, c.at["pair"] + j] = (slot == a) * typical[:, b] + (a != b) * (
            (slot == b) * typical[:, a]
        )
    for k in range(ROUNDS):
        form[rows, c.at["tier"] + tier * ROUNDS + k] = when[:, k]
        if "slot" in c.at:
            form[rows, c.at["slot"] + slot * ROUNDS + k] = when[:, k]
    return form


def _enhanced_forms(t: Table, c: Columns, when: np.ndarray) -> np.ndarray:
    rows = np.arange(len(t.items))
    form = np.zeros((len(rows), c.n))
    form[rows, c.at["item_enhanced"] + rows] = 1
    each = c.sizes["enhanced"] == ROUNDS  # one number per round, or per tier and round
    for k in range(ROUNDS):
        form[rows, c.at["enhanced"] + (0 if each else t.tier * ROUNDS) + k] = when[:, k]
    return form


def _group_mean(form: np.ndarray, group: np.ndarray, weight: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((n, form.shape[1]))
    for j in range(n):
        w = np.where(group == j, weight, 0)
        if w.sum():
            out[j] = w @ form / w.sum()
    return out


class Values:
    """Numbers about one hero (or, without one, about all) with their uncertainty.

    Every number is a pair of weights: on the columns of the all-hero fit and of the hero's own.
    """

    def __init__(self, t: Table, c: Columns, fits: list[Fit], w: Weights, picks, held, hero=None):
        self.fits, self.hero, self.picks = fits, hero, picks
        every = np.arange(len(t.items))
        models = [c, *([hero.c] if hero else [])]
        when = w.when[t.tier]
        whole = [_forms(t, m, when, held, every) for m in models]
        self.typical = [_group_mean(f, t.tier, picks, 5) for f in whole]
        self.item = [f - m[t.tier] for f, m in zip(whole, self.typical, strict=True)]
        extra = [_enhanced_forms(t, m, when) for m in models]
        self.enhanced = extra
        self.tier_enhanced = [_group_mean(f, t.tier, picks, 5) for f in extra]
        early = [np.zeros_like(f) for f in whole]
        for m, f in zip(models, early, strict=True):
            f[every, m.at["early"] + every] = 1
        self.early = [f - _group_mean(f, t.tier, picks, 5)[t.tier] for f in early]
        # One tier up: an item of the next tier, held when items of that tier are held.
        up = []
        for m, mine in zip(models, self.typical, strict=True):
            low = np.zeros_like(mine)
            for j in range(1, 5):
                same = np.flatnonzero(t.tier == j - 1)
                rows = _forms(t, m, np.tile(w.when[j], (len(same), 1)), held, same)
                low[j] = _group_mean(rows, np.zeros(len(same)), picks[same], 1)[0]
            up.append(mine - low)
        self.step = up
        lean = []
        for f in self.item:
            by_tier = [_group_mean(f, np.where(t.tier == j, t.slot, -1), picks, 3) for j in
                       range(5)]  # fmt: skip
            lean.append(np.tensordot(w.mix, np.array(by_tier), 1))
        self.lean = lean

    def get(self, forms: list[np.ndarray], split=0) -> np.ndarray:
        """In points of round win chance."""
        fits = [self.fits[split], *([self.hero.fits[split]] if self.hero else [])]
        return 100 * sum(f @ fit.b for f, fit in zip(forms, fits, strict=True))

    def sd(self, forms: list[np.ndarray], split=0) -> np.ndarray:
        fits = [self.fits[split], *([self.hero.fits[split]] if self.hero else [])]
        var = sum(np.einsum("ij,ij->i", f @ x.cov, f) for f, x in zip(forms, fits, strict=True))
        return 100 * np.sqrt(var)


LABELS = ("clearly better", "leans better", "about average", "leans worse", "clearly worse")


def _verdict(mean: float, sd: float) -> str:
    z = mean / sd if sd else 0.0
    return LABELS[0 if z > 1.96 else 1 if z > 1 else 2 if z >= -1 else 3 if z >= -1.96 else 4]


def _range(mean, sd) -> dict:
    return {"worth": float(mean), "sd": float(sd)}


def _picks(t: Table, use: np.ndarray) -> np.ndarray:
    return np.bincount(t.item[use & ~t.g.gift], minlength=len(t.items)).astype(float)


def _offered(t: Table, assets: Assets) -> np.ndarray:
    """Hero x item: how often the game offers it next to a normal item of its tier, which is 1."""
    at = {assets.items[int(i)].get("class_name"): n for n, i in enumerate(t.items)}
    out = np.ones((len(t.heroes), len(t.items)))
    for h, hid in enumerate(t.heroes):
        rules = assets.heroes.get(int(hid), {}).get("item_draft_bucketing") or {}
        for name, rule in rules.items():
            if name in at and rule.get("weight") is not None:
                out[h, at[name]] = rule["weight"]
    return out


def _liked(picks: np.ndarray, tier: np.ndarray, offered: np.ndarray) -> np.ndarray:
    """How often an item is taken next to the average item of its tier, had both been offered
    equally often. Offers are random, but the game offers a few items less often than others."""
    some = offered > 0
    rate = np.divide(picks, offered, out=np.zeros(len(picks)), where=some)
    n = np.bincount(tier, weights=some, minlength=5)
    mean = np.bincount(tier, weights=rate, minlength=5) / np.maximum(n, 1)
    return rate / np.maximum(mean, 1e-9)[tier]


def _tiers(t: Table, v: Values, w: Weights, picks, strong, offered) -> list:
    """The ranking of every tier, best first."""
    worth, sd = v.get(v.item), v.sd(v.item)
    better, better_sd = v.get(v.enhanced), v.sd(v.enhanced)
    early, early_sd = v.get(v.early), v.sd(v.early)
    everyone = 100 * v.item[0] @ v.fits[0].b
    liked, strong_liked = (_liked(p, t.tier, offered) for p in (picks, strong))
    known = np.bincount(t.tier, weights=picks, minlength=5) > 0
    tiers = []
    for j in range(5):
        here = np.flatnonzero((t.tier == j) & (picks > 0))
        rows = []
        for i in here[np.argsort(-worth[here], kind="stable")]:
            row = {
                "item": int(t.items[i]),
                **_range(worth[i], sd[i]),
                "enhanced": float(better[i]),
                "enhanced_sd": float(better_sd[i]),
                "picks": int(picks[i]),
                "liked": float(liked[i]),
                "verdict": _verdict(worth[i], sd[i]),
            }
            if strong[t.tier == j].sum() >= MIN_PICKS * (t.tier == j).sum():
                row["strong"] = float(strong_liked[i])
            if v.hero:  # the same without what is special about the hero, from the same zero
                row["all"] = float(everyone[i])
            # Rounds 1 and 2 against 3 to 5: only a clear and large difference is worth a word.
            # Tier 1 is only offered at the start, so there it would be no help.
            if j and w.when[j, :2].sum() > 0.05 and abs(early[i]) > max(1.0, 1.96 * early_sd[i]):
                row["early"] = float(early[i])
            rows.append(row)
        tiers.append(
            {
                "tier": j + 1,
                "items": rows,
                "enhanced": _range(v.get(v.tier_enhanced)[j], v.sd(v.tier_enhanced)[j]),
                "up": _range(v.get(v.step)[j], v.sd(v.step)[j])
                if j and known[j] and known[j - 1]
                else None,
            }
        )
    return tiers


def _lean(v: Values) -> dict:
    """What the items of each type do for this hero, next to the average pick of the same tier."""
    worth, sd = v.get(v.lean), v.sd(v.lean)

    def over(a: int, b: int) -> dict:
        gap = [f[[a]] - f[[b]] for f in v.lean]
        return _range(v.get(gap)[0], v.sd(gap)[0])

    gun, vitality, spirit = range(3)
    mean, err = over(gun, spirit).values()
    z = mean / err if err else 0.0
    side = "gun" if z > 0 else "spirit"
    word = "either" if abs(z) <= 1 else f"{'clearly' if abs(z) > 1.96 else 'leans'} {side}"
    return {
        "types": {s: _range(worth[j], sd[j]) for j, s in enumerate(SLOTS)},
        "gun_over_spirit": _range(mean, err),
        "vitality_over_gun": over(vitality, gun),
        "vitality_over_spirit": over(vitality, spirit),
        "verdict": word,
    }


def _points(t: Table, h: int, f: HeroFit) -> dict | None:
    """How to spend the ability points: the way most players go, unless another one that many go
    clearly beats it."""
    who = np.flatnonzero(t.hero == h)
    who = who[t.g.rounds[who // (2 * SIDE)] >= ROUNDS - 1]
    code = (t.levels[who].astype(int) @ BASE)[:, : ROUNDS - 1]
    ways, n = np.unique(code, axis=0, return_counts=True)
    at = np.cumsum([0] + [len(s) for s in f.states])
    form = np.zeros((len(ways), f.c.n))
    known = n >= max(MIN_PICKS, MIN_STATE * len(code))
    for k, (states, shares) in enumerate(zip(f.states, f.shares, strict=True)):
        for j, state in enumerate(states):
            form[ways[:, k] == state, f.c.at["points"] + at[k] + j] = 1 / (ROUNDS - 1)
        known &= np.isin(ways[:, k], states[shares >= COMMON])
    if not known.any():
        return None
    form, ways, n = form[known], ways[known], n[known]
    worth, usual = 100 * form @ f.fits[0].b, int(np.argmax(n))
    gap = form - form[usual]
    sd = 100 * np.sqrt(np.einsum("ij,ij->i", gap @ f.fits[0].cov, gap).clip(0))
    better = worth - worth[usual] > 1.96 * sd
    better[usual] = False
    best = int(np.argmax(np.where(better, worth, -np.inf))) if better.any() else usual

    def row(r) -> dict:
        return {"levels": (ways[r][:, None] // BASE % 4).tolist(), "share": float(n[r] / len(code))}

    out = {"best": row(best), "games": len(code)}
    if best != usual:
        out |= {"usual": row(usual), "gain": _range(worth[best] - worth[usual], sd[best])}
    return out


def _imbues(t: Table, h: int, spells: tuple[int, ...]) -> dict:
    """Which ability players put an item on, for the items that ask."""
    mine = (t.hero[t.g.player] == h) & np.isin(t.g.imbue, spells) & ~t.g.gift
    out = {}
    for i in np.unique(t.item[mine]):
        a, n = np.unique(t.g.imbue[mine & (t.item == i)], return_counts=True)
        if n.sum() >= MIN_PICKS:
            best = int(np.argmax(n))
            out[str(t.items[i])] = {
                "ability": int(a[best]), "share": float(n[best] / n.sum()), "n": int(n.sum())
            }  # fmt: skip
    return out


# ---- does it hold up? -----------------------------------------------------------------------

LATER, HALF = 1, 2  # splits that learn from the first 80% of the matches, and from one half


class Trial:
    """What lists made from some of the matches say about players in the others."""

    def __init__(self, t: Table):
        shape = len(t.g.account), ROUNDS
        self.rated = {s: np.zeros(shape, np.float32) for s in (LATER, HALF)}
        self.plain = {s: np.zeros(shape, np.float32) for s in (LATER, HALF)}  # all-hero part
        self.raw = np.zeros(shape, np.float32)  # rated by nothing but win rate
        self.new = np.zeros(shape, np.float32)  # only what the player took in that draft
        self.labels = np.zeros((*shape, len(LABELS)), np.int8)
        self.known = np.zeros(shape[0], bool)  # players of heroes that have a list
        self.halves: list[np.ndarray] = []  # by tier: how alike two lists are

    def add(self, t: Table, v: Values, who, mine, picks) -> None:
        """Rate what every player of a hero holds. who: its players, mine: their picks."""
        g, n = t.g, len(t.items)
        self.known[who] = True
        place = np.zeros(len(g.account), int)
        place[who] = np.arange(len(who))
        row = place[g.player[mine]]
        train = t.part[g.player[mine] // (2 * SIDE)] < 2
        won, held = np.zeros(n), np.zeros(n)
        here = []
        for k in range(ROUNDS):
            a = owned(t, k, mine) & (g.rounds[g.player[mine] // (2 * SIDE)] > k)
            here.append(np.flatnonzero(a))
            i = mine[a & train]
            p = g.player[i]
            mark = g.winner[p // (2 * SIDE), k] == g.team[p]
            won += np.bincount(t.item[i], weights=mark, minlength=n)
            held += np.bincount(t.item[i], minlength=n)
        rate = 100 * won / np.maximum(held, 1)
        rate -= (
            np.bincount(t.tier, weights=rate * held, minlength=5)
            / np.maximum(np.bincount(t.tier, weights=held, minlength=5), 1)
        )[t.tier]
        rate[held == 0] = 0
        names = [_verdict(*x) for x in zip(v.get(v.item, LATER), v.sd(v.item, LATER), strict=True)]
        label = np.array([LABELS.index(x) for x in names])
        lists = [(self.rated[s], v.get(v.item, s)) for s in self.rated]
        lists += [(self.plain[s], 100 * v.item[0] @ v.fits[s].b) for s in self.plain]
        lists.append((self.raw, rate))
        for k, a in enumerate(here):
            i = t.item[mine[a]]
            for out, worth in lists:
                out[who, k] = np.bincount(row[a], weights=worth[i], minlength=len(who))
            np.add.at(self.labels, (who[row[a]], k, label[i]), 1)
            just = mine[a][g.round[mine[a]] == k]
            worth = v.get(v.item, HALF)[t.item[just]]
            self.new[who, k] = np.bincount(place[g.player[just]], weights=worth, minlength=len(who))
        a, b = (v.get(v.item, s) for s in (2, 3))
        known = [(t.tier == j) & (picks >= MIN_PICKS) for j in range(5)]
        self.halves.append(
            [np.corrcoef(a[x], b[x])[0, 1] if x.sum() > 5 else np.nan for x in known]
        )

    def result(self, t: Table, fits: list[Fit], left: np.ndarray) -> dict:
        wide = 2 * SIDE
        part = np.repeat(t.part, wide)
        rounds = np.repeat(t.g.rounds, wide)
        halves = np.array(self.halves).reshape(-1, 5).T
        out = {"halves": [float(np.nanmedian(x)) if (~np.isnan(x)).any() else None for x in halves]}

        def now(x, k, split):
            """What it says about round k: less what was taken off for earlier rounds."""
            return x[:, k] - fits[split].past[k] * x[:, :k].sum(1)

        def rows(split, players, k):
            """How a round went beyond all but the player's own choices, in points."""
            use = np.flatnonzero(self.known & players & (rounds > k))
            rest = 100 * left[use // wide, k, split] * t.side[use]
            return use, rest + now(self.plain[split][use], k, split)

        # Later matches: the players with the best-rated fifth of items against the worst.
        lists = {"ours": self.rated[LATER], "all_heroes": self.plain[LATER], "win_rate": self.raw}
        fifth = {k: np.zeros((2, 5, 3)) for k in lists}
        gram, xy = np.zeros((5, 5)), np.zeros(5)
        for k in range(ROUNDS):
            use, y = rows(LATER, part >= 2, k)
            hero = t.hero[use]
            y = y - (np.bincount(hero, weights=y) / np.maximum(np.bincount(hero), 1))[hero]
            for name, rated in lists.items():
                x = now(rated[use], k, LATER)
                order = np.lexsort((x, hero))
                size = np.bincount(hero)
                rank = np.empty(len(use), int)
                rank[order] = np.arange(len(use)) - (np.cumsum(size) - size)[hero[order]]
                f = rank * 5 // size[hero]
                for j, some in enumerate((slice(None), t.top[use])):
                    for z, w in enumerate((None, y[some], x[some])):
                        fifth[name][j, :, z] += np.bincount(f[some], weights=w, minlength=5)
            x = now(self.labels[use].astype(float), k, LATER)
            size = np.maximum(np.bincount(hero), 1)
            for j in range(len(LABELS)):
                x[:, j] -= (np.bincount(hero, weights=x[:, j]) / size)[hero]
            gram += x.T @ x
            xy += x.T @ y
        for name, table_ in fifth.items():
            for who, f in zip(("", "_strong"), table_, strict=True):
                n = np.maximum(f[:, 0], 1)
                gain, said = (f[:, z] / n for z in (1, 2))
                out[name + who] = {
                    "gain": float(gain[4] - gain[0]),
                    "sd": float(100 * np.sqrt(VAR / n[4] + VAR / n[0])),
                    "said": float(said[4] - said[0]),
                    "rounds": int(f[:, 0].sum()),
                }
        # What one item with each label did there, next to one that is about average.
        rest = [j for j in range(len(LABELS)) if j != LABELS.index("about average")]
        # Counts of all labels add up to all items, so leave the middle one out.
        inverse = np.linalg.pinv(gram[np.ix_(rest, rest)])
        b, sd = inverse @ xy[rest], 100 * np.sqrt(VAR * np.diag(inverse))
        out["labels"] = {LABELS[j]: _range(b[z], sd[z]) for z, j in enumerate(rest)}

        # Item or player? The same players, in games with better and with worse items.
        _, account = np.unique(t.g.account, return_inverse=True)
        sums = np.zeros((3, 2))
        for k in range(ROUNDS):
            use, y = rows(HALF, (part == 1) | (part == 3), k)
            who, x = account[use], now(self.rated[HALF][use].astype(float), k, HALF)
            n = np.maximum(np.bincount(who), 1)
            for v in (x, y):
                v -= v.mean()
            mx, my = ((np.bincount(who, weights=v) / n)[who] for v in (x, y))
            sums[0] += ((x - mx) ** 2).sum(), ((x - mx) * (y - my)).sum()
            sums[1] += (mx**2).sum(), (mx * my).sum()
            if k:  # Placebo: what they take now cannot have changed the round before.
                x, hero = self.new[use, k].astype(float), t.hero[use]
                x -= (np.bincount(hero, weights=x) / np.maximum(np.bincount(hero), 1))[hero]
                before = 100 * left[use // wide, k - 1, HALF] * t.side[use]
                sums[2] += (x**2).sum(), (x * before).sum()
        names = "same_player", "between_players", "round_before"
        for name, (xx, x_y) in zip(names, sums, strict=True):
            xx = max(xx, 1e-9)
            out[name] = {"slope": float(x_y / xx), "sd": float(100 * np.sqrt(VAR / xx))}
        return out


# ---- the whole run --------------------------------------------------------------------------


def _drafts(rules: dict, t: Table) -> list[dict]:
    """What is offered before each round, from the game's own settings. They also name a rare tier
    where it never comes, so it only counts if players really took such items there."""
    out = []
    chosen = ~t.g.gift
    seen = np.zeros((ROUNDS, 5))
    np.add.at(seen, (t.g.round[chosen].clip(0), t.tier[t.item[chosen]]), 1)
    seen /= np.maximum(seen.sum(1, keepdims=True), 1)
    for r, share in zip(rules["item_draft_rounds_per_game_round"], seen, strict=False):
        sets = [[s["normal_mod_tier"], s["rare_mod_tier"]] for s in r["item_draft_rounds"]]
        rare = [b if share[b - 1] > 0.005 else None for _, b in sets]
        out.append({"tiers": [a for a, _ in sets], "rare": rare})
    return out


def run(
    games: Games, assets: Assets, strong: np.ndarray, rules: dict, run: dict, out: Path
) -> dict:
    """Work out every hero and write out/summary.json and one file per hero."""
    t = table(games, assets, strong)
    enough = np.bincount(t.hero, minlength=len(t.heroes)) >= MIN_GAMES
    some = [h for h, hid in enumerate(t.heroes) if int(hid) in assets.heroes and enough[h]]
    if not some:
        raise RuntimeError("too few Street Brawl matches yet since the mode last changed")
    c = all_columns(t)
    fits, left = fit_all(t, c)
    log.info("model of all heroes: %d matches, %d numbers", len(t.g), c.n)
    w, trial = _weights(t), Trial(t)
    owner = t.hero[t.g.player]
    everybody = _picks(t, np.ones(len(t.item), bool))
    top = t.top[t.g.player]
    offered = _offered(t, assets)
    rounds = np.repeat(t.g.rounds, 2 * SIDE)
    held = np.array([t.held[rounds > k, k].mean(0) for k in range(ROUNDS)])
    whole = Values(t, c, fits, w, everybody, held)
    built = int(time.time())
    new = out.with_name(out.name + ".new")
    shutil.rmtree(new, ignore_errors=True)
    new.mkdir(parents=True)

    def hero(h: int) -> int:
        f = fit_hero(t, h, left, fits[0].past)
        who, mine = np.flatnonzero(t.hero == h), np.flatnonzero(owner == h)
        chosen = owner == h
        picks, theirs = _picks(t, chosen), _picks(t, chosen & top)
        v = Values(t, c, fits, w, picks, f.held, f)
        trial.add(t, v, who, mine, picks)
        hid = int(t.heroes[h])
        page = {
            "id": hid,
            "games": len(who),
            "strong_games": int(t.top[who].sum()),
            "tiers": _tiers(t, v, w, picks, theirs, offered[h]),
            "lean": _lean(v),
            "points": _points(t, h, f),
            "imbues": _imbues(t, h, assets.signature[hid]),
        }
        (new / f"{hid}.json").write_text(json.dumps(page))
        return hid

    with ThreadPoolExecutor(WORKERS) as pool:
        done = list(pool.map(hero, some))
    log.info("%d heroes", len(done))
    checks = trial.result(t, fits, left)
    strongs = _picks(t, top)
    usual = np.average(offered, axis=0, weights=np.bincount(t.hero, minlength=len(t.heroes)))
    summary = {
        "built_at": built,
        "run": run | {"since": int(t.g.start.min()), "until": int(t.g.start.max())},
        "matches": len(t.g),
        "rounds": int(t.g.rounds.sum()),
        "players": len(np.unique(t.g.account)),
        "strong_players": len(np.unique(t.g.account[t.top])),
        "strong_games": int(t.top.sum()),
        "drafts": _drafts(rules, t),
        "tiers": _tiers(t, whole, w, everybody, strongs, usual),
        "lean": _lean(whole),
        "checks": checks,
    }
    (new / "summary.json").write_text(json.dumps(summary))
    shutil.rmtree(out, ignore_errors=True)
    new.replace(out)
    return summary
