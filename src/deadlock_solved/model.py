"""Turn raw matches into purchase decisions with the match state at each one.

`prepare` loads all matches, fits the win-probability model and writes one
compact file per hero. Everything downstream reads those files.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import config
from .assets import Assets

log = logging.getLogger(__name__)

TB = 8192  # time base for (group, second) keys; matches are capped at 7000 s
NEVER = 32000
# Player soul snapshots: every 3 minutes to 15, then every 5.
GRID = np.array([180, 360, 540, 720, 900, *range(1200, 7000, 300)])
# Win-probability time bins (seconds).
BINS = np.array([0, 180, 360, 540, 720, 900, 1200, 1500, 1800, 2100, 2400, 2700])
OBJECTIVES = ("Tier1", "Tier2", "Barrack", "TitanShield")
FOLDS = 5
CORRUPTED = 1 << 23  # upgrade_info bit set on Broker-corrupted items
UNDO_S = 15  # bought and returned within this time: a misclick, not a choice


@dataclass
class Matches:
    match_id: np.ndarray
    start: np.ndarray
    duration: np.ndarray
    badge: np.ndarray
    team0_won: np.ndarray
    # players, 12 consecutive rows per match
    account: np.ndarray
    hero: np.ndarray
    team: np.ndarray
    rank: np.ndarray
    nw: np.ndarray  # (players, len(GRID)), 0 where the match had ended
    # shop purchases
    b_player: np.ndarray
    b_item: np.ndarray  # index into the sorted catalog ids
    b_t: np.ndarray
    b_gone: np.ndarray  # when it left the inventory, or NEVER
    b_merged: np.ndarray  # it left by becoming part of an upgrade
    b_imbue: np.ndarray
    # ability points
    a_player: np.ndarray
    a_id: np.ndarray
    a_t: np.ndarray
    # destroyed objectives
    o_match: np.ndarray
    o_team: np.ndarray  # the team that lost it
    o_kind: np.ndarray
    o_t: np.ndarray
    dropped: dict

    @property
    def won(self) -> np.ndarray:
        return np.repeat(self.team0_won, 12) == (self.team == 0)


def load_matches(files: list[Path], assets: Assets) -> Matches:
    table = pa.concat_tables([pq.read_table(f) for f in files]).combine_chunks()

    def col(name):
        return table[name].combine_chunks().to_numpy(zero_copy_only=False)

    def lists(name):
        arr = table[name].combine_chunks()
        return arr.flatten().to_numpy(zero_copy_only=False), np.diff(arr.offsets.to_numpy())

    n = len(table)
    mid = col("match_id")
    assert n % 12 == 0 and (mid.reshape(-1, 12) == mid[::12, None]).all()

    ids = np.array(sorted(assets.catalog.items))
    item_id, counts = lists("item_id")
    player = np.repeat(np.arange(n), counts)
    info, _ = lists("item_info")

    # Drop whole matches in which free event items or corrupted items appear.
    event = np.isin(item_id, list(assets.event_items))
    corrupted = (info & CORRUPTED) > 0
    bad = np.zeros(n // 12, bool)
    bad[player[event | corrupted] // 12] = True
    # The same match can appear twice if two windows were fetched around a change.
    _, first = np.unique(mid[::12], return_index=True)
    dup = np.ones(n // 12, bool)
    dup[first] = False
    keep_m = ~(bad | dup)
    new_m = np.cumsum(keep_m) - 1
    keep_p = np.repeat(keep_m, 12)
    new_p = np.cumsum(keep_p) - 1

    t = lists("item_t")[0].astype(np.int32)
    sold = lists("item_sold")[0].astype(np.int32)
    merged = lists("item_merged")[0].astype(bool)
    imbue = lists("item_imbue")[0]
    pos = np.searchsorted(ids, item_id).clip(max=len(ids) - 1)
    is_shop = ids[pos] == item_id
    undone = (sold > 0) & ~merged & (sold - t <= UNDO_S)
    b = is_shop & ~undone & keep_p[player]
    all_abilities = np.array(sorted({a for sig in assets.signature.values() for a in sig}))
    a = np.isin(item_id, all_abilities) & keep_p[player]

    snap_t, snap_n = lists("snap_t")
    snap_nw, _ = lists("snap_nw")
    sp = np.repeat(np.arange(n), snap_n)
    g = np.searchsorted(GRID, snap_t).clip(max=len(GRID) - 1)
    ok = GRID[g] == snap_t
    nw = np.zeros((n, len(GRID)), np.float32)
    nw[sp[ok], g[ok]] = snap_nw[ok]

    obj_t, on = lists("obj_time")
    obj_team, _ = lists("obj_team")
    kinds, _ = lists("obj_kind")
    om = np.repeat(np.arange(n), on) // 12
    kind = np.full(len(kinds), -1, np.int8)
    names, inverse = np.unique(kinds.astype(str), return_inverse=True)
    for i, name in enumerate(names):
        for k, prefix in enumerate(OBJECTIVES):
            if name.startswith(prefix):
                kind[inverse == i] = k
    ob = (kind >= 0) & keep_m[om]

    m12 = slice(None, None, 12)
    return Matches(
        match_id=mid[m12][keep_m],
        start=col("start_time")[m12][keep_m],
        duration=col("duration_s")[m12][keep_m].astype(np.int32),
        badge=col("badge")[m12][keep_m],
        team0_won=col("team0_won")[m12][keep_m].astype(bool),
        account=col("account_id")[keep_p],
        hero=col("hero_id")[keep_p],
        team=col("team")[keep_p],
        rank=col("rank")[keep_p],
        nw=nw[keep_p],
        b_player=new_p[player[b]],
        b_item=pos[b].astype(np.int16),
        b_t=t[b],
        b_gone=np.where(sold[b] > 0, sold[b], NEVER),
        b_merged=merged[b],
        b_imbue=imbue[b],
        a_player=new_p[player[a]],
        a_id=item_id[a],
        a_t=t[a],
        o_match=new_m[om[ob]],
        o_team=obj_team[ob],
        o_kind=kind[ob],
        o_t=obj_t[ob].astype(np.int32),
        dropped={"event_or_corrupted": int(bad.sum()), "duplicate": int((dup & ~bad).sum())},
    )


class Ledger:
    """Running totals per group that can be read at any second."""

    def __init__(self, group, t, value):
        key = group.astype(np.int64) * TB + t
        order = np.argsort(key, kind="stable")
        self.key = key[order]
        self.total = np.concatenate([[0.0], np.cumsum(value[order], dtype=np.float64)])

    def before(self, group, t):
        """Total of the group's entries strictly before second t."""
        g = group.astype(np.int64) * TB
        return (
            self.total[np.searchsorted(self.key, g + t)] - self.total[np.searchsorted(self.key, g)]
        )


def rank_scale(badge):
    """Badge -> evenly spaced number (six sub-ranks per tier)."""
    badge = np.asarray(badge, np.int32)
    return badge - 4 * (badge // 10)


class State:
    """Match state at any second, from team 0's point of view."""

    def __init__(self, m: Matches, cost: np.ndarray):
        self.m = m
        match, sign = m.b_player // 12, np.where(m.team[m.b_player] == 0, 1.0, -1.0)
        price = cost[m.b_item].astype(np.float64)
        left = m.b_gone < NEVER

        def ledger(group, value):
            return Ledger(
                np.concatenate([group, group[left]]),
                np.concatenate([m.b_t, m.b_gone[left]]),
                np.concatenate([value, -value[left]]),
            )

        # Value of held items, exact to the second.
        self.item_lead = ledger(match, price * sign)
        self.item_sum = ledger(match, price)
        self.own_items = ledger(m.b_player, price)
        self.objectives = [
            Ledger(
                m.o_match[m.o_kind == k],
                m.o_t[m.o_kind == k],
                np.where(m.o_team[m.o_kind == k] == 1, 1.0, -1.0),
            )
            for k in range(len(OBJECTIVES))
        ]
        team_nw = m.nw.reshape(-1, 12, len(GRID))
        is0 = (m.team == 0).reshape(-1, 12, 1)
        self.nw0 = (team_nw * is0).sum(1)
        self.nw1 = (team_nw * ~is0).sum(1)
        ranks = rank_scale(m.rank).astype(np.float32)
        ranks[m.rank == 0] = np.nan  # still in placement games
        filled = np.where(np.isnan(ranks), np.repeat(rank_scale(m.badge), 12), ranks)
        self.rank = filled
        r = filled.reshape(-1, 12)
        self.rank_diff = (np.where(is0[..., 0], r, -r)).sum(1) / 6

    @staticmethod
    def snapshot(t):
        """Index of the last snapshot at or before t, or -1."""
        return np.searchsorted(GRID, t, side="right") - 1

    def features(self, match, t) -> np.ndarray:
        g = self.snapshot(t)
        n0 = np.where(g >= 0, self.nw0[match, g.clip(0)], 0)
        n1 = np.where(g >= 0, self.nw1[match, g.clip(0)], 0)
        soul = (n0 - n1) / np.maximum(n0 + n1, 1) * 10
        item = self.item_lead.before(match, t) / (self.item_sum.before(match, t) + 4800) * 10
        objs = [o.before(match, t) for o in self.objectives]
        return np.stack([soul, item, *objs, self.rank_diff[match]], 1).astype(np.float32)


def fit_logistic(x, y, ridge, iters=8):
    """Ridge logistic regression by Newton's method. x must include a constant."""
    beta = np.zeros(x.shape[1])
    pen = np.full(x.shape[1], float(ridge))
    pen[0] = 1e-6
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(x @ beta)))
        w = np.maximum(p * (1 - p), 1e-6)
        grad = x.T @ (y - p) - pen * beta
        hess = (x * w[:, None]).T @ x + np.diag(pen)
        step = np.linalg.solve(hess, grad)
        beta += step
        if np.abs(step).max() < 1e-6:
            break
    return beta


class WinModel:
    """P(team 0 wins | state), one regression per time bin and fold."""

    def __init__(self, m: Matches, state: State, hero_ids: np.ndarray, seed=0):
        self.m, self.state = m, state
        rng = np.random.default_rng(seed)
        n = len(m.match_id)
        self.fold = rng.integers(0, FOLDS, n)
        h = np.searchsorted(hero_ids, m.hero)
        self.draft = np.zeros((n, len(hero_ids)), np.float32)
        sign = np.where(m.team == 0, 1, -1)
        np.add.at(self.draft, (np.arange(len(h)) // 12, h), sign)
        y = m.team0_won.astype(np.float64)
        self.scores = []
        edges = np.append(BINS, 7000)
        k = len(OBJECTIVES) + 4  # constant + features
        self.coef = np.zeros((len(BINS), FOLDS, k))
        self.draft_logit = np.zeros((n, len(BINS)), np.float32)
        for b in range(len(BINS)):
            alive = np.flatnonzero(m.duration > edges[b] + 30)
            hi = np.minimum(edges[b + 1], m.duration[alive])
            t = (edges[b] + rng.random(len(alive)) * (hi - edges[b])).astype(np.int64)
            f = np.column_stack(
                [np.ones(len(alive)), state.features(alive, t), self.draft[alive]]
            ).astype(np.float64)
            p = np.zeros(len(alive))
            for q in range(FOLDS):
                out = self.fold[alive] == q
                beta = fit_logistic(f[~out], y[alive][~out], ridge=20)
                self.coef[b, q] = beta[:k]
                mine = self.fold == q
                self.draft_logit[mine, b] = self.draft[mine] @ beta[k:]
                p[out] = 1 / (1 + np.exp(-(f[out] @ beta)))
            yy = y[alive]
            p = p.clip(1e-6, 1 - 1e-6)
            dec = np.clip((p * 10).astype(int), 0, 9)
            cal = sum(
                abs(p[dec == d].mean() - yy[dec == d].mean()) * (dec == d).mean()
                for d in np.unique(dec)
            )
            self.scores.append(
                {
                    "from_min": int(edges[b] // 60),
                    "matches": len(alive),
                    "log_loss": float(-(yy * np.log(p) + (1 - yy) * np.log(1 - p)).mean()),
                    "accuracy": float(((p > 0.5) == yy).mean()),
                    "calibration_error": float(cal),
                }
            )

    def logit(self, match, t, chunk=2_000_000) -> np.ndarray:
        """Out-of-fold log-odds that team 0 wins."""
        out = np.empty(len(match), np.float32)
        for i in range(0, len(match), chunk):
            mm, tt = match[i : i + chunk], t[i : i + chunk]
            b = np.searchsorted(BINS, tt, side="right") - 1
            c = self.coef[b, self.fold[mm]]
            out[i : i + chunk] = (
                c[:, 0] + (c[:, 1:] * self.state.features(mm, tt)).sum(1) + self.draft_logit[mm, b]
            )
        return out


def prepare(files: list[Path], assets: Assets, out: Path, fallback=()) -> dict:
    """Fit the win model and write one .npz per hero. Returns run facts.

    Matches below the Oracle floor count only for the `fallback` heroes.
    """
    m = load_matches(files, assets)
    log.info("%d matches, dropped %s", len(m.match_id), m.dropped)
    ids = np.array(sorted(assets.catalog.items))
    cost = np.array([assets.catalog[i].cost for i in ids])
    hero_ids = np.array(sorted(assets.heroes))
    known = np.isin(m.hero, hero_ids)
    assert known.all(), f"unknown heroes {np.unique(m.hero[~known])}"
    state = State(m, cost)
    model = WinModel(m, state, hero_ids)
    for s in model.scores:
        log.info("win model %s", s)

    match = m.b_player // 12
    logit = model.logit(match, m.b_t)
    logit = np.where(m.team[m.b_player] == 0, logit, -logit).astype(np.float32)
    g = State.snapshot(m.b_t)
    mine = m.nw[m.b_player, g.clip(0)]
    team_nw = np.where(m.team[m.b_player] == 0, state.nw0[match, g], state.nw1[match, g]) / 6
    own_share = np.where(g >= 0, mine / np.maximum(team_nw, 1) - 1, 0).astype(np.float32)
    own_items = state.own_items.before(m.b_player, m.b_t).astype(np.float32)
    enemy_nw = np.where(m.team[m.b_player] == 0, state.nw1[match, g], state.nw0[match, g]) / 6
    lead = np.where(g >= 0, mine - enemy_nw, 0).astype(np.float32)
    pre = model.logit(np.arange(len(m.match_id)), np.zeros(len(m.match_id), np.int64))
    won = m.won
    walkers = [
        Ledger(m.o_match[s], m.o_t[s], np.ones(s.sum()))
        for team in (0, 1)
        for s in [(m.o_kind == 1) & (m.o_team == 1 - team)]  # enemy walkers this team killed
    ]
    # Enemy heroes, for spotting reactive purchases.
    h = np.searchsorted(hero_ids, m.hero).reshape(-1, 12)
    is0 = (m.team == 0).reshape(-1, 12)
    on_team = [np.zeros((len(h), len(hero_ids)), bool) for _ in range(2)]
    for slot in range(12):
        for team in (0, 1):
            rows = np.flatnonzero(is0[:, slot] == (team == 0))
            on_team[team][rows, h[rows, slot]] = True

    use = np.repeat(m.badge >= config.MIN_BADGE, 12) | np.isin(m.hero, list(fallback))
    split = np.quantile(m.start, 0.8)  # the last fifth is held out for validation
    out.mkdir(parents=True, exist_ok=True)
    order_b = np.argsort(m.hero[m.b_player], kind="stable")
    order_a = np.argsort(m.hero[m.a_player], kind="stable")
    hb, ha = m.hero[m.b_player][order_b], m.hero[m.a_player][order_a]
    for hid in hero_ids:
        p = np.flatnonzero((m.hero == hid) & use)
        b = order_b[slice(*np.searchsorted(hb, [hid, hid + 1]))]
        a = order_a[slice(*np.searchsorted(ha, [hid, hid + 1]))]
        b, a = b[use[m.b_player[b]]], a[use[m.a_player[a]]]
        pm = p // 12
        team = m.team[p]
        bm, bt = match[b], m.b_t[b]
        open_slots = np.where(
            m.team[m.b_player[b]] == 0, walkers[0].before(bm, bt), walkers[1].before(bm, bt)
        ).clip(0, 3)
        np.savez(
            out / f"{hid}.npz",
            won=won[p],
            account=np.unique(m.account[p], return_inverse=True)[1],
            start=m.start[pm],
            duration=m.duration[pm],
            badge=m.badge[pm],
            train=m.start[pm] < split,
            pre=np.where(team == 0, pre[pm], -pre[pm]).astype(np.float32),
            skill=(state.rank[p] - rank_scale(m.badge[pm])).astype(np.float32),
            nw=m.nw[p],
            enemies=np.where((team == 0)[:, None], on_team[1][pm], on_team[0][pm]),
            b_player=np.searchsorted(p, m.b_player[b]).astype(np.int32),
            b_item=m.b_item[b],
            b_t=m.b_t[b].astype(np.int16),
            b_gone=m.b_gone[b].astype(np.int16),
            b_merged=m.b_merged[b],
            b_imbue=m.b_imbue[b],
            b_logit=logit[b],
            b_share=own_share[b],
            b_items=own_items[b],
            b_lead=lead[b],
            b_walkers=open_slots.astype(np.int8),
            a_player=np.searchsorted(p, m.a_player[a]).astype(np.int32),
            a_id=m.a_id[a],
            a_t=m.a_t[a].astype(np.int16),
        )
    return {
        "matches": len(m.match_id),
        "player_games": len(m.hero),
        "purchases": len(m.b_t),
        "dropped": m.dropped,
        "first_match": int(m.start.min()),
        "last_match": int(m.start.max()),
        "held_out_from": int(split),
        "win_model": model.scores,
    }
