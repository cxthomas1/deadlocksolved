"""How much an item helps, compared with what else was bought in its place.

Each purchase is compared with purchases of other items at the same price, by
the same hero and style, at about the same time and win probability, by players
who did not own the item yet. What remains of own soul lead and player rank
inside a cell is removed by regression first.

This is an adjusted association, not proof of cause: a player's reasons for
buying (an enemy hero, a losing lane) are only partly visible in the data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .hero import HeroGames

TIME_EDGES = np.array([0, 240, 480, 720, 960, 1200, 1500, 1800, 2100, 2700])
W_CELLS = 8
MIN_BUYS = 100  # below this no estimate is even attempted


@dataclass
class Effects:
    """Per-item arrays over the whole catalog; nan where not estimated."""

    est: np.ndarray  # points of win rate
    se: np.ndarray
    buys: np.ndarray
    raw: np.ndarray  # plain win rate of buyers, for the "why not raw" display
    before: np.ndarray  # buyers' average win chance just before buying
    lead: np.ndarray  # median soul lead over the average enemy at purchase
    when: np.ndarray  # median purchase second


def _residual(g: HeroGames, rows, y):
    """Outcome minus win probability, then minus what own state still explains."""
    w = 1 / (1 + np.exp(-g.b_logit[rows]))
    r = y - w
    tm = g.b_t[rows] / 600.0
    share = np.clip(g.b_share[rows], -0.6, 0.8)
    x = np.column_stack(
        [
            np.ones(len(rows)),
            g.b_logit[rows],
            share,
            share * tm,
            np.clip(g.b_items[rows] / (g.b_t[rows] * 12.0 + 600), 0, 3),
            g.skill[g.b_player[rows]] / 6,
            tm,
        ]
    ).astype(np.float64)
    beta = np.linalg.lstsq(x.T @ x + np.eye(x.shape[1]) * 1e-6, x.T @ r, rcond=None)[0]
    return r - x @ beta, w


LANE_END = 600  # the same item can be worth more or less after the lane


def estimate(g: HeroGames, phase: int | None = None, permute=None) -> Effects:
    """Effects for one hero and style; phase 0 = lane, 1 = later, None = all.

    `permute` is a random generator that shuffles item labels inside each
    comparison cell: a placebo whose true effects are all zero. Errors are
    clustered by player account, which also covers repeated rows of a match.
    """
    index = g.index
    k_items = len(index)
    nan = np.full(k_items, np.nan)
    out = Effects(*(nan.copy() for _ in range(7)))
    out.buys = np.zeros(k_items, int)
    y_all = g.won[g.b_player].astype(np.float64)
    tiers = index.tier[g.b_item]
    owned = g.owned_or_built_at
    for tier in (1, 2, 3, 4):
        rows = tiers == tier
        if phase is not None:
            rows &= (g.b_t >= LANE_END) == (phase == 1)
        rows = np.flatnonzero(rows)
        if len(rows) < 2 * MIN_BUYS:
            continue
        r, w = _residual(g, rows, y_all[rows])
        t = g.b_t[rows]
        cell_t = np.searchsorted(TIME_EDGES, t, side="right") - 1
        # Win-probability bands with equal numbers of purchases.
        cuts = np.quantile(w, np.linspace(0, 1, W_CELLS + 1)[1:-1])
        cell = cell_t * W_CELLS + np.searchsorted(cuts, w)
        cells = len(TIME_EDGES) * W_CELLS
        item, player = g.b_item[rows], g.b_player[rows]
        if permute is not None:
            by_cell = np.argsort(cell, kind="stable")
            shuffled = np.lexsort((permute.random(len(rows)), cell))
            real, item = item, np.empty_like(item)
            item[by_cell] = real[shuffled]
        counts = np.bincount(item, minlength=k_items)
        for k in np.flatnonzero(counts >= MIN_BUYS):
            buy = item == k
            other = ~buy & ((owned[player, k] > t) if permute is None else True)
            nb = np.bincount(cell[buy], minlength=cells)
            no = np.bincount(cell[other], minlength=cells)
            both = (nb > 0) & (no > 0)
            weight = np.where(both, nb * no / np.maximum(nb + no, 1), 0.0)
            total = weight.sum()
            out.buys[k] = counts[k]
            out.raw[k] = 100 * y_all[rows][buy].mean()
            out.before[k] = 100 * w[buy].mean()
            out.lead[k] = np.median(g.b_lead[rows][buy])
            out.when[k] = np.median(t[buy])
            if total < MIN_BUYS / 2:
                continue
            mb = np.bincount(cell[buy], r[buy], cells) / np.maximum(nb, 1)
            mo = np.bincount(cell[other], r[other], cells) / np.maximum(no, 1)
            d = (weight * (mb - mo)).sum() / total
            infl = np.zeros(len(rows))
            cb, co = cell[buy], cell[other]
            infl[buy] = (weight / np.maximum(nb, 1))[cb] * (r[buy] - mb[cb])
            infl[other] = -(weight / np.maximum(no, 1))[co] * (r[other] - mo[co])
            per_account = np.bincount(g.account[player], infl) / total
            out.est[k] = 100 * d
            out.se[k] = 100 * np.sqrt((per_account**2).sum())
    return out


def shrink(est: np.ndarray, se: np.ndarray) -> dict[str, np.ndarray]:
    """Pull (group, item) estimates toward each item's value across all groups.

    Random-effects model: est ~ N(theta, se^2), theta ~ N(item mean, tau^2),
    with the item means themselves pulled toward zero (the tier average).
    """
    ok = np.isfinite(est) & (se > 0)
    v = np.where(ok, se, np.inf) ** 2
    e = np.where(ok, est, 0.0)

    def moments(tau2):
        w = np.where(ok, 1 / (v + tau2), 0.0)
        return w, (w * e).sum(0) / np.maximum(w.sum(0), 1e-12)

    lo, hi = 0.0, 100.0  # solve Q(tau^2) = degrees of freedom
    dof = (ok.sum(0) - 1).clip(0).sum()
    for _ in range(60):
        mid = (lo + hi) / 2
        w, mu = moments(mid)
        q = (w * (e - mu) ** 2).sum()
        lo, hi = (mid, hi) if q > dof else (lo, mid)
    tau2 = (lo + hi) / 2
    w, mu = moments(tau2)
    mu_var = 1 / np.maximum(w.sum(0), 1e-12)
    seen = ok.any(0)
    tau_item2 = max(1e-4, np.mean(mu[seen] ** 2 - mu_var[seen]))
    item_mean = mu * tau_item2 / (tau_item2 + mu_var)
    item_var = tau_item2 * mu_var / (tau_item2 + mu_var)
    item_mean, item_var = np.where(seen, item_mean, 0), np.where(seen, item_var, tau_item2)
    keep = np.where(ok, tau2 / (tau2 + v), 0.0) if tau2 > 0 else np.zeros_like(e)
    mean = keep * e + (1 - keep) * item_mean
    var = keep * v.clip(max=1e12) * ok + (1 - keep) ** 2 * item_var
    var = np.where(ok, var, tau2 + item_var)
    return {
        "mean": mean,
        "sd": np.sqrt(var),
        "item_mean": item_mean,
        "item_sd": np.sqrt(item_var),
        "tau": np.sqrt(tau2),
        "tau_item": np.sqrt(tau_item2),
    }
