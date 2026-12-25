"""How much a choice helps, compared with what else was chosen in its place.

An item purchase is compared with other purchases for the same souls, by the
same hero and style, at about the same time and win probability, by players who
did not own the item yet. What remains of own soul lead and player rank inside a
cell is removed by regression first.

Who makes a choice matters as much as the choice: some builds are simply played
by better players. So every effect is split in two (Mundlak's method):

* within:  the same player's games with and without the choice
* between: players who often make the choice against players who rarely do

The within part is cleaner but noisy, the between part is precise but carries
player quality. `settle` measures how far the two disagree over all choices and
weighs them accordingly.

These are adjusted associations, not proof of cause: a player's reasons for
buying (an enemy hero, a losing lane) are only partly visible in the data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .hero import HeroGames

TIME_EDGES = np.array([0, 240, 480, 720, 960, 1200, 1500, 1800, 2100, 2700])
PRICE_EDGES = np.array([0, 801, 1601, 3201, 4801])  # souls paid after component credit
W_CELLS = 8
MIN_BUYS = 100  # below this no estimate is even attempted
CONTROLS = 6  # compare with at most this many other purchases per purchase ...
MIN_CONTROLS = 30_000  # ... or this many, whichever is more
DRAWS = 2  # times one purchase per game, time and price is drawn
LANE_END = 600  # the same item can be worth more or less after the lane


@dataclass
class Contrast:
    """One comparison, in points of win rate."""

    plain: float  # all games together
    plain_se: float
    within: float  # same player with and without
    within_se: float
    gap: float  # between minus within
    gap_var: float
    cov: float  # covariance of within and gap


def _demean(v, cell, count):
    return v - (np.bincount(cell, v, len(count)) / np.maximum(count, 1))[cell]


def contrast(y, d, account, base=None, cell=None, habit=None) -> Contrast:
    """Regress y on d, holding fixed the player's average d (and base or cells).

    `habit` groups the rows over which that average is taken (default: the
    account). It should not span many rows of one game: they share one result,
    which would hide any effect. Errors are clustered by player account.
    """
    y, d = y.astype(np.float64), d.astype(np.float64)
    habit = account if habit is None else habit
    usual = (np.bincount(habit, d) / np.maximum(np.bincount(habit), 1))[habit]
    if cell is not None:
        count = np.bincount(cell)
        y, d, usual = (_demean(v, cell, count) for v in (y, d, usual))
    if base is not None:
        coef = np.linalg.lstsq(base, np.column_stack([y, d, usual]), rcond=None)[0]
        y, d, usual = (np.column_stack([y, d, usual]) - base @ coef).T
    dd = d @ d
    if dd < 1e-9:
        return Contrast(*[np.nan] * 7)
    plain = d @ y / dd
    score = np.bincount(account, d * (y - plain * d))
    plain_se = np.sqrt(score @ score) / dd

    a = np.array([[dd, d @ usual], [d @ usual, usual @ usual]])
    if np.linalg.cond(a) > 1e8:  # nobody switches, or everybody plays one game
        return Contrast(100 * plain, 100 * plain_se, *[np.nan] * 5)
    inv = np.linalg.inv(a)
    beta = inv @ np.array([d @ y, usual @ y])
    e = y - beta[0] * d - beta[1] * usual
    s = np.stack([np.bincount(account, d * e), np.bincount(account, usual * e)])
    v = inv @ (s @ s.T) @ inv * 1e4
    return Contrast(
        100 * plain, 100 * plain_se,
        100 * beta[0], np.sqrt(v[0, 0]), 100 * beta[1], v[1, 1], v[0, 1],
    )  # fmt: skip


def selection_sd(gap, gap_var) -> float:
    """Typical size of player quality in the between part, over many choices."""
    ok = np.isfinite(gap) & np.isfinite(gap_var) & (gap_var > 0)
    if ok.sum() < 5:
        return np.inf
    lo, hi = 0.0, 400.0
    for _ in range(60):
        mid = (lo + hi) / 2
        q = (gap[ok] ** 2 / (gap_var[ok] + mid)).sum()
        lo, hi = (mid, hi) if q > ok.sum() else (lo, mid)
    return float(np.sqrt((lo + hi) / 2))


def settle(within, within_se, gap, gap_var, cov, select_sd):
    """Best mix of the within and between estimates. Works on arrays."""
    if not np.isfinite(select_sd):
        return within, within_se
    # between = within + gap, trusted less by the spread of player quality.
    wv = within_se**2
    bv = wv + gap_var + 2 * cov + select_sd**2
    c = wv + cov
    k = np.clip((wv - c) / np.maximum(wv + bv - 2 * c, 1e-12), 0, 1)  # weight of between
    est = within + k * gap
    var = (1 - k) ** 2 * wv + k**2 * bv + 2 * k * (1 - k) * c
    return est, np.sqrt(var)


@dataclass
class Effects:
    """Per-item arrays over the whole catalog; nan where not estimated."""

    plain: np.ndarray  # points of win rate
    plain_se: np.ndarray
    within: np.ndarray
    within_se: np.ndarray
    gap: np.ndarray
    gap_var: np.ndarray
    cov: np.ndarray
    buys: np.ndarray
    raw: np.ndarray  # plain win rate of buyers, for the "why not raw" display
    before: np.ndarray  # buyers' average win chance just before buying
    lead: np.ndarray  # median soul lead over the average enemy at purchase
    when: np.ndarray  # median purchase second
    # item -> (effect, error) with the enemy, the same without, buys with, buys
    facing: dict[int, tuple] = field(default_factory=dict)

    def settled(self, select_sd: float):
        return settle(self.within, self.within_se, self.gap, self.gap_var, self.cov, select_sd)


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


def _one_per_game(place, group, draws: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Rows to compare, such that a draw holds one purchase per game, time and price.

    Several purchases of one game share its result. Set against each other they only
    say "no difference", which would hide real effects from the same-player estimate.
    Each draw takes the next purchase in turn, so together they use most of the data.
    """
    key = place.astype(np.int64) * (len(PRICE_EDGES) + 1) + group
    order = np.argsort(key, kind="stable")
    key = key[order]
    first = np.flatnonzero(np.append(True, key[1:] != key[:-1]))
    size = np.diff(np.append(first, len(key)))
    pick = np.concatenate([order[first + j % size] for j in range(draws)])
    draw = np.repeat(np.arange(draws), len(first))
    # Random order inside a price group, so that any slice of it is a random sample.
    mix = rng.permutation(len(pick))
    mix = mix[np.argsort(group[pick][mix], kind="stable")]
    return pick[mix], draw[mix]


def estimate(g: HeroGames, phase=None, permute=None, seed=0, facing=None, draws=DRAWS) -> Effects:
    """Effects for one hero and style; phase 0 = lane, 1 = later, None = all.

    `permute` is a random generator that shuffles item labels inside each
    comparison cell: a placebo whose true effects are all zero.
    `facing` maps an item to a bool per player (is the enemy it answers in the
    game?); its effect is then also estimated with and without that enemy.

    Purchases to compare with are chosen only by what is known at that second:
    the item is not owned yet. Leaving out players who buy it a minute later, or
    the buyer's own next purchases, would use the future and favour popular items.
    """
    k_items = len(g.index)
    out = Effects(*(np.full(k_items, np.nan) for _ in range(12)))
    out.buys = np.zeros(k_items, int)
    rng = np.random.default_rng(seed)
    rows = np.arange(len(g.b_item))
    if phase is not None:
        rows = rows[(g.b_t >= LANE_END) == (phase == 1)]
    rows = rng.permutation(rows)
    group = np.searchsorted(PRICE_EDGES, g.b_price[rows], side="right") - 1
    order = np.argsort(group, kind="stable")
    rows, group = rows[order], group[order]
    start = np.searchsorted(group, np.arange(len(PRICE_EDGES) + 1))

    y = g.won[g.b_player[rows]].astype(np.float64)
    t = g.b_t[rows]
    window = np.searchsorted(TIME_EDGES, t, side="right") - 1
    r, w = np.zeros(len(rows)), np.zeros(len(rows))
    cell = np.zeros(len(rows), np.int64)
    for p in range(len(PRICE_EDGES)):
        s = slice(start[p], start[p + 1])
        if s.stop - s.start < 2 * MIN_BUYS:
            continue
        r[s], w[s] = _residual(g, rows[s], y[s])
        # Win-probability bands with equal numbers of purchases.
        cuts = np.quantile(w[s], np.linspace(0, 1, W_CELLS + 1)[1:-1])
        cell[s] = (p * len(TIME_EDGES) + window[s]) * W_CELLS + np.searchsorted(cuts, w[s])

    item, player = g.b_item[rows], g.b_player[rows]
    account = g.account[player]
    if permute is not None:
        by_cell = np.argsort(cell, kind="stable")
        shuffled = np.lexsort((permute.random(len(rows)), cell))
        real, item = item, np.empty_like(item)
        item[by_cell] = real[shuffled]
    out.buys = np.bincount(item, minlength=k_items)
    for k in np.flatnonzero(out.buys >= MIN_BUYS):
        buy = np.flatnonzero(item == k)
        out.raw[k] = 100 * y[buy].mean()
        out.before[k] = 100 * w[buy].mean()
        out.lead[k] = np.median(g.b_lead[rows[buy]])
        out.when[k] = np.median(t[buy])

    pick, draw = _one_per_game(player * len(TIME_EDGES) + window, group, draws, rng)
    item, player, account, window = (v[pick] for v in (item, player, account, window))
    group, cell, r, t = (v[pick] for v in (group, cell, r, t))
    start = np.searchsorted(group, np.arange(len(PRICE_EDGES) + 1))
    owned = g.owned_or_built_at
    habit = (account * len(TIME_EDGES) + window) * draws + draw
    by_item = np.argsort(item, kind="stable")
    first = np.searchsorted(item[by_item], np.arange(k_items + 1))
    for k in range(k_items):
        buy = by_item[first[k] : first[k + 1]]
        n = len(buy)
        if out.buys[k] < MIN_BUYS:
            continue
        pools = []
        for p, paid in enumerate(np.bincount(group[buy], minlength=len(PRICE_EDGES))):
            if paid:
                size = start[p + 1] - start[p]
                take = min(size, max(CONTROLS * paid, MIN_CONTROLS * paid // n))
                pools.append(np.arange(start[p], start[p] + take))
        other = np.concatenate(pools)
        other = other[item[other] != k]
        if permute is None:
            other = other[owned[player[other], k] > t[other]]
        idx = np.concatenate([buy, other])
        d = np.zeros(len(idx))
        d[:n] = 1
        c = contrast(r[idx], d, account[idx], cell=cell[idx], habit=habit[idx])
        for name, value in vars(c).items():
            getattr(out, name)[k] = value
        if facing and k in facing:
            flag = facing[k][player[idx]]
            parts = []
            for part in (flag, ~flag):
                if d[part].sum() < MIN_BUYS:
                    break
                i = idx[part]
                c = contrast(r[i], d[part], account[i], cell=cell[i], habit=habit[i])
                parts += [c.plain, c.plain_se]
            else:
                with_enemy = round(d[flag].sum() / n * out.buys[k])
                out.facing[k] = (*parts, with_enemy, int(out.buys[k]))
    return out


def shrink(est: np.ndarray, se: np.ndarray) -> dict[str, np.ndarray]:
    """Pull (group, item) estimates toward each item's value across all groups.

    Random-effects model: est ~ N(theta, se^2), theta ~ N(item mean, tau^2),
    with the item means themselves pulled toward zero (the average purchase).
    """
    ok = np.isfinite(est) & np.isfinite(se) & (se > 0)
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
    var = keep * np.where(ok, v, 0.0) + (1 - keep) ** 2 * item_var
    var = np.where(ok, var, tau2 + item_var)
    return {
        "mean": mean,
        "sd": np.sqrt(var),
        "item_mean": item_mean,
        "item_sd": np.sqrt(item_var),
        "tau": np.sqrt(tau2),
        "tau_item": np.sqrt(tau_item2),
    }


def shrink_to_mean(est, se) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Pull estimates toward their common mean by how little they really differ.

    Returns the new estimates, their errors, the common mean and its error.
    """
    v = np.asarray(se, float) ** 2
    est = np.asarray(est, float)

    def mean(tau2):
        w = 1 / (v + tau2)
        return (w * est).sum() / w.sum(), w

    lo, hi = 0.0, 400.0
    for _ in range(60):
        mid = (lo + hi) / 2
        mu, w = mean(mid)
        lo, hi = (mid, hi) if (w * (est - mu) ** 2).sum() > len(est) - 1 else (lo, mid)
    tau2 = (lo + hi) / 2
    mu, w = mean(tau2)
    keep = tau2 / (tau2 + v)
    mu_var = 1 / w.sum()
    out = keep * est + (1 - keep) * mu
    # How much they differ is itself uncertain; the errors allow for twice that.
    wide = tau2 + 2 * np.sqrt(2 / (w**2).sum())
    sd = np.sqrt(wide * v / (wide + v) + (1 - keep) ** 2 * mu_var)
    return out, sd, float(mu), float(mu_var**0.5)
