"""Split a hero's players into distinct ways of building the hero.

Players are described by what their first 16k souls bought. Measuring at a
fixed spend, not a fixed time or at the end of the game, keeps income and game
length out of the style. The result of the match is never used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .hero import HeroGames

LANDMARK = 16_000  # about 16 minutes in: core items bought, nearly every game still going
MIN_SHARE = 0.10
MIN_GAMES = 1500
MIN_STABLE = 0.8  # adjusted Rand index between two random halves


@dataclass
class Style:
    share: float
    spend: dict[str, float]  # share of early souls per category; melee overlaps the others


def early_build(g: HeroGames) -> tuple[np.ndarray, np.ndarray]:
    """What each player bought with their first LANDMARK souls."""
    x = np.zeros((g.n, len(g.index)), bool)
    early = g.b_spent <= LANDMARK
    x[g.b_player[early], g.b_item[early]] = True
    reached = np.zeros(g.n, bool)
    reached[g.b_player[g.b_spent >= LANDMARK * 0.85]] = True
    return x, reached


def _log_joint(x, w, p):
    """log P(class, row) for a Bernoulli mixture."""
    off = np.log(1 - p)
    return x @ (np.log(p) - off).T.astype(np.float32) + off.sum(1) + np.log(w)


def _mixture(x, k, rng, starts=3, iters=60):
    """Bernoulli mixture (latent classes) by EM; returns (weights, probs)."""
    n = len(x)
    best, best_ll = None, -np.inf
    for _ in range(starts):
        p = np.clip(x[rng.choice(n, k, replace=False)] * 0.5 + x.mean(0) * 0.5, 0.02, 0.98)
        w = np.full(k, 1 / k)
        ll = -np.inf
        for _ in range(iters):
            lp = _log_joint(x, w, p)
            top = lp.max(1, keepdims=True)
            new_ll = float((top[:, 0] + np.log(np.exp(lp - top).sum(1))).mean())
            r = np.exp(lp - top)
            r /= r.sum(1, keepdims=True)
            w = r.mean(0).clip(1e-4)
            p = np.clip((r.T @ x + 0.5) / (r.sum(0)[:, None] + 1), 0.005, 0.995)
            if new_ll - ll < 1e-5:
                break
            ll = new_ll
        if new_ll > best_ll:
            best, best_ll = (w, p), new_ll
    return best


def _assign(x, model):
    return _log_joint(x, *model).argmax(1)


def _agreement(a, b):
    """Adjusted Rand index."""
    table = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(table, (a, b), 1)

    def pairs(v):
        return (v * (v - 1) / 2).sum()

    total = pairs(np.array([table.sum()]))
    expected = pairs(table.sum(0)) * pairs(table.sum(1)) / total
    top = (pairs(table.sum(0)) + pairs(table.sum(1))) / 2
    return (pairs(table) - expected) / (top - expected) if top > expected else 1.0


def _spend_shares(x, g):
    cost = x * g.index.cost
    by = np.stack([cost[:, g.index.slot == s].sum(1) for s in range(3)], 1).astype(float)
    return by / np.maximum(by.sum(1, keepdims=True), 1)


def _distinct(x, label, k, g) -> bool:
    """Do all groups buy different things early on?

    Deliberately not strict: `build.py` merges groups whose full builds end up alike.
    """
    probs = np.stack([x[label == c].mean(0) for c in range(k)])
    shares = _spend_shares(x, g)
    spend = np.stack([shares[label == c].mean(0) for c in range(k)])
    for a in range(k):
        for b in range(a):
            gap = np.abs(probs[a] - probs[b])
            weighted = (gap * g.index.cost).sum() / LANDMARK
            moved = np.abs(spend[a] - spend[b]).max()
            differ = (gap >= 0.35).sum()  # items one group buys far more often
            other_role = moved >= 0.15 and weighted >= 0.55 and differ >= 3
            other_items = weighted >= 0.70 and differ >= 4
            if not (other_role or other_items):
                return False
    return True


def by_size(label: np.ndarray, reached: np.ndarray) -> np.ndarray:
    """Renumber groups so that 0 is the most played one."""
    old = np.unique(label)
    size = [(label[reached] == c).sum() for c in old]
    new = np.empty(label.max() + 1, int)
    new[old[np.argsort(size, kind="stable")[::-1]]] = np.arange(len(old))
    return new[label]


def find_styles(g: HeroGames, seed=0, max_fit=12_000) -> np.ndarray:
    """The style of each player: 0 for the most played one, then 1, 2, ..."""
    rng = np.random.default_rng(seed)
    x, reached = early_build(g)
    use = np.flatnonzero(x[reached].mean(0) >= 0.03)
    xf = x[:, use].astype(np.float32)
    fit_rows = np.flatnonzero(reached)
    if len(fit_rows) > max_fit:
        fit_rows = rng.choice(fit_rows, max_fit, replace=False)
    label = np.zeros(g.n, int)
    for k in (2, 3, 4):
        half = rng.permutation(fit_rows)
        cut = len(half) // 2
        m1 = _mixture(xf[half[:cut]], k, rng)
        m2 = _mixture(xf[half[cut:]], k, rng)
        test = xf[fit_rows]
        if _agreement(_assign(test, m1), _assign(test, m2)) < MIN_STABLE:
            continue
        cand = _assign(xf, _mixture(test, k, rng))
        sizes = np.bincount(cand[reached], minlength=k)
        if sizes.min() < max(MIN_GAMES, MIN_SHARE * reached.sum()):
            continue
        if _distinct(x[reached], cand[reached], k, g):
            label = cand
    return by_size(label, reached)


def describe(g: HeroGames, label: np.ndarray) -> list[Style]:
    """How common each style is and what its first souls go into."""
    x, reached = early_build(g)
    shares = _spend_shares(x, g)
    cost = x * g.index.cost
    melee = cost[:, g.index.melee].sum(1) / np.maximum(cost.sum(1), 1)
    out = []
    for c in range(label.max() + 1):
        core = (label == c) & reached
        spend = [float(v) for v in (*shares[core].mean(0), melee[core].mean())]
        names = ("weapon", "vitality", "spirit", "melee")
        out.append(Style(float(core.sum() / reached.sum()), dict(zip(names, spend, strict=True))))
    return out


def held_at_end(g: HeroGames, souls: float) -> dict[str, float]:
    """What the inventory of a style's players is made of once `souls` are spent."""
    rows = np.flatnonzero((g.b_spent >= souls) & (g.b_spent - g.b_price < souls))
    p, t = g.b_player[rows], g.b_t[rows][:, None]
    value = ((g.bought_at[p] <= t) & (g.gone_at[p] > t)).astype(np.float32) @ g.index.cost
    have = ((g.bought_at[p] <= t) & (g.gone_at[p] > t)) * g.index.cost
    share = {
        name: float((have[:, g.index.slot == i].sum(1) / np.maximum(value, 1)).mean())
        for i, name in enumerate(("weapon", "vitality", "spirit"))
    }
    share["melee"] = float((have[:, g.index.melee].sum(1) / np.maximum(value, 1)).mean())
    return share


def _family(held: dict[str, float]) -> str:
    """What the finished build is, whatever it starts with."""
    gun, spirit = held["weapon"], held["spirit"]
    if held["melee"] >= 0.12:
        return "Melee"
    if held["vitality"] >= 0.5 and max(gun, spirit) < 0.35:
        return "Tank"
    if max(gun, spirit) < 1.5 * min(gun, spirit):
        return "Hybrid"
    return "Gun" if gun > spirit else "Spirit"


def name_styles(
    held: list[dict], own: np.ndarray, paths: list[list[int]], index
) -> tuple[list[str], list[list[int]]]:
    """Names and signature items: what a style buys and the others do not.

    held: what the finished inventory is made of, see `held_at_end`.
    own: (styles, items) share of players who ever buy the item. Only items on the
    style's own path count, so that a name never points at something we do not show.
    """
    signature: list[list[int]] = []
    for i, path in enumerate(paths):
        others = np.delete(own, i, axis=0)
        gap = own[i] - others.max(0) if len(others) else np.zeros(own.shape[1])
        items: list[int] = []
        for least, lead in ((0.60, 0.35), (0.50, 0.25)):
            good = [k for k in path if own[i, k] >= least and gap[k] >= lead and k not in items]
            items += sorted(good, key=lambda k: -gap[k] * index.cost[k] ** 0.5)
        signature.append(items[:4])
    names = [_family(h) for h in held]
    twice = {n for n in names if names.count(n) > 1}
    used: set[str] = set()
    for i, name in enumerate(names):
        if name in twice:
            free = [index.name[k] for k in signature[i] if index.name[k] not in used]
            if free:
                used.add(free[0])
                names[i] = f"{name}: {free[0]}"
    return names, signature
