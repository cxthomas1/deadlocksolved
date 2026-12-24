"""Split a hero's players into distinct ways of building the hero.

Players are described by what their first ~13k souls bought. Measuring at a
fixed spend, not a fixed time or at the end of the game, keeps income and game
length out of the style. The result of the match is never used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .hero import HeroGames

LANDMARK = 12_800
MIN_SHARE = 0.10
MIN_GAMES = 1500
SLOTS = ("Gun", "Tank", "Spirit")


@dataclass
class Style:
    name: str
    share: float
    members: np.ndarray  # bool per player
    spend: dict[str, float]  # share of early souls per category
    signature: list[int]  # items that set the style apart


def early_build(g: HeroGames) -> tuple[np.ndarray, np.ndarray]:
    """What each player bought with their first LANDMARK souls."""
    x = np.zeros((g.n, len(g.index)), bool)
    early = g.b_spent <= LANDMARK
    x[g.b_player[early], g.b_item[early]] = True
    reached = np.zeros(g.n, bool)
    reached[g.b_player[g.b_spent >= LANDMARK * 0.85]] = True
    return x, reached


def _mixture(x, k, rng, starts=3, iters=60):
    """Bernoulli mixture (latent classes) by EM; returns (weights, probs)."""
    n = len(x)
    best, best_ll = None, -np.inf
    for _ in range(starts):
        p = np.clip(x[rng.choice(n, k, replace=False)] * 0.5 + x.mean(0) * 0.5, 0.02, 0.98)
        w = np.full(k, 1 / k)
        ll = -np.inf
        for _ in range(iters):
            lp = x @ np.log(p).T + (1 - x) @ np.log(1 - p).T + np.log(w)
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
    w, p = model
    return (x @ np.log(p).T + (1 - x) @ np.log(1 - p).T + np.log(w)).argmax(1)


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
    """Do all groups really buy different things?"""
    probs = np.stack([x[label == c].mean(0) for c in range(k)])
    shares = _spend_shares(x, g)
    spend = np.stack([shares[label == c].mean(0) for c in range(k)])
    for a in range(k):
        for b in range(a):
            gap = np.abs(probs[a] - probs[b])
            weighted = (gap * g.index.cost).sum() / LANDMARK
            moved = np.abs(spend[a] - spend[b]).max()
            if not (moved >= 0.15 and weighted >= 0.6 and (gap >= 0.35).sum() >= 3):
                return False
    return True


def find_styles(g: HeroGames, seed=0, max_fit=20_000) -> list[Style]:
    rng = np.random.default_rng(seed)
    x, reached = early_build(g)
    use = np.flatnonzero(x[reached].mean(0) >= 0.03)
    xf = x[:, use].astype(np.float32)
    fit_rows = np.flatnonzero(reached)
    if len(fit_rows) > max_fit:
        fit_rows = rng.choice(fit_rows, max_fit, replace=False)
    label = np.zeros(g.n, int)
    k_best = 1
    for k in (2, 3, 4):
        half = rng.permutation(fit_rows)
        cut = len(half) // 2
        m1 = _mixture(xf[half[:cut]], k, rng)
        m2 = _mixture(xf[half[cut:]], k, rng)
        test = xf[fit_rows]
        if _agreement(_assign(test, m1), _assign(test, m2)) < 0.75:
            continue
        cand = _assign(xf, _mixture(test, k, rng))
        sizes = np.bincount(cand[reached], minlength=k)
        if sizes.min() < max(MIN_GAMES, MIN_SHARE * reached.sum()):
            continue
        if _distinct(x[reached], cand[reached], k, g):
            k_best, label = k, cand

    shares = _spend_shares(x, g)
    overall = x[reached].mean(0)
    out = []
    for c in range(k_best):
        members = label == c
        core = members & reached
        spend = shares[core].mean(0)
        prob = x[core].mean(0)
        rest = x[reached & ~members].mean(0) if k_best > 1 else overall
        lift = (prob - rest) * (g.index.tier >= 2)
        signature = [int(i) for i in np.argsort(-lift)[:4] if lift[i] > 0.15]
        out.append(
            Style(
                name="",
                share=float(core.sum() / reached.sum()),
                members=members,
                spend={n: float(s) for n, s in zip(("weapon", "vitality", "spirit"), spend)},
                signature=signature,
            )
        )
    out.sort(key=lambda s: -s.share)
    _name(out, g)
    return out


def _name(styles: list[Style], g: HeroGames) -> None:
    for s in styles:
        gun, spirit = s.spend["weapon"], s.spend["spirit"]
        if gun - spirit > 0.15:
            s.name = "Gun"
        elif spirit - gun > 0.15:
            s.name = "Spirit"
        else:
            s.name = "Hybrid"
        if s.spend["vitality"] > 0.45 and s.spend["vitality"] > max(gun, spirit) + 0.1:
            s.name = "Tank"
    names = [s.name for s in styles]
    used: set[str] = set()
    for s in styles:
        if names.count(s.name) > 1:  # same family twice: add its signature item
            for i in s.signature:
                label = f"{s.name}: {g.index.name[i]}"
                if label not in used:
                    s.name = label
                    break
        used.add(s.name)
