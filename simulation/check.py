"""Does the Simulation know anything about real matches?

Plays the fight that real teams could have had at 10, 15, 20, 25 and 30 minutes, with the items,
abilities and souls they had, and looks at who won the real match.
"""

from __future__ import annotations

import numpy as np
from arena import DATA, Setups, World
from fight import draw_luck


def fights(world, hero, items, levels, souls, seed=0, chunk=2500):
    """hero: (n, 12), team 0 first. Returns health left (n, 2)."""
    out = []
    for i in range(0, len(hero), chunk):
        s = slice(i, i + chunk)
        n = len(hero[s])
        luck, aim = draw_luck(np.random.default_rng(seed + i), n)
        side = world.sim.players(
            hero[s].ravel(),
            items[s].reshape(n * 12, -1),
            levels[s].reshape(-1, 4),
            souls[s].ravel(),
            luck,
        )
        out.append(world.sim.fight(side, aim))
    return np.concatenate(out)


def logistic(x, y, steps=12):
    x = np.column_stack([np.ones(len(y)), x])
    b = np.zeros(x.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-x @ b))
        h = (x * (p * (1 - p))[:, None]).T @ x + 1e-6 * np.eye(len(b))
        b += np.linalg.solve(h, x.T @ (y - p))
    return b[1:], np.sqrt(np.diag(np.linalg.inv(h)))[1:]


def main(n=5000, rounds=2):
    world = World()
    s = Setups(sorted(DATA.glob("setups_*.npz")), world.at)
    rng = np.random.default_rng(1)
    for t, at in enumerate(s.TIMES):
        run = np.flatnonzero(s.duration > at + 60)
        run = rng.permutation(run)[:n]
        args = (s.hero[run], s.items[t, run], s.levels[t, run], s.souls[t, run])
        left = np.mean([fights(world, *args, seed=k * 99991) for k in range(rounds)], 0)
        edge = left[:, 0] - left[:, 1]
        # Same teams, but everybody holds average souls' worth: what composition alone says
        lead = s.souls[t, run]
        lead = (lead[:, :6].sum(1) - lead[:, 6:].sum(1)) / lead.sum(1)
        won = s.won0[run].astype(float)
        z = lambda v: (v - v.mean()) / v.std()
        b, se = logistic(np.column_stack([z(edge), z(lead)]), won)
        c, ce = logistic(np.column_stack([z(edge), s.logit[t, run]]), won)
        print(
            f"{at // 60} min, {len(run)} matches: right {((edge > 0) == won).mean():.3f},"
            f" by souls {((lead > 0) == won).mean():.3f}, by the win model"
            f" {((s.logit[t, run] > 0) == won).mean():.3f} | next to souls {b[0]:.2f} ± {se[0]:.2f}"
            f" (souls {b[1]:.2f}) | next to the win model {c[0]:.3f} ± {ce[0]:.3f} | left {left.mean():.2f}"
        )


if __name__ == "__main__":
    main()
