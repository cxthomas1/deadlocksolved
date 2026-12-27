"""Is the Simulation's build still the better one if the guesses are wrong?

Plays the Simulation's best build against the Solved one again and again, each time with another
guess changed, and then with every item and ability made randomly stronger or weaker.
"""

from __future__ import annotations

import json
import sys

import numpy as np
from arena import DATA, Setups, World
from builds import Bench, order_of
from fight import Rules

from deadlock_solved import assets, config
from deadlock_solved.economy import Step, walk

GUESSES = [
    {}, {"seconds": 12.0}, {"seconds": 30.0}, {"pace": 1.0}, {"pace": 3.0}, {"casting": 0.6},
    {"focus": 0.0}, {"focus": 3.0}, {"apart": 60.0}, {"apart": 200.0}, {"press": 0.1}, {"press": 0.7},
    {"range": 0.7}, {"move": 0.0}, {"move": 0.05}, {"late": 0.0}, {"shield": 4.0},
]  # fmt: skip
SHAKES, SIZE = 14, 0.35  # every number off by about a third
GAMES = 400


def shaken(world: World, seed: int) -> World:
    rng = np.random.default_rng(seed)
    fx = world.fx
    n = len(fx.ally)
    each = np.exp(rng.normal(0, SIZE, n))
    each[fx.n_items :] = np.repeat(each[fx.n_items :: 4], 4)  # all levels of an ability alike
    fx.own *= each[None, :, None]
    fx.ally *= each[:, None]
    fx.foe_own *= each[:, None]
    fx.foe_team *= each[:, None]
    fx.foe_sp *= each[None, :, None]
    world.sim.habits.use = world.sim.habits.use * each[[a["src"] for a in fx.acts]]
    return world


def main(h):
    catalog = assets.load(config.make_client()).catalog
    found = json.loads((DATA / "found" / f"{h}.json").read_text())
    saved = json.loads((config.DATA / "builds" / f"{h}.json").read_text())
    path = saved["styles"][saved["recommended"]]["path"]
    orders = {
        k: walk(catalog, [Step(i, tuple(s), n) for i, s, n in v]) for k, v in found["best"].items()
    }
    solved = order_of(catalog, path)[1]
    setups = None
    results = {k: [] for k in orders}
    for case in [*GUESSES, *range(SHAKES)]:
        world = World(Rules(**case)) if isinstance(case, dict) else shaken(World(), case)
        setups = setups or Setups(sorted(DATA.glob("setups_*.npz")), world.at)
        bench = Bench(world, setups, h, GAMES, seed=5, times=(1, 2, 3))
        base = bench.edge(bench.bags(solved))
        for k, order in orders.items():
            e = bench.edge(bench.bags(order))
            d = (e > 0).sum(1).astype(float) / 3 - (base > 0).sum(1) / 3
            results[k].append((case, 100 * d.mean(), 196 * d.std() / len(d) ** 0.5))
    for k, rows in results.items():
        a = [x for c, x, _ in rows if isinstance(c, dict)]
        b = [x for c, x, _ in rows if not isinstance(c, dict)]
        worst = min((r for r in rows if isinstance(r[0], dict)), key=lambda r: r[1])
        print(
            f"{found['name']} ({k}): more fights won than Solved {a[0]:+.1f} points; other guesses"
            f" {min(a):+.1f} to {max(a):+.1f}, least with {worst[0]}; numbers shaken: better in"
            f" {sum(x > 0 for x in b)} of {len(b)}, {np.percentile(b, 10):+.1f} to {np.percentile(b, 90):+.1f}"
        )


if __name__ == "__main__":
    main(int(sys.argv[1]))
