"""Do real players win more when they hold what the Simulation likes?

For every real game of a hero the fight is played twice, with the items the player really had and
with the Solved build for the same souls. The difference is what the Simulation thinks of this
player's items. If it knows something, players it likes win more often than their match state
(souls, objectives, drafts, ranks: the win model of Deadlock Solved) says.
"""

from __future__ import annotations

import json
import sys

import numpy as np
from arena import DATA, Setups, World
from builds import Bench, order_of

from deadlock_solved import assets, config
from deadlock_solved.economy import Step, walk


def slope(x, y):
    """Points of win rate per standard deviation of x, and its error."""
    x = (x - x.mean()) / x.std()
    b = (x * y).mean()
    return 100 * b, 100 * ((y - b * x) ** 2).mean() ** 0.5 / len(x) ** 0.5


def overlap(items, bag, cost):
    """Share of the souls a player holds that is in items of this build."""
    return ((items & bag) @ cost) / np.maximum(items @ cost, 1)


TIMES = (1, 2, 3)  # 15, 20 and 25 minutes
CHUNK = 2500
DRAWS = 8  # with the luck of only one fight the answer is mostly noise


def main(h):
    world = World()
    setups = Setups(sorted(DATA.glob("setups_*.npz")), world.at)
    catalog = assets.load(config.make_client()).catalog
    saved = json.loads((config.DATA / "builds" / f"{h}.json").read_text())
    orders = {"Solved": order_of(catalog, saved["styles"][saved["recommended"]]["path"])[1]}
    file = DATA / "found" / f"{h}.json"
    if file.exists():
        for kind, steps in json.loads(file.read_text())["best"].items():
            orders[kind] = walk(catalog, [Step(i, tuple(s), n) for i, s, n in steps])
    rest, like, near = [], [], {k: [] for k in orders}
    for k in range(5):
        bench = Bench(world, setups, h, CHUNK, skip=k * CHUNK, times=TIMES)
        g = bench.games
        if len(g) < 200:
            break
        ours = bench.team == 0
        won = np.where(ours, setups.won0[g], ~setups.won0[g].astype(bool)).astype(float)
        p = 1 / (1 + np.exp(-setups.logit[:, g][list(TIMES)] * np.where(ours, 1, -1)))
        rest.append((won - p).mean(0))
        real = bench.real()
        for name, order in orders.items():
            bags = bench.bags(order)
            near[name].append(
                np.mean([overlap(a, b, world.cost) for a, b in zip(real, bags, strict=True)], 0)
            )
            if name == "Solved":
                each = []
                for draw in range(DRAWS):
                    lucky = Bench(world, setups, h, CHUNK, skip=k * CHUNK, times=TIMES, draw=draw)
                    each.append((lucky.edge(real) - lucky.edge(bags)).mean(1))
                like.append(np.mean(each, 0))
    rest, like = np.concatenate(rest), np.concatenate(like)
    near = {k: np.concatenate(v) for k, v in near.items()}

    def show(text, x):
        b, se = slope(x, rest)
        print(f"  {text:58s} {b:+.2f} ± {1.96 * se:.2f}")

    print(f"{saved['name']}, {len(rest)} real games. Points of win rate per usual difference:")
    show("the Simulation likes the player's items", like)
    for name, x in near.items():
        show(f"the player's items are in this build: {name}", x)
        if name != "Solved":
            show(f"they are rather in this one ({name}) than in Solved", x - near["Solved"])


if __name__ == "__main__":
    main(int(sys.argv[1]))
