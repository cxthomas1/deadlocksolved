"""Do real players win more the closer their items are to the swarm's build?

`main`: the swarm's build is made from one half of the players and tried on the other half. Every
real player is somewhere on the way from the Solved build to the new one, by the souls in changed
items. What the item values say about that way is compared with what happened, all else held fixed
as in `values.py`: over all players, and among the games of the same player, where good players who
simply follow the usual build cannot blur it.

`likes`: the same question for the simulated fights alone (5 minutes). Every real game is fought
twice, with the items the player really had and with the Solved build. If the Simulation knows
something, players whose items it likes win more often than their match state says.

    simulation/followers.py 88
    simulation/followers.py 88 likes
"""

from __future__ import annotations

import sys

import numpy as np
from builds import Bench
from swarm import FOLDER as SWARM
from swarm import Real, load, tops
from values import FOLDER as VALUES
from values import both, by_player, cleaned, rows

from deadlock_solved.economy import walk


def slope(x, y):
    """Points of win rate per standard deviation of x, and its error."""
    x = (x - x.mean()) / x.std()
    b = (x * y).mean()
    return 100 * b, 100 * ((y - b * x) ** 2).mean() ** 0.5 / len(x) ** 0.5


TIMES = (1, 2, 3)  # 15, 20 and 25 minutes
CHUNK = 2500
DRAWS = 8  # with the luck of only one fight the answer is mostly noise


def held_at(real, order):
    """How likely a usual player of the hero holds each item of an order, at each moment."""
    needed = np.array([0] + [r.total_needed for r in order], float)
    held = np.zeros((len(needed), len(real.ids)))
    for i, r in enumerate(order):
        held[i + 1, np.searchsorted(real.ids, r.held)] = 1
    half = (needed[1:] + needed[:-1]) / 2
    at = [np.searchsorted(half, s, "right") for s in real.spent]
    return np.stack([np.bincount(a, minlength=len(needed)) / len(a) @ held for a in at])


def main(h):
    world, _, catalog, saved, _, solved, _ = load(h)
    real = Real(h, catalog)
    parts = [dict(np.load(f)) for f in sorted(VALUES.glob("part_*.npz"))]
    t, account, items, y, w, more = rows(parts, h, world)
    half = (account * 2654435761 >> 7) % 2
    out = np.zeros((3, 2, 3))
    for a in (0, 1):
        new = walk(catalog, tops(SWARM / f"{h}_real_{10 + a}.json")[0])
        change = held_at(real, new) - held_at(real, solved)
        q = half == 1 - a
        s = both(t[q], items[q]) @ real.halves[a, :-1]
        for k, d in enumerate((change, change.clip(0), change.clip(None, 0))):
            z = (items[q] * d[t[q]]).sum(1)
            c, left = cleaned(t[q], np.stack([z, s], 1), items[q], y[q], w[q], more[q], world)
            way = 100 * ((d**2).sum(1) * real.curve).mean()  # from Solved to the new build
            v = w[q]
            _, game = np.unique(account[q] * 5 + t[q], return_inverse=True)
            each = np.bincount(game, v)
            for same in (0, 1):
                z, said = c.T
                if same:
                    z, said = (x - (np.bincount(game, v * x) / each)[game] for x in (z, said))
                    left = left - v * (np.bincount(game, left) / each)[game]
                size = (v * z * z).sum()
                by = by_player(account[q], z * left)
                row = (v * z * said).sum(), by.sum(), (by**2).sum() ** 0.5
                out[k, same] += np.array(row) / size * way / 2
    print(
        f"{saved['name']}, points of win rate from Solved to the swarm's build, on players not used:"
    )
    for name, row in zip(("everything", "new items", "items given up"), out, strict=True):
        for who, (said, b, error) in zip(("all players", "same player"), row, strict=True):
            print(
                f"  {name:15s} {who}: values say {said:+.1f}, happened {b:+.1f} ± {1.96 * error:.1f}"
            )


def likes(h):
    world, setups, _, saved, _, solved, _ = load(h)
    rest, like = [], []
    for k in range(5):
        bench = Bench(world, setups, h, CHUNK, skip=k * CHUNK, times=TIMES)
        g = bench.games
        if len(g) < 200:
            break
        ours = bench.team == 0
        won = np.where(ours, setups.won0[g], ~setups.won0[g].astype(bool)).astype(float)
        p = 1 / (1 + np.exp(-setups.logit[:, g][list(TIMES)] * np.where(ours, 1, -1)))
        rest.append((won - p).mean(0))
        real, bags, each = bench.real(), bench.bags(solved), []
        for draw in range(DRAWS):
            lucky = Bench(world, setups, h, CHUNK, skip=k * CHUNK, times=TIMES, draw=draw)
            each.append((lucky.edge(real) - lucky.edge(bags)).mean(1))
        like.append(np.mean(each, 0))
    b, se = slope(np.concatenate(like), np.concatenate(rest))
    print(
        f"{saved['name']}: players whose items the Simulation likes a usual step more win"
        f" {b:+.2f} ± {1.96 * se:.2f} points more"
    )


if __name__ == "__main__":
    (likes if "likes" in sys.argv else main)(int(sys.argv[1]))
