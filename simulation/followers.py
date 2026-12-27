"""Do real players win more the closer their items are to the swarm's build?

`main`: the swarm's build is made from one half of the players and tried on the other half. Every
real player is somewhere on the way from the Solved build to the new one, by the souls in changed
items. What the item values say about that way is compared with what happened, all else held fixed
as in `values.py`: over all players, and among the games of the same player, where good players who
simply follow the usual build cannot blur it.

`likes`: the same question for the simulated fights alone (5 minutes). Every real game is fought
twice, with the items the player really had and with the Solved build. If the Simulation knows
something, players whose items it likes win more often than their match state says.

    simulation/followers.py real 88         # or several heroes, also taken together
    simulation/followers.py few 88          # the Solved build with a few changes
    simulation/followers.py 88 likes
"""

from __future__ import annotations

import hashlib
import json
import sys

import numpy as np
from arena import DATA, World, builds_from
from builds import Bench, order_of
from swarm import FOLDER as SWARM
from swarm import Real, load, tops
from values import FOLDER as PARTS
from values import SPLIT, VALUES, both, by_player, cleaned, half_of, rows

from deadlock_solved import assets, config
from deadlock_solved.economy import walk


def slope(x, y):
    """Points of win rate per standard deviation of x, and its error."""
    x = (x - x.mean()) / x.std()
    b = (x * y).mean()
    return 100 * b, 100 * ((y - b * x) ** 2).mean() ** 0.5 / len(x) ** 0.5


TIMES = (1, 2, 3)  # 15, 20 and 25 minutes
CHUNK = 2500
DRAWS = 8  # with the luck of only one fight the answer is mostly noise


def towards(h, kind, solved, catalog, parts, world):
    """Per kind of change, all or same player: what the values say, what happened, its error."""
    real = Real(h, catalog)
    t, account, items, y, w, more = rows(parts, h, world)
    half = half_of(account)
    out = np.zeros((3, 2, 3))
    for a in (0, 1):
        new = walk(catalog, tops(SWARM / f"{h}_{kind}_{10 + a}.json")[0])
        change = real.held(new) - real.held(solved)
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
    seen = []  # what each half says about the build made from the other, and the error
    for a in (0, 1):
        new = walk(catalog, tops(SWARM / f"{h}_{kind}_{10 + a}.json")[0])
        seen.append(real.gain(new, solved, real.halves[1 - a]))
    return out, np.array(seen)


KINDS = ("everything", "new items", "items given up")


def main(kind, heroes):
    world = World(measured=False)
    catalog = assets.load(config.make_client()).catalog
    parts = [dict(np.load(f)) for f in sorted(PARTS.glob("part_*.npz"))]
    every, claims = [], {}
    for h in heroes:
        saved = json.loads((config.DATA / "builds" / f"{h}.json").read_text())
        solved = order_of(catalog, saved["styles"][saved["recommended"]]["path"])[1]
        out, seen = towards(h, kind, solved, catalog, parts, world)
        every.append(out)
        claims[h] = (saved["name"], *seen.mean(0))
        print(
            f"{saved['name']}: the half of the players that did not make it gives the new build"
            f" {seen[0, 0]:+.1f} and {seen[1, 0]:+.1f} over Solved"
        )
        if len(heroes) < 5:
            for name, row in zip(KINDS, out, strict=True):
                for who, (said, b, error) in zip(("all players", "same player"), row, strict=True):
                    print(
                        f"  {name:15s} {who}: values say {said:+.1f}, happened {b:+.1f} ± {1.96 * error:.1f}"
                    )
        else:
            said, b, error = out[0].T
            print(f"  values say {said[0]:+.1f}, happened {b[0]:+.1f} ± {1.96 * error[0]:.1f}; same player: {said[1]:+.1f}, {b[1]:+.1f} ± {1.96 * error[1]:.1f}", flush=True)  # fmt: skip
    if len(heroes) > 1:
        every = np.stack(every)
        weight = 1 / every[..., 2] ** 2
        print("all these heroes together, the surest counting most:")
        for k, name in enumerate(KINDS):
            for same, who in enumerate(("all players", "same player")):
                w = weight[:, k, same] / weight[:, k, same].sum()
                said, b = w @ every[:, k, same, :2]
                error = weight[:, k, same].sum() ** -0.5
                print(
                    f"  {name:15s} {who}: values say {said:+.2f}, happened {b:+.2f} ± {1.96 * error:.2f}"
                )
        # A build is worth more than its items say the closer it is to Solved. What that costs a
        # new build is far too noisy for one hero, so all heroes pay the same.
        gap = every[:, 0, :, 1] - every[:, 0, :, 0]
        cost = [np.average(gap[:, s], weights=weight[:, 0, s]) for s in (0, 1)]
        s = int(np.argmin(cost))
        spread = 1.96 * weight[:, 0, s].sum() ** -0.5
        print(
            f"leaving Solved costs {cost[s]:+.2f} ± {spread:.2f} more than the items say. With that:"
        )
        final = {n: (g + cost[s], np.hypot(e, spread)) for n, g, e in claims.values()}
        for name, (gain, error) in sorted(final.items(), key=lambda x: -x[1][0]):
            print(f"  {name}: {gain:+.1f} ± {error:.1f}{'  clear' if gain > error else ''}")
        print(
            f"  on average {np.mean([g for g, _ in final.values()]):+.2f},"
            f" clear for {sum(g > e for g, e in final.values())} of {len(final)}"
        )
        numbers = {h: list(map(float, final[c[0]])) for h, c in claims.items()}
        mark = hashlib.sha256(VALUES.read_bytes()).hexdigest()[:16]
        out = {"made_from": mark, "builds": builds_from()}
        out |= {"cost": [float(cost[s]), float(spread)], "heroes": numbers}
        (DATA / f"honest_{kind}{SPLIT[1]}.json").write_text(json.dumps(out))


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
    if sys.argv[-1] == "likes":
        likes(int(sys.argv[1]))
    else:
        main(sys.argv[1], [int(h) for h in sys.argv[2:]])
