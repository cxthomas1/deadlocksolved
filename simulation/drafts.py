"""Is an item good against anybody and at any time, or only when it is usually bought?

Some items are answers to certain enemies, and players buy them then. A build that always buys them
would get less than their number says. So for every hero the matches are split in three by how much
the enemy heroes make players buy the item, and it is valued in each third (all heroes together). The
same for the five moments of a game, since the values are one number for early and late.

    simulation/drafts.py "Spirit Resilience" "Dispel Magic"
"""

from __future__ import annotations

import sys

import numpy as np
from arena import DATA, World
from values import FOLDER, LATE, TIMES, both, by_player, cleaned, rows


def enemies(parts, heroes):
    """Per part: which heroes every player was up against."""
    out = []
    for z in parts:
        n = len(z["hero"]) // 12
        match = np.repeat(np.arange(n), 12)
        on = np.zeros((2, n, len(heroes)), np.float32)
        on[z["team"], match, np.searchsorted(heroes, z["hero"])] = 1
        out.append(on[1 - z["team"], match])
    return out


def thirds(wants):
    """By how much an enemy team calls for each item: 0, 1 or 2, a third of the matches each."""
    edges = np.quantile(wants, [1 / 3, 2 / 3], axis=0)
    return (wants >= edges[0]).astype(int) + (wants >= edges[1])


class Tally:
    """An item's worth in each of some groups of games, over all heroes."""

    def __init__(self, m, groups):
        self.m, self.k = m, groups
        self.score = np.zeros((m, 2 * groups))
        self.info, self.noise = np.zeros((2, m, 2 * groups, 2 * groups))
        self.known, self.held, self.games = np.zeros((3, m, groups))

    def add(self, x, group, account, value, t, items, left, w, more, world):
        """`group`, `value`: per game and item. `left`: what all items at their known values leave open."""
        in_it = [(group == k).astype(float) for k in range(self.k)]
        c = np.stack([x * g for g in in_it] + in_it, 2)
        c, left = cleaned(t, c.reshape(len(x), -1), items, left, w, more, world)
        c = c.reshape(len(x), self.m, -1)
        for i in range(self.m):
            by = by_player(account, c[:, i] * left[:, None])
            a = c[:, i].T @ (c[:, i] * w[:, None])
            self.score[i] += by.sum(0)
            self.info[i] += a
            self.noise[i] += by.T @ by
            self.known[i] += (w * value[:, i]) @ c[:, i, : self.k] ** 2
        self.held += np.stack([(x * g).sum(0) for g in in_it], 1)
        self.games += np.stack([g.sum(0) for g in in_it], 1)

    def show(self, names):
        for i, name in enumerate(names):
            inv = np.linalg.pinv(self.info[i], rcond=1e-9)
            b = 25 * (
                (inv @ self.score[i])[: self.k] + self.known[i] / np.diag(self.info[i])[: self.k]
            )
            e = 49 * np.diag(inv @ self.noise[i] @ inv)[: self.k] ** 0.5
            text = "  ".join(f"{x:+.1f} ± {s:.1f}" for x, s in zip(b, e, strict=True))
            held = ", ".join(f"{x:.1%}" for x in self.held[i] / self.games[i])
            print(f"  {name:22s} {text}  held by {held}")


def main(wanted):
    world = World(measured=False)
    parts = [dict(np.load(f)) for f in sorted(FOLDER.glob("part_*.npz"))]
    with np.load(DATA / "values.npz") as z:
        ids, values = z["hero"], z["value"]
    names = [i["name"] for i in world.items]
    col = [names.index(n) for n in wanted]
    foes = enemies(parts, ids)
    drafts, times = Tally(len(col), 3), Tally(len(col), len(TIMES))
    for h, value in zip(ids, values, strict=True):
        t, account, items, y, w, more = rows(parts, h, world)
        f = []
        for z, foe in zip(parts, foes, strict=True):
            p = np.flatnonzero(z["hero"] == h)
            f += [foe[p[np.isfinite(z["rest"][k][p])]] for k in range(len(TIMES))]
        f = np.concatenate(f).astype(float)
        f -= f.mean(0)
        x = items[:, col].astype(float)
        wants = f @ np.linalg.solve(f.T @ f + 200 * np.eye(len(ids)), f.T @ (x - x.mean(0)))
        number = value[col] + LATE[t][:, None] * value[len(names) :][col]
        args = account, number, t, items, y - w * (both(t, items) @ value), w, more, world
        drafts.add(x, thirds(wants), *args)
        times.add(x, np.repeat(t[:, None], len(col), 1), *args)
    print("points of win rate when the enemy team calls for it least, in between, most")
    drafts.show(wanted)
    print("points of win rate at " + ", ".join(str(t // 60) for t in TIMES) + " minutes")
    times.show(wanted)


if __name__ == "__main__":
    main(sys.argv[1:])
