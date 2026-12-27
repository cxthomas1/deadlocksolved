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

    def result(self, i):
        """Log-odds in each group for holding item `i`, and the standard error."""
        inv = np.linalg.pinv(self.info[i], rcond=1e-9)
        b = (inv @ self.score[i])[: self.k] + self.known[i] / np.diag(self.info[i])[: self.k]
        return b, np.diag(inv @ self.noise[i] @ inv)[: self.k] ** 0.5

    def show(self, names):
        for i, name in enumerate(names):
            b, e = self.result(i)
            text = "  ".join(f"{25 * x:+.1f} ± {49 * s:.1f}" for x, s in zip(b, e, strict=True))
            held = ", ".join(f"{x:.1%}" for x in self.held[i] / self.games[i])
            print(f"  {name:22s} {text}  held by {held}")


def games(wanted):
    """Hero by hero, everything a `Tally` needs for some items, and which heroes were the enemies."""
    world = World(measured=False)
    parts = [dict(np.load(f)) for f in sorted(FOLDER.glob("part_*.npz"))]
    with np.load(DATA / "values.npz") as z:
        ids, values = z["hero"], z["value"]
    names = [i["name"] for i in world.items]
    col = [names.index(n) for n in wanted]
    foes = enemies(parts, ids)
    for h, value in zip(ids, values, strict=True):
        t, account, items, y, w, more = rows(parts, h, world)
        f = []
        for z, foe in zip(parts, foes, strict=True):
            p = np.flatnonzero(z["hero"] == h)
            f += [foe[p[np.isfinite(z["rest"][k][p])]] for k in range(len(TIMES))]
        x = items[:, col].astype(float)
        number = value[col] + LATE[t][:, None] * value[len(names) :][col]
        left = y - w * (both(t, items) @ value)
        yield ids, x, np.concatenate(f), (account, number, t, items, left, w, more, world)


def tally(wanted):
    """The wanted items over all heroes: at any time, by the enemy team's draft, and by minute."""
    whole, drafts, times = (Tally(len(wanted), k) for k in (1, 3, len(TIMES)))
    for ids, x, f, args in games(wanted):
        t, f = args[2], f.astype(float)
        f -= f.mean(0)
        wants = f @ np.linalg.solve(f.T @ f + 200 * np.eye(len(ids)), f.T @ (x - x.mean(0)))
        whole.add(x, np.zeros(x.shape, int), *args)
        drafts.add(x, thirds(wants), *args)
        times.add(x, np.repeat(t[:, None], len(wanted), 1), *args)
    return whole, drafts, times


def versus(name, teams):
    """One item against teams without and with any of some enemy heroes, for each list of heroes."""
    out = Tally(len(teams), 2)
    for ids, x, f, args in games([name] * len(teams)):
        there = [f[:, np.searchsorted(ids, team)].max(1) for team in teams]
        out.add(x, np.stack(there, 1).astype(int), *args)
    return out


def main(wanted):
    _, drafts, times = tally(wanted)
    print("points of win rate when the enemy team calls for it least, in between, most")
    drafts.show(wanted)
    print("points of win rate at " + ", ".join(str(t // 60) for t in TIMES) + " minutes")
    times.show(wanted)


if __name__ == "__main__":
    main(sys.argv[1:])
