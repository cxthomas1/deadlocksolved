"""5,000 simulated games per build, each played in place of a real one.

A game is a real match that our hero was in. At 10, 15, 20, 25 and 30 minutes both teams fight with
the items, abilities and souls they really had; only our hero holds what the build says for the
souls that player had spent. Whoever wins three of the five fights wins the game. Every build
meets the same opponents and the same luck.
"""

from __future__ import annotations

import json

import numpy as np
from arena import DATA, Setups, World
from fight import draw_luck

from deadlock_solved import assets, config
from deadlock_solved.economy import Step, walk


class Bench:
    def __init__(
        self,
        world: World,
        setups: Setups,
        hero_id: int,
        games=5000,
        seed=0,
        skip=0,
        times=range(5),
        draw=None,
    ):
        self.w, self.h = world, world.at[hero_id]
        found = np.flatnonzero(
            (setups.hero == self.h).any(1)
            & (setups.duration > setups.TIMES[max(times)] + (0 if max(times) == 4 else 60))
        )
        self.games = np.random.default_rng(seed).permutation(found)[skip : skip + games]
        n = len(self.games)
        if not n:
            return
        self.seat = (setups.hero[self.games] == self.h).argmax(1)
        self.rows = np.arange(n) * 12 + self.seat
        self.team = (self.seat >= 6).astype(int)
        self.moments = []
        for t in times:
            hero = setups.hero[self.games].ravel()
            items = setups.items[t, self.games].reshape(n * 12, -1)
            levels = setups.levels[t, self.games].reshape(-1, 4)
            souls = setups.souls[t, self.games].ravel()
            luck, aim = draw_luck(np.random.default_rng([seed if draw is None else draw, t]), n)
            side = world.sim.players(hero, items, levels, souls, luck)
            mine = {
                "items": items[self.rows],
                "levels": levels[self.rows],
                "souls": souls[self.rows],
            }
            mine["spent"] = items[self.rows] @ world.cost
            mine["luck"], mine["foe_hp"] = luck[self.rows], np.full(n, side.hp.mean())
            self.moments.append((side, aim, mine))

    def edge(self, bags, first=None) -> np.ndarray:
        """Health our team has left minus theirs, (games, moments). `bags`: per moment (games, items)."""
        out = []
        k = slice(first)
        for (side, aim, mine), items in zip(self.moments, bags, strict=True):
            rows = self.rows[k]
            n = len(rows)
            new = self.w.sim.players(
                np.full(n, self.h), items[k], mine["levels"][k], mine["souls"][k], mine["luck"][k],
                mine["foe_hp"][k],
            )  # fmt: skip
            side.put(rows, new)
            part = side if n == len(self.rows) else _first(side, n * 12)
            left = self.w.sim.fight(part, aim[:n])
            sign = np.where(self.team[k] == 0, 1, -1)
            out.append((left[:, 0] - left[:, 1]) * sign)
        return np.stack(out, 1)

    def real(self):
        return [m["items"] for _, _, m in self.moments]

    def bags(self, results) -> list[np.ndarray]:
        """What every player would hold if they had spent their souls on this order."""
        needed = np.array([0] + [r.total_needed for r in results])
        held = np.zeros((len(needed), len(self.w.ids)), bool)
        for i, r in enumerate(results):
            held[i + 1, np.searchsorted(self.w.ids, r.held)] = True
        # The step whose cost is closest: always waiting for the next dear item would be unfair.
        half = (needed[1:] + needed[:-1]) / 2
        # Souls come in steps of 800, so ties are common: a coin per game decides them.
        coin = np.random.default_rng(1).choice([-1.0, 1.0], len(self.games))
        return [held[np.searchsorted(half, m["spent"] + coin, "right")] for _, _, m in self.moments]


def _first(side, n):
    out = type(side)()
    for k in side.keys:
        setattr(out, k, getattr(side, k)[:n])
    return out


def won(edge) -> np.ndarray:
    return (edge > 0).sum(1) >= 3


def order_of(catalog, path):
    """A saved build as steps for the shop."""
    ids = [
        Step(
            p["item"],
            tuple(x["item"] if isinstance(x, dict) else x for x in p["sell"]),
            p.get("slots") or 12,
        )
        for p in path
    ]
    return ids, walk(catalog, ids)


def report(name, edge, base):
    w, b = won(edge), won(base)
    d = w.astype(float) - b
    se = d.std() / len(d) ** 0.5
    print(
        f"  {name:34s} wins {100 * w.mean():5.1f}% of {len(w)} games | {100 * d.mean():+5.1f} ±"
        f" {196 * se:.1f} against real players' items | health {100 * (edge - base).mean():+.2f}"
    )


def main(heroes=(88, 2, 11), games=5000):
    world = World()
    setups = Setups(sorted(DATA.glob("setups_*.npz")), world.at)
    catalog = assets.load(config.make_client()).catalog
    for h in heroes:
        bench = Bench(world, setups, h, games)
        base = bench.edge(bench.real())
        saved = json.loads((config.DATA / "builds" / f"{h}.json").read_text())
        typed = json.loads((config.DATA / "types" / f"{h}.json").read_text())
        print(f"{saved['name']}: with real items {100 * won(base).mean():.1f}%")
        for i, s in enumerate(saved["styles"]):
            mark = "Solved: " if i == saved["recommended"] else ""
            report(mark + s["name"], bench.edge(bench.bags(order_of(catalog, s["path"])[1])), base)
        for k, s in typed.items():
            if s.get("path"):
                report(f"{k} build", bench.edge(bench.bags(order_of(catalog, s["path"])[1])), base)


if __name__ == "__main__":
    main()
