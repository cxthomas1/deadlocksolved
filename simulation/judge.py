"""Does the Simulation rate items like real games do?

Gives every player of a hero one more item, for free, and sees how much better the fights go. Within
a price tier that is compared with two things measured in real games: what the item is worth in
Street Brawl, where chance decides who is offered what (the fairer judge), and the
measured effect of buying it in ranked games, from the saved builds.
"""

from __future__ import annotations

import json
import sys

import numpy as np
from arena import DATA, Setups, World
from builds import Bench

from deadlock_solved import config

MOMENTS = (1, 3)  # 15 and 25 minutes


def gains(bench: Bench) -> np.ndarray:
    """Per item: health edge gained, in points, by those who do not own it yet."""
    w = bench.w
    bench.moments = [bench.moments[i] for i in MOMENTS]
    real = bench.real()
    base = bench.edge(real)
    out = np.zeros(len(w.ids))
    for i in range(len(w.ids)):
        bags = [b.copy() for b in real]
        for b in bags:
            b[:, i] = True
        new = np.stack([~b[:, i] for b in real], 1)
        d = bench.edge(bags) - base
        out[i] = 100 * d[new].mean()
    return out


def judges(world, h: int) -> dict[str, np.ndarray]:
    """Real numbers per item of a hero, NaN where there is none."""
    out = {k: np.full(len(world.ids), np.nan) for k in ("brawl", "ranked")}
    pos = {int(i): n for n, i in enumerate(world.ids)}
    file = config.DATA / "brawl" / "lists" / f"{h}.json"
    if file.exists():
        for t in json.loads(file.read_text())["tiers"]:
            for r in t["items"]:
                if r["item"] in pos and r["picks"] >= 100:
                    out["brawl"][pos[r["item"]]] = r["worth"]
    for s in json.loads((config.DATA / "builds" / f"{h}.json").read_text())["styles"][::-1]:
        found = s["situational"] + s["path"] + [a for p in s["path"] for a in p["alternatives"]]
        for r in found:
            if r.get("effect") and r["effect"].get("mean") is not None:
                out["ranked"][pos[r["item"]]] = r["effect"]["mean"]
    return out


def within(tier, x, y) -> tuple[float, int]:
    """Correlation inside price tiers."""
    ok = np.isfinite(x) & np.isfinite(y)
    a, b = x.copy(), y.copy()
    for t in np.unique(tier):
        k = ok & (tier == t)
        if k.sum() > 2:
            a[k] = (a[k] - a[k].mean()) / a[k].std()
            b[k] = (b[k] - b[k].mean()) / b[k].std()
    return float(np.corrcoef(a[ok], b[ok])[0, 1]), int(ok.sum())


def main(heroes, games=150):
    world = World()
    setups = Setups(sorted(DATA.glob("setups_*.npz")), world.at)
    tier = np.array([i["tier"] for i in world.items])
    folder = DATA / "judged"
    folder.mkdir(exist_ok=True)
    for h in heroes:
        g = gains(Bench(world, setups, h, games))
        real = judges(world, h)
        np.savez(folder / f"{h}.npz", gain=g, tier=tier, **real)
        a, b, c = (
            within(tier, g, real["brawl"]),
            within(tier, g, real["ranked"]),
            within(tier, real["brawl"], real["ranked"]),
        )
        name = world.heroes[world.at[h]]["name"]
        print(
            f"{name:14s} with Street Brawl {a[0]:+.2f} ({a[1]}) | with ranked {b[0]:+.2f} ({b[1]}) | those two {c[0]:+.2f}"
        )


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]])
