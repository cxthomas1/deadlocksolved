"""Finds the order that the Simulation likes best, starting from the Solved build.

One item is exchanged, or two change places, as long as fights go better. Everything is tried on a
few games first and only what looks better goes on. The result is measured on 5,000 games that
the search has never seen: the best of many noisy tries always looks better than it is.

"known": only items that players of the hero use. "any": all items. "careful": the Simulation
proposes, real games have a veto (`evidence.py`).
"""

from __future__ import annotations

import json
import sys

import numpy as np
from arena import DATA, Setups, World
from builds import Bench, order_of, won
from evidence import veto
from judge import gains

from deadlock_solved import assets, config
from deadlock_solved.economy import Step, walk

LOOK, TEST = 160, 640  # games for a first look, and for the decision
SWEEPS = 6
KNOWN = (
    0.03  # "known" builds only use items that this share of the hero's players hold at some time
)


def exchange(steps, i, new):
    old = steps[i].buy
    out = list(steps)
    out[i] = Step(new, steps[i].sell, steps[i].slots)
    for k in range(i + 1, len(out)):
        if old in out[k].sell:
            sell = tuple(new if s == old else s for s in out[k].sell)
            out[k] = Step(out[k].buy, sell, out[k].slots)
    return out


def swap(steps, i, k):
    """Items change places; the slots stay with the place."""
    out = list(steps)
    a, b = out[i], out[k]
    out[i], out[k] = Step(b.buy, b.sell, a.slots), Step(a.buy, a.sell, b.slots)
    return out


def legal(catalog, steps):
    results = walk(catalog, steps)
    return None if any(r.problems for r in results) else results


def candidates(world, catalog, steps, worth, allowed, stay=()):
    """Every single change that the shop allows, the most promising items first."""
    owned = {s.buy for s in steps}
    out = []
    for i, s in enumerate(steps):
        cost = catalog[s.buy].cost
        pool = [k for k, c in enumerate(world.cost) if allowed[k] and cost / 2.1 <= c <= cost * 2.1]
        pool = [k for k in pool if int(world.ids[k]) not in owned]
        pool.sort(key=lambda k: -worth[k] / world.cost[k] ** 0.7)
        for k in pool[:9] if s.buy not in stay else ():
            out.append(
                (("item", i, int(world.ids[k]), s.buy), exchange(steps, i, int(world.ids[k])))
            )
        for d in (1, 2, 4):
            if i + d < len(steps):
                out.append((("order", i, i + d, s.buy), swap(steps, i, i + d)))
    return [(m, st, res) for m, st in out if (res := legal(catalog, st))]


def improve(world, catalog, bench, steps, worth, allowed, stay=(), log=print):
    now = bench.edge(bench.bags(walk(catalog, steps))).mean(1)
    for sweep in range(SWEEPS):
        found = []
        for move, new, res in candidates(world, catalog, steps, worth, allowed, stay):
            d = bench.edge(bench.bags(res), LOOK).mean(1) - now[:LOOK]
            if d.mean() > d.std() / LOOK**0.5:
                found.append((d.mean(), move, new))
        found.sort(key=lambda x: -x[0])
        gained = 0
        for _, move, _ in found[:12]:
            kind, i, x, was = move
            if steps[i].buy != was or (kind == "item" and x in {s.buy for s in steps}):
                continue  # an earlier change of this sweep moved things
            new = exchange(steps, i, x) if kind == "item" else swap(steps, i, x)
            res = legal(catalog, new)
            if not res:
                continue
            e = bench.edge(bench.bags(res)).mean(1)
            d = e - now
            if d.mean() > 2 * d.std() / len(d) ** 0.5:
                steps, now, gained = new, e, gained + 1
        log(
            f"  sweep {sweep + 1}: {len(found)} ideas, {gained} kept, health {100 * now.mean():+.1f}"
        )
        if not gained:
            break
    return steps


def main(h, kinds=("known", "any", "careful"), games=5000):
    world = World()
    setups = Setups(sorted(DATA.glob("setups_*.npz")), world.at)
    catalog = assets.load(config.make_client()).catalog
    saved = json.loads((config.DATA / "builds" / f"{h}.json").read_text())
    solved = saved["styles"][saved["recommended"]]
    start, results = order_of(catalog, solved["path"])
    small = Bench(world, setups, h, TEST, skip=games)
    held = np.max([b.mean(0) for b in small.real()], 0)
    worth = gains(Bench(world, setups, h, LOOK, skip=games))
    out = {"hero": h, "name": saved["name"], "solved": [s.buy for s in start], "best": {}}
    lists = json.loads((config.DATA / "brawl" / "lists" / f"{h}.json").read_text())
    may, stay = veto(saved, lists, catalog, world.ids)
    options = {
        "known": (held >= KNOWN, ()),
        "any": (held >= 0, ()),
        "careful": (np.array(may), stay),
    }
    file = DATA / "found" / f"{h}.json"
    if file.exists():
        out["best"] = json.loads(file.read_text())["best"]
    for kind in kinds:
        allowed, stay = options[kind]
        print(f"{saved['name']}, {kind} items ({allowed.sum()})", flush=True)
        steps = improve(world, catalog, small, start, worth, allowed, stay)
        out["best"][kind] = [[s.buy, list(s.sell), s.slots] for s in steps]
    big = Bench(world, setups, h, games)
    base = big.edge(big.bags(results))
    print(f"{saved['name']}: Solved wins {100 * won(base).mean():.1f}% of {len(base)} games")
    for kind, steps in out["best"].items():
        res = walk(catalog, [Step(b, tuple(s), n) for b, s, n in steps])
        e = big.edge(big.bags(res))
        d = won(e).astype(float) - won(base)
        out[kind] = {"gain": d.mean(), "se": d.std() / len(d) ** 0.5, "wins": won(e).mean()}
        print(
            f"  {kind}: {100 * won(e).mean():.1f}%, {100 * d.mean():+.1f} ± {196 * out[kind]['se']:.1f}"
        )
        a, b = ({catalog[i].name for i in r[-1].held} for r in (results, res))
        print("    out:", ", ".join(sorted(a - b)), "| in:", ", ".join(sorted(b - a)))
        print("    order:", " > ".join(catalog[r.item.id].name for r in res), flush=True)
    file.parent.mkdir(exist_ok=True)
    file.write_text(json.dumps(out))


if __name__ == "__main__":
    main(int(sys.argv[1]), *([sys.argv[2:]] if sys.argv[2:] else []))
