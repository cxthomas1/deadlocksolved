"""The one file that the page may show: `data/simulation/worth_trying.json`, for "Worth trying".

The owner asked for it on 27 December 2026. Everything in it comes from real ranked games, nothing
from the simulated fights:

- the items that the careful builds (`swarm.py agreed`) bring in at most heroes, measured over all
  heroes at once: at any time, by minute, and by how much the enemy team calls for them;
- the heroes whose careful builds beat the Solved one beyond the error in both splits of the players,
  with the careful build that all players and at least two of the four tested builds agree on.

The file names the builds and the order it was made for. If those change, the page leaves it out.

    simulation/ideas.py         # after `few` and `followers.py few` in both splits, then `agreed`
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter

import numpy as np
from arena import DATA, World, builds_from
from builds import order_of
from drafts import tally, versus
from swarm import quarters, read
from values import FOLDER as PARTS
from values import VALUES, half_of, rows

from deadlock_solved import assets, config
from deadlock_solved.economy import Step, walk

SPLITS = "", "_2"
ITEMS = 5  # at most so many, and only what comes in at a fifth of the heroes


def replaced(lines, old, new, ids):
    """What each newcomer stands in for: {new item: old item}.

    A later change may bring back what an earlier one took out. Then the first newcomer stands in
    for what the second change takes out.
    """
    instead = {}
    for i, out, _ in (read(x, ids) for x in lines):
        if out is None:
            continue
        gone = instead.pop(out, out)
        back = next((k for k, v in instead.items() if v == i), None)
        instead[i if back is None else back] = gone
    if set(instead) != set(new) - set(old) or not set(instead.values()) <= set(old) - set(new):
        raise ValueError(f"the changes do not lead from one order to the other: {lines}")
    return instead


def few(h, split, number):
    return json.loads((DATA / f"swarm{split}" / f"{h}_few_{number}.json").read_text())


def hero(h, saved, catalog, ids, tests):
    style = saved["styles"][saved["recommended"]]
    steps, before = order_of(catalog, style["path"])
    top = [Step(b, tuple(s), n) for b, s, n in few(h, "", 0)["top"][0]]
    after = walk(catalog, top)
    problems = [p for r in after for p in r.problems]
    if problems:
        raise ValueError(f"{saved['name']}: {problems}")
    old, new = ({r.item.id: r.total_needed for r in x} for x in (before, after))
    lines = [c[0] for c in few(h, "", 0)["changes"]]
    instead = replaced(lines, old, new, ids)
    four = quarters(h, [s.buy for s in steps], ids)

    def into(i):
        """The item it is only a part of, if the new order buys that outright."""
        return next((r.item.id for r in after if i in catalog.ancestors(r.item.id)), None)

    rows = [
        {"item": i, "at": new[i], "for": instead[i], "into": into(instead[i]), "sure": all(i in new_ and instead[i] in gone for new_, gone, _ in four)}
        for i in new
        if i in instead
    ]  # fmt: skip
    for i in {read(x, ids)[0] for x in lines if " for " not in x} & set(old) & set(new):
        way = "earlier" if new[i] < old[i] else "later"
        sure = all((i, way) in moves for *_, moves in four)
        rows.append({"item": i, "at": new[i], "was": old[i], "sure": sure})
    # What else the new order goes without: a part it buys whole, or what no longer fits.
    left = [i for i in old if i not in new and i not in instead.values()]
    rows.sort(key=lambda row: row["at"])
    # When a usual player has earned that much: read between the steps of the Solved build.
    known = [(p["total"], p["time"]) for p in style["path"] if p["time"] is not None]
    souls, when = np.array(sorted(known)).T
    path = []
    for r in after:
        t = r.total_needed
        time = float(np.interp(t, souls, when)) if t <= souls[-1] else None
        row = {"item": r.item.id, "price": r.price, "total": t, "time": time}
        path.append(row | {"sell": [s.id for s in r.sold], "from": [m.id for m in r.merged]})
    return {
        "after": [[s.buy, list(s.sell)] for s in steps],
        "style": saved["recommended"],
        "tests": tests,  # [points over Solved, its 95% error] for each split of the players
        "changes": rows,
        "without": [{"item": i, "into": into(i)} for i in left],
        "path": path,
        "final": after[-1].held,
    }


def against(items, builds, usual, catalog):
    """For items that only pay off against some teams: the enemy heroes against whom they do.

    Asked are the heroes that make players buy the item most, by what the builds on the page say,
    each hero once. Kept is who makes it worth something for sure, and clearly more than others do.
    """
    asked = []
    for i in items:
        pull = Counter()
        for b in builds.values():
            seen = {f["hero"]: f["lift"] - 1 for s in b["styles"] for r in s.get("counters", []) if r["item"] == i for f in r["heroes"]}  # fmt: skip
            pull.update(seen)
        asked += [(i, h) for h, _ in pull.most_common(4)]
    out = {i: [] for i in items}
    if asked:
        worth = versus([(catalog[i].name, int(h)) for i, h in asked])
        for k, (i, h) in enumerate(asked):
            (without, with_), (other, sd) = worth.result(k)
            name = builds[str(h)]["name"] if str(h) in builds else h
            print(f"{catalog[i].name} against {name}: {usual * with_:+.1f} ± {1.96 * usual * sd:.1f}, else {usual * without:+.1f}")  # fmt: skip
            if with_ > 1.96 * sd and with_ - without > 1.645 * np.hypot(other, sd):
                out[i].append(h)
    return out


def persons(parts, hero):
    """A number for every game of every player, in the order of `rows`."""
    out, seen = [], 0
    for z in parts:
        p = np.flatnonzero(z["hero"] == hero)
        out += [seen + np.flatnonzero(np.isfinite(rest[p])) for rest in z["rest"]]
        seen += len(p)
    return np.concatenate(out)


def bags(order, spent, ids):
    """What an order holds at the souls that each player has in items."""
    held = np.zeros((len(order) + 1, len(ids)))
    for k, x in enumerate(order):
        held[k + 1, np.searchsorted(ids, x.held)] = 1
    return held[np.searchsorted([x.total_needed for x in order], spent, "right")]


def near(builds, catalog, world):
    """Do real players close to a changed build win more than those close to the Solved one?

    A direct look at whole builds, next to the sums of item numbers. Fair, as each build is made
    from one half of the players and looked at in the other half. Both groups hold at least 60% of
    a build, counted by price, and clearly more of it than of the other one. Counted is how much
    more often they won than the state of their match said. Every gap has an error by player; the
    heroes are then taken together, the surest counting most.
    """
    parts = [dict(np.load(f)) for f in sorted(PARTS.glob("part_*.npz"))]
    ids, cost = np.array(world.ids), world.cost
    out = {}
    for h, saved in builds.items():
        _, account, items, y, *_ = rows(parts, int(h), world)
        spent, half, game = items @ cost, half_of(account), persons(parts, int(h))
        _, solved = order_of(catalog, saved["styles"][saved["recommended"]]["path"])
        out[h] = []
        for a in (0, 1):
            top = [Step(b, tuple(s), n) for b, s, n in few(h, "", 10 + a)["top"][0]]
            like = []
            for order in (walk(catalog, top), solved):
                bag = bags(order, spent, ids)
                like.append((bag * items) @ cost / np.maximum(np.maximum(bag @ cost, spent), 1))
            _, person = np.unique(account, return_inverse=True)
            row, left = [], []
            for one, other in (like, like[::-1]):
                q = (half == 1 - a) & (one >= 0.6) & (one > other + 0.05)
                n = len(np.unique(game[q]))
                row += [len(np.unique(account[q])), n, 100 * float(y[q].mean()) if n else 0.0]
                left.append(np.bincount(person[q], y[q] - y[q].mean(), person.max() + 1) / max(q.sum(), 1))  # fmt: skip
            error = 100 * float(((left[0] - left[1]) ** 2).sum() ** 0.5)
            if min(row[0], row[3]) >= 20:
                out[h].append([row[2] - row[5], error, row[0], row[1], row[3], row[4]])
    return out


def all_new(h, idea, saved, catalog, world):
    """Share of the hero's players who, at 25:00, hold every new item that is due by then."""
    parts = [dict(np.load(f)) for f in sorted(PARTS.glob("part_*.npz"))]
    t, _, items, *_ = rows(parts, int(h), world)
    items = items[t == 3]
    spent = items @ world.cost
    _, solved = order_of(catalog, saved["styles"][idea["style"]]["path"])
    changed = walk(catalog, [Step(p["item"], tuple(p["sell"])) for p in idea["path"]])
    ids = np.array(world.ids)
    fresh = bags(changed, spent, ids) > bags(solved, spent, ids)
    has = (fresh * items).sum(1) == fresh.sum(1)
    return float(has[fresh.any(1)].mean())


def together(tests):
    """All tests in one: the gap and its standard error, players and games close to either build."""
    x = np.array([row for rows_ in tests for row in rows_])
    weight = 1 / x[:, 1] ** 2
    gap = [float(weight @ x[:, 0] / weight.sum()), float(weight.sum() ** -0.5)]
    return {"gap": gap, "tests": len(x), "changed": x[:, 2:4].sum(0).astype(int).tolist(), "solved": x[:, 4:6].sum(0).astype(int).tolist()}  # fmt: skip


def main():
    catalog = assets.load(config.make_client()).catalog
    ids = {i.name: i.id for i in catalog.items.values()}
    honest = [json.loads((DATA / f"honest_few{s}.json").read_text()) for s in SPLITS]
    builds = {h: json.loads((config.DATA / "builds" / f"{h}.json").read_text()) for h in honest[0]["heroes"]}  # fmt: skip
    with np.load(VALUES) as z:
        games = dict(zip(map(int, z["hero"]), map(int, z["games"]), strict=True))
        usual = 100 * float(z["curve"].mean())  # points of win rate at a usual moment
    if set(builds) != {str(h) for h in games} or set(builds) != set(honest[1]["heroes"]):
        raise SystemExit("run `swarm.py few` and `followers.py few` for all heroes, in both splits")
    for split in SPLITS:
        mark = hashlib.sha256((DATA / f"values{split}.npz").read_bytes()).hexdigest()[:16], builds_from()  # fmt: skip
        used = [few(h, split, n) for h in builds for n in ((10, 11) if split else (0, 10, 11))]
        used.append(json.loads((DATA / f"honest_few{split}.json").read_text()))
        if any((x["made_from"], x.get("builds")) != mark for x in used):
            raise SystemExit(
                "something is older than the builds or the item values: see the README"
            )

    tests = {h: [t["heroes"][h] for t in honest] for h in builds}
    both = [h for h, t in tests.items() if all(gain > error for gain, error in t)]
    if not both:
        raise SystemExit("no hero is clearly better in both splits: there is nothing to show")
    heroes = {h: hero(h, builds[h], catalog, ids, tests[h]) | {"games": games[int(h)]} for h in both}  # fmt: skip

    count = Counter()
    for h, b in builds.items():
        order = {p["item"] for p in b["styles"][b["recommended"]]["path"]}
        count.update({buy for buy, *_ in few(h, "", 0)["top"][0]} - order)
    top = [i for i, n in count.most_common(ITEMS) if n >= len(builds) / 5]
    more = {row["item"] for x in heroes.values() for row in x["changes"]} - set(top)
    world = World(measured=False)
    close = near(builds, catalog, world)
    for h, x in heroes.items():
        x["whole"] = all_new(h, x, builds[h], catalog, world)
    whole, drafts, times = tally([catalog[i].name for i in [*top, *sorted(more)]])
    items, picky = [], []
    for k, i in enumerate([*top, *sorted(more)]):
        numbers = {}
        for name, t in (("worth", whole), ("drafts", drafts), ("times", times)):
            b, sd = t.result(k)
            numbers[name] = [[usual * float(x), usual * float(s)] for x, s in zip(b, sd, strict=True)]  # fmt: skip
        # Worth nothing sure against teams that call for it least, and clearly more against others.
        (low, a), _, (high, b) = numbers["drafts"]
        if low < 1.96 * a and high - low > 1.96 * np.hypot(a, b):
            picky.append(i)
        if i in more:
            continue
        solved = sum(
            any(p["item"] == i for p in b["styles"][b["recommended"]].get("path", []))
            for b in builds.values()
        )
        share = (times.held[k] / times.games[k]).tolist()
        row = {"item": i, "heroes": count[i], "solved": solved, "share": share}
        items.append(row | {"moments": int(whole.held[k, 0])} | numbers)

    out = {
        "made_from": builds_from(),
        "tested": len(builds),
        "clear": [sum(t[k][0] > t[k][1] for t in tests.values()) for k in (0, 1)],
        "average": [float(np.mean([t[k][0] for t in tests.values()])) for k in (0, 1)],
        "cost": [t["cost"] for t in honest],
        "games": sum(games.values()),
        "items": items,
        # Items that only pay off against some enemy teams, and which heroes make the difference.
        "answers": against(picky, builds, usual, catalog),
        "near": {"all": together(close.values()), "these": together(close[h] for h in both)},
        "heroes": heroes,
    }
    (DATA / "worth_trying.json").write_text(json.dumps(out))
    print("items:", ", ".join(f"{catalog[i].name} ({count[i]} heroes)" for i in top))
    for h in both:
        print(f"{builds[h]['name']}: {tests[h][0][0]:+.1f} and {tests[h][1][0]:+.1f}")


if __name__ == "__main__":
    main()
