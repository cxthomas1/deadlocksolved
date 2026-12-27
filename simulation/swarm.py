"""Hundreds of builds that have nothing to do with the Solved one, improved together.

`search.py` changes the Solved build bit by bit, so it cannot find a good build that looks quite
different. A swarm starts from random orders of random items. Every round all builds play the same
games; the best quarter stays and has children: the start of one build with items of another, and
small changes. Every round brings other games, so a build has to stay good to stay in. Several
swarms per hero know nothing of each other: if they end at the same build, it is no accident.

"free": all items, and only the simulated fights count. "backed": the same, but only items that real
games do not speak against. "real": no fights; what real ranked games say about every item counts
(`values.py`), at each of the five moments of a game. That takes seconds, so it can try far more.

    simulation/swarm.py run <hero> <free|backed|real> <number of the swarm>
    simulation/swarm.py few <hero>          # the Solved build with up to four changes, from halves
    simulation/swarm.py agreed <hero>       # the one to show, after `few` in both splits
    simulation/swarm.py finish <hero>       # compares the winners on 5,000 games nobody has seen
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter

import numpy as np
from arena import DATA, Setups, World, builds_from, made_from
from builds import Bench, order_of, won
from evidence import veto
from search import improve
from values import FARM, LATE, SPLIT, VALUES, holders

from deadlock_solved import assets, config
from deadlock_solved.economy import MAX_ACTIVES, Step, walk

SIZE, KEEP = 240, 60  # builds in a swarm, and how many of them stay
ROUNDS = 100
GAMES, BATCH = 32, 20  # games per round, builds per call
TEST, CHOOSE = 5000, 640  # games kept away from the swarm: for the result, and to pick the winner
FOLDER = DATA / f"swarm{SPLIT[1]}"
REAL_ROUNDS = 200


class Shop:
    """Turns a wish list into an order that the shop allows."""

    def __init__(self, catalog, solved, last, must=()):
        """must: items that the Solved build buys and that stay where they are."""
        self.catalog, self.last = catalog, last
        before = [0, *(r.total_needed for _, r in solved)]
        self.pace = [(n, s.slots) for n, (s, _) in zip(before, solved, strict=False)]
        self.must = [(n, s.buy) for n, (s, _) in zip(before, solved, strict=False) if s.buy in must]
        self.parts = {i: catalog.ancestors(i) for i in catalog.items}

    def slots(self, spent):
        """Open item slots at that point of a normal game."""
        return next((n for needed, n in reversed(self.pace) if needed <= spent), self.pace[0][1])

    def order(self, wish):
        cat, held, bought, spent, steps = self.catalog, [], set(), 0.0, []
        wish = [i for i in wish if i not in {m for _, m in self.must}]
        due = list(self.must)
        while wish or due:
            if spent >= self.last:
                break
            i = due.pop(0)[1] if due and (spent >= due[0][0] or not wish) else wish.pop(0)
            item = cat[i]
            if i in bought or any(i in self.parts[h] for h in held):
                continue
            left = [h for h in held if h not in cat.merged_by(i, held)]
            merged = sum(cat[h].cost for h in held) - sum(cat[h].cost for h in left)
            slots, sell = self.slots(spent), []
            later = set().union(*(self.parts[j] for j in wish[:5]))
            for full, pool in (
                (
                    item.active and sum(cat[h].active for h in left) >= MAX_ACTIVES,
                    [h for h in left if cat[h].active],
                ),
                (len(left) >= slots, left),
            ):
                if full and not sell:
                    pool = [h for h in pool if cat[h].cost < item.cost and h not in later]
                    sell = [min(pool, key=lambda h: cat[h].cost)] if pool else [None]
            if sell == [None]:
                continue
            steps.append(Step(i, tuple(sell), slots))
            held = [h for h in left if h not in sell] + [i]
            bought.add(i)
            spent += item.cost - merged - sum(cat[s].cost for s in sell) / 2
        return steps


class Crowd:
    """Many builds in the same games at once."""

    def __init__(self, bench: Bench):
        self.b, self.n = bench, len(bench.games)
        self.sides = []
        for side, aim, mine in bench.moments:
            rows = np.tile(np.arange(self.n * 12), BATCH)
            many = type(side)()
            for k in side.keys:
                setattr(many, k, getattr(side, k)[rows])
            at = np.tile(np.arange(self.n), BATCH)
            self.sides.append((many, aim[at], {k: v[at] for k, v in mine.items()}))
        self.rows = (np.arange(BATCH)[:, None] * self.n * 12 + bench.rows).ravel()
        self.sign = np.tile(np.where(bench.team == 0, 1, -1), BATCH)

    def play(self, orders):
        """Average health edge of each order (results of `walk`)."""
        bags = [self.b.bags(o) for o in orders]
        bags += [bags[-1]] * (BATCH - len(orders))
        sim, total = self.b.w.sim, 0
        for t, (side, aim, m) in enumerate(self.sides):
            items = np.concatenate([b[t] for b in bags])
            hero = np.full(len(items), self.b.h)
            side.put(
                self.rows,
                sim.players(hero, items, m["levels"], m["souls"], m["luck"], m["foe_hp"]),
            )
            left = sim.fight(side, aim)
            total = total + (left[:, 0] - left[:, 1]) * self.sign
        return total.reshape(BATCH, -1).mean(1)[: len(orders)] / len(self.sides)


class Real:
    """What real ranked games say about a whole order: the sum over the items it holds."""

    def __init__(self, h, catalog):
        with np.load(VALUES) as z:
            k = list(z["hero"]).index(h)
            self.ids, self.spent, self.curve = z["ids"], z["spent"][k], z["curve"][k]
            # Two numbers per item (see `values.py`). The last entry is every soul that is in items.
            self.value = np.append(z["value"][k], 1)
            self.cov = np.pad(z["cov"][k], (0, 1))
            self.halves = np.column_stack([z["halves"][:, k], np.ones(2)])
            self.soul = z["soul"]
        self.mark = hashlib.sha256(VALUES.read_bytes()).hexdigest()[:16]
        self.names = [catalog[int(i)].name for i in self.ids]
        self.cost = np.array([catalog[int(i)].cost for i in self.ids], float)

    def held(self, results) -> np.ndarray:
        """How likely a usual player of the hero holds each item of an order, at each moment.

        Only what is paid for counts, so an order that saves up for long pays for that.
        """
        needed = np.array([r.total_needed for r in results], float)
        held = np.zeros((len(needed) + 1, len(self.ids)))
        for i, r in enumerate(results):
            held[i + 1, np.searchsorted(self.ids, r.held)] = 1
        at = [np.searchsorted(needed, s, "right") for s in self.spent]
        return np.stack([np.bincount(a, minlength=len(held)) / len(a) @ held for a in at])

    def share(self, results) -> np.ndarray:
        """How long each item is held, weighed by how open the game still is."""
        now = self.held(results) * self.curve[:, None]
        out = np.concatenate([now.sum(0), LATE @ now, [self.soul @ (now @ self.cost)]])
        return 100 * out / len(self.curve)

    def gain(self, results, solved, value=None):
        """Points of win rate over the Solved build at a usual moment, and the 95% error."""
        d = self.share(results) - self.share(solved)
        return d @ (self.value if value is None else value), 1.96 * (d @ self.cov @ d) ** 0.5


class Breeder:
    def __init__(self, catalog, ids, rng):
        self.rng, self.ids = rng, np.array(ids)
        self.cost = np.array([catalog[i].cost for i in ids], float)
        self.kind = np.array([("weapon", "vitality", "spirit").index(catalog[i].slot) for i in ids])
        self.at = {i: k for k, i in enumerate(ids)}

    def stranger(self):
        """A random order: some mix of gun, vitality and spirit, cheap items mostly first."""
        r = self.rng
        weight = r.dirichlet([0.6] * 3)[self.kind] * np.exp(r.normal(0, 1, len(self.ids))) + 1e-9
        pick = r.choice(len(self.ids), min(28, len(self.ids)), False, weight / weight.sum())
        key = np.log(self.cost[pick]) * r.uniform(0.5, 1.5) + r.normal(0, 0.5, len(pick))
        return [int(i) for i in self.ids[pick[np.argsort(key)]]]

    def child(self, a, b):
        r = self.rng
        a, b = ([i for i in x if i in self.at] for x in (a, b))  # the shop adds the fixed items
        out = list(a)
        if r.random() < 0.6:  # the start of one, then what the other has on top
            cut = r.integers(1, len(a))
            out = out[:cut] + [i for i in b if i not in out[:cut]]
        elif r.random() < 0.4:  # both mixed, every item about where it was
            place = {i: k + r.normal(0, 0.5) for x in (b, a) for k, i in enumerate(x)}
            out = [i for i in sorted(place, key=place.get) if r.random() < 0.7]
        for _ in range(1 + r.integers(0, 3)):
            if len(out) < 4:
                break
            k, what = int(r.integers(len(out))), r.random()
            if what < 0.45:  # another item of about the same price
                near = np.abs(np.log(self.cost / self.cost[self.at[out[k]]])) < 0.8
                out[k] = int(r.choice(self.ids[near]))
            elif what < 0.6:
                out.insert(k, int(r.choice(self.ids)))
            elif what < 0.7:
                del out[k]
            else:  # earlier or later
                i = out.pop(k)
                out.insert(int(np.clip(k + r.normal(0, 3), 0, len(out))), i)
        out = list(dict.fromkeys(out))
        return out + [i for i in self.stranger() if i not in out][: max(0, 24 - len(out))]


def load(h):
    world = World()
    setups = Setups(sorted(DATA.glob("setups_*.npz")), world.at)
    catalog = assets.load(config.make_client()).catalog
    saved = json.loads((config.DATA / "builds" / f"{h}.json").read_text())
    steps, results = order_of(catalog, saved["styles"][saved["recommended"]]["path"])
    lists = json.loads((config.DATA / "brawl" / "lists" / f"{h}.json").read_text())
    may, _ = veto(saved, lists, catalog, world.ids)
    backed = np.array(may) | np.isin(world.ids, [s.buy for s in steps])
    allowed = {"free": np.ones(len(world.ids), bool), "backed": backed}
    allowed["real"] = allowed["free"]
    return world, setups, catalog, saved, steps, results, allowed


def solved_shop(h, catalog, steps, results, last, kind):
    farm = {i for i in catalog.items if catalog[i].name in FARM} if kind == "real" else ()
    return Shop(catalog, list(zip(steps, results, strict=True)), last, farm)


def evolve(shop, breed, catalog, rng, rounds, play, again, save):
    """`play` gives every order its points over Solved in one round; `again`: rounds differ."""
    swarm, seen, history = {}, set(), []  # order -> [sum of points, rounds played]

    def add(wish):
        order = tuple(shop.order(wish))
        if order not in seen and len(order) >= 4:
            seen.add(order)
            swarm[order] = [0.0, 0]

    def score(k):
        # One lucky round is not enough: a new build starts among the others.
        return (swarm[k][0] + prior * again) / (swarm[k][1] + again)

    best = []
    for r in range(rounds):
        while len(swarm) < SIZE:
            if not best or rng.random() < 0.05:
                add(breed.stranger())
            else:
                a, b = (best[int(len(best) * rng.random() ** 1.5)] for _ in range(2))
                add(breed.child([s.buy for s in a], [s.buy for s in b]))
        orders = list(swarm)
        new = orders if again else [o for o in orders if not swarm[o][1]]
        walked = [walk(catalog, o) for o in new]
        assert not any(s.problems for w in walked for s in w)
        for o, points in zip(new, play(r, walked), strict=True):
            swarm[o][0] += points
            swarm[o][1] += 1
        prior = float(np.median([s / n for s, n in swarm.values()]))
        best = sorted(orders, key=score, reverse=True)[:KEEP]
        swarm = {k: swarm[k] for k in best}
        history.append([round(prior, 4), round(score(best[0]), 4)])
        if r % (rounds // 10) == rounds // 10 - 1 or r == rounds - 1:
            save(r + 1, len(seen), history, best)


def run(h, kind, number, rounds=None):
    """Numbers 10 and 11 of "real" only know one half of the players each (see `finish`)."""
    rounds = rounds or (REAL_ROUNDS if kind == "real" else ROUNDS)
    file = FOLDER / f"{h}_{kind}_{number}.json"
    world, setups, catalog, saved, steps, results, allowed = load(h)
    rng = np.random.default_rng([h, number, kind == "free"])
    if kind == "real":
        real = Real(h, catalog)
        mark, last = real.mark, real.spent[-1].max()
        value = real.halves[number - 10] if number >= 10 else real.value
        base = real.share(results) @ value

        def play(_, walked):
            return [real.share(w) @ value - base for w in walked]
    else:
        mark = made_from()
        spare = len(Bench(world, setups, h, 10**6, times=(4,)).games) - TEST - CHOOSE
        chunks = min(spare // GAMES, 40)  # after that the same games come again, with other luck
        spent = Bench(world, setups, h, CHOOSE, skip=TEST, times=(4,)).moments[0][2]["spent"]
        last = np.quantile(spent, 0.99)

        def play(r, walked):
            skip = TEST + CHOOSE + (r + 7 * number) % chunks * GAMES
            crowd = Crowd(Bench(world, setups, h, GAMES, skip=skip, draw=1000 * number + r + 1))
            base = crowd.play([results])[0]
            parts = [walked[i : i + BATCH] for i in range(0, len(walked), BATCH)]
            return 100 * (np.concatenate([crowd.play(w) for w in parts]) - base)

    if file.exists():
        old = json.loads(file.read_text())
        if old["rounds"] >= rounds and old["made_from"] == mark:
            print(f"{file.stem} is already there")
            return
    pool = [int(i) for i in world.ids[allowed[kind]]]
    if kind == "real":  # farming is not seen here: such items stay as they are in Solved
        pool = [i for i in pool if catalog[i].name not in FARM]
    shop = solved_shop(h, catalog, steps, results, last, kind)

    def save(done, tried, history, best):
        print(
            f"{saved['name']} {kind} {number}, round {done}: {tried} builds, usual"
            f" {history[-1][0]:+.2f}, best {history[-1][1]:+.2f} over Solved",
            flush=True,
        )
        FOLDER.mkdir(exist_ok=True)
        top = [[[s.buy, list(s.sell), s.slots] for s in k] for k in best[:12]]
        out = {"made_from": mark, "tried": tried, "rounds": done, "history": history, "top": top}
        file.write_text(json.dumps(out))

    evolve(shop, Breeder(catalog, pool, rng), catalog, rng, rounds, play, kind != "real", save)


def tops(f):
    return [[Step(b, tuple(s), n) for b, s, n in t] for t in json.loads(f.read_text())["top"]]


def why(real, order, solved, held):
    """Where the gain comes from: how much longer or shorter each item is held, and its number."""
    m = len(real.ids)
    d = real.share(order) - real.share(solved)
    gives = (d * real.value)[:-1].reshape(2, m).sum(0)
    print(f"    {'souls left unspent':24s} gives {d[-1]:+.2f}")
    for i in np.argsort(-np.abs(gives)):
        if abs(gives[i]) < 0.05:
            break
        a, b = (25 * h[i] for h in real.halves)
        now, more, error = 25 * real.value[i], 25 * real.value[i + m], 49 * real.cov[i, i] ** 0.5
        print(
            f"    {real.names[i]:24s} gives {gives[i]:+.2f} | held {d[i] / 25:+.0%} of the game | worth"
            f" at 20 min {now:+.1f} ± {error:.1f} (halves {a:+.1f} {b:+.1f}), ten minutes later"
            f" {more:+.1f} | {held[i]:.1%} of players hold it"
        )


def finish(h, *kinds):
    world, setups, catalog, saved, _, results, allowed = load(h)
    choose = Bench(world, setups, h, CHOOSE, skip=TEST)
    real = Real(h, catalog)
    file = DATA / "found" / f"{h}.json"
    found = {"hero": h, "name": saved["name"], "solved": [r.item.id for r in results], "best": {}}

    def points(order, kind):
        if kind == "real":
            return real.gain(order, results)[0]
        return 100 * choose.edge(choose.bags(order)).mean()

    for kind in kinds or allowed:
        files = [f for f in sorted(FOLDER.glob(f"{h}_{kind}_*.json")) if len(f.stem.split("_")[2]) == 1]  # fmt: skip
        mark = real.mark if kind == "real" else made_from()
        old = [f for f in files if json.loads(f.read_text())["made_from"] != mark]
        assert not old, f"run these again: {old}"
        winners = []
        for f in files:
            orders = tops(f)
            each = [points(walk(catalog, t), kind) for t in orders]
            winners.append((max(each), f.stem, orders[int(np.argmax(each))]))
        if not winners:
            continue
        winners.sort(key=lambda x: -x[0])
        base = 0 if kind == "real" else points(results, kind)
        ends = [set(walk(catalog, w[2])[-1].held) for w in winners]
        for (e, name, order), end in zip(winners, ends, strict=True):
            names = [catalog[r.item.id].name for r in walk(catalog, order)]
            print(
                f"{name}: {e - base:+.2f} over Solved, {len(end & ends[0])} of"
                f" {len(end)} last items as in the best | {' > '.join(names)}",
                flush=True,
            )
        order = winners[0][2]
        if kind != "real":
            order = improve(world, catalog, choose, order, np.zeros(len(world.ids)), allowed[kind])
        found["best"][kind] = [[s.buy, list(s.sell), s.slots] for s in order]
    # The honest test: a build made from one half of the players, valued by the other half.
    for a in (0, 1):
        f = FOLDER / f"{h}_real_{10 + a}.json"
        if f.exists():
            order = walk(catalog, tops(f)[0])
            print(
                f"made from half {a + 1} of the players: they say"
                f" {real.gain(order, results, real.halves[a])[0]:+.2f} over Solved, the other half says"
                f" {real.gain(order, results, real.halves[1 - a])[0]:+.2f}"
            )
    held = holders(h, len(real.ids)).max(0)
    big = Bench(world, setups, h, TEST)
    base = won(big.edge(big.bags(results)))
    print(f"{saved['name']}: Solved wins {100 * base.mean():.1f}% of {len(base)} games")
    for kind, order in found["best"].items():
        res = walk(catalog, [Step(b, tuple(s), n) for b, s, n in order])
        w = won(big.edge(big.bags(res)))
        d = w.astype(float) - base
        se = d.std() / len(d) ** 0.5
        gain, error = real.gain(res, results)
        found[kind] = {"gain": d.mean(), "se": se, "wins": w.mean(), "real": gain, "error": error}
        print(
            f"  {kind}: simulated games {100 * w.mean():.1f}%, {100 * d.mean():+.1f} ± {196 * se:.1f}"
            f" | real players' numbers {gain:+.1f} ± {error:.1f}"
        )
        text = [r.item.name + "".join(f" (sell {s.name})" for s in r.sold) for r in res]
        print("    order:", " > ".join(text), flush=True)
        if kind == "real":
            why(real, res, results, held)
    file.parent.mkdir(exist_ok=True)
    file.write_text(json.dumps(found))


def earliest(h, ids):
    """Souls in items at which the first tenth of the buyers of each item has bought it."""
    with np.load(config.DATA / "work" / f"{h}.npz") as z:
        order = np.lexsort([z["b_t"], z["b_player"]])
        item, player, own = (z[k][order] for k in ("b_item", "b_player", "b_items"))
    out = {}
    for k, i in enumerate(ids):
        q = np.flatnonzero(item == k)
        _, first = np.unique(player[q], return_index=True)
        out[int(i)] = np.quantile(own[q[first]], 0.1) if len(first) >= 50 else np.inf
    return out


def read(line, ids):
    """One line of `few`: the item, what it stands in for (or None), and where it moved."""
    if " for " in line:
        new, old = line.split(" for ")
        return ids[new], ids[old], ""
    name, way = line.rsplit(" ", 1)
    return ids[name], None, way


def quarters(h, solved, ids):
    """What each of the four builds from half of the players changes: items in, items out, moves."""
    out = []
    for split in ("", "_2"):
        for number in (10, 11):
            found = json.loads((DATA / f"swarm{split}" / f"{h}_few_{number}.json").read_text())
            if found["builds"] != builds_from():
                raise SystemExit("run `few` for all heroes first, in both splits")
            order = {b for b, *_ in found["top"][0]}
            lines = [read(c[0], ids) for c in found["changes"]]
            moves = {(i, way) for i, old, way in lines if old is None}
            out.append((order - set(solved), set(solved) - order, moves))
    return out


def few(h, agreed=False, most=4):
    """The Solved build with a few changes: the one that brings most, then the next.

    A change exchanges an item or moves one to another place. What at least half of the hero's
    players own may move but not go, only what one in fifty owns may come in, and nothing comes
    earlier than the earliest tenth of its buyers get it. Else the hero was hardly ever seen so.
    Only real games count here: no fight is simulated, and no calibration is needed.

    First two builds are made from one half of the players each. They can be tested on the other
    half. `agreed`, when both splits are done: the one to show, from all players, but only with
    items in, items out and moves that at least two of those four builds have too.
    """
    catalog = assets.load(config.make_client()).catalog
    saved = json.loads((config.DATA / "builds" / f"{h}.json").read_text())
    steps, results = order_of(catalog, saved["styles"][saved["recommended"]]["path"])
    real = Real(h, catalog)
    shop = solved_shop(h, catalog, steps, results, real.spent[-1].max(), "real")
    solved = [s.buy for s in steps]
    owned = holders(h, len(real.ids)).max(0)
    core = {int(i) for i, share in zip(real.ids, owned, strict=True) if share >= 0.5}
    soon = earliest(h, real.ids)
    FOLDER.mkdir(parents=True, exist_ok=True)

    def places(order):
        return {r.item.id: s for r, s in zip(order, [0, *(r.total_needed for r in order)], strict=False)}  # fmt: skip

    start = places(results)

    def seen(order):
        """The changed order stays inside what this hero was really seen with."""
        at = places(order)
        early = any(s < min(soon[i], start.get(i, np.inf)) - 100 for i, s in at.items())
        return core & set(solved) <= set(at) and not early

    farm = {i for i in solved if catalog[i].name in FARM}
    pool = [
        int(i)
        for i, share in zip(real.ids, owned, strict=True)
        if share >= 0.02 and catalog[int(i)].name not in FARM
    ]
    into, gone, moved = set(), set(), set()
    if agreed:
        four = quarters(h, solved, {i.name: i.id for i in catalog.items.values()})
        into, gone, moved = (
            {x for x, n in Counter(x for q in four for x in q[k]).items() if n >= 2}
            for k in range(3)
        )

    def backed(wish, move=None):
        """At least two of the builds from half of the players do this too."""
        fits = set(wish) - set(solved) <= into and set(solved) - set(wish) <= gone
        return not agreed or (fits and (move is None or move in moved))

    ways = ((0, real.value),) if agreed else ((10, real.halves[0]), (11, real.halves[1]))
    for number, value in ways:
        wish, text, best = list(solved), [], 0.0
        for _ in range(most):
            tries = {}
            for j, old in enumerate(wish):
                if old in farm:
                    continue
                rest = [*wish[:j], *wish[j + 1 :]]
                for k in range(len(wish)):
                    way = "earlier" if k < j else "later"
                    if k != j and backed(wish, (old, way)):
                        tries[(*rest[:k], old, *rest[k:])] = f"{catalog[old].name} {way}"
                if old in solved and old not in core:
                    for i in pool:
                        new = (*wish[:j], i, *wish[j + 1 :])
                        if i not in wish and backed(new):
                            tries[new] = f"{catalog[i].name} for {catalog[old].name}"
            orders = {w: walk(catalog, shop.order(w)) for w in tries}
            gains = {w: real.gain(o, results, value)[0] for w, o in orders.items() if seen(o)}
            top = max(gains, key=gains.get, default=None)
            if top is None or gains[top] < best + 0.1:
                break
            wish, best = list(top), gains[top]
            text.append([tries[top], *map(float, real.gain(orders[top], results, value))])
        order = shop.order(wish)
        out = {"made_from": real.mark, "builds": builds_from(), "rounds": 1, "changes": text}
        out["top"] = [[[s.buy, list(s.sell), s.slots] for s in order]]
        (FOLDER / f"{h}_few_{number}.json").write_text(json.dumps(out))
        if number:
            other = real.gain(walk(catalog, order), results, real.halves[11 - number])[0]
            print(f"{saved['name']}, from half {number - 9}: {best:+.1f}, the other half says {other:+.1f}", flush=True)  # fmt: skip
            continue
        print(f"{saved['name']}:")
        for what, gain, error in text:
            print(f"  {what}: {gain:+.1f} ± {error:.1f} over Solved")
        names = [
            r.item.name + "".join(f" (sell {s.name})" for s in r.sold) for r in walk(catalog, order)
        ]
        print("  order:", " > ".join(names), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), *map(int, sys.argv[5:]))
    elif sys.argv[1] in ("few", "agreed"):
        for hero in sys.argv[2:]:
            few(int(hero), sys.argv[1] == "agreed")
    else:
        finish(int(sys.argv[2]), *sys.argv[3:])
