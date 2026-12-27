"""Measures how much of what an item, a gun or an ability could do really arrives.

For every hero and source: the amount recorded in real matches, next to the amount the engine
expects from the same players with the same items, levels and abilities at the same minutes. The
quotient is the habit. Only one number stays free, how many full fights a player has per minute
(`FIGHTS`); it follows from the average share of time spent shooting (`SHOOTING`).
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from arena import DATA, World, made_from
from fight import CONTROL, Habits, Rules

SHOOTING = 0.5  # share of a fight the average hero spends shooting: a guess
APART = 55  # seconds between two fights of any size, big or small, as this comes out below
CC = {"Stun": "stun", "Sleep": "stun", "Silence": "silence", "Disarm": "disarm", "Root": "root"}
OWN = 40_000  # an item's use by one hero is trusted from this much written damage or healing on


def read(name, every=1):
    files = sorted((DATA / "measured").glob(f"{name}_*.parquet"))[::every]
    return pa.concat_tables([pq.read_table(f) for f in files])


def states(world, players):
    """Every player in the middle of every stretch between two snapshots."""
    pos = {int(i): n for n, i in enumerate(world.ids)}
    slot = {a["id"]: (h["id"], k) for h in world.heroes for k, a in enumerate(h["abilities"])}
    row = defaultdict(list)
    for p, x in enumerate(players):
        if x["hero"] not in world.at:
            continue
        t = np.array(x["time_stamp_s"], float)
        for a, b, souls in zip(np.r_[0, t[:-1]], t, x["net_worth"], strict=True):
            mid = (a + b) / 2
            if a < 300:
                continue
            dead = sum(
                max(min(d + r, b) - max(d, a), 0)
                for d, r in zip(x["dead_t"], x["respawn"], strict=True)
            )
            items = np.zeros(len(world.ids), bool)
            levels = np.zeros(4, np.int8)
            for i, at, gone in zip(x["item"], x["item_t"], x["item_gone"], strict=True):
                if i in pos and at <= mid and (gone == 0 or gone > mid):
                    items[pos[i]] = True
                elif i in slot and at <= mid and slot[i][0] == x["hero"]:
                    levels[slot[i][1]] += 1
            row["player"].append(p)
            row["hero"].append(world.at[x["hero"]])
            row["minutes"].append((b - a - dead) / 60)
            row["items"].append(items)
            row["levels"].append(levels)
            row["souls"].append(souls)
    return {k: np.array(v) for k, v in row.items()}


def recorded(world, matrix, late):
    """(hero, source) -> recorded amounts. Sources are item and ability classes, "gun", "melee"."""
    gun = {h["gun_class"]: h["id"] for h in world.heroes}
    known = {i["class"] for i in world.items} | {
        a["class"] for h in world.heroes for a in h["abilities"]
    }
    names = {}

    def source(s):
        if s not in names:
            base = s.removesuffix("_crit")
            hit = [k for k in known if base == k or base.startswith(k + "_")]
            names[s] = (
                "gun" if base in gun or base.startswith("citadel_weapon") else
                "melee" if "melee" in base else max(hit, key=len) if hit else None
            )  # fmt: skip
        return names[s]

    out = defaultdict(float)
    cols = {k: matrix[k].to_pylist() for k in ("match", "hero", "slot", "kind", "source", "value")}
    mitigated = matrix["mitigated"].to_pylist()
    for i, kind in enumerate(cols["kind"]):
        h = cols["hero"][i]
        if h not in world.at:
            continue
        share = late.get((cols["match"][i], cols["slot"][i]), 1)
        name = cols["source"][i]
        if kind == "crowd_control":
            c = CC.get(name.rsplit("_", 1)[-1])
            if c:
                out[world.at[h], c] += cols["value"][i] / 1000 * share
        elif kind in ("damage", "healing"):
            s = source(name)
            if s:
                full = cols["value"][i] + (mitigated[i] if kind == "damage" else 0)
                out[world.at[h], s, kind] += full * share
    return out


def written(sim, st, acts=True):
    """What the engine expects of the gun, melee and every act: amount x minutes, per hero."""
    n = len(sim.guns.hp)
    want = {k: np.zeros(n) for k in ("gun", "melee")}
    act = np.zeros((n, len(sim.fx.acts)))
    order = np.argsort(st["hero"], kind="stable")
    for rows in np.array_split(order, max(len(order) // 20_000, 1)):
        c = sim.sheet(st["hero"][rows], st["items"][rows], st["levels"][rows], st["souls"][rows])
        m = st["minutes"][rows]
        foe_hp = np.full(len(rows), c["hp"].mean())
        np.add.at(want["gun"], c["hero"], c["gun"] * c["x_gun"] * m)
        np.add.at(want["melee"], c["hero"], c["melee"] * c["x_all"] * m)
        for a in sim.fx.acts if acts else ():
            own = np.flatnonzero(c["has"][:, a["src"]])
            if len(own):
                np.add.at(act[:, a["i"]], c["hero"][own], sim.expected(a, own, c, foe_hp) * m[own])
    return want, act


def main(every=1):
    world = World(Rules(apart=APART), measured=False)
    sim, fx, n = world.sim, world.fx, len(world.heroes)
    players = read("players", every).to_pylist()
    st = states(world, players)
    # What was dealt in the first five minutes does not count: laning is not a team fight.
    late = {}
    for x in players:
        t, d = x["time_stamp_s"], x["player_damage"]
        early = max((v for a, v in zip(t, d, strict=True) if a <= 360), default=0)
        late[x["match"], x["slot"]] = 1 - early / max(d[-1], 1) if d else 1
    got = recorded(world, read("matrix", every), late)
    acc = {k: np.zeros(n) for k in ("Shots", "Hits", "Headshots")}
    for x in players:
        if x["hero"] in world.at:
            d = json.loads(x["custom"])
            d = d if isinstance(d, dict) else {e["key"]: e["value"] for e in d}
            for k, total in acc.items():
                total[world.at[x["hero"]]] += sum(d.get(f"Enemy Hero Accuracy##{k}", [0]))
    use = Habits.guess(n, len(fx.acts))
    ok = acc["Shots"] > 1000
    use.accuracy = np.where(ok, acc["Hits"] / np.maximum(acc["Shots"], 1), 0.27)
    use.headshots = np.where(ok, acc["Headshots"] / np.maximum(acc["Hits"], 1), 0.16)
    use.shooting, use.melee = np.ones(n), np.ones(n)
    sim.habits = use

    # The gun first: how many bullets hit decides how often everything on bullets happens.
    minutes = st["minutes"]
    want, _ = written(sim, st, acts=False)
    gun, melee = (np.array([got[h, k, "damage"] for h in range(n)]) for k in ("gun", "melee"))
    # How many full fights per minute, so that the average hero shoots SHOOTING of the time.
    fights = np.median(gun / want["gun"]) / SHOOTING
    use.shooting = gun / (want["gun"] * fights)
    use.melee = melee / np.maximum(want["melee"] * fights, 1)
    _, act = written(sim, st)

    names = [i["class"] for i in world.items]
    for h in world.heroes:
        names += [a["class"] for a in h["abilities"] for _ in range(4)]
    heroes = range(n)
    group = defaultdict(list)
    for a in fx.acts:
        kind = (
            "healing"
            if a["kind"] == "heal"
            else "damage"
            if a["kind"] not in (*CONTROL, "shield")
            else a["kind"]
        )
        group[names[a["src"]], kind].append(a["i"])
    item_names = set(names[: fx.n_items])
    for (name, kind), acts in group.items():
        if kind in ("damage", "healing"):
            w = act[:, acts].sum(1) * fights
            r = np.array([got.get((h, name, kind), 0.0) for h in heroes])
            if name in item_names:  # items: the hero's own number, pulled toward everybody's
                everyone = r.sum() / max(w.sum(), 1)
                k = (r + OWN * everyone) / (w + OWN)
            else:
                k = np.divide(r, w, out=np.ones(n), where=w > 1000)
            use.use[:, acts] = np.clip(k, 0, 4)[:, None]
    for kind in CONTROL:  # recorded by kind only, not by what caused it
        items, abilities = (
            [a["i"] for a in fx.acts if a["kind"] == kind and a["item"] == own]
            for own in (True, False)
        )
        by_item, by_ability = (act[:, k].sum(1) * fights for k in (items, abilities))
        r = np.array([got.get((h, kind), 0.0) for h in heroes])
        everyone = r.sum() / (by_item + by_ability).sum()
        use.use[:, items] = np.clip(everyone, 0, 1)
        left = np.maximum(r - everyone * by_item, 0)
        k = np.divide(left, by_ability, out=np.ones(n), where=by_ability > 20)
        use.use[:, abilities] = np.clip(k, 0, 3)[:, None]
    DATA.mkdir(exist_ok=True)
    np.savez(DATA / "habits.npz", made_from=made_from(), **vars(use))
    print(f"{len(minutes)} stretches of play, {fights:.2f} full fights a minute")
    show(world, use, group, act * fights, got)


def show(world, use, group, act, got):
    names = [h["name"] for h in world.heroes]
    for title, v in (
        ("shooting", use.shooting),
        ("melee hits", use.melee),
        ("accuracy", use.accuracy),
    ):
        o = np.argsort(v)
        print(
            title,
            "low",
            [(names[i], round(v[i], 2)) for i in o[:4]],
            "high",
            [(names[i], round(v[i], 2)) for i in o[-4:]],
        )
    rows = []
    for (name, kind), acts in group.items():
        if kind in ("damage", "healing"):
            w = act[:, acts].sum()
            r = sum(got.get((h, name, kind), 0) for h in range(len(names)))
            rows.append((r / max(w, 1), name, kind, r / 1e6))
    rows.sort()
    big = [x for x in rows if x[3] > 0.3]
    print("least of what is written:", [(n, k[:4], round(q, 2)) for q, n, k, _ in big[:14]])
    print("most of what is written:", [(n, k[:4], round(q, 2)) for q, n, k, _ in big[-14:]])
    print(
        "middle half:", np.percentile([x[0] for x in big], [10, 25, 50, 75, 90]).round(2), len(big)
    )
    print("written, never seen:", [n for q, n, k, r in rows if r == 0][:40])


if __name__ == "__main__":
    main()
