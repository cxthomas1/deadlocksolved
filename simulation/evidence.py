"""What real games say about every item in which the Simulation's build differs from the Solved one.

An idea of the Simulation is worth trying only if real games do not speak against it.
"""

from __future__ import annotations

import json
import sys

from arena import DATA

from deadlock_solved import assets, config


def ranked(saved, item):
    """Measured effect of buying the item, and how many of the hero's players own it."""
    style = saved["styles"][saved["recommended"]]
    rows = (
        style["path"] + style["situational"] + [a for p in style["path"] for a in p["alternatives"]]
    )
    for s in saved["styles"]:
        rows = rows + s["path"] + s["situational"]
    for r in rows:
        if r["item"] == item and r.get("effect"):
            return r["effect"], r.get("rate")
    return None, None


# What these are for never happens in a simulated fight: farming souls and getting around.
BLIND = {
    "Monster Rounds", "Cultist Sacrifice", "Golden Goose Egg", "Trophy Collector", "Sprint Boots",
    "Extra Stamina", "Warp Stone", "Majestic Leap", "Phantom Strike", "Stamina Mastery",
}  # fmt: skip


def veto(saved, lists, catalog, ids):
    """What real games allow: which items may come in, and which must stay.

    In: ranked and Street Brawl both not against it; if too few own it, Street Brawl clearly for it.
    Out: only if neither speaks for the item.
    """
    brawl = {r["item"]: r for t in lists["tiers"] for r in t["items"]}
    may, stay = [], set()
    for i in map(int, ids):
        e, _ = ranked(saved, i)
        b = brawl.get(i, {"worth": 0.0, "sd": 9.0})
        blind = catalog[i].name in BLIND
        clear = b["worth"] > 1.96 * b["sd"]
        may.append(not blind and (clear if e is None else e["mean"] >= 0 and b["worth"] >= 0))
        if blind or b["worth"] > 0.05 or (e is not None and e["mean"] > 0.05):
            stay.add(i)
    return may, stay


def total(saved, brawl, new, old):
    """All item numbers of one build minus those of another: (source, points, error, items known)."""
    out = []
    for source in ("ranked", "Street Brawl"):
        mean = var = known = 0
        for i in new ^ old:
            if source == "ranked":
                r, _ = ranked(saved, i)
                x = (r["mean"], r["sd"]) if r else None
            else:
                x = (brawl[i]["worth"], brawl[i]["sd"]) if i in brawl else None
            if x:
                mean, var = mean + x[0] * (1 if i in new else -1), var + x[1] ** 2
                known += 1
        out.append((source, mean, 1.96 * var**0.5, known))
    return out


def main(heroes):
    catalog = assets.load(config.make_client()).catalog
    for h in heroes:
        found = json.loads((DATA / "found" / f"{h}.json").read_text())
        saved = json.loads((config.DATA / "builds" / f"{h}.json").read_text())
        lists = json.loads((config.DATA / "brawl" / "lists" / f"{h}.json").read_text())
        brawl = {r["item"]: r for t in lists["tiers"] for r in t["items"]}
        old = set(found["solved"])
        for kind, steps in found["best"].items():
            new = {b for b, _, _ in steps}
            print(f"{found['name']} ({kind}): {len(new - old)} items in, {len(old - new)} out")
            for source, mean, error, known in total(saved, brawl, new, old):
                print(
                    f"   all exchanged items together, {source}: {mean:+.1f} ± {error:.1f}"
                    f" ({known} of {len(new ^ old)} known)"
                )
            for mark, items in (("in", new - old), ("out", old - new)):
                for i in sorted(items, key=lambda i: catalog[i].cost):
                    e, rate = ranked(saved, i)
                    b = brawl.get(i)
                    owned = "few own it" if rate is None else f"{100 * rate:.0f}% own it"
                    a = (
                        f"ranked {e['mean']:+.1f} ± {1.96 * e['sd']:.1f} ({e['verdict']})"
                        if e
                        else "ranked: too few"
                    )
                    c = f"Street Brawl {b['worth']:+.1f} ± {1.96 * b['sd']:.1f}" if b else "-"
                    print(
                        f"   {mark:3s} {catalog[i].name:22s} {catalog[i].cost:5d}  {owned:12s} {a:44s} {c}"
                    )


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]])
