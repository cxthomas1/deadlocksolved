"""Reads "Worth trying": one finished file of the Simulation, a tool of its own (`simulation/`).

The page must be whole without it. So everything that `worth.js` uses is checked here, field by field,
and if anything is missing, odd or made for other builds, the page goes without this part.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

log = logging.getLogger(__name__)


def load(file: Path | None, built_at: int, heroes: list[dict], items, names) -> dict:
    """The ideas worth trying, or nothing. `heroes`: what the page shows. `names`: hero names by id."""
    if not file or not file.exists():
        return {}
    try:
        data = json.loads(file.read_text())
        if data["made_from"] != built_at:
            log.warning("the page goes without Worth trying: it belongs to older builds")
            return {}
        return _checked(data, {h["id"]: h for h in heroes}, items, names)
    except Exception as e:  # noqa: BLE001 - whatever is wrong with it, the page comes first
        log.warning("the page goes without Worth trying: %r", e)
        return {}


def _checked(data: dict, heroes: dict[int, dict], items, names) -> dict:
    def number(x):
        if isinstance(x, bool) or not isinstance(x, int | float) or not math.isfinite(x):
            raise ValueError(f"not a number: {x!r}")
        return x

    def numbers(xs, n):
        if not isinstance(xs, list) or len(xs) != n:
            raise ValueError(f"not {n} numbers: {xs!r}")
        return [number(x) for x in xs]

    def pairs(xs, n):
        if not isinstance(xs, list) or len(xs) != n:
            raise ValueError(f"not {n} pairs: {xs!r}")
        return [numbers(x, 2) for x in xs]

    def item(i):
        if number(i) not in items:
            raise ValueError(f"unknown item {i}")
        return i

    def rows(xs):
        if not isinstance(xs, list):
            raise TypeError(f"not a list: {xs!r}")
        return xs

    def maybe(i):
        return None if i is None else item(i)

    def flag(x):
        if not isinstance(x, bool):
            raise TypeError(f"not yes or no: {x!r}")
        return x

    def change(c):
        out = {"item": item(c["item"]), "at": number(c["at"]), "sure": flag(c["sure"])}
        if "for" in c:
            return out | {"for": item(c["for"]), "into": maybe(c["into"])}
        return out | {"was": number(c["was"])}

    def step(p):
        out = {"item": item(p["item"]), "price": number(p["price"]), "total": number(p["total"])}
        out["time"] = None if p["time"] is None else number(p["time"])
        return out | {k: [item(i) for i in rows(p[k])] for k in ("sell", "from")}

    ideas = {}
    for hid, x in data["heroes"].items():
        if type(x["style"]) is not int or x["style"] < 0:
            raise ValueError(f"no such style: {x['style']!r}")
        shown = heroes[int(hid)]["styles"][x["style"]]
        order = [[p["item"], [s["item"] for s in p["sell"]]] for p in shown["path"]]
        if order != x["after"]:
            raise ValueError(f"made for another order of hero {hid}")
        idea = {k: number(x[k]) for k in ("style", "games", "whole")}
        idea["tests"] = pairs(x["tests"], 2)
        idea |= {
            "changes": [change(c) for c in rows(x["changes"])],
            "path": [step(p) for p in rows(x["path"])],
        }
        idea["without"] = [
            {"item": item(w["item"]), "into": maybe(w["into"])} for w in rows(x["without"])
        ]
        if not idea["changes"] or not {c["item"] for c in idea["changes"]} <= {
            p["item"] for p in idea["path"]
        }:
            raise ValueError(f"the order of hero {hid} lacks its own changes")
        ideas[int(hid)] = idea
    listed = [
        {"item": item(x["item"]), "solved": number(x["solved"]), "share": numbers(x["share"], 5)}
        | {"worth": pairs(x["worth"], 1), "times": pairs(x["times"], 5)}
        for x in rows(data["items"])
    ]
    answers = {
        item(int(i)): {"foes": rows(x["foes"]), "skip": flag(x["skip"])}
        for i, x in data["answers"].items()
    }
    if (
        not ideas
        or not listed
        or not all(number(h) in names for x in answers.values() for h in x["foes"])
    ):
        raise ValueError("no heroes, no items, or an enemy hero who is not in the game")
    near = {
        k: {"gap": numbers(x["gap"], 2)} | {g: numbers(x[g], 2) for g in ("changed", "solved")}
        for k, x in ((k, data["near"][k]) for k in ("all", "these"))
    }
    out = {"heroes": ideas, "items": listed, "answers": answers, "near": near}
    out |= {k: numbers(data[k], 2) for k in ("clear", "average")}
    return out | {"tested": number(data["tested"]), "cost": pairs(data["cost"], 2)}
