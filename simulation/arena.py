"""Puts the pieces together: the game's numbers, `effects/`, measured habits, real match set-ups.

The Simulation is a tool of its own. It reads the item list and the downloaded matches of Deadlock
Solved, but nothing there imports it, and it writes only to data/simulation/.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from fight import Effects, Guns, Habits, Rules, Simulator

from deadlock_solved import assets, config, fetch

HERE = Path(__file__).parent
DATA = config.DATA / "simulation"
MONTH = 30 * 86400


def made_from() -> str:
    """Changes whenever the engine, the calibration or the written effects change."""
    files = [HERE / "fight.py", HERE / "calibrate.py", *sorted((HERE / "effects").glob("*.json"))]
    return hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()[:16]


def match_files() -> list[Path]:
    """The very matches that the builds were made from, without the fallback to lower ranks.

    Files of earlier patches stay on disk, so never read the whole folder.
    """
    run = json.loads((config.DATA / "run.json").read_text())
    folder = fetch.band_dir(config.MIN_BADGE)
    return fetch.window_files(folder, run["since"], run["until"])


def builds_from() -> int:
    """Which builds are there now. Results made for other builds do not count."""
    return json.loads((config.DATA / "builds" / "summary.json").read_text())["built_at"]


def _charges(ability: dict) -> bool:
    p = ability.get("properties") or {}
    count, wait = (
        float((p.get(k) or {}).get("value") or 0)
        for k in ("AbilityCharges", "AbilityCooldownBetweenCharge")
    )
    return count > 0 or wait > 0


def numbers() -> tuple[list[dict], list[dict]]:
    """Heroes and shop items with everything a fight needs, straight from the API."""
    client = config.make_client()
    a = assets.load(client)
    raw = client.get_json(f"{config.API}/v1/assets/items", max_age=MONTH)
    by_class = {i["class_name"]: i for i in raw}
    heroes = []
    for hid in sorted(a.heroes):
        h = a.heroes[hid]
        gun = by_class[h["items"]["weapon_primary"]]["weapon_info"]
        signature = [by_class[h["items"][f"signature{n}"]] for n in range(1, 5)]
        heroes.append(
            {
                "id": hid,
                "name": h["name"],
                "scaling": h["scaling_stats"],
                "level": h["standard_level_up_upgrades"],
                "start": {k: v["value"] for k, v in h["starting_stats"].items()},
                "cost_bonuses": h["cost_bonuses"],
                "levels": {k: v["required_gold"] for k, v in h["level_info"].items()},
                "gun": {k: v for k, v in gun.items() if not isinstance(v, dict | list)},
                "gun_class": h["items"]["weapon_primary"],
                "abilities": [
                    {
                        "id": x["id"],
                        "name": x["name"],
                        "class": x["class_name"],
                        "charges": _charges(x),
                    }
                    for x in signature
                ],
            }
        )
    items = [
        {
            "id": k, "name": i.name, "cost": i.cost, "tier": i.tier, "slot": i.slot,
            "active": i.active, "class": a.items[k]["class_name"], "parts": list(i.components),
        }
        for k, i in sorted(a.catalog.items.items())
    ]  # fmt: skip
    return heroes, items


class World:
    def __init__(
        self, rules: Rules | None = None, measured: bool = True, effects: Path | None = None
    ):
        self.heroes, self.items = numbers()
        folder = effects or HERE / "effects"
        item_fx = json.loads((folder / "items.json").read_text())
        ability_fx = json.loads((folder / "abilities.json").read_text())
        self.ids = np.array([i["id"] for i in self.items])
        self.name = [i["name"] for i in self.items]
        self.cost = np.array([i["cost"] for i in self.items])
        self.slot = np.array(
            [("weapon", "vitality", "spirit").index(i["slot"]) for i in self.items]
        )
        self.at = {h["id"]: n for n, h in enumerate(self.heroes)}
        rules = rules or Rules()
        press = np.where([i["active"] for i in self.items], rules.press, 1.0)
        self.fx = Effects(item_fx, ability_fx, self.ids, self.heroes, press)
        self.sim = Simulator(self.fx, Guns(self.heroes), self.slot, self.cost, rules)
        file = DATA / "habits.npz"
        if measured:
            if not file.exists():
                raise SystemExit("run simulation/calibrate.py first")
            with np.load(file) as z:
                if str(z["made_from"]) != made_from():
                    raise SystemExit(
                        "the engine or the effects changed: run simulation/calibrate.py"
                    )
                self.sim.habits = Habits(**{k: z[k] for k in z.files if k != "made_from"})


class Setups:
    """Real matches as fights: (moments, matches, 12) players with items, abilities and souls."""

    TIMES = (600, 900, 1200, 1500, 1800)

    def __init__(self, files, at: dict):
        parts = [np.load(f) for f in files]
        self.ids = parts[0]["ids"]
        n = len(self.ids)

        def join(k, axis=0):
            return np.concatenate([p[k] for p in parts], axis)

        self.hero = np.vectorize(at.get)(join("hero"))
        self.team, self.won0 = join("team"), join("won0")
        self.duration, self.account = join("dur"), join("account")
        self.logit = join("logit", 1)
        t = len(self.TIMES)
        self.items = (
            np.unpackbits(join("inv", 1), axis=-1, count=n).astype(bool).reshape(t, -1, 12, n)
        )
        self.levels = join("lev", 1).reshape(t, -1, 12, 4)
        self.souls = join("nw", 1).reshape(t, -1, 12)
        order = np.argsort(self.team, 1, kind="stable")  # team 0 first
        rows = np.arange(len(order))[:, None]
        self.hero, self.account = self.hero[rows, order], self.account[rows, order]
        self.items = self.items[:, rows, order]
        self.levels, self.souls = self.levels[:, rows, order], self.souls[:, rows, order]
