"""The Simulation: fights with known answers, and that it stays apart from everything else."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "simulation"))

from fight import FOE, SELF, Effects, Guns, Rules, Simulator, draw_luck, log_off

UP = "MODIFIER_VALUE_"
ITEMS = {
    "1": {"stats": [{"stat": "hp", "v": 500, "up": 1}]},
    "2": {"stats": [{"stat": "wd", "v": 60, "up": 1}]},
    "3": {"stats": [{"stat": "br", "v": 20, "up": 1}]},
    "4": {"stats": [{"stat": "br", "v": 20, "up": 1}]},
    "5": {
        "stats": [{"stat": "sr", "v": 50, "up": 0.5}],
        "acts": [
            {"kind": "spirit", "v": 100, "every": 5, "cd": True, "n": 1, "hit": 1, "needs": "none"}
        ],
    },
}
COST = [800, 800, 800, 800, 800]


def hero(i):
    bonus = [{"gold_threshold": 800, "bonus": 0}]
    return {
        "id": i, "levels": {"1": 0, "2": 1000}, "scaling": {},
        "start": {"max_health": 1000, "base_health_regen": 0, "heavy_melee_damage": 100,
                  "light_melee_damage": 50, "crit_damage_received_scale": 1},
        "level": {UP + k: 0 for k in (
            "BASE_HEALTH_FROM_LEVEL", "TECH_POWER", "BASE_BULLET_DAMAGE_FROM_LEVEL",
            "BASE_MELEE_DAMAGE_FROM_LEVEL", "BULLET_ARMOR_DAMAGE_RESIST", "TECH_RESIST")},
        "gun": {"bullet_damage": 20, "shots_per_second": 5, "bullets_per_second": 5,
                "clip_size": 20, "reload_duration": 2, "crit_bonus_start": 1.65},
        "cost_bonuses": {k: bonus for k in ("weapon", "vitality", "spirit")},
        "abilities": [{"id": k} for k in range(4)],
    }  # fmt: skip


def simulator(rules=None, press=None):
    heroes = [hero(1), hero(2)]
    nothing = {str(k): {"levels": [{}] * 4} for k in range(4)}
    abilities = {str(h["id"]): {"abilities": nothing} for h in heroes}
    fx = Effects(ITEMS, abilities, [1, 2, 3, 4, 5], heroes, press)
    return Simulator(fx, Guns(heroes), [1, 0, 1, 1, 2], COST, rules)


def play(sim, team0=(), team1=(), n=300, seed=0):
    items = np.zeros((n, 12, 5), bool)
    items[:, :6, list(team0)] = True
    items[:, 6:, list(team1)] = True
    luck, aim = draw_luck(np.random.default_rng(seed), n)
    side = sim.players(
        np.zeros(n * 12, int), items.reshape(-1, 5), np.zeros((n * 12, 4), int),
        np.full(n * 12, 5000.0), luck,
    )  # fmt: skip
    left = sim.fight(side, aim)
    return left, (left[:, 0] > left[:, 1]).mean()


def test_equal_teams_are_even():
    left, wins = play(simulator(), n=1500)
    assert 0.45 < wins < 0.55
    assert ((left >= 0) & (left <= 1)).all()


@pytest.mark.parametrize("item", [0, 1, 2, 4])
def test_an_item_more_wins_more(item):
    assert play(simulator(), team0=[item])[1] > 0.65
    assert play(simulator(), team1=[item])[1] < 0.35


def test_same_luck_gives_the_same_fight():
    a, b = play(simulator(), team0=[1])[0], play(simulator(), team0=[1])[0]
    assert np.array_equal(a, b)


def test_resistances_do_not_add_up():
    assert 1 - np.exp(-(log_off(20) + log_off(20))) == pytest.approx(0.36)
    sim = simulator()
    items = np.array([[False, False, True, True, False]])
    c = sim.sheet(np.array([0]), items, np.zeros((1, 4), int), np.array([5000.0]))
    assert c["off"]["br"][0] == pytest.approx(0.36, abs=1e-3)


def test_health_and_level():
    sim = simulator()
    items = np.array([[True, False, False, False, False]] * 2)
    c = sim.sheet(np.zeros(2, int), items, np.zeros((2, 4), int), np.array([1500.0, 1700.0]))
    assert c["hp"] == pytest.approx([1500, 1500])
    assert list(c["boon"]) == [0, 1]  # the 600 souls of the start do not count for the level


def test_active_items_are_not_always_used():
    press = np.array([1, 1, 1, 1, 0.4])
    full, some = simulator().fx, simulator(press=press).fx
    j = SELF.index("sr")
    assert full.own[0, 4, j] == pytest.approx(float(log_off(25)))
    assert some.own[0, 4, j] == pytest.approx(float(log_off(10)))
    assert some.acts[0]["v"] == 100 and some.acts[0].get("up", 1) == 1  # damage is measured
    assert len(FOE) == some.foe_own.shape[1]


def test_harder_fights_leave_less_health():
    soft, hard = play(simulator(Rules(pace=1)))[0], play(simulator(Rules(pace=3)))[0]
    assert hard.mean() < soft.mean()


def test_nothing_else_uses_it():
    """The Simulation reads the builds. No build, page or command may ever depend on it."""
    for f in (ROOT / "src").rglob("*.py"):
        text = f.read_text()
        assert not re.search(
            r"^\s*(from|import) (simulation|fight|arena|builds|judge)\b", text, re.MULTILINE
        ), f
        assert "data/simulation" not in text


def test_it_writes_only_to_its_own_folder():
    """Every place that writes a file names a folder below data/simulation."""
    for f in (ROOT / "simulation").glob("*.py"):
        text = f.read_text()
        for m in re.finditer(r"(write_text|savez\w*|write_table|mkdir)\(", text):
            around = text[max(m.start() - 40, 0) : m.end() + 60]
            assert re.search(r"\bDATA\b|folder|OUT|path|file", around), (f.name, around)
            assert "config.DATA" not in around, (f.name, around)


def test_written_effects_use_known_words():
    """A typo in effects/ would otherwise be a silent hole."""
    import json

    kinds = {
        "spirit",
        "bullet",
        "melee",
        "pure",
        "heal",
        "shield",
        "stun",
        "silence",
        "disarm",
        "root",
    }
    folder = ROOT / "simulation" / "effects"
    records = list(json.loads((folder / "items.json").read_text()).values())
    abilities = json.loads((folder / "abilities.json").read_text())
    for h in abilities.values():
        assert len(h["abilities"]) == 4, h["name"]
        for a in h["abilities"].values():
            assert len(a["levels"]) == 4, a["name"]
            records += a["levels"]
    assert len(records) > 800
    for r in records:
        for s in r.get("stats", []):
            assert s["stat"] in (FOE if s.get("who") in ("target", "enemies") else SELF), s
            assert 0 <= s["up"] <= 1, s
        for a in r.get("acts", []):
            assert a["kind"] in kinds, a
            assert 0 <= a["hit"] <= 1 and a["every"] > 0, a
