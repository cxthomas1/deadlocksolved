"""The Simulation: fights with known answers, and that it stays apart from everything else."""

from __future__ import annotations

import json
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
    """The Simulation reads the builds. No build, page or command may ever depend on it. The page
    may show the one file it writes for that, and is whole without it (`test_worth.py`)."""
    for f in (ROOT / "src").rglob("*.py"):
        text = f.read_text()
        assert not re.search(
            r"^\s*(from|import) (simulation|fight|arena|builds|judge|swarm|values|ideas)\b",
            text,
            re.MULTILINE,
        ), f
        named = [line for line in text.splitlines() if '"simulation"' in line]
        assert "data/simulation" not in text and len(named) == (f.name == "cli.py"), f


def test_it_writes_only_to_its_own_folder():
    """Every place that writes a file names a folder below data/simulation."""
    for f in (ROOT / "simulation").glob("*.py"):
        text = f.read_text()
        for m in re.finditer(r"(write_text|savez\w*|write_table|mkdir)\(", text):
            around = text[max(m.start() - 40, 0) : m.end() + 60]
            assert re.search(r"\bDATA\b|\bVALUES\b|folder|OUT|path|file", around, re.IGNORECASE), (
                f.name,
                around,
            )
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


def test_the_shop_turns_any_wish_into_a_legal_order():
    """The swarm mixes orders at random; whatever comes out must be possible in the game."""
    from swarm import Breeder, Shop

    from deadlock_solved.economy import Catalog, Item, Step, walk

    rng = np.random.default_rng(3)
    kinds = ("weapon", "vitality", "spirit")
    items = []
    for i in range(1, 91):
        tier = 1 + (i - 1) // 24
        parts = (int(rng.integers(1, 25)),) if tier > 1 and rng.random() < 0.4 else ()
        items.append(
            Item(i, f"item {i}", 400 * 2**tier, tier, kinds[i % 3], parts, bool(rng.random() < 0.3))
        )
    catalog = Catalog(items)
    steps = [Step(1, slots=9), Step(30, slots=10), Step(60, slots=12)]
    shop = Shop(catalog, list(zip(steps, walk(catalog, steps), strict=True)), 45_000)
    breed = Breeder(catalog, [i.id for i in items], rng)
    pool = [breed.stranger() for _ in range(60)]
    sold = 0
    for _ in range(300):
        a, b = (pool[k] for k in rng.integers(0, len(pool), 2))
        order = shop.order(breed.child(a, b))
        walked = walk(catalog, order)
        assert not any(r.problems for r in walked)
        assert walked[-1].total_needed >= 40_000  # it says what to buy until the end
        sold += sum(len(s.sell) for s in order)
    assert sold > 0


def test_a_player_is_the_same_whoever_else_is_worked_out_with_them():
    """Builds are compared with equal luck, so nothing may depend on the rest of the group."""
    level = {
        "stats": [{"stat": "charges", "v": 1, "up": 1}, {"stat": "dur", "v": 40, "up": 1}],
        "acts": [
            {"kind": "spirit", "v": 90, "every": 6, "cd": True, "over": 3, "n": 2, "hit": 0.6, "needs": "cast"},
            {"kind": "stun", "v": 1, "every": 9, "cd": True, "n": 1, "hit": 0.5, "needs": "cast"},
        ],
    }  # fmt: skip
    heroes = [hero(1), hero(2)]
    heroes[1]["abilities"][0]["charges"] = True
    plain = {"levels": [{**level, "stats": []}] * 4}
    rich = {"levels": [level] * 4}
    abilities = {
        str(h["id"]): {"abilities": {str(k): (rich if h["id"] == 2 else plain) for k in range(4)}}
        for h in heroes
    }
    fx = Effects(ITEMS, abilities, [1, 2, 3, 4, 5], heroes)
    sim = Simulator(fx, Guns(heroes), [1, 0, 1, 1, 2], COST)
    n = 40
    luck, _ = draw_luck(np.random.default_rng(1), n)
    who = np.arange(n * 12) % 2
    items = np.random.default_rng(2).random((n * 12, 5)) < 0.5
    levels, souls = np.full((n * 12, 4), 3), np.full(n * 12, 9000.0)
    hp = np.full(n * 12, 1500.0)
    all_of_them = sim.players(who, items, levels, souls, luck, hp)
    k = np.flatnonzero(who == 0)
    alone = sim.players(who[k], items[k], levels[k], souls[k], luck[k], hp[k])
    for name in alone.keys:
        np.testing.assert_allclose(getattr(alone, name), getattr(all_of_them, name)[k], atol=1e-3)


def test_item_values_find_the_truth_and_not_who_was_ahead():
    """Rich players buy item 0, which does nothing; item 1 truly helps; item 2 truly hurts; item 3
    hurts early and helps late."""
    from types import SimpleNamespace

    from values import LATE, evidence, known, model

    rng = np.random.default_rng(5)
    m, truth = 8, np.array([0.0, 0.25, -0.25, 0, 0, 0, 0, 0])
    world = SimpleNamespace(items=[{"tier": 1}] * m)
    got = []
    for _ in range(2):  # one half of the players finds the values, the other half checks them
        n = 30_000
        lead = rng.normal(0, 1, n)
        chance = np.full((n, m), 0.4)
        chance[:, 0] = 1 / (1 + np.exp(-2 * lead))
        items = (rng.random((n, m)) < chance).astype(np.float32)
        t = rng.integers(0, 5, n)
        grows = 0.3 * LATE[t] * (items[:, 3] - 0.4)
        true = 1 / (1 + np.exp(-(lead + (items - 0.4) @ truth + grows)))
        said = 1 / (1 + np.exp(-lead))
        y = (rng.random(n) < true) - said
        more = np.column_stack([lead, lead**2] + [rng.normal(0, 1, n)] * 7)
        got.append(evidence(t, np.arange(n) // 3, items, y, said * (1 - said), more, world))
    score, info, noise = (np.stack([g[k] for g in got])[:, None] for k in range(3))
    value, cov = model(score[0], info[0], noise[0], None, 0.3, 0.3)
    assert value[0, :m].argmax() == 1 and value[0, :m].argmin() == 2
    assert value[0, m:].argmax() == 3
    assert abs(value[0, m + 3] - value[0, m:].mean() - 0.3 * 7 / 8) < 0.1
    assert abs(value[0, 1] - value[0, 2] - 0.5) < 0.12
    error = (cov[0, 0, 0] + cov[0, 4, 4] - 2 * cov[0, 0, 4]) ** 0.5
    assert abs(value[0, 0] - value[0, 4]) < 3 * error  # being ahead is not the item's doing
    explained, size, se = known(value, score[1], info[1], noise[1])
    assert explained > 0 and abs(size - 1) < 4 * se


def test_fixed_items_stay_where_the_solved_build_has_them():
    from swarm import Shop

    from deadlock_solved.economy import Catalog, Item, Step, walk

    catalog = Catalog(
        Item(i, f"item {i}", 800 * 2 ** (i % 3), 1 + i % 3, "spirit") for i in range(1, 31)
    )
    steps = [Step(1, slots=9), Step(3, slots=9), Step(5, slots=9), Step(6, slots=10)]
    solved = list(zip(steps, walk(catalog, steps), strict=True))
    shop = Shop(catalog, solved, 30_000, must={5})
    before = solved[1][1].total_needed
    for wish in ([5, *range(6, 31)], list(range(30, 5, -1))):
        walked = walk(catalog, shop.order(wish))
        k = [r.item.id for r in walked].index(5)
        paid = walked[k - 1].total_needed if k else 0
        assert before <= paid <= before + 3200  # the first chance from there on


def test_dear_items_are_compared_with_the_same_souls_in_cheap_ones():
    """More souls in items help, but the win model already says so; only the dearest are a bad buy."""
    from types import SimpleNamespace

    from values import by_price

    rng = np.random.default_rng(8)
    tier = np.repeat([1, 2, 3, 4], 4)
    cost = 400.0 * 2**tier
    world = SimpleNamespace(items=[{"tier": k} for k in tier])
    n = 60_000
    items = (rng.random((n, 16)) < 0.4).astype(np.float32)
    spent = items @ cost / 1e4
    lead = rng.normal(0, 1, n) + 0.3 * (spent - spent.mean())
    dear = items[:, tier == 4].sum(1)
    true = 1 / (1 + np.exp(-(lead - 0.2 * (dear - dear.mean()))))
    said = 1 / (1 + np.exp(-lead))
    y = (rng.random(n) < true) - said
    more = np.column_stack([lead, lead**2, *rng.normal(0, 1, (3, n)), spent])
    b, noise = by_price(
        rng.integers(0, 5, n), np.arange(n), items, y, said * (1 - said), more, world, np.zeros(32)
    )
    assert (abs(b - [0, 0, -0.2, 0, 0, 0]) < 4 * np.diag(noise) ** 0.5).all() and b[2] < -0.1


def test_an_item_counts_only_once_it_is_paid_for():
    from types import SimpleNamespace as Row

    from swarm import Real

    real = Real.__new__(Real)
    real.ids = np.array([1, 2])
    real.spent = np.array([[700, 700], [900, 3900], [4000, 4000]])  # two players, three moments
    results = [Row(total_needed=800, held=(1,)), Row(total_needed=4000, held=(1, 2))]
    held = real.held(results)
    assert held.tolist() == [[0, 0], [1, 0], [1, 1]]


def test_only_the_matches_of_the_builds_are_read(tmp_path, monkeypatch):
    """Files of an earlier patch or of lower ranks stay on disk. They must not count."""
    import arena

    monkeypatch.setattr(arena.config, "DATA", tmp_path)
    (tmp_path / "run.json").write_text('{"since": 7200, "until": 21600}')
    here = tmp_path / "matches" / "badge81-116"
    lower = tmp_path / "matches" / "badge71-80-h5"
    for folder in (here, lower):
        folder.mkdir(parents=True)
        for start in (0, 7200, 14400, 21600):
            (folder / f"{start}.parquet").write_text("")
    assert [f.name for f in arena.match_files()] == ["7200.parquet", "14400.parquet"]
    assert all(f.parent == here for f in arena.match_files())


def test_what_goes_on_the_page_never_comes_from_street_brawl():
    for name in ("values.py", "ideas.py", "followers.py", "drafts.py"):
        text = (ROOT / "simulation" / name).read_text().split('"""', 2)[2]
        assert "brawl" not in text.lower() and "judge" not in text, name


def test_the_shown_changes_are_in_at_least_two_of_the_tested_builds(tmp_path, monkeypatch):
    import swarm

    monkeypatch.setattr(swarm, "DATA", tmp_path)
    monkeypatch.setattr(swarm, "builds_from", lambda: 7)
    ids = {"A": 1, "B": 2, "C": 3, "D": 4}
    for split in ("", "_2"):
        (tmp_path / f"swarm{split}").mkdir()
        for number in (10, 11):
            found = {"builds": 7, "changes": [["D for A", 1, 1], ["B later", 1, 1]]}
            found["top"] = [[[4, [], None], [3, [], None], [2, [], None]]]
            (tmp_path / f"swarm{split}" / f"5_few_{number}.json").write_text(json.dumps(found))
    assert swarm.quarters(5, [1, 2, 3], ids) == [({4}, {1}, {(2, "later")})] * 4
    monkeypatch.setattr(swarm, "builds_from", lambda: 8)  # newer builds: those tests do not count
    with pytest.raises(SystemExit):
        swarm.quarters(5, [1, 2, 3], ids)


def test_a_changed_build_says_what_each_new_item_stands_in_for():
    from ideas import replaced

    ids = {name: k for k, name in enumerate("ABCDEF")}
    a, b, c, d, e, _ = range(6)
    swap = ["D for A", "B later"]
    assert replaced(swap, [a, b, c], [d, c, b], ids) == {d: a}
    # E takes the place of B, and then B comes back in the place of C: so E stands in for C.
    chain = ["E for B", "B for C"]
    assert replaced(chain, [a, b, c], [a, e, b], ids) == {e: c}
    again = ["D for A", "E for D"]
    assert replaced(again, [a, b, c], [e, b, c], ids) == {e: a}
    with pytest.raises(ValueError, match="do not lead"):
        replaced(swap, [a, b, c], [a, b, c], ids)
