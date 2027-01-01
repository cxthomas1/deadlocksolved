"""Lane healing: the right items, the right question to the API, and no harm to the builds."""

from __future__ import annotations

import json
from types import SimpleNamespace

from conftest import files

from deadlock_solved import config, lane, render
from deadlock_solved.economy import Catalog, Item

DAY = 86400


def _shop():
    """Item 5 is built from item 1."""
    rows = [
        (1, 800, 1, "vitality", ()),
        (2, 800, 1, "weapon", ()),
        (3, 1600, 2, "weapon", ()),
        (4, 1600, 2, "vitality", ()),
        (5, 3200, 3, "vitality", (1,)),
        (6, 800, 1, "vitality", ()),
    ]
    return Catalog(
        Item(i, f"Item {i}", cost, tier, slot, parts, False, False, False)
        for i, cost, tier, slot, parts in rows
    )


def _props(**values):
    return {"properties": {k: {"value": v} for k, v in values.items()}}


def test_healing_items_are_found_by_what_they_do():
    raw = {
        1: _props(BonusHealthRegen="2.5"),
        2: _props(HealFromHero="50"),
        3: _props(BulletLifestealPercent="16"),  # a side effect on a weapon item
        4: _props(BulletLifestealPercent="15"),  # costs 1,600: no quick buy
        5: _props(BonusHealthRegen="6"),  # too dear for the lane
        6: _props(OutOfCombatHealthRegen="2", Regeneration="0") | {"name": "Boots"},
    }
    assert lane.healing_items(SimpleNamespace(catalog=_shop(), items=raw)) == [1, 2]
    for odd in (
        {},
        {1: {}},
        {1: {"properties": None}},
        {1: {"properties": {"Regeneration": None}}},
    ):
        assert lane.healing_items(SimpleNamespace(catalog=_shop(), items=odd)) == []


def _step(item, time):
    return {"item": item, "time": time}


def _row(item, share):
    return {"item": item, "share": share, "n": 10, "time": 100.0}


GOOD, BAD = ({"mean": m, "low": m - 0.3, "high": m + 0.3, "n": 9} for m in (0.9, -0.8))


def test_options_are_common_not_in_the_build_and_not_clearly_bad():
    def ask(rows, worth, path=()):
        found = lane.options(list(path), {"games": 1000, "rows": rows}, {1, 2, 4}, worth, _shop())
        return found["own"], [r["item"] for r in found["options"]], found["options"]

    rows = [_row(1, 0.2), _row(4, 0.15), _row(2, 0.1)]
    # The two most bought ones, the better one first.
    assert ask(rows, {1: BAD, 4: GOOD})[1] == [4, 1]
    # Bought by some, but its buyers clearly win less.
    assert ask([_row(1, 0.08), _row(2, 0.05)], {1: BAD, 2: GOOD})[1] == [2]
    # What the build has already is named, not offered again. Later than the lane is no lane item.
    own, items, _ = ask(rows, {}, [_step(3, 60.0), _step(1, 300.0), _step(4, 900.0)])
    assert own == [1] and items == [2]
    assert ask(rows, {}, [_step(5, None)])[2][0]["into"] == 0
    # Hardly anybody buys any: the most bought one, marked.
    found = ask([_row(2, 0.02), _row(4, 0.01)], {2: GOOD})[2]
    assert [r["item"] for r in found] == [2] and found[0]["few"]
    assert ask([], {})[1] == []


def _client(asked):
    def get_json(url, params):
        asked.append((url, params))
        if url.endswith("item-stats"):
            row = {"avg_buy_time_s": 120.0}
            return [
                row | {"bucket": 1, "item_id": 11, "matches": 400},
                row | {"bucket": 1, "item_id": 12, "matches": 2},  # too rare to keep
                row | {"bucket": 1, "item_id": 21, "matches": 900},  # no healing item
            ]
        return [{"item_id": 11, "wpa": 0.5, "wpa_low": 0.1, "wpa_high": 0.9, "purchases": 70}]

    return SimpleNamespace(get_json=get_json)


def test_it_keeps_the_data_rules_and_never_changes_a_build(project, tmp_path, monkeypatch, caplog):
    p = project
    monkeypatch.setattr(lane, "healing_items", lambda _: [11, 12])
    before, plain = files(p.builds), render.page_data(p.assets, p.builds)
    out, asked = tmp_path / "lane.json", []
    lane.run(_client(asked), p.assets, p.builds, out)
    assert files(p.builds) == before

    (_, stats), (_, worth) = asked
    assert stats["match_mode"] == config.MATCH_MODE and stats["game_mode"] == config.GAME_MODE
    assert stats["min_average_badge"] == worth["min_average_badge"] == config.MIN_BADGE
    assert (stats["min_unix_timestamp"], stats["max_unix_timestamp"]) == (0, 10**6)
    # Whole days only: none from before the patch, none after the last match.
    assert worth["min_unix_timestamp"] == 0 and worth["max_unix_timestamp"] == 10 * DAY

    page = render.page_data(p.assets, p.builds, healing=out)
    shown = [s.pop("healing") for h in page["heroes"] for s in h["styles"] if "healing" in s]
    assert shown and page == plain  # nothing but the new part is different
    assert all(r["item"] == 11 for x in shown for r in x["options"])

    caplog.clear()
    data = json.loads(out.read_text())
    for bad in (data | {"made_from": 1}, data | {"heroes": 3}, data | {"worth": {"11": 3}}, [], 3):
        out.write_text(json.dumps(bad))
        assert render.page_data(p.assets, p.builds, healing=out) == plain
        assert "deadlock-solved lane" in caplog.text  # never silently
        caplog.clear()
    out.write_text("")
    assert render.page_data(p.assets, p.builds, healing=out) == plain
    assert render.page_data(p.assets, p.builds, healing=tmp_path / "none.json") == plain


def test_a_patch_of_today_has_no_whole_day_yet():
    def never(*_):
        raise AssertionError("asked for matches from before the patch")

    assert lane._worth(SimpleNamespace(get_json=never), [1], 5 * DAY + 100, 6 * DAY + 100) == {}


def test_no_other_stage_uses_it():
    folder = lane.config.ROOT / "src" / "deadlock_solved"
    for file in folder.glob("*.py"):
        if file.name not in {"lane.py", "cli.py", "render.py"}:
            assert "import lane" not in file.read_text(encoding="utf-8"), file.name
