"""Buys that come later than anybody makes them, and that finding them leaves every build alone."""

import json

import numpy as np
import pytest
from conftest import _Here, files
from test_longgame import _check, _levels, _order, _page, _run
from world import CAT, games

from deadlock_solved import cli, timing

MAGIC = 2


def _games(tmp_path, early, late, never=0):
    """Item 21 is bought second, last of all, or never, by so many players."""
    long = [11, 12, 13, 14, 15, 16]
    orders = [[11, 21, *long[1:]]] * early + [[*long, 21]] * late + [[*long, 22]] * never
    return games(tmp_path, orders, accounts=range(len(orders)))


SAVED = [11, 12, 13, 14, 15]


def _found(g, late, top=0, kind=None, saved=SAVED, sell=None):
    whole = _order([*saved, *late], sell)
    whole = [p | {"time": 100.0 * n} for n, p in enumerate(whole)]
    parts = whole[: len(saved)], whole[len(saved) :]
    return *parts, timing.check(g, np.ones(g.n, bool), *parts, top, kind)


def test_it_finds_what_players_only_buy_early(tmp_path):
    g = _games(tmp_path, early=300, late=2, never=200)
    saved, late, x = _found(g, [21, 16])
    (row,) = x["early"]
    assert (row["item"], row["without"], row["later"]) == (21, 202, 2)
    assert row["usual"] == 2400 and row["rate"] == round(302 / 502, 3)
    assert [p["item"] for p in x["path"]] == [16] and not x["stays"]
    _check(saved, x["path"])  # prices and totals are those of the shop without the item
    assert x["path"][0]["total"] == late[1]["total"] - CAT[21].cost
    assert saved[-1]["time"] <= x["path"][0]["time"] < late[1]["time"]
    assert 21 not in x["final"] and 16 in x["final"]


def test_it_leaves_alone_what_players_do_buy_late(tmp_path):
    # Most owners bought it early, but a fifth of the players without it still do.
    assert _found(_games(tmp_path, 300, 40, 160), [21, 16])[2] is None


def test_too_few_players_say_nothing(tmp_path):
    assert _found(_games(tmp_path, 300, 0, timing.ENOUGH - 1), [21, 16])[2] is None
    assert _found(_games(tmp_path, 300, 0, timing.ENOUGH), [21, 16])[2] is not None
    assert _found(_games(tmp_path, timing.OWNERS - 1, 0, 300), [21, 16])[2] is None
    # Of other builds' players nothing is counted.
    g = _games(tmp_path, 300, 0, 300)
    parts = _order([*SAVED, 21, 16])
    assert timing.check(g, np.arange(g.n) < 300, parts[:5], parts[5:], 0, None) is None


def test_an_order_that_needs_the_item_keeps_it_and_says_so(tmp_path):
    g = _games(tmp_path, 300, 0, 200)
    _, late, x = _found(g, [21, 16], top=_order([*SAVED, 21, 16])[-1]["total"])
    assert x["path"] == late and not x["early"]  # else it would end before the last level
    assert [r["item"] for r in x["stays"]] == [21]
    # A later buy is made from it: item 13 goes into 16.
    g = games(
        tmp_path, [[11, 13, 12, 14, 15, 16]] * 300 + [[12, 14, 15, 22]] * 200, accounts=range(500)
    )
    x = _found(g, [13, 16], saved=[12, 14, 15])[2]
    assert [r["item"] for r in x["stays"]] == [13] and not x["early"]
    # Spirit has to stay ahead, and it is the item that keeps it there.
    g = games(tmp_path, [[11, 14, 4, 21]] * 300 + [[14, 4, 21]] * 200, accounts=range(500))
    args = {"saved": [14], "kind": MAGIC}
    assert _found(g, [11, 4], **args)[2]["stays"][0]["item"] == 11
    assert _found(g, [11, 4], saved=[14])[2]["early"][0]["item"] == 11


def test_what_it_would_have_sold_is_kept(tmp_path):
    g = _games(tmp_path, 300, 0, 200)
    saved, _, x = _found(g, [21, 16], sell={21: 12})
    assert 12 in x["final"] and [r["item"] for r in x["early"]] == [21]
    _check(saved, x["path"])


@pytest.fixture
def done(project, monkeypatch, tmp_path):
    p = project
    monkeypatch.setattr(timing, "ProcessPoolExecutor", _Here)
    _run(p)
    p.file = tmp_path / "timing.json"
    return p


def _timed(p):
    return timing.run(p.work, p.assets, p.builds, p.types, p.long, p.file)


def test_nothing_else_changes(done):
    p = done
    before = [files(f) for f in (p.work, p.builds, p.types, p.long)]
    _timed(p)
    assert [files(f) for f in (p.work, p.builds, p.types, p.long)] == before


def _all_too_late(monkeypatch):
    row = {"without": 500, "later": 0, "usual": 0, "rate": 0.5}
    monkeypatch.setattr(timing, "look", lambda g, mine, item, spent: row | {"item": item})


def _full(p, timed=True):
    from deadlock_solved import render

    file = p.file if timed else None
    return render.page_data(p.assets, p.builds, p.types, p.long, timing=file)


def test_the_page_changes_the_long_game_buys_only(done, monkeypatch, caplog):
    p = done
    _all_too_late(monkeypatch)
    _timed(p)
    plain, page = _full(p, False), _full(p)
    changed = 0
    for a, b in zip(plain["heroes"], page["heroes"], strict=True):
        for x, y in zip(
            [*a["styles"], *a["types"].values()], [*b["styles"], *b["types"].values()], strict=True
        ):
            old, new = x.pop("longer", None), y.pop("longer", None)
            changed += old != new
            if old != new:
                extra = {"path", "final", "early"}
                assert {k: v for k, v in old.items() if k not in extra} == {
                    k: v for k, v in new.items() if k not in extra
                }
    assert changed and plain == page

    data, plain = json.loads(p.file.read_text()), _full(p, False)
    heroes = {h: {"tabs": 3, "types": []} for h in data["heroes"]}
    for bad in (data | {"made_from": 1}, data | {"heroes": 3}, data | {"heroes": heroes}, [], 3):
        caplog.clear()
        p.file.write_text(json.dumps(bad))
        assert _full(p) == plain
        assert "deadlock-solved timing" in caplog.text  # never silently
    p.file.write_text("")
    assert _full(p) == plain
    p.file.unlink()
    assert _full(p) == plain
    assert _page(p, p.types, p.long) == plain


def test_it_ignores_other_long_game_buys(done, monkeypatch):
    p = done
    _all_too_late(monkeypatch)
    data = _timed(p)
    assert _full(p) != _full(p, False)
    for h in data["heroes"].values():
        for part in h.values():
            for x in part.values():
                x["late"] = [[1, []]]
    p.file.write_text(json.dumps(data))
    assert _full(p) == _full(p, False)


def test_it_does_not_run_on_old_long_game_buys(done):
    p = done
    _levels(p)
    summary = json.loads((p.long / "summary.json").read_text())
    (p.long / "summary.json").write_text(json.dumps(summary | {"made_from": 1}))
    with pytest.raises(ValueError, match="deadlock-solved long"):
        _timed(p)


def test_a_failure_does_not_hold_the_page_back(monkeypatch):
    done = []

    def broken(_):
        raise ValueError("boom")

    monkeypatch.setitem(cli.EXTRA, broken, "the check")
    monkeypatch.setattr(cli, "QUIET", {broken})
    monkeypatch.setattr(cli.config, "make_client", lambda: None)
    monkeypatch.setitem(cli.COMMANDS, "all", (broken, lambda _: done.append("render")))
    monkeypatch.setattr("sys.argv", ["deadlock-solved", "all"])
    cli.main()  # and it does not end with an error either
    assert done == ["render"]
    monkeypatch.setitem(cli.COMMANDS, "timing", (broken,))
    monkeypatch.setattr("sys.argv", ["deadlock-solved", "timing"])
    with pytest.raises(ValueError):
        cli.main()  # asked for by name, it says what is wrong


def test_no_other_stage_uses_it():
    folder = cli.config.ROOT / "src" / "deadlock_solved"
    for file in folder.glob("*.py"):
        if file.name not in {"timing.py", "cli.py", "render.py"}:
            assert "import timing" not in file.read_text(encoding="utf-8"), file.name
