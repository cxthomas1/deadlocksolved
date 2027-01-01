"""An optional item names the buy it replaces, and finding that leaves every build alone."""

import json

import numpy as np
import pytest
from conftest import _Here, files
from test_longgame import _order, _run
from world import CAT, INDEX, games

from deadlock_solved import cli, instead, render

ORDER = [11, 12, 14, 15, 16]


def _find(tmp_path, orders, item, path=ORDER):
    g = games(tmp_path, orders, accounts=range(len(orders)))
    return instead.check(g, np.ones(g.n, bool), _order(path)).get(item)


def test_it_names_what_buyers_go_without(tmp_path):
    # Item 5 costs as much as 14 and 15. Its buyers leave out 15.
    orders = [[11, 12, 14, 5, 16]] * 100 + [[11, 12, 14, 15, 16]] * 200
    found = _find(tmp_path, orders, 5)
    assert found["buy"] == 3 and found["costs"] == 0 and "then" not in found
    # If they leave out nothing in particular, it only says after which buy the item comes.
    orders = [[11, 12, 14, 15, 5, 16]] * 100 + [[11, 12, 14, 15, 16]] * 200
    found = _find(tmp_path, orders, 5)
    assert found["after"] == 4 and "buy" not in found
    # It says nothing if hardly anybody buys it.
    few = [[11, 12, 14, 5, 16]] * (instead.FEW - 1) + [[11, 12, 14, 15, 16]] * 200
    assert _find(tmp_path, few, 5) is None


def test_it_offers_no_part_and_nothing_the_order_has():
    path = _order([11, 14])
    assert instead.swap(path, 0, 13, CAT) is None  # made from what it would replace
    assert instead.swap(_order([13, 14]), 0, 11, CAT) is None
    assert instead.swap(path, 1, 11, CAT) is None  # owned already


def test_it_names_a_later_buy_that_players_skip(tmp_path, monkeypatch):
    # Some players buy item 5 first of all and never buy 6, far later in the order.
    order = [11, 12, 14, 15, 6]
    orders = [[5, 11, 12, 14, 15]] * 100 + [order] * 200
    path, g = _order(order), games(tmp_path, orders, accounts=range(len(orders)))
    first, far = instead.bought_by(g)
    far[:] = np.inf  # all of them went on for long enough
    k = g.index.pos[5]
    found = instead.later(first, far, path, 0, k, g.index)
    assert found == {"buy": 4, "costs": -3200, "less": 1, "after": 0}
    monkeypatch.setattr(instead, "ALIKE", 1)  # 6 costs twice as much, and nobody skips the others
    assert instead.later(first, far, path, 0, k, g.index) is None


def test_buying_early_and_skipping_later_must_be_legal():
    path = _order([11, 12, 14, 15, 6])
    assert instead.ahead(path, 1, 4, 5, CAT)
    assert not instead.ahead(path, 1, 4, 11, CAT)  # owned already
    assert not instead.ahead(_order([11, 12, 13]), 0, 2, 5, CAT)  # the part of 13 would lie idle
    assert not instead.ahead(_order([11, 12, 13]), 0, 0, 5, CAT)  # 13 would get dearer
    spent = np.cumsum([p["price"] for p in path])
    assert instead.usual_place(path, spent[1]) == 2 and instead.usual_place(path, 0) == 0


def test_it_says_what_a_missing_part_costs_later():
    found = instead.swap(_order([11, 12, 13]), 0, 1, CAT)
    assert found == {"buy": 0, "costs": 0, "then": 2, "more": CAT[11].cost}
    # What would have been sold is now the new item.
    assert instead.swap(_order([11, 12, 14], {14: 12}), 1, 1, CAT) == {"buy": 1, "costs": 0}


def test_a_swap_must_also_suit_the_long_game_buys(tmp_path):
    orders = [[11, 12, 14, 5, 16]] * 100 + [ORDER] * 200
    g = games(tmp_path, orders, accounts=range(len(orders)))

    def find(late, sell=None):
        whole = _order([*ORDER, *late], sell)
        return instead.check(g, np.ones(g.n, bool), whole[: len(ORDER)], whole[len(ORDER) :])

    assert find([])[5]["buy"] == 3
    assert 5 not in find([5])  # bought later anyway
    assert find([2], {2: 15})[5]["buy"] == 3  # what sells the old item now sells the new one
    parts = [i for i in CAT.items if 15 in CAT.ancestors(i)]
    for i in parts:  # made from the old item: the page must say that it gets dearer
        assert find([i])[5]["then"] == len(ORDER)


def test_only_the_build_itself_counts_if_it_has_enough_buyers(tmp_path):
    orders = [[11, 12, 14, 5, 16]] * 100 + [ORDER] * 200 + [[11, 12, 5, 15, 16]] * 400
    g = games(tmp_path, orders, accounts=range(len(orders)))
    mine = np.arange(g.n) < 300
    assert instead.check(g, mine, _order(ORDER))[5]["buy"] == 3
    mine = (np.arange(g.n) >= 100) & (np.arange(g.n) < 300)  # nobody of these: ask the others
    assert instead.check(g, mine, _order(ORDER))[5]["buy"] in (2, 3)


@pytest.fixture
def done(project, monkeypatch, tmp_path):
    p = project
    monkeypatch.setattr(instead, "ProcessPoolExecutor", _Here)
    _run(p)
    p.file = tmp_path / "instead.json"
    return p


def _page(p, file=None):
    return render.page_data(p.assets, p.builds, p.types, p.long, instead=file)


def test_no_build_changes_whatever_is_in_the_file(done, caplog, tmp_path):
    p = done
    folders = p.work, p.builds, p.types, p.long
    before, plain = [files(f) for f in folders], _page(p)
    data = instead.run(p.work, p.assets, p.builds, p.types, p.long, tmp_path / "none", p.file)
    assert [files(f) for f in folders] == before
    page = _page(p, p.file)
    shown = [
        s.pop("instead", None)
        for h in page["heroes"]
        for s in [*h["styles"], *h["types"].values()]
        if s.get("path")
    ]
    assert shown and None not in shown and page == plain
    for bad in (data | {"made_from": 1}, data | {"heroes": 3}, {}, [], 3):
        caplog.clear()
        p.file.write_text(json.dumps(bad))
        assert _page(p, p.file) == plain
        assert "deadlock-solved instead" in caplog.text  # never silently
    p.file.write_text("")
    assert _page(p, p.file) == plain
    # Made for other orders: left out.
    for h in data["heroes"].values():
        for x in [*h["tabs"].values(), *h["types"].values()]:
            x["for"] = [[1, []]]
    p.file.write_text(json.dumps(data))
    assert _page(p, p.file) == plain


def test_no_other_stage_uses_it():
    assert len(INDEX) == len(CAT.items)
    for file in (cli.config.ROOT / "src" / "deadlock_solved").glob("*.py"):
        if file.name not in {"instead.py", "cli.py", "render.py"}:
            assert "import instead" not in file.read_text(encoding="utf-8"), file.name
