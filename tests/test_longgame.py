"""How builds go on in a long game, and that this leaves every build alone."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import files
from world import CAT, GUN, INDEX, SPIRIT, games

from deadlock_solved import build, bytype, cli, longgame, render
from deadlock_solved.economy import Step, walk
from deadlock_solved.hero import HeroGames

WEAPON, MAGIC = 0, 2
NONE = np.zeros((2, len(INDEX)))
TOP = 20_000
LAST = 12_000  # all that fits a vitality build in the small shop


def _order(items, sell=None) -> list[dict]:
    """An order as `build` saves it. sell: {item bought: item sold for it}."""
    sell = sell or {}
    steps = [Step(i, (sell[i],) if i in sell else ()) for i in items]
    return [longgame._saved(SimpleNamespace(result=r, becomes=[])) for r in walk(CAT, steps)]


def _check(saved, late):
    """The shop agrees with every step, and nothing dear or just bought is sold."""
    path = [*saved, *late]
    steps = [Step(p["item"], tuple(x["item"] for x in p["sell"])) for p in path]
    for p, r in zip(path, walk(CAT, steps), strict=True):
        assert not r.problems
        assert (p["price"], p["total"]) == (r.price, r.total_needed)
    new = {p["item"] for p in late}
    for p in late:
        for x in p["sell"]:
            assert x["item"] not in new and CAT[x["item"]].cost < CAT[p["item"]].cost


def _go_on(g: HeroGames, mine, saved, top=TOP, kind=None, theta=NONE):
    return longgame.go_on(g, np.asarray(mine), saved, top, kind, theta, NONE + 1)


def _levels(project, top=LAST):
    info = {"1": {"required_gold": 0}, "36": {"required_gold": top - longgame.START_SOULS}}
    for h in project.assets.heroes.values():
        h["level_info"] = info


def _run(project):
    p = project
    _levels(p)
    bytype.run(p.work, p.assets, p.builds, p.types)
    return longgame.run(p.work, p.assets, p.builds, p.types, p.long)


def _page(p, *folders):
    return render.page_data(p.assets, p.builds, *folders)


def _ids(late):
    return [p["item"] for p in late]


def test_the_last_level_comes_from_the_game_data():
    info = {"1": {"required_gold": 0}, "2": {"required_gold": 900}, "3": {"required_gold": 48_600}}
    heroes = {1: {"level_info": info}, 2: {}}
    assert longgame.last_level(SimpleNamespace(heroes=heroes)) == 49_200
    assert longgame.last_level(SimpleNamespace(heroes={1: {}})) == longgame.LAST_LEVEL


def test_an_order_goes_on_as_its_own_players_do(tmp_path):
    begin = [11, 12, 13, 14]
    # The build's players go on to 15 and 16; many more players of another build buy guns.
    orders = [[*begin, 15, 16]] * 80 + [begin] * 80 + [[*begin, 4, 5, 6]] * 400
    g = games(tmp_path, orders, accounts=range(560))
    late = _go_on(g, np.arange(560) < 160, _order(begin), top=13_000)
    assert _ids(late) == [15, 16]
    assert not any(p["others"] for p in late)
    _check(_order(begin), late)


def test_the_saved_order_is_replayed_as_it_is(tmp_path):
    # It sells at odd times and buys what nobody buys: that must not matter here.
    saved = _order([1, 21, 3, 4, 14, 22], {4: 21})
    g = games(tmp_path, [[1, 3, 4, 14, 5, 6]] * 200, accounts=range(200))
    before = json.dumps(saved)
    late = _go_on(g, np.ones(200, bool), saved)
    assert json.dumps(saved) == before
    assert set(_ids(late)).isdisjoint(p["item"] for p in saved)
    assert late[-1]["total"] >= TOP
    _check(saved, late)


def test_where_nobody_went_on_the_others_help(tmp_path):
    begin = [1, 2, 3]
    orders = [begin] * 60 + [[1, 2, 3, 4, 5, 6]] * 100
    g = games(tmp_path, orders, accounts=range(160))
    late = _go_on(g, np.arange(160) < 60, _order(begin), top=15_000)
    assert _ids(late) == [4, 5, 6] and all(p["others"] for p in late)
    _check(_order(begin), late)


def test_a_few_long_games_of_a_type_are_not_enough(tmp_path):
    # Three own games go on with one thing, a hundred others with another.
    orders = [[2, 3, 4, 14, 15, 21]] * 3 + [[2, 3, 4, 5, 6]] * 100
    g = games(tmp_path, orders, accounts=range(103))
    late = _go_on(g, np.arange(103) < 3, _order([2, 3, 4]), top=15_000, kind=WEAPON)
    assert _ids(late) == [5, 6] and all(p["others"] for p in late)


@pytest.mark.parametrize("kind", [None, WEAPON])
def test_it_always_gets_there_even_if_no_game_does(tmp_path, kind):
    # All games end where the order ends.
    begin = [1, 2, 3, 4]
    g = games(tmp_path, [begin] * 30 + [SPIRIT[:3]] * 5, accounts=range(35))
    late = _go_on(g, np.arange(35) < 30, _order(begin), kind=kind)
    assert late[-1]["total"] >= TOP
    _check(_order(begin), late)


def test_it_ends_when_the_shop_is_empty(tmp_path):
    g = games(tmp_path, [GUN] * 30, accounts=range(30))
    late = _go_on(g, np.ones(30, bool), _order(GUN), top=10**6)
    assert late and late[-1]["total"] < 10**6
    _check(_order(GUN), late)


def test_the_type_stays_ahead(tmp_path):
    # Everybody goes on to spirit, but the page calls it a gun build.
    begin = [1, 2, 3, 4]
    g = games(tmp_path, [[*begin, 14, 15, 16, 5, 6]] * 300, accounts=range(300))
    everyone = np.ones(300, bool)
    free = _go_on(g, everyone, _order(begin))
    assert _ids(free)[:2] == [14, 15]
    late = _go_on(g, everyone, _order(begin), kind=WEAPON)
    assert late[-1]["total"] >= TOP
    _check(_order(begin), late)
    value = bytype._by_type(INDEX)
    for n in range(1, len(late) + 1):
        held = bytype._inventory([*_order(begin), *late[:n]], np.inf)
        assert longgame._leads_with(value[[INDEX.pos[i] for i in held]].sum(0), WEAPON)


def _builder(g, saved, kind=None, shown=None):
    income = bytype._income(g)
    shown = len(saved) if shown is None else shown
    none = NONE.copy()
    return longgame.Longer(g, none, none + 1, income, kind, saved, shown, TOP, longgame.RULES[0])


def test_what_may_be_sold(tmp_path):
    g = games(tmp_path, [GUN] * 30, accounts=range(30))
    saved = _order([2, 21, 4, 14, 5])
    held = np.isin(INDEX.ids, [2, 21, 4, 14, 5])
    pos = INDEX.pos
    # Only the first four are old: the last one was added by this step.
    b = _builder(g, saved, shown=4)
    for new in (1, 3, 6, 15, 16):
        may = {int(i) for i in INDEX.ids[b._ways(held)[0][pos[new]]]}
        assert may == {i for i in (2, 21, 4, 14) if CAT[i].cost < CAT[new].cost}
    # A gun build may buy a spirit item only if a spirit item goes for it, if at all.
    b = _builder(g, _order([4, 14, 21]), kind=WEAPON)
    held = np.isin(INDEX.ids, [4, 14, 2])
    sales, fits = b._ways(held)
    assert not fits[pos[15]] and not sales[pos[15]].any()
    assert fits[pos[5]]


def test_it_never_sells_dear_or_new_things_even_if_players_do(tmp_path):
    begin = [2, 3, 11, 12, 21, 22, 4, 5, 14]
    # Players sell the dearest thing they have, and what they have only just bought.
    orders = [[*begin, 6, 15, 16]] * 300
    g = games(tmp_path, orders, accounts=range(300), sell={14: 700, 4: 1400, 5: 1300, 6: 330})
    late = _go_on(g, np.ones(300, bool), _order(begin), top=27_000)
    assert sum(len(p["sell"]) for p in late) >= 2
    _check(_order(begin), late)


def test_open_slots_never_go_down(tmp_path):
    # The first players had more slots than those who go on. The builder keeps the slots it
    # has seen, so this step must count with them, or gun loses its lead unnoticed.
    begin = [2, 4, 5, 11, 12, 14, 21, 22, 23]
    orders = [[*begin, 3]] * 180 + [[*begin, 3, 15]] * 120
    g = games(tmp_path, orders, accounts=range(300))
    g.b_walkers[:] = np.where(g.b_player < 180, 2, 1)
    late = _go_on(g, np.ones(300, bool), _order(begin), top=22_000, kind=WEAPON)
    value = bytype._by_type(INDEX)
    for n in range(1, len(late) + 1):
        held = bytype._inventory([*_order(begin), *late[:n]], np.inf)
        assert longgame._leads_with(value[[INDEX.pos[i] for i in held]].sum(0), WEAPON)


def test_each_pass_of_the_builder_starts_with_the_same_slots(tmp_path):
    g = games(tmp_path, [GUN] * 30, accounts=range(30))
    b = _builder(g, _order([1, 2]))
    b.cap, b.floor = 0, 12  # left over from the pass before
    b._neighbours(np.zeros(len(INDEX), bool), 0)
    assert (b.cap, b.floor) == (TOP, 9)


def test_it_does_not_buy_what_owners_have_long_sold(tmp_path):
    # Everybody starts with 1 and sells it: no reason to buy it at the end of the game.
    begin = [2, 4]
    g = games(tmp_path, [[1, 2, 4]] * 60, accounts=range(60), sell={1: 100})
    late = _go_on(g, np.ones(60, bool), _order(begin), top=8_000)
    assert late and 1 not in _ids(late)


def test_numbers_come_from_the_builds_own_games_if_there_are_enough(tmp_path):
    begin = [2, 3, 4]
    orders = [[*begin, 5, 6]] * 60 + [[*begin, 6, 5]] * 200 + [begin] * 40
    g = games(tmp_path, orders, accounts=range(300))
    mine = np.arange(300) < 60
    for kind in (None, WEAPON):
        late = longgame._page(g, mine, _order(begin), 15_000, kind, NONE, NONE + 1)
        assert all(p["games"] == 60 and not p["others"] for p in late["path"])
        assert not late["short"]
        # 60 games are few for a type: others helped to choose, and the page gives both numbers.
        assert ["asked" in p for p in late["path"]] == [kind == WEAPON] * len(late["path"])
        assert all(p["asked"]["games"] == 260 for p in late["path"] if "asked" in p)
    # With 19 games of its own there is only the number of all that went on with the type.
    few = np.arange(300) < 19
    late = longgame._page(g, few, _order(begin), 15_000, WEAPON, NONE, NONE + 1)
    assert all(p["others"] and p["games"] == 260 and "asked" not in p for p in late["path"])
    assert late["others"] and late["went_on"]


def test_the_page_can_tell_if_nobody_got_that_far(tmp_path):
    begin = [2, 3, 4]
    g = games(tmp_path, [[*begin, 5]] * 60, accounts=range(60))
    late = longgame._page(g, np.ones(60, bool), _order(begin), 60_000, WEAPON, NONE, NONE + 1)
    assert late["short"] and late["others"] and late["level"] < 60_000
    assert late["reach"] == 0
    # Fewer than 40 went on with spirit items, so all games were asked and not only those.
    late = longgame._page(g, np.ones(60, bool), _order(begin), 60_000, MAGIC, NONE, NONE + 1)
    assert not late["went_on"]


def test_it_says_what_most_owners_make_of_an_item(tmp_path, monkeypatch):
    whole = next(i for i in CAT.items if CAT.ancestors(i))
    part = next(iter(CAT.ancestors(whole)))
    g = games(tmp_path, [[2, 4, 5]] * 60, accounts=range(60))
    step = {"price": 800, "total": 0, "sell": [], "from": [], "others": False}
    first = step | {"item": part, "becomes": [(INDEX.pos[whole], 0.6)]}
    then = step | {"item": whole, "becomes": []}
    for late, told in (([first], [{"item": whole, "share": 0.6}]), ([first, then], [])):
        monkeypatch.setattr(longgame, "go_on", lambda *a, late=late: late)
        page = longgame._page(g, np.ones(60, bool), _order([2]), 2_000, None, NONE, NONE + 1)
        assert page["path"][0]["becomes"] == told  # not if this very order does it later


def test_times_never_run_back(tmp_path):
    begin = [2, 3, 4]
    g = games(tmp_path, [[*begin, 5, 6]] * 60, accounts=range(60))
    saved = _order(begin)
    saved[-1]["time"] = 9_999
    late = longgame._page(g, np.ones(60, bool), saved, 15_000, None, NONE, NONE + 1)
    assert [p["time"] for p in late["path"]] == [9_999] * 2


def test_an_upgrade_replaces_its_parts_when_the_type_is_checked(tmp_path):
    """What else players hold: a part we have must not be counted next to its upgrade."""
    whole = next(i for i in CAT.items if CAT.ancestors(i) and CAT[i].slot == "spirit")
    part = next(iter(CAT.ancestors(whole)))
    begin = [2, 4, part]
    g = games(tmp_path, [[*begin, 5, whole]] * 60, accounts=range(60))
    seen, leads = [], longgame._leads_with
    late = [{"item": 5, "price": CAT[5].cost, "total": 0, "sell": [], "from": [], "becomes": []}]
    with pytest.MonkeyPatch.context() as m:
        m.setattr(longgame, "go_on", lambda *a: [p | {"others": False} for p in late])
        m.setattr(longgame, "_leads_with", lambda v, k: seen.append(tuple(v)) or leads(v, k))
        longgame._page(g, np.ones(60, bool), _order(begin), 1_000, WEAPON, NONE, NONE + 1)
    value = bytype._by_type(INDEX)
    worth = [tuple(value[[INDEX.pos[i] for i in x]].sum(0)) for x in ((2, 4, 5), (2, 4, 5, part))]
    more = value[INDEX.pos[whole]]
    assert tuple(worth[0] + more) in seen and tuple(worth[1] + more) not in seen


def test_the_last_resort_keeps_the_type_ahead(tmp_path):
    begin = [2, 4, 5, 14, 21, 22]
    g = games(tmp_path, [[*begin, 15]] * 60, accounts=range(60), sell={2: 100})
    step = longgame._most_owned(g, np.ones(60, bool), _order(begin), len(begin), WEAPON)
    assert step["item"] == 15 and step["sell"][0]["item"] in (21, 22)


def test_the_last_resort_buys_what_players_end_with_and_not_its_parts(tmp_path):
    whole = next(i for i in CAT.items if CAT.ancestors(i))
    part = next(iter(CAT.ancestors(whole)))
    begin = [i for i in (2, 4, 14) if i not in (whole, part)][:2]
    g = games(tmp_path, [[*begin, part, whole]] * 60, accounts=range(60))
    step = longgame._most_owned(g, np.ones(60, bool), _order(begin), len(begin), None)
    assert step["item"] == whole


def test_with_full_slots_it_sells_something_old_and_cheap(tmp_path):
    # Nine slots, all in use.
    begin = [2, 3, 11, 12, 21, 22, 4, 5, 14]
    orders = [[*begin, 6, 16]] * 300
    g = games(tmp_path, orders, accounts=range(300), sell={2: 1500, 12: 1500, 21: 3000})
    late = _go_on(g, np.ones(300, bool), _order(begin), top=26_000)
    assert _ids(late)[0] == 6
    assert any(p["sell"] for p in late)
    _check(_order(begin), late)


def test_nothing_below_changes(project):
    """The promise to the owner: the builds and types are only read."""
    p = project
    _levels(p)
    bytype.run(p.work, p.assets, p.builds, p.types)
    before = [files(x) for x in (p.work, p.builds, p.types)]
    page = _page(p, p.types)
    longgame.run(p.work, p.assets, p.builds, p.types, p.long)
    assert [files(x) for x in (p.work, p.builds, p.types)] == before
    more = _page(p, p.types, p.long)
    assert more.pop("long")["top"] == LAST
    late = 0
    for h in more["heroes"]:
        for s in [*h["styles"], *h["types"].values()]:
            late += s.pop("longer", None) is not None
    assert late and more == page


def test_the_other_stages_do_not_know_about_it():
    folder = Path(build.__file__).parent
    for file in folder.glob("*.py"):
        if file.name not in {"longgame.py", "timing.py", "instead.py", "cli.py", "render.py"}:
            assert "longgame" not in file.read_text() and "data/long" not in file.read_text()


def test_every_build_goes_on_to_the_last_level(project):
    p = project
    facts = _run(p)
    assert 0 <= facts["reach"] <= 1
    page = _page(p, p.types, p.long)
    seen = steps = 0
    for h in page["heroes"]:
        for s in [*h["styles"], *h.get("types", {}).values()]:
            if not s.get("path"):
                assert "longer" not in s
                continue
            seen += 1
            assert [*s["path"], *s["longer"]["path"]][-1]["total"] >= LAST
            _check(s["path"], s["longer"]["path"])
            steps += len(s["longer"]["path"])
            for x in s["longer"]["path"]:
                assert 0 <= x["rate"] <= 1 and x["games"] > 0
    assert seen >= 6 and steps
    assert "NaN" not in json.dumps([json.loads(f.read_text()) for f in p.long.glob("*.json")])


def test_the_page_ignores_what_belongs_to_other_builds(project):
    p = project
    _run(p)
    # Another order for one build: only that one goes without.
    row = json.loads((p.long / "1.json").read_text())
    row["tabs"]["0"]["after"][-1][1].append(2)  # not even another item: just another sale
    (p.long / "1.json").write_text(json.dumps(row))
    h = next(h for h in _page(p, p.types, p.long)["heroes"] if h["id"] == 1)
    assert "longer" not in h["styles"][0] and all(
        "longer" in x for x in h["types"].values() if "path" in x
    )
    # Older builds: nothing is shown. The same for a file cut in half.
    good = (p.long / "summary.json").read_text()
    for bad in (json.dumps(json.loads(good) | {"made_from": 1}), good[: len(good) // 2]):
        (p.long / "summary.json").write_text(bad)
        assert _page(p, p.types, p.long) == _page(p, p.types)


def test_it_works_without_the_types(project):
    p = project
    _levels(p)
    longgame.run(p.work, p.assets, p.builds, p.types, p.long)
    h = next(h for h in _page(p, p.types, p.long)["heroes"] if h["id"] == 1)
    assert "longer" in h["styles"][0] and "types" not in h


def test_a_style_uses_its_own_numbers(project, monkeypatch):
    p = project
    _levels(p)
    seen, page = [], longgame._page

    def spy(g, mine, saved, top, kind, theta, sd):
        seen.append((mine.sum(), theta, sd))
        return page(g, mine, saved, top, kind, theta, sd)

    monkeypatch.setattr(longgame, "_page", spy)
    whole = bytype._effects  # a swap of the hero-wide numbers must not reach a style
    monkeypatch.setattr(bytype, "_effects", lambda h: whole(3 - h))
    longgame.run(p.work, p.assets, p.builds, p.types, p.long)
    checked = 0
    for f in p.builds.glob("[0-9]*.json"):
        for s in json.loads(f.read_text())["styles"]:
            for row in [*s.get("path", []), *s.get("situational", [])]:
                theta, sd = next((a, b) for n, a, b in seen if n == s["games"])
                k, e = INDEX.pos[row["item"]], row["effect"]
                ours = [(round(float(theta[i, k]), 2), round(float(sd[i, k]), 2)) for i in (0, 1)]
                assert (e["mean"], e["sd"]) in ours
                checked += 1
    assert checked


def test_a_late_part_of_any_shape_cannot_hurt_the_builds(project, caplog):
    p = project
    _run(p)
    plain = _page(p, p.types)
    for bad in ("[]", "null", "{}", '{"tabs": {}}', '{"tabs": {"0": 3}, "types": []}'):
        (p.long / "1.json").write_text(bad)
        page = _page(p, p.types, p.long)
        h, same = (next(h for h in x["heroes"] if h["id"] == 1) for x in (page, plain))
        assert h == same
        assert "without their long part" in caplog.text  # never silently
        caplog.clear()
    for bad in ("[]", "null", "3"):
        (p.long / "summary.json").write_text(bad)
        assert _page(p, p.types, p.long) == plain


def test_all_runs_every_step_in_order_and_can_do_without_the_extra_ones(monkeypatch, tmp_path):
    order = (cli.fetch_all, cli.build_all, cli.types_all, cli.long_all)
    order += (cli.timing_all, cli.lane_all, cli.instead_all)
    assert cli.COMMANDS["all"] == (*order, cli.brawl_all, cli.render_all)
    assert set(cli.EXTRA) == {*order[2:], cli.brawl_all}
    # It writes to a folder of its own.
    assert len({cli.WORK, cli.BUILDS, cli.TYPES, cli.LONG, cli.LANE, cli.BRAWL}) == 6
    for name in ("WORK", "BUILDS"):
        monkeypatch.setattr(cli, name, tmp_path)
    for name in ("summary.json", "effects.pkl"):
        (tmp_path / name).write_text("")
    calls = []
    monkeypatch.setattr("deadlock_solved.assets.load", lambda _: "assets")
    monkeypatch.setattr(longgame, "run", lambda *a: calls.append(a))
    cli.long_all(None)
    assert calls == [(tmp_path, "assets", tmp_path, cli.TYPES, cli.LONG)]
    monkeypatch.setattr(render, "render", lambda *a: calls.append(a))
    cli.render_all(None)
    assert calls[1] == (
        None,
        "assets",
        tmp_path,
        cli.config.SITE,
        cli.TYPES,
        cli.LONG,
        cli.BRAWL,
        cli.WORTH,
        cli.LANE,
        cli.TIMING,
        cli.INSTEAD,
    )


def test_the_page_is_made_even_if_this_fails(monkeypatch):
    done = []

    def broken(_):
        raise ValueError("boom")

    steps = (lambda _: done.append("types"), broken, lambda _: done.append("render"))
    monkeypatch.setitem(cli.EXTRA, broken, "the long game")
    monkeypatch.setitem(cli.COMMANDS, "all", steps)
    monkeypatch.setattr(cli.config, "make_client", lambda: None)
    monkeypatch.setattr("sys.argv", ["deadlock-solved", "all"])
    with pytest.raises(SystemExit, match="without the long game"):
        cli.main()
    assert done == ["types", "render"]
