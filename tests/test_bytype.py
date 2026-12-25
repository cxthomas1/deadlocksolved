"""The gun, vitality and spirit builds, and that they leave the original builds alone."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from world import CAT, GUN, INDEX, SPIRIT, games

from deadlock_solved import build, bytype, cli, render
from deadlock_solved.assets import Assets
from deadlock_solved.http import ApiError

WEAPON, VITALITY, SPIRITS = range(3)
SIGNATURE = (1, 2, 3, 4)


@pytest.fixture(autouse=True)
def small_shop(monkeypatch):
    """The made-up shop is too small for 20,000 souls."""
    monkeypatch.setattr(bytype, "MARK", 8000)


def _solve(g, kind):
    types, share = bytype.label(g)
    none = np.zeros((2, len(INDEX)))
    return bytype.solve(g, kind, none, none + 1, types, share)


def _bought(found):
    return [int(INDEX.ids[s.item]) for s in found["order"].steps]


def _spent(found):
    return list(found["order"].steps[-1].result.spent.values())  # weapon, vitality, spirit


def _leads(found, kind):
    order = found["order"]
    stages = bytype._stages(order.steps, INDEX)
    return bytype._weak_spot(stages, order.b.final_median, kind, INDEX) is None


def test_a_game_has_the_type_that_clearly_leads(tmp_path):
    g = games(tmp_path, [GUN, SPIRIT, [1, 11, 4, 14, 5, 15], GUN[:2]], accounts=range(4))
    types, share = bytype.label(g)
    assert types.tolist() == [0, 2, 3, -1]  # the last one ended too early to tell
    assert share[0].tolist() == [1, 0, 0]


def test_no_player_counts_for_more_than_a_fifth():
    account = np.array([7] * 40 + list(range(100, 120)))
    w = bytype._fair_weights(account, np.ones(len(account)))
    assert w[:40].sum() / w.sum() == pytest.approx(0.2, abs=0.01)
    assert np.ptp(w[40:]) == 0
    assert np.ptp(bytype._fair_weights(np.arange(30), np.ones(30))) == 0
    # Also when some games were given more weight than others.
    vote = np.where(np.arange(len(account)) < 10, 3.0, 1.0)
    w = bytype._fair_weights(account, vote)
    assert w[:40].sum() / w.sum() == pytest.approx(0.2, abs=0.01)
    # With five players or fewer, each simply counts the same.
    w = bytype._fair_weights(np.array([1, 1, 1, 2]), np.ones(4))
    assert w[:3].sum() == pytest.approx(w[3])


def test_repeating_a_game_changes_nothing_in_it(tmp_path):
    g = games(tmp_path, [GUN, SPIRIT, GUN[::-1]], accounts=range(3), sell={2: 500})
    again = bytype._repeat(g, np.array([2, 0, 1]))
    assert again.n == 3
    assert again.account.tolist() == [0, 0, 2]
    for copy, original in enumerate([0, 0, 2]):
        a, b = again.b_player == copy, g.b_player == original
        for k in ("b_item", "b_t", "b_gone", "b_merged"):
            assert (getattr(again, k)[a] == getattr(g, k)[b]).all()
        assert (again.a_id[again.a_player == copy] == g.a_id[g.a_player == original]).all()
    again._add_prices()
    assert (again.bought_at == g.bought_at[[0, 0, 2]]).all()


def test_a_rare_type_gets_its_own_order(tmp_path):
    magic = [11, 12, 14, 15, 13, 16]
    orders = [magic] * 900 + [GUN] * 30
    g = games(tmp_path, orders, accounts=range(len(orders)))
    gun, spirit = _solve(g, WEAPON), _solve(g, SPIRITS)
    assert _bought(gun) == GUN and gun["games"].n == 30 and not gun["added"]
    assert {similar for similar, *_ in gun["like"]} == {30}  # real games, not the repeats
    assert _bought(spirit) == [i for i in magic if i != 13]  # everyone turns 13 into 16


def test_even_a_type_that_nobody_plays_gets_a_build(tmp_path):
    rng = np.random.default_rng(3)
    lean = [11, 1, 14, 4, 2, 5, 21]  # even at the mark, weapon only later
    orders = [SPIRIT] * 300 + [lean] * 40 + [GUN] * 2
    g = games(tmp_path, orders, accounts=rng.integers(0, 200, len(orders)))
    found = _solve(g, WEAPON)
    assert found["games"].n == 60 and found["added"] == 58
    assert _leads(found, WEAPON)
    spent = _spent(found)
    assert spent[WEAPON] == max(spent)


def test_an_off_type_item_goes_when_it_would_take_the_lead(tmp_path):
    # Weapon leads at the mark, but then everyone adds a pile of spirit items.
    late = [1, 2, 4, 5, 11, 12, 14, 15, 16]
    also = [1, 2, 4, 5, 6, 11, 12, 21]
    orders = [late] * 260 + [also] * 240
    g = games(tmp_path, orders, accounts=range(500))
    found = _solve(g, WEAPON)
    assert _leads(found, WEAPON) and found["order"].removed
    removed = {int(INDEX.ids[k]) for k in found["order"].removed}
    assert removed <= set(SPIRIT) | {21, 22, 23}
    assert not removed & set(_bought(found))


def test_an_item_that_was_not_in_the_way_is_put_back(tmp_path):
    g = games(tmp_path, [[1, 11, 2, 4, 5, 6]] * 300, accounts=range(300))
    types, share = bytype.label(g)
    none = np.zeros((2, len(INDEX)))
    pool, _, _ = bytype.games_of_type(g, WEAPON, types, share)
    rate = (pool.bought_at < bytype.NEVER).mean(0)
    make = lambda q: bytype.TypeBuilder(q, none, none + 1, bytype._income(g))
    charm = INDEX.pos[11]
    before, _ = bytype._grow(bytype._without(pool, [charm]), [charm], WEAPON, make)
    assert charm not in {s.item for s in before.steps}
    after = bytype._put_back(before, pool, WEAPON, rate, make)
    assert charm in {s.item for s in after.steps} and not after.removed


def test_an_order_that_players_do_not_finish_goes_on_with_the_type(tmp_path):
    # The gun games end early. Others who start the same go on, some with weapon items.
    begin = [1, 2, 4]
    orders = [begin] * 60 + [[*begin, 11, 14, 5, 15, 3]] * 300 + [SPIRIT] * 300
    g = games(tmp_path, orders, accounts=range(len(orders)))
    types, share = bytype.label(g)
    none = np.zeros((2, len(INDEX)))
    income = bytype._income(g)
    pool = g.subset(np.arange(g.n) < 60)
    start, _ = bytype._grow(pool, [], None, lambda q: bytype.TypeBuilder(q, none, none + 1, income))
    assert [int(INDEX.ids[s.item]) for s in start.steps] == begin
    more = bytype._go_on(g, start, WEAPON, none, none + 1, income, types, share)
    bought = [int(INDEX.ids[s.item]) for s in more.steps]
    assert bought[:3] == begin and len(bought) > 3
    assert all(INDEX.slot[INDEX.pos[i]] == WEAPON for i in bought[3:])


def test_the_type_must_lead_where_an_order_ends():
    end = 16_000
    stages = [(800, [INDEX.pos[1]]), (1600, [INDEX.pos[1], INDEX.pos[11]])]
    assert bytype._weak_spot(stages[:1], end, WEAPON, INDEX) is None
    assert bytype._weak_spot(stages, end, WEAPON, INDEX) == stages[1][1]  # a tie at its end


def test_the_type_leads_from_when_it_is_never_behind_again():
    def step(total, weapon, vitality):
        spent = {"weapon": weapon, "vitality": vitality, "spirit": 0}
        return SimpleNamespace(result=SimpleNamespace(total_needed=total, spent=spent))

    ahead, tie, behind = (1600, 800), (1600, 1600), (800, 1600)
    rows = [step(100 * i, *x) for i, x in enumerate([behind, ahead, tie, ahead], 1)]
    assert bytype._leads_from(rows, WEAPON) == 200  # a tie in between changes nothing
    assert bytype._leads_from([*rows, step(500, *behind), step(600, *ahead)], WEAPON) == 600
    assert bytype._leads_from([step(100, *tie)], WEAPON) is None


def test_the_ability_order_is_complete_even_from_a_few_games(tmp_path):
    g = games(tmp_path, [GUN] * 12, accounts=range(12))
    order = bytype._abilities(g, SIGNATURE)
    assert len(order["steps"]) == 16
    assert order["games"] <= 12 and all(x["n"] <= 12 for x in order["steps"])


def test_without_an_item_later_purchases_move_up(tmp_path):
    g = games(tmp_path, [[1, 11, 4]], accounts=[0])
    left = bytype._without(g, [INDEX.pos[11]])
    assert INDEX.ids[left.b_item].tolist() == [1, 4]
    assert left.b_spent.tolist() == [800, 4000]
    assert g.b_spent.tolist() == [800, 1600, 4800]  # the original games stay as they were
    late = bytype._without(g, [INDEX.pos[1], INDEX.pos[11]], since=1000)
    assert INDEX.ids[late.b_item].tolist() == [1, 4]  # only what was bought after that


def test_without_an_upgrade_its_component_is_kept(tmp_path):
    up = next(u for u in GUN + SPIRIT if INDEX.contains[INDEX.pos[u]].any())
    part = int(INDEX.ids[np.flatnonzero(INDEX.contains[INDEX.pos[up]])[0]])
    g = games(tmp_path, [[part, up]], accounts=[0])
    assert g.b_merged.tolist() == [True, False]
    left = bytype._without(g, [INDEX.pos[up]])
    assert INDEX.ids[left.b_item].tolist() == [part]
    assert not left.b_merged.any() and left.b_gone.tolist() == [bytype.NEVER]


def _style(name, items, confidence="high", end=16_000, **effect):
    total, path = 0, []
    for i in items:
        parts = [c for c in CAT.ancestors(i) if c in items]
        total += CAT[i].cost - sum(CAT[c].cost for c in parts)
        path.append({"item": i, "total": total, "sell": [], "from": parts})
    out = {"name": name, "path": path, "typical_end": end, "confidence": confidence}
    return out | ({"over_popular": {"effect": effect}} if effect else {})


def test_an_existing_full_build_of_the_type_is_used():
    spirit, gun = _style("Spirit", SPIRIT), _style("Gun", GUN)
    named = _style("Gun: Thing", GUN)
    assert bytype._tab_of_type([spirit, gun], 0, WEAPON, INDEX) == 1
    assert bytype._tab_of_type([spirit, gun, named], 2, WEAPON, INDEX) == 2  # recommended first
    assert bytype._tab_of_type([spirit, gun], 0, VITALITY, INDEX) is None
    assert bytype._tab_of_type([_style("Gun", GUN, "low")], 0, WEAPON, INDEX) is None
    assert bytype._tab_of_type([_style("Gun", GUN, end=30_000)], 0, WEAPON, INDEX) is None
    assert bytype._tab_of_type([{"confidence": "not enough data"}], 0, WEAPON, INDEX) is None
    # A gun button never opens something the page calls a hybrid.
    assert bytype._tab_of_type([_style("Hybrid", GUN)], 0, WEAPON, INDEX) is None


def test_of_two_builds_of_a_type_the_clearly_better_one_is_used():
    first = _style("Gun", GUN)
    better = _style("Gun: B", GUN, mean=3.4, verdict="clearly helps")
    maybe = _style("Gun: C", GUN, mean=5.0, verdict="leans good")
    worse = _style("Gun: D", GUN, mean=-3.0, verdict="clearly worse")
    spirit = _style("Spirit", SPIRIT)
    assert bytype._tab_of_type([first, maybe, better], 0, WEAPON, INDEX) == 0
    assert bytype._tab_of_type([spirit, first, maybe, better], 0, WEAPON, INDEX) == 3
    assert bytype._tab_of_type([spirit, first, maybe], 0, WEAPON, INDEX) == 1
    assert bytype._tab_of_type([spirit, worse, maybe], 0, WEAPON, INDEX) == 2


class _Here:
    """Stands in for the process pool: same calls, this process."""

    def __init__(self, workers, context, init, args):
        init(*args)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    map = staticmethod(map)


def _no_api(*_):
    raise ApiError(500, "", "")


def _files(folder):
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir())}


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A whole made-up run of `build`: one big hero and one with too few games to recommend."""
    for module in (build, bytype):
        monkeypatch.setattr(module, "ProcessPoolExecutor", _Here)
    work = tmp_path / "work"
    work.mkdir()
    rng = np.random.default_rng(5)
    for hid, size in ((1, 1500), (2, 300)):
        orders = [list(SPIRIT) for _ in range(size - 40)] + [list(GUN) for _ in range(40)]
        for o in orders:
            if rng.random() < 0.3:
                o.insert(int(rng.integers(2, 6)), int(rng.choice([21, 22])))
        games(tmp_path, orders, accounts=rng.integers(0, size // 3, size), seed=hid)
        (tmp_path / "hero.npz").rename(work / f"{hid}.npz")
    heroes = {h: {"id": h, "name": f"Hero {h}"} for h in (1, 2)}
    spells = {a: {"name": f"Spell {a}"} for a in SIGNATURE}
    assets = Assets(CAT, frozenset(), {}, spells, heroes, dict.fromkeys(heroes, SIGNATURE))
    facts = {"first_match": 0, "last_match": 10**6, "win_model": []}
    build.run(work, assets, facts, SimpleNamespace(get_json=_no_api), tmp_path / "builds")
    return SimpleNamespace(
        work=work, assets=assets, facts=facts, builds=tmp_path / "builds", types=tmp_path / "types"
    )


def test_the_original_builds_never_change(project):
    """The promise to the owner: this step sits on top and changes nothing below it."""
    p = project
    work, builds = _files(p.work), _files(p.builds)
    page = render.page_data(p.assets, p.builds)
    bytype.run(p.work, p.assets, p.builds, p.types)
    assert _files(p.work) == work
    assert _files(p.builds) == builds

    # The page shows the same originals; everything new sits under keys of its own.
    more = render.page_data(p.assets, p.builds, p.types)
    assert more.pop("types")
    assert all(h.pop("types") for h in more["heroes"])
    assert more == page

    # Building again afterwards gives the same builds too.
    again = p.builds.with_name("again")
    (p.work / "effects.pkl").unlink()
    build.run(p.work, p.assets, p.facts, SimpleNamespace(get_json=_no_api), again)
    for name in ("1.json", "2.json"):
        assert (again / name).read_bytes() == builds[name]


def test_the_original_code_does_not_know_about_types():
    folder = Path(build.__file__).parent
    top = {"bytype.py", "cli.py", "render.py"}
    for file in folder.glob("*.py"):
        text = "" if file.name in top else file.read_text()
        assert "bytype" not in text and "data/types" not in text


def test_every_hero_gets_every_build(project):
    p = project
    bytype.run(p.work, p.assets, p.builds, p.types)
    big, small = (json.loads((p.types / f"{h}.json").read_text()) for h in (1, 2))
    assert set(big) == {"gun", "vitality", "spirit"}
    # The small hero has no recommended build, so it gets a solved one here.
    assert not json.loads((p.builds / "2.json").read_text())["styles"][0].get("path")
    assert set(small) == {"gun", "vitality", "spirit", "solved"}
    assert [s["item"] for s in small["gun"]["path"]] == GUN
    assert small["gun"]["games"] == 40
    assert small["solved"]["path"][0]["item"] in SPIRIT
    text = json.dumps([big, small])
    assert "confidence" not in text and "NaN" not in text


def test_the_page_ignores_types_made_from_other_builds(project):
    p = project
    bytype.run(p.work, p.assets, p.builds, p.types)
    summary = json.loads((p.builds / "summary.json").read_text())
    summary["built_at"] += 1
    (p.builds / "summary.json").write_text(json.dumps(summary))
    data = render.page_data(p.assets, p.builds, p.types)
    assert "types" not in data and not any("types" in h for h in data["heroes"])


def test_the_page_survives_unreadable_types(project):
    p = project
    bytype.run(p.work, p.assets, p.builds, p.types)
    for name in ("1.json", "summary.json"):
        good = (p.types / name).read_text()
        (p.types / name).write_text(good[: len(good) // 2])
        assert "types" not in render.page_data(p.assets, p.builds, p.types)
        (p.types / name).write_text(good)
    assert "types" in render.page_data(p.assets, p.builds, p.types)


def test_a_hero_without_builds_is_left_out(project):
    # A new hero that `build` could not handle yet must not stop the others.
    p = project
    p.assets.heroes[3] = {"id": 3, "name": "Hero 3"}
    bytype.run(p.work, p.assets, p.builds, p.types)
    assert {f.name for f in p.types.iterdir()} == {"1.json", "2.json", "summary.json"}


def test_the_page_is_made_even_if_the_types_fail(monkeypatch):
    done = []

    def broken(_):
        raise ValueError("boom")

    steps = (lambda _: done.append("build"), broken, lambda _: done.append("render"))
    monkeypatch.setattr(cli, "types_all", broken)
    monkeypatch.setitem(cli.COMMANDS, "all", steps)
    monkeypatch.setattr(cli.config, "make_client", lambda: None)
    monkeypatch.setattr("sys.argv", ["deadlock-solved", "all"])
    with pytest.raises(SystemExit, match="without the gun"):
        cli.main()
    assert done == ["build", "render"]


def test_the_page_stays_readable_when_a_number_is_not_finite():
    # Two days of data can give an infinite spread; browsers refuse to read that.
    assert render._rounded({"a": [float("inf"), float("nan"), 0.123456]}) == {
        "a": [None, None, 0.1235]
    }
