"""A hero comes or goes in the middle of a patch, or Valve changes a rule."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from conftest import _Here, files, no_api
from world import CAT, GUN, SPIRIT, games

from deadlock_solved import assets, build, bytype, cli, economy, roster
from deadlock_solved.assets import Assets
from deadlock_solved.economy import Catalog


def _world(tmp_path, monkeypatch, sizes, train=None):
    """Work files of heroes 1, 2, ... with that many games; `train` changes a hero's split."""
    for module in (build, bytype):
        monkeypatch.setattr(module, "ProcessPoolExecutor", _Here)
    work = tmp_path / "work"
    work.mkdir()
    heroes = range(1, len(sizes) + 1)
    rng = np.random.default_rng(1)
    for hid, n in zip(heroes, sizes, strict=True):
        size = max(n, 1)
        orders = [list(SPIRIT if rng.random() < 0.9 else GUN) for _ in range(size)]
        for o in orders:
            if rng.random() < 0.3:
                o.insert(int(rng.integers(2, 6)), int(rng.choice([21, 22])))
        g = games(tmp_path, orders, accounts=rng.integers(0, size // 3 + 1, size), seed=hid)
        d = g.subset(np.arange(size) < n)._raw
        d["enemies"] = rng.random((n, len(sizes))) < 0.5
        d["train"] = (train or {}).get(hid, d["train"])
        np.savez(work / f"{hid}.npz", **d)
    names = {h: {"id": h, "name": f"Hero {h}"} for h in heroes}
    spells = {a: {"name": f"Spell {a}"} for a in (1, 2, 3, 4)}
    return work, Assets(CAT, frozenset(), {}, spells, names, dict.fromkeys(names, (1, 2, 3, 4)))


def _build(work, data, out):
    facts = {"first_match": 0, "last_match": 10**6, "win_model": []}
    build.run(work, data, facts, SimpleNamespace(get_json=no_api), out)
    return files(out)


def _raw(work, hid):
    with np.load(work / f"{hid}.npz") as z:
        return {k: z[k] for k in z.files}


def test_nothing_is_touched_when_every_hero_was_there_all_along(tmp_path, monkeypatch):
    work, data = _world(tmp_path, monkeypatch, [400, 100, 20])
    before = files(work)
    assert roster.settle(work, data, data) is data
    assert files(work) == before


@pytest.mark.parametrize("side", [False, True])  # released, or gone, near an end of the window
def test_a_hero_of_a_part_of_the_patch_gets_builds_and_leaves_the_others_alone(
    tmp_path, monkeypatch, side
):
    work, data = _world(tmp_path, monkeypatch, [1500, 60], {2: np.full(60, side)})
    with pytest.raises(IndexError):  # what happened before, for all heroes
        _build(work, data, tmp_path / "broken")
    (work / "effects.pkl").unlink(missing_ok=True)
    before = files(work)
    assert roster.settle(work, data, data) is data
    changed = [name for name, body in files(work).items() if body != before.get(name)]
    assert changed == ["2.npz"]
    assert _raw(work, 2)["train"].tolist() == [i < 48 for i in range(60)]  # its oldest 80%
    built = _build(work, data, tmp_path / "builds")
    assert {"1.json", "2.json"} <= set(built)
    bytype.run(work, data, tmp_path / "builds", tmp_path / "types")
    assert set(bytype.TYPES) <= set(json.loads((tmp_path / "types" / "2.json").read_text()))


@pytest.mark.parametrize("games_of_new", [0, 1, 7, 19])
def test_a_hero_with_next_to_no_games_does_not_stop_the_others(tmp_path, monkeypatch, games_of_new):
    work, data = _world(tmp_path, monkeypatch, [1500, games_of_new, 100])
    enemies = _raw(work, 1)["enemies"]
    left = roster.settle(work, data, data)
    assert list(left.heroes) == [1, 3]
    assert (_raw(work, 1)["enemies"] == enemies[:, [0, 2]]).all()  # columns still fit the list
    assert {"1.json", "3.json"} <= set(_build(work, left, tmp_path / "builds"))


def _matches(tmp_path, heroes):
    path = tmp_path / "0.parquet"
    pq.write_table(pa.table({"hero_id": pa.array(heroes, pa.uint8())}), path)
    return [path]


class _Api:
    """Item and hero lists as the API sends them, one hero of them disabled."""

    def __init__(self):
        spell = {"type": "ability", "name": "Spell"}
        self.items = [spell | {"id": i, "class_name": f"s{i}"} for i in range(1, 5)]
        use = {f"signature{i}": f"s{i}" for i in range(1, 5)}
        self.heroes = [
            {
                "id": h,
                "name": f"Hero {h}",
                "player_selectable": True,
                "disabled": h == 2,
                "items": use,
            }
            for h in (1, 2)
        ]

    def get_json(self, url, max_age=None):
        return self.heroes if url.endswith("/heroes") else self.items


def test_a_disabled_hero_counts_in_the_matches_but_gets_no_build(tmp_path, monkeypatch):
    api = _Api()
    data = assets.load(api)
    assert list(data.heroes) == [1]
    assert roster.complete(api, data, _matches(tmp_path, [1, 1])) is data
    full = roster.complete(api, data, _matches(tmp_path, [1, 2]))
    assert list(full.heroes) == [1, 2] and full.catalog is not None
    work, two = _world(tmp_path, monkeypatch, [400, 100])
    one = Assets(CAT, frozenset(), {}, two.abilities, {1: two.heroes[1]}, two.signature)
    assert list(roster.settle(work, two, one).heroes) == [1]


def test_it_says_so_if_there_is_nothing_to_build_from(tmp_path):
    api = _Api()
    data = assets.load(api)
    with pytest.raises(SystemExit, match="no matches since the last balance patch"):
        roster.complete(api, data, [])
    with pytest.raises(SystemExit, match=r"does not know hero \[9\] yet"):
        roster.complete(api, data, _matches(tmp_path, [1, 9]))


def test_new_matches_are_read_with_new_lists(tmp_path):
    from deadlock_solved.http import Client

    client = Client(tmp_path, None, ())
    kept = client.cache_path("https://api.deadlock-api.com/v2/patches")
    lists = [client.cache_path(url) for url in roster.LISTS]
    for path in (kept, *lists):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("old")
    roster.refresh(client)
    roster.refresh(client)  # also when there are none
    assert kept.exists() and not any(path.exists() for path in lists)


def test_it_notices_when_players_do_not_keep_to_the_rules_in_the_code(tmp_path, monkeypatch):
    work, data = _world(tmp_path, monkeypatch, [600])

    def found(most, base):  # nobody in the made-up game holds more than 6 items or an active one
        monkeypatch.setattr(economy, "MAX_SLOTS", most)
        monkeypatch.setattr(economy, "BASE_SLOTS", base)
        return roster.changed_rules(work, data)

    d = _raw(work, 1)
    assert roster._held(d, np.ones(len(d["b_t"]), bool)).max() == 6
    assert found(6, 6) == []
    assert ["hold more items" in x for x in found(6, 3)] == [True]
    assert ["fill 7 slots" in x for x in found(7, 7)] == [True]
    more = {k: np.concatenate([d[k], d[k][:300]]) for k in ("a_player", "a_id", "a_t")}
    np.savez(work / "1.npz", **d | more)
    assert ["ability steps" in x for x in found(6, 6)] == [True]
    np.savez(work / "1.npz", **d)
    dear = Catalog(replace(i, active=True) for i in CAT.items.values())
    monkeypatch.setattr(economy, "MAX_ACTIVES", 3)
    data = replace(data, catalog=dear)
    assert ["active items" in x for x in found(6, 6)] == [True]


def test_the_command_says_what_changed_and_still_makes_the_page(monkeypatch):
    done = []
    steps = (lambda _: ["more slots"], lambda _: done.append("render"))
    monkeypatch.setitem(cli.COMMANDS, "all", steps)
    monkeypatch.setattr(cli.config, "make_client", lambda: None)
    monkeypatch.setattr("sys.argv", ["deadlock-solved", "all"])
    with pytest.raises(SystemExit, match="rules seem to have changed: more slots"):
        cli.main()
    assert done == ["render"]


@pytest.mark.parametrize("windows", [1, 12, 13])
def test_a_build_that_fails_on_the_first_day_only_came_too_early(monkeypatch, tmp_path, windows):
    def broken(*_):
        raise TypeError("cryptic")

    (tmp_path / "run.json").write_text('{"fallback_heroes": [7], "since": 0, "until": 1}')
    monkeypatch.setattr(cli, "RUN", tmp_path / "run.json")
    for name in ("WORK", "BUILDS"):
        monkeypatch.setattr(cli, name, tmp_path / name)
    monkeypatch.setattr("deadlock_solved.fetch.window_files", lambda *_: ["file"] * windows)
    monkeypatch.setattr("deadlock_solved.assets.load", lambda _: None)
    monkeypatch.setattr("deadlock_solved.model.prepare", lambda *_: {})
    for name in ("complete", "settle"):
        monkeypatch.setattr(roster, name, lambda *_: None)
    monkeypatch.setattr(build, "run", broken)
    early = windows <= 12
    with pytest.raises(SystemExit if early else TypeError) as error:
        cli.build_all(None)
    assert not early or f"only {2 * windows} hours of matches" in str(error.value)
