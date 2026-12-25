"""Styles, paths and skills on made-up games whose answer is known."""

import numpy as np
import pytest
from world import GUN, INDEX, SPIRIT, games

from deadlock_solved import build, skills, styles
from deadlock_solved.model import NEVER
from deadlock_solved.path import PathBuilder

rng = np.random.default_rng(0)


def _mixed(share_gun, n, noise=0.1):
    """Players follow one of two orders, skipping an item now and then."""
    gun = rng.random(n) < share_gun
    return gun, [
        [i for i in (GUN if u else SPIRIT) if rng.random() > noise or i in (1, 11)] for u in gun
    ]


def test_two_ways_to_play_are_found_and_named(tmp_path):
    gun, orders = _mixed(0.6, 6000)
    g = games(tmp_path, orders, accounts=np.arange(6000) // 2)
    label = styles.find_styles(g)
    assert ((label == 0) == gun).mean() > 0.99
    spends = [s.spend for s in styles.describe(g, label)]
    own = np.stack([(g.bought_at[label == c] < NEVER).mean(0) for c in (0, 1)])
    paths = [[INDEX.pos[i] for i in order] for order in (GUN, SPIRIT)]
    names, signature = styles.name_styles(spends, own, paths, INDEX)
    assert names == ["Gun", "Spirit"]
    assert set(signature[0]) <= set(paths[0]) and signature[0]


def test_two_styles_of_one_family_are_told_apart_by_an_item_on_their_path():
    spend = {"weapon": 0.8, "vitality": 0.1, "spirit": 0.1, "melee": 0.0}
    own = np.zeros((2, len(INDEX)))
    burst, tesla, toy = (INDEX.pos[i] for i in (4, 5, 23))
    own[0, [burst, toy]] = 0.8, 0.9  # the toy sets it apart too, but is not on the path
    own[1, tesla] = 0.8
    names, _ = styles.name_styles([spend, spend], own, [[burst], [tesla]], INDEX)
    assert names == ["Gun: Burst Fire", "Gun: Tesla Bullets"]


def test_groups_with_the_same_build_become_one_style(tmp_path, monkeypatch):
    gun, orders = _mixed(0.6, 4000)
    g = games(tmp_path, orders, accounts=np.arange(4000) // 2)
    really_two = np.where(gun, 0, 1)
    monkeypatch.setattr(build, "find_styles", lambda g: really_two)
    assert (build._styles(g) == really_two).all()
    split_for_nothing = really_two * 2 + rng.integers(0, 2, 4000)
    monkeypatch.setattr(build, "find_styles", lambda g: styles.by_size(split_for_nothing, gun | 1))
    assert (build._styles(g) == really_two).all()


def test_one_way_to_play_is_not_split(tmp_path):
    _, orders = _mixed(1.0, 5000, noise=0.25)
    g = games(tmp_path, orders, accounts=np.arange(5000) // 2)
    assert styles.find_styles(g).max() == 0


def test_path_is_the_order_people_play(tmp_path):
    _, orders = _mixed(0.0, 4000)
    g = games(tmp_path, orders, accounts=np.arange(4000) // 2)
    steps = PathBuilder(g, np.zeros((2, len(INDEX)))).build()
    assert [int(INDEX.ids[s.item]) for s in steps][:4] == SPIRIT[:4]
    assert not any(s.result.problems for s in steps)
    # Improved Spirit is built from Extra Spirit, so only the difference is paid.
    assert steps[2].result.price == 800


def test_a_better_item_wins_a_close_call(tmp_path):
    n = 4000
    twin = np.where(rng.random(n) < 0.55, 22, 21)
    g = games(tmp_path, [[1, int(t), 4] for t in twin], accounts=np.arange(n) // 2)
    theta = np.zeros((2, len(INDEX)))
    second = PathBuilder(g, theta).build()[1]
    assert INDEX.name[second.item] == "Plain Twin"  # more popular
    theta[:, INDEX.pos[21]] = 2.0
    second = PathBuilder(g, theta).build()[1]
    assert INDEX.name[second.item] == "Good Twin"


def _names(steps):
    return [INDEX.name[s.item] for s in steps]


def test_items_that_players_choose_between_are_not_combined(tmp_path):
    n = 4000
    orders = [[1, 2, int(rng.choice([4, 5])), 6] for _ in range(n)]
    g = games(tmp_path, orders, accounts=np.arange(n) // 2)
    path = _names(PathBuilder(g, np.zeros((2, len(INDEX)))).build())
    assert ("Burst Fire" in path) != ("Tesla Bullets" in path)
    assert path[-1] == "Lucky Shot"


def test_an_optional_item_that_loses_games_is_left_out(tmp_path):
    n = 4000
    orders = [[1, 2, 21, 4] if rng.random() < 0.6 else [1, 2, 4] for _ in range(n)]
    g = games(tmp_path, orders, accounts=np.arange(n) // 2)
    theta, sd = np.zeros((2, len(INDEX))), np.full((2, len(INDEX)), 0.5)
    assert "Good Twin" in _names(PathBuilder(g, theta, sd).build())
    theta[:, INDEX.pos[21]] = -2.0
    assert "Good Twin" not in _names(PathBuilder(g, theta, sd).build())


def test_an_item_is_not_bought_long_before_or_after_real_players_do(tmp_path):
    """A favourite of the numbers still waits for its usual moment."""
    n = 4000
    orders = [[1, 2, 11, 12, 21, 22, 4] for _ in range(n)]
    g = games(tmp_path, orders, accounts=np.arange(n) // 2)
    theta = np.zeros((2, len(INDEX)))
    theta[:, INDEX.pos[22]] = 20.0
    assert _names(PathBuilder(g, theta).build())[:4] == [
        "Rapid Rounds", "Headshot Booster", "Extra Spirit", "Extra Charge"
    ]  # fmt: skip


def test_ability_order_follows_a_real_camp_and_not_the_mix(tmp_path):
    """55% finish ability 1 then 2, the rest 3 then 4; nobody plays 1 then 4."""
    n = 3000
    g = games(tmp_path, [[1, 2, 4]] * n, accounts=np.arange(n) // 2)
    camp = rng.random(n) < 0.55
    a = [1, 2, 3, 4, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4]
    b = [1, 2, 3, 4, 3, 3, 3, 4, 4, 4, 1, 1, 1, 2, 2, 2]
    g.a_id = np.where(camp[:, None], a, b).ravel().astype(np.uint32)
    out = skills.ability_order(g, (1, 2, 3, 4))
    assert [s["ability"] for s in out["steps"]] == a
    assert out["exact"] == pytest.approx(0.55, abs=0.03)
    assert out["first_two"] == [1, 2]


def test_ability_order_sales_and_starts(tmp_path):
    n = 3000
    orders = [[1, 2, 4, 5] if rng.random() < 0.7 else [11, 2, 4, 5] for _ in range(n)]
    g = games(tmp_path, orders, accounts=np.arange(n) // 2, sell={2: 300})
    steps = skills.ability_order(g, (1, 2, 3, 4))["steps"]
    assert [s["ability"] for s in steps] == [1, 2, 3, 4, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4]
    assert [s["cost"] for s in steps[4:7]] == [1, 2, 5]
    sold = skills.sales(g)
    assert [INDEX.name[k] for k in sold] == ["Headshot Booster"]
    assert sold[INDEX.pos[2]]["share"] == 1
    first, second = skills.openings(g, [INDEX.pos[11], INDEX.pos[2]])
    assert second["ours"] and not first["ours"]
    assert [INDEX.name[i] for i in first["items"]] == ["Rapid Rounds", "Headshot Booster"]
    assert first["share"] == pytest.approx(0.7, abs=0.03)
