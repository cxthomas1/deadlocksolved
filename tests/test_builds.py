"""Styles, paths and skills on made-up games whose answer is known."""

import numpy as np
import pytest
from world import GUN, INDEX, SPIRIT, games

from deadlock_solved import skills, styles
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
    found = styles.find_styles(g)
    assert [s.name for s in found] == ["Gun", "Spirit"]
    assert (found[0].members == gun).mean() > 0.99


def test_one_way_to_play_is_not_split(tmp_path):
    _, orders = _mixed(1.0, 5000, noise=0.25)
    g = games(tmp_path, orders, accounts=np.arange(5000) // 2)
    assert len(styles.find_styles(g)) == 1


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


def test_ability_order_sales_and_starts(tmp_path):
    n = 3000
    orders = [[1, 2, 4, 5] if rng.random() < 0.7 else [11, 2, 4, 5] for _ in range(n)]
    g = games(tmp_path, orders, accounts=np.arange(n) // 2, sell={2: 300})
    steps = skills.ability_order(g, (1, 2, 3, 4))["steps"]
    assert [s["ability"] for s in steps] == [1, 2, 3, 4, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4]
    assert [s["cost"] for s in steps[4:7]] == [1, 2, 5]
    sold = skills.sales(g)
    assert [INDEX.name[r["item"]] for r in sold] == ["Headshot Booster"]
    first = skills.openings(g)[0]
    assert [INDEX.name[i] for i in first["items"]] == ["Rapid Rounds", "Headshot Booster"]
    assert first["share"] == pytest.approx(0.7, abs=0.03)
