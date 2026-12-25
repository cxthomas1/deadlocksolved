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
    held = [styles.held_at_end(g.subset(label == c), 9000) for c in (0, 1)]
    own = np.stack([(g.bought_at[label == c] < NEVER).mean(0) for c in (0, 1)])
    paths = [[INDEX.pos[i] for i in order] for order in (GUN, SPIRIT)]
    names, signature = styles.name_styles(held, own, paths, INDEX)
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


def test_the_last_ability_point_needs_no_data(tmp_path):
    """Few games get to the end, but by then only one point is left to spend."""
    n = 3000
    g = games(tmp_path, [[1, 2, 4]] * n, accounts=np.arange(n) // 2)
    late = (np.tile(np.arange(16), n) == 15) & (g.a_player >= 50)
    g.a_player, g.a_id, g.a_t = g.a_player[~late], g.a_id[~late], g.a_t[~late]
    assert len(skills.ability_order(g, (1, 2, 3, 4))["steps"]) == 16


def test_a_component_we_never_upgrade_is_dropped_or_explained(tmp_path):
    """Improved Spirit is bought to become Boundless Spirit, which loses games."""
    n = 4000
    theta, sd = np.zeros((2, len(INDEX))), np.full((2, len(INDEX)), 0.5)

    def path(buyers, upgraders):
        x = rng.random(n)
        full, part, none = [1, 2, 13, 16, 4], [1, 2, 13, 4], [1, 2, 5, 4]
        orders = [full if v < upgraders else part if v < buyers else none for v in x]
        return PathBuilder(games(tmp_path, orders, accounts=np.arange(n) // 2), theta, sd).build()

    assert "Improved Spirit" in _names(path(0.56, 0.56))
    theta[:, INDEX.pos[16]] = -3.0
    assert "Improved Spirit" not in _names(path(0.56, 0.56))
    # Nearly everybody owns it: keep it, and say what it usually turns into.
    step = next(s for s in path(0.75, 0.62) if s.item == INDEX.pos[13])
    assert step.becomes == [(INDEX.pos[16], pytest.approx(0.62 / 0.75, abs=0.03))]


def test_a_dear_opening_gets_no_credit_for_an_early_lead(tmp_path):
    """Players who are ahead at 3:00 can afford the dearer second item."""
    n = 6000
    ahead = rng.random(n) < 0.5
    dear = rng.random(n) < np.where(ahead, 0.8, 0.2)
    g = games(
        tmp_path, [[1, 21 if d else 2, 4] for d in dear], accounts=np.arange(n) // 2,
        bonus=ahead * 0.2,
    )  # fmt: skip
    g.nw = g.nw + np.where(ahead, 300, 0)[:, None] + rng.normal(0, 20, g.nw.shape)
    row = next(o for o in skills.openings(g, [0, 1]) if INDEX.pos[21] in o["items"])
    assert abs(row["contrast"]["plain"]) < 3 * row["contrast"]["plain_se"]
    assert abs(row["souls"]["plain"]) < 1  # tens of souls


def test_a_clear_win_needs_every_check():
    def row(verdict, mean=2.0, plain=2.0):
        return {
            "effect": {"verdict": verdict, "mean": mean, "sd": 0.7, "plain": plain, "plain_se": 0.5}
        }

    start = [None, row("clearly helps"), row("clearly helps"), row("clearly helps", plain=-2.0)]
    later = [None, row("clearly helps"), row("leans good"), row("clearly helps")]
    build._cross_check(start, later)
    assert [r["effect"].get("why") for r in start[1:]] == [None, "state", "players"]
    assert build._best_style(start) == 1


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
