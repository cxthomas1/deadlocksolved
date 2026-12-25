import numpy as np
import pytest
from world import INDEX, games

from deadlock_solved import effects
from deadlock_solved.effects import contrast, selection_sd, settle, shrink, shrink_to_mean


def _rows(rng, true=0.05, quality=0.10, accounts=4000, per=10):
    """Good players make the choice more often; the choice itself is worth `true`."""
    account = np.arange(accounts).repeat(per)
    good = rng.random(accounts) < 0.5
    d = rng.random(len(account)) < np.where(good, 0.7, 0.3)[account]
    y = rng.random(len(account)) < 0.4 + true * d + quality * good[account]
    return y.astype(float), d.astype(float), account


def test_contrast_separates_the_choice_from_the_player():
    c = contrast(*_rows(np.random.default_rng(1)))
    assert c.plain > 5 + 3 * c.plain_se  # fooled by who makes the choice
    assert c.within == pytest.approx(5, abs=3 * c.within_se)
    assert 0.4 < c.within_se < 0.8


def test_contrast_errors_cover_the_truth():
    hits = 0
    for seed in range(60):
        c = contrast(*_rows(np.random.default_rng(seed), accounts=500))
        hits += abs(c.within - 5) < 1.96 * c.within_se
    assert hits >= 52  # 95% expected


def test_settle_trusts_the_between_part_only_when_players_are_alike():
    args = 2.0, 1.0, 3.0, 1.1, -1.0  # the between estimate is 5 and precise
    assert settle(*args, np.inf) == (2.0, 1.0)
    near, near_se = settle(*args, 0.0)
    far, far_se = settle(*args, 30.0)
    assert near > 4 and near_se < 0.5
    assert far == pytest.approx(2, abs=0.1) and far_se == pytest.approx(1, abs=0.05)


def test_selection_sd_recovers_the_spread_of_player_quality():
    rng = np.random.default_rng(0)
    var = np.full(3000, 4.0)
    gap = rng.normal(0, np.sqrt(3.0**2 + var))
    assert selection_sd(gap, var) == pytest.approx(3, abs=0.3)
    assert selection_sd(rng.normal(0, 2, 3000), var) < 0.7


def test_shrink_beats_raw_estimates_and_is_calibrated():
    rng = np.random.default_rng(0)
    item = rng.normal(0, 1.0, 80)
    truth = item + rng.normal(0, 0.5, (40, 80))
    se = rng.uniform(0.3, 3, truth.shape)
    est = truth + rng.normal(0, se)
    est[rng.random(truth.shape) < 0.1] = np.nan
    out = shrink(est, se)
    seen = np.isfinite(est)
    raw_error = np.mean((est - truth)[seen] ** 2)
    assert np.mean((out["mean"] - truth)[seen] ** 2) < 0.2 * raw_error
    assert np.mean(np.abs(out["mean"] - truth) < 1.96 * out["sd"]) == pytest.approx(0.95, abs=0.02)
    assert out["tau"] == pytest.approx(0.5, abs=0.15)


def test_estimate_finds_the_good_item_and_not_the_winners_toy(tmp_path, monkeypatch):
    """Same price and time: one item is worth +8, one is just bought when ahead."""
    rng = np.random.default_rng(3)
    n = 24_000
    logit = rng.normal(0, 1, n)
    ahead = rng.random(n) < 1 / (1 + np.exp(-2 * logit))
    pick = np.where(ahead & (rng.random(n) < 0.6), 23, rng.choice([21, 22], n))
    bonus = np.where(pick == 21, 0.08, 0.0)
    g = games(
        tmp_path, [[1, int(p)] for p in pick], accounts=rng.integers(0, 4000, n),
        logit=logit, bonus=bonus,
    )  # fmt: skip
    e = effects.estimate(g)
    good, plain, toy = (INDEX.pos[i] for i in (21, 22, 23))
    assert e.raw[toy] > e.raw[good] + 5  # raw win rate gets it backwards
    # Compared with the mix of the other two items, so slightly under 8 and 0.
    assert e.plain[good] == pytest.approx(8, abs=3.5 * e.plain_se[good])
    assert e.plain[toy] < 0 and e.plain[plain] < 0
    assert e.within[good] == pytest.approx(8, abs=3.5 * e.within_se[good])


def test_a_coin_flip_item_is_worth_nothing_however_popular(tmp_path):
    """Whoever is about to do well buys twice as much, so gets two tries at the item.

    Leaving out players who buy it a minute later would make it look good.
    """
    rng = np.random.default_rng(5)
    n = 24_000
    well = rng.random(n) < 0.5
    orders = []
    for w in well:
        order = [6, 4, 2, 1]  # both tries then fall into one time window
        for other in (21, 23)[: 1 + w]:
            order.append(22 if 22 not in order and rng.random() < 0.6 else other)
        orders.append(order)
    g = games(tmp_path, orders, accounts=rng.integers(0, 4000, n), bonus=well * 0.3)
    e = effects.estimate(g)
    coin = INDEX.pos[22]
    assert abs(e.plain[coin]) < 2.5 * e.plain_se[coin] and e.plain_se[coin] < 1


def test_same_player_estimate_is_not_diluted_by_other_buys_of_the_game(tmp_path):
    """No player is better than another here, so both estimates should agree."""
    rng = np.random.default_rng(7)
    n = 30_000
    orders = [[6, 4, 2, 1, *rng.permutation([21, 22, 23])[: rng.integers(1, 4)]] for _ in range(n)]
    good = np.array([21 in o for o in orders])
    g = games(tmp_path, orders, accounts=rng.integers(0, 1500, n), bonus=good * 0.1)
    e = effects.estimate(g)
    k = INDEX.pos[21]
    assert e.plain[k] > 4
    assert e.within[k] == pytest.approx(e.plain[k], abs=2.5 * e.within_se[k])
    assert e.within[k] > 0.75 * e.plain[k]


def test_effect_with_and_without_the_enemy_it_answers(tmp_path):
    rng = np.random.default_rng(6)
    n = 24_000
    pick, enemy = rng.choice([21, 22, 23], n), rng.random(n) < 0.5
    g = games(
        tmp_path, [[1, int(p)] for p in pick], accounts=rng.integers(0, 4000, n),
        bonus=np.where((pick == 21) & enemy, 0.10, 0.0),
    )  # fmt: skip
    good = INDEX.pos[21]
    there, there_se, gone, gone_se, buys, both = effects.estimate(g, facing={good: enemy}).facing[
        good
    ]
    assert there == pytest.approx(10, abs=3 * there_se)
    assert gone == pytest.approx(0, abs=3 * gone_se)
    assert buys / both == pytest.approx(0.5, abs=0.03)


def test_shrink_to_mean():
    cover, means = [], []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        truth, se = rng.normal(0.8, 0.5, 200), rng.uniform(0.3, 2, 200)
        est, sd, mean, _ = shrink_to_mean(truth + rng.normal(0, se), se)
        cover.append(np.mean(np.abs(est - truth) < 1.96 * sd))
        means.append(mean)
    assert np.mean(means) == pytest.approx(0.8, abs=0.05)
    assert 0.92 < np.mean(cover) < 0.99 and min(cover) > 0.8
    same = shrink_to_mean(0.8 + rng.normal(0, se), se)[0]
    assert np.std(same) < 0.25  # no real differences: all get nearly the same number


def test_placebo_shows_nothing(tmp_path):
    rng = np.random.default_rng(4)
    n = 12_000
    pick = rng.choice([21, 22, 23], n)
    g = games(
        tmp_path, [[1, int(p)] for p in pick], accounts=rng.integers(0, 3000, n),
        bonus=np.where(pick == 21, 0.15, 0.0),
    )  # fmt: skip
    z = []
    for seed in range(12):
        e = effects.estimate(g, permute=np.random.default_rng(seed), seed=seed)
        z += list((e.plain / e.plain_se)[[INDEX.pos[i] for i in (21, 22, 23)]])
    assert np.nanstd(z) < 1.5 and abs(np.nanmean(z)) < 0.6
