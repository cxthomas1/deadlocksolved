import numpy as np
import pytest

from deadlock_solved import effects
from deadlock_solved.effects import contrast, selection_sd, settle, shrink
from world import INDEX, games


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
