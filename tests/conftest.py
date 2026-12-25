"""A whole made-up project for the steps that come after `build`."""

from types import SimpleNamespace

import numpy as np
import pytest
from world import CAT, GUN, SPIRIT, games

from deadlock_solved import build, bytype, longgame
from deadlock_solved.assets import Assets
from deadlock_solved.http import ApiError


class _Here:
    """Stands in for the process pool: same calls, this process."""

    def __init__(self, workers, context, init, args):
        init(*args)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    map = staticmethod(map)


def no_api(*_):
    raise ApiError(500, "", "")


def files(folder):
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir())}


@pytest.fixture(autouse=True)
def small_shop(monkeypatch):
    """The made-up shop is too small for 20,000 souls."""
    monkeypatch.setattr(bytype, "MARK", 8000)


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A whole made-up run of `build`: one big hero and one with too few games to recommend."""
    for module in (build, bytype, longgame):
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
    spells = {a: {"name": f"Spell {a}"} for a in (1, 2, 3, 4)}
    assets = Assets(CAT, frozenset(), {}, spells, heroes, dict.fromkeys(heroes, (1, 2, 3, 4)))
    facts = {"first_match": 0, "last_match": 10**6, "win_model": []}
    build.run(work, assets, facts, SimpleNamespace(get_json=no_api), tmp_path / "builds")
    return SimpleNamespace(
        work=work,
        assets=assets,
        facts=facts,
        builds=tmp_path / "builds",
        types=tmp_path / "types",
        long=tmp_path / "long",
    )
