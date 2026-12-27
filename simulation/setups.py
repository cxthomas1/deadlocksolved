"""Real ranked matches as fights: everybody's items, abilities and souls at five moments.

Reads the matches that Deadlock Solved has downloaded, in six parts:
    python simulation/setups.py 0 88 2 11      # part 0 to 5, then the heroes that need many games
"""

from __future__ import annotations

import sys

import numpy as np
from arena import DATA, Setups

from deadlock_solved import assets, config
from deadlock_solved.model import GRID, State, WinModel, load_matches

PARTS = 6
ANY, EACH = 4000, 1300  # matches per part: any at all, and long ones of every hero asked for


def main(part: int, heroes: list[int]):
    a = assets.load(config.make_client())
    m = load_matches(sorted((config.DATA / "matches").rglob("*.parquet"))[part::PARTS], a)
    ids = np.array(sorted(a.catalog.items))
    state = State(m, np.array([a.catalog[i].cost for i in ids]))
    model = WinModel(m, state, np.array(sorted(a.heroes)))
    rng = np.random.default_rng(part)
    hero = m.hero.reshape(-1, 12)
    keep = np.zeros(len(hero), bool)
    for h in heroes:
        keep[rng.permutation(np.flatnonzero((hero == h).any(1) & (m.duration > 1800)))[:EACH]] = (
            True
        )
    keep[rng.permutation(len(hero))[:ANY]] = True
    chosen = np.flatnonzero(keep)
    n = len(chosen)
    new = np.full(len(hero), -1)
    new[chosen] = np.arange(n)

    def seat(player):
        return new[player // 12] * 12 + player % 12, new[player // 12] >= 0

    slot = {(h, x): k for h in a.heroes for k, x in enumerate(a.signature[h])}
    slot = np.array([slot.get((h, x), -1) for h, x in zip(m.hero[m.a_player], m.a_id, strict=True)])
    (b_row, b_ok), (a_row, a_ok) = seat(m.b_player), seat(m.a_player)
    worth = m.nw.reshape(-1, 12, len(GRID))[chosen]
    moments = Setups.TIMES
    items = np.zeros((len(moments), n * 12, len(ids)), bool)
    levels = np.zeros((len(moments), n * 12, 4), np.int8)
    souls, logit = [], []
    for i, t in enumerate(moments):
        has = b_ok & (m.b_t <= t) & (m.b_gone > t)
        items[i, b_row[has], m.b_item[has]] = True
        has = a_ok & (m.a_t <= t) & (slot >= 0)
        np.add.at(levels[i], (a_row[has], slot[has]), 1)
        logit.append(model.logit(chosen, np.full(n, t)))
        g = np.searchsorted(GRID, t)
        if GRID[g] == t:
            now = worth[:, :, g]
        else:  # between two snapshots
            now = worth[:, :, g - 1] * 2 / 3 + worth[:, :, g] / 3
        souls.append(now.ravel())
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        DATA / f"setups_{part}.npz", ids=ids, inv=np.packbits(items, axis=-1), lev=levels,
        nw=np.array(souls, np.float32), logit=np.array(logit, np.float32), hero=hero[chosen],
        team=m.team.reshape(-1, 12)[chosen], won0=m.team0_won[chosen], dur=m.duration[chosen],
        account=m.account.reshape(-1, 12)[chosen],
    )  # fmt: skip
    print(f"part {part}: {n} of {len(hero)} matches")


if __name__ == "__main__":
    main(int(sys.argv[1]), [int(h) for h in sys.argv[2:]])
