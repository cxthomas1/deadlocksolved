"""What every item is worth in normal ranked games, for every hero, also items hardly anybody buys.

A plain list of win rates would only show who was ahead. So for every player it is counted how much
more often they won than their match state said at 10, 15, 20, 25 and 30 minutes (the win model of
Deadlock Solved: souls, objectives, drafts, ranks), and that is explained by the items they held.
Three sources add up, each one pulled toward the one before by how much it proved to know about
players it had not seen:

1. Street Brawl, where chance decides who holds what. It knows items that nobody buys in ranked.
2. What the item does in ranked games of all heroes.
3. What it does in ranked games of this hero.

An item's number is always next to other items of the same price.

    simulation/values.py part <0 to 5>     # reads a sixth of the matches; two at a time
    simulation/values.py fit               # -> data/simulation/values.npz
"""

from __future__ import annotations

import sys

import numpy as np
from arena import DATA, World
from judge import judges

from deadlock_solved import assets, config
from deadlock_solved.model import State, WinModel, load_matches

FOLDER = DATA / "values"
TIMES = (600, 900, 1200, 1500, 1800)
PARTS = 6
# Street Brawl has neither farming nor walking, so it cannot judge these.
FARM = {"Monster Rounds", "Cultist Sacrifice", "Golden Goose Egg", "Trophy Collector"}
MOVE = {"Sprint Boots", "Extra Stamina", "Warp Stone", "Majestic Leap", "Phantom Strike", "Stamina Mastery"}  # fmt: skip


def part(k):
    a = assets.load(config.make_client())
    files = sorted((config.DATA / "matches").rglob("*.parquet"))[k::PARTS]
    m = load_matches(files, a)
    ids = np.array(sorted(a.catalog.items))
    cost = np.array([a.catalog[i].cost for i in ids], float)
    state = State(m, cost)
    model = WinModel(m, state, np.array(sorted(a.heroes)))
    n = len(m.match_id)
    match = np.repeat(np.arange(n), 12)
    ours = m.team == 0
    won = np.where(ours, m.team0_won[match], ~m.team0_won[match].astype(bool)).astype(float)
    rank = state.rank.reshape(n, 12)
    is0 = ours.reshape(n, 12)
    r0, r1 = ((rank * k).sum(1) / 6 for k in (is0, ~is0))
    held, rest, spread, more = [], [], [], []
    for t in TIMES:
        items = np.zeros((n * 12, len(ids)), bool)
        has = (m.b_t <= t) & (m.b_gone > t)
        items[m.b_player[has], m.b_item[has]] = True
        logit = model.logit(np.arange(n), np.full(n, t))[match] * np.where(ours, 1, -1)
        p = 1 / (1 + np.exp(-logit.astype(float)))
        over = m.duration[match] <= t
        souls = m.nw[:, state.snapshot(t)].astype(float)
        teams = souls.reshape(n, 12)
        s0, s1 = ((teams * k).sum(1)[match] / 6 for k in (is0, ~is0))
        mine, theirs = np.where(ours, s0, s1), np.where(ours, s1, s0)
        held.append(np.packbits(items, axis=-1))
        rest.append(np.where(over, np.nan, won - p))
        spread.append(p * (1 - p))
        more.append(
            np.column_stack(
                [
                    logit, logit**2, souls / np.maximum(mine, 1) - 1, (souls - theirs) / 1e4, souls / 1e4,
                    items @ cost / 1e4, state.rank, np.where(ours, r0[match], r1[match]),
                    np.where(ours, r1[match], r0[match]),
                ]
            )
        )  # fmt: skip
    FOLDER.mkdir(parents=True, exist_ok=True)
    np.savez(
        FOLDER / f"part_{k}.npz",
        ids=ids, hero=m.hero, account=m.account, held=np.stack(held),
        rest=np.array(rest, np.float32), spread=np.array(spread, np.float32),
        more=np.array(more, np.float32),
    )  # fmt: skip
    print(f"part {k}: {n} matches")


def rows(parts, hero, world):
    """All moments of all players of a hero."""
    out = []
    for z in parts:
        p = np.flatnonzero(z["hero"] == hero)
        for t in range(len(TIMES)):
            q = p[np.isfinite(z["rest"][t][p])]
            items = np.unpackbits(z["held"][t][q], axis=-1, count=len(world.ids)).astype(np.float32)
            out.append((np.full(len(q), t), z["account"][q], items, z["rest"][t][q], z["spread"][t][q], z["more"][t][q]))  # fmt: skip
    return [np.concatenate(x) for x in zip(*out, strict=True)]


def evidence(t, account, items, y, w, more, world):
    """What these games say about all items at once: score, information, and noise by player.

    In log-odds, where one number per item fits early and late. Held fixed: match state, souls,
    ranks, how many items of each price. Not held fixed: how much of it is gun, vitality or
    spirit, since a build that is wrong for its hero must show up as bad.
    """
    tier = np.array([i["tier"] for i in world.items])
    when = np.stack([t == k for k in range(len(TIMES))], 1).astype(float)
    c = [when] + [more * when[:, [k]] for k in range(len(TIMES))]
    c += [items[:, tier == k].sum(1)[:, None] for k in np.unique(tier)]
    c = np.column_stack(c).astype(float)
    x = items.astype(float)
    cw = c * w[:, None]
    inv = np.linalg.pinv(cw.T @ c, rcond=1e-9)
    to = inv @ (cw.T @ x)
    clean = x - c @ to
    left = y - w * (c @ (inv @ (c.T @ y)))
    info = clean.T @ (clean * w[:, None])
    _, who = np.unique(account, return_inverse=True)
    sums = np.zeros((who.max() + 1, x.shape[1]))
    np.add.at(sums, who, clean * left[:, None])
    return sums.sum(0), info, sums.T @ sums


def pull(score, info, noise, sd):
    """Item effects given what games say and that they are usually this small."""
    n = len(score)
    safe = noise + np.eye(n) * (np.trace(noise) / n * 1e-2 + 1e-9)
    k = np.linalg.solve(safe, info)
    cov = np.linalg.inv(info @ k + np.eye(n) / sd**2)
    return cov @ (k.T @ score), cov


def model(score, info, noise, brawl, trust=0.017, shared=0.02, own=0.02):
    """Per hero and item, in log-odds. A source can be switched off with None."""
    value, cov = trust * brawl, np.zeros_like(info)
    if shared:
        s = sum(score[h] - info[h] @ value[h] for h in range(len(score)))
        g, c = pull(s, info.sum(0), noise.sum(0), shared)
        value, cov = value + g, cov + c
    if own:
        out = [
            pull(score[h] - info[h] @ value[h], info[h], noise[h], own) for h in range(len(score))
        ]
        value, cov = value + np.stack([v for v, _ in out]), cov + np.stack([c for _, c in out])
    return value, cov


def known(value, score, info, noise, heroes=slice(None)):
    """On other players: how much is explained, and the size (1 = as large as said) with its error."""
    v, s, a, n = value[heroes], score[heroes], info[heroes], noise[heroes]
    hit = np.einsum("hi,hi->", v, s)
    size = np.einsum("hi,hij,hj->", v, a, v)
    return 2 * hit - size, hit / size, np.einsum("hi,hij,hj->", v, n, v) ** 0.5 / size


def fit():
    world = World(measured=False)
    parts = [dict(np.load(f)) for f in sorted(FOLDER.glob("part_*.npz"))]
    assert len(parts) == PARTS and all((p["ids"] == world.ids).all() for p in parts)
    n, m = len(world.heroes), len(world.ids)
    ids = [h["id"] for h in world.heroes]
    score = np.zeros((2, n, m))
    info, noise = np.zeros((2, n, m, m)), np.zeros((2, n, m, m))
    games = np.zeros(n, int)
    curve = np.zeros((n, len(TIMES)))  # points of win rate for a small step in log-odds
    spent = np.zeros((n, len(TIMES), 400))
    names = [i["name"] for i in world.items]
    blind = np.isin(names, [*FARM, *MOVE])
    brawl = np.stack([np.nan_to_num(judges(world, h)["brawl"]) * ~blind for h in ids])
    for k, h in enumerate(ids):
        t, account, items, y, w, more = rows(parts, h, world)
        half = (account * 2654435761 >> 7) % 2
        for a in (0, 1):
            q = half == a
            score[a, k], info[a, k], noise[a, k] = evidence(
                t[q], account[q], items[q], y[q], w[q], more[q], world
            )
        games[k] = (t == 0).sum()
        for j in range(len(TIMES)):
            q = t == j
            curve[k, j] = w[q].mean()
            spent[k, j] = np.quantile(more[q, 5] * 1e4, (np.arange(400) + 0.5) / 400).round()

    def test(**kw):
        got = [known(model(score[a], info[a], noise[a], brawl, **kw)[0], score[1 - a], info[1 - a], noise[1 - a]) for a in (0, 1)]  # fmt: skip
        return np.mean(got, 0)

    best = {"trust": 0.017, "shared": 0.02, "own": 0.02}
    grid = {
        "trust": (0.008, 0.012, 0.017, 0.022, 0.03),
        "shared": (0.015, 0.02, 0.03, 0.04, 0.06, 0.08),
        "own": (0.01, 0.015, 0.02, 0.03, 0.04, 0.05),
    }
    for _ in range(2):
        for k, values in grid.items():
            best[k] = max(values, key=lambda v: test(**{**best, k: v})[0])
    print("chosen on players not used:", best)
    for text, off in {
        "Street Brawl alone": {"shared": None, "own": None},
        "ranked games alone": {"trust": 0.0},
        "Street Brawl + ranked games of all heroes": {"own": None},
        "all three": {},
    }.items():
        gain, size, se = test(**{**best, **off})
        print(f"  {text:42s} explains {gain:6.1f}, size {size:.2f} ± {1.96 * se / 2**0.5:.2f}")
    halves = [model(score[a], info[a], noise[a], brawl, **best)[0] for a in (0, 1)]
    for h in (88, 2, 11):
        k = [world.at[h]]
        got = np.mean([known(halves[a], score[1 - a], info[1 - a], noise[1 - a], k) for a in (0, 1)], 0)  # fmt: skip
        print(
            f"  {world.heroes[k[0]]['name']}: size {got[1]:.2f} ± {1.96 * got[2] / 2**0.5:.2f} on other players"
        )
    value, cov = model(score.sum(0), info.sum(0), noise.sum(0), brawl, **best)
    np.savez(
        DATA / "values.npz", hero=ids, ids=world.ids, value=value, cov=cov.astype(np.float32),
        halves=np.stack(halves), games=games, curve=curve, spent=spent,
    )  # fmt: skip


if __name__ == "__main__":
    part(int(sys.argv[2])) if sys.argv[1] == "part" else fit()
