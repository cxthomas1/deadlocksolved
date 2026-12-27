"""What every item is worth in normal ranked games, for every hero, also items hardly anybody buys.

A plain list of win rates would only show who was ahead. So for every player it is counted how much
more often they won than their match state said at 10, 15, 20, 25 and 30 minutes (the win model of
Deadlock Solved: souls, objectives, drafts, ranks), and that is explained by the items they held.
Three sources add up, each one pulled toward the one before by how much it proved to know about
players it had not seen:

1. Street Brawl, where chance decides who holds what. It knows items that nobody buys in ranked.
2. What the item does in ranked games of all heroes.
3. What it does in ranked games of this hero.

Some items are worth more early, others late (Greater Expansion before minute 15: hardly anything).
So every item has two numbers: its worth at 20 minutes, and how much that grows in ten more
minutes. The second one is taken from all heroes together.

That compares an item with others of the same price. Whether many cheap items or a few dear ones
are better for the same souls is measured on its own and added, and souls that a build leaves
unspent for a while cost what the win model says. So whole builds can be compared.

    simulation/values.py part <0 to 5>     # reads a sixth of the matches; two at a time
    simulation/values.py fit               # -> data/simulation/values.npz
    simulation/values.py check             # is it the item or the player? do many good items add up?
"""

from __future__ import annotations

import sys
from itertools import pairwise

import numpy as np
from arena import DATA, World
from judge import judges

from deadlock_solved import assets, config
from deadlock_solved.model import BINS, State, WinModel, load_matches

FOLDER = DATA / "values"
TIMES = (600, 900, 1200, 1500, 1800)
LATE = np.array(TIMES) / 600 - 2  # in tens of minutes after 20:00
PARTS = 6
PRICES = (1, 3, 4)  # price tiers next to the second one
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
    held, rest, spread, more, soul = [], [], [], [], []
    for t in TIMES:
        items = np.zeros((n * 12, len(ids)), bool)
        has = (m.b_t <= t) & (m.b_gone > t)
        items[m.b_player[has], m.b_item[has]] = True
        logit = model.logit(np.arange(n), np.full(n, t))[match] * np.where(ours, 1, -1)
        p = 1 / (1 + np.exp(-logit.astype(float)))
        # What a soul more in items does to the log-odds: the win model's own number.
        c = model.coef[np.searchsorted(BINS, t, side="right") - 1, model.fold, 2]
        items_worth = state.item_sum.before(np.arange(n), np.full(n, t)) + 4800
        soul.append(np.mean((10 * c / items_worth)[m.duration > t]))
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
        ids=ids, hero=m.hero, team=m.team, account=m.account, held=np.stack(held),
        rest=np.array(rest, np.float32), spread=np.array(spread, np.float32),
        more=np.array(more, np.float32), soul=soul,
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


def holders(hero, m):
    """Share of this hero's players who hold each item, at each moment."""
    held = [[] for _ in TIMES]
    for f in sorted(FOLDER.glob("part_*.npz")):
        with np.load(f) as z:
            p = np.flatnonzero(z["hero"] == hero)
            all_held, rest = z["held"], z["rest"]
            for k in range(len(TIMES)):
                q = p[np.isfinite(rest[k][p])]
                held[k].append(np.unpackbits(all_held[k][q], axis=-1, count=m))
    return np.stack([np.concatenate(h).mean(0) for h in held])


def evidence(t, account, items, y, w, more, world):
    """What these games say about all items at once: score, information, and noise by player.

    In log-odds, where one number per item fits early and late. Held fixed: match state, souls,
    ranks, how many items of each price. Not held fixed: how much of it is gun, vitality or
    spirit, since a build that is wrong for its hero must show up as bad.
    """
    clean, left = cleaned(t, both(t, items), items, y, w, more, world)
    sums = by_player(account, clean * left[:, None])
    return sums.sum(0), clean.T @ (clean * w[:, None]), sums.T @ sums


def both(t, items):
    """Columns for the two numbers of every item: held, and held times how late it is."""
    return np.column_stack([items, items * LATE[t][:, None].astype(np.float32)])


def by_player(account, x):
    order = np.argsort(account, kind="stable")
    a = account[order]
    return np.add.reduceat(x[order], np.flatnonzero(np.append(True, a[1:] != a[:-1])), axis=0)


def cleaned(t, x, items, y, w, more, world):
    """x and the result with everything taken out that is held fixed (see `evidence`)."""
    tier = np.array([i["tier"] for i in world.items])
    when = np.stack([t == k for k in range(len(TIMES))], 1).astype(float)
    c = [when] + [more * when[:, [k]] for k in range(len(TIMES))]
    c += [both(t, items[:, tier == k].sum(1)[:, None]) for k in np.unique(tier)]
    c, x = np.column_stack(c).astype(float), x.astype(float)
    cw = c * w[:, None]
    inv = np.linalg.pinv(cw.T @ c, rcond=1e-9)
    return x - c @ (inv @ (cw.T @ x)), y - w * (c @ (inv @ (c.T @ y)))


def by_price(t, account, items, y, w, more, world, value):
    """An item of each price next to the same souls in items for 1600, and the noise of that."""
    tier = np.array([i["tier"] for i in world.items])
    when = np.stack([t == k for k in range(len(TIMES))], 1).astype(float)
    count = np.stack([items[:, tier == k].sum(1) for k in PRICES], 1)
    c = np.column_stack(
        [both(t, count), when, *(more * when[:, [k]] for k in range(len(TIMES)))]
    ).astype(float)
    inv = np.linalg.pinv((c * w[:, None]).T @ c, rcond=1e-9)
    y = y - w * (both(t, items) @ value)
    b = inv @ (c.T @ y)
    sums = by_player(account, c * (y - w * (c @ b))[:, None])
    k = 2 * len(PRICES)
    return b[:k], (inv @ (sums.T @ sums) @ inv)[:k, :k]


def settle(b, noise):
    """Every hero's numbers, pulled toward those of all heroes as far as heroes truly differ."""
    v = np.stack([np.diag(n) for n in noise])
    mean = (b / v).sum(0) / (1 / v).sum(0)
    real = np.maximum(((b - mean) ** 2 - v).mean(0), 0)
    return mean + (b - mean) * real / (real + v), real * v / (real + v) + 1 / (1 / v).sum(0)


def pull(score, info, noise, sd):
    """Item effects given what games say and that they are usually this small."""
    n = len(score)
    safe = noise + np.eye(n) * (np.trace(noise) / n * 1e-2 + 1e-9)
    k = np.linalg.solve(safe, info)
    cov = np.linalg.inv(info @ k + np.eye(n) / np.square(sd))
    return cov @ (k.T @ score), cov


def model(score, info, noise, brawl, trust=0.017, shared=0.02, own=0.02, time=0.01):
    """Per hero, both numbers of every item, in log-odds. A source can be switched off with None."""
    m = brawl.shape[1]
    value, cov = np.pad(trust * brawl, ((0, 0), (0, m))), np.zeros_like(info)

    def open_(h):
        return score[h] - info[h] @ value[h]

    every = range(len(score))
    if shared:
        g, c = pull(sum(map(open_, every))[:m], info.sum(0)[:m, :m], noise.sum(0)[:m, :m], shared)
        value[:, :m] += g
        cov[:, :m, :m] += c
    if own:
        for h in every:
            g, c = pull(open_(h)[:m], info[h, :m, :m], noise[h, :m, :m], own)
            value[h, :m] += g
            cov[h, :m, :m] += c
    if time:  # with a little room to correct the first number, which so far stood for all minutes
        sd = np.repeat([0.01, time], m)
        g, c = pull(sum(map(open_, every)), info.sum(0), noise.sum(0), sd)
        value += g
        cov[:, m:] += c[m:]
        cov[:, :m, m:] += c[:m, m:]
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
    score = np.zeros((2, n, 2 * m))
    info, noise = np.zeros((2, 2, n, 2 * m, 2 * m))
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

    best = {"trust": 0.017, "shared": 0.04, "own": 0.03, "time": 0.01}
    grid = {
        "trust": (0.012, 0.017, 0.022),
        "shared": (0.02, 0.03, 0.04, 0.06),
        "own": (0.015, 0.02, 0.03, 0.04),
        "time": (0.003, 0.006, 0.01, 0.015, 0.02, 0.03),
    }
    for _ in range(2):
        for k, values in grid.items():
            best[k] = max(values, key=lambda v: test(**{**best, k: v})[0])
    print("chosen on players not used:", best)
    for text, off in {
        "Street Brawl alone": {"shared": None, "own": None, "time": None},
        "ranked games alone": {"trust": 0.0},
        "Street Brawl + ranked games of all heroes": {"own": None},
        "all three, but no difference between early and late": {"time": None},
        "all three": {},
    }.items():
        gain, size, se = test(**{**best, **off})
        print(f"  {text:51s} explains {gain:6.1f}, size {size:.2f} ± {1.96 * se / 2**0.5:.2f}")
    halves = np.stack([model(score[a], info[a], noise[a], brawl, **best)[0] for a in (0, 1)])
    for h in (88, 2, 11):
        k = [world.at[h]]
        got = np.mean([known(halves[a], score[1 - a], info[1 - a], noise[1 - a], k) for a in (0, 1)], 0)  # fmt: skip
        print(
            f"  {world.heroes[k[0]]['name']}: size {got[1]:.2f} ± {1.96 * got[2] / 2**0.5:.2f} on other players"
        )
    value, cov = model(score.sum(0), info.sum(0), noise.sum(0), brawl, **best)
    price = np.zeros((3, n, 2 * len(PRICES)))
    error = np.zeros((3, n, 2 * len(PRICES), 2 * len(PRICES)))
    for k, h in enumerate(ids):
        t, account, items, y, w, more = rows(parts, h, world)
        half = (account * 2654435761 >> 7) % 2
        for a, v in enumerate([*halves[:, k], value[k]]):
            q = (half == a) | (a == 2)
            price[a, k], error[a, k] = by_price(
                t[q], account[q], items[q], y[q], w[q], more[q], world, v
            )
    got = [settle(price[a], error[a]) for a in range(3)]
    level = np.array([i["tier"] for i in world.items])[:, None] == PRICES
    level = np.kron(np.eye(2), level)
    halves += np.stack([got[a][0] @ level.T for a in (0, 1)])
    value += got[2][0] @ level.T
    cov += np.einsum("ip,hp,jp->hij", level, got[2][1], level)
    for h in (88, 2, 11):
        k = world.at[h]
        text = ", ".join(f"{25 * x:+.2f}" for x in got[2][0][k, : len(PRICES)])
        print(
            f"  {world.heroes[k]['name']}: an item for 800, 3200, 6400 next to 1600s: {text} points"
        )
    np.savez(
        DATA / "values.npz", hero=ids, ids=world.ids, value=value, cov=cov.astype(np.float32),
        halves=halves, games=games, curve=curve, spent=spent,
        soul=np.mean([p["soul"] for p in parts], 0),
    )  # fmt: skip


def check():
    """Values from one half of the players, tried on the other half.

    If better players simply buy better items, players differ as said but a player's own games do
    not. Compared at equal minutes only: what is bought later depends on how the game went.
    """
    world = World(measured=False)
    parts = [dict(np.load(f)) for f in sorted(FOLDER.glob("part_*.npz"))]
    with np.load(DATA / "values.npz") as z:
        ids, halves = list(z["hero"]), z["halves"]
    sums, bands = {}, []
    often = ((0, 0.01), (0.01, 0.03), (0.03, 0.1), (0.1, 2))
    rare = np.zeros((3, len(often), len(often)))  # score, information, noise
    for k, h in enumerate(ids):
        t, account, items, y, w, more = rows(parts, h, world)
        half = (account * 2654435761 >> 7) % 2
        for a in (0, 1):
            q = half == 1 - a
            s, left = cleaned(
                t[q], both(t[q], items[q]) @ halves[a, k], items[q], y[q], w[q], more[q], world
            )
            v = w[q]
            _, person = np.unique(account[q], return_inverse=True)
            _, group = np.unique(account[q] * len(TIMES) + t[q], return_inverse=True)
            each = np.bincount(group, v)
            ms, ml = (np.bincount(group, b) / each for b in (v * s, left))
            for name, x, b in (
                ("between players", ms[group], left),
                ("same player", s - ms[group], left - v * ml[group]),
            ):
                num = np.bincount(person, x * b)
                for who in ("all heroes", *([world.heroes[k]["name"]] if h in (88, 2, 11) else [])):
                    o = sums.setdefault((who, name), np.zeros(3))
                    o += num.sum(), (v * x * x).sum(), (num**2).sum()
            bands.append(np.stack([s, left, v], 1))
            share = np.max([items[q][t[q] == j].mean(0) for j in range(len(TIMES))], 0)
            share = np.tile(share, 2)
            z = both(t[q], items[q])
            z = np.stack([z @ (halves[a, k] * (lo <= share) * (share < hi)) for lo, hi in often], 1)
            z, left = cleaned(t[q], z, items[q], y[q], w[q], more[q], world)
            by = by_player(person, z * left[:, None])
            rare += np.diag(by.sum(0)), z.T @ (z * v[:, None]), by.T @ by
    print("size on other players (1 = as large as said):")
    for (who, name), (a, b, c) in sums.items():
        print(f"  {who:12s} {name:16s} {a / b:.2f} ± {1.96 * c**0.5 / b:.2f}")
    inv = np.linalg.inv(rare[1])
    b, error = inv @ np.diag(rare[0]), np.diag(inv @ rare[2] @ inv) ** 0.5
    print("the same by how many of the hero's players hold an item:")
    for (lo, hi), x, e in zip(often, b, error, strict=True):
        print(f"  {lo:.0%} to {min(hi, 1):.0%}: {x:.2f} ± {1.96 * e:.2f}")
    s, left, v = np.concatenate(bands).T
    print("do many good items add up? players by the sum of their items, points of win rate:")
    edges = np.quantile(s, [0, 0.01, 0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 0.99, 1])
    for lo, hi in pairwise(edges):
        q = (s >= lo) & (s <= hi)
        n = q.sum() / len(TIMES)  # moments of one game are one result
        print(
            f"  said {100 * (v[q] * s[q]).mean():+5.2f}, happened {100 * left[q].mean():+5.2f}"
            f" ± {196 * left[q].std() / n**0.5:.2f}"
        )


if __name__ == "__main__":
    part(int(sys.argv[2])) if sys.argv[1] == "part" else check() if sys.argv[
        1
    ] == "check" else fit()
