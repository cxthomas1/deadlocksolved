"""Ability order, imbue targets, opening buys, sales and situational items."""

from __future__ import annotations

import numpy as np

from .hero import HeroGames
from .model import NEVER

AP_COST = (0, 1, 2, 5)  # unlock, then the three upgrades


def _state_at(g: HeroGames, player, t):
    """Win log-odds at the player's last purchase before t (draft odds if none)."""
    key = g.b_player.astype(np.int64) * 40000 + g.b_t
    at = np.searchsorted(key, player.astype(np.int64) * 40000 + t, side="right") - 1
    ok = (at >= 0) & (g.b_player[at.clip(0)] == player)
    return np.where(ok, g.b_logit[at.clip(0)], g.pre[player])


def compare(g: HeroGames, player, t, option) -> dict[int, dict]:
    """Adjusted win difference of each option against all the others.

    One row per player: the moment they chose. Controls for win probability,
    time and rank at that moment.
    """
    logit = _state_at(g, player, t)
    y = g.won[player] - 1 / (1 + np.exp(-logit))
    tm = t / 600.0
    base = np.column_stack([np.ones(len(y)), logit, tm, tm**2, logit * tm, g.skill[player] / 6])
    out = {}
    for o in np.unique(option):
        d = (option == o).astype(float)
        n = int(d.sum())
        row = {"n": n, "share": float(d.mean()), "est": None, "se": None}
        if n >= 200 and len(d) - n >= 200:
            x = np.column_stack([d, base])
            xtx = np.linalg.pinv(x.T @ x)
            beta = xtx @ (x.T @ y)
            e = y - x @ beta
            cov = xtx @ ((x * e[:, None] ** 2).T @ x) @ xtx
            row["est"], row["se"] = float(100 * beta[0]), float(100 * np.sqrt(cov[0, 0]))
        out[int(o)] = row
    return out


def ability_order(g: HeroGames, signature: tuple[int, ...]) -> dict:
    """The most followed order, one point at a time.

    Each step looks only at players whose four abilities are at exactly the
    current levels, so games that ended early still count for early steps.
    """
    pos = {a: i for i, a in enumerate(signature)}
    ok = np.isin(g.a_id, signature)
    player, t = g.a_player[ok], g.a_t[ok]
    which = np.array([pos[int(a)] for a in g.a_id[ok]], dtype=np.int64)
    start = np.searchsorted(player, np.arange(g.n))
    onehot = np.eye(4, dtype=np.int64)[which]
    cum = np.vstack([np.zeros((1, 4), np.int64), np.cumsum(onehot, 0)])
    level = cum[:-1] - cum[start[player]]  # levels just before this point is spent
    good = level[np.arange(len(which)), which] < 4
    code = (level * np.array([1, 5, 25, 125])).sum(1)

    steps, state = [], np.zeros(4, np.int64)
    while state.sum() < 16:
        here = good & (code == (state * np.array([1, 5, 25, 125])).sum())
        n = int(here.sum())
        if n < 100:
            break
        counts = np.bincount(which[here], minlength=4)
        pick = int(np.argmax(counts))
        second = int(np.argsort(-counts)[1])
        steps.append(
            {
                "ability": signature[pick],
                "level": int(state[pick]),  # 0 = unlock, 1-3 = upgrade tier
                "cost": AP_COST[state[pick]],
                "share": float(counts[pick] / n),
                "n": n,
                "time": float(np.median(t[here & (which == pick)])),
                "alternative": signature[second] if counts[second] > 0.25 * n else None,
                "alternative_share": float(counts[second] / n),
            }
        )
        state[pick] += 1

    # Which ability gets its third upgrade first?
    maxed = good & (level[np.arange(len(which)), which] == 3)
    first = {}
    rows = np.flatnonzero(maxed)
    p_first, idx = np.unique(player[rows], return_index=True)
    rows = rows[idx]
    first = compare(g, p_first, t[rows].astype(np.int64), which[rows])
    return {
        "steps": steps,
        "maxed_first": [
            {"ability": signature[o], **row}
            for o, row in sorted(first.items(), key=lambda kv: -kv[1]["n"])
        ],
    }


def imbues(g: HeroGames) -> dict[int, list[dict]]:
    """For each imbue item: which ability players put it on, and how that did."""
    out = {}
    rows_all = np.flatnonzero(g.index.imbue[g.b_item] & (g.b_imbue > 0))
    for k in np.unique(g.b_item[rows_all]):
        rows = rows_all[g.b_item[rows_all] == k]
        if len(rows) < 50:
            continue
        codes, option = np.unique(g.b_imbue[rows], return_inverse=True)
        res = compare(g, g.b_player[rows], g.b_t[rows].astype(np.int64), option)
        out[int(k)] = sorted(
            ({"ability": int(codes[o]), **r} for o, r in res.items()), key=lambda r: -r["n"]
        )
    return out


def openings(g: HeroGames, top=5) -> list[dict]:
    """First two lane buys as a set: how common, how the lane and the game went."""
    order = np.arange(len(g.b_player)) - np.searchsorted(g.b_player, g.b_player)
    a, b = np.full(g.n, -1), np.full(g.n, -1)
    early = g.b_t < 420
    a[g.b_player[(order == 0) & early]] = g.b_item[(order == 0) & early]
    b[g.b_player[(order == 1) & early]] = g.b_item[(order == 1) & early]
    ok = np.flatnonzero((a >= 0) & (b >= 0))
    n_items = len(g.index)
    code = np.minimum(a, b)[ok] * n_items + np.maximum(a, b)[ok]
    res = compare(g, ok, np.zeros(len(ok), np.int64), code)
    lane = g.nw[ok, 2]  # souls at 9:00
    out = []
    for o, r in sorted(res.items(), key=lambda kv: -kv[1]["n"])[:top]:
        mine = (code == o) & (lane > 0)
        rest = (code != o) & (lane > 0)
        first_a = a[ok][code == o]
        i, j = divmod(o, n_items)
        lead_first = i if (first_a == i).mean() >= 0.5 else j
        r["items"] = [int(lead_first), int(j if lead_first == i else i)]
        if mine.sum() >= 100 and rest.sum() >= 100:
            r["souls9"] = float(lane[mine].mean() - lane[rest].mean())
            r["souls9_se"] = float(
                np.sqrt(lane[mine].var() / mine.sum() + lane[rest].var() / rest.sum())
            )
        out.append(r)
    return out


def sales(g: HeroGames, min_share=0.10) -> list[dict]:
    """Items that owners really sell (not merge), when, and for what."""
    out = []
    truly = (g.b_gone < NEVER) & ~g.b_merged
    key = g.b_player.astype(np.int64) * 40000 + g.b_t
    for k in np.unique(g.b_item[truly]):
        rows = np.flatnonzero(g.b_item == k)
        sold = rows[truly[rows]]
        if len(rows) < 200 or len(sold) < min_share * len(rows):
            continue
        when = g.b_player[sold].astype(np.int64) * 40000 + g.b_gone[sold]
        nxt = np.searchsorted(key, when - 5)
        ok = nxt < len(key)
        ok[ok] &= key[nxt[ok]] <= when[ok] + 60
        repl = np.bincount(g.b_item[nxt[ok]], minlength=len(g.index))
        repl[k] = 0
        best = np.argsort(-repl)[:3]
        out.append(
            {
                "item": int(k),
                "share": float(len(sold) / len(rows)),
                "n": len(rows),
                "time": float(np.median(g.b_gone[sold])),
                "for": [int(i) for i in best if repl[i] >= max(20, 0.05 * len(sold))],
            }
        )
    return sorted(out, key=lambda r: -r["share"] * r["n"])


def triggers(g: HeroGames, item: int, hero_ids: np.ndarray, top=3) -> list[dict]:
    """Enemy heroes that make this item clearly more likely to be bought."""
    has = g.bought_at[:, item] < NEVER
    e = g.enemies
    n1, x1 = e.sum(0), (e & has[:, None]).sum(0)
    n0, x0 = g.n - n1, has.sum() - x1
    p1, p0 = x1 / np.maximum(n1, 1), x0 / np.maximum(n0, 1)
    p = has.mean()
    z = (p1 - p0) / np.sqrt(p * (1 - p) * (1 / np.maximum(n1, 1) + 1 / np.maximum(n0, 1)) + 1e-12)
    lift = p1 / np.maximum(p0, 1e-6)
    good = np.flatnonzero((z > 5) & (lift >= 1.25) & (x1 >= 50))
    return [
        {"hero": int(hero_ids[i]), "lift": float(lift[i]), "rate": float(p1[i])}
        for i in good[np.argsort(-lift[good])][:top]
    ]
