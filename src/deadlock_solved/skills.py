"""Ability order, imbue targets, opening buys, sales and situational items."""

from __future__ import annotations

import numpy as np

from .effects import contrast
from .hero import HeroGames
from .model import NEVER

AP_COST = (0, 1, 2, 5)  # unlock, then the three upgrades
AP_BASE = np.array([1, 5, 25, 125])  # packs four levels into one number


def _state_at(g: HeroGames, player, t):
    """Win log-odds at the player's last purchase before t (draft odds if none)."""
    key = g.b_player.astype(np.int64) * 40000 + g.b_t
    at = np.searchsorted(key, player.astype(np.int64) * 40000 + t, side="right") - 1
    ok = (at >= 0) & (g.b_player[at.clip(0)] == player)
    return np.where(ok, g.b_logit[at.clip(0)], g.pre[player])


def compare(g: HeroGames, player, t, option, souls=None, before=None) -> dict[int, dict]:
    """Each option against all the others, adjusted; see effects.contrast.

    One row per player-game: the moment they chose. Controls for win
    probability, time and rank at that moment, and for who usually chooses it.
    With `souls`, also compares those, in units of ten ("souls" in the result).
    `before` is one more thing to hold fixed that was known before they chose.
    """
    logit = _state_at(g, player, t)
    y = g.won[player] - 1 / (1 + np.exp(-logit))
    tm = t / 600.0
    base = np.column_stack([np.ones(len(y)), logit, tm, tm**2, logit * tm, g.skill[player] / 6])
    if before is not None:
        base = np.column_stack([base, before, before**2])
    base = base[:, np.append(True, base[:, 1:].std(0) > 1e-9)]
    out = {}
    for o in np.unique(option):
        d = option == o
        n = int(d.sum())
        out[int(o)] = {"n": n, "share": float(d.mean())}
        if n >= 200 and len(d) - n >= 200:
            out[int(o)]["contrast"] = vars(contrast(y, d, g.account[player], base=base))
            if souls is not None:
                lane = contrast(souls / 1000, d, g.account[player], base=base)
                out[int(o)]["souls"] = vars(lane)
    return out


def _grow_order(code, which, good, mine) -> list[int]:
    """One point at a time: the most common next point of players in the same state.

    Only players who are at exactly these levels count, so games that ended early
    still count for early steps. `mine` limits it to some players while they last.
    """
    order, state = [], np.zeros(4, np.int64)
    while state.sum() < 16:
        left = np.flatnonzero(state < 4)
        if len(left) == 1:  # only one way to finish
            return order + [int(left[0])] * int(4 - state[left[0]])
        here = good & (code == state @ AP_BASE)
        if (here & mine).sum() >= 100:
            here &= mine
        if here.sum() < 100:
            break
        pick = int(np.argmax(np.bincount(which[here], minlength=4)))
        order.append(pick)
        state[pick] += 1
    return order


def ability_order(g: HeroGames, signature: tuple[int, ...]) -> dict:
    """The point order that most complete games follow closely.

    Going one step at a time can drift into an order that hardly anyone plays
    from start to end. So we also grow one order for each common choice of which
    two abilities to finish first, and add the most common complete orders. We keep
    the one that the most games follow, closely or, which counts for more, exactly.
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
    code = level @ AP_BASE

    # Which abilities get their last upgrade first and second?
    rows = np.flatnonzero(good & (level[np.arange(len(which)), which] == 3))
    p_first, at = np.unique(player[rows], return_index=True)
    first = np.full(g.n, -1)
    first[p_first] = which[rows[at]]
    p_second, at2 = np.unique(player[np.delete(rows, at)], return_index=True)
    second = np.full(g.n, -1)
    second[p_second] = which[np.delete(rows, at)[at2]]
    # Compared as a plan made at the start: when it is finished depends on the game.
    maxed = compare(g, p_first, np.zeros(len(p_first), np.int64), first[p_first])

    def loses(ability):
        c = maxed.get(ability, {}).get("contrast")
        return bool(c) and c["plain"] < -1.96 * c["plain_se"] and c["within"] < 0

    both = second >= 0
    pair = np.where(both, first * 4 + second, -1)
    counts = np.bincount(pair[both], minlength=16) if both.any() else np.zeros(16, int)
    orders = [_grow_order(code, which, good, np.ones(len(which), bool))]
    for c in np.argsort(-counts)[:4]:
        if counts[c] >= max(200, 0.08 * both.sum()) and not loses(int(c) // 4):
            orders.append(_grow_order(code, which, good, pair[player] == c))

    # Complete games: how far is each point order from a candidate, at its worst?
    full = np.flatnonzero(np.bincount(player, minlength=g.n) >= 16)
    theirs = level[start[full][:, None] + np.arange(1, 16)]  # levels before points 2 to 16
    if len(full):
        played = which[start[full][:, None] + np.arange(16)]
        real, times = np.unique(played, axis=0, return_counts=True)
        for r in np.argsort(-times)[:30]:
            last = [int(np.flatnonzero(real[r] == a)[-1]) for a in range(4) if a in real[r]]
            complete = (np.bincount(real[r], minlength=4) == 4).all()
            if times[r] >= 20 and complete and not loses(int(real[r][min(last)])):
                orders.append([int(a) for a in real[r]])
    scored = []
    for order in orders:
        if not order:
            continue
        ours = np.cumsum(np.eye(4, dtype=np.int64)[order], 0)[:15]
        off = np.abs(theirs[:, : len(ours)] - ours[None]).sum(2).max(1) / 2
        near, exact = ((off <= 1).mean(), (off == 0).mean()) if len(full) else (0.0, 0.0)
        scored.append((len(order), float(near), float(exact), order))
    # Longest first, then best followed. Playing it exactly counts for more: being
    # close to many can also mean a compromise that nobody plays.
    _, best_near, exact, best = max(
        scored, key=lambda s: (s[0], s[1] + 2 * s[2]), default=(0, 0.0, 0.0, [])
    )

    steps, state = [], np.zeros(4, np.int64)
    for pick in best:
        here = good & (code == state @ AP_BASE)
        n = int(here.sum())
        counts_now = np.bincount(which[here], minlength=4)
        other = int(np.argmax(np.where(np.arange(4) == pick, -1, counts_now)))
        steps.append(
            {
                "ability": signature[pick],
                "level": int(state[pick]),  # 0 = unlock, 1-3 = upgrade tier
                "cost": AP_COST[state[pick]],
                "share": float(counts_now[pick] / max(n, 1)),
                "n": n,
                "time": float(np.median(t[here & (which == pick)])) if counts_now[pick] else None,
                "alternative": signature[other] if counts_now[other] > 0.25 * n else None,
                "alternative_share": float(counts_now[other] / max(n, 1)),
            }
        )
        state[pick] += 1
    done = [a for a in range(4) if best.count(a) == 4]
    done.sort(key=lambda a: len(best) - 1 - best[::-1].index(a))
    share = counts[done[0] * 4 + done[1]] / max(1, both.sum()) if len(done) >= 2 else None
    return {
        "steps": steps,
        "games": len(full),
        "exact": exact,
        "near": best_near,
        "first_two": [signature[a] for a in done[:2]],
        "first_two_share": None if share is None else float(share),
        "maxed_first": [
            {"ability": signature[o], **row}
            for o, row in sorted(maxed.items(), key=lambda kv: -kv[1]["n"])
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


def openings(g: HeroGames, ours: list[int], top=5) -> list[dict]:
    """First two lane buys as a set: how common, how the lane and the game went.

    The second buy comes around 3:00, and a dearer one is easier to afford when ahead.
    So souls at 3:00 are held fixed; otherwise a good lane would credit the opening.
    `ours` is the pair our own build starts with; it is always in the list.
    """
    order = np.arange(len(g.b_player)) - np.searchsorted(g.b_player, g.b_player)
    a, b = np.full(g.n, -1), np.full(g.n, -1)
    early = g.b_t < 420
    a[g.b_player[(order == 0) & early]] = g.b_item[(order == 0) & early]
    b[g.b_player[(order == 1) & early]] = g.b_item[(order == 1) & early]
    lane = g.nw[:, 2]  # souls at 9:00
    ok = np.flatnonzero((a >= 0) & (b >= 0) & (lane > 0))
    n_items = len(g.index)
    code = np.minimum(a, b)[ok] * n_items + np.maximum(a, b)[ok]
    res = compare(g, ok, np.zeros(len(ok), np.int64), code, lane[ok], g.nw[ok, 0] / 1000)
    mine = min(ours) * n_items + max(ours)
    ranked = sorted(res, key=lambda o: -res[o]["n"])
    keep = ranked[:top] + [o for o in ranked[top:] if o == mine]
    out = []
    for o in keep:
        i, j = divmod(o, n_items)
        lead = i if (a[ok][code == o] == i).mean() >= 0.5 else j
        out.append({**res[o], "items": [int(lead), int(j if lead == i else i)], "ours": o == mine})
    return out


def sales(g: HeroGames) -> dict[int, dict]:
    """How often owners really sell each item (not merge it), when, and for what."""
    out = {}
    truly = (g.b_gone < NEVER) & ~g.b_merged
    key = g.b_player.astype(np.int64) * 40000 + g.b_t
    for k in np.unique(g.b_item[truly]):
        rows = np.flatnonzero(g.b_item == k)
        sold = rows[truly[rows]]
        when = g.b_player[sold].astype(np.int64) * 40000 + g.b_gone[sold]
        nxt = np.searchsorted(key, when - 5)
        ok = nxt < len(key)
        ok[ok] &= key[nxt[ok]] <= when[ok] + 60
        repl = np.bincount(g.b_item[nxt[ok]], minlength=len(g.index))
        repl[k] = 0
        best = np.argsort(-repl)[:3]
        out[int(k)] = {
            "share": float(len(sold) / len(rows)),
            "n": len(rows),
            "time": float(np.median(g.b_gone[sold])),
            "for": [int(i) for i in best if repl[i] >= max(20, 0.05 * len(sold))],
        }
    return out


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
