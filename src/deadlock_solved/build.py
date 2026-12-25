"""Run the analysis for every hero and write data/builds/*.json."""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import config, skills
from .assets import Assets
from .effects import Effects, contrast, estimate, selection_sd, settle, shrink, shrink_to_mean
from .hero import HeroGames, ItemIndex
from .http import ApiError
from .model import NEVER
from .path import PathBuilder, least_combined, overlap
from .styles import (
    LANDMARK,
    by_size,
    describe,
    early_build,
    find_styles,
    held_at_end,
    name_styles,
)

log = logging.getLogger(__name__)
WORKERS = 4
MIN_STYLE_GAMES = 1000  # below this: "not enough data"
MIN_BUYS = 300  # fewer purchases than this say nothing about an effect
LANDMARKS = (12_000, 20_000, 28_000)
SAME_BUILD = 0.70  # styles whose builds are at least this alike are shown as one

_ctx: dict = {}


def _init(work: Path, assets: Assets):
    _ctx.update(work=work, assets=assets, index=ItemIndex(assets.catalog))


def _load(hid: int, subset="all") -> HeroGames:
    return HeroGames(_ctx["work"] / f"{hid}.npz", _ctx["index"], subset)


def _style_file(hid: int) -> Path:
    return _ctx["work"] / f"{hid}.styles.npy"


def _styles(g: HeroGames) -> np.ndarray:
    """Style of each player, after merging groups that end up with the same build.

    Groups are found from early purchases only. Some of them just start differently,
    so we grow the popular build of each and join those that hardly differ, both at
    the souls where styles are told apart and at the end of a typical game.
    """
    label = find_styles(g)
    none = np.zeros((2, len(g.index)))
    paths: dict[int, tuple] = {}
    while (count := label.max() + 1) > 1:
        for i in range(count):
            if i not in paths:
                b = PathBuilder(g.subset(label == i), none, effect_weight=0)
                paths[i] = (b.build(), b.final_median)
        alike = {
            (i, j): np.mean(
                [
                    overlap(paths[i][0], paths[j][0], g.index, souls)
                    for souls in (LANDMARK, min(paths[i][1], paths[j][1]))
                ]
            )
            for i in range(count)
            for j in range(i + 1, count)
        }
        i, j = max(alike, key=alike.get)
        if alike[i, j] < SAME_BUILD:
            break
        label = np.where(label == j, i, label)
        new = by_size(label, early_build(g)[1])
        moved = {int(label[p]): int(new[p]) for p in np.unique(label, return_index=True)[1]}
        paths = {moved[k]: v for k, v in paths.items() if k not in (i, j)}
        label = new
    return label


def _effects_pass(hid: int) -> dict:
    """Styles, then raw effects: all games, training games, and the checks."""
    g = _load(hid)
    label = _styles(g).astype(np.int8)
    count = int(label.max()) + 1
    np.save(_style_file(hid), label)
    train = g.train
    out = {
        "hero": hid,
        "styles": [{"share": s.share, "spend": s.spend} for s in describe(g, label)],
        "all": [],
        "train": [],
        "test": [],
        "style_train": _over_popular(g.subset(train), label[train], count),
        "style_train_at_10": _over_popular(g.subset(train), label[train], count, 600),
    }
    for i in range(count):
        mine = g.subset(label == i)
        fit = g.subset((label == i) & train)
        later = g.subset((label == i) & ~train)
        out["all"].append([estimate(mine, p) for p in (0, 1)])
        out["test"].append([estimate(later, p) for p in (0, 1)])
        out["train"].append([estimate(fit, p) for p in (0, 1)])
    hero_ids = np.array(sorted(_ctx["assets"].heroes))
    rate = (g.bought_at < NEVER).mean(0)
    out["triggers"] = {
        int(k): t for k in np.flatnonzero(rate >= 0.03) if (t := skills.triggers(g, k, hero_ids))
    }
    facing = {
        k: g.enemies[:, np.isin(hero_ids, [r["hero"] for r in t])].any(1)
        for k, t in out["triggers"].items()
    }
    out["whole"] = estimate(g, facing=facing)
    # Checks, on the whole hero.
    rng = np.random.default_rng(hid)
    half = rng.random(g.account.max() + 1) < 0.5
    out["placebo"] = estimate(g, permute=rng)
    out["halves"] = [estimate(g.subset(half[g.account] == h)) for h in (True, False)]
    return out


def _versus(g: HeroGames, label, pick: int) -> dict | None:
    """One style against all the hero's other styles.

    Games that ended before the souls that define a style (1-3%) are left out:
    their style would be a guess, and that guess depends on how badly it went.
    """
    p = np.flatnonzero(early_build(g)[1])
    return skills.compare(g, p, np.zeros(len(p), np.int64), label[p]).get(pick)


def _over_popular(g: HeroGames, label, count: int, t: int = 0) -> list[dict | None]:
    """Each other style directly against the most played one (style 0).

    With t > 0 the match state at that second is held fixed as well.
    """
    out: list[dict | None] = [None]
    reached = early_build(g)[1]
    for i in range(1, count):
        p = np.flatnonzero(((label == 0) | (label == i)) & reached)
        out.append(skills.compare(g, p, np.full(len(p), t, np.int64), label[p]).get(i))
    return out


def _cross_check(start: list[dict | None], at_10: list[dict | None]) -> None:
    """Take back a "clearly" that a second look at the same style does not support.

    * players: the plain comparison of all players clearly points the other way.
    * state: a gain that is no longer clear once the match state at 10:00 is held
      fixed too may come from winning players drifting into the style.
    """
    for a, b in zip(start, at_10, strict=True):
        e = a.get("effect") if a else None
        if not e or not e["verdict"].startswith("clearly"):
            continue
        later = b.get("effect") if b else None
        if e["mean"] * e["plain"] < 0 and abs(e["plain"]) > 1.96 * e["plain_se"]:
            e["verdict"], e["why"] = "checks disagree", "players"
        elif e["mean"] > 0 and not (later and later["verdict"] == "clearly helps"):
            e["verdict"], e["why"] = "checks disagree", "state"
            e["at_10"] = later and {k: later[k] for k in ("mean", "sd")}


def _best_style(over_popular: list[dict | None]) -> int:
    """The style to show first: the most played one unless another clearly beats it."""
    good = [
        (r["effect"]["mean"], i)
        for i, r in enumerate(over_popular)
        if r and r.get("effect") and r["effect"]["verdict"] == "clearly helps"
    ]
    return max(good)[1] if good else 0


def _verdict(mean: float, sd: float, buys: int, rate: float = 0.0) -> str:
    if buys < MIN_BUYS or not np.isfinite(sd):
        return "not enough data"
    if rate > 0.85:
        return "standard pick"  # nearly everyone buys it: nothing to compare with
    z = mean / sd
    if z > 1.96:
        return "clearly helps"
    if z > 1:
        return "leans good"
    if z < -1.96:
        return "clearly worse"
    if z < -1:
        return "leans worse"
    return "too close to call"


def _similarity(g: HeroGames, steps, mark: int):
    """How close each player's items are to a build when they reach `mark` souls."""
    ix = g.index
    target = np.zeros(len(ix), bool)
    reached = [s for s in steps if s.result.total_needed <= mark]
    if reached:
        target[[ix.pos[h] for h in reached[-1].result.held]] = True
    rows = np.flatnonzero((g.b_spent >= mark) & (g.b_spent - g.b_price < mark))
    p, t = g.b_player[rows], g.b_t[rows][:, None]
    have = (g.bought_at[p] <= t) & (g.gone_at[p] > t)
    both = have @ (ix.cost * target)
    return rows, both / np.maximum(have @ ix.cost + (ix.cost * target).sum() - both, 1)


def _held_out(g: HeroGames, steps, rival=None) -> list[dict | None]:
    """Does being closer to this build go with winning more, in unseen games?

    The unit is the closest tenth of players against the typical one, in points of
    win rate at each soul landmark, adjusted for win probability and own state at
    that moment and for who plays that way. With a `rival` build, similarity to
    that one is held fixed, and the unit is what then still sets players apart.
    """
    out = []
    for mark in LANDMARKS:
        rows, sim = _similarity(g, steps, mark)
        if len(rows) < 300 or sim.std() < 1e-6:
            out.append(None)
            continue
        p = g.b_player[rows]
        logit = g.b_logit[rows]
        y = g.won[p] - 1 / (1 + np.exp(-logit))
        base = [np.ones(len(p)), logit, g.b_share[rows], g.skill[p] / 6, g.b_t[rows] / 600]
        free = sim
        if rival is not None:
            base.append(_similarity(g, rival, mark)[1])
            x = np.column_stack(base)
            free = sim - x @ np.linalg.lstsq(x, sim, rcond=None)[0]
        unit = free[free >= np.quantile(free, 0.9)].mean() - np.median(free)
        if unit < 0.03:  # the two builds hardly differ here
            out.append(None)
            continue
        c = contrast(y, sim / unit, g.account[p], base=np.column_stack(base))
        out.append({**vars(c), "typical": float(np.median(sim)), "unit": float(unit)})
    return out


def _by_phase(eff: list[Effects], post: list[dict]):
    """Effect, error and source phase per item, for lane and later.

    An item hardly bought in one of the two phases uses the estimate of the other.
    """
    buys = np.stack([np.nan_to_num(e.buys) for e in eff])
    source = np.arange(2)[:, None].repeat(buys.shape[1], 1)
    source = np.where((buys < MIN_BUYS) & (buys[::-1] >= MIN_BUYS), 1 - source, source)
    mean = np.take_along_axis(np.stack([p["mean"] for p in post]), source, 0)
    sd = np.take_along_axis(np.stack([p["sd"] for p in post]), source, 0)
    return mean, sd, source


def _validate_pass(args) -> dict:
    """Build from training games only, then score on the held-out fifth."""
    hid, eff, posts, pick = args
    label = np.load(_style_file(hid))
    g = _load(hid)
    out = {"hero": hid, "inside": [], "pick": None, "pick over popular": None}
    chosen = None
    none = np.zeros((2, len(g.index)))
    for i, post in enumerate(posts):
        fit = g.subset((label == i) & g.train)
        test = g.subset((label == i) & ~g.train)
        steps = PathBuilder(fit, *_by_phase(eff[i], post)[:2]).build()
        usual = PathBuilder(fit, none, effect_weight=0).build()
        chosen = steps if i == pick else chosen
        out["inside"].append(
            {
                "ours": _held_out(test, steps),
                "popular": _held_out(test, usual),
                "ours beyond popular": _held_out(test, steps, usual),
            }
        )
    # What a popularity-only site would show: one path for the whole hero.
    popular = PathBuilder(g.subset(g.train), none, effect_weight=0).build()
    test = g.subset(~g.train)
    out["ours"] = _held_out(test, chosen)
    out["popular"] = _held_out(test, popular)
    out["ours beyond popular"] = _held_out(test, chosen, popular)
    if len(posts) > 1:
        out["pick"] = _versus(test, label[~g.train], pick)
        out["pick over popular"] = _over_popular(test, label[~g.train], len(posts))[pick]
    return out


def _num(x, digits=2):
    return None if not np.isfinite(x) else round(float(x), digits)


def _confidence(g: HeroGames, steps, end: float) -> tuple[str, dict]:
    """How well the build is backed up to the end of a typical game, and by what."""
    early = [s for s in steps if s.result.total_needed <= end]
    similar = [s.similar for s in early]
    held = [g.index.pos[h] for h in early[-1].result.held]
    together, lift, pair, fewest = least_combined(g, held)
    support = {
        "similar": int(np.median(similar)),
        "least_similar": int(min(similar)),
        "least_item": early[int(np.argmin(similar))].item,
        "pair": together,
        "pair_lift": round(lift, 2),
        "pair_items": pair,
        "fewest_together": fewest,
    }
    if g.n >= 5000 and np.median(similar) >= 400 and min(similar) >= 150 and fewest >= 100:
        return "high", support
    ok = np.median(similar) >= 150 and min(similar) >= 50 and fewest >= 25
    return "medium" if ok else "low", support


def _alike_from(mine, theirs, index, curve_time, end: float) -> float | None:
    """From when on two builds hold mostly the same items, if they ever do."""
    since = None
    for souls in range(4_000, int(end) + 1, 1_000):
        if overlap(mine, theirs, index, souls) < 0.6:
            since = None
        elif since is None:
            since = souls
    return None if since is None else curve_time(since)


def _build_pass(args) -> dict:
    hid, info, posts, counters = args
    assets, ix = _ctx["assets"], _ctx["index"]
    label = np.load(_style_file(hid))
    whole = _load(hid)
    count = len(info["styles"])
    over_popular = _over_popular(whole, label, count)
    at_10 = _over_popular(whole, label, count, 600)
    games = [whole.subset(label == i) for i in range(count)]
    own = np.stack([(g.bought_at < NEVER).mean(0) for g in games])
    by_phase = [_by_phase(info["all"][i], posts[i]) for i in range(count)]
    builders = [PathBuilder(g, mean, sd) for g, (mean, sd, _) in zip(games, by_phase, strict=True)]
    paths = [b.build() if b.g.n >= MIN_STYLE_GAMES else [] for b in builders]
    late = [held_at_end(g, 0.95 * b.final_median) for g, b in zip(games, builders, strict=True)]
    names, signature = name_styles(late, own, [[s.item for s in p] for p in paths], ix)
    styles = []
    for i, (g, b, steps) in enumerate(zip(games, builders, paths, strict=True)):
        row = {
            **info["styles"][i],
            "late": late[i],
            "name": names[i],
            "signature": [int(ix.ids[k]) for k in signature[i]],
            "games": g.n,
            "accounts": len(np.unique(g.account)),
            "over_popular": over_popular[i],
            "over_popular_at_10": at_10[i],
            "confidence": "not enough data",
        }
        if steps:
            row |= _style_page(g, b, steps, info["all"][i], by_phase[i], own[i], info, counters)
            row["abilities"] = skills.ability_order(g, assets.signature[hid])
            for j in range(count):
                if i != j and paths[j]:
                    end = min(b.final_median, builders[j].final_median)
                    since = _alike_from(steps, paths[j], ix, b.time_at, end)
                    if since is not None:
                        row["alike"] = {"style": j, "from": since}
        styles.append(row)
    return {
        "id": hid,
        "name": assets.heroes[hid]["name"],
        "games": whole.n,
        "accounts": len(np.unique(whole.account)),
        "emissary": bool((whole.badge < config.MIN_BADGE).any()),
        "oracle_games": int((whole.badge >= config.MIN_BADGE).sum()),
        "first": int(whole.start.min()),
        "last": int(whole.start.max()),
        "styles": styles,
    }


def _style_page(g, builder, steps, eff, by_phase, rate, info, counters) -> dict:
    """Everything the page shows about one style, with item ids."""
    ix = g.index
    mean, sd, source = by_phase
    ids = [int(i) for i in ix.ids]
    sold = skills.sales(g)

    def effect(k, phase) -> dict:
        e = eff[source[phase, k]]
        m, s, buys = float(mean[phase, k]), float(sd[phase, k]), int(e.buys[k])
        return {
            "mean": round(m, 2),
            "sd": round(s, 2),
            "buys": buys,
            "raw": _num(e.raw[k], 1),
            "before": _num(e.before[k], 1),
            "verdict": _verdict(m, s, buys, rate[k]),
        }

    def sale(k) -> dict:
        r = sold.get(k)
        return {
            "item": ids[k],
            **({**r, "for": [ids[x] for x in r["for"]]} if r else {"share": 0.0}),
        }

    spent = np.zeros(g.n)
    np.maximum.at(spent, g.b_player, g.b_spent)

    def reached(s) -> dict:
        """How many games get this far, and how many of those have the item."""
        far = spent >= min(s.result.total_needed, builder.cap)
        own = float((g.bought_at[far, s.item] < NEVER).mean()) if far.any() else 0.0
        return {"reach": round(float(far.mean()), 3), "reach_rate": round(own, 3)}

    path = [
        {
            "item": ids[s.item],
            "price": s.result.price,
            "total": s.result.total_needed,
            "time": s.result.afford_s,
            "slots": s.slots,
            "held": len(s.result.held),
            "sell": [sale(k) for k in s.sell],
            "from": [x.id for x in s.result.merged],
            "skips": [ids[k] for k in s.parts],
            "becomes": [{"item": ids[k], "share": round(r, 3)} for k, r in s.becomes],
            "share": round(min(s.share, 1), 3),
            "similar": s.similar,
            "rate": round(float(rate[s.item]), 3),
            **reached(s),
            "effect": effect(s.item, s.phase),
            "ahead_of": None if s.ahead_of is None else ids[s.ahead_of],
            "ahead_share": round(s.ahead_share, 3),
            "alternatives": [
                {
                    "item": ids[a["item"]],
                    "share": round(min(a["share"], 1), 3),
                    "effect": effect(a["item"], a["phase"]),
                }
                for a in s.alternatives
                if a["share"] >= 0.15
            ],
            "spent": s.result.spent,
        }
        for s in steps
    ]
    confidence, support = _confidence(g, steps, builder.final_median)
    support["least_item"] = ids[support["least_item"]]
    support["pair_items"] = [ids[k] for k in support["pair_items"]]

    in_path = {s.item for s in steps}
    sells = {k for s in steps for k in s.sell}
    other = []
    for k in map(int, np.argsort(-rate)):
        part = any(ix.contains[p, k] for p in in_path)
        if k not in in_path and not part and rate[k] >= 0.12:
            phase = 0 if np.nan_to_num(eff[0].buys[k]) > np.nan_to_num(eff[1].buys[k]) else 1
            when = eff[phase].when[k]
            other.append(
                {
                    "item": ids[k],
                    "rate": round(float(rate[k]), 3),
                    "time": None if np.isnan(when) else float(when),
                    "effect": effect(k, phase),
                }
            )
    return {
        "path": path,
        "final": steps[-1].result.held,
        "typical_end": round(builder.final_median),
        "curve": [
            [int(t), round(float(v))]
            for t, v in zip(builder.curve_t, builder.curve_nw, strict=True)
        ],
        "confidence": confidence,
        "support": support,
        "imbues": {
            str(ids[k]): [r for r in rows if r["share"] >= 0.03][:3]
            for k, rows in skills.imbues(g).items()
        },
        "openings": [
            {**o, "items": [ids[k] for k in o["items"]]}
            for o in skills.openings(g, [s.item for s in steps[:2]])
        ],
        "sales": sorted(
            (
                sale(k)
                for k, r in sold.items()
                if k not in sells and r["share"] >= 0.10 and r["n"] >= max(200, 0.05 * g.n)
            ),
            key=lambda r: -r["share"],
        )[:8],
        "situational": other[:16],
        "counters": [
            {
                "item": ids[k],
                "in_path": k in in_path,
                "rate": round(float(rate[k]), 3),
                "heroes": info["triggers"][k],
                "effect": counters.get(k),
            }
            for k in sorted(info["triggers"], key=lambda k: -rate[k])
            if rate[k] >= 0.05
        ],
    }


def _posteriors(results: list[dict], key: str, inflate: float):
    """Settle and shrink all hero-style estimates together, for each phase."""
    owner = [r["hero"] for r in results for _ in r[key]]
    fits, spread = [], []
    for phase in (0, 1):
        rows = [e[phase] for r in results for e in r[key]]
        select = selection_sd(
            np.concatenate([e.gap for e in rows]), np.concatenate([e.gap_var for e in rows])
        )
        pairs = [e.settled(select) for e in rows]
        fit = shrink(np.stack([p[0] for p in pairs]), inflate * np.stack([p[1] for p in pairs]))
        fits.append(fit)
        spread.append(
            {"selection": select, "tau": float(fit["tau"]), "tau_item": float(fit["tau_item"])}
        )
    out: dict[int, list] = {}
    for row, hid in enumerate(owner):
        out.setdefault(hid, []).append([{"mean": f["mean"][row], "sd": f["sd"][row]} for f in fits])
    return out, spread


def _counter_effects(results: list[dict], inflate: float) -> tuple[dict, dict]:
    """Effect of answering an enemy: each item in games that have that enemy.

    The gain over games without the enemy is noisy for a single item, so it is
    pulled toward the average gain of all such items and added to the item's effect.
    """
    whole = [r["whole"] for r in results]
    select = selection_sd(
        np.concatenate([e.gap for e in whole]), np.concatenate([e.gap_var for e in whole])
    )
    pairs = [e.settled(select) for e in whole]
    fit = shrink(np.stack([p[0] for p in pairs]), inflate * np.stack([p[1] for p in pairs]))
    rows = [
        (i, k, f)
        for i, e in enumerate(whole)
        for k, f in e.facing.items()
        if min(f[4], f[5] - f[4]) >= MIN_BUYS and f[1] > 0 and f[3] > 0
    ]
    out: dict[int, dict] = {r["hero"]: {} for r in results}
    if len(rows) < 5:
        return out, {"n": len(rows)}
    f = np.array([r[2] for r in rows], float)
    gain, gain_sd, average, error = shrink_to_mean(
        f[:, 0] - f[:, 2], inflate * np.hypot(f[:, 1], f[:, 3])
    )
    for (i, k, raw), g, g_sd in zip(rows, gain, gain_sd, strict=True):
        without = 1 - raw[4] / raw[5]
        mean = float(fit["mean"][i, k] + without * g)
        sd = float(np.hypot(fit["sd"][i, k], without * g_sd))
        out[results[i]["hero"]][k] = {
            "mean": round(mean, 2), "sd": round(sd, 2), "buys": int(raw[4]),
            "verdict": _verdict(mean, sd, raw[4]),
        }  # fmt: skip
    return out, {"n": len(rows), "average_gain": average, "average_gain_se": error}


def _settle_family(rows: list[dict], shares=True) -> dict | None:
    """Turn raw contrasts of one kind (openings, imbues, ...) into final numbers.

    Same idea as for items: discount player quality, then shrink toward zero by
    how much real spread this kind of choice shows over all heroes.
    """
    rows = [r for r in rows if r and "contrast" in r]
    if not rows:
        return None
    c = {k: np.array([r["contrast"][k] for r in rows], float) for k in rows[0]["contrast"]}
    select = selection_sd(c["gap"], c["gap_var"])
    est, se = settle(c["within"], c["within_se"], c["gap"], c["gap_var"], c["cov"], select)
    ok = np.isfinite(est) & (se > 0)
    tau2 = max(1e-3, selection_sd(est[ok], se[ok] ** 2) ** 2) if ok.any() else 0.0
    for i, r in enumerate(rows):
        del r["contrast"]
        if not ok[i]:
            continue
        keep = tau2 / (tau2 + se[i] ** 2)
        mean, sd = keep * est[i], np.sqrt(keep) * se[i]
        r["effect"] = {
            "mean": _num(mean), "sd": _num(sd),
            "verdict": _verdict(mean, sd, r["n"], r["share"] if shares else 0),
            "plain": _num(c["plain"][i]), "plain_se": _num(c["plain_se"][i]),
            "within": _num(c["within"][i]), "within_se": _num(c["within_se"][i]),
        }  # fmt: skip
    return {"selection": select, "tau": float(np.sqrt(tau2)), "n": len(rows)}


def _pool(rows: list[dict | None]) -> dict | None:
    """Precision-weighted average of one contrast over all hero styles."""
    rows = [r for r in rows if r and np.isfinite(r["within"]) and r["within_se"] > 0]
    if not rows:
        return None
    out = {"n": len(rows)}
    for key in ("typical", "unit"):
        if key in rows[0]:
            out[key] = float(np.mean([r[key] for r in rows]))
    for part in ("plain", "within"):
        e = np.array([r[part] for r in rows])
        w = 1 / np.array([r[f"{part}_se"] for r in rows]) ** 2
        out[part], out[f"{part}_se"] = float((w * e).sum() / w.sum()), float(w.sum() ** -0.5)
    return out


def _weighted_corr(a, b, w) -> float:
    ma, mb = np.average(a, weights=w), np.average(b, weights=w)
    cov = np.average((a - ma) * (b - mb), weights=w)
    return float(
        cov / np.sqrt(np.average((a - ma) ** 2, weights=w) * np.average((b - mb) ** 2, weights=w))
    )


def _api_agreement(client, results, index, since: int, until: int) -> dict | None:
    """Compare with the API's own item WPA for the same days and ranks."""
    day = 86400
    params = {
        "bucket": "hero",
        "min_average_badge": config.MIN_BADGE,
        "min_unix_timestamp": -(-since // day) * day,
        "max_unix_timestamp": until // day * day - 1,
        "half_life_days": 0,
        "min_purchases": 500,
    }
    try:
        rows = client.get_json(f"{config.API}/v1/analytics/item-wpa-stats", params)
    except ApiError as exc:
        log.warning("API item WPA not available: %s", exc)
        return None
    whole = {r["hero"]: r["whole"] for r in results}
    a, b, w = [], [], []
    for r in rows:
        e, k = whole.get(r["bucket"]), index.pos.get(r["item_id"])
        if e is not None and k is not None and np.isfinite(e.plain[k]) and e.buys[k] >= 500:
            a.append(e.plain[k])
            b.append(r["wpa"])
            w.append(e.buys[k])
    return {"pairs": len(a), "correlation": _weighted_corr(a, b, w)} if len(a) > 20 else None


def _placebo_z(results) -> np.ndarray:
    z = np.concatenate([r["placebo"].within / r["placebo"].within_se for r in results])
    return z[np.isfinite(z)]


def _same_at_10(start: list[dict | None], later: list[dict | None]) -> dict | None:
    """Do style gaps survive holding the match state at 10:00 fixed?

    If a style only looked good because winning players drift into it, they would not.
    """
    pairs = [
        (a["contrast"]["plain"], b["contrast"]["plain"])
        for a, b in zip(start, later, strict=True)
        if a and b and "contrast" in a and "contrast" in b
    ]
    if len(pairs) < 5:
        return None
    a, b = np.array(pairs).T
    r = float(np.corrcoef(a, b)[0, 1])
    return {"n": len(a), "correlation": r, "mean_change": float(np.abs(a - b).mean())}


def _labels_later(results, train_posts, spread) -> dict:
    """What items rated on the first 80% of games did in the last 20%, by rating.

    Scored with the same kind of estimate as the rating itself (`settled`), and with
    the same-player part alone. The plain effect would still contain player quality.
    """
    seen: dict[str, list] = {}
    for r in results:
        for i, post in enumerate(train_posts[r["hero"]]):
            for phase in (0, 1):
                then, later, p = r["train"][i][phase], r["test"][i][phase], post[phase]
                est, se = later.settled(spread[phase]["selection"])
                ok = np.isfinite(est) & (se > 0) & (then.buys >= MIN_BUYS)
                for k in np.flatnonzero(ok):
                    verdict = _verdict(p["mean"][k], p["sd"][k], then.buys[k])
                    row = p["mean"][k], est[k], se[k], later.within[k], later.within_se[k]
                    seen.setdefault(verdict, []).append(row)
    out = {}
    for verdict, rows in seen.items():
        promised, est, se, within, within_se = np.array(rows, float).T
        w, v = 1 / se**2, 1 / within_se**2
        out[verdict] = {
            "n": len(rows),
            "promised": float(np.average(promised, weights=w)),
            "later": float(np.average(est, weights=w)),
            "later_se": float(w.sum() ** -0.5),
            "within": float(np.average(within, weights=v)),
            "within_se": float(v.sum() ** -0.5),
        }
    return out


def _checks(results, validated, spread, facts, agreement) -> dict:
    z = _placebo_z(results)
    h1 = np.concatenate([r["halves"][0].plain for r in results])
    h2 = np.concatenate([r["halves"][1].plain for r in results])
    n = np.concatenate([r["whole"].buys for r in results]).astype(float)
    ok = np.isfinite(h1) & np.isfinite(h2) & (n >= 1000)
    whole = [r["whole"] for r in results]
    raw = np.concatenate([e.raw for e in whole])
    before = np.concatenate([e.before for e in whole])
    plain = np.concatenate([e.plain for e in whole])
    within = np.concatenate([e.within for e in whole])
    seen = np.isfinite(raw) & np.isfinite(within) & (n >= 1000)
    held = {}
    for i, mark in enumerate(LANDMARKS):
        held[str(mark)] = {
            name: _pool([v[name][i] for v in validated])
            for name in ("ours", "popular", "ours beyond popular")
        }
        held[str(mark)] |= {
            f"{name}, inside a style": _pool([s[name][i] for v in validated for s in v["inside"]])
            for name in ("ours", "popular", "ours beyond popular")
        }
    held["picked in training"] = [v["hero"] for v in validated if v["pick over popular"]]
    held["recommended style"] = {
        name: _pool([v[key]["contrast"] for v in validated if v[key] and "contrast" in v[key]])
        for name, key in (("over others", "pick"), ("over popular", "pick over popular"))
    }
    return {
        "placebo_z_sd": float(z.std()),
        "placebo_share_beyond_1.96": float((np.abs(z) > 1.96).mean()),
        "split_half_correlation": _weighted_corr(h1[ok], h2[ok], n[ok]),
        "raw_vs_before_correlation": _weighted_corr(raw[seen], before[seen], n[seen]),
        "raw_spread": float(np.sqrt(np.cov(raw[seen], aweights=n[seen]))),
        "plain_vs_within_correlation": _weighted_corr(plain[seen], within[seen], n[seen]),
        "effect_spread": spread,
        "held_out": held,
        "api_wpa": agreement,
        "win_model": facts["win_model"],
    }


def run(work: Path, assets: Assets, facts: dict, client, out: Path) -> dict:
    index = ItemIndex(assets.catalog)
    # Biggest heroes first, so that no worker is left with a large one at the end.
    heroes = sorted(assets.heroes, key=lambda h: -(work / f"{h}.npz").stat().st_size)
    t0 = time.time()
    # One math thread per worker: more would only fight over the same cores.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    fresh = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(WORKERS, fresh, _init, (work, assets)) as pool:
        saved = work / "effects.pkl"  # `model.prepare` starts from an empty folder
        if saved.exists():
            results = pickle.loads(saved.read_bytes())
        else:
            results = list(pool.map(_effects_pass, heroes))
            saved.write_bytes(pickle.dumps(results))
        log.info("effects done, %.0fs", time.time() - t0)
        # Shuffled labels should give z-scores with spread 1. If they spread more,
        # our errors are too small, so widen them by that much.
        inflate = max(1.0, float(_placebo_z(results).std()))
        posts, spread = _posteriors(results, "all", inflate)
        train_posts, train_spread = _posteriors(results, "train", inflate)
        counters, counter_facts = _counter_effects(results, inflate)
        for kind in ("style_train", "style_train_at_10"):
            _settle_family([row for r in results for row in r[kind]], shares=False)
        for r in results:
            _cross_check(r["style_train"], r["style_train_at_10"])
        builds = pool.map(
            _build_pass, [(r["hero"], r, posts[r["hero"]], counters[r["hero"]]) for r in results]
        )
        validated = pool.map(
            _validate_pass,
            [
                (
                    r["hero"],
                    r["train"],
                    train_posts[r["hero"]],
                    _best_style(r["style_train"]),
                )
                for r in results
            ],
        )
        builds, validated = list(builds), list(validated)
    styles = [s for b in builds for s in b["styles"]]
    gaps = [s["over_popular"] for s in styles]
    gaps_at_10 = [s.pop("over_popular_at_10") for s in styles]
    at_10 = _same_at_10(gaps, gaps_at_10)
    openings = [o for s in styles for o in s.get("openings", [])]
    lane = [
        {"contrast": o.pop("souls"), "n": o["n"], "share": o["share"], "opening": o}
        for o in openings
        if "souls" in o
    ]
    families = {
        "styles": _settle_family(gaps, shares=False),
        "openings": _settle_family(openings),
        "lane souls": _settle_family(lane, shares=False),
        "maxed_first": _settle_family(
            [m for s in styles if "abilities" in s for m in s["abilities"]["maxed_first"]]
        ),
        "imbues": _settle_family(
            [r for s in styles for rows in s.get("imbues", {}).values() for r in rows]
        ),
    }
    _settle_family(gaps_at_10, shares=False)
    _cross_check(gaps, gaps_at_10)
    for r in lane:
        if e := r.get("effect"):  # back to souls
            r["opening"]["souls9"] = {k: e[k] * 10 if k in ("mean", "sd") else e[k] for k in e}
    log.info("builds done, %.0fs", time.time() - t0)
    agreement = _api_agreement(client, results, index, facts["first_match"], facts["last_match"])
    checks = _checks(results, validated, spread, facts, agreement)
    checks["families"], checks["error_inflation"] = families, inflate
    checks["styles_given_10_minutes"] = at_10
    checks["counters"] = counter_facts
    checks["labels_later"] = _labels_later(results, train_posts, train_spread)
    out.mkdir(parents=True, exist_ok=True)
    for b in builds:
        b["recommended"] = _best_style([s["over_popular"] for s in b["styles"]])
        (out / f"{b['id']}.json").write_text(json.dumps(b))
    summary = {"facts": facts, "checks": checks, "built_at": int(time.time())}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    log.info("checks: %s", json.dumps({k: v for k, v in checks.items() if k != "win_model"}))
    return summary
