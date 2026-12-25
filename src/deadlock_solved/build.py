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
from .effects import Effects, contrast, estimate, selection_sd, settle, shrink
from .hero import HeroGames, ItemIndex
from .http import ApiError
from .model import NEVER
from .path import PathBuilder, overlap, rarest_pair
from .styles import early_build, find_styles

log = logging.getLogger(__name__)
WORKERS = 4
MIN_STYLE_GAMES = 1000  # below this: "not enough data"
LANDMARKS = (12_000, 20_000, 28_000)

_ctx: dict = {}


def _init(work: Path, assets: Assets):
    _ctx.update(work=work, assets=assets, index=ItemIndex(assets.catalog))


def _load(hid: int, subset="all") -> HeroGames:
    return HeroGames(_ctx["work"] / f"{hid}.npz", _ctx["index"], subset)


def _style_file(hid: int) -> Path:
    return _ctx["work"] / f"{hid}.styles.npy"


def _effects_pass(hid: int) -> dict:
    """Styles, then raw effects: all games, training games, and the checks."""
    g = _load(hid)
    found = find_styles(g)
    label = np.zeros(g.n, np.int8)
    for i, s in enumerate(found):
        label[s.members] = i
    np.save(_style_file(hid), label)
    train = g.train
    out = {
        "hero": hid,
        "styles": [
            {"name": s.name, "share": s.share, "spend": s.spend, "signature": s.signature}
            for s in found
        ],
        "all": [],
        "train": [],
        "style_train": _over_popular(g.subset(train), label[train], len(found)),
    }
    for i in range(len(found)):
        mine = g.subset(label == i)
        fit = g.subset((label == i) & train)
        out["all"].append([estimate(mine, p) for p in (0, 1)])
        out["train"].append([estimate(fit, p) for p in (0, 1)])
    # Checks, on the whole hero.
    rng = np.random.default_rng(hid)
    half = rng.random(g.account.max() + 1) < 0.5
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
    out["placebo"] = estimate(g, permute=rng)
    out["halves"] = [estimate(g.subset(half[g.account] == h)) for h in (True, False)]
    return out


def _versus(g: HeroGames, label, count: int) -> list[dict | None]:
    """Each style against the hero's other styles, one contrast per style.

    Games that ended before the souls that define a style (1-3%) are left out:
    their style would be a guess, and that guess depends on how badly it went.
    """
    if count < 2:
        return [None]
    p = np.flatnonzero(early_build(g)[1])
    rows = skills.compare(g, p, np.zeros(len(p), np.int64), label[p])
    return [rows.get(i) for i in range(count)]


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


def _best_style(over_popular: list[dict | None]) -> int:
    """The style to show first: the most played one unless another clearly beats it."""
    good = [
        (r["effect"]["mean"], i)
        for i, r in enumerate(over_popular)
        if r and r.get("effect") and r["effect"]["verdict"] == "clearly helps"
    ]
    return max(good)[1] if good else 0


def _verdict(mean: float, sd: float, buys: int, rate: float) -> str:
    if buys < 300 or not np.isfinite(sd):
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

    Points of win rate per 0.1 of similarity at each soul landmark, adjusted for
    win probability and own state at that moment and for who plays that way.
    With a `rival` build, similarity to that one is held fixed.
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
        if rival is not None:
            other = _similarity(g, rival, mark)[1]
            if np.abs(other - sim).max() < 1e-9:
                out.append(None)
                continue
            base.append(other * 10)
        c = contrast(y, sim * 10, g.account[p], base=np.column_stack(base))
        out.append({**vars(c), "typical": float(sim.mean())})
    return out


def _validate_pass(args) -> dict:
    """Build from training games only, then score on the held-out fifth."""
    hid, theta, pick = args
    label = np.load(_style_file(hid))
    g = _load(hid)
    out = {"hero": hid, "inside": [], "pick": None, "pick over popular": None}
    chosen = None
    for i, th in enumerate(theta):
        fit = g.subset((label == i) & g.train)
        test = g.subset((label == i) & ~g.train)
        steps = PathBuilder(fit, th).build()
        chosen = steps if i == pick else chosen
        out["inside"].append(_held_out(test, steps))
    # What a popularity-only site would show: one path for the whole hero.
    popular = PathBuilder(g.subset(g.train), np.zeros_like(theta[0]), 0.0).build()
    test = g.subset(~g.train)
    out["ours"] = _held_out(test, chosen)
    out["popular"] = _held_out(test, popular)
    out["ours beyond popular"] = _held_out(test, chosen, popular)
    if len(theta) > 1:
        out["pick"] = _versus(test, label[~g.train], len(theta))[pick]
        out["pick over popular"] = _over_popular(test, label[~g.train], len(theta))[pick]
    return out


def _num(x, digits=2):
    return None if not np.isfinite(x) else round(float(x), digits)


def _item_row(k, phase, eff: list[Effects], post, rate) -> dict:
    e = eff[phase]
    mean, sd = float(post[phase]["mean"][k]), float(post[phase]["sd"][k])
    buys = int(e.buys[k])
    return {
        "mean": round(mean, 2),
        "sd": round(sd, 2),
        "buys": buys,
        "raw": _num(e.raw[k], 1),
        "before": _num(e.before[k], 1),
        "lead": _num(e.lead[k], 0),
        "plain": _num(e.plain[k]),
        "within": _num(e.within[k]),
        "within_se": _num(e.within_se[k]),
        "verdict": _verdict(mean, sd, buys, rate),
    }


def _confidence(games: int, steps, support: int) -> str:
    if games < MIN_STYLE_GAMES:
        return "not enough data"
    similar = float(np.median([s.similar for s in steps])) if steps else 0
    if games >= 5000 and similar >= 400 and support >= 100:
        return "high"
    return "medium" if similar >= 150 and support >= 25 else "low"


def _build_pass(args) -> dict:
    hid, info, posts = args
    assets, ix = _ctx["assets"], _ctx["index"]
    label = np.load(_style_file(hid))
    whole = _load(hid)
    hero_ids = np.array(sorted(assets.heroes))
    styles = []
    versus = _versus(whole, label, len(info["styles"]))
    over_popular = _over_popular(whole, label, len(info["styles"]))
    at_10 = _over_popular(whole, label, len(info["styles"]), 600)
    for i, s in enumerate(info["styles"]):
        g = whole.subset(label == i)
        eff, post = info["all"][i], posts[i]
        row = {**s, "games": g.n, "signature": [int(ix.ids[k]) for k in s["signature"]]}
        row["accounts"] = len(np.unique(g.account))
        row["versus"], row["over_popular"] = versus[i], over_popular[i]
        row["over_popular_at_10"] = at_10[i]
        if g.n < MIN_STYLE_GAMES:
            row["confidence"] = "not enough data"
            styles.append(row)
            continue
        rate = (g.bought_at < NEVER).mean(0)
        builder = PathBuilder(g, np.stack([p["mean"] for p in post]))
        steps = builder.build()
        final = [ix.pos[h] for h in steps[-1].result.held]
        support, lift, pair = rarest_pair(g, final)
        imb = skills.imbues(g)
        in_path = {s.item for s in steps}

        def item(k, phase, eff=eff, post=post, rate=rate):
            return _item_row(k, phase, eff, post, rate[k])

        row["path"] = [
            {
                "item": int(ix.ids[s.item]),
                "price": s.result.price,
                "total": s.result.total_needed,
                "time": s.result.afford_s,
                "slots": s.slots,
                "held": len(s.result.held),
                "sell": [i.id for i in s.result.sold],
                "from": [i.id for i in s.result.merged],
                "share": round(min(s.share, 1), 3),
                "similar": s.similar,
                "rate": round(float(rate[s.item]), 3),
                "effect": item(s.item, s.phase),
                "alternatives": [
                    {
                        "item": int(ix.ids[a["item"]]),
                        "share": round(min(a["share"], 1), 3),
                        "effect": item(a["item"], s.phase),
                    }
                    for a in s.alternatives
                    if a["share"] >= 0.15
                ],
                "spent": s.result.spent,
            }
            for s in steps
        ]
        row["final"] = steps[-1].result.held
        row["support"] = {
            "pair": support,
            "items": [int(ix.ids[k]) for k in pair] if pair else [],
        }
        row["typical_end"] = round(builder.final_median)
        row["curve"] = [
            [int(t), round(float(v))]
            for t, v in zip(builder.curve_t, builder.curve_nw, strict=True)
        ]
        row["confidence"] = _confidence(g.n, steps, support)
        row["imbues"] = {
            str(ix.ids[k]): [r for r in rows if r["share"] >= 0.03][:3] for k, rows in imb.items()
        }
        row["openings"] = [
            {**o, "items": [int(ix.ids[k]) for k in o["items"]]} for o in skills.openings(g)
        ]
        row["abilities"] = skills.ability_order(g, assets.signature[hid])
        row["sales"] = [
            {**r, "item": int(ix.ids[r["item"]]), "for": [int(ix.ids[k]) for k in r["for"]]}
            for r in skills.sales(g)
        ]
        situational = []
        for k in np.argsort(-rate):
            k = int(k)
            if k in in_path or rate[k] < 0.03 or any(ix.contains[p, k] for p in in_path):
                continue
            trig = skills.triggers(g, k, hero_ids)
            if rate[k] >= 0.12 or trig:
                phase = 0 if np.nan_to_num(eff[0].buys[k]) > eff[1].buys[k] else 1
                when = eff[phase].when[k]
                situational.append(
                    {
                        "item": int(ix.ids[k]),
                        "rate": round(float(rate[k]), 3),
                        "time": None if np.isnan(when) else float(when),
                        "effect": item(k, phase),
                        "triggers": trig,
                    }
                )
        row["situational"] = situational[:16]
        row["path_triggers"] = {
            str(ix.ids[k]): t for k in in_path if (t := skills.triggers(g, k, hero_ids))
        }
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


def _settle_family(rows: list[dict]) -> dict | None:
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
            "mean": _num(mean), "sd": _num(sd), "verdict": _verdict(mean, sd, r["n"], r["share"]),
            "plain": _num(c["plain"][i]), "within": _num(c["within"][i]),
            "within_se": _num(c["within_se"][i]),
        }  # fmt: skip
    return {"selection": select, "tau": float(np.sqrt(tau2)), "n": len(rows)}


def _pool(rows: list[dict | None]) -> dict | None:
    """Precision-weighted average of one contrast over all hero styles."""
    rows = [r for r in rows if r and np.isfinite(r["within"]) and r["within_se"] > 0]
    if not rows:
        return None
    out = {"n": len(rows)}
    if "typical" in rows[0]:
        out["typical"] = float(np.mean([r["typical"] for r in rows]))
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


def _same_at_10(styles) -> dict | None:
    """Do style gaps survive holding the match state at 10:00 fixed?

    If a style only looked good because winning players drift into it, they would not.
    """
    pairs = []
    for s in styles:
        start, later = s.get("over_popular"), s.pop("over_popular_at_10", None)
        if start and later and "contrast" in start and "contrast" in later:
            pairs.append((start["contrast"]["plain"], later["contrast"]["plain"]))
    if len(pairs) < 5:
        return None
    a, b = np.array(pairs).T
    r = float(np.corrcoef(a, b)[0, 1])
    return {"n": len(a), "correlation": r, "mean_change": float(np.abs(a - b).mean())}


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
        held[str(mark)]["inside a style"] = _pool([s[i] for v in validated for s in v["inside"]])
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
        "plain_vs_within_slope": float(
            np.polyfit(plain[seen], within[seen], 1, w=np.sqrt(n[seen]))[0]
        ),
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
        train_posts, _ = _posteriors(results, "train", inflate)
        _settle_family([row for r in results for row in r["style_train"]])
        builds = pool.map(_build_pass, [(r["hero"], r, posts[r["hero"]]) for r in results])
        validated = pool.map(
            _validate_pass,
            [
                (
                    r["hero"],
                    [np.stack([p["mean"] for p in s]) for s in train_posts[r["hero"]]],
                    _best_style(r["style_train"]),
                )
                for r in results
            ],
        )
        builds, validated = list(builds), list(validated)
    styles = [s for b in builds for s in b["styles"]]
    at_10 = _same_at_10(styles)
    families = {
        "styles": _settle_family([s["versus"] for s in styles]),
        "styles_over_popular": _settle_family([s["over_popular"] for s in styles]),
        "openings": _settle_family([o for s in styles for o in s.get("openings", [])]),
        "maxed_first": _settle_family(
            [m for s in styles if "abilities" in s for m in s["abilities"]["maxed_first"]]
        ),
        "imbues": _settle_family(
            [r for s in styles for rows in s.get("imbues", {}).values() for r in rows]
        ),
    }
    log.info("builds done, %.0fs", time.time() - t0)
    agreement = _api_agreement(client, results, index, facts["first_match"], facts["last_match"])
    checks = _checks(results, validated, spread, facts, agreement)
    checks["families"], checks["error_inflation"] = families, inflate
    checks["styles_given_10_minutes"] = at_10
    out.mkdir(parents=True, exist_ok=True)
    for b in builds:
        b["recommended"] = _best_style([s["over_popular"] for s in b["styles"]])
        (out / f"{b['id']}.json").write_text(json.dumps(b))
    summary = {"facts": facts, "checks": checks, "built_at": int(time.time())}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    log.info("checks: %s", json.dumps({k: v for k, v in checks.items() if k != "win_model"}))
    return summary
