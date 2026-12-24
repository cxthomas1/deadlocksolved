"""Run the analysis for every hero and write data/builds/*.json."""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import config, skills
from .assets import Assets
from .effects import Effects, estimate, shrink
from .hero import HeroGames, ItemIndex
from .http import ApiError
from .model import NEVER
from .path import EFFECT_WEIGHT, PathBuilder, pair_support
from .styles import find_styles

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
    }
    for i in range(len(found)):
        mine = g.subset(label == i)
        fit = g.subset((label == i) & train)
        out["all"].append([estimate(mine, p) for p in (0, 1)])
        out["train"].append([estimate(fit, p) for p in (0, 1)])
    # Checks, on the whole hero.
    rng = np.random.default_rng(hid)
    half = rng.random(g.account.max() + 1) < 0.5
    out["whole"] = estimate(g)
    out["placebo"] = estimate(g, permute=rng)
    out["halves"] = [estimate(g.subset(half[g.account] == h)) for h in (True, False)]
    return out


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


def _held_out(g: HeroGames, builder: PathBuilder, steps) -> list[tuple[float, float]]:
    """Does being closer to this build go with winning more, in unseen games?

    Returns (points of win rate per 0.1 of similarity, standard error) at each
    soul landmark, adjusted for win probability and own state at that moment.
    """
    ix = g.index
    ids = {int(i): n for n, i in enumerate(ix.ids)}
    out = []
    for mark in LANDMARKS:
        target = np.zeros(len(ix), bool)
        reached = [s for s in steps if s.result.total_needed <= mark]
        if reached:
            target[[ids[h] for h in reached[-1].result.held]] = True
        rows = np.flatnonzero((g.b_spent >= mark) & (g.b_spent - g.b_price < mark))
        if len(rows) < 300:
            out.append((np.nan, np.nan))
            continue
        p, t = g.b_player[rows], g.b_t[rows][:, None]
        have = (g.bought_at[p] <= t) & (g.gone_at[p] > t)
        both = have @ (ix.cost * target)
        sim = both / np.maximum(have @ ix.cost + (ix.cost * target).sum() - both, 1)
        logit = g.b_logit[rows]
        y = g.won[p] - 1 / (1 + np.exp(-logit))
        x = np.column_stack(
            [sim * 10, np.ones(len(p)), logit, g.b_share[rows], g.skill[p] / 6, g.b_t[rows] / 600]
        ).astype(float)
        xtx = np.linalg.pinv(x.T @ x)
        beta = xtx @ (x.T @ y)
        e = (y - x @ beta)[:, None] * x
        cov = xtx @ (e.T @ e) @ xtx
        out.append((float(100 * beta[0]), float(100 * np.sqrt(cov[0, 0]))))
    return out


def _validate_pass(args) -> dict:
    """Build from training games only, then score on the held-out fifth."""
    hid, theta = args
    label = np.load(_style_file(hid))
    g = _load(hid)
    out = {"hero": hid, "styles": []}
    for i, th in enumerate(theta):
        fit = g.subset((label == i) & g.train)
        test = g.subset((label == i) & ~g.train)
        row = {}
        for name, weight in (("ours", EFFECT_WEIGHT), ("popular", 0.0)):
            builder = PathBuilder(fit, th, weight)
            row[name] = _held_out(test, builder, builder.build())
        out["styles"].append(row)
    return out


def _item_row(k, phase, eff: list[Effects], post, rate) -> dict:
    e = eff[phase]
    mean, sd = float(post[phase]["mean"][k]), float(post[phase]["sd"][k])
    buys = int(e.buys[k])
    return {
        "mean": round(mean, 2),
        "sd": round(sd, 2),
        "buys": buys,
        "raw": None if np.isnan(e.raw[k]) else round(float(e.raw[k]), 1),
        "before": None if np.isnan(e.before[k]) else round(float(e.before[k]), 1),
        "lead": None if np.isnan(e.lead[k]) else round(float(e.lead[k])),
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
    versus = (
        skills.compare(whole, np.arange(whole.n), np.zeros(whole.n, np.int64), label)
        if len(info["styles"]) > 1
        else {}
    )
    for i, s in enumerate(info["styles"]):
        g = whole.subset(label == i)
        eff, post = info["all"][i], posts[i]
        row = {**s, "games": g.n, "signature": [int(ix.ids[k]) for k in s["signature"]]}
        row["accounts"] = len(np.unique(g.account))
        row["versus"] = versus.get(i)
        if g.n < MIN_STYLE_GAMES:
            row["confidence"] = "not enough data"
            styles.append(row)
            continue
        rate = (g.bought_at < NEVER).mean(0)
        builder = PathBuilder(g, np.stack([p["mean"] for p in post]))
        steps = builder.build()
        final = [ix.pos[h] for h in steps[-1].result.held]
        support, pair = pair_support(g, final)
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
        ][:8]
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


def _posteriors(results: list[dict], key: str):
    """Shrink all hero-style estimates together, separately for each phase."""
    groups = [(r["hero"], i) for r in results for i in range(len(r[key]))]
    fits = []
    for phase in (0, 1):
        est = np.stack([r[key][i][phase].est for r in results for i in range(len(r[key]))])
        se = np.stack([r[key][i][phase].se for r in results for i in range(len(r[key]))])
        fits.append(shrink(est, se))
    out: dict[int, list] = {}
    for row, (hid, _) in enumerate(groups):
        out.setdefault(hid, []).append([{"mean": f["mean"][row], "sd": f["sd"][row]} for f in fits])
    spread = [{"tau": float(f["tau"]), "tau_item": float(f["tau_item"])} for f in fits]
    return out, spread


def _pool(rows: list[tuple[float, float]]) -> dict | None:
    ok = [(e, s) for e, s in rows if np.isfinite(e) and s and s > 0]
    if not ok:
        return None
    e, s = map(np.array, zip(*ok, strict=True))
    w = 1 / s**2
    return {"est": float((w * e).sum() / w.sum()), "se": float(w.sum() ** -0.5), "n": len(ok)}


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
        if e is not None and k is not None and np.isfinite(e.est[k]) and e.buys[k] >= 500:
            a.append(e.est[k])
            b.append(r["wpa"])
            w.append(e.buys[k])
    return {"pairs": len(a), "correlation": _weighted_corr(a, b, w)} if len(a) > 20 else None


def _checks(results, validated, spread, facts, agreement) -> dict:
    z = np.concatenate([r["placebo"].est / r["placebo"].se for r in results])
    z = z[np.isfinite(z)]
    h1 = np.concatenate([r["halves"][0].est for r in results])
    h2 = np.concatenate([r["halves"][1].est for r in results])
    n = np.concatenate([r["whole"].buys for r in results]).astype(float)
    ok = np.isfinite(h1) & np.isfinite(h2) & (n >= 1000)
    whole = [r["whole"] for r in results]
    raw = np.concatenate([e.raw for e in whole])
    before = np.concatenate([e.before for e in whole])
    est = np.concatenate([e.est for e in whole])
    seen = np.isfinite(raw) & np.isfinite(est) & (n >= 1000)
    held = {}
    for i, mark in enumerate(LANDMARKS):
        held[str(mark)] = {
            name: _pool([s[name][i] for v in validated for s in v["styles"]])
            for name in ("ours", "popular")
        }
    return {
        "placebo_z_sd": float(z.std()),
        "placebo_share_beyond_1.96": float((np.abs(z) > 1.96).mean()),
        "split_half_correlation": _weighted_corr(h1[ok], h2[ok], n[ok]),
        "raw_vs_before_correlation": _weighted_corr(raw[seen], before[seen], n[seen]),
        "raw_spread": float(np.sqrt(np.cov(raw[seen], aweights=n[seen]))),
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
    with ProcessPoolExecutor(WORKERS, initializer=_init, initargs=(work, assets)) as pool:
        results = list(pool.map(_effects_pass, heroes))
        log.info("effects done, %.0fs", time.time() - t0)
        posts, spread = _posteriors(results, "all")
        train_posts, _ = _posteriors(results, "train")
        builds = pool.map(_build_pass, [(r["hero"], r, posts[r["hero"]]) for r in results])
        validated = pool.map(
            _validate_pass,
            [
                (r["hero"], [np.stack([p["mean"] for p in s]) for s in train_posts[r["hero"]]])
                for r in results
            ],
        )
        builds, validated = list(builds), list(validated)
    log.info("builds done, %.0fs", time.time() - t0)
    agreement = _api_agreement(client, results, index, facts["first_match"], facts["last_match"])
    checks = _checks(results, validated, spread, facts, agreement)
    out.mkdir(parents=True, exist_ok=True)
    for b in builds:
        (out / f"{b['id']}.json").write_text(json.dumps(b))
    summary = {"facts": facts, "checks": checks, "built_at": int(time.time())}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    log.info("checks: %s", json.dumps({k: v for k, v in checks.items() if k != "win_model"}))
    return summary
