"""How each shown build goes on when a game runs long: up to the souls of the last level.

`build.py` and `bytype.py` end an order about where games usually end. This stage takes each
of those orders as it is and works out the purchases after it. It runs last, only reads what
the others left behind and writes to its own folder, so it cannot change them.

The same path builder replays the order exactly, then goes on. It learns only from games of
that build that got further than the order does. Where those run out it goes on from there
with fewer of its rules, then with other long games of the hero, and in the end with the
item that most of those players own. So every order gets there, whatever the patch or meta.

Two other ways were tried on unseen players: to move towards what players hold in the end,
and to buy what most players still without it go on to buy. Both gave purchases and sales
that fewer real players make.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
import pickle
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import build, bytype, render, skills
from .assets import Assets
from .economy import BASE_SLOTS, MAX_ACTIVES, MAX_SLOTS, SELL_REFUND
from .hero import HeroGames
from .model import NEVER
from .path import PathBuilder, PathStep

log = logging.getLogger(__name__)

START_SOULS = 600  # every player starts with these; the API's level costs leave them out
LAST_LEVEL = 49_200  # if the API should not say
# Rules of the builder that no longer hold (see `TypeBuilder.lift`), from strict to loose.
# This late every item comes later than usual, so that one never holds.
RULES = ((0, np.inf, np.inf), (0, 0, np.inf))
FEW = 40  # look at the furthest spend that this many of the games got to
# So many games of the build have to go on, or others of the hero are asked. For a type those
# are the ones that went on with it: with up to about 100 own games they fit unseen players
# of the type better. For a style the others play it differently, so they come last.
TRUST, TRUST_TYPE = 10, 100
OWN = 20  # show the build's own numbers from so many games on
STAYS = 0.5  # never buy this late what fewer of its owners still have in the end
ALSO, MOST = 0.3, 0.5  # name what else so many players hold at the last level
TESTS = 20  # tell how well this does on unseen players if so many builds could be tried


def last_level(assets: Assets) -> int:
    """The net worth at which a player reaches the last level."""
    levels = [h.get("level_info") or {} for h in assets.heroes.values()]
    gold = max((x.get("required_gold") or 0 for lv in levels for x in lv.values()), default=0)
    return gold + START_SOULS if gold else LAST_LEVEL


class Longer(bytype.TypeBuilder):
    """Replays `saved` steps with their sales and slots, then goes on to `top`.

    From there on it never sells what cost more than the item it buys, nor what was bought
    after the first `shown` steps, and an item type that has to stay ahead does so.
    """

    def __init__(self, pool, theta, sd, income, kind, saved, shown: int, top: int, lift):
        pos = pool.index.pos
        start = [pos[p["item"]] for p in saved]
        super().__init__(pool, theta, sd, income, kind, start, 0, lift)
        self.sold = [[pos[x["item"]] for x in p["sell"]] for p in saved]
        count = [len(bytype._inventory(saved[: i + 1], np.inf)) for i in range(len(saved))]
        # The saved order fits its slots; all that matters is that it sells when it did.
        self.slots = [n if s else max(n, BASE_SLOTS) for n, s in zip(count, self.sold, strict=True)]
        self.old = np.isin(np.arange(len(self.ix)), start[:shown])
        self.top = self.final_median = float(top)
        self.stays = _stays(pool)
        self.usual = self.opens, self.has_rate

    def _neighbours(self, held, spent):
        out = super()._neighbours(held, spent)
        if not held.any():  # the builder starts over a few times
            self.cap, self.floor = self.top, self.slots[-1]
        self.opens, self.has_rate = self.usual
        if self.step < len(self.start):  # nothing may stand in the way of these
            n = len(self.ix)
            self.opens, self.has_rate, self.closes = np.zeros(n), np.ones(n), np.full(n, np.inf)
            self.clash, self.worse = np.zeros_like(self.clash), np.zeros_like(self.worse)
        elif len(out[0]):
            # Open slots never go down again, here as in the builder.
            self.floor = self._open_slots(out[0], out[1], out[5], self.floor)
            sales, fits = self._ways(held)
            frees = held.sum() < self.floor or (self.ix.contains & held).any(1)
            self.banned |= np.where(frees, ~fits, ~sales.any(1)) | (self.stays < STAYS)
        return out

    def _ways(self, held) -> tuple[np.ndarray, np.ndarray]:
        """(items, items) what may be sold for each item, and whether it fits with no sale."""
        ix, value = self.ix, bytype._by_type(self.ix)
        parts = ix.contains & held
        may = held & self.old & ~parts & (ix.cost < ix.cost[:, None])
        if self.kind is None:
            return may, np.ones(len(ix), bool)
        after = value[held].sum(0) - parts @ value + value
        return may & _leads_with(after[:, None] - value, self.kind), _leads_with(after, self.kind)

    def _open_slots(self, players, e, weight, floor, ahead=1):
        if self.step < len(self.slots):
            return self.slots[self.step]
        return PathBuilder._open_slots(self, players, e, weight, floor, ahead)

    def _sale(self, held, buying, *rest):
        if self.step < len(self.sold):
            k = self.sold[self.step][0]
        else:
            may = self._ways(held)[0][buying]
            k = _sell(may if may.any() else held, self.stays, self.ix)
        self.cap += self.ix.cost[k] * SELL_REFUND  # the refund can be spent, too
        return k

    def _in_the_way(self, held, spent):
        return np.zeros(len(self.ix), bool)  # seen to in `_neighbours`, with the sale


# -- the purchases -----------------------------------------------------------
def _spent(g: HeroGames) -> np.ndarray:
    """Souls each player spent in all."""
    out = np.zeros(g.n)
    np.maximum.at(out, g.b_player, g.b_spent)
    return out


def _got_to(use: np.ndarray, far: np.ndarray, souls: float) -> np.ndarray:
    """Those of the games that got to these souls. If hardly any did, the furthest ones."""
    most = np.sort(far[use])[-min(FEW, use.sum()) :]
    return use & (far >= min(souls, most[0] if len(most) else 0))


def _stays(g: HeroGames) -> np.ndarray:
    """Of the players who ever bought an item, the share that still has it, or something
    built from it, when the game ends (1 if hardly anyone bought it)."""
    has = g.bought_at < NEVER
    keeps = _with_parts(has & (g.gone_at >= NEVER), g.index)
    owners = has.sum(0)
    return np.where(owners >= 10, (keeps & has).sum(0) / np.maximum(owners, 1), 1.0)


def _with_parts(held: np.ndarray, ix) -> np.ndarray:
    """Players (rows) who hold each item or something built from it."""
    return held.astype(np.float32) @ (ix.contains | np.eye(len(ix), dtype=bool)) > 0


def _sell(may: np.ndarray, stays: np.ndarray, ix) -> int:
    """What owners give up most often. On unseen players that fits better than what the
    fewest of them hold: few may own an item, but those who do keep it."""
    return int(np.argmin(np.where(may, stays + 1e-6 * ix.cost, np.inf)))


def _trust(kind: int | None) -> int:
    return TRUST if kind is None else TRUST_TYPE


def _others(g: HeroGames, saved: list[dict], kind: int | None) -> np.ndarray:
    """Whom to ask where the games of a build run out: for a type those that went on with it."""
    if kind is not None:
        more = (g.b_spent > saved[-1]["total"]) & (g.index.slot[g.b_item] == kind)
        went = np.bincount(g.b_player[more], minlength=g.n) > 0
        if went.sum() >= FEW:
            return went
    return np.ones(g.n, bool)


def _saved(step: PathStep) -> dict:
    """A new step in the shape of a saved one."""
    r = step.result
    return {
        "item": r.item.id,
        "price": r.price,
        "total": r.total_needed,
        "sell": [{"item": x.id} for x in r.sold],
        "from": [x.id for x in r.merged],
        "becomes": step.becomes,
    }


def _leads_with(value: np.ndarray, kind: int) -> np.ndarray:
    """Is this type clearly ahead? The last axis of `value` holds the three types."""
    lead = value[..., kind] - np.delete(value, kind, -1).max(-1)
    return lead >= bytype.LEAD * value.sum(-1)


def _most_owned(g: HeroGames, past, saved: list[dict], shown: int, kind) -> dict | None:
    """The next step if nobody shows the way: the item that most of these players own.

    Counted is what they still have in the end, not what they bought early and sold again.
    """
    ix, value, n = g.index, bytype._by_type(g.index), len(g.index)
    held = np.isin(ix.ids, list(bytype._inventory(saved, np.inf)))
    sold = np.isin(ix.ids, [x["item"] for p in saved for x in p["sell"]])
    old = np.isin(ix.ids, [p["item"] for p in saved[:shown]])
    gone = np.isin(ix.ids, [p["item"] for p in saved]) | ix.contains[held].any(0)
    gone |= ix.contains[:, sold].any(1)
    end = g.subset(past)
    keeps = (end.bought_at < NEVER) & (end.gone_at >= NEVER)
    stays = _stays(end)
    slots = np.clip(np.median(keeps.sum(1)), max(BASE_SLOTS, held.sum()), MAX_SLOTS)
    for k in np.lexsort((-keeps.mean(0), stays < STAYS)):
        parts = ix.contains[k] & held
        after = held & ~parts | (np.arange(n) == k)
        if gone[k] or (after & ix.active).sum() > MAX_ACTIVES:
            continue
        mix, sell = value[after].sum(0), []
        if after.sum() > slots or not (kind is None or _leads_with(mix, kind)):
            may = held & old & ~parts & (ix.cost < ix.cost[k])
            if kind is not None:
                may &= _leads_with(mix - value, kind)
            if not may.any():
                continue
            sell = [_sell(may, stays, ix)]
        price = int(ix.cost[k] - ix.cost[parts].sum())
        return {
            "item": int(ix.ids[k]),
            "price": price,
            "total": round(saved[-1]["total"] + price - ix.cost[sell].sum() * SELL_REFUND),
            "sell": [{"item": int(ix.ids[x])} for x in sell],
            "from": [int(x) for x in ix.ids[parts]],
            "becomes": [],
        }
    return None


def go_on(g: HeroGames, mine, saved: list[dict], top: int, kind, theta, sd) -> list[dict]:
    """The purchases after a saved order until `top` souls, in the shape of saved ones.

    mine: the games of this build. kind: the item type that has to stay ahead, if any.
    `others` marks a purchase that other games of the hero had to help with.
    """
    income, far = bytype._income(g), _spent(g)
    trust = _trust(kind)
    others, path = _others(g, saved, kind), list(saved)

    def grow(rows, lift) -> list[dict]:
        weight = bytype._fair_weights(g.account[rows], np.ones(len(rows)))
        pool = bytype._repeat(g, bytype._times(g.n, rows, weight))
        b = Longer(pool, theta, sd, income, kind, path, len(saved), top, lift)
        return [_saved(s) for s in b.build()[len(path) :]]

    while path[-1]["total"] < top:
        spent = sum(p["price"] for p in path)
        own = np.flatnonzero(mine & (far > spent))
        past = _got_to(others, far, spent + 1)
        rest, new = np.flatnonzero(past), []
        for rows, lift in [(r, x) for r in (own, rest) for x in RULES]:
            if len(rows) >= (1 if rows is rest else trust) and (new := grow(rows, lift)):
                break
        else:  # one item that most of them own, then ask the players of this build again
            rows, step = rest, _most_owned(g, past, path, len(saved), kind)
            if not step:
                break
            new = [step]
        path += [p | {"others": rows is rest} for p in new]
    return path[len(saved) :]


# -- what the page shows -----------------------------------------------------
def _held_at(g: HeroGames, souls: float):
    """The players who spent this much, and what each held at that moment."""
    rows = np.flatnonzero((g.b_spent >= souls) & (g.b_spent - g.b_price < souls))
    who, when = g.b_player[rows], g.b_t[rows][:, None]
    return who, (g.bought_at[who] <= when) & (g.gone_at[who] > when)


def _page(g: HeroGames, mine, saved: list[dict], top: int, kind, theta, sd) -> dict:
    """The late part of one build with item ids. Counted on real games, each once.

    From a few games on, the build's own games tell better what its players do than others,
    also for a type. Where others helped to choose an item, their numbers are given as well.
    """
    ix, far, value = g.index, _spent(g), bytype._by_type(g.index)
    late = go_on(g, mine, saved, top, kind, theta, sd)
    path, others = [*saved, *late], _others(g, saved, kind)
    has, before = g.bought_at < NEVER, g.b_spent - g.b_price
    worse = theta[1] < -1.96 * sd[1]
    imbues = skills.imbues(g) | skills.imbues(g.subset(mine))

    def there(souls) -> tuple[np.ndarray, np.ndarray, bool]:
        """Who got this far: of this build, of all that may help, and if the first are few."""
        own = mine & (far >= souls)
        return own, _got_to(others, far, souls), own.sum() < OWN

    def share(use, k) -> dict:
        return {"rate": round(float(has[use, k].mean()), 3), "games": int(use.sum())}

    def mix(steps) -> np.ndarray:
        held = bytype._inventory(steps, np.inf)
        return value[[ix.pos[i] for i in held]].sum(0)

    spent, short = sum(p["price"] for p in saved), False
    out, clock = [], max((p.get("time") or 0 for p in saved), default=0)
    for i, p in enumerate(late):
        spent += p["price"]
        own, asked, few = there(spent)
        use, k = asked if few else own, ix.pos[p["item"]]
        when = g.b_t[(g.b_spent >= spent) & (before < spent) & use[g.b_player]]
        # The players counted can change from step to step; the clock must not run back.
        clock = max(clock, float(np.median(when))) if len(when) and clock is not None else None
        row = p | {"time": clock, "others": bool(few), "worse": bool(worse[k])} | share(use, k)
        if p["others"] and not few:
            row["asked"] = share(asked, k)
        if p["others"] or few:
            short |= bool(far[asked].min() < spent)
        later = [ix.pos[x["item"]] for x in late[i + 1 :]]
        row["becomes"] = [
            {"item": int(ix.ids[u]), "share": round(float(r), 3)}
            for u, r in p["becomes"]
            if not ix.contains[later, k].any()
        ]
        if rows := imbues.get(k):
            row["imbue"] = rows[0]["ability"]
        if kind is not None and p["sell"]:  # was it sold for the slot or for the type?
            unsold = [*path[: len(saved) + i], p | {"sell": []}]
            row["for_type"] = not _leads_with(mix(unsold), kind)
        out.append(row)

    # What else do players hold at the last level?
    held = bytype._inventory(path, np.inf)
    have = np.isin(ix.ids, list(held))
    own, asked, few = there(top)
    use = asked if few else own
    level = min(top, far[use].min())
    rate = _held_at(g.subset(use), level)[1].mean(0)
    ours = {i for h in held for i in ix.catalog.ancestors(h)} | {p["item"] for p in path}
    also = []
    for k in map(int, np.argsort(-rate, kind="stable")):
        with_it = mix(path) + value[k] - value[ix.contains[k] & have].sum(0)
        fits = kind is None or bool(_leads_with(with_it, kind))
        if rate[k] < (ALSO if fits else MOST) or int(ix.ids[k]) in ours or use.sum() < FEW:
            continue
        row = {"item": int(ix.ids[k]), "rate": round(float(rate[k]), 3)}
        also.append(row | {"worse": bool(worse[k]), "fits": fits})
    return {
        "after": _key(saved),
        "path": out,
        "final": sorted(held, key=[p["item"] for p in path].index),
        "reach": round(float((far[mine] >= top).mean()), 4) if mine.any() else None,
        "games": int(use.sum()),
        "others": bool(few),
        "went_on": not others.all(),  # were the others only those who went on with the type?
        "short": short,  # hardly any of the others got that far either
        "level": round(float(level)),
        "also": also[:6],
    }


def _key(path: list[dict]) -> list:
    """What identifies an order: a late part only belongs to exactly this one."""
    return [[p["item"], [x["item"] for x in p["sell"]]] for p in path]


# -- running it --------------------------------------------------------------
def _whole(path: list[dict]) -> SimpleNamespace:
    """A finished order as one step, for `build._similarity`."""
    held = bytype._inventory(path, np.inf)
    return SimpleNamespace(result=SimpleNamespace(total_needed=0, held=held))


def _went_on(g: HeroGames, stop: float, top: float) -> tuple[np.ndarray, int]:
    """Of the players without an item at `stop` souls: the share that has it at `top`."""
    early, now = _held_at(g, stop)
    late, then = _held_at(g, top)
    row = np.full(g.n, -1)
    row[early] = np.arange(len(early))
    both = row[late] >= 0
    now, then = _with_parts(now[row[late[both]]], g.index), _with_parts(then[both], g.index)
    return (then & ~now).sum(0) / np.maximum((~now).sum(0), 1), int(both.sum())


def _test(g: HeroGames, mine, saved: list[dict], top: int, theta, sd) -> dict | None:
    """Work the late part out from half of the players. How well does it fit the others?"""
    half = np.random.default_rng(0).random(g.account.max() + 1)[g.account] < 0.5
    seen, hidden = g.subset(mine & half), g.subset(mine & ~half)
    stop = sum(p["price"] for p in saved)
    (guess, a), (buys, b) = _went_on(seen, stop, top), _went_on(hidden, stop, top)
    if min(a, b) < 20:
        return None
    late = go_on(g.subset(half), mine[half], saved, top, None, theta, sd)
    ix, path, picks = g.index, [*saved, *late], []
    for k in [ix.pos[p["item"]] for p in late]:
        rivals = ~np.isin(ix.ids, [p["item"] for p in path]) & (ix.cost == ix.cost[k])
        if rivals.any():  # ours, the one most bought by the players seen, and the average one
            best = int(np.argmax(np.where(rivals, guess, -1)))
            picks.append([float(x) for x in (buys[k], buys[best], buys[rivals].mean())])
    like = [float(build._similarity(hidden, [_whole(x)], top)[1].mean()) for x in (saved, path)]
    return {"like": like, "buys": picks}


def _hero_pass(args) -> dict:
    hid, saved, types, eff, post, own, top = args
    g = build._load(hid)
    bytype._check_items(g, hid, saved["styles"])
    theta, sd, _ = build._by_phase(eff, post)
    style, (kinds, _) = np.load(build._style_file(hid)), bytype.label(g)
    far = _spent(g)
    out = {"id": hid, "tabs": {}, "types": {}, "tests": []}
    out |= {"games": g.n, "reached": int((far >= top).sum())}
    for i, s in enumerate(saved["styles"]):
        if s.get("path"):
            # The numbers of this very style, which the page shows as well.
            mean, err, _ = build._by_phase(*own[i])
            out["tabs"][i] = _page(g, style == i, s["path"], top, None, mean, err)
            if s["path"][-1]["total"] < top:
                out["tests"].append(_test(g, style == i, s["path"], top, mean, err))
    for name, x in types.items():
        if "path" in x:
            kind = list(bytype.TYPES).index(name) if name in bytype.TYPES else None
            mine = bytype._is(kinds, kind)
            out["types"][name] = _page(g, mine, x["path"], top, kind, theta, sd)
    return out


def run(work: Path, assets: Assets, builds: Path, types: Path, out: Path) -> dict:
    """Write <out>/<hero>.json and summary.json. Changes nothing in the other folders."""
    t0, top = time.time(), last_level(assets)
    summary = json.loads((builds / "summary.json").read_text())
    have = [h for h in assets.heroes if (builds / f"{h}.json").exists()]
    saved = {h: json.loads((builds / f"{h}.json").read_text()) for h in have}
    results = {r["hero"]: r for r in pickle.loads((work / "effects.pkl").read_bytes())}
    inflate = summary["checks"]["error_inflation"]
    typed = render.load_extra(types, summary["built_at"])[1]
    heroes = sorted(have, key=lambda h: -(work / f"{h}.npz").stat().st_size)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"  # as in build.run
    fresh = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(build.WORKERS, fresh, build._init, (work, assets)) as pool:
        eff = dict(zip(heroes, pool.map(bytype._effects, heroes), strict=True))
        rows = [{"hero": h, "all": [eff[h]]} for h in heroes]
        posts, _ = build._posteriors(rows, "all", inflate)
        styles, _ = build._posteriors(list(results.values()), "all", inflate)  # as in `build`
        own = {h: list(zip(results[h]["all"], styles[h], strict=True)) for h in heroes}
        jobs = [(h, saved[h], typed.get(h, {}), eff[h], posts[h][0], own[h], top) for h in heroes]
        pages = list(pool.map(_hero_pass, jobs))

    tests = [t for p in pages for t in p.pop("tests") if t]
    pairs = [x for t in tests for x in t["buys"]]
    facts = {
        "made_from": summary["built_at"],
        "top": top,
        "reach": sum(p["reached"] for p in pages) / max(1, sum(p["games"] for p in pages)),
    }
    if len(tests) >= TESTS:
        buys, best, usual = np.mean(pairs, 0).tolist()
        like = np.mean([t["like"] for t in tests], 0).tolist()
        facts["test"] = {"builds": len(tests), "like": like}
        facts["test"] |= {"buys": buys, "best": best, "usual": usual}
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for p in pages:
        (out / f"{p['id']}.json").write_text(json.dumps({k: p[k] for k in ("tabs", "types")}))
    tmp = out / "summary.tmp"
    tmp.write_text(json.dumps(facts, indent=1))
    tmp.replace(out / "summary.json")  # last: marks it complete
    made = [x for p in pages for k in ("tabs", "types") for x in p[k].values()]
    short = sum(1 for x in made if x["path"] and x["path"][-1]["total"] < top)
    log.info("%d builds go on to %d souls, %d stop before, %.0fs: %s", len(made), top, short,
             time.time() - t0, facts)  # fmt: skip
    return facts
