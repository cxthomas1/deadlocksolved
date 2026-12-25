"""Gets the data ready for the builder when a hero comes or goes in the middle of a patch.

`build.py` counts on three things: every hero in the matches is on the hero list, every hero on
the list has games, and each has some on both sides of its training split. A hero that was
released or taken out since the patch breaks them, and then no hero would get a build. So this
runs just before it, changes only the data of such heroes, and does nothing if there are none.

It also notices when Valve changed a shop or ability rule that is written into the code.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import assets, config, economy, fetch
from .assets import Assets

log = logging.getLogger(__name__)
MIN_GAMES = 20  # below this there is nothing to build from
MIN_SIDE = 20  # games needed before and after the training split, or a tenth of a thin hero's
RARE = 0.02  # share of games that may break a rule; with the right rules it is under 0.2%
LISTS = [f"{config.API}/v1/assets/{name}" for name in ("items", "heroes")]


def refresh(client) -> None:
    """Forget the saved item and hero lists. New matches need the list of today."""
    for url in LISTS:
        client.cache_path(url).unlink(missing_ok=True)


class _Everyone:
    """The same client, but these heroes count as playable."""

    def __init__(self, client, heroes):
        self.client, self.heroes = client, heroes

    def get_json(self, url, **kw):
        body = self.client.get_json(url, **kw)
        if url != LISTS[1]:
            return body
        on = {"player_selectable": True, "disabled": False}
        return [h | on if h["id"] in self.heroes else h for h in body]


def complete(client, data: Assets, files: list[Path]) -> Assets:
    """`data` plus the heroes that are in the matches but cannot be picked any more."""
    games = fetch.hero_games(files)
    if not games:
        raise SystemExit(
            "no matches since the last balance patch yet, or an event with free items is still on "
            "(those games are left out). Run it again later; the page stays as it is."
        )
    gone = set(games) - set(data.heroes)
    if not gone:
        return data
    full = assets.load(_Everyone(client, gone))
    if new := sorted(gone - set(full.heroes)):
        raise SystemExit(
            f"the API's hero list does not know hero {new} yet, who is in the matches. "
            "Run it again in a few hours; the page stays as it is."
        )
    return full


def settle(work: Path, full: Assets, data: Assets) -> Assets:
    """Prepare the heroes in `work`; return the assets without those who get no build.

    A hero with hardly any games on one side of the training split gets a split of its own: the
    first 80% of its games. A hero with next to no games, or who cannot be picked, is set aside.
    """
    aside = []
    for hid in sorted(full.heroes):
        with np.load(work / f"{hid}.npz") as z:
            train, start = z["train"], z["start"]
        n, name = len(train), full.heroes[hid]["name"]
        if hid not in data.heroes or n < MIN_GAMES:
            why = f"only {n} games" if hid in data.heroes else "cannot be picked now"
            log.warning("no build for %s: %s", name, why)
            aside.append(hid)
        elif min(train.sum(), n - train.sum()) < min(MIN_SIDE, n / 10):
            log.warning("%s was not there for the whole patch: own training split", name)
            place = np.argsort(np.argsort(start, kind="stable"), kind="stable")
            _rewrite(work / f"{hid}.npz", train=lambda _, new=place < 0.8 * n: new)
    if not aside:
        return full
    left = {h: raw for h, raw in full.heroes.items() if h not in aside}
    columns = np.flatnonzero(np.isin(sorted(full.heroes), aside))
    for hid in left:
        _rewrite(work / f"{hid}.npz", enemies=lambda e: np.delete(e, columns, axis=1))
    return replace(full, heroes=left)


def _rewrite(path: Path, **change) -> None:
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    np.savez(path, **{k: change[k](v) if k in change else v for k, v in d.items()})


def changed_rules(work: Path, data: Assets) -> list[str]:
    """Rules in the code that the players of the most played hero do not keep to."""
    path = max((work / f"{h}.npz" for h in data.heroes), key=lambda f: f.stat().st_size)
    ids = sorted(data.catalog.items)
    with np.load(path) as z:
        d = {k: z[k] for k in ("won", "b_player", "b_item", "b_t", "b_gone", "b_walkers")}
        points = np.bincount(z["a_player"], minlength=len(z["won"]))
    n, player = len(d["won"]), d["b_player"]
    is_active = np.array([data.catalog[i].active for i in ids])[d["b_item"]]
    held, active = _held(d, np.ones(len(player), bool)), _held(d, is_active)
    room = np.minimum(economy.BASE_SLOTS + d["b_walkers"], economy.MAX_SLOTS)

    def share(rows, who=player):
        return len(np.unique(who[rows])) / n

    out = []
    if (s := share(held > room)) > RARE:
        out.append(f"{s:.0%} of games hold more items than the code allows (economy.py: slots)")
    if (s := share(held >= economy.MAX_SLOTS)) < RARE:
        out.append(f"only {s:.0%} of games fill {economy.MAX_SLOTS} slots (economy.py: slots)")
    if (s := share(active > economy.MAX_ACTIVES, player[is_active])) > RARE:
        out.append(f"{s:.0%} of games hold more active items than allowed (economy.py: actives)")
    if (s := float((points > 16).mean())) > RARE:
        out.append(f"{s:.0%} of games have more than 16 ability steps (skills.py)")
    return out


def _held(d, use) -> np.ndarray:
    """How many of the items in `use` the buyer holds right after each of these purchases."""
    end = 1 << 20
    player, t = d["b_player"][use].astype(np.int64) * end, d["b_t"][use].astype(np.int64)
    gone = np.minimum(d["b_gone"][use].astype(np.int64), end - 1)
    now = player + t
    return np.searchsorted(np.sort(now), now, "right") - np.searchsorted(
        np.sort(player + gone), now, "right"
    )
