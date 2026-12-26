"""Street Brawl matches: which ones count, pulling them, and reading them.

Street Brawl has its own balance, so it has its own window: since the last post that changes
the mode. It has no ranks at all, so every skill level is in here; the page says so. Matches with
one of the Broker's free items are dropped, like everywhere else. Nothing here touches the matches
that the other builds are made from.
"""

from __future__ import annotations

import html
import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import config
from .http import ApiError
from .patches import CHANGE, NUMBER

log = logging.getLogger(__name__)
WINDOW = 1800
SETTLE = 3 * 3600  # matches can take a few hours to be ingested
ENOUGH = 350_000  # matches, four days of play: memory grows with them, 7 GB for this many
BATCH = 24
MAX_ROWS = 10_000
WORKERS = 4
URL = f"{config.API}/v1/matches/metadata"
FOLDER = config.DATA / "brawl" / "matches"
ROUNDS = 5  # best of five
SIDE = 4  # players per team
ENHANCED = 3  # high half of `item_info`: 1 is a normal pick, 3 an enhanced one
# Seconds from the time a round should have ended to the first pick of the next draft.
PAUSE, BREAK = 20, 62
NEVER = 10**6

U8 = pa.list_(pa.uint8())
U32 = pa.list_(pa.uint32())
SCHEMA = pa.schema(
    [
        ("match_id", pa.uint64()),
        ("start_time", pa.int64()),
        ("team0_won", pa.bool_()),
        ("round_won", U8),  # by round: the team that won it
        ("round_s", U32),
        ("account_id", pa.uint32()),
        ("hero_id", pa.uint8()),
        ("team", pa.uint8()),
        ("abandoned", pa.bool_()),
        ("kills", pa.uint16()),
        ("deaths", pa.uint16()),
        ("assists", pa.uint16()),
        ("item_id", U32),
        ("item_t", U32),
        ("item_sold", U32),
        ("item_merged", pa.list_(pa.bool_())),
        ("item_imbue", U32),
        ("item_info", U32),
    ]
)


def changes(content: str) -> int:
    """How many lines of a post change numbers, in any mode: normal changes reach Brawl as well."""
    text = re.sub(r"(?i)<br\s*/?>|</p>|</li>", "\n", content)
    lines = html.unescape(re.sub(r"<[^>]+>", "", text)).splitlines()
    return sum(
        ln.strip().startswith("-") and bool(CHANGE.search(ln) and NUMBER.search(ln)) for ln in lines
    )


def balance(client) -> tuple[dict, int]:
    """The post that began the mode's current balance, and when a newer post came out (or never).

    DEADLOCK_SOLVED_BRAWL_START (unix seconds) overrides it, should a post be misread.
    """
    posts = client.get_json(f"{config.API}/v2/patches", max_age=3600)
    rows = [
        {
            "title": p.get("title", "").strip(),
            "link": p.get("link", ""),
            "published": int(datetime.fromisoformat(p["pub_date"]).timestamp()),
            "changes": changes(p.get("content_encoded") or p.get("content") or ""),
        }
        for p in posts
    ]
    rows.sort(key=lambda p: -p["published"])
    patch = next(p for p in rows if p["changes"])
    if start := os.environ.get("DEADLOCK_SOLVED_BRAWL_START"):
        patch = {"title": "set by hand", "link": "", "published": int(start), "changes": 0}
    return patch, min(
        (p["published"] for p in rows if p["published"] > patch["published"]), default=2**62
    )


def _rows(matches: list[dict], event_items: frozenset[int], known: frozenset[int]):
    for m in matches:
        # The request already filters; never trust that silently.
        if m["game_mode"] != "StreetBrawl":
            raise RuntimeError(f"match {m['match_id']} is {m['game_mode']}")
        won = [int(t[-1]) for t in m["street_brawl_rounds_winning_team"] or []]
        if m["match_outcome"] != "TeamWin" or len(m["players"]) != 8 or max(
            won.count(0), won.count(1)
        ) != 3:  # fmt: skip
            continue
        held = {i["item_id"] for p in m["players"] for i in p["items"]}
        if held & event_items:
            continue
        if held - known:  # could be a new event item, and a saved window is never read again
            raise ValueError(f"match {m['match_id']} has items that are not in the item list")
        start = datetime.strptime(m["start_time"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
        for p in m["players"]:
            items = sorted(p["items"], key=lambda i: i["game_time_s"])
            yield {
                "match_id": m["match_id"],
                "start_time": int(start.timestamp()),
                "team0_won": m["winning_team"] == "Team0",
                "round_won": won,
                "round_s": m["street_brawl_rounds_round_duration_s"],
                "account_id": p["account_id"],
                "hero_id": p["hero_id"],
                "team": int(p["team"][-1]),
                "abandoned": p["abandon_match_time_s"] > 0,
                "kills": p["kills"],
                "deaths": p["deaths"],
                "assists": p["assists"],
                "item_id": [i["item_id"] for i in items],
                "item_t": [i["game_time_s"] for i in items],
                "item_sold": [i["sold_time_s"] for i in items],
                "item_merged": [bool(i["flags"] & 1) for i in items],
                "item_imbue": [i["imbued_ability_id"] for i in items],
                "item_info": [i["upgrade_info"] for i in items],
            }


def _query(client, start: int, end: int) -> list[dict]:
    params = {
        "game_mode": "street_brawl",
        "min_unix_timestamp": start,
        "max_unix_timestamp": end - 1,
        "include_info": "true",
        "include_player_info": "true",
        "include_player_items": "true",
        "extra_match_columns": "street_brawl_rounds.winning_team,"
        "street_brawl_rounds.round_duration_s",
        "order_by": "match_id",
        "order_direction": "asc",
        "limit": MAX_ROWS,
    }
    try:
        matches = client.fetch_json(URL, params, cost=max(5, 110 * (end - start) / WINDOW))
    except ApiError as exc:
        if exc.status == 404 and "No matches found" in str(exc):
            return []  # that is how the API says "none"
        raise
    if len(matches) >= MAX_ROWS:  # truncated: split the window
        mid = (start + end) // 2
        return _query(client, start, mid) + _query(client, mid, end)
    return matches


def rules(client) -> dict:
    """The mode's own settings: what is offered in which round, among others."""
    return client.get_json(f"{config.API}/v1/assets/generic-data", max_age=3600)["street_brawl"]


def _kept(folder: Path, w: int) -> bool:
    return (folder / f"{w}.parquet").exists()


def _count(folder: Path, w: int) -> int:
    """Matches in a window. None at all if an event ran."""
    f = folder / f"{w}.parquet"
    return pq.read_metadata(f).num_rows // (2 * SIDE) if f.exists() else 0


def _skipped(folder: Path, w: int) -> bool:
    return (folder / f"{w}.skipped").exists()


def window_order(folder: Path) -> list[Path]:
    """The files of a folder of windows, oldest first."""
    return sorted(folder.glob("*.parquet"), key=lambda f: int(f.stem))


def files(run: dict, folder: Path = FOLDER) -> list[Path]:
    """The finished windows of a run, oldest first."""
    return [f for f in window_order(folder) if run["since"] <= int(f.stem) < run["until"]]


def fetch(
    client, event_items: frozenset[int], known: frozenset[int], folder: Path = FOLDER
) -> dict:
    """Pull the matches since the mode's last change, newest first, until there are enough.
    Resumes where it stopped. known: every item and ability there is."""
    patch, newer = balance(client)
    log.info("Street Brawl balance: %s", patch["title"])
    folder.mkdir(parents=True, exist_ok=True)
    now = int(time.time())
    first = -(-patch["published"] // WINDOW) * WINDOW
    windows = list(range(first, now - SETTLE - WINDOW + 1, WINDOW))
    done, matches, began = 0, 0, time.time()

    def work(w: int) -> int:
        if w + WINDOW > newer:
            # A holiday event may be running. Look at one minute first, so that
            # windows we would throw away do not eat the API budget.
            some = _query(client, w, w + 60)
            free = sum(
                any(i["item_id"] in event_items for p in m["players"] for i in p["items"])
                for m in some
            )
            if some and free > 0.5 * len(some):
                (folder / f"{w}.skipped").write_text(json.dumps({"share": free / len(some)}))
                return 0
        rows = list(_rows(_query(client, w, w + WINDOW), event_items, known))
        tmp = folder / f"{w}.tmp"
        pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), tmp, compression="zstd")
        tmp.replace(folder / f"{w}.parquet")
        return len(rows) // (2 * SIDE)

    used: list[int] = []
    while len(used) < len(windows) and sum(_count(folder, w) for w in used) < ENOUGH:
        batch = windows[::-1][len(used) : len(used) + BATCH]
        used += batch
        todo = [w for w in batch if not _kept(folder, w) and not _skipped(folder, w)]
        failed = []
        with ThreadPoolExecutor(WORKERS) as pool:
            futures = {pool.submit(work, w): w for w in todo}
            for fut in as_completed(futures):
                try:
                    matches += fut.result()
                except (ApiError, OSError, ValueError, KeyError) as exc:
                    failed.append(futures[fut])  # one bad window must not lose the rest
                    log.error("window %s failed: %s", futures[fut], exc)
        done += len(todo)
        if todo:
            gone = time.time() - began
            log.info("%d windows fetched, %d matches, %.0fs", done, matches, gone)
        if failed:
            raise RuntimeError(f"{len(failed)} windows failed; run again to retry just those")
    return {
        "since": min(used, default=first),
        "until": windows[-1] + WINDOW if windows else first,
        "patch": patch,
        "event_hours": sum(_skipped(folder, w) for w in used) * WINDOW / 3600,
        "fetched_at": now,
    }


@dataclass
class Games:
    """Flat arrays. Players are in rows of eight per match; picks point to their player."""

    start: np.ndarray  # by match
    rounds: np.ndarray  # by match: how many were played
    winner: np.ndarray  # match x round: the team that won it, -1 if it was not played
    account: np.ndarray  # by player, as are the next five
    hero: np.ndarray
    team: np.ndarray
    kills: np.ndarray
    deaths: np.ndarray
    assists: np.ndarray
    player: np.ndarray  # by pick, as are all below
    item: np.ndarray
    enhanced: np.ndarray
    round: np.ndarray  # the draft it was picked in, from 0
    until: np.ndarray  # the first round it is gone again, ROUNDS if never
    gift: np.ndarray  # handed out for a component that an upgrade used up: owned, not chosen
    imbue: np.ndarray
    s_player: np.ndarray  # by ability point spent, as are the next three
    s_ability: np.ndarray
    s_round: np.ndarray
    s_level: np.ndarray  # upgrades the ability has then, 1 to 3: unlocking it gives the first

    def __len__(self):
        return len(self.start)


def _lists(column):
    array = column.combine_chunks()
    return array.values.to_numpy(zero_copy_only=False), array.offsets.to_numpy()


def _draft_starts(match, t, length, rounds):
    """When the first pick of each draft was made, from everybody's picks and the round lengths.

    A draft ends early once all are ready, so a clock that only adds up would drift. Each one is
    found from the one before: the longest silence at about the time that round must have ended.
    """
    n = len(rounds)
    order = np.lexsort((t, match))
    m, t = match[order], t[order]
    first = np.append(True, m[1:] != m[:-1])
    gap = np.where(first, NEVER, np.diff(t, prepend=0))
    starts = np.full((n, ROUNDS), NEVER)
    starts[m[first], 0] = t[first]
    for k in range(1, ROUNDS):
        over = starts[:, k - 1] + length[:, k - 1]
        near = (rounds[m] > k) & (t >= over[m] + PAUSE) & (t <= over[m] + BREAK)
        rows = np.flatnonzero(near)
        best = rows[np.lexsort((-gap[rows], m[rows]))]
        lead = np.append(True, m[best][1:] != m[best][:-1]) if len(best) else np.zeros(0, bool)
        starts[m[best[lead]], k] = t[best[lead]]
    return starts


def _read(tab: pa.Table, tier: dict[int, int], spells) -> Games | None:
    n = len(tab) // (2 * SIDE)
    col = {c: tab[c].to_numpy() for c in ("start_time", "account_id", "hero_id", "team")}
    head = np.arange(n) * 2 * SIDE

    won, at = _lists(tab["round_won"])
    rounds = np.diff(at)[head]
    winner, length = np.full((n, ROUNDS), -1, np.int8), np.zeros((n, ROUNDS), np.int64)
    lasted, at_s = _lists(tab["round_s"])
    for k in range(ROUNDS):
        has = np.flatnonzero(rounds > k)
        winner[has, k] = won[at[head[has]] + k]
        length[has, k] = lasted[at_s[head[has]] + k]

    ids, at = _lists(tab["item_id"])
    player = np.repeat(np.arange(len(tab), dtype=np.int64), np.diff(at))
    t, sold = (_lists(tab[c])[0].astype(np.int64) for c in ("item_t", "item_sold"))
    merged, info, imbue = (_lists(tab[c])[0] for c in ("item_merged", "item_info", "item_imbue"))
    codes, back = np.unique(ids, return_inverse=True)
    rank = np.array([tier.get(int(i), 0) for i in codes])[back]
    spell = np.array([int(i) in spells for i in codes])[back]
    is_item = rank > 0

    starts = _draft_starts(player[is_item] // (2 * SIDE), t[is_item], length, rounds)
    lost = ((starts == NEVER) & (np.arange(ROUNDS) < rounds[:, None])).any(1)
    if lost.all():
        return None
    if lost.any():  # a draft that cannot be told apart: about 2 matches in 1,000
        return _read(tab.filter(pa.array(np.repeat(~lost, 2 * SIDE))), tier, spells)
    when = lambda p, t: (t[:, None] >= starts[p // (2 * SIDE)]).sum(1) - 1
    p, i, tt, ss, mm = (x[is_item] for x in (player, ids, t, sold, merged))
    until = np.where(ss > 0, when(p, np.maximum(ss, tt)), ROUNDS)

    # An upgrade that uses up a part pays it back: a new item of the part's tier, the same second.
    r = rank[is_item]
    key = (p * 10**5 + tt) * 10 + r
    used = (p * 10**5 + ss)[mm] * 10 + r[mm]
    order = np.argsort(key, kind="stable")
    due = np.searchsorted(np.sort(used), key[order], "right")
    due -= np.searchsorted(np.sort(used), key[order], "left")
    nth = np.arange(len(key)) - np.searchsorted(key[order], key[order], "left")
    gift = np.zeros(len(p), bool)
    gift[order] = nth < due
    return Games(
        start=col["start_time"][head],
        rounds=rounds.astype(np.int8),
        winner=winner,
        account=col["account_id"],
        hero=col["hero_id"],
        team=col["team"],
        kills=tab["kills"].to_numpy(),
        deaths=tab["deaths"].to_numpy(),
        assists=tab["assists"].to_numpy(),
        player=p.astype(np.int32),
        item=i,
        enhanced=(info[is_item] >> 16) == ENHANCED,
        round=when(p, tt).astype(np.int8),
        until=until.astype(np.int8),
        gift=gift,
        imbue=imbue[is_item],
        s_player=player[spell].astype(np.int32),
        s_ability=ids[spell],
        s_round=when(player[spell], t[spell]).astype(np.int8),
        # The high half has one bit for the unlock and one for each upgrade.
        s_level=(np.bitwise_count(info[spell] >> 16).astype(np.int8) - 1).clip(0, 3),
    )


def load(paths: list[Path], tier, spells) -> Games:
    """All matches of these files, oldest first."""
    full = [p for p in paths if pq.read_metadata(p).num_rows]
    parts = [p for p in (_read(pq.read_table(p), tier, spells) for p in full) if p]
    if not parts:
        raise RuntimeError("no Street Brawl matches yet since the mode last changed")
    shift = np.cumsum([0] + [len(p.account) for p in parts])
    for part, by in zip(parts, shift, strict=False):
        part.player += by
        part.s_player += by
    names = [f.name for f in fields(Games)]
    return Games(**{n: np.concatenate([getattr(p, n) for p in parts]) for n in names})
