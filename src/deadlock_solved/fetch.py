"""Pull every qualifying match since the last balance patch.

The time range is cut into fixed two-hour windows. Each finished window is one
parquet file, written atomically, so an interrupted run resumes where it
stopped and later runs only fetch new windows.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from . import config
from .http import ApiError

log = logging.getLogger(__name__)
WINDOW = 7200
SETTLE = 3 * 3600  # matches can take a few hours to be ingested
MAX_ROWS = 10_000
URL = f"{config.API}/v1/matches/metadata"
WORKERS = 4

U32 = pa.list_(pa.uint32())
SCHEMA = pa.schema(
    [
        ("match_id", pa.uint64()),
        ("start_time", pa.int64()),
        ("duration_s", pa.uint32()),
        ("badge", pa.uint8()),
        ("team0_won", pa.bool_()),
        # Objectives, repeated on each of the match's 12 rows would be waste:
        # they are filled on slot-order row 0 only.
        ("obj_team", pa.list_(pa.uint8())),
        ("obj_kind", pa.list_(pa.string())),
        ("obj_time", U32),
        ("account_id", pa.uint32()),
        ("hero_id", pa.uint8()),
        ("team", pa.uint8()),
        ("lane", pa.uint8()),
        ("rank", pa.uint8()),
        ("net_worth", pa.uint32()),
        ("abandoned", pa.bool_()),
        ("snap_t", U32),
        ("snap_nw", U32),
        ("item_id", U32),
        ("item_t", U32),
        ("item_sold", U32),
        ("item_merged", pa.list_(pa.bool_())),
        ("item_imbue", U32),
        ("item_info", U32),
    ]
)


def _rows(matches: list[dict], min_badge: int):
    for m in matches:
        # The request already filters; never trust that silently.
        if m["match_mode"] != "Ranked" or m["game_mode"] != "Normal":
            raise RuntimeError(f"match {m['match_id']} is {m['match_mode']}/{m['game_mode']}")
        if (m["average_badge"] or 0) < min_badge:
            raise RuntimeError(f"match {m['match_id']} has badge {m['average_badge']}")
        if m["match_outcome"] != "TeamWin" or m["not_scored"] or len(m["players"]) != 12:
            continue
        start = datetime.strptime(m["start_time"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
        down = [o for o in m.get("objectives") or [] if o["destroyed_time_s"] > 0]
        for n, p in enumerate(m["players"]):
            # About a fifth of the item arrays arrive unsorted.
            items = sorted(p["items"], key=lambda i: i["game_time_s"])
            yield {
                "match_id": m["match_id"],
                "start_time": int(start.timestamp()),
                "duration_s": m["duration_s"],
                "badge": m["average_badge"],
                "team0_won": m["winning_team"] == "Team0",
                "obj_team": [int(o["team"][-1]) for o in down] if n == 0 else [],
                "obj_kind": [o["team_objective"] for o in down] if n == 0 else [],
                "obj_time": [o["destroyed_time_s"] for o in down] if n == 0 else [],
                "account_id": p["account_id"],
                "hero_id": p["hero_id"],
                "team": int(p["team"][-1]),
                "lane": p["assigned_lane"],
                "rank": p.get("player_rank_initial_display_rank") or 0,
                "net_worth": p["net_worth"],
                "abandoned": p["abandon_match_time_s"] > 0,
                "snap_t": p["stats_time_stamp_s"],
                "snap_nw": p["stats_net_worth"],
                "item_id": [i["item_id"] for i in items],
                "item_t": [i["game_time_s"] for i in items],
                "item_sold": [i["sold_time_s"] for i in items],
                "item_merged": [bool(i["flags"] & 1) for i in items],
                "item_imbue": [i["imbued_ability_id"] for i in items],
                "item_info": [i["upgrade_info"] for i in items],
            }


def _query(client, start: int, end: int, min_badge: int, max_badge: int | None, hero_ids=None):
    params = {
        "match_mode": config.MATCH_MODE,
        "game_mode": config.GAME_MODE,
        "min_average_badge": min_badge,
        "max_average_badge": max_badge,
        "hero_ids": ",".join(map(str, hero_ids)) if hero_ids else None,
        "min_unix_timestamp": start,
        "max_unix_timestamp": end - 1,
        "include_info": "true",
        "include_objectives": "true",
        "include_player_info": "true",
        "include_player_items": "true",
        "extra_player_columns": "stats.time_stamp_s,stats.net_worth",
        "order_by": "match_id",
        "order_direction": "asc",
        "limit": MAX_ROWS,
    }
    cost = max(5, 280 * (end - start) / WINDOW)
    try:
        matches = client.fetch_json(URL, params, cost=cost)
    except ApiError as exc:
        if exc.status == 404 and "No matches found" in str(exc):
            return []  # that is how the API says "none"
        raise
    if len(matches) >= MAX_ROWS:  # truncated: split the window
        mid = (start + end) // 2
        return _query(client, start, mid, min_badge, max_badge, hero_ids) + _query(
            client, mid, end, min_badge, max_badge, hero_ids
        )
    return matches


def _event_share(matches: list[dict], event_items: frozenset[int]) -> float:
    hit = sum(
        any(i["item_id"] in event_items for p in m["players"] for i in p["items"]) for m in matches
    )
    return hit / len(matches) if matches else 0.0


def band_dir(min_badge: int, max_badge: int | None = None, hero_ids=None) -> Path:
    heroes = "-h" + "-".join(map(str, sorted(hero_ids))) if hero_ids else ""
    return config.DATA / "matches" / f"badge{min_badge}-{max_badge or 116}{heroes}"


def window_files(folder: Path, since: int, until: int) -> list[Path]:
    """Finished windows inside [since, until), oldest first."""
    files = sorted(folder.glob("*.parquet"), key=lambda f: int(f.stem))
    return [f for f in files if since <= int(f.stem) < until]


def hero_games(files: list[Path]) -> dict[int, int]:
    counts: Counter[int] = Counter()
    for f in files:
        counts.update(pq.read_table(f, columns=["hero_id"])["hero_id"].to_pylist())
    return dict(counts)


def fetch_band(
    client,
    since: int,
    until: int,
    event_items: frozenset[int],
    probe_after: int,
    min_badge: int = config.MIN_BADGE,
    max_badge: int | None = None,
    hero_ids=None,
) -> dict:
    """Fetch all windows in [since, until). Returns a small summary."""
    folder = band_dir(min_badge, max_badge, hero_ids)
    folder.mkdir(parents=True, exist_ok=True)
    until = min(until, int(time.time()) - SETTLE)
    first = -(-since // WINDOW) * WINDOW  # start after the patch went live
    windows = list(range(first, until - WINDOW + 1, WINDOW))
    todo = [
        w
        for w in windows
        if not (folder / f"{w}.parquet").exists() and not (folder / f"{w}.skipped").exists()
    ]
    log.info("%s: %d windows, %d to fetch", folder.name, len(windows), len(todo))

    def work(w: int) -> tuple[int, int, str]:
        if w >= probe_after:
            # A holiday event may be running. Look at three minutes first, so
            # that windows we would throw away do not eat the API budget.
            share = _event_share(
                _query(client, w, w + 180, min_badge, max_badge, hero_ids), event_items
            )
            if share > 0.5:
                (folder / f"{w}.skipped").write_text(json.dumps({"event_share": share}))
                return w, 0, "event"
        matches = _query(client, w, w + WINDOW, min_badge, max_badge, hero_ids)
        table = pa.Table.from_pylist(list(_rows(matches, min_badge)), schema=SCHEMA)
        tmp = folder / f"{w}.tmp"
        pq.write_table(table, tmp, compression="zstd")
        tmp.replace(folder / f"{w}.parquet")
        return w, len(matches), "ok"

    done, failed, began = 0, [], time.time()
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = {pool.submit(work, w): w for w in todo}
        for fut in as_completed(futures):
            try:
                fut.result()
            except (ApiError, OSError, ValueError, KeyError, AssertionError) as exc:
                # Keep going: one bad window must not lose the rest.
                failed.append(futures[fut])
                log.error("window %s failed: %s", futures[fut], exc)
                continue
            done += 1
            if done % 20 == 0 or done == len(todo):
                log.info("%d/%d windows, %.0fs", done, len(todo), time.time() - began)
    if failed:
        raise RuntimeError(f"{len(failed)} windows failed; run again to retry just those")
    return {
        "since": first,
        "until": windows[-1] + WINDOW if windows else first,
        "windows": len(windows),
        "event_windows_skipped": sum((folder / f"{w}.skipped").exists() for w in windows),
    }
