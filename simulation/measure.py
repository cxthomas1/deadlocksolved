"""Pulls a sample of real matches with what `fetch` does not keep: who dealt how much damage with
what, health and spirit power over time, accuracy. Writes data/simulation/ only.

    .venv/bin/python simulation/measure.py [matches per window]
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq

from deadlock_solved import assets, config

OUT = config.DATA / "simulation" / "measured"
EVENT = 1797897600  # 22 December 2026: free event items from here on
WINDOWS = 42
STATS = [
    "time_stamp_s",
    "net_worth",
    "level",
    "max_health",
    "tech_power",
    "weapon_power",
    "player_damage",
    "player_damage_taken",
    "player_healing",
    "damage_absorbed",
    "hero_bullets_hit",
    "hero_bullets_hit_crit",
    "shots_hit",
    "shots_missed",
]


def pull(client, start, count, event_items):
    params = {
        "match_mode": config.MATCH_MODE, "game_mode": config.GAME_MODE,
        "min_average_badge": config.MIN_BADGE, "min_unix_timestamp": start,
        "max_unix_timestamp": start + 6 * 3600, "include_info": "true",
        "include_player_info": "true", "include_player_items": "true",
        "include_player_death_details": "true", "include_player_damage_matrix": "true",
        "extra_player_columns": ",".join([f"stats.{s}" for s in STATS] + ["custom_user_stats_deltas"]),
        "order_by": "match_id", "limit": count,
    }  # fmt: skip
    matches = client.fetch_json(f"{config.API}/v1/matches/metadata", params, cost=60)
    players, matrix = [], []
    for m in matches:
        assert m["match_mode"] == "Ranked" and m["game_mode"] == "Normal"
        if m["not_scored"] or m["match_outcome"] != "TeamWin" or len(m["players"]) != 12:
            continue
        if any(i["item_id"] in event_items for p in m["players"] for i in p["items"]):
            continue
        heroes = m["slot_hero_ids"]
        for p in m["players"]:
            row = {"match": m["match_id"], "duration": m["duration_s"], "badge": m["average_badge"]}
            row |= {"slot": p["player_slot"], "hero": p["hero_id"], "team": int(p["team"][-1])}
            row["won"] = p["team"] == m["winning_team"]
            row |= {s: p.get(f"stats_{s}") or [] for s in STATS}
            row |= {
                "item": [i["item_id"] for i in p["items"]],
                "item_t": [i["game_time_s"] for i in p["items"]],
                "item_gone": [i["sold_time_s"] for i in p["items"]],
                "kill_s": [d.get("time_to_kill_s") for d in p["death_details"]],
                "dead_t": [d["game_time_s"] for d in p["death_details"]],
                "respawn": [d["death_duration_s"] for d in p["death_details"]],
                "custom": json.dumps(p.get("custom_user_stats_deltas") or {}),
            }
            players.append(row)
            for e in p["damage_matrix"]:
                if e["dealer_slot"] and (e["target_slot"] or e["stat_type"] != "damage"):
                    matrix.append(
                        {
                            "match": m["match_id"], "hero": heroes[e["dealer_slot"]],
                            "slot": e["dealer_slot"], "target": e["target_slot"],
                            "kind": e["stat_type"], "source": e["source"], "value": e["value"],
                            "mitigated": e.get("mitigated") or 0,
                        }
                    )  # fmt: skip
    return players, matrix


def main(count=60):
    OUT.mkdir(parents=True, exist_ok=True)
    client = config.make_client()
    event_items = assets.load(client).event_items
    since = json.loads((config.DATA / "run.json").read_text())["since"]

    def one(k):
        path = OUT / f"players_{k:02d}.parquet"
        if path.exists():
            return
        at = int(since + (EVENT - since - 6 * 3600) * k / (WINDOWS - 1))
        players, matrix = pull(client, at, count, event_items)
        pq.write_table(pa.Table.from_pylist(matrix), OUT / f"matrix_{k:02d}.parquet")
        pq.write_table(pa.Table.from_pylist(players), path)

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(one, range(WINDOWS)))
    n = sum(pq.read_metadata(f).num_rows for f in OUT.glob("players_*.parquet"))
    print(f"{n // 12} matches in {OUT}")


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
