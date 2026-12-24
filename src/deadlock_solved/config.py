"""Settings: data rules, paths and API access."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("DEADLOCK_SOLVED_DATA", ROOT / "data"))
SITE = ROOT / "site"
API = "https://api.deadlock-api.com"

# Data rules set by the project owner. Ask before changing any of these.
MATCH_MODE = "ranked"  # the API default also includes unranked
GAME_MODE = "normal"  # no Street Brawl
MIN_BADGE = 81  # Oracle 1
FALLBACK_BADGE = 71  # Emissary 1: only for heroes too thin at Oracle+, and labelled
FALLBACK_MAX_BADGE = 76  # Emissary 6, the last one below Oracle
MIN_HERO_GAMES = 3000  # below this many Oracle+ games a hero uses the fallback

# Optional override (unix seconds). By default the window starts at the newest
# patch post that changes gameplay numbers; see patches.py.
PATCH_START = os.environ.get("DEADLOCK_SOLVED_PATCH_START")

# The API budget is charged per megabyte that ClickHouse reads.
COST_PER_MB = {"/v1/matches/metadata": 2.7}
BUDGET_NO_KEY = (26_000, 65_000)  # units per minute, per hour
BUDGET_WITH_KEY = (104_000, 520_000)
BUDGET_SHARE = 0.85  # stay clear of the limit


def load_env(path: Path = ROOT / ".env") -> None:
    if path.exists():
        for line in path.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and not key.strip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def make_client():
    from .http import Client
    from .ratelimit import Rule, SharedRateLimiter

    load_env()
    key = os.environ.get("DEADLOCK_API_KEY")
    per_min, per_hour = BUDGET_WITH_KEY if key else BUDGET_NO_KEY

    def measure_cost(resp):
        mb = int(resp.headers.get("X-CH-Read-Compressed-Bytes", 0)) / 1e6
        rate = next((r for p, r in COST_PER_MB.items() if p in resp.url), 1.0)
        return max(1.0, mb * rate)

    return Client(
        DATA / "cache",
        SharedRateLimiter(DATA / "ratelimit.json"),
        (Rule(per_min * BUDGET_SHARE, 60), Rule(per_hour * BUDGET_SHARE, 3600)),
        headers={"X-API-KEY": key} if key else None,
        measure_cost=measure_cost,
    )
