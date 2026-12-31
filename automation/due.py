"""Is it time for a new page? Compares the live page with the newest balance patch.

    python automation/due.py <live page>      # writes run=true or run=false for the workflow

A new page is due a week after the last one, a day after a balance patch, and once more three days
after it, when there is much more to go by (owner's wish). It stops with an error if the patch
post looks odd, because then a person has to say when the balance really began.
"""

from __future__ import annotations

import os
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import page

HOUR = 3600
WEEK = 6.5 * 24 * HOUR  # a little less, since scheduled runs start late
AFTER_PATCH = 24 * HOUR
AGAIN = 72 * HOUR  # after the patch: the first page was made from little data
APART = 2  # days between the date in a post's title and the day it came out


def odd_date(title: str, published: int) -> str | None:
    """Some posts came out weeks after the update they describe: the matches would be mixed."""
    found = re.search(r"\b(\d{2})-(\d{2})-(\d{4})\b", title)
    if not found:
        return None
    month, day, year = map(int, found.groups())
    days = abs((datetime.fromtimestamp(published, UTC) - datetime(year, month, day, tzinfo=UTC)).days)  # fmt: skip
    if days <= APART:
        return None
    return (
        f"'{title}' came out {days} days away from the date in its title. Look up when the change "
        "really went live, then start the update by hand with that time as patch_start."
    )


def due(live: dict, patch_start: int, now: float) -> tuple[bool, str]:
    age = now - live["built_at"]
    if patch_start > live["facts"]["run"]["patch"]["published"]:
        since = now - patch_start
        if since < AFTER_PATCH:
            return False, f"new patch, only {since / HOUR:.0f} hours old: too few matches yet"
        return True, "new balance patch"
    if live["built_at"] < patch_start + AGAIN <= now:
        return True, "three days since the balance patch, and the live page is from before that"
    if age >= WEEK:
        return True, f"the live page is {age / HOUR / 24:.0f} days old"
    return False, f"the live page is only {age / HOUR / 24:.1f} days old"


def main() -> None:
    from deadlock_solved import brawl_games, config, patches

    client = config.make_client()
    patch, _ = patches.current(client)
    brawl, _ = brawl_games.balance(client)
    by_hand = os.environ.get("DEADLOCK_SOLVED_BRAWL_START")
    for title, published, override in (
        (patch.title.strip(), patch.published, config.PATCH_START),
        (brawl["title"], brawl["published"], by_hand),
    ):
        if not override and (why := odd_date(title, published)):
            raise SystemExit(why)
    live = page.read(Path(sys.argv[1]).read_text(encoding="utf-8"))
    yes, why = due(live, patch.published, time.time())
    if os.environ.get("FORCE") == "true":
        yes, why = True, f"started by hand ({why})"
    print(f"patch: {patch.title.strip()}\nnew page: {'yes' if yes else 'no'}, {why}")
    if out := os.environ.get("GITHUB_OUTPUT"):
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"run={str(yes).lower()}\nsince={patch.published}\n")


if __name__ == "__main__":
    main()
