"""May this page go live? Looks at the finished page itself, and at the live one next to it.

    python automation/check_page.py <new page> <live page>      # exit code 1 if it may not

It changes nothing and judges no build. It only finds pages that are incomplete, mixed from
different runs, or made from too little or broken data.
"""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

import page

DAY = 86400
TYPES = "gun", "vitality", "spirit"
SIZE = 2_000_000, 24_000_000  # bytes; Cloudflare takes files up to 25 MiB
ICONS = "item", "spell", "face", "rare"


def problems(text: str, new: dict, live: dict, heroes: set[int], now: float, need_lane=False):
    """What is wrong with the new page, and what is only worth a look."""
    bad, look = [], []

    def need(ok, why):
        if not ok:
            bad.append(why)

    size = len(text.encode())
    need(SIZE[0] < size < SIZE[1], f"the page has {size / 1e6:.1f} MB")
    for name in ICONS:
        need(f".i-{name}{{background-image:url(data:" in text, f"no {name} pictures")
    left = re.findall(r"/\*(?:ALLEY|DATA|ICONS|(?:QUICK|BRAWL|WORTH)_(?:CSS|JS))\*/", text)
    need(not left, f"parts not filled in: {left}")

    shown = {h["id"]: h for h in new["heroes"]}
    need(set(shown) == heroes, f"heroes missing or too many: {sorted(set(shown) ^ heroes)}")
    for h in shown.values():
        name, types = h["name"], h.get("types", {})
        best = h["styles"][h["recommended"]] if h["styles"] else {}
        need(best.get("path") or types.get("solved", {}).get("path"), f"{name}: no Solved build")
        for t in TYPES:
            row = types.get(t, {})
            row = h["styles"][row["style"]] if "style" in row else row
            need(row.get("path"), f"{name}: no {t} build")
        orders = [*h["styles"], *types.values()]
        need(
            all("longer" in o for o in orders if o.get("path")),
            f"{name}: a build without its long game",
        )
        if need_lane:
            need(
                all("healing" in o for o in orders if o.get("path")),
                f"{name}: no lane healing",
            )

    built = new["built_at"]
    need(built > live["built_at"], "not newer than the live page")
    need(-60 < now - built < DAY, "the builds are not from today")
    for part in ("types", "long"):
        need(new.get(part, {}).get("made_from") == built, f"{part}: from other builds or missing")

    brawl = new.get("brawl", {})
    need(brawl, "no Street Brawl")
    if brawl:
        need(now - brawl["built_at"] < DAY, "the Street Brawl lists are old")
        lists = {int(h) for h in brawl["heroes"]}
        need(lists <= heroes, "Street Brawl lists for unknown heroes")
        if gone := heroes - lists:
            look.append(f"no Street Brawl list for {sorted(gone)}")
        need(len(lists) >= 0.9 * len(heroes), f"only {len(lists)} Street Brawl lists")

    facts, was = new["facts"], live["facts"]
    run = facts["run"]
    days = (facts["last_match"] - facts["first_match"]) / DAY
    if run["patch"]["published"] == was["run"]["patch"]["published"]:
        need(
            facts["matches"] >= 0.98 * was["matches"],
            f"fewer matches than the live page: {facts['matches']} and {was['matches']}",
        )
    if now - facts["last_match"] > 2 * DAY:
        text_ = f"the newest match is {(now - facts['last_match']) / DAY:.1f} days old"
        # While an event hands out free items its matches are left out, so nothing newer is normal.
        look.append(text_) if run["event_windows_skipped"] else bad.append(text_)
    if run["event_windows_skipped"]:
        look.append("the window spans an event: lane healing cannot leave its matches out")

    checks = new["checks"]
    z = checks["placebo_z_sd"]
    need(z is not None and 0.85 < z < 1.2, f"placebo test: {z}, should be about 1")
    if days >= 7:  # with less, halves of the data agree less and that is no fault
        half = checks["split_half_correlation"]
        need(half is not None and half > 0.4, f"halves of the data agree only {half}")
        api = (checks.get("api_wpa") or {}).get("correlation")
        if api is None:
            look.append("could not compare with the API's own numbers")
        elif api < 0.6:
            # Never a reason to stop. In the last days of 2026 the API began to pull every hero's
            # number to that of all heroes, and good builds fell from 0.80 to 0.43 overnight.
            look.append(f"agreement with the API's own numbers is {api}")
    if not new.get("worth"):
        look.append("the page goes without Worth trying")
    return bad, look


def changes(new: dict, live: dict) -> tuple[int, int, float]:
    """How many recommended orders differ from the live page, out of how many, and which share of
    their items is the same. A different order of the same items counts as a change."""

    def order(h):
        path = h["styles"][h["recommended"]].get("path", []) if h["styles"] else []
        return [p["item"] for p in path]

    before = {h["id"]: order(h) for h in live["heroes"]}
    pairs = [(order(h), before.get(h["id"], [])) for h in new["heroes"]]
    same = [len(set(a) & set(b)) / max(1, len(set(a) | set(b))) for a, b in pairs]
    return sum(a != b for a, b in pairs), len(pairs), sum(same) / max(1, len(same))


def main() -> None:
    from deadlock_solved import assets, config

    text, old = (Path(p).read_text(encoding="utf-8") for p in sys.argv[1:3])
    new, live = page.read(text), page.read(old)
    heroes = set(assets.load(config.make_client()).heroes)
    lane = (Path(assets.__file__).parent / "lane.py").exists()
    bad, look = problems(text, new, live, heroes, time.time(), lane)
    facts, (moved, total, same) = new["facts"], changes(new, live)
    lines = [
        f"## {'This page may NOT go live' if bad else 'This page passed all checks'}",
        f"- Patch: {facts['run']['patch']['title']}",
        f"- Matches: {facts['matches']:,} (live page: {live['facts']['matches']:,})",
        f"- Heroes: {total}, recommended orders that changed: {moved} (same items: {same:.0%})",
        *(f"- **Stopped:** {b}" for b in bad),
        *(f"- Worth a look: {x}" for x in look),
    ]
    print("\n".join(lines))
    if out := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(out, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
