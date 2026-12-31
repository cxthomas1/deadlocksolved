"""Command line entry point: fetch, build, types, long, timing, lane, instead, brawl, render, or all of them."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from types import SimpleNamespace

from . import config

log = logging.getLogger("deadlock_solved")
RUN = config.DATA / "run.json"  # what the last fetch covered
WORK = config.DATA / "work"
BUILDS = config.DATA / "builds"
TYPES = config.DATA / "types"  # the gun, vitality and spirit builds, kept apart from BUILDS
LONG = config.DATA / "long"  # how all of those go on in a long game, kept apart from both
TIMING = config.DATA / "timing.json"  # which buys of LONG come too late, kept apart from it
INSTEAD = config.DATA / "instead.json"  # which buy an optional item replaces
LANE = config.DATA / "lane.json"  # healing in lane, shown next to all of those
BRAWL = config.DATA / "brawl" / "lists"  # Street Brawl, another game mode with its own matches
WORTH = config.DATA / "simulation" / "worth_trying.json"  # from a tool of its own, if it was run
EARLY = 24  # with fewer hours of matches than this, a build that fails only came too early


def fetch_all(client) -> None:
    """Pull every qualifying match since the last balance patch."""
    from . import assets, fetch, patches, roster

    roster.refresh(client)
    data = assets.load(client)
    patch, newer = patches.current(client)
    log.info("balance patch: %s", patch.title.strip())
    for p in newer:
        log.info("newer post without normal-mode balance changes: %s", p.title.strip())
    probe_after = max((p.published for p in newer), default=2**62)
    since, now = patch.published, int(time.time())
    run = fetch.fetch_band(client, since, now, data.event_items, probe_after)

    span = run["since"], run["until"]
    games = fetch.hero_games(fetch.window_files(fetch.band_dir(config.MIN_BADGE), *span))
    thin = sorted(h for h in data.heroes if games.get(h, 0) < config.MIN_HERO_GAMES)
    if thin:
        names = ", ".join(data.heroes[h]["name"] for h in thin)
        log.info("under %d Oracle+ games, adding Emissary: %s", config.MIN_HERO_GAMES, names)
        fetch.fetch_band(
            client, since, now, data.event_items, probe_after,
            config.FALLBACK_BADGE, config.FALLBACK_MAX_BADGE, thin,
        )  # fmt: skip
    run |= {
        "patch": {"title": patch.title.strip(), "link": patch.link, "published": patch.published},
        "newer_posts": [p.title.strip() for p in newer],
        "fallback_heroes": thin,
        "fetched_at": now,
    }
    RUN.write_text(json.dumps(run, indent=1))
    log.info("%s", run)


def build_all(client) -> list[str]:
    """Recompute every build from the downloaded matches. Returns what a person must look at."""
    from . import assets, build, fetch, model, roster

    if not RUN.exists():
        raise SystemExit("no matches yet: run `deadlock-solved fetch` first")
    run = json.loads(RUN.read_text())
    data = assets.load(client)
    thin = run["fallback_heroes"]
    span = run["since"], run["until"]
    files = fetch.window_files(fetch.band_dir(config.MIN_BADGE), *span)
    hours = len(files) * fetch.WINDOW // 3600
    if thin:
        low = fetch.band_dir(config.FALLBACK_BADGE, config.FALLBACK_MAX_BADGE, thin)
        files += fetch.window_files(low, *span)
    full = roster.complete(client, data, files)
    shutil.rmtree(WORK, ignore_errors=True)
    facts = model.prepare(files, full, WORK, thin)
    data = roster.settle(WORK, full, data)
    try:
        build.run(WORK, data, facts | {"run": run}, client, BUILDS)
    except Exception as exc:
        if hours > EARLY:
            raise
        raise SystemExit(
            f"only {hours} hours of matches since the patch, too few for the builder (8 were enough "
            "in tests). Run it again later; the page stays as it is."
        ) from exc
    for old in BUILDS.glob("[0-9]*.json"):  # of a hero who had a build in an earlier run
        if int(old.stem) not in data.heroes:
            old.unlink()
    return roster.changed_rules(WORK, data)


def types_all(client) -> None:
    """Add a gun, a vitality and a spirit build for every hero. Leaves BUILDS as it is."""
    from . import assets, bytype

    if not (BUILDS / "summary.json").exists() or not (WORK / "effects.pkl").exists():
        raise SystemExit("no builds yet: run `deadlock-solved build` first")
    bytype.run(WORK, assets.load(client), BUILDS, TYPES)


def long_all(client) -> None:
    """Work out how every build goes on in a long game. Leaves BUILDS and TYPES as they are."""
    from . import assets, longgame

    if not (BUILDS / "summary.json").exists() or not (WORK / "effects.pkl").exists():
        raise SystemExit("no builds yet: run `deadlock-solved build` first")
    longgame.run(WORK, assets.load(client), BUILDS, TYPES, LONG)


def timing_all(client) -> None:
    """Find the long-game buys that nobody makes that late. Only reads the other stages."""
    from . import assets, timing

    if not (LONG / "summary.json").exists():
        raise SystemExit("no long-game buys yet: run `deadlock-solved long` first")
    timing.run(WORK, assets.load(client), BUILDS, TYPES, LONG, TIMING)


def instead_all(client) -> None:
    """Find which buy each optional item replaces. Only reads the other stages."""
    from . import assets, instead

    if not (BUILDS / "summary.json").exists():
        raise SystemExit("no builds yet: run `deadlock-solved build` first")
    instead.run(WORK, assets.load(client), BUILDS, TYPES, LONG, TIMING, INSTEAD)


def lane_all(client) -> None:
    """Count which healing items are bought in lane. Only reads BUILDS."""
    from . import assets, lane

    if not (BUILDS / "summary.json").exists():
        raise SystemExit("no builds yet: run `deadlock-solved build` first")
    lane.run(client, assets.load(client), BUILDS, LANE)


def brawl_all(client) -> None:
    """Street Brawl: pull its new matches and rank the items for every hero. Touches no build."""
    from . import assets, brawl, brawl_games, fetch

    # A new event item must be known, so the saved list of yesterday will not do. It is not
    # replaced: the builds on the page belong to it.
    data = assets.load(SimpleNamespace(get_json=lambda url, max_age: client.fetch_json(url)))
    known = data.items.keys() | data.abilities.keys()
    run = brawl_games.fetch(client, data.event_items, frozenset(known))
    tier = {i: raw["item_tier"] for i, raw in data.items.items() if i not in data.event_items}
    games = brawl_games.load(brawl_games.files(run), tier, data.abilities)
    strong = brawl.strong_players(fetch.band_dir(config.MIN_BADGE))
    brawl.run(games, data, strong, brawl_games.rules(client), run, BRAWL)


def render_all(client) -> None:
    from . import assets, render

    if not (BUILDS / "summary.json").exists():
        raise SystemExit("no builds yet: run `deadlock-solved build` first")
    extra = TYPES, LONG, BRAWL, WORTH, LANE, TIMING, INSTEAD
    page = render.render(client, assets.load(client), BUILDS, config.SITE, *extra)
    log.info("page written to %s", page)


EXTRA = {  # steps that the page can do without
    types_all: "the gun, vitality and spirit builds",
    long_all: "how the builds go on in a long game",
    timing_all: "the check for buys that come too late",
    lane_all: "lane healing",
    instead_all: "what optional items replace",
    brawl_all: "new Street Brawl lists",
}
QUIET = {timing_all, instead_all}  # and that are no reason to hold a new page back
COMMANDS = {
    "fetch": (fetch_all,),
    "build": (build_all,),
    "types": (types_all,),
    "long": (long_all,),
    "timing": (timing_all,),
    "lane": (lane_all,),
    "instead": (instead_all,),
    "brawl": (brawl_all,),
    "render": (render_all,),
    "all": (fetch_all, build_all, types_all, long_all, timing_all, lane_all)
    + (instead_all, brawl_all, render_all),
}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(prog="deadlock-solved", description=__doc__)
    parser.add_argument("command", choices=list(COMMANDS))
    client = config.make_client()
    steps = COMMANDS[parser.parse_args().command]
    failed, changed = [], []
    for step in steps:
        try:
            changed += step(client) or []
        except Exception:
            # The builds people play must reach the page even if the extra ones fail.
            if step not in EXTRA or step is steps[-1]:
                raise
            log.exception("this time without %s", EXTRA[step])
            if step not in QUIET:
                failed.append(EXTRA[step])
    notes = [f"without {' and '.join(failed)}"] if failed else []
    if changed:
        notes.append(f"the game's rules seem to have changed: {'; '.join(changed)}")
    if notes:
        raise SystemExit(f"ready, but {', and '.join(notes)}")


if __name__ == "__main__":
    main()
