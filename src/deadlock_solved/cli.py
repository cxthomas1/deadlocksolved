"""Command line entry point."""

from __future__ import annotations

import argparse
import logging
import time


def fetch_all() -> dict:
    from . import assets, config, fetch, patches

    client = config.make_client()
    data = assets.load(client)
    patch, newer = patches.current(client)
    logging.info("balance patch: %s", patch.title.strip())
    for p in newer:
        logging.info("newer post without normal-mode balance changes: %s", p.title.strip())
    probe_after = max((p.published for p in newer), default=2**62)
    summary = fetch.fetch_band(
        client, patch.published, int(time.time()), data.event_items, probe_after
    )
    logging.info("%s", summary)
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(prog="deadlock-solved")
    parser.add_argument("command", choices=["fetch"])
    args = parser.parse_args()
    if args.command == "fetch":
        fetch_all()


if __name__ == "__main__":
    main()
