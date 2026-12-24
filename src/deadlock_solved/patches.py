"""Find when the current balance began.

The newest patch post is often not a balance change (holiday events, Street
Brawl hotfixes), so posts are scored by the gameplay lines they contain outside
any Street Brawl section.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from datetime import datetime

from . import config

CHANGE = re.compile(
    r"\b(increased|reduced|decreased|changed|rescaled|now|no longer)\b", re.IGNORECASE
)
NUMBER = re.compile(r"\d")


@dataclass(frozen=True)
class Patch:
    title: str
    link: str
    published: int  # unix seconds
    changes: int  # gameplay lines that apply to the normal mode


def normal_mode_lines(title: str, content: str) -> list[str]:
    """Lines that change numbers in the normal game mode."""
    if re.search(r"street brawl", title, re.IGNORECASE):
        return []
    text = re.sub(r"(?i)<br\s*/?>|</p>|</li>", "\n", content)
    text = html.unescape(re.sub(r"<[^>]+>", "", text))
    lines, brawl = [], False
    for line in (ln.strip() for ln in text.splitlines()):
        if not line.startswith("-"):
            if line:  # a section heading switches Street Brawl sections on or off
                brawl = "street brawl" in line.lower()
            continue
        if brawl or re.match(r"-+\s*(street brawl|sandbox)", line, re.IGNORECASE):
            continue
        if CHANGE.search(line) and NUMBER.search(line):
            lines.append(line)
    return lines


def parse(posts: list[dict]) -> list[Patch]:
    out = []
    for p in posts:
        title = p.get("title", "")
        content = p.get("content_encoded") or p.get("content") or ""
        when = datetime.fromisoformat(p["pub_date"])
        out.append(
            Patch(
                title,
                p.get("link", ""),
                int(when.timestamp()),
                len(normal_mode_lines(title, content)),
            )
        )
    return sorted(out, key=lambda p: -p.published)


def current(client) -> tuple[Patch, list[Patch]]:
    """The patch that started the current balance, and any newer posts."""
    posts = client.get_json(f"{config.API}/v2/patches", max_age=3600)
    patches = parse(posts)
    if config.PATCH_START:
        start = int(config.PATCH_START)
        chosen = Patch("Set by DEADLOCK_SOLVED_PATCH_START", "", start, 0)
    else:
        chosen = next(p for p in patches if p.changes)
    return chosen, [p for p in patches if p.published > chosen.published]
