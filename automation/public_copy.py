"""Makes the public copy of the finished page: the same page with a description for search engines.

python automation/public_copy.py site/index.html <folder>
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ABOUT = (
    "Item builds for every Deadlock hero, worked out from ranked match data: item order, abilities, "
    "imbues and what to sell. Plus which item to take in Street Brawl, and a few changes worth trying."
)


def public(text: str) -> str:
    new = (
        f'<meta name="description" content="{ABOUT}">\n'
        '<meta property="og:title" content="Deadlock Solved">\n'
        f'<meta property="og:description" content="{ABOUT}">'
    )
    text, n = re.subn(r'<meta name="claude:search" content="[^"]*">', new, text, count=1)
    if n != 1:
        raise SystemExit("the page has no claude:search line")
    return text


if __name__ == "__main__":
    folder = Path(sys.argv[2])
    folder.mkdir(parents=True, exist_ok=True)
    page = public(Path(sys.argv[1]).read_text(encoding="utf-8"))
    (folder / "index.html").write_text(page, encoding="utf-8", newline="\n")
