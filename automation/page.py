"""Reads what a finished page says about itself: the data it was made from."""

from __future__ import annotations

import json

MARK = '<script id="data" type="application/json">'


def read(text: str) -> dict:
    start = text.index(MARK) + len(MARK)
    return json.JSONDecoder().raw_decode(text, start)[0]
