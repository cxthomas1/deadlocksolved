"""The code of "Copy build": what the game reads from it is what the page put in."""

from __future__ import annotations

import base64
import json
import struct
import subprocess
from pathlib import Path

import pytest

from deadlock_solved import render

BUILD = {
    "hero": 13,
    "name": "Gun | Deadlock Solved",
    "about": "Haze, ünd → more. " + "x" * 200,
    "time": 1798853646,
    "steps": [
        {"ability": 2948410412, "level": 0, "cost": 0},
        {"ability": 2948410412, "level": 3, "cost": 5},
    ],
}
ITEMS = [{"id": 4104549924, "note": "Sell for Ricochet"}, {"id": 1292979587, "imbue": 2948410412}]


def node(code: str) -> str:
    try:
        done = subprocess.run(
            ["node", "-"],
            input=render.GAME_CODE.read_text(encoding="utf-8") + code,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
    except FileNotFoundError:
        pytest.skip("no node here")
    assert done.returncode == 0, done.stderr
    return done.stdout


def fields(data: bytes) -> list[tuple[int, int | float | bytes]]:
    """The fields of one protobuf message."""
    at, out = 0, []

    def number():
        nonlocal at
        value = shift = 0
        while True:
            byte = data[at]
            at += 1
            value |= (byte & 127) << shift
            shift += 7
            if byte < 128:
                return value - (1 << 64) if value >> 63 else value

    while at < len(data):
        key = number()
        kind = key & 7
        if kind == 0:
            out.append((key >> 3, number()))
        elif kind == 5:
            out.append((key >> 3, struct.unpack_from("<f", data, at)[0]))
            at += 4
        else:
            assert kind == 2
            size = number()
            assert at + size <= len(data)
            out.append((key >> 3, data[at : at + size]))
            at += size
    return out


def message(code: str) -> bytes:
    """Open the zstd frame: one block that is stored as it is."""
    raw = base64.b64decode(code, validate=True)
    assert raw[:5] == b"\x28\xb5\x2f\xfd\x60"
    size = int.from_bytes(raw[5:7], "little") + 256
    assert int.from_bytes(raw[7:10], "little") == size << 3 | 1
    assert len(raw) == size + 10
    return raw[10:]


def test_the_game_reads_what_the_page_shows():
    boxes = [
        {"name": "Lane", "width": 545, "height": 170, "items": ITEMS},
        {"name": "Healing", "width": 193, "height": 170, "items": ITEMS[:1], "optional": 1},
    ]
    code = node(f"console.log(gcCode({json.dumps(BUILD | {'boxes': boxes})}))").strip()
    top = fields(message(code))
    assert top[:5] == [
        (1, 1),
        (2, 13),
        (4, BUILD["time"]),
        (5, BUILD["name"].encode()),
        (6, BUILD["about"].encode()),
    ]
    *lists, order = fields(top[5][1])
    first, second = (fields(x) for _, x in lists)
    assert [fields(x) for k, x in first if k == 1] == [
        [(1, 4104549924), (2, b"Sell for Ricochet")],
        [(1, 1292979587), (5, 2948410412)],
    ]
    assert first[2:] == [(2, b"Lane"), (4, 545.0), (5, 170.0)]
    assert second[1:] == [(2, b"Healing"), (4, 193.0), (5, 170.0), (6, 1)]
    # The unlock is paid with an unlock, the upgrade with its ability points.
    assert order[0] == 2
    assert [fields(x) for _, x in fields(order[1])] == [
        [(1, 2948410412), (2, 2), (3, -1)],
        [(1, 2948410412), (2, 1), (3, -5)],
    ]


def test_boxes_hold_their_items():
    sizes = [(6, 0, 0), (6, 2, 3), (7, 1, 4), (13, 0, 6), (11, 0, 0), (12, 0, 0), (5, 2, 0)]
    line = "gcLine([a,b,c].map(n=>({items:Array(n).fill(0)})))"
    found = json.loads(
        node(f"console.log(JSON.stringify({json.dumps(sizes)}.map(([a,b,c])=>{line})))")
    )
    for size, boxes in zip(sizes, found, strict=True):
        assert [len(b["items"]) for b in boxes] == [n for n in size if n]
        assert len({b["height"] for b in boxes}) == 1
        assert sum(b["width"] for b in boxes) <= 1060
        for b in boxes:
            columns, rows = int(b["width"] // 88), (b["height"] - 25) // 145
            assert columns * rows >= len(b["items"])


def test_the_button_is_on_the_page():
    folder = Path(render.__file__).parent
    assert "/*GAME_CODE*/" in (folder / "page.html").read_text(encoding="utf-8")
    assert 'id="qcopy"' in (folder / "quick.js").read_text(encoding="utf-8")
