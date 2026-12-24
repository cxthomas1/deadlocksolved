"""Pack the game's icons into a few sprite sheets, so the page stays one file."""

from __future__ import annotations

import base64
import io
import logging
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image

from .http import ApiError

log = logging.getLogger(__name__)
COLUMNS = 16


def sprite(client, urls: dict[int, str | None], size: int) -> dict | None:
    """One sheet for all `urls`: {"src": data URI, "at": {id: cell}, "rows": n}.

    Returns None if the image host cannot be reached; the page then shows letters.
    """
    urls = {k: u for k, u in urls.items() if u}
    try:
        with ThreadPoolExecutor(8) as pool:
            files = list(pool.map(client.get_bytes, urls.values()))
    except (ApiError, requests.RequestException) as exc:
        log.warning("icons left out: %s", exc)
        return None
    rows = -(-len(urls) // COLUMNS)
    sheet = Image.new("RGBA", (COLUMNS * size, rows * size))
    for n, raw in enumerate(files):
        icon = Image.open(io.BytesIO(raw)).convert("RGBA")
        icon.thumbnail((size, size), Image.Resampling.LANCZOS)
        x = n % COLUMNS * size + (size - icon.width) // 2
        sheet.paste(icon, (x, n // COLUMNS * size + (size - icon.height) // 2))
    out = io.BytesIO()
    sheet.save(out, "WEBP", quality=80, method=6)
    data = base64.b64encode(out.getvalue()).decode()
    return {
        "src": f"data:image/webp;base64,{data}",
        "at": {k: n for n, k in enumerate(urls)},
        "rows": rows,
    }
