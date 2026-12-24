"""Turn data/builds/*.json into one self-contained page."""

from __future__ import annotations

import json
from pathlib import Path

from .assets import Assets

TEMPLATE = Path(__file__).with_name("page.html")


def _rounded(x, digits=4):
    if isinstance(x, float):
        return round(x, digits)
    if isinstance(x, dict):
        return {k: _rounded(v, digits) for k, v in x.items()}
    if isinstance(x, list):
        return [_rounded(v, digits) for v in x]
    return x


def _with_imbues(style: dict, catalog) -> None:
    """Note on each imbue step which ability most players put it on."""
    for step in style.get("path", []):
        rows = style["imbues"].get(str(step["item"]))
        if catalog[step["item"]].imbue and rows:
            step["imbue"] = rows[0]["ability"]


def page_data(assets: Assets, builds: Path) -> dict:
    summary = json.loads((builds / "summary.json").read_text())
    heroes = []
    for hid in assets.heroes:
        path = builds / f"{hid}.json"
        if not path.exists():
            continue
        hero = json.loads(path.read_text())
        raw = assets.heroes[hid]
        for style in hero["styles"]:
            _with_imbues(style, assets.catalog)
            style.pop("curve", None)
        images = raw.get("images") or {}
        hero |= {
            "img": images.get("icon_image_small_webp") or images.get("icon_image_small"),
            "color": (raw.get("colors") or {}).get("style_hex", "#31565e"),
            "abilities": list(assets.signature[hid]),
        }
        heroes.append(hero)
    heroes.sort(key=lambda h: h["name"])

    def picture(raw, *keys):
        return next((raw[k] for k in keys if raw.get(k)), None)

    items = {
        i: {
            "n": it.name,
            "s": it.slot,
            "c": it.cost,
            "img": picture(assets.items[i], "shop_image_webp", "image_webp", "image"),
        }
        for i, it in assets.catalog.items.items()
    }
    abilities = {
        a: {"n": assets.abilities[a]["name"]} for sig in assets.signature.values() for a in sig
    }
    data = {
        "facts": summary["facts"],
        "checks": summary["checks"],
        "built_at": summary["built_at"],
        "items": items,
        "abilities": abilities,
        "names": {h: raw["name"] for h, raw in assets.heroes.items()},
        "heroes": heroes,
    }
    return _rounded(data)


def render(client, assets: Assets, builds: Path, site: Path) -> Path:
    data = json.dumps(page_data(assets, builds), separators=(",", ":"))
    # "</" inside a script element could end it early.
    page = TEMPLATE.read_text().replace("/*DATA*/", data.replace("</", "<\\/"))
    site.mkdir(parents=True, exist_ok=True)
    out = site / "index.html"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(page)
    tmp.replace(out)
    return out
