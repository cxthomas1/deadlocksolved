"""Turn data/builds/*.json into one self-contained page."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

from . import icons
from .assets import Assets

log = logging.getLogger(__name__)
TEMPLATE = Path(__file__).with_name("page.html")


def _rounded(x, digits=4):
    if isinstance(x, float):
        # Browsers cannot read NaN or Infinity, which very small samples can give.
        return round(x, digits) if math.isfinite(x) else None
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


def load_extra(folder: Path | None, built_at: int) -> tuple[dict, dict]:
    """What a later step added, by hero, if it was made from these very builds."""
    if not folder:
        return {}, {}
    try:
        summary = json.loads((folder / "summary.json").read_text())
        if summary["made_from"] == built_at:
            files = folder.glob("[0-9]*.json")
            return summary, {int(f.stem): json.loads(f.read_text()) for f in files}
        why = "they belong to older builds"
    except (OSError, ValueError, KeyError, TypeError) as e:  # a missing or broken file
        why = repr(e)
    log.warning("nothing from %s, run `deadlock-solved %s`: %s", folder, folder.name, why)
    return {}, {}


def _with_longer(hero: dict, late: dict) -> int:
    """Add how each order goes on in a long game, if that was made from this very order.

    Returns how many orders go without. Whatever is in the file, the builds stay as they are.
    """
    rows = {"tabs": enumerate(hero["styles"]), "types": hero.get("types", {}).items()}
    without = 0
    for part, builds in rows.items():
        for key, row in builds:
            if not row.get("path"):
                continue
            order = [[p["item"], [x["item"] for x in p["sell"]]] for p in row["path"]]
            try:
                more = late[part][str(key)]
                if more["after"] == order:
                    row["longer"] = {k: v for k, v in more.items() if k != "after"}
            except (KeyError, TypeError, AttributeError):
                pass
            without += "longer" not in row
    return without


def page_data(
    assets: Assets, builds: Path, types: Path | None = None, long: Path | None = None
) -> dict:
    summary = json.loads((builds / "summary.json").read_text())
    type_facts, by_type = load_extra(types, summary["built_at"])
    long_facts, by_long = load_extra(long, summary["built_at"])
    heroes = []
    for hid, raw in assets.heroes.items():
        path = builds / f"{hid}.json"
        if not path.exists():
            continue
        hero = json.loads(path.read_text())
        for style in hero["styles"]:
            _with_imbues(style, assets.catalog)
            style.pop("curve", None)
        hero["color"] = (raw.get("colors") or {}).get("style_hex", "#31565e")
        hero["abilities"] = list(assets.signature[hid])
        if by_type.get(hid):
            hero["types"] = by_type[hid]
            for row in hero["types"].values():
                if "path" in row:
                    _with_imbues(row, assets.catalog)
        heroes.append(hero)
    if long_facts and (n := sum(_with_longer(h, by_long.get(h["id"])) for h in heroes)):
        log.warning("%d builds without their long part, run `deadlock-solved long`", n)
    heroes.sort(key=lambda h: h["name"])
    items = assets.catalog.items.items()
    abilities = {a for sig in assets.signature.values() for a in sig}
    return {
        "facts": summary["facts"],
        "checks": summary["checks"],
        "built_at": summary["built_at"],
        "items": {i: {"n": it.name, "s": it.slot, "c": it.cost} for i, it in items},
        "abilities": {a: {"n": assets.abilities[a]["name"]} for a in sorted(abilities)},
        "names": {h: raw["name"] for h, raw in assets.heroes.items()},
        "heroes": heroes,
    } | {k: v for k, v in (("types", type_facts), ("long", long_facts)) if v}


def _icons(client, assets: Assets, data: dict) -> str:
    """Add each icon's place on its sheet to the data; return the sheets as CSS."""

    def first(raw, *keys):
        return next((raw[k] for k in keys if raw.get(k)), None)

    shop = {i: first(assets.items[i], "shop_image_webp", "image_webp") for i in data["items"]}
    faces = {
        h["id"]: first(
            assets.heroes[h["id"]].get("images") or {}, "icon_image_small_webp", "icon_image_small"
        )
        for h in data["heroes"]
    }
    spells = {a: first(assets.abilities[a], "image_webp", "image") for a in data["abilities"]}
    css = []
    sheets = ("item", shop, 80, data["items"]), ("spell", spells, 56, data["abilities"])
    sheets += (("face", faces, 144, {h["id"]: h for h in data["heroes"]}),)
    for name, urls, size, rows in sheets:
        sheet = icons.sprite(client, urls, size)
        if not sheet:
            continue
        for key, cell in sheet["at"].items():
            x, y = cell % icons.COLUMNS, cell // icons.COLUMNS
            across = 100 * x / (icons.COLUMNS - 1)
            rows[key]["at"] = f"{across:.3f}% {100 * y / max(sheet['rows'] - 1, 1):.3f}%"
        css.append(
            f".i-{name}{{background-image:url({sheet['src']});"
            f"background-size:{100 * icons.COLUMNS}% {100 * sheet['rows']}%}}"
        )
    return "\n".join(css)


def render(
    client,
    assets: Assets,
    builds: Path,
    site: Path,
    types: Path | None = None,
    long: Path | None = None,
) -> Path:
    data = page_data(assets, builds, types, long)
    css = _icons(client, assets, data)
    # "</" inside a script element could end it early.
    text = json.dumps(_rounded(data), separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    page = TEMPLATE.read_text().replace("/*ICONS*/", css).replace("/*DATA*/", text)
    site.mkdir(parents=True, exist_ok=True)
    out = site / "index.html"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(page)
    tmp.replace(out)
    return out
