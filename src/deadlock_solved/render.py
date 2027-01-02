"""Turn data/builds/*.json into one self-contained page."""

from __future__ import annotations

import base64
import json
import logging
import math
from pathlib import Path

from . import icons, lane
from . import worth as worth_file
from .assets import Assets

log = logging.getLogger(__name__)
TEMPLATE = Path(__file__).with_name("page.html")
ALLEY = Path(__file__).with_name("alley.webp")  # the game's own art, behind the headings
QUICK_LOOK = [Path(__file__).with_name(f"quick.{kind}") for kind in ("css", "js")]
GAME_CODE = Path(__file__).with_name("gamecode.js")  # the button "Copy build"
BRAWL_LOOK = [Path(__file__).with_name(f"brawl.{kind}") for kind in ("css", "js")]
TUTORIALS = Path(__file__).with_name("tutorials.json")  # how each hero is played, by name
WORTH_LOOK = [Path(__file__).with_name(f"worth.{kind}") for kind in ("css", "js")]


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


def load_brawl(folder: Path | None, assets: Assets) -> dict:
    """The Street Brawl lists for the page, or nothing. They stand on their own, so they need not
    be from the same day as the builds."""
    if not folder or not (folder / "summary.json").exists():
        return {}

    def short(tiers: list[dict]) -> list[dict]:
        """Rows without the names of their fields: there are 7,000 of them."""
        keys = "item", "worth", "sd", "liked", "strong", "all", "early", "enhanced", "enhanced_sd"
        rows = [[[_rounded(r.get(k), 2) for k in keys] for r in t["items"]] for t in tiers]
        return [t | {"items": r} for t, r in zip(tiers, rows, strict=True)]

    try:
        data = json.loads((folder / "summary.json").read_text())
        data["tiers"] = short(data["tiers"])
        data["heroes"] = {}
        for f in folder.glob("[0-9]*.json"):
            hero = json.loads(f.read_text())
            if hero["id"] in assets.heroes:
                data["heroes"][hero["id"]] = hero | {"tiers": short(hero["tiers"])}
        # The Legendary items exist only in this mode, so the other pages do not know them.
        seen = {r[0] for t in data["tiers"] for r in t["items"]}
        data["items"] = {
            i: {"n": assets.items[i]["name"], "s": assets.items[i]["item_slot_type"]}
            for i in sorted(seen - set(assets.catalog.items))
        }
        return data
    except (OSError, ValueError, KeyError, TypeError) as e:
        log.warning("the page goes without Street Brawl, run `deadlock-solved brawl`: %r", e)
        return {}


def page_data(
    assets: Assets,
    builds: Path,
    types: Path | None = None,
    long: Path | None = None,
    brawl: Path | None = None,
    worth: Path | None = None,
    healing: Path | None = None,
    timing: Path | None = None,
    instead: Path | None = None,
) -> dict:
    summary = json.loads((builds / "summary.json").read_text())
    type_facts, by_type = load_extra(types, summary["built_at"])
    long_facts, by_long = load_extra(long, summary["built_at"])
    tutorials = json.loads(TUTORIALS.read_text(encoding="utf-8"))
    heroes = []
    for hid, raw in assets.heroes.items():
        path = builds / f"{hid}.json"
        if not path.exists():
            continue
        hero = json.loads(path.read_text())
        for style in hero["styles"]:
            _with_imbues(style, assets.catalog)
            style.pop("curve", None)
        hero["color"] = (raw.get("colors") or {}).get("style_hex", "#30483d")
        hero["abilities"] = list(assets.signature[hid])
        if text := tutorials.get(raw["name"]):
            hero["tutorial"] = text
        if by_type.get(hid):
            hero["types"] = by_type[hid]
            for row in hero["types"].values():
                if "path" in row:
                    _with_imbues(row, assets.catalog)
        heroes.append(hero)
    if long_facts and (n := sum(_with_longer(h, by_long.get(h["id"])) for h in heroes)):
        log.warning("%d builds without their long part, run `deadlock-solved long`", n)
    from . import instead as swaps  # these two read this module
    from . import timing as late_buys

    late_buys.add(timing, summary["built_at"], heroes)
    heroes.sort(key=lambda h: h["name"])
    extra = {"types": type_facts, "long": long_facts, "brawl": load_brawl(brawl, assets)}
    ideas = worth_file.load(worth, summary["built_at"], heroes, assets.catalog.items, assets.heroes)
    extra["worth"] = ideas  # from a tool of its own; empty without its file
    lane.add(healing, summary["built_at"], heroes, assets.catalog)
    swaps.add(instead, summary["built_at"], heroes)  # last: it looks at what is optional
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
    } | {k: v for k, v in extra.items() if v}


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
    if rare := data.get("brawl", {}).get("items"):
        rare_urls = {i: first(assets.items[i], "shop_image_webp", "image_webp") for i in rare}
        sheets += (("rare", rare_urls, 80, rare),)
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
    brawl: Path | None = None,
    worth: Path | None = None,
    healing: Path | None = None,
    timing: Path | None = None,
    instead: Path | None = None,
) -> Path:
    data = page_data(assets, builds, types, long, brawl, worth, healing, timing, instead)
    css = _icons(client, assets, data)
    # "</" inside a script element could end it early.
    text = json.dumps(_rounded(data), separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    # Windows would read and write another character set and other line ends if not told.
    page = TEMPLATE.read_text(encoding="utf-8")
    look = [f.read_text(encoding="utf-8") for f in QUICK_LOOK]
    page = page.replace("/*QUICK_CSS*/", look[0]).replace("/*QUICK_JS*/", look[1])
    page = page.replace("/*GAME_CODE*/", GAME_CODE.read_text(encoding="utf-8"))
    look = [f.read_text(encoding="utf-8") if "brawl" in data else "" for f in BRAWL_LOOK]
    page = page.replace("/*BRAWL_CSS*/", look[0]).replace("/*BRAWL_JS*/", look[1])
    look = [f.read_text(encoding="utf-8") if "worth" in data else "" for f in WORTH_LOOK]
    page = page.replace("/*WORTH_CSS*/", look[0]).replace("/*WORTH_JS*/", look[1])
    alley = base64.b64encode(ALLEY.read_bytes()).decode()
    page = page.replace("/*ALLEY*/", f"data:image/webp;base64,{alley}")
    page = page.replace("/*ICONS*/", css).replace("/*DATA*/", text)
    site.mkdir(parents=True, exist_ok=True)
    out = site / "index.html"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(page, encoding="utf-8", newline="\n")
    tmp.replace(out)
    return out
