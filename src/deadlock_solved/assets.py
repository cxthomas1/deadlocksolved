"""Heroes, items and ranks from the API's asset data."""

from __future__ import annotations

from dataclasses import dataclass

from . import config
from .economy import Catalog, Item

DAY = 86400


@dataclass(frozen=True)
class Assets:
    catalog: Catalog  # items the normal-mode shop sells
    event_items: frozenset[int]  # free holiday items: their matches are dropped
    items: dict[int, dict]  # raw upgrade data by id
    abilities: dict[int, dict]  # raw ability data by id
    heroes: dict[int, dict]  # playable heroes by id
    signature: dict[int, tuple[int, ...]]  # hero -> its four ability ids


def load(client) -> Assets:
    raw = client.get_json(f"{config.API}/v1/assets/items", max_age=DAY)
    heroes = client.get_json(f"{config.API}/v1/assets/heroes", max_age=DAY)
    upgrades = {i["id"]: i for i in raw if i.get("type") == "upgrade"}
    by_class = {i["class_name"]: i["id"] for i in raw}
    abilities = {i["id"]: i for i in raw if i.get("type") == "ability"}

    def named(i):  # event items ship without a display name
        return i.get("name") and i["name"] != i["class_name"]

    shop = {
        k: i
        for k, i in upgrades.items()
        if i.get("shopable") and named(i) and 1 <= i["item_tier"] <= 4
    }
    event = frozenset(k for k, i in upgrades.items() if i.get("shopable") and not named(i))
    catalog = Catalog(
        Item(
            id=k,
            name=i["name"],
            cost=i["cost"],
            tier=i["item_tier"],
            slot=i["item_slot_type"],
            components=tuple(
                by_class[c] for c in i.get("component_items") or [] if by_class.get(c) in shop
            ),
            active=bool(i.get("is_active_item")),
            imbue=bool(i.get("imbue")),
            melee="melee" in str(i.get("description", "")).lower(),
        )
        for k, i in shop.items()
    )
    playable = {h["id"]: h for h in heroes if h.get("player_selectable") and not h.get("disabled")}
    signature = {
        hid: tuple(by_class[h["items"][f"signature{n}"]] for n in range(1, 5))
        for hid, h in playable.items()
    }
    return Assets(catalog, event, upgrades, abilities, playable, signature)
