"""Shop rules: what a build order costs, and whether it is legal and affordable.

Rules (checked against match data and patch notes, December 2026):
* An upgrade consumes the components you own and is discounted by their full cost.
* Selling refunds half of an item's cost.
* 9 item slots are open from the start; destroyed Walkers open up to 3 more.
* At most 4 active items fit on the bar.
Item costs, components and flags come from the API's asset data, not from here.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

BASE_SLOTS = 9
MAX_SLOTS = 12
MAX_ACTIVES = 4
SELL_REFUND = 0.5


@dataclass(frozen=True)
class Item:
    id: int
    name: str
    cost: int
    tier: int
    slot: str  # weapon | vitality | spirit
    components: tuple[int, ...] = ()
    active: bool = False
    imbue: bool = False
    melee: bool = False  # its effect is about melee hits


@dataclass(frozen=True)
class Step:
    """Buy `buy`, first selling every item in `sell`."""

    buy: int
    sell: tuple[int, ...] = ()
    slots: int = MAX_SLOTS  # item slots a typical player has open by now


@dataclass
class StepResult:
    item: Item
    sold: list[Item]
    merged: list[Item]
    price: int  # souls paid at the counter, before sale refunds
    total_needed: int  # souls that must have been earned to reach this step
    afford_s: float | None  # when a typical player has earned that much
    held: list[int]
    spent: dict[str, int]  # investment per category after this step
    problems: list[str] = field(default_factory=list)


class Catalog:
    def __init__(self, items: Iterable[Item]):
        self.items = {i.id: i for i in items}
        self.builds_into: dict[int, list[int]] = {}
        for item in self.items.values():
            for comp in item.components:
                self.builds_into.setdefault(comp, []).append(item.id)

    def __getitem__(self, item_id: int) -> Item:
        return self.items[item_id]

    def __contains__(self, item_id: int) -> bool:
        return item_id in self.items

    def ancestors(self, item_id: int) -> set[int]:
        """Every direct or indirect component of an item."""
        out: set[int] = set()
        stack = list(self.items[item_id].components)
        while stack:
            comp = stack.pop()
            if comp not in out and comp in self.items:
                out.add(comp)
                stack.extend(self.items[comp].components)
        return out

    def merged_by(self, item_id: int, held: Iterable[int]) -> list[int]:
        """Held items this purchase consumes.

        A missing middle component does not block credit for a lower one:
        owning Extra Spirit still discounts Boundless Spirit.
        """
        held = set(held)
        used: list[int] = []
        stack = list(self.items[item_id].components)
        while stack:
            comp = stack.pop()
            if comp in held and comp not in used:
                used.append(comp)
            elif comp in self.items:
                stack.extend(self.items[comp].components)
        return used


def walk(
    catalog: Catalog,
    steps: Iterable[Step],
    souls_to_time: Callable[[float], float | None] = lambda souls: None,
) -> list[StepResult]:
    """Play a build order through the shop and record every rule it breaks."""
    held: list[int] = []
    bought: set[int] = set()
    needed = 0.0
    out: list[StepResult] = []
    for step in steps:
        item = catalog[step.buy]
        problems = []
        if item.id in held:
            problems.append(f"already owns {item.name}")
        elif item.id in bought:
            problems.append(f"buys {item.name} twice")
        built = [catalog[h].name for h in held if item.id in catalog.ancestors(h)]
        if built:
            problems.append(f"{item.name} is already part of {built[0]}")
        sold = []
        for sid in step.sell:
            if sid in held:
                held.remove(sid)
                sold.append(catalog[sid])
                needed -= catalog[sid].cost * SELL_REFUND
            else:
                problems.append(f"sells {catalog[sid].name} without owning it")
        merged = [catalog[m] for m in catalog.merged_by(item.id, held)]
        price = item.cost - sum(m.cost for m in merged)
        for m in merged:
            held.remove(m.id)
        held.append(item.id)
        bought.add(item.id)
        needed += price
        when = souls_to_time(needed)
        if len(held) > step.slots:
            problems.append(f"needs {len(held)} slots, {step.slots} open")
        if sum(catalog[h].active for h in held) > MAX_ACTIVES:
            problems.append(f"more than {MAX_ACTIVES} active items")
        spent = {"weapon": 0, "vitality": 0, "spirit": 0}
        for h in held:
            spent[catalog[h].slot] += catalog[h].cost
        out.append(
            StepResult(item, sold, merged, price, round(needed), when, list(held), spent, problems)
        )
    return out
