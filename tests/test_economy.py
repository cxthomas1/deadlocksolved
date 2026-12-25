from deadlock_solved.economy import Catalog, Item, Step, walk

CAT = Catalog(
    [
        Item(1, "Extra Spirit", 800, 1, "spirit"),
        Item(2, "Improved Spirit", 1600, 2, "spirit", components=(1,)),
        Item(3, "Boundless Spirit", 6400, 4, "spirit", components=(2,)),
        Item(4, "Extra Regen", 800, 1, "vitality"),
        Item(5, "Warp Stone", 3200, 3, "vitality", active=True),
    ]
    + [Item(100 + i, f"Active {i}", 800, 1, "weapon", active=True) for i in range(4)]
    + [Item(200 + i, f"Filler {i}", 800, 1, "weapon") for i in range(12)]
)


def test_components_are_credited_and_free_their_slot():
    r = walk(CAT, [Step(1), Step(2), Step(3)])
    assert [s.price for s in r] == [800, 800, 4800]
    assert r[-1].total_needed == 6400
    assert r[-1].held == [3]
    assert r[-1].spent["spirit"] == 6400
    assert not any(s.problems for s in r)


def test_lower_component_still_discounts_when_the_middle_one_is_skipped():
    assert walk(CAT, [Step(1), Step(3)])[-1].price == 5600


def test_sale_refunds_half():
    r = walk(CAT, [Step(4), Step(5, sell=(4,))])
    assert r[-1].total_needed == 800 + 3200 - 400
    assert [i.name for i in r[-1].sold] == ["Extra Regen"]


def test_illegal_orders_are_reported():
    assert "already part of" in walk(CAT, [Step(1), Step(2), Step(1)])[-1].problems[-1]
    assert "without owning" in walk(CAT, [Step(5, sell=(4,))])[-1].problems[0]
    assert "active" in walk(CAT, [Step(100 + i) for i in range(4)] + [Step(5)])[-1].problems[0]
    over = walk(CAT, [Step(200 + i, slots=9) for i in range(10)])
    assert not over[8].problems and "slots" in over[9].problems[0]


def test_affordability_uses_the_soul_curve():
    r = walk(CAT, [Step(4), Step(5)], souls_to_time=lambda souls: souls / 10)
    assert [s.afford_s for s in r] == [80, 400]
