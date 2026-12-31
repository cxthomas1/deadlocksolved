"""The automatic update: when it runs, and that it never lets a broken page through."""

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "automation"))

import check_page
import due
import page
import public_copy

DAY = 86400
NOW = 1_800_000_000


def made(built, matches=1000, patch=NOW - 20 * DAY):
    def order():
        return {"path": [{"item": 5}], "longer": {}, "healing": {}}

    types = {t: order() for t in ("gun", "vitality")} | {"spirit": {"style": 0}}
    heroes = [
        {"id": h, "name": f"Hero {h}", "styles": [order()], "recommended": 0, "types": types}
        for h in range(1, 4)
    ]
    run = {"patch": {"title": "x", "published": patch}, "event_windows_skipped": 0}
    facts = {"matches": matches, "first_match": patch, "last_match": built - 3600, "run": run}
    checks = {"placebo_z_sd": 1.0, "split_half_correlation": 0.7, "api_wpa": {"correlation": 0.8}}
    return copy.deepcopy(
        {
            "built_at": built,
            "facts": facts,
            "checks": checks,
            "heroes": heroes,
            "types": {"made_from": built},
            "long": {"made_from": built},
            "brawl": {"built_at": built, "heroes": {str(h): {} for h in range(1, 4)}},
            "worth": {"heroes": {}, "made_from": 1},
        }
    )


def text_of(data):
    icons = "".join(f".i-{n}{{background-image:url(data:x)}}" for n in check_page.ICONS)
    return f"{icons}{page.MARK}{json.dumps(data)}</script>" + " " * 2_100_000


def judge(new, heroes=frozenset({1, 2, 3}), text=None):
    live = made(NOW - 7 * DAY, 900)
    return check_page.problems(text or text_of(new), new, live, set(heroes), NOW, True)


def test_a_whole_page_may_go_live():
    new = made(NOW - 100)
    assert page.read(text_of(new)) == new
    assert judge(new) == ([], [])


BREAK = {
    "a hero is missing": lambda d: d["heroes"].pop(),
    "no gun build": lambda d: d["heroes"][0]["types"].pop("gun"),
    "no typed builds": lambda d: d.pop("types"),
    "an empty order": lambda d: d["heroes"][1]["styles"][0].update(path=[]),
    "no long game": lambda d: d["heroes"][1]["styles"][0].pop("longer"),
    "no lane healing": lambda d: d["heroes"][1]["styles"][0].pop("healing"),
    "long game of older builds": lambda d: d["long"].update(made_from=1),
    "no Street Brawl": lambda d: d.pop("brawl"),
    "old Street Brawl": lambda d: d["brawl"].update(built_at=NOW - 3 * DAY),
    "fewer matches": lambda d: d["facts"].update(matches=500),
    "old matches": lambda d: d["facts"].update(last_match=NOW - 5 * DAY),
    "the page of last week": lambda d: d.update(built_at=NOW - 7 * DAY),
    "placebo test": lambda d: d["checks"].update(placebo_z_sd=1.6),
    "placebo test missing": lambda d: d["checks"].update(placebo_z_sd=None),
    "halves disagree": lambda d: d["checks"].update(split_half_correlation=0.1),
}


@pytest.mark.parametrize("name", BREAK)
def test_a_broken_page_is_stopped(name):
    new = made(NOW - 100)
    BREAK[name](new)
    assert judge(new)[0], name


def test_missing_pictures_and_a_tiny_page_are_stopped():
    new = made(NOW - 100)
    assert judge(new, text=text_of(new).replace(".i-face", ".x"))[0] == ["no face pictures"]
    assert judge(new, text=text_of(new).strip())[0]
    assert judge(new, heroes={1, 2, 3, 4})[0]


def test_the_api_changing_its_numbers_does_not_stop_us():
    new = made(NOW - 100)
    new["checks"]["api_wpa"]["correlation"] = 0.44
    bad, look = judge(new)
    assert not bad and len(look) == 1


def test_parts_that_were_not_filled_in():
    new = made(NOW - 100)
    assert judge(new, text=text_of(new) + "/*ALLEY*/")[0]


def test_how_much_changed():
    a, b = made(NOW), made(NOW)
    assert check_page.changes(a, b) == (0, 3, 1.0)
    b["heroes"][0]["styles"][0]["path"] = [{"item": 6}]
    assert check_page.changes(a, b) == (1, 3, pytest.approx(2 / 3))


def test_fewer_matches_are_normal_after_a_patch():
    assert not judge(made(NOW - 100, 300, patch=NOW - 2 * DAY))[0]


def test_without_worth_trying_it_still_goes_live():
    new = made(NOW - 100)
    del new["worth"]
    bad, look = judge(new)
    assert not bad and len(look) == 1


def test_when_a_new_page_is_due():
    live, patch = made(NOW - 3 * DAY), NOW - 20 * DAY
    assert not due.due(live, patch, NOW)[0]
    assert due.due(live, patch, NOW + 4 * DAY)[0]
    assert not due.due(live, NOW - 3600, NOW)[0]  # a patch of today: too early
    assert due.due(live, NOW - 25 * 3600, NOW)[0]
    # Too early also if the page is a week old: the old matches do not count any more.
    assert not due.due(made(NOW - 9 * DAY), NOW - 3600, NOW)[0]


def test_days_after_a_patch():
    """The daily runs of two weeks around a patch: which of them make a new page?"""
    patch, live, made_on = NOW + 5 * 3600, made(NOW - 3 * DAY), []
    for day in range(15):
        now = NOW + day * DAY
        known = patch if now >= patch else NOW - 20 * DAY
        if due.due(live, known, now)[0]:
            live = made(now + 3600, patch=known)
            made_on.append(round((now - patch) / DAY, 1))
    assert made_on == [1.8, 3.8, 10.8]


def test_posts_that_came_out_long_after_the_update():
    assert due.odd_date("08-22-2026 Update", 1_789_598_488)  # came out on 16 September
    assert due.odd_date("Minor Update - 11-30-2026", 1_796_052_223) is None
    assert due.odd_date("Halloween 2026 + Gameplay Update", 1_793_393_509) is None


def test_public_copy():
    text = public_copy.public('<meta name="claude:search" content="a">rest')
    assert "claude:search" not in text and text.endswith("rest") and "og:title" in text
    assert "deadlocksolved.pages.dev/share.jpg" in text and public_copy.PICTURE.exists()
    with pytest.raises(SystemExit):
        public_copy.public("nothing here")


def test_nothing_in_the_package_knows_the_automation():
    for f in (ROOT / "src" / "deadlock_solved").glob("*.py"):
        assert "automation" not in f.read_text(encoding="utf-8"), f.name


def test_publishing_needs_main_and_the_switch():
    text = (ROOT / ".github" / "workflows" / "update.yml").read_text(encoding="utf-8")
    job = text.split("\n  publish:")[1].split("runs-on")[0]
    for part in ("vars.PUBLISH == 'yes'", "refs/heads/main", "!inputs.trial", "needs: build"):
        assert part in job
    assert "CLOUDFLARE" not in text.split("\n  publish:")[0]
