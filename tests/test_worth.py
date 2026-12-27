"""Worth trying: ideas of the Simulation on the page. The page must be whole without them."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from deadlock_solved import render, worth


def _file(p, folder, **other):
    """A results file that fits the first hero's build, with everything the page uses."""
    built = json.loads((p.builds / "summary.json").read_text())["built_at"]
    hid = min(p.assets.heroes)
    hero = json.loads((p.builds / f"{hid}.json").read_text())
    style = hero["recommended"]
    path = hero["styles"][style]["path"]
    after = [[x["item"], [s["item"] for s in x["sell"]]] for x in path]
    a, b, c = (x["item"] for x in path[:3])
    step = {"price": 800, "total": 800, "time": 60.0, "sell": [], "from": []}
    idea = {"after": after, "style": style, "games": 900, "whole": 0.01, "tests": [[1.0, 0.5]] * 2}
    idea["changes"] = [
        {"item": a, "at": 800, "was": 1600, "sure": True},
        {"item": b, "at": 1600, "for": c, "into": a, "sure": False},
    ]
    idea["path"] = [{"item": a} | step, {"item": b} | step | {"sell": [a], "from": [c]}]
    idea["without"] = [{"item": c, "into": None}]
    row = {"item": a, "solved": 1, "share": [0.1] * 5, "worth": [[1.0, 0.1]]}
    near = {"gap": [0.4, 0.1], "changed": [10, 20], "solved": [30, 40]}
    data = {"made_from": built, "tested": 2, "clear": [1, 1], "average": [1.0, 0.9]}
    data |= {
        "cost": [[-0.6, 0.4]] * 2,
        "near": {"all": near, "these": near},
        "heroes": {str(hid): idea},
    }
    data |= {
        "items": [row | {"times": [[1.0, 0.2]] * 5}],
        "answers": {str(b): {"foes": [hid], "skip": True}},
    }
    file = folder / "worth.json"
    file.write_text(json.dumps(data | other))
    return file, hid


def test_the_rest_of_the_page_stays_the_same(project, tmp_path):
    p = project
    plain = render.page_data(p.assets, p.builds)
    file, hid = _file(p, tmp_path)
    page = render.page_data(p.assets, p.builds, worth=file)
    shown = page.pop("worth")
    assert page == plain
    assert set(shown["heroes"]) == {hid} and "after" not in shown["heroes"][hid]


def test_no_file_an_old_file_or_a_broken_one_cannot_hurt_the_page(project, tmp_path, caplog):
    p = project
    plain = render.page_data(p.assets, p.builds)
    assert render.page_data(p.assets, p.builds, worth=tmp_path / "none.json") == plain
    assert not caplog.text  # the tool that makes it need not be there
    file, _ = _file(p, tmp_path, made_from=1)  # ideas for builds of an earlier patch
    assert render.page_data(p.assets, p.builds, worth=file) == plain
    assert "older builds" in caplog.text
    for text in ("", "[]", '{"made_from": 3}', '{"heroes": {}}', "[" * 200_000):
        file.write_text(text)
        assert render.page_data(p.assets, p.builds, worth=file) == plain


def test_an_idea_for_another_order_is_left_out(project, tmp_path):
    p = project
    plain = render.page_data(p.assets, p.builds)
    file, hid = _file(p, tmp_path)
    data = json.loads(file.read_text())
    data["heroes"][str(hid)]["after"][0][0] += 1
    file.write_text(json.dumps(data))
    assert render.page_data(p.assets, p.builds, worth=file) == plain


def _places(x, at=()):
    """Every place in a nested file."""
    if at:
        yield at
    for k, v in x.items() if isinstance(x, dict) else enumerate(x) if isinstance(x, list) else ():
        yield from _places(v, (*at, k))


def test_a_file_with_any_one_thing_broken_is_left_out_whole(project, tmp_path):
    """Else the page would show "undefined", or nothing at all."""
    p = project
    file, _ = _file(p, tmp_path)
    text = file.read_text()
    whole = render.page_data(p.assets, p.builds, worth=file)["worth"]
    built = json.loads((p.builds / "summary.json").read_text())["built_at"]
    heroes = render.page_data(p.assets, p.builds)["heroes"]
    may_be_empty = {"time", "into"}
    broken = 0
    for at in _places(json.loads(text)):
        for bad in ("gone", None, "x", float("nan"), {}, 10**9 + 7):
            data = json.loads(text)
            spot = data
            for k in at[:-1]:
                spot = spot[k]
            is_number = isinstance(spot[at[-1]], int | float)
            if bad == "gone":
                if isinstance(spot, list):
                    continue
                del spot[at[-1]]
            elif bad == 10**9 + 7 and is_number and at[-1] not in ("item", "for", "into"):
                continue  # any number may stand there
            else:
                spot[at[-1]] = bad
            file.write_text(json.dumps(data))
            got = worth.load(file, built, heroes, p.assets.catalog.items, p.assets.heroes)
            fine = (bad is None and at[-1] in may_be_empty) or (
                at[0] == "answers" and (bad == "gone") == (len(at) == 2) and bad in ("gone", {})
            )  # no item has to depend on the enemy team
            if got and not fine:
                raise AssertionError((at, bad))
            broken += not got
    assert broken > 300 and whole["heroes"]


def test_its_script_is_in_the_page_only_with_a_file(project, tmp_path, monkeypatch):
    p = project
    p.assets.items.update({i: {} for i in p.assets.catalog.items})
    monkeypatch.setattr(render.icons, "sprite", lambda *_: None)
    file, _ = _file(p, tmp_path)
    with_, without = (
        render.render(None, p.assets, p.builds, tmp_path / n, worth=ideas).read_text(
            encoding="utf-8"
        )
        for n, ideas in (("a", file), ("b", None))
    )
    assert "function wtPage" in with_ and ".wt-items" in with_ and "/*WORTH" not in with_
    assert "function wtPage" not in without and "/*WORTH" not in without


def test_the_script_can_be_read():
    look = Path(render.__file__).with_name("worth.js")
    try:
        done = subprocess.run(
            ["node", "--check", str(look)], check=False, capture_output=True, text=True
        )
    except FileNotFoundError:
        pytest.skip("no node here")
    assert done.returncode == 0, done.stderr
