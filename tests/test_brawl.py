"""Street Brawl: made-up matches with known answers, and that nothing else changes."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from conftest import files

from deadlock_solved import brawl, brawl_games, build, cli, render
from deadlock_solved.assets import Assets
from deadlock_solved.economy import Catalog
from deadlock_solved.http import ApiError

SLOT = ("weapon", "vitality", "spirit")
# Six items per tier: item 10 * tier + n.
TIER = {10 * t + n: t for t in range(1, 6) for n in range(6)}
HEROES = (1, 2, 3, 4)
SPELLS = {h: tuple(1000 * h + n for n in range(4)) for h in HEROES}
SETS = ((1, 2, 3), (2, 3, 3), (2, 3, 4), (3, 3, 4), (4, 4, 4))
GOOD, BAD, MINE, SHOWY = 30, 31, 32, 33  # MINE is good on hero 1 only
WORTH = {GOOD: 0.06, BAD: -0.06}
LONG, SHORT = 100, 40  # seconds of a round, and of a draft
EVENT = 999
EVENTS, KNOWN = frozenset({EVENT}), frozenset({EVENT, *TIER})


def _assets() -> Assets:
    items = {
        i: {"name": f"Item {i}", "item_tier": t, "item_slot_type": SLOT[i % 3], "id": i}
        for i, t in TIER.items()
    }
    spells = {a: {"name": f"Spell {a}"} for s in SPELLS.values() for a in s}
    heroes = {h: {"id": h, "name": f"Hero {h}"} for h in HEROES}
    return Assets(Catalog([]), frozenset({EVENT}), items, spells, heroes, dict(SPELLS))


def _player(match, seat, hero, account, rounds, items, spells):
    items = sorted(items, key=lambda x: x[1])
    item, t, sold, merged, info = zip(*(items + spells), strict=True)
    return {
        "match_id": match,
        "start_time": 10_000 + match,
        "team0_won": rounds.count(0) == 3,
        "round_won": rounds,
        "round_s": [LONG] * len(rounds),
        "account_id": account,
        "hero_id": hero,
        "team": seat // 4,
        "abandoned": False,
        "kills": 5,
        "deaths": 5,
        "assists": 5,
        "item_id": item,
        "item_t": t,
        "item_sold": sold,
        "item_merged": merged,
        "item_imbue": [0] * len(item),
        "item_info": info,
    }


def _draft(k: int) -> int:
    return k * (LONG + SHORT)


def _world(n: int, seed=0, skill=0.0, team=0.0, away=0.0, rare=None) -> list[dict]:
    """n matches. Everyone takes one of three random items per set. Better players, if there are
    any, always take SHOWY, which does nothing. team: how unequal the two teams are.
    away: how often a player misses a draft, which costs the team 0.2 in that round.
    rare: by hero, the items it is offered less often, and how often next to the others."""
    rng = np.random.default_rng(seed)
    able = np.where(np.arange(400) % 2 == 0, skill, -skill)
    out = []
    for m in range(n):
        who = rng.choice(400, 8, replace=False)
        hero = rng.choice(HEROES, 8)
        rows = [([], []) for _ in range(8)]
        edge = np.zeros(8)
        edge[0] = team * rng.choice((-1, 1))
        rounds: list[int] = []
        while rounds.count(0) < 3 and rounds.count(1) < 3:
            k = len(rounds)
            gone = np.where(rng.random(8) < away, -0.2, 0) if away else np.zeros(8)
            for s in range(8):
                for j, tier in enumerate(() if gone[s] else SETS[k]):
                    odds = None
                    if rare:
                        odds = [rare.get(int(hero[s]), {}).get(10 * tier + x, 1) for x in range(6)]
                        odds = np.array(odds) / sum(odds)
                    options = 10 * tier + rng.choice(6, 3, replace=False, p=odds)
                    i = int(options[0])
                    if SHOWY in options and able[who[s]] > 0:
                        i = SHOWY
                    fine = rng.random() < 0.2
                    rows[s][0].append((i, _draft(k) + j, 0, False, (3 if fine else 1) << 16))
                    edge[s] += WORTH.get(i, 0) + (0.08 if i == MINE and hero[s] == 1 else 0)
                    edge[s] += 0.03 * fine
                bits = (3, 7, 15)[min(k, 2)]
                spell = SPELLS[int(hero[s])][k % 4 if k < 3 else 3]
                rows[s][1].append((spell, _draft(k) + 5, 0, False, bits << 16))
            side = edge + able[who] + gone
            chance = 0.5 + side[:4].sum() - side[4:].sum()
            rounds.append(int(rng.random() > chance))
        for s in range(8):
            out.append(_player(m, s, int(hero[s]), int(who[s]), rounds, *rows[s]))
    return out


def _save(rows: list[dict], path: Path) -> Path:
    pq.write_table(pa.Table.from_pylist(rows, schema=brawl_games.SCHEMA), path)
    return path


def _load(rows, tmp_path):
    spells = {a for s in SPELLS.values() for a in s}
    return brawl_games.load([_save(rows, tmp_path / "0.parquet")], TIER, spells)


RULES = {
    "item_draft_rounds_per_game_round": [
        {"item_draft_rounds": [{"normal_mod_tier": t, "rare_mod_tier": t + 1} for t in s]}
        for s in SETS
    ]
}
RUN = {"since": 10_000, "until": 20_000, "event_hours": 0.0}


def _run(tmp_path, rows, strong=(), assets=None) -> tuple[dict, dict]:
    out = tmp_path / "lists"
    strong = np.array(strong, dtype=np.uint32)
    s = brawl.run(_load(rows, tmp_path), assets or _assets(), strong, RULES, RUN, out)
    return s, {int(f.stem): json.loads(f.read_text()) for f in out.glob("[0-9]*.json")}


@pytest.fixture(scope="module")
def played(tmp_path_factory):
    folder = tmp_path_factory.mktemp("brawl")
    return folder, *_run(folder, _world(6000), strong=range(40))


def _items(page: dict) -> dict[int, dict]:
    return {r["item"]: r for t in page["tiers"] for r in t["items"]}


def test_it_finds_what_really_helps(played):
    _, summary, heroes = played
    everyone = _items(summary)
    assert summary["tiers"][2]["items"][0]["item"] in (GOOD, MINE)
    assert everyone[GOOD]["verdict"] == "clearly better"
    assert everyone[BAD]["verdict"] == "clearly worse"
    # 12 points lie between the two.
    assert everyone[GOOD]["worth"] - everyone[BAD]["worth"] == pytest.approx(12, abs=2)
    for h in HEROES:
        rows = heroes[h]["tiers"][2]["items"]
        assert [r["worth"] for r in rows] == sorted((r["worth"] for r in rows), reverse=True)
        assert _items(heroes[h])[GOOD]["worth"] > 0 > _items(heroes[h])[BAD]["worth"]


def test_an_item_can_be_good_on_one_hero_only(played):
    *_, heroes = played
    mine = {h: _items(heroes[h])[MINE] for h in HEROES}
    assert mine[1]["worth"] - mine[1]["all"] > 2
    assert all(mine[1]["worth"] > mine[h]["worth"] + 3 for h in (2, 3, 4))


def test_types_are_compared_with_their_own_errors(played):
    lean = played[1]["lean"]
    gun, vitality, spirit = (lean["types"][s]["worth"] for s in SLOT)
    assert lean["vitality_over_gun"]["worth"] == pytest.approx(vitality - gun)
    assert lean["vitality_over_spirit"]["worth"] == pytest.approx(vitality - spirit)
    assert lean["vitality_over_gun"]["sd"] > 0


def test_enhanced_items_and_the_tiers(played):
    _, summary, _ = played
    assert summary["tiers"][2]["enhanced"]["worth"] == pytest.approx(3, abs=1)
    assert summary["tiers"][0]["up"] is None  # nothing is below the first tier
    assert abs(summary["tiers"][3]["up"]["worth"]) < 1.5  # no tier is better in this world


def test_true_values_lie_in_the_ranges(played):
    """All items but four do nothing. Next to the usual pick of tier 3 the four shift the zero."""
    *_, heroes = played
    rows = [r for h in HEROES for t in (0, 1, 3) for r in heroes[h]["tiers"][t]["items"]]
    inside = [abs(r["worth"]) < 1.96 * r["sd"] for r in rows]
    assert np.mean(inside) > 0.9
    assert sum(r["verdict"].startswith("clearly") for r in rows) < 0.1 * len(rows)


def test_the_checks_know_a_good_list(played):
    _, summary, _ = played
    c = summary["checks"]
    assert c["ours"]["gain"] == pytest.approx(c["ours"]["said"], abs=4 * c["ours"]["sd"])
    assert c["ours"]["gain"] > 4 * c["ours"]["sd"]
    assert c["same_player"]["slope"] == pytest.approx(1, abs=4 * c["same_player"]["sd"] + 0.1)
    assert abs(c["round_before"]["slope"]) < 4 * c["round_before"]["sd"]
    assert c["labels"]["clearly better"]["worth"] > 0 > c["labels"]["clearly worse"]["worth"]
    assert c["halves"][2] > 0.9 and c["halves"][4] is None


def test_what_better_players_take_is_not_called_good(tmp_path):
    matches = _world(4000, seed=1, skill=0.05)
    summary, _ = _run(tmp_path, matches)
    rows = _items(summary)
    assert rows[SHOWY]["liked"] > 1.2
    # A plain comparison would credit it with most of the 10 points between the two groups.
    t = brawl.table(_load(matches, tmp_path), _assets(), np.array([]))
    pick = (t.g.item == SHOWY) & ~t.g.gift
    p = t.g.player[pick]
    raw = (t.g.winner[p // 8, t.g.round[pick]] == t.g.team[p]).mean() - 0.5
    assert abs(rows[SHOWY]["worth"]) < 1 < 100 * raw


def test_popularity_and_known_players(played):
    _, summary, heroes = played
    rows = _items(heroes[1])
    assert all(0.7 < r["liked"] < 1.3 for r in rows.values() if r["item"] < 50)
    assert summary["strong_games"] == sum(h["strong_games"] for h in heroes.values())
    assert "strong" in rows[GOOD]


def test_an_item_that_is_seldom_offered_is_not_called_unpopular(tmp_path):
    # Everybody takes the first of what they are offered, so nobody likes any item more.
    seldom, mine, never = 34, 35, 45
    rare = {h: {seldom: 0.4, never: 0.0} for h in HEROES}
    rare[1][mine] = 0.4  # on one hero only
    data = _assets()
    for i, raw in data.items.items():
        raw["class_name"] = f"upgrade_{i}"
    for h, raw in data.heroes.items():
        raw["item_draft_bucketing"] = {
            f"upgrade_{i}": {"bucket": None, "weight": x} for i, x in rare[h].items()
        } | {"upgrade_unknown": {"bucket": None, "weight": 0.4}}
    rows = _world(2500, seed=4, rare=rare)
    summary, heroes = _run(tmp_path, rows, strong=range(400), assets=data)
    for page in (summary, *heroes.values()):
        items = _items(page)
        assert never not in items
        assert items[seldom]["picks"] < 0.55 * items[GOOD]["picks"]
        assert all(0.8 < items[i]["liked"] < 1.2 for i in (seldom, mine, GOOD))
        assert items[seldom]["strong"] == pytest.approx(items[seldom]["liked"])
    assert _items(heroes[1])[mine]["picks"] < 0.55 * _items(heroes[1])[GOOD]["picks"]


def test_ability_points_follow_the_players(played):
    _, _, heroes = played
    way = heroes[1]["points"]["best"]
    assert way["levels"] == [[1, 0, 0, 0], [1, 2, 0, 0], [1, 2, 3, 0], [1, 2, 3, 3]]
    assert way["share"] == 1


def test_a_few_matches_are_enough_to_run(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="too few"):  # the old lists stay
        _run(tmp_path, _world(12))
    assert not (tmp_path / "lists").exists()
    monkeypatch.setattr(brawl, "MIN_GAMES", 10)
    summary, heroes = _run(tmp_path, _world(12))
    assert set(heroes) == set(HEROES)
    rows = [r for h in heroes.values() for t in h["tiers"] for r in t["items"]]
    assert np.isfinite([[r["worth"], r["sd"], r["enhanced"]] for r in rows]).all()
    assert not any(r["verdict"].startswith("clearly") for r in rows)  # and it does not pretend
    assert all(h["points"] is None for h in heroes.values())
    json.dumps(render._rounded(summary), allow_nan=False)


def test_a_hero_with_few_games_gets_no_list_and_harms_nobody(tmp_path, monkeypatch):
    rows = _world(300)
    old = [r for r in rows if r["hero_id"] == 4][5:]
    for r in old:
        r["hero_id"] = 3
    summary, heroes = _run(tmp_path, rows)
    assert set(heroes) == {1, 2, 3}
    # Even without that floor: hardly any item of this hero is known, and it shows.
    monkeypatch.setattr(brawl, "MIN_GAMES", 1)
    summary, heroes = _run(tmp_path, rows)
    assert set(heroes) == {1, 2, 3, 4} and summary["checks"]["halves"][2] is not None
    assert heroes[4]["tiers"][4]["up"] is None or heroes[4]["tiers"][4]["items"]
    json.dumps(render._rounded(summary), allow_nan=False)


def test_few_matches_do_not_make_enhanced_look_useless(tmp_path):
    summary, _ = _run(tmp_path, _world(300, seed=2))
    for t in summary["tiers"][:4]:
        assert t["enhanced"]["worth"] == pytest.approx(3, abs=1.5)
    assert summary["run"]["since"] == 10_000 and summary["run"]["until"] == 10_299


def test_missed_picks_are_not_blamed_on_the_items(tmp_path):
    """Who is away picks nothing and does not help the team. That is not about the items."""
    t = brawl.table(
        _load(_world(4000, seed=5, away=0.05, team=0.1), tmp_path), _assets(), np.array([])
    )
    played = np.arange(5) < np.repeat(t.g.rounds, 8)[:, None]
    assert set(np.unique(t.absent[played])) == {0, 3}
    c = brawl.all_columns(t)
    fits, _ = brawl.fit_all(t, c)
    assert 3 * fits[0].b[c["absent"]][0] == pytest.approx(-0.2, abs=0.06)


def test_better_teams_with_the_same_score_do_not_shrink_the_numbers(tmp_path):
    """After a round each, the team that had the better items is probably the weaker one."""
    even, _ = _run(tmp_path, _world(9000, seed=3))
    uneven, _ = _run(tmp_path, _world(9000, seed=3, team=0.2))
    for s in (even, uneven):
        x = _items(s)
        assert x[GOOD]["worth"] - x[BAD]["worth"] == pytest.approx(12, abs=1.6)


def test_a_hero_nobody_can_pick_gets_no_list(tmp_path):
    assets = _assets()
    del assets.heroes[4], assets.signature[4]
    games = _load(_world(200), tmp_path)
    brawl.run(games, assets, np.array([]), RULES, RUN, tmp_path / "lists")
    assert {f.stem for f in (tmp_path / "lists").glob("[0-9]*")} == {"1", "2", "3"}


# ---- reading matches --------------------------------------------------------------------------


def test_picks_are_put_in_the_right_draft(tmp_path):
    g = _load(_world(40), tmp_path)
    assert len(g) == 40
    n = np.bincount(g.player * 5 + g.round, minlength=40 * 8 * 5).reshape(-1, 5)
    assert (n == 3 * (np.arange(5) < np.repeat(g.rounds, 8)[:, None])).all()
    tiers = np.array([TIER[i] for i in g.item])
    for k in range(5):
        assert set(tiers[g.round == k]) <= set(SETS[k])
    assert (g.until == 5).all() and not g.gift.any()
    assert set(np.unique(g.s_level)) == {1, 2, 3}


def test_an_upgrade_uses_up_its_part_and_gives_one_back(tmp_path):
    """The free item for a used-up part is owned but was not chosen."""
    rows = _world(2)
    p = rows[0]
    late = _draft(1)
    new = [(30, late, 0, False), (20, late, 0, False)]  # the upgrade, and what comes back
    p["item_id"] = (*p["item_id"], *(x[0] for x in new))
    p["item_t"] = (*p["item_t"], *(x[1] for x in new))
    p["item_info"] = (*p["item_info"], 1 << 16, 1 << 16)
    p["item_imbue"] = [*p["item_imbue"], 0, 0]
    old = next(n for n, i in enumerate(p["item_id"]) if TIER.get(i) == 2)  # its part
    p["item_sold"] = [late if n == old else 0 for n in range(len(p["item_id"]))]
    p["item_merged"] = [n == old for n in range(len(p["item_id"]))]
    g = _load(rows, tmp_path)
    mine = g.player == 0
    assert g.gift[mine].sum() == 1
    assert TIER[int(g.item[mine & g.gift][0])] == 2
    assert g.until[mine].min() == 1  # the part is gone from the second round on


def _raw(match=1, mode="StreetBrawl", outcome="TeamWin", rounds=("Team0",) * 3, item=10) -> dict:
    rows = [{
        "item_id": item, "game_time_s": _draft(k) + 5, "sold_time_s": 0, "flags": 0,
        "imbued_ability_id": 0, "upgrade_info": 1 << 16,
    } for k in range(len(rounds))]  # fmt: skip
    player = {
        "account_id": 7, "hero_id": 1, "team": "Team1", "abandon_match_time_s": 0, "items": rows,
        "kills": 1, "deaths": 2, "assists": 3,
    }  # fmt: skip
    return {
        "match_id": match, "game_mode": mode, "match_outcome": outcome, "winning_team": "Team0",
        "street_brawl_rounds_winning_team": list(rounds), "start_time": "2026-12-20 10:00:00",
        "street_brawl_rounds_round_duration_s": [100] * len(rounds), "players": [player] * 8,
    }  # fmt: skip


def test_only_whole_clean_matches_count():
    def kept(**k):
        return len(list(brawl_games._rows([_raw(**k)], EVENTS, KNOWN)))

    assert kept() == 8
    assert kept(item=EVENT) == 0
    assert kept(rounds=("Team0", "Team1")) == 0
    assert kept(outcome="Error") == 0
    with pytest.raises(ValueError, match="not in the item list"):  # it may be a new event item
        kept(item=EVENT + 1)
    with pytest.raises(RuntimeError, match="is Normal"):
        kept(mode="Normal")


class _Api:
    """Answers like the API: the news, and one match a minute after the last change."""

    def __init__(self, now, event_until=0):
        self.now, self.event_until, self.asked = now, event_until, []

    def get_json(self, url, **_):
        post = "<p>- Street Brawl: Haze damage reduced from 10 to 9</p>"
        rows = (("Brawl changes", post, self.now - 6 * 3600), ("A party", "come", self.now - 21000))
        return [
            {"title": t, "content": c, "link": "", "pub_date": brawl_games.datetime.fromtimestamp(
                s, brawl_games.UTC).isoformat()} for t, c, s in rows
        ]  # fmt: skip

    def fetch_json(self, url, params, **_):
        assert params["game_mode"] == "street_brawl"
        a, b = params["min_unix_timestamp"], params["max_unix_timestamp"]
        self.asked.append((a, b))
        if not self.event_until and a == self.now - 5 * 3600 and b - a > 60:
            raise ApiError(404, "", "No matches found")
        return [_raw(match=a, item=EVENT if a < self.event_until else 10)]


def test_fetch_resumes_and_leaves_out_the_event(tmp_path, monkeypatch):
    now = 1_800_000_000
    monkeypatch.setattr(brawl_games.time, "time", lambda: now)
    api = _Api(now, event_until=now - 5 * 3600)
    run = brawl_games.fetch(api, EVENTS, KNOWN, tmp_path)
    assert run["patch"]["title"] == "Brawl changes"
    assert run["since"] == now - 6 * 3600 and run["until"] == now - 3 * 3600
    assert run["event_hours"] == 1.0
    whole = [w for w in api.asked if w[1] - w[0] == brawl_games.WINDOW - 1]
    assert min(w[0] for w in whole) == now - 5 * 3600  # event windows cost one minute each
    assert len(brawl_games.files(run, tmp_path)) == 4
    before = len(api.asked)
    brawl_games.fetch(api, EVENTS, KNOWN, tmp_path)
    assert len(api.asked) == before


def test_it_stops_when_there_is_enough(tmp_path, monkeypatch):
    now = 1_800_000_000
    monkeypatch.setattr(brawl_games.time, "time", lambda: now)
    monkeypatch.setattr(brawl_games, "ENOUGH", 2)
    monkeypatch.setattr(brawl_games, "BATCH", 1)
    run = brawl_games.fetch(_Api(now), EVENTS, KNOWN, tmp_path)
    assert run["since"] == now - 4 * 3600 and run["until"] == now - 3 * 3600
    assert len(brawl_games.files(run, tmp_path)) == 2


def test_an_event_nobody_announced_does_not_use_up_the_days(tmp_path, monkeypatch):
    now = 1_800_000_000
    monkeypatch.setattr(brawl_games.time, "time", lambda: now)
    monkeypatch.setattr(brawl_games, "ENOUGH", 2)
    monkeypatch.setattr(brawl_games, "BATCH", 1)
    api = _Api(now)
    monkeypatch.setattr(api, "fetch_json", lambda url, params, **_: [
        _raw(item=EVENT if params["min_unix_timestamp"] >= now - 5 * 3600 else 10)])  # fmt: skip
    run = brawl_games.fetch(api, EVENTS, KNOWN, tmp_path)
    assert run["since"] == now - 6 * 3600  # through four empty windows to two with matches


def test_the_start_can_be_set_by_hand(tmp_path, monkeypatch):
    now = 1_800_000_000
    monkeypatch.setattr(brawl_games.time, "time", lambda: now)
    monkeypatch.setenv("DEADLOCK_SOLVED_BRAWL_START", str(now - 5 * 3600))
    run = brawl_games.fetch(_Api(now), EVENTS, KNOWN, tmp_path)
    assert run["since"] == now - 5 * 3600 and run["patch"]["title"] == "set by hand"


def test_a_match_with_a_lost_draft_is_left_out(tmp_path):
    rows = _world(30)
    for r in rows[8 * 4 : 8 * 5]:  # nobody picks anything before round 3 of the fifth match
        keep = [x < _draft(2) or x >= _draft(3) for x in r["item_t"]]
        for c in ("item_id", "item_t", "item_sold", "item_merged", "item_imbue", "item_info"):
            r[c] = [x for x, k in zip(r[c], keep, strict=True) if k]
    g = _load(rows, tmp_path)
    assert len(g) == 29 and 10_004 not in g.start


def test_hours_without_matches_do_no_harm(tmp_path, monkeypatch):
    now = 1_800_000_000
    monkeypatch.setattr(brawl_games.time, "time", lambda: now)
    monkeypatch.setattr(brawl_games, "WORKERS", 1)
    run = brawl_games.fetch(_Api(now), EVENTS, KNOWN, tmp_path)
    found = brawl_games.files(run, tmp_path)
    assert len(found) == 6
    assert len(brawl_games.load(found, TIER, set())) == 5


# ---- next to the builds -----------------------------------------------------------------------


def test_the_other_stages_do_not_know_about_it():
    folder = Path(build.__file__).parent
    for file in folder.glob("*.py"):
        if file.name not in {"brawl.py", "brawl_games.py", "cli.py", "render.py"}:
            text = file.read_text()
            assert "import brawl" not in text and "brawl_games" not in text


def test_the_builds_on_the_page_stay_the_same(project, played):
    p, (folder, *_) = project, played
    brawl_assets = _assets()
    p.assets.items.update(brawl_assets.items)
    before = files(p.builds)
    plain = render.page_data(p.assets, p.builds)
    page = render.page_data(p.assets, p.builds, brawl=folder / "lists")
    shown = page.pop("brawl")
    assert page == plain and files(p.builds) == before
    assert set(shown["heroes"]) == {1, 2}  # the heroes this page knows
    played_with = {i for i, t in TIER.items() if t < 5}
    assert set(shown["items"]) == played_with - set(p.assets.catalog.items)
    row = shown["heroes"][1]["tiers"][2]["items"][0]
    assert len(row) == 9 and row[0] in TIER


def test_broken_lists_cannot_hurt_the_page(project, tmp_path, caplog):
    p, bad = project, tmp_path / "bad"
    plain = render.page_data(p.assets, p.builds)
    assert render.page_data(p.assets, p.builds, brawl=bad) == plain  # there are none
    bad.mkdir()
    for text in ("", "[]", '{"tiers": 3}'):
        (bad / "summary.json").write_text(text)
        assert render.page_data(p.assets, p.builds, brawl=bad) == plain
        assert "without Street Brawl" in caplog.text
        caplog.clear()


def test_the_command_writes_only_its_own_folder(tmp_path, monkeypatch):
    calls = []
    asked = []

    def load(client):
        client.get_json("the lists", max_age=86400)
        return _assets()

    # No get_json: that would replace the saved lists, which the builds on the page belong to.
    client = SimpleNamespace(fetch_json=asked.append)
    monkeypatch.setattr("deadlock_solved.assets.load", load)
    monkeypatch.setattr(brawl_games, "fetch", lambda *a: RUN)
    monkeypatch.setattr(brawl_games, "files", lambda run: [])
    monkeypatch.setattr(brawl_games, "rules", lambda _: RULES)
    monkeypatch.setattr(brawl, "strong_players", lambda _: np.array([]))
    monkeypatch.setattr(brawl, "run", lambda *a: calls.append(a))
    with pytest.raises(RuntimeError, match="no Street Brawl matches yet"):
        cli.brawl_all(client)
    assert asked == ["the lists"]  # never with an item list of yesterday
    path = _save(_world(2), tmp_path / "0.parquet")
    monkeypatch.setattr(brawl_games, "files", lambda run: [path])
    cli.brawl_all(client)
    assert len(calls[0][0]) == 2 and calls[0][-1] == cli.BRAWL


def test_the_page_script_is_whole(project, played, tmp_path, monkeypatch):
    """Both page parts are put in, and only if there are lists."""
    p, (folder, *_) = project, played
    p.assets.items.update({i: {} for i in p.assets.catalog.items} | _assets().items)
    monkeypatch.setattr(render.icons, "sprite", lambda *_: None)
    with_, without = (
        render.render(None, p.assets, p.builds, tmp_path / n, brawl=b).read_text(encoding="utf-8")
        for n, b in (("a", folder / "lists"), ("b", None))
    )
    assert "function sbHero" in with_ and ".sb-list" in with_ and "/*BRAWL" not in with_
    assert "function sbHero" not in without and "/*BRAWL" not in without


def test_the_script_can_be_read():
    look = Path(brawl.__file__).with_name("brawl.js")
    try:
        done = subprocess.run(
            ["node", "--check", str(look)], check=False, capture_output=True, text=True
        )
    except FileNotFoundError:
        pytest.skip("no node here")
    assert done.returncode == 0, done.stderr
