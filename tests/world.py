"""A small made-up Deadlock with known answers, in the format hero.py reads."""

import numpy as np

from deadlock_solved.economy import Catalog, Item
from deadlock_solved.hero import HeroGames, ItemIndex
from deadlock_solved.model import GRID, NEVER

CAT = Catalog(
    [
        Item(1, "Rapid Rounds", 800, 1, "weapon"),
        Item(2, "Headshot Booster", 800, 1, "weapon"),
        Item(3, "Swift Striker", 1600, 2, "weapon", components=(1,)),
        Item(4, "Burst Fire", 3200, 3, "weapon"),
        Item(5, "Tesla Bullets", 3200, 3, "weapon"),
        Item(6, "Lucky Shot", 6400, 4, "weapon"),
        Item(11, "Extra Spirit", 800, 1, "spirit"),
        Item(12, "Extra Charge", 800, 1, "spirit"),
        Item(13, "Improved Spirit", 1600, 2, "spirit", components=(11,)),
        Item(14, "Mystic Reverb", 3200, 3, "spirit"),
        Item(15, "Torment Pulse", 3200, 3, "spirit"),
        Item(16, "Boundless Spirit", 6400, 4, "spirit", components=(13,)),
        Item(21, "Good Twin", 1600, 2, "vitality"),
        Item(22, "Plain Twin", 1600, 2, "vitality"),
        Item(23, "Winner's Toy", 1600, 2, "vitality"),
    ]
)
INDEX = ItemIndex(CAT)
GUN = [1, 2, 3, 4, 5, 6]
SPIRIT = [11, 12, 13, 14, 15, 16]


def games(tmp_path, orders, *, accounts, logit=None, bonus=None, seed=0, sell=None) -> HeroGames:
    """One game per entry of `orders` (item ids in buying order).

    logit: win log-odds before each purchase, one row per game (default even).
    bonus: true win-chance bonus per game, on top of the log-odds.
    sell: {item: seconds after buying} for items that owners sell again.
    """
    rng = np.random.default_rng(seed)
    n = len(orders)
    logit = np.zeros(n) if logit is None else logit
    chance = 1 / (1 + np.exp(-logit)) + (0 if bonus is None else bonus)
    b = {k: [] for k in ("player", "item", "t", "gone", "merged")}
    for p, order in enumerate(orders):
        t, bought = 20, {}
        for i in order:
            row = len(b["t"])
            for c in CAT.ancestors(i) & set(bought):
                part = bought.pop(c)  # so that it is used up only once
                b["gone"][part], b["merged"][part] = t, True
            bought[i] = row
            gone = t + sell[i] if sell and i in sell else NEVER
            for k, v in zip(b, (p, INDEX.pos[i], t, gone, False), strict=True):
                b[k].append(v)
            t += int(CAT[i].cost / 10 + rng.integers(0, 40))
    player = np.array(b["player"])
    levels = np.tile([1, 2, 3, 4, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4], (n, 1))
    data = {
        "won": rng.random(n) < chance,
        "account": np.asarray(accounts, np.int64),
        "start": np.arange(n),
        "duration": np.full(n, 2000),
        "badge": np.full(n, 90),
        "train": np.arange(n) < 0.8 * n,
        "pre": logit.astype(np.float32),
        "skill": np.zeros(n, np.float32),
        "nw": np.where(GRID < 2200, GRID * 10.0, 0)[None].repeat(n, 0).astype(np.float32),
        "enemies": rng.random((n, 5)) < 0.5,
        "b_player": player.astype(np.int32),
        "b_item": np.array(b["item"], np.int16),
        "b_t": np.array(b["t"], np.int16),
        "b_gone": np.array(b["gone"], np.int16),
        "b_merged": np.array(b["merged"]),
        "b_imbue": np.zeros(len(player), np.uint32),
        "b_logit": logit[player].astype(np.float32),
        "b_share": np.zeros(len(player), np.float32),
        "b_items": np.zeros(len(player), np.float32),
        "b_lead": np.zeros(len(player), np.float32),
        "b_walkers": np.zeros(len(player), np.int8),
        "a_player": np.arange(n, dtype=np.int32).repeat(16),
        "a_id": levels.ravel().astype(np.uint32),
        "a_t": np.tile(np.arange(16) * 100, n).astype(np.int16),
    }
    np.savez(tmp_path / "hero.npz", **data)
    return HeroGames(tmp_path / "hero.npz", INDEX)
