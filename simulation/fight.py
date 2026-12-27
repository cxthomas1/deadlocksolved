"""Team fights from numbers: 6 v 6, no map.

Every hero shoots, casts, heals and dies in half-second steps. What a hero can do comes from the
game's own numbers (health, gun, level-ups) and from `effects/`, where every item and ability is
written as shares, amounts and cooldowns. How well people use it all is measured in real matches
(`Habits`). What is left to guess is in `Rules`, so that a result can be tried with other guesses.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# fmt: off
SELF = [
    "hp", "hp_pct", "regen", "wd", "fr", "clip", "clip_flat", "reload", "sp", "sp_pct",
    "br", "sr", "mr", "cdr", "icdr", "dur", "charges", "again", "bls", "sls", "melee", "crit", "hs_flat",
    "amp", "sp_amp", "gun_amp", "evade", "heal_amp", "status", "move", "acc",
]
# fmt: on
FOE = ["br_cut", "sr_cut", "heal_cut", "fr_cut", "out_cut", "slow", "taken"]
S = {k: i for i, k in enumerate(SELF)}
F = {k: i for i, k in enumerate(FOE)}
# These do not add up: two times 20% off is 36%, not 40%. Lifesteal and damage bonuses neither.
STACK = [S[k] for k in ("br", "sr", "mr", "cdr", "icdr", "evade", "status", "bls", "sls", "amp")]
FOE_STACK = [F[k] for k in ("br_cut", "sr_cut", "heal_cut", "fr_cut", "out_cut", "taken")]
# What an act does to whom. Damage comes from the gun or from casting, on the target or around it.
GUN, CAST = 0, 1
BULLET, SPIRIT, PURE = 0, 1, 2
HEAL, HEAL_ALLY, SHIELD, SHIELD_ALLY = 12, 13, 14, 15
STUN, SILENCE, DISARM = 16, 18, 20
CHANNELS = 22
CONTROL = {"stun": STUN, "root": STUN, "silence": SILENCE, "disarm": DISARM}
START = 600  # souls everybody begins with; they do not count for the level
PER_SHOT = (88, 64)  # Baba and Drifter: the listed bullet damage is that of the whole shot
SLOTS = 64  # random numbers kept per player for hits and timing


@dataclass(frozen=True)
class Rules:
    seconds: float = 20.0
    step: float = 0.5
    range: float = 0.85  # bullet damage left after the distance
    apart: float = 120.0  # seconds between two big fights: longer cooldowns are not always ready
    pace: float = 2.0  # damage in a big fight, next to an average one
    casting: float = 1.0  # how well abilities are used, 1 = as written in effects/
    focus: float = 1.0  # how much a team shoots the same target
    ability_gap: float = 2.0  # seconds between ability hits, for effects that need one
    late: float = 0.46  # share of players who join a fight late
    late_by: float = 5.0  # seconds they come late, on average
    shield: float = 8.0  # seconds a barrier lasts
    move: float = 0.02  # damage avoided per m/s of speed
    press: float = 0.15  # how often an active item does what it could, next to always
    abilities: bool = True  # False: everybody plays without abilities (for tests)


@dataclass
class Habits:
    """How players really use what they have. Measured in real matches by `calibrate.py`."""

    accuracy: np.ndarray  # per hero: bullets that hit enemy heroes
    headshots: np.ndarray  # per hero: of those, on the head
    shooting: np.ndarray  # per hero: share of a fight spent shooting
    melee: np.ndarray  # per hero: heavy melee hits per fight
    use: np.ndarray  # (heroes, acts): how much of an act's written amount really arrives

    @classmethod
    def guess(cls, heroes: int, acts: int) -> Habits:
        """Before anything is measured."""
        one = np.ones(heroes)
        return cls(0.27 * one, 0.16 * one, 0.5 * one, one, np.ones((heroes, acts)))


def log_off(percent):
    """Turns "x% less" into something that can be added up."""
    return -np.log1p(-np.clip(np.asarray(percent, float) / 100, -3, 0.95))


def _weaker(record: dict, f: float) -> dict:
    """An item that is only used part of the time. Damage and healing are measured, so they stay."""
    if f == 1:
        return record
    measured = ("bullet", "spirit", "pure", "heal")
    stats = [{**s, "up": s["up"] * (f if s["up"] < 1 else 1)} for s in record.get("stats", [])]
    acts = [
        a if a["kind"] in measured else {**a, "up": a.get("up", 1) * f}
        for a in record.get("acts", [])
    ]
    return {**record, "stats": stats, "acts": acts}


def _charged(hero: dict) -> list[float]:
    """How far an extra charge goes to each of the four abilities: only to those with charges."""
    has = [float(bool(a.get("charges"))) for a in hero["abilities"]]
    return [x / max(sum(has), 1) for x in has]


class Effects:
    """All items and all ability levels as rows of numbers ("sources")."""

    def __init__(self, items: dict, abilities: dict, item_ids, heroes: list[dict], press=None):
        """press: per item, how often its effects are really there (below 1 for active items)."""
        self.item_ids = [int(i) for i in item_ids]
        self.n_items = len(self.item_ids)
        self.hero_ids = [h["id"] for h in heroes]
        press = np.ones(len(self.item_ids)) if press is None else press
        records = [_weaker(items[str(i)], f) for i, f in zip(self.item_ids, press, strict=True)]
        for h in heroes:
            for a in h["abilities"]:
                records += abilities[str(h["id"])]["abilities"][str(a["id"])]["levels"]
        n = len(records)
        self.own = np.zeros((3, n, len(SELF)))  # flat, per spirit power, per boon
        self.ally = np.zeros((n, len(SELF)))  # what each teammate gets
        self.foe_own = np.zeros((n, len(FOE)))  # on the enemy its owner attacks
        self.foe_team = np.zeros((n, len(FOE)))  # on an average enemy
        self.foe_sp = np.zeros((2, n, len(FOE)))  # both, per spirit power of the owner
        self.acts = []
        for r, rec in enumerate(records):
            for s in rec.get("stats", []):
                self._stat(r, s)
            hero = heroes[(r - self.n_items) // 16] if r >= self.n_items else None
            share = _charged(hero)[(r - self.n_items) // 4 % 4] if hero else 0
            for k, a in enumerate(rec.get("acts", [])):
                key = r if r < self.n_items else self.n_items + (r - self.n_items) // 4
                self.acts.append(
                    {
                        **a,
                        "i": len(self.acts),
                        "src": r,
                        "key": key * 5 + k * 3,
                        "item": r < self.n_items,
                        "charged": share,
                    }
                )

    def _stat(self, r, s):
        who, up = s.get("who", "self"), s["up"]
        if who in ("self", "allies"):
            j = S[s["stat"]]
            v = log_off(s["v"] * up) if j in STACK else s["v"] * up
            self.own[0, r, j] += v
            self.own[1, r, j] += s.get("sp", 0) * up / (100 if j in STACK else 1)
            self.own[2, r, j] += s.get("boon", 0) * up / (100 if j in STACK else 1)
            if who == "allies":
                self.ally[r, j] += v * np.clip(s["n"] - 1, 0, 5) / 5
        else:
            j = F[s["stat"]]
            v = float(log_off(s["v"] * up)) if j in FOE_STACK else s["v"] * up
            sp = s.get("sp", 0) * up / (100 if j in FOE_STACK else 1)
            share = min(s.get("n", 1), 6) / 6  # of the enemy team that is hit
            self.foe_own[r, j] += v
            self.foe_team[r, j] += v * share
            self.foe_sp[0, r, j] += sp
            self.foe_sp[1, r, j] += sp * share

    def ability(self, hero_index, slot, level):
        """Source row of an ability at a level (0 = just unlocked)."""
        return self.n_items + (hero_index * 4 + slot) * 4 + level


class Guns:
    """What the heroes bring themselves."""

    def __init__(self, heroes: list[dict]):
        def col(f):
            return np.array([float(f(h) or 0) for h in heroes])

        up = "MODIFIER_VALUE_"
        self.levels = np.array(
            [v for _, v in sorted(heroes[0]["levels"].items(), key=lambda x: int(x[0]))]
        )
        self.hp = col(lambda h: h["start"]["max_health"])
        self.hp_boon = col(lambda h: h["level"][up + "BASE_HEALTH_FROM_LEVEL"])
        self.sp_boon = col(lambda h: h["level"][up + "TECH_POWER"])
        self.regen = col(lambda h: h["start"].get("base_health_regen"))
        self.bullet = col(lambda h: h["gun"]["bullet_damage"])
        self.bullet_boon = col(lambda h: h["level"][up + "BASE_BULLET_DAMAGE_FROM_LEVEL"])
        self.shots = col(lambda h: h["gun"]["shots_per_second"])
        self.pellets = col(lambda h: h["gun"]["bullets_per_second"]) / self.shots
        self.pellets[[i for i, h in enumerate(heroes) if h["id"] in PER_SHOT]] = 1
        self.clip = col(lambda h: h["gun"]["clip_size"])
        single = col(lambda h: h["gun"].get("reload_single_bullets"))
        self.reload = col(lambda h: h["gun"]["reload_duration"]) * np.where(
            single > 0, 0.6 * self.clip, 1
        )
        self.crit = col(lambda h: h["gun"]["crit_bonus_start"])
        self.melee = col(lambda h: h["start"]["heavy_melee_damage"])
        self.melee_boon = (
            col(lambda h: h["level"][up + "BASE_MELEE_DAMAGE_FROM_LEVEL"])
            * self.melee
            / col(lambda h: h["start"]["light_melee_damage"])
        )
        # Resistances a hero is born with or grows by level, and how much a headshot on it adds.
        self.br = log_off(col(lambda h: h["start"].get("bullet_armor_damage_reduction")))
        self.sr = log_off(col(lambda h: h["start"].get("tech_armor_damage_reduction")))
        self.br_boon = col(lambda h: h["level"][up + "BULLET_ARMOR_DAMAGE_RESIST"])
        self.sr_boon = col(lambda h: h["level"][up + "TECH_RESIST"])
        self.crit_taken = col(lambda h: h["start"]["crit_damage_received_scale"])

        def scale(name):
            return col(lambda h: h["scaling"].get(name, {}).get("scale"))

        self.sp_bullet, self.sp_clip = scale("EBulletDamage"), scale("EClipSize")
        self.sp_rate = scale("EFireRate")  # Warden also lists the same bonus in rounds per second
        self.sp_br, self.sp_sr = (
            scale("EBulletArmorDamageReduction"),
            scale("ETechArmorDamageReduction"),
        )
        self.sp_regen = scale("EBaseHealthRegen")
        bonus = heroes[0]["cost_bonuses"]
        self.steps = {k: np.array([b["gold_threshold"] for b in v]) for k, v in bonus.items()}
        self.bonus = {k: np.array([0] + [b["bonus"] for b in v]) for k, v in bonus.items()}

    def invested(self, kind, souls):
        return self.bonus[kind][np.searchsorted(self.steps[kind], souls, "right")]


class Side:
    """Everything the fight needs to know about a set of players."""

    # fmt: off
    keys = (
        "hp", "regen", "own", "gun", "proc", "cast", "plain", "foe_own", "foe_team", "ally", "sp",
        "arrive", "profile",
    )
    # fmt: on

    def put(self, rows, other: Side) -> None:
        """Replaces players, for example by themselves with another build."""
        for k in self.keys:
            getattr(self, k)[rows] = getattr(other, k)


class Simulator:
    def __init__(self, effects: Effects, guns: Guns, slot_of_item, cost, rules=None, habits=None):
        self.fx, self.guns, self.rules = effects, guns, rules or Rules()
        self.habits = habits or Habits.guess(len(guns.hp), len(effects.acts))
        self.kind = np.asarray(slot_of_item)  # 0 weapon, 1 vitality, 2 spirit
        self.cost = np.asarray(cost, float)
        self.steps = round(self.rules.seconds / self.rules.step)

    def sheet(self, hero, items, levels, souls) -> dict:
        """The stat sheet of n players.

        hero: (n,) index; items: (n, items) bool; levels: (n, 4) ability points spent, 0 = locked;
        souls: (n,) net worth, which gives the level.
        """
        fx, g, r, use = self.fx, self.guns, self.rules, self.habits
        n = len(hero)
        boon = np.maximum(np.searchsorted(g.levels, souls - START, "right") - 1.0, 0)
        has = np.zeros((n, len(fx.ally)), np.float32)
        has[:, : fx.n_items] = items
        if r.abilities:
            rows, slot = np.nonzero(levels > 0)
            level = np.minimum(levels[rows, slot], 4) - 1
            has[rows, fx.ability(hero[rows], slot, level)] = 1
        flat, per_sp, per_boon = (has @ m.astype(np.float32) for m in fx.own)
        own = flat + per_boon * boon[:, None]
        paid = items * self.cost
        weapon, vitality, spirit = (
            g.invested(k, paid[:, self.kind == i].sum(1))
            for i, k in enumerate(("weapon", "vitality", "spirit"))
        )
        sp = (g.sp_boon[hero] * boon + spirit + own[:, S["sp"]]) * (1 + own[:, S["sp_pct"]] / 100)
        own += per_sp * sp[:, None]
        heads = use.headshots[hero]
        body = 1 + heads.mean() * 0.65
        own[:, S["br"]] += g.br[hero] + log_off(g.br_boon[hero] * boon + g.sp_br[hero] * sp)
        own[:, S["br"]] -= np.log((1 + heads.mean() * 0.65 * g.crit_taken[hero]) / body)
        own[:, S["sr"]] += g.sr[hero] + log_off(g.sr_boon[hero] * boon + g.sp_sr[hero] * sp)
        base = (g.hp[hero] + g.hp_boon[hero] * boon) * (1 + vitality / 100)
        # The gun: how many bullets hit per second, and for how much.
        bullet = (g.bullet[hero] + g.bullet_boon[hero] * boon + g.sp_bullet[hero] * sp) * (
            1 + (own[:, S["wd"]] + weapon) / 100
        )
        rate = g.shots[hero] * np.maximum(1 + (own[:, S["fr"]] + g.sp_rate[hero] * sp) / 100, 0.5)
        clip = np.maximum(
            (g.clip[hero] + own[:, S["clip_flat"]])
            * (1 + (own[:, S["clip"]] + g.sp_clip[hero] * sp) / 100),
            1,
        )
        reload = g.reload[hero] / np.maximum(1 + own[:, S["reload"]] / 100, 0.3)
        hits = rate * clip / (clip + reload * rate) * use.shooting[hero]
        hits = hits * np.minimum(use.accuracy[hero] * (1 + own[:, S["acc"]] / 100), 0.95)
        crit = 1 + heads * (g.crit[hero] * (1 + own[:, S["crit"]] / 100) - 1)
        shot = g.pellets[hero] * bullet * crit * r.range + heads * own[:, S["hs_flat"]]
        melee = (g.melee[hero] + g.melee_boon[hero] * boon) * (
            1 + (own[:, S["melee"]] + (weapon + own[:, S["wd"]]) / 2) / 100
        )
        # Own damage bonuses: on bullets, on spirit damage by bullets, on casts, on anything else.
        # A negative gun_amp means that the hero cannot shoot, for example while channelling.
        amp = 2 - np.exp(-own[:, S["amp"]])
        shoots = np.maximum(1 + own[:, S["gun_amp"]] / 100, 0.05)
        magic = 1 + own[:, S["sp_amp"]] / 100
        return {
            "x_gun": amp * shoots, "x_proc": amp * np.minimum(shoots, 1) * magic,
            "x_cast": amp * magic, "x_all": amp,
            "hero": hero, "has": has, "own": own, "boon": boon, "sp": sp, "bullet": bullet, "shot": g.pellets[hero] * bullet * r.range,
            "hits": hits, "off": {SELF[j]: 1 - np.exp(-own[:, j]) for j in STACK},
            "hp": (base + own[:, S["hp"]]) * (1 + own[:, S["hp_pct"]] / 100),
            "regen": g.regen[hero] + g.sp_regen[hero] * sp + own[:, S["regen"]],
            "gun": hits * shot * r.seconds, "melee": use.melee[hero] * melee,
        }  # fmt: skip

    def _use(self, a, rows, c, enemy_hp):
        """Of one act: amount per use, seconds between uses, and how long one use lasts."""
        r, own = self.rules, c["own"]
        amount = (
            a["v"] + a.get("sp", 0) * c["sp"][rows] + a.get("boon", 0) * c["boon"][rows]
            + a.get("wd", 0) * c["shot" if a["item"] else "bullet"][rows] + a.get("maxhp", 0) / 100 * enemy_hp[rows]
        ).clip(0) * self.habits.use[c["hero"][rows], a["i"]]  # fmt: skip
        every = np.full(len(rows), float(a["every"]))
        if a["cd"]:
            every *= 1 - c["off"]["icdr" if a["item"] else "cdr"][rows]
        over = np.full(len(rows), float(a.get("over", 0) or 0))
        if not a["item"] and (a.get("over") or a["kind"] in CONTROL):
            longer = 1 + own[rows, S["dur"]] / 100
            amount = amount * longer
            over = over * longer
        ready = np.minimum(r.apart / every, 1)
        if a["needs"] == "cast":
            amount = amount * r.casting
        if a["needs"] == "gun":
            every = every + 1 / np.maximum(c["hits"][rows], 0.2)
        elif a["needs"] == "ability":
            every = every + r.ability_gap
        return amount, every, over, ready

    def _charges(self, a, rows, c):
        """How often an act is ready at the start. 1.4 means: once, and for 40% a second time."""
        base = np.full(len(rows), float(max(a.get("charges", 1) or 1, 1)))
        if a["item"]:
            return base
        more = c["own"][rows, S["charges"]] * a["charged"] + c["own"][rows, S["again"]]
        return base + np.maximum(more, 0)

    @staticmethod
    def _boost(a, c):
        """What the owner's own damage bonuses make of an act."""
        if a["kind"] not in ("spirit", "bullet", "melee", "pure"):
            return np.ones(len(c["hero"]))
        gun, spirit = a["needs"] == "gun", a["kind"] == "spirit"
        if gun:
            return c["x_proc"] if spirit else c["x_gun"]
        return c["x_cast"] if spirit else c["x_all"]

    def expected(self, a, rows, c, enemy_hp):
        """Average amount an act brings in one undisturbed fight, over everybody it hits."""
        r = self.rules
        amount, every, _, ready = self._use(a, rows, c, enemy_hp)
        amount = amount * self._boost(a, c)[rows]
        left = r.seconds - (a.get("first", 0) or 0)
        if a.get("per_bullet"):
            return amount * c["hits"][rows] * a.get("up", 1) * a["hit"] * left * a["n"]
        if a["every"] <= 2.5:
            times = left / every
        else:
            times = self._charges(a, rows, c) + np.floor(np.maximum(left - 1.5, 0) / every)
        return amount * a["hit"] * a.get("up", 1) * times * a["n"] * ready

    def players(self, hero, items, levels, souls, luck, enemy_hp=None) -> Side:
        """What n players bring to a fight; luck: (n, 2, SLOTS) random numbers."""
        c = self.sheet(hero, items, levels, souls)
        own, fx = c["own"], self.fx
        out = Side()
        out.own, out.sp, out.hp, out.regen = own, c["sp"], c["hp"], c["regen"]
        out.gun, out.proc = c["x_gun"], c["x_proc"]
        out.cast, out.plain = c["x_cast"], c["x_all"]
        out.ally = c["has"] @ fx.ally
        out.foe_own = c["has"] @ fx.foe_own + (c["has"] @ fx.foe_sp[0]) * c["sp"][:, None]
        out.foe_team = c["has"] @ fx.foe_team + (c["has"] @ fx.foe_sp[1]) * c["sp"][:, None]
        out.arrive = np.where(
            luck[:, 0, SLOTS - 1] < self.rules.late,
            np.minimum(-np.log(1 - luck[:, 1, SLOTS - 1] * 0.999) * self.rules.late_by, 12),
            0,
        ).astype(np.float32)
        p = np.zeros((len(hero), CHANNELS, self.steps + 1), np.float32)
        p[:, self._damage(GUN, BULLET, 0), 0] += c["gun"] / self.steps
        p[:, self._damage(CAST, BULLET, 0), 0] += c["melee"] / self.steps
        enemy_hp = np.full(len(hero), out.hp.mean()) if enemy_hp is None else enemy_hp
        for a in fx.acts:
            rows = np.flatnonzero(c["has"][:, a["src"]])
            if len(rows):
                self._act(p, a, rows, c, enemy_hp, luck, out.arrive[rows])
        out.profile = np.cumsum(p, 2)[:, :, :-1]
        return out

    @staticmethod
    def _damage(part, kind, around):
        return part * 6 + kind * 2 + around

    def _act(self, p, a, rows, c, enemy_hp, luck, arrive):
        """Writes one act of all its owners into their half-second schedule."""
        r = self.rules
        needs, kind, n = a["needs"], a["kind"], a["n"]
        amount, every, over, ready = self._use(a, rows, c, enemy_hp)
        part = GUN if needs == "gun" else CAST
        if kind in ("heal", "shield"):
            to = HEAL if kind == "heal" else SHIELD
            ch = [(to, n)]
            if a.get("who") == "allies":  # the owner is one of them
                n = min(n, 6)
                ch = [(to, n / 6), (to + 1, (n - n / 6) / 5)]
        elif kind in CONTROL:
            amount = amount * (0.25 if kind == "root" else 1)
            ch = [(CONTROL[kind], min(n, 1)), (CONTROL[kind] + 1, max(n - 1, 0) / 5)]
        else:
            k = {"spirit": SPIRIT, "pure": PURE}.get(kind, BULLET)
            ch = [
                (self._damage(part, k, 0), min(n, 1)),
                (self._damage(part, k, 1), max(n - 1, 0) / 5),
            ]

        def put(rows, at, length, x):
            at = np.minimum(at, self.steps)
            end = np.minimum(at + length, self.steps)
            for j, share in ch:
                if share > 0:
                    p[rows, j, at] += x * share / length
                    p[rows, j, end] -= x * share / length

        first = a.get("first", 0) or 0
        start = np.full(len(rows), int(first / r.step))
        if a.get("per_bullet"):  # on every bullet that hits
            rate = amount * c["hits"][rows] * a.get("up", 1) * a["hit"] * r.seconds
            put(rows, start, self.steps, rate)
            return
        if a["every"] <= 2.5:  # so often that it may as well flow
            put(rows, start, self.steps, amount * a["hit"] * a.get("up", 1) / every * r.seconds)
            return
        u = luck[rows]
        wait = u[:, 1, a["key"] % SLOTS] * (3.0 if needs == "cast" else np.minimum(every, 6))
        length = np.maximum(np.ceil(over / r.step), 1).astype(int)
        if kind == "shield":
            length[:] = 1
        stock = self._charges(a, rows, c)
        chance = a["hit"] * a.get("up", 1) * ready
        # What is ready at the start, then what comes off cooldown. Each use has luck of its own,
        # which must not depend on who else is in this call: builds are compared with equal luck.
        uses = [(j, j * 1.5, np.clip(stock - j, 0, 1)) for j in range(int(np.ceil(stock.max())))]
        uses += [
            (4 + j, j * every, 1.0) for j in range(1, 1 + int(r.seconds / max(every.min(), 1)))
        ]
        for j, later, share in uses:
            t = arrive + first + wait + later
            ok = (u[:, 0, (a["key"] + j) % SLOTS] < chance * share) & (t < r.seconds)
            if ok.any():
                put(rows[ok], np.ceil(t[ok] / r.step).astype(int), length[ok], amount[ok])

    def fight(self, side: Side, aim) -> np.ndarray:
        """12 players per fight, team 0 first. Returns the health each team has left, (fights, 2)."""
        r, m = self.rules, len(side.hp) // 12
        teams = [self._team(side, m, i) for i in (0, 1)]
        for x, y in (teams, teams[::-1]):
            # share of a hit that gets through, attacker by target
            br = np.clip(1 - (y["br"][:, None, :] - x["br_cut"][..., None]), 0.1, 2)
            sr = np.clip(1 - (y["sr"][:, None, :] - x["sr_cut"][..., None]), 0.1, 2)
            safe = y["safe"][:, None, :]
            x["thru"] = {
                BULLET: br * (1 - y["evade"][:, None, :]) * safe,
                SPIRIT: sr * (0.5 + safe / 2),
                PURE: 1.0,
            }
        block = max(int(2 / r.step), 1)
        for t in range(self.steps):
            hits = []
            for i, (x, y) in enumerate((teams, teams[::-1])):
                p = x["profile"][..., t]
                here = x["arrive"] <= t * r.step
                foes = ((y["hp"] > 0) & (y["arrive"] <= t * r.step))[:, None, :]
                free = (x["hp"] > 0) & here & (x["stun"] <= 0)
                calm = free & (x["silence"] <= 0)
                armed = (free & (x["disarm"] <= 0)) * r.pace
                by = {
                    BULLET: (armed * x["gun"], calm * x["plain"] * r.pace),
                    SPIRIT: (armed * x["proc"], calm * x["cast"] * r.pace),
                    PURE: (armed * x["gun"], calm * x["plain"] * r.pace),
                }
                k = (t // block) % 10
                want = aim[:, i, k, :6, :] + r.focus * aim[:, i, k, 6:, :]
                want = np.where(foes, want + 0.3 * (1 - y["hp"] / y["max"])[:, None, :], -9)
                main = (np.arange(6) == want.argmax(2)[..., None]) & foes
                around = foes & ~main
                total, steal = np.zeros((m, 6), np.float32), np.zeros((m, 6), np.float32)
                for kind, leech in ((BULLET, x["bls"]), (SPIRIT, x["sls"]), (PURE, None)):
                    c = kind * 2
                    shoot, cast = by[kind]
                    one = p[..., c] * shoot + p[..., 6 + c] * cast
                    more = p[..., c + 1] * shoot + p[..., 7 + c] * cast
                    dealt = (one[..., None] * main + more[..., None] * around) * x["thru"][kind]
                    pure = dealt.sum(1)  # the last kind
                    total += pure
                    if leech is not None:
                        steal += dealt.sum(2) * leech
                ally = p[..., HEAL_ALLY] * free
                heal = (
                    (p[..., HEAL] * free + ally.sum(1, keepdims=True) - ally) * x["heal"] * r.pace
                    + steal
                    + x["regen"]
                )
                ally = p[..., SHIELD_ALLY] * free
                guard = p[..., SHIELD] * free + ally.sum(1, keepdims=True) - ally
                cc = [
                    (
                        (p[..., c] * calm)[..., None] * main
                        + (p[..., c + 1] * calm)[..., None] * around
                    ).sum(1)
                    for c in (STUN, SILENCE, DISARM)
                ]
                hits.append((total, heal, guard, cc, pure))
            for x, mine, theirs in ((teams[0], *hits), (teams[1], *hits[::-1])):
                alive = x["hp"] > 0
                x["shield"] = x["shield"] * (1 - r.step / r.shield) + mine[2] * alive
                soaked = np.minimum(x["shield"], theirs[0] - theirs[4])  # pure damage goes past it
                x["shield"] -= soaked
                hp = np.minimum(x["hp"] + mine[1], x["max"]) - (theirs[0] - soaked)
                x["hp"] = np.where(alive, np.maximum(hp, 0), 0)
                for k, c in zip(("stun", "silence", "disarm"), theirs[3], strict=True):
                    x[k] = np.maximum(x[k] - r.step, 0) + c * (1 - x["status"])
        return np.stack([(x["hp"] / x["max"]).mean(1) for x in teams], 1)

    def _team(self, side: Side, m: int, i: int) -> dict:
        """One team with what its players do for each other and what the enemies do to them."""
        r = self.rules

        def mine(k):
            return getattr(side, k).reshape(m, 12, *getattr(side, k).shape[1:])[
                :, i * 6 : i * 6 + 6
            ]

        def theirs(k):
            return getattr(side, k).reshape(m, 12, -1)[:, 6 - i * 6 : 12 - i * 6]

        own, ally = mine("own"), mine("ally")
        got = ally.sum(1, keepdims=True) - ally
        both = own + got
        foe = theirs("foe_team").sum(1, keepdims=True)  # what they do to us, on average
        d = {k: 1 - np.exp(-both[..., S[k]]) for k in ("br", "sr", "evade", "status", "bls", "sls")}
        d["max"] = (mine("hp") + got[..., S["hp"]]) * (1 + got[..., S["hp_pct"]] / 100)
        run = 1 - r.move * np.clip(both[..., S["move"]] - foe[..., F["slow"]] * 0.1, -8, 8)
        d["safe"] = np.clip(run, 0.6, 1.4)
        d["heal"] = np.maximum(np.exp(-foe[..., F["heal_cut"]]), 0.2) * (
            1 + both[..., S["heal_amp"]] / 100
        )
        d["regen"] = (mine("regen") + got[..., S["regen"]]) * r.step * d["heal"]
        d["bls"], d["sls"] = d["bls"] * d["heal"], d["sls"] * d["heal"]
        team_cut = mine("foe_team")
        cut = mine("foe_own") + team_cut.sum(1, keepdims=True) - team_cut  # on whom I attack
        d["br_cut"], d["sr_cut"] = (1 - np.exp(-cut[..., F[k]]) for k in ("br_cut", "sr_cut"))
        weak = np.maximum(np.exp(-foe[..., F["out_cut"]]), 0.3)
        weak = weak * (2 - np.exp(-got[..., S["amp"]])) * (2 - np.exp(-cut[..., F["taken"]]))
        slow = np.maximum(np.exp(-foe[..., F["fr_cut"]]), 0.5)
        d["gun"] = (
            mine("gun")
            * weak
            * slow
            * (1 + (0.6 * (got[..., S["wd"]] + got[..., S["fr"]]) + got[..., S["gun_amp"]]) / 100)
        )
        d["proc"] = mine("proc") * weak * slow * (1 + got[..., S["sp_amp"]] / 100)
        d["plain"] = mine("plain") * weak
        d["cast"] = (
            mine("cast") * weak * (1 + (0.8 * got[..., S["sp"]] + got[..., S["sp_amp"]]) / 100)
        )
        d = {k: v.astype(np.float32) for k, v in d.items()}
        d["profile"] = mine("profile")
        d["arrive"] = mine("arrive")
        d["hp"] = d["max"].copy()
        for k in ("shield", "stun", "silence", "disarm"):
            d[k] = np.zeros((m, 6), np.float32)
        return d


def draw_luck(rng, fights):
    """Random numbers, made once, so that two builds are compared with the same luck."""
    return (
        rng.random((fights * 12, 2, SLOTS)).astype(np.float32),
        rng.random((fights, 2, 10, 7, 6)).astype(np.float32),
    )
