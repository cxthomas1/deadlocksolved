# Turning Deadlock items and abilities into numbers for a team fight simulator

The simulator runs 6 v 6 fights without a map: every hero shoots, casts, heals and dies. A hero is
in active combat for about **15 seconds per fight**. Describe what each item or ability adds on
average in such a fight, for good (Oracle and up) players. Use only the numbers and texts given in
the input file. Do NOT look up or use win rates, tier lists or opinions: the simulator is tested
against those, so using them would spoil the test.

Input values are strings such as "35m", "12", "-8"; `scale: [x, "ETechPower"]` means + x per point
of spirit power, `"ELevelUpBoons"` means + x per boon (hero level - 1). `gives` names the stat,
`flags: ConditionallyApplied` means it only counts while active, `section: innate` means always on.
Passive/active sections are described in `text`/`tips`.

## One record
{"stats": [...], "acts": [...]}   (either list may be empty)

### stats: a value that is on for a share of the fight
{"stat": NAME, "v": number, "sp": number?, "boon": number?, "up": 0..1, "who": WHO?, "n": number?}
- `v` in the stated unit, always positive unless the item hurts its owner (then negative).
- `sp` / `boon`: extra per spirit power / per boon. Leave out if zero.
- `up`: average share of the 15 seconds it is active, INCLUDING how often its condition is met, how
  long stacks take to build (a stacking buff averages lower), and its cooldown. Always-on = 1.
- `who`: "self" (default), "allies" (owner and nearby allies; `n` = how many get it, owner included),
  "target" (the enemy being attacked), "enemies" (`n` = how many enemies on average).
NAMES for self/allies:
  hp (flat health), hp_pct (% of health), regen (health per second IN combat; ignore out-of-combat regen),
  wd (weapon damage %), fr (fire rate %), clip (ammo %), clip_flat (bullets), reload (% faster reload),
  sp (spirit power), sp_pct (spirit power %), br (bullet resist %), sr (spirit resist %), mr (melee resist %),
  cdr (cooldown reduction % for abilities), icdr (for items), dur (ability duration %), charges (more charges for ONE ability that has charges; whole numbers),
  again (share of all abilities that can be used a second time in a fight, e.g. Refresher 1),
  bls (bullet lifesteal %), sls (spirit lifesteal %), melee (melee damage %), crit (extra headshot damage %),
  hs_flat (flat bonus damage per headshot; put its cooldown into `up`), amp (all outgoing damage %),
  sp_amp (outgoing spirit damage %), gun_amp (outgoing weapon damage % applied last), evade (% of enemy bullets avoided),
  heal_amp (healing received %), status (debuff resist %), move (m/s move speed), acc (% more bullets hit, e.g. from bullet speed or zoom)
NAMES for target/enemies (values positive = worse for the enemy):
  br_cut (bullet resist removed, %-points), sr_cut (spirit resist removed), heal_cut (healing reduced %),
  fr_cut (fire rate slowed %), out_cut (their outgoing damage reduced %), slow (move speed slow %), taken (extra damage taken %)

### acts: something that happens at moments
{"kind": KIND, "v": number, "sp": number?, "boon": number?, "wd": number?, "maxhp": number?, "every": seconds, "cd": bool,
 "charges": int?, "first": seconds?, "over": seconds?, "n": number, "hit": 0..1, "needs": NEEDS, "who": WHO?, "per_bullet": bool?, "up": 0..1?}
- KIND: "spirit", "bullet", "melee", "pure" damage; "heal"; "shield" (barrier); "stun" (v = seconds the enemy cannot act:
  stun, sleep, knockup, petrify, displacement); "silence" (v = seconds without abilities); "disarm" (v = seconds without gun); "root" (v = seconds).
- `v` = TOTAL amount of one use on one target (a DoT or channel: the whole amount a target typically takes; put its length in `over`).
- `sp`, `boon`: added to v per spirit power / boon, for the same total. `wd`: v2 = this share of the owner's bullet damage (1.0 = one bullet's damage).
- `maxhp`: added % of the target's maximum health, for the same total. (Current/missing health: convert, assume the target is at 60%.)
- `every`: seconds between uses (cooldown, or internal cooldown). `cd`: true if cooldown reduction shortens it. Longer than 15 s = once per fight.
- `charges`: number of charges ready at the start (default 1).
- `first`: earliest second in the fight it happens (default 0).
- `n`: average number of enemies (or allies) hit in a team fight. Single target = 1. Be realistic: most area spells hit 1.2 to 2.5.
- `hit`: chance that good players land it (aimed skillshot 0.5 to 0.7, targeted 0.95, melee 0.6 to 0.8, zone damage: share of ticks taken).
- `needs`: "gun" (only happens through bullets that hit), "ability" (only when its owner hits with abilities), "melee", "hurt"
  (when its owner takes damage), "cast" (the owner spends a moment to use it: normal abilities and actives), "none".
- `per_bullet`: true if v applies to every bullet that hits during the share `up` of the fight (then `every` is ignored, use 1).
- `who`: "enemy" (default for damage/cc), "self", "allies".

Things to leave out: farming, NPC damage, jungle, objectives, out-of-combat regen, sprint speed, stamina, vision,
cosmetic numbers. Movement matters only through `move`/`slow`. If an item improves an "imbued" ability, express it as an average
gain for the owner (e.g. cdr/dur/charges on ONE of four abilities: a quarter to a half of the value, since the best one is chosen).
Ultimate-like cooldowns above 60 s: they are ready in most big fights; set `every` to the real cooldown.
Items that scale with kills/souls/stacks over the game: use the value at about 25 minutes.

## The two files
`items.json`: `{"<item id>": {"name", "stats", "acts", "note"}}` for every shop item.
`abilities.json`: `{"<hero id>": {"name", "abilities": {"<ability id>": {"name", "levels": [R0, R1, R2, R3], "note"}}}}`.
R0 = the ability just unlocked, R1 = with the first upgrade, R2 = first and second, R3 = all three.
Each is a full record, not a difference.

Written by Claude from the game's own item and ability texts (API, 26 December 2026) and checked
once more by a second reader. After a patch, the changed items and abilities must be written anew.
How often an effect is there (`up`), how many it hits (`n`) and whether it lands (`hit`) are
judgement. For damage and healing `calibrate.py` corrects that with real matches; for everything
else (resistances, crowd control by items, buffs) nothing does.
