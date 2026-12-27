# Simulation

Team fights played by the computer, to look for better builds and to understand why a build works.
A tool of its own (owner's rule): it reads the builds and the matches of Deadlock Solved, nothing
there imports it, and it writes only to `data/simulation/`. Builds, page and commands are the same
with or without this folder. To take it out, delete `simulation/` and `tests/test_simulation.py`.

## What it does

`fight.py` plays 6 against 6 for 20 seconds in half-second steps. There is no map: everybody shoots,
casts, heals, is stunned and dies. The numbers come from the game (health, guns, levels, investment
bonuses) and from `effects/`, where all 156 items and 176 abilities are written as shares, amounts
and cooldowns. How well people use it all is measured in 2,520 real Oracle+ matches: accuracy,
headshots, melee, and how much of every item's and ability's damage and healing really arrives.

A **simulated game** is a real match that the hero was in. At 10, 15, 20, 25 and 30 minutes both
teams fight with the items, abilities and souls they really had. Only our hero holds what the build
says for the souls that player had spent. Three won fights win the game. All builds meet the same
opponents with the same luck, which makes 5,000 games enough to see a difference of about 1 point
*inside the simulation*. That says nothing about how right the simulation is.

## Commands

```bash
export OPENBLAS_NUM_THREADS=1                        # much faster, and lets several run at once
.venv/bin/python simulation/measure.py               # once per patch: 2,520 matches with damage tables
.venv/bin/python simulation/setups.py 0 88 2 11      # parts 0 to 5: real matches as fights
.venv/bin/python simulation/calibrate.py             # how well players use everything
.venv/bin/python simulation/check.py                 # do fights say who won the real match?
.venv/bin/python simulation/judge.py 88              # does it rate items like real games do?
.venv/bin/python simulation/builds.py                # 5,000 games for every build of the three heroes
.venv/bin/python simulation/search.py 88             # the build it likes best (10 minutes)
.venv/bin/python simulation/evidence.py 88           # what real games say about the changed items
.venv/bin/python simulation/doubt.py 88              # the same with other guesses
.venv/bin/python simulation/followers.py 88          # do real players with such items win more?
```

`measure.py` downloads 69 MB from deadlock-api.com under the project's data rules. Nothing else
downloads matches.

## State: work in progress, no results yet

A review of the first runs found real mistakes: gun damage far too low for some heroes, extra charges
given to abilities that have none, an outdated calibration. They are fixed in the code, but the
searches have to be run again. **Every build in `data/simulation/found` from before that is void.**
Still to do before any result counts: fit `press` again on one half of the heroes and check it on the
other half, then `search`, `evidence`, `doubt` and `followers` for Baba, Seven and Dynamo.

## What it cannot see

- **No positions.** Warp Stone into a Dynamo ultimate, range, high ground, escapes: worth nothing here.
- **No farming.** Items that bring souls (Cultist Sacrifice, Trophy Collector, Monster Rounds) look bad.
- **Written by reading.** How often a buff is up or a stun lands is judgement. Damage and healing are
  corrected by real matches, the rest is not.
- **Average players.** Nobody plays around their items.

So it may *propose*. It may never overrule real games, and nothing from it goes on the page.

## Plan

1. **Now:** ideas only, with a veto by real games (`careful` in `search.py`).
2. **Better eyes.** Replays can be asked by SQL at deadlock-api.com: distances, who is hit by what,
   how long buffs are up. That replaces the judged numbers in `effects/` by measured ones, item by
   item. Start with the items it misjudges on most heroes: Healbane, Juggernaut and Spellbreaker are
   worth more than it thinks, Rapid Recharge and Extra Charge less.
3. **A gate.** Every change must raise the agreement with Street Brawl on heroes it was not fitted on
   (`judge.py`; the number is measured again after the fixes). Changes that do not are thrown away.
4. **Real engine as a referee.** An open-source server framework can put bots with fixed items into
   the real game on a Windows PC. A few hundred fights would check the damage rules. Needs the
   owner's PC, about 35 GB, and a decision: it is unofficial, and Valve's terms neither allow nor
   forbid it clearly. Never with the player's own game client, never on Valve's servers.
5. **Proof.** Only real games prove a build: publish it in the game, and the API counts its matches.
   To see a 2 point gain takes about 5,000 of them.

After a patch: write the changed items and abilities anew (`effects/FORMAT.md`), then `measure`,
`setups`, `calibrate`, `judge`.

## Where the ideas and rules come from

- Game numbers: deadlock-api.com and the game's files at
  [GameTracking-Deadlock](https://github.com/SteamTracking/GameTracking-Deadlock).
- [Deadlock Damage Lab](https://github.com/Ourokan/deadlock-damage-lab): a careful 1 against 1 simulator
  checked on replays. Levels follow souls minus 600, late arrivals, how little of full damage lands.
  It has no licence, so no code was taken. Its items agree with real win rates at about 0.3 too.
- [DeepARAM](https://github.com/nicothomas02/DeepARAM), League of Legends: the only project found that
  measured whole simulated builds against real win rates. Single items: a little. Whole builds:
  almost nothing.
- [deadlock-optimizer](https://github.com/Tigerstar07/deadlock-optimizer): what goes wrong when an
  optimiser runs free. It finds the errors of the model faster than good builds.
- [Paired comparisons](https://github.com/Ltz-lab/rust-simulation/blob/main/docs/paired-comparisons.md)
  and [AutoSimC](https://github.com/SimCMinMax/AutoSimC): same luck for all builds, few games for the
  losers, fresh games for the winner.
- [Deadworks](https://github.com/Deadworks-net/deadworks): the real game as a private server with bots.
- Rules for resistances: [Deadlock Wiki](https://deadlock.wiki/Damage_Resistance), read through search
  results only, as the site is closed to this environment.
