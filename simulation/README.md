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

## The swarm

`swarm.py` starts from random builds, never from the Solved one. 240 builds at a time are compared,
the best 60 stay, and their children (mixed and changed orders) take the free places. Every order is
legal and affordable (`economy.py`). There are three kinds:

- `free`: only the simulated fights count.
- `backed`: the same, but without items that real games speak against.
- `real`: no fights. What real ranked games say about every item counts (`values.py`).

**Item values from ranked games (`values.py`).** For every player it is counted how much more often
they won than their match state said, at five moments, and that is explained by all items they held.
Three sources, each pulled toward the one before: Street Brawl (chance decides who holds what), the
item on all heroes, the item on this hero. Added to that: worth early and late, many cheap items or
few dear ones for the same souls, souls left unspent. Items for farming stay as in the Solved build.
An item counts from the moment it is paid for.

**The careful version (`few`).** The Solved build with up to four changes, best one first. What half
of the hero's players own may move but not go, only what one in fifty owns may come in, and nothing
comes earlier than the earliest tenth of its buyers get it. So it stays near what was really played.

**The honest number (`followers.py`).** Each build is made from one half of the players and valued by
the other half. Then it is measured, over all heroes, how much a build close to Solved wins beyond
the sum of its items. A new build gives that up, so it is taken off.

## Commands

```bash
export OPENBLAS_NUM_THREADS=1                        # much faster, and lets several run at once
P=.venv/bin/python
$P simulation/measure.py                 # once per patch: 2,520 matches with damage tables (69 MB)
$P simulation/setups.py 0 88 2 11        # parts 0 to 5: real matches as fights
$P simulation/calibrate.py               # how well players use everything
$P simulation/check.py                   # do fights say who won the real match?
$P simulation/judge.py 88                # does it rate items like real games do?

$P simulation/values.py part 0           # parts 0 to 5, three at a time: what players held
$P simulation/values.py fit              # item values for all heroes (3 minutes)
$P simulation/values.py check            # do they hold on players they were not made from?
$P simulation/drafts.py "Healbane"       # is an item good against anybody, and at any time?

$P simulation/swarm.py run 88 real 0     # one swarm; other numbers start from other builds
$P simulation/swarm.py run 88 real 10    # 10 and 11: made from one half of the players each
$P simulation/swarm.py finish 88         # the winners against the Solved build
$P simulation/swarm.py few 88            # the Solved build with up to four changes
$P simulation/followers.py few 88 2 11   # the honest number for each; best with all heroes
$P simulation/doubt.py 88                # simulated fights again, with other guesses
```

`measure.py` is the only one that downloads matches. After a change to `fight.py`, `calibrate.py` or
`effects/`, run `calibrate.py` again: the others refuse to work with an outdated calibration.

## State

Results of 27 December 2026, patch of that week. Points are wins more per 100 games than with the Solved
build, at a usual moment, from real ranked games (never from the simulated fights).

- **Fights alone find nothing that holds.** Their builds win 72 to 78% of the simulated games and look
  *worse* than Solved in real ones: Seven -1.5, Dynamo -2.0, Baba -6.8 points.
- **Full new builds (`real`)**: +2.9 on average on paper. But **nobody has ever played them**: of 49,000
  Seven games not one had five of the new items at 20 minutes. Seven +2.2 ± 2.1, Dynamo +2.9 ± 2.2,
  Baba +0.4 ± 1.8. Two independent reviewers advise against handing them out.
- **Careful builds (`few`)**: +1.0 on average. Seven +0.8 ± 1.3, Dynamo +1.6 ± 1.5, Baba +0.8 ± 1.5:
  only just clear of the error for Dynamo, and not in the second split (+1.1 ± 1.5).
- Five items make up half of all changes: Enchanter's Emblem, Dispel Magic, Spirit Resilience, Greater
  Expansion, Healbane. So this is mostly one finding about items, not 44 about heroes.
- Leaving the Solved build costs more than its items say: 0.6 points for a careful build, 1.2 for a full
  one. The Solved builds are better than the sum of their parts.

- **Which heroes?** Not known well. With the players split in halves another way (`>> 13` instead of
  `>> 7` in `values.py` and `followers.py`) the average stays (+0.9), but 7 heroes are clear instead
  of 15. All 7 are clear both times: Ivy, Sinclair, Warden, Deadman Danny, Vindicta, Wraith, Drifter.
  Heroes differ no more from each other than luck alone would make them.

Open doubts: items sold long ago still say a little about who wins, which they should not. The first ten
minutes and everything after 30 are not judged. Weapon Shielding, Bullet Resilience, Dispel Magic and
Juggernaut are answers to certain enemies. Only real games prove a build.

## What it cannot see

- **No positions.** Warp Stone into a Dynamo ultimate, range, high ground, escapes: worth nothing here.
- **No farming.** Items that bring souls (Cultist Sacrifice, Trophy Collector, Monster Rounds) look bad.
- **Written by reading.** How often a buff is up or a stun lands is judgement. Damage and healing are
  corrected by real matches, the rest is not.
- **Average players.** Nobody plays around their items.

So the fights may *propose*. They may never overrule real games. Nothing from this folder goes on the
page unless the owner says so.

## Plan

1. **Numbers from the training mode.** The owner has a list of nine short tests for the Hero Sandbox,
   with what the Simulation expects. Each one settles a rule that is only guessed so far.
2. **Known mistakes in the fights**, to repair next: charges are thrown every 1.5 seconds (the game
   has a wait of its own, 5 seconds for Kinetic Pulse), so Rapid Recharge and Extra Charge look too
   good; Baba's three pellets count as one hit; every barrier lasts 8 seconds; Superior Duration does
   not lengthen items; two faults with stuns; headshot bonuses that differ by hero are missing.
3. **Better eyes.** Replays can be asked by SQL at deadlock-api.com: distances, who is hit by what,
   how long buffs are up. That replaces the judged numbers in `effects/` by measured ones.
4. **A gate.** Every change must raise the agreement with Street Brawl on heroes it was not fitted on
   (`judge.py`: 0.46 now over all heroes). Changes that do not are thrown away.
5. **Proof.** Only real games prove a build: publish it in the game, and the API counts its matches.
   To see a 2 point gain takes about 5,000 of them.
6. **Real engine as a referee**, only if the owner decides so: an open-source server framework can put
   bots with fixed items into the real game on a Windows PC (about 35 GB). It is unofficial, and
   Valve's terms neither allow nor forbid it clearly. Never with the player's own game client, never
   on Valve's servers.

After a patch: write the changed items and abilities anew (`effects/FORMAT.md`), then all commands
above from the top.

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
