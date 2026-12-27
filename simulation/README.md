# Simulation

Team fights played by the computer, to look for better builds and to understand why a build works.
A tool of its own (owner's rule): it reads the builds and the matches of Deadlock Solved, nothing
there imports it, and it writes only to `data/simulation/`. Builds and commands are the same with or
without this folder. The page may show one file from it, `worth_trying.json`, as "Worth trying"
(owner's wish, 27 December 2026), and is whole without it. To take the tool out, delete `simulation/`
and `tests/test_simulation.py`.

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
Two sources: the item on all heroes, and what it does more or less on this hero. Added to that: worth early and late, many cheap items or
few dear ones for the same souls, souls left unspent. Items for farming stay as in the Solved build.
An item counts from the moment it is paid for.

**The careful version (`few`).** The Solved build with up to four changes, best one first. What half
of the hero's players own may move but not go, only what one in fifty owns may come in, and nothing
comes earlier than the earliest tenth of its buyers get it. So it stays near what was really played.
`few` makes one from each half of the players, in two splits, so four in all: these are tested.
`agreed` makes the one to show, from all players, with only items in, items out and moves
that at least two of those four have too.

**The honest number (`followers.py`).** Each build is made from one half of the players and valued by
the other half. Then it is measured, over all heroes, how much a build close to Solved wins beyond
the sum of its items. A new build gives that up, so it is taken off.

## Commands

```powershell
$env:OPENBLAS_NUM_THREADS = 1                          # much faster, and lets several run at once
$P = '.venv\Scripts\python.exe'
& $P simulation/measure.py                 # once per patch: 2,520 matches with damage tables (69 MB)
& $P simulation/setups.py 0 88 2 11        # parts 0 to 5: real matches as fights
& $P simulation/calibrate.py               # how well players use everything
& $P simulation/check.py                   # do fights say who won the real match?
& $P simulation/judge.py 88                # does it rate items like real games do?

& $P simulation/values.py part 0           # parts 0 to 5, three at a time: what players held
& $P simulation/values.py fit              # item values for all heroes (3 minutes)
& $P simulation/values.py check            # do they hold on players they were not made from?
& $P simulation/drafts.py "Healbane"       # is an item good against anybody, and at any time?

& $P simulation/swarm.py run 88 real 0     # one swarm; other numbers start from other builds
& $P simulation/swarm.py run 88 real 10    # 10 and 11: made from one half of the players each
& $P simulation/swarm.py finish 88         # the winners against the Solved build
& $P simulation/swarm.py few 88            # the Solved build with up to four changes, from halves
# The same with other halves (first do the same with `values.py fit`):
$env:SPLIT = 2; & $P simulation/swarm.py few 88; Remove-Item Env:SPLIT
& $P simulation/swarm.py agreed 88         # and the one that all players and most halves agree on
& $P simulation/followers.py few 88 2 11   # the honest number for each; best with all heroes
& $P simulation/doubt.py 88                # simulated fights again, with other guesses
```

The notes at the top of the scripts still show these commands the Linux way.

**The page's "Worth trying"**, after a patch once the new builds are there (no downloads). Everything twice, with
the players split in halves in two different ways:

```powershell
$env:OPENBLAS_NUM_THREADS = 1
$P = '.venv\Scripts\python.exe'
& {                                        # stops at the first mistake
  function Step { & $P @args; if ($LASTEXITCODE) { throw "stopped at: $args" } }
  $ALL = Get-ChildItem data\builds\*.json | Where-Object BaseName -match '^\d+$' | ForEach-Object BaseName
  try {
    foreach ($k in 0..5) { Step simulation/values.py part $k }
    foreach ($s in 1, 2) {
      $env:SPLIT = $s
      Step simulation/values.py fit        # 3 minutes
      Step simulation/swarm.py few $ALL    # 2 minutes
      Step simulation/followers.py few $ALL   # 1 minute
    }
    Remove-Item Env:SPLIT                  # else the next steps look in the wrong folder
    Step simulation/swarm.py agreed $ALL   # 1 minute
    Step simulation/ideas.py               # -> data/simulation/worth_trying.json (10 minutes)
    .venv\Scripts\deadlock-solved render
  } finally { Remove-Item Env:SPLIT -ErrorAction SilentlyContinue }
}
```

It stops if builds, item values and tests do not belong together. It reads only the matches that the
builds were made from, never Street Brawl. It needs no fights and no calibration. A new item or hero must be in `effects/` first, or it
stops. The file names the builds it was made for. With newer builds the page leaves it out by itself.

`measure.py` is the only one that downloads matches. After a change to `fight.py`, `calibrate.py` or
`effects/`, run `calibrate.py` again: the others refuse to work with an outdated calibration.

## State

Results of 27 December 2026, patch of that week. Points are wins more per 100 games than with the Solved
build, at a usual moment, from real ranked games (never from the simulated fights).

- **Fights alone find nothing that holds.** Their builds win 72 to 78% of the simulated games, but by
  real games none is better than Solved: Seven -0.4 ± 2.4, Dynamo -1.4 ± 2.3, and Baba's is clearly
  worse, -6.4 ± 2.8.
- **Full new builds (`real`)**: +2.9 on average on paper. But **nobody has ever played them**: of 49,000
  Seven games not one had five of the new items at 20 minutes. Seven +2.2 ± 2.1, Dynamo +2.9 ± 2.2,
  Baba +0.4 ± 1.8. Two independent reviewers advise against handing them out. These swarms still used
  Street Brawl as a first guess for the item values. Run them again before using them.
- **Careful builds (`few`)**: +1.1 on average in one split of the players and +0.8 in the other. Seven
  +1.1 ± 1.3 and +1.0 ± 1.3, Dynamo +1.4 ± 1.6 and +1.0 ± 1.5, Baba +0.5 ± 1.4 and +0.6 ± 1.6.
- Four items make up most of what comes in: Enchanter's Emblem (24 of 44 heroes), Healbane and Spirit
  Resilience (18 each), Dispel Magic (14). The next ones come in at 5. So this is mostly one finding
  about items, not 44 about heroes.
- Leaving the Solved build costs more than its items say: 0.7 to 0.8 points for a careful build. The
  Solved builds are better than the sum of their parts.
- **Which heroes?** Not known well. 13 heroes are clear in one split and 6 in the other. Clear in both:
  Ivy, Paradox, Sinclair, Vyper, Viscous and Warden. Before Street Brawl was taken out of the item
  values it was partly others (also Drifter, Deadman Danny, Vindicta and Wraith), so the list is no
  finding of its own. Heroes differ no more from each other than luck alone would make them.
- **Real players close to a careful build** already win a little more than those close to Solved, with
  the match state held fixed: +0.5 ± 0.2 over all 44 heroes. Always looked at in the half of the
  players that the changed build was not made from (`near` in `ideas.py`). On the 6 alone it is
  +0.2 ± 0.6, too few games to say. These players only come part of the way: at most 0.6% hold all
  new items at 25:00.

Open doubts: items sold long ago still say a little about who wins, which they should not. The first ten
minutes and everything after 30 are not judged. Weapon Shielding, Bullet Resilience, Dispel Magic and
Juggernaut are answers to certain enemies. Only real games prove a build.

## What it cannot see

- **No positions.** Warp Stone into a Dynamo ultimate, range, high ground, escapes: worth nothing here.
- **No farming.** Items that bring souls (Cultist Sacrifice, Trophy Collector, Monster Rounds) look bad.
- **Written by reading.** How often a buff is up or a stun lands is judgement. Damage and healing are
  corrected by real matches, the rest is not.
- **Average players.** Nobody plays around their items.

So the fights may *propose*. They may never overrule real games. Nothing but "Worth trying", which
comes from real games only, goes on the page unless the owner says so.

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
