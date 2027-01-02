# Deadlock Solved

## Goal

For every playable Deadlock hero, show the best-supported build: starting items, item order, what
to sell or replace, imbue targets, and ability unlock and upgrade order. Where a hero is played in
distinct styles (gun, spirit, ...), show each one separately. Say how sure we are, and say "not
enough data" instead of guessing.

On top of that, every hero gets a gun, a vitality and a spirit build, however rarely it is played.
These carry no confidence label; the page says how many games they are made from.

Every build also says how it goes on if the game runs long, up to the souls of the last level
(49,200 now).

Street Brawl, the other game mode, has no shop to order. There every hero gets a ranking instead: of
the items you are offered, which one to take.

**Done means:** one command pulls the data and produces a browsable page of builds for all heroes.

## Data rules (ask the owner before changing any of these)

- All match data comes from deadlock-api.com (REST API or its data dumps). No other source.
- `match_mode=ranked`, always set explicitly: the API default includes unranked.
- `game_mode=normal` (no Street Brawl).
- `min_average_badge=81` (Oracle 1 and up). Only if a whole hero is too thin may it drop to 71
  (Emissary 1), and the page must label it.
- Only matches since the latest balance patch.
- Cache responses, respect rate limits, keep runs resumable.
- Keys live in `.env` (git-ignored). Never commit one, log one or put one in a URL.

These live in `config.py`; `fetch.py` re-checks mode and rank on every match it receives.

**Street Brawl has rules of its own** (agreed with the owner on 26 December 2026), and only
`brawl_games.py` and `brawl.py` may use its matches:

- `game_mode=street_brawl`. The game records no rank for this mode, so games of **all skill levels**
  count. The page must say so, and shows what known Oracle+ players take next to it.
- Only matches since the last post that changed the balance of any mode, and of those the newest
  four days or so (`ENOUGH`): memory grows with the matches, and there are 86,000 a day.
- Matches with event items are dropped, as everywhere.

## Commands

```powershell
py -3.13 -m venv .venv; .venv\Scripts\pip install -e '.[dev]'   # once
.venv\Scripts\deadlock-solved all      # fetch + build + types + long + timing + lane + instead + brawl + render -> site/index.html
.venv\Scripts\deadlock-solved fetch    # only pull new matches (resumes where it stopped)
.venv\Scripts\deadlock-solved build    # only recompute builds from downloaded matches
.venv\Scripts\deadlock-solved types    # only recompute the gun, vitality and spirit builds (2 minutes)
.venv\Scripts\deadlock-solved long     # only recompute how the builds go on in a long game (1 minute)
.venv\Scripts\deadlock-solved timing   # only look again for long-game buys that come too late (10 seconds)
.venv\Scripts\deadlock-solved instead  # only find again which buy an optional item replaces (seconds)
.venv\Scripts\deadlock-solved lane     # only recount the healing items bought in lane (seconds)
.venv\Scripts\deadlock-solved brawl    # pull new Street Brawl matches and rank the items (3 minutes)
.venv\Scripts\deadlock-solved render   # only rebuild the page from what is in data/
.venv\Scripts\python -m pytest -q      # tests (made-up games with known answers, tests/world.py)
.venv\Scripts\ruff check .; .venv\Scripts\ruff format .
```

A full run takes about 25 minutes the first time (15 of them downloading). No key is needed. With `DEADLOCK_API_KEY` in `.env` the hourly budget is 8 times larger.

Runs on the owner's Windows PC, straight from PowerShell (since 27 December 2026, no WSL). Linux and
macOS work too, with `.venv/bin/` instead of `.venv\Scripts\`. Two things differ on Windows and must
stay as they are: `ratelimit.py` locks its file another way, and text with signs like ± is read and
written with `encoding="utf-8"`, else the page breaks. The tests of a file share one random stream:
if they run in parallel, keep each file together (`-n 8 --dist loadfile`, needs `pytest-xdist`).

## Architecture

`src/deadlock_solved/`

| file | job |
| --- | --- |
| `config.py` | data rules, paths, API budget |
| `ratelimit.py` | one budget shared by all processes (file lock), charged in megabytes read |
| `http.py` | cached, retrying client |
| `patches.py` | finds the newest post that really changes normal-mode balance |
| `assets.py` | heroes, items, components, imbue and active flags from the API |
| `fetch.py` | two-hour windows -> one parquet file each in `data/matches/` |
| `economy.py` | shop rules: component credit, refunds, slots, actives, affordability |
| `roster.py` | readies the data when a hero comes or goes mid-patch, notices changed rules |
| `model.py` | loads matches, win-probability model, state at every purchase -> `data/work/` |
| `hero.py` | one hero's games: item index, prices paid, ownership times |
| `effects.py` | adjusted item effects, same-player split, shrinkage |
| `styles.py` | finds and names a hero's distinct styles |
| `path.py` | grows one coherent, affordable purchase order per style |
| `skills.py` | ability order, imbue targets, starting items, sales, enemy triggers |
| `build.py` | runs all heroes in parallel, validates on held-out games -> `data/builds/*.json` |
| `bytype.py` | a gun, a vitality and a spirit build per hero -> `data/types/*.json` |
| `longgame.py` | how every build goes on up to the last level -> `data/long/*.json` |
| `timing.py` | which long-game buys come later than anybody makes them -> `data/timing.json` |
| `instead.py` | which buy of an order each optional item replaces -> `data/instead.json` |
| `lane.py` | which healing items are bought in lane -> `data/lane.json` |
| `quick.js`, `quick.css` | the top of a hero page (the whole build at a glance) and the JPG |
| `gamecode.js` | the button "Copy build": the build as a code for the game's own "Paste Build" |
| `tutorials.json` | the "Character tutorial" of every hero, written by hand |
| `brawl_games.py` | Street Brawl matches: half-hour windows -> `data/brawl/matches/`, and reading them |
| `brawl.py` | Street Brawl: what every item is worth -> `data/brawl/lists/*.json` |
| `brawl.js`, `brawl.css` | how the Street Brawl part looks, put into the page if there are lists |
| `worth.py` | checks the one file that the page takes from the Simulation; the page goes without it if anything is off |
| `worth.js`, `worth.css` | how "Worth trying" looks, put into the page if that file is good |
| `icons.py` | item, ability and hero pictures as image sheets inside the page |
| `render.py`, `page.html` | `site/index.html`, one self-contained page |
| `cli.py` | the commands above |

Everything under `data/` can be rebuilt. Parallel workers and subagents must use
`config.make_client()`, which gives them all the same rate limiter.

## Method

Adoption is the backbone and win effect is the modifier. True item effects are around half a point
of win rate, so ranking by effect alone picks noise and drops items every strong player buys.

1. **Win probability.** Logistic model of the match state (time, soul lead, item-value lead,
   objectives, both drafts, player ranks), cross-fitted by match. It never sees which items were
   bought.
2. **Item effect.** A purchase is compared with other purchases for the same souls (after component
   credit) by the same hero, at about the same time and win probability, by players who did not
   already own the item. Each draw holds one purchase per game, time window and price, since
   purchases of one game share its result. Errors are clustered by player account.
3. **Item or player?** Some builds are simply played by better players. Every comparison is split
   into a same-player part and a between-player part. The two are weighed by how much they disagree
   over all items (`selection_sd`, `settle`), then shrunk toward the item's all-hero value.
4. **Styles.** Players are grouped by what their first 16k souls bought. A split needs stable
   groups of at least 10%, and groups whose full builds end up alike are merged. Names describe
   the finished inventory. The most played style stays first unless another clearly beats it,
   also with the match state at 10:00 held fixed (otherwise "checks disagree").
5. **Path.** At each step, look at real players of that style holding nearly the same items at the
   same spend, and see what they bought next. The adjusted effect breaks close calls. A second pass
   puts the chosen items in the order players buy them. The rules at the top of `path.py` keep out
   items that few similar players buy, that come too early or late, that players avoid owning
   together, that clearly lose games, or that are components most buyers upgrade but this
   order never does. Every step is checked by `economy.py`.
6. **Abilities.** Candidates are the common complete orders plus one grown per common pair of
   first two finished abilities. Keep the one most games follow; exactly counts more than closely.
7. **Validity.** Placebo test, split-half agreement, agreement with the API's own item WPA, a test
   on the last fifth of the window, and how items with each label did there. Results are shown on
   the page, good or bad.

### Gun, vitality and spirit builds (`bytype.py`)

**This stage must never change the original builds** (owner's rule). It runs after `build.py`,
reads `data/work/` and `data/builds/`, and writes only `data/types/`. The original modules do not
import it and are not edited for it. Never put its rows into the shared pools of `build.run`
(`_posteriors`, `_settle_family`): that would shift the original numbers. `test_bytype.py` checks
this. If the stage fails, `all` still renders the page without these builds, then exits with an
error.

- A game has a type if, at 20,000 souls spent, that type holds at least 45% of the item value and
  leads by 5 points. The finished order must lead by 5 points there and at its last step, and by
  10 at a typical end.
- If a shown style already is a full, well-supported build of the type, and is named after it
  (never a "Hybrid"), the button opens it: the recommended one first, then one that clearly beats
  the most played. Otherwise the order is grown by the same path builder from the hero's own
  games of that type. Games of other heroes were tried and fit much worse.
- No player counts for more than a fifth. Under 20 games, the hero's closest games join.
- Two ways to keep the type ahead are tried: take the off-type item that the fewest of these
  players own out of their games and grow the order again, or buy an off-type item only while the
  type keeps the lead it needs. Of the complete orders, the one closest to what these players hold
  wins. Never allow only items of the type for the rest of a game: that was tried, and orders
  ended in items that 1% of the players own while one that 96% own was left out.
- If an order stops before 90% of a typical game (few players, all going separate ways), it goes on
  from there with what keeps the type ahead, then with one item of the type, then with the
  builder's rules lifted one by one, then with the hero's other players who went on with that type
  (the page says from where and how many).
- Item effects come from all games of the hero, shrunk in a call of their own.
- Shares and "similar players" are always counted on the real games, each once, never on the
  repeated or edited ones that the order is grown from.
- A type's ability order is shown only if it is complete; otherwise the one of all games is.
- No win rate is shown: two fair ways to correct for why players change type disagree.
- Hide test (on the page): with all but 50 games of a type hidden, how close is the build to what
  the hidden players held, next to the build made from all games, and to the Solved build?
- If `build.py` has too few games to recommend anything for a hero (first days after a patch), this
  stage adds a "solved" build from all of the hero's games, and the hero's page opens with it.
  Tried with the first 8 hours of a patch: every hero still gets every build.

### If the game goes long (`longgame.py`)

The page shows these buys as the end of the late game, marked "long game" (owner's wish, 31 December
2026). There are only three stages: Lane, Mid and Late. It used to be a stage of its own, "Luxury".

**This stage must never change the original builds or the typed ones** (owner's rule). It runs
after both, only reads them and writes only `data/long/`. No other stage imports it, and
`test_longgame.py` checks this. If it fails, the page is still made without this part.

- The last level's souls come from the API's hero data plus the 600 every player starts with.
- It replays a finished order exactly, then lets the same path builder go on. Only games that got
  further than the order count, and only of that build. A style uses its own item numbers, the
  same as in its Swaps table.
- Few such games: a style trusts its own from 10 on, since other styles play differently. A type
  trusts its own from 100 on; below that, the hero's games that went on with that type fit unseen
  players better. That is for choosing: from 20 games on the numbers shown are the build's own,
  which describe its players better, with those of the others next to them if they helped to
  choose. If nobody shows the way, the item most of the furthest players end with is
  next. So it works in the first hours of a patch and if hardly any game ever gets that far.
- It sells what owners give up most often, only if it cost less than the new item, and never what
  this stage added. It never buys what most owners have sold again by then. The builds of
  `bytype.py` keep their type ahead by 5 points; a style that a button opens need not.
- Tried on unseen players and dropped: moving towards what players hold at the end (it sold dear
  items for cheap ones), buying what most who lack it buy next, and selling what the fewest hold.
- The page's check compares each pick with the most bought other item at that price. The average
  other item is no fair rival: nobody wants most of them.
- Each late part names the order it belongs to, with its sales. After `types` or `build`, run
  `long` again: where an order changed, the page leaves the late part out and the log says so.

### Buys that come too late (`timing.py`)

Agreed with the owner on 31 December 2026. The long-game part goes on with what most players of long
games own, but many bought that early: Rem's Trophy Collector came at 36,800 souls, and none of the
2,068 players who got there without it still bought it.

- **It never changes a build**, nor `data/long/`. It writes one file, and only the page's long-game
  buys differ. No other stage imports it; `test_timing.py` checks all of this.
- The rule: of the build's players who got that far without the item, under 5% (`HARDLY`) still buy
  it. Fewer than 100 such players (`ENOUGH`) say nothing, so little is found right after a patch.
- The item is taken out only if the rest is still legal, keeps its type ahead and reaches the last
  level. Else it stays and says when it is usually bought. Most stay for that last reason.
- Judged on the first 80% of games and looked at in the last 20%: 3 to 4% of players bought flagged
  items later, 11 to 13% the others. It says what players do, not what wins.
- Tried and dropped: "under 5% of its owners bought it this late". It made no difference on unseen
  games, since it mostly finds items that few games are long enough for.
- If it fails, `all` goes on and does not end with an error (`QUIET` in `cli.py`).

### What an optional item replaces (`instead.py`)

The owner's wish of 31 December 2026: an optional item must name the buy it takes the place of.

- **It never changes a build.** It writes one file; no other stage imports it (`test_instead.py`).
- Players of the build are compared once they have spent the same: which buy do those with the item
  lack more often than those without? It must be bought at about the same time, and `economy.walk`
  must allow the order with the swap. Of the buys they clearly skip, one of the same price wins.
- Tried on the last 20% of games: 96% of the swaps found in the first 80% still held.
- **No "extra buy"** (the owner, 31 December 2026: too vague). Where nothing at about the same time is
  clearly skipped, a later buy often is (`later`): players buy the item early and go without the other
  one. It must be of a similar price and leave every other price as it was. Judged on the first 80% of
  games, 93% of 129 held in the last 20%. Else the page says after which buy the item usually comes.
- Going by price alone was tried and dropped: only 29% of those swaps held.
- The order it checks is the one on the page, **with the long-game buys** that `timing` left in. Before,
  145 of 1,646 swaps broke a later buy. So run `instead` again after `long` or `timing`, else the
  page leaves the swaps out and the log says so.
- It says what players leave out, not that the swap wins more. Each swap is checked on its own.

### Street Brawl (`brawl_games.py`, `brawl.py`)

**This stage must never change any build** (owner's rule). It has its own matches, its own folder
(`data/brawl/`) and its own part of the page. No other stage imports it, and `test_brawl.py` checks
this. If it fails, the page is still made, with the last lists there are. It does not need builds
of the same day, and `render` leaves the whole part out if there are no lists.

- **The mode.** 4 against 4, best of five rounds. Before each round everybody picks one of three
  random items, three times. Both teams get equal souls and equally rare offers. The API records
  what was picked, but not the other two options, and not the rerolls.
- **Why this is nearly a fair test.** Chance decides who is offered what. So a plain comparison is
  already close to the truth, unlike in normal mode, where the leader buys the dear items.
- **Step 1, all heroes.** A linear model of who wins a round, over both teams: heroes, how the
  rounds before went, how good the players were in their other games, and all items of all eight
  players (tier by round, enhanced, item, item early or late, pairs of types). Everything is shrunk
  by how much such numbers truly vary, for items tier by tier: Legendaries differ far more.
- **Same score, better items** (`_past`). Such a team is probably the weaker one, and a model that
  only knows the score blames the items: all numbers came out 15 to 20% too small, and in made-up
  matches too. So what a team's items and heroes were worth in the rounds before counts as well.
  It depends on the model itself, so the fit is repeated (`STEPS`).
- **`EXPECTED`**: two kinds of numbers are pulled toward what days of matches showed, not toward
  zero. Else the first hours of a patch say an enhanced Legendary adds 1 point and not 5.
- **Missed picks** are counted apart. Leavers lose and hold fewer items, which made the tiers they
  lack look good. A hero under `MIN_GAMES` gets no list.
- **Step 2, hero by hero.** The same on what step 1 leaves unexplained: what the item does more or
  less on this hero, and how the ability points were spent.
- **How it looks** (the owner's wish, 31 December 2026, after their other Solved page): no tabs. A hero
  page has the ability points on top and then all five tiers under each other, with Great, Good, Fine
  and Skip. These words go by the number itself (`sbBand`: 1.5, 0.5 and -0.5), so they never
  disagree with the order; only what is beyond luck is coloured. Numbers compare within a tier, so the
  page says that a higher tier is usually better, and the search puts what it finds in order with the
  tier counted in. A tap on an item opens its card. The front page shows every hero's three best items
  of each tier. Checks and method are folded shut.
- **An item's number** is in points of round win chance, for each round it is held, next to the
  usual pick of this hero's players from the same tier. `up` says what a tier more is worth and
  `enhanced` what the enhanced version adds, so they can be added up.
- **How much to shrink** (`EVERYONE`, `PER_HERO`) was chosen by how well unseen matches were
  explained. Terms for tier by round, early or late, and pairs of types were kept because they
  helped there.
- **"Taken 2.0×"** compares picks with the average item of the tier. Offers are random, but the game
  offers a few items less often (`item_draft_bucketing` in the API's hero data: 0.4 for Extra Regen,
  Restorative Shot, Shrink Ray and Runed Gauntlets), so picks are divided by that first (`_offered`).
- **Ability points.** The most common way through the first four rounds, unless another way that at
  least 2% go clearly beats it. Unlocking an ability already gives its first upgrade here, and in
  round 5 there are points for everything.
- **Checks on the page** (lists from the first 80% of the matches, looked at in the last 20%): the
  best-rated fifth of picks against the worst one, for all and for known Oracle+ players; the same
  players in their other games; what each sign turned out to mean; and what picks say about the
  round *before* them, which must be nothing.
- Errors are not widened for several rounds by one player: the spread of the players' summed-up
  scores was 0.9 of what separate rounds would give.
- **Reading a match.** A draft starts at the longest silence around the end of the round before; a
  clock that adds up the fixed times drifts, because drafts end early. Where a draft is not found
  (2 matches in 1,000) the match is left out. An upgrade that uses up an owned part hands back a
  free item of the part's tier in the same second: owned, but not chosen. In `upgrade_info`, the
  high half is 3 for an enhanced item and 1 for a normal one; for abilities it has one bit for the
  unlock and one for each upgrade.
- **Unknown items.** A saved window is never read again, so a match with an item that is not in the
  item list stops its window from being saved: it could be a new event item. The next run tries
  again. The item list is always read anew here, but the saved one is not replaced: the builds on
  the page belong to it.
- 240,000 matches (70 hours without an event) take 5 minutes to download, 2 minutes and 4.6 GB to
  work out. Tried with the first half hour and the first two hours after a change: it runs, and most
  heroes have a tier that says "no clear favourite yet". How well a hero's list of a tier agrees
  with the one from all matches: 0.45 to 0.75 after half an hour, 0.71 to 0.86 after two hours, 0.85
  to 0.91 after eight.
- If the wrong post is taken for the last change, set `DEADLOCK_SOLVED_BRAWL_START` (unix seconds).

### The top of a hero page (`quick.js`) and lane healing (`lane.py`)

Agreed with the owner on 31 December 2026: in a match there is no time to scroll. So the top of a
hero page holds the whole build on one screen: the order in Lane, Mid and Late, the ability grid and
the optional items. "Save JPG" draws only the order and the abilities.

Also the owner's order for the page: the player builds stand above the build, and inventories and notes
are at the bottom ("About this build"). The sections "Item order in detail" and "Ability order" were
taken out on 31 December 2026 (the owner's wish): the top of the page shows both. What only they
warned of is in "About this build".

**Character tutorial** (the owner's wish, 1 January 2027): the first fold under the build, one paragraph on how
the hero is played with its abilities. Written by hand in `tutorials.json`, by hero name and **without
numbers**, from what the API says each ability does. It is no result of the matches. A new hero shows none
until one is written. Look at it when a patch reworks a hero. The page finds the ability names in the text by
their exact spelling. The box "Go to a hero" was taken out and the tabs are centered (same day).

There is no "What to sell" section either (the owner's wish, 31 December 2026): the build says it on the
item, "sell at 18".

Imbue targets stand on the item itself, in the order, the optional items and the JPG. There is no list
of other starts: a build shows its best start only (both the owner's wish, 31 December 2026). The
other starts are still in `data/builds/` (`openings`), only not on the page.

**Little text, let the pictures talk** (the owner, 31 December 2026). An item, an arrow and an item or
ability say most of it. Everything to read (why these items, all swaps, answers, notes) is folded shut
under the build. Do not add sentences outside the folds. How many games a number rests on is in the
title of its picture where it is not next to it.

- **The build and the abilities come first on the screen.** On a phone the top leaves out what is also
  said further down (dates, the win-rate bars of the player builds), and two buttons jump to the
  abilities and the optional items. Measure both after changing anything above the build.
- A gold line in the late game marks where most games end (`qPast`), also in the JPG.
- `share.jpg` is the picture of link previews. Only the public copy uses it
  (`automation/public_copy.py`, and `make_cloudflare_zip.py` by hand: change both).
- The ability grid (icons, ● and the point costs, a row per ability) looks like the game. The owner
  likes it: keep it as it is, also in the JPG.
- The colours (bottle green, candle gold, parchment) and the alley picture (`alley.webp`, the game's
  own art) are those of the owner's other Solved page (the owner's wish). The JPG reads the colours from the
  page's CSS.
- `quick.js` only shows what the builds already hold. Swaps and answers that lean worse are left out,
  also an answer to a hero that this build rates worse. Only swaps that win more say "wins more"; the
  ones too close to call say "about as good".
- A long-game buy that is worse than others at its price says "fine to skip", also in the JPG (`qSkip`).
- **Optional items stand by part of the game** (Lane, Mid, Late), as in the owner's old Lock Solved app:
  each with what it is for ("vs healers"), its price, and the buy it replaces or comes after. At most
  one answer to each threat and about five items, plus lane healing. One at a time.
- **The whole box fits on one screen** for most heroes (41 of 44 at 1600x950): a narrow list beside the
  build, and tiles of 82 px so that Lane and Mid share a row. A full-width strip under the build and a
  list of two columns were tried: far fewer heroes fit. The name of the replaced item is only on phones
  and in the title of its picture.
- The reasons (`QWHY` in `quick.js`) are written by hand, by item name and **without numbers**, since the
  page renews itself after patches. A new item shows no reason until one is written. Look at them when a
  patch reworks an item.
- **Lane healing is an emergency buy** (the owner, 31 December 2026): you lost the first wave badly and
  must heal, so you buy one now, and the normal build comes after it. It replaces nothing, and it is
  shown even if it is a weak buy for this build otherwise. One or two items, those the build has anyway
  first, and **no sentence** about when to buy it (the owner took it out). No shares, win numbers or swap
  next to it; `lane.json` still holds them. It has its own heading, apart from the "Lane" swaps (the owner, 1
  January 2027: under one heading, Sprint Boots looked like a healing item).
- `lane.py` never changes a build. No other stage imports it, and `test_lane.py` checks this. If it
  fails or belongs to older builds, the page goes without it.
- Healing items are found by what they do (`HEALS`, `LIFESTEAL`), tier 1 only: a quick buy for 800
  souls, so no Bullet or Spirit Lifesteal (the owner, 31 December 2026). How many
  players of a hero buy one by 10:00 comes from `item-stats`, for all builds of the hero together.
- Shown are the two most bought ones that the order lacks. One whose buyers clearly win less must be
  bought by 10%. If nothing reaches 3%, the most bought one is shown and called rare.
- The win effect comes from the API's `item-wpa-stats` and is that of **all heroes**: asked by hero,
  under 7% of the number was the hero's own. The API counts whole days, so the first and last are left out.
- The API cannot leave out matches with free event items here. That is fine while the window ends
  before the event; look at it again if a window ever spans one.

### Copy build (`gamecode.js`)

The owner's wish, 1 January 2027: a button that copies the build for the game (Shop, Build Browser, Create
new Build, Paste Build). It changes no build and only says what the top of the page shows.

- **The code** is base64 of a zstd frame of a protobuf message, the one in which the API returns public
  builds (`/v1/builds`). Read off a code made by deadlocked.gg. The frame is stored without compression, so
  the page needs no zstd. Fields: 1 always 1, 2 hero, 4 time, 5 name, 6 description, 10 details. Details: 1
  boxes (1 items, 2 name, 4 width, 5 height, 6 optional), 2 ability steps. An item: 1 id, 2 note, 5 imbue
  target. A step: 1 ability, 2 purse (2 unlock, 1 ability points), 3 what it costs, below zero.
- **Boxes:** Lane, Mid and Late on the left and what is optional on the right, in the sizes of builds
  published in the game. Buys past the gold line have a box of their own. Healing is apart, without a note.
- `qPicks` in `quick.js` chooses the optional items for the page and for the code, so they cannot differ.
- If a patch changes the format, compare with a code that the game copies (Build Options, Copy to
  Clipboard). `test_gamecode.py` reads a code back, but only the game can say whether it takes it.
  The owner pasted Haze on 1 January 2027: it worked.
- The button is hidden on phones.

### New patches and new heroes (`roster.py`)

GitHub runs `all` and publishes the page by itself every week, and one and three days after a patch,
from what is on `main`: read `automation/README.md`. By hand, run `all` again after a patch. Heroes, items, prices, abilities and the
last level come from the API, which `fetch` always reads anew. This was tried on made-up futures:
new, removed and changed items, all orders legal; heroes released 2 hours to a day ago; a hero
taken out; the first hours of a patch; a patch during an event.

- `build.py` needs games of every hero on both sides of its training split. A hero released in the
  last fifth of the window has none before it, and then *no* hero got a build. So `roster.settle`
  gives such a hero a split of its own (the first 80% of its games) before the builder runs. Under
  20 games, or if it cannot be picked now, a hero is left out. If there is no such hero nothing is
  touched: the original builds came out byte for byte the same.
- Matches are only fetched 3 hours after they were played and the builder needs about 8 hours of
  them, so the first page is possible about half a day after a patch. Before that the old page
  stays and the command says why. Numbers settle over the first days.
- **Written into the code, not in the API:** 9 slots and 3 more, 4 active items, half the price
  back on a sale (`economy.py`), 16 ability steps (`skills.py`), 600 souls at the start
  (`longgame.py`). `roster.changed_rules` looks at whether players still keep to the slots, active
  items and ability steps, and `all` ends with a message if not. The refund and the start souls
  cannot be seen in the matches: read the patch notes.
- `patches.py` finds a balance patch by lines that start with a dash and hold a change word and a
  number. All posts so far do. Check the patch name on the page after a big update; if it is wrong
  set `DEADLOCK_SOLVED_PATCH_START` (unix seconds).
- 22 days of matches need 7 GB of memory and it grows with the days, so 15 GB last for about 7
  weeks. The longest time between two patches so far was 43 days.

An item's number means "buying it now, against other buys at that price". For an item everybody
ends up owning, that is about timing, not about whether the item is good. Say so where it is shown.

Never rank by raw win rate: it mostly measures who was already ahead.

### Simulation (`simulation/`)

**A separate tool** (owner's rule): it looks for builds that nobody plays yet. Read
`simulation/README.md` before touching it. Nothing in `src/` imports it, it changes no build, no
command runs it, and it writes only to `data/simulation/`; `test_simulation.py` checks this. Only here
may numbers from other Deadlock sources be used (game files, wiki). Normal ranked games only. To take
it out, delete `simulation/` and `tests/test_simulation.py`.

**"Worth trying" on the page** (owner's yes on 27 December 2026) is the only thing the page shows from
it. `render` reads the finished file `data/simulation/worth_trying.json` if it is there, whole, made
for these very builds and fits the orders on the page. Otherwise the page is as before (`worth.py`,
`test_worth.py`). Its numbers come from the same ranked matches as the builds, never from simulated
fights or Street Brawl, and it stays marked as not proven: at the top, on every hero and on every
link. After a patch the part is gone until the Simulation is run again (its README says how). Nothing
else from the Simulation goes on the page unless the owner says so.

## Things that are easy to get wrong

- **Free event items.** The Broker event (from 2026-12-22) hands out free items in ranked. Matches
  containing one are dropped, found by item id and not by date.
- **Component or sale?** Both set `sold_time_s`. `flags & 1` means it was merged into an upgrade.
- **Ability rows.** Ability points are mixed into `items`: an ability's first row is the unlock,
  the next three are its upgrades.
- **Unsorted arrays.** About a fifth of `items` arrays are not in time order.
- **Soul snapshots are coarse** (every 3 minutes, then every 5). Do not use the API's
  `net_worth_at_buy`: early purchases get a later value.
- **"No matches" is a 404.** The API answers an empty query with an error status.
- **One game, many purchases.** They share one result, so never treat them as separate evidence:
  cluster errors by player.
- **No peeking ahead.** Choose comparison purchases only by what is known at that second (item not
  owned yet). Dropping players who buy the item a minute later made every popular item look good.
- **Game length is an outcome.** Never filter or adjust by final duration or final net worth.

## Conventions

- Keep code simple and typed where it helps. Test rules and statistics on synthetic data with a
  known answer.
- Numbers on the page come with a sample size and an interval, or they are not shown.

## What was added later, and how to take it out

The owner's names:

- **Version 1** is commit `74122e3`: the builds that players really use, nothing else.
- **Version 2** is merge commit `c6c2c7b`: the same builds plus everything in the table below. The
  owner's Deadlock Solved page showed it from 25 December 2026.
- **Version 3** is merge commit `6c8b2d3`: version 2 plus Street Brawl. The page shows it since 26
  December 2026.
- **Version 4** is merge commit `72ff3a3`: version 3 plus "Worth trying", and the Simulation as a tool
  of its own. The page shows it since 27 December 2026.
- **Version 5** is the commit "Version 5: the whole build on top": version 4 plus the top of the hero
  pages, Save JPG, lane healing, three stages and the game's colours. Live since 31 December 2026.

"Go back to version 1" means the "Everything" line below for the code, then `render` for the page.
"Go back to version 2" means taking out version 4 and then Street Brawl, see below. "Go back to
version 3" means taking out version 4. Use these names with the owner, not commit numbers.

This is what version 2 added, oldest first. Each part was tested to undo cleanly, newest first.

| commit | what it added |
| --- | --- |
| `4ec2c43`, `7bdcb71`, `33a9d00` | the gun, vitality and spirit builds (`bytype.py`, `types`) |
| `9e42603` | how every build goes on up to the last level (`longgame.py`, `long`) |
| `2c9e8ee` | that part is called Luxury and is the last stage; the front page starts with the heroes |
| `0f78d43` | keeps working when a hero is released mid-patch (`roster.py`) |

**What version 4 added:** the folder `simulation/` with its test, and "Worth trying": `worth.js`,
`worth.css`, `worth.py` and its call in `render.py`, one path in `cli.py`, four lines in `page.html`,
one in `pyproject.toml`, and `test_worth.py`. Deleting `data/simulation/worth_trying.json` and running `render` takes it off the
page. For the code, revert the merge of version 4 (`git revert -m 1 72ff3a3`). No build depends on it.

**What version 3 added:** Street Brawl, commits `c394f95`, `3dee613`, `d06934c` and `e8061a0`. To take
it out: first take out version 4 as above (they share lines), then `git revert` those four, newest
first, then `render`; tried, it gives back exactly the code of version 2. Deleting `data/brawl/lists` and running `render` also takes it off the page. To
take out parts of version 2, take out Street Brawl first:

- Only the step for new heroes: `git revert 0f78d43`. Without it, a hero released mid-patch stops
  all builds.
- Only the newest layout: `git revert 2c9e8ee`.
- Luxury as well: `git revert 0f78d43 2c9e8ee 9e42603`.
- Everything, back to version 1:
  `git revert 0f78d43 2c9e8ee 9e42603 33a9d00 7bdcb71 4ec2c43`.
- The last two take the step for new heroes out too, because the parts share lines in `cli.py`.
  Put it back by hand afterwards: `roster.py`, its test and its lines in `cli.py`.
- The gun, vitality and spirit builds cannot go alone: Luxury uses their code.
- The top of the hero pages, lane healing, the three stages and the new colours came after version 4
  and share lines with it in `page.html`, `render.py` and `cli.py`: undo them before any of the above.

Later commits may touch the same lines, so undo those first. Afterwards run `render`. The builds of
version 1 are the same with or without all of this, so nothing has to be computed again.

**Do not undo the commit that made it run on Windows**, although it touches the same lines of
`render.py` and two tests. With it in place (tried in a copy):

- Version 4: `git revert --no-edit -m 1 -X theirs 72ff3a3`, then `git rm tests/test_worth.py`, then
  `git revert --continue`.
- Street Brawl: the same way, with `-X theirs` for each of the four commits, and
  `git rm tests/test_brawl.py` at `c394f95`.
- Then look at `render.py`: every `read_text()` of `page.html`, `.js` and `.css` needs
  `encoding="utf-8"`, and `write_text` needs `encoding="utf-8", newline="\n"`. In version 2 and 1 it
  is missing at `TEMPLATE.read_text()`. The tests do not notice, but `render` stops.
