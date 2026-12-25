# Deadlock Solved

## Goal

For every playable Deadlock hero, show the best-supported build: starting items, item order, what
to sell or replace, imbue targets, and ability unlock and upgrade order. Where a hero is played in
distinct styles (gun, spirit, ...), show each one separately. Say how sure we are, and say "not
enough data" instead of guessing.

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

## Commands

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'   # once
.venv/bin/deadlock-solved all      # fetch + build + render -> site/index.html
.venv/bin/deadlock-solved fetch    # only pull new matches (resumes where it stopped)
.venv/bin/deadlock-solved build    # only recompute builds from downloaded matches
.venv/bin/deadlock-solved render   # only rebuild the page from data/builds/
.venv/bin/python -m pytest -q      # tests (made-up games with known answers, tests/world.py)
.venv/bin/ruff check . && .venv/bin/ruff format .
```

A full run takes about 15 minutes the first time (8 of them downloading). No key is needed. With `DEADLOCK_API_KEY` in `.env` the hourly budget is 8 times larger.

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
| `model.py` | loads matches, win-probability model, state at every purchase -> `data/work/` |
| `hero.py` | one hero's games: item index, prices paid, ownership times |
| `effects.py` | adjusted item effects, same-player split, shrinkage |
| `styles.py` | finds and names a hero's distinct styles |
| `path.py` | grows one coherent, affordable purchase order per style |
| `skills.py` | ability order, imbue targets, starting items, sales, enemy triggers |
| `build.py` | runs all heroes in parallel, validates on held-out games -> `data/builds/*.json` |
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

An item's number means "buying it now, against other buys at that price". For an item everybody
ends up owning, that is about timing, not about whether the item is good. Say so where it is shown.

Never rank by raw win rate: it mostly measures who was already ahead.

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
