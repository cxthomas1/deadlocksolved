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
.venv/bin/python -m pytest -q      # tests
.venv/bin/ruff check . && .venv/bin/ruff format .
```

No key is needed. With `DEADLOCK_API_KEY` in `.env` the hourly budget is 8 times larger.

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
| `model.py` | loads matches, win-probability model, state at every purchase |
| `effects.py` | adjusted item effects, match-clustered errors, shrinkage, validity tests |
| `styles.py` | splits a hero into distinct styles |
| `path.py` | builds one coherent, affordable purchase order per style |
| `skills.py` | ability order, imbue targets, starting items, sales |
| `build.py` | runs the analysis per hero -> `data/builds/*.json` |
| `render.py` | `site/index.html`, one self-contained page |

Everything under `data/` can be rebuilt. Parallel workers and subagents must use
`config.make_client()`, which gives them all the same rate limiter.

## Method

Adoption is the backbone and win effect is the modifier. True item effects are around half a point
of win rate, so ranking by effect alone picks noise and drops items every strong player buys.

1. **Win probability.** Logistic model of the match state (time, soul lead, item-value lead,
   objectives, both drafts, player ranks), cross-fitted by match. It never sees which items were
   bought.
2. **Item effect.** A purchase is compared with other purchases of the same price by the same hero,
   at about the same time and win probability, by players who did not already own the item. Errors
   are clustered by player account, then hero estimates are shrunk toward the item's all-hero value.
3. **Styles.** Players are grouped by what their first ~13k souls bought. A split is kept only if
   it is stable, big enough and really buys different things.
4. **Path.** At each step, look at real players of that style holding nearly the same items at the
   same spend, and see what they bought next. The adjusted effect breaks close calls. Every step is
   checked by `economy.py`.
5. **Validity.** Placebo test, split-half agreement, agreement with the API's own item WPA, and a
   held-out test of the final builds. Results are shown on the page, good or bad.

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
- **Game length is an outcome.** Never filter or adjust by final duration or final net worth.

## Conventions

- Keep code simple and typed where it helps. Test rules and statistics on synthetic data with a
  known answer.
- Numbers on the page come with a sample size and an interval, or they are not shown.
