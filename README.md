# Deadlock Solved

The best-supported build for every Deadlock hero: item order, what to sell, imbue targets and
ability order, worked out from ranked matches at Oracle and above.

```powershell
py -3.13 -m venv .venv; .venv\Scripts\pip install -e '.[dev]'
.venv\Scripts\deadlock-solved all     # then open site/index.html
```

This is for Windows PowerShell. On Linux and macOS use `python3` and `.venv/bin/`.

Every hero page starts with four buttons: **Solved** (the best-supported build), **Gun**,
**Vitality** and **Spirit** (the best-supported build in which that item type is the biggest).
Below them are the ways players really build the hero.

There is also a part for **Street Brawl**, where you pick from random items instead of shopping: a
ranking of all items for every hero, so you know which of the three to take.

The first run takes about 25 minutes and needs around 7 GB of memory. Later runs only download new
matches. No API key is needed. If you have one from [deadlock-api.com](https://deadlock-api.com),
run `Copy-Item .env.example .env; notepad .env`, write it after `DEADLOCK_API_KEY=` and save.

How the builds are made, and how well they hold up, is on the page under "How it works". The rules
and design are in [CLAUDE.md](CLAUDE.md). Not affiliated with Valve.
