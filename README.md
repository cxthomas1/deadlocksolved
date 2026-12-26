# Deadlock Solved

The best-supported build for every Deadlock hero: item order, what to sell, imbue targets and
ability order, worked out from ranked matches at Oracle and above.

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/deadlock-solved all        # then open site/index.html
```

Every hero page starts with four buttons: **Solved** (the best-supported build), **Gun**,
**Vitality** and **Spirit** (the best-supported build in which that item type is the biggest).
Below them are the ways players really build the hero.

There is also a part for **Street Brawl**, where you pick from random items instead of shopping: a
ranking of all items for every hero, so you know which of the three to take.

The first run takes about 25 minutes and needs around 7 GB of memory. Later runs only download new
matches. No API key is needed. If you have one from [deadlock-api.com](https://deadlock-api.com),
put `DEADLOCK_API_KEY=...` in a file called `.env`.

How the builds are made, and how well they hold up, is on the page under "How it works". The rules
and design are in [CLAUDE.md](CLAUDE.md). Not affiliated with Valve.
