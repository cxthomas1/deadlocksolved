# Deadlock Solved

The best-supported build for every Deadlock hero: item order, what to sell, imbue targets and
ability order, worked out from ranked matches at Oracle and above.

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/deadlock-solved all        # then open site/index.html
```

The first run takes about 15 minutes and needs around 6 GB of memory. Later runs only download new
matches. No API key is needed. If you have one from [deadlock-api.com](https://deadlock-api.com),
put `DEADLOCK_API_KEY=...` in a file called `.env`.

How the builds are made, and how well they hold up, is on the page under "How it works". The rules
and design are in [CLAUDE.md](CLAUDE.md). Not affiliated with Valve.
