# The automatic update

GitHub runs the same command as a person would, `deadlock-solved all`, and puts the page on
Cloudflare. No computer of ours and no AI is needed. Nothing in `src/` knows about this folder.

## What happens

Every day at 9:23 UTC `.github/workflows/update.yml` starts:

1. `due.py` compares the live page with the newest balance patch. A new page is due a week after the
   last one, a day after a patch, and once more three days after it.
2. New matches are downloaded and saved, also on days without a new page.
3. If a page is due: `all`, then "Worth trying" (`worth_trying.sh`; the page is whole without it).
4. `check_page.py` looks for anything missing, old, mixed or odd. `open_pages.cjs` opens every page
   in a browser. If either finds something, it ends here and the live page stays as it is.
5. The page and its numbers are saved as a release. `publish.sh` uploads a preview, opens every page
   of it, and only then replaces the live page.

If a run on `main` fails, an issue is opened. A run that never starts tells nobody: look at the date on the page.

## Switching it on and off

- It publishes only if the repository variable `PUBLISH` is `yes` (Settings, Secrets and variables,
  Actions, Variables). Anything else: it makes the pages, but keeps them to itself.
- It needs the secrets `CLOUDFLARE_API_TOKEN` (permission: Account, Cloudflare Pages, Edit) and
  `CLOUDFLARE_ACCOUNT_ID`. `DEADLOCK_API_KEY` is optional and makes downloads faster.
- **By hand:** Actions, Update, Run workflow. "Only try it" is on unless you switch it off.
- **To put an old page back:** Actions, Restore, with the name of a release.
- The repository must be public: private ones get computers with too little memory (8 GB).

## If it fails

- **A post's date looks odd** (`due.py`): find out when the patch really went live and start Update by
  hand with that time as `patch_start`. Do so each time until the next patch.
- **A download failed:** usually the API was busy. The next day tries again.
- **"The game's rules seem to have changed":** the code has to be changed first, see `roster.py`.
- **A build is missing:** open the run and look for `this time without` in "Make all builds".
- **No Worth trying:** new items or heroes must be written into `simulation/effects/` first.
- **Out of memory:** it grows by 0.3 GB a day since the patch and ends at 16 GB, after about 7 weeks.
