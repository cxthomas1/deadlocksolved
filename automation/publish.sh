#!/usr/bin/env bash
# Puts a folder with index.html and share.jpg live: first as a preview, and only if every page of that opens
# without a problem as the real site. Used by the workflows Update and Restore.
set -euo pipefail
folder=$1
site=https://deadlocksolved.pages.dev/
[ -n "${CLOUDFLARE_API_TOKEN:-}" ] || { echo "the secret CLOUDFLARE_API_TOKEN is missing"; exit 1; }
[ "$(ls -A "$folder" | tr '\n' ' ')" = "index.html share.jpg " ] ||
  { echo "$folder must hold index.html and share.jpg and nothing else"; exit 1; }

upload() { npx --yes wrangler@4.177.0 pages deploy "$folder" --project-name deadlocksolved --branch "$1" --commit-dirty=true; }
# Cloudflare takes a few seconds to switch.
arrived() {
  for _ in $(seq 30); do
    [ "$(curl -fsS "$1" | sha256sum)" = "$(sha256sum < "$folder/index.html")" ] &&
      [ "$(curl -fsS "$1share.jpg" | sha256sum)" = "$(sha256sum < "$folder/share.jpg")" ] && return 0
    sleep 5
  done
  echo "$1 does not show the new page"; return 1
}

npm install --no-save --no-audit --no-fund playwright@1.66.1
npx playwright install --with-deps chromium

upload preview | tee preview.txt
preview=$(grep -oE 'https://[0-9a-f]+\.deadlocksolved\.pages\.dev' preview.txt | head -1)
[ -n "$preview" ] || { echo "Cloudflare named no preview address"; exit 1; }
arrived "$preview/"
node automation/open_pages.cjs "$preview/"

upload main
arrived "$site"
node automation/open_pages.cjs "$site"
