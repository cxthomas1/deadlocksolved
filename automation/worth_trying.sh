#!/usr/bin/env bash
# "Worth trying" for the builds that were just made: the steps from simulation/README.md.
# Run from the project folder. If it stops, the page simply goes without that part.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
heroes=$(cd data/builds && ls | sed -n 's/^\([0-9]\+\)\.json$/\1/p')
mkdir -p data/simulation
for pair in "0 1" "2 3" "4 5"; do # two at a time: each needs its own share of memory
  read -r a b <<<"$pair"
  python simulation/values.py part "$a" & first=$!
  python simulation/values.py part "$b" & second=$!
  wait "$first"; wait "$second"
done
for split in 1 2; do
  export SPLIT=$split
  python simulation/values.py fit
  python simulation/swarm.py few $heroes
  python simulation/followers.py few $heroes
done
unset SPLIT # else the next steps look in the wrong folder
python simulation/swarm.py agreed $heroes
python simulation/ideas.py
