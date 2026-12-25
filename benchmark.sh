#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p local-results
cd local-results
for seed in 12 73 319; do
    python ../threeway/three.py --threads 8 --seed "$seed" --output "$seed.json"
done
python ../threeway/summary.py
