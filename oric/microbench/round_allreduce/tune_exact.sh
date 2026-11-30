#!/usr/bin/env bash
# Held-out tuning of the exact-oracle RA-Steiner (seed 0x0badf00d, never used for evaluation).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-/home/user/venvs/astra/bin/python}
for topo in expander16 expander32; do
  for eps in 0.5 1.0 2.0; do
    for sigma in 0.0 0.25; do
      "$PY" analytic_eval.py --topology "$topo" --tokens 256 --seed 0x0badf00d --rounds 32 \
        --algorithms exact --exact-eps "$eps" --exact-sigma "$sigma" --lb-every 0 \
        --tag "_tune_e${eps}_s${sigma}" > /dev/null
      echo "done $topo eps=$eps sigma=$sigma"
    done
  done
done
