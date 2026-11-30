#!/usr/bin/env bash
# Held-out tuning of RA-V5.5's step on BoardFly (seed 0x0badf00d, 6 rounds).
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-/home/user/venvs/astra/bin/python}
for eta in 0.2 0.5 1.0; do
  "$PY" analytic_eval.py --topology boardfly256 --tokens 256 --seed 0x0badf00d --algorithms v55 \
    --v55-rounds 6 --eta "$eta" --tag "_tune_eta${eta}" > /dev/null
  echo "done eta=$eta"
done
