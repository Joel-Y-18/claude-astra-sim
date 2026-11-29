#!/usr/bin/env bash
# Full experiment matrix for the round-allreduce report (resumable).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-/home/user/venvs/astra/bin/python}"
WORK="${WORK:?set WORK to a scratch directory for temporary traces}"
COMMON=(--eta 1.0 --eps 1.0 --sigma 0.25 --jobs "${JOBS:-3}" --workdir "$WORK")

# A. Main matrix: recorded traffic, top-8, inference and training-size batches.
"$PY" run_ra_eval.py "${COMMON[@]}" --sizes 16 32 --tokens 64 256 1024 --top-k 8 \
  --v55-rounds 1 2 3 4 6 8 12 16 --steiner-rounds 0 1 2 4 8 16 32 \
  --total-rounds 1 4 16 --dispatch-rounds 0 4 16 --output results/main

# B. Full training batch (5,120 tokens/GPU), reduced round grid.
"$PY" run_ra_eval.py "${COMMON[@]}" --sizes 16 32 --tokens 5120 --top-k 8 \
  --v55-rounds 1 2 4 8 --steiner-rounds 0 4 16 \
  --total-rounds 4 --dispatch-rounds 0 --output results/main

# C. Larger top-k on recorded traffic.
"$PY" run_ra_eval.py "${COMMON[@]}" --sizes 16 32 --tokens 256 1024 --top-k 10 12 \
  --v55-rounds 1 2 4 8 --steiner-rounds 0 4 16 \
  --total-rounds 4 --dispatch-rounds 0 --output results/topk

# D. Uniform-traffic control (the distribution V5.5's costs were trained on).
"$PY" run_ra_eval.py "${COMMON[@]}" --sizes 16 32 --tokens 256 1024 --top-k 8 --traffic uniform \
  --v55-rounds 1 2 4 8 --steiner-rounds 0 4 16 \
  --total-rounds 4 --dispatch-rounds 0 --output results/uniform
echo ALL_DONE
