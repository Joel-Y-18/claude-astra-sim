#!/usr/bin/env bash
# Planner-only experiment matrix (maximum link load over N rounds). Resumable:
# finished algorithms are skipped when a case's JSON already holds them.
# Exact-oracle parameters from tune_exact.sh (held-out seed): eps 0.5, sigma 0.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-/home/user/venvs/astra/bin/python}
EXACT=(--exact-eps 0.5 --exact-sigma 0.0)
queue_small() {
  for T in 1024 256; do
    for topo in expander16 expander32; do
      for seed in 0xdeadbeef 0xcafebabe 0x12345678; do
        "$PY" analytic_eval.py --topology "$topo" --tokens "$T" --seed "$seed" --rounds 64 \
          --v55-rounds 16 "${EXACT[@]}" --threads 2
      done
    done
  done
  echo QUEUE_SMALL_DONE
}
queue_large() {
  "$PY" analytic_eval.py --topology expander64 --tokens 1024 --rounds 64 --v55-rounds 16 "${EXACT[@]}" --threads 2
  "$PY" analytic_eval.py --topology expander128 --tokens 256 --rounds 48 --v55-rounds 16 "${EXACT[@]}" --threads 2 --lb-every 2
  # BoardFly: the exact oracle needs 1-3 min per round at 256 nodes, so only the fast
  # oracle runs; the exact oracle evaluates LP dual bounds at its prices (rounds 0/8/16/32).
  # RA-V5.5 step 0.5 from tune_boardfly_eta.sh (held-out seed).
  "$PY" analytic_eval.py --topology boardfly256 --tokens 256 --rounds 32 --algorithms kmb --lb-rounds 0 8 16 32 --threads 3
  "$PY" analytic_eval.py --topology boardfly256 --tokens 256 --algorithms v55 --v55-rounds 16 --eta 0.5
  echo QUEUE_LARGE_DONE
}
queue_small > results_analytic_small.log 2>&1 &
queue_large > results_analytic_large.log 2>&1 &
wait
echo ALL_DONE
