#!/usr/bin/env bash
# Routing-baselines matrix (analytical). Resumable: finished sections are skipped.
# Expanders/BoardFly reuse V5.5, RA-V5.5 and RA-Steiner from the round-allreduce study.
# Every run is wrapped in a hard timeout so nothing can hang.
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-/home/user/venvs/astra/bin/python}
run() { timeout 2400 "$PY" run_baselines.py "$@" || echo "FAILED_OR_TIMEOUT $*"; }
for T in 1024 256; do
  for topo in expander16 expander32; do
    for seed in 0xdeadbeef 0xcafebabe 0x12345678; do
      run --topology "$topo" --tokens "$T" --seed "$seed" --only baselines static_lp
    done
  done
done
run --topology expander64 --tokens 1024 --only baselines static_lp
# 128 nodes: the K=16 LPs exceed the 40-min cap; K<=8 suffice (the unicast optimum saturates at K=2)
run --topology expander128 --tokens 256 --only baselines static_lp --lp-ks 1 2 4 8
# 64 nodes at T=256 (like-for-like with the 3D torus and the hypercube): everything
run --topology expander64 --tokens 256 --rounds 32 --v55-rounds 16 --eta 1.0
# BoardFly LP: K<=4 only (K=2 already takes ~3 min; the 1M-variable K=16 LP is skipped)
run --topology boardfly256 --tokens 256 --only baselines static_lp --lp-time-limit 600 --lp-ks 1 2 4
# Other families: everything (V5.5/RA-V5.5 only where the tree builder applies; eta=1 held-out).
for topo in torus4x4 torus4x8 torus4x4x4 hypercube64 slimfly50; do
  run --topology "$topo" --tokens 256 --rounds 32 --v55-rounds 16 --eta 1.0
done
# Dragonfly: LP K=4 already takes ~8 min, so K<=4
run --topology dragonfly114 --tokens 256 --rounds 32 --v55-rounds 16 --eta 1.0 --lp-ks 1 2 4
echo MATRIX_DONE
