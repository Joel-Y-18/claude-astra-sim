#!/bin/bash
# Batch-size sweep: how small can a call be before the pool stops paying?
cd "$(dirname "$0")"
PY=../../../.venv-mox/bin/python
TH=${TH:-4}
M="mox moxu0.25 MT MT:hist=4:name=MT_h4 MT:R=1:name=flat MT:guard=1:name=MTg"
run() { echo "== $*"; $PY xp.py --threads $TH --tag _tsweep "$@" --methods $M | tail -7; }
for T in 256 512 1024 2048; do run --inst flame:layer_10 --G 64 --T $T --calls 24; done
for T in 256 512 1024; do run --inst isca:qwen3-30b-swe:3 --G 64 --T $T --calls 16; done
echo SUITE_TSWEEP_DONE
