#!/bin/bash
# Real inference traces at 64 and 128 GPUs (degree 8), several layers, plus the paper-style
# control (every token's experts redrawn independently from its source's counts: no co-selection)
# and uniform traffic. MoX fixed / updated vs MoX-T (with and without the flat-table guard).
cd "$(dirname "$0")"
PY=../../../.venv-mox/bin/python
TH=${TH:-4}
M="mox moxu0.25 moxu1 MT MT:train=hl:plan=hl:name=MThl MT:R=1:name=flat MT:guard=1:name=MTg"
run() { echo "== $*"; $PY xp.py --threads $TH --tag _suite "$@" --methods $M | tail -7; }
for L in 1 3 5 7; do run --inst isca:qwen3-30b-swe:$L --G 64 --T 2048 --calls 12; done
for L in 0 3 7; do run --inst isca:deepseek-r1:$L --G 64 --T 1024; done
run --inst isca:qwen3-30b-swe:3:resample=1 --G 64 --T 2048 --calls 8
run --inst isca:deepseek-r1:3:resample=1 --G 64 --T 1024
run --inst flame:layer_10:resample=1 --G 64 --calls 12
for L in 3 7; do run --inst isca:qwen3-30b-swe:$L --G 128 --T 2048 --calls 8 --graph expander128; done
run --inst isca:deepseek-r1:3 --G 128 --T 512 --graph expander128
for G in 16 32 64; do run --inst uniform:E=$((4*G)):K=8 --G $G --T 1024 --calls 8; done
for G in 16 32; do run --inst uniform:E=$((4*G)):K=8 --G $G --T 5120 --calls 6; done
echo SUITE_TRACES_DONE
