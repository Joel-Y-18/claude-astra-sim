#!/bin/bash
# Scale and degree: 128-1024 GPUs, degree 8 / 16 / 64. MoX (C port) exists only up to 128 nodes.
# MT = reference planner (all-pairs price tables), MThl = kernel-shaped planner (link costs + hop
# distances), flat = one uniform cost table, MTg = MT with the flat-table guard.
cd "$(dirname "$0")"
PY=../../../.venv-mox/bin/python
TH=${TH:-4}
run() { echo "== $*"; $PY xp.py --threads $TH --tag _scale "$@" | tail -7; }
A="MT MT:train=hl:plan=hl:name=MThl MT:R=1:name=flat MT:guard=1:name=MTg"
for gr in rr128d16 hgx128; do
  run --inst isca:qwen3-30b-swe:3 --G 128 --T 2048 --calls 8 --graph $gr --methods mox moxu0.25 $A
  run --inst isca:deepseek-r1:3 --G 128 --T 512 --graph $gr --methods mox moxu0.25 $A
  run --inst uniform:E=512:K=8 --G 128 --T 1024 --calls 6 --graph $gr --methods mox moxu0.25 $A
done
run --inst uniform:E=512:K=8 --G 128 --T 1024 --calls 6 --graph expander128 --methods mox moxu0.25 $A
for gr in rr256d16 hgx256; do
  run --inst isca:deepseek-r1:3 --G 256 --T 512 --graph $gr --methods $A
  run --inst uniform:E=1024:K=8 --G 256 --T 1024 --calls 4 --graph $gr --methods $A
done
B="MT:train=hl:plan=hl:name=MThl MT:train=hl:plan=hl:R=1:name=flat MT:train=hl:plan=hl:guard=1:name=MTg"
run --inst uniform:E=2048:K=8 --G 512 --T 1024 --calls 4 --graph hgx512 --methods $B
run --inst uniform:E=4096:K=8 --G 1024 --T 1024 --calls 3 --graph hgx1024 --methods $B
run --inst uniform:E=4096:K=8 --G 1024 --T 1024 --calls 3 --graph rr1024d16 --methods $B
echo SUITE_SCALE_DONE
