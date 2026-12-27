#!/bin/bash
# Other topologies, uniform traffic (4 experts per node, top-8) and DeepSeek-R1 on BoardFly.
# lb=1 adds the certified LP bound (exact oracle) to every call; "flat" = one uniform cost table.
cd "$(dirname "$0")"
PY=../../../.venv-mox/bin/python
TH=${TH:-4}
run() { echo "== $*"; $PY xp.py --threads $TH --tag _topo "$@" | tail -6; }
for spec in "slimfly50 50 1024" "dragonfly114 114 1024" "exp64d16 64 1024"; do
  set -- $spec
  run --inst uniform:E=$((4*$2)):K=8 --G $2 --T $3 --calls 5 --graph $1 --methods mox moxu0.25 MT:lb=1:name=MT MT:R=1:name=flat MT:guard=1:name=MTg
done
for spec in "torus4x4 16 1024" "torus4x8 32 1024" "torus4x4x4 64 1024" "hypercube64 64 1024"; do
  set -- $spec
  run --inst uniform:E=$((4*$2)):K=8 --G $2 --T $3 --calls 5 --graph $1 --methods MT:lb=1:name=MT MT:R=1:name=flat MT:guard=1:name=MTg
done
run --inst uniform:E=1024:K=8 --G 256 --T 256 --calls 5 --graph boardfly256 --methods MT:lb=1:name=MT MT:R=1:name=flat MT:guard=1:name=MTg MT:split=0:stride=1:name=MT_full
run --inst isca:deepseek-r1:3 --G 256 --T 512 --graph boardfly256 --methods MT:name=MT MT:R=1:name=flat MT:guard=1:name=MTg
echo SUITE_TOPO_DONE
