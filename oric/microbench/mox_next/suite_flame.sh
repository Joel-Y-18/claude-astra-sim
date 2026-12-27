#!/bin/bash
# FLAME-1.7B, all layers that have optimum brackets: MoX (fixed, updated) vs MoX-T. 44 calls each.
cd "$(dirname "$0")"
PY=../../../.venv-mox/bin/python
TH=${TH:-4}
for spec in "32 layer_02" "32 layer_06" "32 layer_10" "32 layer_12" "32 layer_14" "32 layer_18" "64 layer_02" "64 layer_06" "64 layer_10" "64 layer_14"; do
  set -- $spec
  $PY xp.py --inst flame:$2 --G $1 --threads $TH --tag _suite --methods mox moxu0.25 moxu1 MT MT:train=hl:plan=hl:name=MThl | tail -5
done
echo SUITE_FLAME_DONE
