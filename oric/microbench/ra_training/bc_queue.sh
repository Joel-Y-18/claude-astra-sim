#!/bin/bash
# Full B/C comparison queue (sequential, 4 threads). Each stage commits and pushes its results.
set -u
cd "$(dirname "$0")"
PY=/home/user/venvs/astra/bin/python
REPO=/home/user/joel-y-18/claude-astra-sim
C_ARGS=(--beta 1 --sigma 0.05)
commit() {
  git -C "$REPO" add oric/microbench/ra_training/results >/dev/null 2>&1
  git -C "$REPO" commit -q -m "ra_training: checkpoint B/C comparison results ($1)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_019tYA23qMDPoLtNxuz9CuR3" >/dev/null 2>&1
  for i in 1 2 3 4; do git -C "$REPO" -c push.negotiate=true push -q >/dev/null 2>&1 && break || sleep $((2**i)); done
  echo "== committed: $1"
}
stage() { local name=$1 limit=$2; shift 2; echo "== stage $name"; timeout "$limit" "$PY" "$@" 2>&1 | grep -E "done in|optimum in|Traceback|Error|_DONE"; commit "$name"; }
stage flame_G32  1800 bc_rounds.py --dataset flame --gpus 32 "${C_ARGS[@]}"
stage isca_G64   3600 bc_rounds.py --dataset isca --gpus 64 --layers 3 13 33 60 "${C_ARGS[@]}"
stage calib_flame 2400 calib_flame.py
stage flame_G64  3600 bc_rounds.py --dataset flame --gpus 64 --layers layer_02 layer_06 layer_10 layer_14 "${C_ARGS[@]}"
stage isca_G128  4200 bc_rounds.py --dataset isca --gpus 128 --layers 3 60 "${C_ARGS[@]}"
stage calib_isca_G128 2400 calib_isca.py --gpus 128 --layers 3 --rounds 32 --lb-every 4
echo BC_QUEUE_DONE
