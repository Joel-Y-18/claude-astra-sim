#!/usr/bin/env bash
# gpu2 local check: TP allreduce is labeled TP (not DP), DP allreduce stays DP.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
chmod +x run_container.sh
RUNNER="${POC_RUNNER:-./run_container.sh}"

SWEEP_ID="${POC_SWEEP_ID:-tpdp_$(date -u +%Y%m%dT%H%M%SZ)}"
export POC_RESULTS="${POC_RESULTS:-${SCRIPT_DIR}/results}/${SWEEP_ID}"
mkdir -p "${POC_RESULTS}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT}"

SMALL=(
  --warmup-steps 1
  --measure-steps 1
  --microbatches 2
  --pg-timeout-s 120
  --seed 123
  --d-model 256 --n-heads 4 --d-ff 512 --n-layers 4
  --seq-len 64 --batch-size 8 --vocab 128
  --variant alt_0ms
)

echo "sweep_id=${SWEEP_ID} results=${POC_RESULTS}"

echo "===== TP=2 PP=2 DP=1 ====="
set +e
"${RUNNER}" tp2_pp2_dp1 --tp 2 --pp 2 --dp 1 "${SMALL[@]}"
tp_rc=$?
set -e
echo "rc=${tp_rc} name=tp2_pp2_dp1"
if [[ "${tp_rc}" -ne 0 ]]; then
  echo "TP=2 run failed" >&2
  exit 1
fi

echo "===== TP=1 PP=2 DP=2 ====="
set +e
"${RUNNER}" tp1_pp2_dp2 --tp 1 --pp 2 --dp 2 "${SMALL[@]}"
dp_rc=$?
set -e
echo "rc=${dp_rc} name=tp1_pp2_dp2"
if [[ "${dp_rc}" -ne 0 ]]; then
  echo "TP=1 DP=2 run failed" >&2
  exit 1
fi

python3 - << PY
import json, pathlib, sys
from collections import Counter

root = pathlib.Path("${POC_RESULTS}")

def compress(names):
    out = []
    for n in names:
        if not out or out[-1][0] != n:
            out.append([n, 1])
        else:
            out[-1][1] += 1
    return " ".join(f"{n}x{c}" if c > 1 else n for n, c in out)

def load_step(run):
    p = root / run / "steps.r0.jsonl"
    if not p.exists():
        print(f"missing {p}", file=sys.stderr)
        sys.exit(1)
    step = json.loads(p.read_text().splitlines()[0])
    ops = step.get("reconfig_ops") or []
    names = [o.get("required_name") for o in ops]
    return step, names, Counter(names)

errors = []

step, names, counts = load_step("tp2_pp2_dp1")
print("TP=2 PP=2 DP=1 step", step.get("step"), "trans", step.get("transitions"), "counts", dict(counts))
print("  compressed", compress(names))
if counts.get("TP", 0) < 1:
    errors.append("TP=2 run has no TP-labeled ops")
if counts.get("PP", 0) < 1:
    errors.append("TP=2 run has no PP-labeled ops")
if counts.get("DP", 0):
    errors.append(f"TP=2 DP=1 run must not label TP allreduce as DP, got DP={counts['DP']}")
# TP -> PP -> TP on the first measured step (rank 0 is PP front: TP then PP).
if "TP" in names and "PP" in names:
    i_tp = names.index("TP")
    i_pp = names.index("PP")
    if i_pp < i_tp:
        errors.append("TP=2 rank0 expected TP ops before PP")

step, names, counts = load_step("tp1_pp2_dp2")
print("TP=1 PP=2 DP=2 step", step.get("step"), "trans", step.get("transitions"), "counts", dict(counts))
print("  compressed", compress(names))
if counts.get("DP", 0) < 1:
    errors.append("TP=1 DP=2 run has no DP-labeled ops")
if counts.get("PP", 0) < 1:
    errors.append("TP=1 DP=2 run has no PP-labeled ops")
if counts.get("TP", 0):
    errors.append(f"TP=1 run must not emit TP, got TP={counts['TP']}")

prov = json.loads((root / "tp2_pp2_dp1" / "provenance.r0.json").read_text())
env = prov.get("env") or {}
print("mesh env TP", env.get("RECONFIG_TP_GROUPS"), "DP", env.get("RECONFIG_DP_GROUPS"), "PP", env.get("RECONFIG_PP_GROUPS"))

if errors:
    print("FAIL:", *errors, sep="\n  ", file=sys.stderr)
    sys.exit(1)
print("classify ok")
PY

echo "done. results in ${POC_RESULTS}"
