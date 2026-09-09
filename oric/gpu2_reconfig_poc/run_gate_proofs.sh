#!/usr/bin/env bash
# Gate-proof checks: mismatch, late peer, timeout flag clear, TRACE diary + delay counts.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
chmod +x run_container.sh run_enroot.sh
RUNNER="${POC_RUNNER:-./run_container.sh}"

SWEEP_ID="${POC_SWEEP_ID:-proofs_$(date -u +%Y%m%dT%H%M%SZ)}"
export POC_RESULTS="${POC_RESULTS:-${SCRIPT_DIR}/results}/${SWEEP_ID}"
mkdir -p "${POC_RESULTS}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT}"
SEED="${POC_SEED:-123}"

echo "proofs_id=${SWEEP_ID} results=${POC_RESULTS}"

echo "===== mismatch ====="
set +e
"${RUNNER}" mismatch \
  --variant alt_0ms \
  --inject-mismatch \
  --warmup-steps 2 \
  --measure-steps 1 \
  --pg-timeout-s 20 \
  --seed "${SEED}" \
  2>&1 | tee "${POC_RESULTS}/mismatch_console.txt"
mismatch_rc=${PIPESTATUS[0]}
set -e
if [[ "${mismatch_rc}" -eq 0 ]]; then
  echo "mismatch test expected a non-zero exit" >&2
  exit 1
fi
if ! grep -q "reconfig validation failed" "${POC_RESULTS}/mismatch_console.txt" \
   && ! grep -R -q "reconfig validation failed" "${POC_RESULTS}/mismatch"; then
  echo "mismatch test did not produce a validation error" >&2
  exit 1
fi
echo "mismatch ok rc=${mismatch_rc}"

echo "===== late peer ====="
RECONFIG_DEBUG_SLEEP_S=1 RECONFIG_DEBUG_SLEEP_RANK=0 \
  "${RUNNER}" late_peer \
    --variant validate_only \
    --warmup-steps 1 \
    --measure-steps 1 \
    --pg-timeout-s 20 \
    --seed "${SEED}" \
    2>&1 | tee "${POC_RESULTS}/late_peer_console.txt"
echo "late peer ok"

echo "===== timeout stale flags ====="
set +e
rm -rf "${POC_RESULTS}/timeout_stale"
RECONFIG_DEBUG_SLEEP_S=3 RECONFIG_DEBUG_SLEEP_RANK=0 RECONFIG_DEBUG_SLEEP_MIN_STEP=1 \
  RECONFIG_PEER_TIMEOUT_NS=1500000000 \
  "${RUNNER}" timeout_stale \
    --variant validate_only \
    --warmup-steps 1 \
    --measure-steps 1 \
    --pg-timeout-s 30 \
    --seed "${SEED}" \
    2>&1 | tee "${POC_RESULTS}/timeout_stale_console.txt"
timeout_rc=${PIPESTATUS[0]}
set -e
if [[ "${timeout_rc}" -eq 0 ]]; then
  echo "timeout test expected a non-zero exit" >&2
  exit 1
fi
if [[ -s "${POC_RESULTS}/timeout_stale/steps.r0.jsonl" ]]; then
  echo "timeout test should not complete measured steps" >&2
  exit 1
fi
if ! grep -q '"err":2' "${POC_RESULTS}/timeout_stale"/reconfig.r*.jsonl 2>/dev/null \
   && ! grep -q "err=2" "${POC_RESULTS}/timeout_stale_console.txt"; then
  echo "timeout test did not record err=2" >&2
  ls -la "${POC_RESULTS}/timeout_stale" >&2 || true
  cat "${POC_RESULTS}/timeout_stale"/reconfig.r*.jsonl >&2 || true
  exit 1
fi
if ! grep -q '"magic_cleared":1' "${POC_RESULTS}/timeout_stale"/reconfig.r*.jsonl 2>/dev/null \
   && ! grep -q "magic_cleared=1" "${POC_RESULTS}/timeout_stale_console.txt"; then
  echo "timeout test did not clear published flags" >&2
  exit 1
fi
echo "timeout ok rc=${timeout_rc}"

echo "===== TRACE diary + delay counts (alt_1ms) ====="
RECONFIG_TRACE=1 \
  "${RUNNER}" trace_alt1ms \
    --variant alt_1ms \
    --warmup-steps 1 \
    --measure-steps 2 \
    --pg-timeout-s 60 \
    --seed "${SEED}" \
    2>&1 | tee "${POC_RESULTS}/trace_alt1ms_console.txt"
python3 "${SCRIPT_DIR}/aggregate.py" "${POC_RESULTS}/trace_alt1ms" \
  | tee "${POC_RESULTS}/trace_alt1ms/summary_print.json"

python3 - << PY
import json, pathlib, sys
root = pathlib.Path("${POC_RESULTS}/trace_alt1ms")
step = json.loads((root / "steps.r0.jsonl").read_text().splitlines()[0])
ops = step.get("reconfig_ops") or []
if not ops:
    print("no reconfig_ops in steps.r0.jsonl", file=sys.stderr)
    sys.exit(1)
if not all(int(o.get("wait_done") or 0) == 1 for o in ops):
    print("missing wait_done", file=sys.stderr)
    sys.exit(1)
if not any(int(o.get("before_nccl") or 0) == 1 for o in ops):
    print("no before_nccl=1 (copy not shown after wait)", file=sys.stderr)
    sys.exit(1)
if int(step.get("transitions") or 0) < 1:
    print("expected at least one PP↔DP transition", "got", step.get("transitions"), file=sys.stderr)
    sys.exit(1)
if int(step.get("validations") or 0) < 1:
    print("expected validations > 0", file=sys.stderr)
    sys.exit(1)
ach = step.get("delay_achieved_ns") or []
if not ach:
    print("expected delay_achieved_ns from kernel", file=sys.stderr)
    sys.exit(1)
print("trace ok ops", len(ops), "transitions", step["transitions"], "validations", step["validations"],
      "delay_ns", ach, "states", [o.get("required_name") for o in ops])
PY

echo "done. results in ${POC_RESULTS}"
