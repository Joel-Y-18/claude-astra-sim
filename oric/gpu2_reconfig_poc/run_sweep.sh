#!/usr/bin/env bash
# Correctness gates, then interleaved measurement-matrix trials.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
chmod +x run_container.sh nccl_p2p_patch/build.sh

IMAGE="${POC_IMAGE:-nvcr.io/nvidia/pytorch:23.10-py3@sha256:72d016011185c8e8c82442c87135def044f0f9707f9fd4ec1703a9e403ad4c35}"
SWEEP_ID="${POC_SWEEP_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
RESULTS_ROOT="${POC_RESULTS:-${SCRIPT_DIR}/results}/${SWEEP_ID}"
export POC_RESULTS="${RESULTS_ROOT}"
mkdir -p "${RESULTS_ROOT}"

NPROC="${POC_NPROC:-4}"
WARMUP="${POC_WARMUP:-4}"
MEASURE="${POC_MEASURE:-12}"
TRIALS="${POC_TRIALS:-3}"
SEED="${POC_SEED:-123}"
NUMERIC_STEPS="${POC_NUMERIC_STEPS:-8}"

VARIANTS=(vanilla hook_disabled validate_only alt_0ms alt_1ms alt_5ms alt_10ms)

echo "sweep_id=${SWEEP_ID} results=${RESULTS_ROOT}"

echo "===== correctness: intentional mismatch ====="
set +e
./run_container.sh mismatch \
  --variant alt_0ms \
  --inject-mismatch \
  --warmup-steps 2 \
  --measure-steps 1 \
  --pg-timeout-s 20 \
  --seed "${SEED}" \
  2>&1 | tee "${RESULTS_ROOT}/mismatch_console.txt"
mismatch_rc=${PIPESTATUS[0]}
set -e
if [[ "${mismatch_rc}" -eq 0 ]]; then
  echo "mismatch test expected a non-zero exit" >&2
  exit 1
fi
if ! grep -q "reconfig validation failed" "${RESULTS_ROOT}/mismatch"/error.r*.json 2>/dev/null \
   && ! grep -R -q "reconfig validation failed" "${RESULTS_ROOT}/mismatch" \
   && ! grep -q "reconfig validation failed" "${RESULTS_ROOT}/mismatch_console.txt"; then
  echo "mismatch test did not produce a rank-tagged validation error" >&2
  ls -la "${RESULTS_ROOT}/mismatch" >&2 || true
  exit 1
fi
echo "mismatch failed cleanly as expected (rc=${mismatch_rc})"

echo "===== correctness: late peer (rank 0 sleeps 1s) ====="
RECONFIG_DEBUG_SLEEP_S=1 RECONFIG_DEBUG_SLEEP_RANK=0 \
  ./run_container.sh late_peer \
    --variant validate_only \
    --warmup-steps 1 \
    --measure-steps 1 \
    --pg-timeout-s 20 \
    --seed "${SEED}" \
    2>&1 | tee "${RESULTS_ROOT}/late_peer_console.txt"
echo "late peer succeeded"

echo "===== correctness: timeout invalidates flags (sleep > timeout) ====="
set +e
rm -rf "${RESULTS_ROOT}/timeout_stale"
RECONFIG_DEBUG_SLEEP_S=3 RECONFIG_DEBUG_SLEEP_RANK=0 RECONFIG_DEBUG_SLEEP_MIN_STEP=1 \
  RECONFIG_PEER_TIMEOUT_NS=1500000000 \
  ./run_container.sh timeout_stale \
    --variant validate_only \
    --warmup-steps 1 \
    --measure-steps 1 \
    --pg-timeout-s 30 \
    --seed "${SEED}" \
    2>&1 | tee "${RESULTS_ROOT}/timeout_stale_console.txt"
timeout_rc=${PIPESTATUS[0]}
set -e
if [[ "${timeout_rc}" -eq 0 ]]; then
  echo "timeout test expected a non-zero exit" >&2
  exit 1
fi
if ! grep -q "reconfig validation failed" "${RESULTS_ROOT}/timeout_stale"/error.r*.json 2>/dev/null \
   && ! grep -R -q "reconfig validation failed" "${RESULTS_ROOT}/timeout_stale" \
   && ! grep -q "reconfig validation failed" "${RESULTS_ROOT}/timeout_stale_console.txt"; then
  echo "timeout test did not produce a rank-tagged validation error" >&2
  ls -la "${RESULTS_ROOT}/timeout_stale" >&2 || true
  exit 1
fi
if [[ -s "${RESULTS_ROOT}/timeout_stale/steps.r0.jsonl" ]]; then
  echo "timeout test should not complete measured steps" >&2
  exit 1
fi
if ! grep -q '"err":2' "${RESULTS_ROOT}/timeout_stale"/reconfig.r*.jsonl 2>/dev/null \
   && ! grep -q "err=2" "${RESULTS_ROOT}/timeout_stale_console.txt"; then
  echo "timeout test did not record err=2 / magic clear" >&2
  ls -la "${RESULTS_ROOT}/timeout_stale" >&2 || true
  exit 1
fi
if ! grep -q '"magic_cleared":1' "${RESULTS_ROOT}/timeout_stale"/reconfig.r*.jsonl 2>/dev/null \
   && ! grep -q "magic_cleared=1" "${RESULTS_ROOT}/timeout_stale_console.txt"; then
  echo "timeout test did not clear published flags" >&2
  exit 1
fi
echo "timeout failed cleanly and cleared flags (rc=${timeout_rc})"

echo "===== correctness: numeric vanilla vs hook_disabled ====="
./run_container.sh numeric_vanilla \
  --variant vanilla \
  --deterministic \
  --save-state \
  --warmup-steps 2 \
  --measure-steps "${NUMERIC_STEPS}" \
  --seed "${SEED}"
./run_container.sh numeric_hook_disabled \
  --variant hook_disabled \
  --deterministic \
  --save-state \
  --warmup-steps 2 \
  --measure-steps "${NUMERIC_STEPS}" \
  --seed "${SEED}"

docker run --rm \
  --user "$(id -u):$(id -g)" \
  --entrypoint python \
  --mount type=bind,src="$(cd "${SCRIPT_DIR}/../.." && pwd)",dst=/workspace,readonly \
  --mount type=bind,src="${RESULTS_ROOT}",dst=/results \
  "${IMAGE}" \
  /workspace/oric/gpu2_reconfig_poc/aggregate.py --compare-states \
    /results/numeric_vanilla /results/numeric_hook_disabled \
  | tee "${RESULTS_ROOT}/numeric_compare.json"

echo "===== correctness: numeric hook_disabled vs validate_only ====="
./run_container.sh numeric_validate_only \
  --variant validate_only \
  --deterministic \
  --save-state \
  --warmup-steps 2 \
  --measure-steps "${NUMERIC_STEPS}" \
  --seed "${SEED}"

docker run --rm \
  --user "$(id -u):$(id -g)" \
  --entrypoint python \
  --mount type=bind,src="$(cd "${SCRIPT_DIR}/../.." && pwd)",dst=/workspace,readonly \
  --mount type=bind,src="${RESULTS_ROOT}",dst=/results \
  "${IMAGE}" \
  /workspace/oric/gpu2_reconfig_poc/aggregate.py --compare-states \
    /results/numeric_hook_disabled /results/numeric_validate_only \
  | tee "${RESULTS_ROOT}/numeric_gate_compare.json"

echo "===== measurement matrix (${TRIALS} interleaved trials) ====="
for trial in $(seq 1 "${TRIALS}"); do
  mapfile -t order < <(printf '%s\n' "${VARIANTS[@]}" | shuf)
  echo "trial ${trial} order: ${order[*]}"
  for variant in "${order[@]}"; do
    name="t${trial}_${variant}"
    echo "----- ${name} -----"
    ./run_container.sh "${name}" \
      --variant "${variant}" \
      --warmup-steps "${WARMUP}" \
      --measure-steps "${MEASURE}" \
      --seed "$((SEED + trial * 17))" \
      --bucket-cap-mb 1024
    docker run --rm \
      --user "$(id -u):$(id -g)" \
      --entrypoint python \
      --mount type=bind,src="$(cd "${SCRIPT_DIR}/../.." && pwd)",dst=/workspace,readonly \
      --mount type=bind,src="${RESULTS_ROOT}",dst=/results \
      "${IMAGE}" \
      /workspace/oric/gpu2_reconfig_poc/aggregate.py "/results/${name}" \
      > "${RESULTS_ROOT}/${name}/summary_print.json"
  done
done

python3 - << PY | tee "${RESULTS_ROOT}/sweep_table.txt"
import json, pathlib, collections
root = pathlib.Path("${RESULTS_ROOT}")
rows = collections.defaultdict(list)
for p in sorted(root.glob("t*_*/summary.json")):
    s = json.loads(p.read_text())
    var = s.get("variant") or p.parent.name.split("_", 1)[-1]
    med = (s.get("step_seconds_maxrank") or {}).get("median")
    if med is not None:
        rows[var].append(med)
order = ["vanilla", "hook_disabled", "validate_only", "alt_0ms", "alt_1ms", "alt_5ms", "alt_10ms"]
print(f"{'variant':20} {'n':>3} {'median_of_medians_s':>20} {'spread_s':>12}")
for var in order:
    xs = rows.get(var, [])
    if not xs:
        print(f"{var:20} {'0':>3}")
        continue
    xs = sorted(xs)
    mid = xs[len(xs)//2] if xs and len(xs) % 2 else (0.5 * (xs[len(xs)//2 - 1] + xs[len(xs)//2]) if xs else float("nan"))
    spread = xs[-1] - xs[0]
    print(f"{var:20} {len(xs):3d} {mid:20.6f} {spread:12.6f}")
PY

echo "done. results in ${RESULTS_ROOT}"
