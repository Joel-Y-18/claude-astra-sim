#!/usr/bin/env bash
# s3 shape across vanilla / hook_disabled / gate / delay variants.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
chmod +x run_container.sh

SWEEP_ID="${POC_SWEEP_ID:-s3var_$(date -u +%Y%m%dT%H%M%SZ)}"
export POC_RESULTS="${POC_RESULTS:-${SCRIPT_DIR}/results}/${SWEEP_ID}"
mkdir -p "${POC_RESULTS}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT}"

COMMON=(
  --warmup-steps 2
  --measure-steps 4
  --pg-timeout-s 600
  --seed 123
  --bucket-cap-mb 1024
  --d-model 2048 --n-heads 16 --d-ff 8192 --n-layers 16
  --seq-len 1024 --batch-size 8 --vocab 32000
)

run_one() {
  local name="$1"
  shift
  echo "===== ${name} ====="
  echo "args: $*"
  set +e
  ./run_container.sh "${name}" "$@"
  local rc=$?
  echo "rc=${rc} name=${name}"
  python3 "${SCRIPT_DIR}/aggregate.py" "${POC_RESULTS}/${name}" \
    | tee "${POC_RESULTS}/${name}/summary_print.json"
  echo "${name} ${rc}" >> "${POC_RESULTS}/run_log.txt"
  return 0
}

echo "sweep_id=${SWEEP_ID} results=${POC_RESULTS}"
echo "s3: d=2048 heads=16 ff=8192 L=16 seq=1024 b=8 vocab=32000"

VARIANTS=(vanilla hook_disabled validate_only alt_0ms alt_1ms alt_5ms alt_8ms alt_10ms)
for v in "${VARIANTS[@]}"; do
  run_one "s3_${v}" --variant "${v}" "${COMMON[@]}"
done

python3 - << PY | tee "${POC_RESULTS}/s3_variant_table.txt"
import json, pathlib
root = pathlib.Path("${POC_RESULTS}")
order = ["vanilla", "hook_disabled", "validate_only", "alt_0ms", "alt_1ms", "alt_5ms", "alt_8ms", "alt_10ms"]
print(f"{'variant':16} {'median_s':>10} {'mean_s':>10} {'min_s':>10} {'max_s':>10} {'delay_med_ms':>12} {'GiB':>8}")
by_var = {}
for p in root.glob("*/summary.json"):
    s = json.loads(p.read_text())
    by_var[s.get("variant") or p.parent.name] = s
for var in order:
    s = by_var.get(var)
    if not s:
        print(f"{var:16} {'MISSING':>10}")
        continue
    st = s.get("step_seconds_maxrank") or {}
    d = s.get("delay_achieved_ns") or {}
    dmed = d.get("median")
    dmed_ms = (dmed / 1e6) if dmed is not None else float("nan")
    print(f"{var:16} {st.get('median', float('nan')):10.4f} {st.get('mean', float('nan')):10.4f} "
          f"{st.get('min', float('nan')):10.4f} {st.get('max', float('nan')):10.4f} "
          f"{dmed_ms:12.3f} {s.get('max_allocated_GiB', float('nan')):8.2f}")
PY

echo "done. results in ${POC_RESULTS}"
