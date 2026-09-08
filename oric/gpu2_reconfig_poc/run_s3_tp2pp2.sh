#!/usr/bin/env bash
# 4-GPU TP=2 PP=2 DP=1 s3 timings with multiple microbatches: vanilla / 0ms / 8ms.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
chmod +x run_container.sh run_enroot.sh
RUNNER="${POC_RUNNER:-./run_container.sh}"

SWEEP_ID="${POC_SWEEP_ID:-tp2pp2_$(date -u +%Y%m%dT%H%M%SZ)}"
export POC_RESULTS="${POC_RESULTS:-${SCRIPT_DIR}/results}/${SWEEP_ID}"
mkdir -p "${POC_RESULTS}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT}"
MB="${POC_MICROBATCHES:-8}"

COMMON=(
  --tp 2 --pp 2 --dp 1
  --microbatches "${MB}"
  --warmup-steps 2
  --measure-steps 4
  --pg-timeout-s 600
  --seed 123
  --bucket-cap-mb 1024
  --d-model 2048 --n-heads 16 --d-ff 8192 --n-layers 16
  --seq-len 1024 --batch-size 8 --vocab 32000
)

echo "sweep_id=${SWEEP_ID} results=${POC_RESULTS} runner=${RUNNER} microbatches=${MB}"

for v in vanilla alt_0ms alt_8ms; do
  echo "===== ${v} ====="
  set +e
  "${RUNNER}" "tp2pp2_${v}" --variant "${v}" "${COMMON[@]}"
  rc=$?
  set -e
  echo "rc=${rc} name=tp2pp2_${v}"
  python3 "${SCRIPT_DIR}/aggregate.py" "${POC_RESULTS}/tp2pp2_${v}" \
    | tee "${POC_RESULTS}/tp2pp2_${v}/summary_print.json"
done

python3 - << PY | tee "${POC_RESULTS}/tp2pp2_table.txt"
import json, pathlib
root = pathlib.Path("${POC_RESULTS}")
print(f"{'variant':12} {'median_s':>10} {'mean_s':>10} {'min_s':>10} {'max_s':>10} {'delay_med_ms':>12} {'GiB':>8}")
for var in ["vanilla", "alt_0ms", "alt_8ms"]:
    p = root / f"tp2pp2_{var}" / "summary.json"
    if not p.exists():
        print(f"{var:12} {'MISSING':>10}")
        continue
    s = json.loads(p.read_text())
    st = s.get("step_seconds_maxrank") or {}
    d = s.get("delay_achieved_ns") or {}
    dmed = d.get("median")
    dmed_ms = (dmed / 1e6) if dmed is not None else float("nan")
    print(f"{var:12} {st.get('median', float('nan')):10.4f} {st.get('mean', float('nan')):10.4f} "
          f"{st.get('min', float('nan')):10.4f} {st.get('max', float('nan')):10.4f} "
          f"{dmed_ms:12.3f} {s.get('max_allocated_GiB', float('nan')):8.2f}")
PY

echo "done. results in ${POC_RESULTS}"
