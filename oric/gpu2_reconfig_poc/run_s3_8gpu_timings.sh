#!/usr/bin/env bash
# s3-shape 8-GPU timings: both meshes, vanilla/0ms/8ms, 8 and 16 microbatches.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
chmod +x run_container.sh run_enroot.sh
RUNNER="${POC_RUNNER:-./run_container.sh}"

SWEEP_ID="${POC_SWEEP_ID:-s38mb_$(date -u +%Y%m%dT%H%M%SZ)}"
export POC_RESULTS="${POC_RESULTS:-${SCRIPT_DIR}/results}/${SWEEP_ID}"
mkdir -p "${POC_RESULTS}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT}"
export POC_NPROC="${POC_NPROC:-8}"
MB_LIST="${POC_MICROBATCHES_LIST:-8 16}"

COMMON=(
  --warmup-steps 2
  --measure-steps 4
  --pg-timeout-s 600
  --seed 123
  --bucket-cap-mb 1024
  --d-model 2048 --n-heads 16 --d-ff 8192 --n-layers 16
  --seq-len 1024 --batch-size 8 --vocab 32000
)

echo "sweep_id=${SWEEP_ID} results=${POC_RESULTS} runner=${RUNNER} nproc=${POC_NPROC} mb_list=${MB_LIST}"

MESHES=(
  "tp2_pp2_dp2 2 2 2"
  "tp4_pp2_dp1 4 2 1"
)

for mb in ${MB_LIST}; do
  for mesh in "${MESHES[@]}"; do
    set -- ${mesh}
    name="$1"
    tp="$2"
    pp="$3"
    dp="$4"
    for v in vanilla alt_0ms alt_8ms; do
      tag="${name}_mb${mb}_${v}"
      echo "===== ${tag} tp=${tp} pp=${pp} dp=${dp} microbatches=${mb} ====="
      set +e
      "${RUNNER}" "${tag}" --variant "${v}" --tp "${tp}" --pp "${pp}" --dp "${dp}" \
        --microbatches "${mb}" "${COMMON[@]}"
      rc=$?
      set -e
      echo "rc=${rc} name=${tag}"
      python3 "${SCRIPT_DIR}/aggregate.py" "${POC_RESULTS}/${tag}" \
        | tee "${POC_RESULTS}/${tag}/summary_print.json"
    done
  done
done

python3 - << PY | tee "${POC_RESULTS}/s3_8gpu_mb_table.txt"
import json, pathlib
root = pathlib.Path("${POC_RESULTS}")
print(f"{'run':32} {'median_s':>10} {'mean_s':>10} {'min_s':>10} {'max_s':>10} {'delay_med_ms':>12} {'trans':>6} {'GiB':>8}")
for mb in [8, 16]:
    for mesh in ["tp2_pp2_dp2", "tp4_pp2_dp1"]:
        for var in ["vanilla", "alt_0ms", "alt_8ms"]:
            tag = f"{mesh}_mb{mb}_{var}"
            p = root / tag / "summary.json"
            if not p.exists():
                print(f"{tag:32} {'MISSING':>10}")
                continue
            s = json.loads(p.read_text())
            st = s.get("step_seconds_maxrank") or {}
            d = s.get("delay_achieved_ns") or {}
            dmed = d.get("median")
            dmed_ms = (dmed / 1e6) if dmed is not None else float("nan")
            print(f"{tag:32} {st.get('median', float('nan')):10.4f} {st.get('mean', float('nan')):10.4f} "
                  f"{st.get('min', float('nan')):10.4f} {st.get('max', float('nan')):10.4f} "
                  f"{dmed_ms:12.3f} {s.get('transitions_per_rank_mean', float('nan')):6.1f} "
                  f"{s.get('max_allocated_GiB', float('nan')):8.2f}")
PY

echo "done. results in ${POC_RESULTS}"
