#!/usr/bin/env bash
# Size ladder: grow until ~half of 32 GiB HBM and step time in ~0.2s–few seconds.
# Survives SSH drop when launched from tmux (see session gpu2-scale).
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
chmod +x run_container.sh

SWEEP_ID="${POC_SWEEP_ID:-scale_$(date -u +%Y%m%dT%H%M%SZ)}"
export POC_RESULTS="${POC_RESULTS:-${SCRIPT_DIR}/results}/${SWEEP_ID}"
mkdir -p "${POC_RESULTS}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_DEBUG_SUBSYS="${NCCL_DEBUG_SUBSYS:-INIT}"

COMMON=(--warmup-steps 2 --measure-steps 4 --pg-timeout-s 600 --seed 123 --bucket-cap-mb 1024)

run_one() {
  local name="$1"
  shift
  echo "===== ${name} ====="
  echo "args: $*"
  set +e
  ./run_container.sh "${name}" "$@"
  local rc=$?
  set -e
  echo "rc=${rc} name=${name}"
  python3 "${SCRIPT_DIR}/aggregate.py" "${POC_RESULTS}/${name}" \
    | tee "${POC_RESULTS}/${name}/summary_print.json" || true
  return "${rc}"
}

echo "scale_id=${SWEEP_ID} results=${POC_RESULTS} NCCL_DEBUG=${NCCL_DEBUG}"

# s1: ~100M-class activations, should be hundreds of ms
run_one s1_hook --variant hook_disabled "${COMMON[@]}" \
  --d-model 768 --n-heads 12 --d-ff 3072 --n-layers 8 \
  --seq-len 512 --batch-size 16 --vocab 8192 || true

# s2: jump weights + seq
run_one s2_hook --variant hook_disabled "${COMMON[@]}" \
  --d-model 1536 --n-heads 16 --d-ff 6144 --n-layers 12 \
  --seq-len 1024 --batch-size 8 --vocab 32000 || true

# s3: target neighborhood for half-HBM
run_one s3_hook --variant hook_disabled "${COMMON[@]}" \
  --d-model 2048 --n-heads 16 --d-ff 8192 --n-layers 16 \
  --seq-len 1024 --batch-size 8 --vocab 32000 || true

# s4: more tokens if s3 fit
if [[ -f "${POC_RESULTS}/s3_hook/steps.r0.jsonl ]]; then
  run_one s4_hook --variant hook_disabled "${COMMON[@]}" \
    --d-model 2048 --n-heads 16 --d-ff 8192 --n-layers 16 \
    --seq-len 1024 --batch-size 16 --vocab 32000 || true
fi

# Gate-on compare on the largest successful hook run.
COMPARE=""
for cand in s4_hook s3_hook s2_hook s1_hook; do
  if [[ -f "${POC_RESULTS}/${cand}/steps.r0.jsonl ]]; then
    COMPARE="${cand}"
    break
  fi
done

if [[ -n "${COMPARE}" ]]; then
  echo "===== validate_only on ${COMPARE} shape ====="
  case "${COMPARE}" in
    s4_hook)
      run_one s4_validate --variant validate_only "${COMMON[@]}" \
        --d-model 2048 --n-heads 16 --d-ff 8192 --n-layers 16 \
        --seq-len 1024 --batch-size 16 --vocab 32000 || true
      ;;
    s3_hook)
      run_one s3_validate --variant validate_only "${COMMON[@]}" \
        --d-model 2048 --n-heads 16 --d-ff 8192 --n-layers 16 \
        --seq-len 1024 --batch-size 8 --vocab 32000 || true
      ;;
    s2_hook)
      run_one s2_validate --variant validate_only "${COMMON[@]}" \
        --d-model 1536 --n-heads 16 --d-ff 6144 --n-layers 12 \
        --seq-len 1024 --batch-size 8 --vocab 32000 || true
      ;;
    s1_hook)
      run_one s1_validate --variant validate_only "${COMMON[@]}" \
        --d-model 768 --n-heads 12 --d-ff 3072 --n-layers 8 \
        --seq-len 512 --batch-size 16 --vocab 8192 || true
      ;;
  esac
fi

python3 - << PY | tee "${POC_RESULTS}/scale_table.txt"
import json, pathlib
root = pathlib.Path("${POC_RESULTS}")
print(f"{'run':16} {'variant':16} {'step_s':>10} {'GiB':>8} {'hbm32':>7} {'params':>12}")
for p in sorted(root.glob("*/summary.json")):
    s = json.loads(p.read_text())
    med = (s.get("step_seconds_maxrank") or {}).get("median")
    gib = s.get("max_allocated_GiB")
    frac = s.get("hbm_frac_32GiB")
    npar = s.get("n_params")
    print(f"{p.parent.name:16} {str(s.get('variant') or ''):16} "
          f"{(med if med is not None else float('nan')):10.4f} "
          f"{(gib if gib is not None else float('nan')):8.2f} "
          f"{(frac if frac is not None else float('nan')):7.2f} "
          f"{(npar if npar is not None else 0):12d}")
PY

echo "done. results in ${POC_RESULTS}"
