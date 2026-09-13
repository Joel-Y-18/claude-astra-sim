#!/usr/bin/env bash
# If dpl-dgx01 is idle (not COMPLETING), rsync PoC and submit the 30s smoke job.
set -euo pipefail
HOST="${DGX_HOST:-132.68.48.156}"
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="${DGX_POC_DIR:-oric/gpu2_reconfig_poc}"

STATE="$(ssh -o BatchMode=yes -o ConnectTimeout=20 "${HOST}" \
  "scontrol show node dpl-dgx01 | awk -F= '/State=/ {print \$2; exit}'")"
echo "node_state=${STATE}"

if [[ "${STATE}" == *COMPLETING* ]]; then
  echo "node still completing; not submitting"
  ssh -o BatchMode=yes -o ConnectTimeout=20 "${HOST}" "squeue -u \$USER; sinfo -N -l"
  exit 2
fi

rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=20" \
  --exclude results \
  --exclude .cache-container \
  --exclude '__pycache__' \
  "${SRC}/" "${HOST}:${DEST}/"

# sbatch must not inherit SSH stdin (Slurm 20.11 otherwise ignores the file).
ssh -o BatchMode=yes -o ConnectTimeout=20 "${HOST}" \
  "cd \"\$HOME/${DEST}\" && chmod +x run_dgx_smoke.sbatch run_dgx_enroot.sbatch run_enroot.sh run_gate_proofs.sh nccl_p2p_patch/build.sh && JOB=\$(sbatch --parsable run_dgx_smoke.sbatch </dev/null) && echo submitted_smoke JOB=\${JOB} && sleep 2 && squeue -u \"\$USER\""
