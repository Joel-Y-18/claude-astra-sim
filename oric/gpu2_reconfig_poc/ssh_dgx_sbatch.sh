#!/usr/bin/env bash
# Rsync PoC and sbatch with stdin closed on the *remote* sbatch so Slurm
# 20.11 uses the script file (local </dev/null would only close ssh stdin).
set -euo pipefail
HOST="${DGX_HOST:-132.68.48.156}"
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="${DGX_POC_DIR:-oric/gpu2_reconfig_poc}"
SCRIPT="${1:-run_dgx_smoke.sbatch}"

rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=20" \
  --exclude results \
  --exclude .cache-container \
  --exclude '__pycache__' \
  "${SRC}/" "${HOST}:${DEST}/"

ssh -o BatchMode=yes -o ConnectTimeout=20 "${HOST}" \
  'cd "$HOME/'"${DEST}"'" && chmod +x '"${SCRIPT}"' run_enroot.sh run_gate_proofs.sh run_s3_8gpu_timings.sh nccl_p2p_patch/build.sh && JOB=$(sbatch --parsable '"${SCRIPT}"' </dev/null) && echo submitted JOB=$JOB script='"${SCRIPT}"' && sleep 2 && scontrol show job "$JOB" | grep -E "JobState|BatchFlag|Command|StdIn|StdOut" && squeue -u "$USER" -o "%.18i %.9P %.20j %.8u %.2t %.10M %.6D %R"'
