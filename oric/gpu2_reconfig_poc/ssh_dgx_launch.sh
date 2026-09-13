#!/usr/bin/env bash
# Copy the PoC to the DGX home and submit the enroot Slurm job.
set -euo pipefail
HOST="${DGX_HOST:-132.68.48.156}"
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="${DGX_POC_DIR:-oric/gpu2_reconfig_poc}"

rsync -a -e "ssh -o BatchMode=yes -o ConnectTimeout=20" \
  --exclude results \
  --exclude .cache-container \
  --exclude '__pycache__' \
  "${SRC}/" "${HOST}:${DEST}/"

# sbatch must not inherit the SSH/heredoc stdin (Slurm 20.11 will treat it as
# the job script and the batch file never runs).
ssh -o BatchMode=yes -o ConnectTimeout=20 "${HOST}" \
  "cd \"\$HOME/${DEST}\" && chmod +x run_dgx_enroot.sbatch run_enroot.sh run_gate_proofs.sh nccl_p2p_patch/build.sh && JOB=\$(sbatch --parsable run_dgx_enroot.sbatch </dev/null) && echo submitted JOB=\${JOB} && sleep 2 && squeue -u \"\$USER\" -o '%.18i %.9P %.20j %.8u %.2t %.10M %.6D %R'"
