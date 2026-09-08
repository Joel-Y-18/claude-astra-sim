#!/usr/bin/env bash
set -euo pipefail
HOST="${DGX_HOST:-132.68.48.156}"
JOB="${1:-79109}"
ssh -o BatchMode=yes -o ConnectTimeout=20 "${HOST}" bash -s <<REMOTE
squeue -j ${JOB} -o '%.18i %.9P %.20j %.8u %.2t %.10M %.6D %R' 2>/dev/null || true
echo "==== log tail ===="
LOG="\$HOME/oric/gpu2_reconfig_poc/reconfig_dgx_${JOB}.log"
if [[ -f "\$LOG" ]]; then
  wc -l "\$LOG"
  tail -n 60 "\$LOG"
else
  ls -lt "\$HOME/oric/gpu2_reconfig_poc"/reconfig_dgx_*.log 2>/dev/null | head
fi
REMOTE
