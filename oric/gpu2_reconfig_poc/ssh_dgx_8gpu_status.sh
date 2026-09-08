#!/usr/bin/env bash
set -euo pipefail
HOST="${DGX_HOST:-132.68.48.156}"
JOB="${1:-}"
ssh -o BatchMode=yes -o ConnectTimeout=20 "${HOST}" bash -s <<REMOTE
set +e
echo "==== queue ===="
squeue -u "\$USER" -o '%.18i %.9P %.20j %.8u %.2t %.10M %.6D %R'
echo "==== node ===="
scontrol show node dpl-dgx01 | grep -E 'State=|AllocTRES='
if [[ -n "${JOB}" ]]; then
  echo "==== job ${JOB} ===="
  scontrol show job ${JOB} 2>&1 | grep -E 'JobState|Reason|RunTime|ExitCode' || echo gone
  LOG="\$HOME/oric/gpu2_reconfig_poc/reconfig_s38gpu_${JOB}.log"
  echo "==== log ===="
  if [[ -f "\$LOG" ]]; then wc -l "\$LOG"; tail -n 40 "\$LOG"; else echo "(no log yet)"; fi
fi
echo "==== table ===="
cat "\$HOME/oric/gpu2_reconfig_poc/results/"*/s3_8gpu_table.txt 2>/dev/null | tail -20
REMOTE
