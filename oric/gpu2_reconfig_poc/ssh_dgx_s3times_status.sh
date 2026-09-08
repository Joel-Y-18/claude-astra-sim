#!/usr/bin/env bash
set -euo pipefail
HOST="${DGX_HOST:-132.68.48.156}"
JOB="${1:-79115}"
ssh -o BatchMode=yes -o ConnectTimeout=20 "${HOST}" bash -s <<REMOTE
set +e
echo "==== queue ===="
squeue -u "\$USER" -o '%.18i %.9P %.20j %.8u %.2t %.10M %.6D %R'
echo "==== node ===="
scontrol show node dpl-dgx01 | grep -E 'State=|AllocTRES=|Gres='
echo "==== job ${JOB} ===="
scontrol show job ${JOB} 2>&1 | grep -E 'JobState|Reason|RunTime|ExitCode|StdOut' || echo gone
echo "==== log ===="
LOG="\$HOME/oric/gpu2_reconfig_poc/reconfig_s3times_${JOB}.log"
if [[ -f "\$LOG" ]]; then wc -l "\$LOG"; tail -n 50 "\$LOG"; else echo "(no log)"; ls -lt "\$HOME/oric/gpu2_reconfig_poc"/reconfig_*.log | head; fi
echo "==== table ===="
cat "\$HOME/oric/gpu2_reconfig_poc/results/"*/s3_vanilla_0_8.txt 2>/dev/null | tail -20
REMOTE
