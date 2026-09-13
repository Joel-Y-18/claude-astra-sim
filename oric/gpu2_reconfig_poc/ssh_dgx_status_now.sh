#!/usr/bin/env bash
set -euo pipefail
HOST="${DGX_HOST:-132.68.48.156}"
ssh -o BatchMode=yes -o ConnectTimeout=20 "${HOST}" bash -s <<'REMOTE'
set +e
echo "==== sinfo ===="
sinfo -N -l
echo "==== node ===="
scontrol show node dpl-dgx01 | grep -E 'NodeName=|CPUAlloc=|CPULoad=|Gres=|State=|AllocTRES=|Reason'
echo "==== my jobs ===="
squeue -u "$USER" -o '%.18i %.9P %.20j %.8u %.2t %.10M %.6D %R'
echo "==== job 79109 ===="
scontrol show job 79109 2>&1 | grep -E 'JobState|Reason|Requeue|RunTime|ExitCode|StartTime|EndTime' || echo "(job 79109 gone)"
echo "==== logs ===="
ls -lt "$HOME/oric/gpu2_reconfig_poc"/reconfig_*.log 2>/dev/null | head -10 || echo "(no reconfig logs)"
echo "==== other jobs on node ===="
squeue -w dpl-dgx01 -o '%.18i %.9P %.20j %.8u %.2t %.10M %R'
REMOTE
