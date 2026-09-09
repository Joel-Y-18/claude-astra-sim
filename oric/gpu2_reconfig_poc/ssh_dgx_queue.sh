#!/usr/bin/env bash
set -euo pipefail
HOST="${DGX_HOST:-132.68.48.156}"
ssh -o BatchMode=yes -o ConnectTimeout=20 "${HOST}" bash -s <<'REMOTE'
set +e
echo "==== queue ===="
squeue -o '%.18i %.9P %.22j %.8u %.2t %.10M %.6D %R' | head -40
echo "==== node dpl-dgx01 ===="
scontrol show node dpl-dgx01 | grep -E 'State=|AllocTRES=|CPUAlloc=|CPULoad='
echo "==== my jobs ===="
squeue -u "$USER" -o '%.18i %.9P %.22j %.8u %.2t %.10M %.6D %R'
REMOTE
