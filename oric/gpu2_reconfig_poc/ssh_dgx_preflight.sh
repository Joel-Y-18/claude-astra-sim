#!/usr/bin/env bash
# DGX / cluster preflight. Default user comes from local ssh config.
set -euo pipefail
HOST="${DGX_HOST:-132.68.48.156}"
ssh -o BatchMode=yes -o ConnectTimeout=20 "${HOST}" bash -s <<'REMOTE'
echo "HOST=$(hostname)"
echo "USER=$(whoami)"
echo "HOME=$HOME"
echo "PATH=$PATH"
echo "---- which ----"
command -v nvidia-smi || true
command -v docker || true
command -v sbatch || true
command -v sinfo || true
command -v enroot || true
command -v enclient || true
echo "---- slurm ----"
sinfo 2>/dev/null | head -40 || true
echo "---- squeue me ----"
squeue -u "$USER" 2>/dev/null | head -20 || true
echo "---- modules ----"
type module 2>/dev/null && module avail 2>&1 | head -40 || true
echo "---- disk ----"
df -h "$HOME" | tail -1
echo "---- home listing ----"
ls -la "$HOME" | head -40
echo "---- astra-sim ----"
ls -ld "$HOME/astra-sim-pytorch" "$HOME/oric" 2>/dev/null || true
ls "$HOME/astra-sim-pytorch/oric/gpu2_reconfig_poc" 2>/dev/null | head || true
echo "---- images ----"
ls "$HOME/images" 2>/dev/null | head || true
echo "---- gpu alloc test (srun, 30s) ----"
if command -v srun >/dev/null; then
  srun --gres=gpu:1 -t 00:02:00 --pty bash -lc 'hostname; nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv' || echo "srun gpu alloc failed rc=$?"
fi
REMOTE
