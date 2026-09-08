#!/bin/bash
#SBATCH -p high
#SBATCH --job-name=reconfig-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:05:00
#SBATCH --mem=16G
#SBATCH --no-requeue
#SBATCH --output=reconfig_smoke_%j.log
#SBATCH --error=reconfig_smoke_%j.log

set -uo pipefail
echo "smoke start $(date) job=${SLURM_JOB_ID:-none} node=${SLURMD_NODENAME:-unknown}"
hostname
pwd
nvidia-smi --query-gpu=index,name,driver_version,memory.total,compute_cap --format=csv
echo "smoke end $(date)"
