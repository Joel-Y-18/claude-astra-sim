# DGX A100 8-GPU Trace Generation

Files for running trace generation on Technion's DGX A100 server (132.68.48.156).

## Quick Start

**Option 1: Using Container (Recommended)**
1. Build and push image: See `DGX_CONTAINER_SETUP.md`
2. Submit job: `sbatch run_8gpu_trace_container.slurm`

**Option 2: Native Environment**
- Submit job: `sbatch run_8gpu_trace_native.slurm`

## Files

- `Dockerfile.megatron-trace` - Container image with Megatron-LM + PyTorch
- `megatron_8gpu_dp2_tp2_pp2.json` - Config for DP=2, TP=2, PP=2 (8 GPUs)
- `run_8gpu_trace_container.slurm` - SLURM job using Enroot container
- `run_8gpu_trace_native.slurm` - SLURM job with native conda environment
- `DGX_CONTAINER_SETUP.md` - Complete container workflow guide
- `SLURM_8GPU_GUIDE.md` - General SLURM usage guide

## Server Details

- **Host:** dpl-slm01 (132.68.48.156)
- **GPUs:** 8× NVIDIA A100
- **RAM:** 1TB
- **CPUs:** 256 cores
- **Scheduler:** SLURM with Enroot containers
- **Registry:** dpl-reg01.ece.technion.ac.il

