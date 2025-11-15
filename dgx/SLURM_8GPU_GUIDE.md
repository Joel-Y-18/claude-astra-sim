# Running 8-GPU Trace Generation on DGX via SLURM

## Setup

**Server:** 132.68.48.156  

## Steps

### 1. Transfer files to DGX server

You'll need to move oric/trace_generation/megatron_trace_generation_config, oric/trace_generation/pytorch_trace_generation/run_megatron_with_profiler.py

### 2. Docker env

look at other README.md

### 3. SSH to the server and submit job

```bash
ssh user@132.68.48.156
cd ~/astra-sim-pytorch
sbatch run_8gpu_trace_generation.slurm
```

### 4. Monitor the job

```bash
# Check job status
squeue -u $USER

# Watch the log file (replace JOBID with actual job ID)
tail -f trace_8gpu_JOBID.log

# Cancel if needed
scancel JOBID
```
