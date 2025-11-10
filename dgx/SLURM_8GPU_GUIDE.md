# Running 8-GPU Trace Generation on DGX via SLURM

## Setup

**Server:** 132.68.48.156  
**Configuration:** DP=2, TP=2, PP=2 (8 GPUs total)

## Steps

### 1. Transfer files to DGX server

```bash
# From your local machine
rsync -avz --exclude='log/' --exclude='4gpu_traces_final/' --exclude='.git/' \
  ~/astra-sim-pytorch/ \
  user@132.68.48.156:~/astra-sim-pytorch/
```

Replace `user` with your username on the DGX server.

### 2. SSH to the server and submit job

```bash
ssh user@132.68.48.156
cd ~/astra-sim-pytorch
sbatch run_8gpu_trace_generation.slurm
```

### 3. Monitor the job

```bash
# Check job status
squeue -u $USER

# Watch the log file (replace JOBID with actual job ID)
tail -f trace_8gpu_JOBID.log

# Cancel if needed
scancel JOBID
```

### 4. Download results when complete

```bash
# From your local machine
rsync -avz \
  user@132.68.48.156:~/astra-sim-pytorch/oric/trace_generation/pytorch_trace_generation/8gpu_traces/ \
  ~/astra-sim-pytorch/oric/trace_generation/pytorch_trace_generation/8gpu_traces/
```

### 5. Process traces locally

```bash
# On your local machine
cd oric/trace_generation/pytorch_trace_generation

# Create symlink or copy 8gpu traces to 4gpu_traces for processing
# (or modify process_traces_final.sh to handle 8gpu_traces)

# Process the traces
bash process_traces_final.sh

# Run ASTRA-sim simulation (will need 8-node configuration)
# TODO: Create run_8gpu_configs.sh similar to run_all_4gpu_configs.sh
```

## Troubleshooting

- **Job not starting:** Check available GPUs with `sinfo` or reduce GPU count
- **Out of memory:** Increase `#SBATCH --mem=` in the SLURM script
- **Module not found:** Check available modules with `module avail`
- **CUDA version mismatch:** Adjust `module load cuda/X.X` to match DGX setup

## Files Created

- `trace_8gpu_JOBID.log` - SLURM job output
- `8gpu_traces/dp2_tp2_pp2/*.json` - Generated traces
- `8gpu_traces/dp2_tp2_pp2/*.et` - Chakra ET files

