# Running 8-GPU Trace Generation on DGX with Containers

## Overview

The DGX server uses **Enroot** containers (not Docker directly). You'll need to:
1. Build a Docker image locally with all dependencies
2. Push to Technion's local registry
3. Import to Enroot on DGX
4. Run via SLURM with container directives

## Step 1: Build and Push Docker Image (On your local machine)

### Create Dockerfile for Megatron environment

```dockerfile
# File: Dockerfile.megatron-trace
FROM nvcr.io/nvidia/pytorch:23.10-py3

WORKDIR /workspace

# Install Megatron-LM
RUN git clone https://github.com/NVIDIA/Megatron-LM.git && \
    cd Megatron-LM && \
    pip install -e .

# Install Chakra for trace processing
RUN pip install et-replay

# Install additional dependencies
RUN pip install transformers datasets

# Set environment
ENV PYTHONPATH=/workspace:${PYTHONPATH}
```

### Build, tag, and push

```bash
# Build the image
docker build -t megatron-trace:latest -f Dockerfile.megatron-trace .

# Tag for Technion registry
docker tag megatron-trace:latest dpl-reg01.ece.technion.ac.il/ori.cohen/megatron-trace:v1

# Push to registry
docker push dpl-reg01.ece.technion.ac.il/ori.cohen/megatron-trace:v1
```

## Step 2: Import to Enroot on DGX

```bash
# SSH to DGX
ssh ori.cohen@132.68.48.156

# Create images directory
mkdir -p ~/images

# Import from registry to Enroot
enroot import -o ~/images/megatron-trace.sqsh \
  docker://dpl-reg01.ece.technion.ac.il/ori.cohen/megatron-trace:v1
```

This creates `~/images/megatron-trace.sqsh` (the sandboxed container file).

## Step 3: Transfer Code to DGX

```bash
# From your local machine
rsync -avz --exclude='log/' --exclude='*.sqsh' --exclude='.git/' \
  ~/astra-sim-pytorch/ \
  ori.cohen@132.68.48.156:~/astra-sim-pytorch/
```

## Step 4: Submit SLURM Job

Use the provided `run_8gpu_trace_container.slurm`:

```bash
ssh ori.cohen@132.68.48.156
cd ~/astra-sim-pytorch
sbatch run_8gpu_trace_container.slurm
```

## Monitor and Retrieve

```bash
# Check job status
squeue -u ori.cohen

# Watch log
tail -f trace_8gpu_*.log

# Cancel if needed
scancel JOBID

# Download results (from local machine)
rsync -avz \
  ori.cohen@132.68.48.156:~/astra-sim-pytorch/oric/trace_generation/pytorch_trace_generation/8gpu_traces/ \
  ~/astra-sim-pytorch/oric/trace_generation/pytorch_trace_generation/8gpu_traces/
```

## Troubleshooting

**Container not found:**
```bash
ls ~/images/*.sqsh  # Check if .sqsh file exists
```

**Permission denied on registry:**
```bash
docker login dpl-reg01.ece.technion.ac.il
# Use your Technion credentials
```

**Out of memory:**
- Increase `#SBATCH --mem=` in SLURM script
- Reduce `global_batch_size` in config JSON

**GPU allocation timeout:**
- Reduce to `#SBATCH --gres=gpu:4` for faster scheduling
- Check availability: `sinfo`

