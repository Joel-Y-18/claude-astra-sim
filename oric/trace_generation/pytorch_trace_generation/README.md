# PyTorch Trace Generation and Processing

## Overview

This directory contains scripts to generate and process PyTorch execution traces for ASTRA-sim simulation.

## Workflow

### 1. Generate Traces (Optional - traces already generated)
```bash
bash generate_4gpu_traces.sh
```
Runs Megatron training with PyTorch profiler to capture execution traces for 5 configurations:
- `tp4` - Pure Tensor Parallelism (TP=4)
- `dp4` - Pure Data Parallelism (DP=4)
- `tp2_dp2` - Hybrid TP+DP (TP=2, DP=2)
- `tp2_pp2` - Hybrid TP+PP (TP=2, PP=2)
- `dp2_pp2` - Hybrid DP+PP (DP=2, PP=2)

Output: `4gpu_traces/` directory with raw traces

### 2. Process Traces
```bash
bash process_traces_final.sh
```
Processes raw traces to fix NCCL coalescing and add metadata:
- Splits coalesced PP send/recv kernels (fixes `batch_isend_irecv` coalescing)
- Converts linked JSON to Chakra ET format
- Adds `involved_dim` metadata [DP, PP, TP]
- Adds `comm_src`, `comm_dst`, `comm_tag`, `comm_size` for PP communications
- Adds metadata node (ID 0) and shifts all node IDs by +1

Output: `4gpu_traces_final/` directory with processed traces ready for ASTRA-sim

### 3. Run ASTRA-sim Simulations
```bash
cd ../../../  # Return to project root
bash scripts/run_all_4gpu_configs.sh
```
Runs ASTRA-sim simulations for all 5 configurations and generates bandwidth plots.

Output: `log/*_final.{log,bw.csv,overlap.png,overlap.svg}`

## Key Files

- `split_and_fix_sendrecv_linked.py` - Handles NCCL coalescing by splitting kernels based on c10d operations
- `add_parallelism_metadata.py` - Adds parallelism classification (DP/PP/TP)
- `add_comm_src_dst_for_sendrecv.py` - Adds communication endpoints and tags for PP
- `fix_chakra_traces.py` - Final ET format fixes for ASTRA-sim compatibility

## Notes

- PP configurations require special handling due to NCCL's `batch_isend_irecv` coalescing
- Tags are generated per-direction to ensure sender/receiver pairs match correctly
- Peer ranks are derived from `PIPELINE_MODEL_PARALLEL_GROUP` metadata, not from c10d arguments (which use relative ranks)

