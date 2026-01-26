# MoE Traces Documentation

This document describes the structure and format of recorded Mixture of Experts (MoE) traces.

## Overview

We profiled MoE models to capture **All-to-All collective communication patterns** characteristic of Expert Parallelism (EP). Unlike TP/PP/DP which use AllReduce, MoE uses All-to-All to dispatch tokens to experts.

### What We Captured

| Aspect | Description |
|--------|-------------|
| **Model** | Qwen-series MoE (Qwen1.5-MoE-A2.7B, Qwen2-57B-A14B) |
| **Communication** | All-to-All collectives for token dispatch/combine |
| **Routing** | Top-k expert selection per token |
| **Traffic Matrix** | Per-step token distribution across experts |

## Directory Structure

```
moe/
├── configs/                          # Model configurations
│   ├── qwen2_moe_a14b_8gpu.json
│   └── qwen2_moe_megatron_57b.json
├── scripts/                          # Profiling scripts
│   ├── run_qwen2_moe_profiler.py
│   ├── run_megatron_qwen_hf_router.py
│   └── consolidate_traffic.py
├── patches/                          # Megatron patches
└── <trace_output_dirs>/              # Generated traces
```

## Trace Output Structure

```
trace_output_dir/
├── metadata.json                     # Run configuration
├── comm_groups.json                  # EP communication groups
└── traffic/                          # Router traffic data
    ├── traffic_rank0_step1.pt
    ├── traffic_rank0_step2.pt
    └── ...
```

## Binary File Formats

### Traffic Files (`traffic_rank{r}_step{s}.pt`)

PyTorch `.pt` files containing routing decisions:

```python
{
    'indices': tensor[seq_len, topk],       # Expert indices per token
    'tokens_per_expert': tensor[num_experts], # Token count per expert
    'probs': tensor[seq_len, topk] or None,  # Routing probabilities
}
```

**Loading Example:**
```python
import torch
data = torch.load('traffic/traffic_rank0_step1.pt')
print(f"Expert indices: {data['indices'].shape}")      # [seq_len, topk]
print(f"Tokens per expert: {data['tokens_per_expert']}")  # [num_experts]
```

### Consolidated Traffic (`traffic_rank{r}.pt`)

After `consolidate_traffic.py`:

```python
{
    'rank': int,
    'num_steps': int,
    'num_experts': int,
    'steps': [1, 2, 3, ...],
    'indices': tensor[num_steps, seq_len, topk],
    'tokens_per_expert': tensor[num_steps, num_experts],
}
```

### Metadata (`metadata.json`)

```json
{
  "model": "Qwen1.5-MoE-A2.7B",
  "config": {
    "num_layers": 24,
    "hidden_size": 2048,
    "num_moe_experts": 60,
    "moe_router_topk": 4
  },
  "world_size": 8
}
```

### Communication Groups (`comm_groups.json`)

```json
{
  "0": [0, 1, 2, 3, 4, 5, 6, 7]
}
```

Single EP group for All-to-All communication.

## Model Configurations

| Model | Params | Activated | Layers | Experts | Top-k |
|-------|--------|-----------|--------|---------|-------|
| Qwen1.5-MoE-A2.7B | 14.3B | 2.7B | 24 | 60 | 4 |
| Qwen2-57B-A14B | 57B | 14B | 28 | 64 | 8 |

## MoE Communication Pattern

```
Forward Pass:
  Tokens ──All-to-All──► Experts ──Compute──► Results ──All-to-All──► Output
         (dispatch)                            (combine)
```

Each layer: Router → All-to-All #1 → Expert FFN → All-to-All #2

## Traffic Analysis

```python
import torch

data = torch.load('traffic_rank0.pt')
tokens = data['tokens_per_expert']  # [num_steps, num_experts]

# Average distribution
avg = tokens.float().mean(dim=0)
print(f"Imbalance: {avg.max()/avg.min():.2f}x")
```

## Key Differences from TP/PP/DP

| Aspect | Traditional | MoE (EP) |
|--------|-------------|----------|
| Collective | AllReduce | All-to-All |
| Traffic | Uniform | Load-dependent |
| Involved Dim | [DP,PP,TP,F] | [F,F,F,EP] |

## Patches Applied

1. **moe_utils.py** - Disable TE for clean All-to-All
2. **router.py** - Traffic logging
3. **initialize.py** - Barrier fix

## Usage

```bash
# Run profiling
export MOE_TRAFFIC_SAVE_PATH=./output/traffic
torchrun --nproc_per_node=8 scripts/run_megatron_qwen_hf_router.py \
    --output-dir ./output

# Consolidate
python scripts/consolidate_traffic.py output/traffic output/
```
