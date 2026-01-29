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

## Visualization Scripts

Scripts for analyzing and visualizing traffic data are in `viz/`:

```
moe/
├── viz/
│   ├── extract_expert_data.py          # Convert .pt to lightweight JSON
│   ├── visualize_expert_distribution.py # Expert access heatmaps
│   └── visualize_traffic_matrix.py      # Traffic matrix visualization
```

### Step 1: Extract Data (requires torch)

Converts large .pt files (~1GB) to lightweight JSON (~5MB) by extracting only `tokens_per_expert`:

```bash
docker run --rm -v "$(pwd):/workspace" -v "/data:/data" -w /workspace \
  registry.gitlab.com/ori9000/my-astra-sim/megatron-trace:v3 \
  python3 oric/trace_generation/moe/viz/extract_expert_data.py \
  <trace_dir>/traffic
```

Output: `<trace_dir>/viz/expert_data.json`

### Step 2: Visualize (requires matplotlib)

Generate traffic matrix heatmaps:

```bash
docker run --rm -v "$(pwd):/workspace" -v "/data:/data" -w /workspace \
  astra-sim:viz \
  python3 oric/trace_generation/moe/viz/visualize_expert_distribution.py \
  <trace_dir>/viz/expert_data.json --layer 1
```

Output: `<trace_dir>/viz/expert_dist_layer{N}.svg`

## Available Traces

Traces are stored in `/data/oric/moe/traces/`:

| Directory | GPUs | Experts | Steps | Notes |
|-----------|------|---------|-------|-------|
| `qwen57b_16gpu_20260124_173143_loaded_weights/` | 8 ranks | 16 | 2800 | HF router weights loaded |
| `qwen57b_64gpu_20260125_181416/` | 64 ranks | 64 | 84 | 1 expert per rank |

## Data Size Explanation

The `.pt` files are large (~1GB each) because they store:

| Field | Shape | Size | Purpose |
|-------|-------|------|---------|
| `tokens_per_expert` | `[num_steps, num_experts]` | ~0.4 MB | Token counts (what you need) |
| `indices` | `[num_steps, seq_len, topk]` | ~730 MB | Per-token routing decisions |
| `probs` | `[num_steps, seq_len, topk]` | ~365 MB | Routing probabilities |

For visualization, only `tokens_per_expert` is needed. Use `extract_expert_data.py` to get the lightweight version.

## Traffic Matrix Interpretation

The NxN traffic matrix shows token flow from source to destination experts:

- **Rows**: Source expert (where tokens originate)
- **Columns**: Destination expert (where tokens are routed)
- **Cell value**: Number of tokens from source → destination

### Expected Patterns

With Expert Parallelism (EP), each rank processes different data, but:
- The **router weights are shared** globally
- Random token inputs produce **highly correlated** routing (~99% correlation between sources)
- **Vertical stripes** indicate router bias toward certain "hot" experts

### Load Imbalance

Example from 64-expert trace:
- Min tokens to an expert: 11,189
- Max tokens to an expert: 55,887
- **Imbalance ratio: 5x**

This is a known MoE challenge - some experts receive much more traffic than others.

## Known Limitation: Random Input Tokens

Current profiling uses `torch.randint()` for input tokens:

```python
input_ids = torch.randint(0, vocab_size, (batch_size, seq_length), device=device)
```

**Impact:**
- Random tokens have uniform distribution (unrealistic)
- Real text follows Zipf's law (some tokens much more common)
- Routing patterns may not reflect production behavior

**To fix:** Use real tokenized text from datasets like WikiText or C4.
