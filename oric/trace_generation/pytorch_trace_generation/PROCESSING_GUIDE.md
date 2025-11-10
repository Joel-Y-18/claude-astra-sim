# PyTorch Trace Processing Guide

## Quick Start

Process PyTorch profiler traces into ASTRA-sim compatible Chakra ET format:

```bash
./process_traces_complete.sh <path_to_raw_traces_dir>
```

**Requirements:** Raw traces must contain `pytorch_et_rank*.json`, `pytorch_trace_rank*.json`, and `comm_groups.json`.

**Output:** Six stage directories created inside the input directory, with final traces in `stage6_final/`.

## Pipeline Stages

1. **stage1_linked** - Link host (ET) and device (Kineto) traces via `chakra_trace_link`
2. **stage2_split** - Split coalesced SendRecv kernel nodes
3. **stage3_comm_attrs** - Add `comm_src`/`comm_dst` attributes to SendRecv nodes
4. **stage4_parallelism** - Add `involved_dim` metadata (maps DP/PP/TP to boolean arrays)
5. **stage5_et** - Convert to Chakra ET protobuf format + fix SendRecv node types
6. **stage6_final** - Add metadata node (ID 0) and shift all node IDs by +1

## Usage with ASTRA-sim

```bash
cd extern/network_backend/ns-3/build/scratch
./ns3.42-AstraSimNetwork-default \
  --workload-configuration=/path/to/traces/stage6_final/config_name \
  --system-configuration=/path/to/system.json \
  --network-configuration=/path/to/network.txt \
  --remote-memory-configuration=/path/to/remote_memory.json \
  --logical-topology-configuration=/path/to/topology.json
```

## Trace Generation Requirements

- **Docker image:** `oric1010/megatron-trace:v3` (patched with `group_desc` support)
- Ensures process groups have correct parallelism metadata (`pg_desc`)

## Troubleshooting

- **`pg_desc = 'undefined'`** → Use Docker image v3 or rebuild from `megatron-venv/Dockerfile`
- **No linked files** → Check Stage 1 linking step
- **ModuleNotFoundError** → Activate `.venv_megatron` and install Chakra tools
