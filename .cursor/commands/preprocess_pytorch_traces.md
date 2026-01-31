# Preprocess PyTorch Traces for ASTRA-sim

Convert raw PyTorch profiler traces to ASTRA-sim compatible Chakra ET format.

## Usage

```bash
cd /home/ori.cohen/astra-sim-pytorch/oric/trace_generation/pytorch_trace_generation && \
source ../../../.venv_megatron/bin/activate && \
./process_traces_complete.sh <TRACES_DIRECTORY>
```

## Example: Process 8-GPU PyTorch Traces

```bash
cd /home/ori.cohen/astra-sim-pytorch/oric/trace_generation/pytorch_trace_generation && \
source ../../../.venv_megatron/bin/activate && \
./process_traces_complete.sh /home/ori.cohen/astra-sim-pytorch/dgx/traces/working_8gpu_tp2_pp2_dp2
```

## Input Requirements

The traces directory must contain:
- `pytorch_et_rank*.json` - Host (CPU) execution traces
- `pytorch_trace_rank*.json` - Device (GPU) execution traces  
- `metadata_rank*.json` - Rank metadata files
- `comm_groups.json` - Communication group definitions

## Pipeline Stages

| Stage | Output Directory | Description |
|-------|------------------|-------------|
| 1 | `stage1_linked/` | Link host and device traces |
| 2 | `stage2_split/` | Split coalesced SendRecv kernels |
| 3 | `stage3_comm_attrs/` | Convert to Chakra ET protobuf + fix SendRecv types |
| 4 | `stage4_parallelism/` | Add `involved_dim` [DP, PP, TP] metadata |
| 5 | `stage5_et/` | Add `comm_src`, `comm_dst`, `comm_tag` for SendRecv |
| 6a | `stage6_final_ns3/` | Final traces for NS-3 backend |
| 6b | `stage6_final_analytical/` | Final traces for Analytical backend |
| 7 | `stage7_fixed_deps/` | Fix COMM node dependencies (fire-and-forget) |
| 8a | `stage8a_reconfig_after_last/` | Reconfiguration AFTER last comm (latency hiding) |
| 8b | `stage8b_reconfig_before_next/` | Reconfiguration BEFORE next comm (no hiding) |

## Output Files

After processing, use these paths for simulation:

| Backend | Workload Config | Comm Groups |
|---------|-----------------|-------------|
| **Analytical (no reconfig)** | `<dir>/stage6_final_analytical/<name>` | `<dir>/stage6_final_analytical/comm_groups.json` |
| **Analytical (with reconfig)** | `<dir>/stage8a_reconfig_after_last/<name>` | `<dir>/stage8a_reconfig_after_last/comm_groups.json` |
| **NS-3** | `<dir>/stage6_final_ns3/<name>` | `<dir>/stage6_final_ns3/comm_groups.json` |

## Verify Output

```bash
# Check .et files were created
ls -lh <TRACES_DIR>/stage6_final_analytical/*.et

# Verify comm_groups.json
cat <TRACES_DIR>/stage6_final_analytical/comm_groups.json
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `No pytorch_et_rank*.json files found` | Ensure raw traces exist in input directory |
| `chakra_trace_link` errors | Activate venv: `source .venv_megatron/bin/activate` |
| Missing `.et` files | Check that `chakra_converter` completed in Stage 3 |
| `involved_dim` not set | Verify `metadata_rank*.json` has `pg_desc` field |

## Related Commands

- `/run_analytical` - Run simulation after preprocessing
- `/build_analytical` - Build ASTRA-sim analytical backend
