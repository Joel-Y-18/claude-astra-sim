# Preprocess MoE MLSynth Traces for ASTRA-sim (4D)

Process a MoE MLSynth trace directory through the 4D-involved-dim pipeline so
ASTRA-sim can consume it. This command is **trace-agnostic** — pick the trace
from conversation context and feed it to the script.

## How to invoke

Resolve the trace directory using this priority:

1. If the user named or pasted a trace directory, use it as-is.
2. Else if the conversation just ran `/mlsynthgen` (or the user referred to
   "the trace we just generated", "the piggyback run", etc.), resolve to the
   matching subdirectory of `extern/MLSynth/output/`. The quickest way to find
   the freshest run is `ls -t extern/MLSynth/output/ | head -5`.
3. Else ask the user which trace to preprocess (do not guess silently across
   multiple candidates).

Then run from the workspace root:

```bash
bash ./oric/mlsynth_preprocess/process_moe_mlsynth_traces.sh <trace_dir>
```

`<trace_dir>` should be a path to an MLSynth output directory that already
contains `et/` and `comm_groups.json` (i.e. the output of `/mlsynthgen`).

## Example (latest piggyback run, for reference)

```bash
bash ./oric/mlsynth_preprocess/process_moe_mlsynth_traces.sh \
  extern/MLSynth/output/qwen2-moe-ep16-p2p-expander-piggyback_4dp_4pp_4tp_16ep_64B_4096S_151936V_3584d_2b_100scale
```

## Stages produced (in place, inside `<trace_dir>/`)

| Stage | Script                                    | Purpose                                         |
|-------|-------------------------------------------|-------------------------------------------------|
| 4     | `moe/add_involved_dim_4d.py`              | 4D `involved_dim` [DP, PP, TP, EP]              |
| 4.1   | `convert_pg_names.py`                     | string `pg_name` -> numeric pg id               |
| 8a    | `mark_reconfig_after_last.py`             | reconfig markers (latency hiding)               |
| 9     | (single-switch flatten)                   | collapse all comm to dim 0 for switch baseline  |

Resulting layout:

```
<trace_dir>/
├── et/                          (original chakra traces, unchanged)
├── comm_groups.json             (unchanged)
├── stage4_involved_dim_4d/
├── stage4.1_numeric_pg/
├── stage8a_reconfig_after/      ← for simulator with --enable-reconfiguration=true
└── stage9_single_switch/        ← for single-switch baseline runs
```

## Picking a final stage for simulation

| Simulator setup                                                  | Use stage                    |
|------------------------------------------------------------------|------------------------------|
| Expander / torus + reconfiguration                               | `stage8a_reconfig_after/`    |
| Expander / torus, no reconfiguration (`--enable-reconfiguration=false`) | `stage4.1_numeric_pg/` |
| Single-switch baseline (`1D_64npus_shared_switch.yml`)           | `stage9_single_switch/`      |

The corresponding ASTRA-sim flags are already documented in
[`run_moe_analytical.md`](run_moe_analytical.md).

## Typical runtime

- 8-GPU MoE: a few seconds
- 64-GPU MoE (qwen2/mixtral class, a few M nodes): 20-60 s
- 1024-GPU llama4 class: several minutes

## Troubleshooting

- **`Error: Directory not found`**: double-check the trace path. `ls extern/MLSynth/output/` to see what's there.
- **Script complains about missing `et/` or `comm_groups.json`**: the trace was not generated successfully — re-run `/mlsynthgen`.
- **EP detection looks wrong at stage 4**: stage 4 detects EP from node names like
  `ep_dispatch_*` / `ep_combine_*` / `piggyback_*`. If a non-MoE trace was passed
  by mistake, those prefixes will be absent and `involved_dim` will be wrong.
