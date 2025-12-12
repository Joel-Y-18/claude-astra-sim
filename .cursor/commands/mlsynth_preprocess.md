# Preprocess MLSynth Traces for ASTRA-sim

Process MLSynth-generated traces to make them compatible with ASTRA-sim.

## Run Command

```bash
cd /home/ori.cohen/astra-sim-pytorch && ./oric/mlsynth_preprocess/process_mlsynth_traces.sh extern/MLSynth/output/<trace_name>
```

## Example

```bash
./oric/mlsynth_preprocess/process_mlsynth_traces.sh extern/MLSynth/output/transformer_4dp_4pp_4tp_256B_8096S_128000V_14336d_2b_100scale
```

## Stages

| Stage | Script | Purpose |
|-------|--------|---------|
| **4** | `add_involved_dim.py` | Add `involved_dim` [DP, PP, TP] attribute to comm nodes |
| **4.1** | `convert_pg_names.py` | Convert string pg_names to numeric IDs for ASTRA-sim |
| **8a** | `mark_reconfig_after_last.py` | Mark reconfig points after last comm (latency hiding) |
| **8b** | `mark_reconfig_before_next.py` | Mark reconfig points before next comm (no hiding) |

## Output Structure

```
mlsynth_output/<trace_name>/
├── et/                          # Original MLSynth output (unchanged)
├── comm_groups.json             # Original (unchanged)
├── stage4_involved_dim/         # After Stage 4
├── stage4.1_numeric_pg/         # After Stage 4.1
├── stage8a_reconfig_after/      # FINAL - latency hiding
└── stage8b_reconfig_before/     # FINAL - no hiding
```

## Final Traces for ASTRA-sim

Use traces from:
- `stage8a_reconfig_after/` - For simulations with latency hiding
- `stage8b_reconfig_before/` - For simulations without latency hiding
