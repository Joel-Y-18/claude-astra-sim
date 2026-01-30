# Preprocess MoE MLSynth Traces for ASTRA-sim (4D)

Process MoE MLSynth-generated traces with 4D involved_dim [DP, PP, TP, EP].

## Run Command

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
bash ./oric/mlsynth_preprocess/process_moe_mlsynth_traces.sh extern/MLSynth/output/<trace_name>
```

## Example: 8-GPU MoE

```bash
./oric/mlsynth_preprocess/process_moe_mlsynth_traces.sh extern/MLSynth/output/moe-transformer_2dp_2pp_2tp_2ep_8B_512S_32000V_1024d_2b_100scale
```

## Example: 64-GPU MoE

```bash
./oric/mlsynth_preprocess/process_moe_mlsynth_traces.sh extern/MLSynth/output/moe-transformer_4dp_4pp_4tp_4ep_32B_512S_32000V_1024d_2b_100scale
```

## Stages

| Stage | Script | Purpose |
|-------|--------|---------|
| **4** | `moe/add_involved_dim_4d.py` | Add 4D `involved_dim` [DP, PP, TP, EP] - detects EP from node names |
| **4.1** | `convert_pg_names.py` | Convert string pg_names to numeric IDs |
| **8a** | `mark_reconfig_after_last.py` | Mark reconfiguration points (latency hiding) |

## Output

```
<trace_dir>/
├── et/                          # Original (unchanged)
├── comm_groups.json             # Original (unchanged)
├── stage4_involved_dim_4d/      # After 4D involved_dim
├── stage4.1_numeric_pg/         # After numeric pg_names
└── stage8a_reconfig_after/      # FINAL - ready for ASTRA-sim with reconfiguration
```

## Final Traces

- Use `stage8a_reconfig_after/` for simulation with `--enable-reconfiguration=true`
- Use `stage4.1_numeric_pg/` for simulation with `--enable-reconfiguration=false`
