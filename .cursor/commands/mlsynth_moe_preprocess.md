# Preprocess MoE MLSynth Traces for ASTRA-sim (4D)

Process MoE MLSynth-generated traces with 4D involved_dim [DP, PP, TP, EP].

## Run Command

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
source .venv_megatron/bin/activate && \
TRACE_DIR="extern/MLSynth/output/<trace_name>" && \
mkdir -p "${TRACE_DIR}/stage4_involved_dim_4d" "${TRACE_DIR}/stage4.1_numeric_pg" && \
cp ${TRACE_DIR}/et/*.et ${TRACE_DIR}/comm_groups.json ${TRACE_DIR}/stage4_involved_dim_4d/ && \
python3 oric/mlsynth_preprocess/moe/add_involved_dim_4d.py ${TRACE_DIR}/stage4_involved_dim_4d && \
cp ${TRACE_DIR}/stage4_involved_dim_4d/*.et ${TRACE_DIR}/stage4_involved_dim_4d/comm_groups.json ${TRACE_DIR}/stage4.1_numeric_pg/ && \
python3 oric/mlsynth_preprocess/convert_pg_names.py ${TRACE_DIR}/stage4.1_numeric_pg && \
echo "Done! Final traces: ${TRACE_DIR}/stage4.1_numeric_pg"
```

## Example

For 64-GPU MoE traces:
```bash
TRACE_DIR="extern/MLSynth/output/moe-transformer_4dp_4pp_4tp_4ep_32B_512S_32000V_1024d_2b_100scale"
```

## Stages

| Stage | Script | Purpose |
|-------|--------|---------|
| **4** | `moe/add_involved_dim_4d.py` | Add 4D `involved_dim` [DP, PP, TP, EP] - detects EP from node names |
| **4.1** | `convert_pg_names.py` | Convert string pg_names to numeric IDs |

## Output

```
<trace_dir>/
├── et/                          # Original (unchanged)
├── comm_groups.json             # Original (unchanged)
├── stage4_involved_dim_4d/      # After 4D involved_dim
└── stage4.1_numeric_pg/         # FINAL - ready for ASTRA-sim
```

## Final Traces

Use `stage4.1_numeric_pg/` for ASTRA-sim simulation.
