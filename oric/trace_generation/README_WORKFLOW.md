# 3D Parallelism Trace Generation

Generate synthetic Megatron-style 3D parallelism traces for AstraSim simulation.

## Quick Start

```bash
# 1. Setup (once)
./setup.sh && source venv/bin/activate

# 2. Generate traces for 8 GPUs (PP=2, TP=2, DP=2)
python3 generate_artificial_traces.py \
  --config 8gpu_traces/megatron_3d_pp2_tp2_dp2_config.json \
  --comm 8gpu_traces/megatron_3d_pp2_tp2_dp2_comm.json \
  --output-prefix 8gpu_traces/chakra_8gpu \
  --num-iterations 1 \

# 3. Run simulation (from astra-sim root)
./scripts/analyze_8gpu_overlap.sh
```

## Files

- `generate_artificial_traces.py` - Main trace generator (creates Chakra .et files)
- `setup.sh` - Environment setup
- `requirements.txt` - Python dependencies

## Output

Generated traces in `8gpu_traces/`:
- `chakra_8gpu.*.et` - Per-rank traces
- `comm_groups.json` - Process group definitions
- `megatron_3d_*.json` - Config files

Simulation results in `log/`:
- `megatron_8gpu_dp2_pp2_tp2.log` - Simulation log
- `megatron_8gpu_dp2_pp2_tp2_bw.csv` - Bandwidth data
- `megatron_8gpu_dp2_pp2_tp2_overlap.png` - Visualization
