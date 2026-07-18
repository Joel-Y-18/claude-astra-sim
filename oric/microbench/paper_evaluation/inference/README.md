# Inference Evaluation

This directory contains evaluation code, result documentation, and figures
that are specific to the 16/32/64-GPU full-MoE inference experiment.

## Current Entry Points

- `run_inference_weighted_tree_16_32.py`: 16/32-GPU inference matrix.
- `run_inference_full_moe_64.py`: 64-GPU degree-8 inference matrix.
- `plot_inference_full_moe_16_32_64.py`: current combined figure.
- `RESULTS_INFERENCE_FULL_MOE_16_32_64.md`: canonical result record.
- `figures/inference_full_moe_16_32_64/`: current CSV, SVG, and PDF outputs.

The compact canonical data is stored separately at
`reproducibility2/inference/results/mc1_t1000/`. The scripts use the canonical
V5.5 MC1 x 1,000 weights from
`generalized_expander/weights/v5_5_mc1_t1000/selected/`.

## Shared Infrastructure

The inference drivers call `../run_16_case.py`, `../run_32_case.py`, and the
generic `../run_moe_ep_routing_policy_evaluation.py`. Those files stay in the
parent directory because they are experiment executors also used by training
and other evaluations.
They generate or resume individual policy/seed/top-k cases and delegate the
actual simulation to `../run_astra_sim_case.sh`. They do not define the
inference workload; the inference-specific drivers in this directory supply
the token counts, full-MoE phase, sized compute, packet size, traffic, and
weight tables.

Use `../../reproducibility2/inference/reproduce.sh` for the complete saved or
full workflow rather than invoking the shared runners directly.
