# Full-MoE Inference Results: 16, 32, And 64 GPUs

This is the canonical repository record for the inference figure. It joins
the completed 16/32-GPU matrix with the matching 64-GPU degree-8 experiment.
All plotted rows are ASTRA-Sim full-MoE runs: dispatch, sized expert compute,
and exact combine. No weight is trained or tuned on an inference batch or on
the held-out evaluation traffic.

## Final Figure Scope

The final figure contains exactly three systems:

- **Switch**: flat dispatch and combine on the bandwidth-equivalent shared
  switch.
- **BATON**: `expander_weighted_tree_load_balancer`, the V5.5 weighted
  source-local balanced-lookahead policy with exact reverse-tree combine.
- **Min-Hop**: `expander_no_opt`, where destinations independently follow
  shortest paths and do not reuse a token tree.

The 16/32 saved matrix also contains the
`expander_bw_tax_only` ablation. It is valid supporting data but is
intentionally absent from the final inference figure. The 64-GPU inference
run contains only the three plotted systems.

The three stacked panels are 64, 128, and 256 unique source tokens per GPU,
before top-k multiplication. Within each panel, the x-axis groups 16, 32, and
64 GPUs at top-k 8, 10, and 12. Every bar is normalized to the matching
Switch row. Ratios are calculated per evaluation seed and then averaged; they
are not ratios of independently averaged wall times.

The clean figure has no bar labels. The annotated variant labels only BATON bars
with signed fractional overhead relative to Switch, rounded to two decimals;
for example, `+0.09` means 9% overhead. Switch and Min-Hop bars remain
unlabeled.

## Frozen Configuration

- Degree-8 expanders at 16, 32, and 64 GPUs.
- Four experts per GPU: 64, 128, and 256 experts, respectively.
- Unique tokens/GPU: 64, 128, and 256.
- Top-k: 8, 10, and 12.
- Evaluation seeds: `0xdeadbeef`, `0xcafebabe`, and `0x12345678`.
- Evaluation traffic: held-out file distributions.
  - 16 GPUs: `traffic_matrix_16ranks_64experts_per_iteration.json`.
  - 32 GPUs: `traffic_matrix_32ranks_128experts_per_iteration.json`.
  - 64 GPUs: `traffic_matrix_256experts_per_iteration.json`.
- Full MoE: dispatch, sized expert compute, and exact combine.
- Hidden size 7,168; intermediate size 2,048; BF16 values.
- ASTRA packet size: 14 KiB.
- Equal endpoint injection bandwidth: 100 GB/s Switch versus eight
  12.5 GB/s expander links per GPU.

These are training-derived evaluation files, not direct inference-routing
measurements. The 16-rank file sums consecutive groups of four source rows
from the recorded 64-expert matrix. The 32-rank file similarly groups an
extrapolated 128-expert matrix, and the 256-expert file is extrapolated from
the 64-by-64 source. Their embedded `description` and `provenance` fields are
the authoritative derivation records.

BATON reuses one static table per `(topology, top-k)`. The canonical V5.5
tables were trained on uniform traffic at 1,000 tokens/GPU using one Monte
Carlo sample and base seed `0x0badf00d`. The traffic files and the three
evaluation seeds were held out. The exact tracked tables are in
`generalized_expander/weights/v5_5_mc1_t1000/selected/`.

Those same training tables are reused unchanged across all three inference
token counts. The inference drivers have no weight-training stage and do not
silently fall back to unweighted routing.

## ASTRA-Sim Results

Wall times are three-seed means in milliseconds. Normalized columns are means
of paired per-seed policy/Switch ratios.

| GPUs | Tokens/GPU | k | Switch ms | BATON ms | BATON/Switch | Min-Hop ms | Min-Hop/Switch |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 64 | 8 | 0.193638 | 0.208327 | 1.076 | 0.288971 | 1.492 |
| 16 | 64 | 10 | 0.236417 | 0.250835 | 1.061 | 0.341915 | 1.446 |
| 16 | 64 | 12 | 0.272812 | 0.290262 | 1.064 | 0.390908 | 1.433 |
| 16 | 128 | 8 | 0.385640 | 0.405426 | 1.051 | 0.558085 | 1.447 |
| 16 | 128 | 10 | 0.462034 | 0.478083 | 1.035 | 0.670992 | 1.452 |
| 16 | 128 | 12 | 0.532321 | 0.550351 | 1.034 | 0.770383 | 1.447 |
| 16 | 256 | 8 | 0.755990 | 0.782042 | 1.034 | 1.075928 | 1.423 |
| 16 | 256 | 10 | 0.916157 | 0.943293 | 1.030 | 1.301882 | 1.421 |
| 16 | 256 | 12 | 1.058252 | 1.080985 | 1.022 | 1.500654 | 1.418 |
| 32 | 64 | 8 | 0.220195 | 0.261317 | 1.187 | 0.379510 | 1.725 |
| 32 | 64 | 10 | 0.267491 | 0.306579 | 1.147 | 0.456478 | 1.708 |
| 32 | 64 | 12 | 0.316371 | 0.347157 | 1.098 | 0.545856 | 1.727 |
| 32 | 128 | 8 | 0.435781 | 0.481295 | 1.105 | 0.752722 | 1.727 |
| 32 | 128 | 10 | 0.531543 | 0.571815 | 1.076 | 0.915992 | 1.723 |
| 32 | 128 | 12 | 0.625377 | 0.663561 | 1.061 | 1.058431 | 1.692 |
| 32 | 256 | 8 | 0.862224 | 0.928195 | 1.077 | 1.468988 | 1.703 |
| 32 | 256 | 10 | 1.050953 | 1.100112 | 1.047 | 1.790268 | 1.704 |
| 32 | 256 | 12 | 1.236329 | 1.290212 | 1.044 | 2.097174 | 1.696 |
| 64 | 64 | 8 | 0.233763 | 0.319424 | 1.367 | 0.482363 | 2.064 |
| 64 | 64 | 10 | 0.288400 | 0.363468 | 1.260 | 0.583052 | 2.022 |
| 64 | 64 | 12 | 0.341315 | 0.409521 | 1.200 | 0.691887 | 2.028 |
| 64 | 128 | 8 | 0.460104 | 0.583730 | 1.269 | 0.924845 | 2.010 |
| 64 | 128 | 10 | 0.569837 | 0.697960 | 1.225 | 1.122945 | 1.971 |
| 64 | 128 | 12 | 0.673465 | 0.786132 | 1.167 | 1.341188 | 1.991 |
| 64 | 256 | 8 | 0.922443 | 1.137504 | 1.233 | 1.848713 | 2.006 |
| 64 | 256 | 10 | 1.134883 | 1.361765 | 1.200 | 2.264799 | 1.997 |
| 64 | 256 | 12 | 1.344635 | 1.529590 | 1.138 | 2.665227 | 1.983 |

At 256 tokens/GPU, BATON's overhead is 2.2--3.4% at 16 GPUs,
4.4--7.7% at 32 GPUs, and 13.8--23.3% at 64 GPUs. Min-Hop is
41.8--42.3%, 69.6--70.4%, and 98.3--100.6% slower, respectively.

## Canonical Inputs And Outputs

The compact canonical source is
`reproducibility2/inference/results/mc1_t1000/`. Its `16_32/` and `64/`
subdirectories each contain `configuration.json`, `raw_results.csv`, and
`summary.csv`. The plotted 81-row snapshot is:

`figures/inference_full_moe_16_32_64/inference_full_moe_normalized_to_switch_by_tokens.csv`

The canonical annotated figure is the BATON-value version:

- `inference_full_moe_normalized_to_switch_by_tokens_vertical_with_baton_values.svg`
- `inference_full_moe_normalized_to_switch_by_tokens_vertical_with_baton_values.pdf`

The same directory retains the clean vertical version and a wider horizontal
layout. The figure builder is `plot_inference_full_moe_16_32_64.py`.

The dedicated saved-result rebuild and full scientific rerun entry point is
`reproducibility2/inference/reproduce.sh`. See its README for commands and
the frozen dependency list.

## Interpretation Boundary

This is an isolated full-MoE block, not end-to-end serving latency. It excludes
attention, KV-cache access, sampling, host scheduling, and real relay-kernel
overheads. Sized expert compute uses the shared idealized 800-TFLOP/s roofline;
small inference expert batches may not reach that peak. The result therefore
compares routing and topology under a common simulator model, not measured
time-to-first-token or inter-token latency.
