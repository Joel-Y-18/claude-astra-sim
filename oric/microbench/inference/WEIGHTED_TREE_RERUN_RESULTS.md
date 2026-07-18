# Legacy MC16 Inference Rerun With Training-Weighted BATON

This is the historical MC16 small-batch rerun for the 16- and 32-GPU degree-8
expanders. It is retained as provenance and is not the current result. The
current MC1 x 1,000 result is documented in
[`RESULTS_INFERENCE_FULL_MOE_16_32_64.md`](../paper_evaluation/inference/RESULTS_INFERENCE_FULL_MOE_16_32_64.md).

## Fixed configuration

- 16 GPUs / 64 experts and 32 GPUs / 128 experts: 4 experts per GPU.
- 64, 128, and 256 unique source tokens per GPU, before top-k multiplication.
- Top-k 8, 10, and 12.
- Held-out file traffic at evaluation time, with three evaluation seeds.
- Existing uniform-trained MC16 weights from
  `paper_evaluation/artifacts/16_32_uniform_weight_study/weights/`. Those
  tables were trained at 10,000 tokens/GPU and are reused unchanged for all
  three smaller batch sizes.
- Switch, Min-Hop (`expander_no_opt`), the bandwidth-tax-only expander
  ablation, and fully optimized BATON
  (`expander_weighted_tree_load_balancer`).
- Hidden size 7,168, BF16, and 14 KiB ASTRA packet size.
- Equal injection bandwidth: 100 GB/s switch versus eight 12.5 GB/s expander
  links per GPU.
- `dispatch` is communication only. `both` is dispatch, sized per-GPU expert
  compute, and exact reverse-tree combine with intermediate size 2,048.

All ratios below are means of paired per-seed `policy / Switch` ratios. The
final 16/32/64 paper graph uses only Switch, BATON, and Min-Hop; the
bandwidth-tax-only rows below remain supporting ablation data. See
[`RESULTS_INFERENCE_FULL_MOE_16_32_64.md`](../paper_evaluation/inference/RESULTS_INFERENCE_FULL_MOE_16_32_64.md)
for the combined result and final figure provenance.

## ASTRA-Sim: 16 GPUs, dispatch only

| Tokens/GPU | k | Switch ms | Min-Hop / Switch | BW only / Switch | BATON / Switch | BATON ms |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 8 | 0.066023 | 1.741 | 1.816 | **1.131** | 0.074636 |
| 64 | 10 | 0.079369 | 1.675 | 1.992 | **1.094** | 0.086860 |
| 64 | 12 | 0.089999 | 1.659 | 2.222 | **1.063** | 0.095646 |
| 128 | 8 | 0.129801 | 1.663 | 1.698 | **1.078** | 0.139958 |
| 128 | 10 | 0.152299 | 1.691 | 1.894 | **1.058** | 0.161183 |
| 128 | 12 | 0.173368 | 1.688 | 2.001 | **1.040** | 0.180234 |
| 256 | 8 | 0.253353 | 1.643 | 1.568 | **1.054** | 0.266997 |
| 256 | 10 | 0.302211 | 1.641 | 1.703 | **1.047** | 0.316442 |
| 256 | 12 | 0.342823 | 1.645 | 1.819 | **1.032** | 0.353711 |

## ASTRA-Sim: 16 GPUs, dispatch + compute + combine

| Tokens/GPU | k | Switch ms | Min-Hop / Switch | BW only / Switch | BATON / Switch | BATON ms |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 8 | 0.193638 | 1.492 | 1.563 | **1.092** | 0.211331 |
| 64 | 10 | 0.236417 | 1.446 | 1.661 | **1.061** | 0.250835 |
| 64 | 12 | 0.272812 | 1.433 | 1.778 | **1.047** | 0.285678 |
| 128 | 8 | 0.385640 | 1.447 | 1.457 | **1.052** | 0.405592 |
| 128 | 10 | 0.462034 | 1.452 | 1.582 | **1.035** | 0.478083 |
| 128 | 12 | 0.532321 | 1.447 | 1.653 | **1.027** | 0.546649 |
| 256 | 8 | 0.755990 | 1.423 | 1.367 | **1.036** | 0.783517 |
| 256 | 10 | 0.916157 | 1.421 | 1.457 | **1.030** | 0.943293 |
| 256 | 12 | 1.058252 | 1.418 | 1.526 | **1.021** | 1.080454 |

## ASTRA-Sim: 32 GPUs, dispatch only

| Tokens/GPU | k | Switch ms | Min-Hop / Switch | BW only / Switch | BATON / Switch | BATON ms |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 8 | 0.077749 | 2.045 | 1.441 | **1.273** | 0.099035 |
| 64 | 10 | 0.093574 | 2.035 | 1.498 | **1.160** | 0.108418 |
| 64 | 12 | 0.110019 | 2.082 | 1.537 | **1.136** | 0.124893 |
| 128 | 8 | 0.152871 | 2.054 | 1.384 | **1.133** | 0.173192 |
| 128 | 10 | 0.184903 | 2.060 | 1.374 | **1.110** | 0.205231 |
| 128 | 12 | 0.215410 | 2.018 | 1.425 | **1.072** | 0.230825 |
| 256 | 8 | 0.300924 | 2.032 | 1.323 | **1.097** | 0.330145 |
| 256 | 10 | 0.363939 | 2.040 | 1.318 | **1.067** | 0.388091 |
| 256 | 12 | 0.424381 | 2.037 | 1.383 | **1.044** | 0.443266 |

## ASTRA-Sim: 32 GPUs, dispatch + compute + combine

| Tokens/GPU | k | Switch ms | Min-Hop / Switch | BW only / Switch | BATON / Switch | BATON ms |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 8 | 0.220195 | 1.725 | 1.308 | **1.183** | 0.260653 |
| 64 | 10 | 0.267491 | 1.708 | 1.319 | **1.106** | 0.295831 |
| 64 | 12 | 0.316371 | 1.727 | 1.354 | **1.096** | 0.346636 |
| 128 | 8 | 0.435781 | 1.727 | 1.249 | **1.094** | 0.476704 |
| 128 | 10 | 0.531543 | 1.723 | 1.249 | **1.070** | 0.568837 |
| 128 | 12 | 0.625377 | 1.692 | 1.292 | **1.042** | 0.651719 |
| 256 | 8 | 0.862224 | 1.703 | 1.204 | **1.064** | 0.917085 |
| 256 | 10 | 1.050953 | 1.704 | 1.210 | **1.045** | 1.098170 |
| 256 | 12 | 1.236329 | 1.696 | 1.258 | **1.031** | 1.275050 |

## Fast weighted-tree diagnostics

| GPUs | Tokens/GPU | k | Bandwidth tax | Maximum/average directed link |
|---:|---:|---:|---:|---:|
| 16 | 64 | 8 | 1.0024 | 1.2540 |
| 16 | 64 | 10 | 1.0006 | 1.2324 |
| 16 | 64 | 12 | 1.0002 | 1.1956 |
| 16 | 128 | 8 | 1.0023 | 1.1950 |
| 16 | 128 | 10 | 1.0005 | 1.1601 |
| 16 | 128 | 12 | 1.0001 | 1.1314 |
| 16 | 256 | 8 | 1.0023 | 1.1459 |
| 16 | 256 | 10 | 1.0004 | 1.1412 |
| 16 | 256 | 12 | 1.0001 | 1.1189 |
| 32 | 64 | 8 | 1.0816 | 1.3714 |
| 32 | 64 | 10 | 1.0458 | 1.2798 |
| 32 | 64 | 12 | 1.0257 | 1.2943 |
| 32 | 128 | 8 | 1.0820 | 1.2149 |
| 32 | 128 | 10 | 1.0457 | 1.2163 |
| 32 | 128 | 12 | 1.0247 | 1.1978 |
| 32 | 256 | 8 | 1.0823 | 1.1625 |
| 32 | 256 | 10 | 1.0458 | 1.1617 |
| 32 | 256 | 12 | 1.0248 | 1.1542 |

## Interpretation

BATON is the best expander mode in every tested ASTRA point. It
does not beat the switch, but it enters the 5% band at the following points:

- 16-GPU dispatch: 128/k=12 and 256/k=10,12.
- 16-GPU full path: 64/k=12; 128/k=10,12; and every 256-token point.
- 32-GPU dispatch: 256/k=12.
- 32-GPU full path: 128/k=12 and 256/k=10,12.

Higher k helps BATON because it exposes more reusable relay/tree
choices and lowers byte tax, especially for 32 GPUs. The bandwidth-tax-only
policy does not receive the same load-aware benefit and can become slower even
when its total bytes improve.

## Reproduction and validation

Run the resumable matrix with:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/paper_evaluation/inference/run_inference_weighted_tree_16_32.py \
  --stage all --jobs 4
```

The completed ASTRA phase took 549.8 seconds wall-clock. The slowest case group
was 32 GPUs, 256 tokens/GPU, full-forward at 356.7 seconds. All 432 ASTRA rows
completed. All 216 full-forward metadata files passed an exact matrix check:
the combine matrix equals the transpose of dispatch for every variant.

Compact reproducible artifacts are in `artifacts/weighted_tree_rerun/`:

- `configuration.json`
- `raw_results.csv`
- `summary.csv`
- `driver_timings.csv`

Generated traces and logs remain under `weighted_tree_rerun/` and are ignored
by git.
