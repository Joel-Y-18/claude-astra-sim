# 64-GPU Full-MoE Inference Results

This experiment completes the 16/32-GPU inference matrix with the matching
64-GPU degree-8 expander. It evaluates existing training weights at small
inference batches; it does not train or tune weights on inference traffic.
The canonical combined result and final figure are documented in
[`RESULTS_INFERENCE_FULL_MOE_16_32_64.md`](RESULTS_INFERENCE_FULL_MOE_16_32_64.md).

## Configuration

- 64 GPUs, 256 experts, four experts per GPU, degree-8 optimized expander.
- 64, 128, and 256 unique tokens per GPU before top-k multiplication.
- Top-k 8, 10, and 12; held-out file traffic; three evaluation seeds.
- Switch, Min-Hop (`expander_no_opt`), and fully optimized BATON.
- Canonical V5.5 degree-8 uniform-trained MC1 x 1,000 weights, reused
  unchanged across inference token counts.
- Full MoE pass: dispatch, sized expert compute, and combine.
- Hidden size 7,168, intermediate size 2,048, BF16, and 14-KiB packets.

## ASTRA-Sim Wall Time

Values are three-seed means. Ratios are paired per-seed policy/switch means.

| Tokens/GPU | k | Switch (ms) | BATON (ms) | BATON/Switch | Min-Hop (ms) | Min-Hop/Switch |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 8 | 0.233763 | 0.319424 | 1.367 | 0.482363 | 2.064 |
| 64 | 10 | 0.288400 | 0.363468 | 1.260 | 0.583052 | 2.022 |
| 64 | 12 | 0.341315 | 0.409521 | 1.200 | 0.691887 | 2.028 |
| 128 | 8 | 0.460104 | 0.583730 | 1.269 | 0.924845 | 2.010 |
| 128 | 10 | 0.569837 | 0.697960 | 1.225 | 1.122945 | 1.971 |
| 128 | 12 | 0.673465 | 0.786132 | 1.167 | 1.341188 | 1.991 |
| 256 | 8 | 0.922443 | 1.137504 | 1.233 | 1.848713 | 2.006 |
| 256 | 10 | 1.134883 | 1.361765 | 1.200 | 2.264799 | 1.997 |
| 256 | 12 | 1.344635 | 1.529590 | 1.138 | 2.665227 | 1.983 |

All 81 ASTRA rows completed: three token counts, three top-k values, three
policies, and three seeds. Compact current results are in
`reproducibility2/inference/results/mc1_t1000/64/`; generated traces and logs
remain under `reproducibility2/inference/output/`.

## Reproduction

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/paper_evaluation/inference/run_inference_full_moe_64.py --jobs 3
```

The driver is resumable and passes the existing degree-8 weight directory to
every BATON case. It contains no weight-training stage.
