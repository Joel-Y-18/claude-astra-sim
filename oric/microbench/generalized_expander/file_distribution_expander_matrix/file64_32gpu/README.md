# 32-GPU Expander With 64 Experts

This is the measured 64-expert file-distribution evaluation: 32 GPUs, 64
experts, and two experts per GPU. It uses the optimized degree-8,
diameter-two expander, 5,120 tokens per GPU, hidden size 7,168, BF16, 1,000
KiB expert-parallel packets, and seed `0xdeadbeef`.

Traffic comes from
`traffic_matrix_32experts_per_iteration.json`; despite its historical file
name, its metadata specifies 32 ranks and 64 experts. Every trained-weight
case has its own artifact for the exact top-k and workload.

## Dispatch Time

| Top-k | Shared switch | Independent two-hop routing | Staged relay round-robin | Staged relay trained weights |
|---:|---:|---:|---:|---:|
| 8 | 6.245283 ms | 12.483762 ms (+99.89%) | 7.995621 ms (+28.03%) | **7.190483 ms (+15.13%)** |
| 10 | 7.656955 ms | 15.263800 ms (+99.35%) | 9.593145 ms (+25.29%) | **8.161791 ms (+6.59%)** |
| 12 | 8.983750 ms | 18.030075 ms (+100.70%) | 10.933319 ms (+21.70%) | **9.502611 ms (+5.78%)** |

## Dispatch Bandwidth Tax

Bandwidth tax is total physical bytes per direction relative to the shared
switch.

| Top-k | Independent two-hop routing | Staged relay round-robin | Staged relay trained weights |
|---:|---:|---:|---:|
| 8 | +74.19% | +9.45% | +9.47% |
| 10 | +74.18% | +4.69% | +4.69% |
| 12 | +74.15% | +2.23% | +2.23% |

## Dispatch, Expert Computation, And Combine

| Top-k | Shared switch | Independent two-hop routing | Staged relay round-robin | Staged relay trained weights |
|---:|---:|---:|---:|---:|
| 8 | 17.807463 ms | 30.284421 ms (+70.07%) | 21.084329 ms (+18.40%) | **19.695071 ms (+10.60%)** |
| 10 | 21.959500 ms | 37.173190 ms (+69.28%) | 25.525970 ms (+16.24%) | **22.969172 ms (+4.60%)** |
| 12 | 25.918661 ms | 44.011311 ms (+69.81%) | 29.470912 ms (+13.71%) | **26.924295 ms (+3.88%)** |

The complete phase is non-pipelined: dispatch completes, then sized expert
computation runs, then combine reverses the exact per-token routing tree.

Machine-readable results are in `dispatch_results.csv` and
`full_forward_results.csv`. Reproduce either phase with:

```bash
PYTHONPYCACHEPREFIX=/private/tmp/codex_pycache \
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/generalized_expander/file_distribution_expander_matrix/run_32gpu_64experts.py \
  --phase dispatch
```

Use `--phase both` for dispatch, expert computation, and combine.
