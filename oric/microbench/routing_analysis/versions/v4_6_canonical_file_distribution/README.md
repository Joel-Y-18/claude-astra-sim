# V4.6: Canonical File-Distribution Results

The final presentation uses these two system sizes:

- 16-GPU degree-8 expander with 64 experts, four experts per GPU;
- 32-GPU degree-8 expander with 128 experts, four experts per GPU.

Both use file traffic, 5,120 tokens per GPU, hidden size 7,168, BF16, 1,000
KiB expert-parallel packets, and seed `0xdeadbeef`. Every weighted case is
trained independently for its exact system size and top-k.

The 16-GPU input is derived from the measured 64x64 file by summing each
consecutive group of four source rows. The 32-GPU input is derived in the
same way from the available 128x128 file, but that source explicitly states
that it was extrapolated from 64x64 traffic.

## Dispatch Time

| GPUs and experts | Top-k | Shared switch | Independent two-hop routing | Staged relay round-robin | Staged relay trained weights |
|---|---:|---:|---:|---:|---:|
| 16 GPUs, 64 experts | 8 | 5.090 ms | 8.418 ms (+65.40%) | 5.455 ms (+7.18%) | **5.078 ms (-0.22%)** |
| 16 GPUs, 64 experts | 10 | 6.062 ms | 9.938 ms (+63.93%) | 6.479 ms (+6.88%) | **6.069 ms (+0.12%)** |
| 16 GPUs, 64 experts | 12 | 6.820 ms | 11.306 ms (+65.78%) | 7.221 ms (+5.88%) | **6.912 ms (+1.34%)** |
| 32 GPUs, 128 experts | 8 | 5.928 ms | 12.192 ms (+105.68%) | 7.343 ms (+23.87%) | **6.518 ms (+9.96%)** |
| 32 GPUs, 128 experts | 10 | 7.215 ms | 14.905 ms (+106.58%) | 8.439 ms (+16.97%) | **7.632 ms (+5.79%)** |
| 32 GPUs, 128 experts | 12 | 8.345 ms | 17.382 ms (+108.30%) | 9.564 ms (+14.61%) | **8.689 ms (+4.13%)** |

## Dispatch, Expert Computation, And Combine

| GPUs and experts | Top-k | Shared switch | Independent two-hop routing | Staged relay round-robin | Staged relay trained weights |
|---|---:|---:|---:|---:|---:|
| 16 GPUs, 64 experts | 8 | 15.141 ms | 21.834 ms (+44.20%) | 15.801 ms (+4.36%) | **15.151 ms (+0.07%)** |
| 16 GPUs, 64 experts | 10 | 18.280 ms | 26.110 ms (+42.84%) | 19.071 ms (+4.33%) | **18.258 ms (-0.12%)** |
| 16 GPUs, 64 experts | 12 | 21.067 ms | 30.070 ms (+42.73%) | 21.795 ms (+3.45%) | **21.166 ms (+0.47%)** |
| 32 GPUs, 128 experts | 8 | 16.970 ms | 29.529 ms (+74.00%) | 19.829 ms (+16.84%) | **18.183 ms (+7.14%)** |
| 32 GPUs, 128 experts | 10 | 20.778 ms | 36.220 ms (+74.31%) | 23.147 ms (+11.40%) | **21.675 ms (+4.32%)** |
| 32 GPUs, 128 experts | 12 | 24.347 ms | 42.432 ms (+74.28%) | 26.794 ms (+10.05%) | **25.046 ms (+2.87%)** |

The complete-forward model orders dispatch, sized expert computation, and
combine without phase overlap. Full byte counts, auxiliary uniform results,
weights, traces, logs, and machine-readable CSVs are in
[`../../../generalized_expander/uniform_distribution_expander_matrix/`](../../../generalized_expander/uniform_distribution_expander_matrix/).
