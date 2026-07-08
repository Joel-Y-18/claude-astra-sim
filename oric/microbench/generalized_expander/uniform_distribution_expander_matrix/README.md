# Expert-Count And Distribution Study

This study uses the optimized degree-8, diameter-two 32-GPU expander, 5,120
tokens per GPU, hidden size 7,168, BF16, 1,000 KiB expert-parallel packets,
and seed `0xdeadbeef`. Unless stated otherwise, results use 32 GPUs. Each
weighted result uses weights trained for its exact
expert count, top-k, distribution, topology, token count, and seed.

Uniform traffic uses a Dirichlet distribution with alpha 1,000,000. The
128-expert file case uses
`traffic_matrix_32ranks_128experts_per_iteration.json`: 32 source rows made by
summing consecutive groups of four rows from the existing 128-rank file. The
original 128-expert file is explicitly extrapolated from 64x64 traffic, so
all 128-expert file results are also labeled extrapolated.

## 16 GPUs, 64 Experts, File Traffic

The measured 64x64 source is grouped into 16 GPU source profiles by summing
each consecutive group of four rows. Each GPU owns four experts.

| Phase | Top-k | Shared switch | Independent two-hop routing | Staged relay round-robin | Staged relay trained weights |
|---|---:|---:|---:|---:|---:|
| Dispatch | 8 | 5.090 ms | 8.418 ms (+65.40%) | 5.455 ms (+7.18%) | **5.078 ms (-0.22%)** |
| Dispatch | 10 | 6.062 ms | 9.938 ms (+63.93%) | 6.479 ms (+6.88%) | **6.069 ms (+0.12%)** |
| Dispatch | 12 | 6.820 ms | 11.306 ms (+65.78%) | 7.221 ms (+5.88%) | **6.912 ms (+1.34%)** |
| Dispatch, computation, and combine | 8 | 15.141 ms | 21.834 ms (+44.20%) | 15.801 ms (+4.36%) | **15.151 ms (+0.07%)** |
| Dispatch, computation, and combine | 10 | 18.280 ms | 26.110 ms (+42.84%) | 19.071 ms (+4.33%) | **18.258 ms (-0.12%)** |
| Dispatch, computation, and combine | 12 | 21.067 ms | 30.070 ms (+42.73%) | 21.795 ms (+3.45%) | **21.166 ms (+0.47%)** |

## 64 Experts, Uniform Traffic

| Phase | Top-k | Shared switch | Independent two-hop routing | Staged relay round-robin | Staged relay trained weights |
|---|---:|---:|---:|---:|---:|
| Dispatch | 8 | 5.710 ms | 11.770 ms (+106.14%) | 6.822 ms (+19.48%) | **6.326 ms (+10.79%)** |
| Dispatch | 10 | 6.929 ms | 14.468 ms (+108.80%) | 8.201 ms (+18.35%) | **7.591 ms (+9.55%)** |
| Dispatch | 12 | 8.149 ms | 17.130 ms (+110.21%) | 9.668 ms (+18.64%) | **8.753 ms (+7.42%)** |
| Dispatch, computation, and combine | 8 | 15.690 ms | 28.048 ms (+78.77%) | 18.127 ms (+15.53%) | **17.173 ms (+9.45%)** |
| Dispatch, computation, and combine | 10 | 19.345 ms | 34.562 ms (+78.66%) | 22.007 ms (+13.76%) | **20.856 ms (+7.81%)** |
| Dispatch, computation, and combine | 12 | 22.938 ms | 41.019 ms (+78.83%) | 26.090 ms (+13.74%) | **24.300 ms (+5.94%)** |

## 128 Experts, Extrapolated File Traffic

| Phase | Top-k | Shared switch | Independent two-hop routing | Staged relay round-robin | Staged relay trained weights |
|---|---:|---:|---:|---:|---:|
| Dispatch | 8 | 5.928 ms | 12.192 ms (+105.68%) | 7.343 ms (+23.87%) | **6.518 ms (+9.96%)** |
| Dispatch | 10 | 7.215 ms | 14.905 ms (+106.58%) | 8.439 ms (+16.97%) | **7.632 ms (+5.79%)** |
| Dispatch | 12 | 8.345 ms | 17.382 ms (+108.30%) | 9.564 ms (+14.61%) | **8.689 ms (+4.13%)** |
| Dispatch, computation, and combine | 8 | 16.970 ms | 29.529 ms (+74.00%) | 19.829 ms (+16.84%) | **18.183 ms (+7.14%)** |
| Dispatch, computation, and combine | 10 | 20.778 ms | 36.220 ms (+74.31%) | 23.147 ms (+11.40%) | **21.675 ms (+4.32%)** |
| Dispatch, computation, and combine | 12 | 24.347 ms | 42.432 ms (+74.28%) | 26.794 ms (+10.05%) | **25.046 ms (+2.87%)** |

## 128 Experts, Uniform Traffic

| Phase | Top-k | Shared switch | Independent two-hop routing | Staged relay round-robin | Staged relay trained weights |
|---|---:|---:|---:|---:|---:|
| Dispatch | 8 | 5.662 ms | 11.476 ms (+102.68%) | 6.670 ms (+17.80%) | **6.238 ms (+10.17%)** |
| Dispatch | 10 | 6.787 ms | 13.944 ms (+105.43%) | 8.000 ms (+17.87%) | **7.349 ms (+8.28%)** |
| Dispatch | 12 | 7.891 ms | 16.306 ms (+106.64%) | 9.275 ms (+17.54%) | **8.427 ms (+6.78%)** |
| Dispatch, computation, and combine | 8 | 15.456 ms | 27.422 ms (+77.42%) | 17.876 ms (+15.66%) | **16.983 ms (+9.88%)** |
| Dispatch, computation, and combine | 10 | 18.901 ms | 33.487 ms (+77.17%) | 21.655 ms (+14.57%) | **20.355 ms (+7.69%)** |
| Dispatch, computation, and combine | 12 | 22.351 ms | 39.334 ms (+75.98%) | 25.327 ms (+13.31%) | **23.647 ms (+5.80%)** |

The complete-forward phase is non-pipelined: dispatch, sized expert
computation, then combine over the reverse token tree. Machine-readable CSVs,
traces, filtered rank-wall-time logs, and weights are retained in
`file64_16gpu/`, `uniform64_32gpu/`, `file128_32gpu/`, and
`uniform128_32gpu/`.

`build_32rank_128expert_distribution.py` reproduces the derived 128-expert
file. `build_grouped_source_distribution.py` produces grouped source files
for other GPU counts. `run_32gpu_64experts.py` runs any listed GPU count,
expert count, and distribution.
