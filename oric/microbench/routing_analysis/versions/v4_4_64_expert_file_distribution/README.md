# V4.4: 64-Expert File-Distribution Evaluation

This version corrects the 32-GPU file-distribution evaluation to use the
available measured 64-expert traffic matrix, with two experts per GPU. V4.3
used the explicitly extrapolated 256-expert matrix and remains recorded as a
separate historical scenario.

Common configuration:

- optimized degree-8, diameter-two 32-GPU topology;
- 64 experts, two experts per GPU, and 5,120 tokens per GPU;
- top-k 8, 10, and 12;
- hidden size 7,168, BF16, and 1,000 KiB expert-parallel packets;
- seed `0xdeadbeef`;
- separate exact-workload weight training for every top-k.

## Dispatch Time

| Top-k | Shared switch | Independent two-hop routing | Staged relay round-robin | Staged relay trained weights |
|---:|---:|---:|---:|---:|
| 8 | 6.245283 ms | 12.483762 ms (+99.89%) | 7.995621 ms (+28.03%) | **7.190483 ms (+15.13%)** |
| 10 | 7.656955 ms | 15.263800 ms (+99.35%) | 9.593145 ms (+25.29%) | **8.161791 ms (+6.59%)** |
| 12 | 8.983750 ms | 18.030075 ms (+100.70%) | 10.933319 ms (+21.70%) | **9.502611 ms (+5.78%)** |

## Complete Forward Time

This phase contains dispatch, sized expert computation, and combine.

| Top-k | Shared switch | Independent two-hop routing | Staged relay round-robin | Staged relay trained weights |
|---:|---:|---:|---:|---:|
| 8 | 17.807463 ms | 30.284421 ms (+70.07%) | 21.084329 ms (+18.40%) | **19.695071 ms (+10.60%)** |
| 10 | 21.959500 ms | 37.173190 ms (+69.28%) | 25.525970 ms (+16.24%) | **22.969172 ms (+4.60%)** |
| 12 | 25.918661 ms | 44.011311 ms (+69.81%) | 29.470912 ms (+13.71%) | **26.924295 ms (+3.88%)** |

Training includes fixed direct traffic, fixed source two-hop traffic, fixed
single-relay traffic, and trainable multiple-relay traffic. The full phase is
ordered without overlap between dispatch, expert computation, and combine.

Scripts, exact weights, traces, logs, byte counts, and machine-readable
results are in
[`../../../generalized_expander/file_distribution_expander_matrix/file64_32gpu/`](../../../generalized_expander/file_distribution_expander_matrix/file64_32gpu/).
