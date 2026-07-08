# V4.3: Extrapolated 256-Expert File-Distribution Evaluation

This historical version records the optimized-expander comparison for 16 and
32 GPUs using an explicitly extrapolated 256-expert distribution. It is not
the canonical measured 64-expert case; that correction is recorded in V4.4.

Both dispatch-only and complete forward-phase results are recorded. The
complete forward phase contains dispatch, sized expert computation, and
combine. Neither evaluation includes backward communication or computation.

Common configuration:

- optimized degree-8, diameter-two topology for each GPU count;
- 256 experts, 5,120 tokens per GPU, hidden size 7,168, BF16;
- top-k 8, 10, and 12;
- 100 GB/s endpoint bandwidth and 1,000 KiB expert-parallel packets;
- seed `0xdeadbeef`;
- 32-GPU sources repeat the distribution file's 16 rank profiles;
- each weighted case is trained for its exact topology, GPU count, top-k,
  traffic file, token count, and seed.

## 16-GPU Dispatch Time

| Top-k | Shared switch | Independent two-hop routing | Staged relay round-robin | Staged relay trained weights |
|---:|---:|---:|---:|---:|
| 8 | 4.905881 ms | 7.968497 ms (+62.43%) | 5.292207 ms (+7.87%) | **4.907151 ms (+0.03%)** |
| 10 | 5.810995 ms | 9.365395 ms (+61.17%) | 6.103575 ms (+5.03%) | **5.810199 ms (-0.01%)** |
| 12 | 6.544116 ms | 10.612056 ms (+62.16%) | 6.871395 ms (+5.00%) | **6.537909 ms (-0.09%)** |

## 32-GPU Dispatch Time

| Top-k | Shared switch | Independent two-hop routing | Staged relay round-robin | Staged relay trained weights |
|---:|---:|---:|---:|---:|
| 8 | 5.747949 ms | 11.779579 ms (+104.94%) | 7.225509 ms (+25.71%) | **6.403181 ms (+11.40%)** |
| 10 | 6.989138 ms | 14.314184 ms (+104.81%) | 8.754273 ms (+25.26%) | **7.617441 ms (+8.99%)** |
| 12 | 8.086867 ms | 16.617119 ms (+105.48%) | 10.030771 ms (+24.04%) | **8.660301 ms (+7.09%)** |

Training accounts for direct traffic, source-to-relay residual traffic, and
relay-to-destination traffic. Weights primarily improve physical-link balance;
they do not materially change total bytes.

## Complete Forward Phase

The compute model charges `6 * 7168 * 2048 = 88,080,384` operations for each
token-expert application at the configured 800 tera-operations/s per rank.
Staged combine reverses each exact per-token dissemination tree and performs
token-local joins.

### 16-GPU Complete Forward Time

| Top-k | Shared switch | Independent two-hop routing | Staged relay round-robin | Staged relay trained weights |
|---:|---:|---:|---:|---:|
| 8 | 14.782901 ms | 20.941536 ms (+41.66%) | 15.588956 ms (+5.45%) | **14.819844 ms (+0.25%)** |
| 10 | 17.778196 ms | 24.979688 ms (+40.51%) | 18.456048 ms (+3.81%) | **17.763864 ms (-0.08%)** |
| 12 | 20.515750 ms | 28.733550 ms (+40.06%) | 21.252228 ms (+3.59%) | **20.536478 ms (+0.10%)** |

### 32-GPU Complete Forward Time

| Top-k | Shared switch | Independent two-hop routing | Staged relay round-robin | Staged relay trained weights |
|---:|---:|---:|---:|---:|
| 8 | 16.394386 ms | 28.514265 ms (+73.93%) | 19.398528 ms (+18.32%) | **17.761767 ms (+8.34%)** |
| 10 | 20.122347 ms | 34.828271 ms (+73.08%) | 23.689622 ms (+17.73%) | **21.441733 ms (+6.56%)** |
| 12 | 23.618113 ms | 40.653064 ms (+72.13%) | 27.494231 ms (+16.41%) | **24.827178 ms (+5.12%)** |

The phase model is deliberately non-pipelined: each rank waits for all its
dispatch receives, executes one full expert-compute block, and then begins
combine. Therefore these results model complete phase ordering, not streaming
overlap between dispatch, expert computation, and combine.

The isolated runner, traces, six exact-case weight artifacts, raw logs,
bandwidth-tax tables, and machine-readable results are in
[`../../../generalized_expander/file_distribution_expander_matrix/`](../../../generalized_expander/file_distribution_expander_matrix/).
