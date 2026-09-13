# Physical 3D Megatron/NCCL reconfiguration emulation

> **TLOS2 Experiment 4 input.** This is separate from TLOS1 simulation results
> and from the standalone BATON microbenchmark paper. See
> `../RESULTS_INDEX.md` for the authoritative result-set map.

Source: user-supplied results screenshot. The screenshot does not specify the
unit of the reported times, hardware, NCCL version, repetition count, warm-up
policy, or the exact reconfiguration mechanism. Those fields remain explicitly
unspecified in the CSV rather than inferred.

| Parallelism / microbatches | Vanilla | 0 ms | 0.1 ms | 8 ms |
|---|---:|---:|---:|---:|
| TP=2, PP=2, DP=2; 8 mb | 11.2803 | 11.1926 | 11.2000 | 11.3994 |
| TP=4, PP=2, DP=1; 8 mb | 6.4950 | 6.5200 | 6.5223 | 6.7185 |
| TP=2, PP=2, DP=2; 16 mb | 22.5784 | 22.3864 | 22.3921 | 22.7918 |
| TP=4, PP=2, DP=1; 16 mb | 12.9976 | 13.0431 | 13.0432 | 13.4376 |

The 8-ms configuration changes the reported time relative to Vanilla by
+1.056%, +3.441%, +0.945%, and +3.385%, respectively, in table order.
These are point estimates only; no variance or repetition count was supplied.
