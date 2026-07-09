# 16-Node MixNet ASTRA Results

These are dispatch-only ASTRA runs of the file-distribution study.  The
workload represents 5,120 logical tokens/rank with 512 routing samples and a
coalescing factor of 10; top-k is 8, hidden size is 7,168 BF16 values, and EP
packets are 1,000 KiB.  The graph search used two random restarts and 2,000
edge-swap iterations; the weighted-expander cost trainer used five updates.

## Measured file (`s=1`)

| Design | ASTRA wall time (ms) | BW tax | Link spread |
| --- | ---: | ---: | ---: |
| Weighted relay expander | 4.944 | 1.003 | 1.096 |
| 100 GB/s shared switch | 4.874 | 1.000 | 1.165 |
| Optimized degree-8 graph, naive routing | 8.556 | 1.456 | 1.309 |
| Degree-6 graph + 25 GB/s switch port | 11.523 | 1.000 | 1.652* |

The weighted relay expander is 1.4% slower than the flat switch on the
measured file.  The traffic-specialized degree-8 graph pays a 45.6% byte tax
because it routes each non-neighbour independently.  The MixNet case has no
byte tax under the switch-relative injection accounting, but its 25 GB/s
fallback port dominates its 11.523 ms completion time.

`*` MixNet spread is capacity-normalized (`bytes / GB/s`) because graph and
switch ports have different bandwidths.

## Skew needed to match a measured-file MixNet baseline

Each skewed file transforms every source row as `p_i**s / sum_j(p_j**s)`.
The comparison below keeps the MixNet baseline on the measured file and asks
how much skew is needed for the weighted expander to have the same wall time.

| Target on measured file | Target wall time | Matching skewed expander file | Expander wall time | BW tax | Spread |
| --- | ---: | ---: | ---: | ---: | ---: |
| Optimized degree-8 naive graph | 8.556 ms | `s=10` | 8.373 ms | 1.002 | 1.871 |
| Degree-6 + switch MixNet | 11.523 ms | `s=20` | 11.676 ms | 1.001 | 2.587 |

The complete machine-readable table and ASTRA logs are generated in the
ignored `output/` directory by `run_astra_comparison.py`.
