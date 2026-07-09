# 16-/32-Node MixNet Evaluation

Run the reproducible dispatch-only evaluation with:

```bash
MPLCONFIGDIR=/private/tmp/matplotlib \
python3 \
  oric/microbench/paper_evaluation/run_mixnet_evaluation.py --mode all
```

It follows the EP microbenchmark convention: a token-precise dispatch trace,
ASTRA maximum-rank wall time, and byte matrices recorded from the exact emitted
trace. Every workload is the measured file distribution (`s=1`) or a more
skewed version of that file (`p_i**s / sum_j p_j**s`); uniform traffic is not
part of this evaluation.

For both 16 and 32 nodes it runs the switch, the weighted relay expander, the
traffic-specialized degree-8 graph with naive shortest paths, and the MixNet
hybrid (six 12.5 GB/s graph ports plus one 25 GB/s switch port).

Both scales use 256 experts, top-k 8, 5,120 logical tokens/rank, hidden size
7,168 BF16 values, and 1,000 KiB EP packets. To keep ASTRA tractable, traces
use 512 token-routing samples with coalescing factor 10; all emitted byte
counts retain the full logical-token volume. `BW tax` is total trace wire
bytes divided by the flat-switch logical byte count. `Spread` is the largest
directed physical-link load divided by the average nonzero directed-link load;
the hybrid normalizes each link by its bandwidth before taking that ratio.

Outputs land under `artifacts/mixnet/{16n,32n}`. The script creates three
grouped bar charts for the original file (wall time, BW tax, and spread) and a
six-panel red heatmap figure. The first two panels are the original measured
file projected to 16- and 32-node endpoint matrices; the other four are the
16/32 endpoint traffic matrices at skewed expander files whose wall time
matches the direct and hybrid MixNet baselines. Darker red means more traffic
and a shared colorbar is in MB.

The label “MixNet fully direct-connect” denotes the traffic-specialized
degree-8 direct graph. It is not an all-pairs fully connected network:
non-neighbour traffic follows independent shortest paths and receives neither
token-tree relay reuse nor online load balancing.

## Completed original-file results

| Nodes | Design | ASTRA wall (ms) | BW tax | Spread |
| ---: | --- | ---: | ---: | ---: |
| 16 | Switch | 4.874 | 1.000 | 1.165 |
| 16 | Expander + routing | 4.944 | 1.003 | 1.096 |
| 16 | MixNet fully direct-connect | 8.556 | 1.456 | 1.309 |
| 16 | MixNet hybrid | 11.523 | 1.000 | 1.652* |
| 32 | Switch | 5.693 | 1.000 | 1.326 |
| 32 | Expander + routing | 6.343 | 1.086 | 1.132 |
| 32 | MixNet fully direct-connect | 13.797 | 1.802 | 1.483 |
| 32 | MixNet hybrid | 18.312 | 1.000 | 2.206* |

`*` Hybrid spread is capacity-normalized as described above.

The selected skewed-expander files that match original-file MixNet wall time
are `s=10` (8.373 ms) and `s=20` (11.676 ms) for the 16-node direct and
hybrid cases, respectively; at 32 nodes they are `s=10` (13.637 ms) and
`s=13` (17.983 ms). The heatmap figure renders those four matched endpoint
traffic matrices plus original measured-file 16- and 32-node endpoint
matrices.
