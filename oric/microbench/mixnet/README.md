# 16-/32-Node MixNet ASTRA Comparison

[`run_astra_comparison.py`](run_astra_comparison.py) is the authoritative
comparison. It uses only the measured file distribution (`s=1`) and derived,
*more skewed file distributions* (`s>1`); it never uses a uniform workload.
The completed 16-node [ASTRA result table](RESULTS.md) spells out the
measured-file comparison and the two skewed-file wall-time matches. For the
canonical side-by-side 16-/32-node tables and figures, use the
[paper-evaluation wrapper](../paper_evaluation/MIXNET_EVALUATION.md).

Every run reports ASTRA dispatch wall time, bandwidth tax relative to the
flat-switch logical-byte baseline, and maximum/average physical-link spread.

| Design | Routing and bandwidth |
| --- | --- |
| `expander_weighted_tree` | Canonical degree-8 expander; generalized optimized relay tree with trained static link costs plus source-local load balancing. |
| `switch` | Flat 100 GB/s shared-switch baseline. |
| `optimized_graph_8_naive` | Traffic-specialized degree-8 graph; independent shortest paths and no online load balancer. |
| `mixnet_6_plus_switch` | Traffic-specialized degree-6 graph with 6 × 12.5 GB/s graph ports plus one 25 GB/s switch port. Graph only for direct neighbours; all other traffic uses the switch. |

The MixNet graph and switch are independent resources. The runner executes one
ASTRA dispatch trace for each and takes the maximum wall time, which is their
parallel-composition completion time for this dispatch-only workload. Its
reported spread is capacity-normalized (`bytes / GB/s`), because its switch
port has double the graph-link bandwidth.

## Run

```bash
PYTHONPYCACHEPREFIX=/private/tmp/codex_pycache \
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/mixnet/run_astra_comparison.py \
  --nodes 16 \
  --skew-exponents 1,10,20
```

Pass `--nodes 32` for the canonical 32-node degree-8 graph and matching
32-GPU ASTRA system/network configurations. The paper wrapper runs both scales
and produces the comparison figures in one command.

`s=1` is the unmodified file. For `s>1`, every source row is transformed as
`p_i**s / sum_j(p_j**s)`, preserving expert ordering while increasing skew.
The default uses 512 routing samples with a coalescing factor of 10 to retain
the 5,120 logical tokens/rank byte volume while keeping ASTRA traces tractable.

Outputs are under `oric/microbench/mixnet/output/`: `results.csv`,
`summary.json`, the derived files, graph artifacts, trained costs, and ASTRA
logs.
