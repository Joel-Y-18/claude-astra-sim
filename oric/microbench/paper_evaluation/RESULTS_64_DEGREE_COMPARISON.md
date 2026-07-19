# 64-Node Degree-8 Versus Degree-16 File-Traffic Comparison

This is the controlled 64-node ASTRA-sim comparison. Both expander degrees
use the same held-out file-distribution workload and the same aggregate
injection bandwidth. Offline weights are trained only on uniform Monte Carlo
workloads; the evaluation traffic file is never supplied to the optimizer.

## Configuration

- 64 routing nodes, 256 experts (four experts/node)
- 5,120 unique tokens/node; top-k 8, 10, 12, and 16
- Held-out evaluation: `traffic_matrix_256experts_per_iteration.json`
- Dispatch only; hidden size 7,168; bf16; EP packet size 1,000 KiB
- Degree 8: eight 12.5 GB/s ports/node
- Degree 16: sixteen 6.25 GB/s ports/node
- Both expanders therefore have 100 GB/s aggregate injection/node
- Switch: three seeds (`0xdeadbeef`, `0xcafebabe`, `0x12345678`)
- Expander categories: one seed (`0xdeadbeef`), as requested
- Weighted-tree training: uniform traffic, 10,000 tokens/node, training seed
  `0x0badf00d`, 16 deterministic Monte Carlo workloads per optimizer point,
  three updates per stage, and one continuation stage

The switch is topology-independent and is simulated once, then reused for
both degree rows. Every ratio below divides a single-seed expander result by
the aggregate three-seed switch mean; it is not a mean of per-seed ratios.

## ASTRA-sim wall-time table

Parentheses contain time divided by the matching switch mean.
`Piggyback` is the distance-reduction tree without physical-link load
balancing. `Weighted tree` adds source-private projected edge counters and
distribution-independent static directed-edge costs.

| Degree | Top-k | Switch mean (3 seeds) | No opt (1 seed) | Piggyback (1 seed) | Weighted tree (1 seed) |
|---:|---:|---:|---:|---:|---:|
| 8 | 8 | 6.573348 ms | 16.149411 ms (2.4568x) | 9.498027 ms (1.4449x) | 8.018541 ms (1.2199x) |
| 16 | 8 | 6.573348 ms | 14.206260 ms (2.1612x) | 8.778729 ms (1.3355x) | 6.983310 ms (1.0624x) |
| 8 | 10 | 8.070612 ms | 19.973613 ms (2.4749x) | 11.228487 ms (1.3913x) | 9.366237 ms (1.1605x) |
| 16 | 10 | 8.070612 ms | 17.480664 ms (2.1660x) | 10.697970 ms (1.3255x) | 8.310957 ms (1.0298x) |
| 8 | 12 | 9.582168 ms | 23.594973 ms (2.4624x) | 12.854661 ms (1.3415x) | 10.545971 ms (1.1006x) |
| 16 | 12 | 9.582168 ms | 20.631246 ms (2.1531x) | 13.135429 ms (1.3708x) | 9.780770 ms (1.0207x) |
| 8 | 16 | 12.370871 ms | **OOM at 31.28 GiB** | 15.729975 ms (1.2715x) | 12.958301 ms (1.0475x) |
| 16 | 16 | 12.370871 ms | 26.707696 ms (2.1589x) | 19.931881 ms (1.6112x) | 12.569058 ms (1.0160x) |

The degree-8 k=16 no-opt trace was attempted in isolation with no concurrent
generator or ASTRA container. It was killed with exit 137 after 1,040.5 host
seconds because its independent-shortest-path event graph exceeded the Docker
VM's 31.28 GiB allocation. The table deliberately leaves that cell missing;
it does not substitute the older uniform-traffic result. Completing it
requires a larger Docker memory allocation or a separately validated compact
trace representation.

## Interpretation

Degree 16 materially improves the fully optimized tree at k=8/10/12: its
switch slowdowns are 6.24%, 2.98%, and 2.07%, versus 21.99%, 16.05%, and
10.06% for degree 8. By k=16 both weighted trees are close to switch: degree
16 is 1.60% slower and degree 8 is 4.75% slower.

Higher degree alone does not fix an unbalanced tree. Degree-16 piggybacking
without link balancing is 61.12% slower than switch at k=16, while adding the
weighted source-local balancer reduces that to 1.60%. This is why degree,
multicast reuse, and load placement must be evaluated separately.

## Derived Full-MoE Degree Figure

The paper's canonical full-MoE degree figure is
`full_moe_size_64_degree_impact_combined_spread_bw_aspect`. It covers top-k
8, 10, and 12. The Switch and degree-8 BATON points are measured `phase=both`
ASTRA results from
`artifacts/training_full_forward_16_32_64_degree8/summary.csv`.

Degree 16 was measured with ASTRA for dispatch only. Its full-MoE point keeps
the measured expert-compute component fixed and uses the exact reverse tree
for combine:

```text
compute(k) = degree8_full_moe(k) - 2 * degree8_dispatch(k)
degree16_full_moe(k) = 2 * degree16_dispatch(k) + compute(k)
```

Therefore, the degree-16 line is a controlled construction, not a separately
measured degree-16 `phase=both` ASTRA run.

| Top-k | Switch full MoE | BATON degree 8 | BATON degree 16 | Degree-8 overhead | Degree-16 overhead |
|---:|---:|---:|---:|---:|---:|
| 8 | 18.458215 ms | 21.246675 ms | 19.176213 ms | 15.1% | 3.9% |
| 10 | 22.797419 ms | 25.246280 ms | 23.135720 ms | 10.7% | 1.5% |
| 12 | 27.129472 ms | 29.116475 ms | 27.586073 ms | 7.3% | 1.7% |

The exact construction and its relationship to the other two training figures
are frozen in
[`CANONICAL_TRAINING_FIGURES.md`](CANONICAL_TRAINING_FIGURES.md).

## Weight-training convergence

These are selected degree-8 uniform-training objectives. `Worst` is the
largest spread among the 16 Monte Carlo workloads at the selected point, not
an evaluation-file result.

| Top-k | Selected stage | Mean spread | Worst spread |
|---:|---|---:|---:|
| 8 | continuation | 1.092692 | 1.103951 |
| 10 | continuation | 1.075219 | 1.087403 |
| 12 | continuation | 1.057681 | 1.068443 |
| 16 | continuation | 1.028133 | 1.036927 |

Degree-16 training convergence is recorded in
[`RESULTS_64_DEGREE16_UNIFORM_WEIGHTS.md`](RESULTS_64_DEGREE16_UNIFORM_WEIGHTS.md).

## Reproduction and artifacts

Run the controlled workflow:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/paper_evaluation/run_64_degree_comparison.py --mode all
```

The current driver runs the file-traffic Switch once and evaluates degree-8
and degree-16 expanders with the supplied V5.5 uniform MC1 x 1,000 tables. It
does not expose a weight-training mode. By default it runs BATON for k=8/10/12;
pass `--include-baselines` to add the weight-independent Min-Hop and
Bandwidth-Tax policies.

The finalized saved/full rebuild and validation entrypoint is:

```bash
./oric/microbench/reproducibility2/degree_comparison/reproduce.sh full 2
```

The older assembly command below reconstructs the frozen MC16-provenance table
only; it is not the new-run entrypoint:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/paper_evaluation/build_64_degree_comparison.py
```

The exact table is
[`artifacts/64_degree_comparison/comparison.csv`](artifacts/64_degree_comparison/comparison.csv).
That directory also contains selected weights, training metadata, and compact
raw/aggregate result stores for every completed historical category. Those
weight copies remain provenance only.
