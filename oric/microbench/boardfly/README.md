# Boardfly Routing Evaluation

This directory is the self-contained Boardfly routing experiment, analogous to
`oric/microbench/mixnet`. It evaluates routing effectiveness, not TPU 8i
execution time: no Chakra traces or ASTRA-sim runs are produced.

## Scope

- 256 routing nodes: 32 groups with eight boards per group.
- 1,024 experts: four experts per board.
- 5,120 unique tokens per board.
- Top-k 8, 10, and 12.
- Measured 256-expert traffic tiled and permuted to 1,024 experts.
- Dispatch only, evaluated by a token-precise Python analytical model.
- One held-out evaluation seed (`0xdeadbeef`). Weighted costs use disjoint
  training seed `0x0badf00d`, 512 tokens per board, and five update iterations.

The four TPUs and their internal ring are abstracted into one board endpoint.
Each physical board-to-board cable has 3.2 Tbps of capacity.

## Topology construction

The graph generator enforces:

- Inside every group, one cable connects every board pair (`K8`). A random
  4-regular graph adds a second cable to four peers per board. Every board
  therefore has 11 internal cables and every pair has multiplicity one or two.
- Between groups, one cable connects every group pair (`K32`). A random
  9-regular graph adds a second cable to nine distinct peer groups. Every group
  therefore has 40 external cables, every board has five, and every group pair
  has multiplicity one or two.
- The 40 group-level cable endpoints are randomized across the eight boards,
  subject to exactly five external cables per board and no board using two
  cables to the same remote group.

Generate the default graph with:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/boardfly/generate_boardfly_graph.py
```

The resulting graph has 256 boards and 2,048 undirected physical cables. The
output retains every cable and also emits aggregated board-pair edges with
`multiplicity` and `capacity_tbps`.

Parallel board-pair cables are evaluated with perfect striping. Directed load
`L` on multiplicity `m` contributes `m` physical directed cables with load
`L/m` each. Extra connections between a pair of groups normally terminate at
different boards and therefore remain separate board edges.

## Routing categories

1. **No optimization**: every destination independently uses round-robin
   shortest paths; destinations of the same token do not share traffic.
2. **BW-tax relaying**: token-local distance-reduction lookahead builds one
   dissemination tree and reuses already reached relays. It has no link-load
   counters.
3. **Relay + load balancing**: the same lookahead objective, with source-local
   physical-edge counters and offline-trained directed-edge costs. Lookahead
   benefit remains primary; weighted load breaks ties between equally useful
   actions.

## Metrics

- **Bandwidth tax**: physical hop-bytes divided by direct source-to-destination
  bytes.
- **Maximum physical-link load**: the primary tail-latency proxy because every
  physical cable has equal bandwidth. Results normalize this to the maximum
  of no optimization at the same top-k.
- **Class spread**: maximum/average load reported separately for inter-group
  and intra-group cables. This is diagnostic; mixing the classes into one
  average is misleading because 31.25% of cables carry most inter-group work.
- **Traffic significance**: each class's share of physical cables versus its
  share of routed hop-bytes.

## Reproduction

Generate the graph:

Run the dispatch evaluation with:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/boardfly/run_dispatch_evaluation.py
```

Generate the saved figure from completed result CSVs:

```bash
python3 oric/microbench/boardfly/plot_dispatch_results.py
```

The plotting script writes synchronized SVG and PDF vector figures plus the
exact plotted CSV. Results and analysis are documented in
[`results/dispatch_5k/README.md`](results/dispatch_5k/README.md).

## Directory layout

```text
boardfly/
  generate_boardfly_graph.py       constrained randomized topology generator
  run_dispatch_evaluation.py       training and token-precise evaluation
  diagnose_dispatch_bottlenecks.py class and cut-bound diagnostics
  plot_dispatch_results.py         SVG/PDF grouped-column figure
  generated/                       fixed topology artifact
  results/dispatch_5k/             results, weights, diagnostics, figures
```

## Limitations

- One topology seed and one held-out traffic seed are reported.
- Perfect striping is assumed across parallel cables.
- Board-internal TPU-ring traffic is outside this abstraction.
- Maximum link load is a bandwidth-only tail-latency proxy; serialization,
  credits, packet scheduling, and execution overlap are not modeled.
