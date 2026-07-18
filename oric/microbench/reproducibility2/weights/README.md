# V5.5 BATON Weight Reproducibility

This workflow reproduces the canonical static directed-edge cost tables for
V5.5 `source_local_weighted_edge_balance_lookahead`. It trains weights only;
it does not run ASTRA-Sim or modify the frozen weights used by existing paper
figures.

## Canonical Training Configuration

- One table per `(topology, top-k)`.
- Synthetic uniform traffic, independent of runtime traffic files.
- MC1 x 1,000 unique source tokens/GPU.
- Seed `0x0badf00d`.
- Learning rate 0.05 and iterations 0--3.
- At most one continuation, only when iteration 3 is the best base candidate.
- Selection by minimum maximum directed-edge load, then minimum
  maximum/average directed-edge load.

The defaults cover the tracked paper-training topologies—16/32/64 nodes at
degree 8—and top-k 8, 10, and 12. The topology and top-k are encoded in every
filename and validated inside every JSON artifact. The `64d16` case is also
supported, but it must be requested explicitly and requires its separately
maintained optimized degree-16 topology input.

The committed selected set contains all 12 requested tables: 16d8, 32d8,
64d8, and 64d16, each at top-k 8, 10, and 12.

## Commands

Check the interpreter, trainer, and topology inputs without training:

```bash
./oric/microbench/reproducibility2/weights/reproduce.sh check
```

Train the complete default matrix. Independent tables can run concurrently:

```bash
./oric/microbench/reproducibility2/weights/reproduce.sh train --jobs 4
```

Train or resume a smaller selection:

```bash
./oric/microbench/reproducibility2/weights/reproduce.sh train \
  --cases 16d8 32d8 64d8 --top-k 8 --jobs 3
```

When the optional degree-16 topology is installed, reproduce those tables
explicitly:

```bash
./oric/microbench/reproducibility2/weights/reproduce.sh train \
  --cases 64d16 --top-k 8 10 12 --jobs 3
```

Validate the complete default matrix without retraining:

```bash
./oric/microbench/reproducibility2/weights/reproduce.sh verify
```

Existing validated selected tables are reused. Pass `--force` only when an
intentional clean retraining is required. `--maximum-continuations 0` is
available for a base-only timing experiment, but the canonical default is the
conditional single continuation.

## Shared Weights And Timing

The retained outputs are published once under the shared directory
`generalized_expander/weights/v5_5_mc1_t1000/`:

- `selected/`: the only retained weight table for each case. Each JSON embeds
  the comparison metrics and timing for the temporary stages that were tested.
- `manifest.json`: full configuration, selected tables, metrics, and per-stage
  timings.
- `manifest.csv`: compact table of the same selection and timing data.

Base and continuation candidates exist only during training. After the winner
validates, all candidate weight files, logs, and timing sidecars are deleted.
The selected table and manifest are sufficient to verify or reuse the result.
Consumers should resolve the required `(topology, top-k)` table from this
directory or its manifest and pass that file explicitly with
`--link-costs-file`. Do not copy it into a per-experiment artifact directory.

The measured 64-node degree-8 k=8 base optimization at MC1 x 1,000 took 23.26
seconds. That is the quoted approximately 23-second weight-training cost. In
the convergence run, iteration 3 was best, so the optional continuation was
triggered and took another 23.69 seconds. The manifest reports base and
continuation separately so the two numbers cannot be confused.

The supporting k=8 convergence sweep is documented in
[`TRAINING_SAMPLE_CONVERGENCE.md`](../../generalized_expander/versions/v5_5_weighted_source_local_balanced_lookahead/TRAINING_SAMPLE_CONVERGENCE.md).
