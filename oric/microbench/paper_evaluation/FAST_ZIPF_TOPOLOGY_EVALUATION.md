# FAST-Derived Bounded-Zipf Topology Evaluation

This version replaces the earlier ranked Zipf--Mandelbrot + IPF synthetic
workload. It is a separate result store and does not overwrite that study.

## Workload construction

The synthetic generator follows FAST's released implementation: every ordered
off-diagonal GPU-pair weight is sampled independently using its bounded-Zipf
inverse CDF over integer support 1 through 10,000, and diagonal entries are
zeroed. We evaluate the paper-supported range with `s = 0.4, 0.5, 0.6, 0.7,
0.8`; the recorded routing distribution is included as a separate anchor and
is never labeled `s=0` in figures or result tables.

FAST supplies pair transfer sizes, whereas BATON requires the destination set
of every top-8 token. We therefore divide a sampled source/destination pair
weight equally among the four experts placed at that destination GPU and
normalize each source row before weighted top-8 expert sampling without
replacement. Because stronger GPU-pair concentration makes several selected
experts coalesce on the same destination GPU, we then apply one global payload
multiplier to the realized synthetic matrix so its total logical endpoint
bytes match the recorded anchor. This multiplier changes neither pair ratios
nor token destination co-occurrence. These are the only workload-model
adaptations: they preserve FAST's independent bounded-Zipf pair sampling while
enforcing 5,120 token samples per source and equal total communication volume.

References:

- FAST paper: <https://arxiv.org/pdf/2505.09764v3>
- Released generator: <https://github.com/MangoBoost/FAST/blob/main/simulation/test.cpp>
- Bounded support declaration: <https://github.com/MangoBoost/FAST/blob/main/simulation/test.h>

## Compared designs

- 100 GB/s shared switch.
- Degree-8 expander with naïve routing.
- Degree-8 expander with the original BATON weighted-tree runtime and its
  existing uniform-trained static costs.
- Traffic-specific degree-8 topology with naïve routing.
- The same traffic-specific topology with BATON. Its static costs are freshly
  trained on uniform traffic for that topology; the runtime FAST/recorded
  distribution is never used during weight training.

All runs are dispatch-only with 16 GPUs, 64 experts (four per GPU), top-k 8,
5,120 tokens/GPU, a base payload of 7,168 BF16 elements/token, and 1,000 KiB
ASTRA packets. Synthetic payloads receive the single globally recorded scale
above; every result row records both the scale and effective payload size.
Topology and BATON categories consume exactly the same sampled token workload
at each `(s, seed)`.

## Results

The table reports mean dispatch wall time across evaluation seeds
`0xdeadbeef`, `0xcafebabe`, and `0x12345678`. The figure error bars are the
standard error of those three runs. Performance-figure x coordinates are the
mean realized off-diagonal endpoint-traffic standard deviation across those
same seeds, measured in MB; they are 1.8, 19.4, 21.3, 23.6, 26.4, and 29.7 MB
for Recorded and FAST `s=0.4` through `s=0.8`, respectively.

| Workload | Switch (ms) | Expander, Naive (ms) | BATON (ms) | Topology Optimized, Naive (ms) | Topology Optimized + BATON (ms) |
|---|---:|---:|---:|---:|---:|
| Recorded | 5.163 | 8.390 | 5.189 | 7.868 | 5.208 |
| FAST `s=0.4` | 5.838 | 10.874 | 7.910 | 8.427 | 7.329 |
| FAST `s=0.5` | 5.930 | 11.188 | 8.434 | 8.535 | 7.932 |
| FAST `s=0.6` | 6.106 | 11.577 | 9.025 | 8.774 | 7.976 |
| FAST `s=0.7` | 6.361 | 12.137 | 9.731 | 8.955 | 8.612 |
| FAST `s=0.8` | 6.677 | 12.883 | 10.534 | 9.323 | 9.433 |

On the synthetic FAST workloads, topology optimization followed by BATON is
5.95--11.63% faster than BATON on the fixed expander. The recorded workload is
effectively tied: topology optimization changes BATON from 5.189 ms to
5.208 ms (+0.36%). The optimized topology with naive routing reduces link
spread and bandwidth tax relative to the naive expander, but BATON remains
necessary to turn that improved topology into the best non-switch wall time
for `s=0.4` through `s=0.7`. At `s=0.8`, topology-optimized naive routing and
topology-optimized BATON are statistically close in wall time.

## Archival Status

The obsolete FAST runner and generated checkpoint store were removed after
this workload family was rejected for the paper curve. The construction,
configuration, and result values remain documented above. The current
reproducible workload is described in
[`CORRELATED_ZIPF_FULL_MOE_EVALUATION.md`](CORRELATED_ZIPF_FULL_MOE_EVALUATION.md).
