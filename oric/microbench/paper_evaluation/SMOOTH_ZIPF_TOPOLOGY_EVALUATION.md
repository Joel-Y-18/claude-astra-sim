# Smooth Zipf--Mandelbrot Topology Evaluation

This is a separate 16-GPU workload study. It does not replace or overwrite the
recorded, ordinary-Zipf, or FAST-derived artifacts. Its purpose is to obtain a
dense, reproducible skew sweep without concentrating nearly all extra demand
on one expert.

## Workload Definition

The recorded routing file is an independent anchor. Synthetic expert ranks use

```text
p(r) = (r + q)^(-alpha) / sum_j (j + q)^(-alpha),  q = 16
```

with fixed deterministic ranks and top-8 sampling without replacement. The
nonzero Mandelbrot offset flattens the head relative to ordinary Zipf (`q=1`),
so increasing `alpha` preserves several hot experts rather than creating a
single dominant expert. This construction is fully specified here; it is not
claimed to be FAST's bounded-Zipf generator.

For each evaluation seed, iterative proportional fitting preserves the
recorded off-diagonal source and destination marginals. The popularity groups
are generated from the evaluation seed, while runtime expert placement uses
the fixed, independent seed `0xc0ffee`. This decorrelation prevents a synthetic
rank from being accidentally coupled to a favorable physical placement. One
global payload multiplier then matches the recorded anchor's total logical
endpoint bytes; pair ratios are unchanged.

The alpha values were selected by deterministic bisection against realized
16-by-16 endpoint traffic. The target is the mean off-diagonal standard
deviation across evaluation seeds `0xdeadbeef`, `0xcafebabe`, and `0x12345678`.

| Target Std. Dev. (MB) | Alpha | Realized Mean (MB) |
|---:|---:|---:|
| 3.0 | 1.12207 | 2.999 |
| 5.0 | 2.20606 | 4.996 |
| 7.5 | 3.50098 | 7.506 |
| 9.0 | 4.30371 | 9.005 |
| 11.0 | 5.44043 | 11.001 |
| 14.0 | 7.39746 | 14.001 |

The recorded anchor has a mean endpoint standard deviation of 1.828 MB over
the same three seeds.

## Compared Designs

- 100 GB/s shared switch.
- Degree-8 expander with minimum-hop routing.
- Degree-8 expander with original BATON weighted-tree routing and the existing
  distribution-agnostic, uniform-trained costs.
- Traffic-specific degree-8 topology with minimum-hop routing.
- The same traffic-specific topology with BATON. Its static costs are freshly
  trained on uniform traffic for that graph; neither the synthetic workload nor
  the recorded routing file is exposed during weight training.

All cases use 16 GPUs, 64 experts (four per GPU), top-k 8, 5,120 tokens/GPU,
7,168 BF16 elements/token, dispatch only, and 1,000 KiB ASTRA packets. Every
design at a `(seed, alpha)` consumes the identical sampled token workload.

## Results

The table reports mean dispatch wall time over the three evaluation seeds.
The performance figures use realized endpoint-traffic standard deviation in
tokens on the x-axis. The switch stays near 5.2 ms across the sweep because the
global payload normalization holds total logical endpoint volume approximately
constant; increasing standard deviation redistributes that volume rather than
adding communication.

| Mean Endpoint Std. Dev. (tokens) | Switch (ms) | Min-Hop (ms) | BATON (ms) | Topology Optimized, Min-Hop (ms) | Topology Optimized, BATON (ms) |
|---:|---:|---:|---:|---:|---:|
| 128 (Recorded) | 5.163 | 8.390 | 5.189 | 7.868 | 5.208 |
| 209 | 5.186 | 8.455 | 5.611 | 7.873 | 5.595 |
| 348 | 5.184 | 8.621 | 5.914 | 7.919 | 5.922 |
| 522 | 5.152 | 8.987 | 6.327 | 8.020 | 6.266 |
| 625 | 5.201 | 9.200 | 6.541 | 8.018 | 6.376 |
| 763 | 5.205 | 9.497 | 6.772 | 8.071 | 6.486 |
| 969 | 5.190 | 10.017 | 7.120 | 8.218 | 6.690 |

Topology Optimized, BATON is statistically close to BATON at 3 and 5 MB.
Its advantage then grows with skew: 0.96%, 2.52%, 4.23%, and 6.04% lower mean
wall time at 522, 625, 763, and 969 tokens of standard deviation, respectively.
At 969 tokens its mean link spread
is 1.437 versus BATON's 1.531, while both retain approximately 1.002 bandwidth
tax. Thus the topology benefit appears when the broad hot set is strong enough
to create stable reusable structure; it is not an artifact of one dominant
expert.

## Archival Status

The smooth-Zipf runner and generated checkpoint store were removed when the
correlated/head-smoothed model superseded this experiment. The construction
and numerical conclusions remain documented here. The current full-MoE
figure is reproduced by
[`reproducibility2/mixnet`](../reproducibility2/mixnet/README.md); it must not
be described as a reproduction of this older dispatch-only study.

The historical overhead figure reported `wall time / switch wall time - 1`
and omitted the zero-overhead switch series.
Performance-figure x coordinates use normalized Herfindahl-Hirschman Index
(NHHI). For each source, off-diagonal destination traffic is normalized into
shares `p`; the source value is
`(sum(p^2) - 1/m) / (1 - 1/m)`, where `m = nodes - 1`. Values are averaged over
sources and then evaluation seeds. The plotted axis multiplies NHHI by 1,000:
0.247, 0.668, 1.856, 4.194, 6.039, and 9.020. This maps uniform traffic to zero
and single-destination concentration to one before display scaling, allowing
EP16 and EP128 workloads to share an endpoint-count-normalized axis. The
exploratory 14 MB point remains in `comparison.csv` but is omitted from the
paper figures. The distribution-matrix panel visualizes seed `0xdeadbeef`; the
performance figures aggregate all three seeds.

The historical driver also emitted
`smooth_zipf_wall_time_normalized_with_qwen3_ep128.{svg,pdf}`. It overlaid the
five Qwen3 EP128 recorded-traffic measurements at NHHI x 1,000 = 5.531,
calculated from the factor-8 coalesced endpoint matrix actually supplied to
runtime. Diamond markers identify the recorded DSv3 workload and square markers
identify Qwen3; the rightmost legend column documents this shape mapping.
Qwen3 is deliberately not joined to the 16-GPU smooth-Zipf curves. Each workload family is divided by its own
shared-switch result and then shifted by one, so the overlay compares fractional
wall-time overhead rather than raw wall times across different system sizes.

For comparison with the earlier token-based presentation, the historical
driver also emitted
`smooth_zipf_wall_time_normalized_with_qwen3_ep128_tokens.{svg,pdf}`.
It uses the identical wall-time-overhead data and highlighting, but places the
recorded EP16 anchor at 127.5 tokens and Qwen3 EP128 at 417.5 tokens of
off-diagonal endpoint-traffic standard deviation. This alternative is a raw
traffic-scale view; unlike NHHI, it is not normalized for endpoint count.
