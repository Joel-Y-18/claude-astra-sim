# Relay-Choice Distributions On Degree-64 Diameter-Two Graphs

## Evaluation Semantics

Each token is evaluated independently:

1. Sample top-k experts and map them to destination servers.
2. Deduplicate experts on the same server and remove the local source server.
3. Send to every directly connected destination and add all of them to the
   reached set.
4. Select one remaining destination at a time.
5. After a one-hop continuation, add the destination to the reached set.
6. After a two-hop action, add both the intermediate and destination to the
   reached set. Both may relay later destinations of the same token.

Complete-path round-robin selects one-hop destinations with the largest number
of reached relays, then two-hop continuations from reached relays, then source
fallback. Newly-enabled-one-hop look-ahead uses the same reached-set semantics,
but scores source and reached-relay two-hop actions by how many remaining
destinations they make newly reachable in one hop.

This is a byte/hop evaluation, not a timing model. It does not model overlap,
credits, local-fabric contention, or forwarding latency.

## Relay-Choice Metric

For each selected non-direct destination, count the already reached relays that
could deliver it in one additional hop at that moment:

- zero means the policy had to use a two-hop action;
- one or more is the number of actual one-hop relay choices;
- direct is reported separately as a share of all remote destinations;
- relay-choice percentages use only non-direct destinations as denominator.

The tables pool three topology seeds. The instrumented raw counts are in
[`results/hgx_degree64_optimized_scaling_detailed.csv`](results/hgx_degree64_optimized_scaling_detailed.csv).

## Top-k 8: Complete-Path Round-Robin

| Servers | Direct | Zero relays | One relay | Two relays | Three relays | Four relays | Five or more |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 50.23% | 0.88% | 9.27% | 36.79% | 38.76% | 12.55% | 1.75% |
| 256 | 24.98% | 15.98% | 55.52% | 26.49% | 1.97% | 0.04% | 0.00% |
| 512 | 12.57% | 43.53% | 50.97% | 5.46% | 0.04% | 0% | 0% |
| 1,024 | 6.22% | 66.72% | 32.14% | 1.14% | 0.00% | 0% | 0% |
| 2,048 | 3.13% | 83.21% | 16.10% | 0.68% | 0.02% | 0% | 0% |

## Top-k 8: Newly-Enabled-One-Hop Look-Ahead

| Servers | Direct | Zero relays | One relay | Two relays | Three relays | Four relays | Five or more |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 50.23% | 0.87% | 21.09% | 28.74% | 26.38% | 15.51% | 7.41% |
| 256 | 24.98% | 11.52% | 61.66% | 20.43% | 5.42% | 0.87% | 0.11% |
| 512 | 12.57% | 25.36% | 66.91% | 7.13% | 0.57% | 0.02% | 0% |
| 1,024 | 6.22% | 39.77% | 58.61% | 1.58% | 0.03% | 0.00% | 0% |
| 2,048 | 3.13% | 60.20% | 38.71% | 1.07% | 0.02% | 0.00% | 0% |

## Top-k 10: Complete-Path Round-Robin

| Servers | Direct | Zero relays | One relay | Two relays | Three relays | Four relays | Five or more |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 50.21% | 0.20% | 2.53% | 16.81% | 40.00% | 30.74% | 9.72% |
| 256 | 25.22% | 8.67% | 46.34% | 39.30% | 5.45% | 0.23% | 0.01% |
| 512 | 12.53% | 34.01% | 57.70% | 8.19% | 0.09% | 0.00% | 0% |
| 1,024 | 6.19% | 59.36% | 39.00% | 1.64% | 0.00% | 0% | 0% |
| 2,048 | 3.20% | 79.29% | 19.93% | 0.76% | 0.02% | 0% | 0% |

## Top-k 10: Newly-Enabled-One-Hop Look-Ahead

| Servers | Direct | Zero relays | One relay | Two relays | Three relays | Four relays | Five or more |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 50.21% | 0.19% | 11.47% | 20.73% | 24.97% | 21.75% | 20.89% |
| 256 | 25.22% | 6.83% | 56.04% | 24.77% | 9.31% | 2.53% | 0.52% |
| 512 | 12.53% | 19.67% | 69.60% | 9.55% | 1.08% | 0.09% | 0.00% |
| 1,024 | 6.19% | 33.72% | 63.89% | 2.32% | 0.06% | 0.00% | 0% |
| 2,048 | 3.20% | 52.91% | 45.78% | 1.26% | 0.05% | 0% | 0% |

## Main Observation

Look-ahead mainly converts zero-relay cases into exactly-one-relay cases. At
2,048 servers, destinations with at least one available relay increase from
16.79% to 39.80% for top-k 8 and from 20.71% to 47.09% for top-k 10. Multiple
relay choices remain rare, which explains why trained one-hop weights have
little opportunity at large scales.
