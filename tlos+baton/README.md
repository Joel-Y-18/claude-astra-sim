# TLOS + BATON: Qwen empirical EP model

> **Results provenance:** this file is an implementation/development notebook,
> not a current numerical source. For TLOS2 use
> [`RESULTS_INDEX.md`](RESULTS_INDEX.md) and [`tlos2/RESULTS.md`](tlos2/RESULTS.md).
> TLOS1 and standalone BATON-paper data are classified separately in the index.

This self-contained overlay measures one Qwen MoE layer with BATON, then
replaces each MLSynth EP all-to-all with an empirical wait.  Generated data,
the MLSynth/ASTRA overlays, configs, and logs are kept in this directory.

The Qwen target matches the latest experiment family: 64 GPUs,
DP=16/PP=4/TP=1/EP=16, global batch 1024, 64 routed experts, top-k 8, hidden
3584, capacity 1.25, Qwen's recorded 64-expert distribution, and the existing
seed-315 degree-8 topology.  The BATON V5.5 link-cost table is trained here on
uniform traffic for that exact topology; it is never trained on Qwen traffic.

Run one complete point after starting Docker/Colima:

```bash
bash tlos+baton/run_qwen_baton.sh all 4096 100
```

The microbench uses 8-token statistical coalescing: total bytes, Qwen traffic
distribution, topology, and BATON policy are retained while a single layer
trace remains tractable.  Run the remaining prior-Qwen sweep points with `4096|8192|16384` and
`100|200|400`.  The script uses five evaluation seeds, measures dispatch and
combine separately, writes a profile in `results/`, then uses that profile for
FWD dispatch/combine and the symmetric BWD grad-combine/grad-dispatch waits.

The isolated ASTRA overlay treats an `is_baton_wait` compute node as EP for
the reconfiguration state machine.  Therefore the existing stage-8a EP/PP/DP
boundaries and 8ms reconfiguration policy remain active, while BATON itself
does not inject a second network trace into the end-to-end model.

## Completed reference point

`4096` tokens at `100 GB/s` has completed end to end.  Its five-seed median
wait is 10.478 ms for both dispatch and combine (the sample maximum is used
collectively across the 16 EP ranks).  The resulting four pipeline-stage wall
times are 14.519, 15.001, 15.484, and **15.921 s**; use the maximum as the
iteration wall time.  The simulator output is
`results/logs/qwen_b1024_s4k_baton_wait_100gbps_e2e.log`.

## Paper-style isolated EP check

For the matched 16-rank Qwen EP microbenchmark at S=4k and 100 GB/s, the
paper-style ASTRA settings use 1,000 KiB EP packets on both variants and add
`--ep-main-topo-split=true --link-random-queue=true` to the switch only.  On
five identical routing seeds, BATON is 1.52% slower on dispatch and 2.31%
slower on combine (paired median).  The logs are named
`run_{baton,switch}_100gbps_pkt1000kib.log` under `microbench/`.

Earlier switch logs with 10,000 KiB packets and no switch packet-splitting
flags are retained for provenance but are not a valid comparison and must not
be used for BATON-versus-switch conclusions.

## Other model coverage

### Qwen3.6-35B-A3B (completed, S=4k)

`qwen36/` contains a completed 16-rank paired microbenchmark and 64-GPU E2E
study at 100/200/400 GB/s.  It uses the official 40-layer, H=2048, 256-routed-
expert, top-k-8-plus-one-shared-expert specification at b=1024,
DP=16/PP=4/TP=1/EP=16.  Qwen3.6 has no router trace in this repository, so
all variants deliberately use the existing shared 256-expert file distribution
(the DeepSeek-V3 traffic proxy); it is not presented as a Qwen3.6 router
measurement.  The capacity factor is 1.0 because the released configuration
does not specify one.

MLSynth represents the 30 GatedDeltaNet layers with their projection compute
but no quadratic attention term, and the ten full-attention layers normally.
Thus the EP traffic and the hybrid-attention compute shape are retained, while
the DeltaNet state-update kernel itself remains an approximation.

| BW (GB/s) | EP dispatch: switch / BATON | EP combine: switch / BATON | Full E2E switch | Full E2E legacy relay | Matched wait: switch / BATON |
|---:|---:|---:|---:|---:|---:|
| 100 | 4.412 / 4.438 ms (+0.60%) | 4.391 / 4.442 ms (+1.16%) | 6.557 s | 9.613 s | 5.964 / 5.991 s (+0.45%) |
| 200 | 2.208 / 2.219 ms (+0.51%) | 2.199 / 2.221 ms (+1.01%) | 3.725 s | 5.204 s | 3.753 / 3.770 s (+0.46%) |
| 400 | 1.112 / 1.110 ms (-0.14%) | 1.096 / 1.111 ms (+1.36%) | 2.333 s | 3.337 s | 2.653 / 2.661 s (+0.27%) |

The paired microbenchmarks use five seeds, 1,000 KiB packets, and the
paper-style switch packet-splitting flags.  The full E2E switch uses its
canonical single-switch/no-reconfiguration baseline; legacy relay retains the
uniform 8 ms reconfiguration policy and an EP overlay of 12.5/25/50 GB/s with
the degree-8 route file.  The Switch-wait/BATON-wait pair uses the same
collapsed-wait abstraction and uniform 8 ms policy, so it is the valid direct
comparison.  All E2E logs have 64 reported wall times; table values are their
maxima.  The earlier legacy outputs, which omitted the EP overlay, are kept
under `qwen36/superseded_missing_ep_overlay/` and must not be used.

`deepseek/` contains the same paired 16-rank microbenchmark and wait-based
E2E workflow for DeepSeek-V3.  The current TLOS2 comparison uses global batch
1024, S=4k, 58 MoE layers (the existing all-MoE approximation), 256 experts,
top-k 8, and the copied 256-expert traffic matrix.  The canonical results are
recorded with Qwen2 and Qwen3.6 in `tlos2/RESULTS.md`; older B256 outputs are
retained only as excluded development provenance and are not valid TLOS2
full-packet validation values.

The previous Mixtral configuration is EP=8 on a direct-connect full mesh.
Every EP peer is already one hop away, so there is no relay selection or
load-balancing decision for BATON to perform.  A BATON wait run there would
only reproduce direct A2A timing and cannot measure the intended feature.

## TLOS2 results and recreation

The canonical 36-row Qwen2/Qwen3.6/DeepSeek result manifest is
`tlos2/results.csv`, with a readable table in `tlos2/RESULTS.md`. The corrected
800-Gb/s DeepSeek full-packet point remains explicitly pending. Validate every value
against its 64-rank raw log with:

```bash
bash tlos+baton/tlos2/reproduce.sh check
bash tlos+baton/tlos2/reproduce.sh validate
```

Recreate the entire main grid from a clean output tree with:

```bash
bash tlos+baton/tlos2/reproduce.sh main all all
```
