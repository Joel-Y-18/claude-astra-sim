---
name: run-workload
description: End-to-end recipe for running an MLSynth workload through ASTRA-sim across multiple topologies (single-switch baseline, expander + piggyback with and without reconfiguration). Covers which config each topology needs, trace generation, preprocessing, and the exact simulator commands. Use when the user asks to "run qwen" (or another named workload), asks for the commands to reproduce a run, or wants to compare topologies for a specific MoE model.
---

# Run Workload

Each workload (Qwen2, Llama3, Llama4, Mixtral, ...) follows the same flow.
This skill documents the concrete commands per supported workload.

## Phases

1. **Generate**: MLSynth produces a Chakra trace directory under
   `extern/MLSynth/output/<auto-name>/et/`.
2. **Preprocess**: the trace is expanded into per-topology stages
   (`stage4.1_numeric_pg/`, `stage8a_reconfig_after/`, `stage9_single_switch/`).
3. **Simulate**: ASTRA-sim Congestion-Aware backend consumes one stage per run.

**Important — two different traces per workload**

Switch and expander runs are **not** interchangeable on a single trace:

| Topology | Trace needed | Why |
|---|---|---|
| 1D switch baseline | plain `direct` MLSynth trace | The switch has no multi-hop penalty, so it should carry only the natural EP bytes. A piggyback trace carries extra `(1 − f_pig) · S_multi_hop` residual bytes on A→D links — this is expander overhead that wouldn't exist on a real shared switch. |
| Expander + piggyback | `direct_piggyback` MLSynth trace | MLSynth pre-decomposes every multi-hop pair into A→D (direct + residual extra bytes) + D→C (forward), so the simulator only needs direct 1-hop routes. |

So phase 1+2 runs twice (once per config); phase 3 has one command per topology.

## Workloads

| Workload | Status | Section |
|---|---|---|
| Qwen2-57B-A14B (64 GPU, EP=16) | documented | [Qwen2](#qwen2-57b-a14b-64-gpu-ep16) |
| Llama3 | TODO | - |
| Llama4 Maverick | TODO | - |
| Mixtral 8×7B | TODO | - |

---

## Qwen2-57B-A14B (64 GPU, EP=16)

- **Parallelism**: TP=1, PP=4, DP=16, EP=16, global batch=256. All 16 GPUs in
  each PP stage form one EP group.
- **EP comm**: P2P sends/receives at 100 Gb/s (`--ep-bandwidth=12.5`).
- **Two configs** (both need to be generated/preprocessed):

  | Purpose | Config path | `ep_routing` |
  |---|---|---|
  | Switch baseline | `extern/MLSynth/configs/qwen2_57b_moe_64gpu_ep16_p2p_file_dist_tp1_dp16_4x_batch.yaml` | `direct` (default, no piggyback) |
  | Expander runs  | `extern/MLSynth/configs/qwen2_57b_moe_64gpu_ep16_p2p_expander_piggyback.yaml`        | `direct_piggyback` (MLSynth full decomposition) |

- **Trace names produced** (referenced below as `$SWITCH_NAME` / `$EXP_NAME`):

  ```
  SWITCH_NAME=qwen2-moe-ep16-p2p-file-dist-tp1-dp16-4xbatch_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale
  EXP_NAME=qwen2-moe-ep16-p2p-expander-piggyback-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale
  ```

### Phase 1 + 2: Generate and preprocess both traces

```bash
# 1a. Switch baseline trace (plain direct, no piggyback)
cd extern/MLSynth && \
  mlsynth_venv/bin/python synthesise_workload.py \
    -c configs/qwen2_57b_moe_64gpu_ep16_p2p_file_dist_tp1_dp16_4x_batch.yaml
cd -

bash ./oric/mlsynth_preprocess/process_moe_mlsynth_traces.sh \
  extern/MLSynth/output/qwen2-moe-ep16-p2p-file-dist-tp1-dp16-4xbatch_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale

# 1b. Expander (piggyback) trace — used for both no-reconfig and reconfig runs
cd extern/MLSynth && \
  mlsynth_venv/bin/python synthesise_workload.py \
    -c configs/qwen2_57b_moe_64gpu_ep16_p2p_expander_piggyback.yaml
cd -

bash ./oric/mlsynth_preprocess/process_moe_mlsynth_traces.sh \
  extern/MLSynth/output/qwen2-moe-ep16-p2p-expander-piggyback-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale
```

Runtime: ~30 s generate + ~20 s preprocess per config.

### Phase 3a: Simulate on 1D single switch (baseline / upper bound)

Uses the **switch trace** (`$SWITCH_NAME`) + `stage9_single_switch/` (all comm
flattened to dim 0). This is the idealized roofline: every pair communicates
through one uncontended shared switch at full per-node NIC bandwidth.

```bash
TRACE_BASE=extern/MLSynth/output/qwen2-moe-ep16-p2p-file-dist-tp1-dp16-4xbatch_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale
TRACE_NAME=qwen2-moe-ep16-p2p-file-dist-tp1-dp16-4xbatch_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale

docker rm -f astra-qwen-switch 2>/dev/null || true
docker run --rm --name astra-qwen-switch --shm-size=8g \
  -v /Users/oric/assignments/astra-sim-pytorch:/workspace -w /workspace astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=$TRACE_BASE/stage9_single_switch/$TRACE_NAME \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/1D_64npus.json \
    --network-configuration=examples/network/analytical/1D_64npus_shared_switch.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=$TRACE_BASE/stage9_single_switch/comm_groups.json \
    --no-bw-recording=true --enable-reconfiguration=false \
    --ep-main-topo-split=true --ep-packet-size=10000 --link-random-queue=true" \
  > $TRACE_BASE/log/run_switch.log 2>&1
```

Notes:
- No `--ep-bandwidth` / `--ep-routes-file` here; EP traffic flows through the
  single switch like any other comm.
- `--ep-main-topo-split` + `--ep-packet-size=10000` + `--link-random-queue`
  give the best congestion modeling for this mode (see
  [`run_moe_analytical.md`](../../commands/run_moe_analytical.md)).

### Phase 3b: Simulate on expander + piggyback, no reconfiguration

Uses the **expander trace** (`$EXP_NAME`) + `stage4.1_numeric_pg/`. MLSynth has
already converted every multi-hop EP pair into direct 1-hop sends, so the
simulator must load a direct-only routes file (one 1-hop path per pair).

```bash
TRACE_BASE=extern/MLSynth/output/qwen2-moe-ep16-p2p-expander-piggyback-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale
TRACE_NAME=qwen2-moe-ep16-p2p-expander-piggyback-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale
ROUTES_FILE=oric/expander_switch_graph/expander_32n_8d/routes_16n_direct_connect.json

docker rm -f astra-qwen-expander 2>/dev/null || true
docker run --rm --name astra-qwen-expander --shm-size=8g \
  -v /Users/oric/assignments/astra-sim-pytorch:/workspace -w /workspace astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=$TRACE_BASE/stage4.1_numeric_pg/$TRACE_NAME \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json \
    --network-configuration=examples/network/analytical/3D_dims_1_4_16_fc.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=$TRACE_BASE/stage4.1_numeric_pg/comm_groups.json \
    --ep-bandwidth=12.5 --ep-routes-file=$ROUTES_FILE \
    --ep-packet-size=10000 \
    --no-bw-recording=true --enable-reconfiguration=false" \
  > $TRACE_BASE/log/run_expander_piggyback.log 2>&1
```

Notes:
- `--ep-bandwidth=12.5` = 100 Gb/s per EP link (one of the 8 expander uplinks).
- `--ep-routes-file=...routes_16n_direct_connect.json` — direct-only routes, 16
  nodes, every pair is a single 1-hop path. **Using the multi-hop
  `routes_16n_8d_min_hops_seed315_b.json` here would double-route bytes** (see
  [Pitfalls](#pitfalls)).
- `3D_ring_dims_1_4_16.json` encodes [TP=1, PP=4, EP=16] to match this config.

### Phase 3c: Simulate on expander **without piggyback** (research-only baseline)

Purpose: show what the expander costs when MLSynth does *not* pre-decompose
multi-hop traffic and the simulator has to resolve multi-hop paths itself. No
longer our recommended path (piggyback is strictly better), but useful for
ablation studies and to quantify the benefit of MLSynth-side decomposition.

Uses the **switch trace** (plain `direct`, `$SWITCH_NAME`) — same trace as 3a.
MLSynth did not decompose anything, so the simulator must get a **multi-hop
routes file** (`routes_16n_8d_min_hops_seed315_b.json`), and packet-sprays 2-hop
paths at the backend.

```bash
# No reconfiguration
TRACE_BASE=extern/MLSynth/output/qwen2-moe-ep16-p2p-file-dist-tp1-dp16-4xbatch_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale
TRACE_NAME=qwen2-moe-ep16-p2p-file-dist-tp1-dp16-4xbatch_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale
ROUTES_MULTIHOP=oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json

docker rm -f astra-qwen-expander-nopig 2>/dev/null || true
docker run --rm --name astra-qwen-expander-nopig --shm-size=8g \
  -v /Users/oric/assignments/astra-sim-pytorch:/workspace -w /workspace astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=$TRACE_BASE/stage4.1_numeric_pg/$TRACE_NAME \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json \
    --network-configuration=examples/network/analytical/3D_dims_1_4_16_fc.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=$TRACE_BASE/stage4.1_numeric_pg/comm_groups.json \
    --ep-bandwidth=12.5 --ep-routes-file=$ROUTES_MULTIHOP \
    --ep-packet-size=10000 \
    --no-bw-recording=true --enable-reconfiguration=false" \
  > $TRACE_BASE/log/run_expander_nopiggyback.log 2>&1

# With reconfiguration — same trace base, switch to stage8a and enable reconfig
RECONFIG=examples/reconfiguration/uniform_8ms.json

docker rm -f astra-qwen-expander-nopig-reconfig 2>/dev/null || true
docker run --rm --name astra-qwen-expander-nopig-reconfig --shm-size=8g \
  -v /Users/oric/assignments/astra-sim-pytorch:/workspace -w /workspace astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=$TRACE_BASE/stage8a_reconfig_after/$TRACE_NAME \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json \
    --network-configuration=examples/network/analytical/3D_dims_1_4_16_fc.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=$TRACE_BASE/stage8a_reconfig_after/comm_groups.json \
    --ep-bandwidth=12.5 --ep-routes-file=$ROUTES_MULTIHOP \
    --ep-packet-size=10000 \
    --no-bw-recording=true \
    --enable-reconfiguration=true \
    --reconfiguration-config=$RECONFIG" \
  > $TRACE_BASE/log/run_expander_nopiggyback_reconfig.log 2>&1
```

Notes:
- **Same trace as the switch** (`$SWITCH_NAME`), just a different stage
  (`stage4.1_numeric_pg/` for no-reconfig, `stage8a_reconfig_after/` for reconfig)
  and a multi-hop `--ep-routes-file`.
- The multi-hop routes file must match the *logical* expander adjacency used
  when the workload was designed (here: 16-node, 8-degree, seed315 group B).
  Using a mismatched seed/group breaks the 1-hop assumption for "adjacent"
  pairs and inflates latencies.
- Expected behavior: ~7/15 EP pairs per source are 1-hop (fast), the other
  ~8/15 are 2-hop with packet spraying — this is the congestion the piggyback
  optimization eliminates.

### Phase 3d: Simulate on expander + piggyback, **with** reconfiguration

Same trace as 3b, but uses `stage8a_reconfig_after/` (has the reconfig markers)
and enables reconfiguration. This models the cost of switching a link between
parallelism dimensions (DP ↔ PP ↔ TP ↔ EP).

```bash
TRACE_BASE=extern/MLSynth/output/qwen2-moe-ep16-p2p-expander-piggyback-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale
TRACE_NAME=qwen2-moe-ep16-p2p-expander-piggyback-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale
ROUTES_FILE=oric/expander_switch_graph/expander_32n_8d/routes_16n_direct_connect.json
RECONFIG=examples/reconfiguration/uniform_8ms.json   # pick any file under examples/reconfiguration/

docker rm -f astra-qwen-expander-reconfig 2>/dev/null || true
docker run --rm --name astra-qwen-expander-reconfig --shm-size=8g \
  -v /Users/oric/assignments/astra-sim-pytorch:/workspace -w /workspace astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=$TRACE_BASE/stage8a_reconfig_after/$TRACE_NAME \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json \
    --network-configuration=examples/network/analytical/3D_dims_1_4_16_fc.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=$TRACE_BASE/stage8a_reconfig_after/comm_groups.json \
    --ep-bandwidth=12.5 --ep-routes-file=$ROUTES_FILE \
    --ep-packet-size=10000 \
    --no-bw-recording=true \
    --enable-reconfiguration=true \
    --reconfiguration-config=$RECONFIG" \
  > $TRACE_BASE/log/run_expander_piggyback_reconfig.log 2>&1
```

Available reconfig configs (under `examples/reconfiguration/`):

| File | All transitions | Optimized pairs |
|---|---|---|
| `uniform_8ms.json` | 8 ms | — |
| `uniform_10ms.json` | 10 ms | — |
| `moe_optimized.json` | 10 ms | PP-EP, TP-EP at 0.1 ms |
| `ep_tp_only_optimized.json` | 10 ms | TP-EP at 0.1 ms |
| `tp_pp_optimized.json` | 10 ms | PP-TP at 0.1 ms |
| `zero_reconfig.json` | 0 ms (instant) | all |

Pick `uniform_8ms.json` for a realistic cost, `zero_reconfig.json` to upper-bound
what reconfiguration can buy you.

### Reading results

Wall time per rank (ns) across all 64 sys reports:

```bash
python3 -c "
import re,sys
walls=[int(m.group(1)) for l in open(sys.argv[1]) for m in [re.search(r'Wall time: (\d+)',l)] if m]
print(f'{len(walls)} ranks  min={min(walls)/1e6:.1f}ms  max={max(walls)/1e6:.1f}ms  mean={sum(walls)/len(walls)/1e6:.1f}ms')
" "$TRACE_BASE/log/run_switch.log"   # swap log path per run
```

Indicative numbers on this box (Qwen2-57B, 64 GPU, EP=16, batch=256):

| Run | Trace | Stage | Routes | max wall time |
|---|---|---|---|---:|
| 1D switch baseline                       | plain `direct`     | `stage9_single_switch`  | (none, switch)           | ~4.1 s *(rerun for exact number)* |
| Expander, **no piggyback**, no reconfig  | plain `direct`     | `stage4.1_numeric_pg`   | `routes_16n_8d_min_hops_seed315_b.json` | slowest — 2-hop congestion |
| Expander, **no piggyback**, reconfig     | plain `direct`     | `stage8a_reconfig_after`| `routes_16n_8d_min_hops_seed315_b.json` | slowest + reconfig cost |
| Expander + piggyback, no reconfig        | `direct_piggyback` | `stage4.1_numeric_pg`   | `routes_16n_direct_connect.json`        | ~4.55 s |
| Expander + piggyback, 8 ms reconfig      | `direct_piggyback` | `stage8a_reconfig_after`| `routes_16n_direct_connect.json`        | rerun to measure |

Expander-with-piggyback is a few percent slower than the switch upper bound —
the gap is the `(1 − f_pig)` residual bytes being paid for on the direct A→D
links. Expander-without-piggyback is significantly slower because ~8 of every
15 EP pairs per source traverse 2-hop paths with packet spraying.

### Pitfalls

- **Never run the expander with `routes_16n_8d_min_hops_seed315_b.json` when
  using `direct_piggyback`.** MLSynth already decomposed multi-hop traffic
  into 1-hop sends; giving the simulator a multi-hop routes file will cause
  it to packet-spray those "direct" sends over 2-hop paths again, doubling
  the bytes on those links and inflating latencies ~2×. Symptom: half of the
  8 direct sends per dispatch wave finish in ~1.6 ms (correct), the other
  half take ~3.3–3.5 ms (wrong). Use `routes_16n_direct_connect.json` instead.
- **Never reuse the piggyback trace for the switch run.** The piggyback trace
  has extra A→D residual bytes that only exist to compensate for expander
  multi-hop, so feeding it to the switch would inflate switch wall time by
  a few percent. Generate and preprocess the plain-direct config separately.
- **`stage4.1_numeric_pg/` vs `stage8a_reconfig_after/`**: the first has no
  reconfig markers. Running it with `--enable-reconfiguration=true` will crash
  the simulator; running `stage8a_reconfig_after/` with
  `--enable-reconfiguration=false` is wasteful but safe.
- **Docker can't follow symlinks**: if `extern/MLSynth/output` is symlinked
  (common on the remote box), mount the symlink target as a second `-v`.
  See [`run_moe_analytical.md`](../../commands/run_moe_analytical.md).
- **Wall-clock sim time is dominated by stdout logging** (~1 GB, ~11M lines
  per run). Redirect to `/dev/null` once correctness is validated.

---

## Extending to new workloads

For each new workload, add a section with:

1. Two config paths — one plain `direct` for the switch baseline, one
   `direct_piggyback` for the expander. Both must share the same parallelism,
   batch size, and model hyperparameters so the comparison is apples-to-apples.
2. Parallelism summary (TP/PP/DP/EP + global batch).
3. Phase 1+2 block — generate + preprocess both traces.
4. Phase 3a — switch baseline (plain-direct trace + `stage9_single_switch/` +
   `1D_64npus` configs).
5. Phase 3b — expander + piggyback, no reconfig (piggyback trace +
   `stage4.1_numeric_pg/` + matching `3D_ring_dims_<TP>_<PP>_<EP>`
   system/network configs + **direct-connect** routes).
6. Phase 3c — expander **without** piggyback (research-only): **plain-direct
   trace** (same as the switch), `stage4.1_numeric_pg/` or
   `stage8a_reconfig_after/`, + matching 3D configs + **multi-hop** routes
   file (`routes_16n_8d_min_hops_seed<seed>_<a|b>.json`).
7. Phase 3d — expander + piggyback **with** reconfiguration (piggyback trace +
   `stage8a_reconfig_after/` + same 3D configs + direct-connect routes + a
   reconfig JSON).
8. Any workload-specific pitfalls (unusual EP shape, torus vs FC, etc.).

## Related

- Trace generation: [`.cursor/commands/mlsynthgen.md`](../../commands/mlsynthgen.md)
- Preprocessing: [`.cursor/commands/mlsynth_moe_preprocess.md`](../../commands/mlsynth_moe_preprocess.md)
- Simulator flag reference: [`.cursor/commands/run_moe_analytical.md`](../../commands/run_moe_analytical.md)
- Piggyback routing internals: `extern/MLSynth/Layer/TransformerMoeLayer.py`
  (`_compute_ep_routing_direct_piggyback`).
