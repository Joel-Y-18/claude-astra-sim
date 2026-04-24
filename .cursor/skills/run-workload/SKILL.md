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
| Expander + piggyback | `direct_piggyback` MLSynth trace | **Asymmetric**: MLSynth pre-decomposes multi-hop pairs only for DISPATCH-direction phases (FWD dispatch + BWD grad_combine). COMBINE-direction phases (FWD combine + BWD grad_dispatch) emit plain multi-hop sends that the simulator resolves via the min-hops routes file. The simulator therefore needs a routes file that supports **both** 1-hop and 2-hop pairs (e.g. `routes_16n_8d_min_hops_seed315_b.json`). |
| Expander + piggyback **+ FWD-combine in-network reduce** | `direct_piggyback` + `ep_fwd_combine_reduce: true` MLSynth trace | Same dispatch decomposition as above, **plus** FWD combine now also decomposes multi-hop pairs: each leaf C sends its scaled expert output to the mid D (1-hop), and D fuses it into D's own direct D→A send (one scaled-vector-add per token, **no extra wire bytes** for the `f_pig` portion; the `(1 − f_pig)` residual is billed on D→A, exactly mirroring dispatch). BWD grad_dispatch stays plain multi-hop (can't fuse: the gating root needs each `o_i` separately to compute `dL/dr_i = dL/dy · o_i`). Simulator uses the same min-hops routes file (the 1-hop entries carry the decomposed FWD combine sends; the 2-hop entries still cover BWD grad_dispatch). |

So phase 1+2 runs twice (once per config); phase 3 has one command per topology.

## Workloads

| Workload | Status | Section |
|---|---|---|
| Qwen2-57B-A14B (64 GPU, EP=16) | documented | [Qwen2](#qwen2-57b-a14b-64-gpu-ep16) |
| DeepSeek-V3 (64 GPU, EP=16, all-MoE approximation) | documented | [DeepSeek-V3](#deepseek-v3-64-gpu-ep16-all-moe-approximation) |
| Llama3 | TODO | - |
| Llama4 Maverick | TODO | - |
| Mixtral 8×7B | TODO | - |

---

## Qwen2-57B-A14B (64 GPU, EP=16)

- **Parallelism**: TP=1, PP=4, DP=16, EP=16, global batch=256. All 16 GPUs in
  each PP stage form one EP group.
- **EP comm**: P2P sends/receives at 100 Gb/s (`--ep-bandwidth=12.5`).
- **Three configs** (each needs to be generated/preprocessed when you want its mode):

  | Purpose | Config path | `ep_routing` / flags |
  |---|---|---|
  | Switch baseline | `extern/MLSynth/configs/qwen2_57b_moe_64gpu_ep16_p2p_file_dist_tp1_dp16_4x_batch.yaml` | `direct` (default, no piggyback) |
  | Expander, dispatch-only piggyback | `extern/MLSynth/configs/qwen2_57b_moe_64gpu_ep16_p2p_expander_piggyback.yaml`           | `direct_piggyback` |
  | Expander, dispatch + FWD-combine reduce | `extern/MLSynth/configs/qwen2_57b_moe_64gpu_ep16_p2p_expander_piggyback_fwdreduce.yaml` | `direct_piggyback` + `ep_fwd_combine_reduce: true` |

- **Trace names produced** (referenced below as `$SWITCH_NAME` / `$EXP_NAME` / `$EXP_FR_NAME`):

  ```
  SWITCH_NAME=qwen2-moe-ep16-p2p-file-dist-tp1-dp16-4xbatch_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale
  EXP_NAME=qwen2-moe-ep16-p2p-expander-piggyback-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale
  EXP_FR_NAME=qwen2-moe-ep16-p2p-expander-piggyback-fwdreduce-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale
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
decomposed dispatch-direction multi-hop pairs into direct 1-hop sends, but
combine-direction phases still emit plain A→C sends for non-neighbor pairs.
The simulator therefore needs a routes file that provides both a 1-hop path
for each neighbor pair (used by decomposed dispatch sends) and a 2-hop path
for each non-neighbor pair (used by undecomposed combine sends) — the
`routes_16n_8d_min_hops_seed315_b.json` file does exactly that.

```bash
TRACE_BASE=extern/MLSynth/output/qwen2-moe-ep16-p2p-expander-piggyback-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale
TRACE_NAME=qwen2-moe-ep16-p2p-expander-piggyback-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale
ROUTES_FILE=oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json

docker rm -f astra-qwen-expander 2>/dev/null || true
docker run --rm --name astra-qwen-expander --shm-size=8g \
  -v /Users/oric/assignments/astra-sim-pytorch:/workspace -w /workspace astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=$TRACE_BASE/stage4.1_numeric_pg/$TRACE_NAME \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json \
    --network-configuration=examples/network/analytical/3D_dims_1_4_16_fc_100gbps.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=$TRACE_BASE/stage4.1_numeric_pg/comm_groups.json \
    --ep-bandwidth=12.5 --ep-routes-file=$ROUTES_FILE \
    --ep-packet-size=10000 --num-queues-per-dim=2 \
    --no-bw-recording=true --enable-reconfiguration=false" \
  > $TRACE_BASE/log/run_expander_piggyback.log 2>&1
```

Notes:
- `--ep-bandwidth=12.5` = 100 Gb/s per EP link (one of the 8 expander uplinks).
- **Bidirectional ring for DP all-reduce** — `--num-queues-per-dim=2` combined
  with the `3D_ring_dims_1_4_16.json` settings (`active-chunks-per-dimension: 2`,
  `collective-optimization: baseline`) makes each rank's DP all-reduce actually
  use both directions of the 16-rank ring. Without this, single-dimension
  all-reduce under `localBWAware` always calls `get_next_queue_at_level_first()`
  which is clockwise-only (see `astra-sim/system/QueueLevelHandler.cc`), so the
  ring operates at half its aggregate bandwidth and DP all-reduce takes ~2×
  longer (1118 ms vs 560 ms on the 1x configuration). Details:
  - `num-queues-per-dim=2` creates a CW queue (id 0) and an ACW queue (id 1).
  - `active-chunks-per-dimension=2` lets two of the four dataset-split chunks
    run concurrently per dim, so one goes CW and one goes ACW.
  - `collective-optimization: baseline` is the one that steers
    `Sys::generate_collective` into the branch that actually calls the
    alternating `get_next_queue_at_level()` for AllReduce. With the default
    `localBWAware`, single-dim AllReduce forces the CW-only `_first()` path.
  All three flags are load-bearing together — dropping any one reverts DP to
  the unidirectional ~1118 ms.
- `--ep-routes-file=...routes_16n_8d_min_hops_seed315_b.json` — min-hops routes:
  1 hop for direct neighbors (used by dispatch), 2 hops for non-neighbors
  (used by combine). Using `routes_16n_direct_connect.json` here would make
  the simulator treat every non-neighbor combine send as a 1-hop link, which
  is physically impossible on the expander.
- **Ring-halved fc bandwidth.** `3D_dims_1_4_16_fc_100gbps.yml` sets
  `bandwidth: [50, 50, 50]` GB/s/dim (not 100). The 3D fc dims represent
  rings where the fwd and bwd flows share one physical link, so the
  per-direction budget is half the "nominal" link rate. Do **not** use
  `3D_dims_1_4_16_fc.yml` (which has 100 GB/s/dim) as the 1x baseline — it
  is effectively a 2x-bandwidth run.
- MLSynth tags every piggyback-decomposed send with an `ep_direct_route=true`
  Chakra attribute. The simulator reads that attribute and bypasses the
  per-layer random permutation + packet-spraying, routing the send through
  the single 1-hop path in the routes file. Without the flag, the simulator
  re-permutes local ranks at every layer and MLSynth's fixed-adjacency
  decomposition is shuffled into random 2-hop pairs — piggyback ends up
  slower than no-piggyback. The flag is applied automatically; no CLI knob.
- `3D_ring_dims_1_4_16.json` encodes [TP=1, PP=4, EP=16] to match this config.

### Phase 3b': Simulate on expander + piggyback **with FWD-combine in-network reduction**

Same recipe as Phase 3b but uses the `fwdreduce` trace. The in-network
reduction only activates on FWD combine; dispatch decomposition is unchanged
(f_pig savings stack on both directions). BWD grad_dispatch still travels
plain multi-hop for the reason above.

```bash
TRACE_BASE=extern/MLSynth/output/qwen2-moe-ep16-p2p-expander-piggyback-fwdreduce-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale
TRACE_NAME=qwen2-moe-ep16-p2p-expander-piggyback-fwdreduce-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale
ROUTES_FILE=oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json

docker rm -f astra-qwen-expander-fwdreduce 2>/dev/null || true
docker run --rm --name astra-qwen-expander-fwdreduce --shm-size=8g \
  -v /Users/oric/assignments/astra-sim-pytorch:/workspace -w /workspace astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=$TRACE_BASE/stage4.1_numeric_pg/$TRACE_NAME \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json \
    --network-configuration=examples/network/analytical/3D_dims_1_4_16_fc_100gbps.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=$TRACE_BASE/stage4.1_numeric_pg/comm_groups.json \
    --ep-bandwidth=12.5 --ep-routes-file=$ROUTES_FILE \
    --ep-packet-size=10000 --num-queues-per-dim=2 \
    --no-bw-recording=true --enable-reconfiguration=false" \
  > $TRACE_BASE/log/run_bpfr_1x.log 2>&1
```

How the combine-reduce trace differs from the plain piggyback trace on the
wire (per multi-hop pair root=A, mid=D, leaf=C):

| Phase | Plain piggyback (dispatch only) | + FWD combine-reduce |
|---|---|---|
| FWD dispatch | A→D direct (`S_AD + (1−f_pig)·D_share`), D→C fwd (`D_share`) | same |
| FWD combine  | D→A direct (`S_DA`), plus simulator resolves C→D→A (`D_share` on each of the 2 hops) | **C→D fwd (`D_share`), D→A direct _fused_ (`S_DA + (1−f_pig)·D_share`)** |
| BWD grad_combine | A→D direct + D→C fwd (mirror of FWD dispatch) | same |
| BWD grad_dispatch | plain multi-hop | plain multi-hop (can't fuse — router gradient needs each `o_i` separately) |

MLSynth flags every C→D leaf send and every D→A fused send with
`ep_direct_route=true`, so the simulator takes the 1-hop entry straight from
the routes file (no per-layer permutation / packet-spray on the decomposed
sends). The fused D→A send carries a `data_deps` edge on the matching C→D
recv — the reduce is expressed purely as that dependency, no explicit
compute node (the per-token scaled-add is a work transfer from root A to
mid D, not new work).

The implementation is in
`extern/MLSynth/Layer/TransformerMoeLayer.py::_generate_ep_p2p_combine_reduce`
and smoke-tested by
`oric/expander_switch_graph/smoke_test_piggyback_impl.py` (asserts the
combine-reduce aggregate link-byte reduction equals the dispatch piggyback
reduction — 27.87% on this expander + uniform dist).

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
    --network-configuration=examples/network/analytical/3D_dims_1_4_16_fc_100gbps.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=$TRACE_BASE/stage4.1_numeric_pg/comm_groups.json \
    --ep-bandwidth=12.5 --ep-routes-file=$ROUTES_MULTIHOP \
    --ep-packet-size=10000 --num-queues-per-dim=2 \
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
    --network-configuration=examples/network/analytical/3D_dims_1_4_16_fc_100gbps.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=$TRACE_BASE/stage8a_reconfig_after/comm_groups.json \
    --ep-bandwidth=12.5 --ep-routes-file=$ROUTES_MULTIHOP \
    --ep-packet-size=10000 --num-queues-per-dim=2 \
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
ROUTES_FILE=oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json
RECONFIG=examples/reconfiguration/uniform_8ms.json   # pick any file under examples/reconfiguration/

docker rm -f astra-qwen-expander-reconfig 2>/dev/null || true
docker run --rm --name astra-qwen-expander-reconfig --shm-size=8g \
  -v /Users/oric/assignments/astra-sim-pytorch:/workspace -w /workspace astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=$TRACE_BASE/stage8a_reconfig_after/$TRACE_NAME \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json \
    --network-configuration=examples/network/analytical/3D_dims_1_4_16_fc_100gbps.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=$TRACE_BASE/stage8a_reconfig_after/comm_groups.json \
    --ep-bandwidth=12.5 --ep-routes-file=$ROUTES_FILE \
    --ep-packet-size=10000 --num-queues-per-dim=2 \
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

Indicative numbers on this box (Qwen2-57B, 64 GPU, EP=16, batch=256, max wall
across 64 ranks, no reconfig, **with** bidirectional-ring fix from Phase 3b):

| Link BW | switch | bp (dispatch) | bp + FWD-combine-reduce | no piggyback | bp vs switch | bp+fr vs switch | bp+fr vs bp |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1x (100 GB/s) | 3994 ms | 4621 ms | **4343 ms** | 4978 ms | +15.7% | +8.7% | −6.0% |
| 2x (200 GB/s) | 2957 ms | 3146 ms | **3041 ms** | 3308 ms | +6.4%  | +2.8% | −3.3% |
| 4x (400 GB/s) | 2502 ms | 2599 ms | **2547 ms** | 2652 ms | +3.9%  | +1.8% | −2.0% |

For reference, the pre-bidirectional-fix numbers were significantly worse:
1x switch/bp/nopb = 3994/5139/5514 ms (+28.7%/+38.1%). The ~500 ms reduction
comes entirely from DP all-reduce: per-rank DP drops from ~1118 ms to ~560
ms (matches switch's 570 ms).

Ordering at all bandwidths is consistent:
`switch  <  bp+FWD-combine-reduce  <  bp (dispatch only)  <  no piggyback`.
- `no piggyback → bp`: removes packet-sprayed 2-hop dispatch traffic
  (f_pig savings on A→D).
- `bp → bp+fr`: also removes 2-hop FWD combine traffic (f_pig savings on D→A,
  the transpose). BWD grad_dispatch still pays the 2-hop cost because
  reduction isn't feasible there.
- `bp+fr → switch`: residual `(1 − f_pig)` bytes on the decomposed paths and
  the undecomposed BWD grad_dispatch multi-hop.

The absolute improvement from `bp+fr` over `bp` shrinks with bandwidth
(278 / 105 / 52 ms at 1x / 2x / 4x) because the combine direction becomes a
smaller fraction of the critical path as the communication cost drops.

### Bandwidth-sweep runner

`oric/trace_slicing/run_full_sims_bw_sweep.sh` runs the three baseline
topologies (`switch`, `bp`, `nonpb`) at 1x / 2x / 4x sequentially and writes
logs under `extern/MLSynth/output/.../log/run_full_{switch,nonpb,bp}_{1x,2x,4x}.log`.
The FWD-combine-reduce mode (Phase 3b') is not yet wired into this script;
run it manually using the Phase 3b' recipe with `--network-configuration` /
`--ep-bandwidth` swapped per the BW row in the mapping below.
The script passes `--num-queues-per-dim=2` to every expander run and relies on
the `collective-optimization: baseline` / `active-chunks-per-dimension: 2`
settings in `3D_ring_dims_1_4_16.json` (see Phase 3b bidirectional-ring note).
The bandwidth mapping it uses:

| tag | switch net | fc (expander) net                              | ep-bandwidth |
|---|---|---|---|
| 1x | `1D_64npus_shared_switch.yml` (100 GB/s)       | `3D_dims_1_4_16_fc_100gbps.yml` (50 GB/s/dim)  | 12.5 |
| 2x | `1D_64npus_shared_switch_200gbps.yml` (200)    | `3D_dims_1_4_16_fc_200gbps.yml` (100 GB/s/dim) | 25   |
| 4x | `1D_64npus_shared_switch_400gbps.yml` (400)    | `3D_dims_1_4_16_fc_400gbps.yml` (200 GB/s/dim) | 50   |

The fc values are half the nominal link bandwidth because of the ring-halving
rule described in the Phase 3b note.

### Pitfalls

- **Unidirectional DP ring by default.** If you run the expander with the
  out-of-the-box `3D_ring_dims_1_4_16.json` (`collective-optimization:
  localBWAware`, `active-chunks-per-dimension: 1`) and no `--num-queues-per-dim`
  flag, the 16-rank DP all-reduce runs clockwise only and takes ~2× the
  expected time (~1118 ms/rank instead of ~560 ms/rank at 1x). The `_first`
  queue-allocator path used by single-dim all-reduce under `localBWAware` is
  wired to clockwise only; switching to `baseline` + 2 queues + 2 active
  chunks is what unlocks the ACW queue. See the Phase 3b note for the
  code-path reasoning.
- **`direct_piggyback` now requires the min-hops routes file, not
  direct-connect.** MLSynth decomposes dispatch-direction traffic into 1-hop
  sends but leaves combine-direction multi-hop sends untouched, so the
  simulator must be able to resolve both. Using
  `routes_16n_direct_connect.json` would make non-neighbor combine sends
  look like 1-hop links (physically impossible on the expander) and
  under-count congestion. Use
  `routes_16n_8d_min_hops_seed315_b.json` — the 1-hop entries cover the
  decomposed dispatch sends; the 2-hop entries cover the combine sends.
- **Ring-halving on the 3D fc network.** Use `3D_dims_1_4_16_fc_100gbps.yml`
  (bandwidth `[50, 50, 50]` GB/s/dim) as the 1x baseline for expander runs.
  `3D_dims_1_4_16_fc.yml` has `[100, 100, 100]` and is **already a 2x run**;
  mixing it with a 1x switch would make the expander look artificially fast.
  The bandwidth in fc configs is per-direction; the nominal link carries the
  fwd and bwd flows sharing that one link.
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

## DeepSeek-V3 (64 GPU, EP=16, all-MoE approximation)

- **Parallelism**: TP=1, PP=4, DP=16, EP=16, global batch=256. Identical shape
  to the Qwen2-57B run — reuses `3D_ring_dims_1_4_16.json`,
  `3D_dims_1_4_16_fc_100gbps.yml`, and `routes_16n_8d_min_hops_seed315_b.json`
  verbatim, so DSv3 numbers are directly comparable to Qwen2.
- **EP comm**: P2P sends/receives at 100 Gb/s (`--ep-bandwidth=12.5`).
- **Model approximations** (see `oric/handoffs/deepseek_v3_handoff.md`):
  - **58 MoE layers only, 3 dense layers dropped.** DSv3 has
    `num_hidden_layers=61` with `first_k_dense_replace=3`. We set
    `num_layers=58` in the YAML and model every layer via `TransformerMoe`.
    This is the worst case for piggyback: every layer contributes MoE comm,
    so piggyback gain is as large as it can be relative to total step time.
    If piggyback looks worthwhile here it will look even better in any
    real mixed dense+MoE config.
  - **MLA approximated as MHA** (`num_attention_heads = num_kv_heads = 128`).
    MLSynth doesn't model the low-rank KV compression. Attention is not the
    bottleneck in MoE training, so the approximation is acceptable.
  - **256-expert traffic matrix extrapolated from the 64-expert profile**
    via `oric/trace_generation/extrapolate_expert_distribution.py`. The
    extrapolation assumes independent top-K; DSv3's actual group-limited
    routing (`n_group=8, topk_group=4`) produces a slightly more
    concentrated distribution, so reported piggyback gains are a first-order
    approximation.
- **Three configs** (each needs to be generated/preprocessed when you want its mode):

  | Purpose | Config path | `ep_routing` / flags |
  |---|---|---|
  | Switch baseline | `extern/MLSynth/configs/deepseek_v3_moe_64gpu_ep16_p2p_file_dist_tp1_dp16.yaml` | `direct` (default, no piggyback) |
  | Expander, dispatch-only piggyback | `extern/MLSynth/configs/deepseek_v3_moe_64gpu_ep16_p2p_expander_piggyback.yaml` | `direct_piggyback` |
  | Expander, dispatch + FWD-combine reduce | `extern/MLSynth/configs/deepseek_v3_moe_64gpu_ep16_p2p_expander_piggyback_fwdreduce.yaml` | `direct_piggyback` + `ep_fwd_combine_reduce: true` |

- **Trace names produced** (referenced below as `$DS_SWITCH_NAME` / `$DS_BP_NAME` / `$DS_BPFR_NAME`):

  ```
  DS_SWITCH_NAME=deepseek-v3-ep16-p2p-file-dist-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_129280V_7168d_2b_100scale
  DS_BP_NAME=deepseek-v3-ep16-p2p-expander-piggyback-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_129280V_7168d_2b_100scale
  DS_BPFR_NAME=deepseek-v3-ep16-p2p-expander-piggyback-fwdreduce-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_129280V_7168d_2b_100scale
  ```

### Phase 0: One-time — extrapolate the 256-expert traffic matrix

```bash
cd extern/MLSynth && \
  mlsynth_venv/bin/python ../../oric/trace_generation/extrapolate_expert_distribution.py \
    distribution_files/traffic_matrix_64experts_per_iteration.json \
    distribution_files/traffic_matrix_256experts_per_iteration.json \
    --target-experts 256
cd -
```

Only needs to be run once; the output file is committed alongside the
16/32/64/128-expert distribution files.

### Phase 1 + 2: Generate and preprocess all three traces

```bash
# Switch baseline trace (plain direct, no piggyback)
cd extern/MLSynth && \
  mlsynth_venv/bin/python synthesise_workload.py \
    -c configs/deepseek_v3_moe_64gpu_ep16_p2p_file_dist_tp1_dp16.yaml
cd -
bash ./oric/mlsynth_preprocess/process_moe_mlsynth_traces.sh \
  extern/MLSynth/output/deepseek-v3-ep16-p2p-file-dist-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_129280V_7168d_2b_100scale

# Expander dispatch-only piggyback trace
cd extern/MLSynth && \
  mlsynth_venv/bin/python synthesise_workload.py \
    -c configs/deepseek_v3_moe_64gpu_ep16_p2p_expander_piggyback.yaml
cd -
bash ./oric/mlsynth_preprocess/process_moe_mlsynth_traces.sh \
  extern/MLSynth/output/deepseek-v3-ep16-p2p-expander-piggyback-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_129280V_7168d_2b_100scale

# Expander piggyback + FWD-combine reduce trace
cd extern/MLSynth && \
  mlsynth_venv/bin/python synthesise_workload.py \
    -c configs/deepseek_v3_moe_64gpu_ep16_p2p_expander_piggyback_fwdreduce.yaml
cd -
bash ./oric/mlsynth_preprocess/process_moe_mlsynth_traces.sh \
  extern/MLSynth/output/deepseek-v3-ep16-p2p-expander-piggyback-fwdreduce-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_129280V_7168d_2b_100scale
```

Runtime on this box: ~25 s generate (switch) / ~50 s (piggyback variants) +
~10-30 s preprocess per trace.

### Phase 3a: Switch baseline (DSv3)

Switch trace + `stage9_single_switch/` + 1D configs. Same recipe as Qwen2
Phase 3a, just different paths.

```bash
TRACE_BASE=extern/MLSynth/output/deepseek-v3-ep16-p2p-file-dist-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_129280V_7168d_2b_100scale
TRACE_NAME=deepseek-v3-ep16-p2p-file-dist-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_129280V_7168d_2b_100scale

docker rm -f astra-dsv3-switch 2>/dev/null || true
docker run --rm --name astra-dsv3-switch --shm-size=8g \
  -v /Users/oric/assignments/astra-sim-pytorch:/workspace -w /workspace astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=$TRACE_BASE/stage9_single_switch/$TRACE_NAME \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/1D_64npus.json \
    --network-configuration=examples/network/analytical/1D_64npus_shared_switch.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=$TRACE_BASE/stage9_single_switch/comm_groups.json \
    --no-bw-recording=true --enable-reconfiguration=false \
    --ep-main-topo-split=true --ep-packet-size=10000 --link-random-queue=true" \
  > $TRACE_BASE/log/run_switch_1x.log 2>&1
```

### Phase 3b: Expander + dispatch-only piggyback (DSv3)

Piggyback trace + `stage4.1_numeric_pg/` + 3D expander configs + min-hops
routes. See the Qwen2 Phase 3b note for the bidirectional-ring and
ring-halving caveats; all the same flags apply.

```bash
TRACE_BASE=extern/MLSynth/output/deepseek-v3-ep16-p2p-expander-piggyback-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_129280V_7168d_2b_100scale
TRACE_NAME=deepseek-v3-ep16-p2p-expander-piggyback-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_129280V_7168d_2b_100scale
ROUTES_FILE=oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json

docker rm -f astra-dsv3-bp 2>/dev/null || true
docker run --rm --name astra-dsv3-bp --shm-size=8g \
  -v /Users/oric/assignments/astra-sim-pytorch:/workspace -w /workspace astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=$TRACE_BASE/stage4.1_numeric_pg/$TRACE_NAME \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json \
    --network-configuration=examples/network/analytical/3D_dims_1_4_16_fc_100gbps.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=$TRACE_BASE/stage4.1_numeric_pg/comm_groups.json \
    --ep-bandwidth=12.5 --ep-routes-file=$ROUTES_FILE \
    --ep-packet-size=10000 --num-queues-per-dim=2 \
    --no-bw-recording=true --enable-reconfiguration=false" \
  > $TRACE_BASE/log/run_bp_1x.log 2>&1
```

### Phase 3b': Expander + piggyback **+ FWD-combine in-network reduce** (DSv3)

Uses the `fwdreduce` trace; everything else is identical to Phase 3b.

```bash
TRACE_BASE=extern/MLSynth/output/deepseek-v3-ep16-p2p-expander-piggyback-fwdreduce-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_129280V_7168d_2b_100scale
TRACE_NAME=deepseek-v3-ep16-p2p-expander-piggyback-fwdreduce-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_129280V_7168d_2b_100scale
ROUTES_FILE=oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json

docker rm -f astra-dsv3-bpfr 2>/dev/null || true
docker run --rm --name astra-dsv3-bpfr --shm-size=8g \
  -v /Users/oric/assignments/astra-sim-pytorch:/workspace -w /workspace astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=$TRACE_BASE/stage4.1_numeric_pg/$TRACE_NAME \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json \
    --network-configuration=examples/network/analytical/3D_dims_1_4_16_fc_100gbps.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=$TRACE_BASE/stage4.1_numeric_pg/comm_groups.json \
    --ep-bandwidth=12.5 --ep-routes-file=$ROUTES_FILE \
    --ep-packet-size=10000 --num-queues-per-dim=2 \
    --no-bw-recording=true --enable-reconfiguration=false" \
  > $TRACE_BASE/log/run_bpfr_1x.log 2>&1
```

### Phase 3c: Expander **without** piggyback (DSv3, ablation)

Uses the **switch trace** (plain `direct`, `$DS_SWITCH_NAME`) with the
expander infrastructure and the min-hops routes file. Same recipe as Qwen2
Phase 3c.

```bash
TRACE_BASE=extern/MLSynth/output/deepseek-v3-ep16-p2p-file-dist-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_129280V_7168d_2b_100scale
TRACE_NAME=deepseek-v3-ep16-p2p-file-dist-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_129280V_7168d_2b_100scale
ROUTES_MULTIHOP=oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json

docker rm -f astra-dsv3-nopb 2>/dev/null || true
docker run --rm --name astra-dsv3-nopb --shm-size=8g \
  -v /Users/oric/assignments/astra-sim-pytorch:/workspace -w /workspace astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=$TRACE_BASE/stage4.1_numeric_pg/$TRACE_NAME \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json \
    --network-configuration=examples/network/analytical/3D_dims_1_4_16_fc_100gbps.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=$TRACE_BASE/stage4.1_numeric_pg/comm_groups.json \
    --ep-bandwidth=12.5 --ep-routes-file=$ROUTES_MULTIHOP \
    --ep-packet-size=10000 --num-queues-per-dim=2 \
    --no-bw-recording=true --enable-reconfiguration=false" \
  > $TRACE_BASE/log/run_nopb_1x.log 2>&1
```

### Indicative numbers

DeepSeek-V3, 64 GPU, EP=16, batch=256, max wall across 64 ranks, no
reconfig:

| Link BW | switch | bp (dispatch) | bp + FWD-combine-reduce | no piggyback | bp vs switch | bp+fr vs switch | bp+fr vs bp | bp+fr vs nopb |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x (100 GB/s) | 19842 ms | 22015 ms | **21357 ms** | 23636 ms | +10.9% | +7.6% | −3.0% | −9.6% |
| 2x (200 GB/s) | 12322 ms | 13775 ms | **13483 ms** | 14542 ms | +11.8% | +9.4% | −2.1% | −7.3% |
| 4x (400 GB/s) |  8727 ms |  9645 ms |  **9470 ms** | 10043 ms | +10.5% | +8.5% | −1.8% | −5.7% |

Ordering matches Qwen2 at every BW: `switch < bp+fr < bp < nopb`. The
absolute bp+fr→bp improvement (658 / 292 / 175 ms at 1x / 2x / 4x) shrinks
with bandwidth, same pattern as Qwen2 — the combine-direction savings
become a smaller fraction of the critical path as comm cost drops.

DSv3-vs-Qwen2 observation: unlike Qwen2 where `bp vs switch` collapses
quickly with bandwidth (+15.7% → +6.4% → +3.9%), DSv3's `bp vs switch`
gap stays roughly constant (+10.9% → +11.8% → +10.5%). DSv3 has 2x the
hidden size and 4x the experts/rank of Qwen2 at the same parallelism
shape, so per-layer expert compute is a bigger share of the critical path
and the expander's multi-hop residual cost remains a consistent tax at
every BW point rather than fading out.

To rerun the full sweep after a code change: the 12 runs above can be
reproduced with three docker invocations per BW for `{switch, bp, nopb}`
and the Phase-3b' recipe for `bp+fr`. The Qwen2 sweep script
`oric/trace_slicing/run_full_sims_bw_sweep.sh` covers the
`{switch, bp, nopb}` legs out of the box and can be edited to point at
the DSv3 trace bases; the `bp+fr` leg must be run manually per-BW per the
Phase 3b' recipe above, swapping `--network-configuration` /
`--ep-bandwidth` per the BW mapping in the Qwen2 "Bandwidth-sweep runner"
subsection.

### DSv3-specific pitfalls

- **All-MoE approximation** is a worst case for piggyback measurement; the
  3 dense layers are not modeled. If you see numbers that look too small
  relative to the Qwen2 reference, confirm `num_layers=58` and that
  `TransformerMoe` is being used (not `InterleavedMoeModel`, whose
  alternating dense/MoE pattern doesn't fit DSv3's 3-dense-then-MoE
  layout).
- **MHA-approximated MLA** — aggregate attention parameter count and FLOPs
  are accidentally within ~10% of true DSv3 MLA (MHA with 128/128 heads at
  H=7168 gives 4H²≈205M params; real DSv3 MLA
  `q_a + q_b + kv_a + kv_b + o_proj ≈ 187M`). The internal structure (low-
  rank projections with kv_lora_rank=512, RoPE/no-RoPE split heads, etc.)
  is completely different, so activation memory is not modeled accurately
  — but the trace-level compute/comm accounting is close. If attention
  becomes a noticeable fraction of the reported wall time, flag it — MoE
  training runs should be comm-bound.
- **256-expert extrapolation** implicitly assumes independent top-K. DSv3's
  group-limited routing (`n_group=8, topk_group=4`) produces slightly more
  concentrated expert load; the extrapolated matrix is a first-order
  approximation. If piggyback numbers look suspect, swap in
  `token_distribution: "uniform"` as a sanity check — the relative
  ordering should still hold.
- **MTP heads not modeled**. DSv3 trains with Multi-Token Prediction
  auxiliary heads (~5% additional compute at the end of the pipeline).
  MLSynth has no MTP, so reported wall times slightly *under*-predict real
  step time. Symmetric across topologies (doesn't change
  switch/bp/bp+fr/nopb ordering or piggyback savings fractions).
- **FP8 → bf16 conversion**. DSv3 actually trains in FP8 mixed precision.
  The config uses `bytes_per_val: 2` (bf16), so every EP dispatch/combine
  payload is modeled at 2× the real per-token byte cost. Absolute wall
  times are therefore upper bounds on FP8-optimized runs; the relative
  comparison between topologies is unaffected because every mode uses the
  same `bytes_per_val`.
- **DualPipe → 1F1B**. DSv3 uses a custom zero-bubble pipeline schedule
  (DualPipe); MLSynth emits a vanilla 1F1B schedule. Affects the pipeline
  bubble term (so absolute step time is pessimistic for PP=4) but not EP
  comm volume. Also symmetric across topologies.
- The last three bullets all shift absolute numbers by a constant factor
  across all four topologies (switch, bp, bp+fr, nopb), so the benchmark
  is fit for its intended purpose — quantifying topology/piggyback
  *relative* behavior — even though the absolute ms values are not
  directly comparable to on-hardware DSv3 training numbers.

---

## Extending to new workloads

For each new workload, add a section with:

1. Up to three config paths — one plain `direct` for the switch baseline,
   one `direct_piggyback` for the dispatch-only expander path, and
   optionally one `direct_piggyback` + `ep_fwd_combine_reduce: true` for the
   FWD-combine-reduce variant. All must share the same parallelism, batch
   size, and model hyperparameters so the comparison is apples-to-apples.
2. Parallelism summary (TP/PP/DP/EP + global batch).
3. Phase 1+2 block — generate + preprocess both traces.
4. Phase 3a — switch baseline (plain-direct trace + `stage9_single_switch/` +
   `1D_64npus` configs).
5. Phase 3b — expander + piggyback, no reconfig (piggyback trace +
   `stage4.1_numeric_pg/` + matching `3D_ring_dims_<TP>_<PP>_<EP>`
   system/network configs (use the `_100gbps` variant for a 1x baseline —
   bandwidth is halved to represent per-direction ring bandwidth) +
   **min-hops** routes — the same file the switch uses here for non-piggyback
   expander runs). Pass `--num-queues-per-dim=2` and set
   `active-chunks-per-dimension: 2`, `collective-optimization: baseline`
   in the ring JSON to enable bidirectional DP all-reduce.
6. Phase 3c — expander **without** piggyback (research-only): **plain-direct
   trace** (same as the switch), `stage4.1_numeric_pg/` or
   `stage8a_reconfig_after/`, + matching 3D configs + **multi-hop** routes
   file (`routes_16n_8d_min_hops_seed<seed>_<a|b>.json`).
7. Phase 3d — expander + piggyback **with** reconfiguration (piggyback trace +
   `stage8a_reconfig_after/` + same 3D configs + min-hops routes + a
   reconfig JSON).
8. Any workload-specific pitfalls (unusual EP shape, torus vs FC, etc.).

## Related

- Trace generation: [`.cursor/commands/mlsynthgen.md`](../../commands/mlsynthgen.md)
- Preprocessing: [`.cursor/commands/mlsynth_moe_preprocess.md`](../../commands/mlsynth_moe_preprocess.md)
- Simulator flag reference: [`.cursor/commands/run_moe_analytical.md`](../../commands/run_moe_analytical.md)
- Piggyback routing internals: `extern/MLSynth/Layer/TransformerMoeLayer.py`
  (`_compute_ep_routing_direct_piggyback`).
