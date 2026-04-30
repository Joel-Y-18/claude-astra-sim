# Handoff — Llama4 Maverick (1024-GPU) on the topology comparison

You're picking up an ASTRA-sim + MLSynth setup that simulates MoE training
across two topologies (single-switch vs expander) and compares wall
times. Previous agents ran this flow for **Qwen2-57B** (64 GPU),
**DeepSeek-V3** (64 GPU, with piggyback variants), and **Mixtral 8x7B /
8x22B** (64 GPU, no piggyback).

Your job is the same shape as the **Mixtral** flow (no piggyback — see
§2) but at a different scale: **Llama4 Maverick at 1024 GPUs**, single
sequence length / batch size, switch vs expander, configurable BW.

Read `.cursor/skills/run-workload/SKILL.md` first. The DSv3 section is
the closest existing template; you're delivering a stripped-down version
of it (no `bp` / `bp+fr` / `nopb` modes, just `switch` and `expander`),
and the **Mixtral handoff** at `oric/handoffs/mixtral_handoff.md` is a
better structural template — same two-topology shape, just at 64 GPU
instead of 1024.

---

## 1. TL;DR — what to deliver

1. **One new YAML** in `extern/MLSynth/configs/`:
   `llama4_maverick_1024gpu_expander.yaml` (copy of the existing
   `llama4_maverick_1024gpu_file_dist.yaml` + `ep_routing: "multi_hop"`
   + `ep_routes_file`). The switch baseline reuses the existing
   `llama4_maverick_1024gpu_file_dist.yaml`. **No piggyback variant** —
   see §2.
2. **One trace-gen / preprocess script**:
   `april_scripts/gen_llama4_maverick_traces.sh`. Mirrors
   `gen_deepseek_traces.sh` but with two configs (switch + expander)
   instead of three.
3. **One run script**: `april_scripts/run_llama4_maverick.sh`. Mirrors
   `run_mixtral_b1k4k_s8k.sh` (flag-driven `RUN_1x/2x/4x`,
   `RUN_SWITCH`, `RUN_EXPANDER`). Default scope per the user's request:
   1 switch run + 1 expander run at 1x. Other BWs available via flags.
4. **Two small asset additions** (one network yml, one system json) —
   see §4. Trivial; the gen script can emit them at runtime.
5. Append a `Llama4 Maverick` section to
   `.cursor/skills/run-workload/SKILL.md` with phase commands and a
   switch-vs-expander wall-time table (no `bp` / `bp+fr` / `nopb`
   columns).
6. Commit + push: outer-repo on the `mlsynth` branch (skill update,
   handoff, scripts, network/system yml/json). MLSynth-submodule branch
   for the new YAML, then bump submodule pointer in the outer repo.

---

## 2. Why no piggyback on Llama4 Maverick

Llama4 Maverick uses **top-1 routing** (`num_experts_per_tok: 1`,
verified in all four `extern/MLSynth/configs/llama4_maverick_*.yaml`
files; matches Meta's published `config.json`). With top-K = 1 every
token lands on **exactly one** expert/rank — there is no co-occurring
mid rank to piggyback through. The piggyback decomposition's
`f_pig = P(token also on mid)` is **0 by construction**, so the bp /
bp+fr / nopb traces would carry byte-for-byte the same payload as the
plain `multi_hop` expander trace, and the wall times would be
indistinguishable.

This is the exact case the DSv3 handoff §1 flagged as the reason DSv3
(top-K = 8) was a good piggyback workload. Llama4 Maverick is the
opposite end and is **only** useful here as a topology-comparison data
point, not as a piggyback exercise.

**Secondary issue (mostly informational)**: even if you wanted to try
piggyback, `extern/MLSynth/Model/InterleavedMoeModel.py` (the model
class Llama4 Maverick uses) doesn't accept the `ep_fwd_combine_reduce`
constructor arg, and `synthesise_workload.py:122` doesn't pass it. So
`ep_fwd_combine_reduce: true` in the YAML would be silently dropped on
this model. (The `direct_piggyback` path *is* plumbed through, but
again, top-K = 1 makes it a no-op.) If a future workload wants
piggyback on an interleaved model, plumb the flag through
`InterleavedMoeModel`'s constructor + `TransformerMoeLayer` invocation
to match how `TransformerMoe` handles it.

So this benchmark just compares **single-switch baseline vs
32-node 8-degree expander** for Llama4 Maverick. Two topologies, no
piggyback variants.

---

## 3. The relevant repo pieces

### Outer repo: `/Users/oric/assignments/astra-sim-pytorch`

- `.cursor/skills/run-workload/SKILL.md` — source of truth. Phase 1+2
  (generate + preprocess), 3a (switch), and a Mixtral-style "plain
  expander" Phase 3 (no piggyback) are the recipes you'll run.
- `oric/handoffs/mixtral_handoff.md` — closest structural template.
  Two-topology, no piggyback, flag-driven script. Read it first; this
  handoff is the same shape at a different scale.
- `oric/handoffs/deepseek_v3_handoff.md` — DSv3 handoff. Useful for
  understanding the `multi_hop` / piggyback distinction and the trace
  stage names.
- `oric/mlsynth_preprocess/process_moe_mlsynth_traces.sh` — preprocess
  script. **No changes needed** — this script handles
  `InterleavedMegatronLM` orchestrator output the same way.
- `oric/expander_switch_graph/expander_32n_8d_seed315/routes_32n_8d_min_hops_seed315.json`
  — **the routes file you'll pass to `--ep-routes-file`**. 32-node
  8-degree expander, seed 315, min-hops routing. Same family as the
  16-node sub-graph DSv3 used; for Llama4 Maverick's EP=32 we use the
  full 32-node routes.
- `april_scripts/gen_deepseek_traces.sh` and
  `april_scripts/run_deepseek_4k.sh` — closest existing scripts to
  what you'll write. `gen_*` mirrors phase 1+2; `run_*` mirrors phase
  3a + phase 3-expander, with flags. Drop the `bp+fr` mode and the
  reconfig path → that's your `run_llama4_maverick.sh`.
- `april_scripts/run_mixtral_b1k4k_s8k.sh` — closer in shape (no
  piggyback, two topologies, flag-driven). Use this as the structural
  template; just swap the workload-specific paths/configs.
- `examples/network/analytical/1D_1024npus_shared_switch.yml` (100
  GB/s), `1D_1024npus_shared_switch_200gbps.yml`,
  `1D_1024npus_shared_switch_400gbps.yml` — switch network configs.
  Already exist for 1024-NPU.
- `examples/network/analytical/3D_dims_8_8_16_fc_200gbps.yml`,
  `3D_dims_8_8_16_fc_400gbps.yml` — expander network configs at 1024
  NPU. **Note the gap**: there is **no `3D_dims_8_8_16_fc_100gbps.yml`**
  yet — see §4.
- `examples/system/native_collectives/mlsynth_roofline/1D_1024npus.json`
  — system config for the switch run.
- `examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_8_8_16.json`
  — system config for the expander run. **Caveat**: it has
  `"active-chunks-per-dimension": 1` and `"collective-optimization":
  "localBWAware"`, which are the "DP collapses to clockwise-only"
  defaults. The Qwen2/DSv3/Mixtral expander runs use a *bidirectional*
  variant (`active-chunks-per-dimension: 2`, `collective-optimization:
  baseline`). See §4 — you'll need a bidirectional variant or an
  in-place edit; mismatching this against the Qwen2/DSv3 setup
  inflates the expander-vs-switch gap artificially.

### MLSynth submodule: `extern/MLSynth`

- `Model/InterleavedMoeModel.py` — the model class Llama4 Maverick
  uses (it has interleaved Dense + MoE layers, not pure MoE). Already
  plumbs `ep_routing` and `ep_routes_file`; **does not** plumb
  `ep_fwd_combine_reduce` (irrelevant for this benchmark — see §2).
- `Orchestrator/InterleavedMegatronLM.py` — the orchestrator that
  emits traces for the interleaved model. Already exists; no edits.
- `synthesise_workload.py` — entry point. Branches on
  `model_type: "interleaved_moe"` vs the regular MoE path. Already
  works.
- `configs/llama4_maverick_1024gpu_file_dist.yaml` — **switch baseline
  config, reuse as-is** (it has no `ep_routing` line, defaults to
  `direct` — exactly what we want for the switch trace, since on a
  shared switch every send is single-hop).
- `configs/llama4_maverick_1024gpu.yaml` — older variant with
  uniform token distribution. Don't use; the file_dist variant is the
  one we want for apples-to-apples vs DSv3/Mixtral.
- `configs/llama4_maverick_256gpu_file_dist.yaml` — 256-GPU smoke
  test. Useful for a sanity run before the full 1024-GPU sweep, but
  not the deliverable.
- `distribution_files/traffic_matrix_128experts.json` — the Llama4
  Maverick 128-expert distribution (extrapolated from Qwen2's
  64-expert profile). **Already exists**, no Phase 0 needed.

---

## 4. Asset gaps you'll fix before running

These are tiny — the gen script can emit them at the top, or you can
commit them as static files. Either is fine.

### 4a. Missing 100gbps fc network config (only if running 1x)

```yaml
# examples/network/analytical/3D_dims_8_8_16_fc_100gbps.yml
topology: [ FullyConnected, FullyConnected, FullyConnected ]
npus_count: [ 8, 8, 16 ]
bandwidth: [ 100.0, 100.0, 100.0 ]
latency: [ 500.0, 500.0, 500.0 ]
```

(For consistency with the existing `200gbps` / `400gbps` files; see
`3D_dims_8_8_16_fc_200gbps.yml`.) **Skip this file if `RUN_1x=false`**
in your run script.

### 4b. Bidirectional system config for the expander

The existing `3D_ring_dims_8_8_16.json` has
`active-chunks-per-dimension: 1` and `collective-optimization:
localBWAware`. Qwen2/DSv3/Mixtral expander runs use bidirectional
(`active-chunks-per-dimension: 2`, `collective-optimization:
baseline`); without those, DP all-reduce goes clockwise-only and the
expander wall time is ~2x what it should be.

You have two options:

- **Option A (safer)**: create a sibling file
  `3D_ring_dims_8_8_16_bidir.json` with the bidirectional settings,
  reference it in the expander run command. Lets you keep the original
  for any other study that depends on it.
- **Option B (simpler)**: edit `3D_ring_dims_8_8_16.json` in place to
  match `3D_ring_dims_1_4_16.json`'s settings. Check first that no
  other run script in the repo depends on `localBWAware` /
  single-direction behaviour for `8_8_16`. (`grep -rn 3D_ring_dims_8_8_16`
  to verify.)

Recommended bidirectional contents:

```json
{
    "scheduling-policy": "LIFO",
    "endpoint-delay": 10,
    "active-chunks-per-dimension": 2,
    "preferred-dataset-splits": 4,
    "all-reduce-implementation": ["ring", "ring", "ring"],
    "all-gather-implementation": ["ring", "ring", "ring"],
    "reduce-scatter-implementation": ["ring", "ring", "ring"],
    "all-to-all-implementation": ["direct", "direct", "direct"],
    "collective-optimization": "baseline",
    "local-mem-bw": 1600,
    "roofline-enabled": 1,
    "peak-perf": 800
}
```

---

## 5. Llama4 Maverick architecture (verified)

From `configs/llama4_maverick_1024gpu_file_dist.yaml` and matching
Meta's published `config.json`.

```
model_type              = "interleaved_moe"
num_dense_layers        = 24
num_moe_layers          = 24
total_layers            = 48          (3 Dense + 3 MoE per PP stage at PP=8)
sequence_len            = 4096
vocab_size              = 202048
hidden_size             = 5120
intermediate_size_mlp   = 16384       (Dense FFN, SwiGLU = 3 projections)
batch_size              = 1024        (1 sample per GPU baseline)
num_microbatches        = 16
bytes_per_val           = 2           (bf16)

moe:
  num_experts             = 128
  num_experts_per_tok     = 1         <-- TOP-1 ROUTING (see §2)
  num_shared_experts      = 0
  moe_intermediate_size   = 8192      (per-expert FFN hidden)
  capacity_factor         = 1.25

attention:                            (MLA approximated as GQA)
  num_attention_heads     = 40
  num_kv_heads            = 8

parallelism:
  pp_size                 = 8
  dense_tp_size           = 8
  dense_dp_size           = 16        (TP=8 × DP=16 × PP=8 = 1024 ✓)
  moe_ep_size             = 32
  moe_dp_size             = 4         (EP=32 × DP=4 × PP=8 = 1024 ✓)
  moe_tp_size             = 1
```

The TP=8 groups are subsets of EP=32 groups (4 TP groups per EP group),
which is what makes the dense + MoE parallelism shapes coexist on the
same physical 1024-GPU layout.

Physical layout = **[TP=8, PP=8, DP=16]** — that's what the
`3D_ring_dims_8_8_16.json` system config and `3D_dims_8_8_16_fc_*.yml`
network configs describe (8×8×16 = 1024). EP=32 is a logical
sub-grouping inside the physical layout, set via `parallelism.moe_ep_size`
and the `ep_routes_file` overlay at runtime.

---

## 6. Run flow

### Phase 1 + 2: Generate + preprocess (per config)

The new gen script (`april_scripts/gen_llama4_maverick_traces.sh`)
runs synthesise_workload.py + the preprocess script for both configs:

```bash
CONFIGS=(
    "configs/llama4_maverick_1024gpu_file_dist.yaml"   # switch baseline
    "configs/llama4_maverick_1024gpu_expander.yaml"    # multi_hop expander
)
```

For each: `cd extern/MLSynth && mlsynth_venv/bin/python synthesise_workload.py -c <cfg>`
followed by `bash oric/mlsynth_preprocess/process_moe_mlsynth_traces.sh
extern/MLSynth/output/<trace-dir>`.

Trace directory names auto-derived from `model.name`:

```
llama4-maverick-file-dist_<...>_1024B_4096S_202048V_5120d_2b_100scale       # switch
llama4-maverick-expander_<...>_1024B_4096S_202048V_5120d_2b_100scale        # expander
```

The exact directory suffix depends on how `InterleavedMegatronLM`
formats names — list `extern/MLSynth/output/` after the gen step and
read off the actual names. The interleaved orchestrator may format
parallelism differently from the pure-MoE one, e.g.
`16dpD_8tpD_4dpM_32epM_1tpM_8pp` vs the standard
`<dp>dp_<pp>pp_<tp>tp_<ep>ep`. Don't hard-code the trace name in your
run script until after you've seen the actual output of one gen run.

### Expander config skeleton (`llama4_maverick_1024gpu_expander.yaml`)

Copy `llama4_maverick_1024gpu_file_dist.yaml`. Change:

- `model.name`: `"llama4-maverick-expander"` (so the trace dir is
  distinct from the switch one).
- Under `moe:`, append:

  ```yaml
  ep_routing: "multi_hop"
  ep_routes_file: "../../oric/expander_switch_graph/expander_32n_8d_seed315/routes_32n_8d_min_hops_seed315.json"
  ```

  (Path is relative to `extern/MLSynth/` — that's the cwd
  `synthesise_workload.py` runs from. Mirror exactly how DSv3's
  `expander_piggyback*.yaml` writes the routes path; both relative
  forms work, just be consistent.)

**Why a separate config + trace**: the switch run uses MLSynth's
default `direct` mode (each pair sends single-hop, correct on a shared
switch). The expander run uses `multi_hop` so MLSynth bakes the
multi-hop path bytes into the trace itself (correct on a 32n-8d
expander where most pairs need 2+ hops). Mixtral's setup got away with
one trace because its 8-node fully-connected graph is degree-7 and
**every pair is direct** — for Llama4 Maverick's 32n-8d graph that's
not true (each rank has 8 direct neighbors and 23 multi-hop peers), so
you need the `multi_hop` trace.

### Phase 3a: Switch baseline

```bash
TRACE_BASE=extern/MLSynth/output/<switch-trace-name>
TRACE_NAME=<switch-trace-name>

docker run --rm --name astra-llama4-sw --shm-size=8g \
  -v /Users/oric/assignments/astra-sim-pytorch:/workspace -w /workspace astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=$TRACE_BASE/stage9_single_switch/$TRACE_NAME \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/1D_1024npus.json \
    --network-configuration=$SWITCH_NET \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=$TRACE_BASE/stage9_single_switch/comm_groups.json \
    --no-bw-recording=true --enable-reconfiguration=false \
    --ep-main-topo-split=true --ep-packet-size=10000 \
    --num-queues-per-dim=2 --link-random-queue=true" \
  > $TRACE_BASE/log/run_switch_${BW_TAG}.log 2>&1
```

### Phase 3 (expander): multi-hop on 32n-8d

```bash
TRACE_BASE=extern/MLSynth/output/<expander-trace-name>
TRACE_NAME=<expander-trace-name>
ROUTES_FILE=oric/expander_switch_graph/expander_32n_8d_seed315/routes_32n_8d_min_hops_seed315.json
SYS_CFG=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_8_8_16_bidir.json

docker run --rm --name astra-llama4-exp --shm-size=8g \
  -v /Users/oric/assignments/astra-sim-pytorch:/workspace -w /workspace astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=$TRACE_BASE/stage4.1_numeric_pg/$TRACE_NAME \
    --system-configuration=$SYS_CFG \
    --network-configuration=$EXP_NET \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=$TRACE_BASE/stage4.1_numeric_pg/comm_groups.json \
    --ep-bandwidth=$EP_BW --ep-routes-file=$ROUTES_FILE \
    --ep-packet-size=10000 --num-queues-per-dim=2 \
    --no-bw-recording=true --enable-reconfiguration=false" \
  > $TRACE_BASE/log/run_expander_${BW_TAG}.log 2>&1
```

(If you also want a reconfig variant — DSv3 ran bp+fr with
`--enable-reconfiguration=true --reconfiguration-config=examples/reconfiguration/uniform_8ms.json`
— add it as a separate flag like `RUN_EXPANDER_RECONFIG=true` and emit
both `run_expander_${BW}.log` and `run_expander_${BW}_reconfig8ms.log`.
The user's request was "1 run for switch, 1 run for expander" so
default reconfig OFF; add the flag for completeness.)

### Bandwidth mapping

| `BW_TAG` | `SWITCH_NET` | `EXP_NET` | `EP_BW` |
|---|---|---|---|
| 1x | `examples/network/analytical/1D_1024npus_shared_switch.yml` (100 GB/s) | `examples/network/analytical/3D_dims_8_8_16_fc_100gbps.yml` (50 GB/s/dim) | **12.5** (= 100 / 8) |
| 2x | `examples/network/analytical/1D_1024npus_shared_switch_200gbps.yml` (200) | `examples/network/analytical/3D_dims_8_8_16_fc_200gbps.yml` (100 GB/s/dim) | **25**   (= 200 / 8) |
| 4x | `examples/network/analytical/1D_1024npus_shared_switch_400gbps.yml` (400) | `examples/network/analytical/3D_dims_8_8_16_fc_400gbps.yml` (200 GB/s/dim) | **50**   (= 400 / 8) |

The `_fc_*gbps.yml` files declare the nominal per-dim BW; ASTRA-sim's
ring halves it for bidirectional sharing. **`EP_BW = nominal / 8`**
because each rank on the 32n-8d expander has 8 outgoing direct edges
(per-NIC bandwidth shared across them). This matches DSv3 (also
8-degree); it does **not** match Mixtral (`/7` on 8n direct-connect).

### Run-script flag layout (mirror Mixtral)

```bash
# Flags (top of run_llama4_maverick.sh)
RUN_1x=true
RUN_2x=false
RUN_4x=false
RUN_SWITCH=true
RUN_EXPANDER=true
RUN_EXPANDER_RECONFIG=false   # set true to also run expander with --enable-reconfiguration + uniform_8ms
EP_PKT=10000
```

Default scope per the user's "1 switch + 1 expander" request:
`RUN_1x=true, RUN_2x=false, RUN_4x=false` → 2 runs total. The user
will flip 2x/4x flags themselves to extend the sweep.

### Collect wall times

```bash
python3 -c "
import re,sys
walls=[int(m.group(1)) for l in open(sys.argv[1]) for m in [re.search(r'Wall time: (\d+)',l)] if m]
print(f'{len(walls)} ranks  min={min(walls)/1e6:.1f}ms  max={max(walls)/1e6:.1f}ms  mean={sum(walls)/len(walls)/1e6:.1f}ms')
" <log-file>
```

Expect 1024 wall-time lines per log (one per rank). Use **max** as
the reported wall time (DSv3 / Mixtral / Qwen2 conventions all agree
on this).

---

## 7. Non-obvious flags / pitfalls

Most carry over from SKILL.md. Llama4 Maverick-specific:

- **Top-1 routing makes piggyback a no-op.** Don't set
  `ep_routing: "direct_piggyback"` or `ep_fwd_combine_reduce: true`
  expecting any change vs `multi_hop`. They'd both produce the same
  bytes (and the second one is silently dropped on
  `InterleavedMoeModel` anyway). See §2.
- **Two traces, not one.** Unlike Mixtral (where the 8n graph is
  fully meshed and the `direct` trace works on both topologies),
  Llama4's 32n-8d expander has multi-hop pairs, so the switch run
  uses `direct` (`stage9_single_switch/`) and the expander run uses
  `multi_hop` (`stage4.1_numeric_pg/` from the *expander* trace, not
  from the switch trace). Two configs → two traces → don't cross
  them.
- **`--ep-bandwidth=12.5`, not 14.3.** 12.5 is the 8-degree expander
  value (100/8); 14.3 is Mixtral on 7-degree direct-connect-8n.
  Easy to copy-paste the wrong one. At 2x: `25`; at 4x: `50`.
- **Bidirectional system config required.** Don't use the stock
  `3D_ring_dims_8_8_16.json` as-is — it has
  `active-chunks-per-dimension: 1`. See §4b.
- **`--num-queues-per-dim=2`** required on the expander run for
  bidirectional all-reduce to work alongside the bidirectional
  system config. (Both the system config's `active-chunks-per-dimension: 2`
  and the runtime flag must agree; missing either re-collapses DP to
  one direction.)
- **Stdout dominates wall-clock.** 1024 GPUs × thousands of comm
  events ≈ many GB of stdout per run. Always redirect to a file.
  Validate correctness on a single rank's output first
  (`grep "Wall time" <log> | head`), then run the full sweep.
- **PP=8 and InterleavedMegatronLM scheduling.** The interleaved
  orchestrator emits 6 layers per PP stage (3 Dense + 3 MoE). If trace
  generation looks suspiciously fast/slow, sanity-check the per-stage
  layer count in `extern/MLSynth/Orchestrator/InterleavedMegatronLM.py`
  matches `(num_dense_layers + num_moe_layers) / pp_size = 48 / 8 = 6`.
- **Expander 100gbps file gap.** See §4a — `RUN_1x=true` requires
  this file to exist, and the gen script should emit it (or you create
  it once).

---

## 8. Definition of done

- [ ] `extern/MLSynth/configs/llama4_maverick_1024gpu_expander.yaml`
      committed on a new MLSynth branch off `moe_fixes` (e.g.
      `llama4_maverick_expander`), pushed.
- [ ] `april_scripts/gen_llama4_maverick_traces.sh` and
      `april_scripts/run_llama4_maverick.sh` committed on the outer
      `mlsynth` branch.
- [ ] `examples/network/analytical/3D_dims_8_8_16_fc_100gbps.yml` and
      bidirectional system config (in-place edit or new file) committed
      on the outer `mlsynth` branch.
- [ ] Wall times collected for at least
      `{switch, expander}` × `{1x}`. Flag-extensible to 2x/4x via
      script flags — but only the user's requested scope (1 switch + 1
      expander) is mandatory.
- [ ] `run-workload/SKILL.md` has a `Llama4 Maverick` section
      mirroring the Mixtral section (Phase 1+2 / Phase 3a /
      Phase 3-expander commands + a switch-vs-expander wall-time
      table).
- [ ] Outer-repo commit pushed on `mlsynth`. Submodule pointer bumped
      to the new MLSynth branch tip.

---

## 9. Sanity checks (before sinking time into 1024-GPU docker runs)

1. **Confirm the routes file is what you expect.** Open
   `oric/expander_switch_graph/expander_32n_8d_seed315/routes_32n_8d_min_hops_seed315.json`
   and verify it has 32 source nodes (`"0"` ... `"31"`), each with 31
   target nodes, each route's `path` starts at the source and ends at
   the target. Pick one non-direct pair (e.g. `routes."0"."5"`) and
   confirm the path has 2+ hops.
2. **Confirm EP-bandwidth math.** 32 nodes, degree 8 → each rank has 8
   direct neighbors → `--ep-bandwidth = nominal / 8`. At 1x (100 GB/s
   nominal): `12.5`. Compare against DSv3's `12.5` (same formula,
   different graph size). Mixtral's `14.3` is on a different graph
   (8n direct-connect) — don't transfer.
3. **Smoke-run on the 256-GPU config first.** `configs/llama4_maverick_256gpu_file_dist.yaml`
   exists. Generate + preprocess + switch run at 1x. Should finish in
   single-digit minutes. If wall-time numbers are sensible (10s of
   thousands of ms — 256 GPUs is tiny vs 1024, so not directly
   comparable, but it'll catch trace-generation or docker plumbing
   errors before a 1024-GPU run that takes hours).
4. **Confirm parallelism wires.** After preprocess, look at
   `<trace_base>/stage4.1_numeric_pg/comm_groups.json` for the
   expander trace and confirm:
   - 8 PP stages.
   - Each PP stage has 1 EP group of 32 ranks (DP=4 means 4 DP
     replicas per stage, but for InterleavedMegatronLM the EP group
     comes from `moe_ep_size=32`, which spans the full DP×TP plane
     within a stage).
   - The per-stage rank count is 128 (= 32 EP × 4 DP × 1 TP_MoE) for
     the MoE side, and 128 (= 8 TP × 16 DP) for the dense side.
   If something doesn't add up, the parallelism mapping in
   `InterleavedMegatronLM` may need scrutiny — but since the existing
   `llama4_maverick_1024gpu_file_dist.yaml` was designed to run at
   1024 GPUs with these exact dimensions, it should just work.

---

## 10. What this benchmark **does not** tell you

- **Anything about piggyback.** Top-K = 1 → `f_pig = 0` → piggyback is
  a no-op. If you want a piggyback story for an interleaved
  dense+MoE model at this scale, you need a top-K ≥ 2 variant. That's
  not Llama4 Maverick as published; it would be a what-if config and
  is out of scope here.
- **Reconfiguration cost vs piggyback savings.** DSv3's bp+fr table
  shows the trade-off (8ms reconfig cost vs ~3-5% multi-hop savings
  amortizes positively at 1x BW). Llama4 Maverick can't show this —
  there's no piggyback savings to amortize. The only reconfig
  comparison you could do here is "expander with 8ms reconfig vs
  expander without", which measures the raw 8ms tax (essentially
  constant across topologies and well-modeled by the existing DSv3
  numbers).
- **Real Llama4 Maverick training time.** Several approximations
  apply:
  - MLA attention approximated as GQA (40 Q heads, 8 KV heads).
  - Vocab embedding / output projection FLOPs may not match the
    interleaved-MoE Layer's accounting exactly at 202k vocab.
  - 128-expert traffic matrix is extrapolated from a 64-expert profile
    (Qwen2's), which is the standard approximation across the MoE
    benchmarks here. Fine for relative comparisons; absolute numbers
    are an over- or under-estimate depending on Llama4's actual
    routing distribution.
  - 1F1B pipeline schedule (no Llama4-specific schedule modeled).
  As with DSv3 and Mixtral, **only the relative comparison
  switch-vs-expander is meaningful**, not the absolute wall-time.

---

For reference (DSv3 64 GPU, max wall across 64 ranks; Llama4 Maverick
at 1024 GPU should be substantially slower per iteration due to model
size + scale, but expander-vs-switch ratio should be comparable):

| BW | DSv3 switch | DSv3 expander (bp+fr, 8ms reconfig) |
|---|---:|---:|
| 1x | 19842 ms | 21357 ms |
| 2x | 12322 ms | 13483 ms |
| 4x |  8727 ms |  9470 ms |

The Mixtral handoff has switch-vs-expander numbers in the same
ballpark on a smaller graph — useful for cross-checking that
expander/switch ratios make sense.

Good luck. Everything else is in `.cursor/skills/run-workload/SKILL.md`
under the DSv3 / Mixtral sections — your Llama4 Maverick section will
look the same minus the piggyback complexity.
