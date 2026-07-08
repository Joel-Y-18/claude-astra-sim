# Handoff — Add Mixtral (8x7B and 8x22B) to the topology comparison

You're picking up an ASTRA-sim + MLSynth setup that simulates MoE training
on a 64-GPU target across two topologies (single-switch vs expander) and
compares wall times. The previous agent ran the **DeepSeek-V3** workload
through this flow (with piggyback variants). Your job is to do the same
for **Mixtral 8x7B and / or 8x22B** — but **without piggyback** (see §2).

Read `.cursor/skills/run-workload/SKILL.md` first. The DSv3 section is
the closest existing template; you're delivering a stripped-down version
of it (no `bp` / `bp+fr` / `nopb` modes, just `switch` and `expander`).

---

## 1. TL;DR — what to deliver

0. **Before running anything, ask the user the scope question in §5.**
   Mixtral has 4 candidate workloads (8x7B vs 8x22B × 4k vs 16k seq); the
   user needs to pick how many to run, and whether to do the full 1x/2x/4x
   BW sweep or just 1x.
1. **Use the existing Mixtral configs as-is** — no new YAMLs needed
   unless the user wants to rename them. `extern/MLSynth/configs/`
   already contains:
   - `mixtral_8x7b_moe_64gpu_4k.yaml`
   - `mixtral_8x7b_moe_64gpu_16k.yaml`
   - `mixtral_22b_moe_64gpu_4k.yaml`
   - `mixtral_22b_moe_64gpu_16k.yaml`

   All four have `ep: 8`, `num_experts_per_tok: 2`, no `ep_routing` line
   (so `ep_routing` defaults to `direct` — exactly what we want; no
   piggyback decomposition).
2. Generate + preprocess each chosen config (Phase 1+2 of SKILL.md).
3. Run **two** modes per config per BW (switch and expander). No bp /
   bp+fr / nopb.
4. Append a `Mixtral` section to `run-workload/SKILL.md` mirroring the
   DSv3 section, with a 2-mode (switch / expander) wall-time table.
5. Commit + push: MLSynth-submodule changes are minimal (likely zero
   YAML changes; maybe just a model.name rename) — discuss with user
   before branching. Outer repo (skill update) on the `mlsynth` branch.

---

## 2. Why no piggyback on Mixtral

Mixtral has only **8 routed experts** (verified from existing configs and
HF `MixtralConfig`), forcing EP ≤ 8. The previous agent's DSv3 work used
a 16-node degree-8 expander where each rank had 7 direct neighbors and 8
multi-hop peers — that's where piggyback's whole value comes from
(decomposing the multi-hop traffic into 1-hop sends through a mid).

For Mixtral's 8-rank EP group, the only routes file in the repo is
`oric/expander_switch_graph/direct_connect_8n/routes_8n_direct.json`,
which is **fully meshed** (each rank has 7 direct neighbors, **zero**
multi-hop peers). Piggyback's `_compute_ep_routing_direct_piggyback`
would decompose zero pairs on this graph; the bp / bp+fr / nopb traces
would be byte-for-byte identical to the switch baseline trace.

**Note on top-K**: Mixtral has `num_experts_per_tok = 2` (top-K=2). The
user's intuition was "top-K=1 makes piggyback useless"; the actual
top-K=2 *would* allow piggyback in principle (with much smaller `f_pig`
than DSv3's top-K=8). But the structural problem above (no multi-hop
pairs on the only available 8-node graph) makes the question moot — top-K
doesn't matter when there's nothing to decompose.

So this benchmark just compares **single-switch baseline vs
direct-connect-8 expander** for Mixtral. Two topologies, no piggyback
variants.

---

## 3. The relevant repo pieces

### Outer repo: `/Users/oric/assignments/astra-sim-pytorch`

- `.cursor/skills/run-workload/SKILL.md` — source of truth. Phase 0
  (Phase 0 is "extrapolate expert distribution"; not needed for Mixtral —
  the existing `traffic_matrix_8experts_per_iteration.json` already
  covers 8 experts). Phases 1+2 (generate + preprocess), 3a (switch),
  and a stripped-down Phase 3-equivalent for the expander (basically
  Phase 3c from the DSv3 section, with the `direct_connect_8n` routes
  file) are the recipes you'll run.
- `oric/handoffs/deepseek_v3_handoff.md` — DSv3 handoff for reference.
  The flow is the same; you're just dropping the piggyback variants.
- `oric/mlsynth_preprocess/process_moe_mlsynth_traces.sh` — same
  preprocess script. No changes.
- `oric/expander_switch_graph/direct_connect_8n/routes_8n_direct.json` —
  the 8-node fully-connected routes file. **This is what you'll pass to
  `--ep-routes-file` for the expander runs.**
- `run_mixtral_seqlen_sims.sh` (untracked, root of repo) — a previous
  agent's WIP shell script for Mixtral runs. **Read it for context** but
  don't rely on it directly: most of its body is commented out, the
  active block is for a 4×4×4 *torus* topology that doesn't match this
  benchmark, and the EP-bandwidth mapping (`100→14.3, 200→28.6, 400→57.1`)
  it uses is the same one we want — confirms the values.
- `examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json`
  and `examples/network/analytical/3D_dims_1_4_16_fc_*gbps.yml` — the
  same system / network configs Qwen2/DSv3 use. Reused verbatim. The dims
  are physical `[TP=1, PP=4, DP=16]` = 64 GPUs; EP=8 is a logical
  sub-grouping inside DP=16 (each PP stage's 16 DP ranks form 2 EP
  groups of 8) and is set via the YAML's `parallelism.ep` field plus the
  `ep_routes_file` overlay. **No new system / network configs needed.**
- `examples/system/native_collectives/mlsynth_roofline/1D_64npus.json`
  and `examples/network/analytical/1D_64npus_shared_switch{,_200gbps,_400gbps}.yml`
  — the switch-baseline configs, unchanged from DSv3.
- `oric/trace_slicing/run_full_sims_bw_sweep.sh` — Qwen2 sweep script.
  Could be edited to point at Mixtral, but it has 3 modes hardwired
  (`switch, bp, nonpb`) and you only want 2; cleaner to write a
  Mixtral-specific sweep script (`run_mixtral_topo_bw_sweep.sh`?) or just
  inline the docker invocations.

### MLSynth submodule: `extern/MLSynth`

- `Layer/TransformerMoeLayer.py`, `Model/TransformerMoe.py`,
  `synthesise_workload.py` — unchanged. No code edits expected.
- `configs/mixtral_8x7b_moe_64gpu_{4k,16k}.yaml` — Mixtral 8x7B configs,
  reusable as-is.
- `configs/mixtral_22b_moe_64gpu_{4k,16k}.yaml` — Mixtral 8x22B configs,
  reusable as-is. **Caveat**: the 22B config approximates the actual
  Mixtral-8x22B values (`hidden_size=5120, intermediate_size=17920,
  num_heads=40 (MHA)`); HuggingFace's actual values are
  `hidden_size=6144, intermediate_size=16384, num_heads=48,
  num_kv_heads=8 (GQA)`. Ask the user whether to update the config
  before running.
- `distribution_files/traffic_matrix_8experts_per_iteration.json` — the
  Mixtral traffic matrix, **already exists**. No Phase 0 extrapolation
  needed.

---

## 4. Mixtral architecture (verified)

Both verified from the existing configs and HuggingFace `MixtralConfig`.

### Mixtral 8x7B (`configs/mixtral_8x7b_moe_64gpu_4k.yaml`)

```
num_layers              = 32
sequence_len            = 4096          # 16k variant exists too
vocab_size              = 32000
hidden_size             = 4096
num_experts             = 8             # Mixtral hard limit
num_experts_per_tok     = 2             # TOP-K = 2
num_shared_experts      = 0             # Mixtral has no shared experts
moe_intermediate_size   = 14336         # 3.5 * hidden_size
num_attention_heads     = 32
num_kv_heads            = 8             # GQA (4:1)
batch_size              = 256
num_microbatches        = 16
bytes_per_val           = 2             # bf16
parallelism             : DP=16, PP=4, TP=1, EP=8
```

### Mixtral 8x22B (`configs/mixtral_22b_moe_64gpu_4k.yaml`) — sim-approx

```
num_layers              = 32
sequence_len            = 4096          # 16k variant exists too
vocab_size              = 32000
hidden_size             = 5120          # SIM APPROX. HF actual: 6144
num_experts             = 8
num_experts_per_tok     = 2
num_shared_experts      = 0
moe_intermediate_size   = 17920         # SIM APPROX. HF actual: 16384
num_attention_heads     = 40            # SIM APPROX. HF actual: 48
num_kv_heads            = 40            # MHA per existing config (HF: GQA, num_kv=8)
batch_size              = 256
num_microbatches        = 16
bytes_per_val           = 2
parallelism             : DP=16, PP=4, TP=1, EP=8
```

If the user wants HF-canonical 8x22B numbers, edit the existing config in
place (re-derive the 22B trace name with the new `hidden_size` /
`vocab_size`).

---

## 5. Scope question — **ASK THE USER FIRST**

Mixtral has up to **4 workload variants** (8x7B vs 8x22B × 4k vs 16k seq)
× **2 topologies** (switch, expander) × up to **3 BWs** (1x, 2x, 4x) =
24 runs at the maximum. Send the user a short question covering:

| Axis | Options |
|---|---|
| Models | 8x7B only / 8x22B only / both |
| Sequence lengths | 4k only / 16k only / both |
| BW sweep | 1x only (fastest) / 1x + 2x / full 1x+2x+4x (matches DSv3) |
| 8x22B numbers | Use existing sim-approx values / update to HF-canonical (6144/16384/48/8-GQA) |

**Recommendation if the user defers**: 8x7B at 4k only, full 1x/2x/4x BW
sweep. That's 6 runs, finishes in <30 min on this box, and is enough for
a topology-comparison story. Add 8x22B and 16k variants only if the user
wants the comparison to scale across model size and seq length.

---

## 6. Run flow

This is the **DSv3 flow with `bp`, `bp+fr`, `nopb` removed** — only
`switch` and `expander` survive.

### Phase 1 + 2: Generate and preprocess (per chosen config)

```bash
cd extern/MLSynth && \
  mlsynth_venv/bin/python synthesise_workload.py \
    -c configs/mixtral_8x7b_moe_64gpu_4k.yaml
cd -
bash ./oric/mlsynth_preprocess/process_moe_mlsynth_traces.sh \
  extern/MLSynth/output/<trace-name>
```

Trace dir name auto-derived from the config's `model.name`:

```
mixtral-moe_16dp_4pp_1tp_8ep_256B_4096S_32000V_4096d_2b_100scale          # 8x7b 4k
mixtral-moe_16dp_4pp_1tp_8ep_256B_16384S_32000V_4096d_2b_100scale         # 8x7b 16k
mixtral-22b-moe_16dp_4pp_1tp_8ep_256B_4096S_32000V_5120d_2b_100scale      # 8x22b 4k
mixtral-22b-moe_16dp_4pp_1tp_8ep_256B_16384S_32000V_5120d_2b_100scale     # 8x22b 16k
```

(8x7B uses `name: "mixtral-moe"` and 8x22B uses `name: "mixtral-22b-moe"`.
If you want clearer 8x7B naming, change `model.name` in the YAML to
`"mixtral-8x7b-moe"` before generating; just remember to update all the
trace-path references in your scripts.)

Both topologies use the **same trace** (`stage9_single_switch/` for the
switch run, `stage4.1_numeric_pg/` for the expander run). No second
trace needed because there's no piggyback to require an asymmetric
trace. (See SKILL.md "Important — two different traces per workload"
for context — that note specifically calls out piggyback as the reason
for two traces; without piggyback, one trace is fine.)

### Phase 3a: Switch baseline (Mixtral)

Same recipe as Qwen2/DSv3 Phase 3a, paths swapped.

```bash
TRACE_BASE=extern/MLSynth/output/<trace-name>
TRACE_NAME=<trace-name>

docker rm -f astra-mixtral-switch 2>/dev/null || true
docker run --rm --name astra-mixtral-switch --shm-size=8g \
  -v /Users/oric/assignments/astra-sim-pytorch:/workspace -w /workspace astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=$TRACE_BASE/stage9_single_switch/$TRACE_NAME \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/1D_64npus.json \
    --network-configuration=$SWITCH_NET \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=$TRACE_BASE/stage9_single_switch/comm_groups.json \
    --no-bw-recording=true --enable-reconfiguration=false \
    --ep-main-topo-split=true --ep-packet-size=10000 --link-random-queue=true" \
  > $TRACE_BASE/log/run_switch_${BW_TAG}.log 2>&1
```

Where `$SWITCH_NET` and `$BW_TAG` come from the BW row below.

### Phase 3 (expander): Mixtral on direct-connect-8n

Same trace as switch (`stage4.1_numeric_pg/`), expander system + network
configs, **direct-connect-8n routes**, EP bandwidth = 100/7 ≈ 14.3 at 1x
(scaled for higher BWs).

```bash
TRACE_BASE=extern/MLSynth/output/<trace-name>
TRACE_NAME=<trace-name>
ROUTES_FILE=oric/expander_switch_graph/direct_connect_8n/routes_8n_direct.json

docker rm -f astra-mixtral-expander 2>/dev/null || true
docker run --rm --name astra-mixtral-expander --shm-size=8g \
  -v /Users/oric/assignments/astra-sim-pytorch:/workspace -w /workspace astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=$TRACE_BASE/stage4.1_numeric_pg/$TRACE_NAME \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json \
    --network-configuration=$EXP_NET \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=$TRACE_BASE/stage4.1_numeric_pg/comm_groups.json \
    --ep-bandwidth=$EP_BW --ep-routes-file=$ROUTES_FILE \
    --ep-packet-size=10000 --num-queues-per-dim=2 \
    --no-bw-recording=true --enable-reconfiguration=false" \
  > $TRACE_BASE/log/run_expander_${BW_TAG}.log 2>&1
```

### Bandwidth mapping

| `BW_TAG` | `SWITCH_NET` | `EXP_NET` | `EP_BW` |
|---|---|---|---|
| 1x | `examples/network/analytical/1D_64npus_shared_switch.yml` (100 GB/s)        | `examples/network/analytical/3D_dims_1_4_16_fc_100gbps.yml` (50 GB/s/dim) | **14.3** (= 100 / 7) |
| 2x | `examples/network/analytical/1D_64npus_shared_switch_200gbps.yml` (200)     | `examples/network/analytical/3D_dims_1_4_16_fc_200gbps.yml` (100 GB/s/dim) | **28.6** (= 200 / 7) |
| 4x | `examples/network/analytical/1D_64npus_shared_switch_400gbps.yml` (400)     | `examples/network/analytical/3D_dims_1_4_16_fc_400gbps.yml` (200 GB/s/dim) | **57.1** (= 400 / 7) |

The fc bandwidth is half the nominal link rate due to the ring-halving
rule (per-direction on shared fwd/bwd links — see SKILL.md Phase 3b note).
The EP bandwidth divides by 7 because on `direct_connect_8n` each rank
has 7 direct neighbors and the per-NIC nominal bandwidth is shared
across them. (Compare: Qwen2/DSv3 use `--ep-bandwidth=12.5` because the
16-node 8-degree expander gives each rank 8 outgoing direct edges =
100/8.)

### Collect wall times

```bash
python3 -c "
import re,sys
walls=[int(m.group(1)) for l in open(sys.argv[1]) for m in [re.search(r'Wall time: (\d+)',l)] if m]
print(f'{len(walls)} ranks  min={min(walls)/1e6:.1f}ms  max={max(walls)/1e6:.1f}ms  mean={sum(walls)/len(walls)/1e6:.1f}ms')
" <log-file>
```

---

## 7. Non-obvious flags / pitfalls

Most carry over from the SKILL.md "Pitfalls" section. Mixtral-specific:

- **`--ep-bandwidth=14.3`, not 12.5.** Easy mistake to copy `12.5` from
  the Qwen2/DSv3 commands. 12.5 is for the 8-degree expander
  (100/8); Mixtral on `direct_connect_8n` is degree-7 (100/7=14.3).
  At 2x: `28.6`; at 4x: `57.1`. The previous agent's
  `run_mixtral_seqlen_sims.sh` used these exact values.
- **One trace per workload, not two.** The DSv3 flow generated separate
  switch / piggyback / fwdreduce traces; Mixtral only needs one. Use
  `stage9_single_switch/` for the switch run and `stage4.1_numeric_pg/`
  of the same trace for the expander run.
- **No multi-hop pairs on `direct_connect_8n`.** The expander mode is
  still meaningful (the simulator routes EP traffic over a different
  physical layout than the switch — different bandwidth budget and
  congestion characteristics) but there's no piggyback opportunity. If
  you accidentally enable `ep_routing: "direct_piggyback"` on a Mixtral
  config, the trace will be byte-for-byte identical to the plain
  `direct` trace (zero pairs to decompose), and the wall time will be
  identical to a plain expander run within noise.
- **Bidirectional DP all-reduce** still requires `--num-queues-per-dim=2`
  on the expander run (the existing `3D_ring_dims_1_4_16.json` has
  `active-chunks-per-dimension: 2` and `collective-optimization: baseline`
  baked in). Without all three, DP collapses to clockwise-only and the
  expander-vs-switch gap inflates artificially.
- **Stdout dominates wall-clock.** Redirect to a file once correctness is
  validated, exactly as for DSv3. ~1 GB / ~11M lines per run.
- **8x22B sim-approx numbers ≠ HF.** If the user wants apples-to-apples
  Mixtral-8x22B comparisons, edit `configs/mixtral_22b_moe_64gpu_4k.yaml`
  to `hidden_size=6144, moe_intermediate_size=16384,
  num_attention_heads=48, num_kv_heads=8` (GQA) before generating. The
  existing config is fine for first-pass topology comparison but doesn't
  match published Mixtral-8x22B specs.
- **`run_mixtral_seqlen_sims.sh` torus block is unrelated.** That script's
  active block runs torus topology with `3D_ring_dims_4_4_4.json` /
  `3D_dims_4_4_4_torus_*.yml`, which is a completely different study
  (no MoE-EP awareness in the system config). Don't copy from that
  block; copy from the DSv3 SKILL recipes instead.

---

## 8. Definition of done

- [ ] Wall times collected for `{switch, expander}` × user's chosen
      `{models}` × `{seq lengths}` × `{BWs}`. Minimum recommended: 8x7B
      4k × 1x/2x/4x × 2 modes = 6 runs.
- [ ] `run-workload/SKILL.md` has a Mixtral section mirroring DSv3's
      Phase 1+2 / Phase 3a / Phase 3-expander commands and a
      switch-vs-expander wall-time table (no bp / bp+fr / nopb columns).
- [ ] Outer-repo commit pushed on the `mlsynth` branch. (Likely no
      MLSynth-submodule commit needed — the existing configs are fine.
      If `model.name` was renamed for cleaner trace dirs, push that on
      a new branch off `moe_fixes` and bump the submodule pointer.)

---

## 9. Sanity checks

Before sinking time into 6+ docker runs:

1. **Confirm the EP-bandwidth math.** Open
   `oric/expander_switch_graph/direct_connect_8n/routes_8n_direct.json`
   and verify it has 8 nodes, 7 direct neighbors per node. Then
   `--ep-bandwidth = nominal / 7` should be the formula.
2. **Confirm the parallelism wires.** With Mixtral's `dp_size=16,
   pp_size=4, tp_size=1, ep=8` and the system config's physical dims
   `[TP=1, PP=4, DP=16]`, each PP stage has 16 DP ranks forming 2 EP
   groups of 8. Quick check: after preprocess, look at
   `<trace_base>/stage4.1_numeric_pg/comm_groups.json` and confirm
   you see 2 EP groups per PP stage (= 8 EP groups total on a 4-stage
   pipeline).
3. **Smoke run on 8x7B 4k 1x first.** That's the smallest config —
   <2 min for switch, <5 min for expander on this box. If the wall-time
   number looks sensible (single-digit-thousands of ms), proceed to
   the rest of the sweep.

For reference (DSv3 64 GPU, max wall across 64 ranks; Mixtral should be
faster at 8x7B due to smaller hidden size and fewer experts/rank, slower
at 8x22B due to bigger per-expert FFN):

| BW | DSv3 switch | DSv3 expander (bp+fr) |
|---|---:|---:|
| 1x | 19842 ms | 21357 ms |
| 2x | 12322 ms | 13483 ms |
| 4x |  8727 ms |  9470 ms |

Good luck. Everything else is in `.cursor/skills/run-workload/SKILL.md`
under the DSv3 section — your Mixtral section will look the same minus
the piggyback complexity.
