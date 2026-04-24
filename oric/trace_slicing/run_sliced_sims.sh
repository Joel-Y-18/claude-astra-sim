#!/bin/bash
# Slice 6 variants from the qwen2 traces and run the 18 isolated simulations
# (switch + piggyback + no-piggyback) for each.
#
# Output layout:
#   oric/trace_slicing/output/<variant>/<scenario>/<prefix>.*.et
#                                                  /comm_groups.json
#                                                  /log/run.log

set -euo pipefail

WS=/Users/oric/assignments/astra-sim-pytorch
cd "$WS"

SLICER="extern/MLSynth/mlsynth_venv/bin/python3 oric/trace_slicing/slice_trace.py"

SW_BASE="extern/MLSynth/output/qwen2-moe-ep16-p2p-file-dist-tp1-dp16-4xbatch_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale"
SW_PREFIX="qwen2-moe-ep16-p2p-file-dist-tp1-dp16-4xbatch_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale"

EXP_BASE="extern/MLSynth/output/qwen2-moe-ep16-p2p-expander-piggyback-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale"
EXP_PREFIX="qwen2-moe-ep16-p2p-expander-piggyback-tp1-dp16_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale"

ROUTES_MULTI="oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json"
ROUTES_DIRECT="oric/expander_switch_graph/expander_32n_8d/routes_16n_direct_connect.json"

VARIANTS=(
  fwd_dispatch_only
  fwd_combine_only
  fwd_full_layer
  bwd_grad_combine_only
  bwd_grad_dispatch_only
  bwd_full_layer
)

OUT_ROOT="oric/trace_slicing/output"
mkdir -p "$OUT_ROOT"

# ---------- PHASE 1: slice all 18 trace sets ----------
echo "=== Slicing traces ==="
for v in "${VARIANTS[@]}"; do
  echo "  -- variant: $v --"

  # switch: slice stage9_single_switch of SW_BASE
  out_sw="$OUT_ROOT/$v/switch"
  mkdir -p "$out_sw"
  $SLICER \
    --in-dir  "$SW_BASE/stage9_single_switch" \
    --in-prefix "$SW_PREFIX" \
    --out-dir "$out_sw" \
    --out-prefix "$SW_PREFIX" \
    --variant "$v" --num-ranks 64
  cp "$SW_BASE/stage9_single_switch/comm_groups.json" "$out_sw/"

  # nopig: slice stage4.1_numeric_pg of SW_BASE (same trace as switch, different stage)
  out_np="$OUT_ROOT/$v/nopig"
  mkdir -p "$out_np"
  $SLICER \
    --in-dir  "$SW_BASE/stage4.1_numeric_pg" \
    --in-prefix "$SW_PREFIX" \
    --out-dir "$out_np" \
    --out-prefix "$SW_PREFIX" \
    --variant "$v" --num-ranks 64
  cp "$SW_BASE/stage4.1_numeric_pg/comm_groups.json" "$out_np/"

  # piggy: slice stage4.1_numeric_pg of EXP_BASE
  out_pg="$OUT_ROOT/$v/piggy"
  mkdir -p "$out_pg"
  $SLICER \
    --in-dir  "$EXP_BASE/stage4.1_numeric_pg" \
    --in-prefix "$EXP_PREFIX" \
    --out-dir "$out_pg" \
    --out-prefix "$EXP_PREFIX" \
    --variant "$v" --num-ranks 64
  cp "$EXP_BASE/stage4.1_numeric_pg/comm_groups.json" "$out_pg/"
done

echo
echo "=== Running simulations (18 runs) ==="

for v in "${VARIANTS[@]}"; do
  for scenario in switch piggy nopig; do
    out_dir="$OUT_ROOT/$v/$scenario"
    mkdir -p "$out_dir/log"
    log="$out_dir/log/run.log"

    case "$scenario" in
      switch)
        PFX="$SW_PREFIX"
        SYS_CFG="examples/system/native_collectives/mlsynth_roofline/1D_64npus.json"
        NET_CFG="examples/network/analytical/1D_64npus_shared_switch.yml"
        EXTRA="--ep-main-topo-split=true --ep-packet-size=10000 --link-random-queue=true"
        ;;
      piggy)
        PFX="$EXP_PREFIX"
        SYS_CFG="examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json"
        NET_CFG="examples/network/analytical/3D_dims_1_4_16_fc.yml"
        # Asymmetric piggyback: dispatch uses 1-hop routes, combine uses 2-hop.
        # Min-hops file contains both, so we use it for piggy as well as nopig.
        EXTRA="--ep-bandwidth=12.5 --ep-routes-file=$ROUTES_MULTI --ep-packet-size=10000 --link-random-queue=true"
        ;;
      nopig)
        PFX="$SW_PREFIX"
        SYS_CFG="examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json"
        NET_CFG="examples/network/analytical/3D_dims_1_4_16_fc.yml"
        EXTRA="--ep-bandwidth=12.5 --ep-routes-file=$ROUTES_MULTI --ep-packet-size=10000 --link-random-queue=true"
        ;;
    esac

    container="astra-slice-${v}-${scenario}"
    docker rm -f "$container" >/dev/null 2>&1 || true

    echo ">> [$v / $scenario] -> $log"
    docker run --rm --name "$container" --shm-size=4g \
      -v "$WS:/workspace" -w /workspace astra-sim:latest \
      bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
        --workload-configuration=$out_dir/$PFX \
        --system-configuration=$SYS_CFG \
        --network-configuration=$NET_CFG \
        --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
        --comm-group-configuration=$out_dir/comm_groups.json \
        --no-bw-recording=true --enable-reconfiguration=false \
        $EXTRA" \
      > "$log" 2>&1 || echo "    (run returned non-zero; log at $log)"
  done
done

echo
echo "=== All runs complete ==="
