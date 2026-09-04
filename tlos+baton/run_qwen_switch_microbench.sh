#!/usr/bin/env bash
# Matched shared-switch baselines for the Qwen BATON microbenchmark grid.
# Inputs, seed, coalescing, phase, and traffic distribution match
# run_qwen_baton.sh exactly; only the physical topology/trace differs.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$ROOT/tlos+baton"
PY="$ROOT/extern/MLSynth/mlsynth_venv/bin/python"
GEN="$ROOT/oric/microbench/generalized_expander/gen_microbench_generalized.py"
ROUTES="$ROOT/oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json"
DIST="$WORK/mlsynth/distribution_files/traffic_matrix_64experts_per_iteration.json"
WEIGHTS="$WORK/weights/baton_v5_5_qwen_seed315_16d8_k8.json"
SEEDS=(0xdeadbeef 0xcafebabe 0xfeedface 0x12345678 0xa5a5a5a5)
TOKEN_COALESCING=8
# One Qwen bf16 hidden-state vector: 3584 elements x 2 bytes = 7 KiB.
# This matches the token-granular shared-switch baseline in the repository's
# microbench harness and permits proper two-leg switch pipelining.
SWITCH_PACKET_KIB=7

[[ $# -eq 2 ]] || { echo "usage: $0 <4096|8192|16384> <100|200|400>" >&2; exit 2; }
SEQ="$1"
BW="$2"
case "$SEQ" in 4096|8192|16384) ;; *) exit 2 ;; esac
case "$BW" in 100|200|400) ;; *) exit 2 ;; esac

tokens_per_rank=$((4 * SEQ * 5 / 4))
routing_samples_per_rank=$((tokens_per_rank / TOKEN_COALESCING))
traces="$WORK/microbench/switch_traces"
case "$BW" in
  100) network='oric/microbench/configs/network/1D_16npus_shared_switch.yml' ;;
  200) network='oric/microbench/configs/network/1D_16npus_shared_switch_200gbps.yml' ;;
  400) network='oric/microbench/configs/network/1D_16npus_shared_switch_400gbps.yml' ;;
esac

mkdir -p "$traces"
for phase in dispatch combine; do
  for seed in "${SEEDS[@]}"; do
    name="qwen_switch_s${SEQ}_seed${seed}_${phase}"
    if [[ ! -f "$traces/$name/meta.json" ]]; then
      PYTHONPYCACHEPREFIX=/private/tmp/tlos_baton_pycache "$PY" "$GEN" \
        --out-dir "$traces" --name "$name" --emit-variants switch \
        --phase "$phase" --experts-compute none --ep-size 16 --num-experts 64 \
        --top-k 8 --tokens-per-rank "$routing_samples_per_rank" \
        --token-coalescing-factor "$TOKEN_COALESCING" --hidden-size 3584 \
        --intermediate-size 2560 --bytes-per-val 2 --token-distribution file \
        --distribution-file "$DIST" --routes-file "$ROUTES" \
        --exp-dispatch-mode piggyback_generalized \
        --staged-path-policy source_local_weighted_edge_balance_lookahead \
        --link-costs-file "$WEIGHTS" --exp-combine-mode pbfr --seed "$seed"
    fi
    log="$traces/$name/log/run_switch_${BW}gbps_token${SWITCH_PACKET_KIB}kib.log"
    if [[ ! -f "$log" ]]; then
      mkdir -p "$(dirname "$log")"
      docker run --rm --name "tlos-switch-s${SEQ}-${phase}-${seed}-${BW}" --shm-size=2g \
        -v "$ROOT:/workspace" -w /workspace astra-sim:latest \
        bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
          --workload-configuration=tlos+baton/microbench/switch_traces/$name/switch/$name \
          --system-configuration=oric/microbench/configs/system/1D_16npus.json \
          --network-configuration=$network \
          --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
          --comm-group-configuration=tlos+baton/microbench/switch_traces/$name/switch/comm_groups.json \
          --no-bw-recording=true --enable-reconfiguration=false \
          --ep-packet-size=$SWITCH_PACKET_KIB --ep-main-topo-split=true --link-random-queue=true \
          --suppress-schedule-log=true --suppress-reconfig-log=true --suppress-issue-queue-log=true --suppress-ep-network-log=true" \
        >"$log" 2>&1
    fi
  done
done
