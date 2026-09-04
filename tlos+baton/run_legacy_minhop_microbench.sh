#!/usr/bin/env bash
# Paired 16-GPU legacy Min-Hop baseline for the S=4k, 100-GB/s comparison.
# It intentionally uses independent shortest paths with no token-tree reuse:
# the no-optimisation / full-bandwidth-tax baseline used by the BATON paper.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$ROOT/tlos+baton"
PY="$ROOT/extern/MLSynth/mlsynth_venv/bin/python"
GEN="$ROOT/oric/microbench/generalized_expander/gen_microbench_generalized.py"
ROUTES="$ROOT/oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json"
SEEDS=(0xdeadbeef 0xcafebabe 0xfeedface 0x12345678 0xa5a5a5a5)
PACKET_KIB=1000

[[ $# -eq 1 ]] || { echo "usage: $0 <qwen2|qwen36|deepseek>" >&2; exit 2; }
MODEL="$1"
case "$MODEL" in
  qwen2)
    OUT="$WORK/microbench/legacy_minhop_traces"; PREFIX="qwen_legacy_s4096"
    TOKENS=2560; EXPERTS=64; HIDDEN=3584; INTERMEDIATE=2560
    DIST="$WORK/mlsynth/distribution_files/traffic_matrix_64experts_per_iteration.json" ;;
  qwen36)
    OUT="$WORK/qwen36/microbench/legacy_minhop_traces"; PREFIX="qwen36_legacy_b1024_s4096"
    TOKENS=2048; EXPERTS=256; HIDDEN=2048; INTERMEDIATE=512
    DIST="$WORK/mlsynth/distribution_files/traffic_matrix_256experts_per_iteration.json" ;;
  deepseek)
    OUT="$WORK/deepseek/microbench/legacy_minhop_traces"; PREFIX="deepseek_legacy_b256_s4096"
    TOKENS=640; EXPERTS=256; HIDDEN=7168; INTERMEDIATE=2048
    DIST="$WORK/mlsynth/distribution_files/traffic_matrix_256experts_per_iteration.json" ;;
  *) exit 2 ;;
esac

mkdir -p "$OUT"
for phase in dispatch combine; do
  for seed in "${SEEDS[@]}"; do
    name="${PREFIX}_seed${seed}_${phase}"
    trace="$OUT/$name/expander"
    log="$OUT/$name/log/run_legacy_minhop_100gbps_pkt${PACKET_KIB}kib.log"
    if [[ ! -f "$OUT/$name/meta.json" ]]; then
      PYTHONPYCACHEPREFIX=/private/tmp/tlos_baton_pycache "$PY" "$GEN" \
        --out-dir "$OUT" --name "$name" --emit-variants expander --phase "$phase" \
        --experts-compute none --ep-size 16 --num-experts "$EXPERTS" --top-k 8 \
        --tokens-per-rank "$TOKENS" --token-coalescing-factor 8 \
        --hidden-size "$HIDDEN" --intermediate-size "$INTERMEDIATE" --bytes-per-val 2 \
        --token-distribution file --distribution-file "$DIST" --routes-file "$ROUTES" \
        --exp-dispatch-mode regular_generalized --staged-path-policy interleaved_rr \
        --exp-combine-mode regular --seed "$seed"
    fi
    [[ -f "$log" ]] && continue
    mkdir -p "$(dirname "$log")"
    docker run --rm --name "tlos-legacy-${MODEL}-${phase}-${seed}" --shm-size=2g \
      -v "$ROOT:/workspace" -w /workspace astra-sim:latest \
      bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
        --workload-configuration=${trace#$ROOT/}/$name \
        --system-configuration=oric/microbench/configs/system/1D_16npus.json \
        --network-configuration=oric/microbench/configs/network/1D_16npus_fc.yml \
        --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
        --comm-group-configuration=${trace#$ROOT/}/comm_groups.json \
        --no-bw-recording=true --enable-reconfiguration=false --ep-packet-size=$PACKET_KIB \
        --suppress-schedule-log=true --suppress-reconfig-log=true \
        --suppress-issue-queue-log=true --suppress-ep-network-log=true" >"$log" 2>&1
  done
done
