#!/usr/bin/env bash
# Reproduce and validate the canonical TLOS2 MoE results.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
HERE="$ROOT/tlos+baton/tlos2"
PY="$ROOT/extern/MLSynth/mlsynth_venv/bin/python"
PLOT_PY="${TLOS2_PLOT_PYTHON:-python3}"
TLOS2_MPL_DIR="${TMPDIR:-/tmp}/tlos2-matplotlib"
TLOS2_CACHE_DIR="${TMPDIR:-/tmp}/tlos2-cache"

usage() {
  cat <<'EOF'
Usage:
  bash tlos+baton/tlos2/reproduce.sh check
  bash tlos+baton/tlos2/reproduce.sh validate
  bash tlos+baton/tlos2/reproduce.sh build
  bash tlos+baton/tlos2/reproduce.sh figures
  bash tlos+baton/tlos2/reproduce.sh e2e-five-seed [check|run|run-coder|summarize|all]
  bash tlos+baton/tlos2/reproduce.sh main [all|qwen2|qwen36|deepseek] [all|100|200|400]
  bash tlos+baton/tlos2/reproduce.sh experiment2-split [check|train|run|summarize|all]
  bash tlos+baton/tlos2/reproduce.sh experiment2-torus [check|run|summarize|all]
  bash tlos+baton/tlos2/reproduce.sh experiment3 [check|prepare|train|smoke|sanity|fault-sanity|healthy|run|summarize|all] [runner options]
  bash tlos+baton/tlos2/reproduce.sh dsv3-exact-800

`main` recreates five-seed Switch/BATON/Min-Hop microbenchmarks, their
wait-time E2E runs, and the packet-level 3D-torus baseline. Existing complete
logs are reused. Set TLOS2_FORCE=1 only in a clean output tree.

`e2e-five-seed` is the current Figure 9 workflow for Qwen2-57B-A14B,
Qwen3-Coder-480B-A35B, and DeepSeek-V3. The Coder run repeats and truncates
the recorded 64-expert Qwen2 demand profile to 160 experts. `run-coder`
reruns only Coder and then refreshes the five-seed summary.

`dsv3-exact-800` recreates the required B1024/S4080/C48 validation run and
requires a host with about 450 GiB usable memory.

`experiment2-split` recreates the 32-GPU top-k-8 Splittable BATON
microbenchmark at 800 Gb/s. `experiment2-torus` recreates its matched physical
2x4x4-torus baseline.

`experiment3` uses the normal balanced-idle 18-node expander. `healthy`
recreates and publishes the paired three-seed 16/18-node comparison. Run
`fault-sanity` for the bounded one-seed `{0}` and `{0,1}` active-fault probes.
An exhaustive run requires the runner's explicit `--approved-full-grid` flag.
EOF
}

need() {
  [[ -e "$ROOT/$1" ]] || { echo "missing input: $1" >&2; exit 1; }
}

check() {
  local path
  for path in \
    oric/microbench/generalized_expander/gen_microbench_generalized.py \
    oric/microbench/generalized_expander/test_forwarding_only_routing.py \
    oric/microbench/reproducibility2/weights/train.py \
    oric/expander_switch_graph/expander_32n_8d_seed315/routes_32n_8d_min_hops_seed315.json \
    oric/expander_switch_graph/expander_32n_8d_seed315/routes_16n_8d_min_hops_seed315_b.json \
    tlos+baton/mlsynth/distribution_files/traffic_matrix_64experts_per_iteration.json \
    tlos+baton/mlsynth/distribution_files/traffic_matrix_256experts_per_iteration.json \
    tlos+baton/weights/baton_v5_5_qwen_seed315_16d8_k8.json \
    tlos+baton/weights/baton_v5_5_qwen3_coder_480b_filex160_seed315_16d8_e160_k8.json \
    tlos+baton/weights/baton_v5_5_qwen36_seed315_16d8_k8.json \
    tlos+baton/weights/baton_v5_5_deepseek_seed315_16d8_k8.json \
    tlos+baton/run_qwen_baton.sh \
    tlos+baton/run_qwen2_s8k_fast.sh \
    tlos+baton/run_qwen3_coder_480b_fast.sh \
    tlos+baton/run_qwen_switch_microbench.sh \
    tlos+baton/run_qwen36_baton.sh \
    tlos+baton/run_deepseek_baton.sh \
    tlos+baton/run_legacy_minhop_microbench.sh \
    tlos+baton/run_threeway_wait_e2e.sh \
    tlos+baton/run_torus_e2e.sh \
    tlos+baton/run_deepseek_full_e2e.sh \
    tlos+baton/results/tlos_legacy_iteration_times.csv \
    tlos+baton/tools/build_figure1_revision.py \
    tlos+baton/tlos2/results.csv \
    tlos+baton/tlos2/e2e_five_seed_summary.csv \
    tlos+baton/tlos2/reproduce_e2e_five_seed.sh \
    tlos+baton/tlos2/summarize_e2e_five_seed.py \
    tlos+baton/tlos2/full_packet_validation.csv \
    tlos+baton/tlos2/llama4_results.csv \
    tlos+baton/tlos2/experiment2/results.csv \
    tlos+baton/tlos2/experiment2/run_splittable_baton.py \
    tlos+baton/tlos2/experiment2/run_torus.py \
    tlos+baton/tlos2/experiment3/prepare_topology.py \
    tlos+baton/tlos2/experiment3/analyze_healthy.py \
    tlos+baton/tlos2/experiment3/run_parallel_tail.py \
    tlos+baton/tlos2/experiment3/run_resilience.py \
    tlos+baton/tlos2/experiment3/healthy_results.csv \
    tlos+baton/tlos2/experiment3/fault_sanity_results.csv \
    tlos+baton/tlos2/experiment3/dependency_aggregation_validation.csv \
    tlos+baton/tlos2/experiment3/superseded_splittable_results.csv \
    tlos+baton/tlos2/experiment3/superseded_splittable_summary.csv \
    tlos+baton/tlos2/experiment3/topology/connected_18n_8d_augmented_base.json \
    tlos+baton/tlos2/experiment3/topology/routes_18n_8d_augmented_base_direct.json \
    tlos+baton/tlos2/experiment3/topology/augmented_base_selection.json \
    tlos+baton/tlos2/experiment3/topology/fault_routes/routes_18n_f0.json \
    tlos+baton/tlos2/experiment3/topology/fault_routes/routes_18n_f0-1.json \
    tlos+baton/tlos2/experiment3/weights/baton_16n_d8_active16_uniform_mc1_t1000.json \
    tlos+baton/tlos2/experiment3/weights/fault_sanity/baton_18n_f0_active16_uniform_mc4_t1000.json \
    tlos+baton/tlos2/experiment3/weights/fault_sanity/baton_18n_f0-1_active16_uniform_mc4_t1000.json \
    tlos+baton/tools/render_qwen3_coder_480b_config.py \
    tlos+baton/tools/materialize_expert_distribution.py \
    tlos+baton/tlos2/validate_results.py; do
    need "$path"
  done
  [[ -x "$PY" ]] || { echo "missing MLSynth Python environment: ${PY#$ROOT/}" >&2; exit 1; }
  command -v docker >/dev/null || { echo "docker is required" >&2; exit 1; }
  command -v rg >/dev/null || { echo "ripgrep (rg) is required" >&2; exit 1; }
  command -v "$PLOT_PY" >/dev/null || { echo "plotting Python not found: $PLOT_PY" >&2; exit 1; }
  mkdir -p "$TLOS2_MPL_DIR" "$TLOS2_CACHE_DIR"
  local runner
  for runner in "$ROOT"/tlos+baton/run_{qwen_baton,qwen_switch_microbench,qwen36_baton,deepseek_baton,legacy_minhop_microbench,threeway_wait_e2e,torus_e2e,deepseek_full_e2e}.sh "$HERE/reproduce.sh"; do
    bash -n "$runner"
  done
  bash -n "$ROOT/tlos+baton/run_qwen2_s8k_fast.sh"
  bash -n "$ROOT/tlos+baton/run_qwen3_coder_480b_fast.sh"
  bash -n "$HERE/reproduce_e2e_five_seed.sh"
  PYTHONPYCACHEPREFIX=/private/tmp/tlos2_pycache "$PY" -m py_compile \
    "$HERE/validate_results.py" \
    "$HERE/experiment2/run_splittable_baton.py" \
    "$HERE/experiment2/run_torus.py" \
    "$HERE/experiment3/prepare_topology.py" \
    "$HERE/experiment3/analyze_healthy.py" \
    "$HERE/experiment3/run_parallel_tail.py" \
    "$HERE/experiment3/run_resilience.py" \
    "$ROOT/oric/microbench/generalized_expander/test_forwarding_only_routing.py" \
    "$ROOT/tlos+baton/tools/make_wait_profile_from_logs.py" \
    "$ROOT/tlos+baton/tools/render_deepseek_full_e2e_config.py" \
    "$ROOT/tlos+baton/tools/render_qwen3_coder_480b_config.py" \
    "$ROOT/tlos+baton/tools/materialize_expert_distribution.py" \
    "$HERE/summarize_e2e_five_seed.py"
  "$PY" "$ROOT/oric/microbench/generalized_expander/test_forwarding_only_routing.py"
  XDG_CACHE_HOME="$TLOS2_CACHE_DIR" MPLCONFIGDIR="$TLOS2_MPL_DIR" \
    PYTHONPYCACHEPREFIX=/private/tmp/tlos2_pycache "$PLOT_PY" -c \
    'import matplotlib, numpy'
  echo "TLOS2 inputs and scripts ok"
}

build() {
  docker run --rm --shm-size=8g -v "$ROOT:/workspace" -w /workspace astra-sim:latest \
    bash -lc 'cd tlos+baton/build/astra_analytical && ./build.sh -t congestion_aware'
}

validate() {
  "$PY" "$HERE/validate_results.py"
  "$PY" "$HERE/summarize_e2e_five_seed.py" check
}

run_one() {
  local model="$1" bw="$2" variant
  case "$model" in
    qwen2)
      bash "$ROOT/tlos+baton/run_qwen_baton.sh" microbench 4096 "$bw"
      bash "$ROOT/tlos+baton/run_qwen_switch_microbench.sh" 4096 "$bw"
      ;;
    qwen36)
      bash "$ROOT/tlos+baton/run_qwen36_baton.sh" microbench "$bw"
      ;;
    deepseek)
      bash "$ROOT/tlos+baton/run_deepseek_baton.sh" microbench 1024 "$bw"
      ;;
    *) echo "unknown model: $model" >&2; exit 2 ;;
  esac
  bash "$ROOT/tlos+baton/run_legacy_minhop_microbench.sh" "$model" "$bw"
  for variant in switch legacy-minhop baton; do
    bash "$ROOT/tlos+baton/run_threeway_wait_e2e.sh" "$model" "$variant" "$bw"
  done
  bash "$ROOT/tlos+baton/run_torus_e2e.sh" "$model" "$bw"
}

run_main() {
  local requested_model="${1:-all}" requested_bw="${2:-all}" model bw
  local models=(qwen2 qwen36 deepseek)
  local bws=(100 200 400)
  [[ "$requested_model" == all ]] || models=("$requested_model")
  [[ "$requested_bw" == all ]] || bws=("$requested_bw")
  for model in "${models[@]}"; do
    case "$model" in qwen2|qwen36|deepseek) ;; *) usage >&2; exit 2 ;; esac
    for bw in "${bws[@]}"; do
      case "$bw" in 100|200|400) ;; *) usage >&2; exit 2 ;; esac
      echo "===== TLOS2 $model ${bw} GB/s ====="
      run_one "$model" "$bw"
    done
  done
  "$PY" "$HERE/validate_results.py"
}

action="${1:-check}"
shift || true
case "$action" in
  check) check ;;
  validate) validate ;;
  build) check; build ;;
  figures)
    check
    XDG_CACHE_HOME="$TLOS2_CACHE_DIR" MPLCONFIGDIR="$TLOS2_MPL_DIR" \
      PYTHONPYCACHEPREFIX=/private/tmp/tlos2_pycache "$PLOT_PY" \
      "$ROOT/tlos+baton/tools/build_figure1_revision.py"
    ;;
  main) check; run_main "$@" ;;
  e2e-five-seed)
    check
    bash "$HERE/reproduce_e2e_five_seed.sh" "${1:-check}"
    ;;
  experiment2-split)
    check
    "$PY" "$HERE/experiment2/run_splittable_baton.py" "${1:-all}"
    ;;
  experiment2-torus)
    check
    "$PY" "$HERE/experiment2/run_torus.py" "${1:-all}"
    ;;
  experiment3)
    check
    experiment3_action="${1:-check}"
    shift || true
    "$PY" "$HERE/experiment3/run_resilience.py" "$experiment3_action" "$@"
    ;;
  dsv3-exact-800)
    check
    TLOS_BATON_EXACT_SEQUENCE=4080 TLOS_BATON_EXACT_COALESCING=48 \
      bash "$ROOT/tlos+baton/run_deepseek_full_e2e.sh" baton-exact 8 1000 100 1024
    ;;
  *) usage >&2; exit 2 ;;
esac
