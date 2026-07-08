#!/usr/bin/env bash
#
# Generate and preprocess DeepSeek-V3 traces for ASTRA-sim.
# Configs: switch baseline + dispatch-only piggyback + piggyback + FWD-combine reduce
# Sequence length: 4096 (the only DSv3 length we have configs for today).
#
# Requires: extern/MLSynth/mlsynth_venv (with chakra installed)
#
# DSv3 uses a 256-expert traffic matrix that's extrapolated from the
# 64-expert profile. This script auto-runs the extrapolation if the file is
# missing. The 256-expert file is committed on the deepseek_v3 submodule
# branch alongside the configs.
#
# Batch-size variants (set to "true" / "false" before running):
#   - GEN_B256: batch_size=256 (per-DP-rank batch 1 per microbatch); the
#     original DSv3 sweep size.
#   - GEN_B512: batch_size=512 (per-DP-rank batch 2 per microbatch); 2x
#     batch variant. num_microbatches stays at 16 in both, mirroring the
#     Qwen2 b=1024 sweep convention.
# Defaults can be overridden from the command line, e.g.:
#     GEN_B256=false bash april_scripts/gen_deepseek_traces.sh
: "${GEN_B256:=true}"
: "${GEN_B512:=true}"
#
set -euo pipefail

WORKSPACE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MLSYNTH="${WORKSPACE}/extern/MLSynth"
DIST_FILE="${MLSYNTH}/distribution_files/traffic_matrix_256experts_per_iteration.json"
DIST_SOURCE="${MLSYNTH}/distribution_files/traffic_matrix_64experts_per_iteration.json"

# --- Ensure the 256-expert traffic matrix exists (extrapolate from 64 if missing) ---
if [[ ! -f "${DIST_FILE}" ]]; then
    echo "256-expert distribution missing, extrapolating from 64-expert profile..."
    cd "${MLSYNTH}"
    mlsynth_venv/bin/python "${WORKSPACE}/oric/trace_generation/extrapolate_expert_distribution.py" \
        "${DIST_SOURCE}" \
        "${DIST_FILE}" \
        --target-experts 256
    cd "${WORKSPACE}"
    echo "  -> ${DIST_FILE}"
fi

CONFIGS=()
if $GEN_B256; then
    CONFIGS+=(
        "configs/deepseek_v3_moe_64gpu_ep16_p2p_file_dist_tp1_dp16.yaml"
        "configs/deepseek_v3_moe_64gpu_ep16_p2p_expander_piggyback.yaml"
        "configs/deepseek_v3_moe_64gpu_ep16_p2p_expander_piggyback_fwdreduce.yaml"
    )
fi
if $GEN_B512; then
    CONFIGS+=(
        "configs/deepseek_v3_moe_64gpu_ep16_p2p_file_dist_tp1_dp16_b512.yaml"
        "configs/deepseek_v3_moe_64gpu_ep16_p2p_expander_piggyback_b512.yaml"
        "configs/deepseek_v3_moe_64gpu_ep16_p2p_expander_piggyback_fwdreduce_b512.yaml"
    )
fi

if [[ ${#CONFIGS[@]} -eq 0 ]]; then
    echo "Nothing to do (both GEN_B256 and GEN_B512 are false)."
    exit 0
fi

echo "Configs to generate (${#CONFIGS[@]}):"
for c in "${CONFIGS[@]}"; do echo "  - $c"; done
echo ""

for cfg in "${CONFIGS[@]}"; do
    if [[ ! -f "${MLSYNTH}/${cfg}" ]]; then
        echo "WARNING: config not found, skipping: ${cfg}"
        continue
    fi

    echo ""
    echo "=============================================="
    echo "Generating: ${cfg}"
    echo "=============================================="

    # Phase 1: Generate trace
    cd "${MLSYNTH}"
    mlsynth_venv/bin/python synthesise_workload.py -c "${cfg}"
    cd "${WORKSPACE}"

    # Determine the output directory name from the latest generated trace
    TRACE_DIR=$(ls -td "${MLSYNTH}/output/"*/ 2>/dev/null | head -1)
    TRACE_NAME=$(basename "${TRACE_DIR}")

    if [[ ! -d "${TRACE_DIR}/et" ]]; then
        echo "ERROR: No et/ directory found in ${TRACE_DIR}"
        exit 1
    fi

    echo "  Trace: ${TRACE_NAME}"

    # Phase 2: Preprocess
    echo "  Preprocessing..."
    bash "${WORKSPACE}/oric/mlsynth_preprocess/process_moe_mlsynth_traces.sh" \
        "${TRACE_DIR}"

    echo "  Done: ${TRACE_NAME}"
done

echo ""
echo "=============================================="
echo "All DeepSeek-V3 traces generated and preprocessed."
echo "=============================================="
echo ""
echo "Output directories:"
for d in "${MLSYNTH}/output/deepseek-v3-"*/; do
    [[ -d "$d" ]] && echo "  $(basename "${d}")"
done
