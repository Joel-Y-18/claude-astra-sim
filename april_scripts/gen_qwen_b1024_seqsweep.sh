#!/usr/bin/env bash
#
# Generate and preprocess QWEN traces for batch=1024 sequence-length sweep.
# Modes:    switch (file_dist), bp+fr (expander_piggyback_fwdreduce)
# Seq:      4k, 8k, 16k
# Batch:    1024 (vs the existing 256 baseline)   num_microbatches: 16
#
# 6 configs total -> 6 trace directories under extern/MLSynth/output/
#
# Note: bp (dispatch-only piggyback) configs exist alongside these but are
# intentionally NOT generated here; only switch and bp+fr are in scope.
#
set -euo pipefail

WORKSPACE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MLSYNTH="${WORKSPACE}/extern/MLSynth"

CONFIGS=(
    # switch baseline (plain `direct` ep_routing)
    "configs/qwen2_57b_moe_64gpu_ep16_p2p_file_dist_b1024_s4k.yaml"
    "configs/qwen2_57b_moe_64gpu_ep16_p2p_file_dist_b1024_s8k.yaml"
    "configs/qwen2_57b_moe_64gpu_ep16_p2p_file_dist_b1024_s16k.yaml"
    # bp+fr (dispatch piggyback + FWD-combine in-network reduction)
    "configs/qwen2_57b_moe_64gpu_ep16_p2p_expander_piggyback_fwdreduce_b1024_s4k.yaml"
    "configs/qwen2_57b_moe_64gpu_ep16_p2p_expander_piggyback_fwdreduce_b1024_s8k.yaml"
    "configs/qwen2_57b_moe_64gpu_ep16_p2p_expander_piggyback_fwdreduce_b1024_s16k.yaml"
)

for cfg in "${CONFIGS[@]}"; do
    if [[ ! -f "${MLSYNTH}/${cfg}" ]]; then
        echo "ERROR: config not found: ${cfg}"
        exit 1
    fi

    echo ""
    echo "=============================================="
    echo "Generating: ${cfg}"
    echo "=============================================="

    cd "${MLSYNTH}"
    mlsynth_venv/bin/python synthesise_workload.py -c "${cfg}"
    cd "${WORKSPACE}"

    # Most recent output dir is the one we just generated
    TRACE_DIR=$(ls -td "${MLSYNTH}/output/"*/ 2>/dev/null | head -1)
    TRACE_NAME=$(basename "${TRACE_DIR}")

    echo "  Trace: ${TRACE_NAME}"
    echo "  Preprocessing..."
    bash "${WORKSPACE}/oric/mlsynth_preprocess/process_moe_mlsynth_traces.sh" \
        "${TRACE_DIR}"
    echo "  Done: ${TRACE_NAME}"
done

echo ""
echo "=============================================="
echo "All Qwen b=1024 seq-sweep traces generated."
echo "=============================================="
