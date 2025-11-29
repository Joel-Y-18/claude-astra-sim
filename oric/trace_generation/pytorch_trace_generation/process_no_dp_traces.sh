#!/bin/bash
set -e

if [ $# -eq 0 ]; then
    echo "Usage: $0 <traces_directory>"
    echo ""
    echo "Example:"
    echo "  $0 /path/to/dgx_4gpu_tp2_pp2_v3"
    echo ""
    echo "This script is for traces where DP collectives have 'undefined' pg_desc."
    echo "It adds a step to fix missing involved_dim attributes before stage 6."
    echo ""
    echo "This will create stage directories under the parent of the traces directory:"
    echo "  - stage1_linked"
    echo "  - stage2_split"
    echo "  - stage3_comm_attrs"
    echo "  - stage4_parallelism"
    echo "  - stage5_et"
    echo "  - stage5.5_fixed_involved_dim (NEW)"
    echo "  - stage6_final_ns3"
    echo "  - stage6_final_analytical"
    echo "  - stage7_fixed_deps (fix COMM node dependencies)"
    echo "  - stage8a_reconfig_after_last (latency hiding)"
    echo "  - stage8b_reconfig_before_next (no hiding)"
    exit 1
fi

TRACES_DIR="$1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -d "${TRACES_DIR}" ]; then
    echo "Error: Directory not found: ${TRACES_DIR}"
    exit 1
fi

# Get absolute path
TRACES_DIR="$(cd "${TRACES_DIR}" && pwd)"
TRACES_NAME="$(basename "${TRACES_DIR}")"

echo "================================================================================"
echo "Processing PyTorch traces with undefined DP fix"
echo "================================================================================"
echo "Input traces: ${TRACES_DIR}"
echo "Traces name:  ${TRACES_NAME}"
echo ""

# Create stage directories INSIDE the traces directory
STAGE1="${TRACES_DIR}/stage1_linked"
STAGE2="${TRACES_DIR}/stage2_split"
STAGE3="${TRACES_DIR}/stage3_comm_attrs"
STAGE4="${TRACES_DIR}/stage4_parallelism"
STAGE5="${TRACES_DIR}/stage5_et"
STAGE5_5="${TRACES_DIR}/stage5.5_fixed_involved_dim"
STAGE6_NS3="${TRACES_DIR}/stage6_final_ns3"
STAGE6_ANALYTICAL="${TRACES_DIR}/stage6_final_analytical"
STAGE7="${TRACES_DIR}/stage7_fixed_deps"
STAGE8A="${TRACES_DIR}/stage8a_reconfig_after_last"
STAGE8B="${TRACES_DIR}/stage8b_reconfig_before_next"

mkdir -p "${STAGE1}" "${STAGE2}" "${STAGE3}" "${STAGE4}" "${STAGE5}" "${STAGE5_5}" "${STAGE6_NS3}" "${STAGE6_ANALYTICAL}" "${STAGE7}" "${STAGE8A}" "${STAGE8B}"

# Activate venv
if [ -f "${SCRIPT_DIR}/../../../.venv_megatron/bin/activate" ]; then
    source "${SCRIPT_DIR}/../../../.venv_megatron/bin/activate"
    echo "✓ Activated .venv_megatron"
elif [ -f "${SCRIPT_DIR}/../../../.venv/bin/activate" ]; then
    source "${SCRIPT_DIR}/../../../.venv/bin/activate"
    echo "✓ Activated .venv"
else
    echo "Warning: No venv found, using system Python"
fi

echo ""
echo "================================================================================"
echo "STAGE 1: Linking host and device traces"
echo "================================================================================"
cd "${SCRIPT_DIR}"

# Copy metadata and comm_groups
if [ -f "${TRACES_DIR}/comm_groups.json" ]; then
    cp "${TRACES_DIR}/comm_groups.json" "${STAGE1}/"
fi
cp "${TRACES_DIR}"/metadata_rank*.json "${STAGE1}/" 2>/dev/null || true

# Link traces - detect all available ranks
RANK_FILES=($(ls "${TRACES_DIR}"/pytorch_et_rank*.json 2>/dev/null | sort -V))
if [ ${#RANK_FILES[@]} -eq 0 ]; then
    echo "Error: No pytorch_et_rank*.json files found in ${TRACES_DIR}"
    exit 1
fi

NUM_RANKS=${#RANK_FILES[@]}
echo "Found ${NUM_RANKS} ranks to process"
echo ""

for et_file in "${RANK_FILES[@]}"; do
    rank=$(basename "${et_file}" | sed 's/pytorch_et_rank\([0-9]*\)\.json/\1/')
    echo "  Linking rank ${rank}..."
    chakra_trace_link \
        --rank ${rank} \
        --chakra-host-trace "${TRACES_DIR}/pytorch_et_rank${rank}.json" \
        --chakra-device-trace "${TRACES_DIR}/pytorch_trace_rank${rank}.json" \
        --output-file "${STAGE1}/linked_rank${rank}.json"
done
echo "✓ Stage 1 complete: ${STAGE1}"

echo ""
echo "================================================================================"
echo "STAGE 2: Splitting coalesced SendRecv kernels"
echo "================================================================================"
# Copy stage1 to stage2 (only files, not subdirectories)
cp "${STAGE1}"/*.json "${STAGE2}/" 2>/dev/null || true

# Split SendRecv kernels (modifies linked_rank*.json in place)
python3 split_and_fix_sendrecv_linked.py "${STAGE2}"/linked_rank*.json
echo "✓ Stage 2 complete: ${STAGE2}"

echo ""
echo "================================================================================"
echo "STAGE 3: Converting linked JSON to ET protobuf"
echo "================================================================================"
# Copy all JSON files from stage2 to stage3
cp "${STAGE2}"/*.json "${STAGE3}/" 2>/dev/null || true

# Convert to ET - process all linked ranks
for linked_file in "${STAGE3}"/linked_rank*.json; do
    if [ ! -f "$linked_file" ]; then
        continue
    fi
    rank=$(basename "${linked_file}" | sed 's/linked_rank\([0-9]*\)\.json/\1/')
    echo "  Converting rank ${rank}..."
    chakra_converter PyTorch \
        --input "${STAGE3}/linked_rank${rank}.json" \
        --output "${STAGE3}/${TRACES_NAME}.${rank}.et"
done
echo "✓ Stage 3 complete: ${STAGE3}"

echo ""
echo "================================================================================"
echo "STAGE 3.5: Fixing SendRecv node types"
echo "================================================================================"
python3 fix_sendrecv_types.py "${STAGE3}"
echo "✓ Stage 3.5 complete: Node types corrected"

echo ""
echo "================================================================================"
echo "STAGE 4: Adding parallelism metadata (involved_dim)"
echo "================================================================================"
# Copy ET and JSON files from stage3 to stage4
cp "${STAGE3}"/*.et "${STAGE4}/" 2>/dev/null || true
cp "${STAGE3}"/*.json "${STAGE4}/" 2>/dev/null || true
python3 add_parallelism_metadata.py "${STAGE4}"
echo "✓ Stage 4 complete: ${STAGE4}"

echo ""
echo "================================================================================"
echo "STAGE 5: Adding comm_src/comm_dst/comm_tag for SendRecv"
echo "================================================================================"
# Copy ET and JSON files from stage4 to stage5
cp "${STAGE4}"/*.et "${STAGE5}/" 2>/dev/null || true
cp "${STAGE4}"/*.json "${STAGE5}/" 2>/dev/null || true
python3 add_comm_src_dst_for_sendrecv.py "${STAGE5}"
echo "✓ Stage 5 complete: ${STAGE5}"

echo ""
echo "================================================================================"
echo "STAGE 5.5: Fixing missing involved_dim for undefined DP collectives"
echo "================================================================================"
# Copy ET files from stage5 to stage5.5
cp "${STAGE5}"/*.et "${STAGE5_5}/" 2>/dev/null || true
cp "${STAGE5}"/*.json "${STAGE5_5}/" 2>/dev/null || true
echo "Fixing undefined pg_desc (treating as DATA_PARALLEL_GROUP)..."
python3 add_missing_involved_dim.py "${STAGE5_5}"
echo "✓ Stage 5.5 complete: ${STAGE5_5}"

echo ""
echo "================================================================================"
echo "STAGE 6a: Adding root metadata node (NS-3 backend)"
echo "================================================================================"
# Copy .et files from stage5.5 (fixed) to stage6_ns3
cp "${STAGE5_5}"/*.et "${STAGE6_NS3}/" 2>/dev/null || true
# Also copy comm_groups.json
if [ -f "${STAGE5_5}/comm_groups.json" ]; then
    cp "${STAGE5_5}/comm_groups.json" "${STAGE6_NS3}/"
fi
python3 fix_chakra_traces.py "${STAGE6_NS3}"
echo "✓ Stage 6a complete: ${STAGE6_NS3}"

echo ""
echo "================================================================================"
echo "STAGE 6b: Adding root + converting METADATA_NODEs (Analytical backend)"
echo "================================================================================"
# Extract process groups from stage5.5 first (before copying)
echo "Extracting process groups from stage5.5..."
python3 << PYEOF
import sys, os, json
sys.path.insert(0, '/home/ori.cohen/astra-sim-pytorch/extern/graph_frontend/chakra/schema/protobuf')
sys.path.insert(0, '/home/ori.cohen/astra-sim-pytorch/extern/graph_frontend/chakra/src/third_party/utils')
from et_def_pb2 import GlobalMetadata, Node, NodeType
from protolib import decodeMessage as decode_msg

all_pg = {}
for f in os.listdir('${STAGE5_5}'):
    if not f.endswith('.et'): continue
    with open(os.path.join('${STAGE5_5}', f), 'rb') as fp:
        decode_msg(fp, GlobalMetadata())
        while True:
            node = Node()
            if not decode_msg(fp, node): break
            if node.type == NodeType.METADATA_NODE and node.HasField('inputs') and node.inputs.values:
                pg_str = node.inputs.values
                # Strip Python list wrapper if present
                if pg_str.startswith("['") and pg_str.endswith("']"):
                    pg_str = pg_str[2:-2]
                if pg_str.startswith('['):
                    try:
                        for pg in json.loads(pg_str):
                            if 'pg_name' in pg and 'ranks' in pg:
                                all_pg[int(pg['pg_name'])] = pg['ranks']
                    except: pass

if all_pg:
    max_id = max(all_pg.keys())
    new_cg = {}
    for pg_name, ranks in all_pg.items():
        new_id = max_id + 1 if pg_name == 0 else pg_name
        new_cg[str(new_id)] = ranks if ranks else list(range(4))
    with open('${STAGE6_ANALYTICAL}/comm_groups.json', 'w') as f:
        json.dump(new_cg, f, indent=2)
    print(f"  Created comm_groups.json with {len(new_cg)} groups (moved pg 0 -> {max_id+1})")
else:
    print("  Warning: No process groups found")
PYEOF

# Copy .et files from stage5.5 to stage6_analytical
cp "${STAGE5_5}"/*.et "${STAGE6_ANALYTICAL}/" 2>/dev/null || true
# Convert METADATA_NODEs to COMP_NODEs
python3 fix_chakra_traces_analytical.py "${STAGE6_ANALYTICAL}"
echo "✓ Stage 6b complete: ${STAGE6_ANALYTICAL}"

echo ""
echo "================================================================================"
echo "STAGE 7: Fixing COMM node dependencies (fire-and-forget fix)"
echo "================================================================================"
python3 stage7_fix_comm_deps.py "${STAGE6_ANALYTICAL}" "${STAGE7}"
echo "✓ Stage 7 complete: ${STAGE7}"

echo ""
echo "================================================================================"
echo "STAGE 8a: Marking reconfiguration points AFTER last comm (latency hiding)"
echo "================================================================================"
python3 stage8a_mark_reconfig_after_last.py "${STAGE7}" "${STAGE8A}"
echo "✓ Stage 8a complete: ${STAGE8A}"

echo ""
echo "================================================================================"
echo "STAGE 8b: Marking reconfiguration points BEFORE next comm (no hiding)"
echo "================================================================================"
python3 stage8b_mark_reconfig_before_next.py "${STAGE7}" "${STAGE8B}"
echo "✓ Stage 8b complete: ${STAGE8B}"

echo ""
echo "================================================================================"
echo "✓ All stages complete!"
echo "================================================================================"
echo ""
echo "Stage outputs:"
echo "  Stage 1 (linked JSON):         ${STAGE1}"
echo "  Stage 2 (split SendRecv):      ${STAGE2}"
echo "  Stage 3 (comm attrs):          ${STAGE3}"
echo "  Stage 4 (parallelism):         ${STAGE4}"
echo "  Stage 5 (Chakra ET):           ${STAGE5}"
echo "  Stage 5.5 (Fixed DP):          ${STAGE5_5}"
echo "  Stage 6a (NS-3 final):         ${STAGE6_NS3}"
echo "  Stage 6b (Analytical final):   ${STAGE6_ANALYTICAL}"
echo "  Stage 7 (Fixed COMM deps):     ${STAGE7}"
echo "  Stage 8a (Reconfig after):     ${STAGE8A}"
echo "  Stage 8b (Reconfig before):    ${STAGE8B}"
echo ""
echo "Final traces for NS-3 backend:"
ls -lh "${STAGE6_NS3}"/*.et
echo ""
echo "Final traces for Analytical backend:"
ls -lh "${STAGE6_ANALYTICAL}"/*.et
echo ""
echo "Stage 7 traces (fixed COMM dependencies):"
ls -lh "${STAGE7}"/*.et
echo ""
echo "Stage 8a traces (reconfig after last comm - latency hiding):"
ls -lh "${STAGE8A}"/*.et
echo ""
echo "Stage 8b traces (reconfig before next comm - no hiding):"
ls -lh "${STAGE8B}"/*.et
echo ""
echo "Comm groups (NS-3):"
if [ -f "${STAGE6_NS3}/comm_groups.json" ]; then
    cat "${STAGE6_NS3}/comm_groups.json"
else
    echo "  (no comm_groups.json found)"
fi
echo ""
echo "Comm groups (Analytical):"
if [ -f "${STAGE6_ANALYTICAL}/comm_groups.json" ]; then
    cat "${STAGE6_ANALYTICAL}/comm_groups.json"
else
    echo "  (no comm_groups.json found)"
fi
