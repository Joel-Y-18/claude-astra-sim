#!/bin/bash
set -e
set -x

SCRIPT_DIR=$(dirname "$(realpath $0)")
ASTRA_SIM_DIR="${SCRIPT_DIR:?}"/..
EXAMPLES_DIR="${ASTRA_SIM_DIR:?}"/examples
NS3_DIR="${ASTRA_SIM_DIR:?}"/extern/network_backend/ns-3

DP=${DP:-2}
PP=${PP:-2}
TP=${TP:-2}

OUT_PREFIX="${EXAMPLES_DIR:?}"/workload/synthetic/3d_${DP}x${PP}x${TP}/batch1
WORKLOAD="${OUT_PREFIX}"
SYSTEM="${EXAMPLES_DIR:?}"/system/native_collectives/3D_ring_dp_pp_tp.json
NETWORK="${NS3_DIR:?}"/scratch/config/config_clos.txt
LOGICAL_TOPOLOGY="${EXAMPLES_DIR:?}"/network/ns3/sample_16nodes_3D.json

MEMORY="${EXAMPLES_DIR:?}"/remote_memory/analytical/no_memory_expansion.json
COMM_GROUP_CONFIGURATION="empty"

# Auto-generate ET traces if missing
if [ ! -f "${OUT_PREFIX}.0.et" ]; then
    python3 "${SCRIPT_DIR}/generate_3d_synthetic.py" \
      --dp "${DP}" --pp "${PP}" --tp "${TP}" \
      --out "${OUT_PREFIX}"
fi

# Flow file is opened for reading; ensure it exists (empty is fine)
if [ ! -e "${NS3_DIR}/scratch/output/flow.txt" ]; then
    : > "${NS3_DIR}/scratch/output/flow.txt"
fi

cd "${NS3_DIR}/build/scratch"

echo "Running simulation with WORKLOAD: ${WORKLOAD} (DP=${DP}, PP=${PP}, TP=${TP})"

./ns3.42-AstraSimNetwork-default \
    --workload-configuration=${WORKLOAD} \
    --system-configuration=${SYSTEM} \
    --network-configuration=${NETWORK} \
    --remote-memory-configuration=${MEMORY} \
    --logical-topology-configuration=${LOGICAL_TOPOLOGY} \
    --comm-group-configuration=${COMM_GROUP_CONFIGURATION}

cd "${SCRIPT_DIR:?}"
