#!/usr/bin/env bash
#
# Mixtral 64-GPU sweep: switch baseline vs direct-connect-8n expander.
# No piggyback — Mixtral has only 8 routed experts and the only 8-node
# routes file is fully meshed (zero multi-hop pairs to decompose).
#
# Usage: ./run_mixtral_topo_bw_sweep.sh <CONFIG_TAG> <BW_TAG>
#   CONFIG_TAG: 8x7b_4k | 8x7b_8k | 8x7b_16k | 8x22b_4k | 8x22b_16k
#   BW_TAG:     1x | 2x | 4x
#
# Runs both topologies (switch, expander) for the chosen config @ chosen BW.
# Logs land in <TRACE_BASE>/log/run_{switch,expander}_${BW_TAG}.log

set -euo pipefail

CONFIG_TAG="${1:-}"
BW_TAG="${2:-}"

if [[ -z "${CONFIG_TAG}" || -z "${BW_TAG}" ]]; then
  echo "Usage: $0 <CONFIG_TAG> <BW_TAG>" >&2
  echo "  CONFIG_TAG: 8x7b_4k | 8x7b_8k | 8x7b_16k | 8x22b_4k | 8x22b_16k" >&2
  echo "  BW_TAG:     1x | 2x | 4x" >&2
  exit 1
fi

case "${CONFIG_TAG}" in
  8x7b_4k)   TRACE_NAME="mixtral-8x7b-moe_16dp_4pp_1tp_8ep_256B_4096S_32000V_4096d_2b_100scale";;
  8x7b_8k)   TRACE_NAME="mixtral-8x7b-moe_16dp_4pp_1tp_8ep_256B_8192S_32000V_4096d_2b_100scale";;
  8x7b_16k)  TRACE_NAME="mixtral-8x7b-moe_16dp_4pp_1tp_8ep_256B_16384S_32000V_4096d_2b_100scale";;
  8x22b_4k)  TRACE_NAME="mixtral-22b-moe_16dp_4pp_1tp_8ep_256B_4096S_32000V_5120d_2b_100scale";;
  8x22b_16k) TRACE_NAME="mixtral-22b-moe_16dp_4pp_1tp_8ep_256B_16384S_32000V_5120d_2b_100scale";;
  *) echo "Unknown CONFIG_TAG: ${CONFIG_TAG}" >&2; exit 1;;
esac

case "${BW_TAG}" in
  1x) SWITCH_NET="examples/network/analytical/1D_64npus_shared_switch.yml"
      EXP_NET="examples/network/analytical/3D_dims_1_4_16_fc_100gbps.yml"
      EP_BW="14.3";;
  2x) SWITCH_NET="examples/network/analytical/1D_64npus_shared_switch_200gbps.yml"
      EXP_NET="examples/network/analytical/3D_dims_1_4_16_fc_200gbps.yml"
      EP_BW="28.6";;
  4x) SWITCH_NET="examples/network/analytical/1D_64npus_shared_switch_400gbps.yml"
      EXP_NET="examples/network/analytical/3D_dims_1_4_16_fc_400gbps.yml"
      EP_BW="57.1";;
  *) echo "Unknown BW_TAG: ${BW_TAG}" >&2; exit 1;;
esac

WORKSPACE="/Users/oric/assignments/astra-sim-pytorch"
TRACE_BASE="extern/MLSynth/output/${TRACE_NAME}"
ROUTES_FILE="oric/expander_switch_graph/direct_connect_8n/routes_8n_direct.json"

mkdir -p "${WORKSPACE}/${TRACE_BASE}/log"

run_one() {
  local mode="$1"          # switch | expander
  local container="astra-mixtral-${CONFIG_TAG}-${mode}-${BW_TAG}"
  local logfile="${WORKSPACE}/${TRACE_BASE}/log/run_${mode}_${BW_TAG}.log"

  docker rm -f "${container}" 2>/dev/null || true

  if [[ "${mode}" == "switch" ]]; then
    local cmd="./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
      --workload-configuration=${TRACE_BASE}/stage9_single_switch/${TRACE_NAME} \
      --system-configuration=examples/system/native_collectives/mlsynth_roofline/1D_64npus.json \
      --network-configuration=${SWITCH_NET} \
      --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
      --comm-group-configuration=${TRACE_BASE}/stage9_single_switch/comm_groups.json \
      --no-bw-recording=true --enable-reconfiguration=false \
      --ep-main-topo-split=true --ep-packet-size=10000 --link-random-queue=true"
  else
    local cmd="./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
      --workload-configuration=${TRACE_BASE}/stage4.1_numeric_pg/${TRACE_NAME} \
      --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_1_4_16.json \
      --network-configuration=${EXP_NET} \
      --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
      --comm-group-configuration=${TRACE_BASE}/stage4.1_numeric_pg/comm_groups.json \
      --ep-bandwidth=${EP_BW} --ep-routes-file=${ROUTES_FILE} \
      --ep-packet-size=10000 --num-queues-per-dim=2 \
      --no-bw-recording=true --enable-reconfiguration=false"
  fi

  echo "=== ${CONFIG_TAG} / ${mode} / ${BW_TAG} ==="
  echo "log: ${logfile}"
  /usr/bin/time -p docker run --rm --name "${container}" --shm-size=8g \
    -v "${WORKSPACE}:/workspace" -w /workspace astra-sim:latest \
    bash -c "${cmd}" \
    > "${logfile}" 2>&1
  echo "  done."
}

run_one switch
run_one expander

echo
echo "Wall times for ${CONFIG_TAG} @ ${BW_TAG}:"
for mode in switch expander; do
  logfile="${WORKSPACE}/${TRACE_BASE}/log/run_${mode}_${BW_TAG}.log"
  if [[ -f "${logfile}" ]]; then
    python3 - "${logfile}" <<'PY'
import re, sys
walls = [int(m.group(1)) for line in open(sys.argv[1]) for m in [re.search(r'Wall time: (\d+)', line)] if m]
if walls:
    print(f"  {sys.argv[1].split('/')[-1]:40s}  ranks={len(walls)}  min={min(walls)/1e6:.1f}ms  max={max(walls)/1e6:.1f}ms  mean={sum(walls)/len(walls)/1e6:.1f}ms")
else:
    print(f"  {sys.argv[1].split('/')[-1]:40s}  NO WALL TIMES FOUND")
PY
  fi
done
