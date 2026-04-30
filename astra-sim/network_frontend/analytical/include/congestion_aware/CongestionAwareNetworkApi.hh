/******************************************************************************
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*******************************************************************************/

#pragma once

#include "common/CommonNetworkApi.hh"
#include <astra-network-analytical/congestion_aware/Topology.h>
#include <astra-network-analytical/congestion_aware/EpExpanderTopology.h>
#include <map>
#include <utility>
#include <atomic>

using namespace AstraSim;
using namespace AstraSimAnalytical;
using namespace NetworkAnalytical;
using namespace NetworkAnalyticalCongestionAware;

namespace AstraSimAnalyticalCongestionAware {

/**
 * Context for tracking multiple chunks from a single split message.
 * Used for packet spraying to know when all chunks have arrived.
 */
struct MultiChunkContext {
    int total_chunks;                      // Number of chunks the message was split into
    std::atomic<int> received_chunks{0};   // Counter for received chunks
    void (*original_callback)(void*);      // Original completion callback
    void* original_arg;                    // Original callback argument
};

class CongestionAwareNetworkApi final : public CommonNetworkApi {
  public:
    /**
     * Set the topology to be used.
     *
     * @param topology_ptr pointer to the topology
     */
    static void set_topology(std::shared_ptr<Topology> topology_ptr) noexcept;

    /**
     * Set the EP P2P bandwidth.
     *
     * @param bandwidth_gbps EP bandwidth in GB/s (0 = use topology routing)
     */
    static void set_ep_bandwidth(double bandwidth_gbps) noexcept;

    /**
     * Set the EP expander topologies for multi-hop EP routing.
     * Each PP stage gets its own isolated expander topology to prevent cross-stage contention.
     *
     * @param ep_topologies vector of expander topologies, one per PP stage
     * @param gpu_to_pp map from GPU ID to PP stage
     */
    static void set_ep_expander_topologies(
        std::vector<std::shared_ptr<EpExpanderTopology>> ep_topologies,
        const std::map<int, int>& gpu_to_pp) noexcept;

    /**
     * Set the GPU to local EP rank mapping.
     * Maps global GPU IDs to local EP ranks (0 to ep_size-1).
     *
     * @param mapping map from global GPU ID to local EP rank
     */
    static void set_gpu_to_local_map(const std::map<int, int>& mapping) noexcept;

    /**
     * Set the reverse mapping from (pp_stage, local_id) to physical GPU ID.
     * Used to convert virtual expander routes to physical GPU routes.
     *
     * @param mapping map from (pp_stage, local_id) pair to physical GPU ID
     */
    static void set_local_to_gpu_map(const std::map<std::pair<int, int>, int>& mapping) noexcept;

    /**
     * Set the packet size for EP traffic pipelining.
     *
     * @param packet_size_kb packet size in kilobytes
     */
    static void set_ep_packet_size(int packet_size_kb) noexcept;

    /**
     * Enable/disable packet splitting for EP traffic through main topology.
     * When enabled, EP traffic going through the main topology (e.g., Switch)
     * will be split into smaller packets for pipelining.
     *
     * @param enabled true to enable packet splitting
     */
    static void set_ep_main_topo_split(bool enabled) noexcept;

    /// EP spraying/split debug stdout (default true). Use --suppress-ep-network-log to disable.
    static bool log_ep_network_hot_path;

    /**
     * Constructor.
     *
     * @param rank id of the API
     */
    explicit CongestionAwareNetworkApi(int rank) noexcept;

    /**
     * Implement sim_send of AstraNetworkAPI.
     */
    int sim_send(void* buffer,
                 uint64_t count,
                 int type,
                 int dst,
                 int tag,
                 sim_request* request,
                 void (*msg_handler)(void* fun_arg),
                 void* fun_arg) override;

    /**
     * Callback for handling arrival of individual chunks in packet spraying.
     * Increments the received counter and invokes original callback when all arrive.
     */
    static void process_multi_chunk_arrival(void* arg);

  private:
    /// topology
    static std::shared_ptr<Topology> topology;

    /// EP P2P bandwidth in bytes per nanosecond (0 = use topology routing)
    static double ep_bandwidth_bytes_per_ns;

    /// EP expander topologies for multi-hop routing - one per PP stage for isolation
    static std::vector<std::shared_ptr<EpExpanderTopology>> ep_expander_topologies;

    /// Map from global GPU ID to local EP rank (0 to ep_size-1)
    static std::map<int, int> gpu_to_local_map;

    /// Map from GPU ID to PP stage (to select which expander topology to use)
    static std::map<int, int> gpu_to_pp_stage_map;

    /// Reverse map from (pp_stage, local_id) to physical GPU ID
    static std::map<std::pair<int, int>, int> local_to_gpu_map;

    /// Packet size for EP traffic pipelining (in bytes)
    static uint64_t ep_packet_size;

    /// Whether to split packets for EP traffic through main topology
    static bool ep_main_topo_split_enabled;
};

}  // namespace AstraSimAnalyticalCongestionAware
