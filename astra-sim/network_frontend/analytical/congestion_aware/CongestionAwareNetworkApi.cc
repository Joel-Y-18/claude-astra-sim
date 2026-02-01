/******************************************************************************
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*******************************************************************************/

#include "congestion_aware/CongestionAwareNetworkApi.hh"
#include <astra-network-analytical/congestion_aware/Chunk.h>
#include <cassert>
#include <iostream>

using namespace AstraSim;
using namespace AstraSimAnalyticalCongestionAware;
using namespace NetworkAnalytical;
using namespace NetworkAnalyticalCongestionAware;

std::shared_ptr<Topology> CongestionAwareNetworkApi::topology;
double CongestionAwareNetworkApi::ep_bandwidth_bytes_per_ns = 0.0;

void CongestionAwareNetworkApi::set_topology(
    std::shared_ptr<Topology> topology_ptr) noexcept {
    assert(topology_ptr != nullptr);

    // move topology
    CongestionAwareNetworkApi::topology = std::move(topology_ptr);

    // set topology-related values
    CongestionAwareNetworkApi::dims_count =
        CongestionAwareNetworkApi::topology->get_dims_count();
    CongestionAwareNetworkApi::bandwidth_per_dim =
        CongestionAwareNetworkApi::topology->get_bandwidth_per_dim();
}

void CongestionAwareNetworkApi::set_ep_bandwidth(double bandwidth_gbps) noexcept {
    // Convert from GB/s to bytes per nanosecond
    // 1 GB/s = 1e9 bytes/second = 1 byte/nanosecond
    ep_bandwidth_bytes_per_ns = bandwidth_gbps;
    
    if (bandwidth_gbps > 0) {
        std::cout << "[CONFIG] EP P2P bandwidth: " << bandwidth_gbps 
                  << " GB/s (" << ep_bandwidth_bytes_per_ns << " bytes/ns)" << std::endl;
    } else {
        std::cout << "[CONFIG] EP P2P bandwidth: disabled (using topology routing)" << std::endl;
    }
}

CongestionAwareNetworkApi::CongestionAwareNetworkApi(const int rank) noexcept
    : CommonNetworkApi(rank) {
    assert(rank >= 0);
}

int CongestionAwareNetworkApi::sim_send(void* const buffer,
                                        const uint64_t count,
                                        const int type,
                                        const int dst,
                                        const int tag,
                                        sim_request* const request,
                                        void (*msg_handler)(void*),
                                        void* const fun_arg) {
    // query chunk id
    const auto src = sim_comm_get_rank();
    const auto chunk_id =
        CongestionAwareNetworkApi::chunk_id_generator.create_send_chunk_id(
            tag, src, dst, count);

    // search tracker
    const auto entry =
        callback_tracker.search_entry(tag, src, dst, count, chunk_id);
    if (entry.has_value()) {
        // recv operation already issued.
        // register send callback
        entry.value()->register_send_callback(msg_handler, fun_arg);
    } else {
        // recv operation not issued yet
        // create new entry and insert callback
        auto* const new_entry =
            callback_tracker.create_new_entry(tag, src, dst, count, chunk_id);
        new_entry->register_send_callback(msg_handler, fun_arg);
    }

    // create chunk arrival argument
    auto chunk_arrival_arg = std::tuple(tag, src, dst, count, chunk_id);
    auto arg = std::make_unique<decltype(chunk_arrival_arg)>(chunk_arrival_arg);
    const auto arg_ptr = static_cast<void*>(arg.release());

    // Check if this is EP P2P communication with configured EP bandwidth
    if (request != nullptr && request->is_ep_comm && ep_bandwidth_bytes_per_ns > 0) {
        // Use flat EP bandwidth: delay = size / bandwidth
        // This bypasses congestion-aware routing for EP P2P
        const double send_delay_ns = static_cast<double>(count) / ep_bandwidth_bytes_per_ns;
        const auto delta = timespec_t({NS, send_delay_ns});
        
        // register chunk arrival event after send communication delay
        sim_schedule(delta, CongestionAwareNetworkApi::process_chunk_arrival, arg_ptr);
    } else {
        // Use topology-based congestion-aware routing
        const auto route = topology->route(src, dst);
        auto chunk = std::make_unique<Chunk>(
            count, route, CongestionAwareNetworkApi::process_chunk_arrival,
            arg_ptr);

        // initiate transmission from src -> dst.
        topology->send(std::move(chunk));
    }

    // return
    return 0;
}
