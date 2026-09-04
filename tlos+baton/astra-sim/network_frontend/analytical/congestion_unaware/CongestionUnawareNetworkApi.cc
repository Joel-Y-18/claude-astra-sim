/******************************************************************************
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*******************************************************************************/

#include "congestion_unaware/CongestionUnawareNetworkApi.hh"
#include <cassert>
#include <iostream>

using namespace AstraSim;
using namespace AstraSimAnalyticalCongestionUnaware;
using namespace NetworkAnalytical;
using namespace NetworkAnalyticalCongestionUnaware;

std::shared_ptr<Topology> CongestionUnawareNetworkApi::topology;
double CongestionUnawareNetworkApi::ep_bandwidth_bytes_per_ns = 0.0;

void CongestionUnawareNetworkApi::set_topology(
    std::shared_ptr<Topology> topology_ptr) noexcept {
    assert(topology_ptr != nullptr);

    // move topology
    CongestionUnawareNetworkApi::topology = std::move(topology_ptr);

    // set topology-related values
    CongestionUnawareNetworkApi::dims_count =
        CongestionUnawareNetworkApi::topology->get_dims_count();
    CongestionUnawareNetworkApi::bandwidth_per_dim =
        CongestionUnawareNetworkApi::topology->get_bandwidth_per_dim();
}

void CongestionUnawareNetworkApi::set_ep_bandwidth(double bandwidth_gbps) noexcept {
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

CongestionUnawareNetworkApi::CongestionUnawareNetworkApi(
    const int rank) noexcept
    : CommonNetworkApi(rank) {
    assert(rank >= 0);
}

int CongestionUnawareNetworkApi::sim_send(void* const buffer,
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
        CongestionUnawareNetworkApi::chunk_id_generator.create_send_chunk_id(
            tag, src, dst, count);

    // search tracker
    const auto entry =
        callback_tracker.search_entry(tag, src, dst, count, chunk_id);
    if (entry.has_value()) {
        // recv operation already issued.
        // add send event handler to the tracker
        entry.value()->register_send_callback(msg_handler, fun_arg);
    } else {
        // recv operation not issued yet
        // create new entry and insert send callback
        auto* const new_entry =
            callback_tracker.create_new_entry(tag, src, dst, count, chunk_id);
        new_entry->register_send_callback(msg_handler, fun_arg);
    }

    // create chunk
    auto chunk_arrival_arg = std::tuple(tag, src, dst, count, chunk_id);
    auto arg = std::make_unique<decltype(chunk_arrival_arg)>(chunk_arrival_arg);
    const auto arg_ptr = static_cast<void*>(arg.release());

    // compute send communication delay (in AstraSim format)
    double send_delay_ns;
    
    // Check if this is EP P2P communication with configured EP bandwidth
    if (request != nullptr && request->is_ep_comm && ep_bandwidth_bytes_per_ns > 0) {
        // Use flat EP bandwidth: delay = size / bandwidth
        send_delay_ns = static_cast<double>(count) / ep_bandwidth_bytes_per_ns;
    } else {
        // Use topology-based routing
        send_delay_ns = static_cast<double>(topology->send(src, dst, count));
    }
    
    const auto delta = timespec_t({NS, send_delay_ns});

    // register chunk arrival event after send communication delay
    sim_schedule(delta, CongestionUnawareNetworkApi::process_chunk_arrival,
                 arg_ptr);

    // return
    return 0;
}
