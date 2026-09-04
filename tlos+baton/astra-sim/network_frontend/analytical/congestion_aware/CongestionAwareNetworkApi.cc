/******************************************************************************
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*******************************************************************************/

#include "congestion_aware/CongestionAwareNetworkApi.hh"
#include <astra-network-analytical/congestion_aware/Chunk.h>
#include <cassert>
#include <iostream>
#include <utility>
#include <algorithm>
#include <vector>
// #region agent log
#include <fstream>
#include <mutex>
#include <chrono>
#include <atomic>

static std::mutex debug_log_mutex;
static std::atomic<int> ep_send_count{0};
static std::atomic<int> non_ep_send_count{0};
static std::atomic<int64_t> ep_bytes_total{0};
static std::atomic<int64_t> non_ep_bytes_total{0};
static std::atomic<int> ep_via_expander{0};
static std::atomic<int> ep_via_main_topo{0};

static void debug_log(const std::string& msg, const std::string& hypothesisId = "general") {
    std::lock_guard<std::mutex> lock(debug_log_mutex);
    std::ofstream f("/home/ori.cohen/astra-sim-pytorch/.cursor/debug.log", std::ios::app);
    auto now = std::chrono::system_clock::now().time_since_epoch();
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
    f << "{\"timestamp\":" << ms << ",\"hypothesisId\":\"" << hypothesisId << "\",\"message\":\"" << msg << "\"}\n";
    f.close();
}
// #endregion

using namespace AstraSim;
using namespace AstraSimAnalyticalCongestionAware;
using namespace NetworkAnalytical;
using namespace NetworkAnalyticalCongestionAware;

std::shared_ptr<Topology> CongestionAwareNetworkApi::topology;
double CongestionAwareNetworkApi::ep_bandwidth_bytes_per_ns = 0.0;
std::vector<std::shared_ptr<EpExpanderTopology>> CongestionAwareNetworkApi::ep_expander_topologies;
std::map<int, int> CongestionAwareNetworkApi::gpu_to_local_map;
std::map<int, int> CongestionAwareNetworkApi::gpu_to_pp_stage_map;
std::map<std::pair<int, int>, int> CongestionAwareNetworkApi::local_to_gpu_map;
uint64_t CongestionAwareNetworkApi::ep_packet_size = 100 * 1024;  // Default 100KB
bool CongestionAwareNetworkApi::ep_main_topo_split_enabled = false;  // Default disabled
bool CongestionAwareNetworkApi::log_ep_network_hot_path = true;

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

void CongestionAwareNetworkApi::set_ep_expander_topologies(
    std::vector<std::shared_ptr<EpExpanderTopology>> ep_topologies,
    const std::map<int, int>& gpu_to_pp) noexcept {
    ep_expander_topologies = std::move(ep_topologies);
    gpu_to_pp_stage_map = gpu_to_pp;
    
    if (!ep_expander_topologies.empty()) {
        std::cout << "[CONFIG] EP expander topologies: " << ep_expander_topologies.size() 
                  << " isolated instances (one per PP stage)" << std::endl;
        std::cout << "[CONFIG] Each expander: " 
                  << ep_expander_topologies[0]->get_node_count() << " nodes, degree "
                  << ep_expander_topologies[0]->get_degree() << std::endl;
    }
}

void CongestionAwareNetworkApi::set_gpu_to_local_map(const std::map<int, int>& mapping) noexcept {
    gpu_to_local_map = mapping;
    
    if (!mapping.empty()) {
        std::cout << "[CONFIG] GPU to local EP rank mapping set with " 
                  << mapping.size() << " entries" << std::endl;
    }
}

void CongestionAwareNetworkApi::set_local_to_gpu_map(const std::map<std::pair<int, int>, int>& mapping) noexcept {
    local_to_gpu_map = mapping;
    
    if (!mapping.empty()) {
        std::cout << "[CONFIG] Local to GPU reverse mapping set with " 
                  << mapping.size() << " entries" << std::endl;
    }
}

void CongestionAwareNetworkApi::set_ep_packet_size(int packet_size_kb) noexcept {
    ep_packet_size = static_cast<uint64_t>(packet_size_kb) * 1024;
    std::cout << "[CONFIG] EP packet size: " << packet_size_kb << " KB (" 
              << ep_packet_size << " bytes)" << std::endl;
}

void CongestionAwareNetworkApi::set_ep_main_topo_split(bool enabled) noexcept {
    ep_main_topo_split_enabled = enabled;
    if (enabled) {
        std::cout << "[CONFIG] EP main topology packet splitting: ENABLED" << std::endl;
    } else {
        std::cout << "[CONFIG] EP main topology packet splitting: disabled" << std::endl;
    }
}

// Debug counter for multi-chunk arrivals
static std::atomic<int> multi_chunk_arrival_count{0};
static std::atomic<int> multi_chunk_complete_count{0};

// Helper function to convert a virtual route to physical Route using main topology
// virtual_route: route through expander virtual nodes (Device pointers)
// pp_stage: which PP stage this traffic belongs to
// local_to_gpu_map: maps (pp_stage, local_id) -> physical_gpu_id
// topology: main FC topology to get actual routes
static Route convert_virtual_to_physical_route(
    const Route& virtual_route,
    int pp_stage,
    const std::map<std::pair<int, int>, int>& local_to_gpu_map,
    const std::shared_ptr<Topology>& main_topology) {
    
    // Extract virtual IDs from the route
    std::vector<int> virtual_ids;
    for (const auto& device : virtual_route) {
        virtual_ids.push_back(device->get_id());
    }
    
    // Convert virtual IDs to physical GPU IDs
    std::vector<int> physical_ids;
    physical_ids.reserve(virtual_ids.size());
    for (int virtual_id : virtual_ids) {
        auto it = local_to_gpu_map.find({pp_stage, virtual_id});
        if (it != local_to_gpu_map.end()) {
            physical_ids.push_back(it->second);
        } else {
            std::cerr << "[WARNING] Virtual ID " << virtual_id 
                      << " not found in local_to_gpu_map for PP stage " << pp_stage << std::endl;
            physical_ids.push_back(virtual_id);
        }
    }
    
    // Build the physical route by chaining FC topology routes
    // For multi-hop virtual route [v0 -> v1 -> v2], we get physical [p0 -> p1 -> p2]
    // Then route through FC: route(p0,p1) + route(p1,p2)
    Route physical_route;
    
    for (size_t i = 0; i + 1 < physical_ids.size(); i++) {
        int src = physical_ids[i];
        int dst = physical_ids[i + 1];
        Route segment = main_topology->route(src, dst);
        
        if (i == 0) {
            // First segment - include all devices
            physical_route = segment;
        } else {
            // Subsequent segments - skip first device (it's the same as last of previous)
            auto it = segment.begin();
            ++it;  // Skip first device
            for (; it != segment.end(); ++it) {
                physical_route.push_back(*it);
            }
        }
    }
    
    return physical_route;
}

void CongestionAwareNetworkApi::process_multi_chunk_arrival(void* arg) {
    // This callback is invoked when a single chunk (from a split message) arrives.
    // We need to:
    // 1. Increment the received chunk counter
    // 2. If all chunks have arrived, invoke the original callback and cleanup
    
    // The arg is the MultiChunkContext pointer
    auto* ctx = static_cast<MultiChunkContext*>(arg);
    
    // Increment received count atomically
    int prev_count = ctx->received_chunks.fetch_add(1);
    int arrival_num = multi_chunk_arrival_count.fetch_add(1);
    
    // Debug: log first few arrivals
    if (arrival_num < 20) {
        debug_log("MULTI_CHUNK_ARRIVAL prev=" + std::to_string(prev_count) + 
                  " total=" + std::to_string(ctx->total_chunks) +
                  " arrival#=" + std::to_string(arrival_num), "SPRAY");
    }
    
    if (prev_count + 1 == ctx->total_chunks) {
        // All chunks have arrived - invoke the original callback and cleanup
        int complete_num = multi_chunk_complete_count.fetch_add(1);
        if (complete_num < 20) {
            debug_log("MULTI_CHUNK_COMPLETE total=" + std::to_string(ctx->total_chunks) +
                      " complete#=" + std::to_string(complete_num), "SPRAY");
        }
        // The original_arg is stored in the context (set during creation)
        CongestionAwareNetworkApi::process_chunk_arrival(ctx->original_arg);
        delete ctx;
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

    // Check if this is EP P2P communication
    if (request != nullptr && request->is_ep_comm) {
        // #region agent log
        ep_send_count++;
        ep_bytes_total += count;
        // #endregion
        
        // Check if we have EP expander topologies for multi-hop routing (one per PP stage)
        if (!ep_expander_topologies.empty() && !gpu_to_local_map.empty()) {
            // Map global GPU IDs to local EP ranks
            auto src_it = gpu_to_local_map.find(src);
            auto dst_it = gpu_to_local_map.find(dst);
            
            if (src_it != gpu_to_local_map.end() && dst_it != gpu_to_local_map.end()) {
                int src_local = src_it->second;
                int dst_local = dst_it->second;
                
                // Get the PP stage for this source GPU
                int pp_stage = 0;
                auto pp_it = gpu_to_pp_stage_map.find(src);
                if (pp_it != gpu_to_pp_stage_map.end()) {
                    pp_stage = pp_it->second;
                }
                
                // Use THIS PP stage's dedicated expander topology
                // Each PP stage has its own isolated topology with its own Device objects
                auto& ep_topology = ep_expander_topologies[pp_stage];
                
                // Handle same-local-ID case (GPUs map to same expander node)
                if (src_local == dst_local) {
                    // Same node - use main topology for contention
                    const auto route = topology->route(src, dst);
                    // #region agent log
                    ep_via_main_topo++;
                    if (ep_send_count <= 10) {
                        debug_log("EP_same_local src=" + std::to_string(src) + " dst=" + std::to_string(dst) + " route_hops=" + std::to_string(route.size()-1), "H1");
                    }
                    // #endregion
                    auto chunk = std::make_unique<Chunk>(
                        count, route, CongestionAwareNetworkApi::process_chunk_arrival,
                        arg_ptr);
                    topology->send(std::move(chunk));
                } else {
                    // Get layer ID for per-layer permutation (from request)
                    int layer_id = request->layerNum;
                    
                    std::vector<Route> all_routes;
                    if (request->ep_direct_route) {
                        // MLSynth-side piggyback decomposition: caller guarantees
                        // (src_local, dst_local) is a 1-hop neighbor pair in the
                        // unpermuted routes file. Skip the per-layer permutation
                        // and packet spraying so we actually route 1-hop, instead
                        // of whatever pair the layer permutation re-maps to.
                        all_routes.push_back(ep_topology->route(src_local, dst_local));
                    } else {
                        // Get ALL routes for packet spraying from THIS PP stage's expander
                        // Each PP stage has its own isolated expander topology
                        all_routes = ep_topology->get_all_routes_with_permutation(
                            src_local, dst_local, layer_id);
                    }
                    
                    int num_routes = static_cast<int>(all_routes.size());
                    
                    // #region agent log
                    ep_via_expander++;
                    if (ep_send_count <= 10) {
                        std::string route_info = "EP_via_expander src=" + std::to_string(src) + " dst=" + std::to_string(dst) 
                            + " local=" + std::to_string(src_local) + "->" + std::to_string(dst_local) 
                            + " pp_stage=" + std::to_string(pp_stage)
                            + " num_routes=" + std::to_string(num_routes) 
                            + " route0_hops=" + std::to_string(all_routes[0].size()-1);
                        debug_log(route_info, "H1");
                    }
                    // #endregion
                    
                    // Debug counters for packet spraying analysis
                    static std::atomic<int> single_route_count{0};
                    static std::atomic<int> multi_route_count{0};
                    static std::atomic<int64_t> single_route_bytes{0};
                    static std::atomic<int64_t> multi_route_bytes{0};
                    
                    // Packet size for pipelining (configurable via --ep-packet-size)
                    const uint64_t PACKET_SIZE = ep_packet_size;
                    
                    if (num_routes == 1) {
                        // Single route - split into packets for pipelining
                        single_route_count++;
                        single_route_bytes += count;
                        
                        // Calculate number of packets
                        uint64_t num_packets = (count + PACKET_SIZE - 1) / PACKET_SIZE;
                        if (num_packets == 0) num_packets = 1;
                        
                        // Debug: print first few single-route sends
                        if (log_ep_network_hot_path && single_route_count <= 5) {
                            std::cout << "[SPRAY_DEBUG] SINGLE_ROUTE src=" << src << " dst=" << dst 
                                      << " local=" << src_local << "->" << dst_local
                                      << " pp=" << pp_stage
                                      << " bytes=" << count << " hops=" << (all_routes[0].size()-1)
                                      << " packets=" << num_packets << std::endl;
                        }
                        
                        if (num_packets == 1) {
                            // Small message - send as single chunk through EP topology
                            // Use virtual route directly - each PP stage has isolated topology
                            auto chunk = std::make_unique<Chunk>(
                                count, all_routes[0], CongestionAwareNetworkApi::process_chunk_arrival,
                                arg_ptr);
                            ep_topology->send(std::move(chunk));
                        } else {
                            // Split into packets for pipelining
                            // Use virtual route directly through EP topology
                            auto* ctx = new MultiChunkContext{
                                static_cast<int>(num_packets), {0}, nullptr, arg_ptr
                            };
                            
                            uint64_t bytes_remaining = count;
                            for (uint64_t p = 0; p < num_packets; p++) {
                                uint64_t pkt_size = std::min(PACKET_SIZE, bytes_remaining);
                                bytes_remaining -= pkt_size;
                                
                                auto chunk = std::make_unique<Chunk>(
                                    pkt_size, all_routes[0],
                                    CongestionAwareNetworkApi::process_multi_chunk_arrival,
                                    static_cast<void*>(ctx));
                                ep_topology->send(std::move(chunk));
                            }
                        }
                    } else {
                        // Multiple routes - implement packet spraying with ordering + pipelining
                        multi_route_count++;
                        multi_route_bytes += count;
                        
                        // OPTIMIZATION 1: Sort routes by hop count (descending)
                        // Send multi-hop routes first so they get a head start
                        std::vector<std::pair<int, int>> route_order;  // (hop_count, route_index)
                        for (int i = 0; i < num_routes; i++) {
                            route_order.push_back({static_cast<int>(all_routes[i].size() - 1), i});
                        }
                        std::sort(route_order.begin(), route_order.end(), 
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                        
                        // Debug: print first few multi-route sends
                        if (log_ep_network_hot_path && multi_route_count <= 5) {
                            std::cout << "[SPRAY_DEBUG] MULTI_ROUTE src=" << src << " dst=" << dst 
                                      << " local=" << src_local << "->" << dst_local
                                      << " pp=" << pp_stage
                                      << " bytes=" << count << " num_routes=" << num_routes;
                            std::cout << " route_hops_sorted=[";
                            for (int i = 0; i < num_routes; i++) {
                                std::cout << route_order[i].first;
                                if (i < num_routes - 1) std::cout << ",";
                            }
                            std::cout << "]" << std::endl;
                        }
                        
                        // Calculate bytes per route and packets per route
                        uint64_t base_route_bytes = count / num_routes;
                        uint64_t route_remainder = count % num_routes;
                        
                        std::vector<uint64_t> bytes_per_route(num_routes);
                        std::vector<uint64_t> packets_per_route(num_routes);
                        uint64_t total_packets = 0;
                        
                        for (int i = 0; i < num_routes; i++) {
                            bytes_per_route[i] = base_route_bytes + (i == num_routes - 1 ? route_remainder : 0);
                            packets_per_route[i] = (bytes_per_route[i] + PACKET_SIZE - 1) / PACKET_SIZE;
                            if (packets_per_route[i] == 0) packets_per_route[i] = 1;
                            total_packets += packets_per_route[i];
                        }
                        
                        // Create context to track all packets
                        auto* ctx = new MultiChunkContext{
                            static_cast<int>(total_packets), {0}, nullptr, arg_ptr
                        };
                        
                        // OPTIMIZATION 2: Send packets in round-robin across routes
                        // Use virtual routes directly through EP topology (each PP stage isolated)
                        std::vector<uint64_t> bytes_sent_per_route(num_routes, 0);
                        std::vector<uint64_t> packets_sent_per_route(num_routes, 0);
                        
                        bool more_packets = true;
                        while (more_packets) {
                            more_packets = false;
                            // Round-robin: send one packet from each route in sorted order
                            for (int i = 0; i < num_routes; i++) {
                                int route_idx = route_order[i].second;
                                
                                if (packets_sent_per_route[route_idx] < packets_per_route[route_idx]) {
                                    uint64_t remaining = bytes_per_route[route_idx] - bytes_sent_per_route[route_idx];
                                    uint64_t pkt_size = std::min(PACKET_SIZE, remaining);
                                    
                                    // Send through EP topology (isolated per PP stage)
                                    auto chunk = std::make_unique<Chunk>(
                                        pkt_size, all_routes[route_idx],
                                        CongestionAwareNetworkApi::process_multi_chunk_arrival,
                                        static_cast<void*>(ctx));
                                    ep_topology->send(std::move(chunk));
                                    
                                    bytes_sent_per_route[route_idx] += pkt_size;
                                    packets_sent_per_route[route_idx]++;
                                    
                                    if (packets_sent_per_route[route_idx] < packets_per_route[route_idx]) {
                                        more_packets = true;
                                    }
                                }
                            }
                            // Check if any route still has packets
                            for (int i = 0; i < num_routes && !more_packets; i++) {
                                if (packets_sent_per_route[i] < packets_per_route[i]) {
                                    more_packets = true;
                                }
                            }
                        }
                        
                        // Debug: print summary for first few
                        if (log_ep_network_hot_path && multi_route_count <= 5) {
                            std::cout << "[SPRAY_DEBUG] Sent " << total_packets 
                                      << " packets (" << (PACKET_SIZE/1024) << "KB each) across " << num_routes 
                                      << " routes via EP topology (PP" << pp_stage << ")" << std::endl;
                        }
                    }
                    
                    // Print summary every 10000 EP sends
                    static int ep_spray_summary_counter = 0;
                    ep_spray_summary_counter++;
                    if (log_ep_network_hot_path && ep_spray_summary_counter % 10000 == 0) {
                        std::cout << "[SPRAY_SUMMARY] single_route=" << single_route_count.load()
                                  << " (" << (single_route_bytes.load() / 1e9) << " GB)"
                                  << " multi_route=" << multi_route_count.load()
                                  << " (" << (multi_route_bytes.load() / 1e9) << " GB)" << std::endl;
                    }
                }
            } else {
                // GPU not in mapping - use main topology with contention
                const auto route = topology->route(src, dst);
                // #region agent log
                ep_via_main_topo++;
                if (ep_send_count <= 10) {
                    debug_log("EP_no_mapping src=" + std::to_string(src) + " dst=" + std::to_string(dst) + " route_hops=" + std::to_string(route.size()-1), "H1");
                }
                // #endregion
                auto chunk = std::make_unique<Chunk>(
                    count, route, CongestionAwareNetworkApi::process_chunk_arrival,
                    arg_ptr);
                topology->send(std::move(chunk));
            }
        } else {
            // No EP expander topology - use main topology with contention
            // EP traffic goes through same network as other traffic
            const auto route = topology->route(src, dst);
            // #region agent log
            ep_via_main_topo++;
            if (ep_send_count <= 10) {
                debug_log("EP_via_main_topo src=" + std::to_string(src) + " dst=" + std::to_string(dst) + " route_hops=" + std::to_string(route.size()-1), "H1");
            }
            // #endregion
            
            if (ep_main_topo_split_enabled) {
                // Packet splitting enabled - split into packets for pipelining
                const uint64_t PACKET_SIZE = ep_packet_size;
                uint64_t num_packets = (count + PACKET_SIZE - 1) / PACKET_SIZE;
                if (num_packets == 0) num_packets = 1;
                
                // Log first few splits to verify feature is working
                static int split_log_count = 0;
                if (log_ep_network_hot_path && split_log_count < 10 && num_packets > 1) {
                    std::cout << "[EP_SPLIT] src=" << src << " dst=" << dst 
                              << " bytes=" << count << " packets=" << num_packets 
                              << " pkt_size=" << PACKET_SIZE << std::endl;
                    split_log_count++;
                }
                
                if (num_packets == 1) {
                    // Small message - send as single chunk
                    auto chunk = std::make_unique<Chunk>(
                        count, route, CongestionAwareNetworkApi::process_chunk_arrival,
                        arg_ptr);
                    topology->send(std::move(chunk));
                } else {
                    // Split into packets for pipelining
                    auto* ctx = new MultiChunkContext{
                        static_cast<int>(num_packets), {0}, nullptr, arg_ptr
                    };
                    
                    uint64_t bytes_remaining = count;
                    for (uint64_t p = 0; p < num_packets; p++) {
                        uint64_t pkt_size = std::min(PACKET_SIZE, bytes_remaining);
                        bytes_remaining -= pkt_size;
                        
                        auto chunk = std::make_unique<Chunk>(
                            pkt_size, route,
                            CongestionAwareNetworkApi::process_multi_chunk_arrival,
                            static_cast<void*>(ctx));
                        topology->send(std::move(chunk));
                    }
                }
            } else {
                // Packet splitting disabled - send as single chunk (original behavior)
                auto chunk = std::make_unique<Chunk>(
                    count, route, CongestionAwareNetworkApi::process_chunk_arrival,
                    arg_ptr);
                topology->send(std::move(chunk));
            }
        }
    } else {
        // #region agent log
        non_ep_send_count++;
        non_ep_bytes_total += count;
        if (non_ep_send_count <= 10) {
            const auto route = topology->route(src, dst);
            debug_log("NON_EP src=" + std::to_string(src) + " dst=" + std::to_string(dst) + " route_hops=" + std::to_string(route.size()-1) + " bytes=" + std::to_string(count), "H2");
        }
        // #endregion
        // Use topology-based congestion-aware routing for non-EP traffic
        const auto route = topology->route(src, dst);
        auto chunk = std::make_unique<Chunk>(
            count, route, CongestionAwareNetworkApi::process_chunk_arrival,
            arg_ptr);

        // initiate transmission from src -> dst.
        topology->send(std::move(chunk));
    }

    // #region agent log
    // Log summary every 100000 sends
    static int total_sends = 0;
    total_sends++;
    if (total_sends % 100000 == 0) {
        debug_log("SUMMARY ep_sends=" + std::to_string(ep_send_count.load()) + 
                  " ep_bytes=" + std::to_string(ep_bytes_total.load()) +
                  " ep_via_expander=" + std::to_string(ep_via_expander.load()) +
                  " ep_via_main=" + std::to_string(ep_via_main_topo.load()) +
                  " non_ep_sends=" + std::to_string(non_ep_send_count.load()) +
                  " non_ep_bytes=" + std::to_string(non_ep_bytes_total.load()), "H3");
    }
    // #endregion

    // return
    return 0;
}
