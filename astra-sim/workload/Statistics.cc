#include "astra-sim/workload/Statistics.hh"
#include "astra-sim/system/Sys.hh"
#include "astra-sim/workload/Workload.hh"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <map>
#include <set>
#include <unordered_map>
#include <vector>

using namespace AstraSim;

// Static member definitions
bool Statistics::bw_recording_enabled = true;  // Default: enabled
std::string Statistics::bw_output_file;
std::ofstream Statistics::bw_csv;
std::mutex Statistics::bw_csv_mutex;
bool Statistics::bw_csv_initialized = false;

void Statistics::init_bw_csv() {
    std::lock_guard<std::mutex> lock(bw_csv_mutex);
    if (bw_csv_initialized) return;
    if (!bw_recording_enabled) return;  // Skip if BW recording is disabled
    if (bw_output_file.empty()) return;
    
    bw_csv.open(bw_output_file);
    if (!bw_csv.is_open()) {
        std::cerr << "[ERROR] Failed to open bandwidth output file: " << bw_output_file << std::endl;
        return;
    }
    // Compact CSV header - one row per time bin with all 8 BW values
    // t=time_us, s=sys_id, ds/dr/ps/pr/ts/tr/es/er = dp_send/dp_recv/pp_send/pp_recv/tp_send/tp_recv/ep_send/ep_recv
    // For RECONFIG rows: t,s,R,event,from_to,delay_us (remaining cols = 0)
    bw_csv << "t,s,ds,dr,ps,pr,ts,tr,es,er\n";
    bw_csv_initialized = true;
    std::cout << "[BW_CSV] Initialized bandwidth output file: " << bw_output_file << std::endl;
}

void Statistics::write_bw_entry(uint64_t time_ns, int sys_id, 
                                const char* parallelism, const char* direction,
                                double bytes_per_ns) {
    // DEPRECATED: Now using write_aggregated_bw_row instead
    (void)time_ns; (void)sys_id; (void)parallelism; (void)direction; (void)bytes_per_ns;
}

void Statistics::write_reconfig_event(uint64_t time_ns, int sys_id,
                                      const char* event_type,
                                      int from_dim, int to_dim, uint64_t delay_ns) {
    std::lock_guard<std::mutex> lock(bw_csv_mutex);
    if (!bw_csv_initialized || !bw_csv.is_open()) return;
    // Write RECONFIG as special row: t,s,R,event,from_to,delay_us,0,0,0,0
    // Using "R" marker, remaining cols filled with reconfig data
    uint64_t time_us = time_ns / 1000;
    uint64_t delay_us = delay_ns / 1000;
    char event_char = (event_type[0] == 'S') ? 'S' : 'C';  // S=START, C=COMPLETE
    bw_csv << time_us << "," << sys_id << ",R," << event_char << ","
           << from_dim << "_" << to_dim << "," << delay_us << ",0,0,0,0\n";
}

void Statistics::close_bw_csv() {
    std::lock_guard<std::mutex> lock(bw_csv_mutex);
    if (bw_csv.is_open()) {
        bw_csv.close();
        std::cout << "[BW_CSV] Closed bandwidth output file" << std::endl;
    }
}

Statistics::Statistics(Workload* workload) : workload(workload) {
    // Initialize the CSV file on first Statistics instance
    init_bw_csv();
}

Statistics::OperatorStatistics& Statistics::get_operator_statistics(
    NodeId node_id) {
    return operator_statistics.at(node_id);
}

const Statistics::OperatorStatistics& Statistics::get_operator_statistics(
    NodeId node_id) const {
    return operator_statistics.at(node_id);
}

const std::unordered_map<NodeId, Statistics::OperatorStatistics>& Statistics::
    get_operator_statistics() const {
    return operator_statistics;
}

void Statistics::record_start(std::shared_ptr<Chakra::ETFeederNode> node,
                              Tick start_time) {
    const NodeId& node_id = node->id();
    const auto type = OperatorStatistics::get_operator_type(node);
    operator_statistics[node_id] =
        OperatorStatistics(node_id, start_time, type);
    // Classify communication nodes by parallelism type (only if BW recording enabled)
    if (bw_recording_enabled && type == OperatorStatistics::OperatorType::COMM) {
        auto& st = operator_statistics[node_id];
        const auto nt = node->type();
        bool is_send = (nt == ChakraNodeType::COMM_SEND_NODE || nt == ChakraNodeType::COMM_COLL_NODE);
        st.is_send_like = is_send;
        
        // Extract comm_size for bandwidth calculation
        if (node->has_attr("comm_size")) {
            try {
                st.comm_size = node->get_attr<uint64_t>("comm_size");
            } catch (...) {
                // Silently skip if extraction fails
            }
        }
        
        // Classify parallelism
        Statistics::OperatorStatistics::CommParallelism p = OperatorStatistics::CommParallelism::UNKNOWN;
        
        if (nt == ChakraNodeType::COMM_COLL_NODE) {
            if (node->has_attr("involved_dim")) {
                const auto& attr = node->get_attr_msg("involved_dim");
                if (attr.has_bool_list()) {
                    int true_idx = -1;
                    for (int i = 0; i < attr.bool_list().values_size(); ++i) {
                        if (attr.bool_list().values(i)) { true_idx = i; break; }
                    }
                    if (true_idx == 0) p = OperatorStatistics::CommParallelism::DP;
                    else if (true_idx == 1) p = OperatorStatistics::CommParallelism::PP;
                    else if (true_idx == 2) p = OperatorStatistics::CommParallelism::TP;
                    else if (true_idx == 3) p = OperatorStatistics::CommParallelism::EP;
                }
            }
        } else if (nt == ChakraNodeType::COMM_SEND_NODE || nt == ChakraNodeType::COMM_RECV_NODE) {
            // Check if this is EP P2P communication
            bool is_ep_comm = false;
            if (node->has_attr("is_ep_comm")) {
                try {
                    is_ep_comm = node->get_attr<bool>("is_ep_comm");
                } catch (...) {}
            }
            
            // Classify as EP or PP based on is_ep_comm attribute
            p = is_ep_comm ? OperatorStatistics::CommParallelism::EP 
                           : OperatorStatistics::CommParallelism::PP;
            
            // Extract comm_src and comm_dst for point-to-point operations
            if (node->has_attr("comm_src")) {
                try {
                    st.comm_src = node->get_attr<uint32_t>("comm_src");
                } catch (...) {}
            }
            if (node->has_attr("comm_dst")) {
                try {
                    st.comm_dst = node->get_attr<uint32_t>("comm_dst");
                } catch (...) {}
            }
        }
        
        st.comm_parallelism = p;
    }
    start_times.insert({start_time, node_id});
}

void Statistics::record_end(std::shared_ptr<Chakra::ETFeederNode> node,
                            Tick end_time) {
    const NodeId& node_id = node->id();
    this->get_operator_statistics(node_id).end_time = end_time;
}

Statistics::OperatorStatistics::OperatorType Statistics::OperatorStatistics::
    get_operator_type(const std::shared_ptr<Chakra::ETFeederNode> node) {
    const auto& node_type = node->type();
    Statistics::OperatorStatistics::OperatorType stat_node_type;
    switch (node_type) {
    case ChakraNodeType::MEM_LOAD_NODE:
    case ChakraNodeType::MEM_STORE_NODE:
        stat_node_type =
            Statistics::OperatorStatistics::OperatorType::REMOTE_MEM;
        break;
    case ChakraNodeType::COMP_NODE:
        stat_node_type =
            node->is_cpu_op()
                ? Statistics::OperatorStatistics::OperatorType::CPU
                : Statistics::OperatorStatistics::OperatorType::GPU;
        break;
    case ChakraNodeType::COMM_COLL_NODE:
    case ChakraNodeType::COMM_SEND_NODE:
    case ChakraNodeType::COMM_RECV_NODE:
        stat_node_type = Statistics::OperatorStatistics::OperatorType::COMM;
        break;
    case ChakraNodeType::INVALID_NODE:
        stat_node_type = Statistics::OperatorStatistics::OperatorType::INVALID;
        break;
    default:
        LoggerFactory::get_logger("statistics")
            ->critical("Invalid node_type, node.id={}, node.type={}",
                       node->id(), static_cast<uint64_t>(node->type()));
        assert(false);
    }
    return stat_node_type;
}

void Statistics::extract_type_time() {
    std::unordered_map<OperatorStatistics::OperatorType,
                       std::vector<std::pair<Tick, Tick>>>
        interval_map;
    for (const auto& [node_id, stat] : operator_statistics) {
        interval_map[stat.type].push_back({stat.start_time, stat.end_time});
    }

    this->type_time.clear();
    for (const auto& [type, intervals] : interval_map) {
        this->type_time[type] = _calculateTotalRuntimeFromIntervals(intervals);
    }
}

void Statistics::extract_comp_comm_overlap() {
    bool has_comp = false;
    bool has_comm = false;
    for (const auto& [type, time] : this->type_time) {
        switch (type) {
        case OperatorStatistics::OperatorType::GPU:
            has_comp = true;
            break;
        case OperatorStatistics::OperatorType::COMM:
            has_comm = true;
            break;
        default:
            // Ignore CPU and other node types for overlap calculation
            break;
        }
    }
    if (!has_comp || !has_comm) {
        this->comp_comm_overlap = 0;
        return;
    }
    Tick overlap = 0;
    overlap = this->type_time.at(OperatorStatistics::OperatorType::GPU) +
              this->type_time.at(OperatorStatistics::OperatorType::COMM) -
              this->wall_time;
    this->comp_comm_overlap = overlap;
}

Tick Statistics::_calculateTotalRuntimeFromIntervals(
    const std::vector<std::pair<Tick, Tick>>& intervals) const {
    if (intervals.empty()) {
        return 0;
    }
    std::vector<std::pair<Tick, Tick>> sorted_intervals = intervals;
    sort(sorted_intervals.begin(), sorted_intervals.end());

    Tick total_runtime = 0;
    Tick merged_start = sorted_intervals[0].first;
    Tick merged_end = sorted_intervals[0].second;
    const auto& logger = LoggerFactory::get_logger("statistics");

    for (const auto& [start, end] : sorted_intervals) {
        if (start <= merged_end) {
            merged_end = std::max(merged_end, end);
        } else {
            total_runtime += merged_end - merged_start;
            merged_start = start;
            merged_end = end;
        }
    }
    total_runtime += merged_end - merged_start;
    return total_runtime;
}

void Statistics::report(std::shared_ptr<spdlog::logger> logger) const {
    const auto& sys_id = workload->sys->id;
    logger->info("sys[{}], Wall time: {}", sys_id, this->wall_time);
    for (const auto& [type, time] : this->type_time) {
        switch (type) {
        case OperatorStatistics::OperatorType::CPU:
            logger->info("sys[{}], CPU time: {}", sys_id, time);
            break;
        case OperatorStatistics::OperatorType::GPU:
            logger->info("sys[{}], GPU time: {}", sys_id, time);
            break;
        case OperatorStatistics::OperatorType::COMM:
            logger->info("sys[{}], Comm time: {}", sys_id, time);
            break;
        case OperatorStatistics::OperatorType::REMOTE_MEM:
            logger->info("sys[{}], Remote mem time: {}", sys_id, time);
            break;
        case OperatorStatistics::OperatorType::REPLAY:
            logger->info("sys[{}], Replay time: {}", sys_id, time);
            break;
        case OperatorStatistics::OperatorType::INVALID:
            logger->info("sys[{}], Invalid time: {}", sys_id, time);
            break;
        }
    }
    if (this->comp_comm_overlap > 0) {
        logger->info("sys[{}], Total compute-communication overlap: {}", sys_id,
                     this->comp_comm_overlap);
    }

    // Report network bandwidth for communication operations
    // logger->info("sys[{}], Network bandwidth details:", sys_id);

    // double total_bandwidth = 0.0;
    // size_t num_comm_ops = 0;

    // for (const auto& [node_id, stat] : operator_statistics) {
    //   if (stat.type == OperatorStatistics::OperatorType::COMM &&
    //       stat.network_bandwidth.has_value() &&
    //       stat.comm_size.has_value()) {
    //     // Convert from bytes/ns to GB/s (1 GB/s = 1 byte/ns)
    //     double bandwidth_gbps = stat.network_bandwidth.value();
    //     total_bandwidth += bandwidth_gbps;
    //     num_comm_ops++;

    //     logger->info("  Node {}: Size: {} bytes, Duration: {} ns, Bandwidth:
    //     {:.3f} GB/s",
    //                 node_id,
    //                 stat.comm_size.value(),
    //                 stat.end_time - stat.start_time,
    //                 bandwidth_gbps);
    //   }
    // }

    // if (num_comm_ops > 0) {
    //   double avg_bandwidth = total_bandwidth / num_comm_ops;
    //   logger->info("sys[{}], Average network bandwidth: {:.3f} GB/s across {}
    //   communication operations",
    //               sys_id, avg_bandwidth, num_comm_ops);
    // }

    // only report utilization statistics when roofline is enabled
    if (workload->sys->roofline_enabled) {
        logger->info("sys[{}], Compute bound percentage: {:.3f}%", sys_id,
                     this->compute_bound_percentage_ * 100);
        logger->info("sys[{}], Average compute utilization: {:.3f}%", sys_id,
                     this->average_compute_utilization_ * 100);
        logger->info("sys[{}], Average memory utilization: {:.3f}%", sys_id,
                     this->average_memory_utilization_ * 100);
        logger->info("sys[{}], Average operation intensity: {:.3f}", sys_id,
                     this->average_operation_intensity_);
    }
}

void Statistics::report() const {
    report(LoggerFactory::get_logger("statistics"));
}

void Statistics::dump_parallelism_bw_timeseries() const {
    auto logger = LoggerFactory::get_logger("statistics");
    
    // Bin size: 10,000 ns (10 us) default
    const Tick bin = 10000;
    // Separate send and receive bandwidth maps
    std::map<Tick, double> dp_send_bw, dp_recv_bw;
    std::map<Tick, double> pp_send_bw, pp_recv_bw;
    std::map<Tick, double> tp_send_bw, tp_recv_bw;
    std::map<Tick, double> ep_send_bw, ep_recv_bw;

    auto add_interval = [&](Tick s, Tick e, uint64_t bytes,
                            OperatorStatistics::CommParallelism p,
                            bool is_send, bool is_recv) {
        if (e <= s || bytes == 0) return;
        double duration = static_cast<double>(e - s);
        double avg_bw = static_cast<double>(bytes) / duration; // bytes/ns
        // Spread over bins proportionally
        Tick cs = (s / bin) * bin;
        
        // Helper to add zero boundary markers for a specific map
        auto add_zero_boundaries = [&](std::map<Tick, double>& bw_map) {
            // Add zero bin BEFORE transfer starts
            if (cs >= bin) {
                Tick before_bin = cs - bin;
                if (bw_map.find(before_bin) == bw_map.end()) {
                    bw_map[before_bin] = 0.0;
                }
            }
            // Add zero bin AFTER transfer ends
            Tick after_bin = ((e / bin) + 1) * bin;
            if (bw_map.find(after_bin) == bw_map.end()) {
                bw_map[after_bin] = 0.0;
            }
        };
        
        // Add zero boundaries for all parallelism types (to ensure proper transitions)
        switch (p) {
            case OperatorStatistics::CommParallelism::DP:
                if (is_send) add_zero_boundaries(dp_send_bw);
                if (is_recv) add_zero_boundaries(dp_recv_bw);
                break;
            case OperatorStatistics::CommParallelism::PP:
                if (is_send) add_zero_boundaries(pp_send_bw);
                if (is_recv) add_zero_boundaries(pp_recv_bw);
                break;
            case OperatorStatistics::CommParallelism::TP:
                if (is_send) add_zero_boundaries(tp_send_bw);
                if (is_recv) add_zero_boundaries(tp_recv_bw);
                break;
            case OperatorStatistics::CommParallelism::EP:
                if (is_send) add_zero_boundaries(ep_send_bw);
                if (is_recv) add_zero_boundaries(ep_recv_bw);
                break;
            default: break;
        }
        
        for (Tick t = cs; t < e; t += bin) {
            Tick seg_s = std::max<Tick>(t, s);
            Tick seg_e = std::min<Tick>(t + bin, e);
            if (seg_e <= seg_s) continue;
            double contrib = avg_bw; // constant bandwidth over segment
            Tick key = t;
            
            // Add to appropriate send/recv map
            switch (p) {
                case OperatorStatistics::CommParallelism::DP:
                    if (is_send) dp_send_bw[key] += contrib;
                    if (is_recv) dp_recv_bw[key] += contrib;
                    break;
                case OperatorStatistics::CommParallelism::PP:
                    if (is_send) pp_send_bw[key] += contrib;
                    if (is_recv) pp_recv_bw[key] += contrib;
                    break;
                case OperatorStatistics::CommParallelism::TP:
                    if (is_send) tp_send_bw[key] += contrib;
                    if (is_recv) tp_recv_bw[key] += contrib;
                    break;
                case OperatorStatistics::CommParallelism::EP:
                    if (is_send) ep_send_bw[key] += contrib;
                    if (is_recv) ep_recv_bw[key] += contrib;
                    break;
                default: break;
            }
        }
    };

    // Maps to hold RECV bandwidth for OTHER systems (that we send to)
    // Key: (peer_rank, parallelism_type) -> bandwidth map
    std::map<std::pair<uint32_t, OperatorStatistics::CommParallelism>, std::map<Tick, double>> peer_recv_bw;
    
    auto add_peer_recv_interval = [&](uint32_t peer_rank, Tick s, Tick e, uint64_t bytes,
                                       OperatorStatistics::CommParallelism p) {
        if (e <= s || bytes == 0) return;
        double duration = static_cast<double>(e - s);
        double avg_bw = static_cast<double>(bytes) / duration;
        Tick cs = (s / bin) * bin;
        
        // Add zero bin BEFORE transfer starts (to mark transition from 0 to bw)
        if (cs >= bin) {
            Tick before_bin = cs - bin;
            if (peer_recv_bw[{peer_rank, p}].find(before_bin) == peer_recv_bw[{peer_rank, p}].end()) {
                peer_recv_bw[{peer_rank, p}][before_bin] = 0.0;
            }
        }
        
        // Add bandwidth bins during transfer
        for (Tick t = cs; t < e; t += bin) {
            Tick seg_s = std::max<Tick>(t, s);
            Tick seg_e = std::min<Tick>(t + bin, e);
            if (seg_e <= seg_s) continue;
            double contrib = avg_bw;
            peer_recv_bw[{peer_rank, p}][t] += contrib;
        }
        
        // Add zero bin AFTER transfer ends (to mark transition from bw to 0)
        Tick after_bin = ((e / bin) + 1) * bin;
        if (peer_recv_bw[{peer_rank, p}].find(after_bin) == peer_recv_bw[{peer_rank, p}].end()) {
            peer_recv_bw[{peer_rank, p}][after_bin] = 0.0;
        }
    };
    
    // Process all communication operations
    for (const auto& [node_id, st] : operator_statistics) {
        if (st.type != OperatorStatistics::OperatorType::COMM) continue;
        if (!st.comm_size.has_value() || !st.comm_parallelism.has_value()) continue;
        
        // Check if this is a point-to-point SEND
        bool is_p2p_send = st.is_send_like.has_value() && st.is_send_like.value() &&
                          st.comm_src.has_value() && st.comm_dst.has_value();
        
        if (is_p2p_send) {
            // Add to our own send bandwidth
            add_interval(st.start_time, st.end_time, st.comm_size.value(),
                       st.comm_parallelism.value(), true, false);
            
            // ALSO add to the peer's receive bandwidth (logged from sender's perspective)
            add_peer_recv_interval(st.comm_dst.value(), st.start_time, st.end_time,
                                  st.comm_size.value(), st.comm_parallelism.value());
        } else if (st.is_send_like.has_value() && st.is_send_like.value()) {
            // Collective operation (not P2P but is_send_like): add to send bandwidth
            add_interval(st.start_time, st.end_time, st.comm_size.value(),
                       st.comm_parallelism.value(), true, false);
        }
        // Note: RECV operations (!is_send_like) are NOT added here - 
        // their bandwidth is recorded by the sender via add_peer_recv_interval
    }

    // Collect all unique time bins for this system
    int sys_id = workload->sys->id;
    std::set<Tick> all_bins;
    for (const auto& [t, _] : dp_send_bw) all_bins.insert(t);
    for (const auto& [t, _] : dp_recv_bw) all_bins.insert(t);
    for (const auto& [t, _] : pp_send_bw) all_bins.insert(t);
    for (const auto& [t, _] : pp_recv_bw) all_bins.insert(t);
    for (const auto& [t, _] : tp_send_bw) all_bins.insert(t);
    for (const auto& [t, _] : tp_recv_bw) all_bins.insert(t);
    for (const auto& [t, _] : ep_send_bw) all_bins.insert(t);
    for (const auto& [t, _] : ep_recv_bw) all_bins.insert(t);
    
    // Write TRANSITION-BASED rows - only when values change
    // Format: t,s,ds,dr,ps,pr,ts,tr (time_us, sys_id, 6 bw values with 2 decimal precision)
    {
        std::lock_guard<std::mutex> lock(bw_csv_mutex);
        if (bw_csv_initialized && bw_csv.is_open()) {
            bw_csv << std::fixed << std::setprecision(2);
            
            // Track previous values to detect changes
            double prev_ds = -1, prev_dr = -1, prev_ps = -1, prev_pr = -1, prev_ts = -1, prev_tr = -1, prev_es = -1, prev_er = -1;
            size_t rows_written = 0;
            
            for (Tick t : all_bins) {
                uint64_t time_us = t / 1000;  // ns -> us
                double ds = dp_send_bw.count(t) ? dp_send_bw[t] : 0.0;
                double dr = dp_recv_bw.count(t) ? dp_recv_bw[t] : 0.0;
                double ps = pp_send_bw.count(t) ? pp_send_bw[t] : 0.0;
                double pr = pp_recv_bw.count(t) ? pp_recv_bw[t] : 0.0;
                double ts = tp_send_bw.count(t) ? tp_send_bw[t] : 0.0;
                double tr = tp_recv_bw.count(t) ? tp_recv_bw[t] : 0.0;
                double es = ep_send_bw.count(t) ? ep_send_bw[t] : 0.0;
                double er = ep_recv_bw.count(t) ? ep_recv_bw[t] : 0.0;
                
                // Only write if any value changed (with small epsilon for floating point)
                const double eps = 0.01;
                bool changed = (std::abs(ds - prev_ds) > eps || std::abs(dr - prev_dr) > eps ||
                               std::abs(ps - prev_ps) > eps || std::abs(pr - prev_pr) > eps ||
                               std::abs(ts - prev_ts) > eps || std::abs(tr - prev_tr) > eps ||
                               std::abs(es - prev_es) > eps || std::abs(er - prev_er) > eps);
                
                if (changed) {
                    bw_csv << time_us << "," << sys_id << ","
                           << ds << "," << dr << "," << ps << "," << pr << "," << ts << "," << tr << "," << es << "," << er << "\n";
                    prev_ds = ds; prev_dr = dr; prev_ps = ps; prev_pr = pr; prev_ts = ts; prev_tr = tr; prev_es = es; prev_er = er;
                    rows_written++;
                }
            }
            logger->info("BW_CSV: sys[{}] wrote {} transition rows (from {} bins)", 
                        sys_id, rows_written, all_bins.size());
        }
    }
    
    // Also write peer RECV bandwidth (where this sys is the sender)
    // Group by peer, collect their time bins, write aggregated rows
    std::map<uint32_t, std::set<Tick>> peer_bins;
    for (const auto& [key, bw_map] : peer_recv_bw) {
        auto [peer_rank, _] = key;
        for (const auto& [t, __] : bw_map) {
            peer_bins[peer_rank].insert(t);
        }
    }
    
    // Peer RECV bandwidth - also transition-based
    {
        std::lock_guard<std::mutex> lock(bw_csv_mutex);
        if (bw_csv_initialized && bw_csv.is_open()) {
            for (const auto& [peer_rank, bins] : peer_bins) {
                double prev_dr = -1, prev_pr = -1, prev_tr = -1, prev_er = -1;
                for (Tick t : bins) {
                    uint64_t time_us = t / 1000;
                    double dr = peer_recv_bw[{peer_rank, OperatorStatistics::CommParallelism::DP}].count(t) ?
                                peer_recv_bw[{peer_rank, OperatorStatistics::CommParallelism::DP}][t] : 0.0;
                    double pr = peer_recv_bw[{peer_rank, OperatorStatistics::CommParallelism::PP}].count(t) ?
                                peer_recv_bw[{peer_rank, OperatorStatistics::CommParallelism::PP}][t] : 0.0;
                    double tr = peer_recv_bw[{peer_rank, OperatorStatistics::CommParallelism::TP}].count(t) ?
                                peer_recv_bw[{peer_rank, OperatorStatistics::CommParallelism::TP}][t] : 0.0;
                    double er = peer_recv_bw[{peer_rank, OperatorStatistics::CommParallelism::EP}].count(t) ?
                                peer_recv_bw[{peer_rank, OperatorStatistics::CommParallelism::EP}][t] : 0.0;
                    
                    // Only write if values changed (including transitions to/from zero)
                    const double eps = 0.01;
                    bool changed = (std::abs(dr - prev_dr) > eps || std::abs(pr - prev_pr) > eps || 
                                   std::abs(tr - prev_tr) > eps || std::abs(er - prev_er) > eps);
                    if (changed) {
                        bw_csv << time_us << "," << peer_rank << ","
                               << "0," << dr << ",0," << pr << ",0," << tr << ",0," << er << "\n";
                        prev_dr = dr; prev_pr = pr; prev_tr = tr; prev_er = er;
                    }
                }
            }
        }
    }
}

void Statistics::extract_utilizations() {
    Tick total_compute_bound_time = 0;
    double total_compute_utilization = 0;
    double total_memory_utilization = 0;
    double total_operation_intensity = 0;
    Tick total_compute_time = 1ul;  // To avoid division by zero

    for (const auto& [node_id, stat] : operator_statistics) {
        if (stat.type == OperatorStatistics::OperatorType::CPU ||
            stat.type == OperatorStatistics::OperatorType::GPU) {
            Tick duration = stat.end_time - stat.start_time;

            if (stat.is_memory_bound.has_value() &&
                !stat.is_memory_bound.value()) {
                total_compute_bound_time += duration;
            }

            if (stat.compute_utilization.has_value()) {
                total_compute_utilization +=
                    stat.compute_utilization.value() * duration;
            }

            if (stat.memory_utilization.has_value()) {
                total_memory_utilization +=
                    stat.memory_utilization.value() * duration;
            }

            if (stat.operation_intensity.has_value()) {
                total_operation_intensity +=
                    stat.operation_intensity.value() * duration;
            }

            total_compute_time += duration;
        }
    }

    this->compute_bound_percentage_ =
        static_cast<double>(total_compute_bound_time) / total_compute_time;
    this->average_compute_utilization_ =
        total_compute_utilization / total_compute_time;
    this->average_memory_utilization_ =
        total_memory_utilization / total_compute_time;
    this->average_operation_intensity_ =
        total_operation_intensity / total_compute_time;
}

void Statistics::post_processing() {
    const auto& logger = LoggerFactory::get_logger("statistics");
    logger->info("DBG_POST: Post statistics processing START for sys[{}]", this->workload->sys->id);
    logger->info("DBG_POST:   operator_statistics size: {}", operator_statistics.size());

    this->wall_time = 0;
    logger->info("DBG_POST: Calculating wall_time...");
    for (const auto& [node_id, stat] : operator_statistics) {
        if (stat.end_time == Statistics::OperatorStatistics::INVALID_TICK) {
            logger->critical("Node {} did not finish, start_time={}", node_id, stat.start_time);
            exit(EXIT_FAILURE);
        } else {
            this->wall_time = std::max(this->wall_time, stat.end_time);
        }
    }
    logger->info("DBG_POST: wall_time={}", this->wall_time);
    
    logger->info("DBG_POST: Calling extract_type_time()...");
    extract_type_time();
    
    if (workload->sys->roofline_enabled) {
        logger->info("DBG_POST: Calling extract_utilizations()...");
        extract_utilizations();
    }
    
    logger->info("DBG_POST: Calling extract_comp_comm_overlap()...");
    extract_comp_comm_overlap();
    
    // Only dump bandwidth timeseries if BW recording is enabled
    if (bw_recording_enabled) {
        logger->info("DBG_POST: Calling dump_parallelism_bw_timeseries()...");
        dump_parallelism_bw_timeseries();
    } else {
        logger->info("DBG_POST: Skipping dump_parallelism_bw_timeseries() - BW recording disabled");
    }
    
    logger->info("DBG_POST: Post statistics processing COMPLETE for sys[{}]", this->workload->sys->id);
}
