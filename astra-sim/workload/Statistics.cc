#include "astra-sim/workload/Statistics.hh"
#include "astra-sim/system/Sys.hh"
#include "astra-sim/workload/Workload.hh"
#include <algorithm>
#include <cassert>
#include <map>
#include <unordered_map>
#include <vector>

using namespace AstraSim;

Statistics::Statistics(Workload* workload) : workload(workload) {}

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
    // Classify communication nodes by parallelism type
    if (type == OperatorStatistics::OperatorType::COMM) {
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
                }
            }
        } else if (nt == ChakraNodeType::COMM_SEND_NODE || nt == ChakraNodeType::COMM_RECV_NODE) {
            // SEND/RECV nodes are pipeline parallel communications
            p = OperatorStatistics::CommParallelism::PP;
            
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

// Global registry for SEND operations across all systems
// Key: (src, dst, size, parallelism, start_time) -> (start, end)
struct SendOpKey {
    uint32_t src;
    uint32_t dst;
    uint64_t size;
    int parallelism;
    Tick start_time;
    
    bool operator<(const SendOpKey& other) const {
        return std::tie(src, dst, size, parallelism, start_time) <
               std::tie(other.src, other.dst, other.size, other.parallelism, other.start_time);
    }
};

static std::map<SendOpKey, std::pair<Tick, Tick>> global_send_registry;
static int num_systems_registered = 0;  // Counter for synchronization
static int total_systems = -1;  // Total number of systems (set on first call)

// Phase 1: Register this system's SEND operations in the global registry
void Statistics::register_sends_for_mirroring() const {
    uint32_t my_rank = workload->sys->id;
    
    // Set total_systems on first call (from sys0 typically)
    if (total_systems == -1) {
        // Get from workload or system configuration - assuming 8 systems for now
        // TODO: Make this configurable or get from system
        total_systems = 8;  // FIXME: Should be from configuration
    }
    
    for (const auto& [node_id, st] : operator_statistics) {
        if (st.type != OperatorStatistics::OperatorType::COMM) continue;
        if (!st.comm_size.has_value() || !st.comm_parallelism.has_value()) continue;
        
        // Only register point-to-point SEND operations
        bool is_p2p_send = st.is_send_like.has_value() && st.is_send_like.value() &&
                          st.comm_src.has_value() && st.comm_dst.has_value();
        
        if (is_p2p_send) {
            SendOpKey key{
                st.comm_src.value(),
                st.comm_dst.value(),
                st.comm_size.value(),
                static_cast<int>(st.comm_parallelism.value()),
                st.start_time
            };
            global_send_registry[key] = {st.start_time, st.end_time};
        }
    }
    
    num_systems_registered++;
    auto logger = LoggerFactory::get_logger("statistics");
    logger->debug("sys[{}] registered sends ({}/{} systems registered)", 
                 my_rank, num_systems_registered, total_systems);
}

// Phase 2: Query global registry and dump bandwidth timeseries
void Statistics::dump_parallelism_bw_timeseries() const {
    auto logger = LoggerFactory::get_logger("statistics");
    const uint32_t my_rank = workload->sys->id;
    
    // Warn if not all systems have registered yet
    if (num_systems_registered < total_systems) {
        logger->warn("sys[{}] dumping BW before all systems registered ({}/{} registered). "
                    "RECV bandwidth may be incomplete!",
                    my_rank, num_systems_registered, total_systems);
    }
    
    // Bin size: 10,000 ns (10 us) default
    const Tick bin = 10000;
    // Separate send and receive bandwidth maps
    std::map<Tick, double> dp_send_bw, dp_recv_bw;
    std::map<Tick, double> pp_send_bw, pp_recv_bw;
    std::map<Tick, double> tp_send_bw, tp_recv_bw;

    auto add_interval = [&](Tick s, Tick e, uint64_t bytes,
                            OperatorStatistics::CommParallelism p,
                            bool is_send, bool is_recv) {
        if (e <= s || bytes == 0) return;
        double duration = static_cast<double>(e - s);
        double avg_bw = static_cast<double>(bytes) / duration; // bytes/ns
        // Spread over bins proportionally
        Tick cs = (s / bin) * bin;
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
                default: break;
            }
        }
    };

    // First pass: Add this system's SEND bandwidth (both point-to-point and collective)
    for (const auto& [node_id, st] : operator_statistics) {
        if (st.type != OperatorStatistics::OperatorType::COMM) continue;
        if (!st.comm_size.has_value() || !st.comm_parallelism.has_value()) continue;
        
        // Add all communication operations to SEND bandwidth
        // (SEND operations were already registered in global_send_registry during phase 1)
        add_interval(st.start_time, st.end_time, st.comm_size.value(),
                   st.comm_parallelism.value(), true, false);
    }
    
    // Second pass: Use global registry to populate recv_bw for this system
    // Look for SEND operations where dst == this system
    for (const auto& [key, timing] : global_send_registry) {
        if (key.dst == my_rank) {
            // This SEND is destined for this system - add to recv_bw
            auto parallelism = static_cast<OperatorStatistics::CommParallelism>(key.parallelism);
            add_interval(timing.first, timing.second, key.size, parallelism, false, true);
        }
    }

    auto dump_map = [&](const char* label, const std::map<Tick,double>& m) {
        if (m.empty()) return;
        std::ostringstream oss;
        oss << label << ",sys[" << workload->sys->id << "] bins(ns->bytes/ns):";
        for (const auto& [k,v] : m) { oss << " " << k << ":" << v; }
        logger->info(oss.str());
    };
    dump_map("DP_SEND_BW", dp_send_bw);
    dump_map("DP_RECV_BW", dp_recv_bw);
    dump_map("PP_SEND_BW", pp_send_bw);
    dump_map("PP_RECV_BW", pp_recv_bw);
    dump_map("TP_SEND_BW", tp_send_bw);
    dump_map("TP_RECV_BW", tp_recv_bw);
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
    
    logger->info("DBG_POST: Calling dump_parallelism_bw_timeseries()...");
    dump_parallelism_bw_timeseries();
    
    logger->info("DBG_POST: Post statistics processing COMPLETE for sys[{}]", this->workload->sys->id);
}
