#ifndef ASTRASIM_WORKLOAD_STATISTICS_HH
#define ASTRASIM_WORKLOAD_STATISTICS_HH

#include "astra-sim/common/Common.hh"
#include "astra-sim/common/Logging.hh"
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

#include "extern/graph_frontend/chakra/src/feeder_v3/et_feeder.h"

typedef ChakraProtoMsg::NodeType ChakraNodeType;

typedef uint64_t NodeId;

namespace AstraSim {
class Workload;
class LocalMemoryTracker;
class Statistics {
  public:
    // Static: bandwidth recording control (set from command line)
    static bool bw_recording_enabled;  // default: true, set to false with --no-bw-recording
    // Static: bandwidth CSV output file path (set from command line)
    static std::string bw_output_file;
    // Static: file handle and mutex for thread-safe writing
    static std::ofstream bw_csv;
    static std::mutex bw_csv_mutex;
    static bool bw_csv_initialized;
    
    // Initialize the bandwidth CSV file (called once, writes header)
    static void init_bw_csv();
    // Write a bandwidth entry to CSV (thread-safe)
    static void write_bw_entry(uint64_t time_ns, int sys_id, 
                               const char* parallelism, const char* direction,
                               double bytes_per_ns);
    // Write a reconfiguration event to CSV (thread-safe)
    static void write_reconfig_event(uint64_t time_ns, int sys_id,
                                     const char* event_type,
                                     int from_dim, int to_dim, uint64_t delay_ns = 0);
    // Close the bandwidth CSV file
    static void close_bw_csv();

    class OperatorStatistics {
      public:
        static const Tick INVALID_TICK = UINT64_MAX;
        enum class OperatorType { CPU, GPU, COMM, REMOTE_MEM, REPLAY, INVALID };
        static OperatorType get_operator_type(
            const std::shared_ptr<Chakra::ETFeederNode> node);
        OperatorStatistics(NodeId node_id,
                           Tick start_time,
                           Tick end_time,
                           OperatorType type)
            : node_id(node_id),
              start_time(start_time),
              end_time(end_time),
              type(type) {}
        OperatorStatistics(NodeId node_id, Tick start_time, OperatorType type)
            : node_id(node_id),
              start_time(start_time),
              end_time(INVALID_TICK),
              type(type) {}
        OperatorStatistics()
            : node_id(UINT64_MAX),
              start_time(INVALID_TICK),
              end_time(INVALID_TICK),
              type(OperatorType::INVALID) {}

        NodeId node_id;
        Tick start_time;
        Tick end_time;
        OperatorType type;

        // compute node
        std::optional<double> memory_utilization;
        std::optional<double> compute_utilization;
        std::optional<double> operation_intensity;
        std::optional<bool> is_memory_bound;

        // communication node
        std::optional<uint64_t> comm_size;  // Size of communication in bytes
        std::optional<double>
            network_bandwidth;  // Achieved bandwidth in bytes/ns

        // parallelism classification (for communication nodes)
        enum class CommParallelism { DP, PP, TP, EP, UNKNOWN };
        std::optional<CommParallelism> comm_parallelism;  // if COMM
        std::optional<bool> is_send_like;  // true for SEND and collectives, false for RECV
        std::optional<uint32_t> comm_src;  // source rank for point-to-point
        std::optional<uint32_t> comm_dst;  // destination rank for point-to-point

        // remote memory node

        // replay node
    };

  public:
    Statistics(Workload* workload);

    OperatorStatistics& get_operator_statistics(NodeId node_id);

    const OperatorStatistics& get_operator_statistics(NodeId node_id) const;

    const std::unordered_map<NodeId, OperatorStatistics>&
    get_operator_statistics() const;

    void record_start(std::shared_ptr<Chakra::ETFeederNode> node,
                      Tick start_time);

    void record_end(std::shared_ptr<Chakra::ETFeederNode> node, Tick end_time);

    ~Statistics() {
        operator_statistics.clear();
    }

    void post_processing();

    void report(std::shared_ptr<spdlog::logger> logger) const;

    void report() const;

    // Dump per-time-bin bandwidth timeseries split by DP/PP/TP for this sys
    void dump_parallelism_bw_timeseries() const;

  private:
    void extract_type_time();
    Tick _calculateTotalRuntimeFromIntervals(
        const std::vector<std::pair<Tick, Tick>>& intervals) const;
    void extract_utilizations();
    void extract_comp_comm_overlap();

    std::unordered_map<OperatorStatistics::OperatorType, Tick> type_time;
    Tick wall_time;
    Tick comp_comm_overlap;
    double compute_bound_percentage_;
    double average_compute_utilization_;
    double average_memory_utilization_;
    double average_operation_intensity_;
    Workload* workload;
    std::unordered_map<NodeId, OperatorStatistics> operator_statistics;
    std::multimap<Tick, NodeId> start_times;
};

}  // namespace AstraSim

#endif /*ASTRASIM_WORKLOAD_STATISTICS_HH*/
