/******************************************************************************
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*******************************************************************************/

#ifndef __WORKLOAD_HH__
#define __WORKLOAD_HH__

#include <memory>
#include <string>
#include <unordered_map>
#include <map>
#include <set>
#include <queue>
#include <vector>
#include <mutex>

#include "astra-sim/system/Callable.hh"
#include "astra-sim/system/CommunicatorGroup.hh"
#include "astra-sim/workload/HardwareResource.hh"
#include "astra-sim/workload/Statistics.hh"
#include "astra-sim/workload/LocalMemUsageTracker.hh"
#include "extern/graph_frontend/chakra/src/feeder_v3/et_feeder.h"

namespace AstraSim {

class Sys;
class DataSet;

class Workload : public Callable {
  public:
    Workload(Sys* sys,
             std::string et_filename,
             std::string comm_group_filename);
    ~Workload();

    // communicator groups
    // Parse the user provided 'comm_group_filename' and extract the list of
    // communicator groups. Refer to the wiki for the format.
    void initialize_comm_groups(std::string comm_group_filename);
    void issue_pytorch_pg_metadata(
        std::shared_ptr<Chakra::FeederV3::ETFeederNode> node);

    // event-based simulation
    void issue_dep_free_nodes();
    void issue(std::shared_ptr<Chakra::FeederV3::ETFeederNode> node);
    void issue_metadata(std::shared_ptr<Chakra::FeederV3::ETFeederNode> node);
    void issue_replay(std::shared_ptr<Chakra::FeederV3::ETFeederNode> node);
    void issue_remote_mem(std::shared_ptr<Chakra::FeederV3::ETFeederNode> node);
    void issue_comp(std::shared_ptr<Chakra::FeederV3::ETFeederNode> node);
    void issue_comm(std::shared_ptr<Chakra::FeederV3::ETFeederNode> node);
    void issue_coll_comm(std::shared_ptr<Chakra::FeederV3::ETFeederNode> node);
    void issue_send_comm(std::shared_ptr<Chakra::FeederV3::ETFeederNode> node);
    void issue_recv_comm(std::shared_ptr<Chakra::FeederV3::ETFeederNode> node);
    void skip_invalid(std::shared_ptr<Chakra::FeederV3::ETFeederNode> node);
    
    
    void call(EventType event, CallData* data);
    void fire();

    // stats
    void report();

    Chakra::ETFeeder* et_feeder;
    std::unordered_map<int, CommunicatorGroup*> comm_groups;
    HardwareResource* hw_resource;
    Sys* sys;
    Statistics* stats;
    std::unique_ptr<LocalMemUsageTracker> local_mem_usage_tracker;
    std::unordered_map<int, uint64_t> collective_comm_node_id_map;
    std::unordered_map<int, DataSet*> collective_comm_wrapper_map;
    bool is_finished;

    // Per-sys state tracking
    int num_using_dimension = 0;            // Number of in-flight comms for this sys
    Tick dimension_last_used_time = 0;
    static constexpr Tick RECONFIG_DELAY_NS = 10000000;  // 10ms = 10,000,000ns

    // Phase 2 Stage 8a: Track reconfig_after completed counts per transition (per-sys)
    // Key: transition ID (from_dim * 10 + to_dim), Value: completed count
    std::unordered_map<int, int> reconfig_after_completed_counts;

    // Phase 3: Global synchronization across pipeline stages
    // Static variables shared across all Workload instances
    static std::vector<std::set<int>> pipeline_stages;      // [stage_idx] = {sys_ids}
    static std::unordered_map<int, int> sys_to_stage;       // sys_id -> stage_idx
    static std::unordered_map<int, Workload*> workload_instances;  // sys_id -> Workload*
    static bool stages_initialized;
    static std::mutex stage_mutex;                          // Protect static state
    
    // Flag to enable/disable reconfiguration (set to false to skip all reconfig blocking)
    static bool reconfiguration_enabled;

    /// Hot-path stdout tracing (default true). Analytical frontends pass --suppress-* to disable.
    static bool log_schedule_hot_path;
    static bool log_reconfiguration_hot_path;
    static bool log_issue_queue_hot_path;
    
    // Configurable reconfiguration times per dimension pair
    // Key: encoded pair (min_dim * 10 + max_dim), Value: time in nanoseconds
    static std::map<int, Tick> reconfig_times_ns;
    static Tick default_reconfig_time_ns;
    
    // Load reconfiguration times from JSON file (only when reconfiguration is enabled)
    static void load_reconfiguration_config(const std::string& config_file);
    
    // Get reconfiguration time for a specific dimension transition
    static Tick get_reconfig_time(int from_dim, int to_dim);
    
    // Per-stage dimension tracking (for collective: TP/DP)
    static std::map<int, int> stage_current_dimension;      // stage -> current dimension
    static std::map<int, bool> stage_is_reconfiguring;      // stage -> is reconfig in progress
    static std::map<int, int> stage_target_dimension;       // stage -> target dimension
    
    // Per-node PP dimension tracking (PP uses per-node state, no barrier)
    bool pp_is_reconfiguring = false;                       // this node's PP reconfig in progress
    int pp_current_dimension = 0;                           // this node's current PP dimension
    int pp_target_dimension = 0;                            // this node's target PP dimension
    
    // Barrier state for stage-wide synchronization
    static std::map<int, std::set<int>> stage_reconfig_ready_8b;  // stage -> sys ready (reconfig_before)
    static std::map<int, std::set<int>> stage_reconfig_ready_8a;  // stage -> sys ready (reconfig_after)
    
    // Initialize pipeline stages from physical_dims [TP, PP, DP] (matches network config order)
    static void initialize_pipeline_stages(const std::string& comm_group_filename, int total_ranks, const std::vector<int>& physical_dims);
    
    // Check if all sys in stage are ready for reconfig, and if so, start it
    bool try_start_stage_reconfig(int stage_idx, int transition, bool is_8b, uint64_t trigger_node_id);
    
    // Helper to get this sys's stage index
    int get_my_stage() const;

    // Reconfiguration callback
    void reconfiguration_complete_callback(EventType event, CallData* data);

  private:
    // From the ET node, find out the corresponding communicator group, and
    // return the pointer. If no communicator group is specified for this ET
    // node, return nullptr.
    CommunicatorGroup* extract_comm_group(
        std::shared_ptr<Chakra::ETFeederNode> node);
};

}  // namespace AstraSim

#endif /* __WORKLOAD_HH__ */
