/******************************************************************************
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*******************************************************************************/

#ifndef __WORKLOAD_HH__
#define __WORKLOAD_HH__

#include <memory>
#include <string>
#include <unordered_map>
#include <set>
#include <queue>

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

    // reconfiguration state tracking (logging only, no blocking)
    int current_dimension = 0;
    int num_using_dimension = 0;
    Tick dimension_last_used_time = 0;

    // Phase 1: Per-rank blocking state
    bool is_reconfiguring = false;          // Currently in reconfiguration delay
    int target_dimension = 0;                // Dimension we're reconfiguring to
    Tick reconfig_complete_time = 0;        // When reconfiguration will complete
    static constexpr Tick RECONFIG_DELAY_NS = 10000000;  // 10ms = 10,000,000ns

    // Phase 2 Stage 8a: Track reconfig_after completed counts per transition
    // Key: transition ID (from_dim * 10 + to_dim), Value: completed count
    std::unordered_map<int, int> reconfig_after_completed_counts;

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
