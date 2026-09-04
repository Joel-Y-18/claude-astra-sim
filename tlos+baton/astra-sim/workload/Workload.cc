/******************************************************************************
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*******************************************************************************/

#include "astra-sim/workload/Workload.hh"
#include "astra-sim/workload/Statistics.hh"

#include "astra-sim/common/Logging.hh"
#include "astra-sim/system/IntData.hh"
#include "astra-sim/system/MemEventHandlerData.hh"
#include "astra-sim/system/RecvPacketEventHandlerData.hh"
#include "astra-sim/system/SendPacketEventHandlerData.hh"
#include "astra-sim/system/WorkloadLayerHandlerData.hh"
#include <json/json.hpp>

#include <iostream>
#include <stdlib.h>
#include <unistd.h>
#include <limits>
#include <string>
#include <fstream>
#include <algorithm>

using namespace std;
using namespace AstraSim;
using namespace Chakra::FeederV3;
using json = nlohmann::json;

// Phase 3: Static variable definitions for global sync across pipeline stages
std::vector<std::set<int>> Workload::pipeline_stages;
std::unordered_map<int, int> Workload::sys_to_stage;
std::unordered_map<int, Workload*> Workload::workload_instances;
bool Workload::stages_initialized = false;
std::mutex Workload::stage_mutex;

// Per-stage dimension tracking
std::map<int, int> Workload::stage_current_dimension;
std::map<int, bool> Workload::stage_is_reconfiguring;
std::map<int, int> Workload::stage_target_dimension;

// Reconfiguration enable flag (default: true)
bool Workload::reconfiguration_enabled = true;

bool Workload::log_schedule_hot_path = true;
bool Workload::log_reconfiguration_hot_path = true;
bool Workload::log_issue_queue_hot_path = true;

// Reconfiguration times per dimension pair (default: 10ms for all)
std::map<int, Tick> Workload::reconfig_times_ns;
Tick Workload::default_reconfig_time_ns = 10000000;  // 10ms default

// Load reconfiguration times from JSON file
// JSON format:
// {
//   "default_time_ns": 10000000,    // default 10ms fallback
//   "reconfig_times_ns": {
//     "1_2": 10000000,    // dimension 1 <-> dimension 2 (e.g., DP <-> PP)
//     "1_3": 5000000,     // dimension 1 <-> dimension 3 (e.g., DP <-> TP)
//     "1_4": 8000000,     // dimension 1 <-> dimension 4 (e.g., DP <-> EP)
//     "2_3": 3000000,     // dimension 2 <-> dimension 3 (e.g., PP <-> TP)
//     "2_4": 7000000,     // dimension 2 <-> dimension 4 (e.g., PP <-> EP)
//     "3_4": 6000000      // dimension 3 <-> dimension 4 (e.g., TP <-> EP)
//   }
// }
void Workload::load_reconfiguration_config(const std::string& config_file) {
    if (config_file.empty()) {
        std::cout << "[RECONFIG_CONFIG] No config file specified, using default " 
                  << default_reconfig_time_ns / 1000000 << "ms for all transitions" << std::endl;
        return;
    }
    
    std::ifstream inFile(config_file);
    if (!inFile.is_open()) {
        std::cerr << "[RECONFIG_CONFIG] Warning: Could not open config file: " << config_file 
                  << ", using default " << default_reconfig_time_ns / 1000000 << "ms" << std::endl;
        return;
    }
    
    try {
        json j;
        inFile >> j;
        
        // Load default time if specified
        if (j.contains("default_time_ns")) {
            default_reconfig_time_ns = j["default_time_ns"].get<Tick>();
        }
        
        // Load per-dimension-pair times
        if (j.contains("reconfig_times_ns")) {
            for (auto& [key, value] : j["reconfig_times_ns"].items()) {
                // Parse key like "1_2" -> min=1, max=2, encoded=12
                // Skip keys that don't match the pattern (e.g., _comment_* fields)
                if (key.empty() || !std::isdigit(key[0])) {
                    continue;  // Skip non-dimension keys (comments, etc.)
                }
                size_t underscore_pos = key.find('_');
                if (underscore_pos != std::string::npos && underscore_pos > 0) {
                    try {
                        int dim1 = std::stoi(key.substr(0, underscore_pos));
                        int dim2 = std::stoi(key.substr(underscore_pos + 1));
                        int min_dim = std::min(dim1, dim2);
                        int max_dim = std::max(dim1, dim2);
                        int encoded = min_dim * 10 + max_dim;
                        reconfig_times_ns[encoded] = value.get<Tick>();
                    } catch (const std::exception& e) {
                        // Skip invalid keys silently
                        continue;
                    }
                }
            }
        }
        
        std::cout << "[RECONFIG_CONFIG] Loaded reconfiguration config from: " << config_file << std::endl;
        std::cout << "[RECONFIG_CONFIG] Default time: " << default_reconfig_time_ns / 1000000.0 << "ms" << std::endl;
        for (const auto& [encoded, time_ns] : reconfig_times_ns) {
            int min_dim = encoded / 10;
            int max_dim = encoded % 10;
            std::cout << "[RECONFIG_CONFIG] Dimension " << min_dim << " <-> " << max_dim 
                      << ": " << time_ns / 1000000.0 << "ms" << std::endl;
        }
    } catch (const std::exception& e) {
        std::cerr << "[RECONFIG_CONFIG] Error parsing config file: " << e.what() 
                  << ", using default " << default_reconfig_time_ns / 1000000 << "ms" << std::endl;
    }
}

// Get reconfiguration time for a specific dimension transition
// Transitions are symmetric: dim1 -> dim2 takes same time as dim2 -> dim1
Tick Workload::get_reconfig_time(int from_dim, int to_dim) {
    int min_dim = std::min(from_dim, to_dim);
    int max_dim = std::max(from_dim, to_dim);
    int encoded = min_dim * 10 + max_dim;
    
    auto it = reconfig_times_ns.find(encoded);
    if (it != reconfig_times_ns.end()) {
        return it->second;
    }
    return default_reconfig_time_ns;
}

// Barrier state
std::map<int, std::set<int>> Workload::stage_reconfig_ready_8b;
std::map<int, std::set<int>> Workload::stage_reconfig_ready_8a;

typedef ChakraProtoMsg::NodeType ChakraNodeType;
typedef ChakraProtoMsg::CollectiveCommType ChakraCollectiveCommType;

#define MAX_NODES 1000000
#define RECONF_TICKS 10000000

namespace {
// Helper function to extract dimension from a node
int node_dimension(std::shared_ptr<Chakra::FeederV3::ETFeederNode> node) {
    // An empirical BATON wait is a compute node (it injects no network
    // traffic) but represents an EP collective boundary for the stage-8a
    // reconfiguration state machine.
    if (node->type() == ChakraNodeType::COMP_NODE &&
        node->has_attr("is_baton_wait")) {
        if (node->has_attr("involved_dim")) {
            const auto& attr = node->get_attr_msg("involved_dim");
            if (attr.has_bool_list()) {
                for (int i = 0; i < attr.bool_list().values_size(); ++i) {
                    if (attr.bool_list().values(i)) {
                        return i + 1;
                    }
                }
            }
        }
        return 4;
    }
    if (node->type() == ChakraNodeType::COMM_SEND_NODE || 
        node->type() == ChakraNodeType::COMM_RECV_NODE) {
        // Check if this is EP P2P communication via involved_dim first
        if (node->has_attr("involved_dim")) {
            const auto& attr = node->get_attr_msg("involved_dim");
            if (attr.has_bool_list()) {
                // Return first true dimension: 1=DP, 2=PP, 3=TP, 4=EP
                for (int i = 0; i < attr.bool_list().values_size(); ++i) {
                    if (attr.bool_list().values(i)) {
                        return i + 1;
                    }
                }
            }
        }
        // Fallback: check is_ep_comm flag
        if (node->has_attr("is_ep_comm")) {
            try {
                if (node->get_attr<bool>("is_ep_comm")) {
                    return 4;  // EP dimension
                }
            } catch (...) {
                // Ignore extraction errors, fall through to PP
            }
        }
        // Default: Send/Recv nodes are pipeline parallel (PP)
        return 2;  // PP dimension
    }
    
    if (node->type() == ChakraNodeType::COMM_COLL_NODE) {
        if (node->has_attr("involved_dim")) {
            const auto& attr = node->get_attr_msg("involved_dim");
            if (attr.has_bool_list()) {
                // Return first true dimension: 1=DP, 2=PP, 3=TP, 4=EP
                for (int i = 0; i < attr.bool_list().values_size(); ++i) {
                    if (attr.bool_list().values(i)) {
                        return i + 1;
                    }
                }
            }
        }
    }
    
    return 0;  // Unknown/no dimension
}
}  // anonymous namespace

// Phase 3: Initialize pipeline stages from comm_groups topology
// Algorithm: Use physical_dims [TP, PP, DP] from network config to compute PP stage for each rank.
// MLSynth rank formula: npu_id = dp_group * (pp_size * tp_size) + pp_stage * tp_size + tp_shard
// So pp_stage = (npu_id / tp_size) % pp_size
void Workload::initialize_pipeline_stages(const std::string& comm_group_filename, int total_ranks, const std::vector<int>& physical_dims) {
    std::lock_guard<std::mutex> lock(stage_mutex);
    
    if (stages_initialized) {
        return;  // Already initialized by another Workload instance
    }
    
    // Get dimension sizes from physical_dims [TP, PP, DP] (matches network config order)
    int dp_size = 1, pp_size = 1, tp_size = 1;
    
    if (physical_dims.size() >= 3) {
        tp_size = physical_dims[0];  // Dim0 = TP
        pp_size = physical_dims[1];  // Dim1 = PP
        dp_size = physical_dims[2];  // Dim2 = DP
    }
    
    std::cout << "[PHASE3] Using physical_dims: TP=" << tp_size << ", PP=" << pp_size 
              << ", DP=" << dp_size << std::endl;
            
    // Create PP stages
    for (int stage = 0; stage < pp_size; stage++) {
        pipeline_stages.push_back(std::set<int>());
    }
    
    // Assign each rank to its PP stage
    // pp_stage = (rank / tp_size) % pp_size
    for (int rank = 0; rank < total_ranks; rank++) {
        int pp_stage = (rank / tp_size) % pp_size;
        pipeline_stages[pp_stage].insert(rank);
        sys_to_stage[rank] = pp_stage;
    }
        
    std::cout << "[PHASE3] Created " << pipeline_stages.size() << " pipeline stages:" << std::endl;
        for (size_t i = 0; i < pipeline_stages.size(); i++) {
            std::cout << "  Stage " << i << ": {";
            bool first = true;
            for (int r : pipeline_stages[i]) {
                if (!first) std::cout << ", ";
                std::cout << r;
                first = false;
            }
            std::cout << "}" << std::endl;
    }
    
    stages_initialized = true;
}

// Phase 3: Helper to get this sys's stage index
int Workload::get_my_stage() const {
    auto it = sys_to_stage.find(sys->id);
    return (it != sys_to_stage.end()) ? it->second : 0;
}

// Phase 3: Try to start reconfiguration for a stage (barrier logic)
// Returns true if reconfig was started (or already in progress), false if still waiting for barrier
// For PP (dim=2), no barrier needed - each node reconfigures independently using per-node state
// For Collective (TP/DP, dim=1,3), use per-stage barrier
bool Workload::try_start_stage_reconfig(int stage_idx, int transition, bool is_8b, uint64_t trigger_node_id) {
    std::lock_guard<std::mutex> lock(stage_mutex);
    
    int from_dim = transition / 10;
    int to_dim = transition % 10;
    
    // ALL transitions now use per-stage barrier (including PP)
    // Previously PP was per-node, but this caused chaos with interleaved reconfigurations
    bool is_pp_transition = false;  // Disabled: PP now uses stage barrier like TP/DP
    
    if (is_pp_transition) {
        // PP: per-node state, no barrier
        if (pp_is_reconfiguring) {
            if (log_reconfiguration_hot_path) {
                std::cout << "[PP_NO_BARRIER] sys[" << sys->id << "] PP already reconfiguring "
                          << from_dim << "->" << to_dim << std::endl;
            }
            return true;
        }
        
        if (log_reconfiguration_hot_path) {
            std::cout << "[PP_NO_BARRIER] sys[" << sys->id << "] PP transition "
                      << from_dim << "->" << to_dim << " (per-node) node #" << trigger_node_id << std::endl;
        }
        
        // Start per-node reconfiguration for PP
        pp_current_dimension = from_dim;
        pp_is_reconfiguring = true;
        pp_target_dimension = to_dim;
        
        Tick reconfig_delay = get_reconfig_time(from_dim, to_dim);
        auto logger = LoggerFactory::get_logger("workload");
        logger->info("RECONFIG_START,sys[{}],{},{},{},{} [{}node {}, PP no-barrier]",
                     sys->id, Sys::boostedTick(), from_dim, to_dim, reconfig_delay,
                     is_8b ? "BEFORE " : "AFTER ", trigger_node_id);
        Statistics::write_reconfig_event(Sys::boostedTick(), sys->id, "START", 
                                         from_dim, to_dim, reconfig_delay);
        
        sys->register_event(this, EventType::ReconfigurationComplete, nullptr, reconfig_delay);
        
        if (!is_8b) {
            reconfig_after_completed_counts[transition] = 0;
        }
        return true;
    }
    
    // Collective (TP/DP): use per-stage barrier
    if (stage_is_reconfiguring[stage_idx]) {
        if (log_reconfiguration_hot_path) {
            std::cout << "[BARRIER] sys[" << sys->id << "] stage " << stage_idx
                      << " already reconfiguring " << from_dim << "->" << to_dim
                      << " (8" << (is_8b ? "b" : "a") << ")" << std::endl;
        }
        return true;
    }
    
    auto& ready_set = is_8b ? stage_reconfig_ready_8b[stage_idx] : stage_reconfig_ready_8a[stage_idx];
    const auto& stage_ranks = pipeline_stages[stage_idx];
    
    ready_set.insert(sys->id);
    
    if (log_reconfiguration_hot_path) {
        std::cout << "[BARRIER] sys[" << sys->id << "] joined stage " << stage_idx
                  << " barrier for " << from_dim << "->" << to_dim
                  << " (" << ready_set.size() << "/" << stage_ranks.size() << " ready)"
                  << " (8" << (is_8b ? "b" : "a") << ") node #" << trigger_node_id << std::endl;
    }
    
    if (ready_set.size() < stage_ranks.size()) {
        return false;  // Not all ready yet
    }
    
    // All ready! Start reconfiguration for the entire stage
    if (log_reconfiguration_hot_path) {
        std::cout << "[BARRIER_COMPLETE] stage " << stage_idx << " all " << stage_ranks.size() 
                  << " ranks ready, starting reconfig " << from_dim << "->" << to_dim << std::endl;
    }
    
    stage_current_dimension[stage_idx] = from_dim;
    stage_is_reconfiguring[stage_idx] = true;
    stage_target_dimension[stage_idx] = to_dim;
    
    Tick reconfig_delay = get_reconfig_time(from_dim, to_dim);
    int lowest_rank = *stage_ranks.begin();
    if (sys->id == lowest_rank) {
        auto logger = LoggerFactory::get_logger("workload");
        logger->info("RECONFIG_START,stage[{}],{},{},{},{} [{}node {}, all {} ranks ready]",
                     stage_idx, Sys::boostedTick(), from_dim, to_dim, reconfig_delay,
                     is_8b ? "BEFORE " : "AFTER ", trigger_node_id, stage_ranks.size());
        Statistics::write_reconfig_event(Sys::boostedTick(), lowest_rank, "START", 
                                         from_dim, to_dim, reconfig_delay);
    }
    
    for (int rank_id : stage_ranks) {
        if (workload_instances.count(rank_id)) {
            workload_instances[rank_id]->sys->register_event(
                workload_instances[rank_id], EventType::ReconfigurationComplete, nullptr, reconfig_delay);
            if (!is_8b) {
                workload_instances[rank_id]->reconfig_after_completed_counts[transition] = 0;
            }
        }
    }
    
    ready_set.clear();
    return true;
}

Workload::Workload(Sys* sys, string et_filename, string comm_group_filename) {
    string workload_filename = et_filename + "." + to_string(sys->id) + ".et";
    // Check if workload filename exists
    if (access(workload_filename.c_str(), R_OK) < 0) {
        string error_msg;
        if (errno == ENOENT) {
            error_msg =
                "workload file: " + workload_filename + " does not exist";
        } else if (errno == EACCES) {
            error_msg = "workload file: " + workload_filename +
                        " exists but is not readable";
        } else {
            error_msg =
                "Unknown workload file: " + workload_filename + " access error";
        }
        LoggerFactory::get_logger("workload")->critical(error_msg);
        exit(EXIT_FAILURE);
    }
    this->et_feeder = new ETFeeder(workload_filename);
    if (sys->id == 0) {
        std::cout << "[WORKLOAD] Loaded trace file: " << workload_filename << std::endl;
        std::cout << "[WORKLOAD] ETFeeder created successfully" << std::endl;
    }
    this->comm_groups.clear();
    // TODO: parametrize the number of available hardware resources
    this->hw_resource = new HardwareResource(1, sys->id);
    this->local_mem_usage_tracker =
        std::make_unique<LocalMemUsageTracker>(sys->id);
    this->sys = sys;
    initialize_comm_groups(comm_group_filename);
    this->stats = new Statistics(this);
    this->is_finished = false;
    
    // Phase 3: Initialize pipeline stages (only once, by first Workload instance)
    // We need total_ranks - get it from sys->total_nodes or use comm_groups size
    int total_ranks = sys->total_nodes;  // This should be set by the system
    if (total_ranks <= 0) {
        throw std::runtime_error("Total ranks not set");
    }
    initialize_pipeline_stages(comm_group_filename, total_ranks, sys->physical_dims);
    
    // Phase 3: Register this Workload instance for cross-sys wake-up
    {
        std::lock_guard<std::mutex> lock(stage_mutex);
        workload_instances[sys->id] = this;
    }
}

Workload::~Workload() {
    for (auto comm_group : comm_groups) {
        delete comm_group.second;
    }
    comm_groups.clear();

    if (this->et_feeder != nullptr) {
        delete this->et_feeder;
    }
    if (this->hw_resource != nullptr) {
        delete this->hw_resource;
    }
    if (this->stats != nullptr) {
        delete this->stats;
    }
}

void Workload::initialize_comm_groups(string comm_group_filename) {
    // communicator group input file is not given
    if (comm_group_filename.find("empty") != std::string::npos) {
        comm_groups.clear();
        return;
    }

    ifstream inFile;
    json j;
    inFile.open(comm_group_filename);
    inFile >> j;

    for (json::iterator it = j.begin(); it != j.end(); ++it) {
        std::string comm_group_name = it.key();
        int comm_group_id = std::stoi(comm_group_name);

        std::vector<int> involved_NPUs;
        for (auto id : it.value()) {
            involved_NPUs.push_back(id);
        }

        comm_groups[comm_group_id] =
            new CommunicatorGroup(comm_group_id, involved_NPUs, sys);
    }
}

void Workload::issue_pytorch_pg_metadata(
    std::shared_ptr<Chakra::FeederV3::ETFeederNode> node) {
    // For read comm groups from torch, might overwrite previous.
    std::string pg_info = node->get_inputs_values();
    if (pg_info.empty()) {
        return;
    }
    pg_info = pg_info.substr(2, pg_info.size() - 4);

    try {
        json valuesRoot = json::parse(pg_info);

        for (const auto& item : valuesRoot) {
            std::string pgName = item.at("pg_name").get<std::string>();
            std::vector<int> involved_NPUs =
                item.at("ranks").get<std::vector<int>>();

            if (involved_NPUs.empty()) {
                for (int i = 0; i < sys->total_nodes; i++) {
                    involved_NPUs.push_back(i);
                }
            }

            int32_t pgNameInt = std::stoi(pgName);
            // To ensure pgName > 0
            CommunicatorGroup* cg =
                new CommunicatorGroup(pgNameInt + 1, involved_NPUs, sys);
            this->comm_groups[pgNameInt] = cg;
        }
    } catch (const std::exception& e) {
        std::cerr << "Error parsing or processing JSON: " << e.what()
                  << std::endl;
    }
}

void Workload::issue_dep_free_nodes() {
    auto& dependancy_resolver = this->et_feeder->getDependancyResolver();
    auto dependancy_free_nodes =
        dependancy_resolver.get_dependancy_free_nodes();
    std::set<uint64_t> dependancy_free_nodes_set;
    for (const auto node_id : dependancy_free_nodes) {
        dependancy_free_nodes_set.insert(node_id);
    }
    
    // Log for ALL sys (no static counter - was causing issues)
    if (!dependancy_free_nodes_set.empty()) {
        if (log_issue_queue_hot_path) {
            std::cout << "[ISSUE_NODES] sys[" << sys->id << "] "
                      << "dep_free=" << dependancy_free_nodes_set.size()
                      << " ongoing=" << dependancy_resolver.get_ongoing_nodes().size()
                      << " at tick " << Sys::boostedTick() << std::endl;
        }
    }
    for (const auto node_id : dependancy_free_nodes_set) {
        std::shared_ptr<ETFeederNode> node = et_feeder->lookupNode(node_id);
        
        // Phase 3: Get this sys's stage for per-stage state lookups
        int my_stage = get_my_stage();
        
        // Check for reconfig_before attribute
        // PP (dim=2): per-node reconfiguration, no barrier
        // Collective (TP/DP, dim=1,3): per-stage barrier
        // Skip if reconfiguration is disabled
        if (reconfiguration_enabled && node->has_attr("reconfig_before")) {
            const auto& attr = node->get_attr_msg("reconfig_before");
            if (attr.has_int64_val()) {
                int encoded = attr.int64_val();
                int from_dim = encoded / 10;
                int to_dim = encoded % 10;
                // PP transition only if going TO PP (to_dim == 2)
                // Transition FROM PP to collective (e.g., 2->1) should use collective barrier
                // ALL transitions use stage barrier (PP no longer per-node)
                bool is_pp_transition = false;
                
                if (is_pp_transition) {
                    // PP: per-node state, no barrier
                    if (pp_current_dimension == to_dim) {
                        if (log_reconfiguration_hot_path) {
                            std::cout << "[RECONFIG_BEFORE] sys[" << sys->id << "] node #" << node_id
                                      << " PP already in target dim=" << to_dim << ", issuing" << std::endl;
                        }
                    } else if (pp_is_reconfiguring) {
                        if (log_reconfiguration_hot_path) {
                            std::cout << "[RECONFIG_BEFORE] sys[" << sys->id << "] node #" << node_id
                                      << " BLOCKED: PP reconfig in progress" << std::endl;
                        }
                        continue;
                    } else if (num_using_dimension == 0) {
                        if (log_reconfiguration_hot_path) {
                            std::cout << "[RECONFIG_BEFORE] sys[" << sys->id << "] node #" << node_id
                                      << " starting PP reconfig " << from_dim << "->" << to_dim << std::endl;
                        }
                        try_start_stage_reconfig(my_stage, encoded, true, node_id);
                        if (log_reconfiguration_hot_path) {
                            std::cout << "[RECONFIG_BEFORE] sys[" << sys->id << "] node #" << node_id
                                      << " BLOCKED: PP reconfig started" << std::endl;
                        }
                        continue;
                    } else {
                        if (log_reconfiguration_hot_path) {
                            std::cout << "[RECONFIG_BEFORE] sys[" << sys->id << "] node #" << node_id
                                      << " BLOCKED: num_using_dim=" << num_using_dimension << std::endl;
                        }
                        continue;
                    }
                } else {
                    // Collective: per-stage barrier
                    // Use actual stage dimension as "from" (PP transitions don't update stage_dim)
                    int actual_from_dim = stage_current_dimension[my_stage];
                    int actual_encoded = actual_from_dim * 10 + to_dim;
                    
                if (stage_current_dimension[my_stage] == to_dim) {
                    if (log_reconfiguration_hot_path) {
                        std::cout << "[RECONFIG_BEFORE] sys[" << sys->id << "] node #" << node_id
                                  << " already in target dim=" << to_dim << ", issuing" << std::endl;
                    }
                } else if (stage_is_reconfiguring[my_stage]) {
                    if (log_reconfiguration_hot_path) {
                        std::cout << "[RECONFIG_BEFORE] sys[" << sys->id << "] node #" << node_id
                                  << " BLOCKED: reconfig in progress for stage " << my_stage << std::endl;
                    }
                    continue;
                } else if (num_using_dimension == 0) {
                    if (log_reconfiguration_hot_path) {
                        std::cout << "[RECONFIG_BEFORE] sys[" << sys->id << "] node #" << node_id
                                  << " trying barrier " << actual_from_dim << "->" << to_dim
                                  << " (trace said " << from_dim << "->" << to_dim << ")" << std::endl;
                    }
                    bool started = try_start_stage_reconfig(my_stage, actual_encoded, true, node_id);
                    if (!started) {
                        if (log_reconfiguration_hot_path) {
                            std::cout << "[RECONFIG_BEFORE] sys[" << sys->id << "] node #" << node_id
                                      << " BLOCKED: waiting for barrier" << std::endl;
                        }
                        continue;
                    }
                    if (log_reconfiguration_hot_path) {
                        std::cout << "[RECONFIG_BEFORE] sys[" << sys->id << "] node #" << node_id
                                  << " BLOCKED: reconfig started" << std::endl;
                    }
                    continue;
                } else {
                    if (log_reconfiguration_hot_path) {
                        std::cout << "[RECONFIG_BEFORE] sys[" << sys->id << "] node #" << node_id
                                  << " BLOCKED: num_using_dim=" << num_using_dimension << std::endl;
                    }
                    continue;
                }
                }
            }
        }
        
        // Reconfiguration blocking for comm nodes
        // ALL dims now use per-stage state (PP no longer per-node)
        // Skip blocking if reconfiguration is disabled
        const bool is_baton_wait =
            node->type() == ChakraNodeType::COMP_NODE &&
            node->has_attr("is_baton_wait");
        const bool is_comm_node =
            node->type() == ChakraNodeType::COMM_SEND_NODE ||
            node->type() == ChakraNodeType::COMM_RECV_NODE ||
            node->type() == ChakraNodeType::COMM_COLL_NODE ||
            is_baton_wait;
        if (reconfiguration_enabled && is_comm_node) {
            
            int node_dim = node_dimension(node);
            
            // All dims use stage barrier now
            if (stage_is_reconfiguring[my_stage]) {
                if (log_reconfiguration_hot_path) {
                    std::cout << "[COMM_BLOCK] sys[" << sys->id << "] node #" << node_id
                              << " dim=" << node_dim << " BLOCKED: stage reconfiguring" << std::endl;
                }
                continue;
            } else {
            
                // Initialize stage_current_dimension on first comm
            if (stage_current_dimension[my_stage] == 0 && node_dim != 0) {
                std::lock_guard<std::mutex> lock(stage_mutex);
                if (stage_current_dimension[my_stage] == 0) {
                        stage_current_dimension[my_stage] = node_dim;
                    if (log_reconfiguration_hot_path) {
                        std::cout << "[DIM_INIT] sys[" << sys->id << "] stage " << my_stage
                                  << " initialized to dim=" << node_dim << std::endl;
                    }
                }
            }
            
                // Block on dimension mismatch
            if (node_dim != 0 && stage_current_dimension[my_stage] != 0 && 
                node_dim != stage_current_dimension[my_stage]) {
                if (log_reconfiguration_hot_path) {
                    std::cout << "[COMM_BLOCK] sys[" << sys->id << "] node #" << node_id
                              << " dim=" << node_dim << " BLOCKED: stage_dim=" << stage_current_dimension[my_stage] << std::endl;
                }
                continue;
                }
            }
        }
        
        if (hw_resource->is_available(node)) {
            issue(node);
        } else {
            if (log_reconfiguration_hot_path) {
                std::cout << "[HW_BLOCK] sys[" << sys->id << "] node #" << node_id
                          << " not available in HW" << std::endl;
            }
        }
    }
}

void Workload::issue(shared_ptr<Chakra::FeederV3::ETFeederNode> node) {
    auto logger = LoggerFactory::get_logger("workload");
    // Optional stdout tracing for schedule hot path (see --suppress-schedule-log).
    if (log_schedule_hot_path) {
        std::cout << "[NODE] sys[" << sys->id << "] Issue node #" << node->id() 
                  << " '" << node->name() << "'"
                  << " type=" << static_cast<uint64_t>(node->type())
                  << " dim=" << node_dimension(node)
                  << " at tick " << Sys::boostedTick() << std::endl;
    }
    if (sys->trace_enabled) {
        logger->debug("issue,sys->id={}, tick={}, node->id={}, "
                      "node->name={}, node->type={}",
                      sys->id, Sys::boostedTick(), node->id(), node->name(),
                      static_cast<uint64_t>(node->type()));
    }

    this->et_feeder->getDependancyResolver().take_node(node->id());
    this->hw_resource->occupy(node);
    // stats->record_end will be called in Workload::call
    stats->record_start(node, Sys::boostedTick());
    if (this->sys->track_local_mem) {
        this->local_mem_usage_tracker->recordStart(node, Sys::boostedTick());
    }
    if (sys->replay_only) {
        issue_replay(node);
    } else {
        if ((node->type() == ChakraNodeType::MEM_LOAD_NODE) ||
            (node->type() == ChakraNodeType::MEM_STORE_NODE)) {
            issue_remote_mem(node);
        } else if (node->type() == ChakraNodeType::COMP_NODE) {
            if (!this->sys->roofline_enabled) {
                issue_replay(node);
            } else {
                if (node->is_cpu_op<bool>(false)) {
                    // comp node on cpu
                    // should only appears in real system trace and should run
                    // with replay.
                    issue_replay(node);
                } else {
                    // comp node on gpu
                    issue_comp(node);
                }
            }
        } else if (node->type() == ChakraNodeType::COMM_COLL_NODE ||
                   node->type() == ChakraNodeType::COMM_SEND_NODE ||
                   node->type() == ChakraNodeType::COMM_RECV_NODE) {
            issue_comm(node);
        } else if (node->type() == ChakraNodeType::INVALID_NODE) {
            skip_invalid(node);
        } else if (node->type() == ChakraNodeType::METADATA_NODE) {
            issue_metadata(node);
        } else {
            logger->critical("Unknown node type");
            exit(EXIT_FAILURE);
        }
    }
}

void Workload::issue_metadata(shared_ptr<Chakra::FeederV3::ETFeederNode> node) {
    // TODO: someway to identify this metadata node is a pytorch pg node
    if (true) {
        issue_pytorch_pg_metadata(node);
    } else {
        throw std::runtime_error("Unknown metadata node type");
    }
    this->skip_invalid(node);  // for proper dependancy resolving
}

void Workload::issue_replay(shared_ptr<Chakra::FeederV3::ETFeederNode> node) {
    WorkloadLayerHandlerData* wlhd = new WorkloadLayerHandlerData;
    wlhd->node_id = node->id();
    uint64_t runtime = 1ul;
    if (node->runtime() != 0ul) {
        // chakra runtimes are in microseconds and we should convert it into
        // nanoseconds
        runtime = node->runtime() * 1000;
    }
    if (node->is_cpu_op()) {
        hw_resource->tics_cpu_ops += runtime;
    } else {
        hw_resource->tics_gpu_ops += runtime;
    }
    sys->register_event(this, EventType::General, wlhd, runtime);
}

void Workload::issue_remote_mem(
    shared_ptr<Chakra::FeederV3::ETFeederNode> node) {
    WorkloadLayerHandlerData* wlhd = new WorkloadLayerHandlerData;
    wlhd->sys_id = sys->id;
    wlhd->workload = this;
    wlhd->node_id = node->id();
    sys->remote_mem->issue(node->tensor_size(), wlhd);
}

void Workload::issue_comp(shared_ptr<Chakra::FeederV3::ETFeederNode> node) {
    if (!this->sys->roofline_enabled) {
        throw std::runtime_error(
            "Roofline model is not enabled for non-replay comp");
    }

    if (node->is_cpu_op()) {
        throw std::runtime_error("Roofline is only available for GPU nodes");
        return;
    }

    WorkloadLayerHandlerData* wlhd = new WorkloadLayerHandlerData;
    wlhd->node_id = node->id();

    double num_ops = static_cast<double>(node->num_ops<uint64_t>());
    double tensor_size = static_cast<double>(node->tensor_size<uint64_t>());

    // if tensor_size is 0 during roofline mode, this is an invalid node
    if (tensor_size == 0) {
        skip_invalid(node);
        return;
    }

    double operational_intensity = num_ops / tensor_size;
    double perf = sys->roofline->get_perf(operational_intensity);
    double elapsed_time = static_cast<double>(node->num_ops()) / perf;  // sec
    uint64_t runtime = static_cast<uint64_t>(elapsed_time * 1e9);  // sec -> ns
    if (node->is_cpu_op()) {
        hw_resource->tics_cpu_ops += runtime;
    } else {
        hw_resource->tics_gpu_ops += runtime;
    }
    sys->register_event(this, EventType::General, wlhd, runtime);

    auto& op_stat = this->stats->get_operator_statistics(node->id());
    op_stat.operation_intensity = operational_intensity;
    op_stat.compute_utilization = perf / sys->peak_perf;
    op_stat.memory_utilization =
        (perf / operational_intensity) / sys->local_mem_bw;
    op_stat.is_memory_bound = perf < sys->peak_perf;
    LoggerFactory::get_logger("workload")
        ->debug("operation_intensity={}, perf={}, elapsed_time={} "
                "compute_utilization={} memory_utilization={} tensor_size={} "
                "num_ops={}",
                operational_intensity, perf, elapsed_time,
                op_stat.compute_utilization.value(),
                op_stat.memory_utilization.value(), tensor_size, num_ops);
}

void Workload::issue_comm(shared_ptr<Chakra::FeederV3::ETFeederNode> node) {
    if (node->is_cpu_op<bool>(false)) {
        throw std::runtime_error("Comm node should not be on CPU");
    }
    const auto node_type = node->type();
    if (node_type == ChakraNodeType::COMM_COLL_NODE) {
        this->issue_coll_comm(node);
    } else if (node_type == ChakraNodeType::COMM_SEND_NODE) {
        this->issue_send_comm(node);
    } else if (node_type == ChakraNodeType::COMM_RECV_NODE) {
        this->issue_recv_comm(node);
    } else {
        throw std::runtime_error("Unknown comm node type");
    }
}

void Workload::issue_coll_comm(
    shared_ptr<Chakra::FeederV3::ETFeederNode> node) {
    const bool has_involve_dims = node->has_attr("involve_dims");
    std::vector<bool> involved_dims;
    if (node->has_attr("involved_dim")) {
        const ChakraProtoMsg::AttributeProto& attr =
            node->get_attr_msg("involved_dim");

        // Ensure the attribute is of type bool_list before accessing
        if (attr.has_bool_list()) {
            const ChakraProtoMsg::BoolList& bool_list = attr.bool_list();

            // Traverse bool_list and add values to involved_dim
            for (int i = 0; i < bool_list.values_size(); ++i) {
                involved_dims.push_back(bool_list.values(i));
            }
        } else {
            cerr << "Expected bool_list in involved_dim but found another type."
                 << endl;
            exit(EXIT_FAILURE);
        }
    } else {
        // involved_dims does not exist in ETFeeder.
        // Assume involved_dims = [1,1,1,1,1] which we could simulate
        // 5-Dimension. Could use Process Group to build involved_dims later.
        // Once process group is implemented, you should get
        // that with node->pg_name()

        for (int i = 0; i < 4; i++) {
            involved_dims.push_back(true);
        }
    }

    CommunicatorGroup* comm_group = extract_comm_group(node);
    const auto comm_type =
        static_cast<ChakraCollectiveCommType>(node->comm_type<uint64_t>());
    const auto comm_size = node->comm_size<uint64_t>();
    // Record communication size for bandwidth calculation
    stats->get_operator_statistics(node->id()).comm_size = comm_size;
    // TODO: comm_tag? which is used to distinguish two different collective in
    // same pg
    const auto comm_priority = node->comm_priority<uint32_t>();  // default 0u

    // Track dimension usage
    num_using_dimension++;

    if (comm_type == ChakraCollectiveCommType::ALL_REDUCE) {
        DataSet* fp = sys->generate_all_reduce(comm_size, involved_dims,
                                               comm_group, comm_priority);
        collective_comm_node_id_map[fp->my_id] = node->id();
        collective_comm_wrapper_map[fp->my_id] = fp;
        fp->set_notifier(this, EventType::CollectiveCommunicationFinished);
    } else if (comm_type == ChakraCollectiveCommType::ALL_TO_ALL) {
        DataSet* fp = sys->generate_all_to_all(comm_size, involved_dims,
                                               comm_group, comm_priority);
        collective_comm_node_id_map[fp->my_id] = node->id();
        collective_comm_wrapper_map[fp->my_id] = fp;
        fp->set_notifier(this, EventType::CollectiveCommunicationFinished);
    } else if (comm_type == ChakraCollectiveCommType::ALL_GATHER) {
        DataSet* fp = sys->generate_all_gather(comm_size, involved_dims,
                                               comm_group, comm_priority);
        collective_comm_node_id_map[fp->my_id] = node->id();
        collective_comm_wrapper_map[fp->my_id] = fp;
        fp->set_notifier(this, EventType::CollectiveCommunicationFinished);
    } else if (comm_type == ChakraCollectiveCommType::REDUCE_SCATTER) {
        DataSet* fp = sys->generate_reduce_scatter(comm_size, involved_dims,
                                                   comm_group, comm_priority);
        collective_comm_node_id_map[fp->my_id] = node->id();
        collective_comm_wrapper_map[fp->my_id] = fp;
        fp->set_notifier(this, EventType::CollectiveCommunicationFinished);
    } else if (comm_type == ChakraCollectiveCommType::BROADCAST) {
        // TODO: implement broadcast, for now just replay
        uint64_t runtime = 1ul;
        if (node->runtime() != 0ul) {
            // chakra runtimes are in microseconds and we should convert it into
            // nanoseconds
            runtime = node->runtime() * 1000;
        }
        DataSet* fp = new DataSet(1);
        fp->set_notifier(this, EventType::CollectiveCommunicationFinished);
        collective_comm_node_id_map[fp->my_id] = node->id();
        collective_comm_wrapper_map[fp->my_id] = fp;
        sys->register_event(fp, EventType::General, nullptr,
                            // chakra runtimes are in microseconds and we
                            // should convert it into nanoseconds
                            runtime);
        fp->set_notifier(this, EventType::CollectiveCommunicationFinished);
    } else {
        throw std::runtime_error("Unsupported collective comm type");
    }
}

void Workload::issue_send_comm(
    shared_ptr<Chakra::FeederV3::ETFeederNode> node) {
    const auto src = node->comm_src<uint32_t>(this->sys->id);
    if (src != this->sys->id) {
        throw std::runtime_error("Send node should be issued by the sender");
    }
    const auto dst = node->comm_dst<uint32_t>();
    const auto size = node->comm_size<uint64_t>();
    // Record communication size for bandwidth calculation
    stats->get_operator_statistics(node->id()).comm_size = size;
    const auto tag = node->comm_tag<uint32_t>();
    
    // Check if this is EP P2P communication (uses flat EP bandwidth)
    bool is_ep_comm = false;
    if (node->has_attr("is_ep_comm")) {
        try {
            is_ep_comm = node->get_attr<bool>("is_ep_comm");
        } catch (...) {
            // Silently ignore if attribute extraction fails
        }
    }

    // Opt-out of per-layer permutation + packet spraying for this EP send.
    // MLSynth sets this flag on piggyback-decomposed sends, where (src, dst)
    // is already guaranteed to be a 1-hop neighbor pair in the expander and
    // applying the sim's permutation would re-map it to a non-neighbor pair.
    bool ep_direct_route = false;
    if (node->has_attr("ep_direct_route")) {
        try {
            ep_direct_route = node->get_attr<bool>("ep_direct_route");
        } catch (...) {
        }
    }

    // Track dimension usage
    num_using_dimension++;
    
    if (log_schedule_hot_path) {
        std::cout << "[P2P_SEND] sys[" << sys->id << "] node #" << node->id()
                  << " src=" << src << " dst=" << dst << " tag=" << tag
                  << " size=" << size << " is_ep=" << is_ep_comm
                  << " ep_direct=" << ep_direct_route
                  << " num_using_dim=" << num_using_dimension
                  << " at tick " << Sys::boostedTick() << std::endl;
    }

    sim_request snd_req;
    snd_req.srcRank = src;
    snd_req.dstRank = dst;
    snd_req.reqType = UINT8;
    snd_req.is_ep_comm = is_ep_comm;  // Pass EP flag for bandwidth selection
    snd_req.ep_direct_route = ep_direct_route;
    SendPacketEventHandlerData* sehd = new SendPacketEventHandlerData;
    sehd->callable = this;
    sehd->wlhd = new WorkloadLayerHandlerData;
    sehd->wlhd->node_id = node->id();
    sehd->event = EventType::PacketSent;
    sys->front_end_sim_send(0, Sys::dummy_data, size, UINT8, dst, tag, &snd_req,
                            Sys::FrontEndSendRecvType::NATIVE,
                            &Sys::handleEvent, sehd);
}

void Workload::issue_recv_comm(
    shared_ptr<Chakra::FeederV3::ETFeederNode> node) {
    const auto src = node->comm_src<uint32_t>();
    const auto dst = node->comm_dst<uint32_t>(this->sys->id);
    if (dst != this->sys->id) {
        throw std::runtime_error("Recv node should be issued by the receiver");
    }
    const auto size = node->comm_size<uint64_t>();
    // Record communication size for bandwidth calculation
    stats->get_operator_statistics(node->id()).comm_size = size;
    const auto tag = node->comm_tag<uint32_t>();
    
    // Check if this is EP P2P communication (uses flat EP bandwidth)
    bool is_ep_comm = false;
    if (node->has_attr("is_ep_comm")) {
        try {
            is_ep_comm = node->get_attr<bool>("is_ep_comm");
        } catch (...) {
            // Silently ignore if attribute extraction fails
        }
    }

    bool ep_direct_route = false;
    if (node->has_attr("ep_direct_route")) {
        try {
            ep_direct_route = node->get_attr<bool>("ep_direct_route");
        } catch (...) {
        }
    }

    // Track dimension usage
    num_using_dimension++;
    
    if (log_schedule_hot_path) {
        std::cout << "[P2P_RECV] sys[" << sys->id << "] node #" << node->id()
                  << " src=" << src << " dst=" << dst << " tag=" << tag
                  << " size=" << size << " is_ep=" << is_ep_comm
                  << " ep_direct=" << ep_direct_route
                  << " num_using_dim=" << num_using_dimension
                  << " at tick " << Sys::boostedTick() << std::endl;
    }

    sim_request rcv_req;
    rcv_req.is_ep_comm = is_ep_comm;  // Pass EP flag for bandwidth selection
    rcv_req.ep_direct_route = ep_direct_route;
    RecvPacketEventHandlerData* rcehd = new RecvPacketEventHandlerData;
    rcehd->wlhd = new WorkloadLayerHandlerData;
    rcehd->wlhd->node_id = node->id();
    rcehd->workload = this;
    rcehd->event = EventType::PacketReceived;
    sys->front_end_sim_recv(0, Sys::dummy_data, size, UINT8, src, tag, &rcv_req,
                            Sys::FrontEndSendRecvType::NATIVE,
                            &Sys::handleEvent, rcehd);
}

void Workload::skip_invalid(shared_ptr<Chakra::FeederV3::ETFeederNode> node) {
    const auto node_id = node->id();
    auto& dependancy_resolver = this->et_feeder->getDependancyResolver();
    dependancy_resolver.finish_node(node_id);
    auto logger = LoggerFactory::get_logger("workload");
    logger->debug("callback,sys->id={}, tick={}, node->id={}, "
                  "node->name={}, node->type={}",
                  sys->id, Sys::boostedTick(), node->id(), node->name(),
                  static_cast<uint64_t>(node->type()));
    hw_resource->release(node);
    stats->record_end(node, Sys::boostedTick());
    if (this->sys->track_local_mem) {
        this->local_mem_usage_tracker->recordEnd(node, Sys::boostedTick());
    }
}

void Workload::call(EventType event, CallData* data) {
    if (is_finished) {
        return;
    }

    // Handle reconfiguration completion callback
    if (event == EventType::ReconfigurationComplete) {
        reconfiguration_complete_callback(event, data);
        return;
    }

    if (event == EventType::CollectiveCommunicationFinished) {
        IntData* int_data = (IntData*)data;
        uint64_t coll_comm_id = int_data->data;

        hw_resource->tics_gpu_comms += int_data->execution_time;
        uint64_t node_id = collective_comm_node_id_map[coll_comm_id];
        shared_ptr<Chakra::FeederV3::ETFeederNode> node =
            et_feeder->lookupNode(node_id);

        if (sys->trace_enabled) {
            LoggerFactory::get_logger("workload")
                ->debug("callback,sys->id={}, tick={}, node->id={}, "
                        "node->name={}, node->type={}",
                        sys->id, Sys::boostedTick(), node->id(), node->name(),
                        static_cast<uint64_t>(node->type()));
        }

        hw_resource->release(node);
        stats->record_end(node, Sys::boostedTick());

        // Track dimension usage end for collective communications
        num_using_dimension--;
        dimension_last_used_time = sys->boostedTick();
        
        // Log collective completion for ALL sys
        if (log_schedule_hot_path) {
            std::cout << "[COLL_DONE] sys[" << sys->id << "] node #" << node_id
                      << " dim=" << node_dimension(node)
                      << " num_using_dim=" << num_using_dimension
                      << " at tick " << Sys::boostedTick() << std::endl;
        }

        // Calculate network bandwidth
        auto& op_stat = stats->get_operator_statistics(node_id);
        Tick execution_time = int_data->execution_time;
        if (execution_time > 0 && op_stat.comm_size.has_value()) {
            double bandwidth =
                static_cast<double>(op_stat.comm_size.value()) / execution_time;
            op_stat.network_bandwidth = bandwidth;
        }

        if (this->sys->track_local_mem) {
            this->local_mem_usage_tracker->recordEnd(node, Sys::boostedTick());
        }

        this->et_feeder->getDependancyResolver().finish_node(node_id);

        // Phase 2/3: Check for reconfig_after attribute (stage8a traces)
        // All nodes in a dimension sequence are marked with reconfig_after + count.
        // PP (dim=2): per-node reconfiguration, no barrier
        // Collective (dim=1,3): per-stage barrier
        // Skip if reconfiguration is disabled
        int my_stage = get_my_stage();
        if (reconfiguration_enabled && node->has_attr("reconfig_after")) {
            const auto& attr = node->get_attr_msg("reconfig_after");
            if (attr.has_int64_val()) {
                int encoded = attr.int64_val();
                int from_dim = encoded / 10;
                int to_dim = encoded % 10;
                // ALL transitions use stage barrier (PP no longer per-node)
                bool is_pp_transition = false;
                
                // Get expected count from attribute
                int expected_count = 1;  // Default if not specified
                if (node->has_attr("reconfig_after_count")) {
                    const auto& count_attr = node->get_attr_msg("reconfig_after_count");
                    if (count_attr.has_int64_val()) {
                        expected_count = count_attr.int64_val();
                    }
                }
                
                // ALWAYS increment count when marked node completes
                reconfig_after_completed_counts[encoded]++;
                int completed = reconfig_after_completed_counts[encoded];
                
                // Check if already reconfiguring (all dims use per-stage now)
                bool already_reconfiguring = stage_is_reconfiguring[my_stage];
                
                if (log_reconfiguration_hot_path) {
                    std::cout << "[RECONFIG_AFTER_CHECK] sys[" << sys->id << "] node #" << node_id
                              << " COLL " << from_dim << "->" << to_dim
                              << " count=" << completed << "/" << expected_count
                              << " num_using_dim=" << num_using_dimension
                              << " already_reconfig=" << already_reconfiguring
                              << std::endl;
                }
                
                // Only trigger reconfig when not already reconfiguring
                if (!already_reconfiguring && completed >= expected_count && num_using_dimension == 0) {
                    // All dims use stage barrier now
                    bool started = try_start_stage_reconfig(my_stage, encoded, false, node_id);
                    
                    if (started) {
                        // Reset count for next occurrence of this transition
                        reconfig_after_completed_counts[encoded] = 0;
                    }
                    // If not started, we're waiting for other ranks - count stays for retry
                }
            }
        }

        issue_dep_free_nodes();

        // The Dataset class provides statistics that should be used later to
        // dump more statistics in the workload layer
        delete collective_comm_wrapper_map[coll_comm_id];
        collective_comm_wrapper_map.erase(coll_comm_id);

    } else {
        if (data == nullptr) {
            issue_dep_free_nodes();
        } else {
            WorkloadLayerHandlerData* wlhd = (WorkloadLayerHandlerData*)data;
            shared_ptr<Chakra::FeederV3::ETFeederNode> node =
                et_feeder->lookupNode(wlhd->node_id);

            if (sys->trace_enabled) {
                LoggerFactory::get_logger("workload")
                    ->debug("callback,sys->id={}, tick={}, node->id={}, "
                            "node->name={}, node->type={}",
                            sys->id, Sys::boostedTick(), node->id(),
                            node->name(), static_cast<uint64_t>(node->type()));
            }
            
            if (log_schedule_hot_path) {
                std::cout << "[PP_COMPLETE] sys[" << sys->id << "] node #" << node->id()
                          << " event=" << (event == EventType::PacketSent ? "SENT" : "RECV")
                          << " num_using_dim=" << num_using_dimension
                          << " at tick " << Sys::boostedTick() << std::endl;
            }

            hw_resource->release(node);
            stats->record_end(node, Sys::boostedTick());

            // Track dimension usage end for point-to-point communications
            if (event == EventType::PacketSent || event == EventType::PacketReceived) {
                num_using_dimension--;
                dimension_last_used_time = sys->boostedTick();
            }

            // Calculate network bandwidth for point-to-point communications
            if (event == EventType::PacketSent ||
                event == EventType::PacketReceived) {
                auto& op_stat = stats->get_operator_statistics(wlhd->node_id);
                Tick execution_time =
                    stats->get_operator_statistics(wlhd->node_id).end_time -
                    stats->get_operator_statistics(wlhd->node_id).start_time;
                if (execution_time > 0 && op_stat.comm_size.has_value()) {
                    double bandwidth =
                        static_cast<double>(op_stat.comm_size.value()) /
                        execution_time;
                    op_stat.network_bandwidth = bandwidth;
                }
            }

            if (this->sys->track_local_mem) {
                this->local_mem_usage_tracker->recordEnd(node,
                                                         Sys::boostedTick());
            }

            this->et_feeder->getDependancyResolver().finish_node(wlhd->node_id);

            // Phase 2/3: Check for reconfig_after attribute (stage8a traces) for point-to-point
            // All nodes in a dimension sequence are marked with reconfig_after + count.
            // PP (dim=2): per-node reconfiguration, no barrier
            // Collective (dim=1,3): per-stage barrier
            // Skip if reconfiguration is disabled
            int my_stage_pp = get_my_stage();
            if (reconfiguration_enabled && node->has_attr("reconfig_after")) {
                const auto& attr = node->get_attr_msg("reconfig_after");
                if (attr.has_int64_val()) {
                    int encoded = attr.int64_val();
                    int from_dim = encoded / 10;
                    int to_dim = encoded % 10;
                    // ALL transitions use stage barrier (PP no longer per-node)
                    
                    // Get expected count from attribute
                    int expected_count = 1;  // Default if not specified
                    if (node->has_attr("reconfig_after_count")) {
                        const auto& count_attr = node->get_attr_msg("reconfig_after_count");
                        if (count_attr.has_int64_val()) {
                            expected_count = count_attr.int64_val();
                        }
                    }
                    
                    // ALWAYS increment count when marked node completes
                    reconfig_after_completed_counts[encoded]++;
                    int completed = reconfig_after_completed_counts[encoded];
                    
                    // Check if already reconfiguring (all dims use per-stage now)
                    bool already_reconfiguring = stage_is_reconfiguring[my_stage_pp];
                    
                    if (log_reconfiguration_hot_path) {
                        std::cout << "[RECONFIG_AFTER_CHECK] sys[" << sys->id << "] node #" << wlhd->node_id
                                  << " PP " << from_dim << "->" << to_dim
                                  << " count=" << completed << "/" << expected_count
                                  << " num_using_dim=" << num_using_dimension
                                  << " already_reconfig=" << already_reconfiguring
                                  << std::endl;
                    }
                    
                    // Only trigger reconfig when not already reconfiguring
                    if (!already_reconfiguring && completed >= expected_count && num_using_dimension == 0) {
                        // All dims use stage barrier now
                        bool started = try_start_stage_reconfig(my_stage_pp, encoded, false, wlhd->node_id);
                        
                        if (started) {
                            // Reset count for next occurrence of this transition
                            reconfig_after_completed_counts[encoded] = 0;
                        }
                        // If not started, we're waiting for other ranks - count stays for retry
                    }
                }
            }

            issue_dep_free_nodes();

            delete wlhd;
        }
    }

    const auto& dep_resolver = this->et_feeder->getDependancyResolver();
    if ((dep_resolver.get_dependancy_free_nodes().empty()) &&
        (dep_resolver.get_ongoing_nodes().empty()) &&
        (hw_resource->num_in_flight_cpu_ops == 0) &&
        (hw_resource->num_in_flight_gpu_comp_ops == 0) &&
        (hw_resource->num_in_flight_gpu_comm_ops == 0)) {
        report();
        sys->comm_NI->sim_notify_finished();
        is_finished = true;
    }
}

void Workload::reconfiguration_complete_callback(EventType event, CallData* data) {
    int my_stage = get_my_stage();
    auto logger = LoggerFactory::get_logger("workload");
    
    {
        std::lock_guard<std::mutex> lock(stage_mutex);
        
        // All dims now use per-stage state (PP no longer per-node)
        logger->info("RECONFIG_COMPLETE,sys[{}],{},{},{}", 
                     sys->id, Sys::boostedTick(), 
                     stage_current_dimension[my_stage], 
                     stage_target_dimension[my_stage]);
        Statistics::write_reconfig_event(Sys::boostedTick(), sys->id, "COMPLETE",
                                         stage_current_dimension[my_stage],
                                         stage_target_dimension[my_stage]);
        
        stage_current_dimension[my_stage] = stage_target_dimension[my_stage];
        stage_is_reconfiguring[my_stage] = false;
    }
    
    // Resume issuing nodes for this sys
    issue_dep_free_nodes();
}

void Workload::fire() {
    call(EventType::General, NULL);
}

void Workload::report() {
    Tick curr_tick = Sys::boostedTick();
    LoggerFactory::get_logger("workload")
        ->info("sys[{}] finished, {} cycles, exposed communication {} cycles.",
               sys->id, curr_tick, curr_tick - hw_resource->tics_gpu_ops);
    stats->post_processing();
    stats->report();
    
    // Emit DP/PP/TP bandwidth timeseries
    // Each sender logs both its own SEND and the peer's RECV bandwidth
    stats->dump_parallelism_bw_timeseries();
    
    if (this->sys->track_local_mem) {
        this->local_mem_usage_tracker->buildMemoryTrace();
        this->local_mem_usage_tracker->buildMemoryTimeline();
        this->local_mem_usage_tracker->dumpMemoryTrace(
            this->sys->local_mem_trace_filename);
        auto [peak_mem_usage, unit] =
            this->local_mem_usage_tracker->getPeakMemUsageFormatted();
        auto logger = LoggerFactory::get_logger("workload");
        logger->info("sys[{}] peak memory usage: {:.2f} {}", sys->id,
                     peak_mem_usage, unit);
        this->local_mem_usage_tracker.reset();
    }
}

CommunicatorGroup* Workload::extract_comm_group(
    std::shared_ptr<Chakra::ETFeederNode> node) {
    std::string comm_group_name = node->pg_name<std::string>("");
    if (comm_group_name == "") {
        // No communicator group is specified for this communication ET node.
        return nullptr;
    }

    int comm_group_id = std::stoi(comm_group_name);
    if (comm_groups.find(comm_group_id) == comm_groups.end()) {
        LoggerFactory::get_logger("workload")
            ->critical(
                "For rank {} ET node {}, communicator group {} not found",
                sys->id, node->id(), comm_group_id);
        exit(EXIT_FAILURE);
    }
    return comm_groups[comm_group_id];
}
