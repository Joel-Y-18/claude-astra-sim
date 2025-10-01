/******************************************************************************
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*******************************************************************************/

#include "astra-sim/workload/Workload.hh"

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
#include <set>
#include <map>

using namespace std;
using namespace AstraSim;
using namespace Chakra::FeederV3;
using json = nlohmann::json;

typedef ChakraProtoMsg::NodeType ChakraNodeType;
typedef ChakraProtoMsg::CollectiveCommType ChakraCollectiveCommType;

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
    this->comm_groups.clear();
    // TODO: parametrize the number of available hardware resources
    this->hw_resource = new HardwareResource(1, sys->id);
    this->local_mem_usage_tracker =
        std::make_unique<LocalMemUsageTracker>(sys->id);
    this->sys = sys;
    initialize_comm_groups(comm_group_filename);
    this->stats = new Statistics(this);
    this->is_finished = false;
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
        
        // Log process group membership with coordinates
        if (sys->id == 0) {
            auto logger = LoggerFactory::get_logger("workload");
            logger->info("[PG_INIT_FILE] Process Group {} from file: {} nodes",
                        comm_group_id, involved_NPUs.size());
            
            if (sys->physical_dims.size() >= 2 && involved_NPUs.size() <= 16) {
                logger->info("  Members by coordinates:");
                for (int npu : involved_NPUs) {
                    std::vector<int> coords;
                    int temp_id = npu;
                    
                    // Calculate coordinates in each dimension
                    for (int dim = sys->physical_dims.size() - 1; dim >= 0; dim--) {
                        coords.insert(coords.begin(), temp_id % sys->physical_dims[dim]);
                        temp_id = temp_id / sys->physical_dims[dim];
                    }
                    
                    std::string coord_str = "";
                    for (size_t i = 0; i < coords.size(); i++) {
                        if (i > 0) coord_str += ",";
                        coord_str += std::to_string(coords[i]);
                    }
                    logger->info("    Node {}: [{}]", npu, coord_str);
                }
            } else {
                std::string npu_list = "";
                for (size_t i = 0; i < involved_NPUs.size(); i++) {
                    npu_list += std::to_string(involved_NPUs[i]);
                    if (i < involved_NPUs.size() - 1) npu_list += ", ";
                }
                logger->info("  Members: [{}]", npu_list);
            }
        }
    }
}

void Workload::issue_pytorch_pg_metadata(
    std::shared_ptr<Chakra::FeederV3::ETFeederNode> node) {
    // Always log that we entered this function
    if (sys->id == 0) {
        auto logger = LoggerFactory::get_logger("workload");
        logger->info("[PG_METADATA_ENTRY] Entering issue_pytorch_pg_metadata for node #{}", node->id());
    }
    
    // For read comm groups from torch, might overwrite previous.
    std::string pg_info = node->get_inputs_values();
    
    if (sys->id == 0) {
        auto logger = LoggerFactory::get_logger("workload");
        logger->info("[PG_METADATA] Retrieved pg_info, size={}", pg_info.size());
        if (!pg_info.empty() && pg_info.size() < 500) {
            logger->info("[PG_METADATA] Content: '{}'", pg_info);
        }
    }
    
    if (pg_info.empty()) {
        if (sys->id == 0) {
            auto logger = LoggerFactory::get_logger("workload");
            logger->info("[PG_METADATA] pg_info is empty, returning");
        }
        return;
    }
    pg_info = pg_info.substr(2, pg_info.size() - 4);

    try {
        if (sys->id == 0) {
            auto logger = LoggerFactory::get_logger("workload");
            logger->info("[PG_METADATA] About to parse JSON");
        }
        
        json valuesRoot = json::parse(pg_info);
        
        if (sys->id == 0) {
            auto logger = LoggerFactory::get_logger("workload");
            logger->info("[PG_METADATA] JSON parsed successfully, {} items", valuesRoot.size());
        }

        for (const auto& item : valuesRoot) {
            std::string pgName = item.at("pg_name").get<std::string>();
            std::vector<int> involved_NPUs =
                item.at("ranks").get<std::vector<int>>();
            
            if (sys->id == 0) {
                auto logger = LoggerFactory::get_logger("workload");
                logger->info("[PG_METADATA] Processing PG '{}' with {} ranks", pgName, involved_NPUs.size());
            }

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
            
            // Log process group membership
            if (sys->id == 0) {
                auto logger = LoggerFactory::get_logger("workload");
                std::string npu_list = "";
                int sample_count = std::min(16, (int)involved_NPUs.size());
                for (int i = 0; i < sample_count; i++) {
                    npu_list += std::to_string(involved_NPUs[i]);
                    if (i < sample_count - 1) npu_list += ", ";
                }
                if (involved_NPUs.size() > 16) {
                    npu_list += "... (" + std::to_string(involved_NPUs.size()) + " total)";
                }
                
                logger->info("[PG_INIT_PYTORCH] PG {} (name: {}): {} nodes", 
                            pgNameInt, pgName, involved_NPUs.size());
                
                // Show full membership with coordinates
                if (sys->physical_dims.size() >= 2 && involved_NPUs.size() <= 16) {
                    logger->info("  Members by coordinates:");
                    for (int npu : involved_NPUs) {
                        std::vector<int> coords;
                        int temp_id = npu;
                        
                        // Calculate coordinates in each dimension
                        for (int dim = sys->physical_dims.size() - 1; dim >= 0; dim--) {
                            coords.insert(coords.begin(), temp_id % sys->physical_dims[dim]);
                            temp_id = temp_id / sys->physical_dims[dim];
                        }
                        
                        std::string coord_str = "";
                        for (size_t i = 0; i < coords.size(); i++) {
                            if (i > 0) coord_str += ",";
                            coord_str += std::to_string(coords[i]);
                        }
                        logger->info("    Node {}: [{}]", npu, coord_str);
                    }
                } else {
                    logger->info("  Members: [{}]", npu_list);
                }
            }
        }
    } catch (const std::exception& e) {
        if (sys->id == 0) {
            auto logger = LoggerFactory::get_logger("workload");
            logger->error("[PG_METADATA] Error parsing or processing JSON: {}", e.what());
            logger->error("[PG_METADATA] pg_info content (first 200 chars): '{}'", 
                         pg_info.size() > 200 ? pg_info.substr(0, 200) + "..." : pg_info);
        }
        // Don't exit, just skip this metadata node
    }
    
    // Log final status
    if (sys->id == 0) {
        auto logger = LoggerFactory::get_logger("workload");
        logger->info("[PG_METADATA] Exiting issue_pytorch_pg_metadata, comm_groups size now: {}", 
                     comm_groups.size());
    }
}

void Workload::issue_dep_free_nodes() {
    // Print process groups summary on first call
    static bool first_call = true;
    
    if (first_call && sys->id == 0) {
        first_call = false;
        auto logger = LoggerFactory::get_logger("workload");
        logger->info("\n========== PROCESS GROUP SUMMARY AT SIMULATION START ==========");
        
        // Show the physical topology dimensions
        logger->info("Physical Topology Dimensions: {} dimensions", sys->physical_dims.size());
        std::string topo_str = "";
        int total = 1;
        for (size_t i = 0; i < sys->physical_dims.size(); i++) {
            if (!topo_str.empty()) topo_str += " x ";
            topo_str += std::to_string(sys->physical_dims[i]);
            total *= sys->physical_dims[i];
        }
        logger->info("  Shape: {} = {} nodes total", topo_str, total);
        
        // Show how nodes map to dimensions
        logger->info("\nNode ID to Dimension Mapping:");
        logger->info("Formula: node_id = d0*(dim1_size*dim2_size*...) + d1*(dim2_size*dim3_size*...) + ... + d(n-1)");
        
        // Show all nodes for small topologies
        int nodes_to_show = (total <= 32) ? total : 16;
        for (int node_id = 0; node_id < nodes_to_show; node_id++) {
            std::vector<int> coords;
            int temp_id = node_id;
            
            // Calculate coordinates in each dimension (rightmost dimension varies fastest)
            for (int dim = sys->physical_dims.size() - 1; dim >= 0; dim--) {
                coords.insert(coords.begin(), temp_id % sys->physical_dims[dim]);
                temp_id = temp_id / sys->physical_dims[dim];
            }
            
            std::string coord_str = "";
            for (size_t i = 0; i < coords.size(); i++) {
                if (i > 0) coord_str += ",";
                coord_str += std::to_string(coords[i]);
            }
            
            if (node_id < 10) {
                logger->info("  Node  {}: [{}]", node_id, coord_str);
            } else {
                logger->info("  Node {}: [{}]", node_id, coord_str);
            }
        }
        if (total > nodes_to_show) {
            logger->info("  ... ({} nodes total)", total);
        }
        
        logger->info("\nDimension Semantics:");
        logger->info("  Dimensions are indexed 0 to {} but their meaning (DP/PP/TP) depends on:", 
                    sys->physical_dims.size() - 1);
        logger->info("  - The trace generator's convention");
        logger->info("  - The 'involved_dim' attribute in each communication");
        logger->info("  - Process group membership patterns");
        
        if (comm_groups.empty()) {
            logger->info("\nNo explicit process groups defined at start");
            logger->info("Process groups will be created from trace metadata");
        } else {
            logger->info("\n{} process groups already defined at start:", comm_groups.size());
            for (const auto& pair : comm_groups) {
                int pg_id = pair.first;
                CommunicatorGroup* group = pair.second;
                logger->info("  PG {}: {} nodes", pg_id, group->involved_NPUs.size());
                
                // Show members for each group
                if (group->involved_NPUs.size() <= 16) {
                    logger->info("    Members by coordinates:");
                    for (int npu : group->involved_NPUs) {
                        std::vector<int> coords;
                        int temp_id = npu;
                        
                        // Calculate coordinates in each dimension
                        for (int dim = sys->physical_dims.size() - 1; dim >= 0; dim--) {
                            coords.insert(coords.begin(), temp_id % sys->physical_dims[dim]);
                            temp_id = temp_id / sys->physical_dims[dim];
                        }
                        
                        std::string coord_str = "";
                        for (size_t i = 0; i < coords.size(); i++) {
                            if (i > 0) coord_str += ",";
                            coord_str += std::to_string(coords[i]);
                        }
                        logger->info("      Node {}: [{}]", npu, coord_str);
                    }
                }
            }
        }
        logger->info("================================================================\n");
    }
    
    // Initialize total nodes count if not done
    if (progress_total_nodes == 0) {
        progress_total_nodes = static_cast<uint64_t>(this->et_feeder->total_nodes());
        if (progress_total_nodes == 0) progress_total_nodes = 1ULL;
    }
    
    // FAST SAMPLING: Just sample some communication nodes for analysis, then skip to end
    if (sys->no_comm) {
        static bool sampling_done = false;
        static int sampled_comms = 0;
        static int sampled_p2p = 0;
        static std::map<std::string, std::map<std::string, int>> pg_stats;
        static std::map<std::string, std::set<std::string>> pg_dims_patterns;  // Track dimension patterns per PG
        
        if (!sampling_done && sys->id == 0) {
            // Check EVERY node to find ALL communication nodes
            auto logger = LoggerFactory::get_logger("workload");
            logger->info("COMPREHENSIVE SCAN: Checking EVERY node ({} total)", progress_total_nodes);
            
            // Track node types to understand distribution
            int comp_nodes_seen = 0;
            int other_nodes_seen = 0;
            int metadata_nodes_seen = 0;
            
            // Check EVERY single node until the end
            for (uint64_t node_id = 0; node_id < progress_total_nodes; node_id++) {
                std::shared_ptr<ETFeederNode> node = et_feeder->lookupNode(node_id);
                if (node) {
                    // Track what types we're seeing
                    if (node->type() == ChakraNodeType::COMP_NODE) {
                        comp_nodes_seen++;
                    } else if (node->type() == ChakraNodeType::METADATA_NODE) {
                        metadata_nodes_seen++;
                        logger->info("[SCAN] Found METADATA_NODE at #{}", node_id);
                        // Try to see what's in it
                        std::string pg_info = node->get_inputs_values();
                        if (!pg_info.empty()) {
                            logger->info("[SCAN] Metadata node has content of size {}", pg_info.size());
                        }
                    } else if (node->type() == ChakraNodeType::COMM_COLL_NODE) {
                        sampled_comms++;
                        
                        // Extract group info directly
                        std::string pg_name = node->pg_name<std::string>("");
                        auto comm_type = static_cast<ChakraCollectiveCommType>(node->comm_type<uint64_t>());
                        auto comm_size = node->comm_size<uint64_t>();
                        
                        std::string comm_type_str;
                        switch(comm_type) {
                            case ChakraCollectiveCommType::ALL_REDUCE: comm_type_str = "ALL_REDUCE"; break;
                            case ChakraCollectiveCommType::ALL_TO_ALL: comm_type_str = "ALL_TO_ALL"; break;
                            case ChakraCollectiveCommType::ALL_GATHER: comm_type_str = "ALL_GATHER"; break;
                            case ChakraCollectiveCommType::REDUCE_SCATTER: comm_type_str = "REDUCE_SCATTER"; break;
                            case ChakraCollectiveCommType::BROADCAST: comm_type_str = "BROADCAST"; break;
                            default: comm_type_str = "UNKNOWN";
                        }
                        
                // Track statistics
                pg_stats[pg_name][comm_type_str]++;
                
                // Log every communication with its PG
                logger->info("[COMM_SCAN] Node #{}, PG='{}', Type={}, Size={}", 
                            node_id, pg_name, comm_type_str, comm_size);
                
                // Extract involved dimensions if available
                std::string dims_str = "";
                std::string dims_pattern = "";
                std::string likely_parallelism = "";
                if (node->has_attr("involved_dim")) {
                    const ChakraProtoMsg::AttributeProto& attr = node->get_attr_msg("involved_dim");
                    if (attr.has_bool_list()) {
                        const ChakraProtoMsg::BoolList& bool_list = attr.bool_list();
                        dims_str = "InvolvedDims[";
                        int involved_count = 0;
                        for (int i = 0; i < bool_list.values_size(); ++i) {
                            if (bool_list.values(i)) {
                                if (!dims_pattern.empty()) dims_pattern += ",";
                                dims_pattern += std::to_string(i);
                                dims_str += std::to_string(i) + ",";
                                involved_count++;
                            }
                        }
                        if (dims_str.back() == ',') dims_str.pop_back();
                        dims_str += "]";
                        
                        // Just show which dimension is communicating
                        if (involved_count == 1) {
                            likely_parallelism = " (communicating within dim" + dims_pattern + ")";
                        }
                        
                        // Track dimension patterns for this PG
                        if (!dims_pattern.empty()) {
                            pg_dims_patterns[pg_name].insert(dims_pattern);
                        }
                    }
                }
                
                // Log EVERY communication node
                logger->info("[COMM] Node #{}, PG={}, Type={}, Size={} {}{}", 
                            node_id, pg_name, comm_type_str, comm_size, dims_str, likely_parallelism);
                        
                    } else if (node->type() == ChakraNodeType::COMM_SEND_NODE) {
                        sampled_p2p++;
                        // Check if attributes exist before accessing
                        try {
                            auto src = node->comm_src<uint32_t>(0);
                            auto dst = node->comm_dst<uint32_t>();
                            auto size = node->comm_size<uint64_t>();
                            logger->info("[P2P_SEND] Node #{}, Src={}, Dst={}, Size={}", 
                                        node_id, src, dst, size);
                        } catch (...) {
                            logger->info("[P2P_SEND] Node #{} (attributes missing)", node_id);
                        }
                    } else if (node->type() == ChakraNodeType::COMM_RECV_NODE) {
                        sampled_p2p++;
                        try {
                            auto src = node->comm_src<uint32_t>();
                            auto dst = node->comm_dst<uint32_t>(0);
                            auto size = node->comm_size<uint64_t>();
                            logger->info("[P2P_RECV] Node #{}, Src={}, Dst={}, Size={}", 
                                        node_id, src, dst, size);
                        } catch (...) {
                            logger->info("[P2P_RECV] Node #{} (attributes missing)", node_id);
                        }
                    } else {
                        other_nodes_seen++;
                    }
                }
                
                // Progress indicator every 50k nodes checked (since we're checking many more)
                if (node_id % 50000 == 0) {
                    logger->info("  Progress: Checked up to node {} / {}, found {} comm nodes so far", 
                                node_id, progress_total_nodes, sampled_comms + sampled_p2p);
                }
            }
            
            // Print summary statistics
            logger->info("SCAN COMPLETE: Found {} collective and {} P2P nodes", sampled_comms, sampled_p2p);
            logger->info("  Also saw {} COMP nodes, {} METADATA nodes, and {} other nodes during scan", 
                        comp_nodes_seen, metadata_nodes_seen, other_nodes_seen);
            
            // Show which process groups exist and their membership
            logger->info("\n=== EXISTING PROCESS GROUPS (total: {}) ===", comm_groups.size());
            for (const auto& pair : comm_groups) {
                int pg_id = pair.first;
                CommunicatorGroup* group = pair.second;
                logger->info("Process Group {}: {} nodes", pg_id, group->involved_NPUs.size());
                
                // Show members
                if (group->involved_NPUs.size() <= 16) {
                    std::string member_list = "";
                    for (size_t i = 0; i < group->involved_NPUs.size(); i++) {
                        if (i > 0) member_list += ", ";
                        member_list += std::to_string(group->involved_NPUs[i]);
                    }
                    logger->info("  Members: [{}]", member_list);
                    
                    // Show coordinates
                    logger->info("  Coordinates:");
                    for (int npu : group->involved_NPUs) {
                        std::vector<int> coords;
                        int temp_id = npu;
                        
                        // Calculate coordinates in each dimension
                        for (int dim = sys->physical_dims.size() - 1; dim >= 0; dim--) {
                            coords.insert(coords.begin(), temp_id % sys->physical_dims[dim]);
                            temp_id = temp_id / sys->physical_dims[dim];
                        }
                        
                        std::string coord_str = "";
                        for (size_t i = 0; i < coords.size(); i++) {
                            if (i > 0) coord_str += ",";
                            coord_str += std::to_string(coords[i]);
                        }
                        logger->info("    Node {}: [{}]", npu, coord_str);
                    }
                } else {
                    // For large groups, just show first and last few
                    std::string sample = "";
                    for (size_t i = 0; i < 3 && i < group->involved_NPUs.size(); i++) {
                        if (i > 0) sample += ", ";
                        sample += std::to_string(group->involved_NPUs[i]);
                    }
                    if (group->involved_NPUs.size() > 6) sample += ", ...";
                    for (size_t i = std::max((size_t)3, group->involved_NPUs.size() - 3); i < group->involved_NPUs.size(); i++) {
                        sample += ", " + std::to_string(group->involved_NPUs[i]);
                    }
                    logger->info("  Members: [{}]", sample);
                }
            }
            
            logger->info("\n=== PROCESS GROUP STATISTICS ===");
            for (const auto& pg_pair : pg_stats) {
                const std::string& pg_id = pg_pair.first;
                const auto& comm_counts = pg_pair.second;
                
                int total = 0;
                for (const auto& comm_pair : comm_counts) {
                    total += comm_pair.second;
                }
                
                logger->info("Process Group '{}': {} total operations", pg_id.empty() ? "(none)" : pg_id, total);
                for (const auto& comm_pair : comm_counts) {
                    logger->info("  {}: {} times ({:.1f}%)", 
                                comm_pair.first, comm_pair.second, 
                                (comm_pair.second * 100.0) / total);
                }
            }
            
            // Identify likely parallelism dimensions
            logger->info("\n=== PARALLELISM ANALYSIS ===");
            
            // First, analyze based on involved dimensions if available
            if (!pg_dims_patterns.empty()) {
                logger->info("Based on Involved Dimensions:");
                for (const auto& pg_pair : pg_dims_patterns) {
                    const std::string& pg_id = pg_pair.first;
                    const auto& dim_patterns = pg_pair.second;
                    
                    std::string patterns_str = "";
                    for (const auto& pattern : dim_patterns) {
                        if (!patterns_str.empty()) patterns_str += ", ";
                        patterns_str += "dim" + pattern;
                    }
                    
                    logger->info("  PG '{}': Communicates along dimensions: {}", pg_id, patterns_str);
                }
                logger->info("");
            }
            
            // Explain what the dimension patterns mean
            logger->info("\nDimension Pattern Analysis:");
            for (size_t i = 0; i < sys->physical_dims.size() && i < 4; i++) {
                logger->info("  - Communications with ONLY dim {} involved: nodes with same coordinates in other dimensions communicate", i);
            }
            
            // Then analyze based on communication patterns
            logger->info("\nBased on Communication Patterns:");
            for (const auto& pg_pair : pg_stats) {
                const std::string& pg_id = pg_pair.first;
                const auto& comm_counts = pg_pair.second;
                
                int all_reduce = 0, all_gather = 0, reduce_scatter = 0, all_to_all = 0;
                for (const auto& comm : comm_counts) {
                    if (comm.first == "ALL_REDUCE") all_reduce = comm.second;
                    else if (comm.first == "ALL_GATHER") all_gather = comm.second;
                    else if (comm.first == "REDUCE_SCATTER") reduce_scatter = comm.second;
                    else if (comm.first == "ALL_TO_ALL") all_to_all = comm.second;
                }
                
                if (all_reduce > 0 || all_gather > 0 || reduce_scatter > 0 || all_to_all > 0) {
                    logger->info("  PG '{}': AR:{}, AG:{}, RS:{}, A2A:{}", 
                                pg_id, all_reduce, all_gather, reduce_scatter, all_to_all);
                }
            }
            
            sampling_done = true;
        }
        
        // After sampling, jump straight to completion
        progress_issued_counter = progress_total_nodes;
        is_finished = true;
        report();
        return;
    }
    
    auto& dependancy_resolver = this->et_feeder->getDependancyResolver();
    auto dependancy_free_nodes =
        dependancy_resolver.get_dependancy_free_nodes();
    std::set<uint64_t> dependancy_free_nodes_set;
    for (const auto node_id : dependancy_free_nodes) {
        dependancy_free_nodes_set.insert(node_id);
    }
    if (progress_total_nodes == 0) {
        progress_total_nodes = static_cast<uint64_t>(this->et_feeder->total_nodes());
        if (progress_total_nodes == 0) progress_total_nodes = 1ULL;
    }
    for (const auto node_id : dependancy_free_nodes_set) {
        std::shared_ptr<ETFeederNode> node = et_feeder->lookupNode(node_id);
        if (hw_resource->is_available(node)) {
            issue(node);
            if ((++progress_issued_counter % 50000) == 0 && sys->id == 0) {
                auto logger = LoggerFactory::get_logger("workload");
                logger->info("issue node");
            }
            if ((progress_issued_counter % 10000) == 0) {
                auto logger = LoggerFactory::get_logger("workload");
                logger->info("progress: issued {} nodes (out of ~{}), sys[{}]",
                             progress_issued_counter, progress_total_nodes, sys->id);
            }
        }
    }
}

void Workload::issue(shared_ptr<Chakra::FeederV3::ETFeederNode> node) {
    // Track PG creation from metadata
    static bool pg_metadata_seen = false;
    static int metadata_count = 0;
    
    // Check if this is a metadata node for process groups
    if (node->type() == ChakraNodeType::METADATA_NODE) {
        metadata_count++;
        if (sys->id == 0) {
            auto logger = LoggerFactory::get_logger("workload");
            logger->info("\n[METADATA] Processing metadata node #{}, count={}", node->id(), metadata_count);
            
            // Try to extract the metadata content to see what's in it
            std::string pg_info = node->get_inputs_values();
            if (!pg_info.empty()) {
                logger->info("[METADATA] Contains PG info, creating process groups...");
                // This will call issue_pytorch_pg_metadata below
            } else {
                logger->info("[METADATA] No PG info in this metadata node");
            }
        }
    }
    
    auto logger = LoggerFactory::get_logger("workload");
    // Per-node debug print disabled; cadence-based prints handled in issue_dep_free_nodes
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
    // Special case: Always process metadata nodes properly even in replay_only mode
    if (node->type() == ChakraNodeType::METADATA_NODE) {
        issue_metadata(node);
    } else if (sys->replay_only) {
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
    if (sys->id == 0) {
        auto logger = LoggerFactory::get_logger("workload");
        logger->info("[ISSUE_METADATA] Entering issue_metadata for node #{}", node->id());
    }
    
    // TODO: someway to identify this metadata node is a pytorch pg node
    if (true) {
        if (sys->id == 0) {
            auto logger = LoggerFactory::get_logger("workload");
            logger->info("[ISSUE_METADATA] About to call issue_pytorch_pg_metadata");
        }
        issue_pytorch_pg_metadata(node);
        if (sys->id == 0) {
            auto logger = LoggerFactory::get_logger("workload");
            logger->info("[ISSUE_METADATA] Returned from issue_pytorch_pg_metadata");
        }
    } else {
        throw std::runtime_error("Unknown metadata node type");
    }
    this->skip_invalid(node);  // for proper dependancy resolving
}

void Workload::issue_replay(shared_ptr<Chakra::FeederV3::ETFeederNode> node) {
    {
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
}

void Workload::issue_remote_mem(
    shared_ptr<Chakra::FeederV3::ETFeederNode> node) {
    {
        WorkloadLayerHandlerData* wlhd = new WorkloadLayerHandlerData;
        wlhd->sys_id = sys->id;
        wlhd->workload = this;
        wlhd->node_id = node->id();
        sys->remote_mem->issue(node->tensor_size(), wlhd);
    }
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

    // Debug: log what we're trying to extract (remove no_comm check for early nodes)
    if (sys->id == 0) {
        std::string pg_name = node->pg_name<std::string>("");
        auto logger = LoggerFactory::get_logger("workload");
        if (node->id() < 10) {  // Only log first few to avoid spam
            logger->info("[DEBUG_PG] About to extract comm_group for node #{}, pg_name='{}'", 
                        node->id(), pg_name);
        }
    }
    
    CommunicatorGroup* comm_group = extract_comm_group(node);
    
    if (sys->id == 0) {
        auto logger = LoggerFactory::get_logger("workload");
        if (node->id() < 10) {  // Only log first few to avoid spam
            logger->info("[DEBUG_PG] extract_comm_group returned {}", 
                        comm_group ? "non-null" : "nullptr");
        }
    }
    const auto comm_type =
        static_cast<ChakraCollectiveCommType>(node->comm_type<uint64_t>());
    const auto comm_size = node->comm_size<uint64_t>();
    // Record communication size for bandwidth calculation
    stats->get_operator_statistics(node->id()).comm_size = comm_size;
    // TODO: comm_tag? which is used to distinguish two different collective in
    // same pg
    const auto comm_priority = node->comm_priority<uint32_t>();  // default 0u

    // Log communication details for parallelism analysis
    if (sys->id == 0) {  // Only log for the first node
        static std::map<int, std::map<std::string, int>> comm_group_stats;
        static int total_comms = 0;
        static bool fast_mode_after_analysis = false;
        
        int group_id = -1;
        std::string group_str = "none";
        if (comm_group != nullptr) {
            // Find the group ID by searching through comm_groups map
            for (const auto& pair : comm_groups) {
                if (pair.second == comm_group) {
                    group_id = pair.first;
                    group_str = std::to_string(group_id);
                    break;
                }
            }
        } else {
            // Try to get group ID from node's pg_name
            std::string pg_name = node->pg_name<std::string>("");
            if (!pg_name.empty()) {
                try {
                    group_id = std::stoi(pg_name);
                    group_str = pg_name;
                } catch (...) {
                    // Keep as "none"
                }
            }
        }
        
        std::string comm_type_str;
        switch(comm_type) {
            case ChakraCollectiveCommType::ALL_REDUCE: comm_type_str = "ALL_REDUCE"; break;
            case ChakraCollectiveCommType::ALL_TO_ALL: comm_type_str = "ALL_TO_ALL"; break;
            case ChakraCollectiveCommType::ALL_GATHER: comm_type_str = "ALL_GATHER"; break;
            case ChakraCollectiveCommType::REDUCE_SCATTER: comm_type_str = "REDUCE_SCATTER"; break;
            case ChakraCollectiveCommType::BROADCAST: comm_type_str = "BROADCAST"; break;
            default: comm_type_str = "UNKNOWN";
        }
        
        // Track statistics
        comm_group_stats[group_id][comm_type_str]++;
        total_comms++;
        
        // Log first 500 communications in detail for better analysis
        if (total_comms <= 500) {
            auto logger = LoggerFactory::get_logger("workload");
            logger->info("[COMM_ANALYSIS] Node #{}, Group={}, Type={}, Size={}, InvolvedDims=[{},{},{},{}], PGName={}",
                        node->id(), group_str, comm_type_str, comm_size,
                        involved_dims.size() > 0 ? involved_dims[0] : false,
                        involved_dims.size() > 1 ? involved_dims[1] : false,
                        involved_dims.size() > 2 ? involved_dims[2] : false,
                        involved_dims.size() > 3 ? involved_dims[3] : false,
                        node->pg_name<std::string>(""));
        }
        
        // Print summary every 1000 communications
        if (total_comms % 1000 == 0 || total_comms == 100 || total_comms == 500) {
            auto logger = LoggerFactory::get_logger("workload");
            logger->info("[COMM_SUMMARY] After {} communications:", total_comms);
            for (const auto& group_pair : comm_group_stats) {
                int gid = group_pair.first;
                const auto& type_counts = group_pair.second;
                for (const auto& type_pair : type_counts) {
                    logger->info("  Group {}: {} -> {} times", gid, type_pair.first, type_pair.second);
                }
            }
        }
        
        // After collecting enough samples, suggest entering fast mode
        if (total_comms == 2000 && !fast_mode_after_analysis) {
            fast_mode_after_analysis = true;
            auto logger = LoggerFactory::get_logger("workload");
            logger->info("[COMM_ANALYSIS] Collected sufficient samples. Analysis complete!");
            logger->info("[COMM_ANALYSIS] You can now stop the simulation or let it continue.");
        }
    }
    
    if (sys->no_comm) {
        // Still skip actual communication in no-comm mode
        return;
    }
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
    
    // Log P2P communication for analysis
    if (sys->id == 0) {
        static int p2p_count = 0;
        static std::map<std::pair<int,int>, int> p2p_patterns;  // (src,dst) -> count
        p2p_count++;
        p2p_patterns[std::make_pair(src, dst)]++;
        
        if (p2p_count <= 50) {  // Log first 50 P2P communications
            auto logger = LoggerFactory::get_logger("workload");
            logger->info("[P2P_ANALYSIS] SEND Node #{}, Src={}, Dst={}, Size={}, Tag={}",
                        node->id(), src, dst, size, tag);
        }
        
        // Print P2P pattern summary every 500 P2P ops
        if (p2p_count % 500 == 0) {
            auto logger = LoggerFactory::get_logger("workload");
            logger->info("[P2P_SUMMARY] After {} P2P sends:", p2p_count);
            for (const auto& pattern : p2p_patterns) {
                if (pattern.second > 10) {  // Only show frequent patterns
                    logger->info("  Src {} -> Dst {}: {} times", 
                                pattern.first.first, pattern.first.second, pattern.second);
                }
            }
        }
    }
    
    if (sys->no_comm) {
        return;  // Skip actual communication
    }


    sim_request snd_req;
    snd_req.srcRank = src;
    snd_req.dstRank = dst;
    snd_req.reqType = UINT8;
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
    
    // Log P2P communication for analysis
    if (sys->id == 0) {
        static int p2p_recv_count = 0;
        p2p_recv_count++;
        if (p2p_recv_count <= 50) {  // Log first 50 P2P receives
            auto logger = LoggerFactory::get_logger("workload");
            logger->info("[P2P_ANALYSIS] RECV Node #{}, Src={}, Dst={}, Size={}, Tag={}",
                        node->id(), src, dst, size, tag);
        }
    }
    
    if (sys->no_comm) {
        return;  // Skip actual communication
    }


    sim_request rcv_req;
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

            hw_resource->release(node);
            stats->record_end(node, Sys::boostedTick());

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
  // Emit DP/PP/TP bandwidth timeseries to the log (per system)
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
    
    // Debug logging (always log first few)
    if (sys->id == 0) {
        static int extract_count = 0;
        extract_count++;
        if (extract_count <= 10) {  // Log first 10 calls
            auto logger = LoggerFactory::get_logger("workload");
            logger->info("[EXTRACT_PG] Call #{}, Node #{}: pg_name='{}', comm_groups.size()={}", 
                        extract_count, node->id(), comm_group_name, comm_groups.size());
        }
    }
    
    if (comm_group_name == "") {
        // No communicator group is specified for this communication ET node.
        if (sys->id == 0 && sys->no_comm) {
            auto logger = LoggerFactory::get_logger("workload");
            logger->info("[EXTRACT_PG] Returning nullptr because pg_name is empty");
        }
        return nullptr;
    }

    int comm_group_id = std::stoi(comm_group_name);
    
    if (sys->id == 0 && sys->no_comm) {
        auto logger = LoggerFactory::get_logger("workload");
        logger->info("[EXTRACT_PG] Looking for PG {} in comm_groups map", comm_group_id);
    }
    
    if (comm_groups.find(comm_group_id) == comm_groups.end()) {
        // PG not found - log available PGs and fail
        auto logger = LoggerFactory::get_logger("workload");
        logger->critical("[EXTRACT_PG] PG {} not found for node {}! Available PGs:", comm_group_id, node->id());
        for (const auto& pg : comm_groups) {
            logger->critical("  PG {}: {} nodes", pg.first, pg.second->involved_NPUs.size());
        }
        if (comm_groups.empty()) {
            logger->critical("  comm_groups map is EMPTY!");
        }
        
        // In no_comm mode, don't exit - just return nullptr to see what happens
        if (sys->no_comm) {
            logger->critical("[EXTRACT_PG] In no_comm mode, returning nullptr instead of exiting");
            return nullptr;
        }
        exit(EXIT_FAILURE);
    }
    
    if (sys->id == 0 && sys->no_comm) {
        auto logger = LoggerFactory::get_logger("workload");
        logger->info("[EXTRACT_PG] Found PG {} in comm_groups, returning it", comm_group_id);
    }
    
    return comm_groups[comm_group_id];
}
