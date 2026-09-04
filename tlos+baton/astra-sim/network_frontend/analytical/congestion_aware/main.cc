/******************************************************************************
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*******************************************************************************/

#include "astra-sim/common/Logging.hh"
#include "astra-sim/workload/Workload.hh"
#include "astra-sim/workload/Statistics.hh"
#include "common/CmdLineParser.hh"
#include "congestion_aware/CongestionAwareNetworkApi.hh"
#include <astra-network-analytical/common/EventQueue.h>
#include <astra-network-analytical/common/NetworkParser.h>
#include <astra-network-analytical/congestion_aware/Helper.h>
#include <astra-network-analytical/congestion_aware/EpExpanderTopology.h>
#include <astra-network-analytical/congestion_aware/Link.h>
#include <remote_memory_backend/analytical/AnalyticalRemoteMemory.hh>
#include <map>

using namespace AstraSim;
using namespace Analytical;
using namespace AstraSimAnalytical;
using namespace AstraSimAnalyticalCongestionAware;
using namespace NetworkAnalytical;
using namespace NetworkAnalyticalCongestionAware;

int main(int argc, char* argv[]) {
    // Parse command line arguments
    auto cmd_line_parser = CmdLineParser(argv[0]);
    cmd_line_parser.parse(argc, argv);

    // Get command line arguments
    const auto workload_configuration =
        cmd_line_parser.get<std::string>("workload-configuration");
    const auto comm_group_configuration =
        cmd_line_parser.get<std::string>("comm-group-configuration");
    const auto system_configuration =
        cmd_line_parser.get<std::string>("system-configuration");
    const auto remote_memory_configuration =
        cmd_line_parser.get<std::string>("remote-memory-configuration");
    const auto network_configuration =
        cmd_line_parser.get<std::string>("network-configuration");
    const auto logging_configuration =
        cmd_line_parser.get<std::string>("logging-configuration");
    const auto logging_folder =
        cmd_line_parser.get<std::string>("logging-folder");
    const auto num_queues_per_dim =
        cmd_line_parser.get<int>("num-queues-per-dim");
    const auto comm_scale = cmd_line_parser.get<double>("comm-scale");
    const auto injection_scale = cmd_line_parser.get<double>("injection-scale");
    const auto rendezvous_protocol =
        cmd_line_parser.get<bool>("rendezvous-protocol");

    const auto enable_reconfiguration =
        cmd_line_parser.get<bool>("enable-reconfiguration");
    const auto reconfiguration_config =
        cmd_line_parser.get<std::string>("reconfiguration-config");
    const auto no_bw_recording =
        cmd_line_parser.get<bool>("no-bw-recording");
    const auto bw_output_file =
        cmd_line_parser.get<std::string>("bw-output-file");
    const auto ep_bandwidth =
        cmd_line_parser.get<double>("ep-bandwidth");
    const auto ep_routes_file =
        cmd_line_parser.get<std::string>("ep-routes-file");
    const auto ep_packet_size =
        cmd_line_parser.get<int>("ep-packet-size");
    const auto ep_main_topo_split =
        cmd_line_parser.get<bool>("ep-main-topo-split");
    const auto link_random_queue =
        cmd_line_parser.get<bool>("link-random-queue");

    const bool suppress_schedule_log =
        cmd_line_parser.get<bool>("suppress-schedule-log");
    const bool suppress_reconfig_log =
        cmd_line_parser.get<bool>("suppress-reconfig-log");
    const bool suppress_issue_queue_log =
        cmd_line_parser.get<bool>("suppress-issue-queue-log");
    const bool suppress_ep_network_log =
        cmd_line_parser.get<bool>("suppress-ep-network-log");

    AstraSim::Workload::log_schedule_hot_path = !suppress_schedule_log;
    AstraSim::Workload::log_reconfiguration_hot_path = !suppress_reconfig_log;
    AstraSim::Workload::log_issue_queue_hot_path = !suppress_issue_queue_log;
    CongestionAwareNetworkApi::log_ep_network_hot_path = !suppress_ep_network_log;

    if (suppress_schedule_log || suppress_reconfig_log || suppress_issue_queue_log ||
        suppress_ep_network_log) {
        std::cout << "[CONFIG] Hot-path stdout suppressed:";
        if (suppress_schedule_log) {
            std::cout << " schedule(NODE|P2P|PP_COMPLETE|COLL_DONE)";
        }
        if (suppress_reconfig_log) {
            std::cout << " reconfig(barriers|COMM_BLOCK|HW_BLOCK|RECONFIG_*)";
        }
        if (suppress_issue_queue_log) {
            std::cout << " issue_queue(ISSUE_NODES)";
        }
        if (suppress_ep_network_log) {
            std::cout << " ep_network(SPRAY_|EP_SPLIT)";
        }
        std::cout << std::endl;
    }

    // Set BW recording flag (before Statistics instances are created)
    AstraSim::Statistics::bw_recording_enabled = !no_bw_recording;
    if (!no_bw_recording && !bw_output_file.empty()) {
        AstraSim::Statistics::bw_output_file = bw_output_file;
        std::cout << "[CONFIG] Bandwidth output file: " << bw_output_file << std::endl;
    } else if (no_bw_recording) {
        std::cout << "[CONFIG] Bandwidth recording DISABLED - no BW CSV or per-op BW tracking" << std::endl;
    }

    // Set reconfiguration flag before creating workloads
    AstraSim::Workload::reconfiguration_enabled = enable_reconfiguration;
    if (!AstraSim::Workload::reconfiguration_enabled) {
        std::cout << "[CONFIG] Reconfiguration DISABLED - no dimension blocking will occur" << std::endl;
    } else {
        // Load reconfiguration times configuration if enabled
        std::cout << "[CONFIG] Reconfiguration ENABLED - dimension blocking active" << std::endl;
        AstraSim::Workload::load_reconfiguration_config(reconfiguration_config);
    }


    AstraSim::LoggerFactory::init(logging_configuration, logging_folder);

    // Instantiate event queue
    const auto event_queue = std::make_shared<EventQueue>();
    Topology::set_event_queue(event_queue);

    // Generate topology
    const auto network_parser = NetworkParser(network_configuration);
    const auto topology = construct_topology(network_parser);

    // Get topology information
    const auto npus_count = topology->get_npus_count();
    const auto npus_count_per_dim = topology->get_npus_count_per_dim();
    const auto dims_count = topology->get_dims_count();

    // Set up Network API
    CongestionAwareNetworkApi::set_event_queue(event_queue);
    CongestionAwareNetworkApi::set_topology(topology);
    CongestionAwareNetworkApi::set_ep_bandwidth(ep_bandwidth);
    CongestionAwareNetworkApi::set_ep_packet_size(ep_packet_size);
    CongestionAwareNetworkApi::set_ep_main_topo_split(ep_main_topo_split);
    Link::set_random_queue(link_random_queue);

    // Set up EP expander topology if routes file is provided
    // The expander defines ROUTING CONSTRAINTS (which virtual nodes can communicate)
    // Each EP group (32 GPUs doing all-to-all) needs its own isolated expander topology
    // Total expanders = pp_size * ep_groups_per_pp (one per EP group)
    if (!ep_routes_file.empty() && ep_bandwidth > 0) {
        std::cout << "[CONFIG] Loading EP expander routes from: " << ep_routes_file << std::endl;
        
        // Get TP and PP sizes from network topology dimensions
        // Dimension ordering: [TP, PP, DP, EP] or similar
        if (dims_count < 2) {
            std::cerr << "[ERROR] EP expander routing requires at least 2D topology (TP and PP dimensions)" << std::endl;
            exit(-1);
        }
        
        int tp_size = npus_count_per_dim[0];  // First dimension is TP
        int pp_size = npus_count_per_dim[1];  // Second dimension is PP
        
        std::cout << "[CONFIG] Using TP size: " << tp_size << " (from network dim 0), PP size: " << pp_size << " (from network dim 1)" << std::endl;
        
        // First, load one topology to get ep_size (number of nodes in expander)
        auto first_topo = std::make_shared<EpExpanderTopology>(ep_routes_file, ep_bandwidth, 0);
        int ep_size = first_topo->get_node_count();
        
        // Calculate number of EP groups per PP stage
        // Each PP stage has (total_gpus / pp_size) GPUs
        // Each EP group has ep_size GPUs
        int gpus_per_pp = npus_count / pp_size;
        int ep_groups_per_pp = gpus_per_pp / ep_size;
        int total_ep_groups = pp_size * ep_groups_per_pp;
        
        std::cout << "[CONFIG] EP group size: " << ep_size << " GPUs" << std::endl;
        std::cout << "[CONFIG] GPUs per PP stage: " << gpus_per_pp << std::endl;
        std::cout << "[CONFIG] EP groups per PP stage: " << ep_groups_per_pp << std::endl;
        
        // Create a SEPARATE expander topology for EACH EP group
        // Total = pp_size * ep_groups_per_pp expanders
        std::vector<std::shared_ptr<EpExpanderTopology>> ep_topologies;
        ep_topologies.push_back(first_topo);  // Reuse the first one we created
        
        for (int i = 1; i < total_ep_groups; i++) {
            auto ep_topo = std::make_shared<EpExpanderTopology>(
                ep_routes_file, ep_bandwidth, 0);
            ep_topologies.push_back(ep_topo);
        }
        
        std::cout << "[CONFIG] Created " << total_ep_groups << " isolated EP expander topologies" << std::endl;
        
        // GPU layout: gpu_id = dp_rank * (pp_size * tp_size) + pp_stage * tp_size + tp_shard
        int stride = tp_size * pp_size;  // = dp_rank stride
        
        // Build GPU to local EP rank mapping and expander index mapping
        std::map<int, int> gpu_to_local;
        std::map<int, int> gpu_to_expander;  // gpu_id -> expander_index (replaces gpu_to_pp)
        std::map<std::pair<int, int>, int> local_to_gpu;  // (expander_idx, local_id) -> gpu_id
        
        for (int i = 0; i < npus_count; ++i) {
            // Compute PP stage: pp_stage = (gpu_id / tp_size) % pp_size
            int pp_stage = (i / tp_size) % pp_size;
            
            // Compute position within PP stage's sorted GPU list
            // sorted position = dp_rank * tp_size + tp_shard
            int dp_rank = i / stride;
            int tp_shard = i % tp_size;
            int position_in_pp = dp_rank * tp_size + tp_shard;
            
            // Compute which EP group within this PP stage
            int ep_group_in_pp = position_in_pp / ep_size;
            
            // Compute local rank within EP group (0 to ep_size-1)
            int local_id = position_in_pp % ep_size;
            
            // Compute global expander index
            int expander_idx = pp_stage * ep_groups_per_pp + ep_group_in_pp;
            
            gpu_to_local[i] = local_id;
            gpu_to_expander[i] = expander_idx;
            
            // Build reverse mapping: (expander_idx, local_id) -> gpu_id
            local_to_gpu[{expander_idx, local_id}] = i;
        }
        
        CongestionAwareNetworkApi::set_gpu_to_local_map(gpu_to_local);
        CongestionAwareNetworkApi::set_local_to_gpu_map(local_to_gpu);
        CongestionAwareNetworkApi::set_ep_expander_topologies(std::move(ep_topologies), gpu_to_expander);
        
        // Debug: print mappings to verify
        std::cout << "[CONFIG] EP expander topology: " << ep_size 
                  << " nodes per group, " << total_ep_groups << " total expanders" << std::endl;
        std::cout << "[CONFIG] EP bandwidth: " << ep_bandwidth << " GB/s per link" << std::endl;
        std::cout << "[CONFIG] Sample GPU -> (expander, local) mappings:" << std::endl;
        
        // Print sample for first few GPUs in different EP groups
        std::vector<int> sample_gpus = {0, 7, 64, 199, 256, 257, 320, 512, 768};
        for (int gpu : sample_gpus) {
            if (gpu < npus_count) {
                std::cout << "  GPU " << gpu << " -> expander " << gpu_to_expander[gpu] 
                          << ", local " << gpu_to_local[gpu] << std::endl;
            }
        }
    } else if (ep_bandwidth > 0) {
        // EP bandwidth specified but no routes file - use direct routing through main topology
        std::cout << "[CONFIG] EP direct routing enabled (no --ep-routes-file specified)" << std::endl;
        std::cout << "[CONFIG] EP traffic will use main topology at " << ep_bandwidth << " GB/s" << std::endl;
    }

    // Create ASTRA-sim related resources
    auto network_apis =
        std::vector<std::unique_ptr<CongestionAwareNetworkApi>>();
    const auto memory_api =
        std::make_unique<AnalyticalRemoteMemory>(remote_memory_configuration);
    auto systems = std::vector<Sys*>();

    auto queues_per_dim = std::vector<int>();
    for (auto i = 0; i < dims_count; i++) {
        queues_per_dim.push_back(num_queues_per_dim);
    }

    for (int i = 0; i < npus_count; i++) {
        // create network and system
        auto network_api = std::make_unique<CongestionAwareNetworkApi>(i);
        auto* const system =
            new Sys(i, workload_configuration, comm_group_configuration,
                    system_configuration, memory_api.get(), network_api.get(),
                    npus_count_per_dim, queues_per_dim, injection_scale,
                    comm_scale, rendezvous_protocol);

        // push back network and system
        network_apis.push_back(std::move(network_api));
        systems.push_back(system);
    }

    // Initiate ASTRA-sim simulation
    for (int i = 0; i < npus_count; i++) {
        systems[i]->workload->fire();
    }

    // run simulation
    while (!event_queue->finished()) {
        event_queue->proceed();
    }

    for (auto it : systems) {
        delete it;
    }
    systems.clear();

    // terminate simulation
    AstraSim::LoggerFactory::shutdown();
    return 0;
}
