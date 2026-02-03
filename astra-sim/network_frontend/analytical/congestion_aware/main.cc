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

    // Set up EP expander topology if routes file is provided
    // The expander defines ROUTING CONSTRAINTS (which virtual nodes can communicate)
    // Actual traffic goes through the main FC topology using physical GPU IDs
    // Each PP stage uses different physical GPUs, so traffic is naturally isolated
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
        
        // Create a SEPARATE expander topology for EACH PP stage
        // This ensures complete physical isolation - no contention between PP stages
        std::vector<std::shared_ptr<EpExpanderTopology>> ep_topologies;
        int ep_size = 0;
        
        for (int pp = 0; pp < pp_size; pp++) {
            auto ep_topo = std::make_shared<EpExpanderTopology>(
                ep_routes_file, ep_bandwidth, 0);
            ep_topologies.push_back(ep_topo);
            
            if (pp == 0) {
                ep_size = ep_topo->get_node_count();
            }
        }
        
        std::cout << "[CONFIG] Created " << pp_size << " isolated EP expander topologies" << std::endl;
        
        // stride = tp_size * pp_size (not ep_size!) based on GPU layout:
        // gpu_id = tp_rank + tp_size * (pp_stage + pp_size * dp_rank)
        int stride = tp_size * pp_size;
        
        // Build GPU to local EP rank mapping and PP stage mapping
        std::map<int, int> gpu_to_local;
        std::map<int, int> gpu_to_pp;  // gpu_id -> pp_stage
        std::map<std::pair<int, int>, int> local_to_gpu;  // (pp_stage, local_id) -> gpu_id
        
        for (int i = 0; i < npus_count; ++i) {
            // Compute local ID within EP group based on layout
            int local_id = (i / stride) * tp_size + (i % tp_size);
            gpu_to_local[i] = local_id;
            
            // Compute PP stage: pp_stage = (gpu_id / tp_size) % pp_size
            int pp_stage = (i / tp_size) % pp_size;
            gpu_to_pp[i] = pp_stage;
            
            // Build reverse mapping: (pp_stage, local_id) -> gpu_id
            local_to_gpu[{pp_stage, local_id}] = i;
        }
        
        CongestionAwareNetworkApi::set_gpu_to_local_map(gpu_to_local);
        CongestionAwareNetworkApi::set_local_to_gpu_map(local_to_gpu);
        CongestionAwareNetworkApi::set_ep_expander_topologies(std::move(ep_topologies), gpu_to_pp);
        
        // Debug: print a few mappings to verify
        std::cout << "[CONFIG] EP expander topology: " << ep_size 
                  << " nodes, " << pp_size << " PP stages (each stage has isolated topology)" << std::endl;
        std::cout << "[CONFIG] EP bandwidth: " << ep_bandwidth << " GB/s per link" << std::endl;
        std::cout << "[CONFIG] EP traffic uses ep_topology->send() with 12.5 GB/s links" << std::endl;
        std::cout << "[CONFIG] Sample GPU->PP mappings:" << std::endl;
        for (int pp = 0; pp < std::min(2, pp_size); ++pp) {
            std::cout << "  PP" << pp << " GPUs: ";
            int count = 0;
            for (int i = 0; i < npus_count && count < 4; ++i) {
                if (gpu_to_pp[i] == pp) {
                    std::cout << i << "(local=" << gpu_to_local[i] << ") ";
                    count++;
                }
            }
            std::cout << "..." << std::endl;
        }
        // Print sample reverse mappings
        std::cout << "[CONFIG] Sample reverse mappings (pp, local) -> gpu:" << std::endl;
        for (int pp = 0; pp < std::min(2, pp_size); ++pp) {
            std::cout << "  PP" << pp << ": ";
            for (int local = 0; local < std::min(4, ep_size); ++local) {
                auto it = local_to_gpu.find({pp, local});
                if (it != local_to_gpu.end()) {
                    std::cout << "(" << pp << "," << local << ")->" << it->second << " ";
                }
            }
            std::cout << "..." << std::endl;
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
