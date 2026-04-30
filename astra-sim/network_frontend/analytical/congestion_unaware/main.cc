/******************************************************************************
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*******************************************************************************/

#include "astra-sim/common/Logging.hh"
#include "astra-sim/workload/Workload.hh"
#include "astra-sim/workload/Statistics.hh"
#include "common/CmdLineParser.hh"
#include "congestion_unaware/CongestionUnawareNetworkApi.hh"
#include <astra-network-analytical/common/EventQueue.h>
#include <astra-network-analytical/common/NetworkParser.h>
#include <astra-network-analytical/congestion_unaware/Helper.h>
#include <remote_memory_backend/analytical/AnalyticalRemoteMemory.hh>

using namespace AstraSim;
using namespace Analytical;
using namespace AstraSimAnalytical;
using namespace AstraSimAnalyticalCongestionUnaware;
using namespace NetworkAnalytical;
using namespace NetworkAnalyticalCongestionUnaware;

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
    const auto bw_output_file =
        cmd_line_parser.get<std::string>("bw-output-file");
    const auto no_bw_recording =
        cmd_line_parser.get<bool>("no-bw-recording");
    const auto ep_bandwidth =
        cmd_line_parser.get<double>("ep-bandwidth");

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
            std::cout << " ep_network(SPRAY_|EP_SPLIT; congestion-aware binary only)";
        }
        std::cout << std::endl;
    }

    // Set BW recording flag first (before Statistics instances are created)
    AstraSim::Statistics::bw_recording_enabled = !no_bw_recording;
    
    // Validate required arguments (bw-output-file only required if BW recording is enabled)
    if (!no_bw_recording && bw_output_file.empty()) {
        std::cerr << "[ERROR] --bw-output-file is required (unless --no-bw-recording is set)" << std::endl;
        exit(1);
    }

    // Set reconfiguration flag before creating workloads
    AstraSim::Workload::reconfiguration_enabled = enable_reconfiguration;
    if (!enable_reconfiguration) {
        std::cout << "[CONFIG] Reconfiguration DISABLED - no dimension blocking will occur" << std::endl;
    } else {
        // Load reconfiguration times configuration if enabled
        AstraSim::Workload::load_reconfiguration_config(reconfiguration_config);
    }

    // Set bandwidth output file (only if BW recording is enabled)
    if (!no_bw_recording) {
        AstraSim::Statistics::bw_output_file = bw_output_file;
        std::cout << "[CONFIG] Bandwidth output file: " << bw_output_file << std::endl;
    } else {
        std::cout << "[CONFIG] Bandwidth recording DISABLED - no BW CSV or per-op BW tracking" << std::endl;
    }

    AstraSim::LoggerFactory::init(logging_configuration, logging_folder);

    // Instantiate event queue
    const auto event_queue = std::make_shared<EventQueue>();

    // Generate topology
    const auto network_parser = NetworkParser(network_configuration);
    const auto topology = construct_topology(network_parser);

    // Get topology information
    const auto npus_count = topology->get_npus_count();
    const auto npus_count_per_dim = topology->get_npus_count_per_dim();
    const auto dims_count = topology->get_dims_count();

    // Set up Network API
    CongestionUnawareNetworkApi::set_event_queue(event_queue);
    CongestionUnawareNetworkApi::set_topology(topology);
    CongestionUnawareNetworkApi::set_ep_bandwidth(ep_bandwidth);

    // Create ASTRA-sim related resources
    auto network_apis =
        std::vector<std::unique_ptr<CongestionUnawareNetworkApi>>();
    const auto memory_api =
        std::make_unique<AnalyticalRemoteMemory>(remote_memory_configuration);
    auto systems = std::vector<Sys*>();

    auto queues_per_dim = std::vector<int>();
    for (auto i = 0; i < dims_count; i++) {
        queues_per_dim.push_back(num_queues_per_dim);
    }

    for (int i = 0; i < npus_count; i++) {
        // create network and system
        auto network_api = std::make_unique<CongestionUnawareNetworkApi>(i);
        auto* const system =
            new Sys(i, workload_configuration, comm_group_configuration,
                    system_configuration, memory_api.get(), network_api.get(),
                    npus_count_per_dim, queues_per_dim, injection_scale,
                    comm_scale, rendezvous_protocol);

        // push back network and system
        network_apis.push_back(std::move(network_api));
        systems.push_back(system);
    }

    // Initiate simulation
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
