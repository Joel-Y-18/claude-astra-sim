/******************************************************************************
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
*******************************************************************************/

#include "common/CmdLineParser.hh"

using namespace AstraSimAnalytical;

CmdLineParser::CmdLineParser(const char* const argv0) noexcept
    : options(argv0, "ASTRA-sim") {
    parsed = {};

    // define options
    define_options();
}

void CmdLineParser::define_options() noexcept {
    // Do NOT allow unrecognised options - fail fast on typos like --ep-routes vs --ep-routes-file
    options.set_width(70).add_options()(
        "workload-configuration", "Workload configuration file",
        cxxopts::value<std::string>())(
        "comm-group-configuration", "Communicator group configuration fi`le",
        cxxopts::value<std::string>()->default_value("empty"))(
        "system-configuration", "System configuration file",
        cxxopts::value<std::string>())("remote-memory-configuration",
                                       "Remote memory configuration file",
                                       cxxopts::value<std::string>())(
        "network-configuration", "Network configuration file",
        cxxopts::value<std::string>())(
        "logging-configuration", "Logging configuration file",
        cxxopts::value<std::string>()->default_value("empty"))(
        "logging-folder", "Logging folder",
        cxxopts::value<std::string>()->default_value("log"))(
        "num-queues-per-dim", "Number of queues per each dimension",
        cxxopts::value<int>()->default_value("1"))(
        "compute-scale", "Compute scale",
        cxxopts::value<double>()->default_value("1"))(
        "comm-scale", "Communication scale",
        cxxopts::value<double>()->default_value("1"))(
        "injection-scale", "Injection scale",
        cxxopts::value<double>()->default_value("1"))(
        "rendezvous-protocol", "Whether to enable rendezvous protocol",
        cxxopts::value<bool>()->default_value("false"))(
        "enable-reconfiguration", "Whether to enable dimension reconfiguration (default: true)",
        cxxopts::value<bool>()->default_value("true"))(
        "reconfiguration-config", "Reconfiguration times configuration JSON file (optional, only used when reconfiguration is enabled)",
        cxxopts::value<std::string>()->default_value(""))(
        "bw-output-file", "Output CSV file for bandwidth timeseries (optional if --no-bw-recording)",
        cxxopts::value<std::string>()->default_value(""))(
        "no-bw-recording", "Disable bandwidth recording for faster simulation (skips BW CSV and per-op BW tracking)",
        cxxopts::value<bool>()->default_value("false"))(
        "ep-bandwidth", "Bandwidth for EP P2P communication in GB/s (default: 0 = use topology routing)",
        cxxopts::value<double>()->default_value("0"))(
        "ep-routes-file", "Path to EP routes JSON file for expander routing (empty = direct routing)",
        cxxopts::value<std::string>()->default_value(""))(
        "ep-packet-size", "Packet size in KB for EP traffic pipelining (default: 100)",
        cxxopts::value<int>()->default_value("100"))(
        "ep-main-topo-split", "Enable packet splitting for EP traffic through main topology (default: false)",
        cxxopts::value<bool>()->default_value("false"))(
        "link-random-queue", "Enable random ordering of pending chunks at links (default: false)",
        cxxopts::value<bool>()->default_value("false"))(
        "suppress-schedule-log",
        "Disable stdout for node issue, P2P send/recv, PP/COLL completion (default: verbose ON)",
        cxxopts::value<bool>()->default_value("false"))(
        "suppress-reconfig-log",
        "Disable stdout for reconfiguration barriers, COMM/HW block, RECONFIG_BEFORE/AFTER_CHECK "
        "(default: verbose ON)",
        cxxopts::value<bool>()->default_value("false"))(
        "suppress-issue-queue-log",
        "Disable stdout for ISSUE_NODES dependency-free queue dumps (default: verbose ON)",
        cxxopts::value<bool>()->default_value("false"))(
        "suppress-ep-network-log",
        "Disable stdout for EP spray debug/summary and main-topo EP split logs (congestion-aware "
        "only; default: verbose ON)",
        cxxopts::value<bool>()->default_value("false"));
}

void CmdLineParser::parse(int argc, char* argv[]) noexcept {
    try {
        // try parsing command line options
        parsed = options.parse(argc, argv);
    } catch (const cxxopts::OptionException& e) {
        // error occurred
        std::cerr << "[Error] (AstraSim/analytical/common) "
                  << "Error parsing options: " << e.what() << std::endl;
        exit(-1);
    }
}

cxxopts::Options& CmdLineParser::get_options() {
    return options;
}
