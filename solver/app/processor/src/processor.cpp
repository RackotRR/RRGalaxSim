#include <iostream>
#include <filesystem>
#include <fmt/format.h>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Call format: rrgsim_processor_app path-to-config.json path-to-experiment-dir" << std::endl;
    }

    fs::path path_to_config = std::string{ argv[1] };
    fs::path path_to_experiment = std::string{ argv[2] };

    if (!fs::exists(path_to_config)) {
        std::cerr << fmt::format("Path to config : '{}' not exists", path_to_config) << std::endl;
    }

    if (!fs::exists(path_to_experiment)) {
        std::cerr << fmt::format("Path to experiment : '{}' not exists", path_to_experiment) << std::endl;
    }

    return 0;
}