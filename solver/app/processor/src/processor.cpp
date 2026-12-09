#include <iostream>
#include <filesystem>
#include <fstream>
#include <fmt/format.h>
#include <rrgsim_tl.h>
#include <proc_config.h>
#include <proc_mesh.cuh>
#include <proc_particles.cuh>

namespace fs = std::filesystem;

using namespace rrgsim::processor;

PolarGridInfo default_grid_info() {
    PolarGridInfo grid_info;
    grid_info.np = 128;
    grid_info.nr = 128;
    grid_info.proj_r_degree = 2;
    grid_info.radius_max = 1;
    return grid_info;
}

ProcConfig default_config() {
    ProcConfig default_config;
    default_config.grid_info = default_grid_info();
    default_config.input_format = InputFormat::Khrapov_NBody_SDM;
    default_config.processing_type = ProcessingType::CylindricProjection;
    return default_config;
}

tl::optional<InputFormat> check_input_format_khrapov(
    const fs::path& bin_path
) {
    bool contains_dm = false;
    bool contains_g = false;
    bool contains_s = false;

    for (const auto& entry : fs::directory_iterator(bin_path)) {
        if (entry.is_regular_file()) {
            const auto filename = entry.path().filename().string();
            if (filename.size() < 3) {
                continue;
            }

            std::string_view file_code = filename;

            if (file_code.starts_with("DM_")) {
                contains_dm = true;
            }
            else if (file_code.starts_with("S_")) {
                contains_s = true;
            }
            else if (file_code.starts_with("G_")) {
                contains_g = true;
            }
        }
    }

    if (contains_dm && contains_g && contains_s) {
        return InputFormat::Khrapov_SPH_SGDM;
    }
    else {
        return InputFormat::Khrapov_NBody_SDM;
    }
}

tl::optional<rrgsim::processor::InputFormat> check_input_format(
    const fs::path& path_to_experiment
) {
    fs::path bin_path = path_to_experiment / "bin";
    if (fs::exists(bin_path) && fs::is_directory(bin_path)) {
        return check_input_format_khrapov(bin_path);
    }
    else {
        return tl::nullopt;
    }
}

int main(int argc, char** argv) {
    try {
        if (argc != 2) {
            std::cerr << "Call format: rrgsim_processor_app path-to-experiment-dir" << std::endl;
            std::cerr << "Note: path-to-experiment-dir has to contain rrgsim_processor.json" << std::endl;
            throw std::invalid_argument{ "Invalid call format." };
        }

        const fs::path path_to_experiment = std::string{ argv[1] };
        if (!fs::exists(path_to_experiment) || !fs::is_directory(path_to_experiment)) {
            throw std::runtime_error{
                fmt::format("Path to experiment : '{}' not exists.", path_to_experiment)
            };
        }

        const fs::path path_to_config = path_to_experiment / "rrgsim_processor.json";

        ProcConfig config;
        if (!fs::exists(path_to_config) || !fs::is_regular_file(path_to_config)) {
            std::cerr << fmt::format("Path to config : '{}' not exists.", path_to_config) << std::endl;

            // проверяем, чем является проект
            const auto mb_input_format = check_input_format(path_to_experiment);
            if (!mb_input_format.has_value()) {

                // пишем дефолтный конфиг для примера
                auto config_str = serialize_config(default_config());
                std::ofstream stream{ path_to_config };
                stream << config_str << std::endl;

                throw std::runtime_error{
                    fmt::format("Can't guess input format. Provide it in {}.", path_to_config.string())
                };
            }

            config.grid_info = default_grid_info();
            config.input_format = mb_input_format.value();
            config.processing_type = ProcessingType::CylindricProjection;
        }
        else {
            config = parse_config(path_to_config);
        }

        auto grid_ = std::make_shared<ProjectionGridContext_>();
        auto grid = std::make_shared<ProjectionGridContext>();

    }
    catch (const std::exception& ex) {
        std::cerr << "Unexpected error. " << ex.what() << std::endl;
        return 1;
    }

    return 0;
}