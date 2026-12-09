#include <iostream>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <fmt/format.h>
#include <rrgsim_tl.h>
#include <proc_config.h>
#include <m_mesh_utils.cuh>
#include <proc_mesh.cuh>
#include <io_ini_galaxy_data.h>
#include <io_particles_bin.cuh>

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
    default_config.input_format = GalaxyInputFormat::Khrapov_NBody_SDM;
    default_config.processing_type = ProcessingType::CylindricProjection;
    return default_config;
}

tl::optional<GalaxyInputFormat> check_input_format_khrapov(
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
        return GalaxyInputFormat::Khrapov_SPH_SGDM;
    }
    else {
        return GalaxyInputFormat::Khrapov_NBody_SDM;
    }
}

tl::optional<GalaxyInputFormat> check_input_format(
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
                fmt::format("Path to experiment : '{}' not exists.", path_to_experiment.string())
            };
        }

        const fs::path path_to_config = path_to_experiment / "rrgsim_processor.json";

        ProcConfig config;
        if (!fs::exists(path_to_config) || !fs::is_regular_file(path_to_config)) {
            std::cerr << fmt::format("Path to config : '{}' not exists.", path_to_config.string()) << std::endl;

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

        auto grid_ = rrgsim::common::initialize_grid_context_(config.grid_info);
        auto proj_ = rrgsim::processor::initialize_projection_grid_context(config.grid_info);
        std::vector<real> surface_density_diff;

        auto mesh_solver = std::make_shared<rrgsim::processor::ProjectionPolarMeshSolver>();

        if (config.input_format == GalaxyInputFormat::Khrapov_NBody_SDM ||
            config.input_format == GalaxyInputFormat::Khrapov_SPH_SGDM
        )
        {
            auto expected_khrapov_start_galaxies = rrgsim::io::parse_khrapov_start_galaxies(
                path_to_experiment / "__start_galaxies.ini",
                config.input_format
            );
            if (!expected_khrapov_start_galaxies.has_value()) {
                throw std::runtime_error{
                    fmt::format(
                        "Failed to parse start galaxies ini. {}",
                        expected_khrapov_start_galaxies.error()
                    )
                };
            }
            const auto& khrapov_start_galaxies = expected_khrapov_start_galaxies.value();

            auto print_surface_density = [&config](
                const fs::path& dir,
                size_t iteration,
                const std::vector<real>& surface_density
            )
            {
                auto filename = fmt::format("{}.csv", iteration);
                auto dirname = "surface_density";
                fs::create_directories(dir / dirname);
                std::ofstream stream{ dir / dirname / filename };

                stream << "r,phi,surface_density" << std::endl;
                for (size_t ir = 0; ir < config.grid_info.nr; ++ir) {
                    for (size_t ip = 0; ip < config.grid_info.np; ++ip) {
                        stream << rrgsim::mesh::polar::cell_center_r(ir, config.grid_info) << ","
                               << rrgsim::mesh::polar::cell_center_phi(ip, config.grid_info) << ","
                               << surface_density[rrgsim::mesh::polar::polar_index(ir, ip, config.grid_info)]
                               << std::endl;
                    }
                }

            };
            auto process_iteration = [&](
                size_t iteration
            ) {
                auto expected_particles = rrgsim::io::read_particles_dump_khrapov(
                    khrapov_start_galaxies,
                    iteration,
                    path_to_experiment / "bin"
                );
                if (!expected_particles.has_value()) {
                    throw std::runtime_error{
                        fmt::format("Failed to read particles dump. {}", expected_particles.error())
                    };
                }

                auto particles_ = rrgsim::common::initialize_particles_data_(
                    expected_particles.value()
                );

                mesh_solver->convert_particles_to_grid(
                    particles_,
                    grid_
                );
                mesh_solver->calc_surface_density(
                    proj_,
                    grid_
                );
                proj_->surface_density_diff_.to_vector(surface_density_diff);
                print_surface_density(
                    path_to_experiment / "processing",
                    iteration,
                    surface_density_diff
                );
            };

            if (config.target_iterations.size() > 0) {
                // обрабатываем только выбранные итерации
                std::for_each(
                    config.target_iterations.begin(),
                    config.target_iterations.end(),
                    process_iteration
                );
            }
            else {
                throw std::runtime_error{ "NOT IMPLEMENTED" };
            }
        }

    }
    catch (const std::exception& ex) {
        std::cerr << "Unexpected error. " << ex.what() << std::endl;
        return 1;
    }

    return 0;
}