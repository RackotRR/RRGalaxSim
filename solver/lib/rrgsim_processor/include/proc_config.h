#pragma once
#include <filesystem>
#include <co_info_structs.h>
#include <io_ini_galaxy_data.h>

namespace rrgsim::processor {
    using rrgsim::common::PolarGridInfo;
    using rrgsim::io::GalaxyInputFormat;

    constexpr const char INPUT_FORMAT_KHRAPOV_SPH_SGDM[] = "Khrapov_SPH_SGDM";
    constexpr const char INPUT_FORMAT_KHRAPOV_NBODY_SDM[] = "Khrapov_NBODY_SDM";
    constexpr const char INPUT_FORMAT_RRGSIM[] = "RRGSIM";

    enum class ProcessingType {
        CylindricProjection
    };

    struct ProcConfig {
        GalaxyInputFormat input_format;
        ProcessingType processing_type;
        PolarGridInfo grid_info;
        std::vector<size_t> target_iterations;
    };

    ProcConfig parse_config(
        const std::filesystem::path& path
    );

    std::string serialize_config(
        const ProcConfig& config
    );

} // namespace rrgsim::processor