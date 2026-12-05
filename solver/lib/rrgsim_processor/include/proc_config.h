#pragma once
#include <filesystem>

namespace rrgsim::processor {

    enum class InputFormat {
        // SPH model with Stars, Gas and Dark Matter
        Khrapov_SPH_SGDM,
        // N-Body model with Stars and Dark Matter
        Khrapov_NBody_SDM,
        RRGSIM
    };

    constexpr const char INPUT_FORMAT_KHRAPOV_SPH_SGDM[] = "Khrapov_SPH_SGDM";
    constexpr const char INPUT_FORMAT_KHRAPOV_NBODY_SDM[] = "Khrapov_SPH_SGDM";
    constexpr const char INPUT_FORMAT_RRGSIM[] = "RRGSIM";

    enum class ProcessingType {
        CylindricProjection
    };

    struct ProcConfig {
        InputFormat input_format;
        ProcessingType processing_type;
    };

    ProcConfig parse_config(
        const std::filesystem::path& path
    );

} // namespace rrgsim::processor