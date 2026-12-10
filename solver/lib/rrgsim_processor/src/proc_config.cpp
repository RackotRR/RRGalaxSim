#include "proc_config.h"
#include <fstream>
#include <fmt/format.h>
#include <io_json.h>

namespace rrgsim::processor {

static GalaxyInputFormat parse_galaxy_input_format(const nlohmann::json& json) {
    std::string s = json.get<std::string>();
    if (INPUT_FORMAT_KHRAPOV_SPH_SGDM == s) {
        return GalaxyInputFormat::Khrapov_SPH_SGDM;
    }
    else if (INPUT_FORMAT_KHRAPOV_NBODY_SDM == s) {
        return GalaxyInputFormat::Khrapov_NBody_SDM;
    }
    else if (INPUT_FORMAT_RRGSIM == s) {
        return GalaxyInputFormat::RRGSIM;
    }
    else {
        throw std::runtime_error{ "parse_galaxy_input_format: unknown format" };
    }
}
static nlohmann::json serialize_galaxy_input_format(const GalaxyInputFormat& input_format) {
    switch (input_format) {
    case GalaxyInputFormat::Khrapov_NBody_SDM:
        return nlohmann::json{ INPUT_FORMAT_KHRAPOV_NBODY_SDM };
    case GalaxyInputFormat::Khrapov_SPH_SGDM:
        return nlohmann::json{ INPUT_FORMAT_KHRAPOV_SPH_SGDM };
    case GalaxyInputFormat::RRGSIM:
        return nlohmann::json{ INPUT_FORMAT_RRGSIM };

    default:
        throw std::runtime_error{ "serialize_galaxy_input_format: unknown format" };
    }
}
static void from_json(const nlohmann::json& json, ProcConfig& config) {
    config.processing_type = ProcessingType::CylindricProjection;
    config.input_format = parse_galaxy_input_format(json.at("input_format"));
    json.at("grid_info").get_to(config.grid_info);
    json.at("iterations").get_to(config.target_iterations);
}
static void to_json(nlohmann::json& json, const ProcConfig& config) {
    json["processing_type"] = "CYLINDRIC_PROJECTION";
    json["input_format"] = serialize_galaxy_input_format(config.input_format);
    json["grid_info"] = config.grid_info;
    json["iterations"] = config.target_iterations;
}

ProcConfig parse_config(
    const std::filesystem::path& path
)
{
    if (false == std::filesystem::exists(path)) {
        throw std::runtime_error{
            fmt::format("parse_config: path '{}' not exists", path.string())
        };
    }

    std::ifstream stream{ path };
    if (false == stream.is_open()) {
        throw std::runtime_error{
            fmt::format("parse_config: can't open config file '{}'", path.string())
        };
    }

    nlohmann::json json;
    stream >> json;

    ProcConfig config;
    json.get_to(config);
    return config;
}

std::string serialize_config(
    const ProcConfig& config
)
{
    nlohmann::json json = config;
    return json.dump(4);
}

} // namespace rrgsim::processor