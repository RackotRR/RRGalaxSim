#include "proc_config.h"
#include <fstream>
#include <fmt/format.h>
#include <io_json.h>

namespace rrgsim::processor {

static void from_json(const nlohmann::json& json, GalaxyInputFormat& input_format) {
    std::string s = json.get<std::string>();
    if (INPUT_FORMAT_KHRAPOV_SPH_SGDM == s) {
        input_format = GalaxyInputFormat::Khrapov_SPH_SGDM;
    }
    else if (INPUT_FORMAT_KHRAPOV_NBODY_SDM == s) {
        input_format = GalaxyInputFormat::Khrapov_NBody_SDM;
    }
    else if (INPUT_FORMAT_RRGSIM == s) {
        input_format = GalaxyInputFormat::RRGSIM;
    }
    else {
        throw std::runtime_error{ "from_json(GalaxyInputFormat): unknown format" };
    }
}
static void to_json(nlohmann::json& json, const GalaxyInputFormat& input_format) {
    switch (input_format) {
    case GalaxyInputFormat::Khrapov_NBody_SDM:
        json = INPUT_FORMAT_KHRAPOV_NBODY_SDM;
        break;
    case GalaxyInputFormat::Khrapov_SPH_SGDM:
        json = INPUT_FORMAT_KHRAPOV_SPH_SGDM;
        break;
    case GalaxyInputFormat::RRGSIM:
        json = INPUT_FORMAT_RRGSIM;
        break;

    default:
        throw std::runtime_error{ "to_json(GalaxyInputFormat): unknown format" };
    }
}
static void from_json(const nlohmann::json& json, ProcConfig& config) {
    config.processing_type = ProcessingType::CylindricProjection;
    json.at("input_format").get_to(config.input_format);
    json.at("grid_info").get_to(config.grid_info);
}
static void to_json(nlohmann::json& json, const ProcConfig& config) {
    json["processing_type"] = "CYLINDRIC_PROJECTION";
    json["input_format"] = config.input_format;
    json["grid_info"] = config.grid_info;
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