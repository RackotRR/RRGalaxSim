#include "proc_config.h"
#include <fstream>
#include <fmt/format.h>
#include <nlohmann/json.hpp>

namespace rrgsim::processor {

static void from_json(const nlohmann::json& json, InputFormat& input_format) {
    std::string s = json.get<std::string>();
    if (INPUT_FORMAT_KHRAPOV_SPH_SGDM == s) {
        input_format = InputFormat::Khrapov_SPH_SGDM;
    }
    else if (INPUT_FORMAT_KHRAPOV_NBODY_SDM == s) {
        input_format = InputFormat::Khrapov_NBody_SDM;
    }
    else if (INPUT_FORMAT_RRGSIM == s) {
        input_format = InputFormat::RRGSIM;
    }
    else {
        throw std::runtime_error{ "from_json(InputFormat): unknown format" };
    }
}
static void from_json(const nlohmann::json& json, ProcConfig& config) {
    config.processing_type = ProcessingType::CylindricProjection;
    json.at("input_format").get_to(config.input_format);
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

} // namespace rrgsim::processor