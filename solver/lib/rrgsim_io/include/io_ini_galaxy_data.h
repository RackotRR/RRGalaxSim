#pragma once
#include "io_common.h"

namespace rrgsim::io {

    struct IniGalaxyComponentData {
        real mass = NAN_VALUE;
        real soft = NAN_VALUE;
        fs::path ini_file;
    };

    struct IniGalaxyData {
        real mass_star = NAN_VALUE;
        real mass_dark = NAN_VALUE;
        real soft_star = NAN_VALUE;
        real soft_dark = NAN_VALUE;
        tl::optional<fs::path> mb_ini_file_star;
        tl::optional<fs::path> mb_ini_file_dark;
    };

    enum class GalaxyInputFormat {
        // SPH model with Stars, Gas and Dark Matter
        Khrapov_SPH_SGDM,
        // N-Body model with Stars and Dark Matter
        Khrapov_NBody_SDM,
        RRGSIM
    };

    constexpr const char COMPONENT_STAR[] = "S";
    constexpr const char COMPONENT_GAS[] = "G";
    constexpr const char COMPONENT_DARK_MATTER[] = "DM";

    struct KhrapovGalaxyComponent {
        std::string name;

        int N;
        real mass;
        real eps;
    };
    using KhrapovStartGalaxy = std::vector<KhrapovGalaxyComponent>;
    using KhrapovStartGalaxies = std::vector<KhrapovStartGalaxy>;

    /// @brief Парсер для файлов __start_galaxies.ini
    /// @param path Путь к файлу __start_galaxies.ini
    /// @param input_format Формат конфига (ожидается один из вариантов Khrapov_...)
    /// @return Разобранный конфиг или строка ошибки
    tl::expected<KhrapovStartGalaxies, std::string>
    parse_khrapov_start_galaxies(
        const fs::path& path,
        GalaxyInputFormat input_format
    );

} // namespace rrgsim::io