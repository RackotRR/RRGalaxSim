#include <cstdio>
#include "io_ini_galaxy_data.h"

namespace rrgsim::io {

tl::expected<KhrapovStartGalaxies, std::string>
parse_khrapov_start_galaxies(
    const fs::path& path,
    GalaxyInputFormat input_format
)
{
    static constexpr unsigned TEMP_SIZE = 260u;
	char temp[TEMP_SIZE];

    std::string path_str = path.string();
    if (!fs::exists(path) || !fs::is_regular_file(path)) {
        return tl::make_unexpected<std::string>("parse_khrapov_start_galaxies: invalid path");
    }

	FILE* outf = fopen(path_str.c_str(), "r");
    if (!outf) {
        return tl::make_unexpected<std::string>("parse_khrapov_start_galaxies: failed to open file");
    }

    unsigned M_glx = 0;
	fscanf_s(outf, "%u%[^\n]", &M_glx, temp, TEMP_SIZE);

    KhrapovStartGalaxies galaxies(static_cast<size_t>(M_glx));
    for (auto& galaxy : galaxies) {
        unsigned k_glx = 0;
		fscanf_s(outf, "%u%[^\n]", &k_glx, temp, TEMP_SIZE);

#ifdef USE_FP32
#define SPEC_READ_REAL "%f"
#else
#define SPEC_READ_REAL "%lf"
#endif

        switch (input_format) {

        case GalaxyInputFormat::Khrapov_NBody_SDM: {
            galaxy.resize(2);

            auto& s = galaxy.front();
            auto& dm = galaxy.back();

            s.name = COMPONENT_STAR;
            dm.name = COMPONENT_DARK_MATTER;

            fscanf_s(outf, "%d,%d%[^\n]", &s.N, &dm.N, temp, TEMP_SIZE);
            fscanf_s(outf, SPEC_READ_REAL "," SPEC_READ_REAL "%[^\n]", &s.mass, &dm.mass,   temp, TEMP_SIZE);
            fscanf_s(outf, SPEC_READ_REAL "," SPEC_READ_REAL "%[^\n]", &s.eps,  &dm.eps,    temp, TEMP_SIZE);
        } break;

        case GalaxyInputFormat::Khrapov_SPH_SGDM: {
            galaxy.resize(3);

            auto& s = galaxy.at(0);
            auto& g = galaxy.at(1);
            auto& dm = galaxy.at(2);

            s.name = COMPONENT_STAR;
            g.name = COMPONENT_GAS;
            dm.name = COMPONENT_DARK_MATTER;

            fscanf_s(
                outf, "%d,%d,%d%[^\n]",
                &s.N, &g.N, &dm.N,
                temp, TEMP_SIZE
            );
            fscanf_s(
                outf, SPEC_READ_REAL "," SPEC_READ_REAL "," SPEC_READ_REAL "%[^\n]",
                &s.mass, &g.mass, &dm.mass,
                temp, TEMP_SIZE
            );
            fscanf_s(
                outf, SPEC_READ_REAL "," SPEC_READ_REAL "," SPEC_READ_REAL "%[^\n]",
                &s.eps, &g.eps, &dm.eps,
                temp, TEMP_SIZE
            );

        } break;

        default:
            return tl::make_unexpected<std::string>("parse_khrapov_start_galaxies: unexpected galaxy input format");
        }
    }
    return galaxies;
}

} // namespace rrgsim::io