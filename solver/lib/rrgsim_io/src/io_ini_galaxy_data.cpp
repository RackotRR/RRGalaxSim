#include <cstdio>
#include "io_ini_galaxy_data.h"

namespace rrgsim::io {

auto read_galaxies(const char* filename) {
	int M_glx = 0;
	int k_glx = 0;
	int Ns = 0;
	int Ndm = 0;
	int NN = 0;

	char temp[FILENAME_MAX];
	FILE* outf = fopen(filename, "r");
	fscanf(outf, "%d %[^\n]", &M_glx, temp);

	auto N_s = new int[M_glx];
	auto N_dm = new int[M_glx];
	auto Mass_s = new double[M_glx];
	auto Mass_dm = new double[M_glx];
	auto mp_s = new double[M_glx];
	auto mp_dm = new double[M_glx];
	auto X_glx = new double[M_glx];
	auto Y_glx = new double[M_glx];
	auto Z_glx = new double[M_glx];
	auto Vx_glx = new double[M_glx];
	auto Vy_glx = new double[M_glx];
	auto Vz_glx = new double[M_glx];
	auto alpha_glx = new double[M_glx];
	auto eps_s = new double[M_glx];
	auto eps_dm = new double[M_glx];

	for(int k = 0; k < M_glx; k++) {
		fscanf(outf, "%d %[^\n]", &k_glx, temp);
		fscanf(outf, "%d,%d %[^\n]", &N_s[k], &N_dm[k], temp);
		fscanf(outf, "%lf,%lf %[^\n]", &Mass_s[k], &Mass_dm[k], temp);
		fscanf(outf, "%lf,%lf %[^\n]", &eps_s[k], &eps_dm[k], temp);
		fscanf(outf, "%lf %[^\n]", &alpha_glx[k], temp);
		fscanf(outf, "%lf,%lf,%lf %[^\n]", &X_glx[k], &Y_glx[k], &Z_glx[k], temp);
		fscanf(outf, "%lf,%lf,%lf %[^\n]", &Vx_glx[k], &Vy_glx[k], &Vz_glx[k], temp);
		if (Mass_s[k] == 0.0 || N_s[k] == 0) {
			Mass_s[k] = 0.0;
			N_s[k] = 0;
		}
		if (Mass_dm[k] == 0.0 || N_dm[k] == 0) {
			Mass_dm[k] = 0.0;
			N_dm[k] = 0;
		}

		mp_s[k] = (N_s[k] > 0)
			? Mass_s[k] / N_s[k]
			: 0.0;
		mp_dm[k] = (N_dm[k] > 0)
			? Mass_dm[k] / N_dm[k]
			: 0.0;

		Ns += N_s[k];
		Ndm += N_dm[k];
		alpha_glx[k] *= DEG2RAD;
	}

	NN = Ns + Ndm;
	printf("NN = %d, Ns = %d, Ndm = %d\n", NN, Ns, Ndm);
	printf("mp_s[0] = %g, mp_dm[0] = %g \n", mp_s[0], mp_dm[0]);

	return std::make_tuple(
		M_glx,
		Ns,
		Ndm,
		NN,
		N_s,
		N_dm,
		Mass_s,
		Mass_dm,
		mp_s,
		mp_dm,
		X_glx,
		Y_glx,
		Z_glx,
		Vx_glx,
		Vy_glx,
		Vz_glx,
		alpha_glx,
		eps_s,
		eps_dm
	);
}

tl::expected<KhrapovStartGalaxies, std::string>
parse_khrapov_start_galaxies(
    const fs::path& path,
    GalaxyInputFormat input_format
)
{
	char temp[FILENAME_MAX];

    std::string path_str = path.string();
    if (!fs::exists(path) || !fs::is_regular_file(path)) {
        return tl::make_unexpected<std::string>("parse_khrapov_start_galaxies: invalid path");
    }

	FILE* outf = fopen(path_str.c_str(), "r");
    if (!outf) {
        return tl::make_unexpected<std::string>("parse_khrapov_start_galaxies: failed to open file");
    }

    unsigned M_glx = 0;
	fscanf_s(outf, "%u%[^\n]", &M_glx, temp, sizeof(temp));

    KhrapovStartGalaxies galaxies(static_cast<size_t>(M_glx));
    for (auto& galaxy : galaxies) {
        unsigned k_glx = 0;
		fscanf_s(outf, "%u%[^\n]", &k_glx, temp, sizeof(temp));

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

            s.name = "S";
            dm.name = "DM";

            fscanf_s(outf, "%d,%d%[^\n]", &s.N, &dm.N, temp, sizeof(temp));
            fscanf_s(outf, SPEC_READ_REAL "," SPEC_READ_REAL "%[^\n]", &s.mass, &dm.mass,   temp, sizeof(temp));
            fscanf_s(outf, SPEC_READ_REAL "," SPEC_READ_REAL "%[^\n]", &s.eps,  &dm.eps,    temp, sizeof(temp));
        } break;

        case GalaxyInputFormat::Khrapov_SPH_SGDM: {
            galaxy.resize(3);

            auto& s = galaxy.at(0);
            auto& g = galaxy.at(1);
            auto& dm = galaxy.at(2);

            s.name = "S";
            g.name = "G";
            dm.name = "DM";

            fscanf_s(
                outf, "%d,%d,%d%[^\n]",
                &s.N, &g.N, &dm.N,
                temp, sizeof(temp)
            );
            fscanf_s(
                outf, SPEC_READ_REAL "," SPEC_READ_REAL "," SPEC_READ_REAL "%[^\n]",
                &s.mass, &g.mass, &dm.mass,
                temp, sizeof(temp)
            );
            fscanf_s(
                outf, SPEC_READ_REAL "," SPEC_READ_REAL "," SPEC_READ_REAL "%[^\n]",
                &s.eps, &g.eps, &dm.eps,
                temp, sizeof(temp)
            );

        } break;

        default:
            return tl::make_unexpected<std::string>("parse_khrapov_start_galaxies: unexpected galaxy input format");
        }
    }
    return galaxies;
}

} // namespace rrgsim::io