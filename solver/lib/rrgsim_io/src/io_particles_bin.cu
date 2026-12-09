#include <fstream>
#include <fmt/format.h>
#include <spdlog/spdlog.h>

#include "io_particles_bin.cuh"

namespace rrgsim::io {

    tl::expected<void, std::string>
    write_particles_dump(
        const rrgsim::common::sParticlesContext context,
        const fs::path& dump_dir
    )
    {
        spdlog::info("Write particles dump. Time: {:.5f}", context->time);

        try {
            std::string dump_name = fmt::format("S_{:>5d}.bin", context->iter);
            std::ofstream stream{ dump_dir / dump_name, std::ios::binary };

            const size_t N = context->pos.size();
            const double time = context->time;

            stream.write(reinterpret_cast<const char*>(&N), sizeof(N));
            stream.write(reinterpret_cast<const char*>(&time), sizeof(time));

            stream.write(reinterpret_cast<const char*>(context->pos.data()), sizeof(real3) * N);
            stream.write(reinterpret_cast<const char*>(context->vel.data()), sizeof(real3) * N);

            return tl::expected<void, std::string>{};
        }
        catch(const std::exception& ex) {
            return tl::make_unexpected(
                fmt::format("Can't write particles dump: {}", ex.what())
            );
        }
    }

    tl::expected<ParticlesData, std::string>
    read_particles_dump(
        const IniGalaxyData& ini_galaxy_data,
        size_t iteration,
        const fs::path& dump_dir
    )
    {
        spdlog::info("Read particles dump");

        try {
            std::string dump_name = fmt::format("S_{:>5d}.bin", iteration);
            std::ifstream stream{ dump_dir / dump_name, std::ios::binary };

            size_t N = 0;
            double time = 0;

            stream.read(reinterpret_cast<char*>(&N), sizeof(N));
            stream.read(reinterpret_cast<char*>(&time), sizeof(time));

            const real particle_mass = ini_galaxy_data.mass_star / N;
            const real particle_soft2 = ini_galaxy_data.soft_star * ini_galaxy_data.soft_star;

            ParticlesData particles_data;
            particles_data.info.ntotal = N;
            particles_data.mass.resize(N, particle_mass);
            particles_data.soft2.resize(N, particle_soft2);
            particles_data.pos.resize(N);
            particles_data.vel.resize(N);

            stream.read(reinterpret_cast<char*>(particles_data.pos.data()), sizeof(real3) * N);
            stream.read(reinterpret_cast<char*>(particles_data.vel.data()), sizeof(real3) * N);

            return particles_data;
        }
        catch(const std::exception& ex) {
            return tl::make_unexpected(
                fmt::format("Can't read particles dump: {}", ex.what())
            );
        }
    }

    tl::expected<ParticlesData, std::string>
    read_particles_dump_khrapov(
        const KhrapovStartGalaxies& khrapov_start_galaxies,
        size_t iteration,
        const fs::path& bin_dir
    )
    {
        spdlog::info("Read particles dump in Khrapov format");
        spdlog::debug("Iteration: {}, dir: {}", iteration, bin_dir.string());

        auto calc_component_n = [&khrapov_start_galaxies](
            const std::string& component_name
        ) {
            size_t sum = 0;
            for (const auto& galaxy : khrapov_start_galaxies) {
                for (const auto& component : galaxy) {
                    if (component.name == component_name) {
                        sum += component.N;
                    }
                }
            }
            return sum;
        };

        try {
            ParticlesData particles_data;

            // считаем общее количество частиц
            const size_t n_s = calc_component_n(COMPONENT_STAR);
            const size_t n_g = calc_component_n(COMPONENT_GAS);
            const size_t n_dm = calc_component_n(COMPONENT_DARK_MATTER);
            const size_t N = n_s + n_g + n_dm;
            spdlog::debug("N galaxies: {}; N particles total:", khrapov_start_galaxies.size(), N);

            // счётчик частиц в particles_data
            size_t i = 0;

            // выделяем память под все
            particles_data.info.ntotal = N;
            particles_data.pos.resize(N);
            particles_data.vel.resize(N);
            particles_data.mass.resize(N);
            particles_data.soft2.resize(N);

            auto parse_particle_SDM = [&](std::istream& stream) {
                stream.read(reinterpret_cast<char*>(&particles_data.pos[i].x), sizeof(real));
                stream.read(reinterpret_cast<char*>(&particles_data.pos[i].y), sizeof(real));
                stream.read(reinterpret_cast<char*>(&particles_data.pos[i].z), sizeof(real));
                stream.read(reinterpret_cast<char*>(&particles_data.vel[i].x), sizeof(real));
                stream.read(reinterpret_cast<char*>(&particles_data.vel[i].y), sizeof(real));
                stream.read(reinterpret_cast<char*>(&particles_data.vel[i].z), sizeof(real));
                stream.read(reinterpret_cast<char*>(&particles_data.mass[i]), sizeof(real));
                ++i;
            };
            auto parse_particle_G = [&](std::istream& stream) {
                // эти данные мне пока не нужны:
                [[maybe_unused]] real rho;
                [[maybe_unused]] real u;
                [[maybe_unused]] int sph_ind;

                stream.read(reinterpret_cast<char*>(&particles_data.pos[i].x), sizeof(real));
                stream.read(reinterpret_cast<char*>(&particles_data.pos[i].y), sizeof(real));
                stream.read(reinterpret_cast<char*>(&particles_data.pos[i].z), sizeof(real));
                stream.read(reinterpret_cast<char*>(&rho), sizeof(real));
                stream.read(reinterpret_cast<char*>(&particles_data.vel[i].x), sizeof(real));
                stream.read(reinterpret_cast<char*>(&particles_data.vel[i].y), sizeof(real));
                stream.read(reinterpret_cast<char*>(&particles_data.vel[i].z), sizeof(real));
                stream.read(reinterpret_cast<char*>(&u), sizeof(real));
                stream.read(reinterpret_cast<char*>(&particles_data.mass[i]), sizeof(real));
                stream.read(reinterpret_cast<char*>(&sph_ind), sizeof(int));
                ++i;
            };

            auto read_component = [&](const std::string& component_name, size_t target_n) {
                const std::string dump_name = fmt::format("{}_{:>5d}.bin", component_name, iteration);
                const fs::path bin_path = bin_dir / dump_name;
                if (!fs::exists(bin_path) || !fs::is_regular_file(bin_path)) {
                    throw std::runtime_error{ fmt::format("Invalid path: {}", bin_path.string()) };
                }

                std::ifstream stream{ bin_dir / dump_name, std::ios::binary };
                if (!stream) {
                    throw std::runtime_error{ fmt::format("Can't open bin file: {}", bin_path.string()) };
                }

                int n = 0;
                double time = 0;
                stream.read(reinterpret_cast<char*>(&n), sizeof(n));
                stream.read(reinterpret_cast<char*>(&time), sizeof(time));
                spdlog::info("Read {}. File time : {}. File N : {}", component_name, time, n);

                // количество частиц в файле и в конфиге может различаться
                if (n != target_n) {
                    throw std::runtime_error{
                        fmt::format("N component {} mismatch! Expected: {}, meet: {}", component_name, target_n, n)
                    };
                }

                // заполняем soft. память уже выделена, остальные параметры будут заполнены позже
                for (const auto& galaxy : khrapov_start_galaxies) {
                    for (const auto& component : galaxy) {
                        if (component.name == component_name) {
                            const double soft2 = component.eps * component.eps;
                            std::fill_n(
                                particles_data.soft2.begin() + i,
                                component.N,
                                soft2
                            );
                        }
                    }
                }

                // подбираем функцию парсинга частиц
                std::function<void(std::istream&)> parse_func;
                if (COMPONENT_GAS == component_name) {
                    parse_func = parse_particle_G;
                }
                else {
                    parse_func = parse_particle_SDM;
                }

                // парсим частицы
                for (size_t comp_i = 0; comp_i < n; ++comp_i) {
                    parse_func(stream);
                }
            };

            if (n_s > 0) {
                read_component(COMPONENT_STAR, n_s);
            }

            if (n_g > 0) {
                read_component(COMPONENT_GAS, n_g);
            }

            if (n_dm > 0) {
                read_component(COMPONENT_DARK_MATTER, n_dm);
            }

            return particles_data;
        }
        catch (const std::exception& ex) {
            return tl::make_unexpected(
                fmt::format("Can't read particles dump: {}", ex.what())
            );
        }
    }
} // namespace rrgsim::io