#pragma once
#include "MereTDD/MereTDD.h"
#include <co_info_structs.h>
#include <m_mesh_utils.cuh>
#include <m_mesh_solver.cuh>
#include <m_mesh_helper.cuh>

namespace rrgsim::mesh::test {


// Адаптивные допуски под float / double
constexpr real default_rtol() {
    if constexpr (std::is_same_v<real, double>) {
        return static_cast<real>(1e-10);
    } else {
        return static_cast<real>(1e-4);
    }
}

constexpr real default_atol() {
    if constexpr (std::is_same_v<real, double>) {
        return static_cast<real>(1e-11);
    } else {
        return static_cast<real>(1e-5);
    }
}

inline bool is_close(real expected, real actual, real rtol = default_rtol(), real atol = default_atol()) {
    const real diff = std::abs(expected - actual);
    const real scale = std::max(std::abs(expected), std::abs(actual));
    return diff <= (atol + rtol * scale);
}

inline bool is_close3(const real3& expected, const real3& actual, real rtol = default_rtol(), real atol = default_atol()) {
    return is_close(expected.x, actual.x, rtol, atol)
        && is_close(expected.y, actual.y, rtol, atol)
        && is_close(expected.z, actual.z, rtol, atol);
}

inline void confirm_cuda_ok() {
    cudaError_t sync_err = cudaDeviceSynchronize();
    CONFIRM(static_cast<int>(cudaSuccess), static_cast<int>(sync_err));
    cudaError_t last_err = cudaGetLastError();
    CONFIRM(static_cast<int>(cudaSuccess), static_cast<int>(last_err));
}

struct TestSimulationFixture {
    rrgsim::common::GridInfoVariant grid_info;
    rrgsim::common::sParticlesContext_ particles_ = nullptr;
    rrgsim::common::sParticlesContext particles = nullptr;
    rrgsim::common::sGridContext_ grid_ = nullptr;
    rrgsim::common::sGridContext grid = nullptr;

    rrgsim::mesh::sMeshSolver mesh_solver = nullptr;
    rrgsim::mesh::sMeshHelper mesh_helper = nullptr;

    TestSimulationFixture(
        rrgsim::common::ParticlesData pdata,
        const rrgsim::common::GridInfoVariant& gi
    ) : grid_info{ gi }
    {

        mesh_helper = rrgsim::mesh::make_mesh_helper(gi);

        pdata.info.ntotal = static_cast<int>(pdata.pos.size());
        if (pdata.vel.empty()) {
            pdata.vel.assign(pdata.pos.size(), real3{0, 0, 0});
        }
        if (pdata.soft2.empty()) {
            const real s2 = rrgsim::common::sqr(mesh_helper->characteristic_cell_size() / 2);
            pdata.soft2.assign(pdata.pos.size(), s2);
        }

        particles_ = rrgsim::common::initialize_particles_context_(pdata);
        particles  = rrgsim::common::initialize_particles_context(std::move(pdata));
        grid       = rrgsim::common::initialize_grid_context(grid_info);
        grid_      = rrgsim::common::initialize_grid_context_(grid_info);

        mesh_solver = rrgsim::mesh::make_mesh_solver(gi);
        mesh_solver->convert_particles_to_grid(particles_, grid_);
        confirm_cuda_ok();
    }

    size_t total_cells() const {
        return rrgsim::common::get_grid_size(grid_info);
    }
};


// Детерминированное неоднородное облако частиц внутри области sim_l
inline rrgsim::common::ParticlesData
make_cloud_particles(
    int count_per_axis = 5,
    real half_extent = static_cast<real>(3.2)
) {
    rrgsim::common::ParticlesData pdata;
    int idx = 0;
    for (int ix = 0; ix < count_per_axis; ++ix) {
        for (int iy = 0; iy < count_per_axis; ++iy) {
            for (int iz = 0; iz < count_per_axis; ++iz) {
                const real tx = (count_per_axis > 1)
                    ? static_cast<real>(ix) / static_cast<real>(count_per_axis - 1)
                    : static_cast<real>(0.5);
                const real ty = (count_per_axis > 1)
                    ? static_cast<real>(iy) / static_cast<real>(count_per_axis - 1)
                    : static_cast<real>(0.5);
                const real tz = (count_per_axis > 1)
                    ? static_cast<real>(iz) / static_cast<real>(count_per_axis - 1)
                    : static_cast<real>(0.5);

                // Небольшой несоизмеримый с шагом сетки сдвиг, чтобы частицы не попадали ровно в узлы
                const real jitter_x = static_cast<real>(0.137) * std::sin(static_cast<real>(idx + 1));
                const real jitter_y = static_cast<real>(0.113) * std::cos(static_cast<real>(2 * idx + 3));
                const real jitter_z = static_cast<real>(0.097) * std::sin(static_cast<real>(3 * idx + 5));

                const real x = -half_extent + static_cast<real>(2.0) * half_extent * tx + jitter_x;
                const real y = -half_extent + static_cast<real>(2.0) * half_extent * ty + jitter_y;
                const real z = -half_extent + static_cast<real>(2.0) * half_extent * tz + jitter_z;

                pdata.pos.push_back(real3{x, y, z});
                pdata.mass.push_back(static_cast<real>(0.5) + static_cast<real>(0.03) * static_cast<real>((idx % 11) + 1));
                ++idx;
            }
        }
    }
    pdata.info.ntotal = static_cast<int>(pdata.pos.size());
    return pdata;
}

// ============================================================================
// 1. Тесты построения клеточной структуры (assign_particles_to_cells)
// ============================================================================

inline void check_particle_assignment(const GridInfoVariant& grid_info) {
    auto pdata = make_cloud_particles(4, static_cast<real>(3.0));
    auto mesh_helper = rrgsim::mesh::make_mesh_helper(grid_info);

    // Добавим несколько частиц в одну и ту же ячейку для проверки атомарных инкрементов
    const real3 shared_cell_pos = mesh_helper->cell_center(7, 8, 9);
    for (int k = 0; k < 10; ++k) {
        const real offset = static_cast<real>(0.01 * k) * mesh_helper->characteristic_cell_size();
        pdata.pos.push_back(real3{
            shared_cell_pos.x + offset, // x или r
            shared_cell_pos.y, // или theta
            shared_cell_pos.z  // или phi
        });
        pdata.mass.push_back(static_cast<real>(1.0));
        ++pdata.info.ntotal;
    }

    const int expected_ntotal = static_cast<int>(pdata.pos.size());
    TestSimulationFixture fix(std::move(pdata), grid_info);

    confirm_cuda_ok();

    const size_t ncells = fix.total_cells();
    const auto cell_info = fix.grid_->cell_info_.to_vector();
    const auto p_cell_info = fix.grid_->particles_cell_info_.to_vector();

    int sum_counts = 0;
    for (size_t c = 0; c < ncells; ++c) {
        CONFIRM_TRUE(cell_info[c].count >= 0);
        if (cell_info[c].count > 0) {
            CONFIRM(sum_counts, cell_info[c].start_id);
        }
        sum_counts += cell_info[c].count;
    }
    CONFIRM(expected_ntotal, sum_counts);

    // Проверяем уникальность id_in_cell и попадание cell_id в допустимый диапазон
    std::vector<int> seen_in_cell(ncells, 0);
    for (int p = 0; p < expected_ntotal; ++p) {
        const int cell_id = p_cell_info[p].cell_id;
        const int local_id = p_cell_info[p].id_in_cell;
        CONFIRM_TRUE(cell_id >= 0 && static_cast<size_t>(cell_id) < ncells);
        CONFIRM_TRUE(local_id >= 0 && local_id < cell_info[cell_id].count);
        seen_in_cell[cell_id] += 1;
    }

    for (size_t c = 0; c < ncells; ++c) {
        CONFIRM(cell_info[c].count, seen_in_cell[c]);
    }
}

// ============================================================================
// 2. Тесты консервативности массы и моментов (deposit_mass)
// ============================================================================



} // namespace rrgsim::mesh::test