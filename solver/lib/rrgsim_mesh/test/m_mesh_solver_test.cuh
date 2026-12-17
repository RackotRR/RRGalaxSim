#pragma once
#include "MereTDD/MereTDD.h"
#include <co_info_structs.h>
#include <m_mesh_utils.cuh>
#include <m_mesh_solver.cuh>
#include <m_mesh_helper.cuh>
#include <iostream>
#include <fmt/format.h>

namespace rrgsim::mesh::test {

using rrgsim::common::ParticlesData;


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
        ParticlesData pdata,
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
rrgsim::common::ParticlesData
make_cloud_particles(
    int count_per_axis = 5,
    real half_extent = static_cast<real>(3.2)
);

// ============================================================================
// 1. Тест построения клеточной структуры (assign_particles_to_cells)
// ============================================================================
void check_particle_assignment(
    const GridInfoVariant& grid_info
);

// ============================================================================
// 2. Тест консервативности массы и моментов (deposit_mass)
// ============================================================================
void check_single_particle_mass_conservation(
    const std::vector<real3> test_positions,
    const GridInfoVariant& grid_info
);

// ============================================================================
// 3. Тест на суммарный объём сетки
// ============================================================================
void check_volume_conservation(
    const GridInfoVariant& grid_info
);

// ============================================================================
// 4. Тест консервативности массы и моментов (deposit_mass)
// ============================================================================
void check_cloud_mass_and_center_of_mass_conservation(
    const GridInfoVariant& grid_info
);

// ============================================================================
// 5. Разбиение единицы (Partition of Unity) при интерполяции с сетки на частицы
// Константный потенциал и константное поле ускорений должны передаваться без искажений
// ============================================================================
void check_mesh_to_particles_constant_fields(
    const GridInfoVariant& grid_info
);

// ============================================================================
// 6: Взаимная согласованность P2G и G2P (самосопряжённость весов интерполяции)
// Для консервативных схем: sum_c (rho_c * V_c * Phi_c) == sum_p (m_p * Phi(x_p))
// ============================================================================
void check_potential_energy_conservation(
    const GridInfoVariant& gi
);


// ============================================================================
// 7: Распределение гравитационного потенциала для центра масс
// ============================================================================
void check_grav_by_center_of_mass(
    const GridInfoVariant& gi
);

// ============================================================================
// 8: Закон сохранения полного импульса (отсутствие нефизичной самосилы)
// Симметричная система частиц должна иметь нулевой суммарный импульс сил
// ============================================================================
void check_momentum_conservation_for_symmetric_particles(
    const GridInfoVariant& gi
);

} // namespace rrgsim::mesh::test