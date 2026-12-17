#include "MereTDD/MereTDD.h"
#include "m_mesh_solver_test.cuh"

namespace {

using rrgsim::common::SphGridInfo;
using rrgsim::mesh::sph::cell_center_r;
using rrgsim::mesh::sph::cell_center_theta;
using rrgsim::mesh::sph::cell_center_phi;
using rrgsim::mesh::sph::sph_index;


// Конструирование корректно заполненного описания равномерной 3D-сетки
SphGridInfo make_test_sph_grid_info(
    int nr = 32,
    int nt = 42,
    int np = 52,
    real radius_max = static_cast<real>(5.0)
) {
    SphGridInfo gi{};
    gi.nr = nr;
    gi.nt = nt;
    gi.np = np;
    gi.proj_r_degree = static_cast<real>(1.5);
    gi.radius_max = radius_max;
    return gi;
}


} // namespace

TEST("SphMeshSolver: particle assignment conserves total particle count and cell indexing") {
    const SphGridInfo gi = make_test_sph_grid_info();
    rrgsim::mesh::test::check_particle_assignment(gi);
}

TEST("SphMeshSolver: single particle mass conservation at cell center, face, edge, vertex, and general point") {
    const SphGridInfo gi = make_test_sph_grid_info();
    auto mesh_helper = rrgsim::mesh::make_mesh_helper(gi);

    const real3 center = mesh_helper->cell_center(16, 16, 16);
    const auto& [r, theta, phi] = center;

    const std::vector<real3> test_positions = {
        // центр ячейки
        mesh_helper->pos_to_rect(center),
        // грань ячейки
        mesh_helper->pos_to_rect({
            rrgsim::mesh::sph::cell_i_to_r(16, gi),
            theta,
            phi
        }),
        // ребро
        mesh_helper->pos_to_rect({
            rrgsim::mesh::sph::cell_i_to_r(16, gi),
            rrgsim::mesh::sph::cell_j_to_theta(16, gi),
            phi
        }),
        // центр системы
        real3{
            static_cast<real>(0.0),
            static_cast<real>(0.0),
            static_cast<real>(0.0)
        },
        // полюс
        mesh_helper->pos_to_rect({
            r,
            static_cast<real>(0.0),
            phi
        }),
        // произвольная точка
        real3{
            static_cast<real>(0.23) * gi.radius_max,
            static_cast<real>(0.41) * gi.radius_max,
            static_cast<real>(0.17) * gi.radius_max
        }
    };

    rrgsim::mesh::test::check_single_particle_mass_conservation(
        test_positions,
        gi
    );
}

TEST("SphMeshSolver: volume conservation") {
    const SphGridInfo gi = make_test_sph_grid_info();
    rrgsim::mesh::test::check_volume_conservation(gi);
}

TEST("SphMeshSolver: cloud mass and center-of-mass conservation (0th and 1st moments)") {
    const SphGridInfo gi = make_test_sph_grid_info(256, 256, 128);
    rrgsim::mesh::test::check_cloud_mass_and_center_of_mass_conservation(gi);
}

TEST("SphMeshSolver: Grid-to-Particle preserves constant potential and acceleration fields") {
    const SphGridInfo gi = make_test_sph_grid_info();
    rrgsim::mesh::test::check_mesh_to_particles_constant_fields(gi);
}

TEST("SphMeshSolver: Adjoint consistency (energy conservation) between deposit_mass and G2P") {
    const SphGridInfo gi = make_test_sph_grid_info();
    rrgsim::mesh::test::check_potential_energy_conservation(gi);
}

TEST("SphMeshSolver: grav by center of mass") {
    const SphGridInfo gi = make_test_sph_grid_info();
    rrgsim::mesh::test::check_grav_by_center_of_mass(gi);
}

TEST("SphMeshSolver: Zero net force (momentum conservation) for symmetric particle distribution") {
    const SphGridInfo gi = make_test_sph_grid_info();
    rrgsim::mesh::test::check_momentum_conservation_for_symmetric_particles(gi);
}


TEST("SphMeshSolver: manual test acceleration calculation") {
    using rrgsim::mesh::test::make_cloud_particles;
    using rrgsim::mesh::test::TestSimulationFixture;
    using rrgsim::mesh::test::is_close;

    SphGridInfo gi = make_test_sph_grid_info();
    gi.proj_r_degree = 1;
    gi.nt = 41;
    gi.np = 51;

    auto pdata = make_cloud_particles();

    TestSimulationFixture fix(pdata, gi);
    fix.mesh_solver->calc_grav_by_center_of_mass(fix.grid_, make_real3(0, 0, 0), 1.);
    const auto grav = fix.grid_->grav_curr_.to_vector();

    // считаем в явном виде ускорение в сферических координатах
    using rrgsim::common::BLOCK_SIZE_IN_3D;
    using rrgsim::common::OverInfo;

    dim3 threads_per_block{ BLOCK_SIZE_IN_3D, BLOCK_SIZE_IN_3D, BLOCK_SIZE_IN_3D };
    dim3 blocks_per_grid{
        static_cast<unsigned>(OverInfo::split_into_blocks(gi.nr, BLOCK_SIZE_IN_3D)),
        static_cast<unsigned>(OverInfo::split_into_blocks(gi.nt, BLOCK_SIZE_IN_3D)),
        static_cast<unsigned>(OverInfo::split_into_blocks(gi.np, BLOCK_SIZE_IN_3D))
    };

    // считаем ускорение в сферических координатах
    RR::CUDA::CuCall(rrgsim::mesh::sph::detail::calc_acceleration_field_spherical_, blocks_per_grid, threads_per_block)(
        fix.grid_->acc_,
        fix.grid_->grav_curr_
    );
    fix.grid->fill_device_data(fix.grid_);

    const auto acc_sph = fix.grid->acc;

    // считаем ускорение в декартовых координатах
    fix.mesh_solver->calc_acceleration_field(fix.grid_);
    fix.grid->fill_device_data(fix.grid_);

    const auto& acc_rect = fix.grid->acc;

    auto calc_dgrav_dr = [&grav, &gi](int i) {

        if (i >= 1 && i < gi.nr - 1) {
            // первая производная по r, центральная разность
            // должно совпадать, т.к. коэффициент проекции указали =1, сетка равномерная по r

            real rm = cell_center_r(i - 1, gi);
            real rp = cell_center_r(i + 1, gi);
            real h = rp - rm;

            // не должен зависеть от j и k
            real grav_m = grav[sph_index(i - 1, 0, 0, gi)];
            real grav_p = grav[sph_index(i + 1, 0, 0, gi)];

            real dgrav_dr = -(grav_p - grav_m) / h;
            return dgrav_dr;
        }
        // односторонние разности
        else if (i == 0) {
            real r = cell_center_r(i, gi);
            real rp = cell_center_r(i + 1, gi);
            real h = rp - r;
            real grav_m = grav[sph_index(i, 0, 0, gi)];
            real grav_p = grav[sph_index(i + 1, 0, 0, gi)];
            real dgrav_dr = -(grav_p - grav_m) / h;
            return dgrav_dr;
        }
        else if (i == gi.nr - 1) {
            real r = cell_center_r(i, gi);
            real rm = cell_center_r(i - 1, gi);
            real h = r - rm;
            real grav_m = grav[sph_index(i - 1, 0, 0, gi)];
            real grav_p = grav[sph_index(i, 0, 0, gi)];
            real dgrav_dr = -(grav_p - grav_m) / h;
            return dgrav_dr;
        }
        else {
            CONFIRM_TRUE(false);
            return real(0);
        }
    };

    // radial acceleration
    {
        // это направление в плоскости XY, т.к. nt нечётное
        int j = gi.nt / 2;

        for (int i = 0; i < gi.nr; ++i) {
            real dgrav_dr = calc_dgrav_dr(i);

            for (int k = 0; k < gi.np; ++k) {
                const auto [dgrav_dr_grid, dgrav_dtheta_grid, dgrav_dphi_grid] = acc_sph[sph_index(i, j, k, gi)];
                CONFIRM_TRUE(is_close(dgrav_dr, dgrav_dr_grid));
                CONFIRM_TRUE(is_close(0., dgrav_dtheta_grid)); // т.к. центр масс в 0
                CONFIRM_TRUE(is_close(0., dgrav_dphi_grid));   // т.к. центр масс в 0

                const real phi_k = cell_center_phi(k, gi);
                const real dgrav_dx = dgrav_dr * cos(phi_k); // остальные компоненты равны 0
                const real dgrav_dy = dgrav_dr * sin(phi_k); // остальные компоненты равны 0
                const real dgrav_dz = 0;

                real dgrav_dx_grid = acc_rect[sph_index(i, j, k, gi)].x;
                real dgrav_dy_grid = acc_rect[sph_index(i, j, k, gi)].y;
                real dgrav_dz_grid = acc_rect[sph_index(i, j, k, gi)].z;
                CONFIRM_TRUE(is_close(dgrav_dx, dgrav_dx_grid));
                CONFIRM_TRUE(is_close(dgrav_dy, dgrav_dy_grid));
                CONFIRM_TRUE(is_close(dgrav_dz, dgrav_dz_grid));
            }
        }

    }

    for (size_t index = 0; index < fix.total_cells(); ++index) {
        real dgrav_dtheta = acc_sph[index].y;
        real dgrav_dphi = acc_sph[index].z;
        CONFIRM_TRUE(is_close(dgrav_dtheta, 0.));
        CONFIRM_TRUE(is_close(dgrav_dphi, 0.));
    }

}