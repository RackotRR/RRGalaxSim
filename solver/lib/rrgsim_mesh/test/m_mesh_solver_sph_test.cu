#include "MereTDD/MereTDD.h"
#include "m_mesh_solver_test.cuh"

namespace {

using rrgsim::common::SphGridInfo;
using rrgsim::mesh::sph::cell_center_r;
using rrgsim::mesh::sph::cell_center_theta;
using rrgsim::mesh::sph::cell_center_phi;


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