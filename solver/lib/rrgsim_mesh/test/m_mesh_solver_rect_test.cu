#include "MereTDD/MereTDD.h"
#include "m_mesh_solver_test.cuh"

namespace {

using rrgsim::common::RectGridInfo;

// Конструирование корректно заполненного описания равномерной 3D-сетки
RectGridInfo make_test_rect_grid_info(int nx = 32, real sim_l = static_cast<real>(10.0), real bc_l = static_cast<real>(3.0)) {
    RectGridInfo gi{};
    gi.nx = nx;
    gi.sim_l = sim_l;
    gi.bc_l = bc_l;
    gi.domain_l = sim_l + static_cast<real>(2.0) * bc_l;
    gi.dx = gi.domain_l / static_cast<real>(nx);
    gi.domain_min = -static_cast<real>(0.5) * gi.domain_l;
    gi.domain_max =  static_cast<real>(0.5) * gi.domain_l;
    return gi;
}


} // namespace

// ============================================================================
// 1. Тесты построения клеточной структуры (assign_particles_to_cells)
// ============================================================================

TEST("RectMeshSolver: particle assignment conserves total particle count and cell indexing") {
    const RectGridInfo gi = make_test_rect_grid_info(16, static_cast<real>(10.0), static_cast<real>(3.0));
    rrgsim::mesh::test::check_particle_assignment(gi);
}


// ============================================================================
// 2. Тесты консервативности массы и моментов (deposit_mass)
// ============================================================================

TEST("RectMeshSolver: single particle mass conservation at cell center, face, edge, vertex, and general point") {
    const RectGridInfo gi = make_test_rect_grid_info();
    auto mesh_helper = rrgsim::mesh::make_mesh_helper(gi);

    const real3 center = mesh_helper->cell_center(16, 16, 16);
    const std::vector<real3> test_positions = {
        // центр ячейки
        center,
        // грань ячейки
        real3{center.x + static_cast<real>(0.5) * gi.dx, center.y, center.z},
        // ребро
        real3{center.x + static_cast<real>(0.5) * gi.dx, center.y + static_cast<real>(0.5) * gi.dx, center.z},
        // общая вершина 8 ячеек
        real3{static_cast<real>(0.0), static_cast<real>(0.0), static_cast<real>(0.0)},
        // произвольная точка
        real3{center.x + static_cast<real>(0.23) * gi.dx,
              center.y - static_cast<real>(0.41) * gi.dx,
              center.z + static_cast<real>(0.17) * gi.dx}
    };

    rrgsim::mesh::test::check_single_particle_mass_conservation(
        test_positions,
        gi
    );
}

TEST("RectMeshSolver: volume conservation") {
    const RectGridInfo gi = make_test_rect_grid_info();
    rrgsim::mesh::test::check_volume_conservation(gi);
}

TEST("RectMeshSolver: cloud mass and center-of-mass conservation (0th and 1st moments)") {
    const RectGridInfo gi = make_test_rect_grid_info();
    rrgsim::mesh::test::check_cloud_mass_and_center_of_mass_conservation(gi);
}

TEST("RectMeshSolver: Grid-to-Particle preserves constant potential and acceleration fields") {
    const RectGridInfo gi = make_test_rect_grid_info();
    rrgsim::mesh::test::check_mesh_to_particles_constant_fields(gi);
}

TEST("RectMeshSolver: Adjoint consistency (energy conservation) between deposit_mass and G2P") {
    const RectGridInfo gi = make_test_rect_grid_info();
    rrgsim::mesh::test::check_potential_energy_conservation(gi);
}

TEST("RectMeshSolver: grav by center of mass") {
    const RectGridInfo gi = make_test_rect_grid_info();
    rrgsim::mesh::test::check_grav_by_center_of_mass(gi);
}

TEST("RectMeshSolver: Zero net force (momentum conservation) for symmetric particle distribution") {
    const RectGridInfo gi = make_test_rect_grid_info();
    rrgsim::mesh::test::check_momentum_conservation_for_symmetric_particles(gi);
}