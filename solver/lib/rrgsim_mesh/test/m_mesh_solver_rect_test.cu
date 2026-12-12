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

