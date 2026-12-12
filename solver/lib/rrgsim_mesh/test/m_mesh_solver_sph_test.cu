#include "MereTDD/MereTDD.h"
#include "m_mesh_solver_test.cuh"

namespace {

using rrgsim::common::SphGridInfo;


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

// ============================================================================
// 1. Тесты построения клеточной структуры (assign_particles_to_cells)
// ============================================================================

TEST("SphMeshSolver: particle assignment conserves total particle count and cell indexing") {
    const SphGridInfo gi = make_test_sph_grid_info();
    rrgsim::mesh::test::check_particle_assignment(gi);
}

