#pragma once
#include <m_common_mesh_solver.cuh>

namespace rrgsim::mesh::polar {
    using rrgsim::common::polar_grid_info_;
    using rrgsim::common::PolarGridInfo;

    class PolarMeshSolver : public MeshProjectionSolver {
    public:
        const PolarGridInfo& grid_info(
            const rrgsim::common::GridInfoVariant& gi
        );
        void init_solver(
            const rrgsim::common::GridInfoVariant& gi
        ) override;
    protected:

        void assign_particles_to_cells(
            const rrgsim::common::OverInfo& over,
            const sParticlesData_ particles_,
            sGridContext_ grid_
        ) override;

        void deposit_mass(
            const rrgsim::common::OverInfo& over,
            const sParticlesData_ particles_,
            sGridContext_ grid_
        ) override;
    };

    namespace detail {
        using rrgsim::common::detail::CellInfo;

        __global__ void assign_particles_to_cells_polar_(
            const real3* __restrict__ pos_,
            CellInfo* __restrict__ cell_info_
        );

        __device__ rrgsim::mesh::DataCIC2
        deposit_CIC_polar_(
            const real3& pos
        );

        __global__ void deposit_real_CIC_polar_(
            const real3* __restrict__ particle_pos,
            const real*  __restrict__ particle_real,
            real*        __restrict__ cell_real
        );

        __global__ void mass_to_density_polar_(
            real* cell_rho
        );
    } // namespace detail

} // namespace rrgsim::mesh::polar