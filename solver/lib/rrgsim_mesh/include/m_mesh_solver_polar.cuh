#pragma once
#include <m_common_mesh_solver.cuh>

namespace rrgsim::mesh::polar {
    using rrgsim::common::polar_grid_info_;
    using rrgsim::common::PolarGridInfo;

    class PolarMeshSolver : public MeshProjectionSolver {
    public:
        const PolarGridInfo& grid_info(
            const sGridContext_& grid_
        );
    protected:
        void init(
            const sGridContext_ grid_
        ) override;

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

} // namespace rrgsim::mesh::polar