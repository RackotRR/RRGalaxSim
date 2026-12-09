#pragma once
#include <memory>
#include <co_types.h>
#include <co_grid_context.cuh>
#include <m_common_mesh_solver.cuh>
#include <m_mesh_solver_polar.cuh>
#include <RR/CUDA/CuCommon.cuh>

namespace rrgsim::processor {

    struct ProjectionGridContext_ {
        RR::CUDA::CuDarray<real> surface_density_diff_;
        RR::CUDA::CuDarray<real> r_avg_surface_density_;
    };
    using sProjectionGridContext_ = std::shared_ptr<ProjectionGridContext_>;

    inline sProjectionGridContext_
    initialize_projection_grid_context(
        const rrgsim::common::PolarGridInfo& polar_grid_info
    )
    {
        auto context = std::make_shared<ProjectionGridContext_>();
        context->r_avg_surface_density_ = RR::CUDA::CuDarray<real>(
            polar_grid_info.nr
        );
        context->surface_density_diff_ = RR::CUDA::CuDarray<real>(
            rrgsim::common::get_grid_size(polar_grid_info)
        );
        return context;
    }

    class ProjectionPolarMeshSolver : public rrgsim::mesh::polar::PolarMeshSolver {
    public:
        void calc_surface_density(
            sProjectionGridContext_ proj_,
            rrgsim::common::sGridContext_ grid_
        );
    };

    namespace detail {
        __global__ void calc_avg_surface_density_(
            const real* __restrict__ cell_surface_density_,
            real* __restrict__ r_avg_cell_surface_density_
        );

        __global__ void calc_surface_density_diff_(
            const real* cell_surface_density_,
            const real* __restrict__ r_avg_cell_surface_density_,
            real* cell_surface_density_diff_
        );
    } // namespace detail

} // namespace rrgsim::processor