#include "proc_mesh.cuh"
#include <co_device_structs.cuh>
#include <co_device_utils.cuh>
#include <m_mesh_utils_polar.cuh>

namespace rrgsim::processor {

    namespace detail {

        using rrgsim::common::particles_info_;
        using rrgsim::common::polar_grid_info_;

        __global__ void calc_avg_surface_density_(
            const real* __restrict__ cell_surface_density_,
            real* __restrict__ r_avg_cell_surface_density_
        )
        {
            const int ir = threadIdx.x + blockIdx.x * blockDim.x;
            if (ir >= polar_grid_info_.nr) return;

            real total = 0;
            for (int ip = 0; ip < polar_grid_info_.np; ++ip) {
                total += cell_surface_density_[rrgsim::mesh::polar::polar_index_(ir, ip)];
            }

            r_avg_cell_surface_density_[ir] = total / polar_grid_info_.np;
        }

        __global__ void calc_surface_density_diff_(
            const real* cell_surface_density_,
            const real* __restrict__ r_avg_cell_surface_density_,
            real* cell_surface_density_diff_
        )
        {
            const int ir = threadIdx.x + blockIdx.x * blockDim.x;
            const int ip = threadIdx.y + blockIdx.y * blockDim.y;
            if (ir >= polar_grid_info_.nr || ip >= polar_grid_info_.np) return;

            const size_t i_cell = rrgsim::mesh::polar::polar_index_(ir, ip);
            cell_surface_density_diff_[i_cell] = cell_surface_density_[i_cell] - r_avg_cell_surface_density_[ir];
        }
    } // namespace

    void ProjectionPolarMeshSolver::calc_surface_density(
        sProjectionGridContext_ proj_,
        rrgsim::common::sGridContext_ grid_
    )
    {
        using rrgsim::common::BLOCK_SIZE_IN_3D;
        using rrgsim::common::OverInfo;

        auto polar_info = grid_info(grid_->info);

        // считаем среднюю поверхностную плотность по r
        auto over = OverInfo::calc(polar_info.nr, 0);
        RR::CUDA::CuCall(detail::calc_avg_surface_density_, over.num_cells, over.blocks) (
            grid_->rho_,
            proj_->r_avg_surface_density_
        );

        // считаем отклонение от средней поверхностной плотности для данного радиуса
        dim3 threads_per_block{ BLOCK_SIZE_IN_3D, BLOCK_SIZE_IN_3D, BLOCK_SIZE_IN_3D };
        dim3 blocks_per_grid{
            static_cast<unsigned>(OverInfo::split_into_blocks(polar_info.nr, BLOCK_SIZE_IN_3D)),
            static_cast<unsigned>(OverInfo::split_into_blocks(polar_info.np, BLOCK_SIZE_IN_3D))
        };
        RR::CUDA::CuCall(detail::calc_surface_density_diff_, blocks_per_grid, threads_per_block) (
            grid_->rho_,
            proj_->r_avg_surface_density_,
            proj_->surface_density_diff_
        );
    }


} // namespace rrgsim::processor