#include "proc_mesh.cuh"
#include <co_device_structs.cuh>
#include <co_device_utils.cuh>
#include <m_mesh_utils.cuh>

namespace rrgsim::processor {

    namespace detail {

        using rrgsim::common::particles_info_;
        using rrgsim::common::polar_grid_info_;

        __global__ void collect_particles_on_polar_cells_(
            const real3* __restrict__ pos_,
            const real* __restrict__ mass_,
            real* __restrict__ cell_rho_
        )
        {
            const int i_part = threadIdx.x + blockIdx.x * blockDim.x;
            if (i_part >= particles_info_.ntotal) return;

            const real3 p = pos_[i_part];

            using rrgsim::common::sqr;
            using rrgsim::common::clamp;

            // ----- Декартовы -> Полярные -----
            auto [r, phi] = rrgsim::mesh::polar::coord_rect_to_polar(p);

            int i = clamp(
                (int)(r),
                0,
                polar_grid_info_.nr - 1
            );

            int j = (int)(phi);
            if (j >= polar_grid_info_.np) {
                j -= polar_grid_info_.np;
            }
            else if (j < 0) {
                j += polar_grid_info_.np;
            }

            const size_t i_cell = rrgsim::mesh::polar::polar_index_(i, j);

            atomicAdd(&cell_rho_[i_cell], mass_[i_part]);
        }


    } // namespace

    void convert_particles_to_grid(
        const sProjectionParticlesContext_ particles_,
        sProjectionGridContext_ grid_
    )
    {
        grid_->surface_density_.set_zero();

        auto over = rrgsim::common::OverInfo::calc(0, particles_->info.ntotal);
        RR::CUDA::CuCall(detail::collect_particles_on_polar_cells_, over.particles, over.blocks) (
            particles_->pos_,
            particles_->mass_,
            grid_->surface_density_
        );
    }

} // namespace rrgsim::processor