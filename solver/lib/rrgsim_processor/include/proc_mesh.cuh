#pragma once
#include <co_types.h>
#include <vector>
#include <memory>
#include <RR/CUDA/CuCommon.cuh>
#include "proc_particles.cuh"

namespace rrgsim::processor {

    struct ProjectionGridContext_ {
        RR::CUDA::CuDarray<real> surface_density_;
    };
    using sProjectionGridContext_ = std::shared_ptr<ProjectionGridContext_>;
    struct ProjectionGridContext {
        real time = 0.; // current time
        size_t iter = 0; // current iteration

        std::vector<real> surface_density;
        // std::vector<real3> vel;

        void fill_device_data(
            const sProjectionGridContext_ grid_
        ) {
            grid_->surface_density_.to_vector(this->surface_density);
        }
    };

    void convert_particles_to_grid(
        const sProjectionParticlesContext_ particles_,
        sProjectionGridContext_ grid_
    );

    namespace detail {

        __global__ void collect_particles_on_polar_cells_(
            const real3* __restrict__ pos_,
            const real* __restrict__ mass_,
            real* __restrict__ cell_rho_
        );

    } // namespace detail

} // namespace rrgsim::processor