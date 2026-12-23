#pragma once
#include <co_sim_params.h>
#include <co_device_structs.cuh>
#include <co_particles_context.cuh>

namespace rrgsim::nbody {
    using RR::CUDA::CuDarray;
    using common::sParticlesContext;
    using common::sParticlesContext_;
    using common::BLOCK_SIZE;
    using common::SimParams;

    struct ConservationInfo {
        real time = 0;
        real Ek = 0;
        real Ep = 0;
        real3 momentum = make_real3(0., 0., 0.);
        real3 angular = make_real3(0., 0., 0.);

        real E() const {
            return Ek + Ep;
        }
    };

    ConservationInfo calc_conservation(
        sParticlesContext context
    );

    void predict_step(
        sParticlesContext_ context_,
        const SimParams& sim_params
    );

    void nbody_acceleration(
        sParticlesContext_ context_
    );

    void nbody_grav(
        sParticlesContext_ context_
    );

    void correct_step(
        sParticlesContext_ context_,
        const SimParams& sim_params
    );

    real3 calc_mass_center(
        const sParticlesContext_ context_
    );
    void shift_by_mass_center(
        sParticlesContext_ context_,
        const real3& mass_center
    );

    void find_max_acc_vel(
        sParticlesContext_ context_,
        real* max_acc_norm,
        real* max_vel_norm
    );
} // namespace rrgsim::nbody