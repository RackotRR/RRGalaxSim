#pragma once
#include <RR/CUDA/CuCommon.cuh>

#include <memory>
#include <vector>

#include <rrgsim_tl.h>

#include <co_device_structs.cuh>
#include <co_particles.h>
#include <co_types.h>

namespace rrgsim::common {
    using RR::CUDA::CuDarray;

    // Данные, содержащиеся в дампах
    struct ParticlesData_ {
        CuDarray<real3> pos_; // particles position (GPU)
        CuDarray<real3> vel_; // particles velocity (GPU)
        CuDarray<real> mass_; // particles masses (GPU)
        CuDarray<real> soft2_; // particles softening squared (GPU)

        ParticlesInfo info;
    };

    // контекст расчёта на GPU
    struct ParticlesContext_ : ParticlesData_ {
        real time = 0.; // current time
        size_t iter = 0; // current iteration

        CuDarray<real3> vel_predicted_; // particles velocity predicted (GPU)
        CuDarray<real3> acc_; // particles acceleration (GPU)
        CuDarray<real> grav_; // particles gravitational potential (GPU)
    };
    using sParticlesData_ = std::shared_ptr<ParticlesData_>;
    using sParticlesContext_ = std::shared_ptr<ParticlesContext_>;

    // контекст для пост-процессинга на CPU (данные, которые копируются с шагом dt_save)
    struct ParticlesContext {
        real time = 0.;
        size_t iter = 0;

        std::vector<real3> pos;
        std::vector<real3> vel;
        std::vector<real3> acc;
        std::vector<real> mass;
        std::vector<real> grav;

        void fill_device_data(
            const sParticlesContext_& context_
        );
    };
    using sParticlesContext = std::shared_ptr<ParticlesContext>;

    // Упрощённый вариант контекста частиц (для проекции на сетку)
    sParticlesData_
    initialize_particles_data_(
        const common::ParticlesData& particles_data
    );

    // Полный контекст частиц (позволяет выполнять интегрирование по времени)
    sParticlesContext_
    initialize_particles_context_(
        const common::ParticlesData& particles_data
    );

    sParticlesContext
    initialize_particles_context(
        common::ParticlesData particles_data
    );

} // namespace rrgsim::common