#pragma once
#include <vector>
#include <numeric>
#include <memory>
#include <co_types.h>
#include <co_particles_context.cuh>
#include <RR/CUDA/CuCommon.cuh>

namespace rrgsim::processor {

enum class ComponentType {
    Default,
    Stars,
    DarkMatter,
    Gas
};

struct ParticlesComponent {
    ComponentType type;
    std::vector<real3> pos;
    std::vector<real3> vel;
    std::vector<real> mass;
    size_t ntotal;
};
using ParticlesComponents = std::vector<ParticlesComponent>;

struct ProjectionParticlesContext_;
using sProjectionParticlesContext_ = std::shared_ptr<ProjectionParticlesContext_>;

struct ProjectionParticlesContext_{
    RR::CUDA::CuDarray<real3> pos_;
    RR::CUDA::CuDarray<real3> vel_;
    RR::CUDA::CuDarray<real> mass_;
    rrgsim::common::ParticlesInfo info;

    static sProjectionParticlesContext_ from_components(const ParticlesComponents& components) {
        sProjectionParticlesContext_ particles_ = std::make_shared<ProjectionParticlesContext_>();

        size_t ntotal = std::accumulate(
            components.begin(),
            components.end(),
            0ull,
            [](size_t sum, const ParticlesComponent& component) {
                return sum + component.ntotal;
            }
        );

        particles_->info.ntotal = ntotal;
        particles_->pos_ = RR::CUDA::CuDarray<real3>(ntotal);
        particles_->vel_ = RR::CUDA::CuDarray<real3>(ntotal);
        particles_->mass_ = RR::CUDA::CuDarray<real>(ntotal);

        size_t ncopied = 0;
        for (const auto& component : components) {
            cudaMemcpy(
                (real3*)particles_->pos_ + ncopied,
                component.pos.data(),
                sizeof(real3) * component.ntotal,
                cudaMemcpyHostToDevice
            );

            cudaMemcpy(
                (real3*)particles_->vel_ + ncopied,
                component.vel.data(),
                sizeof(real3) * component.ntotal,
                cudaMemcpyHostToDevice
            );

            cudaMemcpy(
                (real*)particles_->mass_ + ncopied,
                component.mass.data(),
                sizeof(real) * component.ntotal,
                cudaMemcpyHostToDevice
            );

            ncopied += component.ntotal;
        }

        return particles_;
    }
};

} // namespace rrgsim::processor