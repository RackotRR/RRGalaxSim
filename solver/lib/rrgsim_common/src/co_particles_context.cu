#include "co_particles_context.cuh"

#include <spdlog/spdlog.h>

namespace rrgsim::common {

void ParticlesContext::fill_device_data(
    const sParticlesContext_& context_
)
{
    context_->mass_.to_vector(this->mass);
    context_->vel_.to_vector(this->vel);
    context_->pos_.to_vector(this->pos);
    context_->acc_.to_vector(this->acc);
    context_->grav_.to_vector(this->grav);
    this->time = context_->time;
    this->iter = context_->iter;
}

sParticlesData_
initialize_particles_data_(
    const common::ParticlesData& particles_data
)
{
    spdlog::debug("Initialize device particles data");
    sParticlesContext_ context = std::make_shared<ParticlesContext_>();
    context->pos_ = particles_data.pos;
    context->vel_ = particles_data.vel;
    context->mass_ = particles_data.mass;
    context->soft2_ = particles_data.soft2;
    context->info = particles_data.info;
    RR::CUDA::CuCopyToSymbol(context->info, rrgsim::common::particles_info_, RR::CUDA::ToDevice);
    spdlog::info("initialize_particles_data_: GPU memory occupied now - {} MB", CuDarray<real>::get_total_allocated_mb());
    return context;
}

sParticlesContext_
initialize_particles_context_(
    const common::ParticlesData& particles_data
)
{
    spdlog::debug("Initialize device particles context");

    sParticlesContext_ context = std::make_shared<ParticlesContext_>();
    context->pos_ = particles_data.pos;
    context->vel_ = particles_data.vel;
    context->mass_ = particles_data.mass;
    context->soft2_ = particles_data.soft2;

    const size_t N = particles_data.info.ntotal;

    context->acc_ = CuDarray<real3>(N);
    context->vel_predicted_ = CuDarray<real3>(N);
    context->grav_ = CuDarray<real>(N);

    context->info = particles_data.info;
    RR::CUDA::CuCopyToSymbol(context->info, rrgsim::common::particles_info_, RR::CUDA::ToDevice);

    spdlog::info("initialize_particles_context_: GPU memory occupied now - {} MB", CuDarray<real>::get_total_allocated_mb());
    return context;
}

sParticlesContext
initialize_particles_context(
    common::ParticlesData particles_data
)
{
    spdlog::debug("Initialize host particles context");

    auto particles_context = std::make_shared<rrgsim::common::ParticlesContext>();
    particles_context->mass = std::move(particles_data.mass);
    particles_context->pos = std::move(particles_data.pos);
    particles_context->vel = std::move(particles_data.vel);
    particles_context->grav = std::vector<real>(
        particles_context->pos.size(),
        std::numeric_limits<real>::quiet_NaN()
    );
    return particles_context;
}

} // namespace rrgsim::common