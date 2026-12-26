#pragma once
#include <nbody.cuh>
#include <filesystem>

#include <co_particles_context.cuh>
#include <co_grid_context.cuh>

namespace rrgsim::conservation {

void print_conservation(
    const rrgsim::nbody::ConservationInfo& info
);

void print_conservation(
    const rrgsim::nbody::ConservationInfo& info0,
    const rrgsim::nbody::ConservationInfo& info
);

void check_bounds(
    const std::vector<real3>& particles_pos,
    const rrgsim::common::RectGridInfo& grid_info
);
void check_bounds(
    const std::vector<real3>& particles_pos,
    const rrgsim::common::SphGridInfo& grid_info
);
void check_bounds(
    const std::vector<real3>& particles_pos,
    const rrgsim::common::GridInfoVariant& grid_info
);

void print_sample_particle(
    rrgsim::common::sParticlesContext particles_context
);

} // namespace rrgsim::conservation