#pragma once
#include <vector>

namespace rrgsim::processor {

using real = double;
struct real3 {
    real x;
    real y;
    real z;
};

struct ParticlesComponent {
    std::vector<real3> pos;
    std::vector<real3> vel;
    std::vector<real> mass;
};

} // namespace rrgsim::processor