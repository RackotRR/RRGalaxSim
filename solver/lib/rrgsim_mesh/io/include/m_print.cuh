#pragma once
#include <co_grid_context.cuh>

namespace rrgsim::mesh::io {

void print_acc_projection(
    rrgsim::common::sGridContext grid_context
);
void print_grav_projection(
    rrgsim::common::sGridContext grid_context,
    tl::optional<std::string> subdir = "grav_grid"
);
void print_mass_projection(
    rrgsim::common::sGridContext grid_context
);

void print_grid_structure_r(
    const rrgsim::common::SphGridInfo& sph_grid,
    const tl::optional<std::string>& subdir
);
void print_grid_structure_theta(
    const rrgsim::common::SphGridInfo& sph_grid,
    const tl::optional<std::string>& subdir
);
void print_grid_structure_phi(
    const rrgsim::common::SphGridInfo& sph_grid,
    const tl::optional<std::string>& subdir
);
void print_grid_structure(
    const rrgsim::common::GridInfoVariant& gi
);

} // namespace rrgsim::mesh::io