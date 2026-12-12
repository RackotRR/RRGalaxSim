#pragma once
#include "m_mesh_utils_sph.cuh"

namespace rrgsim::mesh::polar {

inline __host__ __device__
size_t polar_index(int i, int j, const rrgsim::common::PolarGridInfo& polar_grid_info) {
	return (size_t)i
		+  (size_t)polar_grid_info.nr * (size_t)j;
}
inline __device__
size_t polar_index_(int i, int j) {
	return polar_index(i, j, rrgsim::common::polar_grid_info_);
}

// обратное преобразование сферических координат в вычислительные [0,1]
inline __host__ __device__
real2 coord_polar_to_uniform(
	const real2& p,
	const rrgsim::common::PolarGridInfo& polar_grid_info
)
{
	const auto& [r, phi] = p;

	// r = R * x^p → x = (r/R)^(1/p)
	real xr = r > 0
		? pow(r / polar_grid_info.radius_max, 1 / polar_grid_info.proj_r_degree)
		: real(0);

	// φ = 2π k / Nφ → k = ⌊φ Nφ / 2π⌋,  с защитой от k == Nφ
	const real xp = phi / (2 * PI);

	return make_real2(
		xr,
		xp
	);
}
inline __device__
real2 coord_polar_to_uniform_(const real2& p) {
	return coord_polar_to_uniform(p, rrgsim::common::polar_grid_info_);
}

using rrgsim::mesh::sph::cell_center_r;
using rrgsim::mesh::sph::cell_center_phi;

inline __device__
real cell_center_r_(int i) {
	return cell_center_r(i, rrgsim::common::polar_grid_info_);
}
inline __device__
real cell_center_phi_(int j) {
	return cell_center_phi(j, rrgsim::common::polar_grid_info_);
}

// Декартовы координаты в сферические
inline __host__ __device__
real2 coord_rect_to_polar(
	const real3& p
)
{
	return make_real2(
		rrgsim::common::norm(p),
		rrgsim::mesh::sph::normalize_two_pi(atan2(p.y, p.x))
	);
}

} // namespace rrgsim::mesh::polar