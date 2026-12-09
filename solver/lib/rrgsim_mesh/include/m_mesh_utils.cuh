#pragma once
#include <co_types.h>
#include <co_device_utils.cuh>
#include <co_device_structs.cuh>

namespace rrgsim::mesh::rect {

inline __host__ __device__
size_t rect_index(int i, int j, int k, const rrgsim::common::RectGridInfo& rect_grid_info) {
	return (size_t)i
		+  (size_t)rect_grid_info.nx * (size_t)j
		+  (size_t)rect_grid_info.nx * rect_grid_info.nx * (size_t)k;
}
inline __device__
size_t rect_index_(int i, int j, int k) {
	return rect_index(i, j, k, rrgsim::common::rect_grid_info_);
}

inline __host__ __device__
real cell_center_x(
	int i,
	const rrgsim::common::RectGridInfo& rect_grid_info
) {
	return rect_grid_info.domain_min + (i + 0.5) * rect_grid_info.dx;
}
inline __device__
real cell_center_x_(int i) {
	return cell_center_x(i, rrgsim::common::rect_grid_info_);
}

} // namespace rrgsim::mesh::rect



namespace rrgsim::mesh::sph {

inline __host__ __device__
real normalize_two_pi(
	real phi
)
{
	return phi - TWO_PI * std::floor(phi / TWO_PI);
}

// Декартовы координаты в сферические
inline __host__ __device__
real3 coord_rect_to_spherical(
	const real3& p
)
{
	using rrgsim::common::sqr;

	const real rxy2 = sqr(p.x) + sqr(p.y);
	const real r    = sqrt(rxy2 + sqr(p.z));

	// θ ∈ [0, π] — полярный угол (colatitude). atan2 устойчив и при r = 0.
	const real theta = atan2(sqrt(rxy2), p.z);

	// φ ∈ [0, 2π) - долгота
	real phi = normalize_two_pi(atan2(p.y, p.x));

	return make_real3(
		r,
		theta,
		phi
	);
}

// обратное преобразование сферических координат в вычислительные [0,1]
inline __host__ __device__
real3 coord_spherical_to_uniform(
	const real3& sph,
	const rrgsim::common::SphGridInfo& sph_grid_info
)
{
	const auto& [r, theta, phi] = sph;

	// r = R * x^p → x = (r/R)^(1/p)
	real xr = r > 0
		? pow(r / sph_grid_info.radius_max, 1 / sph_grid_info.proj_r_degree)
		: real(0);

	// θ = π/2 + arcsin(2x − 1)  →  x = (1 − cos θ)/2
	const real xt = 0.5 * (1 - cos(theta));

	// φ = 2π k / Nφ → k = ⌊φ Nφ / 2π⌋,  с защитой от k == Nφ
	const real xp = phi / (2 * PI);

	return make_real3(
		xr,
		xt,
		xp
	);
}
inline __device__
real3 coord_spherical_to_uniform_(const real3& sph) {
	return coord_spherical_to_uniform(sph, rrgsim::common::sph_grid_info_);
}

template<typename GridInfoType>
__host__ __device__
real cell_center_r(
	int i,
	const GridInfoType& grid_info
) {
	// x = (i + 1/2) / Nr,  r = R * x^p
	const real x = (i + 0.5) / static_cast<real>(grid_info.nr);
	return grid_info.radius_max * pow(x, grid_info.proj_r_degree);
}
inline __device__
real cell_center_r_(int i) {
	return cell_center_r(i, rrgsim::common::sph_grid_info_);
}

inline __host__ __device__
real cell_center_theta(
	int j,
	const rrgsim::common::SphGridInfo& sph_grid_info
) {
	// x = (j + 1/2) / Nt
	// theta = pi/2 + arcsin(2*x - 1)
	const real x = (j + 0.5) / static_cast<real>(sph_grid_info.nt);
	return 0.5 * PI + asin(2 * x - 1);
}

inline __device__
real cell_center_theta_(int j) {
	return cell_center_theta(j, rrgsim::common::sph_grid_info_);
}


template<typename GridInfoType>
__host__ __device__
real cell_center_phi(
	int k,
	const GridInfoType& grid_info
) {
    const int NP = grid_info.np;
    return (real(k) + 0.5) * (TWO_PI / real(NP));
}
inline __device__
real cell_center_phi_(int k) {
	return cell_center_phi(k, rrgsim::common::sph_grid_info_);
}

inline __host__ __device__
size_t sph_index(int i, int j, int k, const rrgsim::common::SphGridInfo& sph_grid_info) {
	return (size_t)i
		+  (size_t)sph_grid_info.nr * (size_t)j
		+  (size_t)sph_grid_info.nr * sph_grid_info.nt * (size_t)k;
}
inline __device__
size_t sph_index_(int i, int j, int k) {
	return sph_index(i, j, k, rrgsim::common::sph_grid_info_);
}

} // namespace rrgsim::mesh::sph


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