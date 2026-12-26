#pragma once
#include <co_types.h>
#include <co_device_utils.cuh>
#include <co_device_structs.cuh>

namespace rrgsim::mesh::sph {
    using rrgsim::common::SphGridInfo;
    using rrgsim::common::sph_grid_info_;

    inline __host__ __device__
    real normalize_two_pi(
        real phi
    )
    {
        return phi < 0
            ? phi + TWO_PI
            : phi;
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

    // Декартовы координаты в сферические
    inline __host__ __device__
    real3 coord_spherical_to_rect(
        const real3& p
    )
    {
        const auto& [r, theta, phi] = p;
        real sin_theta, cos_theta;
        real sin_phi, cos_phi;
        sincos(theta, &sin_theta, &cos_theta);
        sincos(phi, &sin_phi, &cos_phi);
        return make_real3(
            r * sin_theta * cos_phi,
            r * sin_theta * sin_phi,
            r * cos_theta
        );
    }

    // обратное преобразование сферических координат в вычислительные [0,1]
    inline __host__ __device__
    real3 coord_spherical_to_uniform(
        const real3& sph,
        const SphGridInfo& sph_grid_info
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
        return coord_spherical_to_uniform(sph, sph_grid_info_);
    }

    // координата ребра ячейки по r (ближе к центру)
    template<typename GridInfoType>
    inline __host__ __device__
    real cell_i_to_r(
        real i,
        const GridInfoType& grid_info
    )
    {
        // x = i / Nr,  r = R * x^p
        const real x = i / static_cast<real>(grid_info.nr);
        return grid_info.radius_max * pow(x, grid_info.proj_r_degree);
    }
    inline __device__
    real cell_i_to_r_(real i) {
        return cell_i_to_r(i, sph_grid_info_);
    }
    // координата центра ячейки по r (центр по x, по r не является центром из-за сгущения)
    template<typename GridInfoType>
    __host__ __device__
    real cell_center_r(
        int i,
        const GridInfoType& grid_info
    ) {
        return cell_i_to_r(i + 0.5, grid_info);
    }
    inline __device__
    real cell_center_r_(int i) {
        return cell_center_r(i, sph_grid_info_);
    }

    // координата ребра ячейки по theta (ближе к северу)
    inline __host__ __device__
    real cell_j_to_theta(
        real j,
        const SphGridInfo& sph_grid_info
    )
    {
        const real x = j / static_cast<real>(sph_grid_info.nt);
        return HALF_PI + asin(
            rrgsim::common::clamp(2 * x - 1, -1., 1.)
        );
    }
    inline __device__
    real cell_j_to_theta_(real j) {
        return cell_j_to_theta(j, sph_grid_info_);
    }
    inline __host__ __device__
    real cell_center_theta(
        int j,
        const SphGridInfo& sph_grid_info
    ) {
        // x = (j + 1/2) / Nt
        // theta = pi/2 + arcsin(2*x - 1)
        return cell_j_to_theta(j + 0.5, sph_grid_info);
    }
    inline __device__
    real cell_center_theta_(int j) {
        return cell_center_theta(j, sph_grid_info_);
    }


    // координата ребра ячейки по phi
    template<typename GridInfoType>
    inline __host__ __device__
    real cell_k_to_phi(
        real k,
        const GridInfoType& grid_info
    )
    {
        const real x = k / static_cast<real>(grid_info.np);
        return TWO_PI * x;
    }
    template<typename GridInfoType>
    __host__ __device__
    real cell_center_phi(
        int k,
        const GridInfoType& grid_info
    ) {
        return cell_k_to_phi(k + 0.5, grid_info);
    }
    inline __device__
    real cell_center_phi_(int k) {
        return cell_center_phi(k, sph_grid_info_);
    }

    inline __host__ __device__
    real3 cell_center(int i, int j, int k, const SphGridInfo& gi) {
        return make_real3(
            cell_center_r(i, gi),
            cell_center_theta(j, gi),
            cell_center_phi(k, gi)
        );
    }
    inline __device__
    real3 cell_center_(int i, int j, int k) {
        return cell_center(i, j, k, sph_grid_info_);
    }

    inline __host__ __device__
    size_t sph_index(int i, int j, int k, const SphGridInfo& sph_grid_info) {
        return (size_t)i
            +  (size_t)sph_grid_info.nr * (size_t)j
            +  (size_t)sph_grid_info.nr * sph_grid_info.nt * (size_t)k;
    }
    inline __device__
    size_t sph_index_(int i, int j, int k) {
        return sph_index(i, j, k, sph_grid_info_);
    }

    inline __host__ __device__
    int3 sph_index_to_ijk(size_t index, const SphGridInfo& sph_grid_info) {
        int i = static_cast<int>(index % sph_grid_info.nr);
        int j = static_cast<int>((index / sph_grid_info.nr) % sph_grid_info.nt);
        int k = static_cast<int>(index / (sph_grid_info.nr * sph_grid_info.nt));
        return make_int3(i, j, k);
    }

    inline __host__ __device__
    real sph_cell_volume(int ri, int ti, const SphGridInfo& sph_grid_info) {
        using rrgsim::common::cube;

        const real r_in  = cell_i_to_r(ri, sph_grid_info);
        const real r_out = cell_i_to_r(ri + 1, sph_grid_info);
        // r³ = R³ · x^(3p)
        const real r3 = cube(r_out) - cube(r_in);
        const real dphi = TWO_PI / sph_grid_info.np;
        const real theta_in = cell_j_to_theta(ti, sph_grid_info);
        const real theta_out = cell_j_to_theta(ti + 1, sph_grid_info);
        return r3 * dphi * (cos(theta_in) - cos(theta_out)) * (1. / 3.);
    }

    inline __device__
    real sph_cell_volume_(int ri, int ti) {
        return sph_cell_volume(ri, ti, sph_grid_info_);
    }

    // Обрезка сингулярности для потенциала
    inline __host__ __device__
    real calc_r_min(const SphGridInfo& gi) {
        return cell_center_r(0, gi);
    }
    inline __device__
    real calc_r_min_() {
        return calc_r_min(sph_grid_info_);
    }

} // namespace rrgsim::mesh::sph
