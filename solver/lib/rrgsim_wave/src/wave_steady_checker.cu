#include "wave_steady_checker.cuh"
#include <m_mesh_solver.cuh>
#include <m_mesh_helper.cuh>
#include <co_info_structs.h>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace rrgsim::wave {

using rrgsim::common::BLOCK_SIZE;

namespace {

enum : int { S_RES, S_RHO, S_DIFF, S_ABS, S_COUNT };
static_assert(BLOCK_SIZE % 32 == 0 && BLOCK_SIZE <= 1024);

__device__ __forceinline__ double warp_sum(double v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, off);
    }
    return v;  // корректно в lane 0
}

__global__ void reduce_steady_sums(
    const real* __restrict__ residual,
    const real* __restrict__ u_new,
    const real* __restrict__ u_old,
    const real* __restrict__ rho,
    const real* __restrict__ volumes,
    size_t n_volumes, size_t N,
    double* sums)
{
    constexpr int NWARPS = BLOCK_SIZE / 32;
    __shared__ double shared[S_COUNT][NWARPS];

    const size_t n   = size_t(blockIdx.x) * BLOCK_SIZE + threadIdx.x;
    const int    lane = threadIdx.x & 31;
    const int    wid  = threadIdx.x >> 5;

    double v[S_COUNT] = { 0., 0., 0., 0. };
    if (n < N) {
        const double w = volumes[n % n_volumes];
        v[S_RES]  = w * fabs(double(residual[n]));
        v[S_RHO]  = w * fabs(double(rho[n]));
        v[S_DIFF] = w * fabs(double(u_new[n]) - double(u_old[n]));
        v[S_ABS]  = w * fabs(double(u_new[n]));
    }

    for (int q = 0; q < S_COUNT; ++q) {
        const double s = warp_sum(v[q]);
        if (lane == 0) shared[q][wid] = s;
    }
    __syncthreads();

    if (wid == 0) {
        for (int q = 0; q < S_COUNT; ++q) {
            const double s = warp_sum(lane < NWARPS ? shared[q][lane] : 0.);
            if (lane == 0) atomicAdd(&sums[q], s);
        }
    }
}

// 0/0 -> 0, x/0 -> inf, NaN сохраняется
double safe_ratio(double num, double den) {
    if (den == 0.) {
        return num == 0. ? 0. : std::numeric_limits<double>::infinity();
    }
    return num / den;
}

} // namespace

SteadyStateChecker::SteadyStateChecker(
    real tolerance, int hold, const Params& p)
    : tol{ tolerance }
    , hold_need{ hold }
    , sums_(S_COUNT)
{
    auto mesh_helper = rrgsim::mesh::make_mesh_helper(p.grid_info);
    this->length_ = mesh_helper->characteristic_length();
    this->rate_scale_ = this->length_ / (p.wave_params.wave_speed * p.wave_params.dt);

    if (!(length_ > 0)) {
        throw std::invalid_argument("SteadyStateChecker: bad length");
    }

    auto mesh_solver = rrgsim::mesh::make_mesh_solver(p.grid_info);
    mesh_solver->init_solver(p.grid_info);
    volumes_ = RR::CUDA::CuDarray<real>(rrgsim::common::get_grid_size(p.grid_info));
    mesh_solver->calc_volumes(volumes_);
}

SteadyError SteadyStateChecker::measure(
    const RR::CUDA::CuDarray<real>& residual,
    const RR::CUDA::CuDarray<real>& u_new,
    const RR::CUDA::CuDarray<real>& u_old,
    const RR::CUDA::CuDarray<real>& rho)
{
    const size_t N = u_new.size();
    if (residual.size() != N || u_old.size() != N || rho.size() != N) {
        throw std::runtime_error("SteadyStateChecker: arrays size mismatch");
    }
    if (N % volumes_.size() != 0) {
        throw std::runtime_error("SteadyStateChecker: bad volumes period");
    }

    const int blocks = static_cast<int>((N + BLOCK_SIZE - 1) / BLOCK_SIZE);
    const size_t n_volumes = volumes_.size();

    sums_.set_zero();
    RR::CUDA::CuCall(reduce_steady_sums, blocks, BLOCK_SIZE)(
        residual, u_new, u_old, rho, volumes_, n_volumes, N, sums_);

    const std::vector<double> s = sums_.to_vector();
    const double G     = 1.;
    const double scale = 4 * PI * G * s[S_RHO] + s[S_ABS] / (length_ * length_);

    SteadyError err;
    err.residual = safe_ratio(s[S_RES], scale);
    err.rate     = rate_scale_ * safe_ratio(s[S_DIFF], s[S_ABS]);
    return err;
}

bool SteadyStateChecker::check(const SteadyError& err) {
    if (std::isnan(err.residual) || std::isnan(err.rate)) {
        throw std::runtime_error("SteadyStateChecker: solution diverged (NaN)");
    }
    const bool ok = err.residual < tol && err.rate < tol;
    hold_count = ok ? hold_count + 1 : 0;
    return hold_count >= hold_need;
}

} // namespace rrgsim::wave