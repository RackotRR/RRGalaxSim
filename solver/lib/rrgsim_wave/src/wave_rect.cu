#include "wave_rect.cuh"
#include <co_device_utils.cuh>
#include <co_device_structs.cuh>
#include <m_mesh_utils.cuh>
#include <m_mesh_solver_rect.cuh>
#include <spdlog/spdlog.h>

namespace rrgsim::wave::rect {
	using rrgsim::common::rect_grid_info_;
	using rrgsim::common::wave_params_;
	using rrgsim::common::bc_params_;
	using rrgsim::common::distance;
    using rrgsim::common::BoundaryParams;
    using rrgsim::common::BoundaryType;
    using rrgsim::mesh::rect::rect_index_;
    using rrgsim::mesh::rect::cell_center_x_;

__device__ __forceinline__ int wrap(int i, int n) {
    return (i < 0) ? i + n : ((i >= n) ? i - n : i);
}

/// Квадратичная диссипация в слое по одной оси
__device__ __forceinline__ real layer_diss(real x) {
    const real x_in = real(0.5) * rect_grid_info_.sim_l; // внутренняя граница слоя
    const real d = fabs(x) - x_in;
    return (d > 0)
        ? wave_params_.diss_extra * d * d
        : real(0);
}

/// Асимптотический (монопольный) потенциал
__device__ __forceinline__ real monopole_phi(int i, int j, int k) {
    return rrgsim::mesh::detail::monopole_grav(
        rrgsim::mesh::rect::cell_center_(i, j, k),
        bc_params_.center_of_mass,
        bc_params_.mass,
        rrgsim::mesh::rect::calc_r_min_()
    );
}

/// Отклонение от асимптотики psi = phi - phi_mono в узле (i,j,k)
__device__ __forceinline__ real psi_at(const real* __restrict__ phi, int i, int j, int k) {
    return phi[rect_index_(i, j, k)] - monopole_phi(i, j, k);
}

/// Upwind-производная по одной оси вдоль направления распространения n_comp.
/// Сосед берётся «против потока», т.е. со стороны, откуда приходит волна.
__device__ __forceinline__ real upwind_axis(
    const real* __restrict__ phi,
    real psi0,
    real n_comp,
    int ix,
    int iy,
    int iz,
    int axis
)
{
    const int  NX = rect_grid_info_.nx;
    const real DX = rect_grid_info_.dx;

    int i0 = (axis == 0) ? ix : (axis == 1) ? iy : iz;
    int in = (n_comp > 0) ? i0 - 1 : i0 + 1;
    if (in < 0 || in >= NX) in = 2 * i0 - in;   // нет соседа — берём другую сторону

    int jx = ix, jy = iy, jz = iz;
    if (axis == 0) jx = in;
    else if (axis == 1) jy = in;
    else jz = in;

    const real d = (psi0 - psi_at(phi, jx, jy, jz)) / ((i0 - in) * DX);
    return n_comp * d;
}

/// Новое значение phi на граничном узле:
/// d_t psi + c (r^ . grad psi + psi / r) = 0, явная схема против потока
__device__ real radiative_boundary(const real* __restrict__ phi, int ix, int iy, int iz)
{
    const real C  = wave_params_.wave_speed;
    const real DT = wave_params_.dt;

    using rrgsim::common::norm;
    const real3 xyz = rrgsim::mesh::rect::cell_center_(ix, iy, iz);

    const real3 r_vec = make_real3(
        xyz.x - bc_params_.center_of_mass.x,
        xyz.y - bc_params_.center_of_mass.y,
        xyz.z - bc_params_.center_of_mass.z
    );
    const real r  = fmax(norm(r_vec), rrgsim::mesh::rect::calc_r_min_());

    const real nx = r_vec.x / r;
    const real ny = r_vec.y / r;
    const real nz = r_vec.z / r;

    const real psi0 = psi_at(phi, ix, iy, iz);

    // Направленная производная по радиусу сферической волны,
    // а не по нормали к грани куба
    const real dpsi_dr =
          upwind_axis(phi, psi0, nx, ix, iy, iz, 0)
        + upwind_axis(phi, psi0, ny, ix, iy, iz, 1)
        + upwind_axis(phi, psi0, nz, ix, iy, iz, 2);

    const real psi_new = psi0 - C * DT * (dpsi_dr + psi0 / r);
    return psi_new + monopole_phi(ix, iy, iz);
}

__global__ void wave_diss_iteration_rect_(
    real* __restrict__ phi_new,
    real* __restrict__ residual,
    const real* __restrict__ phi,
    const real* __restrict__ phi_old,
    const real* __restrict__ cell_rho
)
{
    const int  NX         = rect_grid_info_.nx;
    const real DX         = rect_grid_info_.dx;
    const real C          = wave_params_.wave_speed;
    const real DT         = wave_params_.dt;
    const real DISS_BASE  = wave_params_.diss_base;
    const BoundaryType BT = bc_params_.type;

    const int ix = threadIdx.x + blockIdx.x * blockDim.x;
    const int iy = threadIdx.y + blockIdx.y * blockDim.y;
    const int iz = threadIdx.z + blockIdx.z * blockDim.z;
    if (ix >= NX || iy >= NX || iz >= NX) return;

    const size_t idx = rect_index_(ix, iy, iz);

    const bool periodic = (BT == BoundaryType::Periodic);
    const bool on_edge  = ix == 0 || ix == NX - 1
                       || iy == 0 || iy == NX - 1
                       || iz == 0 || iz == NX - 1;

    // ---------- Граничные узлы (непериодические режимы) ----------
    if (!periodic && on_edge) {
        real v;
        switch (BT) {
        case BoundaryType::MonopoleDirichlet:
            v = monopole_phi(ix, iy, iz);
            break;
        case BoundaryType::MonopoleRadiative:
            v = radiative_boundary(phi, ix, iy, iz);
            break;
        case BoundaryType::ZeroDirichlet:
        default:
            v = 0.;
            break;
        }
        phi_new[idx] = v;
        residual[idx] = 0.;
        return;
    }

    // ---------- Источник ----------
    using rrgsim::common::G;
    real rho = cell_rho[idx];
    if (periodic) rho -= bc_params_.rho_mean;   // иначе нет установления
    const real f = 4 * PI * G * rho;

    // ---------- Диссипация ----------
    real diss = DISS_BASE;
    if (!periodic || bc_params_.periodic_keep_layer) {
        diss += layer_diss(cell_center_x_(ix));
        diss += layer_diss(cell_center_x_(iy));
        diss += layer_diss(cell_center_x_(iz));
    }

    // ---------- Коэффициенты схемы ----------
    const int  DIM      = 3;
    const real Q        = diss * C * DT * real(0.5);
    const real W        = 1 + Q;
    const real K        = C * C * DT * DT / (DX * DX);
    const real K_MAIN   = K / W;
    const real K_F      = -C * C * DT * DT / W;
    const real K_ACTUAL = 2 * (1 - DIM * K) / W;
    const real K_OLD    = (Q - 1) / W;

    // ---------- Соседи ----------
    int xm = ix - 1, xp = ix + 1;
    int ym = iy - 1, yp = iy + 1;
    int zm = iz - 1, zp = iz + 1;
    if (periodic) {
        xm = wrap(xm, NX); xp = wrap(xp, NX);
        ym = wrap(ym, NX); yp = wrap(yp, NX);
        zm = wrap(zm, NX); zp = wrap(zp, NX);
    }

    const real lap =
          phi[rect_index_(xm, iy, iz)] + phi[rect_index_(xp, iy, iz)]
        + phi[rect_index_(ix, ym, iz)] + phi[rect_index_(ix, yp, iz)]
        + phi[rect_index_(ix, iy, zm)] + phi[rect_index_(ix, iy, zp)];

    phi_new[idx] =
          lap * K_MAIN
        + phi[idx] * K_ACTUAL
        + phi_old[idx] * K_OLD
        + f * K_F;
    residual[idx] = (lap - 6 * phi[idx]) / (DX * DX) - f;
}

WaveRectSolver::WaveRectSolver(Params params)
    : WaveSolver{ std::move(params) }
{
    using rrgsim::common::BLOCK_SIZE_IN_3D;
    using rrgsim::common::OverInfo;

    const auto& rect_info = std::get<rrgsim::common::RectGridInfo>(this->params.grid_info);

    unsigned threads_count = BLOCK_SIZE_IN_3D;
    unsigned blocks_count = static_cast<unsigned>(OverInfo::split_into_blocks(rect_info.nx, BLOCK_SIZE_IN_3D));

    this->threads_per_block = dim3{ threads_count, threads_count, threads_count };
    this->blocks_per_grid = dim3{ blocks_count, blocks_count, blocks_count };
}

void WaveRectSolver::fill_in_initial_grav(
    rrgsim::common::sGridContext_ grid_,
    const NewtonianGravParams& initial_grav_params
) const {
    spdlog::debug("fill_in_initial_grav");

    RR::CUDA::CuCall(rrgsim::mesh::rect::detail::calc_grav_by_center_of_mass_, blocks_per_grid, threads_per_block) (
        grid_->grav_curr_,
        initial_grav_params.mass_center,
        initial_grav_params.mass_value
    );

    RR::CUDA::CuCopyFromTo(
        grid_->grav_curr_,
        grid_->grav_prev_,
        RR::CUDA::DeviceToDevice
    );
}

void WaveRectSolver::setup(
    rrgsim::common::sGridContext_ grid_
) {
    params.wave_params.dt = this->calc_dt();
    spdlog::debug("WaveRectSolver::setup wave_params.dt = {}", params.wave_params.dt);
    RR::CUDA::CuCopyToSymbol(params.wave_params, wave_params_, RR::CUDA::ToDevice);

    this->params.mb_initial_grav_params
        .transform(
            [this, grid_](const NewtonianGravParams& initial_grav_params) {
                this->fill_in_initial_grav(grid_, initial_grav_params);
            }
        );

}

void WaveRectSolver::step(rrgsim::common::sGridContext_ grid_) {
    RR::CUDA::CuCall(wave_diss_iteration_rect_, blocks_per_grid, threads_per_block) (
        // меняются
        grid_->grav_next_,
        grid_->residual_,
        // не меняются
        grid_->grav_curr_,
        grid_->grav_prev_,
        grid_->rho_
    );
}

double WaveRectSolver::calc_dt() const {
    const auto& rect_grid_info = std::get<rrgsim::common::RectGridInfo>(params.grid_info);
    real dx = rect_grid_info.dx;
    real c = params.wave_params.wave_speed;
    constexpr real DIM = 3;
    real dt = 0.5 * dx / (c * std::sqrt(DIM));
    return dt;
}


} // namespace rrgsim::wave::rect