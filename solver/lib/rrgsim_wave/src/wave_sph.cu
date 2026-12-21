// wave_sph.cu
#include "wave_sph.cuh"
#include <co_device_utils.cuh>
#include <co_device_structs.cuh>
#include <m_mesh_utils.cuh>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <tuple>

namespace rrgsim::wave::sph {

using rrgsim::common::sph_grid_info_;
using rrgsim::common::wave_params_;
using rrgsim::common::bc_params_;
using rrgsim::common::BoundaryType;
using rrgsim::common::distance;
using rrgsim::mesh::sph::cell_center_r_;
using rrgsim::mesh::sph::cell_center_theta_;
using rrgsim::mesh::sph::cell_center_phi_;
using rrgsim::mesh::sph::sph_index_;

// Начало поглощающего слоя по r (доля от radius_max).
// TODO: вынести в WaveParams, сейчас аналога sim_l для сферы нет.
constexpr real SPONGE_R_FRAC = 0.8;

// ------------------------------------------------------------------
// Грани ячеек (центры берём из ваших cell_center_*_)
// ------------------------------------------------------------------
__device__ __forceinline__ real r_face(int i) {
    return sph_grid_info_.radius_max
         * pow(real(i) / sph_grid_info_.nr, sph_grid_info_.proj_r_degree);
}
__device__ __forceinline__ real theta_face(int j) {
    const real s = fmin(fmax(real(2) * j / sph_grid_info_.nt - 1, real(-1)), real(1));
    return HALF_PI + asin(s);
}

/// Декартова позиция центра ячейки (для монополя / центра масс)
__device__ __forceinline__ real3 cell_cartesian(real r, real th, real ph) {
    real st, ct, sp, cp;
    sincos(th, &st, &ct);
    sincos(ph, &sp, &cp);
    return make_real3(r * st * cp, r * st * sp, r * ct);
}

__device__ __forceinline__ real monopole_phi_sph_(real3 p) {
    const real G = 1.;
    const real dist = distance(bc_params_.center_of_mass, p);
    const real r = fmax(dist, bc_params_.r_min);
    return -G * bc_params_.mass / r;
}

// Δμ между двумя углами без потери точности: cos(a) - cos(b)
__device__ __forceinline__ real dmu_between(real a, real b) {
    return 2 * sin(real(0.5) * (a + b)) * sin(real(0.5) * (b - a));
}

// ------------------------------------------------------------------
// Построение 1D-таблиц метрики (один поток на индекс)
// ------------------------------------------------------------------
__global__ void build_sph_metric_(SphMetric_ m) {
    const int n  = threadIdx.x + blockIdx.x * blockDim.x;
    const int NR = sph_grid_info_.nr;
    const int NT = sph_grid_info_.nt;

    if (n < NR) {
        const int i = n;
        const real rlo = r_face(i), rhi = r_face(i + 1);
        const real vh  = (rhi * rhi * rhi - rlo * rlo * rlo) / 3;   // \hat V
        const real rc  = cell_center_r_(i);
        m.rc[i]    = rc;
        m.rfac[i]  = (rhi - rlo) / vh;
        // при i = 0: r_lo = 0 => площадь грани нулевая, соседа нет
        m.inv_dc[i] = (i > 0) ? real(1) / (rc - cell_center_r_(i - 1)) : real(0);
        m.ar_m[i]   = (i > 0) ? rlo * rlo * m.inv_dc[i] / vh : real(0);
        m.ar_p[i]   = (i < NR - 1)
                    ? rhi * rhi / (cell_center_r_(i + 1) - rc) / vh : real(0);
    }
    if (n < NT) {
        const int j = n;
        const real tlo = theta_face(j), thi = theta_face(j + 1);
        const real tc  = cell_center_theta_(j);
        const real dmu = dmu_between(tlo, thi);

        // sin на полюсных гранях зануляем ТОЧНО (поток (1-μ²)∂μφ = 0)
        const real slo = (j > 0)      ? sin(tlo) : real(0);
        const real shi = (j < NT - 1) ? sin(thi) : real(0);

        // поток: (1-μ_f²) * Δφ / Δμ_c, затем / Δμ ячейк
        m.tm[j] = (j > 0)
            ? slo * slo / (dmu_between(cell_center_theta_(j - 1), tc) * dmu) : real(0);
        m.tp[j] = (j < NT - 1)
            ? shi * shi / (dmu_between(tc, cell_center_theta_(j + 1)) * dmu) : real(0);

        // φ-часть: поточечно 1/sin²θ_c (интеграл по полярной ячейке расходится)
        const real sc = sin(tc);
        m.pfac[j] = real(1) / (sc * sc);
    }
}

// ------------------------------------------------------------------
// Внешняя граница i = NR-1 (единственная «настоящая» граница)
// ------------------------------------------------------------------
__device__ real outer_boundary(
    const real* __restrict__ phi,
    const SphMetric_& m,
    int i, int j, int k,
    BoundaryType bt
)
{
    const real th   = cell_center_theta_(j);
    const real ph   = cell_center_phi_(k);
    const real r    = m.rc[i];
    const real3 p   = cell_cartesian(r, th, ph);

    switch (bt) {
    case BoundaryType::MonopoleDirichlet:
        return monopole_phi(p);

    case BoundaryType::MonopoleRadiative: {
        // d_t psi + c (d_r psi + psi / r) = 0, upwind по r (волна идёт наружу).
        // Для сферической сетки направление распространения совпадает с осью r,
        // поэтому достаточно одной производной (в отличие от кубической сетки).
        // Допущение: центр масс совпадает с началом сетки.
        const int NT = sph_grid_info_.nt, NP = sph_grid_info_.np;
        (void)NT; (void)NP;
        const size_t id0 = sph_index_(i,     j, k);
        const size_t id1 = sph_index_(i - 1, j, k);
        const real3 pm   = cell_cartesian(m.rc[i - 1], th, ph);
        const real psi0  = phi[id0] - monopole_phi(p);
        const real psim  = phi[id1] - monopole_phi(pm);
        const real dpsi  = (psi0 - psim) * m.inv_dc[i];
        const real psin  = psi0 - wave_params_.wave_speed * wave_params_.dt
                                * (dpsi + psi0 / r);
        return psin + monopole_phi(p);
    }
    case BoundaryType::ZeroDirichlet:
    case BoundaryType::Periodic:   // для r и theta периодичность не определена
    default:
        return real(0);
    }
}

// ------------------------------------------------------------------
// Основное ядро
// ------------------------------------------------------------------
__global__ void wave_diss_iteration_sph_(
    real* __restrict__ phi_new,
    const real* __restrict__ phi,
    const real* __restrict__ phi_old,
    const real* __restrict__ cell_rho,
    SphMetric_ m
)
{
    const int NR = sph_grid_info_.nr;
    const int NT = sph_grid_info_.nt;
    const int NP = sph_grid_info_.np;

    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    const int j = threadIdx.y + blockIdx.y * blockDim.y;
    const int k = threadIdx.z + blockIdx.z * blockDim.z;
    if (i >= NR || j >= NT || k >= NP) return;

    const real C  = wave_params_.wave_speed;
    const real DT = wave_params_.dt;
    const size_t id = sph_index_(i, j, k);

    // Граница только по внешнему радиусу. r=0, theta=0,pi — не граничные:
    // нулевые площади граней дают нулевые потоки.
    // По phi: периодичность.
    if (i == NR - 1) {
        phi_new[id] = outer_boundary(phi, m, i, j, k, bc_params_.type);
        return;
    }

    // Источник
    const real G = 1.;
    const real f = 4 * PI * G * cell_rho[id];

    // Диссипация: база + радиальный квадратичный слой
    real diss = wave_params_.diss_base;
    const real r_in = SPONGE_R_FRAC * sph_grid_info_.radius_max;
    const real d = m.rc[i] - r_in;
    if (d > 0) diss += wave_params_.diss_extra * d * d;

    const real Q = diss * C * DT * real(0.5);   // как в прямоугольном решателе
    const real W = 1 + Q;

    // Соседи. Там, где грань вырождена, коэффициент = 0, индекс безопасен.
    const int im = max(i - 1, 0),       ip = i + 1;           // i < NR-1
    const int jm = max(j - 1, 0),       jp = min(j + 1, NT - 1);
    const int km = (k == 0)      ? NP - 1 : k - 1;
    const int kp = (k == NP - 1) ? 0      : k + 1;

    const real c0 = phi[id];
    const real dphi  = TWO_PI / NP;
    const real a_phi = m.rfac[i] * m.pfac[j] / (dphi * dphi);

    const real lap =
          m.ar_m[i] * (phi[sph_index_(im, j, k)] - c0)
        + m.ar_p[i] * (phi[sph_index_(ip, j, k)] - c0)
        + m.rfac[i] * m.tm[j] * (phi[sph_index_(i, jm, k)] - c0)
        + m.rfac[i] * m.tp[j] * (phi[sph_index_(i, jp, k)] - c0)
        + a_phi * ((phi[sph_index_(i, j, km)] - c0) + (phi[sph_index_(i, j, kp)] - c0));

    phi_new[id] = ( 2 * c0
                  + C * C * DT * DT * (lap - f)
                  - (1 - Q) * phi_old[id] ) / W;
}

__global__ void fill_in_initial_grav_sph_(real* grav, real3 mc, real mass)
{
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    const int j = threadIdx.y + blockIdx.y * blockDim.y;
    const int k = threadIdx.z + blockIdx.z * blockDim.z;
    if (i >= sph_grid_info_.nr || j >= sph_grid_info_.nt || k >= sph_grid_info_.np) return;

    const real3 pos = cell_cartesian(
        cell_center_r_(i),
        cell_center_theta_(j),
        cell_center_phi_(k)
    );
    grav[sph_index_(i, j, k)] = monopole_phi_sph_(pos);
}

// -----------------------------------------------------------------------------
// WaveSphSolver
// -----------------------------------------------------------------------------

WaveSphSolver::WaveSphSolver(Params params)
    : WaveSolver{ std::move(params) }
{
    using rrgsim::common::BLOCK_SIZE_IN_3D;
    using rrgsim::common::OverInfo;

    // ВАЖНО: берём this->params, а не локальный params (он перемещён в базовый класс)
    const auto& g = std::get<rrgsim::common::SphGridInfo>(this->params.grid_info);

    auto blocks = [](int n) {
        return static_cast<unsigned>(OverInfo::split_into_blocks(n, BLOCK_SIZE_IN_3D));
    };
    threads_per_block = dim3{ BLOCK_SIZE_IN_3D, BLOCK_SIZE_IN_3D, BLOCK_SIZE_IN_3D };
    blocks_per_grid   = dim3{ blocks(g.nr), blocks(g.nt), blocks(g.np) };

    if (std::holds_alternative<rrgsim::wave::PeriodicBoundaryParams>(this->params.boundary_params)) {
        spdlog::warn("WaveSphSolver: Periodic не определён по r/theta; "
            "внешняя граница трактуется как ZeroDirichlet");
    }
}

SphMetric_ SphMetric::to_device() const {
    SphMetric_ m_;

    m_.ar_m = this->ar_m;
    m_.ar_p = this->ar_p;
    m_.rfac = this->rfac;
    m_.rc = this->rc;
    m_.inv_dc = this->inv_dc;
    m_.tm = this->tm;
    m_.tp = this->tp;
    m_.pfac = this->pfac;

    return m_;
}
SphMetricHost SphMetric::to_host() const {
    SphMetricHost m;

    this->ar_m.to_vector(m.ar_m);
    this->ar_p.to_vector(m.ar_p);
    this->rfac.to_vector(m.rfac);
    this->rc.to_vector(m.rc);
    this->inv_dc.to_vector(m.inv_dc);
    this->tm.to_vector(m.tm);
    this->tp.to_vector(m.tp);
    this->pfac.to_vector(m.pfac);

    return m;
}
void WaveSphSolver::build_metric() {
    const auto& g = std::get<rrgsim::common::SphGridInfo>(params.grid_info);
    using RR::CUDA::CuDarray;

    metric_.ar_m = CuDarray<real>(g.nr);
    metric_.ar_p = CuDarray<real>(g.nr);
    metric_.rfac = CuDarray<real>(g.nr);
    metric_.rc = CuDarray<real>(g.nr);
    metric_.inv_dc = CuDarray<real>(g.nr);

    metric_.tm = CuDarray<real>(g.nt);
    metric_.tp = CuDarray<real>(g.nt);
    metric_.pfac = CuDarray<real>(g.nt);

    const int n = std::max(g.nr, g.nt);
    RR::CUDA::CuCall(build_sph_metric_, (n + 127) / 128, 128) (
        metric_.to_device()
    );
    RR::CUDA::CuDeviceSync();
}

void WaveSphSolver::fill_in_initial_grav(
    rrgsim::common::sGridContext_ grid_,
    const NewtonianGravParams& initial_grav_params
) const {
    spdlog::debug("WaveSphSolver::fill_in_initial_grav");

    RR::CUDA::CuCall(fill_in_initial_grav_sph_, blocks_per_grid, threads_per_block)(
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

void WaveSphSolver::setup(rrgsim::common::sGridContext_ grid_) {
    /// @todo Сделать проверку на заполненность grid_info в mesh_solver
    // 0) сетка: единый источник истины - params.grid_info
    auto g = std::get<rrgsim::common::SphGridInfo>(params.grid_info);
    RR::CUDA::CuCopyToSymbol(g, sph_grid_info_, RR::CUDA::ToDevice);

    // 1) метрика
    build_metric();

    // 2) dt из спектральной оценки (Гершгорин): c^2 dt^2 * 2*S <= 4,
    //    S = max_{i,j} сумма коэффициентов соседей. S не зависит от k.
    params.wave_params.dt = calc_dt();
    spdlog::info("WaveSphSolver::setup dt = {}", params.wave_params.dt);
    RR::CUDA::CuCopyToSymbol(params.wave_params, wave_params_, RR::CUDA::ToDevice);

    // 3) начальное поле
    this->params.mb_initial_grav_params
        .transform(
            [this, grid_](const NewtonianGravParams& p) {
                this->fill_in_initial_grav(grid_, p);
            }
        );
}

void WaveSphSolver::step(rrgsim::common::sGridContext_ grid_) {
    RR::CUDA::CuCall(wave_diss_iteration_sph_, blocks_per_grid, threads_per_block)(
        grid_->grav_next_,
        grid_->grav_curr_,
        grid_->grav_prev_,
        grid_->rho_,
        metric_.to_device()
    );
}

double WaveSphSolver::calc_dt() const {
    using rrgsim::common::sqr;
    const auto& g = std::get<rrgsim::common::SphGridInfo>(params.grid_info);
    // dt из спектральной оценки (Гершгорин): c^2 dt^2 * 2*S <= 4,
    // S = max_{i,j} сумма коэффициентов соседей. S не зависит от k.
    const auto m = metric_.to_host();

    const real dphi = TWO_PI / g.np;
    real S = 0;
    for (int i = 0; i < g.nr - 1; ++i) {
        for (int j = 0; j < g.nt; ++j) {
            real S_m = m.ar_m[i] + m.ar_p[i]
                + m.rfac[i] * (m.tm[j] + m.tp[j] + 2 * m.pfac[j] / sqr(dphi));
            S = std::max(S, S_m);
        }
    }

    constexpr real CFL = 0.5; // запас, как в прямоугольном решателе
    const real c = params.wave_params.wave_speed;
    const real dt = CFL * std::sqrt(real(2) / S) / c;
    return dt;
}

} // namespace rrgsim::wave::sph