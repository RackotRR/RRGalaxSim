#include <MereTDD/MereTDD.h>
#include <cmath>
#include <vector>
#include <algorithm>
#include <functional>

#include "wave_sph.cuh"
#include "co_grid_context.cuh"
#include "co_boundary.cuh"
#include <m_mesh_utils.cuh>
#include <m_mesh_helper.cuh>
#include <iostream>


namespace {

using rrgsim::common::SphGridInfo;
using rrgsim::wave::Params;

using rrgsim::common::get_grid_size;
using rrgsim::mesh::sph::cell_center_r;
using rrgsim::mesh::sph::cell_center_theta;
using rrgsim::mesh::sph::cell_center_phi;
using rrgsim::mesh::sph::sph_index;

class WaveSphSolverTester : public rrgsim::wave::sph::WaveSphSolver {
public:
    WaveSphSolverTester(Params params)
        : rrgsim::wave::sph::WaveSphSolver{ std::move(params) }
    {
    }

    rrgsim::wave::sph::SphMetricHost host_metric() const {
        return this->metric().to_host();
    }

    double get_dt() const {
        return params.wave_params.dt;
    }
};

inline SphGridInfo make_grid(int nr, int nt, int np,
                             real rmax = 1.0, real pdeg = 1.0)
{
    SphGridInfo g;
    g.nr = nr; g.nt = nt; g.np = np;
    g.radius_max = rmax;
    g.proj_r_degree = pdeg;
    return g;
}

inline Params make_params(const SphGridInfo& g,
                          real c = 1.0,
                          real diss_base = 0.0,
                          real diss_extra = 0.0)
{
    Params p;
    p.grid_info = g;
    p.wave_params.wave_speed = c;
    p.wave_params.diss_base  = diss_base;
    p.wave_params.diss_extra = diss_extra;
    p.wave_params.tolerance = 1e-12;
    p.wave_params.steady_hold_steps = 3;
    p.wave_params.steady_check_step = 10;
    p.wave_params.print_step = 1000000;
    rrgsim::wave::MonopoleBoundaryParams b;
    b.total_mass = 0;
    b.center_of_mass = {0, 0, 0};
    b.is_radiative = false;
    p.boundary_params = b;
    return p;
}

// --- Хостовая геометрия (независимая реализация, эталон) ---
inline real r_face_h(int i, const SphGridInfo& g) {
    return g.radius_max * std::pow(real(i) / g.nr, g.proj_r_degree);
}
inline real th_face_h(int j, const SphGridInfo& g) {
    real s = std::fmin(std::fmax(2.0 * j / g.nt - 1.0, -1.0), 1.0);
    return PI / 2 + std::asin(s);
}

inline bool close(real a, real b, real rtol, real atol = 0.0) {
    if (!std::isfinite(a) || !std::isfinite(b)) {
        return false;
    }

    return std::fabs(a - b) <= atol + rtol * std::fmax(std::fabs(a), std::fabs(b));
}

// Заполнить одно из полей сетки функцией f(r, theta, phi) (на хосте -> на GPU)
using Field = std::function<real(real, real, real)>;

inline std::vector<real>
sample_field(const SphGridInfo& g, const Field& f) {
    const size_t N = rrgsim::common::get_grid_size(g);
    auto mesh_helper = rrgsim::mesh::make_mesh_helper(g);

    std::vector<real> field(N);

    for (size_t index = 0; index < N; ++index) {
        auto center = mesh_helper->cell_center(index);
        field[index] = f(center.x, center.y, center.z);
    }

    return field;
}

// Применить один шаг и вернуть новый потенциал
inline std::vector<real> do_step(
    rrgsim::wave::sph::WaveSphSolver& s,
    rrgsim::common::sGridContext_ grid_
)
{
    s.step(grid_);
    std::swap(grid_->grav_prev_, grid_->grav_curr_);
    std::swap(grid_->grav_curr_, grid_->grav_next_);
    return grid_->grav_curr_.to_vector();
}

} // namespace

// Хелпер: создать солвер, выполнить setup, вернуть метрику на хосте.
// Требуется доступ к metric_: добавьте friend-тест или публичный геттер
// `const SphMetric& metric() const` (рекомендуется для тестируемости).
static auto build(const SphGridInfo& g) {
    auto params = make_params(g);
    auto grid_ = rrgsim::common::initialize_grid_context_(g);

    // в реальном коде это выполняется на уровне инициализации MeshSolver
    auto sph_grid_info = std::get<rrgsim::common::SphGridInfo>(params.grid_info);
    RR::CUDA::CuCopyToSymbol(
        sph_grid_info,
        rrgsim::common::sph_grid_info_,
        RR::CUDA::ToDevice
    );

    WaveSphSolverTester s{params};
    s.setup(grid_);
    return std::make_pair(std::move(s), grid_);
}

#pragma region Metric

TEST("Metric: radial face areas match analytic formula") {
    auto g = make_grid(16, 8, 16, 2.0, 2.0);
    auto [s, grid] = build(g);
    auto m = s.host_metric();

    for (int i = 1; i < g.nr; ++i) {
        real rlo = r_face_h(i, g), rhi = r_face_h(i + 1, g);
        real vh  = (rhi*rhi*rhi - rlo*rlo*rlo) / 3.0;
        real dc  = m.rc[i] - m.rc[i - 1];
        CONFIRM_TRUE(close(m.ar_m[i], rlo*rlo / (dc * vh), 1e-10));
    }
}

TEST("Metric: no flux through r=0 face") {
    auto g = make_grid(16, 8, 16);
    auto [s, grid] = build(g);
    auto m = s.host_metric();
    CONFIRM(0.0, (real)m.ar_m[0]);
    CONFIRM(0.0, (real)m.inv_dc[0]);
}

TEST("Metric: no flux through polar faces") {
    auto g = make_grid(8, 16, 16);
    auto [s, grid] = build(g);
    auto m = s.host_metric();
    CONFIRM(0.0, (real)m.tm[0]);
    CONFIRM(0.0, (real)m.tp[g.nt - 1]);
    // внутренние грани — строго положительные
    for (int j = 1; j < g.nt; ++j)  CONFIRM_TRUE(m.tm[j] > 0);
    for (int j = 0; j < g.nt-1; ++j) CONFIRM_TRUE(m.tp[j] > 0);
}

TEST("Metric: theta mesh is uniform in mu = cos(theta)") {
    // Δμ_j = cos(θ_j) - cos(θ_{j+1}) должна быть = 2/NT для всех j
    auto g = make_grid(4, 32, 8);
    for (int j = 0; j < g.nt; ++j) {
        double dmu = std::cos(th_face_h(j, g)) - std::cos(th_face_h(j + 1, g));
        CONFIRM_TRUE(close(dmu, 2.0 / g.nt, 1e-12));
    }
}

TEST("Metric: Laplacian coefficients reproduce total solid angle & volume") {
    // Σ vh_i * Δμ_j * Δφ * NP == 4π R³/3 (полный объём шара)
    auto g = make_grid(24, 12, 16, 1.5, 1.7);
    double V = 0;
    for (int i = 0; i < g.nr; ++i) {
        double rlo = r_face_h(i, g), rhi = r_face_h(i + 1, g);
        V += (rhi*rhi*rhi - rlo*rlo*rlo) / 3.0;
    }
    V *= 2.0 /*Σ Δμ*/ * TWO_PI /*Σ Δφ*/;
    CONFIRM_TRUE(close(V, 4.0 * PI * std::pow(g.radius_max, 3) / 3.0, 1e-12));
}
TEST("Metric: theta operator is exact on cos(theta_c) (=> -2 cos(theta_c))") {
    auto g = make_grid(4, 32, 8);
    auto [s, grid] = build(g);
    auto m = s.host_metric();
    for (int j = 0; j < g.nt; ++j) {
        const double fc = std::cos(cell_center_theta(j, g));
        const double fm = (j > 0)        ? std::cos(cell_center_theta(j - 1, g)) : fc;
        const double fp = (j < g.nt - 1) ? std::cos(cell_center_theta(j + 1, g)) : fc;
        const double L  = m.tm[j] * (fm - fc) + m.tp[j] * (fp - fc);
        CONFIRM_TRUE(close(L, -2.0 * fc, 1e-10, 1e-12));
    }
}

TEST("Metric: pfac * sin^2(theta_c) == 1 in every row (including polar cells)") {
    auto g = make_grid(4, 48, 8);
    auto [s, grid] = build(g);
    auto m = s.host_metric();
    for (int j = 0; j < g.nt; ++j) {
        const double sc = std::sin(cell_center_theta(j, g));
        CONFIRM_TRUE(close(m.pfac[j] * sc * sc, 1.0, 1e-12));   // сейчас в j=0: 1.41
    }
}

#pragma endregion

/// @brief Приближённо вычислить Lφ через один шаг
/// @note diss = 0 (нет диссипации)
/// @note f = 0 (правая часть, зависящая от rho)
/// @note c = 1
static std::vector<double> apply_laplacian(
    const SphGridInfo& g,
    const Field& f,
    double& dt_out
)
{
    auto [s, grid_] = build(g);
    dt_out = s.get_dt();

    auto host = sample_field(g, f);
    grid_->grav_curr_.copy_vector(host);
    grid_->grav_prev_.copy_vector(host); // нулевая начальная скорость

    auto next = do_step(s, grid_);
    std::vector<double> lap(host.size());

    // для простейшего волнового уравнения:
    for (size_t n = 0; n < host.size(); ++n) {
        lap[n] = (next[n] - host[n]) / (dt_out * dt_out);
    }
    return lap;
}

// маска по физическому радиусу: r >= R_CUT (не по индексу!)
static double max_err_masked(const SphGridInfo& g,
                             const std::vector<double>& num,
                             const Field& exact_lap,
                             double r_cut_frac = 0.25,
                             double r_out_frac = 0.9
)
{
    double e = 0;
    for (int i = 0; i < g.nr; ++i) {
        const double r = cell_center_r(i, g);
        if (r < r_cut_frac * g.radius_max || r > r_out_frac * g.radius_max) continue;
        for (int j = 0; j < g.nt; ++j)
            for (int k = 0; k < g.np; ++k) {
                const double ex = exact_lap(
                    r,
                    cell_center_theta(j, g),
                    cell_center_phi(k, g)
                );
                size_t idx = sph_index(i, j, k, g);
                e = std::fmax(e, std::fabs(num[idx] - ex));
            }
    }
    return e;
}

#pragma region Laplacian

TEST("Fixture: sample_field(r^2) equals rc^2 from solver metric") {
    auto g = make_grid(16, 8, 8, 1.0, 1.0);
    auto [s, grid_] = build(g);
    auto m = s.host_metric();

    auto v = sample_field(g, [](double r, double, double) { return r * r; });
    for (int i = 0; i < g.nr; ++i)
        CONFIRM_TRUE(
            close(
                v[sph_index(i, g.nt / 2, 0, g)],
                m.rc[i] * m.rc[i],
                1e-12
            )
        );
}

TEST("Laplacian: r^2 is reproduced exactly on uniform radial grid") {
    // ∇²(r²) = 6
    auto g = make_grid(16, 8, 8, 1.0, 1.0);
    double dt;
    auto lap = apply_laplacian(g, [](double r, double, double) { return r * r; }, dt);
    for (int i = 0; i < g.nr - 1; ++i) {
        // без границы i = NR-1
        CONFIRM_TRUE(
            close(
                lap[sph_index(i, g.nt / 2, 0, g)],
                6.0,
                1e-6
            )
        );
    }
}

// фиксируем формулу дискретной ошибки как документацию свойства схемы
TEST("Radial: near-centre error of L_r(r) matches -1/(h(2i+1)(3i^2+3i+1))") {
    auto g = make_grid(16, 4, 4, 1.0, 1.0);
    const double h = 1.0 / g.nr;
    double dt;
    auto lap_r = apply_laplacian(g, [](double r, double, double) { return r; }, dt);
    for (int i = 1; i < g.nr - 2; ++i) {
        const double rc = (i + 0.5) * h;
        const double expected = 2.0 / rc - 1.0 / (h * (2*i + 1) * (3.0*i*i + 3*i + 1));
        size_t idx = sph_index(i, g.nt / 2, 0, g);
        CONFIRM_TRUE(close(lap_r[idx], expected, 1e-8));
    }
}

TEST("Laplacian: sin(r) -> 2cos(r)/r - sin(r), 2nd order") {
    double err_prev = 0, order = 0;
    for (int n : {16, 32, 64}) {
        auto g = make_grid(n, 8, 8, 1.0, 1.0);
        double dt;
        auto lap = apply_laplacian(g, [](double r, double, double) { return std::sin(r); }, dt);
        double err = max_err_masked(g, lap, [](double r, double, double) {
            return 2.0 * std::cos(r) / r - std::sin(r);
        });
        CONFIRM_TRUE(err > 0); // защита от вырожденного log
        if (err_prev > 0) order = std::log2(err_prev / err);
        err_prev = err;
    }
    CONFIRM_TRUE(order > 1.7);
}

TEST("Laplacian: Y_10 harmonic phi = r*cos(theta) is harmonic (Lφ=0)") {
    // φ = z = r cosθ — гармоническая функция
    auto g = make_grid(32, 32, 8, 1.0, 1.0);
    double dt;
    auto lap = apply_laplacian(g,
        [](double r, double th, double){ return r * std::cos(th); }, dt);
    double e = max_err_masked(g, lap,
        [](double, double, double){ return 0.0; });
    CONFIRM_TRUE(e < 5e-2);
}

TEST("Laplacian: Y_22-type angular mode phi = r^2 sin^2(th) cos(2 ph)") {
    // φ = x² − y² = r² sin²θ cos2φ — гармоника l=2 внутри шара: ∇²φ = 0
    auto g = make_grid(48, 48, 64, 1.0, 1.0);
    double dt;
    auto lap = apply_laplacian(g,
        [](double r, double th, double ph){
            double s = std::sin(th);
            return r*r*s*s*std::cos(2*ph); }, dt);
    double e = max_err_masked(g, lap,
        [](double, double, double){ return 0.0; });
    CONFIRM_TRUE(e < 5e-2);
}

TEST("Laplacian: stretched radial grid (p=2) keeps convergence") {
    // Проверяем неравномерную сетку r = R x^p
    double err_prev = 0, order = 0;
    for (int n : {24, 48, 96}) {
        auto g = make_grid(n, 8, 8, 1.0, 2.0);
        double dt;
        auto lap = apply_laplacian(g,
            [](double r, double, double){ return std::sin(r); }, dt);
        // ∇² sin r = (2 cos r)/r − sin r   (в 3D, радиальный)
        double err = max_err_masked(g, lap,
            [](double r, double, double){
                return 2.0*std::cos(r)/r - std::sin(r); });
        if (err_prev > 0) order = std::log2(err_prev / err);
        err_prev = err;
    }
    CONFIRM_TRUE(order > 0.9);   // на сильно неравномерной сетке допускаем ≥1-й порядок
}

#pragma endregion


#pragma region Stability

TEST("calc_dt: positive, finite, scales with 1/c") {
    auto g = make_grid(16, 8, 16);
    auto g_ctx = rrgsim::common::initialize_grid_context_(g);

    double dt1;
    {
        WaveSphSolverTester s1{ make_params(g, 1.) };
        s1.setup(g_ctx);
        dt1 = s1.get_dt();
    }

    double dt2;
    {
        WaveSphSolverTester s2{ make_params(g, 2.) };
        s2.setup(g_ctx);
        dt2 = s2.get_dt();
    }

    CONFIRM_TRUE(std::isfinite(dt1) && dt1 > 0);
    CONFIRM_TRUE(close(dt1 / dt2, 2.0, 1e-12));
}

TEST("calc_dt: refining grid decreases dt") {
    double prev = 1e300;
    for (int n : {8, 16, 32}) {
        auto g = make_grid(n, n, 2 * n);
        auto [s, grid_] = build(g);
        double dt = s.get_dt();
        CONFIRM_TRUE(dt < prev);
        prev = dt;
    }
}

TEST("Stability: random noise stays bounded for 2000 steps at calc_dt") {
    auto g = make_grid(24, 12, 24);
    auto [s, grid_] = build(g); // ZeroDirichlet-подобная граница ниже

    std::vector<double> noise(size_t(g.nr)*g.nt*g.np);
    unsigned seed = 12345;
    for (auto& v : noise) {
        seed = seed*1664525u + 1013904223u;
        v = (double(seed)/4294967296.0 - 0.5);
    }
    grid_->grav_curr_.copy_vector(noise);
    grid_->grav_prev_.copy_vector(noise);

    double m0 = 0;
    for (double v : noise) {
        m0 = std::fmax(m0, std::fabs(v));
    }

    double mx = 0;
    for (int it = 0; it < 2000; ++it) {
        auto cur = do_step(s, grid_);
        for (double v : cur) {
            mx = std::fmax(mx, std::fabs(v));
        }
        CONFIRM_TRUE(std::isfinite(mx));
    }
    CONFIRM_TRUE(mx < 50.0 * m0); // нет экспоненциального роста
}

TEST("Stability: dt = 1.9 * (limit) is UNSTABLE (sanity of CFL estimate)") {
    // Проверяем, что оценка не "слишком консервативна до абсурда":
    // при CFL ~ 2.1× от calc_dt (т.е. ~1.05 от точного предела) рост должен быть.
    auto g = make_grid(16, 8, 16);
    auto grid_ = rrgsim::common::initialize_grid_context_(g);
    auto p = make_params(g);
    WaveSphSolverTester s{ p };
    s.setup(grid_);

    // Вручную увеличиваем dt в constant memory:
    p.wave_params.dt = 2.2 * s.get_dt(); // dt уже включает CFL=0.5
    RR::CUDA::CuCopyToSymbol(
        p.wave_params,
        rrgsim::common::wave_params_,
        RR::CUDA::ToDevice
    );

    std::vector<double> init(rrgsim::common::get_grid_size(g), 0.0);
    init.at(sph_index(g.nr / 2, g.nt / 2, 0, g)) = 1.0;
    grid_->grav_curr_.copy_vector(init);
    grid_->grav_prev_.copy_vector(init);

    double mx = 0;
    for (int it = 0; it < 400; ++it) {
        for (double v : do_step(s, grid_)) {
            mx = std::fmax(mx, std::fabs(v));
        }
    }
    CONFIRM_TRUE(mx > 1e3 || !std::isfinite(mx));
}

#pragma endregion

#pragma region Physical
TEST("Static: uniform field stays uniform (no spurious source)") {
    // Lφ=0 для φ=const, ρ=0, diss=0
    auto g = make_grid(16, 8, 16);
    auto [s, grid_] = build(g);

    std::vector<double> c(rrgsim::common::get_grid_size(g), 3.0);
    grid_->grav_curr_.copy_vector(c);
    grid_->grav_prev_.copy_vector(c);

    auto out = do_step(s, grid_);
    for (int i = 0; i < g.nr - 1; ++i)     // граница i=NR-1 задаётся BC
      for (int j = 0; j < g.nt; ++j)
        for (int k = 0; k < g.np; ++k) {
            CONFIRM_TRUE(
              close(out[sph_index(i, j, k, g)], 3.0, 1e-12)
            );
        }
}

TEST("Static: Poisson — uniform-density sphere converges to analytic potential") {
    // ρ=ρ0 при r<R0:  φ(r) = 2πGρ0 (r²/3 − R0²) внутри (φ(∞)=0 условно)
    //                       −(4π/3)Gρ0 R0³ / r      снаружи
    // Используем сильную диссипацию → релаксация к статике,
    // граница MonopoleDirichlet с массой M=(4π/3)ρ0R0³.
    auto g = make_grid(64, 16, 16, 4.0, 1.0);
    const double R0 = 1.0;
    const double rho0 = 1.0;
    const double M = 4 * PI / 3 * rho0 * R0 * R0 * R0;

    auto p = make_params(g, 1.0, /*diss_base=*/2.0);
    std::get<rrgsim::wave::MonopoleBoundaryParams>(p.boundary_params).total_mass = M;

    auto grid_ = rrgsim::common::initialize_grid_context_(g);
    WaveSphSolverTester s{ p };
    s.setup(grid_);

    std::vector<double> rho(get_grid_size(g));
    for (size_t index = 0; index < get_grid_size(g); ++index) {
        int3 ijk = rrgsim::mesh::sph::sph_index_to_ijk(index, g);
        double r = cell_center_r(ijk.x, g);
        rho[index] = r < R0
            ? rho0
            : 0.0;
    }
    grid_->rho_.copy_vector(rho);


    s.solve(grid_, 20000); // до установления
    auto phi = grid_->grav_curr_.to_vector();

    double err = 0, ref = 0;
    for (int i = 4; i < g.nr - 4; ++i) {
        double r = cell_center_r(i, g);
        double ex = (r < R0)
            ? TWO_PI * rho0 * (r * r / 3 - R0 * R0) - 0.0 // сдвиг ниже
            : -M / r;

        // потенциал внутри сшит: φ_in(R0) = −M/R0 ⇒ константа:
        if (r < R0) {
            ex = TWO_PI * rho0 * (r * r / 3.0)
                - TWO_PI * rho0 * R0 * R0 / 3.0
                - M / R0
                + TWO_PI * rho0 * R0 * R0 / 3.0 * 0 ; // см. коммент: сшивка
        }
        size_t id = sph_index(i, g.nt / 2, 0, g);
        err = std::fmax(err, std::fabs(phi[id] - ex));
        ref = std::fmax(ref, std::fabs(ex));
    }
    CONFIRM_TRUE(err / ref < 0.05);
}

TEST("Static: Newtonian point-mass initial condition is a near-equilibrium") {
    // mb_initial_grav_params → φ=-GM/(r+ε); при ρ=0 вне ядра Lφ ≈ 0
    auto g = make_grid(48, 16, 16, 4.0, 1.0);
    auto p = make_params(g);
    p.mb_initial_grav_params = rrgsim::wave::NewtonianGravParams{1.0, {0,0,0}};
    auto& mb = std::get<rrgsim::wave::MonopoleBoundaryParams>(p.boundary_params);
    mb.total_mass = 1.0;
    auto grid_ = rrgsim::common::initialize_grid_context_(g);
    WaveSphSolverTester s{ p };
    s.setup(grid_);

    auto before = grid_->grav_curr_.to_vector();
    auto after  = do_step(s, grid_);
    // Относительное изменение вдали от ядра и границы — мало

    for (int i = 0; i < after.size(); ++i) {
        size_t id = sph_index(i, g.nt / 2, 0, g);
        double a = after[id];
        double b = before[id];
        double diff = std::fabs(a - b);
        double target = 1e-3 * std::fabs(b);
        CONFIRM_TRUE(diff < target);
    }
}

TEST("Dissipation: uniform damping gives exp(-diss*c*t/2) amplitude decay") {
    // Для φ_tt + γ φ_t = c²Lφ, γ = diss·c: амплитуда мод ~ exp(-γ t/2).
    // Берём моду, близкую к постоянной по времени, γ=diss·c.
    auto g = make_grid(16, 8, 8, 1.0, 1.0);
    const double diss = 0.8, c = 1.0;
    auto grid_ = rrgsim::common::initialize_grid_context_(g);
    WaveSphSolverTester s{make_params(g, c, diss)};
    s.setup(grid_);
    double dt = s.get_dt();

    // φ0 = const (Lφ=0): уравнение φ_tt + γφ_t = 0 ⇒ φ_t → 0, φ → const
    // Поэтому берём φ0=const, φ_prev = φ0 − v0·dt (ненулевая скорость):
    const double v0 = 1.0;
    std::vector<double> a(get_grid_size(g), 0.0);
    std::vector<double> b(get_grid_size(g), -v0 * dt);
    grid_->grav_curr_.copy_vector(a);
    grid_->grav_prev_.copy_vector(a);

    const int N = 200;
    for (int it = 0; it < N; ++it) {
        do_step(s, grid_);
    }

    auto out = grid_->grav_curr_.to_vector();

    // Аналитически: φ(t) = (v0/γ)(1 − e^{-γ t}),  γ = diss·c
    double gamma = diss * c, t = N * dt;
    double ex = (v0 / gamma) * (1.0 - std::exp(-gamma * t));
    size_t id = (size_t(g.nr/2)*g.nt + g.nt/2)*g.np;
    CONFIRM_TRUE(close(out[id], ex, 2e-2));
}

TEST("Dissipation: sponge layer is zero for r < SPONGE_R_FRAC*Rmax") {
    // diss_base=0, diss_extra>0: внутри r<0.8·Rmax затухания быть не должно.
    // Сравниваем с прогоном при diss_extra=0 — результаты идентичны в ядре.
    auto g = make_grid(40, 8, 8, 1.0, 1.0);
    auto run = [&](double extra) {
        auto grid_ = rrgsim::common::initialize_grid_context_(g);
        WaveSphSolverTester s{make_params(g, 1.0, 0.0, extra)};
        s.setup(grid_);

        auto init = sample_field(
            g,
            [](double r,double,double){
                return std::exp(-100*(r-0.3)*(r-0.3));
            }
        );

        grid_->grav_curr_.copy_vector(init);
        grid_->grav_prev_.copy_vector(init);
        std::vector<double> o;
        for (int it = 0; it < 50; ++it) {
            o = do_step(s, grid_);
        }
        return o;
    };
    auto a = run(0.0), b = run(50.0);
    for (int i = 0; i < int(0.7*g.nr); ++i)         // подальше от слоя
      for (int j = 0; j < g.nt; ++j)
        for (int k = 0; k < g.np; ++k) {
            size_t id = sph_index(i, j, k, g);
            CONFIRM_TRUE(close(a[id], b[id], 1e-12, 1e-14));
        }
}

TEST("Wave speed: pulse arrival time matches r/c") {
    // Радиальный сферически-симметричный импульс u = f(r−ct)/r.
    // Измеряем время прихода максимума на r2 и сверяем с (r2−r1)/c (±2%).
    auto g = make_grid(256, 4, 4, 2.0, 1.0);
    const double c = 1.0, r1 = 0.8, r2 = 1.4;
    auto grid_ = rrgsim::common::initialize_grid_context_(g);
    WaveSphSolverTester s{make_params(g, c)};
    s.setup(grid_);
    double dt = s.get_dt();

    auto prof = [&](double r, double t){
        double x = r - r1 - c*t;
        return std::exp(-400*x*x) / r;      // ∝ f(r−ct)/r
    };

    grid_->grav_curr_.copy_vector(sample_field(g,[&](double r,double,double){return prof(r,0.0);}));
    grid_->grav_prev_.copy_vector(sample_field(g,[&](double r,double,double){return prof(r,-dt);}));

    int i2 = int(r2 / g.radius_max * g.nr);
    size_t id = (size_t(i2)*g.nt + g.nt/2)*g.np;
    double best = -1, t_best = 0;
    for (int it = 1; it < 4000; ++it) {
        auto o = do_step(s, grid_);
        if (o[id] > best) { best = o[id]; t_best = it*dt; }
    }
    CONFIRM_TRUE(close(t_best, (r2 - r1)/c, 0.03));
}

#pragma endregion

#pragma region Boundary

TEST("Radiative BC: outgoing monopole pulse leaves the box (low reflection)") {
    auto g = make_grid(200, 4, 4, 2.0, 1.0);
    auto p = make_params(g, 1.0);
    std::get<rrgsim::wave::MonopoleBoundaryParams>(p.boundary_params)
        .is_radiative = true;                  // total_mass = 0 ⇒ ψ ≡ φ
    auto grid_ = rrgsim::common::initialize_grid_context_(g);
    WaveSphSolverTester s{p};
    s.setup(grid_);

    double dt = s.get_dt();
    double c = 1.0, r1 = 0.8;

    auto prof=[&](double r,double t){ double x=r-r1-c*t; return std::exp(-200*x*x)/r; };
    grid_->grav_curr_.copy_vector(sample_field(g,[&](double r,double,double){return prof(r,0);}));
    grid_->grav_prev_.copy_vector(sample_field(g,[&](double r,double,double){return prof(r,-dt);}));

    double peak0 = 0;
    {
        const auto grav = grid_->grav_curr_.to_vector();
        for (double v : grav) {
            peak0 = std::fmax(peak0, std::fabs(v));
        }
    }

    {
        // времени достаточно, чтобы импульс ушёл и вернулся бы при отражении
        int N = int((2.0*(g.radius_max - r1) + 0.6) / (c*dt));
        double residual = 0;
        for (int it = 0; it < N; ++it) {
            do_step(s, grid_);
        }

        const auto grav = grid_->grav_curr_.to_vector();
        for (double v : grav) {
            residual = std::fmax(residual, std::fabs(v));
        }

        CONFIRM_TRUE(residual < 0.05 * peak0);
    }
}

TEST("Dirichlet BC: ZeroDirichlet reflects (negative sign), same pulse") {
    // Контрольный тест: без radiative импульс ОБЯЗАН вернуться.
    // Это защищает от ложнопозитива предыдущего теста (болванка, обнуляющая поле).
    auto g = make_grid(200, 4, 4, 2.0, 1.0);
    auto p = make_params(g, 1.0);     // is_radiative=false, M=0 → φ_boundary = 0
    auto grid_ = rrgsim::common::initialize_grid_context_(g);
    WaveSphSolverTester s{p}; s.setup(grid_);
    double dt = s.get_dt(), c = 1.0, r1 = 0.8;
    auto prof=[&](double r,double t){ double x=r-r1-c*t; return std::exp(-200*x*x)/r; };
    grid_->grav_curr_.copy_vector(sample_field(g,[&](double r,double,double){return prof(r,0);}));
    grid_->grav_prev_.copy_vector(sample_field(g,[&](double r,double,double){return prof(r,-dt);}));

    double peak0 = 0;
    {
        const auto grav = grid_->grav_curr_.to_vector();
        for (double v : grav) {
            peak0 = std::fmax(peak0, std::fabs(v));
        }
    }

    int N = int((2.0*(g.radius_max - r1) + 0.6) / (c*dt));
    for (int it = 0; it < N; ++it) {
        do_step(s, grid_);
    }
    double residual = 0;
    const auto grav = grid_->grav_curr_.to_vector();
    for (double v : grav) {
        residual = std::fmax(residual, std::fabs(v));
    }
    CONFIRM_TRUE(residual > 0.3 * peak0);
}

TEST("Radiative BC: static monopole background -GM/r is preserved") {
    // ψ = φ − φ_mono = 0 ⇒ поле не должно эволюционировать
    auto g = make_grid(64, 8, 8, 4.0, 1.0);
    const double M = 2.0;
    auto p = make_params(g);
    auto& b = std::get<rrgsim::wave::MonopoleBoundaryParams>(p.boundary_params);
    b.total_mass = M; b.is_radiative = true;
    auto grid_ = rrgsim::common::initialize_grid_context_(g);
    WaveSphSolverTester s{p}; s.setup(grid_);

    auto init = sample_field(g,[&](double r,double,double){ return -M/r; });
    grid_->grav_curr_.copy_vector(init);
    grid_->grav_prev_.copy_vector(init);
    for (int it = 0; it < 200; ++it) {
        do_step(s, grid_);
    }
    auto out = grid_->grav_curr_.to_vector();
    for (int i = g.nr/2; i < g.nr; ++i) {          // внешняя половина
        size_t id = sph_index(i, g.nt / 2, 0, g);
        CONFIRM_TRUE(close(out[id], init[id], 5e-2));
    }
}

TEST("Periodic in phi: shift-invariance of the step operator") {
    // Сдвиг начального поля на m ячеек по φ ⇒ результат сдвинут на те же m ячеек.
    auto g = make_grid(16, 8, 16);
    auto f = [](double r,double th,double ph){ return r*std::sin(th)*std::cos(ph); };
    const int shift = 5;
    double dphi = TWO_PI / g.np;

    auto run = [&](double ph0){
        auto grid_ = rrgsim::common::initialize_grid_context_(g);
        WaveSphSolverTester s{make_params(g)}; s.setup(grid_);
        auto init = sample_field(g,[&](double r,double th,double ph){return f(r,th,ph+ph0);});
        grid_->grav_curr_.copy_vector(init);
        grid_->grav_prev_.copy_vector(init);
        return do_step(s, grid_);
    };
    auto A = run(0.0), B = run(shift*dphi);
    for (int i = 0; i < g.nr-1; ++i)
    for (int j = 0; j < g.nt; ++j)
    for (int k = 0; k < g.np; ++k) {
        size_t a = (size_t(i)*g.nt+j)*g.np + (k+shift)%g.np;
        size_t b = (size_t(i)*g.nt+j)*g.np + k;
        CONFIRM_TRUE(close(A[a], B[b], 1e-10, 1e-13));
    }
}

TEST("Axisymmetry: m=0 field stays independent of phi") {
    auto g = make_grid(24, 16, 16);
    auto grid_ = rrgsim::common::initialize_grid_context_(g);
    WaveSphSolverTester s{make_params(g)}; s.setup(grid_);
    auto init = sample_field(g,[](double r,double th,double){return r*r*std::cos(th);});
    grid_->grav_curr_.copy_vector(init);
    grid_->grav_prev_.copy_vector(init);
    for (int it = 0; it < 50; ++it) {
        do_step(s, grid_);
    }
    auto o = grid_->grav_curr_.to_vector();
    for (int i = 0; i < g.nr; ++i)
    for (int j = 0; j < g.nt; ++j)
    for (int k = 1; k < g.np; ++k) {
        CONFIRM_TRUE(
            close(
                o[(size_t(i)*g.nt+j)*g.np+k],
                o[(size_t(i)*g.nt+j)*g.np],
                1e-12,
                1e-14
            )
        );

    }
}

#pragma endregion