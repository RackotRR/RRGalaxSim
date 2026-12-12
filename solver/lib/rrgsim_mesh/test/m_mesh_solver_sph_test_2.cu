#include "MereTDD/MereTDD.h"

#include <co_info_structs.h>
#include <co_grid_context.cuh>
#include <co_particles_context.cuh>
#include <m_mesh_utils.cuh>
#include <m_common_mesh_solver.cuh>
#include <m_mesh_solver_sph.cuh>

#include <algorithm>
#include <cmath>
#include <vector>
#include <random>

namespace {

using namespace rrgsim::common;
using namespace rrgsim::mesh::sph;

// Допустимая погрешность в зависимости от точности типа real (float / double)
constexpr real EPS_TIGHT = (sizeof(real) == sizeof(double)) ? static_cast<real>(1e-11) : static_cast<real>(1e-4);
constexpr real EPS_LOOSE = (sizeof(real) == sizeof(double)) ? static_cast<real>(1e-9)  : static_cast<real>(5e-4);

inline bool is_close(real a, real b, real tol = EPS_TIGHT) {
    const real diff = std::abs(a - b);
    const real scale = std::max({static_cast<real>(1.0), std::abs(a), std::abs(b)});
    return diff <= tol * scale;
}

inline void confirm_cuda_ok() {
    cudaError_t err = cudaDeviceSynchronize();
    CONFIRM(cudaSuccess, err);
    err = cudaGetLastError();
    CONFIRM(cudaSuccess, err);
}

// Наследник для доступа к protected методам, если требуется их изолированный вызов
class TestableSphMeshSolver : public SphMeshSolver {
public:
    using SphMeshSolver::init;
    using SphMeshSolver::assign_particles_to_cells;
    using SphMeshSolver::deposit_mass;
};

// Вспомогательные геометрические функции на хосте
namespace sph_geom {

    // Граница ячейки по радиусу
    inline double edge_r(int i, const SphGridInfo& gi) {
        const double x = static_cast<double>(i) / static_cast<double>(gi.nr);
        return gi.radius_max * std::pow(x, gi.proj_r_degree);
    }

    // cos(theta) на границе ячейки j, согласованный с xt = 0.5 * (1 - cos(theta))
    inline double edge_cos_theta(int j, const SphGridInfo& gi) {
        const double x = static_cast<double>(j) / static_cast<double>(gi.nt);
        return 1.0 - 2.0 * x;
    }

    // Точный физический объём ячейки (i, j, k)
    inline real cell_volume(int i, int j, int /*k*/, const SphGridInfo& gi) {
        const double r0 = edge_r(i, gi);
        const double r1 = edge_r(i + 1, gi);
        const double dr3_3 = (r1 * r1 * r1 - r0 * r0 * r0) / 3.0;

        const double cos_t0 = edge_cos_theta(j, gi);
        const double cos_t1 = edge_cos_theta(j + 1, gi);
        const double d_cos_t = cos_t0 - cos_t1; // > 0, т.к. theta растёт от 0 до pi

        const double d_phi = TWO_PI / static_cast<double>(gi.np);

        return static_cast<real>(dr3_3 * d_cos_t * d_phi);
    }

    // Перевод сферических координат (r, theta, phi) в декартовы (x, y, z)
    inline real3 spherical_to_rect(real r, real theta, real phi) {
        const real sin_t = std::sin(theta);
        return make_real3(
            r * sin_t * std::cos(phi),
            r * sin_t * std::sin(phi),
            r * std::cos(theta)
        );
    }

    // Декартовы координаты центра ячейки (i, j, k)
    inline real3 cell_center_rect(int i, int j, int k, const SphGridInfo& gi) {
        const real r     = cell_center_r(i, gi);
        const real theta = cell_center_theta(j, gi);
        const real phi   = cell_center_phi(k, gi);
        return spherical_to_rect(r, theta, phi);
    }

} // namespace sph_geom

// Фикстура инициализации сферической сетки и частиц
struct TestSphSimulationFixture {
    SphGridInfo sph_info;
    GridInfoVariant grid_info;
    sParticlesContext_ particles_ = nullptr;
    sParticlesContext particles   = nullptr;
    sGridContext_ grid_           = nullptr;
    sGridContext grid             = nullptr;
    TestableSphMeshSolver solver;

    TestSphSimulationFixture(ParticlesData pdata, const SphGridInfo& gi)
        : sph_info(gi), grid_info(gi)
    {
        pdata.info.ntotal = static_cast<int>(pdata.pos.size());
        if (pdata.vel.empty()) {
            pdata.vel.assign(pdata.pos.size(), make_real3(0, 0, 0));
        }
        if (pdata.soft2.empty()) {
            // Характерный масштаб ячейки для сглаживания
            const real dr_avg = static_cast<real>(gi.radius_max / gi.nr);
            const real s2 = static_cast<real>(0.25) * dr_avg * dr_avg;
            pdata.soft2.assign(pdata.pos.size(), s2);
        }

        particles_ = initialize_particles_context_(pdata);
        particles  = initialize_particles_context(std::move(pdata));
        grid       = initialize_grid_context(grid_info);
        grid_      = initialize_grid_context_(grid_info);

        solver.convert_particles_to_grid(particles_, grid_);
        confirm_cuda_ok();
    }

    size_t total_cells() const {
        return static_cast<size_t>(sph_info.nr)
             * static_cast<size_t>(sph_info.nt)
             * static_cast<size_t>(sph_info.np);
    }

    // Вычисляет полную массу на сетке путём интегрирования плотности по объёму ячеек
    real compute_total_grid_mass() const {
        std::vector<real> host_rho = grid_->rho_.to_vector();
        double total_mass = 0.0; // Аккумулируем в double во избежание потери точности

        for (int k = 0; k < sph_info.np; ++k) {
            for (int j = 0; j < sph_info.nt; ++j) {
                for (int i = 0; i < sph_info.nr; ++i) {
                    const size_t idx = sph_index(i, j, k, sph_info);
                    const double vol = static_cast<double>(sph_geom::cell_volume(i, j, k, sph_info));
                    total_mass += static_cast<double>(host_rho[idx]) * vol;
                }
            }
        }
        return static_cast<real>(total_mass);
    }
};

// Генератор детерминированного облака частиц внутри сферы радиуса R_max * margin
ParticlesData generate_random_particles(
    int count,
    double r_max_limit,
    uint32_t seed = 42
) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> dist_u(0.01, 0.99); // избегаем строгого попадания за границу R_max
    std::uniform_real_distribution<double> dist_cos(-0.995, 0.995);
    std::uniform_real_distribution<double> dist_phi(0.0, TWO_PI);
    std::uniform_real_distribution<double> dist_mass(0.5, 3.5);

    ParticlesData pdata;
    pdata.pos.reserve(count);
    pdata.mass.reserve(count);

    for (int p = 0; p < count; ++p) {
        // Кубический корень для относительно равномерного заполнения объёма, но с проверкой и центра
        const real r     = static_cast<real>(r_max_limit * std::cbrt(dist_u(gen)));
        const real theta = static_cast<real>(std::acos(dist_cos(gen)));
        const real phi   = static_cast<real>(dist_phi(gen));

        pdata.pos.push_back(sph_geom::spherical_to_rect(r, theta, phi));
        pdata.mass.push_back(static_cast<real>(dist_mass(gen)));
    }
    return pdata;
}

SphGridInfo make_default_sph_grid() {
    SphGridInfo gi{};
    gi.nr = 16;
    gi.nt = 16;
    gi.np = 32;
    gi.radius_max = 10.0;
    gi.proj_r_degree = 2.0; // квадратичное сгущение к центру (r = R * x^2)
    return gi;
}

} // anonymous namespace

// ============================================================================
// ТЕСТ 1: Геометрическая целостность объёмов и учёт частиц в ячейках
// ============================================================================
TEST("SphMesh: Cell volume partition and particle counting conservation") {
    const SphGridInfo gi = make_default_sph_grid();

    // 1. Проверяем, что сумма аналитических объёмов ячеек равна 4/3 * pi * R^3
    double sum_vol = 0.0;
    for (int k = 0; k < gi.np; ++k) {
        for (int j = 0; j < gi.nt; ++j) {
            for (int i = 0; i < gi.nr; ++i) {
                sum_vol += sph_geom::cell_volume(i, j, k, gi);
            }
        }
    }
    const double sphere_vol = (4.0 / 3.0) * PI * std::pow(gi.radius_max, 3);
    CONFIRM_TRUE(is_close(static_cast<real>(sum_vol), static_cast<real>(sphere_vol), EPS_TIGHT));

    // 2. Проверяем, что при распределении по ячейкам ни одна частица не потерялась
    const int n_particles = 1500;
    ParticlesData pdata = generate_random_particles(n_particles, gi.radius_max * 0.85, 101);
    TestSphSimulationFixture fix(pdata, gi);

    const auto host_cells = fix.grid_->cell_info_.to_vector();
    CONFIRM(fix.total_cells(), host_cells.size());

    int counted_particles = 0;
    for (const auto& cell : host_cells) {
        CONFIRM_TRUE(cell.count >= 0);
        counted_particles += cell.count;
    }
    CONFIRM(n_particles, counted_particles);
}

// ============================================================================
// ТЕСТ 2: Точное попадание одной частицы в центр ячейки (сохранение массы)
// ============================================================================
TEST("SphMesh: Single particle at cell center conserves mass") {
    const SphGridInfo gi = make_default_sph_grid();

    // Выбираем внутреннюю ячейку вдали от границ
    const int ci = 7, cj = 6, ck = 11;
    const real particle_mass = static_cast<real>(4.25);

    ParticlesData pdata;
    pdata.pos.push_back(sph_geom::cell_center_rect(ci, cj, ck, gi));
    pdata.mass.push_back(particle_mass);

    TestSphSimulationFixture fix(pdata, gi);

    const real grid_mass = fix.compute_total_grid_mass();
    CONFIRM_TRUE(is_close(grid_mass, particle_mass, EPS_TIGHT));

    // Проверяем неотрицательность плотности по всей сетке
    const auto host_rho = fix.grid_->rho_.to_vector();
    for (real rho_val : host_rho) {
        CONFIRM_TRUE(rho_val >= static_cast<real>(-EPS_TIGHT));
    }
}

// ============================================================================
// ТЕСТ 3: Консервативность массы на случайном облаке и разной степени сгущения
// ============================================================================
TEST("SphMesh: Total mass conservation for random cloud with radial clustering") {
    for (double p_deg : {1.0, 1.8, 3.0}) {
        SphGridInfo gi = make_default_sph_grid();
        gi.proj_r_degree = p_deg;

        // Держим частицы внутри R_max с запасом на радиус ядра проецирования (CIC/TSC),
        // чтобы масса не вытекала за открытую внешнюю границу сетки
        ParticlesData pdata = generate_random_particles(2500, gi.radius_max * 0.75, 2026);

        double expected_mass = 0.0;
        for (real m : pdata.mass) {
            expected_mass += static_cast<double>(m);
        }

        TestSphSimulationFixture fix(pdata, gi);
        const real grid_mass = fix.compute_total_grid_mass();

        CONFIRM_TRUE(is_close(grid_mass, static_cast<real>(expected_mass), EPS_LOOSE));
    }
}

// ============================================================================
// ТЕСТ 4: Консервативность вблизи особенностей сферических координат
// (центр r -> 0, северный/южный полюса theta -> 0, pi, шов phi = 0 / 2*pi)
// ============================================================================
TEST("SphMesh: Mass conservation across coordinate singularities") {
    const SphGridInfo gi = make_default_sph_grid();

    const real r_inner = cell_center_r(0, gi) * static_cast<real>(0.5);
    const real r_mid   = static_cast<real>(gi.radius_max * 0.45);

    ParticlesData pdata;
    // 1. Вблизи центра координат r -> 0
    pdata.pos.push_back(make_real3(0, 0, 0));
    pdata.mass.push_back(static_cast<real>(1.5));

    pdata.pos.push_back(sph_geom::spherical_to_rect(r_inner, static_cast<real>(1.1), static_cast<real>(2.3)));
    pdata.mass.push_back(static_cast<real>(2.0));

    // 2. Вблизи северного (theta -> 0) и южного (theta -> pi) полюсов
    pdata.pos.push_back(sph_geom::spherical_to_rect(r_mid, static_cast<real>(1e-4), static_cast<real>(0.7)));
    pdata.mass.push_back(static_cast<real>(1.75));

    pdata.pos.push_back(sph_geom::spherical_to_rect(r_mid, static_cast<real>(PI - 1e-4), static_cast<real>(4.1)));
    pdata.mass.push_back(static_cast<real>(2.25));

    // 3. Прямо на периодическом разрезе по долготе phi = 0 и phi = 2*pi - eps
    pdata.pos.push_back(sph_geom::spherical_to_rect(r_mid, static_cast<real>(HALF_PI), static_cast<real>(1e-6)));
    pdata.mass.push_back(static_cast<real>(3.0));

    pdata.pos.push_back(sph_geom::spherical_to_rect(r_mid, static_cast<real>(HALF_PI), static_cast<real>(TWO_PI - 1e-6)));
    pdata.mass.push_back(static_cast<real>(3.5));

    real expected_mass = 0;
    for (real m : pdata.mass) expected_mass += m;

    TestSphSimulationFixture fix(pdata, gi);
    const real grid_mass = fix.compute_total_grid_mass();

    CONFIRM_TRUE(is_close(grid_mass, expected_mass, EPS_LOOSE));
}

// ============================================================================
// ТЕСТ 5: Разбиение единицы (Partition of Unity) при интерполяции с сетки на частицы
// Константный потенциал и константное поле ускорений должны передаваться без искажений
// ============================================================================
TEST("SphMesh: Grid-to-Particle preserves constant potential and acceleration fields") {
    const SphGridInfo gi = make_default_sph_grid();
    ParticlesData pdata = generate_random_particles(800, gi.radius_max * 0.75, 777);

    TestSphSimulationFixture fix(pdata, gi);
    const size_t n_cells = fix.total_cells();

    // 1. Задаём постоянный гравитационный потенциал во всех узлах сетки
    const real const_phi_val = static_cast<real>(-12.345);
    std::vector<real> host_grav(n_cells, const_phi_val);
    fix.grid_->grav_curr_.copy_vector(host_grav);
    fix.grid_->grav_prev_.copy_vector(host_grav);
    fix.grid_->grav_next_.copy_vector(host_grav);

    fix.solver.project_grid_grav_on_particles(fix.grid_, fix.particles_);
    confirm_cuda_ok();

    const std::vector<real> p_grav = fix.particles_->grav_.to_vector();
    CONFIRM(pdata.pos.size(), p_grav.size());
    for (real val : p_grav) {
        CONFIRM_TRUE(is_close(val, const_phi_val, EPS_LOOSE));
    }

    // 2. Задаём однородное векторное поле ускорений на сетке.
    // ВНИМАНИЕ: Если acc_ на сетке хранится в сферическом базисе (a_r, a_theta, a_phi),
    // пересчитайте вектор ниже для каждого центра ячейки через локальный базис!
    // Здесь проверяется стандартный случай хранения декартовых компонент (ax, ay, az).
    const real3 const_acc = make_real3(
        static_cast<real>(1.25),
        static_cast<real>(-2.50),
        static_cast<real>(0.75)
    );
    std::vector<real3> host_acc(n_cells, const_acc);
    fix.grid_->acc_.copy_vector(host_acc);

    // Обнуляем ускорения частиц перед проекцией
    std::vector<real3> zero_p_acc(pdata.pos.size(), make_real3(0, 0, 0));
    fix.particles_->acc_.copy_vector(zero_p_acc);

    fix.solver.project_grid_acceleration_on_particles(fix.grid_, fix.particles_);
    confirm_cuda_ok();

    const std::vector<real3> p_acc = fix.particles_->acc_.to_vector();
    for (const auto& a : p_acc) {
        CONFIRM_TRUE(is_close(a.x, const_acc.x, EPS_LOOSE));
        CONFIRM_TRUE(is_close(a.y, const_acc.y, EPS_LOOSE));
        CONFIRM_TRUE(is_close(a.z, const_acc.z, EPS_LOOSE));
    }
}

// ============================================================================
// ТЕСТ 6: Взаимная согласованность P2G и G2P (самосопряжённость весов интерполяции)
// Для консервативных схем: sum_c (rho_c * V_c * Phi_c) == sum_p (m_p * Phi(x_p))
// ============================================================================
TEST("SphMesh: Adjoint consistency (energy conservation) between deposit_mass and G2P") {
    const SphGridInfo gi = make_default_sph_grid();
    ParticlesData pdata = generate_random_particles(1200, gi.radius_max * 0.70, 999);

    TestSphSimulationFixture fix(pdata, gi);

    // Задаём гладкое неоднородное скалярное поле потенциала на сетке
    std::vector<real> host_grav(fix.total_cells());
    for (int k = 0; k < gi.np; ++k) {
        for (int j = 0; j < gi.nt; ++j) {
            for (int i = 0; i < gi.nr; ++i) {
                const size_t idx = sph_index(i, j, k, gi);
                const real3 c = sph_geom::cell_center_rect(i, j, k, gi);
                // Гладкая квадратично-линейная функция координат
                host_grav[idx] = static_cast<real>(0.1) * (c.x * c.x + c.y * c.y + c.z * c.z)
                               + static_cast<real>(0.5) * c.z
                               - static_cast<real>(3.0);
            }
        }
    }

    fix.grid_->grav_curr_.copy_vector(host_grav);
    fix.solver.project_grid_grav_on_particles(fix.grid_, fix.particles_);
    confirm_cuda_ok();

    // Вычисляем потенциальную энергию на сетке: E_grid = sum_{i,j,k} rho_{ijk} * V_{ijk} * Phi_{ijk}
    const std::vector<real> host_rho = fix.grid_->rho_.to_vector();
    double energy_grid = 0.0;
    for (int k = 0; k < gi.np; ++k) {
        for (int j = 0; j < gi.nt; ++j) {
            for (int i = 0; i < gi.nr; ++i) {
                const size_t idx = sph_index(i, j, k, gi);
                const double vol = static_cast<double>(sph_geom::cell_volume(i, j, k, gi));
                energy_grid += static_cast<double>(host_rho[idx]) * vol * static_cast<double>(host_grav[idx]);
            }
        }
    }

    // Вычисляем потенциальную энергию на частицах: E_part = sum_p m_p * Phi_p
    const std::vector<real> p_grav = fix.particles_->grav_.to_vector();
    double energy_particles = 0.0;
    for (size_t p = 0; p < pdata.mass.size(); ++p) {
        energy_particles += static_cast<double>(pdata.mass[p]) * static_cast<double>(p_grav[p]);
    }

    // Если P2G и G2P используют идентичные веса W_{pc}, скалярное произведение совпадает до машинной точности!
    CONFIRM_TRUE(is_close(static_cast<real>(energy_grid), static_cast<real>(energy_particles), EPS_LOOSE));
}

// ============================================================================
// ТЕСТ 7: Закон сохранения полного импульса (отсутствие нефизичной самосилы)
// Симметричная система частиц должна иметь нулевой суммарный импульс сил
// ============================================================================
TEST("SphMesh: Zero net force (momentum conservation) for symmetric particle distribution") {
    const SphGridInfo gi = make_default_sph_grid();

    // Создаём центрально-симметричные пары частиц (+r и -r с одинаковой массой)
    ParticlesData base = generate_random_particles(400, gi.radius_max * 0.65, 555);
    ParticlesData sym_pdata;
    sym_pdata.pos.reserve(base.pos.size() * 2);
    sym_pdata.mass.reserve(base.mass.size() * 2);

    for (size_t idx = 0; idx < base.pos.size(); ++idx) {
        const real3 p = base.pos[idx];
        const real  m = base.mass[idx];

        sym_pdata.pos.push_back(p);
        sym_pdata.mass.push_back(m);

        sym_pdata.pos.push_back(make_real3(-p.x, -p.y, -p.z));
        sym_pdata.mass.push_back(m);
    }

    TestSphSimulationFixture fix(sym_pdata, gi);

    // Задаём граничные условия по центру масс (0,0,0) и решаем поле ускорений
    real total_mass = 0;
    for (real m : sym_pdata.mass) total_mass += m;

    fix.solver.calc_grav_by_center_of_mass(fix.grid_, make_real3(0, 0, 0), total_mass);
    fix.solver.calc_acceleration_field(fix.grid_);
    fix.solver.project_grid_acceleration_on_particles(fix.grid_, fix.particles_);
    confirm_cuda_ok();

    const std::vector<real3> p_acc = fix.particles_->acc_.to_vector();
    double fx = 0.0, fy = 0.0, fz = 0.0;
    double force_norm = 0.0;

    for (size_t p = 0; p < sym_pdata.mass.size(); ++p) {
        const double m  = static_cast<double>(sym_pdata.mass[p]);
        const double ax = static_cast<double>(p_acc[p].x);
        const double ay = static_cast<double>(p_acc[p].y);
        const double az = static_cast<double>(p_acc[p].z);

        fx += m * ax;
        fy += m * ay;
        fz += m * az;
        force_norm += m * std::sqrt(ax * ax + ay * ay + az * az);
    }

    // Проверяем, что поле нетривиально (силы реально посчитаны), а сумма сил равна нулю
    CONFIRM_TRUE(force_norm > 0.0);
    CONFIRM_TRUE(std::abs(fx) <= EPS_LOOSE * force_norm);
    CONFIRM_TRUE(std::abs(fy) <= EPS_LOOSE * force_norm);
    CONFIRM_TRUE(std::abs(fz) <= EPS_LOOSE * force_norm);
}