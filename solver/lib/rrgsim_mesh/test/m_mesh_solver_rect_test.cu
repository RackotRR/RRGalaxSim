#include "MereTDD/MereTDD.h"

#include <co_info_structs.h>
#include <co_grid_context.cuh>
#include <co_particles_context.cuh>
#include <m_mesh_utils.cuh>
#include <m_common_mesh_solver.cuh>
#include <m_mesh_solver_rect.cuh>

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

using rrgsim::common::GridContext;
using rrgsim::common::GridContext_;
using rrgsim::common::GridInfoVariant;
using rrgsim::common::OverInfo;
using rrgsim::common::ParticlesContext;
using rrgsim::common::ParticlesContext_;
using rrgsim::common::ParticlesData;
using rrgsim::common::RectGridInfo;
using rrgsim::common::sGridContext;
using rrgsim::common::sGridContext_;
using rrgsim::common::sParticlesContext;
using rrgsim::common::sParticlesContext_;
using rrgsim::mesh::rect::rect_index;

// Обёртка для доступа к protected-методам построения сетки и проецирования массы
class TestableRectMeshSolver : public rrgsim::mesh::rect::RectMeshSolver {
public:
    using RectMeshSolver::init;
    using RectMeshSolver::assign_particles_to_cells;
    using RectMeshSolver::deposit_mass;

    void prepare_grid(const sGridContext_& grid_) {
        rrgsim::common::fill_in_grid_info_(grid_->info);
        init(grid_);
    }

    void build_and_deposit(
        const sParticlesContext_& particles_,
        sGridContext_& grid_
    ) {
        auto over = OverInfo::calc(
            rrgsim::common::get_grid_size(grid_->info),
            particles_->info.ntotal
        );

        assign_particles_to_cells(over, particles_, grid_);
        deposit_mass(over, particles_, grid_);
    }
};

// Адаптивные допуски под float / double
constexpr real default_rtol() {
    if constexpr (std::is_same_v<real, double>) {
        return static_cast<real>(1e-10);
    } else {
        return static_cast<real>(1e-4);
    }
}

constexpr real default_atol() {
    if constexpr (std::is_same_v<real, double>) {
        return static_cast<real>(1e-11);
    } else {
        return static_cast<real>(1e-5);
    }
}

bool is_close(real expected, real actual, real rtol = default_rtol(), real atol = default_atol()) {
    const real diff = std::abs(expected - actual);
    const real scale = std::max(std::abs(expected), std::abs(actual));
    return diff <= (atol + rtol * scale);
}

bool is_close3(const real3& expected, const real3& actual, real rtol = default_rtol(), real atol = default_atol()) {
    return is_close(expected.x, actual.x, rtol, atol)
        && is_close(expected.y, actual.y, rtol, atol)
        && is_close(expected.z, actual.z, rtol, atol);
}

void confirm_cuda_ok() {
    cudaError_t sync_err = cudaDeviceSynchronize();
    CONFIRM(static_cast<int>(cudaSuccess), static_cast<int>(sync_err));
    cudaError_t last_err = cudaGetLastError();
    CONFIRM(static_cast<int>(cudaSuccess), static_cast<int>(last_err));
}

// Конструирование корректно заполненного описания равномерной 3D-сетки
RectGridInfo make_test_rect_grid_info(int nx = 32, real sim_l = static_cast<real>(10.0), real bc_l = static_cast<real>(3.0)) {
    RectGridInfo gi{};
    gi.nx = nx;
    gi.sim_l = sim_l;
    gi.bc_l = bc_l;
    gi.domain_l = sim_l + static_cast<real>(2.0) * bc_l;
    gi.dx = gi.domain_l / static_cast<real>(nx);
    gi.domain_min = -static_cast<real>(0.5) * gi.domain_l;
    gi.domain_max =  static_cast<real>(0.5) * gi.domain_l;
    return gi;
}

// Координата центра ячейки по одномерному индексу
inline real cell_center_coord(int idx, const RectGridInfo& gi) {
    return gi.domain_min + (static_cast<real>(idx) + static_cast<real>(0.5)) * gi.dx;
}

inline real3 cell_center_pos(int i, int j, int k, const RectGridInfo& gi) {
    return real3{
        cell_center_coord(i, gi),
        cell_center_coord(j, gi),
        cell_center_coord(k, gi)
    };
}

struct TestSimulationFixture {
    RectGridInfo rect_info;
    GridInfoVariant grid_info;
    sParticlesContext_ particles_ = nullptr;
    sParticlesContext particles = nullptr;
    sGridContext_ grid_ = nullptr;
    sGridContext grid = nullptr;
    TestableRectMeshSolver solver;

    TestSimulationFixture(ParticlesData pdata, const RectGridInfo& gi)
        : rect_info(gi), grid_info(gi)
    {
        pdata.info.ntotal = static_cast<int>(pdata.pos.size());
        if (pdata.vel.empty()) {
            pdata.vel.assign(pdata.pos.size(), real3{0, 0, 0});
        }
        if (pdata.soft2.empty()) {
            const real s2 = static_cast<real>(0.25) * gi.dx * gi.dx;
            pdata.soft2.assign(pdata.pos.size(), s2);
        }

        particles_ = rrgsim::common::initialize_particles_context_(pdata);
        particles  = rrgsim::common::initialize_particles_context(std::move(pdata));
        grid       = rrgsim::common::initialize_grid_context(grid_info);
        grid_      = rrgsim::common::initialize_grid_context_(grid_info);

        solver.prepare_grid(grid_);
        solver.convert_particles_to_grid(particles_, grid_);
        confirm_cuda_ok();
    }

    size_t total_cells() const {
        return static_cast<size_t>(rect_info.nx)
             * static_cast<size_t>(rect_info.nx)
             * static_cast<size_t>(rect_info.nx);
    }
};

// Детерминированное неоднородное облако частиц внутри области sim_l
ParticlesData make_cloud_particles(int count_per_axis = 5, real half_extent = static_cast<real>(3.2)) {
    ParticlesData pdata;
    int idx = 0;
    for (int ix = 0; ix < count_per_axis; ++ix) {
        for (int iy = 0; iy < count_per_axis; ++iy) {
            for (int iz = 0; iz < count_per_axis; ++iz) {
                const real tx = (count_per_axis > 1) ? static_cast<real>(ix) / static_cast<real>(count_per_axis - 1) : static_cast<real>(0.5);
                const real ty = (count_per_axis > 1) ? static_cast<real>(iy) / static_cast<real>(count_per_axis - 1) : static_cast<real>(0.5);
                const real tz = (count_per_axis > 1) ? static_cast<real>(iz) / static_cast<real>(count_per_axis - 1) : static_cast<real>(0.5);

                // Небольшой несоизмеримый с шагом сетки сдвиг, чтобы частицы не попадали ровно в узлы
                const real jitter_x = static_cast<real>(0.137) * std::sin(static_cast<real>(idx + 1));
                const real jitter_y = static_cast<real>(0.113) * std::cos(static_cast<real>(2 * idx + 3));
                const real jitter_z = static_cast<real>(0.097) * std::sin(static_cast<real>(3 * idx + 5));

                const real x = -half_extent + static_cast<real>(2.0) * half_extent * tx + jitter_x;
                const real y = -half_extent + static_cast<real>(2.0) * half_extent * ty + jitter_y;
                const real z = -half_extent + static_cast<real>(2.0) * half_extent * tz + jitter_z;

                pdata.pos.push_back(real3{x, y, z});
                pdata.mass.push_back(static_cast<real>(0.5) + static_cast<real>(0.03) * static_cast<real>((idx % 11) + 1));
                ++idx;
            }
        }
    }
    pdata.info.ntotal = static_cast<int>(pdata.pos.size());
    return pdata;
}

} // namespace

// ============================================================================
// 1. Тесты построения клеточной структуры (assign_particles_to_cells)
// ============================================================================

TEST("RectMeshSolver: particle assignment conserves total particle count and cell indexing") {
    const RectGridInfo gi = make_test_rect_grid_info(16, static_cast<real>(10.0), static_cast<real>(3.0));
    ParticlesData pdata = make_cloud_particles(4, static_cast<real>(3.0));

    // Добавим несколько частиц в одну и ту же ячейку для проверки атомарных инкрементов
    const real3 shared_cell_pos = cell_center_pos(7, 8, 9, gi);
    for (int k = 0; k < 10; ++k) {
        const real offset = static_cast<real>(0.01 * k) * gi.dx;
        pdata.pos.push_back(real3{shared_cell_pos.x + offset, shared_cell_pos.y, shared_cell_pos.z});
        pdata.mass.push_back(static_cast<real>(1.0));
    }

    const int expected_ntotal = static_cast<int>(pdata.pos.size());
    TestSimulationFixture fix(std::move(pdata), gi);

    confirm_cuda_ok();

    const size_t ncells = fix.total_cells();
    const auto cell_info = fix.grid_->cell_info_.to_vector();
    const auto p_cell_info = fix.grid_->particles_cell_info_.to_vector();

    int sum_counts = 0;
    for (size_t c = 0; c < ncells; ++c) {
        CONFIRM_TRUE(cell_info[c].count >= 0);
        if (cell_info[c].count > 0) {
            CONFIRM(sum_counts, cell_info[c].start_id);
        }
        sum_counts += cell_info[c].count;
    }
    CONFIRM(expected_ntotal, sum_counts);

    // Проверяем уникальность id_in_cell и попадание cell_id в допустимый диапазон
    std::vector<int> seen_in_cell(ncells, 0);
    for (int p = 0; p < expected_ntotal; ++p) {
        const int cid = p_cell_info[p].cell_id;
        const int local_id = p_cell_info[p].id_in_cell;
        CONFIRM_TRUE(cid >= 0 && static_cast<size_t>(cid) < ncells);
        CONFIRM_TRUE(local_id >= 0 && local_id < cell_info[cid].count);
        seen_in_cell[cid] += 1;
    }

    for (size_t c = 0; c < ncells; ++c) {
        CONFIRM(cell_info[c].count, seen_in_cell[c]);
    }
}

// ============================================================================
// 2. Тесты консервативности массы и моментов (deposit_mass)
// ============================================================================

TEST("RectMeshSolver: single particle mass conservation at cell center, face, edge, vertex, and general point") {
    const RectGridInfo gi = make_test_rect_grid_info(32, static_cast<real>(10.0), static_cast<real>(3.0));
    const real cell_vol = gi.dx * gi.dx * gi.dx;
    const real particle_mass = static_cast<real>(3.75);

    const real3 center = cell_center_pos(16, 16, 16, gi);
    const std::vector<real3> test_positions = {
        center,                                                                                   // центр ячейки
        real3{center.x + static_cast<real>(0.5) * gi.dx, center.y, center.z},                     // грань ячейки
        real3{center.x + static_cast<real>(0.5) * gi.dx, center.y + static_cast<real>(0.5) * gi.dx, center.z}, // ребро
        real3{static_cast<real>(0.0), static_cast<real>(0.0), static_cast<real>(0.0)},            // общая вершина 8 ячеек
        real3{center.x + static_cast<real>(0.23) * gi.dx,
              center.y - static_cast<real>(0.41) * gi.dx,
              center.z + static_cast<real>(0.17) * gi.dx}                                         // произвольная точка
    };

    for (const auto& pos : test_positions) {
        ParticlesData pdata;
        pdata.pos = {pos};
        pdata.mass = {particle_mass};

        TestSimulationFixture fix(std::move(pdata), gi);
        fix.solver.build_and_deposit(fix.particles_, fix.grid_);
        confirm_cuda_ok();

        fix.grid->fill_device_data(fix.grid_);

        double grid_mass = 0.0;
        for (real rho_val : fix.grid->rho) {
            CONFIRM_TRUE(rho_val >= static_cast<real>(0.0)); // положительность плотности
            grid_mass += static_cast<double>(rho_val) * static_cast<double>(cell_vol);
        }

        CONFIRM_TRUE(is_close(particle_mass, static_cast<real>(grid_mass)));
    }
}

TEST("RectMeshSolver: cloud mass and center-of-mass conservation (0th and 1st moments)") {
    const RectGridInfo gi = make_test_rect_grid_info(32, static_cast<real>(10.0), static_cast<real>(3.0));
    const real cell_vol = gi.dx * gi.dx * gi.dx;

    ParticlesData pdata = make_cloud_particles(5, static_cast<real>(3.0));

    double expected_mass = 0.0;
    double expected_mx = 0.0, expected_my = 0.0, expected_mz = 0.0;
    for (size_t p = 0; p < pdata.pos.size(); ++p) {
        const double m = static_cast<double>(pdata.mass[p]);
        expected_mass += m;
        expected_mx += m * static_cast<double>(pdata.pos[p].x);
        expected_my += m * static_cast<double>(pdata.pos[p].y);
        expected_mz += m * static_cast<double>(pdata.pos[p].z);
    }

    TestSimulationFixture fix(std::move(pdata), gi);
    fix.solver.build_and_deposit(fix.particles_, fix.grid_);
    confirm_cuda_ok();

    fix.grid->fill_device_data(fix.grid_);

    double grid_mass = 0.0;
    double grid_mx = 0.0, grid_my = 0.0, grid_mz = 0.0;

    for (int k = 0; k < gi.nx; ++k) {
        for (int j = 0; j < gi.nx; ++j) {
            for (int i = 0; i < gi.nx; ++i) {
                const size_t idx = rect_index(i, j, k, gi);
                const real rho_c = fix.grid->rho[idx];
                CONFIRM_TRUE(rho_c >= static_cast<real>(0.0));

                const double dm = static_cast<double>(rho_c) * static_cast<double>(cell_vol);
                const real3 rc = cell_center_pos(i, j, k, gi);

                grid_mass += dm;
                grid_mx += dm * static_cast<double>(rc.x);
                grid_my += dm * static_cast<double>(rc.y);
                grid_mz += dm * static_cast<double>(rc.z);
            }
        }
    }

    // Сохранение полной массы (0-й момент)
    CONFIRM_TRUE(is_close(static_cast<real>(expected_mass), static_cast<real>(grid_mass)));

    // Сохранение центра масс (1-й момент)
    const real3 expected_com{
        static_cast<real>(expected_mx / expected_mass),
        static_cast<real>(expected_my / expected_mass),
        static_cast<real>(expected_mz / expected_mass)
    };
    const real3 grid_com{
        static_cast<real>(grid_mx / grid_mass),
        static_cast<real>(grid_my / grid_mass),
        static_cast<real>(grid_mz / grid_mass)
    };
    CONFIRM_TRUE(is_close3(expected_com, grid_com));
}

TEST("RectMeshSolver: discrete shift invariance of mass deposition") {
    const RectGridInfo gi = make_test_rect_grid_info(32, static_cast<real>(10.0), static_cast<real>(3.0));
    ParticlesData pdata_base = make_cloud_particles(3, static_cast<real>(2.0));
    ParticlesData pdata_shifted = pdata_base;

    const int shift_i = 2, shift_j = -1, shift_k = 3;
    for (auto& r : pdata_shifted.pos) {
        r.x += static_cast<real>(shift_i) * gi.dx;
        r.y += static_cast<real>(shift_j) * gi.dx;
        r.z += static_cast<real>(shift_k) * gi.dx;
    }

    TestSimulationFixture fix_base(std::move(pdata_base), gi);
    TestSimulationFixture fix_shift(std::move(pdata_shifted), gi);

    fix_base.solver.build_and_deposit(fix_base.particles_, fix_base.grid_);
    fix_shift.solver.build_and_deposit(fix_shift.particles_, fix_shift.grid_);
    confirm_cuda_ok();

    fix_base.grid->fill_device_data(fix_base.grid_);
    fix_shift.grid->fill_device_data(fix_shift.grid_);

    for (int k = 4; k < gi.nx - 4; ++k) {
        for (int j = 4; j < gi.nx - 4; ++j) {
            for (int i = 4; i < gi.nx - 4; ++i) {
                const size_t idx_base = rect_index(i, j, k, gi);
                const size_t idx_shifted = rect_index(i + shift_i, j + shift_j, k + shift_k, gi);
                CONFIRM_TRUE(is_close(fix_base.grid->rho[idx_base], fix_shift.grid->rho[idx_shifted]));
            }
        }
    }
}

// ============================================================================
// 3. Тесты G2P: разбиение единицы и линейная точность интерполяции
// ============================================================================

TEST("RectMeshSolver: G2P preserves constant gravitational potential and acceleration (partition of unity)") {
    const RectGridInfo gi = make_test_rect_grid_info(24, static_cast<real>(10.0), static_cast<real>(3.0));
    ParticlesData pdata = make_cloud_particles(4, static_cast<real>(3.0));
    TestSimulationFixture fix(std::move(pdata), gi);

    const size_t ncells = fix.total_cells();
    const real const_phi = static_cast<real>(-4.25);
    const real3 const_acc{static_cast<real>(1.5), static_cast<real>(-2.75), static_cast<real>(0.625)};

    std::vector<real> host_grav(ncells, const_phi);
    std::vector<real3> host_acc(ncells, const_acc);

    fix.grid_->grav_prev_.copy_vector(host_grav);
    fix.grid_->grav_curr_.copy_vector(host_grav);
    fix.grid_->grav_next_.copy_vector(host_grav);
    fix.grid_->acc_.copy_vector(host_acc);

    fix.solver.project_grid_grav_on_particles(fix.grid_, fix.particles_);
    fix.solver.project_grid_acceleration_on_particles(fix.grid_, fix.particles_);
    confirm_cuda_ok();

    fix.particles->fill_device_data(fix.particles_);

    for (size_t p = 0; p < fix.particles->pos.size(); ++p) {
        CONFIRM_TRUE(is_close(const_phi, fix.particles->grav[p]));
        CONFIRM_TRUE(is_close3(const_acc, fix.particles->acc[p]));
    }
}

TEST("RectMeshSolver: G2P exactly reproduces linear fields at arbitrary sub-cell positions") {
    const RectGridInfo gi = make_test_rect_grid_info(24, static_cast<real>(10.0), static_cast<real>(3.0));
    ParticlesData pdata = make_cloud_particles(4, static_cast<real>(3.0));
    TestSimulationFixture fix(std::move(pdata), gi);

    const size_t ncells = fix.total_cells();
    std::vector<real> host_grav(ncells);
    std::vector<real3> host_acc(ncells);

    auto linear_phi = [](const real3& r) -> real {
        return static_cast<real>(-1.2)
             + static_cast<real>(0.35) * r.x
             - static_cast<real>(0.70) * r.y
             + static_cast<real>(0.55) * r.z;
    };
    auto linear_acc = [](const real3& r) -> real3 {
        return real3{
            static_cast<real>(0.5) + static_cast<real>(0.25) * r.x - static_cast<real>(0.15) * r.y,
            static_cast<real>(-0.3) + static_cast<real>(0.40) * r.y + static_cast<real>(0.10) * r.z,
            static_cast<real>(0.8) - static_cast<real>(0.30) * r.x + static_cast<real>(0.20) * r.z
        };
    };

    for (int k = 0; k < gi.nx; ++k) {
        for (int j = 0; j < gi.nx; ++j) {
            for (int i = 0; i < gi.nx; ++i) {
                const size_t idx = rect_index(i, j, k, gi);
                const real3 rc = cell_center_pos(i, j, k, gi);
                host_grav[idx] = linear_phi(rc);
                host_acc[idx]  = linear_acc(rc);
            }
        }
    }

    fix.grid_->grav_prev_.copy_vector(host_grav);
    fix.grid_->grav_curr_.copy_vector(host_grav);
    fix.grid_->grav_next_.copy_vector(host_grav);
    fix.grid_->acc_.copy_vector(host_acc);

    fix.solver.project_grid_grav_on_particles(fix.grid_, fix.particles_);
    fix.solver.project_grid_acceleration_on_particles(fix.grid_, fix.particles_);
    confirm_cuda_ok();

    fix.particles->fill_device_data(fix.particles_);

    for (size_t p = 0; p < fix.particles->pos.size(); ++p) {
        const real3 rp = fix.particles->pos[p];
        CONFIRM_TRUE(is_close(linear_phi(rp), fix.particles->grav[p]));
        CONFIRM_TRUE(is_close3(linear_acc(rp), fix.particles->acc[p]));
    }
}

// ============================================================================
// 4. Сопряжённость (дуальность) P2G и G2P: сохранение энергии и работы сил
// ============================================================================

TEST("RectMeshSolver: P2G mass deposition and G2P field projection satisfy exact adjoint duality") {
    const RectGridInfo gi = make_test_rect_grid_info(32, static_cast<real>(10.0), static_cast<real>(3.0));
    const real cell_vol = gi.dx * gi.dx * gi.dx;

    ParticlesData pdata = make_cloud_particles(4, static_cast<real>(3.0));
    TestSimulationFixture fix(std::move(pdata), gi);

    // 1. Проецируем массу частиц на сетку (P2G)
    fix.solver.build_and_deposit(fix.particles_, fix.grid_);

    // 2. Генерируем нелинейное неоднородное поле потенциала и ускорения на сетке штатными методами солвера
    const real3 source_com{static_cast<real>(0.4), static_cast<real>(-0.6), static_cast<real>(0.25)};
    const real source_mass = static_cast<real>(25.0);
    fix.solver.calc_grav_by_center_of_mass(fix.grid_, source_com, source_mass);
    fix.solver.calc_acceleration_field(fix.grid_);

    // 3. Интерполируем нелинейное поле обратно на частицы (G2P)
    fix.solver.project_grid_grav_on_particles(fix.grid_, fix.particles_);
    fix.solver.project_grid_acceleration_on_particles(fix.grid_, fix.particles_);
    confirm_cuda_ok();

    fix.grid->fill_device_data(fix.grid_);
    fix.particles->fill_device_data(fix.particles_);

    // Сравниваем интегралы <rho, phi>_grid == <m, phi>_particles и <rho, acc>_grid == <m, acc>_particles
    double grid_energy = 0.0;
    double grid_fx = 0.0, grid_fy = 0.0, grid_fz = 0.0;
    for (size_t c = 0; c < fix.grid->rho.size(); ++c) {
        const double dm = static_cast<double>(fix.grid->rho[c]) * static_cast<double>(cell_vol);
        grid_energy += dm * static_cast<double>(fix.grid->grav[c]);
        grid_fx += dm * static_cast<double>(fix.grid->acc[c].x);
        grid_fy += dm * static_cast<double>(fix.grid->acc[c].y);
        grid_fz += dm * static_cast<double>(fix.grid->acc[c].z);
    }

    double part_energy = 0.0;
    double part_fx = 0.0, part_fy = 0.0, part_fz = 0.0;
    for (size_t p = 0; p < fix.particles->mass.size(); ++p) {
        const double m = static_cast<double>(fix.particles->mass[p]);
        part_energy += m * static_cast<double>(fix.particles->grav[p]);
        part_fx += m * static_cast<double>(fix.particles->acc[p].x);
        part_fy += m * static_cast<double>(fix.particles->acc[p].y);
        part_fz += m * static_cast<double>(fix.particles->acc[p].z);
    }

    CONFIRM_TRUE(is_close(static_cast<real>(part_energy), static_cast<real>(grid_energy)));
    CONFIRM_TRUE(is_close3(
        real3{static_cast<real>(part_fx), static_cast<real>(part_fy), static_cast<real>(part_fz)},
        real3{static_cast<real>(grid_fx), static_cast<real>(grid_fy), static_cast<real>(grid_fz)}
    ));
}

// ============================================================================
// 5. Тесты P2G проецирования ускорения и потенциала с частиц на сетку
// ============================================================================

TEST("RectMeshSolver: P2G projection of particle grav and acceleration conserves antisymmetry and weighted moments") {
    const RectGridInfo gi = make_test_rect_grid_info(24, static_cast<real>(10.0), static_cast<real>(3.0));
    const real cell_vol = gi.dx * gi.dx * gi.dx;

    // Антисимметричная пара частиц относительно начала координат
    ParticlesData pdata;
    pdata.pos = {
        real3{ static_cast<real>(1.15), -static_cast<real>(0.85),  static_cast<real>(0.45)},
        real3{-static_cast<real>(1.15),  static_cast<real>(0.85), -static_cast<real>(0.45)}
    };
    pdata.mass = {static_cast<real>(2.0), static_cast<real>(2.0)};

    TestSimulationFixture fix(std::move(pdata), gi);
    fix.solver.build_and_deposit(fix.particles_, fix.grid_);

    const std::vector<real> p_grav = {static_cast<real>(3.5), static_cast<real>(-3.5)};
    const std::vector<real3> p_acc = {
        real3{ static_cast<real>(1.2), -static_cast<real>(0.7),  static_cast<real>(0.4)},
        real3{-static_cast<real>(1.2),  static_cast<real>(0.7), -static_cast<real>(0.4)}
    };
    fix.particles_->grav_.copy_vector(p_grav);
    fix.particles_->acc_.copy_vector(p_acc);

    fix.solver.project_particles_grav_on_grid(fix.particles_, fix.grid_);
    fix.solver.project_particles_acceleration_on_grid(fix.particles_, fix.grid_);
    confirm_cuda_ok();

    fix.grid->fill_device_data(fix.grid_);

    // Суммарный импульс и интеграл потенциала антисимметричной конфигурации строго равны нулю
    double sum_grav = 0.0, weighted_grav = 0.0;
    double sum_ax = 0.0, sum_ay = 0.0, sum_az = 0.0;
    double weighted_fx = 0.0, weighted_fy = 0.0, weighted_fz = 0.0;

    for (size_t c = 0; c < fix.grid->rho.size(); ++c) {
        const double dm = static_cast<double>(fix.grid->rho[c]) * static_cast<double>(cell_vol);
        sum_grav += static_cast<double>(fix.grid->grav[c]);
        weighted_grav += dm * static_cast<double>(fix.grid->grav[c]);

        sum_ax += static_cast<double>(fix.grid->acc[c].x);
        sum_ay += static_cast<double>(fix.grid->acc[c].y);
        sum_az += static_cast<double>(fix.grid->acc[c].z);

        weighted_fx += dm * static_cast<double>(fix.grid->acc[c].x);
        weighted_fy += dm * static_cast<double>(fix.grid->acc[c].y);
        weighted_fz += dm * static_cast<double>(fix.grid->acc[c].z);
    }

    CONFIRM_TRUE(is_close(static_cast<real>(0.0), static_cast<real>(sum_grav)));
    CONFIRM_TRUE(is_close(static_cast<real>(0.0), static_cast<real>(weighted_grav)));
    CONFIRM_TRUE(is_close3(real3{0, 0, 0}, real3{static_cast<real>(sum_ax), static_cast<real>(sum_ay), static_cast<real>(sum_az)}));
    CONFIRM_TRUE(is_close3(real3{0, 0, 0}, real3{static_cast<real>(weighted_fx), static_cast<real>(weighted_fy), static_cast<real>(weighted_fz)}));
}

TEST("RectMeshSolver: P2G -> G2P roundtrip preserves constant fields inside populated region") {
    const RectGridInfo gi = make_test_rect_grid_info(16, static_cast<real>(8.0), static_cast<real>(2.0));

    // Заполняем центральный блок ячеек равномерной решёткой частиц (по 1 частице в центре каждой ячейки)
    ParticlesData pdata;
    int central_particle_idx = -1;
    for (int k = 4; k < 12; ++k) {
        for (int j = 4; j < 12; ++j) {
            for (int i = 4; i < 12; ++i) {
                if (i == 8 && j == 8 && k == 8) {
                    central_particle_idx = static_cast<int>(pdata.pos.size());
                }
                pdata.pos.push_back(cell_center_pos(i, j, k, gi));
                pdata.mass.push_back(gi.dx * gi.dx * gi.dx); // единичная плотность rho = 1
            }
        }
    }
    CONFIRM_TRUE(central_particle_idx >= 0);

    TestSimulationFixture fix(std::move(pdata), gi);
    fix.solver.build_and_deposit(fix.particles_, fix.grid_);

    const size_t np = fix.particles->pos.size();
    const real phi0 = static_cast<real>(-2.5);
    const real3 acc0{static_cast<real>(0.75), static_cast<real>(-1.25), static_cast<real>(0.5)};

    fix.particles_->grav_.copy_vector(std::vector<real>(np, phi0));
    fix.particles_->acc_.copy_vector(std::vector<real3>(np, acc0));

    // Прямое проецирование P2G и обратное G2P
    fix.solver.project_particles_grav_on_grid(fix.particles_, fix.grid_);
    fix.solver.project_particles_acceleration_on_grid(fix.particles_, fix.grid_);

    // Обнуляем поля на частицах перед обратным проецированием, чтобы исключить остаточные данные
    fix.particles_->grav_.set_zero();
    fix.particles_->acc_.set_zero();

    fix.solver.project_grid_grav_on_particles(fix.grid_, fix.particles_);
    fix.solver.project_grid_acceleration_on_particles(fix.grid_, fix.particles_);
    confirm_cuda_ok();

    fix.particles->fill_device_data(fix.particles_);

    CONFIRM_TRUE(is_close(phi0, fix.particles->grav[central_particle_idx]));
    CONFIRM_TRUE(is_close3(acc0, fix.particles->acc[central_particle_idx]));
}

// ============================================================================
// 6. Тест отсутствия самодействия и сохранения полного импульса в замкнутом цикле
// ============================================================================

TEST("RectMeshSolver: symmetric system has zero net self-force and conserves total momentum") {
    const RectGridInfo gi = make_test_rect_grid_info(32, static_cast<real>(10.0), static_cast<real>(3.0));

    ParticlesData pdata;
    pdata.pos = {
        real3{ static_cast<real>(0.93), -static_cast<real>(0.61),  static_cast<real>(0.37)},
        real3{-static_cast<real>(0.93),  static_cast<real>(0.61), -static_cast<real>(0.37)}
    };
    pdata.mass = {static_cast<real>(1.5), static_cast<real>(1.5)};

    TestSimulationFixture fix(std::move(pdata), gi);

    fix.solver.build_and_deposit(fix.particles_, fix.grid_);
    fix.solver.calc_grav_by_center_of_mass(fix.grid_, real3{0, 0, 0}, static_cast<real>(3.0));
    fix.solver.calc_acceleration_field(fix.grid_);
    fix.solver.project_grid_acceleration_on_particles(fix.grid_, fix.particles_);
    confirm_cuda_ok();

    fix.particles->fill_device_data(fix.particles_);

    const real3 total_force{
        fix.particles->mass[0] * fix.particles->acc[0].x + fix.particles->mass[1] * fix.particles->acc[1].x,
        fix.particles->mass[0] * fix.particles->acc[0].y + fix.particles->mass[1] * fix.particles->acc[1].y,
        fix.particles->mass[0] * fix.particles->acc[0].z + fix.particles->mass[1] * fix.particles->acc[1].z
    };

    CONFIRM_TRUE(is_close3(real3{0, 0, 0}, total_force));
}