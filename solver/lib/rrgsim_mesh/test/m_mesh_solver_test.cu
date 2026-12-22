#include "m_mesh_solver_test.cuh"


namespace rrgsim::mesh::test {

rrgsim::common::ParticlesData
make_cloud_particles(
    int count_per_axis,
    real half_extent
) {
    rrgsim::common::ParticlesData pdata;
    int idx = 0;
    for (int ix = 0; ix < count_per_axis; ++ix) {
        for (int iy = 0; iy < count_per_axis; ++iy) {
            for (int iz = 0; iz < count_per_axis; ++iz) {
                const real tx = (count_per_axis > 1)
                    ? static_cast<real>(ix) / static_cast<real>(count_per_axis - 1)
                    : static_cast<real>(0.5);
                const real ty = (count_per_axis > 1)
                    ? static_cast<real>(iy) / static_cast<real>(count_per_axis - 1)
                    : static_cast<real>(0.5);
                const real tz = (count_per_axis > 1)
                    ? static_cast<real>(iz) / static_cast<real>(count_per_axis - 1)
                    : static_cast<real>(0.5);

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

void check_particle_assignment(const GridInfoVariant& grid_info) {
    auto pdata = make_cloud_particles(4, static_cast<real>(3.0));
    auto mesh_helper = rrgsim::mesh::make_mesh_helper(grid_info);

    // Добавим несколько частиц в одну и ту же ячейку для проверки атомарных инкрементов
    const real3 shared_cell_pos = mesh_helper->pos_to_rect(
        mesh_helper->cell_center(7, 8, 9)
    );
    for (int k = 0; k < 10; ++k) {
        const real offset = static_cast<real>(0.01 * k) * mesh_helper->characteristic_cell_size();
        pdata.pos.push_back(real3{
            shared_cell_pos.x + offset, // x или r
            shared_cell_pos.y, // или theta
            shared_cell_pos.z  // или phi
        });
        pdata.mass.push_back(static_cast<real>(1.0));
        ++pdata.info.ntotal;
    }

    const int expected_ntotal = static_cast<int>(pdata.pos.size());
    TestSimulationFixture fix(std::move(pdata), grid_info);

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
        const int cell_id = p_cell_info[p].cell_id;
        const int local_id = p_cell_info[p].id_in_cell;
        CONFIRM_TRUE(cell_id >= 0 && static_cast<size_t>(cell_id) < ncells);
        CONFIRM_TRUE(local_id >= 0 && local_id < cell_info[cell_id].count);
        seen_in_cell[cell_id] += 1;
    }

    for (size_t c = 0; c < ncells; ++c) {
        CONFIRM(cell_info[c].count, seen_in_cell[c]);
    }
}

void check_single_particle_mass_conservation(
    const std::vector<real3> test_positions,
    const GridInfoVariant& grid_info
) {
    const real particle_mass = static_cast<real>(3.75);

    for (const auto& pos : test_positions) {
        ParticlesData pdata;
        pdata.pos = { pos };
        pdata.mass = { particle_mass };

        TestSimulationFixture fix(std::move(pdata), grid_info);
        confirm_cuda_ok();

        fix.grid->fill_device_data(fix.grid_);

        real grid_mass = 0;
        for (size_t index = 0; index < fix.total_cells(); ++index) {
            real rho = fix.grid->rho[index];
            real volume = fix.mesh_helper->calc_cell_volume(index);
            CONFIRM_TRUE(rho >= 0); // положительность плотности
            grid_mass += rho * volume;
        }

        CONFIRM_TRUE(is_close(particle_mass, static_cast<real>(grid_mass)));
    }
}

void check_volume_conservation(
    const GridInfoVariant& grid_info
)
{
    ParticlesData pdata = make_cloud_particles(5, static_cast<real>(3.0));
    TestSimulationFixture fix(std::move(pdata), grid_info);

    real volume = 0;
    for (size_t index = 0; index < fix.total_cells(); ++index) {
        volume += fix.mesh_helper->calc_cell_volume(index);
    }

    real target_volume = fix.mesh_helper->calc_volume();
    CONFIRM_TRUE(is_close(volume, target_volume));
}

void check_cloud_mass_and_center_of_mass_conservation(
    const GridInfoVariant& grid_info
)
{
    ParticlesData pdata = make_cloud_particles(5, static_cast<real>(3.0));

    real expected_mass = 0;
    real3 expected_m = make_real3(0, 0, 0); // в прямоугольной системе координат
    for (size_t p = 0; p < pdata.pos.size(); ++p) {
        const real m = pdata.mass[p];
        expected_mass += m;
        expected_m.x += m * pdata.pos[p].x;
        expected_m.y += m * pdata.pos[p].y;
        expected_m.z += m * pdata.pos[p].z;
    }

    TestSimulationFixture fix(std::move(pdata), grid_info);
    confirm_cuda_ok();

    fix.grid->fill_device_data(fix.grid_);

    real grid_mass = 0;
    real3 grid_m = make_real3(0, 0, 0);

    for (size_t index = 0; index < fix.total_cells(); ++index) {
        const real rho_c = fix.grid->rho[index];
        CONFIRM_TRUE(rho_c >= 0);

        const real dm = rho_c * fix.mesh_helper->calc_cell_volume(index);

        // переводим координату в прямоугольную систему
        const real3 rc = fix.mesh_helper->pos_to_rect(
            fix.mesh_helper->cell_center(index)
        );

        grid_mass += dm;
        grid_m.x += dm * rc.x;
        grid_m.y += dm * rc.y;
        grid_m.z += dm * rc.z;
    }

    // Сохранение полной массы (0-й момент)
    CONFIRM_TRUE(is_close(expected_mass, grid_mass));

    // Сохранение центра масс (1-й момент)
    const real3 expected_com{
        expected_m.x / expected_mass,
        expected_m.y / expected_mass,
        expected_m.z / expected_mass
    };
    const real3 grid_com{
        grid_m.x / grid_mass,
        grid_m.y / grid_mass,
        grid_m.z / grid_mass
    };

    if (std::holds_alternative<RectGridInfo>(grid_info)) {
        CONFIRM_TRUE(is_close3(expected_com, grid_com));
    }
    else if (std::holds_alternative<SphGridInfo>(grid_info)) {
        // в сферической модели CIC в вычислительных координатах даёт систематический сдвиг массы наружу
        CONFIRM_TRUE(is_close3(expected_com, grid_com, 0.2, 0.001));
    }
    else {
        throw "Unknown grid info";
    }
}

void check_mesh_to_particles_constant_fields(
    const GridInfoVariant& grid_info
) {
    ParticlesData pdata = make_cloud_particles(5, static_cast<real>(3.0));

    TestSimulationFixture fix(pdata, grid_info);
    const size_t n_cells = fix.total_cells();

    // 1. Задаём постоянный гравитационный потенциал во всех узлах сетки
    const real const_phi_val = static_cast<real>(-12.345);
    std::vector<real> host_grav(n_cells, const_phi_val);
    fix.grid_->grav_curr_.copy_vector(host_grav);

    fix.mesh_solver->project_grid_grav_on_particles(fix.grid_, fix.particles_);
    confirm_cuda_ok();

    const std::vector<real> p_grav = fix.particles_->grav_.to_vector();
    CONFIRM(pdata.pos.size(), p_grav.size());
    for (real val : p_grav) {
        CONFIRM_TRUE(is_close(val, const_phi_val));
    }

    // 2. Задаём однородное векторное поле ускорений на сетке (декартовы координаты)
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

    fix.mesh_solver->project_grid_acceleration_on_particles(fix.grid_, fix.particles_);
    confirm_cuda_ok();

    const std::vector<real3> p_acc = fix.particles_->acc_.to_vector();
    for (const auto& a : p_acc) {
        CONFIRM_TRUE(is_close3(a, const_acc));
    }
}

void check_potential_energy_conservation(
    const GridInfoVariant& gi
)
{
    ParticlesData pdata = make_cloud_particles(5, static_cast<real>(3.0));

    TestSimulationFixture fix(pdata, gi);

    // Задаём гладкое неоднородное скалярное поле потенциала на сетке
    std::vector<real> host_grav(fix.total_cells());
    for (size_t index = 0; index < fix.total_cells(); ++index) {
        const real3 c = fix.mesh_helper->pos_to_rect(
            fix.mesh_helper->cell_center(index)
        );

        // Гладкая квадратично-линейная функция координат
        host_grav[index] = static_cast<real>(0.1) * rrgsim::common::dot(c, c)
                        + static_cast<real>(0.5) * c.z
                        - static_cast<real>(3.0);
    }

    fix.grid_->grav_curr_.copy_vector(host_grav);
    fix.mesh_solver->project_grid_grav_on_particles(fix.grid_, fix.particles_);
    confirm_cuda_ok();

    // Вычисляем потенциальную энергию на сетке: E_grid = sum_{i,j,k} rho_{ijk} * V_{ijk} * Phi_{ijk}
    const std::vector<real> host_rho = fix.grid_->rho_.to_vector();
    real energy_grid = 0.0;
    for (size_t index = 0; index < fix.total_cells(); ++index) {
        const real vol = fix.mesh_helper->calc_cell_volume(index);
        const real m = host_rho[index] * vol;
        energy_grid += m * host_grav[index];
    }

    // Вычисляем потенциальную энергию на частицах: E_part = sum_p m_p * Phi_p
    const std::vector<real> p_grav = fix.particles_->grav_.to_vector();
    double energy_particles = 0.0;
    for (size_t p = 0; p < pdata.info.ntotal; ++p) {
        energy_particles += pdata.mass[p] * p_grav[p];
    }

    // Если P2G и G2P используют идентичные веса W_{pc}, скалярное произведение совпадает до машинной точности!
    CONFIRM_TRUE(is_close(energy_grid, energy_particles));
}

void check_grav_by_center_of_mass(
    const GridInfoVariant& gi
)
{
    ParticlesData pdata = make_cloud_particles(5, static_cast<real>(3.0));
    real total_mass = 0;
    real3 center_of_mass = make_real3(0, 0, 0);
    for (size_t i = 0; i < pdata.info.ntotal; ++i) {
        real m = pdata.mass[i];
        const real3& p = pdata.pos[i];
        center_of_mass.x += m * p.x;
        center_of_mass.y += m * p.y;
        center_of_mass.z += m * p.z;
        total_mass += m;
    }

    TestSimulationFixture fix(pdata, gi);
    fix.mesh_solver->calc_grav_by_center_of_mass(fix.grid_, center_of_mass, total_mass);
    fix.grid->fill_device_data(fix.grid_);

    for (size_t index = 0; index < fix.total_cells(); ++index) {
        auto cell_center = fix.mesh_helper->pos_to_rect(
            fix.mesh_helper->cell_center(index)
        );

        real r = rrgsim::common::distance(cell_center, center_of_mass);
        real grav = -total_mass / std::max(std::abs(r), fix.mesh_helper->calc_min_r());
        real grid_grav = fix.grid->grav[index];
        bool close = is_close(grav, grid_grav);
        CONFIRM_TRUE(close);
    }
}

void check_momentum_conservation_for_symmetric_particles(
    const GridInfoVariant& gi
)
{
    // Создаём центрально-симметричные пары частиц (+r и -r с одинаковой массой)
    ParticlesData base = make_cloud_particles(100, static_cast<real>(3.0));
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

    TestSimulationFixture fix(sym_pdata, gi);

    // Задаём граничные условия по центру масс (0,0,0) и решаем поле ускорений
    real total_mass = 0;
    for (real m : sym_pdata.mass) total_mass += m;

    fix.mesh_solver->calc_grav_by_center_of_mass(fix.grid_, make_real3(0, 0, 0), total_mass);
    fix.mesh_solver->calc_acceleration_field(fix.grid_);
    fix.mesh_solver->project_grid_acceleration_on_particles(fix.grid_, fix.particles_);
    confirm_cuda_ok();

    auto check_acc = [](
        const std::vector<real3>& acc,
        const std::vector<real>& mass
    ) {
        assert(acc.size() == mass.size());

        real3 f = make_real3(0, 0, 0);
        real force_norm = 0.0;

        for (size_t p = 0; p < mass.size(); ++p) {
            const real m  = mass[p];
            const real3 a = acc[p];

            f.x += m * a.x;
            f.y += m * a.y;
            f.z += m * a.z;
            force_norm += m * rrgsim::common::norm(a);
        }

        // Проверяем, что поле нетривиально (силы реально посчитаны), а сумма сил равна нулю
        CONFIRM_TRUE(force_norm > 0.0);
        CONFIRM_TRUE(std::abs(f.x) <= default_atol() * force_norm);
        CONFIRM_TRUE(std::abs(f.y) <= default_atol() * force_norm);
        CONFIRM_TRUE(std::abs(f.z) <= default_atol() * force_norm);
    };

    std::vector<real> grid_mass = fix.grid_->rho_.to_vector();
    for (size_t index = 0; index < fix.total_cells(); ++index) {
        grid_mass[index] *= fix.mesh_helper->calc_cell_volume(index);
    }
    // проверяем импульс на сетке
    check_acc(
        fix.grid_->acc_.to_vector(),
        grid_mass
    );

    // проверяем импульс на частицах
    check_acc(
        fix.particles_->acc_.to_vector(),
        sym_pdata.mass
    );
}

} // namespace rrgsim::mesh::test