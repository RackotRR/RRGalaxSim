#pragma once
#include "rrgsim_integration.cuh"
#include <m_mesh_solver.cuh>
#include <nbody.cuh>
#include <wave.cuh>
#include <co_sim_params.h>
#include <co_info_structs.h>
#include <spdlog/spdlog.h>

namespace rrgsim::integration {


class WaveIntegrationSolver : public IntegrationSolver {
    void init(
        const IntegrationParams& params,
        rrgsim::common::sParticlesContext_ particles_context_,
        rrgsim::common::sGridContext_ grid_context_
    ) override {
        this->sim_params = params.sim_params;

        std::string for_error =  "for wave integration solver";

        if (false == params.mb_grid_info.has_value()) {
            throw std::runtime_error{ "No grid info " + for_error };
        }

        if (false == params.mb_wave_params.has_value()) {
            throw std::runtime_error{ "No wave params " + for_error };
        }
        this->wave_params = params.mb_wave_params.value();

        if (nullptr == particles_context_) {
            throw std::runtime_error{ "No particles context " + for_error };
        }
        this->particles_context_ = particles_context_;

        if (nullptr == grid_context_) {
            throw std::runtime_error{ "No grid context " + for_error };
        }
        this->grid_context_ = grid_context_;
        this->mesh_solver = rrgsim::mesh::make_mesh_solver(grid_context_->info);
    }

    void precalc() override {
        real3 center_of_mass = rrgsim::nbody::calc_mass_center(particles_context_);
        this->total_shift_by_center_of_mass = center_of_mass;
        rrgsim::nbody::shift_by_mass_center(
            particles_context_,
            center_of_mass
        );

        const real3 mass_center = make_real3(0, 0, 0);
        const real total_mass = 1.; // TODO: считать

        // масса
        mesh_solver->convert_particles_to_grid(particles_context_, grid_context_);
        // гравитационный потенциал в начале
        mesh_solver->calc_grav_by_center_of_mass(grid_context_, mass_center, total_mass);
        RR::CUDA::CuCopyFromTo(
            grid_context_->grav_curr_,
            grid_context_->grav_prev_,
            RR::CUDA::DeviceToDevice
        );

        wave::MonopoleBoundaryParams monopole_boundary;
        monopole_boundary.center_of_mass = mass_center;
        monopole_boundary.total_mass = total_mass;
        monopole_boundary.is_radiative = false;

        wave::Params params;
        params.boundary_params = monopole_boundary;
        params.grid_info = grid_context_->info;
        params.wave_params = wave_params;

        wave_solver = wave::make_wave_solver(params);
        wave_solver->setup(grid_context_);

        wave_solver->solve(grid_context_, wave_params.setup_iterations);
        mesh_solver->calc_acceleration_field(grid_context_);

        // всё нужно синхронизировать
        particles_grav_is_actual = false;
        particles_acc_is_actual = false;
    }

    void sync_particles_and_grid() override {
        if (false == particles_grav_is_actual) {
            mesh_solver->project_grid_grav_on_particles(grid_context_, particles_context_);
        }

        if (false == particles_acc_is_actual) {
            mesh_solver->project_grid_acceleration_on_particles(grid_context_, particles_context_);
        }

        // всё здесь синхронизировалось
        particles_grav_is_actual = true;
        particles_acc_is_actual = true;
    }

    void calc_step() override {
        rrgsim::nbody::predict_step(particles_context_, sim_params);
        real3 center_of_mass = rrgsim::nbody::calc_mass_center(particles_context_);
        // сохраняем общее смещение сетки для восстановления позиций частиц в исходной системе координат
        this->total_shift_by_center_of_mass.x += center_of_mass.x;
        this->total_shift_by_center_of_mass.y += center_of_mass.y;
        this->total_shift_by_center_of_mass.z += center_of_mass.z;
        rrgsim::nbody::shift_by_mass_center(
            particles_context_,
            center_of_mass
        );
        spdlog::info(
            "total shift by center of mass: ({:.10f}, {:.10f}, {:.10f})",
            this->total_shift_by_center_of_mass.x,
            this->total_shift_by_center_of_mass.y,
            this->total_shift_by_center_of_mass.z
        );

        mesh_solver->convert_particles_to_grid(particles_context_, grid_context_);

        wave_solver->solve(grid_context_, wave_params.iterations);
        mesh_solver->calc_acceleration_field(grid_context_);

        mesh_solver->project_grid_acceleration_on_particles(grid_context_, particles_context_);
        particles_acc_is_actual = true; // ускорение на частицах актуально
        particles_grav_is_actual = false; // частицы сдвинулись, нужно пересчитать

        // тут уточняется скорость, координаты не меняются
        rrgsim::nbody::correct_step(particles_context_, sim_params);
    }

private:
    rrgsim::common::WaveParams wave_params;
    rrgsim::common::SimParams sim_params;

    bool particles_acc_is_actual = false;
    bool particles_grav_is_actual = false;

    rrgsim::common::sGridContext_ grid_context_;
    rrgsim::common::sParticlesContext_ particles_context_;

    rrgsim::mesh::sMeshSolver mesh_solver;
    rrgsim::wave::sWaveSolver wave_solver;

    real3 total_shift_by_center_of_mass;
};

} // namespace rrgsim::integration