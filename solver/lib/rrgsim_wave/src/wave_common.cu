#include "wave_common.cuh"
#include "wave_steady_checker.cuh"
#include <spdlog/spdlog.h>
#include <m_mesh_helper.cuh>

#include <m_print.cuh>
#include <io_handler.h>
#include <fmt/format.h>

namespace rrgsim::wave {

static void print_wave_convergence(
    int iter,
    real time,
    rrgsim::wave::SteadyError err
)
{
    io::IOHandler::instance().append_table(
        fmt::format("wave_convergence_{:.10f}", time),
        {
            rrgsim::io::TagValue{
                "iter",
                static_cast<real>(iter)
            },
            rrgsim::io::TagValue{
                "residual",
                err.residual
            },
            rrgsim::io::TagValue{
                "rate",
                err.rate
            }
        },
        "wave_convergence"
    );
}

void WaveSolver::solve_initial(
    rrgsim::common::sGridContext_ grid_
)
{
    auto grid = rrgsim::common::initialize_grid_context(grid_->info);

    this->solve(
        grid_,
        this->params.wave_params.setup_iterations,
        [&grid](rrgsim::common::sGridContext_ grid_) {
            grid->fill_device_data(grid_);
            grid->time = static_cast<real>(grid_->iter);
            rrgsim::mesh::io::print_grav_projection(grid, "grav_grid_setup");
        }
    );
}
void WaveSolver::solve_on_iterations(
    rrgsim::common::sGridContext_ grid_
)
{
    this->solve(grid_, this->params.wave_params.iterations);
}
void WaveSolver::solve(
    rrgsim::common::sGridContext_ grid_,
    int max_iterations,
    std::function<void(rrgsim::common::sGridContext_)> print_iteration
)
{
    spdlog::debug("solve_wave_equation");
    RR::CUDA::CuDeviceSync();

    SteadyStateChecker steady_state_checker{
        params.wave_params.tolerance,
        params.wave_params.steady_hold_steps,
        params
    };

    bool converged = false;
	for (int iter = 0; iter < max_iterations; ++iter) {
        grid_->iter = iter;

        this->step(grid_);

		swap(grid_->grav_prev_, grid_->grav_curr_);
		swap(grid_->grav_curr_, grid_->grav_next_);

        // остановка по критерию установления
        if (iter && iter % params.wave_params.steady_check_step == 0) {
            auto diff = steady_state_checker.measure(
                grid_->residual_,
                grid_->grav_curr_,
                grid_->grav_prev_,
                grid_->rho_
            );
            spdlog::debug("wave iteration step: {} (diff: {}, rate: {})", iter, diff.residual, diff.rate);

            print_wave_convergence(iter, grid_->time, diff);
            if (print_iteration) {
                print_iteration(grid_);
            }

            converged = steady_state_checker.check(diff);
            if (converged) {
                spdlog::debug("WaveSolver::solve: steady_check stopped at {} step", iter);
                break;
            }
        }

	}

    spdlog::debug("WaveSolver::solve finished");
}

void WaveSolver::setup_boundary_params() const {
    using rrgsim::common::bc_params_;
    using rrgsim::common::BoundaryParams;
    using rrgsim::common::BoundaryType;

    auto mesh_helper = rrgsim::mesh::make_mesh_helper(params.grid_info);

    if (auto monopole_boundary = std::get_if<MonopoleBoundaryParams>(&params.boundary_params); monopole_boundary) {
        BoundaryParams p;
        p.type = monopole_boundary->is_radiative
            ? BoundaryType::MonopoleRadiative
            : BoundaryType::MonopoleDirichlet;
        p.mass = monopole_boundary->total_mass;
        p.center_of_mass = monopole_boundary->center_of_mass;
        RR::CUDA::CuCopyToSymbol(p, bc_params_, RR::CUDA::ToDevice);
    }
    else if (auto periodic_boundary = std::get_if<PeriodicBoundaryParams>(&params.boundary_params); periodic_boundary) {
        BoundaryParams p;
        p.type = BoundaryType::Periodic;
        p.mass = periodic_boundary->total_mass;
        p.rho_mean = periodic_boundary->total_mass / mesh_helper->calc_volume();
        p.periodic_keep_layer = static_cast<int>(periodic_boundary->keep_extra_dissipative_layer);
        RR::CUDA::CuCopyToSymbol(p, bc_params_, RR::CUDA::ToDevice);
    }
    else {
        throw std::runtime_error{ "WaveEquationSolver::setup_boundary_params: invalid boundary params variant" };
    }
}

} // namespace rrgsim::wave