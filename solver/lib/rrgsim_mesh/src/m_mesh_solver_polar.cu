#include "m_mesh_solver_polar.cuh"
#include "m_mesh_utils_polar.cuh"
#include <co_device_utils.cuh>
#include <spdlog/spdlog.h>

namespace rrgsim::mesh::polar {

    namespace detail {

        using rrgsim::common::particles_info_;
        using rrgsim::common::polar_grid_info_;

        __device__ real polar_cell_area(int ri) {
            using rrgsim::common::sqr;

            const real x_in  = (real)ri       / (real)polar_grid_info_.nr;
            const real x_out = (real)(ri + 1) / (real)polar_grid_info_.nr;

            const real R = polar_grid_info_.radius_max;
            const real p = polar_grid_info_.proj_r_degree;

            const real dphi = TWO_PI / (real)polar_grid_info_.np;

            // площадь сегмента кольца с углом dphi
            const real S = 0.5 * dphi * sqr(R) * (pow(x_out, 2 * p) - pow(x_in, 2 * p));

            return S;
        }

        __global__ void assign_particles_to_cells_polar_(
            const real3* __restrict__ pos_,
            CellInfo* __restrict__ cell_info_
        )
        {
            const int i_part = threadIdx.x + blockIdx.x * blockDim.x;
            if (i_part >= particles_info_.ntotal) return;

            const real3 p = pos_[i_part];

            using rrgsim::common::sqr;
            using rrgsim::common::clamp;

            // ----- Декартовы -> Полярные -----
            auto [r, phi] = rrgsim::mesh::polar::coord_rect_to_polar(p);

            int i = clamp(
                (int)(r),
                0,
                polar_grid_info_.nr - 1
            );

            int j = (int)(phi);
            if (j >= polar_grid_info_.np) {
                j -= polar_grid_info_.np;
            }
            else if (j < 0) {
                j += polar_grid_info_.np;
            }

            const size_t i_cell = rrgsim::mesh::polar::polar_index_(i, j);

            // Атомарно увеличиваем счётчик частиц в ячейке
            atomicAdd(&cell_info_[i_cell].count, 1);
        }

        __device__ rrgsim::mesh::DataCIC2
        deposit_CIC_polar_(
            const real3& pos
        ) {
            using rrgsim::common::clamp;
            using rrgsim::mesh::polar::coord_polar_to_uniform;
            using rrgsim::mesh::polar::coord_rect_to_polar;
            using rrgsim::mesh::polar::polar_index_;

            // ----- Декартовы -> Цилиндрические/полярные -----
            real2 pol = coord_rect_to_polar(pos);   // {r, phi}

            // ----- Полярные -> Вычислительные [0..1] -----
            auto [xr, xp] = coord_polar_to_uniform(pol, polar_grid_info_);

            // ----- Индексы центров ячеек -----
            //   r, φ — со сдвигом -0.5    (центры в (i+1/2)/N)
            const real eps = 1e-6;

            real u = xr * (real)polar_grid_info_.nr - 0.5;
            real w = xp * (real)polar_grid_info_.np - 0.5;

            u = clamp(u, 0., (real)(polar_grid_info_.nr - 1) - eps);
            // φ периодична — clamp не нужен, замотка делается через модуль ниже

            rrgsim::mesh::DataCIC2 data;

            const int i0 = (int)floor(u);
            const int k0 = ((int)floor(w) % polar_grid_info_.np + polar_grid_info_.np) % polar_grid_info_.np;
            const int i1 = i0 + 1;
            const int k1 = (k0 + 1) % polar_grid_info_.np; // периодическая замотка

            const real fx = u - (real)i0;
            const real fz = w - floor(w); // ∈ [0,1)

            // Веса CIC (2D)
            const real wx0 = 1 - fx, wx1 = fx;
            const real wz0 = 1 - fz, wz1 = fz;

            data.weights[0b00] = wx0 * wz0;
            data.weights[0b10] = wx1 * wz0;
            data.weights[0b01] = wx0 * wz1;
            data.weights[0b11] = wx1 * wz1;

            data.indices[0b00] = polar_index_(i0, k0);
            data.indices[0b10] = polar_index_(i1, k0);
            data.indices[0b01] = polar_index_(i0, k1);
            data.indices[0b11] = polar_index_(i1, k1);

            return data;
        }

        __global__ void deposit_real_CIC_polar_(
            const real3* __restrict__ particle_pos,
            const real*  __restrict__ particle_real,
            real*        __restrict__ cell_real
        )
        {
            const int p = blockIdx.x * blockDim.x + threadIdx.x;
            if (p >= particles_info_.ntotal) return;

            const real3 pos = particle_pos[p];
            const real  v   = particle_real[p];

            auto data_CIC = deposit_CIC_polar_(pos);

            #pragma unroll
            for (int i = 0; i < N_CIC2; ++i) {
                size_t index = data_CIC.indices[i];
                real weight = data_CIC.weights[i];
                atomicAdd(&cell_real[index], v * weight);
            }
        }


        __global__ void mass_to_density_polar_(
            real* cell_rho
        ) {
            const size_t n = (size_t)polar_grid_info_.nr * polar_grid_info_.np;
            for (size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
                c < n;
                c += (size_t)gridDim.x * blockDim.x
            )
            {
                const int ri = (int)(c % (size_t)polar_grid_info_.nr);
                cell_rho[c] /= polar_cell_area(ri);
            }
        }

    } // namespace detail


const PolarGridInfo& PolarMeshSolver::grid_info(
    const rrgsim::common::GridInfoVariant& gi
)
{
    if (auto polar_grid_info = std::get_if<rrgsim::common::PolarGridInfo>(&gi); polar_grid_info) {
        return *polar_grid_info;
    }
    else {
        throw std::runtime_error{ "PolarMeshSolver::grid_info met unexpected grid info variant" };
    }
}

void PolarMeshSolver::init_solver(
    const rrgsim::common::GridInfoVariant& gi
)
{
    RR::CUDA::CuCopyToSymbol(
        grid_info(gi),
        rrgsim::common::polar_grid_info_,
        RR::CUDA::ToDevice
    );
}

void PolarMeshSolver::assign_particles_to_cells(
    const rrgsim::common::OverInfo& over,
    const sParticlesData_ particles_,
    sGridContext_ grid_
)
{
    spdlog::trace("assign_particles_to_cells_polar_({}, {})", over.particles, over.blocks);
    RR::CUDA::CuCall(detail::assign_particles_to_cells_polar_, over.particles, over.blocks) (
        particles_->pos_,
        grid_->cell_info_
    );
}

void PolarMeshSolver::deposit_mass(
    const rrgsim::common::OverInfo& over,
    const sParticlesData_ particles_,
    sGridContext_ grid_
)
{
    spdlog::trace("deposit_mass({}, {})", over.particles, over.blocks);
	RR::CUDA::CuCall(detail::deposit_real_CIC_polar_, over.particles, over.blocks) (
		particles_->pos_,
		particles_->mass_,
		grid_->rho_
	);

    spdlog::trace("mass_to_density({}, {})", over.blocks, over.blocks);
    RR::CUDA::CuCall(detail::mass_to_density_polar_, over.blocks, over.blocks) (
        grid_->rho_
    );
}


} // namespace rrgsim::mesh::polar
