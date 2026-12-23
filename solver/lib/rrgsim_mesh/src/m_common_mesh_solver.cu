#include "m_common_mesh_solver.cuh"
#include <co_info_structs.h>
#include <spdlog/spdlog.h>

namespace rrgsim::mesh {

    using rrgsim::common::BLOCK_SIZE;
    using rrgsim::common::OverInfo;
    using RR::CUDA::CuDarray;
    using rrgsim::common::detail::CellInfo;
    using rrgsim::common::detail::ParticleCellInfo;

    namespace detail {

        __global__ void compute_prefix_sums_(
            CellInfo* __restrict__ cellInfo,
            int* __restrict__ maxPBC,
            const int numCells
        )
        {
            __shared__ int shared[BLOCK_SIZE];
            __shared__ int sharedPrev[BLOCK_SIZE];

            int i_cell = threadIdx.x + blockIdx.x * blockDim.x;
            int i_local = threadIdx.x;
            int i_block = blockIdx.x;

            // Загружаем количество частиц в ячейке
            if (i_cell >= numCells) {
                shared[i_local] = 0;
                sharedPrev[i_local] = 0;
            }
            else {
                int count = cellInfo[i_cell].count;
                shared[i_local]     = count;
                sharedPrev[i_local] = count;
            }

            __syncthreads();
            // Каскадное суммирование (параллельное сканирование)
            for (int stride = 1; stride < BLOCK_SIZE; stride <<= 1) {
                if (i_local + stride < BLOCK_SIZE) {
                    shared[i_local + stride] += sharedPrev[i_local];
                }
                __syncthreads();

                // Обновляем предыдущие значения
                sharedPrev[i_local] = shared[i_local];
                __syncthreads();
            }

            // записываем локальную эксклюзивную префиксную сумму
            if (i_cell < numCells) {
                cellInfo[i_cell].start_id = (i_local == 0)
                    ? 0
                    : shared[i_local - 1];
            }

            // Первый поток в блоке сохраняет общую сумму блока
            if (i_local == 0) {
                int particles_in_block = shared[BLOCK_SIZE - 1];
                for (int i = i_block; i < gridDim.x; ++i) {
                    atomicAdd(&(maxPBC[i]), particles_in_block);
                }
            }
        }

        __global__ void adjust_global_prefix_sums_(
            CellInfo* __restrict__ cellInfo,
            const int* __restrict__ maxPBC,
            const int numCells
        )
        {
            int i_cell = threadIdx.x + blockIdx.x * blockDim.x;
            int i_block = blockIdx.x;
            if (i_cell >= numCells) return;

            // Добавляем сумму всех предыдущих блоков
            if (i_block > 0) {
                cellInfo[i_cell].start_id += maxPBC[i_block - 1];
            }
        }

    } // detail

void MeshProjectionSolver::init_context(
    sGridContext_ grid_,
    const rrgsim::common::ParticlesInfo& particles_info
)
{
    tl::optional<OverInfo> mb_over;
    auto over = [&mb_over, &grid_, &particles_info, this](void) -> const OverInfo& {
        if (false == mb_over.has_value()) {
            mb_over = OverInfo::calc(
                rrgsim::common::get_grid_size(grid_->info),
                particles_info.ntotal
            );
        }
        return mb_over.value();
    };

    if (false == mb_over.has_value()) {
        this->init_solver(grid_->info);
    }

    if (nullptr == grid_->particles_cell_info_) {
        spdlog::trace("init particles_cell_info_[{}]", over().num_particles);
        grid_->particles_cell_info_ = CuDarray<ParticleCellInfo>(over().num_particles);
        spdlog::trace("allocated: {}", CuDarray<real>::get_total_allocated_mb());
    }
    if (nullptr == grid_->cell_info_) {
        spdlog::trace("init cell_info_[{}]", over().num_cells);
        grid_->cell_info_ = CuDarray<CellInfo>(over().num_cells);
        spdlog::trace("allocated: {}", CuDarray<real>::get_total_allocated_mb());
    }
    if (nullptr == grid_->particles_in_block_) {
        spdlog::trace("init particles_in_block_[{}]", over().num_cell_blocks);
        grid_->particles_in_block_ = CuDarray<int>(over().num_cell_blocks);
        spdlog::trace("allocated: {}", CuDarray<real>::get_total_allocated_mb());
    }
    if (nullptr == grid_->residual_) {
        spdlog::trace("init residual_[{}]", over().num_cells);
        grid_->residual_ = CuDarray<real>(over().num_cells);
        spdlog::trace("allocated: {}", CuDarray<real>::get_total_allocated_mb());
    }

    if (mb_over) {
        spdlog::info(
            "init_p2mesh_context: GPU memory occupied now - {} MB",
            CuDarray<real>::get_total_allocated_mb()
        );
    }
}


void MeshProjectionSolver::convert_particles_to_grid(
    const sParticlesData_ particles_,
    sGridContext_ grid_
)
{
    spdlog::debug("convert_particles_to_grid");
	RR::CUDA::CuDeviceSync();

    auto over = OverInfo::calc(
        rrgsim::common::get_grid_size(grid_->info),
        particles_->info.ntotal
    );

    init_context(grid_, particles_->info);

	grid_->particles_cell_info_.set_zero();
	grid_->cell_info_.set_zero();
	grid_->particles_in_block_.set_zero();
	grid_->rho_.set_zero();

    assign_particles_to_cells(over, particles_, grid_);

    spdlog::trace("compute_prefix_sums_({}, {})", over.cells, over.blocks);
    RR::CUDA::CuCall(detail::compute_prefix_sums_, over.cells, over.blocks) (
        grid_->cell_info_,
        grid_->particles_in_block_,
        over.num_cells
    );

    spdlog::trace("adjust_global_prefix_sums_({}, {})", over.cells, over.blocks);
    RR::CUDA::CuCall(detail::adjust_global_prefix_sums_, over.cells, over.blocks) (
        grid_->cell_info_,
        grid_->particles_in_block_,
        over.num_cells
    );

    deposit_mass(over, particles_, grid_);

}

} // namespace rrgsim::mesh