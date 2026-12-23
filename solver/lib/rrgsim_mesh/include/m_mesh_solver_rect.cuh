#pragma once
#include <m_common_mesh_solver.cuh>

namespace rrgsim::mesh::rect {
    using rrgsim::common::rect_grid_info_;
    using rrgsim::common::RectGridInfo;

    class RectMeshSolver : public MeshSolver {
    public:
        void project_particles_acceleration_on_grid(
            const sParticlesContext_ particles_,
            sGridContext_ grid_
        ) override;

        void project_particles_grav_on_grid(
            const sParticlesContext_ particles_,
            sGridContext_ grid_
        ) override;

        void calc_acceleration_field(
            const sGridContext_ grid_
        ) override;

        void calc_grav_by_center_of_mass(
            sGridContext_ grid_,
            real3 center_of_mass,
            real total_mass
        ) override;

        void project_grid_acceleration_on_particles(
            sGridContext_ grid_,
            sParticlesContext_ particles_
        ) override;

        void project_grid_grav_on_particles(
            const sGridContext_ grid_,
            sParticlesContext_ particles_
        ) override;

        void calc_volumes(
            RR::CUDA::CuDarray<real>& volumes
        ) override;

        void init_solver(
            const rrgsim::common::GridInfoVariant& gi
        ) override;
    protected:

        void assign_particles_to_cells(
            const rrgsim::common::OverInfo& over,
            const sParticlesData_ particles_,
            sGridContext_ grid_
        ) override;

        void deposit_mass(
            const rrgsim::common::OverInfo& over,
            const sParticlesData_ particles_,
            sGridContext_ grid_
        ) override;

    private:

        const RectGridInfo& grid_info(
            const rrgsim::common::GridInfoVariant& gi
        );

        dim3 blocks3D;
        dim3 threads3D;

    };

    namespace detail {
        using rrgsim::common::detail::ParticleCellInfo;
        using rrgsim::common::detail::CellInfo;

        __global__ void assign_particles_to_cells_rect_(
            const real3* __restrict__ particles_pos,
            ParticleCellInfo* __restrict__ particles_cell_info,
            CellInfo* __restrict__ cellInfo
        );

        /// @brief Вычисляет веса и индексы 8 узлов сетки для CIC-интерполяции в точке pos
        __device__ DataCIC3
        deposit_CIC_rect_(
            const real3& pos
        );

        __global__ void deposit_real_CIC_rect_(
            const real3* __restrict__ particle_pos,
            const real*  __restrict__ particle_real,
            real*        __restrict__ cell_real
        );

        __global__ void deposit_real3_CIC_rect_(
            const real3* __restrict__ particle_pos,
            const real3* __restrict__ particle_real3,
            real3*       __restrict__ cell_real3
        );

        __global__ void project_real_CIC_rect_(
            const real3* __restrict__ particle_pos,
            const real*  __restrict__ cell_real,
            real*        __restrict__ particle_real
        );

        __global__ void project_real3_CIC_rect_(
            const real3* __restrict__ particle_pos,
            const real3* __restrict__ cell_real3,
            real3*       __restrict__ particle_real3
        );

        __global__ void mass_to_density_rect_(
            real* cell_rho
        );

        /// Использует 3D сетку потоков
        __global__ void calc_acceleration_field_(
            real3* __restrict__ cell_acc,
            const real* __restrict__ cell_phi
        );

        /// @brief Ядро для расчета гравитационного потенциала
        /// Использует 3D сетку потоков
        __global__ void calc_grav_by_center_of_mass_(
            real* __restrict__ potential,
            real3 center_of_mass,
            real total_mass
        );

        /// @brief Ядро расчёта объёмов прямоугольной сетки
        /// @note Вызывать на 3D сетке потоков
        __global__ void calc_volumes_(real* volumes);

    } // namespace detail

} // namespace rrgsim::mesh::rect