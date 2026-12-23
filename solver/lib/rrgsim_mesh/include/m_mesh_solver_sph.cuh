#pragma once
#include <m_common_mesh_solver.cuh>

namespace rrgsim::mesh::sph {
    using rrgsim::common::sph_grid_info_;
    using rrgsim::common::SphGridInfo;

    class SphMeshSolver : public MeshSolver {
    public:

        const SphGridInfo& grid_info(
            const rrgsim::common::GridInfoVariant& gi
        );

        void project_particles_acceleration_on_grid(
            const sParticlesContext_ particles_context_,
            sGridContext_ grid_context_
        ) override;

        void project_particles_grav_on_grid(
            const sParticlesContext_ particles_context_,
            sGridContext_ grid_context_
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
            sGridContext_ grid_context_,
            sParticlesContext_ particles_context_
        ) override;

        void project_grid_grav_on_particles(
            const sGridContext_ grid_context_,
            sParticlesContext_ particles_context_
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
            sGridContext_ grid_context_
        ) override;

        void deposit_mass(
            const rrgsim::common::OverInfo& over,
            const sParticlesData_ particles_,
            sGridContext_ grid_
        ) override;

    private:
        dim3 blocks3D;
        dim3 threads3D;
    };

    namespace detail {
        using rrgsim::common::detail::ParticleCellInfo;
        using rrgsim::common::detail::CellInfo;

        struct SphAccelerationData {
            real a_r;
            real a_theta;
            real a_phi;
            real sin_theta, cos_theta;
            real sin_phi, cos_phi;
        };

        __global__ void assign_particles_to_cells_spherical_(
            const real3* __restrict__ particles_pos,
            ParticleCellInfo* __restrict__ particles_cell_info,
            CellInfo* __restrict__ cellInfo
        );

        __device__ DataCIC3
        deposit_CIC_spherical_(
            const real3& pos
        );

        __global__ void deposit_real_CIC_spherical_(
            const real3* __restrict__ particle_pos,
            const real*  __restrict__ particle_real,
            real*        __restrict__ cell_real
        );

        __global__ void deposit_real3_CIC_spherical_(
            const real3* __restrict__ particle_pos,
            const real3* __restrict__ particle_real3,
            real3*       __restrict__ cell_real3
        );

        __global__ void project_real_CIC_spherical_(
            const real3* __restrict__ particle_pos,
            const real*  __restrict__ cell_real,
            real*        __restrict__ particle_real
        );

        __global__ void project_real3_CIC_spherical_(
            const real3* __restrict__ particle_pos,
            const real3* __restrict__ cell_real3,
            real3*       __restrict__ particle_real3
        );

        __global__ void mass_to_density_spherical_(
            real* cell_rho
        );

        /// @param center_of_mass Координата центра масс в декартовых осях
        __global__ void calc_grav_by_center_of_mass_spherical_(
            real* __restrict__ potential,
            real3 center_of_mass,
            real total_mass
        );

        __device__ SphAccelerationData calc_acceleration_field(
            int3 ijk,
            const real* cell_phi
        );

        /// @brief Поле ускорения в прямоугольной системе координат
        /// @param[out] cell_acc Поле ускорения
        /// @param cell_phi Поле потенциала
        __global__ void calc_acceleration_field_rect_(
            real3* __restrict__ cell_acc,
            const real* __restrict__ cell_phi
        );

        /// @brief Поле ускорения в сферической системе координат
        /// @param[out] cell_acc Поле ускорения
        /// @param cell_phi Поле потенциала
        __global__ void calc_acceleration_field_spherical_(
            real3* __restrict__ cell_acc,
            const real* __restrict__ cell_phi
        );

        /// @brief Ядро расчёта объёмов сферической сетки
        /// @note Вызывать на 3D сетке потоков
        __global__ void calc_volumes_(real* volumes);

    } // namespace detail

} // namespace rrgsim::mesh::sph