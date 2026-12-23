#pragma once
#include <co_particles_context.cuh>
#include <co_grid_context.cuh>
#include <co_device_utils.cuh>

namespace rrgsim::mesh {
    using common::sGridContext_;
    using common::sParticlesContext_;
    using rrgsim::common::sParticlesData_;

#define N_CIC3 8
#define N_CIC2 4

    // веса и индексы проекций для трёх измерений
    struct DataCIC3 {
        real weights[N_CIC3];
        size_t indices[N_CIC3];
    };

    // веса и индексы проекций для двух измерений
    struct DataCIC2 {
        real weights[N_CIC2];
        size_t indices[N_CIC2];
    };

    // Солвер для проекции на сетку
    class MeshProjectionSolver {
    public:
        // Инициализация контекста сетки
        void init_context(
            sGridContext_ grid_,
            const rrgsim::common::ParticlesInfo& particles_info
        );

        // Инициализация полей солвера
        virtual void init_solver(
            const rrgsim::common::GridInfoVariant& gi
        ) = 0;

        void convert_particles_to_grid(
            const sParticlesData_ particles_,
            sGridContext_ grid_
        );

    protected:
        virtual void assign_particles_to_cells(
            const rrgsim::common::OverInfo& over,
            const sParticlesData_ particles_,
            sGridContext_ grid_
        ) = 0;

        virtual void deposit_mass(
            const rrgsim::common::OverInfo& over,
            const sParticlesData_ particles_,
            sGridContext_ grid_
        ) = 0;
    };

    // Солвер для интегрирования на сетке
    class MeshSolver : public MeshProjectionSolver {
    public:
        virtual void project_particles_acceleration_on_grid(
            const sParticlesContext_ particles_context_,
            sGridContext_ grid_context_
        ) = 0;

        virtual void project_particles_grav_on_grid(
            const sParticlesContext_ particles_context_,
            sGridContext_ grid_context_
        ) = 0;

        virtual void calc_acceleration_field(
            const sGridContext_ grid_
        ) = 0;

        virtual void calc_grav_by_center_of_mass(
            sGridContext_ grid_,
            real3 center_of_mass,
            real total_mass
        ) = 0;

        virtual void project_grid_acceleration_on_particles(
            const sGridContext_ grid_context_,
            sParticlesContext_ particles_context_
        ) = 0;

        virtual void project_grid_grav_on_particles(
            const sGridContext_ grid_context_,
            sParticlesContext_ particles_context_
        ) = 0;

        virtual void calc_volumes(
            RR::CUDA::CuDarray<real>& volumes
        ) = 0;
    };

    namespace detail {

        __global__ void compute_prefix_sums_(
            rrgsim::common::detail::CellInfo* __restrict__ cellInfo,
            int* __restrict__ maxPBC,
            const int numCells
        );


        __global__ void adjust_global_prefix_sums_(
            rrgsim::common::detail::CellInfo* __restrict__ cellInfo,
            const int* __restrict__ maxPBC,
            const int numCells
        );

        /// @param r_min Обрезка сингулярности -GM/max(r, r_min)
        inline __host__ __device__
        real monopole_grav(
            const real3& p,
            const real3& center_of_mass,
            real total_mass,
            real r_min
        )
        {
            const real dist = rrgsim::common::distance(center_of_mass, p);
            const real r = fmax(dist, r_min);
            return -rrgsim::common::G * total_mass / r;
        }

    } // namespace detail

} // namespace rrgsim::mesh