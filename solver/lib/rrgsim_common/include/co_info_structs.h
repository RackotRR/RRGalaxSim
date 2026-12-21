#pragma once
#include <limits>
#include <variant>
#include <co_types.h>

constexpr real PI = 3.14159265358979323846264338327950288;
constexpr real TWO_PI = 2 * PI;
constexpr real HALF_PI = 0.5 * PI;

namespace rrgsim::common {

constexpr int BLOCK_SIZE = 256;
constexpr int BLOCK_SIZE_IN_3D = 8;

/// @brief Гравитационная постоянная в расчёте
constexpr real G = 1.;

struct ParticlesInfo {
    int ntotal;
};

/// @brief Равномерная декартова сетка (3D)
struct RectGridInfo {
    /// @brief Количество ячеек в одном измерении
    int nx;

    /// @brief Шаг по координате
    real dx;

    /// @brief Область моделирования в одном измерении
    real domain_l;
    real domain_min; // -domain_l * 0.5 <-- заполняется солвером при чтении
    real domain_max; // +domain_l * 0.5 <-- заполняется солвером при чтении

    /// @brief Область граничных условий: domain_l = bc_l + sim_l + bc_l
    real bc_l;

    /// @brief Основная область моделирования
    real sim_l;
};

/// @brief Неравномерная сферическая сетка (3D)
struct SphGridInfo {
    /// @brief Число узлов по радиусу
    int nr;

    /// @brief Число узлов по широте (theta)
    int nt;

    /// @brief Число узлов по долготе (phi)
    int np;

    /// @brief Внешний радиус
    double radius_max;

    /// @brief Показатель степени для проекции радиуса (r = R*x^p)
    double proj_r_degree;

    // theta = pi/2 + arcsin(2/pi * x - 1) <-- проекция
};

/// @brief Неравномерная полярная сетка (2D)
struct PolarGridInfo {
    /// @brief Число узлов по радиусу
    int nr;

    /// @brief Число узлов по долготе (phi)
    int np;

    /// @brief Внешний радиус
    double radius_max;

    /// @brief Показатель степени для проекции радиуса (r = R*x^p)
    double proj_r_degree;
};

using GridInfoVariant = std::variant<RectGridInfo, SphGridInfo, PolarGridInfo>;

/// @brief Параметры волновой модели
struct WaveParams {
    real diss_base;

    real diss_extra;

    real wave_speed;

    /// @brief Шаг по времени для интегрирования
    /// @note Выводится солвером из условия CFL
    real dt;

    ///
    /// Параметры установления
    ///

    /// @brief Количество итераций для первоначального установления потенциала
    int setup_iterations;

    /// @brief Количество итераций для установления потенциала во время интегрирования
    int iterations;

    /// @brief Точность для установления
    real tolerance;

    /// @brief Шаг вывода информации об итерации
    int print_step;

    /// @brief Шаг проверки на установление
    int steady_check_step;

    /// @brief Количество шагов с требуемой точностью, чтобы считать решение найденным
    int steady_hold_steps;

};

class OverInfo {
public:
    int num_cells = 0;
    int num_particles = 0;
    int num_cell_blocks = 0;
    int num_particle_blocks = 0;
    int /*over*/ particles = 0;
    int /*over*/ cells = 0;
    int /*over*/ blocks = 0;

    static int split_into_blocks(int ntotal, int block_size) {
        return (ntotal + block_size - 1) / block_size;
    }

    static OverInfo calc(int grid_total_size, int particles_count) {
        OverInfo over;
        over.num_cells = grid_total_size;
        over.num_particles = particles_count;
        over.num_cell_blocks = split_into_blocks(over.num_cells, BLOCK_SIZE);
        over.num_particle_blocks = split_into_blocks(over.num_particles, BLOCK_SIZE);
        over.particles = over.num_particle_blocks;
        over.cells = over.num_cell_blocks;
        over.blocks = BLOCK_SIZE;
        return over;
    }
private:
    OverInfo() = default;
};

} // namespace rrgsim::common