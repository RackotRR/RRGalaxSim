#pragma once
#include "wave_common.cuh"

namespace rrgsim::wave::sph {

struct SphMetric_ {
    // по i

    real* ar_m;
    real* ar_p;
    real* rfac;
    real* rc;
    real* inv_dc;

    // по j

    real* tm;
    real* tp;
    real* pfac;
};
struct SphMetricHost {
    // по i

    std::vector<real> ar_m;
    std::vector<real> ar_p;
    std::vector<real> rfac;
    std::vector<real> rc;
    std::vector<real> inv_dc;

    // по j

    std::vector<real> tm;
    std::vector<real> tp;
    std::vector<real> pfac;
};
struct SphMetric {
    // по i (радиальная часть)

    /// @brief коэффициент связи с внутренним соседом через грань r_{lo}
    /// @note r_{lo}^2 / ((r_{i} - r{i-1}) \cdot vh)
    RR::CUDA::CuDarray<real> ar_m;
    /// @brief коэффициент связи с внешним соседом через грань r_{hi}
    /// @note r_{hi}^2 ((r_{i+1} - r{i}) \cdot vh)
    RR::CUDA::CuDarray<real> ar_p;

    /// @brief радиальный метрический множитель
    /// @note домножает угловые коэффициенты, чтобы привести их к виду "на объём ячейки"
    RR::CUDA::CuDarray<real> rfac;

    /// @brief центр ячейки по r
    RR::CUDA::CuDarray<real> rc;

    /// @brief обратное расстояние между центрами соседних радиальных ячеек
    /// @note 1/(r_{i} - r_{i-1})
    RR::CUDA::CuDarray<real> inv_dc;

    // по j (угловая часть)

    /// @brief коэффициент связи с внутренним (ближе к полюсу) theta-соседом
    /// @note sin(theta_{lo}) / ((theta_{c} - theta_{c,j-1}) \cdot \Delta mu)
    RR::CUDA::CuDarray<real> tm;

    /// @brief коэффициент связи с внешним (к экватору) theta-соседом
    /// @note sin(theta_{hi}) / ((theta_{c,j+1} - theta_{c}) \cdot \Delta mu)
    RR::CUDA::CuDarray<real> tp;

    /// @brief азимутальный метрический множитель
    /// @note учитывает sin^2(theta) в знаменателе у phi-части лапласиана
    /// @note (\Delta theta) / (sin(theta_{c}) \cdot \Delta mu) \approx 1 / (sin^2(theta_{c}))
    RR::CUDA::CuDarray<real> pfac;

    SphMetric_ to_device() const;
    SphMetricHost to_host() const;
};

class WaveSphSolver : public WaveSolver {
public:
    WaveSphSolver(Params params);

    void setup(
        rrgsim::common::sGridContext_ grid_
    ) override;

    void step(
        rrgsim::common::sGridContext_ grid_
    ) override;

protected:
    const SphMetric& metric() const {
        return metric_;
    }
    double calc_dt() const override;

private:
    void fill_in_initial_grav(
        rrgsim::common::sGridContext_ grid_,
        const NewtonianGravParams& initial_grav_params
    ) const;

    void build_metric();

private:
    SphMetric metric_{};

    dim3 threads_per_block;
    dim3 blocks_per_grid;
};

} // namespace rrgsim::wave::sph