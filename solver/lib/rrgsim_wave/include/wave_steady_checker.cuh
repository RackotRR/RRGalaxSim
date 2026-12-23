#pragma once
#include "wave_common.cuh"

namespace rrgsim::wave {

struct SteadyError {
    double residual = 0.;  // невязка стационарного уравнения
    double rate     = 0.;  // безразмерная скорость изменения поля
};

class SteadyStateChecker {
public:
    SteadyStateChecker(
        real tolerance,
        int hold,
        const Params& p
    );

    /// @param residual L(phi) - f; в граничных ячейках 0
    SteadyError measure(const RR::CUDA::CuDarray<real>& residual,
                        const RR::CUDA::CuDarray<real>& u_new,
                        const RR::CUDA::CuDarray<real>& u_old,
                        const RR::CUDA::CuDarray<real>& rho);

    /// @return true - установление достигнуто
    bool check(const SteadyError& err);

private:
    double tol;
    int    hold_need;
    int    hold_count = 0;
    double length_;
    double rate_scale_;
    RR::CUDA::CuDarray<real>   volumes_;
    RR::CUDA::CuDarray<double> sums_;
};

} // namespace rrgsim::wave