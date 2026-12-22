#pragma once
#include <co_types.h>
#include <co_device_structs.cuh>

namespace rrgsim::mesh::rect {
    using rrgsim::common::RectGridInfo;
    using rrgsim::common::rect_grid_info_;

    inline __host__ __device__
    size_t rect_index(int i, int j, int k, const RectGridInfo& rect_grid_info) {
        return (size_t)i
            +  (size_t)rect_grid_info.nx * (size_t)j
            +  (size_t)rect_grid_info.nx * rect_grid_info.nx * (size_t)k;
    }
    inline __device__
    size_t rect_index_(int i, int j, int k) {
        return rect_index(i, j, k, rect_grid_info_);
    }

    inline __host__ __device__
    int3 rect_index_to_ijk(size_t index, const RectGridInfo& rect_grid_info) {
        int i = static_cast<int>(index % rect_grid_info.nx);
        int j = static_cast<int>((index / rect_grid_info.nx) % rect_grid_info.nx);
        int k = static_cast<int>(index / (rect_grid_info.nx * rect_grid_info.nx));
        return make_int3(i, j, k);
    }

    inline __host__ __device__
    real cell_center_x(
        int i,
        const RectGridInfo& rect_grid_info
    ) {
        return rect_grid_info.domain_min + (i + 0.5) * rect_grid_info.dx;
    }
    inline __device__
    real cell_center_x_(int i) {
        return cell_center_x(i, rect_grid_info_);
    }

    inline __host__ __device__
    real3 cell_center(int i, int j, int k, const RectGridInfo& gi) {
        return make_real3(
            cell_center_x(i, gi),
            cell_center_x(j, gi),
            cell_center_x(k, gi)
        );
    }
    inline __device__
    real3 cell_center_(int i, int j, int k) {
        return cell_center(i, j, k, rect_grid_info_);
    }

    // Обрезка сингулярности для потенциала
    inline __host__ __device__
    real calc_r_min(const RectGridInfo& gi) {
        return 0.5 * gi.dx;
    }
    inline __device__
    real calc_r_min_() {
        return calc_r_min(rect_grid_info_);
    }

} // namespace rrgsim::mesh::rect
