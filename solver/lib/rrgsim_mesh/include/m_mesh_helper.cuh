#pragma once
#include <memory>
#include <stdexcept>
#include <co_grid_context.cuh>
#include <co_device_utils.cuh>
#include "m_mesh_utils.cuh"

namespace rrgsim::mesh {

    using rrgsim::common::GridInfoVariant;
    using rrgsim::common::RectGridInfo;
    using rrgsim::common::SphGridInfo;

    struct MeshHelper {
        // глобальный индекс ячейки
        virtual size_t cell_index(int i, int j, int k) const = 0;

        // локальные индексы по ijk из глобального
        virtual int3 cell_index_to_ijk(size_t index) const = 0;

        // центр ячейки в исходной системе координат
        virtual real3 cell_center(size_t idx) const = 0;
        real3 cell_center(int i, int j, int k) const {
            return cell_center(cell_index(i, j, k));
        }

        // моделируемый объём
        virtual real calc_volume() const = 0;

        // объём ячейки
        virtual real calc_cell_volume(size_t idx) const = 0;
        real calc_cell_volume(int i, int j, int k) const {
            return calc_cell_volume(cell_index(i, j, k));
        }

        // минимальный шаг по координате
        virtual real calc_min_dr() const = 0;

        // характерный размер ячейки
        virtual real characteristic_cell_size() const = 0;

        // перевод позиции из системы конкретного MeshHelper в прямоугольную систему
        virtual real3 pos_to_rect(const real3& p) const = 0;
    };

    struct RectMeshHelper : public MeshHelper {
        RectMeshHelper(const RectGridInfo& info)
            : rect_info{ info }
        {
        }

        size_t cell_index(int i, int j, int k) const override {
            return (size_t)i
                + (size_t)rect_info.nx * (size_t)j
                + (size_t)(rect_info.nx * rect_info.nx) * (size_t)k;
        }

        int3 cell_index_to_ijk(size_t index) const override {
            return rect::rect_index_to_ijk(index, rect_info);
        }

        real3 cell_center(size_t index) const override {
            auto [i, j, k] = cell_index_to_ijk(index);
            return make_real3(
                rrgsim::mesh::rect::cell_center_x(i, rect_info),
                rrgsim::mesh::rect::cell_center_x(j, rect_info),
                rrgsim::mesh::rect::cell_center_x(k, rect_info)
            );
        }

        real calc_volume() const override {
            return rrgsim::common::cube(rect_info.domain_l);
        }

        real calc_cell_volume(size_t) const override {
            return rrgsim::common::cube(rect_info.dx);
        }

        real calc_min_dr() const override {
            return rect_info.dx;
        }

        real characteristic_cell_size() const override {
            return rect_info.dx;
        }

        real3 pos_to_rect(const real3& p) const override {
            return p;
        }

        RectGridInfo rect_info;
    };

    class SphMeshHelper : public MeshHelper {
    public:
        SphMeshHelper(const SphGridInfo& info)
            : sph_info{ info }
        {
        }

        // линейный порядок:
        // i (радиус) — самый быстрый,
        // j (широта, colatitude),
        // k (долгота) — самый медленный.
        size_t cell_index(int i, int j, int k) const override {
            return (size_t)i
                + (size_t)sph_info.nr * (size_t)j
                + (size_t)(sph_info.nr * sph_info.nt) * (size_t)k;
        }

        int3 cell_index_to_ijk(size_t index) const override {
            return sph::sph_index_to_ijk(index, sph_info);
        }

        real3 cell_center(size_t index) const override {
            auto [i, j, k] = cell_index_to_ijk(index);
            return make_real3(
                rrgsim::mesh::sph::cell_center_r(i, sph_info),
                rrgsim::mesh::sph::cell_center_theta(j, sph_info),
                rrgsim::mesh::sph::cell_center_phi(k, sph_info)
            );
        }

        real calc_volume() const override {
            double R3 = rrgsim::common::cube(sph_info.radius_max);
            return 4. / 3. * PI * R3;
        }

        real calc_cell_volume(size_t index) const override {
            int i = index % sph_info.nr;
            return rrgsim::mesh::sph::sph_cell_volume(i, sph_info);
        }

        real calc_min_dr() const override {
            throw std::runtime_error{ "Not implemented" };
        }

        real characteristic_cell_size() const override {
            const real dr_avg = static_cast<real>(sph_info.radius_max / sph_info.nr);
            return dr_avg;
        }

        real3 pos_to_rect(const real3& p) const override {
            return rrgsim::mesh::sph::coord_spherical_to_rect(p);
        }

    private:
        SphGridInfo sph_info;
    };

    using sMeshHelper = std::shared_ptr<MeshHelper>;
    inline sMeshHelper make_mesh_helper(
        const rrgsim::common::GridInfoVariant& grid_info
    )
    {
        if (auto rect_grid_info = std::get_if<RectGridInfo>(&grid_info); rect_grid_info) {
            return std::make_shared<rrgsim::mesh::RectMeshHelper>(*rect_grid_info);
        }
        else if (auto sph_grid_info = std::get_if<SphGridInfo>(&grid_info); sph_grid_info) {
            return std::make_shared<rrgsim::mesh::SphMeshHelper>(*sph_grid_info);
        }
        else {
            throw std::runtime_error{ "make_mesh2p_solver error: invalid grid info variant" };
        }
    }

} // namespace rrgsim::mesh