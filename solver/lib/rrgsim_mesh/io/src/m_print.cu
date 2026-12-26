#include <io_handler.h>
#include <fmt/format.h>
#include "m_print.cuh"
#include "m_mesh_helper.cuh"
#include "m_mesh_utils.cuh"

namespace rrgsim::mesh::io {

using rrgsim::io::TagValue;
using rrgsim::io::IOHandler;

using rrgsim::common::RectGridInfo;
using rrgsim::common::SphGridInfo;
using rrgsim::common::sGridContext;


void print_acc_projection_sph(
    sGridContext grid
)
{
    auto& handler = IOHandler::instance();

    if (false == std::holds_alternative<SphGridInfo>(grid->info)) {
        throw std::runtime_error{ "print_acc_projection expected sph grid info" };
    }

    const auto& sph_info = std::get<SphGridInfo>(grid->info);

    tl::optional<std::string> subdir = "a_grid";
    for (size_t ri = 0; ri < sph_info.nr; ++ri) {
        size_t i = rrgsim::mesh::sph::sph_index(
            ri,
            sph_info.nt / 2,
            0,
            sph_info
        );
        const real3& acc = grid->acc[i];

        TagValue r{ "r", rrgsim::mesh::sph::cell_center_r(ri, sph_info) };
        TagValue ax{ "ax", acc.x };
        TagValue ay{ "ay", acc.y };
        TagValue az{ "az", acc.z };
        handler.append_table(
            fmt::format("a_grid_center_{:.08f}", grid->time),
            { r, ax, ay, az },
            subdir
        );
    }

}
void print_acc_projection_rect(
    sGridContext grid
)
{
    auto& handler = IOHandler::instance();

    if (false == std::holds_alternative<RectGridInfo>(grid->info)) {
        throw std::runtime_error{ "print_acc_projection expected rect grid info" };
    }

    const auto& rect_info = std::get<RectGridInfo>(grid->info);

    tl::optional<std::string> subdir = "a_grid";
    for (size_t xi = 0; xi < rect_info.nx; ++xi) {
        TagValue x{ "x", rrgsim::mesh::rect::cell_center_x(xi, rect_info) };

        size_t i = rrgsim::mesh::rect::rect_index(
            xi,
            rect_info.nx / 2,
            rect_info.nx / 2,
            rect_info
        );
        const real3& acc = grid->acc[i];

        TagValue ax{ "ax", acc.x };
        TagValue ay{ "ay", acc.y };
        TagValue az{ "az", acc.z };
        handler.append_table(
            fmt::format("a_grid_center_{:.08f}", grid->time),
            { x, ax, ay, az },
            subdir
        );
    }
}
void print_acc_projection(
    sGridContext grid
)
{
    if (std::holds_alternative<RectGridInfo>(grid->info)) {
        print_acc_projection_rect(grid);
    }
    else if (std::holds_alternative<SphGridInfo>(grid->info)) {
        print_acc_projection_sph(grid);
    }
}

void print_grav_projection_sph(
    sGridContext grid,
    const tl::optional<std::string>& subdir
)
{
    auto& handler = IOHandler::instance();

    if (false == std::holds_alternative<SphGridInfo>(grid->info)) {
        throw std::runtime_error{ "print_acc_projection expected rect grid info" };
    }

    const auto& sph_info = std::get<SphGridInfo>(grid->info);

    auto at = [&sph_info](size_t i, size_t j, size_t k) {
        return rrgsim::mesh::sph::sph_index(i, j, k, sph_info);
    };

    for (int i = sph_info.nr - 1; i >= 0; --i) {
        TagValue r{ "r", -rrgsim::mesh::sph::cell_center_r(i, sph_info) };
        TagValue gx{ "gx", grid->grav[at(i, sph_info.nt / 2, sph_info.np / 2)] };
        TagValue gy{ "gy", grid->grav[at(i, sph_info.nt / 2, sph_info.np * 3 / 4)] };
        TagValue gz{ "gz_", grid->grav[at(i, sph_info.nt - 1, sph_info.np / 2)] };
        handler.append_table(
            fmt::format("grav_axis_center_{:.10f}", grid->time),
            { r, gx, gy, gz },
            subdir
        );
    }
    for (size_t i = 0; i < sph_info.nr; ++i) {
        TagValue r{ "r", rrgsim::mesh::sph::cell_center_r(i, sph_info) };
        TagValue gx{ "gx", grid->grav[at(i, sph_info.nt / 2, 0)] };
        TagValue gy{ "gy", grid->grav[at(i, sph_info.nt / 2, sph_info.np / 4)] };
        TagValue gz{ "gz_", grid->grav[at(i, 0, 0)] };
        handler.append_table(
            fmt::format("grav_axis_center_{:.10f}", grid->time),
            { r, gx, gy, gz },
            subdir
        );
    }
}
void print_grav_projection_rect(
    sGridContext grid,
    const tl::optional<std::string>& subdir
)
{
    auto& handler = IOHandler::instance();

    if (false == std::holds_alternative<RectGridInfo>(grid->info)) {
        throw std::runtime_error{ "print_acc_projection expected rect grid info" };
    }

    const auto& rect_info = std::get<RectGridInfo>(grid->info);
    const size_t NX = rect_info.nx;

    auto at = [&rect_info](size_t xi, size_t yi, size_t zi) {
        return rrgsim::mesh::rect::rect_index(xi, yi, zi, rect_info);
    };

    for (size_t i = 0; i < NX; ++i) {
        TagValue r{ "r", rrgsim::mesh::rect::cell_center_x(i, rect_info) };
        TagValue gx{ "gx", grid->grav[at(i, NX / 2, NX / 2)] };
        TagValue gy{ "gy", grid->grav[at(NX / 2, i, NX / 2)] };
        TagValue gz{ "gz", grid->grav[at(NX / 2, NX / 2, i)] };
        handler.append_table(
            fmt::format("grav_axis_center_{:.10f}", grid->time),
            { r, gx, gy, gz },
            subdir
        );
    }
}
void print_grav_projection(
    sGridContext grid,
    tl::optional<std::string> subdir
)
{
    if (std::holds_alternative<RectGridInfo>(grid->info)) {
        print_grav_projection_rect(grid, subdir);
    }
    else if (std::holds_alternative<SphGridInfo>(grid->info)) {
        print_grav_projection_sph(grid, subdir);
    }
}

void print_mass_projection_sph(
    sGridContext grid
)
{
    auto& handler = IOHandler::instance();

    if (false == std::holds_alternative<SphGridInfo>(grid->info)) {
        throw std::runtime_error{ "print_acc_projection expected rect grid info" };
    }

    const auto& sph_info = std::get<SphGridInfo>(grid->info);

    auto at = [&sph_info](size_t i, size_t j, size_t k) {
        return rrgsim::mesh::sph::sph_index(i, j, k, sph_info);
    };

    tl::optional<std::string> subdir = "rho_grid";
    for (size_t i = 0; i < sph_info.nr; ++i) {
        TagValue r{ "r", rrgsim::mesh::sph::cell_center_r(i, sph_info) };
        TagValue mx{ "rhox", grid->rho[at(i, sph_info.nt / 2, 0)] };
        TagValue my{ "rhoy", grid->rho[at(i, sph_info.nt / 2, sph_info.np / 4)] };
        TagValue mz{ "rhoz_", grid->rho[at(i, 0, 0)] };
        handler.append_table(
            fmt::format("rho_axis_center_{:.10f}", grid->time),
            { r, mx, my, mz },
            subdir
        );
    }
}
void print_mass_projection_rect(
    sGridContext grid
)
{
    auto& handler = IOHandler::instance();

    if (false == std::holds_alternative<RectGridInfo>(grid->info)) {
        throw std::runtime_error{ "print_acc_projection expected rect grid info" };
    }

    const auto& rect_info = std::get<RectGridInfo>(grid->info);
    size_t NX = rect_info.nx;

    auto at = [&rect_info](size_t xi, size_t yi, size_t zi) {
        return rrgsim::mesh::rect::rect_index(xi, yi, zi, rect_info);
    };

    tl::optional<std::string> subdir = "rho_grid";
    for (size_t i = 0; i < NX; ++i) {
        TagValue r{ "r", rrgsim::mesh::rect::cell_center_x(i, rect_info) };
        TagValue mx{ "rhox", grid->rho[at(i, NX / 2, NX / 2)] };
        TagValue my{ "rhoy", grid->rho[at(NX / 2, i, NX / 2)] };
        TagValue mz{ "rhoz", grid->rho[at(NX / 2, NX / 2, i)] };
        handler.append_table(
            fmt::format("rho_axis_center_{:.10f}", grid->time),
            { r, mx, my, mz },
            subdir
        );
    }
}
void print_mass_projection(
    sGridContext grid
)
{
    if (std::holds_alternative<RectGridInfo>(grid->info)) {
        print_mass_projection_rect(grid);
    }
    else if (std::holds_alternative<SphGridInfo>(grid->info)) {
        print_mass_projection_sph(grid);
    }
}

void print_grid_structure_r(
    const SphGridInfo& sph_grid,
    const tl::optional<std::string>& subdir
)
{
    using rrgsim::mesh::sph::cell_center_r;
    using rrgsim::mesh::sph::cell_i_to_r;

    for (int i = 0; i < sph_grid.nr; ++i) {
        TagValue ir{ "i", static_cast<real>(i) };
        TagValue rm{ "rm", cell_i_to_r(i, sph_grid) };
        TagValue rc{ "rc", cell_center_r(i, sph_grid) };
        TagValue rp{ "rp", cell_i_to_r(i + 1, sph_grid) };
        TagValue r_size{ "r_size", rp.value - rm.value };
        TagValue cc_dist_l{
            "cc_dist_l",
            i > 0
                ? cell_center_r(i, sph_grid) - cell_center_r(i - 1, sph_grid)
                : 0.
        };
        TagValue cc_dist_r{
            "cc_dist_r",
            i < sph_grid.nr - 1
                ? cell_center_r(i + 1, sph_grid) - cell_center_r(i, sph_grid)
                : 0.
        };
        IOHandler::instance().append_table(
            "grid_structure_r",
            { ir, rm, rc, rp, r_size, cc_dist_l, cc_dist_r },
            subdir
        );
    }
}
void print_grid_structure_theta(
    const SphGridInfo& sph_grid,
    const tl::optional<std::string>& subdir
)
{
    using rrgsim::mesh::sph::cell_center_theta;
    using rrgsim::mesh::sph::cell_j_to_theta;
    for (int i = 0; i < sph_grid.nt; ++i) {

        TagValue it{ "j", static_cast<real>(i) };
        TagValue tm{ "tm", cell_j_to_theta(i, sph_grid) };
        TagValue tc{ "tc", cell_center_theta(i, sph_grid) };
        TagValue tp{ "tp", cell_j_to_theta(i + 1, sph_grid) };
        TagValue t_size{ "theta_size", tp.value - tm.value };
        TagValue cc_dist_l{
            "cc_dist_l",
            i > 0
                ? cell_center_theta(i, sph_grid) - cell_center_theta(i - 1, sph_grid)
                : 0.
        };
        TagValue cc_dist_r{
            "cc_dist_r",
            i < sph_grid.nt - 1
                ? cell_center_theta(i + 1, sph_grid) - cell_center_theta(i, sph_grid)
                : 0.
        };
        IOHandler::instance().append_table(
            "grid_structure_theta",
            { it, tm, tc, tp, t_size, cc_dist_l, cc_dist_r },
            subdir
        );
    }
}
void print_grid_structure_phi(
    const SphGridInfo& sph_grid,
    const tl::optional<std::string>& subdir
)
{
    using rrgsim::mesh::sph::cell_center_phi;
    using rrgsim::mesh::sph::cell_k_to_phi;

    for (int i = 0; i < sph_grid.np; ++i) {
        TagValue ip{ "k", static_cast<real>(i) };
        TagValue pm{ "pm", cell_k_to_phi(i, sph_grid) };
        TagValue pc{ "pc", cell_center_phi(i, sph_grid) };
        TagValue pp{ "pp", cell_k_to_phi(i + 1, sph_grid) };
        TagValue p_size{ "phi_size", pp.value - pm.value };
        TagValue cc_dist_l{
            "cc_dist_l",
            i > 0
                ? cell_center_phi(i, sph_grid) - cell_center_phi(i - 1, sph_grid)
                : 0.
        };
        TagValue cc_dist_r{
            "cc_dist_r",
            i < sph_grid.np - 1
                ? cell_center_phi(i + 1, sph_grid) - cell_center_phi(i, sph_grid)
                : 0.
        };
        IOHandler::instance().append_table(
            "grid_structure_phi",
            { ip, pm, pc, pp, p_size, cc_dist_l, cc_dist_r },
            subdir
        );
    }
}
void print_grid_structure(
    const rrgsim::common::GridInfoVariant& gi
)
{
    if (auto sph_grid = std::get_if<SphGridInfo>(&gi); sph_grid) {
        tl::optional<std::string> subdir = "grid_structure";
        print_grid_structure_r(*sph_grid, subdir);
        print_grid_structure_theta(*sph_grid, subdir);
        print_grid_structure_phi(*sph_grid, subdir);
    }
}

} // namespace rrgsim::mesh::io