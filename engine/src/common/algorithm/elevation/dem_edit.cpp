#include "common/algorithm/elevation/dem_edit.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

#include <Eigen/Dense>

#include "base/utils/error.hpp"
#include "common/algorithm/elevation/interpolate.hpp"

namespace alphashape::elevation {
namespace {

std::size_t cell_index(const RasterGrid& grid, int col, int row) {
    return static_cast<std::size_t>(row) * static_cast<std::size_t>(grid.width) +
           static_cast<std::size_t>(col);
}

bool bits_equal(float a, float b) { return std::memcmp(&a, &b, sizeof(float)) == 0; }

void check_polygon(const Ring& polygon) {
    if (polygon.size() < 3) {
        throw ValueError("DEM edit: a polygon needs at least three vertices");
    }
    for (const Eigen::Vector2d& v : polygon) {
        if (!std::isfinite(v.x()) || !std::isfinite(v.y())) {
            throw ValueError("DEM edit: a polygon vertex is not finite");
        }
    }
}

}  // namespace

PatchFill parse_patch_fill(const std::string& name) {
    if (name == "constant") {
        return PatchFill::Constant;
    }
    if (name == "plane") {
        return PatchFill::Plane;
    }
    if (name == "interpolate") {
        return PatchFill::Interpolate;
    }
    throw ValueError("DEM fill: fill must be \"constant\", \"plane\" or \"interpolate\" (got \"" +
                     name + "\")");
}

MergeMethod parse_merge_method(const std::string& name) {
    if (name == "highest") {
        return MergeMethod::Highest;
    }
    if (name == "lowest") {
        return MergeMethod::Lowest;
    }
    if (name == "average") {
        return MergeMethod::Average;
    }
    if (name == "prefer_new") {
        return MergeMethod::PreferNew;
    }
    throw ValueError(
        "DEM merge: method must be \"highest\", \"lowest\", \"average\" or \"prefer_new\" (got \"" +
        name + "\")");
}

bool is_valid_height(float value, float nodata) {
    return std::isfinite(value) && value != nodata;
}

std::vector<std::uint8_t> patch_cells(const RasterGrid& grid, const Ring& polygon) {
    check_polygon(polygon);
    std::vector<std::uint8_t> mask = rasterise_rings_even_odd(grid, {polygon});
    if (std::none_of(mask.begin(), mask.end(), [](std::uint8_t b) { return b != 0; })) {
        throw ValueError("DEM edit: the polygon covers no cell of the DEM grid");
    }
    return mask;
}

PlaneFit fit_boundary_plane(const Elevation& dem, const std::vector<std::uint8_t>& mask) {
    const RasterGrid& grid = dem.raster.grid;
    if (mask.size() != dem.raster.data.size()) {
        throw ValueError("DEM edit: the patch mask does not match the DEM");
    }
    std::vector<Eigen::Vector3d> ring;
    for (int row = 0; row < grid.height; ++row) {
        for (int col = 0; col < grid.width; ++col) {
            const std::size_t i = cell_index(grid, col, row);
            if (mask[i] != 0 || !is_valid_height(dem.raster.data[i], dem.nodata)) {
                continue;
            }
            bool touches = false;
            for (int dr = -1; dr <= 1 && !touches; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    if ((dr != 0 || dc != 0) && grid.contains_pixel(col + dc, row + dr) &&
                        mask[cell_index(grid, col + dc, row + dr)] != 0) {
                        touches = true;
                        break;
                    }
                }
            }
            if (touches) {
                const Eigen::Vector2d p = grid.pixel_center(col, row);
                ring.emplace_back(p.x(), p.y(), static_cast<double>(dem.raster.data[i]));
            }
        }
    }
    if (ring.size() < 3) {
        throw ValueError("DEM fill: fewer than three valid cells surround the patch, so no "
                         "plane can be fitted");
    }
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (const Eigen::Vector3d& p : ring) {
        mean += p;
    }
    mean /= static_cast<double>(ring.size());
    Eigen::MatrixXd design(static_cast<Eigen::Index>(ring.size()), 2);
    Eigen::VectorXd target(static_cast<Eigen::Index>(ring.size()));
    for (std::size_t k = 0; k < ring.size(); ++k) {
        design(static_cast<Eigen::Index>(k), 0) = ring[k].x() - mean.x();
        design(static_cast<Eigen::Index>(k), 1) = ring[k].y() - mean.y();
        target(static_cast<Eigen::Index>(k)) = ring[k].z() - mean.z();
    }
    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(design);
    qr.setThreshold(1e-9);
    if (qr.rank() < 2) {
        throw ValueError("DEM fill: the cells around the patch are collinear, so no plane can "
                         "be fitted");
    }
    const Eigen::Vector2d slope = qr.solve(target);
    PlaneFit fit;
    fit.a = slope.x();
    fit.b = slope.y();
    fit.c = mean.z() - fit.a * mean.x() - fit.b * mean.y();
    fit.samples = ring.size();
    return fit;
}

std::size_t fill_patch(DemEditRecorder& recorder, const Patch& patch) {
    const Elevation& dem = recorder.dem();
    const RasterGrid& grid = dem.raster.grid;
    const std::vector<std::uint8_t> mask = patch_cells(grid, patch.polygon);

    // Compute every new height before the first write so a failure leaves the
    // DEM untouched.
    std::vector<float> heights(mask.size(), 0.0F);
    switch (patch.fill) {
        case PatchFill::Constant: {
            if (!std::isfinite(patch.value)) {
                throw ValueError("DEM fill: the constant value must be finite");
            }
            std::fill(heights.begin(), heights.end(), static_cast<float>(patch.value));
            break;
        }
        case PatchFill::Plane: {
            PlaneFit plane;
            if (patch.fit_plane) {
                plane = fit_boundary_plane(dem, mask);
            } else {
                plane.a = patch.plane_a;
                plane.b = patch.plane_b;
                plane.c = patch.plane_c;
            }
            if (!std::isfinite(plane.a) || !std::isfinite(plane.b) || !std::isfinite(plane.c)) {
                throw ValueError("DEM fill: the plane coefficients must be finite");
            }
            for (int row = 0; row < grid.height; ++row) {
                for (int col = 0; col < grid.width; ++col) {
                    const std::size_t i = cell_index(grid, col, row);
                    if (mask[i] != 0) {
                        const Eigen::Vector2d p = grid.pixel_center(col, row);
                        heights[i] = static_cast<float>(plane.a * p.x() + plane.b * p.y() + plane.c);
                    }
                }
            }
            break;
        }
        case PatchFill::Interpolate: {
            std::vector<float> values = dem.raster.data;
            std::vector<std::uint8_t> valid(values.size(), 0);
            bool any_valid = false;
            for (std::size_t i = 0; i < values.size(); ++i) {
                if (mask[i] == 0 && is_valid_height(values[i], dem.nodata)) {
                    valid[i] = 1;
                    any_valid = true;
                }
            }
            if (!any_valid) {
                throw ValueError("DEM fill: the DEM has no valid cell outside the patch to "
                                 "interpolate from");
            }
            HoleFillOptions options;
            options.method = HoleFill::NaturalNeighbour;
            options.sibson_exact_max_sites = 20000;
            options.region = mask;
            fill_holes(grid.width, grid.height, values, valid, options);
            for (std::size_t i = 0; i < values.size(); ++i) {
                if (mask[i] == 0) {
                    continue;
                }
                if (valid[i] == 0 || !std::isfinite(values[i])) {
                    throw ValueError("DEM fill: a patch cell could not be interpolated");
                }
                heights[i] = values[i];
            }
            break;
        }
    }

    std::size_t written = 0;
    for (int row = 0; row < grid.height; ++row) {
        for (int col = 0; col < grid.width; ++col) {
            const std::size_t i = cell_index(grid, col, row);
            if (mask[i] != 0) {
                recorder.set(col, row, heights[i], EditMark::Set);
                ++written;
            }
        }
    }
    return written;
}

std::size_t erase_polygon(DemEditRecorder& recorder, const Ring& polygon) {
    const RasterGrid grid = recorder.dem().raster.grid;
    const float nodata = recorder.dem().nodata;
    const std::vector<std::uint8_t> mask = patch_cells(grid, polygon);
    std::size_t written = 0;
    for (int row = 0; row < grid.height; ++row) {
        for (int col = 0; col < grid.width; ++col) {
            if (mask[cell_index(grid, col, row)] != 0) {
                recorder.set(col, row, nodata, EditMark::Set);
                ++written;
            }
        }
    }
    return written;
}

std::size_t clip_to_rings(DemEditRecorder& recorder, const std::vector<Ring>& rings) {
    const RasterGrid grid = recorder.dem().raster.grid;
    const float nodata = recorder.dem().nodata;
    for (const Ring& ring : rings) {
        check_polygon(ring);
    }
    if (rings.empty()) {
        throw ValueError("DEM clip: no polygon given");
    }
    const std::vector<std::uint8_t> inside = rasterise_rings_even_odd(grid, rings);
    if (std::none_of(inside.begin(), inside.end(), [](std::uint8_t b) { return b != 0; })) {
        throw ValueError("DEM clip: the polygons cover no cell of the DEM grid");
    }
    std::size_t written = 0;
    for (int row = 0; row < grid.height; ++row) {
        for (int col = 0; col < grid.width; ++col) {
            if (inside[cell_index(grid, col, row)] == 0) {
                recorder.set(col, row, nodata, EditMark::Set);
                ++written;
            }
        }
    }
    return written;
}

UpdateReport update_from_source(DemEditRecorder& recorder, const Elevation& fresh,
                                bool overwrite_patches) {
    const Elevation& dem = recorder.dem();
    if (fresh.empty()) {
        throw ValueError("DEM update: the fresh DEM is empty");
    }
    if (dem.epsg() != fresh.epsg()) {
        throw ValueError("DEM update: the fresh DEM is in another coordinate system");
    }
    const RasterGrid grid = dem.raster.grid;
    const RasterGrid& source = fresh.raster.grid;
    UpdateReport report;
    for (int row = 0; row < grid.height; ++row) {
        for (int col = 0; col < grid.width; ++col) {
            const Eigen::Vector2d centre = grid.pixel_center(col, row);
            const Eigen::Vector2d pixel = source.to_pixel(centre.x(), centre.y());
            const double fc = std::floor(pixel.x());
            const double fr = std::floor(pixel.y());
            if (fc < 0.0 || fr < 0.0 || fc >= static_cast<double>(source.width) ||
                fr >= static_cast<double>(source.height)) {
                continue;
            }
            const float value = fresh.raster.at(static_cast<int>(fc), static_cast<int>(fr));
            if (!is_valid_height(value, fresh.nodata)) {
                continue;
            }
            const std::size_t i = cell_index(grid, col, row);
            const bool patched = !dem.edited.empty() && dem.edited[i] != 0;
            if (patched && !overwrite_patches) {
                ++report.kept_patch_cells;
                continue;
            }
            if (bits_equal(dem.raster.data[i], value) && !patched) {
                continue;
            }
            recorder.set(col, row, value, patched ? EditMark::Clear : EditMark::Keep);
            ++report.replaced;
        }
    }
    return report;
}

Elevation merge_dems(const Elevation& base, const Elevation& other, MergeMethod method) {
    if (base.empty() || other.empty()) {
        throw ValueError("DEM merge: both elevation models must hold a raster");
    }
    if (!(base.crs == other.crs)) {
        throw ValueError("DEM merge: the two elevation models are in different coordinate systems");
    }
    const RasterGrid& a = base.raster.grid;
    const RasterGrid& b = other.raster.grid;
    const double tolerance_x = 1e-9 * std::max(a.pixel_size_x, b.pixel_size_x);
    const double tolerance_y = 1e-9 * std::max(a.pixel_size_y, b.pixel_size_y);
    if (std::abs(a.pixel_size_x - b.pixel_size_x) > tolerance_x ||
        std::abs(a.pixel_size_y - b.pixel_size_y) > tolerance_y) {
        throw ValueError("DEM merge: the two elevation models have different cell sizes");
    }
    const double px = a.pixel_size_x;
    const double py = a.pixel_size_y;
    const double left = std::min(a.origin_x, b.origin_x);
    const double top = std::max(a.origin_y, b.origin_y);
    const double right = std::max(a.origin_x + a.width * px, b.origin_x + b.width * px);
    const double bottom = std::min(a.origin_y - a.height * py, b.origin_y - b.height * py);
    const double width_cells = std::round((right - left) / px);
    const double height_cells = std::round((top - bottom) / py);
    if (width_cells * height_cells > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
        throw ValueError("DEM merge: the union grid would be larger than 2^31 cells");
    }

    auto aligned = [](double offset, int* cells) {
        const double rounded = std::round(offset);
        if (std::abs(offset - rounded) > 1e-4) {
            return false;
        }
        *cells = static_cast<int>(rounded);
        return true;
    };
    int a_col = 0;
    int a_row = 0;
    int b_col = 0;
    int b_row = 0;
    if (!aligned((a.origin_x - left) / px, &a_col) || !aligned((top - a.origin_y) / py, &a_row) ||
        !aligned((b.origin_x - left) / px, &b_col) || !aligned((top - b.origin_y) / py, &b_row)) {
        throw ValueError("DEM merge: the two grids do not line up on whole cells");
    }

    Elevation out;
    out.crs = base.crs;
    out.nodata = base.nodata;
    out.source = base.source;
    out.interpolation = base.interpolation == other.interpolation ? base.interpolation : "";
    out.raster.channels = 1;
    out.raster.grid.width = static_cast<int>(width_cells);
    out.raster.grid.height = static_cast<int>(height_cells);
    out.raster.grid.origin_x = left;
    out.raster.grid.origin_y = top;
    out.raster.grid.pixel_size_x = px;
    out.raster.grid.pixel_size_y = py;
    const std::size_t cells = static_cast<std::size_t>(out.raster.grid.width) *
                              static_cast<std::size_t>(out.raster.grid.height);
    out.raster.data.assign(cells, out.nodata);

    const bool want_support = !base.support.empty() || !other.support.empty();
    const bool want_edited = !base.edited.empty() || !other.edited.empty();
    if (want_support) {
        out.support.assign(cells, std::uint8_t{0});
    }
    if (want_edited) {
        out.edited.assign(cells, std::uint8_t{0});
    }

    auto carry_flags = [&](const Elevation& source, int col0, int row0) {
        const RasterGrid& g = source.raster.grid;
        for (int row = 0; row < g.height; ++row) {
            for (int col = 0; col < g.width; ++col) {
                const std::size_t from = cell_index(g, col, row);
                const std::size_t to = cell_index(out.raster.grid, col0 + col, row0 + row);
                if (want_support) {
                    const std::uint8_t flag =
                        source.support.empty()
                            ? static_cast<std::uint8_t>(
                                  is_valid_height(source.raster.data[from], source.nodata) ? 1 : 0)
                            : source.support[from];
                    out.support[to] = static_cast<std::uint8_t>(out.support[to] | flag);
                }
                if (want_edited && !source.edited.empty()) {
                    out.edited[to] = static_cast<std::uint8_t>(out.edited[to] | source.edited[from]);
                }
            }
        }
    };

    for (int row = 0; row < a.height; ++row) {
        for (int col = 0; col < a.width; ++col) {
            const float value = base.raster.at(col, row);
            if (is_valid_height(value, base.nodata)) {
                out.raster.at(a_col + col, a_row + row) = value;
            }
        }
    }
    for (int row = 0; row < b.height; ++row) {
        for (int col = 0; col < b.width; ++col) {
            const float value = other.raster.at(col, row);
            if (!is_valid_height(value, other.nodata)) {
                continue;
            }
            float& cell = out.raster.at(b_col + col, b_row + row);
            if (!is_valid_height(cell, out.nodata)) {
                cell = value;
                continue;
            }
            switch (method) {
                case MergeMethod::Highest:
                    cell = std::max(cell, value);
                    break;
                case MergeMethod::Lowest:
                    cell = std::min(cell, value);
                    break;
                case MergeMethod::Average:
                    cell = static_cast<float>((static_cast<double>(cell) +
                                               static_cast<double>(value)) *
                                              0.5);
                    break;
                case MergeMethod::PreferNew:
                    cell = value;
                    break;
            }
        }
    }
    carry_flags(base, a_col, a_row);
    carry_flags(other, b_col, b_row);
    return out;
}

std::unique_ptr<AbstractCommand> make_dem_fill_command(std::int32_t chunk_id,
                                                       std::int32_t asset_id,
                                                       std::vector<Patch> patches) {
    if (patches.empty()) {
        throw ValueError("DEM fill: no patch given");
    }
    return make_edit_dem_command(
        chunk_id, asset_id,
        [patches = std::move(patches)](DemEditRecorder& recorder) {
            for (const Patch& patch : patches) {
                fill_patch(recorder, patch);
            }
        },
        "Fill DEM patch");
}

std::unique_ptr<AbstractCommand> make_dem_erase_command(std::int32_t chunk_id,
                                                        std::int32_t asset_id,
                                                        std::vector<Ring> polygons) {
    if (polygons.empty()) {
        throw ValueError("DEM erase: no polygon given");
    }
    return make_edit_dem_command(
        chunk_id, asset_id,
        [polygons = std::move(polygons)](DemEditRecorder& recorder) {
            for (const Ring& polygon : polygons) {
                erase_polygon(recorder, polygon);
            }
        },
        "Erase DEM area");
}

std::unique_ptr<AbstractCommand> make_dem_clip_command(std::int32_t chunk_id,
                                                       std::int32_t asset_id,
                                                       std::vector<Ring> polygons) {
    if (polygons.empty()) {
        throw ValueError("DEM clip: no polygon given");
    }
    return make_edit_dem_command(
        chunk_id, asset_id,
        [polygons = std::move(polygons)](DemEditRecorder& recorder) {
            clip_to_rings(recorder, polygons);
        },
        "Clip DEM to polygon");
}

std::unique_ptr<AbstractCommand> make_dem_update_command(std::int32_t chunk_id,
                                                         std::int32_t asset_id, Elevation fresh,
                                                         bool overwrite_patches) {
    return make_edit_dem_command(
        chunk_id, asset_id,
        [fresh = std::move(fresh), overwrite_patches](DemEditRecorder& recorder) {
            update_from_source(recorder, fresh, overwrite_patches);
        },
        "Update DEM");
}

}  // namespace alphashape::elevation
