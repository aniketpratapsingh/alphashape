#include "common/algorithm/elevation/height_label.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"

#if defined(ALPHASHAPE_USE_PROJ)
#include "model/crs/geoid.hpp"
#include "model/crs/transform.hpp"
#include "model/crs/vertical.hpp"
#endif

namespace alphashape::elevation {
namespace {

HeightLabel local_label() {
    HeightLabel label;
    label.text = "heights: local (not georeferenced)";
    return label;
}

HeightLabel datum_label(const std::string& name, int epsg,
                        const std::optional<crs::VerticalCrs>& vertical) {
    HeightLabel label;
    label.ellipsoidal = false;
    label.text = crs::vertical_heights_text(name);
    label.vertical_cs_type =
        epsg > 0 && epsg <= 0xFFFF ? epsg : crs::kGeoKeyUserDefined;
    label.citation = name;
    label.units = crs::kUnitMetre;
    label.vertical = vertical;
    return label;
}

}  // namespace

HeightLabel label_heights(const CRS& written, const crs::VerticalCrs* converted) {
#if defined(ALPHASHAPE_USE_PROJ)
    if (converted == nullptr && !written.is_set()) {
        return local_label();
    }
    return label_heights(static_cast<crs::CoordinateSystem>(written), converted);
#else
    if (converted != nullptr) {
        return datum_label(converted->name, 0, *converted);
    }
    static_cast<void>(written);
    return local_label();
#endif
}

#if defined(ALPHASHAPE_USE_PROJ)

HeightLabel label_heights(const crs::CoordinateSystem& written, const crs::VerticalCrs* converted) {
    if (converted != nullptr) {
        return datum_label(converted->name, crs::lookup_vertical_crs(*converted).epsg,
                           *converted);
    }
    if (!written.is_set() || written.is_local()) {
        return local_label();
    }
    switch (written.kind()) {
        case crs::CrsKind::Compound: {
            const std::optional<crs::VerticalCrsLookup> part =
                crs::compound_vertical_component(written);
            if (!part || part->proj_name.empty()) {
                HeightLabel label;
                label.ellipsoidal = false;
                label.text = "heights: " + written.name();
                return label;
            }
            crs::VerticalCrs vertical;
            vertical.kind = crs::VerticalCrs::Kind::GeoidModel;
            vertical.name = part->proj_name;
            return datum_label(part->proj_name, part->epsg, vertical);
        }
        case crs::CrsKind::Vertical:
            return datum_label(written.name(), written.epsg(), std::nullopt);
        case crs::CrsKind::Geocentric: {
            HeightLabel label;
            label.text = "heights: geocentric (Earth-centred metres)";
            return label;
        }
        default:
            break;
    }
    const bool wgs84 = written.name().rfind("WGS 84", 0) == 0;
    HeightLabel label;
    label.ellipsoidal = true;
    label.text = crs::ellipsoidal_heights_text(written.name());
    label.vertical_cs_type = wgs84 ? crs::kVertCsWgs84Ellipsoid : crs::kGeoKeyUserDefined;
    label.citation =
        wgs84 ? std::string("WGS 84 ellipsoidal height")
              : "ellipsoidal height (" + written.name() + ")";
    label.units = crs::kUnitMetre;
    return label;
}

#endif  // ALPHASHAPE_USE_PROJ

// ---------------------------------------------------------------------------
// HeightConverter
// ---------------------------------------------------------------------------

struct HeightConverter::Impl {
    crs::VerticalCrs vertical;
#if defined(ALPHASHAPE_USE_PROJ)
    std::shared_ptr<const crs::GeoidGrid> grid;
    std::optional<crs::VerticalTransform> pipeline;
#endif
};

HeightConverter::HeightConverter(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}

const crs::VerticalCrs& HeightConverter::vertical() const { return impl_->vertical; }

#if defined(ALPHASHAPE_USE_PROJ)

HeightConverter HeightConverter::create(const HeightConversionRequest& request,
                                        const char* task) {
    const std::string where = task;
    auto impl = std::make_shared<Impl>();
    if (!request.geoid_grid.empty()) {
        try {
            impl->grid = crs::GeoidGrid::open(request.geoid_grid);
        } catch (const Error& error) {
            throw Error(where + ": cannot use geoid_grid '" + request.geoid_grid + "': " +
                        error.what());
        }
        const std::string stem = std::filesystem::path(request.geoid_grid).stem().string();
        if (!request.vertical_crs.empty()) {
            try {
                impl->vertical = crs::vertical_crs_from_text(request.vertical_crs);
            } catch (const ValueError& error) {
                throw ValueError(where + ": vertical_crs: " + error.what());
            }
        } else {
            impl->vertical.kind = crs::VerticalCrs::Kind::GeoidModel;
            impl->vertical.name = stem + " height";
        }
        impl->vertical.grid = stem;
        return HeightConverter(std::move(impl));
    }
    try {
        impl->vertical = crs::vertical_crs_from_text(request.vertical_crs);
    } catch (const ValueError& error) {
        throw ValueError(where + ": vertical_crs: " + error.what());
    }
    const crs::CoordinateSystem geographic = crs::CoordinateSystem::from_epsg(4979);
    try {
        impl->pipeline = crs::VerticalTransform::compound(
            geographic, geographic.with_vertical(impl->vertical));
    } catch (const Error& error) {
        throw Error(where + ": cannot convert to '" + impl->vertical.name + "': " +
                    error.what() +
                    ". The geoid grid is looked up where PROJ looks (PROJ_DATA, proj-data); "
                    "install it, or pass geoid_grid=<path of a geoid GeoTIFF>");
    }
    // PROJ builds the compound pipeline even when the geoid grid is not installed
    // and then silently shifts nothing (N = 0 everywhere), so a missing grid is
    // not reported by construction. Probe the model at points spread over the
    // globe: a geoid that is really applied moves at least one of them.
    bool geoid_applied = false;
    for (const auto& [lon, lat] : {std::pair{10.0, 45.0}, std::pair{-100.0, 40.0},
                                   std::pair{100.0, -30.0}, std::pair{-60.0, -15.0},
                                   std::pair{20.0, 0.0}}) {
        const std::optional<crs::CrsPoint> moved =
            impl->pipeline->forward(crs::CrsPoint{lon, lat, 0.0});
        if (moved && std::isfinite(moved->z) && std::abs(moved->z) > 1e-6) {
            geoid_applied = true;
            break;
        }
    }
    if (!geoid_applied) {
        throw Error(where + ": cannot convert to '" + impl->vertical.name +
                    "': PROJ found no geoid grid for it, so heights would not change. Install "
                    "the grid (proj-data), set PROJ_DATA to a directory that has it, or pass "
                    "geoid_grid=<path of a geoid GeoTIFF>");
    }
    return HeightConverter(std::move(impl));
}

std::optional<double> HeightConverter::undulation(double lon_deg, double lat_deg) const {
    if (impl_->grid) {
        return impl_->grid->undulation(lon_deg, lat_deg);
    }
    // H = h - N, so the converted height of h = 0 is -N.
    const std::optional<crs::CrsPoint> out =
        impl_->pipeline->forward(crs::CrsPoint{lon_deg, lat_deg, 0.0});
    if (!out || !std::isfinite(out->z)) {
        return std::nullopt;
    }
    return -out->z;
}

namespace {

/// Where to read a longitude / latitude from a coordinate in `plane_crs`.
struct GeographicPosition {
    bool direct = false;  ///< x, y already are lon, lat in degrees
    std::optional<crs::CrsTransform> to_geographic;

    std::optional<std::pair<double, double>> at(double x, double y, double z) const {
        if (direct) {
            return std::make_pair(x, y);
        }
        const std::optional<crs::CrsPoint> out = to_geographic->forward(crs::CrsPoint{x, y, z});
        if (!out) {
            return std::nullopt;
        }
        return std::make_pair(out->x, out->y);
    }
};

GeographicPosition position_source(const crs::CoordinateSystem& plane_crs, const char* task) {
    if (!plane_crs.is_set() || plane_crs.is_local()) {
        throw ValueError(std::string(task) +
                         ": converting heights needs a georeferenced CRS (the data is in the "
                         "local frame)");
    }
    const crs::CrsKind kind = plane_crs.kind();
    if (kind == crs::CrsKind::Geocentric || kind == crs::CrsKind::Vertical ||
        kind == crs::CrsKind::Compound) {
        throw ValueError(std::string(task) + ": converting heights needs a projected or "
                         "geographic CRS, not " + crs::crs_kind_name(kind));
    }
    GeographicPosition out;
    if (kind == crs::CrsKind::Geographic2D || kind == crs::CrsKind::Geographic3D) {
        out.direct = true;
    } else {
        out.to_geographic =
            crs::CrsTransform::create(plane_crs, crs::CoordinateSystem::from_epsg(4979));
    }
    return out;
}

}  // namespace

void convert_dem_heights(GeoRaster<float>& raster, const crs::CoordinateSystem& raster_crs,
                         float nodata, const HeightConverter& converter, const char* task) {
    const RasterGrid& grid = raster.grid;
    if (grid.width <= 0 || grid.height <= 0 || raster.data.empty()) {
        return;
    }
    const GeographicPosition source = position_source(raster_crs, task);

    // Lattice of nodes (pixel indices), strictly increasing, last = the final
    // pixel. A grid of up to 129 pixels per side gets a node at every pixel.
    const auto lattice = [](int size) {
        const int step = std::max(1, (size - 1 + 127) / 128);
        std::vector<int> nodes;
        for (int i = 0; i < size - 1; i += step) {
            nodes.push_back(i);
        }
        nodes.push_back(size - 1);
        return nodes;
    };
    const std::vector<int> cols = lattice(grid.width);
    const std::vector<int> rows = lattice(grid.height);

    std::vector<std::optional<double>> node(cols.size() * rows.size());
    for (std::size_t r = 0; r < rows.size(); ++r) {
        for (std::size_t c = 0; c < cols.size(); ++c) {
            const Eigen::Vector2d xy = grid.pixel_center(cols[c], rows[r]);
            const std::optional<std::pair<double, double>> lonlat =
                source.at(xy.x(), xy.y(), 0.0);
            if (lonlat) {
                node[r * cols.size() + c] = converter.undulation(lonlat->first, lonlat->second);
            }
        }
    }

    // Index of the lattice interval holding pixel `p`, and the fraction along it.
    const auto locate = [](const std::vector<int>& nodes, int p) {
        std::size_t i = static_cast<std::size_t>(
            std::upper_bound(nodes.begin(), nodes.end(), p) - nodes.begin());
        i = i == 0 ? 0 : i - 1;
        if (nodes.size() == 1) {
            return std::make_pair(std::size_t{0}, 0.0);
        }
        i = std::min(i, nodes.size() - 2);
        const double t = static_cast<double>(p - nodes[i]) /
                         static_cast<double>(nodes[i + 1] - nodes[i]);
        return std::make_pair(i, t);
    };

    const std::size_t stride_c = cols.size();
    for (int row = 0; row < grid.height; ++row) {
        const auto [ri, ty] = locate(rows, row);
        const std::size_t ri1 = rows.size() == 1 ? ri : ri + 1;
        for (int col = 0; col < grid.width; ++col) {
            float& value = raster.at(col, row);
            if (!std::isfinite(value) || value == nodata) {
                continue;
            }
            const auto [ci, tx] = locate(cols, col);
            const std::size_t ci1 = cols.size() == 1 ? ci : ci + 1;
            const std::optional<double>& n00 = node[ri * stride_c + ci];
            const std::optional<double>& n10 = node[ri * stride_c + ci1];
            const std::optional<double>& n01 = node[ri1 * stride_c + ci];
            const std::optional<double>& n11 = node[ri1 * stride_c + ci1];
            if (!n00 || !n10 || !n01 || !n11) {
                const Eigen::Vector2d xy = grid.pixel_center(col, row);
                throw Error(std::string(task) + ": the geoid model '" +
                            converter.vertical().name + "' does not cover the DEM cell at (" +
                            std::to_string(xy.x()) + ", " + std::to_string(xy.y()) +
                            "); no height was converted");
            }
            const double top = *n00 * (1.0 - tx) + *n10 * tx;
            const double bottom = *n01 * (1.0 - tx) + *n11 * tx;
            const double n = top * (1.0 - ty) + bottom * ty;
            value = static_cast<float>(static_cast<double>(value) - n);
        }
    }
}

struct PointHeightConverter::Impl {
    GeographicPosition source;
    HeightConverter converter;
    std::string task;
};

PointHeightConverter::PointHeightConverter(const crs::CoordinateSystem& plane_crs,
                                           HeightConverter converter, const char* task)
    : impl_(new Impl{position_source(plane_crs, task), std::move(converter), task}) {}

PointHeightConverter::~PointHeightConverter() = default;
PointHeightConverter::PointHeightConverter(PointHeightConverter&&) noexcept = default;
PointHeightConverter& PointHeightConverter::operator=(PointHeightConverter&&) noexcept = default;

const HeightConverter& PointHeightConverter::converter() const { return impl_->converter; }

Eigen::Vector3d PointHeightConverter::operator()(const Eigen::Vector3d& p) const {
    const std::optional<std::pair<double, double>> lonlat = impl_->source.at(p.x(), p.y(), p.z());
    const std::optional<double> n =
        lonlat ? impl_->converter.undulation(lonlat->first, lonlat->second) : std::nullopt;
    if (!n) {
        throw Error(impl_->task + ": the geoid model '" + impl_->converter.vertical().name +
                    "' does not cover the point (" + std::to_string(p.x()) + ", " +
                    std::to_string(p.y()) + "); no height was converted");
    }
    return Eigen::Vector3d(p.x(), p.y(), p.z() - *n);
}

#else  // !ALPHASHAPE_USE_PROJ

HeightConverter HeightConverter::create(const HeightConversionRequest& request,
                                        const char* task) {
    static_cast<void>(request);
    throw Error(std::string(task) +
                ": converting heights needs a build with PROJ (ALPHASHAPE_USE_PROJ=ON)");
}

std::optional<double> HeightConverter::undulation(double lon_deg, double lat_deg) const {
    static_cast<void>(lon_deg);
    static_cast<void>(lat_deg);
    return std::nullopt;
}

#endif  // ALPHASHAPE_USE_PROJ

}  // namespace alphashape::elevation
