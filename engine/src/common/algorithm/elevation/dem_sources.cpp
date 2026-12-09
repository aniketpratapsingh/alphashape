#include "common/algorithm/elevation/dem_sources.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <sstream>

#include "base/utils/error.hpp"

namespace alphashape::elevation {

std::vector<PointClass> parse_class_names(const std::vector<std::string>& names) {
    std::vector<PointClass> out;
    for (const std::string& name : names) {
        const std::optional<PointClass> parsed = parse_point_class(name);
        if (!parsed.has_value()) {
            std::ostringstream valid;
            for (std::size_t i = 0; i < kPointClassCount; ++i) {
                valid << (i == 0 ? "" : ", ") << to_string(static_cast<PointClass>(i));
            }
            throw ValueError("BuildDem: unknown point class \"" + name +
                             "\"; valid classes are " + valid.str());
        }
        if (std::find(out.begin(), out.end(), *parsed) == out.end()) {
            out.push_back(*parsed);
        }
    }
    return out;
}

std::vector<std::uint8_t> class_keep_mask(const PointCloud& cloud,
                                          const std::vector<PointClass>& classes) {
    std::vector<std::uint8_t> keep(cloud.points.size(), std::uint8_t{1});
    if (classes.empty()) {
        return keep;
    }
    std::array<bool, 256> wanted{};
    for (const PointClass c : classes) {
        wanted[class_index(c)] = true;
    }
    const bool has_classes = cloud.classes.size() == cloud.points.size();
    for (std::size_t i = 0; i < keep.size(); ++i) {
        const std::uint8_t value = has_classes ? cloud.classes[i] : class_index(PointClass::Created);
        keep[i] = wanted[value] ? std::uint8_t{1} : std::uint8_t{0};
    }
    return keep;
}

PlaneRect region_rect(double cx, double cy, double sx, double sy) {
    if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(sx) || !std::isfinite(sy)) {
        throw ValueError("BuildDem: region values must be finite numbers");
    }
    if (!(sx > 0.0) || !(sy > 0.0)) {
        throw ValueError("BuildDem: region sizes (sx, sy) must be > 0");
    }
    PlaneRect rect;
    rect.min = Eigen::Vector2d(cx - 0.5 * sx, cy - 0.5 * sy);
    rect.max = Eigen::Vector2d(cx + 0.5 * sx, cy + 0.5 * sy);
    return rect;
}

std::optional<PlaneRect> parse_region(const std::string& text) {
    std::string cleaned = text;
    std::replace(cleaned.begin(), cleaned.end(), ',', ' ');
    std::istringstream in(cleaned);
    std::vector<double> values;
    std::string token;
    while (in >> token) {
        std::size_t used = 0;
        double value = 0.0;
        try {
            value = std::stod(token, &used);
        } catch (const std::exception&) {
            used = 0;
        }
        if (used != token.size()) {
            throw ValueError("BuildDem: region must be four numbers \"cx,cy,sx,sy\" (got \"" +
                             text + "\")");
        }
        values.push_back(value);
    }
    if (values.empty()) {
        return std::nullopt;
    }
    if (values.size() != 4) {
        throw ValueError("BuildDem: region must be four numbers \"cx,cy,sx,sy\" (got \"" + text +
                         "\")");
    }
    return region_rect(values[0], values[1], values[2], values[3]);
}

PlaneRect rings_bounds(const std::vector<Ring>& rings) {
    PlaneRect rect;
    bool any = false;
    for (const Ring& ring : rings) {
        if (ring.size() < 3) {
            continue;
        }
        for (const Eigen::Vector2d& p : ring) {
            if (!any) {
                rect.min = p;
                rect.max = p;
                any = true;
            } else {
                rect.min = rect.min.cwiseMin(p);
                rect.max = rect.max.cwiseMax(p);
            }
        }
    }
    if (!any) {
        throw ValueError("BuildDem: the boundary has no polygon with at least three vertices");
    }
    return rect;
}

std::optional<PlaneRect> intersect(const PlaneRect& a, const PlaneRect& b) {
    PlaneRect out;
    out.min = a.min.cwiseMax(b.min);
    out.max = a.max.cwiseMin(b.max);
    if (out.min.x() > out.max.x() || out.min.y() > out.max.y()) {
        return std::nullopt;
    }
    return out;
}

std::vector<std::uint8_t> rasterise_rings_even_odd(const RasterGrid& grid,
                                                   const std::vector<Ring>& rings) {
    const std::size_t width = static_cast<std::size_t>(std::max(grid.width, 0));
    std::vector<std::uint8_t> mask(width * static_cast<std::size_t>(std::max(grid.height, 0)),
                                   std::uint8_t{0});
    std::vector<double> crossings;
    for (int row = 0; row < grid.height; ++row) {
        const double y = grid.pixel_center(0, row).y();
        crossings.clear();
        for (const Ring& ring : rings) {
            const std::size_t n = ring.size();
            if (n < 3) {
                continue;
            }
            for (std::size_t i = 0; i < n; ++i) {
                const Eigen::Vector2d& a = ring[i];
                const Eigen::Vector2d& b = ring[(i + 1) % n];
                // Half-open in y so a vertex exactly on the scanline counts once.
                if ((a.y() <= y) == (b.y() <= y)) {
                    continue;
                }
                const double t = (y - a.y()) / (b.y() - a.y());
                crossings.push_back(a.x() + t * (b.x() - a.x()));
            }
        }
        std::sort(crossings.begin(), crossings.end());
        for (std::size_t k = 0; k + 1 < crossings.size(); k += 2) {
            // Cell centres with x in [x0, x1).
            const double c0 = std::ceil((crossings[k] - grid.origin_x) / grid.pixel_size_x - 0.5);
            const double c1 =
                std::ceil((crossings[k + 1] - grid.origin_x) / grid.pixel_size_x - 0.5);
            const int first = static_cast<int>(std::max(0.0, std::min(c0, static_cast<double>(grid.width))));
            const int last = static_cast<int>(std::max(0.0, std::min(c1, static_cast<double>(grid.width))));
            for (int col = first; col < last; ++col) {
                mask[static_cast<std::size_t>(row) * width + static_cast<std::size_t>(col)] = 1;
            }
        }
    }
    return mask;
}

std::vector<std::uint8_t> rasterise_rect(const RasterGrid& grid, const PlaneRect& rect) {
    const std::size_t width = static_cast<std::size_t>(std::max(grid.width, 0));
    std::vector<std::uint8_t> mask(width * static_cast<std::size_t>(std::max(grid.height, 0)),
                                   std::uint8_t{0});
    for (int row = 0; row < grid.height; ++row) {
        for (int col = 0; col < grid.width; ++col) {
            if (rect.contains(grid.pixel_center(col, row))) {
                mask[static_cast<std::size_t>(row) * width + static_cast<std::size_t>(col)] = 1;
            }
        }
    }
    return mask;
}

}  // namespace alphashape::elevation
