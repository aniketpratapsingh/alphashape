#include "common/algorithm/raster/prescription.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"
#include "common/algorithm/elevation/contours.hpp"

namespace alphashape {
namespace {

bool valid_index(float v) { return std::isfinite(v); }

/// The quantile thresholds that split the valid values into `zones` groups of
/// roughly equal population. Returns zones - 1 ascending breaks.
std::vector<double> quantile_breaks(std::vector<float> values, int zones) {
    std::sort(values.begin(), values.end());
    std::vector<double> breaks;
    const std::size_t n = values.size();
    for (int k = 1; k < zones; ++k) {
        const double pos = static_cast<double>(k) / static_cast<double>(zones) *
                           static_cast<double>(n);
        std::size_t idx = static_cast<std::size_t>(std::floor(pos));
        if (idx >= n) {
            idx = n - 1;
        }
        breaks.push_back(static_cast<double>(values[idx]));
    }
    return breaks;
}

/// The 1-based zone of `value` given ascending `breaks`.
int zone_of(double value, const std::vector<double>& breaks) {
    int zone = 1;
    for (const double b : breaks) {
        if (value > b) {
            ++zone;
        } else {
            break;
        }
    }
    return zone;
}

// --- marching squares on a binary mask -----------------------------------

enum Edge { kTop = 0, kRight = 1, kBottom = 2, kLeft = 3 };

struct Seg {
    Edge a;
    Edge b;
};

/// The boundary segments of one cell for the corner mask (tl=1, tr=2, br=4,
/// bl=8). A saddle (mask 5 or 10) joins the "inside" corners through the
/// centre, which is inside when at least three corners are.
int cell_segments(int mask, Seg out[2]) {
    switch (mask) {
        case 1: case 14: out[0] = {kLeft, kTop}; return 1;
        case 2: case 13: out[0] = {kTop, kRight}; return 1;
        case 4: case 11: out[0] = {kRight, kBottom}; return 1;
        case 8: case 7: out[0] = {kBottom, kLeft}; return 1;
        case 3: case 12: out[0] = {kLeft, kRight}; return 1;
        case 6: case 9: out[0] = {kTop, kBottom}; return 1;
        case 5:
            out[0] = {kTop, kRight};
            out[1] = {kBottom, kLeft};
            return 2;
        case 10:
            out[0] = {kLeft, kTop};
            out[1] = {kRight, kBottom};
            return 2;
        default: return 0;
    }
}

/// Traces the closed rings of a binary mask. Vertices are pixel-centre
/// coordinates in the raster's CRS. The mask is padded by one cell of "outside"
/// on every side, so a zone that touches the raster border still closes.
std::vector<std::vector<Eigen::Vector3d>> mask_rings(const std::vector<char>& mask,
                                                     const RasterGrid& grid) {
    const int w = grid.width;
    const int h = grid.height;
    // Padded node lattice: node (c, r) in the padded frame maps to raster cell
    // (c - 1, r - 1); the padded frame is (w + 2) x (h + 2) nodes.
    const int pw = w + 2;
    const auto inside = [&mask, w, h](int c, int r) {
        if (c < 0 || r < 0 || c >= w || r >= h) {
            return false;
        }
        return mask[static_cast<std::size_t>(r) * static_cast<std::size_t>(w) +
                    static_cast<std::size_t>(c)] != 0;
    };
    // Edge ids in the padded frame: a horizontal edge joins (c,r)-(c+1,r); a
    // vertical edge joins (c,r)-(c,r+1); both numbered from the node (c,r).
    const auto horizontal = [pw](int c, int r) {
        return 2 * (static_cast<std::int64_t>(r) * pw + c);
    };
    const auto vertical = [pw](int c, int r) {
        return 2 * (static_cast<std::int64_t>(r) * pw + c) + 1;
    };
    const auto edge_id = [&](Edge e, int c, int r) {
        switch (e) {
            case kTop: return horizontal(c, r);
            case kBottom: return horizontal(c, r + 1);
            case kLeft: return vertical(c, r);
            case kRight: return vertical(c + 1, r);
        }
        return horizontal(c, r);
    };
    // The node an edge starts from, and the node it ends at, in the padded
    // frame.
    const auto edge_nodes = [&](std::int64_t id, int& c0, int& r0, int& c1, int& r1) {
        const std::int64_t node = id / 2;
        const bool is_vertical = (id % 2) != 0;
        c0 = static_cast<int>(node % pw);
        r0 = static_cast<int>(node / pw);
        c1 = c0 + (is_vertical ? 0 : 1);
        r1 = r0 + (is_vertical ? 1 : 0);
    };

    std::map<std::int64_t, std::vector<std::int64_t>> adjacency;
    for (int r = -1; r < h; ++r) {
        for (int c = -1; c < w; ++c) {
            int mask_bits = 0;
            if (inside(c, r)) mask_bits |= 1;
            if (inside(c + 1, r)) mask_bits |= 2;
            if (inside(c + 1, r + 1)) mask_bits |= 4;
            if (inside(c, r + 1)) mask_bits |= 8;
            Seg segs[2];
            const int count = cell_segments(mask_bits, segs);
            for (int s = 0; s < count; ++s) {
                const std::int64_t a = edge_id(segs[s].a, c + 1, r + 1);
                const std::int64_t b = edge_id(segs[s].b, c + 1, r + 1);
                adjacency[a].push_back(b);
                adjacency[b].push_back(a);
            }
        }
    }

    std::vector<std::vector<Eigen::Vector3d>> rings;
    std::map<std::int64_t, bool> used;
    for (const auto& entry : adjacency) {
        const std::int64_t start = entry.first;
        if (used[start]) {
            continue;
        }
        std::vector<std::int64_t> chain;
        std::int64_t current = start;
        std::int64_t previous = -1;
        while (true) {
            used[current] = true;
            chain.push_back(current);
            std::int64_t next = -1;
            for (const std::int64_t candidate : adjacency[current]) {
                if (candidate != previous && !used[candidate]) {
                    next = candidate;
                    break;
                }
            }
            if (next < 0) {
                break;
            }
            previous = current;
            current = next;
            if (current == start) {
                break;
            }
        }
        if (chain.size() < 3) {
            continue;
        }
        std::vector<Eigen::Vector3d> ring;
        ring.reserve(chain.size());
        for (const std::int64_t id : chain) {
            int c0 = 0;
            int r0 = 0;
            int c1 = 0;
            int r1 = 0;
            edge_nodes(id, c0, r0, c1, r1);
            // Padded node (c, r) sits at the corner of raster cell (c-1, r-1);
            // its world position is the cell corner, which is the pixel centre
            // of the padded frame shifted by half a cell.
            const Eigen::Vector2d p0(grid.origin_x + (static_cast<double>(c0) - 1.0) * grid.pixel_size_x,
                                     grid.origin_y - (static_cast<double>(r0) - 1.0) * grid.pixel_size_y);
            const Eigen::Vector2d p1(grid.origin_x + (static_cast<double>(c1) - 1.0) * grid.pixel_size_x,
                                     grid.origin_y - (static_cast<double>(r1) - 1.0) * grid.pixel_size_y);
            const Eigen::Vector2d mid = 0.5 * (p0 + p1);
            ring.emplace_back(mid.x(), mid.y(), 0.0);
        }
        rings.push_back(std::move(ring));
    }
    return rings;
}

}  // namespace

PrescriptionResult build_prescription(const GeoRaster<float>& index,
                                      const PrescriptionOptions& options) {
    if (index.channels != 1 || index.grid.width <= 0 || index.grid.height <= 0 ||
        index.data.size() != static_cast<std::size_t>(index.grid.width) *
                                  static_cast<std::size_t>(index.grid.height)) {
        throw ValueError("prescription: the index raster is empty or inconsistent");
    }
    if (!(options.simplify_tolerance >= 0.0) || !std::isfinite(options.simplify_tolerance)) {
        throw ValueError("prescription: the simplification tolerance must be finite and >= 0");
    }
    std::vector<double> breaks = options.breaks;
    if (breaks.empty()) {
        if (options.zones < 2) {
            throw ValueError("prescription: zones must be at least 2");
        }
        std::vector<float> values;
        values.reserve(index.data.size());
        for (const float v : index.data) {
            if (valid_index(v)) {
                values.push_back(v);
            }
        }
        if (values.empty()) {
            throw ValueError("prescription: the index raster has no valid cells");
        }
        breaks = quantile_breaks(std::move(values), options.zones);
    } else {
        for (std::size_t i = 1; i < breaks.size(); ++i) {
            if (!(breaks[i] > breaks[i - 1])) {
                throw ValueError("prescription: breaks must be strictly ascending");
            }
        }
    }
    const int zone_count = static_cast<int>(breaks.size()) + 1;

    PrescriptionResult result;
    result.zone_raster.grid = index.grid;
    result.zone_raster.channels = 1;
    result.zone_raster.data.assign(index.data.size(),
                                   std::numeric_limits<float>::quiet_NaN());

    std::vector<double> sum(static_cast<std::size_t>(zone_count) + 1U, 0.0);
    std::vector<double> lo(static_cast<std::size_t>(zone_count) + 1U,
                           std::numeric_limits<double>::infinity());
    std::vector<double> hi(static_cast<std::size_t>(zone_count) + 1U,
                           -std::numeric_limits<double>::infinity());
    std::vector<std::size_t> count(static_cast<std::size_t>(zone_count) + 1U, 0U);
    for (std::size_t i = 0; i < index.data.size(); ++i) {
        const float v = index.data[i];
        if (!valid_index(v)) {
            continue;
        }
        const int zone = zone_of(static_cast<double>(v), breaks);
        result.zone_raster.data[i] = static_cast<float>(zone);
        const std::size_t z = static_cast<std::size_t>(zone);
        sum[z] += static_cast<double>(v);
        lo[z] = std::min(lo[z], static_cast<double>(v));
        hi[z] = std::max(hi[z], static_cast<double>(v));
        ++count[z];
    }

    for (int zone = 1; zone <= zone_count; ++zone) {
        const std::size_t z = static_cast<std::size_t>(zone);
        if (count[z] == 0) {
            continue;
        }
        PrescriptionZone summary;
        summary.zone = zone;
        summary.min_index = lo[z];
        summary.max_index = hi[z];
        summary.mean_index = sum[z] / static_cast<double>(count[z]);
        summary.cells = count[z];
        result.zones.push_back(summary);
    }

    // Trace each zone's outline.
    const int w = index.grid.width;
    const int h = index.grid.height;
    for (const PrescriptionZone& summary : result.zones) {
        std::vector<char> mask(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), 0);
        for (std::size_t i = 0; i < result.zone_raster.data.size(); ++i) {
            const float v = result.zone_raster.data[i];
            if (std::isfinite(v) && static_cast<int>(v) == summary.zone) {
                mask[i] = 1;
            }
        }
        const std::vector<std::vector<Eigen::Vector3d>> rings = mask_rings(mask, index.grid);
        for (const std::vector<Eigen::Vector3d>& ring : rings) {
            std::vector<Eigen::Vector3d> simplified =
                elevation::simplify_polyline(ring, options.simplify_tolerance);
            if (simplified.size() < 3) {
                continue;
            }
            Shape shape;
            shape.type = ShapeType::Polygon;
            shape.layer = kPrescriptionLayer;
            shape.label = "zone " + std::to_string(summary.zone);
            shape.vertices = std::move(simplified);
            shape.attributes["zone"] = std::to_string(summary.zone);
            char buffer[40];
            std::snprintf(buffer, sizeof(buffer), "%.6g", summary.mean_index);
            shape.attributes["mean_index"] = buffer;
            result.polygons.push_back(std::move(shape));
        }
    }
    return result;
}

}  // namespace alphashape
