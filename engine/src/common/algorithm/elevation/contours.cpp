#include "common/algorithm/elevation/contours.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"

namespace alphashape::elevation {
namespace {

constexpr std::int64_t kMaxLevels = 100000;

enum Edge { kTop = 0, kRight = 1, kBottom = 2, kLeft = 3 };

struct Seg {
    Edge a;
    Edge b;
};

struct Cell {
    int count = 0;
    Seg seg[2] = {{kTop, kTop}, {kTop, kTop}};
};

/// The segments of one cell for the corner mask (tl=1, tr=2, br=4, bl=8) and,
/// for the two saddle masks, whether the above-corners are joined.
Cell cell_segments(int mask, bool centre_above) {
    Cell c;
    const auto one = [&c](Edge a, Edge b) {
        c.seg[0] = {a, b};
        c.count = 1;
    };
    const auto two = [&c](Edge a, Edge b, Edge d, Edge e) {
        c.seg[0] = {a, b};
        c.seg[1] = {d, e};
        c.count = 2;
    };
    switch (mask) {
        case 1: case 14: one(kLeft, kTop); break;
        case 2: case 13: one(kTop, kRight); break;
        case 4: case 11: one(kRight, kBottom); break;
        case 8: case 7: one(kBottom, kLeft); break;
        case 3: case 12: one(kLeft, kRight); break;
        case 6: case 9: one(kTop, kBottom); break;
        case 5:  // tl and br above
            if (centre_above) {
                two(kTop, kRight, kBottom, kLeft);  // the below corners tr and bl are cut off
            } else {
                two(kLeft, kTop, kRight, kBottom);  // the above corners tl and br are cut off
            }
            break;
        case 10:  // tr and bl above
            if (centre_above) {
                two(kLeft, kTop, kRight, kBottom);  // the below corners tl and br are cut off
            } else {
                two(kTop, kRight, kBottom, kLeft);  // the above corners tr and bl are cut off
            }
            break;
        default: break;
    }
    return c;
}

struct Adjacency {
    std::int64_t next[2] = {-1, -1};
    int degree = 0;
    bool visited = false;
};

}  // namespace

std::vector<Eigen::Vector3d> simplify_polyline(const std::vector<Eigen::Vector3d>& line,
                                               double tolerance) {
    if (line.size() < 3 || !(tolerance > 0.0)) {
        return line;
    }
    std::vector<char> keep(line.size(), 0);
    keep.front() = 1;
    keep.back() = 1;
    std::vector<std::pair<std::size_t, std::size_t>> stack;
    stack.emplace_back(0, line.size() - 1);
    while (!stack.empty()) {
        const auto [first, last] = stack.back();
        stack.pop_back();
        if (last <= first + 1) {
            continue;
        }
        const Eigen::Vector2d a = line[first].head<2>();
        const Eigen::Vector2d b = line[last].head<2>();
        const Eigen::Vector2d ab = b - a;
        const double len2 = ab.squaredNorm();
        double worst = -1.0;
        std::size_t worst_index = first;
        for (std::size_t i = first + 1; i < last; ++i) {
            const Eigen::Vector2d p = line[i].head<2>();
            double d = 0.0;
            if (len2 <= 0.0) {
                d = (p - a).norm();
            } else {
                const double t = std::clamp((p - a).dot(ab) / len2, 0.0, 1.0);
                d = (p - (a + t * ab)).norm();
            }
            if (d > worst) {
                worst = d;
                worst_index = i;
            }
        }
        if (worst > tolerance) {
            keep[worst_index] = 1;
            stack.emplace_back(first, worst_index);
            stack.emplace_back(worst_index, last);
        }
    }
    std::vector<Eigen::Vector3d> out;
    for (std::size_t i = 0; i < line.size(); ++i) {
        if (keep[i] != 0) {
            out.push_back(line[i]);
        }
    }
    return out;
}

ShapeLayer build_contours(const GeoRaster<float>& dem, const ContourOptions& options) {
    if (!(options.interval > 0.0) || !std::isfinite(options.interval) ||
        !std::isfinite(options.base)) {
        throw ValueError("contours: interval must be a finite value > 0");
    }
    if (!(options.simplify_tolerance >= 0.0) || !std::isfinite(options.simplify_tolerance)) {
        throw ValueError("contours: the simplification tolerance must be a finite value >= 0");
    }
    const RasterGrid& g = dem.grid;
    if (dem.channels != 1 || g.width <= 0 || g.height <= 0 ||
        dem.data.size() != static_cast<std::size_t>(g.width) * static_cast<std::size_t>(g.height)) {
        throw ValueError("contours: the elevation raster is empty or inconsistent");
    }
    const int w = g.width;
    const int h = g.height;
    const auto value = [&dem, w](int c, int r) {
        return dem.data[static_cast<std::size_t>(r) * static_cast<std::size_t>(w) +
                        static_cast<std::size_t>(c)];
    };
    const auto valid = [&options](float v) { return std::isfinite(v) && v != options.nodata; };

    double vmin = std::numeric_limits<double>::infinity();
    double vmax = -std::numeric_limits<double>::infinity();
    for (const float v : dem.data) {
        if (valid(v)) {
            vmin = std::min(vmin, static_cast<double>(v));
            vmax = std::max(vmax, static_cast<double>(v));
        }
    }
    ShapeLayer layer;
    if (!(vmin <= vmax) || w < 2 || h < 2) {
        return layer;
    }
    const double k_lo = std::ceil((vmin - options.base) / options.interval);
    const double k_hi = std::floor((vmax - options.base) / options.interval);
    if (k_hi - k_lo + 1.0 > static_cast<double>(kMaxLevels)) {
        throw ValueError("contours: the interval would produce more than 100000 levels");
    }

    // Edge ids: a horizontal edge joins (c,r)-(c+1,r), a vertical edge joins
    // (c,r)-(c,r+1); both are numbered from the node (c,r).
    const auto horizontal = [w](int c, int r) {
        return 2 * (static_cast<std::int64_t>(r) * w + c);
    };
    const auto vertical = [w](int c, int r) {
        return 2 * (static_cast<std::int64_t>(r) * w + c) + 1;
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

    for (std::int64_t k = static_cast<std::int64_t>(k_lo); k <= static_cast<std::int64_t>(k_hi);
         ++k) {
        const double level = options.base + static_cast<double>(k) * options.interval;
        std::vector<std::pair<std::int64_t, std::int64_t>> segments;
        for (int r = 0; r + 1 < h; ++r) {
            for (int c = 0; c + 1 < w; ++c) {
                const float tl = value(c, r);
                const float tr = value(c + 1, r);
                const float br = value(c + 1, r + 1);
                const float bl = value(c, r + 1);
                if (!valid(tl) || !valid(tr) || !valid(br) || !valid(bl)) {
                    continue;
                }
                const int mask = (static_cast<double>(tl) >= level ? 1 : 0) |
                                 (static_cast<double>(tr) >= level ? 2 : 0) |
                                 (static_cast<double>(br) >= level ? 4 : 0) |
                                 (static_cast<double>(bl) >= level ? 8 : 0);
                if (mask == 0 || mask == 15) {
                    continue;
                }
                const double mean = (static_cast<double>(tl) + static_cast<double>(tr) +
                                     static_cast<double>(br) + static_cast<double>(bl)) /
                                    4.0;
                const Cell cell = cell_segments(mask, mean >= level);
                for (int s = 0; s < cell.count; ++s) {
                    segments.emplace_back(edge_id(cell.seg[s].a, c, r),
                                          edge_id(cell.seg[s].b, c, r));
                }
            }
        }
        if (segments.empty()) {
            continue;
        }

        std::unordered_map<std::int64_t, Adjacency> graph;
        graph.reserve(segments.size() * 2);
        const auto link = [&graph](std::int64_t from, std::int64_t to) {
            Adjacency& adj = graph[from];
            if (adj.degree < 2) {
                adj.next[adj.degree++] = to;
            }
        };
        for (const auto& seg : segments) {
            link(seg.first, seg.second);
            link(seg.second, seg.first);
        }

        // The crossing point of an edge at this level.
        const auto point = [&](std::int64_t id) {
            const bool vert = (id & 1) != 0;
            const std::int64_t node = id >> 1;
            const int c = static_cast<int>(node % w);
            const int r = static_cast<int>(node / w);
            const int c2 = vert ? c : c + 1;
            const int r2 = vert ? r + 1 : r;
            const double a = static_cast<double>(value(c, r));
            const double b = static_cast<double>(value(c2, r2));
            const double t = b == a ? 0.5 : std::clamp((level - a) / (b - a), 0.0, 1.0);
            const double fc = static_cast<double>(c) + t * static_cast<double>(c2 - c);
            const double fr = static_cast<double>(r) + t * static_cast<double>(r2 - r);
            return Eigen::Vector3d(g.origin_x + (fc + 0.5) * g.pixel_size_x,
                                   g.origin_y - (fr + 0.5) * g.pixel_size_y, level);
        };

        const auto emit = [&](std::vector<Eigen::Vector3d> line, bool closed) {
            if (options.simplify_tolerance > 0.0) {
                if (closed) {
                    line.push_back(line.front());
                }
                line = simplify_polyline(line, options.simplify_tolerance);
                if (closed) {
                    line.pop_back();
                }
            }
            if (line.size() < (closed ? 3U : 2U)) {
                return;
            }
            Shape shape;
            shape.id = static_cast<std::int32_t>(layer.size());
            shape.type = ShapeType::Polyline;
            shape.closed = closed;
            shape.layer = kContourLayer;
            shape.vertices = std::move(line);
            char text[64];
            std::snprintf(text, sizeof(text), "%.10g", level);
            shape.attributes[kContourElevationAttribute] = text;
            shape.label = text;
            layer.push_back(std::move(shape));
        };

        const auto walk = [&](std::int64_t start) {
            std::vector<std::int64_t> chain;
            std::int64_t previous = -1;
            std::int64_t current = start;
            bool closed = false;
            for (;;) {
                Adjacency& adj = graph[current];
                adj.visited = true;
                chain.push_back(current);
                std::int64_t next = -1;
                for (int i = 0; i < adj.degree; ++i) {
                    const std::int64_t cand = adj.next[i];
                    if (cand == previous && !(adj.degree == 2 && adj.next[0] == adj.next[1])) {
                        continue;
                    }
                    next = cand;
                    break;
                }
                if (next < 0) {
                    break;
                }
                if (next == start) {
                    closed = chain.size() > 2;
                    break;
                }
                if (graph[next].visited) {
                    break;
                }
                previous = current;
                current = next;
            }
            std::vector<Eigen::Vector3d> line;
            line.reserve(chain.size());
            for (const std::int64_t id : chain) {
                line.push_back(point(id));
            }
            emit(std::move(line), closed);
        };

        // Open chains first (they start at a degree-1 edge), then the rings.
        for (const auto& seg : segments) {
            for (const std::int64_t id : {seg.first, seg.second}) {
                const Adjacency& adj = graph[id];
                if (adj.degree == 1 && !adj.visited) {
                    walk(id);
                }
            }
        }
        for (const auto& seg : segments) {
            if (!graph[seg.first].visited) {
                walk(seg.first);
            }
        }
    }
    return layer;
}

void write_contours_geojson(const std::string& path, const ShapeLayer& layer, int epsg) {
    std::ofstream out(path, std::ios::trunc);
    if (!out) {
        throw ProjectIOError("cannot open '" + path + "' for writing");
    }
    char text[96];
    out << "{\n  \"type\": \"FeatureCollection\",\n";
    if (epsg != 0) {
        out << "  \"crs\": {\"type\": \"name\", \"properties\": {\"name\": \"urn:ogc:def:crs:EPSG::"
            << epsg << "\"}},\n";
    }
    out << "  \"features\": [\n";
    for (std::size_t i = 0; i < layer.size(); ++i) {
        const Shape& shape = layer[i];
        const auto elevation = shape.attributes.find(kContourElevationAttribute);
        out << "    {\"type\": \"Feature\", \"properties\": {\"elevation\": "
            << (elevation != shape.attributes.end() ? elevation->second : std::string("0"))
            << "}, \"geometry\": {\"type\": \"LineString\", \"coordinates\": [";
        const std::size_t n = shape.vertices.size() + (shape.closed ? 1U : 0U);
        for (std::size_t v = 0; v < n; ++v) {
            const Eigen::Vector3d& p = shape.vertices[v % shape.vertices.size()];
            std::snprintf(text, sizeof(text), "[%.12g, %.12g, %.10g]", p.x(), p.y(), p.z());
            out << (v > 0 ? ", " : "") << text;
        }
        out << "]}}" << (i + 1 < layer.size() ? "," : "") << "\n";
    }
    out << "  ]\n}\n";
    out.close();
    if (!out) {
        throw ProjectIOError("cannot write '" + path + "'");
    }
}

}  // namespace alphashape::elevation
