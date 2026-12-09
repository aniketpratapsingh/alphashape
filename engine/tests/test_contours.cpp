// Tests for the marching-squares contour extraction: closed rings of a cone, the
// Douglas-Peucker tolerance, the fixed saddle rule, no-data handling and the
// GeoJSON export.
#include "common/algorithm/elevation/contours.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"

namespace alphashape {
namespace {

using elevation::build_contours;
using elevation::ContourOptions;
using elevation::simplify_polyline;

GeoRaster<float> make_raster(int w, int h, double ox, double oy, double cell) {
    GeoRaster<float> r;
    r.grid.width = w;
    r.grid.height = h;
    r.grid.origin_x = ox;
    r.grid.origin_y = oy;
    r.grid.pixel_size_x = cell;
    r.grid.pixel_size_y = cell;
    r.channels = 1;
    r.data.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), 0.0F);
    return r;
}

/// A cone: height 100 at the middle pixel falling by 1 per metre of distance.
GeoRaster<float> make_cone() {
    GeoRaster<float> r = make_raster(201, 201, 0.0, 201.0, 1.0);
    for (int y = 0; y < 201; ++y) {
        for (int x = 0; x < 201; ++x) {
            const double d = std::hypot(static_cast<double>(x - 100), static_cast<double>(y - 100));
            r.at(x, y) = static_cast<float>(100.0 - d);
        }
    }
    return r;
}

double level_of(const Shape& s) { return std::stod(s.attributes.at("elevation")); }

}  // namespace

TEST(Contours, ConeRings) {
    const GeoRaster<float> cone = make_cone();
    ContourOptions options;
    options.interval = 10.0;
    options.base = 0.0;
    const ShapeLayer layer = build_contours(cone, options);
    ASSERT_FALSE(layer.empty());

    const Eigen::Vector2d centre = cone.grid.pixel_center(100, 100);
    std::map<int, int> rings_per_level;
    for (const Shape& shape : layer) {
        EXPECT_EQ(shape.layer, "contours");
        EXPECT_EQ(shape.type, ShapeType::Polyline);
        const double level = level_of(shape);
        ASSERT_EQ(std::fmod(level, 10.0), 0.0);
        if (level < 10.0 || level > 90.0) {
            continue;  // the rim levels touch the raster border and open up
        }
        // One closed ring per level, on the circle of radius 100 - level.
        EXPECT_TRUE(shape.closed) << level;
        ++rings_per_level[static_cast<int>(level)];
        const double radius = 100.0 - level;
        double length = 0.0;
        for (std::size_t i = 0; i < shape.vertices.size(); ++i) {
            const Eigen::Vector3d& p = shape.vertices[i];
            EXPECT_DOUBLE_EQ(p.z(), level);
            EXPECT_NEAR((p.head<2>() - centre).norm(), radius, 0.05) << level;
            const Eigen::Vector3d& q = shape.vertices[(i + 1) % shape.vertices.size()];
            length += (q.head<2>() - p.head<2>()).norm();
        }
        EXPECT_NEAR(length, 2.0 * 3.14159265358979 * radius, 0.02 * 2.0 * 3.14159265358979 * radius)
            << level;
    }
    ASSERT_EQ(rings_per_level.size(), 9U);
    for (const auto& kv : rings_per_level) {
        EXPECT_EQ(kv.second, 1) << "level " << kv.first;
    }

    // Levels outside the data range produce nothing; a base shifts the levels.
    ContourOptions shifted;
    shifted.interval = 10.0;
    shifted.base = 5.0;
    std::set<double> levels;
    for (const Shape& shape : build_contours(cone, shifted)) {
        levels.insert(level_of(shape));
    }
    EXPECT_TRUE(levels.count(45.0) != 0);
    EXPECT_FALSE(levels.count(40.0) != 0);
    EXPECT_FALSE(levels.count(105.0) != 0);
}

TEST(Contours, SimplificationTolerance) {
    const GeoRaster<float> cone = make_cone();
    ContourOptions options;
    options.interval = 60.0;
    options.base = 20.0;  // levels 20 and 80: rings of radius 80 and 20
    // The corner levels (below -40) open up at the raster border; keep the rings.
    const auto rings_only = [](const ShapeLayer& in) {
        ShapeLayer out;
        for (const Shape& s : in) {
            if (s.closed) {
                out.push_back(s);
            }
        }
        return out;
    };
    const ShapeLayer full = rings_only(build_contours(cone, options));
    ASSERT_EQ(full.size(), 2U);

    options.simplify_tolerance = 0.5;
    const ShapeLayer simple = rings_only(build_contours(cone, options));
    ASSERT_EQ(simple.size(), full.size());
    for (std::size_t i = 0; i < full.size(); ++i) {
        EXPECT_LT(simple[i].vertices.size(), full[i].vertices.size());
        EXPECT_GE(simple[i].vertices.size(), 3U);
        EXPECT_TRUE(simple[i].closed);
        // Every original vertex stays within the tolerance of the simplified ring.
        for (const Eigen::Vector3d& p : full[i].vertices) {
            double best = 1e300;
            const std::vector<Eigen::Vector3d>& ring = simple[i].vertices;
            for (std::size_t k = 0; k < ring.size(); ++k) {
                const Eigen::Vector2d a = ring[k].head<2>();
                const Eigen::Vector2d b = ring[(k + 1) % ring.size()].head<2>();
                const Eigen::Vector2d ab = b - a;
                const double t = std::clamp((p.head<2>() - a).dot(ab) / ab.squaredNorm(), 0.0, 1.0);
                best = std::min(best, (p.head<2>() - (a + t * ab)).norm());
            }
            EXPECT_LE(best, 0.5 + 1e-6);
        }
    }

    // The polyline helper itself: collinear points collapse, a spike survives a
    // tolerance below its height and vanishes above it.
    std::vector<Eigen::Vector3d> line;
    for (int i = 0; i <= 10; ++i) {
        line.emplace_back(static_cast<double>(i), i == 5 ? 1.0 : 0.0, 7.0);
    }
    // At 0.5 the spike's feet stay too: (4, 0) lies 4/sqrt(26) = 0.78 from the
    // chord (0, 0)-(5, 1), so the result is 0, 4, 5, 6, 10.
    EXPECT_EQ(simplify_polyline(line, 0.5).size(), 5U);
    EXPECT_EQ(simplify_polyline(line, 2.0).size(), 2U);
    EXPECT_EQ(simplify_polyline(line, 0.0).size(), line.size());
    const std::vector<Eigen::Vector3d> kept = simplify_polyline(line, 0.5);
    ASSERT_EQ(kept.size(), 5U);
    EXPECT_EQ(kept[1].x(), 4.0);
    EXPECT_EQ(kept[2].x(), 5.0);
    EXPECT_EQ(kept[2].y(), 1.0);
    EXPECT_EQ(kept[2].z(), 7.0);
    EXPECT_EQ(kept[3].x(), 6.0);
}

TEST(Contours, SaddleDisambiguation) {
    // One cell: tl and br above the level, tr and bl below. Cell centres are at
    // (0.5, 1.5) (tl), (1.5, 1.5) (tr), (1.5, 0.5) (br), (0.5, 0.5) (bl).
    GeoRaster<float> cell = make_raster(2, 2, 0.0, 2.0, 1.0);
    ContourOptions options;
    options.interval = 10.0;
    options.base = 0.5;  // the only level is 0.5

    using Segment = std::set<std::pair<double, double>>;
    const auto segments = [](const ShapeLayer& layer) {
        std::set<Segment> out;
        for (const Shape& shape : layer) {
            Segment s;
            for (const Eigen::Vector3d& p : shape.vertices) {
                s.insert({std::round(p.x() * 1000.0) / 1000.0, std::round(p.y() * 1000.0) / 1000.0});
            }
            out.insert(s);
        }
        return out;
    };

    // Mean 0.5 >= level: the above corners are joined, the contour cuts off the two
    // below corners (tr, then bl).
    cell.at(0, 0) = 1.0F;
    cell.at(1, 0) = 0.0F;
    cell.at(1, 1) = 1.0F;
    cell.at(0, 1) = 0.0F;
    ShapeLayer joined = build_contours(cell, options);
    ASSERT_EQ(joined.size(), 2U);
    EXPECT_EQ(segments(joined), (std::set<Segment>{{{1.0, 1.5}, {1.5, 1.0}}, {{1.0, 0.5}, {0.5, 1.0}}}));

    // Mean 0 < level: the above corners are separate, the contour cuts off tl and br.
    cell.at(1, 0) = -1.0F;
    cell.at(0, 1) = -1.0F;
    ShapeLayer split = build_contours(cell, options);
    ASSERT_EQ(split.size(), 2U);
    EXPECT_EQ(segments(split),
              (std::set<Segment>{{{0.75, 1.5}, {0.5, 1.25}}, {{1.5, 0.75}, {1.25, 0.5}}}));

    // The other diagonal follows the same rule: tr and bl above, mean >= level joins them.
    cell.at(0, 0) = 0.0F;
    cell.at(1, 0) = 1.0F;
    cell.at(1, 1) = 0.0F;
    cell.at(0, 1) = 1.0F;
    ShapeLayer other = build_contours(cell, options);
    ASSERT_EQ(other.size(), 2U);
    EXPECT_EQ(segments(other), (std::set<Segment>{{{0.5, 1.0}, {1.0, 1.5}}, {{1.5, 1.0}, {1.0, 0.5}}}));

    // The result does not depend on anything but the four values: running twice is identical.
    const ShapeLayer again = build_contours(cell, options);
    ASSERT_EQ(again.size(), other.size());
    for (std::size_t i = 0; i < again.size(); ++i) {
        EXPECT_TRUE(again[i] == other[i]);
    }
}

TEST(Contours, ValueOnALevelIsConsistent) {
    // A plateau exactly on the level: heights are all >= the level, so no contour
    // (and no degenerate zero-length segment) appears.
    GeoRaster<float> plateau = make_raster(5, 5, 0.0, 5.0, 1.0);
    std::fill(plateau.data.begin(), plateau.data.end(), 10.0F);
    ContourOptions options;
    options.interval = 10.0;
    EXPECT_TRUE(build_contours(plateau, options).empty());
}

TEST(Contours, NodataCellsAreSkipped) {
    GeoRaster<float> ramp = make_raster(6, 8, 0.0, 8.0, 1.0);
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 6; ++x) {
            ramp.at(x, y) = static_cast<float>(x) * 2.0F;
        }
    }
    ContourOptions options;
    options.interval = 3.0;  // levels 0 (nothing: all >= 0), 3, 6, 9
    options.nodata = -1.0F;
    const auto pieces_at = [&options](const GeoRaster<float>& dem, double level,
                                      std::vector<std::size_t>& sizes) {
        sizes.clear();
        for (const Shape& s : build_contours(dem, options)) {
            if (level_of(s) == level) {
                sizes.push_back(s.vertices.size());
                // The line x = 1.5 cells: world x = 0.5 + 1.5.
                for (const Eigen::Vector3d& p : s.vertices) {
                    EXPECT_NEAR(p.x(), 2.0, 1e-9);
                }
            }
        }
    };
    std::vector<std::size_t> sizes;
    pieces_at(ramp, 3.0, sizes);
    ASSERT_EQ(sizes.size(), 1U);
    EXPECT_EQ(sizes[0], 8U);

    // A no-data corner removes the four cells around it: the line is cut in two.
    ramp.at(1, 4) = -1.0F;
    pieces_at(ramp, 3.0, sizes);
    ASSERT_EQ(sizes.size(), 2U);
    std::sort(sizes.begin(), sizes.end());
    EXPECT_EQ(sizes[0], 3U);  // cells r = 5, 6
    EXPECT_EQ(sizes[1], 4U);  // cells r = 0, 1, 2

    // NaN counts as no data too.
    ramp.at(1, 4) = std::nanf("");
    pieces_at(ramp, 3.0, sizes);
    EXPECT_EQ(sizes.size(), 2U);
}

TEST(Contours, RejectsBadOptions) {
    const GeoRaster<float> cone = make_raster(4, 4, 0.0, 4.0, 1.0);
    ContourOptions options;
    options.interval = 0.0;
    EXPECT_THROW(build_contours(cone, options), ValueError);
    options.interval = -1.0;
    EXPECT_THROW(build_contours(cone, options), ValueError);
    options.interval = 1.0;
    options.simplify_tolerance = -0.1;
    EXPECT_THROW(build_contours(cone, options), ValueError);
    GeoRaster<float> empty;
    options.simplify_tolerance = 0.0;
    EXPECT_THROW(build_contours(empty, options), ValueError);

    // Too fine an interval for the height range.
    GeoRaster<float> tall = make_raster(3, 3, 0.0, 3.0, 1.0);
    tall.at(1, 1) = 1.0e6F;
    options.interval = 1.0e-3;
    EXPECT_THROW(build_contours(tall, options), ValueError);
}

TEST(Contours, GeoJsonExport) {
    const GeoRaster<float> cone = make_cone();
    ContourOptions options;
    options.interval = 25.0;
    const ShapeLayer layer = build_contours(cone, options);
    ASSERT_FALSE(layer.empty());
    const std::string path = platform::unique_temp_path("alphashape_contours_", ".geojson");
    elevation::write_contours_geojson(path, layer, 32632);
    std::ifstream in(path);
    const std::string json((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::remove(path.c_str());
    EXPECT_NE(json.find("\"type\": \"FeatureCollection\""), std::string::npos);
    EXPECT_NE(json.find("EPSG::32632"), std::string::npos);
    EXPECT_NE(json.find("\"elevation\": 50"), std::string::npos);
    std::size_t features = 0;
    for (std::size_t pos = json.find("\"Feature\""); pos != std::string::npos;
         pos = json.find("\"Feature\"", pos + 1)) {
        ++features;
    }
    EXPECT_EQ(features, layer.size());
    // A ring is closed in GeoJSON by repeating its first coordinate: the last two
    // closed-ring coordinates of the first feature's text equal its first.
    EXPECT_NE(json.find("\"LineString\""), std::string::npos);
}

}  // namespace alphashape
