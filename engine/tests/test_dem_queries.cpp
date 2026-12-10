// test_dem_queries.cpp -- DEM queries (altitude, slope/aspect, pick, profile,
// volume, statistics) and DEM palettes, on synthetic grids with known answers.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "common/algorithm/elevation/dem_queries.hpp"
#include "common/algorithm/elevation/palette.hpp"
#include "common/core/chunk.hpp"

namespace alphashape {
namespace {

using elevation::DemPolygon;

constexpr double kPi = 3.14159265358979323846;

/// A DEM whose top-left corner is (origin_x, origin_y); heights from `fn`
/// evaluated at the cell centres.
Elevation make_dem(int width, int height, double cell, double origin_x, double origin_y,
                   const std::function<double(double, double)>& fn) {
    Elevation dem;
    dem.raster.grid.width = width;
    dem.raster.grid.height = height;
    dem.raster.grid.origin_x = origin_x;
    dem.raster.grid.origin_y = origin_y;
    dem.raster.grid.pixel_size_x = cell;
    dem.raster.grid.pixel_size_y = cell;
    dem.raster.channels = 1;
    dem.raster.data.assign(static_cast<std::size_t>(width) * static_cast<std::size_t>(height), 0.0F);
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            const Eigen::Vector2d c = dem.raster.grid.pixel_center(col, row);
            dem.raster.at(col, row) = static_cast<float>(fn(c.x(), c.y()));
        }
    }
    return dem;
}

DemPolygon rectangle(double x0, double y0, double x1, double y1) {
    return {Eigen::Vector2d(x0, y0), Eigen::Vector2d(x1, y0), Eigen::Vector2d(x1, y1),
            Eigen::Vector2d(x0, y1)};
}

TEST(DemQueries, AltitudeBilinear) {
    // z = 2x + 3y + 1 is reproduced exactly by bilinear interpolation between
    // cell centres (grid x in [0,10], y in [0,8], centres at .5 offsets).
    const Elevation dem =
        make_dem(10, 8, 1.0, 0.0, 8.0, [](double x, double y) { return 2.0 * x + 3.0 * y + 1.0; });
    const double probes[][2] = {{0.5, 0.5}, {3.25, 4.75}, {9.5, 7.5}, {5.0, 4.0}, {1.1, 6.9}};
    for (const auto& p : probes) {
        const std::optional<double> h = elevation::altitude(dem, p[0], p[1]);
        ASSERT_TRUE(h.has_value());
        EXPECT_NEAR(*h, 2.0 * p[0] + 3.0 * p[1] + 1.0, 1e-4);
    }
    // Off the grid.
    EXPECT_FALSE(elevation::altitude(dem, -3.0, 4.0).has_value());
    EXPECT_FALSE(elevation::altitude(dem, 4.0, 20.0).has_value());

    // Nodata-aware: on a constant surface a missing neighbour is renormalised
    // away, so the answer stays the constant; with all four missing it is empty.
    Elevation flat = make_dem(6, 6, 1.0, 0.0, 6.0, [](double, double) { return 5.0; });
    flat.raster.at(2, 2) = flat.nodata;
    const std::optional<double> partial = elevation::altitude(flat, 3.0, 3.0);
    ASSERT_TRUE(partial.has_value());
    EXPECT_NEAR(*partial, 5.0, 1e-9);
    flat.raster.at(3, 2) = flat.nodata;
    flat.raster.at(2, 3) = flat.nodata;
    flat.raster.at(3, 3) = flat.nodata;
    EXPECT_FALSE(elevation::altitude(flat, 3.0, 3.0).has_value());
    // NaN cells count as nodata too.
    Elevation with_nan = make_dem(4, 4, 1.0, 0.0, 4.0, [](double, double) { return 1.0; });
    with_nan.raster.at(1, 1) = std::numeric_limits<float>::quiet_NaN();
    ASSERT_TRUE(elevation::altitude(with_nan, 2.0, 2.0).has_value());
    EXPECT_NEAR(*elevation::altitude(with_nan, 2.0, 2.0), 1.0, 1e-9);
}

TEST(DemQueries, SlopeAspectOnPlane) {
    // A 45 degree plane descending toward bearing b (clockwise from north):
    // z = 100 - (sin b * x + cos b * y). Horn is exact on planes.
    for (int k = 0; k < 8; ++k) {
        const double bearing = static_cast<double>(k) * 45.0;
        const double sb = std::sin(bearing * kPi / 180.0);
        const double cb = std::cos(bearing * kPi / 180.0);
        const Elevation dem = make_dem(11, 11, 1.0, 0.0, 11.0, [&](double x, double y) {
            return 100.0 - (sb * x + cb * y);
        });
        const std::optional<elevation::SlopeAspect> sa =
            elevation::altitude_slope_aspect(dem, 5.5, 5.5);
        ASSERT_TRUE(sa.has_value()) << "bearing " << bearing;
        EXPECT_NEAR(sa->slope_deg, 45.0, 1e-2) << "bearing " << bearing;
        double diff = std::fabs(sa->aspect_deg - bearing);
        diff = std::min(diff, 360.0 - diff);
        EXPECT_LT(diff, 0.5) << "bearing " << bearing << " got " << sa->aspect_deg;
    }
    // A flat cell has no aspect; an invalid cell has no answer.
    Elevation flat = make_dem(5, 5, 2.0, 0.0, 10.0, [](double, double) { return 7.0; });
    const std::optional<elevation::SlopeAspect> level = elevation::altitude_slope_aspect(flat, 5.0, 5.0);
    ASSERT_TRUE(level.has_value());
    EXPECT_NEAR(level->slope_deg, 0.0, 1e-9);
    EXPECT_DOUBLE_EQ(level->aspect_deg, -1.0);
    flat.raster.at(2, 2) = flat.nodata;
    EXPECT_FALSE(elevation::altitude_slope_aspect(flat, 5.0, 5.0).has_value());
    // The cell size enters the gradient: 1 m rise per 2 m cell is ~26.565 deg.
    const Elevation coarse = make_dem(7, 7, 2.0, 0.0, 14.0, [](double x, double) { return 0.5 * x; });
    const std::optional<elevation::SlopeAspect> half = elevation::altitude_slope_aspect(coarse, 7.0, 7.0);
    ASSERT_TRUE(half.has_value());
    EXPECT_NEAR(half->slope_deg, std::atan(0.5) * 180.0 / kPi, 1e-4);
    EXPECT_NEAR(half->aspect_deg, 270.0, 1e-3);  // rises to the east, faces west
}

TEST(DemQueries, PickPoint) {
    Elevation dem = make_dem(12, 12, 1.0, 0.0, 12.0, [](double, double) { return 3.0; });
    std::fill(dem.raster.data.begin(), dem.raster.data.end(), dem.nodata);
    dem.raster.at(9, 2) = 42.0F;  // centre (9.5, 9.5)
    const std::optional<elevation::PickedPoint> hit = elevation::pick_point(dem, 1.0, 1.0);
    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(hit->col, 9);
    EXPECT_EQ(hit->row, 2);
    EXPECT_NEAR(hit->x, 9.5, 1e-12);
    EXPECT_NEAR(hit->y, 9.5, 1e-12);
    EXPECT_NEAR(hit->height, 42.0, 1e-9);
    EXPECT_NEAR(hit->distance, std::hypot(8.5, 8.5), 1e-9);
    EXPECT_FALSE(elevation::pick_point(dem, 1.0, 1.0, 3).has_value());
    // Query off the grid still finds it.
    EXPECT_TRUE(elevation::pick_point(dem, -20.0, 40.0).has_value());
    // Two candidates: the Euclidean-nearest wins even if the other is on an
    // earlier ring.
    dem.raster.at(4, 4) = 1.0F;  // centre (4.5, 7.5)
    const std::optional<elevation::PickedPoint> closer = elevation::pick_point(dem, 5.0, 7.0);
    ASSERT_TRUE(closer.has_value());
    EXPECT_EQ(closer->col, 4);
    EXPECT_EQ(closer->row, 4);
}

TEST(DemQueries, Profile) {
    // z = x + 2y; the polyline stays inside the hull of the cell centres so
    // bilinear sampling is exact.
    const Elevation dem =
        make_dem(10, 8, 1.0, 0.0, 8.0, [](double x, double y) { return x + 2.0 * y; });
    const std::vector<Eigen::Vector2d> line = {Eigen::Vector2d(1.0, 1.0), Eigen::Vector2d(9.0, 1.0),
                                               Eigen::Vector2d(9.0, 7.0)};
    const std::vector<elevation::ProfileSample> samples = elevation::profile(dem, line, 2.0);
    ASSERT_EQ(samples.size(), 8U);  // 0, 2, ..., 14 (total length 14)
    for (std::size_t i = 0; i < samples.size(); ++i) {
        EXPECT_NEAR(samples[i].distance, 2.0 * static_cast<double>(i), 1e-9);
        ASSERT_TRUE(samples[i].valid);
        EXPECT_NEAR(samples[i].height, samples[i].x + 2.0 * samples[i].y, 1e-4);
    }
    EXPECT_NEAR(samples[4].x, 9.0, 1e-9);  // distance 8 = the corner
    EXPECT_NEAR(samples[4].y, 1.0, 1e-9);
    EXPECT_NEAR(samples[5].y, 3.0, 1e-9);

    // A step that does not divide the length still ends on the last vertex.
    const std::vector<elevation::ProfileSample> coarse = elevation::profile(dem, line, 5.0);
    ASSERT_EQ(coarse.size(), 4U);  // 0, 5, 10, 14
    EXPECT_NEAR(coarse.back().distance, 14.0, 1e-9);
    EXPECT_NEAR(coarse.back().x, 9.0, 1e-9);
    EXPECT_NEAR(coarse.back().y, 7.0, 1e-9);

    // Samples off the grid are flagged invalid, not dropped.
    const std::vector<Eigen::Vector2d> out = {Eigen::Vector2d(5.0, 4.0), Eigen::Vector2d(20.0, 4.0)};
    const std::vector<elevation::ProfileSample> edge = elevation::profile(dem, out, 5.0);
    ASSERT_EQ(edge.size(), 4U);
    EXPECT_TRUE(edge.front().valid);
    EXPECT_FALSE(edge.back().valid);

    EXPECT_THROW(elevation::profile(dem, line, 0.0), alphashape::ValueError);
    EXPECT_THROW(elevation::profile(dem, line, -1.0), alphashape::ValueError);
    const std::vector<Eigen::Vector2d> single = {Eigen::Vector2d(0.0, 0.0)};
    EXPECT_THROW(elevation::profile(dem, single, 1.0), alphashape::ValueError);
}

TEST(DemQueries, VolumeCube) {
    // A 4 x 3 block of height 10 on a flat zero ground; cells are 1 x 1.
    const Elevation dem = make_dem(10, 8, 1.0, 0.0, 8.0, [](double x, double y) {
        return (x > 2.0 && x < 6.0 && y > 2.0 && y < 5.0) ? 10.0 : 0.0;
    });
    const elevation::BaseFn ground = elevation::base_from_plane({0.0, 0.0, 0.0});
    const elevation::VolumeResult cube = elevation::volume(dem, rectangle(2.0, 2.0, 6.0, 5.0), ground);
    EXPECT_NEAR(cube.above, 120.0, 1e-9);
    EXPECT_NEAR(cube.below, 0.0, 1e-12);
    EXPECT_NEAR(cube.net, 120.0, 1e-9);
    EXPECT_NEAR(cube.area, 12.0, 1e-12);
    EXPECT_EQ(cube.cells, 12U);
    EXPECT_EQ(cube.skipped_cells, 0U);

    // Against a base at 12 the block is now a cut.
    const elevation::VolumeResult cut =
        elevation::volume(dem, rectangle(2.0, 2.0, 6.0, 5.0), elevation::base_from_plane({0.0, 0.0, 12.0}));
    EXPECT_NEAR(cut.above, 0.0, 1e-12);
    EXPECT_NEAR(cut.below, 24.0, 1e-9);

    // Larger polygon, base 2: 12 cells 8 above, 36 cells 2 below.
    const elevation::VolumeResult mixed =
        elevation::volume(dem, rectangle(1.0, 1.0, 9.0, 7.0), elevation::base_from_plane({0.0, 0.0, 2.0}));
    EXPECT_EQ(mixed.cells, 48U);
    EXPECT_NEAR(mixed.above, 96.0, 1e-9);
    EXPECT_NEAR(mixed.below, 72.0, 1e-9);
    EXPECT_NEAR(mixed.net, 24.0, 1e-9);

    // The DEM against itself has no volume; a nodata cell is skipped, not counted.
    EXPECT_NEAR(elevation::volume(dem, rectangle(0.0, 0.0, 10.0, 8.0), elevation::base_from_dem(dem)).net,
                0.0, 1e-9);
    Elevation holed = dem;
    holed.raster.at(3, 4) = holed.nodata;
    const elevation::VolumeResult skipped =
        elevation::volume(holed, rectangle(2.0, 2.0, 6.0, 5.0), ground);
    EXPECT_EQ(skipped.cells, 11U);
    EXPECT_EQ(skipped.skipped_cells, 1U);
    EXPECT_NEAR(skipped.above, 110.0, 1e-9);

    const DemPolygon segment = {Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(1.0, 1.0)};
    EXPECT_THROW(elevation::volume(dem, segment, ground), alphashape::ValueError);
}

TEST(DemQueries, VolumeCone) {
    // A cone of radius 5 and height 5 has volume pi * r^2 * h / 3.
    const double radius = 5.0;
    const Elevation dem = make_dem(120, 120, 0.1, -6.0, 6.0, [&](double x, double y) {
        return std::max(0.0, radius - std::hypot(x, y));
    });
    const double expected = kPi * radius * radius * radius / 3.0;
    const elevation::VolumeResult v = elevation::volume(
        dem, rectangle(-6.0, -6.0, 6.0, 6.0), elevation::base_from_plane({0.0, 0.0, 0.0}));
    EXPECT_NEAR(v.above, expected, 0.01 * expected);
    // A polygon that is not axis aligned (a rotated square covering the cone).
    const DemPolygon diamond = {Eigen::Vector2d(0.0, -8.0), Eigen::Vector2d(8.0, 0.0),
                                Eigen::Vector2d(0.0, 8.0), Eigen::Vector2d(-8.0, 0.0)};
    EXPECT_GT(elevation::volume(dem, diamond, elevation::base_from_plane({0.0, 0.0, 0.0})).above, 0.0);
}

TEST(DemQueries, Statistics) {
    // 4 x 4 grid holding 0..15.
    Elevation dem = make_dem(4, 4, 2.0, 0.0, 8.0, [](double, double) { return 0.0; });
    for (std::size_t i = 0; i < dem.raster.data.size(); ++i) {
        dem.raster.data[i] = static_cast<float>(i);
    }
    const elevation::DemStatistics all = elevation::statistics(dem);
    EXPECT_EQ(all.cells, 16U);
    EXPECT_EQ(all.nodata_cells, 0U);
    EXPECT_DOUBLE_EQ(all.min, 0.0);
    EXPECT_DOUBLE_EQ(all.max, 15.0);
    EXPECT_NEAR(all.mean, 7.5, 1e-12);
    EXPECT_NEAR(all.median, 7.5, 1e-12);
    EXPECT_NEAR(all.stddev, std::sqrt(255.0 / 12.0), 1e-12);
    EXPECT_NEAR(all.area, 64.0, 1e-12);

    // The top-left 2 x 2 cells (values 0, 1, 4, 5), with one made nodata.
    dem.raster.at(1, 1) = dem.nodata;
    const DemPolygon corner = rectangle(0.0, 4.0, 4.0, 8.0);
    const elevation::DemStatistics part = elevation::statistics(dem, &corner);
    EXPECT_EQ(part.cells, 3U);
    EXPECT_EQ(part.nodata_cells, 1U);
    EXPECT_DOUBLE_EQ(part.min, 0.0);
    EXPECT_DOUBLE_EQ(part.max, 4.0);
    EXPECT_NEAR(part.mean, 5.0 / 3.0, 1e-12);
    EXPECT_DOUBLE_EQ(part.median, 1.0);

    // A polygon over nothing reports zeros.
    const DemPolygon away = rectangle(100.0, 100.0, 110.0, 110.0);
    EXPECT_EQ(elevation::statistics(dem, &away).cells, 0U);
}

// ---------------------------------------------------------------- palettes --

double luminance(const elevation::Rgb& c) {
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
}

TEST(DemPalette, LutMonotonic) {
    const std::vector<std::string> names = elevation::palette_names();
    ASSERT_EQ(names.size(), 5U);
    for (const std::string& name : names) {
        const std::vector<elevation::RampStop> stops = elevation::palette_stops(name);
        const std::vector<elevation::Rgb> lut = elevation::build_lut(stops, 256);
        ASSERT_EQ(lut.size(), 256U) << name;
        // The endpoints are the first and last control colours exactly.
        EXPECT_EQ(lut.front(), stops.front().colour) << name;
        EXPECT_EQ(lut.back(), stops.back().colour) << name;
    }
    // Lightness only ever rises along `grey` and `viridis`.
    for (const char* name : {"grey", "viridis"}) {
        const std::vector<elevation::Rgb> lut =
            elevation::build_lut(elevation::palette_stops(name), 256);
        for (std::size_t i = 1; i < lut.size(); ++i) {
            EXPECT_GE(luminance(lut[i]), luminance(lut[i - 1]) - 1e-9) << name << " at " << i;
        }
    }
    const std::vector<elevation::Rgb> grey = elevation::build_lut(elevation::palette_stops("GREY"), 256);
    EXPECT_EQ(grey.front(), (elevation::Rgb{0, 0, 0}));
    EXPECT_EQ(grey.back(), (elevation::Rgb{255, 255, 255}));
    EXPECT_EQ(grey[128][0], grey[128][1]);
    EXPECT_THROW(elevation::palette_stops("rainbow"), alphashape::ValueError);
    EXPECT_THROW(elevation::build_lut(elevation::palette_stops("grey"), 1), alphashape::ValueError);
}

TEST(DemPalette, LutText) {
    const std::vector<elevation::Rgb> lut =
        elevation::parse_lut_text("# comment\n0 0 0\n\n255,128,1\r\n10\t20\t30\n");
    ASSERT_EQ(lut.size(), 3U);
    EXPECT_EQ(lut[1], (elevation::Rgb{255, 128, 1}));
    EXPECT_EQ(lut[2], (elevation::Rgb{10, 20, 30}));
    EXPECT_THROW(elevation::parse_lut_text("0 0 0\n"), alphashape::ValueError);
    EXPECT_THROW(elevation::parse_lut_text("0 0 0\n1 2\n"), alphashape::ValueError);
    EXPECT_THROW(elevation::parse_lut_text("0 0 0\n1 2 300\n"), alphashape::ValueError);
    EXPECT_THROW(elevation::parse_lut_text("0 0 0\n1 2 x\n"), alphashape::ValueError);
    EXPECT_THROW(elevation::parse_lut_text("0 0 0\n1 2 3 4\n"), alphashape::ValueError);
    EXPECT_THROW(elevation::read_lut_file("/nonexistent/lut.txt"), alphashape::Error);
}

TEST(DemPalette, RenderEndpointsAndNodata) {
    // A west-to-east ramp 0..9 with one nodata cell.
    Elevation dem = make_dem(10, 3, 1.0, 0.0, 3.0, [](double x, double) { return x - 0.5; });
    dem.raster.at(5, 1) = dem.nodata;
    elevation::PaletteOptions options;
    options.name = "grey";
    const GeoRaster<std::uint8_t> out = elevation::render_dem_rgba(dem, options);
    ASSERT_EQ(out.channels, 4);
    ASSERT_EQ(out.grid, dem.raster.grid);
    ASSERT_EQ(out.data.size(), 10U * 3U * 4U);
    // Lowest cell -> black, highest -> white, both opaque.
    EXPECT_EQ(out.at(0, 0, 0), 0);
    EXPECT_EQ(out.at(0, 0, 3), 255);
    EXPECT_EQ(out.at(9, 0, 0), 255);
    EXPECT_EQ(out.at(9, 0, 2), 255);
    // Nodata is fully transparent.
    EXPECT_EQ(out.at(5, 1, 3), 0);
    EXPECT_EQ(out.at(5, 1, 0), 0);
    // Brightness rises along the row.
    for (int col = 1; col < 10; ++col) {
        EXPECT_GE(out.at(col, 0, 0), out.at(col - 1, 0, 0));
    }
    // Reverse flips the ramp; explicit limits clamp.
    options.reverse = true;
    EXPECT_EQ(elevation::render_dem_rgba(dem, options).at(0, 0, 0), 255);
    options.reverse = false;
    options.min_height = 2.0;
    options.max_height = 4.0;
    const GeoRaster<std::uint8_t> clamped = elevation::render_dem_rgba(dem, options);
    EXPECT_EQ(clamped.at(0, 0, 0), 0);
    EXPECT_EQ(clamped.at(9, 0, 0), 255);
    // A user LUT replaces the named ramp.
    options.min_height = 0.0;
    options.max_height = 0.0;
    options.lut = {elevation::Rgb{255, 0, 0}, elevation::Rgb{0, 0, 255}};
    const GeoRaster<std::uint8_t> custom = elevation::render_dem_rgba(dem, options);
    EXPECT_EQ(custom.at(0, 0, 0), 255);
    EXPECT_EQ(custom.at(9, 0, 2), 255);
    EXPECT_EQ(custom.at(9, 0, 0), 0);

    elevation::PaletteOptions bad;
    bad.name = "nope";
    EXPECT_THROW(elevation::render_dem_rgba(dem, bad), alphashape::ValueError);
    bad.name = "grey";
    bad.hillshade_strength = 1.5;
    EXPECT_THROW(elevation::render_dem_rgba(dem, bad), alphashape::ValueError);
}

TEST(DemPalette, Hillshade) {
    // Flat ground lit from 45 degrees up: cos(45 deg).
    EXPECT_NEAR(elevation::hillshade_value(0.0, 0.0, 315.0, 45.0), std::cos(kPi / 4.0), 1e-12);
    // A slope descending toward the sun (north-west) is brighter than flat, one
    // descending away from it darker.
    const double flat = elevation::hillshade_value(0.0, 0.0, 315.0, 45.0);
    const double toward = elevation::hillshade_value(0.5, -0.5, 315.0, 45.0);
    const double away = elevation::hillshade_value(-0.5, 0.5, 315.0, 45.0);
    EXPECT_GT(toward, flat);
    EXPECT_LT(away, flat);
    EXPECT_GE(away, 0.0);
    EXPECT_LE(toward, 1.0);

    // Rendering: shaded cells on a sun-facing ramp are brighter than on the
    // opposite ramp, and strength 0 reproduces the unshaded colours.
    const Elevation facing = make_dem(9, 9, 1.0, 0.0, 9.0, [](double x, double y) { return 0.5 * (x - y); });
    const Elevation opposed = make_dem(9, 9, 1.0, 0.0, 9.0, [](double x, double y) { return -0.5 * (x - y); });
    elevation::PaletteOptions options;
    options.name = "grey";
    options.min_height = -10.0;
    options.max_height = 10.0;
    options.hillshade = true;
    // Same constant colour on both: compare the shading factor alone.
    options.lut = {elevation::Rgb{200, 200, 200}, elevation::Rgb{200, 200, 200}};
    const int a = elevation::render_dem_rgba(facing, options).at(4, 4, 0);
    const int b = elevation::render_dem_rgba(opposed, options).at(4, 4, 0);
    EXPECT_GT(a, b);
    options.hillshade_strength = 0.0;
    EXPECT_EQ(elevation::render_dem_rgba(facing, options).at(4, 4, 0), 200);
}

}  // namespace
}  // namespace alphashape
