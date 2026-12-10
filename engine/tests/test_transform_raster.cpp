// test_transform_raster.cpp -- TransformRaster: reproject, resample and cut.
//
// Pinned here:
//   * an identity request returns the source bit for bit;
//   * bilinear (and cubic) resampling of a linear ramp is exact in the interior;
//   * a UTM zone 32 -> 33 -> 32 round trip returns the surface within 5 cm;
//   * a polygon cut masks every cell whose centre is outside, and a window crop
//     is a lossless copy;
//   * nodata is never blended into a value, and cubic never overshoots a step;
//   * the kernels order by fidelity on a smooth signal;
//   * an RGBA orthomosaic blends on premultiplied alpha (no transparent-colour
//     bleed);
//   * the task adds a new asset and leaves the source untouched.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "common/algorithm/elevation/surface_frame.hpp"
#include "common/algorithm/elevation/transform_raster.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/params.hpp"
#include "common/tasks/registry.hpp"

namespace alphashape {
namespace {

using elevation::CutRing;
using elevation::TransformRequest;

constexpr float kNodata = -32767.0F;

/// A float raster on a square-celled grid, row 0 northernmost.
template <typename F>
GeoRaster<float> make_dem(int width, int height, double origin_x, double origin_y,
                          double cell, F value) {
    GeoRaster<float> raster;
    raster.channels = 1;
    raster.grid.width = width;
    raster.grid.height = height;
    raster.grid.origin_x = origin_x;
    raster.grid.origin_y = origin_y;
    raster.grid.pixel_size_x = cell;
    raster.grid.pixel_size_y = cell;
    raster.data.resize(static_cast<std::size_t>(width) * static_cast<std::size_t>(height));
    for (int row = 0; row < height; ++row) {
        for (int col = 0; col < width; ++col) {
            const Eigen::Vector2d c = raster.grid.pixel_center(col, row);
            raster.at(col, row) = static_cast<float>(value(c.x(), c.y()));
        }
    }
    return raster;
}

double ramp(double x, double y) { return 100.0 + 0.5 * x - 0.25 * y; }

CRS utm(int zone) { return elevation::parse_crs_param("EPSG:326" + std::to_string(zone)); }

}  // namespace

TEST(TransformRaster, IdentityIsExact) {
    const GeoRaster<float> src = make_dem(50, 40, 10.0, 90.0, 1.0, ramp);
    const GeoRaster<float> out =
        elevation::transform_raster(src, CRS{}, TransformRequest{});
    EXPECT_EQ(out.grid, src.grid);
    EXPECT_EQ(out.data, src.data);

    // Same with a real CRS and an explicit target of the same system.
    TransformRequest same;
    same.target = utm(32);
    const GeoRaster<float> out2 = elevation::transform_raster(src, utm(32), same);
    EXPECT_EQ(out2.grid, src.grid);
    EXPECT_EQ(out2.data, src.data);
}

TEST(TransformRaster, BilinearRampIsExactInside) {
    const GeoRaster<float> src = make_dem(80, 60, 0.0, 60.0, 1.0, ramp);
    TransformRequest request;
    request.resolution_x = 0.7;
    request.resolution_y = 0.7;
    request.method = Resampling::Bilinear;
    const GeoRaster<float> out = elevation::transform_raster(src, CRS{}, request);
    ASSERT_GT(out.grid.width, 100);
    int checked = 0;
    for (int row = 0; row < out.grid.height; ++row) {
        for (int col = 0; col < out.grid.width; ++col) {
            const Eigen::Vector2d c = out.grid.pixel_center(col, row);
            if (c.x() < 1.0 || c.x() > 79.0 || c.y() < 1.0 || c.y() > 59.0) {
                continue;
            }
            EXPECT_NEAR(static_cast<double>(out.at(col, row)), ramp(c.x(), c.y()), 1e-3);
            ++checked;
        }
    }
    EXPECT_GT(checked, 5000);

    // Catmull-Rom reproduces a linear ramp too (two cells in from the edge).
    request.method = Resampling::Cubic;
    const GeoRaster<float> cubic = elevation::transform_raster(src, CRS{}, request);
    for (int row = 0; row < cubic.grid.height; ++row) {
        for (int col = 0; col < cubic.grid.width; ++col) {
            const Eigen::Vector2d c = cubic.grid.pixel_center(col, row);
            if (c.x() < 2.0 || c.x() > 78.0 || c.y() < 2.0 || c.y() > 58.0) {
                continue;
            }
            EXPECT_NEAR(static_cast<double>(cubic.at(col, row)), ramp(c.x(), c.y()), 1e-3);
        }
    }
}

TEST(TransformRaster, ReprojectionRoundTripStaysWithinFiveCentimetres) {
    const double x0 = 500000.0;
    const double y0 = 5400000.0;
    const GeoRaster<float> src = make_dem(
        160, 120, x0, y0, 1.0,
        [&](double x, double y) { return 100.0 + 0.01 * (x - x0) + 0.02 * (y - y0); });
    TransformRequest forward;
    forward.target = utm(33);
    const GeoRaster<float> mid = elevation::transform_raster(src, utm(32), forward);
    EXPECT_NE(mid.grid, src.grid);

    TransformRequest back;
    back.target = utm(32);
    const GeoRaster<float> out = elevation::transform_raster(mid, utm(33), back);
    int checked = 0;
    for (int row = 0; row < out.grid.height; ++row) {
        for (int col = 0; col < out.grid.width; ++col) {
            const Eigen::Vector2d c = out.grid.pixel_center(col, row);
            if (c.x() < x0 + 4.0 || c.x() > x0 + 156.0 || c.y() > y0 - 4.0 ||
                c.y() < y0 - 116.0) {
                continue;
            }
            const double truth = 100.0 + 0.01 * (c.x() - x0) + 0.02 * (c.y() - y0);
            ASSERT_NE(out.at(col, row), kNodata);
            EXPECT_NEAR(static_cast<double>(out.at(col, row)), truth, 0.05);
            ++checked;
        }
    }
    EXPECT_GT(checked, 10000);
}

TEST(TransformRaster, CutOnlyCropsLosslesslyAndPolygonMasksOutside) {
    const GeoRaster<float> src = make_dem(40, 40, 0.0, 40.0, 1.0, ramp);

    // A window aligned to the lattice is a plain copy of those cells.
    TransformRequest window;
    window.region = std::array<double, 4>{10.0, 10.0, 30.0, 30.0};
    const GeoRaster<float> crop = elevation::transform_raster(src, CRS{}, window);
    ASSERT_EQ(crop.grid.width, 20);
    ASSERT_EQ(crop.grid.height, 20);
    EXPECT_DOUBLE_EQ(crop.grid.origin_x, 10.0);
    EXPECT_DOUBLE_EQ(crop.grid.origin_y, 30.0);
    for (int row = 0; row < 20; ++row) {
        for (int col = 0; col < 20; ++col) {
            EXPECT_EQ(crop.at(col, row), src.at(col + 10, row + 10));
        }
    }

    // A triangle: cells whose centre is outside are nodata, the rest untouched.
    TransformRequest cut;
    cut.boundary.push_back(CutRing{{5.0, 5.0}, {34.9, 5.0}, {5.0, 34.9}});
    const GeoRaster<float> out = elevation::transform_raster(src, CRS{}, cut);
    ASSERT_EQ(out.grid, src.grid);
    int inside = 0;
    int outside = 0;
    for (int row = 0; row < 40; ++row) {
        for (int col = 0; col < 40; ++col) {
            const Eigen::Vector2d c = src.grid.pixel_center(col, row);
            const bool in = c.x() > 5.0 && c.y() > 5.0 && (c.x() + c.y()) < 39.9;
            if (in) {
                EXPECT_EQ(out.at(col, row), src.at(col, row));
                ++inside;
            } else {
                EXPECT_EQ(out.at(col, row), kNodata);
                ++outside;
            }
        }
    }
    EXPECT_GT(inside, 400);
    EXPECT_GT(outside, 400);
    EXPECT_TRUE(elevation::inside_rings(cut.boundary, 10.0, 10.0));
    EXPECT_FALSE(elevation::inside_rings(cut.boundary, 30.0, 30.0));

    TransformRequest bad;
    bad.boundary.push_back(CutRing{{0.0, 0.0}, {1.0, 1.0}});
    EXPECT_THROW(elevation::transform_raster(src, CRS{}, bad), ValueError);
    TransformRequest inverted;
    inverted.region = std::array<double, 4>{30.0, 30.0, 10.0, 10.0};
    EXPECT_THROW(elevation::transform_raster(src, CRS{}, inverted), ValueError);
}

TEST(TransformRaster, NodataRespected) {
    GeoRaster<float> src = make_dem(60, 60, 0.0, 60.0, 1.0, [](double, double) { return 50.0; });
    for (int row = 20; row < 40; ++row) {
        for (int col = 20; col < 40; ++col) {
            src.at(col, row) = kNodata;
        }
    }
    for (const Resampling method : {Resampling::Nearest, Resampling::Bilinear, Resampling::Cubic}) {
        TransformRequest request;
        request.resolution_x = 0.6;
        request.method = method;
        request.nodata_out = -9999.0F;
        const GeoRaster<float> out = elevation::transform_raster(src, CRS{}, request);
        int holes = 0;
        for (const float v : out.data) {
            // Every cell is either the surface or the requested sentinel: no
            // blended value and no leaked stored sentinel.
            EXPECT_TRUE(v == 50.0F || v == -9999.0F) << v;
            holes += v == -9999.0F ? 1 : 0;
        }
        EXPECT_GT(holes, 700);   // the 20x20 hole is ~1100 cells at 0.6
        EXPECT_LT(holes, 1500);
    }
}

TEST(TransformRaster, CubicStepEdgeDoesNotOvershoot) {
    const GeoRaster<float> src =
        make_dem(64, 32, 0.0, 32.0, 1.0, [](double x, double) { return x < 32.0 ? 0.0 : 100.0; });
    TransformRequest request;
    request.resolution_x = 0.43;
    request.method = Resampling::Cubic;
    const GeoRaster<float> out = elevation::transform_raster(src, CRS{}, request);
    float lo = std::numeric_limits<float>::max();
    float hi = std::numeric_limits<float>::lowest();
    for (const float v : out.data) {
        if (v != kNodata) {
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
    }
    EXPECT_GE(lo, -1.0F);   // overshoot <= 1% of the 100 step
    EXPECT_LE(hi, 101.0F);
}

TEST(TransformRaster, ResampleMethodOrdering) {
    const auto signal = [](double x, double y) {
        return 50.0 + 20.0 * std::sin(x * 0.45) * std::cos(y * 0.37);
    };
    const GeoRaster<float> src = make_dem(128, 128, 0.0, 128.0, 1.0, signal);
    const auto ncc = [&](Resampling method) {
        TransformRequest request;
        request.resolution_x = 0.37;
        request.method = method;
        const GeoRaster<float> out = elevation::transform_raster(src, CRS{}, request);
        double sa = 0.0;
        double sb = 0.0;
        double saa = 0.0;
        double sbb = 0.0;
        double sab = 0.0;
        double n = 0.0;
        for (int row = 0; row < out.grid.height; ++row) {
            for (int col = 0; col < out.grid.width; ++col) {
                const Eigen::Vector2d c = out.grid.pixel_center(col, row);
                if (c.x() < 3.0 || c.x() > 125.0 || c.y() < 3.0 || c.y() > 125.0) {
                    continue;
                }
                const double a = static_cast<double>(out.at(col, row));
                const double b = signal(c.x(), c.y());
                sa += a;
                sb += b;
                saa += a * a;
                sbb += b * b;
                sab += a * b;
                n += 1.0;
            }
        }
        const double cov = sab - sa * sb / n;
        return cov / std::sqrt((saa - sa * sa / n) * (sbb - sb * sb / n));
    };
    const double nearest = ncc(Resampling::Nearest);
    const double bilinear = ncc(Resampling::Bilinear);
    const double cubic = ncc(Resampling::Cubic);
    EXPECT_GE(cubic, bilinear);
    EXPECT_GE(bilinear, nearest);
    EXPECT_GT(cubic, 0.999);
}

TEST(TransformRaster, OrthoBlendsOnPremultipliedAlpha) {
    GeoRaster<std::uint8_t> src;
    src.channels = 4;
    src.grid.width = 40;
    src.grid.height = 40;
    src.grid.origin_y = 40.0;
    src.grid.pixel_size_x = 1.0;
    src.grid.pixel_size_y = 1.0;
    src.data.assign(40U * 40U * 4U, 0);
    for (int row = 0; row < 40; ++row) {
        for (int col = 0; col < 40; ++col) {
            const bool opaque = col < 20;
            src.at(col, row, 0) = opaque ? 255 : 0;  // red where observed
            src.at(col, row, 1) = opaque ? 0 : 255;  // loud green in the empty half
            src.at(col, row, 2) = 0;
            src.at(col, row, 3) = opaque ? 255 : 0;
        }
    }
    for (const Resampling method : {Resampling::Bilinear, Resampling::Cubic}) {
        TransformRequest request;
        request.resolution_x = 0.55;
        request.method = method;
        const GeoRaster<std::uint8_t> out = elevation::transform_raster(src, CRS{}, request);
        int partial = 0;
        int opaque = 0;
        for (int row = 0; row < out.grid.height; ++row) {
            for (int col = 0; col < out.grid.width; ++col) {
                const std::uint8_t alpha = out.at(col, row, 3);
                if (alpha == 0) {
                    continue;
                }
                // Colour never picks up the transparent half's green.
                EXPECT_EQ(out.at(col, row, 1), 0);
                EXPECT_EQ(out.at(col, row, 0), 255);
                partial += alpha < 255 ? 1 : 0;
                opaque += alpha == 255 ? 1 : 0;
            }
        }
        EXPECT_GT(opaque, 500);
        EXPECT_GT(partial, 0);
    }

    // Reprojecting an RGBA raster runs and keeps opaque cells.
    src.grid.origin_x = 500000.0;
    src.grid.origin_y = 5400040.0;
    TransformRequest request;
    request.target = utm(33);
    const GeoRaster<std::uint8_t> moved = elevation::transform_raster(src, utm(32), request);
    int seen = 0;
    for (std::size_t i = 3; i < moved.data.size(); i += 4) {
        seen += moved.data[i] == 255 ? 1 : 0;
    }
    EXPECT_GT(seen, 300);
}

TEST(TransformRaster, TaskAddsANewAssetAndKeepsTheSource) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("c");
    document.set_active_chunk_id(chunk.id());
    ElevationAsset& asset = chunk.add_elevation("base");
    asset.data->raster = make_dem(40, 40, 0.0, 40.0, 1.0, ramp);
    const GeoRaster<float> before = asset.data->raster;
    const std::int32_t source_id = asset.id;

    Params params = make_params(builtin_registry().require("TransformRaster"));
    params.set("resolution_x", ParamValue{0.5});
    params.set("method", ParamValue{std::string("cubic")});
    params.set("clip_to_boundary", ParamValue{true});
    params.set("boundary", ParamValue{std::string("5,5;35,5;35,35;5,35")});
    run_task(builtin_registry(), document, "TransformRaster", params);

    ASSERT_EQ(chunk.elevations().size(), 2U);
    EXPECT_EQ(chunk.elevations().front().id, source_id);
    EXPECT_EQ(chunk.elevations().front().data->raster, before);
    const Elevation& made = *chunk.elevations().back().data;
    EXPECT_EQ(made.raster.grid.width, 80);
    EXPECT_EQ(made.raster.grid.height, 80);
    EXPECT_EQ(chunk.active_elevation_id(), chunk.elevations().back().id);
    EXPECT_EQ(made.raster.at(0, 0), kNodata);                // outside the polygon
    EXPECT_NEAR(static_cast<double>(made.raster.at(40, 40)),
                ramp(made.raster.grid.pixel_center(40, 40).x(),
                     made.raster.grid.pixel_center(40, 40).y()),
                1e-3);

    Params bad = make_params(builtin_registry().require("TransformRaster"));
    bad.set("method", ParamValue{std::string("lanczos")});
    EXPECT_THROW(run_task(builtin_registry(), document, "TransformRaster", bad), ValueError);
    Params no_boundary = make_params(builtin_registry().require("TransformRaster"));
    no_boundary.set("clip_to_boundary", ParamValue{true});
    EXPECT_THROW(run_task(builtin_registry(), document, "TransformRaster", no_boundary),
                 ValueError);
    Params missing = make_params(builtin_registry().require("TransformRaster"));
    missing.set("asset_id", ParamValue{std::int64_t{9999}});
    EXPECT_THROW(run_task(builtin_registry(), document, "TransformRaster", missing), ValueError);
}

}  // namespace alphashape
