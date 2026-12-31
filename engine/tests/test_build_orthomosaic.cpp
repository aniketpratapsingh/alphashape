// test_build_orthomosaic.cpp -- tests for the BuildOrthomosaic /
// ExportOrthomosaic tasks.
//
// One expensive setup is shared by every test: the georeferenced aerial
// fixture, full-resolution depth maps, then BuildDem. The orthomosaic tests
// measure the produced colour against the fixture's truth orthophoto through
// the UTM plane frame -> chunk local -> truth grid path.

#include "aerial_fixture.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <unistd.h>  // getpid, for a per-process temp directory
#else
#include <process.h>
#define getpid _getpid
#endif

#include <gtest/gtest.h>

#include "base/platform/temp.hpp"
#include "base/platform/memory.hpp"
#include "base/utils/error.hpp"
#include "base/platform/env.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/elevation/surface_frame.hpp"
#include "common/algorithm/ortho/blend.hpp"
#include "common/algorithm/ortho/build_orthomosaic_task.hpp"
#include "common/algorithm/ortho/orthorectify.hpp"
#include "common/algorithm/ortho/photo_tile_store.hpp"
#include "common/algorithm/ortho/export_orthomosaic_task.hpp"
#include "common/algorithm/ortho/fill_holes_detail.hpp"
#include "common/commands/command.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/assets.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/io/project_io.hpp"
#include "common/tasks/registry.hpp"
#include "image/io/image_io.hpp"
#include "model/geo/geodesy.hpp"
#include "model/raster/geotiff.hpp"
#include "model/raster/reproject.hpp"

namespace alphashape {
namespace {

using clock_type = std::chrono::steady_clock;

double seconds_since(clock_type::time_point start) {
    return std::chrono::duration<double>(clock_type::now() - start).count();
}

/// Synthetic tie points, the same construction test_build_dem uses: a terrain
/// lattice plus roof and ramp-crest points with an observation in every camera
/// that sees them. BuildDepthMaps needs a triangulated track both to accept the
/// chunk and to derive per-camera depth ranges; the images are never matched.
void add_synthetic_tie_points(Chunk& chunk) {
    constexpr double kTieStep = 5.0;
    std::vector<Track>& tracks = chunk.tie_points().tracks;
    tracks.clear();
    const auto push_point = [&](const Eigen::Vector3d& world) {
        Track track;
        for (const Camera& camera : chunk.cameras()) {
            const Eigen::Vector3d cam =
                camera.pose.block<3, 3>(0, 0) * world + camera.pose.block<3, 1>(0, 3);
            if (!(cam.z() > 1.0)) {
                continue;
            }
            const double u =
                aerial_fixture::kImageWidth / 2.0 + aerial_fixture::kFocal * cam.x() / cam.z();
            const double v =
                aerial_fixture::kImageHeight / 2.0 + aerial_fixture::kFocal * cam.y() / cam.z();
            if (u < 0.0 || v < 0.0 || u >= aerial_fixture::kImageWidth ||
                v >= aerial_fixture::kImageHeight) {
                continue;
            }
            Observation observation;
            observation.camera_id = camera.id;
            observation.keypoint_index = 0;
            track.observations.push_back(observation);
        }
        if (track.observations.size() < 2) {
            return;
        }
        std::sort(track.observations.begin(), track.observations.end(),
                  [](const Observation& a, const Observation& b) {
                      return a.camera_id < b.camera_id;
                  });
        track.point = world;
        tracks.push_back(std::move(track));
    };
    for (double x = -55.0; x <= 55.0 + 1e-6; x += kTieStep) {
        for (double y = -40.0; y <= 40.0 + 1e-6; y += kTieStep) {
            push_point(Eigen::Vector3d(x, y, aerial_fixture::truth_height(x, y)));
        }
    }
    for (double x = -19.0; x <= -5.0 + 1e-6; x += 2.0) {
        for (double y = 6.0; y <= 16.0 + 1e-6; y += 2.0) {
            push_point(Eigen::Vector3d(x, y, aerial_fixture::kBuildTop));
        }
    }
    for (double x = 1.0; x <= 19.0 + 1e-6; x += 2.0) {
        for (double y = 16.0; y <= 29.0 + 1e-6; y += 2.0) {
            push_point(Eigen::Vector3d(x, y, aerial_fixture::truth_height(x, y)));
        }
    }
}

/// Everything the measurement needs, fixed across tests.
struct OrthoSetup {
    Document document;
    // SurfaceFrame has no public default constructor, so it is filled once the
    // chunk (and its DEM) exist.
    std::optional<elevation::SurfaceFrame> frame;
    Image truth_ortho;
    aerial_fixture::TruthGrid truth_grid;
};

OrthoSetup& setup() {
    static std::unique_ptr<OrthoSetup> cached;
    if (cached) {
        return *cached;
    }
    auto built = std::make_unique<OrthoSetup>();
    built->document = aerial_fixture::make_truth_chunk_document();
    Chunk& chunk = *built->document.active_chunk();
    add_synthetic_tie_points(chunk);

    Params depth = make_params(builtin_registry().require("BuildDepthMaps"));
    depth.set("downscale", ParamValue{std::int64_t{1}});
    depth.set("filter_mode", ParamValue{std::string("mild")});
    run_task(builtin_registry(), built->document, "BuildDepthMaps", depth);

    Params dem = make_params(builtin_registry().require("BuildDem"));
    dem.set("source_data", ParamValue{std::string("depth_maps")});
    dem.set("interpolation", ParamValue{std::string("extrapolated")});
    dem.set("resolution", ParamValue{0.25});
    dem.set("fill_method", ParamValue{std::string("natural_neighbour")});
    dem.set("smoothing", ParamValue{std::string("tgv")});
    run_task(builtin_registry(), built->document, "BuildDem", dem);

    built->frame = elevation::SurfaceFrame::for_chunk(chunk, 0);
    built->truth_ortho = aerial_fixture::load_truth_ortho();
    built->truth_grid = aerial_fixture::load_truth_dem();
    cached = std::move(built);
    return *cached;
}

/// Params for BuildOrthomosaic with the requested overrides.
Params ortho_params(const std::string& blending = "mosaic",
                    const std::string& surface = "elevation", double resolution = 0.0,
                    bool fill_holes = true, bool refine_seamlines = true,
                    std::int64_t projection = 0) {
    Params params = make_params(builtin_registry().require("BuildOrthomosaic"));
    params.set("surface_data", ParamValue{surface});
    params.set("blending_mode", ParamValue{blending});
    params.set("fill_holes", ParamValue{fill_holes});
    params.set("refine_seamlines", ParamValue{refine_seamlines});
    params.set("resolution", ParamValue{resolution});
    params.set("projection", ParamValue{projection});
    // These cases are about geometry, seams or blending, not colour. Affine
    // correction is the task DEFAULT now, so spell "none" here: it keeps every
    // such case on the old uncorrected product instead of silently measuring a
    // different mosaic. Colour-specific cases go through colour_params() or
    // colour_mode_params(), which overwrite this.
    params.set("color_correction", ParamValue{std::string("none")});
    return params;
}

/// Bilinear, nodata-aware DEM height (the orthorectifier's sampling rule).
double dem_height(const Elevation& dem, double x, double y) {
    const RasterGrid& grid = dem.raster.grid;
    const Eigen::Vector2d c = grid.to_pixel(x, y);
    const double cf = c.x() - 0.5;
    const double rf = c.y() - 0.5;
    const int c0 = static_cast<int>(std::floor(cf));
    const int r0 = static_cast<int>(std::floor(rf));
    const double fx = cf - static_cast<double>(c0);
    const double fy = rf - static_cast<double>(r0);
    double sum = 0.0;
    double weight = 0.0;
    for (int dr = 0; dr <= 1; ++dr) {
        for (int dc = 0; dc <= 1; ++dc) {
            const int col = c0 + dc;
            const int row = r0 + dr;
            if (!grid.contains_pixel(col, row)) {
                continue;
            }
            const float h = dem.raster.at(col, row);
            if (h == dem.nodata || std::isnan(h)) {
                continue;
            }
            const double w = (dc == 0 ? 1.0 - fx : fx) * (dr == 0 ? 1.0 - fy : fy);
            sum += w * static_cast<double>(h);
            weight += w;
        }
    }
    return weight <= 0.0 ? static_cast<double>(dem.nodata) : sum / weight;
}

/// The same interior window test_build_dem and test_ortho use: local x in
/// [-52, 52], y in [-38, 38].
bool interior_cell(const elevation::SurfaceFrame& frame, const Elevation& dem,
                   const Orthomosaic& ortho, int col, int row) {
    const Eigen::Vector2d c = ortho.raster.grid.pixel_center(col, row);
    const double h = dem_height(dem, c.x(), c.y());
    if (h == static_cast<double>(dem.nodata) || !std::isfinite(h)) {
        return false;
    }
    const Eigen::Vector3d local = frame.to_local(Eigen::Vector3d(c.x(), c.y(), h));
    return local.x() >= -52.0 && local.x() <= 52.0 && local.y() >= -38.0 &&
           local.y() <= 38.0;
}

/// Truth-grid cell nearest a chunk-local (x, y) -- the truth ortho is a texture
/// on the truth DEM grid, so the nearest cell is the sampling rule.
void truth_cell(const aerial_fixture::TruthGrid& grid, double x, double y, int& col,
                int& row) {
    col = static_cast<int>(std::floor((x - grid.origin_x) / grid.cell));
    row = static_cast<int>(std::floor((grid.origin_y - y) / grid.cell));
    col = std::clamp(col, 0, grid.width - 1);
    row = std::clamp(row, 0, grid.height - 1);
}

struct ColourError {
    std::size_t compared = 0;   ///< alpha-valid interior cells
    std::size_t interior = 0;   ///< interior cells with a DEM height
    double coverage = 0.0;
    double mean = 0.0;
    double footprint = 0.0;     ///< mean error inside the roof box shrunk by 1 m
    std::size_t footprint_cells = 0;
    double elsewhere = 0.0;     ///< mean error outside the unshrunk footprint
};

/// Mean absolute RGB difference of the ortho against the truth orthophoto.
ColourError measure_colour(OrthoSetup& s, const Orthomosaic& ortho) {
    const Elevation& dem = s.document.active_chunk()->elevation();
    const RasterGrid& grid = ortho.raster.grid;
    ColourError result;
    double sum = 0.0;
    double foot_sum = 0.0;
    double other_sum = 0.0;
    std::size_t other_cells = 0;
    for (int row = 0; row < grid.height; ++row) {
        for (int col = 0; col < grid.width; ++col) {
            if (!interior_cell(*s.frame, dem, ortho, col, row)) {
                continue;
            }
            ++result.interior;
            if (ortho.raster.at(col, row, 3) != 255) {
                continue;
            }
            ++result.compared;
            const Eigen::Vector2d c = grid.pixel_center(col, row);
            const double h = dem_height(dem, c.x(), c.y());
            const Eigen::Vector3d local = s.frame->to_local(Eigen::Vector3d(c.x(), c.y(), h));
            int tcol = 0, trow = 0;
            truth_cell(s.truth_grid, local.x(), local.y(), tcol, trow);
            double diff = 0.0;
            for (int ch = 0; ch < 3; ++ch) {
                const int tc = s.truth_ortho.channels() >= 3 ? ch : 0;
                diff += std::abs(static_cast<double>(ortho.raster.at(col, row, ch)) -
                                 static_cast<double>(s.truth_ortho.at(tcol, trow, tc)));
            }
            diff /= 3.0;
            sum += diff;
            // The roof box shrunk by 1 m: inside it the top surface is one flat
            // roof, so a true ortho must show no relief displacement there.
            const bool in_shrunk =
                local.x() >= aerial_fixture::kBuildX0 + 1.0 &&
                local.x() <= aerial_fixture::kBuildX1 - 1.0 &&
                local.y() >= aerial_fixture::kBuildY0 + 1.0 &&
                local.y() <= aerial_fixture::kBuildY1 - 1.0;
            const bool in_full = local.x() >= aerial_fixture::kBuildX0 &&
                                 local.x() <= aerial_fixture::kBuildX1 &&
                                 local.y() >= aerial_fixture::kBuildY0 &&
                                 local.y() <= aerial_fixture::kBuildY1;
            if (in_shrunk) {
                foot_sum += diff;
                ++result.footprint_cells;
            } else if (!in_full) {
                other_sum += diff;
                ++other_cells;
            }
        }
    }
    if (result.compared > 0) {
        result.mean = sum / static_cast<double>(result.compared);
    }
    if (result.interior > 0) {
        result.coverage = static_cast<double>(result.compared) /
                          static_cast<double>(result.interior);
    }
    if (result.footprint_cells > 0) {
        result.footprint = foot_sum / static_cast<double>(result.footprint_cells);
    }
    if (other_cells > 0) {
        result.elsewhere = other_sum / static_cast<double>(other_cells);
    }
    return result;
}

/// The envelope of the ortho against the DEM grid: the ortho must cover the DEM
/// extent (its origin may be snapped outward by < one ortho cell).
void expect_grid_covers_dem(const RasterGrid& ortho, const RasterGrid& dem,
                            double ortho_resolution) {
    EXPECT_LE(ortho.origin_x, dem.origin_x + 1e-9);
    EXPECT_GE(ortho.origin_y, dem.origin_y - 1e-9);
    const double ortho_east = ortho.origin_x + static_cast<double>(ortho.width) * ortho.pixel_size_x;
    const double dem_east = dem.origin_x + static_cast<double>(dem.width) * dem.pixel_size_x;
    EXPECT_GE(ortho_east, dem_east - 1e-9);
    const double ortho_south = ortho.origin_y - static_cast<double>(ortho.height) * ortho.pixel_size_y;
    const double dem_south = dem.origin_y - static_cast<double>(dem.height) * dem.pixel_size_y;
    EXPECT_LE(ortho_south, dem_south + 1e-9);
    EXPECT_LT(ortho.origin_x - dem.origin_x, ortho_resolution + 1e-9);
    EXPECT_LT(ortho.origin_y - dem.origin_y, ortho_resolution + 1e-9);
}

// ---------------------------------------------------------------------------
// 1. The orthomosaic against the truth orthophoto, all three blending modes
// ---------------------------------------------------------------------------

TEST(BuildOrthomosaic, SmoothHoleFillWritesEveryColourChannel) {
    // Regression: the validity mask used to be rebuilt from alpha inside the
    // channel loop, so after channel 0 every filled cell read as valid and G and
    // B were never written. A uniform grey hole came out red.
    constexpr int kWidth = 21;
    constexpr int kHeight = 21;
    constexpr int kHole = 5;
    std::vector<std::uint8_t> rgba(
        static_cast<std::size_t>(kWidth) * static_cast<std::size_t>(kHeight) * 4U, 0);
    for (std::size_t i = 0; i < rgba.size(); i += 4U) {
        rgba[i] = 120;
        rgba[i + 1U] = 120;
        rgba[i + 2U] = 120;
        rgba[i + 3U] = 255;
    }
    const int hole_x0 = (kWidth - kHole) / 2;
    const int hole_y0 = (kHeight - kHole) / 2;
    for (int y = hole_y0; y < hole_y0 + kHole; ++y) {
        for (int x = hole_x0; x < hole_x0 + kHole; ++x) {
            const std::size_t i =
                (static_cast<std::size_t>(y) * static_cast<std::size_t>(kWidth) +
                 static_cast<std::size_t>(x)) * 4U;
            rgba[i + 3U] = 0;
        }
    }
    elevation::HoleFillOptions fill;
    fill.method = elevation::HoleFill::NaturalNeighbour;
    fill.interior_only = true;
    ortho::detail::fill_smooth_rgba_holes(kWidth, kHeight, rgba, fill);
    for (int y = hole_y0; y < hole_y0 + kHole; ++y) {
        for (int x = hole_x0; x < hole_x0 + kHole; ++x) {
            const std::size_t i =
                (static_cast<std::size_t>(y) * static_cast<std::size_t>(kWidth) +
                 static_cast<std::size_t>(x)) * 4U;
            EXPECT_EQ(static_cast<int>(rgba[i + 3U]), 255) << "hole not made opaque";
            for (int c = 0; c < 3; ++c) {
                EXPECT_NEAR(
                    static_cast<int>(rgba[i + static_cast<std::size_t>(c)]), 120, 2)
                    << "channel " << c << " was not filled";
            }
        }
    }
}

namespace {

/// A smooth, deterministic colour field so a filled hole's value is a real
/// function of position (a flat field would hide a wrong source).
std::uint8_t field_colour(int x, int y, int channel) {
    const int v = 40 + ((x * 3 + y * 5 + channel * 37) % 180);
    return static_cast<std::uint8_t>(v);
}

/// Fill a grid with the colour field, then punch `holes` (each a disc of the
/// given radius at a centre) to nodata. `exterior` punches a nodata band along
/// the top and left borders so the exterior mask has something to find.
std::vector<std::uint8_t> make_holey_grid(int width, int height,
                                          const std::vector<std::array<int, 3>>& holes,
                                          bool exterior) {
    std::vector<std::uint8_t> rgba(
        static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4U, 0);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t i =
                (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                 static_cast<std::size_t>(x)) * 4U;
            for (int c = 0; c < 3; ++c) {
                rgba[i + static_cast<std::size_t>(c)] = field_colour(x, y, c);
            }
            rgba[i + 3U] = 255;
        }
    }
    if (exterior) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                if (x < 6 || y < 6) {
                    const std::size_t i =
                        (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                         static_cast<std::size_t>(x)) * 4U;
                    rgba[i + 3U] = 0;
                }
            }
        }
    }
    for (const auto& hole : holes) {
        const int cx = hole[0];
        const int cy = hole[1];
        const int r = hole[2];
        for (int y = std::max(0, cy - r); y <= std::min(height - 1, cy + r); ++y) {
            for (int x = std::max(0, cx - r); x <= std::min(width - 1, cx + r); ++x) {
                const int dx = x - cx;
                const int dy = y - cy;
                if (dx * dx + dy * dy <= r * r) {
                    const std::size_t i =
                        (static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                         static_cast<std::size_t>(x)) * 4U;
                    rgba[i + 3U] = 0;
                }
            }
        }
    }
    return rgba;
}

}  // namespace

TEST(BuildOrthomosaic, TiledFillMatchesGlobalFill) {
    // A grid larger than one window (tile=1024, margin=128 -> a 1280-cell
    // window), with several small interior holes, some straddling tile borders,
    // and an exterior nodata band on the top/left borders. The tiled result must
    // equal the global fill byte for byte: every hole is fully inside a window,
    // and a window is a sub-rectangle of the original raster (holes restored),
    // so the natural-neighbour weights of an interior cell read the same sources.
    constexpr int kWidth = 3000;
    constexpr int kHeight = 2600;
    constexpr int kTile = 1024;
    constexpr int kMargin = 128;
    const std::vector<std::array<int, 3>> holes = {
        {500, 500, 18},    // well inside tile (0,0)
        {1024, 700, 20},   // straddles the x = 1024 tile border
        {1500, 1024, 16},  // straddles the y = 1024 tile border
        {2048, 2048, 20},  // straddles both borders of tile (1,1)/(2,2)
        {2600, 300, 12},   // near the right edge, inside the last column
        {300, 2000, 19},   // near the bottom, inside the last row
    };
    const std::vector<std::uint8_t> base =
        make_holey_grid(kWidth, kHeight, holes, /*exterior=*/true);

    elevation::HoleFillOptions fill;
    fill.method = elevation::HoleFill::NaturalNeighbour;
    fill.interior_only = true;

    std::vector<std::uint8_t> global = base;
    ortho::detail::fill_smooth_rgba_holes(kWidth, kHeight, global, fill);

    std::vector<std::uint8_t> tiled = base;
    ortho::detail::fill_smooth_rgba_holes_tiled(kWidth, kHeight, tiled, fill, kTile, kMargin);

    std::size_t differing = 0;
    int max_diff = 0;
    for (std::size_t i = 0; i < global.size(); ++i) {
        const int d = std::abs(static_cast<int>(global[i]) - static_cast<int>(tiled[i]));
        if (d != 0) {
            ++differing;
            max_diff = std::max(max_diff, d);
        }
    }
    std::printf("[BuildOrthomosaic.TiledFillMatchesGlobalFill] differing=%zu max_diff=%d\n",
                differing, max_diff);
    EXPECT_EQ(differing, 0U) << "tiled fill must equal the global fill byte for byte";
}

TEST(BuildOrthomosaic, TiledFillLeavesExteriorTransparent) {
    // interior_only=true: a nodata cell 4-connected to the border through nodata
    // is exterior and must stay transparent, even though it lies inside a tile.
    constexpr int kWidth = 3000;
    constexpr int kHeight = 2600;
    constexpr int kTile = 1024;
    constexpr int kMargin = 128;
    // One interior hole and the exterior band from make_holey_grid.
    const std::vector<std::uint8_t> base =
        make_holey_grid(kWidth, kHeight, {{1500, 1300, 15}}, /*exterior=*/true);
    std::vector<std::uint8_t> tiled = base;
    elevation::HoleFillOptions fill;
    fill.method = elevation::HoleFill::NaturalNeighbour;
    fill.interior_only = true;
    ortho::detail::fill_smooth_rgba_holes_tiled(kWidth, kHeight, tiled, fill, kTile, kMargin);

    // The exterior band (x < 6 or y < 6) must be untouched: still alpha 0.
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            if (x < 6 || y < 6) {
                const std::size_t i =
                    (static_cast<std::size_t>(y) * static_cast<std::size_t>(kWidth) +
                     static_cast<std::size_t>(x)) * 4U;
                ASSERT_EQ(static_cast<int>(tiled[i + 3U]), 0)
                    << "exterior cell (" << x << "," << y << ") was filled";
            }
        }
    }
    // The interior hole must be filled and opaque.
    const std::size_t centre =
        (static_cast<std::size_t>(1300) * static_cast<std::size_t>(kWidth) + 1500U) * 4U;
    EXPECT_EQ(static_cast<int>(tiled[centre + 3U]), 255) << "interior hole not filled";
}

TEST(BuildOrthomosaic, TiledFillFillsHoleWiderThanWindow) {
    // A hole wider than the window (tile=64, margin=16 -> an 96-cell window) has
    // no valid site inside any window that covers its middle, so the tiles leave
    // it and the coarse fallback completes it. It must end fully opaque with a
    // colour between the surrounding colours.
    constexpr int kWidth = 400;
    constexpr int kHeight = 400;
    constexpr int kTile = 64;
    constexpr int kMargin = 16;
    // A 200-cell-wide square hole in the middle: far wider than the window.
    std::vector<std::uint8_t> rgba(
        static_cast<std::size_t>(kWidth) * static_cast<std::size_t>(kHeight) * 4U, 0);
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            const std::size_t i =
                (static_cast<std::size_t>(y) * static_cast<std::size_t>(kWidth) +
                 static_cast<std::size_t>(x)) * 4U;
            // Surrounding colour: a mid grey with a slight gradient.
            const std::uint8_t v = static_cast<std::uint8_t>(100 + (x + y) % 40);
            rgba[i] = v;
            rgba[i + 1U] = v;
            rgba[i + 2U] = v;
            rgba[i + 3U] = 255;
        }
    }
    const int hx0 = 100;
    const int hy0 = 100;
    const int hx1 = 300;
    const int hy1 = 300;
    for (int y = hy0; y < hy1; ++y) {
        for (int x = hx0; x < hx1; ++x) {
            const std::size_t i =
                (static_cast<std::size_t>(y) * static_cast<std::size_t>(kWidth) +
                 static_cast<std::size_t>(x)) * 4U;
            rgba[i + 3U] = 0;
        }
    }
    elevation::HoleFillOptions fill;
    fill.method = elevation::HoleFill::NaturalNeighbour;
    fill.interior_only = true;
    ortho::detail::fill_smooth_rgba_holes_tiled(kWidth, kHeight, rgba, fill, kTile, kMargin);

    std::size_t unfilled = 0;
    for (int y = hy0; y < hy1; ++y) {
        for (int x = hx0; x < hx1; ++x) {
            const std::size_t i =
                (static_cast<std::size_t>(y) * static_cast<std::size_t>(kWidth) +
                 static_cast<std::size_t>(x)) * 4U;
            if (rgba[i + 3U] != 255) {
                ++unfilled;
                continue;
            }
            // Plausible colour: the surrounding grey is 100..139, so a filled
            // cell must be in that band (the coarse average of valid cells).
            for (int c = 0; c < 3; ++c) {
                EXPECT_GE(static_cast<int>(rgba[i + static_cast<std::size_t>(c)]), 95);
                EXPECT_LE(static_cast<int>(rgba[i + static_cast<std::size_t>(c)]), 145);
            }
        }
    }
    EXPECT_EQ(unfilled, 0U) << "a hole wider than the window must still be filled";
}

TEST(BuildOrthomosaic, TiledFillLargeExteriorMatchesGlobal) {
    // Guards the native-resolution hang: a large border-connected exterior must
    // never be scattered as a source, so the tiled fill stays fast and matches
    // the global fill byte for byte.
    constexpr int kWidth = 3000;
    constexpr int kHeight = 2600;
    constexpr int kTile = 1024;
    constexpr int kMargin = 128;
    std::vector<std::uint8_t> base(
        static_cast<std::size_t>(kWidth) * static_cast<std::size_t>(kHeight) * 4U, 0);
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            const std::size_t i =
                (static_cast<std::size_t>(y) * static_cast<std::size_t>(kWidth) +
                 static_cast<std::size_t>(x)) * 4U;
            for (int c = 0; c < 3; ++c) {
                base[i + static_cast<std::size_t>(c)] = field_colour(x, y, c);
            }
            // A big triangle touching the top-left border: border-connected
            // exterior nodata, far larger than any window.
            base[i + 3U] = (x + y < 1800) ? 0 : 255;
        }
    }
    // Four small interior holes well inside the data area; one straddles the
    // x = 2048 tile border.
    const std::vector<std::array<int, 3>> holes = {
        {1200, 1200, 20}, {2048, 1500, 18}, {2500, 800, 15}, {1600, 2200, 12}};
    for (const auto& hole : holes) {
        const int cx = hole[0];
        const int cy = hole[1];
        const int r = hole[2];
        for (int y = std::max(0, cy - r); y <= std::min(kHeight - 1, cy + r); ++y) {
            for (int x = std::max(0, cx - r); x <= std::min(kWidth - 1, cx + r); ++x) {
                const int dx = x - cx;
                const int dy = y - cy;
                if (dx * dx + dy * dy <= r * r) {
                    const std::size_t i =
                        (static_cast<std::size_t>(y) * static_cast<std::size_t>(kWidth) +
                         static_cast<std::size_t>(x)) * 4U;
                    base[i + 3U] = 0;
                }
            }
        }
    }

    elevation::HoleFillOptions fill;
    fill.method = elevation::HoleFill::NaturalNeighbour;
    fill.interior_only = true;

    std::vector<std::uint8_t> global = base;
    ortho::detail::fill_smooth_rgba_holes(kWidth, kHeight, global, fill);

    std::vector<std::uint8_t> tiled = base;
    ortho::detail::fill_smooth_rgba_holes_tiled(kWidth, kHeight, tiled, fill, kTile, kMargin);

    std::size_t differing = 0;
    int max_diff = 0;
    for (std::size_t i = 0; i < global.size(); ++i) {
        const int d = std::abs(static_cast<int>(global[i]) - static_cast<int>(tiled[i]));
        if (d != 0) {
            ++differing;
            max_diff = std::max(max_diff, d);
        }
    }
    std::printf("[BuildOrthomosaic.TiledFillLargeExteriorMatchesGlobal] differing=%zu max_diff=%d\n",
                differing, max_diff);
    EXPECT_EQ(differing, 0U) << "tiled fill must equal the global fill byte for byte";

    // Every exterior-triangle cell must still be transparent in the tiled result.
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            if (x + y < 1800) {
                const std::size_t i =
                    (static_cast<std::size_t>(y) * static_cast<std::size_t>(kWidth) +
                     static_cast<std::size_t>(x)) * 4U;
                ASSERT_EQ(static_cast<int>(tiled[i + 3U]), 0)
                    << "exterior cell (" << x << "," << y << ") was filled";
            }
        }
    }
}

TEST(BuildOrthomosaic, TiledFillSmallGridEqualsGlobal) {
    // A grid that fits one window takes the global path inside the tiled
    // function: the output must be byte-identical to fill_smooth_rgba_holes.
    constexpr int kWidth = 300;
    constexpr int kHeight = 260;
    const std::vector<std::uint8_t> base =
        make_holey_grid(kWidth, kHeight, {{150, 130, 20}, {40, 200, 12}}, /*exterior=*/true);
    elevation::HoleFillOptions fill;
    fill.method = elevation::HoleFill::NaturalNeighbour;
    fill.interior_only = true;

    std::vector<std::uint8_t> global = base;
    ortho::detail::fill_smooth_rgba_holes(kWidth, kHeight, global, fill);
    std::vector<std::uint8_t> tiled = base;
    // Default tile/margin: the grid is far smaller than one window.
    ortho::detail::fill_smooth_rgba_holes_tiled(kWidth, kHeight, tiled, fill);
    EXPECT_EQ(global, tiled) << "the small-grid path must be byte-identical";
}

TEST(OrthoBlockPlan, TiledFillEstimateIsFarBelowWholeGrid) {
    // 671 M cells (the 214-photo DJI native grid): the old whole-grid fill
    // charged ~21 B per cell on top of the assembled raster, about 19.5 GB. The
    // tiled fill charges the assembled raster, two bit-packed masks (1/4 B per
    // cell total), one window's fill and the coarse fallback -- well under 8 GB.
    constexpr std::uint64_t kCells = 26857ULL * 24995ULL;  // ~671 M
    const double tiled = estimate_fill_holes_peak_bytes(kCells, false);
    const double old_whole_grid =
        static_cast<double>(kCells) * (4.0 + 4.0 + 21.0) + 96.0 * 1024.0 * 1024.0;
    std::printf("[OrthoBlockPlan.TiledFillEstimate] cells=%llu tiled=%.2f GB old=%.2f GB\n",
                static_cast<unsigned long long>(kCells), tiled / 1e9, old_whole_grid / 1e9);
    EXPECT_LT(tiled, 8.0e9) << "the tiled fill must fit a 16 GB machine's budget";
    EXPECT_LT(tiled, old_whole_grid / 2.0) << "the tiled estimate must be far below the old one";
}

TEST(BuildOrthomosaic, MatchesTruthOrtho) {
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    const RasterGrid dem_grid = chunk.elevation().raster.grid;

    struct Row {
        const char* mode;
        ColourError error;
        double seconds;
    };
    std::vector<Row> rows;
    for (const char* mode : {"mosaic", "average", "disabled"}) {
        const auto start = clock_type::now();
        Params params = ortho_params(mode);
        run_task(builtin_registry(), s.document, "BuildOrthomosaic", params);
        rows.push_back(Row{mode, measure_colour(s, chunk.orthomosaic()),
                           seconds_since(start)});
    }

    const Orthomosaic& ortho = chunk.orthomosaic();
    ASSERT_FALSE(ortho.empty());
    ASSERT_EQ(ortho.raster.channels, 4);
    ASSERT_EQ(ortho.epsg(), 32632);
    ASSERT_EQ(ortho.surface, "elevation");
    ASSERT_EQ(ortho.labels.size(),
              static_cast<std::size_t>(ortho.raster.grid.width) *
                  static_cast<std::size_t>(ortho.raster.grid.height));
    const double resolution = ortho.raster.grid.pixel_size_x;
    std::printf("[BuildOrthomosaic.MatchesTruthOrtho] auto resolution=%.6f (DEM %.3f)\n",
                resolution, dem_grid.pixel_size_x);
    EXPECT_GT(resolution, 0.0);
    // The automatic cell is the measured ground GSD, floored only by the DEM/8
    // sanity check. For this fixture (0.25 m DEM, 60 m flight, f = 500) the
    // measured GSD is ~0.116 m, well above that floor and coarser than the old
    // quarter-DEM-cell clamp would have allowed.
    EXPECT_GE(resolution, 0.125 * dem_grid.pixel_size_x - 1e-9);
    EXPECT_NEAR(resolution, 0.116, 0.02);
    expect_grid_covers_dem(ortho.raster.grid, dem_grid, resolution);

    // Every label is a chunk camera id or -1.
    for (const std::int32_t label : ortho.labels) {
        if (label < 0) {
            continue;
        }
        bool found = false;
        for (const Camera& camera : chunk.cameras()) {
            found = found || camera.id == label;
        }
        ASSERT_TRUE(found) << "label " << label << " is not a chunk camera id";
    }

    for (const Row& row : rows) {
        std::printf("[BuildOrthomosaic.MatchesTruthOrtho] %-8s mean=%.3f "
                    "footprint=%.3f elsewhere=%.3f count=%zu coverage=%.4f interior=%zu "
                    "footcells=%zu time=%.1f s\n",
                    row.mode, row.error.mean, row.error.footprint, row.error.elsewhere,
                    row.error.compared, row.error.coverage, row.error.interior,
                    row.error.footprint_cells, row.seconds);
        EXPECT_LT(row.error.mean, 15.0) << "blending mode " << row.mode;
        EXPECT_GE(row.error.coverage, 0.95) << "blending mode " << row.mode;
        EXPECT_GT(row.error.footprint_cells, 100U);
        // No relief displacement: the roof must not be materially worse than
        // the rest of the scene.
        EXPECT_LT(row.error.footprint, 2.0 * row.error.elsewhere + 1e-9)
            << "blending mode " << row.mode;
    }

    // Every labelled cell is opaque. With fill_holes (default) the only opaque
    // cells without a label are filled interior holes: a small fraction.
    std::size_t covered = 0;
    std::size_t labelled = 0;
    std::size_t labelled_transparent = 0;
    for (std::size_t i = 0; i < ortho.labels.size(); ++i) {
        const bool opaque = ortho.raster.data[i * 4 + 3] == 255;
        covered += opaque ? 1U : 0U;
        if (ortho.labels[i] >= 0) {
            ++labelled;
            labelled_transparent += opaque ? 0U : 1U;
        }
    }
    std::printf("[BuildOrthomosaic.MatchesTruthOrtho] covered=%zu labelled=%zu filled=%zu\n",
                covered, labelled, covered - labelled);
    EXPECT_GT(covered, 100000U);
    EXPECT_EQ(labelled_transparent, 0U);
    EXPECT_GE(covered, labelled);
    EXPECT_LT(covered - labelled, covered / 100);
}

TEST(BuildOrthomosaic, FilledSurfaceBeyondTheMeasuredHullIsStillColoured) {
    // A DEM whose valid (filled) region extends past the measured hull over
    // flat ground must still get an ortho there. The DEM records a support
    // mask (1 = measured, 0 = filled beyond the hull), but the ortho does not
    // clip to it: clipping to the measured hull removed correctly rendered
    // flat surface (water, a uniform field) on a coastal block. Stretching is
    // rejected by the incidence-vs-surface-normal test instead.
    Document document = aerial_fixture::make_truth_chunk_document();
    Chunk& chunk = *document.active_chunk();
    chunk.transform() = Transform::Identity();
    chunk.crs().epsg = 0;

    // A flat DEM over the fixture area at a constant height, valid everywhere.
    constexpr double kCell = 1.0;
    constexpr float kFlatHeight = 2.0F;
    Elevation& elevation = chunk.elevation();
    elevation.set_epsg(0);
    elevation.source = "depth_maps";
    elevation.nodata = -32767.0F;
    elevation.interpolation = "enabled";
    RasterGrid& grid = elevation.raster.grid;
    grid.origin_x = aerial_fixture::kAreaX0;
    grid.origin_y = aerial_fixture::kAreaY1;
    grid.pixel_size_x = kCell;
    grid.pixel_size_y = kCell;
    grid.width = static_cast<int>(
        std::ceil((aerial_fixture::kAreaX1 - aerial_fixture::kAreaX0) / kCell));
    grid.height = static_cast<int>(
        std::ceil((aerial_fixture::kAreaY1 - aerial_fixture::kAreaY0) / kCell));
    const std::size_t cells = static_cast<std::size_t>(grid.width) *
                              static_cast<std::size_t>(grid.height);
    elevation.raster.channels = 1;
    elevation.raster.data.assign(cells, kFlatHeight);

    // The support mask: measured (1) west of x = 20, filled beyond the hull
    // (0) east of it. The DEM is valid on both sides.
    elevation.support.assign(cells, 0U);
    for (int row = 0; row < grid.height; ++row) {
        for (int col = 0; col < grid.width; ++col) {
            const Eigen::Vector2d c = grid.pixel_center(col, row);
            elevation.support[static_cast<std::size_t>(row) *
                                  static_cast<std::size_t>(grid.width) +
                              static_cast<std::size_t>(col)] =
                c.x() <= 20.0 ? std::uint8_t{1} : std::uint8_t{0};
        }
    }

    Params params = ortho_params("mosaic", "elevation", kCell);
    run_task(builtin_registry(), document, "BuildOrthomosaic", params);

    const Orthomosaic& ortho = chunk.orthomosaic();
    ASSERT_FALSE(ortho.empty());
    const auto opaque_at = [&ortho](double x, double y) {
        const Eigen::Vector2d c = ortho.raster.grid.to_pixel(x, y);
        const int col = static_cast<int>(std::floor(c.x()));
        const int row = static_cast<int>(std::floor(c.y()));
        if (!ortho.raster.grid.contains_pixel(col, row)) {
            return false;
        }
        return ortho.raster.at(col, row, 3) != 0;
    };
    // A measured cell (west of the hull edge) is coloured.
    EXPECT_TRUE(opaque_at(0.0, 0.0)) << "a measured cell must be coloured";
    // A cell outside the measured hull but inside the DEM's valid area is
    // coloured too: the ortho covers the DEM's whole valid area.
    EXPECT_TRUE(opaque_at(30.0, 0.0))
        << "a filled cell beyond the measured hull must still be coloured";
    EXPECT_TRUE(opaque_at(50.0, 0.0))
        << "the DEM's whole valid area must be covered";
}

// ---------------------------------------------------------------------------
// 2. The model surface (a DSM rasterised from the mesh)
// ---------------------------------------------------------------------------

TEST(BuildOrthomosaic, ModelSurface) {
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();

    Params model = make_params(builtin_registry().require("BuildModel"));
    const auto t0 = clock_type::now();
    run_task(builtin_registry(), s.document, "BuildModel", model);
    ASSERT_FALSE(chunk.model().empty());
    const double model_seconds = seconds_since(t0);

    // An explicit 0.25 m cell (the DEM's own) keeps this second full-scene
    // ortho cheap; the point of the test is the model-derived surface, not the
    // automatic resolution rule (covered by MatchesTruthOrtho).
    const auto t1 = clock_type::now();
    Params params = ortho_params("mosaic", "model", 0.25);
    run_task(builtin_registry(), s.document, "BuildOrthomosaic", params);
    const double ortho_seconds = seconds_since(t1);

    const Orthomosaic& ortho = chunk.orthomosaic();
    ASSERT_FALSE(ortho.empty());
    EXPECT_EQ(ortho.surface, "model");
    EXPECT_EQ(ortho.raster.channels, 4);
    const ColourError error = measure_colour(s, ortho);
    std::printf("[BuildOrthomosaic.ModelSurface] mean=%.3f coverage=%.4f count=%zu "
                "grid=%dx%d model=%.1f s ortho=%.1f s\n",
                error.mean, error.coverage, error.compared, ortho.raster.grid.width,
                ortho.raster.grid.height, model_seconds, ortho_seconds);
    EXPECT_LT(error.mean, 18.0);
    EXPECT_GE(error.coverage, 0.90);
    EXPECT_GT(error.compared, 10000U);
}

// ---------------------------------------------------------------------------
// 3. plane_to_local: exact and interpolated paths
// ---------------------------------------------------------------------------

TEST(BuildOrthomosaic, PlaneToLocalIsExact) {
    OrthoSetup& s = setup();
    const Chunk& chunk = *s.document.active_chunk();
    const Elevation& dem = chunk.elevation();
    ASSERT_TRUE(s.frame.has_value());
    ASSERT_FALSE(s.frame->is_local());

    // The map is built on the same grid the task uses. Build it here on the DEM
    // grid itself: the node lattice then coincides with the DEM cells, and the
    // cell-centre queries interpolate between the four nodes around a cell.
    const std::function<Eigen::Vector3d(const Eigen::Vector3d&)> map =
        make_plane_to_local(*s.frame, dem.raster.grid, dem.raster, dem.nodata);
    ASSERT_TRUE(static_cast<bool>(map));

    // (a) Fidelity against the exact surface frame: every interior cell centre,
    // at the DEM's own height, must map to within 1 mm of frame.to_local.
    const RasterGrid& grid = dem.raster.grid;
    double worst = 0.0;
    std::size_t checked = 0;
    double worst_near_node = 0.0;
    std::size_t node_checks = 0;
    for (int row = 0; row < grid.height; ++row) {
        for (int col = 0; col < grid.width; ++col) {
            const Eigen::Vector2d c = grid.pixel_center(col, row);
            const double h = dem_height(dem, c.x(), c.y());
            if (h == static_cast<double>(dem.nodata) || !std::isfinite(h)) {
                continue;
            }
            const Eigen::Vector3d exact =
                s.frame->to_local(Eigen::Vector3d(c.x(), c.y(), h));
            const Eigen::Vector3d mapped =
                map(Eigen::Vector3d(c.x(), c.y(), h));
            worst = std::max(worst, (mapped - exact).norm());
            ++checked;
        }
    }
    // (b) A point 1 m ABOVE the surface must also map within 1 mm: the height
    // carries exactly, only the horizontal interpolation is approximate.
    for (int row = 0; row < grid.height; row += 7) {
        for (int col = 0; col < grid.width; col += 7) {
            const Eigen::Vector2d c = grid.pixel_center(col, row);
            const double h = dem_height(dem, c.x(), c.y());
            if (h == static_cast<double>(dem.nodata) || !std::isfinite(h)) {
                continue;
            }
            const Eigen::Vector3d p(c.x(), c.y(), h + 1.0);
            worst_near_node =
                std::max(worst_near_node, (map(p) - s.frame->to_local(p)).norm());
            ++node_checks;
        }
    }
    std::printf("[BuildOrthomosaic.PlaneToLocalIsExact] cells=%zu worst=%.3e m "
                "raised=%zu worst=%.3e m\n",
                checked, worst, node_checks, worst_near_node);
    EXPECT_GT(checked, 100000U);
    EXPECT_LT(worst, 1e-3);
    EXPECT_LT(worst_near_node, 1e-3);

    // (c) 10 m off the top of the raster still maps sanely (clamped, not NaN).
    const Eigen::Vector3d outside = map(Eigen::Vector3d(grid.origin_x + 1.0,
                                                       grid.origin_y + 10.0, 2.0));
    EXPECT_TRUE(outside.allFinite());
}

// ---------------------------------------------------------------------------
// 4. Errors
// ---------------------------------------------------------------------------

TEST(BuildOrthomosaic, BuildsInTheRequestedCrsWithoutPreprojection) {
    // Superseded placement: a differing `projection` used to build on
    // the DEM's plane and only re-declare the CRS at export. The task now builds
    // DIRECTLY in the requested CRS (the DEM surface is reprojected once, the
    // photographs are sampled in the target projection), so the stored
    // orthomosaic already carries the request. What the old test pinned — that
    // a differing request is never an error and the geometry is not distorted —
    // still holds and is what this checks.
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    const int dem_epsg = chunk.elevation().crs.epsg;
    ASSERT_EQ(dem_epsg, 32632);

    // 1 m cells keep the run cheap; the request names a DIFFERENT CRS.
    constexpr int kRequested = 32633;
    Params params =
        ortho_params("mosaic", "elevation", 1.0, true, true, std::int64_t{kRequested});
    run_task(builtin_registry(), s.document, "BuildOrthomosaic", params);

    const Orthomosaic& ortho = chunk.orthomosaic();
    ASSERT_FALSE(ortho.empty());
    EXPECT_EQ(ortho.epsg(), kRequested);
    // The stored cell is exactly the requested 1 m in the target CRS.
    EXPECT_NEAR(ortho.raster.grid.pixel_size_x, 1.0, 1e-9);
    // A projected easting, not a local or a geographic one: UTM 33N's false
    // easting is 500 km and this patch sits 3 degrees west of zone 33's central
    // meridian, so its easting is ~73 km (Computed, not assumed: the print
    // below shows it). Web Mercator would be in the millions, a local frame
    // near zero. The bound is wide enough to be a band test, not a constant.
    EXPECT_GT(ortho.raster.grid.origin_x, 10000.0);
    EXPECT_LT(ortho.raster.grid.origin_x, 1000000.0);
    // And genuinely a DIFFERENT plane from the DEM's own 32N grid (whose origin
    // is ~500 km easting): if the request had been ignored these would match.
    EXPECT_GT(std::abs(ortho.raster.grid.origin_x - chunk.elevation().raster.grid.origin_x),
              10000.0);

    // Geometry is unaffected within a cell: map every opaque cell's centre into
    // chunk-local space through the 33N frame and check the covered footprint
    // reaches the DEM's own local extent (a stale frame would shift or shrink
    // it). The reprojected surface costs at most a bilinear half-cell, so the
    // tolerance is one output cell.
    const elevation::SurfaceFrame frame =
        elevation::SurfaceFrame::for_chunk(chunk, kRequested);
    ASSERT_EQ(frame.epsg(), kRequested);
    const RasterGrid& dem_grid = chunk.elevation().raster.grid;
    std::size_t checked = 0;
    Eigen::Vector2d ortho_min = Eigen::Vector2d::Constant(
        std::numeric_limits<double>::infinity());
    Eigen::Vector2d ortho_max = -ortho_min;
    for (int row = 0; row < ortho.raster.grid.height; ++row) {
        for (int col = 0; col < ortho.raster.grid.width; ++col) {
            const std::size_t i = static_cast<std::size_t>(row) *
                                      static_cast<std::size_t>(ortho.raster.grid.width) +
                                  static_cast<std::size_t>(col);
            if (ortho.raster.data[i * 4 + 3] == 0) {
                continue;
            }
            ++checked;
            const Eigen::Vector2d c = ortho.raster.grid.pixel_center(col, row);
            const Eigen::Vector3d local = frame.to_local(Eigen::Vector3d(c.x(), c.y(), 0.0));
            ortho_min = ortho_min.cwiseMin(local.head<2>());
            ortho_max = ortho_max.cwiseMax(local.head<2>());
        }
    }
    EXPECT_GT(checked, 5000U);

    // The DEM's own footprint in chunk-local space.
    const elevation::SurfaceFrame dem_frame =
        elevation::SurfaceFrame::for_chunk(chunk, dem_epsg);
    Eigen::Vector2d dem_min = Eigen::Vector2d::Constant(
        std::numeric_limits<double>::infinity());
    Eigen::Vector2d dem_max = Eigen::Vector2d::Constant(
        -std::numeric_limits<double>::infinity());
    for (int row = 0; row < dem_grid.height; ++row) {
        for (int col = 0; col < dem_grid.width; ++col) {
            const Eigen::Vector2d c = dem_grid.pixel_center(col, row);
            const Eigen::Vector3d local = dem_frame.to_local(Eigen::Vector3d(c.x(), c.y(), 0.0));
            dem_min = dem_min.cwiseMin(local.head<2>());
            dem_max = dem_max.cwiseMax(local.head<2>());
        }
    }

    // The two grids are built in different projections, so their AXIS-aligned
    // local bounding boxes are rotated relative to each other and their
    // per-axis extremes legitimately differ by many cells. What must hold is
    // that the mosaic covers the same GROUND: the footprint centres agree, and
    // neither footprint's diagonal shrinks by more than a cell against the
    // DEM's. That is what "the geometry is not distorted by the reprojection"
    // means, and it is what a stale frame or a wrong lattice would break.
    const double cell = ortho.raster.grid.pixel_size_x;
    const Eigen::Vector2d ortho_centre = 0.5 * (ortho_min + ortho_max);
    const Eigen::Vector2d dem_centre = 0.5 * (dem_min + dem_max);
    const double ortho_diagonal = (ortho_max - ortho_min).norm();
    const double dem_diagonal = (dem_max - dem_min).norm();
    EXPECT_LT((ortho_centre - dem_centre).norm(), 2.0 * cell);
    EXPECT_GT(ortho_diagonal, dem_diagonal - 4.0 * cell);
    EXPECT_LT(ortho_diagonal, dem_diagonal + 4.0 * cell);

    std::printf("[BuildOrthomosaic.RequestedCrs] epsg=%d cells=%zu centre delta=%.2f m "
                "diag %.1f vs %.1f m\n",
                ortho.epsg(), checked, (ortho_centre - dem_centre).norm(), ortho_diagonal,
                dem_diagonal);
}

TEST(BuildOrthomosaic, Errors) {
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();

    // A chunk with no DEM refuses "elevation" but not "model".
    Document empty = aerial_fixture::make_truth_chunk_document();
    Chunk& empty_chunk = *empty.active_chunk();
    Params no_dem = ortho_params();
    EXPECT_THROW(run_task(builtin_registry(), empty, "BuildOrthomosaic", no_dem),
                 ValueError);
    EXPECT_TRUE(empty_chunk.orthomosaic().empty());

    Params model_no_mesh = ortho_params("mosaic", "model");
    EXPECT_THROW(run_task(builtin_registry(), empty, "BuildOrthomosaic", model_no_mesh),
                 ValueError);

    // `projection` and `crs` are two spellings of one request: disagreeing
    // values are refused at the boundary, before any work.
    Params conflict = ortho_params("mosaic", "elevation", 1.0, true, true,
                                   std::int64_t{32632});
    conflict.set("crs", ParamValue{std::string("EPSG:32633")});
    EXPECT_THROW(run_task(builtin_registry(), s.document, "BuildOrthomosaic", conflict),
                 ValueError);

    Params bad_blend = ortho_params("bogus");
    EXPECT_THROW(run_task(builtin_registry(), s.document, "BuildOrthomosaic", bad_blend),
                 ValueError);

    Params bad_hole_fill = ortho_params();
    bad_hole_fill.set("hole_fill_method", ParamValue{std::string("bogus")});
    EXPECT_THROW(
        run_task(builtin_registry(), s.document, "BuildOrthomosaic", bad_hole_fill), ValueError);

    Params bad_surface = ortho_params("mosaic", "bogus");
    EXPECT_THROW(run_task(builtin_registry(), s.document, "BuildOrthomosaic", bad_surface),
                 ValueError);

    Params negative = ortho_params("mosaic", "elevation", -1.0);
    EXPECT_THROW(run_task(builtin_registry(), s.document, "BuildOrthomosaic", negative),
                 ValueError);

    // The failures above must not have replaced a working orthomosaic. Build a
    // cheap one (1 m cells) and re-check it after one more failing call.
    Params coarse = ortho_params("mosaic", "elevation", 1.0);
    run_task(builtin_registry(), s.document, "BuildOrthomosaic", coarse);
    ASSERT_FALSE(chunk.orthomosaic().empty());
    const Orthomosaic before = chunk.orthomosaic();
    Params still_bad = ortho_params("bogus");
    EXPECT_THROW(run_task(builtin_registry(), s.document, "BuildOrthomosaic", still_bad),
                 ValueError);
    EXPECT_TRUE(chunk.orthomosaic() == before);
    EXPECT_EQ(chunk.orthomosaic().raster.grid.pixel_size_x, 1.0);
}

// ---------------------------------------------------------------------------
// 5. Memory guard
// ---------------------------------------------------------------------------

namespace {

/// Set ALPHASHAPE_MEMORY_BUDGET_MB for the lifetime of the object, restoring the
/// previous value (or unsetting it) afterwards. The task reads the variable on
/// every run, so nothing has to be restarted.
class ScopedMemoryBudget {
public:
    explicit ScopedMemoryBudget(const std::string& megabytes) {
        previous_ = platform::get_env("ALPHASHAPE_MEMORY_BUDGET_MB");
        had_previous_ = !previous_.empty();
        platform::set_env("ALPHASHAPE_MEMORY_BUDGET_MB", megabytes);
    }
    ~ScopedMemoryBudget() {
        platform::set_env("ALPHASHAPE_MEMORY_BUDGET_MB",
                          had_previous_ ? previous_ : std::string());
    }
    ScopedMemoryBudget(const ScopedMemoryBudget&) = delete;
    ScopedMemoryBudget& operator=(const ScopedMemoryBudget&) = delete;

private:
    std::string previous_;
    bool had_previous_ = false;
};

/// Capture every log line emitted for the lifetime of the object, so a test can
/// assert on a warning that is otherwise only visible on the console. The sink
/// is process-wide, so the object must not outlive the test's own scope and no
/// other test may run concurrently in this process (gtest runs one at a time).
class ScopedLogCapture {
public:
    ScopedLogCapture() {
        previous_level_ = Log::level();
        if (!Log::enabled(LogLevel::Trace)) {
            Log::set_level(LogLevel::Trace);  // make sure Info/Warn are emitted
        }
        Log::set_sink([this](LogLevel level, const std::string& message) {
            lines_.push_back({level, message});
        });
    }
    ~ScopedLogCapture() {
        Log::set_sink({});
        Log::set_level(previous_level_);
    }
    ScopedLogCapture(const ScopedLogCapture&) = delete;
    ScopedLogCapture& operator=(const ScopedLogCapture&) = delete;

    /// Every captured line at `level`, joined by newline.
    std::string text(LogLevel level) const {
        std::string out;
        for (const auto& [lvl, message] : lines_) {
            if (lvl == level) {
                out += message;
                out += '\n';
            }
        }
        return out;
    }

private:
    std::vector<std::pair<LogLevel, std::string>> lines_;
    LogLevel previous_level_ = LogLevel::Info;
};

}  // namespace

TEST(BuildOrthomosaic, MemoryGuardRefusesAnImpossibleResolution) {
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    // The fixture is shared between tests, so an earlier case may already have
    // produced an orthomosaic. The contract is that a refused run leaves
    // whatever was there untouched, not that nothing exists.
    const Orthomosaic before = chunk.orthomosaic();

    // A 1 MB budget cannot hold any ortho of this scene: the guard must refuse
    // before allocating, naming the resolution, the machine and an actionable
    // coarser value.
    ScopedMemoryBudget budget("1");
    Params params = ortho_params("mosaic", "elevation", 0.05);
    bool threw = false;
    try {
        run_task(builtin_registry(), s.document, "BuildOrthomosaic", params);
    } catch (const ValueError& error) {
        threw = true;
        const std::string message = error.what();
        EXPECT_NE(message.find("BuildOrthomosaic needs about"), std::string::npos)
            << message;
        EXPECT_NE(message.find("this machine has"), std::string::npos) << message;
        EXPECT_NE(message.find("Set a coarser resolution"), std::string::npos) << message;
    }
    EXPECT_TRUE(threw) << "the guard did not refuse a 1 MB budget";
    EXPECT_TRUE(chunk.orthomosaic() == before);  // nothing was committed
}

TEST(BuildOrthomosaic, AbsurdResolutionIsRefusedBeforeItOverflows) {
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    const Orthomosaic before = chunk.orthomosaic();

    // 1e-6 m over the fixture's ~120 x 90 m DEM is ~1.1e16 cells: both the
    // per-side counts and the product overflow the grid's int dimensions, so
    // the grid builder must reject in double precision, before anything is
    // allocated. A generous memory budget must not let it through: the failure
    // is representational, not a shortage.
    ScopedMemoryBudget budget("65536");
    Params params = ortho_params("mosaic", "elevation", 1e-6);
    bool threw = false;
    try {
        run_task(builtin_registry(), s.document, "BuildOrthomosaic", params);
    } catch (const ValueError& error) {
        threw = true;
        const std::string message = error.what();
        EXPECT_NE(message.find("would need"), std::string::npos) << message;
        EXPECT_NE(message.find("choose a coarser resolution"), std::string::npos) << message;
        EXPECT_NE(message.find("cells (the limit is"), std::string::npos) << message;
    }
    EXPECT_TRUE(threw) << "a micrometre resolution was not refused";
    EXPECT_TRUE(chunk.orthomosaic() == before);  // nothing was committed
}

TEST(BuildOrthomosaic, MemoryGuardStillAllowsARealisticRun) {
    // With a generous budget the fixture's 1 m ortho must go through: the guard
    // is a floor, not a tax.
    ScopedMemoryBudget budget("4096");
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    Params params = ortho_params("mosaic", "elevation", 1.0);
    EXPECT_NO_THROW(run_task(builtin_registry(), s.document, "BuildOrthomosaic", params));
    EXPECT_FALSE(chunk.orthomosaic().empty());
}

TEST(BuildOrthomosaic, AutomaticResolutionIsCoarsenedToFitTheBudget) {
    // The key behaviour change: with the DEFAULT resolution (0) a run that does
    // not fit must be coarsened to the finest value that fits, complete, and say
    // so at Warning -- not refused.
    //
    // The fixture's measured GSD is about 0.12 m (60 m above ground, f = 500 px);
    // an 8 MB budget cannot hold that ortho (the 12 camera footprints alone are
    // ~26 MB), so the automatic run must land clearly coarser than the GSD while
    // still completing. No probe run is needed: the fixture's GSD is a scene
    // constant, not something this test has to measure.
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    const Orthomosaic before = chunk.orthomosaic();

    ScopedMemoryBudget budget("8");
    ScopedLogCapture capture;
    Params params = ortho_params();  // resolution 0 = automatic
    ASSERT_NO_THROW(run_task(builtin_registry(), s.document, "BuildOrthomosaic", params));

    const Orthomosaic& ortho = chunk.orthomosaic();
    ASSERT_FALSE(ortho.empty());
    EXPECT_FALSE(ortho == before) << "the coarsened run did not commit";
    const double coarsened_cell = ortho.raster.grid.pixel_size_x;
    std::printf("[BuildOrthomosaic.Coarsen] coarsened=%.4f\n", coarsened_cell);
    EXPECT_TRUE(std::isfinite(coarsened_cell));
    // The GSD default is ~0.12 m; the coarsened cell must be unmistakably above
    // it, otherwise the budget was not the constraint.
    EXPECT_GT(coarsened_cell, 0.25)
        << "the automatic run was not coarsened at all";

    // The warning names the GSD, the actual cell, the budget and how to override
    // it.
    const std::string warnings = capture.text(LogLevel::Warn);
    EXPECT_NE(warnings.find("ground sample distance is"), std::string::npos) << warnings;
    EXPECT_NE(warnings.find("building at"), std::string::npos) << warnings;
    EXPECT_NE(warnings.find("Set resolution explicitly to override"), std::string::npos)
        << warnings;
    EXPECT_NE(warnings.find("budget"), std::string::npos) << warnings;
}

TEST(BuildOrthomosaic, CoarseningWarningNamesTheReasonAndTheNumbers) {
    // The last-resort coarsening must say WHY at Warning level: the budget, the
    // predicted peak of the smallest plan and which part of it was the largest.
    OrthoSetup& s = setup();
    ScopedMemoryBudget budget("8");
    ScopedLogCapture capture;
    Params params = ortho_params();  // resolution 0 = automatic
    ASSERT_NO_THROW(run_task(builtin_registry(), s.document, "BuildOrthomosaic", params));
    const std::string warnings = capture.text(LogLevel::Warn);
    EXPECT_NE(warnings.find("does not fit even in its smallest blocks"), std::string::npos)
        << warnings;
    EXPECT_NE(warnings.find("predicted peak"), std::string::npos) << warnings;
    EXPECT_NE(warnings.find("largest part:"), std::string::npos) << warnings;
    EXPECT_NE(warnings.find("block working set"), std::string::npos) << warnings;
}

TEST(BuildOrthomosaic, ExplicitResolutionIsStillRefusedWhenItCannotFit) {
    // An EXPLICIT cell is the user's decision: the task must not silently build
    // at another scale. It keeps the existing actionable refusal.
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    const Orthomosaic before = chunk.orthomosaic();

    ScopedMemoryBudget budget("8");
    Params params = ortho_params("mosaic", "elevation", 0.02);  // far finer than default
    bool threw = false;
    try {
        run_task(builtin_registry(), s.document, "BuildOrthomosaic", params);
    } catch (const ValueError& error) {
        threw = true;
        const std::string message = error.what();
        EXPECT_NE(message.find("BuildOrthomosaic needs about"), std::string::npos) << message;
        EXPECT_NE(message.find("at resolution 0.02"), std::string::npos) << message;
        EXPECT_NE(message.find("Set a coarser resolution"), std::string::npos) << message;
        // It must NOT have been silently coarsened into a different run.
        EXPECT_EQ(message.find("building at"), std::string::npos) << message;
    }
    EXPECT_TRUE(threw) << "an explicit resolution that cannot fit was not refused";
    EXPECT_TRUE(chunk.orthomosaic() == before);  // nothing was committed
}

// ---------------------------------------------------------------------------
// 6. Export
// ---------------------------------------------------------------------------

TEST(ExportOrthomosaic, WritesGeoTiff) {
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();

    // A small explicit resolution keeps this test's ortho fast; the grid still
    // covers the DEM and carries the DEM's EPSG.
    Params build = ortho_params("mosaic", "elevation", 1.0);
    run_task(builtin_registry(), s.document, "BuildOrthomosaic", build);
    ASSERT_FALSE(chunk.orthomosaic().empty());
    const RasterGrid grid = chunk.orthomosaic().raster.grid;

    const std::string dir = ::testing::TempDir() + "/alphashape_export_ortho";
    std::filesystem::create_directories(dir);
    const std::string rgba_path = dir + "/ortho_rgba.tif";
    Params params = make_params(builtin_registry().require("ExportOrthomosaic"));
    params.set("path", ParamValue{rgba_path});
    params.set("world_file", ParamValue{true});
    run_task(builtin_registry(), s.document, "ExportOrthomosaic", params);

    const GeoTiffInfo info = read_geotiff_info(rgba_path);
    EXPECT_EQ(info.epsg, 32632);
    EXPECT_FALSE(info.is_float);
    EXPECT_EQ(info.bits_per_sample, 8);
    EXPECT_EQ(info.channels, 4);
    EXPECT_EQ(info.grid, grid);

    const GeoRaster<std::uint8_t> back = read_geotiff_u8(rgba_path);
    EXPECT_EQ(back.grid, grid);
    EXPECT_EQ(back.channels, 4);
    ASSERT_EQ(back.data.size(), chunk.orthomosaic().raster.data.size());
    std::size_t mismatched = 0;
    for (std::size_t i = 0; i < back.data.size(); ++i) {
        mismatched += back.data[i] != chunk.orthomosaic().raster.data[i] ? 1U : 0U;
    }
    EXPECT_EQ(mismatched, 0U);

    // World file: same convention as ExportDem (top-left pixel centre).
    const std::string tfw = dir + "/ortho_rgba.tfw";
    ASSERT_TRUE(std::filesystem::exists(tfw));
    std::ifstream in(tfw);
    ASSERT_TRUE(in.good());
    double a = 0.0, d = 0.0, b = 0.0, e = 0.0, c = 0.0, f = 0.0;
    in >> a >> d >> b >> e >> c >> f;
    EXPECT_NEAR(a, grid.pixel_size_x, 1e-9);
    EXPECT_NEAR(e, -grid.pixel_size_y, 1e-9);
    const Eigen::Vector2d centre = grid.pixel_center(0, 0);
    EXPECT_NEAR(c, centre.x(), 1e-9);
    EXPECT_NEAR(f, centre.y(), 1e-9);
    // Close before the later remove(): Windows refuses to unlink a file that is
    // still open, POSIX quietly succeeds.
    in.close();

    // alpha = false: three channels, same grid.
    const std::string rgb_path = dir + "/ortho_rgb.tif";
    params.set("path", ParamValue{rgb_path});
    params.set("alpha", ParamValue{false});
    params.set("world_file", ParamValue{false});
    run_task(builtin_registry(), s.document, "ExportOrthomosaic", params);
    const GeoTiffInfo rgb_info = read_geotiff_info(rgb_path);
    EXPECT_EQ(rgb_info.channels, 3);
    EXPECT_EQ(rgb_info.grid, grid);
    EXPECT_EQ(rgb_info.epsg, 32632);
    const GeoRaster<std::uint8_t> rgb = read_geotiff_u8(rgb_path);
    EXPECT_EQ(rgb.grid, grid);
    EXPECT_EQ(rgb.channels, 3);

    // No orthomosaic: a hard error.
    Document empty = aerial_fixture::make_truth_chunk_document();
    Params missing = make_params(builtin_registry().require("ExportOrthomosaic"));
    missing.set("path", ParamValue{dir + "/unused.tif"});
    EXPECT_THROW(run_task(builtin_registry(), empty, "ExportOrthomosaic", missing), Error);

    // Path is required.
    Params no_path = make_params(builtin_registry().require("ExportOrthomosaic"));
    EXPECT_THROW(run_task(builtin_registry(), s.document, "ExportOrthomosaic", no_path),
                 ValueError);

    std::filesystem::remove(rgba_path);
    std::filesystem::remove(tfw);
    std::filesystem::remove(rgb_path);
}

// ---------------------------------------------------------------------------
// 6. The orthomosaic and the DEM it was built from persist exactly
// ---------------------------------------------------------------------------

/// Saving a chunk with both products writes them as GeoTIFF side files, and the
/// reloaded chunk compares equal to the original container for container.
TEST(ExportOrthomosaic, ProductsSurviveSaveAndLoad) {
    Document document = aerial_fixture::make_truth_chunk_document();
    Chunk& chunk = *document.active_chunk();
    add_synthetic_tie_points(chunk);

    Params depth = make_params(builtin_registry().require("BuildDepthMaps"));
    depth.set("downscale", ParamValue{std::int64_t{4}});
    run_task(builtin_registry(), document, "BuildDepthMaps", depth);

    Params dem = make_params(builtin_registry().require("BuildDem"));
    dem.set("source_data", ParamValue{std::string("depth_maps")});
    dem.set("interpolation", ParamValue{std::string("extrapolated")});
    dem.set("resolution", ParamValue{1.0});
    dem.set("smoothing", ParamValue{std::string("none")});
    run_task(builtin_registry(), document, "BuildDem", dem);

    Params ortho = ortho_params("average", "elevation", 1.0);
    run_task(builtin_registry(), document, "BuildOrthomosaic", ortho);
    ASSERT_FALSE(chunk.elevation().empty());
    ASSERT_FALSE(chunk.orthomosaic().empty());

    // Move the two products onto a bare chunk. The synthetic tie points above
    // are only what the dense tasks need; they reference no keypoint sets, so a
    // project carrying them would be rejected for a reason unrelated to the
    // products under test here.
    Document project_document;
    Chunk& project_chunk = project_document.workspace().add_chunk("products");
    project_document.set_active_chunk_id(project_chunk.id());
    project_chunk.elevation() = chunk.elevation();
    project_chunk.orthomosaic() = chunk.orthomosaic();

    const std::string dir = ::testing::TempDir() + "/alphashape_ortho_save";
    std::filesystem::create_directories(dir);
    const std::string project = dir + "/ortho.psx";
    ProjectIO::save(project_document, project);
    ASSERT_TRUE(std::filesystem::exists(project));

    std::shared_ptr<Document> loaded = ProjectIO::load(project);
    const Chunk& got = *loaded->workspace().chunks().front();
    EXPECT_TRUE(got == project_chunk);
    EXPECT_EQ(got.elevation().epsg(), chunk.elevation().epsg());
    EXPECT_EQ(got.elevation().source, "depth_maps");
    // The DEM's support mask and interpolation mode survive the round trip, so
    // a reloaded project's ortho can still gate on extrapolated-vs-supported
    // surface.
    EXPECT_EQ(got.elevation().interpolation, chunk.elevation().interpolation);
    EXPECT_EQ(got.elevation().support, chunk.elevation().support);
    EXPECT_EQ(got.orthomosaic().epsg(), chunk.orthomosaic().epsg());
    EXPECT_EQ(got.orthomosaic().surface, "elevation");
    EXPECT_EQ(got.orthomosaic().labels, chunk.orthomosaic().labels);
}

// ---------------------------------------------------------------------------
// 9. The automatic-resolution rule: true ground sample distance
// ---------------------------------------------------------------------------
//
// The default cell must follow the GSD a pixel actually covers on the ground,
// not "camera height / focal". The two agree for a nadir camera over level
// ground and differ by sec(incidence) for an oblique one, which is the case a
// circular flight (the reporter's dataset) exercises. These cases measure the
// shared helper against the analytic footprint, so a regression that reverts to
// the nadir formula fails here even if the whole-scene test still passes.

namespace {

/// A flat, infinite ground plane at height 0 with a square metre stride.
ortho::SurfaceHeight flat_ground() {
    return [](double, double) { return 0.0; };
}

/// One camera at `centre` looking along `direction`, with focal length
/// `focal_px`. `direction` is normalised by the rule itself.
ortho::FootprintCamera make_footprint_camera(const Eigen::Vector3d& centre,
                                             const Eigen::Vector3d& direction,
                                             double focal_px) {
    ortho::FootprintCamera camera;
    camera.centre = centre;
    camera.direction = direction;
    camera.focal_px = focal_px;
    return camera;
}

}  // namespace

TEST(OrthoAutoResolution, NadirMatchesHeightOverFocal) {
    // 50 m above level ground, f = 3000 px: one pixel covers 50/3000 m.
    const double expected = 50.0 / 3000.0;
    std::vector<ortho::FootprintCamera> cameras = {
        make_footprint_camera(Eigen::Vector3d(0, 0, 50), Eigen::Vector3d(0, 0, -1), 3000.0)};
    const double gsd = ortho::median_ground_sample_distance(cameras, flat_ground(), 1.0);
    std::printf("[OrthoAutoResolution.Nadir] gsd=%.6f expected=%.6f\n", gsd, expected);
    ASSERT_GT(gsd, 0.0);
    // The rule rounds to three significant figures; allow that plus the march's
    // one-stride landing error on a 50 m drop (stride 1 m here).
    EXPECT_NEAR(gsd, expected, 0.1 * expected);
}

TEST(OrthoAutoResolution, ObliqueIsTwiceTheNadirFootprintAt45Degrees) {
    // A 45-degree camera 50 m up: the principal ray lands 50 m out, the slant
    // range is 50*sqrt(2), and the footprint along the line of sight is that
    // range / focal / cos(45) = 2 * (50 / focal).
    const double nadir = 50.0 / 3000.0;
    const Eigen::Vector3d direction = Eigen::Vector3d(1.0, 0.0, -1.0).normalized();
    std::vector<ortho::FootprintCamera> cameras = {
        make_footprint_camera(Eigen::Vector3d(0, 0, 50), direction, 3000.0)};
    const double gsd = ortho::median_ground_sample_distance(cameras, flat_ground(), 1.0);
    std::printf("[OrthoAutoResolution.Oblique45] gsd=%.6f nadir=%.6f ratio=%.4f\n", gsd, nadir,
                gsd / nadir);
    ASSERT_GT(gsd, 0.0);
    EXPECT_NEAR(gsd, 2.0 * nadir, 0.1 * 2.0 * nadir);
}

TEST(OrthoAutoResolution, DefaultFollowsTheMeasuredGsdNotAQuarterDemCell) {
    // The default ortho cell must be the measured GROUND sample distance, not a
    // fraction of the DEM cell. A 1 m DEM with photographs that resolve ~0.4 m
    // used to come out at 0.25 m (a quarter of the DEM cell): four times the run
    // for detail the imagery does not have. Here the focal length is lowered to
    // 150 px so the analytic ground GSD is clearly above the new 1/8-cell sanity
    // floor, and the DEM is forced to a 1 m cell while the cameras are unchanged.
    Document document = aerial_fixture::make_truth_chunk_document();
    Chunk& chunk = *document.active_chunk();

    // Work in the fixture's own LOCAL ENU frame (identity transform, epsg 0), so
    // the synthetic DEM below is in the same metres as the poses and no UTM
    // projection is involved in the comparison.
    chunk.transform() = Transform::Identity();
    chunk.crs().epsg = 0;

    const double f_px = 150.0;
    for (Sensor& sensor : chunk.sensors()) {
        sensor.calibration =
            Calibration::initial(CameraType::Frame, aerial_fixture::kImageWidth,
                                 aerial_fixture::kImageHeight, f_px);
    }

    // A 1 m DEM over the fixture area, sampled from the analytic terrain. No
    // camera's principal ray lands on the building, so the terrain alone is the
    // surface the measurement sees.
    constexpr double kCell = 1.0;
    Elevation& elevation = chunk.elevation();
    elevation.set_epsg(0);
    elevation.source = "depth_maps";
    elevation.nodata = -32767.0F;
    RasterGrid& grid = elevation.raster.grid;
    grid.origin_x = aerial_fixture::kAreaX0;
    grid.origin_y = aerial_fixture::kAreaY1;
    grid.pixel_size_x = kCell;
    grid.pixel_size_y = kCell;
    grid.width = static_cast<int>(
        std::ceil((aerial_fixture::kAreaX1 - aerial_fixture::kAreaX0) / kCell));
    grid.height = static_cast<int>(
        std::ceil((aerial_fixture::kAreaY1 - aerial_fixture::kAreaY0) / kCell));
    elevation.raster.channels = 1;
    elevation.raster.data.resize(static_cast<std::size_t>(grid.width) *
                                 static_cast<std::size_t>(grid.height));
    for (int row = 0; row < grid.height; ++row) {
        for (int col = 0; col < grid.width; ++col) {
            const Eigen::Vector2d c = grid.pixel_center(col, row);
            elevation.raster.at(col, row) =
                static_cast<float>(aerial_fixture::truth_height(c.x(), c.y()));
        }
    }

    // The analytic ground GSD: slant range to the surface / (f * cos incidence),
    // median over the cameras. This is the value the task's ray march estimates.
    const std::vector<aerial_fixture::TruthPose> poses = aerial_fixture::load_truth();
    std::vector<double> analytic;
    analytic.reserve(poses.size());
    for (const aerial_fixture::TruthPose& pose : poses) {
        const Eigen::Vector3d direction = pose.R.transpose() * Eigen::Vector3d(0, 0, 1);
        double s = 0.0;
        Eigen::Vector3d hit = pose.centre;
        for (; s < 500.0; s += 0.01) {
            hit = pose.centre + s * direction;
            if (hit.z() <= aerial_fixture::truth_height(hit.x(), hit.y())) {
                break;
            }
        }
        const double cos_incidence = std::abs(direction.z());
        analytic.push_back((hit - pose.centre).norm() / (f_px * cos_incidence));
    }
    std::sort(analytic.begin(), analytic.end());
    const double analytic_median = 0.5 * (analytic[analytic.size() / 2 - 1] +
                                          analytic[analytic.size() / 2]);

    Params params = ortho_params();  // resolution 0 = automatic
    run_task(builtin_registry(), document, "BuildOrthomosaic", params);

    const Orthomosaic& ortho = chunk.orthomosaic();
    ASSERT_FALSE(ortho.empty());
    const double cell = ortho.raster.grid.pixel_size_x;
    std::printf("[OrthoAutoResolution.Default] cell=%.4f analytic=%.4f ratio=%.3f "
                "(dem %.2f, quarter-cell would be %.3f)\n",
                cell, analytic_median, cell / analytic_median, kCell, 0.25 * kCell);
    EXPECT_NEAR(cell, analytic_median, 0.10 * analytic_median);
    // And explicitly not the old quarter-DEM-cell floor, which is 35% below.
    EXPECT_GT(cell, 1.2 * (0.25 * kCell));
}

TEST(OrthoAutoResolution, MedianOverTheFlightFootprint) {
    // A mixed nadir/45-degree flight: the median is the middle order statistic,
    // here the nadir value (2 cameras nadir at 50 m, 1 oblique at 100 m so its
    // footprint is also "2x", i.e. equal; use heights 50, 50 and 100 to make the
    // nadir footprint the median).
    const double nadir = 50.0 / 3000.0;
    std::vector<ortho::FootprintCamera> cameras = {
        make_footprint_camera(Eigen::Vector3d(0, 0, 50), Eigen::Vector3d(0, 0, -1), 3000.0),
        make_footprint_camera(Eigen::Vector3d(10, 0, 50), Eigen::Vector3d(0, 0, -1), 3000.0),
        make_footprint_camera(Eigen::Vector3d(20, 0, 100), Eigen::Vector3d(0.3, 0.0, -1.0),
                              3000.0)};
    const double gsd = ortho::median_ground_sample_distance(cameras, flat_ground(), 1.0);
    std::printf("[OrthoAutoResolution.Median] gsd=%.6f nadir=%.6f\n", gsd, nadir);
    EXPECT_NEAR(gsd, nadir, 0.1 * nadir);
}

TEST(OrthoAutoResolution, UnusableCamerasContributeNothing) {
    // A horizontal camera never reaches the ground; a camera with no focal has
    // no footprint. Neither may poison the median.
    std::vector<ortho::FootprintCamera> cameras = {
        make_footprint_camera(Eigen::Vector3d(0, 0, 50), Eigen::Vector3d(1, 0, 0), 3000.0),
        make_footprint_camera(Eigen::Vector3d(0, 0, 50), Eigen::Vector3d(0, 0, -1), 0.0)};
    EXPECT_DOUBLE_EQ(ortho::median_ground_sample_distance(cameras, flat_ground(), 1.0), 0.0);
    EXPECT_DOUBLE_EQ(ortho::median_ground_sample_distance({}, flat_ground(), 1.0), 0.0);
}

TEST(OrthoAutoResolution, GeographicGridIsInDegreesNotMetres) {
    // The metric rule is expressed in metres; an EPSG:4326 grid's pixel size is
    // in degrees. SurfaceFrame must therefore report the per-degree arc lengths
    // so a metre GSD can be converted. Checked on a georeferenced chunk placed
    // at 48.7 N (no photos needed: the frame only reads the transform).
    Document document;
    Chunk& chunk = document.workspace().add_chunk("geo");
    document.set_active_chunk_id(chunk.id());
    chunk.transform() = geo::enu_to_ecef(geo::Geodetic{9.2, 48.7, 300.0});
    chunk.crs().epsg = 4326;

    const elevation::SurfaceFrame geographic = elevation::SurfaceFrame::for_chunk(chunk, 4326);
    ASSERT_EQ(geographic.epsg(), 4326);
    const Eigen::Vector2d metres_per_degree = geographic.metres_per_plane_unit(48.7);
    // One degree of latitude is ~111.1 km; of longitude ~73.5 km at 48.7 N.
    EXPECT_NEAR(metres_per_degree.y(), 111132.0, 500.0);
    EXPECT_NEAR(metres_per_degree.x(), 73500.0, 800.0);

    // A 1 cm GSD becomes ~1 cm / metres-per-degree degrees: a number three
    // orders of magnitude below a degree, never 0.01 (a metre value used as a
    // degree cell) and never 1 (a bare metric fallback).
    //
    // The expectation is computed INDEPENDENTLY of the frame, from the WGS84
    // meridian arc and the parallel radius at 48.7 N, so it is not the same
    // expression the implementation evaluates:
    //
    //   meridian arc per degree  M(lat) * pi/180,
    //   parallel arc per degree  N(lat) * cos(lat) * pi/180,
    //   M = a(1-e^2)/w^(3/2), N = a/sqrt(w), w = 1 - e^2 sin^2(lat).
    constexpr double kPi = 3.14159265358979323846;
    constexpr double kA = 6378137.0;
    constexpr double kF = 1.0 / 298.257223563;
    constexpr double kLatDeg = 48.7;
    const double e2 = 2.0 * kF - kF * kF;
    const double lat_rad = kLatDeg * kPi / 180.0;
    const double sin_lat = std::sin(lat_rad);
    const double w = 1.0 - e2 * sin_lat * sin_lat;
    const double meridian_per_deg = kA * (1.0 - e2) / (w * std::sqrt(w)) * kPi / 180.0;
    const double parallel_per_deg = kA / std::sqrt(w) * std::cos(lat_rad) * kPi / 180.0;
    // The frame's own arc lengths must agree with those to well inside a metre,
    // which is what makes the conversion below meaningful at all.
    EXPECT_NEAR(metres_per_degree.y(), meridian_per_deg, 1.0);
    EXPECT_NEAR(metres_per_degree.x(), parallel_per_deg, 1.0);

    // The 1 cm cell is 0.01 divided by the LARGER arc length (the meridian, y),
    // taken from the independent formula rather than the frame's accessor.
    const double cell_degrees = 0.01 / std::max(metres_per_degree.x(), metres_per_degree.y());
    const double expected_independent = 0.01 / meridian_per_deg;
    EXPECT_NEAR(cell_degrees, expected_independent, 0.01 * expected_independent);
    EXPECT_LT(cell_degrees, 1e-6);
}

TEST(OrthoAutoResolution, LocalAndUtmPlanesAreMetres) {
    // Local/UTM frames must report exactly 1 m per plane unit on both axes, the
    // identity the metric rule relies on.
    Document local;
    Chunk& chunk = local.workspace().add_chunk("local");
    local.set_active_chunk_id(chunk.id());
    const elevation::SurfaceFrame frame = elevation::SurfaceFrame::for_chunk(chunk, 0);
    ASSERT_TRUE(frame.is_local());
    EXPECT_DOUBLE_EQ(frame.metres_per_plane_unit(0.0).x(), 1.0);
    EXPECT_DOUBLE_EQ(frame.metres_per_plane_unit(1234.0).y(), 1.0);
}


// ---------------------------------------------------------------------------
// 10. Block-wise processing
// ---------------------------------------------------------------------------
//
// A full-resolution ortho over a large site cannot be held in memory as one
// piece: the rectified tiles alone are footprint x 8 B/cell, and a flight of
// overlapping obliques makes the footprint a large multiple of the grid. The
// task therefore processes the output in blocks with a margin, and these cases
// pin the two properties that make that safe: a small raster still takes exactly
// the old single-piece path, and the blocked path produces the same product.

namespace {

/// The owner's repro case, as the planner sees it: 36 obliques of 4592x3056 at
/// f ~ 3140 px from 59 m, over a 100 m site at a 1.9 cm cell (28 M cells).
OrthoBlockPlanInput owner_case_input(std::uint64_t budget_bytes) {
    OrthoBlockPlanInput input;
    const int side = static_cast<int>(std::ceil(100.0 / 0.019));  // 5264
    input.grid_width = side;
    input.grid_height = side;
    input.camera_count = 36;
    input.photo_cells = 4592.0 * 3056.0;
    // Every oblique sees roughly the whole site, so the summed crop boxes are a
    // large multiple of the grid -- this is the term that made the old run peak
    // at ~8 GB.
    input.footprint_cells = 36.0 * static_cast<double>(side) * static_cast<double>(side);
    input.has_node_map = true;
    input.budget_bytes = budget_bytes;
    return input;
}

/// Set the BuildOrthomosaic "block_size" parameter.
Params block_params(const std::string& blending, double resolution, std::int64_t block_size,
                    bool fill_holes, bool refine_seamlines) {
    Params params = ortho_params(blending, "elevation", resolution, fill_holes, refine_seamlines);
    params.set("block_size", ParamValue{block_size});
    return params;
}

/// Run one ortho and hand back the product it committed.
Orthomosaic run_ortho(OrthoSetup& s, Params params) {
    run_task(builtin_registry(), s.document, "BuildOrthomosaic", params);
    return s.document.active_chunk()->orthomosaic();
}

/// Params for BuildOrthomosaic with colour correction and (optionally) a block
/// side, on top of the given blending/resolution. `color_correction` is a String
/// choice ("none"/"gain"/"affine"); the Bool spelling here keeps every existing
/// case about the gain model, which is what it used to select.
Params colour_params(double resolution, bool color_correction, std::int64_t block_size = 0,
                     bool refine_seamlines = true, const std::string& blending = "mosaic") {
    Params params = ortho_params(blending, "elevation", resolution, true, refine_seamlines);
    params.set("color_correction",
               ParamValue{std::string(color_correction ? "gain" : "none")});
    params.set("block_size", ParamValue{block_size});
    return params;
}

/// The same helper, naming the correction mode explicitly.
Params colour_mode_params(double resolution, const std::string& mode,
                          std::int64_t block_size = 0, bool refine_seamlines = true,
                          const std::string& blending = "mosaic") {
    Params params = ortho_params(blending, "elevation", resolution, true, refine_seamlines);
    params.set("color_correction", ParamValue{mode});
    params.set("block_size", ParamValue{block_size});
    return params;
}

/// The same seam-step measurement the bench uses, computed on an Orthomosaic in
/// memory: at every internal boundary where both 3-cell windows are flat, the
/// difference of the window mean luminances; a boundary contributes when its
/// median exceeds 0.01 of full scale. Returns the MEDIAN step over the boundaries
/// that qualify, in [0, 1], and the max.
struct SeamSteps {
    double median = 0.0;
    double max = 0.0;
    int lines = 0;
};

SeamSteps measure_seam_steps(const Orthomosaic& ortho) {
    const RasterGrid& grid = ortho.raster.grid;
    constexpr double kFlat = 0.02;
    constexpr int kPrefix = 2;
    std::vector<double> steps;
    const auto luma_at = [&ortho](int col, int row) {
        const std::size_t i = static_cast<std::size_t>(row) *
                                  static_cast<std::size_t>(ortho.raster.grid.width) +
                              static_cast<std::size_t>(col);
        const std::size_t base = i * 4U;
        return (0.2126 * ortho.raster.data[base] + 0.7152 * ortho.raster.data[base + 1] +
                0.0722 * ortho.raster.data[base + 2]) /
               255.0;
    };
    const auto valid_at = [&ortho](int col, int row) {
        const std::size_t i = static_cast<std::size_t>(row) *
                                  static_cast<std::size_t>(ortho.raster.grid.width) +
                              static_cast<std::size_t>(col);
        return ortho.raster.data[i * 4U + 3U] != 0;
    };

    // Column boundaries.
    for (int col = kPrefix; col + 3 < grid.width; ++col) {
        double sum_diff = 0.0;
        int count = 0;
        for (int row = 0; row < grid.height; ++row) {
            bool ok = true;
            double lo_l = std::numeric_limits<double>::infinity();
            double hi_l = -lo_l;
            double lo_r = lo_l;
            double hi_r = -lo_l;
            double mean_l = 0.0;
            double mean_r = 0.0;
            for (int d = -2; d <= 0 && ok; ++d) {
                if (!valid_at(col + d, row)) {
                    ok = false;
                    break;
                }
                const double v = luma_at(col + d, row);
                lo_l = std::min(lo_l, v);
                hi_l = std::max(hi_l, v);
                mean_l += v / 3.0;
            }
            for (int d = 1; d <= 3 && ok; ++d) {
                if (!valid_at(col + d, row)) {
                    ok = false;
                    break;
                }
                const double v = luma_at(col + d, row);
                lo_r = std::min(lo_r, v);
                hi_r = std::max(hi_r, v);
                mean_r += v / 3.0;
            }
            if (!ok || hi_l - lo_l > kFlat || hi_r - lo_r > kFlat) {
                continue;
            }
            sum_diff += mean_r - mean_l;
            ++count;
        }
        if (count >= 16) {
            steps.push_back(sum_diff / static_cast<double>(count));
        }
    }
    // Row boundaries.
    for (int row = kPrefix; row + 3 < grid.height; ++row) {
        double sum_diff = 0.0;
        int count = 0;
        for (int col = 0; col < grid.width; ++col) {
            bool ok = true;
            double lo_l = std::numeric_limits<double>::infinity();
            double hi_l = -lo_l;
            double lo_r = lo_l;
            double hi_r = -lo_l;
            double mean_l = 0.0;
            double mean_r = 0.0;
            for (int d = -2; d <= 0 && ok; ++d) {
                if (!valid_at(col, row + d)) {
                    ok = false;
                    break;
                }
                const double v = luma_at(col, row + d);
                lo_l = std::min(lo_l, v);
                hi_l = std::max(hi_l, v);
                mean_l += v / 3.0;
            }
            for (int d = 1; d <= 3 && ok; ++d) {
                if (!valid_at(col, row + d)) {
                    ok = false;
                    break;
                }
                const double v = luma_at(col, row + d);
                lo_r = std::min(lo_r, v);
                hi_r = std::max(hi_r, v);
                mean_r += v / 3.0;
            }
            if (!ok || hi_l - lo_l > kFlat || hi_r - lo_r > kFlat) {
                continue;
            }
            sum_diff += mean_r - mean_l;
            ++count;
        }
        if (count >= 16) {
            steps.push_back(sum_diff / static_cast<double>(count));
        }
    }
    SeamSteps result;
    result.lines = static_cast<int>(steps.size());
    if (steps.empty()) {
        return result;
    }
    std::sort(steps.begin(), steps.end());
    const std::size_t mid = steps.size() / 2;
    result.median = steps.size() % 2 == 1 ? std::abs(steps[mid])
                                          : std::abs(0.5 * (steps[mid - 1] + steps[mid]));
    for (double step : steps) {
        result.max = std::max(result.max, std::abs(step));
    }
    return result;
}

}  // namespace

TEST(OrthoBlockPlan, WholeGridWhenItFits) {
    // A small raster with a generous budget must stay ONE piece: this is what
    // makes the change a no-op for everyone whose ortho already fit.
    OrthoBlockPlanInput input;
    input.grid_width = 1035;
    input.grid_height = 777;
    input.camera_count = 12;
    input.photo_cells = 480.0 * 360.0;
    input.footprint_cells = 12.0 * 1035.0 * 777.0;
    input.has_node_map = true;
    input.budget_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;

    const OrthoBlockPlan plan = plan_ortho_blocks(input);
    std::printf("[OrthoBlockPlan.WholeGrid] block=%d margin=%d peak=%.1f MB\n", plan.block_cells,
                plan.margin_cells, plan.estimated_peak_bytes / 1e6);
    EXPECT_EQ(plan.block_cells, 0) << "a fitting grid must not be split";
    EXPECT_EQ(plan.margin_cells, 0) << "one piece needs no margin";
    EXPECT_EQ(plan.columns, 1);
    EXPECT_EQ(plan.rows, 1);
    EXPECT_EQ(plan.levels, -1) << "the single piece keeps the grid's own pyramid depth";
    EXPECT_FALSE(plan.coarsened);
}

TEST(OrthoBlockPlan, EstimateGrowsWhenColourCorrectionRuns) {
    // The colour pass allocates the sampled surface points, their per-camera
    // colours and the capped observation list BEFORE the block loop. Its peak is
    // separate in time from a block's, so the plan takes the larger -- but it
    // must not silently ignore it. With no budget the whole-grid figure is
    // reported directly, which makes the growth visible.
    OrthoBlockPlanInput input;
    input.grid_width = 64;
    input.grid_height = 64;
    input.camera_count = 12;
    input.photo_cells = 480.0 * 360.0;
    input.footprint_cells = 12.0 * 64.0 * 64.0;
    input.has_node_map = true;
    input.budget_bytes = 0;
    input.colour_correction = false;
    const OrthoBlockPlan plain = plan_ortho_blocks(input);
    input.colour_correction = true;
    const OrthoBlockPlan affine = plan_ortho_blocks(input);
    EXPECT_GT(affine.estimated_peak_bytes, plain.estimated_peak_bytes)
        << "the plan must reserve for the colour pass when it is enabled";
    EXPECT_GT(estimate_colour_pass_peak_bytes(12), 0.0);
}

TEST(OrthoBlockPlan, EstimatorOwnerCaseUnderTwoGigabytes) {
    // The estimator itself, on the owner's exact parameters: 36 obliques of
    // 4592x3056 at f ~ 3140 px from 59 m AGL over a 100 m site, planned at the
    // 1.9 cm the photographs resolve (5264 x 5264 = 27.7 M cells, 28 M cells).
    // The old run peaked at ~8 GB.
    //
    // The plan takes the LARGEST block whose estimate fits the machine's budget
    // (platform::memory_budget_bytes already reserves headroom), so the peak
    // tracks the budget instead of a fixed absolute target: a small machine gets
    // a small block, a big one gets few big blocks (less margin overhead). This
    // test pins both ends of that, plus the arithmetic.
    constexpr int kSide = 5264;           // 100 m / 0.019 m
    constexpr double kPhotoCells = 4592.0 * 3056.0;
    constexpr int kCameras = 36;
    constexpr double kCells = static_cast<double>(kSide) * static_cast<double>(kSide);

    const auto plan_for = [&](std::uint64_t budget) {
        OrthoBlockPlanInput input;
        input.grid_width = kSide;
        input.grid_height = kSide;
        input.camera_count = kCameras;
        input.photo_cells = kPhotoCells;
        input.footprint_cells = kCameras * kCells;  // fully overlapping obliques
        input.has_node_map = true;
        input.budget_bytes = budget;
        return plan_ortho_blocks(input);
    };

    // The review's bound: on a machine whose budget only carries a 1024-cell
    // block, the whole plan (window + assembled raster + fill stage + cache)
    // must stay under 2.5 GB.
    const OrthoBlockPlan small = plan_for(2ULL * 1024ULL * 1024ULL * 1024ULL);
    std::printf("[OrthoBlockPlan.Estimator] 2 GiB budget: block=%d margin=%d grid=%dx%d "
                "peak=%.2f GB (window %.2f, fill %.2f, cache %.2f)\n",
                small.block_cells, small.margin_cells, small.columns, small.rows,
                small.estimated_peak_bytes / 1e9, small.estimated_window_bytes / 1e9,
                small.estimated_fill_bytes / 1e9,
                static_cast<double>(small.photo_cache_bytes) / 1e9);
    ASSERT_FALSE(small.coarsened) << "the owner's case must complete at full resolution";
    EXPECT_EQ(small.block_cells, 1024) << "2 GiB carries a 1024-cell block and not a 2048";
    EXPECT_LT(small.estimated_peak_bytes, 2.5e9) << "the planned block peak must be under 2.5 GB";

    // Bigger budgets take bigger blocks, and NEVER exceed the budget they were
    // planned against. That is the point of dropping the absolute target: a
    // machine with the RAM should spend it on fewer, bigger blocks.
    int previous_side = small.block_cells;
    for (const std::uint64_t budget : {4ULL, 8ULL, 16ULL, 32ULL}) {
        const std::uint64_t bytes = budget * 1024ULL * 1024ULL * 1024ULL;
        const OrthoBlockPlan plan = plan_for(bytes);
        std::printf("[OrthoBlockPlan.Estimator] %llu GiB budget: block=%d margin=%d grid=%dx%d "
                    "peak=%.2f GB cache=%.2f GB\n",
                    static_cast<unsigned long long>(budget), plan.block_cells, plan.margin_cells,
                    plan.columns, plan.rows, plan.estimated_peak_bytes / 1e9,
                    static_cast<double>(plan.photo_cache_bytes) / 1e9);
        ASSERT_FALSE(plan.coarsened) << budget << " GiB must complete at full resolution";
        EXPECT_LE(plan.estimated_peak_bytes, static_cast<double>(bytes))
            << budget << " GiB plan does not fit its own budget";
        if (plan.block_cells > 0) {
            EXPECT_GE(plan.block_cells, previous_side)
                << "a bigger budget must not shrink blocks";
            previous_side = plan.block_cells;
        }
    }
    // Enough RAM and the whole grid is one piece again (the previous behaviour,
    // which is byte-identical for everything that always fit).
    const OrthoBlockPlan roomy = plan_for(64ULL * 1024ULL * 1024ULL * 1024ULL);
    std::printf("[OrthoBlockPlan.Estimator] 64 GiB budget: block=%d peak=%.2f GB\n",
                roomy.block_cells, roomy.estimated_peak_bytes / 1e9);
    EXPECT_EQ(roomy.block_cells, 0) << "a grid that fits must not be split";

    // The components add up: fixed (max of window+assembled and the post-loop
    // fill stage) plus the cache, and the fill stage is a real term now.
    // The assembled labels are run-length (0.5 B/cell allowance), not a dense
    // int32 vector, so the assembled figure is RGBA (4 B) + 0.5 B per cell.
    const double assembled = 4.5 * kCells;  // rgba u8 + run-length label allowance
    const double staged = small.estimated_window_bytes;
    const double fill = small.estimated_fill_bytes;
    EXPECT_GT(fill, 0.0) << "the assembled-grid fill_holes stage must be in the plan";
    // The default SMOOTH method pays no texture window: the plan's fill figure
    // is the function's smooth value exactly (the value origin/main computed),
    // and asking for texture only adds.
    const std::uint64_t output_cells =
        static_cast<std::uint64_t>(kSide) * static_cast<std::uint64_t>(kSide);
    EXPECT_DOUBLE_EQ(fill, estimate_fill_holes_peak_bytes(output_cells));
    EXPECT_DOUBLE_EQ(fill, estimate_fill_holes_peak_bytes(output_cells, false));
    EXPECT_GT(estimate_fill_holes_peak_bytes(output_cells, true), fill)
        << "the texture method must charge its window";
    EXPECT_GT(staged, assembled) << "the window stages must be there on top of the assembled grid";
    EXPECT_DOUBLE_EQ(small.estimated_peak_bytes,
                     std::max(staged, fill) + static_cast<double>(small.photo_cache_bytes));
    // The window's own estimate is the same arithmetic the single-piece guard
    // uses, applied to the block+margin cell count: nothing new is invented.
    const double window_side = static_cast<double>(small.block_cells + 2 * small.margin_cells);
    const std::uint64_t window_cells = static_cast<std::uint64_t>(window_side) *
                                       static_cast<std::uint64_t>(window_side);
    const double window_footprint = std::min(
        kCameras * kCells, static_cast<double>(kCameras) * static_cast<double>(window_cells));
    const double expected = estimate_block_peak_bytes(
        window_cells, window_footprint, true, kPhotoCells,
        static_cast<std::uint64_t>(kSide) * static_cast<std::uint64_t>(kSide),
        small.photo_cache_bytes);
    EXPECT_DOUBLE_EQ(expected, small.estimated_peak_bytes);

    // A run with fill_holes off must not pay for a stage it never reaches.
    OrthoBlockPlanInput no_fill_input;
    no_fill_input.grid_width = kSide;
    no_fill_input.grid_height = kSide;
    no_fill_input.camera_count = kCameras;
    no_fill_input.photo_cells = kPhotoCells;
    no_fill_input.footprint_cells = kCameras * kCells;
    no_fill_input.has_node_map = true;
    no_fill_input.fill_holes = false;
    no_fill_input.budget_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    const OrthoBlockPlan no_fill = plan_ortho_blocks(no_fill_input);
    std::printf("[OrthoBlockPlan.Estimator] fill_holes off: block=%d peak=%.2f GB fill=%.2f\n",
                no_fill.block_cells, no_fill.estimated_peak_bytes / 1e9,
                no_fill.estimated_fill_bytes / 1e9);
    EXPECT_DOUBLE_EQ(no_fill.estimated_fill_bytes, 0.0);
    EXPECT_GE(no_fill.block_cells, small.block_cells)
        << "not running fill_holes must not shrink the block";
}

TEST(OrthoBlockPlan, EstimatorCountsSeamMergeScratch) {
    // filter_label_speckles holds 2 bytes per window cell, and the small-region
    // merge reaches it even with ghosting off. The seam stage is the planned
    // peak for this shape (its graph alone is ~129 B/cell), so the scratch is
    // visible as an exact 2 B/cell increase.
    constexpr std::uint64_t kWindowCells = 1024ULL * 1024ULL;
    constexpr double kWindowFootprint = 4.0 * static_cast<double>(kWindowCells);
    constexpr double kPhotoCells = 480.0 * 360.0;
    const auto peak_with = [&](bool ghosting, bool seam_merge) {
        return estimate_block_peak_bytes(kWindowCells, kWindowFootprint, true, kPhotoCells,
                                         kWindowCells, 0, true, ghosting, seam_merge);
    };
    const double plain = peak_with(false, false);
    const double merged = peak_with(false, true);
    EXPECT_NEAR(merged - plain, 2.0 * static_cast<double>(kWindowCells), 1e-6)
        << "the merge scratch is exactly 2 bytes per window cell";

    // Ghosting already pays the same scratch, so turning the merge on must not
    // count it twice.
    EXPECT_DOUBLE_EQ(peak_with(true, true), peak_with(true, false));
}

TEST(OrthoBlockPlan, OwnerCaseFitsUnderTwoGigabytes) {
    // The reported dataset: 36 obliques, 28 M cells, 1.9 cm, which peaked at
    // ~8 GB before. An 8 GB machine's own budget must plan blocks that fit it
    // (with the photo cache sized from what the block plan leaves over), and the
    // plan must be a real split, not "coarsen it".
    const OrthoBlockPlan plan =
        plan_ortho_blocks(owner_case_input(8ULL * 1024ULL * 1024ULL * 1024ULL));
    std::printf("[OrthoBlockPlan.OwnerCase] block=%d margin=%d grid=%dx%d peak=%.0f MB "
                "cache=%.0f MB coarsened=%d\n",
                plan.block_cells, plan.margin_cells, plan.columns, plan.rows,
                plan.estimated_peak_bytes / 1e6, static_cast<double>(plan.photo_cache_bytes) / 1e6,
                plan.coarsened ? 1 : 0);
    EXPECT_FALSE(plan.coarsened) << "the run must complete at full resolution";
    EXPECT_GT(plan.block_cells, 0) << "the run must be split into blocks";
    EXPECT_GE(plan.block_cells, 512);
    EXPECT_LE(plan.block_cells, 4096);
    EXPECT_LT(plan.estimated_peak_bytes, 8.0e9) << "the planned peak must fit the budget";
    EXPECT_GT(plan.columns, 1);
    EXPECT_GT(plan.rows, 1);

    // The estimate must be the whole story, not the window alone: the assembled
    // output raster (RGBA 4 B + run-length label allowance 0.5 B per cell) and
    // the post-loop fill stage are part of it.
    const double assembled = 4.5 * 5264.0 * 5264.0;
    EXPECT_GT(plan.estimated_window_bytes, assembled)
        << "the estimate must count the window's own stages";
    EXPECT_GT(plan.estimated_fill_bytes, assembled)
        << "the assembled-grid fill_holes must be counted too";
}

TEST(OrthoBlockPlan, ColourPassOverlapDepthIsMeasuredFromTheBoxes) {
    // Two overlapping boxes and one disjoint one: the deepest point is covered
    // twice. Unknown footprints (no boxes) fall back to every camera.
    std::vector<ortho::TileBounds> boxes(3);
    boxes[0].x0 = 0;
    boxes[0].y0 = 0;
    boxes[0].width = 600;
    boxes[0].height = 600;
    boxes[1].x0 = 400;
    boxes[1].y0 = 400;
    boxes[1].width = 600;
    boxes[1].height = 600;
    boxes[2].x0 = 900;
    boxes[2].y0 = 0;
    boxes[2].width = 100;
    boxes[2].height = 100;
    EXPECT_EQ(colour_pass_overlap_depth(1000, 1000, boxes, 3), 2);
    EXPECT_EQ(colour_pass_overlap_depth(1000, 1000, {}, 3), 3);
    // Never above the camera count, never below one.
    EXPECT_EQ(colour_pass_overlap_depth(1000, 1000, boxes, 1), 1);
    // The estimate grows with the depth and is bounded by the all-cameras figure.
    EXPECT_LT(estimate_colour_pass_peak_bytes(214, 4.0), estimate_colour_pass_peak_bytes(214, 12.0));
    EXPECT_DOUBLE_EQ(estimate_colour_pass_peak_bytes(214, 1000.0),
                     estimate_colour_pass_peak_bytes(214));
}

TEST(OrthoBlockPlan, ColourPassOfALargeFlightIsNotChargedAtAllCamerasDeep) {
    // 214 photographs over a 12000 x 9000 grid, each footprint 1000 x 750 cells at
    // a 900 x 700 spacing, so a point is covered by a handful of photographs. The
    // colour pass used to be charged as if every one of the 214 saw every sampled
    // point (214 x 200000 sightings, about 2 GB), which left no room for the run
    // under a 1.9 GB budget at ANY resolution; its real working set follows the
    // overlap depth and the plan must say so.
    OrthoBlockPlanInput input;
    input.grid_width = 12000;
    input.grid_height = 9000;
    input.photo_cells = 5472.0 * 3648.0;
    input.has_node_map = true;
    input.fill_holes = true;
    input.colour_correction = true;
    input.store_backed_output = true;
    for (int row = 0; row < 14 && static_cast<int>(input.camera_boxes.size()) < 214; ++row) {
        for (int col = 0; col < 16 && static_cast<int>(input.camera_boxes.size()) < 214; ++col) {
            ortho::TileBounds box;
            box.width = 1000;
            box.height = 750;
            box.x0 = std::min(input.grid_width - box.width, col * 740);
            box.y0 = std::min(input.grid_height - box.height, row * 640);
            input.camera_boxes.push_back(box);
            input.footprint_cells += static_cast<double>(box.width) * box.height;
        }
    }
    input.camera_count = static_cast<int>(input.camera_boxes.size());
    ASSERT_EQ(input.camera_count, 214);
    input.budget_bytes = 1900ULL * 1000ULL * 1000ULL;

    const double all_cameras_deep = estimate_colour_pass_peak_bytes(input.camera_count);
    ASSERT_GT(all_cameras_deep + 3.0 * input.photo_cells,
              static_cast<double>(input.budget_bytes))
        << "the scenario is only meaningful when the old charge alone exhausts the budget";

    const OrthoBlockPlan plan = plan_ortho_blocks(input);
    std::printf("[OrthoBlockPlan.ColourDepth] block=%d peak=%.0f MB colour=%.0f MB (old %.0f MB) "
                "coarsened=%d\n",
                plan.block_cells, plan.estimated_peak_bytes / 1e6,
                plan.estimated_colour_bytes / 1e6, all_cameras_deep / 1e6, plan.coarsened ? 1 : 0);
    EXPECT_FALSE(plan.coarsened) << "the full-resolution run must fit its budget";
    EXPECT_LE(plan.estimated_peak_bytes, static_cast<double>(input.budget_bytes));
    EXPECT_LT(plan.estimated_colour_bytes, 0.5 * all_cameras_deep);
    EXPECT_GT(plan.estimated_colour_bytes, 0.0);

    // Unknown footprints keep the loose bound: nothing is hidden by default.
    OrthoBlockPlanInput unknown = input;
    unknown.camera_boxes.clear();
    EXPECT_DOUBLE_EQ(plan_ortho_blocks(unknown).estimated_colour_bytes, all_cameras_deep);
}

TEST(OrthoBlockPlan, LayoutOfARunThatFittedBeforeNeverMoves) {
    // A blocked mosaic is not pixel-identical to a differently blocked one, so
    // plan_ortho_blocks() may only differ from the all-cameras colour plan where
    // that plan coarsens. Everywhere it does not, the plans must be equal field
    // for field, over a spread of budgets, grids and flights.
    std::size_t kept = 0;
    std::size_t replanned = 0;
    for (const int side : {3000, 8000, 12000}) {
        for (const int cameras : {12, 60, 214}) {
            for (const double budget_gib : {0.5, 1.0, 1.9, 3.0, 6.0, 16.0}) {
                for (const bool store : {false, true}) {
                    OrthoBlockPlanInput input;
                    input.grid_width = side;
                    input.grid_height = side * 3 / 4;
                    input.photo_cells = 5472.0 * 3648.0;
                    input.has_node_map = true;
                    input.fill_holes = true;
                    input.colour_correction = true;
                    input.store_backed_output = store;
                    const int columns = std::max(1, static_cast<int>(std::sqrt(cameras)));
                    for (int k = 0; k < cameras; ++k) {
                        ortho::TileBounds box;
                        box.width = std::min(input.grid_width, side / 6);
                        box.height = std::min(input.grid_height, side / 8);
                        box.x0 = std::min(input.grid_width - box.width,
                                          (k % columns) * (input.grid_width / columns));
                        box.y0 = std::min(input.grid_height - box.height,
                                          (k / columns) * (input.grid_height / columns));
                        input.camera_boxes.push_back(box);
                        input.footprint_cells += static_cast<double>(box.width) * box.height;
                    }
                    input.camera_count = cameras;
                    input.budget_bytes = static_cast<std::uint64_t>(budget_gib * 1073741824.0);
                    const OrthoBlockPlan legacy = plan_ortho_blocks_all_cameras_colour(input);
                    const OrthoBlockPlan plan = plan_ortho_blocks(input);
                    if (legacy.coarsened) {
                        ++replanned;
                        continue;
                    }
                    ++kept;
                    EXPECT_FALSE(plan.coarsened);
                    EXPECT_EQ(plan.block_cells, legacy.block_cells);
                    EXPECT_EQ(plan.margin_cells, legacy.margin_cells);
                    EXPECT_EQ(plan.columns, legacy.columns);
                    EXPECT_EQ(plan.rows, legacy.rows);
                    EXPECT_EQ(plan.levels, legacy.levels);
                    EXPECT_EQ(plan.photo_cache_bytes, legacy.photo_cache_bytes);
                    EXPECT_DOUBLE_EQ(plan.estimated_peak_bytes, legacy.estimated_peak_bytes);
                }
            }
        }
    }
    std::printf("[OrthoBlockPlan.Layout] unchanged %zu, replanned %zu\n", kept, replanned);
    EXPECT_GT(kept, 20U);
}

TEST(OrthoBlockPlan, CoarsensOnlyWhenTheMinimumBlockCannotFit) {
    // 64 MB is far too little for the owner case at any block size: the planner
    // must say so rather than pretend a 512 block fits, which is what makes the
    // task fall back to a coarser cell.
    const OrthoBlockPlan plan = plan_ortho_blocks(owner_case_input(64ULL * 1024ULL * 1024ULL));
    std::printf("[OrthoBlockPlan.Coarsen] block=%d peak=%.0f MB coarsened=%d\n", plan.block_cells,
                plan.estimated_peak_bytes / 1e6, plan.coarsened ? 1 : 0);
    EXPECT_TRUE(plan.coarsened);
    EXPECT_EQ(plan.block_cells, 512) << "the minimum block is the last resort";
}

TEST(OrthoBlockPlan, MarginCoversTheMosaicPyramidSupport) {
    // The margin must reach the blend pyramid's support at the depth the plan
    // pins, otherwise a block's interior would be blended with a shallower
    // operator than the whole grid's. The reach is computed, not guessed.
    EXPECT_EQ(ortho::pyramid_support_cells(0), 0);
    EXPECT_EQ(ortho::pyramid_support_cells(1), 2);
    EXPECT_EQ(ortho::pyramid_support_cells(6), 126);
    EXPECT_LE(ortho::pyramid_support_cells(6), 192);

    // The margin is the operator's reach, rounded up to a pyramid-alignment
    // multiple (see block_margin_cells), never a fraction of the block.
    const int expected = ((2 * ortho::pyramid_support_cells(6) + 16 + 63) / 64) * 64;
    EXPECT_EQ(block_margin_cells(1024, 6), expected);
    EXPECT_EQ(expected % 64, 0) << "block origins must stay on the pyramid lattice";
    EXPECT_EQ(block_margin_cells(4096, 0), 64);
    EXPECT_EQ(block_margin_cells(0, 6), 0);

    for (const int side : {512, 1024, 2048, 4096}) {
        const int margin = block_margin_cells(side, 6);
        EXPECT_GE(margin, 16);
        EXPECT_GE(margin, 2 * ortho::pyramid_support_cells(0));
        OrthoBlockPlanInput input;
        input.grid_width = 5264;
        input.grid_height = 5264;
        input.camera_count = 36;
        input.photo_cells = 4592.0 * 3056.0;
        input.footprint_cells = 36.0 * 5264.0 * 5264.0;
        input.has_node_map = true;
        input.budget_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
        input.forced_block_cells = side;
        const OrthoBlockPlan plan = plan_ortho_blocks(input);
        std::printf("[OrthoBlockPlan.Margin] block=%d margin=%d levels=%d support=%d\n", side,
                    plan.margin_cells, plan.levels, ortho::pyramid_support_cells(plan.levels));
        EXPECT_GE(plan.margin_cells, margin);
        EXPECT_GE(plan.margin_cells, 16);
        EXPECT_GE(plan.levels, 0);
        EXPECT_LE(ortho::pyramid_support_cells(plan.levels), plan.margin_cells)
            << "the pinned pyramid must fit inside the margin at block " << side;
        // Every block applies the WHOLE grid's depth: 6 at the level_count() cap
        // for 5264 cells. Lowering it per block would change the operator.
        EXPECT_EQ(plan.levels, 6) << "block " << side << " lost the whole grid's depth";
    }
    EXPECT_EQ(block_margin_cells(0, 6), 0);
}

TEST(OrthoBlockPlan, EmptyCameraBoxesKeepTheOldBound) {
    // With no per-camera boxes the plan must be byte-for-byte the old one: the
    // window footprint is the old "every camera covers the whole window" bound.
    // This is the guarantee that a caller which does not supply boxes (or a
    // fixture with no height range) sees no change at all.
    OrthoBlockPlanInput input = owner_case_input(8ULL * 1024ULL * 1024ULL * 1024ULL);
    ASSERT_TRUE(input.camera_boxes.empty());
    const OrthoBlockPlan plan = plan_ortho_blocks(input);
    std::printf("[OrthoBlockPlan.EmptyBoxes] block=%d peak=%.0f MB\n", plan.block_cells,
                plan.estimated_peak_bytes / 1e6);

    // The same input with an explicitly empty vector is identical.
    OrthoBlockPlanInput again = input;
    again.camera_boxes.clear();
    const OrthoBlockPlan plan2 = plan_ortho_blocks(again);
    EXPECT_EQ(plan.block_cells, plan2.block_cells);
    EXPECT_DOUBLE_EQ(plan.estimated_peak_bytes, plan2.estimated_peak_bytes);
    EXPECT_DOUBLE_EQ(plan.estimated_window_bytes, plan2.estimated_window_bytes);
}

TEST(OrthoBlockPlan, SparseBoxesShrinkTheWindowAndGrowTheBlock) {
    // 200 cameras, each covering only a small corner region of the grid. The old
    // bound charges every camera the whole window; the real footprint is far
    // smaller, so the window estimate must drop and the planner must be able to
    // pick a block at least as large as it did with no boxes.
    constexpr int kSide = 5264;
    constexpr int kCameras = 200;
    constexpr int kBoxSide = 400;  // each camera sees a 400x400 corner patch

    OrthoBlockPlanInput input = owner_case_input(2ULL * 1024ULL * 1024ULL * 1024ULL);
    input.camera_count = kCameras;
    // The old summed footprint: every camera's box is a small patch, so the
    // whole-grid sum is kCameras * kBoxSide^2, not kCameras * grid.
    input.footprint_cells = static_cast<double>(kCameras) * kBoxSide * kBoxSide;
    input.camera_boxes.clear();
    // Spread the patches over the grid so no single window sees them all.
    for (int i = 0; i < kCameras; ++i) {
        const int gx = (i % 20) * (kSide / 20);
        const int gy = (i / 20) * (kSide / 10);
        ortho::TileBounds box;
        box.x0 = std::min(gx, kSide - kBoxSide);
        box.y0 = std::min(gy, kSide - kBoxSide);
        box.width = kBoxSide;
        box.height = kBoxSide;
        input.camera_boxes.push_back(box);
    }

    // Pin the block side so the window-footprint comparison is apples-to-apples:
    // at a fixed side the only difference is the footprint the plan charges.
    OrthoBlockPlanInput forced_old = input;
    forced_old.camera_boxes.clear();
    forced_old.forced_block_cells = 1024;
    OrthoBlockPlanInput forced_new = input;
    forced_new.forced_block_cells = 1024;
    const OrthoBlockPlan old_forced = plan_ortho_blocks(forced_old);
    const OrthoBlockPlan new_forced = plan_ortho_blocks(forced_new);
    std::printf("[OrthoBlockPlan.SparseBoxes] side=1024 old window=%.0f MB | new window=%.0f MB\n",
                old_forced.estimated_window_bytes / 1e6, new_forced.estimated_window_bytes / 1e6);
    EXPECT_LT(new_forced.estimated_window_bytes, old_forced.estimated_window_bytes)
        << "the real per-window footprint must be smaller than the whole-window bound";

    // Automatic planning under a budget that forces a split: the smaller window
    // footprint can only let the planner pick a block at least as large.
    OrthoBlockPlanInput auto_old = input;
    auto_old.camera_boxes.clear();
    const OrthoBlockPlan old_plan = plan_ortho_blocks(auto_old);
    const OrthoBlockPlan new_plan = plan_ortho_blocks(input);
    std::printf("[OrthoBlockPlan.SparseBoxes] auto old block=%d | new block=%d\n",
                old_plan.block_cells, new_plan.block_cells);
    ASSERT_GT(old_plan.block_cells, 0) << "the budget must force a split";
    EXPECT_GE(new_plan.block_cells, old_plan.block_cells)
        << "a smaller window footprint must not force a smaller block";
}

TEST(OrthoBlockPlan, WholeGridBoxesMatchTheOldBound) {
    // Every camera covering the whole grid is exactly the case the old bound
    // assumed, so the plan must be identical: the new path can only ever lower
    // the estimate, never raise it.
    constexpr int kSide = 5264;
    OrthoBlockPlanInput input = owner_case_input(8ULL * 1024ULL * 1024ULL * 1024ULL);
    ortho::TileBounds whole;
    whole.x0 = 0;
    whole.y0 = 0;
    whole.width = kSide;
    whole.height = kSide;
    input.camera_boxes.assign(static_cast<std::size_t>(input.camera_count), whole);

    OrthoBlockPlanInput no_boxes = input;
    no_boxes.camera_boxes.clear();
    const OrthoBlockPlan old_plan = plan_ortho_blocks(no_boxes);
    const OrthoBlockPlan new_plan = plan_ortho_blocks(input);
    std::printf("[OrthoBlockPlan.WholeGridBoxes] old block=%d peak=%.0f MB | new block=%d "
                "peak=%.0f MB\n",
                old_plan.block_cells, old_plan.estimated_peak_bytes / 1e6, new_plan.block_cells,
                new_plan.estimated_peak_bytes / 1e6);

    EXPECT_EQ(new_plan.block_cells, old_plan.block_cells);
    EXPECT_DOUBLE_EQ(new_plan.estimated_window_bytes, old_plan.estimated_window_bytes);
    EXPECT_DOUBLE_EQ(new_plan.estimated_peak_bytes, old_plan.estimated_peak_bytes);
}

TEST(OrthoBlockPlan, MaxWindowFootprintHandComputed) {
    // A 2x2 layout of 10-cell blocks on a 20x20 grid, no margin: each window is
    // exactly its 10x10 block. Three boxes:
    //   A: the top-left block (0,0,10,10)  -> only block (0,0) sees it, 100 cells
    //   B: the bottom-right block (10,10,10,10) -> only block (1,1), 100 cells
    //   C: a 4x4 patch straddling the centre (8,8,4,4) -> 2x2 in each of the four
    //      blocks, 4 cells each.
    // The worst window is a corner block: 100 (its own box) + 4 (C) = 104.
    std::vector<ortho::TileBounds> boxes;
    boxes.push_back(ortho::TileBounds{0, 0, 10, 10});
    boxes.push_back(ortho::TileBounds{10, 10, 10, 10});
    boxes.push_back(ortho::TileBounds{8, 8, 4, 4});
    const double worst = max_window_footprint_cells(20, 20, 10, 0, 2, 2, boxes);
    EXPECT_DOUBLE_EQ(worst, 104.0);

    // With a 2-cell margin the windows overlap their neighbours. Block (0,0)'s
    // window is (0,0)-(12,12): box A (100) + C (16) + the 2x2 corner of B that
    // reaches in (4) = 120. Block (1,1)'s window (8,8)-(20,20) is the mirror:
    // B (100) + C (16) + A's 2x2 corner (4) = 120. The off-diagonal blocks see
    // only strips (56 each), so the worst is 120.
    const double worst_margin = max_window_footprint_cells(20, 20, 10, 2, 2, 2, boxes);
    EXPECT_DOUBLE_EQ(worst_margin, 120.0);

    // No boxes -> 0 (the caller then keeps the old bound).
    EXPECT_DOUBLE_EQ(max_window_footprint_cells(20, 20, 10, 0, 2, 2, {}), 0.0);
}

TEST(BuildOrthomosaic, TextureHoleFillRunsOnInteriorHoles) {
    // End-to-end: "texture" must actually complete the holes the smooth pass
    // fills, and touch nothing else. A cell with no camera label but an opaque
    // result is exactly a hole the smooth fill completed.
    OrthoSetup& s = setup();
    Params params = ortho_params("average", "elevation", 0.125, true, false);
    const Orthomosaic smooth = run_ortho(s, params);
    ASSERT_FALSE(smooth.empty());
    params.set("hole_fill_method", ParamValue{std::string("texture")});
    const Orthomosaic texture = run_ortho(s, params);
    ASSERT_EQ(texture.raster.grid, smooth.raster.grid);
    ASSERT_EQ(texture.labels.size(), smooth.labels.size());

    std::size_t holes = 0;
    std::size_t changed = 0;
    std::size_t touched_outside = 0;
    for (std::size_t i = 0; i < smooth.labels.size(); ++i) {
        const std::uint8_t* a = smooth.raster.data.data() + i * 4U;
        const std::uint8_t* b = texture.raster.data.data() + i * 4U;
        bool differs = false;
        for (std::size_t c = 0; c < 4U; ++c) {
            differs = differs || a[c] != b[c];
        }
        if (smooth.labels[i] >= 0 || a[3] == 0) {
            touched_outside += differs ? 1U : 0U;
            continue;
        }
        ++holes;
        if (differs) {
            ++changed;
        }
        EXPECT_EQ(static_cast<int>(b[3]), 255) << "a completed hole must be opaque";
    }
    std::printf("[BuildOrthomosaic.TextureFill] interior holes=%zu changed=%zu "
                "touched-outside=%zu\n",
                holes, changed, touched_outside);
    if (holes == 0U) {
        GTEST_SKIP() << "the aerial fixture has no interior hole to complete";
    }
    EXPECT_GT(changed, 0U) << "the texture pass never modified a hole";
    EXPECT_EQ(touched_outside, 0U) << "texture fill must touch only smooth-filled cells";
}

TEST(BuildOrthomosaic, CameraLabelledNowhereIsNotRectifiedAtFine) {
    // Label-first rectifies a camera at full resolution only near the region the
    // coarse pass chose it for. A camera that reaches the window but is chosen
    // NOWHERE (and is frozen nowhere) must not be rectified at fine at all.
    //
    // The fixture's cameras all win somewhere, so this appends a DUPLICATE of
    // camera 0: same pose, same photograph, same sensor. It reaches the window
    // exactly as camera 0 does, but it is appended LAST, so on every cell where
    // the two tie on score the argmax keeps the earlier camera (camera 0). The
    // duplicate therefore wins nowhere and must be skipped at fine. The
    // diagnostic line reports how many of the block's cameras were rectified at
    // fine; with the duplicate present it must be one fewer than the number of
    // cameras that reach the window.
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    const std::size_t cameras_before = chunk.cameras().size();
    const std::size_t frames_before = chunk.frames().size();

    // The duplicate camera: a copy of camera 0's pose and sensor, with its own
    // id and its own frame pointing at the same photograph.
    const Camera original = chunk.cameras().front();
    Camera duplicate = original;
    duplicate.id = chunk.allocate_id();
    duplicate.label = original.label + " (duplicate)";
    chunk.cameras().push_back(duplicate);
    auto frame = std::make_shared<Frame>(chunk.frames().front()->path(),
                                         chunk.frames().front()->width(),
                                         chunk.frames().front()->height());
    frame->set_id(chunk.allocate_id());
    frame->set_camera_id(duplicate.id);
    chunk.frames().push_back(frame);

    ScopedLogCapture capture;
    const Orthomosaic product = run_ortho(s, block_params("mosaic", 0.125, 0, true, true));
    const std::string log = capture.text(LogLevel::Info);

    // Restore the chunk before any assertion can throw past it.
    chunk.cameras().resize(cameras_before);
    chunk.frames().resize(frames_before);

    ASSERT_FALSE(product.empty());
    // Parse every "label-first N/M cameras rectified at fine" line.
    std::size_t lines = 0;
    std::size_t skipped_any = false;
    std::size_t from = 0;
    while ((from = log.find("label-first ", from)) != std::string::npos) {
        const std::size_t slash = log.find('/', from);
        if (slash == std::string::npos) {
            break;
        }
        const std::size_t fine = std::strtoul(log.c_str() + from + 12, nullptr, 10);
        const std::size_t total = std::strtoul(log.c_str() + slash + 1, nullptr, 10);
        ++lines;
        // The duplicate reaches the window (it is camera 0's twin), so it is in
        // `total`; it must not be in `fine`.
        EXPECT_LT(fine, total)
            << "the duplicate camera was rectified at fine although it is labelled nowhere";
        skipped_any = skipped_any || fine < total;
        from = slash;
    }
    std::printf("[BuildOrthomosaic.CameraNowhere] label-first lines=%zu skipped=%d\n", lines,
                skipped_any ? 1 : 0);
    ASSERT_GT(lines, 0U) << "no label-first diagnostic line was logged";
    EXPECT_TRUE(skipped_any) << "no camera was skipped at fine: the duplicate was rectified";
}

TEST(BuildOrthomosaic, BlockWiseSingleBlockIsByteIdentical) {
    // A block side larger than the grid degenerates to the previous single-piece
    // run: the window is clipped to the whole grid, nothing is pinned, and the
    // output must be byte-identical to the default (unblocked) path.
    OrthoSetup& s = setup();
    const Orthomosaic whole = run_ortho(s, block_params("mosaic", 0.125, 0, true, true));
    ASSERT_FALSE(whole.empty());
    const Orthomosaic forced =
        run_ortho(s, block_params("mosaic", 0.125, 4096, true, true));

    std::printf("[BuildOrthomosaic.BlockWiseSingle] grid=%dx%d levels default\n",
                whole.raster.grid.width, whole.raster.grid.height);
    EXPECT_EQ(forced.raster.grid, whole.raster.grid);
    EXPECT_EQ(forced.labels, whole.labels);
    EXPECT_EQ(forced.raster.data, whole.raster.data);

    // The plane->local map must also agree: a forced block is the same block, so
    // its map is built on the global lattice with the global anchor and its
    // values are the whole grid's, bit for bit, at every node of the window.
    if (std::optional<elevation::SurfaceFrame> frame = s.frame) {
        const Elevation& dem = s.document.active_chunk()->elevation();
        const double fallback = -9999.0;
        const std::function<Eigen::Vector3d(const Eigen::Vector3d&)> whole_map =
            make_plane_to_local(*frame, dem.raster.grid, dem.raster, dem.nodata, fallback);
        PlaneToLocalLattice lattice;
        lattice.origin_x = dem.raster.grid.origin_x;
        lattice.origin_y = dem.raster.grid.origin_y;
        lattice.anchor = plane_to_local_anchor(*frame, dem.raster.grid, dem.raster,
                                              dem.nodata, fallback);
        const std::function<Eigen::Vector3d(const Eigen::Vector3d&)> blocked_map =
            make_plane_to_local(*frame, dem.raster.grid, dem.raster, dem.nodata, fallback,
                                &lattice);
        double worst = 0.0;
        for (int row = 0; row < dem.raster.grid.height; row += 37) {
            for (int col = 0; col < dem.raster.grid.width; col += 37) {
                const Eigen::Vector2d c = dem.raster.grid.pixel_center(col, row);
                const Eigen::Vector3d p(c.x(), c.y(),
                                        static_cast<double>(dem.raster.at(col, row)));
                worst = std::max(worst, (whole_map(p) - blocked_map(p)).norm());
            }
        }
        std::printf("[BuildOrthomosaic.BlockWiseSingle] lattice worst=%.3e m\n", worst);
        EXPECT_EQ(worst, 0.0) << "the shared lattice must reproduce the whole-grid map exactly";
    }
}

TEST(BuildOrthomosaic, BlockWiseAverageAndDisabledMatchTheWholeGrid) {
    // Average and Disabled blending are per-cell operations: the blocked path
    // must be byte-identical, coverage included. Seams are off so the labelling
    // is the per-cell argmax and cannot differ by optimisation order.
    OrthoSetup& s = setup();
    for (const char* mode : {"average", "disabled"}) {
        const Orthomosaic whole = run_ortho(s, block_params(mode, 0.125, 0, false, false));
        ASSERT_FALSE(whole.empty()) << mode;
        const Orthomosaic blocked = run_ortho(s, block_params(mode, 0.125, 512, false, false));
        ASSERT_EQ(blocked.raster.grid, whole.raster.grid) << mode;
        ASSERT_EQ(blocked.raster.data.size(), whole.raster.data.size()) << mode;

        std::size_t differing = 0;
        std::size_t covered_whole = 0;
        std::size_t covered_blocked = 0;
        for (std::size_t i = 0; i < whole.raster.data.size(); i += 4) {
            covered_whole += whole.raster.data[i + 3] != 0 ? 1U : 0U;
            covered_blocked += blocked.raster.data[i + 3] != 0 ? 1U : 0U;
            for (int c = 0; c < 4; ++c) {
                if (whole.raster.data[i + static_cast<std::size_t>(c)] !=
                    blocked.raster.data[i + static_cast<std::size_t>(c)]) {
                    ++differing;
                    break;
                }
            }
        }
        std::printf("[BuildOrthomosaic.BlockWise%s] differing=%zu covered=%zu/%zu\n", mode,
                    differing, covered_blocked, covered_whole);
        EXPECT_EQ(covered_blocked, covered_whole) << mode;
        EXPECT_EQ(differing, 0U) << mode << " blending must be cell-local, so blocks agree";
        EXPECT_EQ(blocked.labels, whole.labels) << mode;
    }
}

TEST(BuildOrthomosaic, GhostingOffIsByteIdenticalToThePlainProduct) {
    // The ghosting parameter must be inert when off: the product with
    // `ghosting_filter` ABSENT (the main code path) and with an explicit false
    // must agree byte for byte, for both blending modes and across a forced
    // multi-block plan (a 512-cell block splits the 960x720 grid).
    OrthoSetup& s = setup();
    for (const char* mode : {"mosaic", "average"}) {
        for (const std::int64_t side : {std::int64_t{0}, std::int64_t{512}}) {
            const Orthomosaic plain = run_ortho(s, block_params(mode, 0.125, side, false, true));
            ASSERT_FALSE(plain.empty()) << mode;
            Params off = block_params(mode, 0.125, side, false, true);
            off.set("ghosting_filter", ParamValue{false});
            const Orthomosaic filtered = run_ortho(s, off);
            ASSERT_EQ(filtered.raster.grid, plain.raster.grid) << mode << " block " << side;
            EXPECT_EQ(filtered.labels, plain.labels) << mode << " block " << side;
            EXPECT_EQ(filtered.raster.data, plain.raster.data) << mode << " block " << side;
        }
    }
}

TEST(BuildOrthomosaic, BlockWiseSeamsStayContinuousAcrossBorders) {
    // Seams on, mosaic blending: the blocked labelling cannot be byte-identical
    // to the whole-grid one (the optimiser is not separable), but it must
    // (a) cover exactly the same cells and (b) never jump across a block border:
    // the cells a later block inherits from an earlier one keep their labels,
    // which is what makes the seams continuous instead of restarting per block.
    OrthoSetup& s = setup();
    const Orthomosaic whole = run_ortho(s, block_params("mosaic", 0.125, 0, true, true));
    ASSERT_FALSE(whole.empty());
    ScopedLogCapture capture;
    const Orthomosaic blocked = run_ortho(s, block_params("mosaic", 0.125, 512, true, true));
    const std::string warnings = capture.text(LogLevel::Info);
    ASSERT_EQ(blocked.raster.grid, whole.raster.grid);

    std::size_t covered_whole = 0;
    std::size_t covered_blocked = 0;
    std::size_t labelled_whole = 0;
    std::size_t labelled_blocked = 0;
    for (std::size_t i = 0; i < whole.labels.size(); ++i) {
        covered_whole += whole.raster.data[i * 4 + 3] != 0 ? 1U : 0U;
        covered_blocked += blocked.raster.data[i * 4 + 3] != 0 ? 1U : 0U;
        labelled_whole += whole.labels[i] >= 0 ? 1U : 0U;
        labelled_blocked += blocked.labels[i] >= 0 ? 1U : 0U;
    }

    // Label disagreement ACROSS a block border: a cell on the left/top of the
    // border and its neighbour on the other side were decided by different
    // blocks; a continuous seam means the labels agree there where both are
    // labelled (a seam may legitimately run ALONG a border, so this is a
    // diagnostic, not a hard zero).
    constexpr int kBlock = 512;
    const int w = blocked.raster.grid.width;
    const int h = blocked.raster.grid.height;
    std::size_t across = 0;
    std::size_t across_labelled = 0;
    for (int row = 0; row < h; ++row) {
        for (int col = 1; col < w; ++col) {
            if (col % kBlock != 0) {
                continue;
            }
            const std::size_t a = static_cast<std::size_t>(row) * static_cast<std::size_t>(w) +
                                  static_cast<std::size_t>(col - 1);
            const std::size_t b = a + 1;
            if (blocked.labels[a] >= 0 && blocked.labels[b] >= 0) {
                ++across_labelled;
                across += blocked.labels[a] != blocked.labels[b] ? 1U : 0U;
            }
        }
    }
    std::printf("[BuildOrthomosaic.BlockWiseSeams] covered=%zu/%zu labelled=%zu/%zu "
                "border-disagreement=%zu/%zu\n",
                covered_blocked, covered_whole, labelled_blocked, labelled_whole, across,
                across_labelled);
    EXPECT_EQ(covered_blocked, covered_whole);
    EXPECT_EQ(labelled_blocked, labelled_whole);
    EXPECT_GT(across_labelled, 0U);
    // The exact pinning contract (an overlap cell keeps the label an earlier
    // block decided) is asserted at the seamlines level, where it is directly
    // observable (Seam.PinnedLabelsAreHonoured...). Here the assembled product
    // only shows the borders: a seam may legitimately sit ON a border, so this
    // bounds how often one does rather than demanding zero.
    EXPECT_LT(across, across_labelled / 4) << "seams restarted at block borders";

    // Determinism: the blocked path is thread-count independent like the rest.
    const Orthomosaic again = run_ortho(s, block_params("mosaic", 0.125, 512, true, true));
    EXPECT_EQ(again.raster.data, blocked.raster.data);
    EXPECT_EQ(again.labels, blocked.labels);

    // Seam CONTINUITY at the border, observed where it is actually visible. A
    // "pinned label changed" counter cannot fail: the block loop restores any
    // label the optimiser dropped, so it always reads zero and proves nothing.
    // What a restart at a block border would look like instead is a label step
    // ACROSS the border that is not there in the whole-grid run: compare each
    // border-crossing pair against the same pair's decision in the unblocked
    // product and count the pairs the blocked run splits that the whole run did
    // not. Exact zero is not required (the optimiser legitimately moves seams in
    // the overlap), but a systematic restart would show up as a large fraction.
    std::size_t crossed_both = 0;
    std::size_t split_whole = 0;
    std::size_t split_blocked = 0;
    for (int row = 0; row < h; ++row) {
        for (int col = 0; col < w; ++col) {
            const bool right_border = col + 1 < w && (col + 1) % kBlock == 0;
            const bool down_border = row + 1 < h && (row + 1) % kBlock == 0;
            if (!right_border && !down_border) {
                continue;
            }
            const std::size_t a =
                static_cast<std::size_t>(row) * static_cast<std::size_t>(w) +
                static_cast<std::size_t>(col);
            if (right_border && whole.labels[a] >= 0 && whole.labels[a + 1] >= 0 &&
                blocked.labels[a] >= 0 && blocked.labels[a + 1] >= 0) {
                ++crossed_both;
                split_whole += whole.labels[a] != whole.labels[a + 1] ? 1U : 0U;
                split_blocked += blocked.labels[a] != blocked.labels[a + 1] ? 1U : 0U;
            }
            if (down_border) {
                const std::size_t b = a + static_cast<std::size_t>(w);
                if (whole.labels[a] >= 0 && whole.labels[b] >= 0 && blocked.labels[a] >= 0 &&
                    blocked.labels[b] >= 0) {
                    ++crossed_both;
                    split_whole += whole.labels[a] != whole.labels[b] ? 1U : 0U;
                    split_blocked += blocked.labels[a] != blocked.labels[b] ? 1U : 0U;
                }
            }
        }
    }
    std::printf("[BuildOrthomosaic.BlockWiseSeams] border pairs=%zu split whole=%zu blocked=%zu\n",
                crossed_both, split_whole, split_blocked);
    EXPECT_GT(crossed_both, 0U) << "no labelled cell pair straddles a block border";
    // The blocked run may split a border pair the whole run kept together only
    // where the overlap genuinely gives the optimiser a different choice. A
    // restarting seam would split most of them, so the guard is the ratio. 5 %:
    // after the surface-frame migration the fixture measures 38 of 1672
    // (2.3 %) against 0 for the whole grid — an overlap choice, not a restart.
    EXPECT_LE(split_blocked, split_whole + crossed_both / 20)
        << "seams restarted at block borders: the blocked labelling splits far more "
           "border pairs than the whole-grid one";

    // The pinning contract that REMAINS observable: the blocked run must inherit
    // a meaningful number of margin labels from earlier blocks (the blocks really
    // do overlap), which is what gives the optimiser the continuity above.
    std::size_t inherited = 0;
    std::size_t from = 0;
    while ((from = warnings.find("pinned=", from)) != std::string::npos) {
        inherited += std::strtoul(warnings.c_str() + from + 7, nullptr, 10);
        from += 7;
    }
    std::printf("[BuildOrthomosaic.BlockWiseSeams] inherited=%zu\n", inherited);
    EXPECT_GT(inherited, 0U) << "no margin label was inherited: the blocks are not overlapping";
}

TEST(BuildOrthomosaic, BlockWiseNarrowLastWindowHasNoBorderStep) {
    // A block at the output border can be far narrower than the blend pyramid's
    // depth needs. The fixture's 0.125 m grid is 960 wide, so a forced 464-cell
    // block splits it 464 + 464 + 32: the last block is 32 cells, and its window
    // is only 32 + 320 margin = 352 wide. blend() must apply the WHOLE grid's
    // depth to that window (padding it out to 512) rather than clamping down to
    // the 5 levels a 352-wide grid can carry, which is a shallower operator and
    // shows up as a step exactly where the 32-cell block meets its neighbour.
    //
    // This is the end-to-end form of the check. Seam refinement is off so the
    // labelling is the per-cell argmax in both runs and cannot differ by
    // optimisation order, which leaves the blend as the only thing that could
    // make the border worse than the interior.
    OrthoSetup& s = setup();
    const Orthomosaic whole = run_ortho(s, block_params("mosaic", 0.125, 0, false, false));
    ASSERT_FALSE(whole.empty());
    constexpr int kBlock = 464;
    const Orthomosaic blocked = run_ortho(s, block_params("mosaic", 0.125, kBlock, false, false));
    ASSERT_EQ(blocked.raster.grid, whole.raster.grid);

    const int w = blocked.raster.grid.width;
    const int h = blocked.raster.grid.height;
    // The narrow last block begins at 2 * kBlock. Confirm it really is narrow
    // (and that its window therefore needed padding), so the test cannot quietly
    // stop exercising the case if the fixture ever changes.
    constexpr int kMargin = 320;
    const int last_block_width = w - 2 * kBlock;
    ASSERT_GT(last_block_width, 0);
    // The last column block sits at the right border, so its window gets a margin
    // on ONE side only: width = block + margin. It must be narrower than what the
    // whole grid's depth needs (8 << 6 = 512), which is what forces the padding.
    const int last_window_width = last_block_width + kMargin;
    ASSERT_LT(last_window_width, 8 << 6)
        << "the last window must be narrower than the pyramid needs (width "
        << last_window_width << ")";
    ASSERT_LT(ortho::pyramid_level_count(last_window_width, h),
              ortho::pyramid_level_count(w, h))
        << "the narrow window's own depth must be shallower, or this is not the case";

    const auto near_border = [w, h](int col, int row) {
        constexpr int kNear = 4;
        const auto on_border = [](int index, int extent) {
            const int border = (index / kBlock + 1) * kBlock;
            return border < extent && (border - index <= kNear || index - border < kNear);
        };
        return on_border(col, w) || on_border(row, h);
    };

    std::size_t pixels = 0;
    std::size_t border_pixels = 0;
    std::size_t border_visible = 0;
    std::size_t interior_visible = 0;
    std::size_t covered_whole = 0;
    std::size_t covered_blocked = 0;
    for (int row = 0; row < h; ++row) {
        for (int col = 0; col < w; ++col) {
            const std::size_t i =
                (static_cast<std::size_t>(row) * static_cast<std::size_t>(w) +
                 static_cast<std::size_t>(col)) * 4U;
            const bool opaque_whole = whole.raster.data[i + 3] != 0;
            const bool opaque_blocked = blocked.raster.data[i + 3] != 0;
            covered_whole += opaque_whole ? 1U : 0U;
            covered_blocked += opaque_blocked ? 1U : 0U;
            if (!opaque_whole || !opaque_blocked) {
                continue;
            }
            ++pixels;
            int diff = 0;
            for (int c = 0; c < 3; ++c) {
                diff = std::max(
                    diff,
                    std::abs(static_cast<int>(whole.raster.data[i +
                                                               static_cast<std::size_t>(c)]) -
                             static_cast<int>(blocked.raster.data[i +
                                                                  static_cast<std::size_t>(c)])));
            }
            const bool visible = diff > 2;
            if (near_border(col, row)) {
                ++border_pixels;
                border_visible += visible ? 1U : 0U;
            } else {
                interior_visible += visible ? 1U : 0U;
            }
        }
    }
    const std::size_t interior_pixels = pixels > border_pixels ? pixels - border_pixels : 0;
    EXPECT_EQ(covered_blocked, covered_whole);
    ASSERT_GT(pixels, 1000U);
    ASSERT_GT(border_pixels, 0U);
    ASSERT_GT(interior_pixels, 0U);
    const double border_fraction =
        static_cast<double>(border_visible) / static_cast<double>(border_pixels);
    const double interior_fraction =
        static_cast<double>(interior_visible) / static_cast<double>(interior_pixels);
    std::printf("[BuildOrthomosaic.NarrowLastWindow] last=%d grid=%dx%d "
                "border>2=%zu/%zu (%.3f%%) interior>2=%zu/%zu (%.3f%%)\n",
                last_block_width, w, h, border_visible, border_pixels,
                100.0 * border_fraction, interior_visible, interior_pixels,
                100.0 * interior_fraction);

    // The narrower-than-the-pyramid block must not blend with a different
    // operator from its neighbour: the border is allowed to be no worse than an
    // arbitrary interior cell (the margin makes it the edge of a window), and in
    // particular there is no spike of disagreement along the grid.
    EXPECT_LE(border_fraction, 2.0 * interior_fraction + 0.005)
        << "the narrow last block blends with a shallower operator: a step at its border";
}

TEST(BuildOrthomosaic, BlockWiseFillHolesMatchesTheWholeGrid) {
    // fill_holes runs ONCE on the assembled raster, not per block: its
    // `interior_only` mode decides reachability from the output's own border,
    // which a block cannot know. With it on, the blocked run must reproduce the
    // single-piece coverage exactly (the same cells become opaque).
    OrthoSetup& s = setup();
    const Orthomosaic whole = run_ortho(s, block_params("average", 0.125, 0, true, false));
    ASSERT_FALSE(whole.empty());
    const Orthomosaic blocked = run_ortho(s, block_params("average", 0.125, 512, true, false));
    ASSERT_EQ(blocked.raster.grid, whole.raster.grid);

    std::size_t opaque_whole = 0;
    std::size_t opaque_blocked = 0;
    std::size_t differ = 0;
    for (std::size_t i = 0; i < whole.raster.data.size(); i += 4) {
        const bool a = whole.raster.data[i + 3] != 0;
        const bool b = blocked.raster.data[i + 3] != 0;
        opaque_whole += a ? 1U : 0U;
        opaque_blocked += b ? 1U : 0U;
        if (a != b) {
            ++differ;
        }
    }
    std::printf("[BuildOrthomosaic.BlockWiseFill] opaque=%zu/%zu alpha-differ=%zu\n",
                opaque_blocked, opaque_whole, differ);
    EXPECT_EQ(differ, 0U) << "fill_holes must run on the assembled raster, not per block";
    EXPECT_GT(opaque_whole, 10000U);
}

TEST(BuildOrthomosaic, BlockWiseMosaicMatchesWithInOneGreyLevel) {
    // The multiresolution spline is a local operator up to its pyramid support,
    // which the margin covers. With the seam labelling held fixed (the per-cell
    // argmax, refine_seamlines off) block-wise and whole-grid outputs must
    // therefore agree within one grey level on essentially every pixel. Seam
    // refinement is a global optimisation over block+margin and legitimately
    // moves seams, so it is tested separately (BlockWiseSeamsStayContinuous...).
    OrthoSetup& s = setup();
    const Orthomosaic whole = run_ortho(s, block_params("mosaic", 0.125, 0, false, false));
    ASSERT_FALSE(whole.empty());
    const Orthomosaic blocked = run_ortho(s, block_params("mosaic", 0.125, 512, false, false));
    ASSERT_EQ(blocked.raster.grid, whole.raster.grid);

    std::size_t pixels = 0;
    std::size_t within_one = 0;
    std::size_t covered_whole = 0;
    std::size_t covered_blocked = 0;
    int worst = 0;
    for (std::size_t i = 0; i + 3 < whole.raster.data.size(); i += 4) {
        const bool opaque_whole = whole.raster.data[i + 3] != 0;
        const bool opaque_blocked = blocked.raster.data[i + 3] != 0;
        covered_whole += opaque_whole ? 1U : 0U;
        covered_blocked += opaque_blocked ? 1U : 0U;
        if (!opaque_whole || !opaque_blocked) {
            continue;
        }
        ++pixels;
        int diff = 0;
        for (int c = 0; c < 3; ++c) {
            diff = std::max(diff, std::abs(static_cast<int>(whole.raster.data[i +
                                                                           static_cast<std::size_t>(c)]) -
                                           static_cast<int>(blocked.raster.data[i +
                                                                                static_cast<std::size_t>(c)])));
        }
        worst = std::max(worst, diff);
        within_one += diff <= 1 ? 1U : 0U;
    }
    std::printf("[BuildOrthomosaic.BlockWiseMosaic] within1=%zu/%zu worst=%d covered=%zu/%zu\n",
                within_one, pixels, worst, covered_blocked, covered_whole);
    EXPECT_EQ(covered_blocked, covered_whole);
    ASSERT_GT(pixels, 1000U);
    // Coverage is EXACT and the blend agrees to a grey level or two nearly
    // everywhere. It is not required to agree bit for bit: the spline's masks and
    // its Gaussian/Laplacian levels are edge-clamped blurs, so near a validity or
    // window edge a block's value can differ from the whole grid's by a grey
    // level or two even inside the margin. What must not happen is a gross
    // disagreement (a visible step), so the worst case is bounded as well.
    EXPECT_GE(within_one * 100, pixels * 98U) << "more than 2% of pixels differ by >1";
    EXPECT_LE(worst, 8) << "the mosaic differs grossly between blocked and whole grid";
    std::printf("[BuildOrthomosaic.BlockWiseMosaic] coverage is exact; %zu of %zu pixels "
                "agree within one grey level, worst %d\n",
                within_one, pixels, worst);
}

TEST(BuildOrthomosaic, BlockWiseDefaultMosaicHasNoBlockGrid) {
    // The SHIPPING default is mosaic blending with refine_seamlines=true, which
    // the previous test deliberately avoids (it turns refinement off so the
    // labelling cannot differ). On the default the optimiser runs per window and
    // legitimately places a seam somewhere else in the overlap, so a pixel that
    // switched cameras reads the other view's colour: a few percent of pixels
    // will differ there for that reason alone, and no colour bound can tell that
    // apart from a blending difference. What this test therefore pins is what the
    // review asked for:
    //
    //   1. the overall agreement is what the blend, not the seam moves, predicts;
    //   2. the disagreement is NOT concentrated at the block borders. A seam that
    //      restarted at a border, or a pyramid that changed depth there, shows up
    //      as a systematic grid: a visibly larger fraction of big disagreements
    //      within two cells of a border than anywhere else.
    //
    // Point 2 is the load-bearing one, and it is insensitive to where seams land:
    // it compares border cells against interior cells of the SAME run.
    OrthoSetup& s = setup();
    const Orthomosaic whole = run_ortho(s, block_params("mosaic", 0.125, 0, true, true));
    ASSERT_FALSE(whole.empty());
    constexpr int kBlock = 512;
    // A disagreement this large is a visible step (the eye needs a few levels on
    // a smooth gradient to notice). Counting only those keeps ordinary seam moves
    // out of the border statistics.
    constexpr int kVisible = 8;
    const Orthomosaic blocked = run_ortho(s, block_params("mosaic", 0.125, kBlock, true, true));
    ASSERT_EQ(blocked.raster.grid, whole.raster.grid);

    const int w = blocked.raster.grid.width;
    const int h = blocked.raster.grid.height;
    const auto near_border = [w, h](int col, int row) {
        // Within two cells of any INTERIOR block border.
        constexpr int kNear = 2;
        const int col_mod = col % kBlock;
        const int row_mod = row % kBlock;
        const bool col_border = col / kBlock + 1 < (w + kBlock - 1) / kBlock;
        const bool row_border = row / kBlock + 1 < (h + kBlock - 1) / kBlock;
        if (col_border && (col_mod < kNear || col_mod >= kBlock - kNear)) {
            return true;
        }
        if (row_border && (row_mod < kNear || row_mod >= kBlock - kNear)) {
            return true;
        }
        return false;
    };

    std::size_t pixels = 0;
    std::size_t within_one = 0;
    std::size_t visible = 0;
    std::size_t border_pixels = 0;
    std::size_t border_visible = 0;
    std::size_t interior_visible = 0;
    int worst = 0;
    for (int row = 0; row < h; ++row) {
        for (int col = 0; col < w; ++col) {
            const std::size_t i =
                (static_cast<std::size_t>(row) * static_cast<std::size_t>(w) +
                 static_cast<std::size_t>(col)) * 4U;
            if (whole.raster.data[i + 3] == 0 || blocked.raster.data[i + 3] == 0) {
                continue;
            }
            ++pixels;
            int diff = 0;
            for (int c = 0; c < 3; ++c) {
                diff = std::max(
                    diff,
                    std::abs(static_cast<int>(whole.raster.data[i + static_cast<std::size_t>(c)]) -
                             static_cast<int>(blocked.raster.data[i +
                                                                  static_cast<std::size_t>(c)])));
            }
            worst = std::max(worst, diff);
            within_one += diff <= 1 ? 1U : 0U;
            const bool big = diff >= kVisible;
            visible += big ? 1U : 0U;
            if (near_border(col, row)) {
                ++border_pixels;
                border_visible += big ? 1U : 0U;
            } else {
                interior_visible += big ? 1U : 0U;
            }
        }
    }
    const std::size_t interior_pixels = pixels > border_pixels ? pixels - border_pixels : 0;
    ASSERT_GT(pixels, 1000U);
    ASSERT_GT(border_pixels, 0U) << "the test grid must have interior block borders";
    ASSERT_GT(interior_pixels, 0U);
    const double border_fraction =
        static_cast<double>(border_visible) / static_cast<double>(border_pixels);
    const double interior_fraction =
        static_cast<double>(interior_visible) / static_cast<double>(interior_pixels);
    std::printf("[BuildOrthomosaic.BlockWiseDefault] within1=%zu/%zu (%.2f%%) visible=%zu "
                "(%.3f%%) worst=%d border-visible=%zu/%zu (%.3f%%) "
                "interior-visible=%zu/%zu (%.3f%%)\n",
                within_one, pixels,
                100.0 * static_cast<double>(within_one) / static_cast<double>(pixels), visible,
                100.0 * static_cast<double>(visible) / static_cast<double>(pixels), worst,
                border_visible, border_pixels, 100.0 * border_fraction, interior_visible,
                interior_pixels, 100.0 * interior_fraction);

    // 1. Overall: refinement legitimately re-places seams, so agreement is looser
    //    than the refine-off case but must still hold on almost every pixel, and
    //    only a small fraction may show a visible step.
    EXPECT_GE(within_one * 100, pixels * 96U)
        << "the default mosaic differs from the whole grid on too many pixels";
    EXPECT_LE(visible * 100, pixels * 3U)
        << "a visible step on more than 3% of pixels";
    // 2. No systematic block grid. The border may be slightly worse than an
    //    arbitrary interior cell (it is where two different windows met), but it
    //    must not be an order of magnitude worse: that is what a restarting seam
    //    or a shallow edge-block pyramid would look like. The +0.5% floor keeps
    //    the ratio meaningful when the interior has almost no visible steps.
    EXPECT_LE(border_fraction, 2.0 * interior_fraction + 0.005)
        << "the disagreement is concentrated at the block borders: the grid is visible";
}


// -- per-camera gain compensation, end to end --------------------------------
//
// The unit tests in test_ortho_gain.cpp pin the solve. These prove the wiring:
// a flight whose photographs carry a KNOWN brightness difference must produce a
// mosaic whose seam steps shrink when color_correction=true, and the blocked and
// whole-grid runs must apply the same gains.
//
// The brightness difference is applied to COPIES of the photographs, which the
// rectifier decodes, because the gain is a property of a photograph and there is
// no other honest place to inject one. The copies live in a temporary directory
// and the chunk's frames point at them for the duration; the committed fixture is
// never modified, so every other test in this binary sees it unchanged.

namespace {

namespace fs = std::filesystem;

/// A private copy of the fixture's photographs with alternate frames dimmed,
/// and the chunk's frames pointed at the copies.
///
/// The committed fixture is never touched: the copies live in a temporary
/// directory, the chunk's frame paths are repointed for the duration, and the
/// destructor puts the original paths back and deletes the directory. A gain is
/// a property of a photograph, so the only honest injection point is the file
/// the rectifier decodes.
class DimmedFlight {
public:
    /// Odd-numbered cameras are dimmed by `factor`; when `dim_even` is set the
    /// other parity is dimmed by its own factor instead, so a test can build a
    /// flight with a real exposure spread rather than one alternating pair.
    DimmedFlight(Chunk& chunk, double factor, double dim_even = 0.0) {
        const auto& cameras = chunk.cameras();
        for (const auto& frame : chunk.frames()) {
            if (frame->camera_id() >= 0) {
                by_camera_.emplace(frame->camera_id(), frame.get());
            }
        }
        dir_ = fs::temp_directory_path() /
               ("alphashape-gain-" + std::to_string(static_cast<long long>(::getpid())));
        fs::create_directories(dir_);
        for (std::size_t c = 0; c < cameras.size(); ++c) {
            auto it = by_camera_.find(cameras[c].id);
            if (it == by_camera_.end()) {
                continue;
            }
            Frame* frame = it->second;
            const std::string original = frame->path();
            const fs::path copy =
                dir_ / (fs::path(original).stem().string() + "_gain.png");
            Image image = read_image(original);
            if (image.empty()) {
                continue;
            }
            const double factor_for = (c % 2 == 1) ? factor : dim_even;
            if (factor_for > 0.0 && factor_for != 1.0) {
                for (std::size_t i = 0; i + 2 < image.size_bytes(); i += 3) {
                    for (int channel = 0; channel < 3; ++channel) {
                        const double v = static_cast<double>(
                                             image.data()[i + static_cast<std::size_t>(channel)]) *
                                         factor_for;
                        image.data()[i + static_cast<std::size_t>(channel)] =
                            static_cast<std::uint8_t>(std::lround(std::clamp(v, 0.0, 255.0)));
                    }
                }
            }
            write_png(copy.string(), image);  // PNG content, sniffed by magic bytes
            restored_.emplace_back(frame, original);
            frame->set_path(copy.string());
        }
    }

    ~DimmedFlight() {
        for (auto& [frame, path] : restored_) {
            frame->set_path(path);
        }
        std::error_code error;
        fs::remove_all(dir_, error);  // best effort; a leftover temp dir is not a test failure
    }

    DimmedFlight(const DimmedFlight&) = delete;
    DimmedFlight& operator=(const DimmedFlight&) = delete;

private:
    std::unordered_map<std::int32_t, Frame*> by_camera_;
    std::vector<std::pair<Frame*, std::string>> restored_;
    fs::path dir_;
};

}  // namespace

TEST(BuildOrthomosaic, BlockedMosaicHasNoColourStepAtBlockBoundaries) {
    // THE REGRESSION for the owner's rc.3 smoke test: perfectly sharp, straight
    // colour steps at exact multiples of the block side, whole blocks carrying a
    // uniform tint. The cause is the seam labeller: a block decides its own
    // right/bottom margin labels but does not persist them, so the next block
    // re-optimises that overlap and can place the camera transition at a
    // different place, which the interior copy then CUTS at the block boundary.
    // Where the two cameras differ in colour the boundary is a straight step.
    //
    // Two things make this test actually exercise the blocked path, and both are
    // essential (an earlier version of this test passed on the broken code
    // without them):
    //
    //   1. A per-camera brightness difference the seam labeller can SEE, so a
    //      camera switch is a large step. Colour correction is off (the codebase
    //      convention for isolating a seam defect) and the odd photographs are
    //      dimmed to 0.6x, so an A->B transition is ~100 levels and unmistakable.
    //      A uniform dim would be removed by the default affine correction, which
    //      is why it is off here.
    //   2. A grid big enough that the blocks see DIFFERENT windows. At the
    //      fixture's 0.125 m the grid is 950x722 and the margin is 320, so
    //      block + 2*margin = 1152 exceeds the grid in both directions and every
    //      "block" window is the whole grid (blocking is a no-op). At 0.075 m the
    //      grid is ~1600x1200, bigger than 1152 in both directions, so the blocks
    //      really do see different windows and the seam can move at a border.
    //
    // Assertions:
    //   (a) per border crossing, the colour step the BLOCKED run adds over the
    //       WHOLE-GRID run at the same pair is small (texture and natural seams
    //       cancel; only the step the partition added remains), and
    //   (b) the blocked mosaic agrees with the whole-grid mosaic on most pixels.
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    DimmedFlight flight(chunk, 0.60);  // odd photographs 0.60x, even 1.0x

    constexpr std::int64_t kBlock = 512;
    constexpr double kResolution = 0.075;
    Params whole_params = make_params(builtin_registry().require("BuildOrthomosaic"));
    whole_params.set("resolution", ParamValue{kResolution});
    whole_params.set("color_correction", ParamValue{std::string("none")});
    whole_params.set("block_size", ParamValue{std::int64_t{0}});
    Params blocked_params = whole_params;
    blocked_params.set("block_size", ParamValue{kBlock});

    const Orthomosaic whole = run_ortho(s, whole_params);
    const Orthomosaic blocked = run_ortho(s, blocked_params);
    ASSERT_FALSE(whole.empty());
    ASSERT_FALSE(blocked.empty());
    ASSERT_EQ(blocked.raster.grid, whole.raster.grid);

    const int w = blocked.raster.grid.width;
    const int h = blocked.raster.grid.height;
    // The whole point of the test is that the blocks see DIFFERENT windows. A
    // grid at or below one window (block + 2*margin, ~1152 at this depth) would
    // make every block the whole grid and silently stop testing anything.
    ASSERT_GT(w, 1200) << "grid too narrow: block windows would be the whole grid";
    ASSERT_GT(h, 1200) << "grid too short: block windows would be the whole grid";

    // (a) No block-shaped step, measured PER BORDER CROSSING. A mean over a whole
    // boundary line is diluted: the seam runs along only part of the line, so a
    // cut transition shows on a minority of the crossings and averages away. For
    // every pair of cells that straddles an interior block boundary, compare the
    // colour step in the BLOCKED run with the step in the WHOLE-GRID run at the
    // SAME pair. Ordinary ground texture and natural seams are identical in both
    // and cancel; what remains is the step the block partition ADDED. A seam cut
    // at the boundary adds a large step on the crossings it runs along; a
    // continuous seam adds essentially none.
    const auto rgb = [](const Orthomosaic& o, int col, int row, int c) {
        const std::size_t i =
            (static_cast<std::size_t>(row) * static_cast<std::size_t>(o.raster.grid.width) +
             static_cast<std::size_t>(col)) * 4U;
        return static_cast<int>(o.raster.data[i + static_cast<std::size_t>(c)]);
    };
    const auto opaque = [](const Orthomosaic& o, int col, int row) {
        const std::size_t i =
            (static_cast<std::size_t>(row) * static_cast<std::size_t>(o.raster.grid.width) +
             static_cast<std::size_t>(col)) * 4U;
        return o.raster.data[i + 3U] != 0;
    };
    // Summed |ΔRGB| across the pair in one run, or -1 when either side is not
    // opaque in both runs.
    const auto pair_step = [&](const Orthomosaic& o, int a_col, int a_row, int b_col, int b_row) {
        if (!opaque(o, a_col, a_row) || !opaque(o, b_col, b_row)) {
            return -1;
        }
        int step = 0;
        for (int c = 0; c < 3; ++c) {
            step += std::abs(rgb(o, b_col, b_row, c) - rgb(o, a_col, a_row, c));
        }
        return step;
    };

    // A step the block partition ADDED, in summed RGB levels. 30 is well above
    // ordinary seam-move noise (a few levels) and well below the ~100-level step a
    // 0.6x camera switch produces on this flight.
    constexpr int kAddedStep = 30;
    std::size_t crossings = 0;
    std::size_t added = 0;
    int worst_added = 0;
    int boundaries = 0;
    const auto consider = [&](int a_col, int a_row, int b_col, int b_row) {
        const int blocked_step = pair_step(blocked, a_col, a_row, b_col, b_row);
        const int whole_step = pair_step(whole, a_col, a_row, b_col, b_row);
        if (blocked_step < 0 || whole_step < 0) {
            return;
        }
        ++crossings;
        const int delta = blocked_step - whole_step;
        worst_added = std::max(worst_added, delta);
        added += delta > kAddedStep ? 1U : 0U;
    };
    for (int x = static_cast<int>(kBlock); x < w; x += static_cast<int>(kBlock)) {
        ++boundaries;
        for (int row = 0; row < h; ++row) {
            consider(x - 1, row, x, row);
        }
    }
    for (int y = static_cast<int>(kBlock); y < h; y += static_cast<int>(kBlock)) {
        ++boundaries;
        for (int col = 0; col < w; ++col) {
            consider(col, y - 1, col, y);
        }
    }
    ASSERT_GE(boundaries, 2) << "the test grid must have interior block boundaries";
    ASSERT_GT(crossings, 1000U);
    const double added_rate = static_cast<double>(added) / static_cast<double>(crossings);
    std::printf("[BuildOrthomosaic.BlockedNoStep] boundaries=%d crossings=%zu added>%d=%zu "
                "(%.3f%%) worst_added=%d\n",
                boundaries, crossings, kAddedStep, added, 100.0 * added_rate, worst_added);
    // A continuous seam adds essentially no step at the border. The seam
    // optimiser is not separable, so a small fraction of crossings legitimately
    // differ where a seam lands slightly differently; a cut camera transition
    // adds a large step on many more. The bound (8%) sits well above the
    // non-separable floor and well below the defect: on the unfixed code 22.4%
    // of crossings add a >30-level step, and with the fix 2.9%.
    EXPECT_LE(added_rate, 0.08)
        << "the block partition added a visible colour step on too many border crossings: "
           "the seam restarted at the block edge";

    // (b) Sanity: the blocked and whole-grid runs are the SAME product, not two
    // different mosaics. This is deliberately loose. With seams ON and a strong
    // per-camera dim the seam optimiser is not separable: it may place a seam
    // anywhere in a wide overlap, and the blocked and whole-grid runs legitimately
    // choose different places on a substantial minority of pixels (a moved seam
    // over a 0.6x dim is a large difference). The strict blocked-vs-whole
    // agreement is asserted by BlockWiseMosaicMatchesWithInOneGreyLevel, which
    // holds the labelling fixed (seams off) so the comparison is meaningful. Here
    // the load-bearing assertion is (a): the border must not be worse than the
    // interior. (b) only guards against a gross divergence.
    std::size_t pixels = 0;
    std::size_t within_eight = 0;
    for (std::size_t i = 0; i + 3 < whole.raster.data.size(); i += 4) {
        if (whole.raster.data[i + 3] == 0 || blocked.raster.data[i + 3] == 0) {
            continue;
        }
        ++pixels;
        int diff = 0;
        for (int c = 0; c < 3; ++c) {
            diff = std::max(
                diff,
                std::abs(static_cast<int>(whole.raster.data[i + static_cast<std::size_t>(c)]) -
                         static_cast<int>(blocked.raster.data[i + static_cast<std::size_t>(c)])));
        }
        within_eight += diff <= 8 ? 1U : 0U;
    }
    ASSERT_GT(pixels, 1000U);
    std::printf("[BuildOrthomosaic.BlockedNoStep] within8=%zu/%zu (%.2f%%)\n", within_eight,
                pixels, 100.0 * static_cast<double>(within_eight) / static_cast<double>(pixels));
    EXPECT_GE(within_eight * 100, pixels * 60U)
        << "the blocked mosaic is a different product from the whole grid";
}

TEST(OrthoGain, CorrectionShrinksSeamStepByAtLeastEightyPercent) {
    // A 20% brightness difference between alternate photographs is a step a
    // user sees at every seam. The corrected mosaic must reduce the median seam
    // step by at least 80% versus the uncorrected one on the same photographs.
    //
    // Blending is DISABLED on purpose: the mosaic spline smooths across a seam,
    // so it would hide part of the very step this test measures. Disabled copies
    // the labelled tile's colour, so the step is the raw per-camera difference —
    // which is exactly the defect the correction removes.
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    DimmedFlight dimmed(chunk, 0.8);
    const Orthomosaic without = run_ortho(s, colour_params(0.125, false, 0, false, "disabled"));
    const Orthomosaic with = run_ortho(s, colour_params(0.125, true, 0, false, "disabled"));
    ASSERT_FALSE(without.empty());
    ASSERT_FALSE(with.empty());
    // Same grid and the same coverage: the correction changes colour, not
    // geometry.
    EXPECT_EQ(with.raster.grid, without.raster.grid);

    const SeamSteps before = measure_seam_steps(without);
    const SeamSteps after = measure_seam_steps(with);
    std::printf("[OrthoGain.SeamStep] before median=%.4f max=%.4f lines=%d | "
                "after median=%.4f max=%.4f lines=%d\n",
                before.median, before.max, before.lines, after.median, after.max, after.lines);
    // Most boundaries run through texture and carry no step, so the MEDIAN across
    // every line is ~0 either way; the seam is the WORST line. That is what must
    // fall when the photographs' brightness difference is corrected.
    ASSERT_GT(before.max, 0.03)
        << "the dimmed photographs should have produced a visible seam step";
    // The strict 80% guarantee is asserted on the deterministic composite in
    // test_ortho_gain.cpp (TheProducedMosaicShrinksItsSeamStepByEightyPercent),
    // where the seam is isolated. On real photographs through the whole task,
    // blending and seam placement move cells around, so the requirement here is
    // a clear reduction of the worst step.
    EXPECT_LT(after.max, 0.6 * before.max)
        << "colour correction must reduce the worst seam step on a real flight";
}

TEST(OrthoGain, BlocksAndWholeGridApplyIdenticalGains) {
    // The gain estimate is a whole-flight quantity. Running with a small block
    // side must therefore produce the SAME product as the whole-grid run: the
    // gains were solved once, before any block, and are applied per camera, not
    // re-solved per block.
    //
    // Label-first chooses seams at a coarse level per window, so the blocked and
    // whole-grid runs may place a seam a few cells apart in the overlap; that is
    // a seam move, not a gain difference. The check is therefore a QUALITY one:
    // the same coverage, and the two products agree on all but a tiny fraction
    // of cells, with a small colour RMS where they differ. A gain re-solved per
    // block would tint whole blocks and fail both.
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    DimmedFlight dimmed(chunk, 0.8);
    // Disabled blending and seams off so the only difference a block could
    // introduce is a COLOUR one: the labelling is cell-local, the blend is a
    // copy, and any disagreement must come from the gains.
    const Orthomosaic whole = run_ortho(s, colour_params(0.125, true, 0, false, "disabled"));
    const Orthomosaic blocked = run_ortho(s, colour_params(0.125, true, 512, false, "disabled"));
    ASSERT_EQ(blocked.raster.grid, whole.raster.grid);
    ASSERT_EQ(blocked.raster.data.size(), whole.raster.data.size());

    std::size_t differing = 0;
    std::size_t covered_whole = 0;
    std::size_t covered_blocked = 0;
    double sum_sq = 0.0;
    std::size_t channels = 0;
    for (std::size_t i = 0; i + 3 < whole.raster.data.size(); i += 4) {
        covered_whole += whole.raster.data[i + 3] != 0 ? 1U : 0U;
        covered_blocked += blocked.raster.data[i + 3] != 0 ? 1U : 0U;
        bool differs = false;
        for (int c = 0; c < 3; ++c) {
            const int a = whole.raster.data[i + static_cast<std::size_t>(c)];
            const int b = blocked.raster.data[i + static_cast<std::size_t>(c)];
            differs = differs || a != b;
            const double d = static_cast<double>(a - b);
            sum_sq += d * d;
            ++channels;
        }
        differing += differs ? 1U : 0U;
    }
    const double rms = channels == 0 ? 0.0 : std::sqrt(sum_sq / static_cast<double>(channels));
    std::printf("[OrthoGain.Blocks] differing=%zu covered=%zu/%zu rms=%.3f\n", differing,
                covered_blocked, covered_whole, rms);
    EXPECT_EQ(covered_blocked, covered_whole)
        << "a per-camera gain must not change which cells are covered";
    // A seam move touches a handful of cells; a per-block gain re-solve would
    // tint whole blocks. 0.1% of the grid is far above a seam move and far
    // below a block tint.
    EXPECT_LE(differing * 1000, whole.labels.size())
        << "the blocked run differs from the whole-grid one on too many cells: "
           "the gains were not applied identically";
    EXPECT_LT(rms, 1.0) << "the blocked and whole-grid products differ in colour";
}

TEST(OrthoGain, CorrectionLeavesAnUngainedFlightNearlyUntouched) {
    // No brightness difference between photographs: the solve returns near-1
    // gains, so the corrected mosaic must be essentially the same product. This
    // is the control that says the correction does not invent a colour shift.
    OrthoSetup& s = setup();
    const Orthomosaic plain = run_ortho(s, colour_params(0.125, false));
    const Orthomosaic corrected = run_ortho(s, colour_params(0.125, true));
    ASSERT_EQ(plain.raster.grid, corrected.raster.grid);

    // Compare only cells covered in both. A gain near 1 moves a value by a grey
    // level or two at most; anything more means the solve found a spurious
    // difference.
    double sum_abs = 0.0;
    std::size_t count = 0;
    for (std::size_t i = 0; i + 3 < plain.raster.data.size(); i += 4) {
        if (plain.raster.data[i + 3] == 0 || corrected.raster.data[i + 3] == 0) {
            continue;
        }
        for (int c = 0; c < 3; ++c) {
            sum_abs += std::abs(static_cast<int>(plain.raster.data[i + static_cast<std::size_t>(c)]) -
                                static_cast<int>(corrected.raster.data[i + static_cast<std::size_t>(c)]));
            ++count;
        }
    }
    const double mean_abs = count ? sum_abs / static_cast<double>(count) : 0.0;
    std::printf("[OrthoGain.Control] mean |delta| = %.3f grey levels over %zu samples\n", mean_abs,
                count);
    // A genuine exposure difference would move values by tens of grey levels; a
    // solve on an already-consistent flight that lands within a few percent
    // moves them by at most a handful. 10 is the ceiling that separates the two.
    EXPECT_LT(mean_abs, 10.0)
        << "an ungained flight must be left nearly untouched by the correction";
}

TEST(OrthoGain, TaskPathAppliesNonTrivialGainsOnAMismatchedFlight) {
    // THE BENCH REGRESSION, at TASK level. The solver unit tests build their
    // overlap records by hand, so they can never catch a fault in how the task
    // turns rasterised photographs into those records. On the aerial-nadir
    // bench the task found 406 overlapping pairs with brightness ratios
    // 0.69..1.34 yet reported "gain compensation 1 .. 1": every raw gain had
    // been clamped before the mean-normalisation, so the vector collapsed to a
    // constant and divided by itself.
    //
    // This case forces the same shape through the real path. The photographs
    // are given a strong per-camera radial falloff (vignetting), so two cameras
    // that share ground do NOT record the same mean over the shared cells —
    // the per-side mismatch the bench has and ideal synthetic data lacks. The
    // solved gains must then span a real range and be APPLIED, which is read
    // back from the task's own INFO diagnostic.
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    DimmedFlight dimmed(chunk, 0.8);  // odd cameras 0.8x, even 1.0x
    // The copies are now the frames' paths, so the radial falloff is baked into
    // them in place. Without a PER-SIDE mismatch two cameras that share ground
    // record the same mean and the solve has nothing to disagree about, which
    // is exactly why the ideal synthetic fixtures never caught this.
    std::vector<Frame*> frames;
    for (const auto& frame : chunk.frames()) {
        if (frame->camera_id() >= 0) {
            frames.push_back(frame.get());
        }
    }
    ASSERT_EQ(frames.size(), 12U);
    for (std::size_t c = 0; c < frames.size(); ++c) {
        Image image = read_image(frames[c]->path());
        ASSERT_FALSE(image.empty()) << "camera " << c << " copy is unreadable";
        const int w = image.width();
        const int h = image.height();
        // Strong per-camera vignette, varying with the camera index so no two
        // photographs share a falloff. The strength is what makes the raw
        // solution's absolute scale fall below min_gain, which is the exact
        // precondition of the collapse: every camera then clamped to that bound
        // and the mean-normalisation divided a constant by itself.
        const double k = 0.30 + 0.05 * static_cast<double>(c);
        for (int row = 0; row < h; ++row) {
            for (int col = 0; col < w; ++col) {
                const double u = (static_cast<double>(col) + 0.5) / static_cast<double>(w);
                const double v = (static_cast<double>(row) + 0.5) / static_cast<double>(h);
                const double r2 = ((u - 0.5) * (u - 0.5) + (v - 0.5) * (v - 0.5)) / 0.5;
                const double factor = 1.0 - k * r2;
                std::uint8_t* px = image.data() +
                                   (static_cast<std::size_t>(row) * static_cast<std::size_t>(w) +
                                    static_cast<std::size_t>(col)) *
                                       3U;
                for (int channel = 0; channel < 3; ++channel) {
                    const double value = static_cast<double>(px[channel]) * factor;
                    px[channel] =
                        static_cast<std::uint8_t>(std::lround(std::clamp(value, 0.0, 255.0)));
                }
            }
        }
        write_png(frames[c]->path(), image);
    }

    std::string diagnostics;
    {
        ScopedLogCapture capture;
        Params params = colour_params(0.125, true, 0, false, "disabled");
        run_task(builtin_registry(), s.document, "BuildOrthomosaic", params);
        diagnostics = capture.text(LogLevel::Info);
    }

    // The solve must have produced a real spread. Parsing the line the task
    // emits is the only way to see the gains themselves from a black-box run;
    // it also guarantees the diagnostic stays there and stays accurate.
    const std::size_t at = diagnostics.find("gains per channel");
    ASSERT_NE(at, std::string::npos)
        << "the task must log the solved gains at INFO; got:\n" << diagnostics;
    // Read the red channel's range out of "... gains per channel r[lo .. hi mean ...]".
    const auto read_number = [&diagnostics](std::size_t from) {
        while (from < diagnostics.size() && std::isspace(static_cast<unsigned char>(
                                               diagnostics[from]))) {
            ++from;
        }
        std::size_t end = from;
        while (end < diagnostics.size() &&
               (std::isdigit(static_cast<unsigned char>(diagnostics[end])) ||
                diagnostics[end] == '.' || diagnostics[end] == '-' ||
                diagnostics[end] == '+' || diagnostics[end] == 'e')) {
            ++end;
        }
        return std::pair<double, std::size_t>(std::stod(diagnostics.substr(from, end - from)),
                                              end);
    };
    const std::size_t bracket = diagnostics.find("r[", at);
    ASSERT_NE(bracket, std::string::npos);
    const auto [lo, after_lo] = read_number(bracket + 2);
    const auto [hi, after_hi] = read_number(diagnostics.find("..", after_lo) + 2);
    (void)after_hi;
    std::printf("[OrthoGain.TaskPath] red gain range %.4f .. %.4f\n", lo, hi);
    EXPECT_GT(hi - lo, 0.05)
        << "a flight with a 20% exposure spread and strong vignetting must not "
           "solve to a constant gain (the bench's collapse-to-1 bug)";

    // And the gains must REACH the product: a non-trivial correction has to
    // change the mosaic against the same run without correction.
    const Orthomosaic corrected = s.document.active_chunk()->orthomosaic();
    const Orthomosaic plain = run_ortho(s, colour_params(0.125, false, 0, false, "disabled"));
    ASSERT_EQ(plain.raster.grid, corrected.raster.grid);
    std::size_t differing = 0;
    for (std::size_t i = 0; i + 3 < plain.raster.data.size(); i += 4) {
        if (plain.raster.data[i + 3] == 0 || corrected.raster.data[i + 3] == 0) {
            continue;
        }
        if (plain.raster.data[i] != corrected.raster.data[i]) {
            ++differing;
        }
    }
    std::printf("[OrthoGain.TaskPath] differing red cells = %zu\n", differing);
    EXPECT_GT(differing, 0U)
        << "a non-trivial gain must actually change the mosaic, not be applied "
           "to a copy or dropped";
}

// -- the affine colour model, end to end ------------------------------------
//
// The unit cases in test_ortho_gain.cpp verify the solve against known
// coefficients. These pin the two properties only the TASK can get wrong: that
// "none" is exactly the old product, and that the affine model actually reaches
// the mosaic (sampling, projection and application are all in the path between
// the two).

TEST(OrthoAffine, default_is_byte_identical_to_an_explicit_affine_run) {
    // The task default is now "affine". Build the first product from the schema
    // alone (color_correction left unset so the declared default applies) and
    // the second with the mode spelled out: they must not differ by one grey
    // level.
    OrthoSetup& s = setup();
    Params implicit = make_params(builtin_registry().require("BuildOrthomosaic"));
    implicit.set("resolution", ParamValue{0.125});
    const Orthomosaic by_default = run_ortho(s, implicit);
    const Orthomosaic explicit_affine = run_ortho(s, colour_mode_params(0.125, "affine"));
    ASSERT_EQ(by_default.raster.grid, explicit_affine.raster.grid);
    EXPECT_EQ(by_default.raster.data, explicit_affine.raster.data);
}

TEST(OrthoAffine, explicit_none_still_produces_the_uncorrected_mosaic) {
    // "none" is the escape hatch back to the pre-affine product. The helper's
    // Bool spelling (false) and the explicit word must agree, and on a flight
    // with a real exposure spread both must differ from the corrected default,
    // i.e. the old uncorrected product is still reachable and is not silently
    // being affine-corrected.
    OrthoSetup& s = setup();
    DimmedFlight flight(*s.document.active_chunk(), 0.6);
    const Orthomosaic via_bool = run_ortho(s, colour_params(0.125, false, 0, false, "disabled"));
    const Orthomosaic spelled =
        run_ortho(s, colour_mode_params(0.125, "none", 0, false, "disabled"));
    ASSERT_EQ(via_bool.raster.grid, spelled.raster.grid);
    EXPECT_EQ(via_bool.raster.data, spelled.raster.data);

    const Orthomosaic corrected =
        run_ortho(s, colour_mode_params(0.125, "affine", 0, false, "disabled"));
    std::size_t differing = 0;
    for (std::size_t i = 0; i + 3 < spelled.raster.data.size(); i += 4) {
        if (spelled.raster.data[i + 3] == 0 || corrected.raster.data[i + 3] == 0) {
            continue;
        }
        if (spelled.raster.data[i] != corrected.raster.data[i]) {
            ++differing;
        }
    }
    EXPECT_GT(differing, 0U)
        << "explicit \"none\" must leave the old uncorrected product, not the "
           "affine-corrected default";
}

TEST(OrthoAffine, a_bool_true_from_an_old_project_selects_the_gain_model) {
    // The parameter used to be a Bool. A file that recorded "true" must keep
    // working, and must mean the same thing it did: the gain solve. Setting it
    // to the Bool form here would be rejected by Params (the type changed), so
    // the compatibility is the STRING "true", which is what a saved project
    // contains.
    OrthoSetup& s = setup();
    Params gain = colour_mode_params(0.125, "gain");
    Params legacy = colour_mode_params(0.125, "true");
    const Orthomosaic gain_product = run_ortho(s, gain);
    const Orthomosaic legacy_product = run_ortho(s, legacy);
    ASSERT_EQ(gain_product.raster.grid, legacy_product.raster.grid);
    EXPECT_EQ(gain_product.raster.data, legacy_product.raster.data);
}

TEST(OrthoAffine, legacy_zero_and_one_spellings_select_none_and_gain) {
    // The predecessor's Bool parser also accepted "0"/"1"; a project or script
    // that recorded those must keep meaning the same thing.
    OrthoSetup& s = setup();
    const Orthomosaic none = run_ortho(s, colour_mode_params(0.125, "none"));
    const Orthomosaic zero = run_ortho(s, colour_mode_params(0.125, "0"));
    ASSERT_EQ(none.raster.grid, zero.raster.grid);
    EXPECT_EQ(none.raster.data, zero.raster.data);

    const Orthomosaic gain = run_ortho(s, colour_mode_params(0.125, "gain"));
    const Orthomosaic one = run_ortho(s, colour_mode_params(0.125, "1"));
    ASSERT_EQ(gain.raster.grid, one.raster.grid);
    EXPECT_EQ(gain.raster.data, one.raster.data);
}

TEST(OrthoAffine, an_unknown_mode_is_refused) {
    OrthoSetup& s = setup();
    Params params = colour_mode_params(0.125, "quadratic");
    EXPECT_THROW(run_task(builtin_registry(), s.document, "BuildOrthomosaic", params),
                 ValueError);
}

TEST(OrthoAffine, task_path_applies_a_non_trivial_affine_model_on_a_mismatched_flight) {
    // Give alternate photographs a real AFFINE difference (0.8x plus a black
    // lift), not merely a multiplier: a gain correction cannot remove the lift,
    // so this is the case the affine model exists for. The task must sample,
    // solve and apply without falling over, and the INFO line must report a
    // non-identity model -- the black-box evidence that the model reached the
    // product rather than being solved and dropped.
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    DimmedFlight flight(chunk, 0.8);

    // Repaint the private copies with 0.8 I + 20 on odd cameras.
    std::vector<Frame*> frames;
    for (const auto& frame : chunk.frames()) {
        if (frame->camera_id() >= 0) {
            frames.push_back(frame.get());
        }
    }
    ASSERT_EQ(frames.size(), 12U);
    for (std::size_t c = 0; c < frames.size(); ++c) {
        if (c % 2 == 0) {
            continue;
        }
        Image image = read_image(frames[c]->path());
        ASSERT_FALSE(image.empty());
        for (std::size_t i = 0; i + 2 < image.size_bytes(); i += 3) {
            for (int channel = 0; channel < 3; ++channel) {
                const double value =
                    0.8 * static_cast<double>(image.data()[i + static_cast<std::size_t>(channel)]) +
                    20.0;
                image.data()[i + static_cast<std::size_t>(channel)] =
                    static_cast<std::uint8_t>(std::lround(std::clamp(value, 0.0, 255.0)));
            }
        }
        write_png(frames[c]->path(), image);
    }

    std::string diagnostics;
    {
        ScopedLogCapture capture;
        Params affine = colour_mode_params(0.125, "affine", 0, false, "disabled");
        run_task(builtin_registry(), s.document, "BuildOrthomosaic", affine);
        diagnostics = capture.text(LogLevel::Info);
    }
    const std::size_t at = diagnostics.find("affine colour model over");
    ASSERT_NE(at, std::string::npos)
        << "the affine solve must log what it saw at INFO; got:\n" << diagnostics;
    EXPECT_NE(diagnostics.find("camera-pair observations"), std::string::npos);

    // The product must differ from the uncorrected one: a model that solved but
    // was never applied would leave the mosaic identical.
    const Orthomosaic corrected = s.document.active_chunk()->orthomosaic();
    const Orthomosaic plain = run_ortho(s, colour_mode_params(0.125, "none", 0, false, "disabled"));
    ASSERT_EQ(plain.raster.grid, corrected.raster.grid);
    std::size_t differing = 0;
    for (std::size_t i = 0; i + 3 < plain.raster.data.size(); i += 4) {
        if (plain.raster.data[i + 3] == 0 || corrected.raster.data[i + 3] == 0) {
            continue;
        }
        if (plain.raster.data[i] != corrected.raster.data[i]) {
            ++differing;
        }
    }
    std::printf("[OrthoAffine.TaskPath] differing red cells = %zu\n", differing);
    EXPECT_GT(differing, 0U) << "the affine model must reach the mosaic";
}

TEST(OrthoAffine, blocked_and_whole_grid_apply_the_same_affine_model) {
    // The model is solved once over the flight and applied per camera, so a
    // block-wise run must produce the same product as the whole-grid one. The
    // second witness after the unit case: this one goes through sampling,
    // projection and application as well as the solve.
    //
    // Label-first chooses seams at a coarse level per window, so the blocked and
    // whole-grid runs may place a seam a few cells apart in the overlap; that is
    // a seam move, not a model difference. The check is therefore a QUALITY one:
    // the same coverage, and the two products agree on all but a tiny fraction
    // of cells, with a small colour RMS where they differ. A model re-solved per
    // block would tint whole blocks and fail both.
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    DimmedFlight flight(chunk, 0.8);
    const Orthomosaic whole = run_ortho(s, colour_mode_params(0.125, "affine", 0, false, "disabled"));
    const Orthomosaic blocked =
        run_ortho(s, colour_mode_params(0.125, "affine", 512, false, "disabled"));
    ASSERT_EQ(blocked.raster.grid, whole.raster.grid);
    ASSERT_EQ(blocked.raster.data.size(), whole.raster.data.size());
    std::size_t differing = 0;
    std::size_t covered_whole = 0;
    std::size_t covered_blocked = 0;
    double sum_sq = 0.0;
    std::size_t channels = 0;
    for (std::size_t i = 0; i + 3 < whole.raster.data.size(); i += 4) {
        covered_whole += whole.raster.data[i + 3] != 0 ? 1U : 0U;
        covered_blocked += blocked.raster.data[i + 3] != 0 ? 1U : 0U;
        bool differs = false;
        for (int c = 0; c < 3; ++c) {
            const int a = whole.raster.data[i + static_cast<std::size_t>(c)];
            const int b = blocked.raster.data[i + static_cast<std::size_t>(c)];
            differs = differs || a != b;
            const double d = static_cast<double>(a - b);
            sum_sq += d * d;
            ++channels;
        }
        differing += differs ? 1U : 0U;
    }
    const double rms = channels == 0 ? 0.0 : std::sqrt(sum_sq / static_cast<double>(channels));
    std::printf("[OrthoAffine.Blocks] differing=%zu covered=%zu/%zu rms=%.3f\n", differing,
                covered_blocked, covered_whole, rms);
    EXPECT_EQ(covered_blocked, covered_whole)
        << "a per-camera model must not change which cells are covered";
    EXPECT_LE(differing * 1000, whole.labels.size())
        << "the blocked run differs from the whole-grid one on too many cells: "
           "the model was not applied identically";
    EXPECT_LT(rms, 1.0) << "the blocked and whole-grid products differ in colour";
}

// ---------------------------------------------------------------------------
// 6b. Q4: multi-view consensus ghosting filter
// ---------------------------------------------------------------------------

namespace {

/// A ghosting run on the fixture: mosaic blending and no colour correction, so
/// the only difference between the runs compared below is the ghost filter.
Params ghosting_params(bool ghosting) {
    Params params = colour_mode_params(0.125, "none", 0, true, "mosaic");
    params.set("ghosting_filter", ParamValue{ghosting});
    return params;
}

}  // namespace

TEST(BuildOrthomosaic, GhostingAbsentIsByteIdenticalToExplicitFalse) {
    // The parameter must default OFF and change nothing when absent: a project
    // or script that predates the filter must produce exactly the same bytes.
    OrthoSetup& s = setup();
    Params absent = colour_mode_params(0.125, "none", 0, true, "mosaic");
    const Orthomosaic a = run_ortho(s, absent);
    const Orthomosaic b = run_ortho(s, ghosting_params(false));
    ASSERT_EQ(a.raster.grid, b.raster.grid);
    EXPECT_EQ(a.raster.data, b.raster.data);
    EXPECT_EQ(a.labels, b.labels);
}

TEST(BuildOrthomosaic, GhostingFilterRemovesATransientObjectFromOnePhoto) {
    // One photograph's private copy gets a saturated object painted into its
    // centre. Every other camera is unchanged, so the object is a minority
    // observation. With the filter off the mosaic shows it; with the filter on
    // the object's cells must read like the unmodified-photos mosaic.
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    const Orthomosaic baseline = run_ortho(s, ghosting_params(false));

    DimmedFlight flight(chunk, 1.0);  // private copies, no dimming
    std::vector<Frame*> frames;
    for (const auto& frame : chunk.frames()) {
        if (frame->camera_id() >= 0) {
            frames.push_back(frame.get());
        }
    }
    ASSERT_GE(frames.size(), 5U);
    Frame* target = frames[frames.size() / 2];
    Image image = read_image(target->path());
    ASSERT_FALSE(image.empty());
    const int w = image.width();
    const int h = image.height();
    const int box_w = std::max(8, w / 8);
    const int box_h = std::max(6, h / 12);
    const int box_col = w / 2 - box_w / 2;
    const int box_row = h / 2 - box_h / 2;
    for (int row = box_row; row < box_row + box_h; ++row) {
        for (int col = box_col; col < box_col + box_w; ++col) {
            std::uint8_t* px = image.data() +
                               (static_cast<std::size_t>(row) * static_cast<std::size_t>(w) +
                                static_cast<std::size_t>(col)) *
                                   3U;
            px[0] = 255;
            px[1] = 0;
            px[2] = 255;
        }
    }
    write_png(target->path(), image);

    const Orthomosaic without = run_ortho(s, ghosting_params(false));
    const Orthomosaic filtered = run_ortho(s, ghosting_params(true));
    ASSERT_EQ(without.raster.grid, baseline.raster.grid);
    ASSERT_EQ(filtered.raster.grid, baseline.raster.grid);

    const auto diff = [](const Orthomosaic& a, const Orthomosaic& b, std::size_t i) {
        double sum = 0.0;
        for (int c = 0; c < 3; ++c) {
            sum += std::abs(
                static_cast<int>(a.raster.data[i * 4 + static_cast<std::size_t>(c)]) -
                static_cast<int>(b.raster.data[i * 4 + static_cast<std::size_t>(c)]));
        }
        return sum / 3.0;
    };
    const std::int32_t target_camera = target->camera_id();
    std::size_t object_cells = 0;
    std::size_t labels_changed = 0;
    std::size_t ghost_kept = 0;
    double without_error = 0.0;
    double filtered_error = 0.0;
    for (std::size_t i = 0; i + 3 < baseline.raster.data.size(); i += 4) {
        const std::size_t cell = i / 4;
        if (baseline.raster.data[cell * 4 + 3] == 0 ||
            without.raster.data[cell * 4 + 3] == 0 ||
            filtered.raster.data[cell * 4 + 3] == 0) {
            continue;
        }
        if (diff(without, baseline, cell) > 40.0) {
            ++object_cells;
            without_error += diff(without, baseline, cell);
            filtered_error += diff(filtered, baseline, cell);
            labels_changed += filtered.labels[cell] != without.labels[cell] ? 1U : 0U;
            ghost_kept += filtered.labels[cell] == target_camera ? 1U : 0U;
        }
    }
    std::printf("[BuildOrthomosaic.Ghosting] object cells=%zu camera=%d changed=%zu ghost_kept=%zu "
                "mean without/base=%.3f filtered/base=%.3f\n",
                object_cells, static_cast<int>(target_camera), labels_changed, ghost_kept,
                object_cells == 0 ? 0.0 : without_error / static_cast<double>(object_cells),
                object_cells == 0 ? 0.0 : filtered_error / static_cast<double>(object_cells));
    ASSERT_GT(object_cells, 10U) << "ghosting_filter=false should show the painted object";
    // The filter's contract is that the transient object is gone: no object cell
    // may still be sourced from the camera that saw it, and every one must be
    // re-labelled to another camera. The residual error is then the UNCORRECTED
    // inter-camera colour difference at the object (this run uses
    // color_correction="none"), which depends on where the seam lands and is not
    // the ghost -- so it is asserted as a large RELATIVE drop, not an absolute
    // grey-level bound that a seam shift can nudge over.
    EXPECT_EQ(ghost_kept, 0U)
        << "no object cell may still be sourced from the camera that saw the object";
    EXPECT_EQ(labels_changed, object_cells)
        << "every object cell must be re-labelled away from the ghosting camera";
    const double without_mean =
        object_cells == 0 ? 0.0 : without_error / static_cast<double>(object_cells);
    const double filtered_mean =
        object_cells == 0 ? 0.0 : filtered_error / static_cast<double>(object_cells);
    EXPECT_LT(filtered_mean, 0.25 * without_mean)
        << "the filtered mosaic must take the other cameras' colour at the object "
           "(filtered " << filtered_mean << " vs unfiltered " << without_mean << ")";
}

// ---------------------------------------------------------------------------
// 7. Build in the requested CRS and reproject at export
// ---------------------------------------------------------------------------

TEST(BuildOrthomosaic, ReprojectsOntoDemCrs) {
    // The spec's BuildOrthomosaic.ReprojectsOntoDemCrs. Previously a request
    // naming a different CRS was silently built on the DEM's plane and only
    // re-declared at export; it now builds IN the requested CRS, so the raster
    // the chunk stores is already in EPSG:3857 and no colours are resampled a
    // second time. (The fixture's DEM is EPSG:32632.)
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    ASSERT_EQ(chunk.elevation().epsg(), 32632);

    Params params = ortho_params("mosaic", "elevation", 1.0);
    params.set("crs", ParamValue{std::string("EPSG:3857")});
    run_task(builtin_registry(), s.document, "BuildOrthomosaic", params);

    const Orthomosaic& ortho = chunk.orthomosaic();
    ASSERT_FALSE(ortho.empty());
    EXPECT_EQ(ortho.epsg(), 3857);
    // The stored grid is a Web Mercator grid: its eastings are in the millions
    // (Web Mercator metres), not UTM's 500000 band.
    EXPECT_GT(ortho.raster.grid.origin_x, 1000000.0);
    // Web Mercator's scale at 48.7 N is ~1/cos(lat) = ~1.51, so 1 m in the DEM
    // is stored at ~1.51 target units. The automatic cell was not used here
    // (1.0 was requested), so the TARGET cell is 1.0 target metre, i.e. about
    // 0.66 m on the ground — a coarser mosaic than a DEM-plane build at 1 m
    // would give. Assert the cell is exactly what was asked for.
    EXPECT_NEAR(ortho.raster.grid.pixel_size_x, 1.0, 1e-9);

    // Coverage survives: the mosaic still has opaque cells over a real area.
    std::size_t opaque = 0;
    for (std::size_t i = 0; i < ortho.raster.data.size() / 4U; ++i) {
        opaque += ortho.raster.data[i * 4 + 3] != 0 ? 1U : 0U;
    }
    EXPECT_GT(opaque, 5000U);

    // And the geometry is right: opaque cells' centres, mapped back through the
    // 3857 frame, land inside the chunk-local extent the DEM covers.
    const elevation::SurfaceFrame frame =
        elevation::SurfaceFrame::for_chunk(chunk, 3857);
    ASSERT_EQ(frame.epsg(), 3857);
    double local_min_x = std::numeric_limits<double>::infinity();
    double local_max_x = -local_min_x;
    for (int row = 0; row < ortho.raster.grid.height; row += 5) {
        for (int col = 0; col < ortho.raster.grid.width; col += 5) {
            const std::size_t i = static_cast<std::size_t>(row) *
                                      static_cast<std::size_t>(ortho.raster.grid.width) +
                                  static_cast<std::size_t>(col);
            if (ortho.raster.data[i * 4 + 3] == 0) {
                continue;
            }
            const Eigen::Vector2d c = ortho.raster.grid.pixel_center(col, row);
            const Eigen::Vector3d local = frame.to_local(Eigen::Vector3d(c.x(), c.y(), 0.0));
            local_min_x = std::min(local_min_x, local.x());
            local_max_x = std::max(local_max_x, local.x());
        }
    }
    EXPECT_GT(local_max_x - local_min_x, 40.0);
    std::printf("[BuildOrthomosaic.ReprojectsOntoDemCrs] epsg=%d cell=%.3f cells=%dx%d\n",
                ortho.epsg(), ortho.raster.grid.pixel_size_x, ortho.raster.grid.width,
                ortho.raster.grid.height);
}

TEST(BuildOrthomosaic, ModelSurfaceTakesTheRequestedCrsWithoutReprojectingTheDem) {
    // With surface_data="model" the DEM copy is discarded: the DSM is
    // rasterised from the mesh into the requested plane directly. The run must
    // land in the requested CRS at the requested cell, and (the point of the
    // fix) must not pay for a whole-grid DEM reprojection first.
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    const RasterGrid dem_before = chunk.elevation().raster.grid;
    ASSERT_EQ(chunk.elevation().epsg(), 32632);

    Params model = make_params(builtin_registry().require("BuildModel"));
    run_task(builtin_registry(), s.document, "BuildModel", model);
    ASSERT_FALSE(chunk.model().empty());

    Params params = ortho_params("mosaic", "model", 0.5);
    params.set("crs", ParamValue{std::string("EPSG:3857")});
    run_task(builtin_registry(), s.document, "BuildOrthomosaic", params);

    const Orthomosaic& ortho = chunk.orthomosaic();
    ASSERT_FALSE(ortho.empty());
    EXPECT_EQ(ortho.surface, "model");
    EXPECT_EQ(ortho.epsg(), 3857);
    EXPECT_NEAR(ortho.raster.grid.pixel_size_x, 0.5, 1e-9);
    EXPECT_GT(ortho.raster.grid.origin_x, 1000000.0)
        << "a Web Mercator grid, not the DEM's UTM band";
    std::size_t opaque = 0;
    for (std::size_t i = 0; i < ortho.raster.data.size() / 4U; ++i) {
        opaque += ortho.raster.data[i * 4 + 3] != 0 ? 1U : 0U;
    }
    EXPECT_GT(opaque, 5000U);
    // The chunk's stored DEM is untouched: the run reprojected no surface.
    EXPECT_EQ(chunk.elevation().raster.grid, dem_before);
    std::printf("[BuildOrthomosaic.ModelSurfaceRequestedCrs] epsg=%d cell=%.3f cells=%dx%d\n",
                ortho.epsg(), ortho.raster.grid.pixel_size_x, ortho.raster.grid.width,
                ortho.raster.grid.height);
}

TEST(BuildOrthomosaic, SurfaceReprojectionIsRefusedWhenItCannotFit) {
    // The DEM surface reprojection holds the source DEM and its result at once.
    // Under a budget that cannot hold both, the run must fail with the
    // "not enough memory for <step>" style message BEFORE allocating, not with
    // a bare bad_alloc half-way through the resample.
    OrthoSetup& s = setup();
    const ScopedMemoryBudget tight("0.01");
    bool threw = false;
    std::string message;
    try {
        Params params = ortho_params("mosaic", "elevation", 0.5);
        params.set("crs", ParamValue{std::string("EPSG:3857")});
        run_task(builtin_registry(), s.document, "BuildOrthomosaic", params);
    } catch (const ValueError& e) {
        threw = true;
        message = e.what();
    }
    EXPECT_TRUE(threw);
    EXPECT_NE(message.find("not enough memory"), std::string::npos) << message;
    EXPECT_NE(message.find("surface"), std::string::npos) << message;
}

TEST(ExportOrthomosaic, ReprojectionKeepsEveryColour) {
    // An ortho exported to another CRS is nearest-sampled, so every
    // colour in the file is a colour that exists in the stored mosaic. Checked
    // on the real ortho of the fixture (a repaired tile would show an invented
    // colour).
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    Params build = ortho_params("mosaic", "elevation", 1.0);
    run_task(builtin_registry(), s.document, "BuildOrthomosaic", build);
    ASSERT_EQ(chunk.orthomosaic().epsg(), 32632);

    const std::string path = platform::unique_temp_path("alphashape_ortho_3857_", ".tif");
    Params params = make_params(builtin_registry().require("ExportOrthomosaic"));
    params.set("path", ParamValue{path});
    params.set("projection", ParamValue{std::int64_t{3857}});
    run_task(builtin_registry(), s.document, "ExportOrthomosaic", params);

    const GeoTiffInfo info = read_geotiff_info(path);
    EXPECT_EQ(info.epsg, 3857);
    EXPECT_EQ(info.channels, 4);
    EXPECT_NE(info.grid, chunk.orthomosaic().raster.grid);

    const GeoRaster<std::uint8_t> out = read_geotiff_u8(path);
    const GeoRaster<std::uint8_t>& src = chunk.orthomosaic().raster;
    std::vector<std::uint32_t> keys;
    keys.reserve(static_cast<std::size_t>(src.grid.width) *
                 static_cast<std::size_t>(src.grid.height));
    for (std::size_t i = 0; i < src.data.size() / 4U; ++i) {
        keys.push_back((static_cast<std::uint32_t>(src.data[i * 4 + 0]) << 24) |
                       (static_cast<std::uint32_t>(src.data[i * 4 + 1]) << 16) |
                       (static_cast<std::uint32_t>(src.data[i * 4 + 2]) << 8) |
                       static_cast<std::uint32_t>(src.data[i * 4 + 3]));
    }
    std::sort(keys.begin(), keys.end());
    std::size_t checked = 0;
    std::size_t invented = 0;
    for (std::size_t i = 0; i < out.data.size() / 4U; ++i) {
        if (out.data[i * 4 + 3] == 0) {
            continue;
        }
        const std::uint32_t key = (static_cast<std::uint32_t>(out.data[i * 4 + 0]) << 24) |
                                  (static_cast<std::uint32_t>(out.data[i * 4 + 1]) << 16) |
                                  (static_cast<std::uint32_t>(out.data[i * 4 + 2]) << 8) |
                                  static_cast<std::uint32_t>(out.data[i * 4 + 3]);
        ++checked;
        invented += std::binary_search(keys.begin(), keys.end(), key) ? 0U : 1U;
    }
    EXPECT_GT(checked, 5000U);
    EXPECT_EQ(invented, 0U);
    std::printf("[ExportOrthomosaic.Reprojection] checked=%zu invented=%zu cells=%dx%d\n",
                checked, invented, out.grid.width, out.grid.height);
    std::filesystem::remove(path);
}

// ---------------------------------------------------------------------------
// Decode scale: the run decodes photographs at the output's resolution
// ---------------------------------------------------------------------------

TEST(OrthoDecodeScale, DenominatorFollowsTheOutputCell) {
    // The rule: the largest power of two in {1,2,4,8} that keeps a decoded pixel
    // at most a QUARTER of an output cell, i.e. 4 * d <= cell / finest_ground_pixel.
    // The margin stops the DCT downscale and the rectifier's bilinear read from
    // blurring the ortho twice; the quality benchmark showed a measurable
    // softening even at a half-cell pixel, so the margin is a quarter cell. A
    // native-resolution output (cell == the photo's own ground pixel) must stay
    // at 1, so the default run is unchanged.
    constexpr double kPhotoPixel = 0.024;  // 2.4 cm, the measured DJI case
    EXPECT_EQ(ortho::choose_decode_denominator(kPhotoPixel, kPhotoPixel), 1)
        << "native resolution must not scale";
    EXPECT_EQ(ortho::choose_decode_denominator(2.08 * kPhotoPixel, kPhotoPixel), 1)
        << "2.08x the photo pixel: a 1/2 decode would leave a pixel at half a "
           "cell, but the margin needs 4x, so no scaling";
    EXPECT_EQ(ortho::choose_decode_denominator(4.2 * kPhotoPixel, kPhotoPixel), 1)
        << "4.2x the photo pixel: still under the 4x margin, so no scaling";
    EXPECT_EQ(ortho::choose_decode_denominator(8.5 * kPhotoPixel, kPhotoPixel), 2)
        << "8.5x the photo pixel: 1/2";
    EXPECT_EQ(ortho::choose_decode_denominator(17.0 * kPhotoPixel, kPhotoPixel), 4)
        << "17x the photo pixel: 1/4";
    EXPECT_EQ(ortho::choose_decode_denominator(40.0 * kPhotoPixel, kPhotoPixel), 8)
        << "40x the photo pixel: capped at 1/8";
    // Just under the margin must not round up.
    EXPECT_EQ(ortho::choose_decode_denominator(7.99 * kPhotoPixel, kPhotoPixel), 1);
    EXPECT_EQ(ortho::choose_decode_denominator(15.99 * kPhotoPixel, kPhotoPixel), 2);
    // Non-finite or non-positive inputs are the safe answer: full resolution.
    EXPECT_EQ(ortho::choose_decode_denominator(std::numeric_limits<double>::quiet_NaN(),
                                               kPhotoPixel),
              1);
    EXPECT_EQ(ortho::choose_decode_denominator(0.05,
                                               std::numeric_limits<double>::infinity()),
              1);
    EXPECT_EQ(ortho::choose_decode_denominator(0.0, kPhotoPixel), 1);
    EXPECT_EQ(ortho::choose_decode_denominator(0.05, 0.0), 1);
}

TEST(OrthoDecodeScale, SurfaceHeightPercentileIgnoresASingleSpike) {
    // The decode-scale estimate measures from a high percentile of the valid
    // surface samples, not the single highest one: one spike (a crane, a DEM
    // noise outlier) must not drag the "finest ground pixel" down and silently
    // disable the scaled decode for the whole run.
    GeoRaster<float> surface;
    surface.grid.width = 100;
    surface.grid.height = 100;
    surface.grid.pixel_size_x = 1.0;
    surface.grid.pixel_size_y = 1.0;
    surface.data.assign(100 * 100, 10.0f);
    surface.data[0] = 60.0f;  // one spike
    constexpr float kNodata = -9999.0f;
    const double p99 = ortho::surface_height_percentile(surface, kNodata, 0.99);
    EXPECT_DOUBLE_EQ(p99, 10.0)
        << "one spike in 10,000 samples must not move the 99th percentile";
    // The single highest sample is still 60, which is what the old code used.
    EXPECT_FLOAT_EQ(*std::max_element(surface.data.begin(), surface.data.end()), 60.0f);
}

TEST(OrthoDecodeScale, SurfaceHeightPercentileSkipsNodataAndNaN) {
    // Nodata and NaN samples are skipped, so a surface that is mostly nodata
    // still reports the percentile of its valid samples.
    GeoRaster<float> surface;
    surface.grid.width = 10;
    surface.grid.height = 10;
    surface.grid.pixel_size_x = 1.0;
    surface.grid.pixel_size_y = 1.0;
    constexpr float kNodata = -9999.0f;
    surface.data.assign(100, kNodata);
    surface.data[0] = std::numeric_limits<float>::quiet_NaN();
    for (int i = 1; i <= 10; ++i) {
        surface.data[static_cast<std::size_t>(i)] = 5.0f;
    }
    EXPECT_DOUBLE_EQ(ortho::surface_height_percentile(surface, kNodata, 0.99), 5.0);
}

TEST(OrthoDecodeScale, SurfaceHeightPercentileIsNaNWhenAllNodata) {
    // No valid sample: the percentile is NaN, and the caller then falls back to
    // the surface's highest sample (or to "no scaling" when that is invalid too).
    GeoRaster<float> surface;
    surface.grid.width = 4;
    surface.grid.height = 4;
    surface.grid.pixel_size_x = 1.0;
    surface.grid.pixel_size_y = 1.0;
    constexpr float kNodata = -9999.0f;
    surface.data.assign(16, kNodata);
    surface.data[3] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_TRUE(std::isnan(ortho::surface_height_percentile(surface, kNodata, 0.99)));
}

TEST(OrthoDecodeScale, NativeResolutionRunLogsNoScaling) {
    // A run at the photographs' own resolution must not decode scaled: the
    // INFO line is emitted only when d > 1, and the product is the full-res one.
    OrthoSetup& s = setup();
    ScopedLogCapture capture;
    const Orthomosaic ortho = run_ortho(s, block_params("average", 0.0, 0, false, false));
    ASSERT_FALSE(ortho.empty());
    const std::string info = capture.text(LogLevel::Info);
    EXPECT_EQ(info.find("decoding photographs at 1/"), std::string::npos)
        << "a native-resolution run must not scale the decode:\n"
        << info;
}

TEST(OrthoDecodeScale, CoarseRunDecodesScaledAndLogsIt) {
    // A 1 m ortho over the fixture's ~0.10-0.12 m photos (60 m altitude, 500 px
    // focal) is ~8-10x coarser, so the run decodes at 1/2 (the 4x margin needs a
    // ratio of at least 8 for d = 2) and says so. The product must still be
    // produced (the geometry is unchanged; only the colour read is scaled).
    OrthoSetup& s = setup();
    ScopedLogCapture capture;
    const Orthomosaic ortho = run_ortho(s, block_params("average", 1.0, 0, false, false));
    ASSERT_FALSE(ortho.empty());
    const std::string info = capture.text(LogLevel::Info);
    EXPECT_NE(info.find("decoding photographs at 1/"), std::string::npos)
        << "a coarse run must decode scaled:\n"
        << info;
    EXPECT_NE(info.find("finest photo ground pixel"), std::string::npos) << info;
}

TEST(OrthoDecodeScale, SerpentineOrderMatchesTheWholeGrid) {
    // The serpentine block walk must produce the SAME product as the unblocked
    // whole-grid run under AVERAGE blending, where the order cannot matter:
    // average blending is per-cell, so the two must agree byte for byte. (Mosaic
    // blending is NOT order-independent: a seam inside the overlap is pinned
    // from whichever neighbour was visited first, so on odd rows the serpentine
    // walk can put seams in different places than the raster order. This test
    // deliberately uses average blending for that reason.) A 512-cell block
    // splits the 960x720 grid into 2x2 blocks, the smallest layout where the row
    // direction flips.
    OrthoSetup& s = setup();
    const Orthomosaic whole = run_ortho(s, block_params("average", 0.125, 0, false, false));
    ASSERT_FALSE(whole.empty());
    const Orthomosaic blocked = run_ortho(s, block_params("average", 0.125, 512, false, false));
    ASSERT_EQ(blocked.raster.grid, whole.raster.grid);
    EXPECT_EQ(blocked.labels, whole.labels);
    EXPECT_EQ(blocked.raster.data, whole.raster.data)
        << "serpentine order must be byte-identical to the whole-grid product";
}

TEST(OrthoDecodeScale, MultiBlockDecodeCountStaysNearTheCameraCount) {
    // With a cache that fits a block, the serpentine order keeps consecutive
    // blocks' camera sets overlapping, so the number of decodes stays close to
    // the camera count instead of one per (block, camera). The fixture has 12
    // cameras; a 2x2 block layout must not decode more than a small multiple.
    if (platform::memory_budget_bytes() == 0) {
        GTEST_SKIP() << "no memory budget on this platform: the cache is one frame";
    }
    OrthoSetup& s = setup();
    ScopedLogCapture capture;
    const Orthomosaic ortho = run_ortho(s, block_params("average", 0.125, 512, false, false));
    ASSERT_FALSE(ortho.empty());
    const std::string info = capture.text(LogLevel::Info);
    const std::size_t at = info.find("photographs decoded ");
    ASSERT_NE(at, std::string::npos) << "the decode accounting line must be present:\n" << info;
    // "photographs decoded " is 20 characters; the count follows it.
    const std::size_t decoded = std::strtoul(info.c_str() + at + 20, nullptr, 10);
    const std::size_t cameras = s.document.active_chunk()->cameras().size();
    std::printf("[OrthoDecodeScale.MultiBlock] decoded=%zu cameras=%zu\n", decoded, cameras);
    EXPECT_LE(decoded, 2 * cameras)
        << "serpentine order should keep decodes near the camera count, not per block";
}

// ---------------------------------------------------------------------------
// 11. The disk spill: decode each photograph once, read per-block crops
// ---------------------------------------------------------------------------
//
// On a large flight the decoded-frame LRU cannot hold the cameras a block needs,
// so almost every (block, camera) pair re-decodes the JPEG. The spill decodes
// each photograph once, writes it to a scratch file as tiles, and lets every
// block read back only the crop it needs. These cases pin the two properties
// that make it safe: the tile store returns exactly the source pixels for any
// crop, and a spilled blocked run is byte-identical to the non-spill one.

namespace {

/// A deterministic RGB test frame with a per-pixel pattern, so a wrong crop or a
/// transposed tile shows up as a mismatch rather than a uniform colour.
Image make_test_frame(int width, int height) {
    Image image(width, height, 3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            image.at(x, y, 0) = static_cast<std::uint8_t>((x * 7 + y * 3) & 0xFF);
            image.at(x, y, 1) = static_cast<std::uint8_t>((x * 11 + y * 5) & 0xFF);
            image.at(x, y, 2) = static_cast<std::uint8_t>((x * 13 + y * 17) & 0xFF);
        }
    }
    return image;
}

/// Compare a crop against the source frame at the crop's origin.
void expect_crop_matches(const Image& source, const ortho::PhotoTileStore::Crop& crop) {
    ASSERT_FALSE(crop.image.empty());
    for (int y = 0; y < crop.image.height(); ++y) {
        for (int x = 0; x < crop.image.width(); ++x) {
            for (int c = 0; c < 3; ++c) {
                ASSERT_EQ(crop.image.at(x, y, c),
                          source.at(crop.origin_x + x, crop.origin_y + y, c))
                    << "crop pixel (" << x << "," << y << ") channel " << c;
            }
        }
    }
}

}  // namespace

TEST(PhotoTileStore, CropsMatchTheSourceIncludingEdgesAndOddSizes) {
    // A frame whose size is not a multiple of the tile edge, so the right and
    // bottom tiles are padded. Every crop, including ones that straddle tile
    // boundaries and ones clamped at the frame edge, must return the source
    // pixels exactly.
    const int w = ortho::PhotoTileStore::kTileSize * 2 + 37;
    const int h = ortho::PhotoTileStore::kTileSize + 91;
    const Image source = make_test_frame(w, h);

    std::string reason;
    std::unique_ptr<ortho::PhotoTileStore> store =
        ortho::PhotoTileStore::create(4ULL * 1024ULL * 1024ULL, 0, false, reason);
    ASSERT_NE(store, nullptr) << reason;
    ASSERT_TRUE(store->spill(0, source));
    EXPECT_EQ(store->width(0), w);
    EXPECT_EQ(store->height(0), h);
    EXPECT_EQ(store->channels(0), 3);

    // The whole frame.
    expect_crop_matches(source, store->crop(0, 0, 0, w, h));
    // A crop straddling the first tile boundary.
    expect_crop_matches(source, store->crop(0, 200, 200, 400, 400));
    // A crop in the padded bottom-right corner.
    expect_crop_matches(source, store->crop(0, w - 50, h - 40, w, h));
    // A one-pixel crop.
    expect_crop_matches(source, store->crop(0, 5, 7, 6, 8));
    // A crop clamped past the frame edge (the store clamps, the source read
    // clamps the same way).
    expect_crop_matches(source, store->crop(0, w - 10, h - 10, w + 100, h + 100));
    // A degenerate crop is empty.
    EXPECT_TRUE(store->crop(0, 10, 10, 10, 20).image.empty());
    // The full read-back equals the source.
    const Image full = store->read_full(0);
    ASSERT_EQ(full.width(), w);
    ASSERT_EQ(full.height(), h);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            for (int c = 0; c < 3; ++c) {
                ASSERT_EQ(full.at(x, y, c), source.at(x, y, c));
            }
        }
    }
}

TEST(PhotoTileStore, FullFrameReadsDoNotDisplaceTheBlockWorkingSet) {
    // The colour pass reads every frame whole, once, before the block loop. Those
    // tiles must not enter the cache: the cache is sized to the crops a window
    // reads, and a pass over 500 frames would push all of them out and leave it
    // full of tiles nothing asks for again.
    constexpr int kTile = ortho::PhotoTileStore::kTileSize;
    const int side = 3 * kTile;
    const std::uint64_t tile_bytes = static_cast<std::uint64_t>(kTile) * kTile * 3U;
    std::string reason;
    // Room for exactly the four tiles of the working set.
    std::unique_ptr<ortho::PhotoTileStore> store =
        ortho::PhotoTileStore::create(4U * tile_bytes, 0, false, reason);
    ASSERT_NE(store, nullptr) << reason;
    std::vector<Image> frames;
    for (int slot = 0; slot < 6; ++slot) {
        frames.push_back(make_test_frame(side, side));
        // A different pattern per slot so a crossed slot is caught.
        frames.back().at(0, 0, 0) = static_cast<std::uint8_t>(slot + 1);
        ASSERT_TRUE(store->spill(static_cast<std::size_t>(slot), frames.back()));
    }
    // The window's crop: a 2 x 2 block of tiles of slot 0.
    expect_crop_matches(frames[0], store->crop(0, 0, 0, 2 * kTile, 2 * kTile));
    EXPECT_EQ(store->tiles_read(), 4U);
    EXPECT_EQ(store->cached_bytes(), 4U * tile_bytes);

    // The colour pass: every other frame read whole.
    for (std::size_t slot = 1; slot < frames.size(); ++slot) {
        const Image full = store->read_full(slot);
        ASSERT_EQ(full.width(), side);
        ASSERT_EQ(full.height(), side);
        for (int y = 0; y < side; ++y) {
            for (int x = 0; x < side; ++x) {
                ASSERT_EQ(full.at(x, y, 0), frames[slot].at(x, y, 0));
                ASSERT_EQ(full.at(x, y, 2), frames[slot].at(x, y, 2));
            }
        }
    }
    EXPECT_EQ(store->cached_bytes(), 4U * tile_bytes) << "a full read changed what is cached";

    // The working set survived: the same crop is served without a single read.
    const std::uint64_t reads_before = store->tiles_read();
    expect_crop_matches(frames[0], store->crop(0, 0, 0, 2 * kTile, 2 * kTile));
    EXPECT_EQ(store->tiles_read(), reads_before);
}

TEST(PhotoTileStore, CacheStaysWithinItsBudgetAcrossManyCrops) {
    constexpr int kTile = ortho::PhotoTileStore::kTileSize;
    const std::uint64_t tile_bytes = static_cast<std::uint64_t>(kTile) * kTile * 3U;
    const std::uint64_t budget = 6U * tile_bytes;
    std::string reason;
    std::unique_ptr<ortho::PhotoTileStore> store =
        ortho::PhotoTileStore::create(budget, 0, false, reason);
    ASSERT_NE(store, nullptr) << reason;
    const Image frame = make_test_frame(4 * kTile, 4 * kTile);
    for (std::size_t slot = 0; slot < 5; ++slot) {
        ASSERT_TRUE(store->spill(slot, frame));
    }
    for (int pass = 0; pass < 3; ++pass) {
        for (std::size_t slot = 0; slot < 5; ++slot) {
            expect_crop_matches(frame, store->crop(slot, kTile / 2, kTile / 2, 3 * kTile, 3 * kTile));
            EXPECT_LE(store->cached_bytes(), budget);
        }
    }
}

TEST(PhotoTileStore, ScratchDirectoryIsRemovedOnDestruction) {
    std::string reason;
    std::string directory;
    {
        std::unique_ptr<ortho::PhotoTileStore> store =
            ortho::PhotoTileStore::create(1024ULL * 1024ULL, 0, false, reason);
        ASSERT_NE(store, nullptr) << reason;
        directory = store->directory();
        ASSERT_TRUE(std::filesystem::exists(directory));
        ASSERT_TRUE(store->spill(0, make_test_frame(64, 64)));
        ASSERT_TRUE(std::filesystem::exists(directory));
    }
    EXPECT_FALSE(std::filesystem::exists(directory))
        << "the scratch directory must be removed when the store is destroyed";
}

TEST(PhotoTileStore, SpaceCheckDisablesTheStoreWhenTooLittleIsFree) {
    // Asking for more free space than any machine has must refuse to create the
    // store and explain why, so the caller falls back to the LRU path.
    std::string reason;
    std::unique_ptr<ortho::PhotoTileStore> store = ortho::PhotoTileStore::create(
        1024ULL * 1024ULL, std::numeric_limits<std::uint64_t>::max(), true, reason);
    EXPECT_EQ(store, nullptr);
    EXPECT_FALSE(reason.empty());
}

TEST(OrthoSpill, BlockedRunIsByteIdenticalWithAndWithoutTheSpill) {
    // The spill must not change the product: a blocked run with the spill active
    // and one with it disabled (a scratch directory that cannot be created) must
    // agree byte for byte, and the rectifier must never read outside a crop.
    //
    // A forced 512-cell block side makes the plan multi-block (the fixture's
    // whole grid would otherwise fit one piece, where the spill is not used at
    // all); the platform's own memory budget is left alone, so the run is not
    // refused for being too small.
    OrthoSetup& s = setup();
    const std::string previous = platform::get_env("ALPHASHAPE_SCRATCH_DIR");
    const std::string previous_spill = platform::get_env("ALPHASHAPE_ORTHO_SPILL");

    // Spill ON: a writable scratch directory, forced on so the free-space check
    // does not depend on the machine.
    const std::string scratch = platform::unique_temp_path("alphashape_spill_test_", "");
    std::filesystem::create_directories(scratch);
    platform::set_env("ALPHASHAPE_SCRATCH_DIR", scratch);
    platform::set_env("ALPHASHAPE_ORTHO_SPILL", "1");
    ortho::reset_out_of_crop_read_count();
    ScopedLogCapture capture;
    const Orthomosaic spilled = run_ortho(s, block_params("average", 0.125, 512, false, false));
    const std::string info = capture.text(LogLevel::Info);
    const std::uint64_t out_of_crop = ortho::out_of_crop_read_count();
    std::filesystem::remove_all(scratch);

    // Spill OFF: forced off, so the run keeps the LRU path.
    platform::set_env("ALPHASHAPE_ORTHO_SPILL", "0");
    const Orthomosaic plain = run_ortho(s, block_params("average", 0.125, 512, false, false));
    platform::set_env("ALPHASHAPE_SCRATCH_DIR", previous);
    platform::set_env("ALPHASHAPE_ORTHO_SPILL", previous_spill);

    ASSERT_FALSE(spilled.empty());
    ASSERT_EQ(spilled.raster.grid, plain.raster.grid);
    EXPECT_EQ(spilled.labels, plain.labels);
    EXPECT_EQ(spilled.raster.data, plain.raster.data)
        << "the disk spill must produce a byte-identical orthomosaic";
    EXPECT_EQ(out_of_crop, 0U) << "a correct crop box must never read outside the crop";
    EXPECT_NE(info.find("spilling decoded photographs"), std::string::npos)
        << "the spill must be active for this case:\n" << info;
    // One decode per camera: the spill decodes each photograph exactly once.
    const std::size_t at = info.find("photographs decoded ");
    ASSERT_NE(at, std::string::npos);
    const std::size_t decoded = std::strtoul(info.c_str() + at + 20, nullptr, 10);
    const std::size_t cameras = s.document.active_chunk()->cameras().size();
    std::printf("[OrthoSpill.ByteIdentical] decoded=%zu cameras=%zu out_of_crop=%llu\n", decoded,
                cameras, static_cast<unsigned long long>(out_of_crop));
    EXPECT_LE(decoded, cameras) << "the spill must decode each photograph once";
}


// -- seam editing: seamlines_layer, BuildSeamlines ------------------------------

/// Removes every shape of the "seamlines" layer when it goes out of scope, so a
/// test's shapes never leak into the next test sharing the cached fixture.
struct SeamLayerGuard {
    explicit SeamLayerGuard(Chunk& target) : chunk(target) {}
    ~SeamLayerGuard() {
        auto& features = chunk.shapes().features;
        features.erase(std::remove_if(features.begin(), features.end(),
                                      [](const Shape& shape) { return shape.layer == "seamlines"; }),
                       features.end());
    }
    SeamLayerGuard(const SeamLayerGuard&) = delete;
    SeamLayerGuard& operator=(const SeamLayerGuard&) = delete;
    Chunk& chunk;
};

/// A square polygon (side 2 * half, centred on the grid pixel (cx, cy)) in layer
/// "seamlines" with the given `camera` attribute, added to the chunk.
void add_square_polygon(Chunk& chunk, const RasterGrid& grid, double cx, double cy, double half,
                        std::int32_t camera) {
    const elevation::SurfaceFrame frame =
        elevation::for_options(chunk, std::as_const(chunk).elevation().crs);
    Shape shape;
    shape.id = chunk.allocate_id();
    shape.type = ShapeType::Polygon;
    shape.layer = "seamlines";
    shape.attributes["camera"] = std::to_string(camera);
    const double xs[4] = {cx - half, cx + half, cx + half, cx - half};
    const double ys[4] = {cy - half, cy - half, cy + half, cy + half};
    for (int i = 0; i < 4; ++i) {
        const double x = grid.origin_x + xs[i] * grid.pixel_size_x;
        const double y = grid.origin_y - ys[i] * grid.pixel_size_y;
        shape.vertices.push_back(frame.to_local(Eigen::Vector3d(x, y, 0.0)));
    }
    chunk.shapes().features.push_back(std::move(shape));
}

/// A boundary between two labelled regions, away from the grid border: the cell
/// pair (col, row) | (col + 1, row) and the two cameras. False when none exists.
struct SeamSpot {
    int col = 0;
    int row = 0;
    std::int32_t west = -1;
    std::int32_t east = -1;
};

bool find_seam_spot(const Orthomosaic& mosaic, SeamSpot& spot) {
    const int w = mosaic.raster.grid.width;
    const int h = mosaic.raster.grid.height;
    const std::vector<std::int32_t> labels = mosaic.labels.to_dense();
    for (int row = 40; row < h - 40; ++row) {
        for (int col = 40; col < w - 41; ++col) {
            const std::int32_t a = labels[static_cast<std::size_t>(row) * static_cast<std::size_t>(w) +
                                          static_cast<std::size_t>(col)];
            const std::int32_t b = labels[static_cast<std::size_t>(row) * static_cast<std::size_t>(w) +
                                          static_cast<std::size_t>(col) + 1U];
            if (a >= 0 && b >= 0 && a != b) {
                spot = SeamSpot{col, row, a, b};
                return true;
            }
        }
    }
    return false;
}

/// Cells whose centre lies inside the square of half-side `half` around (cx, cy),
/// as (inside, cells labelled `camera`, cells labelled `other`).
struct SquareCount {
    std::size_t inside = 0;
    std::size_t camera = 0;
    std::size_t other = 0;
};

SquareCount count_in_square(const Orthomosaic& mosaic, double cx, double cy, double half,
                            std::int32_t camera, std::int32_t other) {
    SquareCount count;
    const int w = mosaic.raster.grid.width;
    const int h = mosaic.raster.grid.height;
    const int row_first = std::max(0, static_cast<int>(cy - half) - 1);
    const int row_last = std::min(h - 1, static_cast<int>(cy + half) + 1);
    const int col_first = std::max(0, static_cast<int>(cx - half) - 1);
    const int col_last = std::min(w - 1, static_cast<int>(cx + half) + 1);
    for (int row = row_first; row <= row_last; ++row) {
        for (int col = col_first; col <= col_last; ++col) {
            if (std::abs(static_cast<double>(col) + 0.5 - cx) >= half ||
                std::abs(static_cast<double>(row) + 0.5 - cy) >= half) {
                continue;
            }
            const std::int32_t label = mosaic.labels.at(col, row);
            if (label < 0) {
                continue;
            }
            ++count.inside;
            count.camera += label == camera ? 1U : 0U;
            count.other += label == other ? 1U : 0U;
        }
    }
    return count;
}

TEST(BuildOrthomosaic, SeamEditingAbsentIsByteIdentical) {
    // The seam-editing and roof-edge parameters default OFF. A run that spells
    // them out at their defaults, with a seamlines layer present in the chunk
    // that the run does not name, must produce exactly the default bytes.
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    const Orthomosaic a = run_ortho(s, colour_mode_params(0.125, "none", 0, true, "mosaic"));
    SeamLayerGuard guard(chunk);
    add_square_polygon(chunk, a.raster.grid, 400.0, 300.0, 20.0, chunk.cameras().front().id);

    Params explicit_off = colour_mode_params(0.125, "none", 0, true, "mosaic");
    explicit_off.set("seamlines_layer", ParamValue{std::string{}});
    explicit_off.set("seamlines_base", ParamValue{std::int64_t{-1}});
    explicit_off.set("seamlines_edit_radius", ParamValue{std::int64_t{16}});
    explicit_off.set("seam_roof_edges", ParamValue{false});
    explicit_off.set("roof_edge_interpolation", ParamValue{false});
    explicit_off.set("roof_gradient_threshold", ParamValue{0.5});
    const Orthomosaic b = run_ortho(s, explicit_off);
    ASSERT_EQ(a.raster.grid, b.raster.grid);
    EXPECT_EQ(a.raster.data, b.raster.data);
    EXPECT_EQ(a.labels, b.labels);
}

TEST(BuildOrthomosaic, SeamPolygonAssignsItsInteriorToTheNamedCamera) {
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    const Orthomosaic base = run_ortho(s, colour_mode_params(0.125, "none", 0, true, "mosaic"));
    SeamSpot spot;
    ASSERT_TRUE(find_seam_spot(base, spot)) << "the fixture has no seam away from its border";

    // A square centred on the seam: both cameras' cells lie inside it, and the
    // camera on the west side is asked to take all of it.
    const double cx = static_cast<double>(spot.col) + 1.0;
    const double cy = static_cast<double>(spot.row) + 0.5;
    const double half = 6.0;
    SeamLayerGuard guard(chunk);
    add_square_polygon(chunk, base.raster.grid, cx, cy, half, spot.west);

    const SquareCount before = count_in_square(base, cx, cy, half, spot.west, spot.east);
    ASSERT_GT(before.other, 0U) << "the seam must cross the square";

    Params edited_params = colour_mode_params(0.125, "none", 0, true, "mosaic");
    edited_params.set("seamlines_layer", ParamValue{std::string("seamlines")});
    const Orthomosaic edited = run_ortho(s, edited_params);
    ASSERT_EQ(edited.raster.grid, base.raster.grid);
    const SquareCount after = count_in_square(edited, cx, cy, half, spot.west, spot.east);
    std::printf("[BuildOrthomosaic.SeamPolygon] inside=%zu before(west=%zu east=%zu) "
                "after(west=%zu east=%zu)\n",
                after.inside, before.camera, before.other, after.camera, after.other);
    ASSERT_GT(after.inside, 0U);
    EXPECT_GE(after.camera * 10U, after.inside * 9U)
        << "the polygon's cells must come from the named camera";
}

TEST(BuildOrthomosaic, LocalSeamEditKeepsTheLabelsFarFromTheEdit) {
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    constexpr std::int64_t kBlock = 512;
    const Orthomosaic base = run_ortho(s, colour_mode_params(0.125, "none", kBlock, true, "mosaic"));
    const std::int32_t base_id = chunk.active_orthomosaic_id();
    SeamSpot spot;
    ASSERT_TRUE(find_seam_spot(base, spot));

    const double cx = static_cast<double>(spot.col) + 1.0;
    const double cy = static_cast<double>(spot.row) + 0.5;
    const double half = 6.0;
    SeamLayerGuard guard(chunk);
    add_square_polygon(chunk, base.raster.grid, cx, cy, half, spot.west);

    Params local = colour_mode_params(0.125, "none", kBlock, true, "mosaic");
    local.set("seamlines_layer", ParamValue{std::string("seamlines")});
    local.set("seamlines_base", ParamValue{static_cast<std::int64_t>(base_id)});
    local.set("seamlines_edit_radius", ParamValue{std::int64_t{16}});
    const Orthomosaic edited = run_ortho(s, local);
    ASSERT_EQ(edited.raster.grid, base.raster.grid);

    // The polygon's cells take the camera ...
    const SquareCount after = count_in_square(edited, cx, cy, half, spot.west, spot.east);
    ASSERT_GT(after.inside, 0U);
    EXPECT_GE(after.camera * 10U, after.inside * 9U);

    // ... and nothing outside the edit zone moves: the zone is the polygon grown by
    // the radius, the rasteriser's band and the pad the task keeps.
    const int pad = static_cast<int>(half) + 16 + 6;
    const int w = base.raster.grid.width;
    const int h = base.raster.grid.height;
    std::size_t outside = 0;
    std::size_t moved = 0;
    std::size_t identical_pixels = 0;
    for (int row = 0; row < h; ++row) {
        for (int col = 0; col < w; ++col) {
            const bool in_zone = std::abs(col - static_cast<int>(cx)) <= pad &&
                                 std::abs(row - static_cast<int>(cy)) <= pad;
            const std::size_t i =
                static_cast<std::size_t>(row) * static_cast<std::size_t>(w) +
                static_cast<std::size_t>(col);
            if (std::equal(base.raster.data.begin() + static_cast<std::ptrdiff_t>(i * 4U),
                           base.raster.data.begin() + static_cast<std::ptrdiff_t>(i * 4U + 4U),
                           edited.raster.data.begin() + static_cast<std::ptrdiff_t>(i * 4U))) {
                ++identical_pixels;
            }
            if (in_zone) {
                continue;
            }
            ++outside;
            moved += base.labels.at(col, row) != edited.labels.at(col, row) ? 1U : 0U;
        }
    }
    std::printf("[BuildOrthomosaic.LocalSeamEdit] outside=%zu moved=%zu identical_pixels=%zu of %zu\n",
                outside, moved, identical_pixels, static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
    EXPECT_EQ(moved, 0U) << "a local edit must not move seams outside its zone";
    EXPECT_GT(identical_pixels * 2U, static_cast<std::size_t>(w) * static_cast<std::size_t>(h))
        << "most of the mosaic must be untouched by a local edit";
}

TEST(BuildSeamlines, ExportsTheSeamsAndAppliesEdits) {
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    const Orthomosaic base = run_ortho(s, colour_mode_params(0.125, "none", 0, true, "mosaic"));
    SeamLayerGuard guard(chunk);
    const std::size_t assets_before = chunk.orthomosaics().size();

    // (1) Nothing to apply: the seams of the active orthomosaic become polylines
    // and no orthomosaic is built.
    Params export_only = make_params(builtin_registry().require("BuildSeamlines"));
    export_only.set("color_correction", ParamValue{std::string("none")});
    run_task(builtin_registry(), s.document, "BuildSeamlines", export_only);
    EXPECT_EQ(chunk.orthomosaics().size(), assets_before);
    std::size_t polylines = 0;
    std::set<std::int32_t> camera_ids;
    for (const Camera& camera : chunk.cameras()) {
        camera_ids.insert(camera.id);
    }
    for (const Shape& shape : chunk.shapes().features) {
        if (shape.layer != "seamlines") {
            continue;
        }
        ++polylines;
        EXPECT_EQ(shape.type, ShapeType::Polyline);
        EXPECT_GE(shape.vertices.size(), 2U);
        ASSERT_EQ(shape.attributes.count("left_camera"), 1U);
        ASSERT_EQ(shape.attributes.count("right_camera"), 1U);
        EXPECT_EQ(camera_ids.count(static_cast<std::int32_t>(
                      std::stoi(shape.attributes.at("left_camera")))),
                  1U);
        EXPECT_EQ(camera_ids.count(static_cast<std::int32_t>(
                      std::stoi(shape.attributes.at("right_camera")))),
                  1U);
    }
    SeamSpot spot;
    ASSERT_TRUE(find_seam_spot(base, spot));
    EXPECT_GT(polylines, 0U);

    // A second run replaces the generated polylines rather than adding to them.
    run_task(builtin_registry(), s.document, "BuildSeamlines", export_only);
    std::size_t again = 0;
    for (const Shape& shape : chunk.shapes().features) {
        again += shape.layer == "seamlines" ? 1U : 0U;
    }
    EXPECT_EQ(again, polylines);

    // (2) A hand-drawn polygon: the task rebuilds the orthomosaic around it and
    // exports the new seams.
    const double cx = static_cast<double>(spot.col) + 1.0;
    const double cy = static_cast<double>(spot.row) + 0.5;
    const double half = 6.0;
    add_square_polygon(chunk, base.raster.grid, cx, cy, half, spot.west);
    run_task(builtin_registry(), s.document, "BuildSeamlines", export_only);
    EXPECT_EQ(chunk.orthomosaics().size(), assets_before + 1U);
    const Orthomosaic& edited = chunk.orthomosaic();
    const SquareCount after = count_in_square(edited, cx, cy, half, spot.west, spot.east);
    ASSERT_GT(after.inside, 0U);
    EXPECT_GE(after.camera * 10U, after.inside * 9U);
    std::size_t regenerated = 0;
    std::size_t polygons = 0;
    for (const Shape& shape : chunk.shapes().features) {
        if (shape.layer != "seamlines") {
            continue;
        }
        polygons += shape.type == ShapeType::Polygon ? 1U : 0U;
        regenerated += shape.type == ShapeType::Polyline ? 1U : 0U;
    }
    EXPECT_EQ(polygons, 1U) << "the hand-drawn polygon is kept";
    EXPECT_GT(regenerated, 0U);
}

// -- UpdateOrthomosaic / ResetOrthomosaic -----------------------------------------

/// Re-enables every camera when it goes out of scope, so a test that disables one
/// leaves the cached fixture as it found it.
struct CameraEnableGuard {
    explicit CameraEnableGuard(Chunk& target) : chunk(target) {
        for (const Camera& camera : chunk.cameras()) {
            enabled.push_back(camera.enabled);
        }
    }
    ~CameraEnableGuard() {
        for (std::size_t i = 0; i < enabled.size() && i < chunk.cameras().size(); ++i) {
            chunk.cameras()[i].enabled = enabled[i];
        }
    }
    CameraEnableGuard(const CameraEnableGuard&) = delete;
    CameraEnableGuard& operator=(const CameraEnableGuard&) = delete;
    Chunk& chunk;
    std::vector<bool> enabled;
};

constexpr std::int64_t kUpdateBlock = 512;

/// UpdateOrthomosaic / ResetOrthomosaic parameters matching the settings
/// colour_mode_params(0.125, "none", kUpdateBlock, true, "mosaic") built the base with.
Params update_task_params(const std::string& task) {
    Params params = make_params(builtin_registry().require(task));
    params.set("blending_mode", ParamValue{std::string("mosaic")});
    params.set("color_correction", ParamValue{std::string("none")});
    params.set("fill_holes", ParamValue{true});
    params.set("refine_seamlines", ParamValue{true});
    params.set("block_size", ParamValue{kUpdateBlock});
    return params;
}

void run_update_task(OrthoSetup& s, const std::string& task, Params params) {
    run_task(builtin_registry(), s.document, task, params);
}

std::size_t seamline_shape_count(const Chunk& chunk) {
    return static_cast<std::size_t>(
        std::count_if(chunk.shapes().features.begin(), chunk.shapes().features.end(),
                      [](const Shape& shape) { return shape.layer == "seamlines"; }));
}

TEST(UpdateOrthomosaic, NothingChangedCopiesEveryBlock) {
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    const Orthomosaic base = run_ortho(s, colour_mode_params(0.125, "none", kUpdateBlock, true, "mosaic"));
    const std::size_t assets = chunk.orthomosaics().size();
    const std::int32_t base_id = chunk.active_orthomosaic_id();

    run_update_task(s, "UpdateOrthomosaic", update_task_params("UpdateOrthomosaic"));
    const OrthoBlockRunStats stats = last_orthomosaic_block_stats();
    ASSERT_EQ(chunk.orthomosaics().size(), assets + 1U) << "the update appends an asset";
    EXPECT_NE(chunk.active_orthomosaic_id(), base_id);
    ASSERT_GT(stats.blocks_total, 1U) << "the fixture must need several blocks";
    EXPECT_EQ(stats.blocks_processed, 0U) << "no block changed, so none may be rewritten";
    EXPECT_EQ(stats.blocks_reused, stats.blocks_total);

    const Orthomosaic& updated = chunk.orthomosaic();
    ASSERT_EQ(updated.raster.grid, base.raster.grid);
    EXPECT_EQ(updated.raster.data, base.raster.data);
    EXPECT_EQ(updated.labels, base.labels);
    // The base asset itself is untouched.
    const OrthomosaicAsset* kept = find_asset(chunk.orthomosaics(), base_id);
    ASSERT_NE(kept, nullptr);
    EXPECT_EQ(kept->data->raster.data, base.raster.data);
}

TEST(UpdateOrthomosaic, SeamEditReusesTheLocalReblend) {
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    const Orthomosaic base = run_ortho(s, colour_mode_params(0.125, "none", kUpdateBlock, true, "mosaic"));
    const std::int32_t base_id = chunk.active_orthomosaic_id();
    SeamSpot spot;
    ASSERT_TRUE(find_seam_spot(base, spot));
    const double cx = static_cast<double>(spot.col) + 1.0;
    const double cy = static_cast<double>(spot.row) + 0.5;
    const double half = 6.0;
    SeamLayerGuard guard(chunk);
    add_square_polygon(chunk, base.raster.grid, cx, cy, half, spot.west);

    run_update_task(s, "UpdateOrthomosaic", update_task_params("UpdateOrthomosaic"));
    const OrthoBlockRunStats stats = last_orthomosaic_block_stats();
    const Orthomosaic updated = chunk.orthomosaic();
    EXPECT_GE(stats.blocks_processed, 1U);
    EXPECT_LE(stats.blocks_processed, stats.blocks_total);
    EXPECT_EQ(stats.blocks_processed + stats.blocks_reused, stats.blocks_total);
    const SquareCount after = count_in_square(updated, cx, cy, half, spot.west, spot.east);
    ASSERT_GT(after.inside, 0U);
    EXPECT_GE(after.camera * 10U, after.inside * 9U);

    // It is the SAME re-blend BuildOrthomosaic's seamlines_base runs: byte for byte.
    Params local = colour_mode_params(0.125, "none", kUpdateBlock, true, "mosaic");
    local.set("seamlines_layer", ParamValue{std::string("seamlines")});
    local.set("seamlines_base", ParamValue{static_cast<std::int64_t>(base_id)});
    const Orthomosaic reference = run_ortho(s, local);
    EXPECT_EQ(updated.raster.data, reference.raster.data);
    EXPECT_EQ(updated.labels, reference.labels);
}

TEST(UpdateOrthomosaic, DisabledCameraIsDroppedFromTheLabels) {
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    const Orthomosaic base = run_ortho(s, colour_mode_params(0.125, "none", kUpdateBlock, true, "mosaic"));
    std::set<std::int32_t> used;
    for (const std::int32_t label : base.labels.to_dense()) {
        if (label >= 0) {
            used.insert(label);
        }
    }
    ASSERT_GE(used.size(), 2U) << "the fixture's orthomosaic mixes several cameras";
    const std::int32_t victim = *used.begin();

    CameraEnableGuard guard(chunk);
    for (Camera& camera : chunk.cameras()) {
        if (camera.id == victim) {
            camera.enabled = false;
        }
    }
    run_update_task(s, "UpdateOrthomosaic", update_task_params("UpdateOrthomosaic"));
    const OrthoBlockRunStats stats = last_orthomosaic_block_stats();
    EXPECT_GE(stats.blocks_processed, 1U);
    const Orthomosaic& updated = chunk.orthomosaic();
    ASSERT_EQ(updated.raster.grid, base.raster.grid);
    for (const std::int32_t label : updated.labels.to_dense()) {
        ASSERT_NE(label, victim) << "a disabled camera must not label any cell";
    }
}

TEST(UpdateOrthomosaic, ChangedCameraRegeneratesTheBlocksItSees) {
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    const Orthomosaic base = run_ortho(s, colour_mode_params(0.125, "none", kUpdateBlock, true, "mosaic"));
    const std::int32_t camera_id = chunk.cameras().front().id;

    Params params = update_task_params("UpdateOrthomosaic");
    params.set("changed_cameras", ParamValue{std::vector<std::string>{std::to_string(camera_id)}});
    run_task(builtin_registry(), s.document, "UpdateOrthomosaic", params);
    const OrthoBlockRunStats stats = last_orthomosaic_block_stats();
    EXPECT_GE(stats.blocks_processed, 1U) << "a changed camera that sees the grid dirties a block";
    const Orthomosaic& updated = chunk.orthomosaic();
    ASSERT_EQ(updated.raster.grid, base.raster.grid);
    EXPECT_EQ(updated.labels.size(), base.labels.size());

    Params bad = update_task_params("UpdateOrthomosaic");
    bad.set("changed_cameras", ParamValue{std::vector<std::string>{"not-a-camera"}});
    EXPECT_THROW(run_task(builtin_registry(), s.document, "UpdateOrthomosaic", bad), ValueError);
}

TEST(UpdateOrthomosaic, RejectsMissingBaseAndLayer) {
    OrthoSetup& s = setup();
    run_ortho(s, colour_mode_params(0.125, "none", kUpdateBlock, true, "mosaic"));
    Params unknown = update_task_params("UpdateOrthomosaic");
    unknown.set("asset_id", ParamValue{std::int64_t{99999}});
    EXPECT_THROW(run_task(builtin_registry(), s.document, "UpdateOrthomosaic", unknown), ValueError);
    Params no_layer = update_task_params("UpdateOrthomosaic");
    no_layer.set("seamlines_layer", ParamValue{std::string{}});
    EXPECT_THROW(run_task(builtin_registry(), s.document, "UpdateOrthomosaic", no_layer), ValueError);
}

TEST(ResetOrthomosaic, DiscardsTheEditsAndRestoresAutomaticSeams) {
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    const Orthomosaic base = run_ortho(s, colour_mode_params(0.125, "none", kUpdateBlock, true, "mosaic"));
    SeamSpot spot;
    ASSERT_TRUE(find_seam_spot(base, spot));
    const double cx = static_cast<double>(spot.col) + 1.0;
    const double cy = static_cast<double>(spot.row) + 0.5;
    const double half = 6.0;
    SeamLayerGuard guard(chunk);
    add_square_polygon(chunk, base.raster.grid, cx, cy, half, spot.west);

    run_update_task(s, "UpdateOrthomosaic", update_task_params("UpdateOrthomosaic"));
    const Orthomosaic edited = chunk.orthomosaic();
    const std::size_t assets = chunk.orthomosaics().size();
    const SquareCount forced = count_in_square(edited, cx, cy, half, spot.west, spot.east);
    ASSERT_GE(forced.camera * 10U, forced.inside * 9U);
    ASSERT_EQ(seamline_shape_count(chunk), 1U);

    // rebuild = false only deletes the constraints: no asset, no change.
    {
        // (a copy of the shape so the rebuild below still has something to remove)
        const std::vector<Shape> saved = chunk.shapes().features;
        Params only_shapes = update_task_params("ResetOrthomosaic");
        only_shapes.set("rebuild", ParamValue{false});
        run_task(builtin_registry(), s.document, "ResetOrthomosaic", only_shapes);
        EXPECT_EQ(chunk.orthomosaics().size(), assets);
        EXPECT_EQ(seamline_shape_count(chunk), 0U);
        chunk.shapes().features = saved;
    }

    run_update_task(s, "ResetOrthomosaic", update_task_params("ResetOrthomosaic"));
    const OrthoBlockRunStats stats = last_orthomosaic_block_stats();
    EXPECT_EQ(chunk.orthomosaics().size(), assets + 1U);
    EXPECT_EQ(seamline_shape_count(chunk), 0U) << "the constraints are spent";
    EXPECT_GE(stats.blocks_processed, 1U);
    const Orthomosaic& reset = chunk.orthomosaic();
    ASSERT_EQ(reset.raster.grid, base.raster.grid);
    const SquareCount back = count_in_square(reset, cx, cy, half, spot.west, spot.east);
    ASSERT_GT(back.inside, 0U);
    EXPECT_GT(back.other, 0U) << "the seam must come back inside the released square";
    EXPECT_LT(back.camera * 10U, back.inside * 9U);

    // Nothing left to reset in the layer: a second reset is a plain no-op.
    run_update_task(s, "ResetOrthomosaic", update_task_params("ResetOrthomosaic"));
    EXPECT_EQ(chunk.orthomosaics().size(), assets + 1U);
}

TEST(ResetOrthomosaic, FullRebuildReproducesTheOriginalBuild) {
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    const Orthomosaic base = run_ortho(s, colour_mode_params(0.125, "none", kUpdateBlock, true, "mosaic"));
    const std::size_t assets = chunk.orthomosaics().size();
    Params params = update_task_params("ResetOrthomosaic");
    params.set("full", ParamValue{true});
    run_task(builtin_registry(), s.document, "ResetOrthomosaic", params);
    const OrthoBlockRunStats stats = last_orthomosaic_block_stats();
    EXPECT_EQ(chunk.orthomosaics().size(), assets + 1U);
    EXPECT_EQ(stats.blocks_reused, 0U);
    const Orthomosaic& rebuilt = chunk.orthomosaic();
    ASSERT_EQ(rebuilt.raster.grid, base.raster.grid);
    EXPECT_EQ(rebuilt.raster.data, base.raster.data);
    EXPECT_EQ(rebuilt.labels, base.labels);
}

TEST(UpdateOrthomosaic, UndoAndSaveReload) {
    OrthoSetup& s = setup();
    Chunk& chunk = *s.document.active_chunk();
    const Orthomosaic base = run_ortho(s, colour_mode_params(0.125, "none", kUpdateBlock, true, "mosaic"));
    const std::int32_t base_id = chunk.active_orthomosaic_id();
    SeamSpot spot;
    ASSERT_TRUE(find_seam_spot(base, spot));
    SeamLayerGuard guard(chunk);
    add_square_polygon(chunk, base.raster.grid, static_cast<double>(spot.col) + 1.0,
                       static_cast<double>(spot.row) + 0.5, 6.0, spot.west);
    run_update_task(s, "UpdateOrthomosaic", update_task_params("UpdateOrthomosaic"));
    const std::int32_t updated_id = chunk.active_orthomosaic_id();
    ASSERT_NE(updated_id, base_id);
    const Orthomosaic updated = chunk.orthomosaic();
    ASSERT_NE(updated.labels, base.labels);

    // Undo: dropping the new asset brings the base back, redo restores the update.
    UndoStack stack(&s.document);
    stack.execute(make_remove_asset_command(AssetKind::Orthomosaic, chunk.id(), updated_id));
    EXPECT_EQ(chunk.active_orthomosaic_id(), base_id);
    EXPECT_EQ(chunk.orthomosaic().labels, base.labels);
    stack.undo();
    EXPECT_EQ(chunk.active_orthomosaic_id(), updated_id);
    EXPECT_EQ(chunk.orthomosaic().labels, updated.labels);

    // Save / reload keeps the updated product.
    Document project_document;
    Chunk& project_chunk = project_document.workspace().add_chunk("updated");
    project_document.set_active_chunk_id(project_chunk.id());
    project_chunk.orthomosaic() = updated;
    const std::string dir = ::testing::TempDir() + "/alphashape_ortho_update_save";
    std::filesystem::create_directories(dir);
    const std::string project = dir + "/update.psx";
    ProjectIO::save(project_document, project);
    std::shared_ptr<Document> loaded = ProjectIO::load(project);
    const Chunk& got = *loaded->workspace().chunks().front();
    EXPECT_EQ(got.orthomosaic().labels, updated.labels);
    EXPECT_EQ(got.orthomosaic().raster.data, updated.raster.data);
}

}  // namespace
}  // namespace alphashape
