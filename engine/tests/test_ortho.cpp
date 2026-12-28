// Orthomosaic core: orthorectification, seamlines, blending.
//
// Everything runs in the aerial fixture's LOCAL ENU frame, which is the plane
// frame these algorithms are written in: no projection is involved. The DEM,
// the poses and the truth orthophoto all live on the same 0.25 m grid
// (origin (-60, 45), 480x360).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <gtest/gtest.h>

#include "aerial_fixture.hpp"

#include "base/utils/error.hpp"
#include "common/algorithm/ortho/blend.hpp"
#include "common/algorithm/ortho/orthorectify.hpp"
#include "common/algorithm/ortho/seamlines.hpp"
#include "image/io/image_io.hpp"
#include "model/camera/calibration.hpp"
#include "model/raster/geo_raster.hpp"
#include "perf_gate.hpp"

namespace alphashape {
namespace {

using ortho::Blending;
using ortho::OrthoCamera;
using ortho::OrthoTile;
using ortho::SeamOptions;

/// The whole fixture scene, decoded once per test.
struct Scene {
    std::vector<Image> images;
    std::vector<OrthoCamera> cameras;
    GeoRaster<float> dem;
    Image truth;
    RasterGrid grid;
    const float nodata = -9999.0F;
};

Scene make_scene() {
    Scene scene;
    const std::vector<std::string> files = aerial_fixture::image_files();
    const std::vector<aerial_fixture::TruthPose> poses = aerial_fixture::load_truth();
    for (std::size_t i = 0; i < files.size(); ++i) {
        scene.images.push_back(read_image(files[i]));
    }
    for (std::size_t i = 0; i < poses.size(); ++i) {
        OrthoCamera camera;
        camera.calibration = Calibration::initial(CameraType::Frame,
                                                  aerial_fixture::kImageWidth,
                                                  aerial_fixture::kImageHeight,
                                                  aerial_fixture::kFocal);
        camera.R = poses[i].R;
        camera.t = poses[i].t;
        camera.image = &scene.images[i];
        scene.cameras.push_back(camera);
    }

    const aerial_fixture::TruthGrid truth_grid = aerial_fixture::load_truth_dem();
    scene.grid.origin_x = aerial_fixture::kAreaX0;
    scene.grid.origin_y = aerial_fixture::kAreaY1;
    scene.grid.pixel_size_x = truth_grid.cell;
    scene.grid.pixel_size_y = truth_grid.cell;
    scene.grid.width = truth_grid.width;
    scene.grid.height = truth_grid.height;
    scene.dem.grid = scene.grid;
    scene.dem.channels = 1;
    scene.dem.data = truth_grid.dem;

    scene.truth = aerial_fixture::load_truth_ortho();
    return scene;
}

/// The DEM with the building removed: inside the footprint the surface is the
/// terrain formula, everywhere else it already is.
GeoRaster<float> terrain_only_dem(const Scene& scene) {
    GeoRaster<float> dem = scene.dem;
    for (int row = 0; row < dem.grid.height; ++row) {
        for (int col = 0; col < dem.grid.width; ++col) {
            const Eigen::Vector2d c = dem.grid.pixel_center(col, row);
            if (c.x() >= aerial_fixture::kBuildX0 && c.x() <= aerial_fixture::kBuildX1 &&
                c.y() >= aerial_fixture::kBuildY0 && c.y() <= aerial_fixture::kBuildY1) {
                dem.at(col, row) = static_cast<float>(aerial_fixture::truth_height(c.x(), c.y()));
            }
        }
    }
    return dem;
}

bool interior(const RasterGrid& grid, int col, int row) {
    const Eigen::Vector2d c = grid.pixel_center(col, row);
    return c.x() >= -52.0 && c.x() <= 52.0 && c.y() >= -38.0 && c.y() <= 38.0;
}

// -- cropped-tile accessors -------------------------------------------------
// A tile holds only its camera's footprint box; a cell outside it is exactly
// "not covered", which is what the full-grid layout used to hold as 0.

bool tile_valid_at(const OrthoTile& tile, int col, int row) {
    return tile.contains(col, row) && tile.valid[tile.index(col, row)] != 0;
}

std::uint8_t tile_rgb_at(const OrthoTile& tile, int col, int row, int channel) {
    return tile.contains(col, row)
               ? tile.rgb[tile.index(col, row) * 3 + static_cast<std::size_t>(channel)]
               : std::uint8_t{0};
}

/// The same two, addressed by a linear cell index on a grid `width` wide.
bool tile_valid_cell(const OrthoTile& tile, std::size_t cell, int width) {
    return tile_valid_at(tile, static_cast<int>(cell % static_cast<std::size_t>(width)),
                         static_cast<int>(cell / static_cast<std::size_t>(width)));
}

/// Per-channel colour of a tile at a linear cell index, 0 where uncovered.
void tile_rgb_cell(const OrthoTile& tile, std::size_t cell, int width, std::uint8_t out[3]) {
    const int col = static_cast<int>(cell % static_cast<std::size_t>(width));
    const int row = static_cast<int>(cell / static_cast<std::size_t>(width));
    for (int c = 0; c < 3; ++c) {
        out[c] = tile_rgb_at(tile, col, row, c);
    }
}

bool in_building(const RasterGrid& grid, int col, int row) {
    const Eigen::Vector2d c = grid.pixel_center(col, row);
    return c.x() >= aerial_fixture::kBuildX0 && c.x() <= aerial_fixture::kBuildX1 &&
           c.y() >= aerial_fixture::kBuildY0 && c.y() <= aerial_fixture::kBuildY1;
}

/// The image index whose camera centre is nearest the grid origin: the most
/// nadir, central view, best for a direct colour comparison.
int central_camera(const Scene& scene) {
    int best = 0;
    double best_norm = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < scene.cameras.size(); ++i) {
        const Eigen::Vector3d c = scene.cameras[i].centre();
        const double norm = c.x() * c.x() + c.y() * c.y();
        if (norm < best_norm) {
            best_norm = norm;
            best = static_cast<int>(i);
        }
    }
    return best;
}

/// Mean absolute per-pixel RGB difference between two equal grids over the
/// cells `keep` accepts. Both carry 1 or 3 channels.
double mean_abs_diff(const Image& truth, const std::vector<std::uint8_t>& rgb,
                     const std::vector<std::uint8_t>& valid, const RasterGrid& grid,
                     bool interior_only) {
    const int w = grid.width;
    const int h = grid.height;
    double sum = 0.0;
    std::size_t count = 0;
    for (int row = 0; row < h; ++row) {
        for (int col = 0; col < w; ++col) {
            if (interior_only && !interior(grid, col, row)) {
                continue;
            }
            const std::size_t cell = static_cast<std::size_t>(row) * static_cast<std::size_t>(w) +
                                     static_cast<std::size_t>(col);
            if (!valid.empty() && valid[cell] == 0) {
                continue;
            }
            for (int c = 0; c < 3; ++c) {
                const int tc = truth.channels() >= 3 ? c : 0;
                const double d = std::abs(static_cast<double>(rgb[cell * 3 + static_cast<std::size_t>(c)]) -
                                          static_cast<double>(truth.at(col, row, tc)));
                sum += d;
            }
            ++count;
        }
    }
    return count == 0 ? 0.0 : sum / (3.0 * static_cast<double>(count));
}

/// The same comparison for a CROPPED tile: cells outside its box are not
/// covered, so they are skipped exactly as `valid == 0` cells are.
double mean_abs_diff(const Image& truth, const OrthoTile& tile, const RasterGrid& grid,
                     bool interior_only) {
    double sum = 0.0;
    std::size_t count = 0;
    for (int row = 0; row < grid.height; ++row) {
        for (int col = 0; col < grid.width; ++col) {
            if (interior_only && !interior(grid, col, row)) {
                continue;
            }
            if (!tile_valid_at(tile, col, row)) {
                continue;
            }
            const std::size_t cell = tile.index(col, row);
            for (int c = 0; c < 3; ++c) {
                const int tc = truth.channels() >= 3 ? c : 0;
                const double d = std::abs(
                    static_cast<double>(tile.rgb[cell * 3 + static_cast<std::size_t>(c)]) -
                    static_cast<double>(truth.at(col, row, tc)));
                sum += d;
            }
            ++count;
        }
    }
    return count == 0 ? 0.0 : sum / (3.0 * static_cast<double>(count));
}

/// Mean absolute RGB difference over the building footprint only.
double mean_abs_diff_footprint(const Image& truth, const OrthoTile& tile,
                               const RasterGrid& grid) {
    double sum = 0.0;
    std::size_t count = 0;
    for (int row = 0; row < grid.height; ++row) {
        for (int col = 0; col < grid.width; ++col) {
            if (!in_building(grid, col, row)) {
                continue;
            }
            if (!tile_valid_at(tile, col, row)) {
                continue;
            }
            const std::size_t cell = tile.index(col, row);
            for (int c = 0; c < 3; ++c) {
                const int tc = truth.channels() >= 3 ? c : 0;
                sum += std::abs(static_cast<double>(tile.rgb[cell * 3 + static_cast<std::size_t>(c)]) -
                                static_cast<double>(truth.at(col, row, tc)));
            }
            ++count;
        }
    }
    return count == 0 ? 0.0 : sum / (3.0 * static_cast<double>(count));
}

/// Truth colour at the centre of the building roof.
void roof_colour(const Image& truth, const RasterGrid& grid, std::uint8_t out[3]) {
    const double x = (aerial_fixture::kBuildX0 + aerial_fixture::kBuildX1) * 0.5;
    const double y = (aerial_fixture::kBuildY0 + aerial_fixture::kBuildY1) * 0.5;
    const int col = std::clamp(static_cast<int>((x - grid.origin_x) / grid.pixel_size_x), 0,
                               grid.width - 1);
    const int row = std::clamp(static_cast<int>((grid.origin_y - y) / grid.pixel_size_y), 0,
                               grid.height - 1);
    for (int c = 0; c < 3; ++c) {
        out[c] = truth.at(col, row, truth.channels() >= 3 ? c : 0);
    }
}
/// Mosaic that copies its single labelled tile (Disabled == label copy).
ortho::OrthoMosaic copy_labels(int w, int h, const std::vector<OrthoTile>& tiles,
                               const std::vector<std::int32_t>& labels) {
    return ortho::blend(w, h, tiles, labels, Blending::Disabled);
}

/// Mean absolute gradient jump across label boundaries, relative to the local
/// background gradient. A raw cross-seam difference is dominated by the scene's
/// own texture (a seam running through a high-contrast feature shows a large
/// jump regardless of blending); subtracting each side's neighbour gradient
/// isolates the discontinuity the blending introduced.
double seam_jump(const ortho::OrthoMosaic& mosaic) {
    const int w = mosaic.width;
    const int h = mosaic.height;
    auto value = [&](int col, int row, int c) {
        const std::size_t cell = static_cast<std::size_t>(row) * static_cast<std::size_t>(w) +
                                 static_cast<std::size_t>(col);
        return static_cast<double>(mosaic.rgb[cell * 3 + static_cast<std::size_t>(c)]);
    };
    auto gradient = [&](int col, int row, int dc, int dr) {
        double g = 0.0;
        for (int c = 0; c < 3; ++c) {
            g += std::abs(value(col + dc, row + dr, c) - value(col, row, c));
        }
        return g / 3.0;
    };
    double sum = 0.0;
    std::size_t count = 0;
    for (int row = 0; row < h; ++row) {
        for (int col = 0; col < w; ++col) {
            const std::size_t cell = static_cast<std::size_t>(row) * static_cast<std::size_t>(w) +
                                     static_cast<std::size_t>(col);
            if (mosaic.labels[cell] < 0) {
                continue;
            }
            // Horizontal seam: p = (col,row), q = (col+1,row).
            if (col + 1 < w && mosaic.labels[cell + 1] >= 0 &&
                mosaic.labels[cell + 1] != mosaic.labels[cell] && col > 0 && col + 2 < w) {
                const double jump = gradient(col, row, 1, 0);
                const double background = 0.5 * (gradient(col - 1, row, 1, 0) + gradient(col + 1, row, 1, 0));
                sum += std::max(0.0, jump - background);
                ++count;
            }
            // Vertical seam: p = (col,row), q = (col,row+1).
            if (row + 1 < h && mosaic.labels[cell + static_cast<std::size_t>(w)] >= 0 &&
                mosaic.labels[cell + static_cast<std::size_t>(w)] != mosaic.labels[cell] && row > 0 &&
                row + 2 < h) {
                const double jump = gradient(col, row, 0, 1);
                const double background = 0.5 * (gradient(col, row - 1, 0, 1) + gradient(col, row + 1, 0, 1));
                sum += std::max(0.0, jump - background);
                ++count;
            }
        }
    }
    return count == 0 ? 0.0 : sum / static_cast<double>(count);
}

// -- 0. memory: cropped tiles are byte-identical to the full-grid reference ----

/// The crop is a pure storage optimisation: expanding a cropped tile back onto
/// the full grid must reproduce the uncropped reference exactly, cell for cell.
/// The reference path is `crop == false`, which is the pre-crop code.
TEST(Ortho, CroppedTilesMatchFullGridExactly) {
    const Scene scene = make_scene();
    // Both a plain plane-frame camera (no map) and every camera in the flight
    // are exercised, so the crop is checked against obliques too.
    std::vector<int> indices{central_camera(scene), 0, 6, 11};
    double worst_rgb = 0.0;
    std::size_t mismatched = 0;
    std::size_t total_crop_cells = 0;
    std::size_t total_full_cells = 0;
    for (const int index : indices) {
        const OrthoTile full = orthorectify(scene.dem, scene.nodata, scene.grid,
                                            scene.cameras[static_cast<std::size_t>(index)],
                                            index, 0.5, /*crop=*/false);
        const OrthoTile crop = orthorectify(scene.dem, scene.nodata, scene.grid,
                                            scene.cameras[static_cast<std::size_t>(index)],
                                            index, 0.5, /*crop=*/true);
        // The reference holds the whole grid.
        EXPECT_EQ(full.width, scene.grid.width);
        EXPECT_EQ(full.height, scene.grid.height);
        EXPECT_EQ(full.x0, 0);
        EXPECT_EQ(full.y0, 0);
        EXPECT_FALSE(crop.empty()) << "camera " << index << " covered nothing";
        EXPECT_LE(crop.x0 + crop.width, scene.grid.width);
        EXPECT_LE(crop.y0 + crop.height, scene.grid.height);
        total_crop_cells += static_cast<std::size_t>(crop.width) *
                            static_cast<std::size_t>(crop.height);
        total_full_cells += static_cast<std::size_t>(full.width) *
                            static_cast<std::size_t>(full.height);

        for (int row = 0; row < scene.grid.height; ++row) {
            for (int col = 0; col < scene.grid.width; ++col) {
                const std::size_t fc = static_cast<std::size_t>(row) *
                                           static_cast<std::size_t>(scene.grid.width) +
                                       static_cast<std::size_t>(col);
                const bool full_valid = full.valid[fc] != 0;
                const bool crop_valid = tile_valid_at(crop, col, row);
                if (full_valid != crop_valid) {
                    ++mismatched;
                    continue;
                }
                if (!full_valid) {
                    continue;
                }
                const std::size_t cc = crop.index(col, row);
                EXPECT_EQ(full.score[fc], crop.score[cc]);
                for (int c = 0; c < 3; ++c) {
                    const std::size_t fo = fc * 3 + static_cast<std::size_t>(c);
                    const std::size_t co = cc * 3 + static_cast<std::size_t>(c);
                    worst_rgb = std::max(
                        worst_rgb,
                        std::abs(static_cast<double>(full.rgb[fo]) -
                                 static_cast<double>(crop.rgb[co])));
                }
            }
        }
    }
    std::printf("[Ortho.CroppedTilesMatchFullGridExactly] crop_cells=%zu full_cells=%zu "
                "mismatched=%zu worst_rgb=%.0f\n",
                total_crop_cells, total_full_cells, mismatched, worst_rgb);
    // Every camera's covered cell agrees: no valid flag and no colour may differ.
    EXPECT_EQ(mismatched, 0U);
    EXPECT_EQ(worst_rgb, 0.0);
    // And the crop actually saves memory: the whole point of the change.
    EXPECT_LT(total_crop_cells, total_full_cells);
}

TEST(Ortho, CropBoxBoundsEveryVisibleCell) {
    // The footprint bound must never cut off a cell the rectifier would have
    // coloured. Crop is 2-cell padded plus a 1% inflation precisely so that
    // "the box misses a valid cell" cannot happen; assert it directly.
    const Scene scene = make_scene();
    for (std::size_t i = 0; i < scene.cameras.size(); ++i) {
        const OrthoTile crop = orthorectify(scene.dem, scene.nodata, scene.grid,
                                            scene.cameras[i], static_cast<int>(i), 0.5);
        const OrthoTile full = orthorectify(scene.dem, scene.nodata, scene.grid,
                                            scene.cameras[i], static_cast<int>(i), 0.5,
                                            /*crop=*/false);
        std::size_t outside = 0;
        for (int row = 0; row < scene.grid.height; ++row) {
            for (int col = 0; col < scene.grid.width; ++col) {
                const std::size_t fc = static_cast<std::size_t>(row) *
                                           static_cast<std::size_t>(scene.grid.width) +
                                       static_cast<std::size_t>(col);
                if (full.valid[fc] != 0 && !crop.contains(col, row)) {
                    ++outside;
                }
            }
        }
        EXPECT_EQ(outside, 0U) << "camera " << i << " has coloured cells outside its crop";
    }
}

// -- 1. rectification --------------------------------------------------------

TEST(Ortho, RectifyMatchesTruth) {
    const Scene scene = make_scene();
    const int index = central_camera(scene);
    const OrthoTile tile = orthorectify(scene.dem, scene.nodata, scene.grid,
                                        scene.cameras[static_cast<std::size_t>(index)], index,
                                        0.5);

    std::size_t valid_interior = 0;
    for (int row = 0; row < scene.grid.height; ++row) {
        for (int col = 0; col < scene.grid.width; ++col) {
            if (interior(scene.grid, col, row) && tile_valid_at(tile, col, row)) {
                ++valid_interior;
            }
        }
    }
    // The cropped tile is a strict subset of the grid: it must not be empty and
    // must not exceed it.
    EXPECT_FALSE(tile.empty());
    EXPECT_LE(tile.x0 + tile.width, scene.grid.width);
    EXPECT_LE(tile.y0 + tile.height, scene.grid.height);
    const double error = mean_abs_diff(scene.truth, tile, scene.grid, true);
    std::printf("[Ortho.RectifyMatchesTruth] camera=%d valid_interior=%zu mean_abs_diff=%.3f\n",
                index, valid_interior, error);
    EXPECT_GT(valid_interior, static_cast<std::size_t>(scene.grid.width * scene.grid.height / 8));
    EXPECT_LT(error, 14.0);
}

// -- 2. occlusion -------------------------------------------------------------

TEST(Ortho, OcclusionHidesBehindBuilding) {
    const Scene scene = make_scene();
    // Camera at (11, 0, 60): the building (x in [-20,-4], y in [5,17]) sits to
    // the north-west, so a strip of ground just north of its north wall is
    // hidden behind the wall.
    constexpr int kIndex = 6;
    constexpr double kTolerance = 0.1;

    const OrthoTile true_tile = orthorectify(scene.dem, scene.nodata, scene.grid,
                                             scene.cameras[kIndex], kIndex, kTolerance);
    // The same camera over the building-free terrain: every ground cell is now
    // visible, so cells valid here but invalid on the true DEM are exactly the
    // ones the building occludes.
    const GeoRaster<float> flat = terrain_only_dem(scene);
    const OrthoTile flat_tile = orthorectify(flat, scene.nodata, scene.grid,
                                             scene.cameras[kIndex], kIndex, kTolerance);

    std::uint8_t roof[3];
    roof_colour(scene.truth, scene.grid, roof);

    int occluded = 0;
    int occluded_roof_coloured = 0;
    for (int row = 0; row < scene.grid.height; ++row) {
        for (int col = 0; col < scene.grid.width; ++col) {
            if (in_building(scene.grid, col, row)) {
                continue;  // only the ground outside the footprint
            }
            if (tile_valid_at(true_tile, col, row) || !tile_valid_at(flat_tile, col, row)) {
                continue;  // not visible-and-then-hidden
            }
            ++occluded;
            if (tile_rgb_at(true_tile, col, row, 0) == roof[0] &&
                tile_rgb_at(true_tile, col, row, 1) == roof[1] &&
                tile_rgb_at(true_tile, col, row, 2) == roof[2]) {
                ++occluded_roof_coloured;
            }
        }
    }
    std::printf("[Ortho.OcclusionHidesBehindBuilding] occluded_cells=%d roof_coloured=%d "
                "roof=(%u,%u,%u)\n",
                occluded, occluded_roof_coloured, roof[0], roof[1], roof[2]);
    EXPECT_GT(occluded, 0);
    EXPECT_EQ(occluded_roof_coloured, 0);

    // Relief displacement. On bare terrain the footprint cells project the
    // ground and disagree strongly with the truth roof; on the true DEM they
    // land on the roof and agree.
    const double true_err = mean_abs_diff_footprint(scene.truth, true_tile, scene.grid);
    const double flat_err = mean_abs_diff_footprint(scene.truth, flat_tile, scene.grid);
    std::printf("[Ortho.OcclusionHidesBehindBuilding] footprint_err true=%.3f flat=%.3f "
                "ratio=%.2f\n",
                true_err, flat_err, true_err > 0.0 ? flat_err / true_err : 0.0);
    EXPECT_GT(flat_err, 2.0 * true_err);
}

TEST(Ortho, OcclusionCostDoesNotFollowTheOutputGrid) {
    const Scene scene = make_scene();
    constexpr int kIndex = 6;
    constexpr double kTolerance = 0.1;
    // The fixture DEM is a 0.25 m grid. A 4x-finer ortho grid over the same
    // extent has 16x the output cells; the march step is half a DEM cell in
    // both runs, so the DEM samples per output cell must stay put. The old
    // step of 0.5 * max(output cell, DEM cell) scaled the march with whatever
    // grid the user asked for, which is the cost this guards.
    constexpr int kFactor = 4;
    RasterGrid fine = scene.grid;
    fine.pixel_size_x = scene.grid.pixel_size_x / kFactor;
    fine.pixel_size_y = scene.grid.pixel_size_y / kFactor;
    fine.width = scene.grid.width * kFactor;
    fine.height = scene.grid.height * kFactor;
    ASSERT_DOUBLE_EQ(fine.pixel_size_x * kFactor, scene.grid.pixel_size_x);

    ortho::reset_occlusion_sample_count();
    const OrthoTile coarse_tile =
        orthorectify(scene.dem, scene.nodata, scene.grid, scene.cameras[kIndex], kIndex,
                     kTolerance);
    const double coarse_samples = static_cast<double>(ortho::occlusion_sample_count());

    ortho::reset_occlusion_sample_count();
    const OrthoTile fine_tile =
        orthorectify(scene.dem, scene.nodata, fine, scene.cameras[kIndex], kIndex, kTolerance);
    const double fine_samples = static_cast<double>(ortho::occlusion_sample_count());

    const double coarse_cells =
        static_cast<double>(coarse_tile.width) * static_cast<double>(coarse_tile.height);
    const double fine_cells =
        static_cast<double>(fine_tile.width) * static_cast<double>(fine_tile.height);
    ASSERT_GT(coarse_cells, 0.0);
    ASSERT_GT(fine_cells, 0.0);
    const double coarse_per_cell = coarse_samples / coarse_cells;
    const double fine_per_cell = fine_samples / fine_cells;
    std::printf("[Ortho.OcclusionCost] coarse=%.2f fine=%.2f samples/cell, cells %.0f -> "
                "%.0f (x%.1f)\n",
                coarse_per_cell, fine_per_cell, coarse_cells, fine_cells,
                fine_cells / coarse_cells);
    EXPECT_GT(coarse_per_cell, 0.0);
    // Independent of the output resolution: within a stride's rounding of the
    // coarse run, never multiplied by the 4x finer cell.
    EXPECT_LT(fine_per_cell, 1.5 * coarse_per_cell + 1.0);
    EXPECT_GT(fine_per_cell, 0.5 * coarse_per_cell);
    // The march now stops at a METRIC bound (the ray's height reaching the DEM's
    // tallest sample), so the count is bounded by the scene's relief over the
    // stride -- far below any per-ray sample budget. The old fixed 4096 cap was
    // a geometry assumption; the count staying under it here means the height
    // bound, not a cap, is what ends the march.
    EXPECT_LT(fine_per_cell, 4096.0);
}

// -- 2b. grazing views are not colour measurements ---------------------------

TEST(Ortho, GrazingViewIsNotColoured) {
    // The "stretched roof with moire" at a block edge: the only camera that
    // reaches a marginal cell is the most oblique one, and the mosaic blend
    // (which ignores score) would colour the cell from it. A view more oblique
    // than ~80 degrees is not a measurement of the surface colour -- its
    // footprint is stretched by 1/cos(incidence) and it samples the image's own
    // border -- so the rectifier must leave the cell invalid.
    //
    // cos(view) is the angle between the vertical and the ray from the ground
    // point to the optical centre, so it depends on the cell's HORIZONTAL offset
    // from the camera, not on the camera's tilt. A cell far to the side of a low
    // camera is seen at a grazing angle; the camera is tilted only so that cell
    // lands inside the image.
    constexpr int kSize = 64;
    constexpr double kCell = 0.5;  // grid half-width 16 m
    RasterGrid grid;
    grid.origin_x = -static_cast<double>(kSize) * kCell * 0.5;
    grid.origin_y = static_cast<double>(kSize) * kCell * 0.5;
    grid.pixel_size_x = kCell;
    grid.pixel_size_y = kCell;
    grid.width = kSize;
    grid.height = kSize;
    GeoRaster<float> dem;
    dem.grid = grid;
    dem.channels = 1;
    dem.data.assign(static_cast<std::size_t>(kSize) * kSize, 0.0F);
    const float nodata = -9999.0F;

    // A uniform bright image so any coloured cell is unambiguous.
    Image image(480, 360, 3);
    for (int y = 0; y < image.height(); ++y) {
        for (int x = 0; x < image.width(); ++x) {
            for (int c = 0; c < 3; ++c) {
                image.at(x, y, c) = 200;
            }
        }
    }

    // A camera at (0, 0, h) whose optical axis points at the ground point
    // (aim_x, 0, 0). The pose is X_cam = R X_world + t, camera looking along
    // +z_cam. R's rows are the camera axes in world coordinates.
    const auto make_camera = [&](double h, double aim_x) {
        OrthoCamera camera;
        camera.calibration =
            Calibration::initial(CameraType::Frame, image.width(), image.height(), 500.0);
        camera.image = &image;
        const Eigen::Vector3d centre(0.0, 0.0, h);
        // Look direction (world) = (aim_x, 0, -h) normalised.
        const Eigen::Vector3d look = Eigen::Vector3d(aim_x, 0.0, -h).normalized();
        // z_cam = look; x_cam in the xz plane perpendicular to it; y_cam = -y.
        const Eigen::Vector3d x_cam = Eigen::Vector3d(-look.z(), 0.0, look.x()).normalized();
        const Eigen::Vector3d y_cam(0.0, -1.0, 0.0);
        Eigen::Matrix3d R;
        R.row(0) = x_cam;
        R.row(1) = y_cam;
        R.row(2) = look;
        camera.R = R;
        camera.t = -R * centre;
        return camera;
    };

    // Nadir camera high above the centre: the centre cell is seen straight down.
    // crop=false so the tile covers the whole grid and the cell check reflects
    // the rectifier's verdict, not the footprint crop.
    const OrthoTile nadir =
        orthorectify(dem, nodata, grid, make_camera(60.0, 0.0), 0, 0.1, /*crop=*/false);
    const int mid = kSize / 2;
    const std::size_t mid_cell =
        static_cast<std::size_t>(mid) * static_cast<std::size_t>(kSize) +
        static_cast<std::size_t>(mid);
    EXPECT_NE(nadir.valid[mid_cell], 0) << "a nadir camera must colour the cell below it";

    // Low camera aimed at the far +x edge cell (x ~ 15.75): cos(view) =
    // 2 / sqrt(15.75^2 + 2^2) ~ 0.126, below the 0.17 floor. The cell is inside
    // the image (the camera is aimed at it) but the view is grazing, so it must
    // be left invalid.
    const int far_col = kSize - 1;
    const OrthoTile grazing =
        orthorectify(dem, nodata, grid, make_camera(2.0, 15.75), 0, 0.1, /*crop=*/false);
    const std::size_t far_cell =
        static_cast<std::size_t>(mid) * static_cast<std::size_t>(kSize) +
        static_cast<std::size_t>(far_col);
    std::printf("[Ortho.GrazingViewIsNotColoured] nadir_centre=%d grazing_far=%d\n",
                nadir.valid[mid_cell] != 0 ? 1 : 0, grazing.valid[far_cell] != 0 ? 1 : 0);
    EXPECT_EQ(grazing.valid[far_cell], 0)
        << "a view ~83 degrees from nadir must not colour the cell: it is a grazing "
           "look whose footprint is stretched by 1/cos(incidence)";
}

// -- 2c. the stretch is measured against the local surface normal ------------

TEST(Ortho, ScaledDecodeMatchesFullDecodeOnACoarseGrid) {
    // A photograph decoded at 1/2 (image_scale = 2) must rectify to the same
    // product as the full frame (image_scale = 1) when the output grid is
    // coarser than the photo pixel: the reduced decode carries the same
    // low-frequency colour, and the geometry (footprint, valid mask) is
    // identical because it is computed from the calibration, not the image.
    //
    // The fixture's 480x360 photos at 60 m / f=500 resolve ~0.12 m; a 0.5 m
    // output cell is ~4x coarser, so a 1/2 decode loses nothing the grid can
    // show. The valid masks must match exactly; the colours within a small MAD.
    const Scene scene = make_scene();
    const OrthoCamera& full_camera = scene.cameras.front();
    const Image& full_image = scene.images.front();

    // A 1/2 decode of the same frame, box-downsampled (the non-JPEG path of
    // read_image_scaled, which is exact and needs no fixture file).
    const int half_w = (full_image.width() + 1) / 2;
    const int half_h = (full_image.height() + 1) / 2;
    Image half_image(half_w, half_h, full_image.channels());
    for (int oy = 0; oy < half_h; ++oy) {
        for (int ox = 0; ox < half_w; ++ox) {
            for (int c = 0; c < full_image.channels(); ++c) {
                int sum = 0;
                int n = 0;
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx = 0; dx < 2; ++dx) {
                        const int x = ox * 2 + dx;
                        const int y = oy * 2 + dy;
                        if (x < full_image.width() && y < full_image.height()) {
                            sum += full_image.at(x, y, c);
                            ++n;
                        }
                    }
                }
                half_image.at(ox, oy, c) = static_cast<std::uint8_t>((sum + n / 2) / n);
            }
        }
    }

    OrthoCamera scaled_camera = full_camera;
    scaled_camera.image = &half_image;
    scaled_camera.image_scale = 2.0;

    // A 4x-coarser output grid over the same extent.
    RasterGrid coarse = scene.grid;
    coarse.pixel_size_x *= 4.0;
    coarse.pixel_size_y *= 4.0;
    coarse.width = (scene.grid.width + 3) / 4;
    coarse.height = (scene.grid.height + 3) / 4;

    const OrthoTile full_tile =
        orthorectify(scene.dem, scene.nodata, coarse, full_camera, 0, 0.1, /*crop=*/false);
    const OrthoTile scaled_tile =
        orthorectify(scene.dem, scene.nodata, coarse, scaled_camera, 0, 0.1, /*crop=*/false);

    ASSERT_EQ(full_tile.width, scaled_tile.width);
    ASSERT_EQ(full_tile.height, scaled_tile.height);
    ASSERT_EQ(full_tile.valid.size(), scaled_tile.valid.size());
    // The valid mask is geometry, computed from the calibration: it must be
    // identical, not merely close.
    EXPECT_EQ(full_tile.valid, scaled_tile.valid)
        << "the valid mask is geometry and must not depend on the decode scale";

    double sum_abs = 0.0;
    std::size_t compared = 0;
    for (std::size_t i = 0; i < full_tile.valid.size(); ++i) {
        if (full_tile.valid[i] == 0) {
            continue;
        }
        for (int c = 0; c < 3; ++c) {
            sum_abs += std::abs(static_cast<double>(full_tile.rgb[i * 3 + static_cast<std::size_t>(c)]) -
                                static_cast<double>(scaled_tile.rgb[i * 3 + static_cast<std::size_t>(c)]));
            ++compared;
        }
    }
    ASSERT_GT(compared, 0U) << "the camera must colour some cells";
    const double mad = sum_abs / static_cast<double>(compared);
    std::printf("[Ortho.ScaledDecode] compared=%zu mad=%.3f\n", compared, mad);
    EXPECT_LT(mad, 4.0) << "a 1/2 decode on a 4x-coarser grid must match the full decode";
}

TEST(Ortho, SteepSurfaceIsNotColouredFromAStretchedView) {
    // The "stretched roof with moire" at a block edge is a NEAR-NADIR view
    // hitting a STEEP (or wrongly interpolated) surface at a grazing incidence.
    // The view-vs-vertical floor cannot see it: a nadir camera has cos_view = 1.
    // The stretch is 1/cos(incidence) against the local DEM normal, so a cell on
    // a steep ramp directly under a nadir camera is stretched by ~10x and must be
    // left invalid, while a flat cell is coloured normally.
    //
    // The old code (view-vs-vertical only) coloured the ramp cell: cos_view = 1
    // passes the 0.17 floor, and the mosaic blend ignores score, so the stretched
    // view won the cell outright.
    constexpr int kSize = 64;
    constexpr double kCell = 0.5;
    RasterGrid grid;
    grid.origin_x = -static_cast<double>(kSize) * kCell * 0.5;
    grid.origin_y = static_cast<double>(kSize) * kCell * 0.5;
    grid.pixel_size_x = kCell;
    grid.pixel_size_y = kCell;
    grid.width = kSize;
    grid.height = kSize;
    GeoRaster<float> dem;
    dem.grid = grid;
    dem.channels = 1;
    dem.data.assign(static_cast<std::size_t>(kSize) * kSize, 0.0F);
    // A steep ramp for x >= 8: z = 10 * (x - 8), i.e. an ~84-degree slope. Its
    // normal is (-10, 0, 1)/sqrt(101) ~ (-0.995, 0, 0.0995), so a nadir view hits
    // it at cos(incidence) ~ 0.10, well below the 0.25 (4x stretch) limit.
    for (int row = 0; row < kSize; ++row) {
        for (int col = 0; col < kSize; ++col) {
            const Eigen::Vector2d c = grid.pixel_center(col, row);
            if (c.x() >= 8.0) {
                dem.at(col, row) = static_cast<float>(10.0 * (c.x() - 8.0));
            }
        }
    }
    const float nodata = -9999.0F;

    Image image(480, 360, 3);
    for (int y = 0; y < image.height(); ++y) {
        for (int x = 0; x < image.width(); ++x) {
            for (int c = 0; c < 3; ++c) {
                image.at(x, y, c) = 200;
            }
        }
    }
    // A nadir camera 120 m above the ramp cell at x = 12 (ramp z = 40 there).
    // A nadir pose looks down: z_cam = -z_world, so R = diag(1, -1, -1).
    OrthoCamera camera;
    camera.calibration = Calibration::initial(CameraType::Frame, image.width(), image.height(), 500.0);
    camera.image = &image;
    const Eigen::Vector3d centre(12.0, 0.0, 120.0);
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    R(1, 1) = -1.0;
    R(2, 2) = -1.0;
    camera.R = R;
    camera.t = -R * centre;

    const OrthoTile tile = orthorectify(dem, nodata, grid, camera, 0, 0.1, /*crop=*/false);

    // The cell directly under the camera, on the steep ramp.
    const int ramp_col = static_cast<int>(std::floor((12.0 - grid.origin_x) / kCell));
    const int mid_row = kSize / 2;
    const std::size_t ramp_cell =
        static_cast<std::size_t>(mid_row) * static_cast<std::size_t>(kSize) +
        static_cast<std::size_t>(ramp_col);
    // A flat cell well to the west, seen at a good incidence.
    const int flat_col = static_cast<int>(std::floor((-10.0 - grid.origin_x) / kCell));
    const std::size_t flat_cell =
        static_cast<std::size_t>(mid_row) * static_cast<std::size_t>(kSize) +
        static_cast<std::size_t>(flat_col);

    std::printf("[Ortho.SteepSurface] ramp_valid=%d flat_valid=%d\n",
                tile.valid[ramp_cell] != 0 ? 1 : 0, tile.valid[flat_cell] != 0 ? 1 : 0);
    EXPECT_EQ(tile.valid[ramp_cell], 0)
        << "a cell on an ~84-degree ramp under a nadir camera is stretched by ~10x and "
           "must not be coloured";
    EXPECT_NE(tile.valid[flat_cell], 0) << "a flat cell at a good incidence must be coloured";
}

TEST(Ortho, SteepSurfaceSeenObliquelyAtGoodIncidenceIsColoured) {
    // The view-vs-vertical floor rejected a steep surface seen from an oblique
    // camera even when the surface faced that camera squarely (incidence near
    // 1, footprint unstretched). This cell is on the same ~84-degree ramp, but
    // a low camera to its west looks nearly along the slope normal: the view
    // ray is ~6 degrees above the horizontal (cos_view ~ 0.1, below the old
    // 0.17 floor) while the incidence against the ramp normal is ~0.99. Both
    // the rectifier and the colour-model projection must accept it.
    constexpr int kSize = 64;
    constexpr double kCell = 0.5;
    RasterGrid grid;
    grid.origin_x = -static_cast<double>(kSize) * kCell * 0.5;
    grid.origin_y = static_cast<double>(kSize) * kCell * 0.5;
    grid.pixel_size_x = kCell;
    grid.pixel_size_y = kCell;
    grid.width = kSize;
    grid.height = kSize;
    GeoRaster<float> dem;
    dem.grid = grid;
    dem.channels = 1;
    dem.data.assign(static_cast<std::size_t>(kSize) * kSize, 0.0F);
    for (int row = 0; row < kSize; ++row) {
        for (int col = 0; col < kSize; ++col) {
            const Eigen::Vector2d c = grid.pixel_center(col, row);
            if (c.x() >= 8.0) {
                dem.at(col, row) = static_cast<float>(10.0 * (c.x() - 8.0));
            }
        }
    }
    const float nodata = -9999.0F;
    Image image(480, 360, 3);
    for (int y = 0; y < image.height(); ++y) {
        for (int x = 0; x < image.width(); ++x) {
            for (int c = 0; c < 3; ++c) image.at(x, y, c) = 200;
        }
    }
    OrthoCamera camera;
    camera.calibration =
        Calibration::initial(CameraType::Frame, image.width(), image.height(), 500.0);
    camera.image = &image;
    const Eigen::Vector3d centre(-8.0, 0.0, 42.0);
    const Eigen::Vector3d look = Eigen::Vector3d(20.0, 0.0, -2.0).normalized();
    const Eigen::Vector3d x_cam =
        Eigen::Vector3d(-look.z(), 0.0, look.x()).normalized();
    const Eigen::Vector3d y_cam(0.0, -1.0, 0.0);
    Eigen::Matrix3d R;
    R.row(0) = x_cam;
    R.row(1) = y_cam;
    R.row(2) = look;
    camera.R = R;
    camera.t = -R * centre;

    const OrthoTile tile = orthorectify(dem, nodata, grid, camera, 0, 0.1, /*crop=*/false);
    const int ramp_col = static_cast<int>(std::floor((12.25 - grid.origin_x) / kCell));
    const int mid_row = kSize / 2;
    const std::size_t ramp_cell =
        static_cast<std::size_t>(mid_row) * static_cast<std::size_t>(kSize) +
        static_cast<std::size_t>(ramp_col);

    const Eigen::Vector2d xy = grid.pixel_center(ramp_col, mid_row);
    const double z = static_cast<double>(dem.at(ramp_col, mid_row));
    const Eigen::Vector3d dir =
        (centre - Eigen::Vector3d(xy.x(), xy.y(), z)).normalized();
    const Eigen::Vector3d normal = Eigen::Vector3d(-10.0, 0.0, 1.0).normalized();
    const double cos_view = std::clamp(dir.z(), 0.0, 1.0);
    const double cos_incidence = dir.dot(normal);
    std::printf("[Ortho.SteepSurfaceOblique] ramp_valid=%d cos_view=%.3f incidence=%.3f\n",
                tile.valid[ramp_cell] != 0 ? 1 : 0, cos_view, cos_incidence);
    ASSERT_LT(cos_view, 0.17) << "fixture must be below the old view-vs-vertical floor";
    ASSERT_GE(cos_incidence, 0.25) << "fixture must face the camera at a good incidence";
    EXPECT_NE(tile.valid[ramp_cell], 0)
        << "a steep surface seen squarely by an oblique camera must be coloured";

    ortho::SurfaceSample sample;
    ortho::OrthoSurfaceRange range;
    range.lowest = 0.0;
    range.highest = 80.0;
    const bool seen = ortho::project_surface_point(
        dem, nodata, camera, 0.1, Eigen::Vector3d(xy.x(), xy.y(), z), range, sample);
    EXPECT_TRUE(seen)
        << "the colour-model projection must admit the same steep, well-faced cell";
}

TEST(Ortho, FlatSurfaceAcceptsExactlyTheOldTwoRuleMask) {
    // On a flat DEM the normal is vertical, so the surface-incidence test is
    // cos_view >= 0.25, and the old code additionally required cos_view >= 0.17:
    // the conjunction is cos_view >= 0.25, the new rule is exactly the same set.
    // This masks the fixture's cells against that rule, including cells inside
    // the image with cos_view below 0.17 and in [0.17, 0.25), and checks the
    // coloured mask and score byte-for-byte against it.
    constexpr int kSize = 64;
    constexpr double kCell = 4.0;
    RasterGrid grid;
    grid.origin_x = -static_cast<double>(kSize) * kCell * 0.5;
    grid.origin_y = static_cast<double>(kSize) * kCell * 0.5;
    grid.pixel_size_x = kCell;
    grid.pixel_size_y = kCell;
    grid.width = kSize;
    grid.height = kSize;
    GeoRaster<float> dem;
    dem.grid = grid;
    dem.channels = 1;
    dem.data.assign(static_cast<std::size_t>(kSize) * kSize, 0.0F);
    const float nodata = -9999.0F;
    Image image(480, 360, 3);
    for (int y = 0; y < image.height(); ++y) {
        for (int x = 0; x < image.width(); ++x) {
            for (int c = 0; c < 3; ++c) image.at(x, y, c) = 200;
        }
    }
    OrthoCamera camera;
    camera.calibration =
        Calibration::initial(CameraType::Frame, image.width(), image.height(), 50.0);
    camera.image = &image;
    const Eigen::Vector3d centre(0.0, 0.0, 20.0);
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    R(1, 1) = -1.0;
    R(2, 2) = -1.0;
    camera.R = R;
    camera.t = -R * centre;

    const OrthoTile tile = orthorectify(dem, nodata, grid, camera, 0, 0.1, /*crop=*/false);
    std::size_t below_floor = 0;
    std::size_t between = 0;
    std::size_t mismatched = 0;
    for (int row = 0; row < kSize; ++row) {
        for (int col = 0; col < kSize; ++col) {
            const Eigen::Vector2d c = grid.pixel_center(col, row);
            const Eigen::Vector3d p(c.x(), c.y(), 0.0);
            const Eigen::Vector3d p_cam = camera.R * p + camera.t;
            Eigen::Vector2d px;
            const bool projected = camera.calibration.try_project(p_cam, &px);
            const bool inside = projected && px.x() >= 0.0 && px.x() <= image.width() &&
                                px.y() >= 0.0 && px.y() <= image.height();
            const Eigen::Vector3d dir = (centre - p).normalized();
            const double cos_view = std::clamp(dir.z(), 0.0, 1.0);
            if (inside && cos_view < 0.17) ++below_floor;
            if (inside && cos_view >= 0.17 && cos_view < 0.25) ++between;
            // Old acceptance: inside the image, view-vs-vertical floor AND
            // incidence against the (vertical) normal.
            const bool old_valid = inside && cos_view >= 0.17 && cos_view >= 0.25;
            const bool got = tile_valid_at(tile, col, row);
            if (got != old_valid) ++mismatched;
            if (got) {
                const double taper_span = 0.1 * std::min(image.width(), image.height());
                const double edge = std::min(std::min(px.x(), image.width() - px.x()),
                                             std::min(px.y(), image.height() - px.y()));
                const double taper = std::clamp(edge / taper_span, 0.0, 1.0);
                const float expected =
                    static_cast<float>(std::max(1e-6, cos_view * taper));
                const std::size_t at = tile.index(col, row);
                if (tile.score[at] != expected) ++mismatched;
            }
        }
    }
    std::printf("[Ortho.FlatMask] cells below old floor inside image=%zu, [0.17,0.25)=%zu, "
                "mismatched=%zu\n",
                below_floor, between, mismatched);
    ASSERT_GT(below_floor, 0u) << "fixture must contain cells the removed floor rejected";
    ASSERT_GT(between, 0u) << "fixture must contain cells the incidence rule rejects";
    EXPECT_EQ(mismatched, 0u) << "a flat surface must keep the old accepted cells and scores";
}

// -- 2d. the ortho is not produced over interpolated/extrapolated DEM ---------

TEST(Ortho, ExtrapolatedMarginIsNodata) {
    // A DEM built with interpolation "enabled" fills the holes inside the
    // cameras' footprints; at the block edge those filled cells are a near-flat
    // extrapolation, not a measurement. The ortho must not be produced over them
    // (the wavy, unsupported border). The DEM records which cells were measured
    // (support = 1) and which were filled (support = 0); a cell with support 0 is
    // left invalid unless the DEM was built with extrapolation enabled.
    //
    // The old code had no support concept: every finite DEM cell was coloured,
    // so the filled margin was rectified onto and came out as the unsupported
    // border.
    constexpr int kSize = 64;
    constexpr double kCell = 0.5;
    RasterGrid grid;
    grid.origin_x = -static_cast<double>(kSize) * kCell * 0.5;
    grid.origin_y = static_cast<double>(kSize) * kCell * 0.5;
    grid.pixel_size_x = kCell;
    grid.pixel_size_y = kCell;
    grid.width = kSize;
    grid.height = kSize;
    GeoRaster<float> dem;
    dem.grid = grid;
    dem.channels = 1;
    dem.data.assign(static_cast<std::size_t>(kSize) * kSize, 0.0F);
    const float nodata = -9999.0F;

    // Support: measured (1) inside |x| <= 8, filled (0) in the margin.
    std::vector<std::uint8_t> support(static_cast<std::size_t>(kSize) * kSize, 0U);
    for (int row = 0; row < kSize; ++row) {
        for (int col = 0; col < kSize; ++col) {
            const Eigen::Vector2d c = grid.pixel_center(col, row);
            if (std::abs(c.x()) <= 8.0) {
                support[static_cast<std::size_t>(row) * static_cast<std::size_t>(kSize) +
                        static_cast<std::size_t>(col)] = 1U;
            }
        }
    }

    Image image(480, 360, 3);
    for (int y = 0; y < image.height(); ++y) {
        for (int x = 0; x < image.width(); ++x) {
            for (int c = 0; c < 3; ++c) {
                image.at(x, y, c) = 200;
            }
        }
    }
    OrthoCamera camera;
    camera.calibration = Calibration::initial(CameraType::Frame, image.width(), image.height(), 500.0);
    camera.image = &image;
    const Eigen::Vector3d centre(0.0, 0.0, 60.0);
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    R(1, 1) = -1.0;
    R(2, 2) = -1.0;
    camera.R = R;
    camera.t = -R * centre;

    const int mid = kSize / 2;
    const int margin_col = static_cast<int>(std::floor((14.0 - grid.origin_x) / kCell));
    const std::size_t interior_cell =
        static_cast<std::size_t>(mid) * static_cast<std::size_t>(kSize) +
        static_cast<std::size_t>(mid);
    const std::size_t margin_cell =
        static_cast<std::size_t>(mid) * static_cast<std::size_t>(kSize) +
        static_cast<std::size_t>(margin_col);

    // Gated: the filled margin is nodata, the measured interior is coloured.
    ortho::OrthoSupport gated;
    gated.mask = &support;
    gated.allow_unsupported = false;
    const OrthoTile gated_tile =
        orthorectify(dem, nodata, grid, camera, 0, 0.1, /*crop=*/false, nullptr, nullptr, &gated);
    std::printf("[Ortho.ExtrapolatedMargin] gated interior=%d margin=%d\n",
                gated_tile.valid[interior_cell] != 0 ? 1 : 0,
                gated_tile.valid[margin_cell] != 0 ? 1 : 0);
    EXPECT_NE(gated_tile.valid[interior_cell], 0) << "a measured cell must be coloured";
    EXPECT_EQ(gated_tile.valid[margin_cell], 0)
        << "a filled (interpolated) DEM cell must not be rectified onto";

    // The DEM was built with extrapolation enabled: the user asked for the
    // surface to extend past the last measurement, so the margin is coloured.
    ortho::OrthoSupport extrapolated;
    extrapolated.mask = &support;
    extrapolated.allow_unsupported = true;
    const OrthoTile extrapolated_tile = orthorectify(dem, nodata, grid, camera, 0, 0.1,
                                                     /*crop=*/false, nullptr, nullptr,
                                                     &extrapolated);
    EXPECT_NE(extrapolated_tile.valid[margin_cell], 0)
        << "an extrapolated DEM's filled margin is coloured (the user asked for it)";
}

// -- 3. seamlines ------------------------------------------------------------

/// Rectify every camera onto the grid (the expensive shared step).
std::vector<OrthoTile> rectify_all(const Scene& scene, double tolerance) {
    std::vector<OrthoTile> tiles;
    tiles.reserve(scene.cameras.size());
    for (std::size_t i = 0; i < scene.cameras.size(); ++i) {
        tiles.push_back(orthorectify(scene.dem, scene.nodata, scene.grid, scene.cameras[i],
                                     static_cast<int>(i), tolerance));
    }
    return tiles;
}

TEST(Seam, LabelsCoverInterior) {
    const Scene scene = make_scene();
    const std::vector<OrthoTile> tiles = rectify_all(scene, 0.25);
    const SeamOptions options;
    const std::vector<std::int32_t> labels =
        assign_seams(scene.grid.width, scene.grid.height, tiles, options);

    int interior_labelled = 0;
    int interior_covered = 0;
    int interior_total = 0;
    for (int row = 0; row < scene.grid.height; ++row) {
        for (int col = 0; col < scene.grid.width; ++col) {
            if (!interior(scene.grid, col, row)) {
                continue;
            }
            ++interior_total;
            bool covered = false;
            for (const OrthoTile& tile : tiles) {
                if (tile_valid_at(tile, col, row)) {
                    covered = true;
                    break;
                }
            }
            if (covered) {
                ++interior_covered;
                const std::size_t cell =
                    static_cast<std::size_t>(row) *
                        static_cast<std::size_t>(scene.grid.width) +
                    static_cast<std::size_t>(col);
                if (labels[cell] >= 0) {
                    ++interior_labelled;
                }
            }
        }
    }

    // The argmax-only labelling is `iterations = 0` (no smoothing at all).
    SeamOptions initial_options = options;
    initial_options.iterations = 0;
    const std::vector<std::int32_t> initial =
        assign_seams(scene.grid.width, scene.grid.height, tiles, initial_options);
    const double initial_energy = energy(scene.grid.width, scene.grid.height, tiles, initial, options);
    const double final_energy = energy(scene.grid.width, scene.grid.height, tiles, labels, options);
    std::printf("[Seam.LabelsCoverInterior] labelled=%d covered=%d/%d energy argmax=%.3f icm=%.3f\n",
                interior_labelled, interior_covered, interior_total, initial_energy, final_energy);
    // Every interior cell some camera sees is labelled; cells no camera covers
    // (grazing/occluded edges) and the four fixture corner gaps stay -1.
    EXPECT_EQ(interior_labelled, interior_covered);
    EXPECT_GT(interior_labelled, interior_total * 99 / 100);
    // The multi-scale optimisation lowers the energy well below the argmax
    // labelling it starts from (the seam/data balance moved the optimum away).
    EXPECT_LT(final_energy, 0.9 * initial_energy);

    // Determinism across thread counts.
#ifdef _OPENMP
    std::vector<std::int32_t> single;
    std::vector<std::int32_t> quad;
    omp_set_num_threads(1);
    single = assign_seams(scene.grid.width, scene.grid.height, tiles, options);
    omp_set_num_threads(4);
    quad = assign_seams(scene.grid.width, scene.grid.height, tiles, options);
    EXPECT_EQ(single, quad);
    EXPECT_EQ(single, labels);
#endif
}

/// Brute-force check that the optimiser never returns a labelling worse than the
/// best found by exhaustive search, on a small grid with a few labels.
TEST(Seam, OptimumOnSmallGrid) {
    std::vector<OrthoTile> tiles(3);
    constexpr int kWidth = 4;
    constexpr int kHeight = 3;  // 12 cells: 3^12 exhaustive combinations
    const std::size_t cells = static_cast<std::size_t>(kWidth) * kHeight;
    // Deterministic synthetic scores/colours: two views overlap, one is best on
    // the left, another on the right, with a disagreement band between them.
    std::uint32_t state = 12345u;
    auto next = [&state]() {
        state = state * 1664525u + 1013904223u;
        return static_cast<int>((state >> 16) & 0xFF);
    };
    for (OrthoTile& tile : tiles) {
        tile.x0 = 0;
        tile.y0 = 0;
        tile.width = kWidth;
        tile.height = kHeight;
        tile.rgb.assign(cells * 3, 0);
        tile.valid.assign(cells, 0);
        tile.score.assign(cells, 0.0F);
    }
    for (int row = 0; row < kHeight; ++row) {
        for (int col = 0; col < kWidth; ++col) {
            const std::size_t cell =
                static_cast<std::size_t>(row) * static_cast<std::size_t>(kWidth) +
                static_cast<std::size_t>(col);
            for (std::size_t t = 0; t < tiles.size(); ++t) {
                const bool valid = !(t == 2 && col < 1) && !(t == 0 && col > 2);
                if (!valid) {
                    continue;
                }
                tiles[t].valid[cell] = 1;
                tiles[t].score[cell] = static_cast<float>(
                    0.2 + 0.7 * (static_cast<double>(t == 1 && col > 1 ? 1 : 0)) +
                    0.001 * static_cast<double>(next()));
                for (int c = 0; c < 3; ++c) {
                    // Tile 0 and tile 2 disagree strongly in a vertical band.
                    int value = next();
                    if (t == 2) {
                        value = std::clamp(value + (col >= 1 && col <= 2 ? 90 : 0), 0, 255);
                    }
                    tiles[t].rgb[cell * 3 + static_cast<std::size_t>(c)] =
                        static_cast<std::uint8_t>(value);
                }
            }
        }
    }

    const SeamOptions options;
    const std::vector<std::int32_t> labels =
        assign_seams(kWidth, kHeight, tiles, options);
    const double got = energy(kWidth, kHeight, tiles, labels, options);

    // Exhaustive: every coverable cell takes one of the covering labels.
    std::vector<int> choices(cells, 0);
    for (std::size_t cell = 0; cell < cells; ++cell) {
        for (std::size_t t = 0; t < tiles.size(); ++t) {
            choices[cell] += tile_valid_cell(tiles[t], cell, kWidth) ? 1 : 0;
        }
    }
    std::vector<std::int32_t> current(cells, -1);
    std::vector<std::int32_t> best = labels;
    double best_energy = std::numeric_limits<double>::infinity();
    const std::size_t total = [&]() {
        std::size_t combinations = 1;
        for (std::size_t cell = 0; cell < cells; ++cell) {
            combinations *= static_cast<std::size_t>(std::max(1, choices[cell]));
        }
        return combinations;
    }();
    for (std::size_t code = 0; code < total; ++code) {
        std::size_t rest = code;
        for (std::size_t cell = 0; cell < cells; ++cell) {
            const int n = std::max(1, choices[cell]);
            const int pick = static_cast<int>(rest % static_cast<std::size_t>(n));
            rest /= static_cast<std::size_t>(n);
            int seen = 0;
            current[cell] = -1;
            for (std::size_t t = 0; t < tiles.size(); ++t) {
                if (!tile_valid_cell(tiles[t], cell, kWidth)) {
                    continue;
                }
                if (seen == pick) {
                    current[cell] = static_cast<int>(t);
                }
                ++seen;
            }
        }
        const double e = energy(kWidth, kHeight, tiles, current, options);
        if (e < best_energy) {
            best_energy = e;
            best = current;
        }
    }
    std::printf("[Seam.OptimumOnSmallGrid] exhaustive=%.4f optimiser=%.4f (n=%zu)\n",
                best_energy, got, total);
    EXPECT_LE(got, best_energy + 1e-6);

    // A second landscape: strong smoothness and a data term that actually
    // competes, to exercise the balance rather than pure seam minimisation.
    SeamOptions balanced;
    balanced.data_weight = 1.0;
    balanced.smoothness = 0.5;
    balanced.seam_weight = 1.0;
    const std::vector<std::int32_t> labels2 =
        assign_seams(kWidth, kHeight, tiles, balanced);
    const double got2 = energy(kWidth, kHeight, tiles, labels2, balanced);
    double best2 = std::numeric_limits<double>::infinity();
    for (std::size_t code = 0; code < total; ++code) {
        std::size_t rest = code;
        for (std::size_t cell = 0; cell < cells; ++cell) {
            const int n = std::max(1, choices[cell]);
            const int pick = static_cast<int>(rest % static_cast<std::size_t>(n));
            rest /= static_cast<std::size_t>(n);
            int seen = 0;
            current[cell] = -1;
            for (std::size_t t = 0; t < tiles.size(); ++t) {
                if (!tile_valid_cell(tiles[t], cell, kWidth)) {
                    continue;
                }
                if (seen == pick) {
                    current[cell] = static_cast<int>(t);
                }
                ++seen;
            }
        }
        best2 = std::min(best2, energy(kWidth, kHeight, tiles, current, balanced));
    }
    std::printf("[Seam.OptimumOnSmallGrid] balanced exhaustive=%.4f optimiser=%.4f\n", best2,
                got2);
    EXPECT_LE(got2, best2 + 1e-6);
}

// -- 3b. seam quality --------------------------------------------------------

/// The mean per-channel grey difference (over the 255 range) the two labelled
/// tiles show at `cell`, or 0 when either does not cover it.
double label_disagreement(const std::vector<OrthoTile>& tiles, int a, int b, std::size_t cell,
                          int width) {
    if (a < 0 || b < 0) {
        return 0.0;
    }
    const int col = static_cast<int>(cell % static_cast<std::size_t>(width));
    const int row = static_cast<int>(cell / static_cast<std::size_t>(width));
    const OrthoTile& ta = tiles[static_cast<std::size_t>(a)];
    const OrthoTile& tb = tiles[static_cast<std::size_t>(b)];
    if (!tile_valid_at(ta, col, row) || !tile_valid_at(tb, col, row)) {
        return 0.0;
    }
    std::uint8_t ca[3];
    std::uint8_t cb[3];
    tile_rgb_cell(ta, cell, width, ca);
    tile_rgb_cell(tb, cell, width, cb);
    double sum = 0.0;
    for (int c = 0; c < 3; ++c) {
        sum += std::abs(static_cast<int>(ca[c]) - static_cast<int>(cb[c]));
    }
    return sum / (3.0 * 255.0);
}

/// Seam-edge statistics of a labelling: how many label-change edges it has, how
/// many of those lie on a > 30-grey-level disagreement, and how many fall inside
/// the building footprint grown by `grow` metres.
struct SeamStats {
    int seams = 0;
    int disagreeing = 0;
    int in_building = 0;
};

SeamStats seam_stats(const Scene& scene, const std::vector<OrthoTile>& tiles,
                     const std::vector<std::int32_t>& labels, double grow) {
    SeamStats stats;
    const int w = scene.grid.width;
    const int h = scene.grid.height;
    for (int row = 0; row < h; ++row) {
        for (int col = 0; col < w; ++col) {
            const std::size_t cell = static_cast<std::size_t>(row) * static_cast<std::size_t>(w) +
                                     static_cast<std::size_t>(col);
            const int la = labels[cell];
            if (la < 0) {
                continue;
            }
            // Right and down neighbours, each unordered pair once.
            std::size_t pairs[2];
            int pair_count = 0;
            if (col + 1 < w) {
                pairs[pair_count++] = cell + 1;
            }
            if (row + 1 < h) {
                pairs[pair_count++] = cell + static_cast<std::size_t>(w);
            }
            for (int n = 0; n < pair_count; ++n) {
                const std::size_t q = pairs[n];
                const int lb = labels[q];
                if (lb < 0 || lb == la) {
                    continue;
                }
                ++stats.seams;
                const double d = 0.5 * (label_disagreement(tiles, la, lb, cell, w) +
                                        label_disagreement(tiles, la, lb, q, w));
                if (d * 255.0 > 30.0) {
                    ++stats.disagreeing;
                }
                // The edge lies inside the grown footprint only when BOTH ends
                // do; an edge straddling the boundary counts for neither.
                const Eigen::Vector2d p = scene.grid.pixel_center(col, row);
                const int qcol = col + (q == cell + 1 ? 1 : 0);
                const int qrow = row + (q == cell + 1 ? 0 : 1);
                const Eigen::Vector2d qc = scene.grid.pixel_center(qcol, qrow);
                auto within = [&](const Eigen::Vector2d& c) {
                    return c.x() >= aerial_fixture::kBuildX0 - grow &&
                           c.x() <= aerial_fixture::kBuildX1 + grow &&
                           c.y() >= aerial_fixture::kBuildY0 - grow &&
                           c.y() <= aerial_fixture::kBuildY1 + grow;
                };
                if (within(p) && within(qc)) {
                    ++stats.in_building;
                }
            }
        }
    }
    return stats;
}

TEST(Seam, DisagreementAvoidance) {
    const Scene scene = make_scene();
    const std::vector<OrthoTile> tiles = rectify_all(scene, 0.25);
    // The argmax-only labelling is iteration 0; the optimiser is the default.
    SeamOptions argmax_options;
    argmax_options.iterations = 0;
    const std::vector<std::int32_t> argmax =
        assign_seams(scene.grid.width, scene.grid.height, tiles, argmax_options);
    const std::vector<std::int32_t> optimised =
        assign_seams(scene.grid.width, scene.grid.height, tiles, SeamOptions{});

    const SeamStats a = seam_stats(scene, tiles, argmax, 0.0);
    const SeamStats o = seam_stats(scene, tiles, optimised, 0.0);
    const double argmax_fraction =
        a.seams == 0 ? 0.0 : static_cast<double>(a.disagreeing) / static_cast<double>(a.seams);
    const double optimised_fraction =
        o.seams == 0 ? 0.0 : static_cast<double>(o.disagreeing) / static_cast<double>(o.seams);
    std::printf("[Seam.DisagreementAvoidance] seam length argmax=%d optimised=%d; disagreeing "
                "fraction argmax=%.3f optimised=%.3f\n",
                a.seams, o.seams, argmax_fraction, optimised_fraction);
    EXPECT_GT(a.seams, 0);
    EXPECT_GT(o.seams, 0);
    EXPECT_LE(optimised_fraction, 0.5 * argmax_fraction + 1e-9);

    // Context for the building count (printed, not asserted): camera 5 does see
    // all 3072 roof cells, but it has the lowest score over most of the surround
    // and the highest only on the roof, so giving it the whole roof would replace
    // ~130 interior seam edges with ~224 roof-perimeter edges. The count below
    // is therefore the objective's genuine optimum here, not a stuck optimiser.
    int roof_cells = 0;
    std::vector<int> roof_covered(tiles.size(), 0);
    for (int row = 0; row < scene.grid.height; ++row) {
        for (int col = 0; col < scene.grid.width; ++col) {
            if (!in_building(scene.grid, col, row)) {
                continue;
            }
            ++roof_cells;
            const std::size_t cell =
                static_cast<std::size_t>(row) * static_cast<std::size_t>(scene.grid.width) +
                static_cast<std::size_t>(col);
            for (std::size_t t = 0; t < tiles.size(); ++t) {
                roof_covered[t] += tile_valid_cell(tiles[t], cell, scene.grid.width) ? 1 : 0;
            }
        }
    }
    const int best_roof = *std::max_element(roof_covered.begin(), roof_covered.end());
    std::printf("[Seam.DisagreementAvoidance] roof_cells=%d best_camera_covers=%d (%.0f%%)\n",
                roof_cells, best_roof,
                roof_cells == 0 ? 0.0
                                : 100.0 * static_cast<double>(best_roof) /
                                      static_cast<double>(roof_cells));
    EXPECT_GT(roof_cells, 0);

    // Same seam accounting restricted to the building footprint grown by 1 m.
    // The +1m box adds the edges that leave the strict footprint; the optimiser
    // reaches the floor, the argmax labelling sits near twice it.
    const SeamStats ab = seam_stats(scene, tiles, argmax, 1.0);
    const SeamStats ob = seam_stats(scene, tiles, optimised, 1.0);
    std::printf("[Seam.DisagreementAvoidance] building seams argmax=%d optimised=%d\n",
                ab.in_building, ob.in_building);
    EXPECT_GT(ab.in_building, 0);
    EXPECT_LE(3 * ob.in_building, 2 * ab.in_building);
    EXPECT_LE(ob.in_building, 135);
}

// -- 4. blending -------------------------------------------------------------

TEST(Blend, ModesMatchTruth) {
    const Scene scene = make_scene();
    const std::vector<OrthoTile> tiles = rectify_all(scene, 0.25);
    const std::vector<std::int32_t> labels =
        assign_seams(scene.grid.width, scene.grid.height, tiles, SeamOptions{});

    const struct {
        Blending mode;
        const char* name;
    } cases[] = {
        {Blending::Disabled, "Disabled"},
        {Blending::Average, "Average"},
        {Blending::Mosaic, "Mosaic"},
    };
    for (const auto& kase : cases) {
        const ortho::OrthoMosaic mosaic =
            ortho::blend(scene.grid.width, scene.grid.height, tiles, labels, kase.mode);
        const double error = mean_abs_diff(scene.truth, mosaic.rgb, mosaic.valid, scene.grid, true);
        std::printf("[Blend.ModesMatchTruth] %s mean_abs_diff=%.3f\n", kase.name, error);
        EXPECT_LT(error, 14.0);
    }
}

TEST(Blend, MosaicSeamsAreLessVisible) {
    Scene scene = make_scene();
    const std::vector<OrthoTile> tiles = rectify_all(scene, 0.25);
    const std::vector<std::int32_t> labels =
        assign_seams(scene.grid.width, scene.grid.height, tiles, SeamOptions{});

    const ortho::OrthoMosaic disabled =
        ortho::blend(scene.grid.width, scene.grid.height, tiles, labels, Blending::Disabled);
    const ortho::OrthoMosaic mosaic =
        ortho::blend(scene.grid.width, scene.grid.height, tiles, labels, Blending::Mosaic);
    const double disabled_jump = seam_jump(disabled);
    const double mosaic_jump = seam_jump(mosaic);
    std::printf("[Blend.MosaicSeamsAreLessVisible] jump disabled=%.3f mosaic=%.3f\n",
                disabled_jump, mosaic_jump);
    EXPECT_LT(mosaic_jump, disabled_jump);

    // Darken one tile by 30% and require the multiband blend to hide the seam at
    // least 1.5x better than the copy.
    std::vector<OrthoTile> darkened = tiles;
    for (std::size_t t = 0; t < darkened.size(); ++t) {
        if (t != 6) {
            continue;
        }
        for (std::uint8_t& value : darkened[t].rgb) {
            value = static_cast<std::uint8_t>(std::lround(0.7 * static_cast<double>(value)));
        }
    }
    const ortho::OrthoMosaic dark_disabled =
        ortho::blend(scene.grid.width, scene.grid.height, darkened, labels, Blending::Disabled);
    const ortho::OrthoMosaic dark_mosaic =
        ortho::blend(scene.grid.width, scene.grid.height, darkened, labels, Blending::Mosaic);
    const double dark_disabled_jump = seam_jump(dark_disabled);
    const double dark_mosaic_jump = seam_jump(dark_mosaic);
    std::printf("[Blend.MosaicSeamsAreLessVisible] dark jump disabled=%.3f mosaic=%.3f ratio=%.2f\n",
                dark_disabled_jump, dark_mosaic_jump,
                dark_mosaic_jump > 0.0 ? dark_disabled_jump / dark_mosaic_jump : 0.0);
    EXPECT_GT(dark_disabled_jump, 1.5 * dark_mosaic_jump);
}

TEST(Seam, BlendRoundTrip) {
    // Sanity: blend(Disabled) equals the labelled tile's colour.
    Scene scene = make_scene();
    const std::vector<OrthoTile> tiles = rectify_all(scene, 0.25);
    const std::vector<std::int32_t> labels =
        assign_seams(scene.grid.width, scene.grid.height, tiles, SeamOptions{});
    const ortho::OrthoMosaic copy = copy_labels(scene.grid.width, scene.grid.height, tiles, labels);
    const ortho::OrthoMosaic disabled =
        ortho::blend(scene.grid.width, scene.grid.height, tiles, labels, Blending::Disabled);
    EXPECT_EQ(copy.rgb, disabled.rgb);
    EXPECT_EQ(copy.valid, disabled.valid);
    EXPECT_EQ(ortho::to_string(ortho::parse_blending("mosaic")), std::string("mosaic"));
    EXPECT_EQ(ortho::to_string(ortho::parse_blending("average")), std::string("average"));
    EXPECT_EQ(ortho::to_string(ortho::parse_blending("disabled")), std::string("disabled"));
    EXPECT_THROW(ortho::parse_blending("nonsense"), ValueError);
}

// -- 5. timing ---------------------------------------------------------------

TEST(Blend, CroppedTilesWithEqualLabelsBlendByteIdentically) {
    // The label-first path rectifies each camera only over its own region (its
    // label region dilated by the blend's reach D) and then blends those
    // CROPPED tiles. With the labels held equal, the blend output must be
    // byte-identical to blending the FULL-window tiles: the multiband spline is
    // local up to its pyramid support, so a tile cropped to its label region
    // plus that reach carries every cell the blend reads.
    //
    // This is the seamlines/blend-level form of the contract. The task-level
    // form (a whole run) is covered by the block-wise tests; here the tiles and
    // labels are fixed so the ONLY difference is the crop.
    const Scene scene = make_scene();
    const std::vector<OrthoTile> full = rectify_all(scene, 0.25);
    const int w = scene.grid.width;
    const int h = scene.grid.height;
    const std::vector<std::int32_t> labels = assign_seams(w, h, full, SeamOptions{});

    // The blend depth the task uses for this grid, and the reach D the
    // label-first path dilates by: 2 * support + 16 + 2 * stride (stride 4).
    const int levels = ortho::pyramid_level_count(w, h);
    const int dilation = 2 * ortho::pyramid_support_cells(levels) + 16 + 2 * 4;

    // Crop each tile to the bounding box of the cells it is labelled on, grown
    // by `dilation` and clamped to the grid. A tile labelled nowhere is dropped
    // to an empty tile (the label-first path does not rectify it at all).
    std::vector<OrthoTile> cropped(full.size());
    for (std::size_t t = 0; t < full.size(); ++t) {
        int min_col = w;
        int min_row = h;
        int max_col = -1;
        int max_row = -1;
        for (int row = 0; row < h; ++row) {
            for (int col = 0; col < w; ++col) {
                const std::size_t cell = static_cast<std::size_t>(row) *
                                             static_cast<std::size_t>(w) +
                                         static_cast<std::size_t>(col);
                if (labels[cell] != static_cast<std::int32_t>(t)) {
                    continue;
                }
                min_col = std::min(min_col, col);
                max_col = std::max(max_col, col);
                min_row = std::min(min_row, row);
                max_row = std::max(max_row, row);
            }
        }
        OrthoTile& out = cropped[t];
        out.camera = full[t].camera;
        if (max_col < min_col || max_row < min_row) {
            continue;  // labelled nowhere: empty tile
        }
        const int x0 = std::max(0, min_col - dilation);
        const int y0 = std::max(0, min_row - dilation);
        const int x1 = std::min(w, max_col + dilation + 1);
        const int y1 = std::min(h, max_row + dilation + 1);
        out.x0 = x0;
        out.y0 = y0;
        out.width = x1 - x0;
        out.height = y1 - y0;
        out.rgb.assign(static_cast<std::size_t>(out.width) *
                           static_cast<std::size_t>(out.height) * 3U,
                       0);
        out.valid.assign(static_cast<std::size_t>(out.width) *
                             static_cast<std::size_t>(out.height),
                         0);
        out.score.assign(static_cast<std::size_t>(out.width) *
                             static_cast<std::size_t>(out.height),
                         0.0F);
        // Copy the full tile's cells that fall inside the crop box.
        for (int row = y0; row < y1; ++row) {
            for (int col = x0; col < x1; ++col) {
                if (!tile_valid_at(full[t], col, row)) {
                    continue;
                }
                const std::size_t src = full[t].index(col, row);
                const std::size_t dst = out.index(col, row);
                for (int c = 0; c < 3; ++c) {
                    out.rgb[dst * 3 + static_cast<std::size_t>(c)] =
                        full[t].rgb[src * 3 + static_cast<std::size_t>(c)];
                }
                out.valid[dst] = 1;
                out.score[dst] = full[t].score[src];
            }
        }
    }

    const ortho::OrthoMosaic full_mosaic = ortho::blend(w, h, full, labels, Blending::Mosaic);
    const ortho::OrthoMosaic crop_mosaic = ortho::blend(w, h, cropped, labels, Blending::Mosaic);

    std::size_t differing = 0;
    std::size_t covered = 0;
    for (std::size_t cell = 0; cell < labels.size(); ++cell) {
        if (full_mosaic.valid[cell] != 0) {
            ++covered;
        }
        if (full_mosaic.valid[cell] != crop_mosaic.valid[cell]) {
            ++differing;
            continue;
        }
        if (full_mosaic.valid[cell] == 0) {
            continue;
        }
        for (int c = 0; c < 3; ++c) {
            if (full_mosaic.rgb[cell * 3 + static_cast<std::size_t>(c)] !=
                crop_mosaic.rgb[cell * 3 + static_cast<std::size_t>(c)]) {
                ++differing;
                break;
            }
        }
    }
    std::printf("[Blend.CroppedEqualLabels] covered=%zu differing=%zu\n", covered, differing);
    ASSERT_GT(covered, 1000U);
    EXPECT_EQ(differing, 0U)
        << "a tile cropped to its label region plus the blend's reach must blend "
           "byte-identically to the full-window tile";
}

TEST(Ortho, FullPipelineTiming) {
    const Scene scene = make_scene();
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<OrthoTile> tiles = rectify_all(scene, 0.25);
    const std::vector<std::int32_t> labels =
        assign_seams(scene.grid.width, scene.grid.height, tiles, SeamOptions{});
    const ortho::OrthoMosaic mosaic =
        ortho::blend(scene.grid.width, scene.grid.height, tiles, labels, Blending::Mosaic);
    const auto t1 = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(t1 - t0).count();
    std::printf("[Ortho.FullPipelineTiming] 12-camera 480x360 rectify+seams+blend %.3f s\n",
                seconds);
    EXPECT_FALSE(mosaic.rgb.empty());
    // Wall-clock budget, and therefore hardware-dependent: 5 s was tuned on the
    // M1 development machine. A 4-core x86 build machine takes ~10 s for the same
    // work. The bound only catches an algorithmic regression (the pipeline is
    // seconds, not minutes), so it is scaled for slower hosts rather than acting
    // as a performance target.
    if (test::perf_asserts_enabled()) {
        EXPECT_LT(seconds, 30.0);
    }
}

// -- 6a. a window on the global grid reproduces it bit for bit ----------------

TEST(Ortho, WindowGridReproducesTheWholeGridTiles) {
    // A block is a WINDOW on the output grid. Rectifying a camera into a window
    // must give exactly the whole grid's samples for the cells it holds: same
    // cell centres (the parent lattice, not the window's own origin), same crop
    // but clipped to the window. This is what makes a blocked ortho identical to
    // an unblocked one where the blocking cannot legitimately change anything.
    const Scene scene = make_scene();
    const std::vector<OrthoTile> whole = rectify_all(scene, 0.25);
    const int w = scene.grid.width;
    const int h = scene.grid.height;
    constexpr int kMargin = 40;
    constexpr int kBlock = 120;
    // A window in the middle of the grid, not touching its border.
    const int wx0 = 100;
    const int wy0 = 80;
    RasterGrid window;
    window.origin_x = scene.grid.origin_x + static_cast<double>(wx0) * scene.grid.pixel_size_x;
    window.origin_y = scene.grid.origin_y - static_cast<double>(wy0) * scene.grid.pixel_size_y;
    window.pixel_size_x = scene.grid.pixel_size_x;
    window.pixel_size_y = scene.grid.pixel_size_y;
    window.width = kBlock + 2 * kMargin;
    window.height = kBlock + 2 * kMargin;

    ortho::OrthoSurfaceRange range;
    range.lowest = 1e30;
    range.highest = -1e30;
    for (const float v : scene.dem.data) {
        range.lowest = std::min(range.lowest, static_cast<double>(v));
        range.highest = std::max(range.highest, static_cast<double>(v));
    }
    ortho::OrthoCellLattice lattice;
    lattice.origin_x = scene.grid.origin_x;
    lattice.origin_y = scene.grid.origin_y;
    lattice.col_offset = wx0;
    lattice.row_offset = wy0;

    std::size_t checked = 0;
    std::size_t differing = 0;
    for (std::size_t t = 0; t < scene.cameras.size(); ++t) {
        const OrthoTile in_window = orthorectify(
            scene.dem, scene.nodata, window, scene.cameras[t], static_cast<int>(t), 0.25, true,
            &range, &lattice);
        const OrthoTile& reference = whole[t];
        for (int row = wy0; row < wy0 + window.height && row < h; ++row) {
            for (int col = wx0; col < wx0 + window.width && col < w; ++col) {
                // The window's tiles are addressed in WINDOW cells, so the crop
                // box it reports is relative to (wx0, wy0).
                const int wcol = col - wx0;
                const int wrow = row - wy0;
                const bool in_ref = reference.contains(col, row);
                const bool in_win = in_window.contains(wcol, wrow);
                if (!in_ref || !in_win) {
                    continue;  // crop edges differ; only shared cells are compared
                }
                ++checked;
                const std::size_t a = reference.index(col, row);
                const std::size_t b = in_window.index(wcol, wrow);
                if (reference.valid[a] != in_window.valid[b] ||
                    reference.score[a] != in_window.score[b] || reference.rgb[a * 3] != in_window.rgb[b * 3] ||
                    reference.rgb[a * 3 + 1] != in_window.rgb[b * 3 + 1] ||
                    reference.rgb[a * 3 + 2] != in_window.rgb[b * 3 + 2]) {
                    ++differing;
                }
            }
        }
    }
    std::printf("[Ortho.WindowGrid] shared cells=%zu differing=%zu\n", checked, differing);
    EXPECT_GT(checked, 100000U);
    EXPECT_EQ(differing, 0U) << "a window must reproduce the whole grid's samples exactly";
}

// -- 6. pinned labels (block-wise seam continuity) ----------------------------

TEST(Seam, PinnedLabelsAreHonouredAndUnpinnedCellsStillOptimise) {
    // The block-wise caller pins the margin a previous block already decided.
    // The optimiser must keep every pinned label that a tile covers, and must
    // still improve the free cells (the pin is a constraint, not a freeze).
    const Scene scene = make_scene();
    const std::vector<OrthoTile> tiles = rectify_all(scene, 0.25);
    const int w = scene.grid.width;
    const int h = scene.grid.height;
    const SeamOptions options;
    const std::vector<std::int32_t> free = assign_seams(w, h, tiles, options);

    // Pin the left half of the grid to whatever the free labelling chose there
    // (a stand-in for "a block to the left already decided this").
    std::vector<std::int32_t> pinned_labels = free;
    std::vector<std::uint8_t> pinned(free.size(), 0);
    for (int row = 0; row < h; ++row) {
        for (int col = 0; col < w / 2; ++col) {
            const std::size_t cell = static_cast<std::size_t>(row) * static_cast<std::size_t>(w) +
                                     static_cast<std::size_t>(col);
            if (free[cell] >= 0) {
                pinned[cell] = 1;
            }
        }
    }
    const std::vector<std::int32_t> constrained =
        assign_seams(w, h, tiles, options, &pinned_labels, &pinned);

    std::size_t checked = 0;
    std::size_t kept = 0;
    for (std::size_t cell = 0; cell < free.size(); ++cell) {
        if (pinned[cell] == 0) {
            continue;
        }
        ++checked;
        kept += constrained[cell] == pinned_labels[cell] ? 1U : 0U;
    }
    std::printf("[Seam.Pinned] pinned=%zu kept=%zu\n", checked, kept);
    EXPECT_GT(checked, static_cast<std::size_t>(w) * static_cast<std::size_t>(h) / 4);
    EXPECT_EQ(kept, checked) << "a pinned label must survive the optimisation";

    // The free half must still be a valid labelling, and its own labels must be
    // the ones the optimiser chose (not a copy of the pin).
    std::size_t free_changed = 0;
    for (std::size_t cell = 0; cell < free.size(); ++cell) {
        if (pinned[cell] != 0) {
            continue;
        }
        const int col = static_cast<int>(cell % static_cast<std::size_t>(w));
        const int row = static_cast<int>(cell / static_cast<std::size_t>(w));
        bool covered = false;
        for (const OrthoTile& tile : tiles) {
            covered = covered || tile_valid_at(tile, col, row);
        }
        if (covered) {
            EXPECT_GE(constrained[cell], 0) << "an uncovered free cell was not labelled";
        }
        free_changed += constrained[cell] != free[cell] ? 1U : 0U;
    }
    std::printf("[Seam.Pinned] free cells changed by the constraint=%zu\n", free_changed);
}

TEST(Seam, PinnedLabelThatTheTileSetDoesNotCoverIsIgnored) {
    // A pinned label can name a camera this block does not hold (or that is
    // invalid there). The pin must be dropped rather than producing a label no
    // tile can render.
    std::vector<OrthoTile> tiles(2);
    constexpr int kWidth = 6;
    constexpr int kHeight = 4;
    for (int t = 0; t < 2; ++t) {
        OrthoTile& tile = tiles[static_cast<std::size_t>(t)];
        tile.camera = t;
        tile.x0 = t == 0 ? 0 : 3;
        tile.y0 = 0;
        tile.width = kWidth - 3;
        tile.height = kHeight;
        const std::size_t cells = static_cast<std::size_t>(tile.width) *
                                  static_cast<std::size_t>(tile.height);
        tile.rgb.assign(cells * 3, 128);
        tile.valid.assign(cells, 1);
        tile.score.assign(cells, 1.0F);
    }
    std::vector<std::int32_t> pinned_labels(static_cast<std::size_t>(kWidth) * kHeight, 0);
    std::vector<std::uint8_t> pinned(pinned_labels.size(), 0);
    // Pin the RIGHT half to tile 0, which does not cover it at all.
    for (int row = 0; row < kHeight; ++row) {
        for (int col = kWidth / 2; col < kWidth; ++col) {
            const std::size_t cell = static_cast<std::size_t>(row) * kWidth +
                                     static_cast<std::size_t>(col);
            pinned_labels[cell] = 0;
            pinned[cell] = 1;
        }
    }
    const std::vector<std::int32_t> labels =
        assign_seams(kWidth, kHeight, tiles, SeamOptions{}, &pinned_labels, &pinned);
    for (int row = 0; row < kHeight; ++row) {
        for (int col = kWidth / 2; col < kWidth; ++col) {
            const std::size_t cell = static_cast<std::size_t>(row) * kWidth +
                                     static_cast<std::size_t>(col);
            EXPECT_NE(labels[cell], 0) << "an uncovered pinned label was kept";
            EXPECT_EQ(labels[cell], 1) << "the covering tile was not chosen";
        }
    }
}

// -- 6b. no darkening at a validity boundary --------------------------------

TEST(Seam, RefineSeamsEqualsAssignSeamsFinePolishFromTheSameStart) {
    // refine_seams() is the second half of the label-first path: the coarse
    // level has already chosen the labels, and refine_seams() runs the SAME
    // full-resolution ICM polish assign_seams() finishes with. Given the same
    // starting labelling and options, the two must therefore produce the same
    // result -- refine_seams() is exactly assign_seams()'s fine-level polish,
    // with no coarse pyramid and no alpha-expansion.
    const Scene scene = make_scene();
    const std::vector<OrthoTile> tiles = rectify_all(scene, 0.25);
    const int w = scene.grid.width;
    const int h = scene.grid.height;

    // A fixed start: the plain per-cell argmax (iterations = 0). This is a
    // labelling assign_seams() itself would begin its fine polish from if it
    // had no coarse levels, so it is the honest common start.
    SeamOptions argmax_options;
    argmax_options.iterations = 0;
    const std::vector<std::int32_t> start = assign_seams(w, h, tiles, argmax_options);

    // assign_seams() with NO coarse levels: its fine polish runs from the
    // argmax start, which is exactly what refine_seams() does.
    SeamOptions fine_only;
    fine_only.coarse_levels = 0;
    const std::vector<std::int32_t> via_assign = assign_seams(w, h, tiles, fine_only);
    const std::vector<std::int32_t> via_refine = refine_seams(w, h, tiles, start, fine_only);

    std::size_t differing = 0;
    for (std::size_t cell = 0; cell < start.size(); ++cell) {
        differing += via_assign[cell] != via_refine[cell] ? 1U : 0U;
    }
    std::printf("[Seam.RefineEqualsAssign] differing=%zu of %zu\n", differing, start.size());
    EXPECT_EQ(differing, 0U)
        << "refine_seams() must equal assign_seams()'s fine polish from the same start";

    // And the polish must actually do something: the result differs from the
    // argmax start it began from (otherwise the equivalence above is vacuous).
    std::size_t moved = 0;
    for (std::size_t cell = 0; cell < start.size(); ++cell) {
        moved += via_refine[cell] != start[cell] ? 1U : 0U;
    }
    std::printf("[Seam.RefineEqualsAssign] moved from start=%zu\n", moved);
    EXPECT_GT(moved, 0U) << "the polish never changed a label: the test proves nothing";

    // Pins are honoured identically: pin the left half to the free labelling
    // and check both paths keep it.
    const std::vector<std::int32_t> free = assign_seams(w, h, tiles, SeamOptions{});
    std::vector<std::int32_t> pinned_labels = free;
    std::vector<std::uint8_t> pinned(free.size(), 0);
    for (int row = 0; row < h; ++row) {
        for (int col = 0; col < w / 2; ++col) {
            const std::size_t cell = static_cast<std::size_t>(row) * static_cast<std::size_t>(w) +
                                     static_cast<std::size_t>(col);
            if (free[cell] >= 0) {
                pinned[cell] = 1;
            }
        }
    }
    const std::vector<std::int32_t> assign_pinned =
        assign_seams(w, h, tiles, fine_only, &pinned_labels, &pinned);
    const std::vector<std::int32_t> refine_pinned =
        refine_seams(w, h, tiles, start, fine_only, &pinned_labels, &pinned);
    std::size_t pin_diff = 0;
    for (std::size_t cell = 0; cell < free.size(); ++cell) {
        pin_diff += assign_pinned[cell] != refine_pinned[cell] ? 1U : 0U;
    }
    std::printf("[Seam.RefineEqualsAssign] pinned differing=%zu\n", pin_diff);
    EXPECT_EQ(pin_diff, 0U) << "refine_seams() must honour pins exactly as assign_seams() does";
}

TEST(Blend, NoDarkeningAtAValidityBoundary) {
    // The reported "dark blurry smudge": a tile whose valid region ends inside
    // the grid, blended with mosaic. The multiband masks partition only the
    // COVERED cells, so near the boundary of the covered region
    // sum_t G_k(mask_t) = G_k(coverage) < 1, and the classic spline's collapse
    // (which divides by nothing) scales the low frequencies down by that deficit
    // -- a soft darkening that reaches INWARD from the boundary by the pyramid's
    // own support. The fix normalises each level by the coverage pyramid.
    //
    // Synthetic scene: two bright (200) tiles cover only a centred square of a
    // 256x256 grid, leaving an invalid margin on every side, and they overlap in
    // a band at the centre. Both are the SAME bright colour, so a correct blend
    // is a uniform 200 everywhere it is valid. The covered square's edges are
    // deliberately NOT aligned to the pyramid's block sizes (40 and 216 are not
    // multiples of 32), so a coarse-level block straddles each edge and the old
    // code darkened the valid cells just inside it by tens of grey levels.
    constexpr int kSize = 256;
    constexpr int kLo = 40;    // covered columns/rows are [kLo, kHi)
    constexpr int kHi = 216;
    constexpr int kOverlap = 32;  // overlap between the two tiles
    constexpr std::uint8_t kBright = 200;
    const std::size_t cells = static_cast<std::size_t>(kSize) * kSize;
    const int split = kSize / 2;

    std::vector<OrthoTile> tiles(2);
    for (OrthoTile& tile : tiles) {
        tile.x0 = 0;
        tile.y0 = 0;
        tile.width = kSize;
        tile.height = kSize;
        tile.rgb.assign(cells * 3, 0);
        tile.valid.assign(cells, 0);
        tile.score.assign(cells, 0.0F);
    }
    // Tile 0: columns [kLo, split + kOverlap). Tile 1: [split - kOverlap, kHi).
    // Both cover the full covered row band [kLo, kHi).
    for (int row = kLo; row < kHi; ++row) {
        for (int col = kLo; col < kHi; ++col) {
            const std::size_t cell =
                static_cast<std::size_t>(row) * static_cast<std::size_t>(kSize) +
                static_cast<std::size_t>(col);
            const bool in0 = col < split + kOverlap;
            const bool in1 = col >= split - kOverlap;
            if (in0) {
                tiles[0].valid[cell] = 1;
                tiles[0].score[cell] = 1.0F;
            }
            if (in1) {
                tiles[1].valid[cell] = 1;
                tiles[1].score[cell] = 1.0F;
            }
            for (int c = 0; c < 3; ++c) {
                tiles[0].rgb[cell * 3 + static_cast<std::size_t>(c)] = kBright;
                tiles[1].rgb[cell * 3 + static_cast<std::size_t>(c)] = kBright;
            }
        }
    }
    // Labels: left half to tile 0, right half to tile 1 (a straight seam).
    std::vector<std::int32_t> labels(cells, -1);
    for (int row = kLo; row < kHi; ++row) {
        for (int col = kLo; col < kHi; ++col) {
            labels[static_cast<std::size_t>(row) * static_cast<std::size_t>(kSize) +
                   static_cast<std::size_t>(col)] = col < split ? 0 : 1;
        }
    }

    const ortho::OrthoMosaic mosaic =
        ortho::blend(kSize, kSize, tiles, labels, Blending::Mosaic);

    // Every valid cell must be the bright value. The old code darkened a band
    // several tens of cells wide just inside the coverage boundary; the worst
    // valid cell is the sharpest statement of the bug.
    int worst = 255;
    int worst_col = -1;
    int worst_row = -1;
    std::size_t valid_cells = 0;
    for (int row = 0; row < kSize; ++row) {
        for (int col = 0; col < kSize; ++col) {
            const std::size_t cell =
                static_cast<std::size_t>(row) * static_cast<std::size_t>(kSize) +
                static_cast<std::size_t>(col);
            if (mosaic.valid[cell] == 0) {
                continue;
            }
            ++valid_cells;
            const int value = mosaic.rgb[cell * 3];
            if (value < worst) {
                worst = value;
                worst_col = col;
                worst_row = row;
            }
        }
    }
    std::printf("[Blend.NoDarkeningAtAValidityBoundary] valid=%zu worst=%d at (%d,%d)\n",
                valid_cells, worst, worst_col, worst_row);
    ASSERT_GT(valid_cells, 0U);
    // A uniform bright scene must come out essentially uniform. The old code
    // darkened the valid cells just inside the coverage boundary to ~150 (the
    // coarse-level coverage deficit); the fix reconstructs them to ~200. A few
    // grey levels of slack absorb the Laplacian's own rounding near the fill
    // drop, far below the ~50-level darkening the old code produced.
    EXPECT_GE(worst, static_cast<int>(kBright) - 10)
        << "the blend darkened a valid cell to " << worst << " (expected ~"
        << static_cast<int>(kBright) << ") at (" << worst_col << "," << worst_row
        << "): the multiband masks do not sum to 1 at a validity boundary";
}

// -- 7. pinned blend pyramid depth -------------------------------------------
TEST(Ortho, PinnedPyramidDepthEqualsTheWholeGridBlend) {
    // A block plan pins the mosaic pyramid depth to the whole grid's. Pinning it
    // explicitly must reproduce the default blend exactly, and the accessor must
    // agree with what blend() would have picked.
    const Scene scene = make_scene();
    const std::vector<OrthoTile> tiles = rectify_all(scene, 0.25);
    const std::vector<std::int32_t> labels =
        assign_seams(scene.grid.width, scene.grid.height, tiles, SeamOptions{});
    const int levels = ortho::pyramid_level_count(scene.grid.width, scene.grid.height);
    const ortho::OrthoMosaic automatic =
        ortho::blend(scene.grid.width, scene.grid.height, tiles, labels, Blending::Mosaic);
    const ortho::OrthoMosaic pinned = ortho::blend(scene.grid.width, scene.grid.height, tiles,
                                                   labels, Blending::Mosaic, levels);
    std::printf("[Ortho.PinnedPyramid] levels=%d\n", levels);
    EXPECT_GE(levels, 1);
    EXPECT_EQ(pinned.rgb, automatic.rgb);
    EXPECT_EQ(pinned.valid, automatic.valid);

    // A shallower pinned depth is a different operator and must be honoured (the
    // clamp only ever reduces the depth to what the grid supports).
    const ortho::OrthoMosaic shallow = ortho::blend(scene.grid.width, scene.grid.height, tiles,
                                                    labels, Blending::Mosaic, 1);
    EXPECT_NE(shallow.rgb, automatic.rgb);
}

// -- 8. the occlusion skip is byte-identical and cheaper ---------------------

/// A synthetic DEM with the features the skip must not break: a tall wall, a
/// spike, nodata holes and a slope. `cell` metres per cell, `size` x `size`.
GeoRaster<float> occlusion_test_dem(int size, double cell, float nodata) {
    RasterGrid grid;
    grid.origin_x = -static_cast<double>(size) * cell * 0.5;
    grid.origin_y = static_cast<double>(size) * cell * 0.5;
    grid.pixel_size_x = cell;
    grid.pixel_size_y = cell;
    grid.width = size;
    grid.height = size;
    GeoRaster<float> dem;
    dem.grid = grid;
    dem.channels = 1;
    dem.data.assign(static_cast<std::size_t>(size) * static_cast<std::size_t>(size), 0.0F);
    for (int row = 0; row < size; ++row) {
        for (int col = 0; col < size; ++col) {
            const Eigen::Vector2d c = grid.pixel_center(col, row);
            double h = 0.02 * c.x() + 0.01 * c.y();  // a gentle slope
            // A tall wall: a band of columns at a fixed x, 12 m high.
            if (c.x() > 2.0 && c.x() < 4.0) {
                h = 12.0;
            }
            // A single spike.
            if (col == size / 3 && row == size / 3) {
                h = 25.0;
            }
            // Nodata holes.
            if ((col / 7 + row / 5) % 11 == 0) {
                dem.at(col, row) = nodata;
                continue;
            }
            dem.at(col, row) = static_cast<float>(h);
        }
    }
    return dem;
}

/// A camera looking down at the grid centre from `height`, optionally tilted so
/// its optical axis aims at (aim_x, aim_y, 0).
OrthoCamera occlusion_test_camera(const Image& image, double height, double aim_x,
                                  double aim_y) {
    OrthoCamera camera;
    camera.calibration =
        Calibration::initial(CameraType::Frame, image.width(), image.height(), 500.0);
    camera.image = &image;
    const Eigen::Vector3d centre(0.0, 0.0, height);
    const Eigen::Vector3d look = Eigen::Vector3d(aim_x, aim_y, -height).normalized();
    // Build an orthonormal camera frame with z_cam = look.
    Eigen::Vector3d x_cam = Eigen::Vector3d::UnitZ().cross(look);
    if (x_cam.norm() < 1e-6) {
        x_cam = Eigen::Vector3d::UnitX();
    }
    x_cam.normalize();
    const Eigen::Vector3d y_cam = look.cross(x_cam).normalized();
    Eigen::Matrix3d R;
    R.row(0) = x_cam;
    R.row(1) = y_cam;
    R.row(2) = look;
    camera.R = R;
    camera.t = -R * centre;
    return camera;
}

TEST(Ortho, OcclusionSkipIsByteIdenticalAndCheaper) {
    constexpr int kSize = 96;
    constexpr double kCell = 0.5;
    const float nodata = -9999.0F;
    const GeoRaster<float> dem = occlusion_test_dem(kSize, kCell, nodata);
    const ortho::OcclusionMaxPyramid pyramid =
        ortho::build_occlusion_max_pyramid(dem, nodata);
    ASSERT_FALSE(pyramid.empty());

    Image image(480, 360, 3);
    for (int y = 0; y < image.height(); ++y) {
        for (int x = 0; x < image.width(); ++x) {
            for (int c = 0; c < 3; ++c) {
                image.at(x, y, c) = static_cast<std::uint8_t>((x * 7 + y * 3 + c * 11) % 256);
            }
        }
    }

    // Several camera positions: nadir, oblique in x, oblique in y, and a low
    // oblique that grazes the wall.
    const std::vector<std::array<double, 3>> poses = {
        {60.0, 0.0, 0.0}, {45.0, 20.0, 0.0}, {45.0, 0.0, 20.0}, {18.0, 30.0, 10.0}};
    std::uint64_t total_plain = 0;
    std::uint64_t total_skip = 0;
    for (const auto& pose : poses) {
        const OrthoCamera camera =
            occlusion_test_camera(image, pose[0], pose[1], pose[2]);
        ortho::reset_occlusion_sample_count();
        const OrthoTile plain = orthorectify(dem, nodata, dem.grid, camera, 0, 0.1,
                                             /*crop=*/false);
        total_plain += ortho::occlusion_sample_count();
        ortho::reset_occlusion_sample_count();
        const OrthoTile skip = orthorectify(dem, nodata, dem.grid, camera, 0, 0.1,
                                            /*crop=*/false, nullptr, nullptr, nullptr,
                                            &pyramid);
        total_skip += ortho::occlusion_sample_count();
        // Byte-identical: same valid mask, same score, same colour.
        ASSERT_EQ(plain.valid, skip.valid);
        ASSERT_EQ(plain.score, skip.score);
        ASSERT_EQ(plain.rgb, skip.rgb);
    }
    std::printf("[Ortho.OcclusionSkip] plain=%llu skip=%llu (%.1f%%)\n",
                static_cast<unsigned long long>(total_plain),
                static_cast<unsigned long long>(total_skip),
                total_plain > 0 ? 100.0 * static_cast<double>(total_skip) /
                                      static_cast<double>(total_plain)
                                : 0.0);
    ASSERT_GT(total_plain, 0U);
    // The skip must actually skip: far fewer evaluated samples on a scene with a
    // tall wall and a spike.
    EXPECT_LT(total_skip, total_plain);
    EXPECT_LT(static_cast<double>(total_skip), 0.75 * static_cast<double>(total_plain));
}

namespace {
/// Restores the rectifier's cell-test order when a test that changed it ends,
/// however it ends.
struct ScopedProjectOrder {
    explicit ScopedProjectOrder(bool project_first) {
        ortho::set_project_before_march_for_test(project_first);
    }
    ~ScopedProjectOrder() { ortho::set_project_before_march_for_test(true); }
};
}  // namespace

TEST(Ortho, ProjectionBeforeMarchIsByteIdenticalAndCheaper) {
    // A cell is coloured only when it is on the ground, inside the photograph,
    // unhidden, unoccluded and not stretched: independent conditions, so the order
    // of the tests cannot change a tile. Marching first (the old order) and
    // projecting first must give the same bytes, and projecting first must march
    // fewer rays: the DEM here extends past the photograph, so cells outside the
    // frame are rejected by the projection before any march.
    constexpr int kSize = 96;
    constexpr double kCell = 0.5;
    const float nodata = -9999.0F;
    const GeoRaster<float> dem = occlusion_test_dem(kSize, kCell, nodata);
    const ortho::OcclusionMaxPyramid pyramid = ortho::build_occlusion_max_pyramid(dem, nodata);
    Image image(480, 360, 3);
    for (int y = 0; y < image.height(); ++y) {
        for (int x = 0; x < image.width(); ++x) {
            for (int c = 0; c < 3; ++c) {
                image.at(x, y, c) = static_cast<std::uint8_t>((x * 7 + y * 3 + c * 11) % 256);
            }
        }
    }
    const std::vector<std::array<double, 3>> poses = {
        {60.0, 0.0, 0.0}, {45.0, 20.0, 0.0}, {45.0, 0.0, 20.0}, {18.0, 30.0, 10.0}};
    std::uint64_t marched_projecting_first = 0;
    std::uint64_t marched_marching_first = 0;
    for (const auto& pose : poses) {
        const OrthoCamera camera = occlusion_test_camera(image, pose[0], pose[1], pose[2]);
        for (const bool with_pyramid : {false, true}) {
            const ortho::OcclusionMaxPyramid* occlusion = with_pyramid ? &pyramid : nullptr;
            OrthoTile legacy;
            OrthoTile current;
            {
                const ScopedProjectOrder order(false);
                ortho::reset_ortho_cell_counts();
                legacy = orthorectify(dem, nodata, dem.grid, camera, 0, 0.1, /*crop=*/false,
                                      nullptr, nullptr, nullptr, occlusion);
                marched_marching_first += ortho::ortho_cell_counts().march_samples;
            }
            {
                const ScopedProjectOrder order(true);
                ortho::reset_ortho_cell_counts();
                current = orthorectify(dem, nodata, dem.grid, camera, 0, 0.1, /*crop=*/false,
                                       nullptr, nullptr, nullptr, occlusion);
                const ortho::OrthoCellCounts counts = ortho::ortho_cell_counts();
                marched_projecting_first += counts.march_samples;
                // Every cell lands in exactly one category.
                EXPECT_EQ(counts.cells, counts.no_ground + counts.grazing + counts.off_image +
                                            counts.hidden + counts.occluded + counts.stretched +
                                            counts.valid);
                std::uint64_t valid_cells = 0;
                for (const std::uint8_t v : current.valid) {
                    valid_cells += v != 0 ? 1U : 0U;
                }
                EXPECT_EQ(counts.valid, valid_cells);
            }
            ASSERT_EQ(legacy.valid, current.valid);
            ASSERT_EQ(legacy.score, current.score);
            ASSERT_EQ(legacy.rgb, current.rgb);
        }
    }
    std::printf("[Ortho.ProjectionBeforeMarch] marching first %llu samples, projecting first "
                "%llu\n",
                static_cast<unsigned long long>(marched_marching_first),
                static_cast<unsigned long long>(marched_projecting_first));
    ASSERT_GT(marched_marching_first, 0U);
    EXPECT_LT(marched_projecting_first, marched_marching_first);
}

TEST(Ortho, OcclusionSkipMatchesOnTheAerialFixture) {
    // The real fixture (a building, terrain, 12 cameras) must rectify
    // byte-identically with and without the pyramid, and the pyramid must cut
    // the evaluated samples.
    const Scene scene = make_scene();
    const ortho::OcclusionMaxPyramid pyramid =
        ortho::build_occlusion_max_pyramid(scene.dem, scene.nodata);
    ASSERT_FALSE(pyramid.empty());
    std::uint64_t plain_total = 0;
    std::uint64_t skip_total = 0;
    for (std::size_t i = 0; i < scene.cameras.size(); ++i) {
        ortho::reset_occlusion_sample_count();
        const OrthoTile plain = orthorectify(scene.dem, scene.nodata, scene.grid,
                                             scene.cameras[i], static_cast<int>(i), 0.25);
        plain_total += ortho::occlusion_sample_count();
        ortho::reset_occlusion_sample_count();
        const OrthoTile skip = orthorectify(scene.dem, scene.nodata, scene.grid,
                                            scene.cameras[i], static_cast<int>(i), 0.25,
                                            true, nullptr, nullptr, nullptr, &pyramid);
        skip_total += ortho::occlusion_sample_count();
        ASSERT_EQ(plain.valid, skip.valid) << "camera " << i;
        ASSERT_EQ(plain.score, skip.score) << "camera " << i;
        ASSERT_EQ(plain.rgb, skip.rgb) << "camera " << i;
    }
    std::printf("[Ortho.OcclusionSkipFixture] plain=%llu skip=%llu\n",
                static_cast<unsigned long long>(plain_total),
                static_cast<unsigned long long>(skip_total));
    EXPECT_LT(skip_total, plain_total);
}

TEST(Ortho, ProjectSurfacePointSkipIsByteIdentical) {
    // project_surface_point's march must give the same verdict with and without
    // the pyramid, over a lattice of surface points and several cameras.
    constexpr int kSize = 64;
    constexpr double kCell = 0.5;
    const float nodata = -9999.0F;
    const GeoRaster<float> dem = occlusion_test_dem(kSize, kCell, nodata);
    const ortho::OcclusionMaxPyramid pyramid =
        ortho::build_occlusion_max_pyramid(dem, nodata);
    ASSERT_FALSE(pyramid.empty());

    Image image(480, 360, 3);
    for (int y = 0; y < image.height(); ++y) {
        for (int x = 0; x < image.width(); ++x) {
            for (int c = 0; c < 3; ++c) {
                image.at(x, y, c) = 180;
            }
        }
    }
    ortho::OrthoSurfaceRange range;
    range.lowest = 0.0;
    range.highest = 25.0;

    const std::vector<std::array<double, 3>> poses = {
        {60.0, 0.0, 0.0}, {45.0, 20.0, 0.0}, {18.0, 30.0, 10.0}};
    std::size_t compared = 0;
    std::size_t mismatched = 0;
    for (const auto& pose : poses) {
        const OrthoCamera camera =
            occlusion_test_camera(image, pose[0], pose[1], pose[2]);
        for (int row = 2; row < kSize - 2; row += 3) {
            for (int col = 2; col < kSize - 2; col += 3) {
                const float h = dem.at(col, row);
                if (h == nodata || std::isnan(h)) {
                    continue;
                }
                const Eigen::Vector2d xy = dem.grid.pixel_center(col, row);
                const Eigen::Vector3d p(xy.x(), xy.y(), static_cast<double>(h));
                ortho::SurfaceSample plain;
                ortho::SurfaceSample skip;
                const bool plain_ok = ortho::project_surface_point(
                    dem, nodata, camera, 0.1, p, range, plain);
                const bool skip_ok = ortho::project_surface_point(
                    dem, nodata, camera, 0.1, p, range, skip, &pyramid);
                ++compared;
                if (plain_ok != skip_ok) {
                    ++mismatched;
                    continue;
                }
                if (plain_ok) {
                    if (plain.u != skip.u || plain.v != skip.v || plain.score != skip.score) {
                        ++mismatched;
                    }
                }
            }
        }
    }
    std::printf("[Ortho.ProjectSurfacePointSkip] compared=%zu mismatched=%zu\n", compared,
                mismatched);
    EXPECT_GT(compared, 0U);
    EXPECT_EQ(mismatched, 0U);
}

TEST(Ortho, OcclusionSkipGeographicMetricMarch) {
    // A Geographic plane carries degrees in x/y while z is metres; the march is
    // solved in metres. The skip must still be byte-identical there.
    constexpr int kSize = 64;
    constexpr double kCell = 1e-5;  // ~1.1 m of longitude at the equator
    const float nodata = -9999.0F;
    RasterGrid grid;
    grid.origin_x = -static_cast<double>(kSize) * kCell * 0.5;
    grid.origin_y = static_cast<double>(kSize) * kCell * 0.5;
    grid.pixel_size_x = kCell;
    grid.pixel_size_y = kCell;
    grid.width = kSize;
    grid.height = kSize;
    GeoRaster<float> dem;
    dem.grid = grid;
    dem.channels = 1;
    dem.data.assign(static_cast<std::size_t>(kSize) * kSize, 0.0F);
    for (int row = 0; row < kSize; ++row) {
        for (int col = 0; col < kSize; ++col) {
            const Eigen::Vector2d c = grid.pixel_center(col, row);
            double h = 0.0;
            if (c.x() > 0.0 && c.x() < 2e-5) {
                h = 10.0;  // a wall
            }
            dem.at(col, row) = static_cast<float>(h);
        }
    }
    const ortho::OcclusionMaxPyramid pyramid =
        ortho::build_occlusion_max_pyramid(dem, nodata);
    ASSERT_FALSE(pyramid.empty());

    Image image(480, 360, 3);
    for (int y = 0; y < image.height(); ++y) {
        for (int x = 0; x < image.width(); ++x) {
            for (int c = 0; c < 3; ++c) {
                image.at(x, y, c) = 200;
            }
        }
    }
    // A camera 50 m up, tilted so it looks obliquely across the wall. The plane
    // is geographic: metres per degree on each axis.
    OrthoCamera camera = occlusion_test_camera(image, 50.0, 0.0, 0.0);
    camera.plane_metres_per_unit = Eigen::Vector2d(111320.0, 111320.0);
    camera.plane_centre = Eigen::Vector3d(0.0, 0.0, 50.0);

    ortho::reset_occlusion_sample_count();
    const OrthoTile plain = orthorectify(dem, nodata, grid, camera, 0, 0.1, /*crop=*/false);
    const std::uint64_t plain_samples = ortho::occlusion_sample_count();
    ortho::reset_occlusion_sample_count();
    const OrthoTile skip = orthorectify(dem, nodata, grid, camera, 0, 0.1, /*crop=*/false,
                                        nullptr, nullptr, nullptr, &pyramid);
    const std::uint64_t skip_samples = ortho::occlusion_sample_count();
    std::printf("[Ortho.OcclusionSkipGeographic] plain=%llu skip=%llu\n",
                static_cast<unsigned long long>(plain_samples),
                static_cast<unsigned long long>(skip_samples));
    EXPECT_EQ(plain.valid, skip.valid);
    EXPECT_EQ(plain.score, skip.score);
    EXPECT_EQ(plain.rgb, skip.rgb);
}

}  // namespace
}  // namespace alphashape
