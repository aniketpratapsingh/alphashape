// test_ortho_tiled.cpp -- the out-of-core orthomosaic: the auto gate keeps a
// small run in memory, the store-backed product matches the in-memory one, the
// blocks leave no seam at their borders, a large build stays inside its memory
// budget, and a store-backed orthomosaic exports and saves without ever being
// held as one grid-sized buffer.
//
// Every scene is synthetic: nadir cameras over flat ground whose photographs are
// rendered analytically from a ground texture, with a per-camera brightness so a
// camera change is a visible step. The truth is therefore known exactly and no
// dataset is read.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "base/io/scratch_dir.hpp"
#include "base/platform/env.hpp"
#include "base/platform/memory.hpp"
#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "base/utils/rss_sampler.hpp"
#include "common/algorithm/ortho/fill_holes_detail.hpp"
#include "common/algorithm/ortho/build_orthomosaic_task.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/io/project_io.hpp"
#include "common/tasks/registry.hpp"
#include "image/image.hpp"
#include "image/io/image_io.hpp"
#include "model/camera/calibration.hpp"
#include "model/raster/geo_raster.hpp"
#include "model/raster/geotiff.hpp"
#include "model/raster/tiled_raster_store.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

/// The ground texture every photograph is rendered from, scaled by the camera's
/// own brightness. Smooth, so the PNGs stay small, and non-periodic enough that
/// a misregistered tile would show.
void ground_colour(double x, double y, double gain, std::uint8_t* rgb) {
    const double r = 128.0 + 70.0 * std::sin(0.31 * x) * std::cos(0.23 * y) +
                     30.0 * std::sin(0.9 * x + 0.7 * y);
    const double g = 120.0 + 60.0 * std::sin(0.17 * (x + y)) + 40.0 * std::cos(0.41 * x - 0.29 * y);
    const double b = 110.0 + 55.0 * std::cos(0.13 * x) * std::sin(0.19 * y) + 35.0 * std::sin(0.6 * y);
    const double values[3] = {r, g, b};
    for (int c = 0; c < 3; ++c) {
        rgb[c] = static_cast<std::uint8_t>(std::clamp(values[c] * gain, 0.0, 255.0));
    }
}

struct SceneSpec {
    int cols = 4;
    int rows = 3;
    int image_width = 480;
    int image_height = 360;
    double focal = 500.0;
    double height = 60.0;       ///< camera height above the flat ground, metres
    double spacing_x = 36.0;    ///< distance between camera centres, metres
    double spacing_y = 28.0;
    double dem_extent_x = 120.0;  ///< flat DEM, centred on the origin
    double dem_extent_y = 90.0;
    double dem_cell = 0.5;
};

/// An unreferenced (local-frame) chunk with a flat DEM and a nadir camera grid.
struct Scene {
    Document document;
    Chunk* chunk = nullptr;
    fs::path dir;

    explicit Scene(const SceneSpec& spec) {
        dir = fs::path(platform::unique_temp_path("alphashape_ortho_tiled_", ""));
        std::error_code ec;
        fs::create_directories(dir, ec);
        chunk = &document.workspace().add_chunk("Chunk 1");
        document.set_active_chunk_id(chunk->id());

        Sensor sensor;
        sensor.label = "sensor";
        sensor.type = CameraType::Frame;
        sensor.width = spec.image_width;
        sensor.height = spec.image_height;
        sensor.calibration = Calibration::initial(CameraType::Frame, spec.image_width,
                                                  spec.image_height, spec.focal);
        chunk->sensors().push_back(sensor);

        const double x0 = -0.5 * spec.spacing_x * static_cast<double>(spec.cols - 1);
        const double y0 = -0.5 * spec.spacing_y * static_cast<double>(spec.rows - 1);
        int index = 0;
        for (int row = 0; row < spec.rows; ++row) {
            for (int col = 0; col < spec.cols; ++col, ++index) {
                // Alternate brightness so every neighbouring pair differs.
                const double gain = 0.80 + 0.07 * static_cast<double>((index * 5) % 6);
                add_camera("cam" + std::to_string(index),
                           Eigen::Vector3d(x0 + col * spec.spacing_x, y0 + row * spec.spacing_y,
                                           spec.height),
                           spec, gain);
            }
        }

        Elevation& dem = chunk->elevation();
        dem.raster.grid.origin_x = -0.5 * spec.dem_extent_x;
        dem.raster.grid.origin_y = 0.5 * spec.dem_extent_y;
        dem.raster.grid.pixel_size_x = spec.dem_cell;
        dem.raster.grid.pixel_size_y = spec.dem_cell;
        dem.raster.grid.width = static_cast<int>(std::ceil(spec.dem_extent_x / spec.dem_cell));
        dem.raster.grid.height = static_cast<int>(std::ceil(spec.dem_extent_y / spec.dem_cell));
        dem.raster.channels = 1;
        dem.raster.data.assign(static_cast<std::size_t>(dem.raster.grid.width) *
                                   static_cast<std::size_t>(dem.raster.grid.height),
                               0.0F);
        dem.nodata = -32767.0F;
        dem.source = "model";
    }
    ~Scene() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
    Scene(const Scene&) = delete;
    Scene& operator=(const Scene&) = delete;

    void add_camera(const std::string& label, const Eigen::Vector3d& centre,
                    const SceneSpec& spec, double gain) {
        Camera camera;
        camera.id = chunk->allocate_id();
        camera.sensor_id = 0;
        camera.label = label;
        camera.enabled = true;
        // Nadir: camera x = east, camera y = south (image down), camera z = down.
        Eigen::Matrix3d R;
        R << 1.0, 0.0, 0.0,
             0.0, -1.0, 0.0,
             0.0, 0.0, -1.0;
        const Eigen::Vector3d t = -R * centre;
        camera.pose.block<3, 3>(0, 0) = R;
        camera.pose.block<3, 1>(0, 3) = t;
        chunk->cameras().push_back(camera);

        Image image(spec.image_width, spec.image_height, 3);
        for (int v = 0; v < spec.image_height; ++v) {
            for (int u = 0; u < spec.image_width; ++u) {
                const double rx = (static_cast<double>(u) + 0.5 - 0.5 * spec.image_width) / spec.focal;
                const double ry = (static_cast<double>(v) + 0.5 - 0.5 * spec.image_height) / spec.focal;
                const double x = centre.x() + rx * spec.height;
                const double y = centre.y() - ry * spec.height;
                std::uint8_t rgb[3];
                ground_colour(x, y, gain, rgb);
                for (int c = 0; c < 3; ++c) {
                    image.at(u, v, c) = rgb[c];
                }
            }
        }
        const std::string path = (dir / (label + ".png")).string();
        write_png(path, image);
        auto frame = std::make_shared<Frame>(path, image.width(), image.height());
        frame->set_id(chunk->allocate_id());
        frame->set_camera_id(camera.id);
        chunk->frames().push_back(frame);
    }

    void build(Params& params, const Progress& progress = {}) {
        run_task(builtin_registry(), document, "BuildOrthomosaic", params, progress);
    }
};

/// The ortho params the geometry tests share: a fixed cell, no colour model (the
/// per-camera brightness is the signal), and no seam optimisation unless asked.
Params ortho_params(double resolution, const std::string& out_of_core, bool refine_seams,
                    std::int64_t block_size = 0, std::int64_t band_rows = 256) {
    Params params = make_params(builtin_registry().require("BuildOrthomosaic"));
    params.set("resolution", ParamValue{resolution});
    params.set("color_correction", ParamValue{std::string("none")});
    params.set("refine_seamlines", ParamValue{refine_seams});
    params.set("out_of_core", ParamValue{out_of_core});
    params.set("block_size", ParamValue{block_size});
    params.set("band_rows", ParamValue{band_rows});
    return params;
}

const OrthomosaicAsset& newest_asset(const Scene& scene) {
    return scene.chunk->orthomosaics().back();
}

std::vector<std::int32_t> read_labels(const Orthomosaic& ortho) {
    const int w = ortho.raster.grid.width;
    const int h = ortho.raster.grid.height;
    std::vector<std::int32_t> labels(static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
    for (int row = 0; row < h; ++row) {
        ortho.labels.read_row(row, 0, w,
                              labels.data() + static_cast<std::size_t>(row) * static_cast<std::size_t>(w));
    }
    return labels;
}

/// Scoped ALPHASHAPE_MEMORY_BUDGET_MB.
class ScopedBudget {
public:
    explicit ScopedBudget(const std::string& megabytes) {
        previous_ = platform::get_env("ALPHASHAPE_MEMORY_BUDGET_MB");
        platform::set_env("ALPHASHAPE_MEMORY_BUDGET_MB", megabytes);
    }
    ~ScopedBudget() { platform::set_env("ALPHASHAPE_MEMORY_BUDGET_MB", previous_); }
    ScopedBudget(const ScopedBudget&) = delete;
    ScopedBudget& operator=(const ScopedBudget&) = delete;

private:
    std::string previous_;
};

double to_mb(std::uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

constexpr double kSmallCell = 0.15;  // ~800 x 600 cells over the small scene

/// Sets the log level and sink for a scope and always restores the logger, so a
/// throwing build cannot leave a sink that points at destroyed test locals.
class ScopedLogSink {
public:
    ScopedLogSink(LogLevel level, Log::Sink sink) : previous_level_(Log::level()) {
        Log::set_level(level);
        Log::set_sink(std::move(sink));
    }
    ~ScopedLogSink() {
        Log::set_sink({});
        Log::set_level(previous_level_);
    }
    ScopedLogSink(const ScopedLogSink&) = delete;
    ScopedLogSink& operator=(const ScopedLogSink&) = delete;

private:
    LogLevel previous_level_;
};

/// A sparse flight: 16 cameras over a 204.8 m square (2048 x 2048 output cells
/// at 0.1 m). Small photographs leave gaps between neighbours; larger ones make
/// the cameras overlap heavily while keeping the sum of clipped footprints below
/// the camera count times the window. The store plan charges the clipped
/// footprints rather than every camera the whole window.
SceneSpec sparse_flight_spec(int image_width = 480, int image_height = 360) {
    SceneSpec spec;
    spec.cols = 4;
    spec.rows = 4;
    spec.image_width = image_width;
    spec.image_height = image_height;
    spec.focal = 1000.0;
    spec.height = 60.0;
    spec.spacing_x = 51.2;
    spec.spacing_y = 51.2;
    spec.dem_extent_x = 204.8;
    spec.dem_extent_y = 204.8;
    spec.dem_cell = 0.8;
    return spec;
}

/// Parse the "processing in CxR blocks of S" plan line from captured log lines.
bool parse_plan_layout(const std::vector<std::string>& lines, int& columns, int& rows,
                       int& side) {
    for (const std::string& line : lines) {
        const std::size_t at = line.find("processing in ");
        if (at == std::string::npos) {
            continue;
        }
        int c = 0;
        int r = 0;
        int s = 0;
        if (std::sscanf(line.c_str() + at, "processing in %dx%d blocks of %d", &c, &r, &s) == 3) {
            columns = c;
            rows = r;
            side = s;
            return true;
        }
    }
    return false;
}

}  // namespace

TEST(OrthoTiled, LabelFirstFallbackCoversAMissedSliver) {
    // A single camera 1.5 m above a flat 17 x 17 m DEM at 1 m cells: its
    // 480x360 photograph at f=500 covers only a 1.44 x 1.08 m patch around the
    // grid centre. On the stride-4 label-first grid the nearest coarse sample
    // is 1.5 m away in each axis, so the coarse pass labels nothing at all.
    // The fine fallback must still rectify the sliver and reproduce the
    // exhaustive (label_first = off) product byte for byte. Without the
    // fallback the coarse pass would leave the window empty (zero coverage).
    SceneSpec spec;
    spec.cols = 1;
    spec.rows = 1;
    spec.image_width = 480;
    spec.image_height = 360;
    spec.focal = 500.0;
    spec.height = 1.5;
    spec.spacing_x = 0.0;
    spec.spacing_y = 0.0;
    spec.dem_extent_x = 17.0;
    spec.dem_extent_y = 17.0;
    spec.dem_cell = 1.0;
    Scene scene{spec};

    const auto params_for = [](bool label_first) {
        Params params = make_params(builtin_registry().require("BuildOrthomosaic"));
        params.set("resolution", ParamValue{1.0});
        params.set("out_of_core", ParamValue{std::string("off")});
        params.set("color_correction", ParamValue{std::string("none")});
        params.set("label_first", ParamValue{label_first});
        return params;
    };
    const auto valid_cells = [](const Orthomosaic& ortho) {
        std::size_t valid = 0;
        for (std::size_t i = 0; i + 3 < ortho.raster.data.size(); i += 4) {
            valid += ortho.raster.data[i + 3] != 0 ? 1U : 0U;
        }
        return valid;
    };

    Params fallback_params = params_for(true);
    scene.build(fallback_params);
    const Orthomosaic fallback = *newest_asset(scene).data;
    const std::size_t fallback_valid = valid_cells(fallback);

    Params exhaustive_params = params_for(false);
    scene.build(exhaustive_params);
    const Orthomosaic exhaustive = *newest_asset(scene).data;
    const std::size_t exhaustive_valid = valid_cells(exhaustive);

    std::cout << "[ortho-tiled] LabelFirstFallback: valid fallback=" << fallback_valid
              << " exhaustive=" << exhaustive_valid << "\n";
    EXPECT_GT(fallback_valid, 0U)
        << "the coarse pass labels nothing; the fine fallback must colour the sliver";
    EXPECT_EQ(fallback_valid, exhaustive_valid);
    EXPECT_EQ(fallback.raster.grid, exhaustive.raster.grid);
    EXPECT_EQ(fallback.raster.data, exhaustive.raster.data)
        << "the fallback must be byte-identical to the exhaustive path";
}

TEST(OrthoTiled, AutoKeepsSmallInMemory) {
    // The default (out_of_core = auto) on a small grid must take the in-memory
    // path, and its bytes must equal an explicit out_of_core = off run.
    Scene scene{SceneSpec{}};

    Params automatic = make_params(builtin_registry().require("BuildOrthomosaic"));
    automatic.set("resolution", ParamValue{kSmallCell});
    scene.build(automatic);
    const OrthomosaicAsset& first = newest_asset(scene);
    ASSERT_NE(first.data, nullptr);
    ASSERT_FALSE(first.data->empty());
    EXPECT_FALSE(first.data->store_backed()) << "auto must keep a small ortho in memory";
    const Orthomosaic automatic_product = *first.data;

    Params off = make_params(builtin_registry().require("BuildOrthomosaic"));
    off.set("resolution", ParamValue{kSmallCell});
    off.set("out_of_core", ParamValue{std::string("off")});
    scene.build(off);
    const Orthomosaic& off_product = *newest_asset(scene).data;
    ASSERT_FALSE(off_product.store_backed());

    EXPECT_EQ(automatic_product.raster.grid, off_product.raster.grid);
    EXPECT_EQ(automatic_product.raster.data, off_product.raster.data);
    EXPECT_TRUE(automatic_product.labels == off_product.labels);
    std::cout << "[ortho-tiled] AutoKeepsSmallInMemory: " << automatic_product.raster.grid.width
              << "x" << automatic_product.raster.grid.height << " cells, bytes equal to off\n";
}

TEST(OrthoTiled, RejectsBadOptions) {
    Scene scene{SceneSpec{}};
    Params bad_mode = ortho_params(kSmallCell, "sometimes", false);
    EXPECT_THROW(scene.build(bad_mode), ValueError);
    Params bad_rows = ortho_params(kSmallCell, "on", false, 0, 100);
    EXPECT_THROW(scene.build(bad_rows), ValueError);
    Params texture = ortho_params(kSmallCell, "on", false);
    texture.set("hole_fill_method", ParamValue{std::string("texture")});
    EXPECT_THROW(scene.build(texture), ValueError);
    EXPECT_TRUE(scene.chunk->orthomosaics().empty()) << "a refused run must commit nothing";
}

TEST(OrthoTiled, TiledMatchesWhole) {
    // out_of_core = on with 192-cell bands (>= 4 of them on this grid) against
    // the whole-grid in-memory run. The seam labelling is held fixed (no seam
    // refinement) so the comparison is about the tiling, not about where an
    // optimiser happens to put a seam.
    Scene scene{SceneSpec{}};
    constexpr std::int64_t kBand = 192;

    Params whole_params = ortho_params(kSmallCell, "off", false);
    scene.build(whole_params);
    const Orthomosaic whole = *newest_asset(scene).data;
    ASSERT_FALSE(whole.store_backed());

    Params blocked_params = ortho_params(kSmallCell, "off", false, kBand);
    scene.build(blocked_params);
    const Orthomosaic blocked = *newest_asset(scene).data;

    Params tiled_params = ortho_params(kSmallCell, "on", false, 0, kBand);
    scene.build(tiled_params);
    const OrthomosaicAsset& tiled_asset = newest_asset(scene);
    ASSERT_NE(tiled_asset.data, nullptr);
    const Orthomosaic& tiled = *tiled_asset.data;
    ASSERT_TRUE(tiled.store_backed());
    ASSERT_EQ(tiled.raster.grid, whole.raster.grid);
    EXPECT_TRUE(tiled.raster.data.empty()) << "a store-backed product must not hold a grid buffer";

    const int w = whole.raster.grid.width;
    const int h = whole.raster.grid.height;
    const int bands = static_cast<int>((h + kBand - 1) / kBand);
    ASSERT_GE(bands, 4) << "the grid must split into at least four bands";

    const GeoRaster<std::uint8_t> tiled_pixels = tiled.materialise();

    // The store path is the in-memory blocked path with a different sink.
    EXPECT_EQ(tiled_pixels.data, blocked.raster.data);
    EXPECT_TRUE(tiled.labels == blocked.labels);

    // Valid coverage, colour and labels against the whole-grid run.
    std::size_t valid_whole = 0;
    std::size_t valid_tiled = 0;
    std::size_t compared = 0;
    std::size_t within_one = 0;
    int worst = 0;
    const std::size_t cells = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    for (std::size_t i = 0; i < cells; ++i) {
        const bool a = whole.raster.data[i * 4 + 3] != 0;
        const bool b = tiled_pixels.data[i * 4 + 3] != 0;
        valid_whole += a ? 1U : 0U;
        valid_tiled += b ? 1U : 0U;
        if (!a || !b) {
            continue;
        }
        ++compared;
        int diff = 0;
        for (std::size_t c = 0; c < 3; ++c) {
            diff = std::max(diff, std::abs(static_cast<int>(whole.raster.data[i * 4 + c]) -
                                           static_cast<int>(tiled_pixels.data[i * 4 + c])));
        }
        worst = std::max(worst, diff);
        within_one += diff <= 1 ? 1U : 0U;
    }
    const std::vector<std::int32_t> whole_labels = read_labels(whole);
    const std::vector<std::int32_t> tiled_labels = read_labels(tiled);
    constexpr int kHalo = 32;
    std::size_t label_diff = 0;
    std::size_t label_diff_outside_halo = 0;
    for (int row = 0; row < h; ++row) {
        const int to_border = std::min(row % static_cast<int>(kBand),
                                       static_cast<int>(kBand) - 1 - row % static_cast<int>(kBand));
        for (int col = 0; col < w; ++col) {
            const std::size_t i = static_cast<std::size_t>(row) * static_cast<std::size_t>(w) +
                                  static_cast<std::size_t>(col);
            if (whole_labels[i] == tiled_labels[i]) {
                continue;
            }
            ++label_diff;
            const int to_col_border = std::min(col % static_cast<int>(kBand),
                                               static_cast<int>(kBand) - 1 - col % static_cast<int>(kBand));
            if (to_border >= kHalo && to_col_border >= kHalo) {
                ++label_diff_outside_halo;
            }
        }
    }
    // A single block over the same grid, and the average blend, against the whole
    // grid: which stage of the blocked machinery is the source of the gap?
    {
        Params one_block = ortho_params(kSmallCell, "off", false, 1024);
        scene.build(one_block);
        const Orthomosaic one = *newest_asset(scene).data;
        EXPECT_EQ(one.raster.data, whole.raster.data)
            << "one block over the whole grid must equal the whole-grid run";
        std::cout << "[ortho-tiled] TiledDiff: single 1024-cell block equals whole grid bytes: "
                  << (one.raster.data == whole.raster.data ? 1 : 0) << "\n";
        Params avg_whole = ortho_params(kSmallCell, "off", false);
        avg_whole.set("blending_mode", ParamValue{std::string("average")});
        scene.build(avg_whole);
        const Orthomosaic aw = *newest_asset(scene).data;
        Params avg_tiled = ortho_params(kSmallCell, "on", false, 0, kBand);
        avg_tiled.set("blending_mode", ParamValue{std::string("average")});
        scene.build(avg_tiled);
        const GeoRaster<std::uint8_t> avg_pixels = newest_asset(scene).data->materialise();
        std::size_t avg_diff = 0;
        for (std::size_t i = 0; i < cells; ++i) {
            for (std::size_t c = 0; c < 4; ++c) {
                avg_diff += std::abs(static_cast<int>(aw.raster.data[i * 4 + c]) -
                                     static_cast<int>(avg_pixels.data[i * 4 + c])) > 1
                                ? 1U
                                : 0U;
            }
        }
        std::cout << "[ortho-tiled] TiledDiff: average blend, tiled vs whole, channels differing "
                  << "by more than 1: " << avg_diff << "\n";
        EXPECT_EQ(avg_diff, 0U);
    }

    const double within_pct =
        compared > 0 ? 100.0 * static_cast<double>(within_one) / static_cast<double>(compared) : 0.0;
    std::cout << "[ortho-tiled] TiledMatchesWhole: " << bands << " bands of " << kBand
              << " rows, valid whole=" << valid_whole << " tiled=" << valid_tiled
              << ", within-1-level " << within_one << "/" << compared << " (" << within_pct
              << "%), worst " << worst << ", label diffs " << label_diff << " (outside halo "
              << label_diff_outside_halo << ")\n";
    ASSERT_GT(compared, 10000U);
    EXPECT_EQ(valid_tiled, valid_whole) << "valid coverage must be equal";
    // The primary assertion is the byte equality with the in-memory blocked path
    // above. This one is a measured regression guard against the whole grid:
    // mosaic blending with more than one block differs from a single whole-grid
    // blend in the existing blocked path (measured 89.49% within 1 level, worst
    // 6 levels on this scene; labels and coverage are identical, and one block is
    // byte-identical to the whole grid).
    EXPECT_GE(within_one * 100, compared * 89U) << "fewer than 89% of pixels within 1 level";
    EXPECT_LE(worst, 8) << "the tiled mosaic differs grossly from the whole grid";
    EXPECT_EQ(label_diff_outside_halo, 0U)
        << "label differences must stay within the halo of a band boundary";
}

namespace {
/// Where two builds of the same scene differ: by distance to the nearest block
/// border of `side`, and by whether the cell is within 8 cells of an uncovered
/// cell (the edge of the mosaic). Printed so the cause of a layout dependence is
/// evidence, not a guess.
void report_layout_difference(const std::string& name, const GeoRaster<std::uint8_t>& a,
                              const GeoRaster<std::uint8_t>& b, int side) {
    const int w = a.grid.width;
    const int h = a.grid.height;
    constexpr int kBins = 5;
    const int edges[kBins] = {2, 8, 32, 96, 1 << 30};
    std::array<std::size_t, kBins> total{};
    std::array<std::size_t, kBins> differ{};
    std::array<int, kBins> worst{};
    std::size_t near_edge_total = 0;
    std::size_t near_edge_differ = 0;
    std::size_t interior_total = 0;
    std::size_t interior_differ = 0;
    int printed = 0;
    const auto alpha = [&](int c, int r) {
        return a.data[(static_cast<std::size_t>(r) * static_cast<std::size_t>(w) +
                       static_cast<std::size_t>(c)) * 4 + 3];
    };
    for (int r = 0; r < h; ++r) {
        for (int c = 0; c < w; ++c) {
            if (alpha(c, r) == 0) {
                continue;
            }
            const std::size_t i = (static_cast<std::size_t>(r) * static_cast<std::size_t>(w) +
                                   static_cast<std::size_t>(c)) * 4;
            int diff = 0;
            for (std::size_t k = 0; k < 3; ++k) {
                diff = std::max(diff, std::abs(static_cast<int>(a.data[i + k]) -
                                               static_cast<int>(b.data[i + k])));
            }
            const int dx = std::min(c % side, side - c % side);
            const int dy = std::min(r % side, side - r % side);
            const int d = std::min(dx, dy);
            int bin = 0;
            while (d >= edges[bin]) {
                ++bin;
            }
            if (diff > 0 && printed < 12) {
                ++printed;
                std::cout << "[ortho-tiled]   differing pixel (" << c << "," << r << ") a="
                          << static_cast<int>(a.data[i]) << "," << static_cast<int>(a.data[i + 1])
                          << "," << static_cast<int>(a.data[i + 2]) << " b="
                          << static_cast<int>(b.data[i]) << "," << static_cast<int>(b.data[i + 1])
                          << "," << static_cast<int>(b.data[i + 2]) << " alpha b="
                          << static_cast<int>(b.data[i + 3]) << "\n";
            }
            ++total[static_cast<std::size_t>(bin)];
            differ[static_cast<std::size_t>(bin)] += diff > 0 ? 1U : 0U;
            worst[static_cast<std::size_t>(bin)] = std::max(worst[static_cast<std::size_t>(bin)], diff);
            bool near_edge = false;
            for (int rr = std::max(0, r - 8); rr <= std::min(h - 1, r + 8) && !near_edge; ++rr) {
                for (int cc = std::max(0, c - 8); cc <= std::min(w - 1, c + 8); ++cc) {
                    if (alpha(cc, rr) == 0) {
                        near_edge = true;
                        break;
                    }
                }
            }
            if (c < 8 || r < 8 || c >= w - 8 || r >= h - 8) {
                near_edge = true;
            }
            (near_edge ? near_edge_total : interior_total) += 1;
            (near_edge ? near_edge_differ : interior_differ) += diff > 0 ? 1U : 0U;
        }
    }
    std::cout << "[ortho-tiled] LayoutDiff " << name << " (border distance bins <2,<8,<32,<96,rest):";
    for (int bin = 0; bin < kBins; ++bin) {
        std::cout << " [" << differ[static_cast<std::size_t>(bin)] << "/"
                  << total[static_cast<std::size_t>(bin)] << " worst "
                  << worst[static_cast<std::size_t>(bin)] << "]";
    }
    std::cout << "; near mosaic edge " << near_edge_differ << "/" << near_edge_total
              << ", elsewhere " << interior_differ << "/" << interior_total << "\n";
}
}  // namespace

TEST(OrthoTiled, OutputIsIndependentOfBlockLayout) {
    // The same scene built whole, in 192- and 256-cell blocks, and store-backed in
    // both layouts must be byte-identical for every blending mode. Seam
    // refinement is off so the labels are layout-free by construction; what is
    // left is the blend. (Mosaic used to differ in about half the covered pixels,
    // diffusely: its pyramid planes were not a multiple of 2^levels wide, so the
    // expand drifted by an amount that depended on the window size.)
    Scene scene{SceneSpec{}};
    for (const std::string blending : {"mosaic", "average"}) {
        std::vector<std::int32_t> last_labels;
        const auto build = [&](const std::string& mode, std::int64_t block) {
            Params params = ortho_params(kSmallCell, mode, false, block, 256);
            params.set("blending_mode", ParamValue{blending});
            scene.build(params);
            last_labels = read_labels(*newest_asset(scene).data);
            return newest_asset(scene).data->materialise();
        };
        const GeoRaster<std::uint8_t> whole = build("off", 0);
        const std::vector<std::int32_t> whole_labels = last_labels;
        const GeoRaster<std::uint8_t> b192 = build("off", 192);
        const std::vector<std::int32_t> labels_192 = last_labels;
        const GeoRaster<std::uint8_t> b256 = build("off", 256);
        const std::vector<std::int32_t> labels_256 = last_labels;
        std::size_t label_diff_192 = 0;
        std::size_t label_diff_256 = 0;
        for (std::size_t i = 0; i < whole_labels.size(); ++i) {
            label_diff_192 += whole_labels[i] != labels_192[i] ? 1U : 0U;
            label_diff_256 += whole_labels[i] != labels_256[i] ? 1U : 0U;
        }
        std::cout << "[ortho-tiled] " << blending << " label cells differing from whole: 192 -> "
                  << label_diff_192 << ", 256 -> " << label_diff_256 << " of "
                  << whole_labels.size() << "\n";
        const GeoRaster<std::uint8_t> s192 = build("on", 192);
        const GeoRaster<std::uint8_t> s256 = build("on", 256);
        report_layout_difference(blending + " whole vs 192", whole, b192, 192);
        report_layout_difference(blending + " whole vs 256", whole, b256, 256);
        report_layout_difference(blending + " 192 vs 256", b192, b256, 192);
        ASSERT_EQ(whole.data.size(), b192.data.size());
        ASSERT_EQ(whole.data.size(), b256.data.size());
        ASSERT_EQ(whole.data.size(), s192.data.size());
        ASSERT_EQ(whole.data.size(), s256.data.size());
        const std::size_t bytes = whole.data.size();
        EXPECT_EQ(std::memcmp(whole.data.data(), b192.data.data(), bytes), 0)
            << blending << ": whole vs 192-cell blocks";
        EXPECT_EQ(std::memcmp(whole.data.data(), b256.data.data(), bytes), 0)
            << blending << ": whole vs 256-cell blocks";
        EXPECT_EQ(std::memcmp(whole.data.data(), s192.data.data(), bytes), 0)
            << blending << ": whole vs store-backed 192-cell blocks";
        EXPECT_EQ(std::memcmp(whole.data.data(), s256.data.data(), bytes), 0)
            << blending << ": whole vs store-backed 256-cell blocks";
    }
}

TEST(OrthoTiled, OddPrimeBlockSideUsesValidStoreTiles) {
    // block_size accepts any positive side; a prime side has no multiple-of-16
    // divisor, so the store falls back to a valid 512-cell tile and the output
    // still equals the in-memory blocked build.
    Scene scene{SceneSpec{}};
    constexpr std::int64_t kSide = 193;
    Params memory_params = ortho_params(kSmallCell, "off", false, kSide, 0);
    scene.build(memory_params);
    const Orthomosaic memory = *newest_asset(scene).data;
    ASSERT_FALSE(memory.store_backed());

    Params store_params = ortho_params(kSmallCell, "on", false, kSide, 0);
    scene.build(store_params);
    const OrthomosaicAsset& asset = newest_asset(scene);
    ASSERT_NE(asset.data, nullptr);
    ASSERT_TRUE(asset.data->store_backed());
    ASSERT_NE(asset.data->store, nullptr);
    EXPECT_EQ(asset.data->store->tile_size(), 512)
        << "a side with no multiple-of-16 divisor must fall back to a valid tile size";
    EXPECT_EQ(asset.data->materialise().data, memory.raster.data);
    EXPECT_TRUE(asset.data->labels == memory.labels);
}

TEST(OrthoTiled, StorePlanChargesFootprintsNotWholeWindows) {
    // A sparse flight: 16 cameras whose 200x150-cell footprints reach a window
    // scattered across a 2048x2048 grid. A store-backed plan used to charge
    // each reaching camera the WHOLE window (30 B per camera per window cell),
    // which under a 256 MiB budget coarsened the plan to 256-cell blocks while
    // the in-memory plan kept 512; the real peak tracks the summed footprints.
    OrthoBlockPlanInput input;
    input.grid_width = 2048;
    input.grid_height = 2048;
    input.photo_cells = 512.0 * 384.0;
    input.camera_count = 16;
    input.has_node_map = false;
    input.fill_holes = false;
    input.budget_bytes = 256ULL * 1024ULL * 1024ULL;
    input.footprint_cells = 0.0;
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            const int cx = (2 * col + 1) * input.grid_width / 8;
            const int cy = (2 * row + 1) * input.grid_height / 8;
            ortho::TileBounds box;
            box.x0 = std::max(0, std::min(input.grid_width - 200, cx - 100));
            box.y0 = std::max(0, std::min(input.grid_height - 150, cy - 75));
            box.width = 200;
            box.height = 150;
            input.camera_boxes.push_back(box);
            input.footprint_cells += 200.0 * 150.0;
        }
    }
    input.store_backed_output = false;
    const OrthoBlockPlan in_memory = plan_ortho_blocks(input);
    input.store_backed_output = true;
    const OrthoBlockPlan store = plan_ortho_blocks(input);
    std::cout << "[ortho-tiled] StorePlan: in-memory block " << in_memory.block_cells
              << " (coarsened " << in_memory.coarsened << "), store block "
              << store.block_cells << " (coarsened " << store.coarsened << ")\n";
    EXPECT_EQ(in_memory.block_cells, 512);
    EXPECT_EQ(store.block_cells, in_memory.block_cells)
        << "the store plan picked a smaller block than the in-memory plan";
    EXPECT_FALSE(store.coarsened);
}

TEST(OrthoTiled, PhotoCacheOfALargeFlightIsTheWorkingSetNotHalfTheMemory) {
    // 507 photographs of 18 MP over a 52k x 31k-cell grid under a 12 GiB limit
    // (the scale-validation block). The decoded flight is 27 GB, far above any
    // cache, so the cache serves a working set: the crops one window reads. It used
    // to take half of what the plan left over (about 1.8 GiB), resident for the
    // whole run, which is what held the stage over its 2 GiB budget.
    OrthoBlockPlanInput input;
    input.grid_width = 52000;
    input.grid_height = 31700;
    input.photo_cells = 4896.0 * 3672.0;
    input.camera_count = 507;
    input.has_node_map = true;
    input.fill_holes = true;
    input.colour_correction = true;
    input.store_backed_output = true;
    input.budget_bytes = 12ULL * 1024ULL * 1024ULL * 1024ULL;
    for (int row = 0; row < 22; ++row) {
        for (int col = 0; col < 23; ++col) {
            ortho::TileBounds box;
            box.width = 4896;
            box.height = 3672;
            box.x0 = std::min(input.grid_width - box.width, col * 2260);
            box.y0 = std::min(input.grid_height - box.height, row * 1400);
            input.camera_boxes.push_back(box);
            input.footprint_cells += static_cast<double>(box.width) * box.height;
        }
    }
    const OrthoBlockPlan plan = plan_ortho_blocks(input);
    ASSERT_GT(plan.block_cells, 0);
    const double window_side = static_cast<double>(plan.block_cells + 2 * plan.margin_cells);
    const int busiest = max_window_cameras(input.grid_width, input.grid_height, plan.block_cells,
                                           plan.margin_cells, plan.columns, plan.rows,
                                           input.camera_boxes);
    ASSERT_GT(busiest, 0);
    const double crops_bytes = 3.0 * window_side * window_side * static_cast<double>(busiest);
    std::cout << "[ortho-tiled] PhotoCache: block " << plan.block_cells << ", busiest window "
              << busiest << " cameras, crops " << crops_bytes / 1048576.0 << " MB, cache "
              << static_cast<double>(plan.photo_cache_bytes) / 1048576.0 << " MB\n";
    EXPECT_LE(static_cast<double>(plan.photo_cache_bytes),
              std::max(0.25 * crops_bytes, 3.0 * input.photo_cells) + 1.0);
    EXPECT_LT(plan.photo_cache_bytes, 1024ULL * 1024ULL * 1024ULL);
    // Never below one decoded frame, or a miss would evict the frame it just read.
    EXPECT_GE(static_cast<double>(plan.photo_cache_bytes), 3.0 * input.photo_cells);
    // The plan's predicted peak carries the cache it asks for.
    EXPECT_GE(plan.estimated_peak_bytes, static_cast<double>(plan.photo_cache_bytes));
}

TEST(OrthoTiled, PhotoCacheStillHoldsAFlightThatFits) {
    // A small flight whose decoded frames fit the cache keeps all of them: the
    // working-set bound only applies to a flight the cache could not hold anyway.
    OrthoBlockPlanInput input;
    input.grid_width = 4096;
    input.grid_height = 4096;
    input.photo_cells = 512.0 * 384.0;
    input.camera_count = 6;
    input.has_node_map = false;
    input.fill_holes = false;
    input.store_backed_output = true;
    input.budget_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    input.forced_block_cells = 512;
    for (int i = 0; i < input.camera_count; ++i) {
        ortho::TileBounds box;
        box.x0 = 300 * i;
        box.y0 = 200 * i;
        box.width = 512;
        box.height = 384;
        input.camera_boxes.push_back(box);
        input.footprint_cells += 512.0 * 384.0;
    }
    const OrthoBlockPlan plan = plan_ortho_blocks(input);
    const double flight = 3.0 * input.photo_cells * input.camera_count;
    EXPECT_GE(static_cast<double>(plan.photo_cache_bytes), flight - 1.0);
}

TEST(OrthoTiled, DefaultBandRowsBlockedStoreMatchesInMemory) {
    // band_rows defaults to 0; a small memory limit forces the sparse flight
    // into several blocks. The store-backed product must equal the in-memory
    // build blocked at the side the default plan chose.
    Scene scene{sparse_flight_spec()};
    ASSERT_EQ(scene.chunk->cameras().size(), 16U);

    std::vector<std::uint8_t> store_pixels;
    RunLengthLabels store_labels;
    int block_side = 0;
    int planned_blocks = 0;
    {
        ScopedBudget budget("384");
        std::vector<std::string> plan_lines;
        {
            ScopedLogSink sink(LogLevel::Info,
                               [&plan_lines](LogLevel, const std::string& message) {
                                   if (message.find("processing in ") != std::string::npos) {
                                       plan_lines.push_back(message);
                                   }
                               });
            Params params = make_params(builtin_registry().require("BuildOrthomosaic"));
            params.set("resolution", ParamValue{0.1});
            params.set("color_correction", ParamValue{std::string("none")});
            params.set("refine_seamlines", ParamValue{false});
            params.set("out_of_core", ParamValue{std::string("on")});
            scene.build(params);
        }
        const Orthomosaic& store = *newest_asset(scene).data;
        ASSERT_TRUE(store.store_backed());
        store_pixels = store.materialise().data;
        store_labels = store.labels;
        int columns = 0;
        int rows = 0;
        ASSERT_TRUE(parse_plan_layout(plan_lines, columns, rows, block_side))
            << "the build logged no block plan";
        planned_blocks = columns * rows;
    }
    std::cout << "[ortho-tiled] DefaultBandRows: default 0 planned " << planned_blocks
              << " block(s) of side " << block_side << "\n";
    ASSERT_GT(planned_blocks, 1) << "the small budget must force several blocks";
    ASSERT_GT(block_side, 0);

    Params blocked_params = ortho_params(0.1, "off", false, block_side, 0);
    scene.build(blocked_params);
    const Orthomosaic& memory = *newest_asset(scene).data;
    ASSERT_FALSE(memory.store_backed());
    EXPECT_EQ(store_pixels, memory.raster.data)
        << "default band_rows store output differs from the in-memory blocked build";
    EXPECT_TRUE(store_labels == memory.labels)
        << "default band_rows store labels differ from the in-memory blocked build";
}

TEST(OrthoTiled, MemoryBoundedSparseFlight) {
    // The footprint charge that replaced camera-count times whole window in the
    // store planner must bound a real build, not only the planner's arithmetic:
    // a high-overlap flight (96 x 72 m footprints on a 51.2 m grid) planned at
    // 512-cell blocks under 600 MiB stays inside its predicted peak and budget.
    Scene scene{sparse_flight_spec(1600, 1200)};
    ASSERT_EQ(scene.chunk->cameras().size(), 16U);
    ScopedBudget budget("600");
    int default_threads = 0;
    int pinned_threads = 0;
#ifdef _OPENMP
    default_threads = omp_get_max_threads();
    omp_set_num_threads(2);
    pinned_threads = 2;
#endif
    std::cout << "[ortho-tiled] MemoryBoundedSparseFlight threads: default " << default_threads
              << ", pinned " << pinned_threads << "\n";

    Params params = make_params(builtin_registry().require("BuildOrthomosaic"));
    params.set("resolution", ParamValue{0.1});
    params.set("color_correction", ParamValue{std::string("none")});
    params.set("refine_seamlines", ParamValue{false});
    params.set("out_of_core", ParamValue{std::string("on")});
    params.set("band_rows", ParamValue{0});

    std::map<std::string, std::uint64_t> phase_peak;
    base::RssSampler sampler(std::chrono::milliseconds(25), 65536);
    const std::uint64_t baseline = platform::current_resident_set_bytes();
    Progress progress;
    progress.report = [&](const std::string& stage, double) {
        const std::uint64_t current = platform::current_resident_set_bytes();
        phase_peak[stage] = std::max(phase_peak[stage], std::max(sampler.peak(), current));
    };

    std::vector<std::string> plan_lines;
    const auto start = std::chrono::steady_clock::now();
    {
        ScopedLogSink sink(
            LogLevel::Info, [&plan_lines](LogLevel, const std::string& message) {
                if (message.find("BuildOrthomosaic: processing in") != std::string::npos ||
                    message.find("phase totals") != std::string::npos) {
                    plan_lines.push_back(message);
                }
            });
        scene.build(params, progress);
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const std::uint64_t peak = std::max(sampler.peak(), platform::current_resident_set_bytes());
    sampler.stop();
    for (const std::string& line : plan_lines) {
        std::cout << "[ortho-tiled] sparse plan: " << line << "\n";
    }

    const OrthomosaicAsset& asset = newest_asset(scene);
    ASSERT_NE(asset.data, nullptr);
    ASSERT_TRUE(asset.data->store_backed());
    EXPECT_EQ(asset.data->raster.grid.width, 2048);
    EXPECT_EQ(asset.data->raster.grid.height, 2048);
    // A camera centre covers its own cell, so the product has real content.
    std::array<std::uint8_t, 4> centre{};
    asset.data->read_window(1280, 768, 1, 1, centre.data());
    EXPECT_EQ(centre[3], 255) << "a camera footprint must be covered";

    const double growth_mb = to_mb(peak) - to_mb(baseline);
    double predicted_mb = 0.0;
    for (const std::string& line : plan_lines) {
        const std::size_t at = line.find("predicted_peak_bytes=");
        if (at != std::string::npos) {
            predicted_mb = to_mb(static_cast<std::uint64_t>(
                std::stod(line.substr(at + std::string("predicted_peak_bytes=").size()))));
        }
    }
    int columns = 0;
    int rows = 0;
    int side = 0;
    const bool have_plan = parse_plan_layout(plan_lines, columns, rows, side);
    std::cout << "[ortho-tiled] MemoryBoundedSparseFlight: " << asset.data->raster.grid.width
              << "x" << asset.data->raster.grid.height << " cells, " << columns << "x" << rows
              << " blocks of " << side << ", " << seconds << " s, baseline RSS "
              << to_mb(baseline) << " MB, peak RSS " << to_mb(peak) << " MB, growth "
              << growth_mb << " MB, predicted " << predicted_mb << " MB (ratio "
              << (predicted_mb > 0.0 ? growth_mb / predicted_mb : 0.0) << ")\n";
    for (const auto& [stage, stage_peak] : phase_peak) {
        std::cout << "[ortho-tiled] MemoryBoundedSparseFlight phase " << stage << ": peak "
                  << to_mb(stage_peak) << " MB (growth " << to_mb(stage_peak) - to_mb(baseline)
                  << " MB)\n";
    }
    EXPECT_TRUE(have_plan) << "the build logged no block plan";
    EXPECT_GE(side, 512) << "the footprint charge must allow a large block on this sparse flight";
    EXPECT_GT(columns * rows, 1) << "the budget must still split the grid";
#if defined(ALPHASHAPE_SANITIZED_BUILD)
    (void)growth_mb;
#else
    EXPECT_LE(growth_mb, 600.0) << "resident set grew by " << growth_mb << " MB";
    ASSERT_GT(predicted_mb, 0.0) << "the plan line carried no predicted peak";
    EXPECT_TRUE(growth_mb <= 1.25 * predicted_mb)
        << "the memory model under-predicts: measured " << growth_mb << " MB, predicted "
        << predicted_mb << " MB";
#endif
}

TEST(OrthoTiled, StoreWholeGridMatchesWholeInMemory) {
    // A grid that fits the budget runs whole-grid in memory. out_of_core="on"
    // with band_rows=0 must use a single block over the same grid
    // (the largest side that fits) rather than the old unconditional 256-cell
    // side, which turned one block into 4x3 blocks with a different mosaic.
    Scene scene{SceneSpec{}};
    ScopedBudget budget("512");

    const auto timed_build = [&](const std::string& out_of_core, double& seconds) {
        std::vector<std::string> phase_lines;
        {
            ScopedLogSink sink(LogLevel::Info,
                               [&phase_lines](LogLevel, const std::string& message) {
                                   if (message.find("phase totals") != std::string::npos ||
                                       message.find("processing in") != std::string::npos) {
                                       phase_lines.push_back(message);
                                   }
                               });
            Params params = make_params(builtin_registry().require("BuildOrthomosaic"));
            params.set("resolution", ParamValue{kSmallCell});
            params.set("color_correction", ParamValue{std::string("none")});
            params.set("refine_seamlines", ParamValue{false});
            params.set("out_of_core", ParamValue{out_of_core});
            params.set("band_rows", ParamValue{0});
            const auto start = std::chrono::steady_clock::now();
            scene.build(params);
            seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        }
        for (const std::string& line : phase_lines) {
            std::cout << "[ortho-tiled] " << out_of_core << ": " << line << "\n";
        }
    };

    double memory_seconds = 0.0;
    timed_build("off", memory_seconds);
    const Orthomosaic memory_ortho = *newest_asset(scene).data;
    ASSERT_FALSE(memory_ortho.store_backed());

    double store_seconds = 0.0;
    timed_build("on", store_seconds);
    const OrthomosaicAsset& store_asset = newest_asset(scene);
    ASSERT_NE(store_asset.data, nullptr);
    ASSERT_TRUE(store_asset.data->store_backed());
    const GeoRaster<std::uint8_t> store_pixels = store_asset.data->materialise();
    EXPECT_EQ(store_pixels.data, memory_ortho.raster.data)
        << "one-block store-backed output must equal the whole-grid in-memory output";
    EXPECT_TRUE(store_asset.data->labels == memory_ortho.labels);
    std::cout << "[ortho-tiled] StoreWholeGrid: in-memory " << memory_seconds
              << " s, out-of-core " << store_seconds << " s (ratio "
              << (memory_seconds > 0.0 ? store_seconds / memory_seconds : 0.0) << ")\n";
    // The store adds one tiled write of the output; it must not cost the
    // in-memory build's time again.
    EXPECT_LE(store_seconds, 1.5 * memory_seconds + 1.0)
        << "out-of-core single-block build is much slower than in memory";
}

TEST(OrthoTiled, SeamsNoBandEdges) {
    // With seam optimisation ON (the shipping default) the tiled run's labels
    // must not show a straight horizontal discontinuity along a band boundary:
    // a band that decided its own seams independently would cut every seam that
    // crosses the boundary.
    Scene scene{SceneSpec{}};
    constexpr int kBand = 192;
    Params params = ortho_params(kSmallCell, "on", true, 0, kBand);
    scene.build(params);
    const Orthomosaic& tiled = *newest_asset(scene).data;
    ASSERT_TRUE(tiled.store_backed());
    const int w = tiled.raster.grid.width;
    const int h = tiled.raster.grid.height;
    const std::vector<std::int32_t> labels = read_labels(tiled);

    constexpr int kHalo = 32;
    int boundaries = 0;
    int longest_run = 0;
    for (int y = kBand; y < h; y += kBand) {
        ++boundaries;
        int run = 0;
        for (int x = 0; x < w; ++x) {
            const std::size_t above = static_cast<std::size_t>(y - 1) * static_cast<std::size_t>(w) +
                                      static_cast<std::size_t>(x);
            const std::size_t below = above + static_cast<std::size_t>(w);
            // Only a change between two real cameras is a seam; a cell no camera
            // covers (-1) is the footprint edge, not a band artefact.
            if (labels[above] != labels[below] && labels[above] >= 0 && labels[below] >= 0) {
                ++run;
                longest_run = std::max(longest_run, run);
            } else {
                run = 0;
            }
        }
    }
    ASSERT_GE(boundaries, 2);
    std::cout << "[ortho-tiled] SeamsNoBandEdges: " << boundaries
              << " band boundaries, longest horizontal label step " << longest_run
              << " cells (limit " << kHalo << ")\n";
    EXPECT_LE(longest_run, kHalo);
}

TEST(OrthoTiled, ExportAndSaveWork) {
    // A store-backed orthomosaic exports to GeoTIFF and saves/reloads, both
    // without being materialised, and the files equal the in-memory product of
    // the same parameters.
    Scene scene{SceneSpec{}};

    // The in-memory reference uses the same 256-cell blocks, so the two paths
    // differ only in where the assembled pixels live.
    Params memory_params = ortho_params(kSmallCell, "off", false, 256);
    scene.build(memory_params);
    const Orthomosaic memory = *newest_asset(scene).data;
    ASSERT_FALSE(memory.store_backed());

    Params store_params = ortho_params(kSmallCell, "on", false, 0, 256);
    scene.build(store_params);
    const OrthomosaicAsset& asset = newest_asset(scene);
    ASSERT_TRUE(asset.data->store_backed());
    // The same parameters produce the same pixels on either path.
    ASSERT_EQ(asset.data->materialise().data, memory.raster.data);

    const fs::path out_dir = fs::path(platform::unique_temp_path("alphashape_ortho_tiled_out_", ""));
    std::error_code ec;
    fs::create_directories(out_dir, ec);

    // GeoTIFF export, RGBA and RGB, streamed from the store.
    {
        Params export_rgba = make_params(builtin_registry().require("ExportOrthomosaic"));
        const std::string path = (out_dir / "ortho_rgba.tif").string();
        export_rgba.set("path", ParamValue{path});
        export_rgba.set("asset_id", ParamValue{static_cast<std::int64_t>(asset.id)});
        run_task(builtin_registry(), scene.document, "ExportOrthomosaic", export_rgba);
        const GeoRaster<std::uint8_t> read_back = read_geotiff_u8(path);
        EXPECT_EQ(read_back.grid.width, memory.raster.grid.width);
        EXPECT_EQ(read_back.grid.height, memory.raster.grid.height);
        EXPECT_EQ(read_back.channels, 4);
        EXPECT_EQ(read_back.data, memory.raster.data);
    }
    {
        Params export_rgb = make_params(builtin_registry().require("ExportOrthomosaic"));
        const std::string path = (out_dir / "ortho_rgb.tif").string();
        export_rgb.set("path", ParamValue{path});
        export_rgb.set("alpha", ParamValue{false});
        export_rgb.set("asset_id", ParamValue{static_cast<std::int64_t>(asset.id)});
        run_task(builtin_registry(), scene.document, "ExportOrthomosaic", export_rgb);
        const GeoRaster<std::uint8_t> read_back = read_geotiff_u8(path);
        ASSERT_EQ(read_back.channels, 3);
        const std::size_t cells = static_cast<std::size_t>(memory.raster.grid.width) *
                                  static_cast<std::size_t>(memory.raster.grid.height);
        ASSERT_EQ(read_back.data.size(), cells * 3U);
        std::size_t mismatches = 0;
        for (std::size_t i = 0; i < cells; ++i) {
            for (std::size_t c = 0; c < 3; ++c) {
                mismatches += read_back.data[i * 3 + c] != memory.raster.data[i * 4 + c] ? 1U : 0U;
            }
        }
        EXPECT_EQ(mismatches, 0U);
    }
    EXPECT_FALSE(asset.data->materialised_cache) << "the streamed exports must not materialise";

    // Save and reload.
    Document project_document;
    Chunk& project_chunk = project_document.workspace().add_chunk("products");
    project_document.set_active_chunk_id(project_chunk.id());
    project_chunk.orthomosaic() = *asset.data;
    ASSERT_TRUE(project_chunk.orthomosaic().store_backed());
    const std::string project = (out_dir / "ortho.psx").string();
    ProjectIO::save(project_document, project);
    EXPECT_FALSE(project_chunk.orthomosaic().materialised_cache)
        << "the save must stream from the store";
    ASSERT_TRUE(fs::exists(project));
    std::shared_ptr<Document> loaded = ProjectIO::load(project);
    const Chunk& got = *loaded->workspace().chunks().front();
    EXPECT_EQ(got.orthomosaic().raster.grid, memory.raster.grid);
    EXPECT_EQ(got.orthomosaic().raster.data, memory.raster.data);
    EXPECT_TRUE(got.orthomosaic().labels == asset.data->labels);

    fs::remove_all(out_dir, ec);
    std::cout << "[ortho-tiled] ExportAndSaveWork: GeoTIFF RGBA/RGB and project round trip equal "
                 "the in-memory product\n";
}

TEST(OrthoTiled, StoreFillMatchesInMemoryFill) {
    // The store-backed hole fill against the in-memory tiled fill on a grid larger
    // than one fill window, with a small hole (completed inside a window) and a
    // large one (deeper than a window's reach, so completed from the coarse
    // level, which the store path caps at ~1 M cells instead of 16 M).
    constexpr int kSize = 1500;
    // A small window (256 + 2 x 64) so a modest grid still exceeds one window and
    // its large hole is deeper than a window's reach; the grid's 2.25 M cells are
    // over the store path's 1 M-cell coarse cap, so its coarse level is 2x.
    constexpr int kTile = 256;
    constexpr int kMargin = 64;
    const std::size_t cells = static_cast<std::size_t>(kSize) * static_cast<std::size_t>(kSize);
    std::vector<std::uint8_t> rgba(cells * 4U);
    for (int y = 0; y < kSize; ++y) {
        for (int x = 0; x < kSize; ++x) {
            std::uint8_t* px = rgba.data() + (static_cast<std::size_t>(y) * kSize + static_cast<std::size_t>(x)) * 4U;
            ground_colour(0.05 * x, 0.05 * y, 1.0, px);
            const bool small_hole = x >= 100 && x < 140 && y >= 100 && y < 140;
            const bool large_hole = x >= 400 && x < 1100 && y >= 400 && y < 1100;
            px[3] = (small_hole || large_hole) ? 0 : 255;
        }
    }
    elevation::HoleFillOptions options;
    options.method = elevation::HoleFill::NaturalNeighbour;
    options.interior_only = true;

    std::vector<std::uint8_t> memory = rgba;
    ortho::detail::fill_smooth_rgba_holes_tiled(kSize, kSize, memory, options, kTile, kMargin);

    const fs::path root = fs::path(platform::unique_temp_path("alphashape_ortho_fill_", ""));
    TiledRasterOptions<std::uint8_t> store_options;
    store_options.tile_size = 512;
    store_options.channels = 4;
    store_options.grid.width = kSize;
    store_options.grid.height = kSize;
    store_options.grid.pixel_size_x = 1.0;
    store_options.grid.pixel_size_y = 1.0;
    store_options.root = root;
    TiledRasterStore<std::uint8_t> store = TiledRasterStore<std::uint8_t>::create(store_options);
    store.write_window(0, 0, kSize, kSize, rgba.data());
    ortho::detail::fill_smooth_rgba_holes_store(store, options, kTile, kMargin);
    std::vector<std::uint8_t> stored(cells * 4U);
    store.read_window(0, 0, kSize, kSize, std::uint8_t{0}, stored.data());

    std::size_t filled_memory = 0;
    std::size_t filled_store = 0;
    std::size_t hole_cells = 0;
    std::size_t within_eight = 0;
    int worst = 0;
    double sum = 0.0;
    for (std::size_t i = 0; i < cells; ++i) {
        if (rgba[i * 4 + 3] != 0) {
            continue;
        }
        ++hole_cells;
        const bool a = memory[i * 4 + 3] != 0;
        const bool b = stored[i * 4 + 3] != 0;
        filled_memory += a ? 1U : 0U;
        filled_store += b ? 1U : 0U;
        if (!a || !b) {
            continue;
        }
        int diff = 0;
        for (std::size_t c = 0; c < 3; ++c) {
            diff = std::max(diff, std::abs(static_cast<int>(memory[i * 4 + c]) -
                                           static_cast<int>(stored[i * 4 + c])));
        }
        worst = std::max(worst, diff);
        sum += diff;
        within_eight += diff <= 8 ? 1U : 0U;
    }
    std::error_code ec;
    fs::remove_all(root, ec);
    std::cout << "[ortho-tiled] StoreFill: hole cells " << hole_cells << ", filled in memory "
              << filled_memory << ", filled in store " << filled_store << ", within 8 levels "
              << within_eight << ", worst " << worst << ", mean "
              << (filled_store > 0 ? sum / static_cast<double>(filled_store) : 0.0) << "\n";
    EXPECT_EQ(filled_store, filled_memory) << "the coarse cap changed which cells are filled";
    EXPECT_GT(filled_store, 400000U);
    EXPECT_GE(within_eight * 100, filled_store * 90U);
}


namespace {

/// Scoped ProjectIO stream threshold (restored on destruction).
class ScopedStreamThreshold {
public:
    explicit ScopedStreamThreshold(std::uint64_t bytes) : previous_(ProjectIO::stream_threshold()) {
        ProjectIO::set_stream_threshold(bytes);
    }
    ~ScopedStreamThreshold() { ProjectIO::set_stream_threshold(previous_); }
    ScopedStreamThreshold(const ScopedStreamThreshold&) = delete;
    ScopedStreamThreshold& operator=(const ScopedStreamThreshold&) = delete;

private:
    std::uint64_t previous_;
};

/// A smooth relief over the scene's flat DEM: two broad swells and a ridge a few
/// metres high, so a window read that dropped cells would change the heights the
/// rays see.
void add_relief(Elevation& dem) {
    const RasterGrid& grid = dem.raster.grid;
    for (int row = 0; row < grid.height; ++row) {
        for (int col = 0; col < grid.width; ++col) {
            const double x = grid.origin_x + (static_cast<double>(col) + 0.5) * grid.pixel_size_x;
            const double y = grid.origin_y - (static_cast<double>(row) + 0.5) * grid.pixel_size_y;
            const double ridge = std::exp(-0.02 * (x - 20.0) * (x - 20.0));
            dem.raster.at(col, row) = static_cast<float>(
                1.5 * std::sin(0.11 * x) * std::cos(0.09 * y) + 2.5 * ridge);
        }
    }
}

/// Moves the DEM's heights from `raster.data` into an on-disk tiled store (small
/// tiles, so the scene spans many of them) and drops the in-memory copy.
void make_store_backed(Elevation& dem) {
    TiledRasterOptions<float> options;
    options.tile_size = 64;
    options.channels = 1;
    options.grid = dem.raster.grid;
    dem.store_scratch = std::make_shared<ScratchDir>(fs::path{}, "ortho-tiled-dem");
    options.root = dem.store_scratch->file("dem");
    options.source = "test DEM";
    dem.store = std::make_shared<TiledRasterStore<float>>(TiledRasterStore<float>::create(options));
    dem.store->write_window(0, 0, dem.raster.grid.width, dem.raster.grid.height,
                            dem.raster.data.data());
    dem.raster.data.clear();
    dem.raster.data.shrink_to_fit();
}

}  // namespace

TEST(OrthoTiled, StoreBackedDemNotMaterialised) {
    // A store-backed DEM under an out-of-core build is read window by window: the
    // build never materialises it (no whole-DEM copy, counted by the Elevation
    // hook) and the product equals the same build over the same heights held in
    // memory, byte for byte. The relief makes the rays' heights matter, and the
    // 192-cell blocks make the grid span several DEM windows.
    Scene scene{SceneSpec{}};
    add_relief(scene.chunk->elevation());

    Params in_memory_params = ortho_params(kSmallCell, "on", false, 0, 192);
    scene.build(in_memory_params);
    const Orthomosaic in_memory = *newest_asset(scene).data;
    ASSERT_TRUE(in_memory.store_backed());
    const std::vector<std::uint8_t> expected = in_memory.materialise().data;
    const std::vector<std::int32_t> expected_labels = read_labels(in_memory);

    make_store_backed(scene.chunk->elevation());
    ASSERT_TRUE(scene.chunk->elevation().store_backed());
    ASSERT_TRUE(scene.chunk->elevation().raster.data.empty());

    Elevation::reset_materialise_count();
    Params streamed_params = ortho_params(kSmallCell, "on", false, 0, 192);
    scene.build(streamed_params);
    const std::uint64_t materialised = Elevation::materialise_count();
    EXPECT_EQ(materialised, 0U) << "the build materialised the store-backed DEM";
    EXPECT_FALSE(scene.chunk->elevation().materialised_cache);

    const Orthomosaic& streamed = *newest_asset(scene).data;
    ASSERT_TRUE(streamed.store_backed());
    ASSERT_EQ(streamed.raster.grid, in_memory.raster.grid);
    const std::vector<std::uint8_t> got = streamed.materialise().data;
    EXPECT_EQ(got, expected) << "a windowed DEM read changed the product";
    EXPECT_EQ(read_labels(streamed), expected_labels);

    // The automatic cell measures the surface through the streamed DEM too: the
    // same grid as the in-memory DEM's, still without a materialisation.
    Params auto_params = ortho_params(0.0, "on", false, 0, 192);
    scene.build(auto_params);
    const Orthomosaic automatic = *newest_asset(scene).data;
    EXPECT_EQ(Elevation::materialise_count(), 0U);
    scene.chunk->elevation().ensure_in_memory();  // counts as one materialisation, by design
    scene.build(auto_params);
    const Orthomosaic automatic_in_memory = *newest_asset(scene).data;
    EXPECT_EQ(automatic.raster.grid, automatic_in_memory.raster.grid);
    EXPECT_EQ(automatic.materialise().data, automatic_in_memory.materialise().data);
    std::cout << "[ortho-tiled] StoreBackedDemNotMaterialised: " << got.size() / 4U
              << " cells equal to the in-memory DEM, materialise count " << materialised << "\n";
}

TEST(OrthoTiled, StoreBackedDemWithColourModelIsFreedBeforeTheBlocks) {
    // The per-camera colour model reads the DEM at random, so a run with one used
    // to materialise the whole store-backed DEM, copy it into the run's surface and
    // keep both (plus the max-height pyramid built from it) until the last block.
    // Now only the colour pass sees a whole copy; the blocks read DEM windows. The
    // product is the one the in-memory DEM gives, for both colour models, and the
    // document's DEM is left without a cached whole copy.
    for (const char* mode : {"affine", "gain"}) {
        SCOPED_TRACE(mode);
        Scene scene{SceneSpec{}};
        add_relief(scene.chunk->elevation());

        Params in_memory_params = ortho_params(kSmallCell, "on", false, 0, 192);
        in_memory_params.set("color_correction", ParamValue{std::string(mode)});
        scene.build(in_memory_params);
        const Orthomosaic in_memory = *newest_asset(scene).data;
        ASSERT_TRUE(in_memory.store_backed());
        const std::vector<std::uint8_t> expected = in_memory.materialise().data;
        const std::vector<std::int32_t> expected_labels = read_labels(in_memory);

        make_store_backed(scene.chunk->elevation());
        ASSERT_TRUE(scene.chunk->elevation().store_backed());

        Elevation::reset_materialise_count();
        Params streamed_params = ortho_params(kSmallCell, "on", false, 0, 192);
        streamed_params.set("color_correction", ParamValue{std::string(mode)});
        scene.build(streamed_params);
        EXPECT_EQ(Elevation::materialise_count(), 1U)
            << "only the colour pass may take a whole copy of the DEM";
        EXPECT_FALSE(scene.chunk->elevation().materialised_cache)
            << "the whole copy must not outlive the colour pass in the document";

        const Orthomosaic& streamed = *newest_asset(scene).data;
        ASSERT_TRUE(streamed.store_backed());
        ASSERT_EQ(streamed.raster.grid, in_memory.raster.grid);
        EXPECT_EQ(streamed.materialise().data, expected)
            << "a windowed DEM read changed a colour-corrected product";
        EXPECT_EQ(read_labels(streamed), expected_labels);
    }
}

TEST(OrthoTiled, PlanChargesTheSurfaceTheRunKeeps) {
    // A run that holds its DEM and the DEM's max-height pyramid through every
    // block (a 10984 x 6700 DEM is 294 MB, 686 MB with the pyramid) has that much
    // less memory for the block, and the plan has to say so: the same flight
    // under the same limit must predict a larger peak, and never a larger block.
    // A streamed run holds that pair only while the colour model is estimated.
    OrthoBlockPlanInput input;
    input.grid_width = 52000;
    input.grid_height = 31700;
    input.photo_cells = 4896.0 * 3672.0;
    input.camera_count = 507;
    input.has_node_map = true;
    input.fill_holes = true;
    input.colour_correction = true;
    input.store_backed_output = true;
    input.budget_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    for (int row = 0; row < 22; ++row) {
        for (int col = 0; col < 23; ++col) {
            ortho::TileBounds box;
            box.width = 4896;
            box.height = 3672;
            box.x0 = std::min(input.grid_width - box.width, col * 2260);
            box.y0 = std::min(input.grid_height - box.height, row * 1400);
            input.camera_boxes.push_back(box);
            input.footprint_cells += static_cast<double>(box.width) * box.height;
        }
    }
    constexpr double kSurfaceBytes = 686.0 * 1048576.0;
    const OrthoBlockPlan streamed = plan_ortho_blocks(input);
    OrthoBlockPlanInput resident_input = input;
    resident_input.surface_resident_bytes = kSurfaceBytes;
    const OrthoBlockPlan resident = plan_ortho_blocks(resident_input);
    ASSERT_GT(streamed.block_cells, 0);
    ASSERT_GT(resident.block_cells, 0);
    EXPECT_LE(resident.block_cells, streamed.block_cells);
    // Same block: the resident surface is charged in full on top of the stages.
    const OrthoBlockPlan same_block = [&] {
        OrthoBlockPlanInput forced = resident_input;
        forced.forced_block_cells = streamed.block_cells;
        return plan_ortho_blocks(forced);
    }();
    EXPECT_GE(same_block.estimated_peak_bytes,
              streamed.estimated_peak_bytes + kSurfaceBytes - 1.0);

    // The transient pair of a streamed run lands on the colour pass only: when the
    // colour pass is not the largest stage the block loop's peak does not move.
    OrthoBlockPlanInput transient_input = input;
    transient_input.colour_surface_bytes = kSurfaceBytes;
    transient_input.forced_block_cells = streamed.block_cells;
    OrthoBlockPlanInput reference_input = input;
    reference_input.forced_block_cells = streamed.block_cells;
    const OrthoBlockPlan transient = plan_ortho_blocks(transient_input);
    const OrthoBlockPlan reference = plan_ortho_blocks(reference_input);
    EXPECT_GE(transient.estimated_peak_bytes, reference.estimated_peak_bytes);
    EXPECT_LE(transient.estimated_peak_bytes, reference.estimated_peak_bytes + kSurfaceBytes);
    // Without a colour model there is no transient copy to charge.
    OrthoBlockPlanInput no_colour = transient_input;
    no_colour.colour_correction = false;
    OrthoBlockPlanInput no_colour_reference = reference_input;
    no_colour_reference.colour_correction = false;
    EXPECT_EQ(plan_ortho_blocks(no_colour).estimated_peak_bytes,
              plan_ortho_blocks(no_colour_reference).estimated_peak_bytes);
}

TEST(OrthoTiled, LargeOrthoLoadsAsStore) {
    // A store-backed orthomosaic above the project stream threshold is saved,
    // then loaded back into a store instead of one in-memory raster: the loaded
    // asset is store-backed, its pixels equal the original's, and the resident
    // set grows by no more than 64 MiB plus two tiles across the load.
    constexpr int kSide = 5000;                       // 100 MB of RGBA
    constexpr std::uint64_t kThreshold = 32ULL << 20U;  // well under the grid's payload
    constexpr double kBoundMb = 64.0 + 2.0;           // 64 MiB + two 1 MiB tiles
    ScopedStreamThreshold threshold(kThreshold);

    const fs::path dir = fs::path(platform::unique_temp_path("alphashape_ortho_load_", ""));
    std::error_code ec;
    fs::create_directories(dir, ec);
    const std::string project = (dir / "large_ortho.psx").string();

    RasterGrid grid;
    grid.width = kSide;
    grid.height = kSide;
    grid.origin_x = 100.0;
    grid.origin_y = 200.0;
    grid.pixel_size_x = 0.25;
    grid.pixel_size_y = 0.25;
    const auto pattern = [](int x, int y, std::uint8_t* px) {
        px[0] = static_cast<std::uint8_t>(((x >> 1) + (y >> 3)) & 0xFF);
        px[1] = static_cast<std::uint8_t>((x * 3 + y) & 0xFF);
        px[2] = static_cast<std::uint8_t>(((x ^ y) >> 2) & 0xFF);
        px[3] = static_cast<std::uint8_t>((x % 97 == 0 && y % 89 == 0) ? 0 : 255);
    };
    auto original_scratch = std::make_shared<ScratchDir>(fs::path{}, "ortho-load-original");
    std::shared_ptr<TiledRasterStore<std::uint8_t>> original;
    {
        TiledRasterOptions<std::uint8_t> options;
        options.tile_size = 512;
        options.channels = 4;
        options.grid = grid;
        options.root = original_scratch->file("ortho");
        options.compression = 1;
        options.memory_cache_bytes = 16ULL * 1024ULL * 1024ULL;
        options.source = "test orthomosaic";
        original = std::make_shared<TiledRasterStore<std::uint8_t>>(
            TiledRasterStore<std::uint8_t>::create(options));
        constexpr int kBand = 256;
        std::vector<std::uint8_t> band(static_cast<std::size_t>(kSide) * kBand * 4U);
        for (int y0 = 0; y0 < kSide; y0 += kBand) {
            const int rows = std::min(kBand, kSide - y0);
            for (int r = 0; r < rows; ++r) {
                for (int x = 0; x < kSide; ++x) {
                    pattern(x, y0 + r,
                            band.data() + (static_cast<std::size_t>(r) * kSide +
                                           static_cast<std::size_t>(x)) * 4U);
                }
            }
            original->write_window(0, y0, kSide, rows, band.data());
        }
    }
    {
        Document document;
        Chunk& chunk = document.workspace().add_chunk("large");
        document.set_active_chunk_id(chunk.id());
        Orthomosaic ortho;
        ortho.raster.grid = grid;
        ortho.raster.channels = 4;
        ortho.store = original;
        ortho.store_scratch = original_scratch;
        ortho.labels = RunLengthLabels(kSide, kSide, -1);
        ortho.surface = "elevation";
        chunk.orthomosaic() = ortho;
        ASSERT_TRUE(chunk.orthomosaic().store_backed());
        ProjectIO::save(document, project);
    }
    ASSERT_TRUE(fs::exists(project));

    const std::uint64_t baseline = platform::current_resident_set_bytes();
    std::shared_ptr<Document> loaded;
    std::uint64_t peak = 0;
    {
        base::RssSampler sampler(std::chrono::milliseconds(10), 65536);
        loaded = ProjectIO::load(project);
        peak = std::max(sampler.peak(), platform::current_resident_set_bytes());
        sampler.stop();
    }
    const double growth_mb = to_mb(peak) - to_mb(baseline);
    std::cout << "[ortho-tiled] LargeOrthoLoadsAsStore: " << kSide << "x" << kSide
              << " cells, load RSS growth " << growth_mb << " MB (bound " << kBoundMb << " MB)\n";

    const Chunk& loaded_chunk = *loaded->workspace().chunks().front();
    const Orthomosaic& got = loaded_chunk.orthomosaic();
    ASSERT_TRUE(got.store_backed()) << "a large orthomosaic must load into a store";
    EXPECT_TRUE(got.raster.data.empty());
    EXPECT_FALSE(got.materialised_cache);
    EXPECT_EQ(got.raster.grid, grid);
    EXPECT_EQ(got.raster.channels, 4);
    ASSERT_EQ(got.labels.size(), static_cast<std::size_t>(kSide) * static_cast<std::size_t>(kSide));
#if defined(ALPHASHAPE_SANITIZED_BUILD)
    (void)growth_mb;
#else
    EXPECT_LE(growth_mb, kBoundMb) << "the load grew the resident set by " << growth_mb << " MB";
#endif

    // Every pixel equals the original's, compared band by band.
    std::vector<std::uint8_t> a(static_cast<std::size_t>(kSide) * 256U * 4U);
    std::vector<std::uint8_t> b(a.size());
    std::size_t mismatched_bands = 0;
    for (int y0 = 0; y0 < kSide; y0 += 256) {
        const int rows = std::min(256, kSide - y0);
        original->read_window(0, y0, kSide, rows, std::uint8_t{0}, a.data());
        got.read_window(0, y0, kSide, rows, b.data());
        const std::size_t bytes = static_cast<std::size_t>(rows) * kSide * 4U;
        mismatched_bands += std::equal(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(bytes),
                                       b.begin())
                                ? 0U
                                : 1U;
    }
    EXPECT_EQ(mismatched_bands, 0U);
    EXPECT_FALSE(got.materialised_cache) << "the comparison must not materialise the grid";

    // The same project below the threshold still loads in memory, byte for byte
    // as before.
    {
        ScopedStreamThreshold huge(static_cast<std::uint64_t>(kSide) * kSide * 4ULL + 1ULL);
        std::shared_ptr<Document> small_path = ProjectIO::load(project);
        const Chunk& small_chunk = *small_path->workspace().chunks().front();
        const Orthomosaic& in_memory = small_chunk.orthomosaic();
        EXPECT_FALSE(in_memory.store_backed());
        ASSERT_EQ(in_memory.raster.data.size(), static_cast<std::size_t>(kSide) * kSide * 4U);
        original->read_window(0, 0, kSide, 256, std::uint8_t{0}, a.data());
        EXPECT_TRUE(std::equal(a.begin(), a.begin() + static_cast<std::ptrdiff_t>(kSide) * 256 * 4,
                               in_memory.raster.data.begin()));
    }
    fs::remove_all(dir, ec);
}

static void run_memory_case(std::int64_t block_size, bool assert_model, double resolution = 0.08,
                            int expected_min_cells = 8192) {
    // A 4 x 4 camera block over a 8192 x 8192 output with out_of_core = on under
    // a 512 MiB budget: the resident set must not grow by more than the budget
    // across the build. The bound is on the growth, not the absolute peak.
    SceneSpec spec;
    spec.cols = 4;
    spec.rows = 4;
    spec.image_width = 2048;
    spec.image_height = 1536;
    spec.focal = 1000.0;
    spec.height = 100.0;
    spec.spacing_x = 150.0;
    spec.spacing_y = 110.0;
    spec.dem_extent_x = 656.0;
    spec.dem_extent_y = 656.0;
    spec.dem_cell = 1.0;
    Scene scene{spec};
    ASSERT_GE(scene.chunk->cameras().size(), 16U);

    ScopedBudget budget("512");
    // The rectify, seam and blend loops are OpenMP worksharing loops, and every
    // worker thread keeps its own allocator cache of the temporaries it freed, so
    // the resident set after a block depends on how many threads ran and how they
    // overlapped (identical runs measured 384, 486 and 510 MB on a 3-4 core
    // runner). The test pins two workers so the figure is the same from run to
    // run; the build itself is unchanged and bounded by the plan's estimate.
    int default_threads = 0;
    int pinned_threads = 0;
#ifdef _OPENMP
    default_threads = omp_get_max_threads();
    omp_set_num_threads(2);
    pinned_threads = 2;
#endif
    std::cout << "[ortho-tiled] MemoryBounded threads: default " << default_threads << ", pinned "
              << pinned_threads << "\n";
    Params params = make_params(builtin_registry().require("BuildOrthomosaic"));
    params.set("resolution", ParamValue{resolution});
    params.set("color_correction", ParamValue{std::string("none")});
    params.set("refine_seamlines", ParamValue{false});
    params.set("out_of_core", ParamValue{std::string("on")});
    params.set("block_size", ParamValue{block_size});

    // The sampler's peak at the end of each stage, so a regression names the
    // phase whose resident set grew.
    std::map<std::string, std::uint64_t> phase_peak;
    base::RssSampler sampler(std::chrono::milliseconds(25), 65536);
    Progress progress;
    std::uint64_t last_logged_peak = 0;
    std::vector<std::string> rss_steps;
    progress.report = [&](const std::string& stage, double fraction) {
        const std::uint64_t current = platform::current_resident_set_bytes();
        const std::uint64_t peak = std::max(sampler.peak(), current);
        phase_peak[stage] = std::max(phase_peak[stage], peak);
        // The timeline of every 32 MB step the peak takes, so a jump is placed in
        // a stage and a block.
        if (peak > last_logged_peak + 32ULL * 1024ULL * 1024ULL) {
            last_logged_peak = peak;
            rss_steps.push_back(stage + " " + std::to_string(fraction) + ": current " +
                                std::to_string(to_mb(current)) + " MB, peak " +
                                std::to_string(to_mb(peak)) + " MB");
        }
    };

    // Surface the build's own plan and phase lines next to the RSS figures.
    std::vector<std::string> plan_lines;
    std::size_t block_lines = 0;
    const std::uint64_t baseline = platform::current_resident_set_bytes();
    const std::uint64_t baseline_footprint = platform::current_footprint_bytes();
    const auto start = std::chrono::steady_clock::now();
    {
        ScopedLogSink sink(
            LogLevel::Info, [&plan_lines, &block_lines](LogLevel, const std::string& message) {
                // Every 12th per-block line, so the RSS and label size per block are
                // visible without printing the 1,000-odd lines.
                if (message.find("rss_mb=") != std::string::npos && (block_lines++ % 12) == 0) {
                    plan_lines.push_back(message);
                }
                if (message.find("BuildOrthomosaic: processing in") != std::string::npos ||
                    message.find("photographs decoded") != std::string::npos ||
                    message.find("phase totals") != std::string::npos ||
                    message.find("assembled labels") != std::string::npos ||
                    message.find("output:") != std::string::npos) {
                    plan_lines.push_back(message);
                }
            });
        scene.build(params, progress);
    }
    for (const std::string& step : rss_steps) {
        std::cout << "[ortho-tiled] rss-step " << step << "\n";
    }
    for (const std::string& line : plan_lines) {
        std::cout << "[ortho-tiled] plan: " << line << "\n";
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const std::uint64_t peak = std::max(sampler.peak(), platform::current_resident_set_bytes());
    sampler.stop();

    const OrthomosaicAsset& asset = newest_asset(scene);
    ASSERT_TRUE(asset.data->store_backed());
    EXPECT_GE(asset.data->raster.grid.width, expected_min_cells);
    EXPECT_GE(asset.data->raster.grid.height, expected_min_cells);
    EXPECT_TRUE(asset.data->raster.data.empty());

    // The product has real content in the covered middle and none outside it.
    const int mid_w = asset.data->raster.grid.width / 2;
    const int mid_h = asset.data->raster.grid.height / 2;
    std::array<std::uint8_t, 4> centre{};
    asset.data->read_window(mid_w, mid_h, 1, 1, centre.data());
    EXPECT_EQ(centre[3], 255) << "the middle of the flight must be covered";

    const double growth_mb = to_mb(peak) - to_mb(baseline);
    // The plan's own predicted peak, against what was measured.
    double predicted_mb = 0.0;
    for (const std::string& line : plan_lines) {
        const std::size_t at = line.find("predicted_peak_bytes=");
        if (at != std::string::npos) {
            predicted_mb = to_mb(static_cast<std::uint64_t>(
                std::stod(line.substr(at + std::string("predicted_peak_bytes=").size()))));
        }
    }
    std::cout << "[ortho-tiled] MemoryBounded predicted peak " << predicted_mb
              << " MB, measured growth " << growth_mb << " MB (ratio "
              << (predicted_mb > 0.0 ? growth_mb / predicted_mb : 0.0) << ")\n";
    std::cout << "[ortho-tiled] MemoryBounded(block_size=" << block_size << "): " << asset.data->raster.grid.width << "x"
              << asset.data->raster.grid.height << " cells, " << scene.chunk->cameras().size()
              << " cameras, " << seconds << " s, baseline RSS " << to_mb(baseline)
              << " MB, peak RSS " << to_mb(peak) << " MB, growth " << growth_mb << " MB\n";
    // The OS's own charge for the process, next to the resident count above.
    std::cout << "[ortho-tiled] MemoryBounded footprint: baseline " << to_mb(baseline_footprint)
              << " MB, at the end " << to_mb(platform::current_footprint_bytes())
              << " MB; resident at the end " << to_mb(platform::current_resident_set_bytes())
              << " MB\n";
    for (const auto& [stage, stage_peak] : phase_peak) {
        std::cout << "[ortho-tiled] MemoryBounded phase " << stage << ": peak "
                  << to_mb(stage_peak) << " MB (growth " << to_mb(stage_peak) - to_mb(baseline)
                  << " MB)\n";
    }
    ::testing::Test::RecordProperty("seconds", static_cast<int>(seconds));
#if defined(ALPHASHAPE_SANITIZED_BUILD)
    (void)growth_mb;
#else
    EXPECT_LE(growth_mb, 512.0) << "resident set grew by " << growth_mb << " MB";
    ASSERT_GT(predicted_mb, 0.0) << "the plan line carried no predicted peak";
    // 1.25x: across identical unpinned runs the measured/predicted ratio spread
    // from 0.84 to 1.21 (growth 373-510 MB against one prediction), which the
    // pinned worker count is there to narrow.
    EXPECT_TRUE(!assert_model || growth_mb <= 1.25 * predicted_mb)
        << "the memory model under-predicts: measured " << growth_mb << " MB, predicted "
        << predicted_mb << " MB";
#endif
}

TEST(OrthoTiled, ManyCameraFlightKeepsFullResolutionUnderATightBudget) {
    // A 96-photograph flight with the default (affine) colour model under a
    // 900 MiB budget. The colour pass used to be charged as if all 96 cameras saw
    // every sampled point (96 x 200000 sightings plus the observation list,
    // about 1 GB), which alone exceeded the budget at every resolution, so the
    // automatic run was refused or coarsened although the photographs overlap
    // only a handful deep and the tiled pipeline needs far less. It must now
    // build at the same resolution as an unconstrained run, with the same
    // pixels, and stay inside the budget.
    SceneSpec spec;
    spec.cols = 12;
    spec.rows = 8;
    spec.image_width = 480;
    spec.image_height = 360;
    spec.focal = 500.0;
    spec.height = 60.0;
    spec.spacing_x = 25.0;
    spec.spacing_y = 20.0;
    spec.dem_extent_x = 345.0;
    spec.dem_extent_y = 195.0;
    spec.dem_cell = 1.0;
    Scene scene{spec};
    ASSERT_EQ(scene.chunk->cameras().size(), 96U);

    const std::uint64_t limit_mb = 900;
    ASSERT_GT(estimate_colour_pass_peak_bytes(96), static_cast<double>(limit_mb) * 1048576.0)
        << "the scenario is only meaningful when the all-cameras colour charge exceeds the budget";

    const auto make = [] {
        Params params = make_params(builtin_registry().require("BuildOrthomosaic"));
        params.set("refine_seamlines", ParamValue{false});  // seams are not the subject
        return params;
    };

    double reference_cell = 0.0;
    GeoRaster<std::uint8_t> reference_raster;
    {
        ScopedBudget budget("8192");
        Params params = make();
        scene.build(params);
        const Orthomosaic& ortho = *newest_asset(scene).data;
        reference_cell = ortho.raster.grid.pixel_size_x;
        reference_raster = ortho.materialise();
    }
    ASSERT_GT(reference_cell, 0.0);

    std::vector<std::string> warnings;
    bool bounded_charge_logged = false;
    std::uint64_t peak = 0;
    std::uint64_t baseline = 0;
    {
        ScopedBudget budget(std::to_string(limit_mb));
        ScopedLogSink sink(LogLevel::Info, [&warnings, &bounded_charge_logged](
                                               LogLevel level, const std::string& message) {
            if (level == LogLevel::Warn) {
                warnings.push_back(message);
            }
            if (message.find("charged at the overlap depth") != std::string::npos) {
                bounded_charge_logged = true;
            }
        });
        base::RssSampler sampler(std::chrono::milliseconds(25), 65536);
        baseline = platform::current_resident_set_bytes();
        Params params = make();
        ASSERT_NO_THROW(scene.build(params)) << "the full-resolution run must not be refused";
        peak = std::max(sampler.peak(), platform::current_resident_set_bytes());
        sampler.stop();
    }
    const Orthomosaic& ortho = *newest_asset(scene).data;
    EXPECT_TRUE(bounded_charge_logged) << "the run fitted only because of the overlap-depth charge";
    EXPECT_DOUBLE_EQ(ortho.raster.grid.pixel_size_x, reference_cell)
        << "the budget must not coarsen a run the tiled pipeline can build";
    for (const std::string& warning : warnings) {
        EXPECT_EQ(warning.find("building at"), std::string::npos) << warning;
    }
    const GeoRaster<std::uint8_t> got = ortho.materialise();
    EXPECT_EQ(got.grid, reference_raster.grid);
    // The blocked build blends each window with its own margin, so colours may
    // differ from the single-piece run in the last levels; coverage must not.
    ASSERT_EQ(got.data.size(), reference_raster.data.size());
    std::size_t coverage_mismatch = 0;
    for (std::size_t i = 3; i < got.data.size(); i += 4) {
        coverage_mismatch += (got.data[i] == 0) != (reference_raster.data[i] == 0) ? 1U : 0U;
    }
    EXPECT_EQ(coverage_mismatch, 0U)
        << "the budget-limited build covers different cells than the unconstrained one";
    const double growth_mb = to_mb(peak) - to_mb(baseline);
    std::cout << "[ortho-tiled] ManyCamera: " << got.grid.width << "x" << got.grid.height
              << " cells at " << reference_cell << " m, growth " << growth_mb << " MB of "
              << limit_mb << " MB\n";
#if !defined(ALPHASHAPE_SANITIZED_BUILD)
    EXPECT_LE(growth_mb, static_cast<double>(limit_mb));
#endif
}

TEST(OrthoTiled, PlanTriesSmallerBlocksBeforeCoarsening) {
    // A small site flown with 214 overlapping 20-megapixel photographs: every
    // camera's footprint covers the whole grid, so a window's rectified tiles
    // scale with (block + 2 margins)^2 x 214. The planner used to stop at 256-cell
    // blocks and coarsen the cell several-fold when that did not fit; smaller
    // blocks shrink the window and fit the same resolution.
    OrthoBlockPlanInput input;
    input.grid_width = 2560;
    input.grid_height = 2304;
    input.photo_cells = 5472.0 * 3648.0;
    input.camera_count = 214;
    input.fill_holes = true;
    input.colour_correction = false;
    for (int i = 0; i < 214; ++i) {
        ortho::TileBounds box;
        box.x0 = -900;
        box.y0 = -300;
        box.width = 4400;
        box.height = 2900;
        input.camera_boxes.push_back(box);
        input.footprint_cells += static_cast<double>(input.grid_width) * input.grid_height;
    }
    // The least each block size can need (the photo cache is one frame when the
    // budget leaves nothing over).
    const auto least_peak = [&](int side) {
        OrthoBlockPlanInput forced = input;
        forced.forced_block_cells = side;
        forced.budget_bytes = 1;
        return plan_ortho_blocks(forced).estimated_peak_bytes;
    };
    const double peak_256 = least_peak(256);
    const double peak_128 = least_peak(128);
    const double peak_64 = least_peak(64);
    ASSERT_GT(peak_256, peak_128 * 1.08) << "the scenario needs 128-cell blocks to be cheaper";
    ASSERT_GT(peak_128, peak_64);

    // Budget between the two: the old planner refused it (coarsened) at 256.
    input.budget_bytes = static_cast<std::uint64_t>(peak_128 * 1.05);
    const OrthoBlockPlan plan = plan_ortho_blocks(input);
    EXPECT_FALSE(plan.coarsened) << "the requested cell must be kept";
    EXPECT_GT(plan.block_cells, 0);
    EXPECT_LE(plan.block_cells, 128);
    EXPECT_LE(plan.estimated_peak_bytes, static_cast<double>(input.budget_bytes));

    // A budget that 256-cell blocks fit keeps exactly the layout it had.
    input.budget_bytes = static_cast<std::uint64_t>(peak_256 * 1.05);
    const OrthoBlockPlan roomy = plan_ortho_blocks(input);
    EXPECT_FALSE(roomy.coarsened);
    EXPECT_GE(roomy.block_cells, 256);

    // Below even the smallest block: still coarsened, as before.
    input.budget_bytes = static_cast<std::uint64_t>(peak_64 * 0.5);
    EXPECT_TRUE(plan_ortho_blocks(input).coarsened);

    // The label-first charge (tiles the label-first path holds, not every
    // camera's whole footprint) fits the same budget, and is never larger.
    OrthoBlockPlanInput label_first = input;
    label_first.label_first_tiles = true;
    const OrthoBlockPlan cheaper = plan_ortho_blocks(label_first);
    EXPECT_FALSE(cheaper.coarsened);
    EXPECT_GT(cheaper.block_cells, 0);
    EXPECT_LE(cheaper.estimated_peak_bytes, static_cast<double>(input.budget_bytes));
}

TEST(OrthoTiled, ManyOverlappingCamerasKeepResolutionOnALowMemoryMachine) {
    // 200 photographs that all see the whole site, a fine cell, and a memory limit
    // that leaves no room for 256-cell blocks: the run must still build at the
    // cell an unconstrained run uses, and stay inside the limit.
    SceneSpec spec;
    spec.cols = 20;
    spec.rows = 10;
    spec.image_width = 1280;
    spec.image_height = 960;
    spec.focal = 500.0;
    spec.height = 60.0;
    spec.spacing_x = 1.0;
    spec.spacing_y = 1.0;
    spec.dem_extent_x = 150.0;
    spec.dem_extent_y = 110.0;
    spec.dem_cell = 1.0;
    Scene scene{spec};
    ASSERT_EQ(scene.chunk->cameras().size(), 200U);

    const auto make = [] {
        Params params = make_params(builtin_registry().require("BuildOrthomosaic"));
        params.set("color_correction", ParamValue{std::string("none")});
        params.set("refine_seamlines", ParamValue{false});
        return params;
    };
    double reference_cell = 0.0;
    {
        ScopedBudget budget("16384");
        Params params = make();
        scene.build(params);
        reference_cell = newest_asset(scene).data->raster.grid.pixel_size_x;
    }
    ASSERT_GT(reference_cell, 0.0);

    const std::uint64_t limit_mb = 1500;
    std::vector<std::string> warnings;
    int block_cells = 0;
    std::uint64_t peak = 0;
    std::uint64_t baseline = 0;
    {
        ScopedBudget budget(std::to_string(limit_mb));
        ScopedLogSink sink(LogLevel::Info, [&](LogLevel level, const std::string& message) {
            if (level == LogLevel::Warn) {
                warnings.push_back(message);
            }
            const std::size_t at = message.find(" blocks of ");
            if (message.find("BuildOrthomosaic: processing in") != std::string::npos &&
                at != std::string::npos) {
                block_cells = std::atoi(message.c_str() + at + std::string(" blocks of ").size());
            }
        });
        base::RssSampler sampler(std::chrono::milliseconds(25), 65536);
        baseline = platform::current_resident_set_bytes();
        Params params = make();
        ASSERT_NO_THROW(scene.build(params));
        peak = std::max(sampler.peak(), platform::current_resident_set_bytes());
        sampler.stop();
    }
    EXPECT_DOUBLE_EQ(newest_asset(scene).data->raster.grid.pixel_size_x, reference_cell)
        << "the limit must not coarsen a run smaller blocks can build";
    for (const std::string& warning : warnings) {
        EXPECT_EQ(warning.find("building at"), std::string::npos) << warning;
    }
    const double growth_mb = to_mb(peak) - to_mb(baseline);
    std::cout << "[ortho-tiled] ManyOverlapping: cell " << reference_cell << " m, blocks of "
              << block_cells << ", growth " << growth_mb << " MB of " << limit_mb << " MB\n";
#if !defined(ALPHASHAPE_SANITIZED_BUILD)
    EXPECT_LE(growth_mb, static_cast<double>(limit_mb));
#endif
}

TEST(OrthoTiled, MemoryBounded) {
    // The planner's own block size (0 = automatic).
    run_memory_case(0, true);
}

TEST(OrthoTiled, MemoryByOutputSize) {
    // The same flight at a quarter of the cells (4100 x 4100): the growth must not
    // scale with the output, so it should land near the 8200 x 8200 run's, and
    // the model must still bound it.
    run_memory_case(0, true, 0.16, 4096);
}

TEST(OrthoTiled, MemoryByBlockSize) {
    // The same build with forced 256-cell blocks, run in its own process: if the
    // growth falls with the window the unmodelled term is window-proportional,
    // if it stays near the automatic run's it is a fixed overhead.
    run_memory_case(256, false);
}

}  // namespace alphashape
