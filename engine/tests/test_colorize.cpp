#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <Eigen/Core>

#include "base/utils/error.hpp"
#include "common/algorithm/point_cloud/colorize.hpp"
#include "common/commands/command.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "image/image.hpp"
#include "model/camera/calibration.hpp"
#include "perf_gate.hpp"

using namespace alphashape;

namespace {

constexpr int kWidth = 200;
constexpr int kHeight = 150;
constexpr double kFocal = 200.0;

std::uint8_t clamp_byte(double value) {
    return static_cast<std::uint8_t>(std::clamp(std::lround(value), 0L, 255L));
}

/// The texture painted on the plane z = 0: linear in x and y, so a bilinear
/// sample of a rendering of it is exact up to byte rounding.
Eigen::Vector3d plane_texture(double x, double y) {
    return Eigen::Vector3d(128.0 + 40.0 * x, 128.0 + 40.0 * y, 90.0);
}

/// A camera at (cx, cy, -distance) looking along +z.
cloud::ColorView make_view(double cx, double cy, double distance, int width = kWidth,
                           int height = kHeight, double focal = kFocal) {
    cloud::ColorView view;
    view.calibration = Calibration::initial(CameraType::Frame, width, height, focal);
    view.R = Eigen::Matrix3d::Identity();
    view.t = Eigen::Vector3d(-cx, -cy, distance);
    return view;
}

/// Renders the textured plane z = 0 as seen from `view`.
Image render_plane(const cloud::ColorView& view) {
    const Eigen::Vector3d centre = -view.R.transpose() * view.t;
    const int w = view.calibration.width;
    const int h = view.calibration.height;
    Image image(w, h, 3);
    const double depth = -centre.z();
    for (int j = 0; j < h; ++j) {
        for (int i = 0; i < w; ++i) {
            const double x = centre.x() + (i + 0.5 - 0.5 * w) * depth / view.calibration.f;
            const double y = centre.y() + (j + 0.5 - 0.5 * h) * depth / view.calibration.f;
            const Eigen::Vector3d rgb = plane_texture(x, y);
            for (int c = 0; c < 3; ++c) {
                image.at(i, j, c) = clamp_byte(rgb[c]);
            }
        }
    }
    return image;
}

PointCloud plane_grid(double half, double step) {
    PointCloud cloud;
    for (double y = -half; y <= half + 1e-9; y += step) {
        for (double x = -half; x <= half + 1e-9; x += step) {
            cloud.points.emplace_back(x, y, 0.0);
        }
    }
    return cloud;
}

}  // namespace

TEST(ColorizePointCloud, MatchesSourceOnPlane) {
    const PointCloud cloud = plane_grid(1.2, 0.05);
    const std::vector<cloud::ColorView> views = {make_view(-0.3, 0.0, 5.0),
                                                 make_view(0.3, 0.1, 5.0),
                                                 make_view(0.0, -0.2, 6.0),
                                                 make_view(0.2, 0.2, 4.5)};
    const cloud::ColorizeResult result = cloud::colorize_from_views(
        cloud, views, [&](std::size_t i) { return render_plane(views[i]); },
        cloud::ColorizeOptions{});
    ASSERT_EQ(result.colours.size(), cloud.points.size() * 3);
    double total = 0.0;
    for (std::size_t i = 0; i < cloud.points.size(); ++i) {
        ASSERT_NE(result.covered[i], 0) << "point " << i;
        const Eigen::Vector3d expected = plane_texture(cloud.points[i].x(), cloud.points[i].y());
        for (std::size_t c = 0; c < 3; ++c) {
            total += std::abs(static_cast<double>(result.colours[i * 3 + c]) - expected[static_cast<int>(c)]);
        }
    }
    EXPECT_LE(total / static_cast<double>(cloud.points.size() * 3), 2.0);
}

TEST(ColorizePointCloud, OcclusionAvoided) {
    // A wall at z = 0 and a small box face in front of it at z = -4, both seen
    // from (0, 0, -10). The box is red, the wall blue.
    PointCloud cloud;
    for (double y = -3.0; y <= 3.0 + 1e-9; y += 0.1) {
        for (double x = -3.0; x <= 3.0 + 1e-9; x += 0.1) {
            cloud.points.emplace_back(x, y, 0.0);
        }
    }
    const std::size_t wall_count = cloud.points.size();
    for (double y = -1.0; y <= 1.0 + 1e-9; y += 0.02) {
        for (double x = -1.0; x <= 1.0 + 1e-9; x += 0.02) {
            cloud.points.emplace_back(x, y, -4.0);
        }
    }
    const cloud::ColorView view = make_view(0.0, 0.0, 10.0);
    const Image image = [&] {
        Image img(kWidth, kHeight, 3);
        for (int j = 0; j < kHeight; ++j) {
            for (int i = 0; i < kWidth; ++i) {
                const double dx = (i + 0.5 - 0.5 * kWidth) / kFocal;
                const double dy = (j + 0.5 - 0.5 * kHeight) / kFocal;
                const bool box = std::abs(dx * 6.0) <= 1.0 && std::abs(dy * 6.0) <= 1.0;
                img.at(i, j, 0) = static_cast<std::uint8_t>(box ? 255 : 0);
                img.at(i, j, 1) = 0;
                img.at(i, j, 2) = static_cast<std::uint8_t>(box ? 0 : 255);
            }
        }
        return img;
    }();
    const cloud::ColorizeResult result = cloud::colorize_from_views(
        cloud, {view}, [&](std::size_t) { return image; }, cloud::ColorizeOptions{});

    std::size_t hidden = 0;
    std::size_t visible_blue = 0;
    for (std::size_t i = 0; i < wall_count; ++i) {
        const double x = std::abs(cloud.points[i].x());
        const double y = std::abs(cloud.points[i].y());
        if (x < 1.5 && y < 1.5) {
            EXPECT_EQ(result.covered[i], 0) << "wall point behind the box was coloured";
            EXPECT_EQ(result.colours[i * 3], 0);
            ++hidden;
        } else if (x > 2.0 || y > 2.0) {
            EXPECT_NE(result.covered[i], 0);
            EXPECT_EQ(result.colours[i * 3], 0);
            EXPECT_EQ(result.colours[i * 3 + 2], 255);
            ++visible_blue;
        }
    }
    EXPECT_GT(hidden, 100U);
    EXPECT_GT(visible_blue, 100U);
    for (std::size_t i = wall_count; i < cloud.points.size(); ++i) {
        ASSERT_NE(result.covered[i], 0);
        if (std::abs(cloud.points[i].x()) <= 0.9 && std::abs(cloud.points[i].y()) <= 0.9) {
            EXPECT_EQ(result.colours[i * 3], 255) << "box point " << i;
        }
    }
}

TEST(ColorizePointCloud, BackFacingNormalsAreSkipped) {
    PointCloud cloud = plane_grid(1.0, 0.1);
    // The camera sits at z = -5 and looks at the plane from the -z side.
    cloud.normals.assign(cloud.points.size(), Eigen::Vector3f(0.0F, 0.0F, 1.0F));
    const std::vector<cloud::ColorView> views = {make_view(0.0, 0.0, 5.0)};
    const auto provider = [&](std::size_t i) { return render_plane(views[i]); };
    cloud::ColorizeResult result =
        cloud::colorize_from_views(cloud, views, provider, cloud::ColorizeOptions{});
    EXPECT_EQ(std::count(result.covered.begin(), result.covered.end(), std::uint8_t{0}),
              static_cast<std::ptrdiff_t>(cloud.points.size()));
    cloud.normals.assign(cloud.points.size(), Eigen::Vector3f(0.0F, 0.0F, -1.0F));
    result = cloud::colorize_from_views(cloud, views, provider, cloud::ColorizeOptions{});
    EXPECT_EQ(std::count(result.covered.begin(), result.covered.end(), std::uint8_t{0}), 0);
}

TEST(ColorizePointCloud, MaskedPixelsSupplyNoColour) {
    const PointCloud cloud = plane_grid(1.0, 0.1);
    const std::vector<cloud::ColorView> views = {make_view(0.0, 0.0, 5.0)};
    cloud::ColorizeOptions options;
    // Mask the left half of the image: points with x < 0 land there.
    options.excluded = [](std::size_t) {
        std::vector<std::uint8_t> flags(static_cast<std::size_t>(kWidth) * kHeight, 0);
        for (int j = 0; j < kHeight; ++j) {
            for (int i = 0; i < kWidth / 2; ++i) {
                flags[static_cast<std::size_t>(j) * kWidth + static_cast<std::size_t>(i)] = 1;
            }
        }
        return flags;
    };
    const cloud::ColorizeResult result = cloud::colorize_from_views(
        cloud, views, [&](std::size_t i) { return render_plane(views[i]); }, options);
    std::size_t masked = 0;
    std::size_t open = 0;
    for (std::size_t i = 0; i < cloud.points.size(); ++i) {
        const double x = cloud.points[i].x();
        if (x < -0.05) {
            EXPECT_EQ(result.covered[i], 0);
            EXPECT_EQ(result.colours[i * 3], 0);
            ++masked;
        } else if (x > 0.05) {
            EXPECT_NE(result.covered[i], 0);
            ++open;
        }
    }
    EXPECT_GT(masked, 50U);
    EXPECT_GT(open, 50U);

    options.excluded = [](std::size_t) { return std::vector<std::uint8_t>(3, 1); };
    EXPECT_THROW(cloud::colorize_from_views(cloud, views,
                                            [&](std::size_t i) { return render_plane(views[i]); },
                                            options),
                 ValueError);
}

TEST(ColorizePointCloud, RejectsBadOptions) {
    const PointCloud cloud = plane_grid(1.0, 0.5);
    const std::vector<cloud::ColorView> views = {make_view(0.0, 0.0, 5.0)};
    const auto provider = [&](std::size_t i) { return render_plane(views[i]); };
    cloud::ColorizeOptions options;
    options.downscale = 0;
    EXPECT_THROW(cloud::colorize_from_views(cloud, views, provider, options), ValueError);
    options = cloud::ColorizeOptions{};
    options.max_views = 9;
    EXPECT_THROW(cloud::colorize_from_views(cloud, views, provider, options), ValueError);
}

TEST(ColorizePointCloud, ProgressMonotonic) {
    const PointCloud cloud = plane_grid(1.0, 0.1);
    const std::vector<cloud::ColorView> views = {make_view(-0.2, 0.0, 5.0),
                                                 make_view(0.0, 0.0, 5.0),
                                                 make_view(0.2, 0.0, 5.0),
                                                 make_view(0.0, 0.2, 5.0)};
    std::vector<double> seen;
    cloud::ColorizeOptions options;
    options.on_progress = [&seen](double fraction) { seen.push_back(fraction); };
    cloud::colorize_from_views(cloud, views, [&](std::size_t i) { return render_plane(views[i]); },
                               options);
    ASSERT_GE(seen.size(), views.size() + 1);
    EXPECT_DOUBLE_EQ(seen.front(), 0.0);
    EXPECT_DOUBLE_EQ(seen.back(), 1.0);
    for (std::size_t i = 1; i < seen.size(); ++i) {
        EXPECT_GE(seen[i], seen[i - 1]);
    }

    options.cancelled = [] { return true; };
    EXPECT_THROW(cloud::colorize_from_views(cloud, views,
                                            [&](std::size_t i) { return render_plane(views[i]); },
                                            options),
                 Error);
}

namespace {

/// A chunk with a 10 x 10 RGBA orthomosaic: R = 20 * column, G = 20 * row, B = 7,
/// alpha 0 in the last column.
struct OrthoScene {
    Document document;
    Chunk* chunk = nullptr;

    OrthoScene() {
        chunk = &document.workspace().add_chunk("Chunk 1");
        document.set_active_chunk_id(chunk->id());
        GeoRaster<std::uint8_t>& raster = chunk->orthomosaic().raster;
        raster.grid.width = 10;
        raster.grid.height = 10;
        raster.grid.origin_x = 0.0;
        raster.grid.origin_y = 10.0;
        raster.grid.pixel_size_x = 1.0;
        raster.grid.pixel_size_y = 1.0;
        raster.channels = 4;
        raster.data.assign(10U * 10U * 4U, 0);
        for (int row = 0; row < 10; ++row) {
            for (int col = 0; col < 10; ++col) {
                raster.at(col, row, 0) = static_cast<std::uint8_t>(20 * col);
                raster.at(col, row, 1) = static_cast<std::uint8_t>(20 * row);
                raster.at(col, row, 2) = 7;
                raster.at(col, row, 3) = col == 9 ? 0 : 255;
            }
        }
        PointCloud cloud;
        for (int row = 0; row < 10; ++row) {
            for (int col = 0; col < 10; ++col) {
                cloud.points.emplace_back(col + 0.5, 10.0 - (row + 0.5), 3.0);
            }
        }
        chunk->point_cloud() = std::move(cloud);
    }
    OrthoScene(const OrthoScene&) = delete;
    OrthoScene& operator=(const OrthoScene&) = delete;

    void run(bool keep_colors, const Progress& progress = {}) {
        Params params = make_params(builtin_registry().require("ColorizePointCloud"));
        params.set("source_data", std::string("orthomosaic"));
        params.set("keep_colors", keep_colors);
        run_task(builtin_registry(), document, "ColorizePointCloud", params, progress);
    }
};

}  // namespace

TEST(ColorizePointCloud, OrthoSource) {
    OrthoScene scene;
    scene.run(false);
    const PointCloud& cloud = scene.chunk->point_cloud();
    ASSERT_EQ(cloud.colours.size(), cloud.points.size() * 3);
    for (int row = 0; row < 10; ++row) {
        for (int col = 0; col < 10; ++col) {
            const std::size_t i = static_cast<std::size_t>(row * 10 + col);
            if (col == 9) {
                // Nodata and no earlier colour: mid-grey.
                EXPECT_EQ(cloud.colours[i * 3], 128);
                EXPECT_EQ(cloud.colours[i * 3 + 1], 128);
                EXPECT_EQ(cloud.colours[i * 3 + 2], 128);
            } else {
                EXPECT_EQ(cloud.colours[i * 3], 20 * col);
                EXPECT_EQ(cloud.colours[i * 3 + 1], 20 * row);
                EXPECT_EQ(cloud.colours[i * 3 + 2], 7);
            }
        }
    }
}

TEST(ColorizePointCloud, KeepColorsAndUndo) {
    OrthoScene scene;
    const std::size_t count = scene.chunk->point_cloud().points.size();
    scene.chunk->point_cloud().colours.assign(count * 3, 5);
    scene.run(true);
    EXPECT_EQ(scene.chunk->point_cloud().colours, std::vector<std::uint8_t>(count * 3, 5));

    // Overwriting replaces covered points and keeps the colour of the uncovered ones.
    scene.run(false);
    const std::vector<std::uint8_t>& colours = scene.chunk->point_cloud().colours;
    EXPECT_EQ(colours[3 * 11], 20);        // column 1, row 1
    EXPECT_EQ(colours[3 * 9], 5);          // column 9 is nodata: the old colour stays
    EXPECT_EQ(colours[3 * 9 + 2], 5);
}

TEST(ColorizePointCloud, TaskProgressAndErrors) {
    OrthoScene scene;
    std::vector<double> seen;
    Progress progress;
    progress.report = [&seen](const std::string&, double fraction) { seen.push_back(fraction); };
    scene.run(false, progress);
    ASSERT_FALSE(seen.empty());
    EXPECT_DOUBLE_EQ(seen.back(), 1.0);
    for (std::size_t i = 1; i < seen.size(); ++i) {
        EXPECT_GE(seen[i], seen[i - 1]);
    }

    Params params = make_params(builtin_registry().require("ColorizePointCloud"));
    params.set("source_data", std::string("elsewhere"));
    EXPECT_THROW(run_task(builtin_registry(), scene.document, "ColorizePointCloud", params),
                 ValueError);

    // Images need enabled cameras.
    params = make_params(builtin_registry().require("ColorizePointCloud"));
    EXPECT_THROW(run_task(builtin_registry(), scene.document, "ColorizePointCloud", params),
                 ValueError);

    Document empty;
    Chunk& chunk = empty.workspace().add_chunk("Chunk 1");
    empty.set_active_chunk_id(chunk.id());
    params = make_params(builtin_registry().require("ColorizePointCloud"));
    EXPECT_THROW(run_task(builtin_registry(), empty, "ColorizePointCloud", params), ValueError);
}

TEST(ColorizePointCloud, PerfMillionPoints) {
    PointCloud cloud = plane_grid(2.0, 0.004);
    cloud.points.resize(std::min<std::size_t>(cloud.points.size(), 1000000));
    std::vector<cloud::ColorView> views;
    for (int k = 0; k < 12; ++k) {
        views.push_back(make_view(0.2 * std::cos(k), 0.2 * std::sin(k), 5.0, 1000, 750, 800.0));
    }
    const Image image(1000, 750, 3);
    const auto start = std::chrono::steady_clock::now();
    const cloud::ColorizeResult result = cloud::colorize_from_views(
        cloud, views, [&](std::size_t) { return image; }, cloud::ColorizeOptions{});
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "colorize " << cloud.points.size() << " points, 12 views: " << seconds
              << " s\n";
    const std::size_t covered = static_cast<std::size_t>(
        std::count_if(result.covered.begin(), result.covered.end(),
                      [](std::uint8_t flag) { return flag != 0; }));
    EXPECT_GT(covered, cloud.points.size() * 9 / 10);
    if (test::perf_asserts_enabled()) {
        EXPECT_LT(seconds, 30.0);
    }
}
