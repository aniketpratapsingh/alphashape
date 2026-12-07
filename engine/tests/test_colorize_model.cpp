// ColorizeModel: per-vertex colouring from images, a point cloud and an
// orthomosaic, and the task wrapped around it.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "common/algorithm/elevation/surface_frame.hpp"
#include "common/algorithm/mesh/colorize.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/tasks/registry.hpp"
#include "image/image.hpp"
#include "image/io/image_io.hpp"
#include "model/camera/calibration.hpp"
#include "model/mesh/mesh.hpp"
#include "model/mesh/point_cloud.hpp"
#include "perf_gate.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

constexpr double kPi = 3.14159265358979323846;
constexpr int kWidth = 200;
constexpr int kHeight = 150;
constexpr double kFocal = 180.0;

Calibration test_calibration() {
    return Calibration::initial(CameraType::Frame, kWidth, kHeight, kFocal);
}

/// A rectangular grid of (nx x ny) cells at height z over [-hx, hx] x [-hy, hy].
/// `toward_negative_z` picks the winding: normals along -z (facing a camera at the
/// origin looking down +z) or +z (facing the sky).
Mesh make_plane(double z, double hx, double hy, int nx, int ny, bool toward_negative_z) {
    Mesh mesh;
    for (int j = 0; j <= ny; ++j) {
        for (int i = 0; i <= nx; ++i) {
            mesh.vertices.emplace_back(-hx + 2.0 * hx * i / nx, -hy + 2.0 * hy * j / ny, z);
        }
    }
    const auto at = [nx](int i, int j) { return j * (nx + 1) + i; };
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const int v00 = at(i, j);
            const int v10 = at(i + 1, j);
            const int v01 = at(i, j + 1);
            const int v11 = at(i + 1, j + 1);
            if (toward_negative_z) {
                mesh.faces.emplace_back(v00, v01, v10);
                mesh.faces.emplace_back(v10, v01, v11);
            } else {
                mesh.faces.emplace_back(v00, v10, v01);
                mesh.faces.emplace_back(v10, v11, v01);
            }
        }
    }
    return mesh;
}

/// Append `extra` to `mesh` (vertex indices are shifted).
void append(Mesh& mesh, const Mesh& extra) {
    const int offset = static_cast<int>(mesh.vertices.size());
    mesh.vertices.insert(mesh.vertices.end(), extra.vertices.begin(), extra.vertices.end());
    for (const Eigen::Vector3i& f : extra.faces) {
        mesh.faces.push_back(f + Eigen::Vector3i::Constant(offset));
    }
}

double texture_red(double x, double y) { return 30.0 + 0.6 * x + 0.5 * y; }
double texture_green(double x, double y) { return 200.0 - 0.4 * x + 0.2 * y; }
double texture_blue(double x, double y) { return 60.0 + 0.1 * x + 0.7 * y; }

/// kWidth x kHeight image whose channels are linear in the pixel centre
/// coordinates, so a bilinear sample at any position reproduces the function.
Image gradient_image() {
    Image image(kWidth, kHeight, 3);
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            image.at(x, y, 0) = static_cast<std::uint8_t>(std::lround(texture_red(x + 0.5, y + 0.5)));
            image.at(x, y, 1) = static_cast<std::uint8_t>(std::lround(texture_green(x + 0.5, y + 0.5)));
            image.at(x, y, 2) = static_cast<std::uint8_t>(std::lround(texture_blue(x + 0.5, y + 0.5)));
        }
    }
    return image;
}

Image flat_image(std::uint8_t r, std::uint8_t g, std::uint8_t b) {
    Image image(kWidth, kHeight, 3);
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            image.at(x, y, 0) = r;
            image.at(x, y, 1) = g;
            image.at(x, y, 2) = b;
        }
    }
    return image;
}

colorize::ImageSource source_at_origin(const Image* image) {
    colorize::ImageSource source;
    source.camera_id = 0;
    source.image = image;
    source.calibration = test_calibration();
    return source;
}

/// World -> camera pose for a camera at `centre` looking at `target` with +y
/// roughly down in the image (world +y up).
void look_at(const Eigen::Vector3d& centre, const Eigen::Vector3d& target, Eigen::Matrix3d& R,
             Eigen::Vector3d& t) {
    const Eigen::Vector3d forward = (target - centre).normalized();
    Eigen::Vector3d right = forward.cross(Eigen::Vector3d::UnitY());
    if (right.norm() < 1e-9) {
        right = Eigen::Vector3d::UnitX();
    }
    right.normalize();
    const Eigen::Vector3d down = forward.cross(right).normalized();
    R.row(0) = right;
    R.row(1) = down;
    R.row(2) = forward;
    t = -R * centre;
}

Eigen::Vector3d colour_of(const colorize::VertexColours& result, std::size_t vertex) {
    return Eigen::Vector3d(result.colours[vertex * 3], result.colours[vertex * 3 + 1],
                           result.colours[vertex * 3 + 2]);
}

}  // namespace

TEST(ColorizeModel, PlaneMatchesTexture) {
    const Mesh plane = make_plane(5.0, 2.0, 1.5, 40, 30, true);
    const Image image = gradient_image();
    const Calibration cal = test_calibration();
    const colorize::VertexColours result =
        colorize::colorize_from_images(plane, {source_at_origin(&image)});

    ASSERT_EQ(result.reached.size(), plane.vertices.size());
    EXPECT_EQ(result.reached_count, plane.vertices.size());
    double error_sum = 0.0;
    for (std::size_t i = 0; i < plane.vertices.size(); ++i) {
        ASSERT_EQ(result.reached[i], 1) << "vertex " << i;
        const Eigen::Vector2d pixel = cal.project(plane.vertices[i]);
        const Eigen::Vector3d expected(texture_red(pixel.x(), pixel.y()),
                                       texture_green(pixel.x(), pixel.y()),
                                       texture_blue(pixel.x(), pixel.y()));
        error_sum += (colour_of(result, i) - expected).cwiseAbs().mean();
    }
    const double mean_error = error_sum / static_cast<double>(plane.vertices.size());
    EXPECT_LE(mean_error, 2.0);
}

TEST(ColorizeModel, OccludedFaceNotColouredFromBehind) {
    const Image image = gradient_image();

    // The camera sits behind the plane: the plane's normal points away from it.
    {
        const Mesh plane = make_plane(5.0, 2.0, 1.5, 20, 15, true);
        colorize::ImageSource source = source_at_origin(&image);
        look_at(Eigen::Vector3d(0.0, 0.0, 10.0), Eigen::Vector3d(0.0, 0.0, 5.0), source.R, source.t);
        const colorize::VertexColours result = colorize::colorize_from_images(plane, {source});
        EXPECT_EQ(result.reached_count, 0U);
    }

    // A nearer panel hides the middle of the plane from the camera.
    {
        Mesh scene = make_plane(5.0, 2.0, 1.5, 40, 30, true);
        const std::size_t plane_vertices = scene.vertices.size();
        append(scene, make_plane(3.0, 0.8, 0.6, 8, 6, true));
        const colorize::VertexColours result =
            colorize::colorize_from_images(scene, {source_at_origin(&image)});

        std::size_t hidden = 0;
        std::size_t visible = 0;
        for (std::size_t i = 0; i < plane_vertices; ++i) {
            const Eigen::Vector3d& v = scene.vertices[i];
            if (std::abs(v.x()) < 1.2 && std::abs(v.y()) < 0.9) {
                EXPECT_EQ(result.reached[i], 0) << "behind the panel at " << v.transpose();
                ++hidden;
            } else if (std::abs(v.x()) > 1.5 || std::abs(v.y()) > 1.1) {
                EXPECT_EQ(result.reached[i], 1) << "beside the panel at " << v.transpose();
                ++visible;
            }
        }
        EXPECT_GT(hidden, 100U);
        EXPECT_GT(visible, 100U);
        for (std::size_t i = plane_vertices; i < scene.vertices.size(); ++i) {
            EXPECT_EQ(result.reached[i], 1) << "panel vertex " << i;
        }
    }
}

TEST(ColorizeModel, MasksExcludeVertices) {
    const Mesh plane = make_plane(5.0, 2.0, 1.5, 40, 30, true);
    const Image image = gradient_image();
    Mask mask;
    mask.camera_id = 0;
    mask.width = kWidth;
    mask.height = kHeight;
    mask.data.assign(static_cast<std::size_t>(kWidth) * kHeight, 255);
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth / 2; ++x) {
            mask.data[static_cast<std::size_t>(y) * kWidth + static_cast<std::size_t>(x)] = 0;
        }
    }
    colorize::ImageSource masked = source_at_origin(&image);
    masked.mask = &mask;
    const colorize::VertexColours with_mask = colorize::colorize_from_images(plane, {masked});
    const colorize::VertexColours without_mask =
        colorize::colorize_from_images(plane, {source_at_origin(&image)});

    EXPECT_EQ(without_mask.reached_count, plane.vertices.size());
    EXPECT_LT(with_mask.reached_count, without_mask.reached_count);
    for (std::size_t i = 0; i < plane.vertices.size(); ++i) {
        const double x = plane.vertices[i].x();
        if (x < -0.1) {
            EXPECT_EQ(with_mask.reached[i], 0) << x;
        } else if (x > 0.1) {
            EXPECT_EQ(with_mask.reached[i], 1) << x;
        }
    }
}

TEST(ColorizeModel, BlendsOnlyTheBestViews) {
    const Mesh plane = make_plane(5.0, 1.0, 0.75, 6, 5, true);
    const Image red = flat_image(250, 10, 10);
    const Image blue = flat_image(10, 10, 250);
    colorize::ImageSource near_view = source_at_origin(&red);
    colorize::ImageSource far_view = source_at_origin(&blue);
    far_view.camera_id = 1;
    far_view.t = Eigen::Vector3d(0.0, 0.0, 5.0);  // camera 5 m further from the plane

    const colorize::VertexColours one = colorize::colorize_from_images(plane, {near_view, far_view}, 1);
    const colorize::VertexColours two = colorize::colorize_from_images(plane, {near_view, far_view}, 2);
    ASSERT_EQ(one.reached_count, plane.vertices.size());
    for (std::size_t i = 0; i < plane.vertices.size(); ++i) {
        EXPECT_EQ(colour_of(one, i), Eigen::Vector3d(250.0, 10.0, 10.0));
        const Eigen::Vector3d mixed = colour_of(two, i);
        EXPECT_LT(mixed.x(), 250.0);
        EXPECT_GT(mixed.x(), mixed.z());  // the nearer (red) view still dominates
    }
    EXPECT_THROW(colorize::colorize_from_images(plane, {near_view}, 0), ValueError);
}

TEST(ColorizeModel, PointCloudSourceCopiesNearbyColours) {
    const Mesh plane = make_plane(0.0, 1.0, 1.0, 10, 10, false);
    PointCloud cloud;
    for (int j = 0; j <= 40; ++j) {
        for (int i = 0; i <= 40; ++i) {
            const double x = -1.0 + 2.0 * i / 40.0;
            const double y = -1.0 + 2.0 * j / 40.0;
            cloud.points.emplace_back(x, y, 0.0);
            cloud.colours.push_back(static_cast<std::uint8_t>(std::lround(127.5 + 100.0 * x)));
            cloud.colours.push_back(static_cast<std::uint8_t>(std::lround(127.5 + 100.0 * y)));
            cloud.colours.push_back(9);
        }
    }
    const colorize::VertexColours result = colorize::colorize_from_point_cloud(plane, cloud);
    ASSERT_EQ(result.reached_count, plane.vertices.size());
    for (std::size_t i = 0; i < plane.vertices.size(); ++i) {
        const Eigen::Vector3d& v = plane.vertices[i];
        EXPECT_NEAR(colour_of(result, i).x(), 127.5 + 100.0 * v.x(), 3.0);
        EXPECT_NEAR(colour_of(result, i).y(), 127.5 + 100.0 * v.y(), 3.0);
        EXPECT_EQ(colour_of(result, i).z(), 9.0);
    }

    PointCloud uncoloured = cloud;
    uncoloured.colours.clear();
    EXPECT_THROW(colorize::colorize_from_point_cloud(plane, uncoloured), ValueError);
}

namespace {

/// An RGBA orthomosaic over [-3, 3] x [-3, 3] in the local frame, 0.02 m cells;
/// red follows x, green follows y. The left strip (x < -2.5) is nodata.
Orthomosaic local_orthomosaic() {
    Orthomosaic ortho;
    ortho.raster.channels = 4;
    ortho.raster.grid.width = 300;
    ortho.raster.grid.height = 300;
    ortho.raster.grid.origin_x = -3.0;
    ortho.raster.grid.origin_y = 3.0;
    ortho.raster.grid.pixel_size_x = 0.02;
    ortho.raster.grid.pixel_size_y = 0.02;
    ortho.raster.data.assign(300U * 300U * 4U, 0);
    for (int row = 0; row < 300; ++row) {
        for (int col = 0; col < 300; ++col) {
            const Eigen::Vector2d centre = ortho.raster.grid.pixel_center(col, row);
            ortho.raster.at(col, row, 0) = static_cast<std::uint8_t>(std::lround(127.5 + 40.0 * centre.x()));
            ortho.raster.at(col, row, 1) = static_cast<std::uint8_t>(std::lround(127.5 + 40.0 * centre.y()));
            ortho.raster.at(col, row, 2) = 33;
            ortho.raster.at(col, row, 3) = centre.x() < -2.5 ? 0 : 255;
        }
    }
    return ortho;
}

}  // namespace

TEST(ColorizeModel, OrthomosaicSourceSamplesTheRaster) {
    const Orthomosaic ortho = local_orthomosaic();
    const Chunk chunk("local");
    const elevation::SurfaceFrame frame = elevation::for_options(chunk, ortho.crs);
    ASSERT_TRUE(frame.is_local());

    Mesh up = make_plane(1.0, 2.8, 2.0, 28, 20, false);  // normals along +z
    const colorize::VertexColours result = colorize::colorize_from_orthomosaic(up, ortho, frame);
    std::size_t expected_reached = 0;
    for (std::size_t i = 0; i < up.vertices.size(); ++i) {
        const Eigen::Vector3d& v = up.vertices[i];
        if (v.x() < -2.55) {
            EXPECT_EQ(result.reached[i], 0) << v.transpose();  // nodata strip
            continue;
        }
        if (v.x() > -2.45) {
            ASSERT_EQ(result.reached[i], 1) << v.transpose();
            ++expected_reached;
            EXPECT_NEAR(colour_of(result, i).x(), 127.5 + 40.0 * v.x(), 2.0);
            EXPECT_NEAR(colour_of(result, i).y(), 127.5 + 40.0 * v.y(), 2.0);
            EXPECT_EQ(colour_of(result, i).z(), 33.0);
        }
    }
    EXPECT_GT(expected_reached, 400U);

    // A surface facing down cannot be seen from the sky.
    const Mesh down = make_plane(1.0, 2.0, 2.0, 10, 10, true);
    EXPECT_EQ(colorize::colorize_from_orthomosaic(down, ortho, frame).reached_count, 0U);
    EXPECT_THROW(colorize::colorize_from_orthomosaic(up, Orthomosaic{}, frame), ValueError);
}

TEST(ColorizeModel, KeepColorsOnlyAffectsUnreachedVertices) {
    Mesh plane = make_plane(0.0, 1.0, 1.0, 4, 4, false);
    colorize::VertexColours result;
    result.colours.assign(plane.vertices.size() * 3, 0);
    result.reached.assign(plane.vertices.size(), 0);
    result.colours[0] = 200;
    result.colours[1] = 201;
    result.colours[2] = 202;
    result.reached[0] = 1;

    Mesh kept = plane;
    kept.colours.assign(plane.vertices.size() * 3, 7);
    colorize::apply_vertex_colours(kept, result, true);
    EXPECT_EQ(kept.colours[0], 200);
    EXPECT_EQ(kept.colours[3], 7);

    Mesh replaced = plane;
    replaced.colours.assign(plane.vertices.size() * 3, 7);
    colorize::apply_vertex_colours(replaced, result, false);
    EXPECT_EQ(replaced.colours[0], 200);
    EXPECT_EQ(replaced.colours[3], 128);

    // keep_colors with no existing colours falls back to grey.
    colorize::apply_vertex_colours(plane, result, true);
    EXPECT_EQ(plane.colours[3], 128);
    EXPECT_EQ(plane.colours.size(), plane.vertices.size() * 3);
}

// ---------------------------------------------------------------------------
// The task
// ---------------------------------------------------------------------------

namespace {

struct Scene {
    Document document;
    Chunk* chunk = nullptr;
    fs::path dir;

    Scene() {
        dir = fs::path(platform::unique_temp_path("alphashape_colorize_", ""));
        std::error_code ec;
        fs::create_directories(dir, ec);
        chunk = &document.workspace().add_chunk("Chunk 1");
        document.set_active_chunk_id(chunk->id());
        Sensor sensor;
        sensor.label = "sensor";
        sensor.type = CameraType::Frame;
        sensor.width = kWidth;
        sensor.height = kHeight;
        sensor.calibration = test_calibration();
        chunk->sensors().push_back(sensor);
    }
    ~Scene() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
    Scene(const Scene&) = delete;
    Scene& operator=(const Scene&) = delete;

    /// An enabled camera at the origin (identity pose) with `image` as its frame.
    std::int32_t add_camera(const std::string& label, const Image& image) {
        Camera camera;
        camera.id = chunk->allocate_id();
        camera.sensor_id = 0;
        camera.label = label;
        camera.enabled = true;
        chunk->cameras().push_back(camera);
        const std::string path = (dir / (label + ".png")).string();
        write_png(path, image);
        auto frame = std::make_shared<Frame>(path, image.width(), image.height());
        frame->set_id(chunk->allocate_id());
        frame->set_camera_id(camera.id);
        chunk->frames().push_back(frame);
        return camera.id;
    }

    void run(const std::vector<std::pair<std::string, ParamValue>>& extra = {}) {
        Params params = make_params(builtin_registry().require("ColorizeModel"));
        for (const auto& [name, value] : extra) {
            params.set(name, value);
        }
        run_task(builtin_registry(), document, "ColorizeModel", params);
    }
};

}  // namespace

TEST(ColorizeModelTask, ColoursVerticesFromImagesAndHonoursMasks) {
    Scene scene;
    const std::int32_t camera_id = scene.add_camera("cam", gradient_image());
    scene.chunk->model() = make_plane(5.0, 2.0, 1.5, 20, 15, true);
    const std::size_t count = scene.chunk->model().vertices.size();

    Mask mask;
    mask.camera_id = camera_id;
    mask.width = kWidth;
    mask.height = kHeight;
    mask.data.assign(static_cast<std::size_t>(kWidth) * kHeight, 255);
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth / 2; ++x) {
            mask.data[static_cast<std::size_t>(y) * kWidth + static_cast<std::size_t>(x)] = 0;
        }
    }
    scene.chunk->set_mask(mask);

    // Default apply_masks: the masked half stays grey.
    scene.run();
    const Mesh& masked = scene.chunk->model();
    ASSERT_EQ(masked.colours.size(), count * 3);
    const Calibration cal = test_calibration();
    for (std::size_t i = 0; i < count; ++i) {
        const double x = masked.vertices[i].x();
        if (x < -0.2) {
            EXPECT_EQ(masked.colours[i * 3], 128) << x;
        } else if (x > 0.2) {
            const Eigen::Vector2d pixel = cal.project(masked.vertices[i]);
            EXPECT_NEAR(masked.colours[i * 3], texture_red(pixel.x(), pixel.y()), 3.0) << x;
        }
    }

    // apply_masks=false ignores the mask: the left half is coloured too.
    scene.run({{"apply_masks", ParamValue{false}}});
    const Mesh& unmasked = scene.chunk->model();
    for (std::size_t i = 0; i < count; ++i) {
        const Eigen::Vector2d pixel = cal.project(unmasked.vertices[i]);
        EXPECT_NEAR(unmasked.colours[i * 3], texture_red(pixel.x(), pixel.y()), 3.0);
    }

    // Only vertex colours change.
    EXPECT_EQ(unmasked.faces, make_plane(5.0, 2.0, 1.5, 20, 15, true).faces);
}

TEST(ColorizeModelTask, CameraSelectionAndErrors) {
    Scene scene;
    scene.add_camera("left", flat_image(250, 0, 0));
    scene.add_camera("right", flat_image(0, 0, 250));
    scene.chunk->model() = make_plane(5.0, 1.0, 0.75, 6, 5, true);

    scene.run({{"cameras", ParamValue{std::vector<std::string>{"right"}}}});
    EXPECT_EQ(scene.chunk->model().colours[0], 0);
    EXPECT_EQ(scene.chunk->model().colours[2], 250);

    EXPECT_THROW(scene.run({{"cameras", ParamValue{std::vector<std::string>{"nobody"}}}}),
                 ValueError);
    EXPECT_THROW(scene.run({{"source_data", ParamValue{std::string("tie_points")}}}), ValueError);
    EXPECT_THROW(scene.run({{"source_data", ParamValue{std::string("orthomosaic")}}}), ValueError);

    Scene empty;
    EXPECT_THROW(empty.run(), ValueError);  // no model
}

TEST(ColorizeModelTask, PointCloudSourceAndKeepColors) {
    Scene scene;
    scene.chunk->model() = make_plane(0.0, 1.0, 1.0, 10, 10, false);
    const std::size_t count = scene.chunk->model().vertices.size();
    scene.chunk->model().colours.assign(count * 3, 7);

    // Points cover only the half x >= 0.
    PointCloud cloud;
    for (int j = 0; j <= 20; ++j) {
        for (int i = 0; i <= 20; ++i) {
            cloud.points.emplace_back(i / 20.0, -1.0 + 2.0 * j / 20.0, 0.0);
            cloud.colours.insert(cloud.colours.end(), {200, 100, 50});
        }
    }
    scene.chunk->point_cloud() = cloud;

    scene.run({{"source_data", ParamValue{std::string("point_cloud")}},
               {"keep_colors", ParamValue{true}}});
    {
        const Mesh& mesh = scene.chunk->model();
        for (std::size_t i = 0; i < count; ++i) {
            if (mesh.vertices[i].x() >= 0.0) {
                EXPECT_EQ(mesh.colours[i * 3], 200);
            } else if (mesh.vertices[i].x() < -0.5) {
                EXPECT_EQ(mesh.colours[i * 3], 7);
            }
        }
    }
    scene.chunk->model().colours.assign(count * 3, 7);
    scene.run({{"source_data", ParamValue{std::string("point_cloud")}}});
    {
        const Mesh& mesh = scene.chunk->model();
        for (std::size_t i = 0; i < count; ++i) {
            if (mesh.vertices[i].x() < -0.5) {
                EXPECT_EQ(mesh.colours[i * 3], 128);
            }
        }
    }
}

TEST(ColorizeModelTask, OrthomosaicSourceUsesTheChunkFrame) {
    Scene scene;
    scene.chunk->model() = make_plane(1.0, 2.0, 2.0, 10, 10, false);
    scene.chunk->orthomosaic() = local_orthomosaic();
    scene.run({{"source_data", ParamValue{std::string("orthomosaic")}}});
    const Mesh& mesh = scene.chunk->model();
    ASSERT_EQ(mesh.colours.size(), mesh.vertices.size() * 3);
    for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
        EXPECT_NEAR(mesh.colours[i * 3], 127.5 + 40.0 * mesh.vertices[i].x(), 2.0);
        EXPECT_EQ(mesh.colours[i * 3 + 2], 33);
    }
}

// ---------------------------------------------------------------------------
// Performance
// ---------------------------------------------------------------------------

/// Half a million faces, twelve cameras on a ring around the model.
TEST(ColorizeModel, PerfHalfMillionFaces) {
    const int rings = 360;
    const int segments = 700;
    Mesh sphere;
    sphere.vertices.emplace_back(0.0, 1.0, 0.0);
    for (int i = 1; i < rings; ++i) {
        const double theta = kPi * i / rings;
        for (int j = 0; j < segments; ++j) {
            const double phi = 2.0 * kPi * j / segments;
            sphere.vertices.emplace_back(std::sin(theta) * std::cos(phi), std::cos(theta),
                                         std::sin(theta) * std::sin(phi));
        }
    }
    sphere.vertices.emplace_back(0.0, -1.0, 0.0);
    const int bottom = static_cast<int>(sphere.vertices.size()) - 1;
    for (int j = 0; j < segments; ++j) {
        const int j2 = (j + 1) % segments;
        sphere.faces.emplace_back(0, 1 + j2, 1 + j);
        const int last = 1 + (rings - 2) * segments;
        sphere.faces.emplace_back(bottom, last + j, last + j2);
    }
    for (int i = 0; i + 2 < rings; ++i) {
        for (int j = 0; j < segments; ++j) {
            const int j2 = (j + 1) % segments;
            const int a = 1 + i * segments + j;
            const int b = 1 + i * segments + j2;
            const int c = 1 + (i + 1) * segments + j;
            const int d = 1 + (i + 1) * segments + j2;
            sphere.faces.emplace_back(a, b, c);
            sphere.faces.emplace_back(b, d, c);
        }
    }
    // Outward winding: flip any face whose normal points at the centre.
    for (Eigen::Vector3i& f : sphere.faces) {
        const Eigen::Vector3d& a = sphere.vertices[static_cast<std::size_t>(f[0])];
        const Eigen::Vector3d& b = sphere.vertices[static_cast<std::size_t>(f[1])];
        const Eigen::Vector3d& c = sphere.vertices[static_cast<std::size_t>(f[2])];
        if ((b - a).cross(c - a).dot(a + b + c) < 0.0) {
            std::swap(f[1], f[2]);
        }
    }
    ASSERT_GE(sphere.faces.size(), 480000U);

    const Image image = gradient_image();
    std::vector<colorize::ImageSource> sources;
    for (int k = 0; k < 12; ++k) {
        const double angle = 2.0 * kPi * k / 12.0;
        colorize::ImageSource source = source_at_origin(&image);
        source.camera_id = k;
        look_at(Eigen::Vector3d(4.0 * std::cos(angle), 0.5, 4.0 * std::sin(angle)),
                Eigen::Vector3d::Zero(), source.R, source.t);
        sources.push_back(source);
    }
    const auto start = std::chrono::steady_clock::now();
    const colorize::VertexColours result = colorize::colorize_from_images(sphere, sources);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "[colorize] " << sphere.faces.size() << " faces, 12 cameras: " << seconds
              << " s, reached " << result.reached_count << " of " << sphere.vertices.size()
              << "\n";
    RecordProperty("colorize_seconds", std::to_string(seconds));
    EXPECT_GT(result.reached_count, sphere.vertices.size() / 2);
    if (test::perf_asserts_enabled()) {
        EXPECT_LE(seconds, 20.0);
    }
}

}  // namespace alphashape
