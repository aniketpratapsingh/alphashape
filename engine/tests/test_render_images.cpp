// RenderImages and the colour mesh renderer behind it.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <Eigen/Core>

#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "image/image.hpp"
#include "image/io/image_io.hpp"
#include "model/camera/calibration.hpp"
#include "model/mesh/mesh.hpp"
#include "model/mesh/render.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

constexpr double kPi = 3.14159265358979323846;
constexpr int kWidth = 200;
constexpr int kHeight = 150;
constexpr double kFocal = 180.0;
constexpr double kRadius = 1.0;
constexpr double kDistance = 5.0;
constexpr int kRings = 48;
constexpr int kSegments = 96;

/// A latitude/longitude sphere with a seam: every ring repeats its first vertex
/// so the texture coordinate can run 0..1 around it. The poles are on the y axis.
Mesh textured_sphere() {
    Mesh mesh;
    const Eigen::Vector3d centre(0.0, 0.0, kDistance);
    for (int i = 0; i <= kRings; ++i) {
        const double theta = kPi * i / kRings;
        for (int j = 0; j <= kSegments; ++j) {
            const double phi = 2.0 * kPi * j / kSegments;
            mesh.vertices.push_back(centre + kRadius * Eigen::Vector3d(std::sin(theta) * std::cos(phi),
                                                                         std::cos(theta),
                                                                         std::sin(theta) * std::sin(phi)));
            mesh.uvs.emplace_back(static_cast<float>(j) / kSegments, static_cast<float>(i) / kRings);
        }
    }
    for (int i = 0; i < kRings; ++i) {
        for (int j = 0; j < kSegments; ++j) {
            const int a = i * (kSegments + 1) + j;
            const int b = a + 1;
            const int c = a + kSegments + 1;
            const int d = c + 1;
            mesh.faces.emplace_back(a, c, b);
            mesh.faces.emplace_back(b, c, d);
        }
    }
    mesh.uv_faces = mesh.faces;  // one uv per vertex: the pool indices are the corner indices
    return mesh;
}

/// 64 x 32 page: red grows with u, green with v, blue is constant. Every channel
/// stays well above zero so no covered pixel can be mistaken for the background.
Image gradient_texture() {
    Image page(64, 32, 3);
    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 64; ++x) {
            page.at(x, y, 0) = static_cast<std::uint8_t>(20 + 200 * x / 63);
            page.at(x, y, 1) = static_cast<std::uint8_t>(20 + 200 * y / 31);
            page.at(x, y, 2) = 100;
        }
    }
    return page;
}

Calibration camera_calibration() {
    return Calibration::initial(CameraType::Frame, kWidth, kHeight, kFocal);
}

/// Radius in pixels of the analytic silhouette of the sphere (a circle about
/// the principal point for a camera looking at its centre).
double analytic_radius() {
    return kFocal * kRadius / std::sqrt(kDistance * kDistance - kRadius * kRadius);
}

struct Scene {
    Document document;
    Chunk* chunk = nullptr;
    fs::path out_dir;

    Scene() {
        out_dir = fs::path(platform::unique_temp_path("alphashape_render_", ""));
        chunk = &document.workspace().add_chunk("Chunk 1");
        document.set_active_chunk_id(chunk->id());
        Sensor sensor;
        sensor.label = "sensor";
        sensor.type = CameraType::Frame;
        sensor.width = kWidth;
        sensor.height = kHeight;
        sensor.calibration = camera_calibration();
        chunk->sensors().push_back(sensor);
        Camera camera;
        camera.id = chunk->allocate_id();
        camera.sensor_id = 0;
        camera.label = "cam";
        camera.enabled = true;  // identity pose: at the origin, looking along +z
        chunk->cameras().push_back(camera);
    }
    ~Scene() {
        std::error_code ec;
        fs::remove_all(out_dir, ec);
    }
    Scene(const Scene&) = delete;
    Scene& operator=(const Scene&) = delete;

    void add_model() {
        chunk->model() = textured_sphere();
        chunk->model_textures().push_back(gradient_texture());
    }

    void run(const std::vector<std::pair<std::string, ParamValue>>& extra = {}) {
        Params params = make_params(builtin_registry().require("RenderImages"));
        params.set("path", ParamValue{out_dir.string()});
        for (const auto& [name, value] : extra) {
            params.set(name, value);
        }
        run_task(builtin_registry(), document, "RenderImages", params);
    }
};

}  // namespace

TEST(RenderImages, MatchesProjection) {
    const Mesh sphere = textured_sphere();
    const std::vector<Image> textures = {gradient_texture()};
    const MeshRender render = render_mesh_image(sphere, textures, camera_calibration(),
                                                Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero());
    ASSERT_EQ(render.image.width(), kWidth);
    ASSERT_EQ(render.image.height(), kHeight);
    ASSERT_EQ(render.coverage.size(), static_cast<std::size_t>(kWidth * kHeight));

    // The silhouette area matches the analytic circle within 1 %.
    std::size_t covered = 0;
    for (const std::uint8_t byte : render.coverage) {
        covered += byte != 0 ? 1U : 0U;
    }
    const double rho = analytic_radius();
    const double expected = kPi * rho * rho;
    EXPECT_NEAR(static_cast<double>(covered), expected, 0.01 * expected);

    // Well inside the silhouette no pixel is background; well outside all are.
    const double cx = kWidth * 0.5;
    const double cy = kHeight * 0.5;
    int inside = 0;
    int outside = 0;
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            const double r = std::hypot(x + 0.5 - cx, y + 0.5 - cy);
            const std::size_t index = static_cast<std::size_t>(y * kWidth + x);
            const bool black = render.image.at(x, y, 0) == 0 && render.image.at(x, y, 1) == 0 &&
                               render.image.at(x, y, 2) == 0;
            if (r < 0.96 * rho) {
                ++inside;
                EXPECT_NE(render.coverage[index], 0) << x << "," << y;
                EXPECT_FALSE(black) << x << "," << y;
            } else if (r > 1.04 * rho) {
                ++outside;
                EXPECT_EQ(render.coverage[index], 0) << x << "," << y;
                EXPECT_TRUE(black) << x << "," << y;
            }
        }
    }
    EXPECT_GT(inside, 1000);
    EXPECT_GT(outside, 1000);

    // The pixel that looks at the sphere's nearest point reads the texture at
    // (u, v) = (0.75, 0.5): red ~ 20 + 200 * 0.75, green ~ 20 + 200 * 0.5.
    const int mx = kWidth / 2;
    const int my = kHeight / 2;
    EXPECT_NEAR(static_cast<double>(render.image.at(mx, my, 0)), 170.0, 8.0);
    EXPECT_NEAR(static_cast<double>(render.image.at(mx, my, 1)), 120.0, 8.0);
    EXPECT_EQ(render.image.at(mx, my, 2), 100);
}

TEST(RenderImages, ShadedWithoutTexture) {
    Mesh sphere = textured_sphere();
    const MeshRender plain = render_mesh_image(sphere, {}, camera_calibration(),
                                               Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero());
    const int mx = kWidth / 2;
    const int my = kHeight / 2;
    // Facing the camera: bright grey; grazing the silhouette: darker.
    const int centre = plain.image.at(mx, my, 0);
    EXPECT_EQ(plain.image.at(mx, my, 1), centre);
    EXPECT_EQ(plain.image.at(mx, my, 2), centre);
    EXPECT_GT(centre, 200);
    const int rim = plain.image.at(mx + static_cast<int>(0.95 * analytic_radius()), my, 0);
    EXPECT_GT(rim, 0);
    EXPECT_LT(rim, centre - 60);
}

TEST(RenderImages, TaskWritesOneFilePerCameraAtScale) {
    Scene scene;
    scene.add_model();
    scene.run();
    const fs::path file = scene.out_dir / "cam.png";
    ASSERT_TRUE(fs::exists(file));
    const Image full = read_image(file.string());
    EXPECT_EQ(full.width(), kWidth);
    EXPECT_EQ(full.height(), kHeight);
    EXPECT_NEAR(static_cast<double>(full.at(kWidth / 2, kHeight / 2, 0)), 170.0, 8.0);

    scene.run({{"resolution", ParamValue{0.5}}, {"image_format", ParamValue{std::string("tif")}}});
    const Image half = read_image((scene.out_dir / "cam.tif").string());
    EXPECT_EQ(half.width(), kWidth / 2);
    EXPECT_EQ(half.height(), kHeight / 2);

    // Without render_texture the pixel is a neutral grey.
    scene.run({{"render_texture", ParamValue{false}}, {"image_format", ParamValue{std::string("bmp")}}});
    const Image grey = read_image((scene.out_dir / "cam.bmp").string());
    EXPECT_EQ(grey.at(kWidth / 2, kHeight / 2, 0), grey.at(kWidth / 2, kHeight / 2, 2));
}

TEST(RenderImages, RefusesBadInput) {
    Scene scene;
    EXPECT_THROW(scene.run(), ValueError);  // no model yet
    scene.add_model();
    EXPECT_THROW(scene.run({{"resolution", ParamValue{0.0}}}), ValueError);
    EXPECT_THROW(scene.run({{"cameras", ParamValue{std::vector<std::string>{"missing"}}}}), ValueError);
    scene.chunk->cameras().front().enabled = false;
    EXPECT_THROW(scene.run(), ValueError);  // nothing enabled to render from
}

}  // namespace alphashape
