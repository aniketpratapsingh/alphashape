// Mesh visibility for the orthorectifier and per-camera orthophotos.
//
// Everything runs on small synthetic scenes in an unreferenced (local-frame)
// chunk with a known truth: a flat ground at z = 0, a camera whose pose is built
// by hand, and a vertical wall that the height field does not contain.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "common/algorithm/ortho/orthorectify.hpp"
#include "common/algorithm/ortho/render_model.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/tasks/registry.hpp"
#include "image/image.hpp"
#include "image/io/image_io.hpp"
#include "model/camera/calibration.hpp"
#include "model/mesh/mesh.hpp"
#include "model/raster/geo_raster.hpp"
#include "model/raster/geotiff.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

using ortho::OrthoCamera;
using ortho::OrthoTile;

/// A world -> camera pose looking from `centre` toward `target` (z up).
void look_at(const Eigen::Vector3d& centre, const Eigen::Vector3d& target,
             const Eigen::Vector3d& up, Eigen::Matrix3d& R, Eigen::Vector3d& t) {
    const Eigen::Vector3d forward = (target - centre).normalized();
    const Eigen::Vector3d right = forward.cross(up).normalized();
    const Eigen::Vector3d down = forward.cross(right).normalized();
    R.row(0) = right.transpose();
    R.row(1) = down.transpose();
    R.row(2) = forward.transpose();
    t = -R * centre;
}

/// A smooth, non-constant test photograph.
Image gradient_image(int width, int height) {
    Image image(width, height, 3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            image.at(x, y, 0) = static_cast<std::uint8_t>(40 + (x * 150) / width);
            image.at(x, y, 1) = static_cast<std::uint8_t>(40 + (y * 150) / height);
            image.at(x, y, 2) = 90;
        }
    }
    return image;
}

/// A flat DEM (z = 0) over [x0, x0 + w] x [y1 - h, y1] at `cell` metres.
GeoRaster<float> flat_dem(double x0, double y1, int w, int h, double cell) {
    GeoRaster<float> dem;
    dem.grid.origin_x = x0;
    dem.grid.origin_y = y1;
    dem.grid.pixel_size_x = cell;
    dem.grid.pixel_size_y = cell;
    dem.grid.width = w;
    dem.grid.height = h;
    dem.channels = 1;
    dem.data.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), 0.0F);
    return dem;
}

/// Two triangles covering the rectangle [x0, x1] x [y0, y1] at z = 0.
void add_ground_quad(Mesh& mesh, double x0, double x1, double y0, double y1) {
    const int base = static_cast<int>(mesh.vertices.size());
    mesh.vertices.emplace_back(x0, y0, 0.0);
    mesh.vertices.emplace_back(x1, y0, 0.0);
    mesh.vertices.emplace_back(x1, y1, 0.0);
    mesh.vertices.emplace_back(x0, y1, 0.0);
    mesh.faces.emplace_back(base, base + 1, base + 2);
    mesh.faces.emplace_back(base, base + 2, base + 3);
}

/// A vertical wall on the plane x = `x`, spanning y in [y0, y1] and z in [0, top].
void add_wall(Mesh& mesh, double x, double y0, double y1, double top) {
    const int base = static_cast<int>(mesh.vertices.size());
    mesh.vertices.emplace_back(x, y0, 0.0);
    mesh.vertices.emplace_back(x, y1, 0.0);
    mesh.vertices.emplace_back(x, y1, top);
    mesh.vertices.emplace_back(x, y0, top);
    mesh.faces.emplace_back(base, base + 1, base + 2);
    mesh.faces.emplace_back(base, base + 2, base + 3);
}

bool tile_valid_at(const OrthoTile& tile, int col, int row) {
    return tile.contains(col, row) && tile.valid[tile.index(col, row)] != 0;
}

// -- the oblique scene used by the wall tests -------------------------------

constexpr int kObliqueW = 600;
constexpr int kObliqueH = 450;
constexpr double kObliqueFocal = 400.0;

/// A camera 20 m up at x = -20 looking down toward (5, 0, 0). A 10 m wall on
/// x = 0 hides the ground between the wall and x ~ 20 from it.
struct ObliqueScene {
    Image image = gradient_image(kObliqueW, kObliqueH);
    OrthoCamera camera;
    GeoRaster<float> dem = flat_dem(-10.0, 20.0, 40, 40, 1.0);
    Mesh mesh;

    ObliqueScene() {
        camera.calibration =
            Calibration::initial(CameraType::Frame, kObliqueW, kObliqueH, kObliqueFocal);
        look_at(Eigen::Vector3d(-20.0, 0.0, 20.0), Eigen::Vector3d(5.0, 0.0, 0.0),
                Eigen::Vector3d(0.0, 0.0, 1.0), camera.R, camera.t);
        camera.image = &image;
        add_ground_quad(mesh, -30.0, 40.0, -40.0, 40.0);
        add_wall(mesh, 0.0, -20.0, 20.0, 10.0);
    }
};

OrthoTile rectify(const GeoRaster<float>& dem, const OrthoCamera& camera) {
    return ortho::orthorectify(dem, -9999.0F, dem.grid, camera, 0, 0.1);
}

}  // namespace

// ---------------------------------------------------------------------------
// The depth buffer
// ---------------------------------------------------------------------------

TEST(Ortho, MeshDepthMapHoldsTheNearestTriangle) {
    // A nadir camera 50 m above a ground quad and a small raised plate at 10 m:
    // the buffer reads 50 over the ground and 40 over the plate, and a point on
    // the ground below the plate is hidden while one beside it is not.
    OrthoCamera camera;
    camera.calibration = Calibration::initial(CameraType::Frame, 200, 200, 200.0);
    look_at(Eigen::Vector3d(0.0, 0.0, 50.0), Eigen::Vector3d(0.0, 0.0, 0.0),
            Eigen::Vector3d(0.0, 1.0, 0.0), camera.R, camera.t);
    Mesh mesh;
    add_ground_quad(mesh, -40.0, 40.0, -40.0, 40.0);
    const int base = static_cast<int>(mesh.vertices.size());
    mesh.vertices.emplace_back(-5.0, -5.0, 10.0);
    mesh.vertices.emplace_back(5.0, -5.0, 10.0);
    mesh.vertices.emplace_back(5.0, 5.0, 10.0);
    mesh.vertices.emplace_back(-5.0, 5.0, 10.0);
    mesh.faces.emplace_back(base, base + 1, base + 2);
    mesh.faces.emplace_back(base, base + 2, base + 3);

    const ortho::MeshDepthMap map = ortho::render_mesh_depth(mesh, camera, 200);
    ASSERT_FALSE(map.empty());
    EXPECT_EQ(map.width, 200);
    EXPECT_EQ(map.height, 200);
    // Centre pixel: the plate (depth 40). A pixel 10 m off-centre: the ground.
    EXPECT_NEAR(static_cast<double>(map.depth[100 * 200 + 100]), 40.0, 1e-3);
    // 20 m east of the axis at 50 m depth lands 20 * 200 / 50 = 80 px right.
    EXPECT_NEAR(static_cast<double>(map.depth[100 * 200 + 180]), 50.0, 1e-3);

    // A ground point (depth 50) seen through the plate is hidden; the same point
    // seen beside it is not; the plate's own surface (depth 40) does not hide
    // itself.
    EXPECT_TRUE(map.occludes(100.0, 100.0, 50.0, 0.1));
    EXPECT_FALSE(map.occludes(180.0, 100.0, 50.0, 0.1));
    EXPECT_FALSE(map.occludes(100.0, 100.0, 40.0, 0.1));
}

TEST(Ortho, MeshDepthMapIsEmptyForAnEmptyMesh) {
    OrthoCamera camera;
    camera.calibration = Calibration::initial(CameraType::Frame, 100, 100, 100.0);
    EXPECT_TRUE(ortho::render_mesh_depth(Mesh{}, camera, 100).empty());
    ortho::MeshDepthMap empty;
    EXPECT_FALSE(empty.occludes(1.0, 1.0, 10.0, 0.1));
}

// ---------------------------------------------------------------------------
// Orthorectification with mesh visibility
// ---------------------------------------------------------------------------

TEST(Ortho, ModelSurfaceMatchesDemSurface) {
    // A flat scene: the ground mesh and the flat DEM describe the same surface,
    // so adding the mesh to the visibility test must not change the tile.
    const Image image = gradient_image(200, 200);
    OrthoCamera camera;
    camera.calibration = Calibration::initial(CameraType::Frame, 200, 200, 200.0);
    look_at(Eigen::Vector3d(0.0, 0.0, 50.0), Eigen::Vector3d(0.0, 0.0, 0.0),
            Eigen::Vector3d(0.0, 1.0, 0.0), camera.R, camera.t);
    camera.image = &image;
    const GeoRaster<float> dem = flat_dem(-20.0, 20.0, 40, 40, 1.0);

    const OrthoTile plain = rectify(dem, camera);

    Mesh mesh;
    add_ground_quad(mesh, -30.0, 30.0, -30.0, 30.0);
    OrthoCamera with_mesh = camera;
    with_mesh.mesh_depth =
        std::make_shared<const ortho::MeshDepthMap>(ortho::render_mesh_depth(mesh, camera, 400));
    with_mesh.mesh_depth_tolerance = 0.1;
    const OrthoTile meshed = rectify(dem, with_mesh);

    ASSERT_EQ(plain.width, meshed.width);
    ASSERT_EQ(plain.height, meshed.height);
    std::size_t valid = 0;
    double difference = 0.0;
    for (std::size_t i = 0; i < plain.valid.size(); ++i) {
        EXPECT_EQ(plain.valid[i], meshed.valid[i]);
        if (plain.valid[i] != 0) {
            ++valid;
            for (std::size_t c = 0; c < 3; ++c) {
                difference += std::abs(static_cast<double>(plain.rgb[i * 3 + c]) -
                                       static_cast<double>(meshed.rgb[i * 3 + c]));
            }
        }
    }
    ASSERT_GT(valid, 1000U);
    EXPECT_LE(difference / static_cast<double>(valid * 3), 2.0);
}

TEST(Ortho, WallOcclusionFromModel) {
    ObliqueScene scene;
    const OrthoTile plain = rectify(scene.dem, scene.camera);

    OrthoCamera with_mesh = scene.camera;
    with_mesh.mesh_depth = std::make_shared<const ortho::MeshDepthMap>(
        ortho::render_mesh_depth(scene.mesh, scene.camera, 1536));
    with_mesh.mesh_depth_tolerance = 0.1;
    const OrthoTile meshed = rectify(scene.dem, with_mesh);

    const RasterGrid& grid = scene.dem.grid;
    int hidden_seen_by_dem = 0;
    int hidden_leaked = 0;
    int front_checked = 0;
    int front_changed = 0;
    int far_checked = 0;
    int far_changed = 0;
    for (int row = 0; row < grid.height; ++row) {
        for (int col = 0; col < grid.width; ++col) {
            const Eigen::Vector2d c = grid.pixel_center(col, row);
            const bool before = tile_valid_at(plain, col, row);
            const bool after = tile_valid_at(meshed, col, row);
            if (std::abs(c.y()) > 8.0) {
                continue;
            }
            if (c.x() >= 3.0 && c.x() <= 14.0) {
                // Behind the wall as seen from the camera: the DEM alone leaks.
                if (before) {
                    ++hidden_seen_by_dem;
                    if (after) {
                        ++hidden_leaked;
                    }
                }
            } else if (c.x() >= -9.0 && c.x() <= -3.0) {
                ++front_checked;
                front_changed += before != after ? 1 : 0;
            } else if (c.x() >= 26.0 && c.x() <= 29.0) {
                ++far_checked;
                far_changed += before != after ? 1 : 0;
            }
        }
    }
    // The height field has no wall, so it sees the ground behind it...
    EXPECT_GT(hidden_seen_by_dem, 100);
    // ...and the mesh removes every such cell.
    EXPECT_EQ(hidden_leaked, 0);
    // Ground in front of the wall and ground clear of its shadow are untouched.
    EXPECT_GT(front_checked, 50);
    EXPECT_EQ(front_changed, 0);
    EXPECT_GT(far_checked, 20);
    EXPECT_EQ(far_changed, 0);
}

// ---------------------------------------------------------------------------
// Task level: BuildOrthomosaic visibility and ExportOrthophotos
// ---------------------------------------------------------------------------

namespace {

/// An unreferenced chunk with a flat DEM, nadir/oblique cameras whose photographs
/// are written under a temporary directory, and an optional mesh.
struct TaskScene {
    Document document;
    Chunk* chunk = nullptr;
    fs::path dir;

    TaskScene(int width, int height, double focal) {
        dir = fs::path(platform::unique_temp_path("alphashape_orthosrc_", ""));
        std::error_code ec;
        fs::create_directories(dir, ec);
        chunk = &document.workspace().add_chunk("Chunk 1");
        document.set_active_chunk_id(chunk->id());
        Sensor sensor;
        sensor.label = "sensor";
        sensor.type = CameraType::Frame;
        sensor.width = width;
        sensor.height = height;
        sensor.calibration = Calibration::initial(CameraType::Frame, width, height, focal);
        chunk->sensors().push_back(sensor);
    }
    ~TaskScene() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
    TaskScene(const TaskScene&) = delete;
    TaskScene& operator=(const TaskScene&) = delete;

    std::int32_t add_camera(const std::string& label, const Eigen::Vector3d& centre,
                            const Eigen::Vector3d& target, const Eigen::Vector3d& up,
                            const Image& image) {
        Camera camera;
        camera.id = chunk->allocate_id();
        camera.sensor_id = 0;
        camera.label = label;
        camera.enabled = true;
        Eigen::Matrix3d R;
        Eigen::Vector3d t;
        look_at(centre, target, up, R, t);
        camera.pose.block<3, 3>(0, 0) = R;
        camera.pose.block<3, 1>(0, 3) = t;
        chunk->cameras().push_back(camera);
        const std::string path = (dir / (label + ".png")).string();
        // A label may carry a path separator (the export sanitises it); the
        // source photograph still needs its parent directory to exist.
        std::error_code ec;
        fs::create_directories(fs::path(path).parent_path(), ec);
        write_png(path, image);
        auto frame = std::make_shared<Frame>(path, image.width(), image.height());
        frame->set_id(chunk->allocate_id());
        frame->set_camera_id(camera.id);
        chunk->frames().push_back(frame);
        return camera.id;
    }

    void set_flat_dem(double x0, double y1, int w, int h, double cell) {
        Elevation& dem = chunk->elevation();
        dem.raster = flat_dem(x0, y1, w, h, cell);
        dem.nodata = -32767.0F;
        dem.source = "model";
    }

    void run(const std::string& task, const std::vector<std::pair<std::string, ParamValue>>& extra) {
        Params params = make_params(builtin_registry().require(task));
        for (const auto& [name, value] : extra) {
            params.set(name, value);
        }
        run_task(builtin_registry(), document, task, params);
    }
};

std::size_t opaque_cells(const Orthomosaic& ortho) {
    std::size_t count = 0;
    const std::size_t cells = static_cast<std::size_t>(ortho.raster.grid.width) *
                              static_cast<std::size_t>(ortho.raster.grid.height);
    for (std::size_t i = 0; i < cells; ++i) {
        count += ortho.raster.data[i * 4 + 3] != 0 ? 1U : 0U;
    }
    return count;
}

const std::vector<std::pair<std::string, ParamValue>> kPlainOrtho = {
    {"resolution", 1.0},
    {"refine_seamlines", false},
    {"color_correction", std::string("none")},
    {"fill_holes", false},
};

}  // namespace

TEST(BuildOrthomosaic, MeshVisibilityIsOptInAndHidesWhatTheDemLacks) {
    TaskScene scene(kObliqueW, kObliqueH, kObliqueFocal);
    scene.set_flat_dem(-10.0, 20.0, 40, 40, 1.0);
    scene.add_camera("oblique", Eigen::Vector3d(-20.0, 0.0, 20.0), Eigen::Vector3d(5.0, 0.0, 0.0),
                     Eigen::Vector3d(0.0, 0.0, 1.0), gradient_image(kObliqueW, kObliqueH));

    // No mesh: the default run and an explicit visibility="surface" are the same
    // product, and the mesh option is refused without a mesh.
    scene.run("BuildOrthomosaic", kPlainOrtho);
    const Orthomosaic first = scene.chunk->orthomosaic();
    auto explicit_surface = kPlainOrtho;
    explicit_surface.emplace_back("visibility", std::string("surface"));
    scene.run("BuildOrthomosaic", explicit_surface);
    const Orthomosaic second = scene.chunk->orthomosaic();
    ASSERT_FALSE(first.empty());
    EXPECT_EQ(first.raster.data, second.raster.data);
    auto mesh_request = kPlainOrtho;
    mesh_request.emplace_back("visibility", std::string("mesh"));
    EXPECT_THROW(scene.run("BuildOrthomosaic", mesh_request), ValueError);
    auto bad_value = kPlainOrtho;
    bad_value.emplace_back("visibility", std::string("everything"));
    EXPECT_THROW(scene.run("BuildOrthomosaic", bad_value), ValueError);

    // With a ground-and-wall mesh the DEM-only run still leaks the shadow of the
    // wall; the mesh run removes it and loses nothing else.
    add_ground_quad(scene.chunk->model(), -30.0, 40.0, -40.0, 40.0);
    add_wall(scene.chunk->model(), 0.0, -20.0, 20.0, 10.0);
    scene.run("BuildOrthomosaic", kPlainOrtho);
    const std::size_t leaking = opaque_cells(scene.chunk->orthomosaic());
    scene.run("BuildOrthomosaic", mesh_request);
    const Orthomosaic meshed = scene.chunk->orthomosaic();
    const std::size_t clean = opaque_cells(meshed);
    EXPECT_EQ(leaking, opaque_cells(first));
    EXPECT_LT(clean, leaking);
    // The shadow is about 12 x 16 cells; most of it must be gone.
    EXPECT_GT(leaking - clean, 100U);

    const RasterGrid& grid = meshed.raster.grid;
    for (int row = 0; row < grid.height; ++row) {
        for (int col = 0; col < grid.width; ++col) {
            const Eigen::Vector2d c = grid.pixel_center(col, row);
            if (c.x() >= 3.0 && c.x() <= 14.0 && std::abs(c.y()) <= 8.0) {
                const std::size_t i =
                    static_cast<std::size_t>(row) * static_cast<std::size_t>(grid.width) +
                    static_cast<std::size_t>(col);
                ASSERT_EQ(meshed.raster.data[i * 4 + 3], 0) << "leak at " << c.x() << "," << c.y();
            }
        }
    }
}

TEST(ExportOrthophotos, PerCamera) {
    // Two nadir cameras over a 30 x 20 m flat DEM; each sees a 20 x 20 m patch
    // (half the ground, overlapping in the middle) and its own colour.
    TaskScene scene(100, 100, 200.0);
    scene.set_flat_dem(-15.0, 10.0, 30, 20, 1.0);
    Image red = gradient_image(100, 100);
    Image blue = gradient_image(100, 100);
    for (int y = 0; y < 100; ++y) {
        for (int x = 0; x < 100; ++x) {
            red.at(x, y, 0) = 230;
            blue.at(x, y, 2) = 230;
        }
    }
    scene.add_camera("left cam", Eigen::Vector3d(-5.0, 0.0, 40.0), Eigen::Vector3d(-5.0, 0.0, 0.0),
                     Eigen::Vector3d(0.0, 1.0, 0.0), red);
    scene.add_camera("right/cam", Eigen::Vector3d(5.0, 0.0, 40.0), Eigen::Vector3d(5.0, 0.0, 0.0),
                     Eigen::Vector3d(0.0, 1.0, 0.0), blue);

    const fs::path out = scene.dir / "photos";
    scene.run("ExportOrthophotos", {{"path", out.string()}});

    const fs::path left = out / "orthophoto_left_cam.tif";
    const fs::path right = out / "orthophoto_right_cam.tif";
    ASSERT_TRUE(fs::exists(left));
    ASSERT_TRUE(fs::exists(right));
    EXPECT_TRUE(fs::exists(out / "orthophoto_left_cam.tfw"));
    EXPECT_TRUE(fs::exists(out / "orthophoto_right_cam.tfw"));

    const GeoRaster<std::uint8_t> a = read_geotiff_u8(left.string());
    const GeoRaster<std::uint8_t> b = read_geotiff_u8(right.string());
    ASSERT_EQ(a.channels, 4);
    ASSERT_EQ(b.channels, 4);
    // Each file is georeferenced to the camera's own footprint. The crop box
    // carries the rectifier's safety margin (2 cells + 1 cell slack + 1%
    // inflation), so the right camera's 20 m footprint [-5, 15] is written as a
    // 24 m box starting at -9 (measured); the left one is clamped to the DEM's
    // west edge at -15.
    EXPECT_NEAR(a.grid.origin_x, -15.0, 1e-9);  // clamped to the DEM's edge
    EXPECT_NEAR(b.grid.origin_x, -9.0, 1e-9);
    EXPECT_NEAR(static_cast<double>(a.grid.width), 21.0, 4.0);
    EXPECT_NEAR(static_cast<double>(b.grid.width), 21.0, 4.0);
    EXPECT_NEAR(a.grid.pixel_size_x, 1.0, 1e-9);

    // The colours are the camera's own, where alpha says the camera sees.
    auto mean_channel = [](const GeoRaster<std::uint8_t>& raster, int channel) {
        double sum = 0.0;
        std::size_t count = 0;
        const std::size_t cells = static_cast<std::size_t>(raster.grid.width) *
                                  static_cast<std::size_t>(raster.grid.height);
        for (std::size_t i = 0; i < cells; ++i) {
            if (raster.data[i * 4 + 3] != 0) {
                sum += raster.data[i * 4 + static_cast<std::size_t>(channel)];
                ++count;
            }
        }
        return count > 0 ? sum / static_cast<double>(count) : -1.0;
    };
    EXPECT_NEAR(mean_channel(a, 0), 230.0, 1.0);
    EXPECT_NEAR(mean_channel(b, 2), 230.0, 1.0);
    EXPECT_LT(mean_channel(b, 0), 200.0);
    // Most of each footprint is seen (the border taper does not clear cells).
    auto seen = [](const GeoRaster<std::uint8_t>& raster) {
        std::size_t count = 0;
        const std::size_t cells = static_cast<std::size_t>(raster.grid.width) *
                                  static_cast<std::size_t>(raster.grid.height);
        for (std::size_t i = 0; i < cells; ++i) {
            count += raster.data[i * 4 + 3] != 0 ? 1U : 0U;
        }
        return count;
    };
    EXPECT_GT(seen(a), 300U);
    EXPECT_GT(seen(b), 300U);

    // The same cell, seen by both cameras, lands at the same ground position in
    // both files: ground x = 0 is column 15 of a (origin -15) and 5 of b (-5).
    const auto cell_of = [](const GeoRaster<std::uint8_t>& raster, double x, double y) {
        const Eigen::Vector2d pixel = raster.grid.to_pixel(x, y);
        return std::pair<int, int>(static_cast<int>(std::floor(pixel.x())),
                                   static_cast<int>(std::floor(pixel.y())));
    };
    const auto [ac, ar] = cell_of(a, 0.5, 0.5);
    const auto [bc, br] = cell_of(b, 0.5, 0.5);
    ASSERT_TRUE(a.grid.contains_pixel(ac, ar));
    ASSERT_TRUE(b.grid.contains_pixel(bc, br));
    EXPECT_NE(a.data[(static_cast<std::size_t>(ar) * static_cast<std::size_t>(a.grid.width) +
                      static_cast<std::size_t>(ac)) * 4 + 3], 0);
    EXPECT_NE(b.data[(static_cast<std::size_t>(br) * static_cast<std::size_t>(b.grid.width) +
                      static_cast<std::size_t>(bc)) * 4 + 3], 0);
}

TEST(ExportOrthophotos, PngWithWorldFileAndRgbOption) {
    TaskScene scene(100, 100, 200.0);
    scene.set_flat_dem(-10.0, 10.0, 20, 20, 1.0);
    scene.add_camera("cam", Eigen::Vector3d(0.0, 0.0, 40.0), Eigen::Vector3d(0.0, 0.0, 0.0),
                     Eigen::Vector3d(0.0, 1.0, 0.0), gradient_image(100, 100));
    const fs::path out = scene.dir / "png";
    scene.run("ExportOrthophotos", {{"path", out.string()},
                                    {"stem", std::string("shot")},
                                    {"image_format", std::string("png")},
                                    {"alpha", false}});
    const fs::path file = out / "shot_cam.png";
    ASSERT_TRUE(fs::exists(file));
    ASSERT_TRUE(fs::exists(out / "shot_cam.pgw"));
    const Image image = read_image(file.string());
    EXPECT_EQ(image.channels(), 3);
    EXPECT_GT(image.width(), 10);
}

TEST(ExportOrthophotos, MeshVisibilityRemovesTheWallShadow) {
    TaskScene scene(kObliqueW, kObliqueH, kObliqueFocal);
    scene.set_flat_dem(-10.0, 20.0, 40, 40, 1.0);
    scene.add_camera("oblique", Eigen::Vector3d(-20.0, 0.0, 20.0), Eigen::Vector3d(5.0, 0.0, 0.0),
                     Eigen::Vector3d(0.0, 0.0, 1.0), gradient_image(kObliqueW, kObliqueH));
    add_ground_quad(scene.chunk->model(), -30.0, 40.0, -40.0, 40.0);
    add_wall(scene.chunk->model(), 0.0, -20.0, 20.0, 10.0);

    auto count_seen = [&](const std::string& dir, const std::string& visibility) {
        scene.run("ExportOrthophotos", {{"path", (scene.dir / dir).string()},
                                        {"visibility", visibility}});
        const GeoRaster<std::uint8_t> raster =
            read_geotiff_u8((scene.dir / dir / "orthophoto_oblique.tif").string());
        std::size_t count = 0;
        const std::size_t cells = static_cast<std::size_t>(raster.grid.width) *
                                  static_cast<std::size_t>(raster.grid.height);
        for (std::size_t i = 0; i < cells; ++i) {
            count += raster.data[i * 4 + 3] != 0 ? 1U : 0U;
        }
        return count;
    };
    const std::size_t surface_only = count_seen("surface", "surface");
    const std::size_t with_mesh = count_seen("mesh", "mesh");
    EXPECT_GT(surface_only, with_mesh);
    EXPECT_GT(surface_only - with_mesh, 100U);
}

TEST(ExportOrthophotos, RefusesBadArguments) {
    TaskScene scene(100, 100, 200.0);
    scene.add_camera("cam", Eigen::Vector3d(0.0, 0.0, 40.0), Eigen::Vector3d(0.0, 0.0, 0.0),
                     Eigen::Vector3d(0.0, 1.0, 0.0), gradient_image(100, 100));
    const std::string out = (scene.dir / "x").string();
    EXPECT_THROW(scene.run("ExportOrthophotos", {}), ValueError);                    // no path
    EXPECT_THROW(scene.run("ExportOrthophotos", {{"path", out}}), ValueError);       // no DEM
    scene.set_flat_dem(-10.0, 10.0, 20, 20, 1.0);
    EXPECT_THROW(scene.run("ExportOrthophotos",
                           {{"path", out}, {"visibility", std::string("mesh")}}),
                 ValueError);                                                        // no mesh
    EXPECT_THROW(scene.run("ExportOrthophotos",
                           {{"path", out}, {"surface_data", std::string("model")}}),
                 ValueError);                                                        // no mesh
    EXPECT_THROW(scene.run("ExportOrthophotos",
                           {{"path", out}, {"image_format", std::string("bmp")}}),
                 ValueError);
}

}  // namespace alphashape
