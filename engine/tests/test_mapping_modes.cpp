// test_mapping_modes.cpp -- BuildUV's orthophoto, adaptive-orthophoto,
// spherical and camera mappings, tested on the geometry helpers directly.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "common/algorithm/texture/uv_mapping_modes.hpp"
#include "model/camera/calibration.hpp"
#include "model/mesh/atlas_pack.hpp"
#include "model/mesh/mesh.hpp"
#include "model/mesh/uv_charts.hpp"

namespace alphashape {
namespace {

constexpr double kPi = 3.14159265358979323846;

/// An n x n grid of quads (two triangles each) over [0,w] x [0,h], with
/// z = height(x, y). Faces wind counter-clockwise seen from +z.
template <typename Height>
Mesh make_grid(int n, double w, double h, Height height) {
    Mesh mesh;
    for (int j = 0; j <= n; ++j) {
        for (int i = 0; i <= n; ++i) {
            const double x = w * i / n;
            const double y = h * j / n;
            mesh.vertices.emplace_back(x, y, height(x, y));
        }
    }
    auto id = [n](int i, int j) { return j * (n + 1) + i; };
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            mesh.faces.emplace_back(id(i, j), id(i + 1, j), id(i + 1, j + 1));
            mesh.faces.emplace_back(id(i, j), id(i + 1, j + 1), id(i, j + 1));
        }
    }
    return mesh;
}

double uv_area(const Mesh& mesh, std::size_t f) {
    const Eigen::Vector3i& c = mesh.uv_faces[f];
    const Eigen::Vector2d a = mesh.uvs[static_cast<std::size_t>(c[0])].cast<double>();
    const Eigen::Vector2d b = mesh.uvs[static_cast<std::size_t>(c[1])].cast<double>();
    const Eigen::Vector2d d = mesh.uvs[static_cast<std::size_t>(c[2])].cast<double>();
    const Eigen::Vector2d e1 = b - a;
    const Eigen::Vector2d e2 = d - a;
    return 0.5 * std::abs(e1.x() * e2.y() - e1.y() * e2.x());
}

double surface_area(const Mesh& mesh, std::size_t f) {
    const Eigen::Vector3i& t = mesh.faces[f];
    const Eigen::Vector3d a = mesh.vertices[static_cast<std::size_t>(t[0])];
    const Eigen::Vector3d b = mesh.vertices[static_cast<std::size_t>(t[1])];
    const Eigen::Vector3d c = mesh.vertices[static_cast<std::size_t>(t[2])];
    return 0.5 * (b - a).cross(c - a).norm();
}

TEST(MappingModes, OrthoMappingDensity) {
    // A gently undulating 20 m x 10 m surface (slopes under 15 degrees).
    Mesh mesh = make_grid(24, 20.0, 10.0, [](double x, double y) {
        return 0.8 * std::sin(0.4 * x) + 0.5 * std::cos(0.5 * y);
    });
    texturing::map_orthophoto(mesh, 2048, 4);
    ASSERT_EQ(mesh.uv_faces.size(), mesh.faces.size());
    EXPECT_TRUE(mesh.uv_page.empty());

    // Everything inside the page, north up (the top row of the mesh at small v).
    for (const Eigen::Vector2f& uv : mesh.uvs) {
        EXPECT_GE(uv.x(), 0.0f);
        EXPECT_LE(uv.x(), 1.0f);
        EXPECT_GE(uv.y(), 0.0f);
        EXPECT_LE(uv.y(), 1.0f);
    }
    EXPECT_LT(mesh.uvs.back().y(), mesh.uvs.front().y());  // y = 10 above y = 0
    EXPECT_GT(mesh.uvs[24].x(), mesh.uvs[0].x());          // east grows u

    double lo = 1e300;
    double hi = 0.0;
    for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
        const double density = uv_area(mesh, f) / surface_area(mesh, f);
        lo = std::min(lo, density);
        hi = std::max(hi, density);
    }
    EXPECT_LE((hi - lo) / (0.5 * (hi + lo)), 0.25);
}

TEST(MappingModes, SphericalMapping) {
    // A latitude/longitude sphere of radius 3 around (1, 2, -1).
    Mesh mesh;
    const Eigen::Vector3d centre(1.0, 2.0, -1.0);
    const int lat = 24;
    const int lon = 48;
    for (int a = 0; a <= lat; ++a) {
        const double polar = kPi * a / lat;
        for (int b = 0; b < lon; ++b) {
            const double az = 2.0 * kPi * b / lon;
            mesh.vertices.push_back(centre + 3.0 * Eigen::Vector3d(std::sin(polar) * std::sin(az),
                                                                    std::cos(polar),
                                                                    std::sin(polar) * std::cos(az)));
        }
    }
    for (int a = 0; a < lat; ++a) {
        for (int b = 0; b < lon; ++b) {
            const int b2 = (b + 1) % lon;
            const int p00 = a * lon + b;
            const int p01 = a * lon + b2;
            const int p10 = (a + 1) * lon + b;
            const int p11 = (a + 1) * lon + b2;
            mesh.faces.emplace_back(p00, p10, p11);
            mesh.faces.emplace_back(p00, p11, p01);
        }
    }
    const std::size_t seam = texturing::map_spherical(mesh);
    EXPECT_GT(seam, 0u);
    ASSERT_EQ(mesh.uv_faces.size(), mesh.faces.size());
    EXPECT_LE(mesh.uvs.size(), 2 * mesh.faces.size());

    // Every non-seam, non-pole corner reproduces the analytic equirectangular
    // pixel within 1 px on a 1024 x 512 panorama.
    const double w = 1024.0;
    const double h = 512.0;
    std::size_t checked = 0;
    for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
        for (int k = 0; k < 3; ++k) {
            const Eigen::Vector3d d = mesh.vertices[static_cast<std::size_t>(mesh.faces[f][k])] - centre;
            if (std::hypot(d.x(), d.z()) < 1e-6) {
                continue;  // pole
            }
            const Eigen::Vector2f uv = mesh.uvs[static_cast<std::size_t>(mesh.uv_faces[f][k])];
            const double u = std::atan2(d.x(), d.z()) / (2.0 * kPi) + 0.5;
            const double v = std::acos(d.y() / d.norm()) / kPi;
            if (std::abs(static_cast<double>(uv.x()) - u) > 0.25) {
                continue;  // seam corner pulled to the other edge
            }
            EXPECT_LE(std::abs(static_cast<double>(uv.x()) - u) * w, 1.0);
            EXPECT_LE(std::abs(static_cast<double>(uv.y()) - v) * h, 1.0);
            ++checked;
        }
    }
    EXPECT_GT(checked, mesh.faces.size());
    // All coordinates stay inside the panorama.
    for (const Eigen::Vector2f& uv : mesh.uvs) {
        EXPECT_GE(uv.x(), 0.0f);
        EXPECT_LE(uv.x(), 1.0f);
        EXPECT_GE(uv.y(), 0.0f);
        EXPECT_LE(uv.y(), 1.0f);
    }
}

TEST(MappingModes, CameraMapping) {
    // A planar target at z = 5 seen by an identity camera looking down +z.
    Mesh mesh = make_grid(6, 2.0, 2.0, [](double, double) { return 5.0; });
    for (Eigen::Vector3d& v : mesh.vertices) {
        v.x() -= 1.0;
        v.y() -= 1.0;
    }
    // Wind the faces towards the camera at the origin (normal along -z).
    for (Eigen::Vector3i& f : mesh.faces) {
        std::swap(f[1], f[2]);
    }
    texturing::MappingCamera cam;
    cam.id = 7;
    cam.calibration = Calibration::initial(CameraType::Frame, 640, 480, 800.0);
    const texturing::CameraMappingStats stats = texturing::map_camera(mesh, {cam});
    EXPECT_EQ(stats.faces_primary, mesh.faces.size());
    EXPECT_EQ(stats.faces_unmapped, 0u);
    ASSERT_EQ(mesh.uv_faces.size(), mesh.faces.size());
    for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
        for (int k = 0; k < 3; ++k) {
            const Eigen::Vector3d p = mesh.vertices[static_cast<std::size_t>(mesh.faces[f][k])];
            Eigen::Vector2d px;
            ASSERT_TRUE(cam.calibration.try_project(p, &px));
            const Eigen::Vector2f uv = mesh.uvs[static_cast<std::size_t>(mesh.uv_faces[f][k])];
            EXPECT_NEAR(static_cast<double>(uv.x()), px.x() / 640.0, 1e-3);
            EXPECT_NEAR(static_cast<double>(uv.y()), px.y() / 480.0, 1e-3);
        }
    }
}

TEST(MappingModes, CameraMappingFallsBackToNextCamera) {
    Mesh mesh = make_grid(2, 1.0, 1.0, [](double, double) { return 5.0; });
    for (Eigen::Vector3i& f : mesh.faces) {
        std::swap(f[1], f[2]);
    }
    texturing::MappingCamera behind;  // looks away from the target
    behind.calibration = Calibration::initial(CameraType::Frame, 100, 100, 100.0);
    behind.R = Eigen::Matrix3d::Identity();
    behind.R(2, 2) = -1.0;
    behind.R(1, 1) = -1.0;
    behind.t = Eigen::Vector3d::Zero();
    texturing::MappingCamera good;
    good.calibration = Calibration::initial(CameraType::Frame, 100, 100, 100.0);
    good.t = Eigen::Vector3d(-0.5, -0.5, 0.0);
    const texturing::CameraMappingStats stats = texturing::map_camera(mesh, {behind, good});
    EXPECT_EQ(stats.faces_primary, 0u);
    EXPECT_EQ(stats.faces_fallback, mesh.faces.size());
    // The second camera lives in tile (1, 0) of a 2 x 2 grid.
    for (const Eigen::Vector2f& uv : mesh.uvs) {
        EXPECT_GE(uv.x(), 0.5f);
        EXPECT_LE(uv.y(), 0.5f);
    }
}

TEST(MappingModes, AdaptiveOrthoWalls) {
    // A 4 x 4 floor at z = 0 plus a vertical wall along y = 0 (x in [0,4],
    // z in [0,3]); the wall normal points -y.
    Mesh mesh = make_grid(4, 4.0, 4.0, [](double, double) { return 0.0; });
    const std::size_t floor_faces = mesh.faces.size();
    const int base = static_cast<int>(mesh.vertices.size());
    mesh.vertices.emplace_back(0.0, 0.0, 0.0);
    mesh.vertices.emplace_back(4.0, 0.0, 0.0);
    mesh.vertices.emplace_back(4.0, 0.0, 3.0);
    mesh.vertices.emplace_back(0.0, 0.0, 3.0);
    mesh.faces.emplace_back(base, base + 1, base + 2);
    mesh.faces.emplace_back(base, base + 2, base + 3);

    ChartOptions options;
    const std::vector<Chart> charts = texturing::build_adaptive_charts(mesh, options);
    ASSERT_GE(charts.size(), 2u);
    EXPECT_EQ(charts[0].faces.size(), floor_faces);
    std::vector<int> seen(mesh.faces.size(), 0);
    for (const Chart& chart : charts) {
        ASSERT_EQ(chart.corner_uv.size(), chart.faces.size() * 3);
        for (const int f : chart.faces) {
            ++seen[static_cast<std::size_t>(f)];
        }
    }
    for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
        EXPECT_EQ(seen[f], 1) << "face " << f;
        const bool in_ortho =
            std::find(charts[0].faces.begin(), charts[0].faces.end(), static_cast<int>(f)) !=
            charts[0].faces.end();
        EXPECT_EQ(in_ortho, f < floor_faces);
    }

    // The wall keeps real area on the page (a pure top-down projection would
    // collapse it to nothing).
    PackOptions pack;
    pack.texture_size = 512;
    pack.padding_px = 4;
    pack_atlas(mesh, charts, pack);
    ASSERT_EQ(mesh.uv_faces.size(), mesh.faces.size());
    EXPECT_GT(uv_area(mesh, floor_faces), 0.0);
    EXPECT_GT(uv_area(mesh, floor_faces + 1), 0.0);
    // Equal texel density on the floor chart and the wall chart.
    const double floor_density = uv_area(mesh, 0) / surface_area(mesh, 0);
    const double wall_density = uv_area(mesh, floor_faces) / surface_area(mesh, floor_faces);
    EXPECT_NEAR(wall_density / floor_density, 1.0, 0.05);
}

TEST(MappingModes, AdaptiveOrthoClosedBoxKeepsTopAndBottomApart) {
    // A unit box: 8 corners, 12 faces, outward normals.
    Mesh box;
    for (int i = 0; i < 8; ++i) {
        box.vertices.emplace_back(i & 1, (i >> 1) & 1, (i >> 2) & 1);
    }
    const int quads[6][4] = {{0, 2, 3, 1}, {4, 5, 7, 6}, {0, 1, 5, 4},
                             {2, 6, 7, 3}, {0, 4, 6, 2}, {1, 3, 7, 5}};
    for (const auto& q : quads) {
        box.faces.emplace_back(q[0], q[1], q[2]);
        box.faces.emplace_back(q[0], q[2], q[3]);
    }
    // Faces 0-1 are the bottom (z = 0, normal -z), 2-3 the top (z = 1).
    ChartOptions options;
    const std::vector<Chart> charts = texturing::build_adaptive_charts(box, options);
    ASSERT_GE(charts.size(), 2u);
    auto chart_of = [&charts](int face) {
        for (std::size_t c = 0; c < charts.size(); ++c) {
            if (std::find(charts[c].faces.begin(), charts[c].faces.end(), face) !=
                charts[c].faces.end()) {
                return static_cast<int>(c);
            }
        }
        return -1;
    };
    EXPECT_EQ(chart_of(2), 0);  // top: the ortho chart
    EXPECT_EQ(chart_of(3), 0);
    EXPECT_NE(chart_of(0), 0);  // bottom: generic
    EXPECT_NE(chart_of(1), 0);
    EXPECT_EQ(charts[0].faces.size(), 2u);
}

}  // namespace
}  // namespace alphashape
