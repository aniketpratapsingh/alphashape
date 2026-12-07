// Mesh surface area, enclosed volume and the statistics summary.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "model/mesh/mesh.hpp"
#include "model/mesh/mesh_ops.hpp"
#include "model/mesh/metrics.hpp"

namespace alphashape {
namespace {

constexpr double kPi = 3.14159265358979323846;

/// Flip every face whose normal points toward `centre`, so the mesh is wound
/// counter-clockwise seen from outside.
void orient_outward(Mesh& mesh, const Eigen::Vector3d& centre) {
    for (Eigen::Vector3i& f : mesh.faces) {
        const Eigen::Vector3d& a = mesh.vertices[static_cast<std::size_t>(f[0])];
        const Eigen::Vector3d& b = mesh.vertices[static_cast<std::size_t>(f[1])];
        const Eigen::Vector3d& c = mesh.vertices[static_cast<std::size_t>(f[2])];
        const Eigen::Vector3d normal = (b - a).cross(c - a);
        const Eigen::Vector3d middle = (a + b + c) / 3.0;
        if (normal.dot(middle - centre) < 0.0) {
            std::swap(f[1], f[2]);
        }
    }
}

/// The unit cube [0, 1]^3, 12 triangles, outward winding.
Mesh unit_cube() {
    Mesh mesh;
    for (int i = 0; i < 8; ++i) {
        mesh.vertices.emplace_back((i & 1) != 0 ? 1.0 : 0.0, (i & 2) != 0 ? 1.0 : 0.0,
                                   (i & 4) != 0 ? 1.0 : 0.0);
    }
    const int quads[6][4] = {{0, 1, 3, 2}, {4, 5, 7, 6}, {0, 1, 5, 4},
                             {2, 3, 7, 6}, {0, 2, 6, 4}, {1, 3, 7, 5}};
    for (const auto& q : quads) {
        mesh.faces.emplace_back(q[0], q[1], q[2]);
        mesh.faces.emplace_back(q[0], q[2], q[3]);
    }
    orient_outward(mesh, Eigen::Vector3d(0.5, 0.5, 0.5));
    return mesh;
}

/// A closed latitude/longitude sphere with a single vertex at each pole.
Mesh uv_sphere(double radius, const Eigen::Vector3d& centre, int rings, int segments) {
    Mesh mesh;
    mesh.vertices.push_back(centre + Eigen::Vector3d(0.0, radius, 0.0));
    for (int i = 1; i < rings; ++i) {
        const double theta = kPi * i / rings;
        for (int j = 0; j < segments; ++j) {
            const double phi = 2.0 * kPi * j / segments;
            mesh.vertices.push_back(centre + radius * Eigen::Vector3d(std::sin(theta) * std::cos(phi),
                                                                      std::cos(theta),
                                                                      std::sin(theta) * std::sin(phi)));
        }
    }
    mesh.vertices.push_back(centre - Eigen::Vector3d(0.0, radius, 0.0));
    const int bottom = static_cast<int>(mesh.vertices.size()) - 1;
    for (int j = 0; j < segments; ++j) {
        const int j2 = (j + 1) % segments;
        mesh.faces.emplace_back(0, 1 + j, 1 + j2);
        const int last = 1 + (rings - 2) * segments;
        mesh.faces.emplace_back(bottom, last + j2, last + j);
    }
    for (int i = 0; i + 2 < rings; ++i) {
        for (int j = 0; j < segments; ++j) {
            const int j2 = (j + 1) % segments;
            const int a = 1 + i * segments + j;
            const int b = 1 + i * segments + j2;
            const int c = 1 + (i + 1) * segments + j;
            const int d = 1 + (i + 1) * segments + j2;
            mesh.faces.emplace_back(a, c, b);
            mesh.faces.emplace_back(b, c, d);
        }
    }
    orient_outward(mesh, centre);
    return mesh;
}

}  // namespace

TEST(Metrics, CubeAreaVolume) {
    const Mesh cube = unit_cube();
    ASSERT_EQ(cube.faces.size(), 12U);
    EXPECT_NEAR(mesh_surface_area(cube), 6.0, 1e-9);
    EXPECT_NEAR(mesh_signed_volume(cube), 1.0, 1e-9);
    EXPECT_NEAR(mesh_volume(cube), 1.0, 1e-9);

    // The volume of a closed mesh does not depend on where it sits.
    Mesh moved = cube;
    for (Eigen::Vector3d& v : moved.vertices) {
        v += Eigen::Vector3d(1.0e4, -2.5e3, 77.0);
    }
    EXPECT_NEAR(mesh_signed_volume(moved), 1.0, 1e-6);
    EXPECT_NEAR(mesh_surface_area(moved), 6.0, 1e-6);
}

TEST(Metrics, CubeStatistics) {
    const MeshStatistics stats = compute_mesh_statistics(unit_cube());
    EXPECT_EQ(stats.vertex_count, 8U);
    EXPECT_EQ(stats.face_count, 12U);
    EXPECT_EQ(stats.edge_count, 18U);
    EXPECT_EQ(stats.euler_characteristic, 2L);
    EXPECT_EQ(stats.components, 1U);
    EXPECT_TRUE(stats.is_closed);
    EXPECT_EQ(stats.boundary_edges, 0U);
    EXPECT_EQ(stats.nonmanifold_edges, 0U);
    EXPECT_NEAR(stats.area, 6.0, 1e-9);
    EXPECT_NEAR(stats.volume, 1.0, 1e-9);
    EXPECT_NEAR(stats.min_edge_length, 1.0, 1e-12);
    EXPECT_NEAR(stats.max_edge_length, std::sqrt(2.0), 1e-12);
    EXPECT_NEAR(stats.mean_edge_length, (12.0 + 6.0 * std::sqrt(2.0)) / 18.0, 1e-12);
}

TEST(Metrics, TwoComponentsAreCounted) {
    Mesh both = unit_cube();
    const Mesh other = unit_cube();
    const int offset = static_cast<int>(both.vertices.size());
    for (const Eigen::Vector3d& v : other.vertices) {
        both.vertices.push_back(v + Eigen::Vector3d(5.0, 0.0, 0.0));
    }
    for (const Eigen::Vector3i& f : other.faces) {
        both.faces.push_back(f + Eigen::Vector3i::Constant(offset));
    }
    const MeshStatistics stats = compute_mesh_statistics(both);
    EXPECT_EQ(stats.components, 2U);
    EXPECT_EQ(stats.euler_characteristic, 4L);
    EXPECT_NEAR(stats.volume, 2.0, 1e-9);
    EXPECT_NEAR(stats.area, 12.0, 1e-9);
}

TEST(Metrics, SphereApproximation) {
    const double radius = 2.0;
    const Mesh sphere = uv_sphere(radius, Eigen::Vector3d(1.0, 2.0, 3.0), 70, 144);
    ASSERT_GE(sphere.faces.size(), 19000U);
    ASSERT_LE(sphere.faces.size(), 21000U);
    const double exact_area = 4.0 * kPi * radius * radius;
    const double exact_volume = 4.0 / 3.0 * kPi * radius * radius * radius;
    EXPECT_NEAR(mesh_surface_area(sphere) / exact_area, 1.0, 0.03);
    EXPECT_NEAR(mesh_signed_volume(sphere) / exact_volume, 1.0, 0.02);
    const MeshStatistics stats = compute_mesh_statistics(sphere);
    EXPECT_TRUE(stats.is_closed);
    EXPECT_EQ(stats.euler_characteristic, 2L);
    EXPECT_GT(stats.volume, 0.0);
}

TEST(Metrics, OpenMeshVolumeSign) {
    Mesh open = uv_sphere(1.0, Eigen::Vector3d::Zero(), 40, 80);
    // Remove a cap: drop the faces that touch the north pole vertex.
    open.faces.erase(std::remove_if(open.faces.begin(), open.faces.end(),
                                    [](const Eigen::Vector3i& f) {
                                        return f[0] == 0 || f[1] == 0 || f[2] == 0;
                                    }),
                     open.faces.end());
    ASSERT_FALSE(analyse_topology(open).boundary_edges == 0);
    EXPECT_GT(mesh_signed_volume(open), 0.0);
    EXPECT_FALSE(compute_mesh_statistics(open).is_closed);

    Mesh inward = open;
    for (Eigen::Vector3i& f : inward.faces) {
        std::swap(f[1], f[2]);
    }
    EXPECT_LT(mesh_signed_volume(inward), 0.0);
    EXPECT_NEAR(mesh_volume(inward, true), mesh_volume(open, false), 1e-12);
    EXPECT_GT(mesh_volume(inward, true), 0.0);
    EXPECT_LT(mesh_volume(inward, false), 0.0);
}

TEST(Metrics, EmptyMeshIsAllZero) {
    const Mesh empty;
    EXPECT_EQ(mesh_surface_area(empty), 0.0);
    EXPECT_EQ(mesh_signed_volume(empty), 0.0);
    const MeshStatistics stats = compute_mesh_statistics(empty);
    EXPECT_EQ(stats.face_count, 0U);
    EXPECT_FALSE(stats.is_closed);
    EXPECT_EQ(stats.mean_edge_length, 0.0);
}

TEST(Metrics, OutOfRangeFacesAreIgnored) {
    Mesh cube = unit_cube();
    cube.faces.emplace_back(0, 1, 99);
    EXPECT_NEAR(mesh_surface_area(cube), 6.0, 1e-9);
    EXPECT_NEAR(mesh_signed_volume(cube), 1.0, 1e-9);
}

}  // namespace alphashape
