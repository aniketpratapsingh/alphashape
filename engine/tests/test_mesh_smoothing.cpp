// SmoothModel / DecimateModel: the smoothing operator, both tasks and their
// undoable edits.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "base/utils/error.hpp"
#include "base/utils/portable_rng.hpp"
#include "common/algorithm/mesh/decimate_task.hpp"
#include "common/algorithm/mesh/smooth.hpp"
#include "common/algorithm/mesh/smooth_task.hpp"
#include "common/commands/command.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "model/mesh/mesh.hpp"
#include "model/mesh/mesh_ops.hpp"
#include "perf_gate.hpp"

namespace alphashape {
namespace {

// ---------------------------------------------------------------------------
// Meshes
// ---------------------------------------------------------------------------

/// Icosphere of radius 1: a closed manifold, V - E + F == 2.
Mesh make_icosphere(int subdivisions) {
    const double t = (1.0 + std::sqrt(5.0)) / 2.0;
    std::vector<Eigen::Vector3d> verts = {
        {-1, t, 0}, {1, t, 0}, {-1, -t, 0}, {1, -t, 0}, {0, -1, t}, {0, 1, t},
        {0, -1, -t}, {0, 1, -t}, {t, 0, -1}, {t, 0, 1}, {-t, 0, -1}, {-t, 0, 1},
    };
    for (Eigen::Vector3d& v : verts) {
        v.normalize();
    }
    std::vector<Eigen::Vector3i> faces = {
        {0, 11, 5}, {0, 5, 1},  {0, 1, 7},   {0, 7, 10}, {0, 10, 11},
        {1, 5, 9},  {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
        {3, 9, 4},  {3, 4, 2},  {3, 2, 6},   {3, 6, 8},  {3, 8, 9},
        {4, 9, 5},  {2, 4, 11}, {6, 2, 10},  {8, 6, 7},  {9, 8, 1},
    };
    for (int s = 0; s < subdivisions; ++s) {
        std::map<std::pair<int, int>, int> midpoints;
        std::vector<Eigen::Vector3i> next;
        next.reserve(faces.size() * 4);
        const auto midpoint = [&](int a, int b) -> int {
            const std::pair<int, int> key(std::min(a, b), std::max(a, b));
            const auto it = midpoints.find(key);
            if (it != midpoints.end()) {
                return it->second;
            }
            Eigen::Vector3d m =
                0.5 * (verts[static_cast<std::size_t>(a)] + verts[static_cast<std::size_t>(b)]);
            m.normalize();
            const int index = static_cast<int>(verts.size());
            verts.push_back(m);
            midpoints.emplace(key, index);
            return index;
        };
        for (const Eigen::Vector3i& f : faces) {
            const int ab = midpoint(f[0], f[1]);
            const int bc = midpoint(f[1], f[2]);
            const int ca = midpoint(f[2], f[0]);
            next.push_back({f[0], ab, ca});
            next.push_back({f[1], bc, ab});
            next.push_back({f[2], ca, bc});
            next.push_back({ab, bc, ca});
        }
        faces.swap(next);
    }
    Mesh mesh;
    mesh.vertices = std::move(verts);
    mesh.faces = std::move(faces);
    return mesh;
}

/// The unit cube [0, 1]^3 with `n` x `n` quads (two triangles each) per side,
/// vertices shared along the edges, faces wound CCW seen from outside.
Mesh make_cube(int n) {
    Mesh mesh;
    std::map<std::tuple<int, int, int>, int> index;
    const auto vertex = [&](int x, int y, int z) -> int {
        const auto key = std::make_tuple(x, y, z);
        const auto it = index.find(key);
        if (it != index.end()) {
            return it->second;
        }
        const int id = static_cast<int>(mesh.vertices.size());
        mesh.vertices.emplace_back(static_cast<double>(x) / n, static_cast<double>(y) / n,
                                   static_cast<double>(z) / n);
        index.emplace(key, id);
        return id;
    };
    for (int axis = 0; axis < 3; ++axis) {
        for (int side = 0; side < 2; ++side) {
            const int fixed = side * n;
            const int u_axis = (axis + 1) % 3;
            const int v_axis = (axis + 2) % 3;
            const auto at = [&](int i, int j) -> int {
                int c[3] = {0, 0, 0};
                c[axis] = fixed;
                c[u_axis] = i;
                c[v_axis] = j;
                return vertex(c[0], c[1], c[2]);
            };
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    const int p00 = at(i, j);
                    const int p10 = at(i + 1, j);
                    const int p11 = at(i + 1, j + 1);
                    const int p01 = at(i, j + 1);
                    // (u, v, axis) is right-handed, so (p00, p10, p11) faces +axis.
                    if (side == 1) {
                        mesh.faces.emplace_back(p00, p10, p11);
                        mesh.faces.emplace_back(p00, p11, p01);
                    } else {
                        mesh.faces.emplace_back(p00, p11, p10);
                        mesh.faces.emplace_back(p00, p01, p11);
                    }
                }
            }
        }
    }
    return mesh;
}

/// A flat `n` x `n` quad sheet with a seeded height ripple, open on all sides.
Mesh make_sheet(int n) {
    Mesh mesh;
    std::mt19937_64 engine(7);
    const int stride = n + 1;
    mesh.vertices.reserve(static_cast<std::size_t>(stride) * static_cast<std::size_t>(stride));
    for (int j = 0; j <= n; ++j) {
        for (int i = 0; i <= n; ++i) {
            const double z = rng::normal(engine, 0.0, 0.1 / n);
            mesh.vertices.emplace_back(static_cast<double>(i) / n, static_cast<double>(j) / n, z);
        }
    }
    mesh.faces.reserve(static_cast<std::size_t>(n) * static_cast<std::size_t>(n) * 2);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const int a = j * stride + i;
            const int b = a + 1;
            const int c = a + stride + 1;
            const int d = a + stride;
            mesh.faces.emplace_back(a, b, c);
            mesh.faces.emplace_back(a, c, d);
        }
    }
    return mesh;
}

void add_noise(Mesh& mesh, double sigma, std::uint64_t seed) {
    std::mt19937_64 engine(seed);
    for (Eigen::Vector3d& v : mesh.vertices) {
        const double dx = rng::normal(engine, 0.0, sigma);
        const double dy = rng::normal(engine, 0.0, sigma);
        const double dz = rng::normal(engine, 0.0, sigma);
        v += Eigen::Vector3d(dx, dy, dz);
    }
}

/// Largest distance of any vertex from the unit sphere.
double hausdorff_to_unit_sphere(const Mesh& mesh) {
    double worst = 0.0;
    for (const Eigen::Vector3d& v : mesh.vertices) {
        worst = std::max(worst, std::abs(v.norm() - 1.0));
    }
    return worst;
}

double signed_volume(const Mesh& mesh) {
    double volume = 0.0;
    for (const Eigen::Vector3i& f : mesh.faces) {
        const Eigen::Vector3d& a = mesh.vertices[static_cast<std::size_t>(f[0])];
        const Eigen::Vector3d& b = mesh.vertices[static_cast<std::size_t>(f[1])];
        const Eigen::Vector3d& c = mesh.vertices[static_cast<std::size_t>(f[2])];
        volume += a.dot(b.cross(c)) / 6.0;
    }
    return volume;
}

/// Largest displacement between the cube's eight corners before and after.
double max_corner_move(const Mesh& before, const Mesh& after) {
    double worst = 0.0;
    for (std::size_t i = 0; i < before.vertices.size(); ++i) {
        const Eigen::Vector3d& v = before.vertices[i];
        bool corner = true;
        for (int k = 0; k < 3; ++k) {
            const double c = v[k];
            corner = corner && (std::abs(c) < 1e-12 || std::abs(c - 1.0) < 1e-12);
        }
        if (corner) {
            worst = std::max(worst, (after.vertices[i] - v).norm());
        }
    }
    return worst;
}

// ---------------------------------------------------------------------------
// A document holding one chunk whose active model is `mesh`
// ---------------------------------------------------------------------------

struct Scene {
    Document document;
    Chunk* chunk = nullptr;

    explicit Scene(const Mesh& mesh) {
        chunk = &document.workspace().add_chunk("Chunk 1");
        document.set_active_chunk_id(chunk->id());
        chunk->model() = mesh;
    }
    Scene(const Scene&) = delete;
    Scene& operator=(const Scene&) = delete;

    void run(const std::string& task, const std::vector<std::pair<std::string, ParamValue>>& extra) {
        Params params = make_params(builtin_registry().require(task));
        for (const auto& [name, value] : extra) {
            params.set(name, value);
        }
        run_task(builtin_registry(), document, task, params);
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// Smoothing
// ---------------------------------------------------------------------------

TEST(Smooth, ReducesNoiseOnSphere) {
    const Mesh clean = make_icosphere(4);
    Mesh noisy = clean;
    add_noise(noisy, 0.005, 11);
    const double before = hausdorff_to_unit_sphere(noisy);
    const double volume_before = signed_volume(noisy);
    ASSERT_GT(before, 0.0);

    for (const bool anisotropic : {true, false}) {
        Mesh smoothed = noisy;
        SmoothOptions options;
        options.anisotropic = anisotropic;
        smooth_mesh(smoothed, options);

        const double after = hausdorff_to_unit_sphere(smoothed);
        const double volume_change = std::abs(signed_volume(smoothed) / volume_before - 1.0);
        std::cout << "[smooth] anisotropic=" << anisotropic << " hausdorff " << before << " -> "
                  << after << ", volume change " << volume_change << "\n";
        EXPECT_LE(after, 0.7 * before) << "anisotropic=" << anisotropic;
        EXPECT_LE(volume_change, 0.01) << "anisotropic=" << anisotropic;
        EXPECT_EQ(smoothed.faces, noisy.faces);
    }
}

TEST(Smooth, PreservesCubeEdges) {
    const Mesh cube = make_cube(10);
    ASSERT_EQ(analyse_topology(cube).euler, 2L);

    Mesh anisotropic = cube;
    SmoothOptions options;
    options.anisotropic = true;
    smooth_mesh(anisotropic, options);

    Mesh isotropic = cube;
    options.anisotropic = false;
    smooth_mesh(isotropic, options);

    const double aniso_move = max_corner_move(cube, anisotropic);
    const double iso_move = max_corner_move(cube, isotropic);
    // Recorded comparison: corner displacement in cube edge lengths (edge = 1).
    std::cout << "[smooth] cube corner move: anisotropic " << aniso_move << ", isotropic "
              << iso_move << "\n";
    RecordProperty("anisotropic_corner_move", std::to_string(aniso_move));
    RecordProperty("isotropic_corner_move", std::to_string(iso_move));
    EXPECT_LE(aniso_move, 0.01);
    EXPECT_GT(iso_move, aniso_move);
}

TEST(Smooth, BoundaryAndOptionsAreRespected) {
    Mesh sheet = make_sheet(20);
    const Mesh original = sheet;
    smooth_mesh(sheet, SmoothOptions{});
    // Boundary vertices of an open mesh do not move; the interior does.
    EXPECT_EQ(sheet.vertices[0], original.vertices[0]);
    EXPECT_EQ(sheet.vertices[20], original.vertices[20]);
    EXPECT_NE(sheet.vertices[21 * 10 + 10], original.vertices[21 * 10 + 10]);

    Mesh untouched = original;
    SmoothOptions zero;
    zero.strength = 0.0;
    smooth_mesh(untouched, zero);
    EXPECT_EQ(untouched, original);

    SmoothOptions bad;
    bad.strength = 1.5;
    EXPECT_THROW(smooth_mesh(sheet, bad), ValueError);
    bad.strength = 0.5;
    bad.passes = 0;
    EXPECT_THROW(smooth_mesh(sheet, bad), ValueError);
    bad.passes = 21;
    EXPECT_THROW(smooth_mesh(sheet, bad), ValueError);
}

TEST(Smooth, PerfHalfMillionFaces) {
    Mesh sheet = make_sheet(500);
    ASSERT_EQ(sheet.faces.size(), 500000U);
    SmoothOptions options;
    const auto start = std::chrono::steady_clock::now();
    smooth_mesh(sheet, options);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "[smooth] 500k faces, one pass: " << seconds << " s\n";
    if (test::perf_asserts_enabled()) {
        EXPECT_LE(seconds, 3.0);
    }
}

// ---------------------------------------------------------------------------
// SmoothModel task
// ---------------------------------------------------------------------------

TEST(SmoothTask, RunsOnTheActiveModel) {
    Mesh noisy = make_icosphere(3);
    add_noise(noisy, 0.005, 5);
    Scene scene(noisy);
    scene.run("SmoothModel", {{"passes", ParamValue{std::int64_t{2}}}});
    const Mesh& after = scene.chunk->model();
    EXPECT_EQ(after.faces, noisy.faces);
    EXPECT_NE(after.vertices, noisy.vertices);
    EXPECT_LT(hausdorff_to_unit_sphere(after), hausdorff_to_unit_sphere(noisy));
}

TEST(SmoothTask, NeedsAModel) {
    Scene scene(make_icosphere(1));
    scene.chunk->model() = Mesh{};
    EXPECT_THROW(scene.run("SmoothModel", {}), ValueError);
}

TEST(SmoothTask, Undo) {
    Mesh noisy = make_icosphere(3);
    add_noise(noisy, 0.005, 3);
    Scene scene(noisy);

    UndoStack stack(&scene.document);
    stack.execute(make_smooth_model_command(*scene.chunk, SmoothOptions{}));
    const Mesh smoothed = scene.chunk->model();
    ASSERT_NE(smoothed.vertices, noisy.vertices);
    EXPECT_EQ(stack.undo_name(), "Smooth Model");

    stack.undo();
    EXPECT_EQ(scene.chunk->model(), noisy);
    stack.redo();
    EXPECT_EQ(scene.chunk->model(), smoothed);
}

// ---------------------------------------------------------------------------
// DecimateModel task
// ---------------------------------------------------------------------------

TEST(DecimateTask, PresetCounts) {
    const Mesh sphere = make_icosphere(5);
    const double faces = static_cast<double>(sphere.faces.size());
    ASSERT_EQ(sphere.faces.size(), 20480U);
    const std::vector<std::pair<std::string, double>> presets = {
        {"low", 1.0 / 8.0}, {"medium", 1.0 / 3.0}, {"high", 1.0}};
    for (const auto& [preset, fraction] : presets) {
        Scene scene(sphere);
        scene.run("DecimateModel", {{"face_count", ParamValue{preset}}});
        const double expected = faces * fraction;
        const double got = static_cast<double>(scene.chunk->model().faces.size());
        EXPECT_NEAR(got, expected, 0.1 * expected) << preset;
    }
    Scene custom(sphere);
    custom.run("DecimateModel", {{"face_count", ParamValue{std::string("custom")}},
                                 {"face_count_custom", ParamValue{std::int64_t{4000}}}});
    EXPECT_NEAR(static_cast<double>(custom.chunk->model().faces.size()), 4000.0, 400.0);
}

TEST(DecimateTask, PreservesTopology) {
    const Mesh sphere = make_icosphere(5);
    const MeshTopology before = analyse_topology(sphere);
    ASSERT_EQ(before.euler, 2L);

    Scene scene(sphere);
    scene.run("DecimateModel", {{"face_count", ParamValue{std::string("low")}}});
    const Mesh& after = scene.chunk->model();
    ASSERT_LT(after.faces.size(), sphere.faces.size());
    const MeshTopology topology = analyse_topology(after);
    EXPECT_EQ(topology.euler, before.euler);
    EXPECT_EQ(topology.nonmanifold_edges, 0U);
    EXPECT_EQ(topology.boundary_edges, 0U);
    EXPECT_EQ(topology.components, 1U);
}

TEST(DecimateTask, RejectsBadChoice) {
    EXPECT_THROW(decimate_target_faces("huge", 1, 100), ValueError);
    EXPECT_THROW(decimate_target_faces("custom", 0, 100), ValueError);
    EXPECT_EQ(decimate_target_faces("high", 1, 100), 100U);
}

TEST(DecimateTask, Undo) {
    const Mesh sphere = make_icosphere(4);
    Scene scene(sphere);

    UndoStack stack(&scene.document);
    stack.execute(make_decimate_model_command(*scene.chunk, "low", 1, true));
    const Mesh decimated = scene.chunk->model();
    ASSERT_LT(decimated.faces.size(), sphere.faces.size());
    EXPECT_EQ(stack.undo_name(), "Decimate Model");

    stack.undo();
    EXPECT_EQ(scene.chunk->model(), sphere);
    stack.redo();
    EXPECT_EQ(scene.chunk->model(), decimated);
}

TEST(DecimateTask, PerfToHundredThousand) {
    const Mesh sheet = make_sheet(500);
    Scene scene(sheet);
    const auto start = std::chrono::steady_clock::now();
    scene.run("DecimateModel", {{"face_count", ParamValue{std::string("custom")}},
                                {"face_count_custom", ParamValue{std::int64_t{100000}}}});
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "[decimate] 500k -> " << scene.chunk->model().faces.size() << " faces: "
              << seconds << " s\n";
    EXPECT_LE(scene.chunk->model().faces.size(), 105000U);
    if (test::perf_asserts_enabled()) {
        EXPECT_LE(seconds, 10.0);
    }
}

}  // namespace alphashape
