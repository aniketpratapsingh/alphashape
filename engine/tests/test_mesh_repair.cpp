// CleanModel / CloseHoles / FixTopology / RemoveComponents: the repair
// operators, their tasks and their undoable edits.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "base/utils/error.hpp"
#include "common/algorithm/mesh/close_holes.hpp"
#include "common/algorithm/mesh/repair_tasks.hpp"
#include "common/algorithm/mesh/topology.hpp"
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

/// Icosphere of radius 1 (outward CCW): a closed manifold.
Mesh make_icosphere(int subdivisions, const Eigen::Vector3d& offset = Eigen::Vector3d::Zero()) {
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
    for (const Eigen::Vector3d& v : verts) {
        mesh.vertices.push_back(v + offset);
    }
    mesh.faces = std::move(faces);
    return mesh;
}

constexpr double kMajor = 3.0;
constexpr double kMinor = 1.0;

/// A torus with `nu` x `nv` quads (two triangles each); every vertex is shared.
Mesh make_torus(int nu, int nv) {
    Mesh mesh;
    const double two_pi = 2.0 * std::acos(-1.0);
    for (int i = 0; i < nu; ++i) {
        for (int j = 0; j < nv; ++j) {
            const double u = two_pi * i / nu;
            const double v = two_pi * j / nv;
            const double ring = kMajor + kMinor * std::cos(v);
            mesh.vertices.emplace_back(ring * std::cos(u), ring * std::sin(u),
                                       kMinor * std::sin(v));
        }
    }
    const auto id = [&](int i, int j) { return (i % nu) * nv + (j % nv); };
    for (int i = 0; i < nu; ++i) {
        for (int j = 0; j < nv; ++j) {
            mesh.faces.emplace_back(id(i, j), id(i + 1, j), id(i + 1, j + 1));
            mesh.faces.emplace_back(id(i, j), id(i + 1, j + 1), id(i, j + 1));
        }
    }
    return mesh;
}

/// A flat `n` x `n` quad sheet in the z = 0 plane (2 n^2 triangles).
Mesh make_sheet(int n) {
    Mesh mesh;
    for (int y = 0; y <= n; ++y) {
        for (int x = 0; x <= n; ++x) {
            mesh.vertices.emplace_back(x, y, 0.0);
        }
    }
    const auto id = [&](int x, int y) { return y * (n + 1) + x; };
    for (int y = 0; y < n; ++y) {
        for (int x = 0; x < n; ++x) {
            mesh.faces.emplace_back(id(x, y), id(x + 1, y), id(x + 1, y + 1));
            mesh.faces.emplace_back(id(x, y), id(x + 1, y + 1), id(x, y + 1));
        }
    }
    return mesh;
}

/// Mesh `a` followed by mesh `b` (indices shifted).
Mesh combine(const Mesh& a, const Mesh& b) {
    Mesh out = a;
    const int shift = static_cast<int>(a.vertices.size());
    out.vertices.insert(out.vertices.end(), b.vertices.begin(), b.vertices.end());
    for (const Eigen::Vector3i& f : b.faces) {
        out.faces.emplace_back(f[0] + shift, f[1] + shift, f[2] + shift);
    }
    return out;
}

/// Remove the faces flagged in `drop`.
void erase_faces(Mesh& mesh, const std::set<std::size_t>& drop) {
    std::vector<Eigen::Vector3i> kept;
    for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
        if (drop.count(f) == 0) {
            kept.push_back(mesh.faces[f]);
        }
    }
    mesh.faces = std::move(kept);
}

/// Like erase_faces, keeping uv_faces in step.
void erase_faces_with_uvs(Mesh& mesh, const std::set<std::size_t>& drop) {
    std::vector<Eigen::Vector3i> uv_faces;
    for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
        if (drop.count(f) == 0) {
            uv_faces.push_back(mesh.uv_faces[f]);
        }
    }
    erase_faces(mesh, drop);
    mesh.uv_faces = std::move(uv_faces);
}

/// Faces that use vertex `v`.
std::set<std::size_t> star_of(const Mesh& mesh, int v) {
    std::set<std::size_t> faces;
    for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
        if (mesh.faces[f][0] == v || mesh.faces[f][1] == v || mesh.faces[f][2] == v) {
            faces.insert(f);
        }
    }
    return faces;
}

/// Every directed edge occurs once and its reverse exists (a consistently
/// oriented closed surface).
bool consistently_oriented(const Mesh& mesh) {
    std::map<std::pair<int, int>, int> directed;
    for (const Eigen::Vector3i& f : mesh.faces) {
        for (int e = 0; e < 3; ++e) {
            ++directed[{f[e], f[(e + 1) % 3]}];
        }
    }
    for (const auto& entry : directed) {
        if (entry.second != 1 ||
            directed.count({entry.first.second, entry.first.first}) == 0) {
            return false;
        }
    }
    return true;
}

double signed_volume(const Mesh& mesh) {
    double volume = 0.0;
    for (const Eigen::Vector3i& f : mesh.faces) {
        volume += mesh.vertices[static_cast<std::size_t>(f[0])].dot(
            mesh.vertices[static_cast<std::size_t>(f[1])].cross(
                mesh.vertices[static_cast<std::size_t>(f[2])]));
    }
    return volume / 6.0;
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

    void run(const std::string& task,
             const std::vector<std::pair<std::string, ParamValue>>& extra) {
        Params params = make_params(builtin_registry().require(task));
        for (const auto& [name, value] : extra) {
            params.set(name, value);
        }
        run_task(builtin_registry(), document, task, params);
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// CloseHoles
// ---------------------------------------------------------------------------

TEST(CloseHoles, TorusPuncture) {
    const Mesh torus = make_torus(24, 12);
    const MeshTopology before = analyse_topology(torus);
    ASSERT_EQ(before.euler, 0);
    ASSERT_EQ(before.boundary_edges, 0U);

    Mesh punctured = torus;
    std::set<std::size_t> drop = star_of(punctured, 5 * 12 + 3);
    // A second, quad-shaped puncture: both triangles of one cell.
    drop.insert(2 * (18 * 12 + 6));
    drop.insert(2 * (18 * 12 + 6) + 1);
    erase_faces(punctured, drop);
    ASSERT_EQ(analyse_topology(punctured).boundary_edges, 6U + 4U);

    Scene scene(punctured);
    scene.run("CloseHoles", {});
    const Mesh& closed = scene.chunk->model();
    const MeshTopology after = analyse_topology(closed);
    EXPECT_EQ(after.euler, 0);
    EXPECT_EQ(after.boundary_edges, 0U);
    EXPECT_EQ(after.nonmanifold_edges, 0U);
    // The six-face star is patched with four triangles; the quad with two.
    EXPECT_EQ(closed.faces.size(), torus.faces.size() - 2);
    EXPECT_TRUE(consistently_oriented(closed));

    double worst = 0.0;
    for (const Eigen::Vector3d& v : closed.vertices) {
        const double ring = std::hypot(v.x(), v.y());
        const double distance = std::hypot(ring - kMajor, v.z());
        worst = std::max(worst, std::abs(distance - kMinor));
    }
    EXPECT_LE(worst, 0.02 * kMinor);
}

TEST(CloseHoles, RespectsMaxSize) {
    Mesh punctured = make_torus(24, 12);
    erase_faces(punctured, star_of(punctured, 5 * 12 + 3));  // a 6-edge hole
    Scene scene(punctured);
    scene.run("CloseHoles", {{"max_hole_size", ParamValue{std::int64_t{5}}}});
    EXPECT_EQ(analyse_topology(scene.chunk->model()).boundary_edges, 6U);
    scene.run("CloseHoles", {{"max_hole_size", ParamValue{std::int64_t{6}}}});
    EXPECT_EQ(analyse_topology(scene.chunk->model()).boundary_edges, 0U);
}

TEST(CloseHoles, LargeHoleGetsACapVertex) {
    // The border of a sheet is a loop longer than the exact-triangulation
    // limit, so it is capped with a fan around one new centroid vertex.
    Mesh sheet = make_sheet(60);  // border loop of 240 edges
    const std::size_t faces = sheet.faces.size();
    const std::size_t vertices = sheet.vertices.size();
    ASSERT_EQ(find_hole_loops(sheet).size(), 1U);
    EXPECT_EQ(close_holes(sheet, 1000), 1U);
    EXPECT_EQ(analyse_topology(sheet).boundary_edges, 0U);
    EXPECT_EQ(sheet.vertices.size(), vertices + 1);
    EXPECT_EQ(sheet.faces.size(), faces + 240);
}

TEST(CloseHoles, Undo) {
    Mesh punctured = make_torus(24, 12);
    erase_faces(punctured, star_of(punctured, 5 * 12 + 3));
    Scene scene(punctured);
    UndoStack stack(&scene.document);
    stack.execute(make_close_holes_command(*scene.chunk, 100));
    EXPECT_EQ(stack.undo_name(), "Close Holes");
    const Mesh closed = scene.chunk->model();
    ASSERT_NE(closed.faces.size(), punctured.faces.size());
    stack.undo();
    EXPECT_EQ(scene.chunk->model(), punctured);
    stack.redo();
    EXPECT_EQ(scene.chunk->model(), closed);
}

TEST(CloseHoles, KeepsTextureCoordinates) {
    Mesh torus = make_torus(24, 12);
    for (std::size_t v = 0; v < torus.vertices.size(); ++v) {
        torus.uvs.emplace_back(static_cast<float>(v / 12) / 24.0f,
                               static_cast<float>(v % 12) / 12.0f);
    }
    torus.uv_faces = torus.faces;
    erase_faces_with_uvs(torus, star_of(torus, 5 * 12 + 3));
    ASSERT_EQ(torus.uv_faces.size(), torus.faces.size());
    const Mesh before = torus;

    std::size_t added = 0;
    EXPECT_EQ(close_holes(torus, 100, nullptr, &added), 1U);
    EXPECT_EQ(added, 4U);
    ASSERT_EQ(torus.uv_faces.size(), torus.faces.size());
    for (std::size_t f = 0; f < before.faces.size(); ++f) {
        EXPECT_EQ(torus.uv_faces[f], before.uv_faces[f]);
    }
    for (const Eigen::Vector3i& uv : torus.uv_faces) {
        for (int c = 0; c < 3; ++c) {
            EXPECT_GE(uv[c], 0);
            EXPECT_LT(static_cast<std::size_t>(uv[c]), torus.uvs.size());
        }
    }
    // New corners reuse the texture coordinate of their vertex.
    for (std::size_t f = before.faces.size(); f < torus.faces.size(); ++f) {
        for (int c = 0; c < 3; ++c) {
            EXPECT_EQ(torus.uv_faces[f][c], torus.faces[f][c]);
        }
    }

    // A long loop gets a cap vertex whose texture coordinate is appended.
    Mesh sheet = make_sheet(60);
    for (const Eigen::Vector3d& v : sheet.vertices) {
        sheet.uvs.emplace_back(static_cast<float>(v.x()) / 60.0f, static_cast<float>(v.y()) / 60.0f);
    }
    sheet.uv_faces = sheet.faces;
    const std::size_t pool = sheet.uvs.size();
    close_holes(sheet, 1000);
    ASSERT_EQ(sheet.uv_faces.size(), sheet.faces.size());
    EXPECT_EQ(sheet.uvs.size(), pool + 1);
    EXPECT_NEAR(static_cast<double>(sheet.uvs.back().x()), 0.5, 0.05);
}

TEST(CloseHoles, NeedsAModel) {
    Scene scene(make_torus(8, 6));
    scene.chunk->model() = Mesh{};
    EXPECT_THROW(scene.run("CloseHoles", {}), ValueError);
}

// ---------------------------------------------------------------------------
// CleanModel
// ---------------------------------------------------------------------------

TEST(CleanModel, EqualThresholdBoundaries) {
    // An 80-face sphere and a 20-face sphere: 0.25 * 80 is exactly 20.
    const Mesh both =
        combine(make_icosphere(1), make_icosphere(0, Eigen::Vector3d(10.0, 0.0, 0.0)));
    ASSERT_EQ(both.faces.size(), 100U);
    {
        Scene scene(both);
        scene.run("CleanModel", {{"min_component_faces", ParamValue{0.25}}});
        EXPECT_EQ(scene.chunk->model().faces.size(), 100U);  // equal to the threshold: kept
    }
    {
        Scene scene(both);
        scene.run("CleanModel", {{"min_component_faces", ParamValue{0.26}}});
        EXPECT_EQ(scene.chunk->model().faces.size(), 80U);
        EXPECT_EQ(scene.chunk->model().vertices.size(), 42U);
    }
}

TEST(CleanModel, DefaultsChangeNothing) {
    const Mesh both =
        combine(make_icosphere(1), make_icosphere(0, Eigen::Vector3d(10.0, 0.0, 0.0)));
    Scene scene(both);
    scene.run("CleanModel", {});
    EXPECT_EQ(scene.chunk->model(), both);
}

TEST(CleanModel, RemovesSliversAndClosesHoles) {
    Mesh sphere = make_icosphere(2);
    const std::size_t good = sphere.faces.size();
    // A sliver triangle hanging off the surface.
    const int a = static_cast<int>(sphere.vertices.size());
    sphere.vertices.emplace_back(2.0, 0.0, 0.0);
    sphere.vertices.emplace_back(2.5, 0.0, 0.0);
    sphere.vertices.emplace_back(3.0, 1e-6, 0.0);
    sphere.faces.emplace_back(a, a + 1, a + 2);
    EXPECT_LT(face_quality(sphere, good), 1e-3);
    EXPECT_GT(face_quality(sphere, 0), 0.5);

    erase_faces(sphere, star_of(sphere, 7));
    Scene scene(sphere);
    scene.run("CleanModel", {{"min_face_quality", ParamValue{0.1}},
                             {"max_hole_size", ParamValue{std::int64_t{20}}}});
    const MeshTopology topo = analyse_topology(scene.chunk->model());
    EXPECT_EQ(topo.boundary_edges, 0U);
    EXPECT_EQ(topo.components, 1U);
    EXPECT_EQ(topo.euler, 2);
}

TEST(CleanModel, RejectsBadFraction) {
    Scene scene(make_icosphere(1));
    EXPECT_THROW(scene.run("CleanModel", {{"min_component_faces", ParamValue{1.5}}}),
                 ValueError);
}

// ---------------------------------------------------------------------------
// FixTopology
// ---------------------------------------------------------------------------

TEST(FixTopology, WeldsDuplicateVertices) {
    Mesh quad;
    quad.vertices = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 0}, {1, 1, 0}};
    quad.faces = {{0, 1, 2}, {4, 5, 3}};
    ASSERT_EQ(analyse_topology(quad).components, 2U);
    Scene scene(quad);
    scene.run("FixTopology", {});
    const Mesh& fixed = scene.chunk->model();
    EXPECT_EQ(fixed.vertices.size(), 4U);
    EXPECT_EQ(fixed.faces.size(), 2U);
    const MeshTopology topo = analyse_topology(fixed);
    EXPECT_EQ(topo.components, 1U);
    EXPECT_EQ(topo.boundary_edges, 4U);
    EXPECT_EQ(topo.nonmanifold_edges, 0U);
}

TEST(FixTopology, RemovesDegenerateAndDuplicateFaces) {
    Mesh mesh;
    mesh.vertices = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1e-9}};
    mesh.faces = {{0, 1, 2}, {2, 1, 0}, {0, 3, 1}, {0, 0, 1}};
    FixTopologyOptions options;
    const FixTopologyReport report = fix_topology(mesh, options);
    EXPECT_EQ(report.welded_vertices, 1U);
    EXPECT_EQ(mesh.faces.size(), 1U);
    EXPECT_EQ(mesh.vertices.size(), 3U);
}

TEST(FixTopology, SplitsNonManifoldEdge) {
    Mesh mesh;
    mesh.vertices = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}};
    // Three triangles share the edge 0-1.
    mesh.faces = {{0, 1, 2}, {1, 0, 3}, {0, 1, 4}};
    ASSERT_EQ(analyse_topology(mesh).nonmanifold_edges, 1U);
    Scene scene(mesh);
    scene.run("FixTopology", {});
    const MeshTopology topo = analyse_topology(scene.chunk->model());
    EXPECT_EQ(topo.nonmanifold_edges, 0U);
    EXPECT_EQ(topo.components, 3U);
    EXPECT_EQ(scene.chunk->model().faces.size(), 3U);

    Scene without_fill(mesh);
    without_fill.run("FixTopology", {{"fix_and_fill", ParamValue{false}}});
    EXPECT_EQ(analyse_topology(without_fill.chunk->model()).nonmanifold_edges, 0U);
}

TEST(FixTopology, SplitSheetsKeepTheirCracksClosable) {
    // Two spheres touching along nothing but a shared vertex become two
    // separate closed sheets.
    Mesh a = make_icosphere(1);
    Mesh b = make_icosphere(1, Eigen::Vector3d(2.0, 0.0, 0.0));
    // Weld b's leftmost vertex onto a's rightmost by reusing the index.
    int a_right = 0;
    int b_left = 0;
    for (std::size_t i = 0; i < a.vertices.size(); ++i) {
        if (a.vertices[i].x() > a.vertices[static_cast<std::size_t>(a_right)].x()) {
            a_right = static_cast<int>(i);
        }
    }
    for (std::size_t i = 0; i < b.vertices.size(); ++i) {
        if (b.vertices[i].x() < b.vertices[static_cast<std::size_t>(b_left)].x()) {
            b_left = static_cast<int>(i);
        }
    }
    b.vertices[static_cast<std::size_t>(b_left)] = a.vertices[static_cast<std::size_t>(a_right)];
    Mesh both = combine(a, b);
    FixTopologyOptions options;
    const FixTopologyReport report = fix_topology(both, options);
    // The two vertices are welded into one, then split apart again.
    EXPECT_EQ(report.welded_vertices, 1U);
    EXPECT_EQ(report.split_vertices, 1U);
    const MeshTopology topo = analyse_topology(both);
    EXPECT_EQ(topo.components, 2U);
    EXPECT_EQ(topo.boundary_edges, 0U);
}

TEST(FixTopology, ConsistentOrientation) {
    Mesh sphere = make_icosphere(2);
    for (std::size_t f = 0; f < sphere.faces.size(); f += 7) {
        std::swap(sphere.faces[f][1], sphere.faces[f][2]);
    }
    ASSERT_FALSE(consistently_oriented(sphere));
    Scene scene(sphere);
    scene.run("FixTopology", {});
    EXPECT_TRUE(consistently_oriented(scene.chunk->model()));
    EXPECT_GT(signed_volume(scene.chunk->model()), 0.0);

    // A fully inverted closed surface is turned outward.
    Mesh inverted = make_icosphere(1);
    for (Eigen::Vector3i& f : inverted.faces) {
        std::swap(f[1], f[2]);
    }
    ASSERT_LT(signed_volume(inverted), 0.0);
    FixTopologyOptions options;
    fix_topology(inverted, options);
    EXPECT_GT(signed_volume(inverted), 0.0);
    EXPECT_TRUE(consistently_oriented(inverted));
}

TEST(FixTopology, Undo) {
    Mesh sphere = make_icosphere(1);
    std::swap(sphere.faces[3][1], sphere.faces[3][2]);
    Scene scene(sphere);
    UndoStack stack(&scene.document);
    stack.execute(make_fix_topology_command(*scene.chunk, FixTopologyOptions{}));
    EXPECT_EQ(stack.undo_name(), "Fix Topology");
    EXPECT_NE(scene.chunk->model(), sphere);
    stack.undo();
    EXPECT_EQ(scene.chunk->model(), sphere);
}

// ---------------------------------------------------------------------------
// RemoveComponents
// ---------------------------------------------------------------------------

TEST(RemoveComponents, Count) {
    Mesh mesh = combine(make_icosphere(1), make_icosphere(0, Eigen::Vector3d(10.0, 0.0, 0.0)));
    const int base = static_cast<int>(mesh.vertices.size());
    mesh.vertices.emplace_back(20, 0, 0);
    mesh.vertices.emplace_back(21, 0, 0);
    mesh.vertices.emplace_back(20, 1, 0);
    mesh.faces.emplace_back(base, base + 1, base + 2);  // a lone triangle

    Mesh copy = mesh;
    EXPECT_EQ(remove_components_below(copy, 1), 0U);
    EXPECT_EQ(copy, mesh);
    EXPECT_EQ(remove_components_below(copy, 20), 1U);  // only the triangle; 20 stays
    EXPECT_EQ(copy.faces.size(), 100U);
    EXPECT_EQ(remove_components_below(copy, 21), 1U);
    EXPECT_EQ(copy.faces.size(), 80U);
    EXPECT_EQ(analyse_topology(copy).components, 1U);

    Scene scene(mesh);
    scene.run("RemoveComponents", {{"min_component_faces", ParamValue{std::int64_t{30}}}});
    EXPECT_EQ(scene.chunk->model().faces.size(), 80U);
}

TEST(RemoveComponents, RefusesToEmptyTheModel) {
    Scene scene(make_icosphere(1));
    EXPECT_THROW(
        scene.run("RemoveComponents", {{"min_component_faces", ParamValue{std::int64_t{1000}}}}),
        ValueError);
    EXPECT_EQ(scene.chunk->model().faces.size(), 80U);
}

TEST(RemoveComponents, Undo) {
    const Mesh mesh =
        combine(make_icosphere(1), make_icosphere(0, Eigen::Vector3d(10.0, 0.0, 0.0)));
    Scene scene(mesh);
    UndoStack stack(&scene.document);
    stack.execute(make_remove_components_command(*scene.chunk, 50));
    EXPECT_EQ(scene.chunk->model().faces.size(), 80U);
    stack.undo();
    EXPECT_EQ(scene.chunk->model(), mesh);
}

// ---------------------------------------------------------------------------
// Performance
// ---------------------------------------------------------------------------

TEST(MeshRepair, PerfMillionFaces) {
    Mesh sheet = make_sheet(708);  // about one million faces
    ASSERT_GE(sheet.faces.size(), 1000000U);
    // Punch a thousand small holes (one vertex star each).
    std::set<int> centres;
    const int stride = 22;
    for (int y = 2; y < 706; y += stride) {
        for (int x = 2; x < 706; x += stride) {
            centres.insert(y * 709 + x);
        }
    }
    std::set<std::size_t> drop;
    for (std::size_t f = 0; f < sheet.faces.size(); ++f) {
        for (int c = 0; c < 3; ++c) {
            if (centres.count(sheet.faces[f][c]) != 0) {
                drop.insert(f);
            }
        }
    }
    erase_faces(sheet, drop);

    Mesh closing = sheet;
    auto start = std::chrono::steady_clock::now();
    const std::size_t closed = close_holes(closing, 100);
    const double close_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "[repair] close " << closed << " holes in " << sheet.faces.size()
              << " faces: " << close_seconds << " s\n";
    EXPECT_GT(closed, 900U);

    start = std::chrono::steady_clock::now();
    FixTopologyOptions options;
    fix_topology(closing, options);
    const double fix_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "[repair] fix topology: " << fix_seconds << " s\n";
    EXPECT_EQ(analyse_topology(closing).nonmanifold_edges, 0U);
    if (test::perf_asserts_enabled()) {
        EXPECT_LE(close_seconds, 20.0);
        EXPECT_LE(fix_seconds, 10.0);
    }
}

}  // namespace alphashape
