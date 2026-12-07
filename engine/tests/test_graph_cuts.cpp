// test_graph_cuts.cpp -- the shared max-flow solver, the 3-D Delaunay
// tetrahedralisation with its exact predicates, and graph-cuts meshing.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "base/algorithm/delaunay3d.hpp"
#include "base/algorithm/kdtree.hpp"
#include "base/algorithm/maxflow.hpp"
#include "base/algorithm/predicates.hpp"
#include "base/utils/error.hpp"
#include "base/utils/portable_rng.hpp"
#include "common/algorithm/mesh/graph_cuts.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "perf_gate.hpp"

namespace alphashape {
namespace {

using meshing::GraphCutsInput;
using meshing::GraphCutsOptions;
using meshing::GraphCutsResult;

constexpr double kPi = 3.14159265358979323846;

// -- scene helpers --------------------------------------------------------------

/// Appends one camera list per point: every camera in front of the point's
/// normal that `visible(point, camera)` accepts.
template <class Visible>
void assign_cameras(GraphCutsInput& input, Visible visible) {
    input.camera_offsets.assign(1, 0);
    input.camera_indices.clear();
    for (std::size_t i = 0; i < input.points.size(); ++i) {
        for (std::size_t c = 0; c < input.camera_centres.size(); ++c) {
            if (visible(i, c)) {
                input.camera_indices.push_back(static_cast<std::int32_t>(c));
            }
        }
        input.camera_offsets.push_back(input.camera_indices.size());
    }
}

Eigen::Vector3d fibonacci(std::size_t i, std::size_t n) {
    const double golden = kPi * (3.0 - std::sqrt(5.0));
    const double z = 1.0 - 2.0 * (static_cast<double>(i) + 0.5) / static_cast<double>(n);
    const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
    const double a = golden * static_cast<double>(i);
    return Eigen::Vector3d(r * std::cos(a), r * std::sin(a), z);
}

/// A noisy unit sphere seen from a ring of cameras on a larger sphere.
GraphCutsInput sphere_scene(std::size_t points, std::size_t cameras, std::uint32_t seed) {
    std::mt19937 rng(seed);
    GraphCutsInput input;
    for (std::size_t i = 0; i < points; ++i) {
        const Eigen::Vector3d dir = fibonacci(i, points);
        const double radius = 1.0 + rng::uniform_real(rng, -0.005, 0.005);
        input.points.push_back(dir * radius);
        input.normals.push_back(dir.cast<float>());
    }
    for (std::size_t c = 0; c < cameras; ++c) {
        input.camera_centres.push_back(4.0 * fibonacci(c, cameras));
    }
    assign_cameras(input, [&](std::size_t i, std::size_t c) {
        return input.normals[i].cast<double>().dot(input.camera_centres[c] - input.points[i]) > 0.0;
    });
    return input;
}

// The L-shaped prism: the polygon (0,0) (2,0) (2,1) (1,1) (1,2) (0,2), height 1.
bool in_prism(const Eigen::Vector3d& p) {
    if (p.z() < 0.0 || p.z() > 1.0) {
        return false;
    }
    return (p.x() >= 0.0 && p.x() <= 2.0 && p.y() >= 0.0 && p.y() <= 1.0) ||
           (p.x() >= 0.0 && p.x() <= 1.0 && p.y() >= 0.0 && p.y() <= 2.0);
}

struct Sample {
    Eigen::Vector3d point;
    Eigen::Vector3d normal;
};

/// Points of the prism's surface on a regular lattice of spacing `h`.
std::vector<Sample> prism_surface(double h) {
    std::vector<Sample> out;
    const int cells = static_cast<int>(std::lround(2.0 / h));
    for (int i = 0; i < cells; ++i) {
        for (int j = 0; j < cells; ++j) {
            const double x = (i + 0.5) * h;
            const double y = (j + 0.5) * h;
            if (!in_prism(Eigen::Vector3d(x, y, 0.5))) {
                continue;
            }
            out.push_back({Eigen::Vector3d(x, y, 0.0), Eigen::Vector3d(0.0, 0.0, -1.0)});
            out.push_back({Eigen::Vector3d(x, y, 1.0), Eigen::Vector3d(0.0, 0.0, 1.0)});
        }
    }
    struct Wall {
        Eigen::Vector2d from;
        Eigen::Vector2d to;
        Eigen::Vector2d normal;
    };
    auto wall_of = [](double x0, double y0, double x1, double y1, double nx, double ny) {
        return Wall{Eigen::Vector2d(x0, y0), Eigen::Vector2d(x1, y1), Eigen::Vector2d(nx, ny)};
    };
    const Wall walls[6] = {wall_of(0, 0, 2, 0, 0, -1), wall_of(2, 0, 2, 1, 1, 0),
                           wall_of(2, 1, 1, 1, 0, 1),  wall_of(1, 1, 1, 2, 1, 0),
                           wall_of(1, 2, 0, 2, 0, 1),  wall_of(0, 2, 0, 0, -1, 0)};
    for (const Wall& wall : walls) {
        const double length = (wall.to - wall.from).norm();
        const int along = static_cast<int>(std::lround(length / h));
        const int up = static_cast<int>(std::lround(1.0 / h));
        for (int i = 0; i < along; ++i) {
            const Eigen::Vector2d xy = wall.from + (wall.to - wall.from) * ((i + 0.5) / along);
            for (int j = 0; j < up; ++j) {
                out.push_back({Eigen::Vector3d(xy.x(), xy.y(), (j + 0.5) * h),
                               Eigen::Vector3d(wall.normal.x(), wall.normal.y(), 0.0)});
            }
        }
    }
    return out;
}

GraphCutsInput prism_scene(double h) {
    std::mt19937 rng(7);
    GraphCutsInput input;
    for (const Sample& s : prism_surface(h)) {
        Eigen::Vector3d p = s.point;
        for (int k = 0; k < 3; ++k) {
            p[k] += rng::uniform_real(rng, -0.15 * h, 0.15 * h);
        }
        input.points.push_back(p);
        input.normals.push_back(s.normal.cast<float>());
    }
    for (const double z : {-3.0, 0.5, 4.0}) {
        for (int a = 0; a < 12; ++a) {
            const double angle = 2.0 * kPi * a / 12.0;
            input.camera_centres.emplace_back(1.0 + 5.0 * std::cos(angle),
                                              1.0 + 5.0 * std::sin(angle), z);
        }
    }
    // A camera sees a sample when it faces it and the segment to it is clear.
    assign_cameras(input, [&](std::size_t i, std::size_t c) {
        const Eigen::Vector3d& p = input.points[i];
        const Eigen::Vector3d n = input.normals[i].cast<double>();
        const Eigen::Vector3d& cam = input.camera_centres[c];
        if (n.dot(cam - p) <= 0.0) {
            return false;
        }
        const Eigen::Vector3d start = p + 0.2 * n;
        const double length = (cam - start).norm();
        const int steps = static_cast<int>(length / (h / 3.0));
        for (int s = 0; s <= steps; ++s) {
            const Eigen::Vector3d q = start + (cam - start) * (static_cast<double>(s) / steps);
            if (in_prism(q)) {
                return false;
            }
        }
        return true;
    });
    return input;
}

// -- mesh measurements ------------------------------------------------------------

struct MeshTopology {
    long vertices = 0;
    long edges = 0;
    long faces = 0;
    bool edge_manifold = true;  ///< every edge has exactly two faces
};

MeshTopology topology(const Mesh& mesh) {
    std::map<std::pair<int, int>, int> uses;
    std::vector<char> used(mesh.vertices.size(), 0);
    for (const Eigen::Vector3i& f : mesh.faces) {
        for (int k = 0; k < 3; ++k) {
            const int a = f[k];
            const int b = f[(k + 1) % 3];
            ++uses[{std::min(a, b), std::max(a, b)}];
            used[static_cast<std::size_t>(a)] = 1;
        }
    }
    MeshTopology t;
    for (const char u : used) {
        t.vertices += u != 0 ? 1 : 0;
    }
    t.edges = static_cast<long>(uses.size());
    t.faces = static_cast<long>(mesh.faces.size());
    for (const auto& entry : uses) {
        if (entry.second != 2) {
            t.edge_manifold = false;
        }
    }
    return t;
}

double signed_volume(const Mesh& mesh) {
    double v = 0.0;
    for (const Eigen::Vector3i& f : mesh.faces) {
        const Eigen::Vector3d& a = mesh.vertices[static_cast<std::size_t>(f[0])];
        const Eigen::Vector3d& b = mesh.vertices[static_cast<std::size_t>(f[1])];
        const Eigen::Vector3d& c = mesh.vertices[static_cast<std::size_t>(f[2])];
        v += a.dot(b.cross(c)) / 6.0;
    }
    return v;
}

/// Points spread over the mesh: a barycentric lattice on every face.
std::vector<Eigen::Vector3d> mesh_samples(const Mesh& mesh, int subdivisions) {
    std::vector<Eigen::Vector3d> out;
    for (const Eigen::Vector3i& f : mesh.faces) {
        const Eigen::Vector3d& a = mesh.vertices[static_cast<std::size_t>(f[0])];
        const Eigen::Vector3d& b = mesh.vertices[static_cast<std::size_t>(f[1])];
        const Eigen::Vector3d& c = mesh.vertices[static_cast<std::size_t>(f[2])];
        for (int i = 0; i <= subdivisions; ++i) {
            for (int j = 0; i + j <= subdivisions; ++j) {
                const double u = static_cast<double>(i) / subdivisions;
                const double v = static_cast<double>(j) / subdivisions;
                out.push_back(a + u * (b - a) + v * (c - a));
            }
        }
    }
    return out;
}

double fraction_within(const std::vector<Eigen::Vector3d>& queries,
                       const std::vector<Eigen::Vector3d>& reference, double tolerance) {
    const KdTree tree = KdTree::build(reference);
    std::size_t hits = 0;
    std::vector<std::size_t> idx;
    std::vector<double> d2;
    for (const Eigen::Vector3d& q : queries) {
        tree.knn(q, 1, &idx, &d2);
        if (!d2.empty() && d2[0] <= tolerance * tolerance) {
            ++hits;
        }
    }
    return queries.empty() ? 0.0 : static_cast<double>(hits) / static_cast<double>(queries.size());
}

}  // namespace

// -- max-flow -------------------------------------------------------------------------

TEST(GraphCuts, MaxflowMatchesReference) {
    std::mt19937 rng(11);
    for (int trial = 0; trial < 40; ++trial) {
        const int n = 9;  // node 0 is the source, node n - 1 the sink
        struct Arc {
            int u;
            int v;
            double cap;
        };
        std::vector<Arc> arcs;
        for (int u = 0; u < n; ++u) {
            for (int v = 0; v < n; ++v) {
                if (u == v || v == 0 || u == n - 1) {
                    continue;
                }
                if (rng::uniform_real(rng, 0.0, 1.0) < 0.35) {
                    arcs.push_back({u, v, rng::uniform_real(rng, 0.2, 3.0)});
                }
            }
        }
        MaxFlow flow(n);
        for (const Arc& a : arcs) {
            flow.add_edge(a.u, a.v, a.cap);
        }
        flow.run(0, n - 1);
        const std::vector<char> side = flow.source_side(0);
        ASSERT_EQ(side[0], 1);
        ASSERT_EQ(side[static_cast<std::size_t>(n - 1)], 0);
        double solver_cut = 0.0;
        for (const Arc& a : arcs) {
            if (side[static_cast<std::size_t>(a.u)] != 0 && side[static_cast<std::size_t>(a.v)] == 0) {
                solver_cut += a.cap;
            }
        }
        // Brute force over every subset of the inner nodes on the source side.
        double best = 1e300;
        for (unsigned mask = 0; mask < (1u << (n - 2)); ++mask) {
            std::vector<char> in(static_cast<std::size_t>(n), 0);
            in[0] = 1;
            for (int k = 0; k < n - 2; ++k) {
                in[static_cast<std::size_t>(k + 1)] = ((mask >> k) & 1u) != 0 ? 1 : 0;
            }
            double cut = 0.0;
            for (const Arc& a : arcs) {
                if (in[static_cast<std::size_t>(a.u)] != 0 && in[static_cast<std::size_t>(a.v)] == 0) {
                    cut += a.cap;
                }
            }
            best = std::min(best, cut);
        }
        EXPECT_NEAR(solver_cut, best, 1e-9) << "trial " << trial;
    }
}

TEST(GraphCuts, SymmetricEdgeCutsLikeTwoDirectedEdges) {
    // source -3- a -1- b -3- sink with the middle edge undirected: the min cut
    // is the middle edge, value 1, and it separates {source, a} from {b, sink}.
    MaxFlow flow(4);
    flow.add_edge(2, 0, 3.0);  // source = 2, sink = 3
    flow.add_symmetric_edge(0, 1, 1.0);
    flow.add_edge(1, 3, 3.0);
    flow.run(2, 3);
    const std::vector<char> side = flow.source_side(2);
    EXPECT_EQ(side[0], 1);
    EXPECT_EQ(side[1], 0);
}

// -- predicates and the tetrahedralisation ---------------------------------------------

TEST(Delaunay3d, PredicateSigns) {
    const Eigen::Vector3d a(0, 0, 0);
    const Eigen::Vector3d b(1, 0, 0);
    const Eigen::Vector3d c(0, 1, 0);
    EXPECT_EQ(orient3d(a, b, c, Eigen::Vector3d(0, 0, -1)), 1);
    EXPECT_EQ(orient3d(a, b, c, Eigen::Vector3d(0, 0, 1)), -1);
    EXPECT_EQ(orient3d(a, b, c, Eigen::Vector3d(0.3, 0.3, 0)), 0);
    // d = (0,0,-1) makes (a, b, c, d) positive; the circumsphere is centred at
    // (0.5, 0.5, -0.5) with radius sqrt(0.75).
    const Eigen::Vector3d d(0, 0, -1);
    EXPECT_EQ(insphere(a, b, c, d, Eigen::Vector3d(0.5, 0.5, -0.5)), 1);
    EXPECT_EQ(insphere(a, b, c, d, Eigen::Vector3d(3, 3, 3)), -1);
    EXPECT_EQ(insphere(a, b, c, d, Eigen::Vector3d(1, 1, -1)), 0);
    // Nearly coplanar: the exact path must still decide.
    EXPECT_EQ(orient3d(a, b, c, Eigen::Vector3d(0.3, 0.3, 1e-12)), -1);
}

TEST(Delaunay3d, RandomPointsAreDelaunay) {
    std::mt19937 rng(5);
    std::vector<Eigen::Vector3d> pts;
    for (int i = 0; i < 80; ++i) {
        const double x = rng::uniform_real(rng, 0.0, 1.0);
        const double y = rng::uniform_real(rng, 0.0, 1.0);
        const double z = rng::uniform_real(rng, 0.0, 1.0);
        pts.emplace_back(x, y, z);
    }
    // Lattice points add exact cosphericity and coplanarity.
    for (int x = 0; x < 3; ++x) {
        for (int y = 0; y < 3; ++y) {
            for (int z = 0; z < 3; ++z) {
                pts.emplace_back(2.0 + x, y, z);
            }
        }
    }
    const Delaunay3d tri = delaunay3d(pts, Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(5, 3, 3));
    for (const char flag : tri.inserted) {
        EXPECT_EQ(flag, 1);
    }
    ASSERT_FALSE(tri.tets.empty());
    for (std::size_t t = 0; t < tri.tets.size(); ++t) {
        const Delaunay3d::Tet& tet = tri.tets[t];
        const auto v = [&](int i) -> const Eigen::Vector3d& {
            return tri.vertices[static_cast<std::size_t>(tet.v[i])];
        };
        ASSERT_GT(orient3d(v(0), v(1), v(2), v(3)), 0);
        for (int k = 0; k < 4; ++k) {
            const int nb = tet.n[k];
            if (nb < 0) {
                continue;
            }
            const Delaunay3d::Tet& other = tri.tets[static_cast<std::size_t>(nb)];
            bool back = false;
            for (int j = 0; j < 4; ++j) {
                back = back || other.n[j] == static_cast<int>(t);
            }
            ASSERT_TRUE(back);
        }
        for (std::size_t p = 0; p < tri.vertices.size(); ++p) {
            if (static_cast<int>(p) == tet.v[0] || static_cast<int>(p) == tet.v[1] ||
                static_cast<int>(p) == tet.v[2] || static_cast<int>(p) == tet.v[3]) {
                continue;
            }
            ASSERT_LE(insphere(v(0), v(1), v(2), v(3), tri.vertices[p]), 0)
                << "tet " << t << " has vertex " << p << " strictly inside its circumsphere";
        }
    }
    // Point location finds a tet that really contains the query.
    const Eigen::Vector3d q(0.4, 0.5, 0.6);
    const int found = tri.locate(q, -1);
    ASSERT_GE(found, 0);
    const Delaunay3d::Tet& tet = tri.tets[static_cast<std::size_t>(found)];
    for (int k = 0; k < 4; ++k) {
        Eigen::Vector3d corner[4];
        for (int i = 0; i < 4; ++i) {
            corner[i] = tri.vertices[static_cast<std::size_t>(tet.v[i])];
        }
        corner[k] = q;
        EXPECT_GE(orient3d(corner[0], corner[1], corner[2], corner[3]), 0);
    }
}

// -- graph cuts ----------------------------------------------------------------------------

TEST(GraphCuts, Watertight) {
    const GraphCutsInput input = sphere_scene(700, 30, 3);
    const GraphCutsResult result = meshing::graph_cuts_mesh(input, GraphCutsOptions{});
    const MeshTopology t = topology(result.mesh);
    EXPECT_TRUE(t.edge_manifold);
    EXPECT_EQ(t.vertices - t.edges + t.faces, 2) << "V=" << t.vertices << " E=" << t.edges
                                                  << " F=" << t.faces;
    // Outward winding: positive volume close to that of the unit ball.
    const double volume = signed_volume(result.mesh);
    EXPECT_GT(volume, 0.0);
    EXPECT_NEAR(volume, 4.0 / 3.0 * kPi, 0.25 * 4.0 / 3.0 * kPi);
    EXPECT_GT(result.rays_traced, 0u);
}

TEST(GraphCuts, F1OnLScene) {
    const double h = 0.1;
    const GraphCutsInput input = prism_scene(h);
    const GraphCutsResult result = meshing::graph_cuts_mesh(input, GraphCutsOptions{});
    // Reference surface at twice the sampling density, no jitter.
    std::vector<Eigen::Vector3d> truth;
    for (const Sample& s : prism_surface(h / 2.0)) {
        truth.push_back(s.point);
    }
    const std::vector<Eigen::Vector3d> mine = mesh_samples(result.mesh, 6);
    const double tolerance = 2.5 * h;
    const double precision = fraction_within(mine, truth, tolerance);
    const double recall = fraction_within(truth, mine, tolerance);
    const double f1 = 2.0 * precision * recall / (precision + recall);
    std::cout << "[graph cuts L scene] precision=" << precision << " recall=" << recall
              << " F1=" << f1 << " faces=" << result.mesh.faces.size() << "\n";
    EXPECT_GE(f1, 0.9);
}

TEST(GraphCuts, KnownOrientationRequired) {
    GraphCutsInput input = sphere_scene(200, 12, 1);
    input.normals.clear();
    EXPECT_THROW(meshing::graph_cuts_mesh(input, GraphCutsOptions{}), ValueError);
    // And no cameras at all is rejected too.
    GraphCutsInput no_cameras = sphere_scene(200, 12, 1);
    no_cameras.camera_centres.clear();
    EXPECT_THROW(meshing::graph_cuts_mesh(no_cameras, GraphCutsOptions{}), ValueError);
}

TEST(GraphCuts, SubsamplesUniformlyBeyondTheCap) {
    const GraphCutsInput input = sphere_scene(600, 24, 2);
    GraphCutsOptions options;
    options.max_points = 300;
    const GraphCutsResult result = meshing::graph_cuts_mesh(input, options);
    EXPECT_LE(result.points_used, 300u);
    EXPECT_NEAR(result.subsample_factor, 2.0, 1e-12);
    EXPECT_FALSE(result.mesh.faces.empty());
}

TEST(GraphCuts, BuildModelAlgorithmIsOptIn) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    const Params defaults = make_params(builtin_registry().require("BuildModel"));
    EXPECT_EQ(defaults.get_string("algorithm"), "auto");

    // Depth maps and height fields cannot go through graph cuts.
    {
        Params params = make_params(builtin_registry().require("BuildModel"));
        params.set("algorithm", ParamValue{std::string("graph_cuts")});
        EXPECT_THROW(run_task(builtin_registry(), document, "BuildModel", params), ValueError);
    }
    {
        Params params = make_params(builtin_registry().require("BuildModel"));
        params.set("algorithm", ParamValue{std::string("graph_cuts")});
        params.set("source_data", ParamValue{std::string("point_cloud")});
        params.set("surface_type", ParamValue{std::string("height_field")});
        EXPECT_THROW(run_task(builtin_registry(), document, "BuildModel", params), ValueError);
    }
    // A cloud without normals is not oriented.
    {
        PointCloud& cloud = chunk.point_cloud();
        for (int i = 0; i < 20; ++i) {
            cloud.points.emplace_back(i * 0.1, (i % 5) * 0.1, (i % 3) * 0.1);
        }
        Params params = make_params(builtin_registry().require("BuildModel"));
        params.set("algorithm", ParamValue{std::string("graph_cuts")});
        params.set("source_data", ParamValue{std::string("point_cloud")});
        EXPECT_THROW(run_task(builtin_registry(), document, "BuildModel", params), ValueError);
    }
    EXPECT_TRUE(chunk.model().empty());
}

TEST(GraphCuts, BuildModelAlgorithmValidation) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    const auto run = [&](const std::string& algorithm, const std::string& source) {
        Params params = make_params(builtin_registry().require("BuildModel"));
        params.set("algorithm", ParamValue{algorithm});
        params.set("source_data", ParamValue{source});
        run_task(builtin_registry(), document, "BuildModel", params);
    };
    EXPECT_THROW(run("poisson", "depth_maps"), ValueError);
    EXPECT_THROW(run("tvg", "point_cloud"), ValueError);
    EXPECT_THROW(run("tvg", "tie_points"), ValueError);
    EXPECT_THROW(run("bogus", "depth_maps"), ValueError);
}

TEST(GraphCuts, PerfTwoHundredThousandPoints) {
    const GraphCutsInput input = sphere_scene(200000, 24, 4);
    const auto start = std::chrono::steady_clock::now();
    const GraphCutsResult result = meshing::graph_cuts_mesh(input, GraphCutsOptions{});
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "[graph cuts perf] 200000 points: " << seconds << " s, " << result.cell_count
              << " cells, " << result.mesh.faces.size() << " faces\n";
    EXPECT_FALSE(result.mesh.faces.empty());
    if (test::perf_asserts_enabled()) {
        EXPECT_LE(seconds, 120.0);
    }
}

}  // namespace alphashape
