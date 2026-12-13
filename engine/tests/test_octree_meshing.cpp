// Out-of-core TV-L1 meshing: the brick-streamed pipeline (histograms, sweeps,
// per-brick marching tetrahedra, decimation) against the in-memory one, the
// properties of the merged surface (no duplicate vertices, watertight,
// deterministic), the decimation fallback, and BuildModel's out_of_core
// parameter.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include "base/algorithm/voxel_grid.hpp"
#include "base/io/scratch_dir.hpp"
#include "base/platform/memory.hpp"
#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "base/utils/rss_sampler.hpp"
#include "common/algorithm/mesh/brick_histogram.hpp"
#include "common/algorithm/mesh/build_model_task.hpp"
#include "common/algorithm/mesh/out_of_core_mesher.hpp"
#include "common/algorithm/mesh/tv_fusion.hpp"
#include "common/algorithm/stereo/depth_map_reader.hpp"
#include "common/core/chunk.hpp"
#include "common/core/depth_map_store.hpp"
#include "common/core/document.hpp"
#include "common/core/memory_budget.hpp"
#include "common/tasks/registry.hpp"
#include "model/camera/calibration.hpp"
#include "model/mesh/decimate.hpp"
#include "model/mesh/marching_tetrahedra.hpp"
#include "model/mesh/mesh_ops.hpp"

namespace alphashape::meshing {
namespace {

constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
constexpr double kSphereRadius = 0.4;

std::size_t sz(int v) { return static_cast<std::size_t>(v); }

// -- scene -------------------------------------------------------------------

struct Pose {
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
    Eigen::Vector3d eye = Eigen::Vector3d::Zero();
};

Pose look_at(const Eigen::Vector3d& eye, const Eigen::Vector3d& target) {
    const Eigen::Vector3d forward = (target - eye).normalized();
    Eigen::Vector3d up(0.0, 1.0, 0.0);
    if (std::abs(forward.dot(up)) > 0.99) {
        up = Eigen::Vector3d(0.0, 0.0, 1.0);
    }
    const Eigen::Vector3d right = forward.cross(up).normalized();
    const Eigen::Vector3d down = forward.cross(right);
    Pose pose;
    pose.R.row(0) = right;
    pose.R.row(1) = down;
    pose.R.row(2) = forward;
    pose.eye = eye;
    pose.t = -pose.R * eye;
    return pose;
}

struct Scene {
    std::vector<DepthMap> maps;
    std::vector<BrickCamera> cameras;
    std::vector<Pose> poses;
    Calibration calibration;
};

/// A ring of cameras looking at a unit-ish sphere at the origin.
Scene sphere_scene(int count, int size, double focal) {
    Scene scene;
    scene.calibration = Calibration::initial(CameraType::Frame, size, size, focal);
    for (int c = 0; c < count; ++c) {
        const double angle = 6.283185307179586 * c / count;
        const double lift = (c % 3 - 1) * 0.8;
        const Eigen::Vector3d eye(3.0 * std::cos(angle), lift, 3.0 * std::sin(angle));
        const Pose pose = look_at(eye, Eigen::Vector3d::Zero());
        BrickCamera camera;
        camera.camera_id = c;
        camera.calibration = scene.calibration;
        camera.R = pose.R;
        camera.t = pose.t;
        DepthMap map;
        map.camera_id = c;
        map.width = size;
        map.height = size;
        map.depths.assign(sz(size) * sz(size), -1.0F);
        const Eigen::Matrix3d world_from_camera = pose.R.transpose();
        for (int j = 0; j < size; ++j) {
            for (int i = 0; i < size; ++i) {
                const Eigen::Vector3d direction =
                    world_from_camera * scene.calibration.unproject(Eigen::Vector2d(i + 0.5, j + 0.5));
                const double b = pose.eye.dot(direction);
                const double disc =
                    b * b - (pose.eye.squaredNorm() - kSphereRadius * kSphereRadius);
                if (disc >= 0.0) {
                    const double hit = -b - std::sqrt(disc);
                    if (hit > 1e-9) {
                        map.depths[sz(j) * sz(size) + sz(i)] = static_cast<float>(hit);
                    }
                }
            }
        }
        scene.maps.push_back(std::move(map));
        scene.cameras.push_back(camera);
        scene.poses.push_back(pose);
    }
    return scene;
}

const Eigen::Vector3d kBoxMin(-1.0, -1.0, -1.0);
const Eigen::Vector3d kBoxMax(1.0, 1.0, 1.0);

OocFusionOptions fusion_options(int resolution, int brick, int iterations, int mask_radius) {
    OocFusionOptions options;
    options.resolution = resolution;
    options.brick = brick;
    options.iterations = iterations;
    options.mask_radius = mask_radius;
    return options;
}

OocSurface fuse(const Scene& scene, const OocFusionOptions& options, core::MemoryBudget& budget,
                const OocPhaseObserver* observer = nullptr) {
    const std::unique_ptr<DepthMapReader> reader = DepthMapReader::for_maps(scene.maps);
    return fuse_out_of_core(*reader, scene.cameras, kBoxMin, kBoxMax, options, budget, {},
                            observer);
}

// -- geometry ----------------------------------------------------------------

Eigen::Vector3d closest_point_on_triangle(const Eigen::Vector3d& p, const Eigen::Vector3d& a,
                                          const Eigen::Vector3d& b, const Eigen::Vector3d& c) {
    const Eigen::Vector3d ab = b - a;
    const Eigen::Vector3d ac = c - a;
    const Eigen::Vector3d ap = p - a;
    const double d1 = ab.dot(ap);
    const double d2 = ac.dot(ap);
    if (d1 <= 0.0 && d2 <= 0.0) return a;
    const Eigen::Vector3d bp = p - b;
    const double d3 = ab.dot(bp);
    const double d4 = ac.dot(bp);
    if (d3 >= 0.0 && d4 <= d3) return b;
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) return a + (d1 / (d1 - d3)) * ab;
    const Eigen::Vector3d cp = p - c;
    const double d5 = ab.dot(cp);
    const double d6 = ac.dot(cp);
    if (d6 >= 0.0 && d5 <= d6) return c;
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) return a + (d2 / (d2 - d6)) * ac;
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        return b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (c - b);
    }
    const double denom = 1.0 / (va + vb + vc);
    return a + ab * (vb * denom) + ac * (vc * denom);
}

/// Distance from each vertex of `from` to the surface of `to`, found through a
/// uniform grid of cell `cell` over the triangles of `to`.
std::vector<double> distances_to_surface(const Mesh& from, const Mesh& to, double cell) {
    std::map<std::tuple<int, int, int>, std::vector<int>> grid;
    const auto cell_of = [&](const Eigen::Vector3d& p) {
        return std::make_tuple(static_cast<int>(std::floor(p.x() / cell)),
                               static_cast<int>(std::floor(p.y() / cell)),
                               static_cast<int>(std::floor(p.z() / cell)));
    };
    for (std::size_t f = 0; f < to.faces.size(); ++f) {
        const Eigen::Vector3d& a = to.vertices[sz(to.faces[f][0])];
        const Eigen::Vector3d& b = to.vertices[sz(to.faces[f][1])];
        const Eigen::Vector3d& c = to.vertices[sz(to.faces[f][2])];
        const Eigen::Vector3d lo = a.cwiseMin(b).cwiseMin(c);
        const Eigen::Vector3d hi = a.cwiseMax(b).cwiseMax(c);
        const auto [x0, y0, z0] = cell_of(lo);
        const auto [x1, y1, z1] = cell_of(hi);
        for (int z = z0; z <= z1; ++z)
            for (int y = y0; y <= y1; ++y)
                for (int x = x0; x <= x1; ++x)
                    grid[std::make_tuple(x, y, z)].push_back(static_cast<int>(f));
    }
    std::vector<double> out;
    out.reserve(from.vertices.size());
    for (const Eigen::Vector3d& p : from.vertices) {
        double best = std::numeric_limits<double>::infinity();
        const auto [cx, cy, cz] = cell_of(p);
        for (int ring = 1; ring <= 3 && !std::isfinite(best); ++ring) {
            for (int z = cz - ring; z <= cz + ring; ++z)
                for (int y = cy - ring; y <= cy + ring; ++y)
                    for (int x = cx - ring; x <= cx + ring; ++x) {
                        const auto it = grid.find(std::make_tuple(x, y, z));
                        if (it == grid.end()) continue;
                        for (const int f : it->second) {
                            const Eigen::Vector3d q = closest_point_on_triangle(
                                p, to.vertices[sz(to.faces[sz(f)][0])],
                                to.vertices[sz(to.faces[sz(f)][1])],
                                to.vertices[sz(to.faces[sz(f)][2])]);
                            best = std::min(best, (q - p).norm());
                        }
                    }
        }
        out.push_back(best);
    }
    return out;
}

double percentile_of(std::vector<double> values, double fraction) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    return values[static_cast<std::size_t>(fraction * static_cast<double>(values.size() - 1))];
}

/// Symmetric p95 of the vertex-to-surface distances, in world units.
double symmetric_p95(const Mesh& a, const Mesh& b, double cell) {
    std::vector<double> both = distances_to_surface(a, b, cell);
    const std::vector<double> back = distances_to_surface(b, a, cell);
    both.insert(both.end(), back.begin(), back.end());
    return percentile_of(both, 0.95);
}

// -- in-memory reference -----------------------------------------------------

struct InMemory {
    Mesh mesh;  ///< extracted with the observed mask, before any cleanup
};

InMemory in_memory_surface(const Scene& scene, int resolution, int iterations) {
    std::vector<FusionView> views;
    for (std::size_t i = 0; i < scene.maps.size(); ++i) {
        FusionView view;
        view.map = &scene.maps[i];
        view.calibration = scene.cameras[i].calibration;
        view.R = scene.cameras[i].R;
        view.t = scene.cameras[i].t;
        views.push_back(view);
    }
    TvFusionOptions options;
    options.max_resolution = resolution;
    options.iterations = iterations;
    const VolumeResult volume = tv_l1_fusion(views, kBoxMin, kBoxMax, options);
    InMemory out;
    out.mesh = extract_isosurface(volume.field, volume.iso, &volume.observed);
    return out;
}

/// The in-memory pipeline's cleanup of a raw mesh to `target` faces.
Mesh in_memory_finish(Mesh mesh, std::size_t target) {
    remove_small_components(mesh, 0.01);
    if (target < mesh.faces.size()) {
        DecimateOptions options;
        options.target_faces = target;
        options.preserve_boundary = true;
        decimate_quadric(mesh, options);
    }
    remove_unreferenced_vertices(mesh);
    return mesh;
}

// -- the tests ---------------------------------------------------------------

TEST(OocMesh, MatchesInMemory) {
    constexpr int kResolution = 128;
    constexpr int kIterations = 60;
    const Scene scene = sphere_scene(8, 160, 200.0);
    const double voxel = 2.0 / kResolution;

    const InMemory reference = in_memory_surface(scene, kResolution, kIterations);
    core::MemoryBudget budget(512 * kMiB, "ooc-mesh-match");
    const OocSurface streamed = fuse(scene, fusion_options(kResolution, 8, kIterations, 1), budget);

    const double reference_vertices = static_cast<double>(reference.mesh.vertices.size());
    const double streamed_vertices = static_cast<double>(streamed.mesh.vertices.size());
    const double vertex_difference = std::abs(streamed_vertices - reference_vertices) /
                                     std::max(1.0, reference_vertices);
    const double raw_p95 = symmetric_p95(streamed.mesh, reference.mesh, 2.0 * voxel) / voxel;
    std::cout << "[ooc-mesh-match] raw vertices in_memory=" << reference.mesh.vertices.size()
              << " streamed=" << streamed.mesh.vertices.size()
              << " relative_diff=" << vertex_difference << " p95_hausdorff_voxels=" << raw_p95
              << " bricks=" << streamed.stats.bricks << " shared_vertices="
              << streamed.stats.shared_vertices << std::endl;
    ASSERT_GT(reference.mesh.faces.size(), 1000U);
    EXPECT_LE(vertex_difference, 0.02);
    EXPECT_LE(raw_p95, 1.0);

    const std::size_t target = reference.mesh.faces.size() / 4;
    const Mesh decimated_reference = in_memory_finish(reference.mesh, target);
    OocSurface copy = streamed;
    const Mesh decimated_streamed =
        finish_out_of_core_surface(std::move(copy), [&](std::size_t) { return target; });
    const double decimated_p95 =
        symmetric_p95(decimated_streamed, decimated_reference, 2.0 * voxel) / voxel;
    std::cout << "[ooc-mesh-match] decimated faces in_memory=" << decimated_reference.faces.size()
              << " streamed=" << decimated_streamed.faces.size()
              << " p95_hausdorff_voxels=" << decimated_p95 << std::endl;
    EXPECT_LE(decimated_p95, 1.0);
}

TEST(OocMesh, NoDuplicateVertices) {
    const Scene scene = sphere_scene(8, 128, 160.0);
    core::MemoryBudget budget(256 * kMiB, "ooc-mesh-dup");
    // Small bricks make plenty of brick faces for vertices to be shared across.
    const OocSurface surface = fuse(scene, fusion_options(64, 8, 15, 5), budget);
    const Mesh& mesh = surface.mesh;
    ASSERT_GT(mesh.vertices.size(), 500U);
    EXPECT_GT(surface.stats.shared_vertices, 0U);
    std::vector<std::size_t> order(mesh.vertices.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return std::make_tuple(mesh.vertices[a].x(), mesh.vertices[a].y(), mesh.vertices[a].z()) <
               std::make_tuple(mesh.vertices[b].x(), mesh.vertices[b].y(), mesh.vertices[b].z());
    });
    std::size_t duplicates = 0;
    for (std::size_t i = 0; i < order.size(); ++i) {
        for (std::size_t j = i + 1; j < order.size(); ++j) {
            const Eigen::Vector3d& a = mesh.vertices[order[i]];
            const Eigen::Vector3d& b = mesh.vertices[order[j]];
            if (b.x() - a.x() > 1e-9) break;
            if ((a - b).norm() < 1e-9) ++duplicates;
        }
    }
    EXPECT_EQ(duplicates, 0U);
    // No vertex is left unreferenced.
    std::vector<std::uint8_t> used(mesh.vertices.size(), 0U);
    for (const Eigen::Vector3i& f : mesh.faces)
        for (int k = 0; k < 3; ++k) used[sz(f[k])] = 1U;
    EXPECT_EQ(std::count(used.begin(), used.end(), std::uint8_t{0}), 0);
}

TEST(OocMesh, WatertightOnSphere) {
    const Scene scene = sphere_scene(8, 128, 160.0);
    core::MemoryBudget budget(256 * kMiB, "ooc-mesh-closed");
    const OocSurface surface = fuse(scene, fusion_options(64, 16, 15, 5), budget);
    // mask_radius 5 is BuildModel's default ("enabled" interpolation): it bridges
    // the few unmeasured voxels where no camera saw the sphere.
    const MeshTopology raw = analyse_topology(surface.mesh);
    std::cout << "[ooc-mesh-closed] faces=" << surface.mesh.faces.size()
              << " boundary_edges=" << raw.boundary_edges
              << " nonmanifold_edges=" << raw.nonmanifold_edges
              << " components=" << raw.components << " euler=" << raw.euler << std::endl;
    ASSERT_GT(surface.mesh.faces.size(), 500U);
    EXPECT_EQ(raw.components, 1U);
    EXPECT_EQ(raw.euler, 2);
    EXPECT_EQ(raw.boundary_edges, 0U);
    EXPECT_EQ(raw.nonmanifold_edges, 0U);

    OocSurface copy = surface;
    const Mesh finished = finish_out_of_core_surface(
        std::move(copy), [](std::size_t faces) { return faces / 3; });
    const MeshTopology after = analyse_topology(finished);
    EXPECT_EQ(after.boundary_edges, 0U);
    EXPECT_EQ(after.nonmanifold_edges, 0U);
}

TEST(OocMesh, FaceTargetRespected) {
    const Scene scene = sphere_scene(8, 128, 160.0);
    core::MemoryBudget budget(256 * kMiB, "ooc-mesh-target");
    const OocSurface surface = fuse(scene, fusion_options(64, 16, 15, 5), budget);
    ASSERT_GT(surface.mesh.faces.size(), 2000U);
    const std::size_t target = surface.mesh.faces.size() / 3;
    OocMeshStats stats;
    OocSurface copy = surface;
    const Mesh mesh = finish_out_of_core_surface(
        std::move(copy), [&](std::size_t) { return target; }, {}, &stats);
    const double error = std::abs(static_cast<double>(mesh.faces.size()) -
                                  static_cast<double>(target)) /
                         static_cast<double>(target);
    std::cout << "[ooc-mesh-target] raw=" << surface.mesh.faces.size() << " target=" << target
              << " final=" << mesh.faces.size() << " error=" << error << std::endl;
    EXPECT_FALSE(stats.per_brick_decimation);
    EXPECT_LE(error, 0.05);
}

TEST(OocMesh, DeterministicBuild) {
    const Scene scene = sphere_scene(8, 128, 160.0);
    core::MemoryBudget budget(256 * kMiB, "ooc-mesh-determinism");
    const OocFusionOptions options = fusion_options(48, 16, 12, 5);
    const OocSurface first = fuse(scene, options, budget);
    const OocSurface second = fuse(scene, options, budget);
    ASSERT_GT(first.mesh.faces.size(), 300U);
    EXPECT_TRUE(first.mesh == second.mesh);
    EXPECT_EQ(first.brick_face_end, second.brick_face_end);
    const auto target = [](std::size_t faces) { return faces / 2; };
    EXPECT_TRUE(finish_out_of_core_surface(first, target) ==
                finish_out_of_core_surface(second, target));
}

TEST(OocMesh, PerBrickDecimationFallback) {
    const Scene scene = sphere_scene(8, 128, 160.0);
    core::MemoryBudget budget(256 * kMiB, "ooc-mesh-perbrick");
    const OocSurface surface = fuse(scene, fusion_options(64, 16, 15, 5), budget);
    ASSERT_GT(surface.mesh.faces.size(), 2000U);
    ASSERT_GT(surface.brick_face_end.size(), 8U);

    // Vertices that faces of two bricks use.
    std::vector<std::int64_t> owner(surface.mesh.vertices.size(), -1);
    std::set<std::tuple<double, double, double>> seam_positions;
    std::size_t begin = 0;
    for (std::size_t brick = 0; brick < surface.brick_face_end.size(); ++brick) {
        for (std::size_t f = begin; f < surface.brick_face_end[brick]; ++f) {
            for (int k = 0; k < 3; ++k) {
                const std::size_t v = sz(surface.mesh.faces[f][k]);
                if (owner[v] < 0) {
                    owner[v] = static_cast<std::int64_t>(brick);
                } else if (owner[v] != static_cast<std::int64_t>(brick)) {
                    const Eigen::Vector3d& p = surface.mesh.vertices[v];
                    seam_positions.emplace(p.x(), p.y(), p.z());
                }
            }
        }
        begin = surface.brick_face_end[brick];
    }
    ASSERT_GT(seam_positions.size(), 50U);

    OocFinishOptions finish;
    finish.force_per_brick = true;
    const std::size_t target = surface.mesh.faces.size() / 3;
    OocMeshStats stats;
    OocSurface copy = surface;
    const Mesh mesh = finish_out_of_core_surface(
        std::move(copy), [&](std::size_t) { return target; }, finish, &stats);
    std::cout << "[ooc-mesh-perbrick] raw=" << surface.mesh.faces.size() << " target=" << target
              << " final=" << mesh.faces.size() << " seam_vertices=" << seam_positions.size()
              << std::endl;
    EXPECT_TRUE(stats.per_brick_decimation);
    EXPECT_LT(mesh.faces.size(), surface.mesh.faces.size() * 8 / 10);

    // Every seam vertex is still in the mesh, unmoved, so neighbouring bricks
    // still meet, and the surface is still closed.
    std::set<std::tuple<double, double, double>> kept;
    for (const Eigen::Vector3d& p : mesh.vertices) kept.emplace(p.x(), p.y(), p.z());
    std::size_t missing = 0;
    for (const auto& seam : seam_positions) missing += kept.count(seam) == 0 ? 1U : 0U;
    // A seam vertex whose every face lay in one brick after decimation may drop
    // out together with them; none may move.
    EXPECT_LE(missing, seam_positions.size() / 20);
    const MeshTopology topology = analyse_topology(mesh);
    EXPECT_EQ(topology.boundary_edges, 0U);
    EXPECT_EQ(topology.nonmanifold_edges, 0U);
}

// -- BuildModel --------------------------------------------------------------

Document scene_document(const Scene& scene, bool in_memory_maps, const std::filesystem::path& store_dir) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    Sensor sensor;
    sensor.type = CameraType::Frame;
    sensor.calibration = scene.calibration;
    chunk.sensors().push_back(sensor);
    for (std::size_t k = 0; k < scene.cameras.size(); ++k) {
        Camera camera;
        camera.id = static_cast<std::int32_t>(k);
        camera.sensor_id = 0;
        camera.enabled = true;
        Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
        pose.block<3, 3>(0, 0) = scene.cameras[k].R;
        pose.block<3, 1>(0, 3) = scene.cameras[k].t;
        camera.pose = pose;
        chunk.cameras().push_back(camera);
    }
    if (in_memory_maps) {
        for (const DepthMap& map : scene.maps) chunk.depth_maps().push_back(map);
    } else {
        std::vector<DepthMapInfo> infos = DepthMapReader::for_maps(scene.maps)->maps();
        for (DepthMapInfo& info : infos) info.revision = 1;
        DepthMapStore store = DepthMapStore::create(store_dir, infos);
        for (std::size_t m = 0; m < scene.maps.size(); ++m) {
            const DepthMap& map = scene.maps[m];
            const DepthMapInfo& info = infos[m];
            for (int ty = 0; ty < info.tile_rows; ++ty) {
                for (int tx = 0; tx < info.tile_cols; ++tx) {
                    const int x0 = tx * info.tile_size;
                    const int y0 = ty * info.tile_size;
                    DepthTile tile;
                    tile.width = std::min(info.tile_size, map.width - x0);
                    tile.height = std::min(info.tile_size, map.height - y0);
                    for (int ly = 0; ly < tile.height; ++ly)
                        for (int lx = 0; lx < tile.width; ++lx)
                            tile.depth.push_back(
                                map.depths[sz(y0 + ly) * sz(map.width) + sz(x0 + lx)]);
                    store.write_tile(map.camera_id, tx, ty, tile);
                }
            }
        }
        chunk.set_depth_map_store(std::make_shared<const DepthMapStore>(std::move(store)));
    }
    // Tie points only bound the volume: a lattice over [-1.2, 1.2]^3.
    for (int i = 0; i < 7; ++i)
        for (int j = 0; j < 7; ++j)
            for (int l = 0; l < 7; ++l) {
                Track track;
                track.point = Eigen::Vector3d(-1.2 + 0.4 * i, -1.2 + 0.4 * j, -1.2 + 0.4 * l);
                chunk.tie_points().tracks.push_back(std::move(track));
            }
    return document;
}

Params model_params(const std::string& out_of_core) {
    Params params = make_params(builtin_registry().require("BuildModel"));
    params.set("volume_resolution", ParamValue{std::int64_t{48}});
    params.set("face_count", ParamValue{std::string("custom")});
    params.set("face_count_custom", ParamValue{std::int64_t{100000}});
    params.set("vertex_colors", ParamValue{false});
    params.set("vertex_confidence", ParamValue{false});
    if (!out_of_core.empty()) {
        params.set("out_of_core", ParamValue{out_of_core});
    }
    return params;
}

const Mesh& run_model(Document& document, Params& params) {
    run_task(builtin_registry(), document, "BuildModel", params);
    return *document.active_chunk()->models().back().data;
}

struct GlobalLimitGuard {
    explicit GlobalLimitGuard(std::uint64_t bytes) { core::MemoryBudget::set_global_limit(bytes); }
    ~GlobalLimitGuard() { core::MemoryBudget::set_global_limit(core::default_limit_bytes()); }
};

TEST(OocMesh, AutoKeepsSmallInMemory) {
    const Scene scene = sphere_scene(8, 128, 160.0);
    Document automatic = scene_document(scene, true, {});
    Document disabled = scene_document(scene, true, {});

    reset_build_model_out_of_core_runs();
    Params auto_params = model_params("");  // the default is "auto"
    const Mesh mesh_auto = run_model(automatic, auto_params);
    EXPECT_EQ(build_model_out_of_core_runs(), 0U) << "a small volume must stay in memory";
    Params off_params = model_params("off");
    const Mesh mesh_off = run_model(disabled, off_params);
    EXPECT_EQ(build_model_out_of_core_runs(), 0U);
    ASSERT_FALSE(mesh_auto.faces.empty());
    EXPECT_TRUE(mesh_auto == mesh_off);

    // Explicitly on, the same scene is meshed through the bricks.
    Document streamed = scene_document(scene, true, {});
    Params on_params = model_params("on");
    const Mesh mesh_on = run_model(streamed, on_params);
    EXPECT_EQ(build_model_out_of_core_runs(), 1U);
    ASSERT_FALSE(mesh_on.faces.empty());
    std::vector<double> radii;
    for (const Eigen::Vector3d& v : mesh_on.vertices) radii.push_back(std::abs(v.norm() - kSphereRadius));
    std::cout << "[ooc-mesh-task] on faces=" << mesh_on.faces.size()
              << " off faces=" << mesh_off.faces.size()
              << " median_radius_error=" << percentile_of(radii, 0.5) << std::endl;
    EXPECT_LE(percentile_of(radii, 0.5), 0.03);
}

TEST(OocMesh, RejectsUnsupportedCombinations) {
    const Scene scene = sphere_scene(4, 64, 80.0);
    Document document = scene_document(scene, true, {});
    Params bogus = model_params("sometimes");
    EXPECT_THROW(run_task(builtin_registry(), document, "BuildModel", bogus), ValueError);
    Params masks = model_params("on");
    masks.set("volumetric_masks", ParamValue{true});
    EXPECT_THROW(run_task(builtin_registry(), document, "BuildModel", masks), ValueError);
    Params functional = model_params("on");
    functional.set("ooc_functional", ParamValue{std::string("tgv")});
    EXPECT_THROW(run_task(builtin_registry(), document, "BuildModel", functional), ValueError);
    Params cloud = model_params("on");
    cloud.set("source_data", ParamValue{std::string("point_cloud")});
    EXPECT_THROW(run_task(builtin_registry(), document, "BuildModel", cloud), ValueError);
    EXPECT_TRUE(document.active_chunk()->models().empty());
}

TEST(OocMesh, StoreBackedDepthMapsMesh) {
    const Scene scene = sphere_scene(4, 480, 600.0);
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() /
        ("alphashape_ooc_mesh_store_" + std::to_string(platform::process_id()));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    {
        Document document = scene_document(scene, false, dir);
        ASSERT_NE(document.active_chunk()->depth_map_store(), nullptr);
        // Four 480x480 maps are about 18.5 MiB in memory (21 bytes a pixel), more
        // than this limit, so the in-memory fusion cannot even load them.
        const GlobalLimitGuard guard(16 * kMiB);
        Params off = model_params("off");
        EXPECT_THROW(run_task(builtin_registry(), document, "BuildModel", off), core::BudgetError);
        EXPECT_TRUE(document.active_chunk()->models().empty());

        reset_build_model_out_of_core_runs();
        Params automatic = model_params("");
        const Mesh& mesh = run_model(document, automatic);
        EXPECT_EQ(build_model_out_of_core_runs(), 1U);
        ASSERT_FALSE(mesh.faces.empty());
        std::vector<double> radii;
        for (const Eigen::Vector3d& v : mesh.vertices) radii.push_back(std::abs(v.norm() - kSphereRadius));
        std::cout << "[ooc-mesh-store] faces=" << mesh.faces.size()
                  << " median_radius_error=" << percentile_of(radii, 0.5) << std::endl;
        EXPECT_LE(percentile_of(radii, 0.5), 0.03);
        EXPECT_NE(document.active_chunk()->depth_map_store(), nullptr);
    }
    std::filesystem::remove_all(dir, ec);
}

// -- heavy: memory bound -----------------------------------------------------

TEST(OocMesh, MemoryBounded) {
    constexpr std::uint64_t kBudget = 1024 * kMiB;
    constexpr int kResolution = 512;
    const Scene scene = sphere_scene(10, 480, 700.0);
    core::MemoryBudget budget(kBudget, "ooc-mesh-512");

    const std::uint64_t baseline = platform::current_resident_set_bytes();
    struct PhaseRecord {
        std::string name;
        double seconds = 0.0;
        std::uint64_t peak_growth = 0;
    };
    std::vector<PhaseRecord> records;
    std::unique_ptr<base::RssSampler> sampler;
    std::chrono::steady_clock::time_point phase_start;
    std::uint64_t phase_baseline = 0;
    OocPhaseObserver observer;
    observer.begin = [&](const std::string& name) {
        phase_baseline = platform::current_resident_set_bytes();
        std::cout << "[ooc-mesh] boundary phase=" << name << " event=begin rss_growth_mib="
                  << (phase_baseline > baseline ? phase_baseline - baseline : 0) / kMiB
                  << std::endl;
        phase_start = std::chrono::steady_clock::now();
        sampler = std::make_unique<base::RssSampler>(std::chrono::milliseconds(10), 65536);
    };
    observer.end = [&](const std::string& name) {
        sampler->stop();
        const std::uint64_t now = platform::current_resident_set_bytes();
        std::cout << "[ooc-mesh] boundary phase=" << name << " event=end rss_growth_mib="
                  << (now > baseline ? now - baseline : 0) / kMiB << std::endl;
        PhaseRecord record;
        record.name = name;
        record.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - phase_start).count();
        record.peak_growth = sampler->peak() > phase_baseline ? sampler->peak() - phase_baseline : 0;
        records.push_back(record);
        sampler.reset();
    };

    base::RssSampler overall(std::chrono::milliseconds(10), 65536);
    const auto started = std::chrono::steady_clock::now();
    OocSurface surface = fuse(scene, fusion_options(kResolution, 0, 8, 5), budget, &observer);
    const auto extracted = std::chrono::steady_clock::now();
    OocMeshStats stats;
    // As BuildModel does: decimation may use what the budget has left.
    OocFinishOptions finish;
    finish.memory_bytes = budget.available_bytes();
    const Mesh mesh = finish_out_of_core_surface(
        std::move(surface), [](std::size_t faces) { return faces / 5; }, finish, &stats);
    const double finish_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - extracted).count();
    const double total_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    overall.stop();
    const std::uint64_t growth = overall.peak() > baseline ? overall.peak() - baseline : 0;
    for (const PhaseRecord& record : records) {
        std::cout << "[ooc-mesh] phase=" << record.name << " seconds=" << record.seconds
                  << " peak_growth_mib=" << record.peak_growth / kMiB << std::endl;
    }
    std::cout << "[ooc-mesh] finish seconds=" << finish_seconds << " total_seconds=" << total_seconds
              << " rss_growth_mib=" << growth / kMiB << " bricks=" << stats.bricks
              << " raw_faces=" << stats.faces << " final_faces=" << mesh.faces.size()
              << " per_brick=" << stats.per_brick_decimation << std::endl;
    ASSERT_GT(mesh.faces.size(), 1000U);
    EXPECT_LE(growth, kBudget);
    EXPECT_EQ(budget.in_use(), 0U);
}

}  // namespace
}  // namespace alphashape::meshing
