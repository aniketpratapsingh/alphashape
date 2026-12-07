// RefineModel: photoconsistent mesh refinement against a textured unit sphere
// seen by synthetic cameras. The photographs are rendered analytically (ray vs.
// sphere, colour = a fixed 3-D texture), so the true surface is known exactly
// and the refinement can be scored against it.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <map>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "base/utils/error.hpp"
#include "common/algorithm/mesh/refine.hpp"
#include "common/algorithm/mesh/refine_view.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "image/image.hpp"
#include "model/camera/calibration.hpp"
#include "model/mesh/mesh.hpp"
#include "perf_gate.hpp"

namespace alphashape {
namespace {

constexpr double kPi = 3.14159265358979323846;

/// Icosphere of radius 1 (closed, outward-wound).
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
        faces = std::move(next);
    }
    Mesh mesh;
    mesh.vertices = std::move(verts);
    mesh.faces = std::move(faces);
    return mesh;
}

/// A multi-frequency 3-D texture of a surface point, in [0, 1]. Wavelengths of
/// 0.14-0.17 units are 15-25 px in the test photographs, so a 7x7 patch sees
/// a third of a period: a sub-patch parallax visibly lowers the correlation.
double texture(const Eigen::Vector3d& p) {
    const double v = std::sin(41.0 * p.x() + 13.0 * p.y()) +
                     std::sin(37.0 * p.y() - 29.0 * p.z() + 1.0) +
                     std::sin(43.0 * p.z() + 17.0 * p.x() + 2.0);
    return 0.5 + v / 6.0;
}

struct TestCamera {
    Calibration calibration;
    Eigen::Matrix3d R;
    Eigen::Vector3d t;
    Eigen::Vector3d centre;
};

/// `count` cameras on a sphere of radius `distance` looking at the origin.
std::vector<TestCamera> make_cameras(int count, double distance, int size, double focal) {
    std::vector<TestCamera> cameras;
    const double golden = kPi * (3.0 - std::sqrt(5.0));
    for (int i = 0; i < count; ++i) {
        const double z = 1.0 - 2.0 * (static_cast<double>(i) + 0.5) / static_cast<double>(count);
        const double r = std::sqrt(1.0 - z * z);
        const double phi = golden * static_cast<double>(i);
        TestCamera cam;
        cam.centre = distance * Eigen::Vector3d(r * std::cos(phi), r * std::sin(phi), z);
        const Eigen::Vector3d forward = (-cam.centre).normalized();
        const Eigen::Vector3d right = forward.cross(Eigen::Vector3d::UnitZ()).normalized();
        const Eigen::Vector3d down = forward.cross(right);
        cam.R.row(0) = right;
        cam.R.row(1) = down;
        cam.R.row(2) = forward;
        cam.t = -cam.R * cam.centre;
        cam.calibration = Calibration::initial(CameraType::Frame, size, size, focal);
        cameras.push_back(std::move(cam));
    }
    return cameras;
}

/// Render the textured unit sphere (or a constant grey when `flat`) as seen by `cam`.
Image render_sphere(const TestCamera& cam, bool flat) {
    const int w = cam.calibration.width;
    const int h = cam.calibration.height;
    Image image(w, h, 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const Eigen::Vector3d ray_cam = cam.calibration.unproject(
                Eigen::Vector2d(static_cast<double>(x) + 0.5, static_cast<double>(y) + 0.5));
            const Eigen::Vector3d dir = cam.R.transpose() * ray_cam;
            const double b = cam.centre.dot(dir);
            const double c = cam.centre.squaredNorm() - 1.0;
            const double disc = b * b - c;
            double value = 0.1;  // background
            if (flat) {
                value = 0.5;
            } else if (disc >= 0.0) {
                const Eigen::Vector3d hit = cam.centre + (-b - std::sqrt(disc)) * dir;
                value = texture(hit.normalized());
            }
            const std::uint8_t byte =
                static_cast<std::uint8_t>(std::lround(std::clamp(value, 0.0, 1.0) * 255.0));
            for (int ch = 0; ch < 3; ++ch) {
                image.at(x, y, ch) = byte;
            }
        }
    }
    return image;
}

std::vector<RefineView> make_views(int count, int size, double focal, bool flat = false) {
    std::vector<RefineView> views;
    for (const TestCamera& cam : make_cameras(count, 4.0, size, focal)) {
        views.push_back(
            make_refine_view(render_sphere(cam, flat), cam.calibration, cam.R, cam.t, 4096));
    }
    return views;
}

/// Radial error of a smooth, low-frequency surface displacement (up to ~0.05).
Mesh perturb(Mesh mesh) {
    for (Eigen::Vector3d& v : mesh.vertices) {
        const Eigen::Vector3d d = v.normalized();
        const double bump = 0.03 * std::sin(3.1 * d.x() + 0.7) * std::cos(2.3 * d.y()) +
                            0.02 * std::sin(4.3 * d.z() + 1.1);
        v = d * (1.0 + bump);
    }
    return mesh;
}

std::vector<double> radial_errors(const Mesh& mesh) {
    std::vector<double> errors;
    errors.reserve(mesh.vertices.size());
    for (const Eigen::Vector3d& v : mesh.vertices) {
        errors.push_back(std::abs(v.norm() - 1.0));
    }
    return errors;
}

double mean_of(const std::vector<double>& values) {
    double sum = 0.0;
    for (double v : values) {
        sum += v;
    }
    return sum / static_cast<double>(values.size());
}

double median_of(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

constexpr int kImage = 360;
constexpr double kFocal = 520.0;

}  // namespace

TEST(RefineModel, ImprovesSyntheticSphere) {
    const Mesh start = perturb(make_icosphere(3));
    const std::vector<RefineView> views = make_views(10, kImage, kFocal);

    Mesh mesh = start;
    RefineOptions options;  // 4 iterations: the "medium" quality
    const RefineResult result = refine_mesh(mesh, views, options);
    ASSERT_TRUE(result.completed);

    const std::vector<double> err_before = radial_errors(start);
    const std::vector<double> err_after = radial_errors(mesh);
    const double mean_before = mean_of(err_before);
    const double mean_after = mean_of(err_after);
    const double median_before = median_of(err_before);
    const double median_after = median_of(err_after);
    const auto quantile = [](std::vector<double> v, double q) {
        std::sort(v.begin(), v.end());
        return v[static_cast<std::size_t>(q * static_cast<double>(v.size() - 1))];
    };
    const double max_before = quantile(err_before, 1.0);
    const double max_after = quantile(err_after, 1.0);
    std::size_t worse = 0;
    std::size_t worst = 0;
    for (std::size_t i = 0; i < err_after.size(); ++i) {
        if (err_after[i] > err_after[worst]) {
            worst = i;
        }
    }
    for (std::size_t i = 0; i < err_after.size(); ++i) {
        if (err_after[i] > err_before[i]) {
            ++worse;
        }
    }
    std::cout << "RefineModel sphere: mean " << mean_before << " -> " << mean_after << ", median "
              << median_before << " -> " << median_after << ", p90 "
              << quantile(err_before, 0.9) << " -> " << quantile(err_after, 0.9) << ", p99 "
              << quantile(err_before, 0.99) << " -> " << quantile(err_after, 0.99) << ", max "
              << max_before << " -> " << max_after << ", worse " << worse << ", moved "
              << result.moved_vertices << " of " << mesh.vertices.size() << std::endl;
    std::cout << "RefineModel worst vertex " << worst << ": error " << err_before[worst] << " -> "
              << err_after[worst] << " at direction " << mesh.vertices[worst].normalized().transpose()
              << std::endl;

    EXPECT_GT(result.scored_vertices, mesh.vertices.size() / 2);
    EXPECT_GT(result.moved_vertices, mesh.vertices.size() / 2);
    EXPECT_LT(mean_after, 0.7 * mean_before);
    EXPECT_LT(median_after, 0.6 * median_before);
    EXPECT_LE(max_after, max_before * 1.05);
}

TEST(RefineModel, PreservesConnectivity) {
    const Mesh start = perturb(make_icosphere(2));
    Mesh mesh = start;
    mesh.colours.assign(mesh.vertices.size() * 3, 7);
    mesh.confidence.assign(mesh.vertices.size(), 0.5F);
    const Mesh before = mesh;

    const std::vector<RefineView> views = make_views(8, 240, 340.0);
    RefineOptions options;
    options.iterations = 2;
    const RefineResult result = refine_mesh(mesh, views, options);
    ASSERT_TRUE(result.completed);

    EXPECT_EQ(mesh.faces, before.faces);
    EXPECT_EQ(mesh.vertices.size(), before.vertices.size());
    EXPECT_EQ(mesh.colours, before.colours);
    EXPECT_EQ(mesh.confidence, before.confidence);
    EXPECT_NE(mesh.vertices, before.vertices);
}

TEST(RefineModel, NoViewsThrows) {
    Mesh mesh = make_icosphere(1);
    EXPECT_THROW(refine_mesh(mesh, {}, RefineOptions{}), ValueError);

    // The task needs enabled cameras as well.
    Document document;
    Chunk* chunk = &document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk->id());
    chunk->model() = make_icosphere(1);
    Params params = make_params(builtin_registry().require("RefineModel"));
    EXPECT_THROW(run_task(builtin_registry(), document, "RefineModel", params), ValueError);
    EXPECT_EQ(chunk->model().vertices, make_icosphere(1).vertices);
}

TEST(RefineModel, TaskNeedsAModel) {
    Document document;
    Chunk* chunk = &document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk->id());
    Params params = make_params(builtin_registry().require("RefineModel"));
    EXPECT_THROW(run_task(builtin_registry(), document, "RefineModel", params), ValueError);
}

TEST(RefineModel, RejectsBadOptions) {
    const std::vector<RefineView> views = make_views(3, 120, 170.0);
    const Mesh start = make_icosphere(1);
    const auto run = [&](const RefineOptions& o) {
        Mesh mesh = start;
        refine_mesh(mesh, views, o);
    };
    RefineOptions bad;
    bad.iterations = 0;
    EXPECT_THROW(run(bad), ValueError);
    bad = RefineOptions{};
    bad.lambda = 1.5;
    EXPECT_THROW(run(bad), ValueError);
    bad = RefineOptions{};
    bad.min_visibility = 1;
    EXPECT_THROW(run(bad), ValueError);
    bad = RefineOptions{};
    bad.patch_half = 0;
    EXPECT_THROW(run(bad), ValueError);
}

TEST(RefineModel, ProgressAndCancel) {
    const Mesh start = perturb(make_icosphere(2));
    const std::vector<RefineView> views = make_views(6, 200, 290.0);

    // Progress is non-decreasing and ends at 1.
    {
        Mesh mesh = start;
        std::vector<double> reports;
        RefineOptions options;
        options.iterations = 2;
        const RefineResult result =
            refine_mesh(mesh, views, options, [&](double f) { reports.push_back(f); });
        ASSERT_TRUE(result.completed);
        ASSERT_FALSE(reports.empty());
        for (std::size_t i = 1; i < reports.size(); ++i) {
            EXPECT_GE(reports[i], reports[i - 1]);
        }
        EXPECT_DOUBLE_EQ(reports.back(), 1.0);
    }
    // Cancelling after the first report leaves the mesh exactly as it was.
    {
        Mesh mesh = start;
        bool requested = false;
        RefineOptions options;
        options.iterations = 4;
        const RefineResult result = refine_mesh(
            mesh, views, options, [&](double) { requested = true; }, [&]() { return requested; });
        EXPECT_FALSE(result.completed);
        EXPECT_EQ(mesh, start);
    }
    // Cancelled before it starts.
    {
        Mesh mesh = start;
        const RefineResult result = refine_mesh(mesh, views, RefineOptions{}, {}, [] { return true; });
        EXPECT_FALSE(result.completed);
        EXPECT_EQ(mesh, start);
    }
}

TEST(RefineModel, TexturelessSurfaceStaysPut) {
    const Mesh start = perturb(make_icosphere(2));
    const std::vector<RefineView> views = make_views(6, 200, 290.0, true);
    Mesh mesh = start;
    const RefineResult result = refine_mesh(mesh, views, RefineOptions{});
    ASSERT_TRUE(result.completed);
    EXPECT_EQ(result.moved_vertices, std::size_t{0});
    EXPECT_EQ(mesh, start);
}

TEST(RefineModel, ViewIsReducedToTheLongSideLimit) {
    Image image(200, 100, 3);
    for (int y = 0; y < 100; ++y) {
        for (int x = 0; x < 200; ++x) {
            for (int c = 0; c < 3; ++c) {
                image.at(x, y, c) = static_cast<std::uint8_t>(x);
            }
        }
    }
    const Calibration cal = Calibration::initial(CameraType::Frame, 200, 100, 150.0);
    const RefineView full = make_refine_view(image, cal, Eigen::Matrix3d::Identity(),
                                             Eigen::Vector3d(1, 2, 3), 4096, 7);
    EXPECT_EQ(full.gray.width(), 200);
    EXPECT_EQ(full.camera_id, 7);
    EXPECT_NEAR((full.centre + Eigen::Vector3d(1, 2, 3)).norm(), 0.0, 1e-12);

    const RefineView reduced = make_refine_view(image, cal, Eigen::Matrix3d::Identity(),
                                                Eigen::Vector3d::Zero(), 100);
    EXPECT_EQ(reduced.gray.width(), 100);
    EXPECT_EQ(reduced.gray.height(), 50);
    EXPECT_EQ(reduced.calibration.width, 100);
    EXPECT_NEAR(reduced.calibration.f, 75.0, 1e-9);
    // The ramp's mean over a 2x2 block of columns 2k, 2k+1.
    EXPECT_NEAR(static_cast<double>(reduced.gray.at(10, 5)), (20.5 / 255.0), 1e-4);

    EXPECT_THROW(make_refine_view(Image(), cal, Eigen::Matrix3d::Identity(),
                                  Eigen::Vector3d::Zero(), 100),
                 ValueError);
    EXPECT_THROW(make_refine_view(image, cal, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), 4),
                 ValueError);
    const Calibration other = Calibration::initial(CameraType::Frame, 100, 100, 150.0);
    EXPECT_THROW(make_refine_view(image, other, Eigen::Matrix3d::Identity(),
                                  Eigen::Vector3d::Zero(), 100),
                 ValueError);
}

TEST(RefineModel, PerfMediumQualityOnTwoThousandVertices) {
    const Mesh start = perturb(make_icosphere(4));  // 2562 vertices
    const std::vector<RefineView> views = make_views(8, 320, 460.0);
    Mesh mesh = start;
    const auto t0 = std::chrono::steady_clock::now();
    const RefineResult result = refine_mesh(mesh, views, RefineOptions{});
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ASSERT_TRUE(result.completed);
    std::cout << "RefineModel perf: " << mesh.vertices.size() << " vertices, " << seconds
              << " s" << std::endl;
    EXPECT_LT(mean_of(radial_errors(mesh)), mean_of(radial_errors(start)));
    if (test::perf_asserts_enabled()) {
        EXPECT_LT(seconds, 30.0);
    }
}

}  // namespace alphashape
