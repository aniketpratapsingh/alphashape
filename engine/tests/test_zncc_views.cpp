// test_zncc_views.cpp -- photoconsistency (ZNCC) view selection.
//
// The scene is a flat, textured square seen by synthetic look-at cameras. Each
// photograph is rendered by intersecting the pixel rays with the plane, so the
// views agree exactly except where a test corrupts one on purpose.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "common/algorithm/texture/face_views.hpp"
#include "common/algorithm/texture/zncc_views.hpp"
#include "image/image.hpp"

#if defined(ALPHASHAPE_HAVE_OPENMP)
#include <omp.h>
#endif

namespace alphashape {
namespace texturing {
namespace {

constexpr int kW = 320;
constexpr int kH = 240;
constexpr double kF = 400.0;

TexView look_at(const Eigen::Vector3d& eye, const Eigen::Vector3d& target) {
    const Eigen::Vector3d fwd = (target - eye).normalized();
    const Eigen::Vector3d right = Eigen::Vector3d(0.0, 1.0, 0.0).cross(fwd).normalized();
    const Eigen::Vector3d down = fwd.cross(right).normalized();
    Eigen::Matrix3d R;
    R.row(0) = right.transpose();
    R.row(1) = down.transpose();
    R.row(2) = fwd.transpose();
    TexView v;
    v.camera_id = 0;
    v.calibration = Calibration::initial(CameraType::Frame, kW, kH, kF);
    v.R = R;
    v.t = -R * eye;
    return v;
}

/// Ground-truth texture of the plane z = 0.
double pattern(double x, double y) {
    return 128.0 + 55.0 * std::sin(7.0 * x + 0.3) * std::cos(5.0 * y) +
           40.0 * std::sin(3.0 * x + 4.0 * y + 1.0);
}

/// Render the plane as seen by `view`. When `invert_left` is set, every pixel
/// whose plane point has x < 0 shows the inverted pattern (a stand-in for an
/// occluder that the mesh knows nothing about).
Image render(const TexView& view, bool invert_left) {
    Image img(kW, kH, 1);
    const Eigen::Vector3d centre = -(view.R.transpose() * view.t);
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            const Eigen::Vector3d ray = view.R.transpose() *
                view.calibration.unproject(Eigen::Vector2d(x + 0.5, y + 0.5));
            double g = 128.0;
            if (std::abs(ray.z()) > 1e-9) {
                const double s = -centre.z() / ray.z();
                const Eigen::Vector3d p = centre + s * ray;
                if (s > 0.0 && std::abs(p.x()) <= 1.0 && std::abs(p.y()) <= 1.0) {
                    g = pattern(p.x(), p.y());
                    if (invert_left && p.x() < 0.0) {
                        g = 255.0 - g;
                    }
                }
            }
            img.at(x, y, 0) = static_cast<std::uint8_t>(std::min(255.0, std::max(0.0, g)));
        }
    }
    return img;
}

/// The square [-1, 1]^2 at z = 0, n x n quads, faces wound towards +z.
Mesh make_plane(int n) {
    Mesh m;
    for (int j = 0; j <= n; ++j) {
        for (int i = 0; i <= n; ++i) {
            m.vertices.push_back(Eigen::Vector3d(-1.0 + 2.0 * i / n, -1.0 + 2.0 * j / n, 0.0));
        }
    }
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const int a = j * (n + 1) + i;
            const int b = a + 1;
            const int c = b + (n + 1);
            const int d = a + (n + 1);
            m.faces.push_back(Eigen::Vector3i(a, b, c));
            m.faces.push_back(Eigen::Vector3i(a, c, d));
        }
    }
    return m;
}

Eigen::Vector3d centroid_of(const Mesh& m, std::size_t f) {
    return (m.vertices[static_cast<std::size_t>(m.faces[f][0])] +
            m.vertices[static_cast<std::size_t>(m.faces[f][1])] +
            m.vertices[static_cast<std::size_t>(m.faces[f][2])]) / 3.0;
}

struct Scene {
    Mesh mesh = make_plane(4);
    std::vector<Image> images;
    std::vector<TexView> views;
};

/// Three cameras; view 2 is the nearest (largest projected area) and is the
/// one that carries the corruption when `corrupt_view2` is set.
Scene make_scene(bool corrupt_view2) {
    Scene s;
    s.views.push_back(look_at(Eigen::Vector3d(0.6, 0.0, 5.0), Eigen::Vector3d::Zero()));
    s.views.push_back(look_at(Eigen::Vector3d(-0.6, 0.3, 5.0), Eigen::Vector3d::Zero()));
    s.views.push_back(look_at(Eigen::Vector3d(0.0, 0.2, 4.0), Eigen::Vector3d::Zero()));
    s.images.push_back(render(s.views[0], false));
    s.images.push_back(render(s.views[1], false));
    s.images.push_back(render(s.views[2], corrupt_view2));
    for (std::size_t i = 0; i < s.views.size(); ++i) {
        s.views[i].camera_id = static_cast<std::int32_t>(i);
        s.views[i].image = &s.images[i];
    }
    return s;
}

FaceViewOptions no_smoothing() {
    FaceViewOptions o;
    o.smoothing_passes = 0;
    return o;
}

}  // namespace

TEST(ZnccViews, ZnccOfBasics) {
    const double a[5] = {10, 50, 20, 90, 40};
    double neg[5];
    double scaled[5];
    for (int i = 0; i < 5; ++i) {
        neg[i] = 255.0 - a[i];
        scaled[i] = 2.0 * a[i] + 7.0;
    }
    double z = 0.0;
    ASSERT_TRUE(zncc_of(a, a, 5, &z));
    EXPECT_NEAR(z, 1.0, 1e-12);
    ASSERT_TRUE(zncc_of(a, scaled, 5, &z));
    EXPECT_NEAR(z, 1.0, 1e-12);
    ASSERT_TRUE(zncc_of(a, neg, 5, &z));
    EXPECT_NEAR(z, -1.0, 1e-12);
    const double flat[5] = {7, 7, 7, 7, 7};
    EXPECT_FALSE(zncc_of(a, flat, 5, &z));
    EXPECT_FALSE(zncc_of(a, a, 2, &z));
}

TEST(ZnccViews, RejectsBadOptions) {
    Scene s = make_scene(false);
    ZnccOptions o;
    o.grid = 1;
    EXPECT_THROW(make_zncc_refiner(s.mesh, s.views, o), alphashape::ValueError);
    o = ZnccOptions{};
    o.min_zncc = 1.5;
    EXPECT_THROW(make_zncc_refiner(s.mesh, s.views, o), alphashape::ValueError);
}

TEST(ZnccViews, PicksConsistentView) {
    const Scene s = make_scene(true);
    const FaceViews plain = select_face_views(s.mesh, s.views, no_smoothing());
    const FaceViews zncc = select_face_views(s.mesh, s.views, no_smoothing(),
                                             make_zncc_refiner(s.mesh, s.views, ZnccOptions{}));
    int left = 0;
    int plain_on_corrupt = 0;
    int zncc_off_corrupt = 0;
    for (std::size_t f = 0; f < s.mesh.faces.size(); ++f) {
        if (centroid_of(s.mesh, f).x() < -0.05) {
            ++left;
            plain_on_corrupt += plain.best[f] == 2 ? 1 : 0;
            zncc_off_corrupt += (zncc.best[f] >= 0 && zncc.best[f] != 2) ? 1 : 0;
        }
    }
    ASSERT_GT(left, 0);
    // The nearest camera wins on area alone, which is what the corruption exploits.
    EXPECT_EQ(plain_on_corrupt, left);
    EXPECT_GE(zncc_off_corrupt, static_cast<int>(std::ceil(0.95 * left)));
}

TEST(ZnccViews, ConsistentSceneKeepsEveryFace) {
    const Scene s = make_scene(false);
    const FaceViews zncc = select_face_views(s.mesh, s.views, no_smoothing(),
                                             make_zncc_refiner(s.mesh, s.views, ZnccOptions{}));
    for (std::size_t f = 0; f < s.mesh.faces.size(); ++f) {
        EXPECT_GE(zncc.best[f], 0) << "face " << f;
        EXPECT_GE(zncc.visible[f].size(), 2U) << "face " << f;
    }
}

TEST(ZnccViews, NoReferenceFallback) {
    Scene s = make_scene(false);
    s.views.resize(1);
    s.images.resize(1);
    s.views[0].image = &s.images[0];
    const FaceViews plain = select_face_views(s.mesh, s.views, no_smoothing());
    const FaceViews zncc = select_face_views(s.mesh, s.views, no_smoothing(),
                                             make_zncc_refiner(s.mesh, s.views, ZnccOptions{}));
    EXPECT_EQ(plain.best, zncc.best);
    EXPECT_EQ(plain.visible, zncc.visible);
}

TEST(ZnccViews, Deterministic) {
    const Scene s = make_scene(true);
    const FaceViewOptions opts;
    const FaceViews a = select_face_views(s.mesh, s.views, opts,
                                          make_zncc_refiner(s.mesh, s.views, ZnccOptions{}));
#if defined(ALPHASHAPE_HAVE_OPENMP)
    omp_set_num_threads(1);
#endif
    const FaceViews b = select_face_views(s.mesh, s.views, opts,
                                          make_zncc_refiner(s.mesh, s.views, ZnccOptions{}));
    EXPECT_EQ(a.best, b.best);
    EXPECT_EQ(a.visible, b.visible);
}

TEST(ZnccViews, EmptyRefinerMatchesPlainSelection) {
    const Scene s = make_scene(true);
    const FaceViewOptions opts;
    const FaceViews plain = select_face_views(s.mesh, s.views, opts);
    const FaceViews hooked = select_face_views(s.mesh, s.views, opts, CandidateRefiner{});
    EXPECT_EQ(plain.best, hooked.best);
    EXPECT_EQ(plain.visible, hooked.visible);
}

}  // namespace texturing
}  // namespace alphashape
