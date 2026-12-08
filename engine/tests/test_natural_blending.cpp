// test_natural_blending.cpp -- natural (multi-band) blending, Min/Max, supersampling,
// sharpening and hole filling in the texture baker.
//
// The scene is one flat square seen by two cameras, so the expected page is known
// in closed form: a "photograph" is rendered by intersecting each pixel ray with the
// plane and evaluating an analytic colour function there.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "common/algorithm/texture/bake.hpp"
#include "common/algorithm/texture/face_views.hpp"
#include "image/image.hpp"
#include "model/camera/calibration.hpp"
#include "model/mesh/mesh.hpp"

namespace alphashape {
namespace texturing {
namespace {

constexpr int kImg = 256;
constexpr double kFocal = 300.0;
constexpr double kUvLo = 0.05;
constexpr double kUvSpan = 0.9;

using Colour = std::array<double, 3>;
/// Colour of view `view` at plane point (x, y).
using Photo = std::function<Colour(int view, double x, double y)>;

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
    v.calibration = Calibration::initial(CameraType::Frame, kImg, kImg, kFocal);
    v.R = R;
    v.t = -R * eye;
    return v;
}

/// A [-1,1]^2 square in the z = 0 plane (two triangles split along x = y), uv-mapped
/// to the central 90% of the page, and two cameras at x = -1.2 and x = +1.2.
struct PlaneScene {
    Mesh mesh;
    std::vector<Image> images;
    std::vector<TexView> views;
    FaceViews fv;
};

PlaneScene make_scene(const Photo& photo) {
    PlaneScene s;
    s.mesh.vertices = {Eigen::Vector3d(-1, -1, 0), Eigen::Vector3d(1, -1, 0),
                       Eigen::Vector3d(1, 1, 0), Eigen::Vector3d(-1, 1, 0)};
    s.mesh.faces = {Eigen::Vector3i(0, 1, 2), Eigen::Vector3i(0, 2, 3)};
    s.mesh.uvs.clear();
    for (const Eigen::Vector3d& p : s.mesh.vertices) {
        s.mesh.uvs.emplace_back(static_cast<float>(kUvLo + kUvSpan * (p.x() + 1.0) / 2.0),
                                static_cast<float>(kUvLo + kUvSpan * (p.y() + 1.0) / 2.0));
    }
    s.mesh.uv_faces = s.mesh.faces;
    s.views.push_back(look_at(Eigen::Vector3d(-1.2, 0.0, 4.0), Eigen::Vector3d::Zero()));
    s.views.push_back(look_at(Eigen::Vector3d(1.2, 0.0, 4.0), Eigen::Vector3d::Zero()));
    s.images.assign(2, Image(kImg, kImg, 3));
    for (std::size_t vi = 0; vi < 2; ++vi) {
        const TexView& v = s.views[vi];
        const Eigen::Vector3d C = -v.R.transpose() * v.t;
        for (int y = 0; y < kImg; ++y) {
            for (int x = 0; x < kImg; ++x) {
                const Eigen::Vector3d d_cam((x + 0.5 - kImg * 0.5) / kFocal,
                                            (y + 0.5 - kImg * 0.5) / kFocal, 1.0);
                const Eigen::Vector3d d = v.R.transpose() * d_cam;
                const double t = -C.z() / d.z();
                const Eigen::Vector3d X = C + t * d;
                Colour col = {0.0, 0.0, 0.0};
                if (std::abs(X.x()) <= 1.0 && std::abs(X.y()) <= 1.0) {
                    col = photo(static_cast<int>(vi), X.x(), X.y());
                }
                for (int c = 0; c < 3; ++c) {
                    s.images[vi].at(x, y, c) = static_cast<std::uint8_t>(
                        std::lround(std::clamp(col[static_cast<std::size_t>(c)], 0.0, 255.0)));
                }
            }
        }
    }
    for (std::size_t vi = 0; vi < 2; ++vi) {
        s.views[vi].image = &s.images[vi];
    }
    s.fv.best = {0, 1};
    s.fv.visible = {{0, 1}, {0, 1}};
    return s;
}

BakeOptions plain(BlendingMode mode) {
    BakeOptions o;
    o.blending = mode;
    o.color_correction = false;
    return o;
}

/// Largest |difference| between neighbouring texels (channel 1) away from the
/// chart border: a chart seam shows up as a step here.
int max_neighbour_step(const Image& page) {
    const int lo = static_cast<int>(kUvLo * page.width()) + 4;
    const int hi = static_cast<int>((kUvLo + kUvSpan) * page.width()) - 4;
    int worst = 0;
    for (int j = lo; j < hi; ++j) {
        for (int i = lo; i < hi; ++i) {
            worst = std::max(worst, std::abs(static_cast<int>(page.at(i + 1, j, 1)) -
                                             static_cast<int>(page.at(i, j, 1))));
            worst = std::max(worst, std::abs(static_cast<int>(page.at(i, j + 1, 1)) -
                                             static_cast<int>(page.at(i, j, 1))));
        }
    }
    return worst;
}

/// World x of the centre of texel column i (same for y and rows j).
double texel_world(int i, int size) {
    return ((static_cast<double>(i) + 0.5) / static_cast<double>(size) - kUvLo) / kUvSpan * 2.0 - 1.0;
}

Photo exposure_mismatch() {
    return [](int view, double, double) {
        const double v = view == 0 ? 150.0 : 127.5;
        return Colour{v, v, v};
    };
}

}  // namespace

TEST(Texture, ModeParsing) {
    EXPECT_EQ(parse_blending_mode("natural"), BlendingMode::Natural);
    EXPECT_EQ(parse_blending_mode("min"), BlendingMode::Min);
    EXPECT_EQ(parse_blending_mode("max"), BlendingMode::Max);
    for (const BlendingMode m : {BlendingMode::Mosaic, BlendingMode::Average, BlendingMode::Disabled,
                                 BlendingMode::Natural, BlendingMode::Min, BlendingMode::Max}) {
        EXPECT_EQ(parse_blending_mode(to_string(m)), m);
    }
    EXPECT_EQ(to_string(BlendingMode::Natural), "natural");
}

TEST(Texture, NaturalSeamMetric) {
    const PlaneScene s = make_scene(exposure_mismatch());
    const Image mosaic = bake_texture(s.mesh, s.views, s.fv, 128, plain(BlendingMode::Mosaic));
    const Image natural = bake_texture(s.mesh, s.views, s.fv, 128, plain(BlendingMode::Natural));
    EXPECT_GE(max_neighbour_step(mosaic), 12);
    EXPECT_LE(max_neighbour_step(natural), 2);
}

TEST(Texture, NaturalBeatsMosaicOnSeams) {
    const PlaneScene s = make_scene(exposure_mismatch());
    const Image mosaic = bake_texture(s.mesh, s.views, s.fv, 128, plain(BlendingMode::Mosaic));
    const Image natural = bake_texture(s.mesh, s.views, s.fv, 128, plain(BlendingMode::Natural));
    EXPECT_LT(max_neighbour_step(natural), max_neighbour_step(mosaic));
    // Natural stays between the two exposures everywhere it is coloured.
    for (int j = 20; j < 108; j += 7) {
        for (int i = 20; i < 108; i += 7) {
            const int v = natural.at(i, j, 1);
            EXPECT_GE(v, 126);
            EXPECT_LE(v, 151);
        }
    }
}

TEST(Texture, NaturalPsnr) {
    const auto field = [](double x, double y, int c) {
        return 128.0 + 50.0 * std::sin(3.0 * x + 1.0 + 0.5 * c) * std::cos(2.0 * y - 0.3 * c);
    };
    const PlaneScene s = make_scene([&](int, double x, double y) {
        return Colour{field(x, y, 0), field(x, y, 1), field(x, y, 2)};
    });
    const int size = 128;
    const Image page = bake_texture(s.mesh, s.views, s.fv, size, plain(BlendingMode::Natural));
    double sse = 0.0;
    int count = 0;
    for (int j = 12; j < size - 12; ++j) {
        for (int i = 12; i < size - 12; ++i) {
            for (int c = 0; c < 3; ++c) {
                const double truth = field(texel_world(i, size), texel_world(j, size), c);
                const double d = static_cast<double>(page.at(i, j, c)) - truth;
                sse += d * d;
                ++count;
            }
        }
    }
    const double mse = std::max(sse / static_cast<double>(count), 1e-9);
    const double psnr = 10.0 * std::log10(255.0 * 255.0 / mse);
    EXPECT_GE(psnr, 34.0);
}

TEST(Texture, MinMaxPerChannel) {
    const PlaneScene s = make_scene([](int view, double, double) {
        return view == 0 ? Colour{200.0, 50.0, 120.0} : Colour{100.0, 150.0, 120.0};
    });
    const Image lo = bake_texture(s.mesh, s.views, s.fv, 128, plain(BlendingMode::Min));
    const Image hi = bake_texture(s.mesh, s.views, s.fv, 128, plain(BlendingMode::Max));
    const std::array<int, 3> want_lo = {100, 50, 120};
    const std::array<int, 3> want_hi = {200, 150, 120};
    for (int c = 0; c < 3; ++c) {
        EXPECT_NEAR(lo.at(64, 64, c), want_lo[static_cast<std::size_t>(c)], 1.0);
        EXPECT_NEAR(hi.at(64, 64, c), want_hi[static_cast<std::size_t>(c)], 1.0);
        EXPECT_NEAR(lo.at(40, 90, c), want_lo[static_cast<std::size_t>(c)], 1.0);
        EXPECT_NEAR(hi.at(90, 40, c), want_hi[static_cast<std::size_t>(c)], 1.0);
    }
}

TEST(Texture, AntiAliasingHalvesEdgeAliasing) {
    // Vertical stripes about 4 source pixels wide seen at ~5 source pixels per texel:
    // a single bilinear tap aliases, 2x2 supersampling averages the stripes out.
    const double period = 4.0 / 75.0;
    const PlaneScene s = make_scene([&](int, double x, double) {
        const double phase = x / period - std::floor(x / period);
        const double v = phase < 0.5 ? 255.0 : 0.0;
        return Colour{v, v, v};
    });
    const int size = 32;
    BakeOptions off = plain(BlendingMode::Mosaic);
    BakeOptions on = off;
    on.anti_aliasing = true;
    const Image a = bake_texture(s.mesh, s.views, s.fv, size, off);
    const Image b = bake_texture(s.mesh, s.views, s.fv, size, on);
    double dev_off = 0.0;
    double dev_on = 0.0;
    int count = 0;
    for (int j = 5; j < size - 5; ++j) {
        for (int i = 5; i < size - 5; ++i) {
            dev_off += std::abs(static_cast<double>(a.at(i, j, 1)) - 127.5);
            dev_on += std::abs(static_cast<double>(b.at(i, j, 1)) - 127.5);
            ++count;
        }
    }
    dev_off /= count;
    dev_on /= count;
    EXPECT_GT(dev_off, 40.0);
    EXPECT_LT(dev_on, 0.75 * dev_off);
}

TEST(Texture, AntiAliasingOffIsTheDefault) {
    const PlaneScene s = make_scene(exposure_mismatch());
    BakeOptions a;
    a.blending = BlendingMode::Mosaic;
    BakeOptions b = a;
    b.anti_aliasing = false;
    b.sharpening = 0.0F;
    const Image pa = bake_texture(s.mesh, s.views, s.fv, 64, a);
    const Image pb = bake_texture(s.mesh, s.views, s.fv, 64, b);
    EXPECT_EQ(pa.size_bytes(), pb.size_bytes());
    EXPECT_TRUE(std::equal(pa.data(), pa.data() + pa.size_bytes(), pb.data()));
    EXPECT_FALSE(BakeOptions{}.anti_aliasing);
    EXPECT_EQ(BakeOptions{}.sharpening, 0.0F);
}

TEST(Texture, SharpenIncreasesAcutance) {
    // A soft vertical edge (100 -> 140, about one source pixel wide).
    const PlaneScene s = make_scene([](int, double x, double) {
        const double v = 120.0 + 20.0 * std::erf(x * 75.0 / std::sqrt(2.0));
        return Colour{v, v, v};
    });
    const int size = 128;
    BakeOptions soft = plain(BlendingMode::Mosaic);
    BakeOptions sharp = soft;
    sharp.sharpening = 1.0F;
    const Image a = bake_texture(s.mesh, s.views, s.fv, size, soft);
    const Image b = bake_texture(s.mesh, s.views, s.fv, size, sharp);
    // Acutance: the sum of squared steps between neighbouring texels across the
    // edge. A sigma-1 unsharp mask at amount 0.5 cannot raise the single largest
    // step by 15% on an edge this wide without overshooting; it raises the
    // edge's summed squared gradient instead (measured about 15% on this scene,
    // checked here at 10% so sub-pixel phase changes do not make it flaky).
    const int row = 64;
    double acut_a = 0.0;
    double acut_b = 0.0;
    int lo = 255;
    int hi = 0;
    for (int i = 14; i < size - 14; ++i) {
        const double da = static_cast<double>(a.at(i + 1, row, 1)) - static_cast<double>(a.at(i, row, 1));
        const double db = static_cast<double>(b.at(i + 1, row, 1)) - static_cast<double>(b.at(i, row, 1));
        acut_a += da * da;
        acut_b += db * db;
        lo = std::min(lo, static_cast<int>(b.at(i, row, 1)));
        hi = std::max(hi, static_cast<int>(b.at(i, row, 1)));
    }
    ASSERT_GT(acut_a, 0.0);
    EXPECT_GE(acut_b, 1.10 * acut_a);
    // No halo beyond 3 grey levels outside the 100..140 edge.
    EXPECT_GE(lo, 100 - 3);
    EXPECT_LE(hi, 140 + 3);
}

TEST(Texture, SharpeningRangeIsChecked) {
    const PlaneScene s = make_scene(exposure_mismatch());
    BakeOptions bad = plain(BlendingMode::Mosaic);
    bad.sharpening = 1.5F;
    EXPECT_ANY_THROW(bake_texture(s.mesh, s.views, s.fv, 64, bad));
}

TEST(Texture, FillHolesClosesGap) {
    PlaneScene s = make_scene([](int, double, double) { return Colour{150.0, 150.0, 150.0}; });
    s.fv.best[1] = -1;  // the upper-left triangle has no view: a hole
    s.fv.visible[1].clear();
    BakeOptions on = plain(BlendingMode::Mosaic);
    on.fill_holes = true;
    const Image page = bake_texture(s.mesh, s.views, s.fv, 128, on);
    EXPECT_NEAR(page.at(30, 100, 1), 150, 3);
    EXPECT_NEAR(page.at(10, 120, 1), 150, 3);
}

TEST(Texture, FillHolesOffLeavesGutterOnly) {
    PlaneScene s = make_scene([](int, double, double) { return Colour{150.0, 150.0, 150.0}; });
    s.fv.best[1] = -1;
    s.fv.visible[1].clear();
    BakeOptions off = plain(BlendingMode::Mosaic);
    off.fill_holes = false;
    const Image page = bake_texture(s.mesh, s.views, s.fv, 128, off);
    EXPECT_EQ(page.at(30, 100, 1), 0);   // inside the uncovered triangle
    EXPECT_GT(page.at(64, 5, 1), 50);  // gutter grown from the covered triangle (edge texels blend the photo border)
    EXPECT_NEAR(page.at(100, 30, 1), 150, 3);  // covered interior
}

}  // namespace texturing
}  // namespace alphashape
