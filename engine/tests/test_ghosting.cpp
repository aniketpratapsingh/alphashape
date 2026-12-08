// test_ghosting.cpp -- ghost removal and the out-of-focus filter in the texture baker.
//
// The scene is one flat square seen by several cameras; a "photograph" is rendered
// by intersecting each pixel ray with the plane and evaluating an analytic colour
// function there, so the expected page is known in closed form.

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

#include "base/utils/error.hpp"
#include "common/algorithm/texture/bake.hpp"
#include "common/algorithm/texture/face_views.hpp"
#include "common/algorithm/texture/focus_filter.hpp"
#include "common/algorithm/texture/ghosting.hpp"
#include "image/image.hpp"
#include "model/camera/calibration.hpp"
#include "model/mesh/mesh.hpp"

namespace alphashape {
namespace texturing {
namespace {

constexpr double kUvLo = 0.05;
constexpr double kUvSpan = 0.9;
constexpr int kPage = 256;

using Colour = std::array<double, 3>;
using Photo = std::function<Colour(int view, double x, double y)>;

TexView look_at(const Eigen::Vector3d& eye, int size, double focal) {
    const Eigen::Vector3d fwd = (Eigen::Vector3d::Zero() - eye).normalized();
    const Eigen::Vector3d right = Eigen::Vector3d(0.0, 1.0, 0.0).cross(fwd).normalized();
    const Eigen::Vector3d down = fwd.cross(right).normalized();
    Eigen::Matrix3d R;
    R.row(0) = right.transpose();
    R.row(1) = down.transpose();
    R.row(2) = fwd.transpose();
    TexView v;
    v.camera_id = 0;
    v.calibration = Calibration::initial(CameraType::Frame, size, size, focal);
    v.R = R;
    v.t = -R * eye;
    return v;
}

std::uint8_t to_u8(double v) {
    return static_cast<std::uint8_t>(std::lround(std::clamp(v, 0.0, 255.0)));
}

/// A [-1,1]^2 square in z = 0 uv-mapped to the central 90% of the page, seen by
/// `cameras` cameras spread along x at height z = 4. The photographs cover the
/// whole infinite plane, so every pixel of every photograph shows texture.
struct Scene {
    Mesh mesh;
    std::vector<Image> images;
    std::vector<TexView> views;
    int size = 0;
    double focal = 0.0;
};

Scene make_scene(int cameras, int size, double focal, const Photo& photo) {
    Scene s;
    s.size = size;
    s.focal = focal;
    s.mesh.vertices = {Eigen::Vector3d(-1, -1, 0), Eigen::Vector3d(1, -1, 0),
                       Eigen::Vector3d(1, 1, 0), Eigen::Vector3d(-1, 1, 0)};
    s.mesh.faces = {Eigen::Vector3i(0, 1, 2), Eigen::Vector3i(0, 2, 3)};
    for (const Eigen::Vector3d& p : s.mesh.vertices) {
        s.mesh.uvs.emplace_back(static_cast<float>(kUvLo + kUvSpan * (p.x() + 1.0) / 2.0),
                                static_cast<float>(kUvLo + kUvSpan * (p.y() + 1.0) / 2.0));
    }
    s.mesh.uv_faces = s.mesh.faces;
    for (int k = 0; k < cameras; ++k) {
        const double x = cameras == 1 ? 0.0 : -1.2 + 2.4 * k / static_cast<double>(cameras - 1);
        s.views.push_back(look_at(Eigen::Vector3d(x, 0.0, 4.0), size, focal));
    }
    s.images.assign(static_cast<std::size_t>(cameras), Image(size, size, 3));
    for (std::size_t vi = 0; vi < s.views.size(); ++vi) {
        const TexView& v = s.views[vi];
        const Eigen::Vector3d C = -v.R.transpose() * v.t;
        for (int y = 0; y < size; ++y) {
            for (int x = 0; x < size; ++x) {
                const Eigen::Vector3d d_cam((x + 0.5 - size * 0.5) / focal,
                                            (y + 0.5 - size * 0.5) / focal, 1.0);
                const Eigen::Vector3d d = v.R.transpose() * d_cam;
                const double t = -C.z() / d.z();
                const Eigen::Vector3d X = C + t * d;
                const Colour col = photo(static_cast<int>(vi), X.x(), X.y());
                for (int c = 0; c < 3; ++c) {
                    s.images[vi].at(x, y, c) = to_u8(col[static_cast<std::size_t>(c)]);
                }
            }
        }
    }
    for (std::size_t vi = 0; vi < s.views.size(); ++vi) {
        s.views[vi].image = &s.images[vi];
    }
    return s;
}

FaceViews faces_with(const std::vector<int>& order) {
    FaceViews fv;
    fv.best = {order.front(), order.front()};
    fv.visible = {order, order};
    return fv;
}

BakeOptions plain(BlendingMode mode) {
    BakeOptions o;
    o.blending = mode;
    o.color_correction = false;
    o.fill_holes = false;
    o.dilation_px = 0;
    return o;
}

/// World coordinate of the centre of texel index i (columns and rows alike).
double texel_world(int i) {
    return ((static_cast<double>(i) + 0.5) / static_cast<double>(kPage) - kUvLo) / kUvSpan * 2.0 -
           1.0;
}

constexpr int kLo = static_cast<int>(kUvLo * kPage) + 3;
constexpr int kHi = static_cast<int>((kUvLo + kUvSpan) * kPage) - 3;

double background(double x, double y, int ch) {
    const double c = static_cast<double>(ch);
    return 110.0 + 35.0 * std::sin(2.3 * x + 0.7 * c) * std::cos(1.9 * y - 0.5 * c);
}

// The moving object: a bright disc painted into ONE photograph only.
constexpr double kBlobX = 0.3;
constexpr double kBlobY = 0.1;
constexpr double kBlobR = 0.3;
constexpr int kGhostView = 2;
constexpr int kCameras = 5;

bool in_blob(double x, double y) {
    return std::hypot(x - kBlobX, y - kBlobY) <= kBlobR;
}

Scene ghost_scene() {
    return make_scene(kCameras, 256, 300.0, [](int view, double x, double y) {
        Colour c{background(x, y, 0), background(x, y, 1), background(x, y, 2)};
        if (view == kGhostView && in_blob(x, y)) {
            for (double& v : c) {
                v += 120.0;
            }
        }
        return c;
    });
}

int max_channel_diff(const Image& a, const Image& b, int i, int j) {
    int worst = 0;
    for (int c = 0; c < 3; ++c) {
        worst = std::max(worst, std::abs(static_cast<int>(a.at(i, j, c)) -
                                         static_cast<int>(b.at(i, j, c))));
    }
    return worst;
}

}  // namespace

TEST(Ghosting, FlagsTheOutlierAndOnlyTheOutlier) {
    std::vector<ColourSample> fine = {{100, 110, 120}, {102, 108, 121}, {99, 111, 119},
                                      {101, 109, 120}, {220, 230, 240}};
    const std::vector<std::uint8_t> flags = ghost_flags(fine, {});
    ASSERT_EQ(flags.size(), 5U);
    EXPECT_EQ(flags[4], 1);
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(flags[i], 0) << i;
    }
}

TEST(Ghosting, CoarseScaleCatchesWhatTheFineScaleMisses) {
    // The fine sample of the odd view happens to match; its coarse sample does not.
    std::vector<ColourSample> fine = {{100, 100, 100}, {100, 100, 100}, {100, 100, 100},
                                      {100, 100, 100}};
    std::vector<ColourSample> coarse = fine;
    coarse[3] = {200, 200, 200};
    EXPECT_EQ(ghost_flags(fine, {})[3], 0);
    EXPECT_EQ(ghost_flags(fine, coarse)[3], 1);
}

TEST(Ghosting, NoConsensusFlagsNothing) {
    // Fewer than min_views samples: nothing to compare against.
    EXPECT_EQ(ghost_flags({{0, 0, 0}, {255, 255, 255}}, {}),
              (std::vector<std::uint8_t>{0, 0}));
    // Every sample disagrees: the decision is dropped rather than losing all data.
    // The median (127.5) is far from all four samples.
    const std::vector<std::uint8_t> flags = ghost_flags(
        {{0, 0, 0}, {0, 0, 0}, {255, 255, 255}, {255, 255, 255}}, {}, GhostOptions{0.25F, 4, 3});
    ASSERT_EQ(flags.size(), 4U);
    for (std::uint8_t f : flags) {
        EXPECT_EQ(f, 0);
    }
}

TEST(Ghosting, GhostingKeepsStaticPixels) {
    // Static content with sensor-noise-sized differences must never be flagged.
    std::uint32_t state = 12345U;
    const auto next = [&state]() {
        state = state * 1664525U + 1013904223U;
        return static_cast<double>((state >> 8) & 0xFFFFU) / 65535.0;
    };
    int flagged = 0;
    int total = 0;
    for (int trial = 0; trial < 2000; ++trial) {
        const int n = 3 + trial % 5;
        const double base = 40.0 + 150.0 * next();
        std::vector<ColourSample> fine(static_cast<std::size_t>(n));
        for (ColourSample& s : fine) {
            for (double& v : s) {
                v = base + 12.0 * (next() - 0.5);
            }
        }
        for (std::uint8_t f : ghost_flags(fine, fine)) {
            flagged += f;
            ++total;
        }
    }
    EXPECT_EQ(flagged, 0) << flagged << " of " << total;
}

TEST(Ghosting, BoxDownsampleAveragesBlocks) {
    Image img(5, 3, 1);
    for (int y = 0; y < 3; ++y) {
        for (int x = 0; x < 5; ++x) {
            img.at(x, y, 0) = static_cast<std::uint8_t>(x < 4 ? 10 : 90);
        }
    }
    const Image small = box_downsample(img, 2);
    ASSERT_EQ(small.width(), 3);
    ASSERT_EQ(small.height(), 2);
    EXPECT_EQ(small.at(0, 0, 0), 10);
    EXPECT_EQ(small.at(2, 0, 0), 90);
    EXPECT_EQ(box_downsample(img, 1).width(), 5);
}

TEST(Texture, GhostingFilterRemovesMovingObject) {
    Scene s = ghost_scene();
    // The ghost view is the best view; the others see the same plane unspoiled.
    const FaceViews all = faces_with({kGhostView, 0, 1, 3, 4});
    const FaceViews clean = faces_with({0});

    const Image truth = bake_texture(s.mesh, s.views, clean, kPage, plain(BlendingMode::Mosaic));
    const Image off = bake_texture(s.mesh, s.views, all, kPage, plain(BlendingMode::Mosaic));
    BakeOptions on_options = plain(BlendingMode::Mosaic);
    on_options.remove_ghosts = true;
    on_options.ghost_threshold = 0.2F;
    const Image on = bake_texture(s.mesh, s.views, all, kPage, on_options);

    int ghost_texels = 0;
    int ghost_left = 0;
    int static_texels = 0;
    int static_lost = 0;
    for (int j = kLo; j < kHi; ++j) {
        for (int i = kLo; i < kHi; ++i) {
            if (max_channel_diff(off, truth, i, j) > 60) {
                ++ghost_texels;
                if (max_channel_diff(on, truth, i, j) > 60) {
                    ++ghost_left;
                }
            } else if (max_channel_diff(off, truth, i, j) <= 12) {
                ++static_texels;
                if (max_channel_diff(on, truth, i, j) > 12) {
                    ++static_lost;
                }
            }
        }
    }
    ASSERT_GT(ghost_texels, 500);
    ASSERT_GT(static_texels, 20000);
    EXPECT_LE(ghost_left, ghost_texels / 10) << ghost_left << " of " << ghost_texels;
    EXPECT_LE(static_lost, static_texels / 50) << static_lost << " of " << static_texels;
}

TEST(Texture, GhostingAverageModeDropsTheGhostFromTheMean) {
    Scene s = ghost_scene();
    const FaceViews all = faces_with({kGhostView, 0, 1, 3, 4});
    const Image truth =
        bake_texture(s.mesh, s.views, faces_with({0}), kPage, plain(BlendingMode::Mosaic));
    const Image off = bake_texture(s.mesh, s.views, all, kPage, plain(BlendingMode::Average));
    BakeOptions on_options = plain(BlendingMode::Average);
    on_options.remove_ghosts = true;
    on_options.ghost_threshold = 0.2F;
    const Image on = bake_texture(s.mesh, s.views, all, kPage, on_options);

    double err_off = 0.0;
    double err_on = 0.0;
    int count = 0;
    for (int j = kLo; j < kHi; ++j) {
        for (int i = kLo; i < kHi; ++i) {
            if (in_blob(texel_world(i), texel_world(j)) &&
                std::hypot(texel_world(i) - kBlobX, texel_world(j) - kBlobY) < kBlobR - 0.08) {
                err_off += max_channel_diff(off, truth, i, j);
                err_on += max_channel_diff(on, truth, i, j);
                ++count;
            }
        }
    }
    ASSERT_GT(count, 300);
    EXPECT_GT(err_off / count, 15.0);
    EXPECT_LT(err_on / count, 0.25 * err_off / count);
}

TEST(Texture, GhostingNaturalModeDropsTheGhost) {
    Scene s = ghost_scene();
    const FaceViews all = faces_with({kGhostView, 0, 1, 3, 4});
    const Image truth =
        bake_texture(s.mesh, s.views, faces_with({0}), kPage, plain(BlendingMode::Mosaic));
    const Image off = bake_texture(s.mesh, s.views, all, kPage, plain(BlendingMode::Natural));
    BakeOptions on_options = plain(BlendingMode::Natural);
    on_options.remove_ghosts = true;
    on_options.ghost_threshold = 0.2F;
    const Image on = bake_texture(s.mesh, s.views, all, kPage, on_options);

    double err_off = 0.0;
    double err_on = 0.0;
    int count = 0;
    for (int j = kLo; j < kHi; ++j) {
        for (int i = kLo; i < kHi; ++i) {
            if (std::hypot(texel_world(i) - kBlobX, texel_world(j) - kBlobY) < kBlobR - 0.08) {
                err_off += max_channel_diff(off, truth, i, j);
                err_on += max_channel_diff(on, truth, i, j);
                ++count;
            }
        }
    }
    ASSERT_GT(count, 300);
    EXPECT_LT(err_on / count, 0.5 * err_off / count);
}

TEST(Texture, GhostingOffIsByteIdentical) {
    Scene s = ghost_scene();
    const FaceViews all = faces_with({kGhostView, 0, 1, 3, 4});
    for (BlendingMode mode : {BlendingMode::Mosaic, BlendingMode::Average, BlendingMode::Natural}) {
        const BakeOptions defaults = plain(mode);
        BakeOptions explicit_off = defaults;
        explicit_off.remove_ghosts = false;
        explicit_off.out_of_focus_filter = false;
        explicit_off.ghost_threshold = 0.1F;  // ignored while the flag is off
        const Image a = bake_texture(s.mesh, s.views, all, kPage, defaults);
        const Image b = bake_texture(s.mesh, s.views, all, kPage, explicit_off);
        ASSERT_EQ(a.size_bytes(), b.size_bytes());
        EXPECT_EQ(std::vector<std::uint8_t>(a.data(), a.data() + a.size_bytes()),
                  std::vector<std::uint8_t>(b.data(), b.data() + b.size_bytes()))
            << to_string(mode);
    }
}

TEST(Texture, GhostThresholdIsValidated) {
    Scene s = ghost_scene();
    BakeOptions bad = plain(BlendingMode::Mosaic);
    bad.ghost_threshold = 0.0F;
    EXPECT_THROW(bake_texture(s.mesh, s.views, faces_with({0}), kPage, bad), ValueError);
    bad.ghost_threshold = 1.5F;
    EXPECT_THROW(bake_texture(s.mesh, s.views, faces_with({0}), kPage, bad), ValueError);
}

// ---------------------------------------------------------------------------
// Out-of-focus filter.
// ---------------------------------------------------------------------------
namespace {

double hash01(int a, int b) {
    std::uint32_t h = static_cast<std::uint32_t>(a + 5000) * 374761393U +
                      static_cast<std::uint32_t>(b + 5000) * 668265263U;
    h = (h ^ (h >> 13)) * 1274126177U;
    h ^= h >> 16;
    return static_cast<double>(h & 0xFFFFU) / 65535.0;
}

/// Value noise on a lattice of `cell` world units, in [0, 1]: broadband texture
/// at a few pixels per feature, which a sharp photograph carries and a blurred
/// one loses.
double value_noise(double x, double y, double cell) {
    const double gx = x / cell;
    const double gy = y / cell;
    const int ix = static_cast<int>(std::floor(gx));
    const int iy = static_cast<int>(std::floor(gy));
    double fx = gx - ix;
    double fy = gy - iy;
    fx = fx * fx * (3.0 - 2.0 * fx);
    fy = fy * fy * (3.0 - 2.0 * fy);
    const double top = hash01(ix, iy) * (1.0 - fx) + hash01(ix + 1, iy) * fx;
    const double bot = hash01(ix, iy + 1) * (1.0 - fx) + hash01(ix + 1, iy + 1) * fx;
    return top * (1.0 - fy) + bot * fy;
}

constexpr int kFocusImg = 1024;
constexpr double kFocusF = 1200.0;
constexpr double kNoiseCell = 0.007;

/// Width of the blurred strip on the left of a photograph. Kept well under half
/// the image: the detector is relative to the photograph's median sharpness, so
/// the sharp part must be the majority.
constexpr int kBlurStrip = 360;

/// Separable box blur of the strip x < kBlurStrip of `img`, radius `r`.
void blur_left_strip(Image& img, int r) {
    const Image src = img;
    const int w = img.width();
    const int h = img.height();
    Image mid = src;
    const double norm = 1.0 / static_cast<double>(2 * r + 1);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < kBlurStrip; ++x) {
            for (int c = 0; c < 3; ++c) {
                double acc = 0.0;
                for (int dx = -r; dx <= r; ++dx) {
                    acc += static_cast<double>(src.at(std::clamp(x + dx, 0, w - 1), y, c));
                }
                mid.at(x, y, c) = to_u8(acc * norm);
            }
        }
    }
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < kBlurStrip; ++x) {
            for (int c = 0; c < 3; ++c) {
                double acc = 0.0;
                for (int dy = -r; dy <= r; ++dy) {
                    acc += static_cast<double>(mid.at(x, std::clamp(y + dy, 0, h - 1), c));
                }
                img.at(x, y, c) = to_u8(acc * norm);
            }
        }
    }
}

}  // namespace

TEST(Texture, FocusMapSeparatesBlurredStrip) {
    Scene s = make_scene(1, kFocusImg, kFocusF, [](int, double x, double y) {
        const double v = 60.0 + 100.0 * value_noise(x, y, kNoiseCell);
        return Colour{v, v, v};
    });
    blur_left_strip(s.images[0], 12);
    const FocusMap map = compute_focus_map(s.images[0]);
    ASSERT_FALSE(map.empty());
    int blurred_left = 0;
    int blurred_right = 0;
    int n = 0;
    for (int y = 64; y < kFocusImg - 64; y += 8) {
        for (int x = 64; x < kBlurStrip - 64; x += 8) {
            blurred_left += map.sharp_at(x, y) ? 0 : 1;
            ++n;
        }
        for (int x = kBlurStrip + 64; x < kFocusImg - 64; x += 8) {
            blurred_right += map.sharp_at(x, y) ? 0 : 1;
        }
    }
    EXPECT_GT(blurred_left, n * 8 / 10) << blurred_left << " of " << n;
    EXPECT_LT(blurred_right, n / 10) << blurred_right << " of " << n;
    EXPECT_TRUE(FocusMap{}.sharp_at(10.0, 10.0));
    EXPECT_TRUE(compute_focus_map(Image{}).empty());
}

TEST(Texture, OutOfFocusExcludesBlurredView) {
    // Three views see the same noisy plane. View 1 is the best view but its left
    // half is blurred, and its photograph carries a blue tag, so the baked page
    // shows which view each texel came from.
    constexpr int kTagged = 1;
    Scene s = make_scene(3, kFocusImg, kFocusF, [](int view, double x, double y) {
        const double v = 60.0 + 100.0 * value_noise(x, y, kNoiseCell);
        return Colour{v, v, v + (view == kTagged ? 80.0 : 0.0)};
    });
    blur_left_strip(s.images[kTagged], 12);

    const FaceViews all = faces_with({kTagged, 0, 2});
    const Image off = bake_texture(s.mesh, s.views, all, kPage, plain(BlendingMode::Mosaic));
    BakeOptions on_options = plain(BlendingMode::Mosaic);
    on_options.out_of_focus_filter = true;
    const Image on = bake_texture(s.mesh, s.views, all, kPage, on_options);

    const TexView& tv = s.views[kTagged];
    int deep_blurred = 0;
    int off_from_tagged = 0;
    int on_from_tagged = 0;
    for (int j = kLo; j < kHi; ++j) {
        for (int i = kLo; i < kHi; ++i) {
            const Eigen::Vector3d X(texel_world(i), texel_world(j), 0.0);
            const Eigen::Vector3d pc = tv.R * X + tv.t;
            const double px = s.focal * pc.x() / pc.z() + kFocusImg * 0.5;
            if (px >= kBlurStrip - 40) {
                continue;  // not deep inside the blurred strip
            }
            ++deep_blurred;
            off_from_tagged += (static_cast<int>(off.at(i, j, 2)) - static_cast<int>(off.at(i, j, 0)) > 40);
            on_from_tagged += (static_cast<int>(on.at(i, j, 2)) - static_cast<int>(on.at(i, j, 0)) > 40);
        }
    }
    ASSERT_GT(deep_blurred, 2000);
    EXPECT_GE(off_from_tagged, deep_blurred * 95 / 100);
    EXPECT_LE(on_from_tagged, deep_blurred * 5 / 100)
        << on_from_tagged << " of " << deep_blurred;
}

TEST(Texture, OutOfFocusKeepsALoneView) {
    // With a single view there is nothing to fall back to: the filter must not
    // blank the texel, and the page equals the unfiltered one.
    Scene s = make_scene(1, kFocusImg, kFocusF, [](int, double x, double y) {
        const double v = 60.0 + 100.0 * value_noise(x, y, kNoiseCell);
        return Colour{v, v, v};
    });
    blur_left_strip(s.images[0], 12);
    const FaceViews only = faces_with({0});
    const Image off = bake_texture(s.mesh, s.views, only, kPage, plain(BlendingMode::Mosaic));
    BakeOptions on_options = plain(BlendingMode::Mosaic);
    on_options.out_of_focus_filter = true;
    const Image on = bake_texture(s.mesh, s.views, only, kPage, on_options);
    EXPECT_EQ(std::vector<std::uint8_t>(off.data(), off.data() + off.size_bytes()),
              std::vector<std::uint8_t>(on.data(), on.data() + on.size_bytes()));
}

}  // namespace texturing
}  // namespace alphashape
