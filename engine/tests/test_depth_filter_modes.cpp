// Depth filter mode table, strict occlusion, bilateral smoothing, and the GPU
// census decision.
//
// The scenes are analytic, as in test_depth_filter.cpp: every view looks
// straight down at the world plane z = 0, so a pixel's depth is exact and the
// only imperfections are the ones a test injects.
//
// Suites are prefixed DepthFilter so `ctest -R DepthFilter` selects them.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "base/utils/portable_rng.hpp"
#include "common/algorithm/stereo/depth_filter.hpp"
#include "common/algorithm/stereo/patch_match.hpp"
#include "common/algorithm/stereo/patch_match_gpu.hpp"
#include "common/core/chunk.hpp"
#include "gpu/gpu.hpp"
#include "image/image.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape::stereo {
namespace {

struct View {
    Calibration calib;
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
    DepthMap map;

    DepthView as_view() const { return DepthView{&map, calib, R, t}; }
};

constexpr int kW = 80;
constexpr int kH = 60;
constexpr double kF = 80.0;
constexpr double kHeight = 1.4;

Eigen::Matrix3d straight_down_R() {
    Eigen::Matrix3d R;
    R << 0.0, 1.0, 0.0,
         1.0, 0.0, 0.0,
         0.0, 0.0, -1.0;
    return R;
}

std::size_t pix(const Calibration& c, int i, int j) {
    return static_cast<std::size_t>(j) * static_cast<std::size_t>(c.width) +
           static_cast<std::size_t>(i);
}

/// World point on z = 0 hit by the pixel's ray (the view looks straight down).
Eigen::Vector3d plane_point(const View& v, int i, int j) {
    const Eigen::Vector2d px(static_cast<double>(i) + 0.5, static_cast<double>(j) + 0.5);
    const Eigen::Vector3d b = v.calib.unproject(px);
    const Eigen::Matrix3d Rt = v.R.transpose();
    const Eigen::Vector3d centre = -Rt * v.t;
    const Eigen::Vector3d dir = Rt * b;
    const double depth = -centre.z() / dir.z();
    return centre + depth * dir;
}

View make_view(double cam_x, double cam_y) {
    View v;
    v.calib = Calibration::initial(CameraType::Frame, kW, kH, kF);
    v.R = straight_down_R();
    v.t = -(v.R * Eigen::Vector3d(cam_x, cam_y, kHeight));
    v.map.width = kW;
    v.map.height = kH;
    v.map.downscale = 1;
    v.map.depths.assign(static_cast<std::size_t>(kW) * static_cast<std::size_t>(kH), -1.0f);
    const Eigen::Matrix3d Rt = v.R.transpose();
    const Eigen::Vector3d centre = -Rt * v.t;
    for (int j = 0; j < kH; ++j) {
        for (int i = 0; i < kW; ++i) {
            const Eigen::Vector2d px(static_cast<double>(i) + 0.5, static_cast<double>(j) + 0.5);
            const Eigen::Vector3d dir = Rt * v.calib.unproject(px);
            if (std::abs(dir.z()) <= 1e-9) {
                continue;
            }
            const double d = -centre.z() / dir.z();
            if (d > 0.0) {
                v.map.depths[pix(v.calib, i, j)] = static_cast<float>(d);
            }
        }
    }
    return v;
}

/// Reference followed by three neighbours.
std::vector<View> scene() {
    std::vector<View> views;
    views.push_back(make_view(0.0, 0.0));
    views.push_back(make_view(-0.12, 0.0));
    views.push_back(make_view(0.12, 0.0));
    views.push_back(make_view(0.0, 0.12));
    return views;
}

std::vector<DepthView> neighbour_views(const std::vector<View>& views) {
    std::vector<DepthView> out;
    for (std::size_t k = 1; k < views.size(); ++k) {
        out.push_back(views[k].as_view());
    }
    return out;
}

std::size_t count_valid(const DepthMap& m) {
    return static_cast<std::size_t>(
        std::count_if(m.depths.begin(), m.depths.end(), [](float d) { return d > 0.0f; }));
}

/// Blanks a neighbour's depth wherever its pixel sees world x >= threshold.
void blank_beyond_x(View& v, double threshold) {
    for (int j = 0; j < kH; ++j) {
        for (int i = 0; i < kW; ++i) {
            if (plane_point(v, i, j).x() >= threshold) {
                v.map.depths[pix(v.calib, i, j)] = -1.0f;
            }
        }
    }
}

/// A mode plus explicit overrides, run through one entry point.
struct Config {
    FilterOptions options;
    FilterOverrides overrides;
};

Config bare(FilterMode mode) {
    Config config;
    config.options.mode = mode;
    return config;
}

DepthMap run(const DepthView& ref, const std::vector<DepthView>& nbs, const Config& config) {
    return filter_depth_map(ref, nbs, config.options, config.overrides, nullptr);
}

// -- the table ---------------------------------------------------------------

TEST(DepthFilter, ModeTableRowsArePinned) {
    // The table is calibration data: a change to a row is a visible test change.
    // Moderate (the default) is the behaviour that shipped before the table.
    const FilterModeParams disabled = filter_mode_params(FilterMode::Disabled);
    EXPECT_EQ(disabled.min_support, 0);
    EXPECT_EQ(disabled.speckle_divisor, 0u);
    EXPECT_EQ(disabled.bilateral_radius, 0);

    const FilterModeParams mild = filter_mode_params(FilterMode::Mild);
    EXPECT_EQ(mild.min_support, 1);
    EXPECT_EQ(mild.speckle_divisor, 4000u);

    const FilterModeParams moderate = filter_mode_params(FilterMode::Moderate);
    EXPECT_EQ(moderate.min_support, 2);
    EXPECT_EQ(moderate.occlusion, OcclusionTest::Off);
    EXPECT_EQ(moderate.speckle_divisor, 2000u);
    EXPECT_EQ(moderate.bilateral_radius, 0);

    const FilterModeParams aggressive = filter_mode_params(FilterMode::Aggressive);
    EXPECT_EQ(aggressive.min_support, 3);
    EXPECT_EQ(aggressive.occlusion, OcclusionTest::Strict);
    EXPECT_EQ(aggressive.speckle_divisor, 1000u);
    EXPECT_EQ(aggressive.bilateral_radius, 3);
}

TEST(DepthFilter, ExplicitDefaultsReproduceTheModeRow) {
    // Spelling out the Moderate row as overrides must give the same map as the
    // bare mode: the overrides and the table are one mechanism.
    std::vector<View> views = scene();
    blank_beyond_x(views[2], 0.1);
    const DepthView ref = views[0].as_view();
    const std::vector<DepthView> nbs = neighbour_views(views);

    const DepthMap table = run(ref, nbs, bare(FilterMode::Moderate));
    Config explicit_options = bare(FilterMode::Moderate);
    explicit_options.overrides.min_support = 2;
    explicit_options.overrides.occlusion = OcclusionTest::Off;
    explicit_options.overrides.speckle_divisor = 2000;
    explicit_options.overrides.bilateral_radius = 0;
    const DepthMap spelled = run(ref, nbs, explicit_options);
    EXPECT_EQ(table.depths, spelled.depths);
    EXPECT_EQ(table.confidence, spelled.confidence);
}

// -- ModesMonotone -----------------------------------------------------------

TEST(DepthFilter, ModesMonotone) {
    // Four vertical bands of the reference, seen by 3, 2, 1 and 0 neighbours:
    // neighbour k is blanked beyond a world-x threshold, so band b has exactly
    // the neighbours whose threshold lies beyond it.
    std::vector<View> views = scene();
    blank_beyond_x(views[1], 0.35);
    blank_beyond_x(views[2], 0.0);
    blank_beyond_x(views[3], -0.35);
    const DepthView ref = views[0].as_view();
    const std::vector<DepthView> nbs = neighbour_views(views);

    std::size_t kept[4];
    const FilterMode modes[4] = {FilterMode::Disabled, FilterMode::Mild, FilterMode::Moderate,
                                 FilterMode::Aggressive};
    for (int k = 0; k < 4; ++k) {
        kept[k] = count_valid(run(ref, nbs, bare(modes[k])));
    }
    EXPECT_GT(kept[0], kept[1]) << "disabled keeps the band no neighbour sees";
    EXPECT_GT(kept[1], kept[2]) << "mild keeps the band one neighbour sees";
    EXPECT_GT(kept[2], kept[3]) << "moderate keeps the band two neighbours see";
    EXPECT_GT(kept[3], 0u) << "aggressive still keeps the fully supported band";
}

// -- occlusion ---------------------------------------------------------------

/// Neighbour 1 sees a surface 30 % nearer than the plane inside a block, as an
/// occluder would produce; the other two neighbours see the plane.
std::vector<View> scene_with_occluder() {
    std::vector<View> views = scene();
    for (int j = 15; j < 45; ++j) {
        for (int i = 20; i < 60; ++i) {
            float& d = views[1].map.depths[pix(views[1].calib, i, j)];
            if (d > 0.0f) {
                d *= 0.7f;
            }
        }
    }
    return views;
}

TEST(DepthFilter, StrictOcclusionRejectsPixelsAnOccluderHides) {
    const std::vector<View> views = scene_with_occluder();
    const DepthView ref = views[0].as_view();
    const std::vector<DepthView> nbs = neighbour_views(views);

    Config off = bare(FilterMode::Moderate);
    off.overrides.occlusion = OcclusionTest::Off;
    Config strict = off;
    strict.overrides.occlusion = OcclusionTest::Strict;
    const std::size_t kept_off = count_valid(run(ref, nbs, off));
    const std::size_t kept_strict = count_valid(run(ref, nbs, strict));
    EXPECT_GT(kept_off, 0u);
    EXPECT_LT(kept_strict, kept_off)
        << "two agreeing neighbours satisfy the vote; strict still refuses the occluded pixel";
}

TEST(DepthFilter, OcclusionOnExcusesTheOccludedNeighbour) {
    const std::vector<View> views = scene_with_occluder();
    const DepthView ref = views[0].as_view();
    const std::vector<DepthView> nbs = neighbour_views(views);

    // Demanding all three neighbours: an occluded one cannot vote, so with the
    // test off the hidden pixels fail; with it on that neighbour is excused.
    Config off = bare(FilterMode::Mild);
    off.overrides.min_support = 3;
    off.overrides.occlusion = OcclusionTest::Off;
    Config on = off;
    on.overrides.occlusion = OcclusionTest::On;
    EXPECT_GT(count_valid(run(ref, nbs, on)),
              count_valid(run(ref, nbs, off)));
}

// -- bilateral ---------------------------------------------------------------

/// Standard deviation of (filtered - truth) over the interior pixels both maps keep.
double residual_std(const DepthMap& filtered, const DepthMap& truth) {
    double sum = 0.0;
    double sum_sq = 0.0;
    std::size_t n = 0;
    for (int j = 4; j < kH - 4; ++j) {
        for (int i = 4; i < kW - 4; ++i) {
            const std::size_t idx = static_cast<std::size_t>(j) * static_cast<std::size_t>(kW) +
                                static_cast<std::size_t>(i);
            if (filtered.depths[idx] <= 0.0f || truth.depths[idx] <= 0.0f) {
                continue;
            }
            const double truth_depth = static_cast<double>(truth.depths[idx]);
            const double e = (static_cast<double>(filtered.depths[idx]) - truth_depth) / truth_depth;
            sum += e;
            sum_sq += e * e;
            ++n;
        }
    }
    EXPECT_GT(n, 1000u);
    if (n == 0) {
        return 0.0;
    }
    const double mean = sum / static_cast<double>(n);
    return std::sqrt(std::max(0.0, sum_sq / static_cast<double>(n) - mean * mean));
}

TEST(DepthFilter, BilateralReducesNoise) {
    std::vector<View> views = scene();
    const DepthMap truth = views[0].map;
    std::mt19937 engine(20260606);
    for (float& d : views[0].map.depths) {
        if (d > 0.0f) {
            const double noise = rng::normal(engine, 0.0, 0.003);
            d = static_cast<float>(static_cast<double>(d) * (1.0 + noise));
        }
    }
    const DepthView ref = views[0].as_view();
    const std::vector<DepthView> nbs = neighbour_views(views);

    Config plain = bare(FilterMode::Moderate);
    plain.overrides.bilateral_radius = 0;
    Config smooth = bare(FilterMode::Moderate);
    smooth.overrides.bilateral_radius = 3;
    const DepthMap noisy = run(ref, nbs, plain);
    const DepthMap clean = run(ref, nbs, smooth);

    const double before = residual_std(noisy, truth);
    const double after = residual_std(clean, truth);
    EXPECT_GT(before, 0.002) << "the fixture must actually be noisy";
    EXPECT_LE(after, 0.6 * before) << "std " << before << " -> " << after;
    // Smoothing never changes which pixels survive.
    EXPECT_EQ(count_valid(noisy), count_valid(clean));
}

TEST(DepthFilter, BilateralDoesNotBlurAcrossADepthEdge) {
    std::vector<View> views = scene();
    // A 10 % step in the reference, mirrored in the neighbours' world so both
    // sides keep their votes is awkward; instead filter with Disabled support
    // so only the smoothing acts.
    for (int j = 0; j < kH; ++j) {
        for (int i = kW / 2; i < kW; ++i) {
            float& d = views[0].map.depths[pix(views[0].calib, i, j)];
            if (d > 0.0f) {
                d *= 1.10f;
            }
        }
    }
    const DepthMap original = views[0].map;
    const DepthView ref = views[0].as_view();
    Config options = bare(FilterMode::Disabled);
    options.overrides.bilateral_radius = 3;
    const DepthMap out = run(ref, neighbour_views(views), options);
    for (int j = 10; j < kH - 10; ++j) {
        for (const int i : {kW / 2 - 1, kW / 2}) {
            const std::size_t idx = pix(views[0].calib, i, j);
            const double before = static_cast<double>(original.depths[idx]);
            const double rel = std::abs(static_cast<double>(out.depths[idx]) - before) / before;
            EXPECT_LT(rel, 0.02) << "the step must survive at (" << i << "," << j << ")";
        }
    }
}

// -- the GPU census decision --------------------------------------------------

TEST(DepthFilter, CensusDecisionFollowsTheDeviceLimit) {
    EXPECT_EQ(patch_match_census_binding_need(4), kPatchMatchKernelStorageBuffers + 8);

    const CensusDecision tight = decide_census_on_gpu(4, 16);
    EXPECT_FALSE(tight.accepted);
    EXPECT_NE(tight.reason.find("allows 16"), std::string::npos) << tight.reason;

    const CensusDecision unknown = decide_census_on_gpu(4, 0);
    EXPECT_FALSE(unknown.accepted);
    EXPECT_FALSE(unknown.reason.empty());

    const CensusDecision roomy = decide_census_on_gpu(4, 64);
    EXPECT_FALSE(roomy.accepted) << "no census kernel variant ships yet";
    EXPECT_NE(roomy.reason.find("no census kernel"), std::string::npos) << roomy.reason;
}

constexpr double kPlaneDepth = 10.0;

float plane_texture(double a, double b) {
    return static_cast<float>(0.5 + 0.22 * std::sin(1.7 * a + 0.3) +
                              0.18 * std::sin(2.3 * b + 1.1) +
                              0.12 * std::sin(1.1 * a + 1.9 * b + 0.7));
}

/// A textured fronto-parallel plane at z = 10 seen by a reference and two neighbours.
struct PlaneScene {
    Calibration calibration;
    std::vector<FloatImage> images;  // [0] reference
    std::vector<Eigen::Matrix3d> rotations;
    std::vector<Eigen::Vector3d> translations;
};

PlaneScene make_plane_scene(int width, int height) {
    PlaneScene scene;
    scene.calibration = Calibration::initial(CameraType::Frame, width, height, 150.0);
    const Eigen::Vector3d centres[3] = {Eigen::Vector3d(0.0, 0.0, 0.0),
                                        Eigen::Vector3d(0.8, 0.0, 0.0),
                                        Eigen::Vector3d(-0.6, 0.35, 0.0)};
    const Eigen::Vector3d target(0.0, 0.0, kPlaneDepth);
    for (const Eigen::Vector3d& c : centres) {
        Eigen::Matrix3d r = Eigen::Matrix3d::Identity();
        if (c.norm() > 1e-12) {
            const Eigen::Vector3d forward = (target - c).normalized();
            Eigen::Vector3d x = Eigen::Vector3d(0.0, 1.0, 0.0).cross(forward);
            x.normalize();
            r.row(0) = x;
            r.row(1) = forward.cross(x);
            r.row(2) = forward;
        }
        scene.rotations.push_back(r);
        scene.translations.push_back(-r * c);
        FloatImage image(width, height, 0.0F);
        const Eigen::Matrix3d rt = r.transpose();
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const Eigen::Vector3d dir = rt * scene.calibration.unproject(Eigen::Vector2d(
                                                     static_cast<double>(x) + 0.5,
                                                     static_cast<double>(y) + 0.5));
                if (std::abs(dir.z()) < 1e-9) {
                    continue;
                }
                const double depth = (kPlaneDepth - c.z()) / dir.z();
                if (depth > 0.0) {
                    const Eigen::Vector3d p = c + depth * dir;
                    image.at(x, y) = plane_texture(p.x(), p.y());
                }
            }
        }
        scene.images.push_back(std::move(image));
    }
    return scene;
}

TEST(DepthFilter, GpuCensusPathOrDecline) {
    if (!gpu::available() || !gpu::enabled()) {
        GTEST_SKIP() << "no GPU device in use: " << gpu::unavailable_reason();
    }
    PlaneScene scene = make_plane_scene(96, 72);
    PMView reference;
    reference.image = &scene.images[0];
    reference.calibration = scene.calibration;
    reference.R = scene.rotations[0];
    reference.t = scene.translations[0];
    std::vector<PMView> neighbours;
    for (std::size_t k = 1; k < scene.images.size(); ++k) {
        PMView view;
        view.image = &scene.images[k];
        view.calibration = scene.calibration;
        view.R = scene.rotations[k];
        view.t = scene.translations[k];
        neighbours.push_back(view);
    }
    PatchMatchOptions options;
    options.depth_min = 5.0;
    options.depth_max = 20.0;
    options.window_radius = 5;
    options.window_step = 2;
    options.iterations = 4;
    options.max_cost = 0.5;
    options.seed = 12345;
    options.pyramid_levels = 1;
    options.cost_type = CostType::Census;

    const std::uint64_t failures_before = gpu::failure_count();
    const PatchMatchResult first = run_patch_match_device(reference, neighbours, options);
    const PatchMatchResult second = run_patch_match_device(reference, neighbours, options);
    const PatchMatchResult cpu = run_patch_match(reference, neighbours, options);
    EXPECT_EQ(gpu::failure_count(), failures_before) << "a decline is not a device failure";

    const auto valid = [](const PatchMatchResult& r) {
        return static_cast<std::size_t>(
            std::count_if(r.depth.begin(), r.depth.end(), [](float d) { return d > 0.0F; }));
    };
    ASSERT_GT(valid(cpu), 0u);

    if (patch_match_gpu_would_run(reference, neighbours, options)) {
        // The device ran the census kernels: agree with the CPU within 1 %.
        const double a = static_cast<double>(valid(first));
        const double b = static_cast<double>(valid(cpu));
        EXPECT_LE(std::abs(a - b), 0.01 * b);
        return;
    }
    // Declined: explained, counted exactly once however many maps asked, and
    // answered by the CPU path unchanged.
    EXPECT_EQ(patch_match_census_decline_count(), 1u);
    EXPECT_FALSE(patch_match_census_decline_reason().empty());
    EXPECT_EQ(first.depth, cpu.depth);
    EXPECT_EQ(second.depth, cpu.depth);
}

}  // namespace
}  // namespace alphashape::stereo
