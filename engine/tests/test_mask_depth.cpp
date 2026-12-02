// WP-15.3: masks in the dense stage. A masked reference pixel carries no depth
// (depth -1, cost 2.0), masked window samples leave the ZNCC sums and the sums
// are normalised by the samples that remain, the GPU kernels follow the CPU's
// sentinel path, and `mask::depth_mask_removal` is the meshing hook.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "dense_fixture.hpp"

#include "base/algorithm/voxel_grid.hpp"
#include "common/algorithm/mask/depth_mask.hpp"
#include "common/algorithm/stereo/patch_match.hpp"
#include "common/algorithm/stereo/patch_match_gpu.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/mask.hpp"
#include "gpu/gpu.hpp"
#include "image/image.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape {
namespace {

using stereo::PMView;
using stereo::PatchMatchOptions;
using stereo::PatchMatchResult;

// -- a fronto-parallel plane seen by a reference and four neighbours -----------

struct PlaneScene {
    FloatImage reference;
    std::vector<FloatImage> neighbours;
    Calibration calibration;
    std::vector<Eigen::Matrix3d> rotations;
    std::vector<Eigen::Vector3d> translations;
    double plane_depth = 10.0;
};

float plane_texture(double a, double b) {
    return static_cast<float>(0.5 + 0.22 * std::sin(1.7 * a + 0.3) +
                              0.18 * std::sin(2.3 * b + 1.1) +
                              0.12 * std::sin(1.1 * a + 1.9 * b + 0.7));
}

PlaneScene make_plane_scene(int width, int height, double focal) {
    PlaneScene scene;
    scene.calibration = Calibration::initial(CameraType::Frame, width, height, focal);
    const Eigen::Vector3d centres[5] = {
        Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(0.8, 0.0, 0.0),
        Eigen::Vector3d(-0.6, 0.35, 0.0), Eigen::Vector3d(0.4, -0.9, 0.25),
        Eigen::Vector3d(-0.5, -0.45, -0.3)};
    const Eigen::Vector3d target(0.0, 0.0, 10.0);
    const Eigen::Vector3d normal(0.0, 0.0, -1.0);
    for (int v = 0; v < 5; ++v) {
        const Eigen::Vector3d c = centres[v];
        Eigen::Matrix3d r = Eigen::Matrix3d::Identity();
        if (c.norm() > 1e-12) {
            const Eigen::Vector3d forward = (target - c).normalized();
            Eigen::Vector3d x = Eigen::Vector3d(0.0, 1.0, 0.0).cross(forward);
            if (x.norm() < 1e-6) {
                x = Eigen::Vector3d(1.0, 0.0, 0.0);
            }
            x.normalize();
            const Eigen::Vector3d y = forward.cross(x);
            r.row(0) = x;
            r.row(1) = y;
            r.row(2) = forward;
        }
        scene.rotations.push_back(r);
        scene.translations.push_back(-r * c);
        FloatImage image(width, height, 0.0F);
        const Eigen::Matrix3d rt = r.transpose();
        const double d_plane = normal.dot(Eigen::Vector3d(0.0, 0.0, 10.0));
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const Eigen::Vector3d b = scene.calibration.unproject(
                    Eigen::Vector2d(static_cast<double>(x) + 0.5, static_cast<double>(y) + 0.5));
                const Eigen::Vector3d dir = rt * b;
                const double denom = normal.dot(dir);
                if (std::abs(denom) < 1e-9) {
                    continue;
                }
                const double depth = (d_plane - normal.dot(c)) / denom;
                if (depth > 0.0) {
                    const Eigen::Vector3d p = c + depth * dir;
                    image.at(x, y) = plane_texture(p.x(), p.y());
                }
            }
        }
        if (v == 0) {
            scene.reference = image;
        } else {
            scene.neighbours.push_back(image);
        }
    }
    return scene;
}

PatchMatchOptions plane_options() {
    PatchMatchOptions options;
    options.depth_min = 5.0;
    options.depth_max = 20.0;
    options.window_radius = 5;
    options.window_step = 2;
    options.iterations = 6;
    options.max_cost = 0.5;
    options.seed = 12345;
    options.pyramid_levels = 1;
    return options;
}

/// Flags for a width x height image: 1 where `excluded(x, y)`.
template <typename Predicate>
std::vector<std::uint8_t> make_flags(int width, int height, Predicate excluded) {
    std::vector<std::uint8_t> flags(static_cast<std::size_t>(width) *
                                    static_cast<std::size_t>(height));
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            flags[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                  static_cast<std::size_t>(x)] = excluded(x, y) ? 1 : 0;
        }
    }
    return flags;
}

std::size_t index_of(int width, int x, int y) {
    return static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
           static_cast<std::size_t>(x);
}

/// The analytic depth along the reference bearing of pixel (x, y).
double expected_depth(const PlaneScene& scene, int x, int y) {
    const Eigen::Vector3d b = scene.calibration.unproject(
        Eigen::Vector2d(static_cast<double>(x) + 0.5, static_cast<double>(y) + 0.5));
    return scene.plane_depth / b.z();
}

struct MaskedPlane {
    PlaneScene scene;
    std::vector<std::uint8_t> reference_flags;
    std::vector<std::vector<std::uint8_t>> neighbour_flags;
    PMView reference;
    std::vector<PMView> neighbours;
};

/// The plane scene with the reference's right half excluded (x >= 80) and a
/// narrow vertical stripe excluded in every neighbour.
std::unique_ptr<MaskedPlane> make_masked_plane(bool with_masks) {
    auto fixture = std::make_unique<MaskedPlane>();
    fixture->scene = make_plane_scene(160, 120, 150.0);
    const int width = 160;
    const int height = 120;
    fixture->reference_flags = make_flags(width, height, [](int x, int) { return x >= 80; });
    for (std::size_t i = 0; i < fixture->scene.neighbours.size(); ++i) {
        fixture->neighbour_flags.push_back(
            make_flags(width, height, [](int x, int) { return x >= 66 && x < 74; }));
    }
    fixture->reference.image = &fixture->scene.reference;
    fixture->reference.calibration = fixture->scene.calibration;
    fixture->reference.R = fixture->scene.rotations[0];
    fixture->reference.t = fixture->scene.translations[0];
    if (with_masks) {
        fixture->reference.masked = &fixture->reference_flags;
    }
    for (std::size_t i = 0; i < fixture->scene.neighbours.size(); ++i) {
        PMView view;
        view.image = &fixture->scene.neighbours[i];
        view.calibration = fixture->scene.calibration;
        view.R = fixture->scene.rotations[i + 1];
        view.t = fixture->scene.translations[i + 1];
        if (with_masks) {
            view.masked = &fixture->neighbour_flags[i];
        }
        fixture->neighbours.push_back(view);
    }
    return fixture;
}

// ---------------------------------------------------------------------------
// ZNCC normalisation
// ---------------------------------------------------------------------------

// A window that is half masked, on the reference side and by a stripe in every
// neighbour, still scores the true plane at (near) zero cost: the masked
// samples leave the sums and the sums are normalised by the samples that
// remain, so the masked area neither counts as black nor as a mismatch.
TEST(Masks, ZNCCNormalisedByUnmaskedSamples) {
    const std::unique_ptr<MaskedPlane> fixture = make_masked_plane(true);
    const PatchMatchOptions options = plane_options();
    const PatchMatchResult result =
        stereo::run_patch_match(fixture->reference, fixture->neighbours, options);
    const int width = 160;

    // Pixels just left of the masked half have windows that are partly masked
    // (x = 79 sees ~half of its window excluded) and project onto the stripes.
    std::size_t considered = 0;
    std::size_t valid = 0;
    std::size_t cheap = 0;
    std::size_t accurate = 0;
    for (int y = 20; y < 100; ++y) {
        for (int x = 62; x < 80; ++x) {
            ++considered;
            const std::size_t p = index_of(width, x, y);
            if (!(result.depth[p] > 0.0F)) {
                continue;
            }
            ++valid;
            cheap += result.cost[p] < 0.1F ? 1U : 0U;
            const double expected = expected_depth(fixture->scene, x, y);
            accurate += std::abs(static_cast<double>(result.depth[p]) - expected) / expected < 0.01
                            ? 1U
                            : 0U;
        }
    }
    ASSERT_GT(considered, 0U);
    EXPECT_GT(static_cast<double>(valid) / static_cast<double>(considered), 0.85);
    ASSERT_GT(valid, 0U);
    EXPECT_GT(static_cast<double>(cheap) / static_cast<double>(valid), 0.95);
    EXPECT_GT(static_cast<double>(accurate) / static_cast<double>(valid), 0.95);
}

// A masked reference pixel carries the sentinel: depth -1, cost 2.0.
TEST(Masks, MaskedReferencePixelsGetTheSentinel) {
    const std::unique_ptr<MaskedPlane> fixture = make_masked_plane(true);
    const PatchMatchResult result =
        stereo::run_patch_match(fixture->reference, fixture->neighbours, plane_options());
    const int width = 160;
    for (int y = 0; y < 120; ++y) {
        for (int x = 80; x < 160; ++x) {
            const std::size_t p = index_of(width, x, y);
            ASSERT_EQ(result.depth[p], -1.0F) << x << "," << y;
            ASSERT_EQ(result.cost[p], 2.0F) << x << "," << y;
        }
    }
}

// An all-zero mask excludes nothing and must not change a digit.
TEST(Masks, EmptyMaskEqualsNoMask) {
    std::unique_ptr<MaskedPlane> fixture = make_masked_plane(false);
    const PatchMatchOptions options = plane_options();
    const PatchMatchResult plain =
        stereo::run_patch_match(fixture->reference, fixture->neighbours, options);

    const std::vector<std::uint8_t> none(160U * 120U, 0);
    fixture->reference.masked = &none;
    for (PMView& view : fixture->neighbours) {
        view.masked = &none;
    }
    const PatchMatchResult masked =
        stereo::run_patch_match(fixture->reference, fixture->neighbours, options);
    EXPECT_EQ(plain.depth, masked.depth);
    EXPECT_EQ(plain.cost, masked.cost);
    EXPECT_EQ(plain.normals, masked.normals);
}

// The masked support of a finished map: all of it for a pixel whose window and
// neighbour samples are excluded, none where nothing is.
TEST(Masks, MaskedSupportFraction) {
    const std::unique_ptr<MaskedPlane> fixture = make_masked_plane(true);
    const PatchMatchOptions options = plane_options();
    const PatchMatchResult result =
        stereo::run_patch_match(fixture->reference, fixture->neighbours, options);
    const std::vector<float> fraction = stereo::masked_support_fraction(
        fixture->reference, fixture->neighbours, result, options);
    ASSERT_EQ(fraction.size(), result.depth.size());
    for (const float f : fraction) {
        EXPECT_GE(f, 0.0F);
        EXPECT_LE(f, 1.0F);
    }
    // Near the left edge of the reference, far from every stripe and mask, the
    // support is clean.
    std::size_t clean = 0;
    std::size_t counted = 0;
    for (int y = 20; y < 100; ++y) {
        for (int x = 8; x < 30; ++x) {
            const std::size_t p = index_of(160, x, y);
            if (result.depth[p] > 0.0F) {
                ++counted;
                clean += fraction[p] < 0.5F ? 1U : 0U;
            }
        }
    }
    ASSERT_GT(counted, 0U);
    EXPECT_GT(static_cast<double>(clean) / static_cast<double>(counted), 0.95);
}

// ---------------------------------------------------------------------------
// Whole-task behaviour (BuildDepthMaps on the dense fixture)
// ---------------------------------------------------------------------------

std::vector<DepthMap> run_depth_maps(Document& document, bool apply_masks, bool filter_mask) {
    Params params = make_params(builtin_registry().require("BuildDepthMaps"));
    params.set("downscale", ParamValue{std::int64_t{4}});
    params.set("filter_mode", ParamValue{std::string{"mild"}});
    params.set("reuse_depth", ParamValue{false});
    params.set("apply_masks", ParamValue{apply_masks});
    params.set("filter_mask", ParamValue{filter_mask});
    run_task(builtin_registry(), document, "BuildDepthMaps", params);
    return std::vector<DepthMap>(document.active_chunk()->depth_maps().begin(),
                                 document.active_chunk()->depth_maps().end());
}

// The same run with and without masks: the excluded half of every image loses
// all its depth (a large change outside the used region), and the used region
// keeps its depths.
TEST(Masks, AffectsDepthMaps) {
    Document document = dense_fixture::aligned_document(dense_fixture::seq_files());
    Chunk& chunk = *document.active_chunk();
    const std::vector<dense_fixture::TruthImage> truth =
        dense_fixture::parse_truth_images("seq_truth.json");
    dense_fixture::set_truth_poses(document, truth);
    dense_fixture::set_truth_calibration(document, 480, 360, 500.0);
    dense_fixture::retriangulate_tracks(chunk);

    const std::vector<DepthMap> plain = run_depth_maps(document, true, false);
    ASSERT_FALSE(plain.empty());

    // Every camera: pixels with x < half are excluded (byte 0), the rest used.
    for (const Camera& camera : chunk.cameras()) {
        Mask camera_mask;
        camera_mask.camera_id = camera.id;
        camera_mask.width = 480;
        camera_mask.height = 360;
        camera_mask.data.assign(480U * 360U, 255);
        for (int y = 0; y < 360; ++y) {
            for (int x = 0; x < 240; ++x) {
                camera_mask.data[index_of(480, x, y)] = 0;
            }
        }
        chunk.set_mask(camera_mask);
    }
    const std::vector<DepthMap> without = run_depth_maps(document, false, false);
    const std::vector<DepthMap> with = run_depth_maps(document, true, false);
    ASSERT_EQ(without.size(), with.size());

    std::size_t total = 0;
    std::size_t excluded_changed = 0;   // valid without masks, invalid with: x < half
    std::size_t excluded_valid_with = 0;
    std::size_t kept_both = 0;
    std::size_t kept_agree = 0;
    for (std::size_t m = 0; m < with.size(); ++m) {
        const DepthMap& a = without[m];
        const DepthMap& b = with[m];
        ASSERT_EQ(a.camera_id, b.camera_id);
        ASSERT_EQ(a.width, b.width);
        const int half = a.width / 2;
        for (int y = 0; y < a.height; ++y) {
            for (int x = 0; x < a.width; ++x) {
                ++total;
                const std::size_t p = index_of(a.width, x, y);
                const bool va = a.depths[p] > 0.0F;
                const bool vb = b.depths[p] > 0.0F;
                if (x < half) {
                    excluded_changed += (va && !vb) ? 1U : 0U;
                    excluded_valid_with += vb ? 1U : 0U;
                } else if (x >= half + 12 && va && vb) {
                    ++kept_both;
                    const double rel = std::abs(static_cast<double>(a.depths[p]) -
                                                static_cast<double>(b.depths[p])) /
                                       static_cast<double>(a.depths[p]);
                    kept_agree += rel < 0.02 ? 1U : 0U;
                }
            }
        }
    }
    std::printf("[masks] excluded px that lost depth: %.1f%% of all px, valid with mask in "
                "excluded half: %zu, kept region agreeing: %.2f%% of %zu\n",
                100.0 * static_cast<double>(excluded_changed) / static_cast<double>(total),
                excluded_valid_with,
                kept_both > 0 ? 100.0 * static_cast<double>(kept_agree) /
                                    static_cast<double>(kept_both)
                              : 0.0,
                kept_both);
    EXPECT_EQ(excluded_valid_with, 0U);
    EXPECT_GT(static_cast<double>(excluded_changed) / static_cast<double>(total), 0.05);
    ASSERT_GT(kept_both, 0U);
    EXPECT_GT(static_cast<double>(kept_agree) / static_cast<double>(kept_both), 0.97);

    // apply_masks off is the unmasked run, whatever masks the chunk holds.
    std::size_t differs = 0;
    for (std::size_t m = 0; m < plain.size(); ++m) {
        differs += plain[m].depths == without[m].depths ? 0U : 1U;
    }
    EXPECT_EQ(differs, 0U);

    // filter_mask only removes depth.
    const std::vector<DepthMap> filtered = run_depth_maps(document, true, true);
    ASSERT_EQ(filtered.size(), with.size());
    std::size_t valid_with = 0;
    std::size_t valid_filtered = 0;
    for (std::size_t m = 0; m < with.size(); ++m) {
        for (std::size_t p = 0; p < with[m].depths.size(); ++p) {
            valid_with += with[m].depths[p] > 0.0F ? 1U : 0U;
            valid_filtered += filtered[m].depths[p] > 0.0F ? 1U : 0U;
            if (!(with[m].depths[p] > 0.0F)) {
                EXPECT_FALSE(filtered[m].depths[p] > 0.0F);
            }
        }
    }
    EXPECT_LE(valid_filtered, valid_with);
}

// ---------------------------------------------------------------------------
// GPU follows the CPU's sentinel path
// ---------------------------------------------------------------------------

TEST(Masks, GpuMatchesCpuWithMask) {
    if (!gpu::available()) {
        GTEST_SKIP() << gpu::unavailable_reason();
    }
    const std::unique_ptr<MaskedPlane> fixture = make_masked_plane(true);
    const PatchMatchOptions options = plane_options();
    ASSERT_TRUE(stereo::patch_match_gpu_supported(fixture->reference, fixture->neighbours,
                                                  options));
    ASSERT_TRUE(stereo::patch_match_gpu_would_run(fixture->reference, fixture->neighbours,
                                                  options));
    const PatchMatchResult gpu_result =
        stereo::run_patch_match_device(fixture->reference, fixture->neighbours, options);
    const PatchMatchResult cpu_result =
        stereo::run_patch_match(fixture->reference, fixture->neighbours, options);

    std::size_t both = 0;
    std::size_t within = 0;
    for (std::size_t p = 0; p < cpu_result.depth.size(); ++p) {
        if (fixture->reference_flags[p] != 0) {
            // The sentinel path is identical, not merely close.
            EXPECT_EQ(gpu_result.depth[p], -1.0F) << p;
            EXPECT_EQ(gpu_result.cost[p], 2.0F) << p;
            continue;
        }
        if (!(gpu_result.depth[p] > 0.0F) || !(cpu_result.depth[p] > 0.0F)) {
            continue;
        }
        ++both;
        const double relative = std::abs(static_cast<double>(gpu_result.depth[p]) -
                                         static_cast<double>(cpu_result.depth[p])) /
                                static_cast<double>(cpu_result.depth[p]);
        within += relative < 0.01 ? 1U : 0U;
    }
    ASSERT_GT(both, 0U);
    std::printf("[masks gpu] jointly valid %zu, within 1%%: %.2f%%\n", both,
                100.0 * static_cast<double>(within) / static_cast<double>(both));
    EXPECT_GE(static_cast<double>(within) / static_cast<double>(both), 0.99);
}

// ---------------------------------------------------------------------------
// The meshing hook
// ---------------------------------------------------------------------------

TEST(Masks, MeshHookRemovesSamples) {
    GridSpec spec;
    spec.origin = Eigen::Vector3d(-4.0, -4.0, 5.0);
    spec.voxel = 1.0;
    spec.nx = 8;
    spec.ny = 8;
    spec.nz = 4;
    const Calibration calibration = Calibration::initial(CameraType::Frame, 100, 100, 20.0);

    // The left half of the image (x < 50) is excluded: a voxel centre with a
    // negative camera X projects there.
    Mask cmask;
    cmask.camera_id = 0;
    cmask.width = 100;
    cmask.height = 100;
    cmask.data.assign(100U * 100U, 255);
    for (int y = 0; y < 100; ++y) {
        for (int x = 0; x < 50; ++x) {
            cmask.data[index_of(100, x, y)] = 0;
        }
    }

    std::vector<float> samples(spec.size(), 1.0F);
    const std::size_t removed = mask::depth_mask_removal(
        spec, calibration, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), cmask, samples);
    EXPECT_EQ(removed, 4U * 8U * 4U);
    for (int z = 0; z < spec.nz; ++z) {
        for (int y = 0; y < spec.ny; ++y) {
            for (int x = 0; x < spec.nx; ++x) {
                const float value = samples[spec.index(x, y, z)];
                EXPECT_EQ(value, x < 4 ? 0.0F : 1.0F) << x << "," << y << "," << z;
            }
        }
    }

    // The same mask, inverted in meaning, removes the other half.
    std::vector<float> other(spec.size(), 1.0F);
    Mask flipped = cmask;
    flipped.invert = true;
    EXPECT_EQ(mask::depth_mask_removal(spec, calibration, Eigen::Matrix3d::Identity(),
                                       Eigen::Vector3d::Zero(), flipped, other),
              4U * 8U * 4U);
    for (int x = 0; x < spec.nx; ++x) {
        EXPECT_EQ(other[spec.index(x, 0, 0)], x < 4 ? 1.0F : 0.0F);
    }

    // Wrong sample count is rejected.
    std::vector<float> wrong(3, 1.0F);
    EXPECT_THROW(mask::depth_mask_removal(spec, calibration, Eigen::Matrix3d::Identity(),
                                          Eigen::Vector3d::Zero(), cmask, wrong),
                 ValueError);
}

TEST(Masks, ExclusionFlagsScaleToTheWorkingResolution) {
    Mask cmask;
    cmask.camera_id = 0;
    cmask.width = 8;
    cmask.height = 8;
    cmask.data.assign(64, 255);
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 4; ++x) {
            cmask.data[index_of(8, x, y)] = 0;
        }
    }
    const std::vector<std::uint8_t> flags = mask::exclusion_flags(cmask, 4, 4);
    ASSERT_EQ(flags.size(), 16U);
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            EXPECT_EQ(flags[index_of(4, x, y)], x < 2 ? 1 : 0);
        }
    }
    EXPECT_TRUE(mask::any_excluded(flags));
    EXPECT_FALSE(mask::any_excluded(std::vector<std::uint8_t>(16, 0)));
}

}  // namespace
}  // namespace alphashape
