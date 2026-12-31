// The per-neighbour ZNCC kernel must return exactly the bits of the plain
// one-sample-at-a-time definition on every instruction-set tier: depth maps
// depend on it, so "close" is not good enough. The first half compares each tier
// with a verbatim copy of the kernel as it was before the tiers existed, on
// random windows over every camera model and with and without masks; the second
// runs whole searches on each tier and compares the maps byte for byte.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include "common/algorithm/stereo/patch_match.hpp"
#include "common/algorithm/stereo/patch_match_kernels.hpp"
#include "image/image.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape {
namespace {

using stereo::detail::CostIsa;
using stereo::detail::NeighbourView;

// ---- the definition: the kernel exactly as it was before the tiers ---------

inline std::size_t old_si(int v) { return static_cast<std::size_t>(v); }

inline std::size_t old_mask_pixel_index(int width, int height, float x, float y) {
    int ix = static_cast<int>(std::floor(x + 0.5F));
    int iy = static_cast<int>(std::floor(y + 0.5F));
    ix = ix < 0 ? 0 : (ix > width - 1 ? width - 1 : ix);
    iy = iy < 0 ? 0 : (iy > height - 1 ? height - 1 : iy);
    return old_si(iy) * old_si(width) + old_si(ix);
}

inline float old_sample_image(const float* data, int width, int height, float x, float y) {
    const float fx = std::floor(x);
    const float fy = std::floor(y);
    const int xr = static_cast<int>(fx);
    const int yr = static_cast<int>(fy);
    const float ax = x - fx;
    const float ay = y - fy;
    int xa = xr < 0 ? 0 : xr;
    int xb = xr + 1 < 0 ? 0 : xr + 1;
    xa = xa > width - 1 ? width - 1 : xa;
    xb = xb > width - 1 ? width - 1 : xb;
    int ya = yr < 0 ? 0 : yr;
    int yb = yr + 1 < 0 ? 0 : yr + 1;
    ya = ya > height - 1 ? height - 1 : ya;
    yb = yb > height - 1 ? height - 1 : yb;
    const std::size_t row_a = old_si(ya) * old_si(width);
    const std::size_t row_b = old_si(yb) * old_si(width);
    const float v00 = data[row_a + old_si(xa)];
    const float v10 = data[row_a + old_si(xb)];
    const float v01 = data[row_b + old_si(xa)];
    const float v11 = data[row_b + old_si(xb)];
    const float top = v00 * (1.0F - ax) + v10 * ax;
    const float bottom = v01 * (1.0F - ax) + v11 * ax;
    return top * (1.0F - ay) + bottom * ay;
}

double old_neighbour_cost(const NeighbourView& view, const float* ref, const double* dq,
                          const Eigen::Vector3d* mb, int n_samples, int n_base, int min_valid,
                          int& valid_out, bool& voted_out) {
    constexpr double kNoMatch = stereo::detail::kNoMatchCost;
    constexpr double kZEps = stereo::detail::kCameraZEps;
    double ref_sum = 0.0, ref_sq = 0.0, nb_sum = 0.0, nb_sq = 0.0, cross = 0.0;
    int valid_count = 0;
    int masked_count = 0;

    for (int k = 0; k < n_samples; ++k) {
        const double depth_q = dq[old_si(k)];
        if (!(depth_q > 0.0)) {
            continue;
        }
        if (view.mask == nullptr && valid_count + (n_samples - k) < min_valid) {
            valid_out = valid_count;
            voted_out = false;
            return kNoMatch;
        }
        const Eigen::Vector3d x_n = depth_q * mb[old_si(k)] + view.c;
        const double z_n = x_n.z();
        if (!(z_n > kZEps)) {
            continue;
        }
        double pixel[2] = {0.0, 0.0};
        const double p_cam[3] = {x_n.x(), x_n.y(), z_n};
        if (!try_project_point<double>(view.type, view.width, view.height, view.params, p_cam,
                                       pixel)) {
            continue;
        }
        const float sx = static_cast<float>(pixel[0] - 0.5);
        const float sy = static_cast<float>(pixel[1] - 0.5);
        if (sx < -0.5F || sy < -0.5F || sx > view.max_x + 0.5F || sy > view.max_y + 0.5F) {
            continue;
        }
        if (view.mask != nullptr &&
            view.mask[old_mask_pixel_index(view.width, view.height, sx, sy)] != 0) {
            ++masked_count;
            continue;
        }
        const double r = static_cast<double>(ref[old_si(k)]);
        const double m = static_cast<double>(
            old_sample_image(view.data, view.width, view.height, sx, sy));
        ref_sum += r;
        ref_sq += r * r;
        nb_sum += m;
        nb_sq += m * m;
        cross += r * m;
        ++valid_count;
    }

    valid_out = valid_count;
    int need = min_valid;
    if (view.mask != nullptr) {
        need = std::max(3, (3 * (n_base - masked_count) + 3) / 4);
    }
    voted_out = valid_count >= need;
    if (!voted_out) {
        return kNoMatch;
    }

    const double inv = 1.0 / static_cast<double>(valid_count);
    const double ref_mean = ref_sum * inv;
    const double nb_mean = nb_sum * inv;
    const double ref_var = std::max(0.0, ref_sq - ref_sum * ref_mean);
    const double nb_var = std::max(0.0, nb_sq - nb_sum * nb_mean);
    if (ref_var <= 1e-12 || nb_var <= 1e-12) {
        return kNoMatch;
    }
    const double covariance = cross - ref_sum * nb_mean;
    double z = covariance / std::sqrt(ref_var * nb_var);
    z = std::clamp(z, -1.0, 1.0);
    return 1.0 - z;
}

// ---- random scenes ----------------------------------------------------------

double uniform(std::mt19937& rng, double lo, double hi) {
    return lo + (hi - lo) * (static_cast<double>(rng() & 0xFFFFFFU) / 16777216.0);
}

struct ViewKit {
    FloatImage image;
    std::vector<std::uint8_t> mask;
    NeighbourView view;
};

enum class Lens { Plain, Radial, Full, Fisheye, Spherical };

ViewKit make_view(std::mt19937& rng, Lens lens, bool masked) {
    ViewKit kit;
    const int width = 64 + static_cast<int>(rng() % 17U);
    const int height = 48 + static_cast<int>(rng() % 13U);
    kit.image = FloatImage(width, height, 0.0F);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const double smooth = 0.5 + 0.3 * std::sin(0.31 * x + 0.17 * y) +
                                  0.15 * std::sin(0.11 * x - 0.43 * y);
            kit.image.at(x, y) = static_cast<float>(smooth + 0.05 * uniform(rng, -1.0, 1.0));
        }
    }
    Calibration calib = Calibration::initial(
        lens == Lens::Fisheye     ? CameraType::Fisheye
        : lens == Lens::Spherical ? CameraType::Spherical
                                  : CameraType::Frame,
        width, height, uniform(rng, 40.0, 70.0));
    if (lens == Lens::Radial || lens == Lens::Full) {
        calib.k1 = uniform(rng, -0.12, 0.12);
        calib.k2 = uniform(rng, -0.03, 0.03);
    }
    if (lens == Lens::Full) {
        calib.k3 = uniform(rng, -0.01, 0.01);
        calib.k4 = uniform(rng, -0.01, 0.01);
        calib.p1 = uniform(rng, -0.004, 0.004);
        calib.p2 = uniform(rng, -0.004, 0.004);
        calib.p3 = uniform(rng, -0.002, 0.002);
        calib.p4 = uniform(rng, -0.002, 0.002);
        calib.b1 = uniform(rng, -0.5, 0.5);
        calib.b2 = uniform(rng, -0.5, 0.5);
        calib.cx = uniform(rng, -2.0, 2.0);
        calib.cy = uniform(rng, -2.0, 2.0);
    }
    if (masked) {
        kit.mask.assign(static_cast<std::size_t>(width) * static_cast<std::size_t>(height), 0U);
        for (std::size_t i = 0; i < kit.mask.size(); ++i) {
            kit.mask[i] = (rng() % 7U == 0U) ? 1U : 0U;
        }
    }
    NeighbourView& v = kit.view;
    v.data = kit.image.pixels().data();
    v.width = width;
    v.height = height;
    v.max_x = static_cast<float>(width - 1);
    v.max_y = static_cast<float>(height - 1);
    v.type = calib.type;
    v.params[0] = calib.f;
    v.params[1] = calib.cx;
    v.params[2] = calib.cy;
    v.params[3] = calib.b1;
    v.params[4] = calib.b2;
    v.params[5] = calib.k1;
    v.params[6] = calib.k2;
    v.params[7] = calib.k3;
    v.params[8] = calib.k4;
    v.params[9] = calib.p1;
    v.params[10] = calib.p2;
    v.params[11] = calib.p3;
    v.params[12] = calib.p4;
    const double cx_shift = uniform(rng, -1.0, 1.0);
    const double cy_shift = uniform(rng, -1.0, 1.0);
    const double cz_shift = uniform(rng, -0.2, 0.2);
    v.c = Eigen::Vector3d(cx_shift, cy_shift, cz_shift);
    v.mask = masked ? kit.mask.data() : nullptr;
    return kit;
}

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof a) == 0; }

/// Compares every available tier with the definition over many random windows.
void check_lens(Lens lens, bool masked, std::uint32_t seed) {
    std::mt19937 rng(seed);
    const std::vector<CostIsa> isas = stereo::detail::cost_available_isas();
    ASSERT_FALSE(isas.empty());
    int votes = 0;
    int abstentions = 0;
    for (int trial = 0; trial < 400; ++trial) {
        ViewKit kit = make_view(rng, lens, masked);
        // Window sizes that are and are not a multiple of four lanes.
        static const int sizes[] = {36, 25, 37, 9, 4, 3, 1, 49};
        const int n = sizes[rng() % 8U];
        std::vector<float> ref(static_cast<std::size_t>(n));
        std::vector<double> dq(static_cast<std::size_t>(n));
        std::vector<Eigen::Vector3d> mb(static_cast<std::size_t>(n));
        const double spread = trial % 5 == 0 ? 1.4 : 0.35;  // some windows fall outside
        for (int k = 0; k < n; ++k) {
            const std::size_t i = static_cast<std::size_t>(k);
            ref[i] = static_cast<float>(uniform(rng, 0.0, 1.0));
            const bool behind = rng() % 11U == 0U;
            const double depth_behind = uniform(rng, -2.0, 0.0);
            const double depth_ahead = uniform(rng, 3.0, 12.0);
            dq[i] = behind ? depth_behind : depth_ahead;
            const double bx = uniform(rng, -spread, spread);
            const double by = uniform(rng, -spread, spread);
            const double bz = uniform(rng, 0.7, 1.1);
            mb[i] = Eigen::Vector3d(bx, by, bz);
        }
        if (trial % 7 == 0) {
            std::fill(ref.begin(), ref.end(), 0.25F);  // a flat reference window
        }
        std::vector<double> soa(static_cast<std::size_t>(3 * n));
        for (int k = 0; k < n; ++k) {
            const std::size_t i = static_cast<std::size_t>(k);
            soa[i] = mb[i].x();
            soa[static_cast<std::size_t>(n) + i] = mb[i].y();
            soa[2U * static_cast<std::size_t>(n) + i] = mb[i].z();
        }
        const int min_valid = (3 * n + 3) / 4;

        int old_valid = 0;
        bool old_voted = false;
        const double expected = old_neighbour_cost(kit.view, ref.data(), dq.data(), mb.data(), n, n,
                                                   min_valid, old_valid, old_voted);
        (old_voted ? votes : abstentions) += 1;
        for (const CostIsa isa : isas) {
            for (const bool with_soa : {true, false}) {
                bool voted = !old_voted;
                const double got = stereo::detail::neighbour_cost_for(isa)(
                    kit.view, ref.data(), dq.data(), mb.data(), with_soa ? soa.data() : nullptr, n,
                    n, min_valid, voted);
                ASSERT_EQ(voted, old_voted)
                    << stereo::detail::cost_isa_name(isa) << " trial " << trial << " n " << n;
                ASSERT_TRUE(same_bits(got, expected))
                    << stereo::detail::cost_isa_name(isa) << " trial " << trial << " n " << n
                    << ": " << got << " vs " << expected;
            }
        }
    }
    // The comparison is only worth anything if windows really vote and really
    // abstain.
    EXPECT_GT(votes, 0);
    EXPECT_GT(abstentions, 0);
}

TEST(PatchMatchKernels, PortableTierAlwaysAvailable) {
    const std::vector<CostIsa> isas = stereo::detail::cost_available_isas();
    ASSERT_FALSE(isas.empty());
    EXPECT_EQ(isas.front(), CostIsa::Portable);
}

TEST(PatchMatchKernels, CapSelectsTier) {
    const CostIsa previous = stereo::detail::cost_set_isa_cap(CostIsa::Portable);
    EXPECT_EQ(stereo::detail::cost_active_isa(), CostIsa::Portable);
    stereo::detail::cost_set_isa_cap(previous);
}

TEST(PatchMatchKernels, PlainFrameMatchesDefinition) { check_lens(Lens::Plain, false, 11U); }
TEST(PatchMatchKernels, RadialFrameMatchesDefinition) { check_lens(Lens::Radial, false, 12U); }
TEST(PatchMatchKernels, FullModelFrameMatchesDefinition) { check_lens(Lens::Full, false, 13U); }
TEST(PatchMatchKernels, FisheyeMatchesDefinition) { check_lens(Lens::Fisheye, false, 14U); }
TEST(PatchMatchKernels, SphericalMatchesDefinition) { check_lens(Lens::Spherical, false, 15U); }
TEST(PatchMatchKernels, MaskedFrameMatchesDefinition) { check_lens(Lens::Radial, true, 16U); }
TEST(PatchMatchKernels, MaskedPlainMatchesDefinition) { check_lens(Lens::Plain, true, 17U); }

// ---- whole searches ----------------------------------------------------------

struct SearchScene {
    std::vector<FloatImage> images;
    std::vector<stereo::PMView> views;  // reference first
};

SearchScene make_search_scene(bool distorted) {
    constexpr int kW = 96;
    constexpr int kH = 72;
    SearchScene scene;
    const Eigen::Vector3d centres[] = {{0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}, {-0.4, 0.2, 0.0},
                                       {0.1, -0.5, 0.1}};
    Calibration calib = Calibration::initial(CameraType::Frame, kW, kH, 90.0);
    if (distorted) {
        calib.k1 = -0.06;
        calib.k2 = 0.01;
        calib.p1 = 0.001;
        calib.p2 = -0.0008;
    }
    scene.images.reserve(4);
    for (const Eigen::Vector3d& c : centres) {
        // A textured plane two units ahead, seen from each centre.
        FloatImage image(kW, kH, 0.0F);
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const Eigen::Vector3d b = calib.unproject(Eigen::Vector2d(x + 0.5, y + 0.5));
                const double depth = (2.0 - c.z()) / b.z();
                const Eigen::Vector3d p = c + depth * b;
                image.at(x, y) = static_cast<float>(
                    0.5 + 0.25 * std::sin(7.1 * p.x() + 1.3) + 0.2 * std::sin(9.7 * p.y() - 0.4) +
                    0.1 * std::sin(13.0 * (p.x() + p.y())));
            }
        }
        scene.images.push_back(std::move(image));
    }
    for (std::size_t i = 0; i < 4; ++i) {
        stereo::PMView v;
        v.image = &scene.images[i];
        v.calibration = calib;
        v.R = Eigen::Matrix3d::Identity();
        v.t = -centres[i];
        scene.views.push_back(v);
    }
    return scene;
}

bool same_vector(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

void check_search(bool distorted) {
    SearchScene scene = make_search_scene(distorted);
    const std::vector<stereo::PMView> neighbours(scene.views.begin() + 1, scene.views.end());
    stereo::PatchMatchOptions options;
    options.depth_min = 1.0;
    options.depth_max = 4.0;
    options.window_radius = 3;
    options.window_step = 2;
    options.iterations = 4;
    options.pyramid_levels = 2;
    options.pyramid_min_size = 16;
    options.max_cost = 0.6;
    options.seed = 4242;

    const CostIsa previous = stereo::detail::cost_set_isa_cap(CostIsa::Portable);
    stereo::PatchMatchPhaseTimes times;
    options.phase_times = &times;
    const stereo::PatchMatchResult baseline =
        stereo::run_patch_match(scene.views.front(), neighbours, options);
    EXPECT_GT(times.evaluated.load(), 0);
    EXPECT_GT(times.sweeps_ns.load(), 0);
    options.phase_times = nullptr;

    // The search found something: otherwise the comparison proves little.
    std::size_t found = 0;
    for (const float d : baseline.depth) {
        found += d > 0.0F ? 1U : 0U;
    }
    EXPECT_GT(found, baseline.depth.size() / 10U);

    for (const CostIsa isa : stereo::detail::cost_available_isas()) {
        stereo::detail::cost_set_isa_cap(isa);
        const stereo::PatchMatchResult got =
            stereo::run_patch_match(scene.views.front(), neighbours, options);
        EXPECT_TRUE(same_vector(got.depth, baseline.depth)) << stereo::detail::cost_isa_name(isa);
        EXPECT_TRUE(same_vector(got.normals, baseline.normals))
            << stereo::detail::cost_isa_name(isa);
        EXPECT_TRUE(same_vector(got.cost, baseline.cost)) << stereo::detail::cost_isa_name(isa);
    }
    stereo::detail::cost_set_isa_cap(previous);
}

TEST(PatchMatchKernels, SearchIsIdenticalOnEveryTier) { check_search(false); }
TEST(PatchMatchKernels, DistortedSearchIsIdenticalOnEveryTier) { check_search(true); }

}  // namespace
}  // namespace alphashape
