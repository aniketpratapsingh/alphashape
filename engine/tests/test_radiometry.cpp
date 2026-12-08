// test_radiometry.cpp -- per-view affine levelling (gain and offset by RANSAC).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "base/utils/portable_rng.hpp"
#include "common/algorithm/texture/radiometry.hpp"

namespace alphashape {
namespace texturing {
namespace {

/// View v reads gain[v] * base + offset[v] of a surface value `base`.
struct Truth {
    std::vector<double> gain;
    std::vector<double> offset;
};

/// `per_pair` samples for every view pair; `outlier_fraction` of the readings in
/// view b are replaced by a random grey.
std::vector<RadiometrySample> make_samples(const Truth& truth, int per_pair,
                                           double outlier_fraction, std::uint32_t seed) {
    std::mt19937 engine(seed);
    std::vector<RadiometrySample> samples;
    const std::size_t n = truth.gain.size();
    for (std::size_t a = 0; a < n; ++a) {
        for (std::size_t b = a + 1; b < n; ++b) {
            for (int k = 0; k < per_pair; ++k) {
                const double u = rng::unit_interval(engine);
                const double base = 30.0 + 150.0 * u;
                RadiometrySample s;
                s.a = static_cast<std::int32_t>(a);
                s.b = static_cast<std::int32_t>(b);
                s.ca = static_cast<float>(truth.gain[a] * base + truth.offset[a]);
                s.cb = static_cast<float>(truth.gain[b] * base + truth.offset[b]);
                const double pick = rng::unit_interval(engine);
                if (pick < outlier_fraction) {
                    const double junk = rng::unit_interval(engine);
                    s.cb = static_cast<float>(255.0 * junk);
                }
                samples.push_back(s);
            }
        }
    }
    return samples;
}

/// Largest relative spread of gain[v] * level[v].gain over the views.
double gain_spread(const Truth& truth, const std::vector<AffineLevel>& levels) {
    double lo = 1e9;
    double hi = -1e9;
    for (std::size_t v = 0; v < levels.size(); ++v) {
        const double m = truth.gain[v] * levels[v].gain;
        lo = std::min(lo, m);
        hi = std::max(hi, m);
    }
    return (hi - lo) / (0.5 * (hi + lo));
}

}  // namespace

TEST(Radiometry, RecoversKnownGain) {
    const Truth truth{{0.8, 1.0, 1.25}, {0.0, 0.0, 0.0}};
    const std::vector<RadiometrySample> samples = make_samples(truth, 300, 0.0, 7U);
    const std::vector<AffineLevel> levels = solve_radiometry(3, samples, RadiometryOptions{});
    ASSERT_EQ(levels.size(), 3U);
    // After levelling, every view reads the same scale: the product of the true
    // exposure and the recovered gain agrees across views within 2%.
    EXPECT_LT(gain_spread(truth, levels), 0.02);
    // Mean gain of the observed views stays at 1.
    EXPECT_NEAR((levels[0].gain + levels[1].gain + levels[2].gain) / 3.0, 1.0, 0.02);
    // Offsets stay near zero when there is none.
    for (const AffineLevel& level : levels) {
        EXPECT_LT(std::abs(level.offset), 2.0);
    }
}

TEST(Radiometry, RecoversOffset) {
    const Truth truth{{0.9, 1.1, 1.0}, {12.0, -8.0, 0.0}};
    const std::vector<RadiometrySample> samples = make_samples(truth, 300, 0.0, 11U);
    const std::vector<AffineLevel> levels = solve_radiometry(3, samples, RadiometryOptions{});
    // The corrected readings of one surface value agree across views.
    for (double base : {50.0, 100.0, 150.0}) {
        double lo = 1e9;
        double hi = -1e9;
        for (std::size_t v = 0; v < 3; ++v) {
            const double reading = truth.gain[v] * base + truth.offset[v];
            const double corrected = levels[v].gain * reading + levels[v].offset;
            lo = std::min(lo, corrected);
            hi = std::max(hi, corrected);
        }
        EXPECT_LT(hi - lo, 2.0) << "base " << base;
    }
}

TEST(Radiometry, RejectsOutliers) {
    const Truth truth{{0.8, 1.0, 1.25}, {0.0, 0.0, 0.0}};
    const std::vector<RadiometrySample> samples = make_samples(truth, 400, 0.30, 21U);
    const std::vector<AffineLevel> levels = solve_radiometry(3, samples, RadiometryOptions{});
    EXPECT_LT(gain_spread(truth, levels), 0.03);
}

TEST(Radiometry, SingleViewIsIdentity) {
    const std::vector<AffineLevel> alone = solve_radiometry(1, {}, RadiometryOptions{});
    ASSERT_EQ(alone.size(), 1U);
    EXPECT_EQ(alone[0].gain, 1.0);
    EXPECT_EQ(alone[0].offset, 0.0);

    // A view that shares no sample with another keeps the identity too.
    const Truth truth{{0.8, 1.0}, {0.0, 0.0}};
    const std::vector<RadiometrySample> samples = make_samples(truth, 100, 0.0, 3U);
    const std::vector<AffineLevel> three = solve_radiometry(3, samples, RadiometryOptions{});
    EXPECT_EQ(three[2].gain, 1.0);
    EXPECT_EQ(three[2].offset, 0.0);
}

TEST(Radiometry, IsDeterministic) {
    const Truth truth{{0.8, 1.0, 1.25}, {0.0, 5.0, 0.0}};
    const std::vector<RadiometrySample> samples = make_samples(truth, 200, 0.2, 5U);
    const std::vector<AffineLevel> first = solve_radiometry(3, samples, RadiometryOptions{});
    const std::vector<AffineLevel> second = solve_radiometry(3, samples, RadiometryOptions{});
    for (std::size_t v = 0; v < 3; ++v) {
        EXPECT_EQ(first[v].gain, second[v].gain);
        EXPECT_EQ(first[v].offset, second[v].offset);
    }
}

}  // namespace texturing
}  // namespace alphashape
