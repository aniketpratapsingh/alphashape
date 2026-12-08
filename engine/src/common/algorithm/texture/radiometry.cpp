#include "common/algorithm/texture/radiometry.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <random>

#include <Eigen/Core>
#include <Eigen/Dense>

#include "base/utils/portable_rng.hpp"

namespace alphashape::texturing {
namespace {

constexpr double kSlopeMin = 0.25;
constexpr double kSlopeMax = 4.0;
/// Two hypothesis points closer than this in x give a noisy slope.
constexpr double kMinSpread = 0.05;
constexpr double kGainMin = 0.5;
constexpr double kGainMax = 2.0;
/// Offset limit on the 0..1 scale (64 grey levels).
constexpr double kOffsetLimit = 0.25;
/// Weight of the prior pulling every (gain, offset) toward (1, 0).
constexpr double kPrior = 1e-5;

/// Least-squares line through the points whose flag is set. False when the x
/// spread is too small to define a slope.
bool refit_line(const std::vector<std::pair<double, double>>& pts,
                const std::vector<std::uint8_t>& flag, double& gain, double& offset) {
    double n = 0.0;
    double sx = 0.0;
    double sy = 0.0;
    double sxx = 0.0;
    double sxy = 0.0;
    for (std::size_t i = 0; i < pts.size(); ++i) {
        if (flag[i] == 0) {
            continue;
        }
        n += 1.0;
        sx += pts[i].first;
        sy += pts[i].second;
        sxx += pts[i].first * pts[i].first;
        sxy += pts[i].first * pts[i].second;
    }
    if (n < 2.0) {
        return false;
    }
    const double det = n * sxx - sx * sx;
    if (det < 1e-9 * n * n) {
        return false;
    }
    gain = (n * sxy - sx * sy) / det;
    offset = (sy - gain * sx) / n;
    return true;
}

std::size_t mark_inliers(const std::vector<std::pair<double, double>>& pts, double gain,
                         double offset, double half_band, std::vector<std::uint8_t>& flag) {
    std::size_t count = 0;
    flag.assign(pts.size(), 0);
    for (std::size_t i = 0; i < pts.size(); ++i) {
        const double residual = pts[i].second - (gain * pts[i].first + offset);
        if (std::abs(residual) <= half_band) {
            flag[i] = 1;
            ++count;
        }
    }
    return count;
}

}  // namespace

LineFit fit_affine_ransac(const std::vector<std::pair<double, double>>& points,
                          double half_band, int iterations, std::size_t min_inliers,
                          std::uint32_t seed) {
    LineFit best;
    const std::size_t n = points.size();
    if (n < 2 || n < min_inliers) {
        return best;
    }
    std::mt19937 engine(seed);
    std::vector<std::uint8_t> flag;
    double best_gain = 1.0;
    double best_offset = 0.0;
    std::size_t best_count = 0;
    for (int it = 0; it < iterations; ++it) {
        const std::size_t i = rng::index_below(engine, n);
        const std::size_t j = rng::index_below(engine, n);
        const double dx = points[j].first - points[i].first;
        if (std::abs(dx) < kMinSpread) {
            continue;
        }
        const double gain = (points[j].second - points[i].second) / dx;
        if (!(gain >= kSlopeMin && gain <= kSlopeMax)) {
            continue;
        }
        const double offset = points[i].second - gain * points[i].first;
        const std::size_t count = mark_inliers(points, gain, offset, half_band, flag);
        if (count > best_count) {
            best_count = count;
            best_gain = gain;
            best_offset = offset;
        }
    }
    if (best_count < min_inliers || best_count < 2) {
        return best;
    }
    // Polish: least squares on the inliers, re-select, twice.
    mark_inliers(points, best_gain, best_offset, half_band, flag);
    for (int round = 0; round < 2; ++round) {
        double g = 0.0;
        double o = 0.0;
        if (!refit_line(points, flag, g, o) || !(g >= kSlopeMin && g <= kSlopeMax)) {
            break;
        }
        best_gain = g;
        best_offset = o;
        mark_inliers(points, best_gain, best_offset, half_band, flag);
    }
    best.inlier_count = mark_inliers(points, best_gain, best_offset, half_band, flag);
    if (best.inlier_count < min_inliers) {
        best.inlier_count = 0;
        return best;
    }
    best.valid = true;
    best.gain = best_gain;
    best.offset = best_offset;
    best.inlier = flag;
    return best;
}

std::vector<AffineLevel> solve_radiometry(std::size_t view_count,
                                          const std::vector<RadiometrySample>& samples,
                                          const RadiometryOptions& options) {
    std::vector<AffineLevel> levels(view_count);
    if (view_count < 2 || samples.empty()) {
        return levels;
    }

    // Group by ordered view pair (a < b), reading x from a and y from b.
    std::map<std::pair<int, int>, std::vector<std::pair<double, double>>> pairs;
    for (const RadiometrySample& s : samples) {
        if (s.a == s.b || s.a < 0 || s.b < 0 || static_cast<std::size_t>(s.a) >= view_count ||
            static_cast<std::size_t>(s.b) >= view_count) {
            continue;
        }
        const double x = static_cast<double>(s.ca) / 255.0;
        const double y = static_cast<double>(s.cb) / 255.0;
        if (s.a < s.b) {
            pairs[{s.a, s.b}].emplace_back(x, y);
        } else {
            pairs[{s.b, s.a}].emplace_back(y, x);
        }
    }

    const std::size_t n = view_count;
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(2 * n),
                                              static_cast<Eigen::Index>(2 * n));
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(2 * n));
    std::vector<std::uint8_t> observed(n, 0);
    const double half_band = options.tolerance * 0.5;
    const auto min_inliers = static_cast<std::size_t>(std::max(2, options.min_pair_samples));

    for (auto& entry : pairs) {
        std::vector<std::pair<double, double>>& pts = entry.second;
        const auto cap = static_cast<std::size_t>(std::max(2, options.max_pair_samples));
        if (pts.size() > cap) {
            std::vector<std::pair<double, double>> thinned;
            thinned.reserve(cap);
            for (std::size_t k = 0; k < cap; ++k) {
                thinned.push_back(pts[k * pts.size() / cap]);
            }
            pts.swap(thinned);
        }
        const auto seed = options.seed + static_cast<std::uint32_t>(entry.first.first) * 7919U +
                          static_cast<std::uint32_t>(entry.first.second) * 104729U;
        const LineFit fit =
            fit_affine_ransac(pts, half_band, options.iterations, min_inliers, seed);
        if (!fit.valid) {
            continue;
        }
        const auto a = static_cast<Eigen::Index>(entry.first.first);
        const auto b = static_cast<Eigen::Index>(entry.first.second);
        const auto ga = a;
        const auto oa = static_cast<Eigen::Index>(n) + a;
        const auto gb = b;
        const auto ob = static_cast<Eigen::Index>(n) + b;
        // Each pair carries the same total weight, however many samples it has.
        const double w = 1.0 / static_cast<double>(fit.inlier_count);
        for (std::size_t k = 0; k < pts.size(); ++k) {
            if (fit.inlier[k] == 0) {
                continue;
            }
            const double x = pts[k].first;
            const double y = pts[k].second;
            // Residual row: g_a x + o_a - g_b y - o_b.
            const Eigen::Index idx[4] = {ga, oa, gb, ob};
            const double coef[4] = {x, 1.0, -y, -1.0};
            for (int p = 0; p < 4; ++p) {
                for (int q = 0; q < 4; ++q) {
                    A(idx[p], idx[q]) += w * coef[p] * coef[q];
                }
            }
        }
        observed[static_cast<std::size_t>(a)] = 1;
        observed[static_cast<std::size_t>(b)] = 1;
    }

    for (std::size_t v = 0; v < n; ++v) {
        const auto g = static_cast<Eigen::Index>(v);
        const auto o = static_cast<Eigen::Index>(n + v);
        A(g, g) += kPrior;
        rhs(g) += kPrior;  // prior gain 1
        A(o, o) += kPrior;  // prior offset 0
    }
    const Eigen::VectorXd sol = A.ldlt().solve(rhs);

    double gain_sum = 0.0;
    std::size_t gain_count = 0;
    for (std::size_t v = 0; v < n; ++v) {
        if (observed[v] != 0) {
            gain_sum += sol(static_cast<Eigen::Index>(v));
            ++gain_count;
        }
    }
    if (gain_count == 0 || !(gain_sum > 0.0)) {
        return levels;
    }
    const double inv_mean = static_cast<double>(gain_count) / gain_sum;
    for (std::size_t v = 0; v < n; ++v) {
        if (observed[v] == 0) {
            continue;
        }
        const double g = sol(static_cast<Eigen::Index>(v)) * inv_mean;
        const double o = sol(static_cast<Eigen::Index>(n + v)) * inv_mean;
        levels[v].gain = std::clamp(g, kGainMin, kGainMax);
        levels[v].offset = std::clamp(o, -kOffsetLimit, kOffsetLimit) * 255.0;
    }
    return levels;
}

}  // namespace alphashape::texturing
