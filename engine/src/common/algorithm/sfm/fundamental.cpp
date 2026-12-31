#include "common/algorithm/sfm/fundamental.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/SVD>

#include "base/utils/error.hpp"
#include "base/utils/portable_rng.hpp"

namespace alphashape::sfm {
namespace {

/// Isotropic Hartley normalization: translate the centroid to the origin and
/// scale the mean radial distance to sqrt(2). Returns the 3x3 transform T with
/// p_normalized = T * (x, y, 1).
Eigen::Matrix3d hartley_transform(const std::vector<Eigen::Vector2d>& points) {
    Eigen::Vector2d centroid = Eigen::Vector2d::Zero();
    for (const Eigen::Vector2d& p : points) centroid += p;
    centroid /= static_cast<double>(points.size());
    double mean_distance = 0.0;
    for (const Eigen::Vector2d& p : points) mean_distance += (p - centroid).norm();
    mean_distance /= static_cast<double>(points.size());
    const double scale = mean_distance > 1e-12 ? std::sqrt(2.0) / mean_distance : 1.0;
    Eigen::Matrix3d T;
    T << scale, 0.0, -scale * centroid.x(), 0.0, scale, -scale * centroid.y(), 0.0, 0.0, 1.0;
    return T;
}

/// Project a 3x3 matrix to the nearest rank-2 matrix (the fundamental constraint).
Eigen::Matrix3d enforce_rank_two(const Eigen::Matrix3d& m) {
    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(m, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Vector3d sv = svd.singularValues();
    sv(2) = 0.0;
    return svd.matrixU() * sv.asDiagonal() * svd.matrixV().transpose();
}

/// Linear eight-point solve from normalized points, returning a rank-2 matrix.
/// `rows` are the selected indices; a null matrix is returned when the system is
/// degenerate.
Eigen::Matrix3d fit_normalized(const std::vector<Eigen::Vector2d>& n1,
                               const std::vector<Eigen::Vector2d>& n2,
                               const std::vector<std::uint8_t>* mask) {
    std::size_t count = 0;
    if (mask == nullptr) {
        count = n1.size();
    } else {
        for (std::uint8_t v : *mask) count += v != 0 ? 1 : 0;
    }
    if (count < 8) {
        return Eigen::Matrix3d::Zero();
    }
    Eigen::MatrixXd A(static_cast<Eigen::Index>(count), 9);
    Eigen::Index row = 0;
    for (std::size_t i = 0; i < n1.size(); ++i) {
        if (mask != nullptr && (*mask)[i] == 0) continue;
        const double x1 = n1[i].x(), y1 = n1[i].y();
        const double x2 = n2[i].x(), y2 = n2[i].y();
        A.row(row++) << x1 * x2, y1 * x2, x2, x1 * y2, y1 * y2, y2, x1, y1, 1.0;
    }
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeFullV);
    const Eigen::VectorXd vec = svd.matrixV().col(8);
    Eigen::Matrix3d F;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            F(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) =
                vec(static_cast<Eigen::Index>(r * 3 + c));
        }
    }
    if (F.norm() < 1e-15) {
        return Eigen::Matrix3d::Zero();
    }
    return enforce_rank_two(F);
}

/// Eight-point solve on the samples n1[idx[j]], n2[idx[j]]. Builds the same
/// 8x9 system, in the same row order, as fit_normalized over the gathered
/// samples, without gathering them into temporary vectors first.
Eigen::Matrix3d fit_normalized_indexed(const std::vector<Eigen::Vector2d>& n1,
                                       const std::vector<Eigen::Vector2d>& n2,
                                       const std::array<std::size_t, 8>& idx) {
    Eigen::MatrixXd A(8, 9);
    for (std::size_t j = 0; j < 8; ++j) {
        const double x1 = n1[idx[j]].x(), y1 = n1[idx[j]].y();
        const double x2 = n2[idx[j]].x(), y2 = n2[idx[j]].y();
        A.row(static_cast<Eigen::Index>(j)) << x1 * x2, y1 * x2, x2, x1 * y2, y1 * y2, y2, x1, y1,
            1.0;
    }
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeFullV);
    const Eigen::VectorXd vec = svd.matrixV().col(8);
    Eigen::Matrix3d F;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            F(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) =
                vec(static_cast<Eigen::Index>(r * 3 + c));
        }
    }
    if (F.norm() < 1e-15) {
        return Eigen::Matrix3d::Zero();
    }
    return enforce_rank_two(F);
}

}  // namespace

double fundamental_error_px(const Eigen::Matrix3d& F, const Eigen::Vector2d& p1,
                            const Eigen::Vector2d& p2) {
    const Eigen::Vector3d h1(p1.x(), p1.y(), 1.0);
    const Eigen::Vector3d h2(p2.x(), p2.y(), 1.0);
    const Eigen::Vector3d l2 = F * h1;
    const Eigen::Vector3d l1 = F.transpose() * h2;
    const double n2 = std::hypot(l2.x(), l2.y());
    const double n1 = std::hypot(l1.x(), l1.y());
    double d2 = n2 > 1e-15 ? std::abs(h2.dot(l2)) / n2 : std::numeric_limits<double>::infinity();
    double d1 = n1 > 1e-15 ? std::abs(h1.dot(l1)) / n1 : std::numeric_limits<double>::infinity();
    return std::max(d1, d2);
}

FundamentalResult estimate_fundamental_ransac(const std::vector<Eigen::Vector2d>& p1,
                                              const std::vector<Eigen::Vector2d>& p2,
                                              const FundamentalOptions& options) {
    FundamentalResult result;
    if (p1.size() != p2.size()) {
        throw ValueError("estimate_fundamental_ransac: p1 and p2 size mismatch");
    }
    if (!(options.threshold_px > 0.0)) {
        throw ValueError("estimate_fundamental_ransac: threshold_px must be positive");
    }
    const std::size_t m = p1.size();
    result.inliers.assign(m, 0);
    if (m < 8) {
        return result;
    }

    const Eigen::Matrix3d T1 = hartley_transform(p1);
    const Eigen::Matrix3d T2 = hartley_transform(p2);
    std::vector<Eigen::Vector2d> n1(m), n2(m);
    std::vector<Eigen::Vector3d> h1(m), h2(m);
    for (std::size_t i = 0; i < m; ++i) {
        const Eigen::Vector3d a = T1 * Eigen::Vector3d(p1[i].x(), p1[i].y(), 1.0);
        const Eigen::Vector3d b = T2 * Eigen::Vector3d(p2[i].x(), p2[i].y(), 1.0);
        n1[i] = Eigen::Vector2d(a.x() / a.z(), a.y() / a.z());
        n2[i] = Eigen::Vector2d(b.x() / b.z(), b.y() / b.z());
        h1[i] = Eigen::Vector3d(p1[i].x(), p1[i].y(), 1.0);
        h2[i] = Eigen::Vector3d(p2[i].x(), p2[i].y(), 1.0);
    }

    const double threshold = options.threshold_px;
    // Scores F against every correspondence. Returns false, leaving count/sum
    // partial, as soon as even counting every remaining point as an inlier
    // could not reach `needed`: such a hypothesis can neither beat nor tie the
    // incumbent, so the search outcome is the same as scoring it in full.
    // The per-point arithmetic is the full scorer's; the second view's line is
    // only formed when the first view's distance is still under the threshold,
    // since the error is the larger of the two distances.
    const auto score = [&](const Eigen::Matrix3d& F, std::size_t needed, std::size_t& count,
                           double& sum, std::vector<std::uint8_t>& mask) {
        mask.assign(m, 0);
        count = 0;
        sum = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
            if (count + (m - i) < needed) return false;
            const Eigen::Vector3d l2 = F * h1[i];
            const double n1l = std::hypot(l2.x(), l2.y());
            if (n1l <= 1e-15) continue;
            const double d2 = std::abs(h2[i].dot(l2)) / n1l;
            if (d2 >= threshold) continue;
            const Eigen::Vector3d l1 = F.transpose() * h2[i];
            const double n2l = std::hypot(l1.x(), l1.y());
            if (n2l <= 1e-15) continue;
            const double e = std::max(d2, std::abs(h1[i].dot(l1)) / n2l);
            if (e < threshold) {
                mask[i] = 1;
                ++count;
                sum += e;
            }
        }
        return true;
    };

    std::mt19937_64 rng(options.seed);
    // Identity scratch for the resident sampler (restored after every draw).
    std::vector<std::size_t> order(m, 0);
    for (std::size_t i = 0; i < m; ++i) order[i] = i;
    std::vector<std::uint8_t> trial_mask;
    std::array<std::size_t, 8> idx{};
    Eigen::Matrix3d best_F = Eigen::Matrix3d::Zero();
    std::vector<std::uint8_t> best_mask(m, 0);
    std::size_t best_count = 0;
    double best_sum = std::numeric_limits<double>::infinity();
    int iterations = 0;
    int k = options.max_iterations;

    while (iterations < k && iterations < options.max_iterations) {
        ++iterations;
        std::size_t pool = m;
        if (options.progressive && iterations < options.max_iterations / 2) {
            const double t = static_cast<double>(iterations) /
                             static_cast<double>(std::max(1, options.max_iterations / 2));
            pool = std::min(m, 8 + static_cast<std::size_t>(t * static_cast<double>(m - 8)));
        }
        rng::distinct_indices_resident(rng, pool, 8, idx.data(), order.data());
        const Eigen::Matrix3d Fn = fit_normalized_indexed(n1, n2, idx);
        if (Fn.isZero(0.0)) continue;
        const Eigen::Matrix3d F = T2.transpose() * Fn * T1;
        std::size_t count = 0;
        double sum = 0.0;
        if (!score(F, best_count, count, sum, trial_mask)) continue;
        if (count > best_count || (count == best_count && sum < best_sum)) {
            best_count = count;
            best_sum = sum;
            best_F = F;
            best_mask.swap(trial_mask);
            const double w = static_cast<double>(count) / static_cast<double>(m);
            const double w8 = w * w * w * w * w * w * w * w;
            int needed = options.max_iterations;
            if (w8 >= 1.0 - 1e-12) {
                needed = options.min_iterations;
            } else if (w8 > 0.0) {
                const double kd =
                    std::ceil(std::log(1.0 - options.confidence) / std::log(1.0 - w8));
                needed = kd < static_cast<double>(options.min_iterations)
                             ? options.min_iterations
                             : (kd > static_cast<double>(options.max_iterations)
                                    ? options.max_iterations
                                    : static_cast<int>(kd));
            }
            k = needed;
        }
    }
    result.iterations = iterations;
    if (best_count == 0) {
        return result;
    }

    // Local refinement: up to three linear refits on the current inliers.
    Eigen::Matrix3d F = best_F;
    std::vector<std::uint8_t> inliers = best_mask;
    std::size_t count = best_count;
    double sum = best_sum;
    for (int round = 0; round < 3; ++round) {
        const Eigen::Matrix3d Fn = fit_normalized(n1, n2, &inliers);
        if (Fn.isZero(0.0)) break;
        const Eigen::Matrix3d refit = T2.transpose() * Fn * T1;
        std::size_t new_count = 0;
        double new_sum = 0.0;
        std::vector<std::uint8_t> new_mask;
        score(refit, 0, new_count, new_sum, new_mask);
        if (new_count < count || (new_count == count && !(new_sum < sum))) break;
        F = refit;
        inliers = std::move(new_mask);
        const bool same = new_count == count;
        count = new_count;
        sum = new_sum;
        if (same) break;
    }

    result.F = F;
    result.inliers = std::move(inliers);
    result.inlier_count = count;
    result.success = count >= 8;
    return result;
}

}  // namespace alphashape::sfm
