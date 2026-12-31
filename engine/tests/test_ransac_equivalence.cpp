// test_ransac_equivalence.cpp -- the optimised pair-verification RANSAC loops
// (fundamental and essential) must pick exactly the model, inlier set and
// iteration count of the straightforward loops they replaced.
//
// The reference_* functions below are verbatim copies of the earlier
// implementations (full scoring of every hypothesis, per-iteration
// allocations, full scratch re-initialisation in the sampler).

#include "common/algorithm/sfm/essential.hpp"
#include "common/algorithm/sfm/five_point.hpp"
#include "common/algorithm/sfm/fundamental.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <Eigen/SVD>
#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "base/utils/portable_rng.hpp"

namespace sfm = alphashape::sfm;
namespace rng = alphashape::rng;

namespace {

using alphashape::ValueError;
using sfm::EssentialResult;
using sfm::FundamentalOptions;
using sfm::FundamentalResult;
using sfm::RansacOptions;
using sfm::RelativePose;

// ---- reference fundamental implementation ---------------------------------
/// Isotropic Hartley normalization: translate the centroid to the origin and
/// scale the mean radial distance to sqrt(2). Returns the 3x3 transform T with
/// p_normalized = T * (x, y, 1).
Eigen::Matrix3d ref_hartley_transform(const std::vector<Eigen::Vector2d>& points) {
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
Eigen::Matrix3d ref_enforce_rank_two(const Eigen::Matrix3d& m) {
    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(m, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Vector3d sv = svd.singularValues();
    sv(2) = 0.0;
    return svd.matrixU() * sv.asDiagonal() * svd.matrixV().transpose();
}

/// Linear eight-point solve from normalized points, returning a rank-2 matrix.
/// `rows` are the selected indices; a null matrix is returned when the system is
/// degenerate.
Eigen::Matrix3d ref_fit_normalized(const std::vector<Eigen::Vector2d>& n1,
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
    return ref_enforce_rank_two(F);
}


sfm::FundamentalResult reference_fundamental_ransac(const std::vector<Eigen::Vector2d>& p1,
                                              const std::vector<Eigen::Vector2d>& p2,
                                              const FundamentalOptions& options) {
    FundamentalResult result;
    if (p1.size() != p2.size()) {
        throw ValueError("reference_fundamental_ransac: p1 and p2 size mismatch");
    }
    if (!(options.threshold_px > 0.0)) {
        throw ValueError("reference_fundamental_ransac: threshold_px must be positive");
    }
    const std::size_t m = p1.size();
    result.inliers.assign(m, 0);
    if (m < 8) {
        return result;
    }

    const Eigen::Matrix3d T1 = ref_hartley_transform(p1);
    const Eigen::Matrix3d T2 = ref_hartley_transform(p2);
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
    const auto score = [&](const Eigen::Matrix3d& F, std::size_t& count, double& sum,
                           std::vector<std::uint8_t>& mask) {
        mask.assign(m, 0);
        count = 0;
        sum = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
            const Eigen::Vector3d l2 = F * h1[i];
            const Eigen::Vector3d l1 = F.transpose() * h2[i];
            const double n1l = std::hypot(l2.x(), l2.y());
            const double n2l = std::hypot(l1.x(), l1.y());
            if (n1l <= 1e-15 || n2l <= 1e-15) continue;
            const double e = std::max(std::abs(h2[i].dot(l2)) / n1l,
                                      std::abs(h1[i].dot(l1)) / n2l);
            if (e < threshold) {
                mask[i] = 1;
                ++count;
                sum += e;
            }
        }
    };

    std::mt19937_64 rng(options.seed);
    std::vector<std::size_t> order(m, 0);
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
        rng::distinct_indices(rng, pool, 8, idx.data(), order.data());
        std::vector<Eigen::Vector2d> s1(8), s2(8);
        for (int j = 0; j < 8; ++j) {
            s1[static_cast<std::size_t>(j)] = n1[idx[static_cast<std::size_t>(j)]];
            s2[static_cast<std::size_t>(j)] = n2[idx[static_cast<std::size_t>(j)]];
        }
        const Eigen::Matrix3d Fn = ref_fit_normalized(s1, s2, nullptr);
        if (Fn.isZero(0.0)) continue;
        const Eigen::Matrix3d F = T2.transpose() * Fn * T1;
        std::size_t count = 0;
        double sum = 0.0;
        std::vector<std::uint8_t> mask;
        score(F, count, sum, mask);
        if (count > best_count || (count == best_count && sum < best_sum)) {
            best_count = count;
            best_sum = sum;
            best_F = F;
            best_mask = mask;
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
        auto n1_sub = n1;
        auto n2_sub = n2;
        const Eigen::Matrix3d Fn = ref_fit_normalized(n1_sub, n2_sub, &inliers);
        if (Fn.isZero(0.0)) break;
        const Eigen::Matrix3d refit = T2.transpose() * Fn * T1;
        std::size_t new_count = 0;
        double new_sum = 0.0;
        std::vector<std::uint8_t> new_mask;
        score(refit, new_count, new_sum, new_mask);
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



// ---- reference essential implementation -----------------------------------
// Project an arbitrary 3x3 to the nearest essential matrix: force the two
// (equal) nonzero singular values and a zero third, per H&Z Ch. 9.
Eigen::Matrix3d ref_project_to_essential(const Eigen::Matrix3d& m) {
    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(m, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d U = svd.matrixU();
    Eigen::Matrix3d V = svd.matrixV();
    const Eigen::Vector3d sv = svd.singularValues();
    const double mean = (sv(0) + sv(1)) * 0.5;
    Eigen::Matrix3d d = Eigen::Matrix3d::Zero();
    d(0, 0) = mean;
    d(1, 1) = mean;
    if (U.determinant() * V.determinant() < 0.0) {
        d(2, 2) = 0.0;
        d(0, 0) = -mean;  // keep E = U diag V^T a valid essential matrix (det fix)
    }
    return U * d * V.transpose();
}

// Linear least-squares essential matrix from >= 8 correspondences: rows are
// kron(b2, b1) == row-major vec(b2 * b1^T), matching five_point.cpp's ordering.
Eigen::Matrix3d ref_fit_essential_linear(const std::vector<Eigen::Vector3d>& b1,
                                     const std::vector<Eigen::Vector3d>& b2,
                                     const std::vector<std::uint8_t>& inliers) {
    const Eigen::Index n = static_cast<Eigen::Index>(b1.size());
    // Size A to the actual number of inlier rows. Allocating it at the input
    // size and filling only the inlier rows would leave the trailing rows
    // uninitialised, and JacobiSVD below would read that garbage: the smallest
    // right singular vector is then process-dependent (heap/ASLR), which broke
    // run-to-run determinism.
    Eigen::Index rows = 0;
    for (Eigen::Index i = 0; i < n; ++i) {
        rows += inliers[static_cast<std::size_t>(i)] != 0 ? 1 : 0;
    }
    if (rows < 8) {
        return Eigen::Matrix3d::Zero();
    }
    Eigen::MatrixXd A(rows, 9);
    Eigen::Index row = 0;
    for (Eigen::Index i = 0; i < n; ++i) {
        const auto s = static_cast<std::size_t>(i);
        if (inliers[s] == 0) {
            continue;
        }
        for (int u = 0; u < 3; ++u) {
            for (int v = 0; v < 3; ++v) {
                A(row, static_cast<Eigen::Index>(u * 3 + v)) =
                    b2[s](static_cast<Eigen::Index>(u)) * b1[s](static_cast<Eigen::Index>(v));
            }
        }
        ++row;
    }
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeFullV);
    const Eigen::VectorXd vec = svd.matrixV().col(8);
    Eigen::Matrix3d E;
    for (int u = 0; u < 3; ++u) {
        for (int v = 0; v < 3; ++v) {
            E(static_cast<Eigen::Index>(u), static_cast<Eigen::Index>(v)) =
                vec(static_cast<Eigen::Index>(u * 3 + v));
        }
    }
    return ref_project_to_essential(E);
}


sfm::EssentialResult reference_essential_ransac(const std::vector<Eigen::Vector3d>& b1,
                                          const std::vector<Eigen::Vector3d>& b2,
                                          const RansacOptions& options) {
    EssentialResult result;
    if (b1.size() != b2.size()) {
        throw ValueError("reference_essential_ransac: b1 and b2 size mismatch");
    }
    if (options.threshold_rad <= 0.0) {
        throw ValueError("reference_essential_ransac: threshold_rad must be positive");
    }
    const std::size_t m = b1.size();
    result.inliers.assign(m, 0);
    if (m < 5) {
        return result;  // success stays false
    }

    const double thresh = options.threshold_rad;
    const int max_iter = options.max_iterations;
    const int min_iter = options.min_iterations;
    const double conf = options.confidence;

    std::mt19937_64 rng(options.seed);

    const auto run_model = [&](const Eigen::Matrix3d& E, std::size_t& count,
                               double& sum_err) -> std::vector<std::uint8_t> {
        std::vector<std::uint8_t> inl(m, 0);
        count = 0;
        sum_err = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
            const double e = sfm::epipolar_angle_error(E, b1[i], b2[i]);
            if (e < thresh) {
                inl[i] = 1;
                ++count;
                sum_err += e;
            }
        }
        return inl;
    };

    Eigen::Matrix3d best_E = Eigen::Matrix3d::Zero();
    std::vector<std::uint8_t> best_inliers(m, 0);
    std::size_t best_count = 0;
    double best_sum = std::numeric_limits<double>::infinity();
    int iterations = 0;
    int k = max_iter;  // required iterations, adaptively updated

    // Portable sampling: std::uniform_int_distribution's algorithm is
    // implementation-defined, so the same seed drew different samples under
    // libstdc++ and libc++ (see base/utils/portable_rng.hpp).
    std::vector<std::size_t> order(m, 0);

    while (iterations < k && iterations < max_iter) {
        ++iterations;
        std::array<std::size_t, 5> idx{};
        rng::distinct_indices(rng, m, 5, idx.data(), order.data());
        std::array<Eigen::Vector3d, 5> s1{};
        std::array<Eigen::Vector3d, 5> s2{};
        for (int j = 0; j < 5; ++j) {
            const std::size_t s = idx[static_cast<std::size_t>(j)];
            s1[static_cast<std::size_t>(j)] = b1[s];
            s2[static_cast<std::size_t>(j)] = b2[s];
        }

        const std::vector<Eigen::Matrix3d> models = sfm::five_point(s1, s2);
        for (const Eigen::Matrix3d& E : models) {
            std::size_t count = 0;
            double sum_err = 0.0;
            std::vector<std::uint8_t> inl = run_model(E, count, sum_err);
            const bool better =
                count > best_count || (count == best_count && sum_err < best_sum);
            if (count > 0 && better) {
                best_count = count;
                best_sum = sum_err;
                best_E = E;
                best_inliers = inl;

                const double w = static_cast<double>(count) / static_cast<double>(m);
                const double w5 = w * w * w * w * w;
                if (w5 >= 1.0 - 1e-12) {
                    k = min_iter;
                } else if (w5 <= 0.0) {
                    k = max_iter;
                } else {
                    const double denom = std::log(1.0 - w5);
                    const double num = std::log(1.0 - conf);
                    const double kd = std::ceil(num / denom);
                    if (kd < static_cast<double>(min_iter)) {
                        k = min_iter;
                    } else if (kd > static_cast<double>(max_iter)) {
                        k = max_iter;
                    } else {
                        k = static_cast<int>(kd);
                    }
                }
            }
        }
    }
    result.iterations = iterations;

    if (best_count == 0) {
        return result;  // success stays false
    }
    result.E = best_E;
    result.inliers = best_inliers;

    // Local refinement: up to 3 rounds of linear refit on the current inliers.
    for (int round = 0; round < 3; ++round) {
        std::size_t prev = 0;
        for (std::uint8_t v : result.inliers) {
            prev += v;
        }
        if (prev < 8) {
            break;
        }
        const Eigen::Matrix3d refit = ref_fit_essential_linear(b1, b2, result.inliers);
        if (refit.isZero(0.0)) {
            break;
        }
        std::size_t count = 0;
        double sum_err = 0.0;
        std::vector<std::uint8_t> inl = run_model(refit, count, sum_err);
        if (count >= prev) {
            result.E = refit;
            result.inliers = inl;
        }
    }

    // Pose from the final essential matrix, then cheirality-consistent cleanup.
    const std::optional<RelativePose> pose =
        sfm::decompose_essential(result.E, b1, b2, &result.inliers);
    if (!pose.has_value()) {
        return result;  // success stays false
    }
    result.pose = *pose;

    std::size_t final_count = 0;
    for (std::size_t i = 0; i < m; ++i) {
        if (result.inliers[i] == 0) {
            continue;
        }
        const std::optional<Eigen::Vector3d> x =
            sfm::triangulate(result.pose, b1[i], b2[i]);
        if (!x.has_value()) {
            ++final_count;  // low parallax: keep as an inlier
            continue;
        }
        const Eigen::Vector3d x2 = result.pose.R * (*x) + result.pose.t;
        if (x->dot(b1[i]) > 0.0 && x2.dot(b2[i]) > 0.0) {
            ++final_count;
        } else {
            result.inliers[i] = 0;
        }
    }
    result.inlier_count = final_count;
    result.success = final_count >= 5;
    return result;
}



}  // namespace

namespace {

struct Scene {
    std::vector<Eigen::Vector2d> p1, p2;
    std::vector<Eigen::Vector3d> b1, b2;
};

/// Two views of a rough 3D cloud at the given pixel noise, followed by
/// `outliers` random correspondences; the order is shuffled by `shuffle_seed`
/// (0 keeps true matches first, as a best-first ordering would).
Scene make_scene(std::size_t true_matches, std::size_t outliers, double noise_px,
                 std::uint64_t seed, bool interleave) {
    std::mt19937_64 gen(seed);
    const auto u = [&gen]() { return rng::unit_interval(gen); };
    const auto nd = [&gen]() { return rng::normal(gen); };
    const double focal = 800.0, cx = 320.0, cy = 240.0;
    const Eigen::Matrix3d R =
        Eigen::AngleAxisd(0.12, Eigen::Vector3d::UnitX()).toRotationMatrix() *
        Eigen::AngleAxisd(0.20, Eigen::Vector3d::UnitY()).toRotationMatrix();
    const Eigen::Vector3d t(1.5, 0.3, 0.1);
    const auto project = [&](const Eigen::Matrix3d& Rm, const Eigen::Vector3d& tv,
                             const Eigen::Vector3d& X) {
        const Eigen::Vector3d c = Rm * X + tv;
        return Eigen::Vector2d(focal * c.x() / c.z() + cx, focal * c.y() / c.z() + cy);
    };
    Scene scene;
    const auto add = [&](const Eigen::Vector2d& a, const Eigen::Vector2d& b) {
        scene.p1.push_back(a);
        scene.p2.push_back(b);
        scene.b1.push_back(Eigen::Vector3d((a.x() - cx) / focal, (a.y() - cy) / focal, 1.0).normalized());
        scene.b2.push_back(Eigen::Vector3d((b.x() - cx) / focal, (b.y() - cy) / focal, 1.0).normalized());
    };
    std::vector<std::pair<Eigen::Vector2d, Eigen::Vector2d>> all;
    for (std::size_t i = 0; i < true_matches; ++i) {
        const double xr = u();
        const double yr = u();
        const double zr = u();
        const Eigen::Vector3d X((xr - 0.5) * 6.0, (yr - 0.5) * 4.0, 8.0 + 6.0 * zr);
        const double na0 = nd();
        const double na1 = nd();
        const double nb0 = nd();
        const double nb1 = nd();
        const Eigen::Vector2d a =
            project(Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), X) +
            Eigen::Vector2d(na0, na1) * noise_px;
        const Eigen::Vector2d b = project(R, t, X) + Eigen::Vector2d(nb0, nb1) * noise_px;
        all.emplace_back(a, b);
    }
    std::vector<std::pair<Eigen::Vector2d, Eigen::Vector2d>> bad;
    for (std::size_t i = 0; i < outliers; ++i) {
        const double r0 = u();
        const double r1 = u();
        const double r2 = u();
        const double r3 = u();
        bad.emplace_back(Eigen::Vector2d(r0 * 640.0, r1 * 480.0),
                         Eigen::Vector2d(r2 * 640.0, r3 * 480.0));
    }
    if (interleave) {
        std::vector<std::pair<Eigen::Vector2d, Eigen::Vector2d>> mixed = all;
        mixed.insert(mixed.end(), bad.begin(), bad.end());
        for (std::size_t i = mixed.size(); i > 1; --i) {  // Fisher-Yates
            std::swap(mixed[i - 1], mixed[rng::index_below(gen, i)]);
        }
        all = mixed;
    } else {
        all.insert(all.end(), bad.begin(), bad.end());
    }
    for (const auto& pr : all) add(pr.first, pr.second);
    return scene;
}

void expect_same(const FundamentalResult& a, const FundamentalResult& b) {
    EXPECT_EQ(a.success, b.success);
    EXPECT_EQ(a.iterations, b.iterations);
    EXPECT_EQ(a.inlier_count, b.inlier_count);
    EXPECT_EQ(a.inliers, b.inliers);
    for (int i = 0; i < 9; ++i) EXPECT_EQ(a.F.data()[i], b.F.data()[i]);
}

void expect_same(const EssentialResult& a, const EssentialResult& b) {
    EXPECT_EQ(a.success, b.success);
    EXPECT_EQ(a.iterations, b.iterations);
    EXPECT_EQ(a.inlier_count, b.inlier_count);
    EXPECT_EQ(a.inliers, b.inliers);
    for (int i = 0; i < 9; ++i) {
        EXPECT_EQ(a.E.data()[i], b.E.data()[i]);
        EXPECT_EQ(a.pose.R.data()[i], b.pose.R.data()[i]);
    }
    for (int i = 0; i < 3; ++i) EXPECT_EQ(a.pose.t.data()[i], b.pose.t.data()[i]);
}

}  // namespace

TEST(RansacEquivalence, ResidentSamplerMatchesFreshSampler) {
    std::mt19937_64 a(7), b(7);
    std::vector<std::size_t> fresh(500, 0), resident(500, 0);
    for (std::size_t i = 0; i < resident.size(); ++i) resident[i] = i;
    std::array<std::size_t, 8> out_a{}, out_b{};
    for (int iter = 0; iter < 2000; ++iter) {
        const std::size_t count = 8 + static_cast<std::size_t>(iter) % 492;
        rng::distinct_indices(a, count, 8, out_a.data(), fresh.data());
        rng::distinct_indices_resident(b, count, 8, out_b.data(), resident.data());
        ASSERT_EQ(out_a, out_b);
    }
    for (std::size_t i = 0; i < resident.size(); ++i) ASSERT_EQ(resident[i], i);
}

TEST(RansacEquivalence, FundamentalMatchesReferenceOnEveryPath) {
    struct Case {
        std::size_t good, bad;
        double noise;
        bool progressive;
        bool interleave;
        double threshold;
    };
    const std::vector<Case> cases = {
        {120, 60, 0.3, false, true, 1.5},   // uniform sampling, mixed order
        {120, 60, 0.3, true, false, 1.5},   // progressive, best-first order
        {200, 400, 0.5, true, false, 2.0},  // outlier-heavy: early exits dominate
        {80, 20, 0.0, false, true, 0.5},    // noiseless, tight threshold
        {40, 200, 1.0, true, true, 3.0},    // few inliers, wide threshold
        {12, 4, 0.2, false, false, 1.0},    // barely above the 8-point minimum
    };
    std::size_t index = 0;
    for (const Case& c : cases) {
        for (std::uint64_t seed : {1u, 0x5eedu, 98765u}) {
            const Scene scene = make_scene(c.good, c.bad, c.noise, 100 + index, c.interleave);
            FundamentalOptions options;
            options.threshold_px = c.threshold;
            options.progressive = c.progressive;
            options.seed = seed;
            options.max_iterations = 600;
            SCOPED_TRACE("case " + std::to_string(index) + " seed " + std::to_string(seed));
            expect_same(sfm::estimate_fundamental_ransac(scene.p1, scene.p2, options),
                        reference_fundamental_ransac(scene.p1, scene.p2, options));
        }
        ++index;
    }
}

TEST(RansacEquivalence, FundamentalDegenerateInputsMatchReference) {
    FundamentalOptions options;
    options.max_iterations = 200;
    // Too few points, then a scene where every point is identical (degenerate fits).
    std::vector<Eigen::Vector2d> few(5, Eigen::Vector2d(1.0, 2.0));
    expect_same(sfm::estimate_fundamental_ransac(few, few, options),
                reference_fundamental_ransac(few, few, options));
    std::vector<Eigen::Vector2d> same(40, Eigen::Vector2d(10.0, 20.0));
    expect_same(sfm::estimate_fundamental_ransac(same, same, options),
                reference_fundamental_ransac(same, same, options));
}

TEST(RansacEquivalence, EssentialMatchesReferenceOnEveryPath) {
    struct Case {
        std::size_t good, bad;
        double noise;
        bool interleave;
        double threshold_px;
    };
    const std::vector<Case> cases = {
        {100, 50, 0.3, true, 1.5},
        {100, 50, 0.3, false, 1.5},
        {150, 300, 0.5, true, 2.0},   // outlier-heavy
        {60, 10, 0.0, true, 0.5},     // noiseless
        {30, 120, 1.0, false, 3.0},   // few inliers
        {14, 4, 0.2, true, 1.0},      // near the minimum
    };
    std::size_t index = 0;
    for (const Case& c : cases) {
        for (std::uint64_t seed : {1u, 0x5eedu, 424242u}) {
            const Scene scene = make_scene(c.good, c.bad, c.noise, 500 + index, c.interleave);
            RansacOptions options;
            options.threshold_rad = c.threshold_px / 800.0;
            options.seed = seed;
            options.max_iterations = 300;
            SCOPED_TRACE("case " + std::to_string(index) + " seed " + std::to_string(seed));
            expect_same(sfm::estimate_essential_ransac(scene.b1, scene.b2, options),
                        reference_essential_ransac(scene.b1, scene.b2, options));
        }
        ++index;
    }
}

TEST(RansacEquivalence, EssentialWideThresholdTakesTheUnrejectedPath) {
    // A threshold of at least one radian disables the sine pre-reject; it must
    // still agree with the reference.
    const Scene scene = make_scene(40, 40, 0.5, 900, true);
    RansacOptions options;
    options.threshold_rad = 1.2;
    options.max_iterations = 100;
    expect_same(sfm::estimate_essential_ransac(scene.b1, scene.b2, options),
                reference_essential_ransac(scene.b1, scene.b2, options));
}
