#include "common/algorithm/stereo/patch_match_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>

#if defined(__x86_64__) || defined(_M_X64)
#define ALPHASHAPE_COST_X86 1
#include <immintrin.h>
#endif
#if defined(ALPHASHAPE_COST_X86) && (defined(__GNUC__) || defined(__clang__)) && !defined(__FMA__)
// The vector tier exists only where the scalar definition cannot be fused into
// multiply-adds either: with FMA enabled for the whole build the compiler may
// fuse the plain loop, and a vector tier that does not would round differently.
#define ALPHASHAPE_COST_AVX2 1
#define ALPHASHAPE_COST_TARGET(spec) __attribute__((target(spec)))
#endif

#if defined(__aarch64__) && defined(__clang__)
// The engine builds with FP contraction off, so the scalar definition rounds
// every multiply and every add separately; the NEON tier does the same with
// explicit separate operations. It is compiled for clang only, whose contraction
// switch the build sets.
#define ALPHASHAPE_COST_NEON 1
#include <arm_neon.h>
#endif

#include "common/algorithm/match/hamming_kernels.hpp"

namespace alphashape::stereo::detail {
namespace {

inline std::size_t si(int v) { return static_cast<std::size_t>(v); }

/// Bilinear sample at integer-centred coordinates; the same operations, in the
/// same order, as FloatImage::sample(): the two lower indices are clamped to the
/// image independently (so a coordinate in [-0.5, 0) replicates the edge pixel).
/// The floor of a positive coordinate is taken by truncation (the same value, no
/// library call) and a sample whose four taps are all inside the image skips the
/// clamps, which would leave every index unchanged.
inline float sample_image(const float* data, int width, int height, float x, float y) {
    const float fx = x > 0.0F ? static_cast<float>(static_cast<int>(x)) : std::floor(x);
    const float fy = y > 0.0F ? static_cast<float>(static_cast<int>(y)) : std::floor(y);
    const int xr = static_cast<int>(fx);
    const int yr = static_cast<int>(fy);
    const float ax = x - fx;
    const float ay = y - fy;
    float v00, v10, v01, v11;
    if (xr >= 0 && yr >= 0 && xr + 1 < width && yr + 1 < height) {
        const float* const row_a = data + si(yr) * si(width) + si(xr);
        const float* const row_b = row_a + si(width);
        v00 = row_a[0];
        v10 = row_a[1];
        v01 = row_b[0];
        v11 = row_b[1];
    } else {
        int xa = xr < 0 ? 0 : xr;
        int xb = xr + 1 < 0 ? 0 : xr + 1;
        xa = xa > width - 1 ? width - 1 : xa;
        xb = xb > width - 1 ? width - 1 : xb;
        int ya = yr < 0 ? 0 : yr;
        int yb = yr + 1 < 0 ? 0 : yr + 1;
        ya = ya > height - 1 ? height - 1 : ya;
        yb = yb > height - 1 ? height - 1 : yb;
        const std::size_t row_a = si(ya) * si(width);
        const std::size_t row_b = si(yb) * si(width);
        v00 = data[row_a + si(xa)];
        v10 = data[row_a + si(xb)];
        v01 = data[row_b + si(xa)];
        v11 = data[row_b + si(xb)];
    }
    const float top = v00 * (1.0F - ax) + v10 * ax;
    const float bottom = v01 * (1.0F - ax) + v11 * ax;
    return top * (1.0F - ay) + bottom * ay;
}

/// The running sums of one neighbour's correlation, in sample order.
struct Sums {
    double ref_sum = 0.0, ref_sq = 0.0, nb_sum = 0.0, nb_sq = 0.0, cross = 0.0;
    int valid_count = 0;
    int masked_count = 0;

    inline void add(double r, double m) {
        ref_sum += r;
        ref_sq += r * r;
        nb_sum += m;
        nb_sq += m * m;
        cross += r * m;
        ++valid_count;
    }
};

/// Samples [k_begin, n_samples), one at a time. Returns true when the window can
/// no longer reach the validity quorum (an unmasked view only), in which case the
/// view is not a vote.
bool accumulate_scalar(const NeighbourView& view, const float* ref, const double* dq,
                       const Eigen::Vector3d* mb, int k_begin, int n_samples, int min_valid,
                       Sums& sums) {
    for (int k = k_begin; k < n_samples; ++k) {
        const double depth_q = dq[si(k)];
        if (!(depth_q > 0.0)) {
            continue;  // edge-on or behind the reference camera for every view
        }
        // Even if every remaining sample were valid, a window that has already
        // lost too many cannot reach the 75% quorum: stop early.
        if (view.mask == nullptr && sums.valid_count + (n_samples - k) < min_valid) {
            return true;
        }
        // X_n = M * (depth_q * b_q) + c = depth_q * (M b_q) + c.
        const Eigen::Vector3d x_n = depth_q * mb[si(k)] + view.c;
        const double z_n = x_n.z();
        if (!(z_n > kCameraZEps)) {
            continue;  // behind the neighbour camera
        }
        double pixel[2] = {0.0, 0.0};
        const double p_cam[3] = {x_n.x(), x_n.y(), z_n};
        if (!try_project_point<double>(view.type, view.width, view.height, view.params, p_cam,
                                       pixel)) {
            continue;  // undefined projection: invalid sample
        }
        // project() puts the centre of the top-left pixel at (0.5, 0.5), the
        // sampler at (0, 0): the half-pixel shift is required.
        const float sx = static_cast<float>(pixel[0] - 0.5);
        const float sy = static_cast<float>(pixel[1] - 0.5);
        if (sx < -0.5F || sy < -0.5F || sx > view.max_x + 0.5F || sy > view.max_y + 0.5F) {
            continue;  // out-of-bounds sample is invalid
        }
        if (view.mask != nullptr &&
            view.mask[mask_pixel_index(view.width, view.height, sx, sy)] != 0) {
            ++sums.masked_count;
            continue;  // masked neighbour sample: excluded from the sums
        }
        const double r = static_cast<double>(ref[si(k)]);
        const double m =
            static_cast<double>(sample_image(view.data, view.width, view.height, sx, sy));
        sums.add(r, m);
    }
    return false;
}

/// The vote decision and the correlation from the finished sums.
double finish_cost(const NeighbourView& view, const Sums& sums, int n_base, int min_valid,
                   bool& voted_out) {
    int need = min_valid;
    if (view.mask != nullptr) {
        need = std::max(3, (3 * (n_base - sums.masked_count) + 3) / 4);
    }
    voted_out = sums.valid_count >= need;
    if (!voted_out) {
        return kNoMatchCost;
    }
    const double inv = 1.0 / static_cast<double>(sums.valid_count);
    const double ref_mean = sums.ref_sum * inv;
    const double nb_mean = sums.nb_sum * inv;
    const double ref_var = std::max(0.0, sums.ref_sq - sums.ref_sum * ref_mean);
    const double nb_var = std::max(0.0, sums.nb_sq - sums.nb_sum * nb_mean);
    if (ref_var <= 1e-12 || nb_var <= 1e-12) {
        return kNoMatchCost;  // flat patch carries no correlation
    }
    // sum (r - mr)(m - mn) = cross - ref_sum * nb_mean.
    const double covariance = sums.cross - sums.ref_sum * nb_mean;
    double z = covariance / std::sqrt(ref_var * nb_var);
    z = std::clamp(z, -1.0, 1.0);
    return 1.0 - z;
}

double neighbour_cost_portable(const NeighbourView& view, const float* ref, const double* dq,
                               const Eigen::Vector3d* mb, const double* /*mb_soa*/, int n_samples,
                               int n_base, int min_valid, bool& voted_out) {
    Sums sums;
    if (accumulate_scalar(view, ref, dq, mb, 0, n_samples, min_valid, sums)) {
        voted_out = false;
        return kNoMatchCost;
    }
    return finish_cost(view, sums, n_base, min_valid, voted_out);
}

#if defined(ALPHASHAPE_COST_AVX2)

/// Four window samples per step for an unmasked Frame view: the projection and
/// the bilinear taps run on four lanes with exactly the scalar operations (every
/// multiply and add separate, divisions as divisions), and the sums are then
/// added lane by lane in sample order, so the result is the plain loop's.
ALPHASHAPE_COST_TARGET("avx2")
double neighbour_cost_avx2(const NeighbourView& view, const float* ref, const double* dq,
                           const Eigen::Vector3d* mb, const double* mb_soa, int n_samples,
                           int n_base, int min_valid, bool& voted_out) {
    if (view.mask != nullptr || view.type != CameraType::Frame || mb_soa == nullptr ||
        static_cast<std::int64_t>(view.width) * static_cast<std::int64_t>(view.height) >=
            (std::int64_t{1} << 31)) {
        return neighbour_cost_portable(view, ref, dq, mb, mb_soa, n_samples, n_base, min_valid,
                                       voted_out);
    }
    const double* const p = view.params;
    const double f = p[0], cx = p[1], cy = p[2], b1 = p[3], b2 = p[4];
    const double k1 = p[5], k2 = p[6], k3 = p[7], k4 = p[8];
    const double p1 = p[9], p2 = p[10], p3 = p[11], p4 = p[12];
    const bool undistorted = k1 == 0.0 && k2 == 0.0 && k3 == 0.0 && k4 == 0.0 && p1 == 0.0 &&
                             p2 == 0.0 && p3 == 0.0 && p4 == 0.0;
    const bool higher_order = p3 != 0.0 || p4 != 0.0;
    const double half_w = static_cast<double>(view.width) * 0.5;
    const double half_h = static_cast<double>(view.height) * 0.5;

    const __m256d zero = _mm256_setzero_pd();
    const __m256d one_d = _mm256_set1_pd(1.0);
    const __m256d two = _mm256_set1_pd(2.0);
    const __m256d eps = _mm256_set1_pd(kCameraZEps);
    const __m256d half = _mm256_set1_pd(0.5);
    const __m256d c_x = _mm256_set1_pd(view.c.x());
    const __m256d c_y = _mm256_set1_pd(view.c.y());
    const __m256d c_z = _mm256_set1_pd(view.c.z());
    const __m256d v_k1 = _mm256_set1_pd(k1), v_k2 = _mm256_set1_pd(k2);
    const __m256d v_k3 = _mm256_set1_pd(k3), v_k4 = _mm256_set1_pd(k4);
    const __m256d v_p1 = _mm256_set1_pd(p1), v_p2 = _mm256_set1_pd(p2);
    const __m256d v_p3 = _mm256_set1_pd(p3), v_p4 = _mm256_set1_pd(p4);
    const __m256d u_base = _mm256_set1_pd(half_w + cx);
    const __m256d v_base = _mm256_set1_pd(half_h + cy);
    const __m256d u_scale = _mm256_set1_pd(f + b1);
    const __m256d u_shear = _mm256_set1_pd(b2);
    const __m256d v_scale = _mm256_set1_pd(f);
    const __m128 lo = _mm_set1_ps(-0.5F);
    const __m128 hi_x = _mm_set1_ps(view.max_x + 0.5F);
    const __m128 hi_y = _mm_set1_ps(view.max_y + 0.5F);
    const __m128 one_f = _mm_set1_ps(1.0F);
    const __m128i zero_i = _mm_setzero_si128();
    const __m128i one_i = _mm_set1_epi32(1);
    const __m128i last_x = _mm_set1_epi32(view.width - 1);
    const __m128i last_y = _mm_set1_epi32(view.height - 1);
    const __m128i stride = _mm_set1_epi32(view.width);

    const double* const soa_x = mb_soa;
    const double* const soa_y = mb_soa + n_samples;
    const double* const soa_z = mb_soa + 2 * static_cast<std::ptrdiff_t>(n_samples);

    Sums sums;
    int k = 0;
    for (; k + 4 <= n_samples; k += 4) {
        // Whatever the remaining samples do, the quorum is out of reach: the
        // scalar loop reaches the same verdict at its first live sample.
        if (sums.valid_count + (n_samples - k) < min_valid) {
            voted_out = false;
            return kNoMatchCost;
        }
        const __m256d depth = _mm256_loadu_pd(dq + k);
        const __m256d live = _mm256_cmp_pd(depth, zero, _CMP_GT_OQ);
        if (_mm256_movemask_pd(live) == 0) {
            continue;
        }
        // X_n = depth_q * (M b_q) + c, one multiply then one add per coordinate.
        const __m256d xn = _mm256_add_pd(_mm256_mul_pd(depth, _mm256_loadu_pd(soa_x + k)), c_x);
        const __m256d yn = _mm256_add_pd(_mm256_mul_pd(depth, _mm256_loadu_pd(soa_y + k)), c_y);
        const __m256d zn = _mm256_add_pd(_mm256_mul_pd(depth, _mm256_loadu_pd(soa_z + k)), c_z);
        const __m256d z_ok = _mm256_cmp_pd(zn, eps, _CMP_GT_OQ);
        const __m256d xs = _mm256_div_pd(xn, zn);
        const __m256d ys = _mm256_div_pd(yn, zn);
        __m256d xd = xs;
        __m256d yd = ys;
        if (!undistorted) {
            const __m256d r2 = _mm256_add_pd(_mm256_mul_pd(xs, xs), _mm256_mul_pd(ys, ys));
            const __m256d r4 = _mm256_mul_pd(r2, r2);
            const __m256d r6 = _mm256_mul_pd(r4, r2);
            const __m256d r8 = _mm256_mul_pd(r4, r4);
            // 1 + k1 r2 + k2 r4 + k3 r6 + k4 r8, added left to right.
            __m256d radial = _mm256_add_pd(one_d, _mm256_mul_pd(v_k1, r2));
            radial = _mm256_add_pd(radial, _mm256_mul_pd(v_k2, r4));
            radial = _mm256_add_pd(radial, _mm256_mul_pd(v_k3, r6));
            radial = _mm256_add_pd(radial, _mm256_mul_pd(v_k4, r8));
            // (2 xs) xs and (2 ys) ys, then the tangential terms.
            const __m256d xx = _mm256_mul_pd(_mm256_mul_pd(two, xs), xs);
            const __m256d yy = _mm256_mul_pd(_mm256_mul_pd(two, ys), ys);
            const __m256d q1 = higher_order ? _mm256_add_pd(v_p1, _mm256_mul_pd(v_p3, r2)) : v_p1;
            const __m256d q2 = higher_order ? _mm256_add_pd(v_p2, _mm256_mul_pd(v_p4, r2)) : v_p2;
            // xd = xs radial + q1 (r2 + 2 xs xs) + ((2 q2) xs) ys
            xd = _mm256_add_pd(
                _mm256_add_pd(_mm256_mul_pd(xs, radial),
                              _mm256_mul_pd(q1, _mm256_add_pd(r2, xx))),
                _mm256_mul_pd(_mm256_mul_pd(_mm256_mul_pd(two, q2), xs), ys));
            // yd = ys radial + q2 (r2 + 2 ys ys) + ((2 q1) xs) ys
            yd = _mm256_add_pd(
                _mm256_add_pd(_mm256_mul_pd(ys, radial),
                              _mm256_mul_pd(q2, _mm256_add_pd(r2, yy))),
                _mm256_mul_pd(_mm256_mul_pd(_mm256_mul_pd(two, q1), xs), ys));
        }
        // u = (half_w + cx) + xd (f + b1) + yd b2;  v = (half_h + cy) + yd f.
        const __m256d u = _mm256_add_pd(
            _mm256_add_pd(u_base, _mm256_mul_pd(xd, u_scale)), _mm256_mul_pd(yd, u_shear));
        const __m256d v = _mm256_add_pd(v_base, _mm256_mul_pd(yd, v_scale));
        const __m128 sx = _mm256_cvtpd_ps(_mm256_sub_pd(u, half));
        const __m128 sy = _mm256_cvtpd_ps(_mm256_sub_pd(v, half));

        const __m128 outside =
            _mm_or_ps(_mm_or_ps(_mm_cmp_ps(sx, lo, _CMP_LT_OQ), _mm_cmp_ps(sy, lo, _CMP_LT_OQ)),
                      _mm_or_ps(_mm_cmp_ps(sx, hi_x, _CMP_GT_OQ),
                                _mm_cmp_ps(sy, hi_y, _CMP_GT_OQ)));
        const int lanes = _mm256_movemask_pd(live) & _mm256_movemask_pd(z_ok) &
                          ~_mm_movemask_ps(outside) & 0xF;
        if (lanes == 0) {
            continue;
        }

        // The bilinear taps, indices clamped exactly as the scalar sampler does.
        // A lane that is not valid may hold any coordinate; the clamps keep its
        // gather inside the image and its value is never read.
        const __m128 fx = _mm_floor_ps(sx);
        const __m128 fy = _mm_floor_ps(sy);
        const __m128 ax = _mm_sub_ps(sx, fx);
        const __m128 ay = _mm_sub_ps(sy, fy);
        const __m128i xr = _mm_cvttps_epi32(fx);
        const __m128i yr = _mm_cvttps_epi32(fy);
        const __m128i xa = _mm_min_epi32(_mm_max_epi32(xr, zero_i), last_x);
        const __m128i xb = _mm_min_epi32(_mm_max_epi32(_mm_add_epi32(xr, one_i), zero_i), last_x);
        const __m128i ya = _mm_min_epi32(_mm_max_epi32(yr, zero_i), last_y);
        const __m128i yb = _mm_min_epi32(_mm_max_epi32(_mm_add_epi32(yr, one_i), zero_i), last_y);
        const __m128i row_a = _mm_mullo_epi32(ya, stride);
        const __m128i row_b = _mm_mullo_epi32(yb, stride);
        const __m128 v00 = _mm_i32gather_ps(view.data, _mm_add_epi32(row_a, xa), 4);
        const __m128 v10 = _mm_i32gather_ps(view.data, _mm_add_epi32(row_a, xb), 4);
        const __m128 v01 = _mm_i32gather_ps(view.data, _mm_add_epi32(row_b, xa), 4);
        const __m128 v11 = _mm_i32gather_ps(view.data, _mm_add_epi32(row_b, xb), 4);
        const __m128 wx = _mm_sub_ps(one_f, ax);
        const __m128 wy = _mm_sub_ps(one_f, ay);
        const __m128 top = _mm_add_ps(_mm_mul_ps(v00, wx), _mm_mul_ps(v10, ax));
        const __m128 bottom = _mm_add_ps(_mm_mul_ps(v01, wx), _mm_mul_ps(v11, ax));
        const __m128 value = _mm_add_ps(_mm_mul_ps(top, wy), _mm_mul_ps(bottom, ay));
        alignas(16) float sampled[4];
        _mm_store_ps(sampled, value);
        for (int lane = 0; lane < 4; ++lane) {
            if ((lanes >> lane) & 1) {
                sums.add(static_cast<double>(ref[si(k + lane)]),
                         static_cast<double>(sampled[lane]));
            }
        }
    }
    if (accumulate_scalar(view, ref, dq, mb, k, n_samples, min_valid, sums)) {
        voted_out = false;
        return kNoMatchCost;
    }
    return finish_cost(view, sums, n_base, min_valid, voted_out);
}

#endif  // ALPHASHAPE_COST_AVX2

#if defined(ALPHASHAPE_COST_NEON)

/// The same four-samples-at-a-time scheme as the AVX2 tier, for an unmasked
/// Frame view: every multiply and add separate (the build never fuses them), the
/// sums added lane by lane in sample order.
double neighbour_cost_neon(const NeighbourView& view, const float* ref, const double* dq,
                           const Eigen::Vector3d* mb, const double* mb_soa, int n_samples,
                           int n_base, int min_valid, bool& voted_out) {
    if (view.mask != nullptr || view.type != CameraType::Frame || mb_soa == nullptr) {
        return neighbour_cost_portable(view, ref, dq, mb, mb_soa, n_samples, n_base, min_valid,
                                       voted_out);
    }
    const double* const p = view.params;
    const double f = p[0], cx = p[1], cy = p[2], b1 = p[3], b2 = p[4];
    const double k1 = p[5], k2 = p[6], k3 = p[7], k4 = p[8];
    const double p1 = p[9], p2 = p[10], p3 = p[11], p4 = p[12];
    const bool undistorted = k1 == 0.0 && k2 == 0.0 && k3 == 0.0 && k4 == 0.0 && p1 == 0.0 &&
                             p2 == 0.0 && p3 == 0.0 && p4 == 0.0;
    const bool higher_order = p3 != 0.0 || p4 != 0.0;
    const double half_w = static_cast<double>(view.width) * 0.5;
    const double half_h = static_cast<double>(view.height) * 0.5;

    const float64x2_t zero = vdupq_n_f64(0.0);
    const float64x2_t one_d = vdupq_n_f64(1.0);
    const float64x2_t two = vdupq_n_f64(2.0);
    const float64x2_t eps = vdupq_n_f64(kCameraZEps);
    const float64x2_t half = vdupq_n_f64(0.5);
    const float64x2_t c_x = vdupq_n_f64(view.c.x());
    const float64x2_t c_y = vdupq_n_f64(view.c.y());
    const float64x2_t c_z = vdupq_n_f64(view.c.z());
    const float64x2_t v_k1 = vdupq_n_f64(k1), v_k2 = vdupq_n_f64(k2);
    const float64x2_t v_k3 = vdupq_n_f64(k3), v_k4 = vdupq_n_f64(k4);
    const float64x2_t v_p1 = vdupq_n_f64(p1), v_p2 = vdupq_n_f64(p2);
    const float64x2_t v_p3 = vdupq_n_f64(p3), v_p4 = vdupq_n_f64(p4);
    const float64x2_t u_base = vdupq_n_f64(half_w + cx);
    const float64x2_t v_base = vdupq_n_f64(half_h + cy);
    const float64x2_t u_scale = vdupq_n_f64(f + b1);
    const float64x2_t u_shear = vdupq_n_f64(b2);
    const float64x2_t v_scale = vdupq_n_f64(f);
    const float32x4_t lo = vdupq_n_f32(-0.5F);
    const float32x4_t hi_x = vdupq_n_f32(view.max_x + 0.5F);
    const float32x4_t hi_y = vdupq_n_f32(view.max_y + 0.5F);
    const float32x4_t one_f = vdupq_n_f32(1.0F);

    const double* const soa_x = mb_soa;
    const double* const soa_y = mb_soa + n_samples;
    const double* const soa_z = mb_soa + 2 * static_cast<std::ptrdiff_t>(n_samples);

    // One pair of samples: validity (live depth, in front of the neighbour) and
    // the sampling position, as the projection defines it.
    struct Pair {
        uint64x2_t ok;
        float32x2_t sx;
        float32x2_t sy;
    };
    const auto project_pair = [&](int k) -> Pair {
        const float64x2_t depth = vld1q_f64(dq + k);
        const uint64x2_t live = vcgtq_f64(depth, zero);
        const float64x2_t xn = vaddq_f64(vmulq_f64(depth, vld1q_f64(soa_x + k)), c_x);
        const float64x2_t yn = vaddq_f64(vmulq_f64(depth, vld1q_f64(soa_y + k)), c_y);
        const float64x2_t zn = vaddq_f64(vmulq_f64(depth, vld1q_f64(soa_z + k)), c_z);
        const uint64x2_t z_ok = vcgtq_f64(zn, eps);
        const float64x2_t xs = vdivq_f64(xn, zn);
        const float64x2_t ys = vdivq_f64(yn, zn);
        float64x2_t xd = xs;
        float64x2_t yd = ys;
        if (!undistorted) {
            const float64x2_t r2 = vaddq_f64(vmulq_f64(xs, xs), vmulq_f64(ys, ys));
            const float64x2_t r4 = vmulq_f64(r2, r2);
            const float64x2_t r6 = vmulq_f64(r4, r2);
            const float64x2_t r8 = vmulq_f64(r4, r4);
            // 1 + k1 r2 + k2 r4 + k3 r6 + k4 r8, added left to right.
            float64x2_t radial = vaddq_f64(one_d, vmulq_f64(v_k1, r2));
            radial = vaddq_f64(radial, vmulq_f64(v_k2, r4));
            radial = vaddq_f64(radial, vmulq_f64(v_k3, r6));
            radial = vaddq_f64(radial, vmulq_f64(v_k4, r8));
            // (2 xs) xs and (2 ys) ys, then the tangential terms.
            const float64x2_t xx = vmulq_f64(vmulq_f64(two, xs), xs);
            const float64x2_t yy = vmulq_f64(vmulq_f64(two, ys), ys);
            const float64x2_t q1 = higher_order ? vaddq_f64(v_p1, vmulq_f64(v_p3, r2)) : v_p1;
            const float64x2_t q2 = higher_order ? vaddq_f64(v_p2, vmulq_f64(v_p4, r2)) : v_p2;
            // xd = xs radial + q1 (r2 + 2 xs xs) + ((2 q2) xs) ys
            xd = vaddq_f64(vaddq_f64(vmulq_f64(xs, radial), vmulq_f64(q1, vaddq_f64(r2, xx))),
                           vmulq_f64(vmulq_f64(vmulq_f64(two, q2), xs), ys));
            // yd = ys radial + q2 (r2 + 2 ys ys) + ((2 q1) xs) ys
            yd = vaddq_f64(vaddq_f64(vmulq_f64(ys, radial), vmulq_f64(q2, vaddq_f64(r2, yy))),
                           vmulq_f64(vmulq_f64(vmulq_f64(two, q1), xs), ys));
        }
        // u = (half_w + cx) + xd (f + b1) + yd b2;  v = (half_h + cy) + yd f.
        const float64x2_t u =
            vaddq_f64(vaddq_f64(u_base, vmulq_f64(xd, u_scale)), vmulq_f64(yd, u_shear));
        const float64x2_t v = vaddq_f64(v_base, vmulq_f64(yd, v_scale));
        Pair pair;
        pair.ok = vandq_u64(live, z_ok);
        pair.sx = vcvt_f32_f64(vsubq_f64(u, half));
        pair.sy = vcvt_f32_f64(vsubq_f64(v, half));
        return pair;
    };

    Sums sums;
    int k = 0;
    for (; k + 4 <= n_samples; k += 4) {
        if (sums.valid_count + (n_samples - k) < min_valid) {
            voted_out = false;
            return kNoMatchCost;
        }
        const Pair a = project_pair(k);
        const Pair b = project_pair(k + 2);
        if ((vgetq_lane_u64(a.ok, 0) | vgetq_lane_u64(a.ok, 1) | vgetq_lane_u64(b.ok, 0) |
             vgetq_lane_u64(b.ok, 1)) == 0) {
            continue;
        }
        const float32x4_t sx = vcombine_f32(a.sx, b.sx);
        const float32x4_t sy = vcombine_f32(a.sy, b.sy);
        const uint32x4_t outside = vorrq_u32(
            vorrq_u32(vcltq_f32(sx, lo), vcltq_f32(sy, lo)),
            vorrq_u32(vcgtq_f32(sx, hi_x), vcgtq_f32(sy, hi_y)));
        bool lane_ok[4] = {
            vgetq_lane_u64(a.ok, 0) != 0 && vgetq_lane_u32(outside, 0) == 0,
            vgetq_lane_u64(a.ok, 1) != 0 && vgetq_lane_u32(outside, 1) == 0,
            vgetq_lane_u64(b.ok, 0) != 0 && vgetq_lane_u32(outside, 2) == 0,
            vgetq_lane_u64(b.ok, 1) != 0 && vgetq_lane_u32(outside, 3) == 0,
        };
        if (!(lane_ok[0] || lane_ok[1] || lane_ok[2] || lane_ok[3])) {
            continue;
        }
        // The bilinear taps: positions and weights in vectors, the four clamped
        // loads per lane as the scalar sampler makes them.
        const float32x4_t fx = vrndmq_f32(sx);
        const float32x4_t fy = vrndmq_f32(sy);
        const float32x4_t ax = vsubq_f32(sx, fx);
        const float32x4_t ay = vsubq_f32(sy, fy);
        int32_t xr[4], yr[4];
        vst1q_s32(xr, vcvtq_s32_f32(fx));
        vst1q_s32(yr, vcvtq_s32_f32(fy));
        float t00[4], t10[4], t01[4], t11[4];
        for (int lane = 0; lane < 4; ++lane) {
            if (!lane_ok[lane]) {
                // Not a sample: its position may be anything (even a saturated
                // integer), so it is never turned into an index.
                t00[lane] = t10[lane] = t01[lane] = t11[lane] = 0.0F;
                continue;
            }
            int xa = xr[lane] < 0 ? 0 : xr[lane];
            int xb = xr[lane] + 1 < 0 ? 0 : xr[lane] + 1;
            xa = xa > view.width - 1 ? view.width - 1 : xa;
            xb = xb > view.width - 1 ? view.width - 1 : xb;
            int ya = yr[lane] < 0 ? 0 : yr[lane];
            int yb = yr[lane] + 1 < 0 ? 0 : yr[lane] + 1;
            ya = ya > view.height - 1 ? view.height - 1 : ya;
            yb = yb > view.height - 1 ? view.height - 1 : yb;
            const float* const row_a = view.data + si(ya) * si(view.width);
            const float* const row_b = view.data + si(yb) * si(view.width);
            t00[lane] = row_a[xa];
            t10[lane] = row_a[xb];
            t01[lane] = row_b[xa];
            t11[lane] = row_b[xb];
        }
        const float32x4_t wx = vsubq_f32(one_f, ax);
        const float32x4_t wy = vsubq_f32(one_f, ay);
        const float32x4_t v00 = vld1q_f32(t00);
        const float32x4_t v10 = vld1q_f32(t10);
        const float32x4_t v01 = vld1q_f32(t01);
        const float32x4_t v11 = vld1q_f32(t11);
        const float32x4_t top = vaddq_f32(vmulq_f32(v00, wx), vmulq_f32(v10, ax));
        const float32x4_t bottom = vaddq_f32(vmulq_f32(v01, wx), vmulq_f32(v11, ax));
        const float32x4_t value = vaddq_f32(vmulq_f32(top, wy), vmulq_f32(bottom, ay));
        float sampled[4];
        vst1q_f32(sampled, value);
        for (int lane = 0; lane < 4; ++lane) {
            if (lane_ok[lane]) {
                sums.add(static_cast<double>(ref[si(k + lane)]),
                         static_cast<double>(sampled[lane]));
            }
        }
    }
    if (accumulate_scalar(view, ref, dq, mb, k, n_samples, min_valid, sums)) {
        voted_out = false;
        return kNoMatchCost;
    }
    return finish_cost(view, sums, n_base, min_valid, voted_out);
}

#endif  // ALPHASHAPE_COST_NEON

std::atomic<int>& isa_cap() {
    static std::atomic<int> cap{static_cast<int>(CostIsa::Neon)};
    return cap;
}

}  // namespace

const char* cost_isa_name(CostIsa isa) {
    switch (isa) {
        case CostIsa::Portable:
            return "portable";
        case CostIsa::Avx2:
            return "avx2";
        case CostIsa::Neon:
            return "neon";
    }
    return "portable";
}

std::vector<CostIsa> cost_available_isas() {
    std::vector<CostIsa> isas{CostIsa::Portable};
#if defined(ALPHASHAPE_COST_AVX2)
    for (const match::HammingIsa isa : match::hamming_available_isas()) {
        if (isa == match::HammingIsa::Avx2) {
            isas.push_back(CostIsa::Avx2);
        }
    }
#endif
#if defined(ALPHASHAPE_COST_NEON)
    isas.push_back(CostIsa::Neon);
#endif
    return isas;
}

CostIsa cost_set_isa_cap(CostIsa isa) {
    return static_cast<CostIsa>(isa_cap().exchange(static_cast<int>(isa)));
}

CostIsa cost_active_isa() {
    const int cap = isa_cap().load();
    CostIsa best = CostIsa::Portable;
    for (const CostIsa isa : cost_available_isas()) {
        if (static_cast<int>(isa) <= cap && static_cast<int>(isa) > static_cast<int>(best)) {
            best = isa;
        }
    }
    return best;
}

NeighbourCostFn neighbour_cost_for(CostIsa isa) {
#if defined(ALPHASHAPE_COST_AVX2)
    if (isa == CostIsa::Avx2) {
        return neighbour_cost_avx2;
    }
#endif
#if defined(ALPHASHAPE_COST_NEON)
    if (isa == CostIsa::Neon) {
        return neighbour_cost_neon;
    }
#endif
    (void)isa;
    return neighbour_cost_portable;
}

}  // namespace alphashape::stereo::detail
