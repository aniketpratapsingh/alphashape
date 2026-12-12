#include "common/algorithm/stereo/patch_match.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "base/utils/error.hpp"
#include "common/algorithm/stereo/census.hpp"
#include "common/algorithm/stereo/depth_pyramid.hpp"
#include "image/image.hpp"
#include "model/camera/calibration.hpp"

// Multi-view PatchMatch on slanted planes.
//
// Model. For each reference pixel p with unit bearing b_p (camera frame of the
// reference) a hypothesis is a plane n.X = rho, with rho = d * (n . b_p) so the
// plane passes through the point at distance d along b_p. Depth is the distance
// along the bearing (see DepthMap), not the camera Z. Sampling a pixel q of the
// window with the plane gives depth_q = rho / (n . b_q); the 3D point is
// depth_q * b_q, and a neighbour view is reached through the rigid transform
// X_cam = R X_world + t, i.e. X_n = (Rn Rref^T) X_ref + (tn - (Rn Rref^T) tref).
//
// Search. Red-black sweeps (a checkerboard half of the pixels per pass) with a
// propagation step (planes of opposite-colour neighbours, adjacent and at
// distance 3) and two perturbation steps (a fresh random plane; the current
// plane perturbed in inverse depth and by a random normal rotation). Because a
// half-sweep reads only pixels of the other colour, and every random draw is a
// pure function of (seed, pixel, iteration, stream), the result is independent
// of the OpenMP thread count and bit-identical run to run.
//
// Coarse to fine. run_patch_match() runs the search above once per level of a
// depth pyramid, coarsest first, and hands each finer level the plane the level
// beneath found (depth_pyramid.hpp). Every level is the same code path -- the
// same window, the same cost, the same draw schedule -- with its own image
// resolution, its own stream key and its own budget; the only additions are the
// warm-start evaluation at init and the per-level perturbation radius, both
// described where they happen.

namespace alphashape::stereo {

double aggregate_multiview_costs(const double* sorted, int count, double margin) {
    if (count <= 0) {
        return 0.0;  // defensive: callers guarantee at least one vote
    }
    int kept = count;
    if (margin > 0.0) {
        // Occluded views correlate far worse than the best one; keep only the
        // entries that agree with it to within the margin. The comparison is
        // non-strict so an entry landing exactly on the boundary counts.
        const double limit = sorted[0] + margin;
        kept = 1;
        while (kept < count && sorted[kept] <= limit) {
            ++kept;
        }
    }
    // Ascending order, so the running error is the same on CPU and GPU.
    double total = 0.0;
    for (int i = 0; i < kept; ++i) {
        total += sorted[i];
    }
    return total / static_cast<double>(kept);
}

namespace {

// ---------------------------------------------------------------------------
// Stateless counter-based randomness.
// ---------------------------------------------------------------------------

inline std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

/// 53-bit uniform in [0, 1).
inline double uniform01(std::uint64_t bits) {
    return static_cast<double>(bits >> 11) * (1.0 / 9007199254740992.0);
}

/// A draw sequence keyed only by (seed, pixel, iteration, stream). No shared
/// state, so a pixel sees the same numbers whatever thread runs it.
class RngStream {
public:
    RngStream(std::uint64_t seed, std::int64_t pixel, std::int64_t iteration,
              std::int64_t stream) {
        std::uint64_t h = splitmix64(seed + 0x9E3779B97F4A7C15ULL);
        h = splitmix64(h ^ (static_cast<std::uint64_t>(pixel) * 0x100000001B3ULL));
        h = splitmix64(h ^ (static_cast<std::uint64_t>(iteration) * 0xC2B2AE3D27D4EB4FULL));
        h = splitmix64(h ^ (static_cast<std::uint64_t>(stream) * 0x9E3779B97F4A7C15ULL));
        state_ = h;
    }

    /// Uniform in [0, 1).
    double next() {
        state_ = splitmix64(state_);
        return uniform01(state_);
    }

private:
    std::uint64_t state_ = 0;
};

constexpr double kTwoPi = 6.283185307179586476925286766559;
constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kConeHalfAngle = kPi / 3.0;         // 60 degree init cone around -b_p
constexpr double kMaxNormalRefineAngle = kPi / 3.0;  // 60 degree refinement ceiling
constexpr double kNoMatchCost = 2.0;                 // ZNCC = -1 (no agreement)
// Scale applied to (1 - ZNCC) to land on each cost type's own [0, 1] interval.
// The intensity cost keeps the historical (1 - ZNCC) in [0, 2]. The census cost
// is half that -- (1 - ZNCC) / 2 -- exactly as the plan's algorithm section
// specifies, so its own scale is [0, 1] and a max_cost of 0.6 means what the
// plan says it means. Because ZNCC is invariant to a positive scale of either
// input, this cannot be folded into the transformed values; it is applied to the
// finished per-neighbour cost.
constexpr double kCensusCostScale = 0.5;
constexpr double kFacingEps = 1e-6;                  // n . b must be < -eps
constexpr double kCameraZEps = 1e-9;                 // neighbour z > eps (a guard
                                                     // against division blow-up)

/// Iteration key used for the initial random draw, kept distinct from the sweep
/// iterations 0..iterations-1 so the streams never collide.
constexpr std::int64_t kInitIteration = -1;

inline std::size_t si(int v) { return static_cast<std::size_t>(v); }

/// Uniform direction on the unit sphere.
inline Eigen::Vector3d random_unit_vector(RngStream& rng) {
    const double z = 2.0 * rng.next() - 1.0;
    const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
    const double phi = kTwoPi * rng.next();
    return Eigen::Vector3d(r * std::cos(phi), r * std::sin(phi), z);
}

/// Unit normal uniformly inside the 60 degree cone about -b_p, so it faces the
/// reference camera: n . b_p <= -cos(60 deg) < 0.
inline Eigen::Vector3d random_cone_normal(RngStream& rng, const Eigen::Vector3d& b_p) {
    const Eigen::Vector3d axis = (-b_p).normalized();
    const double cos_min = std::cos(kConeHalfAngle);  // 0.5
    const double ct = cos_min + (1.0 - cos_min) * rng.next();
    const double st = std::sqrt(std::max(0.0, 1.0 - ct * ct));
    const double phi = kTwoPi * rng.next();
    const Eigen::Vector3d u = axis.unitOrthogonal();
    const Eigen::Vector3d v = axis.cross(u);
    return (st * std::cos(phi) * u + st * std::sin(phi) * v + ct * axis).normalized();
}

/// n rotated by a random angle in [0, max_angle] about a random axis.
inline Eigen::Vector3d perturb_normal(RngStream& rng, const Eigen::Vector3d& n, double max_angle) {
    const double angle = max_angle * rng.next();
    Eigen::Vector3d axis = random_unit_vector(rng);
    if (std::abs(axis.dot(n)) > 0.999) {
        axis = n.unitOrthogonal();
    }
    const Eigen::Matrix3d rot = Eigen::AngleAxisd(angle, axis).toRotationMatrix();
    return (rot * n).normalized();
}

/// Depth sampled uniformly in inverse depth over [depth_min, depth_max].
inline double random_depth(RngStream& rng, double depth_min, double depth_max) {
    const double lo = 1.0 / depth_max;
    const double hi = 1.0 / depth_min;
    return 1.0 / (lo + (hi - lo) * rng.next());
}

/// A neighbour reduced to what the inner loop needs: the composed transform
/// X_n = M X_ref + c (M = Rn Rref^T), the calibration parameters already packed
/// in the order try_project_point() expects, and a raw view of its image.
///
/// The projection is the shared non-throwing forward model, so one general path
/// covers every sensor (frame or fisheye, with or without distortion) — the
/// throw-free try_project_point<double> inlines into the pixel loop, so there
/// is no distortion-free special case to keep in step with the model.
struct NeighbourView {
    const float* data = nullptr;   // image pixels, row-major
    int width = 0;
    int height = 0;
    float max_x = 0.0F;            // width - 1
    float max_y = 0.0F;            // height - 1
    CameraType type = CameraType::Frame;
    double params[kCalibrationParamCount] = {};
    Eigen::Matrix3d M = Eigen::Matrix3d::Identity();
    Eigen::Vector3d c = Eigen::Vector3d::Zero();
    /// Optional exclusion flags (non-zero = masked), width * height bytes at the
    /// view's own resolution; null when this view is unmasked.
    const std::uint8_t* mask = nullptr;
};

/// Index of the pixel a bilinear sample position (integer-centred, as passed to
/// sample_image) falls in: the nearest pixel centre, clamped into the image.
/// The GLSL kernels use the same rule, so both paths exclude the same samples.
inline std::size_t mask_pixel_index(int width, int height, float x, float y) {
    int ix = static_cast<int>(std::floor(x + 0.5F));
    int iy = static_cast<int>(std::floor(y + 0.5F));
    ix = ix < 0 ? 0 : (ix > width - 1 ? width - 1 : ix);
    iy = iy < 0 ? 0 : (iy > height - 1 ? height - 1 : iy);
    return si(iy) * si(width) + si(ix);
}

/// Bilinear sample at integer-centred coordinates. Identical, operation for
/// operation, to FloatImage::sample() but on a raw pointer: the two lower
/// indices are clamped to the image independently (so a coordinate in
/// [-0.5, 0) replicates the edge pixel, exactly as at_clamped() does).
inline float sample_image(const float* data, int width, int height, float x, float y) {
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
    const std::size_t row_a = si(ya) * si(width);
    const std::size_t row_b = si(yb) * si(width);
    const float v00 = data[row_a + si(xa)];
    const float v10 = data[row_a + si(xb)];
    const float v01 = data[row_b + si(xa)];
    const float v11 = data[row_b + si(xb)];
    const float top = v00 * (1.0F - ax) + v10 * ax;
    const float bottom = v01 * (1.0F - ax) + v11 * ax;
    return top * (1.0F - ay) + bottom * ay;
}

/// Everything the photometric cost needs that is fixed for a whole run. The
/// reference window values and the per-pixel bearings are stored flat and read
/// straight from these arrays (never re-derived inside the candidate loop).
struct CostContext {
    int width = 0;
    int height = 0;
    const float* ref_values = nullptr;           // count * n_samples window values
    const Eigen::Vector3d* bearings = nullptr;   // count bearings, row-major
    const Eigen::Vector2i* offsets = nullptr;    // window offsets
    /// Multiplier on (1 - ZNCC) that puts the cost on the selected type's own
    /// [0, 1] interval: 1.0 for intensity ((1 - ZNCC), [0, 2]), 0.5 for census
    /// ((1 - ZNCC) / 2, [0, 1]).
    double cost_scale = 1.0;
    std::vector<NeighbourView> neighbours;
    int best_k = 1;
    /// Adaptive min+margin width on the selected cost's interval; 0 = plain
    /// mean of the best k (the historical path, bit-identical).
    double cost_margin = 0.0;
    /// Reference exclusion flags (width * height, non-zero = masked), or null.
    const std::uint8_t* ref_mask = nullptr;
};

/// Per-pixel window state, reused by every candidate evaluation of one pixel
/// (~10 candidates x N neighbours per iteration). `b_store` holds the window
/// bearings, `ref_store` the reference window values (both fixed for the pixel),
/// and `mb_store` holds M * b_q for every neighbour, so the inner loop never
/// re-reads global memory nor re-applies the 3x3 transform. All storage lives
/// in the vectors so a per-thread instance allocates once for the whole image.
struct WindowCache {
    int n = 0;
    int n_neighbours = 0;
    std::vector<Eigen::Vector3d> b_store;   // n
    std::vector<float> ref_store;           // n
    std::vector<Eigen::Vector3d> mb_store;  // n_neighbours * n
    std::vector<double> dq;                 // n, candidate-level plane depths
    /// Reference window samples that are NOT masked (1) / masked (0), and how
    /// many survive. Only meaningful when `has_ref_mask`; otherwise every sample
    /// is live and n_live == n.
    std::vector<std::uint8_t> ref_live;
    int n_live = 0;
    bool has_ref_mask = false;
};

/// Plane depth at every window sample for the current candidate: depth_q =
/// rho / (n . b_q). Facing and in-front validity depend only on the plane and
/// the sample (never on the neighbour), so this runs once per candidate instead
/// of once per candidate per neighbour. A non-positive entry marks a sample that
/// is edge-on or behind the reference camera and is skipped for every view.
/// `count` receives how many samples survive, which bounds the validity quorum
/// every neighbour is then judged against.
void prepare_candidate(const WindowCache& wc, double rho, const Eigen::Vector3d& n,
                       std::vector<double>& depth_q_out, int& count) {
    const Eigen::Vector3d* const b = wc.b_store.data();
    double* const dq = depth_q_out.data();
    const double n0 = n.x();
    const double n1 = n.y();
    const double n2 = n.z();
    int valid = 0;
    for (int k = 0; k < wc.n; ++k) {
        if (wc.has_ref_mask && wc.ref_live[si(k)] == 0) {
            dq[si(k)] = 0.0;  // masked reference sample: out of the sample set
            continue;
        }
        const Eigen::Vector3d& bk = b[si(k)];
        const double nb = n0 * bk.x() + n1 * bk.y() + n2 * bk.z();
        double d = 0.0;
        if (nb < -kFacingEps && rho / nb > 0.0) {
            d = rho / nb;
            ++valid;
        }
        dq[si(k)] = d;
    }
    count = valid;
}

/// ZNCC over the window for one neighbour view, clamped to [0, 2] (2 = no
/// agreement). A window with fewer than 75% valid samples, or a neighbour patch
/// with essentially no variance, scores 2. The reference patch and the
/// per-sample plane depths `dq` are candidate-level and passed precomputed, and
/// `mb` is M * b_q per sample, so the loop only does the neighbour-specific work:
/// X_n = dq_q * (M b_q) + c, projection, sample, accumulate.
///
/// `valid_out` receives the number of window samples that projected inside the
/// neighbour image and were accumulated into the correlation. It is what tells a
/// *genuine* mismatch (a textured patch that correlates badly) from a view that
/// simply cannot see this pixel (too little of the window projects into it):
/// only the former is a vote. In a wide-baseline block — a nadir grid, where two
/// cameras 22-24 m apart at 60 m altitude share only part of their footprint —
/// most neighbour views fall into the latter class, so the distinction matters.
///
/// Masks (WP-15.3). A window sample whose projection lands on a masked pixel of
/// `view` leaves the sums like an out-of-bounds sample does, but it is not
/// counted against the neighbour: the quorum of such a view is 75% of the
/// samples that were NOT masked (and never fewer than 3), and the ZNCC is
/// normalised by the samples that remain. `n_base` is the number of live
/// reference samples the caller's `min_valid` was derived from. `voted_out` is
/// whether the view reached its quorum; for an unmasked view that is exactly
/// valid >= min_valid, as before.
double neighbour_cost(const NeighbourView& view, const float* ref, const double* dq,
                      const Eigen::Vector3d* mb, int n_samples, int n_base, int min_valid,
                      int& valid_out, bool& voted_out) {
    double ref_sum = 0.0, ref_sq = 0.0, nb_sum = 0.0, nb_sq = 0.0, cross = 0.0;
    int valid_count = 0;
    int masked_count = 0;

    for (int k = 0; k < n_samples; ++k) {
        const double depth_q = dq[si(k)];
        if (!(depth_q > 0.0)) {
            continue;  // edge-on or behind the reference camera for every view
        }
        // Even if every remaining sample were valid, a window that has already
        // lost too many cannot reach the 75% quorum: stop early.
        if (view.mask == nullptr && valid_count + (n_samples - k) < min_valid) {
            valid_out = valid_count;
            voted_out = false;
            return kNoMatchCost;
        }
        // X_n = M * (depth_q * b_q) + c = depth_q * (M b_q) + c.
        const Eigen::Vector3d x_n = depth_q * mb[si(k)] + view.c;
        const double z_n = x_n.z();
        if (!(z_n > kCameraZEps)) {
            continue;  // behind the neighbour camera
        }
        // One general path for every sensor: the shared throw-free forward model
        // inlines here, so a distorted lens costs no more than a clean one.
        double pixel[2] = {0.0, 0.0};
        const double p_cam[3] = {x_n.x(), x_n.y(), z_n};
        if (!try_project_point<double>(view.type, view.width, view.height, view.params, p_cam,
                                       pixel)) {
            continue;  // undefined projection (Frame z <= 0): invalid sample
        }
        // Convention bridge: project() puts the centre of the top-left pixel at
        // (0.5, 0.5), while sample_image() puts it at (0, 0) — integer
        // coordinates are pixel centres there. So the half-pixel shift below is
        // required; feeding the raw projection to the sampler biases every match.
        const float sx = static_cast<float>(pixel[0] - 0.5);
        const float sy = static_cast<float>(pixel[1] - 0.5);
        if (sx < -0.5F || sy < -0.5F || sx > view.max_x + 0.5F || sy > view.max_y + 0.5F) {
            continue;  // out-of-bounds sample is invalid
        }
        if (view.mask != nullptr &&
            view.mask[mask_pixel_index(view.width, view.height, sx, sy)] != 0) {
            ++masked_count;
            continue;  // masked neighbour sample: excluded from the sums
        }
        const double r = static_cast<double>(ref[si(k)]);
        const double m = static_cast<double>(
            sample_image(view.data, view.width, view.height, sx, sy));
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
        return kNoMatchCost;
    }

    const double inv = 1.0 / static_cast<double>(valid_count);
    const double ref_mean = ref_sum * inv;
    const double nb_mean = nb_sum * inv;
    const double ref_var = std::max(0.0, ref_sq - ref_sum * ref_mean);
    const double nb_var = std::max(0.0, nb_sq - nb_sum * nb_mean);
    if (ref_var <= 1e-12 || nb_var <= 1e-12) {
        return kNoMatchCost;  // flat patch carries no correlation
    }
    // sum (r - mr)(m - mn) = cross - ref_sum * nb_mean.
    const double covariance = cross - ref_sum * nb_mean;
    double z = covariance / std::sqrt(ref_var * nb_var);
    z = std::clamp(z, -1.0, 1.0);
    return 1.0 - z;
}

/// Fill the per-pixel window cache: the window bearings, the reference window
/// values (copied once so the candidate loop never touches the full arrays) and
/// M * b_q for every neighbour. Called once per pixel per half-sweep, i.e. once
/// for the ~10 candidates that follow.
void fill_window_cache(const CostContext& ctx, WindowCache& wc, int px, int py) {
    Eigen::Vector3d* const b = wc.b_store.data();
    float* const ref = wc.ref_store.data();
    // ref_values[.] block for pixel p is exactly p's window (image at p + off_k),
    // so the window values need no recomputation; only the bearings, which live
    // at the offset pixels p + off_k, are gathered.
    const std::size_t p = si(py) * si(ctx.width) + si(px);
    const float* const window = ctx.ref_values + p * si(wc.n);
    wc.has_ref_mask = ctx.ref_mask != nullptr;
    wc.n_live = wc.n;
    for (int k = 0; k < wc.n; ++k) {
        const Eigen::Vector2i off = ctx.offsets[si(k)];
        b[si(k)] = ctx.bearings[p + si(off.y()) * si(ctx.width) + si(off.x())];
        ref[si(k)] = window[si(k)];
        if (wc.has_ref_mask) {
            const bool live = ctx.ref_mask[p + si(off.y()) * si(ctx.width) + si(off.x())] == 0;
            wc.ref_live[si(k)] = live ? 1 : 0;
            wc.n_live -= live ? 0 : 1;
        }
    }
    Eigen::Vector3d* const mb = wc.mb_store.data();
    for (int j = 0; j < wc.n_neighbours; ++j) {
        const Eigen::Matrix3d& m = ctx.neighbours[si(j)].M;
        for (int k = 0; k < wc.n; ++k) {
            mb[si(j) * si(wc.n) + si(k)] = m * b[si(k)];
        }
    }
}

/// Multi-view cost: the mean of the `best_k` smallest per-neighbour costs, taken
/// over the neighbours that can actually see this pixel.
///
/// A neighbour is a *vote* only when at least 75% of the reference window
/// projects into its image (valid_count >= min_valid) — i.e. its own view of the
/// surface here is real. A neighbour that cannot see enough of the window (a
/// wide-baseline block: at 22-24 m spacing and 60 m altitude two nadir cameras
/// share only part of their footprint, so most of a pixel's neighbourhood cannot
/// map its window at all) is not a vote; folding its no-match cost (2.0) into the
/// average forces every partially-observed pixel above `max_cost` and erases it
/// from the map. Clamping `best_k` to the number of votes is the other half of
/// the same point: "average the best k of n" is a robustness rule against
/// outlier neighbours, but it presupposes n votes exist — here k must never
/// exceed the votes there are, or the average is diluted by phantom costs.
///
/// A neighbour that *does* see the window but correlates badly still returns 2.0
/// and still counts as a vote, because that is a genuine rejection of the
/// hypothesis. Only geometric invisibility is discounted.
///
/// With ctx.cost_margin > 0 the average is narrowed further (Q2): only the k
/// smallest entries within `best[0] + cost_margin` are averaged, so a view that
/// votes but is half-occluded (a high cost) stops diluting an agreeing majority.
/// A zero margin is the plain mean above, bit for bit.
double multiview_cost(const CostContext& ctx, WindowCache& wc, double rho,
                      const Eigen::Vector3d& n) {
    const int nn = wc.n_neighbours;
    // ceil(0.75 * live samples); every sample is live without a reference mask.
    const int min_valid = (3 * wc.n_live + 3) / 4;
    // The sentinel, on the selected cost's own interval: 2.0 for intensity, 1.0
    // for census. It must sit at the top of that interval so no real cost of the
    // same type can exceed a rejection.
    const double no_match = kNoMatchCost * ctx.cost_scale;
    int candidate_valid = 0;
    prepare_candidate(wc, rho, n, wc.dq, candidate_valid);
    if (wc.n_live == 0 || candidate_valid < min_valid) {
        return no_match;  // not even the whole plane covers 75% of the window
    }

    // Keep the `best_k` smallest *voting* costs. votes counts how many
    // neighbours see the pixel; k_eff = min(best_k, votes) is the cap once all
    // neighbours are in. aggregate_multiview_costs() then applies the optional
    // min+margin width (ctx.cost_margin) to narrow that average further.
    const int want = ctx.best_k;  // already in [1, nn]
    double best_store[64];
    int filled = 0;  // how many of the k smallest the prefix holds
    int votes = 0;

    // Dozens of neighbours: rare, so a vector + partial_sort instead of the
    // fixed 64-slot insertion array.
    std::vector<double> many;
    const bool many_mode = want > 64;
    if (many_mode) {
        many.reserve(si(nn));
    }

    for (int j = 0; j < nn; ++j) {
        int valid = 0;
        bool voted = false;
        const NeighbourView& view = ctx.neighbours[si(j)];
        const Eigen::Vector3d* const mb = wc.mb_store.data() + si(j) * si(wc.n);
        // (1 - ZNCC), scaled onto the selected cost's interval. A neighbour whose
        // cells are cut by the sentinel still contributes 2.0 * scale, i.e. the
        // worst possible value on that interval.
        const double c = neighbour_cost(view, wc.ref_store.data(), wc.dq.data(), mb, wc.n,
                                        wc.n_live, min_valid, valid, voted) *
                         ctx.cost_scale;
        if (!voted) {
            continue;  // this neighbour cannot see the window: not a vote
        }
        ++votes;
        if (many_mode) {
            many.push_back(c);
            continue;
        }
        if (filled < want) {
            // Insert into the sorted prefix of the k smallest.
            int i = filled;
            while (i > 0 && best_store[i - 1] > c) {
                best_store[i] = best_store[i - 1];
                --i;
            }
            best_store[i] = c;
            ++filled;
        } else if (c < best_store[want - 1]) {
            // Replace the largest kept cost; k is tiny so a shift is cheapest.
            int i = want - 1;
            while (i > 0 && best_store[i - 1] > c) {
                best_store[i] = best_store[i - 1];
                --i;
            }
            best_store[i] = c;
        }
    }

    if (votes == 0) {
        return no_match;  // no neighbour sees this pixel
    }
    const int k_eff = std::min(want, votes);
    if (many_mode) {
        std::partial_sort(many.begin(), many.begin() + k_eff, many.end());
        return aggregate_multiview_costs(many.data(), k_eff, ctx.cost_margin);
    }
    return aggregate_multiview_costs(best_store, k_eff, ctx.cost_margin);
}

/// The best hypothesis found for one pixel. A candidate replaces `best` only
/// when strictly cheaper, so the survivor is independent of the order the
/// candidates are tried in.
struct Best {
    double depth = -1.0;
    Eigen::Vector3d normal = Eigen::Vector3d(0.0, 0.0, -1.0);
    double cost = std::numeric_limits<double>::infinity();
};

void evaluate(const CostContext& ctx, WindowCache& wc, double rho, double depth,
              const Eigen::Vector3d& n, Best& best) {
    // A candidate equal to the current incumbent reproduces its cost exactly, so
    // it can never be strictly cheaper: skip it. Propagation hands over the same
    // plane many times (adjacent neighbours converge to identical floats), so
    // this drops a large share of the inner evaluations without changing a digit.
    if (depth == best.depth && n == best.normal) {
        return;
    }
    const double c = multiview_cost(ctx, wc, rho, n);
    if (c < best.cost) {
        best.cost = c;
        best.depth = depth;
        best.normal = n;
    }
}

/// Snap a hypothesis (depth, normal) into a valid plane and evaluate it.
/// Rejects a depth outside the range or a normal not facing the camera.
void evaluate_hypothesis(const CostContext& ctx, WindowCache& wc, double depth,
                         const Eigen::Vector3d& n, double depth_min, double depth_max,
                         const Eigen::Vector3d& b_p, Best& best) {
    if (!(depth > depth_min && depth < depth_max)) {
        return;
    }
    const double nb = n.dot(b_p);
    if (nb >= -kFacingEps) {
        return;  // not facing the reference camera
    }
    const double rho = depth * nb;
    evaluate(ctx, wc, rho, depth, n, best);
}

/// Propagate a neighbour pixel's (depth, normal) to pixel p, transferring the
/// plane: the neighbour's plane through its own point, re-expressed at p's
/// bearing, yields depth_p = rho' / (n . b_p).
void propagate(const CostContext& ctx, WindowCache& wc, int qx, int qy, double depth_min,
               double depth_max, const std::vector<float>& depth,
               const std::vector<float>& normals, const Eigen::Vector3d& b_p, Best& best) {
    const std::size_t q = si(qy) * si(ctx.width) + si(qx);
    const float qd = depth[q];
    if (!(qd > 0.0F)) {
        return;
    }
    const std::size_t base = q * 3;
    const Eigen::Vector3d n(static_cast<double>(normals[base + 0]),
                            static_cast<double>(normals[base + 1]),
                            static_cast<double>(normals[base + 2]));
    if (n.squaredNorm() < 1e-12) {
        return;
    }
    const double rho_q = static_cast<double>(qd) * n.dot(ctx.bearings[q]);  // through point q
    const double denom = n.dot(b_p);
    if (denom >= -kFacingEps) {
        return;  // plane faces away at p
    }
    const double depth_p = rho_q / denom;
    evaluate_hypothesis(ctx, wc, depth_p, n, depth_min, depth_max, b_p, best);
}

/// Everything one level of a pyramid search needs. The search core below is
/// level-agnostic: it is handed a reference and a neighbour list already
/// reduced to this level, its own seed and budget, and (for every level but the
/// coarsest) the hypotheses upsampled from the level beneath.
struct LevelPlan {
    const PMView* reference = nullptr;
    const std::vector<PMView>* neighbours = nullptr;
    std::uint64_t seed = 1;
    int iterations = 0;
    /// Warm-start hypotheses at this level's resolution, or null for the
    /// coarsest level's random initialisation (the pre-pyramid behaviour).
    const DepthHypotheses* warm = nullptr;
    /// The inverse-depth radius the per-iteration perturbation starts from.
    /// The coarsest level uses the configured range's span, as before; a
    /// warm-started level uses the local variation of its inherited map, so its
    /// first sweeps search around the inherited plane instead of far from it.
    double span = 0.0;
    /// Where this level's image sits in the whole image's grid at this level
    /// (PatchMatchOptions::origin_x/y/whole_width reduced to the level): a pixel
    /// (x, y) of the level image draws its random numbers as pixel
    /// (origin_y + y) * whole_width + origin_x + x. whole_width 0 means the
    /// image is the whole image, which keys a pixel by its own index.
    int origin_x = 0;
    int origin_y = 0;
    int whole_width = 0;
    /// Called after every completed half-sweep with (done, total) counted in
    /// this level's own sweeps, so a caller can map them onto the whole
    /// pyramid's. May throw (a task's cancellation); the throw propagates and
    /// the partial level is discarded.
    std::function<void(int, int)> on_sweeps;
};

/// The red-black search at one level. `plan.reference` and `plan.neighbours`
/// must be consistent (calibrations matching their images) and the options
/// validated; run_patch_match() does both once for the whole pyramid.
PatchMatchResult run_level(const LevelPlan& plan, const PatchMatchOptions& options) {
    const PMView& reference = *plan.reference;
    const std::vector<PMView>& neighbours = *plan.neighbours;
    const int width = reference.image->width();
    const int height = reference.image->height();
    const std::size_t count = si(width) * si(height);
    if (count == 0) {
        throw ValueError("stereo::run_patch_match: reference image is empty");
    }
    // The index a pixel's random stream is keyed by: its own index in the whole
    // image (see LevelPlan::origin_x), which is the pixel's index here when this
    // image is the whole image.
    const auto stream_key = [&](int px, int py) -> std::int64_t {
        if (plan.whole_width <= 0) {
            return static_cast<std::int64_t>(py) * width + px;
        }
        return static_cast<std::int64_t>(plan.origin_y + py) * plan.whole_width +
               plan.origin_x + px;
    };

    // Cost selection (DP-03). The census cost is the ZNCC of the census
    // descriptor values in [0, 1] (census_values()), computed for the reference
    // and every neighbour exactly once here. Transforming into plain FloatImage
    // arrays rather than teaching the cost core a second aggregation is what
    // keeps one ZNCC implementation, its bilinear sub-pixel sampling and its
    // variance floor -- and therefore one code path to verify. The transform is
    // O(pixels * support); the search is O(pixels * candidates * neighbours),
    // so paying it once per view per level is the cheap half of that product.
    // The reduced images a pyramid level owns are transformed here too, so a
    // census run is coarse-to-fine at every level.
    std::vector<FloatImage> census_storage;
    std::vector<const FloatImage*> view_images;  // reference first, then neighbours
    view_images.reserve(1 + neighbours.size());
    if (options.cost_type == CostType::Census) {
        // One entry per view, reserved exactly: `view_images` holds pointers into
        // this vector, and an exact reserve means no push_back can reallocate and
        // invalidate them.
        census_storage.reserve(1 + neighbours.size());
        const auto transformed = [&](const FloatImage& source) {
            census_storage.push_back(FloatImage(source.width(), source.height(), 0.0F));
            const std::vector<float> values = census_values(
                census_transform(source, options.census));
            census_storage.back().pixels().assign(values.begin(), values.end());
            return &census_storage.back();
        };
        // transform_neighbours is validated true for a search (a census cost
        // needs both sides transformed; mixing a descriptor with raw intensities
        // would be meaningless), so both views are transformed here.
        view_images.push_back(transformed(*reference.image));
        for (const PMView& view : neighbours) {
            view_images.push_back(transformed(*view.image));
        }
    } else {
        view_images.push_back(reference.image);
        for (const PMView& view : neighbours) {
            view_images.push_back(view.image);
        }
    }
    const FloatImage* const ref_pixels = view_images[0];

    // ---- Static setup ------------------------------------------------------
    const int r = options.window_radius;

    // Bearings of the reference pixels: the centre of pixel (i, j) is (i+0.5,
    // j+0.5), unproject() returns a unit camera-frame ray for it.
    std::vector<Eigen::Vector3d> bearings(count);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            bearings[si(y) * si(width) + si(x)] =
                reference.calibration.unproject(Eigen::Vector2d(static_cast<double>(x) + 0.5,
                                                                static_cast<double>(y) + 0.5));
        }
    }

    // Window offsets: multiples of window_step in [-r, r], always including the
    // axes' endpoints and the centre.
    std::vector<Eigen::Vector2i> offsets;
    {
        std::vector<int> axis;
        for (int v = -r; v <= r; v += options.window_step) {
            axis.push_back(v);
        }
        if (axis.empty() || axis.back() != r) {
            axis.push_back(r);
        }
        if (std::find(axis.begin(), axis.end(), 0) == axis.end()) {
            axis.push_back(0);
            std::sort(axis.begin(), axis.end());
        }
        offsets.reserve(axis.size() * axis.size());
        for (int dy : axis) {
            for (int dx : axis) {
                offsets.emplace_back(dx, dy);
            }
        }
    }

    // Neighbour transforms: X_n = M X_ref + c with M = Rn Rref^T. The
    // calibration is packed once in the order try_project_point() expects, and
    // the image is exposed as a raw row-major pointer so the hot loop never
    // calls through Calibration or FloatImage.
    std::vector<NeighbourView> neighbour_views;
    neighbour_views.reserve(neighbours.size());
    const Eigen::Matrix3d rref_t = reference.R.transpose();
    for (const PMView& view : neighbours) {
        NeighbourView nv;
        const Calibration& c = view.calibration;
        nv.data = view_images[1 + neighbour_views.size()]->pixels().data();
        nv.width = c.width;
        nv.height = c.height;
        nv.max_x = static_cast<float>(c.width - 1);
        nv.max_y = static_cast<float>(c.height - 1);
        nv.type = c.type;
        nv.params[0] = c.f;
        nv.params[1] = c.cx;
        nv.params[2] = c.cy;
        nv.params[3] = c.b1;
        nv.params[4] = c.b2;
        nv.params[5] = c.k1;
        nv.params[6] = c.k2;
        nv.params[7] = c.k3;
        nv.params[8] = c.k4;
        nv.params[9] = c.p1;
        nv.params[10] = c.p2;
        nv.params[11] = c.p3;
        nv.params[12] = c.p4;
        nv.M = view.R * rref_t;
        nv.c = view.t - nv.M * reference.t;
        nv.mask = view.masked != nullptr ? view.masked->data() : nullptr;
        neighbour_views.push_back(nv);
    }

    const int n_samples = static_cast<int>(offsets.size());
    const int n_neighbours = static_cast<int>(neighbour_views.size());

    // A pixel is usable when its full window lies inside the image.
    const int interior_x0 = r;
    const int interior_x1 = width - 1 - r;
    const int interior_y0 = r;
    const int interior_y1 = height - 1 - r;

    // The texture gate (below) is measured on the INTENSITY window for both cost
    // types. `min_texture_stddev` is documented as an intensity stddev on [0, 1]
    // (default one 8-bit level), so feeding it the census descriptor values --
    // mask / 65535, whose spread has nothing to do with an intensity spread --
    // would apply the caller's threshold to a quantity it was never measured on.
    // The descriptor's values are a ranking, not a brightness: in a mildly
    // textured window they are sparse and quantised, so their stddev is not
    // comparable to an intensity stddev in either direction, and gating on them
    // rejects windows the intensity gate (and the census cost's own raison
    // d'etre: low-contrast ground) would keep. Gating on the intensity window
    // keeps one meaning for both costs. The intensity image is still alive here
    // (it is the caller's, or this level's reduced reference) and for zncc it is
    // the same image the cost reads, so the gate uses it in place either way and
    // allocates nothing.
    const std::vector<float>& gate_pixels = reference.image->pixels();

    std::vector<float> ref_values(count * si(n_samples), 0.0F);
    {
        const std::vector<float>& pixels = ref_pixels->pixels();
        for (int y = interior_y0; y <= interior_y1; ++y) {
            for (int x = interior_x0; x <= interior_x1; ++x) {
                const std::size_t q = si(y) * si(width) + si(x);
                float* const dst = ref_values.data() + q * si(n_samples);
                for (int k = 0; k < n_samples; ++k) {
                    const Eigen::Vector2i off = offsets[si(k)];
                    dst[si(k)] = pixels[si(y + off.y()) * si(width) + si(x + off.x())];
                }
            }
        }
    }

    CostContext ctx;
    ctx.width = width;
    ctx.height = height;
    ctx.ref_values = ref_values.data();
    ctx.bearings = bearings.data();
    ctx.offsets = offsets.data();
    ctx.cost_scale = options.cost_type == CostType::Census ? kCensusCostScale : 1.0;
    ctx.neighbours = std::move(neighbour_views);
    {
        int k = options.best_k == 0 ? (n_neighbours + 1) / 2 : options.best_k;  // 0 = ceil(n/2)
        ctx.best_k = std::clamp(k, 1, n_neighbours);
    }
    ctx.cost_margin = options.cost_margin;
    ctx.ref_mask = reference.masked != nullptr ? reference.masked->data() : nullptr;

    const double depth_min = options.depth_min;
    const double depth_max = options.depth_max;
    int sweeps_done = 0;

    PatchMatchResult result;
    result.width = width;
    result.height = height;
    result.depth.assign(count, -1.0F);
    result.normals.assign(count * 3, 0.0F);
    result.cost.assign(count, static_cast<float>(kNoMatchCost *
                                                 (options.cost_type == CostType::Census
                                                      ? kCensusCostScale
                                                      : 1.0)));

    std::vector<std::uint8_t> active(count, 0);

    // Texture mask and the initial random hypotheses. The whole (interior) row
    // range is walked so every interior pixel has its window cache and bearings
    // filled; `active` records which ones carry a usable hypothesis.
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel
#endif
    {
        WindowCache local;
        local.n = n_samples;
        local.n_neighbours = n_neighbours;
        local.b_store.resize(si(n_samples));
        local.ref_store.resize(si(n_samples));
        local.mb_store.resize(si(n_neighbours) * si(n_samples));
        local.dq.resize(si(n_samples));
        local.ref_live.assign(si(n_samples), 1);

#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp for schedule(static)
#endif
        for (int y = interior_y0; y <= interior_y1; ++y) {
            Best best;
            for (int x = interior_x0; x <= interior_x1; ++x) {
                const std::size_t p = si(y) * si(width) + si(x);
                if (ctx.ref_mask != nullptr && ctx.ref_mask[p] != 0) {
                    continue;  // masked reference pixel: no depth, cost stays 2.0
                }
                fill_window_cache(ctx, local, x, y);
                // Reference window mean / stddev over the sampled offsets, of the
                // INTENSITY window (see gate_pixels above), for both cost types.
                // `local.ref_store` already holds this pixel's window values from
                // its own image (descriptors for census), so the intensity window
                // is read from gate_pixels instead.
                double sum = 0.0, sq = 0.0;
                for (int k = 0; k < n_samples; ++k) {
                    const Eigen::Vector2i off = offsets[si(k)];
                    const double v = static_cast<double>(
                        gate_pixels[si(y + off.y()) * si(width) + si(x + off.x())]);
                    sum += v;
                    sq += v * v;
                }
                const double inv = 1.0 / static_cast<double>(n_samples);
                const double mean = sum * inv;
                const double var = std::max(0.0, sq - sum * mean);
                if (std::sqrt(var * inv) < options.min_texture_stddev) {
                    continue;  // too flat: no depth
                }
                active[p] = 1;
                const Eigen::Vector3d& b_p = bearings[p];
                best = Best{};
                // Warm start: the plane inherited from the level beneath, at this
                // level's geometry. It is evaluated here (rather than carrying
                // the coarse level's cost over) because a cost is only
                // comparable within one level: the window is a different size in
                // scene terms, so a coarse cost would rank the inherited plane
                // against nothing. The evaluation also rejects an inherited
                // plane whose normal no longer faces the reference, which leaves
                // the fresh random draw below to seed that pixel.
                if (plan.warm != nullptr) {
                    const std::size_t base = p * 3;
                    const Eigen::Vector3d inherited(
                        static_cast<double>(plan.warm->normals[base + 0]),
                        static_cast<double>(plan.warm->normals[base + 1]),
                        static_cast<double>(plan.warm->normals[base + 2]));
                    if (inherited.squaredNorm() > 1e-12) {
                        evaluate_hypothesis(ctx, local, static_cast<double>(plan.warm->depth[p]),
                                            inherited.normalized(), depth_min, depth_max, b_p,
                                            best);
                    }
                }
                // The coarsest level's initialisation, unchanged: one random
                // depth then one random cone normal, drawn in that order so the
                // keyed stream is not reordered (see the sweep loop's note).
                if (best.depth <= 0.0) {
                    RngStream rng(plan.seed, stream_key(x, y), kInitIteration, 0);
                    const double depth = random_depth(rng, depth_min, depth_max);
                    const Eigen::Vector3d normal = random_cone_normal(rng, b_p);
                    evaluate_hypothesis(ctx, local, depth, normal, depth_min, depth_max, b_p,
                                        best);
                }
                if (best.depth > 0.0) {
                    result.depth[p] = static_cast<float>(best.depth);
                    const std::size_t base = p * 3;
                    result.normals[base + 0] = static_cast<float>(best.normal.x());
                    result.normals[base + 1] = static_cast<float>(best.normal.y());
                    result.normals[base + 2] = static_cast<float>(best.normal.z());
                    result.cost[p] = static_cast<float>(best.cost);
                }
            }
        }
    }

    // ---- Red-black sweeps --------------------------------------------------
    // Refinement schedule: at iteration `it` the perturbation scale is
    //     s = 0.5^(it+1)          (0.5 at the first iteration, halving after)
    // the depth is perturbed in inverse depth by +/- plan.span * s, and the
    // normal by a random rotation of up to 60 degrees * s. plan.span is the
    // configured inverse-depth span at the coarsest level and the local
    // variation of the inherited map at a warm-started one.
    const int adj[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
    const int far3[4][2] = {{-3, 0}, {3, 0}, {0, -3}, {0, 3}};

    const int iterations = plan.iterations;
    for (int it = 0; it < iterations; ++it) {
        const double s = std::pow(0.5, static_cast<double>(it) + 1.0);
        const double depth_delta = plan.span * s;
        const double normal_angle = kMaxNormalRefineAngle * s;

        for (int colour = 0; colour < 2; ++colour) {
            // Every pixel of this colour is updated using only opposite-colour
            // sources (adjacent and distance-3 neighbours: 3 is odd), so the
            // half-sweep is a fixed point of the parallel update and the result
            // is independent of the thread count. Rows are allocated to threads
            // in chunks of 4 so a row's workload (which depends on how many
            // pixels are `active`) does not force a fully static split.
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel
#endif
            {
                WindowCache local;
                local.n = n_samples;
                local.n_neighbours = n_neighbours;
                local.b_store.resize(si(n_samples));
                local.ref_store.resize(si(n_samples));
                local.mb_store.resize(si(n_neighbours) * si(n_samples));
                local.dq.resize(si(n_samples));
                local.ref_live.assign(si(n_samples), 1);

#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp for schedule(dynamic, 4)
#endif
                for (int py = interior_y0; py <= interior_y1; ++py) {
                    // The two colours of one row are the interleaved pixels; walk
                    // them as one contiguous double-step run (both parities of a
                    // row belong to the same iteration and a pixel never reads
                    // itself, so order within the row is irrelevant).
                    int px = interior_x0 + ((((interior_x0 + py) & 1) != colour) ? 1 : 0);
                    for (; px <= interior_x1; px += 2) {
                        const std::size_t p = si(py) * si(width) + si(px);
                        if (active[p] == 0) {
                            continue;
                        }
                        fill_window_cache(ctx, local, px, py);
                        const std::size_t base = p * 3;
                        const Eigen::Vector3d& b_p = bearings[p];
                        Best best;
                        best.depth = static_cast<double>(result.depth[p]);
                        best.normal =
                            Eigen::Vector3d(static_cast<double>(result.normals[base + 0]),
                                            static_cast<double>(result.normals[base + 1]),
                                            static_cast<double>(result.normals[base + 2]));
                        best.cost = static_cast<double>(result.cost[p]);
                        if (!(best.depth > 0.0)) {
                            // No incumbent yet: seed from a fresh random plane.
                            RngStream rng(plan.seed, stream_key(px, py),
                                          static_cast<std::int64_t>(it), 0);
                            // Sequenced draws: two calls in one argument list are
                            // evaluated in an unspecified order (clang left to
                            // right, g++ right to left), so the same seed consumed
                            // the stream in a different order and the platforms
                            // explored different planes. That one flip showed up as
                            // 2000/43200 differing depth-map pixels, a different
                            // mesh (19999 vs 20000 faces) and texture statistics on
                            // opposite sides of a calibrated bound.
                            const double depth = random_depth(rng, depth_min, depth_max);
                            const Eigen::Vector3d normal = random_cone_normal(rng, b_p);
                            evaluate_hypothesis(ctx, local, depth, normal, depth_min, depth_max,
                                                b_p, best);
                        } else {
                            // Propagation: 4 adjacent + 4 distance-3 neighbours.
                            for (const auto& d : adj) {
                                const int qx = px + d[0];
                                const int qy = py + d[1];
                                if (qx < 0 || qx >= width || qy < 0 || qy >= height) {
                                    continue;
                                }
                                propagate(ctx, local, qx, qy, depth_min, depth_max, result.depth,
                                          result.normals, b_p, best);
                            }
                            for (const auto& d : far3) {
                                const int qx = px + d[0];
                                const int qy = py + d[1];
                                if (qx < 0 || qx >= width || qy < 0 || qy >= height) {
                                    continue;
                                }
                                propagate(ctx, local, qx, qy, depth_min, depth_max, result.depth,
                                          result.normals, b_p, best);
                            }
                            // Refinement: a fresh random plane, then the current
                            // plane perturbed in inverse depth and normal.
                            RngStream rng(plan.seed, stream_key(px, py),
                                          static_cast<std::int64_t>(it), 0);
                            const double fresh_depth = random_depth(rng, depth_min, depth_max);
                            const Eigen::Vector3d fresh_normal = random_cone_normal(rng, b_p);
                            evaluate_hypothesis(ctx, local, fresh_depth, fresh_normal, depth_min,
                                                depth_max, b_p, best);

                            RngStream rng_d(plan.seed, stream_key(px, py),
                                            static_cast<std::int64_t>(it), 1);
                            const double inv_d = 1.0 / best.depth;
                            const double perturbed_inv =
                                inv_d + (2.0 * rng_d.next() - 1.0) * depth_delta;
                            if (perturbed_inv > 0.0) {
                                RngStream rng_n(plan.seed, stream_key(px, py),
                                                static_cast<std::int64_t>(it), 2);
                                const Eigen::Vector3d perturbed =
                                    perturb_normal(rng_n, best.normal, normal_angle);
                                evaluate_hypothesis(ctx, local, 1.0 / perturbed_inv, perturbed,
                                                    depth_min, depth_max, b_p, best);
                            }
                        }
                        if (best.depth > 0.0) {
                            result.depth[p] = static_cast<float>(best.depth);
                            result.normals[base + 0] = static_cast<float>(best.normal.x());
                            result.normals[base + 1] = static_cast<float>(best.normal.y());
                            result.normals[base + 2] = static_cast<float>(best.normal.z());
                            result.cost[p] = static_cast<float>(best.cost);
                        }
                    }
                }
            }
            if (plan.on_sweeps) {
                ++sweeps_done;
                plan.on_sweeps(sweeps_done, 2 * iterations);
            }
        }
    }

    // ---- Finalisation ------------------------------------------------------
    // A zero-iteration search has no sweeps to report, so the caller still gets
    // one "finished" tick rather than a progress bar that never leaves 0.
    if (plan.on_sweeps && iterations == 0) {
        plan.on_sweeps(1, 1);
    }
    for (std::size_t p = 0; p < count; ++p) {
        if (ctx.ref_mask != nullptr && ctx.ref_mask[p] != 0) {
            // The sentinel the spec fixes for a masked pixel, on either cost's
            // scale: depth -1, cost 2.0.
            result.depth[p] = -1.0F;
            result.cost[p] = 2.0F;
            result.normals[p * 3 + 0] = 0.0F;
            result.normals[p * 3 + 1] = 0.0F;
            result.normals[p * 3 + 2] = 0.0F;
            continue;
        }
        if (result.depth[p] <= 0.0F || static_cast<double>(result.cost[p]) > options.max_cost) {
            result.depth[p] = -1.0F;
            result.normals[p * 3 + 0] = 0.0F;
            result.normals[p * 3 + 1] = 0.0F;
            result.normals[p * 3 + 2] = 0.0F;
        }
    }

    return result;
}

/// Validates a whole run (reference, neighbours, options) before any level is
/// touched, so a bad call is rejected identically whether it resolves to one
/// level or five.
void validate_run(const PMView& reference, const std::vector<PMView>& neighbours,
                  const PatchMatchOptions& options) {
    if (reference.image == nullptr) {
        throw ValueError("stereo::run_patch_match: reference image is null");
    }
    if (reference.image->width() != reference.calibration.width ||
        reference.image->height() != reference.calibration.height) {
        throw ValueError("stereo::run_patch_match: reference calibration does not match image size");
    }
    if (neighbours.empty()) {
        throw ValueError("stereo::run_patch_match: no neighbour views");
    }
    if (reference.masked != nullptr &&
        reference.masked->size() != si(reference.image->width()) * si(reference.image->height())) {
        throw ValueError("stereo::run_patch_match: reference mask size does not match the image");
    }
    for (std::size_t i = 0; i < neighbours.size(); ++i) {
        if (neighbours[i].image == nullptr) {
            throw ValueError("stereo::run_patch_match: neighbour image is null");
        }
        if (neighbours[i].masked != nullptr &&
            neighbours[i].masked->size() !=
                si(neighbours[i].image->width()) * si(neighbours[i].image->height())) {
            throw ValueError("stereo::run_patch_match: neighbour mask size does not match the image");
        }
        if (neighbours[i].image->width() != neighbours[i].calibration.width ||
            neighbours[i].image->height() != neighbours[i].calibration.height) {
            throw ValueError(
                "stereo::run_patch_match: neighbour calibration does not match image size");
        }
    }
    if (!(options.depth_min > 0.0) || !(options.depth_max > options.depth_min)) {
        throw ValueError("stereo::run_patch_match: depth range must satisfy 0 < min < max");
    }
    if (options.window_radius < 0) {
        throw ValueError("stereo::run_patch_match: window_radius must be non-negative");
    }
    if (options.window_step < 1) {
        throw ValueError("stereo::run_patch_match: window_step must be at least 1");
    }
    if (options.iterations < 0) {
        throw ValueError("stereo::run_patch_match: iterations must be non-negative");
    }
    if (options.best_k < 0) {
        throw ValueError("stereo::run_patch_match: best_k must be non-negative");
    }
    if (!(options.cost_margin >= 0.0 && options.cost_margin <= 2.0)) {
        throw ValueError("stereo::run_patch_match: cost_margin must be in [0, 2]");
    }
    if (options.pyramid_levels < 0) {
        throw ValueError("stereo::run_patch_match: pyramid_levels must be non-negative");
    }
    if (options.pyramid_levels != 1 && options.pyramid_min_size <= 0) {
        throw ValueError("stereo::run_patch_match: pyramid_min_size must be positive");
    }
    if (options.cost_type == CostType::Census) {
        if (options.census.window_radius < 1) {
            throw ValueError("stereo::run_patch_match: census window_radius must be positive");
        }
        if (options.census.wide && options.census.window_radius > kCensusMaxRadius) {
            throw ValueError(
                "stereo::run_patch_match: a wide census needs census window_radius <= 4 "
                "(four arms of window_radius comparisons, 16 bits)");
        }
        if (!options.census.wide && options.census.window_radius != 1) {
            throw ValueError(
                "stereo::run_patch_match: the 3x3 census requires census window_radius == 1");
        }
        if (!options.census.transform_neighbours) {
            // The search correlates the reference window against each neighbour,
            // so both sides must be descriptors. transform_neighbours=false is a
            // reference-only mode for callers computing a mask; it is not a
            // valid search configuration.
            throw ValueError(
                "stereo::run_patch_match: the census cost requires census.transform_neighbours");
        }
    }
}

}  // namespace

std::vector<int> patch_match_iteration_plan(int width, int height,
                                            const PatchMatchOptions& options) {
    const int levels = pyramid_level_count(width, height, options.pyramid_levels,
                                           options.pyramid_min_size, options.window_radius);
    return pyramid_iterations(levels, options.iterations);
}

double patch_match_default_max_cost(CostType type) {
    // Each cost is (1 - ZNCC) on its own interval: intensity in [0, 2], census
    // (1 - ZNCC) / 2 in [0, 1]. Both defaults sit above that interval's chance
    // value (1.0 and 0.5 respectively, where the correlation is zero), so a
    // non-match never passes the cut on its own. The census descriptor is
    // coarser than 8-bit intensity, so an otherwise-correct pixel correlates a
    // little less sharply and its true-plane cost sits slightly higher (measured
    // ~0.03 against the intensity cost's ~0.01 on the noisy plane fixture, on
    // the census cost's own halved scale). The census default is therefore the
    // more permissive 0.6: still above the 0.5 chance level, and below the 1.0
    // rejection sentinel, which leaves room above the descriptor's higher
    // correct-match floor.
    return type == CostType::Census ? 0.6 : 0.5;
}

std::vector<float> masked_support_fraction(const PMView& reference,
                                           const std::vector<PMView>& neighbours,
                                           const PatchMatchResult& result,
                                           const PatchMatchOptions& options) {
    validate_run(reference, neighbours, options);
    const int width = reference.image->width();
    const int height = reference.image->height();
    const std::size_t count = si(width) * si(height);
    if (result.width != width || result.height != height || result.depth.size() != count ||
        result.normals.size() != count * 3) {
        throw ValueError("stereo::masked_support_fraction: result does not match the reference");
    }
    std::vector<float> fraction(count, 0.0F);
    if (reference.masked == nullptr) {
        bool any = false;
        for (const PMView& view : neighbours) {
            any = any || view.masked != nullptr;
        }
        if (!any) {
            return fraction;
        }
    }

    // Window offsets, as the search builds them.
    const int r = options.window_radius;
    std::vector<Eigen::Vector2i> offsets;
    {
        std::vector<int> axis;
        for (int v = -r; v <= r; v += options.window_step) {
            axis.push_back(v);
        }
        if (axis.empty() || axis.back() != r) {
            axis.push_back(r);
        }
        if (std::find(axis.begin(), axis.end(), 0) == axis.end()) {
            axis.push_back(0);
            std::sort(axis.begin(), axis.end());
        }
        for (int dy : axis) {
            for (int dx : axis) {
                offsets.emplace_back(dx, dy);
            }
        }
    }

    const Eigen::Matrix3d rref_t = reference.R.transpose();
    std::vector<NeighbourView> views;
    views.reserve(neighbours.size());
    for (const PMView& pm : neighbours) {
        NeighbourView nv;
        const Calibration& c = pm.calibration;
        nv.data = pm.image->pixels().data();
        nv.width = c.width;
        nv.height = c.height;
        nv.max_x = static_cast<float>(c.width - 1);
        nv.max_y = static_cast<float>(c.height - 1);
        nv.type = c.type;
        nv.params[0] = c.f;
        nv.params[1] = c.cx;
        nv.params[2] = c.cy;
        nv.params[3] = c.b1;
        nv.params[4] = c.b2;
        nv.params[5] = c.k1;
        nv.params[6] = c.k2;
        nv.params[7] = c.k3;
        nv.params[8] = c.k4;
        nv.params[9] = c.p1;
        nv.params[10] = c.p2;
        nv.params[11] = c.p3;
        nv.params[12] = c.p4;
        nv.M = pm.R * rref_t;
        nv.c = pm.t - nv.M * reference.t;
        nv.mask = pm.masked != nullptr ? pm.masked->data() : nullptr;
        views.push_back(nv);
    }

    const std::uint8_t* const ref_mask =
        reference.masked != nullptr ? reference.masked->data() : nullptr;
    const auto bearing_at = [&](int x, int y) {
        return reference.calibration.unproject(
            Eigen::Vector2d(static_cast<double>(x) + 0.5, static_cast<double>(y) + 0.5));
    };

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::size_t p = si(y) * si(width) + si(x);
            const double depth = static_cast<double>(result.depth[p]);
            if (!(depth > 0.0)) {
                continue;
            }
            const Eigen::Vector3d n(static_cast<double>(result.normals[p * 3 + 0]),
                                    static_cast<double>(result.normals[p * 3 + 1]),
                                    static_cast<double>(result.normals[p * 3 + 2]));
            const double rho = depth * n.dot(bearing_at(x, y));
            long total = 0;
            long masked = 0;
            for (const Eigen::Vector2i& off : offsets) {
                const int sx0 = x + off.x();
                const int sy0 = y + off.y();
                if (sx0 < 0 || sy0 < 0 || sx0 >= width || sy0 >= height) {
                    continue;
                }
                const bool ref_masked = ref_mask != nullptr && ref_mask[si(sy0) * si(width) + si(sx0)] != 0;
                const Eigen::Vector3d b = bearing_at(sx0, sy0);
                const double nb = n.dot(b);
                if (!(nb < -kFacingEps) || !(rho / nb > 0.0)) {
                    continue;
                }
                const double depth_q = rho / nb;
                for (const NeighbourView& view : views) {
                    const Eigen::Vector3d x_n = depth_q * (view.M * b) + view.c;
                    if (!(x_n.z() > kCameraZEps)) {
                        continue;
                    }
                    double pixel[2] = {0.0, 0.0};
                    const double p_cam[3] = {x_n.x(), x_n.y(), x_n.z()};
                    if (!try_project_point<double>(view.type, view.width, view.height, view.params,
                                                   p_cam, pixel)) {
                        continue;
                    }
                    const float sx = static_cast<float>(pixel[0] - 0.5);
                    const float sy = static_cast<float>(pixel[1] - 0.5);
                    if (sx < -0.5F || sy < -0.5F || sx > view.max_x + 0.5F ||
                        sy > view.max_y + 0.5F) {
                        continue;
                    }
                    ++total;
                    if (ref_masked || (view.mask != nullptr &&
                                       view.mask[mask_pixel_index(view.width, view.height, sx,
                                                                  sy)] != 0)) {
                        ++masked;
                    }
                }
            }
            if (total > 0) {
                fraction[p] = static_cast<float>(static_cast<double>(masked) /
                                                 static_cast<double>(total));
            }
        }
    }
    return fraction;
}

PatchMatchResult run_patch_match(const PMView& reference, const std::vector<PMView>& neighbours,
                                 const PatchMatchOptions& options) {
    validate_run(reference, neighbours, options);

    const int width = reference.image->width();
    const int height = reference.image->height();
    const std::vector<int> iterations_by_level = patch_match_iteration_plan(width, height, options);
    const int level_count = static_cast<int>(iterations_by_level.size());

    // Half-sweeps over the WHOLE pyramid, so the fraction a caller sees is
    // monotone across level boundaries and reaches 1.0 only at the end.
    int total_sweeps = 0;
    for (const int iterations : iterations_by_level) {
        total_sweeps += 2 * std::max(iterations, 0);
    }
    int done_before = 0;  // half-sweeps finished by the coarser levels

    // The pyramid's images. A single-level run allocates nothing: `image(0)` of
    // a one-level DepthPyramid is the caller's reference image.
    DepthPyramid pyramid;
    pyramid.reference = reference.image;
    pyramid.calibrations.push_back(reference.calibration);
    if (level_count > 1) {
        pyramid = build_depth_pyramid(*reference.image, reference.calibration, level_count);
    }
    // Coarsest first: every level beyond the first inherits the level beneath.
    DepthHypotheses inherited;
    PatchMatchResult result;
    for (int level = 0; level < level_count; ++level) {
        const int from_finest = level_count - 1 - level;  // 0 = the reference resolution
        const int iterations = iterations_by_level[si(level)];

        // This level's neighbour images, derived for this level only and freed
        // when the iteration ends. Holding a reduced copy of every neighbour for
        // every level costs sum(f * N) images for the whole run -- on a 5-level
        // block of 16 neighbours that is most of the process's memory, and only
        // one level's worth is ever live. Level f is the original reduced f
        // times, one halving at a time (the same chain the reference pyramid
        // follows, so truncating sizes and the `- W/2 * 0.5` term of the
        // principal-point formula stay consistent between a level's reference
        // and its neighbours), which is bit-identical to reusing the level
        // above: a halving is a pure function of its input.
        std::vector<FloatImage> reduced_neighbours;
        std::vector<Calibration> reduced_calibrations;
        if (from_finest > 0) {
            reduced_neighbours.reserve(neighbours.size());
            reduced_calibrations.reserve(neighbours.size());
            for (std::size_t i = 0; i < neighbours.size(); ++i) {
                // from_finest >= 1 here, so the first halving always reads the
                // original and each later one reads the level above it.
                FloatImage reduced = pyramid_downsample(*neighbours[i].image);
                Calibration reduced_calibration =
                    scaled_calibration(neighbours[i].calibration, 2);
                for (int halvings = 1; halvings < from_finest; ++halvings) {
                    reduced = pyramid_downsample(reduced);
                    reduced_calibration = scaled_calibration(reduced_calibration, 2);
                }
                reduced_neighbours.push_back(std::move(reduced));
                reduced_calibrations.push_back(reduced_calibration);
            }
        }

        // Exclusion flags reduced to this level (any masked source pixel masks
        // its reduced pixel); empty vectors when the view carries no mask.
        std::vector<std::uint8_t> reference_mask;
        std::vector<std::vector<std::uint8_t>> neighbour_masks(neighbours.size());
        if (reference.masked != nullptr && from_finest > 0) {
            reference_mask = pyramid_downsample_mask(*reference.masked, width, height, from_finest);
        }
        for (std::size_t i = 0; i < neighbours.size(); ++i) {
            if (neighbours[i].masked != nullptr && from_finest > 0) {
                neighbour_masks[i] =
                    pyramid_downsample_mask(*neighbours[i].masked, neighbours[i].image->width(),
                                            neighbours[i].image->height(), from_finest);
            }
        }

        PMView level_reference;
        level_reference.calibration = pyramid.calibration_from_finest(from_finest);
        level_reference.R = reference.R;
        level_reference.t = reference.t;
        level_reference.image = &pyramid.image(level);
        if (reference.masked != nullptr) {
            level_reference.masked = from_finest == 0 ? reference.masked : &reference_mask;
        }

        std::vector<PMView> level_neighbours;
        level_neighbours.reserve(neighbours.size());
        for (std::size_t i = 0; i < neighbours.size(); ++i) {
            PMView view;
            view.calibration = from_finest == 0 ? neighbours[i].calibration
                                                : reduced_calibrations[i];
            view.R = neighbours[i].R;
            view.t = neighbours[i].t;
            view.image = from_finest == 0 ? neighbours[i].image : &reduced_neighbours[i];
            if (neighbours[i].masked != nullptr) {
                view.masked = from_finest == 0 ? neighbours[i].masked : &neighbour_masks[i];
            }
            level_neighbours.push_back(std::move(view));
        }

        // The radius the random search perturbs from. The coarsest level keeps
        // the configured inverse-depth range (the pre-pyramid behaviour). A
        // warm-started level starts from the local variation of its inherited
        // map instead -- floored so a degenerate map still searches, and capped
        // at the configured range so it can never explore further than a flat
        // run's first sweep would.
        const double configured_span = 1.0 / options.depth_min - 1.0 / options.depth_max;
        double span = configured_span;
        if (level > 0 && inherited.width > 0) {
            const double local_span =
                pyramid_search_span(inherited.depth, inherited.width, inherited.height,
                                    options.window_radius, configured_span / 64.0);
            span = std::min(configured_span, local_span);
        }
        // A caller that searches a piece of a larger map supplies the radius the
        // whole map gives, so the piece never derives it from its own extent.
        if (level > 0 && static_cast<std::size_t>(level) <= options.level_spans.size()) {
            span = options.level_spans[static_cast<std::size_t>(level) - 1];
        }

        LevelPlan level_plan;
        level_plan.reference = &level_reference;
        level_plan.neighbours = &level_neighbours;
        level_plan.seed = pyramid_level_seed(options.seed, from_finest);
        level_plan.iterations = iterations;
        level_plan.warm = inherited.width > 0 ? &inherited : nullptr;
        level_plan.span = span;
        level_plan.origin_x = options.origin_x >> from_finest;
        level_plan.origin_y = options.origin_y >> from_finest;
        level_plan.whole_width =
            options.whole_width > 0 ? options.whole_width >> from_finest : 0;
        if (options.on_sweep) {
            level_plan.on_sweeps = [&](int done, int level_total) {
                const int level_done = done_before + std::min(done, level_total);
                const double fraction =
                    total_sweeps > 0 ? static_cast<double>(level_done) /
                                           static_cast<double>(total_sweeps)
                                     : 1.0;
                options.on_sweep(std::min(fraction, 1.0));
            };
        }

        result = run_level(level_plan, options);
        done_before += 2 * std::max(iterations, 0);
        if (options.stop_after_levels > 0 && level + 1 >= options.stop_after_levels) {
            return result;
        }

        if (level + 1 < level_count) {
            // Carry the map up to the NEXT level's resolution. Depth along a
            // bearing and a reference-frame normal both survive a level change
            // unchanged (see depth_pyramid.hpp), so this is a bilinear
            // interpolation with the hole-aware weights, nothing else.
            const int next_from_finest = level_count - 2 - level;
            const Calibration& next_calibration =
                pyramid.calibration_from_finest(next_from_finest);
            DepthHypotheses coarse;
            coarse.width = result.width;
            coarse.height = result.height;
            coarse.depth = std::move(result.depth);
            coarse.normals = std::move(result.normals);
            inherited = pyramid_upsample(coarse, next_calibration.width, next_calibration.height);
        }
    }
    return result;
}

}  // namespace alphashape::stereo
