#pragma once

// Multi-view PatchMatch depth estimation. For one reference view, iterate over
// depth and normal candidates (propagate + random search, red-black sweeps),
// aggregating a photometric cost over the selected neighbour views. The result
// is a per-pixel depth (distance along the bearing, see DepthMap), an optional
// normal, and the final cost.

#include <atomic>
#include <cstdint>
#include <functional>
#include <vector>

#include <Eigen/Core>

#include "common/algorithm/stereo/census.hpp"
#include "image/image.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape::stereo {

/// Which photometric cost the search minimises.
///
/// Zncc    the intensity cost (1 - ZNCC), in [0, 2] with 1.0 at zero
///         correlation. The original cost; assumes the two views of a surface
///         point differ by a gain and a bias, which real photo sets only
///         approximately do.
/// Census  (1 - ZNCC) / 2 computed on the census descriptor values (census.hpp):
///         each pixel's 16-bit census mask is read as a sample in [0, 1]
///         (mask / 65535) and the existing ZNCC aggregation runs on those
///         values. The half factor puts this cost on its own [0, 1] interval,
///         so its max_cost default (0.6) is a fraction of
///         that interval. The descriptor is invariant to any monotone intensity
///         change, so this survives exposure, white-balance and gamma
///         differences between overlapping images and keeps a usable signal on
///         low-contrast ground where an intensity correlation is noise. Reusing
///         the ZNCC core also keeps the sub-pixel bilinear sampling and the
///         variance floor, which a per-sample Hamming mean would lose.
///
/// The two costs have different intervals (intensity [0, 2], census [0, 1]) and
/// therefore different max_cost defaults. Their zero-correlation (chance) points
/// are 1.0 and 0.5 respectively -- half of each interval -- and
/// patch_match_default_max_cost() supplies a threshold above that for each.
enum class CostType {
    Zncc = 0,
    Census = 1,
};

struct PMView {
    const FloatImage* image = nullptr;   // luminance at depth-map resolution
    Calibration calibration;             // matches image resolution (scaled_calibration)
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();  // world->camera
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
    /// Optional per-pixel exclusion flags at the image's resolution:
    /// width * height bytes, non-zero = masked. A masked reference pixel gets no
    /// depth (depth -1, cost 2.0) and is never a propagation source; a masked
    /// window sample, on either side, leaves the ZNCC sums and the sums are
    /// normalised by the samples that remain. Null (the default) masks nothing
    /// and the search is bit-identical to a run that never had masks.
    const std::vector<std::uint8_t>* masked = nullptr;
};

/// Called at the end of every refinement sweep with the fraction of the search
/// finished (0..1), so a front end can move a progress bar inside one camera
/// and a caller can cancel between sweeps. The hook may throw (a task's
/// CancelledError); both the CPU and the GPU implementation let it propagate
/// unchanged, which discards the half-swept map.
using SweepProgress = std::function<void(double fraction)>;

/// Optional wall-clock and work counters of a CPU search, summed over every call
/// that is handed the same instance (cameras, tiles, pyramid levels). Timing
/// only: nothing here changes what is computed. Times are nanoseconds of wall
/// clock; the work counters are summed over threads.
struct PatchMatchPhaseTimes {
    std::atomic<std::int64_t> total_ns{0};     ///< whole run_patch_match calls
    std::atomic<std::int64_t> setup_ns{0};     ///< bearings, window values, neighbour packing
    std::atomic<std::int64_t> init_ns{0};      ///< texture gate and first hypotheses
    std::atomic<std::int64_t> sweeps_ns{0};    ///< red-black propagation and refinement
    std::atomic<std::int64_t> finalise_ns{0};  ///< cost cut-off and masked pixels
    std::atomic<std::int64_t> evaluated{0};    ///< candidate planes costed
    std::atomic<std::int64_t> skipped_incumbent{0};  ///< candidates equal to the current best
    std::atomic<std::int64_t> skipped_repeat{0};     ///< candidates already costed for the pixel
};

struct PatchMatchOptions {
    double depth_min = 0.0;
    double depth_max = 0.0;
    int window_radius = 5;       // window is (2r+1)^2, sampled every window_step px
    int window_step = 2;
    int iterations = 6;          // red-black sweeps
    int best_k = 0;              // neighbours averaged per pixel; 0 = ceil(n/2)
    /// Adaptive min+margin aggregation (Q2). When > 0, the per-pixel average is
    /// taken over only those of the `best_k` smallest voting costs that lie
    /// within `cost_margin` of the smallest one (best[0] + cost_margin), so an
    /// occluded neighbour whose cost is dragged up cannot pull a correct
    /// hypothesis's average with it; k_adaptive is in [1, k_eff]. 0 (the
    /// default) keeps the plain mean of the best k, bit-identically: the old
    /// arithmetic path runs untouched. The margin is on the selected cost's own
    /// interval (intensity (1 - ZNCC) in [0, 2], census in [0, 1]); valid range
    /// [0, 2]. On the census interval a margin above 1 behaves like "keep all".
    double cost_margin = 0.0;
    /// Final pixels whose cost is above this get depth -1. The value is on the
    /// selected cost's interval: intensity (1 - ZNCC) in [0, 2] (1.0 = zero
    /// correlation), census (1 - ZNCC) / 2 in [0, 1]. A task that exposes the
    /// cost as a choice should default it per cost type
    /// (patch_match_default_max_cost()); this struct's 0.5 is the intensity
    /// threshold the search has always used.
    double max_cost = 0.5;
    /// Skip reference windows flatter than this. The gate is measured on the
    /// INTENSITY window for both cost types (a census run reads the same pixels
    /// through the descriptor's transform instead), so this stays an intensity
    /// stddev on [0, 1], roughly one 8-bit level.
    double min_texture_stddev = 1.0 / 255.0;
    /// Photometric cost the search minimises. Zncc by default: selecting census
    /// is an explicit accuracy/robustness trade a caller opts into (it costs one
    /// extra transform per view and a second correlation arithmetic).
    CostType cost_type = CostType::Zncc;
    /// Census transform parameters, used when cost_type == CostType::Census.
    /// The descriptor radius is independent of `window_radius`: it describes a
    /// pixel's own neighbourhood, while `window_radius` is the patch the search
    /// correlates.
    CensusOptions census = {};
    /// Coarse-to-fine search. 1 = a single level at the reference
    /// resolution (the pre-pyramid behaviour), 0 = automatic (as many halvings
    /// as keep the shorter side at or above `pyramid_min_size`), N > 1 = exactly
    /// N levels, clamped to what the geometry and the iteration budget allow.
    /// See depth_pyramid.hpp for the plan.
    int pyramid_levels = 0;
    /// The shortest side, in pixels, an automatic pyramid stops shrinking at.
    /// Ignored by an explicit level count.
    int pyramid_min_size = 256;
    std::uint64_t seed = 1;
    /// Tiling support (tiled_patch_match.hpp). When the reference image handed
    /// to the search is a crop of a larger one, these say where the crop sits so
    /// every pixel draws the random hypotheses it would have drawn in the whole
    /// image: the per-pixel stream is keyed by the pixel's index in the WHOLE
    /// image at each pyramid level, not by its index in the crop. `origin_*` is
    /// the crop's top-left pixel in the whole image at the reference resolution
    /// and must be a multiple of the pyramid's coarsest reduction (2^(levels-1))
    /// so a halving of the crop lands on the whole image's halving;
    /// `whole_width` is the whole image's width at the reference resolution.
    /// The defaults (0, 0, 0 = "this image is the whole image") leave the search
    /// exactly as it was.
    int origin_x = 0;
    int origin_y = 0;
    int whole_width = 0;
    /// Perturbation radii of the warm-started levels, coarsest warm level first
    /// (entry i is the radius of pyramid level i + 1 counted from the coarsest),
    /// that replace the radius a level would derive from the map it inherits.
    /// Empty (the default) derives them as always. A tiled search supplies the
    /// radii of the WHOLE map (tiled_patch_match.hpp) so that no tile's search
    /// depends on its own extent.
    std::vector<double> level_spans;
    /// When positive, run only the first N pyramid levels (coarsest first) and
    /// return the last of them, at that level's resolution. 0 runs them all.
    int stop_after_levels = 0;
    /// Optional per-sweep progress. Not part of a map's identity and never
    /// persisted; empty means "report nothing".
    SweepProgress on_sweep;
    /// Where to add this search's phase timers; null (the default) records none.
    PatchMatchPhaseTimes* phase_times = nullptr;
};

/// Aggregate one pixel's per-neighbour costs for the multi-view term.
///
/// `sorted` holds `count` per-neighbour costs in ascending order (the `best_k`
/// smallest votes, after clamping to the vote count). For `margin <= 0` this is
/// exactly the plain mean of all `count` entries — the historical arithmetic,
/// kept untouched so a zero margin stays bit-identical. For `margin > 0` only
/// the leading entries with `cost <= sorted[0] + margin` are averaged, i.e. an
/// adaptive k in [1, count]: occluded neighbours fall outside the margin and
/// stop diluting the average, while several agreeing views still all count.
/// The sum runs in ascending order so CPU and GPU agree deterministically.
/// `count` must be at least 1; the returned value is never NaN.
double aggregate_multiview_costs(const double* sorted, int count, double margin);

/// The iterations each level of the search runs, coarsest first. A run's level
/// count and per-level budget in one place, so a front end, the replica in the
/// GPU path and the tests all read the same plan. `size` is the level count.
/// The finest entry is the reference resolution; its neighbours are
/// geometrically one half further out per step.
std::vector<int> patch_match_iteration_plan(int width, int height,
                                            const PatchMatchOptions& options);

/// The `max_cost` a run should start from for `type`, on that type's own
/// interval (intensity [0, 2], census [0, 1]).
///
/// ZNCC keeps the historical 0.5. Census uses 0.6: the descriptor is coarser
/// than 8-bit intensity, so an otherwise-correct pixel correlates a little less
/// sharply and its true-plane cost sits a little above the intensity cost's
/// (measured ~0.015 against ~0.009 on the noisy plane fixture, both halved),
/// so the default is made more permissive so the stricter descriptor does not
/// cut pixels the intensity run keeps. 0.6 is still above the census cost's
/// chance value of 0.5 (zero correlation) and below its 1.0 rejection sentinel.
/// The figure is our own calibration on our fixtures, not a value taken from a
/// paper.
double patch_match_default_max_cost(CostType type);

struct PatchMatchResult {
    int width = 0, height = 0;
    std::vector<float> depth;    // -1 = none
    std::vector<float> normals;  // 3*N, camera frame of the reference
    std::vector<float> cost;     // N
};

/// Fraction, in [0, 1], of the window samples supporting pixel (x, y) of a
/// finished map that were masked (`filter_mask`). The support of a
/// pixel is every reference window sample paired with every neighbour whose
/// image the sample projects into, on the final plane (depth, normal); a pair is
/// masked when the reference sample or the neighbour sample it lands on is
/// flagged by PMView::masked. A pixel without a plane (depth <= 0) or without
/// any support returns 0. `result` must be at the reference's resolution.
std::vector<float> masked_support_fraction(const PMView& reference,
                                           const std::vector<PMView>& neighbours,
                                           const PatchMatchResult& result,
                                           const PatchMatchOptions& options);

PatchMatchResult run_patch_match(const PMView& reference, const std::vector<PMView>& neighbours,
                                 const PatchMatchOptions& options);

}  // namespace alphashape::stereo
