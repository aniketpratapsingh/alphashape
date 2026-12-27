#pragma once

// structure_builder.hpp -- incremental structure-from-motion.
//
// Clean-room implementation from the published literature only:
//   * N. Snavely, S. Seitz, R. Szeliski, "Photo Tourism: Exploring Photo
//     Collections in 3D" (SIGGRAPH 2006) -- the incremental pipeline: choose an
//     initial pair, add cameras one at a time by resection, triangulate new
//     tracks as cameras join, and refine everything with bundle adjustment.
//   * J. L. Schonberger & J.-M. Frahm, "Structure-from-Motion Revisited"
//     (CVPR 2016) -- the modern formulation of the same steps: rank the initial
//     pairs, prefer well-parallaxed two-view geometries, register the next-best
//     camera, filter by reprojection error and parallax between rounds.
//
// None of the constants here are taken from any reference implementation; they
// are our own defaults and are documented in structure_builder.cpp.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "common/algorithm/sfm/absolute_pose.hpp"
#include "common/core/types.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape::sfm {

/// One input camera plus its keypoints. `pixels` is in the Calibration pixel
/// convention (top-left pixel centre = (0.5, 0.5)); the index into `pixels` is
/// the keypoint index used by PairMatches / Track observations.
struct BuilderCamera {
    std::int32_t id = -1;
    Calibration calibration;
    std::vector<Eigen::Vector2d> pixels;
    /// Already-aligned camera to keep when continuing an alignment.
    std::optional<AbsolutePose> initial_pose;
    /// Keep `initial_pose` exactly: the camera is a constant in every bundle
    /// adjustment (an incremental add of new cameras to a settled block). Only
    /// meaningful with an initial_pose; when any camera is held the held cameras
    /// supply the whole gauge, so no scale anchor is added.
    bool hold_pose = false;
    /// Sensor grouping key. Cameras that share a non-negative `sensor_id` share
    /// one calibration in bundle adjustment, so self-calibration refines one
    /// lens per physical sensor rather than one per photo. A negative value
    /// (the default) makes the camera its own sensor, which -- with the
    /// minimum-camera gate below -- leaves its intrinsics fixed, the historical
    /// behaviour.
    std::int32_t sensor_id = -1;
};

/// Per-sensor metadata the builder needs to honour a sensor's held coefficients.
struct BuilderSensor {
    std::int32_t id = -1;
    /// Coefficients held fixed during self-calibration (Sensor::fixed_params),
    /// named as in kCalibrationParamNames. A coefficient named here is never
    /// freed, whatever the refinement schedule would otherwise allow.
    std::vector<std::string> fixed_params;
    /// True when the seed calibration came from a guessed focal length (the
    /// AddPhotos fallback used when EXIF carries no metric focal). Such a lens
    /// is refined even when BuilderOptions::fit_intrinsics is off: a guess is
    /// not a measured lens, and holding it fixed bends the block.
    bool estimated_focal = false;
};

struct BuilderInput {
    std::vector<BuilderCamera> cameras;
    /// Optional per-sensor metadata, matched to BuilderCamera::sensor_id. A
    /// sensor id with no entry here simply has no held coefficients.
    std::vector<BuilderSensor> sensors;
    std::vector<PairMatches> matches;  ///< verified pair matches (camera ids)
    std::vector<Track> tracks;         ///< tracks over those keypoints;
                                       ///< .point = initial point if continuing
};

/// The built-in calibrated-camera minimum. `BuilderOptions::min_resection_points`
/// defaulting to exactly this value is how the builder recognises that the
/// caller left the default: an estimated-focal sensor then uses
/// `min_resection_points_estimated`. Any other value is an explicit caller
/// minimum and applies to every camera, estimated lenses included.
inline constexpr std::size_t kDefaultMinResectionPoints = 12;

/// Every tunable in this builder (all ours; see structure_builder.cpp).
struct BuilderOptions {
    std::size_t min_pair_inliers = 30;     ///< initial-pair candidates
    double min_init_parallax_deg = 3.0;    ///< initial pair: median triangulation angle
    std::size_t init_pair_candidates = 30; ///< evaluate the top-N pairs by match count
    /// Minimum triangulated observations a calibrated camera needs before a
    /// resection is attempted (the historical 12).
    std::size_t min_resection_points = kDefaultMinResectionPoints;
    /// For a sensor whose focal is only a guess, P3P needs 3 and 6 leaves the
    /// RANSAC room to reject an outlier while staying usable on blocks where
    /// neighbouring views share few triangulated points; such a resection must
    /// also leave this many validated inliers after the solve. Only used when
    /// the caller left min_resection_points at its default; an explicit
    /// min_resection_points wins for every camera, including an estimated lens.
    std::size_t min_resection_points_estimated = 6;
    double resection_threshold_px = 4.0;
    double triangulation_min_parallax_deg = 1.5;
    double max_reprojection_px = 4.0;  ///< filter threshold after BA
    double ba_loss_scale_px = 1.0;
    /// ours: run global BA after every N registrations while registered < 50;
    /// then every max(1, registered/10).
    std::size_t global_ba_every = 1;
    std::uint64_t seed = 0x5eed;

    /// Self-calibration during the global bundle adjustments. When true the
    /// builder refines each sensor's focal length, principal point and
    /// low-order radial/tangential distortion once enough of that sensor's
    /// cameras are registered; see the schedule in structure_builder.cpp. Off by
    /// default: on the quality benches (a calibrated aerial block, a terrestrial
    /// block) refining during alignment made the dense products measurably
    /// worse, so it is an opt-in for an input calibration known to be wrong.
    bool fit_intrinsics = false;
    /// Minimum number of registered cameras of one sensor before its intrinsics
    /// are freed at all. Below this the sensor's calibration is held fixed, so a
    /// handful of views cannot drag the lens off its EXIF seed. Ten is the low
    /// end of the range mainstream incremental SfM uses, and it is early enough
    /// on a real block that a wrong lens is corrected before the structure can
    /// bend around it.
    std::size_t min_cameras_for_intrinsics = 10;
    /// Same threshold for a sensor whose seed focal is only a guess (the
    /// AddPhotos fallback or the sensor-width table) in a sparse block (the
    /// shared predicate in estimated_lens_graph.hpp: fewer than eight verified
    /// pair incidences per estimated camera on average). A guess must be
    /// corrected as soon as the geometry can observe it: on a sparse sequential
    /// chain the registration can starve before ten cameras if the lens is held,
    /// so an estimated lens is freed from three registered cameras instead. A
    /// dense block keeps the ten-camera gate.
    std::size_t min_cameras_for_intrinsics_estimated = 3;
    /// Registered-camera count at which the full free set (f, cx, cy, k1, k2,
    /// k3, p1, p2) is released. Between min_cameras_for_intrinsics and this the
    /// builder frees only f and k1, the two best-conditioned terms.
    std::size_t full_intrinsics_cameras = 15;
    /// Divergence guards. A refined calibration is rejected (reverted to the
    /// previous value for that sensor) when the focal length moves by more than
    /// its focal-change limit of its initial value, when |k1| exceeds the bound,
    /// or when any coefficient is non-finite. The wider estimated-focal limits
    /// apply only to a sensor whose seed focal was a guess: a guess can be far
    /// from the true lens, and the robust loss can trade residuals for a sound
    /// correction that raises the plain RMS. Calibrated sensors keep the
    /// original tighter limits: 30% focal change and a 5% RMS rise.
    double max_focal_change_fraction = 0.30;
    double max_focal_change_fraction_estimated = 0.50;
    double max_abs_k1 = 2.0;
    /// Post-self-calibration global RMS tolerance (after / before). The
    /// estimated-focal value is wider for the reason above; calibrated sensors
    /// keep the original 5%.
    double max_rms_rise_factor = 1.05;
    double max_rms_rise_factor_estimated = 1.25;

    /// Local bundle adjustment. Off by default so every existing alignment keeps
    /// today's schedule. When on, a model with at least `global_ba_small_model`
    /// registered cameras refines only the `local_ba_window` most recently
    /// registered cameras (and the points they observe, with every other camera
    /// held fixed) after each registration, and runs the global BA at the
    /// existing interval (registered / 10). A smaller model always uses the
    /// global schedule, so small blocks are unchanged by turning this on.
    bool local_ba = false;
    /// Registered-camera count below which the global schedule is always used
    /// (the "small model" rule). Also the point where `global_ba_every` stops
    /// applying and the registered/10 interval starts.
    std::size_t global_ba_small_model = 50;
    std::size_t local_ba_window = 20;  ///< cameras refined by one local BA
    /// With local_ba on, a model holding more triangulated points than this runs
    /// local BA only (the Schur complement of a global solve gets too large).
    std::size_t max_global_ba_points = 60000;

    /// Opt-in (off by default: it changes which cameras register).
    /// Register a camera that cannot be resected. In a block with little overlap a
    /// camera's neighbours share too few tracks with the registered cameras for a
    /// resection (no triangulated point is seen by three views), yet each pair
    /// is verified. When no camera can be resected, a camera verified against at
    /// least two registered cameras is placed from those pair geometries: its
    /// orientation must agree across all those pairs, and its centre is where the
    /// baseline directions to the registered cameras meet. Before it is accepted,
    /// matches with at least two of those neighbours must reproduce under the
    /// candidate pose (triangulated, positive depth, within the resection pixel
    /// bound). Bundle adjustment then refines it like any other registration. A
    /// pair needs `bridge_min_matches` consistent matches, the two baseline
    /// directions must differ by at least `bridge_min_angle_deg` (collinear
    /// cameras fix no position), and the pair rotations must agree within
    /// `bridge_max_rotation_deg`.
    bool bridge_registration = false;
    std::size_t bridge_min_matches = 15;
    double bridge_min_angle_deg = 10.0;
    double bridge_max_rotation_deg = 10.0;

    /// Post-BA observation and track filtering. Off by default: it changes
    /// results. After every BA, observations of a point that reproject worse
    /// than `observation_filter_px` are dropped from their track, points whose
    /// largest triangulation angle is below `track_angle_filter_deg` are
    /// dropped, and, when `retriangulate` is on, tracks that lost observations
    /// or never got a point are re-triangulated from the observations that
    /// agree (worst reprojection removed first).
    bool post_ba_filters = false;
    double observation_filter_px = 8.0;
    double track_angle_filter_deg = 1.0;
    bool retriangulate = true;  ///< only consulted when post_ba_filters is on
};

struct BuilderResult {
    std::vector<std::optional<AbsolutePose>> poses;      ///< per input camera index
    std::vector<std::optional<Eigen::Vector3d>> points;  ///< per input track index
    std::size_t registered = 0;
    std::int32_t initial_camera_a = -1, initial_camera_b = -1;
    double final_rms_px = 0.0;
    /// The refined calibration of every sensor that was self-calibrated, keyed
    /// by BuilderCamera::sensor_id. A sensor absent here kept its input
    /// calibration (never freed, or reverted by a divergence guard). The caller
    /// writes these back to the sensor's ADJUSTED calibration.
    std::vector<std::pair<std::int32_t, Calibration>> refined_calibrations;

    /// Schedule and filter statistics (diagnostics only).
    std::size_t global_ba_runs = 0;
    std::size_t local_ba_runs = 0;
    std::size_t observations_dropped = 0;  ///< by the post-BA observation filter
    std::size_t tracks_pruned = 0;         ///< points dropped by the post-BA filters
    std::size_t tracks_retriangulated = 0;
};

/// Incremental SfM.
///
/// Throws ValueError for malformed input (unknown camera id, keypoint index out
/// of range). `cancelled` (may be empty) is polled between registrations; if it
/// returns true, throws CancelledError("cancelled").
BuilderResult build_incremental(const BuilderInput& input, const BuilderOptions& options,
                                const std::function<bool()>& cancelled = {});

/// Hierarchical SfM tunables (all ours; see hierarchical_builder.cpp).
struct HierarchyOptions {
    std::size_t group_size = 50;   ///< cameras per initial group
    std::size_t group_links = 8;   ///< strongest cross-group camera pairs used to merge
    /// A merge is accepted when at least this fraction of the points the two
    /// models share agree under the estimated similarity (and at least 3 do).
    double merge_min_inliers_ratio = 0.25;
    /// 0 = merge every group that can be merged; otherwise at most this many
    /// merges are made per round and the rounds continue until none succeeds.
    std::size_t max_groups_per_round = 0;
};

struct HierarchyResult {
    BuilderResult build;                    ///< the final merged model (largest component)
    std::size_t groups_initial = 0;         ///< groups the camera graph was cut into
    std::vector<std::size_t> merge_rounds;  ///< merges made in each round
    std::vector<std::size_t> components;    ///< camera counts of the final components
    /// Camera ids of each final component, ascending; index 0 is the component
    /// `build` describes (the only one with poses). Parallel to `components`.
    std::vector<std::vector<std::int32_t>> component_cameras;
    /// True when the whole input was handled by one plain incremental run (one
    /// group, continued alignment, or no group could be solved).
    bool fell_back_to_incremental = false;
};

/// Hierarchical SfM: cut the camera graph into groups of `group_size` cameras,
/// solve each group incrementally, then merge the group models by the
/// similarity estimated from the tracks they share and refine the merged model
/// with one bundle adjustment. A merge that cannot be verified leaves a separate
/// component. If one group covers every camera, or the input continues an
/// existing alignment, the result is exactly build_incremental's.
HierarchyResult build_hierarchical(const BuilderInput& input, const BuilderOptions& options,
                                   const HierarchyOptions& hierarchy,
                                   const std::function<bool()>& cancelled = {});

}  // namespace alphashape::sfm
