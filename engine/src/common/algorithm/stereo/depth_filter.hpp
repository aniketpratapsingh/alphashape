#pragma once

// Cross-view depth-map consistency filter. Each depth of the reference map is
// reprojected into the neighbour views; it survives when enough neighbours
// agree (within a relative depth tolerance and a reprojection tolerance), and
// small unsupported islands are removed by a speckle pass. The retained count
// becomes the pixel's confidence.

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "common/core/chunk.hpp"
#include "common/core/depth_map_store.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape::stereo {

enum class FilterMode { Disabled, Mild, Moderate, Aggressive };

/// "disabled"/"mild"/"moderate"/"aggressive" (case-insensitive); anything else
/// throws ValueError.
FilterMode parse_filter_mode(const std::string& text);
std::string to_string(FilterMode mode);

struct DepthView {
    const DepthMap* map = nullptr;
    Calibration calibration;      // scaled to the map's resolution
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
    /// A NEIGHBOUR view may read its depths from an on-disk store instead of a
    /// resident map: set `store` and `store_camera` and leave `map` null. The
    /// filter only ever looks a neighbour's depth up one pixel at a time, so a
    /// set of large maps never has to be held in memory for it. The reference
    /// view always needs its map (the speckle pass is global). The store is
    /// borrowed and must outlive the call.
    const DepthMapStore* store = nullptr;
    std::int32_t store_camera = -1;
};

/// How the filter treats a neighbour that sees a nearer surface than the one the
/// reference pixel asserts (an occluder in front of it).
///   Off     the neighbour simply casts no vote.
///   On      the neighbour is excused: it does not count toward the neighbours a
///           pixel needs, so a pixel hidden from some views is not punished.
///   Strict  an occluded pixel is rejected outright: every neighbour that sees
///           the pixel's ray must see the pixel as the nearest surface.
enum class OcclusionTest { Off, On, Strict };

/// One row of the mode table: the calibrated thresholds a FilterMode stands for.
struct FilterModeParams {
    int min_support;               // neighbours that must agree (clamped to those available)
    OcclusionTest occlusion;
    std::size_t speckle_divisor;   // components under pixels / divisor are dropped
    int bilateral_radius;          // 0 = no bilateral smoothing
};

/// The table row for a mode (constexpr data, defined in depth_filter.cpp).
FilterModeParams filter_mode_params(FilterMode mode);

struct FilterOptions {
    /// Mirrors the BuildDepthMaps default: "moderate" is what the benchmark
    /// settled on (21% less hole area than "mild" at no time cost), and a
    /// default-constructed policy must not quietly ask for the weaker filter.
    FilterMode mode = FilterMode::Moderate;
    double relative_depth_tolerance = 0.01;
    double reprojection_tolerance_px = 1.0;
};

/// Explicit thresholds, kept apart from FilterOptions so that struct stays a
/// plain aggregate. Left empty, the mode table decides; a value overrides that
/// one column for the call (speckle_divisor 0 turns the speckle pass off,
/// bilateral_radius 0 turns the smoothing off).
struct FilterOverrides {
    std::optional<int> min_support;
    std::optional<OcclusionTest> occlusion;
    std::optional<std::size_t> speckle_divisor;
    std::optional<int> bilateral_radius;
};

struct FilterStats { std::size_t input = 0, supported = 0, rejected_support = 0, rejected_speckle = 0; };

/// Returns a filtered copy of *reference.map; confidence[] set to the support count.
DepthMap filter_depth_map(const DepthView& reference, const std::vector<DepthView>& neighbours,
                          const FilterOptions& options, FilterStats* stats = nullptr);

/// As above with explicit threshold overrides applied on top of the mode table.
DepthMap filter_depth_map(const DepthView& reference, const std::vector<DepthView>& neighbours,
                          const FilterOptions& options, const FilterOverrides& overrides,
                          FilterStats* stats);

}  // namespace alphashape::stereo
