#pragma once

/// @file refine_cost.hpp
/// @brief Photometric consistency of a surface point across several views.
///
/// A candidate surface point p with normal n carries a square patch in its
/// tangent plane, (2h + 1) x (2h + 1) samples spaced one reference-view pixel
/// apart. The patch is sampled (bilinearly) in the reference view and in every
/// other selected view, and the cost is the mean of 1 - ZNCC between the
/// reference samples and each other view's samples, each term clamped to
/// [0, 1] so a single occluded or mismatched view cannot dominate. When p lies
/// on the true surface all views see the same texture and the cost is small;
/// off the surface the patches slide against each other (parallax) and it
/// grows.
///
/// ZNCC (zero-mean normalised cross-correlation) is invariant to a per-view
/// gain and offset, so exposure differences between photographs do not bias
/// the search.

#include <vector>

#include <Eigen/Core>

#include "common/algorithm/mesh/refine_view.hpp"

namespace alphashape {

/// Result of one cost evaluation.
struct PatchCost {
    /// Mean of clamp(1 - ZNCC, 0, 1) over the comparison views; meaningful only
    /// when `valid`.
    double cost = 1.0;
    /// Number of comparison views that contributed.
    int views_used = 0;
    /// False when the reference patch is outside its image, behind the camera
    /// or textureless, or fewer than `min_other_views` comparison views
    /// contributed.
    bool valid = false;
};

/// Evaluate the cost at `point` for the tangent frame (`u`, `w`), unit vectors
/// spanning the plane perpendicular to the surface normal. `selected[0]` is the
/// reference view, the rest are comparison views (indices into `views`).
/// `half` is the patch half-width h (7x7 for h = 3). Comparison views whose
/// patch leaves the image or has no texture are skipped.
PatchCost evaluate_patch_cost(const std::vector<RefineView>& views, const std::vector<int>& selected,
                              const Eigen::Vector3d& point, const Eigen::Vector3d& u,
                              const Eigen::Vector3d& w, int half, int min_other_views);

}  // namespace alphashape
