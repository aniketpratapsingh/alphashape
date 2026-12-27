#pragma once

// One shared definition of a sparse estimated-lens block.
//
// MatchPhotos uses it to decide whether to re-verify estimated-lens pairs at
// the tight epipolar cap, and the incremental builder uses it to decide whether
// the estimated-lens protections (early self-calibration and resected-camera
// outlier removal) apply. Both stages call the same function on the verified
// view graph, so they cannot disagree about whether a block is sparse.

#include <cstddef>

namespace alphashape {

/// A block is sparse when the mean number of verified pairs incident to each
/// estimated-lens camera is below this value. Each verified pair touches two
/// cameras, so "fewer than four verified pairs per camera" is a mean of fewer
/// than eight pair incidences per estimated camera: a pair between two
/// estimated cameras contributes two incidences, one between an estimated and a
/// calibrated camera contributes one.
constexpr double kSparseIncidentPairsPerEstimatedCamera = 8.0;

/// True when `pair_incidences` verified pair incidences over
/// `estimated_cameras` estimated-lens cameras average fewer than
/// kSparseIncidentPairsPerEstimatedCamera. A block with no estimated cameras is
/// never sparse.
inline bool estimated_lens_graph_is_sparse(std::size_t pair_incidences,
                                           std::size_t estimated_cameras) {
    if (estimated_cameras == 0) {
        return false;
    }
    return static_cast<double>(pair_incidences) <
           kSparseIncidentPairsPerEstimatedCamera * static_cast<double>(estimated_cameras);
}

}  // namespace alphashape
