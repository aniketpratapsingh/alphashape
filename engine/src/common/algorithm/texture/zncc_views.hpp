#pragma once

// Photoconsistency scoring for face-to-view selection.
//
// The plain selection ranks a face's candidate cameras by projected area. A
// camera whose picture of the face is spoiled (a passer-by, a moving car, a
// transient reflection) still wins on area. This stage measures how well each
// candidate's picture of the face agrees with the OTHER cameras that also see
// it, and prefers the cameras that agree with the consensus.
//
// Method, after Waechter, Moehrle and Goesele (2014), "Let There Be Color!
// Large-Scale Texturing of 3D Reconstructions" (ECCV): winner selection by
// pairwise photoconsistency. This implementation differs from the paper: it
// uses a small grid of sample points per face and a consensus over up to
// `max_references` neighbouring cameras, and it does not solve the paper's
// exact MRF (the label-smoothing pass of select_face_views is kept instead).
//
// For a candidate view v of face f, take a grid of points spread over the
// triangle, sample the grey level at each point's projection in v and in a
// reference view r, and compute the zero-mean normalised cross-correlation
// (ZNCC) of the two sample vectors. The candidate's photoconsistency is the mean
// ZNCC over its references, clamped to [0, 1]. The new score is
//     projected area * cos(view angle) * photoconsistency
// and candidates whose photoconsistency is below `min_zncc` are dropped.
//
// Faces with too little texture to correlate (fewer than 3 valid samples, or a
// nearly flat patch) have no usable ZNCC: their candidates score by area and
// view angle alone, and are never dropped for photoconsistency.

#include <cstddef>
#include <vector>

#include "common/algorithm/texture/face_views.hpp"

namespace alphashape::texturing {

struct ZnccOptions {
    /// Side of the sample grid per face (grid x grid points, before folding into
    /// the triangle). Must be in [2, 16].
    int grid = 5;
    /// Candidates whose mean ZNCC is below this are dropped (when at least one
    /// candidate of the face has a measurable ZNCC at or above it).
    double min_zncc = 0.3;
    /// Most reference views compared against one candidate; the references with
    /// the largest projected area are used.
    int max_references = 4;
};

/// ZNCC of two equally long sample vectors. Returns false (and leaves `out`
/// untouched) when `n < 3` or either vector is nearly flat (standard deviation
/// below one grey level). Otherwise writes a value in [-1, 1].
bool zncc_of(const double* a, const double* b, std::size_t n, double* out);

/// Build the candidate refiner for select_face_views. `mesh` and `views` are
/// borrowed and must outlive the returned callable. Throws ValueError for
/// out-of-range options.
CandidateRefiner make_zncc_refiner(const Mesh& mesh, const std::vector<TexView>& views,
                                   const ZnccOptions& options);

}  // namespace alphashape::texturing
