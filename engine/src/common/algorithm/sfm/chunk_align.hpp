#pragma once

// chunk_align.hpp -- chunk-to-chunk alignment from tie points, and track merging.
//
// Two chunks that photographed overlapping scenes in different local frames are
// tied together through the 3-D tie points they both reconstructed:
//
//   1. every triangulated track becomes a "landmark": its 3-D position plus one
//      representative binary descriptor (the per-bit majority vote of the
//      descriptors of its observations, taken from the stored keypoint sets);
//   2. landmarks of the two chunks are matched by Hamming distance with a ratio
//      test and a mutual-nearest-neighbour check;
//   3. a similarity is fitted to the matched 3-D positions with the same
//      deterministic RANSAC + Umeyama estimator the other alignments use.
//
// Dense clouds carry no descriptors, so this path needs tie points with their
// keypoint sets kept (MatchPhotos `store_keypoints`).
//
// The second half of the file merges tracks of a merged chunk: tracks that came
// from different source chunks and sit within a tolerance of each other in 3-D
// are one physical point, and are joined into a single track.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "common/algorithm/sfm/similarity.hpp"
#include "common/core/chunk.hpp"

namespace alphashape::sfm {

struct ChunkPointAlignOptions {
    /// Landmarks kept per chunk (longest tracks first); bounds the O(n*m) match.
    std::size_t max_landmarks = 10000;
    /// Largest accepted Hamming distance (of 504 bits) for a match.
    int max_hamming = 160;
    /// Lowe ratio: best distance must be below ratio * second-best.
    double ratio = 0.8;
    /// Fewest RANSAC inliers accepted.
    std::size_t min_inliers = 4;
    /// Fewest inliers as a fraction of the descriptor matches.
    double min_inlier_ratio = 0.1;
    /// RANSAC inlier distance in the reference frame's units; 0 = automatic
    /// (1 % of the diagonal of the matched reference points).
    double inlier_tolerance = 0.0;
    std::uint64_t seed = 0x5eed;
};

struct ChunkPointAlignment {
    bool ok = false;
    Similarity similarity;            ///< maps the active chunk onto the reference
    std::size_t landmarks_active = 0;
    std::size_t landmarks_reference = 0;
    std::size_t matches = 0;          ///< descriptor matches before RANSAC
    std::size_t inliers = 0;
    double rms = 0.0;                 ///< residual RMS over the inliers
    double tolerance = 0.0;           ///< inlier distance actually used
    std::string reason;               ///< why it failed, empty when ok
};

/// Fit the similarity mapping `active`'s frame onto `reference`'s from their
/// tie points. Throws `Error` when a chunk has no usable tie points with
/// descriptors (the message names the alternatives); a failed fit is reported
/// through `ok == false` and `reason`.
ChunkPointAlignment estimate_chunk_alignment_by_points(const Chunk& active,
                                                       const Chunk& reference,
                                                       const ChunkPointAlignOptions& options = {});

struct TrackMergeResult {
    std::size_t tracks_before = 0;
    std::size_t tracks_after = 0;
    std::size_t merged_groups = 0;  ///< groups of two or more tracks joined
    double tolerance = 0.0;         ///< distance actually used
};

/// Join tracks closer than `tolerance` in 3-D that come from different sources.
/// `source_of_track[i]` names the source chunk of track i. Two tracks are
/// joined only when they share no camera and no source is represented twice in
/// the resulting group, so "merged once" holds: a physical point seen by both
/// chunks becomes one track. The joined point is the observation-weighted mean;
/// its covariance is dropped. `tolerance` <= 0 selects 1e-3 x the diagonal of
/// the triangulated points' bounding box. Deterministic.
TrackMergeResult merge_tracks_by_proximity(TiePoints& tie_points,
                                           const std::vector<std::size_t>& source_of_track,
                                           double tolerance);

}  // namespace alphashape::sfm
