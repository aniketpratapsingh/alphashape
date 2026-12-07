#pragma once

/// @file refine.hpp
/// @brief Photoconsistent mesh refinement: move each vertex along its normal
/// to where the photographs that see it agree best.
///
/// The idea follows the image-driven mesh deformation of Vu, Labatut, Pons and
/// Keriven, "High Accuracy and Visibility-Consistent Dense Multiview Stereo"
/// (IEEE TPAMI 34(5), 2012), and Furukawa and Ponce, "Accurate, Dense, and
/// Robust Multiview Stereopsis" (TPAMI 32(8), 2010): a surface that is
/// photometrically consistent is one whose tangent patches look the same from
/// every camera that sees them. This implementation is a derivative-free
/// variant of those energy minimisations:
///
///   1. Per iteration, face-to-view visibility is computed on the current mesh
///      (select_face_views); a vertex inherits the views that see most of its
///      incident faces and keeps the best `neighbourhood` of them.
///   2. For every vertex a 1-D search samples 2K + 1 offsets along the vertex
///      normal within +-range, scoring each by the multi-view ZNCC cost of a
///      7x7 tangent patch (refine_cost.hpp). The minimum is refined by a
///      parabola through its neighbours; a shift is accepted only when it beats
///      the unmoved cost by a margin, so textureless regions stay put.
///   3. The shift field is blended with its neighbours' mean (the Laplacian
///      term): s' = (1 - lambda) s + lambda mean(s_neighbours), which also
///      carries shifts into vertices that no view could score.
///      A shift that disagrees wildly with the median of its neighbours is
///      replaced by that median first, so isolated mismatches cannot spike.
///   4. Each blended shift is verified: the cost at the new position must beat
///      the unmoved cost, otherwise the shift is halved once and finally
///      dropped. Vertices move by s' along their normals; normals are recomputed from
///      the new positions at the next iteration.
///
/// The search range starts at `search_range` mean edge lengths and shrinks by
/// `range_decay` each iteration (coarse to fine), so large errors are caught
/// first and later iterations only polish. Connectivity never changes.

#include <cstddef>
#include <functional>
#include <vector>

#include "common/algorithm/mesh/refine_view.hpp"
#include "model/mesh/mesh.hpp"

namespace alphashape {

struct RefineOptions {
    /// Number of search-and-move iterations, >= 1.
    int iterations = 4;
    /// Weight of the neighbour-mean term in the shift blend, 0 (pure data
    /// term) .. 1 (pure smoothing).
    double lambda = 0.5;
    /// Most views compared per vertex (the reference plus neighbourhood - 1).
    int neighbourhood = 8;
    /// A vertex needs at least this many views to be moved (>= 2).
    int min_visibility = 2;
    /// Samples per side of the search line: 2K + 1 offsets in total.
    int search_steps = 4;
    /// First-iteration search half-range, in mean edge lengths.
    double search_range = 0.75;
    /// Factor applied to the range after every iteration, in (0, 1].
    double range_decay = 0.6;
    /// Patch half-width: the patch is (2h + 1) x (2h + 1) samples.
    int patch_half = 3;
    /// A moved vertex must lower the cost by at least this much.
    double min_gain = 0.02;
    /// A view must face the vertex normal at least this squarely (cosine of the
    /// angle between the normal and the direction to the camera) to be used;
    /// grazing views stretch the patch and are dropped. In [0, 1).
    double min_cosine = 0.3;
};

/// What a refinement run did.
struct RefineResult {
    /// False when cancelled; the mesh is then left exactly as it was.
    bool completed = false;
    /// Vertices that had a non-zero shift at least once.
    std::size_t moved_vertices = 0;
    /// Vertices that were scored by enough views in the first iteration.
    std::size_t scored_vertices = 0;
};

/// Refine `mesh` in place against `views`. Progress is reported as a fraction in
/// [0, 1] (may be empty). `cancelled` is polled between work blocks; on
/// cancellation the mesh is untouched and `completed` is false. Throws
/// ValueError for an empty mesh or view list, a face index outside the vertex
/// array or an option out of range.
RefineResult refine_mesh(Mesh& mesh, const std::vector<RefineView>& views,
                         const RefineOptions& options,
                         const std::function<void(double)>& progress = {},
                         const std::function<bool()>& cancelled = {});

}  // namespace alphashape
