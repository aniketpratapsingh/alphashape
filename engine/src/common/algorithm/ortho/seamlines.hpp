#pragma once

// Seamline labelling: choose, for every output cell, which rectified tile's
// colour it takes, then move the seams between tiles to where the two images
// look alike.
//
// The labelling is a Markov random field over the output cells. A cell's label
// is a tile index, or the special label -1 where no tile covers it, and the
// objective is
//
//     E(l) = data_weight * sum_p ( best(p) - score_{l(p)}(p) )
//          + sum_{p ~ q} w( l(p), l(q) )
//
// with, over the four-neighbour grid p ~ q,
//
//     best(p)   = the largest score of any tile valid at p,
//     w(a, b)   = 0                                            if a == b, or a < 0, or b < 0,
//               = seam_weight * ( d_{a,b}(p) + d_{a,b}(q) ) + smoothness
//                 + gradient_weight * g_{a,b}(p, q)         otherwise,
//     d_{a,b}(x) = ( 1/3 * sum_c | I_a(x, c) - I_b(x, c) | ) / 255  in [0, 1],
//     g_{a,b}(p,q) = ( 1/3 * sum_c | ( I_a(q,c) - I_a(p,c) )
//                                  - ( I_b(q,c) - I_b(p,c) ) | ) / 255  in [0, 1],
//
// `d` is the mean per-channel grey-level disagreement, over the 255-level
// range, that the two tiles show at x. `g` (only added when gradient_weight >
// 0, and only where both tiles cover both p and q) is the disagreement of the
// two tiles' finite-difference gradients ALONG the edge: it is zero when the
// tiles differ only by a constant brightness offset, and large where the
// structure they show disagrees, as parallax on a building edge or a
// misaligned line does. It reuses the four pixel values the colour term reads,
// so nothing extra is stored, and it applies at every pyramid level (the
// coarse levels carry block-mean tiles). A label that does not cover a cell
// carries an infinite data cost, so every coverable cell stays labelled and no
// label ever escapes the region where its tile is valid.
//
// The data term is a *preference*, not the dominant cost: the best tile at a
// cell is free and any other costs only its score shortfall against `best`,
// which is small in an overlap where two views are near-equally good. With the
// defaults (seam_weight 2, data_weight 0.02) the seam term dominates: one edge
// whose two ends disagree by 30 grey levels costs 2 * 2 * 30 / 255 = 0.47, i.e.
// about 23x the full data budget of a cell (data_weight * 1.0). A seam therefore
// detours many cells rather than cross a 30-grey disagreement, while a seam over
// agreeing views (disagreement near 0) still costs only `smoothness`. The
// `smoothness` constant (0.30) is paid per label-change edge, so label regions
// stay compact instead of sprouting single-cell islands. Note that a seam can be
// the *cheapest* option even where one camera covers a whole feature: enclosing
// that feature in its own region costs its perimeter in seam edges, which can
// exceed the length of a straight boundary crossing it.
//
// Optimiser: multi-scale alpha-expansion (Boykov, Veksler & Zabih 2001) over a
// 2x block-mean image pyramid (default: a 2x and a 4x level above the full
// grid), with an ICM polish. The coarsest level is solved from its own argmax,
// its labels are upsampled to the next level and refined, and so on down to the
// full grid. Each level runs a few alpha-expansion cycles -- for every label
// alpha a min-cut (push-relabel max-flow) proposes the set of cells that
// should switch to alpha, which flips whole regions at once where plain ICM
// cannot, and is the reason seams move off the flat spots instead of sitting
// where argmax happens to switch. The seam term is a metric only where both
// tiles cover both ends of an edge; where one does not, E00 is truncated to
// E(alpha,lq) + E(lp,alpha) so every pair term stays submodular, and each move
// is accepted only when the TRUE energy falls. The sweep is therefore a
// monotone descent, not an exact solve. The full grid is finished by the ICM
// polish alone: the coarse levels carry the global structure, and a
// full-resolution min-cut buys almost nothing for most of the runtime. The one
// exception is the ghosting pass, bounded to the marked cells' neighbourhood.
// The flow is single-threaded with a fixed edge order and FIFO queue, and the
// ICM sweep runs in checkerboard order, so the labelling is bit-identical for
// 1 and 4 threads.
//
// `iterations == 0` returns the plain per-cell argmax of the score, with no
// smoothing (useful as the "before" labelling).

#include <cstdint>
#include <vector>

#include "common/algorithm/ortho/orthorectify.hpp"

namespace alphashape::ortho {

struct SeamOptions {
    int iterations = 2;         ///< ICM polish sweeps per level (0 = argmax only)
    double seam_weight = 2.0;   ///< weight of the colour-agreement seam term
    /// Weight of the gradient-matching seam term (Agarwala et al. 2004,
    /// "Interactive Digital Photomontage"; Kwatra et al. 2003): the two tiles'
    /// along-edge finite differences must agree. Zero when they differ only by a
    /// constant brightness offset; large where structure disagrees (parallax).
    /// 0 (the default) leaves the objective, and the output, exactly unchanged.
    double gradient_weight = 0.0;
    double data_weight = 0.02;  ///< weight of the score-shortfall preference term
    double smoothness = 0.30;   ///< constant cost of one label-change edge
    int coarse_levels = 2;      ///< 2x block-mean levels solved before the full grid
    int expansion_cycles = 2;   ///< alpha-expansion passes per pyramid level

    /// Optional per-tile "deviant" masks (ghosting.hpp): one tile-local byte
    /// mask per tile, non-zero where the multi-view consensus says that camera
    /// disagrees with the majority. When set, a label on a marked cell pays
    /// `avoid_cost` in the data term, which is deliberately larger than one
    /// smoothness edge so the optimiser cuts the object out instead of keeping
    /// it for the sake of a shorter seam. A marked cell whose tile is the ONLY
    /// valid one keeps its cell (the cost is not charged), so the filter never
    /// creates a hole. Nullptr (the default) leaves the labelling unchanged.
    const std::vector<std::vector<std::uint8_t>>* avoid = nullptr;
    /// Data-term surcharge for choosing a deviant camera at a cell. When at
    /// least one cell is marked, a bounded full-resolution alpha-expansion pass
    /// runs over the marked cells' bounding box (dilated by 32 cells), because
    /// a single-cell ICM move inside a large object always looks expensive (its
    /// interior neighbours are object cells too); the expansion cuts the whole
    /// region at once and pays the seam only on its perimeter. With nothing
    /// marked the pass is skipped, so runtime matches a plain run.
    double avoid_cost = 1.0;

    /// Optional roof-edge mask (roof_edges.hpp): one byte per output cell of the
    /// grid assign_seams()/refine_seams()/energy() are called on, non-zero where
    /// the DEM has a discontinuity (a building wall or roof border). A label
    /// change on a grid edge that touches a flagged cell pays
    /// `smoothness * roof_edge_discount` less, so seams are drawn to those
    /// lines, and a full-resolution alpha-expansion pass is run so a seam can
    /// move there across a flat stretch. A mask whose size is not width*height
    /// is ignored. Nullptr (the default) leaves the objective, and the output,
    /// exactly unchanged. The mask must outlive the call.
    const std::vector<std::uint8_t>* roof_edges = nullptr;
    /// Fraction of `smoothness` removed on a flagged grid edge (kept below 1, so
    /// a seam stays a strictly positive cost).
    double roof_edge_discount = 0.8;
};

/// Label per output cell: the index of the winning tile, or -1 where no tile is
/// valid. Deterministic; independent of the thread count.
///
/// `pinned_labels` / `pinned` (both or neither) fix part of the labelling: where
/// `pinned[i]` is non-zero, cell `i` keeps `pinned_labels[i]` and the optimiser
/// may not change it (the label carries an infinite data cost against every
/// other label, and the pair terms against it are still charged). Block-wise
/// callers pass the margin cells a previously processed block already decided,
/// which is what keeps seams continuous across block borders. A pinned label
/// that this tile set does not cover falls back to the per-cell argmax.
std::vector<std::int32_t> assign_seams(
    int width, int height, const std::vector<OrthoTile>& tiles, const SeamOptions& options,
    const std::vector<std::int32_t>* pinned_labels = nullptr,
    const std::vector<std::uint8_t>* pinned = nullptr);

/// The energy of a labelling under `options` (used by tests and callers to
/// compare two labellings). Invalid labels contribute nothing where no tile is
/// valid and an infinite cost where one is.
double energy(int width, int height, const std::vector<OrthoTile>& tiles,
              const std::vector<std::int32_t>& labels, const SeamOptions& options);

/// Polish an EXISTING full-resolution labelling with the same ICM sweeps
/// assign_seams() runs at its finest level, and nothing else: no coarse
/// pyramid, no alpha-expansion. This is the second half of the label-first
/// orthomosaic path, where the coarse level has already chosen which camera
/// covers each area and the full-resolution tiles exist only near their own
/// regions.
///
/// `initial` is the labelling to start from (normally the coarse labels
/// upsampled to this grid). Before the first sweep, a cell whose initial label
/// is not valid there takes the best-score valid tile, or -1; a pinned cell
/// keeps its pinned label. The sweeps then run `options.iterations` times in
/// the same checkerboard order and with the same energy as assign_seams(), so
/// given the same start and options the result is identical to assign_seams()'s
/// fine-level polish.
///
/// `pinned_labels` / `pinned` (both or neither) fix part of the labelling
/// exactly as assign_seams() does: where `pinned[i]` is non-zero, cell `i`
/// keeps `pinned_labels[i]` and the sweeps may not change it. A pinned label
/// that this tile set does not cover is dropped, and the cell is optimised
/// normally.
std::vector<std::int32_t> refine_seams(
    int width, int height, const std::vector<OrthoTile>& tiles,
    const std::vector<std::int32_t>& initial, const SeamOptions& options,
    const std::vector<std::int32_t>* pinned_labels = nullptr,
    const std::vector<std::uint8_t>* pinned = nullptr);

}  // namespace alphashape::ortho
