#pragma once

// Pieces of the baker that the tiled (out-of-core) baker shares with the
// single-pass one. Not part of the public texturing interface: include
// bake.hpp for that.
//
// The tiled baker bakes the page one rectangle at a time. For each rectangle it
// runs exactly the per-texel code of the single-pass baker over an enlarged
// window (the rectangle plus a halo), then keeps the rectangle. A BakeEngine
// holds what that code needs and does not depend on the page: the prepared
// views, the per-view gains and the view filters.

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "common/algorithm/texture/bake.hpp"

namespace alphashape::texturing::detail {

/// A rectangle of the texel grid: texels [x0, x0 + w) x [y0, y0 + h) of a page
/// whose side is `size`.
struct TexelWindow {
    int size = 0;
    int x0 = 0;
    int y0 = 0;
    int w = 0;
    int h = 0;

    std::size_t count() const {
        return static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    }
};

/// Read access to the per-face view assignment. Either the whole FaceViews, or
/// the sparse set of faces one tile needs (ascending face ids).
class FaceViewLookup {
public:
    explicit FaceViewLookup(const FaceViews& all) : all_(&all) {}
    FaceViewLookup(std::vector<int> faces, std::vector<int> best,
                   std::vector<std::vector<int>> visible)
        : faces_(std::move(faces)), best_(std::move(best)), visible_(std::move(visible)) {}

    int best(int face) const;
    const std::vector<int>& visible(int face) const;

private:
    std::size_t local(int face) const;

    const FaceViews* all_ = nullptr;
    std::vector<int> faces_;
    std::vector<int> best_;
    std::vector<std::vector<int>> visible_;
};

/// Texels beyond a tile's rectangle that the stages after the colour pass read.
/// A tile's window is grown by this much on every side (clipped to the page).
///   * hole fill: `fill_passes` Jacobi passes, each reading one texel further
///   * dilation: dilation_px passes
///   * sharpening: the 7-tap blur reads 3 texels
/// Errors from the window's cut edge travel inward one texel per pass, so after
/// the passes the rectangle itself is exact.
///
/// A hole deeper than `fill_passes` is left unresolved in the tile; the tiled
/// baker then repeats that tile with twice the passes, up to kMaxTileFillPasses
/// (see bake_rect()).
constexpr int kTileFillPasses = 32;
constexpr int kMaxTileFillPasses = 256;
constexpr int kSharpenRadius = 3;
int tile_halo(const BakeOptions& options, int fill_passes);

/// What the tiled baker needs from the single-pass code, with the page-wide
/// state (gains, filters, prepared views) built once.
class BakeEngine {
public:
    /// Validates the inputs like bake_texture() and solves the per-view gains
    /// from `face_views`. The mesh and views must outlive the engine; the
    /// FaceViews is not retained.
    BakeEngine(const Mesh& mesh, const std::vector<TexView>& views, const FaceViews& face_views,
               int texture_size, const BakeOptions& options);
    ~BakeEngine();
    BakeEngine(const BakeEngine&) = delete;
    BakeEngine& operator=(const BakeEngine&) = delete;

    /// True when the options can be baked tile by tile (every blending mode but
    /// natural, whose multi-band blend is page-wide).
    bool tileable() const;

    /// Bake the rectangle `core` of the page with `fill_passes` hole-fill passes.
    /// `faces` are the ascending ids of every face whose uv triangle reaches
    /// `core` grown by tile_halo(options, fill_passes); `lookup` answers for at
    /// least those faces. Writes core.w * core.h RGB bytes. Returns the number of
    /// texels of `core` that lie in a chart and are still uncoloured after the
    /// hole fill (always 0 with fill_holes off; counted only then).
    std::size_t bake_rect(const TexelWindow& core, int fill_passes,
                          const std::vector<int>& faces, const FaceViewLookup& lookup,
                          std::vector<std::uint8_t>& rgb) const;

    /// Peak bytes bake_rect() holds for a window of `texels` texels.
    static std::uint64_t window_bytes(std::size_t texels, const BakeOptions& options);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace alphashape::texturing::detail
