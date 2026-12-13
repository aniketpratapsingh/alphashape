#pragma once

// Out-of-core texture baking: bake one page tile by tile into a page store.
//
// The single-pass baker (bake.hpp) holds the whole page: a texel map, the colour
// buffers and the finished Image, around 45 bytes per texel besides the page
// itself, so an 8192 x 8192 page costs 3 GB before a photograph is decoded. The
// tiled baker bakes the page one rectangle (a "tile") at a time:
//
//   1. The faces are binned by the tiles their uv triangle reaches (second pass
//      over uv_faces), so a tile rasterises only its own faces.
//   2. The per-face view assignment is written to a table in scratch and read
//      back per tile, so the full FaceViews can be released before baking.
//   3. For each tile the SAME per-texel code as bake_texture() runs over the
//      tile grown by a halo; the tile is cropped out and written to the store.
//
// The halo is kTileFillPasses for the hole fill (when on) + dilation_px + 3 for
// sharpening (when on) texels. Cut-edge errors travel inward one texel per pass,
// so after those passes the tile itself is exact. A tile whose hole fill leaves
// chart texels uncoloured is repeated with twice the passes (and so a wider
// halo), up to kMaxTileFillPasses; a hole deeper than that, or the GPU path
// (which declines the tiled baker), is where the result can differ from the
// single-pass one.
//
// Natural blending is a page-wide multi-band blend and is not supported; the
// caller falls back to the single-pass baker for it.

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "base/io/scratch_dir.hpp"
#include "common/algorithm/texture/bake.hpp"
#include "common/algorithm/texture/face_views.hpp"
#include "common/algorithm/texture/page_store.hpp"
#include "common/core/memory_budget.hpp"
#include "model/mesh/mesh.hpp"

namespace alphashape::texturing {

/// Tile side of the tiled baker, in texels, unless the caller sets one.
constexpr int kDefaultBakeTile = 1024;

/// Faces binned by the atlas tiles their uv triangle reaches.
struct TileFaceLists {
    int texture_size = 0;
    int tile = 0;
    int cols = 0;
    int rows = 0;
    /// Row-major (ty * cols + tx); every list holds ascending face ids.
    std::vector<std::vector<std::int32_t>> faces;

    const std::vector<std::int32_t>& at(int tx, int ty) const {
        return faces[static_cast<std::size_t>(ty) * static_cast<std::size_t>(cols) +
                     static_cast<std::size_t>(tx)];
    }
};

/// Bin every face of `mesh` (its uv_faces) by the tiles of side `tile` that its
/// uv bounding box reaches, in texel coordinates of a `texture_size` page. The
/// bounding box is the one the rasteriser scans, so a face that covers a texel of
/// a tile is in that tile's list; every face is in at least one list (a face
/// outside the page, or with non-finite uvs, is put in the nearest tile).
TileFaceLists build_tile_face_lists(const Mesh& mesh, int texture_size, int tile);

/// What a tiled bake did, for logs and tests.
struct TiledBakeStats {
    int tiles = 0;
    int halo = 0;                    ///< the halo of a first attempt
    int retried_tiles = 0;           ///< tile repeats with more hole-fill passes
    std::uint64_t faces_binned = 0;  ///< sum of the list lengths
    double table_seconds = 0.0;
    double bake_seconds = 0.0;
    std::uint64_t peak_window_bytes = 0;
};

struct TiledBakeOptions {
    /// Tile side in texels: a multiple of 16 in [16, 4096].
    int bake_tile = kDefaultBakeTile;
    /// The budget each tile's working set is reserved from; null takes the
    /// budget of the running task (or the global one).
    core::MemoryBudget* budget = nullptr;
    /// Called when a phase starts: "table", "bake", "flush".
    std::function<void(const std::string&)> on_phase;
    /// Called after every tile with the fraction done.
    std::function<void(double)> on_progress;
    /// Called between tiles; returning true stops the bake with a CancelledError.
    std::function<bool()> cancelled;
    TiledBakeStats* stats = nullptr;
};

/// Bake `mesh` (with uv_faces) into a page store named `name` under `scratch`.
/// Same inputs and validation as bake_texture(). `face_views` is consumed: it is
/// emptied once the per-face table is on disk. Throws ValueError when the
/// options need the page-wide baker (natural blending) or bake_tile is invalid,
/// and BudgetError when one tile's working set cannot be reserved.
std::shared_ptr<TexturePageStore> bake_texture_tiled(const Mesh& mesh,
                                                     const std::vector<TexView>& views,
                                                     FaceViews& face_views, int texture_size,
                                                     const BakeOptions& options,
                                                     const TiledBakeOptions& tiled,
                                                     std::shared_ptr<ScratchDir> scratch,
                                                     const std::string& name);

}  // namespace alphashape::texturing
