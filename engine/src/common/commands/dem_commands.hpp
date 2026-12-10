#pragma once

// DEM edit command: one undoable in-place edit of an elevation asset.
//
// A DEM can hold hundreds of millions of cells and the undo stack keeps up to a
// hundred entries, so an edit does not store a copy of the raster. The edit
// writes every cell through a DemEditRecorder, which snapshots a fixed-size
// tile (kDemTileSize x kDemTileSize cells) the first time the edit touches it.
// The command keeps only the tiles whose bytes really changed, with the values
// (and edited flags) they had before and after. Reverting writes the "before"
// tiles back and redo writes the "after" tiles, so undo restores the raster
// bit for bit, including an edited mask that did not exist before the edit.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "common/commands/command.hpp"
#include "common/core/chunk.hpp"

namespace alphashape {

/// Side of a diff tile in cells.
inline constexpr int kDemTileSize = 64;

/// What a write does to the edited flag of its cell.
enum class EditMark { Keep, Set, Clear };

/// The changed tiles of one edit. Tiles are in row-major tile order.
struct DemDiff {
    struct Tile {
        int tile_col = 0;
        int tile_row = 0;
        std::vector<float> before_values;
        std::vector<float> after_values;
        std::vector<std::uint8_t> before_edited;
        std::vector<std::uint8_t> after_edited;
    };

    int width = 0;
    int height = 0;
    int tile_size = kDemTileSize;
    /// True when the DEM had no edited mask before the edit (undo removes it).
    bool edited_was_empty = true;
    std::vector<Tile> tiles;

    /// Approximate bytes the diff holds.
    std::size_t bytes() const;
};

/// Writes cells of one elevation raster while recording what it overwrote.
class DemEditRecorder {
public:
    explicit DemEditRecorder(Elevation& dem, int tile_size = kDemTileSize);

    Elevation& dem() { return *dem_; }
    const Elevation& dem() const { return *dem_; }

    /// Write one cell. Throws ValueError for a cell outside the grid.
    void set(int col, int row, float value, EditMark mark);

    /// Collect the tiles that really changed. The recorder is spent afterwards.
    DemDiff finish();

    /// Put every touched tile back (used when an edit throws half-way).
    void rollback();

private:
    struct Backup {
        std::vector<float> values;
        std::vector<std::uint8_t> edited;
    };

    Elevation* dem_;
    int tile_size_;
    int tiles_x_;
    bool edited_was_empty_;
    std::map<int, Backup> backups_;  ///< keyed by tile_row * tiles_x + tile_col
};

/// Write the "after" (forward) or "before" (backward) side of `diff` into `dem`.
/// Throws ValueError when the DEM no longer has the grid size the diff was made on.
void apply_dem_diff(Elevation& dem, const DemDiff& diff, bool forward);

/// An edit run against the DEM through its recorder. It must validate before it
/// writes where it can; a throw part-way is rolled back by the command.
using DemEditFn = std::function<void(DemEditRecorder&)>;

/// Run `edit` on elevation asset `asset_id` of chunk `chunk_id` as one undoable
/// step named `name`. The first apply records the diff, later applies (redo)
/// replay it. Throws ValueError (at apply) for an unknown chunk, an unknown
/// asset or an empty DEM; the document is untouched then. A throw from `edit`
/// restores the DEM and propagates.
std::unique_ptr<AbstractCommand> make_edit_dem_command(std::int32_t chunk_id,
                                                       std::int32_t asset_id, DemEditFn edit,
                                                       std::string name);

}  // namespace alphashape
