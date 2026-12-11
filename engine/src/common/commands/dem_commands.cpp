#include "common/commands/dem_commands.hpp"

#include <algorithm>
#include <cstring>
#include <utility>

#include "base/utils/error.hpp"
#include "common/core/assets.hpp"

namespace alphashape {
namespace {

std::size_t cell_index(const RasterGrid& grid, int col, int row) {
    return static_cast<std::size_t>(row) * static_cast<std::size_t>(grid.width) +
           static_cast<std::size_t>(col);
}

/// Tile extent in cells, clipped to the grid at the right and bottom edges.
void tile_extent(const RasterGrid& grid, int tile_size, int tile_col, int tile_row, int* x0,
                 int* y0, int* w, int* h) {
    *x0 = tile_col * tile_size;
    *y0 = tile_row * tile_size;
    *w = std::min(tile_size, grid.width - *x0);
    *h = std::min(tile_size, grid.height - *y0);
}

bool same_bytes(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

}  // namespace

std::size_t DemDiff::bytes() const {
    std::size_t total = 0;
    for (const Tile& tile : tiles) {
        total += (tile.before_values.size() + tile.after_values.size()) * sizeof(float) +
                 tile.before_edited.size() + tile.after_edited.size();
    }
    return total;
}

DemEditRecorder::DemEditRecorder(Elevation& dem, int tile_size)
    : dem_(&dem), tile_size_(tile_size), tiles_x_(0), edited_was_empty_(dem.edited.empty()) {
    if (tile_size_ < 1) {
        throw ValueError("DEM edit: the tile size must be positive");
    }
    // An edit mutates cells in place, so a store-backed DEM is materialised
    // first; the edit then works on `raster` exactly as it always has.
    dem.ensure_in_memory();
    const RasterGrid& grid = dem.raster.grid;
    if (grid.width <= 0 || grid.height <= 0 ||
        dem.raster.data.size() !=
            static_cast<std::size_t>(grid.width) * static_cast<std::size_t>(grid.height)) {
        throw ValueError("DEM edit: the elevation raster is empty");
    }
    if (!dem.edited.empty() && dem.edited.size() != dem.raster.data.size()) {
        throw ValueError("DEM edit: the edited mask does not match the raster size");
    }
    tiles_x_ = (grid.width + tile_size_ - 1) / tile_size_;
}

void DemEditRecorder::set(int col, int row, float value, EditMark mark) {
    const RasterGrid& grid = dem_->raster.grid;
    if (!grid.contains_pixel(col, row)) {
        throw ValueError("DEM edit: cell (" + std::to_string(col) + ", " + std::to_string(row) +
                         ") lies outside the grid");
    }
    const int tile_col = col / tile_size_;
    const int tile_row = row / tile_size_;
    const int key = tile_row * tiles_x_ + tile_col;
    if (backups_.find(key) == backups_.end()) {
        int x0 = 0;
        int y0 = 0;
        int w = 0;
        int h = 0;
        tile_extent(grid, tile_size_, tile_col, tile_row, &x0, &y0, &w, &h);
        Backup backup;
        backup.values.reserve(static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
        backup.edited.reserve(backup.values.capacity());
        for (int r = y0; r < y0 + h; ++r) {
            for (int c = x0; c < x0 + w; ++c) {
                const std::size_t i = cell_index(grid, c, r);
                backup.values.push_back(dem_->raster.data[i]);
                backup.edited.push_back(dem_->edited.empty() ? std::uint8_t{0}
                                                             : dem_->edited[i]);
            }
        }
        backups_.emplace(key, std::move(backup));
    }
    const std::size_t index = cell_index(grid, col, row);
    dem_->raster.data[index] = value;
    if (mark == EditMark::Set) {
        if (dem_->edited.empty()) {
            dem_->edited.assign(dem_->raster.data.size(), std::uint8_t{0});
        }
        dem_->edited[index] = 1;
    } else if (mark == EditMark::Clear && !dem_->edited.empty()) {
        dem_->edited[index] = 0;
    }
}

DemDiff DemEditRecorder::finish() {
    const RasterGrid& grid = dem_->raster.grid;
    DemDiff diff;
    diff.width = grid.width;
    diff.height = grid.height;
    diff.tile_size = tile_size_;
    diff.edited_was_empty = edited_was_empty_;
    for (auto& entry : backups_) {
        DemDiff::Tile tile;
        tile.tile_col = entry.first % tiles_x_;
        tile.tile_row = entry.first / tiles_x_;
        int x0 = 0;
        int y0 = 0;
        int w = 0;
        int h = 0;
        tile_extent(grid, tile_size_, tile.tile_col, tile.tile_row, &x0, &y0, &w, &h);
        tile.after_values.reserve(entry.second.values.size());
        tile.after_edited.reserve(entry.second.values.size());
        for (int r = y0; r < y0 + h; ++r) {
            for (int c = x0; c < x0 + w; ++c) {
                const std::size_t i = cell_index(grid, c, r);
                tile.after_values.push_back(dem_->raster.data[i]);
                tile.after_edited.push_back(dem_->edited.empty() ? std::uint8_t{0}
                                                                 : dem_->edited[i]);
            }
        }
        if (same_bytes(entry.second.values, tile.after_values) &&
            entry.second.edited == tile.after_edited) {
            continue;  // touched but rewritten with the same bytes
        }
        tile.before_values = std::move(entry.second.values);
        tile.before_edited = std::move(entry.second.edited);
        diff.tiles.push_back(std::move(tile));
    }
    backups_.clear();
    if (diff.tiles.empty() && edited_was_empty_) {
        dem_->edited.clear();  // an all-zero mask allocated for nothing
    }
    return diff;
}

void DemEditRecorder::rollback() {
    const RasterGrid& grid = dem_->raster.grid;
    for (const auto& entry : backups_) {
        const int tile_col = entry.first % tiles_x_;
        const int tile_row = entry.first / tiles_x_;
        int x0 = 0;
        int y0 = 0;
        int w = 0;
        int h = 0;
        tile_extent(grid, tile_size_, tile_col, tile_row, &x0, &y0, &w, &h);
        std::size_t k = 0;
        for (int r = y0; r < y0 + h; ++r) {
            for (int c = x0; c < x0 + w; ++c, ++k) {
                const std::size_t i = cell_index(grid, c, r);
                dem_->raster.data[i] = entry.second.values[k];
                if (!dem_->edited.empty()) {
                    dem_->edited[i] = entry.second.edited[k];
                }
            }
        }
    }
    backups_.clear();
    if (edited_was_empty_) {
        dem_->edited.clear();
    }
}

void apply_dem_diff(Elevation& dem, const DemDiff& diff, bool forward) {
    const RasterGrid& grid = dem.raster.grid;
    if (grid.width != diff.width || grid.height != diff.height ||
        dem.raster.data.size() !=
            static_cast<std::size_t>(grid.width) * static_cast<std::size_t>(grid.height)) {
        throw ValueError("DEM edit: the elevation raster changed size since the edit");
    }
    if (dem.edited.empty() && forward && !diff.tiles.empty()) {
        dem.edited.assign(dem.raster.data.size(), std::uint8_t{0});
    }
    for (const DemDiff::Tile& tile : diff.tiles) {
        int x0 = 0;
        int y0 = 0;
        int w = 0;
        int h = 0;
        tile_extent(grid, diff.tile_size, tile.tile_col, tile.tile_row, &x0, &y0, &w, &h);
        const std::vector<float>& values = forward ? tile.after_values : tile.before_values;
        const std::vector<std::uint8_t>& flags = forward ? tile.after_edited : tile.before_edited;
        if (values.size() != static_cast<std::size_t>(w) * static_cast<std::size_t>(h)) {
            throw ValueError("DEM edit: a diff tile does not match the grid");
        }
        std::size_t k = 0;
        for (int r = y0; r < y0 + h; ++r) {
            for (int c = x0; c < x0 + w; ++c, ++k) {
                const std::size_t i = cell_index(grid, c, r);
                dem.raster.data[i] = values[k];
                if (!dem.edited.empty()) {
                    dem.edited[i] = flags[k];
                }
            }
        }
    }
    if (!forward && diff.edited_was_empty) {
        dem.edited.clear();
    }
}

namespace {

Chunk* find_chunk_in(Document& document, std::int32_t chunk_id) {
    for (const std::shared_ptr<Workspace>& workspace : document.workspaces()) {
        if (Chunk* chunk = workspace->find_chunk(chunk_id)) {
            return chunk;
        }
    }
    return nullptr;
}

class EditDemCommand : public AbstractCommand {
public:
    EditDemCommand(std::int32_t chunk_id, std::int32_t asset_id, DemEditFn edit, std::string name)
        : chunk_id_(chunk_id), asset_id_(asset_id), edit_(std::move(edit)), name_(std::move(name)) {}

    std::string name() const override { return name_; }

    void apply(Document& document) override {
        Elevation& dem = require_dem(document);
        if (recorded_) {
            apply_dem_diff(dem, diff_, true);
            return;
        }
        DemEditRecorder recorder(dem);
        try {
            edit_(recorder);
        } catch (...) {
            recorder.rollback();
            throw;
        }
        diff_ = recorder.finish();
        recorded_ = true;
        edit_ = nullptr;  // the diff replays the edit; drop what it captured
    }

    void revert(Document& document) override {
        apply_dem_diff(require_dem(document), diff_, false);
    }

    std::size_t retained_bytes() const override { return diff_.bytes(); }

private:
    Elevation& require_dem(Document& document) const {
        Chunk* chunk = find_chunk_in(document, chunk_id_);
        if (chunk == nullptr) {
            throw ValueError("edit DEM: no chunk with id " + std::to_string(chunk_id_));
        }
        ElevationAsset* slot = find_asset(chunk->elevations(), asset_id_);
        if (slot == nullptr || !slot->data) {
            throw ValueError("edit DEM: no elevation asset with id " + std::to_string(asset_id_));
        }
        if (slot->data->empty()) {
            throw ValueError("edit DEM: elevation asset " + std::to_string(asset_id_) +
                             " is empty");
        }
        return *slot->data;
    }

    std::int32_t chunk_id_;
    std::int32_t asset_id_;
    DemEditFn edit_;
    std::string name_;
    bool recorded_ = false;
    DemDiff diff_;
};

}  // namespace

std::unique_ptr<AbstractCommand> make_edit_dem_command(std::int32_t chunk_id,
                                                       std::int32_t asset_id, DemEditFn edit,
                                                       std::string name) {
    if (!edit) {
        throw ValueError("edit DEM: no edit given");
    }
    return std::make_unique<EditDemCommand>(chunk_id, asset_id, std::move(edit), std::move(name));
}

}  // namespace alphashape
