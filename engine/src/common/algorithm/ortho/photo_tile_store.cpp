// Disk spill of decoded photographs as fixed tiles: see photo_tile_store.hpp.

#include "common/algorithm/ortho/photo_tile_store.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <system_error>
#include <utility>

#include "base/platform/env.hpp"
#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"

namespace alphashape::ortho {
namespace {

namespace fs = std::filesystem;

/// The scratch root: $ALPHASHAPE_SCRATCH_DIR when set, else the platform
/// temporary directory. Both are UTF-8 strings, as every path in the engine is.
std::string scratch_root() {
    const std::string override_dir = platform::get_env("ALPHASHAPE_SCRATCH_DIR");
    if (!override_dir.empty()) {
        return override_dir;
    }
    return platform::temp_directory();
}

}  // namespace

std::unique_ptr<PhotoTileStore> PhotoTileStore::create(std::uint64_t tile_cache_bytes,
                                                       std::uint64_t required_free_bytes,
                                                       bool check_space, std::string& reason) {
    const fs::path root = platform::path_from_utf8(scratch_root());
    std::error_code ec;
    if (check_space) {
        const fs::space_info info = fs::space(root, ec);
        if (ec) {
            reason = "cannot query free space at " + platform::path_to_utf8(root) + ": " +
                     ec.message();
            return nullptr;
        }
        if (info.available < required_free_bytes) {
            reason = "only " + std::to_string(info.available / (1024ULL * 1024ULL)) +
                     " MiB free at " + platform::path_to_utf8(root) + ", need " +
                     std::to_string(required_free_bytes / (1024ULL * 1024ULL)) + " MiB";
            return nullptr;
        }
    }
    // A unique subdirectory of the scratch root, so two runs (or two tests)
    // never share files. unique_temp_path() always uses the platform temporary
    // directory, so the name is built here against the chosen root instead.
    static std::atomic<unsigned long long> counter{0};
    const unsigned long long ticket = counter.fetch_add(1, std::memory_order_relaxed);
    const std::string name = "alphashape_ortho_spill_" +
                             std::to_string(platform::process_id()) + "_" +
                             std::to_string(ticket);
    const fs::path dir = root / platform::path_from_utf8(name);
    fs::create_directories(dir, ec);
    if (ec) {
        reason = "cannot create scratch directory " + platform::path_to_utf8(dir) + ": " +
                 ec.message();
        return nullptr;
    }
    return std::unique_ptr<PhotoTileStore>(
        new PhotoTileStore(tile_cache_bytes, platform::path_to_utf8(dir)));
}

PhotoTileStore::PhotoTileStore(std::uint64_t tile_cache_bytes, std::string directory)
    : tile_cache_bytes_(tile_cache_bytes), directory_(std::move(directory)) {}

PhotoTileStore::~PhotoTileStore() {
    std::error_code ec;
    fs::remove_all(platform::path_from_utf8(directory_), ec);
}

bool PhotoTileStore::has(std::size_t slot) const { return slots_.find(slot) != slots_.end(); }

int PhotoTileStore::width(std::size_t slot) const {
    const auto it = slots_.find(slot);
    return it == slots_.end() ? 0 : it->second.width;
}

int PhotoTileStore::height(std::size_t slot) const {
    const auto it = slots_.find(slot);
    return it == slots_.end() ? 0 : it->second.height;
}

int PhotoTileStore::channels(std::size_t slot) const {
    const auto it = slots_.find(slot);
    return it == slots_.end() ? 0 : it->second.channels;
}

bool PhotoTileStore::spill(std::size_t slot, const Image& image) {
    if (image.empty()) {
        return false;
    }
    const int w = image.width();
    const int h = image.height();
    const int ch = image.channels();
    const int tiles_x = (w + kTileSize - 1) / kTileSize;
    const int tiles_y = (h + kTileSize - 1) / kTileSize;
    const std::size_t tile_bytes =
        static_cast<std::size_t>(kTileSize) * static_cast<std::size_t>(kTileSize) *
        static_cast<std::size_t>(ch);

    Slot entry;
    entry.path = platform::path_to_utf8(platform::path_from_utf8(directory_) /
                                        platform::path_from_utf8("slot_" + std::to_string(slot) +
                                                                 ".tiles"));
    entry.width = w;
    entry.height = h;
    entry.channels = ch;
    entry.tiles_x = tiles_x;
    entry.tiles_y = tiles_y;

    std::ofstream out(platform::path_from_utf8(entry.path), std::ios::binary | std::ios::trunc);
    if (!out) {
        throw Error("PhotoTileStore: cannot open scratch file " + entry.path);
    }
    std::vector<std::uint8_t> tile(tile_bytes, 0);
    for (int ty = 0; ty < tiles_y; ++ty) {
        for (int tx = 0; tx < tiles_x; ++tx) {
            std::fill(tile.begin(), tile.end(), 0);
            const int x0 = tx * kTileSize;
            const int y0 = ty * kTileSize;
            const int copy_w = std::min(kTileSize, w - x0);
            const int copy_h = std::min(kTileSize, h - y0);
            for (int row = 0; row < copy_h; ++row) {
                const std::uint8_t* src =
                    image.data() + (static_cast<std::size_t>(y0 + row) *
                                        static_cast<std::size_t>(w) +
                                    static_cast<std::size_t>(x0)) *
                                       static_cast<std::size_t>(ch);
                std::uint8_t* dst = tile.data() + static_cast<std::size_t>(row) *
                                                       static_cast<std::size_t>(kTileSize) *
                                                       static_cast<std::size_t>(ch);
                std::copy(src, src + static_cast<std::size_t>(copy_w) *
                                        static_cast<std::size_t>(ch),
                          dst);
            }
            out.write(reinterpret_cast<const char*>(tile.data()),
                      static_cast<std::streamsize>(tile.size()));
            if (!out) {
                throw Error("PhotoTileStore: write failed for " + entry.path);
            }
        }
    }
    out.close();
    if (!out) {
        throw Error("PhotoTileStore: close failed for " + entry.path);
    }
    spill_bytes_ += static_cast<std::uint64_t>(tile_bytes) *
                    static_cast<std::uint64_t>(tiles_x) * static_cast<std::uint64_t>(tiles_y);
    slots_[slot] = std::move(entry);
    return true;
}

const std::vector<std::uint8_t>& PhotoTileStore::tile_for(const Slot& slot, std::size_t slot_index,
                                                          int tx, int ty, std::ifstream& file,
                                                          bool keep) {
    const TileKey key{static_cast<std::uint32_t>(slot_index), static_cast<std::uint32_t>(tx),
                      static_cast<std::uint32_t>(ty)};
    const auto found = index_.find(key);
    if (found != index_.end()) {
        lru_.splice(lru_.begin(), lru_, found->second);
        return found->second->data;
    }
    ++tiles_read_;
    const std::size_t tile_bytes =
        static_cast<std::size_t>(kTileSize) * static_cast<std::size_t>(kTileSize) *
        static_cast<std::size_t>(slot.channels);
    const std::uint64_t tile_index =
        static_cast<std::uint64_t>(ty) * static_cast<std::uint64_t>(slot.tiles_x) +
        static_cast<std::uint64_t>(tx);
    const std::uint64_t offset = tile_index * static_cast<std::uint64_t>(tile_bytes);
    file.clear();
    file.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!file) {
        throw Error("PhotoTileStore: seek failed for " + slot.path);
    }
    std::vector<std::uint8_t> data(tile_bytes);
    file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(tile_bytes));
    if (static_cast<std::size_t>(file.gcount()) != tile_bytes) {
        throw Error("PhotoTileStore: short read for " + slot.path);
    }
    if (!keep) {
        scratch_tile_ = std::move(data);
        return scratch_tile_;
    }
    // Evict least-recently-used tiles until this one fits. A cache smaller than
    // one tile still works: the tile just inserted is the only entry. A zero
    // budget (the plan reserved no photo cache) keeps exactly one tile, so the
    // LRU never grows without bound.
    const std::uint64_t limit = tile_cache_bytes_ > 0 ? tile_cache_bytes_ : tile_bytes;
    while (!lru_.empty() && lru_bytes_ + tile_bytes > limit) {
        lru_bytes_ -= lru_.back().data.size();
        index_.erase(lru_.back().key);
        lru_.pop_back();
    }
    lru_.push_front(TileEntry{key, std::move(data)});
    lru_bytes_ += tile_bytes;
    index_[key] = lru_.begin();
    return lru_.front().data;
}

PhotoTileStore::Crop PhotoTileStore::crop(std::size_t slot, int x0, int y0, int x1, int y1) {
    return crop_impl(slot, x0, y0, x1, y1, true);
}

PhotoTileStore::Crop PhotoTileStore::crop_impl(std::size_t slot, int x0, int y0, int x1, int y1,
                                               bool keep) {
    Crop out;
    const auto it = slots_.find(slot);
    if (it == slots_.end()) {
        return out;
    }
    const Slot& entry = it->second;
    x0 = std::clamp(x0, 0, entry.width);
    y0 = std::clamp(y0, 0, entry.height);
    x1 = std::clamp(x1, 0, entry.width);
    y1 = std::clamp(y1, 0, entry.height);
    if (x1 <= x0 || y1 <= y0) {
        return out;
    }
    const int cw = x1 - x0;
    const int chh = y1 - y0;
    out.origin_x = x0;
    out.origin_y = y0;
    out.image = Image(cw, chh, entry.channels);

    std::ifstream file(platform::path_from_utf8(entry.path), std::ios::binary);
    if (!file) {
        throw Error("PhotoTileStore: cannot open scratch file " + entry.path);
    }
    const int tx0 = x0 / kTileSize;
    const int tx1 = (x1 - 1) / kTileSize;
    const int ty0 = y0 / kTileSize;
    const int ty1 = (y1 - 1) / kTileSize;
    const int ch = entry.channels;
    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            const std::vector<std::uint8_t>& tile = tile_for(entry, slot, tx, ty, file, keep);
            // The overlap of this tile with the requested rectangle.
            const int tile_x0 = tx * kTileSize;
            const int tile_y0 = ty * kTileSize;
            const int ix0 = std::max(x0, tile_x0);
            const int iy0 = std::max(y0, tile_y0);
            const int ix1 = std::min(x1, tile_x0 + kTileSize);
            const int iy1 = std::min(y1, tile_y0 + kTileSize);
            for (int y = iy0; y < iy1; ++y) {
                const std::uint8_t* src =
                    tile.data() + (static_cast<std::size_t>(y - tile_y0) *
                                       static_cast<std::size_t>(kTileSize) +
                                   static_cast<std::size_t>(ix0 - tile_x0)) *
                                      static_cast<std::size_t>(ch);
                std::uint8_t* dst =
                    out.image.data() + (static_cast<std::size_t>(y - y0) *
                                            static_cast<std::size_t>(cw) +
                                        static_cast<std::size_t>(ix0 - x0)) *
                                           static_cast<std::size_t>(ch);
                std::copy(src, src + static_cast<std::size_t>(ix1 - ix0) *
                                        static_cast<std::size_t>(ch),
                          dst);
            }
        }
    }
    return out;
}

Image PhotoTileStore::read_full(std::size_t slot) {
    const auto it = slots_.find(slot);
    if (it == slots_.end()) {
        return Image();
    }
    return crop_impl(slot, 0, 0, it->second.width, it->second.height, false).image;
}

}  // namespace alphashape::ortho
