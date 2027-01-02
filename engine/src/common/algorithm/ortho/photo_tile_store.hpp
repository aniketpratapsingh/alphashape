#pragma once

// A disk spill for decoded photographs, so a blocked orthomosaic run decodes
// each photograph ONCE and every block reads only the part it needs.
//
// A block of a large ortho touches 50-100 cameras but each camera covers a small
// window of the block on the ground, so the rectifier reads a small crop of each
// photograph. Holding whole decoded frames in an LRU cache (PhotoCache) costs
// ~60 MB per 20 MP frame, so on a 16 GB machine almost every (block, camera)
// pair re-decodes the full JPEG. This store breaks that: the decoded frame is
// written once to a scratch file as fixed tiles, dropped from memory, and a
// block reads back only the tiles its crop covers.
//
// TILES. A frame is stored as ceil(w/T) x ceil(h/T) tiles of T x T pixels,
// row-major per tile, each tile holding `channels` interleaved bytes. Tiles at
// the right and bottom edge are padded with zeros; the padding is never read.
// Every tile is the same byte size, so a tile's file offset is a multiply.
// Writing the decoded pixels out unchanged and reading them back unchanged is
// what makes the spilled path produce a byte-identical orthomosaic.
//
// RAM. A small LRU of TILES (not frames) is kept in memory, bounded by the same
// photo-cache budget the block plan already reserved. Consecutive blocks share
// the tiles of the cameras they have in common, so the disk is read about once
// per (tile, camera) rather than once per block.
//
// LIFETIME. The store owns a unique scratch directory and removes it in the
// destructor and on any constructor failure (RAII), so a run leaves no files
// behind even when it throws. It is used from one thread at a time (the block
// loop and the colour estimators fetch frames sequentially; the rectifier's
// OpenMP loop only reads the crop image the caller already assembled).

#include <cstdint>
#include <fstream>
#include <list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "base/platform/page_allocator.hpp"
#include "image/image.hpp"

namespace alphashape::ortho {

/// The decoded photographs of one run, spilled to a scratch directory as fixed
/// tiles and served back as arbitrary pixel rectangles.
class PhotoTileStore {
public:
    /// Tile edge in pixels. 256 keeps a tile at 192 KiB for RGB, large enough
    /// that a block's crop reads a handful of tiles and small enough that the
    /// LRU holds a useful working set of many cameras.
    static constexpr int kTileSize = 256;

    /// Create the store and its scratch directory.
    ///
    /// `tile_cache_bytes` bounds the in-RAM tile LRU (the block plan's photo
    /// cache budget). `required_free_bytes` is the free space the spill needs;
    /// when `check_space` is true and the scratch volume has less, no store is
    /// created and `reason` explains why. Scratch lives under
    /// $ALPHASHAPE_SCRATCH_DIR when set, else the platform temporary directory.
    /// Returns nullptr (and sets `reason`) when the store cannot be created.
    static std::unique_ptr<PhotoTileStore> create(std::uint64_t tile_cache_bytes,
                                                  std::uint64_t required_free_bytes,
                                                  bool check_space, std::string& reason);

    /// Removes the scratch directory.
    ~PhotoTileStore();

    PhotoTileStore(const PhotoTileStore&) = delete;
    PhotoTileStore& operator=(const PhotoTileStore&) = delete;

    /// True when `slot` has already been spilled.
    bool has(std::size_t slot) const;

    /// Write a decoded frame's pixels to the scratch file as tiles. The caller
    /// owns `image`; it is not retained. Returns false (leaving nothing behind)
    /// when the image is empty.
    bool spill(std::size_t slot, const Image& image);

    /// Decoded frame size of a spilled slot (0 when absent).
    int width(std::size_t slot) const;
    int height(std::size_t slot) const;
    int channels(std::size_t slot) const;

    /// A rectangle of a spilled frame, in decoded pixels. `origin_x/y` are the
    /// pixel index of the rectangle's top-left corner in the FULL frame, so the
    /// rectifier can map its full-frame pixel coordinate into this image.
    struct Crop {
        Image image;
        int origin_x = 0;
        int origin_y = 0;
    };

    /// Assemble the decoded-pixel rectangle [x0,x1) x [y0,y1), clamped to the
    /// frame, from the stored tiles. Returns an empty image when the rectangle
    /// is degenerate or the slot is absent.
    Crop crop(std::size_t slot, int x0, int y0, int x1, int y1);

    /// Read a slot's whole frame back (all tiles), for a caller that needs full
    /// frame colour (the gain / affine estimators) without re-decoding the JPEG.
    /// The tiles pass through the LRU without entering it: a frame read once, in
    /// slot order, would otherwise push out the tiles the block loop is about to
    /// reuse and leave the cache full of frames nothing reads again.
    Image read_full(std::size_t slot);

    /// Bytes written to the scratch file so far (every slot's padded tiles).
    std::uint64_t spill_bytes() const { return spill_bytes_; }
    /// Tile loads served from disk (LRU misses).
    std::uint64_t tiles_read() const { return tiles_read_; }
    /// Bytes the tile LRU holds right now (never above the cache budget, apart
    /// from the one tile a zero budget keeps).
    std::uint64_t cached_bytes() const { return lru_bytes_; }

    /// The scratch directory, so a test can verify it is removed.
    const std::string& directory() const { return directory_; }

private:
    PhotoTileStore(std::uint64_t tile_cache_bytes, std::string directory);

    struct Slot {
        std::string path;
        int width = 0;
        int height = 0;
        int channels = 0;
        int tiles_x = 0;
        int tiles_y = 0;
    };

    struct TileKey {
        std::uint32_t slot = 0;
        std::uint32_t tx = 0;
        std::uint32_t ty = 0;
        bool operator==(const TileKey& other) const {
            return slot == other.slot && tx == other.tx && ty == other.ty;
        }
    };
    struct TileKeyHash {
        std::size_t operator()(const TileKey& key) const {
            std::size_t h = key.slot * 0x9E3779B1u;
            h ^= key.tx + 0x9E3779B9u + (h << 6) + (h >> 2);
            h ^= key.ty + 0x9E3779B9u + (h << 6) + (h >> 2);
            return h;
        }
    };

    /// The stored bytes of tile (slot, tx, ty), loaded (and cached) on a miss.
    /// `file` is this slot's open scratch file, positioned by the loader.
    /// With `keep` false a tile that is not already cached is read into a
    /// scratch buffer and not inserted (the reference is valid until the next call).
    const platform::PageVector<std::uint8_t>& tile_for(const Slot& slot, std::size_t slot_index, int tx,
                                              int ty, std::ifstream& file, bool keep = true);

    /// crop() with the choice of keeping the tiles it reads in the LRU.
    Crop crop_impl(std::size_t slot, int x0, int y0, int x1, int y1, bool keep);

    std::uint64_t tile_cache_bytes_ = 0;
    std::string directory_;
    std::unordered_map<std::size_t, Slot> slots_;
    std::uint64_t spill_bytes_ = 0;
    std::uint64_t tiles_read_ = 0;

    // Tile LRU: front is most-recently-used.
    struct TileEntry {
        TileKey key;
        platform::PageVector<std::uint8_t> data;
    };
    platform::PageVector<std::uint8_t> scratch_tile_;  ///< the tile of a non-keeping read
    std::list<TileEntry> lru_;
    std::unordered_map<TileKey, std::list<TileEntry>::iterator, TileKeyHash> index_;
    std::uint64_t lru_bytes_ = 0;
};

}  // namespace alphashape::ortho
