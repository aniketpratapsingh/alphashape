#pragma once

// A tiled, on-disk raster store with materialised overview levels.
//
// A large raster (a DEM, an orthomosaic band) is split into square tiles that
// are compressed and written to one file each, so a consumer can stream the
// raster tile by tile without ever holding the whole grid in memory. A small
// manifest at the root records the grid, the tile geometry and the number of
// overview levels, so open() can reconstruct the store from the directory
// alone.
//
// Layout on disk:
//
//   <root>/tiles.json            manifest (grid, tile size, channels, dtype, levels)
//   <root>/L<level>/<ty>/<tx>.binz   one compressed tile
//
// Level 0 is the full-resolution grid; level L is a 2x box downsample of level
// L-1. Edge tiles are smaller than the nominal tile size (the last column and
// row of a level), and a tile that was never written reads back as nodata.
//
// Memory: decoded tiles are kept in an LRU cache bounded by
// `memory_cache_bytes`. foreach_tile() additionally bounds the number of
// compressed tiles it holds at once, so a full pass over a raster larger than
// RAM is possible.
//
// Thread-safety: read_tile() and sample() may be called concurrently from many
// threads; the decoded-tile cache is internally synchronised. write_tile() may
// also be called concurrently from several threads as long as each call targets
// a *different* tile: the encode/deflate and the file write run outside any
// store-wide lock, and only the decoded-tile cache and the per-directory
// creation are touched under a mutex. Writing the same tile from two threads at
// once is unsupported (the two file writes would race). build_overviews() and
// flush() remain exclusive: they mutate the level table and the manifest, so do
// not run them while any other thread reads or writes the store.
//
// Only float and std::uint8_t are supported; any other sample type is rejected
// at compile time.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "model/raster/geo_raster.hpp"
#include "model/raster/tile_codec.hpp"

namespace alphashape {

/// An optional memory gate. A store calls acquire() before it holds a buffer of
/// the given size and keeps the returned token alive for as long as the buffer
/// is resident; releasing the token (dropping the shared_ptr) returns the
/// bytes. A null gate means no accounting. This is the seam a budget manager
/// plugs into without the store depending on it.
class TileMemoryGate {
public:
    virtual ~TileMemoryGate() = default;
    virtual std::shared_ptr<void> acquire(std::uint64_t bytes) = 0;
};

/// Construction options for a new store.
template <typename T>
struct TiledRasterOptions {
    /// Nominal tile edge in pixels. Must be a multiple of 16 in [16, 4096].
    int tile_size = 512;
    /// Samples per pixel (1..65535).
    int channels = 1;
    /// The full-resolution grid.
    RasterGrid grid;
    /// Directory the store is written under; created if missing.
    std::filesystem::path root;
    /// zlib level 0..9 (0 stores raw, negative uses the library default).
    int compression = 6;
    /// Upper bound on the decoded-tile cache, in bytes.
    std::uint64_t memory_cache_bytes = 256ULL * 1024ULL * 1024ULL;
    /// Free-form provenance string recorded in the manifest.
    std::string source;
};

template <typename T>
class TiledRasterStore {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, std::uint8_t>,
                  "TiledRasterStore supports only float and std::uint8_t");

public:
    using value_type = T;
    using Options = TiledRasterOptions<T>;
    /// Called once per tile by foreach_tile(); `data` is valid only for the
    /// duration of the call and holds width*height*channels samples.
    using TileVisitor =
        std::function<void(int tx, int ty, const T* data, int width, int height)>;

    /// Create a new store: make the directory tree, write the manifest and
    /// return an empty level-0 store. Throws ValueError for invalid options and
    /// ProjectIOError when the directory cannot be created.
    static TiledRasterStore create(const Options& options,
                                   std::shared_ptr<TileMemoryGate> gate = nullptr);

    /// Open an existing store from its manifest. Throws ProjectIOError when the
    /// manifest is missing or malformed, or when its dtype does not match T.
    static TiledRasterStore open(const std::filesystem::path& root,
                                 std::shared_ptr<TileMemoryGate> gate = nullptr);

    TiledRasterStore(TiledRasterStore&& other) noexcept;
    TiledRasterStore& operator=(TiledRasterStore&& other) noexcept;
    TiledRasterStore(const TiledRasterStore&) = delete;
    TiledRasterStore& operator=(const TiledRasterStore&) = delete;

    /// Number of tile columns / rows at level 0.
    int tile_cols() const;
    int tile_rows() const;

    /// Pixel width / height of tile (tx, ty) at level 0 (edge tiles are smaller).
    int tile_width(int tx) const;
    int tile_height(int ty) const;

    /// Write one level-0 tile. `data` holds tile_width(tx)*tile_height(ty)*
    /// channels samples, row-major and channel-interleaved. Throws ValueError
    /// for an out-of-range tile index or a null pointer.
    void write_tile(int tx, int ty, const T* data);

    /// Read one level-0 tile into `out` (same layout as write_tile). Returns
    /// false and fills `out` with nodata when the tile was never written.
    bool read_tile(int tx, int ty, T* out) const;

    /// Read a level-0 window of `w` x `h` pixels whose top-left pixel is
    /// (x0, y0) into `out` (row-major, channel-interleaved, w*h*channels
    /// samples). Pixels outside the grid, or in a tile that was never written,
    /// read back as `nodata`. Throws ValueError for a non-positive window or a
    /// null pointer. This is the accessor a consumer uses to materialise a
    /// sub-rectangle of a store-backed raster without loading the whole grid.
    void read_window(int x0, int y0, int w, int h, T nodata, T* out) const;

    /// Write a level-0 window of `w` x `h` pixels whose top-left pixel is
    /// (x0, y0), read from `in` (same layout as read_window). The window must
    /// lie inside the grid. Tiles the window touches are read-modify-written,
    /// so a window smaller than a tile preserves the rest of that tile. Throws
    /// ValueError for a window outside the grid or a null pointer.
    void write_window(int x0, int y0, int w, int h, const T* in);

    /// Bilinear sample at world coordinates (x, y), channel 0. Nodata-aware:
    /// the four surrounding pixel centres contribute only when they are valid,
    /// and the weights are renormalised over the valid ones; when all four are
    /// nodata (or the point is outside the grid) the result is `nodata`. For a
    /// float store `nodata` may be NaN.
    T sample(double x, double y, T nodata) const;

    /// Visit every level-0 tile exactly once, in row-major order. At most
    /// `max_resident` compressed tiles are held at once (plus the one tile
    /// being decoded), so a raster larger than memory can be streamed. The
    /// gate, when present, is charged for the compressed buffers.
    void foreach_tile(int max_resident, const TileVisitor& fn) const;

    /// Build `levels` overview levels (1..) by 2x box downsampling, writing each
    /// level to disk. Nodata-aware: a block with no valid sample stays nodata.
    /// Throws ValueError for a non-positive count.
    void build_overviews(int levels);

    /// Number of levels present, including level 0.
    int level_count() const;

    /// How many tile files (any level) every store of this sample type has
    /// encoded and written since the process started or reset_tiles_written()
    /// was last called. Diagnostics and tests only: a bulk load is asserted to
    /// write each tile once rather than once per source window.
    static std::uint64_t tiles_written();
    static void reset_tiles_written();

    /// Drop the decoded-tile cache and rewrite the manifest. Writes are already
    /// durable when they return; this only releases memory and refreshes the
    /// manifest's level count.
    void flush();

    /// The full-resolution grid.
    const RasterGrid& grid() const { return grid_; }
    int channels() const { return channels_; }
    int tile_size() const { return tile_size_; }
    const std::filesystem::path& root() const { return root_; }

private:
    TiledRasterStore() = default;

    struct CacheKey {
        int level = 0;
        int tx = 0;
        int ty = 0;
        bool operator==(const CacheKey&) const = default;
    };
    struct CacheKeyHash {
        std::size_t operator()(const CacheKey& k) const noexcept;
    };
    struct CacheEntry {
        std::shared_ptr<std::vector<T>> data;
        std::uint64_t bytes = 0;
        std::list<CacheKey>::iterator lru;
    };

    std::filesystem::path tile_path(int level, int tx, int ty) const;
    int level_width(int level) const;
    int level_height(int level) const;
    int level_tile_width(int level, int tx) const;
    int level_tile_height(int level, int ty) const;
    int level_tile_cols(int level) const;
    int level_tile_rows(int level) const;

    /// Decoded tile from the cache, or nullptr when the file is absent. Throws
    /// ProjectIOError on a corrupt file.
    std::shared_ptr<const std::vector<T>> load_tile(int level, int tx, int ty) const;
    /// One pixel of a level, channel `ch`. Returns false when the pixel is
    /// outside the level or holds nodata.
    bool level_pixel(int level, int c, int r, int ch, T nodata, T& out) const;
    void write_tile_at(int level, int tx, int ty, const T* data);
    void evict_locked() const;
    void write_manifest() const;
    static T default_nodata();

    RasterGrid grid_;
    int channels_ = 1;
    int tile_size_ = 512;
    int compression_ = 6;
    std::uint64_t memory_cache_bytes_ = 0;
    std::filesystem::path root_;
    std::string source_;
    std::vector<std::pair<int, int>> level_dims_;  // (width, height) per level
    std::shared_ptr<TileMemoryGate> gate_;

    /// Serialises creation of a tile's parent directory. Held only for the
    /// create_directories() call, never across the encode or the file write, so
    /// concurrent writes to distinct tiles still overlap.
    mutable std::mutex dir_mutex_;

    mutable std::mutex cache_mutex_;
    mutable std::list<CacheKey> lru_;
    mutable std::unordered_map<CacheKey, CacheEntry, CacheKeyHash> cache_;
    mutable std::uint64_t cache_bytes_ = 0;
};

}  // namespace alphashape
