#pragma once

// On-disk storage for a set of depth maps.
//
// A depth-map set can be large: one float per pixel per camera, plus optional
// normals and confidence. Holding every map of a big block in RAM at once is
// what the in-memory container does today; this store instead splits each map
// into square tiles, compresses each tile and writes it to its own file, so a
// consumer can stream a map tile by tile and never hold the whole set.
//
// Layout on disk:
//
//   <root>/depth_maps.json          manifest (tile size, per-camera geometry)
//   <root>/<camera_id>/<ty>_<tx>.dmt   one compressed tile
//
// A tile file is a small versioned header (own magic "DMT2") followed by a
// zlib stream of interleaved little-endian float32 samples: depth, then the
// three normal components when the map carries normals, then confidence when
// it carries confidence, then one provenance byte per pixel when the map
// carries flags. Edge tiles are smaller than the nominal tile size.
//
// Memory: depth_at() decodes tiles through an LRU cache bounded by a byte cap
// (64 MiB by default). foreach_band() bounds the number of decoded tiles it
// holds at once to `rows_of_tiles_resident * tile_cols`, so a full pass over a
// set larger than RAM is possible.
//
// Thread-safety: read_tile(), depth_at() and foreach_band() may be called
// concurrently from many threads; the decoded-tile cache is internally
// synchronised. write_tile() is single-writer: do not write the same tile from
// two threads at once, and do not write while another thread reads the same
// tile. flush() is exclusive.

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace alphashape {

namespace core {
class MemoryBudget;
class BudgetPermit;
}

/// Geometry and flags for one camera's map in a store. `tile_cols` and
/// `tile_rows` are derived from width/height and tile_size at create() time and
/// recorded in the manifest so open() reconstructs them without recomputing.
struct DepthMapInfo {
    std::int32_t camera_id = -1;
    int width = 0;
    int height = 0;
    int downscale = 1;
    int tile_size = 512;
    int tile_cols = 0;
    int tile_rows = 0;
    bool has_normals = false;
    bool has_confidence = false;
    /// True when the map carries per-pixel provenance bytes. An empty flags
    /// vector in the source map means "every valid pixel was measured"; that
    /// state round-trips as has_flags == false, not as a zero-filled vector.
    bool has_flags = false;
    /// The cross-view filter the map has been through: -1 when unfiltered,
    /// otherwise the filter mode's enumerator. Carried so a later run can tell
    /// whether a map needs filtering again.
    int filter_mode = -1;
    /// Hash of everything the map was derived from (pose, calibration,
    /// neighbourhood, settings). 0 means "unknown". Stored in the manifest as a
    /// decimal string so no JSON-number precision is lost.
    std::uint64_t alignment_fingerprint = 0;
    std::int64_t revision = 0;
};

/// One decoded tile. `depth` is width*height; `normals` is 3*width*height when
/// present (else empty); `confidence` is width*height when present (else empty);
/// `flags` is width*height when present (else empty).
struct DepthTile {
    int width = 0;
    int height = 0;
    std::vector<float> depth;
    std::vector<float> normals;
    std::vector<float> confidence;
    std::vector<std::uint8_t> flags;
};

/// Where the tiles of a store come from while they are still stored in a
/// project archive. `has` says whether the archive holds a tile (a tile that was
/// never written is absent); `fetch` writes one tile's stored bytes to `dest`.
struct LazyTileSource {
    std::function<bool(std::int32_t camera_id, int tx, int ty)> has;
    std::function<void(std::int32_t camera_id, int tx, int ty,
                       const std::filesystem::path& dest)>
        fetch;
};

class DepthMapStore {
public:
    /// Create a new store under `root` (created if missing) for the given maps.
    /// The manifest is written immediately; tiles are written by write_tile().
    /// When `budget` is non-null the decoded-tile cache cap is reserved from it
    /// for the store's lifetime. Throws ValueError for invalid geometry and
    /// ProjectIOError when the directory cannot be created.
    static DepthMapStore create(const std::filesystem::path& root,
                                const std::vector<DepthMapInfo>& infos,
                                core::MemoryBudget* budget = nullptr);

    /// Open an existing store from its manifest. Throws ProjectIOError when the
    /// manifest is missing or malformed.
    static DepthMapStore open(const std::filesystem::path& root,
                              core::MemoryBudget* budget = nullptr);

    /// As open(), but the store takes ownership of `root`: its destructor
    /// removes the directory tree. Used when a store is materialised from a
    /// project archive into a temporary directory.
    static DepthMapStore open_owned(const std::filesystem::path& root,
                                    core::MemoryBudget* budget = nullptr);

    DepthMapStore(DepthMapStore&& other) noexcept;
    DepthMapStore& operator=(DepthMapStore&& other) noexcept;
    DepthMapStore(const DepthMapStore&) = delete;
    DepthMapStore& operator=(const DepthMapStore&) = delete;
    ~DepthMapStore();

    /// The maps this store holds, in manifest order.
    const std::vector<DepthMapInfo>& maps() const { return infos_; }

    /// The info for `camera_id`, or nullptr when the store has no map for it.
    const DepthMapInfo* info(std::int32_t camera_id) const;

    /// Write one tile. `tile` must match the tile's pixel dimensions (edge
    /// tiles are smaller). Throws ValueError for a mismatched size or an
    /// unknown camera, ProjectIOError when the file cannot be written.
    void write_tile(std::int32_t camera_id, int tx, int ty, const DepthTile& tile);

    /// Read one tile into `out`. Returns false (leaving `out` untouched) when
    /// the tile was never written. Throws ProjectIOError on a corrupt file.
    bool read_tile(std::int32_t camera_id, int tx, int ty, DepthTile& out) const;

    /// Visit every tile of `camera_id` in row-major order, holding at most
    /// `rows_of_tiles_resident` tile-rows (each `tile_cols` tiles) decoded at
    /// once. `fn` is called once per band with the band's tiles, row-major
    /// within the band; the last band may hold fewer than
    /// `rows_of_tiles_resident` rows. `ty` is the band's first tile-row index.
    /// No more than `rows_of_tiles_resident * tile_cols` tiles are resident
    /// when `fn` runs. Throws ValueError for an unknown camera or a
    /// non-positive band size.
    using BandVisitor = std::function<void(int ty, const std::vector<DepthTile>& band)>;
    void foreach_band(std::int32_t camera_id, int rows_of_tiles_resident,
                      const BandVisitor& fn) const;

    /// Depth at depth-map pixel (x, y) of `camera_id`, through the LRU cache.
    /// Returns -1.0f (the "no depth" sentinel) when the pixel is outside the
    /// map or its tile was never written.
    float depth_at(std::int32_t camera_id, int x, int y) const;

    /// Where the tile (tx, ty) of `camera_id` lives (or would live) on disk.
    /// A tile still in the project archive (see set_lazy_tiles) is extracted
    /// first, so the file exists whenever the tile was written.
    std::filesystem::path tile_file(std::int32_t camera_id, int tx, int ty) const;

    /// Leave the tiles in the project archive they came from: each is extracted
    /// to its scratch file (the layout a fully extracted store has) the first
    /// time a reader, tile_file() or is_complete()'s file check needs it. The
    /// manifest must already be in the store's directory. Call before sharing the
    /// store between threads.
    void set_lazy_tiles(LazyTileSource source);

    /// Tiles extracted from the archive since set_lazy_tiles (tests, probes).
    std::uint64_t lazy_tiles_extracted() const;

    /// Extract every tile still in the archive, after which the store no longer
    /// depends on it. A save calls this before it replaces the archive.
    void extract_all_lazy_tiles() const;

    /// True when every tile of `camera_id` has been written (its files exist).
    /// A map whose search was interrupted mid-way has some tiles missing and is
    /// not complete. False for an unknown camera.
    bool is_complete(std::int32_t camera_id) const;

    /// Make the store own its directory: the destructor removes the tree, as for
    /// open_owned(). For a store a task created in scratch and hands to a chunk.
    void take_ownership() { owns_root_ = true; }

    /// Set the byte cap of the decoded-tile cache (default 64 MiB) and evict down
    /// to it. The cap is not reserved from any budget, so a caller that passes a
    /// budget to create() must not raise it beyond what was reserved.
    void set_cache_cap_bytes(std::uint64_t cap);

    /// Drop the decoded-tile cache and rewrite the manifest.
    void flush();

    const std::filesystem::path& root() const { return root_; }

    /// Bytes currently held by the decoded-tile cache (for tests and probes).
    std::uint64_t cache_bytes() const;

    /// Install a hook called after each band is loaded in foreach_band(), with
    /// the number of tiles resident for that band (band rows * tile_cols).
    /// Test-only observation seam.
    void set_band_resident_hook(std::function<void(int)> hook);

private:
    DepthMapStore() = default;

    struct CacheKey {
        std::int32_t camera_id = -1;
        int tx = 0;
        int ty = 0;
        bool operator==(const CacheKey&) const = default;
    };
    struct CacheKeyHash {
        std::size_t operator()(const CacheKey& k) const noexcept;
    };
    struct CacheEntry {
        std::shared_ptr<const DepthTile> tile;
        std::uint64_t bytes = 0;
        std::list<CacheKey>::iterator lru;
    };

    const DepthMapInfo* find_info(std::int32_t camera_id) const;
    std::filesystem::path tile_path(std::int32_t camera_id, int tx, int ty) const;
    void ensure_tile(std::int32_t camera_id, int tx, int ty) const;
    int tile_width(const DepthMapInfo& mi, int tx) const;
    int tile_height(const DepthMapInfo& mi, int ty) const;
    std::shared_ptr<const DepthTile> load_tile(const DepthMapInfo& mi, int tx, int ty) const;
    void evict_locked() const;
    void write_manifest() const;

    std::filesystem::path root_;
    std::vector<DepthMapInfo> infos_;
    std::uint64_t cache_cap_bytes_ = 64ULL * 1024ULL * 1024ULL;
    /// The cache cap is reserved from this budget for the store's lifetime; the
    /// permit releases the bytes when the store is destroyed. Held by pointer
    /// so this header need not include memory_budget.hpp (which pulls in the
    /// task layer and would close an include cycle through chunk.hpp).
    std::unique_ptr<core::BudgetPermit> cache_permit_;
    /// True when the destructor should remove root_ (open_owned()).
    bool owns_root_ = false;
    std::function<void(int)> band_hook_;

    /// Tiles not yet extracted from a project archive; null for a store whose
    /// tiles all live in its directory. Shared so a move keeps one state.
    struct LazyState {
        LazyTileSource source;
        std::mutex mutex;
        std::atomic<std::uint64_t> extracted{0};
        std::atomic<bool> done{false};
    };
    std::shared_ptr<LazyState> lazy_;

    mutable std::mutex cache_mutex_;
    mutable std::list<CacheKey> lru_;
    mutable std::unordered_map<CacheKey, CacheEntry, CacheKeyHash> cache_;
    mutable std::uint64_t cache_bytes_ = 0;
};

}  // namespace alphashape
