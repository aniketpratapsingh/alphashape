#pragma once

// TileCache: a bounded, level-of-detail tile store for one 2-D raster.
//
// A full-resolution orthomosaic, DEM or photo can be far larger than a GPU texture and far
// larger than the GUI should ever hold. The cache therefore never stores the raster: it stores
// a small metadata record (the grid and the channel count), a bounded overview image of the
// whole raster (at most kOverviewMax on its long side) and the decoded tiles the viewport has
// asked for. A tile is cut by a caller-supplied Reader, which runs on a worker thread and is
// free to read the document under its shared lock; the cache itself never touches the document.
//
// Levels. Level 0 is the raster at full resolution; level L is the raster downsampled by 2^L.
// The Reader is told the level, so it decides how to box-filter. The view picks the smallest
// level whose cell is at least one screen pixel, so a zoomed-out view decodes a handful of
// coarse tiles instead of thousands of fine ones.
//
// Budget. Decoded tiles are kept in least-recently-used order and evicted once their total
// size exceeds the byte budget (512 MB by default). A tile that is evicted is simply decoded
// again the next time the viewport asks for it, so the budget bounds memory without changing
// what is shown.
//
// Threading. request() queues a decode on a small pool; the result is posted back to the GUI
// thread with a queued call and applied there, so every accessor except request()/wait_until_idle()
// runs on the GUI thread. A generation counter drops results that land after the source changed.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <unordered_map>
#include <unordered_set>

#include <QImage>
#include <QObject>
#include <QSize>

#include "model/raster/geo_raster.hpp"

namespace alphashape::gui {

/// The state of one tile at one level.
enum class TileState { Empty, Pending, Ready };

class TileCache : public QObject {
    Q_OBJECT

public:
    /// Tile edge in cells. 256 keeps an RGBA tile at 256 KiB, small enough that a viewport
    /// holds a few dozen and large enough that a pan reads a handful.
    static constexpr int kTileSize = 256;
    /// Longest side of the overview image kept for the zoomed-out state.
    static constexpr int kOverviewMax = 2048;
    /// Default byte budget for decoded tiles.
    static constexpr std::size_t kDefaultBudget = std::size_t{512} * 1024U * 1024U;

    /// What a decode needs to know about the raster.
    struct Spec {
        RasterGrid grid;
        int channels = 4;

        bool empty() const { return grid.width <= 0 || grid.height <= 0; }
    };

    /// Cut tile (tx, ty) at `level` (0 = full resolution). Called on a worker thread; it must
    /// be thread-safe and must not touch the GUI. A null image means "no such tile".
    using Reader = std::function<QImage(int level, int tx, int ty)>;

    explicit TileCache(QObject* parent = nullptr);
    ~TileCache() override;

    /// Install a source. `overview` is a bounded-size image of the whole raster (may be null).
    /// Resets every tile and the level table.
    void set_source(Spec spec, Reader reader, QImage overview);
    /// Drop the source, the overview and every tile. In-flight decodes are dropped.
    void clear();
    bool empty() const { return spec_.empty(); }
    const Spec& spec() const { return spec_; }
    const QImage& overview() const { return overview_; }

    /// The number of pyramid levels (level 0 plus the coarser ones).
    int level_count() const;
    /// The raster size at `level`.
    QSize level_size(int level) const;
    /// The number of tiles across and down at `level`.
    QSize tile_grid(int level) const;
    /// 2^level, clamped so the arithmetic stays in range.
    int factor(int level) const;

    TileState state(int level, int tx, int ty) const;
    /// The decoded tile, or a null image. A miss queues a decode. Touches the LRU order.
    QImage tile(int level, int tx, int ty);
    /// Queue a decode unless the tile is already pending or ready.
    void request(int level, int tx, int ty);
    /// Queue every tile at `level`.
    void request_all(int level);

    bool is_idle() const;
    /// Block until every queued decode has been applied (or `timeout_ms` passes). Test hook.
    bool wait_until_idle(int timeout_ms = 5000);
    /// Tiles decoded since the source was installed. Diagnostic.
    int decoded_tiles() const { return decoded_tiles_; }
    /// Bytes held by the decoded tiles.
    std::size_t bytes() const { return bytes_; }
    void set_budget(std::size_t bytes);
    std::size_t budget() const { return budget_; }
    /// The number of decoded tiles currently resident.
    int resident_tiles() const { return static_cast<int>(tiles_.size()); }

    /// One tile's identity: level and tile coordinates.
    struct Key {
        int level = 0;
        int tx = 0;
        int ty = 0;

        bool operator==(const Key&) const = default;
    };
    /// The result of one decode, posted back to the GUI thread.
    struct Result {
        Key key;
        QImage image;
        int generation = 0;
        bool ok = false;
    };

Q_SIGNALS:
    /// A tile finished decoding (the view repaints).
    void tile_ready();

private:
    friend class TileDecodeJob;

    struct KeyHash {
        std::size_t operator()(const Key& key) const;
    };
    struct Entry {
        QImage image;
        std::list<Key>::iterator lru;
    };
    struct Pool;

    /// Apply a decode result (GUI thread).
    void apply(const Result& result);
    /// Move `key` to the front of the LRU order.
    void touch(const Key& key);
    /// Evict least-recently-used tiles until the byte budget holds.
    void evict();
    bool in_range(int level, int tx, int ty) const;

    Spec spec_;
    Reader reader_;
    QImage overview_;
    std::unordered_map<Key, Entry, KeyHash> tiles_;
    std::unordered_set<Key, KeyHash> pending_;
    std::list<Key> lru_;  ///< front = most recently used
    std::size_t bytes_ = 0;
    std::size_t budget_ = kDefaultBudget;
    int generation_ = 0;
    int decoded_tiles_ = 0;
    std::unique_ptr<Pool> pool_;
};

}  // namespace alphashape::gui
