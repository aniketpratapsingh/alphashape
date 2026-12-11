#pragma once

// Basemap: an optional map layer drawn under the georeferenced 2-D views.
//
// The basemap is OFF by default and makes no network request until the user turns it on
// (View > Basemap). When it is on, the layer fetches Web Mercator (EPSG:3857) tiles from a
// provider described by data (basemap_providers.json), reprojects them into the chunk's CRS and
// draws them beneath the orthomosaic. The only bundled provider is OpenStreetMap, with its
// attribution and a polite User-Agent naming the application and its version.
//
// Privacy and politeness. Nothing is fetched while the layer is disabled. When enabled, at most
// two requests are in flight at once, the responses are cached on disk under the application's
// cache directory with a size cap, and the HTTP cache headers are honoured (QNetworkDiskCache).
// A request that does not answer within the timeout (200 ms in tests, configurable) marks the
// layer unavailable and the view shows an "unavailable" chip; the GUI thread is never blocked on
// the network, because every fetch is asynchronous.
//
// Testability. The network sits behind BasemapTileSource, so a test injects a MemoryBasemapSource
// that serves synthetic tiles from memory and never opens a socket. BasemapProjection is pure
// arithmetic over the ortho grid and the chunk CRS, so the alignment test needs no network and no
// project.

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

#include <QByteArray>
#include <QImage>
#include <QObject>
#include <QPointF>
#include <QRectF>
#include <QSize>
#include <QString>

#include "common/core/types.hpp"
#include "model/raster/geo_raster.hpp"

class QNetworkAccessManager;
class QPainter;

namespace alphashape::gui {

/// One tile provider, as data. `url` is a template with {z}, {x} and {y} placeholders.
struct BasemapProvider {
    QString id;
    QString name;
    QString url;
    QString attribution;
    int min_zoom = 0;
    int max_zoom = 19;
    bool bundled = false;

    /// The tile URL for (z, x, y), with the placeholders substituted.
    QString tile_url(int z, int x, int y) const;
};

/// The provider list: the bundled JSON, and a parser a test can feed its own.
class BasemapProviders {
public:
    /// The providers embedded in the binary (basemap_providers.json). OpenStreetMap is the only
    /// bundled entry.
    static std::vector<BasemapProvider> bundled();
    /// Parse a providers document. On a malformed document returns empty and, when `error` is
    /// given, sets it to a short reason.
    static std::vector<BasemapProvider> parse(const QByteArray& json, QString* error = nullptr);
    /// The provider with `id`, or nullptr.
    static const BasemapProvider* find(const std::vector<BasemapProvider>& providers,
                                       const QString& id);
};

/// Web Mercator (EPSG:3857) tile arithmetic. World coordinates are the unit square [0, 1] x
/// [0, 1] with (0, 0) at the north-west corner, which is what a tile grid at any zoom divides.
struct WebMercator {
    /// The latitude beyond which the projection is not defined.
    static constexpr double kMaxLatitude = 85.0511287798066;

    /// lon/lat in degrees to a world coordinate, clamped to the projection's latitude limit.
    static QPointF lonlat_to_world(double lon_deg, double lat_deg);
    /// A world coordinate back to lon/lat in degrees.
    static QPointF world_to_lonlat(const QPointF& world);
};

/// The network seam. The production implementation is BasemapNetworkSource; a test injects a
/// MemoryBasemapSource. `done` runs exactly once, on the GUI thread.
class BasemapTileSource {
public:
    using Callback = std::function<void(bool ok, const QImage& tile, const QString& error)>;

    virtual ~BasemapTileSource() = default;

    /// Fetch tile (z, x, y) of `provider`. The callback runs exactly once; a cancelled request
    /// still calls it, with ok = false.
    virtual void fetch(const BasemapProvider& provider, int z, int x, int y, Callback done) = 0;
    /// Abort every request in flight. Their callbacks still run.
    virtual void cancel() = 0;
};

/// A tile source that serves tiles from a caller-supplied function, synchronously. Tests use it
/// so no socket is ever opened; the function may return a null image to model a missing tile.
class MemoryBasemapSource : public BasemapTileSource {
public:
    using TileFn = std::function<QImage(int z, int x, int y)>;

    explicit MemoryBasemapSource(TileFn fn);
    ~MemoryBasemapSource() override;

    void fetch(const BasemapProvider& provider, int z, int x, int y, Callback done) override;
    void cancel() override;

    /// The number of fetch() calls so far.
    int requests() const { return requests_; }
    /// When true, every fetch fails as if the network were down.
    void set_offline(bool offline) { offline_ = offline; }

private:
    TileFn fn_;
    int requests_ = 0;
    bool offline_ = false;
};

/// The QNetworkAccessManager implementation used by the real application. It is only ever
/// constructed when the user enables the basemap, so a disabled layer opens no socket.
class BasemapNetworkSource : public QObject, public BasemapTileSource {
    Q_OBJECT

public:
    /// `cache_dir` is the disk cache directory; an empty path disables the disk cache.
    explicit BasemapNetworkSource(const QString& cache_dir, QObject* parent = nullptr);
    ~BasemapNetworkSource() override;

    void fetch(const BasemapProvider& provider, int z, int x, int y, Callback done) override;
    void cancel() override;

    /// The most requests in flight at once (2 by default).
    static constexpr int kMaxConcurrent = 2;
    /// The disk cache size cap.
    static constexpr qint64 kCacheBytes = qint64{256} * 1024 * 1024;

    /// The per-request timeout in milliseconds.
    void set_timeout_ms(int ms) { timeout_ms_ = ms > 0 ? ms : 1; }

private:
    struct Pending;
    void start_next();
    void finish(const std::shared_ptr<Pending>& pending, bool ok, const QImage& tile,
                const QString& error);

    QNetworkAccessManager* network_ = nullptr;
    std::vector<std::shared_ptr<Pending>> queue_;
    int active_ = 0;
    int timeout_ms_ = 5000;
};

/// The mapping from Web Mercator world coordinates to the ortho grid's output cells, through the
/// chunk CRS. Built once per reload; pure arithmetic, no network.
class BasemapProjection {
public:
    /// Build the projection for `grid` in `crs` at tile `zoom`. Invalid when the CRS cannot be
    /// placed (a local frame, or a non-Mercator CRS in a build without PROJ).
    static BasemapProjection make(const RasterGrid& grid, const CRS& crs, int zoom);

    bool valid() const { return valid_; }
    int zoom() const { return zoom_; }

    /// A Web Mercator world coordinate to a fractional output cell.
    QPointF world_to_cell(const QPointF& world) const;
    /// A fractional output cell to a Web Mercator world coordinate.
    QPointF cell_to_world(const QPointF& cell) const;

    /// The four corners of tile (x, y) at the projection's zoom, in cell space, clockwise from
    /// the north-west corner.
    std::array<QPointF, 4> tile_quad(int x, int y) const;

    /// The tile range covering a cell rectangle, clamped to the zoom's tile grid.
    void tile_range(const QRectF& cell_rect, int* x0, int* y0, int* x1, int* y1) const;

    /// The number of tiles across and down at the projection's zoom.
    int tiles_per_side() const { return 1 << zoom_; }

private:
    bool valid_ = false;
    int zoom_ = 0;
    // The axis-aligned world -> cell map and its inverse, fitted from the grid's corners.
    double m00_ = 0.0, m11_ = 0.0, bx_ = 0.0, by_ = 0.0;
    double i00_ = 0.0, i11_ = 0.0, ibx_ = 0.0, iby_ = 0.0;
};

/// The basemap layer: the provider, the tile source, the in-memory tile cache and the
/// availability state. It draws under the ortho view and never blocks the GUI thread.
class BasemapLayer : public QObject {
    Q_OBJECT

public:
    explicit BasemapLayer(QObject* parent = nullptr);
    ~BasemapLayer() override;

    /// The provider to fetch from. Changing it clears the cache.
    void set_provider(const BasemapProvider& provider);
    const BasemapProvider& provider() const { return provider_; }

    /// Replace the tile source. The production code installs a network source when the layer is
    /// enabled; a test installs a MemoryBasemapSource.
    void set_source(std::unique_ptr<BasemapTileSource> source);
    BasemapTileSource* source() const { return source_.get(); }

    /// Turn the layer on or off. Turning it off cancels every request and drops the cache, so a
    /// disabled layer holds no tiles and makes no request.
    void set_enabled(bool enabled);
    bool enabled() const { return enabled_; }

    /// The request timeout in milliseconds (200 in tests, 5000 by default).
    void set_timeout_ms(int ms);
    int timeout_ms() const { return timeout_ms_; }

    /// The tile image if it is cached, else a null image; a miss queues a fetch.
    QImage tile(int z, int x, int y);
    /// The most tiles the in-memory cache holds (512 by default). Inserting past the cap evicts
    /// the least-recently-used tile. A test lowers it to exercise eviction.
    void set_cache_capacity(std::size_t tiles);
    std::size_t cache_capacity() const { return cache_capacity_; }
    /// The number of tiles currently held in memory.
    std::size_t cached_tiles() const { return tiles_.size(); }
    /// True when no fetch is queued or running.
    bool is_idle() const;
    /// Block until every queued fetch has been applied (or `timeout_ms` passes). Test hook.
    bool wait_until_idle(int timeout_ms = 5000);

    /// True when the last fetch failed or timed out: the view shows the "unavailable" chip.
    bool unavailable() const { return unavailable_; }
    /// Drop every cached tile and the availability state.
    void clear();

    /// Draw the basemap under `projection` into `painter`, covering the scene rectangle `rect`.
    /// Tiles that are not cached yet are queued and drawn on a later paint.
    void draw(QPainter* painter, const BasemapProjection& projection, const QRectF& rect);

    /// Render the whole grid into an image of `size` (a test hook: it samples the provider per
    /// cell, so it needs a synchronous source).
    QImage render(const BasemapProjection& projection, const QSize& size);

Q_SIGNALS:
    /// A tile finished loading (the view repaints).
    void tile_ready();
    /// The availability changed (the view shows or hides the chip).
    void availability_changed(bool unavailable);

private:
    struct Key {
        int z = 0;
        int x = 0;
        int y = 0;
        bool operator==(const Key&) const = default;
    };
    struct KeyHash {
        std::size_t operator()(const Key& key) const;
    };

    void request(int z, int x, int y);
    void on_fetched(const Key& key, std::uint64_t generation, bool ok, const QImage& tile,
                    const QString& error);
    void set_unavailable(bool unavailable);
    /// Move `key` to the front of the LRU list (most recently used).
    void touch(const Key& key);
    /// Evict the least-recently-used tiles until the cache is within its capacity.
    void evict();
    /// Abort every outstanding fetch and bump the generation, so a late reply is dropped.
    void cancel_outstanding();

    BasemapProvider provider_;
    std::unique_ptr<BasemapTileSource> source_;
    bool enabled_ = false;
    int timeout_ms_ = 5000;
    bool unavailable_ = false;
    std::size_t cache_capacity_ = 512;
    /// Bumped whenever the provider or the source changes; a reply tagged with an older
    /// generation is stale and dropped.
    std::uint64_t generation_ = 0;
    std::unordered_map<Key, QImage, KeyHash> tiles_;
    std::list<Key> lru_;  ///< front = most recently used
    std::unordered_map<Key, std::list<Key>::iterator, KeyHash> lru_index_;
    std::unordered_map<Key, bool, KeyHash> pending_;
};

}  // namespace alphashape::gui
