#include "apps/gui/viewport/basemap.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

#include <QCoreApplication>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonValue>
#include <QNetworkAccessManager>
#include <QNetworkDiskCache>
#include <QNetworkReply>
#include <QNetworkRequest>
#include <QPainter>
#include <QTimer>
#include <QUrl>

#if defined(ALPHASHAPE_USE_PROJ)
#include "model/crs/coordinate_system.hpp"
#include "model/crs/transform.hpp"
#endif

namespace alphashape::gui {

namespace {

/// Pi, spelled out so the file does not depend on a platform's M_PI macro.
constexpr double kPi = 3.14159265358979323846;

/// The bundled providers document. OpenStreetMap is the only entry: it is the one provider whose
/// tile policy allows a desktop application to fetch a handful of tiles with a polite
/// User-Agent and attribution.
constexpr const char* kBundledProviders = R"json(
{
  "providers": [
    {
      "id": "osm",
      "name": "OpenStreetMap",
      "url": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
      "attribution": "\u00a9 OpenStreetMap contributors",
      "min_zoom": 0,
      "max_zoom": 19,
      "bundled": true
    }
  ]
}
)json";

/// The User-Agent every request carries: the application and its version, so a provider can
/// identify (and, if it wishes, block) the client.
QString user_agent() {
    return QStringLiteral("AlphaShape/%1 (basemap; +https://github.com/aniketpratapsingh/alphashape)")
        .arg(QStringLiteral(ALPHASHAPE_GUI_VERSION));
}

/// The world coordinate of a tile's north-west corner at `zoom`.
QPointF tile_origin(int zoom, int x, int y) {
    const double n = static_cast<double>(1 << zoom);
    return QPointF(static_cast<double>(x) / n, static_cast<double>(y) / n);
}

}  // namespace

// --- BasemapProvider ------------------------------------------------------------------------

QString BasemapProvider::tile_url(int z, int x, int y) const {
    QString out = url;
    out.replace(QStringLiteral("{z}"), QString::number(z));
    out.replace(QStringLiteral("{x}"), QString::number(x));
    out.replace(QStringLiteral("{y}"), QString::number(y));
    return out;
}

// --- BasemapProviders -----------------------------------------------------------------------

std::vector<BasemapProvider> BasemapProviders::bundled() {
    return parse(QByteArray(kBundledProviders));
}

std::vector<BasemapProvider> BasemapProviders::parse(const QByteArray& json, QString* error) {
    std::vector<BasemapProvider> providers;
    QJsonParseError parse_error{};
    const QJsonDocument document = QJsonDocument::fromJson(json, &parse_error);
    if (parse_error.error != QJsonParseError::NoError || !document.isObject()) {
        if (error != nullptr) {
            *error = parse_error.errorString();
        }
        return providers;
    }
    const QJsonValue list = document.object().value(QStringLiteral("providers"));
    if (!list.isArray()) {
        if (error != nullptr) {
            *error = QStringLiteral("no providers array");
        }
        return providers;
    }
    for (const QJsonValue& entry : list.toArray()) {
        if (!entry.isObject()) {
            continue;
        }
        const QJsonObject object = entry.toObject();
        BasemapProvider provider;
        provider.id = object.value(QStringLiteral("id")).toString();
        provider.name = object.value(QStringLiteral("name")).toString();
        provider.url = object.value(QStringLiteral("url")).toString();
        provider.attribution = object.value(QStringLiteral("attribution")).toString();
        provider.min_zoom = object.value(QStringLiteral("min_zoom")).toInt(0);
        provider.max_zoom = object.value(QStringLiteral("max_zoom")).toInt(19);
        provider.bundled = object.value(QStringLiteral("bundled")).toBool(false);
        // A provider without an id or a URL template cannot be used.
        if (provider.id.isEmpty() || provider.url.isEmpty()) {
            continue;
        }
        providers.push_back(provider);
    }
    return providers;
}

const BasemapProvider* BasemapProviders::find(const std::vector<BasemapProvider>& providers,
                                              const QString& id) {
    for (const BasemapProvider& provider : providers) {
        if (provider.id == id) {
            return &provider;
        }
    }
    return nullptr;
}

// --- WebMercator ----------------------------------------------------------------------------

QPointF WebMercator::lonlat_to_world(double lon_deg, double lat_deg) {
    const double lat = std::clamp(lat_deg, -kMaxLatitude, kMaxLatitude);
    const double x = (lon_deg + 180.0) / 360.0;
    const double sin_lat = std::sin(lat * kPi / 180.0);
    const double y = 0.5 - std::log((1.0 + sin_lat) / (1.0 - sin_lat)) / (4.0 * kPi);
    return QPointF(x, y);
}

QPointF WebMercator::world_to_lonlat(const QPointF& world) {
    const double lon = world.x() * 360.0 - 180.0;
    const double n = kPi - 2.0 * kPi * world.y();
    const double lat = 180.0 / kPi * std::atan(std::sinh(n));
    return QPointF(lon, lat);
}

// --- MemoryBasemapSource --------------------------------------------------------------------

MemoryBasemapSource::MemoryBasemapSource(TileFn fn) : fn_(std::move(fn)) {}

MemoryBasemapSource::~MemoryBasemapSource() = default;

void MemoryBasemapSource::fetch(const BasemapProvider& provider, int z, int x, int y,
                                Callback done) {
    static_cast<void>(provider);
    ++requests_;
    if (offline_) {
        done(false, QImage(), QStringLiteral("offline"));
        return;
    }
    done(true, fn_(z, x, y), QString());
}

void MemoryBasemapSource::cancel() {}

// --- BasemapNetworkSource -------------------------------------------------------------------

struct BasemapNetworkSource::Pending {
    BasemapProvider provider;
    int z = 0;
    int x = 0;
    int y = 0;
    Callback done;
    QNetworkReply* reply = nullptr;
    QTimer* timer = nullptr;
    bool finished = false;
};

BasemapNetworkSource::BasemapNetworkSource(const QString& cache_dir, QObject* parent)
    : QObject(parent), network_(new QNetworkAccessManager(this)) {
    network_->setRedirectPolicy(QNetworkRequest::NoLessSafeRedirectPolicy);
    if (!cache_dir.isEmpty()) {
        auto* cache = new QNetworkDiskCache(this);
        cache->setCacheDirectory(cache_dir);
        cache->setMaximumCacheSize(kCacheBytes);
        network_->setCache(cache);
    }
}

BasemapNetworkSource::~BasemapNetworkSource() = default;

void BasemapNetworkSource::fetch(const BasemapProvider& provider, int z, int x, int y,
                                 Callback done) {
    auto pending = std::make_shared<Pending>();
    pending->provider = provider;
    pending->z = z;
    pending->x = x;
    pending->y = y;
    pending->done = std::move(done);
    queue_.push_back(pending);
    start_next();
}

void BasemapNetworkSource::start_next() {
    while (active_ < kMaxConcurrent && !queue_.empty()) {
        const std::shared_ptr<Pending> pending = queue_.front();
        queue_.erase(queue_.begin());
        ++active_;

        QNetworkRequest request(QUrl(pending->provider.tile_url(pending->z, pending->x,
                                                                pending->y)));
        request.setHeader(QNetworkRequest::UserAgentHeader, user_agent());
        request.setAttribute(QNetworkRequest::CacheLoadControlAttribute,
                             QNetworkRequest::PreferCache);
        request.setAttribute(QNetworkRequest::CacheSaveControlAttribute, true);
        request.setAttribute(QNetworkRequest::RedirectPolicyAttribute,
                             QNetworkRequest::NoLessSafeRedirectPolicy);

        QNetworkReply* reply = network_->get(request);
        pending->reply = reply;
        // A per-request timeout: a provider that does not answer marks the layer unavailable
        // rather than leaving the view waiting forever.
        pending->timer = new QTimer(reply);
        pending->timer->setSingleShot(true);
        connect(pending->timer, &QTimer::timeout, reply, &QNetworkReply::abort);
        pending->timer->start(timeout_ms_);

        connect(reply, &QNetworkReply::finished, this, [this, pending]() {
            if (pending->finished) {
                return;
            }
            pending->finished = true;
            if (pending->timer != nullptr) {
                pending->timer->stop();
            }
            const bool ok = pending->reply->error() == QNetworkReply::NoError;
            QImage tile;
            if (ok) {
                tile.loadFromData(pending->reply->readAll());
            }
            const QString error = ok ? QString() : pending->reply->errorString();
            pending->reply->deleteLater();
            finish(pending, ok && !tile.isNull(), tile, error);
        });
    }
}

void BasemapNetworkSource::finish(const std::shared_ptr<Pending>& pending, bool ok,
                                  const QImage& tile, const QString& error) {
    --active_;
    if (pending->done) {
        pending->done(ok, tile, error);
    }
    start_next();
}

void BasemapNetworkSource::cancel() {
    for (const std::shared_ptr<Pending>& pending : queue_) {
        if (pending->done) {
            pending->done(false, QImage(), QStringLiteral("cancelled"));
        }
    }
    queue_.clear();
    // In-flight replies are aborted; their finished handler runs the callback.
    for (QNetworkReply* reply : network_->findChildren<QNetworkReply*>()) {
        reply->abort();
    }
}

// --- BasemapProjection ----------------------------------------------------------------------

BasemapProjection BasemapProjection::make(const RasterGrid& grid, const CRS& crs, int zoom) {
    BasemapProjection projection;
    if (grid.width <= 0 || grid.height <= 0 || !crs.is_set()) {
        return projection;
    }
    projection.zoom_ = std::clamp(zoom, 0, 22);

    // The grid's four corners in the chunk CRS, then in Web Mercator world coordinates. The
    // transform is built once; a local frame or a build without PROJ leaves the projection
    // invalid, and the view simply draws no basemap.
    std::array<QPointF, 4> world{};
#if defined(ALPHASHAPE_USE_PROJ)
    try {
        const crs::CoordinateSystem source = static_cast<crs::CoordinateSystem>(crs);
        const crs::CoordinateSystem target = crs::CoordinateSystem::from_epsg(3857);
        // A grid already in Web Mercator needs no transform; PROJ may refuse an identity pair.
        const bool identity = source.is_equivalent_to(target);
        const std::optional<crs::CrsTransform> transform =
            identity ? std::nullopt
                     : std::optional<crs::CrsTransform>(
                           crs::CrsTransform::create(source, target));
        const std::array<QPointF, 4> corners = {
            QPointF(grid.origin_x, grid.origin_y),
            QPointF(grid.origin_x + static_cast<double>(grid.width) * grid.pixel_size_x,
                    grid.origin_y),
            QPointF(grid.origin_x + static_cast<double>(grid.width) * grid.pixel_size_x,
                    grid.origin_y - static_cast<double>(grid.height) * grid.pixel_size_y),
            QPointF(grid.origin_x,
                    grid.origin_y - static_cast<double>(grid.height) * grid.pixel_size_y)};
        for (std::size_t i = 0; i < corners.size(); ++i) {
            double mx = corners[i].x();
            double my = corners[i].y();
            if (transform) {
                const std::optional<crs::CrsPoint> point =
                    transform->forward(crs::CrsPoint{mx, my, 0.0});
                if (!point) {
                    return projection;
                }
                mx = point->x;
                my = point->y;
            }
            // Web Mercator metres to the unit square: the projection's world extent is
            // +/- 20037508.342789244 m on both axes.
            constexpr double kHalfExtent = 20037508.342789244;
            world[i] = QPointF((mx + kHalfExtent) / (2.0 * kHalfExtent),
                               0.5 - my / (2.0 * kHalfExtent));
        }
    } catch (...) {
        return projection;
    }
#else
    // Without the PROJ-backed CRS engine a grid cannot be placed on the world map.
    static_cast<void>(world);
    return projection;
#endif

    // Fit the affine world -> cell map from the north-west and north-east corners (the x axis)
    // and the north-west and south-west corners (the y axis). A north-up grid makes this exact;
    // a rotated grid is approximated, which is acceptable for a display layer.
    const QPointF nw = world[0];
    const QPointF ne = world[1];
    const QPointF sw = world[3];
    const double dx_world = ne.x() - nw.x();
    const double dy_world = sw.y() - nw.y();
    if (std::abs(dx_world) < 1e-12 || std::abs(dy_world) < 1e-12) {
        return projection;
    }
    // cell_x = (world.x - nw.x) / dx_world * width; cell_y = (world.y - nw.y) / dy_world * height.
    projection.m00_ = static_cast<double>(grid.width) / dx_world;
    projection.m11_ = static_cast<double>(grid.height) / dy_world;
    projection.bx_ = -nw.x() * projection.m00_;
    projection.by_ = -nw.y() * projection.m11_;
    // The inverse of a diagonal map.
    projection.i00_ = 1.0 / projection.m00_;
    projection.i11_ = 1.0 / projection.m11_;
    projection.ibx_ = -projection.bx_ * projection.i00_;
    projection.iby_ = -projection.by_ * projection.i11_;
    projection.valid_ = true;
    return projection;
}

QPointF BasemapProjection::world_to_cell(const QPointF& world) const {
    return QPointF(m00_ * world.x() + bx_, m11_ * world.y() + by_);
}

QPointF BasemapProjection::cell_to_world(const QPointF& cell) const {
    return QPointF(i00_ * cell.x() + ibx_, i11_ * cell.y() + iby_);
}

std::array<QPointF, 4> BasemapProjection::tile_quad(int x, int y) const {
    const QPointF nw = tile_origin(zoom_, x, y);
    const QPointF se = tile_origin(zoom_, x + 1, y + 1);
    return {world_to_cell(nw), world_to_cell(QPointF(se.x(), nw.y())),
            world_to_cell(se), world_to_cell(QPointF(nw.x(), se.y()))};
}

void BasemapProjection::tile_range(const QRectF& cell_rect, int* x0, int* y0, int* x1,
                                   int* y1) const {
    const int n = tiles_per_side();
    const QPointF top_left = cell_to_world(cell_rect.topLeft());
    const QPointF bottom_right = cell_to_world(cell_rect.bottomRight());
    const auto clamp_tile = [n](double value) {
        return std::clamp(static_cast<int>(std::floor(value * static_cast<double>(n))), 0, n - 1);
    };
    *x0 = clamp_tile(std::min(top_left.x(), bottom_right.x()));
    *y0 = clamp_tile(std::min(top_left.y(), bottom_right.y()));
    *x1 = clamp_tile(std::max(top_left.x(), bottom_right.x()));
    *y1 = clamp_tile(std::max(top_left.y(), bottom_right.y()));
}

// --- BasemapLayer ---------------------------------------------------------------------------

BasemapLayer::BasemapLayer(QObject* parent) : QObject(parent) {
    const std::vector<BasemapProvider> providers = BasemapProviders::bundled();
    if (!providers.empty()) {
        provider_ = providers.front();
    }
}

BasemapLayer::~BasemapLayer() = default;

void BasemapLayer::set_provider(const BasemapProvider& provider) {
    // A provider change invalidates every outstanding fetch: abort them and bump the generation
    // so a reply that still arrives is dropped rather than stored under the new provider.
    cancel_outstanding();
    provider_ = provider;
    clear();
}

void BasemapLayer::set_source(std::unique_ptr<BasemapTileSource> source) {
    cancel_outstanding();
    source_ = std::move(source);
    clear();
}

void BasemapLayer::cancel_outstanding() {
    ++generation_;
    if (source_ != nullptr) {
        source_->cancel();
    }
    pending_.clear();
}

void BasemapLayer::set_enabled(bool enabled) {
    if (enabled_ == enabled) {
        return;
    }
    enabled_ = enabled;
    if (!enabled_) {
        // A disabled layer holds no tiles and makes no request; a late reply is dropped.
        cancel_outstanding();
        clear();
    }
}

void BasemapLayer::set_timeout_ms(int ms) { timeout_ms_ = std::max(1, ms); }

void BasemapLayer::clear() {
    tiles_.clear();
    lru_.clear();
    lru_index_.clear();
    pending_.clear();
    set_unavailable(false);
}

void BasemapLayer::set_cache_capacity(std::size_t tiles) {
    cache_capacity_ = std::max<std::size_t>(std::size_t{1}, tiles);
    evict();
}

void BasemapLayer::touch(const Key& key) {
    const auto index = lru_index_.find(key);
    if (index == lru_index_.end()) {
        return;
    }
    lru_.erase(index->second);
    lru_.push_front(key);
    index->second = lru_.begin();
}

void BasemapLayer::evict() {
    while (tiles_.size() > cache_capacity_ && !lru_.empty()) {
        const Key key = lru_.back();
        lru_.pop_back();
        lru_index_.erase(key);
        tiles_.erase(key);
    }
}

std::size_t BasemapLayer::KeyHash::operator()(const Key& key) const {
    // A small mix of the three coordinates; the tile counts are small enough that a shift and
    // xor is plenty.
    std::size_t h = static_cast<std::size_t>(key.z) * 73856093U;
    h ^= static_cast<std::size_t>(key.x) * 19349663U;
    h ^= static_cast<std::size_t>(key.y) * 83492791U;
    return h;
}

QImage BasemapLayer::tile(int z, int x, int y) {
    if (!enabled_) {
        return QImage();
    }
    const Key key{z, x, y};
    auto found = tiles_.find(key);
    if (found != tiles_.end()) {
        touch(key);
        return found->second;
    }
    request(z, x, y);
    // A synchronous source (the memory source) has already stored the tile by now; the network
    // source has not, and the view repaints when tile_ready() arrives.
    found = tiles_.find(key);
    if (found != tiles_.end()) {
        touch(key);
        return found->second;
    }
    return QImage();
}

void BasemapLayer::request(int z, int x, int y) {
    if (!enabled_ || source_ == nullptr) {
        return;
    }
    const Key key{z, x, y};
    if (pending_.count(key) != 0) {
        return;
    }
    pending_[key] = true;
    // The source calls back on the GUI thread; the layer stores the tile and repaints. The
    // request carries the current generation, so a reply that arrives after a provider change is
    // dropped.
    const std::uint64_t generation = generation_;
    source_->fetch(provider_, z, x, y, [this, key, generation](bool ok, const QImage& tile,
                                                              const QString& error) {
        on_fetched(key, generation, ok, tile, error);
    });
}

void BasemapLayer::on_fetched(const Key& key, std::uint64_t generation, bool ok,
                              const QImage& tile, const QString& error) {
    static_cast<void>(error);
    if (generation != generation_) {
        // A late reply from a provider or source that has since been replaced: ignore it.
        return;
    }
    pending_.erase(key);
    if (!enabled_) {
        return;
    }
    if (ok && !tile.isNull()) {
        tiles_[key] = tile;
        // Insert at the front of the LRU list, replacing any stale entry for the same key.
        const auto existing = lru_index_.find(key);
        if (existing != lru_index_.end()) {
            lru_.erase(existing->second);
        }
        lru_.push_front(key);
        lru_index_[key] = lru_.begin();
        evict();
        set_unavailable(false);
        Q_EMIT tile_ready();
    } else {
        set_unavailable(true);
    }
}

void BasemapLayer::set_unavailable(bool unavailable) {
    if (unavailable_ == unavailable) {
        return;
    }
    unavailable_ = unavailable;
    Q_EMIT availability_changed(unavailable_);
}

bool BasemapLayer::is_idle() const { return pending_.empty(); }

bool BasemapLayer::wait_until_idle(int timeout_ms) {
    // Process events until every queued fetch has been applied or the timeout elapses. The
    // memory source answers synchronously, so this returns at once; the network source delivers
    // its replies through the event loop, which this pumps.
    QElapsedTimer timer;
    timer.start();
    while (!is_idle()) {
        if (timer.elapsed() > timeout_ms) {
            return false;
        }
        QCoreApplication::processEvents(QEventLoop::AllEvents, 20);
    }
    QCoreApplication::processEvents(QEventLoop::AllEvents, 20);
    return is_idle();
}

void BasemapLayer::draw(QPainter* painter, const BasemapProjection& projection,
                        const QRectF& rect) {
    if (!enabled_ || !projection.valid()) {
        return;
    }
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    projection.tile_range(rect, &x0, &y0, &x1, &y1);
    painter->setRenderHint(QPainter::SmoothPixmapTransform, true);
    for (int ty = y0; ty <= y1; ++ty) {
        for (int tx = x0; tx <= x1; ++tx) {
            const QImage image = tile(projection.zoom(), tx, ty);
            if (image.isNull()) {
                continue;
            }
            const std::array<QPointF, 4> quad = projection.tile_quad(tx, ty);
            // A tile is a square in world space; draw it into its cell-space quad. A north-up
            // grid makes the quad axis-aligned, so drawImage is exact and cheap.
            const QRectF target(quad[0], quad[2]);
            painter->drawImage(target, image);
        }
    }
}

QImage BasemapLayer::render(const BasemapProjection& projection, const QSize& size) {
    QImage image(size, QImage::Format_ARGB32);
    image.fill(Qt::transparent);
    if (!projection.valid() || size.isEmpty()) {
        return image;
    }
    QPainter painter(&image);
    draw(&painter, projection, QRectF(0, 0, size.width(), size.height()));
    return image;
}

}  // namespace alphashape::gui
