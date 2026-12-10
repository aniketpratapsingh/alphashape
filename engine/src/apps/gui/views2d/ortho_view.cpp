// OrthoView -- see ortho_view.hpp.

#include "apps/gui/views2d/ortho_view.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <utility>

#include <QColor>
#include <QCoreApplication>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QGraphicsScene>
#include <QGraphicsSimpleTextItem>
#include <QHideEvent>
#include <QImage>
#include <QMessageBox>
#include <QMouseEvent>
#include <QPainter>
#include <QPointer>
#include <QRunnable>
#include <QScrollBar>
#include <QShowEvent>
#include <QThreadPool>
#include <QTransform>
#include <QWheelEvent>

#include "apps/gui/app.hpp"

namespace alphashape::gui {

namespace {

/// The DEM ramp image is capped on its long side so a huge DEM does not cost a huge QImage.
constexpr int kDemImageMax = 2048;

/// The number of worker threads decoding tiles. Decodes are short and independent.
constexpr int kDecodeThreads = 2;

/// The grey ramp: a linear map from the DEM's valid range to 0..255, with nodata transparent.
QRgb ramp_colour(float value, float nodata, float lo, float hi) {
    if (!std::isfinite(value) || value == nodata) {
        return qRgba(0, 0, 0, 0);
    }
    const double span = static_cast<double>(hi) - static_cast<double>(lo);
    double t = span > 0.0 ? (static_cast<double>(value) - static_cast<double>(lo)) / span : 0.5;
    t = std::clamp(t, 0.0, 1.0);
    const int grey = static_cast<int>(std::lround(t * 255.0));
    return qRgba(grey, grey, grey, 255);
}

/// The row-major index of tile (tx, ty) in a level's tile vector. The operands are widened
/// before the multiply so the arithmetic stays unsigned.
std::size_t tile_index(int tx, int ty, int tiles_x) {
    return static_cast<std::size_t>(ty) * static_cast<std::size_t>(tiles_x) +
           static_cast<std::size_t>(tx);
}

/// The row-major index of cell (col, row) in a channel-interleaved raster.
std::size_t cell_index(int col, int row, int width, int channels) {
    return (static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
            static_cast<std::size_t>(col)) *
           static_cast<std::size_t>(channels);
}

}  // namespace

// --- Pool -----------------------------------------------------------------------------------

/// The decode pool and the outstanding-decode counter. The counter is read on the GUI thread
/// only (the worker posts its result back with a queued call), so a plain int is enough.
struct OrthoView::Pool {
    QThreadPool pool;
    int outstanding = 0;

    Pool() {
        pool.setMaxThreadCount(kDecodeThreads);
        pool.setExpiryTimeout(30000);
    }
};

/// One decode. Runs on the pool thread; posts the result back to the view with a queued call.
/// The view is held through a QPointer so a decode that outlives the view is dropped rather
/// than delivered to a dead object; the destructor also waits for the pool, so in practice the
/// pointer is always live.
class OrthoDecodeJob : public QRunnable {
public:
    OrthoDecodeJob(OrthoView* owner, std::shared_ptr<const GeoRaster<std::uint8_t>> raster,
                   int level, int factor, int tx, int ty, int generation)
        : owner_(owner),
          raster_(std::move(raster)),
          level_(level),
          factor_(factor),
          tx_(tx),
          ty_(ty),
          generation_(generation) {}

    void run() override;

private:
    QPointer<OrthoView> owner_;
    std::shared_ptr<const GeoRaster<std::uint8_t>> raster_;
    int level_;
    int factor_;
    int tx_;
    int ty_;
    int generation_;
};

// --- OrthoView ------------------------------------------------------------------------------

OrthoView::OrthoView(GuiApp& app, QWidget* parent)
    : QGraphicsView(parent), app_(app), pool_(std::make_unique<Pool>()) {
    setObjectName(QStringLiteral("ortho.view"));
    scene_ = new QGraphicsScene(this);
    setScene(scene_);
    setRenderHint(QPainter::SmoothPixmapTransform, false);
    setRenderHint(QPainter::Antialiasing, true);
    setDragMode(QGraphicsView::NoDrag);
    setTransformationAnchor(QGraphicsView::NoAnchor);
    setResizeAnchor(QGraphicsView::NoAnchor);
    setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    setBackgroundBrush(QColor(24, 24, 28));
    setFocusPolicy(Qt::StrongFocus);

    message_item_ = scene_->addSimpleText(QString());
    message_item_->setBrush(QColor(200, 200, 200));
    message_item_->setVisible(false);

    error_handler_ = [this](const QString& title, const QString& message) {
        report(title, message);
    };
}

OrthoView::~OrthoView() {
    // Stop the pool and wait for every job, so no decode touches the view after this returns.
    pool_->pool.clear();
    pool_->pool.waitForDone();
}

void OrthoView::set_orthomosaic(Orthomosaic ortho) {
    // One copy of the pixels: the Orthomosaic owns them and raster_ aliases its raster, so the
    // decode jobs and the view share the same buffer instead of holding two.
    ortho_ = std::make_shared<const Orthomosaic>(std::move(ortho));
    raster_ = std::shared_ptr<const GeoRaster<std::uint8_t>>(ortho_, &ortho_->raster);
    stale_ = false;
    ++generation_;
    decoded_tiles_ = 0;
    rebuild_levels();
    if (ortho_->raster.empty()) {
        raster_.reset();  // an empty ortho holds no raster
        message_item_->setText(tr("No orthomosaic in this chunk"));
        message_item_->setVisible(true);
        message_item_->setPos(0, 0);
        scene_->setSceneRect(QRectF(0, 0, 1, 1));
        viewport()->update();
        return;
    }
    message_item_->setVisible(false);
    scene_->setSceneRect(raster_rect());
    fit_raster();
    request_visible_tiles();
    viewport()->update();
    Q_EMIT view_changed();
}

const Orthomosaic& OrthoView::orthomosaic() const {
    static const Orthomosaic kEmpty;
    return ortho_ != nullptr ? *ortho_ : kEmpty;
}

void OrthoView::set_elevation(const std::optional<Elevation>& dem) {
    dem_ = dem;
    rebuild_dem_image();
    viewport()->update();
}

void OrthoView::release_raster() {
    // Bump the generation first so any decode still in flight is dropped when it lands; the
    // jobs hold their own shared_ptr to the raster, so clearing ours cannot free it under them.
    ++generation_;
    ortho_.reset();
    raster_.reset();
    dem_.reset();
    dem_image_ = QImage();
    levels_.clear();
    shown_level_ = 0;
    decoded_tiles_ = 0;
    stale_ = true;
    message_item_->setVisible(false);
    scene_->setSceneRect(QRectF(0, 0, 1, 1));
    viewport()->update();
}

void OrthoView::reload_from_document() {
    if (app_.jobs().busy()) {
        return;
    }
    // A hidden view holds no raster: a job that ends with the Ortho tab in the background must
    // not duplicate a multi-gigabyte orthomosaic. The next show reloads.
    if (!isVisible()) {
        release_raster();
        return;
    }
    // Copy the assets inside the lock so no Chunk pointer escapes read_document().
    LoadedAssets loaded = app_.read_document([](const Document& document) {
        LoadedAssets assets;
        const Chunk* chunk = document.active_chunk();
        if (chunk == nullptr) {
            return assets;
        }
        assets.ortho = chunk->orthomosaic();
        if (!chunk->elevations().empty()) {
            assets.dem = chunk->elevation();
        }
        return assets;
    });
    set_orthomosaic(std::move(loaded.ortho));
    set_elevation(loaded.dem);
}

void OrthoView::showEvent(QShowEvent* event) {
    QGraphicsView::showEvent(event);
    // A job that owns the document leaves the view stale; its busy_changed reloads it.
    if (stale_) {
        reload_from_document();
    }
}

void OrthoView::hideEvent(QHideEvent* event) {
    QGraphicsView::hideEvent(event);
    // A QTabWidget hides the tabs that are not current, so switching away frees the raster.
    release_raster();
}

QPointF OrthoView::cell_at(const QPoint& view_pos) const {
    return mapToScene(view_pos);
}

void OrthoView::fit_raster() {
    if (orthomosaic().raster.empty()) {
        return;
    }
    const QRectF rect = raster_rect();
    const QSize vp = viewport()->size();
    if (vp.width() <= 0 || vp.height() <= 0 || rect.width() <= 0 || rect.height() <= 0) {
        return;
    }
    const double sx = static_cast<double>(vp.width()) / rect.width();
    const double sy = static_cast<double>(vp.height()) / rect.height();
    const double scale = std::clamp(std::min(sx, sy), kMinZoom, kMaxZoom);
    QTransform transform;
    transform.scale(scale, scale);
    setTransform(transform);
    zoom_ = scale;
    centerOn(rect.center());
    shown_level_ = level_for_zoom();
    ensure_level(shown_level_);
    request_visible_tiles();
    Q_EMIT view_changed();
}

void OrthoView::set_zoom(double zoom, const QPointF& anchor) {
    if (orthomosaic().raster.empty()) {
        return;
    }
    const double target = std::clamp(zoom, kMinZoom, kMaxZoom);
    const QPointF anchor_cell =
        anchor.x() < 0.0 && anchor.y() < 0.0 ? mapToScene(viewport()->rect().center()) : anchor;
    const QPoint anchor_view = mapFromScene(anchor_cell);
    QTransform transform;
    transform.scale(target, target);
    setTransform(transform);
    zoom_ = target;
    // Keep the anchor cell under the same viewport position.
    const QPointF after = mapToScene(anchor_view);
    const QPointF delta = after - anchor_cell;
    centerOn(mapToScene(viewport()->rect().center()) - delta);
    const int level = level_for_zoom();
    if (level != shown_level_) {
        shown_level_ = level;
        ensure_level(shown_level_);
    }
    request_visible_tiles();
    viewport()->update();
    Q_EMIT view_changed();
}

int OrthoView::current_level() const {
    return shown_level_;
}

QSize OrthoView::tile_grid(int level) const {
    if (level < 0 || level >= static_cast<int>(levels_.size())) {
        return QSize(0, 0);
    }
    const Level& lvl = levels_[static_cast<std::size_t>(level)];
    return QSize(lvl.tiles_x, lvl.tiles_y);
}

TileState OrthoView::tile_state(int level, int tx, int ty) const {
    if (level < 0 || level >= static_cast<int>(levels_.size())) {
        return TileState::Empty;
    }
    const Level& lvl = levels_[static_cast<std::size_t>(level)];
    if (tx < 0 || ty < 0 || tx >= lvl.tiles_x || ty >= lvl.tiles_y) {
        return TileState::Empty;
    }
    return lvl.tiles[tile_index(tx, ty, lvl.tiles_x)].state;
}

QImage OrthoView::tile_pixmap(int level, int tx, int ty) const {
    if (level < 0 || level >= static_cast<int>(levels_.size())) {
        return QImage();
    }
    const Level& lvl = levels_[static_cast<std::size_t>(level)];
    if (tx < 0 || ty < 0 || tx >= lvl.tiles_x || ty >= lvl.tiles_y) {
        return QImage();
    }
    return lvl.tiles[tile_index(tx, ty, lvl.tiles_x)].image;
}

QRgb OrthoView::displayed_cell(int col, int row) const {
    const GeoRaster<std::uint8_t>& raster = orthomosaic().raster;
    if (raster.empty() || col < 0 || row < 0 || col >= raster.grid.width ||
        row >= raster.grid.height) {
        return qRgba(0, 0, 0, 0);
    }
    const Level& lvl = levels_[static_cast<std::size_t>(shown_level_)];
    const int tx = col / (kTileSize * lvl.factor);
    const int ty = row / (kTileSize * lvl.factor);
    if (tx < 0 || ty < 0 || tx >= lvl.tiles_x || ty >= lvl.tiles_y) {
        return qRgba(0, 0, 0, 0);
    }
    const Tile& tile = lvl.tiles[tile_index(tx, ty, lvl.tiles_x)];
    if (tile.state != TileState::Ready || tile.image.isNull()) {
        return tile.placeholder;
    }
    const int local_x = col - tx * kTileSize * lvl.factor;
    const int local_y = row - ty * kTileSize * lvl.factor;
    const int px = local_x / lvl.factor;
    const int py = local_y / lvl.factor;
    if (px < 0 || py < 0 || px >= tile.image.width() || py >= tile.image.height()) {
        return tile.placeholder;
    }
    return tile.image.pixel(px, py);
}

bool OrthoView::wait_until_idle(int timeout_ms) {
    QElapsedTimer timer;
    timer.start();
    while (!is_idle()) {
        if (timer.elapsed() > timeout_ms) {
            return false;
        }
        QCoreApplication::processEvents(QEventLoop::AllEvents, 20);
    }
    // One more pass so the queued apply_result calls that made it idle are delivered.
    QCoreApplication::processEvents(QEventLoop::AllEvents, 20);
    return is_idle();
}

bool OrthoView::is_idle() const {
    return pool_->outstanding == 0;
}

void OrthoView::request_all_tiles() {
    if (orthomosaic().raster.empty() || levels_.empty()) {
        return;
    }
    const int level = std::clamp(shown_level_, 0, static_cast<int>(levels_.size()) - 1);
    Level& lvl = levels_[static_cast<std::size_t>(level)];
    for (int ty = 0; ty < lvl.tiles_y; ++ty) {
        for (int tx = 0; tx < lvl.tiles_x; ++tx) {
            Tile& tile = lvl.tiles[tile_index(tx, ty, lvl.tiles_x)];
            if (tile.state != TileState::Empty) {
                continue;
            }
            tile.state = TileState::Pending;
            ++pool_->outstanding;
            pool_->pool.start(new OrthoDecodeJob(this, raster_, level, lvl.factor, tx, ty,
                                                 generation_));
        }
    }
}

void OrthoView::set_error_handler(ErrorHandler handler) {
    error_handler_ = std::move(handler);
}

// --- levels ---------------------------------------------------------------------------------

void OrthoView::rebuild_levels() {
    levels_.clear();
    shown_level_ = 0;
    if (orthomosaic().raster.empty()) {
        return;
    }
    Level level0;
    level0.factor = 1;
    level0.width = orthomosaic().raster.grid.width;
    level0.height = orthomosaic().raster.grid.height;
    level0.tiles_x = (level0.width + kTileSize - 1) / kTileSize;
    level0.tiles_y = (level0.height + kTileSize - 1) / kTileSize;
    level0.tiles.resize(static_cast<std::size_t>(level0.tiles_x) *
                        static_cast<std::size_t>(level0.tiles_y));
    for (int ty = 0; ty < level0.tiles_y; ++ty) {
        for (int tx = 0; tx < level0.tiles_x; ++tx) {
            Tile& tile = level0.tiles[tile_index(tx, ty, level0.tiles_x)];
            tile.placeholder = tile_placeholder(orthomosaic().raster, 1, tx, ty);
        }
    }
    levels_.push_back(std::move(level0));
}

int OrthoView::level_for_zoom() const {
    if (levels_.empty()) {
        return 0;
    }
    // The smallest level whose cell is at least one screen pixel: factor <= 1 / zoom.
    int level = 0;
    double factor = 1.0;
    while (factor * 2.0 <= 1.0 / std::max(zoom_, 1e-9) &&
           levels_[0].width / static_cast<int>(factor * 2.0) >= 1 &&
           levels_[0].height / static_cast<int>(factor * 2.0) >= 1) {
        factor *= 2.0;
        ++level;
    }
    return level;
}

void OrthoView::ensure_level(int level) {
    if (level <= 0 || orthomosaic().raster.empty()) {
        return;
    }
    while (static_cast<int>(levels_.size()) <= level) {
        const Level& prev = levels_.back();
        Level next;
        next.factor = prev.factor * 2;
        next.width = std::max(1, prev.width / 2);
        next.height = std::max(1, prev.height / 2);
        next.tiles_x = (next.width + kTileSize - 1) / kTileSize;
        next.tiles_y = (next.height + kTileSize - 1) / kTileSize;
        next.tiles.resize(static_cast<std::size_t>(next.tiles_x) *
                          static_cast<std::size_t>(next.tiles_y));
        for (int ty = 0; ty < next.tiles_y; ++ty) {
            for (int tx = 0; tx < next.tiles_x; ++tx) {
                Tile& tile = next.tiles[tile_index(tx, ty, next.tiles_x)];
                tile.placeholder = tile_placeholder(orthomosaic().raster, next.factor, tx, ty);
            }
        }
        levels_.push_back(std::move(next));
    }
}

void OrthoView::request_visible_tiles() {
    if (orthomosaic().raster.empty() || levels_.empty()) {
        return;
    }
    const int level = std::clamp(shown_level_, 0, static_cast<int>(levels_.size()) - 1);
    Level& lvl = levels_[static_cast<std::size_t>(level)];
    // The visible cell rectangle, in level cells, padded by one tile so a small pan does not
    // immediately need a new decode.
    const QRectF visible = mapToScene(viewport()->rect()).boundingRect();
    const double cell_per_level = static_cast<double>(lvl.factor);
    const int x0 = static_cast<int>(std::floor(visible.left() / cell_per_level)) - kTileSize;
    const int y0 = static_cast<int>(std::floor(visible.top() / cell_per_level)) - kTileSize;
    const int x1 = static_cast<int>(std::ceil(visible.right() / cell_per_level)) + kTileSize;
    const int y1 = static_cast<int>(std::ceil(visible.bottom() / cell_per_level)) + kTileSize;
    const int tx0 = std::max(0, x0 / kTileSize);
    const int ty0 = std::max(0, y0 / kTileSize);
    const int tx1 = std::min(lvl.tiles_x - 1, x1 / kTileSize);
    const int ty1 = std::min(lvl.tiles_y - 1, y1 / kTileSize);
    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            Tile& tile = lvl.tiles[tile_index(tx, ty, lvl.tiles_x)];
            if (tile.state != TileState::Empty) {
                continue;
            }
            tile.state = TileState::Pending;
            ++pool_->outstanding;
            pool_->pool.start(new OrthoDecodeJob(this, raster_, level, lvl.factor, tx, ty,
                                                 generation_));
        }
    }
}

void OrthoView::apply_result(const DecodeResult& result) {
    if (pool_->outstanding > 0) {
        --pool_->outstanding;
    }
    if (result.generation != generation_) {
        return;  // the raster changed under the decode
    }
    if (result.level < 0 || result.level >= static_cast<int>(levels_.size())) {
        return;
    }
    Level& lvl = levels_[static_cast<std::size_t>(result.level)];
    if (result.tx < 0 || result.ty < 0 || result.tx >= lvl.tiles_x || result.ty >= lvl.tiles_y) {
        return;
    }
    Tile& tile = lvl.tiles[tile_index(result.tx, result.ty, lvl.tiles_x)];
    if (!result.ok) {
        tile.state = TileState::Empty;
        return;
    }
    tile.image = result.image;
    tile.placeholder = result.placeholder;
    tile.state = TileState::Ready;
    ++decoded_tiles_;
    viewport()->update();
    Q_EMIT tile_ready();
}

OrthoView::DecodeResult OrthoView::decode_tile(
    const std::shared_ptr<const GeoRaster<std::uint8_t>>& raster, int level, int factor, int tx,
    int ty, int generation) {
    DecodeResult result;
    result.level = level;
    result.tx = tx;
    result.ty = ty;
    result.generation = generation;
    const int level_width = std::max(1, raster->grid.width / factor);
    const int level_height = std::max(1, raster->grid.height / factor);
    const int x0 = tx * kTileSize;
    const int y0 = ty * kTileSize;
    const int w = std::min(kTileSize, level_width - x0);
    const int h = std::min(kTileSize, level_height - y0);
    if (w <= 0 || h <= 0) {
        return result;
    }
    QImage image(w, h, QImage::Format_ARGB32);
    image.fill(Qt::transparent);
    const int channels = raster->channels;
    for (int py = 0; py < h; ++py) {
        QRgb* line = reinterpret_cast<QRgb*>(image.scanLine(py));
        for (int px = 0; px < w; ++px) {
            // Box-filter the factor x factor block of full-resolution cells.
            const int base_x = (x0 + px) * factor;
            const int base_y = (y0 + py) * factor;
            std::uint64_t r = 0, g = 0, b = 0, a = 0;
            int count = 0;
            for (int dy = 0; dy < factor; ++dy) {
                const int cy = base_y + dy;
                if (cy >= raster->grid.height) {
                    break;
                }
                for (int dx = 0; dx < factor; ++dx) {
                    const int cx = base_x + dx;
                    if (cx >= raster->grid.width) {
                        break;
                    }
                    const std::size_t index =
                        cell_index(cx, cy, raster->grid.width, channels);
                    r += raster->data[index];
                    g += channels > 1 ? raster->data[index + 1U] : raster->data[index];
                    b += channels > 2 ? raster->data[index + 2U] : raster->data[index];
                    a += channels > 3 ? raster->data[index + 3U] : std::uint64_t{255};
                    ++count;
                }
            }
            if (count == 0) {
                line[px] = qRgba(0, 0, 0, 0);
                continue;
            }
            const std::uint64_t n = static_cast<std::uint64_t>(count);
            line[px] = qRgba(static_cast<int>(r / n), static_cast<int>(g / n),
                             static_cast<int>(b / n), static_cast<int>(a / n));
        }
    }
    result.image = image;
    result.placeholder = tile_placeholder(*raster, factor, tx, ty);
    result.ok = true;
    return result;
}

QRgb OrthoView::tile_placeholder(const GeoRaster<std::uint8_t>& raster, int factor, int tx,
                                 int ty) {
    const int level_width = std::max(1, raster.grid.width / factor);
    const int level_height = std::max(1, raster.grid.height / factor);
    const int x0 = tx * kTileSize;
    const int y0 = ty * kTileSize;
    const int w = std::min(kTileSize, level_width - x0);
    const int h = std::min(kTileSize, level_height - y0);
    if (w <= 0 || h <= 0) {
        return qRgba(0, 0, 0, 0);
    }
    const int channels = raster.channels;
    // Sample a bounded grid of cells so a huge tile costs a fixed amount.
    const int step = std::max(1, std::max(w, h) / 16);
    std::uint64_t r = 0, g = 0, b = 0, a = 0;
    int count = 0;
    for (int py = 0; py < h; py += step) {
        for (int px = 0; px < w; px += step) {
            const int cx = (x0 + px) * factor;
            const int cy = (y0 + py) * factor;
            if (cx >= raster.grid.width || cy >= raster.grid.height) {
                continue;
            }
            const std::size_t index =
                cell_index(cx, cy, raster.grid.width, channels);
            r += raster.data[index];
            g += channels > 1 ? raster.data[index + 1U] : raster.data[index];
            b += channels > 2 ? raster.data[index + 2U] : raster.data[index];
            a += channels > 3 ? raster.data[index + 3U] : std::uint64_t{255};
            ++count;
        }
    }
    if (count == 0) {
        return qRgba(0, 0, 0, 0);
    }
    const std::uint64_t n = static_cast<std::uint64_t>(count);
    return qRgba(static_cast<int>(r / n), static_cast<int>(g / n),
                 static_cast<int>(b / n), static_cast<int>(a / n));
}

QRectF OrthoView::raster_rect() const {
    if (orthomosaic().raster.empty()) {
        return QRectF(0, 0, 1, 1);
    }
    return QRectF(0, 0, orthomosaic().raster.grid.width, orthomosaic().raster.grid.height);
}

// --- DEM ramp -------------------------------------------------------------------------------

std::optional<std::pair<float, float>> OrthoView::dem_range() const {
    if (!dem_ || dem_->raster.empty()) {
        return std::nullopt;
    }
    const GeoRaster<float>& raster = dem_->raster;
    const float nodata = dem_->nodata;
    float lo = std::numeric_limits<float>::infinity();
    float hi = -std::numeric_limits<float>::infinity();
    const std::size_t cells = static_cast<std::size_t>(raster.grid.width) *
                              static_cast<std::size_t>(raster.grid.height);
    const std::size_t step = std::max<std::size_t>(std::size_t{1}, cells / std::size_t{1000000});
    for (std::size_t i = 0; i < cells; i += step) {
        const float value = raster.data[i * static_cast<std::size_t>(raster.channels)];
        if (!std::isfinite(value) || value == nodata) {
            continue;
        }
        lo = std::min(lo, value);
        hi = std::max(hi, value);
    }
    if (!std::isfinite(lo) || !std::isfinite(hi)) {
        return std::nullopt;
    }
    return std::make_pair(lo, hi);
}

void OrthoView::rebuild_dem_image() {
    dem_image_ = QImage();
    if (!dem_ || dem_->raster.empty()) {
        return;
    }
    const GeoRaster<float>& raster = dem_->raster;
    const std::optional<std::pair<float, float>> range = dem_range();
    if (!range) {
        return;
    }
    const int w = raster.grid.width;
    const int h = raster.grid.height;
    const int scale = std::max(1, std::max(w, h) / kDemImageMax);
    const int iw = std::max(1, w / scale);
    const int ih = std::max(1, h / scale);
    dem_image_ = QImage(iw, ih, QImage::Format_ARGB32);
    dem_image_.fill(Qt::transparent);
    for (int py = 0; py < ih; ++py) {
        QRgb* line = reinterpret_cast<QRgb*>(dem_image_.scanLine(py));
        for (int px = 0; px < iw; ++px) {
            const int cx = std::min(w - 1, px * scale);
            const int cy = std::min(h - 1, py * scale);
            const float value = raster.at(cx, cy);
            line[px] = ramp_colour(value, dem_->nodata, range->first, range->second);
        }
    }
}

QRgb OrthoView::dem_colour(int col, int row) const {
    if (dem_image_.isNull() || !dem_) {
        return qRgba(0, 0, 0, 0);
    }
    const int w = dem_->raster.grid.width;
    const int h = dem_->raster.grid.height;
    if (w <= 0 || h <= 0) {
        return qRgba(0, 0, 0, 0);
    }
    const int px = std::clamp(col * dem_image_.width() / w, 0, dem_image_.width() - 1);
    const int py = std::clamp(row * dem_image_.height() / h, 0, dem_image_.height() - 1);
    return dem_image_.pixel(px, py);
}

// --- painting -------------------------------------------------------------------------------

void OrthoView::drawBackground(QPainter* painter, const QRectF& rect) {
    painter->fillRect(rect, backgroundBrush());
    if (orthomosaic().raster.empty() || levels_.empty()) {
        return;
    }
    const int level = std::clamp(shown_level_, 0, static_cast<int>(levels_.size()) - 1);
    const Level& lvl = levels_[static_cast<std::size_t>(level)];
    const double cell_per_level = static_cast<double>(lvl.factor);
    // The tiles the exposed rectangle touches.
    const int tx0 = std::max(0, static_cast<int>(std::floor(rect.left() / cell_per_level)) /
                                    kTileSize);
    const int ty0 = std::max(0, static_cast<int>(std::floor(rect.top() / cell_per_level)) /
                                    kTileSize);
    const int tx1 = std::min(lvl.tiles_x - 1,
                             static_cast<int>(std::ceil(rect.right() / cell_per_level)) /
                                 kTileSize);
    const int ty1 = std::min(lvl.tiles_y - 1,
                             static_cast<int>(std::ceil(rect.bottom() / cell_per_level)) /
                                 kTileSize);
    painter->setRenderHint(QPainter::SmoothPixmapTransform, false);
    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            const Tile& tile = lvl.tiles[tile_index(tx, ty, lvl.tiles_x)];
            const QRectF target(tx * kTileSize * cell_per_level,
                                ty * kTileSize * cell_per_level,
                                kTileSize * cell_per_level, kTileSize * cell_per_level);
            if (tile.state == TileState::Ready && !tile.image.isNull()) {
                painter->drawImage(target, tile.image);
            } else {
                painter->fillRect(target, QColor::fromRgba(tile.placeholder));
            }
        }
    }
    // The DEM ramp shows through the ortho's transparent (nodata) cells.
    if (!dem_image_.isNull()) {
        painter->setOpacity(1.0);
        painter->drawImage(raster_rect(), dem_image_);
    }
}

// --- input ----------------------------------------------------------------------------------

void OrthoView::wheelEvent(QWheelEvent* event) {
    if (orthomosaic().raster.empty()) {
        QGraphicsView::wheelEvent(event);
        return;
    }
    const double steps = event->angleDelta().y() / 120.0;
    if (steps == 0.0) {
        event->ignore();
        return;
    }
    const QPointF anchor = mapToScene(event->position().toPoint());
    set_zoom(zoom_ * std::pow(1.25, steps), anchor);
    event->accept();
}

void OrthoView::mousePressEvent(QMouseEvent* event) {
    if (event->button() == Qt::MiddleButton ||
        (event->button() == Qt::LeftButton && (event->modifiers() & Qt::AltModifier))) {
        panning_ = true;
        pan_last_ = event->pos();
        setCursor(Qt::ClosedHandCursor);
        event->accept();
        return;
    }
    QGraphicsView::mousePressEvent(event);
}

void OrthoView::mouseMoveEvent(QMouseEvent* event) {
    if (panning_) {
        const QPoint delta = event->pos() - pan_last_;
        pan_last_ = event->pos();
        horizontalScrollBar()->setValue(horizontalScrollBar()->value() - delta.x());
        verticalScrollBar()->setValue(verticalScrollBar()->value() - delta.y());
        request_visible_tiles();
        viewport()->update();
        Q_EMIT view_changed();
        event->accept();
        return;
    }
    QGraphicsView::mouseMoveEvent(event);
}

void OrthoView::mouseReleaseEvent(QMouseEvent* event) {
    if (panning_ && (event->button() == Qt::MiddleButton || event->button() == Qt::LeftButton)) {
        panning_ = false;
        unsetCursor();
        event->accept();
        return;
    }
    QGraphicsView::mouseReleaseEvent(event);
}

void OrthoView::resizeEvent(QResizeEvent* event) {
    QGraphicsView::resizeEvent(event);
    request_visible_tiles();
    Q_EMIT view_changed();
}

void OrthoView::scrollContentsBy(int dx, int dy) {
    QGraphicsView::scrollContentsBy(dx, dy);
    request_visible_tiles();
    Q_EMIT view_changed();
}

void OrthoView::update_zoom_from_transform() {
    zoom_ = transform().m11();
}

void OrthoView::report(const QString& title, const QString& message) {
    QMessageBox::warning(this, title, message);
}

// --- the decode job -------------------------------------------------------------------------

void OrthoDecodeJob::run() {
    OrthoView::DecodeResult result =
        OrthoView::decode_tile(raster_, level_, factor_, tx_, ty_, generation_);
    OrthoView* owner = owner_.data();
    if (owner == nullptr) {
        return;
    }
    QMetaObject::invokeMethod(
        owner, [owner, result]() { owner->apply_result(result); }, Qt::QueuedConnection);
}

}  // namespace alphashape::gui
