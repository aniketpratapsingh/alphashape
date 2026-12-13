// OrthoView -- see ortho_view.hpp.

#include "apps/gui/views2d/ortho_view.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <memory>
#include <utility>

#include <QColor>
#include <QGraphicsScene>
#include <QGraphicsSimpleTextItem>
#include <QHideEvent>
#include <QImage>
#include <QKeyEvent>
#include <QMessageBox>
#include <QMouseEvent>
#include <QPainter>
#include <QScrollBar>
#include <QShowEvent>
#include <QStandardPaths>
#include <QTransform>
#include <QWheelEvent>

#include "apps/gui/app.hpp"

namespace alphashape::gui {

namespace {

/// The process-wide basemap source factory. Empty in production, so the view builds the network
/// source; a test installs a factory that returns a memory source.
OrthoView::BasemapSourceFactory& basemap_source_factory() {
    static OrthoView::BasemapSourceFactory factory;
    return factory;
}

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

/// The row-major index of cell (col, row) in a channel-interleaved raster.
std::size_t cell_index(int col, int row, int width, int channels) {
    return (static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
            static_cast<std::size_t>(col)) *
           static_cast<std::size_t>(channels);
}

/// A bounded overview of an RGBA raster: at most TileCache::kOverviewMax on its long side.
QImage make_overview(const GeoRaster<std::uint8_t>& raster) {
    if (raster.empty()) {
        return QImage();
    }
    const int w = raster.grid.width;
    const int h = raster.grid.height;
    const int scale = std::max(1, std::max(w, h) / TileCache::kOverviewMax);
    const int iw = std::max(1, w / scale);
    const int ih = std::max(1, h / scale);
    QImage image(iw, ih, QImage::Format_ARGB32);
    image.fill(Qt::transparent);
    const int channels = raster.channels;
    for (int py = 0; py < ih; ++py) {
        QRgb* line = reinterpret_cast<QRgb*>(image.scanLine(py));
        for (int px = 0; px < iw; ++px) {
            const int cx = std::min(w - 1, px * scale);
            const int cy = std::min(h - 1, py * scale);
            const std::size_t index = cell_index(cx, cy, w, channels);
            const int r = raster.data[index];
            const int g = channels > 1 ? raster.data[index + 1U] : r;
            const int b = channels > 2 ? raster.data[index + 2U] : r;
            const int a = channels > 3 ? raster.data[index + 3U] : 255;
            line[px] = qRgba(r, g, b, a);
        }
    }
    return image;
}

/// The valid height range of a DEM (min, max), or nullopt.
std::optional<std::pair<float, float>> dem_range(const Elevation& dem) {
    if (dem.raster.empty()) {
        return std::nullopt;
    }
    const GeoRaster<float>& raster = dem.raster;
    const float nodata = dem.nodata;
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

/// Build the DEM's grey ramp and its hillshade, both bounded to kOverviewMax on the long side.
void make_dem_images(const Elevation& dem, QImage* ramp, QImage* hillshade) {
    *ramp = QImage();
    *hillshade = QImage();
    if (dem.raster.empty()) {
        return;
    }
    const std::optional<std::pair<float, float>> range = dem_range(dem);
    if (!range) {
        return;
    }
    const GeoRaster<float>& raster = dem.raster;
    const int w = raster.grid.width;
    const int h = raster.grid.height;
    const int scale = std::max(1, std::max(w, h) / TileCache::kOverviewMax);
    const int iw = std::max(1, w / scale);
    const int ih = std::max(1, h / scale);
    *ramp = QImage(iw, ih, QImage::Format_ARGB32);
    (*ramp).fill(Qt::transparent);
    *hillshade = QImage(iw, ih, QImage::Format_ARGB32);
    (*hillshade).fill(Qt::transparent);
    // A light from the north-west at 45 degrees, in the DEM's cell units.
    const double lx = -0.5;
    const double ly = -0.5;
    const double lz = 0.7071067811865476;
    for (int py = 0; py < ih; ++py) {
        QRgb* ramp_line = reinterpret_cast<QRgb*>((*ramp).scanLine(py));
        QRgb* shade_line = reinterpret_cast<QRgb*>((*hillshade).scanLine(py));
        for (int px = 0; px < iw; ++px) {
            const int cx = std::min(w - 1, px * scale);
            const int cy = std::min(h - 1, py * scale);
            const float value = raster.at(cx, cy);
            ramp_line[px] = ramp_colour(value, dem.nodata, range->first, range->second);
            if (!std::isfinite(value) || value == dem.nodata) {
                shade_line[px] = qRgba(0, 0, 0, 0);
                continue;
            }
            // Central differences on the full-resolution DEM, in cell units.
            const int x0 = std::max(0, cx - 1);
            const int x1 = std::min(w - 1, cx + 1);
            const int y0 = std::max(0, cy - 1);
            const int y1 = std::min(h - 1, cy + 1);
            const double dzdx = (static_cast<double>(raster.at(x1, cy)) -
                                 static_cast<double>(raster.at(x0, cy))) /
                                static_cast<double>(std::max(1, x1 - x0));
            const double dzdy = (static_cast<double>(raster.at(cx, y1)) -
                                 static_cast<double>(raster.at(cx, y0))) /
                                static_cast<double>(std::max(1, y1 - y0));
            const double nx = -dzdx;
            const double ny = -dzdy;
            const double nz = 1.0;
            const double norm = std::sqrt(nx * nx + ny * ny + nz * nz);
            const double shade =
                std::clamp((nx * lx + ny * ly + nz * lz) / std::max(norm, 1e-12), 0.0, 1.0);
            const int grey = static_cast<int>(std::lround(30.0 + 225.0 * shade));
            shade_line[px] = qRgba(grey, grey, grey, 255);
        }
    }
}

/// Cut one tile from the active chunk's ortho inside read_document (worker thread). The raster
/// is never copied out of the lock: the tile is box-filtered straight from the document.
QImage cut_document_tile(const GuiApp& app, std::int32_t chunk_id, int level, int tx, int ty) {
    return app.read_document([chunk_id, level, tx, ty](const Document& document) {
        const Chunk* chunk = document.workspace().find_chunk(chunk_id);
        if (chunk == nullptr) {
            return QImage();
        }
        const Orthomosaic& ortho = chunk->orthomosaic();
        const GeoRaster<std::uint8_t>& raster = ortho.full_raster();
        if (raster.empty()) {
            return QImage();
        }
        const int factor = 1 << std::min(level, 30);
        const int level_width = std::max(1, raster.grid.width / factor);
        const int level_height = std::max(1, raster.grid.height / factor);
        const int x0 = tx * TileCache::kTileSize;
        const int y0 = ty * TileCache::kTileSize;
        const int w = std::min(TileCache::kTileSize, level_width - x0);
        const int h = std::min(TileCache::kTileSize, level_height - y0);
        if (w <= 0 || h <= 0) {
            return QImage();
        }
        QImage image(w, h, QImage::Format_ARGB32);
        image.fill(Qt::transparent);
        const int channels = raster.channels;
        for (int py = 0; py < h; ++py) {
            QRgb* line = reinterpret_cast<QRgb*>(image.scanLine(py));
            for (int px = 0; px < w; ++px) {
                const int base_x = (x0 + px) * factor;
                const int base_y = (y0 + py) * factor;
                std::uint64_t r = 0, g = 0, b = 0, a = 0;
                int count = 0;
                for (int dy = 0; dy < factor; ++dy) {
                    const int cy = base_y + dy;
                    if (cy >= raster.grid.height) {
                        break;
                    }
                    for (int dx = 0; dx < factor; ++dx) {
                        const int cx = base_x + dx;
                        if (cx >= raster.grid.width) {
                            break;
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
                    line[px] = qRgba(0, 0, 0, 0);
                    continue;
                }
                const std::uint64_t n = static_cast<std::uint64_t>(count);
                line[px] = qRgba(static_cast<int>(r / n), static_cast<int>(g / n),
                                 static_cast<int>(b / n), static_cast<int>(a / n));
            }
        }
        return image;
    });
}

}  // namespace

// --- OrthoView ------------------------------------------------------------------------------

OrthoView::OrthoView(GuiApp& app, QWidget* parent) : QGraphicsView(parent), app_(app) {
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

    tile_cache_ = new TileCache(this);
    connect(tile_cache_, &TileCache::tile_ready, this, [this]() {
        viewport()->update();
        Q_EMIT tile_ready();
    });

    // The basemap is off by default and holds no source until it is enabled, so a disabled view
    // opens no socket.
    basemap_ = new BasemapLayer(this);
    connect(basemap_, &BasemapLayer::tile_ready, this, [this]() { viewport()->update(); });
    connect(basemap_, &BasemapLayer::availability_changed, this,
            [this](bool) { viewport()->update(); });

    error_handler_ = [this](const QString& title, const QString& message) {
        report(title, message);
    };
}

OrthoView::~OrthoView() = default;

void OrthoView::set_orthomosaic(Orthomosaic ortho) {
    // A test hook: the reader owns the synthetic raster, so the view keeps only the cache and
    // the bounded overview, never the full-resolution pixels.
    auto source = std::make_shared<const Orthomosaic>(std::move(ortho));
    grid_ = source->raster.grid;
    overview_ = make_overview(source->raster);
    stale_ = false;
    if (source->raster.empty()) {
        grid_ = RasterGrid{};
        overview_ = QImage();
        tile_cache_->clear();
        message_item_->setText(tr("No orthomosaic in this chunk"));
        message_item_->setVisible(true);
        message_item_->setPos(0, 0);
        scene_->setSceneRect(QRectF(0, 0, 1, 1));
        viewport()->update();
        return;
    }
    message_item_->setVisible(false);
    const TileCache::Spec spec{grid_, source->raster.channels};
    tile_cache_->set_source(
        spec,
        [source](int level, int tx, int ty) {
            const int factor = 1 << std::min(level, 30);
            const GeoRaster<std::uint8_t>& raster = source->raster;
            const int level_width = std::max(1, raster.grid.width / factor);
            const int level_height = std::max(1, raster.grid.height / factor);
            const int x0 = tx * TileCache::kTileSize;
            const int y0 = ty * TileCache::kTileSize;
            const int w = std::min(TileCache::kTileSize, level_width - x0);
            const int h = std::min(TileCache::kTileSize, level_height - y0);
            if (w <= 0 || h <= 0) {
                return QImage();
            }
            QImage image(w, h, QImage::Format_ARGB32);
            image.fill(Qt::transparent);
            const int channels = raster.channels;
            for (int py = 0; py < h; ++py) {
                QRgb* line = reinterpret_cast<QRgb*>(image.scanLine(py));
                for (int px = 0; px < w; ++px) {
                    const int cx = std::min(raster.grid.width - 1, (x0 + px) * factor);
                    const int cy = std::min(raster.grid.height - 1, (y0 + py) * factor);
                    const std::size_t index =
                        cell_index(cx, cy, raster.grid.width, channels);
                    const int r = raster.data[index];
                    const int g = channels > 1 ? raster.data[index + 1U] : r;
                    const int b = channels > 2 ? raster.data[index + 2U] : r;
                    const int a = channels > 3 ? raster.data[index + 3U] : 255;
                    line[px] = qRgba(r, g, b, a);
                }
            }
            return image;
        },
        overview_);
    scene_->setSceneRect(raster_rect());
    fit_raster();
    request_visible_tiles();
    viewport()->update();
    Q_EMIT view_changed();
}

void OrthoView::set_procedural_source(const TileCache::Spec& spec, TileCache::Reader reader) {
    grid_ = spec.grid;
    overview_ = QImage();
    stale_ = false;
    if (spec.empty()) {
        grid_ = RasterGrid{};
        tile_cache_->clear();
        message_item_->setText(tr("No orthomosaic in this chunk"));
        message_item_->setVisible(true);
        message_item_->setPos(0, 0);
        scene_->setSceneRect(QRectF(0, 0, 1, 1));
        viewport()->update();
        return;
    }
    message_item_->setVisible(false);
    tile_cache_->set_source(spec, std::move(reader), QImage());
    scene_->setSceneRect(raster_rect());
    fit_raster();
    request_visible_tiles();
    viewport()->update();
    Q_EMIT view_changed();
}

void OrthoView::set_elevation(const std::optional<Elevation>& dem) {
    dem_grid_ = RasterGrid{};
    dem_image_ = QImage();
    dem_hillshade_ = QImage();
    if (dem.has_value() && !dem->raster.empty()) {
        dem_grid_ = dem->raster.grid;
        make_dem_images(*dem, &dem_image_, &dem_hillshade_);
    }
    viewport()->update();
}

void OrthoView::release_raster() {
    tile_cache_->clear();
    grid_ = RasterGrid{};
    overview_ = QImage();
    dem_grid_ = RasterGrid{};
    dem_image_ = QImage();
    dem_hillshade_ = QImage();
    shown_level_ = 0;
    stale_ = true;
    message_item_->setVisible(false);
    scene_->setSceneRect(QRectF(0, 0, 1, 1));
    viewport()->update();
}

void OrthoView::install_document_source(std::int32_t chunk_id, const TileCache::Spec& spec,
                                        QImage overview) {
    // The worker reads the document through the app only; it never touches a GUI member.
    const GuiApp* app = &app_;
    tile_cache_->set_source(
        spec,
        [app, chunk_id](int level, int tx, int ty) {
            return cut_document_tile(*app, chunk_id, level, tx, ty);
        },
        std::move(overview));
}

void OrthoView::reload_from_document() {
    if (app_.jobs().busy()) {
        return;
    }
    // A hidden view holds no raster: a job that ends with the Ortho tab in the background must
    // not hold a multi-gigabyte orthomosaic. The next show reloads.
    if (!isVisible()) {
        release_raster();
        return;
    }
    // Build the metadata, the bounded overview and the DEM display images inside the lock, so
    // no Chunk pointer and no full-resolution copy escapes read_document().
    LoadedAssets loaded = app_.read_document([](const Document& document) {
        LoadedAssets assets;
        const Chunk* chunk = document.active_chunk();
        if (chunk == nullptr) {
            return assets;
        }
        const Orthomosaic& ortho = chunk->orthomosaic();
        if (!ortho.empty()) {
            assets.spec = TileCache::Spec{ortho.raster.grid, ortho.raster.channels};
            assets.overview = make_overview(ortho.full_raster());
        }
        if (!chunk->elevations().empty()) {
            const Elevation& dem = chunk->elevation();
            if (!dem.raster.empty()) {
                assets.has_dem = true;
                assets.dem_grid = dem.raster.grid;
                make_dem_images(dem, &assets.dem_ramp, &assets.dem_hillshade);
            }
        }
        return assets;
    });
    const std::int32_t chunk_id = app_.read_document([](const Document& document) {
        const Chunk* chunk = document.active_chunk();
        return chunk == nullptr ? std::int32_t{-1} : chunk->id();
    });
    grid_ = loaded.spec.grid;
    overview_ = loaded.overview;
    // The grid changed, so the basemap projection (if enabled) is rebuilt from the new grid.
    rebuild_basemap_projection();
    dem_grid_ = loaded.dem_grid;
    dem_image_ = loaded.dem_ramp;
    dem_hillshade_ = loaded.dem_hillshade;
    stale_ = false;
    if (loaded.spec.empty() || chunk_id < 0) {
        grid_ = RasterGrid{};
        overview_ = QImage();
        tile_cache_->clear();
        message_item_->setText(tr("No orthomosaic in this chunk"));
        message_item_->setVisible(true);
        message_item_->setPos(0, 0);
        scene_->setSceneRect(QRectF(0, 0, 1, 1));
        viewport()->update();
        return;
    }
    message_item_->setVisible(false);
    install_document_source(chunk_id, loaded.spec, loaded.overview);
    scene_->setSceneRect(raster_rect());
    fit_raster();
    request_visible_tiles();
    viewport()->update();
    Q_EMIT view_changed();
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
    // A QTabWidget hides the tabs that are not current, so switching away frees the cache.
    release_raster();
}

QPointF OrthoView::cell_at(const QPoint& view_pos) const { return mapToScene(view_pos); }

QPointF OrthoView::world_at(const QPointF& cell) const {
    if (grid_.width <= 0 || grid_.height <= 0) {
        return QPointF();
    }
    const int col = static_cast<int>(std::floor(cell.x()));
    const int row = static_cast<int>(std::floor(cell.y()));
    const Eigen::Vector2d centre = grid_.pixel_center(col, row);
    return QPointF(centre.x(), centre.y());
}

QString OrthoView::pixel_readout(const QPointF& cell) {
    if (grid_.width <= 0 || grid_.height <= 0) {
        return QString();
    }
    const int col = static_cast<int>(std::floor(cell.x()));
    const int row = static_cast<int>(std::floor(cell.y()));
    if (!grid_.contains_pixel(col, row)) {
        return QString();
    }
    // The DEM height, read straight from the document (one cell, no copy).
    const std::optional<float> height = app_.read_document([col, row](const Document& document) {
        const Chunk* chunk = document.active_chunk();
        if (chunk == nullptr || chunk->elevations().empty()) {
            return std::optional<float>();
        }
        const Elevation& dem = chunk->elevation();
        if (dem.raster.empty() || !dem.raster.grid.contains_pixel(col, row)) {
            return std::optional<float>();
        }
        const float value = dem.raster.at(col, row);
        if (!std::isfinite(value) || value == dem.nodata) {
            return std::optional<float>();
        }
        return std::optional<float>(value);
    });
    if (height.has_value()) {
        return tr("Z %1").arg(static_cast<double>(*height), 0, 'f', 3);
    }
    // Otherwise the ortho's RGB at the cell, through the decoded tile.
    const QRgb rgba = displayed_cell(col, row);
    if (qAlpha(rgba) == 0) {
        return QString();
    }
    return tr("RGB %1 %2 %3").arg(qRed(rgba)).arg(qGreen(rgba)).arg(qBlue(rgba));
}

void OrthoView::fit_raster() {
    if (grid_.width <= 0 || grid_.height <= 0) {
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
    update_basemap_zoom();
    request_visible_tiles();
    Q_EMIT view_changed();
}

void OrthoView::set_zoom(double zoom, const QPointF& anchor) {
    if (grid_.width <= 0 || grid_.height <= 0) {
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
    shown_level_ = level_for_zoom();
    update_basemap_zoom();
    request_visible_tiles();
    viewport()->update();
    Q_EMIT view_changed();
}

void OrthoView::zoom_in() { set_zoom(zoom_ * 1.25); }

void OrthoView::zoom_out() { set_zoom(zoom_ / 1.25); }

void OrthoView::zoom_one_to_one() { set_zoom(1.0); }

int OrthoView::current_level() const { return shown_level_; }

QSize OrthoView::tile_grid(int level) const { return tile_cache_->tile_grid(level); }

TileState OrthoView::tile_state(int level, int tx, int ty) const {
    return tile_cache_->state(level, tx, ty);
}

QImage OrthoView::tile_pixmap(int level, int tx, int ty) {
    return tile_cache_->tile(level, tx, ty);
}

QRgb OrthoView::displayed_cell(int col, int row) {
    if (grid_.width <= 0 || grid_.height <= 0 || col < 0 || row < 0 || col >= grid_.width ||
        row >= grid_.height) {
        return qRgba(0, 0, 0, 0);
    }
    const int factor = tile_cache_->factor(shown_level_);
    const int tx = col / (kTileSize * factor);
    const int ty = row / (kTileSize * factor);
    const QImage tile = tile_cache_->tile(shown_level_, tx, ty);
    if (tile.isNull()) {
        return qRgba(0, 0, 0, 0);
    }
    const int local_x = col - tx * kTileSize * factor;
    const int local_y = row - ty * kTileSize * factor;
    const int px = local_x / factor;
    const int py = local_y / factor;
    if (px < 0 || py < 0 || px >= tile.width() || py >= tile.height()) {
        return qRgba(0, 0, 0, 0);
    }
    return tile.pixel(px, py);
}

bool OrthoView::wait_until_idle(int timeout_ms) { return tile_cache_->wait_until_idle(timeout_ms); }

bool OrthoView::is_idle() const { return tile_cache_->is_idle(); }

void OrthoView::request_all_tiles() { tile_cache_->request_all(shown_level_); }

int OrthoView::decoded_tiles() const { return tile_cache_->decoded_tiles(); }

void OrthoView::set_hillshade(bool enabled) {
    if (hillshade_ == enabled) {
        return;
    }
    hillshade_ = enabled;
    viewport()->update();
}

void OrthoView::set_error_handler(ErrorHandler handler) { error_handler_ = std::move(handler); }

// --- levels ---------------------------------------------------------------------------------

int OrthoView::level_for_zoom() const {
    const int levels = tile_cache_->level_count();
    if (levels <= 0) {
        return 0;
    }
    // The smallest level whose cell is at least one screen pixel: factor <= 1 / zoom.
    int level = 0;
    double factor = 1.0;
    while (level + 1 < levels && factor * 2.0 <= 1.0 / std::max(zoom_, 1e-9)) {
        factor *= 2.0;
        ++level;
    }
    return level;
}

void OrthoView::request_visible_tiles() {
    if (grid_.width <= 0 || grid_.height <= 0) {
        return;
    }
    const int level = shown_level_;
    const QSize grid = tile_cache_->tile_grid(level);
    if (grid.isEmpty()) {
        return;
    }
    const int factor = tile_cache_->factor(level);
    // The visible cell rectangle, in level cells, padded by one tile so a small pan does not
    // immediately need a new decode.
    const QRectF visible = mapToScene(viewport()->rect()).boundingRect();
    const double cell_per_level = static_cast<double>(factor);
    const int x0 = static_cast<int>(std::floor(visible.left() / cell_per_level)) - kTileSize;
    const int y0 = static_cast<int>(std::floor(visible.top() / cell_per_level)) - kTileSize;
    const int x1 = static_cast<int>(std::ceil(visible.right() / cell_per_level)) + kTileSize;
    const int y1 = static_cast<int>(std::ceil(visible.bottom() / cell_per_level)) + kTileSize;
    const int tx0 = std::max(0, x0 / kTileSize);
    const int ty0 = std::max(0, y0 / kTileSize);
    const int tx1 = std::min(grid.width() - 1, x1 / kTileSize);
    const int ty1 = std::min(grid.height() - 1, y1 / kTileSize);
    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            tile_cache_->request(level, tx, ty);
        }
    }
}

void OrthoView::rebuild_basemap_projection() {
    if (basemap_ == nullptr || !basemap_->enabled()) {
        basemap_projection_ = BasemapProjection();
        return;
    }
    // The chunk CRS is read under the document lock; a local frame leaves the projection invalid
    // and the view draws no basemap.
    const CRS crs = app_.read_document([](const Document& document) {
        const Chunk* chunk = document.active_chunk();
        return chunk == nullptr ? CRS{} : chunk->crs();
    });
    basemap_projection_ = BasemapProjection::make(grid_, crs, basemap_zoom_for_view());
}

int OrthoView::basemap_zoom_for_view() const {
    // Pick a zoom whose tiles are roughly one screen pixel per cell at the current zoom, clamped
    // to the provider's range.
    const BasemapProvider& provider = basemap_->provider();
    return std::clamp(static_cast<int>(std::lround(std::log2(std::max(zoom_, 1e-6)))) + 16,
                      provider.min_zoom, provider.max_zoom);
}

void OrthoView::update_basemap_zoom() {
    if (basemap_ == nullptr || !basemap_->enabled() || !basemap_projection_.valid()) {
        return;
    }
    // Only rebuild when the chosen tile zoom level actually changes, so a small zoom step does
    // not rebuild the projection on every wheel tick.
    if (basemap_zoom_for_view() == basemap_projection_.zoom()) {
        return;
    }
    rebuild_basemap_projection();
}

void OrthoView::set_basemap_source_factory(BasemapSourceFactory factory) {
    basemap_source_factory() = std::move(factory);
}

void OrthoView::set_basemap_enabled(bool enabled) {
    if (basemap_ == nullptr) {
        return;
    }
    if (enabled && basemap_->source() == nullptr) {
        // The first enable installs the source, so a disabled view never opened a socket. A test
        // installs a factory that returns a memory source, so no real network source and no real
        // cache directory are ever created.
        const BasemapSourceFactory& factory = basemap_source_factory();
        if (factory) {
            basemap_->set_source(factory());
        } else {
            QString cache_dir = QStandardPaths::writableLocation(QStandardPaths::CacheLocation);
            if (!cache_dir.isEmpty()) {
                cache_dir += QStringLiteral("/basemap");
            }
            basemap_->set_source(std::make_unique<BasemapNetworkSource>(cache_dir));
        }
    }
    basemap_->set_enabled(enabled);
    rebuild_basemap_projection();
    viewport()->update();
}

bool OrthoView::basemap_enabled() const { return basemap_ != nullptr && basemap_->enabled(); }

bool OrthoView::basemap_unavailable() const {
    return basemap_ != nullptr && basemap_->enabled() && basemap_->unavailable();
}

QString OrthoView::basemap_chip_text() const {
    if (!basemap_unavailable()) {
        return QString();
    }
    return tr("Basemap unavailable");
}

QRectF OrthoView::raster_rect() const {
    if (grid_.width <= 0 || grid_.height <= 0) {
        return QRectF(0, 0, 1, 1);
    }
    return QRectF(0, 0, grid_.width, grid_.height);
}

// --- painting -------------------------------------------------------------------------------

void OrthoView::drawBackground(QPainter* painter, const QRectF& rect) {
    painter->fillRect(rect, backgroundBrush());
    if (grid_.width <= 0 || grid_.height <= 0) {
        return;
    }
    // The basemap is the bottom layer: it shows through wherever the ortho is transparent.
    if (basemap_ != nullptr && basemap_->enabled()) {
        basemap_->draw(painter, basemap_projection_, rect);
    }
    paint_raster(painter, rect);
    // The attribution and the "unavailable" chip are painted last, in device coordinates, so the
    // DEM, the overview and the tiles never cover them.
    paint_basemap_overlay(painter);
}

void OrthoView::paint_basemap_overlay(QPainter* painter) {
    if (basemap_ == nullptr || !basemap_->enabled()) {
        return;
    }
    // The attribution and the "unavailable" chip sit in the viewport's top-left corner, in
    // viewport coordinates, so they stay put while the map pans.
    painter->save();
    painter->resetTransform();
    painter->setPen(QColor(230, 230, 230));
    const QString attribution = basemap_->provider().attribution;
    if (!attribution.isEmpty()) {
        painter->drawText(QPointF(8.0, 18.0), attribution);
    }
    const QString chip = basemap_chip_text();
    if (!chip.isEmpty()) {
        painter->setPen(QColor(255, 180, 120));
        painter->drawText(QPointF(8.0, 36.0), chip);
    }
    painter->restore();
}

void OrthoView::paint_raster(QPainter* painter, const QRectF& rect) {
    // The DEM is drawn next, so the ortho's transparent (nodata) cells show the height under
    // them.
    const QImage& dem = hillshade_ ? dem_hillshade_ : dem_image_;
    if (!dem.isNull()) {
        painter->setOpacity(1.0);
        painter->drawImage(raster_rect(), dem);
    }
    // The zoomed-out state is served from the bounded overview; a closer zoom from the tiles.
    const QSize level_size = tile_cache_->level_size(shown_level_);
    if (!overview_.isNull() && level_size.width() <= overview_.width() &&
        level_size.height() <= overview_.height()) {
        painter->setRenderHint(QPainter::SmoothPixmapTransform, true);
        painter->drawImage(raster_rect(), overview_);
        return;
    }
    const int level = shown_level_;
    const QSize grid = tile_cache_->tile_grid(level);
    if (grid.isEmpty()) {
        return;
    }
    const double cell_per_level = static_cast<double>(tile_cache_->factor(level));
    const int tx0 = std::max(0, static_cast<int>(std::floor(rect.left() / cell_per_level)) /
                                    kTileSize);
    const int ty0 = std::max(0, static_cast<int>(std::floor(rect.top() / cell_per_level)) /
                                    kTileSize);
    const int tx1 = std::min(grid.width() - 1,
                             static_cast<int>(std::ceil(rect.right() / cell_per_level)) /
                                 kTileSize);
    const int ty1 = std::min(grid.height() - 1,
                             static_cast<int>(std::ceil(rect.bottom() / cell_per_level)) /
                                 kTileSize);
    painter->setRenderHint(QPainter::SmoothPixmapTransform, linear_sampling());
    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            const QImage tile = tile_cache_->tile(level, tx, ty);
            const QRectF target(tx * kTileSize * cell_per_level,
                                ty * kTileSize * cell_per_level, kTileSize * cell_per_level,
                                kTileSize * cell_per_level);
            if (!tile.isNull()) {
                painter->drawImage(target, tile);
            }
        }
    }
}

// --- input ----------------------------------------------------------------------------------

void OrthoView::wheelEvent(QWheelEvent* event) {
    if (grid_.width <= 0 || grid_.height <= 0) {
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
    emit_readout(event->pos());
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

void OrthoView::keyPressEvent(QKeyEvent* event) {
    switch (event->key()) {
        case Qt::Key_F:
            fit_raster();
            event->accept();
            return;
        case Qt::Key_1:
            zoom_one_to_one();
            event->accept();
            return;
        case Qt::Key_Plus:
        case Qt::Key_Equal:
            zoom_in();
            event->accept();
            return;
        case Qt::Key_Minus:
            zoom_out();
            event->accept();
            return;
        default:
            break;
    }
    QGraphicsView::keyPressEvent(event);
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

void OrthoView::emit_readout(const QPoint& view_pos) {
    if (grid_.width <= 0 || grid_.height <= 0) {
        return;
    }
    const QPointF cell = mapToScene(view_pos);
    const QPointF world = world_at(cell);
    const QString pixel = pixel_readout(cell);
    QString text = tr("X %1  Y %2")
                       .arg(world.x(), 0, 'f', 3)
                       .arg(world.y(), 0, 'f', 3);
    if (!pixel.isEmpty()) {
        text += QStringLiteral("  ") + pixel;
    }
    Q_EMIT readout_changed(text);
}

void OrthoView::report(const QString& title, const QString& message) {
    QMessageBox::warning(this, title, message);
}

}  // namespace alphashape::gui
