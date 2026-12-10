#include "apps/gui/photo_view.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <QAction>
#include <QButtonGroup>
#include <QCheckBox>
#include <QColor>
#include <QComboBox>
#include <QContextMenuEvent>
#include <QFileInfo>
#include <QFont>
#include <QFontMetrics>
#include <QFormLayout>
#include <QFrame>
#include <QGraphicsEllipseItem>
#include <QGraphicsItem>
#include <QGraphicsPathItem>
#include <QGraphicsPixmapItem>
#include <QGraphicsRectItem>
#include <QGraphicsScene>
#include <QGraphicsSimpleTextItem>
#include <QImage>
#include <QKeyEvent>
#include <QLabel>
#include <QLineF>
#include <QMenu>
#include <QMessageBox>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPalette>
#include <QBrush>
#include <QPen>
#include <QPoint>
#include <QPolygonF>
#include <QPixmap>
#include <QRectF>
#include <QResizeEvent>
#include <QScrollBar>
#include <QSignalBlocker>
#include <QSlider>
#include <QSpinBox>
#include <QStyleOptionGraphicsItem>
#include <QToolButton>
#include <QTransform>
#include <QVBoxLayout>
#include <QWheelEvent>

#include "apps/gui/app.hpp"
#include "apps/gui/job_manager.hpp"
#include "apps/gui/theme/theme.hpp"
#include "apps/gui/views2d/tile_cache.hpp"
#include "base/platform/env.hpp"
#include "common/algorithm/markers/project_markers.hpp"
#include "common/commands/mask_commands.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/io/camera_image.hpp"
#include "image/image.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape::gui {

namespace {

/// Longest side of the overview image kept in memory. A 24 MP frame is drawn from the tile
/// cache at full resolution; the overview serves only the zoomed-out state.
constexpr int kMaxDisplaySide = TileCache::kOverviewMax;

/// Display pixmaps kept for recently opened cameras. Four covers the usual back-and-forth
/// between a handful of photos without holding a large frame for every camera in the chunk.
constexpr std::size_t kMaxCachedImages = 4;

/// Zoom limits, in view pixels per scene pixel. The lower bound is relative to the fit scale
/// (a frame may be zoomed out to an eighth of "fit"); the upper bound is 32x pixel.
constexpr double kMaxZoom = 32.0;
constexpr double kMinZoomFactorOfFit = 1.0 / 8.0;

/// Flag colours. Placed (a measured pixel) is green; predicted (projected from the marker's
/// estimated position) is a muted blue, so a hint never reads as a measurement.
QColor placed_colour() { return QColor(64, 200, 96); }
QColor predicted_colour() { return QColor(110, 150, 230); }

/// A camera meta value as a number, or `fallback` when it is absent or not a number.
double meta_number(const Camera& camera, const char* key, double fallback) {
    const std::string* value = camera.meta.find(key);
    if (value == nullptr) {
        return fallback;
    }
    bool ok = false;
    const double parsed = QString::fromStdString(*value).toDouble(&ok);
    return ok && std::isfinite(parsed) ? parsed : fallback;
}

constexpr const char* kMetaBrightness = "display/brightness";
constexpr const char* kMetaContrast = "display/contrast";

/// Shown value of an 8-bit sample under the display curve: clamp((p - 0.5) * contrast + 0.5 +
/// brightness / 255), with p = value / 255.
int adjust_sample(int value, double brightness, double contrast) {
    const double p = static_cast<double>(value) / 255.0;
    const double shown = std::clamp((p - 0.5) * contrast + 0.5 + brightness / 255.0, 0.0, 1.0);
    return static_cast<int>(std::lround(shown * 255.0));
}

/// An empty image for live_wire_path() before the photo is decoded (it then draws a straight
/// line). A function-local static, so no 60 MB copy is made to pass "nothing".
const Image& empty_image() {
    static const Image image;
    return image;
}

/// The flag's own font, in device pixels (the item ignores the view transform).
QFont flag_font() {
    QFont font;
    font.setPixelSize(11);
    font.setBold(true);
    return font;
}

}  // namespace

/// One marker drawn over the image: a pole with a pennant and the marker's label.
///
/// The item ignores the view transform, so the flag keeps a constant on-screen size however far
/// the image is zoomed; its position is still a full-resolution pixel in scene coordinates.
class MarkerFlagItem : public QGraphicsItem {
public:
    MarkerFlagItem(std::int32_t marker_id, QString label, bool placed)
        : marker_id_(marker_id), label_(std::move(label)), placed_(placed) {
        setFlag(QGraphicsItem::ItemIgnoresTransformations, true);
        setAcceptedMouseButtons(Qt::NoButton);  // the view drives the drag
        setZValue(10.0);
        const QFontMetrics metrics(flag_font());
        bounds_ = QRectF(-4.0, -22.0,
                         20.0 + static_cast<double>(metrics.horizontalAdvance(label_)), 28.0);
    }

    std::int32_t marker_id() const { return marker_id_; }

    QRectF boundingRect() const override { return bounds_; }

    void paint(QPainter* painter, const QStyleOptionGraphicsItem*, QWidget*) override {
        painter->save();
        painter->setRenderHint(QPainter::Antialiasing, true);
        const QColor colour = placed_ ? placed_colour() : predicted_colour();
        painter->setPen(QPen(colour, 1.6));
        painter->setBrush(colour);

        // Pole, pennant, and the exact pixel the flag anchors at.
        painter->drawLine(QPointF(0.0, 0.0), QPointF(0.0, -16.0));
        QPolygonF pennant;
        pennant << QPointF(0.0, -16.0) << QPointF(12.0, -12.0) << QPointF(0.0, -8.0);
        painter->drawPolygon(pennant);
        painter->drawEllipse(QPointF(0.0, 0.0), 2.6, 2.6);

        painter->setFont(flag_font());
        painter->drawText(QPointF(15.0, -8.0), label_);
        painter->restore();
    }

private:
    std::int32_t marker_id_ = -1;
    QString label_;
    bool placed_ = false;
    QRectF bounds_;
};

PhotoView::PhotoView(GuiApp& app, QWidget* parent) : QGraphicsView(parent), app_(app) {
    setObjectName(QStringLiteral("photo.view"));
    error_handler_ = [this](const QString& title, const QString& message) {
        QMessageBox::warning(this, title, message);
    };

    scene_ = new QGraphicsScene(this);
    setScene(scene_);
    tile_cache_ = new TileCache(this);
    connect(tile_cache_, &TileCache::tile_ready, this, [this]() { viewport()->update(); });
    setRenderHint(QPainter::Antialiasing, true);
    setRenderHint(QPainter::SmoothPixmapTransform, true);
    setDragMode(QGraphicsView::NoDrag);
    setTransformationAnchor(QGraphicsView::AnchorUnderMouse);
    setResizeAnchor(QGraphicsView::AnchorViewCenter);
    setAlignment(Qt::AlignCenter);
    setFocusPolicy(Qt::StrongFocus);
    update_background();
    // The brush cursor follows the pointer without a button held.
    viewport()->setMouseTracking(true);
    build_tools_panel();

    connect(&app_, &GuiApp::undo_changed, this, &PhotoView::refresh);
    connect(&app_, &GuiApp::document_replaced, this, [this]() { reset_view(); });
    // A different active chunk means a different frame for the same camera id, so the image is
    // reloaded, not just the flags. While a job runs the document is off limits; the reload
    // happens when the manager goes idle (busy_changed(false) below).
    connect(&app_, &GuiApp::active_chunk_changed, this, [this](qint32) {
        if (app_.jobs().busy()) {
            return;
        }
        if (camera_id_ >= 0) {
            set_camera(camera_id_);
        }
    });
    connect(&app_.jobs(), &JobManager::busy_changed, this, [this](bool busy) {
        if (busy) {
            return;
        }
        // A finished job may have changed the frame itself (a calibration, a film transform),
        // so the image is reloaded rather than only the flags. This must not be gated on a
        // "stale" flag: GuiApp::task_changed_document() emits undo_changed after the queue is
        // popped, so refresh() already ran with busy() == false and rebuilt the flags. The image
        // cache makes the reload cheap when the frame is unchanged (a cache hit, no decode).
        if (camera_id_ >= 0) {
            set_camera(camera_id_);
        } else {
            refresh();
        }
    });
    connect(&app_.theme(), &Theme::changed, this, [this](ThemeMode) { update_background(); });
    reset_view();
}

PhotoView::~PhotoView() = default;

void PhotoView::set_error_handler(ErrorHandler handler) {
    error_handler_ = std::move(handler);
}

void PhotoView::report(const QString& title, const QString& message) {
    if (error_handler_) {
        error_handler_(title, message);
    }
}

std::int32_t PhotoView::active_chunk_id() const {
    return app_.read_document([](const Document& document) {
        const Chunk* chunk = document.active_chunk();
        return chunk == nullptr ? -1 : chunk->id();
    });
}

QPointF PhotoView::scene_to_pixel(const QPointF& scene) const { return scene; }

QPointF PhotoView::pixel_to_scene(const QPointF& pixel) const { return pixel; }

bool PhotoView::has_image() const { return image_item_ != nullptr; }

int PhotoView::marker_items_count() const {
    int count = 0;
    for (QGraphicsItem* item : scene_->items()) {
        if (dynamic_cast<MarkerFlagItem*>(item) != nullptr) {
            ++count;
        }
    }
    return count;
}

std::vector<std::pair<std::int32_t, QPointF>> PhotoView::marker_flag_positions() const {
    std::vector<std::pair<std::int32_t, QPointF>> positions;
    for (QGraphicsItem* item : scene_->items()) {
        auto* flag = dynamic_cast<MarkerFlagItem*>(item);
        if (flag != nullptr) {
            positions.emplace_back(flag->marker_id(), flag->scenePos());
        }
    }
    return positions;
}

void PhotoView::update_background() {
    // The image is the subject, so the surround follows the theme's window colour rather than
    // the viewport's canvas choice: a light theme gets a light surround.
    const QPalette palette = app_.theme().palette_for(app_.theme().mode());
    setBackgroundBrush(palette.color(QPalette::Window));
}

void PhotoView::show_message(const QString& text) {
    if (message_item_ == nullptr) {
        message_item_ = scene_->addSimpleText(text);
        message_item_->setBrush(QColor(200, 200, 200));
        QFont font = message_item_->font();
        font.setPixelSize(14);
        message_item_->setFont(font);
    } else {
        message_item_->setText(text);
    }
    message_item_->setPos(12.0, 12.0);
    scene_->setSceneRect(0.0, 0.0, 640.0, 480.0);
}

void PhotoView::clear_marker_items() {
    for (QGraphicsItem* item : scene_->items()) {
        if (dynamic_cast<MarkerFlagItem*>(item) != nullptr) {
            scene_->removeItem(item);
            delete item;
        }
    }
    drag_item_ = nullptr;
}

std::optional<PhotoView::ImageKey> PhotoView::image_key(const Document& document,
                                                        const Chunk& chunk,
                                                        const Camera& camera) {
    const Frame* linked = nullptr;
    for (const std::shared_ptr<Frame>& frame : chunk.frames()) {
        if (frame != nullptr && frame->camera_id() == camera.id) {
            linked = frame.get();
            break;
        }
    }
    if (linked == nullptr) {
        return std::nullopt;
    }
    ImageKey key;
    key.camera_id = camera.id;
    key.chunk_id = chunk.id();
    // The engine's paths are UTF-8; path_to_utf8 keeps a non-ASCII frame path intact on Windows.
    key.path = QString::fromStdString(
        platform::path_to_utf8(resolve_frame_path(document, linked->path())));
    key.width = linked->width();
    key.height = linked->height();
    // The file's modification time catches a frame replaced on disk under the same path.
    const QFileInfo info(key.path);
    key.mtime = info.exists() ? info.lastModified().toMSecsSinceEpoch() : -1;
    // A scanned frame is resampled through the film transform and the sensor's film geometry,
    // so a calibration that rewrites either must invalidate the cached picture. A broken master
    // link is not this function's to report: the decode below raises it with the camera's name.
    try {
        if (const Sensor* sensor = find_effective_sensor(chunk, camera)) {
            key.film_enabled = sensor->film.enabled;
            key.film_resolution = sensor->film.resolution_mm_per_px;
            key.film_size_x = sensor->film.film_size_mm.x();
            key.film_size_y = sensor->film.film_size_mm.y();
        }
    } catch (const std::exception&) {
        // Leave the film fields at their defaults; the decode reports the real problem.
    }
    if (camera.film_transform.has_value()) {
        key.has_film_transform = true;
        const Eigen::Matrix3d& film = *camera.film_transform;
        for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
                key.film_transform[static_cast<std::size_t>(row * 3 + column)] =
                    film(row, column);
            }
        }
    }
    return key;
}

const PhotoView::CachedImage* PhotoView::cached_image(const ImageKey& key) {
    for (std::size_t i = 0; i < image_cache_.size(); ++i) {
        if (image_cache_[i].key == key) {
            // Move the hit to the front: the vector is the LRU order.
            if (i != 0) {
                CachedImage hit = std::move(image_cache_[i]);
                image_cache_.erase(image_cache_.begin() + static_cast<std::ptrdiff_t>(i));
                image_cache_.insert(image_cache_.begin(), std::move(hit));
            }
            return &image_cache_.front();
        }
    }
    return nullptr;
}

void PhotoView::store_image(ImageKey key, QPixmap pixmap, QSizeF full_size) {
    for (std::size_t i = 0; i < image_cache_.size(); ++i) {
        if (image_cache_[i].key == key) {
            image_cache_.erase(image_cache_.begin() + static_cast<std::ptrdiff_t>(i));
            break;
        }
    }
    image_cache_.insert(image_cache_.begin(),
                        CachedImage{std::move(key), std::move(pixmap), full_size});
    while (image_cache_.size() > kMaxCachedImages) {
        image_cache_.pop_back();
    }
}

bool PhotoView::load_image() {
    if (mask_item_ != nullptr) {
        scene_->removeItem(mask_item_);
        delete mask_item_;
        mask_item_ = nullptr;
    }
    overlay_key_ = {-1, -1, -1, -1};
    source_image_.reset();
    if (image_item_ != nullptr) {
        scene_->removeItem(image_item_);
        delete image_item_;
        image_item_ = nullptr;
    }
    if (message_item_ != nullptr) {
        scene_->removeItem(message_item_);
        delete message_item_;
        message_item_ = nullptr;
    }
    image_size_ = QSizeF();
    overview_ = QImage();
    tile_cache_->clear();

    if (camera_id_ < 0) {
        show_message(tr("No photo selected"));
        sync_tools_panel();
        return false;
    }
    QSizeF full_size;
    QString failure;
    const bool loaded = app_.read_document([&](const Document& document) {
        const Chunk* chunk = document.active_chunk();
        if (chunk == nullptr) {
            failure = tr("No chunk is active");
            return false;
        }
        const Camera* camera = nullptr;
        for (const Camera& candidate : chunk->cameras()) {
            if (candidate.id == camera_id_) {
                camera = &candidate;
                break;
            }
        }
        if (camera == nullptr) {
            failure = tr("The active chunk has no camera %1").arg(camera_id_);
            return false;
        }
        brightness_ = std::clamp(meta_number(*camera, kMetaBrightness, 0.0), -255.0, 255.0);
        contrast_ = std::clamp(meta_number(*camera, kMetaContrast, 1.0), 0.0, 4.0);
        // A cache hit skips the decode entirely: re-opening a photo, or refreshing its markers,
        // does not touch the disk. The hit is the bounded overview; the tiles are cut from the
        // frame on demand.
        const std::optional<ImageKey> key = image_key(document, *chunk, *camera);
        if (key.has_value()) {
            if (const CachedImage* hit = cached_image(*key)) {
                overview_ = hit->pixmap.toImage();
                full_size = hit->full_size;
                return true;
            }
        }
        try {
            const Image decoded = load_camera_image(document, *chunk, *camera);
            if (decoded.empty()) {
                failure = tr("The photo is empty");
                return false;
            }
            const int width = decoded.width();
            const int height = decoded.height();
            const int channels = decoded.channels();
            if (width <= 0 || height <= 0 || (channels != 1 && channels != 3)) {
                failure = tr("The photo has an unsupported pixel layout");
                return false;
            }
            const QImage::Format format =
                channels == 1 ? QImage::Format_Grayscale8 : QImage::Format_RGB888;
            // QImage does not own the bytes: copy() detaches them before `decoded` dies.
            const QImage framed(decoded.data(), width, height, width * channels, format);
            full_size = QSizeF(static_cast<double>(width), static_cast<double>(height));
            const QImage scaled =
                (width > kMaxDisplaySide || height > kMaxDisplaySide)
                    ? framed.scaled(kMaxDisplaySide, kMaxDisplaySide, Qt::KeepAspectRatio,
                                    Qt::SmoothTransformation)
                          .copy()
                    : framed.copy();
            overview_ = scaled;
            ++image_loads_;
            if (key.has_value()) {
                store_image(*key, QPixmap::fromImage(scaled), full_size);
            }
            return true;
        } catch (const std::exception& error) {
            failure = QString::fromUtf8(error.what());
            return false;
        }
    });

    if (!loaded || overview_.isNull()) {
        show_message(failure.isEmpty() ? tr("The photo could not be loaded") : failure);
        sync_tools_panel();
        return false;
    }

    image_size_ = full_size;
    // The overview is drawn as-is, so the display curve is applied to it here (the tiles apply
    // it as they are cut). The cache keeps the frame as decoded.
    if (std::abs(brightness_) > 1e-9 || std::abs(contrast_ - 1.0) > 1e-9) {
        overview_ = overview_.convertToFormat(QImage::Format_RGB32);
        for (int y = 0; y < overview_.height(); ++y) {
            auto* row = reinterpret_cast<QRgb*>(overview_.scanLine(y));
            for (int x = 0; x < overview_.width(); ++x) {
                const QRgb pixel = row[x];
                row[x] = qRgb(adjust_sample(qRed(pixel), brightness_, contrast_),
                              adjust_sample(qGreen(pixel), brightness_, contrast_),
                              adjust_sample(qBlue(pixel), brightness_, contrast_));
            }
        }
    }
    // The picture is drawn by drawBackground() from the tile cache; the scene holds a
    // transparent rectangle so fitInView() and the marker flags have a frame to sit in.
    image_item_ = scene_->addRect(QRectF(0.0, 0.0, image_size_.width(), image_size_.height()),
                                  QPen(Qt::NoPen), QBrush(Qt::NoBrush));
    image_item_->setZValue(0.0);
    image_item_->setAcceptedMouseButtons(Qt::NoButton);
    scene_->setSceneRect(0.0, 0.0, image_size_.width(), image_size_.height());
    install_tile_source();
    request_visible_tiles();
    sync_tools_panel();
    return true;
}

void PhotoView::install_tile_source() {
    const std::int32_t chunk_id = active_chunk_id();
    if (chunk_id < 0 || camera_id_ < 0 || image_size_.isEmpty()) {
        tile_cache_->clear();
        return;
    }
    TileCache::Spec spec;
    spec.grid.width = static_cast<int>(std::lround(image_size_.width()));
    spec.grid.height = static_cast<int>(std::lround(image_size_.height()));
    spec.grid.pixel_size_x = 1.0;
    spec.grid.pixel_size_y = 1.0;
    spec.channels = 3;
    // Everything the worker needs is captured by value: it must not read a GUI member.
    const std::int32_t camera_id = camera_id_;
    const double brightness = brightness_;
    const double contrast = contrast_;
    GuiApp* app = &app_;
    tile_cache_->set_source(
        spec,
        [app, chunk_id, camera_id, brightness, contrast](int level, int tx, int ty) {
            return cut_frame_tile(*app, chunk_id, camera_id, brightness, contrast, level, tx,
                                   ty);
        },
        overview_);
}

QImage PhotoView::cut_frame_tile(const GuiApp& app, std::int32_t chunk_id,
                                  std::int32_t camera_id, double brightness, double contrast,
                                  int level, int tx, int ty) {
    return app.read_document(
        [chunk_id, camera_id, level, tx, ty, brightness, contrast](const Document& document) {
            const Chunk* chunk = document.workspace().find_chunk(chunk_id);
            if (chunk == nullptr) {
                return QImage();
            }
            const Camera* camera = nullptr;
            for (const Camera& candidate : chunk->cameras()) {
                if (candidate.id == camera_id) {
                    camera = &candidate;
                    break;
                }
            }
            if (camera == nullptr) {
                return QImage();
            }
            Image decoded;
            try {
                decoded = load_camera_image(document, *chunk, *camera);
            } catch (const std::exception&) {
                return QImage();
            }
            if (decoded.empty()) {
                return QImage();
            }
            const int width = decoded.width();
            const int height = decoded.height();
            const int channels = decoded.channels();
            if (width <= 0 || height <= 0 || (channels != 1 && channels != 3)) {
                return QImage();
            }
            const int factor = 1 << std::min(level, 30);
            const int level_width = std::max(1, width / factor);
            const int level_height = std::max(1, height / factor);
            const int x0 = tx * TileCache::kTileSize;
            const int y0 = ty * TileCache::kTileSize;
            const int w = std::min(TileCache::kTileSize, level_width - x0);
            const int h = std::min(TileCache::kTileSize, level_height - y0);
            if (w <= 0 || h <= 0) {
                return QImage();
            }
            QImage image(w, h, QImage::Format_RGB32);
            for (int py = 0; py < h; ++py) {
                QRgb* line = reinterpret_cast<QRgb*>(image.scanLine(py));
                for (int px = 0; px < w; ++px) {
                    const int cx = std::min(width - 1, (x0 + px) * factor);
                    const int cy = std::min(height - 1, (y0 + py) * factor);
                    const int r = decoded.at(cx, cy, 0);
                    const int g = channels > 1 ? decoded.at(cx, cy, 1) : r;
                    const int b = channels > 2 ? decoded.at(cx, cy, 2) : r;
                    line[px] = qRgb(adjust_sample(r, brightness, contrast),
                                    adjust_sample(g, brightness, contrast),
                                    adjust_sample(b, brightness, contrast));
                }
            }
            return image;
        });
}

int PhotoView::level_for_zoom() const {
    const int levels = tile_cache_->level_count();
    if (levels <= 0) {
        return 0;
    }
    const double zoom = transform().m11();
    int level = 0;
    double factor = 1.0;
    while (level + 1 < levels && factor * 2.0 <= 1.0 / std::max(zoom, 1e-9)) {
        factor *= 2.0;
        ++level;
    }
    return level;
}

int PhotoView::current_level() const { return level_for_zoom(); }

TileState PhotoView::tile_state(int level, int tx, int ty) const {
    return tile_cache_->state(level, tx, ty);
}

QImage PhotoView::tile_pixmap(int level, int tx, int ty) {
    return tile_cache_->tile(level, tx, ty);
}

bool PhotoView::wait_until_idle(int timeout_ms) {
    return tile_cache_->wait_until_idle(timeout_ms);
}

void PhotoView::request_all_tiles() { tile_cache_->request_all(level_for_zoom()); }

void PhotoView::request_visible_tiles() {
    if (image_size_.isEmpty()) {
        return;
    }
    const int level = level_for_zoom();
    const QSize grid = tile_cache_->tile_grid(level);
    if (grid.isEmpty()) {
        return;
    }
    const int factor = tile_cache_->factor(level);
    const QRectF visible = mapToScene(viewport()->rect()).boundingRect();
    const double cell_per_level = static_cast<double>(factor);
    const int x0 = static_cast<int>(std::floor(visible.left() / cell_per_level)) -
                   TileCache::kTileSize;
    const int y0 = static_cast<int>(std::floor(visible.top() / cell_per_level)) -
                   TileCache::kTileSize;
    const int x1 = static_cast<int>(std::ceil(visible.right() / cell_per_level)) +
                   TileCache::kTileSize;
    const int y1 = static_cast<int>(std::ceil(visible.bottom() / cell_per_level)) +
                   TileCache::kTileSize;
    const int tx0 = std::max(0, x0 / TileCache::kTileSize);
    const int ty0 = std::max(0, y0 / TileCache::kTileSize);
    const int tx1 = std::min(grid.width() - 1, x1 / TileCache::kTileSize);
    const int ty1 = std::min(grid.height() - 1, y1 / TileCache::kTileSize);
    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            tile_cache_->request(level, tx, ty);
        }
    }
}

QRectF PhotoView::frame_rect() const {
    if (image_size_.isEmpty()) {
        return QRectF(0, 0, 1, 1);
    }
    return QRectF(0.0, 0.0, image_size_.width(), image_size_.height());
}

QTransform PhotoView::rotation_transform() const {
    if (rotation_ == 0 || image_size_.isEmpty()) {
        return QTransform();
    }
    const QPointF centre(image_size_.width() / 2.0, image_size_.height() / 2.0);
    QTransform transform;
    transform.translate(centre.x(), centre.y());
    transform.rotate(static_cast<double>(rotation_));
    transform.translate(-centre.x(), -centre.y());
    return transform;
}

void PhotoView::set_display_rotation(int degrees) {
    // Snap to the nearest quarter turn.
    int snapped = ((degrees % 360) + 360) % 360;
    snapped = ((snapped + 45) / 90) * 90 % 360;
    if (snapped == rotation_) {
        return;
    }
    rotation_ = snapped;
    // The overlay and the flags are drawn in the rotated frame, so both are rebuilt.
    refresh();
    viewport()->update();
    if (fit_mode_) {
        fit_image();
    }
}

void PhotoView::drawBackground(QPainter* painter, const QRectF& rect) {
    painter->fillRect(rect, backgroundBrush());
    if (image_size_.isEmpty() || tile_cache_->empty()) {
        return;
    }
    painter->save();
    painter->setTransform(rotation_transform(), true);
    const int level = level_for_zoom();
    const QSize level_size = tile_cache_->level_size(level);
    // The zoomed-out state is served from the bounded overview; a closer zoom from the tiles.
    if (!overview_.isNull() && level_size.width() <= overview_.width() &&
        level_size.height() <= overview_.height()) {
        painter->setRenderHint(QPainter::SmoothPixmapTransform, true);
        painter->drawImage(frame_rect(), overview_);
        painter->restore();
        return;
    }
    const QSize grid = tile_cache_->tile_grid(level);
    if (grid.isEmpty()) {
        painter->restore();
        return;
    }
    const double cell_per_level = static_cast<double>(tile_cache_->factor(level));
    const int tx0 = std::max(0, static_cast<int>(std::floor(rect.left() / cell_per_level)) /
                                    TileCache::kTileSize);
    const int ty0 = std::max(0, static_cast<int>(std::floor(rect.top() / cell_per_level)) /
                                    TileCache::kTileSize);
    const int tx1 = std::min(grid.width() - 1,
                             static_cast<int>(std::ceil(rect.right() / cell_per_level)) /
                                 TileCache::kTileSize);
    const int ty1 = std::min(grid.height() - 1,
                             static_cast<int>(std::ceil(rect.bottom() / cell_per_level)) /
                                 TileCache::kTileSize);
    painter->setRenderHint(QPainter::SmoothPixmapTransform, transform().m11() < 1.0);
    for (int ty = ty0; ty <= ty1; ++ty) {
        for (int tx = tx0; tx <= tx1; ++tx) {
            const QImage tile = tile_cache_->tile(level, tx, ty);
            if (tile.isNull()) {
                continue;
            }
            const QRectF target(tx * TileCache::kTileSize * cell_per_level,
                                ty * TileCache::kTileSize * cell_per_level,
                                TileCache::kTileSize * cell_per_level,
                                TileCache::kTileSize * cell_per_level);
            painter->drawImage(target, tile);
        }
    }
    painter->restore();
}

bool PhotoView::set_camera(std::int32_t camera_id) {
    if (app_.jobs().busy()) {
        return false;
    }
    const bool exists = app_.read_document([camera_id](const Document& document) {
        const Chunk* chunk = document.active_chunk();
        if (chunk == nullptr) {
            return false;
        }
        for (const Camera& camera : chunk->cameras()) {
            if (camera.id == camera_id) {
                return true;
            }
        }
        return false;
    });
    // Re-opening the same camera (a finished job, a chunk switch) keeps the user's zoom; a
    // different camera starts framed.
    const bool same_camera = camera_id_ == camera_id && image_item_ != nullptr;
    camera_id_ = camera_id;
    if (!same_camera) {
        fit_mode_ = true;
    }
    clear_marker_items();
    if (!same_camera) {
        cancel_pending_shape();
    }
    const bool loaded = load_image();
    refresh();
    if (loaded && !same_camera) {
        fit_image();
    }
    // True when the camera exists: the view is showing it, even if its image could not be
    // decoded (the message in the scene says why).
    return exists;
}

void PhotoView::reset_view() {
    camera_id_ = -1;
    fit_mode_ = true;
    rotation_ = 0;
    // A replaced document may reuse a chunk id and a frame path for different pixels, so the
    // cache is dropped rather than trusted across the swap.
    image_cache_.clear();
    clear_marker_items();
    cancel_pending_shape();
    load_image();
}

void PhotoView::fit_image() {
    if (image_item_ == nullptr) {
        return;
    }
    // Before the first layout pass the viewport has no size; fitting then would compute a
    // degenerate scale. The resize handler refits once there is room.
    if (viewport()->width() <= 0 || viewport()->height() <= 0) {
        fit_mode_ = true;
        return;
    }
    fitInView(image_item_, Qt::KeepAspectRatio);
    fit_mode_ = true;
    // A quarter turn swaps the frame's width and height, so the fit is recomputed for the
    // rotated rectangle.
    if (rotation_ == 90 || rotation_ == 270) {
        const double current = transform().m11();
        if (current > 0.0) {
            const double sx = static_cast<double>(viewport()->width()) / image_size_.height();
            const double sy = static_cast<double>(viewport()->height()) / image_size_.width();
            const double target = std::min(sx, sy);
            scale(target / current, target / current);
        }
    }
    request_visible_tiles();
}

void PhotoView::set_zoom_one_to_one() {
    if (image_item_ == nullptr) {
        return;
    }
    const double current = transform().m11();
    if (current <= 0.0) {
        return;
    }
    scale(1.0 / current, 1.0 / current);
    fit_mode_ = false;
    request_visible_tiles();
}

void PhotoView::zoom_in() {
    if (image_item_ == nullptr) {
        return;
    }
    scale(1.25, 1.25);
    fit_mode_ = false;
    request_visible_tiles();
}

void PhotoView::zoom_out() {
    if (image_item_ == nullptr) {
        return;
    }
    scale(0.8, 0.8);
    fit_mode_ = false;
    request_visible_tiles();
}

void PhotoView::refresh() {
    if (app_.jobs().busy()) {
        // The document belongs to the worker; busy_changed(false) rebuilds the flags.
        return;
    }
    clear_marker_items();
    update_mask_overlay();
    if (image_item_ == nullptr || camera_id_ < 0) {
        return;
    }
    struct Flag {
        std::int32_t marker_id = -1;
        QString label;
        QPointF pixel;
        bool placed = false;
    };
    std::vector<Flag> flags;
    app_.read_document([&](const Document& document) {
        const Chunk* chunk = document.active_chunk();
        if (chunk == nullptr) {
            return;
        }
        const Camera* camera = nullptr;
        for (const Camera& candidate : chunk->cameras()) {
            if (candidate.id == camera_id_) {
                camera = &candidate;
                break;
            }
        }
        if (camera == nullptr) {
            return;
        }
        // The calibration a predicted flag is projected through. A chunk built without sensors
        // (a digital-only test, an imported block) has none, so only measured flags are drawn.
        std::optional<Calibration> calibration;
        try {
            if (const Sensor* sensor = find_effective_sensor(*chunk, *camera)) {
                calibration = sensor_pipeline_calibration(*sensor);
            }
        } catch (const std::exception&) {
            calibration.reset();
        }

        // A marker with no estimated position but a surveyed reference can still be predicted
        // once the chunk is georeferenced: its reference is carried into the local frame and
        // projected. Computed once for the whole list (the geodetic conversion reads it whole),
        // and only when some marker actually needs it.
        std::vector<std::optional<Eigen::Vector3d>> reference_locals;
        if (calibration.has_value()) {
            bool any_without_position = false;
            for (const Marker& marker : chunk->markers()) {
                if (!marker.position.has_value()) {
                    any_without_position = true;
                    break;
                }
            }
            if (any_without_position) {
                reference_locals = marker_locals_from_references(*chunk);
            }
        }

        for (std::size_t marker_index = 0; marker_index < chunk->markers().size();
             ++marker_index) {
            const Marker& marker = chunk->markers()[marker_index];
            Flag flag;
            flag.marker_id = marker.id;
            flag.label = QString::fromStdString(marker.label);
            bool found = false;
            for (const MarkerProjection& projection : marker.projections) {
                if (projection.camera_id == camera_id_) {
                    flag.pixel = QPointF(projection.pixel.x(), projection.pixel.y());
                    flag.placed = true;
                    found = true;
                    break;
                }
            }
            if (!found) {
                if (!calibration.has_value()) {
                    continue;
                }
                // The estimated position is the better estimate and is used whenever it exists;
                // only a marker without one (an imported control point, before it is adjusted)
                // falls back to its surveyed reference.
                std::optional<Eigen::Vector2d> predicted;
                if (marker.position.has_value()) {
                    predicted = project_marker(marker, *camera, *calibration,
                                               /*clip_to_image=*/false);
                } else if (marker_index < reference_locals.size() &&
                           reference_locals[marker_index].has_value()) {
                    predicted = project_marker(*reference_locals[marker_index], *camera,
                                               *calibration, /*clip_to_image=*/false);
                }
                if (!predicted.has_value()) {
                    continue;
                }
                flag.pixel = QPointF(predicted->x(), predicted->y());
                flag.placed = false;
            }
            flags.push_back(std::move(flag));
        }
    });

    for (const Flag& flag : flags) {
        auto* item = new MarkerFlagItem(flag.marker_id, flag.label, flag.placed);
        // The stored pixel is unrotated; the display rotation carries the flag onto the screen.
        item->setPos(rotation_transform().map(flag.pixel));
        scene_->addItem(item);
    }
}

QPointF PhotoView::clamp_to_image(const QPointF& pixel) const {
    if (image_size_.isEmpty()) {
        return pixel;
    }
    return QPointF(std::clamp(pixel.x(), 0.0, image_size_.width()),
                   std::clamp(pixel.y(), 0.0, image_size_.height()));
}

std::string PhotoView::free_marker_label(std::int32_t chunk_id) const {
    return app_.read_document([chunk_id](const Document& document) {
        const Chunk* chunk = document.workspace().find_chunk(chunk_id);
        if (chunk == nullptr) {
            return std::string("point 1");
        }
        for (std::int32_t n = 1;; ++n) {
            const std::string candidate = "point " + std::to_string(n);
            bool taken = false;
            for (const Marker& marker : chunk->markers()) {
                if (marker.label == candidate) {
                    taken = true;
                    break;
                }
            }
            if (!taken) {
                return candidate;
            }
        }
    });
}

bool PhotoView::is_last_projection(std::int32_t chunk_id, std::int32_t marker_id) const {
    return app_.read_document([chunk_id, marker_id](const Document& document) {
        const Chunk* chunk = document.workspace().find_chunk(chunk_id);
        if (chunk == nullptr) {
            return false;
        }
        for (const Marker& marker : chunk->markers()) {
            if (marker.id != marker_id) {
                continue;
            }
            // A marker that carries a reference is a control point: dropping its last
            // projection must not throw the coordinate away with it.
            return marker.projections.size() <= 1U && !marker.reference.has_value();
        }
        return false;
    });
}

std::vector<std::pair<std::int32_t, QString>> PhotoView::unplaced_markers() const {
    std::vector<std::pair<std::int32_t, QString>> result;
    if (camera_id_ < 0) {
        return result;
    }
    app_.read_document([&](const Document& document) {
        const Chunk* chunk = document.active_chunk();
        if (chunk == nullptr) {
            return;
        }
        for (const Marker& marker : chunk->markers()) {
            bool placed_here = false;
            for (const MarkerProjection& projection : marker.projections) {
                if (projection.camera_id == camera_id_) {
                    placed_here = true;
                    break;
                }
            }
            if (!placed_here) {
                result.emplace_back(marker.id, QString::fromStdString(marker.label));
            }
        }
    });
    return result;
}

// --- Edits ---------------------------------------------------------------------------------

bool PhotoView::add_marker_at(const QPointF& pixel) {
    if (app_.jobs().busy() || camera_id_ < 0) {
        return false;
    }
    const std::int32_t chunk_id = active_chunk_id();
    if (chunk_id < 0) {
        return false;
    }
    const QPointF target = clamp_to_image(pixel);
    try {
        // The label variant creates the marker and its first projection in one command, so a
        // single undo removes both.
        app_.execute(make_add_marker_with_projection_command(
            chunk_id, free_marker_label(chunk_id), camera_id_,
            Eigen::Vector2d(target.x(), target.y()), /*pinned=*/true));
        return true;
    } catch (const std::exception& error) {
        report(tr("Add marker"), QString::fromUtf8(error.what()));
        return false;
    }
}

bool PhotoView::place_marker_at(std::int32_t marker_id, const QPointF& pixel) {
    if (app_.jobs().busy() || camera_id_ < 0) {
        return false;
    }
    const std::int32_t chunk_id = active_chunk_id();
    if (chunk_id < 0) {
        return false;
    }
    const QPointF target = clamp_to_image(pixel);
    try {
        app_.execute(make_add_marker_with_projection_command(
            chunk_id, marker_id, camera_id_, Eigen::Vector2d(target.x(), target.y()),
            /*pinned=*/true));
        return true;
    } catch (const std::exception& error) {
        report(tr("Place marker"), QString::fromUtf8(error.what()));
        return false;
    }
}

bool PhotoView::move_projection(std::int32_t marker_id, const QPointF& pixel) {
    if (app_.jobs().busy() || camera_id_ < 0) {
        return false;
    }
    const std::int32_t chunk_id = active_chunk_id();
    if (chunk_id < 0) {
        return false;
    }
    const QPointF target = clamp_to_image(pixel);
    try {
        app_.execute(make_move_marker_projection_command(
            chunk_id, marker_id, camera_id_, Eigen::Vector2d(target.x(), target.y())));
        return true;
    } catch (const std::exception& error) {
        report(tr("Move marker"), QString::fromUtf8(error.what()));
        return false;
    }
}

bool PhotoView::remove_projection(std::int32_t marker_id) {
    if (app_.jobs().busy() || camera_id_ < 0) {
        return false;
    }
    const std::int32_t chunk_id = active_chunk_id();
    if (chunk_id < 0) {
        return false;
    }
    try {
        app_.execute(make_remove_marker_projection_command(
            chunk_id, marker_id, camera_id_,
            /*delete_marker=*/is_last_projection(chunk_id, marker_id)));
        return true;
    } catch (const std::exception& error) {
        report(tr("Remove marker projection"), QString::fromUtf8(error.what()));
        return false;
    }
}

// --- Input ---------------------------------------------------------------------------------

MarkerFlagItem* PhotoView::flag_at(const QPoint& view_pos) const {
    MarkerFlagItem* best = nullptr;
    double best_distance = 0.0;
    for (QGraphicsItem* item : scene_->items()) {
        auto* flag = dynamic_cast<MarkerFlagItem*>(item);
        if (flag == nullptr) {
            continue;
        }
        // The flag is drawn in device pixels around its anchor, so hit-test in view space.
        const QPoint anchor = mapFromScene(flag->scenePos());
        const double ax = static_cast<double>(anchor.x());
        const double ay = static_cast<double>(anchor.y());
        const QRectF hit(ax - 5.0, ay - 22.0, 44.0, 30.0);
        const QPointF point(static_cast<double>(view_pos.x()),
                            static_cast<double>(view_pos.y()));
        if (!hit.contains(point)) {
            continue;
        }
        const double distance = QLineF(QPointF(ax, ay), point).length();
        if (best == nullptr || distance < best_distance) {
            best = flag;
            best_distance = distance;
        }
    }
    return best;
}

void PhotoView::wheelEvent(QWheelEvent* event) {
    if (image_item_ == nullptr) {
        QGraphicsView::wheelEvent(event);
        return;
    }
    const double steps = event->angleDelta().y() / 120.0;
    if (steps == 0.0) {
        event->ignore();
        return;
    }
    // AnchorUnderMouse keeps the pixel under the cursor fixed while the scale changes.
    const double factor = std::pow(1.2, steps);
    // Clamp the resulting scale: never below an eighth of "fit" (so the frame cannot shrink to
    // a speck) and never above 32 view pixels per image pixel (past that there is nothing to
    // see). The fit scale is the scale fitInView() would choose for the current viewport.
    const double current = transform().m11();
    const double fit = fit_scale();
    const double minimum = fit > 0.0 ? fit * kMinZoomFactorOfFit : 0.0;
    // A tiny frame in a large viewport can fit at more than 32x; the ceiling never sits below
    // the fit scale, so a zoom-in gesture can never zoom out.
    const double maximum = std::max(kMaxZoom, fit);
    double target = current * factor;
    if (minimum > 0.0) {
        target = std::max(target, minimum);
    }
    target = std::min(target, maximum);
    if (current <= 0.0 || std::abs(target - current) < 1e-9) {
        event->accept();
        return;
    }
    scale(target / current, target / current);
    fit_mode_ = false;
    request_visible_tiles();
    event->accept();
}

double PhotoView::fit_scale() const {
    if (image_size_.isEmpty() || viewport()->width() <= 0 || viewport()->height() <= 0) {
        return 0.0;
    }
    const double sx = static_cast<double>(viewport()->width()) / image_size_.width();
    const double sy = static_cast<double>(viewport()->height()) / image_size_.height();
    return std::min(sx, sy);
}

void PhotoView::mousePressEvent(QMouseEvent* event) {
    const QPoint pos = event->position().toPoint();
    if (mask_tool_ != MaskTool::None && event->button() == Qt::LeftButton) {
        // With a mask tool selected the left button edits the mask; the middle button pans.
        event->accept();
        if (image_item_ == nullptr || app_.jobs().busy()) {
            return;
        }
        const QPointF pixel =
            clamp_to_image(scene_to_pixel(rotation_transform().inverted().map(mapToScene(pos))));
        gesture_mode_ = mode_for(event->modifiers());
        switch (mask_tool_) {
            case MaskTool::Rectangle:
                gesture_active_ = true;
                gesture_origin_ = pixel;
                update_shape_preview({MaskPoint{pixel.x(), pixel.y()}}, true, gesture_mode_);
                break;
            case MaskTool::Brush:
                gesture_active_ = true;
                brush_points_.assign(1, pixel);
                update_shape_preview({MaskPoint{pixel.x(), pixel.y()}}, false, gesture_mode_);
                break;
            case MaskTool::Wand:
                mask_wand(pixel, gesture_mode_);
                break;
            case MaskTool::Scissors:
                scissors_click(pixel);
                break;
            case MaskTool::None:
                break;
        }
        return;
    }
    if (mask_tool_ == MaskTool::None && event->button() == Qt::LeftButton &&
        !app_.jobs().busy()) {
        if (MarkerFlagItem* flag = flag_at(pos)) {
            drag_item_ = flag;
            drag_origin_ = flag->scenePos();
            drag_moved_ = false;
            event->accept();
            return;
        }
    }
    if ((event->button() == Qt::LeftButton && mask_tool_ == MaskTool::None) ||
        event->button() == Qt::MiddleButton) {
        panning_ = true;
        pan_last_ = pos;
        setCursor(Qt::ClosedHandCursor);
        event->accept();
        return;
    }
    QGraphicsView::mousePressEvent(event);
}

void PhotoView::mouseMoveEvent(QMouseEvent* event) {
    const QPoint pos = event->position().toPoint();
    if (mask_tool_ != MaskTool::None && !panning_ && image_item_ != nullptr) {
        const QPointF pixel =
            clamp_to_image(scene_to_pixel(rotation_transform().inverted().map(mapToScene(pos))));
        if (mask_tool_ == MaskTool::Brush) {
            update_brush_cursor(pixel);
        }
        if (gesture_active_ && mask_tool_ == MaskTool::Rectangle) {
            update_shape_preview({MaskPoint{gesture_origin_.x(), gesture_origin_.y()},
                                  MaskPoint{pixel.x(), pixel.y()}},
                                 true, gesture_mode_);
        } else if (gesture_active_ && mask_tool_ == MaskTool::Brush) {
            if (brush_points_.empty() ||
                QLineF(brush_points_.back(), pixel).length() >= 0.5) {
                brush_points_.push_back(pixel);
            }
            std::vector<MaskPoint> path;
            path.reserve(brush_points_.size());
            for (const QPointF& point : brush_points_) {
                path.push_back(MaskPoint{point.x(), point.y()});
            }
            update_shape_preview(path, false, gesture_mode_);
        } else if (mask_tool_ == MaskTool::Scissors && !scissors_anchors_.empty() &&
                   QLineF(last_wire_target_, pixel).length() >= 2.0) {
            // The live wire from the last click to the pointer, over the image edges once the
            // photo is decoded (the first click decodes it); a straight line until then.
            last_wire_target_ = pixel;
            std::vector<MaskPoint> preview = scissors_wire_;
            const MaskPoint target{pixel.x(), pixel.y()};
            const std::vector<MaskPoint> wire =
                live_wire_path(source_image_.has_value() ? *source_image_ : empty_image(),
                               scissors_anchors_.back(), target);
            preview.insert(preview.end(), wire.begin(), wire.end());
            update_shape_preview(preview, false, mode_for(event->modifiers()));
        }
        event->accept();
        return;
    }
    if (drag_item_ != nullptr) {
        const QPointF target = clamp_to_image(
            scene_to_pixel(rotation_transform().inverted().map(mapToScene(pos))));
        drag_item_->setPos(target);
        drag_moved_ = drag_moved_ || (target - drag_origin_).manhattanLength() > 0.5;
        event->accept();
        return;
    }
    if (panning_) {
        const QPoint delta = pos - pan_last_;
        pan_last_ = pos;
        horizontalScrollBar()->setValue(horizontalScrollBar()->value() - delta.x());
        verticalScrollBar()->setValue(verticalScrollBar()->value() - delta.y());
        request_visible_tiles();
        event->accept();
        return;
    }
    QGraphicsView::mouseMoveEvent(event);
}

void PhotoView::mouseReleaseEvent(QMouseEvent* event) {
    if (gesture_active_ && event->button() == Qt::LeftButton) {
        const QPointF pixel = clamp_to_image(scene_to_pixel(
            rotation_transform().inverted().map(mapToScene(event->position().toPoint()))));
        const bool rectangle = mask_tool_ == MaskTool::Rectangle;
        const QPointF origin = gesture_origin_;
        std::vector<QPointF> points = std::move(brush_points_);
        const MaskEditMode mode = gesture_mode_;
        gesture_active_ = false;
        brush_points_.clear();
        clear_shape_preview();
        if (rectangle) {
            mask_rectangle(origin, pixel, mode);
        } else if (mask_tool_ == MaskTool::Brush) {
            if (points.empty() || QLineF(points.back(), pixel).length() >= 0.5) {
                points.push_back(pixel);
            }
            mask_stroke(points, mode);
        }
        event->accept();
        return;
    }
    if (drag_item_ != nullptr && event->button() == Qt::LeftButton) {
        MarkerFlagItem* flag = drag_item_;
        drag_item_ = nullptr;
        if (drag_moved_) {
            const QPointF target = clamp_to_image(scene_to_pixel(
                rotation_transform().inverted().map(mapToScene(event->position().toPoint()))));
            // The command rebuilds the flags through undo_changed; a failure leaves the flag
            // where the drag put it, so refresh() restores the document's position.
            if (!move_projection(flag->marker_id(), target)) {
                refresh();
            }
        }
        drag_moved_ = false;
        event->accept();
        return;
    }
    if (panning_ && (event->button() == Qt::LeftButton || event->button() == Qt::MiddleButton)) {
        panning_ = false;
        unsetCursor();
        event->accept();
        return;
    }
    QGraphicsView::mouseReleaseEvent(event);
}

void PhotoView::contextMenuEvent(QContextMenuEvent* event) {
    if (app_.jobs().busy() || image_item_ == nullptr) {
        event->ignore();
        return;
    }
    const QPointF pixel = clamp_to_image(
        scene_to_pixel(rotation_transform().inverted().map(mapToScene(event->pos()))));
    MarkerFlagItem* flag = flag_at(event->pos());

    QMenu menu(this);
    menu.setObjectName(QStringLiteral("menu.photo.context"));

    QAction* add = menu.addAction(tr("Add Marker"));
    add->setObjectName(QStringLiteral("action.photo.add_marker"));
    connect(add, &QAction::triggered, this, [this, pixel]() { add_marker_at(pixel); });

    const std::vector<std::pair<std::int32_t, QString>> unplaced = unplaced_markers();
    QMenu* place = menu.addMenu(tr("Place Marker"));
    place->setObjectName(QStringLiteral("menu.photo.place"));
    place->setEnabled(!unplaced.empty());
    for (const auto& entry : unplaced) {
        QAction* action = place->addAction(entry.second);
        action->setObjectName(QStringLiteral("action.photo.place.%1").arg(entry.first));
        const std::int32_t marker_id = entry.first;
        connect(action, &QAction::triggered, this,
                [this, marker_id, pixel]() { place_marker_at(marker_id, pixel); });
    }

    if (flag != nullptr) {
        menu.addSeparator();
        QAction* remove = menu.addAction(tr("Remove Marker projection"));
        remove->setObjectName(QStringLiteral("action.photo.remove_projection"));
        const std::int32_t marker_id = flag->marker_id();
        connect(remove, &QAction::triggered, this,
                [this, marker_id]() { remove_projection(marker_id); });
    }

    menu.exec(event->globalPos());
    event->accept();
}
void PhotoView::resizeEvent(QResizeEvent* event) {
    QGraphicsView::resizeEvent(event);
    if (tools_panel_ != nullptr) {
        tools_panel_->move(8, 8);
        tools_panel_->raise();
    }
    if (fit_mode_) {
        fit_image();
    } else {
        request_visible_tiles();
    }
}

void PhotoView::scrollContentsBy(int dx, int dy) {
    QGraphicsView::scrollContentsBy(dx, dy);
    request_visible_tiles();
}

// --- Mask tools ----------------------------------------------------------------------------

void PhotoView::set_mask_tool(MaskTool tool) {
    if (tool == mask_tool_) {
        return;
    }
    cancel_pending_shape();
    mask_tool_ = tool;
    if (brush_cursor_ != nullptr && tool != MaskTool::Brush) {
        scene_->removeItem(brush_cursor_);
        delete brush_cursor_;
        brush_cursor_ = nullptr;
    }
    viewport()->setCursor(tool == MaskTool::None ? Qt::ArrowCursor : Qt::CrossCursor);
    sync_tools_panel();
}

void PhotoView::set_mask_default_mode(MaskEditMode mode) {
    mask_default_mode_ = mode;
    sync_tools_panel();
}

void PhotoView::set_brush(double radius, double hardness) {
    brush_radius_ = std::clamp(radius, static_cast<double>(kMinBrushRadius),
                               static_cast<double>(kMaxBrushRadius));
    brush_hardness_ = std::clamp(hardness, 0.0, 1.0);
    if (brush_cursor_ != nullptr) {
        brush_cursor_->setRect(-brush_radius_, -brush_radius_, 2.0 * brush_radius_,
                               2.0 * brush_radius_);
    }
    sync_tools_panel();
}

void PhotoView::set_wand(double tolerance, bool contiguous) {
    wand_tolerance_ = std::clamp(tolerance, 0.0, 100.0);
    wand_contiguous_ = contiguous;
    sync_tools_panel();
}

void PhotoView::set_mask_overlay_visible(bool visible) {
    overlay_visible_ = visible;
    update_mask_overlay();
    sync_tools_panel();
}

MaskEditMode PhotoView::mode_for(Qt::KeyboardModifiers modifiers) const {
    if (modifiers.testFlag(Qt::AltModifier)) {
        return MaskEditMode::Subtract;
    }
    if (modifiers.testFlag(Qt::ShiftModifier)) {
        return MaskEditMode::Add;
    }
    return mask_default_mode_;
}

std::optional<MaskEditSession> PhotoView::open_mask_session() {
    if (camera_id_ < 0 || image_item_ == nullptr || app_.jobs().busy()) {
        return std::nullopt;
    }
    const int width = static_cast<int>(std::lround(image_size_.width()));
    const int height = static_cast<int>(std::lround(image_size_.height()));
    std::optional<MaskEditSession> session;
    QString failure;
    app_.read_document([&](const Document& document) {
        const Chunk* chunk = document.active_chunk();
        if (chunk == nullptr) {
            failure = tr("No chunk is active");
            return;
        }
        const Mask* mask = chunk->find_mask(camera_id_);
        if (mask == nullptr) {
            // No mask yet: the edit starts from "use every pixel".
            session.emplace(width, height,
                            std::vector<std::uint8_t>(static_cast<std::size_t>(width) *
                                                          static_cast<std::size_t>(height),
                                                      std::uint8_t{255}),
                            false);
            return;
        }
        if (!mask->is_valid() || mask->width != width || mask->height != height) {
            failure = tr("The mask is %1 x %2 but the photo is %3 x %4; regenerate or reset it "
                         "before editing.")
                          .arg(mask->width)
                          .arg(mask->height)
                          .arg(width)
                          .arg(height);
            return;
        }
        session.emplace(mask->width, mask->height, mask->data, mask->invert);
    });
    if (!session.has_value() && !failure.isEmpty()) {
        report(tr("Edit mask"), failure);
    }
    return session;
}

bool PhotoView::commit_mask_session(const MaskEditSession& session, const QString& name) {
    if (!session.changed()) {
        return false;
    }
    const std::int32_t chunk_id = active_chunk_id();
    if (chunk_id < 0) {
        return false;
    }
    const MaskRect rect = session.changed_rect();
    try {
        app_.execute(make_edit_mask_region_command(chunk_id, camera_id_, session.width(),
                                                   session.height(), rect,
                                                   session.original_in(rect),
                                                   session.working_in(rect), name.toStdString()));
        return true;
    } catch (const std::exception& error) {
        report(tr("Edit mask"), QString::fromUtf8(error.what()));
        return false;
    }
}

const Image* PhotoView::source_image() {
    if (source_image_.has_value()) {
        return &*source_image_;
    }
    QString failure;
    app_.read_document([&](const Document& document) {
        const Chunk* chunk = document.active_chunk();
        if (chunk == nullptr) {
            failure = tr("No chunk is active");
            return;
        }
        for (const Camera& camera : chunk->cameras()) {
            if (camera.id != camera_id_) {
                continue;
            }
            try {
                Image decoded = load_camera_image(document, *chunk, camera);
                if (decoded.empty()) {
                    failure = tr("The photo is empty");
                } else {
                    source_image_ = std::move(decoded);
                }
            } catch (const std::exception& error) {
                failure = QString::fromUtf8(error.what());
            }
            return;
        }
        failure = tr("The active chunk has no camera %1").arg(camera_id_);
    });
    if (!source_image_.has_value()) {
        report(tr("Edit mask"), failure.isEmpty() ? tr("The photo could not be loaded") : failure);
        return nullptr;
    }
    return &*source_image_;
}

bool PhotoView::mask_rectangle(const QPointF& a, const QPointF& b, MaskEditMode mode) {
    std::optional<MaskEditSession> session = open_mask_session();
    if (!session.has_value()) {
        return false;
    }
    session->fill_rect(MaskPoint{a.x(), a.y()}, MaskPoint{b.x(), b.y()}, mode);
    return commit_mask_session(*session, tr("Mask rectangle"));
}

bool PhotoView::mask_stroke(const std::vector<QPointF>& points, MaskEditMode mode) {
    if (points.empty()) {
        return false;
    }
    std::optional<MaskEditSession> session = open_mask_session();
    if (!session.has_value()) {
        return false;
    }
    MaskPoint previous{points.front().x(), points.front().y()};
    session->stamp(previous, brush_radius_, brush_hardness_, mode);
    for (std::size_t i = 1; i < points.size(); ++i) {
        const MaskPoint next{points[i].x(), points[i].y()};
        session->stroke(previous, next, brush_radius_, brush_hardness_, mode);
        previous = next;
    }
    return commit_mask_session(*session, tr("Mask brush stroke"));
}

bool PhotoView::mask_wand(const QPointF& pixel, MaskEditMode mode) {
    if (camera_id_ < 0 || image_item_ == nullptr || app_.jobs().busy()) {
        return false;
    }
    std::optional<MaskEditSession> session = open_mask_session();
    if (!session.has_value()) {
        return false;
    }
    const Image* image = source_image();
    if (image == nullptr) {
        return false;
    }
    try {
        session->flood_select(MaskPoint{pixel.x(), pixel.y()}, *image, wand_tolerance_,
                              wand_contiguous_, mode);
    } catch (const std::exception& error) {
        report(tr("Edit mask"), QString::fromUtf8(error.what()));
        return false;
    }
    return commit_mask_session(*session, tr("Mask wand"));
}

bool PhotoView::scissors_click(const QPointF& pixel) {
    if (camera_id_ < 0 || image_item_ == nullptr || app_.jobs().busy()) {
        return false;
    }
    const QPointF clamped = clamp_to_image(pixel);
    const MaskPoint point{clamped.x(), clamped.y()};
    if (scissors_anchors_.empty()) {
        (void)source_image();  // decode once, so the wire can follow the edges from now on
        scissors_anchors_.push_back(point);
        scissors_wire_.assign(1, point);
    } else {
        const std::vector<MaskPoint> wire = live_wire_path(
            source_image_.has_value() ? *source_image_ : empty_image(), scissors_anchors_.back(), point);
        scissors_wire_.insert(scissors_wire_.end(), wire.begin() + 1, wire.end());
        scissors_anchors_.push_back(point);
    }
    last_wire_target_ = clamped;
    update_shape_preview(scissors_wire_, false, mask_default_mode_);
    return true;
}

bool PhotoView::scissors_close(MaskEditMode mode) {
    if (scissors_anchors_.size() < 3 || camera_id_ < 0 || app_.jobs().busy()) {
        return false;
    }
    std::vector<MaskPoint> outline = scissors_wire_;
    const std::vector<MaskPoint> closing = live_wire_path(
        source_image_.has_value() ? *source_image_ : empty_image(), scissors_anchors_.back(),
        scissors_anchors_.front());
    outline.insert(outline.end(), closing.begin() + 1, closing.end());
    cancel_pending_shape();
    std::optional<MaskEditSession> session = open_mask_session();
    if (!session.has_value()) {
        return false;
    }
    session->fill_polygon(outline, mode);
    return commit_mask_session(*session, tr("Mask scissors"));
}

std::vector<QPointF> PhotoView::scissors_outline() const {
    std::vector<QPointF> outline;
    outline.reserve(scissors_wire_.size());
    for (const MaskPoint& point : scissors_wire_) {
        outline.emplace_back(point.x, point.y);
    }
    return outline;
}

void PhotoView::cancel_pending_shape() {
    scissors_anchors_.clear();
    scissors_wire_.clear();
    brush_points_.clear();
    gesture_active_ = false;
    clear_shape_preview();
}

void PhotoView::clear_shape_preview() {
    if (shape_item_ != nullptr) {
        scene_->removeItem(shape_item_);
        delete shape_item_;
        shape_item_ = nullptr;
    }
}

void PhotoView::update_shape_preview(const std::vector<MaskPoint>& points, bool closed,
                                     MaskEditMode mode) {
    if (points.empty()) {
        clear_shape_preview();
        return;
    }
    const bool adding = mode == MaskEditMode::Add;
    const QColor colour = adding ? QColor(230, 60, 60) : QColor(70, 190, 110);
    QPainterPath path;
    if (closed && points.size() == 2) {
        // A rectangle between two corner pixels, both included.
        const QPointF a(std::floor(points[0].x), std::floor(points[0].y));
        const QPointF b(std::floor(points[1].x), std::floor(points[1].y));
        path.addRect(QRectF(a, b).normalized().adjusted(0.0, 0.0, 1.0, 1.0));
    } else if (mask_tool_ == MaskTool::Brush && points.size() == 1) {
        path.addEllipse(QPointF(points[0].x, points[0].y), brush_radius_, brush_radius_);
    } else {
        path.moveTo(points.front().x, points.front().y);
        for (std::size_t i = 1; i < points.size(); ++i) {
            path.lineTo(points[i].x, points[i].y);
        }
        if (closed) {
            path.closeSubpath();
        }
    }
    if (shape_item_ == nullptr) {
        shape_item_ = scene_->addPath(path);
        shape_item_->setZValue(20.0);
        shape_item_->setAcceptedMouseButtons(Qt::NoButton);
    } else {
        shape_item_->setPath(path);
    }
    QPen pen(colour);
    if (mask_tool_ == MaskTool::Brush) {
        // The stroke as it will land: as wide as the brush.
        QColor translucent = colour;
        translucent.setAlpha(110);
        pen = QPen(translucent, 2.0 * brush_radius_, Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin);
        shape_item_->setBrush(Qt::NoBrush);
    } else {
        pen.setCosmetic(true);
        pen.setWidthF(2.0);
        QColor fill = colour;
        fill.setAlpha(closed ? 60 : 0);
        shape_item_->setBrush(fill);
    }
    shape_item_->setPen(pen);
    // The preview is built in unrotated pixels; the display rotation carries it onto the screen.
    shape_item_->setTransform(rotation_transform());
}

void PhotoView::update_brush_cursor(const QPointF& scene_pos) {
    if (mask_tool_ != MaskTool::Brush) {
        return;
    }
    if (brush_cursor_ == nullptr) {
        brush_cursor_ = scene_->addEllipse(-brush_radius_, -brush_radius_, 2.0 * brush_radius_,
                                           2.0 * brush_radius_);
        QPen pen(QColor(255, 255, 255));
        pen.setCosmetic(true);
        pen.setWidthF(1.5);
        brush_cursor_->setPen(pen);
        brush_cursor_->setZValue(30.0);
        brush_cursor_->setAcceptedMouseButtons(Qt::NoButton);
    }
    brush_cursor_->setPos(rotation_transform().map(scene_pos));
}

void PhotoView::leaveEvent(QEvent* event) {
    if (brush_cursor_ != nullptr) {
        scene_->removeItem(brush_cursor_);
        delete brush_cursor_;
        brush_cursor_ = nullptr;
    }
    QGraphicsView::leaveEvent(event);
}

void PhotoView::mouseDoubleClickEvent(QMouseEvent* event) {
    if (mask_tool_ == MaskTool::Scissors && event->button() == Qt::LeftButton) {
        // The first click of the double click already added its anchor.
        scissors_close(mode_for(event->modifiers()));
        event->accept();
        return;
    }
    QGraphicsView::mouseDoubleClickEvent(event);
}

void PhotoView::keyPressEvent(QKeyEvent* event) {
    switch (event->key()) {
        case Qt::Key_Escape:
            if (mask_tool_ != MaskTool::None) {
                cancel_pending_shape();
                event->accept();
                return;
            }
            break;
        case Qt::Key_BracketLeft:
        case Qt::Key_BracketRight: {
            // Brush size: about 10 % per press, at least one pixel.
            const double step = std::max(1.0, std::round(brush_radius_ * 0.1));
            set_brush(brush_radius_ + (event->key() == Qt::Key_BracketRight ? step : -step),
                      brush_hardness_);
            event->accept();
            return;
        }
        case Qt::Key_Return:
        case Qt::Key_Enter:
            if (mask_tool_ == MaskTool::Scissors && !scissors_anchors_.empty()) {
                scissors_close(mask_default_mode_);
                event->accept();
                return;
            }
            break;
        case Qt::Key_F:
            fit_image();
            event->accept();
            return;
        case Qt::Key_1:
            set_zoom_one_to_one();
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

void PhotoView::update_mask_overlay() {
    const auto drop = [this]() {
        if (mask_item_ != nullptr) {
            scene_->removeItem(mask_item_);
            delete mask_item_;
            mask_item_ = nullptr;
        }
        overlay_key_ = {-1, -1, -1, -1};
    };
    if (!overlay_visible_ || image_item_ == nullptr || camera_id_ < 0 || app_.jobs().busy()) {
        drop();
        return;
    }
    QImage overlay;
    bool present = false;
    bool unchanged = false;
    std::array<std::int64_t, 4> key{-1, -1, -1, -1};
    app_.read_document([&](const Document& document) {
        const Chunk* chunk = document.active_chunk();
        const Mask* mask = chunk != nullptr ? chunk->find_mask(camera_id_) : nullptr;
        if (mask == nullptr || !mask->is_valid()) {
            return;
        }
        present = true;
        // The rotation is part of what the overlay looks like, so it is folded into the key.
        key = {camera_id_,
               static_cast<std::int64_t>(mask->revision) * 4 +
                   static_cast<std::int64_t>(rotation_ / 90),
               mask->width, mask->height};
        if (key == overlay_key_ && mask_item_ != nullptr) {
            unchanged = true;
            return;
        }
        // At most 2048 samples a side: a 20 MP mask is drawn from every fifth pixel or so.
        const int step = std::max(1, (std::max(mask->width, mask->height) + 2047) / 2048);
        const int out_width = (mask->width + step - 1) / step;
        const int out_height = (mask->height + step - 1) / step;
        overlay = QImage(out_width, out_height, QImage::Format_ARGB32);
        overlay.fill(Qt::transparent);
        for (int oy = 0; oy < out_height; ++oy) {
            auto* row = reinterpret_cast<QRgb*>(overlay.scanLine(oy));
            const int y = std::min(mask->height - 1, oy * step + step / 2);
            for (int ox = 0; ox < out_width; ++ox) {
                const int x = std::min(mask->width - 1, ox * step + step / 2);
                if (mask->uses_pixel(x, y)) {
                    continue;
                }
                // Diagonal hatching: stripes of two strengths, so the photo shows through.
                const bool stripe = ((ox + oy) / 3) % 2 == 0;
                row[ox] = qRgba(225, 45, 45, stripe ? 150 : 80);
            }
        }
    });
    if (!present) {
        drop();
        return;
    }
    if (unchanged) {
        return;
    }
    drop();
    mask_item_ = scene_->addPixmap(QPixmap::fromImage(overlay));
    // The overlay is a bounded image of the whole frame; the display rotation applies to it
    // exactly as it does to the picture.
    mask_item_->setTransform(rotation_transform() * QTransform::fromScale(
        image_size_.width() / static_cast<double>(overlay.width()),
        image_size_.height() / static_cast<double>(overlay.height())));
    mask_item_->setZValue(5.0);
    mask_item_->setAcceptedMouseButtons(Qt::NoButton);
    overlay_key_ = key;
}

// --- Display adjustment --------------------------------------------------------------------

bool PhotoView::set_display_adjust(double brightness, double contrast) {
    if (camera_id_ < 0 || app_.jobs().busy()) {
        return false;
    }
    const double b = std::clamp(brightness, -255.0, 255.0);
    const double c = std::clamp(contrast, 0.0, 4.0);
    bool stored = false;
    {
        // Display-only state in the camera's meta: written directly (no undo entry), under the
        // document's write lock like any other mutation, and the project is marked modified.
        const auto lock = app_.document_lock().write();
        Chunk* chunk = app_.document().active_chunk();
        if (chunk != nullptr) {
            for (Camera& camera : chunk->cameras()) {
                if (camera.id == camera_id_) {
                    camera.meta.set(kMetaBrightness, QString::number(b, 'g', 9).toStdString());
                    camera.meta.set(kMetaContrast, QString::number(c, 'g', 9).toStdString());
                    stored = true;
                    break;
                }
            }
        }
    }
    if (!stored) {
        return false;
    }
    app_.mark_dirty();
    // Rebuild the picture through the display curve; the zoom and the overlay survive.
    load_image();
    refresh();
    return true;
}

QRgb PhotoView::displayed_pixel(int x, int y) const {
    if (image_item_ == nullptr || image_size_.isEmpty()) {
        return 0;
    }
    // The overview is the bounded image of the whole frame; the display curve is already
    // applied to it, so a sample maps through the overview's scale.
    if (overview_.isNull()) {
        return 0;
    }
    const double scale_x = static_cast<double>(overview_.width()) / image_size_.width();
    const double scale_y = static_cast<double>(overview_.height()) / image_size_.height();
    const int px = std::clamp(static_cast<int>(static_cast<double>(x) * scale_x), 0,
                              overview_.width() - 1);
    const int py = std::clamp(static_cast<int>(static_cast<double>(y) * scale_y), 0,
                              overview_.height() - 1);
    return overview_.pixel(px, py);
}

PhotoView::PickResult PhotoView::pick_point(const QPoint& view_pos) const {
    PickResult result;
    if (image_item_ == nullptr || image_size_.isEmpty()) {
        return result;
    }
    // The scene position is a full-resolution pixel; the display rotation is undone so the
    // pixel is the one the document stores.
    const QPointF scene = mapToScene(view_pos);
    const QPointF pixel = clamp_to_image(scene_to_pixel(rotation_transform().inverted().map(scene)));
    result.pixel = pixel;
    // A click on a flag picks that marker's estimated position.
    if (MarkerFlagItem* flag = flag_at(view_pos)) {
        result.marker_id = flag->marker_id();
        const std::int32_t marker_id = result.marker_id;
        result.point = app_.read_document([marker_id](const Document& document) {
            const Chunk* chunk = document.active_chunk();
            if (chunk == nullptr) {
                return std::optional<Eigen::Vector3d>();
            }
            for (const Marker& marker : chunk->markers()) {
                if (marker.id == marker_id) {
                    return marker.position;
                }
            }
            return std::optional<Eigen::Vector3d>();
        });
        if (result.point.has_value()) {
            return result;
        }
    }
    // Otherwise the ray through the pixel, intersected with the chunk's surface: the DEM
    // height at the pixel's ground position, or the marker plane (z = 0) when there is none.
    const Eigen::Vector2d pixel_xy(pixel.x(), pixel.y());
    result.point = app_.read_document([this, pixel_xy](const Document& document) {
        const Chunk* chunk = document.active_chunk();
        if (chunk == nullptr) {
            return std::optional<Eigen::Vector3d>();
        }
        const Camera* camera = nullptr;
        for (const Camera& candidate : chunk->cameras()) {
            if (candidate.id == camera_id_) {
                camera = &candidate;
                break;
            }
        }
        if (camera == nullptr) {
            return std::optional<Eigen::Vector3d>();
        }
        std::optional<Calibration> calibration;
        try {
            if (const Sensor* sensor = find_effective_sensor(*chunk, *camera)) {
                calibration = sensor_pipeline_calibration(*sensor);
            }
        } catch (const std::exception&) {
            calibration.reset();
        }
        if (!calibration.has_value()) {
            return std::optional<Eigen::Vector3d>();
        }
        // The ray in the camera frame, carried into the chunk frame by the pose.
        const Eigen::Vector3d ray = calibration->unproject(pixel_xy);
        // The pose maps a chunk-local point into the camera frame, so its inverse carries the
        // camera-frame ray back into the chunk frame.
        const Eigen::Matrix4d inverse = camera->pose.inverse();
        const Eigen::Vector3d origin = inverse.block<3, 1>(0, 3);
        const Eigen::Vector3d direction = inverse.block<3, 3>(0, 0) * ray;
        if (std::abs(direction.z()) < 1e-12) {
            return std::optional<Eigen::Vector3d>();
        }
        // The ground height under the ray's footprint, from the DEM when the chunk has one.
        double ground = 0.0;
        if (!chunk->elevations().empty()) {
            const Elevation& dem = chunk->elevation();
            if (!dem.raster.empty()) {
                const double t = -origin.z() / direction.z();
                const Eigen::Vector3d hit = origin + t * direction;
                const Eigen::Vector2d cell = dem.raster.grid.to_pixel(hit.x(), hit.y());
                const int col = static_cast<int>(std::floor(cell.x()));
                const int row = static_cast<int>(std::floor(cell.y()));
                if (dem.raster.grid.contains_pixel(col, row)) {
                    const float value = dem.raster.at(col, row);
                    if (std::isfinite(value) && value != dem.nodata) {
                        ground = static_cast<double>(value);
                    }
                }
            }
        }
        const double t = (ground - origin.z()) / direction.z();
        if (t <= 0.0) {
            return std::optional<Eigen::Vector3d>();
        }
        return std::optional<Eigen::Vector3d>(origin + t * direction);
    });
    return result;
}

// --- Tools panel ---------------------------------------------------------------------------

void PhotoView::build_tools_panel() {
    tools_panel_ = new QFrame(viewport());
    tools_panel_->setObjectName(QStringLiteral("photo.tools"));
    tools_panel_->setFrameShape(QFrame::StyledPanel);
    tools_panel_->setAutoFillBackground(true);
    auto* outer = new QVBoxLayout(tools_panel_);
    outer->setContentsMargins(6, 4, 6, 6);
    outer->setSpacing(4);

    auto* toggle = new QToolButton(tools_panel_);
    toggle->setObjectName(QStringLiteral("photo.tools.toggle"));
    toggle->setText(tr("Tools"));
    toggle->setCheckable(true);
    toggle->setChecked(true);
    toggle->setAutoRaise(true);
    outer->addWidget(toggle);

    tools_body_ = new QWidget(tools_panel_);
    auto* body = new QVBoxLayout(tools_body_);
    body->setContentsMargins(0, 0, 0, 0);
    body->setSpacing(4);
    outer->addWidget(tools_body_);

    auto* group = new QButtonGroup(tools_panel_);
    group->setExclusive(true);
    auto* tool_row = new QWidget(tools_body_);
    auto* tool_layout = new QVBoxLayout(tool_row);
    tool_layout->setContentsMargins(0, 0, 0, 0);
    tool_layout->setSpacing(2);
    struct ToolSpec {
        MaskTool tool;
        const char* name;
        QString text;
        QString tip;
    };
    const std::array<ToolSpec, 5> specs{{
        {MaskTool::None, "pan", tr("Pan / markers"), tr("Pan the photo and edit markers")},
        {MaskTool::Rectangle, "rectangle", tr("Rectangle"),
         tr("Drag a rectangle. Shift adds to the mask, Alt subtracts.")},
        {MaskTool::Scissors, "scissors", tr("Scissors"),
         tr("Click along an edge; double-click closes the outline. Esc cancels.")},
        {MaskTool::Brush, "brush", tr("Brush"),
         tr("Paint with the brush. [ and ] change its size.")},
        {MaskTool::Wand, "wand", tr("Magic wand"),
         tr("Click to select pixels of a similar colour.")},
    }};
    for (std::size_t i = 0; i < specs.size(); ++i) {
        auto* button = new QToolButton(tool_row);
        button->setObjectName(QStringLiteral("photo.tool.") + QLatin1String(specs[i].name));
        button->setText(specs[i].text);
        button->setToolTip(specs[i].tip);
        button->setCheckable(true);
        button->setToolButtonStyle(Qt::ToolButtonTextOnly);
        button->setChecked(specs[i].tool == mask_tool_);
        group->addButton(button, static_cast<int>(i));
        tool_layout->addWidget(button);
        tool_buttons_[i] = button;
    }
    body->addWidget(tool_row);
    connect(group, &QButtonGroup::idClicked, this,
            [this](int id) { set_mask_tool(static_cast<MaskTool>(id)); });

    auto* form = new QFormLayout();
    form->setContentsMargins(0, 0, 0, 0);
    form->setSpacing(3);

    mode_combo_ = new QComboBox(tools_body_);
    mode_combo_->setObjectName(QStringLiteral("photo.tool.mode"));
    mode_combo_->addItem(tr("Add to mask"), static_cast<int>(MaskEditMode::Add));
    mode_combo_->addItem(tr("Subtract from mask"), static_cast<int>(MaskEditMode::Subtract));
    form->addRow(tr("Mode"), mode_combo_);

    radius_spin_ = new QSpinBox(tools_body_);
    radius_spin_->setObjectName(QStringLiteral("photo.tool.radius"));
    radius_spin_->setRange(kMinBrushRadius, kMaxBrushRadius);
    radius_spin_->setSuffix(tr(" px"));
    form->addRow(tr("Brush size"), radius_spin_);

    hardness_slider_ = new QSlider(Qt::Horizontal, tools_body_);
    hardness_slider_->setObjectName(QStringLiteral("photo.tool.hardness"));
    hardness_slider_->setRange(0, 100);
    form->addRow(tr("Hardness"), hardness_slider_);

    tolerance_slider_ = new QSlider(Qt::Horizontal, tools_body_);
    tolerance_slider_->setObjectName(QStringLiteral("photo.tool.tolerance"));
    tolerance_slider_->setRange(0, 100);
    form->addRow(tr("Tolerance"), tolerance_slider_);

    contiguous_check_ = new QCheckBox(tr("Contiguous"), tools_body_);
    contiguous_check_->setObjectName(QStringLiteral("photo.tool.contiguous"));
    form->addRow(contiguous_check_);

    overlay_check_ = new QCheckBox(tr("Show mask"), tools_body_);
    overlay_check_->setObjectName(QStringLiteral("photo.tool.show_mask"));
    form->addRow(overlay_check_);

    brightness_slider_ = new QSlider(Qt::Horizontal, tools_body_);
    brightness_slider_->setObjectName(QStringLiteral("photo.adjust.brightness"));
    brightness_slider_->setRange(-255, 255);
    brightness_slider_->setToolTip(tr("Display brightness; does not change the photo"));
    form->addRow(tr("Brightness"), brightness_slider_);

    contrast_slider_ = new QSlider(Qt::Horizontal, tools_body_);
    contrast_slider_->setObjectName(QStringLiteral("photo.adjust.contrast"));
    contrast_slider_->setRange(0, 400);
    contrast_slider_->setToolTip(tr("Display contrast in percent; does not change the photo"));
    form->addRow(tr("Contrast"), contrast_slider_);

    body->addLayout(form);

    connect(toggle, &QToolButton::toggled, this, [this](bool open) {
        tools_body_->setVisible(open);
        tools_panel_->adjustSize();
    });
    connect(mode_combo_, &QComboBox::currentIndexChanged, this, [this](int index) {
        if (!syncing_panel_) {
            mask_default_mode_ = static_cast<MaskEditMode>(mode_combo_->itemData(index).toInt());
        }
    });
    connect(radius_spin_, &QSpinBox::valueChanged, this, [this](int value) {
        if (!syncing_panel_) {
            set_brush(static_cast<double>(value), brush_hardness_);
        }
    });
    connect(hardness_slider_, &QSlider::valueChanged, this, [this](int value) {
        if (!syncing_panel_) {
            set_brush(brush_radius_, static_cast<double>(value) / 100.0);
        }
    });
    connect(tolerance_slider_, &QSlider::valueChanged, this, [this](int value) {
        if (!syncing_panel_) {
            set_wand(static_cast<double>(value), wand_contiguous_);
        }
    });
    connect(contiguous_check_, &QCheckBox::toggled, this, [this](bool checked) {
        if (!syncing_panel_) {
            set_wand(wand_tolerance_, checked);
        }
    });
    connect(overlay_check_, &QCheckBox::toggled, this, [this](bool checked) {
        if (!syncing_panel_) {
            set_mask_overlay_visible(checked);
        }
    });
    connect(brightness_slider_, &QSlider::valueChanged, this, [this](int value) {
        if (!syncing_panel_) {
            set_display_adjust(static_cast<double>(value), contrast_);
        }
    });
    connect(contrast_slider_, &QSlider::valueChanged, this, [this](int value) {
        if (!syncing_panel_) {
            set_display_adjust(brightness_, static_cast<double>(value) / 100.0);
        }
    });

    tools_panel_->move(8, 8);
    tools_panel_->adjustSize();
    sync_tools_panel();
}

void PhotoView::sync_tools_panel() {
    if (tools_panel_ == nullptr) {
        return;
    }
    syncing_panel_ = true;
    for (std::size_t i = 0; i < tool_buttons_.size(); ++i) {
        if (tool_buttons_[i] != nullptr) {
            tool_buttons_[i]->setChecked(static_cast<int>(mask_tool_) == static_cast<int>(i));
        }
    }
    mode_combo_->setCurrentIndex(mode_combo_->findData(static_cast<int>(mask_default_mode_)));
    radius_spin_->setValue(static_cast<int>(std::lround(brush_radius_)));
    hardness_slider_->setValue(static_cast<int>(std::lround(brush_hardness_ * 100.0)));
    tolerance_slider_->setValue(static_cast<int>(std::lround(wand_tolerance_)));
    contiguous_check_->setChecked(wand_contiguous_);
    overlay_check_->setChecked(overlay_visible_);
    brightness_slider_->setValue(static_cast<int>(std::lround(brightness_)));
    contrast_slider_->setValue(static_cast<int>(std::lround(contrast_ * 100.0)));
    // The panel only means something with a photo open.
    tools_panel_->setVisible(image_item_ != nullptr);
    syncing_panel_ = false;
}

}  // namespace alphashape::gui
