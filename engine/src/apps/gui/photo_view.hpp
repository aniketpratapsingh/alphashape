#pragma once

// PhotoView: one camera's image with its markers, the "Photo" tab of the central area.
//
// The view shows the frame the camera is linked to (decoded through the engine's image IO,
// so a film camera shows its film-normalised resampling) and draws every marker of the active
// chunk as a flag:
//   * green  - the marker has a projection in this camera (a measured pixel);
//   * blue   - the marker has an estimated position but no projection here, so the flag sits
//              where project_marker() predicts it (a hint, not a measurement).
//
// Scene coordinates ARE full-resolution image pixels, so a click at scene (x, y) is pixel
// (x, y) of the original frame. That keeps every marker coordinate in the same space the
// engine and the project file use.
//
// Memory. A frame can be larger than the GPU's maximum texture size, so the view never holds
// one. It keeps a TileCache (views2d/tile_cache.hpp) that decodes only the tiles the viewport
// shows, at the pyramid level the zoom asks for, and a bounded overview image of the whole
// frame (at most TileCache::kOverviewMax on its long side) for the zoomed-out state. The tiles
// are cut from the frame inside read_document() on a worker thread, so no full-resolution copy
// ever lives in the GUI. The mask overlay is likewise built into a bounded image.
//
// Display rotation (PH-09) turns the picture by 0/90/180/270 degrees; the scene stays in
// unrotated full-resolution pixels, so a marker's stored pixel is unaffected by the rotation.
//
// Picking (PH-20). pickPoint() returns the full-resolution pixel under a viewport position and
// the 3-D point it reprojects to: the marker's estimated position when the click is on a flag,
// else the ray through the pixel intersected with the chunk's surface (the DEM height, or the
// marker plane). The result is what a caller needs to place a point in the model.
//
// Editing goes through the command layer, so every placement, move and removal is one undo
// entry. While a job owns the document the view refuses edits and rebuilds when the manager
// goes idle.
//
// The public add/place/move/remove methods are what the context menu and the drag handler call,
// so a test can exercise the whole edit path without synthesising mouse events.
//
// Mask tools (WP-15.15). A tool selected with set_mask_tool() turns the left mouse button into an
// editor of the camera's mask: rectangle (drag), intelligent scissors (click chain, double click
// closes), paint brush (drag) and magic wand (click). Add (Shift, the default) grows the masked
// region and Subtract (Alt) shrinks it. Every gesture edits a working copy of the mask at the
// camera's full resolution and commits ONE undoable command when it ends, so a stroke is one
// undo entry. mask_rectangle()/mask_stroke()/mask_wand()/scissors_click()+scissors_close() are
// what the mouse handlers call, so a test drives the same path without synthesising events.
// The masked region is shown as a hatched red overlay (set_mask_overlay_visible()).
//
// Brightness and contrast (RS-06). Two sliders in the tools panel adjust how the photo is
// DISPLAYED; the pipeline never sees them. The values live in the camera's meta
// ("display/brightness" in 8-bit grey levels, -255..255, and "display/contrast", a gain around
// mid-grey, 0..4) so they survive a save, and a pixel p in [0, 1] is shown as
// clamp((p - 0.5) * contrast + 0.5 + brightness / 255).

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include <QGraphicsView>
#include <QImage>
#include <QTransform>
#include <QPoint>
#include <QPointF>
#include <QPixmap>
#include <QSizeF>
#include <QString>

#include "apps/gui/mask_tools.hpp"
#include "apps/gui/views2d/tile_cache.hpp"
#include "image/image.hpp"

class QCheckBox;
class QComboBox;
class QContextMenuEvent;
class QEvent;
class QFrame;
class QGraphicsEllipseItem;
class QGraphicsPathItem;
class QGraphicsRectItem;
class QKeyEvent;
class QSlider;
class QSpinBox;
class QToolButton;
class QGraphicsPixmapItem;
class QGraphicsScene;
class QGraphicsSimpleTextItem;
class QMouseEvent;
class QResizeEvent;
class QWheelEvent;

namespace alphashape {
struct Camera;
class Chunk;
class Document;
}  // namespace alphashape

namespace alphashape::gui {

class GuiApp;
class MarkerFlagItem;

/// The active mouse tool of the Photo view.
enum class MaskTool { None, Rectangle, Scissors, Brush, Wand };

class PhotoView : public QGraphicsView {
    Q_OBJECT

public:
    explicit PhotoView(GuiApp& app, QWidget* parent = nullptr);
    ~PhotoView() override;

    /// Show `camera_id`'s frame. False when the active chunk has no such camera (or a job owns
    /// the document); the view then shows nothing. A camera whose image cannot be decoded still
    /// opens, with a message in place of the picture.
    bool set_camera(std::int32_t camera_id);
    std::int32_t camera_id() const { return camera_id_; }
    /// Forget the camera and show the "no photo selected" message (a replaced document).
    void reset_view();

    /// Number of marker flags in the scene (placed and predicted together).
    int marker_items_count() const;
    /// The scene position (a full-resolution pixel) of every marker flag, keyed by marker id.
    /// A test hook: it lets a test prove a flag sits on the pixel the document stores.
    std::vector<std::pair<std::int32_t, QPointF>> marker_flag_positions() const;
    /// True when a frame is decoded and shown.
    bool has_image() const;
    /// How many times a frame has been decoded from disk (a cache miss). Diagnostic, used by
    /// the tests to prove a re-open or a marker refresh does not decode again.
    int image_loads() const { return image_loads_; }
    /// The full-resolution frame size, or an empty size when no frame is shown.
    QSizeF image_size() const { return image_size_; }
    /// The bounded overview image of the whole frame (may be null).
    const QImage& overview() const { return overview_; }
    /// The tile cache the picture is drawn from.
    TileCache* tile_cache() const { return tile_cache_; }
    /// The pyramid level the current zoom selects (0 = full resolution).
    int current_level() const;
    /// The state of tile (tx, ty) at `level`.
    TileState tile_state(int level, int tx, int ty) const;
    /// The decoded tile, or a null image. A miss queues a decode.
    QImage tile_pixmap(int level, int tx, int ty);
    /// Block until every queued decode has been applied. Test hook.
    bool wait_until_idle(int timeout_ms = 5000);
    /// Queue a decode for every tile at the current level. Test hook.
    void request_all_tiles();

    /// Display rotation in degrees: 0, 90, 180 or 270 (other values snap to the nearest).
    int display_rotation() const { return rotation_; }
    void set_display_rotation(int degrees);
    /// Zoom shortcuts: fit, 1:1, one step in, one step out.
    void fit_image();
    void set_zoom_one_to_one();
    void zoom_in();
    void zoom_out();

    /// The result of a pick: the full-resolution pixel and the 3-D point it reprojects to.
    struct PickResult {
        QPointF pixel;
        /// The chunk-local point, when the pick could be reprojected.
        std::optional<Eigen::Vector3d> point;
        /// The marker the pick landed on, or -1.
        std::int32_t marker_id = -1;
    };
    /// Pick at a viewport position: the pixel under it and the 3-D point it reprojects to.
    PickResult pick_point(const QPoint& view_pos) const;

    /// Scene coordinates are full-resolution pixels; these exist so a caller never has to know
    /// that, and so a future display transform stays inside this class.
    QPointF scene_to_pixel(const QPointF& scene) const;
    QPointF pixel_to_scene(const QPointF& pixel) const;

    /// Create a marker with one projection at `pixel` in this camera (one undo entry).
    bool add_marker_at(const QPointF& pixel);
    /// Add (or replace) `marker_id`'s projection in this camera at `pixel`.
    bool place_marker_at(std::int32_t marker_id, const QPointF& pixel);
    /// Move `marker_id`'s projection in this camera to `pixel`; a predicted flag becomes placed.
    bool move_projection(std::int32_t marker_id, const QPointF& pixel);
    /// Remove `marker_id`'s projection in this camera. The marker itself goes when this was its
    /// last projection, so a stray click does not leave an empty marker behind.
    bool remove_projection(std::int32_t marker_id);

    /// Rebuild the flags from the document. A no-op while a job runs (the view rebuilds when
    /// the job finishes).
    void refresh();

    /// Told about a command that failed (title, message). Default: a warning box.
    using ErrorHandler = std::function<void(const QString& title, const QString& message)>;
    void set_error_handler(ErrorHandler handler);

    // --- Mask tools ------------------------------------------------------------------------

    /// Select the mouse tool. Dropping to MaskTool::None (or changing tool) discards a pending
    /// shape. The tools panel's buttons call this.
    void set_mask_tool(MaskTool tool);
    MaskTool mask_tool() const { return mask_tool_; }
    /// What a gesture does without a modifier (Shift always adds, Alt always subtracts).
    void set_mask_default_mode(MaskEditMode mode);
    MaskEditMode mask_default_mode() const { return mask_default_mode_; }
    /// Brush radius in image pixels, clamped to [kMinBrushRadius, kMaxBrushRadius]; hardness in
    /// [0, 1].
    static constexpr int kMinBrushRadius = 2;
    static constexpr int kMaxBrushRadius = 200;
    void set_brush(double radius, double hardness);
    double brush_radius() const { return brush_radius_; }
    double brush_hardness() const { return brush_hardness_; }
    /// Wand tolerance, 0 to 100, and whether the selection must be connected to the click.
    void set_wand(double tolerance, bool contiguous);
    double wand_tolerance() const { return wand_tolerance_; }
    bool wand_contiguous() const { return wand_contiguous_; }
    /// Show or hide the hatched overlay of the masked region.
    void set_mask_overlay_visible(bool visible);
    bool mask_overlay_visible() const { return overlay_visible_; }
    /// True when the overlay item currently exists in the scene.
    bool has_mask_overlay() const { return mask_item_ != nullptr; }

    /// Mask the rectangle spanned by two image pixels (corners included). Each of these
    /// gestures commits one undo entry and returns true when the mask changed.
    bool mask_rectangle(const QPointF& a, const QPointF& b, MaskEditMode mode);
    /// Paint a stroke through `points` (image pixels) with the current brush.
    bool mask_stroke(const std::vector<QPointF>& points, MaskEditMode mode);
    /// Magic wand at `pixel` with the current tolerance and contiguity.
    bool mask_wand(const QPointF& pixel, MaskEditMode mode);
    /// Intelligent scissors: add a click to the chain (the live wire from the previous click
    /// follows the image edges), then close the chain and fill it.
    bool scissors_click(const QPointF& pixel);
    bool scissors_close(MaskEditMode mode);
    /// Number of clicks in the pending chain.
    int scissors_anchor_count() const { return static_cast<int>(scissors_anchors_.size()); }
    /// The pending outline (the live wire between the clicks), in image pixels.
    std::vector<QPointF> scissors_outline() const;
    /// Esc: drop the pending scissors chain, rubber band and stroke preview.
    void cancel_pending_shape();

    // --- Display adjustment (RS-06) ----------------------------------------------------------

    /// Brightness (-255..255 grey levels) and contrast (0..4, 1 = unchanged) of the displayed
    /// photo. Stored in the camera's meta; display only. False when no camera is open or a job
    /// runs.
    bool set_display_adjust(double brightness, double contrast);
    double display_brightness() const { return brightness_; }
    double display_contrast() const { return contrast_; }
    /// The colour the displayed photo shows at full-resolution pixel (x, y) (the display pixmap
    /// is downscaled for big frames, so this maps through that scale). Test hook.
    QRgb displayed_pixel(int x, int y) const;

protected:
    void wheelEvent(QWheelEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;
    void mouseDoubleClickEvent(QMouseEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;
    void leaveEvent(QEvent* event) override;
    void contextMenuEvent(QContextMenuEvent* event) override;
    void resizeEvent(QResizeEvent* event) override;
    void drawBackground(QPainter* painter, const QRectF& rect) override;
    void scrollContentsBy(int dx, int dy) override;

private:
    /// Everything that decides what a camera's display pixmap looks like. Two frames with the
    /// same key decode to the same picture, so the cache may serve the second from the first.
    struct ImageKey {
        std::int32_t camera_id = -1;
        std::int32_t chunk_id = -1;
        QString path;
        qint64 mtime = 0;
        int width = 0;
        int height = 0;
        /// The film geometry a scanned frame is resampled through. A calibration rewrites it,
        /// so the key changes and the frame reloads.
        bool film_enabled = false;
        double film_resolution = 0.0;
        double film_size_x = 0.0;
        double film_size_y = 0.0;
        /// The per-scan film transform, flattened; empty for a digital camera.
        std::array<double, 9> film_transform{};
        bool has_film_transform = false;

        bool operator==(const ImageKey&) const = default;
    };

    /// One cached display pixmap and the full-resolution size it stands for.
    struct CachedImage {
        ImageKey key;
        QPixmap pixmap;
        QSizeF full_size;
    };

    /// Decode the camera's frame into the scene. Returns false when the camera does not exist.
    /// Serves the display pixmap from the cache when the key matches.
    bool load_image();
    /// Install the tile cache source for the current camera, read through the document.
    void install_tile_source();
    /// Cut one tile from a camera's frame inside read_document (worker thread). Every input is
    /// passed in, so the worker never reads a GUI member.
    static QImage cut_frame_tile(const GuiApp& app, std::int32_t chunk_id,
                                 std::int32_t camera_id, double brightness, double contrast,
                                 int level, int tx, int ty);
    /// The level whose cell is at least one screen pixel.
    int level_for_zoom() const;
    /// Queue decodes for the tiles the viewport shows at the current level.
    void request_visible_tiles();
    /// The scene rectangle of the whole frame.
    QRectF frame_rect() const;
    /// The display rotation as a transform about the frame centre.
    QTransform rotation_transform() const;
    /// The key for `camera` in `chunk`, or nullopt when the camera has no linked frame.
    static std::optional<ImageKey> image_key(const Document& document, const Chunk& chunk,
                                             const Camera& camera);
    /// The cached image for `key`, or nullptr. Moves the hit to the front of the LRU order.
    const CachedImage* cached_image(const ImageKey& key);
    /// Store `image` under `key`, evicting the least recently used beyond the cap.
    void store_image(ImageKey key, QPixmap pixmap, QSizeF full_size);
    /// The view scale fitInView() would choose for the current viewport, or 0 when unknown.
    double fit_scale() const;
    void clear_marker_items();
    void show_message(const QString& text);
    /// Match the surround to the theme.
    void update_background();
    void report(const QString& title, const QString& message);
    /// The flag under a viewport position, or nullptr.
    MarkerFlagItem* flag_at(const QPoint& view_pos) const;
    /// Clamp a pixel to the image rectangle (no-op without an image).
    QPointF clamp_to_image(const QPointF& pixel) const;
    /// The active chunk id, or -1.
    std::int32_t active_chunk_id() const;
    /// The lowest free default marker label ("point N") in `chunk_id`.
    std::string free_marker_label(std::int32_t chunk_id) const;
    /// True when `marker_id` has no other projection than this camera's.
    bool is_last_projection(std::int32_t chunk_id, std::int32_t marker_id) const;
    /// Markers of the active chunk with no projection in this camera, for the Place submenu.
    std::vector<std::pair<std::int32_t, QString>> unplaced_markers() const;

    // Mask tools.
    /// The working copy of this camera's mask (a new all-"use" mask when the camera has none),
    /// or nullopt (after reporting) when no edit is possible.
    std::optional<MaskEditSession> open_mask_session();
    /// Commit the session's difference as one undo entry. False when nothing changed or the
    /// command was refused (reported).
    bool commit_mask_session(const MaskEditSession& session, const QString& name);
    /// The decoded full-resolution photo (cached), or nullptr after reporting a failure.
    const Image* source_image();
    /// Rebuild the hatched overlay from the document's mask (a no-op while it is unchanged).
    void update_mask_overlay();
    /// Mode of a gesture started with `modifiers`.
    MaskEditMode mode_for(Qt::KeyboardModifiers modifiers) const;
    void update_shape_preview(const std::vector<MaskPoint>& points, bool closed,
                              MaskEditMode mode);
    void clear_shape_preview();
    void update_brush_cursor(const QPointF& scene_pos);
    void build_tools_panel();
    void sync_tools_panel();

    GuiApp& app_;
    QGraphicsScene* scene_ = nullptr;
    /// The picture is drawn by the view (drawBackground) from the tile cache, so there is no
    /// full-resolution pixmap item; this is the scene rectangle the picture occupies.
    QGraphicsRectItem* image_item_ = nullptr;
    QGraphicsSimpleTextItem* message_item_ = nullptr;
    TileCache* tile_cache_ = nullptr;
    QImage overview_;
    std::int32_t camera_id_ = -1;
    QSizeF image_size_;
    int rotation_ = 0;
    bool fit_mode_ = true;
    ErrorHandler error_handler_;

    /// Display pixmaps of the last few cameras, most recently used first.
    std::vector<CachedImage> image_cache_;
    /// Frames decoded from disk (a cache miss). Diagnostic for the tests.
    int image_loads_ = 0;

    /// Drag state: the flag being moved and where it started.
    MarkerFlagItem* drag_item_ = nullptr;
    QPointF drag_origin_;
    bool drag_moved_ = false;
    /// Pan state: the last viewport position while the hand drag is active.
    bool panning_ = false;
    QPoint pan_last_;

    // Mask tool state.
    MaskTool mask_tool_ = MaskTool::None;
    MaskEditMode mask_default_mode_ = MaskEditMode::Add;
    double brush_radius_ = 20.0;
    double brush_hardness_ = 1.0;
    double wand_tolerance_ = 20.0;
    bool wand_contiguous_ = true;
    bool overlay_visible_ = true;
    /// The decoded photo the wand and the scissors read; dropped when the frame changes.
    std::optional<Image> source_image_;
    QGraphicsPixmapItem* mask_item_ = nullptr;
    /// What the overlay was last built from: (camera, mask revision, width, height) or -1s.
    std::array<std::int64_t, 4> overlay_key_{-1, -1, -1, -1};
    QGraphicsPathItem* shape_item_ = nullptr;
    QGraphicsEllipseItem* brush_cursor_ = nullptr;
    /// The gesture in progress (mouse): the mode fixed at press, the rectangle's corner, the
    /// brush path.
    bool gesture_active_ = false;
    MaskEditMode gesture_mode_ = MaskEditMode::Add;
    QPointF gesture_origin_;
    std::vector<QPointF> brush_points_;
    std::vector<MaskPoint> scissors_anchors_;
    std::vector<MaskPoint> scissors_wire_;  ///< the live wire so far (anchors included)
    QPointF last_wire_target_;

    // Display adjustment.
    double brightness_ = 0.0;
    double contrast_ = 1.0;

    // The tools panel (a child of the viewport).
    QFrame* tools_panel_ = nullptr;
    QWidget* tools_body_ = nullptr;
    std::array<QToolButton*, 5> tool_buttons_{};
    QComboBox* mode_combo_ = nullptr;
    QSpinBox* radius_spin_ = nullptr;
    QSlider* hardness_slider_ = nullptr;
    QSlider* tolerance_slider_ = nullptr;
    QCheckBox* contiguous_check_ = nullptr;
    QCheckBox* overlay_check_ = nullptr;
    QSlider* brightness_slider_ = nullptr;
    QSlider* contrast_slider_ = nullptr;
    bool syncing_panel_ = false;
};

}  // namespace alphashape::gui
