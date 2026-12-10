#pragma once

// OrthoView: a 2-D view of the active chunk's orthomosaic (and, optionally, its DEM).
//
// The orthomosaic is a single RGBA raster on a north-up grid (Orthomosaic::raster), so the
// view is a plain QGraphicsView over a scene whose coordinates are OUTPUT CELLS: cell (col,
// row) covers scene rectangle [col, col+1) x [row, row+1). A click at scene (x, y) is therefore
// a fractional cell coordinate, which is what the seam editor and the DEM tools need.
//
// Tiles. A full-resolution orthomosaic can be hundreds of millions of cells, so the view never
// builds one giant pixmap. It splits the raster into fixed tiles (kTileSize cells square) and
// decodes only the tiles the viewport shows, at the pyramid level the zoom asks for. Decoding
// runs on a worker pool; until a tile arrives the view draws a flat placeholder of the tile's
// average colour, so panning never blocks. A tile is decoded from the raster the view was
// handed (a copy of the asset payload), so the worker never touches the document.
//
// Levels. The pyramid is built on demand by box-filtering the full-resolution raster: level 0
// is the raster itself, level L is the raster downsampled by 2^L. The view picks the smallest
// level whose cell is at least one screen pixel, so a zoomed-out view decodes a handful of
// coarse tiles instead of thousands of fine ones.
//
// The DEM, when shown, is drawn as a grey ramp (no hillshade) beneath the ortho's alpha, so a
// hole in the ortho shows the height under it. The ramp is a fixed linear map from the DEM's
// valid range to 0..255, built once into a bounded-size image; it is a display aid, not a
// measurement.
//
// Testability. set_orthomosaic()/set_elevation() take the payload directly, so a test builds a
// small synthetic raster and never needs a project. wait_until_idle() blocks until every
// queued decode has been applied, and tile_pixmap()/tile_state() expose what a tile holds, so
// a test can assert on decoded pixels without a screen.

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <QGraphicsView>
#include <QImage>
#include <QPointF>
#include <QRectF>
#include <QSize>
#include <QString>

#include "common/core/chunk.hpp"
#include "model/raster/geo_raster.hpp"

class QGraphicsScene;
class QGraphicsSimpleTextItem;
class QHideEvent;
class QMouseEvent;
class QPainter;
class QResizeEvent;
class QShowEvent;
class QWheelEvent;

namespace alphashape::gui {

class GuiApp;
class OrthoDecodeJob;

/// The state of one tile at the level the view is showing.
enum class TileState { Empty, Pending, Ready };

class OrthoView : public QGraphicsView {
    Q_OBJECT

public:
    /// Tile edge in output cells. 256 keeps a tile at 256 KiB for RGBA, small enough that a
    /// viewport holds a few dozen and large enough that a pan reads a handful.
    static constexpr int kTileSize = 256;
    static constexpr double kMinZoom = 0.01;
    static constexpr double kMaxZoom = 64.0;

    explicit OrthoView(GuiApp& app, QWidget* parent = nullptr);
    ~OrthoView() override;

    /// Show `ortho` (a copy is kept; the caller may drop its own). An empty raster clears the
    /// view. Resets the zoom to fit the whole raster.
    void set_orthomosaic(Orthomosaic ortho);
    /// Show `dem` as a grey ramp beneath the ortho, or clear it with nullopt.
    void set_elevation(const std::optional<Elevation>& dem);
    /// Reload from the active chunk's active orthomosaic and elevation. A no-op while a job
    /// owns the document (the view reloads when the job finishes). While the view is hidden it
    /// releases the raster instead and marks itself stale, so a job that ends with the Ortho tab
    /// in the background does not duplicate a multi-gigabyte orthomosaic; the next show reloads.
    void reload_from_document();

    bool has_orthomosaic() const { return ortho_ != nullptr && !ortho_->raster.empty(); }
    bool has_elevation() const { return dem_.has_value() && !dem_->raster.empty(); }
    /// True when the view holds a raster (the ortho or the DEM). False after a hidden reload
    /// released it. Test hook.
    bool has_loaded_raster() const { return raster_ != nullptr || dem_.has_value(); }
    /// The raster the view is showing (a copy).
    const Orthomosaic& orthomosaic() const;
    const std::optional<Elevation>& elevation() const { return dem_; }

    /// Scene coordinates are output cells; these convert to and from the raster's grid.
    QPointF cell_to_scene(const QPointF& cell) const { return cell; }
    QPointF scene_to_cell(const QPointF& scene) const { return scene; }
    /// The fractional cell under a viewport position.
    QPointF cell_at(const QPoint& view_pos) const;

    /// Frame the whole raster in the viewport.
    void fit_raster();
    /// The current zoom: screen pixels per output cell.
    double zoom() const { return zoom_; }
    /// Set the zoom (clamped to [kMinZoom, kMaxZoom]) keeping `anchor` (a cell) under the same
    /// viewport position. The default anchor is the viewport centre.
    void set_zoom(double zoom, const QPointF& anchor = QPointF(-1, -1));

    /// The pyramid level the current zoom selects (0 = full resolution).
    int current_level() const;
    /// The number of tiles across and down at `level`.
    QSize tile_grid(int level) const;
    /// The state of tile (tx, ty) at `level`.
    TileState tile_state(int level, int tx, int ty) const;
    /// The decoded pixmap of tile (tx, ty) at `level`, or a null image when it is not ready.
    QImage tile_pixmap(int level, int tx, int ty) const;
    /// The colour the view shows at output cell (col, row): the decoded tile's pixel when the
    /// tile is ready, else the placeholder. Test hook.
    QRgb displayed_cell(int col, int row) const;

    /// Block until every queued decode has been applied (or `timeout_ms` passes). Returns true
    /// when the view is idle. Test hook; the application never calls it.
    bool wait_until_idle(int timeout_ms = 5000);
    /// True when no decode is queued or running.
    bool is_idle() const;
    /// Queue a decode for every tile at the current level (a test hook; the application only
    /// decodes the tiles the viewport shows).
    void request_all_tiles();

    /// How many tiles have been decoded since the raster was set. Diagnostic.
    int decoded_tiles() const { return decoded_tiles_; }

    /// Told about a decode failure (title, message). Default: a warning box.
    using ErrorHandler = std::function<void(const QString& title, const QString& message)>;
    void set_error_handler(ErrorHandler handler);

    /// The scene the seam editor and the DEM tools draw into (above the tiles).
    QGraphicsScene* scene() const { return scene_; }

Q_SIGNALS:
    /// The zoom or the visible cell rectangle changed (the seam editor redraws its overlay).
    void view_changed();
    /// A tile finished decoding (the seam editor may need to redraw over it).
    void tile_ready();

protected:
    void showEvent(QShowEvent* event) override;
    void hideEvent(QHideEvent* event) override;
    void drawBackground(QPainter* painter, const QRectF& rect) override;
    void wheelEvent(QWheelEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;
    void resizeEvent(QResizeEvent* event) override;
    void scrollContentsBy(int dx, int dy) override;

private:
    /// One decoded tile at one level.
    struct Tile {
        QImage image;
        QRgb placeholder = 0;
        TileState state = TileState::Empty;
    };

    /// The tiles of one pyramid level, row-major.
    struct Level {
        int factor = 1;  ///< 2^level
        int width = 0;   ///< cells across at this level
        int height = 0;
        int tiles_x = 0;
        int tiles_y = 0;
        std::vector<Tile> tiles;
    };

    /// The result of one decode, posted back to the GUI thread.
    struct DecodeResult {
        int level = 0;
        int tx = 0;
        int ty = 0;
        int generation = 0;
        QImage image;
        QRgb placeholder = 0;
        bool ok = false;
    };

    /// The orthomosaic and DEM copies read out of the document under its lock, so no Chunk
    /// pointer escapes read_document().
    struct LoadedAssets {
        Orthomosaic ortho;
        std::optional<Elevation> dem;
    };

    friend class OrthoDecodeJob;

    /// Drop the raster, the DEM and every decoded tile, and mark the view stale so the next
    /// show reloads. In-flight decodes keep their own shared_ptr to the raster, so releasing
    /// here is safe; their results are dropped by the generation check in apply_result().
    void release_raster();

    /// Build the level table for the current raster (level 0 only; coarser levels are built
    /// lazily by ensure_level()).
    void rebuild_levels();
    /// The level whose cell is at least one screen pixel, clamped to the built levels.
    int level_for_zoom() const;
    /// Ensure `level` exists (builds it by box-filtering level 0).
    void ensure_level(int level);
    /// Queue decodes for the tiles the viewport shows at the current level.
    void request_visible_tiles();
    /// Apply a decode result (GUI thread).
    void apply_result(const DecodeResult& result);
    /// Decode one tile from the raster (worker thread; reads only the immutable copy).
    static DecodeResult decode_tile(const std::shared_ptr<const GeoRaster<std::uint8_t>>& raster,
                                    int level, int factor, int tx, int ty, int generation);
    /// The placeholder colour of a tile (the mean of its cells).
    static QRgb tile_placeholder(const GeoRaster<std::uint8_t>& raster, int factor, int tx,
                                 int ty);
    /// The scene rectangle of the whole raster.
    QRectF raster_rect() const;
    /// Rebuild the DEM ramp image (bounded size) from the current DEM.
    void rebuild_dem_image();
    /// The DEM ramp colour at a cell, or 0 when there is no DEM.
    QRgb dem_colour(int col, int row) const;
    /// The valid height range of the DEM (min, max), or nullopt.
    std::optional<std::pair<float, float>> dem_range() const;
    void report(const QString& title, const QString& message);
    void update_zoom_from_transform();

    GuiApp& app_;
    QGraphicsScene* scene_ = nullptr;
    QGraphicsSimpleTextItem* message_item_ = nullptr;
    /// The orthomosaic metadata and pixels, shared with the decode jobs. raster_ aliases
    /// ortho_->raster, so the pixels are held once, not twice.
    std::shared_ptr<const Orthomosaic> ortho_;
    /// The raster the decodes read, shared with the worker jobs so a tile does not copy it.
    std::shared_ptr<const GeoRaster<std::uint8_t>> raster_;
    std::optional<Elevation> dem_;
    /// True when the view holds no raster because it was hidden; the next show reloads.
    bool stale_ = true;
    /// The DEM drawn as a grey ramp, at most kDemImageMax on its long side.
    QImage dem_image_;
    std::vector<Level> levels_;
    /// The level the view is showing.
    int shown_level_ = 0;
    double zoom_ = 1.0;
    /// Bumped whenever the raster changes, so a stale decode result is dropped.
    int generation_ = 0;
    int decoded_tiles_ = 0;
    ErrorHandler error_handler_;

    /// Pan state.
    bool panning_ = false;
    QPoint pan_last_;

    /// The worker pool and the count of outstanding decodes. The pool is a pimpl so the header
    /// needs no QThreadPool include.
    struct Pool;
    std::unique_ptr<Pool> pool_;
};

}  // namespace alphashape::gui
