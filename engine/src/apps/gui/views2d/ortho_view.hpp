#pragma once

// OrthoView: a 2-D view of the active chunk's orthomosaic (and, optionally, its DEM).
//
// The orthomosaic is a single RGBA raster on a north-up grid (Orthomosaic::raster), so the
// view is a plain QGraphicsView over a scene whose coordinates are OUTPUT CELLS: cell (col,
// row) covers scene rectangle [col, col+1) x [row, row+1). A click at scene (x, y) is therefore
// a fractional cell coordinate, which is what the seam editor and the DEM tools need.
//
// Memory. A full-resolution orthomosaic can be hundreds of millions of cells, so the view never
// holds one. It keeps a TileCache (views2d/tile_cache.hpp) that decodes only the tiles the
// viewport shows, at the pyramid level the zoom asks for, and a bounded overview image of the
// whole raster (at most TileCache::kOverviewMax on its long side) for the zoomed-out state.
// The tiles are cut from the document inside read_document() on a worker thread, so no Chunk
// pointer and no raster copy ever escapes the lock. The DEM is likewise never copied: its grey
// ramp and its hillshade are built into two bounded images while the document is held.
//
// Levels. Level 0 is the raster at full resolution, level L is the raster downsampled by 2^L.
// The view picks the smallest level whose cell is at least one screen pixel, so a zoomed-out
// view decodes a handful of coarse tiles instead of thousands of fine ones.
//
// The DEM, when shown, is drawn as a grey ramp (or a hillshade) beneath the ortho's alpha, so a
// hole in the ortho shows the height under it. The ramp is a fixed linear map from the DEM's
// valid range to 0..255; it is a display aid, not a measurement.
//
// Readouts. The status strip shows the world coordinate under the pointer and the pixel value
// there (the DEM height, or the ortho's RGB). Sampling is nearest at 1:1 and above and linear
// below, so a zoomed-out view does not alias.
//
// Testability. set_orthomosaic()/set_elevation() take the payload directly, so a test builds a
// small synthetic raster and never needs a project. wait_until_idle() blocks until every queued
// decode has been applied, and tile_pixmap()/tile_state() expose what a tile holds, so a test
// can assert on decoded pixels without a screen.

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

#include "apps/gui/viewport/basemap.hpp"
#include "apps/gui/views2d/tile_cache.hpp"
#include "common/core/chunk.hpp"
#include "model/raster/geo_raster.hpp"

class QGraphicsScene;
class QGraphicsSimpleTextItem;
class QHideEvent;
class QKeyEvent;
class QMouseEvent;
class QPainter;
class QResizeEvent;
class QShowEvent;
class QWheelEvent;

namespace alphashape::gui {

class GuiApp;

class OrthoView : public QGraphicsView {
    Q_OBJECT

public:
    /// Tile edge in output cells (the cache's tile size).
    static constexpr int kTileSize = TileCache::kTileSize;
    static constexpr double kMinZoom = 0.01;
    static constexpr double kMaxZoom = 64.0;

    explicit OrthoView(GuiApp& app, QWidget* parent = nullptr);
    ~OrthoView() override;

    /// Show `ortho` (a test hook: the reader owns the synthetic raster; the view keeps only the
    /// cache and the overview). An empty raster clears the view. Resets the zoom to fit.
    void set_orthomosaic(Orthomosaic ortho);
    /// Install a procedural source (a test hook): the reader cuts tiles on demand, so a huge
    /// synthetic raster never has to be materialised. Resets the zoom to fit.
    void set_procedural_source(const TileCache::Spec& spec, TileCache::Reader reader);
    /// Show `dem` as a grey ramp beneath the ortho, or clear it with nullopt. A test hook: the
    /// DEM is turned into two bounded images and dropped.
    void set_elevation(const std::optional<Elevation>& dem);
    /// Reload from the active chunk's active orthomosaic and elevation. A no-op while a job
    /// owns the document (the view reloads when the job finishes). While the view is hidden it
    /// releases the cache instead and marks itself stale, so a job that ends with the Ortho tab
    /// in the background does not hold a multi-gigabyte orthomosaic; the next show reloads.
    void reload_from_document();

    bool has_orthomosaic() const { return grid_.width > 0 && grid_.height > 0; }
    bool has_elevation() const { return !dem_image_.isNull(); }
    /// True when the view holds a raster (the ortho or the DEM). False after a hidden reload
    /// released it. Test hook.
    bool has_loaded_raster() const { return has_orthomosaic() || has_elevation(); }
    /// The ortho grid (metadata only; the pixels live in the cache).
    const RasterGrid& grid() const { return grid_; }
    /// The bounded overview image of the whole raster (may be null).
    const QImage& overview() const { return overview_; }
    /// The tile cache the picture is drawn from.
    TileCache* tile_cache() const { return tile_cache_; }

    /// Scene coordinates are output cells; these convert to and from the raster's grid.
    QPointF cell_to_scene(const QPointF& cell) const { return cell; }
    QPointF scene_to_cell(const QPointF& scene) const { return scene; }
    /// The fractional cell under a viewport position.
    QPointF cell_at(const QPoint& view_pos) const;
    /// The world coordinate of a (fractional) cell's centre through the grid.
    QPointF world_at(const QPointF& cell) const;
    /// The pixel readout at a cell: the DEM height, or the ortho's RGB. Empty when neither.
    QString pixel_readout(const QPointF& cell);

    /// Frame the whole raster in the viewport.
    void fit_raster();
    /// The current zoom: screen pixels per output cell.
    double zoom() const { return zoom_; }
    /// Set the zoom (clamped to [kMinZoom, kMaxZoom]) keeping `anchor` (a cell) under the same
    /// viewport position. The default anchor is the viewport centre.
    void set_zoom(double zoom, const QPointF& anchor = QPointF(-1, -1));
    /// Zoom shortcuts: fit, 1:1, one step in, one step out.
    void zoom_in();
    void zoom_out();
    void zoom_one_to_one();

    /// True when the zoom is at least 1:1, so the view samples nearest; below it, linear.
    bool linear_sampling() const { return zoom_ < 1.0; }

    /// The pyramid level the current zoom selects (0 = full resolution).
    int current_level() const;
    /// The number of tiles across and down at `level`.
    QSize tile_grid(int level) const;
    /// The state of tile (tx, ty) at `level`.
    TileState tile_state(int level, int tx, int ty) const;
    /// The decoded pixmap of tile (tx, ty) at `level`, or a null image when it is not ready.
    QImage tile_pixmap(int level, int tx, int ty);
    /// The colour the view shows at output cell (col, row): the decoded tile's pixel when the
    /// tile is ready, else transparent. Test hook.
    QRgb displayed_cell(int col, int row);

    /// Block until every queued decode has been applied (or `timeout_ms` passes). Returns true
    /// when the view is idle. Test hook; the application never calls it.
    bool wait_until_idle(int timeout_ms = 5000);
    /// True when no decode is queued or running.
    bool is_idle() const;
    /// Queue a decode for every tile at the current level (a test hook; the application only
    /// decodes the tiles the viewport shows).
    void request_all_tiles();

    /// How many tiles have been decoded since the raster was set. Diagnostic.
    int decoded_tiles() const;

    /// The DEM grey ramp or hillshade. The toggle only changes which bounded image is drawn.
    bool hillshade() const { return hillshade_; }
    void set_hillshade(bool enabled);

    /// Told about a decode failure (title, message). Default: a warning box.
    using ErrorHandler = std::function<void(const QString& title, const QString& message)>;
    void set_error_handler(ErrorHandler handler);

    /// The scene the seam editor and the DEM tools draw into (above the tiles).
    QGraphicsScene* scene() const { return scene_; }

    /// The basemap layer drawn under the ortho. Off by default; the view only fetches tiles when
    /// the layer is enabled and the chunk is georeferenced.
    BasemapLayer* basemap() const { return basemap_; }
    /// Builds the basemap tile source when the layer is first enabled.
    using BasemapSourceFactory = std::function<std::unique_ptr<BasemapTileSource>()>;
    /// Test hook: when set, the view builds its basemap source from this factory instead of the
    /// network source, so a test never opens a socket or touches the real cache directory. Pass
    /// an empty function to restore the production behaviour.
    static void set_basemap_source_factory(BasemapSourceFactory factory);
    /// Turn the basemap on or off. Enabling it builds the projection from the chunk CRS and the
    /// ortho grid; a local frame leaves it unavailable.
    void set_basemap_enabled(bool enabled);
    bool basemap_enabled() const;
    /// The projection the basemap draws through (invalid when the chunk is not georeferenced).
    const BasemapProjection& basemap_projection() const { return basemap_projection_; }
    /// True when the basemap is enabled but its last fetch failed: the view shows the chip.
    bool basemap_unavailable() const;
    /// The "unavailable" chip text, empty when the basemap is fine.
    QString basemap_chip_text() const;

Q_SIGNALS:
    /// The zoom or the visible cell rectangle changed (the seam editor redraws its overlay).
    void view_changed();
    /// A tile finished decoding (the seam editor may need to redraw over it).
    void tile_ready();
    /// The pointer moved: the world coordinate and pixel readout for the status strip.
    void readout_changed(const QString& text);

protected:
    void showEvent(QShowEvent* event) override;
    void hideEvent(QHideEvent* event) override;
    void drawBackground(QPainter* painter, const QRectF& rect) override;
    void wheelEvent(QWheelEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;
    void resizeEvent(QResizeEvent* event) override;
    void scrollContentsBy(int dx, int dy) override;

private:
    /// The ortho and DEM display state read out of the document under its lock, so no Chunk
    /// pointer escapes read_document().
    struct LoadedAssets {
        TileCache::Spec spec;
        QImage overview;
        QImage dem_ramp;
        QImage dem_hillshade;
        RasterGrid dem_grid;
        bool has_dem = false;
    };

    /// Drop the cache, the overview, the DEM images and the grid, and mark the view stale so
    /// the next show reloads.
    void release_raster();
    /// Install the cache source for the active chunk's ortho, read through the document.
    void install_document_source(std::int32_t chunk_id, const TileCache::Spec& spec,
                                 QImage overview);
    /// The level whose cell is at least one screen pixel, clamped to the cache's levels.
    int level_for_zoom() const;
    /// Queue decodes for the tiles the viewport shows at the current level.
    void request_visible_tiles();
    /// The scene rectangle of the whole raster.
    QRectF raster_rect() const;
    /// Rebuild the basemap projection from the current grid and the active chunk's CRS.
    void rebuild_basemap_projection();
    /// The tile zoom the current view zoom asks for, clamped to the provider's range.
    int basemap_zoom_for_view() const;
    /// Rebuild the projection when the view zoom has crossed into a different tile zoom level.
    void update_basemap_zoom();
    /// Draw the DEM, the overview or the tiles (the raster layers above the basemap).
    void paint_raster(QPainter* painter, const QRectF& rect);
    /// Draw the basemap attribution and the "unavailable" chip last, in device coordinates.
    void paint_basemap_overlay(QPainter* painter);
    void report(const QString& title, const QString& message);
    void emit_readout(const QPoint& view_pos);

    GuiApp& app_;
    QGraphicsScene* scene_ = nullptr;
    QGraphicsSimpleTextItem* message_item_ = nullptr;
    TileCache* tile_cache_ = nullptr;
    /// The ortho grid (metadata only).
    RasterGrid grid_;
    /// The bounded overview of the whole raster.
    QImage overview_;
    /// The DEM grid (metadata only) and its two bounded display images.
    RasterGrid dem_grid_;
    QImage dem_image_;
    QImage dem_hillshade_;
    bool hillshade_ = false;
    /// True when the view holds no raster because it was hidden; the next show reloads.
    bool stale_ = true;
    /// The level the view is showing.
    int shown_level_ = 0;
    double zoom_ = 1.0;
    ErrorHandler error_handler_;

    /// The basemap layer and the projection it draws through.
    BasemapLayer* basemap_ = nullptr;
    BasemapProjection basemap_projection_;

    /// Pan state.
    bool panning_ = false;
    QPoint pan_last_;
};

}  // namespace alphashape::gui
