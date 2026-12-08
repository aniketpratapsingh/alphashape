#pragma once

// ViewportWidget: the 3-D view in the centre of the main window.
//
// Two layers, deliberately separable:
//   * CameraController (viewer/camera_controller.hpp) - the orbit camera, pure math, unit-tested.
//   * ViewportRenderer (viewer/viewport_renderer.hpp) - Scene -> QRhi draw calls.
// ViewportWidget owns both, plus the Scene rebuild rule and the input handling.
//
// THE CANVAS IS OPTIONAL. The canvas is a QRhiWidget, which needs a platform that offers
// RHI-based rendering. The offscreen QPA plugin (CI, the GUI tests, --offscreen-smoke) reports
// that it does not, and warns if a QRhiWidget is created at all, so the canvas is only created
// when the platform can provide one. Without it the widget paints the theme's gradient plus a
// plain message - which is also what it shows when the canvas reports renderFailed(). No code
// path here can crash because there is no GPU.
//
// REFRESH RULE (same as the panes): the document is never read while a job runs. Rebuilds are
// requested on job_finished, document_replaced and undo_changed; a request during a job only
// marks the scene stale, and the rebuild happens when the manager goes idle.
//
// Rendering is on demand: no timer runs. update() is called only when the scene, the camera, the
// view options or the theme changed.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include <QPoint>
#include <QString>
#include <QWidget>

#include "apps/gui/theme/theme_mode.hpp"
#include "apps/gui/viewer/camera_controller.hpp"
#include "apps/gui/viewer/cloud_tools.hpp"
#include "apps/gui/viewer/region_gizmo.hpp"
#include "apps/gui/viewer/scene.hpp"
#include "apps/gui/viewer/texture_tools.hpp"
#include "apps/gui/viewer/uv_view.hpp"
#include "apps/gui/viewer/viewport_renderer.hpp"

QT_BEGIN_NAMESPACE
class QCheckBox;
class QComboBox;
class QKeyEvent;
class QLabel;
class QPaintEvent;
class QResizeEvent;
QT_END_NAMESPACE

namespace alphashape::gui {

class GuiApp;
class Theme;
class WorkspaceSelection;

/// The viewport tools that act on the cloud or the model: a rectangle or lasso selection, and
/// the classification brush. While one is active the left button belongs to it.
enum class CloudTool : std::uint8_t { None, Rectangle, Lasso, Brush };

class ViewportWidget : public QWidget {
    Q_OBJECT

public:
    /// `app` supplies the document and the job manager; `theme` the canvas colours.
    ViewportWidget(GuiApp& app, Theme& theme, QWidget* parent = nullptr);
    ~ViewportWidget() override;

    /// The theme mode the canvas is drawn in right now ("View > Viewport background").
    ThemeMode canvas_mode() const { return mode_; }

    /// True when a QRhiWidget canvas could be created on this platform.
    bool rendering_available() const { return canvas_ != nullptr; }

    CameraController& camera() { return camera_; }
    const CameraController& camera() const { return camera_; }

    /// What the last frame drew (zeros until one was rendered).
    const ViewportRenderer::Stats& stats() const { return renderer_.stats(); }
    /// Why the canvas could not render; empty when it can.
    QString render_error() const { return render_error_; }
    /// Backend the canvas runs on ("Metal", "Vulkan", ... or "none").
    QString backend_name() const { return renderer_.backend_name(); }

    void fit_scene();
    void toggle_projection();
    void set_orthographic(bool on);

    /// Grid and axes toggles (both default on).
    void set_show_grid(bool on);
    void set_show_axes(bool on);
    bool show_grid() const { return show_grid_; }
    bool show_axes() const { return show_axes_; }

    /// The Workspace selection: a selected camera is drawn in the highlight colour.
    void set_selection(WorkspaceSelection* selection);

    /// True when the built scene has neither points nor a mesh (an empty or unaligned chunk).
    bool scene_is_empty() const { return renderer_.scene().empty(); }
    /// The scene the renderer holds. There is exactly one: the widget does not keep a second
    /// copy, so a rebuild moves the fresh scene into the renderer instead of duplicating it.
    const Scene& scene() const { return renderer_.scene(); }

    /// Rebuild the scene from the document now (a no-op while a job runs: it marks the scene
    /// stale instead). Call it when the document changed without a job.
    void refresh_scene();
    bool scene_stale() const { return stale_; }

    /// Request one frame: the canvas renders on its next paint, the placeholder repaints now.
    void request_frame();

    // --- Region gizmo (WP-14.15) -----------------------------------------------------------

    /// Select Move / Resize / Rotate, or None to return to camera-only input. Switching modes
    /// cancels an in-progress drag without pushing a command.
    void set_region_mode(RegionGizmoMode mode);
    RegionGizmoMode region_mode() const { return region_mode_; }

    /// True while a region drag owns the left button. The camera is frozen for its duration.
    bool region_drag_active() const { return region_drag_.has_value(); }

    /// Programmatic entry points, in widget pixels. The mouse handlers call these too, so the
    /// tests drive exactly the production path without synthesising events.
    bool begin_region_drag(const Eigen::Vector2d& pixel);
    void update_region_drag(const Eigen::Vector2d& pixel);
    /// Release: push at most one command. True when one was pushed.
    bool end_region_drag();
    /// Escape: drop the in-progress edit and restore the original box; no command.
    void cancel_region_drag();

    // --- Texture view (WP texture tools) --------------------------------------------------

    /// Which texture layer a textured model shows (Diffuse by default). A layer the model has no
    /// page for is refused (returns false) and the mode stays. Rebuilds the scene.
    bool set_texture_view_mode(TextureViewMode mode);
    TextureViewMode texture_view_mode() const { return options_.texture_view; }
    /// What the active model offers, as of the last scene build.
    const TextureFacts& texture_facts() const { return texture_facts_; }

    /// Show the 2-D UV overlay (charts, fill ratio, overlap warning, texel-density heat map).
    /// Refused (false) when the model has no UV layout.
    bool set_uv_overlay(bool on);
    bool uv_overlay() const { return uv_overlay_on_; }
    /// The layout statistics the overlay shows; null while the overlay is off.
    const UvLayout* uv_layout() const { return uv_layout_.get(); }

    // --- Point-cloud display and tools --------------------------------------------

    /// How the dense cloud is coloured (default Colors). Rebuilds the scene.
    void set_cloud_render_mode(PointCloudRenderMode mode);
    PointCloudRenderMode cloud_render_mode() const { return options_.cloud_mode; }

    /// Select the active viewport tool. Switching drops any gesture or stroke in progress.
    void set_cloud_tool(CloudTool tool);
    CloudTool cloud_tool() const { return cloud_tool_; }

    /// The brush's class (0..17) and screen radius (pixels, > 0).
    void set_brush_class(std::uint8_t class_value);
    std::uint8_t brush_class() const { return brush_options_.class_value; }
    void set_brush_radius_px(double pixels);
    double brush_radius_px() const { return brush_options_.radius_px; }

    /// Brush stroke. begin -> any number of dabs -> end; the end pushes ONE command (one undo
    /// entry for the stroke). The mouse handlers call these, and so can a test: brush_dab() takes
    /// a hit in chunk-local coordinates directly, standing in for the pick.
    bool begin_brush_stroke(bool erase, bool constant_size);
    /// Paint a sphere of `world_radius` round `hit`; returns the points that changed class.
    std::size_t brush_dab(const Eigen::Vector3d& hit, double world_radius);
    /// Pick the dense point nearest the eye under `pixel` and dab there with the brush's screen
    /// radius projected to the picked depth. False when nothing is under the cursor.
    bool brush_dab_at_pixel(const Eigen::Vector2d& pixel);
    /// True when a command was pushed.
    bool end_brush_stroke();
    bool brush_stroke_active() const { return brush_.active(); }

    /// Rectangle / lasso gesture in widget pixels. begin/update collect the outline, end applies
    /// it: the points (or, with no cloud, the model vertices) inside become the selection,
    /// combined with the current one per `mode`. True when the selection changed.
    bool begin_selection_gesture(const Eigen::Vector2d& pixel);
    void update_selection_gesture(const Eigen::Vector2d& pixel);
    bool end_selection_gesture(cloud::SelectCombine mode);
    void cancel_selection_gesture();
    bool selection_gesture_active() const { return gesture_active_; }

    /// Vertex selection of the active model (one flag per vertex; empty = nothing). Set by the
    /// selection tools when the chunk has no point cloud; consumed by the Model menu. It is view
    /// state, not part of the document, so it is dropped whenever the document changes.
    const std::vector<std::uint8_t>& model_selection() const { return model_selection_; }
    void set_model_selection(std::vector<std::uint8_t> flags);

Q_SIGNALS:
    /// The model vertex selection changed.
    void model_selection_changed();
    /// The projection changed (the View menu keeps its checkable entry in step).
    void projection_changed(bool orthographic);
    /// The texture view mode or the UV overlay changed, or the model's texture layers did.
    void texture_view_changed();

protected:
    void paintEvent(QPaintEvent* event) override;
    void resizeEvent(QResizeEvent* event) override;
    bool eventFilter(QObject* watched, QEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;

private:
    /// The QRhiWidget canvas. Defined in the .cpp, the only file that needs the RHI headers.
    class Canvas;
    /// Transparent child that draws the selection outline over the canvas.
    class Overlay;

    void rebuild_scene();
    /// Bring the combo, the overlay toggle and the UV view in line with texture_facts_.
    void sync_texture_controls();
    /// Update the camera highlight after the Workspace selection changed: a colour-only change,
    /// so it restyles the existing scene instead of rebuilding it.
    void reselect_camera();
    std::int32_t active_chunk_id() const;
    void place_children();
    void update_message();
    void on_render_failed(const QString& reason);
    void on_render_succeeded();
    void on_theme_changed(ThemeMode mode);
    void handle_mouse_press(const QPoint& position, Qt::MouseButton button);
    /// True when the cloud tool took the press (it owns the left button while one is active).
    bool cloud_tool_press(const Eigen::Vector2d& pixel);
    void handle_mouse_move(const QPoint& position, Qt::MouseButtons buttons);
    void handle_wheel(int angle_delta);
    void handle_key(int key);
    int canvas_height() const;
    /// The active chunk's region and transform, or nullopt when there is no chunk.
    std::optional<GizmoState> read_region_state() const;
    /// True while the drag's chunk is still the active chunk of the current
    /// document. A drag whose chunk disappeared or is no longer active is
    /// dropped without pushing a command.
    bool region_drag_is_current() const;
    double canvas_aspect() const;
    /// Rebuild so the preview box (or the committed box) is in the scene.
    void refresh_gizmo_preview();

    GuiApp& app_;
    Theme& theme_;
    ThemeMode mode_;
    CameraController camera_;
    ViewportRenderer renderer_;
    BuildOptions options_;
    /// What the last build highlighted, so a selection change that alters nothing is a no-op.
    std::optional<std::int32_t> last_highlight_;

    Canvas* canvas_ = nullptr;
    QLabel* message_ = nullptr;
    WorkspaceSelection* selection_ = nullptr;
    QString render_error_;

    bool show_grid_ = true;
    bool show_axes_ = true;
    bool stale_ = false;
    /// Frame the scene once, the first time it has something in it.
    bool fit_pending_ = true;
    QPoint last_mouse_;
    bool dragging_ = false;
    Qt::MouseButton drag_button_ = Qt::NoButton;

    CloudTool cloud_tool_ = CloudTool::None;
    ClassBrush brush_;
    BrushOptions brush_options_;
    std::int32_t brush_chunk_id_ = -1;
    Overlay* overlay_ = nullptr;

    TextureFacts texture_facts_;
    bool uv_overlay_on_ = false;
    std::shared_ptr<const UvLayout> uv_layout_;
    QWidget* texture_bar_ = nullptr;
    QComboBox* texture_combo_ = nullptr;
    QCheckBox* uv_toggle_ = nullptr;
    UvView* uv_view_ = nullptr;
    bool syncing_texture_controls_ = false;
    bool gesture_active_ = false;
    std::vector<Eigen::Vector2d> gesture_;
    std::vector<std::uint8_t> model_selection_;

    RegionGizmoMode region_mode_ = RegionGizmoMode::None;
    std::optional<GizmoDrag> region_drag_;
    std::optional<GizmoState> region_preview_;
    /// Chunk the drag belongs to and the projection frozen at its first press.
    std::int32_t region_chunk_id_ = -1;
    Eigen::Matrix4d drag_view_projection_ = Eigen::Matrix4d::Identity();
    int drag_width_ = 0;
    int drag_height_ = 0;
};

/// The camera id (in the active chunk) the Workspace selection names, if it names one.
/// A camera node belonging to a different chunk yields nullopt: ids are per chunk.
std::optional<std::int32_t> selected_camera(const WorkspaceSelection* selection,
                                            std::int32_t active_chunk_id);

}  // namespace alphashape::gui
