#include "apps/gui/viewer/viewport_widget.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <QCheckBox>
#include <QColor>
#include <QComboBox>
#include <QGuiApplication>
#include <QHBoxLayout>
#include <QKeyEvent>
#include <QLabel>
#include <QLinearGradient>
#include <QMouseEvent>
#include <QPaintEvent>
#include <QPainter>
#include <QPen>
#include <QPointF>
#include <QPolygonF>
#include <QResizeEvent>
#include <QStandardItemModel>
#include <QWheelEvent>
// The class is QRhiWidget (capital R); the camel-case header is the portable spelling.
#include <QtWidgets/QRhiWidget>

#include <rhi/qrhi.h>

#include "apps/gui/app.hpp"
#include "apps/gui/theme/theme.hpp"
#include "apps/gui/theme/viewport_colors.hpp"
#include "apps/gui/workspace_model.hpp"
#include "common/commands/cloud_commands.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "model/cloud/cloud_ops.hpp"
#include "model/cloud/point_attributes.hpp"
#include "model/mesh/mesh.hpp"
#include "model/mesh/point_cloud.hpp"

namespace alphashape::gui {

namespace {

/// Platforms that cannot host a QRhi, by their QPA name. "offscreen" is the one CI and the tests
/// use and the one Qt's offscreen plugin itself reports RhiBasedRendering=false for; "minimal"
/// is the other display-less plugin Qt ships. Every real platform (cocoa, windows, xcb, wayland,
/// offscreen-with-EGL) is left to QRhiWidget, which reports through renderFailed() if the
/// device still cannot be created.
bool platform_has_rhi() {
    const QString platform = QGuiApplication::platformName();
    return platform != QLatin1String("offscreen") && platform != QLatin1String("minimal");
}

}  // namespace

/// The render canvas. It holds no state of its own: the camera and the renderer live on the
/// ViewportWidget (and the scene inside the renderer), which outlives it (the canvas is a
/// child).
///
/// No Q_OBJECT: it declares no signal or slot, and keeping moc out of this file keeps the RHI
/// headers in exactly one translation unit.
class ViewportWidget::Canvas : public QRhiWidget {
public:
    explicit Canvas(ViewportWidget& owner) : QRhiWidget(&owner), owner_(owner) {}

    void initialize(QRhiCommandBuffer* cb) override {
        static_cast<void>(cb);
        QRhiRenderTarget* target = renderTarget();
        if (target == nullptr) {
            owner_.on_render_failed(
                ViewportWidget::tr("the rendering device did not provide a render target"));
            return;
        }
        if (!owner_.renderer_.ensure(rhi(), target->renderPassDescriptor(),
                                     target->sampleCount())) {
            owner_.on_render_failed(owner_.renderer_.error());
        }
    }

    void render(QRhiCommandBuffer* cb) override {
        QRhiRenderTarget* target = renderTarget();
        if (target == nullptr) {
            return;
        }
        owner_.renderer_.render(cb, target, owner_.camera_, target->pixelSize());
        // A frame that recorded a pass is proof the device works: clear a stale failure message.
        owner_.on_render_succeeded();
    }

    void releaseResources() override { owner_.renderer_.release(); }

private:
    ViewportWidget& owner_;
};

/// The selection outline: a transparent child over the canvas. It never takes the mouse, so the
/// canvas keeps receiving the events that drive the tool. No Q_OBJECT, for the same reason as
/// the canvas.
class ViewportWidget::Overlay : public QWidget {
public:
    explicit Overlay(QWidget* parent) : QWidget(parent) {
        setAttribute(Qt::WA_TransparentForMouseEvents);
        setAttribute(Qt::WA_NoSystemBackground);
        setAttribute(Qt::WA_TranslucentBackground);
        hide();
    }

    void set_outline(const std::vector<Eigen::Vector2d>& points, const QColor& colour) {
        outline_.clear();
        for (const Eigen::Vector2d& point : points) {
            outline_ << QPointF(point.x(), point.y());
        }
        colour_ = colour;
        setVisible(outline_.size() >= 2);
        update();
    }

protected:
    void paintEvent(QPaintEvent*) override {
        if (outline_.size() < 2) {
            return;
        }
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing, true);
        QColor fill = colour_;
        fill.setAlpha(40);
        painter.setBrush(fill);
        painter.setPen(QPen(colour_, 1.5, Qt::DashLine));
        painter.drawPolygon(outline_);
    }

private:
    QPolygonF outline_;
    QColor colour_ = QColor(54, 189, 175);
};

/// The camera the Workspace selection names, if it names one of the ACTIVE chunk's cameras.
/// A camera node in another chunk would highlight an unrelated camera that happens to share the
/// id, so a selection outside the active chunk highlights nothing.
std::optional<std::int32_t> selected_camera(const WorkspaceSelection* selection,
                                            std::int32_t active_chunk_id) {
    if (selection == nullptr) {
        return std::nullopt;
    }
    for (const NodeRef& ref : selection->items()) {
        if (ref.kind == NodeKind::Camera && ref.chunk_id == active_chunk_id) {
            return ref.item_id;
        }
    }
    return std::nullopt;
}

ViewportWidget::ViewportWidget(GuiApp& app, Theme& theme, QWidget* parent)
    : QWidget(parent), app_(app), theme_(theme), mode_(theme.viewport_mode()) {
    setObjectName(QStringLiteral("viewport"));
    setMinimumSize(200, 150);
    setFocusPolicy(Qt::StrongFocus);

    if (platform_has_rhi()) {
        canvas_ = new Canvas(*this);
        canvas_->setObjectName(QStringLiteral("viewport.canvas"));
        // The canvas stays out of the focus chain: a click on it moves focus to the viewport
        // (handle_mouse_press), which is the widget that owns the shortcuts. Its keys are
        // forwarded here anyway, so nothing depends on which of the two holds focus.
        canvas_->installEventFilter(this);
        QObject::connect(canvas_, &QRhiWidget::renderFailed, this, [this]() {
            on_render_failed(tr("the graphics device could not be created"));
        });
    }

    overlay_ = new Overlay(this);
    overlay_->setObjectName(QStringLiteral("viewport.overlay"));

    // Texture controls: the layer combo and the UV overlay toggle sit top-left, the UV view
    // bottom-left. They stay hidden until the model has something to show (sync_texture_controls).
    texture_bar_ = new QWidget(this);
    texture_bar_->setObjectName(QStringLiteral("viewport.texture_bar"));
    texture_bar_->setAttribute(Qt::WA_NoMousePropagation);
    auto* bar_layout = new QHBoxLayout(texture_bar_);
    bar_layout->setContentsMargins(6, 4, 6, 4);
    bar_layout->setSpacing(8);
    texture_combo_ = new QComboBox(texture_bar_);
    texture_combo_->setObjectName(QStringLiteral("viewport.texture_mode"));
    texture_combo_->setToolTip(tr("Texture layer shown on the model"));
    texture_combo_->setAccessibleName(tr("Texture layer"));
    for (TextureViewMode mode : kTextureViewModes) {
        texture_combo_->addItem(texture_mode_label(mode), static_cast<int>(mode));
    }
    bar_layout->addWidget(texture_combo_);
    uv_toggle_ = new QCheckBox(tr("UV"), texture_bar_);
    uv_toggle_->setObjectName(QStringLiteral("viewport.uv_toggle"));
    uv_toggle_->setToolTip(tr("Show the UV layout: chart outlines, fill ratio and texel density"));
    bar_layout->addWidget(uv_toggle_);
    texture_bar_->adjustSize();
    texture_bar_->hide();
    QObject::connect(texture_combo_, &QComboBox::currentIndexChanged, this, [this](int index) {
        if (syncing_texture_controls_ || index < 0) {
            return;
        }
        const auto mode = static_cast<TextureViewMode>(texture_combo_->itemData(index).toInt());
        if (!set_texture_view_mode(mode)) {
            sync_texture_controls();
        }
    });
    QObject::connect(uv_toggle_, &QCheckBox::toggled, this, [this](bool on) {
        if (syncing_texture_controls_) {
            return;
        }
        if (!set_uv_overlay(on)) {
            sync_texture_controls();
        }
    });
    uv_view_ = new UvView(this);
    uv_view_->setAttribute(Qt::WA_NoMousePropagation);
    uv_view_->hide();

    message_ = new QLabel(this);
    message_->setObjectName(QStringLiteral("viewport.message"));
    message_->setAlignment(Qt::AlignCenter);
    message_->setWordWrap(true);
    message_->setMargin(24);
    message_->setAttribute(Qt::WA_TransparentForMouseEvents);
    message_->hide();

    QObject::connect(&theme_, &Theme::viewport_changed, this, &ViewportWidget::on_theme_changed);
    QObject::connect(&app_, &GuiApp::document_replaced, this, [this]() {
        cancel_selection_gesture();
        brush_.cancel();
        set_model_selection({});
        // The drag's chunk belongs to the old document; drop it before the
        // scene is rebuilt, so no command is pushed against the new one.
        cancel_region_drag();
        rebuild_scene();
    });
    QObject::connect(&app_, &GuiApp::active_chunk_changed, this, [this](qint32) {
        cancel_region_drag();
    });
    QObject::connect(&app_, &GuiApp::undo_changed, this, [this]() {
        // Any edit can renumber the vertices a model selection points at.
        set_model_selection({});
        rebuild_scene();
    });
    // A task changes the document without commands: after every job, whatever its outcome, the
    // scene is rebuilt. Only the job that leaves the manager idle does it (a queued follow-up
    // would relock the document).
    QObject::connect(&app_.jobs(), &JobManager::job_finished, this,
                     [this](quint64, JobManager::State, const QString&) {
                         set_model_selection({});
                         rebuild_scene();
                     });

    place_children();
    rebuild_scene();
}

ViewportWidget::~ViewportWidget() {
    // The canvas is a child and is destroyed with the widget; its resources belong to a QRhi the
    // canvas owns, so dropping them here (while that QRhi is still alive) is the safe order.
    if (canvas_ != nullptr) {
        canvas_->releaseResources();
        delete canvas_;
        canvas_ = nullptr;
    }
}

void ViewportWidget::set_selection(WorkspaceSelection* selection) {
    if (selection_ != nullptr) {
        QObject::disconnect(selection_, nullptr, this, nullptr);
    }
    selection_ = selection;
    if (selection_ != nullptr) {
        QObject::connect(selection_, &WorkspaceSelection::changed, this,
                         [this]() { reselect_camera(); });
    }
    rebuild_scene();
}

void ViewportWidget::reselect_camera() {
    // A selection change moves the highlight between frustums and nothing else: the geometry is
    // the same scene, so restyle it and re-upload only the lines rather than rebuilding the
    // scene (and re-reading the document) for a colour change.
    if (app_.jobs().busy() || renderer_.scene().lines.empty()) {
        // Nothing to restyle yet, or the document belongs to the worker: rebuild, which serves
        // the change once the job is done.
        rebuild_scene();
        return;
    }
    const std::optional<std::int32_t> camera = selected_camera(selection_, active_chunk_id());
    if (camera == last_highlight_) {
        return;
    }
    last_highlight_ = camera;
    renderer_.restyle(scene_style_for(mode_), camera, ViewportRenderer::RestyleScope::Lines);
    request_frame();
}

std::int32_t ViewportWidget::active_chunk_id() const {
    return app_.read_document(
        [](const Document& document) { return document.active_chunk_id(); });
}

void ViewportWidget::rebuild_scene() {
    if (app_.jobs().busy()) {
        // The document belongs to the worker; serve this when the job finishes.
        stale_ = true;
        return;
    }
    stale_ = false;
    BuildOptions options = options_;
    options.grid = show_grid_;
    options.axes = show_axes_;
    const SceneStyle style = scene_style_for(mode_);
    // build_scene() copies the raw arrays while the shared lock is held; everything after this
    // call (uploads, the renderer's own state) runs unlocked. Building off the GUI thread is the
    // Phase 2 follow-up: it needs the build to run on the worker against the same locked
    // snapshot, which the job manager does not provide yet.
    TextureFacts facts;
    std::shared_ptr<const UvLayout> layout;
    Scene scene = app_.read_document([&](const Document& document) {
        if (const Chunk* chunk = document.active_chunk(); chunk != nullptr) {
            facts = gui::texture_facts(*chunk);
            if (uv_overlay_on_ && facts.has_uv) {
                const Image* diffuse = texture_page_for(*chunk, TextureViewMode::Diffuse);
                const int size = diffuse != nullptr ? diffuse->width() : 2048;
                layout = std::make_shared<const UvLayout>(extract_uv_layout(chunk->model(), size));
            }
        }
        // The camera highlight is only meaningful within the active chunk (camera ids are per
        // chunk), so it is resolved against the same snapshot the scene is built from.
        options.highlight_camera = selected_camera(selection_, document.active_chunk_id());
        return build_scene(document, style, options);
    });
    last_highlight_ = options.highlight_camera;
    const bool facts_changed = !(facts == texture_facts_);
    texture_facts_ = facts;
    uv_layout_ = std::move(layout);
    if (options_.texture_view != TextureViewMode::Diffuse &&
        !texture_facts_.is_available(options_.texture_view)) {
        // The new document (or a rebuilt model) has no such layer: the scene was built with the
        // diffuse fallback, so the selection follows.
        options_.texture_view = TextureViewMode::Diffuse;
    }
    if (uv_overlay_on_ && !texture_facts_.has_uv) {
        uv_overlay_on_ = false;
    }
    sync_texture_controls();
    if (facts_changed) {
        Q_EMIT texture_view_changed();
    }
    // The region box is part of the live view while a gizmo mode is active. During a drag the
    // preview state is authoritative; otherwise the committed chunk region is read.
    if (region_mode_ != RegionGizmoMode::None || region_preview_) {
        std::optional<GizmoState> gizmo = region_preview_;
        if (!gizmo) {
            gizmo = read_region_state();
        }
        if (gizmo) {
            std::vector<SceneLineVertex> region_lines =
                preview_lines(*gizmo, region_mode_, style);
            for (const SceneLineVertex& vertex : region_lines) {
                scene.lines.push_back(vertex);
                scene.line_kinds.push_back(LineKind::Region);
                scene.line_cameras.push_back(-1);
                const Eigen::Vector3d point =
                    vertex.position.cast<double>();
                if (!scene.has_bounds) {
                    scene.bounds_min = point;
                    scene.bounds_max = point;
                    scene.has_bounds = true;
                } else {
                    scene.bounds_min = scene.bounds_min.cwiseMin(point);
                    scene.bounds_max = scene.bounds_max.cwiseMax(point);
                }
            }
        }
    }
    const bool had_bounds = scene.has_bounds;
    const Eigen::Vector3d bounds_min = scene.bounds_min;
    const Eigen::Vector3d bounds_max = scene.bounds_max;
    // Moved into the renderer, which is the only owner: the widget reads the scene back through
    // renderer_.scene(), so a rebuild never keeps a second copy alive.
    renderer_.set_scene(std::move(scene));
    renderer_.set_background(style.background_bottom);
    if (had_bounds) {
        camera_.set_scene_bounds(bounds_min, bounds_max);
        if (fit_pending_) {
            fit_pending_ = false;
            fit_scene();
            return;  // fit_scene() already requested the frame
        }
    }
    update_message();
    request_frame();
}

void ViewportWidget::refresh_scene() { rebuild_scene(); }

void ViewportWidget::on_theme_changed(ThemeMode mode) {
    mode_ = mode;
    // The theme only changes colours. Everything that came from the tokens is rewritten in
    // place and the affected vertex streams are re-uploaded; the geometry, the index buffer and
    // the texture page stay on the GPU.
    const SceneStyle style = scene_style_for(mode_);
    const Scene& scene = renderer_.scene();
    // The line stream is always restyled (grid, box and frustums are theme colours), and so are
    // the tie points; the dense cloud and the mesh only when their colours came from the theme.
    ViewportRenderer::RestyleScope scope = ViewportRenderer::RestyleScope::Lines;
    const auto add = [&scope](ViewportRenderer::RestyleScope more) {
        scope = static_cast<ViewportRenderer::RestyleScope>(
            static_cast<unsigned>(scope) | static_cast<unsigned>(more));
    };
    if (!scene.tie_points.empty() || scene.style_colours_points) {
        add(ViewportRenderer::RestyleScope::Points);
    }
    if (scene.style_colours_mesh) {
        add(ViewportRenderer::RestyleScope::Mesh);
    }
    last_highlight_ = selected_camera(selection_, active_chunk_id());
    renderer_.restyle(style, last_highlight_, scope);
    renderer_.set_background(style.background_bottom);
    update_message();
    request_frame();
}

void ViewportWidget::on_render_failed(const QString& reason) {
    render_error_ = reason;
    update_message();
    update();
}

void ViewportWidget::on_render_succeeded() {
    // A frame went through: whatever the last failure said is no longer true (the device may
    // have been re-created since, e.g. after a context loss). Only the notice is updated; no
    // repaint is requested, because a frame is being recorded right now.
    if (!render_error_.isEmpty()) {
        render_error_.clear();
        update_message();
    }
}

void ViewportWidget::update_message() {
    QString text;
    if (!render_error_.isEmpty()) {
        text = tr("3-D view unavailable: %1").arg(render_error_);
    } else if (canvas_ == nullptr) {
        text = tr("3-D view unavailable: this platform provides no graphics backend.");
    }
    message_->setText(text);
    message_->setVisible(!text.isEmpty());
    if (message_->isVisible()) {
        message_->raise();
    }
}

void ViewportWidget::place_children() {
    if (canvas_ != nullptr) {
        canvas_->setGeometry(rect());
    }
    if (overlay_ != nullptr) {
        overlay_->setGeometry(rect());
        overlay_->raise();
    }
    if (message_ != nullptr) {
        message_->setGeometry(rect());
    }
    if (texture_bar_ != nullptr) {
        texture_bar_->adjustSize();
        texture_bar_->move(8, 8);
        texture_bar_->raise();
    }
    if (uv_view_ != nullptr) {
        uv_view_->move(8, std::max(height() - uv_view_->height() - 8, 8));
        uv_view_->raise();
    }
    if (message_ != nullptr && message_->isVisible()) {
        message_->raise();
    }
}

void ViewportWidget::request_frame() {
    if (canvas_ != nullptr) {
        canvas_->update();
    }
    update();
}

int ViewportWidget::canvas_height() const {
    const int height = canvas_ != nullptr ? canvas_->height() : this->height();
    return std::max(height, 1);
}

void ViewportWidget::fit_scene() {
    if (!camera_.has_scene()) {
        return;
    }
    const int width = std::max(canvas_ != nullptr ? canvas_->width() : this->width(), 1);
    const int height = canvas_height();
    camera_.fit(static_cast<double>(width) / static_cast<double>(height));
    request_frame();
}

void ViewportWidget::toggle_projection() {
    camera_.toggle_projection();
    Q_EMIT projection_changed(camera_.orthographic());
    request_frame();
}

void ViewportWidget::set_orthographic(bool on) {
    if (camera_.orthographic() == on) {
        return;
    }
    camera_.set_orthographic(on);
    Q_EMIT projection_changed(on);
    request_frame();
}

void ViewportWidget::set_show_grid(bool on) {
    if (show_grid_ == on) {
        return;
    }
    show_grid_ = on;
    rebuild_scene();
}

void ViewportWidget::set_show_axes(bool on) {
    if (show_axes_ == on) {
        return;
    }
    show_axes_ = on;
    rebuild_scene();
}

void ViewportWidget::set_region_mode(RegionGizmoMode mode) {
    if (region_mode_ == mode) {
        return;
    }
    region_drag_.reset();
    region_preview_.reset();
    region_mode_ = mode;
    rebuild_scene();
}

std::optional<GizmoState> ViewportWidget::read_region_state() const {
    std::optional<GizmoState> state;
    static_cast<void>(app_.read_document([&](const Document& document) {
        const std::int32_t active = document.active_chunk_id();
        for (const std::shared_ptr<Chunk>& chunk : document.workspace().chunks()) {
            if (chunk != nullptr && chunk->id() == active) {
                GizmoState found;
                found.region = chunk->region();
                found.transform = chunk->transform();
                state = found;
                return;
            }
        }
    }));
    return state;
}

bool ViewportWidget::region_drag_is_current() const {
    if (!region_drag_ || region_chunk_id_ < 0) {
        return false;
    }
    return app_.read_document([this](const Document& document) {
        if (document.active_chunk_id() != region_chunk_id_) {
            return false;
        }
        for (const std::shared_ptr<Chunk>& chunk : document.workspace().chunks()) {
            if (chunk != nullptr && chunk->id() == region_chunk_id_) {
                return true;
            }
        }
        return false;
    });
}

double ViewportWidget::canvas_aspect() const {
    const int height = canvas_height();
    const int width = std::max(canvas_ != nullptr ? canvas_->width() : this->width(), 1);
    return static_cast<double>(width) / static_cast<double>(height);
}

void ViewportWidget::refresh_gizmo_preview() {
    if (region_drag_ && region_preview_) {
        // The document does not change between mouse moves, so only the region
        // overlay lines are replaced; the rest of the scene stays as built.
        renderer_.set_region_lines(
            preview_lines(*region_preview_, region_mode_, scene_style_for(mode_)));
        request_frame();
        return;
    }
    rebuild_scene();
}

bool ViewportWidget::begin_region_drag(const Eigen::Vector2d& pixel) {
    if (region_mode_ == RegionGizmoMode::None) {
        return false;
    }
    std::optional<GizmoState> state = region_preview_;
    if (!state) {
        state = read_region_state();
    }
    if (!state) {
        return false;
    }
    const int width = std::max(canvas_ != nullptr ? canvas_->width() : this->width(), 1);
    const int height = canvas_height();
    const Eigen::Matrix4d view_projection = camera_.view_projection(canvas_aspect());
    const std::optional<GizmoDrag> drag =
        begin_drag(*state, region_mode_, view_projection, width, height, pixel);
    if (!drag) {
        return false;
    }
    region_drag_ = drag;
    region_preview_ = drag->start;
    region_chunk_id_ = active_chunk_id();
    drag_view_projection_ = view_projection;
    drag_width_ = width;
    drag_height_ = height;
    dragging_ = false;
    refresh_gizmo_preview();
    return true;
}

void ViewportWidget::update_region_drag(const Eigen::Vector2d& pixel) {
    if (!region_drag_) {
        return;
    }
    if (!region_drag_is_current()) {
        cancel_region_drag();
        return;
    }
    const GizmoRay ray =
        ray_from_screen(drag_view_projection_, drag_width_, drag_height_, pixel);
    region_preview_ = update_drag(*region_drag_, ray);
    refresh_gizmo_preview();
}

bool ViewportWidget::end_region_drag() {
    if (!region_drag_) {
        return false;
    }
    if (!region_drag_is_current()) {
        cancel_region_drag();
        return false;
    }
    const GizmoDrag drag = *region_drag_;
    const GizmoState final_state = region_preview_.value_or(drag.start);
    const bool changed = drag_changed(drag, final_state);
    const std::int32_t chunk_id = region_chunk_id_;
    region_drag_.reset();
    region_preview_.reset();
    region_chunk_id_ = -1;
    bool pushed = false;
    if (changed && chunk_id >= 0) {
        try {
            app_.execute(
                make_set_chunk_transform_command(chunk_id, final_state.transform,
                                                 final_state.region));
            pushed = true;
        } catch (const std::exception&) {
            pushed = false;
        }
    }
    if (!pushed) {
        refresh_gizmo_preview();
    }
    return pushed;
}

void ViewportWidget::cancel_region_drag() {
    if (!region_drag_ && !region_preview_) {
        return;
    }
    region_drag_.reset();
    region_preview_.reset();
    region_chunk_id_ = -1;
    refresh_gizmo_preview();
}

// --- Texture view -------------------------------------------------------------------

bool ViewportWidget::set_texture_view_mode(TextureViewMode mode) {
    if (mode != TextureViewMode::Diffuse && !texture_facts_.is_available(mode)) {
        return false;
    }
    if (options_.texture_view == mode) {
        return true;
    }
    options_.texture_view = mode;
    rebuild_scene();
    sync_texture_controls();
    Q_EMIT texture_view_changed();
    return true;
}

bool ViewportWidget::set_uv_overlay(bool on) {
    if (on && !texture_facts_.has_uv) {
        return false;
    }
    if (uv_overlay_on_ == on) {
        return true;
    }
    uv_overlay_on_ = on;
    if (!on) {
        uv_layout_.reset();
    }
    rebuild_scene();
    sync_texture_controls();
    Q_EMIT texture_view_changed();
    return true;
}

void ViewportWidget::sync_texture_controls() {
    if (texture_bar_ == nullptr) {
        return;
    }
    syncing_texture_controls_ = true;
    auto* model = qobject_cast<QStandardItemModel*>(texture_combo_->model());
    for (TextureViewMode mode : kTextureViewModes) {
        const int index = static_cast<int>(mode);
        if (model != nullptr && model->item(index) != nullptr) {
            // Diffuse stays selectable even for an untextured model: it is the default view.
            model->item(index)->setEnabled(mode == TextureViewMode::Diffuse ||
                                           texture_facts_.is_available(mode));
        }
    }
    texture_combo_->setCurrentIndex(static_cast<int>(options_.texture_view));
    uv_toggle_->setEnabled(texture_facts_.has_uv);
    uv_toggle_->setChecked(uv_overlay_on_);
    syncing_texture_controls_ = false;

    texture_bar_->setVisible(texture_facts_.any());
    uv_view_->set_layout(uv_layout_);
    uv_view_->setVisible(uv_overlay_on_ && uv_layout_ != nullptr);
    place_children();
}

// --- Point-cloud display and tools ------------------------------------------------

void ViewportWidget::set_cloud_render_mode(PointCloudRenderMode mode) {
    if (options_.cloud_mode == mode) {
        return;
    }
    options_.cloud_mode = mode;
    rebuild_scene();
}

void ViewportWidget::set_cloud_tool(CloudTool tool) {
    if (cloud_tool_ == tool) {
        return;
    }
    cancel_selection_gesture();
    brush_.cancel();
    cloud_tool_ = tool;
    if (tool == CloudTool::None) {
        unsetCursor();
    } else {
        setCursor(Qt::CrossCursor);
    }
}

void ViewportWidget::set_brush_class(std::uint8_t class_value) {
    if (class_value < kPointClassCount) {
        brush_options_.class_value = class_value;
    }
}

void ViewportWidget::set_brush_radius_px(double pixels) {
    if (pixels > 0.0) {
        brush_options_.radius_px = pixels;
    }
}

void ViewportWidget::set_model_selection(std::vector<std::uint8_t> flags) {
    if (flags == model_selection_) {
        return;
    }
    model_selection_ = std::move(flags);
    Q_EMIT model_selection_changed();
}

bool ViewportWidget::begin_brush_stroke(bool erase, bool constant_size) {
    if (brush_.active() || app_.jobs().busy()) {
        return false;
    }
    BrushOptions options = brush_options_;
    options.erase = erase;
    options.constant_size = constant_size;
    std::int32_t chunk_id = -1;
    try {
        app_.read_document([&](const Document& document) {
            const Chunk* chunk = active_chunk_of_document(document);
            if (chunk == nullptr || chunk->point_cloud().points.empty()) {
                return;
            }
            brush_.begin(chunk->point_cloud(), options);
            chunk_id = chunk->id();
        });
    } catch (const std::exception&) {
        brush_.cancel();
        return false;
    }
    brush_chunk_id_ = chunk_id;
    return brush_.active();
}

std::size_t ViewportWidget::brush_dab(const Eigen::Vector3d& hit, double world_radius) {
    if (!brush_.active()) {
        return 0;
    }
    std::size_t changed = 0;
    try {
        app_.read_document([&](const Document& document) {
            const Chunk* chunk = active_chunk_of_document(document);
            if (chunk != nullptr && chunk->id() == brush_chunk_id_) {
                changed = brush_.dab(chunk->point_cloud(), hit, world_radius);
            }
        });
    } catch (const std::exception&) {
        brush_.cancel();
        return 0;
    }
    return changed;
}

bool ViewportWidget::brush_dab_at_pixel(const Eigen::Vector2d& pixel) {
    if (!brush_.active()) {
        return false;
    }
    const int width = std::max(canvas_ != nullptr ? canvas_->width() : this->width(), 1);
    const int height = canvas_height();
    const Eigen::Matrix4d view_projection = camera_.view_projection(canvas_aspect());
    bool picked = false;
    try {
        app_.read_document([&](const Document& document) {
            const Chunk* chunk = active_chunk_of_document(document);
            if (chunk == nullptr || chunk->id() != brush_chunk_id_) {
                return;
            }
            const PointCloud& cloud = chunk->point_cloud();
            PickedPoint hit;
            if (!pick_nearest_to_pixel(cloud.points, view_projection, width, height, pixel,
                                       brush_.options().radius_px, &hit)) {
                return;
            }
            const double radius =
                brush_.radius_for(view_projection, width, height, hit.position);
            brush_.dab(cloud, hit.position, radius);
            picked = true;
        });
    } catch (const std::exception&) {
        brush_.cancel();
        return false;
    }
    return picked;
}

bool ViewportWidget::end_brush_stroke() {
    if (!brush_.active()) {
        return false;
    }
    std::unique_ptr<AbstractCommand> command = brush_.end(brush_chunk_id_);
    brush_chunk_id_ = -1;
    if (command == nullptr) {
        return false;
    }
    try {
        app_.execute(std::move(command));
    } catch (const std::exception&) {
        return false;
    }
    return true;
}

bool ViewportWidget::begin_selection_gesture(const Eigen::Vector2d& pixel) {
    if (cloud_tool_ != CloudTool::Rectangle && cloud_tool_ != CloudTool::Lasso) {
        return false;
    }
    gesture_.assign(1, pixel);
    if (cloud_tool_ == CloudTool::Rectangle) {
        gesture_.push_back(pixel);
    }
    gesture_active_ = true;
    return true;
}

void ViewportWidget::update_selection_gesture(const Eigen::Vector2d& pixel) {
    if (!gesture_active_) {
        return;
    }
    if (cloud_tool_ == CloudTool::Rectangle) {
        gesture_[1] = pixel;
    } else if (gesture_.empty() || (gesture_.back() - pixel).norm() >= 2.0) {
        gesture_.push_back(pixel);
    }
    if (overlay_ != nullptr) {
        const SceneStyle style = scene_style_for(mode_);
        overlay_->set_outline(cloud_tool_ == CloudTool::Rectangle
                                  ? rect_polygon(gesture_[0], gesture_[1])
                                  : gesture_,
                              QColor::fromRgbF(style.selection.x(),
                                               style.selection.y(),
                                               style.selection.z()));
    }
}

void ViewportWidget::cancel_selection_gesture() {
    gesture_active_ = false;
    gesture_.clear();
    if (overlay_ != nullptr) {
        overlay_->set_outline({}, QColor());
    }
}

bool ViewportWidget::end_selection_gesture(cloud::SelectCombine mode) {
    if (!gesture_active_) {
        return false;
    }
    const std::vector<Eigen::Vector2d> outline =
        cloud_tool_ == CloudTool::Rectangle && gesture_.size() == 2
            ? rect_polygon(gesture_[0], gesture_[1])
            : gesture_;
    cancel_selection_gesture();
    if (outline.size() < 3 || app_.jobs().busy()) {
        return false;
    }
    const int width = std::max(canvas_ != nullptr ? canvas_->width() : this->width(), 1);
    const int height = canvas_height();
    const Eigen::Matrix4d view_projection = camera_.view_projection(canvas_aspect());

    std::int32_t chunk_id = -1;
    bool on_points = false;
    std::vector<std::uint8_t> selected;
    try {
        app_.read_document([&](const Document& document) {
            const Chunk* chunk = active_chunk_of_document(document);
            if (chunk == nullptr) {
                return;
            }
            const PointCloud& dense = chunk->point_cloud();
            if (!dense.points.empty()) {
                const std::vector<std::uint8_t> hits =
                    select_in_screen_polygon(dense.points, view_projection, width, height, outline);
                selected = cloud::combine_selection(dense, hits, mode);
                on_points = true;
                chunk_id = chunk->id();
                return;
            }
            const Mesh& mesh = chunk->model();
            if (!mesh.vertices.empty()) {
                const std::vector<std::uint8_t> hits = select_in_screen_polygon(
                    mesh.vertices, view_projection, width, height, outline);
                selected = combine_flags(model_selection_, hits, mode);
                chunk_id = chunk->id();
            }
        });
    } catch (const std::exception&) {
        return false;
    }
    if (chunk_id < 0) {
        return false;
    }
    const bool any = std::any_of(selected.begin(), selected.end(),
                                 [](std::uint8_t flag) { return flag != 0; });
    if (!on_points) {
        set_model_selection(any ? std::move(selected) : std::vector<std::uint8_t>());
        return true;
    }
    try {
        app_.execute(make_set_point_selection_command(
            chunk_id, any ? std::move(selected) : std::vector<std::uint8_t>()));
    } catch (const std::exception&) {
        return false;
    }
    return true;
}

bool ViewportWidget::cloud_tool_press(const Eigen::Vector2d& pixel) {
    if (cloud_tool_ == CloudTool::Brush) {
        const Qt::KeyboardModifiers modifiers = QGuiApplication::keyboardModifiers();
        if (begin_brush_stroke(modifiers.testFlag(Qt::ShiftModifier),
                               modifiers.testFlag(Qt::ControlModifier))) {
            static_cast<void>(brush_dab_at_pixel(pixel));
        }
        return true;
    }
    if (cloud_tool_ == CloudTool::Rectangle || cloud_tool_ == CloudTool::Lasso) {
        static_cast<void>(begin_selection_gesture(pixel));
        return true;
    }
    return false;
}

void ViewportWidget::handle_mouse_press(const QPoint& position, Qt::MouseButton button) {
    last_mouse_ = position;
    setFocus(Qt::MouseFocusReason);
    if (button == Qt::LeftButton && cloud_tool_ != CloudTool::None) {
        // An active cloud tool owns the left button, as the region gizmo does.
        static_cast<void>(cloud_tool_press(
            Eigen::Vector2d(static_cast<double>(position.x()), static_cast<double>(position.y()))));
        dragging_ = false;
        drag_button_ = Qt::NoButton;
        return;
    }
    if (button == Qt::LeftButton && region_mode_ != RegionGizmoMode::None) {
        // The gizmo owns the left button while a mode is active: a miss deliberately does
        // nothing, so a stray drag cannot orbit the frozen view.
        static_cast<void>(begin_region_drag(
            Eigen::Vector2d(static_cast<double>(position.x()), static_cast<double>(position.y()))));
        dragging_ = false;
        drag_button_ = Qt::NoButton;
        return;
    }
    dragging_ = true;
    drag_button_ = button;
    // Keep the keyboard with the view: a click that landed on the canvas forwards here from the
    // event filter, but moving focus explicitly (rather than letting the canvas take it) means
    // the shortcuts keep working whichever child received the press.
}

void ViewportWidget::handle_mouse_move(const QPoint& position, Qt::MouseButtons buttons) {
    if (region_drag_) {
        update_region_drag(
            Eigen::Vector2d(static_cast<double>(position.x()), static_cast<double>(position.y())));
        return;
    }
    if (brush_.active() || gesture_active_) {
        const Eigen::Vector2d pixel(static_cast<double>(position.x()),
                                    static_cast<double>(position.y()));
        if (brush_.active()) {
            static_cast<void>(brush_dab_at_pixel(pixel));
        } else {
            update_selection_gesture(pixel);
        }
        return;
    }
    if (!dragging_) {
        return;
    }
    const QPoint delta = position - last_mouse_;
    last_mouse_ = position;
    if (delta.isNull()) {
        return;
    }
    // Defaults: left orbits, right and middle pan. The navigation preferences move the
    // bindings: terrain bindings give left to pan and right to orbit, and swapping the left
    // button flips whatever it does.
    const Preferences& prefs = app_.preferences();
    const bool left_pans = prefs.terrain_bindings != prefs.swap_left_button;
    bool pan = drag_button_ == Qt::MiddleButton || (buttons & Qt::MiddleButton) != 0;
    if (drag_button_ == Qt::RightButton) {
        pan = !prefs.terrain_bindings;
    } else if (drag_button_ == Qt::LeftButton) {
        pan = left_pans;
    }
    if (pan) {
        camera_.pan(static_cast<double>(delta.x()), static_cast<double>(delta.y()),
                    canvas_height());
    } else {
        camera_.orbit(static_cast<double>(delta.x()), static_cast<double>(delta.y()));
    }
    request_frame();
}

void ViewportWidget::handle_wheel(int angle_delta) {
    if (region_drag_) {
        return;  // the projection stays fixed for the whole drag
    }
    // One wheel notch (120 units) is one dolly step; a trackpad sends fractions of that.
    camera_.dolly(static_cast<double>(angle_delta) / 120.0 * app_.preferences().wheel_step);
    request_frame();
}

void ViewportWidget::handle_key(int key) {
    if (region_drag_) {
        // The projection is frozen for the whole drag, so no view shortcut may
        // disturb it. Escape is the only key that still acts: it cancels.
        if (key == Qt::Key_Escape) {
            cancel_region_drag();
        }
        return;
    }
    switch (key) {
        case Qt::Key_Escape:
            cancel_region_drag();
            cancel_selection_gesture();
            brush_.cancel();
            break;
        case Qt::Key_F:
            fit_scene();
            break;
        case Qt::Key_5:
        case Qt::Key_P:
            toggle_projection();
            break;
        default:
            break;
    }
}

void ViewportWidget::keyPressEvent(QKeyEvent* event) {
    // The viewport is focusable in its own right (and takes focus on a click), so keys arrive
    // here; the canvas forwards its keys through the event filter to the same handle_key(). One
    // switch, two entry points.
    switch (event->key()) {
        case Qt::Key_Escape:
        case Qt::Key_F:
        case Qt::Key_5:
        case Qt::Key_P:
            handle_key(event->key());
            event->accept();
            return;
        default:
            break;
    }
    QWidget::keyPressEvent(event);
}

bool ViewportWidget::eventFilter(QObject* watched, QEvent* event) {
    if (watched != canvas_) {
        return QWidget::eventFilter(watched, event);
    }
    switch (event->type()) {
        case QEvent::MouseButtonPress: {
            auto* mouse = static_cast<QMouseEvent*>(event);
            if (mouse->button() == Qt::LeftButton || mouse->button() == Qt::RightButton ||
                mouse->button() == Qt::MiddleButton) {
                handle_mouse_press(mouse->position().toPoint(), mouse->button());
            }
            return false;
        }
        case QEvent::MouseMove: {
            auto* mouse = static_cast<QMouseEvent*>(event);
            handle_mouse_move(mouse->position().toPoint(), mouse->buttons());
            return false;
        }
        case QEvent::MouseButtonRelease: {
            auto* mouse = static_cast<QMouseEvent*>(event);
            if (mouse->button() == Qt::LeftButton && region_drag_) {
                static_cast<void>(end_region_drag());
            }
            if (mouse->button() == Qt::LeftButton && brush_.active()) {
                static_cast<void>(end_brush_stroke());
            }
            if (mouse->button() == Qt::LeftButton && gesture_active_) {
                const Qt::KeyboardModifiers modifiers = mouse->modifiers();
                cloud::SelectCombine combine = cloud::SelectCombine::Replace;
                if (modifiers.testFlag(Qt::ShiftModifier)) {
                    combine = cloud::SelectCombine::Add;
                } else if (modifiers.testFlag(Qt::ControlModifier)) {
                    combine = cloud::SelectCombine::Subtract;
                }
                static_cast<void>(end_selection_gesture(combine));
            }
            dragging_ = false;
            drag_button_ = Qt::NoButton;
            return false;
        }
        case QEvent::Wheel: {
            auto* wheel = static_cast<QWheelEvent*>(event);
            handle_wheel(wheel->angleDelta().y());
            return true;
        }
        case QEvent::KeyPress: {
            auto* key = static_cast<QKeyEvent*>(event);
            switch (key->key()) {
                case Qt::Key_Escape:
                case Qt::Key_F:
                case Qt::Key_5:
                case Qt::Key_P:
                    handle_key(key->key());
                    return true;
                default:
                    break;
            }
            // Anything else (Tab, mnemonics) goes on to the normal focus handling.
            return false;
        }
        default:
            break;
    }
    return QWidget::eventFilter(watched, event);
}

void ViewportWidget::resizeEvent(QResizeEvent* event) {
    QWidget::resizeEvent(event);
    place_children();
    // The camera derives its aspect from the canvas size on every frame, so the projection
    // stays correct on a resize without any state of its own. The framing is deliberately NOT
    // re-fit here: a resize must not throw away an orbit or a zoom the user chose.
    request_frame();
}

void ViewportWidget::paintEvent(QPaintEvent*) {
    const bool dark = mode_ == ThemeMode::Dark;
    QPainter painter(this);
    QLinearGradient gradient(0, 0, 0, height());
    namespace vc = viewport_colors;
    gradient.setColorAt(0.0, QColor(dark ? vc::dark::background : vc::light::background));
    gradient.setColorAt(1.0, QColor(dark ? vc::dark::gradient_to : vc::light::gradient_to));
    painter.fillRect(rect(), gradient);
}

}  // namespace alphashape::gui
