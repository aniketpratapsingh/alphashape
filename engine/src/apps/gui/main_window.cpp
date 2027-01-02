#include "apps/gui/main_window.hpp"

#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <filesystem>
#include <optional>
#include <utility>
#include <vector>

#include <QAction>
#include <QActionGroup>
#include <QCloseEvent>
#include <QDesktopServices>
#include <QDialog>
#include <QDockWidget>
#include <QFileDialog>
#include <QFileInfo>
#include <QKeySequence>
#include <QLabel>
#include <QMenu>
#include <QMenuBar>
#include <QPair>
#include <QProgressBar>
#include <QMessageBox>
#include <QSettings>
#include <QStackedWidget>
#include <QStatusBar>
#include <QTabWidget>
#include <QTimer>
#include <QToolButton>
#include <QUrl>
#include <QWidget>

#include "apps/gui/about_dialog.hpp"
#include "apps/gui/accessibility.hpp"
#include "apps/gui/app.hpp"
#include "apps/gui/model_tools.hpp"
#include "apps/gui/camera_group_dialog.hpp"
#include "apps/gui/components_dialog.hpp"
#include "apps/gui/dialogs/raster_calculator_dialog.hpp"
#include "apps/gui/dialogs/transform_raster_dialog.hpp"
#include "apps/gui/drop_paths.hpp"
#include "apps/gui/export_controller.hpp"
#include "apps/gui/help_browser.hpp"
#include "apps/gui/docks/console_pane.hpp"
#include "apps/gui/docks/queue_pane.hpp"
#include "apps/gui/log_pane.hpp"
#include "apps/gui/marker_tools_dialogs.hpp"
#include "apps/gui/match_graph_dialog.hpp"
#include "apps/gui/measure_dem.hpp"
#include "apps/gui/modal_hooks.hpp"
#include "apps/gui/photo_view.hpp"
#include "apps/gui/photos_pane.hpp"
#include "apps/gui/preferences_dialog.hpp"
#include "apps/gui/properties_pane.hpp"
#include "apps/gui/run_script_dialog.hpp"
#include "apps/gui/shortcuts_editor.hpp"
#include "apps/gui/sample_dialog.hpp"
#include "apps/gui/start_screen.hpp"
#include "apps/gui/transform_dialog.hpp"
#include "apps/gui/update_checker.hpp"
#include "apps/gui/update_dialog.hpp"
#include "apps/gui/update_source.hpp"
#include "apps/gui/views2d/dem_edit_tools.hpp"
#include "apps/gui/views2d/ortho_view.hpp"
#include "apps/gui/views2d/seam_editor.hpp"
#include "apps/gui/viewer/viewport_widget.hpp"
#include "apps/gui/workspace_model.hpp"
#include "apps/gui/workspace_pane.hpp"
#include "apps/gui/workflow.hpp"
#include "base/io/scratch_dir.hpp"
#include "common/core/document.hpp"
#if defined(ALPHASHAPE_USE_PROJ)
#include "apps/gui/reference_pane.hpp"
#endif
#include "base/utils/error.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/tasks/registry.hpp"

#ifndef ALPHASHAPE_GUI_VERSION
#define ALPHASHAPE_GUI_VERSION "0.0.0"
#endif

namespace alphashape::gui {

namespace {

constexpr const char* kGeometryKey = "window/geometry";
constexpr const char* kStateKey = "window/state";
/// Bump when the set of docks changes, so an old saved layout is ignored instead of misapplied.
constexpr int kLayoutVersion = 3;
constexpr const char* kRepositoryUrl = "https://github.com/aniketpratapsingh/alphashape";
constexpr const char* kProjectFilter = "alphashape projects (*.psx);;All files (*)";

QDockWidget* make_dock(QMainWindow* parent, const QString& object_name, const QString& title,
                       const QString& placeholder) {
    auto* dock = new QDockWidget(title, parent);
    dock->setObjectName(object_name);
    dock->setFeatures(QDockWidget::DockWidgetClosable | QDockWidget::DockWidgetMovable |
                      QDockWidget::DockWidgetFloatable);
    auto* label = new QLabel(placeholder, dock);
    label->setObjectName(QStringLiteral("panel.") + object_name.mid(5));
    label->setAlignment(Qt::AlignCenter);
    label->setEnabled(false);
    dock->setWidget(label);
    dock->setMinimumWidth(120);
    return dock;
}

}  // namespace

MainWindow::MainWindow(GuiApp& app, QWidget* parent)
    : QMainWindow(parent),
      app_(app),
      update_checker_(std::make_unique<UpdateChecker>(
          app.settings(), std::make_unique<NetworkUpdateSource>())) {
    setObjectName(QStringLiteral("mainWindow"));
    AccessibilityController::install_interfaces();

    unsaved_handler_ = [this](const QString& name) {
        QMessageBox box(QMessageBox::Warning, tr("Unsaved changes"),
                        tr("Save changes to \"%1\" before closing?").arg(name),
                        QMessageBox::Save | QMessageBox::Discard | QMessageBox::Cancel, this);
        box.setInformativeText(tr("Your changes will be lost if you don't save them."));
        box.setDefaultButton(QMessageBox::Save);
        switch (box.exec()) {
            case QMessageBox::Save:
                return UnsavedChoice::Save;
            case QMessageBox::Discard:
                return UnsavedChoice::Discard;
            default:
                return UnsavedChoice::Cancel;
        }
    };
    open_path_handler_ = [this]() {
        const QString start = app_.recent_files().isEmpty()
                                  ? QString()
                                  : QFileInfo(app_.recent_files().first()).absolutePath();
        return QFileDialog::getOpenFileName(this, tr("Open project"), start,
                                            tr(kProjectFilter));
    };
    save_path_handler_ = [this](const QString& suggested) {
        // A default suffix makes the dialog itself append ".psx", so its own overwrite
        // confirmation sees the real target name.
        QFileDialog dialog(this, tr("Save project"), suggested, tr(kProjectFilter));
        dialog.setAcceptMode(QFileDialog::AcceptSave);
        dialog.setDefaultSuffix(QStringLiteral("psx"));
        if (dialog.exec() != QDialog::Accepted || dialog.selectedFiles().isEmpty()) {
            return QString();
        }
        return dialog.selectedFiles().first();
    };
    cancel_jobs_handler_ = [this](const QString& task) {
        QMessageBox box(QMessageBox::Question, tr("Job running"),
                        tr("%1 is still running. Cancel it and quit?").arg(task),
                        QMessageBox::Yes | QMessageBox::No, this);
        box.setDefaultButton(QMessageBox::No);
        return box.exec() == QMessageBox::Yes;
    };
    error_handler_ = [this](const QString& title, const QString& message) {
        QMessageBox::critical(this, title, message);
    };
    confirm_handler_ = [this](const QString& title, const QString& text) {
        QMessageBox box(QMessageBox::Question, title, text,
                        QMessageBox::Yes | QMessageBox::No, this);
        box.setDefaultButton(QMessageBox::No);
        return box.exec() == QMessageBox::Yes;
    };
    submit_handler_ = [this](const std::string& task, Params params, std::int32_t chunk_id) {
        app_.jobs().submit(task, std::move(params), chunk_id);
    };

    viewport_ = new ViewportWidget(app_, app_.theme(), this);
    photo_view_ = new PhotoView(app_, this);
    ortho_view_ = new OrthoView(app_, this);
    seam_editor_ = new SeamEditor(app_, *ortho_view_, this);
    dem_edit_tools_ = new DemEditTools(app_, *ortho_view_, this);
    measure_dem_ = new MeasureDem(app_, *ortho_view_, this);
    start_screen_ = new StartScreen(app_, this);

    // Two central pages: the model/photo tabs, and the start screen that shows while no project
    // is open. A widget stack (not QML) keeps the application free of a QML runtime. The tabs
    // are page 0, so central_page() keeps its 0 = viewport / 1 = start screen meaning.
    central_tabs_ = new QTabWidget(this);
    central_tabs_->setObjectName(QStringLiteral("centralTabs"));
    central_tabs_->addTab(viewport_, tr("Model"));
    central_tabs_->addTab(photo_view_, tr("Photo"));
    central_tabs_->addTab(ortho_view_, tr("Ortho"));
    stack_ = new QStackedWidget(this);
    stack_->setObjectName(QStringLiteral("centralStack"));
    stack_->addWidget(central_tabs_);
    stack_->addWidget(start_screen_);
    setCentralWidget(stack_);

    create_docks();
    create_actions();
    create_menus();
    create_status_strip();

    // The viewport highlights a selected camera, so it follows the tree selection.
    viewport_->set_selection(selection_);

    connect(start_screen_, &StartScreen::new_requested, this, [this]() { new_project(); });
    connect(start_screen_, &StartScreen::open_requested, this, [this]() { open_project(); });
    connect(start_screen_, &StartScreen::open_path_requested, this,
            [this](const QString& path) { open_project(path); });
    connect(start_screen_, &StartScreen::add_photos_requested, this,
            [this](const QStringList& files) { new_project_from_photos(files); });
    connect(start_screen_, &StartScreen::try_sample_requested, this,
            [this]() { try_sample_project(); });
    connect(start_screen_, &StartScreen::paths_dropped, this,
            [this](const QStringList& paths) { handle_dropped_paths(paths); });
    // A double-clicked photo opens in the Photo tab.
    connect(photos_pane_, &PhotosPane::open_photo_requested, this,
            [this](qint32 camera_id) { open_photo(camera_id); });
#if defined(ALPHASHAPE_USE_PROJ)
    // "Place on photo" in the Reference pane opens the selected camera in the Photo tab.
    connect(reference_pane_, &ReferencePane::place_on_photo_requested, this,
            [this](qint32 camera_id) { open_photo(camera_id); });
    // "Show photos with this marker" filters the Photos dock to the cameras that see it.
    connect(reference_pane_, &ReferencePane::show_marker_photos_requested, this,
            [this](qint32 marker_id, const QString& label) {
                if (photos_pane_ != nullptr) {
                    photos_pane_->set_marker_filter(marker_id, label);
                }
            });
#endif

    // The start screen appears when no project is open. The command line decides the initial
    // page: an explicit --open / --new is a request for a project, not for the launcher.
    start_page_ = !app_.project_requested();
    update_central_page();

    // The basemap starts from the persisted setting. Enabling it here (rather than only on the
    // menu toggle) means a user who left it on gets it back on the next launch.
    if (ortho_view_ != nullptr) {
        ortho_view_->set_basemap_enabled(app_.preferences().basemap_enabled);
    }

    resize(1280, 800);
    apply_default_layout();
    restoreGeometry(app_.settings().value(kGeometryKey).toByteArray());
    restoreState(app_.settings().value(kStateKey).toByteArray(), kLayoutVersion);

    update_title();
    update_undo_actions();
    update_recent_menu();
    connect(&app_, &GuiApp::document_replaced, this, &MainWindow::update_title);
    connect(&app_, &GuiApp::document_replaced, this, &MainWindow::update_central_page);
    // A new project starts on the Model tab; the Photo tab belongs to the photos of the
    // project that was open when it was last used.
    connect(&app_, &GuiApp::document_replaced, this, [this]() {
        central_tabs_->setCurrentWidget(viewport_);
    });
    connect(&app_, &GuiApp::document_replaced, this, [this]() { clear_export_note(); });
    // A chunk added through the command layer (the Workspace tree, a test) is a project open,
    // so the launcher must give way to the view.
    connect(&app_, &GuiApp::undo_changed, this, &MainWindow::update_central_page);
    connect(&app_, &GuiApp::path_changed, this, &MainWindow::update_title);
    connect(&app_, &GuiApp::dirty_changed, this, [this](bool) { update_title(); });
    connect(&app_, &GuiApp::undo_changed, this, &MainWindow::update_undo_actions);
    connect(&app_, &GuiApp::recent_files_changed, this, &MainWindow::update_recent_menu);

    JobManager& jobs = app_.jobs();
    connect(&jobs, &JobManager::busy_changed, this, [this](bool) {
        update_job_ui();
        update_undo_actions();
    });
    connect(&jobs, &JobManager::job_state_changed, this,
            [this](quint64, JobManager::State) { update_job_ui(); });
    connect(&jobs, &JobManager::job_progress, this,
            [this](quint64, double percent, const QString& stage, qint64 eta_ms) {
                on_job_progress(percent, stage, eta_ms);
            });
    connect(&jobs, &JobManager::job_finished, this,
            [this](quint64 id, JobManager::State state, const QString& message) {
                const std::optional<JobManager::Job> finished = app_.jobs().job(id);
                // Whether an export already posted its own note is asked of the controller
                // rather than inferred from the task name, so this does not depend on which of
                // the two job_finished slots Qt runs first (export_controller_ is built by
                // create_menus(), which is too late to rely on connection order).
                const bool export_note =
                    export_controller_ != nullptr && export_controller_->owns_job(id);
                const QString task = finished ? finished->task : QString();
                on_job_finished(static_cast<int>(state), message, export_note,
                                task.startsWith(QStringLiteral("Export")));
            });
    connect(&jobs, &JobManager::busy_changed, this,
            [this](bool) { update_marker_actions(); });
    connect(&app_, &GuiApp::document_replaced, this,
            [this]() { update_marker_actions(); });
    connect(&app_, &GuiApp::undo_changed, this,
            [this]() { update_marker_actions(); });
    // The ortho view and its seam editor follow the document: a job that changed the ortho or
    // the seamlines layer reloads them when it ends, and an undo/redo of a seam edit redraws
    // the polylines.
    connect(&jobs, &JobManager::busy_changed, this, [this](bool busy) {
        if (!busy && ortho_view_ != nullptr) {
            ortho_view_->reload_from_document();
            if (seam_editor_ != nullptr) {
                seam_editor_->refresh();
            }
        }
    });
    connect(&app_, &GuiApp::undo_changed, this, [this]() {
        if (seam_editor_ != nullptr) {
            seam_editor_->refresh();
        }
    });
    connect(&app_, &GuiApp::document_replaced, this, [this]() {
        if (ortho_view_ != nullptr) {
            ortho_view_->reload_from_document();
        }
        if (seam_editor_ != nullptr) {
            seam_editor_->refresh();
        }
    });
    update_job_ui();
    update_marker_actions();

    // Stored key bindings, then the preferences that live in widgets.
    ShortcutTable::apply_saved(this, app_.settings());
    apply_preferences_to_ui();
    connect(&app_, &GuiApp::preferences_changed, this, &MainWindow::apply_preferences_to_ui);
    // Names, tab order, F6 / Ctrl+Tab and job announcements. Last, so every widget it names
    // already exists.
    accessibility_ = new AccessibilityController(*this, app_);

    // A silent check a few seconds after startup. It never interrupts a job and
    // only posts a status-strip notice; the throttle and opt-out are applied in
    // the checker. The delay lets a test replace the source first and keeps
    // startup snappy.
    if (update_checker_->checks_allowed(false) && update_checker_->automatic_check_due_now()) {
        QTimer::singleShot(3000, this, [this]() { check_for_updates(false); });
    }
}

MainWindow::~MainWindow() = default;

// --- Hooks -------------------------------------------------------------------------------

void MainWindow::set_update_source(std::unique_ptr<UpdateSource> source) {
    update_checker_->set_source(std::move(source));
}

void MainWindow::set_update_result_handler(UpdateResultHandler handler) {
    update_result_handler_ = std::move(handler);
}

void MainWindow::set_unsaved_handler(UnsavedHandler handler) {
    unsaved_handler_ = std::move(handler);
}
void MainWindow::set_open_path_handler(OpenPathHandler handler) {
    open_path_handler_ = std::move(handler);
}
void MainWindow::set_save_path_handler(SavePathHandler handler) {
    save_path_handler_ = std::move(handler);
}
void MainWindow::set_error_handler(ErrorHandler handler) {
    error_handler_ = std::move(handler);
}

void MainWindow::set_confirm_handler(ConfirmHandler handler) {
    confirm_handler_ = std::move(handler);
}
void MainWindow::set_submit_handler(SubmitHandler handler) {
    submit_handler_ = std::move(handler);
    if (workflow_ != nullptr) {
        workflow_->set_submit_handler(submit_handler_);
    }
}

void MainWindow::set_cancel_jobs_handler(CancelJobsHandler handler) {
    cancel_jobs_handler_ = std::move(handler);
}

void MainWindow::report_error(const QString& title, const std::exception& error) {
    error_handler_(title, QString::fromUtf8(error.what()));
}

// --- Construction ------------------------------------------------------------------------

void MainWindow::create_docks() {
    workspace_dock_ = make_dock(this, QStringLiteral("dock.workspace"), tr("Workspace"),
                                tr("Workspace"));
    properties_dock_ = make_dock(this, QStringLiteral("dock.properties"), tr("Properties"),
                                 tr("Properties"));
#if defined(ALPHASHAPE_USE_PROJ)
    reference_dock_ = make_dock(this, QStringLiteral("dock.reference"), tr("Reference"),
                                tr("Reference"));
#endif
    photos_dock_ = make_dock(this, QStringLiteral("dock.photos"), tr("Photos"), tr("Photos"));
    log_dock_ = make_dock(this, QStringLiteral("dock.log"), tr("Log"), tr("Log"));
    console_dock_ = make_dock(this, QStringLiteral("dock.console"), tr("Console"), tr("Console"));
    queue_dock_ = make_dock(this, QStringLiteral("dock.queue"), tr("Queue"), tr("Queue"));

    // The four panes replace their placeholders. The selection object is shared by all of them:
    // the tree publishes what is selected, the Properties sheet describes it, and the Photos
    // list mirrors camera selections both ways.
    selection_ = new WorkspaceSelection(this);
    selection_->setObjectName(QStringLiteral("selection.workspace"));
    workspace_pane_ = new WorkspacePane(app_, *selection_, workspace_dock_);
    properties_pane_ = new PropertiesPane(app_, *selection_, properties_dock_);
#if defined(ALPHASHAPE_USE_PROJ)
    reference_pane_ = new ReferencePane(app_, *selection_, reference_dock_);
#endif
    photos_pane_ = new PhotosPane(app_, *selection_, photos_dock_);
    log_pane_ = new LogPane(app_, log_dock_);
    console_pane_ = new ConsolePane(app_, console_dock_);
    queue_pane_ = new QueuePane(app_, queue_dock_);
    connect(queue_pane_, &QueuePane::retry_requested, this,
            [this](quint64 id) { retry_with_lower_settings(id); });

    // Each pane replaces its placeholder widget (which existed so the dock had the right
    // minimum size before the pane landed).
    struct Pane {
        QDockWidget* dock;
        QWidget* widget;
    };
    const Pane panes[] = {
        {workspace_dock_, workspace_pane_},
        {properties_dock_, properties_pane_},
#if defined(ALPHASHAPE_USE_PROJ)
        {reference_dock_, reference_pane_},
#endif
        {photos_dock_, photos_pane_},
        {log_dock_, log_pane_},
        {console_dock_, console_pane_},
        {queue_dock_, queue_pane_},
    };
    for (const Pane& pane : panes) {
        delete pane.dock->widget();
        pane.dock->setWidget(pane.widget);
    }
}

void MainWindow::apply_default_layout() {
    const struct {
        QDockWidget* dock;
        Qt::DockWidgetArea area;
    } placement[] = {
        {workspace_dock_, Qt::LeftDockWidgetArea},
        {properties_dock_, Qt::RightDockWidgetArea},
#if defined(ALPHASHAPE_USE_PROJ)
        {reference_dock_, Qt::RightDockWidgetArea},
#endif
        {photos_dock_, Qt::BottomDockWidgetArea},
        {log_dock_, Qt::BottomDockWidgetArea},
        {console_dock_, Qt::BottomDockWidgetArea},
        {queue_dock_, Qt::BottomDockWidgetArea},
    };
    for (const auto& item : placement) {
        item.dock->setFloating(false);
        addDockWidget(item.area, item.dock);
        item.dock->show();
    }
#if defined(ALPHASHAPE_USE_PROJ)
    tabifyDockWidget(properties_dock_, reference_dock_);
#endif
    properties_dock_->raise();
    tabifyDockWidget(photos_dock_, log_dock_);
    tabifyDockWidget(log_dock_, console_dock_);
    tabifyDockWidget(console_dock_, queue_dock_);
    photos_dock_->raise();
    resizeDocks({workspace_dock_, properties_dock_}, {268, 320}, Qt::Horizontal);
    resizeDocks({photos_dock_}, {160}, Qt::Vertical);
}

QAction* MainWindow::make_action(const QString& object_name, const QString& text,
                                 const QKeySequence& shortcut) {
    auto* action = new QAction(text, this);
    action->setObjectName(object_name);
    if (!shortcut.isEmpty()) {
        action->setShortcut(shortcut);
    }
    return action;
}

void MainWindow::create_actions() {
    // Project actions.
    connect(make_action(QStringLiteral("action.file.new"), tr("&New"), QKeySequence::New),
            &QAction::triggered, this, [this]() { new_project(); });
    connect(make_action(QStringLiteral("action.file.open"), tr("&Open..."), QKeySequence::Open),
            &QAction::triggered, this, [this]() { open_project(); });
    connect(make_action(QStringLiteral("action.file.save"), tr("&Save"), QKeySequence::Save),
            &QAction::triggered, this, [this]() { save_project(); });
    connect(make_action(QStringLiteral("action.file.save_as"), tr("Save &As..."),
                        QKeySequence::SaveAs),
            &QAction::triggered, this, [this]() { save_project_as(); });
    connect(make_action(QStringLiteral("action.file.close"), tr("&Close"), QKeySequence::Close),
            &QAction::triggered, this, [this]() { close_project(); });
    QAction* quit =
        make_action(QStringLiteral("action.file.quit"), tr("&Quit"), QKeySequence::Quit);
    quit->setMenuRole(QAction::QuitRole);
    connect(quit, &QAction::triggered, this, [this]() { close(); });

    // The recent-files pool: created once and shown or hidden, never destroyed, so an entry
    // can safely open a project (and so rebuild the list) from its own triggered() slot.
    for (int i = 0; i < GuiApp::kMaxRecentFiles; ++i) {
        QAction* entry = make_action(QStringLiteral("action.file.recent.%1").arg(i), QString());
        entry->setVisible(false);
        connect(entry, &QAction::triggered, this, [this, entry]() {
            open_project(entry->data().toString());
        });
        recent_actions_.append(entry);
    }
    recent_clear_ = make_action(QStringLiteral("action.file.recent.clear"), tr("Clear Menu"));
    connect(recent_clear_, &QAction::triggered, &app_, &GuiApp::clear_recent_files);

    // Edit.
    undo_action_ = make_action(QStringLiteral("action.edit.undo"), tr("Undo"), QKeySequence::Undo);
    connect(undo_action_, &QAction::triggered, this, [this]() {
        try {
            app_.undo();
        } catch (const std::exception& e) {
            report_error(tr("Undo failed"), e);
        }
    });
    redo_action_ = make_action(QStringLiteral("action.edit.redo"), tr("Redo"), QKeySequence::Redo);
    connect(redo_action_, &QAction::triggered, this, [this]() {
        try {
            app_.redo();
        } catch (const std::exception& e) {
            report_error(tr("Redo failed"), e);
        }
    });
    QAction* preferences = make_action(QStringLiteral("action.edit.preferences"),
                                       tr("Preferences..."), QKeySequence::Preferences);
    preferences->setMenuRole(QAction::PreferencesRole);
    connect(preferences, &QAction::triggered, this, &MainWindow::show_preferences);
    connect(make_action(QStringLiteral("action.edit.shortcuts"), tr("Keyboard &Shortcuts...")),
            &QAction::triggered, this, &MainWindow::show_shortcuts);

    // Help > Try the Sample Project: real drone photographs, downloaded only when chosen.
    connect(make_action(QStringLiteral("action.help.try_sample"), tr("Try the &Sample Project...")),
            &QAction::triggered, this, [this]() { try_sample_project(); });

    // Help > Check for Updates. ApplicationSpecificRole puts it in the application
    // menu on macOS, where users expect it; the Help menu keeps it elsewhere.
    QAction* check_updates =
        make_action(QStringLiteral("action.help.check_updates"), tr("Check for &Updates..."));
    check_updates->setMenuRole(QAction::ApplicationSpecificRole);
    connect(check_updates, &QAction::triggered, this, [this]() { check_for_updates(true); });

    // View.
    auto* theme_group = new QActionGroup(this);
    theme_group->setExclusive(true);
    theme_light_ = make_action(QStringLiteral("action.view.theme.light"), tr("Light"));
    theme_dark_ = make_action(QStringLiteral("action.view.theme.dark"), tr("Dark"));
    for (QAction* action : {theme_light_, theme_dark_}) {
        action->setCheckable(true);
        theme_group->addAction(action);
    }
    const auto sync_theme = [this](ThemeMode mode) {
        theme_light_->setChecked(mode == ThemeMode::Light);
        theme_dark_->setChecked(mode == ThemeMode::Dark);
    };
    sync_theme(app_.theme().mode());
    connect(&app_.theme(), &Theme::changed, this, sync_theme);
    connect(theme_light_, &QAction::triggered, this, [this]() { app_.set_theme(ThemeMode::Light); });
    connect(theme_dark_, &QAction::triggered, this, [this]() { app_.set_theme(ThemeMode::Dark); });
    connect(make_action(QStringLiteral("action.view.reset_layout"), tr("Reset Layout")),
            &QAction::triggered, this, [this]() { reset_layout(); });
    // The ortho view is a central tab; this entry opens it and reloads it from the chunk.
    connect(make_action(QStringLiteral("action.view.ortho_view"), tr("&Orthomosaic View")),
            &QAction::triggered, this, [this]() { open_ortho_view(); });
    // The basemap is opt-in: the action is checkable, starts from the persisted setting, and
    // stores the new value when toggled. Nothing is fetched until it is checked.
    basemap_action_ = make_action(QStringLiteral("action.view.basemap"), tr("&Basemap"));
    basemap_action_->setCheckable(true);
    basemap_action_->setChecked(app_.preferences().basemap_enabled);
    basemap_action_->setToolTip(
        tr("Draw a map under the georeferenced 2-D views (fetches tiles from OpenStreetMap)"));
    connect(basemap_action_, &QAction::toggled, this, [this](bool enabled) {
        if (ortho_view_ != nullptr) {
            ortho_view_->set_basemap_enabled(enabled);
        }
        Preferences prefs = app_.preferences();
        prefs.basemap_enabled = enabled;
        app_.apply_preferences(prefs);
    });

    // Viewport: frame the scene, switch projection, show or hide the grid and axes. The viewport
    // itself handles F (fit) and 5 (projection) while it has focus; these menu entries carry no
    // application-wide shortcut, because a bare key would also fire while typing in a pane.
    QAction* fit = make_action(QStringLiteral("action.view.fit_scene"), tr("&Fit Scene"));
    fit->setToolTip(tr("Frame the whole scene (F)"));
    QAction* orthographic = make_action(QStringLiteral("action.view.orthographic"),
                                        tr("&Orthographic"));
    orthographic->setCheckable(true);
    orthographic->setToolTip(tr("Toggle the perspective / orthographic projection (5)"));
    QAction* grid = make_action(QStringLiteral("action.view.show_grid"), tr("Show &Grid"));
    grid->setCheckable(true);
    grid->setChecked(true);
    QAction* axes = make_action(QStringLiteral("action.view.show_axes"), tr("Show &Axes"));
    axes->setCheckable(true);
    axes->setChecked(true);
    // UV layout overlay (texture tools): a checkable twin of the viewport's own UV toggle, kept in
    // step through texture_view_changed. Disabled while the model has no UV layout.
    QAction* uv_overlay = make_action(QStringLiteral("action.view.uv_overlay"), tr("Show &UV Layout"));
    uv_overlay->setCheckable(true);
    uv_overlay->setEnabled(false);
    uv_overlay->setToolTip(tr("Show the model's UV layout over the viewport"));
    connect(uv_overlay, &QAction::triggered, this, [this, uv_overlay](bool on) {
        if (!viewport_->set_uv_overlay(on)) {
            uv_overlay->setChecked(false);
        }
    });
    connect(viewport_, &ViewportWidget::texture_view_changed, uv_overlay, [this, uv_overlay]() {
        uv_overlay->setEnabled(viewport_->texture_facts().has_uv);
        uv_overlay->setChecked(viewport_->uv_overlay());
    });
    connect(fit, &QAction::triggered, this, [this]() { viewport_->fit_scene(); });
    connect(orthographic, &QAction::triggered, this,
            [this](bool on) { viewport_->set_orthographic(on); });
    connect(grid, &QAction::triggered, this, [this](bool on) { viewport_->set_show_grid(on); });
    connect(axes, &QAction::triggered, this, [this](bool on) { viewport_->set_show_axes(on); });
    // Keep the checkable entries in step when the viewport changes the state itself (a key).
    connect(viewport_, &ViewportWidget::projection_changed, orthographic,
            &QAction::setChecked);

    // Tools: marker detection runs as a task on the active chunk, like a Workflow action.
    // Print Markers is dialog-only and never touches the document.
    detect_markers_action_ =
        make_action(QStringLiteral("action.tools.detect_markers"), tr("Detect &Markers..."));
    connect(detect_markers_action_, &QAction::triggered, this,
            [this]() { run_marker_task("DetectMarkers"); });
    detect_fiducials_action_ =
        make_action(QStringLiteral("action.tools.detect_fiducials"),
                    tr("Detect &Fiducials..."));
    connect(detect_fiducials_action_, &QAction::triggered, this,
            [this]() { run_marker_task("DetectFiducials"); });
    print_markers_action_ =
        make_action(QStringLiteral("action.tools.print_markers"), tr("&Print Markers..."));
    connect(print_markers_action_, &QAction::triggered, this,
            &MainWindow::show_print_markers);

    // Region gizmo: one exclusive toggle per mode.
    region_mode_group_ = new QActionGroup(this);
    region_mode_group_->setExclusive(true);
    region_move_action_ =
        make_action(QStringLiteral("action.tools.region_move"), tr("&Move Region"));
    region_resize_action_ =
        make_action(QStringLiteral("action.tools.region_resize"), tr("&Resize Region"));
    region_rotate_action_ =
        make_action(QStringLiteral("action.tools.region_rotate"), tr("&Rotate Region"));
    for (QAction* action : {region_move_action_, region_resize_action_, region_rotate_action_}) {
        action->setCheckable(true);
        region_mode_group_->addAction(action);
    }
    region_move_action_->setToolTip(tr("Drag a region face to move the box along its normal"));
    region_resize_action_->setToolTip(
        tr("Drag a region corner or edge to resize it; the opposite face stays fixed"));
    region_rotate_action_->setToolTip(tr("Drag the ring to rotate the region about its Z axis"));
    connect(region_move_action_, &QAction::triggered, this,
            [this](bool on) { set_region_mode(on ? RegionGizmoMode::Move : RegionGizmoMode::None); });
    connect(region_resize_action_, &QAction::triggered, this,
            [this](bool on) { set_region_mode(on ? RegionGizmoMode::Resize : RegionGizmoMode::None); });
    connect(region_rotate_action_, &QAction::triggered, this,
            [this](bool on) { set_region_mode(on ? RegionGizmoMode::Rotate : RegionGizmoMode::None); });

    // Object transform: numeric dialog plus the Update/Reset actions.
    transform_object_action_ =
        make_action(QStringLiteral("action.tools.transform_object"), tr("Transform &Object..."));
    connect(transform_object_action_, &QAction::triggered, this,
            &MainWindow::show_transform_dialog);
    update_transform_action_ =
        make_action(QStringLiteral("action.tools.update_transform"), tr("&Update Transform"));
    connect(update_transform_action_, &QAction::triggered, this,
            &MainWindow::run_update_transform);
    reset_transform_action_ =
        make_action(QStringLiteral("action.tools.reset_transform"), tr("&Reset Transform"));
    connect(reset_transform_action_, &QAction::triggered, this, &MainWindow::reset_transform);

    // Raster tools: the calculator and the transform dialog, plus the two DEM
    // measurement tools over the ortho view.
    raster_calculator_action_ =
        make_action(QStringLiteral("action.tools.raster_calculator"), tr("Raster &Calculator..."));
    connect(raster_calculator_action_, &QAction::triggered, this,
            &MainWindow::show_raster_calculator);
    transform_raster_action_ =
        make_action(QStringLiteral("action.tools.transform_raster"), tr("&Transform Raster..."));
    connect(transform_raster_action_, &QAction::triggered, this,
            &MainWindow::show_transform_raster);
    measure_profile_action_ =
        make_action(QStringLiteral("action.tools.measure_profile"), tr("&Profile"));
    measure_profile_action_->setCheckable(true);
    connect(measure_profile_action_, &QAction::triggered, this, [this](bool on) {
        set_measure_tool(on ? 1 : 0);
    });
    measure_volume_action_ =
        make_action(QStringLiteral("action.tools.measure_volume"), tr("&Volume"));
    measure_volume_action_->setCheckable(true);
    connect(measure_volume_action_, &QAction::triggered, this, [this](bool on) {
        set_measure_tool(on ? 2 : 0);
    });

    // Tools > Run Script, Help > Contents.
    connect(make_action(QStringLiteral("action.tools.run_script"), tr("Run &Script...")),
            &QAction::triggered, this, &MainWindow::show_run_script);
    connect(make_action(QStringLiteral("action.help.contents"), tr("&Contents"),
                        QKeySequence::HelpContents),
            &QAction::triggered, this, &MainWindow::show_help);

    // Help.
    QAction* about = make_action(QStringLiteral("action.help.about"), tr("&About alphashape"));
    about->setMenuRole(QAction::AboutRole);
    connect(about, &QAction::triggered, this, [this]() { show_about(); });
    connect(make_action(QStringLiteral("action.help.repository"), tr("Project &Repository")),
            &QAction::triggered, this,
            []() { QDesktopServices::openUrl(QUrl(QString::fromLatin1(kRepositoryUrl))); });

    const QPair<QDockWidget*, QString> toggles[] = {
        {workspace_dock_, QStringLiteral("workspace")},
        {properties_dock_, QStringLiteral("properties")},
#if defined(ALPHASHAPE_USE_PROJ)
        {reference_dock_, QStringLiteral("reference")},
#endif
        {photos_dock_, QStringLiteral("photos")},
        {log_dock_, QStringLiteral("log")},
        {console_dock_, QStringLiteral("console")},
        {queue_dock_, QStringLiteral("queue")},
    };
    for (const auto& toggle : toggles) {
        toggle.first->toggleViewAction()->setObjectName(
            QStringLiteral("action.view.dock.") + toggle.second);
    }
}

void MainWindow::create_menus() {
    const auto act = [this](const char* name) {
        return findChild<QAction*>(QString::fromLatin1(name));
    };
    const auto menu = [this](const QString& object_name, const QString& title) {
        QMenu* m = menuBar()->addMenu(title);
        m->setObjectName(object_name);
        return m;
    };

    QMenu* file = menu(QStringLiteral("menu.file"), tr("&File"));
    file->addAction(act("action.file.new"));
    file->addAction(act("action.file.open"));
    recent_menu_ = file->addMenu(tr("Open &Recent"));
    recent_menu_->setObjectName(QStringLiteral("menu.file.recent"));
    for (QAction* entry : recent_actions_) {
        recent_menu_->addAction(entry);
    }
    recent_menu_->addSeparator();
    recent_menu_->addAction(recent_clear_);
    file->addSeparator();
    file->addAction(act("action.file.save"));
    file->addAction(act("action.file.save_as"));
    file->addSeparator();
    // The Export submenu operates on the open project's results, so it sits with the
    // project-file entries: after Save As and before Close / Quit.
    export_menu_ = file->addMenu(tr("&Export"));
    export_menu_->setObjectName(QStringLiteral("menu.file.export"));
    export_controller_ = new ExportController(app_, export_menu_, this);
    export_controller_->set_error_handler(
        [this](const QString& title, const QString& message) { error_handler_(title, message); });
    connect(export_controller_, &ExportController::export_written, this,
            [this](const QString&, const QString& path) { note_export_written(path); });
    file->addSeparator();
    file->addAction(act("action.file.close"));
    file->addAction(act("action.file.quit"));

    QMenu* edit = menu(QStringLiteral("menu.edit"), tr("&Edit"));
    edit->addAction(undo_action_);
    edit->addAction(redo_action_);
    edit->addSeparator();
    edit->addAction(act("action.edit.preferences"));
    edit->addAction(act("action.edit.shortcuts"));

    QMenu* view = menu(QStringLiteral("menu.view"), tr("&View"));
    QList<QDockWidget*> docked{workspace_dock_, properties_dock_};
#if defined(ALPHASHAPE_USE_PROJ)
    docked.append(reference_dock_);
#endif
    docked << photos_dock_ << log_dock_ << console_dock_ << queue_dock_;
    for (QDockWidget* pane : docked) {
        view->addAction(pane->toggleViewAction());
    }
    view->addSeparator();
    QMenu* theme_menu = view->addMenu(tr("&Theme"));
    theme_menu->setObjectName(QStringLiteral("menu.view.theme"));
    theme_menu->addAction(theme_light_);
    theme_menu->addAction(theme_dark_);
    view->addSeparator();
    view->addAction(act("action.view.fit_scene"));
    view->addAction(act("action.view.orthographic"));
    view->addAction(act("action.view.show_grid"));
    view->addAction(act("action.view.show_axes"));
    view->addAction(act("action.view.uv_overlay"));
    view->addSeparator();
    view->addAction(act("action.view.ortho_view"));
    view->addAction(act("action.view.basemap"));
    view->addSeparator();
    view->addAction(act("action.view.reset_layout"));

    QMenu* workflow_menu = menu(QStringLiteral("menu.workflow"), tr("&Workflow"));
    workflow_ = new WorkflowController(app_, workflow_menu, this);
    workflow_->set_error_handler(
        [this](const QString& title, const QString& message) { error_handler_(title, message); });

    // The point-cloud and model tools sit between the pipeline and the general tools.
    cloud_model_tools_ = new CloudModelTools(app_, viewport_, menuBar(), this);
    cloud_model_tools_->set_error_handler(
        [this](const QString& title, const QString& message) { error_handler_(title, message); });

    QMenu* tools_menu = menu(QStringLiteral("menu.tools"), tr("&Tools"));
    tools_menu->addAction(detect_markers_action_);
    tools_menu->addAction(detect_fiducials_action_);
    tools_menu->addSeparator();
    tools_menu->addAction(print_markers_action_);
    tools_menu->addSeparator();
    tools_menu->addAction(region_move_action_);
    tools_menu->addAction(region_resize_action_);
    tools_menu->addAction(region_rotate_action_);
    tools_menu->addSeparator();
    tools_menu->addAction(transform_object_action_);
    tools_menu->addAction(update_transform_action_);
    tools_menu->addAction(reset_transform_action_);
    tools_menu->addSeparator();
    tools_menu->addAction(raster_calculator_action_);
    tools_menu->addAction(transform_raster_action_);
    tools_menu->addSeparator();
    tools_menu->addAction(measure_profile_action_);
    tools_menu->addAction(measure_volume_action_);
    tools_menu->addSeparator();
    tools_menu->addAction(act("action.tools.run_script"));
    // Photo tasks that are not Workflow steps run through the same dialog and job path.
    const struct {
        const char* task;
        const char* object_name;
        const char* text;
    } photo_tasks[] = {
        {"ConvertImages", "action.tools.convert_images", QT_TR_NOOP("Convert &Images...")},
        {"LocateReflectancePanels", "action.tools.locate_reflectance_panels",
         QT_TR_NOOP("&Locate Reflectance Panels...")},
        {"CalibrateReflectance", "action.tools.calibrate_reflectance",
         QT_TR_NOOP("Calibrate &Reflectance...")},
        {"ReduceOverlap", "action.tools.reduce_overlap", QT_TR_NOOP("Reduce &Overlap...")},
        {"RenderImages", "action.tools.render_images", QT_TR_NOOP("Render I&mages...")},
        {"CleanTiePoints", "action.tools.clean_tie_points", QT_TR_NOOP("Clean &Tie Points...")},
        {"ThinTiePoints", "action.tools.thin_tie_points", QT_TR_NOOP("Thin Tie Poi&nts...")},
        {"FilterTiePoints", "action.tools.filter_tie_points",
         QT_TR_NOOP("&Filter Tie Points...")},
    };
    for (const auto& entry : photo_tasks) {
        if (builtin_registry().find(entry.task) == nullptr) {
            continue;
        }
        auto* photo_action = new QAction(tr(entry.text), this);
        photo_action->setObjectName(QString::fromLatin1(entry.object_name));
        tools_menu->addAction(photo_action);
        if (std::string(entry.task) == "ThinTiePoints") {
            connect(photo_action, &QAction::triggered, this, &MainWindow::thin_tie_points);
        } else {
            connect(photo_action, &QAction::triggered, this,
                    [this, task = std::string(entry.task)]() { workflow_->run(task); });
        }
        photo_task_actions_.emplace_back(entry.task, photo_action);
    }
    // The matching graph is read-only and never touches the document.
    tools_menu->addSeparator();
    match_graph_action_ = make_action(QStringLiteral("action.tools.show_match_graph"),
                                      tr("Show Matc&hing Graph..."));
    tools_menu->addAction(match_graph_action_);
    connect(match_graph_action_, &QAction::triggered, this, &MainWindow::show_match_graph);
    components_action_ = make_action(QStringLiteral("action.tools.components"),
                                     tr("Camera &Components..."));
    tools_menu->addAction(components_action_);
    connect(components_action_, &QAction::triggered, this, &MainWindow::show_components);
    camera_group_rig_action_ = make_action(QStringLiteral("action.tools.camera_group_rig"),
                                           tr("Camera Group &Rig..."));
    tools_menu->addAction(camera_group_rig_action_);
    connect(camera_group_rig_action_, &QAction::triggered, this,
            &MainWindow::edit_camera_group_rig);
    // Alignment resets and subsets: each submits AlignCameras directly with the one parameter
    // it is about, so none of them opens the parameter dialog.
    tools_menu->addSeparator();
    reset_alignment_action_ = make_action(QStringLiteral("action.tools.reset_alignment"),
                                          tr("Reset Ali&gnment"));
    tools_menu->addAction(reset_alignment_action_);
    connect(reset_alignment_action_, &QAction::triggered, this, &MainWindow::reset_alignment);
    align_selected_action_ = make_action(QStringLiteral("action.tools.align_selected_cameras"),
                                         tr("Align Selected Cameras"));
    tools_menu->addAction(align_selected_action_);
    connect(align_selected_action_, &QAction::triggered, this,
            &MainWindow::align_selected_cameras);
    align_by_reference_action_ = make_action(QStringLiteral("action.tools.align_by_reference"),
                                             tr("Align by Re&ference"));
    tools_menu->addAction(align_by_reference_action_);
    connect(align_by_reference_action_, &QAction::triggered, this,
            &MainWindow::align_by_reference);
    // The Photos pane's mask menu opens the Generate Masks dialog, or the same dialog preset to
    // the "file" mode for importing.
    connect(photos_pane_, &PhotosPane::generate_masks_requested, this,
            [this]() { workflow_->run("GenerateMasks"); });
    connect(photos_pane_, &PhotosPane::import_masks_requested, this, [this]() {
        workflow_->run("GenerateMasks",
                       Presets{{"masking_mode", ParamValue(std::string("file"))}});
    });
    connect(photos_pane_, &PhotosPane::export_masks_requested, this,
            [this]() { workflow_->run("ExportMasks"); });
    // The active chunk can change without a signal, so refresh as the menu opens.
    connect(tools_menu, &QMenu::aboutToShow, this,
            [this]() { update_marker_actions(); });

    QMenu* help = menu(QStringLiteral("menu.help"), tr("&Help"));
    help->addAction(act("action.help.contents"));
    help->addAction(act("action.help.try_sample"));
    help->addSeparator();
    help->addAction(act("action.help.check_updates"));
    help->addSeparator();
    help->addAction(act("action.help.about"));
    help->addAction(act("action.help.repository"));
}

void MainWindow::create_status_strip() {
    statusBar()->setObjectName(QStringLiteral("statusStrip"));
    statusBar()->showMessage(tr("Ready"));
    // Right side: stage text, a progress bar and a cancel button. The bar and the button only
    // show while a job is active.
    jobs_label_ = new QLabel(tr("No jobs running"), this);
    jobs_label_->setObjectName(QStringLiteral("status.jobs"));
    jobs_progress_ = new QProgressBar(this);
    jobs_progress_->setObjectName(QStringLiteral("status.progress"));
    jobs_progress_->setRange(0, 100);
    jobs_progress_->setFixedWidth(160);
    jobs_progress_->setTextVisible(true);
    jobs_cancel_ = new QToolButton(this);
    jobs_cancel_->setObjectName(QStringLiteral("status.cancel"));
    jobs_cancel_->setText(tr("Cancel"));
    jobs_cancel_->setToolTip(tr("Cancel the running job"));
    connect(jobs_cancel_, &QToolButton::clicked, &app_.jobs(), qOverload<>(&JobManager::cancel));
    // The Reveal button of the last finished export. It is created up front and hidden, so the
    // status strip's layout never shifts the first time an export finishes.
    auto* reveal_button = new QToolButton(this);
    reveal_button->setObjectName(QStringLiteral("statusReveal"));
    reveal_button->setToolButtonStyle(Qt::ToolButtonTextOnly);
    reveal_action_ = new QAction(tr("Reveal"), this);
    reveal_action_->setObjectName(QStringLiteral("action.export.reveal"));
    reveal_button->setDefaultAction(reveal_action_);
    reveal_button_ = reveal_button;
    statusBar()->addPermanentWidget(reveal_button);
    // The silent startup check never opens a dialog: it puts a button in the
    // status strip, and the user opens the update window from there.
    update_button_ = new QToolButton(this);
    update_button_->setObjectName(QStringLiteral("statusUpdate"));
    update_button_->setToolButtonStyle(Qt::ToolButtonTextOnly);
    update_button_->setVisible(false);
    connect(update_button_, &QToolButton::clicked, this, [this]() {
        if (pending_update_) {
            show_update_dialog(*pending_update_);
        }
    });
    statusBar()->addPermanentWidget(update_button_);
    // The raster view's pointer readout (world coordinate and pixel value). It sits on the
    // left of the permanent widgets and stays empty until the pointer is over the Ortho tab.
    readout_label_ = new QLabel(this);
    readout_label_->setObjectName(QStringLiteral("status.readout"));
    readout_label_->setMinimumWidth(220);
    statusBar()->addPermanentWidget(readout_label_);
    if (ortho_view_ != nullptr) {
        connect(ortho_view_, &OrthoView::readout_changed, readout_label_,
                &QLabel::setText);
    }
    statusBar()->addPermanentWidget(jobs_label_);
    statusBar()->addPermanentWidget(jobs_progress_);
    statusBar()->addPermanentWidget(jobs_cancel_);
    reveal_button_->setVisible(false);
    // The button is reachable by objectName for the tests and later command wiring even while
    // it is hidden (QAction::isVisible() is false then, so assert on the action instead).
    jobs_progress_->setVisible(false);
    jobs_cancel_->setVisible(false);
}

// --- Jobs ----------------------------------------------------------------------------------

namespace {
QString format_eta(qint64 eta_ms) {
    const qint64 seconds = (eta_ms + 999) / 1000;
    if (seconds < 60) {
        return QObject::tr("%1 s").arg(seconds);
    }
    if (seconds < 3600) {
        return QObject::tr("%1 min").arg((seconds + 59) / 60);
    }
    return QObject::tr("%1 h %2 min").arg(seconds / 3600).arg((seconds % 3600 + 59) / 60);
}
}  // namespace

void MainWindow::update_job_ui() {
    const JobManager& jobs = app_.jobs();
    const bool busy = jobs.busy();

    // Everything that edits, replaces or saves the document waits for the job.
    for (const char* name : {"action.file.new", "action.file.open", "action.file.save",
                             "action.file.save_as", "action.file.close"}) {
        if (QAction* item = findChild<QAction*>(QString::fromLatin1(name))) {
            item->setEnabled(!busy);
        }
    }
    update_recent_menu();
    // The start screen's entry points edit or replace the document too, so they follow the same
    // rule as the File menu.
    start_screen_->set_actions_enabled(!busy);

    jobs_progress_->setVisible(busy);
    jobs_cancel_->setVisible(busy);
    if (!busy) {
        jobs_label_->setText(tr("No jobs running"));
        jobs_label_->setToolTip(QString());
        return;
    }
    const std::optional<JobManager::JobId> running = jobs.running_job();
    const std::optional<JobManager::Job> current =
        running ? jobs.job(*running) : std::optional<JobManager::Job>{};
    QString text = current ? current->task : tr("Waiting");
    if (current && !current->stage.isEmpty()) {
        text += QStringLiteral(": ") + current->stage;
    }
    if (jobs.pending_count() > 0) {
        text += tr(" (+%1 queued)").arg(static_cast<qulonglong>(jobs.pending_count()));
    }
    jobs_label_->setText(text);
    jobs_progress_->setValue(current ? static_cast<int>(current->percent) : 0);
}

void MainWindow::update_marker_actions() {
    const bool busy = app_.jobs().busy();
    bool has_chunk = false;
    if (!busy) {
        has_chunk = app_.read_document([](const Document& document) {
            const std::int32_t active = document.active_chunk_id();
            for (const std::shared_ptr<Chunk>& chunk : document.workspace().chunks()) {
                if (chunk != nullptr && chunk->id() == active) {
                    return true;
                }
            }
            return false;
        });
    }
    const TaskEntry* markers = builtin_registry().find("DetectMarkers");
    const TaskEntry* fiducials = builtin_registry().find("DetectFiducials");
    if (detect_markers_action_ != nullptr) {
        detect_markers_action_->setEnabled(!busy && has_chunk && markers != nullptr &&
                                           markers->enabled);
    }
    if (detect_fiducials_action_ != nullptr) {
        detect_fiducials_action_->setEnabled(!busy && has_chunk && fiducials != nullptr &&
                                             fiducials->enabled);
    }
    if (print_markers_action_ != nullptr) {
        print_markers_action_->setEnabled(!busy);
    }
    const bool can_edit = !busy && has_chunk;
    for (QAction* action : {region_move_action_, region_resize_action_, region_rotate_action_,
                            transform_object_action_, update_transform_action_,
                            reset_transform_action_}) {
        if (action != nullptr) {
            action->setEnabled(can_edit);
        }
    }
    // A job or an empty workspace ends a gizmo session: the region it edited may be gone.
    if (!can_edit) {
        set_region_mode(RegionGizmoMode::None);
    }
    // Raster tools need the asset they work on: the calculator an orthomosaic, the
    // transform dialog either, the measurement tools a DEM.
    bool has_ortho = false;
    bool has_dem = false;
    if (!busy) {
        app_.read_document([&has_ortho, &has_dem](const Document& document) {
            const std::int32_t active = document.active_chunk_id();
            for (const std::shared_ptr<Chunk>& chunk : document.workspace().chunks()) {
                if (chunk != nullptr && chunk->id() == active) {
                    has_ortho = !chunk->orthomosaics().empty();
                    has_dem = !chunk->elevations().empty();
                }
            }
        });
    }
    if (raster_calculator_action_ != nullptr) {
        raster_calculator_action_->setEnabled(can_edit && has_ortho);
    }
    if (transform_raster_action_ != nullptr) {
        transform_raster_action_->setEnabled(can_edit && (has_ortho || has_dem));
    }
    for (QAction* action : {measure_profile_action_, measure_volume_action_}) {
        if (action != nullptr) {
            action->setEnabled(can_edit && has_dem);
        }
    }
    if (!can_edit || !has_dem) {
        set_measure_tool(0);
    }
    if (match_graph_action_ != nullptr) {
        bool has_matches = false;
        if (!busy) {
            has_matches = app_.read_document([](const Document& document) {
                const std::int32_t active = document.active_chunk_id();
                for (const std::shared_ptr<Chunk>& chunk : document.workspace().chunks()) {
                    if (chunk != nullptr && chunk->id() == active) {
                        return !chunk->tie_points().matches.empty();
                    }
                }
                return false;
            });
        }
        match_graph_action_->setEnabled(has_matches);
        match_graph_action_->setToolTip(busy ? tr("A job is running.")
                                        : has_matches ? QString()
                                                      : tr("There are no matches yet. Match "
                                                           "photos first."));
    }
    if (align_selected_action_ != nullptr && workflow_ != nullptr) {
        QString reason = workflow_->unavailable_reason("AlignCameras");
        if (reason.isEmpty() && selected_camera_ids().empty()) {
            reason = tr("Select one or more cameras first.");
        }
        align_selected_action_->setEnabled(reason.isEmpty());
        align_selected_action_->setToolTip(
            reason.isEmpty() ? tr("Align the selected cameras, keeping the aligned ones.")
                             : reason);
    }
    if (align_by_reference_action_ != nullptr && workflow_ != nullptr) {
        QString reason = workflow_->unavailable_reason("AlignCameras");
        if (reason.isEmpty() && !active_chunk_has_reference_locations()) {
            reason = tr("No camera reference locations.");
        }
        align_by_reference_action_->setEnabled(reason.isEmpty());
        align_by_reference_action_->setToolTip(
            reason.isEmpty() ? tr("Start the alignment from the cameras' reference positions.")
                             : reason);
    }
    if (reset_alignment_action_ != nullptr && workflow_ != nullptr) {
        const QString reason = workflow_->unavailable_reason("AlignCameras");
        reset_alignment_action_->setEnabled(reason.isEmpty());
        reset_alignment_action_->setToolTip(
            reason.isEmpty() ? tr("Discard the alignment and align again.") : reason);
    }
    if (components_action_ != nullptr) {
        bool has_components = false;
        if (!busy) {
            has_components = app_.read_document([](const Document& document) {
                const std::int32_t active = document.active_chunk_id();
                for (const std::shared_ptr<Chunk>& chunk : document.workspace().chunks()) {
                    if (chunk != nullptr && chunk->id() == active) {
                        return !chunk->components().empty();
                    }
                }
                return false;
            });
        }
        components_action_->setEnabled(has_components);
        components_action_->setToolTip(
            busy             ? tr("A job is running.")
            : has_components ? tr("List the camera components of the alignment.")
                             : tr("The chunk has no components. Align with a group size to "
                                  "create them."));
    }
    if (camera_group_rig_action_ != nullptr) {
        const bool group_selected = selection_ != nullptr && selection_->items().size() == 1 &&
                                    selection_->items().front().kind == NodeKind::CameraGroup;
        camera_group_rig_action_->setEnabled(!busy && group_selected);
        camera_group_rig_action_->setToolTip(
            busy             ? tr("A job is running.")
            : group_selected ? tr("Mark the selected camera group as a rig.")
                             : tr("Select one camera group in the Workspace first."));
    }
    if (workflow_ != nullptr) {
        for (const auto& [task, action] : photo_task_actions_) {
            const QString reason = workflow_->unavailable_reason(task);
            action->setEnabled(reason.isEmpty());
            action->setToolTip(reason);
        }
    }
}

std::int32_t MainWindow::usable_chunk_id() const {
    std::int32_t chunk_id = -1;
    static_cast<void>(app_.read_document([&chunk_id](const Document& document) {
        const std::int32_t active = document.active_chunk_id();
        for (const std::shared_ptr<Chunk>& chunk : document.workspace().chunks()) {
            if (chunk != nullptr && chunk->id() == active) {
                chunk_id = chunk->id();
            }
        }
    }));
    return chunk_id;
}

void MainWindow::set_region_mode(RegionGizmoMode mode) {
    if (viewport_ == nullptr) {
        return;
    }
    viewport_->set_region_mode(mode);
    const auto check = [mode](QAction* action, RegionGizmoMode value) {
        if (action != nullptr) {
            action->setChecked(mode == value);
        }
    };
    check(region_move_action_, RegionGizmoMode::Move);
    check(region_resize_action_, RegionGizmoMode::Resize);
    check(region_rotate_action_, RegionGizmoMode::Rotate);
}

void MainWindow::show_transform_dialog() {
    if (busy_refusal()) {
        return;
    }
    const std::int32_t chunk_id = usable_chunk_id();
    if (chunk_id < 0) {
        statusBar()->showMessage(tr("There is no active chunk."), 4000);
        return;
    }
    TransformDialog dialog(app_, chunk_id, this);
    dialog.exec();
}

void MainWindow::show_raster_calculator() {
    if (busy_refusal()) {
        return;
    }
    const std::int32_t chunk_id = usable_chunk_id();
    if (chunk_id < 0) {
        statusBar()->showMessage(tr("There is no active chunk."), 4000);
        return;
    }
    RasterCalculatorDialog dialog(app_, chunk_id, this);
    if (!dialog.load_bands_from_document()) {
        statusBar()->showMessage(tr("This chunk has no orthomosaic to calculate on."), 4000);
        return;
    }
    dialog.exec();
}

void MainWindow::show_transform_raster() {
    if (busy_refusal()) {
        return;
    }
    const std::int32_t chunk_id = usable_chunk_id();
    if (chunk_id < 0) {
        statusBar()->showMessage(tr("There is no active chunk."), 4000);
        return;
    }
    TransformRasterDialog dialog(app_, chunk_id, this);
    dialog.exec();
}

void MainWindow::set_measure_tool(int tool) {
    if (measure_dem_ == nullptr) {
        return;
    }
    MeasureTool selected = MeasureTool::None;
    if (tool == 1) {
        selected = MeasureTool::Profile;
    } else if (tool == 2) {
        selected = MeasureTool::Volume;
    }
    measure_dem_->set_tool(selected);
    if (measure_profile_action_ != nullptr) {
        measure_profile_action_->setChecked(selected == MeasureTool::Profile);
    }
    if (measure_volume_action_ != nullptr) {
        measure_volume_action_->setChecked(selected == MeasureTool::Volume);
    }
    if (selected != MeasureTool::None) {
        open_ortho_view();
    }
}

void MainWindow::run_update_transform() {
    if (busy_refusal()) {
        return;
    }
    const std::int32_t chunk_id = usable_chunk_id();
    if (chunk_id < 0) {
        statusBar()->showMessage(tr("There is no active chunk."), 4000);
        return;
    }
    const TaskEntry* entry = builtin_registry().find("UpdateTransform");
    if (entry == nullptr || !entry->enabled) {
        statusBar()->showMessage(tr("This task is not available."), 4000);
        return;
    }
    try {
        static_cast<void>(app_.jobs().submit("UpdateTransform", Params{}, chunk_id));
    } catch (const std::exception& e) {
        report_error(tr("Update Transform failed"), e);
    }
}

void MainWindow::reset_transform() {
    if (busy_refusal()) {
        return;
    }
    const std::int32_t chunk_id = usable_chunk_id();
    if (chunk_id < 0) {
        statusBar()->showMessage(tr("There is no active chunk."), 4000);
        return;
    }
    Region region;
    bool georeferenced = false;
    static_cast<void>(app_.read_document([&](const Document& document) {
        for (const std::shared_ptr<Chunk>& chunk : document.workspace().chunks()) {
            if (chunk != nullptr && chunk->id() == chunk_id) {
                region = chunk->region();
                georeferenced = chunk->crs().is_set();
                for (const Camera& camera : chunk->cameras()) {
                    if (camera.reference.location.has_value()) {
                        georeferenced = true;
                        break;
                    }
                }
                for (const Marker& marker : chunk->markers()) {
                    if (marker.reference.has_value()) {
                        georeferenced = true;
                        break;
                    }
                }
            }
        }
    }));
    // Resetting the transform drops the placement that georeferencing produced,
    // so make the loss explicit instead of applying it silently.
    if (georeferenced &&
        !modal_hooks().confirm(
            this, tr("Reset Transform"),
            tr("This chunk is georeferenced. Resetting its transform removes the "
               "placement and georeferencing derived from it.\n\nContinue?"))) {
        return;
    }
    try {
        app_.execute(
            make_set_chunk_transform_command(chunk_id, Transform::Identity(), region));
    } catch (const std::exception& e) {
        report_error(tr("Reset Transform failed"), e);
    }
}

void MainWindow::run_marker_task(const std::string& task) {
    if (busy_refusal()) {
        return;
    }
    const TaskEntry* entry = builtin_registry().find(task);
    if (entry == nullptr || !entry->enabled) {
        statusBar()->showMessage(tr("This task is not available."), 4000);
        return;
    }
    std::int32_t chunk_id = -1;
    app_.read_document([&chunk_id](const Document& document) {
        const std::int32_t active = document.active_chunk_id();
        for (const std::shared_ptr<Chunk>& chunk : document.workspace().chunks()) {
            if (chunk != nullptr && chunk->id() == active) {
                chunk_id = chunk->id();
            }
        }
    });
    if (chunk_id < 0) {
        statusBar()->showMessage(tr("There is no active chunk."), 4000);
        return;
    }
    try {
        std::optional<Params> params;
        if (task == "DetectMarkers") {
            DetectMarkersDialog dialog(builtin_registry(), app_.settings(), this);
            if (dialog.exec() != QDialog::Accepted) {
                return;
            }
            params = dialog.params();
        } else {
            TaskDialog dialog(task, builtin_registry(), app_.settings(), this);
            // Copy the numbers the estimate needs while the shared lock is
            // held; the dialog must never keep a Chunk* across its exec().
            ChunkFacts facts;
            const bool has_facts = app_.read_document([chunk_id, &facts](const Document& document) {
                for (const std::shared_ptr<Chunk>& chunk : document.workspace().chunks()) {
                    if (chunk != nullptr && chunk->id() == chunk_id) {
                        facts = chunk_facts(*chunk);
                        return true;
                    }
                }
                return false;
            });
            if (has_facts) {
                dialog.set_estimate_context(std::move(facts), &app_.jobs().throughput_history());
            }
            if (dialog.exec() != QDialog::Accepted) {
                return;
            }
            params = dialog.params();
        }
        app_.jobs().submit(task, std::move(*params), chunk_id);
    } catch (const std::exception& error) {
        error_handler_(tr("Could not start task"), QString::fromUtf8(error.what()));
    }
}

void MainWindow::show_match_graph() {
    // Copy what the dialog shows under the lock; the dialog never sees a Chunk.
    std::vector<PairMatches> pairs;
    std::vector<std::int32_t> camera_ids;
    std::map<std::int32_t, QString> labels;
    const bool found = app_.read_document([&](const Document& document) {
        const std::int32_t active = document.active_chunk_id();
        for (const std::shared_ptr<Chunk>& chunk : document.workspace().chunks()) {
            if (chunk == nullptr || chunk->id() != active) {
                continue;
            }
            pairs = chunk->tie_points().matches;
            for (const Camera& camera : chunk->cameras()) {
                camera_ids.push_back(camera.id);
                labels[camera.id] = QString::fromStdString(camera.label);
            }
            return true;
        }
        return false;
    });
    if (!found || pairs.empty()) {
        statusBar()->showMessage(tr("There are no matches to show."), 4000);
        return;
    }
    MatchGraphDialog dialog(match::MatchGraph::build(pairs, camera_ids), labels, this);
    dialog.exec();
}

void MainWindow::show_components() {
    std::vector<Component> components;
    const bool found = app_.read_document([&](const Document& document) {
        const std::int32_t active = document.active_chunk_id();
        for (const std::shared_ptr<Chunk>& chunk : document.workspace().chunks()) {
            if (chunk != nullptr && chunk->id() == active) {
                components = chunk->components();
                return true;
            }
        }
        return false;
    });
    if (!found || components.empty()) {
        statusBar()->showMessage(tr("The chunk has no components."), 4000);
        return;
    }
    ComponentsDialog dialog(std::move(components), this);
    dialog.exec();
}

void MainWindow::edit_camera_group_rig() {
    if (app_.jobs().busy() || selection_ == nullptr || selection_->items().size() != 1 ||
        selection_->items().front().kind != NodeKind::CameraGroup) {
        return;
    }
    const NodeRef ref = selection_->items().front();
    std::string label;
    std::size_t members = 0;
    CameraGroupType type = CameraGroupType::None;
    const bool found = app_.read_document([&](const Document& document) {
        for (const std::shared_ptr<Chunk>& chunk : document.workspace().chunks()) {
            if (chunk == nullptr || chunk->id() != ref.chunk_id) {
                continue;
            }
            for (const CameraGroup& group : chunk->camera_groups()) {
                if (group.id == ref.item_id) {
                    label = group.label;
                    members = group.members.size();
                    type = group.type;
                    return true;
                }
            }
        }
        return false;
    });
    if (!found) {
        return;
    }
    CameraGroupDialog dialog(label, members, type, this);
    if (dialog.exec() != QDialog::Accepted) {
        return;
    }
    // Through the undo stack, like the other workspace edits.
    try {
        app_.execute(make_set_camera_group_rig_command(ref.chunk_id, ref.item_id, dialog.rig()));
    } catch (const std::exception& error) {
        error_handler_(tr("Camera Group"), QString::fromUtf8(error.what()));
    }
}

std::vector<std::int32_t> MainWindow::selected_camera_ids() const {
    if (app_.jobs().busy() || workspace_pane_ == nullptr) {
        return {};
    }
    std::int32_t chunk_id = -1;
    std::vector<std::int32_t> ids = workspace_pane_->selected_cameras(chunk_id);
    const std::int32_t active =
        app_.read_document([](const Document& document) { return document.active_chunk_id(); });
    if (chunk_id != active) {
        return {};
    }
    return ids;
}

bool MainWindow::active_chunk_has_reference_locations() const {
    if (app_.jobs().busy()) {
        return false;
    }
    return app_.read_document([](const Document& document) {
        const std::int32_t active = document.active_chunk_id();
        for (const std::shared_ptr<Chunk>& chunk : document.workspace().chunks()) {
            if (chunk == nullptr || chunk->id() != active) {
                continue;
            }
            for (const Camera& camera : chunk->cameras()) {
                if (camera.reference.location.has_value()) {
                    return true;
                }
            }
        }
        return false;
    });
}

void MainWindow::align_selected_cameras() {
    if (workflow_ == nullptr || !workflow_->unavailable_reason("AlignCameras").isEmpty()) {
        return;
    }
    const std::vector<std::int32_t> ids = selected_camera_ids();
    if (ids.empty()) {
        return;
    }
    // The task resolves an entry as a label first, then as an id, so a camera is named by its
    // label when that is unique and by its id otherwise (a label that is another camera's id
    // would otherwise capture it).
    std::vector<std::string> names;
    std::int32_t chunk_id = -1;
    app_.read_document([&](const Document& document) {
        chunk_id = document.active_chunk_id();
        for (const std::shared_ptr<Chunk>& chunk : document.workspace().chunks()) {
            if (chunk == nullptr || chunk->id() != chunk_id) {
                continue;
            }
            for (const std::int32_t id : ids) {
                for (const Camera& camera : chunk->cameras()) {
                    if (camera.id != id) {
                        continue;
                    }
                    int same = 0;
                    for (const Camera& other : chunk->cameras()) {
                        same += other.label == camera.label ? 1 : 0;
                    }
                    names.push_back(same == 1 && !camera.label.empty() ? camera.label
                                                                         : std::to_string(id));
                }
            }
        }
        return 0;
    });
    try {
        Params params = make_params(builtin_registry().require("AlignCameras"));
        params.set("cameras", ParamValue{std::move(names)});
        submit_handler_("AlignCameras", std::move(params), chunk_id);
    } catch (const std::exception& error) {
        error_handler_(tr("Could not start task"), QString::fromUtf8(error.what()));
    }
}

void MainWindow::align_by_reference() {
    if (workflow_ == nullptr || !workflow_->unavailable_reason("AlignCameras").isEmpty() ||
        !active_chunk_has_reference_locations()) {
        return;
    }
    const std::int32_t chunk_id =
        app_.read_document([](const Document& document) { return document.active_chunk_id(); });
    try {
        Params params = make_params(builtin_registry().require("AlignCameras"));
        params.set("by_reference", ParamValue{true});
        submit_handler_("AlignCameras", std::move(params), chunk_id);
    } catch (const std::exception& error) {
        error_handler_(tr("Could not start task"), QString::fromUtf8(error.what()));
    }
}

void MainWindow::reset_alignment() {
    if (workflow_ == nullptr || !workflow_->unavailable_reason("AlignCameras").isEmpty()) {
        return;
    }
    if (!confirm_handler_(tr("Reset Alignment"),
                          tr("Discard the current alignment and align every camera again? "
                             "The camera poses and the sparse points are replaced."))) {
        return;
    }
    const std::int32_t chunk_id =
        app_.read_document([](const Document& document) { return document.active_chunk_id(); });
    try {
        Params params = make_params(builtin_registry().require("AlignCameras"));
        params.set("reset_alignment", ParamValue{true});
        submit_handler_("AlignCameras", std::move(params), chunk_id);
    } catch (const std::exception& error) {
        error_handler_(tr("Could not start task"), QString::fromUtf8(error.what()));
    }
}

void MainWindow::thin_tie_points() {
    if (workflow_ == nullptr || !workflow_->unavailable_reason("ThinTiePoints").isEmpty()) {
        return;
    }
    // Thinning drops observations for good, and what is left depends on the poses, so it
    // belongs after the alignment is final.
    if (!confirm_handler_(tr("Thin Tie Points"),
                          tr("Thinning should run after alignment: it removes tie points, and a "
                             "later alignment cannot get them back. Continue?"))) {
        return;
    }
    workflow_->run("ThinTiePoints");
}

void MainWindow::show_print_markers() {
    PrintMarkersDialog dialog(this);
    dialog.exec();
}

void MainWindow::on_job_progress(double percent, const QString& stage, qint64 eta_ms) {
    jobs_progress_->setValue(static_cast<int>(percent));
    update_job_ui();
    jobs_label_->setToolTip(eta_ms >= 0 ? tr("%1 remaining").arg(format_eta(eta_ms)) : stage);
}

void MainWindow::on_job_finished(int state, const QString& message, bool export_note,
                                 bool export_task) {
    switch (static_cast<JobManager::State>(state)) {
        case JobManager::State::Failed:
            error_handler_(tr("Task failed"), message);
            break;
        case JobManager::State::Succeeded:
            // An export already posted its own note (file name + Reveal), which the generic
            // "Task finished" would only wipe out. The controller answers for the jobs IT
            // queued; the name test covers an export started another way (a future scripting
            // path), so neither case loses the note.
            if (!export_note && !export_task) {
                statusBar()->showMessage(tr("Task finished"), 4000);
            }
            break;
        case JobManager::State::Cancelled:
            statusBar()->showMessage(tr("Task cancelled"), 4000);
            break;
        default:
            break;
    }
}

// --- Project operations ------------------------------------------------------------------

bool MainWindow::confirm_discard() {
    if (!app_.dirty()) {
        return true;
    }
    switch (unsaved_handler_(app_.document_title())) {
        case UnsavedChoice::Save:
            return save_project();
        case UnsavedChoice::Discard:
            return true;
        case UnsavedChoice::Cancel:
            break;
    }
    return false;
}

bool MainWindow::new_project() {
    // The menu actions are disabled while a job runs, but a shortcut or a programmatic call is
    // not: require_idle() inside GuiApp throws, and nothing may unwind out of a slot.
    if (busy_refusal()) {
        return false;
    }
    if (!confirm_discard()) {
        return false;
    }
    // An explicit New is a request for a project: show the view from now on, not the launcher.
    start_page_ = false;
    app_.new_document("");
    update_central_page();
    statusBar()->showMessage(tr("New project"), 4000);
    return true;
}

bool MainWindow::open_project() {
    if (busy_refusal()) {
        return false;  // do not even open a modal picker over a project the worker owns
    }
    // Ask for the file first: cancelling the dialog must not prompt about unsaved changes.
    const QString path = open_path_handler_();
    if (path.isEmpty()) {
        return false;
    }
    return open_project(path);
}

bool MainWindow::open_project(const QString& path) {
    if (busy_refusal()) {
        return false;
    }
    if (!confirm_discard()) {
        return false;
    }
    try {
        app_.open_document(path.toStdString());
    } catch (const std::exception& e) {
        app_.remove_recent_file(path);
        report_error(tr("Could not open project"), e);
        return false;
    }
    start_page_ = false;
    update_central_page();
    if (app_.opened_read_only()) {
        // The container could not be locked (permissions or read-only media).
        // GuiApp already logged the reason through the warning reporter; make
        // the consequence visible where the path is shown.
        statusBar()->showMessage(
            tr("Opened %1 read-only: the project cannot be locked").arg(path), 8000);
    } else {
        statusBar()->showMessage(tr("Opened %1").arg(path), 4000);
    }
    return true;
}

bool MainWindow::busy_refusal() {
    // The menu action is disabled while a job runs; a programmatic or shortcut call is not.
    // GuiApp's document operations call require_idle() and throw, so every slot that reaches
    // one must ask first: a throw must never unwind into the Qt event loop.
    if (!app_.jobs().busy()) {
        return false;
    }
    statusBar()->showMessage(tr("A task is running. Wait for it to finish first."), 4000);
    return true;
}

bool MainWindow::save_project() {
    if (busy_refusal()) {
        return false;
    }
    const QString current = app_.read_document(
        [](const Document& document) { return QString::fromStdString(document.path()); });
    if (current.isEmpty()) {
        return save_project_as();
    }
    try {
        app_.save_document();
    } catch (const std::exception& e) {
        report_error(tr("Could not save project"), e);
        return false;
    }
    statusBar()->showMessage(tr("Saved"), 4000);
    return true;
}

bool MainWindow::save_project_as() {
    if (busy_refusal()) {
        return false;
    }
    const auto current = app_.read_document([](const Document& document) {
        return QPair<QString, QString>(QString::fromStdString(document.path()),
                                       document_title_of(document));
    });
    const QString suggested =
        current.first.isEmpty() ? current.second + QStringLiteral(".psx") : current.first;
    QString path = save_path_handler_(suggested);
    if (path.isEmpty()) {
        return false;
    }
    if (QFileInfo(path).suffix().isEmpty()) {
        path += QStringLiteral(".psx");
    }
    try {
        app_.save_document_as(path.toStdString());
    } catch (const std::exception& e) {
        report_error(tr("Could not save project"), e);
        return false;
    }
    statusBar()->showMessage(tr("Saved %1").arg(path), 4000);
    return true;
}

bool MainWindow::close_project() {
    if (busy_refusal()) {
        return false;
    }
    if (!confirm_discard()) {
        return false;
    }
    // Closing leaves no project open, so the start screen takes the central area again.
    start_page_ = true;
    app_.new_document("");
    update_central_page();
    statusBar()->showMessage(tr("Project closed"), 4000);
    return true;
}

// --- Start screen -------------------------------------------------------------------------

void MainWindow::show_start_page() {
    stack_->setCurrentWidget(start_screen_);
    // The launcher re-reads the recent list every time it comes up: a project may have been
    // opened and closed since the list was built, and a recent file may have been deleted.
    start_screen_->reload();
}

void MainWindow::show_viewport_page() {
    stack_->setCurrentWidget(central_tabs_);
}

void MainWindow::open_photo(std::int32_t camera_id) {
    if (photo_view_ == nullptr || central_tabs_ == nullptr) {
        return;
    }
    // Opening a photo is a request for the project view, so the launcher gives way first.
    start_page_ = false;
    update_central_page();
    if (!photo_view_->set_camera(camera_id)) {
        return;
    }
    central_tabs_->setCurrentWidget(photo_view_);
}

void MainWindow::open_ortho_view() {
    if (ortho_view_ == nullptr || central_tabs_ == nullptr) {
        return;
    }
    start_page_ = false;
    update_central_page();
    ortho_view_->reload_from_document();
    if (seam_editor_ != nullptr) {
        seam_editor_->refresh();
    }
    central_tabs_->setCurrentWidget(ortho_view_);
}

void MainWindow::update_central_page() {
    // "No project open" means the start screen was requested AND the document is still the
    // empty shell. Anything that puts content in the document (a chunk, a file path) means a
    // project is open, whatever the flag said, so the view takes over.
    if (start_page_) {
        // A running job implies an open project with work in it, and the worker holds the
        // document lock: decide from the job manager rather than reading the document.
        if (app_.jobs().busy()) {
            start_page_ = false;
        } else {
            const bool project_open = app_.read_document([](const Document& document) {
                return !document.path().empty() || !document.workspace().chunks().empty();
            });
            if (project_open) {
                start_page_ = false;
            }
        }
    }
    if (start_page_) {
        show_start_page();
    } else {
        show_viewport_page();
    }
    start_screen_->set_actions_enabled(!app_.jobs().busy());
}

int MainWindow::central_page() const {
    return stack_ == nullptr ? -1 : stack_->currentIndex();
}

bool MainWindow::showing_start_screen() const {
    return stack_ != nullptr && stack_->currentWidget() == start_screen_;
}

bool MainWindow::new_project_from_photos(const QStringList& files) {
    if (files.isEmpty()) {
        return false;
    }
    if (busy_refusal()) {
        return false;
    }
    if (!confirm_discard()) {
        return false;
    }
    try {
        start_page_ = false;
        app_.new_document("");
        // One chunk, then the same AddPhotos task the Workflow menu runs. The chunk addition
        // goes through the command layer so it is undoable like any other edit.
        const std::size_t existing = app_.read_document([](const Document& document) {
            return document.workspace().chunks().size();
        });
        app_.execute(make_add_chunk_command(
            app_.document().workspace(), tr("Chunk %1").arg(existing + 1).toStdString(), -1));
        update_central_page();
    } catch (const std::exception& error) {
        report_error(tr("Could not start the project"), error);
        start_page_ = true;
        update_central_page();
        return false;
    }
    return add_photos_to_active_chunk(files);
}

bool MainWindow::add_photos_to_active_chunk(const QStringList& files) {
    if (files.isEmpty()) {
        return false;
    }
    if (app_.jobs().busy()) {
        statusBar()->showMessage(tr("A task is running. Wait for it to finish first."), 4000);
        return false;
    }
    const std::int32_t chunk_id = app_.read_document([](const Document& document) {
        const Chunk* chunk = document.active_chunk();
        return chunk == nullptr ? std::int32_t{-1} : chunk->id();
    });
    if (chunk_id < 0) {
        report_error(tr("Could not add the photos"), Error("there is no active chunk"));
        return false;
    }
    try {
        // The parameters come from the schema, so a new declared parameter needs no change
        // here; only the file list is bound.
        Params values = make_params(builtin_registry().require("AddPhotos"));
        std::vector<std::string> names;
        names.reserve(static_cast<std::size_t>(files.size()));
        for (const QString& file : files) {
            names.push_back(file.toStdString());
        }
        values.set("filenames", ParamValue(std::move(names)));
        // The Add Photos import options live in Preferences; the schema default
        // (on) applies when the user has never set them.
        values.set("load_xmp_calibration",
                   ParamValue{app_.settings()
                                  .value(QStringLiteral("photos/load_xmp_calibration"), true)
                                  .toBool()});
        app_.jobs().submit("AddPhotos", std::move(values), chunk_id);
    } catch (const std::exception& error) {
        report_error(tr("Could not add the photos"), error);
        return false;
    }
    statusBar()->showMessage(tr("Adding %1 photos").arg(static_cast<qlonglong>(files.size())),
                             4000);
    return true;
}

bool MainWindow::handle_dropped_paths(const QStringList& paths) {
    const DroppedPaths drop = classify_dropped_paths(paths);
    const qsizetype ignored = static_cast<qsizetype>(paths.size()) -
                              (drop.projects.size() + drop.images.size() + drop.folders.size());

    // A project file wins: dropping one project opens it. A drop that mixes a project with
    // images opens the project and IGNORES the rest, because replacing the document with a new
    // photo project is the opposite of what "open this project" means.
    if (!drop.projects.isEmpty()) {
        const bool more = ignored > 0 || drop.images.size() + drop.projects.size() > 1;
        const QString path = drop.projects.front();
        // The note comes after the open: open_project() posts its own status message.
        const bool opened = open_project(path);
        if (opened && more) {
            statusBar()->showMessage(
                tr("Opening %1; the rest of the drop was ignored").arg(QFileInfo(path).fileName()),
                4000);
        }
        return opened;
    }

    if (!drop.images.isEmpty() || !drop.folders.isEmpty()) {
        QStringList photos = drop.images;
        if (!drop.folders.isEmpty()) {
            photos += images_in_directories(drop.folders);
        }
        if (photos.isEmpty()) {
            statusBar()->showMessage(tr("No images found in the dropped folder"), 4000);
            return false;
        }
        const bool started = new_project_from_photos(photos);
        if (started && ignored > 0) {
            // new_project_from_photos() posted "Adding N photos"; say what was left out too.
            statusBar()->showMessage(
                tr("Adding %1 photos; %2 other dropped file(s) ignored")
                    .arg(static_cast<qlonglong>(photos.size()))
                    .arg(static_cast<qlonglong>(ignored)),
                4000);
        }
        return started;
    }

    // Nothing usable: a drop of a PDF, say, does nothing. Say so rather than pretend.
    statusBar()->showMessage(tr("Nothing to open: drop a project file or images"), 4000);
    return false;
}

void MainWindow::clear_export_note() {
    // The Reveal action points at the folder of a file that belonged to the document that is
    // being replaced: keeping it would offer to show an unrelated folder.
    if (reveal_action_ == nullptr) {
        return;
    }
    disconnect(reveal_action_, nullptr, this, nullptr);
    reveal_action_->setToolTip(QString());
    reveal_button_->setVisible(false);
}

void MainWindow::note_export_written(const QString& path) {
    const QFileInfo info(path);
    // The note names the file that was written and offers to show it in the file manager. The
    // button lives on the status strip and is reused by the next export.
    statusBar()->showMessage(tr("Exported %1 to %2").arg(info.fileName(), info.absolutePath()),
                             8000);
    const QString folder = info.absolutePath();
    reveal_action_->setToolTip(tr("Show %1 in the file manager").arg(folder));
    disconnect(reveal_action_, nullptr, this, nullptr);
    connect(reveal_action_, &QAction::triggered, this,
            [folder]() { QDesktopServices::openUrl(QUrl::fromLocalFile(folder)); });
    reveal_button_->setVisible(true);
}

// --- Layout, title, menus ------------------------------------------------------------------

void MainWindow::save_layout() {
    app_.settings().setValue(kGeometryKey, saveGeometry());
    app_.settings().setValue(kStateKey, saveState(kLayoutVersion));
}

void MainWindow::reset_layout() {
    apply_default_layout();
}

void MainWindow::retry_with_lower_settings(quint64 job_id) {
    const std::optional<JobManager::Job> job = app_.jobs().job(job_id);
    if (!job || workflow_ == nullptr) {
        return;
    }
    workflow_->run(job->task.toStdString(), lower_memory_presets(job->task.toStdString(), job->params));
}

QDockWidget* MainWindow::dock(const QString& object_name) const {
    return findChild<QDockWidget*>(object_name);
}

void MainWindow::update_title() {
    setWindowTitle(tr("%1[*] - alphashape").arg(app_.document_title()));
    setWindowModified(app_.dirty());
}

void MainWindow::update_undo_actions() {
    const UndoStack& stack = app_.undo_stack();
    const bool idle = !app_.jobs().busy();  // the document belongs to the job until it ends
    undo_action_->setEnabled(stack.can_undo() && idle);
    undo_action_->setText(stack.can_undo() ? QString::fromStdString(stack.undo_label())
                                           : tr("Undo"));
    redo_action_->setEnabled(stack.can_redo() && idle);
    redo_action_->setText(stack.can_redo() ? QString::fromStdString(stack.redo_label())
                                           : tr("Redo"));
}

void MainWindow::update_recent_menu() {
    const QStringList recent = app_.recent_files();
    for (int i = 0; i < recent_actions_.size(); ++i) {
        QAction* entry = recent_actions_[i];
        const bool used = i < recent.size();
        entry->setVisible(used);
        if (used) {
            entry->setText(QFileInfo(recent[i]).fileName());
            entry->setToolTip(recent[i]);
            entry->setData(recent[i]);
        }
    }
    recent_clear_->setEnabled(!recent.isEmpty());
    recent_menu_->setEnabled(!recent.isEmpty() && !app_.jobs().busy());
}

QString MainWindow::about_text() const {
    return tr("alphashape %1\n\n"
              "An open-source photogrammetry suite.\n"
              "Licensed under the GNU General Public License, version 3 or (at your option) "
              "any later version.\n"
              "Built with Qt %2 (LGPL-3).\n\n%3")
        .arg(QStringLiteral(ALPHASHAPE_GUI_VERSION), QString::fromLatin1(qVersion()),
             QString::fromLatin1(kRepositoryUrl));
}

void MainWindow::show_about() {
    AboutDialog dialog(QStringLiteral(ALPHASHAPE_GUI_VERSION), about_text(), this);
    dialog.exec();
}

void MainWindow::show_preferences() {
    PreferencesDialog dialog(*update_checker_, app_.settings(), this);
    connect(&dialog, &PreferencesDialog::check_requested, this,
            [this]() { check_for_updates(true); });
    connect(&dialog, &PreferencesDialog::preferences_changed, this,
            [this](const Preferences& prefs) { app_.apply_preferences(prefs); });
    connect(&dialog, &PreferencesDialog::theme_requested, this,
            [this](ThemeMode mode) { app_.set_theme(mode); });
    dialog.set_scratch_parents_provider([this]() {
        std::vector<std::filesystem::path> parents{system_scratch_parent()};
        // The project's own scratch folder; the path is not read while a job holds the document.
        if (!app_.jobs().busy()) {
            const std::string path =
                app_.read_document([](const Document& document) { return document.path(); });
            if (!path.empty()) {
                parents.push_back(project_scratch_parent(path));
            }
        }
        return parents;
    });
    dialog.exec();
}

void MainWindow::show_shortcuts() {
    ShortcutsEditor editor(this, app_.settings(), this);
    editor.exec();
}

HelpBrowser* MainWindow::help_browser() {
    if (help_browser_ == nullptr) {
        help_browser_ = new HelpBrowser(this);
    }
    return help_browser_;
}

void MainWindow::show_help() {
    HelpBrowser* browser = help_browser();
    browser->show_contents();
    browser->show();
    browser->raise();
    browser->activateWindow();
}

void MainWindow::show_run_script() {
    RunScriptDialog dialog(app_.settings(), this);
    connect(&dialog, &RunScriptDialog::run_requested, this, [this](const QString& path) {
        console_dock_->show();
        console_dock_->raise();
        console_pane_->run_script(path);
    });
    dialog.exec();
}

void MainWindow::apply_preferences_to_ui() {
    const int size = app_.preferences().icon_size;
    const QList<QToolButton*> buttons = findChildren<QToolButton*>();
    for (QToolButton* button : buttons) {
        button->setIconSize(QSize(size, size));
    }
}

void MainWindow::set_sample_handler(SampleHandler handler) {
    sample_handler_ = std::move(handler);
}

void MainWindow::set_notice_handler(NoticeHandler handler) {
    notice_handler_ = std::move(handler);
}

bool MainWindow::try_sample_project() {
    if (busy_refusal()) {
        return false;
    }
    QStringList photos;
    if (sample_handler_) {
        photos = sample_handler_();
    } else {
        SampleDialog dialog(SampleDialog::default_folder(), this);
        if (dialog.exec() == QDialog::Accepted) {
            photos = dialog.photos();
        }
    }
    if (photos.isEmpty()) {
        return false;
    }
    if (!new_project_from_photos(photos)) {
        return false;
    }
    const QString title = tr("Sample project");
    const QString text =
        tr("The %1 sample photographs are being added to a new project.\n\n"
           "Next: choose Workflow > Match Photos, then Workflow > Align Cameras. Align Cameras "
           "places the photographs in 3-D; the later steps build the dense cloud, the model, "
           "the elevation model and the orthomosaic.\n\n"
           "The photographs are from OpenDroneMap's Brighton Beach sample (BSD 2-Clause "
           "licence, included with the files).")
            .arg(photos.size());
    if (notice_handler_) {
        notice_handler_(title, text);
    } else {
        QMessageBox::information(this, title, text);
    }
    return true;
}

void MainWindow::check_for_updates(bool manual) {
    update_checker_->check(manual, [this, manual](const CheckResult& result) {
        on_update_result(result, !manual);
    });
}

void MainWindow::on_update_result(const CheckResult& result, bool automatic) {
    if (update_result_handler_) {
        update_result_handler_(result, automatic);
        return;
    }
    if (automatic) {
        // The startup check only notifies: a status-strip button, never a modal
        // window and never anything that touches a running job.
        if (result.status == CheckResult::Status::Available) {
            show_update_notice(result.release);
        }
        return;
    }
    switch (result.status) {
        case CheckResult::Status::UpToDate:
            if (result.skipped) {
                QMessageBox::information(
                    this, tr("Check for Updates"),
                    tr("You chose to skip this version. Choose Help > Check for Updates "
                       "to see it again."));
            } else {
                QMessageBox::information(
                    this, tr("Check for Updates"),
                    tr("alphashape %1 is up to date.")
                        .arg(QString::fromStdString(running_version())));
            }
            break;
        case CheckResult::Status::Available:
            show_update_dialog(result.release);
            break;
        case CheckResult::Status::Error:
            QMessageBox::warning(this, tr("Check for Updates"),
                                 QString::fromStdString(result.error));
            break;
    }
}

void MainWindow::show_update_dialog(const update::Release& release) {
    CheckResult result;
    result.status = CheckResult::Status::Available;
    result.release = release;
    UpdateDialog dialog(result, *update_checker_, this);
    dialog.exec();
}

void MainWindow::show_update_notice(const update::Release& release) {
    pending_update_ = release;
    update_button_->setText(
        tr("Update %1 available").arg(QString::fromStdString(release.version.to_string())));
    update_button_->setToolTip(tr("Open the update window"));
    update_button_->setVisible(true);
    statusBar()->showMessage(tr("A newer version of alphashape is available."), 8000);
}

void MainWindow::closeEvent(QCloseEvent* event) {
    JobManager& jobs = app_.jobs();
    if (jobs.busy()) {
        const std::optional<JobManager::JobId> running = jobs.running_job();
        const std::optional<JobManager::Job> current =
            running ? jobs.job(*running) : std::optional<JobManager::Job>{};
        if (!cancel_jobs_handler_(current ? current->task : tr("A job"))) {
            event->ignore();
            return;
        }
        jobs.cancel_all_and_wait();
    }
    if (!confirm_discard()) {
        event->ignore();
        return;
    }
    save_layout();
    QMainWindow::closeEvent(event);
}

}  // namespace alphashape::gui
