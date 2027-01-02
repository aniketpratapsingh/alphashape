#pragma once

#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <QList>
#include <QMainWindow>
#include <QString>
#include <QStringList>

#include "common/tasks/params.hpp"
#include "common/update/release.hpp"

class QAction;
class QActionGroup;
class QDockWidget;
class QLabel;
class QProgressBar;
class QStackedWidget;
class QTabWidget;
class QToolButton;
class QMenu;

namespace alphashape::gui {

class AccessibilityController;
struct CheckResult;
class ExportController;
class GuiApp;
class HelpBrowser;
class LogPane;
class QueuePane;
class ConsolePane;
class PhotoView;
class PhotosPane;
class PropertiesPane;
class ReferencePane;
class StartScreen;
class UpdateChecker;
class UpdateSource;
class ViewportWidget;
class CloudModelTools;
class WorkflowController;
class OrthoView;
class SeamEditor;
class DemEditTools;
class MeasureDem;
enum class RegionGizmoMode;
class WorkspacePane;
class WorkspaceSelection;

/// What the user chose when asked about unsaved changes.
enum class UnsavedChoice { Save, Discard, Cancel };

/// The application window: a viewport in the centre, the Workspace dock on the left, the
/// Properties dock on the right, the Photos and Log docks (tabbed) along the bottom, a menu
/// bar and a status strip. The docks hold placeholders until their own components land.
///
/// The central area is a two-page stack: the 3-D viewport and the start screen. The start screen
/// shows while no project is open (on startup without a file argument, and after File > Close);
/// anything that opens or starts a project switches to the viewport. It is deliberately a
/// Widgets page rather than a QML view, so the application needs no QML runtime.
///
/// Every action, menu and dock has a stable objectName ("action.file.save", "menu.view",
/// "dock.workspace", ...), which the tests and later shortcut/command code rely on.
class MainWindow : public QMainWindow {
    Q_OBJECT

public:
    explicit MainWindow(GuiApp& app, QWidget* parent = nullptr);
    ~MainWindow() override;

    // --- Interaction hooks. Defaults show the usual Qt dialogs; tests replace them. ---

    /// Asked when the project has unsaved changes and the user is about to lose them
    /// (New, Open, Close, window close). The argument is the project name.
    using UnsavedHandler = std::function<UnsavedChoice(const QString& project_name)>;
    void set_unsaved_handler(UnsavedHandler handler);
    /// Returns the project file to open ("" = cancelled).
    using OpenPathHandler = std::function<QString()>;
    void set_open_path_handler(OpenPathHandler handler);
    /// Returns the file to save to, given a suggestion ("" = cancelled).
    using SavePathHandler = std::function<QString(const QString& suggested)>;
    void set_save_path_handler(SavePathHandler handler);
    /// Told about a failed file operation (title, message). Default: a critical message box.
    using ErrorHandler = std::function<void(const QString& title, const QString& message)>;
    void set_error_handler(ErrorHandler handler);
    /// Asked a yes/no question before a destructive or easily misused action (title, text);
    /// true = go ahead. Default: a Question message box that defaults to "No".
    using ConfirmHandler = std::function<bool(const QString& title, const QString& text)>;
    void set_confirm_handler(ConfirmHandler handler);
    /// Receives the tasks the window submits directly, without a parameter dialog (Reset
    /// Alignment), and those the Workflow menu submits. Default: JobManager::submit. May throw
    /// alphashape::Error.
    using SubmitHandler = std::function<void(const std::string& task, Params params,
                                             std::int32_t chunk_id)>;
    void set_submit_handler(SubmitHandler handler);
    /// The selection of the Workspace tree (tests drive it; the Tools menu reads it).
    WorkspaceSelection* workspace_selection() const { return selection_; }

    /// Asked when the window is closed while a job runs; true = cancel the job and quit. The
    /// argument is the running task's name.
    using CancelJobsHandler = std::function<bool(const QString& task_name)>;
    void set_cancel_jobs_handler(CancelJobsHandler handler);

    // --- Updates ---

    /// Replace the network seam of the update checker (tests use a fake; the
    /// GUI tests are also run with ALPHASHAPE_NO_UPDATE_CHECK=1).
    void set_update_source(std::unique_ptr<UpdateSource> source);
    UpdateChecker& update_checker() { return *update_checker_; }
    /// Told about every check result. `automatic` is true for the silent
    /// startup check. Replaces the default dialogs/status notice.
    using UpdateResultHandler = std::function<void(const CheckResult&, bool automatic)>;
    void set_update_result_handler(UpdateResultHandler handler);

    // --- Sample project ---

    /// Asked for the photographs of the sample project (empty = cancelled). Default: the
    /// SampleDialog, which downloads, verifies and unpacks them after the user agrees. Tests
    /// replace it so no socket is opened.
    using SampleHandler = std::function<QStringList()>;
    void set_sample_handler(SampleHandler handler);
    /// Shown a title and a text after the sample project started (default: an information box).
    using NoticeHandler = std::function<void(const QString& title, const QString& text)>;
    void set_notice_handler(NoticeHandler handler);
    /// Help > Try the Sample Project: get the sample photographs, start a project with them and
    /// say what to do next. False when the user cancelled or something failed.
    bool try_sample_project();

    // --- Project operations (what the File menu does). Each returns false if cancelled or
    // failed; failures are reported through the error handler. ---

    /// Ask what to do with unsaved changes; true when it is fine to replace the document.
    bool confirm_discard();
    bool new_project();
    bool open_project();                      ///< asks for a path through the open handler
    bool open_project(const QString& path);
    bool save_project();
    bool save_project_as();
    bool close_project();

    /// Act on a drag-and-drop of `paths`: a project file opens it (and wins over anything else
    /// in the drop), images or folders start a new project with the images they hold, and
    /// anything else is ignored with a note. False when there was nothing usable.
    bool handle_dropped_paths(const QStringList& paths);

    // --- Layout ---

    /// Persist geometry and dock layout to the settings.
    void save_layout();
    /// Restore the default dock arrangement (View > Reset layout).
    void reset_layout();

    QDockWidget* dock(const QString& object_name) const;

    /// The Console dock's pane (the Python prompt). `--gui -r script.py` runs its script here.
    ConsolePane* console_pane() const { return console_pane_; }
    QueuePane* queue_pane() const { return queue_pane_; }
    /// The Workflow menu's controller (task actions and their hooks).
    WorkflowController& workflow() { return *workflow_; }
    /// The Point Cloud and Model menus.
    CloudModelTools& cloud_model_tools() { return *cloud_model_tools_; }
    /// The File > Export submenu's controller.
    ExportController& exports() { return *export_controller_; }
    /// Names, focus order, F6 / Ctrl+Tab and job announcements.
    AccessibilityController& accessibility() { return *accessibility_; }
    /// The central-area start screen ("startScreen"), shown while no project is open.
    StartScreen* start_screen() const { return start_screen_; }
    /// The 3-D view: page 0 of the central stack ("viewport").
    ViewportWidget* viewport() const { return viewport_; }
    /// The Photo tab's view ("photo.view"): one camera's image with its markers.
    PhotoView* photo_view() const { return photo_view_; }
    /// The Ortho tab's view ("ortho.view"): the chunk's orthomosaic with the seam editor and
    /// the DEM edit tools over it.
    OrthoView* ortho_view() const { return ortho_view_; }
    /// The seamline editor over the ortho view.
    SeamEditor* seam_editor() const { return seam_editor_; }
    /// The DEM edit tools over the ortho view.
    DemEditTools* dem_edit_tools() const { return dem_edit_tools_; }
    /// The Profile and Volume measurement tools over the ortho view.
    MeasureDem* measure_dem() const { return measure_dem_; }
    /// Show the Ortho tab and reload it from the active chunk.
    void open_ortho_view();
    /// The central tabs ("centralTabs"): tab 0 "Model" holds the viewport, tab 1 "Photo" the
    /// photo view, tab 2 "Ortho" the ortho view. Page 0 of the central stack.
    QTabWidget* central_tabs() const { return central_tabs_; }
    /// Show the Photo tab and open `camera_id` in it.
    void open_photo(std::int32_t camera_id);
    /// The central-area stack: page 0 is the viewport ("viewport"), page 1 the start screen.
    /// Exposed so a test can say which page is showing without guessing by visibility.
    QStackedWidget* central_stack() const { return stack_; }
    /// The central page currently showing (0 = viewport, 1 = start screen).
    int central_page() const;
    /// True when the start screen is the visible central page.
    bool showing_start_screen() const;

    /// Text of the About box (version and licence).
    QString about_text() const;

    /// Help > Contents: the documentation window, created on first use.
    HelpBrowser* help_browser();

protected:
    void closeEvent(QCloseEvent* event) override;

private:
    void create_docks();
    void create_actions();
    void create_menus();
    void create_status_strip();
    /// Enable the Tools actions only when their dialog can run.
    void update_marker_actions();
    /// The active chunk id, or -1 when there is none (the caller must not be busy).
    std::int32_t usable_chunk_id() const;
    void show_transform_dialog();
    void run_update_transform();
    void reset_transform();
    /// Tools > Raster Calculator...: the expression dialog, then a TransformRaster job.
    void show_raster_calculator();
    /// Tools > Transform Raster...: the TransformRaster parameter dialog.
    void show_transform_raster();
    /// The ortho view's Profile / Volume measurement tools.
    void set_measure_tool(int tool);
    void set_region_mode(RegionGizmoMode mode);
    /// Ask for params through the task's dialog and submit it for the active
    /// chunk. The dialog is the marker-specific one for DetectMarkers.
    void run_marker_task(const std::string& task);
    /// Print Markers is dialog-only: it never touches the document.
    void show_print_markers();
    /// Tools > Show Matching Graph: a snapshot of the active chunk's matches in a dialog.
    void show_match_graph();
    /// Tools > Components...: the camera components of the active chunk in a dialog.
    void show_components();
    /// Tools > Camera Group Rig...: the rig flag of the selected camera group.
    void edit_camera_group_rig();
    /// Tools > Reset Alignment: after a confirmation, AlignCameras with reset_alignment on.
    void reset_alignment();
    /// Tools > Align Selected Cameras / Align by Reference: AlignCameras with `cameras` set to
    /// the cameras selected in the Workspace, or with by_reference on.
    void align_selected_cameras();
    void align_by_reference();
    /// Cameras selected in the Workspace that belong to the active chunk (empty while busy).
    std::vector<std::int32_t> selected_camera_ids() const;
    bool active_chunk_has_reference_locations() const;
    /// Tools > Thin Tie Points...: a warning that it belongs after alignment, then the dialog.
    void thin_tie_points();
    void apply_default_layout();
    void update_title();
    void update_undo_actions();
    void update_recent_menu();
    void update_job_ui();
    /// Open the dialog of a job that failed on the memory budget, with its settings and the
    /// task's out-of-core switch on.
    void retry_with_lower_settings(quint64 job_id);
    void on_job_progress(double percent, const QString& stage, qint64 eta_ms);
    /// `export_note`: the export controller queued this job and posts its own, more specific
    /// note (the generic "Task finished" would only overwrite it). `export_task`: the job's name
    /// starts with "Export", which covers an export the controller did not queue.
    void on_job_finished(int state, const QString& message, bool export_note, bool export_task);
    void show_about();
    void show_preferences();
    void show_shortcuts();
    void show_help();
    void show_run_script();
    /// Preference values that live in widgets (icon size) follow GuiApp::preferences().
    void apply_preferences_to_ui();
    /// `manual` checks bypass the throttle and always report a result through
    /// on_update_result(); an automatic check is silent when nothing is new.
    void check_for_updates(bool manual);
    void on_update_result(const CheckResult& result, bool automatic);
    void show_update_dialog(const update::Release& release);
    /// Non-modal notice for the silent startup check (status strip button).
    void show_update_notice(const update::Release& release);
    void report_error(const QString& title, const std::exception& error);
    /// True when a job owns the document: posts the "wait for it" note and asks the caller to
    /// return false. Every operation that reaches a GuiApp document call must ask first.
    bool busy_refusal();
    QAction* make_action(const QString& object_name, const QString& text,
                         const QKeySequence& shortcut = {});

    // --- Start screen and exports ---

    /// Show the start screen page (no project open) or the viewport page.
    void show_start_page();
    void show_viewport_page();
    /// Pick the page the document implies: the start screen for an empty, unsaved project.
    void update_central_page();
    /// Start a project from `files`: a new document with one chunk, then AddPhotos through the
    /// job manager (the same path the Workflow menu's AddPhotos uses).
    bool new_project_from_photos(const QStringList& files);
    /// Run AddPhotos on the active chunk for `files`.
    bool add_photos_to_active_chunk(const QStringList& files);
    /// Status-bar note with a Reveal action after an export finished.
    void note_export_written(const QString& path);
    /// Drop the Reveal button: the export it pointed at belonged to a document that is gone.
    void clear_export_note();

    GuiApp& app_;
    UnsavedHandler unsaved_handler_;
    OpenPathHandler open_path_handler_;
    SavePathHandler save_path_handler_;
    ErrorHandler error_handler_;
    ConfirmHandler confirm_handler_;
    SubmitHandler submit_handler_;
    CancelJobsHandler cancel_jobs_handler_;

    QDockWidget* workspace_dock_ = nullptr;
    QDockWidget* properties_dock_ = nullptr;
#if defined(ALPHASHAPE_USE_PROJ)
    QDockWidget* reference_dock_ = nullptr;
#endif
    QDockWidget* photos_dock_ = nullptr;
    QDockWidget* log_dock_ = nullptr;
    QDockWidget* console_dock_ = nullptr;
    QDockWidget* queue_dock_ = nullptr;
    QStackedWidget* stack_ = nullptr;   ///< central area: viewport / start screen
    QTabWidget* central_tabs_ = nullptr;  ///< page 0 of the stack: Model / Photo
    ViewportWidget* viewport_ = nullptr;
    PhotoView* photo_view_ = nullptr;
    OrthoView* ortho_view_ = nullptr;
    SeamEditor* seam_editor_ = nullptr;
    DemEditTools* dem_edit_tools_ = nullptr;
    MeasureDem* measure_dem_ = nullptr;
    StartScreen* start_screen_ = nullptr;
    WorkspaceSelection* selection_ = nullptr;  ///< tree -> Properties, Photos panes and viewport
    WorkspacePane* workspace_pane_ = nullptr;
    PropertiesPane* properties_pane_ = nullptr;
#if defined(ALPHASHAPE_USE_PROJ)
    ReferencePane* reference_pane_ = nullptr;
#endif
    PhotosPane* photos_pane_ = nullptr;
    LogPane* log_pane_ = nullptr;
    ConsolePane* console_pane_ = nullptr;
    QueuePane* queue_pane_ = nullptr;
    WorkflowController* workflow_ = nullptr;
    CloudModelTools* cloud_model_tools_ = nullptr;
    ExportController* export_controller_ = nullptr;
    AccessibilityController* accessibility_ = nullptr;  ///< child of the window
    QLabel* jobs_label_ = nullptr;          ///< stage / idle text ("status.jobs")
    QProgressBar* jobs_progress_ = nullptr; ///< "status.progress", visible while a job runs
    QToolButton* jobs_cancel_ = nullptr;    ///< "status.cancel", visible while a job runs
    QList<QAction*> project_actions_;       ///< actions that touch the document
    /// The "Reveal" action of the last export note, and the status-strip button showing it.
    QAction* reveal_action_ = nullptr;
    QToolButton* reveal_button_ = nullptr;
    QToolButton* update_button_ = nullptr;  ///< "status.update", shown when a release is waiting
    QLabel* readout_label_ = nullptr;       ///< "status.readout", the raster view's pointer readout
    std::unique_ptr<UpdateChecker> update_checker_;
    UpdateResultHandler update_result_handler_;
    SampleHandler sample_handler_;
    NoticeHandler notice_handler_;
    std::optional<update::Release> pending_update_;

    HelpBrowser* help_browser_ = nullptr;
    QMenu* recent_menu_ = nullptr;
    QMenu* export_menu_ = nullptr;
    /// True while the start screen is the intended central page (no project open). Explicit
    /// rather than derived from the document: "File > New" on an empty project must stay on
    /// the viewport, and "-new" at startup is a request for an empty project, not for the
    /// start screen.
    bool start_page_ = false;
    QList<QAction*> recent_actions_;  ///< fixed pool, shown or hidden as the list changes
    QAction* recent_clear_ = nullptr;
    QAction* undo_action_ = nullptr;
    QAction* redo_action_ = nullptr;
    QAction* theme_light_ = nullptr;
    QAction* theme_dark_ = nullptr;
    /// Tools menu: the two detection tasks and the sheet printer.
    QAction* detect_markers_action_ = nullptr;
    QAction* detect_fiducials_action_ = nullptr;
    QAction* print_markers_action_ = nullptr;
    QAction* match_graph_action_ = nullptr;
    /// View > Basemap: the opt-in map layer under the 2-D views.
    QAction* basemap_action_ = nullptr;
    QAction* reset_alignment_action_ = nullptr;
    QAction* align_selected_action_ = nullptr;
    QAction* align_by_reference_action_ = nullptr;
    QAction* components_action_ = nullptr;
    QAction* camera_group_rig_action_ = nullptr;
    /// Region gizmo modes (exclusive) and the object transform actions.
    QActionGroup* region_mode_group_ = nullptr;
    QAction* region_move_action_ = nullptr;
    QAction* region_resize_action_ = nullptr;
    QAction* region_rotate_action_ = nullptr;
    QAction* transform_object_action_ = nullptr;
    QAction* update_transform_action_ = nullptr;
    QAction* reset_transform_action_ = nullptr;
    /// Tools menu: the raster calculator and transform dialogs, and the two measurement tools.
    QAction* raster_calculator_action_ = nullptr;
    QAction* transform_raster_action_ = nullptr;
    QAction* measure_profile_action_ = nullptr;
    QAction* measure_volume_action_ = nullptr;
    /// Tools menu: the photo tasks that are not Workflow steps (Convert Images, the reflectance
    /// panels), keyed by task name.
    std::vector<std::pair<std::string, QAction*>> photo_task_actions_;
};

}  // namespace alphashape::gui
