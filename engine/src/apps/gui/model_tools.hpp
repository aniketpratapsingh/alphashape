#pragma once

// CloudModelTools: the PointCloud and Model menus.
//
// Both menus are driven by the engine's task registry. A table below names the tasks each menu
// offers and their menu text; an entry whose task is not registered in this build is simply not
// shown, so a task that lands later (RefineModel, ColorizeModel, ...) appears without a code
// change. Nothing here knows a task's parameters: the dialog is a TaskDialog generated from the
// task's schema, and an entry without an ellipsis submits the schema defaults.
//
// Edits that have an undoable engine command (crop, remove, invert, assign class, transform
// vertices) go through GuiApp::execute, so each is one entry in the undo history; the rest are
// jobs on the JobManager. Every entry is enabled only when the active chunk has what it needs
// (a point cloud, a selection, a model) and no job is running; the tooltip says what is missing.
//
// Every user interaction goes through a replaceable hook so the tests can drive the whole flow
// without a modal dialog.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <QObject>
#include <QString>

#include "apps/gui/viewer/cloud_tools.hpp"
#include "common/tasks/params.hpp"

class QAction;
class QActionGroup;
class QMenu;
class QMenuBar;
class QWidget;

namespace alphashape {
class Chunk;
}

namespace alphashape::cloud {
struct Statistics;
}

namespace alphashape::gui {

class GuiApp;
class ViewportWidget;

/// How a menu entry runs.
enum class ToolKind : std::uint8_t {
    Dialog,   ///< a TaskDialog, then a job
    Direct,   ///< a job with the schema defaults, no dialog
};

/// What a task needs from the active chunk.
enum class ToolNeeds : std::uint8_t {
    Chunk,      ///< any active chunk
    Cloud,      ///< a point cloud
    Selection,  ///< a point cloud with a selection
    Model,      ///< a model
};

/// One task entry of a menu.
struct ToolEntry {
    std::string task;     ///< registry name
    QString text;         ///< menu text
    QString object_name;  ///< action objectName
    ToolKind kind = ToolKind::Dialog;
    /// What the active chunk must hold for the entry to run.
    ToolNeeds needs = ToolNeeds::Cloud;
    /// True when the task removes data and cannot be undone: a direct entry asks first, a
    /// dialog's OK button takes the outline-error role.
    bool destructive = false;
};

/// What the active chunk holds, for the enabled state of the entries. Plain numbers, read under
/// the document lock.
struct ToolFacts {
    bool has_chunk = false;
    std::size_t points = 0;
    std::size_t selected_points = 0;
    std::size_t vertices = 0;
    std::size_t faces = 0;
    std::size_t selected_vertices = 0;  ///< the viewport's model selection
};

/// Text of the statistics dialog for a cloud (counts, bounds, centroid, classes).
QString describe_statistics(const cloud::Statistics& stats);

class CloudModelTools : public QObject {
    Q_OBJECT

public:
    /// Appends the "Point Cloud" and "Model" menus to `menu_bar`. `dialog_parent` owns the
    /// dialogs.
    CloudModelTools(GuiApp& app, ViewportWidget* viewport, QMenuBar* menu_bar,
                    QWidget* dialog_parent);

    /// The task entries of each menu, in menu order. Built per call so the texts are translated
    /// when the window is built.
    static std::vector<ToolEntry> point_cloud_entries();
    static std::vector<ToolEntry> model_entries();

    /// The tasks of both tables that are registered in this build (what the menus show).
    static std::vector<std::string> registered_tasks();

    QMenu* point_cloud_menu() const { return point_cloud_menu_; }
    QMenu* model_menu() const { return model_menu_; }
    /// The action of a task, or nullptr.
    QAction* action(const std::string& task) const;
    /// The exclusive viewport-tool actions (Rectangle, Lasso, Brush) and the display-mode
    /// actions, in menu order.
    const std::vector<QAction*>& tool_actions() const { return tool_actions_; }
    const std::vector<QAction*>& display_actions() const { return display_actions_; }

    /// What the active chunk holds right now (zeros without a chunk).
    ToolFacts facts() const;

    /// Why `entry` cannot run right now ("" = it can).
    QString unavailable_reason(const ToolEntry& entry, const ToolFacts& facts) const;

    /// Run a task entry as triggering its action does. False when unavailable, cancelled or the
    /// submission failed.
    bool run(const std::string& task);

    // The undoable edits. Each returns true when a command was executed.
    bool crop_selected_points();
    bool remove_selected_points();
    bool invert_point_selection();
    /// Opens the AssignClass dialog (class_value comes from its schema), then executes the
    /// command; one undo entry.
    bool assign_class();
    bool crop_model_selection();
    bool remove_model_selection();
    bool invert_model_selection();
    /// Apply the chunk transform (`name` "chunk") or its inverse ("chunk_inverse") to the model.
    bool transform_model_vertices(const std::string& name);
    /// Show the statistics of the active chunk's point cloud / model.
    void show_statistics();
    /// Open the Assign Images dialog for the active chunk's model (faces pinned to a camera for
    /// BuildTexture's use_assigned_images). True when the dialog changed the document.
    bool assign_images();

    /// Asked for a task's parameters; nullopt = cancelled. The count line (when `info` is not
    /// empty) is shown above the parameters. Default: a TaskDialog.
    using ParamsHandler = std::function<std::optional<Params>(const std::string& task,
                                                              const QString& info, bool destructive)>;
    void set_params_handler(ParamsHandler handler);
    /// Receives the finished request. Default: JobManager::submit. May throw alphashape::Error.
    using SubmitHandler =
        std::function<void(const std::string& task, Params params, std::int32_t chunk_id)>;
    void set_submit_handler(SubmitHandler handler);
    using ErrorHandler = std::function<void(const QString& title, const QString& message)>;
    void set_error_handler(ErrorHandler handler);
    /// Shows a read-only text (statistics). Default: a message box.
    using InfoHandler = std::function<void(const QString& title, const QString& text)>;
    void set_info_handler(InfoHandler handler);
    /// Runs the Assign Images dialog for (chunk id, the viewport's vertex selection); returns
    /// true when it changed the document. Default: an AssignImageDialog, run modally.
    using AssignImagesHandler =
        std::function<bool(std::int32_t chunk_id, std::vector<std::uint8_t> vertex_selection)>;
    void set_assign_images_handler(AssignImagesHandler handler);
    /// Asks which transform to apply (returns "chunk" / "chunk_inverse"; "" = cancelled).
    using TransformHandler = std::function<std::string()>;
    void set_transform_handler(TransformHandler handler);

    /// Recompute every action's enabled state and tooltip.
    void update_enabled();

private:
    struct Bound {
        ToolEntry entry;
        QAction* action = nullptr;
    };

    void build_point_cloud_menu_into(QMenuBar* menu_bar);
    void build_model_menu_into(QMenuBar* menu_bar);
    /// One action per entry whose task is registered; each runs through run().
    void add_task_actions(QMenu* menu, const std::vector<ToolEntry>& entries);
    QAction* add_command_action(QMenu* menu, const QString& object_name, const QString& text,
                                std::function<void()> handler);
    std::optional<std::int32_t> active_chunk_id() const;
    /// Run `fn` with the active chunk under the shared lock; false when there is none.
    bool with_chunk(const std::function<void(const Chunk&)>& fn) const;
    bool execute_command(const std::function<std::unique_ptr<AbstractCommand>(const Chunk&)>& make,
                         const QString& failure_title);

    GuiApp& app_;
    ViewportWidget* viewport_;
    QWidget* dialog_parent_;
    QMenu* point_cloud_menu_ = nullptr;
    QMenu* model_menu_ = nullptr;
    std::vector<Bound> bound_;
    QActionGroup* tool_group_ = nullptr;
    std::vector<QAction*> tool_actions_;
    std::vector<QAction*> display_actions_;
    /// Command-style actions (selection edits) and the facts they depend on.
    QAction* crop_points_ = nullptr;
    QAction* remove_points_ = nullptr;
    QAction* invert_points_ = nullptr;
    QAction* assign_class_ = nullptr;
    QAction* crop_model_ = nullptr;
    QAction* remove_model_ = nullptr;
    QAction* invert_model_ = nullptr;
    QAction* transform_model_ = nullptr;
    QAction* assign_images_ = nullptr;
    QAction* statistics_points_ = nullptr;
    QAction* statistics_model_ = nullptr;
    ParamsHandler params_handler_;
    SubmitHandler submit_handler_;
    ErrorHandler error_handler_;
    InfoHandler info_handler_;
    TransformHandler transform_handler_;
    AssignImagesHandler assign_images_handler_;
};

}  // namespace alphashape::gui
