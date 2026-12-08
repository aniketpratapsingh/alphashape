#include "apps/gui/model_tools.hpp"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <QAction>
#include <QActionGroup>
#include <QComboBox>
#include <QDialog>
#include <QDialogButtonBox>
#include <QMenu>
#include <QMenuBar>
#include <QMessageBox>
#include <QVBoxLayout>

#include "apps/gui/app.hpp"
#include "apps/gui/assign_image_dialog.hpp"
#include "apps/gui/jobs/estimate.hpp"
#include "apps/gui/modal_hooks.hpp"
#include "apps/gui/task_dialog.hpp"
#include "apps/gui/viewer/cloud_tools.hpp"
#include "apps/gui/viewer/viewport_widget.hpp"
#include "common/algorithm/point_cloud/select_task.hpp"
#include "common/algorithm/point_cloud/statistics.hpp"
#include "common/commands/cloud_commands.hpp"
#include "common/commands/mesh_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "model/cloud/cloud_ops.hpp"
#include "model/cloud/point_attributes.hpp"
#include "model/mesh/mesh.hpp"
#include "model/mesh/selection_ops.hpp"

namespace alphashape::gui {

namespace {

ToolEntry entry(const char* task, const char* object_name, const QString& text, ToolKind kind,
                ToolNeeds needs, bool destructive = false) {
    ToolEntry result;
    result.task = task;
    result.object_name = QString::fromLatin1(object_name);
    result.text = text;
    result.kind = kind;
    result.needs = needs;
    result.destructive = destructive;
    return result;
}

/// The selection tasks of the "Select" submenu.
std::vector<ToolEntry> select_entries() {
    const auto tr = [](const char* text) { return CloudModelTools::tr(text); };
    return {
        entry("SelectPointsByMask", "action.pointcloud.select.mask", tr("By &Mask..."),
              ToolKind::Dialog, ToolNeeds::Cloud),
        entry("SelectPointsByColor", "action.pointcloud.select.color", tr("By &Color..."),
              ToolKind::Dialog, ToolNeeds::Cloud),
        entry("SelectPointsByShapes", "action.pointcloud.select.shapes", tr("By &Shapes..."),
              ToolKind::Dialog, ToolNeeds::Cloud),
        entry("SelectPointsByHeight", "action.pointcloud.select.height", tr("By &Height..."),
              ToolKind::Dialog, ToolNeeds::Cloud),
        entry("SelectPointsByRegion", "action.pointcloud.select.region", tr("By &Region..."),
              ToolKind::Dialog, ToolNeeds::Cloud),
    };
}

}  // namespace

std::vector<ToolEntry> CloudModelTools::point_cloud_entries() {
    const auto tr = [](const char* text) { return CloudModelTools::tr(text); };
    std::vector<ToolEntry> entries = {
        entry("ClassifyGroundPoints", "action.pointcloud.classify_ground",
              tr("Classify &Ground Points..."), ToolKind::Dialog, ToolNeeds::Cloud),
        entry("ClassifyPoints", "action.pointcloud.classify", tr("&Classify Points..."),
              ToolKind::Dialog, ToolNeeds::Cloud),
        entry("ClassifyOverlapPoints", "action.pointcloud.classify_overlap",
              tr("Classify &Overlap Points..."), ToolKind::Dialog, ToolNeeds::Cloud),
        entry("FilterPointCloud", "action.pointcloud.filter", tr("&Filter..."), ToolKind::Dialog,
              ToolNeeds::Cloud),
        entry("SmoothPointCloud", "action.pointcloud.smooth", tr("&Smooth..."), ToolKind::Dialog,
              ToolNeeds::Cloud),
        entry("CleanPointCloud", "action.pointcloud.clean", tr("C&lean..."), ToolKind::Dialog,
              ToolNeeds::Cloud, true),
        entry("CompactPointCloud", "action.pointcloud.compact", tr("Co&mpact"), ToolKind::Direct,
              ToolNeeds::Cloud, true),
        entry("RestorePoints", "action.pointcloud.restore", tr("&Restore"), ToolKind::Direct,
              ToolNeeds::Cloud),
        entry("ColorizePointCloud", "action.pointcloud.colorize", tr("Colori&ze..."),
              ToolKind::Dialog, ToolNeeds::Cloud),
        entry("CalculatePointNormals", "action.pointcloud.normals", tr("Calculate &Normals"),
              ToolKind::Direct, ToolNeeds::Cloud),
        entry("BuildTiePoints", "action.pointcloud.build_tie_points", tr("Build &Tie Points"),
              ToolKind::Direct, ToolNeeds::Chunk),
    };
    for (ToolEntry& select : select_entries()) {
        entries.push_back(std::move(select));
    }
    return entries;
}

std::vector<ToolEntry> CloudModelTools::model_entries() {
    const auto tr = [](const char* text) { return CloudModelTools::tr(text); };
    return {
        entry("DecimateModel", "action.model.decimate", tr("&Decimate..."), ToolKind::Dialog,
              ToolNeeds::Model),
        entry("SmoothModel", "action.model.smooth", tr("&Smooth..."), ToolKind::Dialog,
              ToolNeeds::Model),
        entry("CleanModel", "action.model.clean", tr("&Clean..."), ToolKind::Dialog,
              ToolNeeds::Model),
        entry("CloseHoles", "action.model.close_holes", tr("Close &Holes..."), ToolKind::Dialog,
              ToolNeeds::Model),
        entry("FixTopology", "action.model.fix_topology", tr("&Fix Topology"), ToolKind::Direct,
              ToolNeeds::Model),
        entry("RemoveComponents", "action.model.remove_components", tr("Remove Co&mponents"),
              ToolKind::Direct, ToolNeeds::Model, true),
        entry("ColorizeModel", "action.model.colorize", tr("Colori&ze..."), ToolKind::Dialog,
              ToolNeeds::Model),
        entry("RefineModel", "action.model.refine", tr("&Refine..."), ToolKind::Dialog,
              ToolNeeds::Model),
    };
}

std::vector<std::string> CloudModelTools::registered_tasks() {
    std::vector<std::string> tasks;
    for (const std::vector<ToolEntry>& table : {point_cloud_entries(), model_entries()}) {
        for (const ToolEntry& item : table) {
            const TaskEntry* found = builtin_registry().find(item.task);
            if (found != nullptr && found->enabled) {
                tasks.push_back(item.task);
            }
        }
    }
    const TaskEntry* assign = builtin_registry().find("AssignClass");
    if (assign != nullptr && assign->enabled) {
        tasks.emplace_back("AssignClass");
    }
    return tasks;
}

QString describe_statistics(const cloud::Statistics& stats) {
    const auto vec = [](const Eigen::Vector3d& v) {
        return QStringLiteral("%1, %2, %3")
            .arg(v.x(), 0, 'f', 3)
            .arg(v.y(), 0, 'f', 3)
            .arg(v.z(), 0, 'f', 3);
    };
    QString text = CloudModelTools::tr("Points: %1\n").arg(stats.count);
    text += CloudModelTools::tr("Minimum: %1\n").arg(vec(stats.min));
    text += CloudModelTools::tr("Maximum: %1\n").arg(vec(stats.max));
    text += CloudModelTools::tr("Centroid: %1\n").arg(vec(stats.centroid));
    if (stats.mean_confidence > 0.0F) {
        text += CloudModelTools::tr("Mean confidence: %1\n")
                    .arg(static_cast<double>(stats.mean_confidence), 0, 'f', 3);
    }
    for (std::size_t i = 0; i < stats.per_class.size(); ++i) {
        if (stats.per_class[i] > 0) {
            text += QStringLiteral("%1: %2\n")
                        .arg(QString::fromLatin1(to_string(static_cast<PointClass>(i))))
                        .arg(stats.per_class[i]);
        }
    }
    return text;
}

CloudModelTools::CloudModelTools(GuiApp& app, ViewportWidget* viewport, QMenuBar* menu_bar,
                                 QWidget* dialog_parent)
    : QObject(dialog_parent), app_(app), viewport_(viewport), dialog_parent_(dialog_parent) {
    params_handler_ = [this](const std::string& task, const QString& info,
                             bool destructive) -> std::optional<Params> {
        TaskDialog dialog(task, builtin_registry(), app_.settings(), dialog_parent_);
        dialog.set_info_line(info);
        dialog.set_destructive(destructive);
        ChunkFacts chunk_numbers;
        const bool has_facts = app_.read_document([&chunk_numbers](const Document& document) {
            const Chunk* chunk = active_chunk_of_document(document);
            if (chunk == nullptr) {
                return false;
            }
            chunk_numbers = chunk_facts(*chunk);
            return true;
        });
        if (has_facts) {
            dialog.set_estimate_context(std::move(chunk_numbers),
                                        &app_.jobs().throughput_history());
        }
        if (dialog.exec() != QDialog::Accepted) {
            return std::nullopt;
        }
        return dialog.params();
    };
    submit_handler_ = [this](const std::string& task, Params params, std::int32_t chunk_id) {
        app_.jobs().submit(task, std::move(params), chunk_id);
    };
    error_handler_ = [this](const QString& title, const QString& message) {
        QMessageBox::critical(dialog_parent_, title, message);
    };
    info_handler_ = [this](const QString& title, const QString& text) {
        QMessageBox::information(dialog_parent_, title, text);
    };
    transform_handler_ = [this]() -> std::string {
        QDialog dialog(dialog_parent_);
        dialog.setWindowTitle(tr("Transform Vertices"));
        auto* layout = new QVBoxLayout(&dialog);
        auto* choice = new QComboBox(&dialog);
        choice->setObjectName(QStringLiteral("transform.choice"));
        choice->addItem(tr("Apply the chunk transform"), QStringLiteral("chunk"));
        choice->addItem(tr("Apply the inverse of the chunk transform"),
                        QStringLiteral("chunk_inverse"));
        layout->addWidget(choice);
        auto* buttons =
            new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, &dialog);
        connect(buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
        connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
        layout->addWidget(buttons);
        if (dialog.exec() != QDialog::Accepted) {
            return std::string();
        }
        return choice->currentData().toString().toStdString();
    };

    assign_images_handler_ = [this](std::int32_t chunk_id,
                                    std::vector<std::uint8_t> vertex_selection) {
        AssignImageDialog dialog(app_, chunk_id, std::move(vertex_selection), dialog_parent_);
        return dialog.exec() == QDialog::Accepted && dialog.changed();
    };

    build_point_cloud_menu_into(menu_bar);
    build_model_menu_into(menu_bar);

    JobManager& jobs = app_.jobs();
    connect(&jobs, &JobManager::busy_changed, this, [this](bool) { update_enabled(); });
    connect(&jobs, &JobManager::job_finished, this, [this]() { update_enabled(); });
    connect(&app_, &GuiApp::document_replaced, this, [this]() { update_enabled(); });
    connect(&app_, &GuiApp::undo_changed, this, [this]() { update_enabled(); });
    if (viewport_ != nullptr) {
        connect(viewport_, &ViewportWidget::model_selection_changed, this,
                [this]() { update_enabled(); });
    }
    update_enabled();
}

QAction* CloudModelTools::add_command_action(QMenu* menu, const QString& object_name,
                                             const QString& text, std::function<void()> handler) {
    auto* act = new QAction(text, this);
    act->setObjectName(object_name);
    menu->addAction(act);
    connect(act, &QAction::triggered, this, [handler = std::move(handler)]() { handler(); });
    return act;
}

void CloudModelTools::add_task_actions(QMenu* menu, const std::vector<ToolEntry>& entries) {
    for (const ToolEntry& item : entries) {
        const TaskEntry* found = builtin_registry().find(item.task);
        if (found == nullptr || !found->enabled) {
            continue;  // a task this build does not ship (or has not shipped yet)
        }
        auto* act = new QAction(item.text, this);
        act->setObjectName(item.object_name);
        menu->addAction(act);
        connect(act, &QAction::triggered, this, [this, task = item.task]() { run(task); });
        bound_.push_back(Bound{item, act});
    }
}

void CloudModelTools::build_point_cloud_menu_into(QMenuBar* menu_bar) {
    point_cloud_menu_ = new QMenu(tr("&Point Cloud"), menu_bar);
    point_cloud_menu_->setObjectName(QStringLiteral("menu.pointcloud"));
    menu_bar->addMenu(point_cloud_menu_);
    QMenu* menu = point_cloud_menu_;

    const std::vector<ToolEntry> entries = point_cloud_entries();
    const auto subset = [&entries](std::initializer_list<const char*> names) {
        std::vector<ToolEntry> picked;
        for (const char* name : names) {
            for (const ToolEntry& item : entries) {
                if (item.task == name) {
                    picked.push_back(item);
                }
            }
        }
        return picked;
    };

    add_task_actions(menu, subset({"ClassifyGroundPoints", "ClassifyPoints",
                                   "ClassifyOverlapPoints"}));
    menu->addSeparator();
    add_task_actions(menu, subset({"FilterPointCloud", "SmoothPointCloud", "CleanPointCloud",
                                   "CompactPointCloud", "RestorePoints"}));
    menu->addSeparator();

    if (builtin_registry().find("AssignClass") != nullptr) {
        assign_class_ = add_command_action(menu, QStringLiteral("action.pointcloud.assign_class"),
                                           tr("&Assign Class..."), [this]() { assign_class(); });
    }

    // Select: the selection tasks, then the viewport tools.
    QMenu* select = menu->addMenu(tr("S&elect"));
    select->setObjectName(QStringLiteral("menu.pointcloud.select"));
    add_task_actions(select, select_entries());
    select->addSeparator();
    tool_group_ = new QActionGroup(this);
    tool_group_->setExclusionPolicy(QActionGroup::ExclusionPolicy::ExclusiveOptional);
    const struct {
        CloudTool tool;
        const char* object_name;
        const char* text;
    } tools[] = {
        {CloudTool::Rectangle, "action.pointcloud.tool.rectangle", QT_TR_NOOP("&Rectangle")},
        {CloudTool::Lasso, "action.pointcloud.tool.lasso", QT_TR_NOOP("&Lasso")},
    };
    for (const auto& tool : tools) {
        auto* act = new QAction(tr(tool.text), this);
        act->setObjectName(QString::fromLatin1(tool.object_name));
        act->setCheckable(true);
        act->setActionGroup(tool_group_);
        select->addAction(act);
        connect(act, &QAction::toggled, this, [this, kind = tool.tool](bool on) {
            if (viewport_ != nullptr) {
                viewport_->set_cloud_tool(on ? kind : CloudTool::None);
            }
        });
        tool_actions_.push_back(act);
    }

    crop_points_ = add_command_action(menu, QStringLiteral("action.pointcloud.crop"), tr("&Crop"),
                                      [this]() { crop_selected_points(); });
    remove_points_ = add_command_action(menu, QStringLiteral("action.pointcloud.remove"),
                                        tr("Re&move"), [this]() { remove_selected_points(); });
    invert_points_ = add_command_action(menu, QStringLiteral("action.pointcloud.invert"),
                                        tr("&Invert Selection"),
                                        [this]() { invert_point_selection(); });
    menu->addSeparator();
    add_task_actions(menu, subset({"ColorizePointCloud", "CalculatePointNormals",
                                   "BuildTiePoints"}));
    menu->addSeparator();

    // The classification brush: a viewport tool beside the selection tools, with its class and
    // its size chosen from submenus.
    auto* brush = new QAction(tr("Classification &Brush"), this);
    brush->setObjectName(QStringLiteral("action.pointcloud.tool.brush"));
    brush->setCheckable(true);
    brush->setActionGroup(tool_group_);
    select->addAction(brush);
    connect(brush, &QAction::toggled, this, [this](bool on) {
        if (viewport_ != nullptr) {
            viewport_->set_cloud_tool(on ? CloudTool::Brush : CloudTool::None);
        }
    });
    tool_actions_.push_back(brush);

    QMenu* brush_class = menu->addMenu(tr("Brush Cl&ass"));
    brush_class->setObjectName(QStringLiteral("menu.pointcloud.brush_class"));
    auto* class_group = new QActionGroup(this);
    for (std::size_t i = 0; i < kPointClassCount; ++i) {
        auto* act = new QAction(QString::fromLatin1(to_string(static_cast<PointClass>(i))), this);
        act->setObjectName(QStringLiteral("action.pointcloud.brush_class.%1").arg(i));
        act->setCheckable(true);
        act->setActionGroup(class_group);
        act->setChecked(i == static_cast<std::size_t>(PointClass::Ground));
        brush_class->addAction(act);
        connect(act, &QAction::triggered, this, [this, i]() {
            if (viewport_ != nullptr) {
                viewport_->set_brush_class(static_cast<std::uint8_t>(i));
            }
        });
    }
    QMenu* brush_size = menu->addMenu(tr("Brush Si&ze"));
    brush_size->setObjectName(QStringLiteral("menu.pointcloud.brush_size"));
    auto* size_group = new QActionGroup(this);
    const struct {
        const char* text;
        double pixels;
    } sizes[] = {{QT_TR_NOOP("Small"), 12.0}, {QT_TR_NOOP("Medium"), 24.0},
                 {QT_TR_NOOP("Large"), 48.0}};
    int size_index = 0;
    for (const auto& size : sizes) {
        auto* act = new QAction(tr(size.text), this);
        act->setObjectName(QStringLiteral("action.pointcloud.brush_size.%1").arg(size_index++));
        act->setCheckable(true);
        act->setActionGroup(size_group);
        act->setChecked(size.pixels == 24.0);
        brush_size->addAction(act);
        connect(act, &QAction::triggered, this, [this, pixels = size.pixels]() {
            if (viewport_ != nullptr) {
                viewport_->set_brush_radius_px(pixels);
            }
        });
    }

    // Display modes.
    QMenu* display = menu->addMenu(tr("&Display"));
    display->setObjectName(QStringLiteral("menu.pointcloud.display"));
    auto* mode_group = new QActionGroup(this);
    for (const PointCloudRenderMode mode : all_render_modes()) {
        auto* act = new QAction(tr(render_mode_name(mode)), this);
        act->setObjectName(QStringLiteral("action.pointcloud.display.") +
                           QString::fromLatin1(render_mode_name(mode)));
        act->setCheckable(true);
        act->setActionGroup(mode_group);
        act->setChecked(viewport_ != nullptr ? viewport_->cloud_render_mode() == mode
                                             : mode == PointCloudRenderMode::Colors);
        display->addAction(act);
        connect(act, &QAction::triggered, this, [this, mode]() {
            if (viewport_ != nullptr) {
                viewport_->set_cloud_render_mode(mode);
            }
        });
        display_actions_.push_back(act);
    }

    menu->addSeparator();
    statistics_points_ = add_command_action(menu, QStringLiteral("action.pointcloud.statistics"),
                                            tr("S&tatistics..."), [this]() { show_statistics(); });

    connect(menu, &QMenu::aboutToShow, this, [this]() { update_enabled(); });
}

void CloudModelTools::build_model_menu_into(QMenuBar* menu_bar) {
    model_menu_ = new QMenu(tr("&Model"), menu_bar);
    model_menu_->setObjectName(QStringLiteral("menu.model"));
    menu_bar->addMenu(model_menu_);
    QMenu* menu = model_menu_;
    add_task_actions(menu, model_entries());
    menu->addSeparator();
    statistics_model_ = add_command_action(menu, QStringLiteral("action.model.statistics"),
                                           tr("S&tatistics..."), [this]() { show_statistics(); });
    menu->addSeparator();
    crop_model_ = add_command_action(menu, QStringLiteral("action.model.crop"), tr("&Crop"),
                                     [this]() { crop_model_selection(); });
    remove_model_ = add_command_action(menu, QStringLiteral("action.model.remove"),
                                       tr("Re&move"), [this]() { remove_model_selection(); });
    invert_model_ = add_command_action(menu, QStringLiteral("action.model.invert"),
                                       tr("&Invert Selection"),
                                       [this]() { invert_model_selection(); });
    menu->addSeparator();
    transform_model_ = add_command_action(menu, QStringLiteral("action.model.transform_vertices"),
                                          tr("&Transform Vertices..."), [this]() {
                                              const std::string name = transform_handler_();
                                              if (!name.empty()) {
                                                  transform_model_vertices(name);
                                              }
                                          });
    menu->addSeparator();
    assign_images_ = add_command_action(menu, QStringLiteral("action.model.assign_images"),
                                        tr("Assign &Images..."), [this]() { assign_images(); });
    connect(menu, &QMenu::aboutToShow, this, [this]() { update_enabled(); });
}

QAction* CloudModelTools::action(const std::string& task) const {
    for (const Bound& item : bound_) {
        if (item.entry.task == task) {
            return item.action;
        }
    }
    return nullptr;
}

std::optional<std::int32_t> CloudModelTools::active_chunk_id() const {
    std::optional<std::int32_t> id;
    static_cast<void>(with_chunk([&id](const Chunk& chunk) { id = chunk.id(); }));
    return id;
}

bool CloudModelTools::with_chunk(const std::function<void(const Chunk&)>& fn) const {
    return app_.read_document([&fn](const Document& document) {
        const Chunk* chunk = active_chunk_of_document(document);
        if (chunk == nullptr) {
            return false;
        }
        fn(*chunk);
        return true;
    });
}

ToolFacts CloudModelTools::facts() const {
    ToolFacts found;
    if (app_.jobs().busy()) {
        return found;  // the worker holds the document
    }
    found.has_chunk = with_chunk([&found](const Chunk& chunk) {
        const PointCloud& points = chunk.point_cloud();
        found.points = points.points.size();
        found.selected_points = cloud::count_selected(points);
        const Mesh& mesh = chunk.model();
        found.vertices = mesh.vertices.size();
        found.faces = mesh.faces.size();
    });
    if (viewport_ != nullptr) {
        const std::vector<std::uint8_t>& flags = viewport_->model_selection();
        found.selected_vertices = static_cast<std::size_t>(
            std::count_if(flags.begin(), flags.end(), [](std::uint8_t f) { return f != 0; }));
    }
    return found;
}

QString CloudModelTools::unavailable_reason(const ToolEntry& item, const ToolFacts& state) const {
    if (app_.jobs().busy()) {
        return tr("A job is running.");
    }
    const TaskEntry* found = builtin_registry().find(item.task);
    if (found == nullptr || !found->enabled) {
        return tr("This task is not available.");
    }
    if (!state.has_chunk) {
        return tr("There is no active chunk.");
    }
    switch (item.needs) {
        case ToolNeeds::Chunk:
            break;
        case ToolNeeds::Cloud:
            if (state.points == 0) {
                return tr("Build a point cloud first.");
            }
            break;
        case ToolNeeds::Selection:
            if (state.points == 0) {
                return tr("Build a point cloud first.");
            }
            if (state.selected_points == 0) {
                return tr("Select points first.");
            }
            break;
        case ToolNeeds::Model:
            if (state.faces == 0) {
                return tr("Build a model first.");
            }
            break;
    }
    return QString();
}

void CloudModelTools::update_enabled() {
    const bool busy = app_.jobs().busy();
    const ToolFacts state = facts();
    const auto set = [](QAction* act, const QString& reason) {
        if (act == nullptr) {
            return;
        }
        act->setEnabled(reason.isEmpty());
        act->setToolTip(reason);
        act->setStatusTip(reason);
    };
    for (const Bound& item : bound_) {
        set(item.action, unavailable_reason(item.entry, state));
    }
    const auto command_reason = [&](ToolNeeds needs, std::size_t selected) {
        ToolFacts adjusted = state;
        adjusted.selected_points = selected;
        ToolEntry probe;
        probe.task = "AssignClass";  // any registered task: only the data checks matter here
        probe.needs = needs;
        QString reason = unavailable_reason(probe, adjusted);
        if (reason == tr("This task is not available.")) {
            reason.clear();
        }
        if (reason.isEmpty() && busy) {
            reason = tr("A job is running.");
        }
        return reason;
    };
    set(assign_class_, command_reason(ToolNeeds::Cloud, state.selected_points));
    set(crop_points_, command_reason(ToolNeeds::Selection, state.selected_points));
    set(remove_points_, command_reason(ToolNeeds::Selection, state.selected_points));
    set(invert_points_, command_reason(ToolNeeds::Cloud, state.selected_points));
    set(statistics_points_, command_reason(ToolNeeds::Cloud, state.selected_points));

    const auto model_reason = [&](bool needs_selection) {
        if (busy) {
            return tr("A job is running.");
        }
        if (!state.has_chunk || state.faces == 0) {
            return tr("Build a model first.");
        }
        if (needs_selection && state.selected_vertices == 0) {
            return tr("Select part of the model first.");
        }
        return QString();
    };
    set(statistics_model_, model_reason(false));
    set(crop_model_, model_reason(true));
    set(remove_model_, model_reason(true));
    set(invert_model_, model_reason(false));
    set(transform_model_, model_reason(false));
    set(assign_images_, model_reason(false));
}

void CloudModelTools::set_params_handler(ParamsHandler handler) {
    params_handler_ = std::move(handler);
}
void CloudModelTools::set_submit_handler(SubmitHandler handler) {
    submit_handler_ = std::move(handler);
}
void CloudModelTools::set_error_handler(ErrorHandler handler) {
    error_handler_ = std::move(handler);
}
void CloudModelTools::set_info_handler(InfoHandler handler) { info_handler_ = std::move(handler); }
void CloudModelTools::set_assign_images_handler(AssignImagesHandler handler) {
    assign_images_handler_ = std::move(handler);
}
void CloudModelTools::set_transform_handler(TransformHandler handler) {
    transform_handler_ = std::move(handler);
}

bool CloudModelTools::run(const std::string& task) {
    const Bound* bound = nullptr;
    for (const Bound& item : bound_) {
        if (item.entry.task == task) {
            bound = &item;
        }
    }
    if (bound == nullptr) {
        return false;
    }
    const ToolFacts state = facts();
    if (!unavailable_reason(bound->entry, state).isEmpty()) {
        return false;
    }
    const std::optional<std::int32_t> chunk_id = active_chunk_id();
    if (!chunk_id) {
        return false;
    }
    QString info;
    if (bound->entry.needs == ToolNeeds::Model) {
        info = tr("%1 faces \xC2\xB7 %2 vertices").arg(state.faces).arg(state.vertices);
    } else if (state.points > 0) {
        info = QString::fromStdString(selection_count_line(state.points, state.selected_points));
    }
    try {
        std::optional<Params> params;
        if (bound->entry.kind == ToolKind::Dialog) {
            params = params_handler_(task, info, bound->entry.destructive);
        } else {
            if (bound->entry.destructive &&
                !modal_hooks().confirm(dialog_parent_, tr("Confirm"),
                                       tr("%1 cannot be undone. Continue?")
                                           .arg(QString::fromStdString(task)))) {
                return false;
            }
            params = make_params(builtin_registry().require(task));
        }
        if (!params) {
            return false;
        }
        submit_handler_(task, std::move(*params), *chunk_id);
    } catch (const std::exception& error) {
        error_handler_(tr("Could not start task"), QString::fromUtf8(error.what()));
        return false;
    }
    return true;
}

bool CloudModelTools::execute_command(
    const std::function<std::unique_ptr<AbstractCommand>(const Chunk&)>& make,
    const QString& failure_title) {
    if (app_.jobs().busy()) {
        return false;
    }
    try {
        std::unique_ptr<AbstractCommand> command;
        const bool found = with_chunk([&](const Chunk& chunk) { command = make(chunk); });
        if (!found || command == nullptr) {
            return false;
        }
        app_.execute(std::move(command));
        return true;
    } catch (const std::exception& error) {
        error_handler_(failure_title, QString::fromUtf8(error.what()));
        return false;
    }
}

bool CloudModelTools::crop_selected_points() {
    return execute_command([](const Chunk& chunk) { return make_crop_selected_points_command(chunk); },
                           tr("Crop failed"));
}

bool CloudModelTools::remove_selected_points() {
    return execute_command(
        [](const Chunk& chunk) { return make_remove_selected_points_command(chunk); },
        tr("Remove failed"));
}

bool CloudModelTools::invert_point_selection() {
    return execute_command(
        [](const Chunk& chunk) -> std::unique_ptr<AbstractCommand> {
            return make_set_point_selection_command(
                chunk.id(), cloud::invert_selection(chunk.point_cloud()), "Invert Selection");
        },
        tr("Invert failed"));
}

bool CloudModelTools::assign_class() {
    const ToolFacts state = facts();
    if (state.points == 0 || app_.jobs().busy()) {
        return false;
    }
    std::optional<Params> params;
    try {
        params = params_handler_(
            "AssignClass", QString::fromStdString(selection_count_line(state.points,
                                                                       state.selected_points)),
            false);
    } catch (const std::exception& error) {
        error_handler_(tr("Assign Class failed"), QString::fromUtf8(error.what()));
        return false;
    }
    if (!params) {
        return false;
    }
    std::int64_t value = 0;
    try {
        value = params->get_int("class_value");
    } catch (const std::exception& error) {
        error_handler_(tr("Assign Class failed"), QString::fromUtf8(error.what()));
        return false;
    }
    return execute_command(
        [value](const Chunk& chunk) {
            return make_assign_class_command(chunk, static_cast<std::uint8_t>(value));
        },
        tr("Assign Class failed"));
}

bool CloudModelTools::crop_model_selection() {
    if (viewport_ == nullptr) {
        return false;
    }
    const std::vector<std::uint8_t> flags = viewport_->model_selection();
    // A vertex selection keeps the faces whose three vertices are all selected.
    return execute_command(
        [&flags](const Chunk& chunk) {
            return make_crop_model_selection_command(chunk, flags, SelectionType::Vertex,
                                                     SelectionMode::All);
        },
        tr("Crop failed"));
}

bool CloudModelTools::remove_model_selection() {
    if (viewport_ == nullptr) {
        return false;
    }
    const std::vector<std::uint8_t> flags = viewport_->model_selection();
    return execute_command(
        [&flags](const Chunk& chunk) {
            return make_remove_model_selection_command(chunk, flags, SelectionType::Vertex,
                                                       SelectionMode::All);
        },
        tr("Remove failed"));
}

bool CloudModelTools::invert_model_selection() {
    if (viewport_ == nullptr) {
        return false;
    }
    const std::size_t count = facts().vertices;
    if (count == 0) {
        return false;
    }
    std::vector<std::uint8_t> flags = viewport_->model_selection();
    if (flags.size() != count) {
        flags.assign(count, 0);
    }
    for (std::uint8_t& flag : flags) {
        flag = flag != 0 ? 0 : 1;
    }
    viewport_->set_model_selection(std::move(flags));
    return true;
}

bool CloudModelTools::transform_model_vertices(const std::string& name) {
    return execute_command(
        [&name](const Chunk& chunk) {
            return make_transform_model_vertices_command(chunk, named_model_transform(chunk, name));
        },
        tr("Transform Vertices failed"));
}

bool CloudModelTools::assign_images() {
    if (app_.jobs().busy() || !assign_images_handler_) {
        return false;
    }
    const std::optional<std::int32_t> chunk_id = active_chunk_id();
    if (!chunk_id || facts().faces == 0) {
        return false;
    }
    std::vector<std::uint8_t> selection;
    if (viewport_ != nullptr) {
        selection = viewport_->model_selection();
    }
    try {
        return assign_images_handler_(*chunk_id, std::move(selection));
    } catch (const std::exception& problem) {
        if (error_handler_) {
            error_handler_(tr("Assign Images"), QString::fromUtf8(problem.what()));
        }
        return false;
    }
}

void CloudModelTools::show_statistics() {
    if (app_.jobs().busy()) {
        return;
    }
    QString text;
    static_cast<void>(with_chunk([&text](const Chunk& chunk) {
        const PointCloud& points = chunk.point_cloud();
        if (!points.points.empty()) {
            text = describe_statistics(cloud::compute_statistics(points));
        }
        const Mesh& mesh = chunk.model();
        if (!mesh.faces.empty()) {
            if (!text.isEmpty()) {
                text += QStringLiteral("\n");
            }
            text += tr("Model: %1 faces, %2 vertices\n").arg(mesh.faces.size()).arg(mesh.vertices.size());
        }
    }));
    if (text.isEmpty()) {
        text = tr("The chunk has no point cloud or model.");
    }
    try {
        info_handler_(tr("Statistics"), text);
    } catch (const std::exception& error) {
        error_handler_(tr("Statistics failed"), QString::fromUtf8(error.what()));
    }
}

}  // namespace alphashape::gui
