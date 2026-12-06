// AlignGui.*, MatchGraphDialog.*, ToolsMenu.*: the Align Photos and Build Depth Maps presets, the
// matching-graph dialog and the Tools menu entries for Reduce Overlap and Render Images.

#include <gtest/gtest.h>

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include <Eigen/Core>
#include <QAction>
#include <QCheckBox>
#include <QComboBox>
#include <QLabel>
#include <QListWidget>
#include <QMenu>
#include <QPushButton>
#include <QSettings>
#include <QSpinBox>
#include <QString>
#include <QTableWidget>

#include "apps/gui/camera_group_dialog.hpp"
#include "apps/gui/components_dialog.hpp"
#include "apps/gui/match_graph_dialog.hpp"
#include "apps/gui/task_dialog.hpp"
#include "apps/gui/workspace_model.hpp"
#include "common/algorithm/match/match_graph.hpp"
#include "common/core/chunk.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "harness.hpp"

using namespace alphashape;
using namespace alphashape::gui;
using alphashape::gui::testing::GuiTest;

namespace {

class AlignGui : public GuiTest {
protected:
    QSettings& store() {
        if (!store_) {
            store_ = std::make_unique<QSettings>(scratch("align.ini"), QSettings::IniFormat);
        }
        return *store_;
    }

private:
    std::unique_ptr<QSettings> store_;
};

std::int64_t int_of(const Params& params, const char* name) { return params.get_int(name); }

PairMatches pair(std::int32_t a, std::int32_t b, std::size_t count) {
    PairMatches result;
    result.camera_a = a;
    result.camera_b = b;
    for (std::size_t i = 0; i < count; ++i) {
        KeypointMatch match;
        match.index_a = static_cast<std::uint32_t>(i);
        match.index_b = static_cast<std::uint32_t>(i);
        result.matches.push_back(match);
    }
    return result;
}

}  // namespace

TEST_F(AlignGui, PresetsWriteParams) {
    TaskDialog dialog("MatchPhotos", builtin_registry(), store());
    ASSERT_NE(dialog.preset_combo(), nullptr);

    // The schema defaults are the Standard preset.
    EXPECT_EQ(dialog.current_preset(), QStringLiteral("Standard"));

    ASSERT_TRUE(dialog.select_preset(QStringLiteral("Draft")));
    EXPECT_EQ(dialog.current_preset(), QStringLiteral("Draft"));
    Params draft = dialog.params();
    EXPECT_EQ(int_of(draft, "keypoint_limit"), 10000);
    EXPECT_FALSE(draft.get_bool("generic_preselection"));
    EXPECT_FALSE(draft.get_bool("guided_matching"));

    ASSERT_TRUE(dialog.select_preset(QStringLiteral("High detail")));
    Params high = dialog.params();
    EXPECT_EQ(int_of(high, "keypoint_limit"), 40000);
    EXPECT_TRUE(high.get_bool("generic_preselection"));
    EXPECT_TRUE(high.get_bool("reference_preselection"));
    EXPECT_TRUE(high.get_bool("guided_matching"));

    ASSERT_TRUE(dialog.select_preset(QStringLiteral("Standard")));
    Params standard = dialog.params();
    EXPECT_EQ(int_of(standard, "keypoint_limit"), 40000);
    EXPECT_TRUE(standard.get_bool("generic_preselection"));
    EXPECT_TRUE(standard.get_bool("reference_preselection"));
    EXPECT_FALSE(standard.get_bool("guided_matching"));

    EXPECT_FALSE(dialog.select_preset(QStringLiteral("No such preset")));

    // Every MatchPhotos parameter, the recently added ones included, has an editor.
    const TaskEntry& entry = builtin_registry().require("MatchPhotos");
    for (const ParamSpec& spec : entry.schema.specs()) {
        EXPECT_NE(dialog.editor(spec.name), nullptr) << spec.name;
    }
    for (const char* name :
         {"generic_preselection_level", "reference_preselection_neighbors", "cone_factor",
          "verify_3d", "cluster_filter", "filter_weak_points", "guided_matching",
          "store_keypoints"}) {
        EXPECT_NE(dialog.editor(name), nullptr) << name;
    }
    EXPECT_TRUE(warnings().empty()) << warnings().text();
}

TEST_F(AlignGui, DepthPresetsWriteParams) {
    TaskDialog dialog("BuildDepthMaps", builtin_registry(), store());
    ASSERT_NE(dialog.preset_combo(), nullptr);

    struct Row {
        const char* preset;
        std::int64_t downscale;
        const char* filter;
    };
    const Row rows[] = {
        {"Preview", 8, "disabled"},
        {"Balanced", 4, "mild"},
        {"Dense", 2, "moderate"},
        {"Ultra", 1, "aggressive"},
    };
    for (const Row& row : rows) {
        SCOPED_TRACE(row.preset);
        ASSERT_TRUE(dialog.select_preset(QString::fromLatin1(row.preset)));
        EXPECT_EQ(dialog.current_preset(), QString::fromLatin1(row.preset));
        const Params params = dialog.params();
        EXPECT_EQ(int_of(params, "downscale"), row.downscale);
        EXPECT_EQ(params.get_string("filter_mode"), std::string(row.filter));
    }
    // The schema defaults (downscale 4, moderate) match no depth preset.
    dialog.reset_to_defaults();
    EXPECT_EQ(dialog.current_preset(), TaskDialog::custom_preset_name());
    EXPECT_TRUE(warnings().empty()) << warnings().text();
}

TEST_F(AlignGui, EditingSwitchesToCustom) {
    TaskDialog dialog("MatchPhotos", builtin_registry(), store());
    ASSERT_TRUE(dialog.select_preset(QStringLiteral("Draft")));
    ASSERT_EQ(dialog.current_preset(), QStringLiteral("Draft"));

    auto* limit = qobject_cast<QSpinBox*>(dialog.editor("keypoint_limit"));
    ASSERT_NE(limit, nullptr);
    limit->setValue(12345);
    EXPECT_EQ(dialog.current_preset(), TaskDialog::custom_preset_name());
    EXPECT_EQ(int_of(dialog.params(), "keypoint_limit"), 12345);

    // Picking a preset again overwrites the edit.
    ASSERT_TRUE(dialog.select_preset(QStringLiteral("High detail")));
    EXPECT_EQ(int_of(dialog.params(), "keypoint_limit"), 40000);
    EXPECT_EQ(dialog.current_preset(), QStringLiteral("High detail"));

    // A checkbox counts as an edit too.
    auto* guided = qobject_cast<QCheckBox*>(dialog.editor("guided_matching"));
    ASSERT_NE(guided, nullptr);
    guided->setChecked(false);
    EXPECT_EQ(dialog.current_preset(), TaskDialog::custom_preset_name());

    // Editing a depth dialog behaves the same way.
    TaskDialog depth("BuildDepthMaps", builtin_registry(), store());
    ASSERT_TRUE(depth.select_preset(QStringLiteral("Dense")));
    auto* filter = qobject_cast<QComboBox*>(depth.editor("filter_mode"));
    ASSERT_NE(filter, nullptr);
    filter->setCurrentText(QStringLiteral("mild"));
    EXPECT_EQ(depth.current_preset(), TaskDialog::custom_preset_name());
}

TEST_F(AlignGui, TasksWithoutPresetsHaveNoSelector) {
    TaskDialog dialog("ReduceOverlap", builtin_registry(), store());
    EXPECT_EQ(dialog.preset_combo(), nullptr);
    EXPECT_TRUE(dialog.current_preset().isEmpty());
}

TEST(MatchGraphDialog, EdgeTable) {
    const std::vector<PairMatches> pairs = {pair(0, 1, 5), pair(1, 2, 3), pair(4, 5, 7)};
    const match::MatchGraph graph = match::MatchGraph::build(pairs, {0, 1, 2, 3, 4, 5});
    const std::map<std::int32_t, QString> labels = {{0, QStringLiteral("IMG_0")},
                                                    {1, QStringLiteral("IMG_1")},
                                                    {2, QStringLiteral("IMG_2")}};
    MatchGraphDialog dialog(graph, labels);

    ASSERT_EQ(dialog.edge_count(), 3);
    QTableWidget* table = dialog.edge_table();
    ASSERT_EQ(table->columnCount(), 3);
    // Sorting is on, so look rows up by their first camera instead of by position.
    std::map<QString, std::pair<QString, int>> rows;
    for (int row = 0; row < table->rowCount(); ++row) {
        rows[table->item(row, 0)->text()] = {table->item(row, 1)->text(),
                                             table->item(row, 2)->data(Qt::DisplayRole).toInt()};
    }
    ASSERT_EQ(rows.count(QStringLiteral("IMG_0")), 1U);
    EXPECT_EQ(rows[QStringLiteral("IMG_0")].first, QStringLiteral("IMG_1"));
    EXPECT_EQ(rows[QStringLiteral("IMG_0")].second, 5);
    EXPECT_EQ(rows[QStringLiteral("IMG_1")].second, 3);
    // A camera without a label falls back to its id.
    ASSERT_EQ(rows.count(QStringLiteral("Camera 4")), 1U);
    EXPECT_EQ(rows[QStringLiteral("Camera 4")].first, QStringLiteral("Camera 5"));
    EXPECT_EQ(rows[QStringLiteral("Camera 4")].second, 7);

    // Components: {0,1,2}, {4,5} and the isolated camera 3, largest first.
    ASSERT_EQ(dialog.component_count(), 3);
    EXPECT_TRUE(dialog.component_list()->item(0)->text().contains(QStringLiteral("3 camera")));
    EXPECT_TRUE(dialog.component_list()->item(1)->text().contains(QStringLiteral("2 camera")));
    EXPECT_TRUE(dialog.component_list()->item(2)->text().contains(QStringLiteral("1 camera")));
}

namespace {

class ToolsMenu : public GuiTest {
protected:
    void SetUp() override {
        GuiTest::SetUp();
        Chunk& added = app().document().workspace().add_chunk("Chunk 1");
        app().document().set_active_chunk_id(added.id());
        // A failure here would open a modal error box, which never closes offscreen.
        window().set_error_handler([](const QString&, const QString&) {});
    }

    Chunk& chunk() { return *app().document().active_chunk(); }
    /// The Tools menu refreshes its actions as it opens.
    void open_menu() { Q_EMIT menu("menu.tools")->aboutToShow(); }
};

}  // namespace

TEST_F(ToolsMenu, HasReduceOverlapAndRenderImages) {
    QMenu* tools = menu("menu.tools");
    ASSERT_NE(tools, nullptr);
    QAction* reduce = action("action.tools.reduce_overlap");
    QAction* render = action("action.tools.render_images");
    QAction* graph = action("action.tools.show_match_graph");
    ASSERT_NE(reduce, nullptr);
    ASSERT_NE(render, nullptr);
    ASSERT_NE(graph, nullptr);
    EXPECT_TRUE(tools->actions().contains(reduce));
    EXPECT_TRUE(tools->actions().contains(render));
    EXPECT_TRUE(tools->actions().contains(graph));

    // An empty chunk: all three are disabled and say why.
    open_menu();
    EXPECT_FALSE(reduce->isEnabled());
    EXPECT_FALSE(render->isEnabled());
    EXPECT_FALSE(graph->isEnabled());
    EXPECT_FALSE(reduce->toolTip().isEmpty());
    EXPECT_FALSE(render->toolTip().isEmpty());
    EXPECT_FALSE(graph->toolTip().isEmpty());

    // Matches and tracks enable Reduce Overlap and the graph.
    chunk().tie_points().matches.push_back(pair(0, 1, 4));
    Track track;
    track.point = Eigen::Vector3d(0.0, 0.0, 1.0);
    chunk().tie_points().tracks.push_back(track);
    open_menu();
    EXPECT_TRUE(reduce->isEnabled());
    EXPECT_TRUE(graph->isEnabled());
    // QAction::toolTip() falls back to the action text when none is set, so check
    // that the disabled reason is gone rather than that the tooltip is empty.
    EXPECT_FALSE(graph->toolTip().contains(QStringLiteral("no matches")));
    EXPECT_FALSE(render->isEnabled());

    // A model enables Render Images.
    Mesh& mesh = *chunk().add_model().data;
    mesh.vertices = {Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(1.0, 0.0, 0.0),
                     Eigen::Vector3d(0.0, 1.0, 0.0)};
    mesh.faces = {Eigen::Vector3i(0, 1, 2)};
    open_menu();
    EXPECT_TRUE(render->isEnabled());
}

namespace {

/// Matches and one triangulated track: what the tie point tools and Reset Alignment need.
void add_aligned_tie_points(Chunk& chunk) {
    for (std::int32_t id = 0; id < 2; ++id) {
        Camera camera;
        camera.id = id;
        camera.label = "IMG_" + std::to_string(id);
        chunk.cameras().push_back(camera);
    }
    chunk.tie_points().matches.push_back(pair(0, 1, 4));
    Track track;
    track.point = Eigen::Vector3d(0.0, 0.0, 1.0);
    chunk.tie_points().tracks.push_back(track);
}

}  // namespace

TEST_F(ToolsMenu, TiePointAndAlignmentEntries) {
    QMenu* tools = menu("menu.tools");
    ASSERT_NE(tools, nullptr);
    const char* names[] = {"action.tools.clean_tie_points",
                           "action.tools.thin_tie_points",
                           "action.tools.filter_tie_points",
                           "action.tools.reset_alignment",
                           "action.tools.align_selected_cameras",
                           "action.tools.align_by_reference",
                           "action.tools.components",
                           "action.tools.camera_group_rig"};
    for (const char* name : names) {
        QAction* entry = action(name);
        ASSERT_NE(entry, nullptr) << name;
        EXPECT_TRUE(tools->actions().contains(entry)) << name;
    }

    // An empty chunk: everything is disabled.
    open_menu();
    for (const char* name : names) {
        EXPECT_FALSE(action(name)->isEnabled()) << name;
    }
    EXPECT_TRUE(action("action.tools.clean_tie_points")
                    ->toolTip()
                    .contains(QStringLiteral("Align cameras")));
    EXPECT_TRUE(action("action.tools.reset_alignment")
                    ->toolTip()
                    .contains(QStringLiteral("Match photos")));

    // Aligned tie points enable the filters and Reset Alignment.
    add_aligned_tie_points(chunk());
    open_menu();
    for (const char* name : {"action.tools.clean_tie_points", "action.tools.thin_tie_points",
                             "action.tools.filter_tie_points", "action.tools.reset_alignment"}) {
        EXPECT_TRUE(action(name)->isEnabled()) << name;
    }
    // Align Selected needs a camera selection and Align by Reference reference locations.
    EXPECT_FALSE(action("action.tools.align_selected_cameras")->isEnabled());
    EXPECT_TRUE(action("action.tools.align_selected_cameras")
                    ->toolTip()
                    .contains(QStringLiteral("Select one or more cameras")));
    EXPECT_FALSE(action("action.tools.align_by_reference")->isEnabled());
    EXPECT_TRUE(action("action.tools.align_by_reference")
                    ->toolTip()
                    .contains(QStringLiteral("No camera reference locations.")));

    // Components appear once an alignment recorded some.
    EXPECT_FALSE(action("action.tools.components")->isEnabled());
    Component component;
    component.id = 0;
    component.camera_ids = {0, 1};
    chunk().components().push_back(component);
    open_menu();
    EXPECT_TRUE(action("action.tools.components")->isEnabled());
}

TEST_F(ToolsMenu, CameraGroupRigNeedsOneGroupSelected) {
    CameraGroup group;
    group.id = 3;
    group.label = "Rig A";
    group.members = {0, 1};
    chunk().camera_groups().push_back(group);

    QAction* rig = action("action.tools.camera_group_rig");
    ASSERT_NE(rig, nullptr);
    open_menu();
    EXPECT_FALSE(rig->isEnabled());
    EXPECT_TRUE(rig->toolTip().contains(QStringLiteral("Select one camera group")));

    NodeRef ref;
    ref.kind = NodeKind::CameraGroup;
    ref.chunk_id = chunk().id();
    ref.item_id = 3;
    window().workspace_selection()->set({ref}, ref);
    open_menu();
    EXPECT_TRUE(rig->isEnabled());

    NodeRef camera = ref;
    camera.kind = NodeKind::Camera;
    window().workspace_selection()->set({camera}, camera);
    open_menu();
    EXPECT_FALSE(rig->isEnabled());
}

TEST_F(ToolsMenu, ResetConfirmation) {
    add_aligned_tie_points(chunk());

    struct Submitted {
        std::string task;
        bool reset = false;
        std::int32_t chunk_id = -1;
    };
    std::vector<Submitted> submitted;
    window().set_submit_handler([&](const std::string& task, Params params, std::int32_t id) {
        Submitted entry;
        entry.task = task;
        entry.reset = params.get_bool("reset_alignment");
        entry.chunk_id = id;
        submitted.push_back(entry);
    });
    int asked = 0;
    bool answer = false;
    window().set_confirm_handler([&](const QString&, const QString&) {
        ++asked;
        return answer;
    });

    QAction* reset = action("action.tools.reset_alignment");
    ASSERT_NE(reset, nullptr);
    open_menu();
    ASSERT_TRUE(reset->isEnabled());

    // Cancel: asked once, nothing submitted.
    reset->trigger();
    EXPECT_EQ(asked, 1);
    EXPECT_TRUE(submitted.empty());

    // Accept: AlignCameras with reset_alignment on the active chunk.
    answer = true;
    reset->trigger();
    EXPECT_EQ(asked, 2);
    ASSERT_EQ(submitted.size(), 1U);
    EXPECT_EQ(submitted[0].task, "AlignCameras");
    EXPECT_TRUE(submitted[0].reset);
    EXPECT_EQ(submitted[0].chunk_id, chunk().id());
}

TEST_F(ToolsMenu, ThinWarnsBeforeTheDialog) {
    add_aligned_tie_points(chunk());
    QString warning;
    window().set_confirm_handler([&](const QString&, const QString& text) {
        warning = text;
        return false;  // declining keeps the parameter dialog from opening
    });
    open_menu();
    QAction* thin = action("action.tools.thin_tie_points");
    ASSERT_NE(thin, nullptr);
    ASSERT_TRUE(thin->isEnabled());
    thin->trigger();
    EXPECT_TRUE(warning.contains(QStringLiteral("after alignment")));
}

TEST(ComponentsDialog, MergeAction) {
    Component main;
    main.id = 0;
    main.label = "Main";
    main.camera_ids = {0, 1, 2};
    main.placed = true;
    Component island;
    island.id = 1;
    island.label = "Island";
    island.camera_ids = {5, 6};
    ComponentsDialog dialog({main, island});

    ASSERT_EQ(dialog.component_count(), 2);
    QTableWidget* table = dialog.table();
    ASSERT_EQ(table->columnCount(), 4);
    EXPECT_EQ(table->item(0, 0)->data(Qt::DisplayRole).toInt(), 0);
    EXPECT_EQ(table->item(0, 1)->text(), QStringLiteral("Main"));
    EXPECT_EQ(table->item(0, 2)->data(Qt::DisplayRole).toInt(), 3);
    EXPECT_EQ(table->item(0, 3)->text(), QStringLiteral("Yes"));
    EXPECT_EQ(table->item(1, 2)->data(Qt::DisplayRole).toInt(), 2);
    EXPECT_EQ(table->item(1, 3)->text(), QStringLiteral("No"));

    // The engine cannot merge components: the button is disabled and says so.
    ASSERT_NE(dialog.merge_button(), nullptr);
    EXPECT_FALSE(dialog.merge_button()->isEnabled());
    EXPECT_TRUE(dialog.merge_button()->toolTip().contains(QStringLiteral("not available")));

    // With a handler installed it follows the selection: only an unplaced component merges.
    std::vector<std::int32_t> merged;
    dialog.set_merge_handler([&](const std::vector<std::int32_t>& ids) { merged = ids; });
    EXPECT_FALSE(dialog.merge_button()->isEnabled());
    table->selectRow(0);
    EXPECT_FALSE(dialog.merge_button()->isEnabled());
    table->selectRow(1);
    EXPECT_TRUE(dialog.merge_button()->isEnabled());
    dialog.merge_button()->click();
    ASSERT_EQ(merged.size(), 1U);
    EXPECT_EQ(merged[0], 1);
}

TEST(CameraGroupDialog, RigToggleWritesTheGroup) {
    Chunk chunk("C");
    CameraGroup group;
    group.id = 7;
    group.label = "Rig";
    group.members = {0, 1};
    group.type = CameraGroupType::Folder;
    group.folder = "/photos/a";
    chunk.camera_groups().push_back(group);

    EXPECT_FALSE(camera_group_is_rig(chunk, 7));
    EXPECT_FALSE(set_camera_group_rig(chunk, 99, true));

    CameraGroupDialog dialog("Rig", 2, CameraGroupType::Folder);
    EXPECT_FALSE(dialog.rig());
    EXPECT_FALSE(dialog.note_label()->isHidden());
    dialog.rig_checkbox()->setChecked(true);
    ASSERT_TRUE(dialog.rig());
    EXPECT_TRUE(set_camera_group_rig(chunk, 7, dialog.rig()));
    EXPECT_TRUE(camera_group_is_rig(chunk, 7));
    EXPECT_EQ(chunk.camera_groups()[0].type, CameraGroupType::Fixed);
    EXPECT_EQ(chunk.camera_groups()[0].members, (std::vector<std::int32_t>{0, 1}));

    EXPECT_TRUE(set_camera_group_rig(chunk, 7, false));
    EXPECT_EQ(chunk.camera_groups()[0].type, CameraGroupType::None);

    CameraGroupDialog rig_dialog("Rig", 2, CameraGroupType::Fixed);
    EXPECT_TRUE(rig_dialog.rig());
}

namespace {

struct SubmittedAlign {
    std::string task;
    std::vector<std::string> cameras;
    bool by_reference = false;
    bool reset = false;
};

}  // namespace

TEST_F(ToolsMenu, AlignSelectedSubmitsTheSelectedCameras) {
    add_aligned_tie_points(chunk());
    std::vector<SubmittedAlign> submitted;
    window().set_submit_handler([&](const std::string& task, Params params, std::int32_t) {
        SubmittedAlign entry;
        entry.task = task;
        entry.cameras = params.get_string_list("cameras");
        entry.by_reference = params.get_bool("by_reference");
        entry.reset = params.get_bool("reset_alignment");
        submitted.push_back(entry);
    });
    QAction* align = action("action.tools.align_selected_cameras");
    ASSERT_NE(align, nullptr);

    NodeRef camera;
    camera.kind = NodeKind::Camera;
    camera.chunk_id = chunk().id();
    camera.item_id = 1;
    window().workspace_selection()->set({camera}, camera);
    open_menu();
    ASSERT_TRUE(align->isEnabled());
    align->trigger();
    ASSERT_EQ(submitted.size(), 1U);
    EXPECT_EQ(submitted[0].task, "AlignCameras");
    // Cameras are named by their (unique) labels, which the task resolves first.
    EXPECT_EQ(submitted[0].cameras, (std::vector<std::string>{"IMG_1"}));
    EXPECT_FALSE(submitted[0].by_reference);
    EXPECT_FALSE(submitted[0].reset);

    // No matches: disabled with the Align Cameras reason, even with a selection.
    chunk().tie_points().matches.clear();
    open_menu();
    EXPECT_FALSE(align->isEnabled());
    EXPECT_TRUE(align->toolTip().contains(QStringLiteral("Match photos")));
}

TEST_F(ToolsMenu, AlignByReference) {
    add_aligned_tie_points(chunk());
    std::vector<SubmittedAlign> submitted;
    window().set_submit_handler([&](const std::string& task, Params params, std::int32_t) {
        SubmittedAlign entry;
        entry.task = task;
        entry.cameras = params.get_string_list("cameras");
        entry.by_reference = params.get_bool("by_reference");
        submitted.push_back(entry);
    });
    QAction* by_reference = action("action.tools.align_by_reference");
    ASSERT_NE(by_reference, nullptr);

    open_menu();
    EXPECT_FALSE(by_reference->isEnabled());
    EXPECT_TRUE(by_reference->toolTip().contains(QStringLiteral("No camera reference locations.")));

    chunk().cameras()[0].reference.location = Eigen::Vector3d(1.0, 2.0, 3.0);
    open_menu();
    ASSERT_TRUE(by_reference->isEnabled());
    by_reference->trigger();
    ASSERT_EQ(submitted.size(), 1U);
    EXPECT_EQ(submitted[0].task, "AlignCameras");
    EXPECT_TRUE(submitted[0].by_reference);
    EXPECT_TRUE(submitted[0].cameras.empty());
}

TEST_F(ToolsMenu, RigToggleIsUndoable) {
    CameraGroup group;
    group.id = 3;
    group.label = "Rig A";
    group.members = {0, 1};
    chunk().camera_groups().push_back(group);
    app().execute(make_set_camera_group_rig_command(chunk().id(), 3, true));
    EXPECT_TRUE(camera_group_is_rig(chunk(), 3));
    app().undo();
    EXPECT_FALSE(camera_group_is_rig(chunk(), 3));
    app().redo();
    EXPECT_TRUE(camera_group_is_rig(chunk(), 3));
}
