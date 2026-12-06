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
#include <QListWidget>
#include <QMenu>
#include <QSettings>
#include <QSpinBox>
#include <QString>
#include <QTableWidget>

#include "apps/gui/match_graph_dialog.hpp"
#include "apps/gui/task_dialog.hpp"
#include "common/algorithm/match/match_graph.hpp"
#include "common/core/chunk.hpp"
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
