// ShortcutsTest.*: the shortcut table and editor (WP-14.20) over the real main window's actions.

#include <gtest/gtest.h>

#include <QAction>
#include <QKeySequence>
#include <QKeySequenceEdit>
#include <QLabel>
#include <QSettings>

#include "apps/gui/shortcuts_editor.hpp"
#include "harness.hpp"

using namespace alphashape::gui;
using alphashape::gui::testing::GuiTest;

namespace {
class ShortcutsTest : public GuiTest {};
}  // namespace

TEST_F(ShortcutsTest, ListsEveryActionCommand) {
    ShortcutTable table(&window(), app().settings());
    EXPECT_GE(table.row_of(QStringLiteral("action.file.save")), 0);
    EXPECT_GE(table.row_of(QStringLiteral("action.edit.shortcuts")), 0);
    EXPECT_GE(table.row_of(QStringLiteral("action.help.contents")), 0);
    // Recent-file slots are not commands.
    EXPECT_LT(table.row_of(QStringLiteral("action.file.recent.0")), 0);
    const int row = table.row_of(QStringLiteral("action.file.save"));
    EXPECT_EQ(table.command(row).default_sequence, QKeySequence(QKeySequence::Save));
    EXPECT_FALSE(table.is_customized(row));
}

TEST_F(ShortcutsTest, RebindChangesAction) {
    const QKeySequence wanted(QStringLiteral("Ctrl+Alt+Shift+S"));
    {
        ShortcutTable table(&window(), app().settings());
        const int row = table.row_of(QStringLiteral("action.file.save"));
        ASSERT_GE(row, 0);
        EXPECT_TRUE(table.set_sequence(row, wanted).isEmpty());
        EXPECT_EQ(action("action.file.save")->shortcut(), wanted);
        EXPECT_TRUE(table.is_customized(row));
        EXPECT_EQ(app().settings().value("shortcuts/action.file.save").toString(),
                  wanted.toString(QKeySequence::PortableText));
    }
    // A restart keeps the binding.
    rebuild(/*reset_settings=*/false);
    EXPECT_EQ(action("action.file.save")->shortcut(), wanted);

    // Reset goes back to the default and forgets the stored value.
    ShortcutTable table(&window(), app().settings());
    const int row = table.row_of(QStringLiteral("action.file.save"));
    EXPECT_EQ(table.command(row).default_sequence, QKeySequence(QKeySequence::Save));
    table.reset(row);
    EXPECT_EQ(action("action.file.save")->shortcut(), QKeySequence(QKeySequence::Save));
    EXPECT_FALSE(app().settings().contains("shortcuts/action.file.save"));

    // Unbinding is stored too, and survives a restart.
    table.set_sequence(row, QKeySequence());
    EXPECT_TRUE(action("action.file.save")->shortcut().isEmpty());
    rebuild(/*reset_settings=*/false);
    EXPECT_TRUE(action("action.file.save")->shortcut().isEmpty());
}

TEST_F(ShortcutsTest, ConflictDetected) {
    ShortcutTable table(&window(), app().settings());
    const int save = table.row_of(QStringLiteral("action.file.save"));
    const int open = table.row_of(QStringLiteral("action.file.open"));
    ASSERT_GE(save, 0);
    ASSERT_GE(open, 0);
    EXPECT_TRUE(table.conflicting_ids().isEmpty());

    // Binding Open's key to Save reports the clash and resolves nothing.
    const QStringList clashes = table.set_sequence(save, QKeySequence(QKeySequence::Open));
    EXPECT_FALSE(clashes.isEmpty());
    EXPECT_TRUE(clashes.contains(table.command(open).label));
    EXPECT_EQ(table.conflicts(open), QStringList{table.command(save).label});
    EXPECT_TRUE(table.conflicting_ids().contains(QStringLiteral("action.file.save")));
    EXPECT_TRUE(table.conflicting_ids().contains(QStringLiteral("action.file.open")));
    EXPECT_EQ(action("action.file.open")->shortcut(), QKeySequence(QKeySequence::Open));
    EXPECT_FALSE(table.data(table.index(save, ShortcutTable::ConflictColumn), Qt::DisplayRole)
                     .toString()
                     .isEmpty());

    table.reset_all();
    EXPECT_TRUE(table.conflicting_ids().isEmpty());
}

TEST_F(ShortcutsTest, EditorAssignsAndWarns) {
    ShortcutsEditor editor(&window(), app().settings());
    ASSERT_TRUE(editor.select_command(QStringLiteral("action.file.save")));
    editor.sequence_edit()->setKeySequence(QKeySequence(QKeySequence::Open));
    // The conflict is shown before anything is assigned.
    EXPECT_FALSE(editor.conflict_label()->text().isEmpty());
    editor.assign_current();
    EXPECT_EQ(action("action.file.save")->shortcut(), QKeySequence(QKeySequence::Open));

    editor.sequence_edit()->setKeySequence(QKeySequence(QStringLiteral("Ctrl+Alt+Shift+K")));
    EXPECT_TRUE(editor.conflict_label()->text().isEmpty());
}

TEST_F(ShortcutsTest, DamagedStoredBindingKeepsDefault) {
    app().settings().setValue("shortcuts/action.file.save", QStringLiteral("@@@"));
    rebuild(/*reset_settings=*/false);
    EXPECT_EQ(action("action.file.save")->shortcut(), QKeySequence(QKeySequence::Save));
}
