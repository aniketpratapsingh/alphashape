// DocsScreenshots.*: renders the main views of the window to PNG files for the user manual.
//
// Opt-in: the test does nothing (it is skipped) unless ALPHASHAPE_DOCS_SCREENSHOT_DIR names a
// directory. The docs workflow's screenshot step sets it; an ordinary ctest run never writes
// a file. The window is the real MainWindow on the offscreen platform, so the images show the
// menus, docks and theme exactly as the application lays them out. The 3-D viewport is a
// QRhi widget and has no graphics API under the offscreen plugin, so it appears empty.

#include <gtest/gtest.h>

#include <QDir>
#include <QMenu>
#include <QString>

#include "apps/gui/app.hpp"
#include "apps/gui/main_window.hpp"
#include "apps/gui/start_screen.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/document.hpp"
#include "harness.hpp"

using namespace alphashape;
using namespace alphashape::gui;
using alphashape::gui::testing::GuiTest;
using alphashape::gui::testing::pump;

namespace {

using DocsScreenshots = GuiTest;

/// Writes `<dir>/<name>.png` for `widget`; fails the test when no file appears.
void capture(const QString& directory, QWidget* widget, const QString& name) {
    ASSERT_NE(widget, nullptr) << name.toStdString();
    ASSERT_TRUE(widget->grab().save(QDir(directory).filePath(name + QStringLiteral(".png"))))
        << name.toStdString();
}

}  // namespace

TEST_F(DocsScreenshots, CapturesTheMainViews) {
    const QString directory = qEnvironmentVariable("ALPHASHAPE_DOCS_SCREENSHOT_DIR");
    if (directory.isEmpty()) {
        GTEST_SKIP() << "ALPHASHAPE_DOCS_SCREENSHOT_DIR is not set";
    }
    ASSERT_TRUE(QDir().mkpath(directory));

    window().resize(1440, 900);
    show_window();

    // The start screen, before any project exists.
    trigger("action.view.theme.dark");
    pump(60);
    capture(directory, window().start_screen(), QStringLiteral("start-screen-dark"));
    trigger("action.view.theme.light");
    pump(60);
    capture(directory, window().start_screen(), QStringLiteral("start-screen-light"));

    // A project with one chunk: the workspace, photos, log and console panes around the view.
    app().execute(make_add_chunk_command(app().document().workspace(), "Site", -1));
    pump(120);
    capture(directory, &window(), QStringLiteral("main-window-light"));
    trigger("action.view.theme.dark");
    pump(60);
    capture(directory, &window(), QStringLiteral("main-window-dark"));

    // The Workflow menu, which lists the stages in the order they are run.
    if (QMenu* workflow = window().findChild<QMenu*>(QStringLiteral("menu.workflow"))) {
        workflow->adjustSize();
        capture(directory, workflow, QStringLiteral("workflow-menu"));
    }
}
