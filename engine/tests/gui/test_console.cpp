// Console.*: the Console dock (WP-14.19). The prompt runs on the embedded interpreter, so the
// tests that need one skip themselves in a build without Python; that build's own contract (a
// disabled Python tab that says why) is tested in its place.

#include <thread>

#include <gtest/gtest.h>

#include <QKeyEvent>
#include <QLabel>
#include <QTabWidget>
#include <QTest>

#include "apps/gui/docks/console_pane.hpp"
#include "apps/gui/python_host.hpp"
#include "base/utils/log.hpp"
#include "harness.hpp"

using namespace alphashape;
using namespace alphashape::gui;
using alphashape::gui::testing::GuiTest;
using alphashape::gui::testing::pump_until;

namespace {

class ConsoleTest : public GuiTest {
protected:
    ConsolePane& console() { return *widget<ConsolePane>("pane.console"); }

    bool output_has(const QString& needle) { return console().output_text().contains(needle); }
};

}  // namespace

TEST_F(ConsoleTest, ExecutesAndPrints) {
    if (!PythonHost::compiled_in()) {
        GTEST_SKIP() << "built without Python";
    }
    ASSERT_TRUE(console().python_enabled());

    console().submit(QStringLiteral("print('hello ' + str(1 + 2))"));
    EXPECT_TRUE(output_has(QStringLiteral("hello 3"))) << console().output_text().toStdString();
    EXPECT_TRUE(app().python_host().started());

    // The REPL echoes an expression's value and keeps its names between lines.
    console().submit(QStringLiteral("answer = 41"));
    console().submit(QStringLiteral("answer + 1"));
    EXPECT_TRUE(output_has(QStringLiteral("42")));

    // A multi-line block runs when an empty line ends it.
    console().submit(QStringLiteral("def seven():"));
    EXPECT_EQ(console().prompt(), QStringLiteral("..."));
    console().submit(QStringLiteral("    return 7"));
    console().submit(QString());
    EXPECT_EQ(console().prompt(), QStringLiteral(">>>"));
    console().submit(QStringLiteral("seven() * 6"));
    EXPECT_TRUE(output_has(QStringLiteral("42")));

    // An error prints its traceback and the session goes on, with its names intact.
    console().submit(QStringLiteral("1 / 0"));
    EXPECT_TRUE(output_has(QStringLiteral("ZeroDivisionError")));
    console().submit(QStringLiteral("print(answer, 'still here')"));
    EXPECT_TRUE(output_has(QStringLiteral("41 still here")));

    // The module the console imports is the engine's own.
    console().submit(QStringLiteral("import alphashape; print(len(alphashape.list_tasks()) > 0)"));
    EXPECT_TRUE(output_has(QStringLiteral("True")));
}

TEST_F(ConsoleTest, HistoryRecall) {
    if (!PythonHost::compiled_in()) {
        GTEST_SKIP() << "built without Python";
    }
    ConsoleInput* input = console().input();
    for (const char* line : {"first = 1", "second = 2", "third = 3"}) {
        QTest::keyClicks(input, QString::fromLatin1(line));
        QTest::keyClick(input, Qt::Key_Return);
        EXPECT_TRUE(input->text().isEmpty());
    }
    ASSERT_EQ(input->history().size(), 3);

    QTest::keyClicks(input, QStringLiteral("dra"));  // an unfinished draft
    QTest::keyClick(input, Qt::Key_Up);
    EXPECT_EQ(input->text(), QStringLiteral("third = 3"));
    QTest::keyClick(input, Qt::Key_Up);
    EXPECT_EQ(input->text(), QStringLiteral("second = 2"));
    QTest::keyClick(input, Qt::Key_Up);
    EXPECT_EQ(input->text(), QStringLiteral("first = 1"));
    QTest::keyClick(input, Qt::Key_Up);  // stops at the oldest
    EXPECT_EQ(input->text(), QStringLiteral("first = 1"));
    QTest::keyClick(input, Qt::Key_Down);
    EXPECT_EQ(input->text(), QStringLiteral("second = 2"));
    QTest::keyClick(input, Qt::Key_Down);
    QTest::keyClick(input, Qt::Key_Down);
    EXPECT_EQ(input->text(), QStringLiteral("dra"));  // the draft comes back
    QTest::keyClick(input, Qt::Key_Down);
    EXPECT_EQ(input->text(), QStringLiteral("dra"));

    // A recalled line runs again with Enter.
    input->clear();
    QTest::keyClick(input, Qt::Key_Up);
    QTest::keyClick(input, Qt::Key_Return);
    EXPECT_EQ(input->history().size(), 3) << "a repeat of the last entry is not added again";
}

TEST_F(ConsoleTest, SurfacesEngineLogs) {
    // Needs no Python: engine log lines stream into the pane whatever the build.
    Log::set_level(LogLevel::Info);
    std::thread worker([]() { alphashape::log(LogLevel::Info) << "console-probe from a worker"; });
    const bool arrived = pump_until(
        [&] { return output_has(QStringLiteral("console-probe from a worker")); }, 250);
    worker.join();
    EXPECT_TRUE(arrived) << "the log line did not reach the console within 250 ms";
}

TEST_F(ConsoleTest, DisabledWithoutPythonSaysWhy) {
    if (PythonHost::compiled_in()) {
        GTEST_SKIP() << "this build has Python";
    }
    EXPECT_FALSE(console().python_enabled());
    ASSERT_NE(console().disabled_label(), nullptr);
    EXPECT_FALSE(console().disabled_label()->text().isEmpty());
    EXPECT_FALSE(console().input()->isEnabled());
    EXPECT_FALSE(console().tabs()->isTabEnabled(0));
}

TEST_F(ConsoleTest, DockExistsBesideTheLog) {
    EXPECT_NE(dock("dock.console"), nullptr);
    EXPECT_NE(action("action.view.dock.console"), nullptr);
}
