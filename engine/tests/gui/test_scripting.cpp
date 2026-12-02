// Scripting.*: the embedded Python host behind the console and `-r` / `--gui` (WP-14.19).
// A build without Python skips the interpreter tests; the stub's contract is covered by
// Console.DisabledWithoutPythonSaysWhy.

#include <algorithm>
#include <fstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <QProcess>
#include <QString>
#include <QStringList>

#include "apps/gui/app.hpp"
#include "apps/gui/command_line.hpp"
#include "apps/gui/docks/console_pane.hpp"
#include "apps/gui/python_host.hpp"
#include "common/core/chunk.hpp"
#include "common/tasks/params.hpp"
#include "common/tasks/registry.hpp"
#include "harness.hpp"

using namespace alphashape;
using namespace alphashape::gui;
using alphashape::gui::testing::GuiTest;
using alphashape::gui::testing::pump_until;

namespace {

void write_text(const QString& path, const std::string& text) {
    std::ofstream file(path.toStdString(), std::ios::binary | std::ios::trunc);
    file << text;
}

/// What the registry says the script below prints: the task names, one per line, sorted, then
/// the default of DetectFeatures' keypoint_limit as the CLI's --list-params formats it.
std::string expected_listing() {
    TaskRegistry& registry = builtin_registry();
    std::vector<std::string> names = registry.names();
    std::sort(names.begin(), names.end());
    std::string text;
    for (const std::string& name : names) {
        text += name + "\n";
    }
    for (const ParamSpec& spec : registry.require("DetectFeatures").schema.specs()) {
        if (spec.name == "keypoint_limit") {
            text += format_param_value(spec.default_value) + "\n";
        }
    }
    return text;
}

constexpr const char* kListingScript =
    "import alphashape\n"
    "for name in sorted(alphashape.list_tasks()):\n"
    "    print(name)\n"
    "print(alphashape.task_params('DetectFeatures')['keypoint_limit'][1])\n";

class ScriptingTest : public GuiTest {
protected:
    void SetUp() override {
        GuiTest::SetUp();
        Chunk& added = app().document().workspace().add_chunk("Chunk 1");
        app().document().set_active_chunk_id(added.id());
    }

    void add_fixture_photos() {
        Params params = make_params(builtin_registry().require("AddPhotos"));
        const std::string dir = ALPHASHAPE_GUI_DATA_DIR;
        params.set("filenames", ParamValue{std::vector<std::string>{dir + "/cam_a1.jpg",
                                                                   dir + "/cam_a2.jpg"}});
        run_task(builtin_registry(), app().document(), "AddPhotos", params);
    }

    PythonHost::Output run(const std::string& source) {
        const QString path = scratch(QStringLiteral("script.py"));
        write_text(path, source);
        return app().python_host().run_script(path.toStdString());
    }
};

}  // namespace

TEST_F(ScriptingTest, RunScriptMatchesCli) {
    if (!PythonHost::compiled_in()) {
        GTEST_SKIP() << "built without Python";
    }
    const std::string expected = expected_listing();
    ASSERT_FALSE(expected.empty());

    // In process, through the host the console uses.
    const PythonHost::Output in_process = run(kListingScript);
    EXPECT_TRUE(in_process.ok) << in_process.err;
    EXPECT_EQ(in_process.out, expected);

    // And through the real command line: `alphashape-gui -r script.py`, no window.
    const QString path = scratch(QStringLiteral("listing.py"));
    write_text(path, kListingScript);
    QProcess process;
    process.start(QStringLiteral(ALPHASHAPE_GUI_EXE), {QStringLiteral("-r"), path});
    ASSERT_TRUE(process.waitForFinished(60000)) << "-r did not finish";
    EXPECT_EQ(process.exitCode(), 0) << process.readAllStandardError().toStdString();
    EXPECT_EQ(process.readAllStandardOutput().toStdString(), expected);

    // A script that raises exits 1 and says why on stderr.
    const QString bad = scratch(QStringLiteral("bad.py"));
    write_text(bad, "raise RuntimeError('boom from a script')\n");
    QProcess failing;
    failing.start(QStringLiteral(ALPHASHAPE_GUI_EXE), {QStringLiteral("-r"), bad});
    ASSERT_TRUE(failing.waitForFinished(60000));
    EXPECT_EQ(failing.exitCode(), 1);
    EXPECT_TRUE(failing.readAllStandardError().contains("boom from a script"));
}

TEST_F(ScriptingTest, SharesTheConsoleNamespace) {
    if (!PythonHost::compiled_in()) {
        GTEST_SKIP() << "built without Python";
    }
    auto* console = window().console_pane();
    console->submit(QStringLiteral("from_console = 5"));
    const PythonHost::Output first = run("print('script sees', from_console)\nfrom_script = 6\n");
    EXPECT_TRUE(first.ok) << first.err;
    EXPECT_EQ(first.out, "script sees 5\n");
    console->submit(QStringLiteral("print('console sees', from_script)"));
    EXPECT_TRUE(console->output_text().contains(QStringLiteral("console sees 6")));
}

TEST_F(ScriptingTest, ApplicationHooks) {
    if (!PythonHost::compiled_in()) {
        GTEST_SKIP() << "built without Python";
    }
    add_fixture_photos();
    Chunk& chunk = *app().document().active_chunk();
    ASSERT_EQ(chunk.tie_points().keypoint_sets.size(), 0U);

    const PythonHost::Output hooks = run(
        "import alphashape\n"
        "app = alphashape.application()\n"
        "print('gui', app.gui_running)\n"
        "print('version', bool(app.version))\n"
        "doc = app.document\n"
        "print('same chunk', app.chunk.id == doc.active_chunk.id)\n"
        "job = app.enqueue_task('DetectFeatures', keypoint_limit=2000)\n"
        "print('queued', job > 0, app.busy)\n"
        "print('idle', app.wait_idle(120000))\n"
        "print('after', app.busy)\n");
    ASSERT_TRUE(hooks.ok) << hooks.err;
    EXPECT_EQ(hooks.out,
              "gui True\n"
              "version True\n"
              "same chunk True\n"
              "queued True True\n"
              "idle True\n"
              "after False\n");
    // The queued task ran on the job worker and finished while the script waited.
    EXPECT_EQ(chunk.tie_points().keypoint_sets.size(), 2U);

    // An unknown task or keyword is the same error Document.run_task gives.
    const PythonHost::Output bad = run(
        "import alphashape\n"
        "try:\n"
        "    alphashape.application().enqueue_task('NoSuchTask')\n"
        "except alphashape.Error as e:\n"
        "    print('rejected')\n");
    EXPECT_TRUE(bad.ok) << bad.err;
    EXPECT_EQ(bad.out, "rejected\n");
}

TEST(Scripting, NoGuiRaises) {
    if (!PythonHost::compiled_in()) {
        GTEST_SKIP() << "built without Python";
    }
    GuiApp app{Options{}};  // an app with no window: nothing registered the GUI backend
    PythonHost& host = app.python_host();
    EXPECT_FALSE(host.gui_running());
    const PythonHost::Output result = host.execute(
        "import alphashape\n"
        "application = alphashape.application()\n"
        "print('version', bool(application.version), application.gui_running)\n"
        "for member in ('document', 'chunk', 'busy'):\n"
        "    try:\n"
        "        getattr(application, member)\n"
        "    except alphashape.Error as e:\n"
        "        print(member, 'raised', 'no GUI is running' in str(e))\n"
        "try:\n"
        "    application.enqueue_task('DetectFeatures')\n"
        "except alphashape.Error as e:\n"
        "    print('enqueue_task raised')\n");
    EXPECT_TRUE(result.ok) << result.err;
    EXPECT_EQ(result.out,
              "version True False\n"
              "document raised True\n"
              "chunk raised True\n"
              "busy raised True\n"
              "enqueue_task raised\n");
}

TEST(Scripting, CommandLineAcceptsRunScriptAndGui) {
    const ParseResult plain = parse_command_line({"-r", "job.py"});
    ASSERT_TRUE(plain.ok()) << plain.error;
    ASSERT_TRUE(plain.options.run_script.has_value());
    EXPECT_EQ(*plain.options.run_script, "job.py");
    EXPECT_FALSE(plain.options.gui);

    const ParseResult windowed = parse_command_line({"--gui", "--run-script=job.py", "site.psx"});
    ASSERT_TRUE(windowed.ok()) << windowed.error;
    EXPECT_TRUE(windowed.options.gui);
    EXPECT_EQ(*windowed.options.run_script, "job.py");
    EXPECT_EQ(*windowed.options.open_path, "site.psx");

    EXPECT_FALSE(parse_command_line({"-r"}).ok());
    EXPECT_FALSE(parse_command_line({"-r", "a.py", "-r", "b.py"}).ok());
    EXPECT_FALSE(parse_command_line({"--gui=yes"}).ok());
}
