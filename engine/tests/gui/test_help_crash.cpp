// HelpCrash.*: Help window, About box, crash log and dialog, Run Script dialog (WP-14.20).

#include <gtest/gtest.h>

#include <QAction>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QSettings>
#include <QSignalSpy>
#include <QTemporaryDir>
#include <QTextBrowser>
#include <QTextStream>

#include "apps/gui/about_dialog.hpp"
#include "apps/gui/crash_dialog.hpp"
#include "apps/gui/crash_handler.hpp"
#include "apps/gui/help_browser.hpp"
#include "apps/gui/run_script_dialog.hpp"
#include "harness.hpp"

using namespace alphashape::gui;
using alphashape::gui::testing::GuiTest;

namespace {
class HelpCrashTest : public GuiTest {};

void write_file(const QString& path, const QString& text) {
    QFile file(path);
    ASSERT_TRUE(file.open(QIODevice::WriteOnly | QIODevice::Text));
    QTextStream(&file) << text;
}
}  // namespace

TEST_F(HelpCrashTest, HelpOpensBundledDocs) {
    QTemporaryDir docs;
    ASSERT_TRUE(docs.isValid());
    write_file(QDir(docs.path()).filePath(QStringLiteral("README.md")),
               QStringLiteral("# Guide\n\nHello docs.\n"));
    HelpBrowser browser;
    ASSERT_TRUE(browser.show_contents({docs.path(), QDir(docs.path()).filePath("README.md")}));
    EXPECT_TRUE(browser.browser()->toPlainText().contains(QStringLiteral("Hello docs.")));

    // A folder without a front page gets a generated list of its documents.
    QTemporaryDir bare;
    write_file(QDir(bare.path()).filePath(QStringLiteral("crs-guide.md")), QStringLiteral("# CRS\n"));
    ASSERT_TRUE(browser.show_contents({bare.path(), QString()}));
    EXPECT_TRUE(browser.browser()->toPlainText().contains(QStringLiteral("crs-guide.md")));

    // Nothing found: it says so.
    EXPECT_FALSE(browser.show_contents({}));
    EXPECT_TRUE(browser.browser()->toPlainText().contains(QStringLiteral("not found")));
}

TEST_F(HelpCrashTest, HelpActionFindsDocsFromEnvironment) {
    QTemporaryDir docs;
    ASSERT_TRUE(docs.isValid());
    write_file(QDir(docs.path()).filePath(QStringLiteral("index.html")),
               QStringLiteral("<html><body><p>Env docs</p></body></html>"));
    qputenv("ALPHASHAPE_DOCS_DIR", docs.path().toLocal8Bit());
    const HelpBrowser::Contents found = HelpBrowser::find_contents();
    qunsetenv("ALPHASHAPE_DOCS_DIR");
    EXPECT_TRUE(found.found());
    EXPECT_TRUE(found.page.endsWith(QStringLiteral("index.html")));
    ASSERT_NE(action("action.help.contents"), nullptr);
    EXPECT_EQ(action("action.help.contents")->shortcut(), QKeySequence(QKeySequence::HelpContents));
}

TEST_F(HelpCrashTest, AboutDialogShowsVersionAndLicences) {
    AboutDialog dialog(QStringLiteral("1.2.3"), window().about_text());
    EXPECT_TRUE(dialog.title_label()->text().contains(QStringLiteral("1.2.3")));
    EXPECT_TRUE(dialog.body()->toPlainText().contains(QStringLiteral("General Public License")));
    EXPECT_TRUE(dialog.licences()->toPlainText().contains(QStringLiteral("Open Font License")));
}

TEST_F(HelpCrashTest, CrashLogRecordsMessagesAndReason) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    CrashLog::clear();
    CrashLog::note(QStringLiteral("[engine] about to fail"));
    const QString path = CrashLog::write(QStringLiteral("boom"), dir.path());
    ASSERT_FALSE(path.isEmpty());
    EXPECT_TRUE(QFileInfo(path).fileName().startsWith(QStringLiteral("crash-")));
    QFile file(path);
    ASSERT_TRUE(file.open(QIODevice::ReadOnly));
    const QString text = QString::fromUtf8(file.readAll());
    EXPECT_TRUE(text.contains(QStringLiteral("reason: boom")));
    EXPECT_TRUE(text.contains(QStringLiteral("about to fail")));

    // Old logs are pruned.
    for (int i = 0; i < CrashLog::kKeepFiles + 5; ++i) {
        write_file(QDir(dir.path()).filePath(QStringLiteral("crash-0000%1.log").arg(1000 + i)),
                   QStringLiteral("x"));
    }
    CrashLog::write(QStringLiteral("again"), dir.path());
    EXPECT_LE(QDir(dir.path()).entryList({QStringLiteral("crash-*.log")}, QDir::Files).size(),
              CrashLog::kKeepFiles);
    CrashLog::clear();
}

TEST_F(HelpCrashTest, CrashDialogOffersOpenLogRestartQuit) {
    QString opened;
    {
        CrashDialog dialog(QStringLiteral("detail"), QStringLiteral("/tmp/x.log"));
        dialog.set_open_handler([&](const QString& p) { opened = p; });
        dialog.open_log_button()->click();
        EXPECT_EQ(opened, QStringLiteral("/tmp/x.log"));
        EXPECT_EQ(dialog.choice(), CrashDialog::Choice::None);  // Open Log keeps it open
        dialog.restart_button()->click();
        EXPECT_EQ(dialog.choice(), CrashDialog::Choice::Restart);
    }
    CrashDialog quitting(QStringLiteral("detail"), QString());
    EXPECT_FALSE(quitting.open_log_button()->isEnabled());  // no log was written
    quitting.quit_button()->click();
    EXPECT_EQ(quitting.choice(), CrashDialog::Choice::Quit);
}

TEST_F(HelpCrashTest, RunScriptDialogValidatesAndEmits) {
    QTemporaryDir dir;
    ASSERT_TRUE(dir.isValid());
    const QString script = QDir(dir.path()).filePath(QStringLiteral("job.py"));
    write_file(script, QStringLiteral("print(1)\n"));
    const QString text_file = QDir(dir.path()).filePath(QStringLiteral("notes.txt"));
    write_file(text_file, QStringLiteral("x"));

    EXPECT_FALSE(RunScriptDialog::problem_with(QString()).isEmpty());
    EXPECT_FALSE(RunScriptDialog::problem_with(QDir(dir.path()).filePath("missing.py")).isEmpty());
    EXPECT_FALSE(RunScriptDialog::problem_with(text_file).isEmpty());
    EXPECT_TRUE(RunScriptDialog::problem_with(script).isEmpty());

    RunScriptDialog dialog(app().settings());
    QSignalSpy spy(&dialog, &RunScriptDialog::run_requested);
    dialog.path_edit()->setText(text_file);
    EXPECT_FALSE(dialog.submit());
    EXPECT_FALSE(dialog.error_label()->text().isEmpty());
    EXPECT_EQ(spy.count(), 0);
    dialog.path_edit()->setText(script);
    EXPECT_TRUE(dialog.submit());
    ASSERT_EQ(spy.count(), 1);
    EXPECT_EQ(spy.first().first().toString(), QFileInfo(script).absoluteFilePath());
    EXPECT_EQ(app().settings().value("scripts/last").toString(),
              QFileInfo(script).absoluteFilePath());
}
