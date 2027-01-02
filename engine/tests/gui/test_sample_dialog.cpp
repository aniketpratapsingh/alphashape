// SampleDialog.* and the "Try the sample project" entry points (Help menu, start screen).
//
// The transfer is a seam: every test runs against a fake fetcher, so no socket is opened and
// nothing is downloaded. What is proved here is the wiring: nothing starts until the user asks,
// progress and failures are shown, Cancel stops the worker, and the photographs of a successful
// fetch become a new project followed by a note that says what to do next.

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <QDir>
#include <QFile>
#include <QLabel>
#include <QLineEdit>
#include <QMenu>
#include <QProgressBar>
#include <QPushButton>

#include "apps/gui/main_window.hpp"
#include "apps/gui/sample_dialog.hpp"
#include "apps/gui/start_screen.hpp"
#include "base/utils/error.hpp"
#include "harness.hpp"

using namespace alphashape;
using namespace alphashape::gui;
using alphashape::gui::testing::GuiTest;
using alphashape::gui::testing::pump;
using alphashape::gui::testing::pump_until;

namespace {

namespace fs = std::filesystem;

constexpr int kTimeoutMs = 10000;

/// What a fake fetcher saw and what it should do.
struct FakeTransfer {
    std::atomic<int> calls{0};
    std::atomic<bool> started{false};
    std::atomic<bool> ended{false};
    std::atomic<bool> release{false};
    fs::path folder;
};

sample::Extracted fake_result(const fs::path& folder, int count) {
    sample::Extracted result;
    result.root = folder / sample::kFolderName;
    fs::create_directories(result.root / "images");
    for (int i = 0; i < count; ++i) {
        const fs::path photo = result.root / "images" / ("DJI_" + std::to_string(i) + ".JPG");
        std::ofstream(photo, std::ios::binary) << "not really a jpeg";
        result.photos.push_back(photo);
    }
    return result;
}

class SampleDialogTest : public GuiTest {
protected:
    void SetUp() override {
        GuiTest::SetUp();
        window().set_error_handler([this](const QString& title, const QString& message) {
            errors_.emplace_back(title, message);
        });
    }

    std::vector<std::pair<QString, QString>> errors_;
};

TEST_F(SampleDialogTest, NothingIsFetchedUntilDownloadIsPressed) {
    auto transfer = std::make_shared<FakeTransfer>();
    SampleDialog dialog(scratch("sample"));
    dialog.set_fetcher([transfer](const fs::path&, const sample::FetchOptions&) -> sample::Extracted {
        ++transfer->calls;
        return sample::Extracted{};
    });
    dialog.show();
    pump(100);
    EXPECT_EQ(transfer->calls.load(), 0);
    EXPECT_FALSE(dialog.running());
    EXPECT_TRUE(dialog.download_button()->isEnabled());
    // The dialog says what it will do before anything happens.
    EXPECT_NE(dialog.findChild<QLabel*>(QStringLiteral("sample.intro")), nullptr);
}

TEST_F(SampleDialogTest, ASuccessfulFetchAcceptsAndListsThePhotographs) {
    auto transfer = std::make_shared<FakeTransfer>();
    SampleDialog dialog(scratch("sample"));
    dialog.set_fetcher([transfer](const fs::path& folder, const sample::FetchOptions&) -> sample::Extracted {
        ++transfer->calls;
        transfer->folder = folder;
        return fake_result(folder, 3);
    });
    dialog.download_button()->click();
    ASSERT_TRUE(pump_until([&]() { return dialog.result() == QDialog::Accepted; }, kTimeoutMs));
    EXPECT_EQ(transfer->calls.load(), 1);
    EXPECT_EQ(QString::fromStdString(transfer->folder.generic_string()),
              QDir::fromNativeSeparators(scratch("sample")));
    ASSERT_EQ(dialog.photos().size(), 3);
    EXPECT_TRUE(QFile::exists(dialog.photos().front()));
    EXPECT_TRUE(dialog.sample_root().endsWith(QString::fromLatin1(sample::kFolderName)));
    EXPECT_FALSE(dialog.running());
}

TEST_F(SampleDialogTest, ProgressIsShownWhileTheTransferRuns) {
    auto transfer = std::make_shared<FakeTransfer>();
    SampleDialog dialog(scratch("sample"));
    dialog.set_fetcher([transfer](const fs::path& folder, const sample::FetchOptions& options) -> sample::Extracted {
        options.progress(50U * 1024U * 1024U, 100U * 1024U * 1024U);
        transfer->started = true;
        while (!transfer->release) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return fake_result(folder, 1);
    });
    dialog.show();
    dialog.download_button()->click();
    EXPECT_TRUE(dialog.running());
    EXPECT_FALSE(dialog.download_button()->isEnabled());
    EXPECT_FALSE(dialog.folder_edit()->isEnabled());
    ASSERT_TRUE(pump_until([&]() { return dialog.progress()->value() == 50; }, kTimeoutMs));
    EXPECT_TRUE(dialog.progress()->isVisible());
    EXPECT_TRUE(dialog.status_label()->text().contains(QStringLiteral("50")))
        << dialog.status_label()->text().toStdString();
    transfer->release = true;
    ASSERT_TRUE(pump_until([&]() { return dialog.result() == QDialog::Accepted; }, kTimeoutMs));
}

TEST_F(SampleDialogTest, AFailureIsShownInWordsAndCanBeRetried) {
    auto transfer = std::make_shared<FakeTransfer>();
    SampleDialog dialog(scratch("sample"));
    dialog.set_fetcher([transfer](const fs::path& folder, const sample::FetchOptions&) -> sample::Extracted {
        if (++transfer->calls == 1) {
            throw Error(
                "could not download the sample project (http: connection failed). Check your "
                "internet connection and try again");
        }
        return fake_result(folder, 2);
    });
    dialog.show();
    dialog.download_button()->click();
    ASSERT_TRUE(pump_until([&]() { return !dialog.running(); }, kTimeoutMs));
    EXPECT_NE(dialog.result(), QDialog::Accepted);
    EXPECT_TRUE(dialog.status_label()->isVisible());
    EXPECT_TRUE(dialog.status_label()->text().contains(QStringLiteral("internet connection")));
    EXPECT_TRUE(dialog.download_button()->isEnabled());
    EXPECT_EQ(dialog.download_button()->text(), QStringLiteral("Try again"));
    EXPECT_TRUE(dialog.photos().isEmpty());

    dialog.download_button()->click();
    ASSERT_TRUE(pump_until([&]() { return dialog.result() == QDialog::Accepted; }, kTimeoutMs));
    EXPECT_EQ(transfer->calls.load(), 2);
    EXPECT_EQ(dialog.photos().size(), 2);
}

TEST_F(SampleDialogTest, CancelStopsTheWorkerAndClosesTheDialog) {
    auto transfer = std::make_shared<FakeTransfer>();
    {
        SampleDialog dialog(scratch("sample"));
        dialog.set_fetcher([transfer](const fs::path&, const sample::FetchOptions& options) -> sample::Extracted {
            transfer->started = true;
            for (int i = 0; i < 2000 && !options.cancelled(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            transfer->ended = true;
            if (options.cancelled()) {
                throw CancelledError("cancelled");
            }
            return sample::Extracted{};
        });
        dialog.show();
        dialog.download_button()->click();
        ASSERT_TRUE(pump_until([&]() { return transfer->started.load(); }, kTimeoutMs));
        dialog.cancel_button()->click();
        EXPECT_FALSE(dialog.running());
        EXPECT_EQ(dialog.result(), QDialog::Rejected);
        EXPECT_FALSE(dialog.isVisible());
        EXPECT_TRUE(dialog.photos().isEmpty());
        // The worker saw the flag and stopped well before its own 10 s limit.
        ASSERT_TRUE(pump_until([&]() { return transfer->ended.load(); }, kTimeoutMs));
    }
    // Its late "cancelled" signal finds nobody listening.
    pump(100);
}

TEST_F(SampleDialogTest, ClosingTheDialogWhileItRunsCancelsToo) {
    auto transfer = std::make_shared<FakeTransfer>();
    auto dialog = std::make_unique<SampleDialog>(scratch("sample"));
    dialog->set_fetcher([transfer](const fs::path&, const sample::FetchOptions& options) -> sample::Extracted {
        transfer->started = true;
        for (int i = 0; i < 2000 && !options.cancelled(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        transfer->ended = true;
        throw CancelledError("cancelled");
    });
    dialog->show();
    dialog->download_button()->click();
    ASSERT_TRUE(pump_until([&]() { return transfer->started.load(); }, kTimeoutMs));
    dialog.reset();  // destroyed mid-transfer
    ASSERT_TRUE(pump_until([&]() { return transfer->ended.load(); }, kTimeoutMs));
    pump(100);
}

TEST_F(SampleDialogTest, BrowseChoosesTheFolderTheFetchUses) {
    auto transfer = std::make_shared<FakeTransfer>();
    SampleDialog dialog(scratch("first"));
    dialog.set_browse_handler([this](const QString&) { return scratch("second"); });
    dialog.set_fetcher([transfer](const fs::path& folder, const sample::FetchOptions&) -> sample::Extracted {
        transfer->folder = folder;
        return fake_result(folder, 1);
    });
    dialog.browse_button()->click();
    EXPECT_EQ(dialog.folder(), QDir::fromNativeSeparators(scratch("second")));
    dialog.download_button()->click();
    ASSERT_TRUE(pump_until([&]() { return dialog.result() == QDialog::Accepted; }, kTimeoutMs));
    EXPECT_EQ(QString::fromStdString(transfer->folder.generic_string()),
              QDir::fromNativeSeparators(scratch("second")));
}

TEST_F(SampleDialogTest, AnEmptyFolderIsRefusedWithoutFetching) {
    auto transfer = std::make_shared<FakeTransfer>();
    SampleDialog dialog{QString()};
    dialog.set_fetcher([transfer](const fs::path&, const sample::FetchOptions&) -> sample::Extracted {
        ++transfer->calls;
        return sample::Extracted{};
    });
    dialog.show();
    dialog.download_button()->click();
    pump(50);
    EXPECT_EQ(transfer->calls.load(), 0);
    EXPECT_FALSE(dialog.running());
    EXPECT_TRUE(dialog.status_label()->isVisible());
}

TEST_F(SampleDialogTest, TheDefaultFolderIsPerUser) {
    const QString folder = SampleDialog::default_folder();
    EXPECT_TRUE(folder.endsWith(QStringLiteral("sample-projects"))) << folder.toStdString();
}

// --- Entry points ---------------------------------------------------------------------------

TEST_F(SampleDialogTest, TheHelpMenuOffersTheSampleProject) {
    QAction* entry = action("action.help.try_sample");
    ASSERT_NE(entry, nullptr);
    EXPECT_TRUE(menu("menu.help")->actions().contains(entry));
    EXPECT_TRUE(entry->text().contains(QStringLiteral("Sample Project")));
}

TEST_F(SampleDialogTest, TheStartScreenOffersTheSampleProjectAlways) {
    show_window();
    QPushButton* button = window().start_screen()->try_sample_button();
    ASSERT_NE(button, nullptr);
    EXPECT_TRUE(button->isVisible());
    EXPECT_TRUE(button->isEnabled());
}

TEST_F(SampleDialogTest, ChoosingItStartsAProjectAndNamesTheNextSteps) {
    const QString first = scratch("a.jpg");
    const QString second = scratch("b.jpg");
    for (const QString& path : {first, second}) {
        QFile file(path);
        ASSERT_TRUE(file.open(QIODevice::WriteOnly));
        file.write("not really a jpeg");
    }
    int asked = 0;
    window().set_sample_handler([&]() {
        ++asked;
        return QStringList{first, second};
    });
    QString notice_title;
    QString notice_text;
    window().set_notice_handler([&](const QString& title, const QString& text) {
        notice_title = title;
        notice_text = text;
    });
    show_window();

    ASSERT_TRUE(trigger("action.help.try_sample"));
    EXPECT_EQ(asked, 1);
    EXPECT_FALSE(window().showing_start_screen());
    ASSERT_EQ(app().document().workspace().chunks().size(), 1U);
    EXPECT_TRUE(notice_text.contains(QStringLiteral("Match Photos")));
    EXPECT_TRUE(notice_text.contains(QStringLiteral("Align Cameras")));
    EXPECT_TRUE(notice_text.contains(QStringLiteral("BSD 2-Clause")));
    EXPECT_TRUE(notice_text.contains(QStringLiteral("2")));
    // Let the AddPhotos job end (it fails on the fake bytes, which the error handler collects).
    ASSERT_TRUE(pump_until([&]() { return !app().jobs().busy(); }, kTimeoutMs));
}

TEST_F(SampleDialogTest, TheStartScreenButtonRunsTheSameFlow) {
    int asked = 0;
    window().set_sample_handler([&]() {
        ++asked;
        return QStringList();  // the user cancelled
    });
    bool noticed = false;
    window().set_notice_handler([&](const QString&, const QString&) { noticed = true; });
    show_window();
    window().start_screen()->try_sample_button()->click();
    EXPECT_EQ(asked, 1);
    EXPECT_FALSE(noticed);
    EXPECT_TRUE(window().showing_start_screen());
    EXPECT_TRUE(app().document().workspace().chunks().empty());
}

}  // namespace
