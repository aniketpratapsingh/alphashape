// ModelManagerPage.*: the Models page of Preferences (WP-15.15). The model manager is real but
// its store and its "download server" live in a scratch directory: the entry's URL is a file://
// URL, so a download is a local copy that still goes through the manager's SHA-256 verification
// and licence gate.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <system_error>

#include <gtest/gtest.h>

#include <QDir>
#include <QProgressBar>
#include <QPushButton>
#include <QString>
#include <QTableWidget>
#include <QTemporaryDir>

#include "apps/gui/model_manager_page.hpp"
#include "base/platform/env.hpp"
#include "common/algorithm/ml/model_manager.hpp"
#include "common/algorithm/ml/sha256.hpp"
#include "harness.hpp"

using namespace alphashape;
using namespace alphashape::gui;
using alphashape::gui::testing::pump_until;

namespace {

namespace fs = std::filesystem;

std::string pattern_bytes(std::size_t count) {
    std::string out(count, '\0');
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint32_t mixed = static_cast<std::uint32_t>(i) * 2654435761U;
        out[i] = static_cast<char>((mixed >> 13U) & 0xFFU);
    }
    return out;
}

void write_file(const std::string& path, const std::string& bytes) {
    std::error_code ec;
    fs::create_directories(platform::path_from_utf8(path).parent_path(), ec);
    std::ofstream out(platform::path_from_utf8(path), std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

bool exists(const std::string& path) {
    std::error_code ec;
    return fs::exists(platform::path_from_utf8(path), ec);
}

class ModelManagerPageTest : public ::testing::Test {
protected:
    void SetUp() override {
        ASSERT_TRUE(dir_.isValid());
        content_ = pattern_bytes(6000);
        const std::string source = path("server/tiny.onnx");
        write_file(source, content_);
        // file:///abs/path (POSIX) or file:///C:/path (Windows): always three slashes.
        url_ = "file://" + std::string(source[0] == '/' ? "" : "/") + source;
    }

    std::string path(const std::string& relative) const {
        return QDir::fromNativeSeparators(QDir(dir_.path()).filePath(QString::fromStdString(relative)))
            .toStdString();
    }

    std::shared_ptr<ml::ModelManager> make_manager(bool pinned = true) {
        ml::ModelEntry entry;
        entry.name = "tiny";
        entry.task = "unit_test";
        entry.arch = "none";
        entry.file = "tiny.onnx";
        entry.bytes = content_.size();
        entry.sha256 = pinned ? ml::sha256_hex(content_) : std::string(64, '0');
        entry.url = url_;
        entry.licence = "Apache-2.0";
        entry.source_page = "https://example.invalid/tiny";
        ml::ModelManagerOptions options;
        options.model_dir = path("models");
        options.licence_dir = path("licence");
        options.index = {entry};
        options.timeout_ms = 5000;
        return std::make_shared<ml::ModelManager>(options);
    }

    QTemporaryDir dir_;
    std::string content_;
    std::string url_;
};

TEST_F(ModelManagerPageTest, StatusAndDownload) {
    const auto manager = make_manager();
    ModelManagerPage page(manager);
    ASSERT_EQ(page.row_count(), 1);
    EXPECT_EQ(page.model_name(0), QStringLiteral("tiny"));
    EXPECT_EQ(page.status_text(0), QStringLiteral("Not downloaded"));
    // Nothing is selected yet, so no button works.
    EXPECT_FALSE(page.download_button()->isEnabled());

    int asked = 0;
    page.set_licence_handler([&asked](const ml::ModelEntry& entry) {
        ++asked;
        return entry.licence == "Apache-2.0";
    });
    page.select_row(0);
    ASSERT_TRUE(page.download_button()->isEnabled());
    EXPECT_FALSE(manager->licence_accepted("tiny"));

    page.download_button()->click();
    EXPECT_TRUE(page.busy());
    EXPECT_EQ(page.status_text(0), QStringLiteral("Downloading"));
    EXPECT_FALSE(page.download_button()->isEnabled()) << "one operation at a time";
    ASSERT_TRUE(pump_until([&page]() { return !page.busy(); }, 20000));

    EXPECT_EQ(page.status_text(0), QStringLiteral("Ready"));
    EXPECT_EQ(asked, 1);
    EXPECT_TRUE(manager->licence_accepted("tiny"));
    EXPECT_EQ(manager->status("tiny"), ml::ModelStatus::Ready);
    EXPECT_TRUE(exists(manager->model_path("tiny")));
    EXPECT_FALSE(page.progress_bar()->isVisible());
}

TEST_F(ModelManagerPageTest, DecliningTheLicenceDownloadsNothing) {
    const auto manager = make_manager();
    ModelManagerPage page(manager);
    page.set_licence_handler([](const ml::ModelEntry&) { return false; });
    page.select_row(0);
    page.download_selected();
    EXPECT_FALSE(page.busy());
    EXPECT_EQ(page.status_text(0), QStringLiteral("Not downloaded"));
    EXPECT_FALSE(manager->licence_accepted("tiny"));
    EXPECT_FALSE(exists(manager->model_path("tiny")));
}

TEST_F(ModelManagerPageTest, VerifyAndRemove) {
    const auto manager = make_manager();
    // A file placed by hand is "Installed" until it is checked.
    write_file(manager->model_path("tiny"), content_);
    ModelManagerPage page(manager);
    EXPECT_EQ(page.status_text(0), QStringLiteral("Installed"));

    page.select_row(0);
    page.verify_button()->click();
    ASSERT_TRUE(pump_until([&page]() { return !page.busy(); }, 20000));
    EXPECT_EQ(page.status_text(0), QStringLiteral("Ready"));

    // A damaged file is reported as corrupt and kept (Remove is the user's decision).
    write_file(manager->model_path("tiny"), content_ + "x");
    page.verify_selected();
    ASSERT_TRUE(pump_until([&page]() { return !page.busy(); }, 20000));
    EXPECT_EQ(page.status_text(0), QStringLiteral("Corrupt"));
    EXPECT_TRUE(exists(manager->model_path("tiny")));

    page.set_remove_handler([](const ml::ModelEntry&) { return false; });
    page.remove_selected();
    EXPECT_TRUE(exists(manager->model_path("tiny"))) << "declined: nothing removed";
    EXPECT_EQ(page.status_text(0), QStringLiteral("Corrupt"));

    page.set_remove_handler([](const ml::ModelEntry&) { return true; });
    page.remove_selected();
    EXPECT_FALSE(exists(manager->model_path("tiny")));
    EXPECT_EQ(page.status_text(0), QStringLiteral("Not downloaded"));
}

TEST_F(ModelManagerPageTest, FailedDownloadIsReported) {
    // The mirror has no such file: the transfer fails and the page says so instead of hanging.
    url_ = "file://" + std::string(path("server/missing.onnx")[0] == '/' ? "" : "/") +
           path("server/missing.onnx");
    const auto manager = make_manager();
    ModelManagerPage page(manager);
    page.set_licence_handler([](const ml::ModelEntry&) { return true; });
    page.select_row(0);
    QString finished_error;
    QObject::connect(&page, &ModelManagerPage::operation_finished,
                     [&finished_error](const QString&, const QString& error) {
                         finished_error = error;
                     });
    page.download_selected();
    ASSERT_TRUE(pump_until([&page]() { return !page.busy(); }, 20000));
    EXPECT_FALSE(finished_error.isEmpty());
    EXPECT_EQ(page.status_text(0), QStringLiteral("Failed"));
    EXPECT_FALSE(page.message().isEmpty());
    EXPECT_TRUE(page.download_button()->isEnabled()) << "the user can try again";
}

TEST_F(ModelManagerPageTest, UnpinnedModelCannotBeDownloaded) {
    const auto manager = make_manager(/*pinned=*/false);
    ModelManagerPage page(manager);
    page.select_row(0);
    EXPECT_FALSE(page.download_button()->isEnabled());
    EXPECT_FALSE(page.download_button()->toolTip().isEmpty());
    page.download_selected();
    EXPECT_FALSE(page.busy());
    EXPECT_TRUE(page.verify_button()->isEnabled());
}

TEST_F(ModelManagerPageTest, BundledIndexListsEveryModel) {
    ml::ModelManagerOptions options;
    options.model_dir = path("bundled_models");
    options.licence_dir = path("bundled_licence");
    ModelManagerPage page(std::make_shared<ml::ModelManager>(options));
    EXPECT_EQ(page.row_count(), static_cast<int>(ml::bundled_model_index().size()));
    EXPECT_GE(page.row_count(), 1);
    EXPECT_NE(page.row_of(QStringLiteral("u2net")), -1);
}

}  // namespace
