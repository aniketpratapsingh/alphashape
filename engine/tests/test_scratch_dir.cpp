// Per-job scratch directories and the stale-scratch sweep.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>

#include <gtest/gtest.h>

#include "base/io/scratch_dir.hpp"
#include "base/platform/env.hpp"
#include "base/platform/process.hpp"
#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "common/core/document.hpp"
#include "common/io/project_io.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

/// A unique directory under the system temp dir, removed on teardown. The pid
/// and a per-process counter keep ctest -jN processes from colliding.
class ScratchTest : public ::testing::Test {
protected:
    void SetUp() override {
        const fs::path base =
            fs::temp_directory_path() /
            ("alphashape_scratch_" + std::to_string(platform::process_id()) + "_" +
             std::to_string(::testing::UnitTest::GetInstance()->random_seed()) + "_" +
             std::to_string(counter_++));
        dir_ = base;
        std::error_code ec;
        fs::remove_all(dir_, ec);
        fs::create_directories(dir_, ec);
        ASSERT_FALSE(ec) << ec.message();
    }
    void TearDown() override {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }

    fs::path path(const std::string& name) const { return dir_ / name; }

    static int counter_;
    fs::path dir_;
};

int ScratchTest::counter_ = 0;

/// Set a directory's last-write time to `age` before now.
void age_directory(const fs::path& dir, std::chrono::seconds age) {
    std::error_code ec;
    fs::last_write_time(dir, fs::file_time_type::clock::now() - age, ec);
    ASSERT_FALSE(ec) << ec.message();
}

TEST_F(ScratchTest, CreatesAndRemoves) {
    fs::path root;
    {
        ScratchDir scratch(fs::path(), "creates");
        root = scratch.path();
        EXPECT_TRUE(fs::is_directory(root));
        EXPECT_TRUE(fs::exists(root / "pid"));
        // The pid file names this process.
        std::ifstream in(root / "pid");
        long long pid = 0;
        in >> pid;
        EXPECT_EQ(pid, platform::process_id());
    }
    EXPECT_FALSE(fs::exists(root));
}

TEST_F(ScratchTest, SameJobIdGetsItsOwnTree) {
    // Two live trees under one job id (two out-of-core products in one process)
    // must be distinct directories, and destroying one must leave the other.
    fs::path first_root;
    fs::path second_root;
    {
        ScratchDir first(fs::path(), "twins");
        first_root = first.path();
        std::ofstream(first.file("tile.bin")) << "first";
        {
            ScratchDir second(fs::path(), "twins");
            second_root = second.path();
            EXPECT_NE(first_root, second_root);
            EXPECT_TRUE(fs::is_directory(second_root));
            EXPECT_FALSE(fs::exists(second_root / "tile.bin"));
        }
        EXPECT_FALSE(fs::exists(second_root));
        EXPECT_TRUE(fs::exists(first_root / "tile.bin")) << "the first tree must survive";
    }
    EXPECT_FALSE(fs::exists(first_root));
}

TEST_F(ScratchTest, RejectsPathEscape) {
    ScratchDir scratch(fs::path(), "escape");
    EXPECT_THROW((void)scratch.file("../x"), ValueError);
    EXPECT_THROW((void)scratch.file("/abs"), ValueError);
    EXPECT_THROW((void)scratch.file("a/../../b"), ValueError);
    EXPECT_THROW((void)scratch.file(""), ValueError);
    // A safe nested name is accepted and its parent created.
    const fs::path ok = scratch.file("a/b/c.bin");
    EXPECT_TRUE(fs::is_directory(ok.parent_path()));
}

TEST_F(ScratchTest, KeepLeavesDirectory) {
    fs::path root;
    {
        ScratchDir scratch(fs::path(), "keep");
        root = scratch.path();
        scratch.keep();
    }
    EXPECT_TRUE(fs::is_directory(root));
}

TEST_F(ScratchTest, CollectRemovesOldFiles) {
    ScratchDir scratch(fs::path(), "collect");
    const fs::path old_file = scratch.file("old.bin");
    const fs::path new_file = scratch.file("new.bin");
    {
        std::ofstream(old_file) << "old";
        std::ofstream(new_file) << "new";
    }
    std::error_code ec;
    fs::last_write_time(old_file, fs::file_time_type::clock::now() - std::chrono::hours(2), ec);
    ASSERT_FALSE(ec) << ec.message();

    scratch.collect(std::chrono::hours(1));
    EXPECT_FALSE(fs::exists(old_file));
    EXPECT_TRUE(fs::exists(new_file));
}

TEST_F(ScratchTest, PurgeRemovesOnlyStale) {
    const fs::path parent = path("scratch");
    std::error_code ec;
    fs::create_directories(parent, ec);
    ASSERT_FALSE(ec) << ec.message();

    // Fresh directory: kept regardless of pid.
    const fs::path fresh = parent / "fresh";
    fs::create_directories(fresh, ec);
    std::ofstream(fresh / "pid") << platform::process_id() << '\n';

    // Old directory whose pid is this (live) process: kept.
    const fs::path live = parent / "live";
    fs::create_directories(live, ec);
    std::ofstream(live / "pid") << platform::process_id() << '\n';
    age_directory(live, std::chrono::hours(48));

    // Old directory whose pid is very unlikely to exist: removed.
    const fs::path dead = parent / "dead";
    fs::create_directories(dead, ec);
    const long long dead_pid = 2147483646LL;  // near pid_t max, almost never live
    std::ofstream(dead / "pid") << dead_pid << '\n';
    age_directory(dead, std::chrono::hours(48));

    // Old directory with no pid file: removed.
    const fs::path no_pid = parent / "no_pid";
    fs::create_directories(no_pid, ec);
    age_directory(no_pid, std::chrono::hours(48));

    const std::size_t removed = purge_stale_scratch(parent);
    EXPECT_TRUE(fs::exists(fresh));
    EXPECT_TRUE(fs::exists(live));
    if (!platform::process_is_alive(dead_pid)) {
        EXPECT_FALSE(fs::exists(dead));
        EXPECT_FALSE(fs::exists(no_pid));
        EXPECT_EQ(removed, 2u);
    }
}

TEST_F(ScratchTest, SoftLimitWarnsOnce) {
    ScratchDir scratch(fs::path(), "limit");
    scratch.set_soft_limit(100);
    scratch.note_bytes(60);
    EXPECT_EQ(scratch.bytes_written(), 60u);
    scratch.note_bytes(60);  // crosses 100: one warning
    scratch.note_bytes(60);  // stays quiet
    EXPECT_EQ(scratch.bytes_written(), 180u);
}

TEST_F(ScratchTest, PurgeThousandDirs) {
    const fs::path parent = path("many");
    std::error_code ec;
    fs::create_directories(parent, ec);
    ASSERT_FALSE(ec) << ec.message();
    const fs::file_time_type old = fs::file_time_type::clock::now() - std::chrono::hours(48);
    for (int i = 0; i < 1000; ++i) {
        const fs::path child = parent / ("d" + std::to_string(i));
        fs::create_directories(child, ec);
        std::ofstream(child / "pid") << 2147483646LL << '\n';
        fs::last_write_time(child, old, ec);
    }
    const auto start = std::chrono::steady_clock::now();
    const std::size_t removed = purge_stale_scratch(parent);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count();
    std::printf("purge 1000 dirs: %lld ms\n", static_cast<long long>(ms));
    EXPECT_EQ(removed, 1000u);
#if !defined(ALPHASHAPE_SANITIZED_BUILD)
    EXPECT_LE(ms, 2000);
#endif
}

TEST_F(ScratchTest, ProjectSaveCreatesNoScratch) {
    const fs::path project = path("tiny.psx");
    {
        Document document;
        ProjectIO::save(document, platform::path_to_utf8(project));
    }
    const fs::path files = path("tiny.files");
    ASSERT_TRUE(fs::is_directory(files));
    EXPECT_FALSE(fs::exists(files / "scratch"));

    // Opening it again must not create one either.
    (void)ProjectIO::load(platform::path_to_utf8(project));
    EXPECT_FALSE(fs::exists(files / "scratch"));
}

}  // namespace
}  // namespace alphashape
