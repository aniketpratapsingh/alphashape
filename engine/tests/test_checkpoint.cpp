// Checkpoint.*: progress files for resumable builds (common/tasks/checkpoint.hpp), the
// persistent scratch tree they live in, and the per-task resume behaviour built on them.

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

#include "base/io/scratch_dir.hpp"
#include "base/platform/temp.hpp"
#include "common/core/chunk.hpp"
#include "common/tasks/checkpoint.hpp"
#include "common/tasks/registry.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

/// A unique directory under the system temp dir, removed when it goes out of scope.
class TempTree {
public:
    TempTree() {
        dir_ = fs::temp_directory_path() /
               ("alphashape_checkpoint_" + std::to_string(platform::process_id()) + "_" +
                std::to_string(counter_++));
        std::error_code ec;
        fs::remove_all(dir_, ec);
        fs::create_directories(dir_, ec);
    }
    ~TempTree() {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }
    TempTree(const TempTree&) = delete;
    TempTree& operator=(const TempTree&) = delete;
    fs::path path(const std::string& name) const { return dir_ / name; }

private:
    static int counter_;
    fs::path dir_;
};

int TempTree::counter_ = 0;

void write_text(const fs::path& file, const std::string& text) {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out << text;
}

}  // namespace

TEST(Checkpoint, KeysChangeWithInputs) {
    const TempTree tree;
    const auto path = [&tree](const std::string& name) { return tree.path(name); };
    const fs::path dir = path("keys");
    const Checkpoint base(dir, "BuildDem", 11U, 22U);
    const std::string key = base.unit_key("tile:3:4");
    EXPECT_EQ(key.size(), 16U);

    // The same identity, inputs and parameters give the same key; any change gives another.
    EXPECT_EQ(key, Checkpoint(path("keys2"), "BuildDem", 11U, 22U).unit_key("tile:3:4"));
    EXPECT_NE(key, base.unit_key("tile:4:3"));
    EXPECT_NE(key, Checkpoint(path("keys3"), "BuildDem", 12U, 22U).unit_key("tile:3:4"));
    EXPECT_NE(key, Checkpoint(path("keys4"), "BuildDem", 11U, 23U).unit_key("tile:3:4"));

    // The fingerprints behind the hashes: a parameter value, and a camera pose.
    Params params = make_params(builtin_registry().require("BuildDem"));
    const std::uint64_t before = params_fingerprint(params);
    params.set("resolution", ParamValue{0.5});
    EXPECT_NE(params_fingerprint(params), before);
    Params with_resume = make_params(builtin_registry().require("BuildDem"));
    const std::uint64_t plain = params_fingerprint(with_resume);
    // `resume` itself never changes the fingerprint, so a re-queued job finds its own folder.
    if (with_resume.declares("resume")) {
        with_resume.set("resume", ParamValue{true});
    }
    EXPECT_EQ(params_fingerprint(with_resume), plain);

    Chunk chunk("c");
    Camera camera;
    camera.id = 1;
    camera.enabled = true;
    chunk.cameras().push_back(camera);
    const std::uint64_t inputs = chunk_input_hash(chunk);
    EXPECT_EQ(chunk_input_hash(chunk), inputs);
    chunk.cameras().front().pose(0, 3) = 1.5;
    EXPECT_NE(chunk_input_hash(chunk), inputs);
}

TEST(Checkpoint, CorruptProgressStartsOver) {
    const TempTree tree;
    const auto path = [&tree](const std::string& name) { return tree.path(name); };
    const fs::path dir = path("corrupt");
    std::error_code ec;
    fs::create_directories(dir, ec);
    {
        Checkpoint first(dir, "BuildModel", 1U, 2U);
        first.mark(first.unit_key("histogram"), "ok");
        first.flush();
    }
    // A leftover intermediate file of that run.
    write_text(dir / "leftover.bin", "stale");
    ASSERT_TRUE(fs::exists(dir / "progress.json"));

    // Unparseable file: warning, clean start, the leftover is gone.
    write_text(dir / "progress.json", "{\"version\":1,\"units\":[{\"key\":");
    {
        const Checkpoint again(dir, "BuildModel", 1U, 2U);
        EXPECT_FALSE(again.resumed());
        EXPECT_FALSE(again.rejection().empty());
        EXPECT_EQ(again.unit_count(), 0U);
        EXPECT_FALSE(fs::exists(dir / "leftover.bin"));
    }

    // A well-formed file for other parameters: also a clean start.
    {
        Checkpoint writer(dir, "BuildModel", 1U, 2U);
        writer.mark(writer.unit_key("histogram"));
        writer.flush();
    }
    write_text(dir / "leftover.bin", "stale");
    {
        const Checkpoint other_params(dir, "BuildModel", 99U, 2U);
        EXPECT_FALSE(other_params.resumed());
        EXPECT_EQ(other_params.unit_count(), 0U);
        EXPECT_FALSE(fs::exists(dir / "leftover.bin"));
    }
    {
        Checkpoint writer(dir, "BuildModel", 99U, 2U);
        writer.mark("k");
        writer.flush();
    }
    EXPECT_FALSE(Checkpoint(dir, "BuildModel", 99U, 3U).resumed()) << "other inputs";
    {
        Checkpoint writer(dir, "BuildModel", 99U, 3U);
        writer.mark("k");
        writer.flush();
    }
    EXPECT_FALSE(Checkpoint(dir, "BuildDem", 99U, 3U).resumed()) << "other task";
}

TEST(Checkpoint, RoundTripAndFlushInterval) {
    const TempTree tree;
    const auto path = [&tree](const std::string& name) { return tree.path(name); };
    const fs::path dir = path("round");
    std::vector<std::string> keys;
    {
        Checkpoint writer(dir, "BuildDepthMaps", 5U, 6U);
        const std::size_t after_open = writer.flush_count();
        for (int i = 0; i < 70; ++i) {
            keys.push_back(writer.unit_key("camera:" + std::to_string(i)));
            writer.mark(keys.back(), i == 3 ? std::string("quote\" back\\slash\nline\ttab") : "");
        }
        // 70 marks, a write after every 32nd.
        EXPECT_EQ(writer.flush_count() - after_open, 2U);
        writer.flush();
    }
    Checkpoint reader(dir, "BuildDepthMaps", 5U, 6U);
    ASSERT_TRUE(reader.resumed());
    EXPECT_EQ(reader.unit_count(), 70U);
    for (const std::string& key : keys) {
        EXPECT_TRUE(reader.done(key));
    }
    EXPECT_EQ(reader.output(keys[3]), "quote\" back\\slash\nline\ttab");
    EXPECT_FALSE(reader.done(reader.unit_key("camera:70")));

    reader.forget(keys[0]);
    reader.flush();
    EXPECT_FALSE(Checkpoint(dir, "BuildDepthMaps", 5U, 6U).done(keys[0]));
    EXPECT_EQ(Checkpoint(dir, "BuildDepthMaps", 5U, 6U).unit_count(), 69U);
}

TEST(Checkpoint, FinishRemovesTheFile) {
    const TempTree tree;
    const auto path = [&tree](const std::string& name) { return tree.path(name); };
    const fs::path dir = path("finish");
    {
        Checkpoint cp(dir, "BuildDem", 1U, 1U);
        cp.mark("k");
        cp.flush();
        ASSERT_TRUE(fs::exists(cp.file_path()));
        cp.finish();
        EXPECT_FALSE(fs::exists(cp.file_path()));
    }
    EXPECT_FALSE(fs::exists(dir / "progress.json")) << "the destructor must not rewrite it";
}

TEST(Checkpoint, PersistentScratchSurvivesPurgeWhileResumable) {
    const TempTree tree;
    const auto path = [&tree](const std::string& name) { return tree.path(name); };
    // A resumable tree whose owner is long gone: the sweep keeps it while its progress file
    // is young, and removes it once the file is older than the keep time.
    const fs::path parent = path("parent");
    fs::path root;
    {
        ScratchDir scratch = ScratchDir::adopt(parent / "resume-BuildDem-0001");
        root = scratch.path();
    }
    ASSERT_TRUE(fs::exists(root)) << "an adopted tree outlives its object";
    {
        std::ofstream(root / "pid") << 2147483646LL << '\n';
        Checkpoint cp(root, "BuildDem", 1U, 1U);
        cp.mark("k");
        cp.flush();
    }
    const fs::file_time_type old = fs::file_time_type::clock::now() - std::chrono::hours(48);
    std::error_code ec;
    fs::last_write_time(root, old, ec);
    EXPECT_EQ(purge_stale_scratch(parent), 0U);
    EXPECT_TRUE(fs::exists(root));

    // Past the keep time the tree is stale like any other.
    fs::last_write_time(root / "progress.json", fs::file_time_type::clock::now() -
                                                    std::chrono::hours(24 * 10), ec);
    fs::last_write_time(root, old, ec);
    EXPECT_EQ(purge_stale_scratch(parent), 1U);
    EXPECT_FALSE(fs::exists(root));

    // discard() removes a kept tree at once.
    ScratchDir scratch = ScratchDir::adopt(parent / "discard-me");
    const fs::path discard_root = scratch.path();
    std::ofstream(discard_root / "a.bin") << "x";
    scratch.discard();
    EXPECT_FALSE(fs::exists(discard_root));
}

}  // namespace alphashape
