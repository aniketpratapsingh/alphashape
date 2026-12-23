// Tiled PatchMatch, downscale-on-decode and the automatic depth-map storage
// choice in BuildDepthMaps.
//
// What is pinned here:
//   * a tiled search finds the same surface as the whole-map search, to within
//     the search's own noise (numbers printed as [depthtiles] lines);
//   * the storage choice: small projects stay in memory, a set that would take
//     too large a share of the memory limit goes to an on-disk store, and the
//     store holds exactly what the in-memory run produces for the same tiles;
//   * a 20 megapixel reference is searched with bounded memory;
//   * an interrupted run keeps its finished maps in the store and resumes;
//   * BuildModel's TV-L1 fusion materialises a stored set under a memory
//     reservation, and refuses clearly when the reservation cannot be made.

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

#include "aerial_fixture.hpp"
#include "dense_fixture.hpp"

#include "base/platform/memory.hpp"
#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "base/utils/rss_sampler.hpp"
#include "common/algorithm/stereo/build_depth_maps_task.hpp"
#include "common/algorithm/stereo/depth_map_reader.hpp"
#include "common/core/chunk.hpp"
#include "common/core/depth_map_store.hpp"
#include "common/core/document.hpp"
#include "common/core/memory_budget.hpp"
#include "common/io/camera_image.hpp"
#include "common/tasks/registry.hpp"
#include "gpu/gpu.hpp"
#include "image/image.hpp"
#include "image/io/image_io.hpp"
#include "image/operators/downsample.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;
using dense_fixture::aligned_document;
using dense_fixture::seq_files;

constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;

struct TempDir {
    fs::path path;
    explicit TempDir(const std::string& tag) {
        path = fs::temp_directory_path() /
               (tag + "_" + std::to_string(reinterpret_cast<std::uintptr_t>(this)));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

/// Restores the process-wide memory limit when a test that lowers it ends.
struct GlobalLimitGuard {
    explicit GlobalLimitGuard(std::uint64_t bytes) { core::MemoryBudget::set_global_limit(bytes); }
    ~GlobalLimitGuard() { core::MemoryBudget::set_global_limit(core::default_limit_bytes()); }
};

/// Collects every Info log line while it lives and restores the log sink after.
struct LogCapture {
    LogLevel previous_level;
    std::string text;
    LogCapture() : previous_level(Log::level()) {
        Log::set_level(LogLevel::Info);
        Log::set_sink([this](LogLevel, const std::string& message) {
            text += message;
            text += '\n';
        });
    }
    ~LogCapture() {
        Log::set_sink({});
        Log::set_level(previous_level);
    }
    LogCapture(const LogCapture&) = delete;
    LogCapture& operator=(const LogCapture&) = delete;
};

struct DepthRun {
    int downscale = 1;
    std::string filter_mode = "mild";
    std::string storage = "memory";
    std::int64_t tile_size = -1;  // -1 leaves the parameter at its default
    bool reuse = true;
};

Params depth_params(const DepthRun& run) {
    Params params = make_params(builtin_registry().require("BuildDepthMaps"));
    params.set("downscale", ParamValue{static_cast<std::int64_t>(run.downscale)});
    params.set("filter_mode", ParamValue{run.filter_mode});
    params.set("depth_storage", ParamValue{run.storage});
    params.set("reuse_depth", ParamValue{run.reuse});
    if (run.tile_size >= 0) {
        params.set("tile_size", ParamValue{run.tile_size});
    }
    return params;
}

void run_depth(Document& document, const DepthRun& run) {
    Params params = depth_params(run);
    run_task(builtin_registry(), document, "BuildDepthMaps", params);
}

/// Every map of the chunk's active set, in camera order, whichever storage holds
/// it.
std::vector<DepthMap> read_all_maps(const Chunk& chunk) {
    const std::unique_ptr<DepthMapReader> reader = DepthMapReader::for_chunk(chunk);
    std::vector<DepthMap> maps;
    for (const DepthMapInfo& info : reader->maps()) {
        maps.push_back(reader->read_map(info.camera_id));
    }
    std::sort(maps.begin(), maps.end(),
              [](const DepthMap& a, const DepthMap& b) { return a.camera_id < b.camera_id; });
    return maps;
}

/// A lattice of terrain points observed by every camera that sees them: what
/// BuildDepthMaps needs to accept a chunk and to derive each camera's depth range
/// and neighbourhood. The images are never matched, so the points only need to be
/// plausible.
void add_plane_tie_points(Chunk& chunk, int width, int height, double focal, double x0, double x1,
                          double y0, double y1, double step,
                          const std::function<double(double, double)>& height_of) {
    std::vector<Track>& tracks = chunk.tie_points().tracks;
    tracks.clear();
    for (double x = x0; x <= x1 + 1e-6; x += step) {
        for (double y = y0; y <= y1 + 1e-6; y += step) {
            const Eigen::Vector3d world(x, y, height_of(x, y));
            Track track;
            for (const Camera& camera : chunk.cameras()) {
                const Eigen::Vector3d cam =
                    camera.pose.block<3, 3>(0, 0) * world + camera.pose.block<3, 1>(0, 3);
                if (!(cam.z() > 1.0)) {
                    continue;
                }
                const double u = width / 2.0 + focal * cam.x() / cam.z();
                const double v = height / 2.0 + focal * cam.y() / cam.z();
                if (u < 0.0 || v < 0.0 || u >= width || v >= height) {
                    continue;
                }
                Observation observation;
                observation.camera_id = camera.id;
                observation.keypoint_index = 0;
                track.observations.push_back(observation);
            }
            if (track.observations.size() < 2) {
                continue;
            }
            std::sort(track.observations.begin(), track.observations.end(),
                      [](const Observation& a, const Observation& b) {
                          return a.camera_id < b.camera_id;
                      });
            track.point = world;
            tracks.push_back(std::move(track));
        }
    }
}

Document aerial_document() {
    Document document = aerial_fixture::make_truth_chunk_document();
    Chunk& chunk = *document.active_chunk();
    add_plane_tie_points(chunk, aerial_fixture::kImageWidth, aerial_fixture::kImageHeight,
                         aerial_fixture::kFocal, -55.0, 55.0, -40.0, 40.0, 5.0,
                         [](double x, double y) { return aerial_fixture::truth_height(x, y); });
    // The roof and the ramp crest, so both are inside every camera's depth range.
    std::vector<Track> terrain = chunk.tie_points().tracks;
    add_plane_tie_points(chunk, aerial_fixture::kImageWidth, aerial_fixture::kImageHeight,
                         aerial_fixture::kFocal, -19.0, -5.0, 6.0, 16.0, 2.0,
                         [](double, double) { return aerial_fixture::kBuildTop; });
    std::vector<Track> roof = chunk.tie_points().tracks;
    add_plane_tie_points(chunk, aerial_fixture::kImageWidth, aerial_fixture::kImageHeight,
                         aerial_fixture::kFocal, 1.0, 19.0, 16.0, 29.0, 2.0,
                         [](double x, double y) { return aerial_fixture::truth_height(x, y); });
    std::vector<Track> ramp = chunk.tie_points().tracks;
    terrain.insert(terrain.end(), roof.begin(), roof.end());
    terrain.insert(terrain.end(), ramp.begin(), ramp.end());
    chunk.tie_points().tracks = std::move(terrain);
    return document;
}

// -- DepthTiles.ReducedDecodeIsBitIdentical ----------------------------------

TEST(DepthTiles, ReducedDecodeIsBitIdentical) {
    Document document = dense_fixture::make_document(seq_files(2));
    const Chunk& chunk = *document.active_chunk();
    ASSERT_EQ(chunk.cameras().size(), 2U);
    for (const Camera& camera : chunk.cameras()) {
        for (const int factor : {1, 2, 4}) {
            const FloatImage reduced =
                load_camera_luminance_downscaled(document, chunk, camera, factor);
            const FloatImage reference =
                downsample_box(load_camera_image(document, chunk, camera).to_luminance(), factor);
            ASSERT_EQ(reduced.width(), reference.width()) << "factor " << factor;
            ASSERT_EQ(reduced.height(), reference.height()) << "factor " << factor;
            EXPECT_EQ(reduced.pixels(), reference.pixels())
                << "camera " << camera.id << " factor " << factor;
        }
    }
}

// -- DepthTiles.MatchesWhole -------------------------------------------------

TEST(DepthTiles, MatchesWhole) {
    Document whole = aerial_document();
    Document tiled = aerial_document();

    DepthRun untiled_run;
    untiled_run.filter_mode = "disabled";
    untiled_run.tile_size = 0;
    double whole_seconds = 0.0;
    {
        // A whole-map search runs on the GPU when there is one, a tiled search on
        // the CPU; the two differ in float arithmetic, which is not what this test
        // measures. Compare like with like.
        struct GpuOff {
            bool was = gpu::enabled();
            GpuOff() { gpu::set_enabled(false); }
            ~GpuOff() { gpu::set_enabled(was); }
        } gpu_off;
        const auto started = std::chrono::steady_clock::now();
        run_depth(whole, untiled_run);
        whole_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    }

    DepthRun tiled_run = untiled_run;
    tiled_run.tile_size = 128;
    reset_depth_map_tile_count();
    const auto tiled_started = std::chrono::steady_clock::now();
    run_depth(tiled, tiled_run);
    const double tiled_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - tiled_started).count();
    EXPECT_GT(depth_map_tile_count(), 12U) << "the tiled run must have searched several tiles per map";

    const std::vector<DepthMap> a = read_all_maps(*whole.active_chunk());
    const std::vector<DepthMap> b = read_all_maps(*tiled.active_chunk());
    ASSERT_EQ(a.size(), b.size());
    ASSERT_FALSE(a.empty());
    std::cout << "[depthtiles] whole_seconds=" << whole_seconds
              << " tiled_seconds=" << tiled_seconds
              << " tiled_over_whole="
              << (whole_seconds > 0.0 ? tiled_seconds / whole_seconds : 0.0)
              << " seconds_per_camera_whole="
              << whole_seconds / static_cast<double>(a.size())
              << " seconds_per_camera_tiled="
              << tiled_seconds / static_cast<double>(a.size()) << std::endl;

    std::size_t pixels = 0;
    std::size_t joint = 0;
    std::size_t close = 0;
    std::size_t coverage_differs = 0;
    std::size_t over_two_percent = 0;
    double max_rel = 0.0;
    for (std::size_t m = 0; m < a.size(); ++m) {
        ASSERT_EQ(a[m].camera_id, b[m].camera_id);
        ASSERT_EQ(a[m].depths.size(), b[m].depths.size());
        for (std::size_t p = 0; p < a[m].depths.size(); ++p) {
            ++pixels;
            const float da = a[m].depths[p];
            const float db = b[m].depths[p];
            const bool va = da > 0.0F;
            const bool vb = db > 0.0F;
            if (va != vb) {
                ++coverage_differs;
            }
            if (va && vb) {
                ++joint;
                const double rel = std::abs(static_cast<double>(da) - static_cast<double>(db)) /
                                   static_cast<double>(da);
                max_rel = std::max(max_rel, rel);
                if (rel > 0.02) {
                    ++over_two_percent;
                }
                if (rel <= 1e-3) {
                    ++close;
                }
            }
        }
    }
    ASSERT_GT(joint, pixels / 4) << "too little of the scene was matched to compare";
    const double close_fraction = static_cast<double>(close) / static_cast<double>(joint);
    const double coverage_fraction =
        static_cast<double>(coverage_differs) / static_cast<double>(pixels);
    std::cout << "[depthtiles] pixels=" << pixels << " jointly_valid=" << joint
              << " within_1e-3=" << close_fraction << " max_rel=" << max_rel
              << " over_2pct=" << over_two_percent << " coverage_differs=" << coverage_fraction
              << std::endl;
    EXPECT_GE(close_fraction, 0.999);
    EXPECT_LE(max_rel, 0.02);
    EXPECT_LE(coverage_fraction, 0.001);
}

// -- DepthTiles.PrefilterTilePruning -----------------------------------------

TEST(DepthTiles, PrefilterTilePruning) {
    Document plain = aerial_document();
    Document pruned = aerial_document();

    // Both runs search 240 x 180 maps in 64-pixel tiles (12 per map), unfiltered so the maps are the
    // raw search; they differ only in spatial_prefilter. The fixture has fewer cameras
    // than the default candidate pool, so both choose the same camera-level neighbours
    // and the on run differs from the off run only by per-tile neighbour pruning.
    DepthRun run;
    run.filter_mode = "disabled";
    run.downscale = 2;
    run.tile_size = 64;

    reset_depth_map_tile_count();
    reset_depth_map_tile_neighbour_counts();
    run_depth(plain, run);
    const std::uint64_t plain_tiles = depth_map_tile_count();
    EXPECT_GE(plain_tiles, 4U);
    const TileNeighbourCounts off_counts = depth_map_tile_neighbour_counts();
    EXPECT_EQ(off_counts.searched, 0U) << "prefilter off: no per-tile pruning";
    EXPECT_EQ(off_counts.pruned, 0U);

    Params params = depth_params(run);
    params.set("spatial_prefilter", ParamValue{std::string("on")});
    reset_depth_map_tile_count();
    reset_depth_map_tile_neighbour_counts();
    run_task(builtin_registry(), pruned, "BuildDepthMaps", params);
    const TileNeighbourCounts counts = depth_map_tile_neighbour_counts();
    EXPECT_EQ(depth_map_tile_count(), plain_tiles);
    std::cout << "[tile-pruning] tiles=" << plain_tiles << " neighbours_searched=" << counts.searched
              << " neighbours_pruned=" << counts.pruned << std::endl;
    // Every neighbour is either searched on a tile or pruned from it, and a pruned
    // neighbour is not searched there.
    EXPECT_GT(counts.pruned, 0U) << "no tile dropped any neighbour";
    EXPECT_GT(counts.searched, 0U);

    const std::vector<DepthMap> a = read_all_maps(*plain.active_chunk());
    const std::vector<DepthMap> b = read_all_maps(*pruned.active_chunk());
    ASSERT_EQ(a.size(), b.size());
    ASSERT_FALSE(a.empty());
    std::size_t joint = 0;
    std::size_t same = 0;
    for (std::size_t m = 0; m < a.size(); ++m) {
        ASSERT_EQ(a[m].camera_id, b[m].camera_id);
        ASSERT_EQ(a[m].depths.size(), b[m].depths.size());
        for (std::size_t p = 0; p < a[m].depths.size(); ++p) {
            if (a[m].depths[p] > 0.0F && b[m].depths[p] > 0.0F) {
                ++joint;
                const double rel = std::abs(static_cast<double>(a[m].depths[p]) -
                                            static_cast<double>(b[m].depths[p])) /
                                   static_cast<double>(a[m].depths[p]);
                if (rel <= 1e-3) {
                    ++same;
                }
            }
        }
    }
    ASSERT_GT(joint, 0U);
    const double fraction = static_cast<double>(same) / static_cast<double>(joint);
    std::cout << "[tile-pruning] jointly_valid=" << joint << " within_1e-3=" << fraction
              << std::endl;
    EXPECT_GE(fraction, 0.99);
}

// -- DepthTiles.Auto* --------------------------------------------------------

constexpr int kSmallDownscale = 4;  // 480x360 photos -> 120x90 maps

TEST(DepthTiles, AutoChoosesMemoryWhenSmall) {
    Document document = aligned_document(seq_files(4));
    reset_depth_map_tile_count();
    DepthRun run;
    run.downscale = kSmallDownscale;
    run.storage = "auto";
    run_depth(document, run);
    const Chunk& chunk = *document.active_chunk();
    EXPECT_EQ(chunk.depth_map_store(), nullptr) << "a small set must stay in memory";
    EXPECT_FALSE(chunk.depth_maps().empty());
    EXPECT_EQ(depth_map_tile_count(), 0U) << "a default run searches whole maps";
}

TEST(DepthTiles, AutoChoosesDiskOverBudget) {
    Document document = aligned_document(seq_files(4));
    Document reference = aligned_document(seq_files(4));

    DepthRun memory_run;
    memory_run.downscale = kSmallDownscale;
    memory_run.storage = "memory";
    memory_run.tile_size = 64;
    reset_depth_map_tile_count();
    run_depth(reference, memory_run);
    const std::uint64_t memory_tiles = depth_map_tile_count();
    EXPECT_GT(memory_tiles, 0U);
    EXPECT_EQ(reference.active_chunk()->depth_map_store(), nullptr);

    {
        // A limit the set's estimate (21 bytes per pixel) exceeds a quarter of.
        const GlobalLimitGuard guard(1 * kMiB);
        DepthRun auto_run;
        auto_run.downscale = kSmallDownscale;
        auto_run.storage = "auto";
        auto_run.tile_size = 64;
        reset_depth_map_tile_count();
        run_depth(document, auto_run);
        EXPECT_EQ(depth_map_tile_count(), memory_tiles);
    }
    const Chunk& chunk = *document.active_chunk();
    ASSERT_NE(chunk.depth_map_store(), nullptr) << "a set over the budget must go to disk";
    EXPECT_TRUE(chunk.depth_maps().empty());

    // The disk result is exactly the memory result for the same tiles.
    const std::vector<DepthMap> disk = read_all_maps(chunk);
    const std::vector<DepthMap> memory = read_all_maps(*reference.active_chunk());
    ASSERT_EQ(disk.size(), memory.size());
    ASSERT_FALSE(disk.empty());
    for (std::size_t m = 0; m < disk.size(); ++m) {
        EXPECT_EQ(disk[m].camera_id, memory[m].camera_id);
        EXPECT_EQ(disk[m].width, memory[m].width);
        EXPECT_EQ(disk[m].height, memory[m].height);
        EXPECT_EQ(disk[m].depths, memory[m].depths) << "camera " << disk[m].camera_id;
        EXPECT_EQ(disk[m].normals, memory[m].normals) << "camera " << disk[m].camera_id;
        EXPECT_EQ(disk[m].confidence, memory[m].confidence) << "camera " << disk[m].camera_id;
        EXPECT_EQ(disk[m].alignment_fingerprint, memory[m].alignment_fingerprint);
        EXPECT_EQ(disk[m].filter_mode, memory[m].filter_mode);
    }
}

TEST(DepthTiles, DiskWholeSearchMatchesMemory) {
    Document memory_document = aligned_document(seq_files(4));
    Document disk_document = aligned_document(seq_files(4));

    // A limit large enough that each small map's whole-map working set fits:
    // the disk path must search whole maps and still store them on disk.
    const GlobalLimitGuard guard(4096ULL * kMiB);
    struct GpuOff {
        bool was = gpu::enabled();
        GpuOff() { gpu::set_enabled(false); }
        ~GpuOff() { gpu::set_enabled(was); }
    } gpu_off;

    DepthRun memory_run;
    memory_run.downscale = kSmallDownscale;
    memory_run.storage = "memory";
    memory_run.reuse = false;
    reset_depth_map_tile_count();
    run_depth(memory_document, memory_run);
    EXPECT_EQ(depth_map_tile_count(), 0U) << "the memory run must search whole maps";

    DepthRun disk_run = memory_run;
    disk_run.storage = "disk";
    LogCapture capture;
    reset_depth_map_tile_count();
    run_depth(disk_document, disk_run);
    EXPECT_EQ(depth_map_tile_count(), 0U)
        << "a map whose whole-map working set fits must not be searched in tiles on disk";
    EXPECT_NE(capture.text.find("BuildDepthMaps: searched "), std::string::npos) << capture.text;
    EXPECT_NE(capture.text.find(" 0 tiled"), std::string::npos) << capture.text;

    const Chunk& disk_chunk = *disk_document.active_chunk();
    ASSERT_NE(disk_chunk.depth_map_store(), nullptr) << "the set must still live on disk";
    EXPECT_TRUE(disk_chunk.depth_maps().empty());

    const std::vector<DepthMap> disk = read_all_maps(disk_chunk);
    const std::vector<DepthMap> memory = read_all_maps(*memory_document.active_chunk());
    ASSERT_EQ(disk.size(), memory.size());
    ASSERT_FALSE(disk.empty());
    for (std::size_t m = 0; m < disk.size(); ++m) {
        EXPECT_EQ(disk[m].camera_id, memory[m].camera_id);
        EXPECT_EQ(disk[m].width, memory[m].width);
        EXPECT_EQ(disk[m].height, memory[m].height);
        EXPECT_EQ(disk[m].depths, memory[m].depths) << "camera " << disk[m].camera_id;
        EXPECT_EQ(disk[m].normals, memory[m].normals) << "camera " << disk[m].camera_id;
        EXPECT_EQ(disk[m].confidence, memory[m].confidence) << "camera " << disk[m].camera_id;
        EXPECT_EQ(disk[m].alignment_fingerprint, memory[m].alignment_fingerprint);
        EXPECT_EQ(disk[m].filter_mode, memory[m].filter_mode);
    }
}

TEST(DepthTiles, ForcedDiskAndMemoryAreHonoured) {
    Document document = aligned_document(seq_files(4));
    DepthRun run;
    run.downscale = kSmallDownscale;
    run.storage = "disk";
    run_depth(document, run);
    EXPECT_NE(document.active_chunk()->depth_map_store(), nullptr);

    // A later in-memory run replaces the store rather than being shadowed by it.
    run.storage = "memory";
    run.reuse = false;
    run_depth(document, run);
    EXPECT_EQ(document.active_chunk()->depth_map_store(), nullptr);
    EXPECT_FALSE(document.active_chunk()->depth_maps().empty());
}

// -- DepthTiles.ResumeOnStore ------------------------------------------------

TEST(DepthTiles, ResumeOnStore) {
    Document document = aligned_document(seq_files(4));
    Chunk& chunk = *document.active_chunk();

    DepthRun run;
    run.downscale = kSmallDownscale;
    run.storage = "disk";
    run.tile_size = 64;
    Params params = depth_params(run);

    struct Cancel {
        bool flag = false;
    } cancel;
    Progress progress;
    progress.report = [&cancel](const std::string& stage, double fraction) {
        if (stage == "buildDepthMaps" && fraction >= 0.5) {
            cancel.flag = true;
        }
    };
    progress.cancelled = [&cancel]() { return cancel.flag; };

    reset_depth_map_search_count();
    EXPECT_THROW(run_task(builtin_registry(), document, "BuildDepthMaps", params, progress),
                 CancelledError);
    const std::uint64_t first_searches = depth_map_search_count();
    ASSERT_NE(chunk.depth_map_store(), nullptr) << "a cancel must keep the maps on disk";
    std::size_t kept = 0;
    for (const DepthMapInfo& info : chunk.depth_map_store()->maps()) {
        kept += chunk.depth_map_store()->is_complete(info.camera_id) ? 1U : 0U;
        EXPECT_EQ(info.filter_mode, -1) << "nothing was filtered yet";
    }
    ASSERT_GT(kept, 0U);
    ASSERT_LE(kept, first_searches);

    reset_depth_map_search_count();
    run_depth(document, run);
    const std::uint64_t second_searches = depth_map_search_count();
    const std::shared_ptr<const DepthMapStore> store = chunk.depth_map_store();
    ASSERT_NE(store, nullptr);
    const std::size_t total = store->maps().size();
    EXPECT_EQ(second_searches + kept, total)
        << "the re-run must search only the cameras the cancelled run did not finish";
    for (const DepthMapInfo& info : store->maps()) {
        EXPECT_TRUE(store->is_complete(info.camera_id)) << "camera " << info.camera_id;
        EXPECT_GE(info.filter_mode, 0) << "camera " << info.camera_id << " was never filtered";
    }
}

// -- BuildModel on a stored set ----------------------------------------------

Params fusion_params() {
    Params params = make_params(builtin_registry().require("BuildModel"));
    params.set("source_data", ParamValue{std::string{"depth_maps"}});
    params.set("surface_type", ParamValue{std::string{"arbitrary"}});
    params.set("interpolation", ParamValue{std::string{"disabled"}});
    params.set("vertex_colors", ParamValue{false});
    params.set("vertex_confidence", ParamValue{false});
    params.set("volume_resolution", ParamValue{std::int64_t{32}});
    // These tests exercise the in-memory fusion's materialisation of a stored
    // set; the brick-streamed path (out_of_core "auto" would pick it under the
    // tiny limit below) is covered by test_octree_meshing.cpp.
    params.set("out_of_core", ParamValue{std::string{"off"}});
    return params;
}

Document stored_set_document() {
    Document document = aligned_document(seq_files(4));
    DepthRun run;
    run.downscale = kSmallDownscale;
    run.storage = "disk";
    run_depth(document, run);
    return document;
}

TEST(DepthTiles, BuildModelMaterialisesAStoredSet) {
    Document document = stored_set_document();
    ASSERT_NE(document.active_chunk()->depth_map_store(), nullptr);
    Params params = fusion_params();
    EXPECT_NO_THROW(run_task(builtin_registry(), document, "BuildModel", params));
    EXPECT_FALSE(document.active_chunk()->model().faces.empty());
    EXPECT_NE(document.active_chunk()->depth_map_store(), nullptr)
        << "fusion reads the set into memory without disturbing the store";
}

TEST(DepthTiles, BuildModelRefusesWhenTheReservationFails) {
    Document document = stored_set_document();
    ASSERT_NE(document.active_chunk()->depth_map_store(), nullptr);
    Params params = fusion_params();
    // Four 120x90 maps are about 0.9 MB; a quarter-megabyte limit cannot hold them.
    const GlobalLimitGuard guard(256 * 1024ULL);
    try {
        run_task(builtin_registry(), document, "BuildModel", params);
        FAIL() << "a stored set larger than the memory limit must be refused";
    } catch (const core::BudgetError& e) {
        const std::string message = e.what();
        EXPECT_NE(message.find("depth maps in memory"), std::string::npos) << message;
        EXPECT_NE(message.find("MiB"), std::string::npos) << message;
        EXPECT_NE(message.find("depth_storage"), std::string::npos) << message;
    }
}

// -- DepthTiles.TwentyMegapixelBounded ---------------------------------------

constexpr int kBigWidth = 5000;
constexpr int kBigHeight = 4000;
constexpr double kBigFocal = 5000.0;
constexpr double kBigAltitude = 100.0;
constexpr int kBigCameras = 2;
constexpr int kBigShiftPx = 1000;  // per camera, a multiple of 8 so every pyramid level aligns

/// The texture of the ground in ground-pixel coordinates: noise inside a square
/// patch, flat elsewhere. A flat window is skipped by the search, which keeps
/// the test's run time to the patch while every array is still 20 megapixels.
std::uint8_t ground_texture(int gx, int gy) {
    constexpr int kPatchX = 2300;
    constexpr int kPatchY = 1700;
    constexpr int kPatch = 640;
    if (gx < kPatchX || gx >= kPatchX + kPatch || gy < kPatchY || gy >= kPatchY + kPatch) {
        return 128;
    }
    constexpr std::uint64_t kMixX = 0x9E3779B97F4A7C15ULL;
    constexpr std::uint64_t kMixY = 0xC2B2AE3D27D4EB4FULL;
    constexpr std::uint64_t kMixH = 0xBF58476D1CE4E5B9ULL;
    const std::uint64_t x = static_cast<std::uint64_t>(gx);
    const std::uint64_t y = static_cast<std::uint64_t>(gy);
    std::uint64_t h = (x * kMixX) ^ ((y + 0x1234567U) * kMixY);
    h ^= h >> 29U;
    h *= kMixH;
    h ^= h >> 32U;
    return static_cast<std::uint8_t>(32U + (h & 0xBFU) % 192U);
}

TEST(DepthTiles, TwentyMegapixelBounded) {
    TempDir dir("depth_tiles_20mp");
    std::vector<std::string> files;
    for (int i = 0; i < kBigCameras; ++i) {
        Image image(kBigWidth, kBigHeight, 1);
        for (int y = 0; y < kBigHeight; ++y) {
            for (int x = 0; x < kBigWidth; ++x) {
                image.at(x, y) = ground_texture(x + i * kBigShiftPx, y);
            }
        }
        files.push_back((dir.path / ("big_" + std::to_string(i) + ".png")).string());
        write_png(files.back(), image);
    }

    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    {
        Params add = make_params(builtin_registry().require("AddPhotos"));
        add.set("filenames", ParamValue{files});
        run_task(builtin_registry(), document, "AddPhotos", add);
    }
    ASSERT_EQ(chunk.cameras().size(), static_cast<std::size_t>(kBigCameras));
    // Nadir cameras translating along x over a plane at z = 0: world -> camera is
    // a half turn about x, so a ground point is straight below the camera.
    const double metres_per_pixel = kBigAltitude / kBigFocal;
    for (std::size_t c = 0; c < chunk.cameras().size(); ++c) {
        Camera& camera = chunk.cameras()[c];
        const double centre_x = static_cast<double>(c) * kBigShiftPx * metres_per_pixel;
        Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
        R(1, 1) = -1.0;
        R(2, 2) = -1.0;
        camera.pose = Transform::Identity();
        camera.pose.block<3, 3>(0, 0) = R;
        camera.pose.block<3, 1>(0, 3) = -R * Eigen::Vector3d(centre_x, 0.0, kBigAltitude);
        camera.enabled = true;
    }
    for (Sensor& sensor : chunk.sensors()) {
        sensor.type = CameraType::Frame;
        sensor.width = kBigWidth;
        sensor.height = kBigHeight;
        sensor.calibration =
            Calibration::initial(CameraType::Frame, kBigWidth, kBigHeight, kBigFocal);
    }
    add_plane_tie_points(chunk, kBigWidth, kBigHeight, kBigFocal, -45.0, 65.0, -35.0, 35.0, 5.0,
                         [](double, double) { return 0.0; });
    ASSERT_FALSE(chunk.tie_points().tracks.empty());

    DepthRun run;
    run.downscale = 1;
    run.filter_mode = "disabled";  // the one filter mode that also runs band-wise
    run.storage = "disk";
    run.tile_size = 512;

    reset_depth_map_tile_count();
    const std::uint64_t baseline = platform::current_resident_set_bytes();
    base::RssSampler sampler(std::chrono::milliseconds(10), 65536);
    const auto started = std::chrono::steady_clock::now();
    run_depth(document, run);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    sampler.stop();
    const std::uint64_t growth = sampler.peak() > baseline ? sampler.peak() - baseline : 0;
    const std::size_t cameras = chunk.cameras().size();
    std::cout << "[depthtiles] twenty_mp_rss_growth_mib=" << growth / kMiB
              << " seconds_per_camera=" << seconds / static_cast<double>(cameras)
              << " tiles=" << depth_map_tile_count() << std::endl;
    EXPECT_LE(growth, 512 * kMiB);

    ASSERT_NE(chunk.depth_map_store(), nullptr);
    const DepthMapStore& store = *chunk.depth_map_store();
    ASSERT_EQ(store.maps().size(), cameras);
    EXPECT_EQ(store.maps().front().width, kBigWidth);
    EXPECT_GT(depth_map_tile_count(), 40U * static_cast<std::uint64_t>(kBigCameras) - 1U)
        << "20 MP at tile 512 is 40 tiles a camera";

    // The textured patch must have been matched: read its centre.
    const DepthMapInfo& info = store.maps().front();
    std::size_t valid = 0;
    std::size_t probed = 0;
    for (int y = 1800; y < 2300; y += 10) {
        for (int x = 2400; x < 2900; x += 10) {
            ++probed;
            const float depth = store.depth_at(info.camera_id, x, y);
            if (depth > 0.0F) {
                ++valid;
                EXPECT_NEAR(depth, kBigAltitude, kBigAltitude * 0.05) << x << "," << y;
            }
        }
    }
    std::cout << "[depthtiles] twenty_mp_patch_valid=" << valid << "/" << probed << std::endl;
    EXPECT_GT(valid, probed / 4);
}

}  // namespace
}  // namespace alphashape
