// Depth-map reuse by content hash and multiple depth-map sets.
//
// BuildDepthMaps stamps every map with a fingerprint over the reference camera,
// its neighbourhood, the image file, the search parameters and the cameras'
// masks, and reuses a map only when the fingerprint still matches. Every run
// writes a depth-map set (or overwrites the active one with `replace_active`)
// carrying its own bookkeeping: revision, camera count, parameter hash and
// creation time. These tests pin both, on the smallest sequence fixture
// (4 photos, working resolution 60x45).

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <set>
#include <string>
#include <system_error>
#include <vector>

#include "dense_fixture.hpp"

#include "common/algorithm/stereo/build_depth_maps_task.hpp"
#include "common/algorithm/stereo/view_selection.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/mask.hpp"
#include "common/io/project_io.hpp"
#include "common/tasks/registry.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;
using dense_fixture::aligned_document;
using dense_fixture::seq_files;

constexpr int kDownscale = 8;  // 480x360 fixtures -> 60x45 maps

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
    std::string file(const std::string& name) const { return (path / name).string(); }
};

void run_depth(Document& document, int downscale, bool reuse, bool replace_active = false) {
    Params params = make_params(builtin_registry().require("BuildDepthMaps"));
    params.set("downscale", ParamValue{static_cast<std::int64_t>(downscale)});
    params.set("filter_mode", ParamValue{std::string{"mild"}});
    params.set("reuse_depth", ParamValue{reuse});
    params.set("replace_active", ParamValue{replace_active});
    run_task(builtin_registry(), document, "BuildDepthMaps", params);
}

/// The references whose maps depend on `changed`: the camera itself and every
/// camera that lists it as a neighbour, read from the task's own selection.
std::set<std::int32_t> dependents_of(const Chunk& chunk, std::int32_t changed) {
    const Params defaults = make_params(builtin_registry().require("BuildDepthMaps"));
    stereo::ViewSelectionOptions selection;
    selection.max_neighbors = static_cast<int>(defaults.get_int("max_neighbors"));
    std::set<std::int32_t> out;
    for (const stereo::ViewNeighbourhood& hood : stereo::select_views(chunk, selection)) {
        if (hood.camera_id == changed ||
            std::find(hood.neighbours.begin(), hood.neighbours.end(), changed) !=
                hood.neighbours.end()) {
            out.insert(hood.camera_id);
        }
    }
    return out;
}

std::uint64_t searches_during(Document& document, int downscale, bool reuse) {
    reset_depth_map_search_count();
    run_depth(document, downscale, reuse);
    return depth_map_search_count();
}

Mask left_half_mask(std::int32_t camera_id) {
    Mask mask;
    mask.camera_id = camera_id;
    mask.width = 480;
    mask.height = 360;
    mask.data.assign(480U * 360U, 255);
    for (int y = 0; y < 360; ++y) {
        for (int x = 0; x < 240; ++x) {
            mask.data[static_cast<std::size_t>(y) * 480U + static_cast<std::size_t>(x)] = 0;
        }
    }
    return mask;
}

TEST(DepthReuse, ReusesUnchanged) {
    Document document = aligned_document(seq_files(4));
    const std::uint64_t first = searches_during(document, kDownscale, true);
    const std::size_t maps = document.active_chunk()->depth_maps().size();
    ASSERT_GT(maps, 0U);
    EXPECT_EQ(first, maps) << "the first run must search every camera";

    const std::vector<DepthMap> before = document.active_chunk()->depth_maps();
    EXPECT_EQ(searches_during(document, kDownscale, true), 0U)
        << "an unchanged chunk must not run PatchMatch again";

    const std::vector<DepthMap>& after = document.active_chunk()->depth_maps();
    ASSERT_EQ(after.size(), before.size());
    for (std::size_t i = 0; i < after.size(); ++i) {
        EXPECT_EQ(after[i].alignment_fingerprint, before[i].alignment_fingerprint);
        EXPECT_EQ(after[i].depths, before[i].depths) << "camera " << after[i].camera_id;
    }

    // With reuse off every camera is searched again.
    EXPECT_EQ(searches_during(document, kDownscale, false), maps);
}

TEST(DepthReuse, InvalidatesOnPose) {
    Document document = aligned_document(seq_files(4));
    run_depth(document, kDownscale, true);
    const std::size_t maps = document.active_chunk()->depth_maps().size();
    ASSERT_GT(maps, 1U);

    // Rotate one camera by a few degrees about its optical axis.
    Camera& moved = document.active_chunk()->cameras().front();
    Eigen::Matrix3d spin;
    spin << 0.9986, -0.0523, 0.0, 0.0523, 0.9986, 0.0, 0.0, 0.0, 1.0;
    moved.pose.block<3, 3>(0, 0) = spin * moved.pose.block<3, 3>(0, 0);
    const std::set<std::int32_t> expected = dependents_of(*document.active_chunk(), moved.id);
    ASSERT_GE(expected.size(), 1U);
    // On this small fixture every camera may be a neighbour of every other, so the
    // dependent set can be the whole chunk; the count below still pins it exactly.
    ASSERT_LE(expected.size(), maps);

    // The moved camera and every map that used it as a neighbour are rebuilt;
    // nothing else is.
    EXPECT_EQ(searches_during(document, kDownscale, true), expected.size());
}

TEST(DepthReuse, InvalidatesOnMask) {
    Document document = aligned_document(seq_files(4));
    run_depth(document, kDownscale, true);
    const std::size_t maps = document.active_chunk()->depth_maps().size();
    ASSERT_GT(maps, 1U);

    const std::int32_t edited = document.active_chunk()->cameras().front().id;
    document.active_chunk()->set_mask(left_half_mask(edited));
    const std::set<std::int32_t> expected = dependents_of(*document.active_chunk(), edited);
    ASSERT_GE(expected.size(), 1U);
    ASSERT_LE(expected.size(), maps);
    EXPECT_EQ(searches_during(document, kDownscale, true), expected.size());

    // Editing the mask's content again invalidates again; leaving it alone does not.
    EXPECT_EQ(searches_during(document, kDownscale, true), 0U);
    Mask changed = left_half_mask(edited);
    std::fill(changed.data.begin(), changed.data.begin() + 480 * 40, std::uint8_t{0});
    document.active_chunk()->set_mask(changed);
    EXPECT_EQ(searches_during(document, kDownscale, true), expected.size());
}

TEST(DepthSets, ReplaceActiveAndMultiple) {
    Document document = aligned_document(seq_files(4));
    Chunk& chunk = *document.active_chunk();

    run_depth(document, 8, true);
    ASSERT_EQ(chunk.depth_map_sets().size(), 1U);
    const std::int32_t coarse_id = chunk.active_depth_maps_id();
    const DepthMapSetInfo coarse = depth_map_set_info(chunk.depth_map_sets().front());
    EXPECT_TRUE(coarse.stamped);
    EXPECT_EQ(coarse.revision, 1);
    EXPECT_EQ(coarse.camera_count, static_cast<std::int64_t>(chunk.depth_maps().size()));
    EXPECT_NE(coarse.params_hash, 0U);
    EXPECT_FALSE(coarse.created.empty());

    // A second run at another downscale adds a set and keeps the first.
    run_depth(document, 4, true);
    ASSERT_EQ(chunk.depth_map_sets().size(), 2U);
    const std::int32_t fine_id = chunk.active_depth_maps_id();
    ASSERT_NE(fine_id, coarse_id);
    const DepthMapSetInfo fine = depth_map_set_info(*find_asset(chunk.depth_map_sets(), fine_id));
    EXPECT_EQ(fine.revision, 1);
    EXPECT_NE(fine.params_hash, coarse.params_hash) << "a different downscale is a different hash";

    // BuildPointCloud consumes the ACTIVE set.
    chunk.set_active_depth_maps_id(coarse_id);
    dense_fixture::run_build_point_cloud(document);
    const std::size_t coarse_points = chunk.point_cloud().points.size();
    chunk.set_active_depth_maps_id(fine_id);
    dense_fixture::run_build_point_cloud(document);
    const std::size_t fine_points = chunk.point_cloud().points.size();
    EXPECT_GT(coarse_points, 0U);
    EXPECT_GT(fine_points, 0U);
    EXPECT_NE(coarse_points, fine_points);
    chunk.set_active_depth_maps_id(coarse_id);
    dense_fixture::run_build_point_cloud(document);
    EXPECT_EQ(chunk.point_cloud().points.size(), coarse_points);

    // replace_active overwrites the active set in place; the other is untouched.
    const DepthMapsAsset coarse_before = *find_asset(chunk.depth_map_sets(), coarse_id);
    chunk.set_active_depth_maps_id(fine_id);
    run_depth(document, 8, /*reuse=*/false, /*replace_active=*/true);
    ASSERT_EQ(chunk.depth_map_sets().size(), 2U);
    EXPECT_EQ(chunk.active_depth_maps_id(), fine_id);
    const DepthMapsAsset* replaced = find_asset(chunk.depth_map_sets(), fine_id);
    ASSERT_NE(replaced, nullptr);
    const DepthMapSetInfo replaced_info = depth_map_set_info(*replaced);
    EXPECT_EQ(replaced_info.revision, 2);
    EXPECT_EQ(replaced_info.created, fine.created);
    EXPECT_EQ(replaced_info.params_hash, coarse.params_hash) << "same parameters, same hash";
    for (const DepthMap& map : *replaced->data) {
        EXPECT_EQ(map.downscale, 8);
    }
    EXPECT_TRUE(*find_asset(chunk.depth_map_sets(), coarse_id) == coarse_before);
}

TEST(DepthSets, OldProjectLoads) {
    Document document = aligned_document(seq_files(4));
    run_depth(document, kDownscale, true);
    Chunk& chunk = *document.active_chunk();
    const std::size_t maps = chunk.depth_maps().size();
    ASSERT_GT(maps, 0U);

    // What a project saved before the bookkeeping existed looks like: no set
    // metadata and no map fingerprints.
    for (DepthMapsAsset& set : chunk.depth_map_sets()) {
        set.meta.items.clear();
        for (DepthMap& map : *set.data) {
            map.alignment_fingerprint = 0;
        }
    }
    TempDir dir("alphashape_depth_reuse_old");
    const std::string project = dir.file("old.psx");
    document.set_path(project);
    ProjectIO::save(document, project);
    auto reloaded = ProjectIO::load(project);
    ASSERT_NE(reloaded->active_chunk(), nullptr);
    Chunk& loaded = *reloaded->active_chunk();

    ASSERT_EQ(loaded.depth_map_sets().size(), 1U);
    EXPECT_EQ(loaded.depth_maps().size(), maps);
    const DepthMapSetInfo info = depth_map_set_info(loaded.depth_map_sets().front());
    EXPECT_FALSE(info.stamped);
    EXPECT_EQ(info.params_hash, 0U);
    EXPECT_EQ(info.camera_count, static_cast<std::int64_t>(maps));

    // Nothing in it is reusable: every camera is searched, and the new set is stamped.
    EXPECT_EQ(searches_during(*reloaded, kDownscale, true), maps);
    ASSERT_EQ(loaded.depth_map_sets().size(), 2U);
    const DepthMapsAsset* active = find_asset(loaded.depth_map_sets(), loaded.active_depth_maps_id());
    ASSERT_NE(active, nullptr);
    EXPECT_TRUE(depth_map_set_info(*active).stamped);
}

TEST(DepthSets, SaveLoadRoundTrip) {
    Document document = aligned_document(seq_files(4));
    run_depth(document, 8, true);
    run_depth(document, 4, true);
    run_depth(document, 8, /*reuse=*/false, /*replace_active=*/true);
    const Chunk before = *document.active_chunk();
    ASSERT_EQ(before.depth_map_sets().size(), 2U);

    TempDir dir("alphashape_depth_reuse_roundtrip");
    const std::string project = dir.file("proj.psx");
    document.set_path(project);
    ProjectIO::save(document, project);
    auto reloaded = ProjectIO::load(project);
    ASSERT_NE(reloaded->active_chunk(), nullptr);
    const Chunk& after = *reloaded->active_chunk();

    EXPECT_TRUE(after == before);
    EXPECT_EQ(after.active_depth_maps_id(), before.active_depth_maps_id());
    for (std::size_t i = 0; i < before.depth_map_sets().size(); ++i) {
        const DepthMapSetInfo a = depth_map_set_info(before.depth_map_sets()[i]);
        const DepthMapSetInfo b = depth_map_set_info(after.depth_map_sets()[i]);
        EXPECT_TRUE(b.stamped);
        EXPECT_EQ(a.revision, b.revision);
        EXPECT_EQ(a.camera_count, b.camera_count);
        EXPECT_EQ(a.params_hash, b.params_hash);
        EXPECT_EQ(a.created, b.created);
    }
    // The active set is revision 2 (replaced once) and its maps stay reusable.
    EXPECT_EQ(depth_map_set_info(*find_asset(after.depth_map_sets(), after.active_depth_maps_id()))
                  .revision,
              2);
    EXPECT_EQ(searches_during(*reloaded, 8, true), 0U);
}

}  // namespace
}  // namespace alphashape
