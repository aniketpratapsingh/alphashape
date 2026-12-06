// Merge, split and duplicate of assets, the tie-point cloud, and the one-step dense cloud
// from camera poses: the pure geometry (merge.hpp), the asset commands and the five
// tasks MergeAssets, SplitPointCloud, DuplicateAsset, BuildTiePoints and
// BuildPointCloudFromCameras.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <Eigen/Core>

#include "base/utils/error.hpp"
#include "common/algorithm/point_cloud/merge.hpp"
#include "common/algorithm/stereo/build_depth_maps_task.hpp"
#include "common/commands/asset_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "model/cloud/point_attributes.hpp"
#include "perf_gate.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

#ifdef ALPHASHAPE_DATA_DIR
const fs::path kDataDir = ALPHASHAPE_DATA_DIR;
#else
const fs::path kDataDir = fs::path(__FILE__).parent_path().parent_path() / "data";
#endif

// -- helpers ------------------------------------------------------------------

Document make_document() {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    return document;
}

/// A flat grid of integer-coordinate points: (i, j, 0) for i in [i0, i1), j in [0, rows).
PointCloud lattice(int i0, int i1, int rows) {
    PointCloud cloud;
    for (int i = i0; i < i1; ++i) {
        for (int j = 0; j < rows; ++j) {
            cloud.points.emplace_back(static_cast<double>(i), static_cast<double>(j), 0.0);
        }
    }
    return cloud;
}

std::int32_t add_cloud(Chunk& chunk, PointCloud cloud, const std::string& label) {
    PointCloudAsset& slot = chunk.add_point_cloud(label);
    *slot.data = std::move(cloud);
    return slot.id;
}

std::int32_t add_model(Chunk& chunk, Mesh mesh, const std::string& label) {
    ModelAsset& slot = chunk.add_model(label);
    *slot.data = std::move(mesh);
    return slot.id;
}

Params make(const std::string& task) { return make_params(builtin_registry().require(task)); }

void run(Document& document, const std::string& task, Params& params) {
    run_task(builtin_registry(), document, task, params);
}

ParamValue id_list(const std::vector<std::int32_t>& ids) {
    std::vector<std::string> texts;
    for (const std::int32_t id : ids) {
        texts.push_back(std::to_string(id));
    }
    return ParamValue{texts};
}

const PointCloud& cloud_of(const Chunk& chunk, std::int32_t id) {
    const PointCloudAsset* slot = find_asset(chunk.point_clouds(), id);
    EXPECT_NE(slot, nullptr) << "no point cloud " << id;
    static const PointCloud empty;
    return slot != nullptr ? *slot->data : empty;
}

std::vector<std::vector<double>> sorted_points(const PointCloud& cloud) {
    std::vector<std::vector<double>> out;
    for (const Eigen::Vector3d& p : cloud.points) {
        out.push_back({p.x(), p.y(), p.z()});
    }
    std::sort(out.begin(), out.end());
    return out;
}

Mesh triangle(double offset, bool colours) {
    Mesh mesh;
    mesh.vertices = {Eigen::Vector3d(offset, 0, 0), Eigen::Vector3d(offset + 1, 0, 0),
                     Eigen::Vector3d(offset, 1, 0)};
    mesh.faces = {Eigen::Vector3i(0, 1, 2)};
    if (colours) {
        mesh.colours = {255, 0, 0, 0, 255, 0, 0, 0, 255};
    }
    return mesh;
}

// -- merge: geometry --------------------------------------------------------------

TEST(Merge, PointCloudUnionCount) {
    const PointCloud a = lattice(0, 10, 10);   // voxels i = 0..9
    const PointCloud b = lattice(5, 15, 10);   // voxels i = 5..14
    const std::vector<cloud::MergeInput> inputs = {{&a, nullptr}, {&b, nullptr}};

    const PointCloud all = cloud::merge_clouds(inputs, cloud::MergeMode::Union, 0.0);
    EXPECT_EQ(all.points.size(), a.points.size() + b.points.size());

    // A voxel size thins the union to one point per occupied voxel (15 columns x 10 rows).
    const PointCloud thinned = cloud::merge_clouds(inputs, cloud::MergeMode::Union, 1.0);
    EXPECT_EQ(thinned.points.size(), 150U);

    // Voxels i = 5..9 are shared: both clouds contribute 50 points there.
    const PointCloud both = cloud::merge_clouds(inputs, cloud::MergeMode::Intersect, 1.0);
    EXPECT_EQ(both.points.size(), 100U);
    for (const Eigen::Vector3d& p : both.points) {
        EXPECT_GE(p.x(), 5.0);
        EXPECT_LE(p.x(), 9.0);
    }

    // Difference keeps A's points whose voxel B does not occupy: i = 0..4.
    const PointCloud only_a = cloud::merge_clouds(inputs, cloud::MergeMode::Difference, 1.0);
    EXPECT_EQ(only_a.points.size(), 50U);
    for (const Eigen::Vector3d& p : only_a.points) {
        EXPECT_LE(p.x(), 4.0);
    }

    // Automatic voxel size (the coarser spacing) still produces a sane intersection.
    const PointCloud automatic = cloud::merge_clouds(inputs, cloud::MergeMode::Intersect, 0.0);
    EXPECT_GT(automatic.points.size(), 0U);
    EXPECT_LE(automatic.points.size(), all.points.size());
}

TEST(Merge, AttributesFollowThePoints) {
    PointCloud a = lattice(0, 3, 3);
    a.colours.assign(3 * a.points.size(), 200);
    a.classes.assign(a.points.size(), class_index(PointClass::Ground));
    a.confidence.assign(a.points.size(), 4.0F);
    PointCloud b = lattice(10, 13, 3);  // no colours, classes or confidence
    const PointCloud merged = cloud::merge_clouds({{&a, nullptr}, {&b, nullptr}},
                                                  cloud::MergeMode::Union, 0.0);
    ASSERT_EQ(merged.points.size(), 18U);
    // Colours and confidence exist only if every input has them; classes fill with
    // Unclassified.
    EXPECT_TRUE(merged.colours.empty());
    EXPECT_TRUE(merged.confidence.empty());
    ASSERT_EQ(merged.classes.size(), 18U);
    EXPECT_EQ(merged.classes[0], class_index(PointClass::Ground));
    EXPECT_EQ(merged.classes[17], class_index(PointClass::Unclassified));

    // When both carry colours they survive in order.
    b.colours.assign(3 * b.points.size(), 7);
    const PointCloud coloured = cloud::merge_clouds({{&a, nullptr}, {&b, nullptr}},
                                                    cloud::MergeMode::Union, 0.0);
    ASSERT_EQ(coloured.colours.size(), 54U);
    EXPECT_EQ(coloured.colours[0], 200);
    EXPECT_EQ(coloured.colours[53], 7);
}

TEST(Merge, RejectsBadArguments) {
    const PointCloud a = lattice(0, 3, 3);
    EXPECT_THROW(cloud::merge_clouds({}, cloud::MergeMode::Union, 0.0), ValueError);
    EXPECT_THROW(cloud::merge_clouds({{&a, nullptr}}, cloud::MergeMode::Intersect, 1.0),
                 ValueError);
    EXPECT_THROW(cloud::merge_clouds({{&a, nullptr}, {&a, nullptr}}, cloud::MergeMode::Union, -1.0),
                 ValueError);
    EXPECT_FALSE(cloud::parse_merge_mode("blend").has_value());
    EXPECT_EQ(cloud::parse_merge_mode("Intersect"), cloud::MergeMode::Intersect);
}

TEST(Merge, MeshesConcatenate) {
    const Mesh m1 = triangle(0.0, true);
    const Mesh m2 = triangle(5.0, true);
    const Mesh merged = cloud::merge_meshes({&m1, &m2});
    ASSERT_EQ(merged.vertices.size(), 6U);
    ASSERT_EQ(merged.faces.size(), 2U);
    EXPECT_EQ(merged.faces[1], Eigen::Vector3i(3, 4, 5));
    EXPECT_EQ(merged.colours.size(), 18U);
    const Mesh bare = triangle(9.0, false);
    EXPECT_TRUE(cloud::merge_meshes({&m1, &bare}).colours.empty());
}

// -- merge: task --------------------------------------------------------------------

TEST(Merge, CameraRemapConsistent) {
    Document document = make_document();
    Chunk& chunk = *document.active_chunk();
    for (std::int32_t id : {3, 4, 5}) {
        Camera camera;
        camera.id = id;
        camera.label = "cam" + std::to_string(id);
        chunk.cameras().push_back(camera);
    }
    PointCloud a = lattice(0, 2, 3);
    a.source_camera = {3, 4, 5, 3, 4, 5};
    PointCloud b = lattice(5, 7, 3);
    b.source_camera = {4, 99, -1, 5, 77, 3};  // 99 and 77 name no camera
    const std::int32_t id_a = add_cloud(chunk, a, "A");
    const std::int32_t id_b = add_cloud(chunk, b, "B");

    Params params = make("MergeAssets");
    params.set("asset_ids", id_list({id_a, id_b}));
    run(document, "MergeAssets", params);

    const Chunk& after = *document.active_chunk();
    ASSERT_EQ(after.point_clouds().size(), 3U);
    const PointCloud& merged = *after.point_clouds().back().data;
    ASSERT_EQ(merged.points.size(), 12U);
    ASSERT_EQ(merged.source_camera.size(), 12U);
    std::set<std::int32_t> valid = {-1, 3, 4, 5};
    for (const std::int32_t camera : merged.source_camera) {
        EXPECT_EQ(valid.count(camera), 1U) << "camera " << camera << " does not exist";
    }
    EXPECT_EQ(merged.source_camera[7], -1);  // was 99
    EXPECT_EQ(merged.source_camera[10], -1);  // was 77
    EXPECT_EQ(merged.source_camera[6], 4);
    // The inputs are untouched and the merge is the active cloud.
    EXPECT_EQ(cloud_of(after, id_a), a);
    EXPECT_EQ(cloud_of(after, id_b), b);
    EXPECT_EQ(after.active_point_cloud_id(), after.point_clouds().back().id);
    // The new id comes from the chunk counter and is reported in the meta.
    const std::string* reported = after.meta().find("MergeAssets/result/asset_ids");
    ASSERT_NE(reported, nullptr);
    EXPECT_EQ(*reported, std::to_string(after.point_clouds().back().id));
}

TEST(Merge, CameraOffsetMapRewritesIds) {
    PointCloud a = lattice(0, 1, 3);
    a.source_camera = {0, 1, 2};
    PointCloud b = lattice(4, 5, 3);
    b.source_camera = {0, 1, 2};
    const cloud::CameraMap offset = {{0, 10}, {1, 11}};  // 2 is unknown
    const PointCloud merged = cloud::merge_clouds({{&a, nullptr}, {&b, &offset}},
                                                  cloud::MergeMode::Union, 0.0);
    EXPECT_EQ(merged.source_camera, (std::vector<std::int32_t>{0, 1, 2, 10, 11, -1}));
}

TEST(Merge, TaskEmptyIdsMergeEveryCloudAndModels) {
    Document document = make_document();
    Chunk& chunk = *document.active_chunk();
    add_cloud(chunk, lattice(0, 2, 2), "A");
    add_cloud(chunk, lattice(3, 5, 2), "B");
    add_cloud(chunk, lattice(6, 8, 2), "C");
    Params params = make("MergeAssets");
    run(document, "MergeAssets", params);
    EXPECT_EQ(document.active_chunk()->point_clouds().back().data->points.size(), 12U);

    const std::int32_t m1 = add_model(*document.active_chunk(), triangle(0, false), "M1");
    const std::int32_t m2 = add_model(*document.active_chunk(), triangle(3, false), "M2");
    Params model_params = make("MergeAssets");
    model_params.set("type", ParamValue{std::string("model")});
    model_params.set("asset_ids", id_list({m1, m2}));
    run(document, "MergeAssets", model_params);
    const Chunk& after = *document.active_chunk();
    ASSERT_EQ(after.models().size(), 3U);
    EXPECT_EQ(after.models().back().data->faces.size(), 2U);
}

TEST(Merge, TaskRejectsBadRequests) {
    Document document = make_document();
    Chunk& chunk = *document.active_chunk();
    const std::int32_t a = add_cloud(chunk, lattice(0, 2, 2), "A");

    Params one = make("MergeAssets");
    one.set("asset_ids", id_list({a}));
    EXPECT_THROW(run(document, "MergeAssets", one), ValueError);

    const std::int32_t b = add_cloud(*document.active_chunk(), lattice(0, 2, 2), "B");
    Params unknown = make("MergeAssets");
    unknown.set("asset_ids", id_list({a, 999}));
    EXPECT_THROW(run(document, "MergeAssets", unknown), ValueError);

    Params mode = make("MergeAssets");
    mode.set("asset_ids", id_list({a, b}));
    mode.set("merge", ParamValue{std::string("blend")});
    EXPECT_THROW(run(document, "MergeAssets", mode), ValueError);

    Params junk = make("MergeAssets");
    junk.set("asset_ids", ParamValue{std::vector<std::string>{"x", "1"}});
    EXPECT_THROW(run(document, "MergeAssets", junk), ValueError);

    // Nothing in common: the intersection is empty, which is an error, not an empty asset.
    const std::int32_t far = add_cloud(*document.active_chunk(), lattice(100, 102, 2), "far");
    Params disjoint = make("MergeAssets");
    disjoint.set("asset_ids", id_list({a, far}));
    disjoint.set("merge", ParamValue{std::string("intersect")});
    disjoint.set("voxel_size", ParamValue{1.0});
    const std::size_t before = document.active_chunk()->point_clouds().size();
    EXPECT_THROW(run(document, "MergeAssets", disjoint), ValueError);
    EXPECT_EQ(document.active_chunk()->point_clouds().size(), before);
}

// -- split ------------------------------------------------------------------------

TEST(Split, BlocksPartitionAllPoints) {
    PointCloud cloud = lattice(0, 17, 13);  // 221 points, deliberately not divisible
    cloud.classes.assign(cloud.points.size(), class_index(PointClass::Ground));
    const std::vector<cloud::CloudBlock> blocks = cloud::split_blocks(cloud, 4, 3);
    std::size_t total = 0;
    PointCloud rejoined;
    for (const cloud::CloudBlock& block : blocks) {
        total += block.cloud.points.size();
        EXPECT_EQ(block.cloud.classes.size(), block.cloud.points.size());
        rejoined.points.insert(rejoined.points.end(), block.cloud.points.begin(),
                               block.cloud.points.end());
    }
    EXPECT_EQ(total, cloud.points.size());
    EXPECT_EQ(sorted_points(rejoined), sorted_points(cloud));  // each point exactly once

    // A single block is the whole cloud; a degenerate extent lands in block 0.
    EXPECT_EQ(cloud::split_blocks(cloud, 1, 1).size(), 1U);
    PointCloud line;
    for (int i = 0; i < 5; ++i) {
        line.points.emplace_back(2.0, 3.0, static_cast<double>(i));
    }
    const std::vector<cloud::CloudBlock> degenerate = cloud::split_blocks(line, 3, 3);
    ASSERT_EQ(degenerate.size(), 1U);
    EXPECT_EQ(degenerate[0].cloud.points.size(), 5U);

    EXPECT_THROW(cloud::split_blocks(cloud, 0, 2), ValueError);
    EXPECT_THROW(cloud::split_blocks(PointCloud{}, 2, 2), ValueError);
}

TEST(Split, TaskCreatesOneAssetPerBlockAndRegionSplits) {
    Document document = make_document();
    const std::int32_t source = add_cloud(*document.active_chunk(), lattice(0, 10, 10), "Dense");
    Params params = make("SplitPointCloud");
    params.set("blocks_x", ParamValue{std::int64_t{2}});
    params.set("blocks_y", ParamValue{std::int64_t{2}});
    run(document, "SplitPointCloud", params);

    const Chunk& chunk = *document.active_chunk();
    ASSERT_EQ(chunk.point_clouds().size(), 5U);
    std::size_t total = 0;
    for (std::size_t i = 1; i < chunk.point_clouds().size(); ++i) {
        total += chunk.point_clouds()[i].data->points.size();
    }
    EXPECT_EQ(total, 100U);
    EXPECT_EQ(chunk.point_clouds()[0].id, source);
    EXPECT_EQ(chunk.point_clouds()[0].data->points.size(), 100U);  // original kept
    EXPECT_EQ(chunk.point_clouds()[1].label, "Dense (block 0,0)");

    // Region: the inside is the box centred at (2, 2, 0) of half-size 2.5.
    Chunk& edit = *document.active_chunk();
    edit.region().centre = Eigen::Vector3d(2.0, 2.0, 0.0);
    edit.region().size = Eigen::Vector3d(5.0, 5.0, 1.0);
    Params region = make("SplitPointCloud");
    region.set("by", ParamValue{std::string("region")});
    region.set("asset_id", ParamValue{std::int64_t{source}});
    run(document, "SplitPointCloud", region);
    const Chunk& after = *document.active_chunk();
    ASSERT_EQ(after.point_clouds().size(), 7U);
    EXPECT_EQ(after.point_clouds()[5].data->points.size(), 25U);  // x, y in 0..4
    EXPECT_EQ(after.point_clouds()[6].data->points.size(), 75U);
}

TEST(Split, TaskIsOneUndoableStep) {
    Document document = make_document();
    Chunk& chunk = *document.active_chunk();
    const std::int32_t source = add_cloud(chunk, lattice(0, 6, 6), "Src");
    const std::int32_t next_before = chunk.next_id();
    std::vector<LabelledCloud> parts;
    parts.push_back({lattice(0, 2, 2), "p1"});
    parts.push_back({lattice(3, 5, 2), "p2"});
    std::unique_ptr<AbstractCommand> command =
        make_add_point_clouds_command(chunk.id(), std::move(parts), "Split Point Cloud");
    command->apply(document);
    EXPECT_EQ(document.active_chunk()->point_clouds().size(), 3U);
    command->revert(document);
    EXPECT_EQ(document.active_chunk()->point_clouds().size(), 1U);
    EXPECT_EQ(document.active_chunk()->next_id(), next_before);
    EXPECT_EQ(document.active_chunk()->active_point_cloud_id(), source);
    EXPECT_THROW(make_add_point_clouds_command(0, {}, "x"), ValueError);
}

// -- duplicate ----------------------------------------------------------------------

TEST(Duplicate, AssetsIndependent) {
    Document document = make_document();
    Chunk& chunk = *document.active_chunk();
    const std::int32_t id = add_cloud(chunk, lattice(0, 3, 3), "Original");
    {
        PointCloudAsset* slot = find_asset(chunk.point_clouds(), id);
        slot->meta.set("owner", "me");
        slot->group_id = 4;
        slot->enabled = false;
    }
    const PointCloud snapshot = cloud_of(chunk, id);

    Params params = make("DuplicateAsset");
    run(document, "DuplicateAsset", params);

    Chunk& after = *document.active_chunk();
    ASSERT_EQ(after.point_clouds().size(), 2U);
    PointCloudAsset& copy = after.point_clouds()[1];
    const PointCloudAsset& original = after.point_clouds()[0];
    EXPECT_EQ(copy.label, "Original copy");
    EXPECT_NE(copy.id, original.id);
    EXPECT_NE(copy.data.get(), original.data.get());
    EXPECT_EQ(*copy.data, snapshot);
    EXPECT_EQ(copy.group_id, 4);
    EXPECT_FALSE(copy.enabled);
    ASSERT_NE(copy.meta.find("owner"), nullptr);
    EXPECT_EQ(after.active_point_cloud_id(), copy.id);

    // Mutating the copy leaves the original alone.
    copy.data->points[0] += Eigen::Vector3d(100.0, 0.0, 0.0);
    copy.data->points.pop_back();
    EXPECT_EQ(*original.data, snapshot);

    const std::string* reported = after.meta().find("DuplicateAsset/result/asset_ids");
    ASSERT_NE(reported, nullptr);
    EXPECT_EQ(*reported, std::to_string(copy.id));
}

TEST(Duplicate, ModelsKeepTexturesAndUndoRestoresTheChunk) {
    Document document = make_document();
    Chunk& chunk = *document.active_chunk();
    const std::int32_t id = add_model(chunk, triangle(0, true), "Mesh");
    find_asset(chunk.models(), id)->textures.push_back(Image(4, 4, 3));
    const std::int32_t next_before = chunk.next_id();
    const std::int32_t active_before = chunk.active_model_id();

    std::unique_ptr<AbstractCommand> command =
        make_duplicate_asset_command(AssetKind::Model, chunk.id(), id, "Twin");
    command->apply(document);
    {
        const Chunk& after = *document.active_chunk();
        ASSERT_EQ(after.models().size(), 2U);
        EXPECT_EQ(after.models()[1].label, "Twin");
        EXPECT_EQ(after.models()[1].textures.size(), 1U);
        EXPECT_NE(after.models()[1].data.get(), after.models()[0].data.get());
        EXPECT_EQ(*after.models()[1].data, *after.models()[0].data);
    }
    command->revert(document);
    EXPECT_EQ(document.active_chunk()->models().size(), 1U);
    EXPECT_EQ(document.active_chunk()->next_id(), next_before);
    EXPECT_EQ(document.active_chunk()->active_model_id(), active_before);
    command->apply(document);  // redo gives the same copy again
    EXPECT_EQ(document.active_chunk()->models().size(), 2U);
}

TEST(Duplicate, RejectsMissingAssetsAndPanoramas) {
    Document document = make_document();
    const std::int32_t chunk_id = document.active_chunk()->id();
    EXPECT_THROW(make_duplicate_asset_command(AssetKind::PointCloud, chunk_id, 7)->apply(document),
                 ValueError);
    EXPECT_THROW(make_duplicate_asset_command(AssetKind::Panorama, chunk_id, 0)->apply(document),
                 ValueError);
    EXPECT_THROW(make_duplicate_asset_command(AssetKind::Model, 999, 0)->apply(document),
                 ValueError);
    Params params = make("DuplicateAsset");  // empty chunk: no active point cloud
    EXPECT_THROW(run(document, "DuplicateAsset", params), ValueError);
    EXPECT_FALSE(parse_asset_kind("panorama").has_value());
    EXPECT_EQ(parse_asset_kind("Depth_Maps"), AssetKind::DepthMaps);
}

// -- tie-point cloud -----------------------------------------------------------------

Track make_track(std::size_t observations, std::optional<Eigen::Vector3d> point) {
    Track track;
    for (std::size_t i = 0; i < observations; ++i) {
        Observation observation;
        observation.camera_id = static_cast<std::int32_t>(i);
        observation.keypoint_index = static_cast<std::uint32_t>(i);
        track.observations.push_back(observation);
    }
    track.point = point;
    return track;
}

TEST(BuildTiePoints, CountMatchesTracks) {
    Document document = make_document();
    Chunk& chunk = *document.active_chunk();
    std::vector<Track>& tracks = chunk.tie_points().tracks;
    for (int i = 0; i < 5; ++i) {
        tracks.push_back(make_track(2, Eigen::Vector3d(i, 0.0, 1.0)));
    }
    for (int i = 0; i < 2; ++i) {
        tracks.push_back(make_track(3, Eigen::Vector3d(i, 1.0, 1.0)));
    }
    for (int i = 0; i < 3; ++i) {
        tracks.push_back(make_track(2, std::nullopt));  // not triangulated
    }
    tracks.push_back(make_track(1, Eigen::Vector3d(9.0, 9.0, 9.0)));  // seen once

    Params params = make("BuildTiePoints");
    run(document, "BuildTiePoints", params);
    const Chunk& after = *document.active_chunk();
    ASSERT_EQ(after.point_clouds().size(), 1U);
    const PointCloud& cloud = *after.point_clouds()[0].data;
    ASSERT_EQ(cloud.points.size(), 7U);
    ASSERT_EQ(cloud.confidence.size(), 7U);
    ASSERT_EQ(cloud.classes.size(), 7U);
    EXPECT_EQ(cloud.confidence[0], 2.0F);
    EXPECT_EQ(cloud.confidence[6], 3.0F);
    for (const std::uint8_t c : cloud.classes) {
        EXPECT_EQ(c, class_index(PointClass::Unclassified));
    }
    EXPECT_EQ(cloud.points[5], Eigen::Vector3d(0.0, 1.0, 1.0));

    // A higher bar keeps only the three-view tracks.
    Params strict = make("BuildTiePoints");
    strict.set("min_observations", ParamValue{std::int64_t{3}});
    strict.set("label", ParamValue{std::string("strict")});
    run(document, "BuildTiePoints", strict);
    EXPECT_EQ(document.active_chunk()->point_clouds().back().data->points.size(), 2U);
    EXPECT_EQ(document.active_chunk()->point_clouds().back().label, "strict");

    // BuildPointCloud(source_data="tie_points") builds the same sparse cloud, with
    // no depth maps in the chunk.
    Params preview = make("BuildPointCloud");
    preview.set("source_data", ParamValue{std::string("tie_points")});
    run(document, "BuildPointCloud", preview);
    EXPECT_EQ(*document.active_chunk()->point_clouds().back().data, cloud);
}

TEST(BuildTiePoints, DefaultSourceStillNeedsDepthMapsAndNoTracksIsAnError) {
    Document document = make_document();
    Params plain = make("BuildPointCloud");
    EXPECT_EQ(plain.get_string("source_data"), "depth_maps");
    EXPECT_THROW(run(document, "BuildPointCloud", plain), ValueError);
    Params params = make("BuildTiePoints");
    EXPECT_THROW(run(document, "BuildTiePoints", params), ValueError);
    EXPECT_TRUE(document.active_chunk()->point_clouds().empty());
    Params bad = make("BuildPointCloud");
    bad.set("source_data", ParamValue{std::string("laser")});
    EXPECT_THROW(run(document, "BuildPointCloud", bad), ValueError);
}

// -- dense cloud from cameras ---------------------------------------------------------

TEST(BuildCloudFromCameras, ProducesPoints) {
    Document document = make_document();
    {
        std::vector<std::string> files;
        for (int i = 0; i < 4; ++i) {
            files.push_back((kDataDir / ("seq_" + std::to_string(i) + ".jpg")).string());
        }
        Params add = make("AddPhotos");
        add.set("filenames", ParamValue{files});
        run(document, "AddPhotos", add);
    }
    Params match = make("MatchPhotos");
    match.set("keypoint_limit_per_mpx", ParamValue{std::int64_t{10000}});
    run(document, "MatchPhotos", match);
    Params align = make("AlignCameras");
    run(document, "AlignCameras", align);

    Params params = make("BuildPointCloudFromCameras");
    EXPECT_TRUE(params.get_bool("reuse_depth"));
    params.set("downscale", ParamValue{std::int64_t{4}});
    params.set("filter_mode", ParamValue{std::string("mild")});
    reset_depth_map_search_count();
    run(document, "BuildPointCloudFromCameras", params);

    const Chunk& chunk = *document.active_chunk();
    ASSERT_FALSE(chunk.depth_maps().empty());
    ASSERT_EQ(chunk.point_clouds().size(), 1U);
    EXPECT_GT(chunk.point_cloud().points.size(), 100U);
    const std::uint64_t searches = depth_map_search_count();
    EXPECT_EQ(searches, chunk.depth_maps().size());

    // An unchanged chunk reuses every depth map and only fuses again.
    reset_depth_map_search_count();
    run(document, "BuildPointCloudFromCameras", params);
    EXPECT_EQ(depth_map_search_count(), 0U);
    EXPECT_FALSE(document.active_chunk()->point_cloud().points.empty());

    // The task records its own parameters, not those of the tasks it forwards to.
    EXPECT_NE(document.active_chunk()->meta().find("BuildPointCloudFromCameras/downscale"),
              nullptr);
}

TEST(BuildCloudFromCameras, WithoutAlignmentIsAnError) {
    Document document = make_document();
    Params params = make("BuildPointCloudFromCameras");
    EXPECT_THROW(run(document, "BuildPointCloudFromCameras", params), Error);
    EXPECT_TRUE(document.active_chunk()->point_clouds().empty());
}

// -- performance ----------------------------------------------------------------------

TEST(Merge, PerfTwoFiveMillion) {
    // Two overlapping 2236 x 2236 grids (about 5 million points each) intersected by
    // voxel occupancy. The bound is the contract (<= 60 s); memory stays near the point
    // storage plus one hash entry per occupied voxel.
    const int side = 2236;
    PointCloud a;
    PointCloud b;
    a.points.reserve(static_cast<std::size_t>(side) * static_cast<std::size_t>(side));
    b.points.reserve(a.points.capacity());
    for (int i = 0; i < side; ++i) {
        for (int j = 0; j < side; ++j) {
            a.points.emplace_back(0.01 * i, 0.01 * j, 0.0);
            b.points.emplace_back(0.01 * i + 5.0, 0.01 * j, 0.0);
        }
    }
    const auto start = std::chrono::steady_clock::now();
    const PointCloud merged = cloud::merge_clouds({{&a, nullptr}, {&b, nullptr}},
                                                  cloud::MergeMode::Intersect, 0.05);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "Merge intersect of 2 x " << a.points.size() << " points: " << seconds
              << " s, " << merged.points.size() << " kept\n";
    EXPECT_GT(merged.points.size(), 0U);
    if (test::perf_asserts_enabled()) {
        EXPECT_LE(seconds, 60.0);
    }
}

}  // namespace
}  // namespace alphashape
