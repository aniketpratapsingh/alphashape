// test_align_ops.cpp -- incremental alignment of a camera subset, the
// by-reference start, resetting an alignment, and the staleness marks that an
// alignment change leaves on derived products.
//
// All scenarios run on the committed geo_seq fixture (eight images with EXIF GPS)
// or the GPS-free seq fixture, so they exercise the real MatchPhotos ->
// AlignCameras pipeline end to end.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "model/geo/geodesy.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;
namespace geo = alphashape::geo;

#ifdef ALPHASHAPE_DATA_DIR
const fs::path kDataDir = ALPHASHAPE_DATA_DIR;
#else
const fs::path kDataDir = fs::path(__FILE__).parent_path().parent_path() / "data";
#endif

std::vector<std::string> sequence(const std::string& stem, int count = 8) {
    std::vector<std::string> files;
    for (int i = 0; i < count; ++i) {
        files.push_back((kDataDir / (stem + std::to_string(i) + ".jpg")).string());
    }
    return files;
}

Document make_matched_document(const std::vector<std::string>& files) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    Params add = make_params(builtin_registry().require("AddPhotos"));
    add.set("filenames", ParamValue{files});
    run_task(builtin_registry(), document, "AddPhotos", add);
    Params match = make_params(builtin_registry().require("MatchPhotos"));
    match.set("keypoint_limit_per_mpx", std::int64_t{10000});
    run_task(builtin_registry(), document, "MatchPhotos", match);
    return document;
}

void run_align(Document& document, const std::vector<std::string>& cameras = {},
               bool by_reference = false, bool reset_alignment = false) {
    Params params = make_params(builtin_registry().require("AlignCameras"));
    params.set("cameras", ParamValue{cameras});
    params.set("by_reference", by_reference);
    params.set("reset_alignment", reset_alignment);
    run_task(builtin_registry(), document, "AlignCameras", params);
}

Eigen::Vector3d centre_of(const Transform& pose) {
    return -pose.block<3, 3>(0, 0).transpose() * pose.block<3, 1>(0, 3);
}

/// A depth-map set holding one (empty) map per listed camera.
DepthMapsAsset& add_set_for(Chunk& chunk, const std::vector<std::int32_t>& camera_ids) {
    DepthMapsAsset& set = chunk.add_depth_maps();
    for (const std::int32_t id : camera_ids) {
        DepthMap map;
        map.camera_id = id;
        set.data->push_back(map);
    }
    return set;
}

// ---------------------------------------------------------------------------
// Align selected
// ---------------------------------------------------------------------------

TEST(AlignOps, AlignSelectedKeepsOthers) {
    Document document = make_matched_document(sequence("geo_seq_"));
    run_align(document);
    Chunk& chunk = *document.active_chunk();
    ASSERT_EQ(chunk.cameras().size(), 8U);
    for (const Camera& camera : chunk.cameras()) {
        ASSERT_TRUE(camera.enabled);
    }

    // Take the last two cameras out of the alignment, then add them back.
    const std::vector<Camera> aligned = chunk.cameras();
    const Transform transform_before = chunk.transform();
    std::vector<std::string> selected;
    for (std::size_t k = 6; k < 8; ++k) {
        chunk.cameras()[k].enabled = false;
        chunk.cameras()[k].pose = Transform::Identity();
        selected.push_back(chunk.cameras()[k].label);
    }

    run_align(document, selected);

    const Chunk& after = *document.active_chunk();
    for (std::size_t k = 0; k < 6; ++k) {
        EXPECT_TRUE(after.cameras()[k].enabled);
        EXPECT_LT((after.cameras()[k].pose - aligned[k].pose).cwiseAbs().maxCoeff(), 1e-9)
            << "held camera " << k << " moved";
    }
    for (std::size_t k = 6; k < 8; ++k) {
        EXPECT_TRUE(after.cameras()[k].enabled) << "selected camera " << k << " not aligned";
        // Re-added next to the settled block: close to where the full solve had it.
        EXPECT_LT((centre_of(after.cameras()[k].pose) - centre_of(aligned[k].pose)).norm(), 0.05)
            << "selected camera " << k;
    }
    EXPECT_LT((after.transform() - transform_before).cwiseAbs().maxCoeff(), 1e-12)
        << "an incremental add must keep the georeferenced frame";
}

TEST(AlignOps, AlignSelectedLeavesUnselectedUnalignedAlone) {
    Document document = make_matched_document(sequence("geo_seq_"));
    run_align(document);
    Chunk& chunk = *document.active_chunk();
    // Camera 7 is unaligned and not selected; camera 6 is unaligned and selected.
    chunk.cameras()[6].enabled = false;
    chunk.cameras()[6].pose = Transform::Identity();
    chunk.cameras()[7].enabled = false;
    chunk.cameras()[7].pose = Transform::Identity();
    const std::string label = chunk.cameras()[6].label;

    run_align(document, {label});

    const Chunk& after = *document.active_chunk();
    EXPECT_TRUE(after.cameras()[6].enabled);
    EXPECT_FALSE(after.cameras()[7].enabled);
    EXPECT_EQ((after.cameras()[7].pose - Transform::Identity()).cwiseAbs().maxCoeff(), 0.0);
}

TEST(AlignOps, UnknownSelectedCameraIsRejected) {
    Document document = make_matched_document(sequence("geo_seq_"));
    run_align(document);
    const Chunk before = *document.active_chunk();
    EXPECT_THROW(run_align(document, {"no_such_camera"}), ValueError);
    EXPECT_TRUE(*document.active_chunk() == before);
}

// ---------------------------------------------------------------------------
// By reference
// ---------------------------------------------------------------------------

TEST(AlignOps, ByReferenceConverges) {
    Document document = make_matched_document(sequence("geo_seq_"));
    run_align(document, {}, /*by_reference=*/true);
    const Chunk& chunk = *document.active_chunk();
    ASSERT_EQ(chunk.cameras().size(), 8U);
    EXPECT_GT((chunk.transform() - Transform::Identity()).cwiseAbs().maxCoeff(), 1e-9);

    // The referenced start itself converged; this is not the plain fallback.
    const std::string* start = chunk.meta().find("align/by_reference_start");
    ASSERT_NE(start, nullptr);
    EXPECT_EQ(*start, "used");

    // Every camera registered and sits at its GNSS reference to within the
    // fixture's centimetre-level noise.
    double worst = 0.0;
    for (const Camera& camera : chunk.cameras()) {
        ASSERT_TRUE(camera.enabled) << "camera " << camera.id << " not aligned";
        ASSERT_TRUE(camera.reference.location.has_value());
        const Eigen::Vector3d& loc = *camera.reference.location;
        const Eigen::Vector3d reference_ecef =
            geo::geodetic_to_ecef(geo::Geodetic{loc.x(), loc.y(), loc.z()});
        const Eigen::Vector3d local = centre_of(camera.pose);
        const Eigen::Vector3d solved_ecef =
            (chunk.transform() * local.homogeneous()).head<3>();
        worst = std::max(worst, (solved_ecef - reference_ecef).norm());
    }
    EXPECT_LT(worst, 0.25) << "worst centre-to-reference distance " << worst << " m";
}

TEST(AlignOps, ByReferenceNeedsReferences) {
    Document document = make_matched_document(sequence("seq_"));  // no GPS
    const Chunk before = *document.active_chunk();
    try {
        run_align(document, {}, /*by_reference=*/true);
        FAIL() << "expected a ValueError";
    } catch (const ValueError& error) {
        EXPECT_NE(std::string(error.what()).find("at least 80% of cameras"), std::string::npos)
            << error.what();
    }
    EXPECT_TRUE(*document.active_chunk() == before);
}

// ---------------------------------------------------------------------------
// Reset and staleness
// ---------------------------------------------------------------------------

TEST(AlignOps, ResetClearsDerivedStaleness) {
    Document document = make_matched_document(sequence("geo_seq_"));
    run_align(document);
    Chunk& chunk = *document.active_chunk();
    add_set_for(chunk, {chunk.cameras()[0].id});
    chunk.add_point_cloud();
    chunk.add_model();
    EXPECT_FALSE(meta_is_stale(chunk.depth_map_sets().back().meta));

    run_align(document, {}, /*by_reference=*/false, /*reset_alignment=*/true);

    const Chunk& after = *document.active_chunk();
    ASSERT_EQ(after.depth_map_sets().size(), 1U);
    ASSERT_EQ(after.point_clouds().size(), 1U);
    ASSERT_EQ(after.models().size(), 1U);
    // Marked, not deleted.
    EXPECT_TRUE(meta_is_stale(after.depth_map_sets()[0].meta));
    EXPECT_TRUE(meta_is_stale(after.point_clouds()[0].meta));
    EXPECT_TRUE(meta_is_stale(after.models()[0].meta));
    ASSERT_TRUE(after.depth_map_sets()[0].data != nullptr);
    EXPECT_EQ(after.depth_map_sets()[0].data->size(), 1U);
}

TEST(AlignOps, StalenessFollowsChangedCameras) {
    Document document = make_matched_document(sequence("geo_seq_"));
    run_align(document);
    Chunk& chunk = *document.active_chunk();
    const std::int32_t held_camera = chunk.cameras()[0].id;
    const std::int32_t added_camera = chunk.cameras()[7].id;
    add_set_for(chunk, {held_camera});   // built only from a camera that stays put
    add_set_for(chunk, {added_camera});  // built from the camera that is re-added

    chunk.cameras()[7].enabled = false;
    chunk.cameras()[7].pose = Transform::Identity();
    const std::string label = chunk.cameras()[7].label;
    run_align(document, {label});

    const Chunk& after = *document.active_chunk();
    ASSERT_EQ(after.depth_map_sets().size(), 2U);
    EXPECT_FALSE(meta_is_stale(after.depth_map_sets()[0].meta));
    EXPECT_TRUE(meta_is_stale(after.depth_map_sets()[1].meta));
}

TEST(AlignOps, StampingASetClearsItsStaleMark) {
    Chunk chunk;
    DepthMapsAsset& set = add_set_for(chunk, {0});
    set_meta_stale(set.meta, true);
    EXPECT_TRUE(meta_is_stale(set.meta));
    stamp_depth_map_set(set, 2, 0x1234U);
    EXPECT_FALSE(meta_is_stale(set.meta));
    EXPECT_EQ(set.meta.find(kAssetStaleKey), nullptr);
}

// ---------------------------------------------------------------------------
// Defaults
// ---------------------------------------------------------------------------

TEST(AlignOps, DefaultsUnchanged) {
    // Naming the new parameters at their defaults is the same call as before they
    // existed. Both runs start from the same matched, unaligned chunk (restored
    // in between), so the deterministic builder must give bit-identical output.
    // (A second run on the ALIGNED chunk is not comparable: with
    // reset_alignment on, a georeferenced chunk is rebuilt in a new arbitrary
    // frame and then refit, which is how the task has always behaved.)
    Document document = make_matched_document(sequence("geo_seq_"));
    const Chunk unaligned = *document.active_chunk();

    Params plain = make_params(builtin_registry().require("AlignCameras"));
    run_task(builtin_registry(), document, "AlignCameras", plain);
    const Chunk first = *document.active_chunk();

    *document.active_chunk() = unaligned;
    Params explicit_defaults = make_params(builtin_registry().require("AlignCameras"));
    explicit_defaults.set("cameras", ParamValue{std::vector<std::string>{}});
    explicit_defaults.set("by_reference", false);
    explicit_defaults.set("reset_alignment", false);
    run_task(builtin_registry(), document, "AlignCameras", explicit_defaults);

    const Chunk& second = *document.active_chunk();
    EXPECT_TRUE(second.cameras() == first.cameras());
    EXPECT_TRUE(second.tie_points() == first.tie_points());
    EXPECT_TRUE(second.region() == first.region());
    EXPECT_TRUE(second.transform() == first.transform());
}

TEST(AlignOps, FirstAlignmentMarksExistingProductsStale) {
    Document document = make_matched_document(sequence("geo_seq_"));
    Chunk& chunk = *document.active_chunk();
    chunk.add_point_cloud();  // exists before any alignment; the first alignment changes poses
    run_align(document);
    // Cameras went from unaligned to aligned: that IS a change, so it is stale.
    EXPECT_TRUE(meta_is_stale(document.active_chunk()->point_clouds()[0].meta));
}

}  // namespace
}  // namespace alphashape
