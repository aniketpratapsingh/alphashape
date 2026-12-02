// test_mask_matching.cpp -- masks in feature detection and matching (WP-15.2).
//
// Runs AddPhotos + MatchPhotos on the three rendered scene fixtures with
// synthetic masks, and unit-tests the boundary-ring helper used by
// `filter_mask`.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "common/algorithm/mask/mask_application.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/tasks/registry.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

#ifdef ALPHASHAPE_DATA_DIR
const fs::path kDataDir = ALPHASHAPE_DATA_DIR;
#else
const fs::path kDataDir = fs::path(__FILE__).parent_path().parent_path() / "data";
#endif

constexpr int kWidth = 480;
constexpr int kHeight = 360;

Document make_scene_document() {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    Params params = make_params(builtin_registry().require("AddPhotos"));
    params.set("filenames",
               ParamValue{std::vector<std::string>{(kDataDir / "scene_0.jpg").string(),
                                                   (kDataDir / "scene_1.jpg").string(),
                                                   (kDataDir / "scene_2.jpg").string()}});
    run_task(builtin_registry(), document, "AddPhotos", params);
    return document;
}

void run_match(Document& document, bool apply_masks = true, bool filter_mask = false) {
    Params params = make_params(builtin_registry().require("MatchPhotos"));
    params.set("keypoint_limit_per_mpx", std::int64_t{10000});
    params.set("apply_masks", apply_masks);
    params.set("filter_mask", filter_mask);
    run_task(builtin_registry(), document, "MatchPhotos", params);
}

/// Keep a centred window (set = use), mask out the outer border.
Mask window_mask(std::int32_t camera_id, int x0, int y0, int x1, int y1) {
    Mask mask;
    mask.camera_id = camera_id;
    mask.width = kWidth;
    mask.height = kHeight;
    mask.data.assign(static_cast<std::size_t>(kWidth) * kHeight, 0);
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            mask.data[static_cast<std::size_t>(y) * kWidth + static_cast<std::size_t>(x)] = 255;
        }
    }
    return mask;
}

void add_window_masks(Document& document) {
    Chunk& chunk = *document.active_chunk();
    for (const Camera& camera : chunk.cameras()) {
        chunk.set_mask(window_mask(camera.id, 80, 40, 400, 320));
    }
}

const PairMatches* find_pair(const Chunk& chunk, std::int32_t a, std::int32_t b) {
    for (const PairMatches& pair : chunk.tie_points().matches) {
        if (pair.camera_a == a && pair.camera_b == b) return &pair;
    }
    return nullptr;
}

std::size_t total_keypoints(const Chunk& chunk) {
    std::size_t total = 0;
    for (const KeypointSet& set : chunk.tie_points().keypoint_sets) total += set.keypoints.size();
    return total;
}

TEST(Masks, AffectsMatching) {
    Document plain = make_scene_document();
    run_match(plain);
    Document masked = make_scene_document();
    add_window_masks(masked);
    run_match(masked);
    const Chunk& chunk = *masked.active_chunk();

    std::size_t inside = 0;
    std::size_t retained = 0;
    for (const KeypointSet& set : chunk.tie_points().keypoint_sets) {
        const Mask* mask = chunk.find_mask(set.camera_id);
        ASSERT_NE(mask, nullptr);
        for (const Keypoint& kp : set.keypoints) {
            ++retained;
            if (!mask::keypoint_is_masked(*mask, static_cast<double>(kp.x), static_cast<double>(kp.y), kWidth, kHeight)) ++inside;
        }
    }
    ASSERT_GT(retained, 0U);
    EXPECT_GE(static_cast<double>(inside) / static_cast<double>(retained), 0.85);
    EXPECT_LT(total_keypoints(chunk), total_keypoints(*plain.active_chunk()));

    for (const auto& [a, b] : std::vector<std::pair<int, int>>{{0, 1}, {0, 2}, {1, 2}}) {
        const PairMatches* with_mask = find_pair(chunk, a, b);
        const PairMatches* without = find_pair(*plain.active_chunk(), a, b);
        ASSERT_NE(without, nullptr);
        ASSERT_NE(with_mask, nullptr) << a << "," << b;
        EXPECT_GE(with_mask->matches.size(), 30U);
        EXPECT_LE(with_mask->matches.size(), without->matches.size());
    }
}

TEST(Masks, AllMaskedCameraSkipped) {
    Document document = make_scene_document();
    Chunk& chunk = *document.active_chunk();
    chunk.set_mask(window_mask(0, 0, 0, kWidth, kHeight));
    chunk.set_mask(window_mask(1, 0, 0, kWidth, kHeight));
    chunk.set_mask(window_mask(2, 0, 0, 0, 0));  // nothing kept: 100 % masked
    run_match(document);

    EXPECT_EQ(chunk.tie_points().find_by_camera(2), nullptr);
    EXPECT_NE(chunk.tie_points().find_by_camera(0), nullptr);
    EXPECT_NE(find_pair(chunk, 0, 1), nullptr);
    for (const PairMatches& pair : chunk.tie_points().matches) {
        EXPECT_NE(pair.camera_a, 2);
        EXPECT_NE(pair.camera_b, 2);
    }
}

TEST(Masks, FlagsRespected) {
    Document plain = make_scene_document();
    run_match(plain);

    Document flag_off = make_scene_document();
    add_window_masks(flag_off);
    run_match(flag_off, /*apply_masks=*/false);
    EXPECT_EQ(total_keypoints(*flag_off.active_chunk()), total_keypoints(*plain.active_chunk()));

    Document meta_off = make_scene_document();
    add_window_masks(meta_off);
    MaskApplication application = default_mask_application(meta_off.active_chunk()->meta());
    EXPECT_TRUE(application.matching);
    EXPECT_FALSE(application.mesh);
    application.matching = false;
    write_mask_application(meta_off.active_chunk()->meta(), application);
    EXPECT_EQ(default_mask_application(meta_off.active_chunk()->meta()), application);
    run_match(meta_off);
    EXPECT_EQ(total_keypoints(*meta_off.active_chunk()), total_keypoints(*plain.active_chunk()));

    // filter_mask removes matches near the window edge and never adds any.
    Document unfiltered = make_scene_document();
    add_window_masks(unfiltered);
    run_match(unfiltered);
    Document filtered = make_scene_document();
    add_window_masks(filtered);
    run_match(filtered, true, true);
    const Chunk& chunk = *filtered.active_chunk();
    for (const PairMatches& pair : chunk.tie_points().matches) {
        const PairMatches* before =
            find_pair(*unfiltered.active_chunk(), pair.camera_a, pair.camera_b);
        ASSERT_NE(before, nullptr);
        EXPECT_LE(pair.matches.size(), before->matches.size());
        const KeypointSet& set_a = *chunk.tie_points().find_by_camera(pair.camera_a);
        const KeypointSet& set_b = *chunk.tie_points().find_by_camera(pair.camera_b);
        for (const KeypointMatch& m : pair.matches) {
            const Keypoint& ka = set_a.keypoints[m.index_a];
            const Keypoint& kb = set_b.keypoints[m.index_b];
            EXPECT_FALSE(mask::keypoint_near_mask_boundary(*chunk.find_mask(pair.camera_a), static_cast<double>(ka.x),
                                                           static_cast<double>(ka.y), kWidth, kHeight));
            EXPECT_FALSE(mask::keypoint_near_mask_boundary(*chunk.find_mask(pair.camera_b), static_cast<double>(kb.x),
                                                           static_cast<double>(kb.y), kWidth, kHeight));
        }
    }
}

TEST(Masks, BoundaryRingFlagsOnlyNearEdge) {
    // Columns x >= 50 are used; the edge lies between x = 49 and x = 50.
    Mask mask;
    mask.width = 100;
    mask.height = 20;
    mask.data.assign(2000, 0);
    for (int y = 0; y < 20; ++y) {
        for (int x = 50; x < 100; ++x) mask.data[static_cast<std::size_t>(y * 100 + x)] = 255;
    }
    for (int x = 0; x < 100; ++x) {
        const bool expected = x >= 48 && x <= 51;
        EXPECT_EQ(mask::near_mask_boundary(mask, x, 10, 2), expected) << "x=" << x;
    }
    // The bitmap border is not a mask edge.
    EXPECT_FALSE(mask::near_mask_boundary(mask, 0, 0, 2));
    EXPECT_FALSE(mask::near_mask_boundary(mask, 99, 19, 2));
    // Inverted polarity gives the same boundary.
    mask.invert = true;
    EXPECT_TRUE(mask::near_mask_boundary(mask, 49, 10, 2));
    EXPECT_FALSE(mask::near_mask_boundary(mask, 30, 10, 2));
}

}  // namespace
}  // namespace alphashape
