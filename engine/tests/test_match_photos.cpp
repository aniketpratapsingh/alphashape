// test_match_photos.cpp -- end-to-end tests for the MatchPhotos task.
//
// These are the real check of the pixel convention: they run AddPhotos and
// MatchPhotos on the three rendered scene fixtures, then compare the relative
// pose recovered from the STORED matches against the ground truth in
// data/scene_truth.json. If keypoint_to_pixel's +0.5 shift or the camera axes
// were wrong, the recovered rotation or translation direction would drift.
//
// The fixtures and their truth file are produced by data/make_scene_fixtures.py;
// the truth file has a fixed structure for which a tiny hand parser is enough.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

#if defined(ALPHASHAPE_HAVE_OPENMP)
#include <omp.h>
#endif

#include "base/utils/error.hpp"
#include "common/algorithm/feature/detect_features_task.hpp"
#include "common/algorithm/match/hamming_matcher.hpp"
#include "common/algorithm/match/match_photos_task.hpp"
#include "common/algorithm/sfm/essential.hpp"
#include "common/algorithm/sfm/estimated_lens_graph.hpp"
#include "common/algorithm/sfm/fundamental.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/io/project_io.hpp"
#include "common/tasks/registry.hpp"
#include "image/io/image_io.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

#ifdef ALPHASHAPE_DATA_DIR
const fs::path kDataDir = ALPHASHAPE_DATA_DIR;
#else
const fs::path kDataDir = fs::path(__FILE__).parent_path().parent_path() / "data";
#endif

std::string fixture(const std::string& name) { return (kDataDir / name).string(); }

/// Our threshold is 2.0 px; on the square 500 px focal length fixture this is
/// 2/500 rad. The test uses the same value so it re-verifies the stored inliers.
double scene_threshold_rad() { return 2.0 / 500.0; }

/// Same deterministic per-pair seed the task uses.
std::uint64_t pair_seed_for(std::int32_t camera_a, std::int32_t camera_b) {
    std::uint64_t x = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(camera_a)) << 32) |
                      static_cast<std::uint64_t>(static_cast<std::uint32_t>(camera_b));
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

// ---------------------------------------------------------------------------
// Minimal parser for data/scene_truth.json's "pairs" array. Each object holds
// i, j (ints) then R (9 doubles, row-major) then t (3 doubles), in that key
// order, so per object there are exactly 14 numbers. No nested braces occur, so
// an object ends at the first '}' after its '{'.
// ---------------------------------------------------------------------------
struct TruthPair {
    std::int32_t i = -1;
    std::int32_t j = -1;
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
};

std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open " + path);
    }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

std::vector<double> numbers_in(const std::string& text) {
    std::vector<double> numbers;
    std::size_t i = 0;
    while (i < text.size()) {
        const char c = text[i];
        if (c == '-' || (c >= '0' && c <= '9')) {
            char* end = nullptr;
            const double value = std::strtod(text.c_str() + i, &end);
            if (end != text.c_str() + i) {
                numbers.push_back(value);
                i = static_cast<std::size_t>(end - text.c_str());
                continue;
            }
        }
        ++i;
    }
    return numbers;
}

std::vector<TruthPair> parse_truth_pairs() {
    const std::string json = read_text_file(fixture("scene_truth.json"));
    const std::size_t pairs_at = json.find("\"pairs\"");
    if (pairs_at == std::string::npos) {
        throw std::runtime_error("scene_truth.json has no 'pairs' array");
    }
    std::vector<TruthPair> pairs;
    std::size_t pos = json.find('[', pairs_at);
    while (pos != std::string::npos) {
        const std::size_t open = json.find('{', pos);
        if (open == std::string::npos) break;
        const std::size_t close = json.find('}', open);
        if (close == std::string::npos) break;
        const std::vector<double> n = numbers_in(json.substr(open, close - open));
        if (n.size() != 14) {
            throw std::runtime_error("unexpected number count in a truth pair");
        }
        TruthPair pair;
        pair.i = static_cast<std::int32_t>(std::lround(n[0]));
        pair.j = static_cast<std::int32_t>(std::lround(n[1]));
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                pair.R(r, c) = n[2 + static_cast<std::size_t>(r * 3 + c)];
            }
        }
        pair.t = Eigen::Vector3d(n[11], n[12], n[13]);
        pairs.push_back(pair);
        pos = json.find('{', close);
    }
    return pairs;
}

/// Rotation angle of R in degrees.
double rotation_error_deg(const Eigen::Matrix3d& a, const Eigen::Matrix3d& b) {
    const double tr = (a.transpose() * b).trace();
    return std::acos(std::max(-1.0, std::min(1.0, (tr - 1.0) * 0.5))) * 180.0 / 3.14159265358979323846;
}

/// Angle between the two (unit) translation directions, in degrees.
double direction_error_deg(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
    const double d = std::abs(a.normalized().dot(b.normalized()));
    return std::acos(std::max(-1.0, std::min(1.0, d))) * 180.0 / 3.14159265358979323846;
}

const std::vector<std::string>& scene_files() {
    static const std::vector<std::string> files = {
        fixture("scene_0.jpg"), fixture("scene_1.jpg"), fixture("scene_2.jpg")};
    return files;
}

/// A fresh document with the given photos imported through AddPhotos.
Document make_document(const std::vector<std::string>& files) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    Params params = make_params(builtin_registry().require("AddPhotos"));
    params.set("filenames", ParamValue{files});
    run_task(builtin_registry(), document, "AddPhotos", params);
    return document;
}

/// A fresh document with the three scene photos imported through AddPhotos.
Document make_scene_document() { return make_document(scene_files()); }

/// Run MatchPhotos with the fixture-appropriate keypoint cap. Extra key/value
/// overrides are applied on top of the defaults.
void run_match_photos(Document& document, std::int64_t keypoint_limit_per_mpx = 10000) {
    Params params = make_params(builtin_registry().require("MatchPhotos"));
    params.set("keypoint_limit_per_mpx", keypoint_limit_per_mpx);
    run_task(builtin_registry(), document, "MatchPhotos", params);
}

const PairMatches* find_pair(const Chunk& chunk, std::int32_t a, std::int32_t b) {
    for (const PairMatches& pair : chunk.tie_points().matches) {
        if (pair.camera_a == a && pair.camera_b == b) return &pair;
    }
    return nullptr;
}

const KeypointSet* set_for(const Chunk& chunk, std::int32_t camera_id) {
    return chunk.tie_points().find_by_camera(camera_id);
}

/// The calibration of the sensor a camera uses.
const Calibration& calibration_for(const Chunk& chunk, std::int32_t camera_id) {
    for (const Camera& camera : chunk.cameras()) {
        if (camera.id == camera_id) {
            return chunk.sensors()[static_cast<std::size_t>(camera.sensor_id)].calibration;
        }
    }
    throw std::runtime_error("no camera " + std::to_string(camera_id));
}

/// Rebuild the bearings of one stored pair from the chunk's keypoint sets and
/// run the same RANSAC the task ran, returning the recovered pose.
sfm::EssentialResult recover_pose(const Chunk& chunk, const PairMatches& pair) {
    const KeypointSet& set_a = *set_for(chunk, pair.camera_a);
    const KeypointSet& set_b = *set_for(chunk, pair.camera_b);
    const Calibration& cal_a = calibration_for(chunk, pair.camera_a);
    const Calibration& cal_b = calibration_for(chunk, pair.camera_b);

    std::vector<Eigen::Vector3d> b_a;
    std::vector<Eigen::Vector3d> b_b;
    for (const KeypointMatch& m : pair.matches) {
        b_a.push_back(cal_a.unproject(keypoint_to_pixel(set_a.keypoints[m.index_a])));
        b_b.push_back(cal_b.unproject(keypoint_to_pixel(set_b.keypoints[m.index_b])));
    }
    sfm::RansacOptions options;
    options.threshold_rad = scene_threshold_rad();
    return sfm::estimate_essential_ransac(b_a, b_b, options);
}

/// A scratch directory removed on destruction.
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

TEST(MatchPhotos, ProducesAllThreePairsWithEnoughInliers) {
    Document document = make_scene_document();
    run_match_photos(document);
    const Chunk& chunk = *document.active_chunk();

    ASSERT_EQ(chunk.tie_points().matches.size(), 3U);
    const std::vector<std::pair<std::int32_t, std::int32_t>> expected = {{0, 1}, {0, 2}, {1, 2}};
    for (const auto& [a, b] : expected) {
        const PairMatches* pair = find_pair(chunk, a, b);
        ASSERT_NE(pair, nullptr) << "missing pair " << a << "," << b;
        EXPECT_GE(pair->matches.size(), 50U) << "pair " << a << "," << b << " has too few inliers";
        for (std::size_t k = 1; k < pair->matches.size(); ++k) {
            EXPECT_LT(pair->matches[k - 1].index_a, pair->matches[k].index_a)
                << "pair matches are not sorted by index_a";
        }
    }
}

// The lens focal length is only a default guess when the EXIF carries no
// sensor size and no 35 mm equivalent. The pair check must still verify the
// scene's correspondences: an essential-matrix check with the wrong focal and
// the 2 px threshold rejects them as soon as the pair has relative rotation.
TEST(MatchPhotos, VerifiesPairsWithAWrongFocalSeed) {
    Document document = make_scene_document();
    Chunk& chunk = *document.active_chunk();
    ASSERT_EQ(chunk.sensors().size(), 1U);
    const double true_focal = chunk.sensors()[0].calibration.f;
    chunk.sensors()[0].calibration.f = true_focal * 1.6;
    // Mark the camera the way AddPhotos marks an unknown-lens fallback.
    ASSERT_EQ(chunk.cameras().size(), 3U);
    for (Camera& camera : chunk.cameras()) {
        camera.meta.set("image/focal_estimated", "1");
    }

    run_match_photos(document);
    ASSERT_EQ(chunk.tie_points().matches.size(), 3U);
    for (const PairMatches& pair : chunk.tie_points().matches) {
        EXPECT_GE(pair.matches.size(), 50U)
            << "pair " << pair.camera_a << "," << pair.camera_b
            << " has too few inliers under a wrong focal seed";
    }
}

// A calibrated sensor (no image/focal_estimated marker) keeps the historical
// essential-matrix verification. Reproduce the essential branch's inlier set
// with the same seed and threshold and require the stored matches to equal it
// exactly; the fundamental-matrix inlier set on the same putative matches is
// different, so taking that branch would fail this comparison.
TEST(MatchPhotos, CalibratedSensorKeepsTheEssentialCheck) {
    Document document = make_scene_document();
    Chunk& chunk = *document.active_chunk();
    ASSERT_EQ(chunk.sensors().size(), 1U);
    const double true_focal = chunk.sensors()[0].calibration.f;
    chunk.sensors()[0].calibration.f = true_focal * 1.6;
    for (const Camera& camera : chunk.cameras()) {
        EXPECT_EQ(camera.meta.find("image/focal_estimated"), nullptr);
    }

    run_match_photos(document);
    ASSERT_EQ(chunk.tie_points().matches.size(), 3U);
    bool any_fundamental_differs = false;
    for (const PairMatches& pair : chunk.tie_points().matches) {
        const KeypointSet& set_a = *set_for(chunk, pair.camera_a);
        const KeypointSet& set_b = *set_for(chunk, pair.camera_b);
        const Calibration& cal_a = calibration_for(chunk, pair.camera_a);
        const Calibration& cal_b = calibration_for(chunk, pair.camera_b);
        const std::vector<KeypointMatch> putative =
            match::match_descriptors(set_a.descriptors, set_b.descriptors, match::MatchOptions{});
        std::vector<Eigen::Vector3d> b_a, b_b;
        for (const KeypointMatch& m : putative) {
            b_a.push_back(cal_a.unproject(keypoint_to_pixel(set_a.keypoints[m.index_a])));
            b_b.push_back(cal_b.unproject(keypoint_to_pixel(set_b.keypoints[m.index_b])));
        }
        sfm::RansacOptions options;
        options.threshold_rad = 2.0 / std::sqrt(cal_a.f * cal_b.f);
        options.seed = pair_seed_for(pair.camera_a, pair.camera_b);
        const sfm::EssentialResult essential =
            sfm::estimate_essential_ransac(b_a, b_b, options);
        ASSERT_TRUE(essential.success);
        std::vector<KeypointMatch> expected;
        for (std::size_t k = 0; k < putative.size(); ++k) {
            if (essential.inliers[k] != 0) {
                expected.push_back(putative[k]);
            }
        }
        std::sort(expected.begin(), expected.end(),
                  [](const KeypointMatch& x, const KeypointMatch& y) {
                      return x.index_a < y.index_a;
                  });
        ASSERT_EQ(expected.size(), pair.matches.size()) << "pair " << pair.camera_a << ","
                                                       << pair.camera_b;
        for (std::size_t k = 0; k < expected.size(); ++k) {
            EXPECT_EQ(expected[k].index_a, pair.matches[k].index_a);
            EXPECT_EQ(expected[k].index_b, pair.matches[k].index_b);
        }

        // Show the fundamental branch would select a different set here.
        std::vector<std::size_t> order(putative.size());
        for (std::size_t k = 0; k < order.size(); ++k) order[k] = k;
        std::vector<int> distance(putative.size(), 0);
        for (std::size_t k = 0; k < putative.size(); ++k) {
            distance[k] = match::hamming(set_a.descriptors[putative[k].index_a],
                                         set_b.descriptors[putative[k].index_b]);
        }
        std::sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) {
            if (distance[x] != distance[y]) return distance[x] < distance[y];
            return x < y;
        });
        std::vector<Eigen::Vector2d> px_a(putative.size()), px_b(putative.size());
        for (std::size_t k = 0; k < order.size(); ++k) {
            const KeypointMatch& m = putative[order[k]];
            px_a[k] = keypoint_to_pixel(set_a.keypoints[m.index_a]);
            px_b[k] = keypoint_to_pixel(set_b.keypoints[m.index_b]);
        }
        sfm::FundamentalOptions foptions;
        foptions.threshold_px = std::max(
            estimated_lens_epipolar_threshold_px(cal_a.width, cal_a.height),
            estimated_lens_epipolar_threshold_px(cal_b.width, cal_b.height));
        foptions.seed = pair_seed_for(pair.camera_a, pair.camera_b);
        foptions.progressive = true;
        const sfm::FundamentalResult fundamental =
            sfm::estimate_fundamental_ransac(px_a, px_b, foptions);
        std::vector<KeypointMatch> f_expected;
        for (std::size_t k = 0; k < order.size(); ++k) {
            if (fundamental.inliers[k] != 0) f_expected.push_back(putative[order[k]]);
        }
        std::sort(f_expected.begin(), f_expected.end(),
                  [](const KeypointMatch& x, const KeypointMatch& y) {
                      return x.index_a < y.index_a;
                  });
        if (f_expected.size() != expected.size() ||
            !std::equal(f_expected.begin(), f_expected.end(), expected.begin(),
                        [](const KeypointMatch& x, const KeypointMatch& y) {
                            return x.index_a == y.index_a && x.index_b == y.index_b;
                        })) {
            any_fundamental_differs = true;
        }
    }
    EXPECT_TRUE(any_fundamental_differs)
        << "the fixture must distinguish the essential and fundamental branches";
}

TEST(MatchPhotos, RecoveredPoseMatchesGroundTruth) {
    Document document = make_scene_document();
    run_match_photos(document);
    const Chunk& chunk = *document.active_chunk();

    const std::vector<TruthPair> truth = parse_truth_pairs();
    ASSERT_EQ(truth.size(), 3U);

    for (const TruthPair& gt : truth) {
        const PairMatches* pair = find_pair(chunk, gt.i, gt.j);
        ASSERT_NE(pair, nullptr) << "missing pair " << gt.i << "," << gt.j;
        const sfm::EssentialResult res = recover_pose(chunk, *pair);
        ASSERT_TRUE(res.success) << "RANSAC failed on pair " << gt.i << "," << gt.j;
        const double rot = rotation_error_deg(res.pose.R, gt.R);
        const double dir = direction_error_deg(res.pose.t, gt.t);
        EXPECT_LT(rot, 1.0) << "pair " << gt.i << "," << gt.j << " rotation error " << rot << " deg";
        EXPECT_LT(dir, 3.0) << "pair " << gt.i << "," << gt.j << " translation error " << dir
                            << " deg";
    }
}

TEST(MatchPhotos, TracksAreConsistentWithThreeViewCoverage) {
    Document document = make_scene_document();
    run_match_photos(document);
    const Chunk& chunk = *document.active_chunk();
    const auto& tracks = chunk.tie_points().tracks;
    ASSERT_FALSE(tracks.empty());

    std::size_t three_view = 0;
    for (const Track& track : tracks) {
        EXPECT_GE(track.observations.size(), 2U);
        for (std::size_t k = 0; k < track.observations.size(); ++k) {
            const Observation& obs = track.observations[k];
            const KeypointSet* set = set_for(chunk, obs.camera_id);
            ASSERT_NE(set, nullptr) << "track observes a camera with no keypoint set";
            EXPECT_LT(obs.keypoint_index, set->keypoints.size());
            if (k > 0) {
                EXPECT_LT(track.observations[k - 1].camera_id, obs.camera_id)
                    << "track observations are not sorted by camera";
            }
        }
        if (track.observations.size() == 3) {
            ++three_view;
        }
        // Every observation must be corroborated by a stored pair match with
        // some other observation of the same track.
        for (std::size_t k = 0; k < track.observations.size(); ++k) {
            bool linked = false;
            for (std::size_t l = 0; l < track.observations.size() && !linked; ++l) {
                if (l == k) continue;
                const Observation& o1 = track.observations[k];
                const Observation& o2 = track.observations[l];
                const std::int32_t lo = std::min(o1.camera_id, o2.camera_id);
                const std::int32_t hi = std::max(o1.camera_id, o2.camera_id);
                const PairMatches* pair = find_pair(chunk, lo, hi);
                if (pair == nullptr) continue;
                const std::uint32_t ia =
                    o1.camera_id == lo ? o1.keypoint_index : o2.keypoint_index;
                const std::uint32_t ib =
                    o1.camera_id == lo ? o2.keypoint_index : o1.keypoint_index;
                for (const KeypointMatch& m : pair->matches) {
                    if (m.index_a == ia && m.index_b == ib) {
                        linked = true;
                        break;
                    }
                }
            }
            EXPECT_TRUE(linked) << "a track observation is not backed by any stored pair match";
        }
    }
    EXPECT_GE(three_view, 20U) << "only " << three_view << " tracks have three observations";
}

TEST(MatchPhotos, IsDeterministicAcrossRuns) {
    Document first = make_scene_document();
    run_match_photos(first);
    Document second = make_scene_document();
    run_match_photos(second);
    EXPECT_TRUE(first.active_chunk()->tie_points() == second.active_chunk()->tie_points());
}

// The eight-image sequence exercises many candidate pairs and a wide spread of
// RANSAC inlier counts, which is where the JD/refit path in
// fit_essential_linear used to read uninitialised memory (an A sized to the
// input but filled only up to the inlier row count). That made each pair's
// inlier set depend on the process, so running the whole pipeline under one
// thread and then eight threads must now agree exactly.
TEST(MatchPhotos, SequenceIsDeterministicAcrossThreadCounts) {
#if defined(ALPHASHAPE_HAVE_OPENMP)
    const std::vector<std::string> files = {
        fixture("seq_0.jpg"), fixture("seq_1.jpg"), fixture("seq_2.jpg"), fixture("seq_3.jpg"),
        fixture("seq_4.jpg"), fixture("seq_5.jpg"), fixture("seq_6.jpg"), fixture("seq_7.jpg")};
    const auto run = [&files]() {
        Document document;
        Chunk& chunk = document.workspace().add_chunk("Chunk 1");
        document.set_active_chunk_id(chunk.id());
        Params add = make_params(builtin_registry().require("AddPhotos"));
        add.set("filenames", ParamValue{files});
        run_task(builtin_registry(), document, "AddPhotos", add);
        run_match_photos(document, 10000);
        return document.active_chunk()->tie_points();
    };

    omp_set_num_threads(1);
    const TiePoints single = run();
    omp_set_num_threads(8);
    const TiePoints multi = run();
    omp_set_num_threads(omp_get_max_threads());

    EXPECT_FALSE(single.matches.empty());
    EXPECT_TRUE(single == multi) << "tie points differ between 1-thread and 8-thread runs";
#else
    GTEST_SKIP() << "OpenMP not available";
#endif
}

TEST(MatchPhotos, ResetMatchesControlsReuseAndRecomputation) {
    Document document = make_scene_document();
    run_match_photos(document);
    const TiePoints first = document.active_chunk()->tie_points();

    // reset_matches=false with no new pairs: nothing changes.
    Params again = make_params(builtin_registry().require("MatchPhotos"));
    again.set("keypoint_limit_per_mpx", std::int64_t{10000});
    run_task(builtin_registry(), document, "MatchPhotos", again);
    EXPECT_TRUE(document.active_chunk()->tie_points() == first);

    // reset_matches=true recomputes from scratch: the same result as the first run.
    Params reset = make_params(builtin_registry().require("MatchPhotos"));
    reset.set("keypoint_limit_per_mpx", std::int64_t{10000});
    reset.set("reset_matches", true);
    run_task(builtin_registry(), document, "MatchPhotos", reset);
    EXPECT_TRUE(document.active_chunk()->tie_points() == first);
}

TEST(MatchPhotos, InvalidParamsThrowAndLeaveTheChunkUnchanged) {
    Document document = make_scene_document();
    const Chunk before = *document.active_chunk();

    Params bad_mode = make_params(builtin_registry().require("MatchPhotos"));
    bad_mode.set("reference_preselection_mode", std::string("bogus"));
    EXPECT_THROW(run_task(builtin_registry(), document, "MatchPhotos", bad_mode), ValueError);
    EXPECT_TRUE(*document.active_chunk() == before);

    Params bad_neighbors = make_params(builtin_registry().require("MatchPhotos"));
    bad_neighbors.set("reference_preselection_neighbors", std::int64_t{0});
    EXPECT_THROW(run_task(builtin_registry(), document, "MatchPhotos", bad_neighbors), ValueError);
    EXPECT_TRUE(*document.active_chunk() == before);
}

TEST(MatchPhotos, ProjectRoundTripsAfterMatching) {
    Document document = make_scene_document();
    run_match_photos(document);
    const Chunk before = *document.active_chunk();

    TempDir dir("alphashape_match_photos_roundtrip");
    const std::string project = dir.file("proj.psx");
    document.set_path(project);
    ProjectIO::save(document, project);
    auto reloaded = ProjectIO::load(project);

    ASSERT_NE(reloaded->active_chunk(), nullptr);
    EXPECT_TRUE(*reloaded->active_chunk() == before);
}

TEST(MatchPhotos, RecordsAllEightParamsInMeta) {
    Document document = make_scene_document();
    run_match_photos(document);
    const Meta& meta = document.active_chunk()->meta();
    const std::vector<std::string> keys = {
        "keypoint_limit",          "keypoint_limit_per_mpx",         "tiepoint_limit",
        "generic_preselection",    "reference_preselection",         "reference_preselection_mode",
        "reference_preselection_neighbors", "reset_matches"};
    for (const std::string& key : keys) {
        EXPECT_NE(meta.find("MatchPhotos/" + key), nullptr) << "missing MatchPhotos/" << key;
    }
}

// A reused keypoint set from an older detector carries no cull-state meta:
// MatchPhotos that re-detects only the missing cameras must record "unknown"
// rather than falsely recording "0".
TEST(MatchPhotos, ReusedKeypointsWithoutCullMetaRecordUnknownState) {
    Document document = make_scene_document();
    run_match_photos(document);
    Chunk& chunk = *document.active_chunk();
    std::vector<KeypointSet> kept;
    for (KeypointSet& set : chunk.tie_points().keypoint_sets) {
        if (set.camera_id == 0) kept.push_back(std::move(set));
    }
    ASSERT_EQ(kept.size(), 1U);
    chunk.tie_points().keypoint_sets = std::move(kept);
    auto& items = chunk.meta().items;
    items.erase(std::remove_if(items.begin(), items.end(),
                               [](const std::pair<std::string, std::string>& item) {
                                   return item.first == "DetectFeatures/spatial_cull/active";
                               }),
                items.end());

    run_match_photos(document);
    const std::string* state = chunk.meta().find("DetectFeatures/spatial_cull/active");
    ASSERT_NE(state, nullptr);
    EXPECT_EQ(*state, "unknown");
}

}  // namespace
}  // namespace alphashape


namespace alphashape {
namespace {

// Re-running detection replaces keypoint sets, which invalidates every stored
// keypoint index. DetectFeatures must drop the stale matches and tracks rather
// than leave them pointing at the wrong keypoints.
TEST(MatchPhotos, RedetectingFeaturesDropsStaleMatchesAndTracks) {
    Document document = make_scene_document();
    run_match_photos(document);
    ASSERT_FALSE(document.active_chunk()->tie_points().matches.empty());

    Params detect = make_params(builtin_registry().require("DetectFeatures"));
    detect.set("keypoint_limit_per_mpx", std::int64_t{5000});
    run_task(builtin_registry(), document, "DetectFeatures", detect);
    EXPECT_TRUE(document.active_chunk()->tie_points().matches.empty());
    EXPECT_TRUE(document.active_chunk()->tie_points().tracks.empty());

    run_match_photos(document);
    EXPECT_EQ(document.active_chunk()->tie_points().matches.size(), 3U);
}

TEST(MatchPhotos, DetectionConcurrencyFollowsTheMemoryBudget) {
    const double twenty_mp = 20.0e6;
    const double per_image = twenty_mp * kDetectionBytesPerPixel;
    // A 16 GB machine's task budget (60 %): half of it holds three 20 MP scale spaces.
    const auto budget = static_cast<std::uint64_t>(0.6 * 16.0e9);
    const int fitting = static_cast<int>(kDetectionBudgetShare * static_cast<double>(budget) / per_image);
    EXPECT_EQ(fitting, 3);
    EXPECT_EQ(detection_concurrency(10, twenty_mp, budget), 3);
    EXPECT_EQ(detection_concurrency(2, twenty_mp, budget), 2);  // fewer threads than fit
    EXPECT_EQ(detection_concurrency(10, twenty_mp, 0), 10);     // unknown budget: no cap
    EXPECT_EQ(detection_concurrency(10, 0.0, budget), 10);      // unknown size: no cap
    EXPECT_EQ(detection_concurrency(10, twenty_mp, 1000), 1);   // never below one
    EXPECT_EQ(detection_concurrency(0, twenty_mp, budget), 1);
}

// Capping how many images are detected at once changes the schedule only:
// every image is still detected on its own, so the tie points are identical.
TEST(MatchPhotos, DetectionUnderATightBudgetGivesTheSameTiePoints) {
    const char* previous = std::getenv("ALPHASHAPE_MEMORY_BUDGET_MB");
    const std::string saved = previous != nullptr ? previous : "";
    Document unlimited = make_scene_document();
    run_match_photos(unlimited);
#if defined(_WIN32)
    _putenv_s("ALPHASHAPE_MEMORY_BUDGET_MB", "1");
#else
    setenv("ALPHASHAPE_MEMORY_BUDGET_MB", "1", 1);
#endif
    Document tight = make_scene_document();
    run_match_photos(tight);
    if (previous != nullptr) {
#if defined(_WIN32)
        _putenv_s("ALPHASHAPE_MEMORY_BUDGET_MB", saved.c_str());
#else
        setenv("ALPHASHAPE_MEMORY_BUDGET_MB", saved.c_str(), 1);
#endif
    } else {
#if defined(_WIN32)
        _putenv_s("ALPHASHAPE_MEMORY_BUDGET_MB", "");
#else
        unsetenv("ALPHASHAPE_MEMORY_BUDGET_MB");
#endif
    }
    ASSERT_FALSE(unlimited.active_chunk()->tie_points().matches.empty());
    EXPECT_TRUE(unlimited.active_chunk()->tie_points() == tight.active_chunk()->tie_points());
}

// The estimated-lens epipolar threshold is a pixel value tied to the frame's
// longer side, not to the focal estimate: the shipped 0.0040 fraction is
// 19.6 px on a 4896 px frame (chosen from full-block/strip measurements; the
// corrected prior's angular value was 14.1 px and the historical effective
// value 23.5 px). The sparse-block re-verify caps it at 4 px and never loosens
// it for small frames.
TEST(MatchPhotos, EstimatedLensThresholdScalesWithImageSizeNotFocal) {
    EXPECT_NEAR(estimated_lens_epipolar_threshold_px(4896, 3672), 19.584, 1e-9);
    // Portrait-stored frame: the longer side is the height.
    EXPECT_NEAR(estimated_lens_epipolar_threshold_px(3672, 4896), 19.584, 1e-9);
    EXPECT_NEAR(estimated_lens_epipolar_threshold_px(480, 360), 1.92, 1e-9);
    EXPECT_NEAR(sparse_estimated_lens_epipolar_threshold_px(4896, 3672), 4.0, 1e-12);
    EXPECT_NEAR(sparse_estimated_lens_epipolar_threshold_px(3672, 4896), 4.0, 1e-12);
    EXPECT_NEAR(sparse_estimated_lens_epipolar_threshold_px(1000, 800), 4.0, 1e-12);
    // Never looser than the dense threshold on a small frame.
    EXPECT_NEAR(sparse_estimated_lens_epipolar_threshold_px(480, 360), 1.92, 1e-9);
}

// Boundary of the shared sparse-block predicate used by both MatchPhotos and
// the incremental builder: mean verified pair incidences per estimated camera
// below 8 is sparse; at 8 it is dense.
TEST(EstimatedLensGraph, SparsePredicateBoundary) {
    EXPECT_FALSE(estimated_lens_graph_is_sparse(0, 0));
    EXPECT_TRUE(estimated_lens_graph_is_sparse(79, 10));   // 7.9 per camera
    EXPECT_FALSE(estimated_lens_graph_is_sparse(80, 10));  // exactly 8
    EXPECT_TRUE(estimated_lens_graph_is_sparse(95, 12));
    EXPECT_FALSE(estimated_lens_graph_is_sparse(96, 12));
}

// Recompute a stored pair's estimated-lens fundamental inliers at `threshold_px`
// from the chunk's keypoint sets, using the same seed and ordering as the task.
std::vector<KeypointMatch> expected_estimated_matches(const Chunk& chunk,
                                                      const PairMatches& pair,
                                                      double threshold_px) {
    const KeypointSet& set_a = *set_for(chunk, pair.camera_a);
    const KeypointSet& set_b = *set_for(chunk, pair.camera_b);
    const std::vector<KeypointMatch> putative =
        match::match_descriptors(set_a.descriptors, set_b.descriptors, match::MatchOptions{});
    std::vector<std::size_t> order(putative.size());
    for (std::size_t k = 0; k < order.size(); ++k) order[k] = k;
    std::vector<int> distance(putative.size(), 0);
    for (std::size_t k = 0; k < putative.size(); ++k) {
        distance[k] = match::hamming(set_a.descriptors[putative[k].index_a],
                                     set_b.descriptors[putative[k].index_b]);
    }
    std::sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) {
        if (distance[x] != distance[y]) return distance[x] < distance[y];
        return x < y;
    });
    std::vector<Eigen::Vector2d> px_a(putative.size()), px_b(putative.size());
    for (std::size_t k = 0; k < order.size(); ++k) {
        const KeypointMatch& m = putative[order[k]];
        px_a[k] = keypoint_to_pixel(set_a.keypoints[m.index_a]);
        px_b[k] = keypoint_to_pixel(set_b.keypoints[m.index_b]);
    }
    sfm::FundamentalOptions options;
    options.threshold_px = threshold_px;
    options.seed = pair_seed_for(pair.camera_a, pair.camera_b);
    options.progressive = true;
    const sfm::FundamentalResult result =
        sfm::estimate_fundamental_ransac(px_a, px_b, options);
    std::vector<KeypointMatch> expected;
    for (std::size_t k = 0; k < order.size(); ++k) {
        if (result.inliers[k] != 0) expected.push_back(putative[order[k]]);
    }
    std::sort(expected.begin(), expected.end(),
              [](const KeypointMatch& x, const KeypointMatch& y) {
                  return x.index_a < y.index_a;
              });
    return expected;
}

// Three estimated-lens cameras have only three verified pairs, so the block is
// sparse and MatchPhotos must run the tight re-verify branch. Inflate the
// calibration dimensions to an 18 MP frame so the dense threshold (23.5 px)
// and the tight cap (4 px) differ; the stored matches must be the tight set.
TEST(MatchPhotos, SparseEstimatedLensBlockUsesTheTightReverify) {
    Document document = make_scene_document();
    Chunk& chunk = *document.active_chunk();
    for (Camera& camera : chunk.cameras()) {
        camera.meta.set("image/focal_estimated", "1");
    }
    chunk.sensors()[0].calibration.width = 4896;
    chunk.sensors()[0].calibration.height = 3672;

    run_match_photos(document);
    ASSERT_EQ(chunk.tie_points().matches.size(), 3U);
    EXPECT_TRUE(estimated_lens_graph_is_sparse(
        2U * chunk.tie_points().matches.size(), chunk.cameras().size()));
    const double loose = estimated_lens_epipolar_threshold_px(4896, 3672);
    const double tight = sparse_estimated_lens_epipolar_threshold_px(4896, 3672);
    bool loose_differs = false;
    for (const PairMatches& pair : chunk.tie_points().matches) {
        const std::vector<KeypointMatch> tight_expected =
            expected_estimated_matches(chunk, pair, tight);
        ASSERT_EQ(tight_expected.size(), pair.matches.size())
            << "pair " << pair.camera_a << "," << pair.camera_b;
        for (std::size_t k = 0; k < tight_expected.size(); ++k) {
            EXPECT_EQ(tight_expected[k].index_a, pair.matches[k].index_a);
            EXPECT_EQ(tight_expected[k].index_b, pair.matches[k].index_b);
        }
        if (expected_estimated_matches(chunk, pair, loose) != pair.matches) {
            loose_differs = true;
        }
    }
    EXPECT_TRUE(loose_differs)
        << "the fixture must distinguish the tight and loose thresholds";
}

// The tight re-verification runs its pairs in parallel into index-addressed
// slots, and the first pass batches four pairs per thread. Neither may change a
// result: run the sparse scene and the eight-image sequence (every camera an
// estimated lens, so both passes run) on 1, 2 and 8 threads, require identical
// tie points, and compare each sparse-scene pair with an independent serial
// recomputation at the tight cap.
TEST(MatchPhotos, SparseReverifyAndBatchingAreThreadCountIndependent) {
#if defined(ALPHASHAPE_HAVE_OPENMP)
    const double tight = sparse_estimated_lens_epipolar_threshold_px(4896, 3672);
    const auto run_scene = [tight](int threads, std::size_t& serial_mismatches) {
        omp_set_num_threads(threads);
        Document document = make_scene_document();
        Chunk& chunk = *document.active_chunk();
        for (Camera& camera : chunk.cameras()) camera.meta.set("image/focal_estimated", "1");
        chunk.sensors()[0].calibration.width = 4896;
        chunk.sensors()[0].calibration.height = 3672;
        run_match_photos(document);
        for (const PairMatches& pair : chunk.tie_points().matches) {
            const std::vector<KeypointMatch> expected =
                expected_estimated_matches(chunk, pair, tight);
            if (expected.size() != pair.matches.size()) {
                ++serial_mismatches;
                continue;
            }
            for (std::size_t k = 0; k < expected.size(); ++k) {
                if (expected[k].index_a != pair.matches[k].index_a ||
                    expected[k].index_b != pair.matches[k].index_b) {
                    ++serial_mismatches;
                    break;
                }
            }
        }
        return chunk.tie_points();
    };
    std::size_t mismatches = 0;
    const TiePoints one = run_scene(1, mismatches);
    const TiePoints two = run_scene(2, mismatches);
    const TiePoints eight = run_scene(8, mismatches);
    EXPECT_EQ(mismatches, 0U) << "a stored pair differs from the serial tight-cap recomputation";
    ASSERT_EQ(one.matches.size(), 3U);
    EXPECT_TRUE(estimated_lens_graph_is_sparse(2U * one.matches.size(), 3U))
        << "the scene must take the sparse re-verification path";
    EXPECT_TRUE(one == two);
    EXPECT_TRUE(one == eight);

    const std::vector<std::string> files = {
        fixture("seq_0.jpg"), fixture("seq_1.jpg"), fixture("seq_2.jpg"), fixture("seq_3.jpg"),
        fixture("seq_4.jpg"), fixture("seq_5.jpg"), fixture("seq_6.jpg"), fixture("seq_7.jpg")};
    const auto run_sequence = [&files](int threads) {
        omp_set_num_threads(threads);
        Document document;
        Chunk& chunk = document.workspace().add_chunk("Chunk 1");
        document.set_active_chunk_id(chunk.id());
        Params add = make_params(builtin_registry().require("AddPhotos"));
        add.set("filenames", ParamValue{files});
        run_task(builtin_registry(), document, "AddPhotos", add);
        for (Camera& camera : document.active_chunk()->cameras()) {
            camera.meta.set("image/focal_estimated", "1");
        }
        run_match_photos(document, 10000);
        return document.active_chunk()->tie_points();
    };
    const TiePoints sequence_one = run_sequence(1);
    const TiePoints sequence_two = run_sequence(2);
    const TiePoints sequence_eight = run_sequence(8);
    omp_set_num_threads(omp_get_max_threads());
    EXPECT_FALSE(sequence_one.matches.empty());
    EXPECT_TRUE(sequence_one == sequence_two);
    EXPECT_TRUE(sequence_one == sequence_eight);
#else
    GTEST_SKIP() << "OpenMP not available";
#endif
}

// A dense estimated-lens block keeps the image-size threshold and must not run
// the tight re-verify. The synthetic block has nine cameras on an arc, all 36
// pairs verified with 150 correspondences each: mean incidence is exactly 8
// (the dense side of the shared predicate boundary). Ten correspondences in
// one camera are shifted vertically by 12 px, so the loose 19.6 px threshold
// keeps them while the tight 4 px cap would drop them.
TEST(MatchPhotos, DenseEstimatedLensBlockKeepsTheImageSizeThreshold) {
    constexpr int kWidth = 4896;
    constexpr int kHeight = 3672;
    constexpr double kFocal = 3500.0;
    constexpr int kCameras = 9;
    constexpr int kPoints = 150;
    constexpr double kPi = 3.14159265358979323846;

    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    Sensor sensor;
    sensor.label = "synthetic";
    sensor.type = CameraType::Frame;
    sensor.width = kWidth;
    sensor.height = kHeight;
    sensor.calibration = Calibration::initial(CameraType::Frame, kWidth, kHeight, kFocal);
    chunk.sensors().push_back(sensor);
    const Calibration cal = chunk.sensors()[0].calibration;

    std::vector<Eigen::Matrix3d> rotations(static_cast<std::size_t>(kCameras));
    std::vector<Eigen::Vector3d> translations(static_cast<std::size_t>(kCameras));
    for (int i = 0; i < kCameras; ++i) {
        const double a = (-30.0 + 60.0 * static_cast<double>(i) / (kCameras - 1)) * kPi / 180.0;
        const Eigen::Vector3d centre = 15.0 * Eigen::Vector3d(std::sin(a), 0.0, std::cos(a));
        const Eigen::Vector3d forward = (-centre).normalized();
        const Eigen::Vector3d right = forward.cross(Eigen::Vector3d::UnitY()).normalized();
        const Eigen::Vector3d up = right.cross(forward);
        Eigen::Matrix3d R_wc;
        R_wc.col(0) = right;
        R_wc.col(1) = -up;
        R_wc.col(2) = forward;
        rotations[static_cast<std::size_t>(i)] = R_wc.transpose();
        translations[static_cast<std::size_t>(i)] = -R_wc.transpose() * centre;
        Camera camera;
        camera.id = i;
        camera.sensor_id = 0;
        camera.enabled = false;
        camera.meta.set("image/focal_estimated", "1");
        chunk.cameras().push_back(camera);
        auto frame = std::make_shared<Frame>("synthetic_" + std::to_string(i) + ".jpg",
                                             kWidth, kHeight);
        frame->set_id(i);
        frame->set_camera_id(i);
        chunk.frames().push_back(frame);
    }

    std::vector<Eigen::Vector3d> points;
    for (int ix = 0; ix < 5; ++ix) {
        for (int iy = 0; iy < 5; ++iy) {
            for (int iz = 0; iz < 6; ++iz) {
                points.emplace_back(-4.0 + 2.0 * ix, -4.0 + 2.0 * iy, -2.5 + 1.0 * iz);
            }
        }
    }
    ASSERT_EQ(points.size(), static_cast<std::size_t>(kPoints));
    // Reorder the grid so the first eight correspondences are not collinear:
    // progressive sampling starts on the first eight and a degenerate sample
    // would stop the search before it grows its pool.
    std::vector<Eigen::Vector3d> ordered(points.size());
    for (std::size_t p = 0; p < points.size(); ++p) {
        ordered[p] = points[(p * 53U + 7U) % points.size()];
    }
    points = std::move(ordered);

    for (int i = 0; i < kCameras; ++i) {
        KeypointSet set;
        set.camera_id = i;
        for (std::size_t p = 0; p < points.size(); ++p) {
            const Eigen::Vector3d p_cam =
                rotations[static_cast<std::size_t>(i)] * points[p] +
                translations[static_cast<std::size_t>(i)];
            ASSERT_GT(p_cam.z(), 0.0);
            Eigen::Vector2d px = cal.project(p_cam);
            if (i == kCameras - 1 && p >= 140) {
                px.y() += 12.0;  // outside the tight cap, inside the loose one
            }
            Keypoint keypoint;
            keypoint.x = static_cast<float>(px.x() - 0.5);
            keypoint.y = static_cast<float>(px.y() - 0.5);
            set.keypoints.push_back(keypoint);
            Descriptor descriptor;
            for (std::size_t b = 0; b < Descriptor::kBytes; ++b) {
                descriptor.bytes[b] = static_cast<std::uint8_t>((p + b) & 0xFFU);
            }
            set.descriptors.push_back(descriptor);
        }
        chunk.tie_points().keypoint_sets.push_back(std::move(set));
    }

    Params params = make_params(builtin_registry().require("MatchPhotos"));
    params.set("generic_preselection", false);
    params.set("reference_preselection", true);
    params.set("reference_preselection_mode", std::string("sequential"));
    params.set("reference_preselection_neighbors", std::int64_t{20});
    run_task(builtin_registry(), document, "MatchPhotos", params);

    ASSERT_EQ(chunk.tie_points().matches.size(), 36U);
    EXPECT_FALSE(estimated_lens_graph_is_sparse(
        2U * chunk.tie_points().matches.size(), chunk.cameras().size()))
        << "mean incidence is exactly 8, the dense side of the boundary";
    const double loose = estimated_lens_epipolar_threshold_px(kWidth, kHeight);
    const double tight = sparse_estimated_lens_epipolar_threshold_px(kWidth, kHeight);
    const PairMatches* pair = find_pair(chunk, 0, kCameras - 1);
    ASSERT_NE(pair, nullptr);
    const std::vector<KeypointMatch> loose_expected =
        expected_estimated_matches(chunk, *pair, loose);
    const std::vector<KeypointMatch> tight_expected =
        expected_estimated_matches(chunk, *pair, tight);
    ASSERT_EQ(loose_expected.size(), pair->matches.size())
        << "pair " << pair->camera_a << "," << pair->camera_b;
    EXPECT_EQ(tight_expected.size(), 140U) << "the tight cap must drop the 10 shifted matches";
    for (std::size_t k = 0; k < loose_expected.size(); ++k) {
        EXPECT_EQ(loose_expected[k].index_a, pair->matches[k].index_a);
        EXPECT_EQ(loose_expected[k].index_b, pair->matches[k].index_b);
    }
}

}  // namespace
}  // namespace alphashape
