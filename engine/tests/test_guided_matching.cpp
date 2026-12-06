// test_guided_matching.cpp -- guided matching (match/guided.*) and its
// MatchPhotos stage.
//
// The unit tests build a small synthetic scene whose keypoints, descriptors and
// triangulated tie points are known exactly. ImprovesArc runs the real pipeline
// on the 8-image arc fixture (seq_*.jpg) with a thinned initial match set.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/SVD>
#include <gtest/gtest.h>

#include "base/utils/portable_rng.hpp"
#include "common/algorithm/feature/detect_features_task.hpp"
#include "common/algorithm/feature/dog_detector.hpp"
#include "common/algorithm/match/guided.hpp"
#include "common/algorithm/match/tracks.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

#ifdef ALPHASHAPE_DATA_DIR
const fs::path kDataDir = ALPHASHAPE_DATA_DIR;
#else
const fs::path kDataDir = fs::path(__FILE__).parent_path().parent_path() / "data";
#endif

// ---------------------------------------------------------------------------
// Synthetic scene: three cameras on a rail (x = 0, 0.5, 1), all looking down +z.
// Tie point i is seen by cameras 0 and 1 (keypoint i); camera 2 is the target.
// ---------------------------------------------------------------------------
constexpr std::size_t kPoints = 40;

struct Scene {
    std::map<std::int32_t, match::GuidedCamera> cameras;
    std::vector<Eigen::Vector3d> points;
    std::vector<Descriptor> descriptors;
    std::vector<KeypointSet> sets;
    std::vector<Track> tracks;
    std::vector<PairMatches> matches;
};

Keypoint keypoint_at(const Eigen::Vector2d& pixel) {
    Keypoint kp;
    kp.x = static_cast<float>(pixel.x() - 0.5);  // keypoint_to_pixel adds 0.5 back
    kp.y = static_cast<float>(pixel.y() - 0.5);
    return kp;
}

Descriptor random_descriptor(std::mt19937_64& engine) {
    Descriptor d;
    for (std::uint8_t& byte : d.bytes) {
        byte = static_cast<std::uint8_t>(rng::index_below(engine, 256));
    }
    return d;
}

Eigen::Vector2d project_into(const Scene& scene, std::int32_t camera, const Eigen::Vector3d& p) {
    const match::GuidedCamera& cam = scene.cameras.at(camera);
    const Eigen::Matrix3d rotation = cam.pose.block<3, 3>(0, 0);
    const Eigen::Vector3d translation = cam.pose.block<3, 1>(0, 3);
    return cam.calibration.project(rotation * p + translation);
}

/// Cameras 0 and 1 observe every point; camera 2 starts with no keypoints.
Scene make_scene() {
    Scene scene;
    const Calibration calibration = Calibration::initial(CameraType::Frame, 1000, 800, 800.0);
    for (std::int32_t id = 0; id < 3; ++id) {
        match::GuidedCamera cam;
        cam.calibration = calibration;
        cam.pose(0, 3) = -0.5 * static_cast<double>(id);  // centre at x = 0.5 * id
        scene.cameras.emplace(id, cam);
    }
    std::mt19937_64 engine(11);
    scene.sets.resize(3);
    for (std::int32_t id = 0; id < 3; ++id) scene.sets[static_cast<std::size_t>(id)].camera_id = id;
    for (std::size_t i = 0; i < kPoints; ++i) {
        const double x = rng::uniform_real(engine, -1.0, 1.0);
        const double y = rng::uniform_real(engine, -1.0, 1.0);
        const double z = rng::uniform_real(engine, 5.0, 9.0);
        scene.points.emplace_back(x, y, z);
        scene.descriptors.push_back(random_descriptor(engine));
        for (std::int32_t id = 0; id < 2; ++id) {
            KeypointSet& set = scene.sets[static_cast<std::size_t>(id)];
            set.keypoints.push_back(keypoint_at(project_into(scene, id, scene.points.back())));
            set.descriptors.push_back(scene.descriptors.back());
        }
        Track track;
        track.observations = {Observation{0, static_cast<std::uint32_t>(i)},
                              Observation{1, static_cast<std::uint32_t>(i)}};
        track.point = scene.points.back();
        scene.tracks.push_back(track);
    }
    PairMatches pair;
    pair.camera_a = 0;
    pair.camera_b = 1;
    for (std::size_t i = 0; i < kPoints; ++i) {
        pair.matches.push_back(KeypointMatch{static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(i)});
    }
    scene.matches.push_back(pair);
    return scene;
}

match::GuidedOptions scene_options() {
    match::GuidedOptions options;
    options.min_track_len = 2;  // the synthetic tie points have two observations
    return options;
}

/// The (1, 2) pair of matches, or nullptr.
const PairMatches* pair_of(const std::vector<PairMatches>& matches, std::int32_t a, std::int32_t b) {
    for (const PairMatches& pair : matches) {
        if (pair.camera_a == a && pair.camera_b == b) return &pair;
    }
    return nullptr;
}

// ---------------------------------------------------------------------------

TEST(Guided, WindowRespected) {
    Scene scene = make_scene();
    std::mt19937_64 engine(5);
    KeypointSet& target = scene.sets[2];
    // Points 0..29 get a keypoint inside the window (up to 1.5 px off) plus a
    // distractor with an unrelated descriptor; points 30..39 only have a keypoint
    // with the right descriptor 30 px away, outside the 16 px window.
    for (std::size_t i = 0; i < kPoints; ++i) {
        Eigen::Vector2d pixel = project_into(scene, 2, scene.points[i]);
        if (i < 30) {
            Eigen::Vector2d near = pixel;
            near.x() += rng::uniform_real(engine, -1.5, 1.5);
            near.y() += rng::uniform_real(engine, -1.5, 1.5);
            target.keypoints.push_back(keypoint_at(near));
            target.descriptors.push_back(scene.descriptors[i]);
            target.keypoints.push_back(keypoint_at(pixel + Eigen::Vector2d(5.0, 4.0)));
            target.descriptors.push_back(random_descriptor(engine));
        } else {
            target.keypoints.push_back(keypoint_at(pixel + Eigen::Vector2d(30.0, 0.0)));
            target.descriptors.push_back(scene.descriptors[i]);
        }
    }

    const match::GuidedOptions options = scene_options();
    const match::GuidedResult result = match::guided_match(
        scene.tracks, scene.cameras, scene.sets, scene.matches, options, {}, Progress{});

    EXPECT_EQ(result.proposed, kPoints);
    EXPECT_EQ(result.accepted_local, 30U);
    EXPECT_EQ(result.accepted_projected, 0U);
    EXPECT_EQ(result.refilled, 0U);

    const PairMatches* pair = pair_of(scene.matches, 1, 2);
    ASSERT_NE(pair, nullptr);
    EXPECT_EQ(pair->matches.size(), 30U);
    for (const KeypointMatch& m : pair->matches) {
        ASSERT_LT(m.index_a, kPoints);
        ASSERT_LT(m.index_b, target.keypoints.size());
        const Eigen::Vector2d projected = project_into(scene, 2, scene.points[m.index_a]);
        const Eigen::Vector2d found = keypoint_to_pixel(target.keypoints[m.index_b]);
        EXPECT_LE((found - projected).norm(), options.window_px) << "track " << m.index_a;
        EXPECT_LT(m.index_a, 30U) << "a match was made outside the window";
    }
    // The pair stays sorted by index_a.
    EXPECT_TRUE(std::is_sorted(pair->matches.begin(), pair->matches.end(),
                               [](const KeypointMatch& x, const KeypointMatch& y) {
                                   return x.index_a < y.index_a;
                               }));
}

TEST(Guided, RefillAddsWhereEmpty) {
    Scene scene = make_scene();
    std::mt19937_64 engine(9);
    // Camera 2 has detected nothing near the tie points. The synthetic detector
    // reports, for the window centred on a tie point, the keypoint it "would
    // find" there (2 px off, true descriptor) and a decoy with another descriptor.
    std::size_t calls = 0;
    const match::WindowDetector detector = [&](std::int32_t camera,
                                               const match::WindowRect& rect) {
        ++calls;
        std::vector<match::WindowCandidate> out;
        EXPECT_EQ(camera, 2);
        const double cx = 0.5 * static_cast<double>(rect.x_min + rect.x_max);
        const double cy = 0.5 * static_cast<double>(rect.y_min + rect.y_max);
        for (std::size_t i = 0; i < kPoints; ++i) {
            const Eigen::Vector2d pixel = project_into(scene, 2, scene.points[i]);
            if (std::abs(pixel.x() - 0.5 - cx) > 0.01 || std::abs(pixel.y() - 0.5 - cy) > 0.01) {
                continue;
            }
            match::WindowCandidate truth;
            truth.keypoint = keypoint_at(pixel + Eigen::Vector2d(2.0, -1.0));
            truth.descriptor = scene.descriptors[i];
            out.push_back(truth);
            match::WindowCandidate decoy;
            decoy.keypoint = keypoint_at(pixel + Eigen::Vector2d(-9.0, 7.0));
            decoy.descriptor = random_descriptor(engine);
            out.push_back(decoy);
        }
        return out;
    };

    {
        // Refill off: the projections are tried, nothing is detected or matched.
        Scene off = scene;
        match::GuidedOptions options = scene_options();
        options.refill = false;
        const match::GuidedResult result = match::guided_match(
            off.tracks, off.cameras, off.sets, off.matches, options, detector, Progress{});
        EXPECT_EQ(result.proposed, kPoints);
        EXPECT_EQ(result.accepted_local + result.accepted_projected + result.refilled, 0U);
        EXPECT_EQ(calls, 0U);
        EXPECT_TRUE(off.sets[2].keypoints.empty());
    }

    // Two tie points can project a few pixels apart; a tiny duplicate radius keeps
    // this test about refilling, not about neighbouring windows.
    match::GuidedOptions refill_options = scene_options();
    refill_options.refill_min_distance_px = 0.5;
    const match::GuidedResult result = match::guided_match(
        scene.tracks, scene.cameras, scene.sets, scene.matches, refill_options, detector,
        Progress{});
    EXPECT_EQ(result.proposed, kPoints);
    EXPECT_EQ(result.accepted_local, 0U);
    EXPECT_EQ(result.accepted_projected, kPoints);
    EXPECT_EQ(result.refilled, kPoints);
    EXPECT_EQ(calls, kPoints);

    const KeypointSet& target = scene.sets[2];
    EXPECT_EQ(target.keypoints.size(), kPoints);
    EXPECT_TRUE(target.consistent());
    const PairMatches* pair = pair_of(scene.matches, 1, 2);
    ASSERT_NE(pair, nullptr);
    ASSERT_EQ(pair->matches.size(), kPoints);
    for (const KeypointMatch& m : pair->matches) {
        ASSERT_LT(m.index_b, target.keypoints.size());
        // The matched keypoint is the true one (descriptor of the same point).
        EXPECT_EQ(target.descriptors[m.index_b], scene.descriptors[m.index_a]);
    }
}

TEST(Guided, RefillIgnoresCandidateOnExistingKeypoint) {
    // A detected candidate within refill_min_distance_px of an existing keypoint
    // is a duplicate: the existing keypoint (which failed the descriptor test)
    // blocks it, so nothing is added.
    Scene scene = make_scene();
    std::mt19937_64 engine(21);
    KeypointSet& target = scene.sets[2];
    for (std::size_t i = 0; i < kPoints; ++i) {
        target.keypoints.push_back(keypoint_at(project_into(scene, 2, scene.points[i])));
        target.descriptors.push_back(random_descriptor(engine));  // wrong descriptor
    }
    std::size_t calls = 0;
    const match::WindowDetector detector = [&](std::int32_t, const match::WindowRect& rect) {
        ++calls;
        match::WindowCandidate c;
        c.keypoint.x = 0.5F * (rect.x_min + rect.x_max) + 1.0F;
        c.keypoint.y = 0.5F * (rect.y_min + rect.y_max);
        return std::vector<match::WindowCandidate>{c};
    };
    const std::size_t before = target.keypoints.size();
    const match::GuidedResult result = match::guided_match(
        scene.tracks, scene.cameras, scene.sets, scene.matches, scene_options(), detector,
        Progress{});
    EXPECT_EQ(result.accepted_local + result.accepted_projected, 0U);
    EXPECT_EQ(result.refilled, 0U);
    EXPECT_EQ(scene.sets[2].keypoints.size(), before);
}

TEST(Guided, WrongMatchIsRejectedBy3dCheck) {
    // The window holds a keypoint with the right descriptor but 12 px off the
    // epipolar line (the rail is along x, so an offset in y breaks the epipolar
    // constraint): inside the window, yet it does not triangulate with camera 1
    // to a point that reprojects into both views within 4 px.
    Scene scene = make_scene();
    KeypointSet& target = scene.sets[2];
    for (std::size_t i = 0; i < kPoints; ++i) {
        const Eigen::Vector2d pixel = project_into(scene, 2, scene.points[i]);
        target.keypoints.push_back(keypoint_at(pixel + Eigen::Vector2d(0.0, 12.0)));
        target.descriptors.push_back(scene.descriptors[i]);
    }
    const match::GuidedResult result = match::guided_match(
        scene.tracks, scene.cameras, scene.sets, scene.matches, scene_options(), {}, Progress{});
    EXPECT_EQ(result.proposed, kPoints);
    EXPECT_EQ(result.accepted_local, 0U);
    EXPECT_EQ(pair_of(scene.matches, 1, 2), nullptr);
}

TEST(Guided, NoGuidanceWithoutTracks) {
    Scene scene = make_scene();
    const std::vector<KeypointSet> sets_before = scene.sets;
    const std::vector<PairMatches> matches_before = scene.matches;
    bool detector_called = false;
    const match::WindowDetector detector = [&](std::int32_t, const match::WindowRect&) {
        detector_called = true;
        return std::vector<match::WindowCandidate>{};
    };

    const auto expect_nothing = [&](const std::vector<Track>& tracks, const char* label) {
        const match::GuidedResult result = match::guided_match(
            tracks, scene.cameras, scene.sets, scene.matches, scene_options(), detector, Progress{});
        EXPECT_EQ(result.proposed, 0U) << label;
        EXPECT_EQ(result.accepted_local, 0U) << label;
        EXPECT_EQ(result.accepted_projected, 0U) << label;
        EXPECT_EQ(result.refilled, 0U) << label;
        EXPECT_TRUE(scene.sets == sets_before) << label;
        EXPECT_TRUE(scene.matches == matches_before) << label;
    };

    expect_nothing({}, "empty tracks");

    std::vector<Track> untriangulated = scene.tracks;
    for (Track& track : untriangulated) track.point.reset();
    expect_nothing(untriangulated, "no triangulated point");

    std::vector<Track> short_tracks = scene.tracks;  // two observations < the default 3
    match::GuidedOptions defaults;
    const match::GuidedResult gated = match::guided_match(
        short_tracks, scene.cameras, scene.sets, scene.matches, defaults, detector, Progress{});
    EXPECT_EQ(gated.proposed, 0U);

    // Fewer than two aligned cameras: nothing to guide from.
    std::map<std::int32_t, match::GuidedCamera> one_camera;
    one_camera.emplace(0, scene.cameras.at(0));
    const match::GuidedResult single = match::guided_match(
        scene.tracks, one_camera, scene.sets, scene.matches, scene_options(), detector, Progress{});
    EXPECT_EQ(single.proposed, 0U);
    EXPECT_FALSE(detector_called);
}

TEST(Guided, WindowedDetectionMatchesFullDetection) {
    // A blob image: every full-image detection inside a window is also found by
    // the windowed entry point, at the same position.
    FloatImage image(200, 160, 0.1F);
    const auto blob = [&](int cx, int cy, float sigma) {
        for (int y = 0; y < image.height(); ++y) {
            for (int x = 0; x < image.width(); ++x) {
                const float dx = static_cast<float>(x - cx);
                const float dy = static_cast<float>(y - cy);
                image.at(x, y) += 0.8F * std::exp(-(dx * dx + dy * dy) / (2.0F * sigma * sigma));
            }
        }
    };
    blob(60, 50, 3.0F);
    blob(140, 100, 4.0F);
    const DogDetector detector;
    const ScaleSpace space = detector.build_scale_space(image);
    const std::vector<Detection> full = detector.detect(space);
    ASSERT_FALSE(full.empty());

    const std::vector<Detection> window = detect_in_window(detector, space, 40.0F, 30.0F, 80.0F, 70.0F);
    ASSERT_FALSE(window.empty());
    for (const Detection& d : window) {
        EXPECT_GE(d.keypoint.x, 40.0F);
        EXPECT_LE(d.keypoint.x, 80.0F);
        EXPECT_GE(d.keypoint.y, 30.0F);
        EXPECT_LE(d.keypoint.y, 70.0F);
    }
    for (const Detection& d : full) {
        if (d.keypoint.x < 40.0F || d.keypoint.x > 80.0F || d.keypoint.y < 30.0F ||
            d.keypoint.y > 70.0F) {
            continue;
        }
        bool found = false;
        for (const Detection& w : window) {
            if (std::abs(w.keypoint.x - d.keypoint.x) < 0.05F &&
                std::abs(w.keypoint.y - d.keypoint.y) < 0.05F && w.octave == d.octave) {
                found = true;
            }
        }
        EXPECT_TRUE(found) << "full detection at (" << d.keypoint.x << ", " << d.keypoint.y << ")";
    }
}

// ---------------------------------------------------------------------------
// Task level
// ---------------------------------------------------------------------------

std::string fixture(const std::string& name) { return (kDataDir / name).string(); }

Document make_arc_document() {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    std::vector<std::string> files;
    for (int i = 0; i < 8; ++i) files.push_back(fixture("seq_" + std::to_string(i) + ".jpg"));
    Params params = make_params(builtin_registry().require("AddPhotos"));
    params.set("filenames", ParamValue{files});
    run_task(builtin_registry(), document, "AddPhotos", params);
    return document;
}

void run_match(Document& document, bool guided) {
    Params params = make_params(builtin_registry().require("MatchPhotos"));
    params.set("keypoint_limit_per_mpx", std::int64_t{10000});
    if (guided) params.set("guided_matching", true);
    run_task(builtin_registry(), document, "MatchPhotos", params);
}

void run_align(Document& document) {
    Params params = make_params(builtin_registry().require("AlignCameras"));
    params.set("reset_alignment", true);
    run_task(builtin_registry(), document, "AlignCameras", params);
}

struct TruthPose {
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
    Eigen::Vector3d centre() const { return -R.transpose() * t; }
};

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

std::string balanced_array(const std::string& text, std::size_t open) {
    int depth = 0;
    for (std::size_t i = open; i < text.size(); ++i) {
        if (text[i] == '[') {
            ++depth;
        } else if (text[i] == ']') {
            if (--depth == 0) return text.substr(open, i - open + 1);
        }
    }
    return {};
}

std::vector<TruthPose> read_truth(const std::string& name) {
    std::ifstream in(fixture(name), std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + name);
    std::ostringstream buffer;
    buffer << in.rdbuf();
    const std::string json = buffer.str();
    std::vector<TruthPose> poses;
    std::size_t pos = 0;
    while ((pos = json.find("\"file\"", pos)) != std::string::npos) {
        const std::size_t r_key = json.find("\"R\"", pos);
        const std::size_t t_key = json.find("\"t\"", pos);
        if (r_key == std::string::npos || t_key == std::string::npos) break;
        const std::vector<double> r = numbers_in(balanced_array(json, json.find('[', r_key)));
        const std::vector<double> t = numbers_in(balanced_array(json, json.find('[', t_key)));
        if (r.size() != 9 || t.size() != 3) throw std::runtime_error("bad truth array");
        TruthPose pose;
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col) {
                pose.R(row, col) = r[static_cast<std::size_t>(row * 3 + col)];
            }
        }
        pose.t = Eigen::Vector3d(t[0], t[1], t[2]);
        poses.push_back(pose);
        pos = t_key;
    }
    return poses;
}

Eigen::Vector3d centre_of(const Transform& pose) {
    const Eigen::Matrix3d rotation = pose.block<3, 3>(0, 0);
    const Eigen::Vector3d translation = pose.block<3, 1>(0, 3);
    return -(rotation.transpose() * translation);
}

/// Worst camera-centre error, as a fraction of the first-to-last chord, after a
/// similarity fitted to the truth (rotation from the camera orientations, scale
/// and translation from the centres; the arc's centres alone leave the rotation
/// about the arc plane unconstrained).
double worst_centre_error(const Chunk& chunk, const std::vector<TruthPose>& truth) {
    const std::size_t n = truth.size();
    Eigen::Matrix3d m = Eigen::Matrix3d::Zero();
    for (std::size_t k = 0; k < n; ++k) {
        const Eigen::Matrix3d rotation = chunk.cameras()[k].pose.block<3, 3>(0, 0);
        m += rotation.transpose() * truth[k].R;
    }
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(m, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d d = Eigen::Matrix3d::Identity();
    if ((svd.matrixU() * svd.matrixV().transpose()).determinant() < 0.0) d(2, 2) = -1.0;
    const Eigen::Matrix3d q = (svd.matrixU() * d * svd.matrixV().transpose()).transpose();

    std::vector<Eigen::Vector3d> a;
    std::vector<Eigen::Vector3d> b;
    Eigen::Vector3d mu_a = Eigen::Vector3d::Zero();
    Eigen::Vector3d mu_b = Eigen::Vector3d::Zero();
    for (std::size_t k = 0; k < n; ++k) {
        a.push_back(q * centre_of(chunk.cameras()[k].pose));
        b.push_back(truth[k].centre());
        mu_a += a.back();
        mu_b += b.back();
    }
    mu_a /= static_cast<double>(n);
    mu_b /= static_cast<double>(n);
    double num = 0.0;
    double den = 0.0;
    for (std::size_t k = 0; k < n; ++k) {
        num += (a[k] - mu_a).dot(b[k] - mu_b);
        den += (a[k] - mu_a).squaredNorm();
    }
    const double scale = den > 0.0 ? num / den : 1.0;
    const Eigen::Vector3d shift = mu_b - scale * mu_a;
    double worst = 0.0;
    for (std::size_t k = 0; k < n; ++k) {
        worst = std::max(worst, (scale * a[k] + shift - b[k]).norm());
    }
    return worst / (truth[n - 1].centre() - truth[0].centre()).norm();
}

/// Median reprojection error (pixels) of the triangulated tie points.
double median_reprojection(const Chunk& chunk) {
    const Calibration& calibration = chunk.sensors()[0].calibration;
    std::map<std::int32_t, const Camera*> camera_of;
    for (const Camera& camera : chunk.cameras()) camera_of[camera.id] = &camera;
    std::vector<double> errors;
    for (const Track& track : chunk.tie_points().tracks) {
        if (!track.point.has_value()) continue;
        for (const Observation& o : track.observations) {
            const Camera* camera = camera_of.at(o.camera_id);
            const KeypointSet* set = chunk.tie_points().find_by_camera(o.camera_id);
            if (!camera->enabled || set == nullptr) continue;
            const Eigen::Matrix3d rotation = camera->pose.block<3, 3>(0, 0);
            const Eigen::Vector3d translation = camera->pose.block<3, 1>(0, 3);
            try {
                const Eigen::Vector2d projected =
                    calibration.project(rotation * *track.point + translation);
                errors.push_back(
                    (projected - keypoint_to_pixel(set->keypoints[o.keypoint_index])).norm());
            } catch (const std::exception&) {
                errors.push_back(1.0e9);
            }
        }
    }
    if (errors.empty()) return 1.0e9;
    std::sort(errors.begin(), errors.end());
    return errors[errors.size() / 2];
}

std::size_t meta_count(const Chunk& chunk, const std::string& key) {
    const std::string* value = chunk.meta().find(key);
    return value == nullptr ? 0U : static_cast<std::size_t>(std::stoull(*value));
}

TEST(Guided, DefaultOffLeavesOutputIdentical) {
    Params params = make_params(builtin_registry().require("MatchPhotos"));
    EXPECT_FALSE(params.get_bool("guided_matching"));
    EXPECT_EQ(params.get_int("guided_matching_neighbors"), 8);

    // On an unaligned chunk the option is skipped, so output equals the default run.
    Document plain = make_arc_document();
    run_match(plain, false);
    Document unaligned = make_arc_document();
    run_match(unaligned, true);
    EXPECT_TRUE(plain.active_chunk()->tie_points() == unaligned.active_chunk()->tie_points());
    EXPECT_EQ(unaligned.active_chunk()->meta().find("MatchPhotos/guided/proposed"), nullptr);
}

TEST(Guided, ImprovesArc) {
    const std::vector<TruthPose> truth = read_truth("seq_truth.json");
    ASSERT_EQ(truth.size(), 8U);

    // The cameras are matched and aligned once; each seed then thins the pair
    // matches to about half (a sparse initial match set, the case guided
    // matching exists for), re-aligns, runs MatchPhotos with guided matching on
    // the alignment, and re-aligns again.
    Document base = make_arc_document();
    run_match(base, false);
    const TiePoints full = base.active_chunk()->tie_points();

    for (std::uint64_t seed = 1; seed <= 5; ++seed) {
        Document document = make_arc_document();
        Chunk& chunk = *document.active_chunk();
        chunk.tie_points() = full;
        std::mt19937_64 engine(seed);
        for (PairMatches& pair : chunk.tie_points().matches) {
            std::vector<KeypointMatch> kept;
            for (const KeypointMatch& m : pair.matches) {
                if (rng::unit_interval(engine) < 0.5) kept.push_back(m);
            }
            pair.matches = std::move(kept);
        }
        chunk.tie_points().tracks = match::build_tracks(chunk.tie_points().matches);
        run_align(document);
        for (const Camera& camera : chunk.cameras()) {
            ASSERT_TRUE(camera.enabled) << "seed " << seed << ": camera " << camera.id;
        }
        const double thin_centre = worst_centre_error(chunk, truth);
        const double thin_reproj = median_reprojection(chunk);
        const std::size_t thin_tracks = chunk.tie_points().tracks.size();

        run_match(document, true);
        EXPECT_GT(meta_count(chunk, "MatchPhotos/guided/proposed"), 0U) << "seed " << seed;
        const std::size_t accepted = meta_count(chunk, "MatchPhotos/guided/accepted_local") +
                                     meta_count(chunk, "MatchPhotos/guided/accepted_projected");
        EXPECT_GT(accepted, 0U) << "seed " << seed;
        run_align(document);
        for (const Camera& camera : chunk.cameras()) {
            ASSERT_TRUE(camera.enabled) << "seed " << seed << ": camera " << camera.id;
        }
        const double guided_centre = worst_centre_error(chunk, truth);
        const double guided_reproj = median_reprojection(chunk);

        std::printf("[guided] seed %llu: proposed %zu, local %zu, projected %zu, refilled %zu; "
                    "tracks %zu -> %zu; worst centre %.3f%% -> %.3f%% of chord; median reproj "
                    "%.3f -> %.3f px\n",
                    static_cast<unsigned long long>(seed),
                    meta_count(chunk, "MatchPhotos/guided/proposed"),
                    meta_count(chunk, "MatchPhotos/guided/accepted_local"),
                    meta_count(chunk, "MatchPhotos/guided/accepted_projected"),
                    meta_count(chunk, "MatchPhotos/guided/refilled"), thin_tracks,
                    chunk.tie_points().tracks.size(), 100.0 * thin_centre, 100.0 * guided_centre,
                    thin_reproj, guided_reproj);

        // The arc is a weak one-sided network (see the alignment test, whose
        // bound for the same fixture is 0.8 % of the chord), so these are the
        // alignment test's own bounds, not tighter ones.
        EXPECT_LT(guided_centre, 0.008) << "seed " << seed;
        EXPECT_LT(guided_reproj, 0.45) << "seed " << seed;
        EXPECT_GE(chunk.tie_points().tracks.size(), thin_tracks) << "seed " << seed;
    }
}

}  // namespace
}  // namespace alphashape
