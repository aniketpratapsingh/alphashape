// test_georeference.cpp -- unit tests for georeference_chunk on synthetic chunks.
//
// A chunk is built in memory: a handful of aligned cameras whose local centres
// are a known similarity away from a set of true ENU positions, and GNSS
// references computed exactly from those ENU positions through our geodesy. The
// tests check that the recovered similarity puts every centre back on its truth,
// that the chunk's ENU->ECEF transform is right, that camera projections are
// invariant, and that degenerate inputs are refused without touching the chunk.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "common/algorithm/sfm/georeference.hpp"
#include "common/algorithm/sfm/similarity.hpp"
#include "common/core/chunk.hpp"
#include "model/crs/coordinate_system.hpp"
#include "model/crs/transform.hpp"
#include "model/geo/geodesy.hpp"

namespace alphashape {
namespace {

namespace geo = alphashape::geo;

constexpr double kPi = 3.14159265358979323846;

Eigen::Matrix3d rotation(double degrees, const Eigen::Vector3d& axis) {
    return Eigen::AngleAxisd(degrees * kPi / 180.0, axis.normalized()).toRotationMatrix();
}

Eigen::Vector3d camera_centre(const Transform& pose) {
    const Eigen::Matrix3d r = pose.block<3, 3>(0, 0);
    const Eigen::Vector3d t = pose.block<3, 1>(0, 3);
    return -r.transpose() * t;
}

/// A world->camera 4x4 with the given rotation whose centre is exactly `centre`.
Transform pose_with_centre(const Eigen::Matrix3d& r, const Eigen::Vector3d& centre) {
    Transform pose = Transform::Identity();
    pose.block<3, 3>(0, 0) = r;
    pose.block<3, 1>(0, 3) = -r * centre;  // centre = -R^T t  =>  t = -R centre
    return pose;
}

/// The four non-collinear truth points used throughout (a rough tetrahedron).
const std::vector<Eigen::Vector3d>& truth_enu() {
    static const std::vector<Eigen::Vector3d> points = {
        {-5.0, -12.0, 2.0}, {4.0, -10.0, 1.5}, {3.0, -3.0, 3.0}, {-6.0, -2.0, 0.5}};
    return points;
}

/// The reference origin: an arbitrary point far enough from the truth that the
/// implementation's own (mean-ECEF) origin differs from it.
const geo::Geodetic& reference_origin() {
    static const geo::Geodetic origin{7.0, 45.0, 100.0};
    return origin;
}

/// The similarity the local frame is displaced by (s = 0.3, 40 deg, shift).
sfm::Similarity bad_similarity() {
    sfm::Similarity s;
    s.scale = 0.3;
    s.R = rotation(40.0, Eigen::Vector3d(0.3, 0.5, 0.8));
    s.t = Eigen::Vector3d(12.0, -7.0, 3.0);
    return s;
}

/// Build a chunk whose local camera centres are bad_similarity(true ENU) and
/// whose references are the exact geodetic positions of the true ENU points.
Chunk make_synthetic_chunk(std::size_t count = 4) {
    Chunk chunk("georef");
    const geo::Geodetic& origin = reference_origin();
    const sfm::Similarity bad = bad_similarity();
    const std::vector<Eigen::Vector3d>& truth = truth_enu();

    for (std::size_t i = 0; i < count; ++i) {
        const Eigen::Vector3d enu = truth[i % truth.size()];
        const Eigen::Vector3d local = bad.apply(enu);

        Camera camera;
        camera.id = static_cast<std::int32_t>(i);
        camera.enabled = true;
        camera.pose = pose_with_centre(rotation(20.0 + 5.0 * static_cast<double>(i),
                                                Eigen::Vector3d(0.0, 1.0, 0.2)),
                                       local);

        const geo::Geodetic g = geo::enu_to_geodetic(enu, origin);
        camera.reference.location = Eigen::Vector3d(g.longitude_deg, g.latitude_deg, g.height_m);
        camera.reference.accuracy = Eigen::Vector3d::Constant(0.02);
        camera.reference.enabled = true;
        chunk.cameras().push_back(camera);
    }
    return chunk;
}

/// The implementation's origin (geodetic of the mean ECEF of the references),
/// recomputed independently in the test from a list of reference ENU positions.
geo::Geodetic mean_ecef_origin(const std::vector<Eigen::Vector3d>& reference_enu) {
    const geo::Geodetic& origin = reference_origin();
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (const Eigen::Vector3d& enu : reference_enu) {
        mean += geo::geodetic_to_ecef(geo::enu_to_geodetic(enu, origin));
    }
    mean /= static_cast<double>(reference_enu.size());
    return geo::ecef_to_geodetic(mean);
}

/// An ENU point in `reference_origin`'s frame, expressed in the NEW (mean-ECEF)
/// ENU frame built from `reference_enu`.
Eigen::Vector3d new_frame(const Eigen::Vector3d& enu,
                          const std::vector<Eigen::Vector3d>& reference_enu) {
    const Eigen::Vector3d ecef =
        (geo::enu_to_ecef(reference_origin()) * enu.homogeneous()).head<3>();
    return (geo::ecef_to_enu(mean_ecef_origin(reference_enu)) * ecef.homogeneous()).head<3>();
}

/// The true ENU centre of index `i` (of truth_enu) expressed in the NEW frame.
Eigen::Vector3d truth_in_new_frame(std::size_t i) {
    return new_frame(truth_enu()[i % truth_enu().size()], truth_enu());
}

// ---------------------------------------------------------------------------
// 1. Recovers the known similarity
// ---------------------------------------------------------------------------

TEST(Georeference, RecoversKnownSimilarity) {
    Chunk chunk = make_synthetic_chunk();

    // A track point placed exactly at camera 0's local centre must land on that
    // camera's true ENU centre after the call.
    const Eigen::Vector3d point_local = camera_centre(chunk.cameras()[0].pose);
    Track track;
    track.observations.push_back(Observation{0, 0});
    track.observations.push_back(Observation{1, 0});
    track.point = point_local;
    chunk.tie_points().tracks.push_back(track);

    const sfm::GeoreferenceReport report = sfm::georeference_chunk(chunk);

    ASSERT_TRUE(report.applied) << report.reason;
    ASSERT_EQ(report.references_used, 4U);

    for (std::size_t i = 0; i < 4; ++i) {
        const Eigen::Vector3d centre = camera_centre(chunk.cameras()[i].pose);
        const Eigen::Vector3d truth = truth_in_new_frame(i);
        EXPECT_LT((centre - truth).norm(), 1e-6) << "camera " << i;
    }

    const geo::Geodetic origin_new = mean_ecef_origin(truth_enu());
    const Eigen::Vector3d mapped = (chunk.transform() * Eigen::Vector4d(0, 0, 0, 1)).head<3>();
    EXPECT_LT((mapped - geo::geodetic_to_ecef(origin_new)).norm(), 1e-6);
    EXPECT_EQ(chunk.crs().epsg, 4326);
    // The camera references and the (now metric ENU) world are in the
    // chunk CRS, so both slots are set explicitly to it; the marker slot keeps
    // following the chunk CRS because nothing here touched markers.
    ASSERT_TRUE(chunk.explicit_camera_crs().has_value());
    ASSERT_TRUE(chunk.explicit_world_crs().has_value());
    EXPECT_EQ(chunk.camera_crs().epsg, 4326);
    EXPECT_EQ(chunk.world_crs().epsg, 4326);
    EXPECT_FALSE(chunk.explicit_marker_crs().has_value());

    ASSERT_TRUE(chunk.tie_points().tracks[0].point.has_value());
    EXPECT_LT((*chunk.tie_points().tracks[0].point - truth_in_new_frame(0)).norm(), 1e-6);
}

// ---------------------------------------------------------------------------
// 2. The pose update keeps every projection invariant
// ---------------------------------------------------------------------------

Eigen::Vector2d project(const Transform& pose, const Eigen::Vector3d& world, double f) {
    const Eigen::Vector3d xc =
        pose.block<3, 3>(0, 0) * world + pose.block<3, 1>(0, 3);
    return Eigen::Vector2d(f * xc.x() / xc.z(), f * xc.y() / xc.z());
}

TEST(Georeference, PoseFormulaKeepsProjectionsInvariant) {
    Chunk chunk = make_synthetic_chunk();

    // A world point 5 m in front of camera 0 (in its own frame it is (0, 0, 5)).
    const Transform pose0 = chunk.cameras()[0].pose;
    const Eigen::Matrix3d r0 = pose0.block<3, 3>(0, 0);
    const Eigen::Vector3d world = camera_centre(pose0) + r0.transpose() * Eigen::Vector3d(0, 0, 5);
    const Eigen::Vector2d before = project(pose0, world, 500.0);
    ASSERT_LT((before - Eigen::Vector2d(0, 0)).norm(), 1e-9);  // at the principal point

    Track track;
    track.observations.push_back(Observation{0, 0});
    track.observations.push_back(Observation{1, 0});
    track.point = world;
    chunk.tie_points().tracks.push_back(track);

    ASSERT_TRUE(sfm::georeference_chunk(chunk).applied);

    ASSERT_TRUE(chunk.tie_points().tracks[0].point.has_value());
    const Eigen::Vector2d after =
        project(chunk.cameras()[0].pose, *chunk.tie_points().tracks[0].point, 500.0);
    EXPECT_LT((after - before).norm(), 1e-9);
}

// ---------------------------------------------------------------------------
// 3. Fewer than three references, or collinear ones, leave the chunk untouched
// ---------------------------------------------------------------------------

Chunk make_collinear_chunk() {
    Chunk chunk("collinear");
    const geo::Geodetic& origin = reference_origin();
    const sfm::Similarity bad = bad_similarity();
    for (int i = 0; i < 3; ++i) {
        const Eigen::Vector3d enu(static_cast<double>(i), 0.0, 0.0);  // collinear
        Camera camera;
        camera.id = i;
        camera.enabled = true;
        camera.pose = pose_with_centre(rotation(20.0, Eigen::Vector3d(0, 1, 0.2)), bad.apply(enu));
        const geo::Geodetic g = geo::enu_to_geodetic(enu, origin);
        camera.reference.location = Eigen::Vector3d(g.longitude_deg, g.latitude_deg, g.height_m);
        chunk.cameras().push_back(camera);
    }
    return chunk;
}

TEST(Georeference, SkipsWithFewerThanThreeOrCollinear) {
    {
        Chunk chunk = make_synthetic_chunk(2);  // only two references
        const Chunk before = chunk;
        const sfm::GeoreferenceReport report = sfm::georeference_chunk(chunk);
        EXPECT_FALSE(report.applied);
        EXPECT_FALSE(report.reason.empty());
        EXPECT_TRUE(chunk == before);
    }
    {
        Chunk chunk = make_collinear_chunk();
        const Chunk before = chunk;
        const sfm::GeoreferenceReport report = sfm::georeference_chunk(chunk);
        EXPECT_FALSE(report.applied);
        EXPECT_FALSE(report.reason.empty());
        EXPECT_TRUE(chunk == before);
    }
}

// ---------------------------------------------------------------------------
// 4. A single outlier reference is rejected
// ---------------------------------------------------------------------------

void set_reference(Camera& camera, const Eigen::Vector3d& enu) {
    const geo::Geodetic g = geo::enu_to_geodetic(enu, reference_origin());
    camera.reference.location = Eigen::Vector3d(g.longitude_deg, g.latitude_deg, g.height_m);
}

TEST(Georeference, RejectsOutlierReference) {
    Chunk chunk = make_synthetic_chunk();

    // Push camera 3's reference 50 m east of the truth its centre was built from.
    const std::vector<Eigen::Vector3d> outlier_references = {
        truth_enu()[0], truth_enu()[1], truth_enu()[2],
        truth_enu()[3] + Eigen::Vector3d(50.0, 0.0, 0.0)};
    set_reference(chunk.cameras()[3], outlier_references[3]);

    const sfm::GeoreferenceReport report = sfm::georeference_chunk(chunk);
    ASSERT_TRUE(report.applied) << report.reason;
    EXPECT_EQ(report.references_used, 3U);
    EXPECT_EQ(report.references_total, 4U);

    // The implementation's origin is the mean ECEF of ALL four references.
    for (std::size_t i = 0; i < 3; ++i) {
        const Eigen::Vector3d centre = camera_centre(chunk.cameras()[i].pose);
        const Eigen::Vector3d truth = new_frame(truth_enu()[i], outlier_references);
        EXPECT_LT((centre - truth).norm(), 1e-3) << "camera " << i;
    }
}

// ---------------------------------------------------------------------------
// 4b. A gross outlier under a generous declared accuracy
// ---------------------------------------------------------------------------

// A 20-camera block whose references carry the default 10 m accuracy and about
// 3 m of per-axis noise. `outlier` (when set) moves one reference 47 m east.
struct NoisyBlock {
    Chunk chunk{"noisy"};
    std::vector<Eigen::Vector3d> truth;       ///< true ENU centre per camera
    std::vector<Eigen::Vector3d> references;  ///< ENU the references were written from
};

NoisyBlock make_noisy_block(bool outlier, std::size_t outlier_index) {
    NoisyBlock block;
    const sfm::Similarity bad = bad_similarity();
    std::uint64_t state = 0x2545F4914F6CDD1DULL;
    const auto uniform = [&state]() {  // deterministic, platform independent, [-3, 3]
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return (static_cast<double>(state >> 33) / static_cast<double>(1ULL << 31) - 0.5) * 6.0;
    };
    constexpr std::size_t kCount = 20;
    for (std::size_t i = 0; i < kCount; ++i) {
        const double gx = static_cast<double>(i % 5) - 2.0;
        const double gy = static_cast<double>(i / 5) - 1.5;
        const Eigen::Vector3d enu(60.0 * gx, 60.0 * gy, 20.0 + 4.0 * static_cast<double>(i % 3));
        Eigen::Vector3d reference = enu + Eigen::Vector3d(uniform(), uniform(), uniform());
        if (outlier && i == outlier_index) {
            reference += Eigen::Vector3d(47.0, 0.0, 0.0);
        }
        Camera camera;
        camera.id = static_cast<std::int32_t>(i);
        camera.label = "cam" + std::to_string(i);
        camera.enabled = true;
        camera.pose = pose_with_centre(
            rotation(20.0 + 3.0 * static_cast<double>(i), Eigen::Vector3d(0.0, 1.0, 0.2)),
            bad.apply(enu));
        set_reference(camera, reference);
        camera.reference.accuracy = Eigen::Vector3d::Constant(10.0);
        camera.reference.enabled = true;
        block.chunk.cameras().push_back(camera);
        block.truth.push_back(enu);
        block.references.push_back(reference);
    }
    return block;
}

double centre_rms_against_truth(const NoisyBlock& block) {
    double sum = 0.0;
    for (std::size_t i = 0; i < block.truth.size(); ++i) {
        const Eigen::Vector3d centre = camera_centre(block.chunk.cameras()[i].pose);
        sum += (centre - new_frame(block.truth[i], block.references)).squaredNorm();
    }
    return std::sqrt(sum / static_cast<double>(block.truth.size()));
}

TEST(Georeference, GrossOutlierUnderGenerousAccuracyIsExcluded) {
    NoisyBlock block = make_noisy_block(true, 7);
    const sfm::GeoreferenceReport report = sfm::georeference_chunk(block.chunk);
    ASSERT_TRUE(report.applied) << report.reason;
    ASSERT_EQ(report.rejected_cameras.size(), 1U);
    EXPECT_EQ(report.rejected_cameras[0].first, "cam7");
    EXPECT_GT(report.rejected_cameras[0].second, 30.0);
    EXPECT_EQ(report.references_total, 20U);
    EXPECT_EQ(report.references_used, 19U);
    EXPECT_LT(report.rms_error_m, 6.0);  // noise level (3 m per axis, uniform)
    // The fit's error against the true positions stays at the noise level; the
    // outlier would pull it by 47 m / 20, over 2 m.
    EXPECT_LT(centre_rms_against_truth(block), 1.5);
    // The camera stays registered.
    for (const Camera& camera : block.chunk.cameras()) {
        EXPECT_TRUE(camera.enabled);
    }
}

TEST(Georeference, NoisyBlockWithoutOutlierKeepsEveryReference) {
    NoisyBlock block = make_noisy_block(false, 0);
    const sfm::GeoreferenceReport report = sfm::georeference_chunk(block.chunk);
    ASSERT_TRUE(report.applied) << report.reason;
    EXPECT_TRUE(report.rejected_cameras.empty());
    EXPECT_EQ(report.references_used, 20U);
    EXPECT_LT(centre_rms_against_truth(block), 1.5);
}

// ---------------------------------------------------------------------------
// 5. A second call is stable
// ---------------------------------------------------------------------------

TEST(Georeference, RepeatedCallIsStable) {
    Chunk chunk = make_synthetic_chunk();
    ASSERT_TRUE(sfm::georeference_chunk(chunk).applied);

    std::vector<Eigen::Vector3d> before;
    for (const Camera& camera : chunk.cameras()) {
        before.push_back(camera_centre(camera.pose));
    }
    const Transform transform_before = chunk.transform();

    ASSERT_TRUE(sfm::georeference_chunk(chunk).applied);

    double worst = 0.0;
    for (std::size_t i = 0; i < chunk.cameras().size(); ++i) {
        worst = std::max(worst, (camera_centre(chunk.cameras()[i].pose) - before[i]).norm());
    }
    EXPECT_LT(worst, 1e-6);
    EXPECT_LT((chunk.transform() - transform_before).cwiseAbs().maxCoeff(), 1e-6);
    EXPECT_EQ(chunk.crs().epsg, 4326);
}

// A projected camera slot is converted, not refused: the same cameras with
// their references re-expressed in UTM zone 32N georeference to the same
// transform as the geographic slot does.
TEST(Georeference, ConvertsProjectedCameraCrs) {
    Chunk geographic = make_synthetic_chunk();
    Chunk projected = make_synthetic_chunk();

    const crs::CoordinateSystem utm32 = crs::CoordinateSystem::from_epsg(32632);
    const crs::CrsTransform to_utm =
        crs::CrsTransform::create(crs::CoordinateSystem::from_epsg(4979), utm32);
    for (Camera& camera : projected.cameras()) {
        ASSERT_TRUE(camera.reference.location.has_value());
        const Eigen::Vector3d& lonlat = *camera.reference.location;
        const std::optional<crs::CrsPoint> out =
            to_utm.forward(crs::CrsPoint{lonlat.x(), lonlat.y(), lonlat.z()});
        ASSERT_TRUE(out.has_value());
        camera.reference.location = Eigen::Vector3d(out->x, out->y, out->z);
    }
    CRS slot;
    slot.epsg = 32632;
    projected.set_camera_crs(slot);

    const sfm::GeoreferenceReport geographic_report = sfm::georeference_chunk(geographic);
    const sfm::GeoreferenceReport projected_report = sfm::georeference_chunk(projected);

    ASSERT_TRUE(geographic_report.applied) << geographic_report.reason;
    ASSERT_TRUE(projected_report.applied) << projected_report.reason;
    EXPECT_EQ(projected_report.references_used, geographic_report.references_used);
    // The UTM round trip is exact to about 0.1 mm, so the recovered transform
    // matches the geographic one to that order. A wrong reading (eastings taken
    // as degrees) would be off by kilometres, so this still catches the bug.
    EXPECT_LT((projected.transform() - geographic.transform()).cwiseAbs().maxCoeff(), 1e-3);
    for (std::size_t i = 0; i < projected.cameras().size(); ++i) {
        EXPECT_LT((camera_centre(projected.cameras()[i].pose) -
                   camera_centre(geographic.cameras()[i].pose))
                      .norm(),
                  1e-3)
            << "camera " << i;
    }
}

// A track covariance follows the same similarity as its point, so
// the stored float matrix becomes s^2 R C R^T in the georeferenced frame.
TEST(Georeference, TrackCovarianceFollowsSimilarity) {
    Chunk chunk = make_synthetic_chunk();
    Eigen::Matrix3f covariance;
    covariance << 0.25F, 0.05F, 0.01F,
                  0.05F, 0.16F, -0.03F,
                  0.01F, -0.03F, 0.09F;

    Track track;
    track.observations.push_back(Observation{0, 0});
    track.observations.push_back(Observation{1, 0});
    track.point = camera_centre(chunk.cameras()[0].pose);
    track.covariance = covariance;
    chunk.tie_points().tracks.push_back(track);

    ASSERT_TRUE(sfm::georeference_chunk(chunk).applied);

    // The local frame is bad(true ENU), so the recovered local->ENU similarity
    // is bad^-1: scale 1/bad.scale and rotation bad.R^T.
    const sfm::Similarity bad = bad_similarity();
    const double scale = 1.0 / bad.scale;
    const Eigen::Matrix3f expected =
        ((scale * scale) * bad.R.transpose() * covariance.cast<double>() * bad.R)
            .cast<float>();

    ASSERT_TRUE(chunk.tie_points().tracks[0].covariance.has_value());
    const Eigen::Matrix3f& got = *chunk.tie_points().tracks[0].covariance;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            const double value = static_cast<double>(expected(r, c));
            const double tolerance = 1e-5 * std::max(1.0, std::abs(value));
            EXPECT_NEAR(static_cast<double>(got(r, c)), value, tolerance)
                << "at (" << r << ", " << c << ")";
        }
    }
}

}  // namespace
}  // namespace alphashape
