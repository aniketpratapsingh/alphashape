#pragma once

// The document model.
//
// Shape:
//
//     Document -> Workspace -> Chunk -> Frame
//
// A Document owns workspaces; a Workspace groups chunks; a Chunk owns the
// per-stage containers (cameras, tie points, depth maps, mesh, DEM, ...).
// Frames are the individual input images referenced by cameras.
//
// The container set below is the full doc.xml element vocabulary. v0 populates sensors/cameras/frames/tie_points; the rest are
// declared and empty so the on-disk schema is complete from the start.

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "base/utils/error.hpp"
#include "model/camera/antenna.hpp"
#include "model/camera/calibration.hpp"
#include "model/camera/film.hpp"
#include "model/camera/rolling_shutter.hpp"
#include "model/camera/vignetting.hpp"
#include "model/crs/coordinate_system.hpp"

namespace alphashape {

/// Oriented bounding region of a chunk, expressed in the chunk-local frame
/// (the same frame as cameras and tie points; `chunk.transform()` maps it to
/// world). `centre` and `size` describe the box in its own local axes, and
/// `rotation` holds those axes as columns: column 0 is the direction of the
/// half-extent `size.x()`, and so on. Identity means axis-aligned.
struct Region {
    Eigen::Vector3d centre = Eigen::Vector3d::Zero();
    Eigen::Vector3d size = Eigen::Vector3d::Ones();
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();

    bool operator==(const Region& other) const {
        return centre == other.centre && size == other.size && rotation == other.rotation;
    }
};

/// A 4x4 affine transform. Used for the chunk's local->world placement.
using Transform = Eigen::Matrix4d;

/// Free-form key/value metadata, mirrored into doc.xml <meta>.
struct Meta {
    std::vector<std::pair<std::string, std::string>> items;

    void set(std::string key, std::string value);
    const std::string* find(const std::string& key) const;

    bool operator==(const Meta& other) const { return items == other.items; }
};

/// Coordinate reference system descriptor.
///
/// Kept as the project-format DTO (`<crs epsg=... wkt=.../>` in doc.xml) and as
/// the bridge to the engine's CRS type. M12 replaced the opaque pair with
/// `crs::CoordinateSystem` (PROJ-backed); `CRS` stays as a deprecated DTO with
/// implicit conversion both ways so existing readers, writers and tests keep
/// compiling until M13 removes it (M12 §4.2, WP-12.2).
///
/// A `CRS` with an EPSG code converts to that authority-coded system; a bare
/// WKT is parsed; an empty DTO is the local frame.
struct CRS {
    CRS() = default;
    std::string wkt;                        ///< WKT2 definition, empty if unset
    int epsg = 0;                           ///< EPSG code, 0 if unknown
    /// Vertical datum (`<vertical kind= name= grid= offset=/>` in doc.xml).
    /// nullopt means ellipsoidal heights; the M12 §4.8 element is written
    /// only when a datum is set, so an older project's XML is unchanged.
    std::optional<crs::VerticalCrs> vertical;

    bool is_set() const { return !wkt.empty() || epsg != 0; }

    bool operator==(const CRS& other) const {
        return wkt == other.wkt && epsg == other.epsg && vertical == other.vertical;
    }

    // Declared unconditionally, even though the definitions need PROJ: a class
    // whose member set depended on a compile definition would be a different
    // type in different translation units (an ODR violation) the moment one
    // consumer included this header through a target that does not link the
    // CRS engine. A `-DALPHASHAPE_USE_PROJ=OFF` build therefore declares these
    // and throws from the bodies rather than hiding them.

    /// DTO -> engine CRS: the EPSG code when there is one (authority wins over
    /// a possibly stale WKT string), else the WKT, else the local frame.
    /// @throws ValueError when both are malformed; Error without PROJ.
    operator crs::CoordinateSystem() const;

    /// Engine CRS -> DTO. A local frame stores epsg 0 and the "LOCAL" WKT; an
    /// authority-coded CRS stores its code plus the canonical WKT2:2019.
    /// @throws Error without PROJ.
    CRS(const crs::CoordinateSystem& cs);  // NOLINT(google-explicit-constructor)
};

/// Camera sensor: the physical imaging device. Several cameras may share one
/// sensor (same body, different shots). Carries the calibration.
///
/// Film invariant (WP-13.18b): when `film_geometry_complete(film)` holds, the
/// pipeline works in film-NORMALISED pixels, so `width`, `height`,
/// `calibration.width` and `calibration.height` all equal the normalised size
/// and the pixel-unit coefficients (f, cx, cy, b1, b2) are in those pixels.
/// The raw scan size lives on each Frame, never here.
struct Sensor {
    std::string label;
    CameraType type = CameraType::Frame;  ///< doc.xml spells this "frame"/"fisheye"/"spherical"
    int width = 0;
    int height = 0;
    double pixel_size_um = 0.0;    ///< micrometres; 0 = unknown
    double focal_length_mm = 0.0;  ///< 0 = unknown
    std::string make, model, serial;  ///< EXIF identity; groups photos into sensors

    /// Initial (from EXIF/spec) or adjusted (from a calibration task).
    Calibration calibration;

    /// Names of coefficients held fixed during adjustment. Any subset of
    /// {"f","cx","cy","b1","b2","k1","k2","k3","k4","p1","p2","p3","p4"}.
    std::vector<std::string> fixed_params;

    /// Index of the master sensor this one shares a calibration with (WP-13.16),
    /// or -1 when independent. A slave has the same width, height and type as
    /// its master, does not itself name a master, and takes its BA calibration
    /// slot from the master. Persisted as the optional `master` attribute.
    std::int32_t master_sensor_id = -1;

    /// Fiducial-mark layout of a scanned analogue film camera (WP-13.18a).
    /// Persisted as an optional `<film>` child, written only when enabled.
    FilmSettings film;

    /// GNSS antenna mounting (WP-13.19). Its offset moves a measured
    /// reference from the antenna phase centre to the projection centre.
    Antenna antenna;

    /// Lens falloff model (WP-15.11), empty when none was estimated. Not part
    /// of `calibration`: it does not affect geometry, so calibration identity
    /// (`Calibration::same_model`, bundle-adjustment change detection) ignores
    /// it. Persisted as the optional `<vignetting>` child of `<sensor>`.
    Vignetting vignetting;

    /// Rolling-shutter exposure of the sensor. Disabled by default (a global
    /// shutter); persisted as the optional `<rolling_shutter>` child of
    /// `<sensor>`, written only when it differs from the default.
    RollingShutter rolling_shutter;

    bool operator==(const Sensor& other) const;
};

/// Validate every sensor's master link (WP-13.16): the index is in range and
/// is not itself, the master does not itself have a master, and the two share
/// the same image width and height. Independent sensors (master = -1) are not
/// inspected. Throws ValueError naming the offending sensor.
void validate_sensor_masters(const std::vector<Sensor>& sensors);

/// The sensor whose calibration a camera actually uses: its master when one is
/// linked, otherwise the sensor itself. Throws ValueError when either index is
/// out of range.
std::int32_t effective_sensor_id(const std::vector<Sensor>& sensors,
                                 std::int32_t sensor_id);

/// Bounding region fitted to a point cloud: per-axis median centre and
/// 5th-95th percentile span scaled by 1.1. Fewer than four points cannot define
/// a region, so `fallback` is returned unchanged.
Region region_from_points(const std::vector<Eigen::Vector3d>& points,
                          const Region& fallback);

/// True when a CRS descriptor is unset or names a geographic (lon/lat) datum.
/// Reference values are read as lon/lat/ellipsoidal height, so a projected CRS
/// cannot be consumed by geodetic conversion.
bool crs_is_geographic(const CRS& crs);

/// The photogrammetric "camera reference": a measured (not adjusted) position
/// from the camera's GNSS log, used as an observation in adjustment.
/// Stored as (longitude_deg, latitude_deg, altitude_m) — longitude first, in
/// x/y/z order. When GNSS reports no altitude the z component is NaN; equality
/// treats NaN as equal to NaN for that field so a reference survives a
/// save/load round-trip and a fully-unknown altitude compares equal to itself.
struct CameraReference {
    std::optional<Eigen::Vector3d> location;

    /// Per-axis 1-sigma accuracy of `location` in metres (east, north, up).
    /// Default 10 m, typical consumer GNSS. Used to weight the reference in
    /// adjustment.
    Eigen::Vector3d accuracy = Eigen::Vector3d::Constant(10.0);

    /// Measured orientation as Tait-Bryan angles in degrees, in the chunk's
    /// configured rotation order (`reference/rotation_order`, default ZYX) and
    /// in the camera slot CRS's local east/north/up axes. The components are
    /// positional: x = about the first axis, y = second, z = third, matching
    /// `crs::EulerAngles`. nullopt means "no orientation reference".
    std::optional<Eigen::Vector3d> orientation_deg;

    /// Per-axis 1-sigma accuracy of `orientation_deg` in degrees, positional
    /// like it: (first angle, second angle, third angle), i.e. (yaw, pitch,
    /// roll) in the default `ZYX` order. nullopt means "use the chunk's
    /// `ReferenceSettings::camera_rotation_accuracy_deg`" for every axis. Used
    /// to weight an attitude prior in adjustment; ignored when
    /// `orientation_deg` is absent.
    std::optional<Eigen::Vector3d> rotation_accuracy_deg;

    /// GNSS solution status that accompanied the position, when the source
    /// reported one. XMP writers use the RTK flag codes 50 (fixed) and 34
    /// (float); a consumer-GNSS or single-point solution has another code or
    /// none. Stored so a per-camera accuracy can be traced back to the fix it
    /// came from (AddPhotos stores it when `load_xmp_accuracy` is on).
    std::optional<int> rtk_flag;

    bool enabled = true;  ///< used as a constraint in adjustment

    bool operator==(const CameraReference& other) const;
};

/// One camera: pose (extrinsics) referencing its sensor and frame.
struct Camera {
    std::int32_t id = -1;
    std::int32_t sensor_id = -1;
    std::string label;

    /// Extrinsics: world -> camera. Identity means "not yet aligned".
    Transform pose = Transform::Identity();

    /// True once SfM/alignment has produced a pose for this camera.
    bool enabled = false;

    /// UI selection state (§4.10). The command layer edits it (WP-11.5b) and
    /// doc.xml persists it as the optional `selected` attribute (WP-11.8);
    /// files written before that attribute existed load every camera as
    /// unselected.
    bool selected = false;

    /// Measured position from GPS, the reference for adjustment.
    CameraReference reference;

    /// EXIF orientation tag (1..8). Informational only; pixel geometry is
    /// already expressed in the sensor's own orientation.
    int orientation = 1;

    /// Posterior covariance of the camera centre, in the same chunk-local frame
    /// as `pose` (not converted to world). Zero when unknown. Persisted as the
    /// optional `location_covariance` attribute (WP-13.13b) and compared by
    /// operator==.
    Eigen::Matrix3d location_covariance = Eigen::Matrix3d::Zero();
    /// Posterior covariance of the rotation, parametrised as a rotation vector
    /// (angle-axis) in the camera frame. Zero when unknown. Persisted as the
    /// optional `rotation_covariance` attribute and compared by operator==.
    Eigen::Matrix3d rotation_covariance = Eigen::Matrix3d::Zero();

    /// Measured fiducial-mark pixels, parallel to the sensor's
    /// `film.fiducials`; nullopt means "not found on this scan". Persisted as
    /// `<fiducial index=... u=... v=.../>` children (WP-13.18a).
    std::vector<std::optional<Eigen::Vector2d>> fiducial_pixels;

    /// Film millimetres -> scan pixels, homogeneous, when the sensor has
    /// calibrated fiducial coordinates and the marks could be ordered. An
    /// affine map has last row (0, 0, 1). Persisted as an optional
    /// `<film_transform values="9 numbers"/>` child.
    std::optional<Eigen::Matrix3d> film_transform;

    /// Per-camera free-form metadata (analysis results such as
    /// `analyze/quality`). Persisted as an optional `<meta>` child of
    /// `<camera>`, written only when it has properties.
    Meta meta;

    bool operator==(const Camera& other) const;
};

/// A keypoint: subpixel position, scale, orientation, and a reference into the
/// descriptor store.
struct Keypoint {
    float x = 0.0F;
    float y = 0.0F;
    float scale = 0.0F;         ///< sigma * scale at detection
    float orientation = 0.0F;   ///< dominant orientation, radians

    bool operator==(const Keypoint& other) const {
        return x == other.x && y == other.y && scale == other.scale &&
               orientation == other.orientation;
    }
};

/// A binary descriptor: M-LDB at 63 bytes per keypoint. We keep the byte width a compile-time
/// constant so the on-disk stride is fixed and checkable.
struct Descriptor {
    static constexpr std::size_t kBytes = 63;
    std::array<std::uint8_t, kBytes> bytes{};

    bool operator==(const Descriptor& other) const { return bytes == other.bytes; }
};

/// Per-image keypoint set: the output of feature detection, input to matching.
struct KeypointSet {
    std::int32_t camera_id = -1;
    std::vector<Keypoint> keypoints;
    std::vector<Descriptor> descriptors;

    /// Descriptors must track keypoints one-to-one (fixed 63-byte stride).
    bool consistent() const { return keypoints.size() == descriptors.size(); }

    bool operator==(const KeypointSet& other) const;
};

/// One correspondence of a keypoint index in camera_a's KeypointSet with one in
/// camera_b's.
struct KeypointMatch {
    std::uint32_t index_a = 0;
    std::uint32_t index_b = 0;

    bool operator==(const KeypointMatch& other) const {
        return index_a == other.index_a && index_b == other.index_b;
    }
};

/// Geometrically verified matches between two cameras. Invariant:
/// camera_a < camera_b, and every index is in range of its camera's
/// KeypointSet. Only verified inliers are stored.
struct PairMatches {
    std::int32_t camera_a = -1;
    std::int32_t camera_b = -1;
    std::vector<KeypointMatch> matches;

    bool operator==(const PairMatches& other) const {
        return camera_a == other.camera_a && camera_b == other.camera_b &&
               matches == other.matches;
    }
};

/// A keypoint observed in one camera, as part of a track.
struct Observation {
    std::int32_t camera_id = -1;
    std::uint32_t keypoint_index = 0;

    bool operator==(const Observation& other) const {
        return camera_id == other.camera_id && keypoint_index == other.keypoint_index;
    }
};

/// A tie point: one scene point seen in several cameras. Invariant:
/// observations sorted by camera_id, at most one per camera, size >= 2.
struct Track {
    std::vector<Observation> observations;

    /// Triangulated position in chunk-local coordinates (the frame camera
    /// poses are expressed in), set by AlignCameras. nullopt = not
    /// triangulated. When set, every component is finite.
    std::optional<Eigen::Vector3d> point;

    /// Posterior covariance of `point`, when computed by a solve that asked for
    /// tie-point covariance. float to keep the track compact. Persisted in the
    /// optional "ATC1" companion sidecar (WP-13.13b) and compared by
    /// operator==.
    std::optional<Eigen::Matrix3f> covariance;

    bool operator==(const Track& other) const {
        return observations == other.observations && point == other.point &&
               covariance == other.covariance;
    }
};

}  // namespace alphashape
