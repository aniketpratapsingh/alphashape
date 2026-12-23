#include "common/algorithm/photos/add_photos_task.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <Eigen/Core>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/photos/camera_groups.hpp"
#include "common/algorithm/reference/xmp_reference.hpp"
#include "common/core/frame.hpp"
#include "image/io/exif.hpp"
#include "image/io/image_io.hpp"

#if defined(ALPHASHAPE_USE_PROJ)
#include "common/algorithm/reference/convert_reference.hpp"
#endif

namespace alphashape {

namespace {

namespace fs = std::filesystem;

/// The focal length in pixels that an unknown lens is assumed to have, as a
/// multiple of the frame's long edge (see the header for why 1.2).
constexpr double kDefaultFocalFactor = 1.2;

/// The identity of a sensor: everything that must match for two photos to be
/// considered shots through the same imaging device. focal_length_mm is
/// compared exactly: it comes from one EXIF RATIONAL, so two photos of the same
/// lens and focal setting produce bit-identical doubles, and a camera body that
/// reports 35.0 vs 35.0000001 genuinely reports two different focal lengths.
///
/// BodySerialNumber (0xA431) is deliberately NOT part of the key: two bodies of
/// the same model at the same focal setting start from one shared calibration
/// (the user can split them later). The sensor keeps the serial only when every
/// photo in the group agrees on it; a mixed group stores an empty serial rather
/// than claiming the first photo's.
struct SensorKey {
    std::string make, model;
    double focal_length_mm = 0.0;
    int width = 0;
    int height = 0;

    bool operator==(const SensorKey& other) const {
        return make == other.make && model == other.model &&
               focal_length_mm == other.focal_length_mm && width == other.width &&
               height == other.height;
    }
};

SensorKey key_of(const Sensor& sensor) {
    return SensorKey{sensor.make, sensor.model, sensor.focal_length_mm, sensor.width,
                     sensor.height};
}

/// True when a photo belongs to `sensor`. A film sensor's stored width/height
/// are the NORMALISED frame, not any scan's size, so matching it on
/// dimensions would split every newly imported scan into a new sensor. The
/// physical identity (make/model/focal) is what groups a film camera's scans.
bool matches_sensor(const Sensor& sensor, const SensorKey& key) {
    if (key_of(sensor) == key) {
        return true;
    }
    return sensor.film.enabled && sensor.make == key.make &&
           sensor.model == key.model && sensor.focal_length_mm == key.focal_length_mm;
}

std::string or_default(const std::optional<std::string>& value) {
    return value.has_value() ? *value : std::string{};
}

/// The label shown for a sensor: "<model> (<focal> mm)", or "Unknown" when we
/// know neither. A half-known sensor (a model but no focal, say) still gets the
/// half it has, because "AO-100 (unknown mm)" is more useful than "Unknown" —
/// the point of the fallback is only to avoid the empty string.
std::string sensor_label(const std::string& model, double focal_mm) {
    const bool has_model = !model.empty();
    const bool has_focal = focal_mm > 0.0;
    if (!has_model && !has_focal) {
        return "Unknown";
    }
    std::string focal_text = has_focal ? std::to_string(focal_mm) : "unknown";
    // Trim the trailing zeros std::to_string leaves on an integral focal length,
    // so 35 mm reads "35 mm" and not "35.000000 mm".
    const std::size_t dot = focal_text.find('.');
    if (dot != std::string::npos) {
        const std::size_t last = focal_text.find_last_not_of('0');
        if (last == dot) {
            focal_text.erase(dot);
        } else {
            focal_text.erase(last + 1);
        }
    }
    return (has_model ? model : std::string("Unknown")) + " (" + focal_text + " mm)";
}

/// Warn once per process when XMP orientation cannot be stored safely. The
/// condition is per photo, so a plain log line per file would flood the console.
void warn_orientation_skipped(const char* reason) {
    static std::once_flag once;
    std::call_once(once, [reason] {
        log(LogLevel::Warn) << "AddPhotos: XMP orientation skipped: " << reason;
    });
}

/// Warn once per process when two photos of one sensor carry different XMP
/// calibrations. The first photo's values are used; the condition is per
/// sensor, so a plain log line per file would flood the console.
void warn_calibration_disagrees() {
    static std::once_flag once;
    std::call_once(once, [] {
        log(LogLevel::Warn)
            << "AddPhotos: photos of one sensor carry different XMP lens calibrations; "
               "using the first photo's values";
    });
}

/// Derive the pixel pitch in micrometres, corrected for a JPEG that was scaled
/// after the EXIF was written.
///
/// FocalPlaneXResolution is "the number of pixels in the image width (X)
/// direction per FocalPlaneResolutionUnit". That sentence is about the image
/// the tag was written for, whose width is PixelXDimension (0xA002). If a
/// downstream tool resized the file, the tag still describes the ORIGINAL
/// grid: the pitch it implies is the original pixel pitch. The pitch that
/// belongs to the pixels we actually have is that value scaled by
/// original_width / actual_width — a smaller resized image has larger pixels,
/// so the pitch grows. Comparing the two widths is exactly the check for
/// "was this file resized".
std::optional<double> corrected_pixel_size_um(const ExifData& exif, int width) {
    std::optional<double> size_um = exif.pixel_size_um();
    if (!size_um.has_value()) {
        return std::nullopt;
    }
    if (exif.pixel_x_dimension.has_value() && width > 0 &&
        *exif.pixel_x_dimension != width) {
        *size_um *= static_cast<double>(*exif.pixel_x_dimension) /
                    static_cast<double>(width);
    }
    return size_um;
}

/// The three-route focal length, documented in the header.
double initial_focal_pixels(const ExifData& exif, int width, int height,
                            const std::optional<double>& pixel_size_um) {
    const bool have_focal_mm =
        exif.focal_length_mm.has_value() && *exif.focal_length_mm > 0.0;
    if (have_focal_mm && pixel_size_um.has_value() && *pixel_size_um > 0.0) {
        return *exif.focal_length_mm * 1000.0 / *pixel_size_um;
    }
    const bool have_focal_35mm =
        exif.focal_length_35mm.has_value() && *exif.focal_length_35mm > 0.0;
    if (have_focal_35mm) {
        const double w = static_cast<double>(width);
        const double h = static_cast<double>(height);
        // The 35mm tag is the focal length that would give the same field of
        // view on a 36x24 frame, so the diagonal ratio converts it to pixels:
        // the field of view is 2*atan(half_frame_diagonal / f), and equal field
        // of view means f_px / frame_diagonal_px == f35 / 36x24 diagonal.
        return *exif.focal_length_35mm * std::hypot(w, h) / std::hypot(36.0, 24.0);
    }
    return kDefaultFocalFactor * static_cast<double>(std::max(width, height));
}

/// Map a DJI `DewarpData` coefficient list to the engine's Calibration.
///
/// The engine's forward model (calibration.hpp) is
///     xd = x (1 + k1 r^2 + k2 r^4 + k3 r^6) + p1 (r^2 + 2 x^2) + 2 p2 x y
///     yd = y (1 + k1 r^2 + k2 r^4 + k3 r^6) + p2 (r^2 + 2 y^2) + 2 p1 x y
/// while OpenCV's is
///     xd = x (1 + ...) + 2 p1 x y + p2 (r^2 + 2 x^2)
///     yd = y (1 + ...) + p1 (r^2 + 2 y^2) + 2 p2 x y
/// so the engine's p1 is OpenCV's p2 and vice versa: the two are SWAPPED. The
/// radial terms and the principal-point offsets map directly. The focal is
/// fy, with the aspect difference carried in b1 = fx - fy (the engine's
/// u = W/2 + cx + x'(f + b1) + y' b2, v = H/2 + cy + y' f).
///
/// Returns nullopt when the data cannot describe a real image (a non-positive
/// focal length).
std::optional<Calibration> calibration_from_dewarp(const XmpDewarpCalibration& dewarp,
                                                   int width, int height) {
    if (!(dewarp.fx > 0.0) || !(dewarp.fy > 0.0)) {
        return std::nullopt;
    }
    Calibration calibration = Calibration::initial(CameraType::Frame, width, height, dewarp.fy);
    calibration.cx = dewarp.cx;
    calibration.cy = dewarp.cy;
    calibration.b1 = dewarp.fx - dewarp.fy;
    calibration.k1 = dewarp.k1;
    calibration.k2 = dewarp.k2;
    calibration.k3 = dewarp.k3;
    calibration.p1 = dewarp.p2;  // OpenCV p2 -> engine p1
    calibration.p2 = dewarp.p1;  // OpenCV p1 -> engine p2
    return calibration;
}

/// True when an XMP optical-centre coordinate is an actual position inside the
/// image. Some firmware writes the DJI calibration fields with 0.0 placeholders
/// next to a real CalibratedFocalLength (an Autel XT705 packet has
/// CalibratedOpticalCenterX/Y = 0.0): reading 0 as an absolute pixel coordinate
/// put the principal point at the top-left corner (cx = -width/2), which
/// breaks matching over the whole block. Such a value is treated as unset, so
/// the principal point stays at the frame centre.
bool valid_optical_center(double value, int extent) {
    return std::isfinite(value) && value > 0.0 && value < static_cast<double>(extent);
}

/// A zero-distortion calibration from a focal length in pixels and the
/// principal point, given as absolute image coordinates when available. An
/// optical-centre coordinate outside the image is ignored (see
/// valid_optical_center) and that axis stays centred.
Calibration calibration_from_focal(double focal_pixels, const XmpReference& xmp, int width,
                                   int height) {
    Calibration calibration =
        Calibration::initial(CameraType::Frame, width, height, focal_pixels);
    if (xmp.calibrated_optical_center_x.has_value() &&
        valid_optical_center(*xmp.calibrated_optical_center_x, width)) {
        calibration.cx = *xmp.calibrated_optical_center_x - static_cast<double>(width) / 2.0;
    }
    if (xmp.calibrated_optical_center_y.has_value() &&
        valid_optical_center(*xmp.calibrated_optical_center_y, height)) {
        calibration.cy = *xmp.calibrated_optical_center_y - static_cast<double>(height) / 2.0;
    }
    return calibration;
}

/// The initial calibration a photo's XMP asks for, or nullopt when the packet
/// carries no usable lens calibration.
///
/// `DewarpFlag = 1` means the camera already undistorted the JPEG, so the
/// distortion coefficients must NOT be applied: the focal length and principal
/// point still describe the image, but the lens is treated as distortion-free.
/// In that case the calibrated focal length (and optical centre) is preferred,
/// falling back to the DewarpData focal. With the flag clear (or absent) the
/// full DewarpData model is used; a packet with only CalibratedFocalLength
/// yields a zero-distortion calibration at that focal.
std::optional<Calibration> calibration_from_xmp(const XmpReference& xmp, int width, int height) {
    const bool already_undistorted = xmp.dewarp_flag.has_value() && *xmp.dewarp_flag == 1;
    if (already_undistorted) {
        if (xmp.calibrated_focal_length.has_value() && *xmp.calibrated_focal_length > 0.0) {
            return calibration_from_focal(*xmp.calibrated_focal_length, xmp, width, height);
        }
        if (xmp.dewarp.has_value()) {
            std::optional<Calibration> calibration =
                calibration_from_dewarp(*xmp.dewarp, width, height);
            if (calibration.has_value()) {
                calibration->k1 = 0.0;
                calibration->k2 = 0.0;
                calibration->k3 = 0.0;
                calibration->p1 = 0.0;
                calibration->p2 = 0.0;
            }
            return calibration;
        }
        return std::nullopt;
    }
    if (xmp.dewarp.has_value()) {
        if (std::optional<Calibration> calibration =
                calibration_from_dewarp(*xmp.dewarp, width, height)) {
            return calibration;
        }
    }
    if (xmp.calibrated_focal_length.has_value() && *xmp.calibrated_focal_length > 0.0) {
        return calibration_from_focal(*xmp.calibrated_focal_length, xmp, width, height);
    }
    return std::nullopt;
}

#if defined(ALPHASHAPE_USE_PROJ)
/// True when the chunk's camera-reference slot is a projected CRS, i.e. one
/// whose grid north differs from true north by the meridian convergence.
bool camera_slot_is_projected(const Chunk& chunk) {
    const CRS& slot = chunk.camera_crs();
    if (!slot.is_set()) {
        return false;  // unset means the geographic default AddPhotos assumes
    }
    const crs::CoordinateSystem cs = slot;
    return cs.kind() == crs::CrsKind::Projected;
}

/// Turn the XMP parser's stored ZYX triple into the triple the chunk stores.
///
/// The stored convention is `R_wb = Rz(90) * to_matrix({yaw, -pitch, roll})`,
/// so the pitch sign is flipped before the decomposition and back after it.
/// When the camera slot is projected the body attitude also has to be
/// re-expressed from true north (the gimbal heading's frame) to the slot's grid
/// north, which is exactly `convert_orientation`'s world-frame relabelling.
Eigen::Vector3d orientation_in_chunk_order(const XmpOrientation& angles, const Chunk& chunk,
                                           const std::optional<Eigen::Vector2d>& lonlat) {
    const crs::RotationOrder order = reference::rotation_order_of(chunk);
    Eigen::Matrix3d body_attitude =
        crs::to_matrix(crs::EulerAngles{angles.yaw_deg, -angles.pitch_deg, angles.roll_deg,
                                        crs::RotationOrder::ZYX});
    bool converged = false;
    if (camera_slot_is_projected(chunk) && lonlat.has_value()) {
        const crs::CoordinateSystem geographic = crs::CoordinateSystem::from_epsg(4326);
        const crs::CoordinateSystem slot = chunk.camera_crs();
        const crs::EulerAngles internal{angles.yaw_deg, -angles.pitch_deg, angles.roll_deg,
                                        crs::RotationOrder::ZYX};
        const crs::EulerAngles moved = reference::convert_orientation(
            internal, geographic, slot, crs::CrsPoint{lonlat->x(), lonlat->y(), 0.0});
        body_attitude = crs::to_matrix(moved);
        converged = true;
    }
    const crs::EulerAngles out =
        (!converged && order == crs::RotationOrder::ZYX)
            ? crs::EulerAngles{angles.yaw_deg, -angles.pitch_deg, angles.roll_deg, order}
            : crs::from_matrix(body_attitude, order);
    return Eigen::Vector3d(out.yaw, -out.pitch, out.roll);
}
#endif

/// Everything one imported photo contributes to the chunk. Built up in locals
/// so a failure anywhere in the loop leaves the chunk untouched.
struct PendingCamera {
    Camera camera;
    std::shared_ptr<Frame> frame;
    SensorKey key;
    Sensor sensor;       ///< only meaningful when `needs_sensor` is true
    bool needs_sensor = false;
    std::size_t sensor_index = 0;  ///< index into known_keys == final sensor index
    std::string serial;
    /// The XMP lens calibration this photo asks for, when load_xmp_calibration
    /// is on and the packet carries one. Applied to the sensor once, below.
    std::optional<Calibration> xmp_calibration;
    /// True when the sensor's focal came from the unknown-lens fallback rather
    /// than EXIF/XMP metric data.
    bool focal_from_fallback = false;
};

std::int32_t next_camera_id(const Chunk& chunk) {
    std::int32_t max_id = -1;
    for (const Camera& camera : chunk.cameras()) {
        max_id = std::max(max_id, camera.id);
    }
    return max_id + 1;
}

std::int32_t next_frame_id(const Chunk& chunk) {
    std::int32_t max_id = -1;
    for (const auto& frame : chunk.frames()) {
        max_id = std::max(max_id, frame->id());
    }
    return max_id + 1;
}

bool same_path(const std::string& a, const std::string& b) {
    return fs::path(a).lexically_normal() == fs::path(b).lexically_normal();
}

/// The recursive import accepts exactly what the image loader can decode; the
/// predicate lives beside the decoders so the two lists cannot drift apart.
bool has_image_extension(const fs::path& path) {
    return has_supported_image_extension(path.string());
}

/// Every image file under `root`, recursively, sorted by path. Sorting is what
/// makes the import deterministic regardless of directory iteration order.
///
/// Hidden entries (a name starting with '.') and everything inside a hidden
/// directory are skipped, which is what users expect from a photo folder and
/// keeps tool metadata (".DS_Store", VCS directories) out of the import.
///
/// A read failure anywhere is a hard error rather than a silent stop: the
/// recursive iterator reports an error by advancing to the end, so a permission
/// problem would otherwise look like a short but successful import.
std::vector<std::string> images_under(const fs::path& root) {
    std::vector<std::string> files;
    std::error_code ec;
    fs::recursive_directory_iterator it(root, ec);
    if (ec) {
        throw ValueError("AddPhotos: cannot read '" + root.string() + "': " + ec.message());
    }
    const fs::recursive_directory_iterator end;
    for (; it != end;) {
        const fs::directory_entry& entry = *it;
        // Copied because `increment` invalidates the entry this iteration
        // refers to, and a failed increment lands on the end iterator.
        const fs::path current = entry.path();
        const bool hidden = current.filename().string().rfind('.', 0) == 0;
        std::error_code status_ec;
        const bool is_directory = entry.is_directory(status_ec);
        if (status_ec) {
            throw ValueError("AddPhotos: cannot stat '" + current.string() + "': " +
                             status_ec.message());
        }
        if (hidden) {
            if (is_directory) {
                it.disable_recursion_pending();
            }
        } else if (!is_directory) {
            std::error_code type_ec;
            if (entry.is_regular_file(type_ec)) {
                if (has_image_extension(current)) {
                    files.push_back(current.lexically_normal().string());
                }
            } else if (type_ec) {
                throw ValueError("AddPhotos: cannot stat '" + current.string() + "': " +
                                 type_ec.message());
            }
        }
        it.increment(ec);
        if (ec) {
            throw ValueError("AddPhotos: cannot read '" + root.string() + "' (at '" +
                             current.string() + "'): " + ec.message());
        }
    }
    std::sort(files.begin(), files.end());
    return files;
}

/// One "old=new" substitution pair.
struct Substitution {
    std::string from, to;
};

/// Parse the `substitute` parameter. A pair with an empty `old` is rejected
/// because replacing the empty string has no sensible meaning.
std::vector<Substitution> parse_substitutions(const std::vector<std::string>& pairs) {
    std::vector<Substitution> out;
    out.reserve(pairs.size());
    for (const std::string& pair : pairs) {
        const std::size_t equals = pair.find('=');
        if (equals == std::string::npos) {
            throw ValueError("AddPhotos: substitute entry '" + pair +
                             "' must be of the form old=new");
        }
        Substitution sub{pair.substr(0, equals), pair.substr(equals + 1)};
        if (sub.from.empty()) {
            throw ValueError("AddPhotos: substitute entry '" + pair +
                             "' has an empty old value");
        }
        out.push_back(std::move(sub));
    }
    return out;
}

/// Apply every substitution in order to a label.
std::string apply_substitutions(std::string label,
                                const std::vector<Substitution>& substitutions) {
    for (const Substitution& sub : substitutions) {
        std::size_t pos = 0;
        while ((pos = label.find(sub.from, pos)) != std::string::npos) {
            label.replace(pos, sub.from.size(), sub.to);
            pos += sub.to.size();
        }
    }
    return label;
}

}  // namespace

void AddPhotosTask::declare_params(Params& params) const {
    params.declare({"filenames", ParamType::StringList, std::monostate{},
                    "Image files to import, as a list of paths."});
    params.declare({"load_reference", ParamType::Bool, true,
                    "Load each photo's EXIF GPS position into its camera reference, "
                    "falling back to the XMP position when EXIF GPS is absent."});
    params.declare({"strip_extensions", ParamType::Bool, true,
                    "Label each camera with the file name without its extension."});
    params.declare({"load_xmp_accuracy", ParamType::Bool, false,
                    "Use the per-photo XMP RTK standard deviations as the reference "
                    "accuracy and record the GNSS fix status. A fixed or float solution "
                    "uses its reported deviations; any other reported status is inflated "
                    "to at least 0.5 m per axis."});
    params.declare({"load_xmp_orientation", ParamType::Bool, false,
                    "Store the XMP gimbal (or flight) yaw/pitch/roll as the camera "
                    "reference orientation."});
    params.declare({"load_xmp_calibration", ParamType::Bool, true,
                    "Seed each sensor's initial calibration from the DJI factory lens "
                    "calibration in the photo's XMP (DewarpData: focal length, principal "
                    "point and Brown-Conrady distortion). When the camera already "
                    "undistorted the JPEG (DewarpFlag=1) only the focal length and "
                    "principal point are used. Photos of one sensor share the first "
                    "photo's values. On by default; a photo without that XMP keeps the "
                    "EXIF-seeded calibration."});
    params.declare({"group_by_folder", ParamType::Bool, false,
                    "Create one camera group per source directory, labelled with the "
                    "directory name and typed as a folder group."});
    params.declare({"recursive", ParamType::Bool, false,
                    "When an entry of 'filenames' is a directory, import the image files "
                    "under it, including subdirectories, in sorted order."});
    params.declare({"substitute", ParamType::StringList, std::vector<std::string>{},
                    "Ordered \"old=new\" pairs applied to every imported camera label."});
    ParamSpec primary{"primary_channel", ParamType::Int, std::int64_t{0},
                      "Which stored sample of a multiband TIFF feeds the 8-bit pipeline "
                      "(0-based). 0 is the default and keeps the historical behaviour: a "
                      "grey, RGB or RGBA file decodes as before. A TIFF with more than four "
                      "samples is rejected by the default decode path; set 1..7 to read a "
                      "band of a chunky TIFF instead."};
    primary.minimum = std::int64_t{0};
    primary.maximum = std::int64_t{7};
    params.declare(primary);
}

std::vector<Stage> AddPhotosTask::stages() const {
    return {Stage{"import", 1}};  // one file per work item
}

void AddPhotosTask::apply(Document& document, Params& params, const Progress& progress) {
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("AddPhotos needs an active chunk");
    }

    const std::vector<std::string> filenames = params.get_string_list("filenames");
    if (filenames.empty()) {
        throw ValueError("AddPhotos: 'filenames' must not be empty");
    }
    const bool load_reference = params.get_bool("load_reference");
    const bool strip_extensions = params.get_bool("strip_extensions");
    const bool load_xmp_accuracy = params.get_bool("load_xmp_accuracy");
    const bool load_xmp_orientation = params.get_bool("load_xmp_orientation");
    const bool load_xmp_calibration = params.get_bool("load_xmp_calibration");
    const bool group_by_folder = params.get_bool("group_by_folder");
    const bool recursive = params.get_bool("recursive");
    const std::vector<Substitution> substitutions =
        parse_substitutions(params.get_string_list("substitute"));
    const std::int64_t primary_channel = params.get_int("primary_channel");
    if (primary_channel < 0 || primary_channel > 7) {
        throw ValueError("AddPhotos: primary_channel must be within 0..7");
    }
    // Any of these reads XMP; with all of them off the packet scan is skipped.
    const bool want_xmp =
        load_reference || load_xmp_accuracy || load_xmp_orientation || load_xmp_calibration;

    // -- resolve and de-duplicate before reading anything --------------------
    std::vector<std::string> absolute;
    absolute.reserve(filenames.size());
    for (const std::string& name : filenames) {
        if (name.empty()) {
            throw ValueError("AddPhotos: an empty file name was given");
        }
        // A relative path is resolved against the process's current directory,
        // which is what the user typed; storing the absolute form means the
        // reference stays valid no matter where the project is later opened.
        std::error_code ec;
        fs::path resolved = fs::absolute(fs::path(name), ec);
        if (ec) {
            resolved = fs::path(name);
        }
        resolved = resolved.lexically_normal();
        std::error_code dir_ec;
        if (fs::is_directory(resolved, dir_ec) && !dir_ec) {
            if (!recursive) {
                throw ValueError("AddPhotos: '" + resolved.string() +
                                 "' is a directory; enable 'recursive' to import its "
                                 "images");
            }
            const std::vector<std::string> found = images_under(resolved);
            if (found.empty()) {
                throw ValueError("AddPhotos: no images found under '" +
                                 resolved.string() + "'");
            }
            absolute.insert(absolute.end(), found.begin(), found.end());
            continue;
        }
        absolute.push_back(resolved.string());
    }
    for (std::size_t i = 0; i < absolute.size(); ++i) {
        for (std::size_t j = i + 1; j < absolute.size(); ++j) {
            if (same_path(absolute[i], absolute[j])) {
                throw ValueError("AddPhotos: '" + absolute[j] +
                                 "' appears twice in the list");
            }
        }
        for (const auto& frame : chunk->frames()) {
            if (same_path(frame->path(), absolute[i])) {
                throw ValueError("AddPhotos: '" + absolute[i] +
                                 "' is already in this chunk");
            }
        }
    }

    // -- read every file into locals ----------------------------------------
    const auto total = static_cast<double>(absolute.size());
    progress.update("import", 0.0);

    std::vector<PendingCamera> pending;
    pending.reserve(absolute.size());
    // Sensors discovered during this call, plus the ones the chunk already has,
    // so a second AddPhotos call reuses an existing sensor.
    std::vector<SensorKey> known_keys;
    known_keys.reserve(chunk->sensors().size() + absolute.size());
    for (const Sensor& sensor : chunk->sensors()) {
        known_keys.push_back(key_of(sensor));
    }
    // The first XMP lens calibration seen for each sensor, parallel to
    // known_keys. Only a sensor created in THIS call takes it (an existing
    // sensor already has its initial calibration); photos of one sensor share
    // the values, and a disagreement keeps the first and warns.
    std::vector<std::optional<Calibration>> sensor_xmp_calibration(known_keys.size());

    std::int32_t camera_id = next_camera_id(*chunk);
    std::int32_t frame_id = next_frame_id(*chunk);

    for (std::size_t i = 0; i < absolute.size(); ++i) {
        const std::string& path = absolute[i];
        if (progress.is_cancelled()) {
            throw CancelledError("AddPhotos was cancelled");
        }

        PendingCamera item;
        try {
            // Header-only: we need the dimensions, not the pixels.
            const ImageInfo info = read_image_info(path);
            const ExifData exif = read_exif(path);
            // XMP is read from the same file: a JPEG APP1 packet or TIFF tag
            // 700. Parsing never throws; an absent packet is an empty result.
            const XmpReference xmp =
                want_xmp && exif.xmp_packet.has_value() ? parse_xmp_reference(*exif.xmp_packet)
                                                        : XmpReference{};

            const std::optional<double> pixel_size_um = corrected_pixel_size_um(exif, info.width);
            if (Log::enabled(LogLevel::Info) && i == 0) {
                log(LogLevel::Info) << "AddPhotos: EXIF probe model=" << exif.model.value_or("-")
                                    << " f_mm=" << exif.focal_length_mm.value_or(-1.0)
                                    << " f35=" << exif.focal_length_35mm.value_or(-1.0)
                                    << " xres=" << exif.focal_plane_x_resolution.value_or(-1.0)
                                    << " yres=" << exif.focal_plane_y_resolution.value_or(-1.0)
                                    << " unit=" << exif.focal_plane_resolution_unit.value_or(-1)
                                    << " pxdim=" << exif.pixel_x_dimension.value_or(-1)
                                    << " pydim=" << exif.pixel_y_dimension.value_or(-1)
                                    << " orient=" << exif.orientation.value_or(-1)
                                    << " img=" << info.width << "x" << info.height;
            }
            const double focal_pixels = initial_focal_pixels(exif, info.width, info.height, pixel_size_um);
            const bool metric_focal =
                (exif.focal_length_mm.has_value() && *exif.focal_length_mm > 0.0 &&
                 pixel_size_um.has_value() && *pixel_size_um > 0.0) ||
                (exif.focal_length_35mm.has_value() && *exif.focal_length_35mm > 0.0);
            item.focal_from_fallback = !metric_focal;

            item.key = SensorKey{or_default(exif.make), or_default(exif.model),
                                 exif.focal_length_mm.value_or(0.0), info.width, info.height};

            item.serial = or_default(exif.body_serial);
            // The chunk's own sensors come first in known_keys, so match those
            // with the film-aware rule; sensors discovered earlier in THIS call
            // are still raw-image sensors and match on the plain key.
            const std::size_t fixed_count = chunk->sensors().size();
            std::size_t existing = known_keys.size();
            for (std::size_t k = 0; k < known_keys.size(); ++k) {
                const bool same = k < fixed_count
                                      ? matches_sensor(chunk->sensors()[k], item.key)
                                      : known_keys[k] == item.key;
                if (same) {
                    existing = k;
                    break;
                }
            }
            if (existing != known_keys.size()) {
                item.sensor_index = existing;
            } else {
                item.sensor_index = known_keys.size();
                known_keys.push_back(item.key);
                sensor_xmp_calibration.emplace_back();
                item.needs_sensor = true;
                item.sensor.label = sensor_label(item.key.model, item.key.focal_length_mm);
                item.sensor.type = CameraType::Frame;
                item.sensor.width = info.width;
                item.sensor.height = info.height;
                item.sensor.pixel_size_um = pixel_size_um.value_or(0.0);
                item.sensor.focal_length_mm = item.key.focal_length_mm;
                item.sensor.make = item.key.make;
                item.sensor.model = item.key.model;
                item.sensor.serial = item.serial;
                item.sensor.calibration = Calibration::initial(CameraType::Frame, info.width,
                                                              info.height, focal_pixels);
            }

            item.camera.id = camera_id++;
            const std::string stem_or_name =
                strip_extensions ? fs::path(path).stem().string()
                                 : fs::path(path).filename().string();
            item.camera.label = apply_substitutions(stem_or_name, substitutions);
            item.camera.orientation = exif.orientation.value_or(1);
            item.camera.enabled = false;  // not aligned yet

            if (load_reference && exif.gps.has_value()) {
                // EXIF GPS stays primary; XMP position is only the fallback.
                const GpsPosition& gps = *exif.gps;
                item.camera.reference.location = Eigen::Vector3d(
                    gps.longitude_deg, gps.latitude_deg,
                    gps.altitude_m.value_or(std::numeric_limits<double>::quiet_NaN()));
                item.camera.reference.enabled = true;
            } else if (load_reference && xmp.has_location()) {
                // AbsoluteAltitude is an ellipsoidal/MSL height we cannot
                // distinguish; RelativeAltitude is not a georeferenced height,
                // so it is deliberately not used as the location's z.
                item.camera.reference.location = Eigen::Vector3d(
                    *xmp.longitude_deg, *xmp.latitude_deg,
                    xmp.absolute_altitude_m.value_or(
                        std::numeric_limits<double>::quiet_NaN()));
                item.camera.reference.enabled = true;
            }

            if (load_xmp_accuracy) {
                // The status is recorded even when no usable deviation follows,
                // so a consumer-GNSS photo is not mistaken for a weighted RTK
                // one later. A non-fixed status inflates the accuracy inside
                // rtk_accuracy_m(); without any deviation the reference keeps
                // the chunk default rather than silently dropping the photo.
                item.camera.reference.rtk_flag = xmp.rtk_flag;
                if (const auto accuracy = xmp.rtk_accuracy_m()) {
                    item.camera.reference.accuracy =
                        Eigen::Vector3d((*accuracy)[0], (*accuracy)[1], (*accuracy)[2]);
                }
            }

            // A projected camera slot needs the position to turn a true-north
            // heading into grid north; either EXIF GPS or the XMP fallback is
            // enough. Without it the stored heading would be mislabelled.
            std::optional<Eigen::Vector2d> lonlat;
            if (xmp.has_location()) {
                lonlat = Eigen::Vector2d(*xmp.longitude_deg, *xmp.latitude_deg);
            } else if (exif.gps.has_value()) {
                lonlat = Eigen::Vector2d(exif.gps->longitude_deg, exif.gps->latitude_deg);
            }

            if (load_xmp_orientation) {
                if (const auto angles = xmp.orientation_zyx()) {
#if defined(ALPHASHAPE_USE_PROJ)
                    if (camera_slot_is_projected(*chunk) && !lonlat.has_value()) {
                        warn_orientation_skipped(
                            "the camera slot is projected but the photo has no position, "
                            "so the true-north heading cannot be turned into grid north");
                    } else {
                        item.camera.reference.orientation_deg =
                            orientation_in_chunk_order(*angles, *chunk, lonlat);
                    }
#else
                    // Without the CRS engine the chunk's rotation order and the
                    // meridian convergence cannot be resolved; storing the ZYX
                    // triple anyway would mislabel it in a non-ZYX chunk.
                    (void)angles;
                    (void)lonlat;
                    warn_orientation_skipped(
                        "this build has no CRS engine, so the rotation order cannot be resolved");
#endif
                }
            }

            // The DJI factory lens calibration, when the packet carries one and
            // the option is on. It is recorded per photo here and applied to the
            // sensor once, in the commit phase, so a sensor created by this call
            // takes the first photo's values and a later photo that disagrees
            // only warns. A sensor that already existed keeps its calibration.
            if (load_xmp_calibration) {
                item.xmp_calibration = calibration_from_xmp(xmp, info.width, info.height);
                if (item.xmp_calibration.has_value() && item.sensor_index >= fixed_count) {
                    std::optional<Calibration>& first =
                        sensor_xmp_calibration[item.sensor_index];
                    if (!first.has_value()) {
                        first = item.xmp_calibration;
                    } else if (!first->same_model(*item.xmp_calibration)) {
                        warn_calibration_disagrees();
                    }
                }
            }

            item.frame = std::make_shared<Frame>(path, info.width, info.height);
            item.frame->set_id(frame_id++);
            item.frame->set_camera_id(item.camera.id);
            // A non-zero primary channel is recorded per camera so the 8-bit
            // pipeline reads that band of a multiband TIFF. The default writes
            // nothing, keeping an ordinary import byte-identical.
            if (primary_channel > 0) {
                item.camera.meta.set(kMetaPrimaryChannel,
                                     std::to_string(primary_channel));
            }
        } catch (const std::exception& e) {
            throw Error("AddPhotos: '" + path + "': " + e.what());
        }

        pending.push_back(std::move(item));
        progress.update("import", static_cast<double>(i + 1) / total);
    }

    // -- commit: every file succeeded, so the chunk may change ----------------
    // known_keys began as the chunk's sensors in order and new keys were
    // appended in discovery order, which is exactly the order new sensors are
    // pushed below; so each item's sensor_index is already its final sensor_id
    // and nothing here can fail part-way.
    std::map<std::string, std::vector<std::int32_t>> folder_members;
    if (group_by_folder) {
        for (const PendingCamera& item : pending) {
            const fs::path parent = fs::path(item.frame->path()).parent_path();
            folder_members[parent.lexically_normal().string()].push_back(item.camera.id);
        }
    }

    // Sensors seeded from the unknown-lens fallback are marked on their cameras
    // so alignment can refine the lens and verify pairs without assuming it.
    std::vector<std::uint8_t> sensor_estimated(known_keys.size(), 0);
    for (const Camera& camera : chunk->cameras()) {
        if (camera.sensor_id >= 0 &&
            static_cast<std::size_t>(camera.sensor_id) < sensor_estimated.size()) {
            const std::string* flagged = camera.meta.find(kMetaFocalEstimated);
            if (flagged != nullptr && *flagged == "1") {
                sensor_estimated[static_cast<std::size_t>(camera.sensor_id)] = 1;
            }
        }
    }
    for (PendingCamera& item : pending) {
        if (item.needs_sensor) {
            bool estimated = item.focal_from_fallback;
            // A sensor created by this call takes the first XMP lens
            // calibration its photos carried, when the option is on. The
            // EXIF-seeded calibration stays otherwise.
            if (const std::optional<Calibration>& xmp_calibration =
                    sensor_xmp_calibration[item.sensor_index]) {
                item.sensor.calibration = *xmp_calibration;
                estimated = false;
                // Keep the reported pixel pitch consistent with the applied
                // focal: when EXIF gave a focal length in mm but no pitch, the
                // calibrated focal in pixels recovers it. A pitch EXIF already
                // supplied is left alone.
                if (item.sensor.pixel_size_um == 0.0 && item.sensor.focal_length_mm > 0.0 &&
                    xmp_calibration->f > 0.0) {
                    item.sensor.pixel_size_um =
                        item.sensor.focal_length_mm * 1000.0 / xmp_calibration->f;
                }
            }
            if (estimated) {
                sensor_estimated[item.sensor_index] = 1;
            }
            chunk->sensors().push_back(std::move(item.sensor));
        } else if (chunk->sensors()[item.sensor_index].serial != item.serial) {
            chunk->sensors()[item.sensor_index].serial.clear();  // mixed bodies
        }
        item.camera.sensor_id = static_cast<std::int32_t>(item.sensor_index);
        if (sensor_estimated[item.sensor_index] != 0) {
            item.camera.meta.set(kMetaFocalEstimated, "1");
        }
        chunk->cameras().push_back(std::move(item.camera));
        chunk->frames().push_back(std::move(item.frame));
    }

    if (group_by_folder) {
        for (const auto& [dir, ids] : folder_members) {
            CameraGroup* group = nullptr;
            for (CameraGroup& existing : chunk->camera_groups()) {
                if (existing.type == CameraGroupType::Folder && existing.folder == dir) {
                    group = &existing;
                    break;
                }
            }
            if (group == nullptr) {
                CameraGroup created;
                created.id = chunk->allocate_id();
                const std::string name = fs::path(dir).filename().string();
                created.label = name.empty() ? dir : name;
                created.type = CameraGroupType::Folder;
                created.folder = dir;
                chunk->camera_groups().push_back(std::move(created));
                group = &chunk->camera_groups().back();
            }
            for (const std::int32_t id : ids) {
                auto slot =
                    std::lower_bound(group->members.begin(), group->members.end(), id);
                if (slot == group->members.end() || *slot != id) {
                    group->members.insert(slot, id);
                }
            }
        }
        // Two folders named ".../100MEDIA" from different cards must not share
        // a label; the same rule the Folder grouping command applies.
        disambiguate_folder_labels(chunk->camera_groups());
    }
    progress.update("import", 1.0);
}

}  // namespace alphashape
