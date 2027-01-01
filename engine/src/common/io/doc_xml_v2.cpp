// doc.xml format v2: the multi-instance layout.
//
// Writer: every container of every chunk is emitted, all assets of every kind
// (not just the active one), and bulk data lives in per-chunk archive entries
// under "chunks/<chunk_id>/...". Containers are written only when non-empty, so
// a project with nothing in a kind carries no element for it. Attribute and
// child order is fixed, which makes a load/save of an untouched project
// reproduce identical bytes (ProjectV2.UntouchedChunkResaveIsByteStable).
//
// Reader: rebuilds the model from exactly that vocabulary. Unknown *elements*
// inside <chunk> are an error (writer/reader drift must not pass silently);
// unknown *attributes* are ignored. An asset element without a "path" is an
// empty asset of that kind, which is how an in-memory empty asset slot keeps
// its identity across a round-trip.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "base/io/zip.hpp"
#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "common/core/chunk.hpp"
#include "common/core/lazy_asset.hpp"
#include "common/core/sensor_film.hpp"
#include "common/io/doc_xml.hpp"
#include "common/core/frame.hpp"
#include "common/io/doc_xml_common.hpp"
#include "common/io/paths.hpp"
#include "common/io/sidecars.hpp"
#include "image/io/codec.hpp"
#include "image/io/image_io.hpp"

namespace alphashape::docxml {
namespace docxml_detail {

using sidecar::ByteReader;

// -- entry names ------------------------------------------------------------

constexpr const char* kTexturePrefix = "/texture_";

std::string chunk_prefix(const Chunk& chunk) {
    return "chunks/" + std::to_string(chunk.id());
}

std::string keypoint_entry(const Chunk& chunk, std::int32_t camera_id) {
    return chunk_prefix(chunk) + "/tie_points/camera_" +
           std::to_string(camera_id) + ".kpt";
}

std::string matches_entry(const Chunk& chunk) {
    return chunk_prefix(chunk) + "/tie_points/matches.bin";
}

constexpr const char* kDepthStoreManifestName = "depth_maps.json";

/// The archive directory (with trailing slash) holding a chunk's depth-map store.
std::string depth_store_dir(const Chunk& chunk) {
    return chunk_prefix(chunk) + "/depth_maps/store/";
}

std::string depth_store_tile_entry(const std::string& dir, std::int32_t camera_id, int tx,
                                   int ty) {
    return dir + std::to_string(camera_id) + "/" + std::to_string(ty) + "_" +
           std::to_string(tx) + ".dmt";
}

std::string tracks_entry(const Chunk& chunk) {
    return chunk_prefix(chunk) + "/tie_points/tracks.bin";
}

std::string track_covariance_entry(const Chunk& chunk) {
    return chunk_prefix(chunk) + "/tie_points/track_covariance.bin";
}

std::string depth_maps_entry(const Chunk& chunk, std::int32_t asset_id) {
    return chunk_prefix(chunk) + "/depth_maps/" + std::to_string(asset_id) + ".bin";
}

std::string point_cloud_entry(const Chunk& chunk, std::int32_t asset_id) {
    return chunk_prefix(chunk) + "/point_clouds/" + std::to_string(asset_id) + ".bin";
}

std::string mesh_entry(const Chunk& chunk, std::int32_t asset_id) {
    return chunk_prefix(chunk) + "/models/" + std::to_string(asset_id) + "/mesh.bin";
}

std::string texture_entry(const Chunk& chunk, std::int32_t asset_id, std::size_t page) {
    return chunk_prefix(chunk) + "/models/" + std::to_string(asset_id) + kTexturePrefix +
           std::to_string(page) + ".png";
}

std::string texture_map_entry(const Chunk& chunk, std::int32_t asset_id, const std::string& kind,
                              std::size_t page) {
    return chunk_prefix(chunk) + "/models/" + std::to_string(asset_id) + "/map_" + kind + "_" +
           std::to_string(page) + ".png";
}

std::string elevation_entry(const Chunk& chunk, std::int32_t asset_id) {
    return chunk_prefix(chunk) + "/elevations/" + std::to_string(asset_id) + ".tif";
}

std::string elevation_support_entry(const Chunk& chunk, std::int32_t asset_id) {
    return chunk_prefix(chunk) + "/elevations/" + std::to_string(asset_id) +
           ".support.bin";
}

std::string elevation_edited_entry(const Chunk& chunk, std::int32_t asset_id) {
    return chunk_prefix(chunk) + "/elevations/" + std::to_string(asset_id) +
           ".edited.bin";
}

std::string ortho_entry(const Chunk& chunk, std::int32_t asset_id) {
    return chunk_prefix(chunk) + "/orthomosaics/" + std::to_string(asset_id) + ".tif";
}

std::string ortho_labels_entry(const Chunk& chunk, std::int32_t asset_id) {
    return chunk_prefix(chunk) + "/orthomosaics/" + std::to_string(asset_id) +
           ".labels.bin";
}

std::string ortho_bands_entry(const Chunk& chunk, std::int32_t asset_id) {
    return chunk_prefix(chunk) + "/orthomosaics/" + std::to_string(asset_id) +
           ".bands.tif";
}

std::string mask_entry(const Chunk& chunk, int camera_id) {
    return chunk_prefix(chunk) + "/masks/" + std::to_string(camera_id) + ".bin";
}

std::string shapes_entry(const Chunk& chunk) {
    return chunk_prefix(chunk) + "/shapes.shp";
}

std::string trajectory_entry(const Chunk& chunk, std::int32_t asset_id) {
    return chunk_prefix(chunk) + "/trajectories/" + std::to_string(asset_id) + ".bin";
}

std::string frames_entry(const Chunk& chunk) {
    return chunk_prefix(chunk) + "/frames.bin";
}

std::string tiled_model_entry(const Chunk& chunk, std::int32_t asset_id) {
    return chunk_prefix(chunk) + "/tiled_models/" + std::to_string(asset_id) + ".bin";
}

std::string panorama_entry(const Chunk& chunk, std::int32_t asset_id) {
    return chunk_prefix(chunk) + "/panorama_" + std::to_string(asset_id) + ".png";
}

// -- vocabulary -------------------------------------------------------------

std::string marker_type_name(MarkerType type) {
    switch (type) {
        case MarkerType::Regular: return "regular";
        case MarkerType::Vertex: return "vertex";
        case MarkerType::Fiducial: return "fiducial";
    }
    return "regular";
}

MarkerType parse_marker_type(const std::string& s) {
    if (s == "regular") return MarkerType::Regular;
    if (s == "vertex") return MarkerType::Vertex;
    if (s == "fiducial") return MarkerType::Fiducial;
    throw ProjectIOError("doc.xml: unknown marker type '" + s + "'");
}

std::string camera_group_type_name(CameraGroupType type) {
    switch (type) {
        case CameraGroupType::None: return "none";
        case CameraGroupType::Folder: return "folder";
        case CameraGroupType::Station: return "station";
        case CameraGroupType::Fixed: return "fixed";
    }
    return "none";
}

CameraGroupType parse_camera_group_type(const std::string& s) {
    if (s == "none") return CameraGroupType::None;
    if (s == "folder") return CameraGroupType::Folder;
    if (s == "station") return CameraGroupType::Station;
    if (s == "fixed") return CameraGroupType::Fixed;
    throw ProjectIOError("doc.xml: unknown camera group type '" + s + "'");
}

std::string film_transform_name(FilmTransformType type) {
    return type == FilmTransformType::Projective ? "projective" : "affine";
}

FilmTransformType parse_film_transform(const std::string& s) {
    if (s == "affine") return FilmTransformType::Affine;
    if (s == "projective") return FilmTransformType::Projective;
    throw ProjectIOError("doc.xml: unknown film transform type '" + s + "'");
}

std::string fiducial_detector_name(FiducialDetector detector) {
    switch (detector) {
        case FiducialDetector::FrameCorner: return "frame_corner";
        case FiducialDetector::Circle: return "circle";
        case FiducialDetector::Corner: return "corner";
    }
    return "circle";
}

FiducialDetector parse_fiducial_detector(const std::string& s) {
    if (s == "frame_corner") return FiducialDetector::FrameCorner;
    if (s == "circle") return FiducialDetector::Circle;
    if (s == "corner") return FiducialDetector::Corner;
    throw ProjectIOError("doc.xml: unknown fiducial detector '" + s + "'");
}

/// A finite film coordinate. Stored values are millimetres; a non-finite value
/// would poison every later transform fit.
double parse_film_value(const XmlNode& e, const char* name) {
    const double value = parse_double(require_attr(e, name));
    if (!std::isfinite(value)) {
        throw ProjectIOError(std::string("doc.xml: non-finite <") + e.name + "> " +
                             name + " value");
    }
    return value;
}

std::string shape_type_name(ShapeType type) {
    switch (type) {
        case ShapeType::Point: return "point";
        case ShapeType::Polyline: return "polyline";
        case ShapeType::Polygon: return "polygon";
    }
    return "point";
}

ShapeType parse_shape_type(const std::string& s) {
    if (s == "point") return ShapeType::Point;
    if (s == "polyline") return ShapeType::Polyline;
    if (s == "polygon") return ShapeType::Polygon;
    throw ProjectIOError("doc.xml: unknown shape type '" + s + "'");
}

std::string endpoint_kind_name(ScalebarEndpoint::Kind kind) {
    return kind == ScalebarEndpoint::Kind::Camera ? "camera" : "marker";
}

ScalebarEndpoint::Kind parse_endpoint_kind(const std::string& s) {
    if (s == "marker") return ScalebarEndpoint::Kind::Marker;
    if (s == "camera") return ScalebarEndpoint::Kind::Camera;
    throw ProjectIOError("doc.xml: unknown scalebar endpoint kind '" + s + "'");
}

std::string id_list(const std::vector<std::int32_t>& ids) {
    std::string out;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (i != 0) out += ' ';
        out += std::to_string(ids[i]);
    }
    return out;
}

std::vector<std::int32_t> parse_id_list(const std::string& s) {
    std::vector<std::int32_t> out;
    for (const std::string& token : split_strings(s)) {
        out.push_back(parse_i32(token));
    }
    return out;
}

/// Space-separated doubles; used for the 3x3 marker position covariance.
std::string covariance9(const Eigen::Matrix3d& m) {
    double values[9];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) values[r * 3 + c] = m(r, c);
    }
    return join(values, 9);
}

Eigen::Matrix3d parse_covariance9(const std::string& s) {
    const std::vector<double> v = parse_doubles(s);
    if (v.size() != 9) {
        throw ProjectIOError("doc.xml: expected 9 numbers for a covariance");
    }
    Eigen::Matrix3d m;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) m(r, c) = v[static_cast<std::size_t>(r * 3 + c)];
    }
    return m;
}

/// Exact-zero test used to decide whether an optional covariance is written.
/// A component that is merely tiny still counts as data.
bool covariance_is_zero(const Eigen::Matrix3d& m) {
    return m.cwiseAbs().maxCoeff() == 0.0;
}

bool covariance_is_finite(const Eigen::Matrix3d& m) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            if (!std::isfinite(m(r, c))) {
                return false;
            }
        }
    }
    return true;
}

// -- writer: identity attributes shared by every asset element ---------------

/// Write the slot's identity (id, label, group, enabled, meta) on its element.
/// Every asset element carries these, including the empty ones, so an asset
/// that exists in memory but holds no payload keeps its identity.
template <class Slot>
void write_slot_identity(const Slot& slot, XmlNode& e) {
    set_attr(e, "id", std::to_string(slot.id));
    set_attr(e, "label", slot.label);
    if (slot.group_id >= 0) {
        set_attr(e, "group", std::to_string(slot.group_id));
    }
    if (!slot.enabled) {
        set_attr(e, "enabled", "false");
    }
    if (!slot.meta.items.empty()) {
        write_meta(slot.meta, e);
    }
}

/// Read the identity attributes back onto a slot. `id` is required: an asset
/// element the writer emitted always carries it.
template <class Slot>
void read_slot_identity(const XmlNode& e, Slot& slot) {
    slot.id = parse_i32(require_attr(e, "id"));
    slot.label = attr_or(e, "label", std::string());
    const std::string* group = find_attr(e, "group");
    slot.group_id = group != nullptr ? parse_i32(*group) : -1;
    slot.enabled = attr_or(e, "enabled", "true") != "false";
    read_meta(find_child(e, "meta"), slot.meta);
}

// -- writer: payloads that were never decoded --------------------------------

/// Names the archive entry a carried-over attribute should point to in the new
/// archive. `parent` is the record's parent (the record itself for the root),
/// `index` the record's position among same-named siblings, `attr` the entry
/// attribute being renamed.
using CarryName = std::function<std::string(const LazyRecord& parent, const LazyRecord& node,
                                            std::size_t index, const std::string& attr)>;

/// True for an attribute whose value names an archive entry.
bool is_entry_attr(const std::string& name) {
    return name == "path" ||
           (name.size() > 5 && name.compare(name.size() - 5, 5, "_path") == 0);
}

const std::string* record_attr(const LazyRecord& record, const std::string& name) {
    for (const auto& attr : record.attrs) {
        if (attr.first == name) {
            return &attr.second;
        }
    }
    return nullptr;
}

/// Copy one stored entry of the source archive into `sink` under a new name.
void carry_entry(const ZipSource& archive, const std::string& from, const std::string& to,
                 ZipSink& sink) {
    if (sink.contains(to)) {
        throw ProjectIOError("project archive: two entries named '" + to + "'");
    }
    sink.add_copy(to, archive, from);
}

/// Re-emit `node` (and its children) on `dst`, copying every entry it names.
/// The record that results, with the new entry names, goes to `out`.
void carry_node(const ZipSource& archive, const LazyRecord& parent, const LazyRecord& node,
                std::size_t index, XmlNode& dst, LazyRecord& out, ZipSink& sink,
                const CarryName& name) {
    out.element = node.element;
    for (const auto& attr : node.attrs) {
        if (is_entry_attr(attr.first)) {
            const std::string entry = name(parent, node, index, attr.first);
            carry_entry(archive, attr.second, entry, sink);
            set_attr(dst, attr.first, entry);
            out.attrs.emplace_back(attr.first, entry);
        } else {
            set_attr(dst, attr.first, attr.second);
            out.attrs.emplace_back(attr.first, attr.second);
        }
    }
    std::map<std::string, std::size_t> seen;
    for (const LazyRecord& child : node.children) {
        XmlNode& child_dst = add_child(dst, child.element);
        out.children.emplace_back();
        carry_node(archive, node, child, seen[child.element]++, child_dst, out.children.back(),
                   sink, name);
    }
}

/// Write a payload that is still in the project archive: the stored description
/// goes onto `e` and the stored entries are copied across as they are, so
/// nothing is decoded or encoded. When the save replaces the archive the
/// payload was read from, `context.rebind_log` makes the payload point at the
/// new entry names afterwards.
void carry_payload(const std::shared_ptr<LazyAsset>& lazy, XmlNode& e, ZipSink& sink,
                   const IoContext& context, const CarryName& name) {
    if (lazy == nullptr || lazy->records().empty()) {
        throw ProjectIOError("a payload left in the archive has no stored description");
    }
    const LazyRecord& root = lazy->records().front();
    LazyRecord updated;
    lazy->source()->with_reader([&](const ZipSource& archive) {
        carry_node(archive, root, root, 0, e, updated, sink, name);
    });
    LazyAsset::count_carried();
    if (context.rebind_log != nullptr) {
        context.rebind_log->items.push_back({lazy, {std::move(updated)}});
    }
}

// -- writer: the chunk ------------------------------------------------------

/// Film settings, written only when enabled so a project without fiducial
/// data serialises byte-identically to an older build.
void write_film(const FilmSettings& film, XmlNode& sensor) {
    if (!film.enabled) {
        return;
    }
    XmlNode& e = add_child(sensor, "film");
    set_attr(e, "transform", film_transform_name(film.transform));
    set_attr(e, "detector", fiducial_detector_name(film.detector));
    set_attr(e, "corners", film.search_corners ? "1" : "0");
    set_attr(e, "sides", film.search_sides ? "1" : "0");
    // The normalised-image geometry stays out of the file until it
    // is known, so a detector-only project serialises byte-identically.
    if (film.resolution_mm_per_px > 0.0) {
        set_attr(e, "resolution", fmt(film.resolution_mm_per_px));
    }
    if (film.film_size_mm.x() > 0.0 && film.film_size_mm.y() > 0.0) {
        set_attr(e, "size_x", fmt(film.film_size_mm.x()));
        set_attr(e, "size_y", fmt(film.film_size_mm.y()));
    }
    // Marks a calibration already expressed in normalised pixels. Written only
    // when true, so a pre-normalisation project keeps its compact form.
    if (film.calibration_normalised) {
        set_attr(e, "normalised", "1");
    }
    std::vector<std::string> labels;
    for (const Fiducial& fiducial : film.fiducials) {
        if (fiducial.label.empty()) {
            throw ProjectIOError("doc.xml: a <fiducial> has an empty label");
        }
        if (!fiducial.film_mm.allFinite()) {
            throw ProjectIOError("doc.xml: fiducial '" + fiducial.label +
                                 "' has a non-finite film position");
        }
        if (std::find(labels.begin(), labels.end(), fiducial.label) != labels.end()) {
            throw ProjectIOError("doc.xml: duplicate fiducial label '" +
                                 fiducial.label + "'");
        }
        labels.push_back(fiducial.label);
        XmlNode& mark = add_child(e, "fiducial");
        set_attr(mark, "label", fiducial.label);
        set_attr(mark, "x", fmt(fiducial.film_mm.x()));
        set_attr(mark, "y", fmt(fiducial.film_mm.y()));
    }
}

void write_sensors(const Chunk& chunk, XmlNode& node) {
    XmlNode& sensors = add_child(node, "sensors");
    for (std::size_t i = 0; i < chunk.sensors().size(); ++i) {
        const Sensor& s = chunk.sensors()[i];
        XmlNode& e = add_child(sensors, "sensor");
        set_attr(e, "id", std::to_string(i));
        set_attr(e, "label", s.label);
        set_attr(e, "type", camera_type_name(s.type));
        set_attr(e, "width", std::to_string(s.width));
        set_attr(e, "height", std::to_string(s.height));
        set_attr(e, "pixel_size", fmt(s.pixel_size_um));
        set_attr(e, "focal_length", fmt(s.focal_length_mm));
        set_attr(e, "make", s.make);
        set_attr(e, "model", s.model);
        set_attr(e, "serial", s.serial);
        write_calibration(s.calibration, e);
        set_attr(e, "fixed_params", join_strings(s.fixed_params));
        // Written only when the sensor is a slave, so a project without master
        // links serialises byte-identically to an older build.
        if (s.master_sensor_id >= 0) {
            set_attr(e, "master", std::to_string(s.master_sensor_id));
        }
        write_film(s.film, e);
        // Optional antenna mount. Written only when one is recorded,
        // so a project without antenna data serialises byte-identically.
        if (s.antenna.is_set() || s.antenna.boresight_deg.has_value()) {
            XmlNode& antenna = add_child(e, "antenna");
            set_attr(antenna, "offset", vec3(s.antenna.offset_m));
            if (s.antenna.boresight_deg.has_value()) {
                set_attr(antenna, "boresight", vec3(*s.antenna.boresight_deg));
            }
        }
        // Optional rolling-shutter exposure; absent for a global shutter.
        if (!(s.rolling_shutter == RollingShutter{})) {
            XmlNode& rs = add_child(e, "rolling_shutter");
            set_attr(rs, "enabled", fmt_bool(s.rolling_shutter.enabled));
            set_attr(rs, "readout", fmt(s.rolling_shutter.readout_time_s));
            set_attr(rs, "line_delay", fmt(s.rolling_shutter.line_delay_s));
            set_attr(rs, "direction", std::to_string(s.rolling_shutter.direction));
        }
        // Optional lens falloff model; absent when none exists.
        if (!s.vignetting.empty()) {
            XmlNode& vig = add_child(e, "vignetting");
            set_attr(vig, "model",
                     s.vignetting.model == Vignetting::Model::Radial ? "radial"
                                                                      : "bivariate");
            set_attr(vig, "degree", std::to_string(s.vignetting.degree));
            set_attr(vig, "coeffs",
                     join(s.vignetting.coeffs.data(), s.vignetting.coeffs.size()));
        }
    }
}

void write_cameras(const Chunk& chunk, XmlNode& node) {
    XmlNode& cameras = add_child(node, "cameras");
    for (const Camera& c : chunk.cameras()) {
        XmlNode& e = add_child(cameras, "camera");
        set_attr(e, "id", std::to_string(c.id));
        set_attr(e, "sensor_id", std::to_string(c.sensor_id));
        set_attr(e, "label", c.label);
        set_attr(e, "enabled", fmt_bool(c.enabled));
        // Written only when true, so an unselected project keeps the older
        // byte layout and an older reader simply ignores the attribute.
        if (c.selected) {
            set_attr(e, "selected", "true");
        }
        set_attr(e, "orientation", std::to_string(c.orientation));
        set_attr(e, "transform", matrix4(c.pose));
        // Posterior covariances. Written only when non-zero, so a
        // project without covariance is byte-identical to an older build's. A
        // non-finite matrix is refused here rather than written and then
        // rejected by our own reader.
        if (!covariance_is_zero(c.location_covariance)) {
            if (!covariance_is_finite(c.location_covariance)) {
                throw ProjectIOError("camera " + std::to_string(c.id) +
                                     ": location_covariance is not finite");
            }
            set_attr(e, "location_covariance", covariance9(c.location_covariance));
        }
        if (!covariance_is_zero(c.rotation_covariance)) {
            if (!covariance_is_finite(c.rotation_covariance)) {
                throw ProjectIOError("camera " + std::to_string(c.id) +
                                     ": rotation_covariance is not finite");
            }
            set_attr(e, "rotation_covariance", covariance9(c.rotation_covariance));
        }
        // A reference is written only when a location was set. z may be nan
        // (no GNSS altitude); fmt() emits "nan", which parse_double accepts.
        // Every accuracy component must be finite and strictly positive: a
        // zero or negative sigma is not a valid weight, and a NaN would poison
        // the adjustment's information matrix.
        if (c.reference.location.has_value()) {
            const Eigen::Vector3d& acc = c.reference.accuracy;
            if (!std::isfinite(acc.x()) || !std::isfinite(acc.y()) ||
                !std::isfinite(acc.z()) || !(acc.x() > 0.0) || !(acc.y() > 0.0) ||
                !(acc.z() > 0.0)) {
                throw ProjectIOError("camera " + std::to_string(c.id) +
                                     ": reference accuracy must be finite and positive");
            }
            XmlNode& ref = add_child(e, "reference");
            set_attr(ref, "x", fmt((*c.reference.location).x()));
            set_attr(ref, "y", fmt((*c.reference.location).y()));
            set_attr(ref, "z", fmt((*c.reference.location).z()));
            set_attr(ref, "accuracy", vec3(acc));
            // Optional measured orientation. Written only when set so
            // a project without orientation references is byte-identical to an
            // older build's output. The triple is in the chunk rotation order.
            if (c.reference.orientation_deg.has_value()) {
                const Eigen::Vector3d& angles = *c.reference.orientation_deg;
                set_attr(ref, "yaw", fmt(angles.x()));
                set_attr(ref, "pitch", fmt(angles.y()));
                set_attr(ref, "roll", fmt(angles.z()));
            }
            // Optional per-axis attitude accuracy. Omitted when
            // unset so an older project round-trips byte-identically, like the
            // orientation triple above.
            if (c.reference.rotation_accuracy_deg.has_value()) {
                const Eigen::Vector3d& rot_acc = *c.reference.rotation_accuracy_deg;
                if (!std::isfinite(rot_acc.x()) || !std::isfinite(rot_acc.y()) ||
                    !std::isfinite(rot_acc.z()) || !(rot_acc.x() > 0.0) ||
                    !(rot_acc.y() > 0.0) || !(rot_acc.z() > 0.0)) {
                    throw ProjectIOError(
                        "camera " + std::to_string(c.id) +
                        ": reference rotation accuracy must be finite and positive");
                }
                set_attr(ref, "rotation_accuracy", vec3(rot_acc));
            }
            // Optional GNSS fix status that came with the position. Omitted
            // when unset so projects measured without it stay byte-identical.
            if (c.reference.rtk_flag.has_value()) {
                set_attr(ref, "rtk_flag", std::to_string(*c.reference.rtk_flag));
            }
            set_attr(ref, "enabled", c.reference.enabled ? "1" : "0");
        }
        // Per-scan film geometry. Both children are optional, so a
        // camera without fiducial data keeps the exact older byte layout.
        if (c.film_transform.has_value()) {
            if (!c.film_transform->allFinite()) {
                throw ProjectIOError("camera " + std::to_string(c.id) +
                                     ": film_transform is not finite");
            }
            XmlNode& ft = add_child(e, "film_transform");
            set_attr(ft, "values", covariance9(*c.film_transform));
        }
        for (std::size_t i = 0; i < c.fiducial_pixels.size(); ++i) {
            if (!c.fiducial_pixels[i].has_value()) {
                continue;
            }
            const Eigen::Vector2d& pixel = *c.fiducial_pixels[i];
            if (!pixel.allFinite()) {
                throw ProjectIOError("camera " + std::to_string(c.id) +
                                     ": fiducial " + std::to_string(i) +
                                     " is not finite");
            }
            XmlNode& mark = add_child(e, "fiducial");
            set_attr(mark, "index", std::to_string(i));
            set_attr(mark, "u", fmt(pixel.x()));
            set_attr(mark, "v", fmt(pixel.y()));
        }
        // Per-camera metadata: only when present, so a project
        // without analysis results keeps the older byte layout.
        if (!c.meta.items.empty()) {
            write_meta(c.meta, e);
        }
    }
}

void write_camera_groups(const Chunk& chunk, XmlNode& node) {
    if (chunk.camera_groups().empty()) {
        return;
    }
    XmlNode& groups = add_child(node, "camera_groups");
    for (const CameraGroup& g : chunk.camera_groups()) {
        XmlNode& e = add_child(groups, "group");
        set_attr(e, "id", std::to_string(g.id));
        set_attr(e, "label", g.label);
        set_attr(e, "type", camera_group_type_name(g.type));
        set_attr(e, "members", id_list(g.members));
        if (!g.folder.empty()) {
            set_attr(e, "folder", g.folder);
        }
        for (const RigOffset& offset : g.rig) {
            XmlNode& r = add_child(e, "rig");
            set_attr(r, "camera", std::to_string(offset.camera_id));
            double values[12];
            for (std::size_t k = 0; k < 9; ++k) values[k] = offset.rotation[k];
            for (std::size_t k = 0; k < 3; ++k) values[9 + k] = offset.translation[k];
            set_attr(r, "pose", join(values, 12));
        }
    }
}

void write_components(const Chunk& chunk, XmlNode& node) {
    if (chunk.components().empty()) {
        return;
    }
    XmlNode& components = add_child(node, "components");
    for (const Component& c : chunk.components()) {
        XmlNode& e = add_child(components, "component");
        set_attr(e, "id", std::to_string(c.id));
        set_attr(e, "label", c.label);
        set_attr(e, "cameras", id_list(c.camera_ids));
        set_attr(e, "placed", c.placed ? "1" : "0");
    }
}

void write_frames(const Chunk& chunk, XmlNode& node, ZipSink& sink,
                  const IoContext& context) {
    if (chunk.frames().empty()) {
        return;
    }
    // The element text and frames.bin must agree, so both take the stored form:
    // relative to the project when that is possible.
    std::vector<std::shared_ptr<Frame>> stored;
    stored.reserve(chunk.frames().size());
    for (const auto& f : chunk.frames()) {
        auto copy = std::make_shared<Frame>(f->path(), f->width(), f->height());
        copy->set_id(f->id());
        copy->set_camera_id(f->camera_id());
        copy->set_path(
            path_for_storage(f->path(), context.project_dir, context.absolute_paths));
        stored.push_back(std::move(copy));
    }
    sink.add(frames_entry(chunk), sidecar::encode_frames(stored));
    XmlNode& frames = add_child(node, "frames");
    set_attr(frames, "path", frames_entry(chunk));
    for (const auto& f : stored) {
        XmlNode& e = add_child(frames, "frame");
        set_attr(e, "id", std::to_string(f->id()));
        set_attr(e, "path", f->path());
        set_attr(e, "width", std::to_string(f->width()));
        set_attr(e, "height", std::to_string(f->height()));
        set_attr(e, "camera_id", std::to_string(f->camera_id()));
    }
}

void write_markers(const Chunk& chunk, XmlNode& node) {
    if (chunk.markers().empty() && chunk.marker_groups().empty()) {
        return;
    }
    XmlNode& markers = add_child(node, "markers");
    for (const Marker& marker : chunk.markers()) {
        XmlNode& e = add_child(markers, "marker");
        set_attr(e, "id", std::to_string(marker.id));
        set_attr(e, "label", marker.label);
        if (marker.group_id >= 0) {
            set_attr(e, "group", std::to_string(marker.group_id));
        }
        set_attr(e, "type", marker_type_name(marker.type));
        // Projections: one <projection> child per camera measurement. The
        // writer emits them in vector order; the validator (run by the caller)
        // has already established they are sorted and unique.
        if (!marker.projections.empty()) {
            set_attr(e, "projections", std::to_string(marker.projections.size()));
            for (const MarkerProjection& p : marker.projections) {
                XmlNode& proj = add_child(e, "projection");
                set_attr(proj, "camera_id", std::to_string(p.camera_id));
                set_attr(proj, "pixel", vec2(p.pixel.x(), p.pixel.y()));
                if (!p.enabled) {
                    set_attr(proj, "enabled", "false");
                }
            }
        }
        if (!marker.meta.items.empty()) {
            write_meta(marker.meta, e);
        }
        if (marker.reference.has_value()) {
            const Eigen::Vector3d& r = *marker.reference;
            set_attr(e, "location", vec3(r));
            set_attr(e, "reference_accuracy", vec3(marker.reference_accuracy));
        }
        if (marker.position.has_value()) {
            set_attr(e, "location_estimate", vec3(*marker.position));
            set_attr(e, "position_covariance", covariance9(marker.position_covariance));
        }
        if (marker.pinned) set_attr(e, "pinned", "1");
        if (marker.valid) set_attr(e, "valid", "1");
        if (marker.internal) set_attr(e, "internal", "1");
    }
    if (!chunk.marker_groups().empty()) {
        XmlNode& groups = add_child(markers, "marker_groups");
        for (const MarkerGroup& g : chunk.marker_groups()) {
            XmlNode& e = add_child(groups, "group");
            set_attr(e, "id", std::to_string(g.id));
            set_attr(e, "label", g.label);
            set_attr(e, "members", id_list(g.members));
        }
    }
}

void write_scalebars(const Chunk& chunk, XmlNode& node) {
    if (chunk.scalebars().empty()) {
        return;
    }
    XmlNode& scalebars = add_child(node, "scalebars");
    for (const Scalebar& bar : chunk.scalebars()) {
        XmlNode& e = add_child(scalebars, "scalebar");
        set_attr(e, "id", std::to_string(bar.id));
        set_attr(e, "label", bar.label);
        set_attr(e, "from_kind", endpoint_kind_name(bar.from.kind));
        set_attr(e, "from_id", std::to_string(bar.from.id));
        set_attr(e, "to_kind", endpoint_kind_name(bar.to.kind));
        set_attr(e, "to_id", std::to_string(bar.to.id));
        set_attr(e, "reference_length", fmt(bar.reference_length_m));
        set_attr(e, "reference_accuracy", fmt(bar.reference_accuracy_m));
        set_attr(e, "estimated_length", fmt(bar.estimated_length_m));
    }
}

void write_tie_points(const Chunk& chunk, XmlNode& node, ZipSink& sink,
                      const IoContext& context) {
    if (chunk.tie_points_pending()) {
        XmlNode& container = add_child(node, "tie_points");
        carry_payload(chunk.tie_points_lazy(), container, sink, context,
                      [&chunk](const LazyRecord&, const LazyRecord& rec, std::size_t,
                               const std::string& attr) {
                          if (rec.element == "keypoint_set") {
                              const std::string* camera = record_attr(rec, "camera_id");
                              if (camera == nullptr) {
                                  throw ProjectIOError("stored <keypoint_set> has no camera_id");
                              }
                              return keypoint_entry(chunk, parse_i32(*camera));
                          }
                          if (rec.element == "matches") {
                              return matches_entry(chunk);
                          }
                          return attr == "covariance_path" ? track_covariance_entry(chunk)
                                                           : tracks_entry(chunk);
                      });
        return;
    }
    const TiePoints& tie_points = chunk.tie_points_unloaded();
    // Only when there is something to say: an unpopulated chunk must not carry
    // an empty <tie_points>, so EmptyContainersAreOmitted holds.
    if (tie_points.keypoint_sets.empty() && tie_points.matches.empty() &&
        tie_points.tracks.empty()) {
        return;
    }
    XmlNode& container = add_child(node, "tie_points");
    for (const KeypointSet& set : tie_points.keypoint_sets) {
        if (!set.consistent()) {
            throw ProjectIOError("keypoints and descriptors disagree for camera " +
                                 std::to_string(set.camera_id));
        }
        const std::string entry = keypoint_entry(chunk, set.camera_id);
        if (sink.contains(entry)) {
            throw ProjectIOError("two keypoint sets for camera " +
                                 std::to_string(set.camera_id));
        }
        sink.add(entry, sidecar::encode_keypoints(set));
        XmlNode& e = add_child(container, "keypoint_set");
        set_attr(e, "camera_id", std::to_string(set.camera_id));
        set_attr(e, "count", std::to_string(set.keypoints.size()));
        set_attr(e, "path", entry);
    }
    if (!tie_points.matches.empty()) {
        sink.add(matches_entry(chunk), sidecar::encode_matches(tie_points.matches));
        XmlNode& e = add_child(container, "matches");
        set_attr(e, "pairs", std::to_string(tie_points.matches.size()));
        set_attr(e, "path", matches_entry(chunk));
    }
    if (!tie_points.tracks.empty()) {
        sink.add(tracks_entry(chunk), sidecar::encode_tracks(tie_points.tracks));
        XmlNode& e = add_child(container, "tracks");
        set_attr(e, "count", std::to_string(tie_points.tracks.size()));
        set_attr(e, "path", tracks_entry(chunk));
        // The covariance companion exists only when at least one track has
        // one, so a project without covariance gains no entry and no attribute.
        const bool any_covariance = std::any_of(
            tie_points.tracks.begin(), tie_points.tracks.end(),
            [](const Track& track) { return track.covariance.has_value(); });
        if (any_covariance) {
            const std::string entry = track_covariance_entry(chunk);
            sink.add(entry, sidecar::encode_track_covariance(tie_points.tracks));
            set_attr(e, "covariance_path", entry);
        }
    }
}

void write_depth_map_sets(const Chunk& chunk, XmlNode& node, ZipSink& sink,
                          const IoContext& context) {
    if (chunk.depth_map_sets_unloaded().empty() && chunk.depth_map_store() == nullptr) {
        return;
    }
    XmlNode& container = add_child(node, "depth_map_sets");
    for (const DepthMapsAsset& asset : chunk.depth_map_sets_unloaded()) {
        XmlNode& e = add_child(container, "depth_maps");
        write_slot_identity(asset, e);
        if (asset.id == chunk.active_depth_maps_id()) {
            set_attr(e, "active", "true");
        }
        if (asset.pending()) {
            carry_payload(asset.lazy, e, sink, context,
                          [&](const LazyRecord&, const LazyRecord&, std::size_t,
                              const std::string&) { return depth_maps_entry(chunk, asset.id); });
            continue;
        }
        if (asset.data != nullptr && !asset.data->empty()) {
            const std::string entry = depth_maps_entry(chunk, asset.id);
            // A large set is written to a scratch file and streamed, so the
            // encoded copy is never alive beside the product itself. Below the
            // threshold the in-memory encoder runs, so a small project's bytes
            // and peak memory are unchanged.
            if (context.stream_threshold != 0 &&
                sidecar::encoded_depth_maps_size(*asset.data) >= context.stream_threshold) {
                sidecar::ScopedScratchFile scratch("depth_maps", context.scratch_dir);
                sidecar::write_depth_maps_file(*asset.data, scratch.path());
                sink.add_file(entry, scratch.path(), /*store_only=*/false);
            } else {
                sink.add(entry, sidecar::encode_depth_maps(*asset.data));
            }
            set_attr(e, "count", std::to_string(asset.data->size()));
            set_attr(e, "path", entry);
        }
    }
    // A store-backed set is written tile by tile: the manifest plus one entry per
    // tile file, each streamed from the store's own directory so no tile is
    // copied into memory. It is a separate element so the in-memory path above
    // is byte-identical when no store is present.
    if (chunk.depth_map_store() != nullptr) {
        const DepthMapStore& store = *chunk.depth_map_store();
        // Tiles still in the archive this project was opened from are extracted
        // now, while that archive is intact: a save may replace it.
        store.extract_all_lazy_tiles();
        XmlNode& e = add_child(container, "depth_map_store");
        const std::string dir = depth_store_dir(chunk);
        const std::string manifest_entry = dir + kDepthStoreManifestName;
        sink.add_file(manifest_entry, (store.root() / "depth_maps.json").string(),
                      /*store_only=*/false);
        for (const DepthMapInfo& info : store.maps()) {
            for (int ty = 0; ty < info.tile_rows; ++ty) {
                for (int tx = 0; tx < info.tile_cols; ++tx) {
                    const std::filesystem::path file = store.tile_file(info.camera_id, tx, ty);
                    std::error_code ec;
                    if (!std::filesystem::is_regular_file(file, ec)) {
                        continue;  // a tile that was never written stays absent
                    }
                    // Tiles are already deflated; storing them again gains nothing.
                    sink.add_file(depth_store_tile_entry(dir, info.camera_id, tx, ty),
                                  file.string(), /*store_only=*/true);
                }
            }
        }
        set_attr(e, "path", manifest_entry);
        set_attr(e, "count", std::to_string(store.maps().size()));
    }
}

void write_point_clouds(const Chunk& chunk, XmlNode& node, ZipSink& sink,
                        const IoContext& context) {
    if (chunk.point_clouds_unloaded().empty()) {
        return;
    }
    XmlNode& container = add_child(node, "dense_clouds");
    for (const PointCloudAsset& asset : chunk.point_clouds_unloaded()) {
        XmlNode& e = add_child(container, "dense_cloud");
        write_slot_identity(asset, e);
        if (asset.id == chunk.active_point_cloud_id()) {
            set_attr(e, "active", "true");
        }
        if (asset.pending()) {
            carry_payload(asset.lazy, e, sink, context,
                          [&](const LazyRecord&, const LazyRecord&, std::size_t,
                              const std::string&) { return point_cloud_entry(chunk, asset.id); });
            continue;
        }
        if (asset.data != nullptr && !asset.data->empty()) {
            const std::string entry = point_cloud_entry(chunk, asset.id);
            // A store-backed cloud always streams: encoding it would hold the
            // whole cloud in memory.
            if (asset.data->store_backed() ||
                (context.stream_threshold != 0 &&
                 sidecar::encoded_point_cloud_size(*asset.data) >= context.stream_threshold)) {
                sidecar::ScopedScratchFile scratch("point_cloud", context.scratch_dir);
                sidecar::write_point_cloud_file(*asset.data, scratch.path());
                sink.add_file(entry, scratch.path(), /*store_only=*/false);
            } else {
                sink.add(entry, sidecar::encode_point_cloud(*asset.data));
            }
            set_attr(e, "count", std::to_string(asset.data->size()));
            set_attr(e, "hasPointColors", asset.data->has_colours() ? "true" : "false");
            set_attr(e, "hasPointNormals", asset.data->has_normals() ? "true" : "false");
            set_attr(e, "hasPointConfidence",
                     asset.data->has_confidence() ? "true" : "false");
            set_attr(e, "path", entry);
        }
    }
}

void write_models(const Chunk& chunk, XmlNode& node, ZipSink& sink,
                  const IoContext& context) {
    if (chunk.models_unloaded().empty() && chunk.model_groups().empty()) {
        return;
    }
    XmlNode& container = add_child(node, "models");
    for (const ModelAsset& asset : chunk.models_unloaded()) {
        XmlNode& e = add_child(container, "model");
        write_slot_identity(asset, e);
        if (asset.id == chunk.active_model_id()) {
            set_attr(e, "active", "true");
        }
        if (asset.source_id >= 0) {
            set_attr(e, "source_id", std::to_string(asset.source_id));
        }
        if (asset.pending()) {
            // The mesh, its texture pages and its texture maps all stay in the
            // archive: only the entry names are recomputed.
            carry_payload(
                asset.lazy, e, sink, context,
                [&](const LazyRecord& parent, const LazyRecord&, std::size_t index,
                    const std::string&) {
                    if (parent.element == "texture") {
                        return texture_entry(chunk, asset.id, index);
                    }
                    if (parent.element == "texture_map") {
                        const std::string* kind = record_attr(parent, "kind");
                        return texture_map_entry(chunk, asset.id, kind != nullptr ? *kind : "",
                                                 index);
                    }
                    return mesh_entry(chunk, asset.id);
                });
            continue;
        }
        if (asset.data != nullptr && !asset.data->empty()) {
            const Mesh& mesh = *asset.data;
            const std::string entry = mesh_entry(chunk, asset.id);
            if (context.stream_threshold != 0 &&
                sidecar::encoded_mesh_size(mesh) >= context.stream_threshold) {
                sidecar::ScopedScratchFile scratch("mesh", context.scratch_dir);
                sidecar::write_mesh_file(mesh, scratch.path());
                sink.add_file(entry, scratch.path(), /*store_only=*/false);
            } else {
                sink.add(entry, sidecar::encode_mesh(mesh));
            }
            set_attr(e, "faceCount", std::to_string(mesh.faces.size()));
            set_attr(e, "vertexCount", std::to_string(mesh.vertices.size()));
            set_attr(e, "hasVertexColors", mesh.colours.empty() ? "false" : "true");
            set_attr(e, "hasVertexConfidence",
                     mesh.confidence.empty() ? "false" : "true");
            set_attr(e, "hasUV", mesh.uvs.empty() ? "false" : "true");
            set_attr(e, "path", entry);
        }
        // Texture pages live beside the mesh, announced by a count on a
        // <texture> child so a model with no textures is byte-identical to one
        // written before texturing existed.
        if (!asset.textures.empty()) {
            XmlNode& texture = add_child(e, "texture");
            set_attr(texture, "pages", std::to_string(asset.textures.size()));
            for (std::size_t page = 0; page < asset.textures.size(); ++page) {
                const std::string entry = texture_entry(chunk, asset.id, page);
                if (page < asset.page_stores.size() && asset.page_stores[page]) {
                    // A disk-backed page is composed alone and released before the next.
                    const Image composed = asset.page_stores[page]->compose();
                    sink.add(entry, encode_png(composed));
                } else {
                    sink.add(entry, encode_png(asset.textures[page]));
                }
                set_attr(add_child(texture, "page"), "path", entry);
            }
        }
        // Normal / occlusion / displacement maps: one <texture_map> per kind,
        // written only when the model has any.
        for (const TextureMap& map : asset.maps) {
            XmlNode& map_node = add_child(e, "texture_map");
            set_attr(map_node, "kind", map.kind);
            set_attr(map_node, "pages", std::to_string(map.pages.size()));
            set_attr(map_node, "range_lo", fmt(static_cast<double>(map.range_lo)));
            set_attr(map_node, "range_hi", fmt(static_cast<double>(map.range_hi)));
            for (std::size_t page = 0; page < map.pages.size(); ++page) {
                const std::string entry = texture_map_entry(chunk, asset.id, map.kind, page);
                sink.add(entry, encode_png(map.pages[page]));
                set_attr(add_child(map_node, "page"), "path", entry);
            }
        }
    }
    // Model groups ride in the same container as <group> elements, after the
    // models, so a project without groups is byte-identical to before.
    for (const ModelGroup& g : chunk.model_groups()) {
        XmlNode& e = add_child(container, "group");
        set_attr(e, "id", std::to_string(g.id));
        set_attr(e, "label", g.label);
        set_attr(e, "members", id_list(g.members));
    }
}

void write_elevations(const Chunk& chunk, XmlNode& node, ZipSink& sink,
                      const IoContext& context) {
    if (chunk.elevations_unloaded().empty()) {
        return;
    }
    XmlNode& container = add_child(node, "elevations");
    for (const ElevationAsset& asset : chunk.elevations_unloaded()) {
        XmlNode& e = add_child(container, "elevation");
        write_slot_identity(asset, e);
        if (asset.id == chunk.active_elevation_id()) {
            set_attr(e, "active", "true");
        }
        if (asset.pending()) {
            carry_payload(asset.lazy, e, sink, context,
                          [&](const LazyRecord&, const LazyRecord&, std::size_t,
                              const std::string& attr) {
                              if (attr == "support_path") {
                                  return elevation_support_entry(chunk, asset.id);
                              }
                              if (attr == "edited_path") {
                                  return elevation_edited_entry(chunk, asset.id);
                              }
                              return elevation_entry(chunk, asset.id);
                          });
            continue;
        }
        if (asset.data == nullptr || asset.data->empty()) {
            continue;
        }
        const Elevation& elevation = *asset.data;
        const std::string entry = elevation_entry(chunk, asset.id);
        // The GeoTIFF is written to a scratch file and streamed into the sink,
        // so the whole raster is never held as a second in-memory copy.
        {
            sidecar::ScopedScratchFile scratch("dem", context.scratch_dir);
            sidecar::write_elevation_geotiff(elevation, scratch.path());
            sink.add_file(entry, scratch.path(), /*store_only=*/true);
        }
        const RasterGrid& g = elevation.raster.grid;
        set_attr(e, "path", entry);
        set_attr(e, "width", std::to_string(g.width));
        set_attr(e, "height", std::to_string(g.height));
        set_attr(e, "origin", vec2(g.origin_x, g.origin_y));
        set_attr(e, "pixel_size", vec2(g.pixel_size_x, g.pixel_size_y));
        set_attr(e, "epsg", std::to_string(elevation.epsg()));
        // The canonical WKT is written only when the CRS carries one, so a grid
        // in a plain EPSG code keeps producing the earlier bytes. Reading
        // prefers the code (types.cpp), so an EPSG-only element left by a
        // earlier build loads to exactly the same CRS.
        if (!elevation.crs.wkt.empty()) {
            set_attr(e, "crs_wkt", elevation.crs.wkt);
        }
        set_attr(e, "nodataValue", fmt(static_cast<double>(elevation.nodata)));
        set_attr(e, "source_data", elevation.source);
        // The interpolation mode is written only when it is set, so a DEM from a
        // pre-interpolation build keeps its bytes. The ortho reads it to decide
        // whether a filled cell may be coloured (see Elevation::interpolation).
        if (!elevation.interpolation.empty()) {
            set_attr(e, "interpolation", elevation.interpolation);
        }
        // The support mask is written only when the DEM has extrapolated cells,
        // so a DEM whose fill is entirely inside the measured area keeps the
        // pre-support bytes (and an old project reads back as "every valid cell
        // supported").
        if (!elevation.support.empty()) {
            const std::string support_entry = elevation_support_entry(chunk, asset.id);
            sink.add(support_entry,
                        sidecar::encode_elevation_support(elevation.support, g.width, g.height));
            set_attr(e, "support_path", support_entry);
        }
        // The edited mask (DEM edits) follows the same rule: written only when
        // an edit created it, so an unedited DEM keeps its bytes.
        if (!elevation.edited.empty()) {
            const std::string edited_entry = elevation_edited_entry(chunk, asset.id);
            sink.add(edited_entry,
                     sidecar::encode_elevation_support(elevation.edited, g.width, g.height));
            set_attr(e, "edited_path", edited_entry);
        }
    }
}

void write_orthomosaics(const Chunk& chunk, XmlNode& node, ZipSink& sink,
                        const IoContext& context) {
    if (chunk.orthomosaics_unloaded().empty()) {
        return;
    }
    XmlNode& container = add_child(node, "orthomosaics");
    for (const OrthomosaicAsset& asset : chunk.orthomosaics_unloaded()) {
        XmlNode& e = add_child(container, "orthomosaic");
        write_slot_identity(asset, e);
        if (asset.id == chunk.active_orthomosaic_id()) {
            set_attr(e, "active", "true");
        }
        if (asset.pending()) {
            carry_payload(asset.lazy, e, sink, context,
                          [&](const LazyRecord&, const LazyRecord&, std::size_t,
                              const std::string& attr) {
                              if (attr == "labels_path") {
                                  return ortho_labels_entry(chunk, asset.id);
                              }
                              if (attr == "bands_path") {
                                  return ortho_bands_entry(chunk, asset.id);
                              }
                              return ortho_entry(chunk, asset.id);
                          });
            continue;
        }
        if (asset.data == nullptr || asset.data->empty()) {
            continue;
        }
        const Orthomosaic& ortho = *asset.data;
        const std::string entry = ortho_entry(chunk, asset.id);
        const std::string labels = ortho_labels_entry(chunk, asset.id);
        // The GeoTIFF is already deflated, so it is stored as-is; the labels
        // are produced in chunks straight into the sink. Neither the raster nor
        // the label array is ever materialised as a second full-size buffer.
        {
            sidecar::ScopedScratchFile scratch("ortho", context.scratch_dir);
            sidecar::write_orthomosaic_geotiff(ortho, scratch.path());
            sink.add_file(entry, scratch.path(), /*store_only=*/true);
        }
        sink.add_stream(labels, sidecar::ortho_labels_producer(ortho));
        // The optional 16-bit spectral bands, written only when present so an
        // ordinary orthomosaic's project bytes are unchanged.
        if (!ortho.bands.empty()) {
            const std::string bands_entry = ortho_bands_entry(chunk, asset.id);
            sidecar::ScopedScratchFile scratch("ortho_bands", context.scratch_dir);
            sidecar::write_ortho_bands_geotiff(ortho, scratch.path());
            sink.add_file(bands_entry, scratch.path(), /*store_only=*/true);
            set_attr(e, "bands_path", bands_entry);
            set_attr(e, "band_count", std::to_string(ortho.band_count()));
        }
        const RasterGrid& g = ortho.raster.grid;
        set_attr(e, "path", entry);
        set_attr(e, "labels_path", labels);
        set_attr(e, "width", std::to_string(g.width));
        set_attr(e, "height", std::to_string(g.height));
        set_attr(e, "origin", vec2(g.origin_x, g.origin_y));
        set_attr(e, "pixel_size", vec2(g.pixel_size_x, g.pixel_size_y));
        set_attr(e, "epsg", std::to_string(ortho.epsg()));
        if (!ortho.crs.wkt.empty()) {
            set_attr(e, "crs_wkt", ortho.crs.wkt);
        }
        set_attr(e, "blendingMode", ortho.surface);
    }
}

void write_masks(const Chunk& chunk, XmlNode& node, ZipSink& sink) {
    if (chunk.masks().empty()) {
        return;
    }
    XmlNode& container = add_child(node, "mask_sets");
    XmlNode& masks = add_child(container, "masks");
    for (const Mask& mask : chunk.masks()) {
        const std::string entry = mask_entry(chunk, mask.camera_id);
        sink.add(entry, sidecar::encode_mask(mask));
        XmlNode& e = add_child(masks, "mask");
        set_attr(e, "camera_id", std::to_string(mask.camera_id));
        set_attr(e, "width", std::to_string(mask.width));
        set_attr(e, "height", std::to_string(mask.height));
        if (mask.invert) {
            set_attr(e, "invert", "true");
        }
        if (mask.kind != MaskKind::Generated) {
            set_attr(e, "kind", mask_kind_name(mask.kind));
        }
        if (!mask.source.empty()) {
            set_attr(e, "source", mask.source);
        }
        set_attr(e, "coverage", fmt(mask.coverage));
        if (mask.revision != 0) {
            set_attr(e, "revision", std::to_string(mask.revision));
        }
        set_attr(e, "path", entry);
    }
}

void write_shapes(const Chunk& chunk, XmlNode& node, ZipSink& sink) {
    const Shapes& shapes = chunk.shapes();
    if (shapes.features.empty() && shapes.groups.empty()) {
        return;
    }
    XmlNode& container = add_child(node, "shapes");
    if (!shapes.features.empty()) {
        const std::string entry = shapes_entry(chunk);
        sink.add(entry, sidecar::encode_shapes(shapes));
        set_attr(container, "path", entry);
        set_attr(container, "count", std::to_string(shapes.features.size()));
    }
    // Layers and attributes are readable in the XML as well as in "ASH1", so a
    // hand-inspected project shows which layers exist without decoding bytes.
    for (const Shape& shape : shapes.features) {
        XmlNode& e = add_child(container, "shape");
        set_attr(e, "id", std::to_string(shape.id));
        set_attr(e, "type", shape_type_name(shape.type));
        set_attr(e, "label", shape.label);
        set_attr(e, "layer", shape.layer);
        set_attr(e, "closed", fmt_bool(shape.closed));
        if (shape.has_altitude) {
            set_attr(e, "has_altitude", "true");
        }
    }
    if (!shapes.groups.empty()) {
        XmlNode& groups = add_child(container, "shape_groups");
        for (const ShapeGroup& g : shapes.groups) {
            XmlNode& e = add_child(groups, "group");
            set_attr(e, "id", std::to_string(g.id));
            set_attr(e, "label", g.label);
            set_attr(e, "members", id_list(g.members));
        }
    }
}

void write_trajectories(const Chunk& chunk, XmlNode& node, ZipSink& sink) {
    if (chunk.trajectories().empty()) {
        return;
    }
    XmlNode& container = add_child(node, "trajectories");
    for (const Trajectory& trajectory : chunk.trajectories()) {
        const std::string entry = trajectory_entry(chunk, trajectory.id);
        sink.add(entry, sidecar::encode_trajectory(trajectory));
        XmlNode& e = add_child(container, "trajectory");
        set_attr(e, "id", std::to_string(trajectory.id));
        set_attr(e, "label", trajectory.label);
        set_attr(e, "count", std::to_string(trajectory.points.size()));
        set_attr(e, "path", entry);
    }
}

void write_panorama(const Chunk& chunk, XmlNode& node, ZipSink& sink) {
    if (!chunk.panorama().has_value()) {
        return;
    }
    const PanoramaAsset& panorama = *chunk.panorama();
    XmlNode& e = add_child(node, "panorama");
    write_slot_identity(panorama, e);
    if (panorama.data == nullptr) {
        return;
    }
    const std::string entry = panorama_entry(chunk, panorama.id);
    sink.add(entry, encode_png(*panorama.data));
    set_attr(e, "path", entry);
    set_attr(e, "width", std::to_string(panorama.data->width()));
    set_attr(e, "height", std::to_string(panorama.data->height()));
}

void write_tiled_models(const Chunk& chunk, XmlNode& node, ZipSink& sink,
                        const IoContext& context) {
    if (chunk.tiled_models_unloaded().empty()) {
        return;
    }
    XmlNode& container = add_child(node, "tiled_models");
    for (const TiledModelAsset& asset : chunk.tiled_models_unloaded()) {
        XmlNode& e = add_child(container, "tiled_model");
        write_slot_identity(asset, e);
        if (asset.id == chunk.active_tiled_model_id()) {
            set_attr(e, "active", "true");
        }
        if (asset.pending()) {
            carry_payload(asset.lazy, e, sink, context,
                          [&](const LazyRecord&, const LazyRecord&, std::size_t,
                              const std::string&) { return tiled_model_entry(chunk, asset.id); });
            continue;
        }
        if (asset.data == nullptr || asset.data->payload.empty()) {
            continue;
        }
        const std::string entry = tiled_model_entry(chunk, asset.id);
        sink.add(entry, sidecar::encode_tiled_model(*asset.data));
        set_attr(e, "path", entry);
        set_attr(e, "size", std::to_string(asset.data->payload.size()));
    }
}

/// The per-object CRS slots, written only when a slot was
/// set explicitly. A chunk that follows its own CRS throughout -- every project
/// written before the slots existed -- carries no element at all, so its bytes are
/// unchanged. Each slot is its own element rather than an attribute or a child
/// of <crs>, both to keep the persistence of the chunk CRS untouched and so a
/// slot can grow a vertical component later without disturbing its siblings.
void write_crs_slots(const Chunk& chunk, XmlNode& parent) {
    if (chunk.explicit_camera_crs()) {
        write_crs("camera_crs", *chunk.explicit_camera_crs(), parent);
    }
    if (chunk.explicit_marker_crs()) {
        write_crs("marker_crs", *chunk.explicit_marker_crs(), parent);
    }
    if (chunk.explicit_world_crs()) {
        write_crs("world_crs", *chunk.explicit_world_crs(), parent);
    }
}

/// Read the slots back. Absent elements leave the slot unset, which is exactly
/// the "follow the chunk CRS" default; nothing here invents a value, so an old
/// project loads with the same effective CRSs it always had.
void read_crs_slots(const XmlNode& parent, Chunk& chunk, ReadReport* report) {
    if (const XmlNode* camera = find_child(parent, "camera_crs")) {
        warn_unknown_attrs(*camera, {"epsg", "wkt"}, report);
        CRS slot;
        read_crs(camera, slot);
        chunk.set_camera_crs(slot);
    }
    if (const XmlNode* marker = find_child(parent, "marker_crs")) {
        warn_unknown_attrs(*marker, {"epsg", "wkt"}, report);
        CRS slot;
        read_crs(marker, slot);
        chunk.set_marker_crs(slot);
    }
    if (const XmlNode* world = find_child(parent, "world_crs")) {
        warn_unknown_attrs(*world, {"epsg", "wkt"}, report);
        CRS slot;
        read_crs(world, slot);
        chunk.set_world_crs(slot);
    }
}

/// Chunk-level reference accuracies. Written only when a value
/// differs from the default, so an untouched project carries no <reference>
/// element and re-saves byte-identically. Attribute names are the public Python
/// API spellings, which is what scripts already use.
void write_reference_settings(const Chunk& chunk, XmlNode& parent) {
    const ReferenceSettings& s = chunk.reference_settings();
    if (s.is_default()) {
        return;
    }
    XmlNode& e = add_child(parent, "reference");
    set_attr(e, "camera_location_accuracy", fmt(s.camera_location_accuracy_m));
    set_attr(e, "camera_rotation_accuracy", fmt(s.camera_rotation_accuracy_deg));
    set_attr(e, "marker_location_accuracy", fmt(s.marker_location_accuracy_m));
    set_attr(e, "marker_projection_accuracy", fmt(s.marker_projection_accuracy_px));
    set_attr(e, "scalebar_accuracy", fmt(s.scalebar_accuracy_m));
    set_attr(e, "tiepoint_accuracy", fmt(s.tiepoint_accuracy_px));
    set_attr(e, "use_gcp", fmt_bool(s.use_gcp));
}

/// Read the element back. Absent fields keep the default; an old project has
/// no element at all and therefore loads with the defaults unchanged.
void read_reference_settings(const XmlNode& node, Chunk& chunk, ReadReport* report) {
    const XmlNode* e = find_child(node, "reference");
    if (e == nullptr) {
        return;
    }
    warn_unknown_attrs(*e,
                       {"camera_location_accuracy", "camera_rotation_accuracy",
                        "marker_location_accuracy", "marker_projection_accuracy",
                        "scalebar_accuracy", "tiepoint_accuracy", "use_gcp"},
                       report);
    ReferenceSettings s;
    const auto read = [&](const char* name, double& target) {
        if (const std::string* value = find_attr(*e, name)) {
            target = parse_double(*value);
        }
    };
    read("camera_location_accuracy", s.camera_location_accuracy_m);
    read("camera_rotation_accuracy", s.camera_rotation_accuracy_deg);
    read("marker_location_accuracy", s.marker_location_accuracy_m);
    read("marker_projection_accuracy", s.marker_projection_accuracy_px);
    read("scalebar_accuracy", s.scalebar_accuracy_m);
    read("tiepoint_accuracy", s.tiepoint_accuracy_px);
    s.use_gcp = parse_bool(attr_or(*e, "use_gcp", "true"));
    chunk.set_reference_settings(s);
}

/// The containers every chunk carries, in the fixed order the writer emits
/// them. The reader dispatches over the same set; anything else inside <chunk>
/// is a hard error (v2 is strict about elements, §4.4).
void write_chunk(const Chunk& chunk, XmlNode& parent, ZipSink& sink,
                 const IoContext& context) {
    // Enforce every container invariant before a single byte is emitted, so a
    // file the reader would reject can never reach the archive.
    sidecar::validate_tie_points(chunk);
    sidecar::validate_dense(chunk);
    sidecar::validate_mesh(chunk);
    sidecar::validate_model_textures(chunk);
    sidecar::validate_texture_maps(chunk);
    sidecar::validate_products(chunk);
    sidecar::validate_m11_containers(chunk);

    XmlNode& node = add_child(parent, "chunk");
    set_attr(node, "id", std::to_string(chunk.id()));
    set_attr(node, "label", chunk.label());
    if (chunk.next_id() != 0) {
        set_attr(node, "next_id", std::to_string(chunk.next_id()));
    }

    write_sensors(chunk, node);
    write_cameras(chunk, node);
    write_camera_groups(chunk, node);
    write_components(chunk, node);
    write_frames(chunk, node, sink, context);
    write_markers(chunk, node);
    write_scalebars(chunk, node);
    write_tie_points(chunk, node, sink, context);
    write_masks(chunk, node, sink);
    write_depth_map_sets(chunk, node, sink, context);
    write_point_clouds(chunk, node, sink, context);
    write_models(chunk, node, sink, context);
    write_tiled_models(chunk, node, sink, context);
    write_elevations(chunk, node, sink, context);
    write_orthomosaics(chunk, node, sink, context);
    write_trajectories(chunk, node, sink);
    write_shapes(chunk, node, sink);
    write_panorama(chunk, node, sink);

    XmlNode& region = add_child(node, "region");
    set_attr(region, "centre", vec3(chunk.region().centre));
    set_attr(region, "size", vec3(chunk.region().size));
    // Absent means identity, so an unrotated region costs no attribute and
    // existing files stay byte-stable.
    if (!chunk.region().rotation.isIdentity()) {
        set_attr(region, "rotation", matrix3(chunk.region().rotation));
    }
    set_attr(add_child(node, "transform"), "matrix", matrix4(chunk.transform()));
    write_crs("crs", chunk.crs(), node);
    write_crs_slots(chunk, node);
    write_reference_settings(chunk, node);
    write_meta(chunk.meta(), node);
}

}  // namespace docxml_detail

void write_v2(const Document& document, ZipSink& sink, const IoContext& context) {
    if (document.workspaces().size() != 1) {
        throw ProjectIOError("project format v2 stores exactly one workspace");
    }
    const Workspace& workspace = document.workspace();
    if (!workspace.meta().items.empty()) {
        throw ProjectIOError("project format v2 cannot store workspace metadata yet");
    }

    XmlNode root{"document", {}, {}, {}};
    set_attr(root, "version", std::to_string(Document::kFormatVersion));
    set_attr(root, "next_id", std::to_string(workspace.next_chunk_id()));
    set_attr(root, "active_id", std::to_string(document.active_chunk_id()));
    write_crs("global_crs", document.global_crs(), root);
    write_meta(document.meta(), root);

    XmlNode& chunks = add_child(root, "chunks");
    for (const auto& chunk : workspace.chunks()) {
        docxml_detail::write_chunk(*chunk, chunks, sink, context);
    }

    std::string xml = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    write_node(root, xml, 0);
    sink.add(kDocXmlEntry, xml);
}

// ---------------------------------------------------------------------------
// Reader.
// ---------------------------------------------------------------------------

namespace docxml_detail {

std::vector<std::uint8_t> require_entry(const ZipSource& source,
                                        const std::string& path) {
    if (!source.contains(path)) {
        throw ProjectIOError("project.zip is missing '" + path + "'");
    }
    return source.read(path);
}

// -- reader: payloads left in the archive -------------------------------------

/// The attributes an asset element carries for the slot itself; everything else
/// on the element describes the payload.
bool is_identity_attr(const std::string& name) {
    return name == "id" || name == "label" || name == "group" || name == "enabled" ||
           name == "active" || name == "source_id";
}

/// Reduce an element to the record a carry-over save needs (see LazyRecord).
/// For an asset element (`slot`) the identity attributes and <meta> are left
/// out: they are written from the slot, which may have changed since.
LazyRecord lazy_record_of(const XmlNode& e, bool slot) {
    LazyRecord out;
    out.element = e.name;
    for (const auto& attr : e.attrs) {
        if (!slot || !is_identity_attr(attr.first)) {
            out.attrs.push_back(attr);
        }
    }
    for (const XmlNode& child : e.children) {
        if (!slot || child.name != "meta") {
            out.children.push_back(lazy_record_of(child, false));
        }
    }
    return out;
}

/// The element a record describes, rebuilt for the decoders (which read it as
/// they would read doc.xml).
XmlNode xml_of(const LazyRecord& record) {
    XmlNode node{record.element, {}, {}, {}};
    node.attrs = record.attrs;
    for (const LazyRecord& child : record.children) {
        node.children.push_back(xml_of(child));
    }
    return node;
}

/// The camera ids of `chunk` as read so far, for the loader of a payload that
/// refers to cameras.
std::shared_ptr<const std::unordered_set<std::int32_t>> camera_id_set(const Chunk& chunk) {
    auto ids = std::make_shared<std::unordered_set<std::int32_t>>();
    for (const Camera& camera : chunk.cameras()) {
        ids->insert(camera.id);
    }
    return ids;
}

/// The lazy state of asset element `e`: `decode(element, archive, context,
/// slot)` runs on first access, with the archive reopened through the lazy
/// source.
template <class Slot, class Decode>
std::shared_ptr<LazyAsset> make_lazy_slot(const IoContext& context, const XmlNode& e,
                                          Decode decode) {
    std::shared_ptr<LazySource> source = context.lazy_source;
    IoContext loader_context = context;
    return std::make_shared<LazyAsset>(
        source, std::vector<LazyRecord>{lazy_record_of(e, true)},
        [source, loader_context, decode](void* target,
                                         const std::vector<LazyRecord>& records) {
            Slot& slot = *static_cast<Slot*>(
                static_cast<AssetSlot<typename Slot::value_type>*>(target));
            const XmlNode element = xml_of(records.front());
            source->with_reader([&](const ZipSource& archive) {
                decode(element, archive, loader_context, slot);
            });
        });
}

void read_sensors(const XmlNode& node, Chunk& chunk, ReadReport* report) {
    const XmlNode* sensors = find_child(node, "sensors");
    if (sensors == nullptr) {
        return;
    }
    std::size_t sensor_index = 0;
    for (const XmlNode& e : sensors->children) {
        warn_unknown_attrs(e,
                           {"id", "label", "type", "width", "height", "pixel_size",
                            "focal_length", "make", "model", "serial", "fixed_params",
                            "master"},
                           report);
        if (const XmlNode* calibration = find_child(e, "calibration")) {
            warn_unknown_calibration_attrs(*calibration, report);
        }
        // Sensors are positional: a camera's sensor_id is an index into
        // chunk.sensors(), so the stored ids must match that order exactly.
        if (parse_int(require_attr(e, "id")) != static_cast<int>(sensor_index)) {
            throw ProjectIOError("doc.xml: sensor ids are not sequential");
        }
        Sensor s;
        s.label = require_attr(e, "label");
        s.type = parse_camera_type(require_attr(e, "type"));
        s.width = parse_int(require_attr(e, "width"));
        s.height = parse_int(require_attr(e, "height"));
        s.pixel_size_um = parse_double(require_attr(e, "pixel_size"));
        s.focal_length_mm = parse_double(require_attr(e, "focal_length"));
        s.make = require_attr(e, "make");
        s.model = require_attr(e, "model");
        s.serial = require_attr(e, "serial");
        s.calibration = read_calibration(find_child(e, "calibration"));
        s.fixed_params = split_strings(require_attr(e, "fixed_params"));
        s.master_sensor_id = parse_i32(attr_or(e, "master", "-1"));
        if (const XmlNode* film = find_child(e, "film")) {
            s.film.enabled = true;
            s.film.transform = parse_film_transform(attr_or(*film, "transform", "affine"));
            s.film.detector =
                parse_fiducial_detector(attr_or(*film, "detector", "circle"));
            s.film.search_corners = parse_int(attr_or(*film, "corners", "1")) != 0;
            s.film.search_sides = parse_int(attr_or(*film, "sides", "0")) != 0;
            s.film.calibration_normalised =
                parse_int(attr_or(*film, "normalised", "0")) != 0;
            if (const std::string res = attr_or(*film, "resolution", "");
                !res.empty()) {
                s.film.resolution_mm_per_px = parse_film_value(*film, "resolution");
                if (!(s.film.resolution_mm_per_px > 0.0)) {
                    throw ProjectIOError(
                        "doc.xml: <film> resolution must be positive");
                }
            }
            const std::string size_x = attr_or(*film, "size_x", "");
            const std::string size_y = attr_or(*film, "size_y", "");
            if (!size_x.empty() || !size_y.empty()) {
                if (size_x.empty() || size_y.empty()) {
                    throw ProjectIOError(
                        "doc.xml: <film> size_x and size_y must be written together");
                }
                s.film.film_size_mm = Eigen::Vector2d(parse_film_value(*film, "size_x"),
                                                      parse_film_value(*film, "size_y"));
                if (!(s.film.film_size_mm.x() > 0.0) ||
                    !(s.film.film_size_mm.y() > 0.0)) {
                    throw ProjectIOError("doc.xml: <film> size must be positive");
                }
            }
            warn_unknown_attrs(*film,
                               {"transform", "detector", "corners", "sides",
                                "resolution", "size_x", "size_y", "normalised"},
                               report);
            for (const XmlNode& mark : film->children) {
                if (mark.name != "fiducial") {
                    throw ProjectIOError("doc.xml: unexpected <" + mark.name +
                                         "> inside <film>");
                }
                warn_unknown_attrs(mark, {"label", "x", "y"}, report);
                Fiducial fiducial;
                fiducial.label = require_attr(mark, "label");
                if (fiducial.label.empty()) {
                    throw ProjectIOError("doc.xml: a <fiducial> has an empty label");
                }
                for (const Fiducial& existing : s.film.fiducials) {
                    if (existing.label == fiducial.label) {
                        throw ProjectIOError("doc.xml: duplicate fiducial label '" +
                                             fiducial.label + "'");
                    }
                }
                fiducial.film_mm = Eigen::Vector2d(parse_film_value(mark, "x"),
                                                   parse_film_value(mark, "y"));
                s.film.fiducials.push_back(std::move(fiducial));
            }
        }
        if (const XmlNode* antenna = find_child(e, "antenna")) {
            warn_unknown_attrs(*antenna, {"offset", "boresight"}, report);
            s.antenna.offset_m = parse_vec3(require_attr(*antenna, "offset"));
            if (!s.antenna.offset_m.allFinite()) {
                throw ProjectIOError("doc.xml: antenna offset is not finite");
            }
            if (const std::string* boresight = find_attr(*antenna, "boresight")) {
                const Eigen::Vector3d angles = parse_vec3(*boresight);
                if (!angles.allFinite()) {
                    throw ProjectIOError("doc.xml: antenna boresight is not finite");
                }
                s.antenna.boresight_deg = angles;
            }
        }
        if (const XmlNode* rs = find_child(e, "rolling_shutter")) {
            warn_unknown_attrs(*rs, {"enabled", "readout", "line_delay", "direction"}, report);
            s.rolling_shutter.enabled = parse_bool(require_attr(*rs, "enabled"));
            s.rolling_shutter.readout_time_s = parse_double(require_attr(*rs, "readout"));
            s.rolling_shutter.line_delay_s = parse_double(require_attr(*rs, "line_delay"));
            s.rolling_shutter.direction = parse_int(require_attr(*rs, "direction"));
            if (!std::isfinite(s.rolling_shutter.readout_time_s) ||
                !std::isfinite(s.rolling_shutter.line_delay_s) ||
                s.rolling_shutter.readout_time_s < 0.0 || s.rolling_shutter.line_delay_s < 0.0 ||
                (s.rolling_shutter.direction != 1 && s.rolling_shutter.direction != -1)) {
                throw ProjectIOError("doc.xml: rolling_shutter values are invalid");
            }
        }
        if (const XmlNode* vig = find_child(e, "vignetting")) {
            warn_unknown_attrs(*vig, {"model", "degree", "coeffs"}, report);
            const std::string model_name = require_attr(*vig, "model");
            if (model_name == "radial") {
                s.vignetting.model = Vignetting::Model::Radial;
            } else if (model_name == "bivariate") {
                s.vignetting.model = Vignetting::Model::Bivariate;
            } else {
                throw ProjectIOError("doc.xml: unknown vignetting model '" +
                                     model_name + "'");
            }
            s.vignetting.degree = parse_int(require_attr(*vig, "degree"));
            s.vignetting.coeffs = parse_doubles(require_attr(*vig, "coeffs"));
            if (!s.vignetting.valid()) {
                throw ProjectIOError(
                    "doc.xml: vignetting degree or coefficients are invalid");
            }
        }
        validate_fixed_params(s.label, s.fixed_params);
        chunk.sensors().push_back(std::move(s));
        ++sensor_index;
    }
    // Master links are validated after the whole list is present: a slave may
    // name a sensor that appears later in the file.
    try {
        validate_sensor_masters(chunk.sensors());
    } catch (const ValueError& e) {
        throw ProjectIOError(std::string("doc.xml: ") + e.what());
    }
}

/// The <reference> child shared by cameras and (in v1) any other element.
CameraReference read_camera_reference(const XmlNode* ref) {
    CameraReference reference;
    if (ref == nullptr) {
        return reference;
    }
    reference.location = Eigen::Vector3d(parse_double(require_attr(*ref, "x")),
                                         parse_double(require_attr(*ref, "y")),
                                         parse_double(require_attr(*ref, "z")));
    // Every component must be finite and positive.
    reference.accuracy = parse_vec3(require_attr(*ref, "accuracy"));
    const Eigen::Vector3d& acc = reference.accuracy;
    if (!std::isfinite(acc.x()) || !std::isfinite(acc.y()) || !std::isfinite(acc.z()) ||
        !(acc.x() > 0.0) || !(acc.y() > 0.0) || !(acc.z() > 0.0)) {
        throw ProjectIOError(
            "doc.xml: <reference> accuracy must be finite and positive, got '" +
            require_attr(*ref, "accuracy") + "'");
    }
    const std::string* yaw = find_attr(*ref, "yaw");
    const std::string* pitch = find_attr(*ref, "pitch");
    const std::string* roll = find_attr(*ref, "roll");
    if (yaw != nullptr || pitch != nullptr || roll != nullptr) {
        if (yaw == nullptr || pitch == nullptr || roll == nullptr) {
            throw ProjectIOError(
                "doc.xml: <reference> orientation needs all of yaw, pitch and roll");
        }
        reference.orientation_deg = Eigen::Vector3d(
            parse_double(*yaw), parse_double(*pitch), parse_double(*roll));
    }
    if (const std::string* rot_acc = find_attr(*ref, "rotation_accuracy")) {
        const Eigen::Vector3d value = parse_vec3(*rot_acc);
        if (!std::isfinite(value.x()) || !std::isfinite(value.y()) ||
            !std::isfinite(value.z()) || !(value.x() > 0.0) || !(value.y() > 0.0) ||
            !(value.z() > 0.0)) {
            throw ProjectIOError(
                "doc.xml: <reference> rotation_accuracy must be finite and positive, got '" +
                *rot_acc + "'");
        }
        reference.rotation_accuracy_deg = value;
    }
    // Optional GNSS fix status (see CameraReference::rtk_flag). Absent in
    // files written before it existed.
    if (const std::string* flag = find_attr(*ref, "rtk_flag")) {
        reference.rtk_flag = parse_int(*flag);
    }
    reference.enabled = parse_int(require_attr(*ref, "enabled")) != 0;
    return reference;
}

void read_cameras(const XmlNode& node, Chunk& chunk, ReadReport* report) {
    const XmlNode* cameras = find_child(node, "cameras");
    if (cameras == nullptr) {
        return;
    }
    for (const XmlNode& e : cameras->children) {
        warn_unknown_attrs(e, {"id", "sensor_id", "label", "enabled", "selected",
                               "orientation", "transform", "location_covariance",
                               "rotation_covariance"},
                           report);
        Camera c;
        c.id = parse_i32(require_attr(e, "id"));
        c.sensor_id = parse_i32(require_attr(e, "sensor_id"));
        c.label = require_attr(e, "label");
        c.enabled = parse_bool(require_attr(e, "enabled"));
        // Absent in older files: those cameras were unselected.
        c.selected = parse_bool(attr_or(e, "selected", "false"));
        c.orientation = parse_int(require_attr(e, "orientation"));
        c.pose = parse_matrix4(require_attr(e, "transform"));
        if (const std::string* s = find_attr(e, "location_covariance")) {
            c.location_covariance = parse_covariance9(*s);
            if (!covariance_is_finite(c.location_covariance)) {
                throw ProjectIOError("camera " + std::to_string(c.id) +
                                     ": location_covariance is not finite");
            }
        }
        if (const std::string* s = find_attr(e, "rotation_covariance")) {
            c.rotation_covariance = parse_covariance9(*s);
            if (!covariance_is_finite(c.rotation_covariance)) {
                throw ProjectIOError("camera " + std::to_string(c.id) +
                                     ": rotation_covariance is not finite");
            }
        }
        c.reference = read_camera_reference(find_child(e, "reference"));
        std::size_t film_count = 0;
        if (c.sensor_id >= 0 &&
            static_cast<std::size_t>(c.sensor_id) < chunk.sensors().size()) {
            film_count = chunk.sensors()[static_cast<std::size_t>(c.sensor_id)]
                             .film.fiducials.size();
        }
        if (const XmlNode* ft = find_child(e, "film_transform")) {
            warn_unknown_attrs(*ft, {"values"}, report);
            const Eigen::Matrix3d matrix =
                parse_covariance9(require_attr(*ft, "values"));
            if (!matrix.allFinite()) {
                throw ProjectIOError("camera " + std::to_string(c.id) +
                                     ": film_transform is not finite");
            }
            c.film_transform = matrix;
        }
        for (const XmlNode& mark : e.children) {
            if (mark.name != "fiducial") {
                continue;
            }
            warn_unknown_attrs(mark, {"index", "u", "v"}, report);
            const int index = parse_int(require_attr(mark, "index"));
            if (index < 0 || static_cast<std::size_t>(index) >= film_count) {
                throw ProjectIOError("camera " + std::to_string(c.id) +
                                     ": fiducial index " + std::to_string(index) +
                                     " is out of range for sensor " +
                                     std::to_string(c.sensor_id));
            }
            if (c.fiducial_pixels.empty()) {
                c.fiducial_pixels.assign(film_count, std::nullopt);
            }
            const std::size_t slot = static_cast<std::size_t>(index);
            if (c.fiducial_pixels[slot].has_value()) {
                throw ProjectIOError("camera " + std::to_string(c.id) +
                                     ": duplicate fiducial index " +
                                     std::to_string(index));
            }
            c.fiducial_pixels[slot] =
                Eigen::Vector2d(parse_film_value(mark, "u"),
                                parse_film_value(mark, "v"));
        }
        read_meta(find_child(e, "meta"), c.meta);
        chunk.cameras().push_back(std::move(c));
    }
}

void read_camera_groups(const XmlNode& node, Chunk& chunk, ReadReport* report) {
    const XmlNode* groups = find_child(node, "camera_groups");
    if (groups == nullptr) {
        return;
    }
    for (const XmlNode& e : groups->children) {
        warn_unknown_attrs(e, {"id", "label", "type", "members", "folder"}, report);
        CameraGroup g;
        g.id = parse_i32(require_attr(e, "id"));
        g.label = require_attr(e, "label");
        g.type = parse_camera_group_type(attr_or(e, "type", "none"));
        g.members = parse_id_list(attr_or(e, "members", std::string()));
        g.folder = attr_or(e, "folder", std::string());
        for (const XmlNode& r : e.children) {
            if (r.name != "rig") {
                continue;
            }
            RigOffset offset;
            offset.camera_id = parse_i32(require_attr(r, "camera"));
            const std::vector<double> v = parse_doubles(require_attr(r, "pose"));
            if (v.size() != 12) {
                throw ProjectIOError("doc.xml: a camera group rig pose needs 12 numbers");
            }
            std::copy(v.begin(), v.begin() + 9, offset.rotation.begin());
            std::copy(v.begin() + 9, v.end(), offset.translation.begin());
            g.rig.push_back(offset);
        }
        chunk.camera_groups().push_back(std::move(g));
    }
}

void read_components(const XmlNode& node, Chunk& chunk, ReadReport* report) {
    const XmlNode* components = find_child(node, "components");
    if (components == nullptr) {
        return;
    }
    for (const XmlNode& e : components->children) {
        warn_unknown_attrs(e, {"id", "label", "cameras", "placed"}, report);
        Component c;
        c.id = parse_i32(require_attr(e, "id"));
        c.label = attr_or(e, "label", std::string());
        c.camera_ids = parse_id_list(attr_or(e, "cameras", std::string()));
        c.placed = attr_or(e, "placed", std::string("0")) == "1";
        chunk.components().push_back(std::move(c));
    }
}

void read_frames(const XmlNode& node, Chunk& chunk, const ZipSource& source,
                 ReadReport* report) {
    const XmlNode* frames = find_child(node, "frames");
    if (frames == nullptr) {
        return;
    }
    warn_unknown_attrs(*frames, {"path"}, report);
    std::vector<std::shared_ptr<Frame>> decoded;
    if (const std::string* path = find_attr(*frames, "path")) {
        decoded = sidecar::decode_frames(require_entry(source, *path));
    } else {
        // Not fatal: each <frame> element mirrors the fields, so the frames
        // still load. A v2 writer always emits the sidecar, so reaching here
        // means the archive was edited by hand.
        add_warning(report, "doc.xml: <frames> has no frames.bin; using the frame "
                            "elements only");
    }
    // The element list is authoritative for framing; the sidecar holds the
    // same frames, so a mismatch means the project was edited inconsistently.
    const std::vector<XmlNode>& elements = frames->children;
    if (!decoded.empty() && decoded.size() != elements.size()) {
        throw ProjectIOError("doc.xml: <frames> element count does not match frames.bin");
    }
    for (std::size_t i = 0; i < elements.size(); ++i) {
        const XmlNode& e = elements[i];
        warn_unknown_attrs(e, {"id", "path", "width", "height", "camera_id"}, report);
        std::shared_ptr<Frame> f;
        if (i < decoded.size()) {
            f = decoded[i];
            // The element mirror must agree with the binary entry, so a
            // half-edited project cannot pass silently.
            if (f->id() != parse_i32(require_attr(e, "id")) ||
                f->path() != require_attr(e, "path") ||
                f->width() != parse_int(require_attr(e, "width")) ||
                f->height() != parse_int(require_attr(e, "height")) ||
                f->camera_id() != parse_i32(require_attr(e, "camera_id"))) {
                throw ProjectIOError("doc.xml: <frame> does not match frames.bin");
            }
        } else {
            f = std::make_shared<Frame>(require_attr(e, "path"),
                                        parse_int(require_attr(e, "width")),
                                        parse_int(require_attr(e, "height")));
            f->set_id(parse_i32(require_attr(e, "id")));
            f->set_camera_id(parse_i32(require_attr(e, "camera_id")));
        }
        chunk.frames().push_back(std::move(f));
    }
}

void read_markers(const XmlNode& node, Chunk& chunk, ReadReport* report) {
    const XmlNode* markers = find_child(node, "markers");
    if (markers == nullptr) {
        return;
    }
    for (const XmlNode& e : markers->children) {
        if (e.name == "marker_groups") {
            for (const XmlNode& g : e.children) {
                warn_unknown_attrs(g, {"id", "label", "members"}, report);
                MarkerGroup group;
                group.id = parse_i32(require_attr(g, "id"));
                group.label = require_attr(g, "label");
                group.members = parse_id_list(attr_or(g, "members", std::string()));
                chunk.marker_groups().push_back(std::move(group));
            }
            continue;
        }
        if (e.name != "marker") {
            throw ProjectIOError("doc.xml: unknown <markers> child <" + e.name + ">");
        }
        warn_unknown_attrs(e,
                           {"id", "label", "group", "type", "projections", "location",
                            "reference_accuracy", "location_estimate",
                            "position_covariance", "pinned", "valid", "internal"},
                           report);
        Marker marker;
        marker.id = parse_i32(require_attr(e, "id"));
        marker.label = require_attr(e, "label");
        marker.group_id = find_attr(e, "group") != nullptr
                              ? parse_i32(require_attr(e, "group"))
                              : -1;
        marker.type = parse_marker_type(attr_or(e, "type", "regular"));
        for (const XmlNode& proj : e.children) {
            if (proj.name == "meta") {
                read_meta(&proj, marker.meta);
                continue;
            }
            if (proj.name != "projection") {
                continue;
            }
            MarkerProjection p;
            p.camera_id = parse_i32(require_attr(proj, "camera_id"));
            const auto px = parse_pair(require_attr(proj, "pixel"), "<projection> pixel");
            p.pixel = Eigen::Vector2d(px.first, px.second);
            p.enabled = attr_or(proj, "enabled", "true") != "false";
            marker.projections.push_back(p);
        }
        if (const std::string* location = find_attr(e, "location")) {
            marker.reference = parse_vec3(*location);
            marker.reference_accuracy =
                parse_vec3(attr_or(e, "reference_accuracy",
                                   vec3(Eigen::Vector3d::Constant(0.5))));
        }
        if (const std::string* estimate = find_attr(e, "location_estimate")) {
            marker.position = parse_vec3(*estimate);
            marker.position_covariance =
                parse_covariance9(attr_or(e, "position_covariance",
                                          covariance9(Eigen::Matrix3d::Zero())));
        }
        marker.pinned = attr_or(e, "pinned", "0") != "0";
        marker.valid = attr_or(e, "valid", "0") != "0";
        marker.internal = attr_or(e, "internal", "0") != "0";
        chunk.markers().push_back(std::move(marker));
    }
}

void read_scalebars(const XmlNode& node, Chunk& chunk, ReadReport* report) {
    const XmlNode* scalebars = find_child(node, "scalebars");
    if (scalebars == nullptr) {
        return;
    }
    for (const XmlNode& e : scalebars->children) {
        warn_unknown_attrs(e,
                           {"id", "label", "from_kind", "from_id", "to_kind", "to_id",
                            "reference_length", "reference_accuracy",
                            "estimated_length"},
                           report);
        Scalebar bar;
        bar.id = parse_i32(require_attr(e, "id"));
        bar.label = require_attr(e, "label");
        bar.from.kind = parse_endpoint_kind(require_attr(e, "from_kind"));
        bar.from.id = parse_i32(require_attr(e, "from_id"));
        bar.to.kind = parse_endpoint_kind(require_attr(e, "to_kind"));
        bar.to.id = parse_i32(require_attr(e, "to_id"));
        bar.reference_length_m = parse_double(require_attr(e, "reference_length"));
        bar.reference_accuracy_m = parse_double(require_attr(e, "reference_accuracy"));
        bar.estimated_length_m = parse_double(require_attr(e, "estimated_length"));
        chunk.scalebars().push_back(std::move(bar));
    }
}

void decode_tie_points(const XmlNode& tie_points, const ZipSource& source, TiePoints& out) {
    for (const XmlNode& e : tie_points.children) {
        const std::string path = require_attr(e, "path");
        if (e.name == "keypoint_set") {
            KeypointSet set;
            set.camera_id = parse_i32(require_attr(e, "camera_id"));
            sidecar::decode_keypoints(require_entry(source, path), set);
            if (set.keypoints.size() !=
                static_cast<std::size_t>(parse_ll(require_attr(e, "count")))) {
                throw ProjectIOError("keypoint count mismatch for camera " +
                                     std::to_string(set.camera_id));
            }
            out.keypoint_sets.push_back(std::move(set));
        } else if (e.name == "matches") {
            out.matches = sidecar::decode_matches(require_entry(source, path));
            if (out.matches.size() !=
                static_cast<std::size_t>(parse_ll(require_attr(e, "pairs")))) {
                throw ProjectIOError("matches count mismatch in doc.xml");
            }
        } else {
            out.tracks = sidecar::decode_tracks(require_entry(source, path));
            if (out.tracks.size() !=
                static_cast<std::size_t>(parse_ll(require_attr(e, "count")))) {
                throw ProjectIOError("tracks count mismatch in doc.xml");
            }
            if (const std::string* cov_path = find_attr(e, "covariance_path")) {
                const std::vector<std::optional<Eigen::Matrix3f>> covariance =
                    sidecar::decode_track_covariance(require_entry(source, *cov_path));
                if (covariance.size() != out.tracks.size()) {
                    throw ProjectIOError("track covariance count mismatch in doc.xml");
                }
                for (std::size_t i = 0; i < covariance.size(); ++i) {
                    out.tracks[i].covariance = covariance[i];
                }
            }
        }
    }
}

void read_tie_points(const XmlNode& node, Chunk& chunk, const ZipSource& source,
                     ReadReport* report, const IoContext& context) {
    const XmlNode* tie_points = find_child(node, "tie_points");
    if (tie_points == nullptr) {
        return;
    }
    for (const XmlNode& e : tie_points->children) {
        if (e.name != "keypoint_set" && e.name != "matches" && e.name != "tracks") {
            throw ProjectIOError("doc.xml: unknown <tie_points> child <" + e.name + ">");
        }
        require_attr(e, "path");
        if (e.name == "keypoint_set") {
            warn_unknown_attrs(e, {"camera_id", "count", "path"}, report);
        } else if (e.name == "matches") {
            warn_unknown_attrs(e, {"pairs", "path"}, report);
        } else {
            warn_unknown_attrs(e, {"count", "path", "covariance_path"}, report);
        }
    }
    if (context.lazy_source != nullptr && !tie_points->children.empty()) {
        // Left in the archive: the loader decodes the whole container on first
        // access and runs the cross-checks the eager path runs below.
        std::shared_ptr<LazySource> lazy_source = context.lazy_source;
        auto camera_ids = camera_id_set(chunk);
        chunk.set_tie_points_lazy(std::make_shared<LazyAsset>(
            lazy_source, std::vector<LazyRecord>{lazy_record_of(*tie_points, false)},
            [lazy_source, camera_ids](void* target, const std::vector<LazyRecord>& records) {
                TiePoints& out = *static_cast<TiePoints*>(target);
                const XmlNode element = xml_of(records.front());
                lazy_source->with_reader([&](const ZipSource& archive) {
                    decode_tie_points(element, archive, out);
                });
                sidecar::validate_tie_points_payload(out, *camera_ids);
            }));
        return;
    }
    decode_tie_points(*tie_points, source, chunk.tie_points_unloaded());
    // Cross-check every invariant once the whole container is assembled, using
    // the exact validator the writer runs.
    sidecar::validate_tie_points(chunk);
}

void read_masks(const XmlNode& node, Chunk& chunk, const ZipSource& source,
                ReadReport* report) {
    const XmlNode* sets = find_child(node, "mask_sets");
    if (sets == nullptr) {
        return;
    }
    const XmlNode* masks = find_child(*sets, "masks");
    if (masks == nullptr) {
        return;
    }
    for (const XmlNode& e : masks->children) {
        warn_unknown_attrs(e, {"camera_id", "width", "height", "invert", "kind", "source", "coverage",
                           "revision", "path"}, report);
        Mask mask = sidecar::decode_mask(require_entry(source, require_attr(e, "path")));
        if (mask.camera_id != parse_int(require_attr(e, "camera_id")) ||
            mask.width != parse_int(require_attr(e, "width")) ||
            mask.height != parse_int(require_attr(e, "height"))) {
            throw ProjectIOError("doc.xml: <mask> header does not match its sidecar");
        }
        if (attr_or(e, "invert", "false") == "true") {
            mask.invert = true;
        }
        // Absent attributes (older projects) take the defaults;
        // the cached coverage is recomputed so it is never stale.
        if (const std::string kind = attr_or(e, "kind", "generated");
            !parse_mask_kind(kind, mask.kind)) {
            throw ProjectIOError("doc.xml: <mask> has unknown kind '" + kind + "'");
        }
        mask.source = attr_or(e, "source", "");
        if (const std::string* coverage = find_attr(e, "coverage")) {
            mask.coverage = parse_double(*coverage);
        } else {
            mask.coverage = mask_set_fraction(mask);
        }
        const long long revision = parse_ll(attr_or(e, "revision", "0"));
        if (revision < 0) {
            throw ProjectIOError("doc.xml: <mask> has a negative revision");
        }
        mask.revision = static_cast<std::uint64_t>(revision);
        chunk.masks().push_back(std::move(mask));
    }
}

// -- assets ----------------------------------------------------------------

void validate_depth_maps_payload_of(const DepthMapsAsset& slot,
                                    const std::unordered_set<std::int32_t>& camera_ids) {
    sidecar::validate_depth_maps_payload(*slot.data, camera_ids);
}

/// The attribute warnings for a model's texture pages, raised when the model is
/// left in the archive (the decoder that raises them otherwise runs later).
void warn_model_texture_attrs(const XmlNode& e, ReadReport* report) {
    if (const XmlNode* texture = find_child(e, "texture")) {
        warn_unknown_attrs(*texture, {"pages"}, report);
        for (const XmlNode* page : find_children(*texture, "page")) {
            warn_unknown_attrs(*page, {"path"}, report);
        }
    }
    for (const XmlNode* map_node : find_children(e, "texture_map")) {
        warn_unknown_attrs(*map_node, {"kind", "pages", "range_lo", "range_hi"}, report);
        for (const XmlNode* page : find_children(*map_node, "page")) {
            warn_unknown_attrs(*page, {"path"}, report);
        }
    }
}

void decode_depth_maps(const XmlNode& e, const ZipSource& source, const IoContext& context, DepthMapsAsset& slot) {
    if (const std::string* path = find_attr(e, "path")) {
        // A large entry is inflated straight to a scratch file and decoded
        // from it, so the encoded bytes are never held as one buffer beside
        // the decoded product. Below the threshold the in-memory path runs.
        if (context.stream_threshold != 0 &&
            source.entry_size(*path) >= context.stream_threshold) {
            sidecar::ScopedScratchFile scratch("depth_maps_read", context.scratch_dir);
            source.extract_to_file(*path, scratch.path());
            *slot.data = sidecar::decode_depth_maps_file(scratch.path());
        } else {
            *slot.data = sidecar::decode_depth_maps(require_entry(source, *path));
        }
        if (slot.data->size() !=
            static_cast<std::size_t>(parse_ll(require_attr(e, "count")))) {
            throw ProjectIOError("depth map count mismatch in doc.xml");
        }
    }
}

void read_depth_map_sets(const XmlNode& node, Chunk& chunk, const ZipSource& source,
                         ReadReport* report, const IoContext& context) {
    const XmlNode* container = find_child(node, "depth_map_sets");
    if (container == nullptr) {
        return;
    }
    const auto camera_ids = context.lazy_source != nullptr ? camera_id_set(chunk) : nullptr;
    for (const XmlNode& e : container->children) {
        if (e.name == "depth_map_store") {
            warn_unknown_attrs(e, {"path", "count"}, report);
            const std::string path = require_attr(e, "path");
            std::error_code ec;
            const std::filesystem::path base = std::filesystem::temp_directory_path(ec);
            if (ec) {
                throw ProjectIOError("no temporary directory for a depth-map store");
            }
            static std::atomic<unsigned> store_counter{0};
            const std::filesystem::path root =
                base / ("alphashape_depth_store_" + std::to_string(platform::process_id()) +
                        "_" + std::to_string(store_counter.fetch_add(1)));
            std::filesystem::remove_all(root, ec);
            std::filesystem::create_directories(root, ec);
            if (ec) {
                throw ProjectIOError("cannot create " + root.string());
            }
            // Extract the manifest, open the store (which then owns and cleans
            // up the directory, also on a failure below), then stream each tile
            // entry to its file. Nothing is held in memory beyond one chunk.
            source.extract_to_file(path, (root / "depth_maps.json").string());
            DepthMapStore store = DepthMapStore::open_owned(root);
            if (store.maps().size() !=
                static_cast<std::size_t>(parse_ll(require_attr(e, "count")))) {
                throw ProjectIOError("depth map store count mismatch in doc.xml");
            }
            const std::string name = kDepthStoreManifestName;
            if (path.size() < name.size() ||
                path.compare(path.size() - name.size(), name.size(), name) != 0) {
                throw ProjectIOError("depth map store manifest has an unexpected path");
            }
            const std::string dir = path.substr(0, path.size() - name.size());
            if (context.lazy_source != nullptr) {
                // Leave the tiles in the archive. The store extracts each one to
                // its scratch file the first time it is read, so a project whose
                // depth maps are never touched pays for the manifest only.
                auto present = std::make_shared<std::unordered_set<std::string>>();
                for (const DepthMapInfo& info : store.maps()) {
                    for (int ty = 0; ty < info.tile_rows; ++ty) {
                        for (int tx = 0; tx < info.tile_cols; ++tx) {
                            std::string tile_entry =
                                depth_store_tile_entry(dir, info.camera_id, tx, ty);
                            if (source.contains(tile_entry)) {
                                present->insert(std::move(tile_entry));
                            }
                        }
                    }
                }
                const std::shared_ptr<LazySource> archive = context.lazy_source;
                LazyTileSource tiles;
                tiles.has = [present, dir](std::int32_t camera_id, int tx, int ty) {
                    return present->count(depth_store_tile_entry(dir, camera_id, tx, ty)) != 0;
                };
                tiles.fetch = [archive, dir](std::int32_t camera_id, int tx, int ty,
                                             const std::filesystem::path& dest) {
                    const std::string tile_entry = depth_store_tile_entry(dir, camera_id, tx, ty);
                    archive->with_reader([&](const ZipSource& reader) {
                        reader.extract_to_file(tile_entry, dest.string());
                    });
                };
                store.set_lazy_tiles(std::move(tiles));
                chunk.set_depth_map_store(
                    std::make_shared<const DepthMapStore>(std::move(store)));
                continue;
            }
            for (const DepthMapInfo& info : store.maps()) {
                for (int ty = 0; ty < info.tile_rows; ++ty) {
                    for (int tx = 0; tx < info.tile_cols; ++tx) {
                        const std::string tile_entry =
                            depth_store_tile_entry(dir, info.camera_id, tx, ty);
                        if (!source.contains(tile_entry)) {
                            continue;
                        }
                        const std::filesystem::path dest = store.tile_file(info.camera_id, tx, ty);
                        std::filesystem::create_directories(dest.parent_path(), ec);
                        if (ec) {
                            throw ProjectIOError("cannot create " + dest.parent_path().string());
                        }
                        source.extract_to_file(tile_entry, dest.string());
                    }
                }
            }
            chunk.set_depth_map_store(
                std::make_shared<const DepthMapStore>(std::move(store)));
            continue;
        }
        warn_unknown_attrs(e,
                           {"id", "label", "group", "enabled", "active", "count",
                            "path"},
                           report);
        DepthMapsAsset slot;
        read_slot_identity(e, slot);
        if (context.lazy_source != nullptr && find_attr(e, "path") != nullptr) {
            slot.lazy = make_lazy_slot<DepthMapsAsset>(
                context, e,
                [camera_ids](const XmlNode& element, const ZipSource& archive,
                     const IoContext& loader_context, DepthMapsAsset& loaded) {
                    decode_depth_maps(element, archive, loader_context, loaded);
                    validate_depth_maps_payload_of(loaded, *camera_ids);
                });
        } else {
            decode_depth_maps(e, source, context, slot);
        }
        if (attr_or(e, "active", "false") == "true") {
            chunk.set_active_depth_maps_id(slot.id);
        }
        chunk.depth_map_sets_unloaded().push_back(std::move(slot));
    }
    sidecar::validate_dense(chunk);
}

void decode_point_cloud(const XmlNode& e, const ZipSource& source, const IoContext& context, PointCloudAsset& slot) {
    if (const std::string* path = find_attr(e, "path")) {
        if (context.stream_threshold != 0 &&
            source.entry_size(*path) >= context.stream_threshold) {
            sidecar::ScopedScratchFile scratch("point_cloud_read", context.scratch_dir);
            source.extract_to_file(*path, scratch.path());
            // A cloud this large loads into an on-disk store rather than
            // memory; the store is owned by the returned cloud.
            *slot.data = sidecar::decode_point_cloud_file_streaming(
                scratch.path(), context.stream_threshold, context.project_dir);
        } else {
            *slot.data = sidecar::decode_point_cloud(require_entry(source, *path));
        }
        if (slot.data->size() !=
            static_cast<std::size_t>(parse_ll(require_attr(e, "count")))) {
            throw ProjectIOError("point cloud count mismatch in doc.xml");
        }
    }
}

void read_point_clouds(const XmlNode& node, Chunk& chunk, const ZipSource& source,
                       ReadReport* report, const IoContext& context) {
    const XmlNode* container = find_child(node, "dense_clouds");
    if (container == nullptr) {
        return;
    }
    for (const XmlNode& e : container->children) {
        warn_unknown_attrs(e,
                           {"id", "label", "group", "enabled", "active", "count",
                            "path", "hasPointColors", "hasPointNormals",
                            "hasPointConfidence"},
                           report);
        PointCloudAsset slot;
        read_slot_identity(e, slot);
        if (context.lazy_source != nullptr && find_attr(e, "path") != nullptr) {
            slot.lazy = make_lazy_slot<PointCloudAsset>(
                context, e,
                [](const XmlNode& element, const ZipSource& archive,
                     const IoContext& loader_context, PointCloudAsset& loaded) {
                    decode_point_cloud(element, archive, loader_context, loaded);
                    sidecar::validate_point_cloud_payload(*loaded.data);
                });
        } else {
            decode_point_cloud(e, source, context, slot);
        }
        if (attr_or(e, "active", "false") == "true") {
            chunk.set_active_point_cloud_id(slot.id);
        }
        chunk.point_clouds_unloaded().push_back(std::move(slot));
    }
    sidecar::validate_dense(chunk);
}

void decode_model(const XmlNode& e, const ZipSource& source, const IoContext& context, ModelAsset& slot, ReadReport* report) {
    if (const std::string* path = find_attr(e, "path")) {
        if (context.stream_threshold != 0 &&
            source.entry_size(*path) >= context.stream_threshold) {
            sidecar::ScopedScratchFile scratch("mesh_read", context.scratch_dir);
            source.extract_to_file(*path, scratch.path());
            *slot.data = sidecar::decode_mesh_file(scratch.path());
        } else {
            *slot.data = sidecar::decode_mesh(require_entry(source, *path));
        }
        if (slot.data->faces.size() !=
                static_cast<std::size_t>(parse_ll(require_attr(e, "faceCount"))) ||
            slot.data->vertices.size() !=
                static_cast<std::size_t>(parse_ll(require_attr(e, "vertexCount")))) {
            throw ProjectIOError("mesh counts mismatch in doc.xml");
        }
    }
    if (const XmlNode* texture = find_child(e, "texture")) {
        warn_unknown_attrs(*texture, {"pages"}, report);
        const long long pages = parse_ll(attr_or(*texture, "pages", "0"));
        if (pages < 0) {
            throw ProjectIOError("mesh texture count is negative in doc.xml");
        }
        std::vector<const XmlNode*> page_nodes = find_children(*texture, "page");
        if (static_cast<long long>(page_nodes.size()) != pages) {
            throw ProjectIOError("doc.xml: <texture> page count does not match");
        }
        for (const XmlNode* page : page_nodes) {
            warn_unknown_attrs(*page, {"path"}, report);
            const std::vector<std::uint8_t> bytes =
                require_entry(source, require_attr(*page, "path"));
            slot.textures.push_back(
                image_detail::png_decode(bytes.data(), bytes.size()));
        }
    }
    for (const XmlNode* map_node : find_children(e, "texture_map")) {
        warn_unknown_attrs(*map_node, {"kind", "pages", "range_lo", "range_hi"}, report);
        TextureMap map;
        map.kind = require_attr(*map_node, "kind");
        map.range_lo = static_cast<float>(parse_double(attr_or(*map_node, "range_lo", "0")));
        map.range_hi = static_cast<float>(parse_double(attr_or(*map_node, "range_hi", "0")));
        const std::vector<const XmlNode*> page_map_nodes = find_children(*map_node, "page");
        if (static_cast<long long>(page_map_nodes.size()) !=
            parse_ll(attr_or(*map_node, "pages", "0"))) {
            throw ProjectIOError("doc.xml: <texture_map> page count does not match");
        }
        for (const XmlNode* page : page_map_nodes) {
            warn_unknown_attrs(*page, {"path"}, report);
            const std::vector<std::uint8_t> bytes =
                require_entry(source, require_attr(*page, "path"));
            map.pages.push_back(image_detail::png_decode(bytes.data(), bytes.size()));
        }
        slot.maps.push_back(std::move(map));
    }
}

void read_models(const XmlNode& node, Chunk& chunk, const ZipSource& source,
                 ReadReport* report, const IoContext& context) {
    const XmlNode* container = find_child(node, "models");
    if (container == nullptr) {
        return;
    }
    for (const XmlNode& e : container->children) {
        if (e.name == "group") {
            warn_unknown_attrs(e, {"id", "label", "members"}, report);
            ModelGroup group;
            group.id = parse_i32(require_attr(e, "id"));
            group.label = require_attr(e, "label");
            group.members = parse_id_list(attr_or(e, "members", std::string()));
            chunk.model_groups().push_back(std::move(group));
            continue;
        }
        warn_unknown_attrs(e,
                           {"id", "label", "group", "enabled", "active", "path",
                            "source_id", "faceCount", "vertexCount",
                            "hasVertexColors", "hasVertexConfidence", "hasUV"},
                           report);
        ModelAsset slot;
        read_slot_identity(e, slot);
        if (const std::string* source_id = find_attr(e, "source_id")) {
            slot.source_id = parse_ll(*source_id);
        }
        if (context.lazy_source != nullptr && find_attr(e, "path") != nullptr) {
            warn_model_texture_attrs(e, report);
            slot.lazy = make_lazy_slot<ModelAsset>(
                context, e,
                [](const XmlNode& element, const ZipSource& archive,
                     const IoContext& loader_context, ModelAsset& loaded) {
                    decode_model(element, archive, loader_context, loaded, nullptr);
                    sidecar::validate_mesh_payload(*loaded.data);
                    sidecar::validate_model_textures_payload(loaded);
                    sidecar::validate_texture_maps_payload(loaded);
                });
        } else {
            decode_model(e, source, context, slot, report);
        }
        if (attr_or(e, "active", "false") == "true") {
            chunk.set_active_model_id(slot.id);
        }
        chunk.models_unloaded().push_back(std::move(slot));
    }
    sidecar::validate_mesh(chunk);
    sidecar::validate_model_textures(chunk);
    sidecar::validate_texture_maps(chunk);
}


void decode_elevation(const XmlNode& e, const ZipSource& source, const IoContext& context, ElevationAsset& slot) {
    if (const std::string* path = find_attr(e, "path")) {
        // Extract the GeoTIFF straight to a scratch file and decode it from
        // there, so the whole raster is never held as a second copy.
        sidecar::ScopedScratchFile scratch("dem_read", context.scratch_dir);
        source.extract_to_file(*path, scratch.path());
        Elevation dem = sidecar::decode_elevation_file_streaming(
            scratch.path(), context.stream_threshold, context.project_dir);
        dem.source = attr_or(e, "source_data", std::string());
        const RasterGrid& g = dem.raster.grid;
        if (g.width != parse_int(require_attr(e, "width")) ||
            g.height != parse_int(require_attr(e, "height"))) {
            throw ProjectIOError(
                "doc.xml: <elevation> dimensions do not match the GeoTIFF");
        }
        const auto origin =
            parse_pair(require_attr(e, "origin"), "<elevation> origin");
        const auto pixel_size =
            parse_pair(require_attr(e, "pixel_size"), "<elevation> pixel_size");
        if (origin.first != g.origin_x || origin.second != g.origin_y ||
            pixel_size.first != g.pixel_size_x ||
            pixel_size.second != g.pixel_size_y) {
            throw ProjectIOError(
                "doc.xml: <elevation> georeferencing does not match the GeoTIFF");
        }
        if (parse_int(require_attr(e, "epsg")) != dem.epsg()) {
            throw ProjectIOError(
                "doc.xml: <elevation> epsg does not match the GeoTIFF");
        }
        // The WKT is optional: an EPSG-only element (any older project)
        // leaves `dem.crs` as the decoded code, which is the same CRS.
        dem.crs.wkt = attr_or(e, "crs_wkt", std::string());
        dem.nodata =
            static_cast<float>(parse_double(require_attr(e, "nodataValue")));
        dem.interpolation = attr_or(e, "interpolation", std::string());
        // The support mask is optional: an absent entry means every valid
        // cell was supported (an old project, or a DEM with no fill).
        if (const std::string* support_path = find_attr(e, "support_path")) {
            dem.support = sidecar::decode_elevation_support(
                require_entry(source, *support_path), g.width, g.height);
        }
        if (const std::string* edited_path = find_attr(e, "edited_path")) {
            dem.edited = sidecar::decode_elevation_support(
                require_entry(source, *edited_path), g.width, g.height);
        }
        *slot.data = std::move(dem);
    }
}

void read_elevations(const XmlNode& node, Chunk& chunk, const ZipSource& source,
                     ReadReport* report, const IoContext& context) {
    const XmlNode* container = find_child(node, "elevations");
    if (container == nullptr) {
        return;
    }
    for (const XmlNode& e : container->children) {
        warn_unknown_attrs(e,
                           {"id", "label", "group", "enabled", "active", "path",
                            "width", "height", "origin", "pixel_size", "epsg",
                            "crs_wkt", "nodataValue", "source_data", "support_path",
                            "interpolation", "edited_path"},
                           report);
        ElevationAsset slot;
        read_slot_identity(e, slot);
        if (context.lazy_source != nullptr && find_attr(e, "path") != nullptr) {
            slot.lazy = make_lazy_slot<ElevationAsset>(
                context, e,
                [](const XmlNode& element, const ZipSource& archive,
                     const IoContext& loader_context, ElevationAsset& loaded) {
                    decode_elevation(element, archive, loader_context, loaded);
                    sidecar::validate_elevation_payload(*loaded.data);
                });
        } else {
            decode_elevation(e, source, context, slot);
        }
        if (attr_or(e, "active", "false") == "true") {
            chunk.set_active_elevation_id(slot.id);
        }
        chunk.elevations_unloaded().push_back(std::move(slot));
    }
    sidecar::validate_products(chunk);
}

void decode_orthomosaic(const XmlNode& e, const ZipSource& source, const IoContext& context, OrthomosaicAsset& slot) {
    if (const std::string* path = find_attr(e, "path")) {
        // Extract the GeoTIFF straight to a scratch file and decode it from
        // there, so the whole raster is never held as a second copy.
        sidecar::ScopedScratchFile scratch("ortho_read", context.scratch_dir);
        source.extract_to_file(*path, scratch.path());
        Orthomosaic mosaic = sidecar::decode_orthomosaic_file_streaming(
            scratch.path(), context.stream_threshold, context.project_dir);
        mosaic.surface = attr_or(e, "blendingMode", std::string());
        const RasterGrid& g = mosaic.raster.grid;
        if (g.width != parse_int(require_attr(e, "width")) ||
            g.height != parse_int(require_attr(e, "height"))) {
            throw ProjectIOError(
                "doc.xml: <orthomosaic> dimensions do not match the GeoTIFF");
        }
        const auto origin =
            parse_pair(require_attr(e, "origin"), "<orthomosaic> origin");
        const auto pixel_size =
            parse_pair(require_attr(e, "pixel_size"), "<orthomosaic> pixel_size");
        if (origin.first != g.origin_x || origin.second != g.origin_y ||
            pixel_size.first != g.pixel_size_x ||
            pixel_size.second != g.pixel_size_y) {
            throw ProjectIOError(
                "doc.xml: <orthomosaic> georeferencing does not match the GeoTIFF");
        }
        if (parse_int(require_attr(e, "epsg")) != mosaic.epsg()) {
            throw ProjectIOError(
                "doc.xml: <orthomosaic> epsg does not match the GeoTIFF");
        }
        mosaic.crs.wkt = attr_or(e, "crs_wkt", std::string());
        // The labels are inflated in chunks straight into the label vector,
        // so the entry is never materialised as a whole byte buffer.
        const std::string labels_path = require_attr(e, "labels_path");
        if (!source.contains(labels_path)) {
            throw ProjectIOError("project.zip is missing '" + labels_path + "'");
        }
        sidecar::OrthoLabelsStreamDecoder decoder(g.width, g.height);
        source.for_each_chunk(
            labels_path,
            [&decoder](const std::uint8_t* p, std::size_t n) {
                decoder.consume(p, n);
            });
        mosaic.labels = decoder.finish();
        // The optional 16-bit spectral bands. Absent for an ordinary
        // orthomosaic, which then loads with no bands exactly as before.
        if (const std::string* bands_path = find_attr(e, "bands_path")) {
            if (!source.contains(*bands_path)) {
                throw ProjectIOError("project.zip is missing '" + *bands_path + "'");
            }
            sidecar::ScopedScratchFile bands_scratch("ortho_bands_read",
                                                     context.scratch_dir);
            source.extract_to_file(*bands_path, bands_scratch.path());
            sidecar::decode_ortho_bands_file(bands_scratch.path(), mosaic);
            if (const std::string* count = find_attr(e, "band_count")) {
                if (parse_int(*count) != mosaic.band_count()) {
                    throw ProjectIOError(
                        "doc.xml: <orthomosaic> band_count does not match the bands GeoTIFF");
                }
            }
        }
        *slot.data = std::move(mosaic);
    }
}

void read_orthomosaics(const XmlNode& node, Chunk& chunk, const ZipSource& source,
                       ReadReport* report, const IoContext& context) {
    const XmlNode* container = find_child(node, "orthomosaics");
    if (container == nullptr) {
        return;
    }
    for (const XmlNode& e : container->children) {
        warn_unknown_attrs(e,
                           {"id", "label", "group", "enabled", "active", "path",
                            "labels_path", "bands_path", "band_count", "width", "height",
                            "origin", "pixel_size", "epsg", "crs_wkt", "blendingMode"},
                           report);
        OrthomosaicAsset slot;
        read_slot_identity(e, slot);
        if (context.lazy_source != nullptr && find_attr(e, "path") != nullptr) {
            slot.lazy = make_lazy_slot<OrthomosaicAsset>(
                context, e,
                [](const XmlNode& element, const ZipSource& archive,
                     const IoContext& loader_context, OrthomosaicAsset& loaded) {
                    decode_orthomosaic(element, archive, loader_context, loaded);
                    sidecar::validate_ortho_payload(*loaded.data);
                });
        } else {
            decode_orthomosaic(e, source, context, slot);
        }
        if (attr_or(e, "active", "false") == "true") {
            chunk.set_active_orthomosaic_id(slot.id);
        }
        chunk.orthomosaics_unloaded().push_back(std::move(slot));
    }
    sidecar::validate_products(chunk);
}

void read_shapes(const XmlNode& node, Chunk& chunk, const ZipSource& source,
                 ReadReport* report) {
    const XmlNode* container = find_child(node, "shapes");
    if (container == nullptr) {
        return;
    }
    warn_unknown_attrs(*container, {"path", "count"}, report);
    if (const std::string* path = find_attr(*container, "path")) {
        chunk.shapes() = sidecar::decode_shapes(require_entry(source, *path));
        if (chunk.shapes().features.size() !=
            static_cast<std::size_t>(parse_ll(require_attr(*container, "count")))) {
            throw ProjectIOError("doc.xml: <shapes> count does not match shapes.shp");
        }
    }
    // The XML mirror of each shape; the sidecar is authoritative for geometry
    // and attributes, but the element list must agree with it.
    std::vector<const XmlNode*> elements = find_children(*container, "shape");
    if (!elements.empty()) {
        if (elements.size() != chunk.shapes().features.size()) {
            throw ProjectIOError("doc.xml: <shape> element count does not match shapes.shp");
        }
        for (std::size_t i = 0; i < elements.size(); ++i) {
            const Shape& stored = chunk.shapes().features[i];
            const XmlNode& e = *elements[i];
            warn_unknown_attrs(e,
                               {"id", "type", "label", "layer", "closed",
                                "has_altitude"},
                               report);
            if (parse_i32(require_attr(e, "id")) != stored.id ||
                parse_shape_type(require_attr(e, "type")) != stored.type ||
                require_attr(e, "label") != stored.label ||
                attr_or(e, "layer", "Default") != stored.layer ||
                parse_bool(attr_or(e, "has_altitude", "false")) !=
                    stored.has_altitude) {
                throw ProjectIOError("doc.xml: <shape> element does not match shapes.shp");
            }
        }
    }
    // Groups live in shapes.shp; the XML mirror must agree with it rather than
    // being appended a second time.
    if (const XmlNode* groups = find_child(*container, "shape_groups")) {
        const std::vector<const XmlNode*> group_nodes = find_children(*groups, "group");
        if (group_nodes.size() != chunk.shapes().groups.size()) {
            throw ProjectIOError(
                "doc.xml: <shape_groups> count does not match shapes.shp");
        }
        for (std::size_t i = 0; i < group_nodes.size(); ++i) {
            const ShapeGroup& stored = chunk.shapes().groups[i];
            const XmlNode& g = *group_nodes[i];
            warn_unknown_attrs(g, {"id", "label", "members"}, report);
            if (parse_i32(require_attr(g, "id")) != stored.id ||
                require_attr(g, "label") != stored.label ||
                parse_id_list(attr_or(g, "members", std::string())) != stored.members) {
                throw ProjectIOError(
                    "doc.xml: <shape_groups> entry does not match shapes.shp");
            }
        }
    }
}

void read_trajectories(const XmlNode& node, Chunk& chunk, const ZipSource& source,
                       ReadReport* report) {
    const XmlNode* container = find_child(node, "trajectories");
    if (container == nullptr) {
        return;
    }
    for (const XmlNode& e : container->children) {
        warn_unknown_attrs(e, {"id", "label", "count", "path"}, report);
        Trajectory trajectory =
            sidecar::decode_trajectory(require_entry(source, require_attr(e, "path")));
        if (trajectory.id != parse_i32(require_attr(e, "id")) ||
            trajectory.label != require_attr(e, "label") ||
            trajectory.points.size() !=
                static_cast<std::size_t>(parse_ll(require_attr(e, "count")))) {
            throw ProjectIOError("doc.xml: <trajectory> does not match its sidecar");
        }
        chunk.trajectories().push_back(std::move(trajectory));
    }
}

void read_panorama(const XmlNode& node, Chunk& chunk, const ZipSource& source,
                   ReadReport* report) {
    const XmlNode* e = find_child(node, "panorama");
    if (e == nullptr) {
        return;
    }
    warn_unknown_attrs(*e,
                       {"id", "label", "group", "enabled", "path", "width",
                        "height"},
                       report);
    PanoramaAsset panorama;
    read_slot_identity(*e, panorama);
    if (const std::string* path = find_attr(*e, "path")) {
        const std::vector<std::uint8_t> bytes = require_entry(source, *path);
        panorama.data = std::make_shared<Image>(
            image_detail::png_decode(bytes.data(), bytes.size()));
        if (panorama.data->width() != parse_int(require_attr(*e, "width")) ||
            panorama.data->height() != parse_int(require_attr(*e, "height"))) {
            throw ProjectIOError("doc.xml: <panorama> size does not match the image");
        }
    } else {
        add_warning(report, "doc.xml: <panorama> entry has no image; it loads empty");
    }
    chunk.panorama() = std::move(panorama);
}

void decode_tiled_model(const XmlNode& e, const ZipSource& source, TiledModelAsset& slot) {
    if (const std::string* path = find_attr(e, "path")) {
        *slot.data = sidecar::decode_tiled_model(require_entry(source, *path));
        if (slot.data->payload.size() !=
            static_cast<std::size_t>(parse_ll(require_attr(e, "size")))) {
            throw ProjectIOError("doc.xml: <tiled_model> size does not match");
        }
    }
}

void read_tiled_models(const XmlNode& node, Chunk& chunk, const ZipSource& source,
                       ReadReport* report, const IoContext& context) {
    const XmlNode* container = find_child(node, "tiled_models");
    if (container == nullptr) {
        return;
    }
    for (const XmlNode& e : container->children) {
        warn_unknown_attrs(e,
                           {"id", "label", "group", "enabled", "active", "path",
                            "size"},
                           report);
        TiledModelAsset slot;
        read_slot_identity(e, slot);
        if (context.lazy_source != nullptr && find_attr(e, "path") != nullptr) {
            slot.lazy = make_lazy_slot<TiledModelAsset>(
                context, e,
                [](const XmlNode& element, const ZipSource& archive, const IoContext&,
                   TiledModelAsset& loaded) {
                    decode_tiled_model(element, archive, loaded);
                });
        } else {
            decode_tiled_model(e, source, slot);
        }
        if (attr_or(e, "active", "false") == "true") {
            chunk.set_active_tiled_model_id(slot.id);
        }
        chunk.tiled_models_unloaded().push_back(std::move(slot));
    }
}

/// The set of element names a v2 <chunk> may carry (§4.4). Anything else is a
/// hard error: v2 is strict inside <chunk> so writer/reader drift cannot pass
/// silently.
void check_chunk_vocabulary(const XmlNode& node) {
    static const char* const kAllowed[] = {
        "sensors",   "cameras",    "camera_groups", "components", "frames",     "markers",
        "scalebars", "tie_points", "mask_sets",     "depth_map_sets",
        "dense_clouds", "models",  "tiled_models",  "elevations", "orthomosaics",
        "trajectories", "shapes",  "panorama",      "region",     "transform",
        "crs",       "meta",       "camera_crs",    "marker_crs", "world_crs",
        "reference",
    };
    for (const XmlNode& child : node.children) {
        bool known = false;
        for (const char* name : kAllowed) {
            if (child.name == name) {
                known = true;
                break;
            }
        }
        if (!known) {
            throw ProjectIOError("doc.xml: unknown element <" + child.name +
                                 "> in chunk (format v2)");
        }
    }
}

void read_chunk(const XmlNode& node, Workspace& workspace, const ZipSource& source,
                ReadReport* report, const IoContext& context) {
    check_chunk_vocabulary(node);
    warn_unknown_attrs(node, {"id", "label", "next_id"}, report);
    Chunk& chunk = workspace.restore_chunk(parse_i32(require_attr(node, "id")),
                                           require_attr(node, "label"));
    docxml_detail::read_sensors(node, chunk, report);
    docxml_detail::read_cameras(node, chunk, report);
    // Older film projects (and any written before the invariant)
    // carry raw scan sizes next to a normalised-frame film layout. Normalise on
    // load rather than leaving a chunk that mixes pixel spaces, and report it.
    for (std::size_t s = 0; s < chunk.sensors().size(); ++s) {
        Sensor& sensor = chunk.sensors()[s];
        if (!sensor.film.enabled) {
            continue;
        }
        const SensorFilmNormalisation done = normalise_sensor_film(
            sensor, chunk.cameras(), static_cast<std::int32_t>(s));
        if (report != nullptr && (done.sizes_changed || done.coefficients_rescaled)) {
            report->warnings.push_back(
                "doc.xml: sensor " + std::to_string(s) +
                " was stored in raw scan pixels; normalised it to the film frame");
        }
    }
    docxml_detail::read_camera_groups(node, chunk, report);
    docxml_detail::read_components(node, chunk, report);
    docxml_detail::read_frames(node, chunk, source, report);
    warn_missing_frame_files(chunk.frames(), report);
    docxml_detail::read_markers(node, chunk, report);
    docxml_detail::read_scalebars(node, chunk, report);
    docxml_detail::read_tie_points(node, chunk, source, report, context);
    docxml_detail::read_masks(node, chunk, source, report);
    docxml_detail::read_depth_map_sets(node, chunk, source, report, context);
    docxml_detail::read_point_clouds(node, chunk, source, report, context);
    docxml_detail::read_models(node, chunk, source, report, context);
    docxml_detail::read_tiled_models(node, chunk, source, report, context);
    docxml_detail::read_elevations(node, chunk, source, report, context);
    docxml_detail::read_orthomosaics(node, chunk, source, report, context);
    docxml_detail::read_trajectories(node, chunk, source, report);
    docxml_detail::read_shapes(node, chunk, source, report);
    docxml_detail::read_panorama(node, chunk, source, report);

    if (const XmlNode* region = find_child(node, "region")) {
        warn_unknown_attrs(*region, {"centre", "size", "rotation"}, report);
        chunk.region().centre = parse_vec3(require_attr(*region, "centre"));
        chunk.region().size = parse_vec3(require_attr(*region, "size"));
        // Absent means identity (the pre-rotation format).
        chunk.region().rotation = Eigen::Matrix3d::Identity();
        if (const std::string* rotation = find_attr(*region, "rotation")) {
            chunk.region().rotation = parse_matrix3(*rotation);
        }
    }
    if (const XmlNode* transform = find_child(node, "transform")) {
        warn_unknown_attrs(*transform, {"matrix"}, report);
        chunk.transform() = parse_matrix4(require_attr(*transform, "matrix"));
    }
    read_crs(find_child(node, "crs"), chunk.crs());
    read_crs_slots(node, chunk, report);
    read_reference_settings(node, chunk, report);
    read_meta(find_child(node, "meta"), chunk.meta());

    // The id allocator, when the writer recorded it, and then reserve every
    // restored id so a later allocate_id() cannot collide with one of them.
    if (const std::string* next_id = find_attr(node, "next_id")) {
        chunk.set_next_id(parse_i32(*next_id));
    }
    for (const auto& asset : chunk.elevations_unloaded()) chunk.reserve_id(asset.id);
    for (const auto& asset : chunk.orthomosaics_unloaded()) chunk.reserve_id(asset.id);
    for (const auto& asset : chunk.models_unloaded()) chunk.reserve_id(asset.id);
    for (const auto& asset : chunk.point_clouds_unloaded()) chunk.reserve_id(asset.id);
    for (const auto& asset : chunk.depth_map_sets_unloaded()) chunk.reserve_id(asset.id);
    for (const auto& asset : chunk.tiled_models_unloaded()) chunk.reserve_id(asset.id);
    if (chunk.panorama().has_value()) chunk.reserve_id(chunk.panorama()->id);
    for (const auto& marker : chunk.markers()) chunk.reserve_id(marker.id);
    for (const auto& group : chunk.marker_groups()) chunk.reserve_id(group.id);
    for (const auto& group : chunk.model_groups()) chunk.reserve_id(group.id);
    for (const auto& bar : chunk.scalebars()) chunk.reserve_id(bar.id);
    for (const auto& group : chunk.camera_groups()) chunk.reserve_id(group.id);
    for (const auto& shape : chunk.shapes().features) chunk.reserve_id(shape.id);
    for (const auto& group : chunk.shapes().groups) chunk.reserve_id(group.id);
    for (const auto& trajectory : chunk.trajectories()) chunk.reserve_id(trajectory.id);

    // A hand-written project may omit the "active" flag; then the first asset
    // of each kind becomes active rather than leaving an invalid -1 behind.
    if (chunk.active_depth_maps_id() == -1 && !chunk.depth_map_sets_unloaded().empty()) {
        chunk.set_active_depth_maps_id(chunk.depth_map_sets_unloaded().front().id);
    }
    if (chunk.active_point_cloud_id() == -1 && !chunk.point_clouds_unloaded().empty()) {
        chunk.set_active_point_cloud_id(chunk.point_clouds_unloaded().front().id);
    }
    if (chunk.active_model_id() == -1 && !chunk.models_unloaded().empty()) {
        chunk.set_active_model_id(chunk.models_unloaded().front().id);
    }
    if (chunk.active_elevation_id() == -1 && !chunk.elevations_unloaded().empty()) {
        chunk.set_active_elevation_id(chunk.elevations_unloaded().front().id);
    }
    if (chunk.active_orthomosaic_id() == -1 && !chunk.orthomosaics_unloaded().empty()) {
        chunk.set_active_orthomosaic_id(chunk.orthomosaics_unloaded().front().id);
    }
    if (chunk.active_tiled_model_id() == -1 && !chunk.tiled_models_unloaded().empty()) {
        chunk.set_active_tiled_model_id(chunk.tiled_models_unloaded().front().id);
    }

    sidecar::validate_m11_containers(chunk);
}

}  // namespace docxml_detail

std::shared_ptr<Document> read_v2(const XmlNode& root, const ZipSource& source,
                                  ReadReport* report, const IoContext& context) {
    auto document = std::make_shared<Document>();
    Workspace& workspace = document->workspace();
    warn_unknown_children(root, {"global_crs", "meta", "chunks"}, report);
    warn_unknown_attrs(root, {"version", "next_id", "active_id"}, report);
    read_crs(find_child(root, "global_crs"), document->global_crs());
    read_meta(find_child(root, "meta"), document->meta());
    if (const XmlNode* chunks = find_child(root, "chunks")) {
        for (const XmlNode& node : chunks->children) {
            if (node.name == "chunk") {
                docxml_detail::read_chunk(node, workspace, source, report, context);
            }
        }
    }
    // Restore the counter last: it may be ahead of every surviving chunk id
    // (chunks can be deleted), and ids must never be reused.
    const std::int32_t next_id = parse_i32(require_attr(root, "next_id"));
    if (next_id > workspace.next_chunk_id()) {
        workspace.set_next_chunk_id(next_id);
    }
    document->set_active_chunk_id(parse_i32(require_attr(root, "active_id")));
    return document;
}

}  // namespace alphashape::docxml
