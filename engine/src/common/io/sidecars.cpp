#include "common/io/sidecars.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "base/platform/env.hpp"
#include "base/platform/temp.hpp"
#include "base/io/scratch_dir.hpp"
#include "base/utils/error.hpp"
#include "model/cloud/point_attributes.hpp"
#include "model/cloud/point_cloud_store.hpp"
#include "model/raster/geotiff.hpp"
#include "model/raster/tiled_raster_store.hpp"

namespace alphashape::docxml::sidecar {

// ---------------------------------------------------------------------------
// Little-endian primitives.
// ---------------------------------------------------------------------------
void put_u32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    for (unsigned shift = 0; shift < 32; shift += 8) {
        out.push_back(static_cast<std::uint8_t>((v >> shift) & 0xFFU));
    }
}

void put_i32(std::vector<std::uint8_t>& out, std::int32_t v) {
    // A negative int cast to unsigned is defined as the two's-complement bit
    // pattern in C++20, so this round-trips every int32 value exactly.
    put_u32(out, static_cast<std::uint32_t>(v));
}

void put_u64(std::vector<std::uint8_t>& out, std::uint64_t v) {
    for (unsigned shift = 0; shift < 64; shift += 8) {
        out.push_back(static_cast<std::uint8_t>((v >> shift) & 0xFFULL));
    }
}

void put_f32(std::vector<std::uint8_t>& out, float f) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof bits);
    put_u32(out, bits);
}

void put_f64(std::vector<std::uint8_t>& out, double d) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &d, sizeof bits);
    put_u64(out, bits);
}

void put_string(std::vector<std::uint8_t>& out, const std::string& s) {
    put_u32(out, static_cast<std::uint32_t>(s.size()));
    out.insert(out.end(), s.begin(), s.end());
}

namespace {

std::uint32_t get_u32(const std::vector<std::uint8_t>& in, std::size_t at) {
    std::uint32_t v = 0;
    for (unsigned i = 0; i < 4; ++i) {
        v |= static_cast<std::uint32_t>(in[at + i]) << (8U * i);
    }
    return v;
}

std::uint64_t get_u64(const std::vector<std::uint8_t>& in, std::size_t at) {
    std::uint64_t v = 0;
    for (unsigned i = 0; i < 8; ++i) {
        v |= static_cast<std::uint64_t>(in[at + i]) << (8U * i);
    }
    return v;
}

double get_f64(const std::vector<std::uint8_t>& in, std::size_t at) {
    const std::uint64_t bits = get_u64(in, at);
    double d = 0.0;
    std::memcpy(&d, &bits, sizeof d);
    return d;
}

float get_f32(const std::vector<std::uint8_t>& in, std::size_t at) {
    const std::uint32_t bits = get_u32(in, at);
    float f = 0.0F;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

bool is_power_of_two(int v) { return v >= 1 && (v & (v - 1)) == 0; }

bool magic_is(const std::vector<std::uint8_t>& in, const char (&magic)[4]) {
    return in.size() >= 4 && std::memcmp(in.data(), magic, 4) == 0;
}

/// Start a sidecar with `magic` and return a writer positioned after it.
std::vector<std::uint8_t> with_magic(const char (&magic)[4]) {
    return std::vector<std::uint8_t>(magic, magic + 4);
}

}  // namespace

// ---------------------------------------------------------------------------
// ByteReader.
// ---------------------------------------------------------------------------
std::uint32_t ByteReader::u32() {
    if (remaining() < 4) {
        throw ProjectIOError(std::string(what_) + ": truncated");
    }
    const std::uint32_t v = get_u32(in_, at_);
    at_ += 4;
    return v;
}

std::int32_t ByteReader::i32() { return static_cast<std::int32_t>(u32()); }

std::uint8_t ByteReader::u8() {
    if (remaining() < 1) {
        throw ProjectIOError(std::string(what_) + ": truncated");
    }
    const std::uint8_t v = in_[at_];
    at_ += 1;
    return v;
}

std::uint64_t ByteReader::u64() {
    if (remaining() < 8) {
        throw ProjectIOError(std::string(what_) + ": truncated");
    }
    const std::uint64_t v = get_u64(in_, at_);
    at_ += 8;
    return v;
}

double ByteReader::f64() {
    if (remaining() < 8) {
        throw ProjectIOError(std::string(what_) + ": truncated");
    }
    const double v = get_f64(in_, at_);
    at_ += 8;
    return v;
}

float ByteReader::f32() {
    if (remaining() < 4) {
        throw ProjectIOError(std::string(what_) + ": truncated");
    }
    const float v = get_f32(in_, at_);
    at_ += 4;
    return v;
}

std::string ByteReader::string() {
    const std::uint32_t n = u32();
    if (static_cast<std::uint64_t>(n) > remaining()) {
        throw ProjectIOError(std::string(what_) + ": string length exceeds the file");
    }
    std::string out(reinterpret_cast<const char*>(in_.data() + at_), n);
    at_ += n;
    return out;
}

std::uint32_t ByteReader::count(std::uint64_t item_bytes) {
    const std::uint32_t n = u32();
    const std::uint64_t need = static_cast<std::uint64_t>(n) * item_bytes;
    if (need > remaining()) {
        throw ProjectIOError(std::string(what_) + ": count exceeds the file length");
    }
    return n;
}

void ByteReader::f32s(std::uint64_t n, std::vector<float>& out) {
    // Compare n against remaining()/4 rather than n*4 against remaining(): a
    // corrupt header can claim a width*height whose *4 overflows uint64, and
    // the wrapped product would slip past a multiplication-based check.
    if (n > remaining() / 4) {
        throw ProjectIOError(std::string(what_) + ": truncated float array");
    }
    out.resize(static_cast<std::size_t>(n));
    for (float& v : out) {
        v = get_f32(in_, at_);
        at_ += 4;
    }
}

void ByteReader::f64s(std::uint64_t n, std::vector<double>& out) {
    if (n > remaining() / 8) {
        throw ProjectIOError(std::string(what_) + ": truncated double array");
    }
    out.resize(static_cast<std::size_t>(n));
    for (double& v : out) {
        v = get_f64(in_, at_);
        at_ += 8;
    }
}

void ByteReader::u8s(std::uint64_t n, std::vector<std::uint8_t>& out) {
    if (n > remaining()) {
        throw ProjectIOError(std::string(what_) + ": truncated byte array");
    }
    out.assign(in_.begin() + static_cast<std::ptrdiff_t>(at_),
               in_.begin() + static_cast<std::ptrdiff_t>(at_ + static_cast<std::size_t>(n)));
    at_ += static_cast<std::size_t>(n);
}

// ---------------------------------------------------------------------------
// Keypoints: "AKP1", u32 count, count * 4 f32 (x, y, scale, orientation), then
// count * Descriptor::kBytes.
// ---------------------------------------------------------------------------
std::vector<std::uint8_t> encode_keypoints(const KeypointSet& set) {
    std::vector<std::uint8_t> out = with_magic(kKptMagic);
    put_u32(out, static_cast<std::uint32_t>(set.keypoints.size()));
    for (const auto& kp : set.keypoints) {
        put_f32(out, kp.x);
        put_f32(out, kp.y);
        put_f32(out, kp.scale);
        put_f32(out, kp.orientation);
    }
    for (const auto& d : set.descriptors) {
        out.insert(out.end(), d.bytes.begin(), d.bytes.end());
    }
    return out;
}

void decode_keypoints(const std::vector<std::uint8_t>& in, KeypointSet& set) {
    if (!magic_is(in, kKptMagic) || in.size() < 8) {
        throw ProjectIOError("keypoint file: bad header");
    }
    const std::size_t n = get_u32(in, 4);
    // Computed in 64-bit so a hostile count cannot overflow the size check.
    const std::uint64_t expected = 8 + static_cast<std::uint64_t>(n) * 16U +
                                   static_cast<std::uint64_t>(n) * Descriptor::kBytes;
    if (in.size() != expected) {
        throw ProjectIOError("keypoint file: size does not match its count");
    }
    set.keypoints.resize(n);
    set.descriptors.resize(n);
    std::size_t at = 8;
    for (auto& kp : set.keypoints) {
        kp.x = get_f32(in, at);
        kp.y = get_f32(in, at + 4);
        kp.scale = get_f32(in, at + 8);
        kp.orientation = get_f32(in, at + 12);
        at += 16;
    }
    for (auto& d : set.descriptors) {
        std::memcpy(d.bytes.data(), in.data() + at, Descriptor::kBytes);
        at += Descriptor::kBytes;
    }
}

// ---------------------------------------------------------------------------
// Matches: "AMT1", u32 pair count, then per pair i32 camera_a, i32 camera_b,
// u32 match count and that many (u32 index_a, u32 index_b).
// ---------------------------------------------------------------------------
std::vector<std::uint8_t> encode_matches(const std::vector<PairMatches>& pairs) {
    std::vector<std::uint8_t> out = with_magic(kMatchesMagic);
    put_u32(out, static_cast<std::uint32_t>(pairs.size()));
    for (const PairMatches& pair : pairs) {
        put_i32(out, pair.camera_a);
        put_i32(out, pair.camera_b);
        put_u32(out, static_cast<std::uint32_t>(pair.matches.size()));
        for (const KeypointMatch& m : pair.matches) {
            put_u32(out, m.index_a);
            put_u32(out, m.index_b);
        }
    }
    return out;
}

std::vector<PairMatches> decode_matches(const std::vector<std::uint8_t>& in) {
    if (!magic_is(in, kMatchesMagic) || in.size() < 8) {
        throw ProjectIOError("matches file: bad header");
    }
    ByteReader r(in, 4, "matches file");
    // Each pair is at least two i32 ids and a u32 count: 12 bytes.
    const std::uint32_t pair_count = r.count(12);
    std::vector<PairMatches> out;
    out.reserve(pair_count);
    for (std::uint32_t i = 0; i < pair_count; ++i) {
        PairMatches pair;
        pair.camera_a = r.i32();
        pair.camera_b = r.i32();
        const std::uint32_t n = r.count(8);  // each match is two u32: 8 bytes
        pair.matches.resize(n);
        for (KeypointMatch& m : pair.matches) {
            m.index_a = r.u32();
            m.index_b = r.u32();
        }
        out.push_back(std::move(pair));
    }
    if (!r.at_end()) {
        throw ProjectIOError("matches file: trailing bytes");
    }
    return out;
}

// ---------------------------------------------------------------------------
// Tracks: "ATR2", u32 track count, then per track a u32 observation count, that
// many (i32 camera_id, u32 keypoint_index), a u8 has_point flag and, when 1,
// three f64.
// ---------------------------------------------------------------------------
std::vector<std::uint8_t> encode_tracks(const std::vector<Track>& tracks) {
    std::vector<std::uint8_t> out = with_magic(kTracksMagic);
    put_u32(out, static_cast<std::uint32_t>(tracks.size()));
    for (const Track& track : tracks) {
        put_u32(out, static_cast<std::uint32_t>(track.observations.size()));
        for (const Observation& obs : track.observations) {
            put_i32(out, obs.camera_id);
            put_u32(out, obs.keypoint_index);
        }
        if (track.point.has_value()) {
            out.push_back(1);
            put_f64(out, (*track.point).x());
            put_f64(out, (*track.point).y());
            put_f64(out, (*track.point).z());
        } else {
            out.push_back(0);
        }
    }
    return out;
}

std::vector<Track> decode_tracks(const std::vector<std::uint8_t>& in) {
    if (!magic_is(in, kTracksMagic) || in.size() < 8) {
        throw ProjectIOError("tracks file: bad header");
    }
    ByteReader r(in, 4, "tracks file");
    // Each track is at least its u32 observation count plus the u8 has_point.
    const std::uint32_t track_count = r.count(5);
    std::vector<Track> out;
    out.reserve(track_count);
    for (std::uint32_t i = 0; i < track_count; ++i) {
        const std::uint32_t n = r.count(8);  // each observation is i32 + u32
        Track track;
        track.observations.resize(n);
        for (Observation& obs : track.observations) {
            obs.camera_id = r.i32();
            obs.keypoint_index = r.u32();
        }
        const std::uint8_t has_point = r.u8();
        if (has_point > 1) {
            throw ProjectIOError("tracks file: has_point flag is not 0 or 1");
        }
        if (has_point == 1) {
            const double x = r.f64();
            const double y = r.f64();
            const double z = r.f64();
            track.point = Eigen::Vector3d(x, y, z);
        }
        out.push_back(std::move(track));
    }
    if (!r.at_end()) {
        throw ProjectIOError("tracks file: trailing bytes");
    }
    return out;
}

// ---------------------------------------------------------------------------
// Track covariance: "ATC1", u32 track count, then per track a u8 has_covariance
// flag and, when 1, six f32 holding the upper triangle of the 3x3 posterior
// covariance in row-major order: xx xy xz yy yz zz. float, matching
// Track::covariance.
// ---------------------------------------------------------------------------
std::vector<std::uint8_t> encode_track_covariance(const std::vector<Track>& tracks) {
    std::vector<std::uint8_t> out = with_magic(kTrackCovarianceMagic);
    put_u32(out, static_cast<std::uint32_t>(tracks.size()));
    for (const Track& track : tracks) {
        if (!track.covariance.has_value()) {
            out.push_back(0);
            continue;
        }
        const Eigen::Matrix3f& c = *track.covariance;
        if (!c.allFinite()) {
            throw ProjectIOError("track covariance file: value is not finite");
        }
        out.push_back(1);
        put_f32(out, c(0, 0));
        put_f32(out, c(0, 1));
        put_f32(out, c(0, 2));
        put_f32(out, c(1, 1));
        put_f32(out, c(1, 2));
        put_f32(out, c(2, 2));
    }
    return out;
}

std::vector<std::optional<Eigen::Matrix3f>> decode_track_covariance(
    const std::vector<std::uint8_t>& in) {
    if (!magic_is(in, kTrackCovarianceMagic) || in.size() < 8) {
        throw ProjectIOError("track covariance file: bad header");
    }
    ByteReader r(in, 4, "track covariance file");
    // Each track occupies at least its u8 flag.
    const std::uint32_t track_count = r.count(1);
    std::vector<std::optional<Eigen::Matrix3f>> out;
    out.reserve(track_count);
    for (std::uint32_t i = 0; i < track_count; ++i) {
        const std::uint8_t has_covariance = r.u8();
        if (has_covariance > 1) {
            throw ProjectIOError("track covariance file: flag is not 0 or 1");
        }
        if (has_covariance == 0) {
            out.push_back(std::nullopt);
            continue;
        }
        float values[6];
        for (float& value : values) {
            value = r.f32();
            if (!std::isfinite(value)) {
                throw ProjectIOError("track covariance file: value is not finite");
            }
        }
        Eigen::Matrix3f c;
        c(0, 0) = values[0];
        c(0, 1) = values[1];
        c(0, 2) = values[2];
        c(1, 0) = values[1];
        c(1, 1) = values[3];
        c(1, 2) = values[4];
        c(2, 0) = values[2];
        c(2, 1) = values[4];
        c(2, 2) = values[5];
        out.push_back(c);
    }
    if (!r.at_end()) {
        throw ProjectIOError("track covariance file: trailing bytes");
    }
    return out;
}

// ---------------------------------------------------------------------------
// Depth maps. Current "ADM3": u32 map count, then per map u64
// alignment_fingerprint, i32 camera_id, i32 width, i32 height, i32 downscale,
// u8 has_normals, u8 has_confidence, u8 filter_mode (255 = never filtered),
// u8 has_flags, width*height f32 depths and, for each set flag,
// 3*width*height f32 normals, width*height f32 confidence and width*height
// u8 provenance flags. Read-only "ADM2" is the same record without has_flags;
// its maps decode with an empty flags vector ("every pixel measured"), which is
// exactly what a project written before the repair pass means, so no migration
// is needed. Read-only "ADM1" is ADM2 without the fingerprint and the filter
// mode; its maps decode with fingerprint 0 (the "unknown" sentinel, so they are
// never reused) and filter_mode 1 (a pre-ADM2 project only ever stored finished
// sets, filtered "mild" by default).
// ---------------------------------------------------------------------------
constexpr std::uint8_t kCloudHasNormals = 1U << 0U;
constexpr std::uint8_t kCloudHasColours = 1U << 1U;
constexpr std::uint8_t kCloudHasConfidence = 1U << 2U;
constexpr std::uint8_t kCloudHasClasses = 1U << 3U;        // APC2 only
constexpr std::uint8_t kCloudHasSelected = 1U << 4U;       // APC2 only
constexpr std::uint8_t kCloudHasSourceCamera = 1U << 5U;   // APC2 only
constexpr std::uint8_t kCloudApc2Bits = kCloudHasClasses | kCloudHasSelected | kCloudHasSourceCamera;

std::vector<std::uint8_t> encode_depth_maps(const std::vector<DepthMap>& maps) {
    std::vector<std::uint8_t> out = with_magic(kDepthMapsMagic3);
    put_u32(out, static_cast<std::uint32_t>(maps.size()));
    for (const DepthMap& map : maps) {
        const bool has_normals = !map.normals.empty();
        const bool has_confidence = !map.confidence.empty();
        const bool has_flags = !map.flags.empty();
        put_u64(out, map.alignment_fingerprint);
        put_i32(out, map.camera_id);
        put_i32(out, map.width);
        put_i32(out, map.height);
        put_i32(out, map.downscale);
        out.push_back(has_normals ? 1U : 0U);
        out.push_back(has_confidence ? 1U : 0U);
        // filter_mode: -1 (never filtered) is stored as 255, the four modes as
        // themselves, so a re-run can tell an unfiltered map from a filtered one
        // and from a map filtered with a different strength.
        out.push_back(static_cast<std::uint8_t>(map.filter_mode < 0 ? 255 : map.filter_mode));
        // has_flags is written even when the flags are all zero: the encoder
        // never emits an EMPTY vector unless the map had one, so a round trip is
        // byte-identical and "empty" keeps meaning "all measured".
        out.push_back(has_flags ? 1U : 0U);
        for (const float d : map.depths) put_f32(out, d);
        if (has_normals) {
            for (const float n : map.normals) put_f32(out, n);
        }
        if (has_confidence) {
            for (const float c : map.confidence) put_f32(out, c);
        }
        if (has_flags) {
            out.insert(out.end(), map.flags.begin(), map.flags.end());
        }
    }
    return out;
}

std::vector<DepthMap> decode_depth_maps(const std::vector<std::uint8_t>& in) {
    const bool adm3 = magic_is(in, kDepthMapsMagic3);
    const bool adm2 = !adm3 && magic_is(in, kDepthMapsMagic2);
    const bool current = adm3 || adm2;  // both carry the fingerprint and filter mode
    if ((!current && !magic_is(in, kDepthMapsMagic)) || in.size() < 8) {
        throw ProjectIOError("depth map file: bad header");
    }
    // The per-map fixed part: four i32s, two or three u8 flags, and in ADM2/ADM3
    // a leading u64; ADM3 adds has_flags.
    const std::uint64_t head_bytes = adm3 ? 28 : (adm2 ? 27 : 18);
    ByteReader r(in, 4, "depth map file");
    const std::uint32_t count = r.count(head_bytes);
    std::vector<DepthMap> out;
    out.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        DepthMap map;
        if (current) {
            map.alignment_fingerprint = r.u64();
        } else {
            // A pre-ADM2 project stored only finished, filtered sets, and its
            // default filter mode was "mild".
            map.filter_mode = 1;
        }
        map.camera_id = r.i32();
        map.width = r.i32();
        map.height = r.i32();
        map.downscale = r.i32();
        if (map.width < 0 || map.height < 0) {
            throw ProjectIOError("depth map file: negative dimensions");
        }
        if (!is_power_of_two(map.downscale)) {
            throw ProjectIOError("depth map file: downscale is not a power of two");
        }
        const std::uint8_t has_normals = r.u8();
        const std::uint8_t has_confidence = r.u8();
        if (has_normals > 1 || has_confidence > 1) {
            throw ProjectIOError("depth map file: a flag is not 0 or 1");
        }
        if (current) {
            const std::uint8_t mode = r.u8();
            if (mode != 255U && mode > 3U) {
                throw ProjectIOError("depth map file: unknown filter mode");
            }
            map.filter_mode = mode == 255U ? -1 : static_cast<int>(mode);
        }
        std::uint8_t has_flags = 0;
        if (adm3) {
            has_flags = r.u8();
            if (has_flags > 1) {
                throw ProjectIOError("depth map file: the flags flag is not 0 or 1");
            }
        }
        const std::uint64_t pixels =
            static_cast<std::uint64_t>(map.width) * static_cast<std::uint64_t>(map.height);
        r.f32s(pixels, map.depths);
        if (has_normals == 1) {
            r.f32s(pixels * 3U, map.normals);
        }
        if (has_confidence == 1) {
            r.f32s(pixels, map.confidence);
        }
        if (has_flags == 1) {
            for (std::uint64_t p = 0; p < pixels; ++p) {
                map.flags.push_back(r.u8());
            }
        }
        out.push_back(std::move(map));
    }
    if (!r.at_end()) {
        throw ProjectIOError("depth map file: trailing bytes");
    }
    return out;
}

// ---------------------------------------------------------------------------
// Point cloud: "APC1", u32 point count, a u8 flags byte (bit 0 has_normals,
// bit 1 has_colours, bit 2 has_confidence), count * 3 f64 positions and, for
// each set flag, count * 3 f32 normals, count * 3 u8 colours and count f32
// confidence.
//
// "APC2" is the same record with flag bits 3 has_classes, 4 has_selected and
// 5 has_source_camera; after the APC1 blocks it appends count u8 classes,
// count u8 selection flags (0/1) and count i32 camera ids, in that order. The
// encoder writes "APC1" whenever none of those three is present, so a cloud
// without the new attributes is byte-identical to what older versions wrote
// and older readers still open it; "APC2" is used only when needed. Both
// revisions are read.
// ---------------------------------------------------------------------------
std::vector<std::uint8_t> encode_point_cloud(const PointCloud& source) {
    // A store-backed cloud is read into memory first (the encoder holds the
    // whole encoded file anyway); large clouds are written with
    // write_point_cloud_file(), which streams.
    const PointCloud& cloud = source.full();
    const bool apc2 = !cloud.classes.empty() || !cloud.selected.empty() ||
                      !cloud.source_camera.empty();
    if (apc2) {
        alphashape::cloud::validate_attributes(cloud);
    }
    std::vector<std::uint8_t> out = with_magic(apc2 ? kPointCloudMagic2 : kPointCloudMagic);
    put_u32(out, static_cast<std::uint32_t>(cloud.points.size()));
    std::uint8_t flags = 0;
    if (!cloud.normals.empty()) flags |= kCloudHasNormals;
    if (!cloud.colours.empty()) flags |= kCloudHasColours;
    if (!cloud.confidence.empty()) flags |= kCloudHasConfidence;
    if (!cloud.classes.empty()) flags |= kCloudHasClasses;
    if (!cloud.selected.empty()) flags |= kCloudHasSelected;
    if (!cloud.source_camera.empty()) flags |= kCloudHasSourceCamera;
    out.push_back(flags);
    out.reserve(out.size() + cloud.points.size() * 24U + cloud.points.size() * 8U);
    for (const Eigen::Vector3d& p : cloud.points) {
        put_f64(out, p.x());
        put_f64(out, p.y());
        put_f64(out, p.z());
    }
    if (!cloud.normals.empty()) {
        for (const Eigen::Vector3f& n : cloud.normals) {
            put_f32(out, n.x());
            put_f32(out, n.y());
            put_f32(out, n.z());
        }
    }
    if (!cloud.colours.empty()) {
        out.insert(out.end(), cloud.colours.begin(), cloud.colours.end());
    }
    if (!cloud.confidence.empty()) {
        for (const float c : cloud.confidence) put_f32(out, c);
    }
    if (!cloud.classes.empty()) {
        out.insert(out.end(), cloud.classes.begin(), cloud.classes.end());
    }
    if (!cloud.selected.empty()) {
        for (const std::uint8_t s : cloud.selected) out.push_back(s != 0 ? 1U : 0U);
    }
    if (!cloud.source_camera.empty()) {
        for (const std::int32_t c : cloud.source_camera) put_i32(out, c);
    }
    return out;
}

PointCloud decode_point_cloud(const std::vector<std::uint8_t>& in) {
    const bool is_apc2 = magic_is(in, kPointCloudMagic2);
    if ((!is_apc2 && !magic_is(in, kPointCloudMagic)) || in.size() < 9) {
        throw ProjectIOError("point cloud file: bad header");
    }
    ByteReader r(in, 4, "point cloud file");
    const std::uint32_t count = r.count(1);  // at least the flags byte follows
    const std::uint8_t flags = r.u8();
    const std::uint8_t known = static_cast<std::uint8_t>(
        kCloudHasNormals | kCloudHasColours | kCloudHasConfidence | (is_apc2 ? kCloudApc2Bits : 0));
    if ((flags & ~known) != 0) {
        throw ProjectIOError("point cloud file: unknown flag bits");
    }
    PointCloud cloud;
    cloud.points.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        const double x = r.f64();
        const double y = r.f64();
        const double z = r.f64();
        cloud.points.emplace_back(x, y, z);
    }
    if ((flags & kCloudHasNormals) != 0) {
        std::vector<float> flat;
        r.f32s(static_cast<std::uint64_t>(count) * 3U, flat);
        cloud.normals.reserve(count);
        for (std::uint32_t i = 0; i < count; ++i) {
            cloud.normals.emplace_back(flat[i * 3U], flat[i * 3U + 1U], flat[i * 3U + 2U]);
        }
    }
    if ((flags & kCloudHasColours) != 0) {
        r.u8s(static_cast<std::uint64_t>(count) * 3U, cloud.colours);
    }
    if ((flags & kCloudHasConfidence) != 0) {
        r.f32s(count, cloud.confidence);
    }
    if ((flags & kCloudHasClasses) != 0) {
        r.u8s(count, cloud.classes);
    }
    if ((flags & kCloudHasSelected) != 0) {
        r.u8s(count, cloud.selected);
        for (std::uint8_t& s : cloud.selected) {
            s = s != 0 ? 1U : 0U;
        }
    }
    if ((flags & kCloudHasSourceCamera) != 0) {
        cloud.source_camera.reserve(count);
        for (std::uint32_t i = 0; i < count; ++i) {
            cloud.source_camera.push_back(r.i32());
        }
    }
    if (!r.at_end()) {
        throw ProjectIOError("point cloud file: trailing bytes");
    }
    return cloud;
}

// ---------------------------------------------------------------------------
// Mesh. Two revisions are understood:
//
//   "AMS1" (legacy, read-only): u32 vertex count, u32 face count, u8 flags
//     (bit 0 has_uvs, bit 1 has_colours, bit 2 has_confidence), vertex_count *
//     3 f64 positions, face_count * 3 i32 indices and, for each set flag,
//     vertex_count * 2 f32 uvs (one PER VERTEX), vertex_count * 3 u8 colours
//     and vertex_count f32 confidence.
//
//   "AMS2" (current): same header, the flag set adds bit 3 has_uv_faces, and
//     the uv block becomes a pool: a u32 uv count followed by uv_count * 2 f32
//     coordinates, plus a trailing face_count * 3 i32 uv_faces block when bit 3
//     is set. AMS1's per-vertex uvs cannot express seams, so its values are
//     read for framing and discarded.
// ---------------------------------------------------------------------------
constexpr std::uint8_t kMeshHasUvs = 1U << 0U;
constexpr std::uint8_t kMeshHasColours = 1U << 1U;
constexpr std::uint8_t kMeshHasConfidence = 1U << 2U;
constexpr std::uint8_t kMeshHasUvFaces = 1U << 3U;
// Bit 4: a trailing face_count * i32 block of texture page indices (multi-page
// atlases). Absent for a single-page layout, so those bytes do not change.
constexpr std::uint8_t kMeshHasUvPage = 1U << 4U;

std::vector<std::uint8_t> encode_mesh(const Mesh& mesh) {
    std::vector<std::uint8_t> out = with_magic(kMeshMagic2);
    put_u32(out, static_cast<std::uint32_t>(mesh.vertices.size()));
    put_u32(out, static_cast<std::uint32_t>(mesh.faces.size()));
    std::uint8_t flags = 0;
    if (!mesh.uvs.empty()) flags |= kMeshHasUvs;
    if (!mesh.colours.empty()) flags |= kMeshHasColours;
    if (!mesh.confidence.empty()) flags |= kMeshHasConfidence;
    if (!mesh.uv_faces.empty()) flags |= kMeshHasUvFaces;
    if (!mesh.uv_page.empty()) flags |= kMeshHasUvPage;
    out.push_back(flags);
    for (const Eigen::Vector3d& v : mesh.vertices) {
        put_f64(out, v.x());
        put_f64(out, v.y());
        put_f64(out, v.z());
    }
    for (const Eigen::Vector3i& f : mesh.faces) {
        put_i32(out, f.x());
        put_i32(out, f.y());
        put_i32(out, f.z());
    }
    if (!mesh.uvs.empty()) {
        // The pooled form: an explicit count, so the reader no longer has to
        // infer the pool size from the vertex count.
        put_u32(out, static_cast<std::uint32_t>(mesh.uvs.size()));
        for (const Eigen::Vector2f& uv : mesh.uvs) {
            put_f32(out, uv.x());
            put_f32(out, uv.y());
        }
    }
    if (!mesh.colours.empty()) {
        out.insert(out.end(), mesh.colours.begin(), mesh.colours.end());
    }
    if (!mesh.confidence.empty()) {
        for (const float c : mesh.confidence) put_f32(out, c);
    }
    if (!mesh.uv_faces.empty()) {
        for (const Eigen::Vector3i& uv : mesh.uv_faces) {
            put_i32(out, uv.x());
            put_i32(out, uv.y());
            put_i32(out, uv.z());
        }
    }
    if (!mesh.uv_page.empty()) {
        for (const std::int32_t page : mesh.uv_page) put_i32(out, page);
    }
    return out;
}

Mesh decode_mesh(const std::vector<std::uint8_t>& in) {
    if (in.size() < 4) {
        throw ProjectIOError("mesh file: bad header");
    }
    const bool legacy = std::memcmp(in.data(), kMeshMagic, 4) == 0;
    const bool modern = std::memcmp(in.data(), kMeshMagic2, 4) == 0;
    if (!legacy && !modern) {
        throw ProjectIOError("mesh file: bad header");
    }
    if (in.size() < 13) {
        throw ProjectIOError("mesh file: bad header");
    }
    ByteReader r(in, 4, "mesh file");
    const std::uint32_t vertex_count = r.count(8);  // each vertex is 3 f64
    const std::uint32_t face_count = r.count(12);   // each face is 3 i32
    const std::uint8_t flags = r.u8();
    // AMS2 adds the uv-face flag; AMS1 must not carry it.
    const std::uint8_t allowed =
        modern ? static_cast<std::uint8_t>(kMeshHasUvs | kMeshHasColours |
                                           kMeshHasConfidence | kMeshHasUvFaces |
                                           kMeshHasUvPage)
               : static_cast<std::uint8_t>(kMeshHasUvs | kMeshHasColours |
                                           kMeshHasConfidence);
    if ((flags & ~allowed) != 0) {
        throw ProjectIOError("mesh file: unknown flag bits");
    }
    Mesh mesh;
    std::vector<double> coords;
    r.f64s(static_cast<std::uint64_t>(vertex_count) * 3U, coords);
    mesh.vertices.reserve(vertex_count);
    for (std::uint32_t i = 0; i < vertex_count; ++i) {
        mesh.vertices.emplace_back(coords[i * 3U], coords[i * 3U + 1U],
                                   coords[i * 3U + 2U]);
    }
    mesh.faces.reserve(face_count);
    for (std::uint32_t i = 0; i < face_count; ++i) {
        const std::int32_t a = r.i32();
        const std::int32_t b = r.i32();
        const std::int32_t c = r.i32();
        mesh.faces.emplace_back(a, b, c);
    }
    if ((flags & kMeshHasUvs) != 0) {
        if (modern) {
            const std::uint32_t uv_count = r.count(8);  // each uv is 2 f32
            std::vector<float> flat;
            r.f32s(static_cast<std::uint64_t>(uv_count) * 2U, flat);
            mesh.uvs.reserve(uv_count);
            for (std::uint32_t i = 0; i < uv_count; ++i) {
                mesh.uvs.emplace_back(flat[i * 2U], flat[i * 2U + 1U]);
            }
        } else {
            std::vector<float> flat;
            r.f32s(static_cast<std::uint64_t>(vertex_count) * 2U, flat);
        }
    }
    if ((flags & kMeshHasColours) != 0) {
        r.u8s(static_cast<std::uint64_t>(vertex_count) * 3U, mesh.colours);
    }
    if ((flags & kMeshHasConfidence) != 0) {
        r.f32s(vertex_count, mesh.confidence);
    }
    if (modern && (flags & kMeshHasUvFaces) != 0) {
        mesh.uv_faces.reserve(face_count);
        for (std::uint32_t i = 0; i < face_count; ++i) {
            const std::int32_t a = r.i32();
            const std::int32_t b = r.i32();
            const std::int32_t c = r.i32();
            mesh.uv_faces.emplace_back(a, b, c);
        }
    }
    if (modern && (flags & kMeshHasUvPage) != 0) {
        mesh.uv_page.reserve(face_count);
        for (std::uint32_t i = 0; i < face_count; ++i) {
            mesh.uv_page.push_back(r.i32());
        }
    }
    if (!r.at_end()) {
        throw ProjectIOError("mesh file: trailing bytes");
    }
    return mesh;
}

// ---------------------------------------------------------------------------
// Streaming forms of the dense products.
//
// The vector encoders above build the whole entry in memory. A save that wants
// to stream a large product to disk instead needs the same bytes written
// straight to a file, and the size up front so it can decide whether streaming
// is worth it. The size estimators mirror the encoders' layout exactly; the
// writers emit the same bytes the encoders return, so a streamed entry and an
// in-memory entry are byte-identical for the same product.
// ---------------------------------------------------------------------------
namespace {

/// A small buffered writer over a file, so the streaming encoders below never
/// build the whole entry as one vector. The buffer is flushed on every full
/// block and by close(); a short write throws.
class FileSink {
public:
    explicit FileSink(const std::string& path)
        : out_(platform::path_from_utf8(path), std::ios::binary | std::ios::trunc),
          path_(path) {
        if (!out_) {
            throw ProjectIOError("cannot write '" + path + "'");
        }
        buffer_.reserve(kBlock);
    }
    ~FileSink() = default;
    FileSink(const FileSink&) = delete;
    FileSink& operator=(const FileSink&) = delete;

    void put(const void* data, std::size_t size) {
        const auto* p = static_cast<const std::uint8_t*>(data);
        while (size > 0) {
            const std::size_t room = kBlock - buffer_.size();
            const std::size_t take = std::min(room, size);
            buffer_.insert(buffer_.end(), p, p + take);
            p += take;
            size -= take;
            if (buffer_.size() == kBlock) {
                flush();
            }
        }
    }
    void put_u8(std::uint8_t v) { put(&v, 1); }
    void put_u32(std::uint32_t v) {
        std::uint8_t b[4];
        for (unsigned i = 0; i < 4; ++i) {
            b[i] = static_cast<std::uint8_t>((v >> (8U * i)) & 0xFFU);
        }
        put(b, 4);
    }
    void put_i32(std::int32_t v) { put_u32(static_cast<std::uint32_t>(v)); }
    void put_u64(std::uint64_t v) {
        std::uint8_t b[8];
        for (unsigned i = 0; i < 8; ++i) {
            b[i] = static_cast<std::uint8_t>((v >> (8U * i)) & 0xFFU);
        }
        put(b, 8);
    }
    void put_f32(float f) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &f, sizeof bits);
        put_u32(bits);
    }
    void put_f64(double d) {
        std::uint64_t bits = 0;
        std::memcpy(&bits, &d, sizeof bits);
        put_u64(bits);
    }
    void flush() {
        if (!buffer_.empty()) {
            out_.write(reinterpret_cast<const char*>(buffer_.data()),
                       static_cast<std::streamsize>(buffer_.size()));
            if (!out_) {
                throw ProjectIOError("short write to '" + path_ + "'");
            }
            buffer_.clear();
        }
    }
    void close() {
        flush();
        out_.flush();
        if (!out_) {
            throw ProjectIOError("short write to '" + path_ + "'");
        }
    }

private:
    static constexpr std::size_t kBlock = std::size_t(1) << 20;  // 1 MiB
    std::ofstream out_;
    std::string path_;
    std::vector<std::uint8_t> buffer_;
};

/// Read a whole file written by one of the streaming encoders. The decoder
/// needs the bytes contiguous, so this is the one place a streamed product is
/// materialised again; it is the load side, where the decoded product is built
/// from it anyway.
std::vector<std::uint8_t> read_streamed_file(const std::string& path) {
    std::ifstream in(platform::path_from_utf8(path), std::ios::binary);
    if (!in) {
        throw ProjectIOError("cannot read '" + path + "'");
    }
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(in), {});
}

}  // namespace

std::uint64_t encoded_depth_maps_size(const std::vector<DepthMap>& maps) {
    std::uint64_t size = 4U + 4U;  // magic + count
    for (const DepthMap& map : maps) {
        size += 28U;  // fingerprint, camera, width, height, downscale, 4 flags
        const std::uint64_t pixels = static_cast<std::uint64_t>(map.depths.size());
        size += pixels * 4U;
        if (!map.normals.empty()) {
            size += pixels * 3U * 4U;
        }
        if (!map.confidence.empty()) {
            size += pixels * 4U;
        }
        if (!map.flags.empty()) {
            size += pixels;
        }
    }
    return size;
}

void write_depth_maps_file(const std::vector<DepthMap>& maps, const std::string& path) {
    FileSink out(path);
    out.put(kDepthMapsMagic3, 4);
    out.put_u32(static_cast<std::uint32_t>(maps.size()));
    for (const DepthMap& map : maps) {
        const bool has_normals = !map.normals.empty();
        const bool has_confidence = !map.confidence.empty();
        const bool has_flags = !map.flags.empty();
        out.put_u64(map.alignment_fingerprint);
        out.put_i32(map.camera_id);
        out.put_i32(map.width);
        out.put_i32(map.height);
        out.put_i32(map.downscale);
        out.put_u8(has_normals ? 1U : 0U);
        out.put_u8(has_confidence ? 1U : 0U);
        out.put_u8(static_cast<std::uint8_t>(map.filter_mode < 0 ? 255 : map.filter_mode));
        out.put_u8(has_flags ? 1U : 0U);
        for (const float d : map.depths) out.put_f32(d);
        if (has_normals) {
            for (const float n : map.normals) out.put_f32(n);
        }
        if (has_confidence) {
            for (const float c : map.confidence) out.put_f32(c);
        }
        if (has_flags) {
            out.put(map.flags.data(), map.flags.size());
        }
    }
    out.close();
}

std::uint64_t encoded_point_cloud_size(const PointCloud& cloud) {
    std::uint64_t size = 4U + 4U + 1U;  // magic + count + flags
    const std::uint64_t count = cloud.size();
    size += count * 24U;  // 3 f64 positions
    if (cloud.has_normals()) size += count * 3U * 4U;
    if (cloud.has_colours()) size += count * 3U;
    if (cloud.has_confidence()) size += count * 4U;
    if (cloud.has_classes()) size += count;
    if (cloud.has_selected()) size += count;
    if (cloud.has_source_camera()) size += count * 4U;
    return size;
}

namespace {

/// write_point_cloud_file() for a store-backed cloud: the same bytes, produced
/// one attribute block at a time with one pass over the store per block, so
/// the cloud is never resident.
void write_point_cloud_store_file(const PointCloud& cloud, const std::string& path) {
    const PointCloudStore& store = *cloud.store;
    if (store.size() > 0xFFFFFFFFULL) {
        throw ProjectIOError("point cloud file: more than 2^32-1 points cannot be saved");
    }
    const bool apc2 = cloud.has_classes() || cloud.has_selected() || cloud.has_source_camera();
    FileSink out(path);
    out.put(apc2 ? kPointCloudMagic2 : kPointCloudMagic, 4);
    out.put_u32(static_cast<std::uint32_t>(store.size()));
    std::uint8_t flags = 0;
    if (cloud.has_normals()) flags |= kCloudHasNormals;
    if (cloud.has_colours()) flags |= kCloudHasColours;
    if (cloud.has_confidence()) flags |= kCloudHasConfidence;
    if (cloud.has_classes()) flags |= kCloudHasClasses;
    if (cloud.has_selected()) flags |= kCloudHasSelected;
    if (cloud.has_source_camera()) flags |= kCloudHasSourceCamera;
    out.put_u8(flags);
    constexpr std::size_t kChunk = 1U << 16U;
    store.foreach_chunk(kChunk, [&out](const PointCloud& part, std::uint64_t) {
        for (const Eigen::Vector3d& p : part.points) {
            out.put_f64(p.x());
            out.put_f64(p.y());
            out.put_f64(p.z());
        }
    });
    if (cloud.has_normals()) {
        store.foreach_chunk(kChunk, [&out](const PointCloud& part, std::uint64_t) {
            for (const Eigen::Vector3f& n : part.normals) {
                out.put_f32(n.x());
                out.put_f32(n.y());
                out.put_f32(n.z());
            }
        });
    }
    if (cloud.has_colours()) {
        store.foreach_chunk(kChunk, [&out](const PointCloud& part, std::uint64_t) {
            out.put(part.colours.data(), part.colours.size());
        });
    }
    if (cloud.has_confidence()) {
        store.foreach_chunk(kChunk, [&out](const PointCloud& part, std::uint64_t) {
            for (const float c : part.confidence) out.put_f32(c);
        });
    }
    if (cloud.has_classes()) {
        store.foreach_chunk(kChunk, [&out](const PointCloud& part, std::uint64_t) {
            out.put(part.classes.data(), part.classes.size());
        });
    }
    if (cloud.has_selected()) {
        store.foreach_chunk(kChunk, [&out](const PointCloud& part, std::uint64_t) {
            for (const std::uint8_t s : part.selected) out.put_u8(s != 0 ? 1U : 0U);
        });
    }
    if (cloud.has_source_camera()) {
        store.foreach_chunk(kChunk, [&out](const PointCloud& part, std::uint64_t) {
            for (const std::int32_t c : part.source_camera) out.put_i32(c);
        });
    }
    out.close();
}

}  // namespace

void write_point_cloud_file(const PointCloud& cloud, const std::string& path) {
    if (cloud.store_backed()) {
        write_point_cloud_store_file(cloud, path);
        return;
    }
    const bool apc2 = !cloud.classes.empty() || !cloud.selected.empty() ||
                      !cloud.source_camera.empty();
    if (apc2) {
        alphashape::cloud::validate_attributes(cloud);
    }
    FileSink out(path);
    out.put(apc2 ? kPointCloudMagic2 : kPointCloudMagic, 4);
    out.put_u32(static_cast<std::uint32_t>(cloud.points.size()));
    std::uint8_t flags = 0;
    if (!cloud.normals.empty()) flags |= kCloudHasNormals;
    if (!cloud.colours.empty()) flags |= kCloudHasColours;
    if (!cloud.confidence.empty()) flags |= kCloudHasConfidence;
    if (!cloud.classes.empty()) flags |= kCloudHasClasses;
    if (!cloud.selected.empty()) flags |= kCloudHasSelected;
    if (!cloud.source_camera.empty()) flags |= kCloudHasSourceCamera;
    out.put_u8(flags);
    for (const Eigen::Vector3d& p : cloud.points) {
        out.put_f64(p.x());
        out.put_f64(p.y());
        out.put_f64(p.z());
    }
    if (!cloud.normals.empty()) {
        for (const Eigen::Vector3f& n : cloud.normals) {
            out.put_f32(n.x());
            out.put_f32(n.y());
            out.put_f32(n.z());
        }
    }
    if (!cloud.colours.empty()) {
        out.put(cloud.colours.data(), cloud.colours.size());
    }
    if (!cloud.confidence.empty()) {
        for (const float c : cloud.confidence) out.put_f32(c);
    }
    if (!cloud.classes.empty()) {
        out.put(cloud.classes.data(), cloud.classes.size());
    }
    if (!cloud.selected.empty()) {
        for (const std::uint8_t s : cloud.selected) out.put_u8(s != 0 ? 1U : 0U);
    }
    if (!cloud.source_camera.empty()) {
        for (const std::int32_t c : cloud.source_camera) out.put_i32(c);
    }
    out.close();
}

std::uint64_t encoded_mesh_size(const Mesh& mesh) {
    std::uint64_t size = 4U + 4U + 4U + 1U;  // magic + vertex count + face count + flags
    const std::uint64_t vertices = mesh.vertices.size();
    const std::uint64_t faces = mesh.faces.size();
    size += vertices * 24U;  // 3 f64 positions
    size += faces * 12U;     // 3 i32 indices
    if (!mesh.uvs.empty()) size += 4U + static_cast<std::uint64_t>(mesh.uvs.size()) * 8U;
    if (!mesh.colours.empty()) size += vertices * 3U;
    if (!mesh.confidence.empty()) size += vertices * 4U;
    if (!mesh.uv_faces.empty()) size += static_cast<std::uint64_t>(mesh.uv_faces.size()) * 12U;
    if (!mesh.uv_page.empty()) size += static_cast<std::uint64_t>(mesh.uv_page.size()) * 4U;
    return size;
}

void write_mesh_file(const Mesh& mesh, const std::string& path) {
    FileSink out(path);
    out.put(kMeshMagic2, 4);
    out.put_u32(static_cast<std::uint32_t>(mesh.vertices.size()));
    out.put_u32(static_cast<std::uint32_t>(mesh.faces.size()));
    std::uint8_t flags = 0;
    if (!mesh.uvs.empty()) flags |= kMeshHasUvs;
    if (!mesh.colours.empty()) flags |= kMeshHasColours;
    if (!mesh.confidence.empty()) flags |= kMeshHasConfidence;
    if (!mesh.uv_faces.empty()) flags |= kMeshHasUvFaces;
    if (!mesh.uv_page.empty()) flags |= kMeshHasUvPage;
    out.put_u8(flags);
    for (const Eigen::Vector3d& v : mesh.vertices) {
        out.put_f64(v.x());
        out.put_f64(v.y());
        out.put_f64(v.z());
    }
    for (const Eigen::Vector3i& f : mesh.faces) {
        out.put_i32(f.x());
        out.put_i32(f.y());
        out.put_i32(f.z());
    }
    if (!mesh.uvs.empty()) {
        out.put_u32(static_cast<std::uint32_t>(mesh.uvs.size()));
        for (const Eigen::Vector2f& uv : mesh.uvs) {
            out.put_f32(uv.x());
            out.put_f32(uv.y());
        }
    }
    if (!mesh.colours.empty()) {
        out.put(mesh.colours.data(), mesh.colours.size());
    }
    if (!mesh.confidence.empty()) {
        for (const float c : mesh.confidence) out.put_f32(c);
    }
    if (!mesh.uv_faces.empty()) {
        for (const Eigen::Vector3i& uv : mesh.uv_faces) {
            out.put_i32(uv.x());
            out.put_i32(uv.y());
            out.put_i32(uv.z());
        }
    }
    if (!mesh.uv_page.empty()) {
        for (const std::int32_t page : mesh.uv_page) out.put_i32(page);
    }
    out.close();
}

std::vector<DepthMap> decode_depth_maps_file(const std::string& path) {
    return decode_depth_maps(read_streamed_file(path));
}

PointCloud decode_point_cloud_file(const std::string& path) {
    return decode_point_cloud(read_streamed_file(path));
}

PointCloud decode_point_cloud_file_streaming(const std::string& path,
                                             std::uint64_t stream_threshold,
                                             const std::string& project_path) {
    std::error_code size_error;
    const std::uintmax_t file_size =
        std::filesystem::file_size(platform::path_from_utf8(path), size_error);
    if (size_error || stream_threshold == 0 || file_size < stream_threshold) {
        return decode_point_cloud_file(path);
    }
    std::ifstream head_in(platform::path_from_utf8(path), std::ios::binary);
    std::uint8_t head[9];
    head_in.read(reinterpret_cast<char*>(head), sizeof head);
    if (!head_in || (std::memcmp(head, kPointCloudMagic2, 4) != 0 &&
                     std::memcmp(head, kPointCloudMagic, 4) != 0)) {
        throw ProjectIOError("point cloud file: bad header");
    }
    const bool is_apc2 = std::memcmp(head, kPointCloudMagic2, 4) == 0;
    const std::uint64_t count = static_cast<std::uint64_t>(head[4]) |
                                (static_cast<std::uint64_t>(head[5]) << 8U) |
                                (static_cast<std::uint64_t>(head[6]) << 16U) |
                                (static_cast<std::uint64_t>(head[7]) << 24U);
    const std::uint8_t flags = head[8];
    const std::uint8_t known = static_cast<std::uint8_t>(
        kCloudHasNormals | kCloudHasColours | kCloudHasConfidence | (is_apc2 ? kCloudApc2Bits : 0));
    if ((flags & ~known) != 0) {
        throw ProjectIOError("point cloud file: unknown flag bits");
    }
    // Column layout: positions, normals, colours, confidence, classes, selected,
    // source camera; each block follows the previous one.
    struct Column {
        std::uint8_t flag = 0;
        std::uint32_t attribute = 0;
        std::uint64_t width = 0;  // bytes per point
        std::uint64_t offset = 0;
    };
    std::vector<Column> columns = {
        {0, 0, 24, 0},
        {kCloudHasNormals, cloud_attr::kNormals, 12, 0},
        {kCloudHasColours, cloud_attr::kColours, 3, 0},
        {kCloudHasConfidence, cloud_attr::kConfidence, 4, 0},
        {kCloudHasClasses, cloud_attr::kClasses, 1, 0},
        {kCloudHasSelected, cloud_attr::kSelected, 1, 0},
        {kCloudHasSourceCamera, cloud_attr::kSourceCamera, 4, 0},
    };
    std::uint64_t cursor = 9;
    std::uint32_t attributes = 0;
    std::vector<Column> present;
    for (Column& c : columns) {
        if (c.flag != 0 && (flags & c.flag) == 0) {
            continue;
        }
        c.offset = cursor;
        cursor += count * c.width;
        attributes |= c.attribute;
        present.push_back(c);
    }
    if (cursor != file_size) {
        throw ProjectIOError(cursor > file_size ? "point cloud file: truncated"
                                                : "point cloud file: trailing bytes");
    }

    auto scratch = std::make_shared<ScratchDir>(project_path, "cloud-load");
    PointCloudStore::Options store_options;
    store_options.attributes = attributes;
    store_options.order = PointCloudStore::Order::Insertion;
    std::shared_ptr<PointCloudStore> store =
        PointCloudStore::create(scratch->file("cloud"), 0, store_options);
    std::vector<std::ifstream> streams;
    streams.reserve(present.size());
    for (const Column& c : present) {
        streams.emplace_back(platform::path_from_utf8(path), std::ios::binary);
        streams.back().seekg(static_cast<std::streamoff>(c.offset));
        if (!streams.back()) {
            throw ProjectIOError("point cloud file: cannot read '" + path + "'");
        }
    }
    constexpr std::uint64_t kChunk = 1U << 16U;
    std::vector<std::uint8_t> raw;
    for (std::uint64_t first = 0; first < count; first += kChunk) {
        const std::size_t n = static_cast<std::size_t>(std::min<std::uint64_t>(kChunk, count - first));
        PointCloud part;
        for (std::size_t k = 0; k < present.size(); ++k) {
            const Column& c = present[k];
            raw.resize(n * static_cast<std::size_t>(c.width));
            streams[k].read(reinterpret_cast<char*>(raw.data()),
                            static_cast<std::streamsize>(raw.size()));
            if (!streams[k]) {
                throw ProjectIOError("point cloud file: truncated");
            }
            ByteReader r(raw, 0, "point cloud file");
            switch (c.attribute) {
                case 0:
                    for (std::size_t i = 0; i < n; ++i) {
                        const double x = r.f64();
                        const double y = r.f64();
                        const double z = r.f64();
                        part.points.emplace_back(x, y, z);
                    }
                    break;
                case cloud_attr::kNormals:
                    for (std::size_t i = 0; i < n; ++i) {
                        const float x = r.f32();
                        const float y = r.f32();
                        const float z = r.f32();
                        part.normals.emplace_back(x, y, z);
                    }
                    break;
                case cloud_attr::kColours:
                    part.colours = raw;
                    break;
                case cloud_attr::kConfidence:
                    for (std::size_t i = 0; i < n; ++i) part.confidence.push_back(r.f32());
                    break;
                case cloud_attr::kClasses:
                    part.classes = raw;
                    break;
                case cloud_attr::kSelected:
                    part.selected = raw;
                    for (std::uint8_t& v : part.selected) v = v != 0 ? 1U : 0U;
                    break;
                case cloud_attr::kSourceCamera:
                    for (std::size_t i = 0; i < n; ++i) part.source_camera.push_back(r.i32());
                    break;
                default:
                    break;
            }
        }
        store->append(part);
    }
    store->finalize();
    return make_store_backed_cloud(std::move(store), std::move(scratch));
}

Mesh decode_mesh_file(const std::string& path) {
    return decode_mesh(read_streamed_file(path));
}

// ---------------------------------------------------------------------------
// DEM and orthomosaic.
//
// The rasters are GeoTIFF byte streams. GeoTIFF is a file-based codec, so the
// encoder writes to a uniquely named scratch file and reads it back; the
// decoder does the reverse. The name embeds the pid and a per-process counter,
// so two engine processes (ctest -jN) never collide, and the guard removes the
// file on every exit path including an exception from the codec.
//
// The seamline camera labels are a separate sidecar, "AOL1": u32 count, i32
// width, i32 height, then count * i32 labels (row-major, -1 = uncovered).
// ---------------------------------------------------------------------------
namespace {

std::vector<std::uint8_t> read_whole_file(const std::string& path) {
    std::ifstream in(platform::path_from_utf8(path), std::ios::binary);
    if (!in) {
        throw ProjectIOError("cannot read the GeoTIFF scratch file '" + path + "'");
    }
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(in), {});
}

void write_whole_file(const std::string& path, const std::vector<std::uint8_t>& bytes) {
    std::ofstream out(platform::path_from_utf8(path), std::ios::binary | std::ios::trunc);
    if (!out) {
        throw ProjectIOError("cannot write the GeoTIFF scratch file '" + path + "'");
    }
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    if (!out) {
        throw ProjectIOError("short write to the GeoTIFF scratch file '" + path + "'");
    }
}

/// A raster grid must describe a real, north-up, square-cornered grid: positive
/// dimensions, positive cell size, finite origin. Checked by the writer and by
/// the reader after decoding, so a malformed grid never reaches a chunk.
void validate_raster_grid(const RasterGrid& grid, const char* what) {
    if (grid.width <= 0 || grid.height <= 0) {
        throw ProjectIOError(std::string(what) + ": grid has non-positive dimensions");
    }
    if (!(grid.pixel_size_x > 0.0) || !(grid.pixel_size_y > 0.0) ||
        !std::isfinite(grid.pixel_size_x) || !std::isfinite(grid.pixel_size_y)) {
        throw ProjectIOError(std::string(what) +
                             ": grid has a non-positive or non-finite cell size");
    }
    if (!std::isfinite(grid.origin_x) || !std::isfinite(grid.origin_y)) {
        throw ProjectIOError(std::string(what) + ": grid has a non-finite origin");
    }
}

}  // namespace

ScopedScratchFile::ScopedScratchFile(const char* tag, const std::string& scratch_dir) {
    static std::atomic<unsigned> counter{0};
    std::error_code ec;
    std::filesystem::path dir;
    if (!scratch_dir.empty()) {
        dir = platform::path_from_utf8(scratch_dir);
        std::filesystem::create_directories(dir, ec);
        if (ec) {
            // The project cache is unavailable; the platform temp dir is a
            // safe fallback and the codec result is identical.
            ec.clear();
            dir.clear();
        }
    }
    if (dir.empty()) {
        dir = std::filesystem::temp_directory_path(ec);
    }
    if (ec) {
        throw ProjectIOError("no temporary directory for a GeoTIFF scratch file");
    }
    const std::string name =
        std::string("alphashape_") + tag + "_" +
        std::to_string(platform::process_id()) + "_" +
        std::to_string(counter.fetch_add(1)) + ".tif";
    path_ = platform::path_to_utf8(dir / name);
}

ScopedScratchFile::~ScopedScratchFile() {
    std::error_code ec;
    std::filesystem::remove(path_, ec);
}

std::vector<std::uint8_t> encode_elevation(const Elevation& elevation,
                                           const std::string& scratch_dir) {
    ScopedScratchFile scratch("dem", scratch_dir);
    write_elevation_geotiff(elevation, scratch.path());
    return read_whole_file(scratch.path());
}

void write_elevation_geotiff(const Elevation& elevation, const std::string& path) {
    GeoTiffOptions options;
    options.epsg = elevation.epsg();
#if defined(ALPHASHAPE_USE_PROJ)
    try {
        options.crs.emplace(static_cast<crs::CoordinateSystem>(elevation.crs));
    } catch (const ValueError& error) {
        throw ValueError("elevation sidecar: the stored CRS could not be read (" +
                         std::string(error.what()) + ")");
    }
#endif
    options.tiled = true;
    options.tile_size = 256;
    options.deflate = true;
    options.nodata = static_cast<double>(elevation.nodata);
    if (elevation.store != nullptr) {
        // Store-backed: stream the tiles into the GeoTIFF instead of
        // materialising the whole grid. The window reader pulls one row at a
        // time from the store, so the writer holds one tile plus a row.
        const RasterGrid grid = elevation.raster.grid;
        const float nodata = elevation.nodata;
        const TiledRasterStore<float>* store = elevation.store.get();
        write_geotiff_float_streaming(
            path, grid,
            [store, nodata](int x0, int y0, int w, int h, float* out) {
                store->read_window(x0, y0, w, h, nodata, out);
            },
            options);
        return;
    }
    write_geotiff(path, elevation.raster, options);
}

Elevation decode_elevation(const std::vector<std::uint8_t>& bytes,
                           const std::string& scratch_dir) {
    ScopedScratchFile scratch("dem_read", scratch_dir);
    write_whole_file(scratch.path(), bytes);
    return decode_elevation_file(scratch.path());
}

Elevation decode_elevation_file(const std::string& path) {
    const GeoTiffInfo info = read_geotiff_info(path);
    if (!info.is_float || info.channels != 1) {
        throw ProjectIOError("elevation GeoTIFF is not a single-band float raster");
    }
    Elevation elevation;
    elevation.raster = read_geotiff_float(path);
#if defined(ALPHASHAPE_USE_PROJ)
    // Keep the full CRS the file records, not just the code the legacy
    // accessor exposes: a custom WKT would otherwise be lost on the round trip.
    if (info.crs.has_value()) {
        elevation.crs = CRS(*info.crs);
    } else {
        elevation.set_epsg(info.epsg);
    }
#else
    elevation.set_epsg(info.epsg);
#endif
    elevation.nodata = info.nodata.has_value() ? static_cast<float>(*info.nodata) : -32767.0F;
    return elevation;
}

namespace {

/// Gathers the windows a GeoTIFF reader delivers (a TIFF tile is usually
/// smaller than a store tile, and a stripped file delivers bands of rows) into
/// bands of whole store-tile rows, and writes each band to the store once. A
/// store write is a read-modify-write per touched tile, so handing the store
/// the small windows directly encodes every store tile once per window that
/// overlaps it. The rows must arrive in non-decreasing band order, which every
/// reader does. Every cell of the grid is delivered by the reader, so the
/// stored tiles are identical to the ones the per-window path produced.
template <typename T>
class BandedStoreWriter {
public:
    BandedStoreWriter(TiledRasterStore<T>& store, int width, int height, int channels,
                      int tile_size)
        : store_(store),
          width_(width),
          height_(height),
          channels_(static_cast<std::size_t>(channels)),
          tile_size_(tile_size) {}

    void operator()(int x0, int y0, int w, int h, const T* data) {
        const std::size_t window_stride = static_cast<std::size_t>(w) * channels_;
        int row = 0;
        while (row < h) {
            const int y = y0 + row;
            const int band = y / tile_size_;
            if (band != band_) {
                flush();
                begin(band);
            }
            const int band_end = std::min(height_, (band + 1) * tile_size_);
            const int rows = std::min(h - row, band_end - y);
            for (int r = 0; r < rows; ++r) {
                const T* src = data + static_cast<std::size_t>(row + r) * window_stride;
                T* dst = buffer_.data() +
                         (static_cast<std::size_t>(y - band_y0_ + r) *
                              static_cast<std::size_t>(width_) +
                          static_cast<std::size_t>(x0)) *
                             channels_;
                std::copy(src, src + window_stride, dst);
            }
            row += rows;
        }
    }

    /// Write the band in progress. Call once after the reader returns.
    void flush() {
        if (band_ < 0) {
            return;
        }
        store_.write_window(0, band_y0_, width_, band_rows_, buffer_.data());
        band_ = -1;
    }

private:
    void begin(int band) {
        band_ = band;
        band_y0_ = band * tile_size_;
        band_rows_ = std::min(height_, band_y0_ + tile_size_) - band_y0_;
        buffer_.assign(static_cast<std::size_t>(band_rows_) * static_cast<std::size_t>(width_) *
                           channels_,
                       T{});
    }

    TiledRasterStore<T>& store_;
    int width_;
    int height_;
    std::size_t channels_;
    int tile_size_;
    int band_ = -1;
    int band_y0_ = 0;
    int band_rows_ = 0;
    std::vector<T> buffer_;
};

}  // namespace

Elevation decode_elevation_file_streaming(const std::string& path,
                                          std::uint64_t stream_threshold,
                                          const std::string& project_path) {
    const GeoTiffInfo info = read_geotiff_info(path);
    if (!info.is_float || info.channels != 1) {
        throw ProjectIOError("elevation GeoTIFF is not a single-band float raster");
    }
    const std::uint64_t payload = static_cast<std::uint64_t>(info.grid.width) *
                                  static_cast<std::uint64_t>(info.grid.height) * sizeof(float);
    if (stream_threshold == 0 || payload < stream_threshold) {
        return decode_elevation_file(path);
    }
    // Large DEM: stream the tiles into a store instead of building the whole
    // grid. The store lives in a ScratchDir owned by the returned Elevation.
    auto scratch = std::make_shared<ScratchDir>(project_path, "dem-load");
    TiledRasterOptions<float> store_options;
    store_options.tile_size = 512;
    store_options.channels = 1;
    store_options.grid = info.grid;
    store_options.root = scratch->file("dem");
    store_options.source = "loaded DEM";
    TiledRasterStore<float> store = TiledRasterStore<float>::create(store_options);
    BandedStoreWriter<float> banded(store, info.grid.width, info.grid.height, 1,
                                    store_options.tile_size);
    read_geotiff_float_streaming(
        path, [&banded](int x0, int y0, int w, int h, const float* data) {
            banded(x0, y0, w, h, data);
        });
    banded.flush();
    Elevation elevation;
    elevation.raster.grid = info.grid;
    elevation.raster.channels = 1;
    elevation.store = std::make_shared<TiledRasterStore<float>>(std::move(store));
    elevation.store_scratch = scratch;
#if defined(ALPHASHAPE_USE_PROJ)
    if (info.crs.has_value()) {
        elevation.crs = CRS(*info.crs);
    } else {
        elevation.set_epsg(info.epsg);
    }
#else
    elevation.set_epsg(info.epsg);
#endif
    elevation.nodata = info.nodata.has_value() ? static_cast<float>(*info.nodata) : -32767.0F;
    return elevation;
}

std::vector<std::uint8_t> encode_orthomosaic(const Orthomosaic& ortho,
                                             const std::string& scratch_dir) {
    ScopedScratchFile scratch("ortho", scratch_dir);
    write_orthomosaic_geotiff(ortho, scratch.path());
    return read_whole_file(scratch.path());
}

void write_orthomosaic_geotiff(const Orthomosaic& ortho, const std::string& path) {
    GeoTiffOptions options;
    options.epsg = ortho.epsg();
#if defined(ALPHASHAPE_USE_PROJ)
    try {
        options.crs.emplace(static_cast<crs::CoordinateSystem>(ortho.crs));
    } catch (const ValueError& error) {
        throw ValueError("orthomosaic sidecar: the stored CRS could not be read (" +
                         std::string(error.what()) + ")");
    }
#endif
    options.tiled = true;
    options.tile_size = 256;
    options.deflate = true;
    if (ortho.store != nullptr) {
        // Store-backed: stream the tiles into the GeoTIFF; the writer holds one
        // tile at a time, never the whole grid.
        const TiledRasterStore<std::uint8_t>* store = ortho.store.get();
        write_geotiff_u8_streaming(
            path, ortho.raster.grid, 4,
            [store](int x0, int y0, int w, int h, std::uint8_t* out) {
                store->read_window(x0, y0, w, h, std::uint8_t{0}, out);
            },
            options);
        return;
    }
    write_geotiff(path, ortho.raster, options);
}

Orthomosaic decode_orthomosaic(const std::vector<std::uint8_t>& bytes,
                               const std::string& scratch_dir) {
    ScopedScratchFile scratch("ortho_read", scratch_dir);
    write_whole_file(scratch.path(), bytes);
    return decode_orthomosaic_file(scratch.path());
}

Orthomosaic decode_orthomosaic_file(const std::string& path) {
    const GeoTiffInfo info = read_geotiff_info(path);
    if (info.is_float || info.channels != 4) {
        throw ProjectIOError("orthomosaic GeoTIFF is not an 8-bit RGBA raster");
    }
    Orthomosaic ortho;
    ortho.raster = read_geotiff_u8(path);
#if defined(ALPHASHAPE_USE_PROJ)
    if (info.crs.has_value()) {
        ortho.crs = CRS(*info.crs);
    } else {
        ortho.set_epsg(info.epsg);
    }
#else
    ortho.set_epsg(info.epsg);
#endif
    return ortho;
}

Orthomosaic decode_orthomosaic_file_streaming(const std::string& path,
                                              std::uint64_t stream_threshold,
                                              const std::string& project_path) {
    const GeoTiffInfo info = read_geotiff_info(path);
    if (info.is_float || info.channels != 4) {
        throw ProjectIOError("orthomosaic GeoTIFF is not an 8-bit RGBA raster");
    }
    const std::uint64_t payload = static_cast<std::uint64_t>(info.grid.width) *
                                  static_cast<std::uint64_t>(info.grid.height) * 4U;
    if (stream_threshold == 0 || payload < stream_threshold) {
        return decode_orthomosaic_file(path);
    }
    // Large orthomosaic: stream the tiles into a store instead of building the
    // whole grid. The store lives in a ScratchDir owned by the returned
    // Orthomosaic, with the same tiling and codec level a store-backed build uses.
    auto scratch = std::make_shared<ScratchDir>(project_path, "ortho-load");
    TiledRasterOptions<std::uint8_t> store_options;
    store_options.tile_size = 512;
    store_options.channels = 4;
    store_options.grid = info.grid;
    store_options.root = scratch->file("ortho");
    store_options.compression = 1;
    store_options.memory_cache_bytes = 16ULL * 1024ULL * 1024ULL;
    store_options.source = "loaded orthomosaic";
    TiledRasterStore<std::uint8_t> store = TiledRasterStore<std::uint8_t>::create(store_options);
    BandedStoreWriter<std::uint8_t> banded(store, info.grid.width, info.grid.height, 4,
                                           store_options.tile_size);
    read_geotiff_u8_streaming(
        path, [&banded](int x0, int y0, int w, int h, const std::uint8_t* data) {
            banded(x0, y0, w, h, data);
        });
    banded.flush();
    Orthomosaic ortho;
    ortho.raster.grid = info.grid;
    ortho.raster.channels = 4;
    ortho.store = std::make_shared<TiledRasterStore<std::uint8_t>>(std::move(store));
    ortho.store_scratch = scratch;
#if defined(ALPHASHAPE_USE_PROJ)
    if (info.crs.has_value()) {
        ortho.crs = CRS(*info.crs);
    } else {
        ortho.set_epsg(info.epsg);
    }
#else
    ortho.set_epsg(info.epsg);
#endif
    return ortho;
}

void write_ortho_bands_geotiff(const Orthomosaic& ortho, const std::string& path) {
    if (ortho.bands.empty()) {
        return;
    }
    // One interleaved 16-bit raster: band b of cell (col,row) is channel b.
    GeoRaster<std::uint16_t> stacked;
    stacked.grid = ortho.raster.grid;
    stacked.channels = static_cast<int>(ortho.bands.size());
    const std::size_t cells = static_cast<std::size_t>(stacked.grid.width) *
                              static_cast<std::size_t>(stacked.grid.height);
    stacked.data.assign(cells * ortho.bands.size(), 0);
    for (std::size_t b = 0; b < ortho.bands.size(); ++b) {
        const GeoRaster<std::uint16_t>& plane = ortho.bands[b];
        if (plane.grid.width != stacked.grid.width || plane.grid.height != stacked.grid.height ||
            plane.data.size() != cells) {
            throw ProjectIOError("orthomosaic bands: a band's grid does not match the display "
                                 "raster");
        }
        for (std::size_t i = 0; i < cells; ++i) {
            stacked.data[i * ortho.bands.size() + b] = plane.data[i];
        }
    }
    GeoTiffOptions options;
    options.epsg = ortho.epsg();
#if defined(ALPHASHAPE_USE_PROJ)
    try {
        options.crs.emplace(static_cast<crs::CoordinateSystem>(ortho.crs));
    } catch (const ValueError& error) {
        throw ValueError("orthomosaic bands sidecar: the stored CRS could not be read (" +
                         std::string(error.what()) + ")");
    }
#endif
    options.tiled = true;
    options.tile_size = 256;
    options.deflate = true;
    write_geotiff(path, stacked, options);
}

void decode_ortho_bands_file(const std::string& path, Orthomosaic& ortho) {
    const GeoTiffInfo info = read_geotiff_info(path);
    if (info.is_float || info.bits_per_sample != 16) {
        throw ProjectIOError("orthomosaic bands GeoTIFF is not a 16-bit raster");
    }
    GeoRaster<std::uint16_t> stacked = read_geotiff_u16(path);
    const RasterGrid& g = ortho.raster.grid;
    if (stacked.grid.width != g.width || stacked.grid.height != g.height) {
        throw ProjectIOError("orthomosaic bands GeoTIFF dimensions do not match the display "
                             "raster");
    }
    const std::size_t cells =
        static_cast<std::size_t>(g.width) * static_cast<std::size_t>(g.height);
    const int bands = stacked.channels;
    ortho.bands.clear();
    ortho.bands.resize(static_cast<std::size_t>(bands));
    for (int b = 0; b < bands; ++b) {
        GeoRaster<std::uint16_t>& plane = ortho.bands[static_cast<std::size_t>(b)];
        plane.grid = g;
        plane.channels = 1;
        plane.data.resize(cells);
        for (std::size_t i = 0; i < cells; ++i) {
            plane.data[i] = stacked.data[i * static_cast<std::size_t>(bands) +
                                         static_cast<std::size_t>(b)];
        }
    }
}

std::vector<std::uint8_t> encode_ortho_labels(const Orthomosaic& ortho) {
    std::vector<std::uint8_t> out = with_magic(kOrthoLabelsMagic);
    put_u32(out, static_cast<std::uint32_t>(ortho.labels.size()));
    put_i32(out, ortho.raster.grid.width);
    put_i32(out, ortho.raster.grid.height);
    // Decode one row at a time from the run container, so the writer never
    // materialises the whole dense label array.
    std::vector<std::int32_t> row(static_cast<std::size_t>(ortho.raster.grid.width));
    for (int r = 0; r < ortho.raster.grid.height; ++r) {
        ortho.labels.read_row(r, 0, ortho.raster.grid.width, row.data());
        for (const std::int32_t label : row) {
            put_i32(out, label);
        }
    }
    return out;
}

void encode_ortho_labels_stream(
    const Orthomosaic& ortho,
    const std::function<void(const std::uint8_t*, std::size_t)>& sink) {
    std::vector<std::uint8_t> header = with_magic(kOrthoLabelsMagic);
    put_u32(header, static_cast<std::uint32_t>(ortho.labels.size()));
    put_i32(header, ortho.raster.grid.width);
    put_i32(header, ortho.raster.grid.height);
    sink(header.data(), header.size());

    // Emit the labels in chunks of whole i32 values, so the caller never holds
    // the whole array as bytes. The run container is decoded one row at a time
    // into a small staging buffer.
    constexpr std::size_t kLabelsPerChunk = 64U << 10;  // 256 KiB of labels
    std::vector<std::uint8_t> buffer;
    buffer.reserve(kLabelsPerChunk * 4);
    std::vector<std::int32_t> row(static_cast<std::size_t>(ortho.raster.grid.width));
    std::size_t i = 0;
    const std::size_t total = ortho.labels.size();
    while (i < total) {
        buffer.clear();
        const std::size_t end = std::min(total, i + kLabelsPerChunk);
        for (; i < end; ++i) {
            const int r = static_cast<int>(i / static_cast<std::size_t>(ortho.raster.grid.width));
            const int c = static_cast<int>(i % static_cast<std::size_t>(ortho.raster.grid.width));
            if (c == 0) {
                ortho.labels.read_row(r, 0, ortho.raster.grid.width, row.data());
            }
            put_i32(buffer, row[static_cast<std::size_t>(c)]);
        }
        sink(buffer.data(), buffer.size());
    }
}

OrthoLabelsStreamDecoder::OrthoLabelsStreamDecoder(int width, int height)
    : width_(width), height_(height), builder_(width, height) {}

void OrthoLabelsStreamDecoder::consume(const std::uint8_t* data, std::size_t size) {
    std::size_t at = 0;
    // Fill the 16-byte header first, across as many chunks as it takes.
    if (!header_done_) {
        while (at < size && header_.size() < 16) {
            header_.push_back(data[at++]);
        }
        if (header_.size() < 16) {
            return;
        }
        if (std::memcmp(header_.data(), kOrthoLabelsMagic, 4) != 0) {
            throw ProjectIOError("orthomosaic labels file: bad header");
        }
        const std::uint32_t count = get_u32(header_, 4);
        const std::int32_t stored_width =
            static_cast<std::int32_t>(get_u32(header_, 8));
        const std::int32_t stored_height =
            static_cast<std::int32_t>(get_u32(header_, 12));
        if (stored_width != width_ || stored_height != height_) {
            throw ProjectIOError(
                "orthomosaic labels file: dimensions do not match the GeoTIFF");
        }
        expected_ = static_cast<std::uint64_t>(width_) *
                    static_cast<std::uint64_t>(height_);
        if (count != expected_) {
            throw ProjectIOError(
                "orthomosaic labels file: label count does not match width*height");
        }
        header_done_ = true;
    }

    // Then whole i32 labels, carrying a partial value across chunk boundaries.
    // Each completed value is pushed straight into the run builder, so the
    // dense array is never held.
    while (at < size) {
        const std::size_t need = 4 - pending_.size();
        const std::size_t take = std::min(need, size - at);
        pending_.insert(pending_.end(), data + at, data + at + take);
        at += take;
        if (pending_.size() == 4) {
            if (received_ >= expected_) {
                throw ProjectIOError("orthomosaic labels file: trailing bytes");
            }
            const std::int32_t label = static_cast<std::int32_t>(get_u32(pending_, 0));
            builder_.push(&label, 1);
            ++received_;
            pending_.clear();
        }
    }
}

RunLengthLabels OrthoLabelsStreamDecoder::finish() {
    if (!header_done_) {
        throw ProjectIOError("orthomosaic labels file: bad header");
    }
    if (!pending_.empty() || received_ != expected_) {
        throw ProjectIOError(
            "orthomosaic labels file: truncated or trailing label bytes");
    }
    return builder_.finish();
}

std::function<std::size_t(std::uint8_t*, std::size_t)> ortho_labels_producer(
    const Orthomosaic& ortho) {
    // The producer owns its cursor and a small staging buffer, so the caller
    // (ZipStreamWriter) only ever sees one chunk at a time.
    struct State {
        std::vector<std::uint8_t> header;
        std::size_t header_pos = 0;
        std::size_t label_index = 0;
        std::vector<std::int32_t> row;  ///< one decoded row of the run container
        std::vector<std::uint8_t> buffer;
    };
    auto state = std::make_shared<State>();
    state->header = with_magic(kOrthoLabelsMagic);
    put_u32(state->header, static_cast<std::uint32_t>(ortho.labels.size()));
    put_i32(state->header, ortho.raster.grid.width);
    put_i32(state->header, ortho.raster.grid.height);
    state->row.resize(static_cast<std::size_t>(ortho.raster.grid.width));
    const Orthomosaic* ortho_ptr = &ortho;
    return [state, ortho_ptr](std::uint8_t* buf, std::size_t cap) -> std::size_t {
        std::size_t written = 0;
        // Header first, possibly split across calls.
        while (state->header_pos < state->header.size() && written < cap) {
            const std::size_t n =
                std::min(cap - written, state->header.size() - state->header_pos);
            std::memcpy(buf + written, state->header.data() + state->header_pos, n);
            state->header_pos += n;
            written += n;
        }
        if (written == cap) {
            return written;
        }
        // Then whole i32 labels, as many as fit, decoded one row at a time from
        // the run container.
        const std::size_t labels = ortho_ptr->labels.size();
        const std::size_t width = static_cast<std::size_t>(ortho_ptr->raster.grid.width);
        while (state->label_index < labels && written + 4 <= cap) {
            const std::size_t r = state->label_index / width;
            const std::size_t c = state->label_index % width;
            if (c == 0) {
                ortho_ptr->labels.read_row(static_cast<int>(r), 0,
                                           ortho_ptr->raster.grid.width, state->row.data());
            }
            const std::uint32_t v = static_cast<std::uint32_t>(state->row[c]);
            for (unsigned b = 0; b < 4; ++b) {
                buf[written + b] = static_cast<std::uint8_t>((v >> (8U * b)) & 0xFFU);
            }
            state->label_index += 1;
            written += 4;
        }
        return written;
    };
}

std::vector<std::int32_t> decode_ortho_labels(const std::vector<std::uint8_t>& in,
                                              int width, int height) {
    if (!magic_is(in, kOrthoLabelsMagic) || in.size() < 16) {
        throw ProjectIOError("orthomosaic labels file: bad header");
    }
    ByteReader r(in, 4, "orthomosaic labels file");
    // A plain u32 rather than ByteReader::count(): the two dimension fields are
    // shared by the file's one array, so count(item_bytes) would over-reserve.
    const std::uint32_t count = r.u32();
    const std::int32_t stored_width = r.i32();
    const std::int32_t stored_height = r.i32();
    if (stored_width != width || stored_height != height) {
        throw ProjectIOError(
            "orthomosaic labels file: dimensions do not match the GeoTIFF");
    }
    const std::uint64_t expected =
        static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height);
    if (count != expected) {
        throw ProjectIOError(
            "orthomosaic labels file: label count does not match width*height");
    }
    if (static_cast<std::uint64_t>(r.remaining()) != expected * 4U) {
        throw ProjectIOError(
            "orthomosaic labels file: truncated or trailing label bytes");
    }
    std::vector<std::int32_t> out;
    out.reserve(static_cast<std::size_t>(count));
    for (std::uint32_t i = 0; i < count; ++i) {
        out.push_back(r.i32());
    }
    if (!r.at_end()) {
        throw ProjectIOError("orthomosaic labels file: trailing bytes");
    }
    return out;
}

std::vector<std::uint8_t> encode_elevation_support(const std::vector<std::uint8_t>& support,
                                                   int width, int height) {
    std::vector<std::uint8_t> out = with_magic(kElevationSupportMagic);
    put_u32(out, static_cast<std::uint32_t>(support.size()));
    put_i32(out, width);
    put_i32(out, height);
    out.insert(out.end(), support.begin(), support.end());
    return out;
}

std::vector<std::uint8_t> decode_elevation_support(const std::vector<std::uint8_t>& in,
                                                   int width, int height) {
    if (!magic_is(in, kElevationSupportMagic) || in.size() < 16) {
        throw ProjectIOError("elevation support file: bad header");
    }
    ByteReader r(in, 4, "elevation support file");
    // A plain u32 rather than ByteReader::count(): the two dimension fields are
    // shared by the file's one array, so count(item_bytes) would over-reserve.
    const std::uint32_t count = r.u32();
    const std::int32_t stored_width = r.i32();
    const std::int32_t stored_height = r.i32();
    if (stored_width != width || stored_height != height) {
        throw ProjectIOError(
            "elevation support file: dimensions do not match the GeoTIFF");
    }
    const std::uint64_t expected =
        static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height);
    if (count != expected) {
        throw ProjectIOError(
            "elevation support file: flag count does not match width*height");
    }
    if (static_cast<std::uint64_t>(r.remaining()) != expected) {
        throw ProjectIOError(
            "elevation support file: truncated or trailing flag bytes");
    }
    std::vector<std::uint8_t> out;
    out.reserve(static_cast<std::size_t>(count));
    for (std::uint32_t i = 0; i < count; ++i) {
        out.push_back(r.u8());
    }
    if (!r.at_end()) {
        throw ProjectIOError("elevation support file: trailing bytes");
    }
    return out;
}

// ---------------------------------------------------------------------------
// Masks: "AMK1", i32 camera_id, i32 width, i32 height, u8 invert, then the
// width*height bitmap run-length encoded as (u8 run, u8 value) pairs. A run is
// 1..255 and consecutive runs alternate values starting from the first pixel's
// value, so a uniform mask costs two bytes however large it is.
// ---------------------------------------------------------------------------
std::vector<std::uint8_t> encode_mask(const Mask& mask) {
    std::vector<std::uint8_t> out = with_magic(kMasksMagic);
    put_i32(out, mask.camera_id);
    put_i32(out, mask.width);
    put_i32(out, mask.height);
    out.push_back(mask.invert ? 1U : 0U);
    std::size_t i = 0;
    while (i < mask.data.size()) {
        const std::uint8_t value = mask.data[i];
        std::size_t run = 1;
        while (i + run < mask.data.size() && mask.data[i + run] == value && run < 255) {
            ++run;
        }
        out.push_back(static_cast<std::uint8_t>(run));
        out.push_back(value);
        i += run;
    }
    return out;
}

Mask decode_mask(const std::vector<std::uint8_t>& in) {
    // 4 magic + i32 camera + i32 width + i32 height + u8 invert.
    if (!magic_is(in, kMasksMagic) || in.size() < 17) {
        throw ProjectIOError("mask file: bad header");
    }
    ByteReader r(in, 4, "mask file");
    Mask mask;
    mask.camera_id = r.i32();
    mask.width = r.i32();
    mask.height = r.i32();
    if (mask.width <= 0 || mask.height <= 0) {
        throw ProjectIOError("mask file: non-positive dimensions");
    }
    const std::uint8_t invert = r.u8();
    if (invert > 1) {
        throw ProjectIOError("mask file: invert flag is not 0 or 1");
    }
    mask.invert = invert == 1;
    const std::uint64_t pixels =
        static_cast<std::uint64_t>(mask.width) * static_cast<std::uint64_t>(mask.height);
    // The bitmap is run-length encoded, so its declared size says nothing about
    // the bytes that follow: a 17-byte header could claim 2^62 pixels and
    // reserve terabytes before the first run is read. A run pair is two bytes
    // and covers at most 255 pixels, which bounds the claim by the data itself.
    constexpr std::uint64_t kMaxPixelsPerRunPair = 255;
    if (pixels > (r.remaining() / 2U) * kMaxPixelsPerRunPair) {
        throw ProjectIOError("mask file: declared size exceeds the encoded data");
    }
    mask.data.reserve(static_cast<std::size_t>(pixels));
    while (mask.data.size() < pixels) {
        const std::uint8_t run = r.u8();
        const std::uint8_t value = r.u8();
        if (run == 0) {
            throw ProjectIOError("mask file: zero-length run");
        }
        if (mask.data.size() + run > pixels) {
            throw ProjectIOError("mask file: a run overflows the bitmap");
        }
        mask.data.insert(mask.data.end(), run, value);
    }
    if (!r.at_end()) {
        throw ProjectIOError("mask file: trailing bytes");
    }
    return mask;
}

// ---------------------------------------------------------------------------
// Shapes: "ASH1". u32 feature count; per feature i32 id, u8 type,
// u8 flags (bit 0 closed, bit 1 has_altitude), a length-prefixed label and
// layer, u32 vertex count, that many 3 f64, a u32 attribute count and that
// many key/value strings; then a u32 group count and per group i32 id, a
// length-prefixed label and a u32 member count with i32 members.
// ---------------------------------------------------------------------------
namespace {

std::uint8_t shape_flags(const Shape& shape) {
    std::uint8_t flags = 0;
    if (shape.closed) flags |= 1U << 0U;
    if (shape.has_altitude) flags |= 1U << 1U;
    return flags;
}

std::uint8_t shape_type_code(ShapeType type) {
    switch (type) {
        case ShapeType::Point: return 0;
        case ShapeType::Polyline: return 1;
        case ShapeType::Polygon: return 2;
    }
    return 0;
}

ShapeType shape_type_from_code(std::uint8_t code) {
    switch (code) {
        case 0: return ShapeType::Point;
        case 1: return ShapeType::Polyline;
        case 2: return ShapeType::Polygon;
        default: throw ProjectIOError("shapes file: unknown shape type code");
    }
}

}  // namespace

std::vector<std::uint8_t> encode_shapes(const Shapes& shapes) {
    std::vector<std::uint8_t> out = with_magic(kShapesMagic);
    put_u32(out, static_cast<std::uint32_t>(shapes.features.size()));
    for (const Shape& shape : shapes.features) {
        put_i32(out, shape.id);
        out.push_back(shape_type_code(shape.type));
        out.push_back(shape_flags(shape));
        put_string(out, shape.label);
        put_string(out, shape.layer);
        put_u32(out, static_cast<std::uint32_t>(shape.vertices.size()));
        for (const Eigen::Vector3d& v : shape.vertices) {
            put_f64(out, v.x());
            put_f64(out, v.y());
            put_f64(out, v.z());
        }
        put_u32(out, static_cast<std::uint32_t>(shape.attributes.size()));
        for (const auto& [key, value] : shape.attributes) {
            put_string(out, key);
            put_string(out, value);
        }
    }
    put_u32(out, static_cast<std::uint32_t>(shapes.groups.size()));
    for (const ShapeGroup& group : shapes.groups) {
        put_i32(out, group.id);
        put_string(out, group.label);
        put_u32(out, static_cast<std::uint32_t>(group.members.size()));
        for (const std::int32_t member : group.members) {
            put_i32(out, member);
        }
    }
    return out;
}

Shapes decode_shapes(const std::vector<std::uint8_t>& in) {
    if (!magic_is(in, kShapesMagic) || in.size() < 8) {
        throw ProjectIOError("shapes file: bad header");
    }
    ByteReader r(in, 4, "shapes file");
    // Each feature is at least its i32 id, two flag bytes, two empty strings
    // and the vertex/attribute counts: 19 bytes.
    const std::uint32_t feature_count = r.count(19);
    Shapes shapes;
    shapes.features.reserve(feature_count);
    for (std::uint32_t i = 0; i < feature_count; ++i) {
        Shape shape;
        shape.id = r.i32();
        shape.type = shape_type_from_code(r.u8());
        const std::uint8_t flags = r.u8();
        if ((flags & ~(1U | 2U)) != 0) {
            throw ProjectIOError("shapes file: unknown flag bits");
        }
        shape.closed = (flags & 1U) != 0;
        shape.has_altitude = (flags & 2U) != 0;
        shape.label = r.string();
        shape.layer = r.string();
        const std::uint32_t vertex_count = r.count(24);  // each vertex is 3 f64
        shape.vertices.reserve(vertex_count);
        for (std::uint32_t v = 0; v < vertex_count; ++v) {
            const double x = r.f64();
            const double y = r.f64();
            const double z = r.f64();
            shape.vertices.emplace_back(x, y, z);
        }
        const std::uint32_t attribute_count = r.count(8);  // two u32 lengths
        for (std::uint32_t a = 0; a < attribute_count; ++a) {
            const std::string key = r.string();
            shape.attributes.emplace(key, r.string());
        }
        shapes.features.push_back(std::move(shape));
    }
    const std::uint32_t group_count = r.count(12);
    shapes.groups.reserve(group_count);
    for (std::uint32_t i = 0; i < group_count; ++i) {
        ShapeGroup group;
        group.id = r.i32();
        group.label = r.string();
        const std::uint32_t member_count = r.count(4);
        group.members.reserve(member_count);
        for (std::uint32_t m = 0; m < member_count; ++m) {
            group.members.push_back(r.i32());
        }
        shapes.groups.push_back(std::move(group));
    }
    if (!r.at_end()) {
        throw ProjectIOError("shapes file: trailing bytes");
    }
    return shapes;
}

// ---------------------------------------------------------------------------
// Trajectory: "ATJ1", i32 id, a length-prefixed label, u32 point count, then
// per point three f64 position, four f64 quaternion (w, x, y, z), f64
// timestamp and a u8 has_orientation flag.
// ---------------------------------------------------------------------------
std::vector<std::uint8_t> encode_trajectory(const Trajectory& trajectory) {
    std::vector<std::uint8_t> out = with_magic(kTrajectoryMagic);
    put_i32(out, trajectory.id);
    put_string(out, trajectory.label);
    put_u32(out, static_cast<std::uint32_t>(trajectory.points.size()));
    for (const TrajectoryPoint& point : trajectory.points) {
        put_f64(out, point.position.x());
        put_f64(out, point.position.y());
        put_f64(out, point.position.z());
        const Eigen::Quaterniond& q = point.orientation;
        put_f64(out, q.w());
        put_f64(out, q.x());
        put_f64(out, q.y());
        put_f64(out, q.z());
        put_f64(out, point.timestamp_s);
        out.push_back(point.has_orientation ? 1U : 0U);
    }
    return out;
}

Trajectory decode_trajectory(const std::vector<std::uint8_t>& in) {
    if (!magic_is(in, kTrajectoryMagic) || in.size() < 12) {
        throw ProjectIOError("trajectory file: bad header");
    }
    ByteReader r(in, 4, "trajectory file");
    Trajectory trajectory;
    trajectory.id = r.i32();
    trajectory.label = r.string();
    const std::uint32_t count = r.count(65);  // 8 f64 and the flag: 65 bytes
    trajectory.points.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        TrajectoryPoint point;
        const double x = r.f64();
        const double y = r.f64();
        const double z = r.f64();
        point.position = Eigen::Vector3d(x, y, z);
        const double w = r.f64();
        const double qx = r.f64();
        const double qy = r.f64();
        const double qz = r.f64();
        point.orientation = Eigen::Quaterniond(w, qx, qy, qz);
        point.timestamp_s = r.f64();
        const std::uint8_t has_orientation = r.u8();
        if (has_orientation > 1) {
            throw ProjectIOError("trajectory file: has_orientation is not 0 or 1");
        }
        point.has_orientation = has_orientation == 1;
        trajectory.points.push_back(point);
    }
    if (!r.at_end()) {
        throw ProjectIOError("trajectory file: trailing bytes");
    }
    return trajectory;
}

// ---------------------------------------------------------------------------
// Frames: "AFR1", u32 frame count, then per frame i32 id, i32 camera_id, i32
// width, i32 height and a length-prefixed path.
// ---------------------------------------------------------------------------
std::vector<std::uint8_t> encode_frames(
    const std::vector<std::shared_ptr<Frame>>& frames) {
    std::vector<std::uint8_t> out = with_magic(kFramesMagic);
    put_u32(out, static_cast<std::uint32_t>(frames.size()));
    for (const auto& frame : frames) {
        put_i32(out, frame->id());
        put_i32(out, frame->camera_id());
        put_i32(out, frame->width());
        put_i32(out, frame->height());
        put_string(out, frame->path());
    }
    return out;
}

std::vector<std::shared_ptr<Frame>> decode_frames(const std::vector<std::uint8_t>& in) {
    if (!magic_is(in, kFramesMagic) || in.size() < 8) {
        throw ProjectIOError("frames file: bad header");
    }
    ByteReader r(in, 4, "frames file");
    const std::uint32_t count = r.count(20);  // four i32s and a u32 length
    std::vector<std::shared_ptr<Frame>> out;
    out.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        const std::int32_t id = r.i32();
        const std::int32_t camera_id = r.i32();
        const int width = r.i32();
        const int height = r.i32();
        const std::string path = r.string();
        auto frame = std::make_shared<Frame>(path, width, height);
        frame->set_id(id);
        frame->set_camera_id(camera_id);
        out.push_back(std::move(frame));
    }
    if (!r.at_end()) {
        throw ProjectIOError("frames file: trailing bytes");
    }
    return out;
}

// ---------------------------------------------------------------------------
// Validators. Each is the single source of truth for its container's
// invariants: the writer runs it before emitting a byte and the reader runs it
// after assembling the container, so a file the reader would reject can never
// be written and everything written is readable.
// ---------------------------------------------------------------------------
void validate_depth_maps_payload(const std::vector<DepthMap>& maps,
                                 const std::unordered_set<std::int32_t>& camera_ids) {
    for (std::size_t i = 0; i < maps.size(); ++i) {
        const DepthMap& map = maps[i];
        if (camera_ids.find(map.camera_id) == camera_ids.end()) {
            throw ProjectIOError("depth map " + std::to_string(i) +
                                 " references camera " +
                                 std::to_string(map.camera_id) +
                                 " which is not in the chunk");
        }
        if (map.width < 0 || map.height < 0) {
            throw ProjectIOError("depth map " + std::to_string(i) +
                                 " has negative dimensions");
        }
        if (!is_power_of_two(map.downscale)) {
            throw ProjectIOError("depth map " + std::to_string(i) +
                                 " downscale is not a power of two");
        }
        const std::uint64_t pixels = static_cast<std::uint64_t>(map.width) *
                                     static_cast<std::uint64_t>(map.height);
        if (map.depths.size() != pixels) {
            throw ProjectIOError("depth map " + std::to_string(i) +
                                 ": depths size does not match width*height");
        }
        if (!map.normals.empty() && map.normals.size() != pixels * 3U) {
            throw ProjectIOError("depth map " + std::to_string(i) +
                                 ": normals size is not 3*width*height");
        }
        if (!map.confidence.empty() && map.confidence.size() != pixels) {
            throw ProjectIOError("depth map " + std::to_string(i) +
                                 ": confidence size does not match width*height");
        }
    }
}

void validate_point_cloud_payload(const PointCloud& cloud) {
    const std::size_t n = cloud.points.size();
    if (!cloud.normals.empty() && cloud.normals.size() != n) {
        throw ProjectIOError("point cloud: normals size does not match the point count");
    }
    if (!cloud.colours.empty() && cloud.colours.size() != n * 3U) {
        throw ProjectIOError("point cloud: colours size is not 3 bytes per point");
    }
    if (!cloud.confidence.empty() && cloud.confidence.size() != n) {
        throw ProjectIOError(
            "point cloud: confidence size does not match the point count");
    }
}

// The validators below walk the containers WITHOUT decoding: a payload still in
// the project archive was validated by the loader that will decode it (see the
// lazy loaders in doc_xml_v2.cpp), so it is skipped here.
void validate_dense(const Chunk& chunk) {
    std::unordered_set<std::int32_t> camera_ids;
    camera_ids.reserve(chunk.cameras().size());
    for (const Camera& camera : chunk.cameras()) {
        camera_ids.insert(camera.id);
    }
    for (const DepthMapsAsset& asset : chunk.depth_map_sets_unloaded()) {
        if (asset.data == nullptr) {
            throw ProjectIOError("depth-map set " + std::to_string(asset.id) +
                                 " has a null payload");
        }
        if (asset.pending()) {
            continue;
        }
        validate_depth_maps_payload(*asset.data, camera_ids);
    }

    for (const PointCloudAsset& asset : chunk.point_clouds_unloaded()) {
        if (asset.data == nullptr) {
            throw ProjectIOError("point cloud " + std::to_string(asset.id) +
                                 " has a null payload");
        }
        if (asset.pending()) {
            continue;
        }
        validate_point_cloud_payload(*asset.data);
    }
}

void validate_mesh_payload(const Mesh& mesh) {
    const std::size_t n = mesh.vertices.size();
    if (!mesh.colours.empty() && mesh.colours.size() != n * 3U) {
        throw ProjectIOError("mesh: colours size is not 3 bytes per vertex");
    }
    if (!mesh.confidence.empty() && mesh.confidence.size() != n) {
        throw ProjectIOError("mesh: confidence size does not match the vertex count");
    }
    // uv_faces is either empty or one triple per face — never a partial list.
    if (!mesh.uv_faces.empty() && mesh.uv_faces.size() != mesh.faces.size()) {
        throw ProjectIOError("mesh: uv_faces size does not match the face count");
    }
    if (!mesh.uv_page.empty() && mesh.uv_page.size() != mesh.faces.size()) {
        throw ProjectIOError("mesh: uv_page size does not match the face count");
    }
    for (const std::int32_t page : mesh.uv_page) {
        if (page < 0) {
            throw ProjectIOError("mesh: uv_page holds a negative page index");
        }
    }
    for (std::size_t i = 0; i < mesh.uv_faces.size(); ++i) {
        const Eigen::Vector3i& uv = mesh.uv_faces[i];
        for (int k = 0; k < 3; ++k) {
            const int index = uv[k];
            if (index < 0 || static_cast<std::size_t>(index) >= mesh.uvs.size()) {
                throw ProjectIOError("mesh: uv_faces[" + std::to_string(i) +
                                     "] has an index out of range of the uv pool");
            }
        }
    }
    for (std::size_t i = 0; i < mesh.faces.size(); ++i) {
        const Eigen::Vector3i& f = mesh.faces[i];
        if (f.x() < 0 || f.y() < 0 || f.z() < 0 ||
            static_cast<std::size_t>(f.x()) >= n ||
            static_cast<std::size_t>(f.y()) >= n ||
            static_cast<std::size_t>(f.z()) >= n) {
            throw ProjectIOError("mesh: face " + std::to_string(i) +
                                 " has a vertex index out of range");
        }
    }
}

void validate_mesh(const Chunk& chunk) {
    for (const ModelAsset& asset : chunk.models_unloaded()) {
        if (asset.data == nullptr) {
            throw ProjectIOError("model " + std::to_string(asset.id) +
                                 " has a null payload");
        }
        if (asset.pending()) {
            continue;
        }
        validate_mesh_payload(*asset.data);
    }
}

void validate_model_textures_payload(const ModelAsset& asset) {
    {
        for (std::size_t page = 0; page < asset.textures.size(); ++page) {
            if (page < asset.page_stores.size() && asset.page_stores[page]) {
                continue;  // a disk-backed page was validated when it was baked
            }
            const Image& image = asset.textures[page];
            if (image.width() <= 0 || image.height() <= 0) {
                throw ProjectIOError("mesh texture " + std::to_string(page) +
                                     " has non-positive dimensions");
            }
            if (image.channels() != 1 && image.channels() != 3) {
                throw ProjectIOError("mesh texture " + std::to_string(page) +
                                     " has an unsupported channel count");
            }
            const std::uint64_t expected =
                static_cast<std::uint64_t>(image.width()) *
                static_cast<std::uint64_t>(image.height()) *
                static_cast<std::uint64_t>(image.channels());
            if (image.size_bytes() != expected) {
                throw ProjectIOError("mesh texture " + std::to_string(page) +
                                     " byte count does not match its dimensions");
            }
        }
    }
}

void validate_model_textures(const Chunk& chunk) {
    for (const ModelAsset& asset : chunk.models_unloaded()) {
        if (!asset.pending()) {
            validate_model_textures_payload(asset);
        }
    }
}

void validate_texture_maps_payload(const ModelAsset& asset) {
    {
        for (const TextureMap& map : asset.maps) {
            for (const Image& image : map.pages) {
                const std::uint64_t expected =
                    static_cast<std::uint64_t>(image.width()) *
                    static_cast<std::uint64_t>(image.height()) *
                    static_cast<std::uint64_t>(image.channels());
                if (image.width() <= 0 || image.height() <= 0 ||
                    (image.channels() != 1 && image.channels() != 3) ||
                    image.size_bytes() != expected) {
                    throw ProjectIOError("mesh " + map.kind + " map page is malformed");
                }
            }
        }
    }
}

void validate_texture_maps(const Chunk& chunk) {
    for (const ModelAsset& asset : chunk.models_unloaded()) {
        if (!asset.pending()) {
            validate_texture_maps_payload(asset);
        }
    }
}

void validate_elevation_payload(const Elevation& elevation) {
    if (elevation.empty()) {
        return;
    }
    validate_raster_grid(elevation.raster.grid, "elevation");
    if (elevation.raster.channels != 1) {
        throw ProjectIOError("elevation: the raster must have exactly one channel");
    }
    const std::uint64_t expected =
        static_cast<std::uint64_t>(elevation.raster.grid.width) *
        static_cast<std::uint64_t>(elevation.raster.grid.height);
    // A store-backed DEM keeps its heights on disk, so `raster.data` is
    // empty by design; only an in-memory DEM must match width*height.
    if (elevation.store == nullptr && elevation.raster.data.size() != expected) {
        throw ProjectIOError("elevation: heights size does not match width*height");
    }
    if (!std::isfinite(elevation.nodata)) {
        throw ProjectIOError("elevation: nodata must be finite");
    }
    if (!elevation.support.empty() &&
        elevation.support.size() != static_cast<std::size_t>(expected)) {
        throw ProjectIOError(
            "elevation: support mask size does not match width*height");
    }
    if (elevation.crs.epsg < 0) {
        throw ProjectIOError("elevation: epsg must be >= 0");
    }

}

void validate_ortho_payload(const Orthomosaic& ortho) {
    if (ortho.empty()) {
        return;
    }
    validate_raster_grid(ortho.raster.grid, "orthomosaic");
    if (ortho.raster.channels != 4) {
        throw ProjectIOError("orthomosaic: the raster must be RGBA (4 channels)");
    }
    const std::uint64_t pixels =
        static_cast<std::uint64_t>(ortho.raster.grid.width) *
        static_cast<std::uint64_t>(ortho.raster.grid.height);
    if (ortho.store_backed()) {
        if (ortho.store->grid() != ortho.raster.grid || ortho.store->channels() != 4) {
            throw ProjectIOError("orthomosaic: the store does not match the raster grid");
        }
    } else if (ortho.raster.data.size() != pixels * 4U) {
        throw ProjectIOError("orthomosaic: pixel size does not match width*height*4");
    }
    if (ortho.labels.size() != pixels) {
        throw ProjectIOError("orthomosaic: label count does not match width*height");
    }
    if (ortho.crs.epsg < 0) {
        throw ProjectIOError("orthomosaic: epsg must be >= 0");
    }
    for (const GeoRaster<std::uint16_t>& band : ortho.bands) {
        if (band.grid.width != ortho.raster.grid.width ||
            band.grid.height != ortho.raster.grid.height) {
            throw ProjectIOError("orthomosaic: a band's grid does not match the display "
                                 "raster");
        }
        if (band.channels != 1 || band.data.size() != pixels) {
            throw ProjectIOError("orthomosaic: a band must be single-channel and match "
                                 "width*height");
        }
    }
}

void validate_products(const Chunk& chunk) {
    for (const ElevationAsset& asset : chunk.elevations_unloaded()) {
        if (asset.data == nullptr) {
            throw ProjectIOError("elevation " + std::to_string(asset.id) +
                                 " has a null payload");
        }
        if (!asset.pending()) {
            validate_elevation_payload(*asset.data);
        }
    }

    for (const OrthomosaicAsset& asset : chunk.orthomosaics_unloaded()) {
        if (asset.data == nullptr) {
            throw ProjectIOError("orthomosaic " + std::to_string(asset.id) +
                                 " has a null payload");
        }
        if (!asset.pending()) {
            validate_ortho_payload(*asset.data);
        }
    }
}

void validate_tie_points_payload(const TiePoints& tie_points,
                                 const std::unordered_set<std::int32_t>& camera_ids) {
    // A camera with no KeypointSet at all has none, so it is treated as size 0
    // — every match/track index then fails the range check, which is correct.
    std::unordered_map<std::int32_t, std::size_t> keypoint_counts;
    keypoint_counts.reserve(tie_points.keypoint_sets.size());
    for (const KeypointSet& set : tie_points.keypoint_sets) {
        keypoint_counts.emplace(set.camera_id, set.keypoints.size());
    }
    const auto keypoint_count = [&](std::int32_t id) -> long long {
        const auto it = keypoint_counts.find(id);
        return it == keypoint_counts.end() ? 0 : static_cast<long long>(it->second);
    };
    const auto require_camera = [&](std::int32_t id, const char* what) {
        if (camera_ids.find(id) == camera_ids.end()) {
            throw ProjectIOError(std::string(what) + " references camera " +
                                 std::to_string(id) + " which is not in the chunk");
        }
    };
    const auto require_index = [&](std::int32_t camera_id, std::uint32_t index,
                                   const char* what) {
        if (static_cast<long long>(index) >= keypoint_count(camera_id)) {
            throw ProjectIOError(std::string(what) + ": keypoint index " +
                                 std::to_string(index) + " is out of range for camera " +
                                 std::to_string(camera_id));
        }
    };

    for (std::size_t i = 0; i < tie_points.matches.size(); ++i) {
        const PairMatches& pair = tie_points.matches[i];
        if (!(pair.camera_a < pair.camera_b)) {
            throw ProjectIOError("match pair " + std::to_string(i) +
                                 " is not ordered (camera_a < camera_b)");
        }
        require_camera(pair.camera_a, "match pair");
        require_camera(pair.camera_b, "match pair");
        if (i != 0) {
            const PairMatches& prev = tie_points.matches[i - 1];
            const bool sorted = prev.camera_a < pair.camera_a ||
                                (prev.camera_a == pair.camera_a &&
                                 prev.camera_b < pair.camera_b);
            if (!sorted) {
                throw ProjectIOError("match pairs are not strictly sorted at index " +
                                     std::to_string(i));
            }
        }
        const long long count_a = keypoint_count(pair.camera_a);
        const long long count_b = keypoint_count(pair.camera_b);
        for (const KeypointMatch& m : pair.matches) {
            if (static_cast<long long>(m.index_a) >= count_a) {
                throw ProjectIOError("match pair: keypoint index " +
                                     std::to_string(m.index_a) +
                                     " is out of range for camera " +
                                     std::to_string(pair.camera_a));
            }
            if (static_cast<long long>(m.index_b) >= count_b) {
                throw ProjectIOError("match pair: keypoint index " +
                                     std::to_string(m.index_b) +
                                     " is out of range for camera " +
                                     std::to_string(pair.camera_b));
            }
        }
    }

    for (std::size_t i = 0; i < tie_points.tracks.size(); ++i) {
        const Track& track = tie_points.tracks[i];
        if (track.observations.size() < 2) {
            throw ProjectIOError("track " + std::to_string(i) +
                                 " has fewer than two observations");
        }
        for (std::size_t j = 0; j < track.observations.size(); ++j) {
            const Observation& obs = track.observations[j];
            require_camera(obs.camera_id, "track");
            require_index(obs.camera_id, obs.keypoint_index, "track");
            if (j != 0 && !(track.observations[j - 1].camera_id < obs.camera_id)) {
                throw ProjectIOError("track " + std::to_string(i) +
                                     " observations are not sorted by camera");
            }
        }
        if (track.point.has_value()) {
            const Eigen::Vector3d& p = *track.point;
            if (!std::isfinite(p.x()) || !std::isfinite(p.y()) || !std::isfinite(p.z())) {
                throw ProjectIOError("track " + std::to_string(i) +
                                     " has a non-finite point");
            }
        }
    }
}

void validate_tie_points(const Chunk& chunk) {
    // A container still in the project archive is validated by its loader.
    if (chunk.tie_points_pending()) {
        return;
    }
    std::unordered_set<std::int32_t> camera_ids;
    camera_ids.reserve(chunk.cameras().size());
    for (const Camera& camera : chunk.cameras()) {
        camera_ids.insert(camera.id);
    }
    validate_tie_points_payload(chunk.tie_points_unloaded(), camera_ids);
}

void validate_m11_containers(const Chunk& chunk) {
    // Masks: a valid bitmap, one per existing camera, sorted by camera id.
    std::unordered_set<std::int32_t> camera_ids;
    for (const Camera& camera : chunk.cameras()) {
        camera_ids.insert(camera.id);
    }
    for (std::size_t i = 0; i < chunk.masks().size(); ++i) {
        const Mask& mask = chunk.masks()[i];
        if (!mask.is_valid()) {
            throw ProjectIOError("mask for camera " + std::to_string(mask.camera_id) +
                                 " has inconsistent dimensions");
        }
        if (camera_ids.find(mask.camera_id) == camera_ids.end()) {
            throw ProjectIOError("mask references camera " +
                                 std::to_string(mask.camera_id) +
                                 " which is not in the chunk");
        }
        if (i != 0 && chunk.masks()[i - 1].camera_id >= mask.camera_id) {
            throw ProjectIOError("masks are not sorted by camera or are duplicated");
        }
    }

    // Markers: sorted unique ids, projections sorted and resolvable.
    std::unordered_set<std::int32_t> marker_ids;
    for (std::size_t i = 0; i < chunk.markers().size(); ++i) {
        const Marker& marker = chunk.markers()[i];
        if (i != 0 && chunk.markers()[i - 1].id >= marker.id) {
            throw ProjectIOError("markers are not sorted by id or are duplicated");
        }
        marker_ids.insert(marker.id);
        for (std::size_t j = 0; j < marker.projections.size(); ++j) {
            const MarkerProjection& p = marker.projections[j];
            if (camera_ids.find(p.camera_id) == camera_ids.end()) {
                throw ProjectIOError("marker " + std::to_string(marker.id) +
                                     " projects into missing camera " +
                                     std::to_string(p.camera_id));
            }
            if (j != 0 && marker.projections[j - 1].camera_id >= p.camera_id) {
                throw ProjectIOError("marker " + std::to_string(marker.id) +
                                     " projections are out of order or duplicated");
            }
        }
    }
    std::unordered_set<std::int32_t> marker_group_ids;
    for (std::size_t i = 0; i < chunk.marker_groups().size(); ++i) {
        const MarkerGroup& group = chunk.marker_groups()[i];
        if (i != 0 && chunk.marker_groups()[i - 1].id >= group.id) {
            throw ProjectIOError("marker groups are not sorted by id or are duplicated");
        }
        marker_group_ids.insert(group.id);
        for (const std::int32_t member : group.members) {
            if (marker_ids.find(member) == marker_ids.end()) {
                throw ProjectIOError("marker group " + std::to_string(group.id) +
                                     " references missing marker " +
                                     std::to_string(member));
            }
        }
    }
    for (const Marker& marker : chunk.markers()) {
        if (marker.group_id >= 0 &&
            marker_group_ids.find(marker.group_id) == marker_group_ids.end()) {
            throw ProjectIOError("marker " + std::to_string(marker.id) +
                                 " references missing group " +
                                 std::to_string(marker.group_id));
        }
    }

    // Scale bars: both endpoints resolve, the length is a real number.
    for (std::size_t i = 0; i < chunk.scalebars().size(); ++i) {
        const Scalebar& bar = chunk.scalebars()[i];
        if (i != 0 && chunk.scalebars()[i - 1].id >= bar.id) {
            throw ProjectIOError("scalebars are not sorted by id or are duplicated");
        }
        for (const ScalebarEndpoint* const endpoint : {&bar.from, &bar.to}) {
            const bool is_marker = endpoint->kind == ScalebarEndpoint::Kind::Marker;
            const bool present =
                is_marker ? marker_ids.count(endpoint->id) != 0
                          : camera_ids.count(endpoint->id) != 0;
            if (!present) {
                throw ProjectIOError("scalebar " + std::to_string(bar.id) +
                                     " references missing " +
                                     (is_marker ? "marker " : "camera ") +
                                     std::to_string(endpoint->id));
            }
        }
        if (!std::isfinite(bar.reference_length_m) || bar.reference_length_m < 0.0) {
            throw ProjectIOError("scalebar " + std::to_string(bar.id) +
                                 " has invalid reference length");
        }
    }

    // Camera groups: members name existing cameras.
    for (std::size_t i = 0; i < chunk.camera_groups().size(); ++i) {
        const CameraGroup& group = chunk.camera_groups()[i];
        if (i != 0 && chunk.camera_groups()[i - 1].id >= group.id) {
            throw ProjectIOError("camera groups are not sorted by id or are duplicated");
        }
        for (const std::int32_t member : group.members) {
            if (camera_ids.find(member) == camera_ids.end()) {
                throw ProjectIOError("camera group " + std::to_string(group.id) +
                                     " references missing camera " +
                                     std::to_string(member));
            }
        }
    }

    // Shapes: sorted unique feature ids, a vertex count the type allows,
    // resolvable group members.
    std::unordered_set<std::int32_t> shape_ids;
    for (std::size_t i = 0; i < chunk.shapes().features.size(); ++i) {
        const Shape& shape = chunk.shapes().features[i];
        if (i != 0 && chunk.shapes().features[i - 1].id >= shape.id) {
            throw ProjectIOError("shapes are not sorted by id or are duplicated");
        }
        const std::size_t minimum = shape.type == ShapeType::Point     ? 1U
                                    : shape.type == ShapeType::Polyline ? 2U
                                                                       : 3U;
        if (shape.vertices.size() < minimum) {
            throw ProjectIOError("shape " + std::to_string(shape.id) +
                                 " has too few vertices for its type");
        }
        shape_ids.insert(shape.id);
    }
    for (std::size_t i = 0; i < chunk.shapes().groups.size(); ++i) {
        const ShapeGroup& group = chunk.shapes().groups[i];
        if (i != 0 && chunk.shapes().groups[i - 1].id >= group.id) {
            throw ProjectIOError("shape groups are not sorted by id or are duplicated");
        }
        for (const std::int32_t member : group.members) {
            if (shape_ids.find(member) == shape_ids.end()) {
                throw ProjectIOError("shape group " + std::to_string(group.id) +
                                     " references missing shape " +
                                     std::to_string(member));
            }
        }
    }

    // Trajectories: sorted unique ids, timestamps non-decreasing.
    for (std::size_t i = 0; i < chunk.trajectories().size(); ++i) {
        const Trajectory& trajectory = chunk.trajectories()[i];
        if (i != 0 && chunk.trajectories()[i - 1].id >= trajectory.id) {
            throw ProjectIOError(
                "trajectories are not sorted by id or are duplicated");
        }
        for (std::size_t j = 1; j < trajectory.points.size(); ++j) {
            if (trajectory.points[j - 1].timestamp_s > trajectory.points[j].timestamp_s) {
                throw ProjectIOError("trajectory " + std::to_string(trajectory.id) +
                                     " points are not in timestamp order");
            }
        }
    }

    // Frames: ids unique.
    std::unordered_set<std::int32_t> frame_ids;
    for (const auto& frame : chunk.frames()) {
        if (frame == nullptr) {
            throw ProjectIOError("a frame has a null payload");
        }
        if (!frame_ids.insert(frame->id()).second) {
            throw ProjectIOError("two frames carry id " + std::to_string(frame->id()));
        }
    }

    // Tiled models and the panorama: payloads exist, ids sorted unique.
    for (std::size_t i = 0; i < chunk.tiled_models_unloaded().size(); ++i) {
        const TiledModelAsset& asset = chunk.tiled_models_unloaded()[i];
        if (asset.data == nullptr) {
            throw ProjectIOError("tiled model " + std::to_string(asset.id) +
                                 " has a null payload");
        }
        if (i != 0 && chunk.tiled_models_unloaded()[i - 1].id >= asset.id) {
            throw ProjectIOError(
                "tiled models are not sorted by id or are duplicated");
        }
    }
    if (chunk.panorama().has_value()) {
        const PanoramaAsset& panorama = *chunk.panorama();
        if (panorama.data == nullptr) {
            throw ProjectIOError("panorama has a null payload");
        }
    }

    // Every active id names an existing asset (or -1 with an empty list).
    const auto check_active = [](const auto& slots, std::int32_t active_id,
                                 const char* kind) {
        if (slots.empty()) {
            if (active_id != -1) {
                throw ProjectIOError(std::string("active ") + kind + " id " +
                                     std::to_string(active_id) + " names nothing");
            }
            return;
        }
        for (const auto& slot : slots) {
            if (slot.id == active_id) {
                return;
            }
        }
        throw ProjectIOError(std::string("active ") + kind + " id " +
                             std::to_string(active_id) + " names nothing");
    };
    check_active(chunk.depth_map_sets_unloaded(), chunk.active_depth_maps_id(), "depth-map set");
    check_active(chunk.point_clouds_unloaded(), chunk.active_point_cloud_id(), "point cloud");
    check_active(chunk.models_unloaded(), chunk.active_model_id(), "model");
    check_active(chunk.elevations_unloaded(), chunk.active_elevation_id(), "elevation");
    check_active(chunk.orthomosaics_unloaded(), chunk.active_orthomosaic_id(), "orthomosaic");
    check_active(chunk.tiled_models_unloaded(), chunk.active_tiled_model_id(), "tiled model");

    // Ids must be unique across every container (one allocator feeds them all).
    std::unordered_set<std::int32_t> seen;
    const auto take = [&](std::int32_t id, const char* kind) {
        if (id >= 0 && !seen.insert(id).second) {
            throw ProjectIOError(std::string("id ") + std::to_string(id) +
                                 " is used by more than one " + kind);
        }
    };
    for (const auto& slot : chunk.depth_map_sets_unloaded()) take(slot.id, "depth-map set");
    for (const auto& slot : chunk.point_clouds_unloaded()) take(slot.id, "point cloud");
    for (const auto& slot : chunk.models_unloaded()) take(slot.id, "model");
    for (const auto& slot : chunk.elevations_unloaded()) take(slot.id, "elevation");
    for (const auto& slot : chunk.orthomosaics_unloaded()) take(slot.id, "orthomosaic");
    for (const auto& slot : chunk.tiled_models_unloaded()) take(slot.id, "tiled model");
    if (chunk.panorama().has_value()) take(chunk.panorama()->id, "panorama");
    for (const auto& marker : chunk.markers()) take(marker.id, "marker");
    for (const auto& group : chunk.marker_groups()) take(group.id, "marker group");
    for (const auto& bar : chunk.scalebars()) take(bar.id, "scalebar");
    for (const auto& group : chunk.camera_groups()) take(group.id, "camera group");
    for (const auto& shape : chunk.shapes().features) take(shape.id, "shape");
    for (const auto& group : chunk.shapes().groups) take(group.id, "shape group");
    for (const auto& trajectory : chunk.trajectories()) take(trajectory.id, "trajectory");
}

// ---------------------------------------------------------------------------
// Tiled model: "ATM1" followed by the opaque payload verbatim. The builder and
// the SLPK/3D-tiles writer are not implemented yet; until then the bytes ride through
// unchanged, but the entry stays self-describing like every other sidecar.
// ---------------------------------------------------------------------------
std::vector<std::uint8_t> encode_tiled_model(const TiledModel& model) {
    std::vector<std::uint8_t> out = with_magic(kTiledModelMagic);
    out.insert(out.end(), model.payload.begin(), model.payload.end());
    return out;
}

TiledModel decode_tiled_model(const std::vector<std::uint8_t>& in) {
    if (!magic_is(in, kTiledModelMagic)) {
        throw ProjectIOError("tiled model file: bad header");
    }
    TiledModel model;
    model.payload.assign(in.begin() + 4, in.end());
    return model;
}

}  // namespace alphashape::docxml::sidecar
