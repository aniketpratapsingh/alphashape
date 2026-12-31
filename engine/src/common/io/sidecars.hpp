#pragma once

// Magic-tagged binary sidecars stored beside doc.xml inside project.zip.
//
// Every sidecar is self-describing: a four-byte magic carrying its own revision
// letter, then a little-endian payload. The decoder validates the magic, every
// length against the bytes that remain, and any cross-field invariant, so a
// corrupt or hostile entry always raises ProjectIOError rather than producing a
// short or wild object.
//
// The magics are version independent: a v1 and a v2 document point at the same
// encodings, only the entry path differs (v1 uses the legacy flat names, v2
// uses chunks/<chunk_id>/...). New in format v2:
//
//   "AMK1"  per-camera masks, u8 bitmap run-length encoded
//   "ASH1"  shapes (features + groups)
//   "ATJ1"  one trajectory (timed poses)
//   "AFR1"  chunk frames
//   "ATC1"  per-track posterior covariance, optional companion to "ATR2"
//           u32 track count, then per track a u8 flag and, when 1,
//           six f32 (xx xy xz yy yz zz).
//
// The validators at the bottom are the single source of truth for the container
// invariants: the writers call them before emitting a byte and the readers call
// them after assembling a container, so anything we write is readable and
// anything we read is something we could have written.

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include "common/core/chunk.hpp"
#include "common/core/depth_map_store.hpp"
#include "common/core/frame.hpp"
#include "common/core/mask.hpp"
#include "common/core/shapes.hpp"
#include "common/core/trajectory.hpp"
#include "common/core/types.hpp"
#include "model/mesh/mesh.hpp"
#include "model/mesh/point_cloud.hpp"

namespace alphashape::docxml::sidecar {

// -- little-endian primitives -----------------------------------------------

void put_u32(std::vector<std::uint8_t>& out, std::uint32_t v);
void put_i32(std::vector<std::uint8_t>& out, std::int32_t v);
void put_u64(std::vector<std::uint8_t>& out, std::uint64_t v);
void put_f32(std::vector<std::uint8_t>& out, float f);
void put_f64(std::vector<std::uint8_t>& out, double d);

/// Append a length-prefixed UTF-8 string (u32 byte count, then the bytes).
void put_string(std::vector<std::uint8_t>& out, const std::string& s);

/// A bounds-checked cursor over an untrusted sidecar. Every read checks the
/// bytes that remain; every count is compared with the bytes it implies in
/// 64-bit arithmetic *before* the caller allocates.
class ByteReader {
public:
    ByteReader(const std::vector<std::uint8_t>& in, std::size_t start, const char* what)
        : in_(in), at_(start), what_(what) {}

    std::uint32_t u32();
    std::int32_t i32();
    std::uint8_t u8();
    std::uint64_t u64();
    float f32();
    double f64();
    std::string string();

    /// A u32 count whose items each occupy `item_bytes`, rejected up front when
    /// `count * item_bytes` does not fit in the remaining bytes.
    std::uint32_t count(std::uint64_t item_bytes);

    void f32s(std::uint64_t n, std::vector<float>& out);
    void f64s(std::uint64_t n, std::vector<double>& out);
    void u8s(std::uint64_t n, std::vector<std::uint8_t>& out);

    bool at_end() const { return at_ == in_.size(); }
    std::size_t remaining() const { return in_.size() - at_; }

private:
    const std::vector<std::uint8_t>& in_;
    std::size_t at_;
    const char* what_;
};

// -- magics and entry-name prefixes -----------------------------------------

constexpr char kKptMagic[4] = {'A', 'K', 'P', '1'};
constexpr char kMatchesMagic[4] = {'A', 'M', 'T', '1'};
constexpr char kTracksMagic[4] = {'A', 'T', 'R', '2'};
/// Per-track posterior covariance, written only when at least one
/// track carries one. Absent, every track reads as "covariance unknown".
constexpr char kTrackCovarianceMagic[4] = {'A', 'T', 'C', '1'};
constexpr char kDepthMapsMagic[4] = {'A', 'D', 'M', '1'};   // legacy, read-only
/// Depth maps with the per-map alignment fingerprint. Doc.xml v1 and v2 both
/// point at the same encoding; "ADM1" is still read, with every fingerprint
/// reported as 0 (unknown), so an old project's maps are never reused.
constexpr char kDepthMapsMagic2[4] = {'A', 'D', 'M', '2'};  // read-only
/// ADM3 adds the per-pixel provenance flags (bit 0 "repaired by the post-filter
/// hole-repair pass"); absent, every pixel reads as measured, which is what a
/// pre-repair project meant. ADM1 and ADM2 are both still read.
constexpr char kDepthMapsMagic3[4] = {'A', 'D', 'M', '3'};  // current
constexpr char kPointCloudMagic[4] = {'A', 'P', 'C', '1'};
/// APC2 adds the classes / selected / source_camera flag bits. The encoder writes
/// APC1 (byte-identical to older versions) unless one of those is present.
constexpr char kPointCloudMagic2[4] = {'A', 'P', 'C', '2'};
constexpr char kMeshMagic[4] = {'A', 'M', 'S', '1'};   // legacy, read-only
constexpr char kMeshMagic2[4] = {'A', 'M', 'S', '2'};  // current
constexpr char kOrthoLabelsMagic[4] = {'A', 'O', 'L', '1'};
/// The DEM's per-cell support mask (measured or interpolated inside the
/// measured area vs extrapolated beyond it), a companion to the elevation
/// GeoTIFF: u32 count, i32 width, i32 height, then count u8 flags. Absent means
/// "every valid cell supported" (an old project, or a DEM with no fill), so it
/// needs no migration.
constexpr char kElevationSupportMagic[4] = {'A', 'E', 'S', '1'};
constexpr char kMasksMagic[4] = {'A', 'M', 'K', '1'};
constexpr char kShapesMagic[4] = {'A', 'S', 'H', '1'};
constexpr char kTrajectoryMagic[4] = {'A', 'T', 'J', '1'};
constexpr char kFramesMagic[4] = {'A', 'F', 'R', '1'};
/// Tiled-model payloads are opaque until a builder exists; the entry is still
/// magic-tagged so every binary sidecar in the archive is self-describing.
constexpr char kTiledModelMagic[4] = {'A', 'T', 'M', '1'};

// -- keypoints, matches and tracks ------------------------------------------

std::vector<std::uint8_t> encode_keypoints(const KeypointSet& set);
void decode_keypoints(const std::vector<std::uint8_t>& in, KeypointSet& set);

std::vector<std::uint8_t> encode_matches(const std::vector<PairMatches>& pairs);
std::vector<PairMatches> decode_matches(const std::vector<std::uint8_t>& in);

std::vector<std::uint8_t> encode_tracks(const std::vector<Track>& tracks);
std::vector<Track> decode_tracks(const std::vector<std::uint8_t>& in);

/// Optional covariance companion to the tracks sidecar: one flag plus the
/// upper triangle per track, in the same order as `tracks`. The decoder returns
/// one entry per stored track; the caller checks the count against its tracks.
std::vector<std::uint8_t> encode_track_covariance(const std::vector<Track>& tracks);
std::vector<std::optional<Eigen::Matrix3f>> decode_track_covariance(
    const std::vector<std::uint8_t>& in);

// -- dense products ---------------------------------------------------------

std::vector<std::uint8_t> encode_depth_maps(const std::vector<DepthMap>& maps);
std::vector<DepthMap> decode_depth_maps(const std::vector<std::uint8_t>& in);

std::vector<std::uint8_t> encode_point_cloud(const PointCloud& cloud);
PointCloud decode_point_cloud(const std::vector<std::uint8_t>& in);

std::vector<std::uint8_t> encode_mesh(const Mesh& mesh);
Mesh decode_mesh(const std::vector<std::uint8_t>& in);

// -- streaming forms of the in-memory dense products ------------------------
//
// A depth-map set, a point cloud or a mesh is held in RAM as the product
// itself; encoding it to a vector would add a second full-size copy. These
// write the exact bytes the vector encoders above produce straight to a file,
// so a save can stream the file into the archive instead of materialising the
// encoded copy. The size estimators return that byte count without encoding,
// so a caller can decide whether streaming is worth it before it starts.

std::uint64_t encoded_depth_maps_size(const std::vector<DepthMap>& maps);
std::uint64_t encoded_point_cloud_size(const PointCloud& cloud);
std::uint64_t encoded_mesh_size(const Mesh& mesh);

void write_depth_maps_file(const std::vector<DepthMap>& maps, const std::string& path);
void write_point_cloud_file(const PointCloud& cloud, const std::string& path);
void write_mesh_file(const Mesh& mesh, const std::string& path);

/// Decode a product from a file written by the matching write_*_file. The file
/// is read in chunks, so the encoded bytes are never held as one buffer.
std::vector<DepthMap> decode_depth_maps_file(const std::string& path);
PointCloud decode_point_cloud_file(const std::string& path);

/// Decode a point cloud file, loading it into a PointCloudStore (in insertion
/// order, so the points keep their order) when the file is at least
/// `stream_threshold` bytes (0 = always in memory). The store lives in a
/// ScratchDir under `project_path` (empty = system temp) and is owned by the
/// returned cloud. A smaller cloud decodes exactly as decode_point_cloud_file().
PointCloud decode_point_cloud_file_streaming(const std::string& path,
                                             std::uint64_t stream_threshold,
                                             const std::string& project_path);
Mesh decode_mesh_file(const std::string& path);

// -- georeferenced products -------------------------------------------------

/// GeoTIFF is a file-based codec, so these four write a scratch file and read
/// it back. `scratch_dir` names the project cache directory when one is
/// available; empty means the platform temporary directory.
std::vector<std::uint8_t> encode_elevation(const Elevation& elevation,
                                           const std::string& scratch_dir = std::string());
Elevation decode_elevation(const std::vector<std::uint8_t>& bytes,
                           const std::string& scratch_dir = std::string());

std::vector<std::uint8_t> encode_orthomosaic(const Orthomosaic& ortho,
                                             const std::string& scratch_dir = std::string());
Orthomosaic decode_orthomosaic(const std::vector<std::uint8_t>& bytes,
                               const std::string& scratch_dir = std::string());

std::vector<std::uint8_t> encode_ortho_labels(const Orthomosaic& ortho);
std::vector<std::int32_t> decode_ortho_labels(const std::vector<std::uint8_t>& in,
                                              int width, int height);

/// Streaming forms of the two large sidecars, so a save never builds the whole
/// entry in memory. The bytes they emit are exactly what the vector encoders
/// above produce.
///
/// `encode_ortho_labels_stream` calls `sink` with the "AOL1" header and then
/// with the label array in chunks. `OrthoLabelsStreamDecoder` consumes the same
/// bytes in chunks (as ZipSource::for_each_chunk delivers them) and fills the
/// label vector, validating the header, the count and the dimensions exactly as
/// the vector decoder does.
void encode_ortho_labels_stream(
    const Orthomosaic& ortho,
    const std::function<void(const std::uint8_t*, std::size_t)>& sink);

/// A pull-based producer for the "AOL1" labels entry, for ZipSink::add_stream.
/// It emits the header first, then the label array in chunks, and returns 0
/// once the whole entry has been produced.
std::function<std::size_t(std::uint8_t*, std::size_t)> ortho_labels_producer(
    const Orthomosaic& ortho);

/// Push-based decoder for the "AOL1" labels entry. Feed it each chunk from
/// ZipSource::for_each_chunk; it buffers a partial header or partial label
/// across chunk boundaries. finish() validates the total and returns the
/// labels as a run container, built straight from the stream so a large grid is
/// never materialised as a dense vector.
class OrthoLabelsStreamDecoder {
public:
    OrthoLabelsStreamDecoder(int width, int height);
    void consume(const std::uint8_t* data, std::size_t size);
    RunLengthLabels finish();

private:
    int width_;
    int height_;
    std::vector<std::uint8_t> header_;
    bool header_done_ = false;
    std::uint64_t expected_ = 0;
    RunLengthLabelsBuilder builder_;
    std::size_t received_ = 0;  ///< whole i32 labels consumed so far
    std::vector<std::uint8_t> pending_;  ///< partial i32 across chunks
};

/// A uniquely named scratch file (pid + per-process counter) in `scratch_dir`,
/// or the platform temporary directory when that is empty. Removed on
/// destruction, including on an exception from the codec.
class ScopedScratchFile {
public:
    ScopedScratchFile(const char* tag, const std::string& scratch_dir);
    ~ScopedScratchFile();
    ScopedScratchFile(const ScopedScratchFile&) = delete;
    ScopedScratchFile& operator=(const ScopedScratchFile&) = delete;

    const std::string& path() const { return path_; }

private:
    std::string path_;
};

/// Write the orthomosaic GeoTIFF to `path` (the same bytes encode_orthomosaic
/// returns) so the caller can stream the file into the archive instead of
/// holding it in memory.
void write_orthomosaic_geotiff(const Orthomosaic& ortho, const std::string& path);
/// Decode an orthomosaic from a GeoTIFF already on disk.
Orthomosaic decode_orthomosaic_file(const std::string& path);

/// Decode an orthomosaic GeoTIFF, loading it into a TiledRasterStore when its
/// RGBA payload is at least `stream_threshold` bytes (0 = always in memory). The
/// store lives in a ScratchDir under `project_path` (empty = system temp) and is
/// owned by the returned Orthomosaic. A small one decodes exactly as
/// decode_orthomosaic_file() does.
Orthomosaic decode_orthomosaic_file_streaming(const std::string& path,
                                              std::uint64_t stream_threshold,
                                              const std::string& project_path);

/// The optional 16-bit spectral bands of an orthomosaic, written as one
/// multi-band 16-bit GeoTIFF side file. `write_ortho_bands_geotiff` is a no-op
/// when `ortho.bands` is empty (an ordinary orthomosaic has no such file).
void write_ortho_bands_geotiff(const Orthomosaic& ortho, const std::string& path);
/// Decode the bands side file into `ortho.bands`, validating the grid against
/// the display raster. Throws ProjectIOError on a mismatch.
void decode_ortho_bands_file(const std::string& path, Orthomosaic& ortho);

/// The same pair for the DEM.
void write_elevation_geotiff(const Elevation& elevation, const std::string& path);
Elevation decode_elevation_file(const std::string& path);

/// Decode a DEM GeoTIFF, loading it into a TiledRasterStore when its pixel
/// payload is at least `stream_threshold` bytes (0 = always in memory). The
/// store lives in a ScratchDir under `project_path` (empty = system temp) and
/// is owned by the returned Elevation. A small DEM decodes exactly as
/// decode_elevation_file() does.
Elevation decode_elevation_file_streaming(const std::string& path,
                                          std::uint64_t stream_threshold,
                                          const std::string& project_path);

/// The DEM support mask sidecar (see kElevationSupportMagic). `support` is
/// width*height cells; the encoder writes it as-is. The decoder checks the
/// stored dimensions against `width`/`height` and returns one flag per cell.
std::vector<std::uint8_t> encode_elevation_support(const std::vector<std::uint8_t>& support,
                                                   int width, int height);
std::vector<std::uint8_t> decode_elevation_support(const std::vector<std::uint8_t>& in,
                                                   int width, int height);

// -- multi-instance containers ---------------------------------------------------------

std::vector<std::uint8_t> encode_mask(const Mask& mask);
Mask decode_mask(const std::vector<std::uint8_t>& in);

std::vector<std::uint8_t> encode_shapes(const Shapes& shapes);
Shapes decode_shapes(const std::vector<std::uint8_t>& in);

std::vector<std::uint8_t> encode_trajectory(const Trajectory& trajectory);
Trajectory decode_trajectory(const std::vector<std::uint8_t>& in);

std::vector<std::uint8_t> encode_frames(const std::vector<std::shared_ptr<Frame>>& frames);
std::vector<std::shared_ptr<Frame>> decode_frames(const std::vector<std::uint8_t>& in);

std::vector<std::uint8_t> encode_tiled_model(const TiledModel& model);
TiledModel decode_tiled_model(const std::vector<std::uint8_t>& in);

// -- shared validators ------------------------------------------------------

void validate_tie_points(const Chunk& chunk);
void validate_dense(const Chunk& chunk);
void validate_mesh(const Chunk& chunk);
void validate_model_textures(const Chunk& chunk);
/// Same checks for the normal / occlusion / displacement map pages.
void validate_texture_maps(const Chunk& chunk);
void validate_products(const Chunk& chunk);

/// The payload-level halves of the validators above. The chunk-level validators
/// skip a payload that is still in the project archive; the loader that decodes
/// it later runs these on the decoded payload. `camera_ids` is the set of
/// camera ids of the chunk the payload belongs to.
void validate_depth_maps_payload(const std::vector<DepthMap>& maps,
                                 const std::unordered_set<std::int32_t>& camera_ids);
void validate_point_cloud_payload(const PointCloud& cloud);
void validate_mesh_payload(const Mesh& mesh);
void validate_model_textures_payload(const ModelAsset& asset);
void validate_texture_maps_payload(const ModelAsset& asset);
void validate_elevation_payload(const Elevation& elevation);
void validate_ortho_payload(const Orthomosaic& ortho);
void validate_tie_points_payload(const TiePoints& tie_points,
                                 const std::unordered_set<std::int32_t>& camera_ids);

/// Structural invariants of the multi-instance containers (masks, shapes, trajectories,
/// frames, markers, groups, scalebars, panoramas, tiled models). The v2 writer
/// runs it before emitting; the reader runs it after assembling the chunk.
void validate_m11_containers(const Chunk& chunk);

}  // namespace alphashape::docxml::sidecar
