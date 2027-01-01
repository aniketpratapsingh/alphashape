#pragma once

// Chunk: the unit that owns every per-stage container.
//
// The container set is the `chunk` subtree of doc.xml, cross-checked against
// the public Python Chunk property list. v0 fills cameras,
// sensors, frames and tie points; the remaining containers are declared so the
// serialised schema is complete from the first release and we never have to
// migrate a project format.

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "base/io/scratch_dir.hpp"
#include "common/core/assets.hpp"
#include "common/core/depth_map_store.hpp"
#include "common/core/groups.hpp"
#include "common/core/marker.hpp"
#include "common/core/mask.hpp"
#include "common/core/reference_settings.hpp"
#include "common/core/run_length_labels.hpp"
#include "common/core/scalebar.hpp"
#include "common/core/shapes.hpp"
#include "common/core/trajectory.hpp"
#include "common/core/types.hpp"
#include "image/image.hpp"
#include "model/cloud/cleaning.hpp"
#include "model/mesh/mesh.hpp"
#include "model/mesh/point_cloud.hpp"
#include "model/raster/geo_raster.hpp"
#include "model/raster/tiled_raster_store.hpp"

namespace alphashape {

class Frame;

/// The image-record container. Holds the keypoint sets produced by detection.
/// Named after the `tie_points` container, whose `point_cloud.zip`
/// payload (.kpt/.ids/tracks.ply) is its serialised form.
struct TiePoints {
    /// Keypoints and descriptors per camera.
    std::vector<KeypointSet> keypoint_sets;

    /// Verified pairwise matches (MatchPhotos), sorted by (camera_a, camera_b).
    std::vector<PairMatches> matches;

    /// Tracks built from `matches` by transitive closure (MatchPhotos).
    std::vector<Track> tracks;

    KeypointSet* find_by_camera(std::int32_t camera_id);
    const KeypointSet* find_by_camera(std::int32_t camera_id) const;

    std::size_t total_keypoints() const;

    bool operator==(const TiePoints& other) const {
        return keypoint_sets == other.keypoint_sets && matches == other.matches &&
               tracks == other.tracks;
    }
};

/// Depth map container: one depth estimate per pixel of a (possibly
/// downscaled) camera image, produced by the dense-stereo stage.
///
/// DEPTH SEMANTICS: a depth value is the distance from the camera centre along
/// the pixel's UNIT bearing, in chunk-local units — NOT the camera-frame Z
/// coordinate. `depths[i]` is the depth at depth-map pixel i = (u', v') in
/// row-major order; the full-resolution pixel is (u' * downscale, v' * downscale)
/// and the ray through it is `Calibration::unproject(full_pixel)`. Reconstruct
/// the chunk-local point the same way for frame and fisheye sensors:
///
///     ray  = calibration.unproject({u' * downscale + 0.5, v' * downscale + 0.5})
///     p_cam = depth * ray                       // camera frame
///     p_chunk = R^T * (p_cam - t)               // R, t from the camera pose
///
/// Recovering X_cam = depth * ray (rather than reading a stored Z) is what
/// makes the container valid for fisheye cameras, where a "Z" has no single
/// meaning across the field of view.
struct DepthMap {
    std::int32_t camera_id = -1;   ///< the camera this map belongs to
    int width = 0;                 ///< depth-map resolution, = full image / downscale
    int height = 0;
    int downscale = 1;             ///< power of two; full-res u = depth-map u' * downscale

    /// width * height, row-major. -1.0f is the sentinel for "no depth".
    std::vector<float> depths;
    /// Empty, or 3 * width * height: unit normals in the camera frame, each
    /// facing the camera (oriented so the surface normal points toward it).
    std::vector<float> normals;
    /// Empty, or width * height: per-pixel confidence / support weight.
    std::vector<float> confidence;
    /// Empty, or width * height: per-pixel provenance bits (kDepthMeasured /
    /// kDepthRepaired below). Empty means "every valid pixel was measured",
    /// which is what a map built before the repair pass existed means, so an
    /// empty vector costs nothing to carry and needs no migration. A flag, not a
    /// confidence value, because a MEASURED pixel may legitimately carry any
    /// confidence including 0 (a filter that keeps a pixel with no supporting
    /// neighbour), so confidence cannot distinguish "measured" from "synthetic".
    std::vector<std::uint8_t> flags;

    /// The cross-view filter this map has been through: -1 when it has not been
    /// filtered at all (a map checkpointed by a cancelled run, or one that
    /// never reached the filter stage), otherwise the FilterMode's enumerator
    /// (0 disabled, 1 mild, 2 moderate, 3 aggressive). A map is reused as-is
    /// only when this already equals the mode the run asked for; anything else
    /// is filtered again, because the filter is not idempotent (each repetition
    /// erodes support at the boundaries) and because a run that asked for
    /// "aggressive" must not silently return "mild" maps.
    int filter_mode = -1;

    /// Hash of everything this map was derived from: the reference camera's
    /// pose and the sensor calibration, the downscale, AND the whole
    /// neighbourhood (neighbour ids, their poses and calibrations, the depth
    /// range, the reference image file and the PatchMatch settings). See
    /// depth_map_fingerprint(). A later BuildDepthMaps run reuses a map only
    /// when this matches the chunk's current geometry, so re-aligning ANY
    /// camera invalidates every map that used it as a neighbour, and a
    /// re-calibration invalidates every map on that sensor. 0 means "unknown"
    /// — written by a build that did not record one — and such a map is never
    /// reused.
    std::uint64_t alignment_fingerprint = 0;

    bool operator==(const DepthMap& other) const {
        return camera_id == other.camera_id && width == other.width &&
               height == other.height && downscale == other.downscale &&
               depths == other.depths && normals == other.normals &&
               confidence == other.confidence && flags == other.flags &&
               filter_mode == other.filter_mode &&
               alignment_fingerprint == other.alignment_fingerprint;
    }
};

/// DepthMap::flags bits. `flags` is empty when no pixel is special; where it is
/// present, bit 0 set means "this valid pixel came from the post-filter repair
/// pass, not from the search", and clear means measured. Later stages use it to
/// keep a repaired pixel from outvoting a measured one.
constexpr std::uint8_t kDepthRepairedFlag = 1U;

/// Deterministic hash of everything a depth map depends on besides the image
/// pixels: the camera's world->camera pose, the sensor calibration and the
/// working downscale; and, through the optional `context`, the whole
/// NEIGHBOURHOOD the map was estimated from — the neighbour camera ids (sorted),
/// each neighbour's pose and calibration, the depth range, the reference image
/// the pixels came from and the PatchMatch settings that shape the result.
///
/// A map is a function of its reference camera AND its neighbourhood: moving a
/// camera changes every map that used it as a neighbour, not only its own. Two
/// runs that would produce the same map have the same fingerprint; a
/// re-aligned camera, a re-calibrated sensor, a different neighbour set or a
/// different search configuration does not. A film camera's per-scan
/// film_transform and its sensor's normalised frame are folded in too, so
/// re-fitting fiducials invalidates the map. Never returns 0, which is reserved
/// for "no fingerprint recorded".
///
/// `context` is null for a bare "camera identity" hash (the older, narrower
/// fingerprint); TaskDepthMapFingerprint in build_depth_maps_task.hpp is what
/// the task actually stamps, because only the task knows the neighbourhood.
struct DepthMapFingerprintContext {
    int max_neighbors = 0;
    /// Neighbour camera ids, sorted ascending. Order matters to the caller but
    /// NOT to the hash: it sorts its own copy so a select_views tie ordering
    /// cannot masquerade as a geometric change.
    std::vector<std::int32_t> neighbour_ids;
    /// Sorted parallel data for `neighbour_ids`: pose (16 doubles row-major) and
    /// the sensor calibration. Same order, same size.
    std::vector<Transform> neighbour_poses;
    std::vector<Calibration> neighbour_calibrations;
    double depth_min = 0.0;
    double depth_max = 0.0;
    /// Resolved reference-image path (empty when unknown), with size and mtime
    /// when cheap: 0 means "not stat-able" and is folded as 0, consistently.
    std::string image_path;
    std::uint64_t image_size = 0;
    std::int64_t image_mtime = 0;
    int window_radius = 0;
    int window_step = 0;
    int iterations = 0;
    /// Coarse-to-fine: the number of levels the map's search actually ran at,
    /// resolved from the request and the working image size (1 = no pyramid).
    /// Folded only when it exceeds 1, so a map built before the pyramid existed
    /// -- which recorded nothing here (0), i.e. the flat search -- is still
    /// reused by a run that resolves to a single level.
    int pyramid_levels = 1;
    /// Photometric cost the search minimised (stereo::CostType as an int: 0 =
    /// zncc, 1 = census). Folded only when non-zero, so a map built before the
    /// cost became selectable -- which ran the only cost there was, zncc -- is
    /// still reused by a zncc run.
    int cost_type = 0;
    /// The EFFECTIVE max_cost the run applied (the caller's value, or the cost
    /// type's default once resolved). The final cut decides which pixels keep a
    /// depth, so two runs that differ only here hold different maps. Folded only
    /// when it is not the historical zncc default (0.5), so every map built
    /// before the cut became configurable -- all of them zncc at 0.5 -- is still
    /// reused by a zncc run that leaves the default alone.
    double max_cost = 0.5;
    /// Multi-view aggregation: the mean of the best_k smallest per-neighbour
    /// costs, 0 meaning the historical ceil(n/2). Folded only when non-zero, so
    /// a map built before the field became selectable still matches a default
    /// run.
    int best_k = 0;
    /// Q2 adaptive min+margin width on the cost's interval, 0 = the plain mean
    /// of the best k. Folded only when non-zero, so every map built before the
    /// option existed still matches a default run.
    double cost_margin = 0.0;
    /// Flat-window gate, an intensity stddev on [0, 1]. Folded only when it is
    /// not the historical 1/255, for the same reason as max_cost.
    double min_texture_stddev = 1.0 / 255.0;
    std::uint64_t seed = 0;
};

std::uint64_t depth_map_fingerprint(const Camera& camera, const Sensor& sensor, int downscale,
                                    const DepthMapFingerprintContext* context = nullptr);

/// Fold one more value into a fingerprint built by depth_map_fingerprint(): the
/// same splitmix64 mixing the fingerprint itself uses, so a caller that knows
/// extra inputs (the task's neighbourhood) can extend it portably and
/// reproducibly across platforms. Exposed for that one use; not a general hash.
std::uint64_t depth_map_fingerprint_fold_double(std::uint64_t h, double value);
std::uint64_t depth_map_fingerprint_fold_int(std::uint64_t h, std::int64_t value);
std::uint64_t depth_map_fingerprint_fold_string(std::uint64_t h, const std::string& text);
/// The seed depth_map_fingerprint() starts from, for a caller that builds one
/// itself (the task folds in a chunk's camera geometry before the per-map part).
std::uint64_t depth_map_fingerprint_seed();

/// Bookkeeping stored in a depth-map set's `meta` (keys "depth/revision",
/// "depth/camera_count", "depth/params_hash", "depth/created"), so it rides the
/// existing per-asset metadata in the project file. A set saved before this
/// existed has none of the keys: `stamped` is false, `revision` and
/// `params_hash` are 0 and `camera_count` falls back to the number of maps.
struct DepthMapSetInfo {
    bool stamped = false;
    std::int64_t revision = 0;      ///< 1 on creation, +1 each time the set is replaced
    std::int64_t camera_count = 0;  ///< cameras that have a map in the set
    std::uint64_t params_hash = 0;  ///< FNV-1a over the run's depth parameters; 0 = unknown
    std::string created;            ///< UTC, ISO 8601, e.g. 2026-12-06T10:15:00Z
};

// PointCloud and Mesh are declared in `alphashape_model` (model/mesh/) and
// included above, so the meshing library can consume geometry without
// depending on common/. Their container slots on Chunk are below.

/// Georeferenced elevation model (DEM). The raster's heights are in
/// the plane frame's height unit (ellipsoidal metres for a georeferenced chunk,
/// chunk-local units when unreferenced); `crs` records which coordinate system
/// that grid is expressed in (the local engineering CRS when the chunk is
/// unreferenced).
///
/// Persisted in the project file as a float GeoTIFF side file ("elevation/
/// dem.tif") plus an <elevation> element in doc.xml; exposed to Python as
/// Chunk.elevation (see python/bindings/module.cpp).
///
/// `epsg` is the legacy field. It is kept as a compatibility accessor pair
/// (`epsg`/`set_epsg`) over `crs`, so a reader of an EPSG-only project and the
/// Python `elevation.epsg` property both keep working; the grid's identity is
/// `crs`.
struct Elevation {
    GeoRaster<float> raster;   ///< heights; single channel
    /// Optional out-of-core backing. When set, `raster.data` is empty and the
    /// heights live in this tiled store on disk; `raster.grid` still describes
    /// the full grid. Consumers read a window with read_window() or materialise
    /// the whole grid with materialise(). A DEM that fits in memory leaves this
    /// null and keeps its bytes in `raster.data` exactly as before.
    std::shared_ptr<TiledRasterStore<float>> store;
    /// The scratch tree the store's tiles live under. Owned here so the files
    /// survive as long as the asset and are removed when it is destroyed. Null
    /// for an in-memory DEM.
    std::shared_ptr<ScratchDir> store_scratch;
    /// The CRS the grid is in; the local engineering frame when unreferenced.
    CRS crs;
    float nodata = -32767.0F;  ///< sentinel written for unmeasured cells
    std::string source;        ///< "point_cloud" | "model" | "depth_maps"
    /// The interpolation mode the DEM was built with: "disabled", "enabled"
    /// (fill holes inside the cameras' ground footprints) or "extrapolated"
    /// (fill every hole). Empty for an old project. Recorded for reporting and
    /// for a caller that wants to gate on the support mask (see
    /// ortho::OrthoSupport); the BuildOrthomosaic task does not clip to it.
    std::string interpolation;
    /// Per-cell SUPPORT mask, width*height cells: 1 = measured (a real dense
    /// sample) or interpolated inside the measured area, 0 = extrapolated
    /// beyond it by the hole fill. Empty means "every valid cell supported" (an
    /// old project, or a source with no fill), so it needs no migration. Kept
    /// in the project and its sidecar for reporting and future use; the
    /// BuildOrthomosaic task does not clip the ortho to it (see
    /// ortho::OrthoSupport).
    std::vector<std::uint8_t> support;
    /// Per-cell EDITED mask, width*height cells: 1 = the cell was written by a
    /// DEM edit (patch fill, erase, clip), so DemUpdate leaves it alone unless
    /// asked to overwrite patches. Empty means "no cell was edited"; it is
    /// allocated by the first edit and persisted in the project only when set,
    /// so a project that never edits a DEM keeps its bytes.
    std::vector<std::uint8_t> edited;
    /// Cache for full_raster() on a store-backed DEM. Mutable so the const
    /// accessor can fill it; empty for an in-memory DEM.
    mutable std::shared_ptr<GeoRaster<float>> materialised_cache;

    /// EPSG code of `crs` (0 for the local frame or a custom CRS).
    int epsg() const { return crs.epsg; }
    /// Set `crs` from an EPSG code (0 = local). A bare code carries no WKT.
    void set_epsg(int code) { crs = CRS{}; crs.epsg = code; }

    /// True when the heights live in the out-of-core store rather than
    /// `raster.data`.
    bool store_backed() const { return store != nullptr; }

    /// Read a window of `w` x `h` cells whose top-left cell is (x0, y0) into
    /// `out` (row-major, w*h samples). Pixels outside the grid read as `nodata`.
    /// Works whether the DEM is in memory or store-backed, so a consumer can
    /// use it unconditionally. Throws ValueError for a non-positive window.
    void read_window(int x0, int y0, int w, int h, float* out) const;

    /// The whole grid as a GeoRaster. For an in-memory DEM this is a copy of
    /// `raster`; for a store-backed DEM it materialises every tile (logging a
    /// warning with the size, since that defeats the out-of-core path). Use
    /// read_window() where a window suffices.
    GeoRaster<float> materialise() const;

    /// How many times a store-backed DEM was materialised into memory by
    /// materialise() (which full_raster() and ensure_in_memory() go through)
    /// since the process started or reset_materialise_count() was last called.
    /// Test and diagnostics only: a consumer that is meant to stay windowed is
    /// asserted to leave it unchanged.
    static std::uint64_t materialise_count();
    static void reset_materialise_count();

    /// A reference to the full grid, materialising a store-backed DEM into an
    /// internal cache on first call (and logging a warning with the size). This
    /// is the accessor a consumer that truly needs the whole grid uses; it keeps
    /// every existing reader working on a store-backed DEM. The reference is
    /// valid for the lifetime of this Elevation.
    const GeoRaster<float>& full_raster() const;

    /// Convert a store-backed DEM to an in-memory one: materialise the grid into
    /// `raster` and drop the store. A no-op for an in-memory DEM. An edit path
    /// calls this before mutating cells, so the edit works on `raster` exactly
    /// as it always has.
    void ensure_in_memory();

    bool empty() const { return raster.empty() && store == nullptr; }

    bool operator==(const Elevation& other) const;
};

/// Orthomosaic (true orthophoto). The raster holds four channels
/// (RGBA); alpha 255 marks a cell that at least one camera observed, alpha 0 is
/// nodata. `labels` records, per cell, the id of the source camera in
/// `Chunk::cameras()` (the seamline labelling), or -1 where no camera covers the
/// cell. `crs` is the coordinate system of the grid the same way
/// `Elevation::crs` is.
///
/// Persisted in the project file as an RGBA u8 GeoTIFF side file
/// ("orthomosaic/ortho.tif") plus an "AOL1" labels sidecar and an
/// <orthomosaic> element in doc.xml; exposed to Python as Chunk.orthomosaic.
struct Orthomosaic {
    GeoRaster<std::uint8_t> raster;   ///< RGBA, 4 channels; alpha 0 = nodata
    /// Optional out-of-core backing for the RGBA raster. When set, `raster.data`
    /// is empty and the pixels live in this tiled store on disk; `raster.grid`
    /// and `raster.channels` still describe the full grid. Consumers read a
    /// window with read_window() or take the whole grid with full_raster() /
    /// materialise(). An orthomosaic that fits in memory leaves this null and
    /// keeps its bytes in `raster.data` exactly as before.
    std::shared_ptr<TiledRasterStore<std::uint8_t>> store;
    /// The scratch tree the store's tiles live under; owned here so the files
    /// survive as long as the asset. Null for an in-memory orthomosaic.
    std::shared_ptr<ScratchDir> store_scratch;
    /// Cache for full_raster() on a store-backed orthomosaic.
    mutable std::shared_ptr<GeoRaster<std::uint8_t>> materialised_cache;
    /// The CRS the grid is in; the local engineering frame when unreferenced.
    CRS crs;
    /// Per-cell source camera id, -1 = none. Stored as per-row runs: the seam
    /// labels are piecewise constant over large regions, so a native-resolution
    /// grid costs a fraction of the 4 B/cell a dense vector would.
    RunLengthLabels labels;
    std::string surface;              ///< "elevation" | "model"
    /// Optional 16-bit spectral bands, one single-channel plane per band on the
    /// same grid as `raster`. Empty for an ordinary RGB/grey orthomosaic, which
    /// is the default and keeps every existing product byte-identical. Filled
    /// only by a BuildOrthomosaic run with `multiband` set on multiband TIFF
    /// cameras; persisted only when non-empty.
    std::vector<GeoRaster<std::uint16_t>> bands;

    /// Number of stored spectral bands (0 for an ordinary orthomosaic).
    int band_count() const { return static_cast<int>(bands.size()); }

    /// EPSG code of `crs` (0 for the local frame or a custom CRS).
    int epsg() const { return crs.epsg; }
    /// Set `crs` from an EPSG code (0 = local). A bare code carries no WKT.
    void set_epsg(int code) { crs = CRS{}; crs.epsg = code; }

    /// True when the RGBA pixels live in the out-of-core store rather than in
    /// `raster.data`.
    bool store_backed() const { return store != nullptr; }

    /// Read a window of `w` x `h` cells whose top-left cell is (x0, y0) into
    /// `out` (row-major, RGBA interleaved, w*h*4 samples). Cells outside the
    /// grid read as 0 (transparent). Works for both backings.
    void read_window(int x0, int y0, int w, int h, std::uint8_t* out) const;

    /// The whole RGBA grid as a GeoRaster. For an in-memory orthomosaic this is
    /// a copy of `raster`; for a store-backed one it materialises every tile and
    /// logs a warning with the size (a windowed read would avoid it).
    GeoRaster<std::uint8_t> materialise() const;

    /// How many times a store-backed orthomosaic was materialised into memory
    /// by materialise() (which full_raster() and ensure_in_memory() go through)
    /// since the process started or reset_materialise_count() was last called.
    /// Diagnostics and tests only.
    static std::uint64_t materialise_count();
    static void reset_materialise_count();

    /// A reference to the whole RGBA grid, materialising a store-backed
    /// orthomosaic into an internal cache on the first call (with the same
    /// warning). Valid for the lifetime of this object.
    const GeoRaster<std::uint8_t>& full_raster() const;

    /// Convert a store-backed orthomosaic to an in-memory one: materialise the
    /// grid into `raster` and drop the store. A no-op for an in-memory one. An
    /// edit path calls this before mutating pixels.
    void ensure_in_memory();

    bool empty() const { return raster.empty() && store == nullptr; }

    bool operator==(const Orthomosaic& other) const;
};

/// A chunk: cameras, their sensors, the input frames, and every derived product.
class Chunk {
public:
    Chunk() = default;
    explicit Chunk(std::string label);

    std::int32_t id() const { return id_; }
    void set_id(std::int32_t id) { id_ = id; }

    const std::string& label() const { return label_; }
    void set_label(std::string label) { label_ = std::move(label); }

    // -- chunk-local object ids -------------------------------------------
    /// The id the next `allocate_id()` call will return. Every object in a
    /// chunk (marker, scalebar, group, shape, trajectory, asset, ...) draws
    /// from this single counter, so ids are unique across all containers.
    std::int32_t next_id() const { return next_id_; }

    /// Allocate and return a fresh chunk-local id. Ids are never reused, even
    /// after the object is removed.
    std::int32_t allocate_id() { return next_id_++; }

    /// Make the counter at least `id + 1`. Used when restoring a project so
    /// freshly allocated ids never collide with restored ones.
    void reserve_id(std::int32_t id) {
        if (id >= next_id_) {
            next_id_ = id + 1;
        }
    }

    /// Restore the counter verbatim. Project load uses this so a chunk whose
    /// ids are not contiguous keeps its exact allocator state; prefer
    /// `reserve_id` everywhere else.
    void set_next_id(std::int32_t id) { next_id_ = id; }

    // -- containers (populated in v0) --------------------------------------
    std::vector<Sensor>& sensors() { return sensors_; }
    const std::vector<Sensor>& sensors() const { return sensors_; }

    std::vector<Camera>& cameras() { return cameras_; }
    const std::vector<Camera>& cameras() const { return cameras_; }

    std::vector<std::shared_ptr<Frame>>& frames() { return frames_; }
    const std::vector<std::shared_ptr<Frame>>& frames() const { return frames_; }

    TiePoints& tie_points() {
        ensure_tie_points();
        return tie_points_;
    }
    const TiePoints& tie_points() const {
        ensure_tie_points();
        return tie_points_;
    }

    // -- lazily loaded payloads --------------------------------------------
    // A project opened from disk leaves its heavy payloads (tie points, depth
    // maps, dense clouds, meshes with their textures, DEMs, orthomosaics, tiled
    // models) in the archive. Every accessor above and below that can reach one
    // decodes it first, so callers never see the difference. The *_unloaded()
    // views return the container WITHOUT decoding: a slot may then be pending()
    // and its payload is an empty placeholder. Only the project reader and
    // writer use them, to describe a payload that was never decoded.
    TiePoints& tie_points_unloaded() { return tie_points_; }
    const TiePoints& tie_points_unloaded() const { return tie_points_; }
    const std::shared_ptr<LazyAsset>& tie_points_lazy() const { return tie_points_lazy_; }
    void set_tie_points_lazy(std::shared_ptr<LazyAsset> lazy) {
        tie_points_lazy_ = std::move(lazy);
    }
    bool tie_points_pending() const {
        return tie_points_lazy_ != nullptr && !tie_points_lazy_->loaded();
    }

    // -- multi-instance asset containers -----------------------------------
    // Every kind is kept sorted by id with unique ids drawn from allocate_id().
    // Exactly one asset per kind is "active": the one the legacy single-slot
    // accessors below return. The active id is -1 iff the vector is empty.

    std::vector<PointCloudAsset>& point_clouds() {
        ensure_all_loaded(point_clouds_);
        return point_clouds_;
    }
    const std::vector<PointCloudAsset>& point_clouds() const {
        ensure_all_loaded(point_clouds_);
        return point_clouds_;
    }
    std::vector<PointCloudAsset>& point_clouds_unloaded() { return point_clouds_; }
    const std::vector<PointCloudAsset>& point_clouds_unloaded() const { return point_clouds_; }
    std::int32_t active_point_cloud_id() const { return active_point_cloud_id_; }
    void set_active_point_cloud_id(std::int32_t id) { active_point_cloud_id_ = id; }

    std::vector<ModelAsset>& models() {
        ensure_all_loaded(models_);
        return models_;
    }
    const std::vector<ModelAsset>& models() const {
        ensure_all_loaded(models_);
        return models_;
    }
    std::vector<ModelAsset>& models_unloaded() { return models_; }
    const std::vector<ModelAsset>& models_unloaded() const { return models_; }
    std::int32_t active_model_id() const { return active_model_id_; }
    void set_active_model_id(std::int32_t id) { active_model_id_ = id; }

    std::vector<DepthMapsAsset>& depth_map_sets() {
        ensure_all_loaded(depth_map_sets_);
        return depth_map_sets_;
    }
    const std::vector<DepthMapsAsset>& depth_map_sets() const {
        ensure_all_loaded(depth_map_sets_);
        return depth_map_sets_;
    }
    std::vector<DepthMapsAsset>& depth_map_sets_unloaded() { return depth_map_sets_; }
    const std::vector<DepthMapsAsset>& depth_map_sets_unloaded() const {
        return depth_map_sets_;
    }
    std::int32_t active_depth_maps_id() const { return active_depth_maps_id_; }
    void set_active_depth_maps_id(std::int32_t id) { active_depth_maps_id_ = id; }

    /// A store-backed depth-map set, when the active set was loaded from a
    /// store rather than the in-memory sidecar. Null for the ordinary in-memory
    /// path. A store-backed set keeps its maps on disk; depth_maps() stays
    /// empty for it, and consumers that can stream should prefer the store.
    const std::shared_ptr<const DepthMapStore>& depth_map_store() const {
        return depth_map_store_;
    }
    void set_depth_map_store(std::shared_ptr<const DepthMapStore> store) {
        depth_map_store_ = std::move(store);
    }

    std::vector<ElevationAsset>& elevations() {
        ensure_all_loaded(elevations_);
        return elevations_;
    }
    const std::vector<ElevationAsset>& elevations() const {
        ensure_all_loaded(elevations_);
        return elevations_;
    }
    std::vector<ElevationAsset>& elevations_unloaded() { return elevations_; }
    const std::vector<ElevationAsset>& elevations_unloaded() const { return elevations_; }
    std::int32_t active_elevation_id() const { return active_elevation_id_; }
    void set_active_elevation_id(std::int32_t id) { active_elevation_id_ = id; }

    std::vector<OrthomosaicAsset>& orthomosaics() {
        ensure_all_loaded(orthomosaics_);
        return orthomosaics_;
    }
    const std::vector<OrthomosaicAsset>& orthomosaics() const {
        ensure_all_loaded(orthomosaics_);
        return orthomosaics_;
    }
    std::vector<OrthomosaicAsset>& orthomosaics_unloaded() { return orthomosaics_; }
    const std::vector<OrthomosaicAsset>& orthomosaics_unloaded() const {
        return orthomosaics_;
    }
    std::int32_t active_orthomosaic_id() const { return active_orthomosaic_id_; }
    void set_active_orthomosaic_id(std::int32_t id) {
        active_orthomosaic_id_ = id;
    }

    /// Append a new asset of this kind (allocating a fresh id from the shared
    /// counter), make it active, and return it. An empty `label` means
    /// "<Kind> <n>" with the smallest unused n, e.g. "Elevation 1".
    PointCloudAsset& add_point_cloud(std::string label = "");
    ModelAsset& add_model(std::string label = "");
    DepthMapsAsset& add_depth_maps(std::string label = "");
    ElevationAsset& add_elevation(std::string label = "");
    OrthomosaicAsset& add_orthomosaic(std::string label = "");

    // -- per-slot access ---------------------------------------------------
    // The whole-vector accessors above decode every slot of a kind. These decode
    // only the slot asked for, so a command that reads one DEM does not pay for
    // every DEM in the chunk. Each returns nullptr when no slot has that id
    // (-1 never matches); the active_*_slot() forms follow the active id.
    PointCloudAsset* point_cloud_slot(std::int32_t id);
    const PointCloudAsset* point_cloud_slot(std::int32_t id) const;
    DepthMapsAsset* depth_maps_slot(std::int32_t id);
    const DepthMapsAsset* depth_maps_slot(std::int32_t id) const;
    ModelAsset* model_slot(std::int32_t id);
    const ModelAsset* model_slot(std::int32_t id) const;
    ElevationAsset* elevation_slot(std::int32_t id);
    const ElevationAsset* elevation_slot(std::int32_t id) const;
    OrthomosaicAsset* orthomosaic_slot(std::int32_t id);
    const OrthomosaicAsset* orthomosaic_slot(std::int32_t id) const;
    TiledModelAsset* tiled_model_slot(std::int32_t id);
    const TiledModelAsset* tiled_model_slot(std::int32_t id) const;

    PointCloudAsset* active_point_cloud_slot() { return point_cloud_slot(active_point_cloud_id_); }
    const PointCloudAsset* active_point_cloud_slot() const {
        return point_cloud_slot(active_point_cloud_id_);
    }
    DepthMapsAsset* active_depth_maps_slot() { return depth_maps_slot(active_depth_maps_id_); }
    const DepthMapsAsset* active_depth_maps_slot() const {
        return depth_maps_slot(active_depth_maps_id_);
    }
    ElevationAsset* active_elevation_slot() { return elevation_slot(active_elevation_id_); }
    const ElevationAsset* active_elevation_slot() const {
        return elevation_slot(active_elevation_id_);
    }
    OrthomosaicAsset* active_orthomosaic_slot() {
        return orthomosaic_slot(active_orthomosaic_id_);
    }
    const OrthomosaicAsset* active_orthomosaic_slot() const {
        return orthomosaic_slot(active_orthomosaic_id_);
    }

    // -- legacy single-slot accessors (return the ACTIVE asset) ------------
    // Signatures are unchanged so existing call sites keep compiling. When the
    // container is empty the const overload returns a shared empty singleton;
    // the non-const overload lazily creates a first asset (allocating an id and
    // making it active), so `chunk.point_cloud() = ...` still works. A slot whose
    // payload pointer was cleared (validate() reports it) reads as empty through
    // the const overload and gets a fresh empty payload through the non-const one.

    std::vector<DepthMap>& depth_maps();
    const std::vector<DepthMap>& depth_maps() const;

    PointCloud& point_cloud();
    const PointCloud& point_cloud() const;

    /// The points the last CompactPointCloud removed, or null. Held in memory only
    /// (not saved with the project); RestorePoints uses it while the cloud it was
    /// made for is still the active one.
    const std::shared_ptr<const cloud::CompactionRecord>& compaction_record() const {
        return compaction_record_;
    }
    void set_compaction_record(std::shared_ptr<const cloud::CompactionRecord> record) {
        compaction_record_ = std::move(record);
    }

    Mesh& model();
    const Mesh& model() const;

    /// Texture pages for the ACTIVE model. Page 0 only for now:
    /// the mesh's uv_faces index the single page baked by the texturing stage,
    /// so every UV in [0,1]^2 addresses model_textures()[0]. Declared as a
    /// vector so multi-page atlases need no format migration later.
    ///
    /// Both accessors compose any disk-backed page into memory first (with a
    /// logged size warning), so they always return whole images. A consumer that
    /// can work page by page reads active_model_slot()->texture_page(i) instead.
    std::vector<Image>& model_textures();
    const std::vector<Image>& model_textures() const;

    /// The ACTIVE model's slot, or nullptr when there is none. Gives access to
    /// the disk-backed texture pages without materialising them.
    ModelAsset* active_model_slot();
    const ModelAsset* active_model_slot() const;

    /// Number of texture pages of the ACTIVE model, counting disk-backed ones,
    /// without composing any of them.
    std::size_t model_texture_page_count() const;

    /// Remove every texture page of the ACTIVE model, disk-backed ones included,
    /// without composing them first.
    void drop_model_textures();

    /// Normal / occlusion / displacement maps of the ACTIVE model, one entry per
    /// kind, each with one page per colour page. Empty when none were baked.
    std::vector<TextureMap>& model_texture_maps();
    const std::vector<TextureMap>& model_texture_maps() const;

    Elevation& elevation();
    const Elevation& elevation() const;

    Orthomosaic& orthomosaic();
    const Orthomosaic& orthomosaic() const;

    // -- multi-instance containers (in memory; persisted on disk) ----
    // Each is kept sorted by id with unique ids; ids come from allocate_id().
    std::vector<Marker>& markers() { return markers_; }
    const std::vector<Marker>& markers() const { return markers_; }

    std::vector<MarkerGroup>& marker_groups() { return marker_groups_; }
    const std::vector<MarkerGroup>& marker_groups() const { return marker_groups_; }

    /// Groups of model assets (members are model ids; `ModelAsset::group_id`
    /// is the back-reference). Sorted by id; ids come from allocate_id().
    std::vector<ModelGroup>& model_groups() { return model_groups_; }
    const std::vector<ModelGroup>& model_groups() const { return model_groups_; }

    std::vector<Scalebar>& scalebars() { return scalebars_; }
    const std::vector<Scalebar>& scalebars() const { return scalebars_; }

    std::vector<CameraGroup>& camera_groups() { return camera_groups_; }
    const std::vector<CameraGroup>& camera_groups() const { return camera_groups_; }

    /// Camera components recorded by a hierarchical alignment (saved with the project;
    /// empty after a default alignment). Sorted by id.
    std::vector<Component>& components() { return components_; }
    const std::vector<Component>& components() const { return components_; }

    /// One mask per camera; keyed by `Mask::camera_id`, sorted by it.
    std::vector<Mask>& masks() { return masks_; }
    const std::vector<Mask>& masks() const { return masks_; }

    /// The mask of `camera_id`, or nullptr.
    const Mask* find_mask(std::int32_t camera_id) const;
    Mask* find_mask(std::int32_t camera_id);
    /// Insert or replace the mask of `mask.camera_id`, keeping `masks()` sorted.
    /// Recomputes `coverage` and sets `revision` to one more than the larger of
    /// the stored and the incoming revision. Throws ValueError on an invalid
    /// bitmap.
    void set_mask(Mask mask);
    /// Remove a camera's mask; false when it had none.
    bool remove_mask(std::int32_t camera_id);

    Shapes& shapes() { return shapes_; }
    const Shapes& shapes() const { return shapes_; }

    std::vector<Trajectory>& trajectories() { return trajectories_; }
    const std::vector<Trajectory>& trajectories() const { return trajectories_; }

    /// The single panorama slot (360 imagery); nullopt until one is added.
    std::optional<PanoramaAsset>& panorama() { return panorama_; }
    const std::optional<PanoramaAsset>& panorama() const { return panorama_; }

    std::vector<TiledModelAsset>& tiled_models() {
        ensure_all_loaded(tiled_models_);
        return tiled_models_;
    }
    const std::vector<TiledModelAsset>& tiled_models() const {
        ensure_all_loaded(tiled_models_);
        return tiled_models_;
    }
    std::vector<TiledModelAsset>& tiled_models_unloaded() { return tiled_models_; }
    const std::vector<TiledModelAsset>& tiled_models_unloaded() const {
        return tiled_models_;
    }

    /// Id of the tiled model shown by default, or -1 when there is none.
    /// Invariant: -1 iff `tiled_models()` is empty; otherwise it names an
    /// existing asset.
    std::int32_t active_tiled_model_id() const { return active_tiled_model_id_; }
    void set_active_tiled_model_id(std::int32_t id) { active_tiled_model_id_ = id; }

    // -- validation ---------------------------------------------------------
    /// Structural invariants. Returns one human-readable message per
    /// violation; an empty vector means the chunk is valid. This is a
    /// read-only check: it never mutates or repairs the chunk.
    std::vector<std::string> validate() const;
    bool is_valid() const { return validate().empty(); }

    // -- document-level attributes ----------------------------------------
    Region& region() { return region_; }
    const Region& region() const { return region_; }

    Transform& transform() { return transform_; }
    const Transform& transform() const { return transform_; }

    /// Chunk-level observation accuracies used by georeferencing.
    /// Plain data on the chunk; edits go through the undoable command when a
    /// stack entry is wanted.
    ReferenceSettings reference_settings() const { return reference_settings_; }
    void set_reference_settings(const ReferenceSettings& settings) {
        reference_settings_ = settings;
    }

    Meta& meta() { return meta_; }
    const Meta& meta() const { return meta_; }

    /// The chunk's coordinate reference system, as the engine type.
    /// @throws ValueError when the stored DTO cannot be parsed (a corrupt
    /// project); the DTO accessors below never throw.
    crs::CoordinateSystem coordinate_system() const;
    /// Replace the CRS from the engine type. Does NOT transform any data:
    /// assignment only relabels the chunk.
    void set_coordinate_system(const crs::CoordinateSystem& cs);

    /// The project-format DTO (doc.xml `<crs epsg= wkt=/>`). Kept for the
    /// readers/writers and for code that only inspects the identifiers; new
    /// code should use coordinate_system(). Deprecated.
    CRS& crs() { return crs_; }
    const CRS& crs() const { return crs_; }

    // -- per-object CRS slots ---------------------------------------------
    //
    // Three independent slots say which CRS an object's numbers are expressed
    // in. `camera_crs` applies to camera references (position and rotation),
    // `marker_crs` to marker references, `world_crs` to chunk-local geometry
    // when it is displayed or exported. Each DEFAULTS to the chunk CRS and is
    // stored only when set explicitly, so an old project (which never had
    // them) reads back as "everything in the chunk CRS" and re-saves
    // byte-identically.
    //
    // Setting a slot never transforms anything: it relabels which CRS the
    // numbers are read in. Converting the data to a new CRS is a separate,
    // explicit step.

    /// The explicitly set camera-reference CRS, if any.
    const std::optional<CRS>& explicit_camera_crs() const { return camera_crs_; }
    /// The effective camera CRS: the explicit slot when set, else `crs()`.
    CRS camera_crs() const { return camera_crs_.has_value() ? *camera_crs_ : crs_; }
    /// Set the slot explicitly. Does NOT convert any reference.
    void set_camera_crs(const CRS& value) { camera_crs_ = value; }
    /// Drop the explicit slot so it follows `crs()` again.
    void clear_camera_crs() { camera_crs_.reset(); }

    /// The explicitly set marker-reference CRS, if any.
    const std::optional<CRS>& explicit_marker_crs() const { return marker_crs_; }
    CRS marker_crs() const { return marker_crs_.has_value() ? *marker_crs_ : crs_; }
    void set_marker_crs(const CRS& value) { marker_crs_ = value; }
    void clear_marker_crs() { marker_crs_.reset(); }

    /// The explicitly set world CRS (display/export default), if any.
    const std::optional<CRS>& explicit_world_crs() const { return world_crs_; }
    CRS world_crs() const { return world_crs_.has_value() ? *world_crs_ : crs_; }
    void set_world_crs(const CRS& value) { world_crs_ = value; }
    void clear_world_crs() { world_crs_.reset(); }

    /// True when at least one per-object CRS slot is set explicitly, i.e. when
    /// the writer must emit them at all. A chunk with none writes nothing extra.
    bool has_explicit_crs_slots() const {
        return camera_crs_.has_value() || marker_crs_.has_value() || world_crs_.has_value();
    }

    /// Structural comparison, used by the project round-trip test.
    bool operator==(const Chunk& other) const;

    /// Deep-value copy and assignment: AssetSlot::data is a shared_ptr, so a
    /// naive memberwise copy would share asset payloads between the two chunks
    /// and an in-place mutation of one would corrupt the other. The copy
    /// constructor and assignment operator therefore clone every asset payload.
    Chunk(const Chunk& other);
    Chunk& operator=(const Chunk& other);
    Chunk(Chunk&&) noexcept = default;
    Chunk& operator=(Chunk&&) noexcept = default;
    ~Chunk() = default;

private:
    void copy_from(const Chunk& other);

    void ensure_tie_points() const {
        if (tie_points_lazy_ != nullptr) {
            tie_points_lazy_->ensure(const_cast<TiePoints*>(&tie_points_));
        }
    }

    std::int32_t id_ = -1;
    std::string label_;

    std::vector<Sensor> sensors_;
    std::vector<Camera> cameras_;
    std::vector<std::shared_ptr<Frame>> frames_;
    TiePoints tie_points_;
    /// Set while the tie points are still in the project archive (see above).
    std::shared_ptr<LazyAsset> tie_points_lazy_;

    std::vector<PointCloudAsset> point_clouds_;
    std::int32_t active_point_cloud_id_ = -1;
    std::shared_ptr<const cloud::CompactionRecord> compaction_record_;
    std::vector<ModelAsset> models_;
    std::int32_t active_model_id_ = -1;
    std::vector<DepthMapsAsset> depth_map_sets_;
    std::int32_t active_depth_maps_id_ = -1;
    /// Store-backed depth maps, when the active set was loaded from a store.
    /// Shared so a chunk copy shares the (read-only) store rather than copying
    /// its directory. Null on the ordinary in-memory path.
    std::shared_ptr<const DepthMapStore> depth_map_store_;
    std::vector<ElevationAsset> elevations_;
    std::int32_t active_elevation_id_ = -1;
    std::vector<OrthomosaicAsset> orthomosaics_;
    std::int32_t active_orthomosaic_id_ = -1;

    std::int32_t next_id_ = 0;

    std::vector<Marker> markers_;
    std::vector<MarkerGroup> marker_groups_;
    std::vector<ModelGroup> model_groups_;
    std::vector<Scalebar> scalebars_;
    std::vector<CameraGroup> camera_groups_;
    std::vector<Component> components_;
    std::vector<Mask> masks_;
    Shapes shapes_;
    std::vector<Trajectory> trajectories_;
    std::optional<PanoramaAsset> panorama_;
    std::vector<TiledModelAsset> tiled_models_;
    std::int32_t active_tiled_model_id_ = -1;

    Region region_;
    Transform transform_ = Transform::Identity();
    Meta meta_;
    ReferenceSettings reference_settings_;
    CRS crs_;
    /// Per-object CRS slots. Nullopt = follow `crs_`; only an
    /// explicitly set slot is persisted.
    std::optional<CRS> camera_crs_;
    std::optional<CRS> marker_crs_;
    std::optional<CRS> world_crs_;
};

/// Read a depth-map set's bookkeeping out of its meta (see DepthMapSetInfo).
DepthMapSetInfo depth_map_set_info(const DepthMapsAsset& set);

/// Write a set's bookkeeping into its meta. `revision` is 1 for a new set and
/// previous+1 for a replaced one; `created` is kept when non-empty, else now.
void stamp_depth_map_set(DepthMapsAsset& set, std::int64_t revision,
                         std::uint64_t params_hash, const std::string& created = {});

/// The current UTC time as "YYYY-MM-DDTHH:MM:SSZ".
std::string utc_timestamp_now();

/// Staleness of derived assets. A depth-map set, point cloud or model built from
/// cameras whose alignment has since changed no longer matches the geometry; it
/// is marked, never deleted, by setting the asset meta key "stale" to "1". A
/// fresh build produces a new asset (or, for a depth-map set replaced in place,
/// stamp_depth_map_set clears the mark), so the flag lasts until the product is
/// rebuilt. The mark rides the asset's existing meta, so it persists in the
/// project file and needs no format change.
inline constexpr const char* kAssetStaleKey = "stale";

/// True when `meta` carries the stale mark.
bool meta_is_stale(const Meta& meta);

/// Set or clear the stale mark. Clearing removes the key, so a never-stale
/// asset's meta stays byte-identical to one written before this existed.
void set_meta_stale(Meta& meta, bool stale);

/// What mark_derived_stale touched.
struct StaleReport {
    std::size_t depth_map_sets = 0;
    std::size_t point_clouds = 0;
    std::size_t models = 0;
    bool any() const { return depth_map_sets + point_clouds + models != 0; }
};

/// Mark the chunk's derived products stale after an alignment change.
///   * a depth-map set is stale when it holds a map for one of `changed_cameras`
///     (the map was estimated from a pose that is no longer current), or when
///     `everything` is set;
///   * point clouds and models record no per-camera provenance, so any changed
///     camera (or `everything`) marks every one of them.
/// Products that do not exist are simply skipped; nothing is removed.
StaleReport mark_derived_stale(Chunk& chunk, const std::vector<std::int32_t>& changed_cameras,
                               bool everything);

}  // namespace alphashape
