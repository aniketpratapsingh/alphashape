#include "common/core/chunk.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/core/frame.hpp"
#include "model/camera/film_geometry.hpp"

namespace alphashape {

namespace {

/// splitmix64's finaliser: a bijection on 64 bits with good avalanche, used to
/// fold one more value into a running fingerprint.
std::uint64_t mix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

/// Fold one double in by its exact IEEE-754 bit pattern. The project writer
/// emits %.17g, which round-trips every finite double, so a pose read back from
/// a project hashes identically to the one it was written from — and any real
/// change of value changes the bits.
std::uint64_t fold_double(std::uint64_t h, double v) {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &v, sizeof bits);
    return mix64(h ^ bits);
}

std::uint64_t fold_int(std::uint64_t h, std::int64_t v) {
    return mix64(h ^ static_cast<std::uint64_t>(v));
}

/// "<Kind> <n>" with the smallest n >= 1 not already used as an exact label in
/// `existing`. Keeps labels stable when assets are added and removed.
template <class Slot>
std::string default_asset_label(const std::vector<Slot>& existing, const char* kind) {
    for (int n = 1;; ++n) {
        const std::string candidate = std::string(kind) + " " + std::to_string(n);
        bool taken = false;
        for (const auto& slot : existing) {
            if (slot.label == candidate) {
                taken = true;
                break;
            }
        }
        if (!taken) {
            return candidate;
        }
    }
}

/// Copy a slot vector with deep-cloned payloads. AssetSlot::data is a
/// shared_ptr, so the implicit copy would alias the payload; every slot gets
/// its own payload object here.
template <class Slot>
std::vector<Slot> clone_slots(const std::vector<Slot>& source) {
    // A payload still in the project archive is decoded first: the copy is a
    // loaded, independent chunk and carries no archive state.
    ensure_all_loaded(source);
    std::vector<Slot> out = source;
    for (auto& slot : out) {
        if (slot.data) {
            slot.data = std::make_shared<typename Slot::value_type>(*slot.data);
        } else {
            slot.data = std::make_shared<typename Slot::value_type>();
        }
        slot.lazy.reset();
    }
    return out;
}

template <class Slot>
Slot* find_slot(std::vector<Slot>& slots, std::int32_t id) {
    for (auto& slot : slots) {
        if (slot.id == id) {
            return &slot;
        }
    }
    return nullptr;
}

template <class Slot>
const Slot* find_slot(const std::vector<Slot>& slots, std::int32_t id) {
    for (const auto& slot : slots) {
        if (slot.id == id) {
            return &slot;
        }
    }
    return nullptr;
}

/// The slot with `id`, decoded if it was still in the project archive; every
/// other slot of the container is left as it is.
template <class Slot>
Slot* find_loaded_slot(std::vector<Slot>& slots, std::int32_t id) {
    Slot* slot = find_slot(slots, id);
    if (slot != nullptr) {
        slot->ensure_loaded();
    }
    return slot;
}

template <class Slot>
const Slot* find_loaded_slot(const std::vector<Slot>& slots, std::int32_t id) {
    const Slot* slot = find_slot(slots, id);
    if (slot != nullptr) {
        slot->ensure_loaded();
    }
    return slot;
}

/// Append `slot` keeping the vector sorted by id (ids are allocated
/// monotonically, so this is almost always a push_back).
template <class Slot>
Slot& append_slot(std::vector<Slot>& slots, Slot slot) {
    auto it = slots.begin();
    while (it != slots.end() && it->id < slot.id) {
        ++it;
    }
    return *slots.insert(it, std::move(slot));
}

}  // namespace

Chunk::Chunk(std::string label) : label_(std::move(label)) {}

Chunk::Chunk(const Chunk& other) { copy_from(other); }

Chunk& Chunk::operator=(const Chunk& other) {
    if (this != &other) {
        copy_from(other);
    }
    return *this;
}

void Chunk::copy_from(const Chunk& other) {
    id_ = other.id_;
    label_ = other.label_;
    sensors_ = other.sensors_;
    cameras_ = other.cameras_;
    frames_ = other.frames_;
    tie_points_ = other.tie_points();
    tie_points_lazy_.reset();

    point_clouds_ = clone_slots(other.point_clouds_);
    active_point_cloud_id_ = other.active_point_cloud_id_;
    models_ = clone_slots(other.models_);
    active_model_id_ = other.active_model_id_;
    depth_map_sets_ = clone_slots(other.depth_map_sets_);
    active_depth_maps_id_ = other.active_depth_maps_id_;
    depth_map_store_ = other.depth_map_store_;
    elevations_ = clone_slots(other.elevations_);
    active_elevation_id_ = other.active_elevation_id_;
    orthomosaics_ = clone_slots(other.orthomosaics_);
    active_orthomosaic_id_ = other.active_orthomosaic_id_;
    compaction_record_ = other.compaction_record_;

    next_id_ = other.next_id_;
    markers_ = other.markers_;
    marker_groups_ = other.marker_groups_;
    model_groups_ = other.model_groups_;
    scalebars_ = other.scalebars_;
    camera_groups_ = other.camera_groups_;
    components_ = other.components_;
    masks_ = other.masks_;
    shapes_ = other.shapes_;
    trajectories_ = other.trajectories_;
    panorama_ = other.panorama_;
    if (panorama_.has_value()) {
        panorama_->data = panorama_->data
                              ? std::make_shared<Image>(*other.panorama_->data)
                              : std::make_shared<Image>();
    }
    tiled_models_ = clone_slots(other.tiled_models_);
    active_tiled_model_id_ = other.active_tiled_model_id_;

    region_ = other.region_;
    transform_ = other.transform_;
    meta_ = other.meta_;
    reference_settings_ = other.reference_settings_;
    crs_ = other.crs_;
    camera_crs_ = other.camera_crs_;
    marker_crs_ = other.marker_crs_;
    world_crs_ = other.world_crs_;
}

// -- asset addition --------------------------------------------------------

PointCloudAsset& Chunk::add_point_cloud(std::string label) {
    PointCloudAsset slot;
    slot.id = allocate_id();
    slot.label = label.empty() ? default_asset_label(point_clouds_, "Point Cloud")
                               : std::move(label);
    active_point_cloud_id_ = slot.id;
    return append_slot(point_clouds_, std::move(slot));
}

ModelAsset& Chunk::add_model(std::string label) {
    ModelAsset slot;
    slot.id = allocate_id();
    slot.label = label.empty() ? default_asset_label(models_, "Model") : std::move(label);
    active_model_id_ = slot.id;
    return append_slot(models_, std::move(slot));
}

DepthMapsAsset& Chunk::add_depth_maps(std::string label) {
    DepthMapsAsset slot;
    slot.id = allocate_id();
    slot.label = label.empty() ? default_asset_label(depth_map_sets_, "Depth Maps")
                               : std::move(label);
    active_depth_maps_id_ = slot.id;
    return append_slot(depth_map_sets_, std::move(slot));
}

ElevationAsset& Chunk::add_elevation(std::string label) {
    ElevationAsset slot;
    slot.id = allocate_id();
    slot.label =
        label.empty() ? default_asset_label(elevations_, "Elevation") : std::move(label);
    active_elevation_id_ = slot.id;
    return append_slot(elevations_, std::move(slot));
}

OrthomosaicAsset& Chunk::add_orthomosaic(std::string label) {
    OrthomosaicAsset slot;
    slot.id = allocate_id();
    slot.label = label.empty() ? default_asset_label(orthomosaics_, "Orthomosaic")
                               : std::move(label);
    active_orthomosaic_id_ = slot.id;
    return append_slot(orthomosaics_, std::move(slot));
}

// -- legacy single-slot accessors -----------------------------------------
// Const overloads fall back to shared empty singletons when the vector is
// empty; non-const overloads lazily create (and activate) the first asset.

namespace {

const PointCloud& empty_point_cloud() {
    static const PointCloud empty;
    return empty;
}
const Mesh& empty_model() {
    static const Mesh empty;
    return empty;
}
const std::vector<DepthMap>& empty_depth_maps() {
    static const std::vector<DepthMap> empty;
    return empty;
}
const std::vector<Image>& empty_textures() {
    static const std::vector<Image> empty;
    return empty;
}
const Elevation& empty_elevation() {
    static const Elevation empty;
    return empty;
}
const Orthomosaic& empty_orthomosaic() {
    static const Orthomosaic empty;
    return empty;
}

/// The payload of `slot`, created on demand. The non-const accessors hand out a mutable
/// reference, so they must never dereference a cleared payload; a slot whose `data` was reset
/// (validate() reports it) gets a fresh, empty one the same way `Chunk::point_cloud() = ...`
/// creates its slot.
template <class Slot>
typename Slot::value_type& payload_of(Slot& slot) {
    slot.ensure_loaded();
    if (!slot.data) {
        slot.data = std::make_shared<typename Slot::value_type>();
    }
    return *slot.data;
}

}  // namespace

std::uint64_t depth_map_fingerprint_seed() { return 0x243F6A8885A308D3ULL; }

std::uint64_t depth_map_fingerprint_fold_double(std::uint64_t h, double value) {
    return fold_double(h, value);
}

std::uint64_t depth_map_fingerprint_fold_int(std::uint64_t h, std::int64_t value) {
    return fold_int(h, value);
}

std::uint64_t depth_map_fingerprint_fold_string(std::uint64_t h, const std::string& text) {
    // Length first, then the bytes: without the length "ab"+"c" and "a"+"bc"
    // would collide, which for a path pair is a real (if unlikely) confusion.
    h = fold_int(h, static_cast<std::int64_t>(text.size()));
    for (const char c : text) {
        h = mix64(h ^ static_cast<std::uint64_t>(static_cast<unsigned char>(c)));
    }
    return h;
}

namespace {

void fold_calibration(std::uint64_t& h, const Calibration& cal) {
    h = fold_int(h, static_cast<std::int64_t>(cal.type));
    h = fold_int(h, cal.width);
    h = fold_int(h, cal.height);
    for (const double value : {cal.f, cal.cx, cal.cy, cal.b1, cal.b2, cal.k1, cal.k2, cal.k3,
                               cal.k4, cal.p1, cal.p2}) {
        h = fold_double(h, value);
    }
    // p3/p4 are folded only when set, so every existing (11-parameter) project
    // keeps its fingerprint and its cached depth maps stay reusable.
    if (cal.p3 != 0.0 || cal.p4 != 0.0) {
        h = fold_double(h, cal.p3);
        h = fold_double(h, cal.p4);
    }
}

}  // namespace

std::uint64_t depth_map_fingerprint(const Camera& camera, const Sensor& sensor, int downscale,
                                    const DepthMapFingerprintContext* context) {
    std::uint64_t h = depth_map_fingerprint_seed();  // pi's digits: an arbitrary non-zero seed
    // The pose, row-major. A re-alignment changes it, so a map built before the
    // re-alignment stops matching.
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            h = fold_double(h, camera.pose(r, c));
        }
    }
    // The calibration the map was derived from, and the reduction factor: the
    // same pose with a different lens, or at a different working resolution, is
    // a different map.
    fold_calibration(h, sensor.calibration);
    h = fold_int(h, downscale);
    // Scanned film: the map is built from the resampled NORMALISED
    // image, so the per-scan film transform and the frame geometry decide which
    // pixels enter the search. Re-fitting fiducials changes them without moving
    // the pose or the intrinsics, and must invalidate the map. Only folded when
    // present, so a digital project keeps its historic fingerprint.
    if (camera.film_transform.has_value()) {
        h = depth_map_fingerprint_fold_string(h, "film_transform");
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                h = fold_double(h, (*camera.film_transform)(r, c));
            }
        }
    }
    if (sensor.film.enabled) {
        h = depth_map_fingerprint_fold_string(h, "film_settings");
        h = fold_double(h, sensor.film.resolution_mm_per_px);
        const Eigen::Vector2d extent = film_extent_mm(sensor.film);
        h = fold_double(h, extent.x());
        h = fold_double(h, extent.y());
    }

    if (context != nullptr) {
        // The NEIGHBOURHOOD: a depth map is estimated against the neighbours, so
        // moving any one of them changes this map as much as moving the
        // reference does. Ids and poses are folded in sorted-by-id order so the
        // hash depends on the SET, not on select_views' tie ordering.
        std::vector<std::size_t> order(context->neighbour_ids.size());
        for (std::size_t i = 0; i < order.size(); ++i) {
            order[i] = i;
        }
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return context->neighbour_ids[a] < context->neighbour_ids[b];
        });
        h = fold_int(h, context->max_neighbors);
        h = fold_int(h, static_cast<std::int64_t>(context->neighbour_ids.size()));
        for (const std::size_t i : order) {
            h = fold_int(h, context->neighbour_ids[i]);
            if (i < context->neighbour_poses.size()) {
                const Transform& pose = context->neighbour_poses[i];
                for (int r = 0; r < 4; ++r) {
                    for (int c = 0; c < 4; ++c) {
                        h = fold_double(h, pose(r, c));
                    }
                }
            }
            if (i < context->neighbour_calibrations.size()) {
                fold_calibration(h, context->neighbour_calibrations[i]);
            }
        }
        h = fold_double(h, context->depth_min);
        h = fold_double(h, context->depth_max);
        // The pixels themselves: the resolved path, plus size/mtime when they
        // were stat-able (0 when not, which hashes consistently either way).
        h = depth_map_fingerprint_fold_string(h, context->image_path);
        h = fold_int(h, static_cast<std::int64_t>(context->image_size));
        h = fold_int(h, context->image_mtime);
        // The search configuration that produces the result.
        h = fold_int(h, context->window_radius);
        h = fold_int(h, context->window_step);
        h = fold_int(h, context->iterations);
        // Coarse-to-fine: only a pyramid run is a different map from a flat one.
        // A map built before the pyramid existed has no record here (0), and a
        // run that resolves to one level is the very same search, so neither
        // may invalidate a stored map.
        if (context->pyramid_levels > 1) {
            h = fold_int(h, context->pyramid_levels);
        }
        // The photometric cost. Folded only when it is not the historic one, so
        // a map built before the cost was selectable (which recorded nothing
        // here, i.e. 0 = zncc) keeps matching a zncc run.
        if (context->cost_type != 0) {
            h = fold_int(h, context->cost_type);
        }
        // The effective max_cost decides which pixels keep a depth, so it is part
        // of the map's identity. Folded only when it is not the historic zncc
        // default (0.5): a map built before the cut was configurable ran zncc at
        // 0.5 and recorded nothing here, so it must keep matching a zncc run that
        // leaves the default alone. Folded as the exact double bits, because the
        // value round-trips through the project writer unchanged.
        if (context->max_cost != 0.5) {
            h = fold_double(h, context->max_cost);
        }
        // best_k chooses how many neighbour costs the multi-view cost averages,
        // so two runs that differ here searched with different objective values
        // and hold different maps. Folded only when non-zero: 0 (ceil(n/2)) IS
        // the historical search, and a map saved before the field existed
        // recorded nothing here.
        if (context->best_k != 0) {
            h = fold_int(h, context->best_k);
        }
        // The margin narrows which neighbour costs enter that average, so a run
        // with it on is a different objective. Folded only when non-zero: 0 is
        // the historical plain mean and a pre-Q2 map recorded nothing.
        if (context->cost_margin != 0.0) {
            h = fold_double(h, context->cost_margin);
        }
        // The texture gate decides which windows were searched at all, so it is
        // part of the map's identity. Folded only when it is not the historical
        // 1/255, so every map built before the gate became configurable keeps
        // matching a default run.
        if (context->min_texture_stddev != 1.0 / 255.0) {
            h = fold_double(h, context->min_texture_stddev);
        }
        h = fold_int(h, static_cast<std::int64_t>(context->seed));
    }

    // mix64 is a bijection on 64 bits and the seed is non-zero, but a single
    // final mix keeps the guarantee local: fold_int() already mixed, so only the
    // impossible all-zero state needs excluding. Remap it rather than return it,
    // because 0 is the "unknown" sentinel.
    return h == 0 ? 1 : h;
}

std::vector<DepthMap>& Chunk::depth_maps() {
    if (depth_map_sets_.empty()) {
        add_depth_maps();
    }
    DepthMapsAsset* slot = find_slot(depth_map_sets_, active_depth_maps_id_);
    if (slot == nullptr) {
        slot = &depth_map_sets_.front();
    }
    return payload_of(*slot);
}

const std::vector<DepthMap>& Chunk::depth_maps() const {
    const DepthMapsAsset* slot = find_loaded_slot(depth_map_sets_, active_depth_maps_id_);
    // A slot whose payload was unloaded (data == nullptr) reads as empty, like a missing one.
    return slot == nullptr || !slot->data ? empty_depth_maps() : *slot->data;
}

PointCloud& Chunk::point_cloud() {
    if (point_clouds_.empty()) {
        add_point_cloud();
    }
    PointCloudAsset* slot = find_slot(point_clouds_, active_point_cloud_id_);
    if (slot == nullptr) {
        slot = &point_clouds_.front();
    }
    PointCloud& cloud = payload_of(*slot);
    // A caller that takes the mutable accessor edits the vectors, so a
    // store-backed cloud becomes an in-memory one here (logged by materialise).
    cloud.ensure_in_memory();
    return cloud;
}

const PointCloud& Chunk::point_cloud() const {
    const PointCloudAsset* slot = find_loaded_slot(point_clouds_, active_point_cloud_id_);
    if (slot == nullptr || !slot->data) {
        return empty_point_cloud();
    }
    // Readers of the vectors get the whole cloud; a store-backed one is
    // materialised once and cached on the cloud.
    return slot->data->full();
}

Mesh& Chunk::model() {
    if (models_.empty()) {
        add_model();
    }
    ModelAsset* slot = find_slot(models_, active_model_id_);
    if (slot == nullptr) {
        slot = &models_.front();
    }
    return payload_of(*slot);
}

const Mesh& Chunk::model() const {
    const ModelAsset* slot = find_loaded_slot(models_, active_model_id_);
    return slot == nullptr || !slot->data ? empty_model() : *slot->data;
}

std::vector<Image>& Chunk::model_textures() {
    if (models_.empty()) {
        add_model();
    }
    ModelAsset* slot = find_loaded_slot(models_, active_model_id_);
    if (slot == nullptr) {
        slot = &models_.front();
        slot->ensure_loaded();
    }
    slot->materialise_textures();
    return slot->textures;
}

const std::vector<Image>& Chunk::model_textures() const {
    // The texture pages live in the slot, not in its mesh payload, so they stay readable when
    // the mesh was unloaded; only a missing slot reads as empty.
    const ModelAsset* slot = find_loaded_slot(models_, active_model_id_);
    if (slot == nullptr) {
        return empty_textures();
    }
    // A disk-backed page is composed once and then lives in memory, so a reader
    // of the vector always sees whole images. The slot is a member of this chunk,
    // not a const object.
    const_cast<ModelAsset*>(slot)->materialise_textures();
    return slot->textures;
}

std::size_t Chunk::model_texture_page_count() const {
    const ModelAsset* slot = find_loaded_slot(models_, active_model_id_);
    return slot == nullptr ? 0 : slot->textures.size();
}

void Chunk::drop_model_textures() {
    ModelAsset* slot = find_loaded_slot(models_, active_model_id_);
    if (slot != nullptr) {
        slot->textures.clear();
        slot->page_stores.clear();
    }
}

ModelAsset* Chunk::active_model_slot() { return find_loaded_slot(models_, active_model_id_); }

const ModelAsset* Chunk::active_model_slot() const {
    return find_loaded_slot(models_, active_model_id_);
}

std::vector<TextureMap>& Chunk::model_texture_maps() {
    if (models_.empty()) {
        add_model();
    }
    ModelAsset* slot = find_loaded_slot(models_, active_model_id_);
    if (slot == nullptr) {
        slot = &models_.front();
        slot->ensure_loaded();
    }
    return slot->maps;
}

const std::vector<TextureMap>& Chunk::model_texture_maps() const {
    static const std::vector<TextureMap> none;
    const ModelAsset* slot = find_loaded_slot(models_, active_model_id_);
    return slot == nullptr ? none : slot->maps;
}

PointCloudAsset* Chunk::point_cloud_slot(std::int32_t id) { return find_loaded_slot(point_clouds_, id); }

const PointCloudAsset* Chunk::point_cloud_slot(std::int32_t id) const {
    return find_loaded_slot(point_clouds_, id);
}

DepthMapsAsset* Chunk::depth_maps_slot(std::int32_t id) { return find_loaded_slot(depth_map_sets_, id); }

const DepthMapsAsset* Chunk::depth_maps_slot(std::int32_t id) const {
    return find_loaded_slot(depth_map_sets_, id);
}

ModelAsset* Chunk::model_slot(std::int32_t id) { return find_loaded_slot(models_, id); }

const ModelAsset* Chunk::model_slot(std::int32_t id) const {
    return find_loaded_slot(models_, id);
}

ElevationAsset* Chunk::elevation_slot(std::int32_t id) { return find_loaded_slot(elevations_, id); }

const ElevationAsset* Chunk::elevation_slot(std::int32_t id) const {
    return find_loaded_slot(elevations_, id);
}

OrthomosaicAsset* Chunk::orthomosaic_slot(std::int32_t id) { return find_loaded_slot(orthomosaics_, id); }

const OrthomosaicAsset* Chunk::orthomosaic_slot(std::int32_t id) const {
    return find_loaded_slot(orthomosaics_, id);
}

TiledModelAsset* Chunk::tiled_model_slot(std::int32_t id) { return find_loaded_slot(tiled_models_, id); }

const TiledModelAsset* Chunk::tiled_model_slot(std::int32_t id) const {
    return find_loaded_slot(tiled_models_, id);
}

Elevation& Chunk::elevation() {
    if (elevations_.empty()) {
        add_elevation();
    }
    ElevationAsset* slot = find_slot(elevations_, active_elevation_id_);
    if (slot == nullptr) {
        slot = &elevations_.front();
    }
    return payload_of(*slot);
}

const Elevation& Chunk::elevation() const {
    const ElevationAsset* slot = find_loaded_slot(elevations_, active_elevation_id_);
    return slot == nullptr || !slot->data ? empty_elevation() : *slot->data;
}

void Elevation::read_window(int x0, int y0, int w, int h, float* out) const {
    if (w <= 0 || h <= 0) {
        throw ValueError("elevation: window must be positive");
    }
    if (out == nullptr) {
        throw ValueError("elevation: null window buffer");
    }
    if (store != nullptr) {
        store->read_window(x0, y0, w, h, nodata, out);
        return;
    }
    // In-memory: copy the requested rectangle, filling outside the grid with
    // nodata so the two paths agree.
    const int gw = raster.grid.width;
    const int gh = raster.grid.height;
    std::fill(out, out + static_cast<std::size_t>(w) * static_cast<std::size_t>(h), nodata);
    for (int y = 0; y < h; ++y) {
        const int gy = y0 + y;
        if (gy < 0 || gy >= gh) {
            continue;
        }
        for (int x = 0; x < w; ++x) {
            const int gx = x0 + x;
            if (gx < 0 || gx >= gw) {
                continue;
            }
            out[static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                static_cast<std::size_t>(x)] =
                raster.data[static_cast<std::size_t>(gy) * static_cast<std::size_t>(gw) +
                            static_cast<std::size_t>(gx)];
        }
    }
}

namespace {
std::atomic<std::uint64_t> g_elevation_materialise_count{0};
}  // namespace

std::uint64_t Elevation::materialise_count() {
    return g_elevation_materialise_count.load(std::memory_order_relaxed);
}

void Elevation::reset_materialise_count() {
    g_elevation_materialise_count.store(0, std::memory_order_relaxed);
}

GeoRaster<float> Elevation::materialise() const {
    if (store == nullptr) {
        return raster;
    }
    g_elevation_materialise_count.fetch_add(1, std::memory_order_relaxed);
    GeoRaster<float> out;
    out.grid = raster.grid;
    out.channels = 1;
    const std::size_t count =
        static_cast<std::size_t>(raster.grid.width) * static_cast<std::size_t>(raster.grid.height);
    if (Log::enabled(LogLevel::Warn)) {
        log(LogLevel::Warn) << "Elevation: materialising a store-backed DEM of " << raster.grid.width
                            << "x" << raster.grid.height << " cells (" << count * sizeof(float)
                            << " bytes) into memory; a windowed read would avoid this";
    }
    out.data.resize(count);
    store->read_window(0, 0, raster.grid.width, raster.grid.height, nodata, out.data.data());
    return out;
}

const GeoRaster<float>& Elevation::full_raster() const {
    if (store == nullptr) {
        return raster;
    }
    if (materialised_cache == nullptr) {
        materialised_cache = std::make_shared<GeoRaster<float>>(materialise());
    }
    return *materialised_cache;
}

void Elevation::ensure_in_memory() {
    if (store == nullptr) {
        return;
    }
    raster = materialise();
    store.reset();
    store_scratch.reset();
    materialised_cache.reset();
}

bool Elevation::operator==(const Elevation& other) const {
    if (!(raster.grid == other.raster.grid) || raster.channels != other.raster.channels ||
        !(crs == other.crs) || nodata != other.nodata || source != other.source ||
        interpolation != other.interpolation || support != other.support ||
        edited != other.edited) {
        return false;
    }
    // Compare the heights. A store-backed DEM is materialised for the
    // comparison; two DEMs are equal when their grids and heights match,
    // regardless of whether one is store-backed.
    if (store == nullptr && other.store == nullptr) {
        return raster.data == other.raster.data;
    }
    return materialise().data == other.materialise().data;
}

void Orthomosaic::read_window(int x0, int y0, int w, int h, std::uint8_t* out) const {
    if (w <= 0 || h <= 0) {
        throw ValueError("orthomosaic: window must be positive");
    }
    if (out == nullptr) {
        throw ValueError("orthomosaic: null window buffer");
    }
    if (store != nullptr) {
        store->read_window(x0, y0, w, h, std::uint8_t{0}, out);
        return;
    }
    const int gw = raster.grid.width;
    const int gh = raster.grid.height;
    std::fill(out, out + static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4U,
              std::uint8_t{0});
    for (int y = 0; y < h; ++y) {
        const int gy = y0 + y;
        if (gy < 0 || gy >= gh) {
            continue;
        }
        const int first = std::max(0, -x0);
        const int last = std::min(w, gw - x0);
        if (first >= last) {
            continue;
        }
        const std::uint8_t* src =
            raster.data.data() +
            (static_cast<std::size_t>(gy) * static_cast<std::size_t>(gw) +
             static_cast<std::size_t>(x0 + first)) * 4U;
        std::copy(src, src + static_cast<std::size_t>(last - first) * 4U,
                  out + (static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                         static_cast<std::size_t>(first)) * 4U);
    }
}

namespace {
std::atomic<std::uint64_t> g_orthomosaic_materialise_count{0};
}  // namespace

std::uint64_t Orthomosaic::materialise_count() {
    return g_orthomosaic_materialise_count.load(std::memory_order_relaxed);
}

void Orthomosaic::reset_materialise_count() {
    g_orthomosaic_materialise_count.store(0, std::memory_order_relaxed);
}

GeoRaster<std::uint8_t> Orthomosaic::materialise() const {
    if (store == nullptr) {
        return raster;
    }
    g_orthomosaic_materialise_count.fetch_add(1, std::memory_order_relaxed);
    GeoRaster<std::uint8_t> out;
    out.grid = raster.grid;
    out.channels = 4;
    const std::size_t count =
        static_cast<std::size_t>(raster.grid.width) * static_cast<std::size_t>(raster.grid.height);
    if (Log::enabled(LogLevel::Warn)) {
        log(LogLevel::Warn) << "Orthomosaic: materialising a store-backed orthomosaic of "
                            << raster.grid.width << "x" << raster.grid.height << " cells ("
                            << count * 4U
                            << " bytes) into memory; a windowed read would avoid this";
    }
    out.data.resize(count * 4U);
    store->read_window(0, 0, raster.grid.width, raster.grid.height, std::uint8_t{0},
                       out.data.data());
    return out;
}

const GeoRaster<std::uint8_t>& Orthomosaic::full_raster() const {
    if (store == nullptr) {
        return raster;
    }
    if (materialised_cache == nullptr) {
        materialised_cache = std::make_shared<GeoRaster<std::uint8_t>>(materialise());
    }
    return *materialised_cache;
}

void Orthomosaic::ensure_in_memory() {
    if (store == nullptr) {
        return;
    }
    if (materialised_cache != nullptr) {
        // The cache may be shared with copies of this object: move out of it
        // only when this is the sole owner.
        if (materialised_cache.use_count() == 1) {
            raster = std::move(*materialised_cache);
        } else {
            raster = *materialised_cache;
        }
    } else {
        raster = materialise();
    }
    store.reset();
    store_scratch.reset();
    materialised_cache.reset();
}

bool Orthomosaic::operator==(const Orthomosaic& other) const {
    if (!(raster.grid == other.raster.grid) || raster.channels != other.raster.channels ||
        !(crs == other.crs) || !(labels == other.labels) || surface != other.surface ||
        !(bands == other.bands)) {
        return false;
    }
    if (store == nullptr && other.store == nullptr) {
        return raster.data == other.raster.data;
    }
    return full_raster().data == other.full_raster().data;
}

Orthomosaic& Chunk::orthomosaic() {
    if (orthomosaics_.empty()) {
        add_orthomosaic();
    }
    OrthomosaicAsset* slot = find_slot(orthomosaics_, active_orthomosaic_id_);
    if (slot == nullptr) {
        slot = &orthomosaics_.front();
    }
    return payload_of(*slot);
}

const Orthomosaic& Chunk::orthomosaic() const {
    const OrthomosaicAsset* slot = find_loaded_slot(orthomosaics_, active_orthomosaic_id_);
    return slot == nullptr || !slot->data ? empty_orthomosaic() : *slot->data;
}

KeypointSet* TiePoints::find_by_camera(std::int32_t camera_id) {
    for (auto& set : keypoint_sets) {
        if (set.camera_id == camera_id) {
            return &set;
        }
    }
    return nullptr;
}

const KeypointSet* TiePoints::find_by_camera(std::int32_t camera_id) const {
    for (const auto& set : keypoint_sets) {
        if (set.camera_id == camera_id) {
            return &set;
        }
    }
    return nullptr;
}

std::size_t TiePoints::total_keypoints() const {
    std::size_t total = 0;
    for (const auto& set : keypoint_sets) {
        total += set.keypoints.size();
    }
    return total;
}

bool Chunk::operator==(const Chunk& other) const {
    for (const Chunk* chunk : {this, &other}) {
        chunk->ensure_tie_points();
        ensure_all_loaded(chunk->point_clouds_);
        ensure_all_loaded(chunk->models_);
        ensure_all_loaded(chunk->depth_map_sets_);
        ensure_all_loaded(chunk->elevations_);
        ensure_all_loaded(chunk->orthomosaics_);
        ensure_all_loaded(chunk->tiled_models_);
    }
    if (id_ != other.id_ || label_ != other.label_) {
        return false;
    }
    if (sensors_ != other.sensors_ || cameras_ != other.cameras_) {
        return false;
    }
    if (frames_.size() != other.frames_.size()) {
        return false;
    }
    for (std::size_t i = 0; i < frames_.size(); ++i) {
        if (!(*frames_[i] == *other.frames_[i])) {
            return false;
        }
    }
    if (!(tie_points_ == other.tie_points_)) {
        return false;
    }
    if (!(point_clouds_ == other.point_clouds_) ||
        active_point_cloud_id_ != other.active_point_cloud_id_) {
        return false;
    }
    if (!(models_ == other.models_) || active_model_id_ != other.active_model_id_) {
        return false;
    }
    if (!(depth_map_sets_ == other.depth_map_sets_) ||
        active_depth_maps_id_ != other.active_depth_maps_id_) {
        return false;
    }
    if (!(elevations_ == other.elevations_) ||
        active_elevation_id_ != other.active_elevation_id_) {
        return false;
    }
    if (!(orthomosaics_ == other.orthomosaics_) ||
        active_orthomosaic_id_ != other.active_orthomosaic_id_) {
        return false;
    }
    if (next_id_ != other.next_id_ || markers_ != other.markers_ ||
        marker_groups_ != other.marker_groups_ ||
        model_groups_ != other.model_groups_ || scalebars_ != other.scalebars_ ||
        camera_groups_ != other.camera_groups_ || components_ != other.components_ ||
        !(masks_ == other.masks_) ||
        !(shapes_ == other.shapes_) ||
        !(trajectories_ == other.trajectories_)) {
        return false;
    }
    if (panorama_.has_value() != other.panorama_.has_value()) {
        return false;
    }
    if (panorama_.has_value() && !(*panorama_ == *other.panorama_)) {
        return false;
    }
    if (!(tiled_models_ == other.tiled_models_) ||
        active_tiled_model_id_ != other.active_tiled_model_id_) {
        return false;
    }
    if (!(region_ == other.region_) || !(meta_ == other.meta_) ||
        !(reference_settings_ == other.reference_settings_) ||
        !(crs_ == other.crs_)) {
        return false;
    }
    if (camera_crs_ != other.camera_crs_ || marker_crs_ != other.marker_crs_ ||
        world_crs_ != other.world_crs_) {
        return false;
    }
    return transform_ == other.transform_;
}

// -- coordinate system -----------------------------------------------------

crs::CoordinateSystem Chunk::coordinate_system() const {
#if defined(ALPHASHAPE_USE_PROJ)
    return static_cast<crs::CoordinateSystem>(crs_);
#else
    throw Error("coordinate systems need a build with PROJ (ALPHASHAPE_USE_PROJ=ON)");
#endif
}

void Chunk::set_coordinate_system(const crs::CoordinateSystem& cs) {
#if defined(ALPHASHAPE_USE_PROJ)
    crs_ = CRS(cs);
#else
    static_cast<void>(cs);
    throw Error("coordinate systems need a build with PROJ (ALPHASHAPE_USE_PROJ=ON)");
#endif
}

const Mask* Chunk::find_mask(std::int32_t camera_id) const {
    const auto it = std::lower_bound(
        masks_.begin(), masks_.end(), camera_id,
        [](const Mask& entry, std::int32_t wanted) { return entry.camera_id < wanted; });
    return it != masks_.end() && it->camera_id == camera_id ? &*it : nullptr;
}

Mask* Chunk::find_mask(std::int32_t camera_id) {
    return const_cast<Mask*>(std::as_const(*this).find_mask(camera_id));
}

void Chunk::set_mask(Mask mask) {
    if (!mask.is_valid()) {
        throw ValueError("set_mask: mask for camera " + std::to_string(mask.camera_id) +
                         " has inconsistent dimensions");
    }
    mask.coverage = mask_set_fraction(mask);
    const auto it = std::lower_bound(
        masks_.begin(), masks_.end(), mask.camera_id,
        [](const Mask& entry, std::int32_t wanted) { return entry.camera_id < wanted; });
    if (it != masks_.end() && it->camera_id == mask.camera_id) {
        mask.revision = std::max(it->revision, mask.revision) + 1;
        *it = std::move(mask);
    } else {
        mask.revision += 1;
        masks_.insert(it, std::move(mask));
    }
}

bool Chunk::remove_mask(std::int32_t camera_id) {
    const auto it = std::lower_bound(
        masks_.begin(), masks_.end(), camera_id,
        [](const Mask& entry, std::int32_t wanted) { return entry.camera_id < wanted; });
    if (it == masks_.end() || it->camera_id != camera_id) {
        return false;
    }
    masks_.erase(it);
    return true;
}

namespace {

constexpr const char* kSetRevisionKey = "depth/revision";
constexpr const char* kSetCamerasKey = "depth/camera_count";
constexpr const char* kSetParamsKey = "depth/params_hash";
constexpr const char* kSetCreatedKey = "depth/created";

bool parse_decimal(const std::string& text, std::int64_t& out) {
    if (text.empty() || text.size() > 18) {
        return false;
    }
    std::int64_t value = 0;
    for (const char c : text) {
        if (c < '0' || c > '9') {
            return false;
        }
        value = value * 10 + (c - '0');
    }
    out = value;
    return true;
}

bool parse_hex64(const std::string& text, std::uint64_t& out) {
    if (text.empty() || text.size() > 16) {
        return false;
    }
    std::uint64_t value = 0;
    for (const char c : text) {
        std::uint64_t digit = 0;
        if (c >= '0' && c <= '9') {
            digit = static_cast<std::uint64_t>(c - '0');
        } else if (c >= 'a' && c <= 'f') {
            digit = static_cast<std::uint64_t>(c - 'a' + 10);
        } else {
            return false;
        }
        value = (value << 4U) | digit;
    }
    out = value;
    return true;
}

}  // namespace

std::string utc_timestamp_now() {
    const std::int64_t seconds = std::chrono::duration_cast<std::chrono::seconds>(
                                     std::chrono::system_clock::now().time_since_epoch())
                                     .count();
    // Civil-from-days (Hinnant), so no gmtime / gmtime_s portability split.
    const std::int64_t days = seconds / 86400 - (seconds % 86400 < 0 ? 1 : 0);
    const std::int64_t rest = seconds - days * 86400;
    const std::int64_t z = days + 719468;
    const std::int64_t era = (z >= 0 ? z : z - 146096) / 146097;
    const std::int64_t doe = z - era * 146097;
    const std::int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    const std::int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const std::int64_t mp = (5 * doy + 2) / 153;
    const std::int64_t day = doy - (153 * mp + 2) / 5 + 1;
    const std::int64_t month = mp < 10 ? mp + 3 : mp - 9;
    const std::int64_t year = yoe + era * 400 + (month <= 2 ? 1 : 0);
    char buffer[96];
    std::snprintf(buffer, sizeof buffer, "%04lld-%02lld-%02lldT%02lld:%02lld:%02lldZ",
                  static_cast<long long>(year), static_cast<long long>(month),
                  static_cast<long long>(day), static_cast<long long>(rest / 3600),
                  static_cast<long long>(rest % 3600 / 60), static_cast<long long>(rest % 60));
    return buffer;
}

DepthMapSetInfo depth_map_set_info(const DepthMapsAsset& set) {
    DepthMapSetInfo info;
    info.camera_count = set.data != nullptr ? static_cast<std::int64_t>(set.data->size()) : 0;
    if (const std::string* v = set.meta.find(kSetRevisionKey)) {
        info.stamped = parse_decimal(*v, info.revision);
    }
    if (const std::string* v = set.meta.find(kSetCamerasKey)) {
        std::int64_t count = 0;
        if (parse_decimal(*v, count)) {
            info.camera_count = count;
        }
    }
    if (const std::string* v = set.meta.find(kSetParamsKey)) {
        std::uint64_t hash = 0;
        if (parse_hex64(*v, hash)) {
            info.params_hash = hash;
        }
    }
    if (const std::string* v = set.meta.find(kSetCreatedKey)) {
        info.created = *v;
    }
    return info;
}

void stamp_depth_map_set(DepthMapsAsset& set, std::int64_t revision,
                         std::uint64_t params_hash, const std::string& created) {
    char hash_text[17];
    std::snprintf(hash_text, sizeof hash_text, "%016llx",
                  static_cast<unsigned long long>(params_hash));
    set_meta_stale(set.meta, false);  // a (re)stamped set is a fresh build
    set.meta.set(kSetRevisionKey, std::to_string(revision));
    set.meta.set(kSetCamerasKey,
                 std::to_string(set.data != nullptr ? set.data->size() : std::size_t{0}));
    set.meta.set(kSetParamsKey, hash_text);
    set.meta.set(kSetCreatedKey, created.empty() ? utc_timestamp_now() : created);
}

bool meta_is_stale(const Meta& meta) {
    const std::string* value = meta.find(kAssetStaleKey);
    return value != nullptr && *value == "1";
}

void set_meta_stale(Meta& meta, bool stale) {
    if (stale) {
        meta.set(kAssetStaleKey, "1");
        return;
    }
    meta.items.erase(std::remove_if(meta.items.begin(), meta.items.end(),
                                    [](const std::pair<std::string, std::string>& item) {
                                        return item.first == kAssetStaleKey;
                                    }),
                     meta.items.end());
}

StaleReport mark_derived_stale(Chunk& chunk, const std::vector<std::int32_t>& changed_cameras,
                               bool everything) {
    StaleReport report;
    const bool any_change = everything || !changed_cameras.empty();
    for (DepthMapsAsset& set : chunk.depth_map_sets()) {
        bool stale = everything;
        if (!stale && set.data != nullptr) {
            for (const DepthMap& map : *set.data) {
                if (std::find(changed_cameras.begin(), changed_cameras.end(), map.camera_id) !=
                    changed_cameras.end()) {
                    stale = true;
                    break;
                }
            }
        }
        if (stale) {
            set_meta_stale(set.meta, true);
            ++report.depth_map_sets;
        }
    }
    if (any_change) {
        for (PointCloudAsset& cloud : chunk.point_clouds()) {
            set_meta_stale(cloud.meta, true);
            ++report.point_clouds;
        }
        for (ModelAsset& model : chunk.models()) {
            set_meta_stale(model.meta, true);
            ++report.models;
        }
    }
    return report;
}

}  // namespace alphashape
