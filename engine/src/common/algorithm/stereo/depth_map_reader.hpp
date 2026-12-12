#pragma once

// One read surface over both depth-map storages.
//
// A depth-map set lives either in memory (the chunk's DepthMap vector, what
// BuildDepthMaps produces today) or on disk (a DepthMapStore). Consumers that
// only read maps — fusion, dense cloud, DEM, filters — should not care which.
// DepthMapReader is that seam: maps()/info() describe the set, read_band()
// returns a full-width strip of rows, and depth_at() answers a point query.
//
// Two implementations back it: an in-memory adapter over the chunk's vector
// (zero copies: read_band() copies only the rows it is asked for) and a
// store-backed adapter over a DepthMapStore. for_chunk() returns the
// store-backed one when the chunk carries a store, otherwise the in-memory one.

#include <cstdint>
#include <memory>
#include <vector>

#include "common/core/chunk.hpp"
#include "common/core/depth_map_store.hpp"

namespace alphashape {

class DepthMapReader {
public:
    virtual ~DepthMapReader() = default;

    /// The maps this reader exposes, in the set's order.
    virtual const std::vector<DepthMapInfo>& maps() const = 0;

    /// The info for `camera_id`, or nullptr when the set has no map for it.
    virtual const DepthMapInfo* info(std::int32_t camera_id) const = 0;

    /// A DepthTile covering the full map width and `rows` rows starting at
    /// `row0`. Rows past the map's height are clamped; a row0 at or past the
    /// height yields an empty tile. Throws ValueError for an unknown camera.
    virtual DepthTile read_band(std::int32_t camera_id, int row0, int rows) const = 0;

    /// Depth at depth-map pixel (x, y), or -1.0f when outside the map.
    virtual float depth_at(std::int32_t camera_id, int x, int y) const = 0;

    /// One whole map, assembled from the set. Bounded: a single map is held,
    /// never the whole set. Consumers whose inner loop is parallel over rows
    /// (and so cannot read a band per row) use this one map at a time.
    virtual DepthMap read_map(std::int32_t camera_id) const = 0;

    /// The map itself when the reader holds it in memory (no copy), otherwise
    /// nullptr. Lets a consumer skip read_map()'s copy for an in-memory set;
    /// use MapView rather than calling this directly.
    virtual const DepthMap* borrow_map(std::int32_t camera_id) const {
        (void)camera_id;
        return nullptr;
    }

    /// The adapter over a chunk's active depth-map set: the store-backed one
    /// when the chunk carries a store, otherwise the in-memory one. The chunk
    /// (and its store) is borrowed and must outlive the reader.
    static std::unique_ptr<DepthMapReader> for_chunk(const Chunk& chunk);

    /// The in-memory adapter over a bare vector of maps (tests, callers that
    /// hold maps outside a chunk). The vector is borrowed.
    static std::unique_ptr<DepthMapReader> for_maps(const std::vector<DepthMap>& maps);

    /// The in-memory adapter over one map (a caller that holds a single map,
    /// e.g. a fusion input). The map is borrowed.
    static std::unique_ptr<DepthMapReader> for_map(const DepthMap& map);

    /// The store-backed adapter. The store is borrowed and must outlive the
    /// reader.
    static std::unique_ptr<DepthMapReader> for_store(const DepthMapStore& store);
};

/// One map of a set, either borrowed from an in-memory reader or assembled from
/// a store. Holds at most one map: constructing it for the next camera lets the
/// previous one go. Throws ValueError for a camera the set lacks.
class MapView {
public:
    MapView(const DepthMapReader& reader, std::int32_t camera_id) {
        ptr_ = reader.borrow_map(camera_id);
        if (ptr_ == nullptr) {
            owned_ = reader.read_map(camera_id);
            ptr_ = &owned_;
        }
    }
    MapView(const MapView&) = delete;
    MapView& operator=(const MapView&) = delete;

    const DepthMap& get() const { return *ptr_; }
    const DepthMap& operator*() const { return *ptr_; }
    const DepthMap* operator->() const { return ptr_; }

private:
    const DepthMap* ptr_ = nullptr;
    DepthMap owned_;
};

}  // namespace alphashape
