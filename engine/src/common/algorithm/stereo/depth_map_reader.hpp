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
// store-backed adapter over a DepthMapStore. for_chunk() returns the in-memory
// one today, because the chunk has no store yet; a later change switches it
// once the chunk can hold a store.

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

    /// The in-memory adapter over a chunk's active depth-map set. The chunk is
    /// borrowed and must outlive the reader.
    static std::unique_ptr<DepthMapReader> for_chunk(const Chunk& chunk);

    /// The in-memory adapter over a bare vector of maps (tests, callers that
    /// hold maps outside a chunk). The vector is borrowed.
    static std::unique_ptr<DepthMapReader> for_maps(const std::vector<DepthMap>& maps);

    /// The store-backed adapter. The store is borrowed and must outlive the
    /// reader.
    static std::unique_ptr<DepthMapReader> for_store(const DepthMapStore& store);
};

}  // namespace alphashape
