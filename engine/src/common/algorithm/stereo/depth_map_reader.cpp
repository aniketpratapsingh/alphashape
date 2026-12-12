#include "common/algorithm/stereo/depth_map_reader.hpp"

#include <algorithm>
#include <utility>

#include "base/utils/error.hpp"

namespace alphashape {

namespace {

/// Build the DepthMapInfo list for a vector of in-memory maps. The tile
/// geometry is derived the same way DepthMapStore::create() derives it, so a
/// band read through either adapter has identical dimensions.
std::vector<DepthMapInfo> infos_for(const std::vector<DepthMap>& maps) {
    std::vector<DepthMapInfo> infos;
    infos.reserve(maps.size());
    for (const DepthMap& map : maps) {
        DepthMapInfo info;
        info.camera_id = map.camera_id;
        info.width = map.width;
        info.height = map.height;
        info.downscale = map.downscale;
        info.tile_size = 512;
        info.tile_cols = map.width <= 0 ? 0 : (map.width + info.tile_size - 1) / info.tile_size;
        info.tile_rows = map.height <= 0 ? 0 : (map.height + info.tile_size - 1) / info.tile_size;
        info.has_normals = !map.normals.empty();
        info.has_confidence = !map.confidence.empty();
        info.has_flags = !map.flags.empty();
        info.filter_mode = map.filter_mode;
        info.alignment_fingerprint = map.alignment_fingerprint;
        infos.push_back(info);
    }
    return infos;
}

const DepthMap* find_map(const std::vector<DepthMap>& maps, std::int32_t camera_id) {
    for (const DepthMap& map : maps) {
        if (map.camera_id == camera_id) {
            return &map;
        }
    }
    return nullptr;
}

/// In-memory adapter: reads straight out of the chunk's DepthMap vector.
class MemoryDepthMapReader final : public DepthMapReader {
public:
    explicit MemoryDepthMapReader(const std::vector<DepthMap>& maps)
        : maps_(maps), infos_(infos_for(maps)) {}

    const std::vector<DepthMapInfo>& maps() const override { return infos_; }

    const DepthMapInfo* info(std::int32_t camera_id) const override {
        for (const DepthMapInfo& mi : infos_) {
            if (mi.camera_id == camera_id) {
                return &mi;
            }
        }
        return nullptr;
    }

    DepthTile read_band(std::int32_t camera_id, int row0, int rows) const override {
        const DepthMap* map = find_map(maps_, camera_id);
        if (map == nullptr) {
            throw ValueError("depth map reader: no map for camera " +
                             std::to_string(camera_id));
        }
        DepthTile tile;
        if (row0 < 0) {
            row0 = 0;
        }
        if (row0 >= map->height || rows <= 0) {
            return tile;
        }
        const int y1 = std::min(map->height, row0 + rows);
        const int band_rows = y1 - row0;
        const std::size_t width = static_cast<std::size_t>(map->width);
        const std::size_t pixels = width * static_cast<std::size_t>(band_rows);
        tile.width = map->width;
        tile.height = band_rows;
        tile.depth.resize(pixels);
        const std::size_t src0 = static_cast<std::size_t>(row0) * width;
        std::copy(map->depths.begin() + static_cast<std::ptrdiff_t>(src0),
                  map->depths.begin() + static_cast<std::ptrdiff_t>(src0 + pixels),
                  tile.depth.begin());
        if (!map->normals.empty()) {
            tile.normals.resize(pixels * 3U);
            const std::size_t n0 = src0 * 3U;
            std::copy(map->normals.begin() + static_cast<std::ptrdiff_t>(n0),
                      map->normals.begin() + static_cast<std::ptrdiff_t>(n0 + pixels * 3U),
                      tile.normals.begin());
        }
        if (!map->confidence.empty()) {
            tile.confidence.resize(pixels);
            std::copy(map->confidence.begin() + static_cast<std::ptrdiff_t>(src0),
                      map->confidence.begin() + static_cast<std::ptrdiff_t>(src0 + pixels),
                      tile.confidence.begin());
        }
        if (!map->flags.empty()) {
            tile.flags.resize(pixels);
            std::copy(map->flags.begin() + static_cast<std::ptrdiff_t>(src0),
                      map->flags.begin() + static_cast<std::ptrdiff_t>(src0 + pixels),
                      tile.flags.begin());
        }
        return tile;
    }

    float depth_at(std::int32_t camera_id, int x, int y) const override {
        const DepthMap* map = find_map(maps_, camera_id);
        if (map == nullptr) {
            throw ValueError("depth map reader: no map for camera " +
                             std::to_string(camera_id));
        }
        if (x < 0 || y < 0 || x >= map->width || y >= map->height) {
            return -1.0F;
        }
        const std::size_t index =
            static_cast<std::size_t>(y) * static_cast<std::size_t>(map->width) +
            static_cast<std::size_t>(x);
        return map->depths[index];
    }

    const DepthMap* borrow_map(std::int32_t camera_id) const override {
        return find_map(maps_, camera_id);
    }

    DepthMap read_map(std::int32_t camera_id) const override {
        const DepthMap* map = find_map(maps_, camera_id);
        if (map == nullptr) {
            throw ValueError("depth map reader: no map for camera " +
                             std::to_string(camera_id));
        }
        return *map;
    }

private:
    const std::vector<DepthMap>& maps_;
    std::vector<DepthMapInfo> infos_;
};

/// Store-backed adapter: delegates to the DepthMapStore.
class StoreDepthMapReader final : public DepthMapReader {
public:
    explicit StoreDepthMapReader(const DepthMapStore& store) : store_(store) {}

    const std::vector<DepthMapInfo>& maps() const override { return store_.maps(); }

    const DepthMapInfo* info(std::int32_t camera_id) const override {
        return store_.info(camera_id);
    }

    DepthTile read_band(std::int32_t camera_id, int row0, int rows) const override {
        const DepthMapInfo* mi = store_.info(camera_id);
        if (mi == nullptr) {
            throw ValueError("depth map reader: no map for camera " +
                             std::to_string(camera_id));
        }
        DepthTile tile;
        if (row0 < 0) {
            row0 = 0;
        }
        if (row0 >= mi->height || rows <= 0) {
            return tile;
        }
        const int y1 = std::min(mi->height, row0 + rows);
        const int band_rows = y1 - row0;
        const std::size_t width = static_cast<std::size_t>(mi->width);
        const std::size_t pixels = width * static_cast<std::size_t>(band_rows);
        tile.width = mi->width;
        tile.height = band_rows;
        tile.depth.assign(pixels, -1.0F);
        if (mi->has_normals) {
            tile.normals.assign(pixels * 3U, 0.0F);
        }
        if (mi->has_confidence) {
            tile.confidence.assign(pixels, 0.0F);
        }
        if (mi->has_flags) {
            tile.flags.assign(pixels, 0U);
        }
        // Copy each overlapping tile's rows into the band.
        const int ty0 = row0 / mi->tile_size;
        const int ty1 = (y1 - 1) / mi->tile_size;
        for (int ty = ty0; ty <= ty1; ++ty) {
            for (int tx = 0; tx < mi->tile_cols; ++tx) {
                DepthTile src;
                if (!store_.read_tile(camera_id, tx, ty, src)) {
                    continue;
                }
                const int tile_y0 = ty * mi->tile_size;
                const int tile_x0 = tx * mi->tile_size;
                for (int ly = 0; ly < src.height; ++ly) {
                    const int gy = tile_y0 + ly;
                    if (gy < row0 || gy >= y1) {
                        continue;
                    }
                    const std::size_t dst_row =
                        static_cast<std::size_t>(gy - row0) * width;
                    const std::size_t src_row =
                        static_cast<std::size_t>(ly) * static_cast<std::size_t>(src.width);
                    for (int lx = 0; lx < src.width; ++lx) {
                        const std::size_t dst = dst_row + static_cast<std::size_t>(tile_x0 + lx);
                        const std::size_t s = src_row + static_cast<std::size_t>(lx);
                        tile.depth[dst] = src.depth[s];
                        if (!src.normals.empty()) {
                            tile.normals[dst * 3U + 0U] = src.normals[s * 3U + 0U];
                            tile.normals[dst * 3U + 1U] = src.normals[s * 3U + 1U];
                            tile.normals[dst * 3U + 2U] = src.normals[s * 3U + 2U];
                        }
                        if (!src.confidence.empty()) {
                            tile.confidence[dst] = src.confidence[s];
                        }
                        if (!src.flags.empty()) {
                            tile.flags[dst] = src.flags[s];
                        }
                    }
                }
            }
        }
        return tile;
    }

    float depth_at(std::int32_t camera_id, int x, int y) const override {
        return store_.depth_at(camera_id, x, y);
    }

    DepthMap read_map(std::int32_t camera_id) const override {
        const DepthMapInfo* mi = store_.info(camera_id);
        if (mi == nullptr) {
            throw ValueError("depth map reader: no map for camera " +
                             std::to_string(camera_id));
        }
        DepthMap map;
        map.camera_id = mi->camera_id;
        map.width = mi->width;
        map.height = mi->height;
        map.downscale = mi->downscale;
        map.filter_mode = mi->filter_mode;
        map.alignment_fingerprint = mi->alignment_fingerprint;
        const std::size_t pixels =
            static_cast<std::size_t>(mi->width) * static_cast<std::size_t>(mi->height);
        map.depths.assign(pixels, -1.0F);
        if (mi->has_normals) {
            map.normals.assign(pixels * 3U, 0.0F);
        }
        if (mi->has_confidence) {
            map.confidence.assign(pixels, 0.0F);
        }
        if (mi->has_flags) {
            map.flags.assign(pixels, 0U);
        }
        // Assemble from the tiles, row-major, exactly as read_band() would.
        for (int ty = 0; ty < mi->tile_rows; ++ty) {
            for (int tx = 0; tx < mi->tile_cols; ++tx) {
                DepthTile src;
                if (!store_.read_tile(camera_id, tx, ty, src)) {
                    continue;
                }
                const int tile_y0 = ty * mi->tile_size;
                const int tile_x0 = tx * mi->tile_size;
                for (int ly = 0; ly < src.height; ++ly) {
                    const std::size_t dst_row =
                        static_cast<std::size_t>(tile_y0 + ly) *
                        static_cast<std::size_t>(mi->width);
                    const std::size_t src_row =
                        static_cast<std::size_t>(ly) * static_cast<std::size_t>(src.width);
                    for (int lx = 0; lx < src.width; ++lx) {
                        const std::size_t dst = dst_row + static_cast<std::size_t>(tile_x0 + lx);
                        const std::size_t s = src_row + static_cast<std::size_t>(lx);
                        map.depths[dst] = src.depth[s];
                        if (!src.normals.empty()) {
                            map.normals[dst * 3U + 0U] = src.normals[s * 3U + 0U];
                            map.normals[dst * 3U + 1U] = src.normals[s * 3U + 1U];
                            map.normals[dst * 3U + 2U] = src.normals[s * 3U + 2U];
                        }
                        if (!src.confidence.empty()) {
                            map.confidence[dst] = src.confidence[s];
                        }
                        if (!src.flags.empty()) {
                            map.flags[dst] = src.flags[s];
                        }
                    }
                }
            }
        }
        return map;
    }

private:
    const DepthMapStore& store_;
};

}  // namespace

std::unique_ptr<DepthMapReader> DepthMapReader::for_chunk(const Chunk& chunk) {
    if (const std::shared_ptr<const DepthMapStore>& store = chunk.depth_map_store();
        store != nullptr) {
        return std::make_unique<StoreDepthMapReader>(*store);
    }
    return std::make_unique<MemoryDepthMapReader>(chunk.depth_maps());
}

std::unique_ptr<DepthMapReader> DepthMapReader::for_maps(const std::vector<DepthMap>& maps) {
    return std::make_unique<MemoryDepthMapReader>(maps);
}

std::unique_ptr<DepthMapReader> DepthMapReader::for_map(const DepthMap& map) {
    return std::make_unique<MemoryDepthMapReader>(std::vector<DepthMap>{map});
}

std::unique_ptr<DepthMapReader> DepthMapReader::for_store(const DepthMapStore& store) {
    return std::make_unique<StoreDepthMapReader>(store);
}

}  // namespace alphashape
