#pragma once

// Asset containers: the multi-instance form of every
// derived product. A chunk may hold any number of point clouds, depth-map
// sets, elevations, orthomosaics, tiled models, panoramas and models, each
// with its own label, group and free-form metadata.
//
// NOTE ON INCLUDES: this header deliberately does not include
// `common/core/chunk.hpp` (chunk.hpp includes this one, and DepthMap lives
// there). `DepthMap` is forward-declared, which is enough to declare the
// `DepthMapsAsset` alias; include chunk.hpp before instantiating that alias.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common/core/lazy_asset.hpp"
#include "common/core/types.hpp"
#include "image/image.hpp"
#include "model/mesh/mesh.hpp"
#include "model/mesh/point_cloud.hpp"
#include "model/raster/geo_raster.hpp"

namespace alphashape {

struct DepthMap;    // defined in common/core/chunk.hpp
struct Elevation;   // defined in common/core/chunk.hpp
struct Orthomosaic; // defined in common/core/chunk.hpp

namespace asset_detail {

/// Image carries no operator==; compare geometry and pixel bytes exactly.
bool images_equal(const Image& a, const Image& b);

/// Deep value comparison used by AssetSlot. The generic case defers to the
/// type's own ==.
template <class T>
bool value_equal(const T& a, const T& b) {
    return a == b;
}

inline bool value_equal(const Image& a, const Image& b) {
    return images_equal(a, b);
}

}  // namespace asset_detail

/// One asset instance. `data` is a shared pointer so a slot can be copied
/// cheaply through the undo stack; it is never null (the constructors and the
/// default member initialiser guarantee it).
///
/// Equality is by value: id, label, group, enabled flag, metadata and the
/// pointed-to object compared deeply — never the pointer identity.
template <class T>
struct AssetSlot {
    using value_type = T;

    std::int32_t id = -1;
    std::string label;
    std::int32_t group_id = -1;
    bool enabled = true;
    Meta meta;
    std::shared_ptr<T> data = std::make_shared<T>();
    /// Set when the payload was left in the project archive at load. `data` is
    /// then an empty placeholder until ensure_loaded() decodes it; the Chunk
    /// accessors call that, so only the project reader and writer (which use
    /// the Chunk::*_unloaded() views) ever see a placeholder. The state stays
    /// attached after the load, so slot copies agree on what was decoded.
    std::shared_ptr<LazyAsset> lazy;

    /// True while the payload is still in the archive.
    bool pending() const { return lazy != nullptr && !lazy->loaded(); }

    /// Decode the payload now if it is still in the archive.
    void ensure_loaded() const {
        if (lazy != nullptr) {
            lazy->ensure(const_cast<AssetSlot*>(this));
        }
    }

    bool operator==(const AssetSlot& other) const {
        ensure_loaded();
        other.ensure_loaded();
        if (id != other.id || label != other.label ||
            group_id != other.group_id || enabled != other.enabled) {
            return false;
        }
        if (!(meta == other.meta)) {
            return false;
        }
        if (!data || !other.data) {
            return data == other.data;
        }
        return asset_detail::value_equal(*data, *other.data);
    }

    bool operator!=(const AssetSlot& other) const { return !(*this == other); }
};

/// Decode every payload of `slots` that is still in the project archive.
template <class Slot>
void ensure_all_loaded(const std::vector<Slot>& slots) {
    for (const Slot& slot : slots) {
        slot.ensure_loaded();
    }
}

using PointCloudAsset = AssetSlot<PointCloud>;
using DepthMapsAsset = AssetSlot<std::vector<DepthMap>>;
using ElevationAsset = AssetSlot<Elevation>;
using OrthomosaicAsset = AssetSlot<Orthomosaic>;

/// Find an asset by id in one of a chunk's asset vectors; nullptr when no slot
/// carries that id. `id` -1 never matches, which is what makes "active id" work
/// as -1 for an empty container.
template <class Slot>
Slot* find_asset(std::vector<Slot>& slots, std::int32_t id) {
    for (auto& slot : slots) {
        if (slot.id == id) {
            return &slot;
        }
    }
    return nullptr;
}

template <class Slot>
const Slot* find_asset(const std::vector<Slot>& slots, std::int32_t id) {
    for (const auto& slot : slots) {
        if (slot.id == id) {
            return &slot;
        }
    }
    return nullptr;
}

/// Opaque tiled-model payload. The builder and the SLPK/3D-tiles writer are
/// not implemented yet; until then the asset carries bytes through unchanged.
struct TiledModel {
    std::vector<std::uint8_t> payload;

    bool operator==(const TiledModel&) const = default;
};

using TiledModelAsset = AssetSlot<TiledModel>;
using PanoramaAsset = AssetSlot<Image>;

/// One non-colour texture of a model: a normal, occlusion or displacement map
/// baked against the same UV layout as the colour pages, one image per page.
/// `kind` is "normal", "occlusion" or "displacement". A displacement page is
/// 8-bit and stores height as (h - range_lo) / (range_hi - range_lo) * 255; the
/// other kinds leave the range at zero.
struct TextureMap {
    std::string kind;
    std::vector<Image> pages;
    float range_lo = 0.0F;
    float range_hi = 0.0F;

    bool operator==(const TextureMap& other) const {
        if (kind != other.kind || range_lo != other.range_lo || range_hi != other.range_hi ||
            pages.size() != other.pages.size()) {
            return false;
        }
        for (std::size_t i = 0; i < pages.size(); ++i) {
            if (!asset_detail::images_equal(pages[i], other.pages[i])) {
                return false;
            }
        }
        return true;
    }
};

/// A texture page that lives on disk. A model asset holds one per store-backed
/// page and composes it into an Image only for a consumer that needs the whole
/// page (see ModelAsset::texture_page). The tiled baker's page store derives
/// from this, so the core layer needs no knowledge of the texturing code.
class TexturePageSource {
public:
    virtual ~TexturePageSource() = default;
    virtual int width() const = 0;
    virtual int height() const = 0;
    virtual int channels() const = 0;
    /// The whole page as one Image. Allocates width x height x channels bytes
    /// and logs a warning with that size: it defeats the page's out-of-core
    /// saving for as long as the Image lives.
    virtual Image compose() const = 0;
};

/// A textured model. Extends the generic slot with the texture pages and the
/// id of the asset the mesh was built from (a depth-map set or a point cloud),
/// which is what Metashape's model-source link records.
struct ModelAsset : AssetSlot<Mesh> {
    std::vector<Image> textures;
    /// Disk-backed pages, parallel to `textures` (or empty). Entry i being
    /// non-null means page i lives on disk and `textures[i]` is an EMPTY
    /// placeholder, so the page count stays `textures.size()`. A consumer that
    /// reads `textures[i]` directly must go through texture_page() or call
    /// materialise_textures() first.
    std::vector<std::shared_ptr<TexturePageSource>> page_stores;
    /// Normal / occlusion / displacement maps; empty for a model that has none,
    /// in which case it is stored exactly as before they existed.
    std::vector<TextureMap> maps;
    std::int64_t source_id = -1;

    /// True when at least one page lives on disk.
    bool has_store_pages() const;

    /// Page `i` as an Image: the in-memory page, or the composed store page.
    Image texture_page(std::size_t i) const;

    /// Every page as an Image (composing the disk-backed ones).
    std::vector<Image> texture_pages() const;

    /// Compose every disk-backed page into `textures` and drop the handles, so
    /// `textures` holds the whole model afterwards. A no-op without store pages.
    void materialise_textures();

    bool operator==(const ModelAsset& other) const {
        if (!AssetSlot<Mesh>::operator==(other)) {
            return false;
        }
        if (source_id != other.source_id || textures.size() != other.textures.size() ||
            maps != other.maps) {
            return false;
        }
        if (has_store_pages() || other.has_store_pages()) {
            for (std::size_t i = 0; i < textures.size(); ++i) {
                if (!asset_detail::images_equal(texture_page(i), other.texture_page(i))) {
                    return false;
                }
            }
            return true;
        }
        for (std::size_t i = 0; i < textures.size(); ++i) {
            if (!asset_detail::images_equal(textures[i], other.textures[i])) {
                return false;
            }
        }
        return true;
    }

    bool operator!=(const ModelAsset& other) const { return !(*this == other); }
};

}  // namespace alphashape
