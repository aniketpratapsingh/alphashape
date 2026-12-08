#pragma once

// Texture view mode: which of the model's texture layers the viewport shows.
//
// The model carries a diffuse page (Chunk::model_textures) and, when BuildTexture was asked for
// them, a normal, an occlusion and a displacement map (Chunk::model_texture_maps), one page per
// colour page. The viewport's renderer samples ONE page, so the mode is resolved on the CPU:
// build_scene() copies the selected layer's page into the scene's texture instead of the
// diffuse one, and the renderer stays unchanged. Switching the mode therefore costs one scene
// rebuild and one page upload.
//
// Pure data and functions: no Qt widget, no graphics API.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

#include <QString>

#include "image/image.hpp"

namespace alphashape {

class Chunk;

}  // namespace alphashape

namespace alphashape::gui {

enum class TextureViewMode : std::uint8_t { Diffuse, Normal, Occlusion, Displacement };

inline constexpr std::array<TextureViewMode, 4> kTextureViewModes = {
    TextureViewMode::Diffuse, TextureViewMode::Normal, TextureViewMode::Occlusion,
    TextureViewMode::Displacement};

/// The map kind a mode shows ("normal", "occlusion", "displacement"); empty for Diffuse. These
/// are the `kind` strings of TextureMap.
std::string texture_mode_kind(TextureViewMode mode);

/// The combo box text of a mode.
QString texture_mode_label(TextureViewMode mode);

/// The mode of a map kind; an unknown kind yields Diffuse.
TextureViewMode texture_mode_of_kind(const std::string& kind);

/// What the active model offers.
struct TextureFacts {
    /// The model has a UV layout (corner uvs for every face).
    bool has_uv = false;
    /// Per mode (indexed by the enum value): a non-empty first page exists.
    std::array<bool, 4> available = {false, false, false, false};

    bool operator==(const TextureFacts& other) const {
        return has_uv == other.has_uv && available == other.available;
    }
    bool is_available(TextureViewMode mode) const {
        return available[static_cast<std::size_t>(mode)];
    }
    /// True when the viewport has a texture control to offer at all.
    bool any() const { return has_uv || available[0] || available[1] || available[2] || available[3]; }
};

/// What `chunk`'s active model carries. Never throws.
TextureFacts texture_facts(const Chunk& chunk);

/// The page the viewport draws for `mode`: page 0 of the diffuse texture or of the map of that
/// kind. Null when the model has no such page, in which case the caller falls back to Diffuse.
const Image* texture_page_for(const Chunk& chunk, TextureViewMode mode);

}  // namespace alphashape::gui
