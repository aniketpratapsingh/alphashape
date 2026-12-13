#include "apps/gui/viewer/texture_tools.hpp"

#include <QCoreApplication>

#include "common/core/assets.hpp"
#include "common/core/chunk.hpp"
#include "model/mesh/mesh.hpp"

namespace alphashape::gui {

std::string texture_mode_kind(TextureViewMode mode) {
    switch (mode) {
        case TextureViewMode::Normal:
            return "normal";
        case TextureViewMode::Occlusion:
            return "occlusion";
        case TextureViewMode::Displacement:
            return "displacement";
        case TextureViewMode::Diffuse:
            break;
    }
    return {};
}

QString texture_mode_label(TextureViewMode mode) {
    switch (mode) {
        case TextureViewMode::Normal:
            return QCoreApplication::translate("TextureTools", "Normal");
        case TextureViewMode::Occlusion:
            return QCoreApplication::translate("TextureTools", "Occlusion");
        case TextureViewMode::Displacement:
            return QCoreApplication::translate("TextureTools", "Displacement");
        case TextureViewMode::Diffuse:
            break;
    }
    return QCoreApplication::translate("TextureTools", "Diffuse");
}

TextureViewMode texture_mode_of_kind(const std::string& kind) {
    for (TextureViewMode mode : kTextureViewModes) {
        if (mode != TextureViewMode::Diffuse && texture_mode_kind(mode) == kind) {
            return mode;
        }
    }
    return TextureViewMode::Diffuse;
}

const Image* texture_page_for(const Chunk& chunk, TextureViewMode mode) {
    if (mode == TextureViewMode::Diffuse) {
        const std::vector<Image>& pages = chunk.model_textures();
        return !pages.empty() && !pages.front().empty() ? &pages.front() : nullptr;
    }
    const std::string kind = texture_mode_kind(mode);
    for (const TextureMap& map : chunk.model_texture_maps()) {
        if (map.kind == kind) {
            return !map.pages.empty() && !map.pages.front().empty() ? &map.pages.front()
                                                                    : nullptr;
        }
    }
    return nullptr;
}

TextureFacts texture_facts(const Chunk& chunk) {
    TextureFacts facts;
    const Mesh& mesh = chunk.model();
    facts.has_uv = !mesh.empty() && !mesh.uvs.empty() && mesh.uv_faces.size() == mesh.faces.size();
    for (TextureViewMode mode : kTextureViewModes) {
        if (mode == TextureViewMode::Diffuse) {
            // Asking whether page 0 exists must not compose a disk-backed page.
            const ModelAsset* slot = chunk.active_model_slot();
            const bool stored = slot != nullptr && !slot->page_stores.empty() &&
                                slot->page_stores.front() != nullptr;
            facts.available[static_cast<std::size_t>(mode)] =
                stored || (slot != nullptr && !slot->textures.empty() &&
                           !slot->textures.front().empty());
            continue;
        }
        facts.available[static_cast<std::size_t>(mode)] = texture_page_for(chunk, mode) != nullptr;
    }
    return facts;
}

}  // namespace alphashape::gui
