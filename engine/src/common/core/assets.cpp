#include "common/core/assets.hpp"

#include <cstddef>

namespace alphashape {
namespace asset_detail {

bool images_equal(const Image& a, const Image& b) {
    if (a.width() != b.width() || a.height() != b.height() ||
        a.channels() != b.channels()) {
        return false;
    }
    if (a.size_bytes() != b.size_bytes()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size_bytes(); ++i) {
        if (a.data()[i] != b.data()[i]) {
            return false;
        }
    }
    return true;
}

}  // namespace asset_detail

bool ModelAsset::has_store_pages() const {
    for (const auto& store : page_stores) {
        if (store) {
            return true;
        }
    }
    return false;
}

Image ModelAsset::texture_page(std::size_t i) const {
    if (i < page_stores.size() && page_stores[i]) {
        return page_stores[i]->compose();
    }
    return textures.at(i);
}

std::vector<Image> ModelAsset::texture_pages() const {
    std::vector<Image> pages;
    pages.reserve(textures.size());
    for (std::size_t i = 0; i < textures.size(); ++i) {
        pages.push_back(texture_page(i));
    }
    return pages;
}

void ModelAsset::materialise_textures() {
    if (!has_store_pages()) {
        page_stores.clear();
        return;
    }
    for (std::size_t i = 0; i < page_stores.size() && i < textures.size(); ++i) {
        if (page_stores[i]) {
            textures[i] = page_stores[i]->compose();
        }
    }
    page_stores.clear();
}

}  // namespace alphashape
