#include "common/algorithm/mesh/volume_halo_cache.hpp"

#include <algorithm>

#include "base/utils/error.hpp"

namespace alphashape::meshing {

VolumeHaloCache::VolumeHaloCache(int nx, int ny, int components)
    : nx_(nx), ny_(ny), components_(components) {
    if (nx < 1 || ny < 1 || components < 1) {
        throw ValueError("VolumeHaloCache: extent and component count must be positive");
    }
    data_.assign(static_cast<std::size_t>(nx) * static_cast<std::size_t>(ny) *
                     static_cast<std::size_t>(components),
                 0.0F);
}

void VolumeHaloCache::clear() {
    std::fill(data_.begin(), data_.end(), 0.0F);
    valid_ = false;
}

float* VolumeHaloCache::plane(int c) {
    return data_.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(nx_) *
                              static_cast<std::size_t>(ny_);
}

const float* VolumeHaloCache::plane(int c) const {
    return data_.data() + static_cast<std::size_t>(c) * static_cast<std::size_t>(nx_) *
                              static_cast<std::size_t>(ny_);
}

}  // namespace alphashape::meshing
