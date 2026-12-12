#pragma once

// The boundary planes a z-slab sweep carries from one slab to the next.
//
// A sweep over an out-of-core volume (volume_sweep.hpp) visits the lattice in
// slabs of whole brick layers. A derivative that crosses a slab border needs
// a value that lives in the neighbouring slab: the dual variables of the plane
// just below the slab (the divergence and the transposed symmetric gradient
// look one voxel backwards). VolumeHaloCache holds those planes, one float
// image of the lattice cross-section per component, and nothing else, so its
// size is components * nx * ny floats whatever the slab height.

#include <cstddef>
#include <vector>

namespace alphashape::meshing {

class VolumeHaloCache {
public:
    VolumeHaloCache() = default;
    VolumeHaloCache(int nx, int ny, int components);

    /// Zero every plane and mark the cache as holding nothing.
    void clear();
    /// True once a slab has stored its last plane here.
    bool valid() const { return valid_; }
    void mark_valid() { valid_ = true; }

    int components() const { return components_; }
    /// Bytes held by the planes.
    std::size_t bytes() const { return data_.size() * sizeof(float); }

    /// Component `c`, nx * ny floats, x fastest.
    float* plane(int c);
    const float* plane(int c) const;

private:
    int nx_ = 0;
    int ny_ = 0;
    int components_ = 0;
    bool valid_ = false;
    std::vector<float> data_;
};

}  // namespace alphashape::meshing
