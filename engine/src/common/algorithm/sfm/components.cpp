#include "common/algorithm/sfm/components.hpp"

#include <cstddef>
#include <string>
#include <utility>

namespace alphashape::sfm {

void store_components(Chunk& chunk, const std::vector<std::vector<std::int32_t>>& camera_sets) {
    std::vector<Component> components;
    components.reserve(camera_sets.size());
    for (std::size_t i = 0; i < camera_sets.size(); ++i) {
        Component component;
        component.id = chunk.allocate_id();
        component.label = "Component " + std::to_string(i + 1);
        component.camera_ids = camera_sets[i];
        component.placed = (i == 0);
        components.push_back(std::move(component));
    }
    chunk.components() = std::move(components);
}

}  // namespace alphashape::sfm
