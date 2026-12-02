#include "common/algorithm/mask/mask_application.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>

namespace alphashape {
namespace {

const char* const kStageKeys[] = {"masks/apply/matching", "masks/apply/depth_maps",
                                  "masks/apply/mesh", "masks/apply/texture",
                                  "masks/apply/ortho"};

void read_flag(const Meta& meta, const char* key, bool& flag) {
    const std::string* value = meta.find(key);
    if (value == nullptr) {
        return;
    }
    if (*value == "1") {
        flag = true;
    } else if (*value == "0") {
        flag = false;
    }
}

}  // namespace

MaskApplication default_mask_application(const Meta& chunk_meta) {
    MaskApplication application;
    read_flag(chunk_meta, kStageKeys[0], application.matching);
    read_flag(chunk_meta, kStageKeys[1], application.depth_maps);
    read_flag(chunk_meta, kStageKeys[2], application.mesh);
    read_flag(chunk_meta, kStageKeys[3], application.texture);
    read_flag(chunk_meta, kStageKeys[4], application.ortho);
    return application;
}

void write_mask_application(Meta& chunk_meta, const MaskApplication& application) {
    const bool values[] = {application.matching, application.depth_maps, application.mesh,
                           application.texture, application.ortho};
    for (std::size_t i = 0; i < 5; ++i) {
        chunk_meta.set(kStageKeys[i], values[i] ? "1" : "0");
    }
}

namespace mask {

double masked_fraction(const Mask& mask) {
    if (mask.data.empty()) {
        return 0.0;
    }
    const double set = mask_set_fraction(mask);
    return mask.invert ? set : 1.0 - set;
}

bool keypoint_is_masked(const Mask& mask, double x, double y, int image_width,
                        int image_height) {
    if (!mask.is_valid() || image_width <= 0 || image_height <= 0) {
        return false;
    }
    const double px = std::floor((x + 0.5) * mask.width / image_width);
    const double py = std::floor((y + 0.5) * mask.height / image_height);
    return !mask.uses_pixel(static_cast<int>(px), static_cast<int>(py));
}

bool near_mask_boundary(const Mask& mask, int x, int y, int ring) {
    if (!mask.is_valid() || x < 0 || y < 0 || x >= mask.width || y >= mask.height) {
        return false;
    }
    const bool centre = mask.uses_pixel(x, y);
    const int y0 = std::max(0, y - ring);
    const int y1 = std::min(mask.height - 1, y + ring);
    const int x0 = std::max(0, x - ring);
    const int x1 = std::min(mask.width - 1, x + ring);
    for (int v = y0; v <= y1; ++v) {
        for (int u = x0; u <= x1; ++u) {
            if (mask.uses_pixel(u, v) != centre) {
                return true;
            }
        }
    }
    return false;
}

bool keypoint_near_mask_boundary(const Mask& mask, double x, double y, int image_width,
                                 int image_height, int ring) {
    if (!mask.is_valid() || image_width <= 0 || image_height <= 0) {
        return false;
    }
    const int px = static_cast<int>(std::floor((x + 0.5) * mask.width / image_width));
    const int py = static_cast<int>(std::floor((y + 0.5) * mask.height / image_height));
    return near_mask_boundary(mask, px, py, ring);
}

const Mask* matching_mask(const Chunk& chunk, std::int32_t camera_id, bool apply_masks) {
    if (!apply_masks || !default_mask_application(chunk.meta()).matching) {
        return nullptr;
    }
    const Mask* found = chunk.find_mask(camera_id);
    return (found != nullptr && found->is_valid()) ? found : nullptr;
}

}  // namespace mask
}  // namespace alphashape
