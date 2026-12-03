#pragma once

// Mask edit command (WP-15.15): one undoable edit of one camera's mask.
//
// A mask can be 20 MB at full resolution and the undo stack keeps up to a hundred entries, so a
// brush stroke does not store two copies of the mask. The command records only the bounding
// rectangle of the pixels the edit changed, with the bytes they had before and after. Applying
// writes the "after" bytes into that rectangle, reverting writes the "before" bytes.
//
// When the camera has no mask yet the edit creates one (every pixel 255, "use this pixel",
// kind Drawn, no inversion) and reverting removes it again, so an undo restores "no mask"
// exactly rather than leaving an all-255 mask behind.

#include <cstdint>
#include <memory>
#include <vector>

#include "common/commands/command.hpp"

namespace alphashape {

/// An axis-aligned pixel rectangle: [x, x + width) x [y, y + height).
struct MaskRect {
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;

    bool empty() const { return width <= 0 || height <= 0; }
};

/// The bytes of `rect` before and after an edit, row by row (width * height each).
///
/// Throws ValueError from apply() when the chunk or camera is missing, when an existing mask
/// is not `mask_width` x `mask_height`, or when the rectangle does not lie inside the mask or
/// the byte counts do not match it.
std::unique_ptr<AbstractCommand> make_edit_mask_region_command(
    std::int32_t chunk_id, std::int32_t camera_id, int mask_width, int mask_height,
    MaskRect rect, std::vector<std::uint8_t> before, std::vector<std::uint8_t> after,
    std::string name = "Edit mask");

}  // namespace alphashape
