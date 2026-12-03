#include "common/commands/mask_commands.hpp"

#include <cstddef>
#include <string>
#include <utility>

#include "base/utils/error.hpp"
#include "common/core/chunk.hpp"
#include "common/core/mask.hpp"

namespace alphashape {
namespace {

Chunk* find_chunk_in(Document& document, std::int32_t chunk_id) {
    for (auto& workspace : document.workspaces()) {
        if (Chunk* chunk = workspace->find_chunk(chunk_id)) {
            return chunk;
        }
    }
    return nullptr;
}

class EditMaskRegionCommand : public AbstractCommand {
public:
    EditMaskRegionCommand(std::int32_t chunk_id, std::int32_t camera_id, int width, int height,
                          MaskRect rect, std::vector<std::uint8_t> before,
                          std::vector<std::uint8_t> after, std::string name)
        : chunk_id_(chunk_id),
          camera_id_(camera_id),
          width_(width),
          height_(height),
          rect_(rect),
          before_(std::move(before)),
          after_(std::move(after)),
          name_(std::move(name)) {}

    std::string name() const override { return name_; }

    void apply(Document& document) override {
        Chunk& chunk = require_chunk(document);
        validate_shape();
        const Mask* existing = chunk.find_mask(camera_id_);
        Mask mask;
        if (existing == nullptr) {
            mask.camera_id = camera_id_;
            mask.width = width_;
            mask.height = height_;
            mask.invert = false;
            mask.kind = MaskKind::Drawn;
            mask.data.assign(static_cast<std::size_t>(width_) * static_cast<std::size_t>(height_),
                             std::uint8_t{255});
            created_ = true;
        } else {
            if (existing->width != width_ || existing->height != height_) {
                throw ValueError("edit mask: the mask of camera " + std::to_string(camera_id_) +
                                 " has another size than the edit");
            }
            mask = *existing;
            created_ = false;
            previous_kind_ = existing->kind;
            previous_source_ = existing->source;
        }
        write(mask, after_);
        if (!created_) {
            mask.kind = MaskKind::Drawn;
            mask.source.clear();
        }
        chunk.set_mask(std::move(mask));
    }

    void revert(Document& document) override {
        Chunk& chunk = require_chunk(document);
        if (created_) {
            chunk.remove_mask(camera_id_);
            return;
        }
        const Mask* existing = chunk.find_mask(camera_id_);
        if (existing == nullptr || existing->width != width_ || existing->height != height_) {
            throw ValueError("edit mask: the mask of camera " + std::to_string(camera_id_) +
                             " changed since the edit");
        }
        Mask mask = *existing;
        write(mask, before_);
        mask.kind = previous_kind_;
        mask.source = previous_source_;
        chunk.set_mask(std::move(mask));
    }

    std::size_t retained_bytes() const override { return before_.size() + after_.size(); }

private:
    Chunk& require_chunk(Document& document) const {
        Chunk* chunk = find_chunk_in(document, chunk_id_);
        if (chunk == nullptr) {
            throw ValueError("edit mask: no chunk with id " + std::to_string(chunk_id_));
        }
        return *chunk;
    }

    void validate_shape() const {
        if (width_ <= 0 || height_ <= 0) {
            throw ValueError("edit mask: the mask size must be positive");
        }
        if (rect_.empty() || rect_.x < 0 || rect_.y < 0 || rect_.x + rect_.width > width_ ||
            rect_.y + rect_.height > height_) {
            throw ValueError("edit mask: the edited rectangle lies outside the mask");
        }
        const std::size_t count =
            static_cast<std::size_t>(rect_.width) * static_cast<std::size_t>(rect_.height);
        if (before_.size() != count || after_.size() != count) {
            throw ValueError("edit mask: the byte counts do not match the rectangle");
        }
    }

    /// Copy `bytes` (rect-sized) into `mask` at the rectangle.
    void write(Mask& mask, const std::vector<std::uint8_t>& bytes) const {
        const std::size_t row_width = static_cast<std::size_t>(rect_.width);
        for (int row = 0; row < rect_.height; ++row) {
            const std::size_t target =
                static_cast<std::size_t>(rect_.y + row) * static_cast<std::size_t>(width_) +
                static_cast<std::size_t>(rect_.x);
            const std::size_t source = static_cast<std::size_t>(row) * row_width;
            for (std::size_t column = 0; column < row_width; ++column) {
                mask.data[target + column] = bytes[source + column];
            }
        }
    }

    std::int32_t chunk_id_;
    std::int32_t camera_id_;
    int width_;
    int height_;
    MaskRect rect_;
    std::vector<std::uint8_t> before_;
    std::vector<std::uint8_t> after_;
    std::string name_;
    bool created_ = false;
    MaskKind previous_kind_ = MaskKind::Generated;
    std::string previous_source_;
};

}  // namespace

std::unique_ptr<AbstractCommand> make_edit_mask_region_command(
    std::int32_t chunk_id, std::int32_t camera_id, int mask_width, int mask_height,
    MaskRect rect, std::vector<std::uint8_t> before, std::vector<std::uint8_t> after,
    std::string name) {
    return std::make_unique<EditMaskRegionCommand>(chunk_id, camera_id, mask_width, mask_height,
                                                   rect, std::move(before), std::move(after),
                                                   std::move(name));
}

}  // namespace alphashape
