#include "common/commands/cloud_commands.hpp"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"
#include "common/core/chunk.hpp"
#include "model/cloud/point_attributes.hpp"
#include "model/mesh/point_cloud.hpp"

namespace alphashape {
namespace {

enum class ByteAttribute { Selection, Classes };

/// Replace one per-point byte attribute of the active point cloud.
class SetPointByteAttributeCommand : public StagedMutation {
public:
    SetPointByteAttributeCommand(std::int32_t chunk_id, ByteAttribute which,
                                 std::vector<std::uint8_t> after, std::string label)
        : chunk_id_(chunk_id), which_(which), after_(std::move(after)), label_(std::move(label)) {}

    std::string name() const override { return label_; }

    std::size_t retained_bytes() const override { return after_.size() + previous_.size(); }

protected:
    void validate(Document& document) override {
        const Chunk& chunk = require_chunk(document);
        const PointCloud& cloud = chunk.point_cloud();
        if (cloud.points.empty()) {
            throw ValueError(label_ + ": chunk " + std::to_string(chunk_id_) +
                             " has no point cloud");
        }
        if (!after_.empty() && after_.size() != cloud.points.size()) {
            throw ValueError(label_ + ": expected one value per point (" +
                             std::to_string(cloud.points.size()) + "), got " +
                             std::to_string(after_.size()));
        }
        if (which_ == ByteAttribute::Classes) {
            for (const std::uint8_t value : after_) {
                if (value >= kPointClassCount) {
                    throw ValueError(label_ + ": class " + std::to_string(value) +
                                     " is not one of the " + std::to_string(kPointClassCount) +
                                     " point classes");
                }
            }
        }
    }

    void stage(Document& document) override { previous_ = attribute(document); }

    void commit(Document& document) override { attribute(document) = after_; }

    void restore(Document& document) override { attribute(document) = previous_; }

private:
    Chunk& require_chunk(Document& document) const {
        for (auto& workspace : document.workspaces()) {
            if (Chunk* chunk = workspace->find_chunk(chunk_id_)) {
                return *chunk;
            }
        }
        throw ValueError(label_ + ": no chunk with id " + std::to_string(chunk_id_));
    }

    std::vector<std::uint8_t>& attribute(Document& document) const {
        PointCloud& cloud = require_chunk(document).point_cloud();
        return which_ == ByteAttribute::Selection ? cloud.selected : cloud.classes;
    }

    std::int32_t chunk_id_;
    ByteAttribute which_;
    std::vector<std::uint8_t> after_;
    std::string label_;
    std::vector<std::uint8_t> previous_;
};

}  // namespace

std::unique_ptr<AbstractCommand> make_set_point_selection_command(
    std::int32_t chunk_id, std::vector<std::uint8_t> selected, std::string label) {
    return std::make_unique<SetPointByteAttributeCommand>(chunk_id, ByteAttribute::Selection,
                                                          std::move(selected), std::move(label));
}

std::unique_ptr<AbstractCommand> make_set_point_classes_command(
    std::int32_t chunk_id, std::vector<std::uint8_t> classes, std::string label) {
    return std::make_unique<SetPointByteAttributeCommand>(chunk_id, ByteAttribute::Classes,
                                                          std::move(classes), std::move(label));
}

}  // namespace alphashape
