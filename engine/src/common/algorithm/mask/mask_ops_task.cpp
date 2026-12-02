#include "common/algorithm/mask/mask_ops_task.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <string>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"
#include "common/algorithm/mask/mask_ops.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"

namespace alphashape {
namespace {

enum class EditKind { Invert, Reset };

Chunk* locate_chunk(Document& document, std::int32_t chunk_id) {
    for (auto& workspace : document.workspaces()) {
        if (Chunk* chunk = workspace->find_chunk(chunk_id)) {
            return chunk;
        }
    }
    return nullptr;
}

const Chunk* locate_chunk(const Document& document, std::int32_t chunk_id) {
    return locate_chunk(const_cast<Document&>(document), chunk_id);
}

/// Resolve a `cameras` entry: a camera label first, else a numeric camera id.
std::int32_t resolve_camera(const Chunk& chunk, const std::string& text, const char* task) {
    for (const Camera& camera : chunk.cameras()) {
        if (camera.label == text) {
            return camera.id;
        }
    }
    try {
        std::size_t used = 0;
        const long value = std::stol(text, &used);
        if (used == text.size() && value >= 0 && value <= INT32_MAX) {
            for (const Camera& camera : chunk.cameras()) {
                if (camera.id == value) {
                    return camera.id;
                }
            }
        }
    } catch (const std::exception&) {
        // fall through to the error below
    }
    throw ValueError(std::string(task) + ": unknown camera '" + text + "'");
}

/// Camera ids with an existing mask among the request (empty = all masks),
/// sorted and unique.
std::vector<std::int32_t> masked_selection(const Chunk& chunk,
                                           const std::vector<std::string>& cameras,
                                           const char* task) {
    std::vector<std::int32_t> ids;
    if (cameras.empty()) {
        for (const Mask& mask : chunk.masks()) {
            ids.push_back(mask.camera_id);
        }
        return ids;
    }
    for (const std::string& text : cameras) {
        const std::int32_t id = resolve_camera(chunk, text, task);
        if (chunk.find_mask(id) != nullptr) {
            ids.push_back(id);
        }
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    return ids;
}

/// Invert or remove the masks of a fixed set of cameras. The pre-state of only
/// those masks is kept, so undo restores revision and coverage exactly.
class EditMasksCommand : public StagedMutation {
public:
    EditMasksCommand(std::int32_t chunk_id, std::vector<std::int32_t> cameras, EditKind kind)
        : chunk_id_(chunk_id), cameras_(std::move(cameras)), kind_(kind) {}

    std::string name() const override {
        return kind_ == EditKind::Invert ? "Invert masks" : "Reset masks";
    }

    std::size_t retained_bytes() const override {
        std::size_t bytes = 0;
        for (const Mask& mask : saved_) {
            bytes += mask.data.size();
        }
        return bytes;
    }

protected:
    void validate(Document& document) override {
        if (locate_chunk(document, chunk_id_) == nullptr) {
            throw ValueError("no chunk with id " + std::to_string(chunk_id_));
        }
    }

    void stage(Document& document) override {
        const Chunk& chunk = *locate_chunk(document, chunk_id_);
        saved_.clear();
        for (const std::int32_t id : cameras_) {
            if (const Mask* mask = chunk.find_mask(id)) {
                saved_.push_back(*mask);
            }
        }
    }

    void commit(Document& document) override {
        Chunk& chunk = *locate_chunk(document, chunk_id_);
        for (const Mask& before : saved_) {
            if (kind_ == EditKind::Reset) {
                chunk.remove_mask(before.camera_id);
            } else {
                chunk.set_mask(mask::invert(before));
            }
        }
    }

    void restore(Document& document) override {
        Chunk& chunk = *locate_chunk(document, chunk_id_);
        auto& masks = chunk.masks();
        for (const Mask& before : saved_) {
            chunk.remove_mask(before.camera_id);
            const auto at = std::lower_bound(
                masks.begin(), masks.end(), before.camera_id,
                [](const Mask& entry, std::int32_t wanted) { return entry.camera_id < wanted; });
            masks.insert(at, before);
        }
    }

private:
    std::int32_t chunk_id_;
    std::vector<std::int32_t> cameras_;
    EditKind kind_;
    std::vector<Mask> saved_;
};

std::unique_ptr<AbstractCommand> plan_edit(const Document& document, std::int32_t chunk_id,
                                           const std::vector<std::string>& cameras,
                                           EditKind kind, const char* task) {
    const Chunk* chunk = locate_chunk(document, chunk_id);
    if (chunk == nullptr) {
        throw ValueError(std::string(task) + " needs an active chunk");
    }
    std::vector<std::int32_t> ids = masked_selection(*chunk, cameras, task);
    if (ids.empty()) {
        return nullptr;
    }
    return std::make_unique<EditMasksCommand>(chunk_id, std::move(ids), kind);
}

void declare_cameras(Params& params, const char* verb) {
    params.declare({"cameras", ParamType::StringList, std::vector<std::string>{},
                    std::string("Camera labels (or numeric ids) whose masks to ") + verb +
                        ". Empty means every camera that has a mask."});
}

void run_edit(Document& document, Params& params, const Progress& progress,
              EditKind kind, const char* task) {
    progress.update("edit", 0.0);
    const std::unique_ptr<AbstractCommand> command =
        plan_edit(document, document.active_chunk_id(),
                  params.get_string_list("cameras"), kind, task);
    if (command) {
        command->apply(document);
    }
    progress.update("edit", 1.0);
}

}  // namespace

std::unique_ptr<AbstractCommand> plan_invert_masks(
    const Document& document, std::int32_t chunk_id,
    const std::vector<std::string>& cameras) {
    return plan_edit(document, chunk_id, cameras, EditKind::Invert, "InvertMasks");
}

std::unique_ptr<AbstractCommand> plan_reset_masks(
    const Document& document, std::int32_t chunk_id,
    const std::vector<std::string>& cameras) {
    return plan_edit(document, chunk_id, cameras, EditKind::Reset, "ResetMasks");
}

void InvertMasksTask::declare_params(Params& params) const { declare_cameras(params, "invert"); }
std::vector<Stage> InvertMasksTask::stages() const { return {Stage{"edit", 0}}; }
void InvertMasksTask::apply(Document& document, Params& params, const Progress& progress) {
    run_edit(document, params, progress, EditKind::Invert, "InvertMasks");
}

void ResetMasksTask::declare_params(Params& params) const { declare_cameras(params, "remove"); }
std::vector<Stage> ResetMasksTask::stages() const { return {Stage{"edit", 0}}; }
void ResetMasksTask::apply(Document& document, Params& params, const Progress& progress) {
    run_edit(document, params, progress, EditKind::Reset, "ResetMasks");
}

}  // namespace alphashape
