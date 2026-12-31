#pragma once

/// @file mask_ops_task.hpp
/// @brief InvertMasks, ResetMasks and ExportMasks.
///
/// Both take a `cameras` StringList (camera labels, or numeric camera ids;
/// empty = every camera) and edit the active chunk's masks in place:
///
///   * InvertMasks flips every byte of the selected cameras' masks (255 - b);
///     a camera without a mask is skipped. Revision and coverage are refreshed.
///   * ResetMasks removes the selected cameras' masks.
///
/// Each run is one atomic edit. A host that wants an undo entry calls
/// `plan_invert_masks` / `plan_reset_masks` and executes the returned command on
/// its UndoStack; the tasks apply the same command directly.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common/commands/command.hpp"
#include "common/tasks/task.hpp"

namespace alphashape {

/// An undoable command that inverts / removes the masks of the cameras selected
/// by `cameras` in chunk `chunk_id`, or null when the selection holds no mask.
/// Throws ValueError for an unknown camera name or chunk.
std::unique_ptr<AbstractCommand> plan_invert_masks(
    const Document& document, std::int32_t chunk_id,
    const std::vector<std::string>& cameras);
std::unique_ptr<AbstractCommand> plan_reset_masks(
    const Document& document, std::int32_t chunk_id,
    const std::vector<std::string>& cameras);

class InvertMasksTask : public AbstractTask {
public:
    std::string name() const override { return "InvertMasks"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

class ResetMasksTask : public AbstractTask {
public:
    std::string name() const override { return "ResetMasks"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

/// Writes the selected cameras' masks as 8-bit single-channel images (255 used,
/// 0 masked out; the `invert` flag is applied first). Read-only: the document is
/// not modified. Naming matches GenerateMasks' file mode, so an export followed
/// by an import is a round trip.
class ExportMasksTask : public AbstractTask {
public:
    std::string name() const override { return "ExportMasks"; }
    bool read_only() const override { return true; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
