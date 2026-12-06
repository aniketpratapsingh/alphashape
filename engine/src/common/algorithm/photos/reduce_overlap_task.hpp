#pragma once

/// @file reduce_overlap_task.hpp
/// @brief ReduceOverlap: disable cameras whose view of the scene is redundant.
///
/// A dense block shot with high overlap carries many cameras that add cost but
/// no new geometry. The task walks the tracks (tie points) built by MatchPhotos
/// and greedily disables cameras that the rest of the block already covers.
/// Cameras are never deleted: a disabled camera keeps its pose, photo and
/// masks, and re-enabling it brings it back.
///
/// Rules, in the words of the parameters:
///   * `min_views` (3): a track seen by at least this many enabled cameras stays
///     seen by at least this many after the run. A track that already has fewer
///     enabled views is "weak" and cannot be protected.
///   * `coverage_ratio` (0.5): a camera is disabled only when at least this
///     fraction of the tracks it sees would still be seen by `min_views` other
///     cameras, so a camera that mostly carries weak or unique tracks stays. A
///     camera that sees no track is never disabled (nothing shows it is
///     redundant).
///   * `max_disable_ratio` (0.4): at most this fraction of the enabled cameras
///     is disabled.
///   * `use_selection` (false): only cameras selected in the UI may be disabled.
///
/// Order: among the cameras that may be disabled, the one whose tracks have the
/// most spare views (mean of views - min_views) goes first; ties go to the lower
/// camera id, so the result is deterministic.
///
/// The whole run is one command (`plan_reduce_overlap`), so one undo restores
/// every flag. The task applies the same command to the document directly.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common/commands/command.hpp"
#include "common/core/types.hpp"
#include "common/tasks/task.hpp"

namespace alphashape {

/// Parameters of the selection, mirroring the task's.
struct ReduceOverlapOptions {
    int min_views = 3;
    double coverage_ratio = 0.5;
    double max_disable_ratio = 0.4;
};

/// Camera ids (ascending) to disable. `enabled` lists the cameras that count as
/// views; `candidates` is the subset that may be disabled. Observations from a
/// camera not in `enabled` are ignored. Throws ValueError for min_views < 2 or
/// a ratio outside [0, 1].
std::vector<std::int32_t> select_redundant_cameras(const std::vector<Track>& tracks,
                                                   const std::vector<std::int32_t>& enabled,
                                                   const std::vector<std::int32_t>& candidates,
                                                   const ReduceOverlapOptions& options);

/// The undoable command that disables the cameras `select_redundant_cameras`
/// picks for chunk `chunk_id`, or null when nothing would be disabled. Throws
/// ValueError when the chunk is missing or has no tracks.
std::unique_ptr<AbstractCommand> plan_reduce_overlap(const Document& document,
                                                     std::int32_t chunk_id,
                                                     const ReduceOverlapOptions& options,
                                                     bool use_selection = false);

class ReduceOverlapTask : public AbstractTask {
public:
    std::string name() const override { return "ReduceOverlap"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
