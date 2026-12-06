#pragma once

// sfm_eval_project.hpp -- glue between a project file and the evaluator.

#include <string>
#include <vector>

#include "common/core/chunk.hpp"
#include "sfm_eval.hpp"

namespace alphashape::eval {

/// The cameras of `chunk` as evaluator input. A camera is named by its frame's
/// image path when it has one, else by its label; it counts as registered when
/// it is enabled.
std::vector<EvalCamera> eval_cameras_from_chunk(const Chunk& chunk);

/// Load `project_path`, take the chunk with id `chunk_id` (-1 = the active
/// chunk, else the first), read the COLMAP model in `colmap_dir` and evaluate.
SfmEvalResult evaluate_project(const std::string& project_path, const std::string& colmap_dir,
                               const SfmEvalOptions& options = {}, int chunk_id = -1);

}  // namespace alphashape::eval
