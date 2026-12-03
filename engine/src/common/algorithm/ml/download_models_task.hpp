#pragma once

/// @file download_models_task.hpp
/// @brief DownloadModels: fetch and verify machine-learning models (WP-15.7).
///
/// Runs ModelManager::ensure() for each listed model, so a model is downloaded
/// (resuming an interrupted transfer), checked against its pinned size and
/// SHA-256, and left in the model store. Nothing is stored in the project.
///
/// Params:
///   * `models`          model names from the index (e.g. "u2net"); empty = nothing to do
///   * `accept_licence`  true records the listed models' licences as accepted
///                       (the GUI shows the licence and sets this after the user agrees)
///   * `model_dir`       store directory; empty = ALPHASHAPE_MODEL_DIR or the settings default
///   * `url_base`        fetch `<url_base>/<file>` instead of the index URL (a mirror,
///                       or a local directory as file:///...); empty = the index URL
///
/// A model whose licence is not accepted fails with "licence not accepted", a
/// corrupt file with "File integrity is broken"; both name the model.

#include <string>
#include <vector>

#include "common/tasks/task.hpp"

namespace alphashape {

class DownloadModelsTask : public AbstractTask {
public:
    std::string name() const override { return "DownloadModels"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
