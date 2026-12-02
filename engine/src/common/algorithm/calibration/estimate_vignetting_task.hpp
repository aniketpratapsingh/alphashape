#pragma once

/// @file estimate_vignetting_task.hpp
/// @brief EstimateVignetting: fit a sensor's lens falloff from its photos
/// (WP-15.11, CAL-05).
///
/// The selected cameras are grouped by the sensor whose calibration they use
/// (a slave contributes to its master). Each group's images are decoded one at
/// a time through the central loader, reduced to a 64-cell luminance grid that
/// excludes saturated and near-black pixels, and fitted with
/// fit_vignetting() (model/camera/vignetting.hpp, which documents the
/// estimation method). The result is stored in `Sensor::vignetting` through one
/// undoable command per sensor.
///
/// Params: `cameras` (labels; empty selects every camera with a linked frame)
/// and `polynomial_degree` (2 or 3, default 3). The radial family is always
/// used by the task; the bivariate family is available through the C++ API.
/// Fewer than three selected cameras, or a sensor group with fewer than
/// three, is a ValueError: the falloff cannot be separated from content.
/// Nothing is applied to any image by this task.

#include <string>
#include <vector>

#include "common/tasks/task.hpp"

namespace alphashape {

class EstimateVignettingTask : public AbstractTask {
public:
    std::string name() const override { return "EstimateVignetting"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params,
               const Progress& progress) override;
};

}  // namespace alphashape
