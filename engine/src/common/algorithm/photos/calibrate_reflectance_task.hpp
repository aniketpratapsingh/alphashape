#pragma once

/// @file calibrate_reflectance_task.hpp
/// @brief CalibrateReflectance: per-camera, per-channel reflectance gain from
/// a located panel (WP-15.13, CAL-06). The model is in reflectance.hpp.
///
/// Params: `panels` (StringList; each entry is the name of a panel stored in
/// the chunk meta as `reflectance/panel/<name>`, or the path of a panel CSV,
/// which is loaded and stored under its file stem), `sun_sensor` (bool, false;
/// true is refused: it needs M23) and `black_level` (DN, default 0).
///
/// Only cameras that LocateReflectancePanels filed under one of the given
/// panels receive a gain, written to `calibrate/reflectance_gain` as
/// "g_c0 g_c1 ..." together with `reflectance/black_level`. ConvertImages with
/// `calibrate_colors` applies it to such cameras.

#include <string>
#include <vector>

#include "common/tasks/task.hpp"

namespace alphashape {

class CalibrateReflectanceTask : public AbstractTask {
public:
    std::string name() const override { return "CalibrateReflectance"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
