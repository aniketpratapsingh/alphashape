#pragma once

/// @file locate_panels_task.hpp
/// @brief LocateReflectancePanels: find the reference sheet in each photo
/// (WP-15.13, CAL-07). See reflectance.hpp for the sheet layout.
///
/// Params: `cameras` (labels; empty = every camera with a linked frame),
/// `panel_name` (the name the located sheets are filed under; it must match a
/// panel given to CalibrateReflectance; empty uses `tag<id>`), `tag_family`
/// (default `tag36h11`), `inset` (px, default 30). Writes the panel name, tag
/// id and per-channel median DN to the camera's meta; photos without a
/// decodable tag are left untouched.

#include <string>
#include <vector>

#include "common/tasks/task.hpp"

namespace alphashape {

class LocateReflectancePanelsTask : public AbstractTask {
public:
    std::string name() const override { return "LocateReflectancePanels"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
