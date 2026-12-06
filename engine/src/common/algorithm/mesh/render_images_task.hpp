#pragma once

/// @file render_images_task.hpp
/// @brief RenderImages: render the model from each camera into image files.
///
/// For every selected camera the active model is drawn through the camera's own
/// calibration and pose (render_mesh_image, which shares the z-buffer with
/// render_depth) and written to `{path}/{camera label}.{ext}`; a repeated label
/// gets `_2`, `_3`, ... so no file overwrites another. The result is the model
/// as that camera would see it, which is what texture QA and video fly-throughs
/// compare against the photograph.
///
/// Params: `cameras` (labels or numeric ids; empty = every enabled camera),
/// `path` (destination directory, created when missing; required),
/// `image_format` (`png` default; `tif`, `jpg`, `bmp`, `tga`), `render_texture`
/// (true: texture page, else vertex colours, else shaded; false: plain shaded
/// geometry) and `resolution` (scale relative to the sensor size, default 1).
/// Pixels the model does not cover are black. The task never changes the
/// document.

#include <string>
#include <vector>

#include "common/tasks/task.hpp"

namespace alphashape {

class RenderImagesTask : public AbstractTask {
public:
    std::string name() const override { return "RenderImages"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
