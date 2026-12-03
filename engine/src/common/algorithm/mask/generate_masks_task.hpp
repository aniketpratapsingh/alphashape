#pragma once

/// @file generate_masks_task.hpp
/// @brief GenerateMasks (WP-15.4, WP-15.9, M15 §4.3): build per-camera masks from
/// alpha, a mask file, the background colour, a model silhouette, a saliency
/// network or defocus detection.
///
/// Polarity: generated masks use `invert = false`, so a set byte (255) marks a
/// pixel that is USED and 0 marks an excluded one. Every mode therefore yields
/// 255 for the subject and 0 for what is masked out.
///
/// Modes
///   alpha       alpha >= 128 is kept. A file without alpha keeps everything
///               (all 255) and a warning is printed once per camera.
///   file        `<path or the photo's directory>/<filename_template>` with
///               `{filename}` (the photo's name without extension),
///               `{camera_label}` and `{index}` (the camera id); resampled to
///               the camera size with bilinear sampling, threshold 128.
///   background  the background colour (the per-channel median of the four
///               image corners, or the `background_colour` given) and every
///               pixel within `tolerance` of it (Euclidean RGB distance) is
///               masked. The turntable quick path, not a segmentation model.
///   model       the model is rendered from the camera (`render_depth`); pixels
///               with no geometry, or deeper than `max_z_m` (camera Z, 0 = no
///               limit), are masked. The kept region is grown by 2 px so the
///               model's own rim survives.
///   ai          U2-Net saliency (`ml::saliency`) of the decoded photo, kept where
///               it is >= `ai_threshold`, then `mask::refine_edges` (guided
///               filter, radius 2, eps 1e-2, guided by the photo). The model is
///               `ai_model` from the model manager; ONNX Runtime and the verified,
///               licence-accepted model file must be present, otherwise the task
///               fails before doing any work with an Error that names the missing
///               piece (and, in a build without ALPHASHAPE_BUILD_ML, says so). The
///               masks have kind Ai and source "ai:<model>".
///   defocus     `detect_defocus` on the photo's luminance: regions whose fine-scale
///               energy is below `blur_threshold` of the median (relative to local
///               contrast) are masked (0), the sharp rest is kept (see defocus.hpp).
///
/// `operation` combines the result with the camera's existing mask (replace,
/// union, intersection, difference = existing minus new); a camera without a
/// mask, or with one of another size, is simply replaced. `fix_coverage` then
/// runs `mask::relax_coverage` on the outcome.
///
/// `cameras` (labels) wins over `apply_to`; with no `cameras`, `apply_to` picks
/// `all` cameras, the `selection` (selected cameras) or the `enabled` (aligned)
/// ones. A camera that cannot be processed (no photo; for model mode, not
/// aligned) is skipped when it was not named explicitly and is an error when it
/// was. All masks are computed first and committed together, so a failure
/// leaves the chunk untouched.

#include <cstdint>
#include <string>

#include <Eigen/Core>

#include "common/core/mask.hpp"
#include "common/tasks/task.hpp"
#include "image/image.hpp"
#include "image/io/image_io_rgba.hpp"
#include "model/camera/calibration.hpp"
#include "model/mesh/mesh.hpp"

namespace alphashape {

namespace mask {

/// 255 where alpha >= 128, else 0. Opaque when the image has no alpha.
Mask mask_from_alpha(const RgbaImage& image);

/// "r,g,b" (0-255) or "#rrggbb" to a colour; false when `text` is neither.
bool parse_background_colour(const std::string& text, std::uint8_t rgb[3]);

/// Per-channel median of the four corner patches (side min(8, w, h)).
void estimate_background_colour(const Image& image, std::uint8_t rgb[3]);

/// 0 where the pixel is within `tolerance` (>= 0) of `rgb`, else 255.
Mask mask_from_background(const Image& image, const std::uint8_t rgb[3], int tolerance);

/// Substitutes {filename}, {camera_label} and {index}; throws ValueError on an
/// unknown {placeholder} or an unbalanced brace.
std::string resolve_mask_template(const std::string& tmpl, const std::string& filename,
                                  const std::string& camera_label, int index);

/// Loads an image as a mask: luminance, bilinear resample to width x height,
/// threshold 128. Throws when the file cannot be read.
Mask mask_from_file(const std::string& path, int width, int height);

/// Silhouette mask of `mesh` seen by the camera (see the header comment).
Mask mask_from_model(const Mesh& mesh, const Calibration& calibration, const Eigen::Matrix3d& R,
                     const Eigen::Vector3d& t, int width, int height, double max_z_m);

}  // namespace mask

class GenerateMasksTask : public AbstractTask {
public:
    std::string name() const override { return "GenerateMasks"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
