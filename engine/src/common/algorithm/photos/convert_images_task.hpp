#pragma once

/// @file convert_images_task.hpp
/// @brief ConvertImages: write undistorted and/or colour-corrected copies of
/// the photos (WP-15.12, PH-14).
///
/// For every selected camera the frame is decoded, optionally multiplied by the
/// sensor's vignetting gain (`calibrate_colors`, through apply_vignetting),
/// optionally resampled through undistort_map() (bilinear; the map and its
/// formula are documented in undistort_map.hpp), and written to
/// `{path}/{stem}.{ext}`, where `stem` is the source file's name without its
/// extension (a repeated stem gets `_2`, `_3`, ... so no output overwrites
/// another). With `save_alpha` the camera's mask, resampled the same way and
/// combined with "this pixel exists in the source", is stored as the alpha
/// channel. `convert.log` in the destination lists `camera,output` per file.
///
/// Params: `cameras` (labels; empty = every camera with a linked frame),
/// `path` (destination directory, created when missing), `image_format`
/// (`tif`, `png`, `jpg`, `bmp`, `tga`; `exr` is refused because this build has
/// no OpenEXR), `image_compression` (TIFF only: `None`, `LZW`, `Deflate`),
/// `jpeg_quality`, `undistort`, `calibrate_colors`, `save_alpha` and
/// `resolution` (output scale relative to the source, 0 = source size).
///
/// `calibrate_colors` also applies the camera's per-channel reflectance gain
/// (`calibrate/reflectance_gain`, written by CalibrateReflectance, WP-15.13)
/// after the vignetting step; the result encodes 255 * reflectance.
/// The task never changes the document.

#include <string>
#include <vector>

#include "common/tasks/task.hpp"

namespace alphashape {

class ConvertImagesTask : public AbstractTask {
public:
    std::string name() const override { return "ConvertImages"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
