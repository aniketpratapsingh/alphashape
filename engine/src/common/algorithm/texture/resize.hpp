#pragma once

// Texture resampling and the ResizeTexture task.
//
// resize_lanczos() resamples an 8-bit page with a separable Lanczos-3 kernel.
// When the output is smaller than the input the kernel is stretched by the
// reduction ratio, which is the low-pass prefilter that keeps fine detail from
// aliasing; when it is larger the kernel keeps its natural width and the result
// is a sharp interpolation. UV coordinates are normalised, so resizing a page
// never changes them.

#include <string>
#include <vector>

#include "common/tasks/task.hpp"
#include "image/image.hpp"

namespace alphashape {
namespace texturing {

/// Resample `source` (1 or 3 channels) to `width` x `height`. Throws ValueError
/// for an empty source or a non-positive target size.
Image resize_lanczos(const Image& source, int width, int height);

}  // namespace texturing

/// Resample the active model's texture pages. `page` -1 resizes every page,
/// otherwise just that one. A `width` or `height` of 0 keeps that page's own
/// dimension. Pages are replaced only after every page resized successfully.
class ResizeTextureTask : public AbstractTask {
public:
    std::string name() const override { return "ResizeTexture"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
