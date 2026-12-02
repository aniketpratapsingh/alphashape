#pragma once

// AnalyzeImages (WP-15.10): per-photo image quality estimation.
//
// For every selected camera the task decodes the photo, measures its sharpness
// (see image_quality.hpp), then ranks the measured set. Results go to the
// camera's meta:
//   analyze/sharpness  raw measure (variance of the Laplacian over the variance
//                      of the luminance, on a working copy of at most 2048 px)
//   analyze/quality    rank of the sharpness among the analysed photos, 0 (the
//                      blurriest) to 1 (the sharpest); ties share their rank
//
// The quality is a relative ranking within one run: the cameras of a later run
// with a different selection are ranked among themselves.

#include "common/tasks/task.hpp"

namespace alphashape {

inline constexpr const char* kMetaAnalyzeQuality = "analyze/quality";
inline constexpr const char* kMetaAnalyzeSharpness = "analyze/sharpness";

class AnalyzeImagesTask : public AbstractTask {
public:
    std::string name() const override { return "AnalyzeImages"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
