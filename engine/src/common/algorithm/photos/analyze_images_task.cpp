#include "common/algorithm/photos/analyze_images_task.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "base/utils/error.hpp"
#include "common/algorithm/feature/detect_features_task.hpp"
#include "common/algorithm/photos/image_quality.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/io/camera_image.hpp"

namespace alphashape {

namespace {

struct Job {
    std::size_t camera_index = 0;
    const Frame* frame = nullptr;
};

std::string format_double(double value) {
    char buffer[40];
    std::snprintf(buffer, sizeof(buffer), "%.17g", value);
    return buffer;
}

}  // namespace

void AnalyzeImagesTask::declare_params(Params& params) const {
    params.declare({"cameras", ParamType::StringList, std::vector<std::string>{},
                    "Camera labels to analyse. Empty means every camera that has a "
                    "linked image. Quality is ranked among the analysed cameras."});
}

std::vector<Stage> AnalyzeImagesTask::stages() const {
    return {Stage{"decode", 1}, Stage{"measure", 1}, Stage{"rank", 0}};
}

void AnalyzeImagesTask::apply(Document& document, Params& params, const Progress& progress) {
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("AnalyzeImages needs an active chunk");
    }
    const std::vector<std::string> wanted = params.get_string_list("cameras");
    for (const std::string& label : wanted) {
        const bool known = std::any_of(chunk->cameras().begin(), chunk->cameras().end(),
                                       [&](const Camera& c) { return c.label == label; });
        if (!known) {
            throw ValueError("AnalyzeImages: no camera with label '" + label + "'");
        }
    }

    std::vector<Job> jobs;
    for (std::size_t i = 0; i < chunk->cameras().size(); ++i) {
        const Camera& camera = chunk->cameras()[i];
        if (!wanted.empty() &&
            std::find(wanted.begin(), wanted.end(), camera.label) == wanted.end()) {
            continue;
        }
        const Frame* frame = nullptr;
        for (const auto& candidate : chunk->frames()) {
            if (candidate->camera_id() == camera.id) {
                frame = candidate.get();
                break;
            }
        }
        if (frame == nullptr) {
            if (!wanted.empty()) {
                throw Error("AnalyzeImages: camera '" + camera.label + "' has no linked image");
            }
            continue;
        }
        jobs.push_back({i, frame});
    }
    if (jobs.empty()) {
        progress.update("rank", 1.0);
        return;
    }

    // Concurrency follows the memory rule of DetectFeatures: each worker holds a
    // decoded image plus its luminance, which the detection estimate bounds.
    std::vector<const Frame*> frame_list;
    frame_list.reserve(jobs.size());
    for (const Job& job : jobs) frame_list.push_back(job.frame);
    const int concurrency = detection_concurrency_for(frame_list);

    const auto total = static_cast<std::ptrdiff_t>(jobs.size());
    std::vector<double> sharpness(jobs.size(), 0.0);
    std::vector<std::string> errors(jobs.size());

    progress.update("decode", 0.0);
    std::ptrdiff_t processed = 0;
    while (processed < total) {
        const std::ptrdiff_t batch_end = std::min<std::ptrdiff_t>(total, processed + concurrency);
        // Workers touch no callback: they only fill `sharpness` and `errors`.
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(dynamic, 1) num_threads(concurrency)
#endif
        for (std::ptrdiff_t k = processed; k < batch_end; ++k) {
            const auto idx = static_cast<std::size_t>(k);
            try {
                const Camera& camera = chunk->cameras()[jobs[idx].camera_index];
                FloatImage working;
                {
                    const Image image = load_camera_image(document, *chunk, camera);
                    working = quality_working_copy(image.to_luminance());
                }
                sharpness[idx] = image_sharpness(working, 1);
            } catch (const std::exception& e) {
                errors[idx] = "camera '" + chunk->cameras()[jobs[idx].camera_index].label +
                              "': " + e.what();
            }
        }
        processed = batch_end;
        progress.update("measure", static_cast<double>(processed) / static_cast<double>(total));
        if (progress.is_cancelled()) {
            throw CancelledError("AnalyzeImages was cancelled");
        }
    }
    for (const std::string& error : errors) {
        if (!error.empty()) throw Error(error);
    }

    // Commit only after every image succeeded.
    const std::vector<double> quality = rank_normalise(sharpness);
    for (std::size_t k = 0; k < jobs.size(); ++k) {
        Meta& meta = chunk->cameras()[jobs[k].camera_index].meta;
        meta.set(kMetaAnalyzeSharpness, format_double(sharpness[k]));
        meta.set(kMetaAnalyzeQuality, format_double(quality[k]));
    }
    progress.update("rank", 1.0);
}

}  // namespace alphashape
