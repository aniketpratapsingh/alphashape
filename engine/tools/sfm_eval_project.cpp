#include "sfm_eval_project.hpp"

#include <map>
#include <memory>

#include "base/utils/error.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/io/project_io.hpp"

namespace alphashape::eval {

std::vector<EvalCamera> eval_cameras_from_chunk(const Chunk& chunk) {
    std::map<std::int32_t, std::string> frame_path;
    for (const std::shared_ptr<Frame>& f : chunk.frames()) {
        if (f && f->camera_id() >= 0 && !f->path().empty()) {
            frame_path[f->camera_id()] = f->path();
        }
    }
    std::vector<EvalCamera> out;
    for (const Camera& cam : chunk.cameras()) {
        EvalCamera ec;
        const auto it = frame_path.find(cam.id);
        ec.name = it != frame_path.end() ? it->second : cam.label;
        ec.registered = cam.enabled;
        ec.pose = cam.pose;
        if (cam.sensor_id >= 0 && static_cast<std::size_t>(cam.sensor_id) < chunk.sensors().size()) {
            ec.calibration = chunk.sensors()[static_cast<std::size_t>(cam.sensor_id)].calibration;
        }
        out.push_back(std::move(ec));
    }
    return out;
}

SfmEvalResult evaluate_project(const std::string& project_path, const std::string& colmap_dir,
                               const SfmEvalOptions& options, int chunk_id) {
    const std::shared_ptr<Document> doc = ProjectIO::load(project_path);
    Chunk* chunk = nullptr;
    if (chunk_id >= 0) {
        chunk = doc->workspace().find_chunk(chunk_id);
    } else {
        chunk = doc->active_chunk();
        if (chunk == nullptr && !doc->workspace().chunks().empty()) {
            chunk = doc->workspace().chunks().front().get();
        }
    }
    if (chunk == nullptr) {
        throw Error("project has no such chunk: " + project_path);
    }
    const ColmapModel reference = read_colmap_model(colmap_dir);
    return evaluate_sfm(eval_cameras_from_chunk(*chunk), reference, options);
}

}  // namespace alphashape::eval
