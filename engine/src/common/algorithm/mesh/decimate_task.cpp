#include "common/algorithm/mesh/decimate_task.hpp"

#include <utility>

#include "base/utils/error.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "model/mesh/decimate.hpp"

namespace alphashape {
namespace {

constexpr double kFaceCountLow = 1.0 / 8.0;
constexpr double kFaceCountMedium = 1.0 / 3.0;
constexpr std::int64_t kFaceCountCustomDefault = 200000;

}  // namespace

std::size_t decimate_target_faces(const std::string& face_count, std::int64_t custom,
                                  std::size_t current_faces) {
    const double current = static_cast<double>(current_faces);
    if (face_count == "low") {
        return static_cast<std::size_t>(current * kFaceCountLow);
    }
    if (face_count == "medium") {
        return static_cast<std::size_t>(current * kFaceCountMedium);
    }
    if (face_count == "high") {
        return current_faces;
    }
    if (face_count == "custom") {
        if (custom < 1) {
            throw ValueError("DecimateModel: face_count_custom must be at least 1");
        }
        return static_cast<std::size_t>(custom);
    }
    throw ValueError("DecimateModel: face_count must be one of \"low\", \"medium\", \"high\", "
                     "\"custom\" (got \"" +
                     face_count + "\")");
}

std::unique_ptr<AbstractCommand> make_decimate_model_command(const Chunk& chunk,
                                                             const std::string& face_count,
                                                             std::int64_t custom,
                                                             bool preserve_boundary) {
    if (chunk.model().empty()) {
        throw ValueError("DecimateModel: the chunk has no model; run BuildModel first");
    }
    Mesh decimated = chunk.model();
    const std::size_t target = decimate_target_faces(face_count, custom, decimated.faces.size());
    if (target < decimated.faces.size()) {
        DecimateOptions options;
        options.target_faces = target;
        options.preserve_boundary = preserve_boundary;
        decimate_quadric(decimated, options);
    }
    return make_set_model_mesh_command(chunk.id(), std::move(decimated), "Decimate Model");
}

void DecimateModelTask::declare_params(Params& params) const {
    ParamSpec face_count{"face_count", ParamType::String, std::string("medium"),
                         "Target face count: \"low\" (1/8 of the current faces), \"medium\" "
                         "(1/3), \"high\" (no reduction) or \"custom\"."};
    face_count.choices = {"low", "medium", "high", "custom"};
    params.declare(face_count);

    ParamSpec custom{"face_count_custom", ParamType::Int, kFaceCountCustomDefault,
                     "Face target used when face_count is \"custom\"."};
    custom.minimum = std::int64_t{1};
    params.declare(custom);

    params.declare({"preserve_boundary", ParamType::Bool, true,
                    "Never collapse an edge on the boundary of an open mesh."});
}

std::vector<Stage> DecimateModelTask::stages() const {
    return {Stage{"decimate", 0}};
}

void DecimateModelTask::apply(Document& document, Params& params, const Progress& progress) {
    const Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("DecimateModel needs an active chunk");
    }
    progress.update("decimate", 0.0);
    std::unique_ptr<AbstractCommand> command = make_decimate_model_command(
        *chunk, params.get_string("face_count"), params.get_int("face_count_custom"),
        params.get_bool("preserve_boundary"));
    command->apply(document);
    progress.update("decimate", 1.0);
}

}  // namespace alphashape
