#include "common/commands/mesh_commands.hpp"

#include <utility>

#include <Eigen/LU>

#include "base/utils/error.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "model/mesh/mesh.hpp"

namespace alphashape {
namespace {

const Mesh& require_model(const Chunk& chunk, const char* what) {
    if (chunk.model().empty()) {
        throw ValueError(std::string(what) + ": the chunk has no model; run BuildModel first");
    }
    return chunk.model();
}

}  // namespace

std::unique_ptr<AbstractCommand> make_crop_model_selection_command(
    const Chunk& chunk, const std::vector<std::uint8_t>& selected, SelectionType type,
    SelectionMode mode) {
    Mesh mesh = require_model(chunk, "cropSelection");
    keep_faces(mesh, selected_faces(mesh, selected, type, mode));
    if (mesh.empty()) {
        throw ValueError("cropSelection: the selection is empty, so no face would remain");
    }
    return make_set_model_mesh_command(chunk.id(), std::move(mesh), "Crop Model Selection");
}

std::unique_ptr<AbstractCommand> make_remove_model_selection_command(
    const Chunk& chunk, const std::vector<std::uint8_t>& selected, SelectionType type,
    SelectionMode mode) {
    Mesh mesh = require_model(chunk, "removeSelection");
    remove_faces(mesh, selected_faces(mesh, selected, type, mode));
    if (mesh.empty()) {
        throw ValueError("removeSelection: the selection covers every face, so none would remain");
    }
    return make_set_model_mesh_command(chunk.id(), std::move(mesh), "Remove Model Selection");
}

std::unique_ptr<AbstractCommand> make_transform_model_vertices_command(
    const Chunk& chunk, const Eigen::Matrix4d& matrix) {
    Mesh mesh = require_model(chunk, "transformVertices");
    transform_vertices(mesh, matrix);
    return make_set_model_mesh_command(chunk.id(), std::move(mesh), "Transform Model Vertices");
}

Eigen::Matrix4d named_model_transform(const Chunk& chunk, const std::string& name) {
    if (name == "chunk") {
        return chunk.transform();
    }
    if (name == "chunk_inverse") {
        const Eigen::FullPivLU<Eigen::Matrix4d> lu(chunk.transform());
        if (!lu.isInvertible()) {
            throw ValueError("transformVertices: the chunk transform is singular");
        }
        return lu.inverse();
    }
    throw ValueError("transform must be \"chunk\" or \"chunk_inverse\" (got \"" + name + "\")");
}

}  // namespace alphashape
