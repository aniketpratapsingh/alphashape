#include "common/algorithm/mesh/repair_tasks.hpp"

#include <cmath>
#include <cstdint>
#include <utility>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/mesh/close_holes.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "model/mesh/mesh_ops.hpp"

namespace alphashape {
namespace {

constexpr std::int64_t kHoleSizeDefault = 100;
constexpr std::int64_t kHoleSizeMax = 100000;
constexpr std::int64_t kComponentFacesDefault = 100;

Mesh copy_model(const Chunk& chunk, const char* task) {
    if (chunk.model().empty()) {
        throw ValueError(std::string(task) + ": the chunk has no model; run BuildModel first");
    }
    return chunk.model();
}

std::unique_ptr<AbstractCommand> finish(const Chunk& chunk, Mesh mesh, const char* task,
                                        const char* label) {
    if (mesh.empty()) {
        throw ValueError(std::string(task) + ": the edit would remove every face");
    }
    return make_set_model_mesh_command(chunk.id(), std::move(mesh), label);
}

const Chunk& active_chunk(Document& document, const char* task) {
    const Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error(std::string(task) + " needs an active chunk");
    }
    return *chunk;
}

void run_command(Document& document, std::unique_ptr<AbstractCommand> command,
                 const Progress& progress, const char* stage) {
    progress.update(stage, 0.0);
    command->apply(document);
    progress.update(stage, 1.0);
}

void note_filled(const Mesh& mesh, std::size_t added, const char* task) {
    if (added > 0 && !mesh.uv_faces.empty()) {
        log(LogLevel::Info) << task << ": " << added
                            << " filled faces carry approximate texture until the texture is "
                               "rebuilt";
    }
}

std::size_t checked_hole_size(std::int64_t value, const char* task) {
    if (value < 0 || value > kHoleSizeMax) {
        throw ValueError(std::string(task) + ": max_hole_size must be within 0.." +
                         std::to_string(kHoleSizeMax));
    }
    return static_cast<std::size_t>(value);
}

}  // namespace

std::unique_ptr<AbstractCommand> make_clean_model_command(const Chunk& chunk,
                                                          const CleanModelOptions& options) {
    if (!std::isfinite(options.min_component_faces) || options.min_component_faces < 0.0 ||
        options.min_component_faces > 1.0) {
        throw ValueError("CleanModel: min_component_faces must be within 0..1");
    }
    if (!std::isfinite(options.min_face_quality) || options.min_face_quality < 0.0 ||
        options.min_face_quality > 1.0) {
        throw ValueError("CleanModel: min_face_quality must be within 0..1");
    }
    Mesh mesh = copy_model(chunk, "CleanModel");
    if (options.min_face_quality > 0.0) {
        std::vector<char> keep(mesh.faces.size(), 1);
        for (std::size_t f = 0; f < keep.size(); ++f) {
            keep[f] = face_quality(mesh, f) >= options.min_face_quality ? 1 : 0;
        }
        keep_faces(mesh, keep);
    }
    if (options.min_component_faces > 0.0 && !mesh.faces.empty()) {
        remove_small_components(mesh, options.min_component_faces);
    }
    if (options.max_hole_size > 0 && !mesh.faces.empty()) {
        std::size_t added = 0;
        close_holes(mesh, options.max_hole_size, nullptr, &added);
        note_filled(mesh, added, "CleanModel");
    }
    return finish(chunk, std::move(mesh), "CleanModel", "Clean Model");
}

std::unique_ptr<AbstractCommand> make_close_holes_command(const Chunk& chunk,
                                                          std::size_t max_hole_size) {
    Mesh mesh = copy_model(chunk, "CloseHoles");
    std::size_t added = 0;
    close_holes(mesh, max_hole_size, nullptr, &added);
    note_filled(mesh, added, "CloseHoles");
    return finish(chunk, std::move(mesh), "CloseHoles", "Close Holes");
}

std::unique_ptr<AbstractCommand> make_fix_topology_command(const Chunk& chunk,
                                                           const FixTopologyOptions& options) {
    Mesh mesh = copy_model(chunk, "FixTopology");
    const FixTopologyReport report = fix_topology(mesh, options);
    note_filled(mesh, report.filled_faces, "FixTopology");
    return finish(chunk, std::move(mesh), "FixTopology", "Fix Topology");
}

std::unique_ptr<AbstractCommand> make_remove_components_command(const Chunk& chunk,
                                                                std::size_t min_faces) {
    Mesh mesh = copy_model(chunk, "RemoveComponents");
    remove_components_below(mesh, min_faces);
    return finish(chunk, std::move(mesh), "RemoveComponents", "Remove Components");
}

// -- CleanModel ---------------------------------------------------------------

void CleanModelTask::declare_params(Params& params) const {
    ParamSpec components{"min_component_faces", ParamType::Float, 0.0,
                         "Remove components with fewer faces than this fraction (0..1) of the "
                         "largest component's face count; 0 keeps all."};
    components.minimum = 0.0;
    components.maximum = 1.0;
    params.declare(components);

    ParamSpec quality{"min_face_quality", ParamType::Float, 0.0,
                      "Remove faces whose quality (1 equilateral, 0 degenerate) is below this "
                      "value; 0 keeps all."};
    quality.minimum = 0.0;
    quality.maximum = 1.0;
    params.declare(quality);

    ParamSpec hole{"max_hole_size", ParamType::Int, std::int64_t{0},
                   "Close holes of up to this many boundary edges afterwards; 0 closes none."};
    hole.minimum = std::int64_t{0};
    hole.maximum = kHoleSizeMax;
    params.declare(hole);
}

std::vector<Stage> CleanModelTask::stages() const {
    return {Stage{"clean", 0}};
}

void CleanModelTask::apply(Document& document, Params& params, const Progress& progress) {
    CleanModelOptions options;
    options.min_component_faces = params.get_float("min_component_faces");
    options.min_face_quality = params.get_float("min_face_quality");
    options.max_hole_size = checked_hole_size(params.get_int("max_hole_size"), "CleanModel");
    run_command(document,
                make_clean_model_command(active_chunk(document, "CleanModel"), options),
                progress, "clean");
}

// -- CloseHoles ---------------------------------------------------------------

void CloseHolesTask::declare_params(Params& params) const {
    ParamSpec hole{"max_hole_size", ParamType::Int, kHoleSizeDefault,
                   "Close holes of up to this many boundary edges."};
    hole.minimum = std::int64_t{0};
    hole.maximum = kHoleSizeMax;
    params.declare(hole);
}

std::vector<Stage> CloseHolesTask::stages() const {
    return {Stage{"close_holes", 0}};
}

void CloseHolesTask::apply(Document& document, Params& params, const Progress& progress) {
    const std::size_t size = checked_hole_size(params.get_int("max_hole_size"), "CloseHoles");
    run_command(document, make_close_holes_command(active_chunk(document, "CloseHoles"), size),
                progress, "close_holes");
}

// -- FixTopology --------------------------------------------------------------

void FixTopologyTask::declare_params(Params& params) const {
    params.declare({"fix_and_fill", ParamType::Bool, true,
                    "Close the cracks left where non-manifold edges were split."});
}

std::vector<Stage> FixTopologyTask::stages() const {
    return {Stage{"fix_topology", 0}};
}

void FixTopologyTask::apply(Document& document, Params& params, const Progress& progress) {
    FixTopologyOptions options;
    options.fix_and_fill = params.get_bool("fix_and_fill");
    run_command(document,
                make_fix_topology_command(active_chunk(document, "FixTopology"), options),
                progress, "fix_topology");
}

// -- RemoveComponents ---------------------------------------------------------

void RemoveComponentsTask::declare_params(Params& params) const {
    ParamSpec faces{"min_component_faces", ParamType::Int, kComponentFacesDefault,
                    "Remove connected components with fewer faces than this."};
    faces.minimum = std::int64_t{0};
    params.declare(faces);
}

std::vector<Stage> RemoveComponentsTask::stages() const {
    return {Stage{"remove_components", 0}};
}

void RemoveComponentsTask::apply(Document& document, Params& params, const Progress& progress) {
    const std::int64_t faces = params.get_int("min_component_faces");
    if (faces < 0) {
        throw ValueError("RemoveComponents: min_component_faces must not be negative");
    }
    run_command(document,
                make_remove_components_command(active_chunk(document, "RemoveComponents"),
                                               static_cast<std::size_t>(faces)),
                progress, "remove_components");
}

}  // namespace alphashape
