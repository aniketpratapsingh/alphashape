#pragma once

/// @file repair_tasks.hpp
/// @brief Model repair tasks: CleanModel, CloseHoles, FixTopology, RemoveComponents.
///
/// All four edit the active model as one undoable command (the command makers
/// below; each task applies its command). Nothing runs unless a task is
/// requested, so no default output changes.
///
/// CleanModel params: `min_component_faces` (fraction 0..1 of the largest
/// component's face count; smaller components go, a component exactly at the
/// threshold stays; default 0), `min_face_quality` (0..1, faces below it go;
/// default 0) and `max_hole_size` (edges; holes up to this size are closed
/// afterwards; default 0 = do not close).
/// CloseHoles params: `max_hole_size` (edges, default 100).
/// FixTopology params: `fix_and_fill` (close the cracks opened by splitting
/// non-manifold edges; default true).
/// RemoveComponents params: `min_component_faces` (absolute face count,
/// default 100; components with fewer faces go).

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "common/algorithm/mesh/topology.hpp"
#include "common/commands/command.hpp"
#include "common/tasks/task.hpp"

namespace alphashape {

class Chunk;

struct CleanModelOptions {
    double min_component_faces = 0.0;
    double min_face_quality = 0.0;
    std::size_t max_hole_size = 0;
};

/// Each maker repairs a copy of the chunk's active model and wraps the result
/// in a command that installs it. They throw ValueError when the chunk has no
/// model, an option is out of range, or the edit would leave no faces. Nothing
/// changes until the command is applied.
std::unique_ptr<AbstractCommand> make_clean_model_command(const Chunk& chunk,
                                                          const CleanModelOptions& options);
std::unique_ptr<AbstractCommand> make_close_holes_command(const Chunk& chunk,
                                                          std::size_t max_hole_size);
std::unique_ptr<AbstractCommand> make_fix_topology_command(const Chunk& chunk,
                                                           const FixTopologyOptions& options);
std::unique_ptr<AbstractCommand> make_remove_components_command(const Chunk& chunk,
                                                                std::size_t min_faces);

class CleanModelTask : public AbstractTask {
public:
    std::string name() const override { return "CleanModel"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

class CloseHolesTask : public AbstractTask {
public:
    std::string name() const override { return "CloseHoles"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

class FixTopologyTask : public AbstractTask {
public:
    std::string name() const override { return "FixTopology"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

class RemoveComponentsTask : public AbstractTask {
public:
    std::string name() const override { return "RemoveComponents"; }
    void declare_params(Params& params) const override;
    TargetType target_type() const override { return TargetType::Chunk; }
    std::vector<Stage> stages() const override;
    void apply(Document& document, Params& params, const Progress& progress) override;
};

}  // namespace alphashape
