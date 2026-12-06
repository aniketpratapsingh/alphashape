#include "common/algorithm/mesh/smooth_task.hpp"

#include <cmath>
#include <cstdint>
#include <utility>

#include "base/utils/error.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"

namespace alphashape {

std::unique_ptr<AbstractCommand> make_smooth_model_command(const Chunk& chunk,
                                                           const SmoothOptions& options) {
    if (chunk.model().empty()) {
        throw ValueError("SmoothModel: the chunk has no model; run BuildModel first");
    }
    Mesh smoothed = chunk.model();
    smooth_mesh(smoothed, options);
    return make_set_model_mesh_command(chunk.id(), std::move(smoothed), "Smooth Model");
}

void SmoothModelTask::declare_params(Params& params) const {
    ParamSpec strength{"strength", ParamType::Float, 0.5,
                       "Smoothing step per pass, 0 (none) to 1 (strong), in units of the "
                       "squared mean edge length."};
    strength.minimum = 0.0;
    strength.maximum = 1.0;
    params.declare(strength);

    ParamSpec passes{"passes", ParamType::Int, std::int64_t{1}, "Number of smoothing passes."};
    passes.minimum = std::int64_t{1};
    passes.maximum = std::int64_t{20};
    params.declare(passes);

    params.declare({"anisotropic", ParamType::Bool, true,
                    "Weight diffusion by curvature so sharp edges and corners are kept."});
}

std::vector<Stage> SmoothModelTask::stages() const {
    return {Stage{"smooth", 0}};
}

void SmoothModelTask::apply(Document& document, Params& params, const Progress& progress) {
    SmoothOptions options;
    options.strength = params.get_float("strength");
    const std::int64_t passes = params.get_int("passes");
    if (!std::isfinite(options.strength) || options.strength < 0.0 || options.strength > 1.0) {
        throw ValueError("SmoothModel: strength must be within 0..1");
    }
    if (passes < 1 || passes > 20) {
        throw ValueError("SmoothModel: passes must be within 1..20");
    }
    options.passes = static_cast<int>(passes);
    options.anisotropic = params.get_bool("anisotropic");

    const Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("SmoothModel needs an active chunk");
    }
    progress.update("smooth", 0.0);
    std::unique_ptr<AbstractCommand> command = make_smooth_model_command(*chunk, options);
    command->apply(document);
    progress.update("smooth", 1.0);
}

}  // namespace alphashape
