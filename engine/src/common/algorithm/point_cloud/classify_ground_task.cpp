#include "common/algorithm/point_cloud/classify_ground_task.hpp"

#include <cctype>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/point_cloud/ground_filter.hpp"
#include "common/commands/cloud_commands.hpp"
#include "common/commands/command.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "model/cloud/point_attributes.hpp"

namespace alphashape {
namespace {

ParamSpec float_param(const char* name, double value, const char* help) {
    ParamSpec spec{name, ParamType::Float, value, help};
    spec.minimum = 0.0;
    return spec;
}

bool is_any(const std::string& text) {
    std::string lower;
    for (const char ch : text) {
        if (ch != ' ' && ch != '_' && ch != '-') {
            lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        }
    }
    return lower == "any" || lower == "all";
}

}  // namespace

void ClassifyGroundPointsTask::declare_params(Params& params) const {
    params.declare(float_param("max_angle", 10.0,
                               "Largest angle in degrees between a terrain facet and the line "
                               "from its vertex to an accepted point (Axelsson)."));
    params.declare(float_param("max_distance", 1.0,
                               "Largest distance of an accepted point from the ground surface, "
                               "in chunk units."));
    params.declare(float_param("max_terrain_slope", 10.0,
                               "Steepest terrain slope in degrees that is still ground "
                               "(Axelsson)."));
    params.declare(float_param("cell_size", 50.0,
                               "Seed cell edge in chunk units: the lowest point of each cell "
                               "starts the terrain model; the cloth spacing of the CSF "
                               "algorithm is a tenth of it."));
    params.declare(float_param("erosion_radius", 0.0,
                               "Radius in chunk units used to discard isolated points below the "
                               "ground before filtering; 0 disables it."));
    params.declare({"source_class", ParamType::String, std::string("Unclassified"),
                    "Class whose points are tested (a class name or index), or \"Any\"."});
    ParamSpec returns{"return_number", ParamType::Int, std::int64_t{0},
                      "Laser return to test (0 = all). Point clouds carry no return numbers "
                      "yet, so every point is tested whatever the value."};
    returns.minimum = std::int64_t{0};
    params.declare(returns);
    params.declare({"keep_existing", ParamType::Bool, false,
                    "Keep the points already classed Ground and use them to shape the "
                    "surface; otherwise they are tested again."});
    ParamSpec algorithm{"algorithm", ParamType::String, std::string("axelsson"),
                        "Ground filter: axelsson (adaptive TIN) or csf (cloth simulation)."};
    algorithm.choices = {"axelsson", "csf"};
    params.declare(algorithm);
}

std::vector<Stage> ClassifyGroundPointsTask::stages() const {
    return {Stage{"classify", 0}};
}

void ClassifyGroundPointsTask::apply(Document& document, Params& params,
                                     const Progress& progress) {
    ground::Options options;
    options.max_angle = params.get_float("max_angle");
    options.max_distance = params.get_float("max_distance");
    options.max_terrain_slope = params.get_float("max_terrain_slope");
    options.cell_size = params.get_float("cell_size");
    options.erosion_radius = params.get_float("erosion_radius");
    ground::validate(options);
    const std::string algorithm = params.get_string("algorithm");
    if (algorithm != "axelsson" && algorithm != "csf") {
        throw ValueError("ClassifyGroundPoints: algorithm must be 'axelsson' or 'csf'");
    }
    if (params.get_int("return_number") < 0) {
        throw ValueError("ClassifyGroundPoints: return_number must not be negative");
    }
    const std::string source_text = params.get_string("source_class");
    const bool any = is_any(source_text);
    std::uint8_t source = class_index(PointClass::Unclassified);
    if (!any) {
        const std::optional<PointClass> parsed = parse_point_class(source_text);
        if (!parsed) {
            throw ValueError("ClassifyGroundPoints: unknown source_class \"" + source_text + "\"");
        }
        source = class_index(*parsed);
    }
    const bool keep_existing = params.get_bool("keep_existing");

    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("ClassifyGroundPoints needs an active chunk");
    }
    const PointCloud& cloud = chunk->point_cloud();
    if (cloud.points.empty()) {
        throw ValueError("ClassifyGroundPoints: the chunk has no point cloud; "
                         "run BuildPointCloud first");
    }
    const std::size_t n = cloud.points.size();
    std::vector<std::uint8_t> classes = cloud.classes;
    if (classes.empty()) {
        classes.assign(n, class_index(PointClass::Unclassified));
    }
    const std::uint8_t ground_class = class_index(PointClass::Ground);
    std::vector<std::uint8_t> candidate(n, 0);
    std::vector<std::uint8_t> fixed;
    if (keep_existing) {
        fixed.assign(n, 0);
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (keep_existing && classes[i] == ground_class) {
            fixed[i] = 1;
        } else if (any || classes[i] == source || classes[i] == ground_class) {
            candidate[i] = 1;
        }
    }

    progress.update("classify", 0.0);
    const std::vector<std::uint8_t> found =
        algorithm == "csf"
            ? ground::csf_ground(cloud.points, candidate, fixed, options, progress)
            : ground::axelsson_ground(cloud.points, candidate, fixed, options, progress);
    std::size_t labelled = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (candidate[i] == 0) {
            continue;
        }
        if (found[i] != 0) {
            classes[i] = ground_class;
            ++labelled;
        } else if (classes[i] == ground_class) {
            classes[i] = class_index(PointClass::Unclassified);
        }
    }
    std::unique_ptr<AbstractCommand> command =
        make_set_point_classes_command(chunk->id(), std::move(classes), "Classify Ground Points");
    command->apply(document);
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "ClassifyGroundPoints: " << labelled << " of " << n
                            << " points classified as ground";
    }
    progress.update("classify", 1.0);
}

}  // namespace alphashape
