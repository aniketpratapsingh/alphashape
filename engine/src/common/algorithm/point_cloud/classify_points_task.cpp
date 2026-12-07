#include "common/algorithm/point_cloud/classify_points_task.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <utility>

#include "base/platform/env.hpp"
#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/point_cloud/point_classification.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "model/cloud/point_attributes.hpp"

namespace alphashape {
namespace {

namespace pc = point_classification;

bool is_any(const std::string& text) {
    std::string lower;
    for (const char c : text) {
        if (std::isalnum(static_cast<unsigned char>(c)) != 0) {
            lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        }
    }
    return lower.empty() || lower == "any" || lower == "all";
}

}  // namespace

void ClassifyPointsTask::declare_params(Params& params) const {
    params.declare({"source", ParamType::String, std::string("Unclassified"),
                    "Class whose points are reclassified (Unclassified also matches never-"
                    "classified points); Any selects every point."});
    params.declare({"target", ParamType::StringList, std::vector<std::string>{},
                    "Class names (or indices) the classifier may assign. Empty = every class."});
    ParamSpec confidence{"confidence", ParamType::Float, 0.0,
                         "Least probability of the winning target class, 0..1; a point below "
                         "it keeps its class."};
    confidence.minimum = 0.0;
    confidence.maximum = 1.0;
    params.declare(confidence);
    params.declare({"path_to_model", ParamType::String, std::string(),
                    "LightGBM text model; empty = the model in the settings directory."});
}

std::vector<Stage> ClassifyPointsTask::stages() const {
    return {Stage{"features", 0}, Stage{"predict", 0}};
}

void ClassifyPointsTask::apply(Document& document, Params& params, const Progress& progress) {
    const double confidence = params.get_float("confidence");
    if (!std::isfinite(confidence) || confidence < 0.0 || confidence > 1.0) {
        throw ValueError("ClassifyPoints: confidence must be within 0..1");
    }
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("ClassifyPoints needs an active chunk");
    }
    PointCloud cloud = chunk->point_cloud();
    const std::size_t n = cloud.points.size();
    if (n == 0) {
        throw ValueError("ClassifyPoints: the chunk has no point cloud; run BuildPointCloud first");
    }

    // The source class -> a candidate flag per point (empty = every point).
    const std::string source = params.get_string("source");
    pc::Selection candidates;
    bool any_candidate = true;
    if (!is_any(source)) {
        const std::optional<PointClass> parsed = parse_point_class(source);
        if (!parsed.has_value()) {
            throw ValueError("ClassifyPoints: unknown source class '" + source + "'");
        }
        const bool unclassified =
            *parsed == PointClass::Unclassified || *parsed == PointClass::Created;
        if (cloud.classes.size() == n) {
            candidates.assign(n, 0);
            any_candidate = false;
            for (std::size_t i = 0; i < n; ++i) {
                const std::uint8_t value = cloud.classes[i];
                const bool match = unclassified ? (value == class_index(PointClass::Unclassified) ||
                                                   value == class_index(PointClass::Created))
                                                : value == class_index(*parsed);
                candidates[i] = match ? 1 : 0;
                any_candidate = any_candidate || match;
            }
        } else {
            // A cloud with no classes is entirely unclassified.
            any_candidate = unclassified;
            if (!unclassified) {
                candidates.assign(n, 0);
            }
        }
    }

    // The target classes.
    std::array<bool, kPointClassCount> allowed{};
    const std::vector<std::string> target = params.get_string_list("target");
    if (target.empty()) {
        allowed.fill(true);
    } else {
        for (const std::string& name : target) {
            const std::optional<PointClass> parsed = parse_point_class(name);
            if (!parsed.has_value()) {
                throw ValueError("ClassifyPoints: unknown target class '" + name + "'");
            }
            allowed[class_index(*parsed)] = true;
        }
    }

    std::string model_path = params.get_string("path_to_model");
    if (model_path.empty()) {
        model_path = pc::default_model_path();
    }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(platform::path_from_utf8(model_path), ec)) {
        throw Error("ClassifyPoints: classification model not found at '" + model_path +
                    "'; run DownloadModels");
    }
    const pc::ClassifierModel model = pc::ClassifierModel::load(model_path);

    if (!any_candidate) {
        if (Log::enabled(LogLevel::Info)) {
            log(LogLevel::Info) << "ClassifyPoints: no point has the source class; nothing to do";
        }
        return;
    }
    const std::vector<std::uint8_t> predicted =
        pc::classify_restricted(cloud, model, allowed, confidence, candidates, progress);

    if (cloud.classes.size() != n) {
        cloud.classes.assign(n, class_index(PointClass::Unclassified));
    }
    std::size_t changed = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (predicted[i] != pc::kNoClass && cloud.classes[i] != predicted[i]) {
            cloud.classes[i] = predicted[i];
            ++changed;
        }
    }
    std::unique_ptr<AbstractCommand> command =
        make_set_point_cloud_command(chunk->id(), std::move(cloud), "Classify Points");
    command->apply(document);
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "ClassifyPoints: " << changed << " of " << n
                            << " points changed class";
    }
}

}  // namespace alphashape
