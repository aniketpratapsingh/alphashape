#include "common/algorithm/point_cloud/point_classification.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>

#include "base/platform/env.hpp"
#include "base/utils/error.hpp"
#include "base/utils/omp.hpp"
#include "common/algorithm/ml/gbdt_trainer.hpp"

namespace alphashape::point_classification {

namespace {

constexpr std::size_t kChunk = 4096;

ClassProbabilities probabilities_of(const ml::LightGbmModel& model, const float* row) {
    double scores[kPointClassCount];
    model.predict(row, scores);
    ClassProbabilities out{};
    for (std::size_t c = 0; c < kPointClassCount; ++c) {
        out[c] = static_cast<float>(scores[c]);
    }
    return out;
}

}  // namespace

ClassifierModel ClassifierModel::from_model(ml::LightGbmModel model) {
    if (model.num_features() != kFeatureCount) {
        throw ValueError("lightgbm: the classifier needs " + std::to_string(kFeatureCount) +
                         " features, the model has " + std::to_string(model.num_features()));
    }
    if (model.trees_per_iteration() != static_cast<int>(kPointClassCount)) {
        throw ValueError("lightgbm: the classifier needs " + std::to_string(kPointClassCount) +
                         " classes, the model has " + std::to_string(model.trees_per_iteration()));
    }
    return ClassifierModel(std::move(model));
}

ClassifierModel ClassifierModel::load(const std::string& path) {
    return from_model(ml::LightGbmModel::load_file(path));
}

ClassProbabilities ClassifierModel::predict(const std::vector<float>& features) const {
    if (features.size() != static_cast<std::size_t>(kFeatureCount)) {
        throw ValueError("lightgbm: predict needs " + std::to_string(kFeatureCount) +
                         " features, got " + std::to_string(features.size()));
    }
    return probabilities_of(model_, features.data());
}

std::vector<ClassProbabilities> ClassifierModel::predict(const PointFeatures& features) const {
    if (features.values.size() != features.point_count * static_cast<std::size_t>(kFeatureCount)) {
        throw ValueError("lightgbm: feature table does not match its point count");
    }
    std::vector<ClassProbabilities> out(features.point_count);
    const std::ptrdiff_t count = static_cast<std::ptrdiff_t>(features.point_count);
#pragma omp parallel for schedule(static)
    for (std::ptrdiff_t i = 0; i < count; ++i) {
        const std::size_t row = static_cast<std::size_t>(i);
        out[row] = probabilities_of(model_, &features.values[row * static_cast<std::size_t>(kFeatureCount)]);
    }
    return out;
}

std::string default_model_path() {
    std::string base = platform::get_env("ALPHASHAPE_SETTINGS_DIR");
    if (base.empty()) {
        std::string home = platform::get_env("HOME");
        if (home.empty()) {
            home = platform::get_env("USERPROFILE");
        }
        base = home.empty() ? std::string(".alphashape") : home + "/.alphashape";
    }
    return base + "/models/point_classification/default.txt";
}

std::vector<std::uint8_t> classify_cloud(const PointCloud& cloud, const ClassifierModel& model,
                                         double min_confidence, const Progress& progress) {
    if (!(min_confidence >= 0.0 && min_confidence <= 1.0)) {
        throw ValueError("classify: min_confidence must be in [0, 1]");
    }
    const std::size_t n = cloud.points.size();
    std::vector<std::uint8_t> classes(n, class_index(PointClass::Unclassified));
    if (n == 0) {
        return classes;
    }
    progress.update("features", 0.0);
    if (progress.is_cancelled()) {
        throw CancelledError("classify: cancelled");
    }
    const PointFeatures features = compute_features(cloud, FeatureOptions{});
    progress.update("features", 0.6);
    for (std::size_t begin = 0; begin < n; begin += kChunk) {
        if (progress.is_cancelled()) {
            throw CancelledError("classify: cancelled");
        }
        const std::size_t end = std::min(n, begin + kChunk);
        const std::ptrdiff_t first = static_cast<std::ptrdiff_t>(begin);
        const std::ptrdiff_t last = static_cast<std::ptrdiff_t>(end);
#pragma omp parallel for schedule(static)
        for (std::ptrdiff_t i = first; i < last; ++i) {
            const std::size_t row = static_cast<std::size_t>(i);
            const ClassProbabilities p = probabilities_of(
                model.booster(), &features.values[row * static_cast<std::size_t>(kFeatureCount)]);
            std::size_t best = 0;
            for (std::size_t c = 1; c < kPointClassCount; ++c) {
                if (p[c] > p[best]) {
                    best = c;
                }
            }
            if (static_cast<double>(p[best]) >= min_confidence) {
                classes[row] = static_cast<std::uint8_t>(best);
            }
        }
        progress.update("predict", 0.6 + 0.4 * static_cast<double>(end) / static_cast<double>(n));
    }
    return classes;
}

std::vector<std::uint8_t> classify_restricted(const PointCloud& cloud,
                                              const ClassifierModel& model,
                                              const std::array<bool, kPointClassCount>& allowed,
                                              double min_confidence, const Selection& candidates,
                                              const Progress& progress) {
    if (!(min_confidence >= 0.0 && min_confidence <= 1.0)) {
        throw ValueError("classify: min_confidence must be in [0, 1]");
    }
    const std::size_t n = cloud.points.size();
    if (!candidates.empty() && candidates.size() != n) {
        throw ValueError("classify: the candidate list must have one entry per point");
    }
    std::vector<std::uint8_t> classes(n, kNoClass);
    if (n == 0) {
        return classes;
    }
    progress.update("features", 0.0);
    if (progress.is_cancelled()) {
        throw CancelledError("classify: cancelled");
    }
    const PointFeatures features = compute_features(cloud, FeatureOptions{});
    progress.update("features", 0.6);
    for (std::size_t begin = 0; begin < n; begin += kChunk) {
        if (progress.is_cancelled()) {
            throw CancelledError("classify: cancelled");
        }
        const std::size_t end = std::min(n, begin + kChunk);
        const std::ptrdiff_t first = static_cast<std::ptrdiff_t>(begin);
        const std::ptrdiff_t last = static_cast<std::ptrdiff_t>(end);
#pragma omp parallel for schedule(static)
        for (std::ptrdiff_t i = first; i < last; ++i) {
            const std::size_t row = static_cast<std::size_t>(i);
            if (!candidates.empty() && candidates[row] == 0) {
                continue;
            }
            const ClassProbabilities p = probabilities_of(
                model.booster(), &features.values[row * static_cast<std::size_t>(kFeatureCount)]);
            bool found = false;
            std::size_t best = 0;
            for (std::size_t c = 0; c < kPointClassCount; ++c) {
                if (allowed[c] && (!found || p[c] > p[best])) {
                    best = c;
                    found = true;
                }
            }
            if (found && static_cast<double>(p[best]) >= min_confidence) {
                classes[row] = static_cast<std::uint8_t>(best);
            }
        }
        progress.update("predict", 0.6 + 0.4 * static_cast<double>(end) / static_cast<double>(n));
    }
    return classes;
}

ClassifierModel train_classifier(const PointFeatures& features,
                                 const std::vector<std::uint8_t>& labels,
                                 const TrainOptions& options) {
    ml::GbdtOptions gbdt;
    gbdt.num_class = static_cast<int>(kPointClassCount);
    gbdt.rounds = options.rounds;
    gbdt.learning_rate = options.learning_rate;
    gbdt.leaves = options.leaves;
    return ClassifierModel::from_model(ml::train_multiclass(
        features.values, features.point_count, kFeatureCount, labels, gbdt));
}

ClassificationScores evaluate_classes(const std::vector<std::uint8_t>& truth,
                                      const std::vector<std::uint8_t>& predicted) {
    if (truth.size() != predicted.size()) {
        throw ValueError("evaluate: truth and prediction differ in length");
    }
    ClassificationScores scores;
    if (truth.empty()) {
        return scores;
    }
    std::array<std::size_t, 256> inter{};
    std::array<std::size_t, 256> truth_n{};
    std::array<std::size_t, 256> pred_n{};
    std::size_t correct = 0;
    for (std::size_t i = 0; i < truth.size(); ++i) {
        ++truth_n[truth[i]];
        ++pred_n[predicted[i]];
        if (truth[i] == predicted[i]) {
            ++correct;
            ++inter[truth[i]];
        }
    }
    double iou_sum = 0.0;
    int classes = 0;
    for (std::size_t c = 0; c < 256; ++c) {
        const std::size_t uni = truth_n[c] + pred_n[c] - inter[c];
        if (uni > 0) {
            iou_sum += static_cast<double>(inter[c]) / static_cast<double>(uni);
            ++classes;
        }
    }
    scores.accuracy = static_cast<double>(correct) / static_cast<double>(truth.size());
    scores.mean_iou = classes > 0 ? iou_sum / static_cast<double>(classes) : 0.0;
    return scores;
}

void assign_class(PointCloud& cloud, const Selection& selection, std::uint8_t class_value) {
    if (class_value >= kPointClassCount) {
        throw ValueError("assign_class: class " + std::to_string(class_value) +
                         " is not one of the " + std::to_string(kPointClassCount) +
                         " point classes");
    }
    const std::size_t n = cloud.points.size();
    if (!selection.empty() && selection.size() != n) {
        throw ValueError("assign_class: selection has " + std::to_string(selection.size()) +
                         " entries for " + std::to_string(n) + " points");
    }
    if (cloud.classes.empty()) {
        cloud.classes.assign(n, class_index(PointClass::Unclassified));
    } else if (cloud.classes.size() != n) {
        throw ValueError("assign_class: the cloud's classes do not match its points");
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (selection.empty() || selection[i] != 0) {
            cloud.classes[i] = class_value;
        }
    }
}

}  // namespace alphashape::point_classification
