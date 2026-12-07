#pragma once

// Point-cloud classification with a gradient-boosted tree model (WP-15.14, PC-10,
// PC-13). The model maps the 24 multi-scale features of features.hpp to a
// probability for each of the 18 PointClass values; classify_cloud applies it to a
// whole cloud with a confidence gate, and assign_class is the shared helper behind
// manual class assignment (M18's brush and the AssignClass task).

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "common/algorithm/ml/lightgbm_loader.hpp"
#include "common/algorithm/point_cloud/features.hpp"
#include "common/tasks/task.hpp"
#include "model/cloud/point_attributes.hpp"
#include "model/mesh/point_cloud.hpp"

namespace alphashape::point_classification {

using ClassProbabilities = std::array<float, kPointClassCount>;

/// A point selection: one byte per point, non-zero for selected (the representation
/// M18's selection model uses). An empty selection means every point.
using Selection = std::vector<std::uint8_t>;

class ClassifierModel {
public:
    /// Loads a LightGBM text model; it must have 24 features and 18 classes.
    /// Throws ValueError("lightgbm: ...") otherwise.
    static ClassifierModel load(const std::string& path);
    /// Wraps an already parsed model with the same checks.
    static ClassifierModel from_model(ml::LightGbmModel model);

    /// Class probabilities for one feature row (kFeatureCount floats).
    ClassProbabilities predict(const std::vector<float>& features) const;
    /// Probabilities for every point.
    std::vector<ClassProbabilities> predict(const PointFeatures& features) const;

    const ml::LightGbmModel& booster() const { return model_; }

private:
    explicit ClassifierModel(ml::LightGbmModel model) : model_(std::move(model)) {}

    ml::LightGbmModel model_;
};

/// `<settings>/models/point_classification/default.txt`. The settings directory is
/// $ALPHASHAPE_SETTINGS_DIR when set, else `.alphashape` in the user's home directory.
std::string default_model_path();

/// Class of every point: the most probable class when its probability reaches
/// `min_confidence` (in [0, 1]), else PointClass::Unclassified. Throws CancelledError
/// when `progress` asks to stop.
std::vector<std::uint8_t> classify_cloud(const PointCloud& cloud, const ClassifierModel& model,
                                         double min_confidence, const Progress& progress);

/// Marker for a point left alone by classify_restricted.
constexpr std::uint8_t kNoClass = 255;

/// Class selection for the ClassifyPoints task. The features are computed from the
/// whole cloud (neighbours of every class give context), but only the points flagged
/// in `candidates` (empty = every point) are predicted, and only the classes flagged
/// in `allowed` compete. A candidate gets the most probable allowed class when that
/// class's probability reaches `min_confidence`; every other point gets kNoClass.
/// Raising `min_confidence` can only turn assignments into kNoClass. Throws
/// ValueError for a bad confidence or a candidate list of the wrong length and
/// CancelledError when `progress` asks to stop.
std::vector<std::uint8_t> classify_restricted(const PointCloud& cloud,
                                              const ClassifierModel& model,
                                              const std::array<bool, kPointClassCount>& allowed,
                                              double min_confidence, const Selection& candidates,
                                              const Progress& progress);

/// Options of the offline trainer (the defaults match the released model).
struct TrainOptions {
    int rounds = 500;
    double learning_rate = 0.05;
    int leaves = 63;
};

/// Trains a classifier on labelled feature rows (one PointClass index per row).
/// Throws ValueError for inconsistent input.
ClassifierModel train_classifier(const PointFeatures& features,
                                 const std::vector<std::uint8_t>& labels,
                                 const TrainOptions& options);

struct ClassificationScores {
    double accuracy = 0.0;
    /// Mean intersection over union across the classes present in either the truth
    /// or the prediction.
    double mean_iou = 0.0;
};

/// Overall accuracy and mean IoU of `predicted` against `truth` (equal lengths).
ClassificationScores evaluate_classes(const std::vector<std::uint8_t>& truth,
                                      const std::vector<std::uint8_t>& predicted);

/// Sets `class_value` on the selected points (every point for an empty selection).
/// Creates cloud.classes (filled with Unclassified) when it is empty. Throws
/// ValueError for a selection of the wrong length or a class beyond the 18 classes.
void assign_class(PointCloud& cloud, const Selection& selection, std::uint8_t class_value);

}  // namespace alphashape::point_classification
