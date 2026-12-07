// Real-data point classification on the ISPRS Vaihingen benchmark (label "real";
// skipped unless ALPHASHAPE_VAIHINGEN_DIR is set).
//
// The directory holds two text files of whitespace-separated "x y z class" rows,
// one point per line, where class is a PointClass index (0..17):
//   train.txt     the training split
//   holdout.txt   the held-out split
// The classifier is trained on train.txt and scored on holdout.txt; no data or
// weights are shipped with the repository.

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "common/algorithm/point_cloud/point_classification.hpp"
#include "model/cloud/point_attributes.hpp"
#include "model/mesh/point_cloud.hpp"
#include "real_data.hpp"

namespace alphashape {
namespace {

namespace pc = point_classification;

constexpr double kMinMeanIou = 0.55;

bool read_split(const std::filesystem::path& path, PointCloud& cloud,
                std::vector<std::uint8_t>& labels) {
    std::ifstream in(path);
    if (!in) {
        return false;
    }
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream row(line);
        double x = 0.0;
        double y = 0.0;
        double z = 0.0;
        int cls = 0;
        if (row >> x >> y >> z >> cls && cls >= 0 && cls < static_cast<int>(kPointClassCount)) {
            cloud.points.emplace_back(x, y, z);
            labels.push_back(static_cast<std::uint8_t>(cls));
        }
    }
    return !cloud.points.empty();
}

TEST(ClassifyPoints, VaihingenHoldout) {
    const std::string dir = real::env_path("ALPHASHAPE_VAIHINGEN_DIR");
    if (dir.empty()) {
        GTEST_SKIP() << "ALPHASHAPE_VAIHINGEN_DIR not set";
    }
    PointCloud train;
    PointCloud holdout;
    std::vector<std::uint8_t> train_labels;
    std::vector<std::uint8_t> holdout_labels;
    if (!read_split(std::filesystem::path(dir) / "train.txt", train, train_labels) ||
        !read_split(std::filesystem::path(dir) / "holdout.txt", holdout, holdout_labels)) {
        GTEST_SKIP() << dir << " has no usable train.txt and holdout.txt";
    }
    const pc::PointFeatures features = pc::compute_features(train, pc::FeatureOptions{});
    const pc::ClassifierModel model =
        pc::train_classifier(features, train_labels, pc::TrainOptions{});
    std::array<bool, kPointClassCount> allowed{};
    allowed.fill(true);
    const std::vector<std::uint8_t> predicted =
        pc::classify_restricted(holdout, model, allowed, 0.0, {}, Progress{});
    const pc::ClassificationScores scores = pc::evaluate_classes(holdout_labels, predicted);
    std::cout << "[vaihingen] accuracy=" << scores.accuracy << " mIoU=" << scores.mean_iou
              << '\n';
    EXPECT_GE(scores.mean_iou, kMinMeanIou);
}

}  // namespace
}  // namespace alphashape
