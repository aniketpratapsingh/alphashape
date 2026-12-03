// WP-15.14: the point classifier -- training, the booster file, classify_cloud and
// assign_class.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "base/utils/portable_rng.hpp"
#include "common/algorithm/point_cloud/point_classification.hpp"

namespace alphashape {
namespace {

namespace pc = point_classification;

constexpr std::uint8_t kGround = 2;
constexpr std::uint8_t kHighVeg = 5;

/// Two Gaussian clusters in the 24-dimensional feature space: class Ground around 0
/// and HighVegetation around 4 in the first eight dimensions. Even rows are Ground.
void make_clusters(std::size_t rows, unsigned seed, pc::PointFeatures& features,
                   std::vector<std::uint8_t>& labels) {
    std::mt19937 engine(seed);
    features.point_count = rows;
    features.values.assign(rows * 24U, 0.0F);
    labels.assign(rows, kGround);
    for (std::size_t r = 0; r < rows; ++r) {
        const bool second = (r % 2) == 1;
        labels[r] = second ? kHighVeg : kGround;
        for (std::size_t c = 0; c < 24; ++c) {
            const double mean = (second && c < 8) ? 4.0 : 0.0;
            const double noise = rng::normal(engine);
            features.values[r * 24U + c] = static_cast<float>(mean + noise);
        }
    }
}

std::size_t argmax(const pc::ClassProbabilities& p) {
    std::size_t best = 0;
    for (std::size_t c = 1; c < p.size(); ++c) {
        if (p[c] > p[best]) {
            best = c;
        }
    }
    return best;
}

pc::TrainOptions quick_options() {
    pc::TrainOptions options;
    options.rounds = 25;
    options.learning_rate = 0.2;
    options.leaves = 15;
    return options;
}

TEST(ClassifyPoints, TrainsOnSynthetic) {
    pc::PointFeatures all;
    std::vector<std::uint8_t> all_labels;
    make_clusters(5000, 7, all, all_labels);

    // Train on four fifths, score on the held-out fifth.
    pc::PointFeatures train;
    pc::PointFeatures hold;
    std::vector<std::uint8_t> train_labels;
    std::vector<std::uint8_t> hold_labels;
    for (std::size_t r = 0; r < all.point_count; ++r) {
        pc::PointFeatures& dst = (r % 5 == 0) ? hold : train;
        std::vector<std::uint8_t>& labels = (r % 5 == 0) ? hold_labels : train_labels;
        dst.values.insert(dst.values.end(), all.values.begin() + static_cast<std::ptrdiff_t>(r * 24),
                          all.values.begin() + static_cast<std::ptrdiff_t>((r + 1) * 24));
        dst.point_count += 1;
        labels.push_back(all_labels[r]);
    }
    const pc::ClassifierModel model = pc::train_classifier(train, train_labels, quick_options());
    const std::vector<pc::ClassProbabilities> probs = model.predict(hold);
    ASSERT_EQ(probs.size(), hold_labels.size());
    std::vector<std::uint8_t> predicted;
    for (const pc::ClassProbabilities& p : probs) {
        predicted.push_back(static_cast<std::uint8_t>(argmax(p)));
        float sum = 0.0F;
        for (const float v : p) {
            sum += v;
        }
        EXPECT_NEAR(sum, 1.0F, 1e-4F);
    }
    const pc::ClassificationScores scores = pc::evaluate_classes(hold_labels, predicted);
    EXPECT_GE(scores.accuracy, 0.99);
    EXPECT_GE(scores.mean_iou, 0.95);
}

TEST(ClassifyPoints, LoadsBooster) {
    pc::PointFeatures features;
    std::vector<std::uint8_t> labels;
    make_clusters(600, 3, features, labels);
    const pc::ClassifierModel trained = pc::train_classifier(features, labels, quick_options());

    const std::string path = platform::unique_temp_path("alphashape_booster_", ".txt");
    trained.booster().save_file(path);
    const pc::ClassifierModel loaded = pc::ClassifierModel::load(path);
    std::filesystem::remove(path);

    EXPECT_EQ(loaded.booster().num_features(), 24);
    EXPECT_EQ(loaded.booster().trees_per_iteration(), 18);
    const std::vector<pc::ClassProbabilities> a = trained.predict(features);
    const std::vector<pc::ClassProbabilities> b = loaded.predict(features);
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        ASSERT_EQ(a[i].size(), 18U);
        for (std::size_t c = 0; c < 18; ++c) {
            EXPECT_FLOAT_EQ(a[i][c], b[i][c]);
        }
    }
    // A single row through the vector overload agrees with the table.
    const std::vector<float> row(features.values.begin(), features.values.begin() + 24);
    const pc::ClassProbabilities one = loaded.predict(row);
    for (std::size_t c = 0; c < 18; ++c) {
        EXPECT_FLOAT_EQ(one[c], b[0][c]);
    }
    EXPECT_THROW(loaded.predict(std::vector<float>(5, 0.0F)), ValueError);
    // Classes with no training example are essentially impossible.
    EXPECT_LT(one[static_cast<std::size_t>(PointClass::Water)], 1e-3F);
}

TEST(ClassifyPoints, RejectsWrongShapeModels) {
    const std::string text =
        "tree\nversion=v4\nnum_class=3\nnum_tree_per_iteration=3\nmax_feature_idx=1\n"
        "objective=multiclass num_class:3\n\n"
        "Tree=0\nnum_leaves=1\nleaf_value=0\n\nTree=1\nnum_leaves=1\nleaf_value=0\n\n"
        "Tree=2\nnum_leaves=1\nleaf_value=0\n\nend of trees\n";
    EXPECT_THROW(pc::ClassifierModel::from_model(ml::LightGbmModel::parse(text)), ValueError);
}

TEST(ClassifyPoints, TrainingValidatesInput) {
    pc::PointFeatures features;
    std::vector<std::uint8_t> labels;
    make_clusters(100, 1, features, labels);
    std::vector<std::uint8_t> one_class(100, kGround);
    EXPECT_THROW(pc::train_classifier(features, one_class, quick_options()), ValueError);
    std::vector<std::uint8_t> out_of_range = labels;
    out_of_range[0] = 18;
    EXPECT_THROW(pc::train_classifier(features, out_of_range, quick_options()), ValueError);
    std::vector<std::uint8_t> short_labels(10, kGround);
    EXPECT_THROW(pc::train_classifier(features, short_labels, quick_options()), ValueError);
}

/// A model with 24 features whose class `winner` always scores `margin` above the
/// other 17: every point gets the same probabilities.
pc::ClassifierModel constant_model(std::size_t winner, double margin) {
    std::string text =
        "tree\nversion=v4\nnum_class=18\nnum_tree_per_iteration=18\nmax_feature_idx=23\n"
        "objective=multiclass num_class:18\n\n";
    for (std::size_t c = 0; c < 18; ++c) {
        text += "Tree=" + std::to_string(c) + "\nnum_leaves=1\nleaf_value=" +
                std::to_string(c == winner ? margin : 0.0) + "\n\n\n";
    }
    text += "end of trees\n";
    return pc::ClassifierModel::from_model(ml::LightGbmModel::parse(text));
}

PointCloud small_plane(int n) {
    PointCloud cloud;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            cloud.points.emplace_back(0.1 * i, 0.1 * j, 0.0);
        }
    }
    return cloud;
}

TEST(ClassifyPoints, ConfidenceGating) {
    const PointCloud cloud = small_plane(12);
    // Probability of the winner: e^0.5 / (17 + e^0.5) = 0.088.
    const pc::ClassifierModel weak = constant_model(kGround, 0.5);
    const Progress none{};
    const std::vector<std::uint8_t> loose = pc::classify_cloud(cloud, weak, 0.05, none);
    ASSERT_EQ(loose.size(), cloud.points.size());
    for (const std::uint8_t c : loose) {
        EXPECT_EQ(c, kGround);
    }
    const std::vector<std::uint8_t> strict = pc::classify_cloud(cloud, weak, 0.5, none);
    for (const std::uint8_t c : strict) {
        EXPECT_EQ(c, class_index(PointClass::Unclassified));
    }
    // A confident model passes the same strict gate.
    const pc::ClassifierModel strong = constant_model(kHighVeg, 20.0);
    for (const std::uint8_t c : pc::classify_cloud(cloud, strong, 0.5, none)) {
        EXPECT_EQ(c, kHighVeg);
    }
    EXPECT_THROW(pc::classify_cloud(cloud, weak, 1.5, none), ValueError);
    EXPECT_TRUE(pc::classify_cloud(PointCloud{}, weak, 0.5, none).empty());
}

TEST(ClassifyPoints, StopsWhenCancelled) {
    const PointCloud cloud = small_plane(12);
    const pc::ClassifierModel model = constant_model(kGround, 5.0);
    Progress progress;
    progress.cancelled = [] { return true; };
    EXPECT_THROW(pc::classify_cloud(cloud, model, 0.5, progress), CancelledError);
}

TEST(ClassifyPoints, SeparatesGroundFromWallOnGeometry) {
    // A horizontal patch (vertical normal) and a wall (horizontal normal), 0.1 spacing.
    PointCloud cloud;
    std::vector<std::uint8_t> truth;
    for (int i = 0; i < 50; ++i) {
        for (int j = 0; j < 50; ++j) {
            cloud.points.emplace_back(0.1 * i, 0.1 * j, 0.0);
            truth.push_back(kGround);
        }
    }
    for (int i = 0; i < 50; ++i) {
        for (int j = 0; j < 50; ++j) {
            cloud.points.emplace_back(8.0, 0.1 * i, 0.1 * j);
            truth.push_back(class_index(PointClass::Manmade));
        }
    }
    pc::PointFeatures features = pc::compute_features(cloud, pc::FeatureOptions{});
    const pc::ClassifierModel model = pc::train_classifier(features, truth, quick_options());
    const std::vector<std::uint8_t> predicted =
        pc::classify_cloud(cloud, model, 0.5, Progress{});
    const pc::ClassificationScores scores = pc::evaluate_classes(truth, predicted);
    EXPECT_GE(scores.accuracy, 0.98);
}

TEST(ClassifyPoints, EvaluateScores) {
    const std::vector<std::uint8_t> truth = {2, 2, 2, 2, 5, 5};
    const std::vector<std::uint8_t> pred = {2, 2, 2, 5, 5, 5};
    const pc::ClassificationScores s = pc::evaluate_classes(truth, pred);
    EXPECT_NEAR(s.accuracy, 5.0 / 6.0, 1e-12);
    // IoU(2) = 3 / 4, IoU(5) = 2 / 3.
    EXPECT_NEAR(s.mean_iou, (0.75 + 2.0 / 3.0) / 2.0, 1e-12);
    EXPECT_THROW(pc::evaluate_classes({1}, {1, 2}), ValueError);
}

TEST(AssignClass, AppliesToSelectionOrEverything) {
    PointCloud cloud = small_plane(3);  // 9 points
    pc::Selection selection(9, 0);
    selection[1] = 1;
    selection[4] = 1;
    pc::assign_class(cloud, selection, kGround);
    ASSERT_EQ(cloud.classes.size(), 9U);
    for (std::size_t i = 0; i < 9; ++i) {
        const bool picked = (i == 1 || i == 4);
        EXPECT_EQ(cloud.classes[i], picked ? kGround : class_index(PointClass::Unclassified));
    }
    pc::assign_class(cloud, {}, kHighVeg);  // an empty selection means every point
    for (const std::uint8_t c : cloud.classes) {
        EXPECT_EQ(c, kHighVeg);
    }
    EXPECT_THROW(pc::assign_class(cloud, pc::Selection(4, 1), kGround), ValueError);
    EXPECT_THROW(pc::assign_class(cloud, {}, 18), ValueError);
}

TEST(PointClassTable, LasCodesAreSkeletonConsistent) {
    EXPECT_EQ(to_las_class(PointClass::Ground), 2);
    EXPECT_EQ(to_las_class(PointClass::HighNoise), 18);
    EXPECT_EQ(class_index(PointClass::Manmade), 17);
    EXPECT_EQ(kPointClassCount, 18U);
}

}  // namespace
}  // namespace alphashape
