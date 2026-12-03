// WP-15.14: the LightGBM text-model reader and evaluator, on small hand-written models.

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "common/algorithm/ml/lightgbm_loader.hpp"

namespace alphashape {
namespace {

using ml::LightGbmModel;

std::string header(int num_class, int max_feature, const std::string& objective) {
    return "tree\nversion=v4\nnum_class=" + std::to_string(num_class) +
           "\nnum_tree_per_iteration=" + std::to_string(num_class) +
           "\nlabel_index=0\nmax_feature_idx=" + std::to_string(max_feature) +
           "\nobjective=" + objective + "\n\n";
}

std::string constant_tree(int index, const std::string& value) {
    return "Tree=" + std::to_string(index) + "\nnum_leaves=1\nnum_cat=0\nleaf_value=" + value +
           "\nis_linear=0\nshrinkage=1\n\n\n";
}

/// Three classes, two features, two boosting rounds.
std::string three_class_model() {
    std::string text = header(3, 1, "multiclass num_class:3");
    text +=
        "Tree=0\nnum_leaves=2\nnum_cat=0\nsplit_feature=0\nsplit_gain=1\nthreshold=0.5\n"
        "decision_type=2\nleft_child=-1\nright_child=-2\nleaf_value=1 -1\nleaf_count=5 5\n"
        "internal_count=10\nis_linear=0\nshrinkage=1\n\n\n";
    text += constant_tree(1, "0.2");
    text +=
        "Tree=2\nnum_leaves=3\nnum_cat=0\nsplit_feature=0 1\nsplit_gain=1 1\n"
        "threshold=1.5 0.5\ndecision_type=2 2\nleft_child=1 -1\nright_child=-3 -2\n"
        "leaf_value=0.3 -0.3 0.7\nis_linear=0\nshrinkage=1\n\n\n";
    text += constant_tree(3, "0.1");
    text += constant_tree(4, "0");
    text += constant_tree(5, "-0.1");
    text += "end of trees\n";
    return text;
}

std::vector<double> softmax(std::vector<double> raw) {
    double top = raw[0];
    for (const double r : raw) {
        top = std::max(top, r);
    }
    double sum = 0.0;
    for (double& r : raw) {
        r = std::exp(r - top);
        sum += r;
    }
    for (double& r : raw) {
        r /= sum;
    }
    return raw;
}

TEST(LightGbm, EvaluatesHandWrittenMulticlassModel) {
    const LightGbmModel model = LightGbmModel::parse(three_class_model());
    EXPECT_EQ(model.num_class(), 3);
    EXPECT_EQ(model.num_features(), 2);
    EXPECT_EQ(model.tree_count(), 6U);

    struct Case {
        float x;
        float y;
        std::vector<double> raw;
    };
    // Round 1 (tree 0, 1, 2) plus round 2's constants (0.1, 0, -0.1).
    const std::vector<Case> cases = {
        {0.0F, 0.0F, {1.0 + 0.1, 0.2 + 0.0, 0.3 - 0.1}},
        {2.0F, 1.0F, {-1.0 + 0.1, 0.2 + 0.0, 0.7 - 0.1}},
        {1.0F, 1.0F, {-1.0 + 0.1, 0.2 + 0.0, -0.3 - 0.1}},
        {1.0F, 0.0F, {-1.0 + 0.1, 0.2 + 0.0, 0.3 - 0.1}},
    };
    for (const Case& c : cases) {
        const float row[2] = {c.x, c.y};
        double raw[3];
        model.predict_raw(row, raw);
        double prob[3];
        model.predict(row, prob);
        const std::vector<double> expected = softmax(c.raw);
        for (std::size_t k = 0; k < 3; ++k) {
            EXPECT_NEAR(raw[k], c.raw[k], 1e-12);
            EXPECT_NEAR(prob[k], expected[k], 1e-12);
        }
        EXPECT_NEAR(prob[0] + prob[1] + prob[2], 1.0, 1e-12);
    }
}

TEST(LightGbm, RoundTripsThroughText) {
    const LightGbmModel model = LightGbmModel::parse(three_class_model());
    const std::string text = model.to_text();
    const LightGbmModel again = LightGbmModel::parse(text);
    EXPECT_EQ(again.to_text(), text);
    const float row[2] = {0.25F, 0.75F};
    double a[3];
    double b[3];
    model.predict(row, a);
    again.predict(row, b);
    for (std::size_t k = 0; k < 3; ++k) {
        EXPECT_DOUBLE_EQ(a[k], b[k]);
    }
}

TEST(LightGbm, BinaryObjectiveUsesSigmoid) {
    std::string text = header(1, 0, "binary sigmoid:1");
    text += constant_tree(0, "0.75");
    text += "end of trees\n";
    const LightGbmModel model = LightGbmModel::parse(text);
    const float row[1] = {0.0F};
    double p = 0.0;
    model.predict(row, &p);
    EXPECT_NEAR(p, 1.0 / (1.0 + std::exp(-0.75)), 1e-12);
}

/// One split on feature 0 at threshold 1 with the given decision_type; leaf 0 (left)
/// is -1 and leaf 1 (right) is +1.
double missing_value_output(int decision_type, float value) {
    std::string text = header(1, 0, "regression");
    text += "Tree=0\nnum_leaves=2\nnum_cat=0\nsplit_feature=0\nsplit_gain=1\nthreshold=1\n"
            "decision_type=" + std::to_string(decision_type) +
            "\nleft_child=-1\nright_child=-2\nleaf_value=-1 1\nis_linear=0\nshrinkage=1\n\n\n";
    text += "end of trees\n";
    const LightGbmModel model = LightGbmModel::parse(text);
    double out = 0.0;
    model.predict_raw(&value, &out);
    return out;
}

TEST(LightGbm, MissingValueRules) {
    const float quiet_nan = std::numeric_limits<float>::quiet_NaN();
    // Missing type NaN (2 << 2), default left (bit 1): NaN goes left; default right: right.
    EXPECT_EQ(missing_value_output(8 | 2, quiet_nan), -1.0);
    EXPECT_EQ(missing_value_output(8, quiet_nan), 1.0);
    // Missing type none: NaN is read as 0, and 0 <= 1 goes left.
    EXPECT_EQ(missing_value_output(2, quiet_nan), -1.0);
    // Missing type zero (1 << 2): an exact zero follows the default direction.
    EXPECT_EQ(missing_value_output(4, 0.0F), 1.0);       // default right
    EXPECT_EQ(missing_value_output(4 | 2, 0.0F), -1.0);  // default left
    // Ordinary values: v <= threshold goes left, including equality.
    EXPECT_EQ(missing_value_output(2, 1.0F), -1.0);
    EXPECT_EQ(missing_value_output(2, 1.5F), 1.0);
}

TEST(LightGbm, CategoricalSplit) {
    std::string text = header(1, 0, "regression");
    // Category set {0, 2} (bits 0 and 2 of the word 5) goes left.
    text += "Tree=0\nnum_leaves=2\nnum_cat=1\nsplit_feature=0\nsplit_gain=1\nthreshold=0\n"
            "decision_type=1\nleft_child=-1\nright_child=-2\nleaf_value=-1 1\n"
            "cat_boundaries=0 1\ncat_threshold=5\nis_linear=0\nshrinkage=1\n\n\n";
    text += "end of trees\n";
    const LightGbmModel model = LightGbmModel::parse(text);
    const auto output = [&](float v) {
        double out = 0.0;
        model.predict_raw(&v, &out);
        return out;
    };
    EXPECT_EQ(output(0.0F), -1.0);
    EXPECT_EQ(output(2.0F), -1.0);
    EXPECT_EQ(output(1.0F), 1.0);
    EXPECT_EQ(output(3.0F), 1.0);
    EXPECT_EQ(output(40.0F), 1.0);   // beyond the bitset
    EXPECT_EQ(output(-1.0F), 1.0);   // negative
    EXPECT_EQ(output(std::numeric_limits<float>::quiet_NaN()), 1.0);
}

TEST(LightGbm, RejectsMalformedInput) {
    const auto message = [](const std::string& text) -> std::string {
        try {
            LightGbmModel::parse(text);
        } catch (const ValueError& e) {
            return e.what();
        }
        return "";
    };
    EXPECT_EQ(message("garbage\n").rfind("lightgbm:", 0), 0U);
    EXPECT_EQ(message("").rfind("lightgbm:", 0), 0U);

    std::string truncated = three_class_model();
    truncated.erase(truncated.find("end of trees"));
    EXPECT_EQ(message(truncated).rfind("lightgbm:", 0), 0U);

    // Child links that make a cycle (node 1's child is node 0).
    std::string cyclic = header(1, 1, "regression");
    cyclic +=
        "Tree=0\nnum_leaves=3\nnum_cat=0\nsplit_feature=0 1\nthreshold=1 1\ndecision_type=2 2\n"
        "left_child=1 0\nright_child=-1 -2\nleaf_value=1 2 3\n\n\n";
    cyclic += "end of trees\n";
    EXPECT_EQ(message(cyclic).rfind("lightgbm:", 0), 0U);

    // A split on a feature the model does not have.
    std::string bad_feature = header(1, 0, "regression");
    bad_feature +=
        "Tree=0\nnum_leaves=2\nnum_cat=0\nsplit_feature=3\nthreshold=1\ndecision_type=2\n"
        "left_child=-1\nright_child=-2\nleaf_value=1 2\n\n\n";
    bad_feature += "end of trees\n";
    EXPECT_EQ(message(bad_feature).rfind("lightgbm:", 0), 0U);

    // Linear trees are refused.
    std::string linear = header(1, 0, "regression");
    linear += "Tree=0\nnum_leaves=1\nleaf_value=1\nis_linear=1\n\n\nend of trees\n";
    EXPECT_EQ(message(linear).rfind("lightgbm:", 0), 0U);

    EXPECT_THROW(LightGbmModel::load_file("/nonexistent/dir/model.txt"), ValueError);
}

}  // namespace
}  // namespace alphashape
