#pragma once

// LightGBM text-model reader, writer and evaluator (WP-15.14).
//
// The point classifier is a gradient-boosted tree ensemble stored in LightGBM's
// documented text format ("tree" / "version=v4" header, one "Tree=N" block per tree,
// "end of trees"). Unlike the ONNX Runtime wrapper (WP-15.6) this needs no shared
// library: the format is simple, so the engine parses it itself and evaluates the
// trees directly. A model file written here also loads in the LightGBM library, and a
// file written by LightGBM loads here, so models can be trained elsewhere.
//
// Supported: numerical and categorical splits, the missing-value rules of the format
// (none / zero / NaN with a default direction), single-leaf trees, and the
// multiclass (softmax), multiclassova / binary (sigmoid) and raw-score objectives.
// Linear trees are rejected with a clear error. Every failure is a
// ValueError("lightgbm: <message>").

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace alphashape::ml {

/// One decision tree. Internal nodes are numbered 0..num_leaves-2 with the root at 0;
/// a child value >= 0 is an internal node and a negative value c is the leaf ~c.
struct LightGbmTree {
    int num_leaves = 1;
    std::vector<int> split_feature;
    std::vector<double> split_gain;
    std::vector<double> threshold;
    std::vector<std::int8_t> decision_type;  ///< bit0 categorical, bit1 default-left, bits2-3 missing
    std::vector<int> left_child;
    std::vector<int> right_child;
    std::vector<double> leaf_value;
    std::vector<int> leaf_count;
    std::vector<int> internal_count;
    std::vector<int> cat_boundaries;          ///< categorical splits only
    std::vector<std::uint32_t> cat_threshold;
    double shrinkage = 1.0;

    /// Leaf output for one feature row.
    double predict(const float* row) const;
};

class LightGbmModel {
public:
    /// Parse a model from its text. Throws ValueError("lightgbm: ...").
    static LightGbmModel parse(const std::string& text);
    /// Read and parse a model file.
    static LightGbmModel load_file(const std::string& path);

    /// The model in LightGBM's text format (doubles at full round-trip precision).
    std::string to_text() const;
    void save_file(const std::string& path) const;

    int num_class() const { return num_class_; }
    int trees_per_iteration() const { return trees_per_iteration_; }
    int num_features() const { return max_feature_idx_ + 1; }
    std::size_t tree_count() const { return trees_.size(); }
    const std::string& objective() const { return objective_; }
    const std::vector<LightGbmTree>& trees() const { return trees_; }

    /// Raw (pre-transform) scores for one row of num_features() floats; `out` has
    /// trees_per_iteration() entries.
    void predict_raw(const float* row, double* out) const;
    /// Scores after the objective's transform (softmax for multiclass); `out` has
    /// trees_per_iteration() entries.
    void predict(const float* row, double* out) const;

    /// Assemble a model from trees (the trainer's constructor). `objective` is e.g.
    /// "multiclass num_class:18"; trees are in iteration-major order.
    static LightGbmModel from_trees(std::vector<LightGbmTree> tree_list, int num_class,
                                    int num_features, const std::string& objective);

private:
    void validate() const;

    int num_class_ = 1;
    int trees_per_iteration_ = 1;
    int max_feature_idx_ = -1;
    std::string objective_;  ///< the full objective line (name plus options)
    std::string objective_name_;
    double sigmoid_ = 1.0;
    std::vector<LightGbmTree> trees_;
};

}  // namespace alphashape::ml
