#pragma once

// A small gradient-boosted decision tree trainer for the point classifier
// (WP-15.14). Multiclass softmax boosting over histogram-binned features with
// leaf-wise tree growth (the scheme of Ke et al. 2017, "LightGBM: A Highly
// Efficient Gradient Boosting Decision Tree"), written from the published
// algorithm. The result is a LightGbmModel, so it is written in LightGBM's text
// format and evaluated by the loader; no LightGBM library is involved.
//
// Deterministic and single-threaded: the same data and options give a
// byte-identical model.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "common/algorithm/ml/lightgbm_loader.hpp"

namespace alphashape::ml {

struct GbdtOptions {
    int num_class = 18;
    int rounds = 500;
    double learning_rate = 0.05;
    int leaves = 63;            ///< maximum leaves per tree
    int min_data_in_leaf = 20;
    int max_bins = 255;         ///< histogram bins per feature (2..255)
    double lambda_l2 = 0.0;
    /// Called after every round with (round, rounds); return false to stop early
    /// (the model so far is returned). May be empty.
    std::function<bool(int, int)> on_round;
};

/// Trains a multiclass model. `features` is row-major rows x cols; `labels` holds
/// one class in [0, num_class) per row. Classes with no example get a constant
/// (very unlikely) tree so the model keeps num_class outputs. Throws
/// ValueError("lightgbm: ...") on inconsistent input.
LightGbmModel train_multiclass(const std::vector<float>& features, std::size_t rows, int cols,
                               const std::vector<std::uint8_t>& labels,
                               const GbdtOptions& options);

}  // namespace alphashape::ml
