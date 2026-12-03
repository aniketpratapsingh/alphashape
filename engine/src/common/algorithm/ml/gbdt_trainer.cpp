#include "common/algorithm/ml/gbdt_trainer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>

#include "base/utils/error.hpp"

namespace alphashape::ml {

namespace {

[[noreturn]] void fail(const std::string& message) {
    throw ValueError("lightgbm: " + message);
}

constexpr double kAbsentClassScore = -10.0;
constexpr double kMinHessianSum = 1e-3;

/// Per-feature bin boundaries and the binned copy of the data.
struct BinnedData {
    std::size_t rows = 0;
    int cols = 0;
    std::vector<std::vector<double>> thresholds;  ///< per feature, ascending
    std::vector<std::size_t> offset;              ///< first histogram slot of each feature
    std::size_t slots = 0;                        ///< total histogram slots
    std::vector<std::uint8_t> bins;               ///< row-major rows x cols
};

BinnedData bin_features(const std::vector<float>& features, std::size_t rows, int cols,
                        int max_bins) {
    BinnedData out;
    out.rows = rows;
    out.cols = cols;
    const std::size_t width = static_cast<std::size_t>(cols);
    out.thresholds.resize(width);
    out.offset.resize(width);
    out.bins.resize(rows * width);
    std::vector<float> column(rows);
    for (std::size_t c = 0; c < width; ++c) {
        for (std::size_t r = 0; r < rows; ++r) {
            column[r] = features[r * width + c];
        }
        std::vector<float> distinct = column;
        std::sort(distinct.begin(), distinct.end());
        distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
        std::vector<double>& thr = out.thresholds[c];
        const std::size_t d = distinct.size();
        const std::size_t cap = static_cast<std::size_t>(max_bins);
        if (d >= 2) {
            if (d <= cap) {
                for (std::size_t i = 1; i < d; ++i) {
                    thr.push_back((static_cast<double>(distinct[i - 1]) +
                                   static_cast<double>(distinct[i])) *
                                  0.5);
                }
            } else {
                // Quantile cuts over the distinct values: bin i ends before distinct[i*d/cap].
                for (std::size_t i = 1; i < cap; ++i) {
                    const std::size_t at = i * d / cap;
                    const double cut = (static_cast<double>(distinct[at - 1]) +
                                        static_cast<double>(distinct[at])) *
                                       0.5;
                    if (thr.empty() || cut > thr.back()) {
                        thr.push_back(cut);
                    }
                }
            }
        }
        out.offset[c] = out.slots;
        out.slots += thr.size() + 1;
        for (std::size_t r = 0; r < rows; ++r) {
            const double v = static_cast<double>(column[r]);
            const auto it = std::lower_bound(thr.begin(), thr.end(), v);
            out.bins[r * width + c] = static_cast<std::uint8_t>(it - thr.begin());
        }
    }
    return out;
}

struct Histogram {
    std::vector<double> grad;
    std::vector<double> hess;
    std::vector<int> count;
};

struct SplitCandidate {
    double gain = 0.0;
    int feature = -1;
    int bin = -1;  ///< rows with bin <= this go left
};

struct Leaf {
    std::vector<std::uint32_t> rows;
    Histogram hist;
    double grad = 0.0;
    double hess = 0.0;
    int parent_node = -1;
    bool is_left = false;
    SplitCandidate best;
};

void build_histogram(const BinnedData& data, const std::vector<std::uint32_t>& rows,
                     const std::vector<double>& g, const std::vector<double>& h, Histogram& out) {
    out.grad.assign(data.slots, 0.0);
    out.hess.assign(data.slots, 0.0);
    out.count.assign(data.slots, 0);
    const std::size_t width = static_cast<std::size_t>(data.cols);
    for (const std::uint32_t r : rows) {
        const std::uint8_t* row_bins = &data.bins[static_cast<std::size_t>(r) * width];
        const double gr = g[r];
        const double hr = h[r];
        for (std::size_t c = 0; c < width; ++c) {
            const std::size_t slot = data.offset[c] + row_bins[c];
            out.grad[slot] += gr;
            out.hess[slot] += hr;
            out.count[slot] += 1;
        }
    }
}

SplitCandidate find_split(const BinnedData& data, const Histogram& hist, double total_g,
                          double total_h, int total_n, const GbdtOptions& opt) {
    SplitCandidate best;
    const double base = total_g * total_g / (total_h + opt.lambda_l2 + 1e-9);
    for (std::size_t c = 0; c < static_cast<std::size_t>(data.cols); ++c) {
        const std::size_t cuts = data.thresholds[c].size();
        double gl = 0.0;
        double hl = 0.0;
        int nl = 0;
        for (std::size_t b = 0; b < cuts; ++b) {
            const std::size_t slot = data.offset[c] + b;
            gl += hist.grad[slot];
            hl += hist.hess[slot];
            nl += hist.count[slot];
            const int nr = total_n - nl;
            const double hr = total_h - hl;
            if (nl < opt.min_data_in_leaf || nr < opt.min_data_in_leaf ||
                hl < kMinHessianSum || hr < kMinHessianSum) {
                continue;
            }
            const double gr = total_g - gl;
            const double gain = gl * gl / (hl + opt.lambda_l2 + 1e-9) +
                                gr * gr / (hr + opt.lambda_l2 + 1e-9) - base;
            if (gain > best.gain) {
                best.gain = gain;
                best.feature = static_cast<int>(c);
                best.bin = static_cast<int>(b);
            }
        }
    }
    return best;
}

LightGbmTree grow_tree(const BinnedData& data, const std::vector<double>& g,
                       const std::vector<double>& h, const GbdtOptions& opt,
                       std::vector<double>& scores_out) {
    LightGbmTree tree;
    std::vector<Leaf> leaves(1);
    Leaf& root = leaves[0];
    root.rows.resize(data.rows);
    for (std::size_t i = 0; i < data.rows; ++i) {
        root.rows[i] = static_cast<std::uint32_t>(i);
        root.grad += g[i];
        root.hess += h[i];
    }
    build_histogram(data, root.rows, g, h, root.hist);
    root.best = find_split(data, root.hist, root.grad, root.hess,
                           static_cast<int>(root.rows.size()), opt);

    const std::size_t width = static_cast<std::size_t>(data.cols);
    while (static_cast<int>(leaves.size()) < opt.leaves) {
        std::size_t pick = leaves.size();
        double best_gain = 1e-9;
        for (std::size_t i = 0; i < leaves.size(); ++i) {
            if (leaves[i].best.feature >= 0 && leaves[i].best.gain > best_gain) {
                best_gain = leaves[i].best.gain;
                pick = i;
            }
        }
        if (pick == leaves.size()) {
            break;
        }
        const SplitCandidate split = leaves[pick].best;
        const int node = static_cast<int>(tree.split_feature.size());
        const int new_leaf = static_cast<int>(leaves.size());

        Leaf right;
        Leaf left;
        {
            const Leaf& parent = leaves[pick];
            const std::size_t f = static_cast<std::size_t>(split.feature);
            const std::uint8_t cut = static_cast<std::uint8_t>(split.bin);
            for (const std::uint32_t r : parent.rows) {
                if (data.bins[static_cast<std::size_t>(r) * width + f] <= cut) {
                    left.rows.push_back(r);
                    left.grad += g[r];
                    left.hess += h[r];
                } else {
                    right.rows.push_back(r);
                    right.grad += g[r];
                    right.hess += h[r];
                }
            }
            // Histogram subtraction: build the smaller child, derive the larger.
            const bool left_small = left.rows.size() <= right.rows.size();
            Leaf& built = left_small ? left : right;
            Leaf& derived = left_small ? right : left;
            build_histogram(data, built.rows, g, h, built.hist);
            derived.hist.grad.resize(data.slots);
            derived.hist.hess.resize(data.slots);
            derived.hist.count.resize(data.slots);
            for (std::size_t s = 0; s < data.slots; ++s) {
                derived.hist.grad[s] = parent.hist.grad[s] - built.hist.grad[s];
                derived.hist.hess[s] = parent.hist.hess[s] - built.hist.hess[s];
                derived.hist.count[s] = parent.hist.count[s] - built.hist.count[s];
            }
            left.parent_node = node;
            left.is_left = true;
            right.parent_node = node;
            right.is_left = false;
            if (parent.parent_node >= 0) {
                const std::size_t pn = static_cast<std::size_t>(parent.parent_node);
                (parent.is_left ? tree.left_child[pn] : tree.right_child[pn]) = node;
            }
        }
        left.best = find_split(data, left.hist, left.grad, left.hess,
                               static_cast<int>(left.rows.size()), opt);
        right.best = find_split(data, right.hist, right.grad, right.hess,
                                static_cast<int>(right.rows.size()), opt);

        tree.split_feature.push_back(split.feature);
        tree.split_gain.push_back(split.gain);
        tree.threshold.push_back(
            data.thresholds[static_cast<std::size_t>(split.feature)]
                           [static_cast<std::size_t>(split.bin)]);
        tree.decision_type.push_back(2);  // numerical, default left, no missing handling
        tree.left_child.push_back(~static_cast<int>(pick));
        tree.right_child.push_back(~new_leaf);
        tree.internal_count.push_back(static_cast<int>(leaves[pick].rows.size()));

        leaves[pick] = std::move(left);
        leaves.push_back(std::move(right));
    }

    tree.num_leaves = static_cast<int>(leaves.size());
    tree.leaf_value.resize(leaves.size());
    tree.leaf_count.resize(leaves.size());
    scores_out.assign(data.rows, 0.0);
    for (std::size_t i = 0; i < leaves.size(); ++i) {
        const double value =
            -leaves[i].grad / (leaves[i].hess + opt.lambda_l2 + 1e-9) * opt.learning_rate;
        tree.leaf_value[i] = value;
        tree.leaf_count[i] = static_cast<int>(leaves[i].rows.size());
        for (const std::uint32_t r : leaves[i].rows) {
            scores_out[r] = value;
        }
    }
    tree.shrinkage = opt.learning_rate;
    return tree;
}

}  // namespace

LightGbmModel train_multiclass(const std::vector<float>& features, std::size_t rows, int cols,
                               const std::vector<std::uint8_t>& labels,
                               const GbdtOptions& options) {
    if (cols < 1 || rows == 0) {
        fail("training needs at least one row and one feature");
    }
    if (features.size() != rows * static_cast<std::size_t>(cols) || labels.size() != rows) {
        fail("training data and labels disagree on the row count");
    }
    if (options.num_class < 2 || options.num_class > 255) {
        fail("num_class must be in [2, 255]");
    }
    if (options.rounds < 1 || options.leaves < 2 || options.min_data_in_leaf < 1 ||
        options.max_bins < 2 || options.max_bins > 255 || !(options.learning_rate > 0.0)) {
        fail("invalid training options");
    }
    if (rows >= std::numeric_limits<std::uint32_t>::max()) {
        fail("too many training rows");
    }
    const std::size_t num_class = static_cast<std::size_t>(options.num_class);
    std::vector<std::size_t> class_rows(num_class, 0);
    for (const std::uint8_t label : labels) {
        if (label >= num_class) {
            fail("label " + std::to_string(label) + " is outside [0, num_class)");
        }
        ++class_rows[label];
    }
    std::vector<std::size_t> present;
    for (std::size_t k = 0; k < num_class; ++k) {
        if (class_rows[k] > 0) {
            present.push_back(k);
        }
    }
    if (present.size() < 2) {
        fail("training needs examples of at least two classes");
    }

    const BinnedData data = bin_features(features, rows, cols, options.max_bins);

    // raw[k * rows + r]: the running score of class k at row r (present classes only).
    std::vector<double> raw(num_class * rows, 0.0);
    std::vector<std::vector<LightGbmTree>> per_round;
    std::vector<double> prob(present.size());
    std::vector<double> delta;
    std::vector<std::vector<double>> grads(present.size(), std::vector<double>(rows));
    std::vector<std::vector<double>> hesss(present.size(), std::vector<double>(rows));

    for (int iteration = 0; iteration < options.rounds; ++iteration) {
        // Gradients of the softmax cross entropy, all classes from the same scores.
        for (std::size_t r = 0; r < rows; ++r) {
            double top = -std::numeric_limits<double>::infinity();
            for (const std::size_t k : present) {
                top = std::max(top, raw[k * rows + r]);
            }
            double sum = 0.0;
            for (std::size_t i = 0; i < present.size(); ++i) {
                prob[i] = std::exp(raw[present[i] * rows + r] - top);
                sum += prob[i];
            }
            for (std::size_t i = 0; i < present.size(); ++i) {
                const double p = prob[i] / sum;
                const double y = labels[r] == present[i] ? 1.0 : 0.0;
                grads[i][r] = p - y;
                hesss[i][r] = std::max(p * (1.0 - p), 1e-6);
            }
        }
        std::vector<LightGbmTree> trees(num_class);
        for (std::size_t i = 0; i < present.size(); ++i) {
            const std::size_t k = present[i];
            trees[k] = grow_tree(data, grads[i], hesss[i], options, delta);
            for (std::size_t r = 0; r < rows; ++r) {
                raw[k * rows + r] += delta[r];
            }
        }
        for (std::size_t k = 0; k < num_class; ++k) {
            if (class_rows[k] == 0) {
                LightGbmTree constant;
                constant.num_leaves = 1;
                // The whole (very negative) score goes into the first round's tree.
                constant.leaf_value = {iteration == 0 ? kAbsentClassScore : 0.0};
                constant.leaf_count = {0};
                trees[k] = std::move(constant);
            }
        }
        per_round.push_back(std::move(trees));
        if (options.on_round && !options.on_round(iteration + 1, options.rounds)) {
            break;
        }
    }

    std::vector<LightGbmTree> all;
    for (auto& round_trees : per_round) {
        for (auto& t : round_trees) {
            all.push_back(std::move(t));
        }
    }
    return LightGbmModel::from_trees(std::move(all), options.num_class, cols,
                                     "multiclass num_class:" + std::to_string(options.num_class));
}

}  // namespace alphashape::ml
