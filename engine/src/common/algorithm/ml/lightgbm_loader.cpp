#include "common/algorithm/ml/lightgbm_loader.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <locale>
#include <map>
#include <sstream>
#include <utility>

#include "base/platform/env.hpp"
#include "base/utils/error.hpp"

namespace alphashape::ml {

namespace {

constexpr double kZeroThreshold = 1e-35;
constexpr int kMissingZero = 1;
constexpr int kMissingNan = 2;

[[noreturn]] void fail(const std::string& message) {
    throw ValueError("lightgbm: " + message);
}

std::string trim(const std::string& s) {
    std::size_t b = 0;
    std::size_t e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) {
        ++b;
    }
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) {
        --e;
    }
    return s.substr(b, e - b);
}

std::vector<std::string> split_tokens(const std::string& value) {
    std::vector<std::string> out;
    std::istringstream in(value);
    in.imbue(std::locale::classic());
    std::string token;
    while (in >> token) {
        out.push_back(token);
    }
    return out;
}

double parse_double(const std::string& token) {
    std::string lower;
    lower.reserve(token.size());
    for (const char c : token) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    if (lower == "nan" || lower == "-nan") {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (lower == "inf" || lower == "+inf" || lower == "infinity") {
        return std::numeric_limits<double>::infinity();
    }
    if (lower == "-inf" || lower == "-infinity") {
        return -std::numeric_limits<double>::infinity();
    }
    std::istringstream in(token);
    in.imbue(std::locale::classic());
    double value = 0.0;
    in >> value;
    if (in.fail()) {
        fail("bad number '" + token + "'");
    }
    return value;
}

long long parse_long(const std::string& token) {
    std::istringstream in(token);
    in.imbue(std::locale::classic());
    long long value = 0;
    in >> value;
    if (in.fail()) {
        fail("bad integer '" + token + "'");
    }
    return value;
}

int parse_int(const std::string& token) {
    const long long v = parse_long(token);
    if (v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
        fail("integer out of range '" + token + "'");
    }
    return static_cast<int>(v);
}

std::vector<double> doubles_of(const std::string& value) {
    std::vector<double> out;
    for (const std::string& t : split_tokens(value)) {
        out.push_back(parse_double(t));
    }
    return out;
}

std::vector<int> ints_of(const std::string& value) {
    std::vector<int> out;
    for (const std::string& t : split_tokens(value)) {
        out.push_back(parse_int(t));
    }
    return out;
}

std::string format_double(double v) {
    if (std::isnan(v)) {
        return "nan";
    }
    if (std::isinf(v)) {
        return v > 0.0 ? "inf" : "-inf";
    }
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out.precision(17);
    out << v;
    return out.str();
}

template <class T, class F>
std::string join(const std::vector<T>& values, F format) {
    std::string out;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            out.push_back(' ');
        }
        out += format(values[i]);
    }
    return out;
}

std::string join_ints(const std::vector<int>& v) {
    return join(v, [](int x) { return std::to_string(x); });
}

std::string join_doubles(const std::vector<double>& v) {
    return join(v, [](double x) { return format_double(x); });
}

using KeyValues = std::map<std::string, std::string>;

const std::string& require(const KeyValues& kv, const std::string& key, const std::string& where) {
    const auto it = kv.find(key);
    if (it == kv.end()) {
        fail(where + " is missing '" + key + "'");
    }
    return it->second;
}

LightGbmTree parse_tree(const KeyValues& kv, std::size_t index) {
    const std::string where = "Tree=" + std::to_string(index);
    LightGbmTree tree;
    tree.num_leaves = parse_int(require(kv, "num_leaves", where));
    if (tree.num_leaves < 1) {
        fail(where + " has num_leaves < 1");
    }
    if (kv.count("is_linear") != 0 && parse_int(kv.at("is_linear")) != 0) {
        fail(where + " is a linear tree, which is not supported");
    }
    tree.leaf_value = doubles_of(require(kv, "leaf_value", where));
    if (static_cast<int>(tree.leaf_value.size()) != tree.num_leaves) {
        fail(where + " leaf_value has the wrong length");
    }
    if (kv.count("shrinkage") != 0) {
        tree.shrinkage = parse_double(kv.at("shrinkage"));
    }
    if (kv.count("leaf_count") != 0) {
        tree.leaf_count = ints_of(kv.at("leaf_count"));
    }
    if (tree.num_leaves == 1) {
        return tree;
    }
    const std::size_t inner = static_cast<std::size_t>(tree.num_leaves - 1);
    tree.split_feature = ints_of(require(kv, "split_feature", where));
    tree.threshold = doubles_of(require(kv, "threshold", where));
    tree.left_child = ints_of(require(kv, "left_child", where));
    tree.right_child = ints_of(require(kv, "right_child", where));
    if (kv.count("decision_type") != 0) {
        for (const int d : ints_of(kv.at("decision_type"))) {
            tree.decision_type.push_back(static_cast<std::int8_t>(d));
        }
    } else {
        tree.decision_type.assign(inner, 0);
    }
    if (kv.count("split_gain") != 0) {
        tree.split_gain = doubles_of(kv.at("split_gain"));
    }
    if (kv.count("internal_count") != 0) {
        tree.internal_count = ints_of(kv.at("internal_count"));
    }
    if (tree.split_feature.size() != inner || tree.threshold.size() != inner ||
        tree.left_child.size() != inner || tree.right_child.size() != inner ||
        tree.decision_type.size() != inner) {
        fail(where + " has node arrays of the wrong length");
    }
    if (kv.count("num_cat") != 0 && parse_int(kv.at("num_cat")) > 0) {
        tree.cat_boundaries = ints_of(require(kv, "cat_boundaries", where));
        for (const std::string& t : split_tokens(require(kv, "cat_threshold", where))) {
            // long long: `long` is 32 bits on Windows and cannot hold UINT32_MAX.
            const long long v = parse_long(t);
            if (v < 0 || v > static_cast<long long>(std::numeric_limits<std::uint32_t>::max())) {
                fail(where + " cat_threshold out of range");
            }
            tree.cat_threshold.push_back(static_cast<std::uint32_t>(v));
        }
    }
    return tree;
}

/// Checks that the child links form one binary tree rooted at node 0 whose leaves
/// are each reached exactly once, and that every split is evaluable.
void validate_tree(const LightGbmTree& tree, int num_features, std::size_t index) {
    const std::string where = "Tree=" + std::to_string(index);
    if (tree.num_leaves == 1) {
        return;
    }
    const int inner = tree.num_leaves - 1;
    std::vector<int> node_refs(static_cast<std::size_t>(inner), 0);
    std::vector<int> leaf_refs(static_cast<std::size_t>(tree.num_leaves), 0);
    const auto count = [&](int child) {
        if (child >= 0) {
            if (child >= inner) {
                fail(where + " has a child index out of range");
            }
            ++node_refs[static_cast<std::size_t>(child)];
        } else {
            const int leaf = ~child;
            if (leaf >= tree.num_leaves) {
                fail(where + " has a leaf index out of range");
            }
            ++leaf_refs[static_cast<std::size_t>(leaf)];
        }
    };
    for (std::size_t i = 0; i < static_cast<std::size_t>(inner); ++i) {
        count(tree.left_child[i]);
        count(tree.right_child[i]);
        if (tree.split_feature[i] < 0 || tree.split_feature[i] >= num_features) {
            fail(where + " splits on a feature outside the model's range");
        }
        if ((tree.decision_type[i] & 1) != 0) {
            const long cat = std::lround(tree.threshold[i]);
            if (cat < 0 || static_cast<std::size_t>(cat) + 1 >= tree.cat_boundaries.size()) {
                fail(where + " has a categorical split without boundaries");
            }
            const int lo = tree.cat_boundaries[static_cast<std::size_t>(cat)];
            const int hi = tree.cat_boundaries[static_cast<std::size_t>(cat) + 1];
            if (lo < 0 || hi < lo || static_cast<std::size_t>(hi) > tree.cat_threshold.size()) {
                fail(where + " has inconsistent categorical boundaries");
            }
        }
    }
    if (node_refs[0] != 0) {
        fail(where + " refers to its root as a child");
    }
    for (int i = 1; i < inner; ++i) {
        if (node_refs[static_cast<std::size_t>(i)] != 1) {
            fail(where + " is not a tree (node reached " +
                 std::to_string(node_refs[static_cast<std::size_t>(i)]) + " times)");
        }
    }
    for (int i = 0; i < tree.num_leaves; ++i) {
        if (leaf_refs[static_cast<std::size_t>(i)] != 1) {
            fail(where + " is not a tree (leaf reached " +
                 std::to_string(leaf_refs[static_cast<std::size_t>(i)]) + " times)");
        }
    }
}

}  // namespace

double LightGbmTree::predict(const float* row) const {
    if (num_leaves <= 1) {
        return leaf_value[0];
    }
    int node = 0;
    while (node >= 0) {
        const std::size_t n = static_cast<std::size_t>(node);
        const int type = decision_type[n];
        double v = static_cast<double>(row[split_feature[n]]);
        const int missing = (type >> 2) & 3;
        bool go_left = false;
        if ((type & 1) != 0) {
            // Categorical: membership of the integer category in a bitset.
            if (std::isnan(v)) {
                go_left = false;
            } else if (v < 0.0 || v >= 2147483648.0) {
                go_left = false;
            } else {
                const long category = static_cast<long>(v);
                const std::size_t slot = static_cast<std::size_t>(std::lround(threshold[n]));
                const long lo = cat_boundaries[slot];
                const long hi = cat_boundaries[slot + 1];
                const long word = category / 32;
                if (word < hi - lo) {
                    const std::uint32_t bits =
                        cat_threshold[static_cast<std::size_t>(lo + word)];
                    go_left = ((bits >> static_cast<unsigned>(category % 32)) & 1U) != 0U;
                }
            }
        } else {
            if (std::isnan(v) && missing != kMissingNan) {
                v = 0.0;
            }
            if ((missing == kMissingZero && std::fabs(v) <= kZeroThreshold) ||
                (missing == kMissingNan && std::isnan(v))) {
                go_left = (type & 2) != 0;
            } else {
                go_left = v <= threshold[n];
            }
        }
        node = go_left ? left_child[n] : right_child[n];
    }
    return leaf_value[static_cast<std::size_t>(~node)];
}

LightGbmModel LightGbmModel::parse(const std::string& text) {
    std::istringstream in(text);
    std::string line;
    KeyValues header;
    bool seen_magic = false;
    std::vector<KeyValues> blocks;
    bool in_tree = false;
    bool ended = false;
    while (std::getline(in, line)) {
        line = trim(line);
        if (line.empty()) {
            in_tree = false;
            continue;
        }
        if (line == "end of trees") {
            ended = true;
            break;
        }
        if (!seen_magic) {
            if (line != "tree") {
                fail("not a LightGBM text model (the first line must be 'tree')");
            }
            seen_magic = true;
            continue;
        }
        const std::size_t eq = line.find('=');
        if (eq == std::string::npos) {
            continue;  // stray word line; the format has none we need
        }
        const std::string key = trim(line.substr(0, eq));
        const std::string value = trim(line.substr(eq + 1));
        if (key == "Tree") {
            blocks.emplace_back();
            in_tree = true;
            continue;
        }
        if (in_tree) {
            blocks.back()[key] = value;
        } else if (blocks.empty()) {
            header[key] = value;
        }
    }
    if (!seen_magic) {
        fail("not a LightGBM text model (empty input)");
    }
    if (!ended) {
        fail("model text is truncated (no 'end of trees' marker)");
    }
    LightGbmModel model;
    model.num_class_ = parse_int(require(header, "num_class", "header"));
    model.trees_per_iteration_ = header.count("num_tree_per_iteration") != 0
                                     ? parse_int(header.at("num_tree_per_iteration"))
                                     : model.num_class_;
    model.max_feature_idx_ = parse_int(require(header, "max_feature_idx", "header"));
    if (header.count("objective") != 0) {
        model.objective_ = header.at("objective");
        const std::vector<std::string> parts = split_tokens(model.objective_);
        if (!parts.empty()) {
            model.objective_name_ = parts[0];
        }
        for (const std::string& part : parts) {
            if (part.rfind("sigmoid:", 0) == 0) {
                model.sigmoid_ = parse_double(part.substr(8));
            }
        }
    }
    for (std::size_t i = 0; i < blocks.size(); ++i) {
        model.trees_.push_back(parse_tree(blocks[i], i));
    }
    model.validate();
    return model;
}

void LightGbmModel::validate() const {
    if (num_class_ < 1 || trees_per_iteration_ < 1) {
        fail("num_class and num_tree_per_iteration must be positive");
    }
    if (max_feature_idx_ < 0) {
        fail("max_feature_idx must be non-negative");
    }
    if (trees_.empty()) {
        fail("the model has no trees");
    }
    if (trees_.size() % static_cast<std::size_t>(trees_per_iteration_) != 0) {
        fail("tree count is not a multiple of num_tree_per_iteration");
    }
    if (objective_name_ == "multiclass" || objective_name_ == "softmax" ||
        objective_name_ == "multiclassova") {
        if (trees_per_iteration_ != num_class_) {
            fail("a multiclass model needs num_tree_per_iteration == num_class");
        }
    }
    for (std::size_t i = 0; i < trees_.size(); ++i) {
        validate_tree(trees_[i], num_features(), i);
    }
}

LightGbmModel LightGbmModel::load_file(const std::string& path) {
    std::ifstream in(platform::path_from_utf8(path), std::ios::binary);
    if (!in) {
        fail("cannot open model file '" + path + "'");
    }
    std::ostringstream text;
    text << in.rdbuf();
    return parse(text.str());
}

void LightGbmModel::save_file(const std::string& path) const {
    std::ofstream out(platform::path_from_utf8(path), std::ios::binary | std::ios::trunc);
    if (!out) {
        fail("cannot write model file '" + path + "'");
    }
    out << to_text();
    out.flush();
    if (!out) {
        fail("failed writing model file '" + path + "'");
    }
}

LightGbmModel LightGbmModel::from_trees(std::vector<LightGbmTree> tree_list, int num_class,
                                        int num_features, const std::string& objective) {
    LightGbmModel model;
    model.num_class_ = num_class;
    model.trees_per_iteration_ = num_class;
    model.max_feature_idx_ = num_features - 1;
    model.objective_ = objective;
    const std::vector<std::string> parts = split_tokens(objective);
    if (!parts.empty()) {
        model.objective_name_ = parts[0];
    }
    model.trees_ = std::move(tree_list);
    model.validate();
    return model;
}

std::string LightGbmModel::to_text() const {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "tree\nversion=v4\n";
    out << "num_class=" << num_class_ << "\n";
    out << "num_tree_per_iteration=" << trees_per_iteration_ << "\n";
    out << "label_index=0\n";
    out << "max_feature_idx=" << max_feature_idx_ << "\n";
    if (!objective_.empty()) {
        out << "objective=" << objective_ << "\n";
    }
    out << "feature_names=";
    for (int i = 0; i < num_features(); ++i) {
        out << (i > 0 ? " " : "") << "Column_" << i;
    }
    out << "\nfeature_infos=";
    for (int i = 0; i < num_features(); ++i) {
        out << (i > 0 ? " " : "") << "none";
    }
    out << "\n\n";
    for (std::size_t t = 0; t < trees_.size(); ++t) {
        const LightGbmTree& tree = trees_[t];
        out << "Tree=" << t << "\n";
        out << "num_leaves=" << tree.num_leaves << "\n";
        out << "num_cat=" << (tree.cat_boundaries.empty() ? std::size_t{0} : tree.cat_boundaries.size() - 1)
            << "\n";
        if (tree.num_leaves > 1) {
            out << "split_feature=" << join_ints(tree.split_feature) << "\n";
            std::vector<double> gain = tree.split_gain;
            gain.resize(tree.split_feature.size(), 0.0);
            out << "split_gain=" << join_doubles(gain) << "\n";
            out << "threshold=" << join_doubles(tree.threshold) << "\n";
            out << "decision_type="
                << join(tree.decision_type, [](std::int8_t d) { return std::to_string(d); })
                << "\n";
            out << "left_child=" << join_ints(tree.left_child) << "\n";
            out << "right_child=" << join_ints(tree.right_child) << "\n";
        }
        out << "leaf_value=" << join_doubles(tree.leaf_value) << "\n";
        std::vector<int> leaf_count = tree.leaf_count;
        leaf_count.resize(static_cast<std::size_t>(tree.num_leaves), 0);
        out << "leaf_weight=" << join_ints(leaf_count) << "\n";
        out << "leaf_count=" << join_ints(leaf_count) << "\n";
        if (tree.num_leaves > 1) {
            std::vector<int> internal_count = tree.internal_count;
            internal_count.resize(tree.split_feature.size(), 0);
            out << "internal_value=" << join_doubles(std::vector<double>(tree.split_feature.size(), 0.0))
                << "\n";
            out << "internal_weight=" << join_ints(internal_count) << "\n";
            out << "internal_count=" << join_ints(internal_count) << "\n";
            if (!tree.cat_boundaries.empty()) {
                out << "cat_boundaries=" << join_ints(tree.cat_boundaries) << "\n";
                out << "cat_threshold="
                    << join(tree.cat_threshold,
                            [](std::uint32_t w) { return std::to_string(w); })
                    << "\n";
            }
        }
        out << "is_linear=0\n";
        out << "shrinkage=" << format_double(tree.shrinkage) << "\n\n\n";
    }
    out << "end of trees\n";
    return out.str();
}

void LightGbmModel::predict_raw(const float* row, double* out) const {
    const std::size_t width = static_cast<std::size_t>(trees_per_iteration_);
    for (std::size_t c = 0; c < width; ++c) {
        out[c] = 0.0;
    }
    for (std::size_t t = 0; t < trees_.size(); ++t) {
        out[t % width] += trees_[t].predict(row);
    }
}

void LightGbmModel::predict(const float* row, double* out) const {
    predict_raw(row, out);
    const std::size_t width = static_cast<std::size_t>(trees_per_iteration_);
    if (objective_name_ == "multiclass" || objective_name_ == "softmax") {
        double top = out[0];
        for (std::size_t c = 1; c < width; ++c) {
            top = std::max(top, out[c]);
        }
        double sum = 0.0;
        for (std::size_t c = 0; c < width; ++c) {
            out[c] = std::exp(out[c] - top);
            sum += out[c];
        }
        for (std::size_t c = 0; c < width; ++c) {
            out[c] /= sum;
        }
    } else if (objective_name_ == "multiclassova" || objective_name_ == "binary") {
        for (std::size_t c = 0; c < width; ++c) {
            out[c] = 1.0 / (1.0 + std::exp(-sigmoid_ * out[c]));
        }
    }
}

}  // namespace alphashape::ml
