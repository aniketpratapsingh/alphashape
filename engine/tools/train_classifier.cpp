// train_classifier -- trains the point-cloud classifier from classified LAS files
// (WP-15.14). Not shipped; the released model is produced offline with it.
//
//   train_classifier --out model.txt --las tile1.las [--las tile2.las ...]
//                    [--rounds 500] [--learning-rate 0.05] [--leaves 63]
//                    [--holdout-every 5] [--max-train-points 200000]
//
// Features come from the engine's multi-scale feature extractor; labels are the LAS
// classification codes mapped onto PointClass. Every Nth point (holdout-every, 0 for
// none) is held out and scored: overall accuracy and mean IoU are printed, then the
// booster is written in LightGBM's text format.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <iostream>
#include <string>
#include <vector>

#include "common/algorithm/ml/lightgbm_loader.hpp"
#include "common/algorithm/point_cloud/features.hpp"
#include "common/algorithm/point_cloud/point_classification.hpp"
#include "model/cloud/point_attributes.hpp"
#include "training/las_read_min.hpp"

namespace {

using alphashape::PointClass;
namespace pc = alphashape::point_classification;

/// ASPRS code -> PointClass index (the inverse of the export table, plus the codes
/// that have no class of their own: Building to Manmade, Low Point to HighNoise, Rail
/// to RoadSurface).
std::uint8_t class_of_las(std::uint8_t code) {
    if (code != 6 && code != 7) {
        const auto cls = alphashape::from_las_class(code, alphashape::LasVersion::V1_4);
        if (cls.has_value() && *cls != PointClass::Car && *cls != PointClass::Manmade) {
            return alphashape::class_index(*cls);
        }
    }
    switch (code) {
        case 6:
            return alphashape::class_index(PointClass::Manmade);
        case 7:
            return alphashape::class_index(PointClass::HighNoise);
        case 10:
            return alphashape::class_index(PointClass::RoadSurface);
        default:
            return alphashape::class_index(PointClass::Unclassified);
    }
}

struct Args {
    std::vector<std::string> las;
    std::string out;
    int rounds = 500;
    double learning_rate = 0.05;
    int leaves = 63;
    int holdout_every = 5;
    std::size_t max_train = 200000;
};

bool parse_args(int argc, char** argv, Args& args) {
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("missing value for " + key);
            }
            return argv[++i];
        };
        if (key == "--las") {
            args.las.push_back(value());
        } else if (key == "--out") {
            args.out = value();
        } else if (key == "--rounds") {
            args.rounds = std::stoi(value());
        } else if (key == "--learning-rate") {
            args.learning_rate = std::stod(value());
        } else if (key == "--leaves") {
            args.leaves = std::stoi(value());
        } else if (key == "--holdout-every") {
            args.holdout_every = std::stoi(value());
        } else if (key == "--max-train-points") {
            args.max_train = static_cast<std::size_t>(std::stoull(value()));
        } else {
            throw std::runtime_error("unknown argument " + key);
        }
    }
    return !args.las.empty() && !args.out.empty();
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Args args;
        if (!parse_args(argc, argv, args)) {
            std::cerr << "usage: train_classifier --out model.txt --las file.las [--las ...] "
                         "[--rounds N] [--learning-rate X] [--leaves N] [--holdout-every N] "
                         "[--max-train-points N]\n";
            return 2;
        }
        pc::PointFeatures train_features;
        std::vector<std::uint8_t> train_labels;
        pc::PointFeatures hold_features;
        std::vector<std::uint8_t> hold_labels;

        for (const std::string& path : args.las) {
            const alphashape::tools::LasPoints las = alphashape::tools::read_las_min(path);
            alphashape::PointCloud cloud;
            cloud.points = las.points;
            std::cerr << path << ": " << cloud.points.size() << " points\n";
            const pc::PointFeatures features = pc::compute_features(cloud, pc::FeatureOptions{});
            const std::size_t width = static_cast<std::size_t>(pc::kFeatureCount);
            // Thin the training share to max_train points per file, evenly.
            const std::size_t stride =
                std::max<std::size_t>(1, cloud.points.size() / std::max<std::size_t>(1, args.max_train));
            for (std::size_t i = 0; i < cloud.points.size(); ++i) {
                const bool held = args.holdout_every > 0 &&
                                  i % static_cast<std::size_t>(args.holdout_every) == 0;
                if (!held && i % stride != 0) {
                    continue;
                }
                pc::PointFeatures& dst = held ? hold_features : train_features;
                std::vector<std::uint8_t>& labels = held ? hold_labels : train_labels;
                dst.values.insert(dst.values.end(), features.values.begin() + static_cast<std::ptrdiff_t>(i * width),
                                  features.values.begin() + static_cast<std::ptrdiff_t>((i + 1) * width));
                dst.point_count += 1;
                labels.push_back(class_of_las(las.las_class[i]));
            }
        }

        pc::TrainOptions options;
        options.rounds = args.rounds;
        options.learning_rate = args.learning_rate;
        options.leaves = args.leaves;
        std::cerr << "training on " << train_labels.size() << " points\n";
        const pc::ClassifierModel model = pc::train_classifier(train_features, train_labels, options);

        if (!hold_labels.empty()) {
            const std::vector<pc::ClassProbabilities> probs = model.predict(hold_features);
            std::vector<std::uint8_t> predicted(probs.size());
            for (std::size_t i = 0; i < probs.size(); ++i) {
                std::size_t best = 0;
                for (std::size_t c = 1; c < probs[i].size(); ++c) {
                    if (probs[i][c] > probs[i][best]) {
                        best = c;
                    }
                }
                predicted[i] = static_cast<std::uint8_t>(best);
            }
            const pc::ClassificationScores scores = pc::evaluate_classes(hold_labels, predicted);
            std::cout << "holdout points: " << hold_labels.size() << "\n"
                      << "holdout accuracy: " << scores.accuracy << "\n"
                      << "holdout mIoU: " << scores.mean_iou << "\n";
        }
        model.booster().save_file(args.out);
        std::cerr << "wrote " << args.out << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "train_classifier: " << e.what() << "\n";
        return 1;
    }
}
