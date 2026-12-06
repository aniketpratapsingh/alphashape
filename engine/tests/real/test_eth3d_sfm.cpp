// Real-data SfM validation on ETH3D scenes (label "real"; skipped unless
// ALPHASHAPE_ETH3D_DIR is set, see real_data.hpp for the directory layout).

#include <iostream>
#include <vector>

#include <gtest/gtest.h>

#include "real_data.hpp"
#include "sfm_eval_project.hpp"

namespace alphashape {
namespace {

constexpr double kMaxMedianReprojPx = 0.60;
constexpr double kMinMeanRecall = 0.90;
constexpr std::size_t kMinImagesForRecall = 20;

struct SceneResult {
    real::Scene scene;
    eval::SfmEvalResult result;
};

std::vector<SceneResult> evaluate_all() {
    std::vector<SceneResult> out;
    for (const real::Scene& scene : real::find_scenes("ALPHASHAPE_ETH3D_DIR")) {
        SceneResult r{scene, eval::evaluate_project(scene.project, scene.reference)};
        std::cout << "[eth3d] " << scene.name << " images=" << r.result.reference_images
                  << " recall=" << r.result.registration_recall
                  << " median_reproj_px=" << r.result.median_reproj_px
                  << " centre_error_rel=" << r.result.centre_error_relative << '\n';
        out.push_back(std::move(r));
    }
    return out;
}

TEST(Sfm, Eth3dMedianReprojection) {
    const std::vector<SceneResult> results = evaluate_all();
    if (results.empty()) {
        GTEST_SKIP() << "ALPHASHAPE_ETH3D_DIR not set or holds no scene";
    }
    for (const SceneResult& r : results) {
        ASSERT_TRUE(r.result.aligned) << r.scene.name << ": " << r.result.note;
        EXPECT_LE(r.result.median_reproj_px, kMaxMedianReprojPx) << r.scene.name;
    }
}

TEST(Sfm, Eth3dRegistrationRate) {
    const std::vector<SceneResult> results = evaluate_all();
    if (results.empty()) {
        GTEST_SKIP() << "ALPHASHAPE_ETH3D_DIR not set or holds no scene";
    }
    double sum = 0.0;
    std::size_t count = 0;
    for (const SceneResult& r : results) {
        if (r.result.reference_images >= kMinImagesForRecall) {
            sum += r.result.registration_recall;
            ++count;
        }
    }
    if (count == 0) {
        GTEST_SKIP() << "no ETH3D scene with at least " << kMinImagesForRecall << " images";
    }
    EXPECT_GE(sum / static_cast<double>(count), kMinMeanRecall);
}

}  // namespace
}  // namespace alphashape
