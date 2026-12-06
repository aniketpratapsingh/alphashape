// Real-data SfM validation on Tanks and Temples scenes and on the
// thousand-image hierarchical case (label "real"; each skips unless its
// environment variable is set, see real_data.hpp).

#include <iostream>

#include <gtest/gtest.h>

#include "real_data.hpp"
#include "sfm_eval_project.hpp"

namespace alphashape {
namespace {

constexpr double kMaxRelativeCentreError = 0.005;  // 0.5 % of the scene extent
constexpr double kMinHierarchicalRecall = 0.90;
constexpr std::size_t kHierarchicalImages = 1000;

TEST(Sfm, TanksAndTemples) {
    const std::vector<real::Scene> scenes = real::find_scenes("ALPHASHAPE_TNT_DIR");
    if (scenes.empty()) {
        GTEST_SKIP() << "ALPHASHAPE_TNT_DIR not set or holds no scene";
    }
    for (const real::Scene& scene : scenes) {
        const eval::SfmEvalResult r = eval::evaluate_project(scene.project, scene.reference);
        std::cout << "[tnt] " << scene.name << " images=" << r.reference_images
                  << " recall=" << r.registration_recall
                  << " centre_error_rel=" << r.centre_error_relative << '\n';
        ASSERT_TRUE(r.aligned) << scene.name << ": " << r.note;
        EXPECT_LE(r.centre_error_relative, kMaxRelativeCentreError) << scene.name;
    }
}

TEST(Sfm, HierarchicalThousand) {
    const std::vector<real::Scene> scenes = real::find_scenes("ALPHASHAPE_HIERARCHICAL_DIR");
    if (scenes.empty()) {
        GTEST_SKIP() << "ALPHASHAPE_HIERARCHICAL_DIR not set or holds no scene";
    }
    for (const real::Scene& scene : scenes) {
        const eval::SfmEvalResult r = eval::evaluate_project(scene.project, scene.reference);
        std::cout << "[hierarchical] " << scene.name << " images=" << r.reference_images
                  << " recall=" << r.registration_recall
                  << " median_reproj_px=" << r.median_reproj_px << '\n';
        ASSERT_TRUE(r.aligned) << scene.name << ": " << r.note;
        EXPECT_GE(r.reference_images, kHierarchicalImages) << scene.name;
        EXPECT_GE(r.registration_recall, kMinHierarchicalRecall) << scene.name;
    }
}

}  // namespace
}  // namespace alphashape
