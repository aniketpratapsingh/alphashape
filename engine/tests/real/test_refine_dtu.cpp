// RefineModel on a DTU scan (label "real"; skipped unless ALPHASHAPE_DTU_DIR is
// set, see real_data.hpp for the directory layout). Each scene directory holds
// a project.psz / project.psx whose chunk already has aligned cameras and a
// model built by our pipeline; no data ships with the repository.

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/io/project_io.hpp"
#include "common/tasks/registry.hpp"
#include "model/mesh/mesh.hpp"
#include "real_data.hpp"

namespace alphashape {

TEST(RefineModel, DtuScan1) {
    const std::vector<real::Scene> scenes = real::find_scenes("ALPHASHAPE_DTU_DIR");
    if (scenes.empty()) {
        GTEST_SKIP() << "ALPHASHAPE_DTU_DIR not set or holds no scene";
    }
    for (const real::Scene& scene : scenes) {
        const std::shared_ptr<Document> document = ProjectIO::load(scene.project);
        ASSERT_NE(document->active_chunk(), nullptr) << scene.name;
        const Mesh before = document->active_chunk()->model();
        ASSERT_FALSE(before.empty()) << scene.name << ": the project has no model";

        Params params = make_params(builtin_registry().require("RefineModel"));
        run_task(builtin_registry(), *document, "RefineModel", params);

        const Mesh& after = document->active_chunk()->model();
        ASSERT_EQ(after.faces, before.faces) << scene.name;
        ASSERT_EQ(after.vertices.size(), before.vertices.size()) << scene.name;
        double max_shift = 0.0;
        std::size_t moved = 0;
        for (std::size_t i = 0; i < before.vertices.size(); ++i) {
            const double d = (after.vertices[i] - before.vertices[i]).norm();
            max_shift = std::max(max_shift, d);
            moved += d > 0.0 ? 1U : 0U;
        }
        std::cout << "[dtu] " << scene.name << " vertices=" << before.vertices.size()
                  << " moved=" << moved << " max_shift=" << max_shift << '\n';
        EXPECT_GT(moved, std::size_t{0}) << scene.name;
        // The shifts are bounded by the search range, so the surface can only
        // have moved a few mean edge lengths; here we require finite positions.
        EXPECT_TRUE(std::isfinite(max_shift)) << scene.name;
    }
}

}  // namespace alphashape
