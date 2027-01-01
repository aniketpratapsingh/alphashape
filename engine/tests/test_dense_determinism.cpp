// test_dense_determinism.cpp -- BuildDepthMaps + BuildPointCloud give the same
// bytes at any thread count and on a repeat.
//
// One aligned scene (the seq_N fixtures) is built into depth maps and a fused
// cloud several times in the same process: on 1 thread, on 2, on the machine's
// full thread count, on the full count again, and on 1 thread once more. Every
// depth, normal and confidence value of every map, and every coordinate, normal,
// colour and confidence of the cloud, must equal the first run's bit for bit.
// The order of the points counts: the exported file's bytes follow from it.
//
// Same machine, same binary: results may differ in the last bits between CPU
// models, so nothing here compares against a stored value.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "dense_fixture.hpp"

namespace alphashape {
namespace {

using dense_fixture::aligned_document;
using dense_fixture::seq_files;

template <class T>
bool same_bytes(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

struct Snapshot {
    std::vector<DepthMap> maps;
    PointCloud cloud;
};

Snapshot build_dense(Document& document, int threads) {
#ifdef _OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
#else
    (void)threads;
#endif
    Params depth = make_params(builtin_registry().require("BuildDepthMaps"));
    depth.set("downscale", ParamValue{static_cast<std::int64_t>(4)});
    depth.set("filter_mode", ParamValue{std::string("mild")});
    // A rebuild, never a reuse: the search must run again on this thread count.
    depth.set("reuse_depth", ParamValue{false});
    run_task(builtin_registry(), document, "BuildDepthMaps", depth);
    Params cloud = make_params(builtin_registry().require("BuildPointCloud"));
    run_task(builtin_registry(), document, "BuildPointCloud", cloud);
    Snapshot out;
    out.maps = document.active_chunk()->depth_maps();
    out.cloud = document.active_chunk()->point_cloud();
    return out;
}

TEST(DenseDeterminism, DepthMapsAndCloudAreBitIdenticalAcrossThreadCountsAndRepeats) {
    // Aligned once: only the dense stages are under test here.
    Document document = aligned_document(seq_files(4));

    int full = 4;
#ifdef _OPENMP
    const int saved_threads = omp_get_max_threads();
    full = std::max(4, saved_threads);
#endif
    const std::vector<int> schedule = {1, 2, full, full, 1};

    const Snapshot reference = build_dense(document, schedule.front());
    ASSERT_FALSE(reference.maps.empty());
    ASSERT_FALSE(reference.cloud.points.empty());

    for (std::size_t run = 1; run < schedule.size(); ++run) {
        SCOPED_TRACE("run " + std::to_string(run) + " on " + std::to_string(schedule[run]) +
                     " thread(s)");
        const Snapshot again = build_dense(document, schedule[run]);

        ASSERT_EQ(again.maps.size(), reference.maps.size());
        for (std::size_t m = 0; m < reference.maps.size(); ++m) {
            EXPECT_EQ(again.maps[m].camera_id, reference.maps[m].camera_id);
            EXPECT_TRUE(same_bytes(again.maps[m].depths, reference.maps[m].depths))
                << "depths of map " << m;
            EXPECT_TRUE(same_bytes(again.maps[m].normals, reference.maps[m].normals))
                << "normals of map " << m;
            EXPECT_TRUE(same_bytes(again.maps[m].confidence, reference.maps[m].confidence))
                << "confidence of map " << m;
        }
        ASSERT_EQ(again.cloud.points.size(), reference.cloud.points.size());
        EXPECT_TRUE(same_bytes(again.cloud.points, reference.cloud.points)) << "points";
        EXPECT_TRUE(same_bytes(again.cloud.normals, reference.cloud.normals)) << "normals";
        EXPECT_TRUE(same_bytes(again.cloud.colours, reference.cloud.colours)) << "colours";
        EXPECT_TRUE(same_bytes(again.cloud.confidence, reference.cloud.confidence))
            << "confidence";
    }
#ifdef _OPENMP
    omp_set_num_threads(saved_threads);
#endif
}

}  // namespace
}  // namespace alphashape
