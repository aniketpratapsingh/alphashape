// test_multi_page.cpp -- multi-page texture atlases: chart-to-page assignment,
// per-page packing, the single-page compatibility guarantees, persistence of
// the per-face page table and UDIM naming.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "common/algorithm/texture/page_layout.hpp"
#include "common/io/sidecars.hpp"
#include "model/mesh/atlas_pack.hpp"
#include "model/mesh/mesh.hpp"
#include "model/mesh/uv_charts.hpp"

namespace alphashape {
namespace {

using Vec2 = Eigen::Vector2d;

struct ChartedMesh {
    Mesh mesh;
    std::vector<Chart> charts;
};

/// `count` axis-aligned rectangles of side `side` (a little varied by index),
/// each its own two-face chart.
ChartedMesh make_squares(int count, double side) {
    ChartedMesh out;
    for (int i = 0; i < count; ++i) {
        const double w = side * (1.0 + 0.05 * static_cast<double>(i % 5));
        const double h = side;
        const double x = 3.0 * side * static_cast<double>(i);
        const int base = static_cast<int>(out.mesh.vertices.size());
        out.mesh.vertices.emplace_back(x, 0.0, 0.0);
        out.mesh.vertices.emplace_back(x + w, 0.0, 0.0);
        out.mesh.vertices.emplace_back(x + w, h, 0.0);
        out.mesh.vertices.emplace_back(x, h, 0.0);
        out.mesh.faces.emplace_back(base, base + 1, base + 2);
        out.mesh.faces.emplace_back(base, base + 2, base + 3);
        Chart chart;
        chart.faces = {2 * i, 2 * i + 1};
        chart.corner_uv = {Vec2(0.0, 0.0), Vec2(w, 0.0), Vec2(w, h),
                           Vec2(0.0, 0.0), Vec2(w, h),   Vec2(0.0, h)};
        out.charts.push_back(std::move(chart));
    }
    return out;
}

PackOptions small_pages() {
    PackOptions options;
    options.texture_size = 256;
    options.padding_px = 4;
    return options;
}

TEST(MultiPage, MultiPageAssignment) {
    ChartedMesh scene = make_squares(30, 1.0);
    const PackResult result =
        texturing::pack_atlas_pages(scene.mesh, scene.charts, small_pages(), 3);
    EXPECT_GT(result.texels_per_unit, 0.0);

    const Mesh& mesh = scene.mesh;
    ASSERT_EQ(mesh.uv_page.size(), mesh.faces.size());
    ASSERT_EQ(mesh.uv_faces.size(), mesh.faces.size());
    EXPECT_EQ(texturing::mesh_page_count(mesh), 3);

    // Every chart lives wholly on one page, and every page is used.
    std::vector<int> used(3, 0);
    for (const Chart& chart : scene.charts) {
        const std::int32_t page = mesh.uv_page[static_cast<std::size_t>(chart.faces[0])];
        for (const int f : chart.faces) {
            EXPECT_EQ(mesh.uv_page[static_cast<std::size_t>(f)], page);
        }
        ASSERT_GE(page, 0);
        ASSERT_LT(page, 3);
        ++used[static_cast<std::size_t>(page)];
    }
    for (const int count : used) {
        EXPECT_GT(count, 0);
    }
    // Balanced by area: with near-equal charts the page populations are close.
    EXPECT_LE(*std::max_element(used.begin(), used.end()) -
                  *std::min_element(used.begin(), used.end()),
              2);

    // Coordinates are page-local: inside [0,1], valid pool indices, and the
    // charts of one page never overlap (rectangles here, so bbox test).
    struct Box {
        double x0, y0, x1, y1;
        int page;
    };
    std::vector<Box> boxes;
    for (const Chart& chart : scene.charts) {
        Box box{1e9, 1e9, -1e9, -1e9, mesh.uv_page[static_cast<std::size_t>(chart.faces[0])]};
        for (const int f : chart.faces) {
            const Eigen::Vector3i& tri = mesh.uv_faces[static_cast<std::size_t>(f)];
            for (int c = 0; c < 3; ++c) {
                ASSERT_GE(tri[c], 0);
                ASSERT_LT(tri[c], static_cast<int>(mesh.uvs.size()));
                const Eigen::Vector2f& uv = mesh.uvs[static_cast<std::size_t>(tri[c])];
                EXPECT_GE(uv.x(), 0.0F);
                EXPECT_LE(uv.x(), 1.0F);
                EXPECT_GE(uv.y(), 0.0F);
                EXPECT_LE(uv.y(), 1.0F);
                box.x0 = std::min(box.x0, static_cast<double>(uv.x()));
                box.x1 = std::max(box.x1, static_cast<double>(uv.x()));
                box.y0 = std::min(box.y0, static_cast<double>(uv.y()));
                box.y1 = std::max(box.y1, static_cast<double>(uv.y()));
            }
        }
        boxes.push_back(box);
    }
    for (std::size_t a = 0; a < boxes.size(); ++a) {
        for (std::size_t b = a + 1; b < boxes.size(); ++b) {
            if (boxes[a].page != boxes[b].page) continue;
            const bool apart = boxes[a].x1 <= boxes[b].x0 || boxes[b].x1 <= boxes[a].x0 ||
                               boxes[a].y1 <= boxes[b].y0 || boxes[b].y1 <= boxes[a].y0;
            EXPECT_TRUE(apart) << "charts " << a << " and " << b << " overlap";
        }
    }
}

TEST(MultiPage, PageUtilisation) {
    ChartedMesh scene = make_squares(40, 1.0);
    const PackResult result =
        texturing::pack_atlas_pages(scene.mesh, scene.charts, small_pages(), 4);
    EXPECT_GT(result.fill_ratio, 0.2);
    EXPECT_LE(result.fill_ratio, 1.0);
    EXPECT_EQ(texturing::mesh_page_count(scene.mesh), 4);
}

TEST(MultiPage, MorePagesThanChartsUsesOnlyWhatIsNeeded) {
    ChartedMesh scene = make_squares(2, 1.0);
    texturing::pack_atlas_pages(scene.mesh, scene.charts, small_pages(), 16);
    EXPECT_EQ(texturing::mesh_page_count(scene.mesh), 2);
}

TEST(MultiPage, SinglePageBackwardsCompatible) {
    ChartedMesh a = make_squares(12, 1.0);
    ChartedMesh b = make_squares(12, 1.0);
    pack_atlas(a.mesh, a.charts, small_pages());
    texturing::pack_atlas_pages(b.mesh, b.charts, small_pages(), 1);
    EXPECT_TRUE(b.mesh.uv_page.empty());
    EXPECT_TRUE(a.mesh == b.mesh);
    // No page table is stored for a single page, so the stored bytes carry no
    // page block.
    EXPECT_EQ(docxml::sidecar::encode_mesh(a.mesh), docxml::sidecar::encode_mesh(b.mesh));
}

TEST(MultiPage, PageTableRoundTripsThroughTheSidecar) {
    ChartedMesh scene = make_squares(10, 1.0);
    texturing::pack_atlas_pages(scene.mesh, scene.charts, small_pages(), 3);
    ASSERT_FALSE(scene.mesh.uv_page.empty());
    const Mesh back =
        docxml::sidecar::decode_mesh(docxml::sidecar::encode_mesh(scene.mesh));
    EXPECT_EQ(back.uv_page, scene.mesh.uv_page);
    EXPECT_TRUE(back == scene.mesh);
}

TEST(MultiPage, RejectsBadPageCounts) {
    ChartedMesh scene = make_squares(3, 1.0);
    EXPECT_THROW(texturing::pack_atlas_pages(scene.mesh, scene.charts, small_pages(), 0),
                 Error);
    EXPECT_THROW(texturing::pack_atlas_pages(scene.mesh, scene.charts, small_pages(), 101),
                 Error);
}

TEST(MultiPage, AssignmentIsDeterministic) {
    const ChartedMesh scene = make_squares(25, 1.0);
    const texturing::PageLayout one = texturing::assign_pages(scene.charts, 4, 50);
    const texturing::PageLayout two = texturing::assign_pages(scene.charts, 4, 50);
    EXPECT_EQ(one.face_page, two.face_page);
    EXPECT_EQ(one.chart_page, two.chart_page);
    EXPECT_EQ(one.page_count, 4);
}

TEST(MultiPage, UdimNaming) {
    EXPECT_EQ(texturing::udim_tile(0), 1001);
    EXPECT_EQ(texturing::udim_tile(9), 1010);
    EXPECT_EQ(texturing::udim_tile(10), 1011);
    EXPECT_EQ(texturing::udim_tile(15), 1016);
    EXPECT_EQ(texturing::udim_name("model", 2, "png"), "model.1003.png");
}

}  // namespace
}  // namespace alphashape
