// test_texture_types.cpp -- normal, occlusion and displacement maps.
//
// Every scene here is built in code and needs no photographs: the maps come from
// the geometry and the UV layout alone.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "base/algorithm/bvh.hpp"
#include "base/utils/error.hpp"
#include "common/algorithm/texture/page_layout.hpp"
#include "common/algorithm/texture/texture_types.hpp"
#include "common/core/document.hpp"
#include "common/io/project_io.hpp"
#include "common/tasks/registry.hpp"
#include "dense_fixture.hpp"
#include "image/image.hpp"
#include "model/mesh/mesh.hpp"

namespace alphashape {
namespace {

using dense_fixture::TempDir;

constexpr double kPi = 3.14159265358979323846;

/// A grid over [-1, 1]^2 whose height is `height(x, y)`; uv = ((x + 1) / 2, (y + 1) / 2).
template <typename F>
Mesh make_height_grid(int n, F height) {
    Mesh mesh;
    for (int j = 0; j <= n; ++j) {
        for (int i = 0; i <= n; ++i) {
            const double x = -1.0 + 2.0 * static_cast<double>(i) / static_cast<double>(n);
            const double y = -1.0 + 2.0 * static_cast<double>(j) / static_cast<double>(n);
            mesh.vertices.emplace_back(x, y, height(x, y));
            mesh.uvs.emplace_back(static_cast<float>((x + 1.0) * 0.5),
                                  static_cast<float>((y + 1.0) * 0.5));
        }
    }
    const auto at = [&](int i, int j) { return j * (n + 1) + i; };
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            mesh.faces.emplace_back(at(i, j), at(i + 1, j), at(i, j + 1));
            mesh.uv_faces.emplace_back(at(i, j), at(i + 1, j), at(i, j + 1));
            mesh.faces.emplace_back(at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
            mesh.uv_faces.emplace_back(at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
        }
    }
    return mesh;
}

/// Torus with outward-facing triangles; uv = (u / 2pi, v / 2pi) on an unwrapped
/// pool, so the seam duplicates texture coordinates but not positions.
Mesh make_torus(int nu, int nv, double major, double minor) {
    Mesh mesh;
    for (int j = 0; j < nv; ++j) {
        for (int i = 0; i < nu; ++i) {
            const double u = 2.0 * kPi * static_cast<double>(i) / static_cast<double>(nu);
            const double v = 2.0 * kPi * static_cast<double>(j) / static_cast<double>(nv);
            const double ring = major + minor * std::cos(v);
            mesh.vertices.emplace_back(ring * std::cos(u), ring * std::sin(u), minor * std::sin(v));
        }
    }
    for (int j = 0; j <= nv; ++j) {
        for (int i = 0; i <= nu; ++i) {
            mesh.uvs.emplace_back(static_cast<float>(i) / static_cast<float>(nu),
                                  static_cast<float>(j) / static_cast<float>(nv));
        }
    }
    const auto vert = [&](int i, int j) { return (j % nv) * nu + (i % nu); };
    const auto uvi = [&](int i, int j) { return j * (nu + 1) + i; };
    for (int j = 0; j < nv; ++j) {
        for (int i = 0; i < nu; ++i) {
            mesh.faces.emplace_back(vert(i, j), vert(i + 1, j), vert(i, j + 1));
            mesh.uv_faces.emplace_back(uvi(i, j), uvi(i + 1, j), uvi(i, j + 1));
            mesh.faces.emplace_back(vert(i + 1, j), vert(i + 1, j + 1), vert(i, j + 1));
            mesh.uv_faces.emplace_back(uvi(i + 1, j), uvi(i + 1, j + 1), uvi(i, j + 1));
        }
    }
    return mesh;
}

double pyramid_height(double x, double y) {
    return 0.4 * (1.0 - std::max(std::abs(x), std::abs(y)));
}

TEST(Texture, NormalMapEncodeDecode) {
    const std::vector<Eigen::Vector3d> normals = {
        {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}, {0.0, -1.0, 0.0},
        Eigen::Vector3d(1.0, 2.0, 3.0).normalized(), Eigen::Vector3d(-0.3, 0.8, -0.5).normalized()};
    for (const Eigen::Vector3d& n : normals) {
        const Eigen::Vector3d e = texturing::encode_normal(n);
        EXPECT_GE(e.minCoeff(), 0.0);
        EXPECT_LE(e.maxCoeff(), 1.0);
        EXPECT_LT((texturing::decode_normal(e) - n).norm(), 1e-3);
        // 8-bit storage keeps the direction to within the quantisation step.
        const auto q = texturing::quantise_normal(n);
        EXPECT_LT((texturing::dequantise_normal(q.data()) - n).norm(), 1.5e-2);
    }
    EXPECT_EQ(texturing::quantise_normal(Eigen::Vector3d(0.0, 0.0, 1.0))[2], 255);
}

TEST(Texture, NormalMapOfAFlatChartIsUp) {
    const Mesh mesh = make_height_grid(4, [](double, double) { return 0.0; });
    texturing::MapOptions options;
    options.size = 32;
    const Image page = texturing::bake_normal_page(mesh, 0, options);
    ASSERT_EQ(page.channels(), 3);
    for (int y = 0; y < 32; y += 5) {
        for (int x = 0; x < 32; x += 5) {
            const std::uint8_t rgb[3] = {page.at(x, y, 0), page.at(x, y, 1), page.at(x, y, 2)};
            EXPECT_LT((texturing::dequantise_normal(rgb) - Eigen::Vector3d(0.0, 0.0, 1.0)).norm(),
                      0.02);
        }
    }
}

TEST(Texture, OcclusionOfTorus) {
    const Mesh torus = make_torus(48, 24, 1.2, 1.0);
    const TriangleBvh bvh(torus.vertices, torus.faces);
    texturing::MapOptions options;
    options.size = 128;
    options.dilation_px = 2;
    options.occlusion_rays = 64;
    options.occlusion_radius = 4.0;
    const Image page = texturing::bake_occlusion_page(torus, bvh, 0, options);
    ASSERT_EQ(page.channels(), 1);
    const auto mean_rows = [&](int row0, int row1) {
        double sum = 0.0;
        int count = 0;
        for (int y = row0; y <= row1; ++y) {
            for (int x = 10; x <= 20; ++x) {
                sum += static_cast<double>(page.at(x, y, 0));
                ++count;
            }
        }
        return sum / static_cast<double>(count);
    };
    const double outer = mean_rows(0, 1);    // v near 0: outer equator
    const double inner = mean_rows(63, 64);  // v near pi: the hole side
    EXPECT_GT(outer, 200.0);
    EXPECT_LE(inner * 2.0, outer);
}

TEST(Texture, DisplacementMatchesHeight) {
    const double h = 0.4;
    const Mesh mesh = make_height_grid(16, pyramid_height);
    const texturing::DisplacementField field = texturing::displacement_field(mesh);
    EXPECT_GT(field.hi, field.lo);
    texturing::MapOptions options;
    options.size = 64;
    const Image page = texturing::bake_displacement_page(mesh, field, 0, options);
    ASSERT_EQ(page.channels(), 1);
    // Mean of 1 - max(|x|, |y|) over the square is 1/3, and the chart's plane is
    // horizontal by symmetry, so the stored height is z - h / 3.
    double worst = 0.0;
    for (int y = 6; y < 58; y += 7) {
        for (int x = 6; x < 58; x += 7) {
            const double px = (static_cast<double>(x) + 0.5) / 64.0 * 2.0 - 1.0;
            const double py = (static_cast<double>(y) + 0.5) / 64.0 * 2.0 - 1.0;
            const double expected = pyramid_height(px, py) - h / 3.0;
            const double stored = texturing::decode_displacement(page.at(x, y, 0), field.lo, field.hi);
            worst = std::max(worst, std::abs(stored - expected));
        }
    }
    EXPECT_LT(worst, 0.03);
    // The apex texel is the highest.
    EXPECT_GT(page.at(32, 32, 0), page.at(4, 4, 0));
}

TEST(Texture, Types) {
    EXPECT_EQ(texturing::to_string(texturing::parse_texture_type("occlusion")), "occlusion");
    EXPECT_THROW(texturing::parse_texture_type("specular"), ValueError);

    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    chunk.model() = make_height_grid(12, pyramid_height);
    chunk.model().uvs.clear();
    chunk.model().uv_faces.clear();

    const auto run = [&](const std::string& name, Params& params) {
        run_task(builtin_registry(), document, name, params, Progress{});
    };
    Params uv = make_params(builtin_registry().require("BuildUV"));
    uv.set("page_count", ParamValue{std::int64_t{2}});
    uv.set("texture_size", ParamValue{std::int64_t{256}});
    run("BuildUV", uv);
    const int pages = texturing::mesh_page_count(chunk.model());
    ASSERT_GE(pages, 1);

    for (const std::string kind : {"normal", "occlusion", "displacement"}) {
        Params tex = make_params(builtin_registry().require("BuildTexture"));
        tex.set("texture_type", ParamValue{kind});
        tex.set("texture_size", ParamValue{std::int64_t{256}});
        tex.set("occlusion_rays", ParamValue{std::int64_t{8}});
        run("BuildTexture", tex);
    }
    // No colour page was produced; three map kinds, one image per layout page.
    EXPECT_TRUE(chunk.model_textures().empty());
    ASSERT_EQ(chunk.model_texture_maps().size(), 3U);
    const int channels[3] = {3, 1, 1};
    const std::string kinds[3] = {"normal", "occlusion", "displacement"};
    for (std::size_t k = 0; k < 3; ++k) {
        const TextureMap& map = chunk.model_texture_maps()[k];
        EXPECT_EQ(map.kind, kinds[k]);
        ASSERT_EQ(map.pages.size(), static_cast<std::size_t>(pages));
        for (const Image& page : map.pages) {
            EXPECT_EQ(page.width(), 256);
            EXPECT_EQ(page.channels(), channels[k]);
        }
    }
    EXPECT_GT(chunk.model_texture_maps()[2].range_hi, chunk.model_texture_maps()[2].range_lo);

    // Rebaking one kind replaces it rather than adding a fourth entry.
    Params again = make_params(builtin_registry().require("BuildTexture"));
    again.set("texture_type", ParamValue{std::string("normal")});
    again.set("texture_size", ParamValue{std::int64_t{512}});
    run("BuildTexture", again);
    ASSERT_EQ(chunk.model_texture_maps().size(), 3U);
    EXPECT_EQ(chunk.model_texture_maps()[0].pages[0].width(), 512);

    // The maps survive a project save and load.
    const Chunk before = *document.active_chunk();
    TempDir dir("alphashape_texture_types_roundtrip");
    const std::string project = dir.file("proj.psx");
    document.set_path(project);
    ProjectIO::save(document, project);
    auto reloaded = ProjectIO::load(project);
    ASSERT_NE(reloaded->active_chunk(), nullptr);
    EXPECT_TRUE(*reloaded->active_chunk() == before);
    EXPECT_EQ(reloaded->active_chunk()->model_texture_maps().size(), 3U);

    // A new UV layout makes the maps stale, so BuildUV drops them.
    Params uv2 = make_params(builtin_registry().require("BuildUV"));
    uv2.set("texture_size", ParamValue{std::int64_t{256}});
    run("BuildUV", uv2);
    EXPECT_TRUE(chunk.model_texture_maps().empty());
}

}  // namespace
}  // namespace alphashape
