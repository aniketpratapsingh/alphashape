// test_texture_io.cpp -- ResizeTexture, ExportTexture / ImportTexture (including
// UDIM naming and multi-page OBJ export) and the UV statistics.

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "common/algorithm/texture/export_texture.hpp"
#include "common/algorithm/texture/page_layout.hpp"
#include "common/algorithm/texture/resize.hpp"
#include "common/algorithm/texture/uv_stats.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "image/image.hpp"
#include "model/mesh/atlas_pack.hpp"
#include "model/mesh/mesh.hpp"
#include "model/mesh/uv_charts.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;
using Vec2 = Eigen::Vector2d;

class TextureIoTest : public ::testing::Test {
protected:
    void SetUp() override {
        dir_ = (fs::temp_directory_path() /
                ("alphashape_texio_" + std::to_string(platform::process_id()) + "_" +
                 std::to_string(counter_++)))
                   .string();
        std::error_code ec;
        fs::remove_all(dir_, ec);
        fs::create_directories(dir_, ec);
        ASSERT_FALSE(ec) << ec.message();
    }
    void TearDown() override {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }
    std::string path(const std::string& name) const { return (fs::path(dir_) / name).string(); }

    static int counter_;
    std::string dir_;
};
int TextureIoTest::counter_ = 0;

std::string read_text(const std::string& file) {
    std::ifstream in(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

/// Smooth RGB gradient, seeded by `phase` so pages differ.
Image gradient(int w, int h, int phase) {
    Image image(w, h, 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            image.at(x, y, 0) = static_cast<std::uint8_t>((x * 200 / w + phase) % 256);
            image.at(x, y, 1) = static_cast<std::uint8_t>((y * 200 / h + 2 * phase) % 256);
            image.at(x, y, 2) = static_cast<std::uint8_t>(60 + (x + y) * 100 / (w + h));
        }
    }
    return image;
}

/// A document whose model has `pages` pages: two squares per page.
Document paged_document(int pages, Chunk** out = nullptr) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    Mesh& mesh = chunk.model();
    for (int p = 0; p < pages; ++p) {
        const int base = static_cast<int>(mesh.vertices.size());
        const double x = static_cast<double>(p) * 3.0;
        mesh.vertices.emplace_back(x, 0.0, 0.0);
        mesh.vertices.emplace_back(x + 1.0, 0.0, 0.0);
        mesh.vertices.emplace_back(x + 1.0, 1.0, 0.0);
        mesh.vertices.emplace_back(x, 1.0, 0.0);
        mesh.faces.emplace_back(base, base + 1, base + 2);
        mesh.faces.emplace_back(base, base + 2, base + 3);
        const int uv = static_cast<int>(mesh.uvs.size());
        mesh.uvs.emplace_back(0.1F, 0.1F);
        mesh.uvs.emplace_back(0.9F, 0.1F);
        mesh.uvs.emplace_back(0.9F, 0.9F);
        mesh.uvs.emplace_back(0.1F, 0.9F);
        mesh.uv_faces.emplace_back(uv, uv + 1, uv + 2);
        mesh.uv_faces.emplace_back(uv, uv + 2, uv + 3);
        if (pages > 1) {
            mesh.uv_page.push_back(p);
            mesh.uv_page.push_back(p);
        }
        chunk.model_textures().push_back(gradient(64, 48, 30 * p));
    }
    if (out != nullptr) {
        *out = &chunk;
    }
    return document;
}

void run(Document& document, const std::string& task, Params& params) {
    run_task(builtin_registry(), document, task, params);
}

}  // namespace

// -- Resize ---------------------------------------------------------------------

TEST(Resize, DownscalePrefilters) {
    // A 1-pixel checker reduced 4x must average out, not alias.
    Image checker(256, 256, 1);
    for (int y = 0; y < 256; ++y) {
        for (int x = 0; x < 256; ++x) {
            checker.at(x, y) = ((x + y) % 2 == 0) ? 0 : 255;
        }
    }
    const Image small = texturing::resize_lanczos(checker, 64, 64);
    ASSERT_EQ(small.width(), 64);
    double deviation = 0.0;
    for (int y = 0; y < 64; ++y) {
        for (int x = 0; x < 64; ++x) {
            deviation += std::fabs(static_cast<double>(small.at(x, y)) - 128.0);
        }
    }
    EXPECT_LE(deviation / (64.0 * 64.0), 2.0);
}

TEST(Resize, UpscaleSharp) {
    // A vertical step edge doubled in size stays an edge a couple of pixels wide.
    Image step(32, 8, 1);
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 32; ++x) {
            step.at(x, y) = x < 16 ? 0 : 255;
        }
    }
    const Image big = texturing::resize_lanczos(step, 64, 16);
    ASSERT_EQ(big.width(), 64);
    ASSERT_EQ(big.height(), 16);
    EXPECT_LE(big.at(20, 8), 8);
    EXPECT_GE(big.at(44, 8), 247);
    int transition = 0;
    for (int x = 0; x < 64; ++x) {
        const int v = big.at(x, 8);
        if (v > 16 && v < 239) {
            ++transition;
        }
    }
    EXPECT_LE(transition, 3);
}

TEST(Resize, RejectsBadArguments) {
    EXPECT_THROW(texturing::resize_lanczos(Image(), 4, 4), ValueError);
    EXPECT_THROW(texturing::resize_lanczos(Image(4, 4, 1), 0, 4), ValueError);
}

TEST_F(TextureIoTest, ResizeTextureTaskPerPage) {
    Chunk* chunk = nullptr;
    Document document = paged_document(2, &chunk);
    Params params = make_params(builtin_registry().require("ResizeTexture"));
    params.set("width", ParamValue{std::int64_t{32}});
    params.set("height", ParamValue{std::int64_t{0}});
    params.set("page", ParamValue{std::int64_t{1}});
    run(document, "ResizeTexture", params);
    EXPECT_EQ(chunk->model_textures()[0].width(), 64);
    EXPECT_EQ(chunk->model_textures()[1].width(), 32);
    EXPECT_EQ(chunk->model_textures()[1].height(), 48);

    Params all = make_params(builtin_registry().require("ResizeTexture"));
    all.set("width", ParamValue{std::int64_t{16}});
    all.set("height", ParamValue{std::int64_t{16}});
    run(document, "ResizeTexture", all);
    EXPECT_EQ(chunk->model_textures()[0].height(), 16);
    EXPECT_EQ(chunk->model_textures()[1].width(), 16);

    Params bad = make_params(builtin_registry().require("ResizeTexture"));
    bad.set("width", ParamValue{std::int64_t{8}});
    bad.set("page", ParamValue{std::int64_t{5}});
    EXPECT_THROW(run(document, "ResizeTexture", bad), ValueError);
}

// -- Export / import ----------------------------------------------------------------

TEST(TextureExportNames, SingleAndUdim) {
    using texturing::texture_export_paths;
    auto single = texture_export_paths("out/tex.png", OutputFormat::Png, -1, 1, false);
    ASSERT_EQ(single.size(), 1U);
    EXPECT_EQ(single[0].second, "out/tex.png");

    auto bare = texture_export_paths("out/tex", OutputFormat::Jpeg, -1, 1, false);
    EXPECT_EQ(bare[0].second, "out/tex.jpg");

    auto udim = texture_export_paths("out/tex.png", OutputFormat::Png, -1, 3, true);
    ASSERT_EQ(udim.size(), 3U);
    EXPECT_EQ(udim[0].second, "out/tex.1001.png");
    EXPECT_EQ(udim[2].second, "out/tex.1003.png");

    auto numbered = texture_export_paths("out/tex.tif", OutputFormat::Tiff, -1, 2, false);
    EXPECT_EQ(numbered[1].second, "out/tex_1.tif");

    auto one = texture_export_paths("out/tex.png", OutputFormat::Png, 2, 3, true);
    ASSERT_EQ(one.size(), 1U);
    EXPECT_EQ(one[0].first, 2);
    EXPECT_EQ(one[0].second, "out/tex.1003.png");

    EXPECT_THROW(texture_export_paths("out/tex.png", OutputFormat::Png, 3, 3, false), ValueError);
}

TEST_F(TextureIoTest, ExportImportRoundTrip) {
    Chunk* chunk = nullptr;
    Document document = paged_document(2, &chunk);
    const std::vector<Image> original = chunk->model_textures();

    // Lossless formats come back exactly, in UDIM order.
    for (const char* format : {"png", "tif"}) {
        Params out = make_params(builtin_registry().require("ExportTexture"));
        out.set("path", ParamValue{path(std::string("rt.") + format)});
        out.set("format", ParamValue{std::string(format)});
        out.set("save_udim", ParamValue{true});
        run(document, "ExportTexture", out);
        ASSERT_TRUE(fs::exists(path(std::string("rt.1001.") + format)));
        ASSERT_TRUE(fs::exists(path(std::string("rt.1002.") + format)));

        chunk->model_textures()[0] = Image(8, 8, 3);
        chunk->model_textures()[1] = Image(8, 8, 3);
        Params in = make_params(builtin_registry().require("ImportTexture"));
        in.set("path", ParamValue{path(std::string("rt.*.") + format)});
        run(document, "ImportTexture", in);
        ASSERT_EQ(chunk->model_textures().size(), 2U);
        for (std::size_t p = 0; p < 2; ++p) {
            const Image& got = chunk->model_textures()[p];
            ASSERT_EQ(got.width(), original[p].width());
            ASSERT_EQ(got.height(), original[p].height());
            for (std::size_t i = 0; i < got.size_bytes(); ++i) {
                ASSERT_EQ(got.data()[i], original[p].data()[i]) << format << " page " << p;
            }
        }
    }

    // JPEG is lossy: PSNR >= 42 dB at high quality on a smooth page.
    Params out = make_params(builtin_registry().require("ExportTexture"));
    out.set("path", ParamValue{path("lossy.jpg")});
    out.set("page", ParamValue{std::int64_t{0}});
    out.set("quality", ParamValue{std::int64_t{100}});
    run(document, "ExportTexture", out);
    Params in = make_params(builtin_registry().require("ImportTexture"));
    in.set("path", ParamValue{path("lossy.jpg")});
    in.set("page", ParamValue{std::int64_t{0}});
    run(document, "ImportTexture", in);
    const Image& jpg = chunk->model_textures()[0];
    ASSERT_EQ(jpg.size_bytes(), original[0].size_bytes());
    double sq = 0.0;
    for (std::size_t i = 0; i < jpg.size_bytes(); ++i) {
        const double d = static_cast<double>(jpg.data()[i]) - static_cast<double>(original[0].data()[i]);
        sq += d * d;
    }
    const double mse = sq / static_cast<double>(jpg.size_bytes());
    const double psnr = mse <= 0.0 ? 99.0 : 10.0 * std::log10(255.0 * 255.0 / mse);
    EXPECT_GE(psnr, 42.0);
}

TEST_F(TextureIoTest, ExportRejectsExrAndNoTexture) {
    Chunk* chunk = nullptr;
    Document document = paged_document(1, &chunk);
    Params exr = make_params(builtin_registry().require("ExportTexture"));
    exr.set("path", ParamValue{path("a.exr")});
    EXPECT_THROW(run(document, "ExportTexture", exr), ValueError);

    chunk->model_textures().clear();
    Params png = make_params(builtin_registry().require("ExportTexture"));
    png.set("path", ParamValue{path("a.png")});
    EXPECT_THROW(run(document, "ExportTexture", png), Error);
}

TEST_F(TextureIoTest, ImportValidatesAgainstLayout) {
    Chunk* chunk = nullptr;
    Document document = paged_document(2, &chunk);
    Params out = make_params(builtin_registry().require("ExportTexture"));
    out.set("path", ParamValue{path("v.png")});
    out.set("page", ParamValue{std::int64_t{0}});
    run(document, "ExportTexture", out);

    // One file for a two-page model with page -1 is refused.
    Params in = make_params(builtin_registry().require("ImportTexture"));
    in.set("path", ParamValue{path("v.png")});
    EXPECT_THROW(run(document, "ImportTexture", in), ValueError);
    // A page past the model's count is refused.
    in.set("page", ParamValue{std::int64_t{4}});
    EXPECT_THROW(run(document, "ImportTexture", in), ValueError);
    // No match.
    Params none = make_params(builtin_registry().require("ImportTexture"));
    none.set("path", ParamValue{path("missing_*.png")});
    EXPECT_THROW(run(document, "ImportTexture", none), ValueError);
}

TEST_F(TextureIoTest, ExportModelObjMultiPageWritesUdimFiles) {
    Document document = paged_document(2);
    Params params = make_params(builtin_registry().require("ExportModel"));
    params.set("path", ParamValue{path("model.obj")});
    params.set("format", ParamValue{std::string("obj")});
    run(document, "ExportModel", params);
    EXPECT_TRUE(fs::exists(path("model.1001.png")));
    EXPECT_TRUE(fs::exists(path("model.1002.png")));
    const std::string mtl = read_text(path("model.mtl"));
    EXPECT_NE(mtl.find("map_Kd model.1001.png"), std::string::npos);
    EXPECT_NE(mtl.find("map_Kd model.1002.png"), std::string::npos);
    const std::string obj = read_text(path("model.obj"));
    EXPECT_NE(obj.find("usemtl alphashape_model_0"), std::string::npos);
    EXPECT_NE(obj.find("usemtl alphashape_model_1"), std::string::npos);
}

TEST_F(TextureIoTest, ExportModelObjSinglePageUnchanged) {
    Document document = paged_document(1);
    Params params = make_params(builtin_registry().require("ExportModel"));
    params.set("path", ParamValue{path("model.obj")});
    params.set("format", ParamValue{std::string("obj")});
    run(document, "ExportModel", params);
    EXPECT_TRUE(fs::exists(path("model.png")));
    EXPECT_FALSE(fs::exists(path("model.1001.png")));
    const std::string mtl = read_text(path("model.mtl"));
    EXPECT_NE(mtl.find("newmtl alphashape_model\n"), std::string::npos);
    EXPECT_NE(mtl.find("map_Kd model.png\n"), std::string::npos);
    EXPECT_NE(read_text(path("model.obj")).find("usemtl alphashape_model\n"), std::string::npos);
}

// -- UV statistics -----------------------------------------------------------------

TEST(UvStats, FillRatioMatchesPacker) {
    Mesh mesh;
    std::vector<Chart> charts;
    for (int i = 0; i < 6; ++i) {
        const double w = 1.0 + 0.1 * static_cast<double>(i);
        const double x = 3.0 * static_cast<double>(i);
        const int base = static_cast<int>(mesh.vertices.size());
        mesh.vertices.emplace_back(x, 0.0, 0.0);
        mesh.vertices.emplace_back(x + w, 0.0, 0.0);
        mesh.vertices.emplace_back(x + w, 1.0, 0.0);
        mesh.vertices.emplace_back(x, 1.0, 0.0);
        mesh.faces.emplace_back(base, base + 1, base + 2);
        mesh.faces.emplace_back(base, base + 2, base + 3);
        Chart chart;
        chart.faces = {2 * i, 2 * i + 1};
        chart.corner_uv = {Vec2(0.0, 0.0), Vec2(w, 0.0), Vec2(w, 1.0),
                           Vec2(0.0, 0.0), Vec2(w, 1.0), Vec2(0.0, 1.0)};
        charts.push_back(std::move(chart));
    }
    PackOptions options;
    options.texture_size = 256;
    options.padding_px = 4;
    const PackResult packed = pack_atlas(mesh, charts, options);

    const texturing::UvStats stats = texturing::compute_uv_stats(mesh, 256);
    ASSERT_EQ(stats.pages.size(), 1U);
    EXPECT_NEAR(stats.pages[0].fill_ratio, packed.fill_ratio, 0.02);
    EXPECT_FALSE(stats.pages[0].has_overlap);
    EXPECT_EQ(stats.degenerate_faces, 0U);
    EXPECT_GT(stats.pages[0].density_min, 0.0);
    EXPECT_LE(stats.pages[0].density_min, stats.pages[0].density_median);
    EXPECT_LE(stats.pages[0].density_median, stats.pages[0].density_max);
    // One uniform scale: every face has the same density.
    EXPECT_NEAR(stats.pages[0].density_min, stats.pages[0].density_max,
                0.01 * stats.pages[0].density_max);
}

TEST(UvStats, DetectsOverlapAndDegenerate) {
    Mesh mesh;
    mesh.vertices = {Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(1, 0, 0), Eigen::Vector3d(0, 1, 0),
                     Eigen::Vector3d(1, 1, 0)};
    mesh.faces = {Eigen::Vector3i(0, 1, 2), Eigen::Vector3i(1, 3, 2), Eigen::Vector3i(0, 1, 2)};
    mesh.uvs = {Eigen::Vector2f(0.1F, 0.1F), Eigen::Vector2f(0.6F, 0.1F), Eigen::Vector2f(0.1F, 0.6F),
                Eigen::Vector2f(0.3F, 0.3F)};
    // Face 0 and face 2 share one UV triangle (overlap); face 1 is collapsed.
    mesh.uv_faces = {Eigen::Vector3i(0, 1, 2), Eigen::Vector3i(3, 3, 3), Eigen::Vector3i(0, 1, 2)};
    const texturing::UvStats stats = texturing::compute_uv_stats(mesh, 128);
    ASSERT_EQ(stats.pages.size(), 1U);
    EXPECT_TRUE(stats.pages[0].has_overlap);
    EXPECT_GT(stats.pages[0].overlap_ratio, 0.9);
    EXPECT_EQ(stats.degenerate_faces, 1U);

    // Adjacent faces of one chart do not count as overlap.
    Mesh adjacent;
    adjacent.vertices = mesh.vertices;
    adjacent.faces = {Eigen::Vector3i(0, 1, 2), Eigen::Vector3i(1, 3, 2)};
    adjacent.uvs = {Eigen::Vector2f(0.1F, 0.1F), Eigen::Vector2f(0.6F, 0.1F),
                    Eigen::Vector2f(0.1F, 0.6F), Eigen::Vector2f(0.6F, 0.6F)};
    adjacent.uv_faces = {Eigen::Vector3i(0, 1, 2), Eigen::Vector3i(1, 3, 2)};
    EXPECT_FALSE(texturing::compute_uv_stats(adjacent, 128).pages[0].has_overlap);
}

TEST(UvStats, PerPageStats) {
    Mesh mesh;
    mesh.vertices = {Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(1, 0, 0), Eigen::Vector3d(0, 1, 0)};
    mesh.faces = {Eigen::Vector3i(0, 1, 2), Eigen::Vector3i(0, 1, 2)};
    mesh.uvs = {Eigen::Vector2f(0.0F, 0.0F), Eigen::Vector2f(1.0F, 0.0F), Eigen::Vector2f(0.0F, 1.0F)};
    mesh.uv_faces = {Eigen::Vector3i(0, 1, 2), Eigen::Vector3i(0, 1, 2)};
    mesh.uv_page = {0, 1};
    const texturing::UvStats stats = texturing::compute_uv_stats(mesh, 100);
    ASSERT_EQ(stats.pages.size(), 2U);
    EXPECT_NEAR(stats.pages[0].fill_ratio, 0.5, 1e-9);
    EXPECT_NEAR(stats.pages[1].fill_ratio, 0.5, 1e-9);
    EXPECT_FALSE(stats.pages[0].has_overlap);
    EXPECT_NEAR(stats.pages[1].density_median, 100.0, 1e-6);
}

}  // namespace alphashape
