// test_delighting.cpp -- RemoveLighting: shading separation, shadow matting, the
// strength-zero identity and persistence of the corrected pages.
//
// Every scene is synthetic: a surface whose world normals are known, lit by a
// known low-order field, optionally with a hard shadow across flat albedo.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "common/algorithm/texture/delighting.hpp"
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

bool same_pixels(const Image& a, const Image& b) {
    return a.width() == b.width() && a.height() == b.height() && a.channels() == b.channels() &&
           std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}

double luminance(const Image& image, int x, int y) {
    return (static_cast<double>(image.at(x, y, 0)) + static_cast<double>(image.at(x, y, 1)) +
            static_cast<double>(image.at(x, y, 2))) / 3.0;
}

double correlation(const std::vector<double>& a, const std::vector<double>& b) {
    const double n = static_cast<double>(a.size());
    double ma = 0.0;
    double mb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        ma += a[i];
        mb += b[i];
    }
    ma /= n;
    mb /= n;
    double sab = 0.0;
    double saa = 0.0;
    double sbb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sab += (a[i] - ma) * (b[i] - mb);
        saa += (a[i] - ma) * (a[i] - ma);
        sbb += (b[i] - mb) * (b[i] - mb);
    }
    if (saa < 1e-12 || sbb < 1e-12) {
        return 0.0;
    }
    return sab / std::sqrt(saa * sbb);
}

/// A lit curved patch: world normals vary smoothly over the page, the light is a
/// first-order field (a constant plus a directional term), and the albedo is a
/// fine two-level checker in three colours.
struct LambertScene {
    int size = 128;
    Image normals;
    Image texture;
    std::vector<std::uint8_t> covered;
    std::vector<double> shading;                       ///< ground-truth illumination per texel
    std::vector<std::array<double, 3>> albedo;         ///< ground-truth albedo per texel

    LambertScene() {
        normals = Image(size, size, 3);
        texture = Image(size, size, 3);
        covered.assign(static_cast<std::size_t>(size) * static_cast<std::size_t>(size), 1);
        const Eigen::Vector3d light = Eigen::Vector3d(0.5, 0.4, 0.77).normalized();
        const double base[3] = {190.0, 150.0, 110.0};
        for (int y = 0; y < size; ++y) {
            for (int x = 0; x < size; ++x) {
                const double u = (static_cast<double>(x) + 0.5) / static_cast<double>(size);
                const double v = (static_cast<double>(y) + 0.5) / static_cast<double>(size);
                const Eigen::Vector3d raw(0.7 * std::cos(2.0 * kPi * 0.8 * u),
                                          0.7 * std::sin(2.0 * kPi * 0.8 * v), 1.0);
                const std::array<std::uint8_t, 3> q = texturing::quantise_normal(raw.normalized());
                for (int c = 0; c < 3; ++c) {
                    normals.at(x, y, c) = q[static_cast<std::size_t>(c)];
                }
                const Eigen::Vector3d n = texturing::dequantise_normal(q.data());
                const double shade = 0.55 + 0.35 * n.dot(light);
                shading.push_back(shade);
                const double checker = (((x / 4) + (y / 4)) % 2 == 0) ? 1.05 : 0.95;
                std::array<double, 3> a{};
                for (int c = 0; c < 3; ++c) {
                    a[static_cast<std::size_t>(c)] = base[c] * checker;
                    texture.at(x, y, c) = static_cast<std::uint8_t>(
                        std::lround(a[static_cast<std::size_t>(c)] * shade));
                }
                albedo.push_back(a);
            }
        }
    }
};

/// A flat, constant-normal page with fine albedo detail and a hard shadow
/// rectangle (soft over two texels). `truth` receives the shadow-free page.
Image flat_shadow_page(int size, Image& truth, Image& normals, std::vector<std::uint8_t>& covered,
                       double shadow_factor) {
    Image page(size, size, 3);
    truth = Image(size, size, 3);
    normals = Image(size, size, 3);
    covered.assign(static_cast<std::size_t>(size) * static_cast<std::size_t>(size), 1);
    const std::array<std::uint8_t, 3> up = texturing::quantise_normal(Eigen::Vector3d(0.0, 0.0, 1.0));
    const double base[3] = {170.0, 140.0, 110.0};
    const int x0 = size * 5 / 16;
    const int x1 = size * 13 / 16;
    const int y0 = size * 4 / 16;
    const int y1 = size * 11 / 16;
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            const double inside = std::min({static_cast<double>(x - x0) + 0.5, static_cast<double>(x1 - x) - 0.5,
                                            static_cast<double>(y - y0) + 0.5, static_cast<double>(y1 - y) - 0.5});
            const double t = std::min(1.0, std::max(0.0, inside / 2.0 + 0.5));
            const double factor = 1.0 - (1.0 - shadow_factor) * t;
            const double detail = static_cast<double>((x * 7 + y * 13) % 5 - 2);
            for (int c = 0; c < 3; ++c) {
                const double albedo = base[c] + detail;
                truth.at(x, y, c) = static_cast<std::uint8_t>(std::lround(albedo));
                page.at(x, y, c) = static_cast<std::uint8_t>(std::lround(albedo * factor));
                normals.at(x, y, c) = up[static_cast<std::size_t>(c)];
            }
        }
    }
    return page;
}

/// A unit quad with uv covering the whole page, and `page` as its texture.
Document quad_document(const Image& page) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    Mesh& mesh = chunk.model();
    mesh.vertices.emplace_back(0.0, 0.0, 0.0);
    mesh.vertices.emplace_back(1.0, 0.0, 0.0);
    mesh.vertices.emplace_back(1.0, 1.0, 0.0);
    mesh.vertices.emplace_back(0.0, 1.0, 0.0);
    mesh.faces.emplace_back(0, 1, 2);
    mesh.faces.emplace_back(0, 2, 3);
    mesh.uvs.emplace_back(0.0F, 0.0F);
    mesh.uvs.emplace_back(1.0F, 0.0F);
    mesh.uvs.emplace_back(1.0F, 1.0F);
    mesh.uvs.emplace_back(0.0F, 1.0F);
    mesh.uv_faces.emplace_back(0, 1, 2);
    mesh.uv_faces.emplace_back(0, 2, 3);
    chunk.model_textures().push_back(page);
    return document;
}

void run(Document& document, const std::string& task, Params& params) {
    run_task(builtin_registry(), document, task, params);
}

}  // namespace

TEST(Texture, RemoveLightingSeparatesAlbedo) {
    const LambertScene scene;
    texturing::DelightOptions options;
    options.strength = 1.0;
    const Image out = texturing::remove_lighting_page(scene.texture, scene.normals, scene.covered, options);
    ASSERT_EQ(out.width(), scene.size);

    std::vector<double> truth_shading;
    std::vector<double> before;
    std::vector<double> after;
    double mean_shading = 0.0;
    for (double s : scene.shading) {
        mean_shading += s;
    }
    mean_shading /= static_cast<double>(scene.shading.size());
    double worst = 0.0;
    double sum_error = 0.0;
    std::size_t count = 0;
    for (int y = 0; y < scene.size; ++y) {
        for (int x = 0; x < scene.size; ++x) {
            const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(scene.size) +
                                  static_cast<std::size_t>(x);
            truth_shading.push_back(scene.shading[i]);
            before.push_back(luminance(scene.texture, x, y));
            after.push_back(luminance(out, x, y));
            for (int c = 0; c < 3; ++c) {
                // The output albedo is the true albedo at the mean illumination.
                const double expected = scene.albedo[i][static_cast<std::size_t>(c)] * mean_shading;
                const double error = std::fabs(static_cast<double>(out.at(x, y, c)) - expected);
                worst = std::max(worst, error);
                sum_error += error;
                ++count;
            }
        }
    }
    const double residual_before = correlation(before, truth_shading);
    const double residual_after = std::fabs(correlation(after, truth_shading));
    EXPECT_GE(residual_before, 0.6);
    EXPECT_LE(residual_after, 0.15) << "shading residual after delighting";
    EXPECT_LE(worst, 5.0) << "worst albedo error in grey levels";
    EXPECT_LE(sum_error / static_cast<double>(count), 2.5);
}

TEST(Texture, RemoveLightingStrengthZero) {
    const LambertScene scene;
    texturing::DelightOptions options;
    options.strength = 0.0;
    EXPECT_TRUE(same_pixels(
        texturing::remove_lighting_page(scene.texture, scene.normals, scene.covered, options), scene.texture));

    // The task leaves every page byte-identical, and a half-strength run lands
    // between the input and the full correction.
    Image truth;
    Image normals;
    std::vector<std::uint8_t> covered;
    const Image page = flat_shadow_page(96, truth, normals, covered, 0.4);
    Document document = quad_document(page);
    Params zero = make_params(builtin_registry().require("RemoveLighting"));
    zero.set("strength", ParamValue{0.0});
    run(document, "RemoveLighting", zero);
    ASSERT_EQ(document.active_chunk()->model_textures().size(), 1U);
    EXPECT_TRUE(same_pixels(document.active_chunk()->model_textures()[0], page));

    Params half = make_params(builtin_registry().require("RemoveLighting"));
    half.set("strength", ParamValue{0.5});
    run(document, "RemoveLighting", half);
    const Image& mid = document.active_chunk()->model_textures()[0];
    const int px = 96 / 2;
    const int py = 96 * 7 / 16;  // inside the shadow
    const double input = luminance(page, px, py);
    const double target = luminance(truth, px, py);
    const double result = luminance(mid, px, py);
    EXPECT_GT(result, input + 0.25 * (target - input));
    EXPECT_LT(result, target - 0.25 * (target - input));

    Params bad = make_params(builtin_registry().require("RemoveLighting"));
    bad.set("strength", ParamValue{1.5});
    EXPECT_THROW(run(document, "RemoveLighting", bad), ValueError);
}

TEST(Texture, RemoveLightingShadowInpaint) {
    Image truth;
    Image normals;
    std::vector<std::uint8_t> covered;
    const Image page = flat_shadow_page(128, truth, normals, covered, 0.45);
    texturing::DelightOptions options;
    options.strength = 1.0;
    const Image out = texturing::remove_lighting_page(page, normals, covered, options);
    double worst = 0.0;
    double worst_input = 0.0;
    for (int y = 0; y < 128; ++y) {
        for (int x = 0; x < 128; ++x) {
            for (int c = 0; c < 3; ++c) {
                worst = std::max(worst, std::fabs(static_cast<double>(out.at(x, y, c)) -
                                                  static_cast<double>(truth.at(x, y, c))));
                worst_input = std::max(worst_input, std::fabs(static_cast<double>(page.at(x, y, c)) -
                                                              static_cast<double>(truth.at(x, y, c))));
            }
        }
    }
    EXPECT_GT(worst_input, 60.0);  // the shadow really is there to begin with
    EXPECT_LE(worst, 6.0) << "albedo deviation after shadow matting";
}

TEST(Texture, RemoveLightingKeepsPaintedPatch) {
    // A patch of another colour is albedo, not shadow, and must survive.
    Image truth;
    Image normals;
    std::vector<std::uint8_t> covered;
    Image page = flat_shadow_page(96, truth, normals, covered, 1.0);
    for (int y = 30; y < 60; ++y) {
        for (int x = 30; x < 60; ++x) {
            page.at(x, y, 0) = 20;
            page.at(x, y, 1) = 60;
            page.at(x, y, 2) = 110;
        }
    }
    texturing::DelightOptions options;
    options.strength = 1.0;
    const Image out = texturing::remove_lighting_page(page, normals, covered, options);
    EXPECT_EQ(out.at(45, 45, 0), 20);
    EXPECT_EQ(out.at(45, 45, 1), 60);
    EXPECT_EQ(out.at(45, 45, 2), 110);
}

TEST(Texture, RemoveLightingPersistsPage) {
    Image truth;
    Image normals;
    std::vector<std::uint8_t> covered;
    const Image page = flat_shadow_page(96, truth, normals, covered, 0.4);
    Document document = quad_document(page);
    Params params = make_params(builtin_registry().require("RemoveLighting"));
    params.set("strength", ParamValue{1.0});
    run(document, "RemoveLighting", params);

    const Image& fixed = document.active_chunk()->model_textures()[0];
    ASSERT_EQ(fixed.width(), 96);
    EXPECT_FALSE(same_pixels(fixed, page));
    // The shadow interior is lifted close to the lit albedo.
    const int px = 96 / 2;
    const int py = 96 * 7 / 16;
    EXPECT_LE(std::fabs(luminance(fixed, px, py) - luminance(truth, px, py)), 6.0);

    const Chunk before = *document.active_chunk();
    TempDir dir("alphashape_delight_roundtrip");
    const std::string project = dir.file("proj.psx");
    document.set_path(project);
    ProjectIO::save(document, project);
    auto reloaded = ProjectIO::load(project);
    ASSERT_NE(reloaded->active_chunk(), nullptr);
    EXPECT_TRUE(*reloaded->active_chunk() == before);
    ASSERT_EQ(reloaded->active_chunk()->model_textures().size(), 1U);
    EXPECT_TRUE(same_pixels(reloaded->active_chunk()->model_textures()[0], fixed));
}

TEST(Texture, RemoveLightingNeedsATexture) {
    Image truth;
    Image normals;
    std::vector<std::uint8_t> covered;
    const Image page = flat_shadow_page(32, truth, normals, covered, 0.5);
    Document document = quad_document(page);
    document.active_chunk()->model_textures().clear();
    Params params = make_params(builtin_registry().require("RemoveLighting"));
    EXPECT_THROW(run(document, "RemoveLighting", params), ValueError);
}

}  // namespace alphashape
