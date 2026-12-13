// test_tiled_bake.cpp -- the out-of-core texture baker.
//
// A box with an analytic colour field is photographed by six synthetic cameras
// (the photographs are rendered analytically, so even a page of 8192 x 8192 over
// a 20k-face mesh needs no ray casting against the mesh). The tiled baker's page
// is compared texel by texel with the single-pass page; the task-level tests go
// through BuildTexture and ExportTexture on the truth-pose sequence fixture.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "base/io/scratch_dir.hpp"
#include "base/platform/memory.hpp"
#include "base/utils/error.hpp"
#include "base/utils/rss_sampler.hpp"
#include "common/algorithm/texture/bake.hpp"
#include "common/algorithm/texture/face_views.hpp"
#include "common/algorithm/texture/page_store.hpp"
#include "common/algorithm/texture/tiled_bake.hpp"
#include "common/core/document.hpp"
#include "common/core/memory_budget.hpp"
#include "common/tasks/registry.hpp"
#include "dense_fixture.hpp"
#include "image/image.hpp"
#include "image/io/image_io.hpp"
#include "model/camera/calibration.hpp"
#include "model/mesh/atlas_pack.hpp"
#include "model/mesh/mesh.hpp"
#include "model/mesh/uv_charts.hpp"

namespace alphashape::texturing {
namespace {

namespace fs = std::filesystem;

constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;

// -- the scene ------------------------------------------------------------------

/// Smooth analytic colour field, per channel in about [40, 216].
double field(const Eigen::Vector3d& X, int ch) {
    const double c = static_cast<double>(ch);
    double s = std::sin(1.7 * X.x() + 0.9 * c) * std::cos(1.3 * X.y() - 0.4 * c);
    s += 0.7 * std::sin(1.9 * X.z() + 1.3 + 0.6 * c);
    s += 0.5 * std::cos(1.1 * (X.x() + X.y() + X.z()) + 2.1 * c);
    return 127.5 + 40.0 * s;
}

std::uint8_t field_u8(const Eigen::Vector3d& X, int ch) {
    return static_cast<std::uint8_t>(std::lround(std::clamp(field(X, ch), 0.0, 255.0)));
}

/// A box of half-extent 1 centred on the origin, every side split into n x n
/// quads; vertices on the edges are shared between the sides that meet there.
Mesh make_box(int n) {
    Mesh m;
    std::map<std::array<std::int64_t, 3>, int> vid;
    const auto vertex = [&](const Eigen::Vector3d& p) {
        const auto q = [](double v) { return static_cast<std::int64_t>(std::llround(v * 1e6)); };
        const std::array<std::int64_t, 3> key{q(p.x()), q(p.y()), q(p.z())};
        const auto it = vid.find(key);
        if (it != vid.end()) {
            return it->second;
        }
        const int idx = static_cast<int>(m.vertices.size());
        m.vertices.push_back(p);
        vid.emplace(key, idx);
        return idx;
    };
    const struct Side {
        Eigen::Vector3d nrm;
        Eigen::Vector3d u;
        Eigen::Vector3d v;
    } sides[6] = {
        {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}},   {{-1, 0, 0}, {0, 0, 1}, {0, 1, 0}},
        {{0, 1, 0}, {0, 0, 1}, {1, 0, 0}},   {{0, -1, 0}, {1, 0, 0}, {0, 0, 1}},
        {{0, 0, 1}, {1, 0, 0}, {0, 1, 0}},   {{0, 0, -1}, {0, 1, 0}, {1, 0, 0}},
    };
    for (const auto& s : sides) {
        const Eigen::Vector3d base = s.nrm - s.u - s.v;
        const Eigen::Vector3d du = s.u * (2.0 / n);
        const Eigen::Vector3d dv = s.v * (2.0 / n);
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const Eigen::Vector3d p00 = base + du * i + dv * j;
                const int a = vertex(p00);
                const int b = vertex(p00 + du);
                const int c = vertex(p00 + du + dv);
                const int d = vertex(p00 + dv);
                m.faces.push_back(Eigen::Vector3i(a, b, c));
                m.faces.push_back(Eigen::Vector3i(a, c, d));
            }
        }
    }
    return m;
}

TexView look_at(const Eigen::Vector3d& eye, int camera_id, int width, int height, double f) {
    const Eigen::Vector3d fwd = (-eye).normalized();
    Eigen::Vector3d up_hint(0.0, 1.0, 0.0);
    if (std::abs(fwd.y()) > 0.9) {
        up_hint = Eigen::Vector3d(0.0, 0.0, 1.0);
    }
    const Eigen::Vector3d right = up_hint.cross(fwd).normalized();
    const Eigen::Vector3d down = fwd.cross(right).normalized();
    Eigen::Matrix3d R;
    R.row(0) = right.transpose();
    R.row(1) = down.transpose();
    R.row(2) = fwd.transpose();
    TexView v;
    v.camera_id = camera_id;
    v.calibration = Calibration::initial(CameraType::Frame, width, height, f);
    v.R = R;
    v.t = -R * eye;
    return v;
}

/// First hit of a ray with the box [-1, 1]^3 seen from outside.
bool ray_box(const Eigen::Vector3d& O, const Eigen::Vector3d& D, Eigen::Vector3d& X) {
    double t0 = 0.0;
    double t1 = std::numeric_limits<double>::infinity();
    for (int a = 0; a < 3; ++a) {
        if (std::abs(D[a]) < 1e-12) {
            if (std::abs(O[a]) > 1.0) {
                return false;
            }
            continue;
        }
        double ta = (-1.0 - O[a]) / D[a];
        double tb = (1.0 - O[a]) / D[a];
        if (ta > tb) {
            std::swap(ta, tb);
        }
        t0 = std::max(t0, ta);
        t1 = std::min(t1, tb);
    }
    if (t0 > t1) {
        return false;
    }
    X = O + D * t0;
    return true;
}

struct Scene {
    Mesh mesh;
    std::vector<Image> images;  // must outlive `views`
    std::vector<TexView> views;
    FaceViews fv;
    int texture_size = 0;
};

Scene build_scene(int texture_size, int subdivisions, int view_w, int view_h) {
    Scene s;
    s.texture_size = texture_size;
    s.mesh = make_box(subdivisions);
    const double focal = 0.9 * static_cast<double>(view_w);
    const Eigen::Vector3d dirs[6] = {
        {1, 1, 1}, {1, -1, 1}, {1, 1, -1}, {1, -1, -1}, {-1, 1, 1}, {-1, -1, -1},
    };
    s.images.reserve(6);
    for (int i = 0; i < 6; ++i) {
        s.images.emplace_back(view_w, view_h, 3);
        s.views.push_back(look_at(dirs[i].normalized() * 4.0, i, view_w, view_h, focal));
    }
    for (std::size_t i = 0; i < s.views.size(); ++i) {
        s.views[i].image = &s.images[i];
        const TexView& v = s.views[i];
        Image& img = s.images[i];
        const Eigen::Vector3d C = -v.R.transpose() * v.t;
        const Eigen::Matrix3d Rt = v.R.transpose();
        for (int y = 0; y < view_h; ++y) {
            for (int x = 0; x < view_w; ++x) {
                const Eigen::Vector3d dir_cam((x + 0.5 - view_w * 0.5) / focal,
                                              (y + 0.5 - view_h * 0.5) / focal, 1.0);
                Eigen::Vector3d X;
                const bool hit = ray_box(C, (Rt * dir_cam).normalized(), X);
                for (int c = 0; c < 3; ++c) {
                    img.at(x, y, c) = hit ? field_u8(X, c) : 0;
                }
            }
        }
    }
    const std::vector<Chart> charts = build_charts(s.mesh, ChartOptions{});
    PackOptions pack;
    pack.texture_size = texture_size;
    pack.padding_px = 4;
    pack_atlas(s.mesh, charts, pack);

    FaceViewOptions fo;
    fo.zbuffer_downscale = view_w > 400 ? 2 : 1;
    fo.smoothing_passes = 0;
    s.fv = select_face_views(s.mesh, s.views, fo);
    return s;
}

struct PageDiff {
    double exact = 0.0;    ///< fraction of texels equal in all channels
    double within1 = 0.0;  ///< fraction within one level in every channel
    int max_level = 0;
};

PageDiff compare_pages(const Image& a, const Image& b) {
    PageDiff d;
    EXPECT_EQ(a.width(), b.width());
    EXPECT_EQ(a.height(), b.height());
    EXPECT_EQ(a.channels(), b.channels());
    std::size_t exact = 0;
    std::size_t within = 0;
    const std::size_t texels =
        static_cast<std::size_t>(a.width()) * static_cast<std::size_t>(a.height());
    for (int y = 0; y < a.height(); ++y) {
        for (int x = 0; x < a.width(); ++x) {
            int worst = 0;
            for (int c = 0; c < a.channels(); ++c) {
                worst = std::max(worst, std::abs(static_cast<int>(a.at(x, y, c)) -
                                                 static_cast<int>(b.at(x, y, c))));
            }
            d.max_level = std::max(d.max_level, worst);
            exact += worst == 0 ? 1U : 0U;
            within += worst <= 1 ? 1U : 0U;
        }
    }
    d.exact = static_cast<double>(exact) / static_cast<double>(texels);
    d.within1 = static_cast<double>(within) / static_cast<double>(texels);
    return d;
}

/// Bake `scene` tile by tile and compose the page for comparison.
Image bake_tiled_image(const Scene& scene, const BakeOptions& options, int tile,
                       TiledBakeStats* stats = nullptr) {
    auto scratch = std::make_shared<ScratchDir>(fs::path{}, "tiled-bake-test");
    TiledBakeOptions tiled;
    tiled.bake_tile = tile;
    tiled.stats = stats;
    FaceViews fv = scene.fv;  // consumed by the baker
    const auto page = bake_texture_tiled(scene.mesh, scene.views, fv, scene.texture_size, options,
                                         tiled, scratch, "page0");
    EXPECT_TRUE(fv.best.empty());  // the table replaced it
    return page->compose();
}

// -- tests ----------------------------------------------------------------------

TEST(TiledBake, MatchesSinglePass) {
    const Scene scene = build_scene(2048, 10, 200, 150);
    BakeOptions options;  // mosaic, colour correction, hole fill, 4 px gutter
    const Image whole = bake_texture(scene.mesh, scene.views, scene.fv, scene.texture_size, options);

    TiledBakeStats stats;
    const Image tiled = bake_tiled_image(scene, options, 512, &stats);
    ASSERT_GE(stats.tiles, 4);
    const PageDiff d = compare_pages(whole, tiled);
    std::cout << "[tiled-bake] matches-single-pass tiles=" << stats.tiles << " halo=" << stats.halo
              << " retried=" << stats.retried_tiles << " exact=" << d.exact * 100.0
              << "% within1=" << d.within1 * 100.0 << "% max=" << d.max_level << std::endl;
    EXPECT_GE(d.within1, 0.99);
}

TEST(TiledBake, HalosCoverDilationSharpeningAndAveraging) {
    const Scene scene = build_scene(1024, 8, 200, 150);
    BakeOptions options;
    options.blending = BlendingMode::Average;
    options.dilation_px = 8;
    options.sharpening = 0.6F;
    options.anti_aliasing = true;
    const Image whole = bake_texture(scene.mesh, scene.views, scene.fv, scene.texture_size, options);
    TiledBakeStats stats;
    const Image tiled = bake_tiled_image(scene, options, 256, &stats);
    const PageDiff d = compare_pages(whole, tiled);
    std::cout << "[tiled-bake] halos tiles=" << stats.tiles << " halo=" << stats.halo
              << " exact=" << d.exact * 100.0 << "% within1=" << d.within1 * 100.0
              << "% max=" << d.max_level << std::endl;
    EXPECT_GE(d.within1, 0.99);
}

TEST(TiledBake, RefusesNaturalBlending) {
    const Scene scene = build_scene(256, 4, 120, 90);
    BakeOptions options;
    options.blending = BlendingMode::Natural;
    auto scratch = std::make_shared<ScratchDir>(fs::path{}, "tiled-bake-natural");
    FaceViews fv = scene.fv;
    TiledBakeOptions tiled;
    tiled.bake_tile = 64;
    EXPECT_THROW(bake_texture_tiled(scene.mesh, scene.views, fv, scene.texture_size, options, tiled,
                                    scratch, "page0"),
                 ValueError);
    tiled.bake_tile = 70;  // not a multiple of 16
    options.blending = BlendingMode::Mosaic;
    EXPECT_THROW(bake_texture_tiled(scene.mesh, scene.views, fv, scene.texture_size, options, tiled,
                                    scratch, "page1"),
                 ValueError);
}

TEST(TiledBake, TileFaceListsCoverAllFaces) {
    const Scene scene = build_scene(512, 6, 120, 90);
    const TileFaceLists lists = build_tile_face_lists(scene.mesh, 512, 128);
    ASSERT_EQ(lists.cols, 4);
    ASSERT_EQ(lists.rows, 4);
    std::vector<int> seen(scene.mesh.faces.size(), 0);
    for (const auto& list : lists.faces) {
        EXPECT_TRUE(std::is_sorted(list.begin(), list.end()));
        for (const std::int32_t f : list) {
            ++seen[static_cast<std::size_t>(f)];
        }
    }
    for (std::size_t f = 0; f < seen.size(); ++f) {
        EXPECT_GE(seen[f], 1) << "face " << f << " is in no tile";
    }

    // A face that sits inside one tile is listed there only; one that spans the
    // page is listed in every tile; a face off the page, or with a non-finite
    // uv, still lands in a tile.
    Mesh m;
    m.vertices = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
    m.faces = {{0, 1, 2}, {0, 1, 2}, {0, 1, 2}, {0, 1, 2}};
    m.uvs = {{0.05F, 0.05F}, {0.10F, 0.05F}, {0.05F, 0.10F},  // inside tile (0, 0)
             {0.0F, 0.0F},   {1.0F, 0.0F},   {0.0F, 1.0F},    // spans the page
             {-5.0F, -5.0F}, {-4.0F, -5.0F}, {-5.0F, -4.0F},  // off the page
             {std::numeric_limits<float>::quiet_NaN(), 0.0F}, {0.5F, 0.5F}, {0.6F, 0.6F}};
    m.uv_faces = {{0, 1, 2}, {3, 4, 5}, {6, 7, 8}, {9, 10, 11}};
    const TileFaceLists small = build_tile_face_lists(m, 512, 128);
    int in_tile00 = 0;
    for (std::size_t t = 0; t < small.faces.size(); ++t) {
        const auto& list = small.faces[t];
        const bool has0 = std::find(list.begin(), list.end(), 0) != list.end();
        const bool has1 = std::find(list.begin(), list.end(), 1) != list.end();
        const bool has2 = std::find(list.begin(), list.end(), 2) != list.end();
        const bool has3 = std::find(list.begin(), list.end(), 3) != list.end();
        EXPECT_EQ(has0, t == 0);
        EXPECT_TRUE(has1) << "the page-spanning face is missing from tile " << t;
        EXPECT_EQ(has2, t == 0);
        EXPECT_EQ(has3, t == 0);
        in_tile00 += has0 ? 1 : 0;
    }
    EXPECT_EQ(in_tile00, 1);
}

TEST(TiledBake, PageStoreRoundTrip) {
    auto scratch = std::make_shared<ScratchDir>(fs::path{}, "page-store-test");
    constexpr int kW = 100;
    constexpr int kH = 70;
    auto page = TexturePageStore::create(scratch, "rgb", kW, kH, 3, 32);
    ASSERT_EQ(page->tile_cols(), 4);
    ASSERT_EQ(page->tile_rows(), 3);
    EXPECT_EQ(page->tile_width(3), 4);   // 100 - 3 * 32
    EXPECT_EQ(page->tile_height(2), 6);  // 70 - 2 * 32

    const auto value = [](int x, int y, int c) {
        return static_cast<std::uint8_t>((x * 7 + y * 13 + c * 59) % 251);
    };
    for (int ty = 0; ty < page->tile_rows(); ++ty) {
        for (int tx = 0; tx < page->tile_cols(); ++tx) {
            const int w = page->tile_width(tx);
            const int h = page->tile_height(ty);
            std::vector<std::uint8_t> data(static_cast<std::size_t>(w) *
                                           static_cast<std::size_t>(h) * 3);
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    for (int c = 0; c < 3; ++c) {
                        data[(static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                              static_cast<std::size_t>(x)) * 3 + static_cast<std::size_t>(c)] =
                            value(tx * 32 + x, ty * 32 + y, c);
                    }
                }
            }
            page->write_tile(tx, ty, data.data());
        }
    }
    page->flush();

    // A tile read back is what was written.
    const std::vector<std::uint8_t> corner = page->tile(3, 2);
    ASSERT_EQ(corner.size(), 4U * 6U * 3U);
    EXPECT_EQ(corner[0], value(96, 64, 0));
    EXPECT_EQ(corner[corner.size() - 1], value(99, 69, 2));

    // A window across tile borders.
    std::vector<std::uint8_t> window(20U * 10U * 3U);
    page->read_window(25, 28, 20, 10, window.data());
    for (int y = 0; y < 10; ++y) {
        for (int x = 0; x < 20; ++x) {
            for (int c = 0; c < 3; ++c) {
                ASSERT_EQ(window[(static_cast<std::size_t>(y) * 20U + static_cast<std::size_t>(x)) * 3U +
                                 static_cast<std::size_t>(c)],
                          value(25 + x, 28 + y, c));
            }
        }
    }
    EXPECT_THROW(page->read_window(90, 60, 20, 20, window.data()), ValueError);

    // Composing the whole page, then reopening the store from its root.
    const Image composed = page->compose();
    ASSERT_EQ(composed.width(), kW);
    ASSERT_EQ(composed.height(), kH);
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            for (int c = 0; c < 3; ++c) {
                ASSERT_EQ(composed.at(x, y, c), value(x, y, c));
            }
        }
    }
    const auto reopened = TexturePageStore::open(page->root(), scratch);
    EXPECT_EQ(reopened->width(), kW);
    EXPECT_EQ(reopened->tile(1, 1), page->tile(1, 1));

    // A one-channel page composes to a one-channel image; four channels do not.
    auto grey = TexturePageStore::create(scratch, "grey", 16, 16, 1, 16);
    const std::vector<std::uint8_t> flat(16U * 16U, 77);
    grey->write_tile(0, 0, flat.data());
    EXPECT_EQ(grey->compose().channels(), 1);
    auto rgba = TexturePageStore::create(scratch, "rgba", 16, 16, 4, 16);
    EXPECT_THROW(rgba->compose(), ValueError);
}

// -- task level -------------------------------------------------------------------

using dense_fixture::aligned_document;
using dense_fixture::parse_truth_images;
using dense_fixture::seq_files;
using dense_fixture::set_truth_calibration;
using dense_fixture::set_truth_poses;
using dense_fixture::TempDir;

Mesh make_ground_grid(int cells) {
    Mesh mesh;
    const double size = 12.0;
    for (int j = 0; j <= cells; ++j) {
        for (int i = 0; i <= cells; ++i) {
            mesh.vertices.emplace_back(-size * 0.5 + size * i / cells, -size + size * j / cells,
                                       0.0);
        }
    }
    const auto at = [&](int i, int j) { return j * (cells + 1) + i; };
    for (int j = 0; j < cells; ++j) {
        for (int i = 0; i < cells; ++i) {
            mesh.faces.emplace_back(at(i, j), at(i + 1, j), at(i, j + 1));
            mesh.faces.emplace_back(at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
        }
    }
    return mesh;
}

/// A document with truth-pose cameras and a UV-mapped ground grid, ready for
/// BuildTexture.
Document textured_ground_document(int texture_size) {
    const std::vector<dense_fixture::TruthImage> truth = parse_truth_images("seq_truth.json");
    Document document = aligned_document(seq_files(4));
    set_truth_poses(document, truth);
    set_truth_calibration(document, 480, 360, 500.0);
    document.active_chunk()->model() = make_ground_grid(6);
    Params uv = make_params(builtin_registry().require("BuildUV"));
    uv.set("texture_size", ParamValue{static_cast<std::int64_t>(texture_size)});
    run_task(builtin_registry(), document, "BuildUV", uv);
    return document;
}

void bake_with(Document& document, int texture_size, const std::string& out_of_core,
               std::int64_t bake_tile) {
    Params params = make_params(builtin_registry().require("BuildTexture"));
    params.set("texture_size", ParamValue{static_cast<std::int64_t>(texture_size)});
    params.set("out_of_core", ParamValue{out_of_core});
    params.set("bake_tile", ParamValue{bake_tile});
    run_task(builtin_registry(), document, "BuildTexture", params);
}

TEST(TiledBake, AutoKeepsSmallInMemory) {
    Document document = textured_ground_document(256);
    Chunk& chunk = *document.active_chunk();

    bake_with(document, 256, "off", 64);
    ASSERT_NE(chunk.active_model_slot(), nullptr);
    EXPECT_FALSE(chunk.active_model_slot()->has_store_pages());
    const Image off = chunk.model_textures().at(0);

    // A 256 x 256 page is far below a quarter of any budget: auto stays in memory
    // and the page is byte-identical to the explicit "off" run.
    bake_with(document, 256, "auto", 64);
    EXPECT_FALSE(chunk.active_model_slot()->has_store_pages());
    const Image automatic = chunk.model_textures().at(0);
    ASSERT_EQ(automatic.size_bytes(), off.size_bytes());
    EXPECT_EQ(std::memcmp(automatic.data(), off.data(), off.size_bytes()), 0);

    // "on" holds the page on disk and still describes it as one page.
    bake_with(document, 256, "on", 64);
    ASSERT_NE(chunk.active_model_slot(), nullptr);
    EXPECT_TRUE(chunk.active_model_slot()->has_store_pages());
    EXPECT_EQ(chunk.model_texture_page_count(), 1U);
    const PageDiff d = compare_pages(off, chunk.active_model_slot()->texture_page(0));
    std::cout << "[tiled-bake] task on-vs-off exact=" << d.exact * 100.0
              << "% within1=" << d.within1 * 100.0 << "% max=" << d.max_level << std::endl;
    EXPECT_GE(d.within1, 0.99);

    // model_textures() composes the page for a reader of the vector.
    const Image materialised = chunk.model_textures().at(0);
    EXPECT_FALSE(chunk.active_model_slot()->has_store_pages());
    EXPECT_EQ(materialised.width(), 256);
}

TEST(TiledBake, ExportComposesFromTiles) {
    Document document = textured_ground_document(256);
    Chunk& chunk = *document.active_chunk();
    bake_with(document, 256, "off", 64);
    const Image single_pass = chunk.model_textures().at(0);

    bake_with(document, 256, "on", 64);
    ASSERT_TRUE(chunk.active_model_slot()->has_store_pages());
    TempDir dir("alphashape_tiled_bake_export");
    const std::string png = dir.file("page.png");
    Params export_params = make_params(builtin_registry().require("ExportTexture"));
    export_params.set("path", ParamValue{png});
    run_task(builtin_registry(), document, "ExportTexture", export_params);
    // Exporting one page composes it for the write only: the model keeps its store.
    EXPECT_TRUE(chunk.active_model_slot()->has_store_pages());

    const Image exported = read_image(png);
    const PageDiff d = compare_pages(single_pass, exported);
    std::cout << "[tiled-bake] export exact=" << d.exact * 100.0 << "% within1="
              << d.within1 * 100.0 << "% max=" << d.max_level << std::endl;
    EXPECT_GE(d.within1, 0.99);
}

// -- heavy: an 8192 x 8192 page over a 21k-face mesh in a 1 GiB budget -----------------

TEST(TiledBake, MemoryBounded) {
    const auto scene_start = std::chrono::steady_clock::now();
    const Scene scene = build_scene(8192, 42, 640, 480);
    ASSERT_GE(scene.mesh.faces.size(), 20000U);
    const double scene_seconds = std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - scene_start).count();
    std::cout << "[tiled-bake] scene faces=" << scene.mesh.faces.size() << " seconds="
              << scene_seconds << std::endl;

    constexpr std::uint64_t kBudget = 1024 * kMiB;
    core::MemoryBudget budget(kBudget, "tiled-bake-1g");
    auto scratch = std::make_shared<ScratchDir>(fs::path{}, "tiled-bake-8k");
    BakeOptions options;  // the defaults: mosaic, colour correction, hole fill, 4 px gutter

    // One sampler per phase, so each phase's peak is its own.
    std::unique_ptr<base::RssSampler> sampler;
    std::string current_phase;
    std::vector<std::pair<std::string, std::uint64_t>> phase_peaks;
    std::uint64_t baseline = 0;
    const auto close_phase = [&]() {
        if (sampler) {
            sampler->stop();
            const std::uint64_t peak = sampler->peak();
            phase_peaks.emplace_back(current_phase, peak > baseline ? peak - baseline : 0);
            sampler.reset();
        }
    };

    TiledBakeOptions tiled;
    tiled.bake_tile = 1024;
    tiled.budget = &budget;
    TiledBakeStats stats;
    tiled.stats = &stats;
    tiled.on_phase = [&](const std::string& phase) {
        close_phase();
        current_phase = phase;
        sampler = std::make_unique<base::RssSampler>(std::chrono::milliseconds(10), 65536);
    };

    FaceViews fv = scene.fv;
    baseline = platform::current_resident_set_bytes();
    const auto started = std::chrono::steady_clock::now();
    const auto page = bake_texture_tiled(scene.mesh, scene.views, fv, scene.texture_size, options,
                                         tiled, scratch, "page0");
    close_phase();
    const double seconds = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - started).count();

    std::uint64_t growth = 0;
    for (const auto& [phase, peak] : phase_peaks) {
        growth = std::max(growth, peak);
        std::cout << "[tiled-bake] phase=" << phase << " rss_growth_mib=" << peak / kMiB
                  << std::endl;
    }
    std::cout << "[tiled-bake] page=8192 faces=" << scene.mesh.faces.size()
              << " tiles=" << stats.tiles << " halo=" << stats.halo
              << " retried=" << stats.retried_tiles << " seconds=" << seconds
              << " table_seconds=" << stats.table_seconds << " bake_seconds=" << stats.bake_seconds
              << " peak_window_mib=" << stats.peak_window_bytes / kMiB
              << " rss_growth_mib=" << growth / kMiB << " face_table_mib="
              << scratch->bytes_written() / kMiB << std::endl;

    // First try, with at least 20 % headroom under the 1 GiB budget.
    EXPECT_LE(growth, kBudget - kBudget / 5);
    EXPECT_EQ(budget.in_use(), 0U);
    ASSERT_EQ(page->width(), 8192);
    // The page was written: a tile in the middle of the chart area has colour.
    std::size_t lit = 0;
    for (int ty = 0; ty < page->tile_rows(); ++ty) {
        for (int tx = 0; tx < page->tile_cols(); ++tx) {
            const std::vector<std::uint8_t> data = page->tile(tx, ty);
            for (const std::uint8_t b : data) {
                lit += b != 0 ? 1U : 0U;
            }
        }
        if (lit > 0) {
            break;
        }
    }
    EXPECT_GT(lit, 0U);

    // The 2048 page: tiled against in-memory, same scene both ways.
    const Scene small = build_scene(2048, 10, 200, 150);
    const auto t0 = std::chrono::steady_clock::now();
    const Image whole = bake_texture(small.mesh, small.views, small.fv, small.texture_size, options);
    const auto t1 = std::chrono::steady_clock::now();
    const Image tiled_small = bake_tiled_image(small, options, 1024);
    const auto t2 = std::chrono::steady_clock::now();
    const PageDiff d = compare_pages(whole, tiled_small);
    std::cout << "[tiled-bake] page=2048 in_memory_seconds="
              << std::chrono::duration<double>(t1 - t0).count() << " tiled_seconds="
              << std::chrono::duration<double>(t2 - t1).count() << " within1=" << d.within1 * 100.0
              << "%" << std::endl;
    EXPECT_GE(d.within1, 0.99);
}

}  // namespace
}  // namespace alphashape::texturing
