// test_import_model.cpp -- ImportModel: the OBJ and PLY readers, texture transfer and the task.
//
// What these tests pin:
//   * export -> import round trips: OBJ and binary PLY give back the vertices and
//     faces (within 1e-9), colours, confidence and texture coordinates;
//   * the OBJ subset: negative indices, polygons, v//vn corners, and a clear
//     rejection of free-form geometry;
//   * texture transfer onto the same layout reproduces the source within one
//     grey level, and the task installs the result through undoable commands
//     (replace keeps the asset id, add draws a fresh id from the chunk);
//   * a missing file is a ProjectIOError;
//   * a million-face OBJ is read as a stream (time and RSS bounds are gated behind
//     perf_asserts_enabled).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include "base/platform/memory.hpp"
#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "common/algorithm/mesh/transfer.hpp"
#include "common/commands/command.hpp"
#include "common/commands/model_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "image/image.hpp"
#include "image/io/image_io.hpp"
#include "model/mesh/mesh.hpp"
#include "model/mesh/obj.hpp"
#include "model/mesh/obj_reader.hpp"
#include "model/mesh/ply.hpp"
#include "model/mesh/ply_reader.hpp"
#include "perf_gate.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

class ImportModel : public ::testing::Test {
protected:
    void SetUp() override {
        dir_ = (fs::temp_directory_path() /
                ("alphashape_import_" + std::to_string(platform::process_id()) + "_" +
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

    void write_text(const std::string& name, const std::string& text) const {
        std::ofstream out(path(name), std::ios::binary);
        out << text;
    }

    static int counter_;
    std::string dir_;
};
int ImportModel::counter_ = 0;

/// An n x n grid of quads (two triangles each) over the unit square with a gentle
/// relief, a per-vertex UV layout that covers [0,1]^2, colours and confidence.
Mesh make_grid(int n, bool with_uv) {
    Mesh mesh;
    const int stride = n + 1;
    for (int j = 0; j <= n; ++j) {
        for (int i = 0; i <= n; ++i) {
            const double x = static_cast<double>(i) / n;
            const double y = static_cast<double>(j) / n;
            mesh.vertices.emplace_back(x * 1.1 + 1e-7 * i, y * 0.9 - 3.3e-6 * j,
                                       0.1 * std::sin(7.0 * x) * std::cos(5.0 * y));
            mesh.colours.push_back(static_cast<std::uint8_t>((i * 7 + j) % 256));
            mesh.colours.push_back(static_cast<std::uint8_t>((i + j * 5) % 256));
            mesh.colours.push_back(static_cast<std::uint8_t>((i * 3 + j * 11) % 256));
            mesh.confidence.push_back(static_cast<float>(i + j) * 0.25F);
            if (with_uv) {
                mesh.uvs.emplace_back(static_cast<float>(x), static_cast<float>(y));
            }
        }
    }
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const int a = j * stride + i;
            const int b = a + 1;
            const int c = a + stride;
            const int d = c + 1;
            mesh.faces.emplace_back(a, b, d);
            mesh.faces.emplace_back(a, d, c);
        }
    }
    if (with_uv) {
        mesh.uv_faces = mesh.faces;
    }
    return mesh;
}

/// A smooth RGB gradient: slope 2 per pixel, so a quarter-texel box filter and
/// edge clamping move a value by well under one grey level.
Image make_gradient(int size) {
    Image image(size, size, 3);
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            image.at(x, y, 0) = static_cast<std::uint8_t>(10 + 2 * x + 2 * y);
            image.at(x, y, 1) = static_cast<std::uint8_t>(20 + 2 * x);
            image.at(x, y, 2) = static_cast<std::uint8_t>(30 + 2 * y);
        }
    }
    return image;
}

void expect_same_geometry(const Mesh& a, const Mesh& b) {
    ASSERT_EQ(a.vertices.size(), b.vertices.size());
    for (std::size_t i = 0; i < a.vertices.size(); ++i) {
        EXPECT_LE((a.vertices[i] - b.vertices[i]).norm(), 1e-9) << "vertex " << i;
    }
    EXPECT_EQ(a.faces, b.faces);
}

struct Scene {
    Document document;
    Chunk* chunk = nullptr;

    Scene() {
        chunk = &document.workspace().add_chunk("Chunk 1");
        document.set_active_chunk_id(chunk->id());
    }
    Scene(const Scene&) = delete;
    Scene& operator=(const Scene&) = delete;

    void run(const std::vector<std::pair<std::string, ParamValue>>& extra) {
        Params params = make_params(builtin_registry().require("ImportModel"));
        for (const auto& [name, value] : extra) {
            params.set(name, value);
        }
        run_task(builtin_registry(), document, "ImportModel", params);
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// Readers: round trips
// ---------------------------------------------------------------------------

TEST_F(ImportModel, ObjRoundTrip) {
    const Mesh source = make_grid(9, /*with_uv=*/false);
    write_obj(path("grid.obj"), source, "");
    const ObjContents read = read_obj(path("grid.obj"));
    expect_same_geometry(source, read.mesh);
    EXPECT_EQ(read.mesh.colours, source.colours);
    EXPECT_TRUE(read.mesh.uvs.empty());
    EXPECT_TRUE(read.texture_path.empty());
}

TEST_F(ImportModel, ObjRoundTripWithTexture) {
    const Mesh source = make_grid(6, /*with_uv=*/true);
    write_png(path("tex.png"), make_gradient(16));
    write_obj(path("tex.obj"), source, "tex.png");
    const ObjContents read = read_obj(path("tex.obj"));
    expect_same_geometry(source, read.mesh);
    ASSERT_EQ(read.mesh.uvs.size(), source.uvs.size());
    for (std::size_t i = 0; i < source.uvs.size(); ++i) {
        EXPECT_LE((read.mesh.uvs[i] - source.uvs[i]).norm(), 1e-6F);
    }
    EXPECT_EQ(read.mesh.uv_faces, source.uv_faces);
    EXPECT_EQ(fs::path(read.texture_path).filename().string(), "tex.png");
    EXPECT_TRUE(fs::exists(read.texture_path));
}

TEST_F(ImportModel, ObjAcceptsNegativeIndicesPolygonsAndNormals) {
    write_text("poly.obj",
               "# a quad with negative indices, then a triangle using v//vn\n"
               "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 2 0 0\n"
               "vn 0 0 1\n"
               "f -5 -4 -3 -2\n"
               "f 2//1 5//1 3//1\n"
               "o ignored\ng ignored\ns off\n");
    const ObjContents read = read_obj(path("poly.obj"));
    ASSERT_EQ(read.mesh.vertices.size(), 5U);
    ASSERT_EQ(read.mesh.faces.size(), 3U);  // the quad fans into two triangles
    EXPECT_EQ(read.mesh.faces[0], Eigen::Vector3i(0, 1, 2));
    EXPECT_EQ(read.mesh.faces[1], Eigen::Vector3i(0, 2, 3));
    EXPECT_EQ(read.mesh.faces[2], Eigen::Vector3i(1, 4, 2));
    EXPECT_TRUE(read.mesh.uv_faces.empty());
}

TEST_F(ImportModel, ObjRejectsUnsupportedAndBrokenContent) {
    write_text("freeform.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\ncstype bspline\nf 1 2 3\n");
    try {
        (void)read_obj(path("freeform.obj"));
        FAIL() << "free-form geometry must be rejected";
    } catch (const ValueError& error) {
        EXPECT_NE(std::string(error.what()).find("cstype"), std::string::npos) << error.what();
    }
    write_text("range.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 4\n");
    EXPECT_THROW((void)read_obj(path("range.obj")), ValueError);
    write_text("two.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2\n");
    EXPECT_THROW((void)read_obj(path("two.obj")), ValueError);
    write_text("zero.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 1 2\n");
    EXPECT_THROW((void)read_obj(path("zero.obj")), ValueError);
}

TEST_F(ImportModel, PlyBinaryRoundTrip) {
    const Mesh source = make_grid(8, /*with_uv=*/false);
    write_ply(path("grid.ply"), source);
    const Mesh read = read_ply_mesh(path("grid.ply"));
    expect_same_geometry(source, read);
    EXPECT_EQ(read.colours, source.colours);
    EXPECT_EQ(read.confidence, source.confidence);
}

TEST_F(ImportModel, PlyAsciiPolygonsAndExtraProperties) {
    write_text("quad.ply",
               "ply\nformat ascii 1.0\ncomment hand written\n"
               "element vertex 4\n"
               "property float x\nproperty float y\nproperty float z\n"
               "property float nx\nproperty float ny\nproperty float nz\n"
               "property uchar red\nproperty uchar green\nproperty uchar blue\n"
               "element face 1\nproperty list uchar int vertex_indices\n"
               "end_header\n"
               "0 0 0 0 0 1 255 0 0\n"
               "1 0 0 0 0 1 0 255 0\n"
               "1 1 0 0 0 1 0 0 255\n"
               "0 1 0 0 0 1 9 9 9\n"
               "4 0 1 2 3\n");
    const Mesh read = read_ply_mesh(path("quad.ply"));
    ASSERT_EQ(read.vertices.size(), 4U);
    ASSERT_EQ(read.faces.size(), 2U);
    EXPECT_EQ(read.faces[1], Eigen::Vector3i(0, 2, 3));
    ASSERT_EQ(read.colours.size(), 12U);
    EXPECT_EQ(read.colours[0], 255);
    EXPECT_EQ(read.colours[3 + 1], 255);
}

TEST_F(ImportModel, PlyRejectsBigEndianAndPointClouds) {
    write_text("big.ply",
               "ply\nformat binary_big_endian 1.0\nelement vertex 0\nproperty float x\n"
               "property float y\nproperty float z\nelement face 0\n"
               "property list uchar int vertex_indices\nend_header\n");
    EXPECT_THROW((void)read_ply_mesh(path("big.ply")), ValueError);
    write_text("cloud.ply",
               "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\n"
               "property float z\nend_header\n0 0 0\n");
    EXPECT_THROW((void)read_ply_mesh(path("cloud.ply")), ValueError);
}

// ---------------------------------------------------------------------------
// Texture transfer
// ---------------------------------------------------------------------------

TEST_F(ImportModel, TextureTransferIdentity) {
    const Mesh layout = make_grid(8, /*with_uv=*/true);
    const Image source = make_gradient(32);
    const Image out = transfer_texture(layout, layout, source, source.width(), source.height());
    ASSERT_EQ(out.width(), source.width());
    ASSERT_EQ(out.height(), source.height());
    int worst = 0;
    for (int y = 0; y < source.height(); ++y) {
        for (int x = 0; x < source.width(); ++x) {
            for (int c = 0; c < 3; ++c) {
                worst = std::max(worst, std::abs(static_cast<int>(out.at(x, y, c)) -
                                                 static_cast<int>(source.at(x, y, c))));
            }
        }
    }
    EXPECT_LE(worst, 1);
}

TEST_F(ImportModel, TextureTransferFollowsAShiftedLayout) {
    // The destination layout is the source layout mirrored in u, so the output is
    // the source image flipped left to right (the gradient is smooth, so a
    // one-level tolerance holds away from the mirrored border).
    const Mesh source_layout = make_grid(8, /*with_uv=*/true);
    Mesh destination = source_layout;
    for (Eigen::Vector2f& uv : destination.uvs) {
        uv.x() = 1.0F - uv.x();
    }
    for (Eigen::Vector3i& f : destination.faces) {
        std::swap(f[1], f[2]);
    }
    for (Eigen::Vector3i& f : destination.uv_faces) {
        std::swap(f[1], f[2]);
    }
    // Keep the destination faces paired with the source faces: only the winding of
    // the pairing flips, which the transfer does not care about.
    Mesh paired_source = source_layout;
    for (Eigen::Vector3i& f : paired_source.faces) {
        std::swap(f[1], f[2]);
    }
    for (Eigen::Vector3i& f : paired_source.uv_faces) {
        std::swap(f[1], f[2]);
    }
    const Image source = make_gradient(32);
    const Image out = transfer_texture(destination, paired_source, source, 32, 32);
    for (int y = 2; y < 30; ++y) {
        for (int x = 2; x < 30; ++x) {
            EXPECT_LE(std::abs(static_cast<int>(out.at(x, y, 1)) -
                               static_cast<int>(source.at(31 - x, y, 1))),
                      1)
                << x << "," << y;
        }
    }
}

TEST_F(ImportModel, TransferRejectsMismatchedLayouts) {
    const Mesh a = make_grid(4, true);
    const Mesh b = make_grid(5, true);
    EXPECT_THROW((void)transfer_texture(a, b, make_gradient(8), 8, 8), ValueError);
    EXPECT_THROW((void)transfer_texture(a, a, Image(), 8, 8), ValueError);
}

// ---------------------------------------------------------------------------
// The task
// ---------------------------------------------------------------------------

TEST_F(ImportModel, MissingFileThrows) {
    Scene scene;
    EXPECT_THROW(scene.run({{"path", ParamValue{path("nope.obj")}},
                            {"format", ParamValue{std::string("obj")}}}),
                 ProjectIOError);
    EXPECT_THROW(scene.run({{"path", ParamValue{path("nope.ply")}}}), ProjectIOError);
    EXPECT_THROW(scene.run({}), ValueError);  // path is required
    EXPECT_TRUE(scene.chunk->models().empty());
}

TEST_F(ImportModel, TaskReplacesTheActiveModelAndSniffsPly) {
    Scene scene;
    const Mesh old_mesh = make_grid(3, false);
    scene.chunk->model() = old_mesh;
    const std::int32_t old_id = scene.chunk->active_model_id();

    const Mesh source = make_grid(7, false);
    write_ply(path("model.ply"), source);
    scene.run({{"path", ParamValue{path("model.ply")}}});

    ASSERT_EQ(scene.chunk->models().size(), 1U);
    EXPECT_EQ(scene.chunk->active_model_id(), old_id);
    expect_same_geometry(source, scene.chunk->model());
}

TEST_F(ImportModel, TaskAddsANewAssetWhenNotReplacing) {
    Scene scene;
    scene.chunk->model() = make_grid(3, false);
    const std::int32_t old_id = scene.chunk->active_model_id();
    const Mesh old_mesh = scene.chunk->model();

    const Mesh source = make_grid(5, false);
    write_obj(path("model.obj"), source, "");
    scene.run({{"path", ParamValue{path("model.obj")}},
               {"replace_asset", ParamValue{false}}});

    ASSERT_EQ(scene.chunk->models().size(), 2U);
    EXPECT_NE(scene.chunk->active_model_id(), old_id);
    EXPECT_GT(scene.chunk->active_model_id(), old_id);  // from the chunk's allocator
    expect_same_geometry(source, scene.chunk->model());
    EXPECT_EQ(find_asset(scene.chunk->models(), old_id)->data->faces, old_mesh.faces);
}

TEST_F(ImportModel, TaskKeepsImportedUvsWithoutAChunkLayout) {
    Scene scene;
    const Mesh source = make_grid(6, true);
    const Image texture = make_gradient(24);
    write_png(path("tex.png"), texture);
    write_obj(path("tex.obj"), source, "tex.png");

    scene.run({{"path", ParamValue{path("tex.obj")}}});
    ASSERT_EQ(scene.chunk->models().size(), 1U);
    const Mesh& mesh = scene.chunk->model();
    EXPECT_EQ(mesh.uv_faces, source.uv_faces);
    ASSERT_EQ(scene.chunk->model_textures().size(), 1U);
    const Image& page = scene.chunk->model_textures()[0];
    ASSERT_EQ(page.width(), 24);
    for (int y = 0; y < 24; ++y) {
        for (int x = 0; x < 24; ++x) {
            EXPECT_EQ(page.at(x, y, 0), texture.at(x, y, 0));
        }
    }
}

TEST_F(ImportModel, TaskTransfersTextureOntoTheChunkLayout) {
    Scene scene;
    // The chunk already has this exact layout (mirrored order of nothing: same
    // faces), so the transfer must reproduce the texture within a grey level.
    const Mesh layout = make_grid(6, true);
    scene.chunk->model() = layout;
    const Image texture = make_gradient(24);
    write_png(path("tex.png"), texture);
    write_obj(path("tex.obj"), layout, "tex.png");

    scene.run({{"path", ParamValue{path("tex.obj")}}});
    const Mesh& mesh = scene.chunk->model();
    EXPECT_EQ(mesh.uv_faces, layout.uv_faces);
    ASSERT_EQ(scene.chunk->model_textures().size(), 1U);
    const Image& page = scene.chunk->model_textures()[0];
    ASSERT_EQ(page.width(), 24);
    int worst = 0;
    for (int y = 0; y < 24; ++y) {
        for (int x = 0; x < 24; ++x) {
            worst = std::max(worst, std::abs(static_cast<int>(page.at(x, y, 2)) -
                                             static_cast<int>(texture.at(x, y, 2))));
        }
    }
    EXPECT_LE(worst, 1);
}

TEST_F(ImportModel, TransferTextureFalseDropsTheImage) {
    Scene scene;
    const Mesh source = make_grid(4, true);
    write_png(path("tex.png"), make_gradient(16));
    write_obj(path("tex.obj"), source, "tex.png");
    scene.run({{"path", ParamValue{path("tex.obj")}},
               {"transfer_texture", ParamValue{false}}});
    EXPECT_TRUE(scene.chunk->model_textures().empty());
    EXPECT_TRUE(scene.chunk->model().uv_faces.empty());

    Scene keep;
    keep.run({{"path", ParamValue{path("tex.obj")}},
              {"transfer_texture", ParamValue{false}},
              {"transfer_uv", ParamValue{true}}});
    EXPECT_TRUE(keep.chunk->model_textures().empty());
    EXPECT_EQ(keep.chunk->model().uv_faces, source.uv_faces);
}

TEST_F(ImportModel, AlignChunkTransformUndoesTheTransform) {
    Scene scene;
    Transform transform = Transform::Identity();
    transform(0, 3) = 100.0;
    transform(1, 3) = -50.0;
    scene.chunk->transform() = transform;
    const Mesh source = make_grid(3, false);
    write_ply(path("world.ply"), source);
    scene.run({{"path", ParamValue{path("world.ply")}},
               {"align", ParamValue{std::string("chunk_transform")}}});
    const Mesh& mesh = scene.chunk->model();
    ASSERT_EQ(mesh.vertices.size(), source.vertices.size());
    EXPECT_LE((mesh.vertices[0] - (source.vertices[0] - Eigen::Vector3d(100.0, -50.0, 0.0))).norm(),
              1e-9);
    Scene bad;
    EXPECT_THROW(bad.run({{"path", ParamValue{path("world.ply")}},
                          {"align", ParamValue{std::string("sideways")}}}),
                 ValueError);
}

TEST_F(ImportModel, ReplaceCommandUndoRedo) {
    Scene scene;
    const Mesh before = make_grid(3, false);
    scene.chunk->model() = before;
    const std::int32_t id = scene.chunk->active_model_id();

    ModelAsset after;
    after.data = std::make_shared<Mesh>(make_grid(5, false));
    after.textures.push_back(make_gradient(4));

    UndoStack stack(&scene.document);
    stack.execute(make_replace_model_asset_command(scene.chunk->id(), after, "Import Model"));
    EXPECT_EQ(stack.undo_name(), "Import Model");
    EXPECT_EQ(scene.chunk->model(), *after.data);
    EXPECT_EQ(scene.chunk->model_textures().size(), 1U);
    EXPECT_EQ(scene.chunk->active_model_id(), id);

    stack.undo();
    EXPECT_EQ(scene.chunk->model(), before);
    EXPECT_TRUE(scene.chunk->model_textures().empty());
    stack.redo();
    EXPECT_EQ(scene.chunk->model(), *after.data);
    EXPECT_EQ(scene.chunk->models().size(), 1U);
}

// ---------------------------------------------------------------------------
// Large file, streamed
// ---------------------------------------------------------------------------

TEST_F(ImportModel, ReadsLargeObjStreaming) {
    // 708 x 708 quads = 1,002,528 triangles; the file is generated here, never
    // committed.
    constexpr int kQuads = 708;
    constexpr int kStride = kQuads + 1;
    const std::string file = path("large.obj");
    {
        std::ofstream out(file, std::ios::binary);
        ASSERT_TRUE(out.good());
        std::string chunk;
        char line[128];
        for (int j = 0; j <= kQuads; ++j) {
            for (int i = 0; i <= kQuads; ++i) {
                const int n = std::snprintf(line, sizeof line, "v %.6f %.6f %.6f\n",
                                            static_cast<double>(i) * 0.01,
                                            static_cast<double>(j) * 0.01,
                                            0.001 * static_cast<double>((i * j) % 13));
                chunk.append(line, static_cast<std::size_t>(n));
            }
            out << chunk;
            chunk.clear();
        }
        for (int j = 0; j < kQuads; ++j) {
            for (int i = 0; i < kQuads; ++i) {
                const int a = j * kStride + i + 1;
                const int n = std::snprintf(line, sizeof line, "f %d %d %d\nf %d %d %d\n", a,
                                            a + 1, a + kStride + 1, a, a + kStride + 1,
                                            a + kStride);
                chunk.append(line, static_cast<std::size_t>(n));
            }
            out << chunk;
            chunk.clear();
        }
    }

    const auto start = std::chrono::steady_clock::now();
    const ObjContents read = read_obj(file);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    EXPECT_EQ(read.mesh.faces.size(), static_cast<std::size_t>(2 * kQuads * kQuads));
    EXPECT_EQ(read.mesh.vertices.size(), static_cast<std::size_t>(kStride * kStride));
    constexpr int kLast = (kQuads - 1) * kStride + (kQuads - 1);
    EXPECT_EQ(read.mesh.faces.back(), Eigen::Vector3i(kLast, kLast + kStride + 1, kLast + kStride));
    std::printf("[ImportModel] 1M-face OBJ read in %.2f s, peak RSS %.0f MB\n", seconds,
                static_cast<double>(platform::peak_resident_set_bytes()) / 1048576.0);
    if (test::perf_asserts_enabled()) {
        EXPECT_LE(seconds, 10.0);
        const std::uint64_t peak = platform::peak_resident_set_bytes();
        if (peak != 0) {
            EXPECT_LE(peak, std::uint64_t{1} << 30);
        }
    }
}

}  // namespace alphashape
