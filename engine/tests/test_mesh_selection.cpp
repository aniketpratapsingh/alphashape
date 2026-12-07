// Mesh selection edits (crop, remove, invert), vertex transforms and their
// undoable commands.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

#include <gtest/gtest.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "base/utils/error.hpp"
#include "common/commands/command.hpp"
#include "common/commands/mesh_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "model/mesh/mesh.hpp"
#include "model/mesh/selection_ops.hpp"
#include "perf_gate.hpp"

namespace alphashape {
namespace {

/// An n x n quad grid on the unit square in z = 0 (two CCW triangles per quad,
/// normal +z), with per-vertex colours and a per-corner texture layout whose
/// pool holds one coordinate per vertex.
Mesh make_grid(int n, bool textured) {
    Mesh mesh;
    const int stride = n + 1;
    for (int y = 0; y <= n; ++y) {
        for (int x = 0; x <= n; ++x) {
            mesh.vertices.emplace_back(static_cast<double>(x) / n, static_cast<double>(y) / n,
                                       0.0);
            mesh.colours.push_back(static_cast<std::uint8_t>(x % 256));
            mesh.colours.push_back(static_cast<std::uint8_t>(y % 256));
            mesh.colours.push_back(7);
            mesh.confidence.push_back(static_cast<float>(x + y));
            if (textured) {
                mesh.uvs.emplace_back(static_cast<float>(x) / static_cast<float>(n),
                                      static_cast<float>(y) / static_cast<float>(n));
            }
        }
    }
    for (int y = 0; y < n; ++y) {
        for (int x = 0; x < n; ++x) {
            const int a = y * stride + x;
            const int b = a + 1;
            const int c = a + stride;
            const int d = c + 1;
            mesh.faces.emplace_back(a, b, d);
            mesh.faces.emplace_back(a, d, c);
        }
    }
    if (textured) {
        mesh.uv_faces = mesh.faces;
    }
    return mesh;
}

/// Face flags selecting the faces whose centroid has x < limit.
std::vector<std::uint8_t> left_of(const Mesh& mesh, double limit) {
    std::vector<std::uint8_t> flags(mesh.faces.size(), 0);
    for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
        const Eigen::Vector3d c = (mesh.vertices[static_cast<std::size_t>(mesh.faces[f][0])] +
                                   mesh.vertices[static_cast<std::size_t>(mesh.faces[f][1])] +
                                   mesh.vertices[static_cast<std::size_t>(mesh.faces[f][2])]) /
                                  3.0;
        flags[f] = c.x() < limit ? 1 : 0;
    }
    return flags;
}

double total_area(const Mesh& mesh) {
    double area = 0.0;
    for (const Eigen::Vector3i& f : mesh.faces) {
        const Eigen::Vector3d& a = mesh.vertices[static_cast<std::size_t>(f[0])];
        const Eigen::Vector3d& b = mesh.vertices[static_cast<std::size_t>(f[1])];
        const Eigen::Vector3d& c = mesh.vertices[static_cast<std::size_t>(f[2])];
        area += 0.5 * (b - a).cross(c - a).norm();
    }
    return area;
}

struct Scene {
    Document document;
    Chunk* chunk = nullptr;

    explicit Scene(const Mesh& mesh) {
        chunk = &document.workspace().add_chunk("Chunk 1");
        document.set_active_chunk_id(chunk->id());
        chunk->model() = mesh;
    }
    Scene(const Scene&) = delete;
    Scene& operator=(const Scene&) = delete;
};

}  // namespace

TEST(MeshSelection, CropKeepsInside) {
    const Mesh grid = make_grid(10, true);
    Mesh cropped = grid;
    keep_faces(cropped, left_of(grid, 0.5));

    // Half the quads survive, and every survivor lies in the left half.
    EXPECT_EQ(cropped.faces.size(), grid.faces.size() / 2);
    for (const Eigen::Vector3i& f : cropped.faces) {
        for (int i = 0; i < 3; ++i) {
            EXPECT_LE(cropped.vertices[static_cast<std::size_t>(f[i])].x(), 0.5 + 1e-12);
        }
    }
    EXPECT_NEAR(total_area(cropped), 0.5, 1e-12);
    // Vertices no face uses are gone and attributes stay in step with them.
    EXPECT_EQ(cropped.vertices.size(), 6U * 11U);
    EXPECT_EQ(cropped.colours.size(), 3 * cropped.vertices.size());
    EXPECT_EQ(cropped.confidence.size(), cropped.vertices.size());
}

TEST(MeshSelection, CropPreservesUvs) {
    const Mesh grid = make_grid(8, true);
    Mesh cropped = grid;
    keep_faces(cropped, left_of(grid, 0.5));

    ASSERT_EQ(cropped.uv_faces.size(), cropped.faces.size());
    // The pool shrank to what the survivors use, and each corner still carries the
    // texture coordinate it had before (here uv == (x, y) of its vertex).
    EXPECT_EQ(cropped.uvs.size(), cropped.vertices.size());
    for (std::size_t f = 0; f < cropped.faces.size(); ++f) {
        for (int i = 0; i < 3; ++i) {
            const Eigen::Vector3d& v =
                cropped.vertices[static_cast<std::size_t>(cropped.faces[f][i])];
            const Eigen::Vector2f& uv =
                cropped.uvs[static_cast<std::size_t>(cropped.uv_faces[f][i])];
            EXPECT_NEAR(static_cast<double>(uv.x()), v.x(), 1e-6);
            EXPECT_NEAR(static_cast<double>(uv.y()), v.y(), 1e-6);
        }
    }
}

TEST(MeshSelection, RemoveThenInvert) {
    const Mesh grid = make_grid(10, false);
    const std::vector<std::uint8_t> flags = left_of(grid, 0.5);

    Mesh removed = grid;
    remove_faces(removed, flags);
    EXPECT_NEAR(total_area(removed), 0.5, 1e-12);
    EXPECT_EQ(removed.faces.size(), grid.faces.size() / 2);
    for (const Eigen::Vector3d& v : removed.vertices) {
        EXPECT_GE(v.x(), 0.5 - 1e-12);
    }

    // Removing a selection equals cropping to its complement; removing the
    // complement leaves the selection itself.
    Mesh cropped_inverse = grid;
    keep_faces(cropped_inverse, invert_selection(flags));
    EXPECT_EQ(removed, cropped_inverse);
    Mesh other_half = grid;
    remove_faces(other_half, invert_selection(flags));
    EXPECT_NEAR(total_area(other_half), 0.5, 1e-12);

    EXPECT_EQ(invert_selection(invert_selection(flags)), flags);
}

TEST(MeshSelection, VertexSelectionAnyAndAll) {
    const Mesh grid = make_grid(2, false);
    // Select the single centre vertex (1, 1) of the 3 x 3 vertex lattice.
    std::vector<std::uint8_t> vertices(grid.vertices.size(), 0);
    vertices[4] = 1;

    const std::vector<std::uint8_t> any =
        selected_faces(grid, vertices, SelectionType::Vertex, SelectionMode::Any);
    const std::vector<std::uint8_t> all =
        selected_faces(grid, vertices, SelectionType::Vertex, SelectionMode::All);
    std::size_t any_count = 0;
    std::size_t all_count = 0;
    for (const std::uint8_t flag : any) {
        any_count += flag;
    }
    for (const std::uint8_t flag : all) {
        all_count += flag;
    }
    EXPECT_EQ(any_count, 6U);  // the centre vertex touches six of the eight triangles
    EXPECT_EQ(all_count, 0U);

    // Selecting everything satisfies "all".
    const std::vector<std::uint8_t> everything(grid.vertices.size(), 1);
    for (const std::uint8_t flag :
         selected_faces(grid, everything, SelectionType::Vertex, SelectionMode::All)) {
        EXPECT_EQ(flag, 1);
    }
}

TEST(MeshSelection, RejectsBadArguments) {
    const Mesh grid = make_grid(2, false);
    EXPECT_THROW(selected_faces(grid, std::vector<std::uint8_t>(3, 1), SelectionType::Face,
                                SelectionMode::Any),
                 ValueError);
    EXPECT_THROW(selected_faces(grid, std::vector<std::uint8_t>(3, 1), SelectionType::Vertex,
                                SelectionMode::Any),
                 ValueError);
    EXPECT_THROW(parse_selection_type("edge"), ValueError);
    EXPECT_THROW(parse_selection_mode("some"), ValueError);

    Scene scene(grid);
    const std::vector<std::uint8_t> none(grid.faces.size(), 0);
    const std::vector<std::uint8_t> every(grid.faces.size(), 1);
    EXPECT_THROW(make_crop_model_selection_command(*scene.chunk, none, SelectionType::Face,
                                                   SelectionMode::Any),
                 ValueError);
    EXPECT_THROW(make_remove_model_selection_command(*scene.chunk, every, SelectionType::Face,
                                                     SelectionMode::Any),
                 ValueError);
    Scene empty{Mesh{}};
    EXPECT_THROW(make_transform_model_vertices_command(*empty.chunk, Eigen::Matrix4d::Identity()),
                 ValueError);
}

TEST(MeshSelection, TransformVerticesRigid) {
    const Mesh grid = make_grid(6, true);
    const Eigen::Matrix3d rotation =
        Eigen::AngleAxisd(0.7, Eigen::Vector3d(1.0, 2.0, -0.5).normalized()).toRotationMatrix();
    const Eigen::Vector3d shift(3.0, -2.0, 0.25);
    Eigen::Matrix4d matrix = Eigen::Matrix4d::Identity();
    matrix.topLeftCorner<3, 3>() = rotation;
    matrix.topRightCorner<3, 1>() = shift;

    Mesh moved = grid;
    transform_vertices(moved, matrix);
    EXPECT_EQ(moved.faces, grid.faces);
    EXPECT_EQ(moved.uvs, grid.uvs);
    double worst = 0.0;
    for (std::size_t i = 0; i < grid.vertices.size(); ++i) {
        worst =
            std::max(worst, (moved.vertices[i] - (rotation * grid.vertices[i] + shift)).norm());
    }
    EXPECT_LE(worst, 1e-12);
    EXPECT_NEAR(total_area(moved), total_area(grid), 1e-12);

    // The inverse brings every vertex back.
    transform_vertices(moved, matrix.inverse());
    worst = 0.0;
    for (std::size_t i = 0; i < grid.vertices.size(); ++i) {
        worst = std::max(worst, (moved.vertices[i] - grid.vertices[i]).norm());
    }
    EXPECT_LE(worst, 1e-12);
}

TEST(MeshSelection, MirrorFlipsWinding) {
    const Mesh grid = make_grid(2, true);
    Eigen::Matrix4d mirror = Eigen::Matrix4d::Identity();
    mirror(2, 2) = -1.0;
    Mesh flipped = grid;
    transform_vertices(flipped, mirror);
    // The plane stays put, but the winding reverses so faces keep their outward
    // side consistent with the mirrored surface.
    for (std::size_t f = 0; f < flipped.faces.size(); ++f) {
        const Eigen::Vector3d& a = flipped.vertices[static_cast<std::size_t>(flipped.faces[f][0])];
        const Eigen::Vector3d& b = flipped.vertices[static_cast<std::size_t>(flipped.faces[f][1])];
        const Eigen::Vector3d& c = flipped.vertices[static_cast<std::size_t>(flipped.faces[f][2])];
        EXPECT_LT((b - a).cross(c - a).z(), 0.0);
        EXPECT_EQ(flipped.uv_faces[f][0], grid.uv_faces[f][0]);
        EXPECT_EQ(flipped.uv_faces[f][1], grid.uv_faces[f][2]);
    }
}

TEST(MeshSelection, RejectsNonAffineMatrices) {
    Mesh grid = make_grid(2, false);
    Eigen::Matrix4d projective = Eigen::Matrix4d::Identity();
    projective(3, 0) = 0.1;
    EXPECT_THROW(transform_vertices(grid, projective), ValueError);
    Eigen::Matrix4d singular = Eigen::Matrix4d::Identity();
    singular(2, 2) = 0.0;
    EXPECT_THROW(transform_vertices(grid, singular), ValueError);
    Eigen::Matrix4d nan_matrix = Eigen::Matrix4d::Identity();
    nan_matrix(0, 3) = std::nan("");
    EXPECT_THROW(transform_vertices(grid, nan_matrix), ValueError);
    EXPECT_EQ(grid, make_grid(2, false));
}

TEST(MeshSelection, NamedChunkTransform) {
    Scene scene(make_grid(2, false));
    scene.chunk->transform() = Eigen::Matrix4d::Identity();
    scene.chunk->transform()(0, 3) = 5.0;
    EXPECT_EQ(named_model_transform(*scene.chunk, "chunk")(0, 3), 5.0);
    EXPECT_NEAR(named_model_transform(*scene.chunk, "chunk_inverse")(0, 3), -5.0, 1e-12);
    EXPECT_THROW(named_model_transform(*scene.chunk, "world"), ValueError);
}

TEST(MeshSelection, UndoRestoresMesh) {
    const Mesh grid = make_grid(6, true);
    Scene scene(grid);
    UndoStack stack(&scene.document);

    const std::vector<std::uint8_t> flags = left_of(grid, 0.5);
    stack.execute(make_crop_model_selection_command(*scene.chunk, flags, SelectionType::Face,
                                                    SelectionMode::Any));
    const Mesh cropped = scene.chunk->model();
    ASSERT_NE(cropped, grid);
    EXPECT_EQ(stack.undo_name(), "Crop Model Selection");

    stack.undo();
    EXPECT_EQ(scene.chunk->model(), grid);
    stack.redo();
    EXPECT_EQ(scene.chunk->model(), cropped);
    stack.undo();

    stack.execute(make_remove_model_selection_command(*scene.chunk, flags, SelectionType::Face,
                                                      SelectionMode::Any));
    EXPECT_EQ(stack.undo_name(), "Remove Model Selection");
    stack.undo();
    EXPECT_EQ(scene.chunk->model(), grid);

    Eigen::Matrix4d shift = Eigen::Matrix4d::Identity();
    shift(1, 3) = 2.0;
    stack.execute(make_transform_model_vertices_command(*scene.chunk, shift));
    EXPECT_EQ(stack.undo_name(), "Transform Model Vertices");
    EXPECT_NEAR(scene.chunk->model().vertices[0].y(), 2.0, 1e-12);
    stack.undo();
    EXPECT_EQ(scene.chunk->model(), grid);
}

TEST(MeshSelection, PerfCropMillionFaces) {
    const Mesh grid = make_grid(708, true);  // 1,002,528 faces
    ASSERT_GT(grid.faces.size(), 1000000U);
    const std::vector<std::uint8_t> flags = left_of(grid, 0.5);
    Mesh cropped = grid;
    const auto start = std::chrono::steady_clock::now();
    keep_faces(cropped, flags);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "crop of " << grid.faces.size() << " faces: " << seconds << " s\n";
    EXPECT_NEAR(total_area(cropped), 0.5, 1e-3);
    if (test::perf_asserts_enabled()) {
        EXPECT_LE(seconds, 5.0);
    }
}

}  // namespace alphashape
