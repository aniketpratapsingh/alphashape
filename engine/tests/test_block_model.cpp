// test_block_model.cpp -- block models (a surface cut into a grid of model
// assets) and model groups.
//
// The partition tests run on synthetic lattice meshes whose grid lines fall
// across triangles at arbitrary positions, so every cut path is exercised.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "common/algorithm/mesh/block_model.hpp"
#include "common/commands/model_group_commands.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/io/project_io.hpp"
#include "common/tasks/registry.hpp"
#include "perf_gate.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

/// A (columns x rows)-cell lattice of two triangles per cell, CCW from above,
/// with a bumpy surface, per-vertex colours and confidences.
Mesh lattice_mesh(int columns, int rows, double spacing, double x0 = 0.37, double y0 = -0.21) {
    Mesh mesh;
    const int stride = columns + 1;
    for (int j = 0; j <= rows; ++j) {
        for (int i = 0; i <= columns; ++i) {
            const double x = x0 + spacing * i;
            const double y = y0 + spacing * j;
            mesh.vertices.emplace_back(x, y, 2.0 + 0.5 * std::sin(0.31 * x) * std::cos(0.23 * y));
            mesh.colours.push_back(static_cast<std::uint8_t>((i * 7) % 256));
            mesh.colours.push_back(static_cast<std::uint8_t>((j * 5) % 256));
            mesh.colours.push_back(static_cast<std::uint8_t>(((i + j) * 3) % 256));
            mesh.confidence.push_back(static_cast<float>(1 + (i + j) % 4));
        }
    }
    for (int j = 0; j < rows; ++j) {
        for (int i = 0; i < columns; ++i) {
            const int a = j * stride + i;
            const int b = a + 1;
            const int c = a + stride + 1;
            const int d = a + stride;
            mesh.faces.emplace_back(a, b, c);
            mesh.faces.emplace_back(a, c, d);
        }
    }
    return mesh;
}

double surface_area(const Mesh& mesh) {
    double area = 0.0;
    for (const Eigen::Vector3i& f : mesh.faces) {
        const Eigen::Vector3d& a = mesh.vertices[static_cast<std::size_t>(f[0])];
        const Eigen::Vector3d& b = mesh.vertices[static_cast<std::size_t>(f[1])];
        const Eigen::Vector3d& c = mesh.vertices[static_cast<std::size_t>(f[2])];
        area += 0.5 * (b - a).cross(c - a).norm();
    }
    return area;
}

using EdgeKey = std::array<double, 6>;

EdgeKey edge_key(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
    return {a.x(), a.y(), a.z(), b.x(), b.y(), b.z()};
}

/// Directed edges lying on an interior grid line of `split` whose reverse is
/// not present in a DIFFERENT block.
std::size_t unpaired_interior_edges(const meshing::BlockSplit& split) {
    std::set<double> x_lines;
    std::set<double> y_lines;
    double x_min = 1e300;
    double x_max = -1e300;
    double y_min = 1e300;
    double y_max = -1e300;
    for (const meshing::MeshBlock& block : split.blocks) {
        x_lines.insert(block.x0);
        x_lines.insert(block.x1);
        y_lines.insert(block.y0);
        y_lines.insert(block.y1);
        x_min = std::min(x_min, block.x0);
        x_max = std::max(x_max, block.x1);
        y_min = std::min(y_min, block.y0);
        y_max = std::max(y_max, block.y1);
    }
    std::map<EdgeKey, std::size_t> owner;
    for (std::size_t b = 0; b < split.blocks.size(); ++b) {
        const Mesh& mesh = split.blocks[b].mesh;
        for (const Eigen::Vector3i& f : mesh.faces) {
            for (int k = 0; k < 3; ++k) {
                const Eigen::Vector3d& p = mesh.vertices[static_cast<std::size_t>(f[k])];
                const Eigen::Vector3d& q = mesh.vertices[static_cast<std::size_t>(f[(k + 1) % 3])];
                owner[edge_key(p, q)] = b;
            }
        }
    }
    std::size_t unpaired = 0;
    for (const auto& [key, block] : owner) {
        const Eigen::Vector3d p(key[0], key[1], key[2]);
        const Eigen::Vector3d q(key[3], key[4], key[5]);
        const auto on_interior = [&](const std::set<double>& lines, double lo, double hi,
                                     int axis) {
            return p[axis] == q[axis] && lines.count(p[axis]) != 0 && p[axis] > lo &&
                   p[axis] < hi;
        };
        if (!on_interior(x_lines, x_min, x_max, 0) && !on_interior(y_lines, y_min, y_max, 1)) {
            continue;
        }
        const auto reverse = owner.find(edge_key(q, p));
        if (reverse == owner.end() || reverse->second == block) {
            ++unpaired;
        }
    }
    return unpaired;
}

Document make_document() {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    return document;
}

Params block_params(bool split, int width, int height) {
    Params params = make_params(builtin_registry().require("BuildModel"));
    params.set("source_data", ParamValue{std::string("point_cloud")});
    params.set("surface_type", ParamValue{std::string("height_field")});
    params.set("height_field_resolution", ParamValue{0.5});
    params.set("max_height_spread", ParamValue{5.0});
    params.set("split_in_blocks", ParamValue{split});
    params.set("blocks_width", ParamValue{static_cast<std::int64_t>(width)});
    params.set("blocks_height", ParamValue{static_cast<std::int64_t>(height)});
    return params;
}

void fill_terrain(Chunk& chunk) {
    PointCloud& cloud = chunk.point_cloud();
    for (double x = -6.0; x <= 6.0 + 1e-9; x += 0.1) {
        for (double y = -4.0; y <= 4.0 + 1e-9; y += 0.1) {
            cloud.points.emplace_back(x, y, 2.0 + 0.5 * std::sin(0.3 * x) * std::cos(0.3 * y));
        }
    }
}

}  // namespace

TEST(BlockModel, PartitionCoversSurface) {
    const Mesh mesh = lattice_mesh(40, 30, 0.7);
    meshing::BlockGridOptions options;
    options.blocks_width = 3;
    options.blocks_height = 2;
    const meshing::BlockSplit split = meshing::split_mesh_into_blocks(mesh, options);
    ASSERT_EQ(split.columns, 3);
    ASSERT_EQ(split.rows, 2);
    ASSERT_EQ(split.blocks.size(), 6U);

    double total = 0.0;
    for (const meshing::MeshBlock& block : split.blocks) {
        total += surface_area(block.mesh);
        // Every vertex stays inside its own cell.
        for (const Eigen::Vector3d& v : block.mesh.vertices) {
            EXPECT_GE(v.x(), block.x0);
            EXPECT_LE(v.x(), block.x1);
            EXPECT_GE(v.y(), block.y0);
            EXPECT_LE(v.y(), block.y1);
        }
        EXPECT_EQ(block.mesh.colours.size(), block.mesh.vertices.size() * 3);
        EXPECT_EQ(block.mesh.confidence.size(), block.mesh.vertices.size());
    }
    EXPECT_NEAR(total, surface_area(mesh), 1e-9 * surface_area(mesh));
    EXPECT_EQ(unpaired_interior_edges(split), 0U);
}

TEST(BlockModel, PartitionHandlesGridLinesThroughVertices) {
    // A lattice of spacing 1 starting at 0 with a 4x4 grid over 8 cells: the grid
    // lines pass exactly through lattice vertices and along lattice edges.
    const Mesh mesh = lattice_mesh(8, 8, 1.0, 0.0, 0.0);
    meshing::BlockGridOptions options;
    options.blocks_width = 4;
    options.blocks_height = 4;
    const meshing::BlockSplit split = meshing::split_mesh_into_blocks(mesh, options);
    ASSERT_EQ(split.blocks.size(), 16U);
    double total = 0.0;
    for (const meshing::MeshBlock& block : split.blocks) {
        total += surface_area(block.mesh);
    }
    EXPECT_NEAR(total, surface_area(mesh), 1e-9 * surface_area(mesh));
    EXPECT_EQ(unpaired_interior_edges(split), 0U);
}

TEST(BlockModel, BlockCount) {
    const Mesh mesh = lattice_mesh(20, 10, 1.0, 0.0, 0.0);  // 20 x 10 extent
    {
        meshing::BlockGridOptions options;
        options.block_size = 5.0;
        const meshing::BlockSplit split = meshing::split_mesh_into_blocks(mesh, options);
        EXPECT_EQ(split.columns, 4);
        EXPECT_EQ(split.rows, 2);
        EXPECT_EQ(split.blocks.size(), 8U);
    }
    {
        meshing::BlockGridOptions options;
        options.blocks_width = 2;
        options.block_size = 5.0;  // only used for the Y axis
        const meshing::BlockSplit split = meshing::split_mesh_into_blocks(mesh, options);
        EXPECT_EQ(split.columns, 2);
        EXPECT_EQ(split.rows, 2);
    }
    {
        meshing::BlockGridOptions options;
        options.blocks_width = -1;
        EXPECT_THROW(meshing::split_mesh_into_blocks(mesh, options), ValueError);
        options.blocks_width = 0;
        options.block_size = 0.0;
        EXPECT_THROW(meshing::split_mesh_into_blocks(mesh, options), ValueError);
    }
}

TEST(BlockModel, OverlapKeepsBandBeyondTheCell) {
    const Mesh mesh = lattice_mesh(20, 10, 1.0, 0.0, 0.0);
    meshing::BlockGridOptions options;
    options.blocks_width = 2;
    options.blocks_height = 1;
    options.overlap = 1.0;
    const meshing::BlockSplit split = meshing::split_mesh_into_blocks(mesh, options);
    ASSERT_EQ(split.blocks.size(), 2U);
    EXPECT_GT(surface_area(split.blocks[0].mesh) + surface_area(split.blocks[1].mesh),
              surface_area(mesh));
    double right_edge = -1e300;
    for (const Eigen::Vector3d& v : split.blocks[0].mesh.vertices) {
        right_edge = std::max(right_edge, v.x());
    }
    EXPECT_NEAR(right_edge, split.blocks[0].x1 + 1.0, 1e-9);
}

TEST(BlockModel, SingleBlockMatchesWhole) {
    const Mesh mesh = lattice_mesh(12, 9, 0.8);
    meshing::BlockGridOptions options;
    options.blocks_width = 1;
    options.blocks_height = 1;
    const meshing::BlockSplit split = meshing::split_mesh_into_blocks(mesh, options);
    ASSERT_EQ(split.blocks.size(), 1U);
    EXPECT_EQ(split.blocks[0].mesh.faces.size(), mesh.faces.size());
    EXPECT_TRUE(split.blocks[0].mesh == mesh);
}

TEST(BlockModel, BuildModelSingleBlockMatchesWholeModel) {
    Document document = make_document();
    Chunk& chunk = *document.active_chunk();
    fill_terrain(chunk);

    Params whole = block_params(false, 0, 0);
    run_task(builtin_registry(), document, "BuildModel", whole);
    ASSERT_EQ(chunk.models().size(), 1U);
    const Mesh expected = *chunk.models()[0].data;
    ASSERT_FALSE(expected.faces.empty());

    // The softness default of 0 and the untouched block params leave the default
    // output exactly as before.
    Params explicit_defaults = block_params(false, 0, 0);
    explicit_defaults.set("trimming_softness", ParamValue{0.0});
    run_task(builtin_registry(), document, "BuildModel", explicit_defaults);
    ASSERT_EQ(chunk.models().size(), 2U);
    EXPECT_TRUE(*chunk.models()[1].data == expected);

    Params one_block = block_params(true, 1, 1);
    run_task(builtin_registry(), document, "BuildModel", one_block);
    ASSERT_EQ(chunk.models().size(), 3U);
    EXPECT_TRUE(*chunk.models()[2].data == expected);
    EXPECT_EQ(chunk.models()[2].data->faces.size(), expected.faces.size());
}

TEST(BlockModel, BuildModelSplitsIntoGroupedBlocks) {
    Document document = make_document();
    Chunk& chunk = *document.active_chunk();
    chunk.crs().epsg = 32633;
    fill_terrain(chunk);

    Params params = block_params(true, 3, 2);
    params.set("label", ParamValue{std::string("Blocks")});
    run_task(builtin_registry(), document, "BuildModel", params);

    ASSERT_EQ(chunk.models().size(), 6U);
    ASSERT_EQ(chunk.model_groups().size(), 1U);
    const ModelGroup& group = chunk.model_groups()[0];
    EXPECT_EQ(group.label, "Blocks");
    EXPECT_EQ(group.members.size(), 6U);
    EXPECT_EQ(chunk.active_model_id(), chunk.models().front().id);
    for (const ModelAsset& model : chunk.models()) {
        EXPECT_EQ(model.group_id, group.id);
        ASSERT_NE(model.meta.find("block/grid_i"), nullptr);
        ASSERT_NE(model.meta.find("block/grid_j"), nullptr);
        EXPECT_EQ(*model.meta.find("block/columns"), "3");
        EXPECT_EQ(*model.meta.find("block/rows"), "2");
        EXPECT_FALSE(model.data->faces.empty());
    }
    ASSERT_NE(chunk.meta().find("block_model/manifest"), nullptr);
}

TEST(BlockModel, CrsRecorded) {
    Document document = make_document();
    Chunk& chunk = *document.active_chunk();
    chunk.crs().epsg = 32633;
    fill_terrain(chunk);
    Params params = block_params(true, 2, 2);
    run_task(builtin_registry(), document, "BuildModel", params);
    ASSERT_EQ(chunk.models().size(), 4U);
    for (const ModelAsset& model : chunk.models()) {
        ASSERT_NE(model.meta.find("block/crs"), nullptr);
        EXPECT_EQ(*model.meta.find("block/crs"), "EPSG:32633");
    }

    Document local = make_document();
    fill_terrain(*local.active_chunk());
    Params local_params = block_params(true, 2, 1);
    run_task(builtin_registry(), local, "BuildModel", local_params);
    EXPECT_EQ(*local.active_chunk()->models()[0].meta.find("block/crs"), "local");
}

TEST(BlockModel, BlockModelRoundTripsThroughTheProject) {
    Document document = make_document();
    Chunk& chunk = *document.active_chunk();
    chunk.crs().epsg = 4326;
    fill_terrain(chunk);
    Params params = block_params(true, 2, 2);
    run_task(builtin_registry(), document, "BuildModel", params);
    const Chunk before = *document.active_chunk();
    ASSERT_EQ(before.model_groups().size(), 1U);

    const fs::path dir = fs::temp_directory_path() / "alphashape_block_model_roundtrip";
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    const std::string project = (dir / "proj.psx").string();
    document.set_path(project);
    ProjectIO::save(document, project);
    auto reloaded = ProjectIO::load(project);

    // The models are read from the project file when first used, so the files
    // stay until the comparisons are done.
    ASSERT_NE(reloaded->active_chunk(), nullptr);
    EXPECT_EQ(reloaded->active_chunk()->model_groups(), before.model_groups());
    EXPECT_TRUE(*reloaded->active_chunk() == before);
    EXPECT_TRUE(reloaded->active_chunk()->validate().empty());
    fs::remove_all(dir, ec);
}

TEST(BlockModel, TrimmingSoftnessRelaxesOnlyTheBoundary) {
    Mesh mesh = lattice_mesh(10, 10, 1.0, 0.0, 0.0);
    // Push a boundary vertex off its line so the relaxation has work to do.
    const std::size_t boundary_vertex = 3;  // bottom row, i = 3
    mesh.vertices[boundary_vertex].y() -= 0.8;
    const Mesh original = mesh;

    meshing::soften_trim_boundary(mesh, 0.0);
    EXPECT_TRUE(mesh == original);

    meshing::soften_trim_boundary(mesh, 0.5);
    EXPECT_GT(mesh.vertices[boundary_vertex].y(), original.vertices[boundary_vertex].y());
    // An interior vertex is untouched.
    const std::size_t interior = 5 * 11 + 5;
    EXPECT_EQ(mesh.vertices[interior], original.vertices[interior]);
    EXPECT_EQ(mesh.faces, original.faces);
}

TEST(BlockModel, ParamValidation) {
    Document document = make_document();
    fill_terrain(*document.active_chunk());
    Params params = block_params(false, 0, 0);
    params.set("trimming_softness", ParamValue{1.5});
    EXPECT_THROW(run_task(builtin_registry(), document, "BuildModel", params), ValueError);
    EXPECT_TRUE(document.active_chunk()->models().empty());
}

TEST(BlockModel, PerfFourBlocks) {
    const Mesh mesh = lattice_mesh(1000, 500, 0.5);  // 1,000,000 faces -> 4 x 250k
    meshing::BlockGridOptions options;
    options.blocks_width = 2;
    options.blocks_height = 2;
    const auto start = std::chrono::steady_clock::now();
    const meshing::BlockSplit split = meshing::split_mesh_into_blocks(mesh, options);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::size_t faces = 0;
    for (const meshing::MeshBlock& block : split.blocks) {
        faces += block.mesh.faces.size();
    }
    std::cout << "4 blocks, " << faces << " faces in " << seconds << " s\n";
    EXPECT_EQ(split.blocks.size(), 4U);
    EXPECT_GE(faces, mesh.faces.size());
    if (test::perf_asserts_enabled()) {
        EXPECT_LT(seconds, 60.0);
    }
}

TEST(ModelGroups, AddRemoveOrder) {
    Document document = make_document();
    Chunk& chunk = *document.active_chunk();
    const std::int32_t chunk_id = chunk.id();
    const std::int32_t a = chunk.add_model("A").id;
    const std::int32_t b = chunk.add_model("B").id;
    const std::int32_t c = chunk.add_model("C").id;
    const Chunk initial = chunk;

    auto add_first = make_add_model_group_command(chunk_id, "first");
    add_first->apply(document);
    auto add_second = make_add_model_group_command(chunk_id, "");
    add_second->apply(document);
    ASSERT_EQ(chunk.model_groups().size(), 2U);
    const std::int32_t first = chunk.model_groups()[0].id;
    const std::int32_t second = chunk.model_groups()[1].id;
    EXPECT_LT(first, second);
    EXPECT_EQ(chunk.model_groups()[0].label, "first");
    EXPECT_EQ(chunk.model_groups()[1].label, "Model Group");

    // Members stay ascending whatever order they are moved in.
    auto move = make_move_models_to_group_command(chunk_id, {c, a}, first);
    move->apply(document);
    EXPECT_EQ(chunk.model_groups()[0].members, (std::vector<std::int32_t>{a, c}));
    EXPECT_EQ(chunk.models()[0].group_id, first);
    EXPECT_EQ(chunk.models()[1].group_id, -1);

    // Moving to another group removes the model from the first.
    auto shift = make_move_models_to_group_command(chunk_id, {a, b}, second);
    shift->apply(document);
    EXPECT_EQ(chunk.model_groups()[0].members, (std::vector<std::int32_t>{c}));
    EXPECT_EQ(chunk.model_groups()[1].members, (std::vector<std::int32_t>{a, b}));
    EXPECT_TRUE(chunk.validate().empty());

    auto remove = make_remove_model_group_command(chunk_id, second);
    remove->apply(document);
    ASSERT_EQ(chunk.model_groups().size(), 1U);
    EXPECT_EQ(chunk.models()[0].group_id, -1);
    EXPECT_EQ(chunk.models()[1].group_id, -1);
    EXPECT_EQ(chunk.models()[2].group_id, first);

    // Undo in reverse order walks back to the starting state exactly.
    remove->revert(document);
    EXPECT_EQ(chunk.model_groups()[1].members, (std::vector<std::int32_t>{a, b}));
    EXPECT_EQ(chunk.models()[1].group_id, second);
    shift->revert(document);
    EXPECT_EQ(chunk.model_groups()[0].members, (std::vector<std::int32_t>{a, c}));
    move->revert(document);
    add_second->revert(document);
    add_first->revert(document);
    EXPECT_TRUE(chunk == initial);

    // Redo reproduces the first application, ids included.
    add_first->apply(document);
    EXPECT_EQ(chunk.model_groups()[0].id, first);

    EXPECT_THROW(make_add_model_group_command(9999, "x")->apply(document), ValueError);
    EXPECT_THROW(make_remove_model_group_command(chunk_id, 9999)->apply(document), ValueError);
    EXPECT_THROW(make_move_models_to_group_command(chunk_id, {9999}, first)->apply(document),
                 ValueError);
    EXPECT_THROW(make_move_models_to_group_command(chunk_id, {a}, 9999)->apply(document),
                 ValueError);
}

}  // namespace alphashape
