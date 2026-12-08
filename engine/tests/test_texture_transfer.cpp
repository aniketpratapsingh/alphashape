// test_texture_transfer.cpp -- texture transfer between models and per-face
// image assignments.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "base/utils/error.hpp"
#include "common/algorithm/texture/bake.hpp"
#include "common/algorithm/texture/face_views.hpp"
#include "common/algorithm/texture/transfer.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "image/image.hpp"
#include "model/camera/calibration.hpp"
#include "model/mesh/mesh.hpp"

namespace alphashape {
namespace {

/// A flat nx x ny quad grid on z = 0 covering [x0, x0+w] x [y0, y0+h], CCW from
/// +z, with the planar UV map u = (x-x0)/w, v = (y-y0)/h (one pool entry per
/// vertex).
Mesh make_plane(int nx, int ny, double x0, double y0, double w, double h) {
    Mesh m;
    for (int j = 0; j <= ny; ++j) {
        for (int i = 0; i <= nx; ++i) {
            m.vertices.emplace_back(x0 + w * i / nx, y0 + h * j / ny, 0.0);
            m.uvs.emplace_back(static_cast<float>(i) / static_cast<float>(nx),
                               static_cast<float>(j) / static_cast<float>(ny));
        }
    }
    const auto id = [nx](int i, int j) { return j * (nx + 1) + i; };
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            const int a = id(i, j);
            const int b = id(i + 1, j);
            const int c = id(i + 1, j + 1);
            const int d = id(i, j + 1);
            m.faces.emplace_back(a, b, c);
            m.faces.emplace_back(a, c, d);
        }
    }
    m.uv_faces = m.faces;
    return m;
}

/// RGB page whose value varies linearly with position (exactly reproduced by
/// bilinear reads and box filters).
Image gradient_page(int width, int height) {
    Image image(width, height, 3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            image.at(x, y, 0) = static_cast<std::uint8_t>(2 * x % 256);
            image.at(x, y, 1) = static_cast<std::uint8_t>(y);
            image.at(x, y, 2) = static_cast<std::uint8_t>(40 + x);
        }
    }
    return image;
}

/// Smooth non-linear page.
Image wave_page(int size) {
    Image image(size, size, 3);
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            const double fx = static_cast<double>(x);
            const double fy = static_cast<double>(y);
            image.at(x, y, 0) = static_cast<std::uint8_t>(127.0 + 60.0 * std::sin(fx / 20.0));
            image.at(x, y, 1) = static_cast<std::uint8_t>(127.0 + 60.0 * std::cos(fy / 25.0));
            image.at(x, y, 2) = static_cast<std::uint8_t>(127.0 + 40.0 * std::sin((fx + fy) / 30.0));
        }
    }
    return image;
}

struct Diff {
    double mean = 0.0;
    double max = 0.0;
};

/// Per-channel absolute difference over the texels x in [x0, x1), y in [y0, y1).
Diff compare(const Image& a, const Image& b, int x0, int y0, int x1, int y1, bool flip_x) {
    Diff d;
    double sum = 0.0;
    int n = 0;
    for (int y = y0; y < y1; ++y) {
        for (int x = x0; x < x1; ++x) {
            const int bx = flip_x ? b.width() - 1 - x : x;
            for (int c = 0; c < a.channels(); ++c) {
                const double e = std::abs(static_cast<double>(a.at(x, y, c)) -
                                          static_cast<double>(b.at(bx, y, c)));
                sum += e;
                d.max = std::max(d.max, e);
                ++n;
            }
        }
    }
    d.mean = n > 0 ? sum / n : 0.0;
    return d;
}

}  // namespace

TEST(Texture, TransferIdentityOnSameTopology) {
    const Mesh mesh = make_plane(8, 8, 0.0, 0.0, 1.0, 1.0);
    const Image source = gradient_page(128, 128);
    // Same triangles, one page: the exact re-bake.
    const std::vector<Image> exact = texturing::transfer_texture_pages(mesh, mesh, {source}, 128);
    ASSERT_EQ(exact.size(), 1U);
    const Diff d_exact = compare(exact[0], source, 0, 0, 128, 128, false);
    EXPECT_LE(d_exact.max, 1.0);
    // The surface-sampling path on the same input agrees as well.
    const Image surface = texturing::transfer_texture_surface(mesh, 0, mesh, {source}, 128, 128);
    const Diff d_surface = compare(surface, source, 0, 0, 128, 128, false);
    EXPECT_LE(d_surface.max, 1.0);
}

TEST(Texture, TransferToAnotherLayoutOfTheSameTriangles) {
    const Mesh source_mesh = make_plane(8, 8, 0.0, 0.0, 1.0, 1.0);
    Mesh dest = source_mesh;
    for (Eigen::Vector2f& uv : dest.uvs) {
        uv.x() = 1.0F - uv.x();  // mirrored layout
    }
    const Image source = gradient_page(128, 128);
    const std::vector<Image> out = texturing::transfer_texture_pages(dest, source_mesh, {source}, 128);
    ASSERT_EQ(out.size(), 1U);
    const Diff d = compare(out[0], source, 4, 4, 124, 124, true);
    EXPECT_LE(d.max, 1.0);
}

TEST(Texture, TransferAfterDecimate) {
    // The "decimated" model has 32 triangles where the original has 512, so no
    // face index lines up; the planar UV maps are the same.
    const Mesh original = make_plane(16, 16, 0.0, 0.0, 4.0, 4.0);
    const Mesh decimated = make_plane(4, 4, 0.0, 0.0, 4.0, 4.0);
    ASSERT_NE(original.faces.size(), decimated.faces.size());
    const Image source = wave_page(128);
    const std::vector<Image> out =
        texturing::transfer_texture_pages(decimated, original, {source}, 128);
    ASSERT_EQ(out.size(), 1U);
    const Diff d = compare(out[0], source, 0, 0, 128, 128, false);
    EXPECT_LE(d.mean, 3.0);
}

TEST(Texture, TransferReadsEverySourcePage) {
    // Source: x in [0,2]; the left half is page 0 (solid 50), the right half is
    // page 1 (solid 200), each with its own page-local [0,1] map.
    Mesh source = make_plane(8, 4, 0.0, 0.0, 2.0, 1.0);
    source.uv_page.assign(source.faces.size(), 0);
    for (std::size_t f = 0; f < source.faces.size(); ++f) {
        double cx = 0.0;
        for (int k = 0; k < 3; ++k) {
            cx += source.vertices[static_cast<std::size_t>(source.faces[f][k])].x() / 3.0;
        }
        source.uv_page[f] = cx < 1.0 ? 0 : 1;
    }
    // Page-local uvs: rebuild the pool per face corner.
    Mesh paged = source;
    paged.uvs.clear();
    for (std::size_t f = 0; f < source.faces.size(); ++f) {
        Eigen::Vector3i corner;
        for (int k = 0; k < 3; ++k) {
            const Eigen::Vector3d& p = source.vertices[static_cast<std::size_t>(source.faces[f][k])];
            const double u = source.uv_page[f] == 0 ? p.x() : p.x() - 1.0;
            corner[k] = static_cast<int>(paged.uvs.size());
            paged.uvs.emplace_back(static_cast<float>(u), static_cast<float>(p.y()));
        }
        paged.uv_faces[f] = corner;
    }
    Image left(32, 32, 3);
    Image right(32, 32, 3);
    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 32; ++x) {
            for (int c = 0; c < 3; ++c) {
                left.at(x, y, c) = 50;
                right.at(x, y, c) = 200;
            }
        }
    }
    const Mesh dest = make_plane(4, 2, 0.0, 0.0, 2.0, 1.0);
    const std::vector<Image> out = texturing::transfer_texture_pages(dest, paged, {left, right}, 128);
    ASSERT_EQ(out.size(), 1U);
    // Texels near the join at x = 64 blend; sample well inside each half.
    for (int y = 4; y < 124; ++y) {
        for (int c = 0; c < 3; ++c) {
            EXPECT_NEAR(static_cast<double>(out[0].at(20, y, c)), 50.0, 1.0);
            EXPECT_NEAR(static_cast<double>(out[0].at(100, y, c)), 200.0, 1.0);
        }
    }
}

TEST(Texture, TransferUvCopiesTheLayout) {
    Mesh source = make_plane(4, 4, 0.0, 0.0, 1.0, 1.0);
    Mesh dest = source;
    dest.uvs.clear();
    dest.uv_faces.clear();
    texturing::transfer_uv(dest, source);
    EXPECT_EQ(dest.uvs, source.uvs);
    EXPECT_EQ(dest.uv_faces, source.uv_faces);
}

TEST(Texture, TransferUvFaceCountMismatchThrows) {
    const Mesh source = make_plane(4, 4, 0.0, 0.0, 1.0, 1.0);
    Mesh dest = make_plane(2, 2, 0.0, 0.0, 1.0, 1.0);
    try {
        texturing::transfer_uv(dest, source);
        FAIL() << "expected ValueError";
    } catch (const ValueError& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("8"), std::string::npos);
        EXPECT_NE(message.find("32"), std::string::npos);
    }
}

TEST(Texture, TransferTaskFromAnotherModel) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    const Image source_page = wave_page(256);
    {
        ModelAsset& asset = chunk.add_model("source");
        asset.data = std::make_shared<Mesh>(make_plane(16, 16, 0.0, 0.0, 4.0, 4.0));
        asset.textures.push_back(source_page);
    }
    {
        ModelAsset& asset = chunk.add_model("target");
        asset.data = std::make_shared<Mesh>(make_plane(4, 4, 0.0, 0.0, 4.0, 4.0));
    }
    Params params = make_params(builtin_registry().require("BuildTexture"));
    params.set("texture_size", ParamValue{std::int64_t{256}});
    params.set("transfer_texture", ParamValue{true});
    run_task(builtin_registry(), document, "BuildTexture", params, Progress{});
    ASSERT_EQ(chunk.model_textures().size(), 1U);
    const Diff d = compare(chunk.model_textures()[0], source_page, 0, 0, 256, 256, false);
    EXPECT_LE(d.mean, 3.0);
}

// -- assigned images ----------------------------------------------------------

TEST(Texture, AssignedImageUnknownFaceRangeThrows) {
    const std::vector<std::pair<std::int32_t, std::string>> cameras = {{10, "left"}, {11, "right"}};
    Meta meta;
    meta.set("AssignImage/1-99", "10");
    EXPECT_THROW(texturing::parse_assigned_images(meta, 2, cameras), ValueError);
    Meta malformed;
    malformed.set("AssignImage/abc", "10");
    EXPECT_THROW(texturing::parse_assigned_images(malformed, 2, cameras), ValueError);
    Meta inverted;
    inverted.set("AssignImage/1-0", "10");
    EXPECT_THROW(texturing::parse_assigned_images(inverted, 2, cameras), ValueError);
    Meta unknown_camera;
    unknown_camera.set("AssignImage/0", "77");
    EXPECT_THROW(texturing::parse_assigned_images(unknown_camera, 2, cameras), ValueError);
    Meta fine;
    fine.set("AssignImage/0-1", "right");
    fine.set("other/key", "x");
    const auto parsed = texturing::parse_assigned_images(fine, 2, cameras);
    ASSERT_EQ(parsed.size(), 1U);
    EXPECT_EQ(parsed[0].first, 0);
    EXPECT_EQ(parsed[0].last, 1);
    EXPECT_EQ(parsed[0].camera_id, 11);
}

namespace {

texturing::TexView look_down(double eye_x, std::int32_t camera_id, const Image* image) {
    const Eigen::Vector3d eye(eye_x, 0.0, 4.0);
    const Eigen::Vector3d target(0.0, 0.0, 0.0);
    const Eigen::Vector3d fwd = (target - eye).normalized();
    const Eigen::Vector3d right = Eigen::Vector3d(0.0, 1.0, 0.0).cross(fwd).normalized();
    const Eigen::Vector3d down = fwd.cross(right).normalized();
    Eigen::Matrix3d R;
    R.row(0) = right.transpose();
    R.row(1) = down.transpose();
    R.row(2) = fwd.transpose();
    texturing::TexView v;
    v.camera_id = camera_id;
    v.image = image;
    v.calibration = Calibration::initial(CameraType::Frame, image->width(), image->height(), 180.0);
    v.R = R;
    v.t = -R * eye;
    return v;
}

Image solid(int w, int h, std::uint8_t r, std::uint8_t g, std::uint8_t b) {
    Image image(w, h, 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            image.at(x, y, 0) = r;
            image.at(x, y, 1) = g;
            image.at(x, y, 2) = b;
        }
    }
    return image;
}

}  // namespace

TEST(Texture, AssignedImageRespected) {
    const Image red = solid(200, 150, 220, 30, 30);
    const Image blue = solid(200, 150, 30, 30, 220);
    std::vector<texturing::TexView> views;
    views.push_back(look_down(0.5, 10, &red));
    views.push_back(look_down(-0.5, 11, &blue));

    const Mesh mesh = make_plane(1, 1, -1.0, -1.0, 2.0, 2.0);  // two faces
    ASSERT_EQ(mesh.faces.size(), 2U);
    texturing::FaceViews face_views;
    face_views.best = {0, 0};
    face_views.visible = {{0, 1}, {0, 1}};

    texturing::BakeOptions options;
    options.blending = texturing::BlendingMode::Mosaic;
    options.color_correction = false;
    options.dilation_px = 0;

    const Image before = texturing::bake_texture(mesh, views, face_views, 64, options);
    // Face 0 covers u >= v (lower right of the page), face 1 covers u < v.
    EXPECT_GT(before.at(48, 16, 0), 150);
    EXPECT_GT(before.at(16, 48, 0), 150);  // face 1 is red before the assignment

    Meta meta;
    meta.set("AssignImage/1", "11");
    const auto assignments = texturing::parse_assigned_images(
        meta, mesh.faces.size(), {{10, "a"}, {11, "b"}});
    texturing::apply_assigned_images(face_views, assignments, views);
    EXPECT_EQ(face_views.best[0], 0);
    EXPECT_EQ(face_views.best[1], 1);
    ASSERT_EQ(face_views.visible[1].size(), 1U);

    const Image after = texturing::bake_texture(mesh, views, face_views, 64, options);
    EXPECT_GT(after.at(48, 16, 0), 150);  // face 0 untouched
    EXPECT_LT(after.at(16, 48, 0), 100);  // face 1 now takes the blue camera
    EXPECT_GT(after.at(16, 48, 2), 150);
}

TEST(Texture, AssignedImageToDisabledCameraThrows) {
    const Image red = solid(200, 150, 220, 30, 30);
    std::vector<texturing::TexView> views;
    views.push_back(look_down(0.5, 10, &red));
    texturing::FaceViews face_views;
    face_views.best = {0, 0};
    face_views.visible = {{0}, {0}};
    const std::vector<texturing::FaceAssignment> assignments = {{0, 0, 11}};
    EXPECT_THROW(texturing::apply_assigned_images(face_views, assignments, views), ValueError);
}

}  // namespace alphashape
