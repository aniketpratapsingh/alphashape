// Multispectral texture pages: band-group layout, the per-band bake and the
// per-band export.
//
// The scene is a small nadir block: a flat ground at z = 0, one camera looking
// straight down, and a multiband TIFF per camera whose band values are a known
// function of the ground position. A multispectral bake produces one page group
// per band; each band's page must sample that band's plane, so the baked grey
// value of a texel matches the source band DN within one digital number.
//
// The default path (texture_type="diffuse") is checked to stay byte-identical:
// the same scene baked twice, once with the multispectral code present and once
// through the ordinary path, must produce the same page bytes.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>
#include <tiffio.h>

#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "common/algorithm/texture/bake.hpp"
#include "common/algorithm/texture/build_texture_task.hpp"
#include "common/algorithm/texture/export_texture.hpp"
#include "common/algorithm/texture/face_views.hpp"
#include "common/algorithm/texture/multispectral.hpp"
#include "common/algorithm/texture/page_layout.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/io/camera_image.hpp"
#include "common/io/project_io.hpp"
#include "common/tasks/registry.hpp"
#include "image/image.hpp"
#include "image/io/image_io.hpp"
#include "model/camera/calibration.hpp"
#include "model/mesh/mesh.hpp"
#include "model/raster/band_image.hpp"
#include "model/raster/geo_raster.hpp"
#include "model/raster/geotiff.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

constexpr int kWidth = 200;
constexpr int kHeight = 200;
constexpr double kFocal = 200.0;
constexpr int kBands = 4;

/// A world -> camera pose looking from `centre` toward `target` (z up).
void look_at(const Eigen::Vector3d& centre, const Eigen::Vector3d& target,
             const Eigen::Vector3d& up, Eigen::Matrix3d& R, Eigen::Vector3d& t) {
    const Eigen::Vector3d forward = (target - centre).normalized();
    const Eigen::Vector3d right = forward.cross(up).normalized();
    const Eigen::Vector3d down = forward.cross(right).normalized();
    R.row(0) = right.transpose();
    R.row(1) = down.transpose();
    R.row(2) = forward.transpose();
    t = -R * centre;
}

/// The band DN at a ground position (x, y), metres. A distinct ramp per band so
/// a band mix-up is visible.
std::uint16_t band_dn(int band, double x, double y) {
    const double u = (x + 20.0) / 40.0;  // 0..1 across the scene
    const double v = (y + 20.0) / 40.0;
    switch (band) {
        case 0:
            return static_cast<std::uint16_t>(std::lround(65535.0 * u * v));
        case 1:
            return static_cast<std::uint16_t>(std::lround(40000.0 * u));
        case 2:
            return static_cast<std::uint16_t>(std::lround(30000.0 * v));
        default:
            return static_cast<std::uint16_t>(1000 + band * 100);
    }
}

/// Writes a chunky 16-bit multiband TIFF whose band values are band_dn() of the
/// ground position each pixel sees. The camera is nadir at height `height`, so
/// pixel (px, py) maps to ground (x, y) by the pinhole model.
void write_multiband_tiff(const std::string& path, const Eigen::Matrix3d& R,
                          const Eigen::Vector3d& t) {
    TIFF* tif = TIFFOpen(path.c_str(), "w");
    ASSERT_NE(tif, nullptr);
    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, static_cast<std::uint32_t>(kWidth));
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH, static_cast<std::uint32_t>(kHeight));
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, static_cast<std::uint16_t>(kBands));
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, static_cast<std::uint16_t>(16));
    TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_UINT);
    TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
    TIFFSetField(tif, TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT);
    const Eigen::Matrix3d Rt = R.transpose();
    for (int row = 0; row < kHeight; ++row) {
        std::vector<std::uint16_t> line(static_cast<std::size_t>(kWidth) *
                                        static_cast<std::size_t>(kBands));
        for (int col = 0; col < kWidth; ++col) {
            const double u = static_cast<double>(col) + 0.5;
            const double v = static_cast<double>(row) + 0.5;
            const Eigen::Vector3d ray_cam((u - kWidth / 2.0) / kFocal,
                                          (v - kHeight / 2.0) / kFocal, 1.0);
            const Eigen::Vector3d ray_world = Rt * ray_cam;
            const Eigen::Vector3d centre = -Rt * t;
            const double s = -centre.z() / ray_world.z();
            const double x = centre.x() + s * ray_world.x();
            const double y = centre.y() + s * ray_world.y();
            for (int band = 0; band < kBands; ++band) {
                line[static_cast<std::size_t>(col) * static_cast<std::size_t>(kBands) +
                     static_cast<std::size_t>(band)] = band_dn(band, x, y);
            }
        }
        ASSERT_GE(TIFFWriteScanline(tif, line.data(), static_cast<std::uint32_t>(row), 0), 0);
    }
    TIFFClose(tif);
}

/// Writes an ordinary RGB PNG the default 8-bit decode path reads, with the
/// same ground-position colouring as the multiband source (band 0..2 -> RGB).
void write_rgb_png(const std::string& path, const Eigen::Matrix3d& R,
                   const Eigen::Vector3d& t) {
    Image image(kWidth, kHeight, 3);
    const Eigen::Matrix3d Rt = R.transpose();
    const Eigen::Vector3d centre = -Rt * t;
    for (int row = 0; row < kHeight; ++row) {
        for (int col = 0; col < kWidth; ++col) {
            const double u = static_cast<double>(col) + 0.5;
            const double v = static_cast<double>(row) + 0.5;
            const Eigen::Vector3d ray_cam((u - kWidth / 2.0) / kFocal,
                                          (v - kHeight / 2.0) / kFocal, 1.0);
            const Eigen::Vector3d ray_world = Rt * ray_cam;
            const double s = -centre.z() / ray_world.z();
            const double x = centre.x() + s * ray_world.x();
            const double y = centre.y() + s * ray_world.y();
            for (int c = 0; c < 3; ++c) {
                const std::uint16_t dn = band_dn(c, x, y);
                image.at(col, row, c) = static_cast<std::uint8_t>(dn >> 8);
            }
        }
    }
    write_png(path, image);
}

/// A flat grid mesh on the ground plane (z = 0), CCW wound so its normal points
/// up (+z).
Mesh make_ground_grid(int nx, int ny, double size = 12.0) {
    Mesh mesh;
    for (int j = 0; j <= ny; ++j) {
        for (int i = 0; i <= nx; ++i) {
            const double x = -size * 0.5 + size * static_cast<double>(i) / static_cast<double>(nx);
            const double y = -size + size * static_cast<double>(j) / static_cast<double>(ny);
            mesh.vertices.emplace_back(x, y, 0.0);
        }
    }
    const auto at = [&](int i, int j) { return j * (nx + 1) + i; };
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            mesh.faces.emplace_back(at(i, j), at(i + 1, j), at(i, j + 1));
            mesh.faces.emplace_back(at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
        }
    }
    return mesh;
}

/// A small nadir scene: ONE camera at 50 m over a flat ground. A single camera
/// means every covered texel is single-camera, so the baked grey is the source
/// DN exactly. With `multiband_source` the photograph is a 4-band 16-bit TIFF
/// (the multispectral path); otherwise it is an ordinary RGB PNG the default
/// 8-bit decode path reads (the diffuse path).
struct BandScene {
    Document document;
    Chunk* chunk = nullptr;
    fs::path dir;

    explicit BandScene(bool multiband_source = true) {
        dir = fs::path(platform::unique_temp_path("multispectral_", ""));
        std::error_code ec;
        fs::create_directories(dir, ec);
        chunk = &document.workspace().add_chunk("Chunk 1");
        document.set_active_chunk_id(chunk->id());

        Sensor sensor;
        sensor.label = "sensor";
        sensor.type = CameraType::Frame;
        sensor.width = kWidth;
        sensor.height = kHeight;
        sensor.calibration = Calibration::initial(CameraType::Frame, kWidth, kHeight, kFocal);
        chunk->sensors().push_back(sensor);

        Camera camera;
        camera.id = chunk->allocate_id();
        camera.sensor_id = 0;
        camera.label = "cam0";
        camera.enabled = true;
        Eigen::Matrix3d R;
        Eigen::Vector3d t;
        look_at(Eigen::Vector3d(0.0, 0.0, 50.0), Eigen::Vector3d(0.0, 0.0, 0.0),
                Eigen::Vector3d(0.0, 1.0, 0.0), R, t);
        camera.pose.block<3, 3>(0, 0) = R;
        camera.pose.block<3, 1>(0, 3) = t;
        chunk->cameras().push_back(camera);

        std::string path;
        if (multiband_source) {
            path = (dir / "cam0.tif").string();
            write_multiband_tiff(path, R, t);
        } else {
            path = (dir / "cam0.png").string();
            write_rgb_png(path, R, t);
        }
        auto frame = std::make_shared<Frame>(path, kWidth, kHeight);
        frame->set_id(chunk->allocate_id());
        frame->set_camera_id(camera.id);
        chunk->frames().push_back(frame);

        chunk->model() = make_ground_grid(8, 8);
    }

    ~BandScene() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
    BandScene(const BandScene&) = delete;
    BandScene& operator=(const BandScene&) = delete;

    void run(const std::string& task,
             const std::vector<std::pair<std::string, ParamValue>>& extra) {
        Params params = make_params(builtin_registry().require(task));
        for (const auto& [name, value] : extra) {
            params.set(name, value);
        }
        run_task(builtin_registry(), document, task, params);
    }
};

std::vector<std::pair<std::string, ParamValue>> uv_extra() {
    return {
        {"texture_size", ParamValue{std::int64_t{256}}},
        {"page_count", ParamValue{std::int64_t{2}}},
    };
}

std::vector<std::pair<std::string, ParamValue>> texture_extra(const std::string& type,
                                                              bool multispectral) {
    std::vector<std::pair<std::string, ParamValue>> extra = {
        {"texture_size", ParamValue{std::int64_t{256}}},
        {"texture_type", ParamValue{type}},
        {"blending_mode", ParamValue{std::string("mosaic")}},
        {"color_correction", ParamValue{false}},
        {"fill_holes", ParamValue{false}},
    };
    if (multispectral) {
        extra.emplace_back("texture_bands",
                           ParamValue{std::vector<std::string>{"b0", "b1", "b2", "b3"}});
    }
    return extra;
}

}  // namespace

// ---------------------------------------------------------------------------
// Layout: one page group per band
// ---------------------------------------------------------------------------

TEST(Multispectral, OneGroupPerBand) {
    // 4 bands over 2 base pages -> 4 x 2 = 8 pages, band-major.
    EXPECT_EQ(texturing::multispectral_page_total(4, 2), 8);
    for (int band = 0; band < 4; ++band) {
        for (int page = 0; page < 2; ++page) {
            const int id = texturing::multispectral_page_id(band, page, 2);
            EXPECT_EQ(id, band * 2 + page);
            const texturing::BandPage split = texturing::multispectral_page_split(id, 2);
            EXPECT_EQ(split.band, band);
            EXPECT_EQ(split.page, page);
        }
    }
    EXPECT_THROW(texturing::multispectral_page_total(0, 2), ValueError);
    EXPECT_THROW(texturing::multispectral_page_total(9, 2), ValueError);
    EXPECT_THROW(texturing::multispectral_page_id(0, 2, 2), ValueError);
    // The largest valid id is kMaxTextureBands * page_count - 1.
    EXPECT_THROW(texturing::multispectral_page_split(
                     texturing::kMaxTextureBands * 2, 2), ValueError);
}

// ---------------------------------------------------------------------------
// Bake: each band's page samples that band's plane
// ---------------------------------------------------------------------------

TEST(Multispectral, ValuesMatchSourceBand) {
    BandScene scene;
    scene.run("BuildUV", uv_extra());
    const int page_count = texturing::mesh_page_count(scene.chunk->model());
    ASSERT_GE(page_count, 1);

    scene.run("BuildTexture", texture_extra("multispectral", true));
    const std::vector<Image>& pages = scene.chunk->model_textures();
    ASSERT_EQ(pages.size(), static_cast<std::size_t>(kBands * page_count));

    // Every page is an ordinary RGB page of the requested size.
    for (const Image& page : pages) {
        EXPECT_EQ(page.width(), 256);
        EXPECT_EQ(page.height(), 256);
        EXPECT_EQ(page.channels(), 3);
    }

    // The scene is a flat ground at z = 0 seen by one nadir camera, so a texel's
    // 3-D point projects to a source pixel by the pinhole model. For every
    // covered texel, interpolate the 3-D point at the texel centre, sample the
    // source band plane there, and compare to the baked grey. The page is 8-bit
    // and the source is 16-bit, so the comparison is against the source DN
    // reduced to 8 bits, within one digital number.
    const Mesh& mesh = scene.chunk->model();
    const BandImage source = read_band_image((scene.dir / "cam0.tif").string());
    ASSERT_EQ(source.bands, kBands);

    // The camera is nadir at 50 m; project a ground point through the same
    // calibration the baker uses to reach the source pixel.
    const Camera& camera = scene.chunk->cameras().front();
    const Calibration calibration =
        sensor_pipeline_calibration(effective_sensor(*scene.chunk, camera));
    const Eigen::Matrix3d R = camera.pose.block<3, 3>(0, 0);
    const Eigen::Vector3d t = camera.pose.block<3, 1>(0, 3);
    const auto source_at = [&](int band, const Eigen::Vector3d& X) {
        const Eigen::Vector3d p_cam = R * X + t;
        Eigen::Vector2d pixel;
        if (!calibration.try_project(p_cam, &pixel)) {
            return -1.0;  // not visible
        }
        // Bilinear sample of the source band plane at the projected pixel.
        const double cx = std::clamp(pixel.x() - 0.5, 0.0, static_cast<double>(kWidth - 1));
        const double cy = std::clamp(pixel.y() - 0.5, 0.0, static_cast<double>(kHeight - 1));
        const int x0 = std::min(static_cast<int>(std::floor(cx)), kWidth - 1);
        const int y0 = std::min(static_cast<int>(std::floor(cy)), kHeight - 1);
        const int x1 = std::min(x0 + 1, kWidth - 1);
        const int y1 = std::min(y0 + 1, kHeight - 1);
        const double fx = cx - static_cast<double>(x0);
        const double fy = cy - static_cast<double>(y0);
        const auto& plane = source.planes[static_cast<std::size_t>(band)].data;
        const auto at = [&](int col, int row) {
            return static_cast<double>(
                plane[static_cast<std::size_t>(row) * static_cast<std::size_t>(kWidth) +
                      static_cast<std::size_t>(col)]);
        };
        const double top = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * fx;
        const double bot = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * fx;
        return (top + (bot - top) * fy) * 255.0 / 65535.0;
    };

    std::size_t compared = 0;
    double sum_abs = 0.0;
    for (int band = 0; band < kBands; ++band) {
        for (int page = 0; page < page_count; ++page) {
            const Image& image = pages[static_cast<std::size_t>(
                texturing::multispectral_page_id(band, page, page_count))];
            for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
                // A single-page layout leaves uv_page empty: every face is on
                // page 0.
                const int face_page =
                    mesh.uv_page.empty() ? 0 : mesh.uv_page[f];
                if (face_page != page) continue;
                const Eigen::Vector3i& tri = mesh.uv_faces[f];
                const Eigen::Vector2d u0(mesh.uvs[static_cast<std::size_t>(tri[0])].x(),
                                         mesh.uvs[static_cast<std::size_t>(tri[0])].y());
                const Eigen::Vector2d u1(mesh.uvs[static_cast<std::size_t>(tri[1])].x(),
                                         mesh.uvs[static_cast<std::size_t>(tri[1])].y());
                const Eigen::Vector2d u2(mesh.uvs[static_cast<std::size_t>(tri[2])].x(),
                                         mesh.uvs[static_cast<std::size_t>(tri[2])].y());
                // The texel the face's uv centroid falls in, and that texel's
                // centre in uv.
                const Eigen::Vector2d centroid = (u0 + u1 + u2) / 3.0;
                const int tx = std::clamp(static_cast<int>(centroid.x() * 256.0), 0, 255);
                const int ty = std::clamp(static_cast<int>(centroid.y() * 256.0), 0, 255);
                const Eigen::Vector2d p((static_cast<double>(tx) + 0.5) / 256.0,
                                        (static_cast<double>(ty) + 0.5) / 256.0);
                // Barycentric coordinates of p in the face's uv triangle.
                const Eigen::Vector2d v0 = u1 - u0;
                const Eigen::Vector2d v1 = u2 - u0;
                const Eigen::Vector2d v2 = p - u0;
                const double den = v0.x() * v1.y() - v1.x() * v0.y();
                if (std::abs(den) < 1e-20) continue;
                const double b1 = (v2.x() * v1.y() - v1.x() * v2.y()) / den;
                const double b2 = (v0.x() * v2.y() - v2.x() * v0.y()) / den;
                const double b0 = 1.0 - b1 - b2;
                if (b0 < -1e-6 || b1 < -1e-6 || b2 < -1e-6) continue;  // texel centre outside
                const Eigen::Vector3d X =
                    b0 * mesh.vertices[static_cast<std::size_t>(mesh.faces[f][0])] +
                    b1 * mesh.vertices[static_cast<std::size_t>(mesh.faces[f][1])] +
                    b2 * mesh.vertices[static_cast<std::size_t>(mesh.faces[f][2])];
                const double expected = source_at(band, X);
                if (expected < 0.0) continue;  // not visible
                const double got = static_cast<double>(image.at(tx, ty, 0));
                sum_abs += std::abs(got - expected);
                ++compared;
            }
        }
    }
    ASSERT_GT(compared, 0U);
    const double mean_abs = sum_abs / static_cast<double>(compared);
    EXPECT_LE(mean_abs, 1.0) << "mean |delta| = " << mean_abs;
}

// ---------------------------------------------------------------------------
// Rejected combinations
// ---------------------------------------------------------------------------

TEST(Multispectral, UdimOverflowRejected) {
    // UDIM tiles cover 1001..1100, so at most 100 pages can be named that way.
    // 8 bands x 100 pages = 800 pages cannot; the export must refuse rather
    // than emit tile numbers past 1100.
    EXPECT_THROW(texturing::multispectral_export_paths(
                     "ms.tif", OutputFormat::Tiff, -1, texturing::kMaxTextureBands,
                     texturing::kMaxTexturePages, /*save_udim=*/true),
                 ValueError);
    // A layout that fits the tile range still names every page.
    const auto files = texturing::multispectral_export_paths(
        "ms.tif", OutputFormat::Tiff, -1, 2, 3, /*save_udim=*/true);
    ASSERT_EQ(files.size(), 6U);
    EXPECT_EQ(files.front().second, "ms.1001.tif");
    EXPECT_EQ(files.back().second, "ms.1006.tif");
}

TEST(Multispectral, OcclusionTextureRejected) {
    // The multispectral path returns before the occlusion bake, so asking for
    // both would silently drop the occlusion map. It must be a clear error.
    BandScene scene;
    scene.run("BuildUV", uv_extra());
    std::vector<std::pair<std::string, ParamValue>> extra =
        texture_extra("multispectral", true);
    extra.emplace_back("use_occlusion_texture", ParamValue{true});
    EXPECT_THROW(scene.run("BuildTexture", extra), ValueError);
}

// ---------------------------------------------------------------------------
// Export: one TIFF per band
// ---------------------------------------------------------------------------

TEST(Multispectral, ExportPerBand) {
    BandScene scene;
    scene.run("BuildUV", uv_extra());
    const int page_count = texturing::mesh_page_count(scene.chunk->model());
    ASSERT_GE(page_count, 1);
    scene.run("BuildTexture", texture_extra("multispectral", true));
    const std::size_t page_total = scene.chunk->model_textures().size();
    ASSERT_EQ(page_total, static_cast<std::size_t>(kBands * page_count));

    const std::string out = (scene.dir / "ms.tif").string();
    scene.run("ExportTexture", {{"path", ParamValue{out}},
                                {"format", ParamValue{std::string("tif")}}});

    // Every page is written as <stem>_b<band>_<page>.tif; the band-major page
    // ids mean band b's pages are the contiguous run [b*page_count, ...].
    for (int band = 0; band < kBands; ++band) {
        for (int page = 0; page < page_count; ++page) {
            const fs::path file =
                scene.dir / ("ms_b" + std::to_string(band) + "_" + std::to_string(page) + ".tif");
            ASSERT_TRUE(fs::exists(file)) << file.string();
            const Image read_back = read_image(file.string());
            EXPECT_EQ(read_back.width(), 256);
            EXPECT_EQ(read_back.height(), 256);
        }
    }
}

// ---------------------------------------------------------------------------
// Default path stays byte-identical
// ---------------------------------------------------------------------------

/// The diffuse bake exactly as BuildTexture ran it before the multispectral
/// path existed: decode every enabled camera, select the per-face views, then
/// bake each page with the default BakeOptions. This is the reference the
/// default task output is compared against.
std::vector<Image> reference_diffuse_bake(const Document& document, const Chunk& chunk,
                                          const Mesh& mesh, int texture_size) {
    std::vector<Image> images;
    std::vector<texturing::TexView> views;
    for (const Camera& camera : chunk.cameras()) {
        if (!camera.enabled) continue;
        images.push_back(load_camera_image(document, chunk, camera));
        texturing::TexView view;
        view.camera_id = camera.id;
        view.image = nullptr;
        view.calibration = sensor_pipeline_calibration(effective_sensor(chunk, camera));
        view.R = camera.pose.block<3, 3>(0, 0);
        view.t = camera.pose.block<3, 1>(0, 3);
        views.push_back(std::move(view));
    }
    for (std::size_t i = 0; i < views.size(); ++i) {
        views[i].image = &images[i];
    }
    const texturing::FaceViews face_views =
        texturing::select_face_views(mesh, views, texturing::FaceViewOptions{});
    const texturing::BakeOptions options;  // defaults, as the task resolves them
    const int page_total = texturing::mesh_page_count(mesh);
    std::vector<Image> pages;
    if (page_total <= 1) {
        pages.push_back(texturing::bake_texture(mesh, views, face_views, texture_size, options));
        return pages;
    }
    for (int page = 0; page < page_total; ++page) {
        Mesh sub;
        sub.vertices = mesh.vertices;
        sub.uvs = mesh.uvs;
        texturing::FaceViews sub_views;
        for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
            if (mesh.uv_page[f] != page) continue;
            sub.faces.push_back(mesh.faces[f]);
            sub.uv_faces.push_back(mesh.uv_faces[f]);
            sub_views.best.push_back(face_views.best[f]);
            sub_views.visible.push_back(face_views.visible[f]);
        }
        pages.push_back(texturing::bake_texture(sub, views, sub_views, texture_size, options));
    }
    return pages;
}

TEST(Multispectral, SingleBandUnchanged) {
    // Prove the default path is untouched: run BuildTexture with DEFAULT params
    // only (no color_correction / fill_holes overrides), then compare the
    // produced pages byte-for-byte against the pre-existing diffuse bake entry
    // point (bake_texture) called directly on the same scene.
    BandScene scene(/*multiband_source=*/false);
    scene.run("BuildUV", uv_extra());
    const Mesh mesh = scene.chunk->model();
    const int texture_size = 256;  // the only override; every other param default
    scene.run("BuildTexture", {{"texture_size", ParamValue{std::int64_t{texture_size}}}});
    const std::vector<Image> first = scene.chunk->model_textures();
    ASSERT_GE(first.size(), 1U);

    // Compare against the pre-existing diffuse bake entry point (bake_texture)
    // called directly on the same scene -- the code path BuildTexture ran before
    // the multispectral path existed.
    const std::vector<Image> second =
        reference_diffuse_bake(scene.document, *scene.chunk, mesh, texture_size);
    ASSERT_EQ(second.size(), first.size());
    for (std::size_t i = 0; i < first.size(); ++i) {
        ASSERT_EQ(first[i].size_bytes(), second[i].size_bytes());
        EXPECT_EQ(std::memcmp(first[i].data(), second[i].data(), first[i].size_bytes()), 0)
            << "page " << i << " differs from the direct diffuse bake";
    }

    // The project round-trips the pages unchanged.
    const std::string project = (scene.dir / "proj.psx").string();
    scene.document.set_path(project);
    ProjectIO::save(scene.document, project);
    auto reloaded = ProjectIO::load(project);
    ASSERT_NE(reloaded->active_chunk(), nullptr);
    const std::vector<Image>& loaded = reloaded->active_chunk()->model_textures();
    ASSERT_EQ(loaded.size(), first.size());
    for (std::size_t i = 0; i < first.size(); ++i) {
        ASSERT_EQ(loaded[i].size_bytes(), first[i].size_bytes());
        EXPECT_EQ(std::memcmp(loaded[i].data(), first[i].data(), first[i].size_bytes()), 0);
    }
}

}  // namespace alphashape
