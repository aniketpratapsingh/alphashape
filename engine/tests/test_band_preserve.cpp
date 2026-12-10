// Multiband (16-bit) bands preserved through the orthomosaic build and the
// raster export.
//
// The scene is a small synthetic nadir block: a flat ground at z = 0, a grid of
// cameras looking straight down, and a multiband TIFF per camera whose band
// values are a known function of the ground position. The orthomosaic is built
// with `multiband` set, exported with `bands=all`, and read back with our own
// reader; in a fully covered single-camera area the band DN must equal the
// source DN exactly (no 16->8 downcast anywhere).
//
// The default path (multiband=false) is checked to store no bands and to export
// the same 8-bit RGBA as before.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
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
#include "common/algorithm/ortho/build_orthomosaic_task.hpp"
#include "common/algorithm/raster/export_raster.hpp"
#include "common/algorithm/raster/raster_calculator.hpp"
#include "common/core/assets.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/tasks/registry.hpp"
#include "image/image.hpp"
#include "image/io/image_io.hpp"
#include "model/camera/calibration.hpp"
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
/// a band mix-up is visible, and a value that reaches 65535 in band 0 at the
/// far corner (the NoDowncast case).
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
            // Pixel centre in sensor coords -> a ray -> the ground at z = 0.
            const double u = static_cast<double>(col) + 0.5;
            const double v = static_cast<double>(row) + 0.5;
            const Eigen::Vector3d ray_cam((u - kWidth / 2.0) / kFocal,
                                          (v - kHeight / 2.0) / kFocal, 1.0);
            const Eigen::Vector3d ray_world = Rt * ray_cam;
            const Eigen::Vector3d centre = -Rt * t;
            // Intersect with z = 0: centre.z + s * ray.z = 0.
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
                // Scale the 16-bit DN down to 8 bits for the display image.
                const std::uint16_t dn = band_dn(c, x, y);
                image.at(col, row, c) = static_cast<std::uint8_t>(dn >> 8);
            }
        }
    }
    write_png(path, image);
}

/// A flat DEM (z = 0) over [x0, x0 + w] x [y1 - h, y1] at `cell` metres.
GeoRaster<float> flat_dem(double x0, double y1, int w, int h, double cell) {
    GeoRaster<float> dem;
    dem.grid.origin_x = x0;
    dem.grid.origin_y = y1;
    dem.grid.pixel_size_x = cell;
    dem.grid.pixel_size_y = cell;
    dem.grid.width = w;
    dem.grid.height = h;
    dem.channels = 1;
    dem.data.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), 0.0F);
    return dem;
}

/// A small nadir scene: ONE camera at 50 m over a flat ground. A single camera
/// means every covered cell is single-camera, so the band DN is the source DN
/// exactly (the mosaic blend has nothing to mix). With `multiband_source` the
/// photograph is a 4-band 16-bit TIFF; otherwise it is an ordinary RGB PNG that
/// the default 8-bit decode path reads. The chunk is unreferenced (local frame).
struct BandScene {
    Document document;
    Chunk* chunk = nullptr;
    fs::path dir;

    explicit BandScene(bool multiband_source) {
        dir = fs::path(platform::unique_temp_path("band_preserve_", ""));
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

        // One nadir camera at 50 m over the origin. Its 50 m footprint covers
        // the whole 40x40 m ground area.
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

        chunk->elevation().raster = flat_dem(-20.0, 20.0, 40, 40, 1.0);
        chunk->elevation().nodata = -32767.0F;
        chunk->elevation().source = "model";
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

/// The orthomosaic params for a multiband run: no colour correction, no hole
/// fill, so a fully covered cell is a single camera's exact DN.
std::vector<std::pair<std::string, ParamValue>> ortho_extra(bool multiband) {
    return {
        {"surface_data", ParamValue{std::string("elevation")}},
        {"blending_mode", ParamValue{std::string("mosaic")}},
        {"color_correction", ParamValue{std::string("none")}},
        {"fill_holes", ParamValue{false}},
        {"refine_seamlines", ParamValue{false}},
        // Pin the cell to the DEM's own 1 m so the grid is deterministic.
        {"resolution", ParamValue{1.0}},
        {"multiband", ParamValue{multiband}},
    };
}

}  // namespace

// ---------------------------------------------------------------------------
// BandPreserve: the 16-bit bands survive the build and the export
// ---------------------------------------------------------------------------

TEST(BandPreserve, Ortho16Bit) {
    BandScene scene(true);
    scene.run("BuildOrthomosaic", ortho_extra(true));

    const Orthomosaic& ortho = scene.chunk->orthomosaic();
    ASSERT_EQ(ortho.band_count(), kBands);
    ASSERT_EQ(ortho.bands.size(), static_cast<std::size_t>(kBands));
    for (const GeoRaster<std::uint16_t>& band : ortho.bands) {
        EXPECT_EQ(band.grid.width, ortho.raster.grid.width);
        EXPECT_EQ(band.grid.height, ortho.raster.grid.height);
        EXPECT_EQ(band.channels, 1);
    }

    // Export bands=all and read it back with our own reader.
    const std::string out = (scene.dir / "bands.tif").string();
    raster::RasterExportOptions options;
    options.path = out;
    options.bands = "all";
    raster::export_orthomosaic_asset(ortho, ortho.crs, options);

    const GeoRaster<std::uint16_t> stacked = read_geotiff_u16(out);
    ASSERT_EQ(stacked.channels, kBands);
    ASSERT_EQ(stacked.grid.width, ortho.raster.grid.width);
    ASSERT_EQ(stacked.grid.height, ortho.raster.grid.height);

    // In a fully covered single-camera area the band DN equals the source DN
    // exactly. The scene is a flat ground at z = 0, so the ground position of a
    // cell is its pixel centre; the source DN is band_dn() of that position.
    std::size_t compared = 0;
    for (int row = 0; row < stacked.grid.height; ++row) {
        for (int col = 0; col < stacked.grid.width; ++col) {
            if (ortho.raster.at(col, row, 3) != 255) {
                continue;
            }
            const Eigen::Vector2d c = stacked.grid.pixel_center(col, row);
            // Only the interior, away from the block border where a cell may be
            // blended from two cameras.
            if (c.x() < -15.0 || c.x() > 15.0 || c.y() < -15.0 || c.y() > 15.0) {
                continue;
            }
            for (int band = 0; band < kBands; ++band) {
                const std::uint16_t expected = band_dn(band, c.x(), c.y());
                const std::uint16_t got = stacked.at(col, row, band);
                // A single-camera cell is the source DN exactly; allow a small
                // tolerance for the bilinear read at a non-integer source pixel.
                EXPECT_NEAR(static_cast<double>(got), static_cast<double>(expected), 2.0)
                    << "band " << band << " at (" << col << "," << row << ")";
            }
            ++compared;
        }
    }
    EXPECT_GT(compared, 100U);
}

TEST(BandPreserve, NoDowncast) {
    BandScene scene(true);
    scene.run("BuildOrthomosaic", ortho_extra(true));
    const Orthomosaic& ortho = scene.chunk->orthomosaic();
    ASSERT_EQ(ortho.band_count(), kBands);

    // Band 0 reaches 65535 at the far corner. The stored band must keep a value
    // above 255 (an 8-bit downcast would cap it at 255).
    std::uint16_t max_value = 0;
    for (const std::uint16_t v : ortho.bands[0].data) {
        max_value = std::max(max_value, v);
    }
    EXPECT_GT(max_value, 60000U);

    // And the export keeps it: read the stacked file back and check the max.
    const std::string out = (scene.dir / "nodown.tif").string();
    raster::RasterExportOptions options;
    options.path = out;
    options.bands = "all";
    raster::export_orthomosaic_asset(ortho, ortho.crs, options);
    const GeoRaster<std::uint16_t> stacked = read_geotiff_u16(out);
    std::uint16_t exported_max = 0;
    for (int row = 0; row < stacked.grid.height; ++row) {
        for (int col = 0; col < stacked.grid.width; ++col) {
            exported_max = std::max(exported_max, stacked.at(col, row, 0));
        }
    }
    EXPECT_GT(exported_max, 60000U);
}

TEST(BandPreserve, DefaultUnchanged) {
    BandScene scene(false);
    scene.run("BuildOrthomosaic", ortho_extra(false));
    const Orthomosaic& ortho = scene.chunk->orthomosaic();
    // No bands stored on the default path.
    EXPECT_EQ(ortho.band_count(), 0);
    EXPECT_TRUE(ortho.bands.empty());

    // The default export is the 8-bit RGBA GeoTIFF, byte-identical to the
    // historical export of the same raster.
    const std::string out_default = (scene.dir / "default.tif").string();
    raster::RasterExportOptions options;
    options.path = out_default;
    raster::export_orthomosaic_asset(ortho, ortho.crs, options);

    const std::string out_legacy = (scene.dir / "legacy.tif").string();
    raster::RasterExportOptions legacy;
    legacy.path = out_legacy;
    raster::export_orthomosaic(ortho.raster, ortho.crs, legacy);

    const GeoRaster<std::uint8_t> a = read_geotiff_u8(out_default);
    const GeoRaster<std::uint8_t> b = read_geotiff_u8(out_legacy);
    ASSERT_EQ(a.data.size(), b.data.size());
    EXPECT_EQ(a.data, b.data);
}

// ---------------------------------------------------------------------------
// RasterExport: split bands and the index transform
// ---------------------------------------------------------------------------

TEST(RasterExport, SplitBands) {
    BandScene scene(true);
    scene.run("BuildOrthomosaic", ortho_extra(true));
    const Orthomosaic& ortho = scene.chunk->orthomosaic();
    ASSERT_EQ(ortho.band_count(), kBands);

    const std::string out = (scene.dir / "split.tif").string();
    raster::RasterExportOptions options;
    options.path = out;
    options.bands = "all";
    options.split_bands = true;
    raster::export_orthomosaic_asset(ortho, ortho.crs, options);

    // One file per band, each a single-band 16-bit raster that partitions the
    // bands: file b holds exactly band b of the orthomosaic.
    for (int b = 0; b < kBands; ++b) {
        const fs::path file = fs::path(out).parent_path() /
                              (fs::path(out).stem().string() + "_b" +
                               std::to_string(b + 1) + ".tif");
        ASSERT_TRUE(fs::exists(file)) << file.string();
        const GeoRaster<std::uint16_t> plane = read_geotiff_u16(file.string());
        EXPECT_EQ(plane.channels, 1);
        ASSERT_EQ(plane.data.size(), ortho.bands[static_cast<std::size_t>(b)].data.size());
        EXPECT_EQ(plane.data, ortho.bands[static_cast<std::size_t>(b)].data);
    }
}

TEST(RasterExport, IndexTransform) {
    BandScene scene(true);
    scene.run("BuildOrthomosaic", ortho_extra(true));
    const Orthomosaic& ortho = scene.chunk->orthomosaic();
    ASSERT_EQ(ortho.band_count(), kBands);

    // NDVI over bands 1 and 2 (1-based): (B1 - B2) / (B1 + B2).
    const std::string out = (scene.dir / "ndvi.tif").string();
    raster::RasterExportOptions options;
    options.path = out;
    options.bands = "all";
    options.transform = "index";
    options.transform_expression = "(B1 - B2) / (B1 + B2)";
    raster::export_orthomosaic_asset(ortho, ortho.crs, options);

    const GeoRaster<float> index = read_geotiff_float(out);
    ASSERT_EQ(index.channels, 1);

    // The same expression evaluated directly on the bands must match within
    // 1e-4 (the export writes float32).
    std::vector<GeoRaster<float>> planes(static_cast<std::size_t>(kBands));
    for (int b = 0; b < kBands; ++b) {
        planes[static_cast<std::size_t>(b)].grid = ortho.bands[static_cast<std::size_t>(b)].grid;
        planes[static_cast<std::size_t>(b)].channels = 1;
        planes[static_cast<std::size_t>(b)].data.resize(
            ortho.bands[static_cast<std::size_t>(b)].data.size());
        for (std::size_t i = 0; i < planes[static_cast<std::size_t>(b)].data.size(); ++i) {
            planes[static_cast<std::size_t>(b)].data[i] =
                static_cast<float>(ortho.bands[static_cast<std::size_t>(b)].data[i]);
        }
    }
    std::vector<const GeoRaster<float>*> band_ptrs;
    for (const GeoRaster<float>& plane : planes) {
        band_ptrs.push_back(&plane);
    }
    const GeoRaster<float> expected =
        evaluate_raster_expression("(B1 - B2) / (B1 + B2)", band_ptrs, planes[0].grid);

    std::size_t compared = 0;
    for (std::size_t i = 0; i < expected.data.size(); ++i) {
        const float e = expected.data[i];
        const float g = index.data[i];
        if (!std::isfinite(e)) {
            continue;
        }
        EXPECT_NEAR(static_cast<double>(g), static_cast<double>(e), 1e-4);
        ++compared;
    }
    EXPECT_GT(compared, 100U);
}

}  // namespace alphashape
