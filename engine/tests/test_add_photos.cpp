// Tests for AddPhotos: importing image files into a chunk as sensors, cameras
// and frames.
//
// The camera fixtures are JPEGs with real EXIF, so every expected value in this
// file is recomputed from read_exif/read_image_info rather than hard-coded —
// that is what keeps the tests honest when the fixtures are regenerated. The
// one exception is the fallback focal-length constant, which is ours.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "common/algorithm/photos/add_photos_task.hpp"
#include "common/algorithm/photos/focal_prior.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/io/project_io.hpp"
#include "common/tasks/registry.hpp"
#include "image/image.hpp"
#include "image/io/exif.hpp"
#include "image/io/image_io.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

#ifdef ALPHASHAPE_DATA_DIR
const fs::path kDataDir = ALPHASHAPE_DATA_DIR;
#else
// tests/test_add_photos.cpp -> the repository root is two levels up.
const fs::path kDataDir = fs::path(__FILE__).parent_path().parent_path() / "data";
#endif

std::string fixture(const std::string& name) { return (kDataDir / name).string(); }

/// A document with one active chunk, ready for AddPhotos.
Document document_with_chunk() {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    return document;
}

/// Run AddPhotos with the given file names and default parameters.
void add_photos(Document& document, const std::vector<std::string>& filenames) {
    Params params = make_params(builtin_registry().require("AddPhotos"));
    params.set("filenames", ParamValue{filenames});
    run_task(builtin_registry(), document, "AddPhotos", params);
}

/// A unique scratch directory, removed on teardown. The pid and the gtest
/// random seed keep two test processes from picking the same name.
class ScopedTempDir {
public:
    ScopedTempDir() {
        const std::string name =
            "alphashape_add_photos_" + std::to_string(platform::process_id()) + "_" +
            std::to_string(::testing::UnitTest::GetInstance()->random_seed()) + "_" +
            std::to_string(counter_++);
        dir_ = (fs::temp_directory_path() / name).string();
        std::error_code ec;
        fs::remove_all(dir_, ec);
        fs::create_directories(dir_, ec);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }
    const std::string& dir() const { return dir_; }
    std::string path(const std::string& relative) const {
        return (fs::path(dir_) / relative).string();
    }

private:
    static int counter_;
    std::string dir_;
};
int ScopedTempDir::counter_ = 0;

/// A tiny valid PNG at `path`; the importer only needs a header plus EXIF, and
/// a plain PNG has no EXIF, so the camera gets the fallback focal length.
void write_test_png(const std::string& path) {
    std::error_code ec;
    fs::create_directories(fs::path(path).parent_path(), ec);
    const Image image(4, 3, 1);
    write_png(path, image);
}

/// The focal length in pixels the task must produce, recomputed here from the
/// same inputs so the test is a check of the formula and not of a literal.
double expected_focal_pixels(const std::string& path) {
    const ImageInfo info = read_image_info(path);
    const ExifData exif = read_exif(path);
    std::optional<double> pixel_size = exif.pixel_size_um();
    if (pixel_size.has_value() && exif.pixel_x_dimension.has_value() &&
        *exif.pixel_x_dimension != info.width) {
        *pixel_size *= static_cast<double>(*exif.pixel_x_dimension) /
                       static_cast<double>(info.width);
    }
    if (exif.focal_length_mm.has_value() && *exif.focal_length_mm > 0.0 &&
        pixel_size.has_value() && *pixel_size > 0.0) {
        return *exif.focal_length_mm * 1000.0 / *pixel_size;
    }
    if (exif.focal_length_35mm.has_value() && *exif.focal_length_35mm > 0.0) {
        return *exif.focal_length_35mm *
               std::hypot(static_cast<double>(info.width), static_cast<double>(info.height)) /
               std::hypot(36.0, 24.0);
    }
    return 1.2 * static_cast<double>(std::max(info.width, info.height));
}

/// The position of the camera whose label matches, or npos.
std::size_t camera_index_for_label(const Chunk& chunk, const std::string& label) {
    const auto& cameras = chunk.cameras();
    for (std::size_t i = 0; i < cameras.size(); ++i) {
        if (cameras[i].label == label) {
            return i;
        }
    }
    return std::string::npos;
}

/// Copy a fixture to `dest` byte-for-byte.
void copy_file(const std::string& from, const std::string& dest) {
    std::ifstream in(from, std::ios::binary);
    ASSERT_TRUE(in) << "cannot open " << from;
    std::ofstream out(dest, std::ios::binary);
    ASSERT_TRUE(out) << "cannot write " << dest;
    out << in.rdbuf();
}

TEST(AddPhotos, GroupsThreeCameraFixturesIntoTwoSensors) {
    Document document = document_with_chunk();
    add_photos(document, {fixture("cam_a1.jpg"), fixture("cam_a2.jpg"), fixture("cam_b1.jpg")});

    Chunk& chunk = *document.active_chunk();
    ASSERT_EQ(chunk.sensors().size(), 2U);
    ASSERT_EQ(chunk.cameras().size(), 3U);
    ASSERT_EQ(chunk.frames().size(), 3U);

    const std::size_t a1 = camera_index_for_label(chunk, "cam_a1");
    const std::size_t a2 = camera_index_for_label(chunk, "cam_a2");
    const std::size_t b1 = camera_index_for_label(chunk, "cam_b1");
    ASSERT_NE(a1, std::string::npos);
    ASSERT_NE(a2, std::string::npos);
    ASSERT_NE(b1, std::string::npos);
    EXPECT_EQ(chunk.cameras()[a1].sensor_id, chunk.cameras()[a2].sensor_id);
    EXPECT_NE(chunk.cameras()[a1].sensor_id, chunk.cameras()[b1].sensor_id);
    // Sensor ids are indices into chunk.sensors(), so both must be in range.
    for (const Camera& camera : chunk.cameras()) {
        EXPECT_GE(camera.sensor_id, 0);
        EXPECT_LT(camera.sensor_id, static_cast<std::int32_t>(chunk.sensors().size()));
    }
}

TEST(AddPhotos, SensorKeepsSerialOnlyWhenEveryBodyAgrees) {
    const ExifData a1 = read_exif(fixture("cam_a1.jpg"));
    const ExifData a2 = read_exif(fixture("cam_a2.jpg"));
    ASSERT_TRUE(a1.body_serial.has_value());
    ASSERT_TRUE(a2.body_serial.has_value());
    ASSERT_NE(*a1.body_serial, *a2.body_serial);  // fixture premise: two bodies

    Document single = document_with_chunk();
    add_photos(single, {fixture("cam_a1.jpg")});
    EXPECT_EQ(single.active_chunk()->sensors().front().serial, *a1.body_serial);

    Document mixed = document_with_chunk();
    add_photos(mixed, {fixture("cam_a1.jpg"), fixture("cam_a2.jpg")});
    ASSERT_EQ(mixed.active_chunk()->sensors().size(), 1U);
    EXPECT_TRUE(mixed.active_chunk()->sensors().front().serial.empty());
}

TEST(AddPhotos, FocalPlaneRouteProducesTheExpectedFocalLength) {
    Document document = document_with_chunk();
    add_photos(document, {fixture("cam_a1.jpg")});

    Chunk& chunk = *document.active_chunk();
    ASSERT_EQ(chunk.sensors().size(), 1U);
    const Sensor& sensor = chunk.sensors().front();
    EXPECT_DOUBLE_EQ(sensor.calibration.f, expected_focal_pixels(fixture("cam_a1.jpg")));
    // Sanity: this fixture does have a focal-plane resolution, so the route is
    // the metric one and not the fallback.
    EXPECT_TRUE(read_exif(fixture("cam_a1.jpg")).pixel_size_um().has_value());
    EXPECT_EQ(chunk.cameras().front().meta.find("image/focal_estimated"), nullptr);
}

TEST(AddPhotos, ThirtyFiveMillimetreRouteProducesTheExpectedFocalLength) {
    Document document = document_with_chunk();
    add_photos(document, {fixture("cam_b1.jpg")});

    Chunk& chunk = *document.active_chunk();
    ASSERT_EQ(chunk.sensors().size(), 1U);
    const Sensor& sensor = chunk.sensors().front();
    EXPECT_DOUBLE_EQ(sensor.calibration.f, expected_focal_pixels(fixture("cam_b1.jpg")));
    // The 35 mm route is the one that must fire: no focal-plane resolution.
    EXPECT_FALSE(read_exif(fixture("cam_b1.jpg")).pixel_size_um().has_value());
    EXPECT_TRUE(read_exif(fixture("cam_b1.jpg")).focal_length_35mm.has_value());
}

TEST(AddPhotos, FallbackRouteUsesTheDefaultConstantAndUnknownLabel) {
    Document document = document_with_chunk();
    add_photos(document, {fixture("grey.png")});

    Chunk& chunk = *document.active_chunk();
    ASSERT_EQ(chunk.sensors().size(), 1U);
    const Sensor& sensor = chunk.sensors().front();
    const ImageInfo info = read_image_info(fixture("grey.png"));
    EXPECT_DOUBLE_EQ(sensor.calibration.f,
                     1.2 * static_cast<double>(std::max(info.width, info.height)));
    EXPECT_EQ(sensor.label, "Unknown");
    EXPECT_EQ(sensor.pixel_size_um, 0.0);
    EXPECT_EQ(sensor.focal_length_mm, 0.0);
    ASSERT_EQ(chunk.cameras().size(), 1U);
    const std::string* estimated = chunk.cameras().front().meta.find("image/focal_estimated");
    ASSERT_NE(estimated, nullptr) << "the fallback focal must be marked as estimated";
    EXPECT_EQ(*estimated, "1");
}

// A compact camera can write a focal length in millimetres and nothing else:
// no FocalPlaneXResolution/Unit and no FocalLengthIn35mmFilm. The Sony
// DSC-WX220 does exactly this. Without the sensor-width table the initial
// focal is 1.2 * 4896 = 5875.2 px, about 60% longer than the lens's true
// ~3530 px (1/2.3" sensor, 6.17 mm wide), and alignment starves on a single
// flight line. The table route must convert the EXIF focal length instead.
TEST(FocalPrior, SensorWidthTableCoversFocalOnlyExif) {
    ExifData exif;
    exif.make = "SONY";
    exif.model = "DSC-WX220";
    exif.focal_length_mm = 4.45;
    exif.pixel_x_dimension = 4896;
    exif.pixel_y_dimension = 3672;
    ASSERT_FALSE(exif.pixel_size_um().has_value());
    ASSERT_FALSE(exif.focal_length_35mm.has_value());

    const FocalPrior prior = initial_focal_prior(exif, 4896, 3672);
    EXPECT_EQ(prior.source, FocalPriorSource::SensorDatabase);
    EXPECT_NEAR(prior.focal_pixels, 4.45 * 4896.0 / 6.17, 1e-6);
    EXPECT_NEAR(prior.pixel_size_um, 6170.0 / 4896.0, 1e-9);
    EXPECT_TRUE(prior.estimated()) << "a nominal sensor width is still a guess";
    // The 35mm-equivalent reading of the same lens (25 mm on a 36x24 frame)
    // agrees with the table within a couple of percent.
    EXPECT_NEAR(prior.focal_pixels, 25.0 * std::hypot(4896.0, 3672.0) / std::hypot(36.0, 24.0),
                0.03 * prior.focal_pixels);
}

TEST(FocalPrior, ExifRoutesOutrankTheSensorWidthTable) {
    ExifData exif;
    exif.model = "DSC-WX220";
    exif.focal_length_mm = 4.45;
    // Focal plane data present: route 1 wins and keeps its metric pitch.
    exif.focal_plane_x_resolution = 20160.0;  // pixels per inch -> 1.26 um pitch
    exif.focal_plane_resolution_unit = 2;
    FocalPrior prior = initial_focal_prior(exif, 4896, 3672);
    EXPECT_EQ(prior.source, FocalPriorSource::FocalPlane);
    EXPECT_FALSE(prior.estimated());
    EXPECT_NEAR(prior.focal_pixels, 4.45 * 20160.0 / 25.4, 1e-6);
    // Without the pitch, a 35mm equivalent outranks the table.
    exif.focal_plane_x_resolution.reset();
    exif.focal_plane_resolution_unit.reset();
    exif.focal_length_35mm = 25.0;
    prior = initial_focal_prior(exif, 4896, 3672);
    EXPECT_EQ(prior.source, FocalPriorSource::Equivalent35mm);
    EXPECT_FALSE(prior.estimated());
}

TEST(FocalPrior, UnknownModelKeepsTheFallback) {
    ExifData exif;
    exif.make = "Unknown";
    exif.model = "Not-A-Listed-Camera";
    exif.focal_length_mm = 4.45;
    const FocalPrior prior = initial_focal_prior(exif, 4896, 3672);
    EXPECT_EQ(prior.source, FocalPriorSource::Fallback);
    EXPECT_DOUBLE_EQ(prior.focal_pixels, 1.2 * 4896.0);
    EXPECT_EQ(prior.pixel_size_um, 0.0);
    EXPECT_TRUE(prior.estimated());
    // The table lookup trims and ignores case.
    EXPECT_TRUE(sensor_width_mm("  dsc-wx220 ").has_value());
    EXPECT_FALSE(sensor_width_mm("").has_value());
}

TEST(FocalPrior, SensorWidthTableUsesTheLongSideForPortraitFrames) {
    ExifData exif;
    exif.model = "DSC-WX220";
    exif.focal_length_mm = 4.45;
    const FocalPrior landscape = initial_focal_prior(exif, 4896, 3672);
    const FocalPrior portrait = initial_focal_prior(exif, 3672, 4896);
    EXPECT_EQ(portrait.source, FocalPriorSource::SensorDatabase);
    EXPECT_NEAR(portrait.focal_pixels, landscape.focal_pixels, 1e-9);
    EXPECT_NEAR(portrait.pixel_size_um, landscape.pixel_size_um, 1e-12);
    EXPECT_NEAR(portrait.focal_pixels, 4.45 * 4896.0 / 6.17, 1e-6);
}

// End-to-end AddPhotos on a focal-only EXIF fixture whose model is in the
// sensor-width table: the imported sensor must get the converted focal
// (~3531 px on a 4896 px frame, not the 5875 px fallback) and stay flagged as
// estimated so alignment may refine it.
TEST(AddPhotos, FocalOnlyExifWithListedModelUsesSensorWidthTable) {
    const std::string path = fixture("cam_wx220.jpg");
    const ExifData exif = read_exif(path);
    ASSERT_TRUE(exif.focal_length_mm.has_value());
    EXPECT_NEAR(*exif.focal_length_mm, 4.45, 1e-9);
    ASSERT_TRUE(exif.model.has_value());
    EXPECT_EQ(*exif.model, "DSC-WX220");
    ASSERT_FALSE(exif.pixel_size_um().has_value());
    ASSERT_FALSE(exif.focal_length_35mm.has_value());

    Document document = document_with_chunk();
    add_photos(document, {path});
    Chunk& chunk = *document.active_chunk();
    ASSERT_EQ(chunk.sensors().size(), 1U);
    const Sensor& sensor = chunk.sensors().front();
    const ImageInfo info = read_image_info(path);
    ASSERT_EQ(info.width, 4896);
    ASSERT_EQ(info.height, 3672);
    const double expected_f = 4.45 * 4896.0 / 6.17;
    EXPECT_NEAR(sensor.calibration.f, expected_f, 1e-6);
    EXPECT_NEAR(sensor.calibration.f, 3531.15, 0.1);
    EXPECT_NEAR(sensor.pixel_size_um, 6170.0 / 4896.0, 1e-9);
    ASSERT_EQ(chunk.cameras().size(), 1U);
    const std::string* estimated = chunk.cameras().front().meta.find("image/focal_estimated");
    ASSERT_NE(estimated, nullptr) << "the table-derived focal must be marked as estimated";
    EXPECT_EQ(*estimated, "1");
}

// A portrait-stored frame has height > width; the published sensor width is
// the long side, so the pixel pitch and focal divide by max(width, height).
TEST(AddPhotos, PortraitStoredFocalOnlyExifUsesTheLongSide) {
    const std::string path = fixture("cam_wx220_portrait.jpg");
    const ImageInfo info = read_image_info(path);
    ASSERT_EQ(info.width, 150);
    ASSERT_EQ(info.height, 200);
    Document document = document_with_chunk();
    add_photos(document, {path});
    Chunk& chunk = *document.active_chunk();
    ASSERT_EQ(chunk.sensors().size(), 1U);
    const Sensor& sensor = chunk.sensors().front();
    EXPECT_NEAR(sensor.calibration.f, 4.45 * 200.0 / 6.17, 1e-6);
    EXPECT_NEAR(sensor.pixel_size_um, 6170.0 / 200.0, 1e-9);
    ASSERT_EQ(chunk.cameras().size(), 1U);
    const std::string* estimated = chunk.cameras().front().meta.find("image/focal_estimated");
    ASSERT_NE(estimated, nullptr);
    EXPECT_EQ(*estimated, "1");
}

// A focal-only EXIF whose model is not in the table keeps the 1.2 * long-edge
// fallback, still flagged as estimated.
TEST(AddPhotos, FocalOnlyExifWithUnknownModelKeepsTheFallback) {
    const std::string path = fixture("cam_unknown_focal_only.jpg");
    const ExifData exif = read_exif(path);
    ASSERT_TRUE(exif.focal_length_mm.has_value());
    ASSERT_FALSE(exif.pixel_size_um().has_value());
    ASSERT_FALSE(exif.focal_length_35mm.has_value());
    const ImageInfo info = read_image_info(path);
    Document document = document_with_chunk();
    add_photos(document, {path});
    Chunk& chunk = *document.active_chunk();
    ASSERT_EQ(chunk.sensors().size(), 1U);
    const Sensor& sensor = chunk.sensors().front();
    EXPECT_DOUBLE_EQ(sensor.calibration.f,
                     1.2 * static_cast<double>(std::max(info.width, info.height)));
    EXPECT_EQ(sensor.pixel_size_um, 0.0);
    EXPECT_EQ(sensor.focal_length_mm, 4.45);
    ASSERT_EQ(chunk.cameras().size(), 1U);
    const std::string* estimated = chunk.cameras().front().meta.find("image/focal_estimated");
    ASSERT_NE(estimated, nullptr);
    EXPECT_EQ(*estimated, "1");
}

TEST(AddPhotos, GpsIsLoadedWithLongitudeLatitudeAltitude) {
    Document document = document_with_chunk();
    add_photos(document, {fixture("cam_a2.jpg"), fixture("cam_b1.jpg")});

    Chunk& chunk = *document.active_chunk();
    const std::size_t a2 = camera_index_for_label(chunk, "cam_a2");
    const std::size_t b1 = camera_index_for_label(chunk, "cam_b1");
    ASSERT_NE(a2, std::string::npos);
    ASSERT_NE(b1, std::string::npos);

    // The reference slots are (longitude, latitude, altitude): x = lon, y = lat.
    const Camera& camera = chunk.cameras()[a2];
    ASSERT_TRUE(camera.reference.location.has_value());
    const ExifData exif = read_exif(fixture("cam_a2.jpg"));
    ASSERT_TRUE(exif.gps.has_value());
    EXPECT_DOUBLE_EQ((*camera.reference.location).x(), exif.gps->longitude_deg);
    EXPECT_DOUBLE_EQ((*camera.reference.location).y(), exif.gps->latitude_deg);
    EXPECT_LT((*camera.reference.location).x(), 0.0);
    EXPECT_LT((*camera.reference.location).y(), 0.0);
    ASSERT_TRUE(exif.gps->altitude_m.has_value());
    EXPECT_DOUBLE_EQ((*camera.reference.location).z(), *exif.gps->altitude_m);
    EXPECT_TRUE(camera.reference.enabled);

    // cam_b1 has no GPS at all.
    EXPECT_FALSE(chunk.cameras()[b1].reference.location.has_value());
}

TEST(AddPhotos, LoadReferenceFalseLeavesEveryReferenceUnset) {
    Document document = document_with_chunk();
    Params params = make_params(builtin_registry().require("AddPhotos"));
    params.set("filenames", ParamValue{std::vector<std::string>{fixture("cam_a1.jpg")}});
    params.set("load_reference", false);
    run_task(builtin_registry(), document, "AddPhotos", params);

    Chunk& chunk = *document.active_chunk();
    ASSERT_EQ(chunk.cameras().size(), 1U);
    EXPECT_FALSE(chunk.cameras().front().reference.location.has_value());
    // The camera is imported unaligned either way.
    EXPECT_FALSE(chunk.cameras().front().enabled);
}

TEST(AddPhotos, StripExtensionsControlsTheCameraLabel) {
    Document with_strip = document_with_chunk();
    add_photos(with_strip, {fixture("cam_a1.jpg")});
    ASSERT_EQ(with_strip.active_chunk()->cameras().size(), 1U);
    EXPECT_EQ(with_strip.active_chunk()->cameras().front().label, "cam_a1");

    Document without_strip = document_with_chunk();
    Params params = make_params(builtin_registry().require("AddPhotos"));
    params.set("filenames", ParamValue{std::vector<std::string>{fixture("cam_a1.jpg")}});
    params.set("strip_extensions", false);
    run_task(builtin_registry(), without_strip, "AddPhotos", params);
    ASSERT_EQ(without_strip.active_chunk()->cameras().size(), 1U);
    EXPECT_EQ(without_strip.active_chunk()->cameras().front().label, "cam_a1.jpg");
}

TEST(AddPhotos, SecondCallReusesAnExistingSensor) {
    // A copy of cam_a1 under another name is, by construction, the same body.
    const fs::path dir = fs::temp_directory_path() /
                         ("alphashape_addphotos_reuse_" +
                          std::to_string(reinterpret_cast<std::uintptr_t>(this)));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    ASSERT_FALSE(ec);
    const std::string duplicate = (dir / "cam_a1_copy.jpg").string();
    copy_file(fixture("cam_a1.jpg"), duplicate);

    Document document = document_with_chunk();
    add_photos(document, {fixture("cam_a1.jpg")});
    ASSERT_EQ(document.active_chunk()->sensors().size(), 1U);
    add_photos(document, {duplicate});

    Chunk& chunk = *document.active_chunk();
    EXPECT_EQ(chunk.sensors().size(), 1U) << "the second call created a sensor instead of reusing";
    ASSERT_EQ(chunk.cameras().size(), 2U);
    EXPECT_EQ(chunk.cameras()[0].sensor_id, chunk.cameras()[1].sensor_id);

    fs::remove_all(dir, ec);
}

TEST(AddPhotos, DuplicatePathInTheChunkIsRejectedAndLeavesTheChunkUntouched) {
    Document document = document_with_chunk();
    add_photos(document, {fixture("cam_a1.jpg")});
    const Chunk before = *document.active_chunk();

    Params params = make_params(builtin_registry().require("AddPhotos"));
    params.set("filenames", ParamValue{std::vector<std::string>{fixture("cam_a1.jpg")}});
    EXPECT_THROW(run_task(builtin_registry(), document, "AddPhotos", params), ValueError);
    EXPECT_TRUE(*document.active_chunk() == before);
}

TEST(AddPhotos, DuplicatePathInOneCallIsRejected) {
    Document document = document_with_chunk();
    Params params = make_params(builtin_registry().require("AddPhotos"));
    params.set("filenames",
               ParamValue{std::vector<std::string>{fixture("cam_a1.jpg"), fixture("cam_a1.jpg")}});
    EXPECT_THROW(run_task(builtin_registry(), document, "AddPhotos", params), ValueError);
    EXPECT_EQ(document.active_chunk()->sensors().size(), 0U);
    EXPECT_EQ(document.active_chunk()->cameras().size(), 0U);
}

TEST(AddPhotos, MissingFileInTheMiddleOfTheListLeavesTheChunkUntouched) {
    Document document = document_with_chunk();
    const Chunk before = *document.active_chunk();

    Params params = make_params(builtin_registry().require("AddPhotos"));
    params.set("filenames", ParamValue{std::vector<std::string>{
                             fixture("cam_a1.jpg"), fixture("does_not_exist.jpg"),
                             fixture("cam_b1.jpg")}});
    bool threw = false;
    std::string message;
    try {
        run_task(builtin_registry(), document, "AddPhotos", params);
    } catch (const Error& e) {
        threw = true;
        message = e.what();
    }
    EXPECT_TRUE(threw);
    // The error must name the offending file.
    EXPECT_NE(message.find("does_not_exist.jpg"), std::string::npos) << message;
    // Nothing was committed, not even the files that read cleanly.
    EXPECT_TRUE(*document.active_chunk() == before);
    EXPECT_EQ(document.active_chunk()->sensors().size(), 0U);
}

TEST(AddPhotos, EmptyFilenamesListIsRejected) {
    Document document = document_with_chunk();
    Params params = make_params(builtin_registry().require("AddPhotos"));
    params.set("filenames", ParamValue{std::vector<std::string>{}});
    EXPECT_THROW(run_task(builtin_registry(), document, "AddPhotos", params), ValueError);
    EXPECT_EQ(document.active_chunk()->sensors().size(), 0U);
}

TEST(AddPhotos, RequiredFilenamesUnsetIsRejected) {
    Document document = document_with_chunk();
    Params params = make_params(builtin_registry().require("AddPhotos"));
    // filenames is required (no default), so reading it must throw before any
    // file is touched.
    EXPECT_THROW(run_task(builtin_registry(), document, "AddPhotos", params), ValueError);
}

TEST(AddPhotos, UnknownParameterIsInvalidArgumentAndMetaRecordsEveryKey) {
    Document document = document_with_chunk();

    Params bad = make_params(builtin_registry().require("AddPhotos"));
    bad.set("filenames", ParamValue{std::vector<std::string>{fixture("cam_a1.jpg")}});
    EXPECT_THROW(bad.set("no_such_param", std::int64_t{1}), InvalidArgumentError);

    add_photos(document, {fixture("cam_a1.jpg")});
    const Meta& meta = document.active_chunk()->meta();
    EXPECT_NE(meta.find("AddPhotos/filenames"), nullptr);
    EXPECT_NE(meta.find("AddPhotos/load_reference"), nullptr);
    EXPECT_NE(meta.find("AddPhotos/strip_extensions"), nullptr);
}

TEST(AddPhotos, PipelineRoundTripsThroughDetectFeaturesAndSaveLoad) {
    Document document = document_with_chunk();
    document.set_path((fs::temp_directory_path() / "addphotos_pipeline.psx").string());
    add_photos(document, {fixture("cam_a1.jpg"), fixture("cam_a2.jpg"), fixture("cam_b1.jpg")});

    Params detect = make_params(builtin_registry().require("DetectFeatures"));
    run_task(builtin_registry(), document, "DetectFeatures", detect);

    Chunk& chunk = *document.active_chunk();
    for (const KeypointSet& set : chunk.tie_points().keypoint_sets) {
        EXPECT_GT(set.keypoints.size(), 0U);
        EXPECT_TRUE(set.consistent());
    }
    EXPECT_EQ(chunk.tie_points().keypoint_sets.size(), 3U);
    const Chunk before = chunk;

    // Save and reload: the chunk must compare equal field for field.
    const fs::path dir = fs::temp_directory_path() /
                         ("alphashape_addphotos_pipeline_" +
                          std::to_string(reinterpret_cast<std::uintptr_t>(this)));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    ASSERT_FALSE(ec);
    const std::string project = (dir / "proj.psx").string();
    document.set_path(project);
    ProjectIO::save(document, project);
    auto reloaded = ProjectIO::load(project);

    ASSERT_NE(reloaded->active_chunk(), nullptr);
    EXPECT_TRUE(*reloaded->active_chunk() == before);
    for (const KeypointSet& set : reloaded->active_chunk()->tie_points().keypoint_sets) {
        EXPECT_GT(set.keypoints.size(), 0U);
    }
    fs::remove_all(dir, ec);
}

TEST(AddPhotos, RecursiveFolderAddsAll) {
    ScopedTempDir temp;
    write_test_png(temp.path("a/one.png"));
    write_test_png(temp.path("b/two.png"));
    write_test_png(temp.path("b/c/three.png"));

    Document document = document_with_chunk();
    Params params = make_params(builtin_registry().require("AddPhotos"));
    params.set("filenames", ParamValue{std::vector<std::string>{temp.dir()}});
    params.set("recursive", ParamValue{true});
    run_task(builtin_registry(), document, "AddPhotos", params);

    Chunk& chunk = *document.active_chunk();
    ASSERT_EQ(chunk.cameras().size(), 3U);
    std::vector<std::string> labels;
    for (const Camera& camera : chunk.cameras()) {
        labels.push_back(camera.label);
    }
    std::sort(labels.begin(), labels.end());
    EXPECT_EQ(labels, (std::vector<std::string>{"one", "three", "two"}));

    // The same directory without `recursive` is an explicit error.
    Document other = document_with_chunk();
    Params strict = make_params(builtin_registry().require("AddPhotos"));
    strict.set("filenames", ParamValue{std::vector<std::string>{temp.dir()}});
    EXPECT_THROW(run_task(builtin_registry(), other, "AddPhotos", strict), ValueError);
}

TEST(AddPhotos, GroupByFolderCreatesGroups) {
    ScopedTempDir temp;
    write_test_png(temp.path("left/one.png"));
    write_test_png(temp.path("right/two.png"));

    Document document = document_with_chunk();
    Params params = make_params(builtin_registry().require("AddPhotos"));
    params.set("filenames", ParamValue{std::vector<std::string>{
                              temp.path("left/one.png"), temp.path("right/two.png")}});
    params.set("group_by_folder", ParamValue{true});
    run_task(builtin_registry(), document, "AddPhotos", params);

    Chunk& chunk = *document.active_chunk();
    ASSERT_EQ(chunk.camera_groups().size(), 2U);
    std::vector<std::string> labels;
    for (const CameraGroup& group : chunk.camera_groups()) {
        EXPECT_EQ(group.type, CameraGroupType::Folder);
        ASSERT_EQ(group.members.size(), 1U);
        labels.push_back(group.label);
    }
    std::sort(labels.begin(), labels.end());
    EXPECT_EQ(labels, (std::vector<std::string>{"left", "right"}));
}

TEST(AddPhotos, SubstituteReplacesName) {
    ScopedTempDir temp;
    write_test_png(temp.path("shot_a.png"));

    Document document = document_with_chunk();
    Params params = make_params(builtin_registry().require("AddPhotos"));
    params.set("filenames", ParamValue{std::vector<std::string>{temp.path("shot_a.png")}});
    params.set("substitute",
               ParamValue{std::vector<std::string>{"shot=photo", "photo_a=frame_a"}});
    run_task(builtin_registry(), document, "AddPhotos", params);

    ASSERT_EQ(document.active_chunk()->cameras().size(), 1U);
    EXPECT_EQ(document.active_chunk()->cameras()[0].label, "frame_a");
}

TEST(AddPhotos, RecursiveImportIsCaseInsensitiveAndSkipsNonDecodableExtensions) {
    ScopedTempDir temp;
    write_test_png(temp.path("UPPER.PNG"));
    write_test_png(temp.path("photo.JPG"));
    // A PNG under a Netpbm extension: the decoder reads P5/P6 only, so the
    // extension filter must not offer ".pbm" to it.
    write_test_png(temp.path("not_really.pbm"));
    // Hidden files and directories are never part of a photo import.
    write_test_png(temp.path(".hidden.png"));
    write_test_png(temp.path(".git/inside.png"));

    Document document = document_with_chunk();
    Params params = make_params(builtin_registry().require("AddPhotos"));
    params.set("filenames", ParamValue{std::vector<std::string>{temp.dir()}});
    params.set("recursive", ParamValue{true});
    run_task(builtin_registry(), document, "AddPhotos", params);

    std::vector<std::string> labels;
    for (const Camera& camera : document.active_chunk()->cameras()) {
        labels.push_back(camera.label);
    }
    std::sort(labels.begin(), labels.end());
    EXPECT_EQ(labels, (std::vector<std::string>{"UPPER", "photo"}));
}

TEST(AddPhotos, MalformedSubstituteIsRejectedBeforeAnythingIsImported) {
    ScopedTempDir temp;
    write_test_png(temp.path("one.png"));

    Document document = document_with_chunk();
    Params params = make_params(builtin_registry().require("AddPhotos"));
    params.set("filenames", ParamValue{std::vector<std::string>{temp.path("one.png")}});
    params.set("substitute", ParamValue{std::vector<std::string>{"no_equals_sign"}});
    EXPECT_THROW(run_task(builtin_registry(), document, "AddPhotos", params), ValueError);
    EXPECT_TRUE(document.active_chunk()->cameras().empty());

    Document other = document_with_chunk();
    Params empty_old = make_params(builtin_registry().require("AddPhotos"));
    empty_old.set("filenames", ParamValue{std::vector<std::string>{temp.path("one.png")}});
    empty_old.set("substitute", ParamValue{std::vector<std::string>{"=replacement"}});
    EXPECT_THROW(run_task(builtin_registry(), other, "AddPhotos", empty_old), ValueError);
    EXPECT_TRUE(other.active_chunk()->cameras().empty());
}

TEST(AddPhotos, GroupByFolderDisambiguatesSameNamedFolders) {
    ScopedTempDir temp;
    write_test_png(temp.path("cardA/100MEDIA/one.png"));
    write_test_png(temp.path("cardB/100MEDIA/two.png"));

    Document document = document_with_chunk();
    Params params = make_params(builtin_registry().require("AddPhotos"));
    params.set("filenames", ParamValue{std::vector<std::string>{
                              temp.path("cardA/100MEDIA/one.png"),
                              temp.path("cardB/100MEDIA/two.png")}});
    params.set("group_by_folder", ParamValue{true});
    run_task(builtin_registry(), document, "AddPhotos", params);

    std::vector<std::string> labels;
    for (const CameraGroup& group : document.active_chunk()->camera_groups()) {
        labels.push_back(group.label);
    }
    std::sort(labels.begin(), labels.end());
    EXPECT_EQ(labels, (std::vector<std::string>{"cardA/100MEDIA", "cardB/100MEDIA"}));
}

}  // namespace
}  // namespace alphashape
