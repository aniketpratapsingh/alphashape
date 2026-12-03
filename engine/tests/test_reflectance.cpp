// WP-15.13: reflectance panels, panel location and the DN -> reflectance gain.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "base/utils/portable_rng.hpp"
#include "common/algorithm/photos/reflectance.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/core/reflectance_panel.hpp"
#include "common/tasks/registry.hpp"
#include "image/image.hpp"
#include "image/io/image_io.hpp"
#include "make_apriltag.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

constexpr int kCanvasW = 300;
constexpr int kCanvasH = 420;
constexpr int kTagId = 7;
constexpr int kQuietZone = 16;

ReflectancePanel three_band_panel() {
    ReflectancePanel panel;
    panel.name = "panel";
    panel.wavelength_to_reflectance = {{450.0, 0.30}, {550.0, 0.50}, {650.0, 0.70}};
    return panel;
}

/// A sheet: an upright tag with a flat panel of `dn` (RGB, +-`noise` levels of
/// seeded noise) below its border square, past a white quiet zone.
struct Sheet {
    Image image;
    test::AprilTagRender render;
};

Sheet make_sheet(const std::array<int, 3>& dn, int noise, std::uint32_t seed) {
    test::AprilTagTruth truth;
    truth.family = AprilTagFamily::Tag36h11;
    truth.id = kTagId;
    truth.tag_px = 120.0;
    truth.cx = 150.0;
    truth.cy = 130.0;
    Sheet sheet;
    sheet.render = test::render_april_tag(kCanvasW, kCanvasH, truth, 0.95, 0.05, 2);
    sheet.image = Image(kCanvasW, kCanvasH, 3);
    for (int y = 0; y < kCanvasH; ++y) {
        for (int x = 0; x < kCanvasW; ++x) {
            const auto level = static_cast<std::uint8_t>(
                std::lround(255.0 * static_cast<double>(sheet.render.image.at(x, y))));
            for (int c = 0; c < 3; ++c) sheet.image.at(x, y, c) = level;
        }
    }
    // Border square is x 102..198, y 82..178; the panel is the square below,
    // after a white quiet zone as on a real panel sheet. A grey panel touching
    // the black border merges with it in the tag detector's threshold, so the
    // border is no longer a quad and the tag is not found.
    std::mt19937 engine(seed);
    for (int y = 178 + kQuietZone; y < 274 + kQuietZone; ++y) {
        for (int x = 102; x < 198; ++x) {
            for (int c = 0; c < 3; ++c) {
                const double jitter =
                    noise > 0 ? (rng::unit_interval(engine) * 2.0 - 1.0) * noise : 0.0;
                sheet.image.at(x, y, c) = static_cast<std::uint8_t>(
                    std::lround(static_cast<double>(dn[static_cast<std::size_t>(c)]) + jitter));
            }
        }
    }
    return sheet;
}

struct Scene {
    Document document;
    Chunk* chunk = nullptr;
    fs::path dir;

    Scene() {
        dir = fs::path(platform::unique_temp_path("alphashape_reflect_", ""));
        fs::create_directories(dir);
        chunk = &document.workspace().add_chunk("Chunk 1");
        document.set_active_chunk_id(chunk->id());
        Sensor sensor;
        sensor.label = "sensor";
        sensor.type = CameraType::Frame;
        sensor.width = kCanvasW;
        sensor.height = kCanvasH;
        sensor.calibration = Calibration::initial(CameraType::Frame, kCanvasW, kCanvasH, 300.0);
        chunk->sensors().push_back(sensor);
    }
    ~Scene() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
    Scene(const Scene&) = delete;
    Scene& operator=(const Scene&) = delete;

    void add_camera(const std::string& name, const Image& image) {
        Camera camera;
        camera.id = chunk->allocate_id();
        camera.sensor_id = 0;
        camera.label = name;
        camera.enabled = true;
        chunk->cameras().push_back(camera);
        const std::string path = (dir / (name + ".png")).string();
        write_png(path, image);
        auto frame = std::make_shared<Frame>(path, image.width(), image.height());
        frame->set_id(chunk->allocate_id());
        frame->set_camera_id(camera.id);
        chunk->frames().push_back(frame);
    }

    void run(const std::string& task,
             const std::vector<std::pair<std::string, ParamValue>>& values) {
        Params params = make_params(builtin_registry().require(task));
        for (const auto& [name, value] : values) {
            params.set(name, value);
        }
        run_task(builtin_registry(), document, task, params);
    }
};

}  // namespace

TEST(Reflectance, PanelLinearModel) {
    const ReflectancePanel panel = three_band_panel();
    // A sensor whose DN is black + reflectance / gain, per channel.
    const std::vector<double> true_gain = {0.5 / 200.0, 0.4 / 170.0, 0.3 / 120.0};
    const double black = 4.0;
    const std::vector<double> wavelengths = reflectance_channel_wavelengths(3);
    std::vector<double> panel_dn;
    for (std::size_t c = 0; c < 3; ++c) {
        panel_dn.push_back(
            std::round(black + panel.reflectance_at(wavelengths[c]) / true_gain[c]));
    }
    const std::vector<double> gains = reflectance_gains(panel, panel_dn, black);
    ASSERT_EQ(gains.size(), 3U);
    for (std::size_t c = 0; c < 3; ++c) {
        EXPECT_NEAR(gains[c], true_gain[c], 0.02 * true_gain[c]) << "channel " << c;
    }
    // A 25 % target seen by the same sensor maps to 0.25 reflectance.
    Image image(2, 2, 3);
    for (int c = 0; c < 3; ++c) {
        const double dn = black + 0.25 / true_gain[static_cast<std::size_t>(c)];
        for (int y = 0; y < 2; ++y)
            for (int x = 0; x < 2; ++x)
                image.at(x, y, c) = static_cast<std::uint8_t>(std::lround(dn));
    }
    apply_reflectance_gains(image, gains, black);
    for (int c = 0; c < 3; ++c) {
        EXPECT_NEAR(static_cast<double>(image.at(0, 0, c)) / 255.0, 0.25, 0.02) << "channel " << c;
    }
    EXPECT_THROW(reflectance_gains(panel, {3.0, 100.0, 100.0}, black), ValueError);
}

TEST(Reflectance, LoadPanelCsv) {
    const ReflectancePanel ok = parse_reflectance_panel_csv(
        "# panel A\nwavelength_nm,reflectance\n450, 0.30\n\n550,0.5\n", "a", "test");
    ASSERT_EQ(ok.wavelength_to_reflectance.size(), 2U);
    EXPECT_NEAR(ok.reflectance_at(500.0), 0.4, 1e-12);
    EXPECT_NEAR(ok.reflectance_at(900.0), 0.5, 1e-12);

    try {
        parse_reflectance_panel_csv("wavelength_nm,reflectance\n450,0.3\n550;0.5\n700,0.6\n", "a",
                                    "test");
        FAIL() << "a malformed row must throw";
    } catch (const ValueError& error) {
        EXPECT_NE(std::string(error.what()).find("line 3"), std::string::npos) << error.what();
    }
    EXPECT_THROW(parse_reflectance_panel_csv("450,1.5\n", "a", "test"), ValueError);
    EXPECT_THROW(parse_reflectance_panel_csv("450,0.5\n450,0.6\n", "a", "test"), ValueError);

    // File round trip, and the meta form.
    const std::string path = platform::unique_temp_path("alphashape_panel_", ".csv");
    saveReflectancePanelCalibration(path, three_band_panel());
    const ReflectancePanel back = loadReflectancePanelCalibration(path);
    std::error_code ec;
    fs::remove(path, ec);
    EXPECT_EQ(back.wavelength_to_reflectance, three_band_panel().wavelength_to_reflectance);
    const ReflectancePanel meta = deserialize_reflectance_panel(
        "panel", serialize_reflectance_panel(three_band_panel()));
    EXPECT_EQ(meta.wavelength_to_reflectance, three_band_panel().wavelength_to_reflectance);
}

TEST(Reflectance, LocateOnSyntheticSheet) {
    const Sheet sheet = make_sheet({100, 80, 60}, 3, 11U);
    const auto found = locate_reflectance_panel(sheet.image, AprilTagFamily::Tag36h11);
    ASSERT_TRUE(found.has_value());
    EXPECT_EQ(found->tag_id, kTagId);
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_LT((found->tag_corners[i] - sheet.render.border[i]).norm(), 1.0) << "corner " << i;
    }
    ASSERT_EQ(found->median_dn.size(), 3U);
    EXPECT_NEAR(found->median_dn[0], 100.0, 1.5);
    EXPECT_NEAR(found->median_dn[1], 80.0, 1.5);
    EXPECT_NEAR(found->median_dn[2], 60.0, 1.5);

    // A frame with no tag locates nothing.
    EXPECT_FALSE(locate_reflectance_panel(Image(64, 64, 3), AprilTagFamily::Tag36h11).has_value());
}

TEST(Reflectance, SunSensorUnsupportedIsHonest) {
    Scene scene;
    try {
        scene.run("CalibrateReflectance", {{"panels", ParamValue{std::vector<std::string>{"x"}}},
                                           {"sun_sensor", ParamValue{true}}});
        FAIL() << "sun_sensor must be refused";
    } catch (const ValueError& error) {
        EXPECT_EQ(std::string(error.what()), "sun sensor compensation requires M23");
    }
}

TEST(ConvertImages, ReflectanceGainApplied) {
    Scene scene;
    // The same sheet LocateOnSyntheticSheet detects (a little sensor noise on
    // the panel, as in any real photo).
    const Sheet sheet = make_sheet({100, 80, 60}, 3, 11U);
    scene.add_camera("sheet", sheet.image);
    const std::string csv = (scene.dir / "panel.csv").string();
    saveReflectancePanelCalibration(csv, three_band_panel());

    scene.run("LocateReflectancePanels", {{"panel_name", ParamValue{std::string("panel")}}});
    const Camera& camera = scene.chunk->cameras()[0];
    ASSERT_NE(camera.meta.find(kMetaReflectancePanel), nullptr);
    EXPECT_EQ(*camera.meta.find(kMetaReflectancePanel), "panel");
    scene.run("CalibrateReflectance", {{"panels", ParamValue{std::vector<std::string>{csv}}}});
    const std::string* gain_text = scene.chunk->cameras()[0].meta.find(kMetaReflectanceGain);
    ASSERT_NE(gain_text, nullptr);
    const std::vector<double> gains = parse_channel_values(*gain_text);
    ASSERT_EQ(gains.size(), 3U);
    EXPECT_NEAR(gains[0] * 100.0, 0.62, 0.62 * 0.02);
    EXPECT_NEAR(gains[1] * 80.0, 0.48, 0.48 * 0.02);
    EXPECT_NEAR(gains[2] * 60.0, 0.32, 0.32 * 0.02);

    const auto convert = [&](const std::string& dir, bool colors) {
        scene.run("ConvertImages", {{"path", ParamValue{dir}},
                                    {"image_format", ParamValue{std::string("png")}},
                                    {"undistort", ParamValue{false}},
                                    {"calibrate_colors", ParamValue{colors}}});
        return read_image((fs::path(dir) / "sheet.png").string());
    };
    const Image plain = convert((scene.dir / "plain").string(), false);
    const Image calibrated = convert((scene.dir / "cal").string(), true);
    // The panel carries +-3 levels of noise, so check each channel against the
    // plain pixel scaled by its gain rather than against the noiseless value.
    const std::array<double, 3> dn = {100.0, 80.0, 60.0};
    for (std::size_t c = 0; c < 3; ++c) {
        const int channel = static_cast<int>(c);
        const double raw = static_cast<double>(plain.at(150, 226, channel));
        EXPECT_NEAR(raw, dn[c], 3.0);
        EXPECT_NEAR(static_cast<double>(calibrated.at(150, 226, channel)),
                    255.0 * raw * gains[c], 1.0);
    }
}

}  // namespace alphashape
