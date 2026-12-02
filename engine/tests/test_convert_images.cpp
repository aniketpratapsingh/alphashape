// WP-15.12: ConvertImages and the undistortion map.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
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
#include "common/algorithm/photos/undistort_map.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/tasks/registry.hpp"
#include "image/image.hpp"
#include "image/io/image_io.hpp"
#include "image/io/write_formats.hpp"
#include "model/camera/calibration.hpp"
#include "model/camera/vignetting.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

constexpr int kWidth = 160;
constexpr int kHeight = 120;

Calibration distorted_calibration() {
    Calibration calibration = Calibration::initial(CameraType::Frame, kWidth, kHeight, 140.0);
    calibration.cx = 1.5;
    calibration.cy = -1.0;
    calibration.k1 = -0.12;
    calibration.k2 = 0.02;
    calibration.p1 = 5e-4;
    calibration.p2 = -3e-4;
    return calibration;
}

struct Scene {
    Document document;
    Chunk* chunk = nullptr;
    fs::path source_dir;
    fs::path out_dir;

    Scene() {
        const std::string base = platform::unique_temp_path("alphashape_convert_", "");
        source_dir = fs::path(base + "_src");
        out_dir = fs::path(base + "_out");
        fs::create_directories(source_dir);
        chunk = &document.workspace().add_chunk("Chunk 1");
        document.set_active_chunk_id(chunk->id());
        Sensor sensor;
        sensor.label = "sensor";
        sensor.type = CameraType::Frame;
        sensor.width = kWidth;
        sensor.height = kHeight;
        sensor.calibration = distorted_calibration();
        chunk->sensors().push_back(sensor);
    }
    ~Scene() {
        std::error_code ec;
        fs::remove_all(source_dir, ec);
        fs::remove_all(out_dir, ec);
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
        const std::string path = (source_dir / (name + ".png")).string();
        write_png(path, image);
        auto frame = std::make_shared<Frame>(path, image.width(), image.height());
        frame->set_id(chunk->allocate_id());
        frame->set_camera_id(camera.id);
        chunk->frames().push_back(frame);
    }

    void run(const std::string& dir, const std::string& format,
             const std::vector<std::pair<std::string, ParamValue>>& extra = {}) {
        Params params = make_params(builtin_registry().require("ConvertImages"));
        params.set("path", ParamValue{dir});
        params.set("image_format", ParamValue{format});
        for (const auto& [name, value] : extra) {
            params.set(name, value);
        }
        run_task(builtin_registry(), document, "ConvertImages", params);
    }
};

Image flat_image(int level) {
    Image image(kWidth, kHeight, 1);
    for (int y = 0; y < kHeight; ++y)
        for (int x = 0; x < kWidth; ++x) image.at(x, y) = static_cast<std::uint8_t>(level);
    return image;
}

std::size_t file_count(const fs::path& dir) {
    std::size_t count = 0;
    for (const auto& entry : fs::directory_iterator(dir)) {
        (void)entry;
        ++count;
    }
    return count;
}

double spread(const Image& image) {
    double lo = 1e9;
    double hi = -1e9;
    double sum = 0.0;
    for (int y = 0; y < image.height(); ++y) {
        for (int x = 0; x < image.width(); ++x) {
            const double v = image.at(x, y);
            lo = std::min(lo, v);
            hi = std::max(hi, v);
            sum += v;
        }
    }
    return (hi - lo) / (sum / (image.width() * image.height()));
}

}  // namespace

TEST(ConvertImages, UndistortRoundTrip) {
    const Calibration calibration = distorted_calibration();
    const UndistortMap map = undistort_map(calibration);
    ASSERT_EQ(map.width, kWidth);
    ASSERT_EQ(map.height, kHeight);
    ASSERT_EQ(map.source.size(), static_cast<std::size_t>(kWidth * kHeight));
    EXPECT_EQ(map.calibration.k1, 0.0);
    EXPECT_EQ(map.calibration.cx, 0.0);

    // A grid of dots in the undistorted raster: the source coordinate the map
    // assigns, pushed back through the model (unproject) and the new pinhole,
    // must land on the dot.
    double worst = 0.0;
    for (int row = 4; row < kHeight; row += 8) {
        for (int col = 4; col < kWidth; col += 8) {
            const Eigen::Vector2f src =
                map.source[static_cast<std::size_t>(row * kWidth + col)];
            ASSERT_GE(src.x(), 0.0F);
            ASSERT_LE(src.x(), static_cast<float>(kWidth));
            ASSERT_GE(src.y(), 0.0F);
            ASSERT_LE(src.y(), static_cast<float>(kHeight));
            const Eigen::Vector3d ray = calibration.unproject(
                Eigen::Vector2d(static_cast<double>(src.x()), static_cast<double>(src.y())));
            const Eigen::Vector2d back = map.calibration.project(ray);
            const double err = std::hypot(back.x() - (col + 0.5), back.y() - (row + 0.5));
            worst = std::max(worst, err);
        }
    }
    EXPECT_LE(worst, 0.1);

    // The four corners are inside the source and the bracket was tight: the
    // worst corner sits on (or just inside) the border.
    const Eigen::Vector2f corners[4] = {map.source[0], map.source[kWidth - 1],
                                        map.source[static_cast<std::size_t>((kHeight - 1) * kWidth)],
                                        map.source[static_cast<std::size_t>(kHeight * kWidth - 1)]};
    for (const Eigen::Vector2f& c : corners) {
        EXPECT_GE(c.x(), -1.0F);
        EXPECT_LE(c.x(), static_cast<float>(kWidth) + 1.0F);
        EXPECT_GE(c.y(), -1.0F);
        EXPECT_LE(c.y(), static_cast<float>(kHeight) + 1.0F);
    }
}

TEST(ConvertImages, UndistortBorderInsideForPincushion) {
    Calibration calibration = Calibration::initial(CameraType::Frame, kWidth, kHeight, 140.0);
    calibration.cx = 4.0;
    calibration.k1 = 0.25;  // strong pincushion
    const UndistortMap map = undistort_map(calibration);
    auto inside = [&](int col, int row) {
        const Eigen::Vector2f p = map.source[static_cast<std::size_t>(row * kWidth + col)];
        return p.x() >= 0.0F && p.x() <= static_cast<float>(kWidth) && p.y() >= 0.0F &&
               p.y() <= static_cast<float>(kHeight);
    };
    int outside = 0;
    for (int x = 0; x < kWidth; ++x) {
        outside += inside(x, 0) ? 0 : 1;
        outside += inside(x, kHeight - 1) ? 0 : 1;
    }
    for (int y = 0; y < kHeight; ++y) {
        outside += inside(0, y) ? 0 : 1;
        outside += inside(kWidth - 1, y) ? 0 : 1;
    }
    EXPECT_EQ(outside, 0);
}

TEST(ConvertImages, NoStrayFiles) {
    Scene scene;
    for (int i = 0; i < 3; ++i) scene.add_camera("cam" + std::to_string(i), flat_image(100 + i));
    scene.run(scene.out_dir.string(), "png");
    EXPECT_EQ(file_count(scene.out_dir), 4U);  // three images and convert.log
    EXPECT_TRUE(fs::exists(scene.out_dir / "cam0.png"));
    EXPECT_TRUE(fs::exists(scene.out_dir / "convert.log"));
    const Image back = read_image((scene.out_dir / "cam1.png").string());
    EXPECT_EQ(back.width(), kWidth);
    EXPECT_EQ(back.height(), kHeight);
}

TEST(ConvertImages, CalibrateColorsApplies) {
    Scene scene;
    Vignetting vignetting;
    vignetting.degree = 2;
    vignetting.coeffs = {0.0, -0.6};
    ASSERT_TRUE(vignetting.valid());
    scene.chunk->sensors()[0].vignetting = vignetting;
    const Calibration calibration = scene.chunk->sensors()[0].calibration;
    Image input(kWidth, kHeight, 1);
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            double nx = 0.0;
            double ny = 0.0;
            vignetting_coordinates(calibration, kWidth, kHeight, x + 0.5, y + 0.5, nx, ny);
            input.at(x, y) = static_cast<std::uint8_t>(
                std::lround(200.0 * vignetting.sensitivity(nx, ny)));
        }
    }
    scene.add_camera("vig", input);
    scene.run(scene.out_dir.string(), "png",
              {{"calibrate_colors", ParamValue{true}}, {"undistort", ParamValue{false}}});
    const Image flat = read_image((scene.out_dir / "vig.png").string());
    EXPECT_LT(spread(flat), 0.5 * spread(input));

    // Without the flag the pixels are copied unchanged.
    const std::string plain_dir = scene.out_dir.string() + "_plain";
    scene.run(plain_dir, "png", {{"undistort", ParamValue{false}}});
    const Image plain = read_image((fs::path(plain_dir) / "vig.png").string());
    std::error_code ec;
    fs::remove_all(plain_dir, ec);
    EXPECT_NEAR(spread(plain), spread(input), 1e-9);
}

TEST(ConvertImages, JpegQualityAffectsSize) {
    Scene scene;
    std::mt19937 engine(7U);
    Image noisy(kWidth, kHeight, 3);
    for (int y = 0; y < kHeight; ++y)
        for (int x = 0; x < kWidth; ++x)
            for (int c = 0; c < 3; ++c)
                noisy.at(x, y, c) = static_cast<std::uint8_t>(
                    std::lround(255.0 * rng::unit_interval(engine)));
    scene.add_camera("noise", noisy);
    const std::string low = scene.out_dir.string() + "_q70";
    const std::string high = scene.out_dir.string() + "_q90";
    scene.run(low, "jpg", {{"jpeg_quality", ParamValue{std::int64_t{70}}}, {"undistort", ParamValue{false}}});
    scene.run(high, "jpg", {{"jpeg_quality", ParamValue{std::int64_t{90}}}, {"undistort", ParamValue{false}}});
    const auto size_low = fs::file_size(fs::path(low) / "noise.jpg");
    const auto size_high = fs::file_size(fs::path(high) / "noise.jpg");
    std::error_code ec;
    fs::remove_all(low, ec);
    fs::remove_all(high, ec);
    EXPECT_GT(size_high, size_low);
}

TEST(ConvertImages, FormatsAndAlpha) {
    Scene scene;
    scene.add_camera("a", flat_image(128));
    for (const char* format : {"tif", "png", "bmp", "tga", "jpg"}) {
        const std::string dir = scene.out_dir.string() + "_" + format;
        scene.run(dir, format, {{"undistort", ParamValue{false}}});
        const fs::path file = fs::path(dir) / (std::string("a.") + format);
        EXPECT_TRUE(fs::exists(file)) << format;
        if (std::string(format) != "bmp" && std::string(format) != "tga") {
            const Image back = read_image(file.string());
            EXPECT_EQ(back.width(), kWidth) << format;
            EXPECT_NEAR(static_cast<double>(back.at(10, 10)), 128.0, 2.0) << format;
        }
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
    // exr is refused with a message that says why; so is alpha in a jpg.
    try {
        scene.run(scene.out_dir.string(), "exr");
        FAIL() << "exr should be rejected";
    } catch (const std::exception& error) {
        EXPECT_NE(std::string(error.what()).find("OpenEXR"), std::string::npos);
    }
    EXPECT_ANY_THROW(
        scene.run(scene.out_dir.string(), "jpg", {{"save_alpha", ParamValue{true}}}));
}

}  // namespace alphashape
