// MASK-14: ExportMasks writes the effective mask bytes as lossless images that
// GenerateMasks' file mode reads back unchanged.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/tasks/registry.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

constexpr int kWidth = 16;
constexpr int kHeight = 12;

class ExportMasksTest : public ::testing::Test {
protected:
    void SetUp() override {
        dir_ = fs::path(platform::unique_temp_path("alphashape_exportmask_", ""));
        std::error_code error;
        fs::create_directories(dir_, error);
        Chunk& chunk = document_.workspace().add_chunk("c");
        document_.set_active_chunk_id(chunk.id());
        Sensor sensor;
        sensor.label = "sensor";
        sensor.width = kWidth;
        sensor.height = kHeight;
        sensor.focal_length_mm = 35.0;
        sensor.calibration = Calibration::initial(CameraType::Frame, kWidth, kHeight, 20.0);
        chunk.sensors().push_back(sensor);
        const std::vector<std::string> labels = {"a", "b", "c"};
        int id = 0;
        for (const std::string& label : labels) {
            Camera camera;
            camera.id = id;
            camera.sensor_id = 0;
            camera.label = label;
            camera.enabled = true;
            camera.pose = Transform::Identity();
            chunk.cameras().push_back(camera);
            auto frame = std::make_shared<Frame>((dir_ / (label + ".png")).string(), kWidth,
                                                 kHeight);
            frame->set_id(id);
            frame->set_camera_id(id);
            chunk.frames().push_back(std::move(frame));
            ++id;
        }
    }

    void TearDown() override {
        std::error_code error;
        fs::remove_all(dir_, error);
    }

    Chunk& chunk() { return *document_.workspace().find_chunk(document_.active_chunk_id()); }

    /// A mask whose left `split` columns are 255, the rest 0.
    static Mask striped(int camera_id, int split, bool invert) {
        Mask mask;
        mask.camera_id = camera_id;
        mask.width = kWidth;
        mask.height = kHeight;
        mask.invert = invert;
        mask.data.assign(static_cast<std::size_t>(kWidth) * static_cast<std::size_t>(kHeight), 0);
        for (int y = 0; y < kHeight; ++y) {
            for (int x = 0; x < split; ++x) {
                mask.data[static_cast<std::size_t>(y) * static_cast<std::size_t>(kWidth) +
                          static_cast<std::size_t>(x)] = 255;
            }
        }
        return mask;
    }

    static std::vector<std::uint8_t> effective(const Mask& mask) {
        std::vector<std::uint8_t> out = mask.data;
        if (mask.invert) {
            for (std::uint8_t& byte : out) {
                byte = static_cast<std::uint8_t>(255 - byte);
            }
        }
        return out;
    }

    void run_export(const std::map<std::string, std::string>& strings,
                    const std::vector<std::string>& cameras = {}) {
        Params params = make_params(builtin_registry().require("ExportMasks"));
        for (const auto& [key, value] : strings) {
            params.set(key, value);
        }
        if (!cameras.empty()) {
            params.set("cameras", cameras);
        }
        run_task(builtin_registry(), document_, "ExportMasks", params);
    }

    Document document_;
    fs::path dir_;
};

TEST_F(ExportMasksTest, RoundTripsThroughFileMode) {
    chunk().set_mask(striped(0, 5, false));
    chunk().set_mask(striped(1, 11, true));
    const std::vector<std::uint8_t> want0 = effective(*chunk().find_mask(0));
    const std::vector<std::uint8_t> want1 = effective(*chunk().find_mask(1));
    const fs::path out = dir_ / "out" / "nested";
    run_export({{"path", out.string()}});
    EXPECT_TRUE(fs::exists(out / "a_mask.png"));
    EXPECT_TRUE(fs::exists(out / "b_mask.png"));
    EXPECT_FALSE(fs::exists(out / "c_mask.png"));

    chunk().remove_mask(0);
    chunk().remove_mask(1);
    Params params = make_params(builtin_registry().require("GenerateMasks"));
    params.set("masking_mode", std::string("file"));
    params.set("path", out.string());
    params.set("fix_coverage", false);
    params.set("cameras", std::vector<std::string>{"a", "b"});
    run_task(builtin_registry(), document_, "GenerateMasks", params);
    const Mask* got0 = chunk().find_mask(0);
    const Mask* got1 = chunk().find_mask(1);
    ASSERT_NE(got0, nullptr);
    ASSERT_NE(got1, nullptr);
    EXPECT_EQ(effective(*got0), want0);
    EXPECT_EQ(effective(*got1), want1);
}

TEST_F(ExportMasksTest, TemplateWithoutExtensionGetsTheFormat) {
    chunk().set_mask(striped(2, 4, false));
    run_export({{"path", dir_.string()},
                {"filename_template", "m_{camera_label}_{index}"},
                {"image_format", "bmp"}});
    EXPECT_TRUE(fs::exists(dir_ / "m_c_2.bmp"));
}

TEST_F(ExportMasksTest, LossyFormatIsRefused) {
    chunk().set_mask(striped(0, 5, false));
    EXPECT_THROW(run_export({{"path", dir_.string()}, {"image_format", "jpg"}}), ValueError);
}

TEST_F(ExportMasksTest, MismatchedTemplateExtensionIsRefused) {
    chunk().set_mask(striped(0, 5, false));
    EXPECT_THROW(run_export({{"path", dir_.string()}, {"filename_template", "{filename}.tif"}}),
                 ValueError);
}

TEST_F(ExportMasksTest, NoMasksThrows) {
    try {
        run_export({{"path", dir_.string()}});
        FAIL() << "expected an error";
    } catch (const Error& error) {
        EXPECT_NE(std::string(error.what()).find("no masks to export"), std::string::npos);
    }
}

TEST_F(ExportMasksTest, CameraWithoutMaskIsSkipped) {
    chunk().set_mask(striped(0, 5, false));
    const fs::path out = dir_ / "skip";
    run_export({{"path", out.string()}}, {"a", "b"});
    EXPECT_TRUE(fs::exists(out / "a_mask.png"));
    EXPECT_FALSE(fs::exists(out / "b_mask.png"));
}

}  // namespace
}  // namespace alphashape
