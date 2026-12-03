// WP-15.9: GenerateMasks in ai mode against the held-out photographs. Data-gated:
// the test skips, with the reason, when ONNX Runtime, the verified u2net model, the
// accepted licence or the held-out directory is missing (the real model is a pinned
// download, see WP-15.7). Built only with ALPHASHAPE_BUILD_ML.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "common/algorithm/ml/model_manager.hpp"
#include "common/algorithm/ml/onnx_loader.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/tasks/registry.hpp"
#include "image/image.hpp"
#include "image/io/image_io.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

TEST(Masks, AiIouOnHeldOut) {
    const auto loader = ml::OnnxLoader::shared();
    if (!loader->available()) {
        GTEST_SKIP() << "ONNX Runtime not available: " << loader->unavailable_reason();
    }
    try {
        const ml::ModelManager manager;
        if (manager.status("u2net") != ml::ModelStatus::Ready) {
            GTEST_SKIP() << "the verified u2net model is not in the model store "
                            "(place it there, or set ALPHASHAPE_MODEL_DIR)";
        }
        if (!manager.licence_accepted("u2net")) {
            GTEST_SKIP() << "the u2net licence has not been accepted (DownloadModels)";
        }
    } catch (const std::exception& error) {
        GTEST_SKIP() << "model manager unavailable: " << error.what();
    }
    const char* dir = std::getenv("ALPHASHAPE_U2NET_HELDOUT");
    if (dir == nullptr || !fs::is_directory(dir)) {
        GTEST_SKIP() << "set ALPHASHAPE_U2NET_HELDOUT to a directory of <name>.jpg|png photos "
                        "with hand-made <name>.mask.png masks";
    }
    std::vector<fs::path> photos;
    for (const auto& entry : fs::directory_iterator(dir)) {
        const std::string name = entry.path().filename().string();
        if (name.find(".mask.") != std::string::npos ||
            !has_supported_image_extension(entry.path().string())) {
            continue;
        }
        photos.push_back(entry.path());
    }
    std::sort(photos.begin(), photos.end());
    if (photos.empty()) {
        GTEST_SKIP() << "no photos in " << dir;
    }

    Document document;
    Chunk& chunk = document.workspace().add_chunk("held-out");
    document.set_active_chunk_id(chunk.id());
    std::vector<Image> truths;
    int id = 0;
    for (const fs::path& photo : photos) {
        const fs::path mask_path = photo.parent_path() / (photo.stem().string() + ".mask.png");
        ASSERT_TRUE(fs::exists(mask_path)) << mask_path;
        truths.push_back(read_image(mask_path.string()));
        const ImageInfo info = read_image_info(photo.string());
        Sensor sensor;
        sensor.label = "sensor" + std::to_string(id);
        sensor.width = info.width;
        sensor.height = info.height;
        sensor.focal_length_mm = 35.0;
        sensor.calibration = Calibration::initial(
            CameraType::Frame, info.width, info.height,
            static_cast<double>(std::max(info.width, info.height)));
        chunk.sensors().push_back(sensor);
        Camera camera;
        camera.id = id;
        camera.sensor_id = id;
        camera.label = photo.stem().string();
        camera.enabled = true;
        camera.pose = Transform::Identity();
        chunk.cameras().push_back(camera);
        auto frame = std::make_shared<Frame>(photo.string(), info.width, info.height);
        frame->set_id(id);
        frame->set_camera_id(id);
        chunk.frames().push_back(std::move(frame));
        ++id;
    }

    Params params = make_params(builtin_registry().require("GenerateMasks"));
    params.set("masking_mode", std::string("ai"));
    params.set("fix_coverage", false);
    run_task(builtin_registry(), document, "GenerateMasks", params);

    double total = 0.0;
    for (std::size_t k = 0; k < photos.size(); ++k) {
        const Mask* mask = chunk.find_mask(static_cast<int>(k));
        ASSERT_NE(mask, nullptr) << photos[k];
        EXPECT_EQ(mask->kind, MaskKind::Ai);
        EXPECT_EQ(mask->source, "ai:u2net");
        const Image& truth = truths[k];
        ASSERT_EQ(mask->width, truth.width());
        ASSERT_EQ(mask->height, truth.height());
        std::size_t inter = 0;
        std::size_t uni = 0;
        for (int y = 0; y < truth.height(); ++y) {
            for (int x = 0; x < truth.width(); ++x) {
                const bool predicted =
                    mask_byte_set(mask->data[static_cast<std::size_t>(y) *
                                                 static_cast<std::size_t>(mask->width) +
                                             static_cast<std::size_t>(x)]);
                const bool expected = truth.at(x, y, 0) >= 128;
                inter += (predicted && expected) ? 1U : 0U;
                uni += (predicted || expected) ? 1U : 0U;
            }
        }
        const double iou = uni == 0 ? 1.0 : static_cast<double>(inter) / static_cast<double>(uni);
        EXPECT_GE(iou, 0.7) << photos[k];
        total += iou;
    }
    EXPECT_GE(total / static_cast<double>(photos.size()), 0.85);
}

}  // namespace
}  // namespace alphashape
