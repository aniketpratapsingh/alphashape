// test_mask_consumers.cpp -- the mask invariant end to end (WP-15.5).
//
// The chain AddPhotos -> GenerateMasks -> MatchPhotos -> AlignCameras ->
// BuildDepthMaps -> BuildPointCloud runs on the seq_0..7 fixtures (the tree has
// no turntable capture; seq is the same kind of orbit around a fixed scene, see
// tests/test_build_dense.cpp). Every photo gets a mask that excludes the top of
// the frame: the black wedge beyond the wall from the `background` mode, and
// the upper band of the wall from the `file` mode, combined by intersection.
//
// The invariant: the fused point cloud, back-projected into every camera, lies
// outside the masked region (`mask::point_is_masked`). The same chain without
// masks is the control: its cloud must put a clear share of the points in the
// masked region, so the assertion cannot pass vacuously.

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

#include <Eigen/Core>

#include "base/platform/temp.hpp"
#include "common/algorithm/mask/mask_ops.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/mask.hpp"
#include "common/tasks/registry.hpp"
#include "image/image.hpp"
#include "image/io/image_io.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

#ifdef ALPHASHAPE_DATA_DIR
const fs::path kDataDir = ALPHASHAPE_DATA_DIR;
#else
const fs::path kDataDir = fs::path(__FILE__).parent_path().parent_path() / "data";
#endif

constexpr int kPhotoCount = 8;
// Rows above this fraction of the image height are masked out by the file mode.
constexpr double kMaskedTopFraction = 0.45;

class Scratch {
public:
    Scratch() {
        dir_ = fs::path(platform::unique_temp_path("alphashape_maskcons_", ""));
        std::error_code error;
        fs::create_directories(dir_, error);
    }
    ~Scratch() {
        std::error_code error;
        fs::remove_all(dir_, error);
    }
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
    std::string file(const std::string& name) const { return (dir_ / name).string(); }
    const fs::path& dir() const { return dir_; }

private:
    fs::path dir_;
};

std::vector<std::string> seq_files() {
    std::vector<std::string> files;
    for (int i = 0; i < kPhotoCount; ++i) {
        files.push_back((kDataDir / ("seq_" + std::to_string(i) + ".jpg")).string());
    }
    return files;
}

Document make_document() {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    Params params = make_params(builtin_registry().require("AddPhotos"));
    params.set("filenames", ParamValue{seq_files()});
    run_task(builtin_registry(), document, "AddPhotos", params);
    return document;
}

/// One `<seq_k>_mask.png` per photo: 0 on the top kMaskedTopFraction of the
/// rows, 255 below (255 = used, matching GenerateMasks' polarity).
void write_band_masks(const Scratch& scratch, int width, int height) {
    const int band = static_cast<int>(static_cast<double>(height) * kMaskedTopFraction);
    Image image(width, height, 3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const std::uint8_t value = y < band ? 0 : 255;
            for (int c = 0; c < 3; ++c) {
                image.at(x, y, c) = value;
            }
        }
    }
    for (int i = 0; i < kPhotoCount; ++i) {
        write_png(scratch.file("seq_" + std::to_string(i) + "_mask.png"), image);
    }
}

void generate_masks(Document& document, const Scratch& scratch) {
    // Background first (the black wedge beyond the wall), replacing any mask.
    Params background = make_params(builtin_registry().require("GenerateMasks"));
    background.set("masking_mode", std::string("background"));
    background.set("background_colour", std::string("0,0,0"));
    background.set("tolerance", std::int64_t{10});
    run_task(builtin_registry(), document, "GenerateMasks", background);

    const Chunk& chunk = *document.active_chunk();
    const Mask* first = chunk.find_mask(0);
    ASSERT_NE(first, nullptr);
    write_band_masks(scratch, first->width, first->height);

    // Then the upper band from files, intersected with the background mask.
    Params files = make_params(builtin_registry().require("GenerateMasks"));
    files.set("masking_mode", std::string("file"));
    files.set("path", scratch.dir().string());
    files.set("operation", std::string("intersection"));
    files.set("fix_coverage", false);
    run_task(builtin_registry(), document, "GenerateMasks", files);
}

void run_pipeline_tail(Document& document) {
    Params match = make_params(builtin_registry().require("MatchPhotos"));
    match.set("keypoint_limit_per_mpx", std::int64_t{10000});
    run_task(builtin_registry(), document, "MatchPhotos", match);
    Params align = make_params(builtin_registry().require("AlignCameras"));
    run_task(builtin_registry(), document, "AlignCameras", align);
    Params depth = make_params(builtin_registry().require("BuildDepthMaps"));
    depth.set("downscale", std::int64_t{4});
    depth.set("filter_mode", std::string("mild"));
    run_task(builtin_registry(), document, "BuildDepthMaps", depth);
    Params cloud = make_params(builtin_registry().require("BuildPointCloud"));
    run_task(builtin_registry(), document, "BuildPointCloud", cloud);
}

struct Coverage {
    std::size_t in_image = 0;  // (point, camera) pairs that land inside an image
    std::size_t masked = 0;    // ... and on a masked-out pixel
    double worst_camera = 0.0; // largest per-camera masked share
    double fraction() const {
        return in_image == 0 ? 0.0 : static_cast<double>(masked) / static_cast<double>(in_image);
    }
};

/// Back-projects every point of the chunk's point cloud into every aligned
/// camera and counts how many land on a masked pixel (`mask::point_is_masked`).
Coverage masked_share(const Chunk& chunk) {
    Coverage total;
    for (const Camera& camera : chunk.cameras()) {
        const Mask* mask = chunk.find_mask(camera.id);
        if (!camera.enabled || mask == nullptr || camera.sensor_id < 0 ||
            camera.sensor_id >= static_cast<std::int32_t>(chunk.sensors().size())) {
            continue;
        }
        const Calibration& calibration =
            chunk.sensors()[static_cast<std::size_t>(camera.sensor_id)].calibration;
        const Eigen::Matrix3d rotation = camera.pose.block<3, 3>(0, 0);
        const Eigen::Vector3d translation = camera.pose.block<3, 1>(0, 3);
        std::size_t in_image = 0;
        std::size_t masked = 0;
        for (const Eigen::Vector3d& point : chunk.point_cloud().points) {
            const Eigen::Vector3d p_cam = rotation * point + translation;
            if (p_cam.z() <= 1e-9) {
                continue;
            }
            Eigen::Vector2d pixel;
            try {
                pixel = calibration.project(p_cam);
            } catch (const std::exception&) {
                continue;
            }
            if (pixel.x() < 0.0 || pixel.y() < 0.0 || pixel.x() >= mask->width ||
                pixel.y() >= mask->height) {
                continue;
            }
            ++in_image;
            if (mask::point_is_masked(*mask, pixel.x(), pixel.y())) {
                ++masked;
            }
        }
        total.in_image += in_image;
        total.masked += masked;
        if (in_image > 0) {
            const double share = static_cast<double>(masked) / static_cast<double>(in_image);
            if (share > total.worst_camera) {
                total.worst_camera = share;
            }
        }
    }
    return total;
}

}  // namespace

TEST(Masks, AffectsPointCloud) {
    Scratch scratch;

    // The control: the same chain with no masks, measured against the masks
    // generated afterwards. It shows the masked region held real geometry.
    Document control = make_document();
    run_pipeline_tail(control);
    ASSERT_FALSE(control.active_chunk()->point_cloud().points.empty());
    generate_masks(control, scratch);
    ASSERT_EQ(control.active_chunk()->masks().size(), static_cast<std::size_t>(kPhotoCount));
    const Coverage before = masked_share(*control.active_chunk());
    ASSERT_GT(before.in_image, 1000U);

    // The chain with the masks in place from the start.
    Document document = make_document();
    generate_masks(document, scratch);
    const Chunk& chunk = *document.active_chunk();
    ASSERT_EQ(chunk.masks().size(), static_cast<std::size_t>(kPhotoCount));
    for (const Mask& mask : chunk.masks()) {
        EXPECT_GT(mask.coverage, 0.3);
        EXPECT_LT(mask.coverage, 0.7);
    }
    run_pipeline_tail(document);
    ASSERT_FALSE(chunk.point_cloud().points.empty());
    const Coverage after = masked_share(chunk);
    ASSERT_GT(after.in_image, 1000U);

    // At least 95% of the (point, camera) back-projections land outside the
    // mask, overall and (with a little slack for the mask rim) per camera.
    EXPECT_LE(after.fraction(), 0.05) << "masked share " << after.fraction();
    EXPECT_LE(after.worst_camera, 0.10) << "worst camera " << after.worst_camera;

    // The control must have put a clear share of its points in the masked
    // region, and the masks must have removed most of it.
    EXPECT_GE(before.fraction(), 0.10) << "control masked share " << before.fraction();
    EXPECT_LT(after.fraction(), before.fraction() / 2.0);
}

}  // namespace alphashape
